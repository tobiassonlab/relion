// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Exact-FP64 CUDA/cuFFT acceleration for Postprocessing (standard run() and
 * --locres pruned separable 1D batched cuFFT).
 *
 * Strictly guarded by #ifdef _CUDA_ENABLED. Never invoked unless --gpu is
 * explicitly passed. Uses modern CUDA 12/13 APIs (cufftMakePlanMany64,
 * cufftSetAutoAllocation(0)), PCI-bus-ID CudaDeviceSemGuard (magic 0x504F5354u),
 * CAS double atomicAdd fallback for __CUDA_ARCH__ < 600, and static shared
 * memory <= 24.6 KiB (safe on sm_75 through sm_120).
 *
 ***************************************************************************/
#include "src/acc/cuda/cuda_postprocess.h"

#ifdef _CUDA_ENABLED

#include "src/acc/cuda/cuda_reconstruct.h"
#include "src/error.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <cufft.h>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace
{

constexpr double PP_PI = 3.14159265358979323846;
constexpr uint32_t PP_SEM_MAGIC = 0x504F5354u; // 'POST'
constexpr int LOCRES_SHMEM_SHELLS = 1025;      // 3 * 1025 * 8 = 24,600 B <= 48 KiB (sm_75 safe)
constexpr int LOCRES_MAX_BZ = 8192;
constexpr int LOCRES_MAX_BATCH = 16;
constexpr int LOCRES_SELF_CHECK_POINTS = 8;
constexpr size_t LOCRES_BATCH_OUT_CAP_BYTES = 256ULL << 20;
constexpr size_t PP_BASE_VRAM_MARGIN = 512ULL << 20;

// SPA-U1 LocalRes GPU fast path toggle:
//   0 = legacy per-point path (forced under RELION_STOCK_PARITY=1)
//   1 = fast batched/resident/bucketed path (default)
//   2 = fast path + live self-check vs legacy on first LOCRES_SELF_CHECK_POINTS points
inline int locresGpuFastMode()
{
	static const int mode = []() {
		const char *sp = std::getenv("RELION_STOCK_PARITY");
		if (sp != nullptr && sp[0] != '\0' && std::atoi(sp) != 0)
			return 0;
		const char *e = std::getenv("RELION_LOCRES_GPU_FAST");
		if (e == nullptr || e[0] == '\0')
			return 1;
		int v = std::atoi(e);
		if (v < 0) v = 0;
		if (v > 2) v = 2;
		return v;
	}();
	return mode;
}

__device__ __forceinline__ double pp_atomic_add_double(double *addr, double val)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
	return atomicAdd(addr, val);
#else
	unsigned long long int *addr_ull = reinterpret_cast<unsigned long long int *>(addr);
	unsigned long long int old = *addr_ull, assumed;
	do
	{
		assumed = old;
		old = atomicCAS(addr_ull, assumed,
		                __double_as_longlong(val + __longlong_as_double(assumed)));
	} while (assumed != old);
	return __longlong_as_double(old);
#endif
}

__device__ __forceinline__ int pp_round_pos(double x)
{
	return static_cast<int>(x + 0.5);
}

__device__ __forceinline__ int pp_floor_pos(double x)
{
	return static_cast<int>(x);
}

// -------------------- Locres Pruned Separable 1D Kernels (Exact FP64) --------------------

// Pad compact [Lz, Ly, Lx] bbox into fixed [L_max * L_max, N] real X-rows,
// multiplying by sphere_tpl * inv_n3 inside [x0..x1] and zeroing everywhere else.
__global__ void k_padMaskBboxX(
	const double * __restrict__ d_bbox,
	const double * __restrict__ d_sphere_tpl,
	double * __restrict__ d_x_real,
	int N,
	int L_max_rows, // L_max * L_max
	int Lz, int Ly, int Lx,
	int x0, int x1,
	int dz_off, int dy_off, int dx_off,
	int L_tpl,
	double inv_n3)
{
	const size_t total = static_cast<size_t>(L_max_rows) * static_cast<size_t>(N);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const int active_rows = Lz * Ly;

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int r = static_cast<int>(idx / static_cast<size_t>(N));
		const int x = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(N));
		if (r < active_rows && x >= x0 && x <= x1)
		{
			const int dz = r / Ly;
			const int dy = r - dz * Ly;
			const int dx = x - x0;
			const size_t tpl_idx = (static_cast<size_t>(dz + dz_off) * static_cast<size_t>(L_tpl)
			                      + static_cast<size_t>(dy + dy_off)) * static_cast<size_t>(L_tpl)
			                      + static_cast<size_t>(dx + dx_off);
			const size_t bb_idx = static_cast<size_t>(r) * static_cast<size_t>(Lx) + static_cast<size_t>(dx);
			d_x_real[idx] = d_bbox[bb_idx] * (d_sphere_tpl[tpl_idx] * inv_n3);
		}
		else
		{
			d_x_real[idx] = 0.0;
		}
	}
}

// Direct resident-volume version of k_padMaskBboxX: reads [z0+dz, y0+dy, x] from
// full N^3 RFLOAT volume on device (casting RFLOAT -> double identically to host staging).
__global__ void k_padMaskVolX(
	const RFLOAT * __restrict__ d_vol,
	const double * __restrict__ d_sphere_tpl,
	double * __restrict__ d_x_real,
	int N,
	int L_max_rows, // L_max * L_max
	int z0, int y0, int x0, int x1,
	int Lz, int Ly,
	int dz_off, int dy_off, int dx_off,
	int L_tpl,
	double inv_n3)
{
	const size_t total = static_cast<size_t>(L_max_rows) * static_cast<size_t>(N);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const int active_rows = Lz * Ly;

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int r = static_cast<int>(idx / static_cast<size_t>(N));
		const int x = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(N));
		if (r < active_rows && x >= x0 && x <= x1)
		{
			const int dz = r / Ly;
			const int dy = r - dz * Ly;
			const int dx = x - x0;
			const size_t tpl_idx = (static_cast<size_t>(dz + dz_off) * static_cast<size_t>(L_tpl)
			                      + static_cast<size_t>(dy + dy_off)) * static_cast<size_t>(L_tpl)
			                      + static_cast<size_t>(dx + dx_off);
			const size_t vol_idx = (static_cast<size_t>(z0 + dz) * static_cast<size_t>(N)
			                      + static_cast<size_t>(y0 + dy)) * static_cast<size_t>(N)
			                      + static_cast<size_t>(x);
			d_x_real[idx] = static_cast<double>(d_vol[vol_idx]) * (d_sphere_tpl[tpl_idx] * inv_n3);
		}
		else
		{
			d_x_real[idx] = 0.0;
		}
	}
}

// Coalesced 16x16 shared-memory tiled transpose from d_x_freq[Lz, Ly, H]
// into pre-zeroed d_y[L_max, H, N] at y = y0 + dy (so Stage 2 Y CUFFT_Z2Z is 100% coalesced).
__global__ void k_scatterXtoY(
	const cufftDoubleComplex * __restrict__ d_x_freq,
	cufftDoubleComplex * __restrict__ d_y,
	int N, int H, int Lz, int Ly, int y0)
{
	__shared__ cufftDoubleComplex tile[16][17];
	const int dz = blockIdx.z;
	if (dz >= Lz)
		return;

	const int kx_in = blockIdx.x * 16 + threadIdx.x;
	const int dy_in = blockIdx.y * 16 + threadIdx.y;
	if (kx_in < H && dy_in < Ly)
	{
		const size_t sidx = (static_cast<size_t>(dz) * static_cast<size_t>(Ly) + static_cast<size_t>(dy_in))
		                  * static_cast<size_t>(H) + static_cast<size_t>(kx_in);
		tile[threadIdx.y][threadIdx.x] = d_x_freq[sidx];
	}
	__syncthreads();

	const int dy_out = blockIdx.y * 16 + threadIdx.x;
	const int kx_out = blockIdx.x * 16 + threadIdx.y;
	if (kx_out < H && dy_out < Ly)
	{
		const size_t didx = (static_cast<size_t>(dz) * static_cast<size_t>(H) + static_cast<size_t>(kx_out))
		                  * static_cast<size_t>(N) + static_cast<size_t>(y0 + dy_out);
		d_y[didx] = tile[threadIdx.x][threadIdx.y];
	}
}

// Fused zero-on-the-fly scatter + pad: writes ALL of d_y[0..Lz) x [0..H) x [0..N)
// in one coalesced pass (transposed d_x_freq for y in [y0..y0+Ly), 0.0 outside),
// eliminating per-point cudaMemsetAsync(d_y1/d_y2).
__global__ void k_scatterPadXtoY(
	const cufftDoubleComplex * __restrict__ d_x_freq,
	cufftDoubleComplex * __restrict__ d_y,
	int N, int H, int Lz, int Ly, int y0)
{
	const int dz = blockIdx.z;
	if (dz >= Lz)
		return;

	const int y_tile = blockIdx.x * 16;
	const int kx_tile = blockIdx.y * 16;

	// Fast path: tile completely outside [y0, y0 + Ly) -> coalesced direct zero store
	if (y_tile + 16 <= y0 || y_tile >= y0 + Ly)
	{
		const int y_out = y_tile + threadIdx.x;
		const int kx_out = kx_tile + threadIdx.y;
		if (y_out < N && kx_out < H)
		{
			const size_t didx = (static_cast<size_t>(dz) * static_cast<size_t>(H) + static_cast<size_t>(kx_out))
			                  * static_cast<size_t>(N) + static_cast<size_t>(y_out);
			cufftDoubleComplex zero;
			zero.x = 0.0;
			zero.y = 0.0;
			d_y[didx] = zero;
		}
		return;
	}

	__shared__ cufftDoubleComplex tile[16][17];
	const int kx_in = kx_tile + threadIdx.x;
	const int y_in = y_tile + threadIdx.y;
	cufftDoubleComplex val;
	val.x = 0.0;
	val.y = 0.0;
	if (kx_in < H && y_in >= y0 && y_in < y0 + Ly)
	{
		const int dy = y_in - y0;
		const size_t sidx = (static_cast<size_t>(dz) * static_cast<size_t>(Ly) + static_cast<size_t>(dy))
		                  * static_cast<size_t>(H) + static_cast<size_t>(kx_in);
		val = d_x_freq[sidx];
	}
	tile[threadIdx.y][threadIdx.x] = val;
	__syncthreads();

	const int y_out = y_tile + threadIdx.x;
	const int kx_out = kx_tile + threadIdx.y;
	if (y_out < N && kx_out < H)
	{
		const size_t didx = (static_cast<size_t>(dz) * static_cast<size_t>(H) + static_cast<size_t>(kx_out))
		                  * static_cast<size_t>(N) + static_cast<size_t>(y_out);
		d_y[didx] = tile[threadIdx.x][threadIdx.y];
	}
}

// Gather chunk of active (ky, kx) Z-pencils from d_y1, d_y2 [L_max, H, N] into d_z1, d_z2 [B_z, N].
__global__ void k_gatherYtoZPair(
	const cufftDoubleComplex * __restrict__ d_y1,
	const cufftDoubleComplex * __restrict__ d_y2,
	cufftDoubleComplex * __restrict__ d_z1,
	cufftDoubleComplex * __restrict__ d_z2,
	const int2 * __restrict__ d_pencils,
	int p0, int chunk_n,
	int N, int H, int z0, int z1)
{
	const size_t total = static_cast<size_t>(chunk_n) * static_cast<size_t>(N);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int p = static_cast<int>(elem / static_cast<size_t>(N));
		const int z = static_cast<int>(elem - static_cast<size_t>(p) * static_cast<size_t>(N));
		if (z >= z0 && z <= z1)
		{
			const int2 pk = d_pencils[p0 + p];
			const int ky = pk.x;
			const int kx = pk.y;
			const int dz = z - z0;
			const size_t yidx = (static_cast<size_t>(dz) * static_cast<size_t>(H) + static_cast<size_t>(kx))
			                  * static_cast<size_t>(N) + static_cast<size_t>(ky);
			d_z1[elem] = d_y1[yidx];
			d_z2[elem] = d_y2[yidx];
		}
		else
		{
			cufftDoubleComplex zero;
			zero.x = 0.0;
			zero.y = 0.0;
			d_z1[elem] = zero;
			d_z2[elem] = zero;
		}
	}
}

// Fused FP64 shared-memory getFSC accumulation for Stage 3 Z pencils (H <= LOCRES_SHMEM_SHELLS = 1025).
__global__ void k_fusedFscAccumShared(
	const cufftDoubleComplex * __restrict__ d_z1,
	const cufftDoubleComplex * __restrict__ d_z2,
	const int2 * __restrict__ d_pencils,
	int p0, int chunk_n,
	int N, int H,
	double * __restrict__ d_fsc_accum) // [3 * H]: num, den1, den2
{
	__shared__ double s_num[LOCRES_SHMEM_SHELLS];
	__shared__ double s_den1[LOCRES_SHMEM_SHELLS];
	__shared__ double s_den2[LOCRES_SHMEM_SHELLS];

	for (int s = threadIdx.x; s < H; s += blockDim.x)
	{
		s_num[s] = 0.0;
		s_den1[s] = 0.0;
		s_den2[s] = 0.0;
	}
	__syncthreads();

	const long long max_r2 = static_cast<long long>(H) * static_cast<long long>(H);
	const size_t total = static_cast<size_t>(chunk_n) * static_cast<size_t>(N);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int p = static_cast<int>(elem / static_cast<size_t>(N));
		const int kz = static_cast<int>(elem - static_cast<size_t>(p) * static_cast<size_t>(N));
		const int2 pk = d_pencils[p0 + p];
		const int ky = pk.x;
		const int kx = pk.y;
		const long long kp = (kz < H) ? kz : (kz - N);
		const long long ip = (ky < H) ? ky : (ky - N);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(kx) * static_cast<long long>(kx);
		if (r2 < max_r2)
		{
			const int idx = pp_round_pos(sqrt(static_cast<double>(r2)));
			if (idx < H)
			{
				const cufftDoubleComplex c1 = d_z1[elem];
				const cufftDoubleComplex c2 = d_z2[elem];
				pp_atomic_add_double(&s_num[idx],  c1.x * c2.x + c1.y * c2.y);
				pp_atomic_add_double(&s_den1[idx], c1.x * c1.x + c1.y * c1.y);
				pp_atomic_add_double(&s_den2[idx], c2.x * c2.x + c2.y * c2.y);
			}
		}
	}
	__syncthreads();

	for (int s = threadIdx.x; s < H; s += blockDim.x)
	{
		if (s_num[s] != 0.0)
			pp_atomic_add_double(&d_fsc_accum[s], s_num[s]);
		if (s_den1[s] != 0.0)
			pp_atomic_add_double(&d_fsc_accum[H + s], s_den1[s]);
		if (s_den2[s] != 0.0)
			pp_atomic_add_double(&d_fsc_accum[2 * H + s], s_den2[s]);
	}
}

// Global atomic fallback for H > LOCRES_SHMEM_SHELLS (N > 2048).
__global__ void k_fusedFscAccumGlobal(
	const cufftDoubleComplex * __restrict__ d_z1,
	const cufftDoubleComplex * __restrict__ d_z2,
	const int2 * __restrict__ d_pencils,
	int p0, int chunk_n,
	int N, int H,
	double * __restrict__ d_fsc_accum)
{
	const long long max_r2 = static_cast<long long>(H) * static_cast<long long>(H);
	const size_t total = static_cast<size_t>(chunk_n) * static_cast<size_t>(N);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int p = static_cast<int>(elem / static_cast<size_t>(N));
		const int kz = static_cast<int>(elem - static_cast<size_t>(p) * static_cast<size_t>(N));
		const int2 pk = d_pencils[p0 + p];
		const int ky = pk.x;
		const int kx = pk.y;
		const long long kp = (kz < H) ? kz : (kz - N);
		const long long ip = (ky < H) ? ky : (ky - N);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(kx) * static_cast<long long>(kx);
		if (r2 < max_r2)
		{
			const int idx = pp_round_pos(sqrt(static_cast<double>(r2)));
			if (idx < H)
			{
				const cufftDoubleComplex c1 = d_z1[elem];
				const cufftDoubleComplex c2 = d_z2[elem];
				pp_atomic_add_double(&d_fsc_accum[idx],         c1.x * c2.x + c1.y * c2.y);
				pp_atomic_add_double(&d_fsc_accum[H + idx],     c1.x * c1.x + c1.y * c1.y);
				pp_atomic_add_double(&d_fsc_accum[2 * H + idx], c2.x * c2.x + c2.y * c2.y);
			}
		}
	}
}

// Inverse Stage 1: gather FTsum(kz, ky, kx) with exact fused FSC-weight + raised-cosine lowpass into d_z1[chunk_n, N].
__global__ void k_gatherFilterFTsumToZ(
	const cufftDoubleComplex * __restrict__ d_FTsum,
	const double * __restrict__ d_fsc_w,
	const int2 * __restrict__ d_pencils,
	cufftDoubleComplex * __restrict__ d_z1,
	int p0, int chunk_n,
	int N, int H,
	int ires_max,
	long long r2_cut,
	double edge_low, double edge_high, double edge_width)
{
	const size_t total = static_cast<size_t>(chunk_n) * static_cast<size_t>(N);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const double inv_N = 1.0 / static_cast<double>(N);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int p = static_cast<int>(elem / static_cast<size_t>(N));
		const int kz = static_cast<int>(elem - static_cast<size_t>(p) * static_cast<size_t>(N));
		const int2 pk = d_pencils[p0 + p];
		const int ky = pk.x;
		const int kx = pk.y;
		const long long kp = (kz < H) ? kz : (kz - N);
		const long long ip = (ky < H) ? ky : (ky - N);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(kx) * static_cast<long long>(kx);

		cufftDoubleComplex out;
		out.x = 0.0;
		out.y = 0.0;
		if (r2 <= r2_cut)
		{
			const double r = sqrt(static_cast<double>(r2));
			const int ires = pp_round_pos(r);
			if (ires <= ires_max)
			{
				double w = d_fsc_w[ires];
				if (w != 0.0)
				{
					const double res = r * inv_N;
					if (res > edge_high)
					{
						w = 0.0;
					}
					else if (res >= edge_low && edge_width > 0.0)
					{
						w *= (0.5 + 0.5 * cos(PP_PI * (res - edge_low) / edge_width));
					}
					if (w != 0.0)
					{
						const size_t fidx = (static_cast<size_t>(kz) * static_cast<size_t>(N) + static_cast<size_t>(ky))
						                  * static_cast<size_t>(H) + static_cast<size_t>(kx);
						const cufftDoubleComplex v = d_FTsum[fidx];
						out.x = v.x * w;
						out.y = v.y * w;
					}
				}
			}
		}
		d_z1[elem] = out;
	}
}

// Scatter inverse Z-FFT outputs at z in [z0..z1] into pre-zeroed d_y1[L_max, H, N].
__global__ void k_scatterZtoY(
	const cufftDoubleComplex * __restrict__ d_z1,
	cufftDoubleComplex * __restrict__ d_y1,
	const int2 * __restrict__ d_pencils,
	int p0, int chunk_n,
	int N, int H, int z0, int Lz)
{
	const size_t total = static_cast<size_t>(chunk_n) * static_cast<size_t>(Lz);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int p = static_cast<int>(idx / static_cast<size_t>(Lz));
		const int dz = static_cast<int>(idx - static_cast<size_t>(p) * static_cast<size_t>(Lz));
		const int2 pk = d_pencils[p0 + p];
		const int ky = pk.x;
		const int kx = pk.y;
		const size_t sidx = static_cast<size_t>(p) * static_cast<size_t>(N) + static_cast<size_t>(z0 + dz);
		const size_t didx = (static_cast<size_t>(dz) * static_cast<size_t>(H) + static_cast<size_t>(kx))
		                  * static_cast<size_t>(N) + static_cast<size_t>(ky);
		d_y1[didx] = d_z1[sidx];
	}
}

// Pruned kx-major scatter: writes inverse Z-FFT outputs at z in [z0..z1] into
// pre-zeroed d_y1[kx_max + 1, Lz, N] at ((kx * Lz + dz) * N + ky).
__global__ void k_scatterZtoY_kxMajor(
	const cufftDoubleComplex * __restrict__ d_z1,
	cufftDoubleComplex * __restrict__ d_y1,
	const int2 * __restrict__ d_pencils,
	int p0, int chunk_n,
	int N, int z0, int Lz)
{
	const size_t total = static_cast<size_t>(chunk_n) * static_cast<size_t>(Lz);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int p = static_cast<int>(idx / static_cast<size_t>(Lz));
		const int dz = static_cast<int>(idx - static_cast<size_t>(p) * static_cast<size_t>(Lz));
		const int2 pk = d_pencils[p0 + p];
		const int ky = pk.x;
		const int kx = pk.y;
		const size_t sidx = static_cast<size_t>(p) * static_cast<size_t>(N) + static_cast<size_t>(z0 + dz);
		const size_t didx = (static_cast<size_t>(kx) * static_cast<size_t>(Lz) + static_cast<size_t>(dz))
		                  * static_cast<size_t>(N) + static_cast<size_t>(ky);
		d_y1[didx] = d_z1[sidx];
	}
}

// Coalesced 16x16 shared-memory tiled transpose from d_y1[L_max, H, N] (at y in [y0..y1])
// into temporary X-input scratch d_x_freq[L_max * L_max, H] for Stage 3 X CUFFT_Z2D.
__global__ void k_gatherYtoX(
	const cufftDoubleComplex * __restrict__ d_y1,
	cufftDoubleComplex * __restrict__ d_x_freq,
	int N, int H, int Lz, int Ly, int y0)
{
	__shared__ cufftDoubleComplex tile[16][17];
	const int dz = blockIdx.z;
	if (dz >= Lz)
		return;

	const int dy_in = blockIdx.x * 16 + threadIdx.x;
	const int kx_in = blockIdx.y * 16 + threadIdx.y;
	if (dy_in < Ly && kx_in < H)
	{
		const size_t sidx = (static_cast<size_t>(dz) * static_cast<size_t>(H) + static_cast<size_t>(kx_in))
		                  * static_cast<size_t>(N) + static_cast<size_t>(y0 + dy_in);
		tile[threadIdx.y][threadIdx.x] = d_y1[sidx];
	}
	__syncthreads();

	const int kx_out = blockIdx.y * 16 + threadIdx.x;
	const int dy_out = blockIdx.x * 16 + threadIdx.y;
	if (dy_out < Ly && kx_out < H)
	{
		const size_t didx = (static_cast<size_t>(dz) * static_cast<size_t>(Ly) + static_cast<size_t>(dy_out))
		                  * static_cast<size_t>(H) + static_cast<size_t>(kx_out);
		d_x_freq[didx] = tile[threadIdx.x][threadIdx.y];
	}
}

// Pruned kx-major gather: coalesced 16x16 tiled transpose from d_y1[kx_max + 1, Lz, N]
// at y in [y0..y0+Ly) into d_x_freq[Lz, Ly, H], outputting (0.0, 0.0) for kx > kx_max.
__global__ void k_gatherYtoX_kxMajor(
	const cufftDoubleComplex * __restrict__ d_y1,
	cufftDoubleComplex * __restrict__ d_x_freq,
	int N, int H, int kx_max, int Lz, int Ly, int y0)
{
	const int dz = blockIdx.z;
	if (dz >= Lz)
		return;

	const int dy_tile = blockIdx.x * 16;
	const int kx_tile = blockIdx.y * 16;

	// Fast path: entire tile has kx > kx_max -> coalesced direct zero store along kx
	if (kx_tile > kx_max)
	{
		const int kx_out = kx_tile + threadIdx.x;
		const int dy_out = dy_tile + threadIdx.y;
		if (kx_out < H && dy_out < Ly)
		{
			const size_t didx = (static_cast<size_t>(dz) * static_cast<size_t>(Ly) + static_cast<size_t>(dy_out))
			                  * static_cast<size_t>(H) + static_cast<size_t>(kx_out);
			cufftDoubleComplex zero;
			zero.x = 0.0;
			zero.y = 0.0;
			d_x_freq[didx] = zero;
		}
		return;
	}

	__shared__ cufftDoubleComplex tile[16][17];
	const int dy_in = dy_tile + threadIdx.x;
	const int kx_in = kx_tile + threadIdx.y;
	cufftDoubleComplex val;
	val.x = 0.0;
	val.y = 0.0;
	if (dy_in < Ly && kx_in <= kx_max)
	{
		const size_t sidx = (static_cast<size_t>(kx_in) * static_cast<size_t>(Lz) + static_cast<size_t>(dz))
		                  * static_cast<size_t>(N) + static_cast<size_t>(y0 + dy_in);
		val = d_y1[sidx];
	}
	tile[threadIdx.y][threadIdx.x] = val;
	__syncthreads();

	const int kx_out = kx_tile + threadIdx.x;
	const int dy_out = dy_tile + threadIdx.y;
	if (dy_out < Ly && kx_out < H)
	{
		const size_t didx = (static_cast<size_t>(dz) * static_cast<size_t>(Ly) + static_cast<size_t>(dy_out))
		                  * static_cast<size_t>(H) + static_cast<size_t>(kx_out);
		d_x_freq[didx] = tile[threadIdx.x][threadIdx.y];
	}
}

// Extract compact bbox [Lz, Ly, Lx] from d_x_real[Lz * Ly, N] at x in [x0..x1].
// NO 1/N^3 scaling: FTsum already carries 1/N^3 from forward FourierTransformer.
__global__ void k_extractBboxX(
	const double * __restrict__ d_x_real,
	double * __restrict__ d_b_out,
	int N, int Lz, int Ly, int Lx, int x0)
{
	const size_t total = static_cast<size_t>(Lz) * static_cast<size_t>(Ly) * static_cast<size_t>(Lx);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int r = static_cast<int>(idx / static_cast<size_t>(Lx));
		const int dx = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(Lx));
		d_b_out[idx] = d_x_real[static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(x0 + dx)];
	}
}

// -------------------- Locres Per-GPU Worker Context --------------------

struct Z2ZBucketPlan
{
	int batch = 0;
	cufftHandle plan = 0;
};

struct LocresFilterParams
{
	int ires_max = 0;
	long long r2_cut = -1;
	double edge_low = 0.0;
	double edge_high = 0.0;
	double edge_width = 0.0;
	int num_inv_pencils = 0;
	int kx_max = -1;
};

struct LocresGpuWorker
{
	int dev_id = -1;
	cudaStream_t stream = nullptr;
	cudaEvent_t ev_fwd_done = nullptr;
	cudaEvent_t ev_inv_done = nullptr;

	cufftHandle plan_x_d2z = 0;
	cufftHandle plan_x_z2d = 0;
	// Non-owning aliases into z2z_plans (batch == y_batch and batch == B_z) for legacy path
	cufftHandle plan_y_z2z = 0;
	cufftHandle plan_z_z2z = 0;
	std::vector<Z2ZBucketPlan> z2z_plans;
	bool has_x_d2z = false;
	bool has_x_z2d = false;

	cufftDoubleComplex *d_FTsum = nullptr;
	double *d_sphere_tpl = nullptr;
	int2 *d_pencils = nullptr;

	// Optional resident 4 full N^3 RFLOAT volumes (when <= 55% of remaining free VRAM)
	bool use_resident_vols = false;
	RFLOAT *d_I1 = nullptr;
	RFLOAT *d_I2 = nullptr;
	RFLOAT *d_I1p = nullptr;
	RFLOAT *d_I2p = nullptr;

	// Bbox staging buffers (allocated when !use_resident_vols or fast_mode != 1)
	double *d_b1 = nullptr;
	double *d_b2 = nullptr;
	double *d_b1p = nullptr;
	double *d_b2p = nullptr;
	double *d_b_out = nullptr; // M * bbox_elems
	double *d_x_real = nullptr;
	cufftDoubleComplex *d_x_freq = nullptr;
	cufftDoubleComplex *d_y1 = nullptr;
	cufftDoubleComplex *d_y2 = nullptr;
	cufftDoubleComplex *d_z1 = nullptr;
	cufftDoubleComplex *d_z2 = nullptr;
	double *d_fsc_accum = nullptr; // M * 6 * H
	double *d_fsc_w = nullptr;     // M * H
	void *d_work = nullptr;

	// Pinned host staging buffers
	double *h_pin_b1 = nullptr;
	double *h_pin_b2 = nullptr;
	double *h_pin_b1p = nullptr;
	double *h_pin_b2p = nullptr;
	double *h_pin_out[2] = { nullptr, nullptr };
	double *h_pin_out_legacy = nullptr; // 1 bbox, only for fast_mode == 2
	double *h_pin_fsc_accum = nullptr;  // M * 6 * H
	double *h_pin_fsc_w = nullptr;      // M * H

	int N = 0;
	int H = 0;
	int L_max = 0;
	int B_z = 0;
	int y_batch = 0;
	int M = 1;
	size_t bbox_elems = 0;

	void destroy()
	{
		if (dev_id < 0)
			return;
		ScopedCudaDeviceGuard dev_guard(true, dev_id);
		if (stream)
			cudaStreamSynchronize(stream);
		else if (has_x_d2z || has_x_z2d || !z2z_plans.empty())
			cudaDeviceSynchronize();
		if (ev_fwd_done) { cudaEventDestroy(ev_fwd_done); ev_fwd_done = nullptr; }
		if (ev_inv_done) { cudaEventDestroy(ev_inv_done); ev_inv_done = nullptr; }
		if (has_x_d2z) { cufftDestroy(plan_x_d2z); has_x_d2z = false; }
		if (has_x_z2d) { cufftDestroy(plan_x_z2d); has_x_z2d = false; }
		for (auto &zp : z2z_plans)
			cufftDestroy(zp.plan);
		z2z_plans.clear();
		plan_y_z2z = 0;
		plan_z_z2z = 0;

		if (d_work) { cudaFree(d_work); d_work = nullptr; }
		if (d_fsc_w) { cudaFree(d_fsc_w); d_fsc_w = nullptr; }
		if (d_fsc_accum) { cudaFree(d_fsc_accum); d_fsc_accum = nullptr; }
		if (d_z2) { cudaFree(d_z2); d_z2 = nullptr; }
		if (d_z1) { cudaFree(d_z1); d_z1 = nullptr; }
		if (d_y2) { cudaFree(d_y2); d_y2 = nullptr; }
		if (d_y1) { cudaFree(d_y1); d_y1 = nullptr; }
		if (d_x_freq) { cudaFree(d_x_freq); d_x_freq = nullptr; }
		if (d_x_real) { cudaFree(d_x_real); d_x_real = nullptr; }
		if (d_b_out) { cudaFree(d_b_out); d_b_out = nullptr; }
		if (d_b2p) { cudaFree(d_b2p); d_b2p = nullptr; }
		if (d_b1p) { cudaFree(d_b1p); d_b1p = nullptr; }
		if (d_b2) { cudaFree(d_b2); d_b2 = nullptr; }
		if (d_b1) { cudaFree(d_b1); d_b1 = nullptr; }
		if (d_I2p) { cudaFree(d_I2p); d_I2p = nullptr; }
		if (d_I1p) { cudaFree(d_I1p); d_I1p = nullptr; }
		if (d_I2) { cudaFree(d_I2); d_I2 = nullptr; }
		if (d_I1) { cudaFree(d_I1); d_I1 = nullptr; }
		use_resident_vols = false;
		if (d_pencils) { cudaFree(d_pencils); d_pencils = nullptr; }
		if (d_sphere_tpl) { cudaFree(d_sphere_tpl); d_sphere_tpl = nullptr; }
		if (d_FTsum) { cudaFree(d_FTsum); d_FTsum = nullptr; }

		if (h_pin_fsc_w) { cudaFreeHost(h_pin_fsc_w); h_pin_fsc_w = nullptr; }
		if (h_pin_fsc_accum) { cudaFreeHost(h_pin_fsc_accum); h_pin_fsc_accum = nullptr; }
		if (h_pin_out_legacy) { cudaFreeHost(h_pin_out_legacy); h_pin_out_legacy = nullptr; }
		if (h_pin_out[1]) { cudaFreeHost(h_pin_out[1]); h_pin_out[1] = nullptr; }
		if (h_pin_out[0]) { cudaFreeHost(h_pin_out[0]); h_pin_out[0] = nullptr; }
		if (h_pin_b2p) { cudaFreeHost(h_pin_b2p); h_pin_b2p = nullptr; }
		if (h_pin_b1p) { cudaFreeHost(h_pin_b1p); h_pin_b1p = nullptr; }
		if (h_pin_b2) { cudaFreeHost(h_pin_b2); h_pin_b2 = nullptr; }
		if (h_pin_b1) { cudaFreeHost(h_pin_b1); h_pin_b1 = nullptr; }

		if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
		cudaGetLastError();
		dev_id = -1;
	}

	~LocresGpuWorker() { destroy(); }
};

bool initLocresWorker(
	LocresGpuWorker &w,
	int target_dev_id,
	int N,
	int L_max,
	int L_tpl,
	int B_z,
	int num_fwd_pencils,
	int fast_mode,
	int mpi_size,
	size_t max_points_hint,
	const std::vector<int2> &h_pencils,
	const RFLOAT *h_I1,
	const RFLOAT *h_I2,
	const RFLOAT *h_I1p,
	const RFLOAT *h_I2p,
	const Complex *h_FTsum,
	const double *h_sphere_tpl,
	size_t min_free_bytes,
	std::string &fail_reason)
{
	ScopedCudaDeviceGuard dev_guard(true, target_dev_id);
	if (!dev_guard.ok())
	{
		fail_reason = "cudaSetDevice failed on GPU " + std::to_string(target_dev_id);
		return false;
	}

	CudaDeviceSemGuard sem_guard;
	if (mpi_size > 1)
	{
		if (!sem_guard.lock(target_dev_id, PP_SEM_MAGIC))
		{
			fail_reason = "Failed to acquire GPU semaphore on GPU " + std::to_string(target_dev_id);
			return false;
		}
	}

	w.dev_id = target_dev_id;
	w.N = N;
	w.H = N / 2 + 1;
	w.L_max = L_max;
	w.B_z = B_z;
	w.y_batch = L_max * w.H;
	w.bbox_elems = static_cast<size_t>(L_max) * static_cast<size_t>(L_max) * static_cast<size_t>(L_max);

	const int H = w.H;
	const long long int L_max_rows = static_cast<long long int>(L_max) * static_cast<long long int>(L_max);
	const long long int y_batch = static_cast<long long int>(w.y_batch);

	if (cudaStreamCreate(&w.stream) != cudaSuccess ||
		cudaEventCreateWithFlags(&w.ev_fwd_done, cudaEventDisableTiming) != cudaSuccess ||
		cudaEventCreateWithFlags(&w.ev_inv_done, cudaEventDisableTiming) != cudaSuccess)
	{
		fail_reason = "cudaStreamCreate/cudaEventCreate failed";
		w.destroy();
		return false;
	}

	// Build batched 1D FP64 cuFFT plans with manual workspace allocation BEFORE memory check
	long long int n1[1] = { N };
	long long int r_embed[1] = { N };
	long long int c_embed_h[1] = { H };
	long long int c_embed_n[1] = { N };
	size_t ws_x_d2z = 0, ws_x_z2d = 0;

	if (cufftCreate(&w.plan_x_d2z) != CUFFT_SUCCESS) { fail_reason = "cufftCreate(x_d2z) failed"; w.destroy(); return false; }
	w.has_x_d2z = true;
	if (cufftSetAutoAllocation(w.plan_x_d2z, 0) != CUFFT_SUCCESS ||
		cufftMakePlanMany64(w.plan_x_d2z, 1, n1, r_embed, 1, N, c_embed_h, 1, H, CUFFT_D2Z, L_max_rows, &ws_x_d2z) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftMakePlanMany64(x_d2z) failed";
		w.destroy();
		return false;
	}

	if (cufftCreate(&w.plan_x_z2d) != CUFFT_SUCCESS) { fail_reason = "cufftCreate(x_z2d) failed"; w.destroy(); return false; }
	w.has_x_z2d = true;
	if (cufftSetAutoAllocation(w.plan_x_z2d, 0) != CUFFT_SUCCESS ||
		cufftMakePlanMany64(w.plan_x_z2d, 1, n1, c_embed_h, 1, H, r_embed, 1, N, CUFFT_Z2D, L_max_rows, &ws_x_z2d) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftMakePlanMany64(x_z2d) failed";
		w.destroy();
		return false;
	}

	// Collect deduplicated sorted 1D CUFFT_Z2Z batch sizes sharing d_work:
	// - Legacy mode (0): only B_z and y_batch
	// - Fast mode (1/2): power-of-2 buckets (64, 256, 512, 1024, 2048, 4096, 8192)
	//   plus B_z, exact forward tail (num_fwd_pencils % B_z), and y_batch.
	std::vector<int> z2z_batches;
	const int max_z2z_batch = std::max(B_z, w.y_batch);
	z2z_batches.push_back(B_z);
	z2z_batches.push_back(w.y_batch);
	if (fast_mode >= 1)
	{
		const int pow2_buckets[] = { 64, 256, 512, 1024, 2048, 4096, 8192 };
		for (int b : pow2_buckets)
		{
			if (b > 0 && b <= max_z2z_batch)
				z2z_batches.push_back(b);
		}
		const int fwd_tail = (B_z > 0) ? (num_fwd_pencils % B_z) : 0;
		if (fwd_tail > 0 && fwd_tail <= max_z2z_batch)
			z2z_batches.push_back(fwd_tail);
	}
	std::sort(z2z_batches.begin(), z2z_batches.end());
	z2z_batches.erase(std::unique(z2z_batches.begin(), z2z_batches.end()), z2z_batches.end());

	size_t ws_max = std::max(ws_x_d2z, ws_x_z2d);
	w.z2z_plans.reserve(z2z_batches.size());
	for (int b : z2z_batches)
	{
		cufftHandle ph = 0;
		size_t ws_b = 0;
		if (cufftCreate(&ph) != CUFFT_SUCCESS)
		{
			fail_reason = "cufftCreate(z2z bucket) failed";
			w.destroy();
			return false;
		}
		if (cufftSetAutoAllocation(ph, 0) != CUFFT_SUCCESS ||
			cufftMakePlanMany64(ph, 1, n1, c_embed_n, 1, N, c_embed_n, 1, N, CUFFT_Z2Z, static_cast<long long int>(b), &ws_b) != CUFFT_SUCCESS)
		{
			cufftDestroy(ph);
			fail_reason = "cufftMakePlanMany64(z2z bucket) failed";
			w.destroy();
			return false;
		}
		w.z2z_plans.push_back({ b, ph });
		if (b == w.y_batch) w.plan_y_z2z = ph;
		if (b == B_z)       w.plan_z_z2z = ph;
		ws_max = std::max(ws_max, ws_b);
	}

	const size_t ftsum_elems = static_cast<size_t>(N) * static_cast<size_t>(N) * static_cast<size_t>(H);
	const size_t ftsum_bytes = ftsum_elems * sizeof(cufftDoubleComplex);
	const size_t tpl_bytes = static_cast<size_t>(L_tpl) * static_cast<size_t>(L_tpl) * static_cast<size_t>(L_tpl) * sizeof(double);
	const size_t pencils_bytes = std::max<size_t>(1, h_pencils.size()) * sizeof(int2);
	const size_t bbox_bytes = w.bbox_elems * sizeof(double);
	const size_t x_real_bytes = static_cast<size_t>(L_max_rows) * static_cast<size_t>(N) * sizeof(double);
	const size_t x_freq_bytes = static_cast<size_t>(L_max_rows) * static_cast<size_t>(H) * sizeof(cufftDoubleComplex);
	const size_t y_bytes = static_cast<size_t>(y_batch) * static_cast<size_t>(N) * sizeof(cufftDoubleComplex);
	const size_t z_bytes = static_cast<size_t>(B_z) * static_cast<size_t>(N) * sizeof(cufftDoubleComplex);

	size_t mem_free = 0, mem_tot = 0;
	const bool has_margin = (cudaMemGetInfo(&mem_free, &mem_tot) == cudaSuccess)
	                     && (mem_free > PP_BASE_VRAM_MARGIN)
	                     && ((mem_free - PP_BASE_VRAM_MARGIN) > min_free_bytes);
	const size_t avail_vram = has_margin ? (mem_free - PP_BASE_VRAM_MARGIN - min_free_bytes) : 0;

	// Choose batch size M (1 in legacy mode, up to LOCRES_MAX_BATCH=16 in fast mode, sized to fit scratch)
	int M = 1;
	if (fast_mode >= 1)
	{
		M = std::min<int>(LOCRES_MAX_BATCH, std::max<int>(1, static_cast<int>(std::min<size_t>(max_points_hint, static_cast<size_t>(LOCRES_MAX_BATCH)))));
	}
	auto calcScratchReq = [&](int batch_m) -> size_t {
		const size_t accum_b = static_cast<size_t>(batch_m) * static_cast<size_t>(6 * H) * sizeof(double);
		const size_t fsc_w_b = static_cast<size_t>(batch_m) * static_cast<size_t>(H) * sizeof(double);
		const size_t out_b = static_cast<size_t>(batch_m) * bbox_bytes;
		// Reserve 4 * bbox_bytes conservatively for bbox input staging fallback
		return ftsum_bytes + tpl_bytes + pencils_bytes + 4 * bbox_bytes + out_b
		     + x_real_bytes + x_freq_bytes + 2 * y_bytes + 2 * z_bytes
		     + accum_b + fsc_w_b + ws_max;
	};
	while (M > 1 && (static_cast<size_t>(M) * bbox_bytes > LOCRES_BATCH_OUT_CAP_BYTES ||
	                 calcScratchReq(M) > avail_vram ||
	                 static_cast<size_t>(M) * bbox_bytes > avail_vram / 8ULL))
	{
		M = std::max(1, M / 2);
	}
	w.M = M;

	const size_t accum_bytes = static_cast<size_t>(M) * static_cast<size_t>(6 * H) * sizeof(double);
	const size_t fsc_w_bytes = static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(double);
	const size_t b_out_bytes = static_cast<size_t>(M) * bbox_bytes;
	const size_t total_req = calcScratchReq(M);

	if (!has_margin || total_req >= avail_vram)
	{
		fail_reason = "Insufficient GPU memory on GPU " + std::to_string(target_dev_id)
		            + " (need " + std::to_string(total_req >> 20) + " MiB, free " + std::to_string(mem_free >> 20) + " MiB)";
		w.destroy();
		return false;
	}

	// Allocate core worker scratch
	if (cudaMalloc(&w.d_FTsum, ftsum_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_sphere_tpl, tpl_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_pencils, pencils_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_b_out, b_out_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_x_real, x_real_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_x_freq, x_freq_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_y1, y_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_y2, y_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_z1, z_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_z2, z_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_fsc_accum, accum_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_fsc_w, fsc_w_bytes) != cudaSuccess ||
		(ws_max > 0 && cudaMalloc(&w.d_work, ws_max) != cudaSuccess))
	{
		fail_reason = "cudaMalloc failed on GPU " + std::to_string(target_dev_id);
		w.destroy();
		return false;
	}

	// VRAM-gated resident 4-volume upload (I1, I2, I1p, I2p in native RFLOAT):
	// Enable when 4 * N^3 * sizeof(RFLOAT) <= 55% of free VRAM remaining after worker scratch.
	const size_t vol_elems = static_cast<size_t>(N) * static_cast<size_t>(N) * static_cast<size_t>(N);
	const size_t vol_bytes = vol_elems * sizeof(RFLOAT);
	const size_t vol4_bytes = 4ULL * vol_bytes;
	if (fast_mode >= 1)
	{
		size_t cur_free = 0, cur_tot = 0;
		const size_t rem_est = avail_vram - total_req;
		size_t rem_avail = rem_est;
		if (cudaMemGetInfo(&cur_free, &cur_tot) == cudaSuccess &&
			cur_free > PP_BASE_VRAM_MARGIN &&
			(cur_free - PP_BASE_VRAM_MARGIN) > min_free_bytes)
		{
			rem_avail = std::min(rem_est, cur_free - PP_BASE_VRAM_MARGIN - min_free_bytes);
		}
		if (vol4_bytes <= (rem_avail / 100ULL) * 55ULL)
		{
			if (cudaMalloc(&w.d_I1, vol_bytes) == cudaSuccess &&
				cudaMalloc(&w.d_I2, vol_bytes) == cudaSuccess &&
				cudaMalloc(&w.d_I1p, vol_bytes) == cudaSuccess &&
				cudaMalloc(&w.d_I2p, vol_bytes) == cudaSuccess)
			{
				w.use_resident_vols = true;
			}
			else
			{
				if (w.d_I2p) { cudaFree(w.d_I2p); w.d_I2p = nullptr; }
				if (w.d_I1p) { cudaFree(w.d_I1p); w.d_I1p = nullptr; }
				if (w.d_I2)  { cudaFree(w.d_I2);  w.d_I2 = nullptr; }
				if (w.d_I1)  { cudaFree(w.d_I1);  w.d_I1 = nullptr; }
				cudaGetLastError();
				w.use_resident_vols = false;
			}
		}
	}

	// Allocate bbox staging buffers if needed (!use_resident_vols or legacy/self-check mode)
	const bool need_bbox_staging = (!w.use_resident_vols) || (fast_mode != 1);
	if (need_bbox_staging)
	{
		const size_t pin_b_bytes = (!w.use_resident_vols ? static_cast<size_t>(M) : 1ULL) * bbox_bytes;
		if (cudaMalloc(&w.d_b1, bbox_bytes) != cudaSuccess ||
			cudaMalloc(&w.d_b2, bbox_bytes) != cudaSuccess ||
			cudaMalloc(&w.d_b1p, bbox_bytes) != cudaSuccess ||
			cudaMalloc(&w.d_b2p, bbox_bytes) != cudaSuccess)
		{
			fail_reason = "cudaMalloc(bbox staging) failed on GPU " + std::to_string(target_dev_id);
			w.destroy();
			return false;
		}
		if (cudaMallocHost(&w.h_pin_b1, pin_b_bytes) != cudaSuccess ||
			cudaMallocHost(&w.h_pin_b2, pin_b_bytes) != cudaSuccess ||
			cudaMallocHost(&w.h_pin_b1p, pin_b_bytes) != cudaSuccess ||
			cudaMallocHost(&w.h_pin_b2p, pin_b_bytes) != cudaSuccess)
		{
			fail_reason = "cudaMallocHost(bbox staging) failed";
			w.destroy();
			return false;
		}
	}

	if (cudaMallocHost(&w.h_pin_out[0], b_out_bytes) != cudaSuccess ||
		(fast_mode >= 1 && cudaMallocHost(&w.h_pin_out[1], b_out_bytes) != cudaSuccess) ||
		(fast_mode == 2 && cudaMallocHost(&w.h_pin_out_legacy, bbox_bytes) != cudaSuccess) ||
		cudaMallocHost(&w.h_pin_fsc_accum, accum_bytes) != cudaSuccess ||
		(fast_mode >= 1 && cudaMallocHost(&w.h_pin_fsc_w, fsc_w_bytes) != cudaSuccess))
	{
		fail_reason = "cudaMallocHost failed";
		w.destroy();
		return false;
	}

	if (ws_max > 0)
	{
		if (cufftSetWorkArea(w.plan_x_d2z, w.d_work) != CUFFT_SUCCESS ||
			cufftSetWorkArea(w.plan_x_z2d, w.d_work) != CUFFT_SUCCESS)
		{
			fail_reason = "cufftSetWorkArea(x) failed";
			w.destroy();
			return false;
		}
		for (auto &zp : w.z2z_plans)
		{
			if (cufftSetWorkArea(zp.plan, w.d_work) != CUFFT_SUCCESS)
			{
				fail_reason = "cufftSetWorkArea(z2z) failed";
				w.destroy();
				return false;
			}
		}
	}

	if (cufftSetStream(w.plan_x_d2z, w.stream) != CUFFT_SUCCESS ||
		cufftSetStream(w.plan_x_z2d, w.stream) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftSetStream(x) failed";
		w.destroy();
		return false;
	}
	for (auto &zp : w.z2z_plans)
	{
		if (cufftSetStream(zp.plan, w.stream) != CUFFT_SUCCESS)
		{
			fail_reason = "cufftSetStream(z2z) failed";
			w.destroy();
			return false;
		}
	}

	// Zero scratch arrays ONCE at init so padded/trailing entries (including dz >= Lz in d_y1/d_y2)
	// never contain uninitialized NaNs.
	if (cudaMemsetAsync(w.d_x_real, 0, x_real_bytes, w.stream) != cudaSuccess ||
		cudaMemsetAsync(w.d_x_freq, 0, x_freq_bytes, w.stream) != cudaSuccess ||
		cudaMemsetAsync(w.d_y1, 0, y_bytes, w.stream) != cudaSuccess ||
		cudaMemsetAsync(w.d_y2, 0, y_bytes, w.stream) != cudaSuccess ||
		cudaMemsetAsync(w.d_z1, 0, z_bytes, w.stream) != cudaSuccess ||
		cudaMemsetAsync(w.d_z2, 0, z_bytes, w.stream) != cudaSuccess)
	{
		fail_reason = "cudaMemsetAsync failed";
		w.destroy();
		return false;
	}

	// Upload static FTsum, sphere template, sorted pencil list, and optional resident volumes
	if (sizeof(Complex) == sizeof(cufftDoubleComplex))
	{
		if (cudaMemcpyAsync(w.d_FTsum, h_FTsum, ftsum_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess)
		{
			fail_reason = "cudaMemcpyAsync(FTsum) failed";
			w.destroy();
			return false;
		}
	}
	else
	{
		std::vector<cufftDoubleComplex> tmp_ft(ftsum_elems);
		for (size_t i = 0; i < ftsum_elems; i++)
		{
			tmp_ft[i].x = static_cast<double>(h_FTsum[i].real);
			tmp_ft[i].y = static_cast<double>(h_FTsum[i].imag);
		}
		if (cudaMemcpy(w.d_FTsum, tmp_ft.data(), ftsum_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
		{
			fail_reason = "cudaMemcpy(FTsum fp32->fp64) failed";
			w.destroy();
			return false;
		}
	}

	if (w.use_resident_vols)
	{
		if (cudaMemcpyAsync(w.d_I1,  h_I1,  vol_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess ||
			cudaMemcpyAsync(w.d_I2,  h_I2,  vol_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess ||
			cudaMemcpyAsync(w.d_I1p, h_I1p, vol_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess ||
			cudaMemcpyAsync(w.d_I2p, h_I2p, vol_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess)
		{
			fail_reason = "Resident 4-volume H2D upload failed on GPU " + std::to_string(target_dev_id);
			w.destroy();
			return false;
		}
	}

	if (cudaMemcpyAsync(w.d_sphere_tpl, h_sphere_tpl, tpl_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess ||
		(!h_pencils.empty() && cudaMemcpyAsync(w.d_pencils, h_pencils.data(), pencils_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess) ||
		cudaStreamSynchronize(w.stream) != cudaSuccess)
	{
		fail_reason = "Static H2D upload failed on GPU " + std::to_string(target_dev_id);
		w.destroy();
		return false;
	}

	return true;
}

inline void stagePointBboxesToPinned(
	const RFLOAT *h_I1, const RFLOAT *h_I2, const RFLOAT *h_I1p, const RFLOAT *h_I2p,
	size_t N_sz, size_t NN_sz,
	int z0, int y0, int x0, int Lz, int Ly, int Lx,
	double *dst_b1, double *dst_b2, double *dst_b1p, double *dst_b2p)
{
	for (int dz = 0; dz < Lz; dz++)
	{
		const size_t z_base = static_cast<size_t>(z0 + dz) * NN_sz;
		for (int dy = 0; dy < Ly; dy++)
		{
			const size_t src_off = z_base + static_cast<size_t>(y0 + dy) * N_sz + static_cast<size_t>(x0);
			const size_t dst_off = (static_cast<size_t>(dz) * static_cast<size_t>(Ly) + static_cast<size_t>(dy)) * static_cast<size_t>(Lx);
			if (sizeof(RFLOAT) == sizeof(double))
			{
				std::memcpy(dst_b1  + dst_off, h_I1  + src_off, static_cast<size_t>(Lx) * sizeof(double));
				std::memcpy(dst_b2  + dst_off, h_I2  + src_off, static_cast<size_t>(Lx) * sizeof(double));
				std::memcpy(dst_b1p + dst_off, h_I1p + src_off, static_cast<size_t>(Lx) * sizeof(double));
				std::memcpy(dst_b2p + dst_off, h_I2p + src_off, static_cast<size_t>(Lx) * sizeof(double));
			}
			else
			{
				for (int dx = 0; dx < Lx; dx++)
				{
					dst_b1[dst_off + dx]  = static_cast<double>(h_I1[src_off + dx]);
					dst_b2[dst_off + dx]  = static_cast<double>(h_I2[src_off + dx]);
					dst_b1p[dst_off + dx] = static_cast<double>(h_I1p[src_off + dx]);
					dst_b2p[dst_off + dx] = static_cast<double>(h_I2p[src_off + dx]);
				}
			}
		}
	}
}

inline void computeFscFromAccum(const double *accum_3h, int H, std::vector<RFLOAT> &fsc_out)
{
	fsc_out.resize(static_cast<size_t>(H));
	const double *num  = accum_3h;
	const double *den1 = accum_3h + H;
	const double *den2 = accum_3h + 2 * H;
	for (int s = 0; s < H; s++)
	{
		fsc_out[static_cast<size_t>(s)] = static_cast<RFLOAT>(num[s] / std::sqrt(den1[s] * den2[s]));
	}
}

inline void computeLocresFilterFromFscs(
	const CudaLocresConfig &cfg,
	int N, int H,
	const std::vector<long long> &h_pencil_d2,
	CudaLocresPointResult &res,
	double *fsc_w_out,
	LocresFilterParams &fp_out)
{
	fp_out = LocresFilterParams();

	// Exact calculateFSCtrue
	if (H > 0)
	{
		if (res.fsc_masked[0] <= static_cast<RFLOAT>(0.0))
			res.fsc_masked[0] = static_cast<RFLOAT>(1.0);
		if (res.fsc_random_masked[0] <= static_cast<RFLOAT>(0.0))
			res.fsc_random_masked[0] = static_cast<RFLOAT>(1.0);
	}
	res.fsc_true.resize(static_cast<size_t>(H));
	for (int i = 0; i < H; i++)
	{
		if (i < cfg.randomize_at + 2)
		{
			res.fsc_true[static_cast<size_t>(i)] = res.fsc_masked[static_cast<size_t>(i)];
		}
		else
		{
			const RFLOAT fsct = res.fsc_masked[static_cast<size_t>(i)];
			const RFLOAT fscn = res.fsc_random_masked[static_cast<size_t>(i)];
			res.fsc_true[static_cast<size_t>(i)] = (fsct - fscn) / (static_cast<RFLOAT>(1.0) - fscn);
		}
	}

	// Exact local_resol (float matching stock postprocessing.cpp)
	float local_resol = 999.f;
	for (int i = 0; i < H; i++)
	{
		if (res.fsc_true[static_cast<size_t>(i)] < static_cast<RFLOAT>(0.143))
			break;
		local_resol = (i > 0)
			? static_cast<float>(static_cast<RFLOAT>(N) * static_cast<RFLOAT>(cfg.angpix) / static_cast<RFLOAT>(i))
			: 999.f;
	}
	local_resol = std::min<float>(static_cast<float>(cfg.locres_minres), local_resol);
	res.local_resol = local_resol;

	// Exact applyFscWeighting + lowPassFilterMap parameters & combined r2_cut
	int ires_max = 0;
	for (int i = 0; i < H; i++)
	{
		if (res.fsc_true[static_cast<size_t>(i)] < static_cast<RFLOAT>(0.0001))
			break;
		ires_max = i;
	}
	for (int i = 0; i <= ires_max; i++)
	{
		const double fsc = static_cast<double>(res.fsc_true[static_cast<size_t>(i)]);
		fsc_w_out[i] = (fsc > 0.0) ? std::sqrt((2.0 * fsc) / (1.0 + fsc)) : 0.0;
	}
	for (int i = ires_max + 1; i < H; i++)
		fsc_w_out[i] = 0.0;

	const long long r2_fsc_max = static_cast<long long>(ires_max) * static_cast<long long>(ires_max) + static_cast<long long>(ires_max);

	const int ires_filter = ROUND((static_cast<double>(N) * cfg.angpix) / static_cast<double>(local_resol));
	const int edge_half = cfg.filter_edge_width / 2;
	const double edge_low = std::max(0.0, static_cast<double>(ires_filter - edge_half) / static_cast<double>(N));
	const double edge_high = std::min(static_cast<double>(H), static_cast<double>(ires_filter + edge_half) / static_cast<double>(N));
	const double edge_width = edge_high - edge_low;

	long long r2_cut = -1;
	if (edge_high >= 0.0)
	{
		const double hi_lim = std::min(
			static_cast<double>(H),
			std::max(0.0, edge_high * static_cast<double>(N) * (1.0 + 1e-12) + 1e-9));
		const long long r2_lp_max = static_cast<long long>(std::ceil(hi_lim * hi_lim));
		r2_cut = std::min(r2_fsc_max, r2_lp_max);
	}

	fp_out.ires_max = ires_max;
	fp_out.edge_low = edge_low;
	fp_out.edge_high = edge_high;
	fp_out.edge_width = edge_width;
	fp_out.r2_cut = r2_cut;

	if (r2_cut >= 0)
	{
		const auto it = std::upper_bound(h_pencil_d2.begin(), h_pencil_d2.end(), r2_cut);
		const int num_inv_pencils = static_cast<int>(it - h_pencil_d2.begin());
		if (num_inv_pencils > 0)
		{
			fp_out.num_inv_pencils = num_inv_pencils;
			int kx_max = std::min(H - 1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(r2_cut)))));
			while (kx_max + 1 < H && static_cast<long long>(kx_max + 1) * static_cast<long long>(kx_max + 1) <= r2_cut)
				kx_max++;
			fp_out.kx_max = kx_max;
		}
		else
		{
			fp_out.r2_cut = -1;
			fp_out.num_inv_pencils = 0;
			fp_out.kx_max = -1;
		}
	}
}

bool execZ2ZBatched(
	const LocresGpuWorker &w,
	cufftDoubleComplex *d_ptr,
	int count,
	int buf_cap,
	int direction)
{
	if (count <= 0)
		return true;

	int ceil_idx = -1;
	for (size_t i = 0; i < w.z2z_plans.size(); i++)
	{
		const int b = w.z2z_plans[i].batch;
		if (b >= count && b <= buf_cap)
		{
			ceil_idx = static_cast<int>(i);
			break;
		}
	}
	if (ceil_idx < 0)
		return false;

	const int b_ceil = w.z2z_plans[static_cast<size_t>(ceil_idx)].batch;
	if (b_ceil == count || b_ceil - count <= 256)
	{
		return cufftExecZ2Z(w.z2z_plans[static_cast<size_t>(ceil_idx)].plan, d_ptr, d_ptr, direction) == CUFFT_SUCCESS;
	}

	// Try a 2-chunk split if it saves >= 15% total FFT rows while remaining within buf_cap
	int p1_idx = -1;
	for (int i = ceil_idx - 1; i >= 0; i--)
	{
		if (w.z2z_plans[static_cast<size_t>(i)].batch <= count)
		{
			p1_idx = i;
			break;
		}
	}
	if (p1_idx >= 0)
	{
		const int b1 = w.z2z_plans[static_cast<size_t>(p1_idx)].batch;
		const int rem = count - b1;
		int p2_idx = -1;
		for (size_t i = 0; i < w.z2z_plans.size(); i++)
		{
			const int b2 = w.z2z_plans[i].batch;
			if (b2 >= rem && b1 + b2 <= buf_cap)
			{
				p2_idx = static_cast<int>(i);
				break;
			}
		}
		if (p2_idx >= 0)
		{
			const int b2 = w.z2z_plans[static_cast<size_t>(p2_idx)].batch;
			if (static_cast<long long>(b1 + b2) * 100LL <= static_cast<long long>(b_ceil) * 85LL)
			{
				if (cufftExecZ2Z(w.z2z_plans[static_cast<size_t>(p1_idx)].plan, d_ptr, d_ptr, direction) != CUFFT_SUCCESS)
					return false;
				cufftDoubleComplex *d_ptr2 = d_ptr + static_cast<size_t>(b1) * static_cast<size_t>(w.N);
				return cufftExecZ2Z(w.z2z_plans[static_cast<size_t>(p2_idx)].plan, d_ptr2, d_ptr2, direction) == CUFFT_SUCCESS;
			}
		}
	}

	return cufftExecZ2Z(w.z2z_plans[static_cast<size_t>(ceil_idx)].plan, d_ptr, d_ptr, direction) == CUFFT_SUCCESS;
}

// Fast async forward pair (no sync, no cudaMemset on d_y1/d_y2, bucketed Y/Z FFTs,
// direct resident-volume read when w.use_resident_vols is true).
bool enqueueLocresForwardPairFast(
	LocresGpuWorker &w,
	const RFLOAT *d_vol1,
	const RFLOAT *d_vol2,
	const double *h_pin_map1,
	const double *h_pin_map2,
	int z0, int z1, int y0, int x0, int x1,
	int Lz, int Ly, int Lx,
	int dz_off, int dy_off, int dx_off,
	int L_tpl,
	double inv_n3,
	int num_fwd_pencils,
	double *d_fsc_accum_dst)
{
	const int N = w.N;
	const int H = w.H;
	const int L_max = w.L_max;
	const int L_max_rows = L_max * L_max;
	const int threads = 256;
	const int blocks_x = static_cast<int>(std::min<size_t>((static_cast<size_t>(L_max_rows) * static_cast<size_t>(N) + threads - 1) / threads, 65535ULL));
	const dim3 block_tr(16, 16, 1);
	const dim3 grid_pad((N + 15) / 16, (H + 15) / 16, Lz);
	const size_t bb_bytes = static_cast<size_t>(Lz) * static_cast<size_t>(Ly) * static_cast<size_t>(Lx) * sizeof(double);

	// Map 1: Stage 1 (X D2Z) -> Fused zero-pad transpose to d_y1 -> Stage 2 (bucketed Y Z2Z)
	if (w.use_resident_vols)
	{
		k_padMaskVolX<<<blocks_x, threads, 0, w.stream>>>(
			d_vol1, w.d_sphere_tpl, w.d_x_real, N, L_max_rows, z0, y0, x0, x1, Lz, Ly, dz_off, dy_off, dx_off, L_tpl, inv_n3);
	}
	else
	{
		if (cudaMemcpyAsync(w.d_b1, h_pin_map1, bb_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess)
			return false;
		k_padMaskBboxX<<<blocks_x, threads, 0, w.stream>>>(
			w.d_b1, w.d_sphere_tpl, w.d_x_real, N, L_max_rows, Lz, Ly, Lx, x0, x1, dz_off, dy_off, dx_off, L_tpl, inv_n3);
	}
	if (cudaGetLastError() != cudaSuccess) return false;
	if (cufftExecD2Z(w.plan_x_d2z, w.d_x_real, w.d_x_freq) != CUFFT_SUCCESS) return false;
	k_scatterPadXtoY<<<grid_pad, block_tr, 0, w.stream>>>(w.d_x_freq, w.d_y1, N, H, Lz, Ly, y0);
	if (cudaGetLastError() != cudaSuccess) return false;
	if (!execZ2ZBatched(w, w.d_y1, Lz * H, w.y_batch, CUFFT_FORWARD)) return false;

	// Map 2: Stage 1 (X D2Z) -> Fused zero-pad transpose to d_y2 -> Stage 2 (bucketed Y Z2Z)
	if (w.use_resident_vols)
	{
		k_padMaskVolX<<<blocks_x, threads, 0, w.stream>>>(
			d_vol2, w.d_sphere_tpl, w.d_x_real, N, L_max_rows, z0, y0, x0, x1, Lz, Ly, dz_off, dy_off, dx_off, L_tpl, inv_n3);
	}
	else
	{
		if (cudaMemcpyAsync(w.d_b2, h_pin_map2, bb_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess)
			return false;
		k_padMaskBboxX<<<blocks_x, threads, 0, w.stream>>>(
			w.d_b2, w.d_sphere_tpl, w.d_x_real, N, L_max_rows, Lz, Ly, Lx, x0, x1, dz_off, dy_off, dx_off, L_tpl, inv_n3);
	}
	if (cudaGetLastError() != cudaSuccess) return false;
	if (cufftExecD2Z(w.plan_x_d2z, w.d_x_real, w.d_x_freq) != CUFFT_SUCCESS) return false;
	k_scatterPadXtoY<<<grid_pad, block_tr, 0, w.stream>>>(w.d_x_freq, w.d_y2, N, H, Lz, Ly, y0);
	if (cudaGetLastError() != cudaSuccess) return false;
	if (!execZ2ZBatched(w, w.d_y2, Lz * H, w.y_batch, CUFFT_FORWARD)) return false;

	// Stage 3: Bucketed Z CUFFT_Z2Z + Fused FP64 Shared-Mem getFSC
	for (int p0 = 0; p0 < num_fwd_pencils; p0 += w.B_z)
	{
		const int chunk_n = std::min(w.B_z, num_fwd_pencils - p0);
		const size_t chunk_elems = static_cast<size_t>(chunk_n) * static_cast<size_t>(N);
		const int blocks_g = static_cast<int>(std::min<size_t>((chunk_elems + threads - 1) / threads, 65535ULL));

		k_gatherYtoZPair<<<blocks_g, threads, 0, w.stream>>>(
			w.d_y1, w.d_y2, w.d_z1, w.d_z2, w.d_pencils, p0, chunk_n, N, H, z0, z1);
		if (cudaGetLastError() != cudaSuccess) return false;

		if (!execZ2ZBatched(w, w.d_z1, chunk_n, w.B_z, CUFFT_FORWARD)) return false;
		if (!execZ2ZBatched(w, w.d_z2, chunk_n, w.B_z, CUFFT_FORWARD)) return false;

		if (H <= LOCRES_SHMEM_SHELLS)
		{
			const int blocks_fsc = static_cast<int>(std::min<size_t>((chunk_elems + threads - 1) / threads, 256ULL));
			k_fusedFscAccumShared<<<blocks_fsc, threads, 0, w.stream>>>(
				w.d_z1, w.d_z2, w.d_pencils, p0, chunk_n, N, H, d_fsc_accum_dst);
		}
		else
		{
			k_fusedFscAccumGlobal<<<blocks_g, threads, 0, w.stream>>>(
				w.d_z1, w.d_z2, w.d_pencils, p0, chunk_n, N, H, d_fsc_accum_dst);
		}
		if (cudaGetLastError() != cudaSuccess) return false;
	}

	return true;
}

// Fast async inverse transform (no sync, kx-major pruned d_y1 zeroing & bucketed Z/Y IFFTs).
bool enqueueLocresInverseFast(
	LocresGpuWorker &w,
	const double *d_fsc_w_pt,
	const LocresFilterParams &fp,
	int z0, int y0, int x0,
	int Lz, int Ly, int Lx,
	double *d_b_out_pt,
	double *h_pin_out_pt)
{
	if (fp.r2_cut < 0 || fp.num_inv_pencils <= 0 || fp.kx_max < 0)
		return true;

	const int N = w.N;
	const int H = w.H;
	const int threads = 256;
	const int inv_y_rows = (fp.kx_max + 1) * Lz;
	const size_t inv_y_bytes = static_cast<size_t>(inv_y_rows) * static_cast<size_t>(N) * sizeof(cufftDoubleComplex);

	// Zero ONLY [0..kx_max] x [0..Lz) x [0..N)
	if (cudaMemsetAsync(w.d_y1, 0, inv_y_bytes, w.stream) != cudaSuccess)
		return false;

	// Inverse Stage 1: Fused filter on FTsum -> bucketed 1D Z CUFFT_INVERSE -> scatter kx-major into d_y1
	for (int p0 = 0; p0 < fp.num_inv_pencils; p0 += w.B_z)
	{
		const int chunk_n = std::min(w.B_z, fp.num_inv_pencils - p0);
		const size_t chunk_elems = static_cast<size_t>(chunk_n) * static_cast<size_t>(N);
		const int blocks_z = static_cast<int>(std::min<size_t>((chunk_elems + threads - 1) / threads, 65535ULL));

		k_gatherFilterFTsumToZ<<<blocks_z, threads, 0, w.stream>>>(
			w.d_FTsum, d_fsc_w_pt, w.d_pencils, w.d_z1, p0, chunk_n, N, H,
			fp.ires_max, fp.r2_cut, fp.edge_low, fp.edge_high, fp.edge_width);
		if (cudaGetLastError() != cudaSuccess) return false;

		if (!execZ2ZBatched(w, w.d_z1, chunk_n, w.B_z, CUFFT_INVERSE)) return false;

		const size_t sc_elems = static_cast<size_t>(chunk_n) * static_cast<size_t>(Lz);
		const int blocks_sc = static_cast<int>(std::min<size_t>((sc_elems + threads - 1) / threads, 65535ULL));
		k_scatterZtoY_kxMajor<<<blocks_sc, threads, 0, w.stream>>>(
			w.d_z1, w.d_y1, w.d_pencils, p0, chunk_n, N, z0, Lz);
		if (cudaGetLastError() != cudaSuccess) return false;
	}

	// Inverse Stage 2: Bucketed 1D Y CUFFT_INVERSE ONLY on (kx_max + 1) * Lz rows
	if (!execZ2ZBatched(w, w.d_y1, inv_y_rows, w.y_batch, CUFFT_INVERSE)) return false;

	// Inverse Stage 3: kx-major tiled gather into d_x_freq (zeroing kx > kx_max) -> X Z2D -> extract bbox
	const dim3 block_tr(16, 16, 1);
	const dim3 grid_tr((Ly + 15) / 16, (H + 15) / 16, Lz);
	k_gatherYtoX_kxMajor<<<grid_tr, block_tr, 0, w.stream>>>(
		w.d_y1, w.d_x_freq, N, H, fp.kx_max, Lz, Ly, y0);
	if (cudaGetLastError() != cudaSuccess) return false;

	if (cufftExecZ2D(w.plan_x_z2d, w.d_x_freq, w.d_x_real) != CUFFT_SUCCESS) return false;

	const size_t bb_elems = static_cast<size_t>(Lz) * static_cast<size_t>(Ly) * static_cast<size_t>(Lx);
	const int blocks_bb = static_cast<int>(std::min<size_t>((bb_elems + threads - 1) / threads, 65535ULL));
	k_extractBboxX<<<blocks_bb, threads, 0, w.stream>>>(w.d_x_real, d_b_out_pt, N, Lz, Ly, Lx, x0);
	if (cudaGetLastError() != cudaSuccess) return false;

	if (cudaMemcpyAsync(h_pin_out_pt, d_b_out_pt, bb_elems * sizeof(double), cudaMemcpyDeviceToHost, w.stream) != cudaSuccess)
		return false;

	return true;
}

bool runLocresForwardPairGpu(
	LocresGpuWorker &w,
	const double *d_map1,
	const double *d_map2,
	int z0, int z1, int y0, int x0, int x1,
	int Lz, int Ly, int Lx,
	int dz_off, int dy_off, int dx_off,
	int L_tpl,
	double inv_n3,
	int num_fwd_pencils,
	std::vector<RFLOAT> &fsc_out)
{
	const int N = w.N;
	const int H = w.H;
	const int L_max = w.L_max;
	const int L_max_rows = L_max * L_max;
	const size_t y_bytes = static_cast<size_t>(L_max) * static_cast<size_t>(H) * static_cast<size_t>(N) * sizeof(cufftDoubleComplex);
	const int threads = 256;
	const int blocks_x = static_cast<int>(std::min<size_t>((static_cast<size_t>(L_max_rows) * static_cast<size_t>(N) + threads - 1) / threads, 65535ULL));
	const dim3 block_tr(16, 16, 1);
	const dim3 grid_tr((H + 15) / 16, (Ly + 15) / 16, Lz);

	// Map 1: Stage 1 (X D2Z) -> Tiled transpose to d_y1[L_max, H, N] -> Stage 2 (Y Z2Z)
	k_padMaskBboxX<<<blocks_x, threads, 0, w.stream>>>(
		d_map1, w.d_sphere_tpl, w.d_x_real, N, L_max_rows, Lz, Ly, Lx, x0, x1, dz_off, dy_off, dx_off, L_tpl, inv_n3);
	if (cudaGetLastError() != cudaSuccess) return false;
	if (cufftExecD2Z(w.plan_x_d2z, w.d_x_real, w.d_x_freq) != CUFFT_SUCCESS) return false;
	if (cudaMemsetAsync(w.d_y1, 0, y_bytes, w.stream) != cudaSuccess) return false;
	k_scatterXtoY<<<grid_tr, block_tr, 0, w.stream>>>(w.d_x_freq, w.d_y1, N, H, Lz, Ly, y0);
	if (cudaGetLastError() != cudaSuccess) return false;
	if (cufftExecZ2Z(w.plan_y_z2z, w.d_y1, w.d_y1, CUFFT_FORWARD) != CUFFT_SUCCESS) return false;

	// Map 2: Stage 1 (X D2Z) -> Tiled transpose to d_y2[L_max, H, N] -> Stage 2 (Y Z2Z)
	k_padMaskBboxX<<<blocks_x, threads, 0, w.stream>>>(
		d_map2, w.d_sphere_tpl, w.d_x_real, N, L_max_rows, Lz, Ly, Lx, x0, x1, dz_off, dy_off, dx_off, L_tpl, inv_n3);
	if (cudaGetLastError() != cudaSuccess) return false;
	if (cufftExecD2Z(w.plan_x_d2z, w.d_x_real, w.d_x_freq) != CUFFT_SUCCESS) return false;
	if (cudaMemsetAsync(w.d_y2, 0, y_bytes, w.stream) != cudaSuccess) return false;
	k_scatterXtoY<<<grid_tr, block_tr, 0, w.stream>>>(w.d_x_freq, w.d_y2, N, H, Lz, Ly, y0);
	if (cudaGetLastError() != cudaSuccess) return false;
	if (cufftExecZ2Z(w.plan_y_z2z, w.d_y2, w.d_y2, CUFFT_FORWARD) != CUFFT_SUCCESS) return false;

	// Stage 3: Chunked Z CUFFT_Z2Z + Fused FP64 Shared-Mem getFSC
	const size_t accum_bytes = static_cast<size_t>(3 * H) * sizeof(double);
	if (cudaMemsetAsync(w.d_fsc_accum, 0, accum_bytes, w.stream) != cudaSuccess) return false;

	for (int p0 = 0; p0 < num_fwd_pencils; p0 += w.B_z)
	{
		const int chunk_n = std::min(w.B_z, num_fwd_pencils - p0);
		const size_t chunk_elems = static_cast<size_t>(chunk_n) * static_cast<size_t>(N);
		const int blocks_g = static_cast<int>(std::min<size_t>((chunk_elems + threads - 1) / threads, 65535ULL));

		k_gatherYtoZPair<<<blocks_g, threads, 0, w.stream>>>(
			w.d_y1, w.d_y2, w.d_z1, w.d_z2, w.d_pencils, p0, chunk_n, N, H, z0, z1);
		if (cudaGetLastError() != cudaSuccess) return false;

		if (cufftExecZ2Z(w.plan_z_z2z, w.d_z1, w.d_z1, CUFFT_FORWARD) != CUFFT_SUCCESS) return false;
		if (cufftExecZ2Z(w.plan_z_z2z, w.d_z2, w.d_z2, CUFFT_FORWARD) != CUFFT_SUCCESS) return false;

		if (H <= LOCRES_SHMEM_SHELLS)
		{
			const int blocks_fsc = static_cast<int>(std::min<size_t>((chunk_elems + threads - 1) / threads, 256ULL));
			k_fusedFscAccumShared<<<blocks_fsc, threads, 0, w.stream>>>(
				w.d_z1, w.d_z2, w.d_pencils, p0, chunk_n, N, H, w.d_fsc_accum);
		}
		else
		{
			k_fusedFscAccumGlobal<<<blocks_g, threads, 0, w.stream>>>(
				w.d_z1, w.d_z2, w.d_pencils, p0, chunk_n, N, H, w.d_fsc_accum);
		}
		if (cudaGetLastError() != cudaSuccess) return false;
	}

	if (cudaMemcpyAsync(w.h_pin_fsc_accum, w.d_fsc_accum, accum_bytes, cudaMemcpyDeviceToHost, w.stream) != cudaSuccess ||
		cudaStreamSynchronize(w.stream) != cudaSuccess)
		return false;

	fsc_out.resize(static_cast<size_t>(H));
	const double *num = w.h_pin_fsc_accum;
	const double *den1 = w.h_pin_fsc_accum + H;
	const double *den2 = w.h_pin_fsc_accum + 2 * H;
	for (int s = 0; s < H; s++)
	{
		fsc_out[static_cast<size_t>(s)] = static_cast<RFLOAT>(num[s] / std::sqrt(den1[s] * den2[s]));
	}
	return true;
}

bool runLocresInverseGpu(
	LocresGpuWorker &w,
	const double *fsc_w,
	int ires_max,
	long long r2_cut,
	double edge_low, double edge_high, double edge_width,
	int num_inv_pencils,
	int z0, int y0, int x0,
	int Lz, int Ly, int Lx,
	double *h_dst_out)
{
	const int N = w.N;
	const int H = w.H;
	const int L_max = w.L_max;
	const int L_max_rows = L_max * L_max;
	const size_t y_bytes = static_cast<size_t>(L_max) * static_cast<size_t>(H) * static_cast<size_t>(N) * sizeof(cufftDoubleComplex);
	const int threads = 256;

	if (cudaMemcpyAsync(w.d_fsc_w, fsc_w, static_cast<size_t>(ires_max + 1) * sizeof(double), cudaMemcpyHostToDevice, w.stream) != cudaSuccess)
		return false;
	if (cudaMemsetAsync(w.d_y1, 0, y_bytes, w.stream) != cudaSuccess)
		return false;

	// Inverse Stage 1: Fused filter on FTsum -> chunked 1D Z CUFFT_INVERSE -> scatter z in [z0..z1] into d_y1
	for (int p0 = 0; p0 < num_inv_pencils; p0 += w.B_z)
	{
		const int chunk_n = std::min(w.B_z, num_inv_pencils - p0);
		const size_t chunk_elems = static_cast<size_t>(chunk_n) * static_cast<size_t>(N);
		const int blocks_z = static_cast<int>(std::min<size_t>((chunk_elems + threads - 1) / threads, 65535ULL));

		k_gatherFilterFTsumToZ<<<blocks_z, threads, 0, w.stream>>>(
			w.d_FTsum, w.d_fsc_w, w.d_pencils, w.d_z1, p0, chunk_n, N, H, ires_max, r2_cut, edge_low, edge_high, edge_width);
		if (cudaGetLastError() != cudaSuccess) return false;

		if (cufftExecZ2Z(w.plan_z_z2z, w.d_z1, w.d_z1, CUFFT_INVERSE) != CUFFT_SUCCESS) return false;

		const size_t sc_elems = static_cast<size_t>(chunk_n) * static_cast<size_t>(Lz);
		const int blocks_sc = static_cast<int>(std::min<size_t>((sc_elems + threads - 1) / threads, 65535ULL));
		k_scatterZtoY<<<blocks_sc, threads, 0, w.stream>>>(
			w.d_z1, w.d_y1, w.d_pencils, p0, chunk_n, N, H, z0, Lz);
		if (cudaGetLastError() != cudaSuccess) return false;
	}

	// Inverse Stage 2: 1D Y CUFFT_INVERSE (100% coalesced batch = L_max * H)
	if (cufftExecZ2Z(w.plan_y_z2z, w.d_y1, w.d_y1, CUFFT_INVERSE) != CUFFT_SUCCESS) return false;

	// Inverse Stage 3: Tiled gather y in [y0..y1] into temporary X scratch d_x_freq -> 1D X CUFFT_Z2D (NO 1/N^3!) -> extract bbox
	const int active_rows = Lz * Ly;
	if (active_rows < L_max_rows)
	{
		const size_t tail_bytes = static_cast<size_t>(L_max_rows - active_rows) * static_cast<size_t>(H) * sizeof(cufftDoubleComplex);
		if (cudaMemsetAsync(w.d_x_freq + static_cast<size_t>(active_rows) * static_cast<size_t>(H), 0, tail_bytes, w.stream) != cudaSuccess)
			return false;
	}
	const dim3 block_tr(16, 16, 1);
	const dim3 grid_tr((Ly + 15) / 16, (H + 15) / 16, Lz);
	k_gatherYtoX<<<grid_tr, block_tr, 0, w.stream>>>(w.d_y1, w.d_x_freq, N, H, Lz, Ly, y0);
	if (cudaGetLastError() != cudaSuccess) return false;

	if (cufftExecZ2D(w.plan_x_z2d, w.d_x_freq, w.d_x_real) != CUFFT_SUCCESS) return false;

	const size_t bb_elems = static_cast<size_t>(Lz) * static_cast<size_t>(Ly) * static_cast<size_t>(Lx);
	const int blocks_bb = static_cast<int>(std::min<size_t>((bb_elems + threads - 1) / threads, 65535ULL));
	k_extractBboxX<<<blocks_bb, threads, 0, w.stream>>>(w.d_x_real, w.d_b_out, N, Lz, Ly, Lx, x0);
	if (cudaGetLastError() != cudaSuccess) return false;

	if (cudaMemcpyAsync(h_dst_out, w.d_b_out, bb_elems * sizeof(double), cudaMemcpyDeviceToHost, w.stream) != cudaSuccess ||
		cudaStreamSynchronize(w.stream) != cudaSuccess)
		return false;

	return true;
}

// -------------------- Standard Postprocessing 3D Kernels (Exact FP64) --------------------

__global__ void k_scaleComplex(cufftDoubleComplex * __restrict__ d_FT, size_t total, double scale)
{
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		cufftDoubleComplex v = d_FT[idx];
		v.x *= scale;
		v.y *= scale;
		d_FT[idx] = v;
	}
}

__global__ void k_averageComplexInPlace(
	cufftDoubleComplex * __restrict__ d_FT1,
	const cufftDoubleComplex * __restrict__ d_FT2,
	size_t total)
{
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const cufftDoubleComplex a = d_FT1[idx];
		const cufftDoubleComplex b = d_FT2[idx];
		cufftDoubleComplex s;
		s.x = 0.5 * (a.x + b.x);
		s.y = 0.5 * (a.y + b.y);
		d_FT1[idx] = s;
	}
}

__global__ void k_multiplyPitchedMask3D(
	double * __restrict__ d_real_pitched,
	const double * __restrict__ d_mask,
	int Z, int Y, int X, int real_pitch)
{
	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(X);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const size_t row = idx / static_cast<size_t>(X);
		const size_t j = idx - row * static_cast<size_t>(X);
		d_real_pitched[row * static_cast<size_t>(real_pitch) + j] *= d_mask[idx];
	}
}

__global__ void k_getFSC3DShared(
	const cufftDoubleComplex * __restrict__ d_FT1,
	const cufftDoubleComplex * __restrict__ d_FT2,
	int Z, int Y, int H,
	double * __restrict__ d_fsc_accum)
{
	__shared__ double s_num[LOCRES_SHMEM_SHELLS];
	__shared__ double s_den1[LOCRES_SHMEM_SHELLS];
	__shared__ double s_den2[LOCRES_SHMEM_SHELLS];

	for (int s = threadIdx.x; s < H; s += blockDim.x)
	{
		s_num[s] = 0.0;
		s_den1[s] = 0.0;
		s_den2[s] = 0.0;
	}
	__syncthreads();

	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t xy = static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const long long max_r2 = static_cast<long long>(H) * static_cast<long long>(H);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int k = static_cast<int>(elem / xy);
		const size_t rem = elem - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(H));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(H));
		const long long kp = (k < H) ? k : (k - Z);
		const long long ip = (i < H) ? i : (i - Y);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(j) * static_cast<long long>(j);
		if (r2 < max_r2)
		{
			const int idx = pp_round_pos(sqrt(static_cast<double>(r2)));
			if (idx < H)
			{
				const cufftDoubleComplex c1 = d_FT1[elem];
				const cufftDoubleComplex c2 = d_FT2[elem];
				pp_atomic_add_double(&s_num[idx],  c1.x * c2.x + c1.y * c2.y);
				pp_atomic_add_double(&s_den1[idx], c1.x * c1.x + c1.y * c1.y);
				pp_atomic_add_double(&s_den2[idx], c2.x * c2.x + c2.y * c2.y);
			}
		}
	}
	__syncthreads();

	for (int s = threadIdx.x; s < H; s += blockDim.x)
	{
		if (s_num[s] != 0.0)
			pp_atomic_add_double(&d_fsc_accum[s], s_num[s]);
		if (s_den1[s] != 0.0)
			pp_atomic_add_double(&d_fsc_accum[H + s], s_den1[s]);
		if (s_den2[s] != 0.0)
			pp_atomic_add_double(&d_fsc_accum[2 * H + s], s_den2[s]);
	}
}

__global__ void k_getFSC3DGlobal(
	const cufftDoubleComplex * __restrict__ d_FT1,
	const cufftDoubleComplex * __restrict__ d_FT2,
	int Z, int Y, int H,
	double * __restrict__ d_fsc_accum)
{
	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t xy = static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const long long max_r2 = static_cast<long long>(H) * static_cast<long long>(H);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int k = static_cast<int>(elem / xy);
		const size_t rem = elem - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(H));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(H));
		const long long kp = (k < H) ? k : (k - Z);
		const long long ip = (i < H) ? i : (i - Y);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(j) * static_cast<long long>(j);
		if (r2 < max_r2)
		{
			const int idx = pp_round_pos(sqrt(static_cast<double>(r2)));
			if (idx < H)
			{
				const cufftDoubleComplex c1 = d_FT1[elem];
				const cufftDoubleComplex c2 = d_FT2[elem];
				pp_atomic_add_double(&d_fsc_accum[idx],         c1.x * c2.x + c1.y * c2.y);
				pp_atomic_add_double(&d_fsc_accum[H + idx],     c1.x * c1.x + c1.y * c1.y);
				pp_atomic_add_double(&d_fsc_accum[2 * H + idx], c2.x * c2.x + c2.y * c2.y);
			}
		}
	}
}

__global__ void k_makeGuinier3DShared(
	const cufftDoubleComplex * __restrict__ d_FT,
	int Z, int Y, int H,
	double * __restrict__ d_lnF,
	unsigned long long * __restrict__ d_cnt)
{
	__shared__ double s_lnF[LOCRES_SHMEM_SHELLS];
	__shared__ unsigned long long s_cnt[LOCRES_SHMEM_SHELLS];

	for (int s = threadIdx.x; s < H; s += blockDim.x)
	{
		s_lnF[s] = 0.0;
		s_cnt[s] = 0ULL;
	}
	__syncthreads();

	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t xy = static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const long long max_r2 = static_cast<long long>(H) * static_cast<long long>(H);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int k = static_cast<int>(elem / xy);
		const size_t rem = elem - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(H));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(H));
		const long long kp = (k < H) ? k : (k - Z);
		const long long ip = (i < H) ? i : (i - Y);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(j) * static_cast<long long>(j);
		if (r2 < max_r2)
		{
			const int idx = pp_round_pos(sqrt(static_cast<double>(r2)));
			if (idx < H)
			{
				const cufftDoubleComplex c = d_FT[elem];
				pp_atomic_add_double(&s_lnF[idx], sqrt(c.x * c.x + c.y * c.y));
				atomicAdd(&s_cnt[idx], 1ULL);
			}
		}
	}
	__syncthreads();

	for (int s = threadIdx.x; s < H; s += blockDim.x)
	{
		if (s_lnF[s] != 0.0)
			pp_atomic_add_double(&d_lnF[s], s_lnF[s]);
		if (s_cnt[s] != 0ULL)
			atomicAdd(&d_cnt[s], s_cnt[s]);
	}
}

__global__ void k_makeGuinier3DGlobal(
	const cufftDoubleComplex * __restrict__ d_FT,
	int Z, int Y, int H,
	double * __restrict__ d_lnF,
	unsigned long long * __restrict__ d_cnt)
{
	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t xy = static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const long long max_r2 = static_cast<long long>(H) * static_cast<long long>(H);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int k = static_cast<int>(elem / xy);
		const size_t rem = elem - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(H));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(H));
		const long long kp = (k < H) ? k : (k - Z);
		const long long ip = (i < H) ? i : (i - Y);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(j) * static_cast<long long>(j);
		if (r2 < max_r2)
		{
			const int idx = pp_round_pos(sqrt(static_cast<double>(r2)));
			if (idx < H)
			{
				const cufftDoubleComplex c = d_FT[elem];
				pp_atomic_add_double(&d_lnF[idx], sqrt(c.x * c.x + c.y * c.y));
				atomicAdd(&d_cnt[idx], 1ULL);
			}
		}
	}
}

__global__ void k_divideByMtf3D(
	cufftDoubleComplex * __restrict__ d_FT,
	int Z, int Y, int H,
	const double * __restrict__ d_mtf_resol,
	const double * __restrict__ d_mtf_value,
	int n_mtf,
	double res_per_elem,
	double xsize_ang,
	double nyq)
{
	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t xy = static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int k = static_cast<int>(elem / xy);
		const size_t rem = elem - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(H));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(H));
		const long long kp = (k < H) ? k : (k - Z);
		const long long ip = (i < H) ? i : (i - Y);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(j) * static_cast<long long>(j);
		const double res = sqrt(static_cast<double>(r2)) / xsize_ang;
		if (res < nyq)
		{
			const int i_0 = pp_floor_pos(res / res_per_elem);
			double mtf;
			if (i_0 >= n_mtf - 1)
				mtf = d_mtf_value[n_mtf - 1];
			else if (i_0 <= 0)
				mtf = d_mtf_value[0];
			else
			{
				const double x_0 = d_mtf_resol[i_0];
				const double y_0 = d_mtf_value[i_0];
				const double x_1 = d_mtf_resol[i_0 + 1];
				const double y_1 = d_mtf_value[i_0 + 1];
				mtf = y_0 + (y_1 - y_0) * (res - x_0) / (x_1 - x_0);
			}
			cufftDoubleComplex v = d_FT[elem];
			v.x /= mtf;
			v.y /= mtf;
			d_FT[elem] = v;
		}
	}
}

__global__ void k_applyFscWeighting3D(
	cufftDoubleComplex * __restrict__ d_FT,
	int Z, int Y, int H,
	const double * __restrict__ d_fsc_w,
	int ires_max,
	long long r2_max)
{
	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t xy = static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int k = static_cast<int>(elem / xy);
		const size_t rem = elem - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(H));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(H));
		const long long kp = (k < H) ? k : (k - Z);
		const long long ip = (i < H) ? i : (i - Y);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(j) * static_cast<long long>(j);

		if (r2 <= r2_max)
		{
			const int ires = pp_round_pos(sqrt(static_cast<double>(r2)));
			const double w = (ires <= ires_max) ? d_fsc_w[ires] : 0.0;
			cufftDoubleComplex v = d_FT[elem];
			v.x *= w;
			v.y *= w;
			d_FT[elem] = v;
		}
		else
		{
			cufftDoubleComplex z;
			z.x = 0.0;
			z.y = 0.0;
			d_FT[elem] = z;
		}
	}
}

__global__ void k_applyBFactor3D(
	cufftDoubleComplex * __restrict__ d_FT,
	int Z, int Y, int H,
	double ori_ang,
	double nyq,
	double neg_bf_4)
{
	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t xy = static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int k = static_cast<int>(elem / xy);
		const size_t rem = elem - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(H));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(H));
		const long long kp = (k < H) ? k : (k - Z);
		const long long ip = (i < H) ? i : (i - Y);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(j) * static_cast<long long>(j);
		const double res = sqrt(static_cast<double>(r2)) / ori_ang;
		if (res <= nyq)
		{
			const double w = exp(neg_bf_4 * res * res);
			cufftDoubleComplex v = d_FT[elem];
			v.x *= w;
			v.y *= w;
			d_FT[elem] = v;
		}
		else
		{
			cufftDoubleComplex z;
			z.x = 0.0;
			z.y = 0.0;
			d_FT[elem] = z;
		}
	}
}

__global__ void k_lowPassFilter3D(
	cufftDoubleComplex * __restrict__ d_FT,
	int Z, int Y, int H,
	int ori_size,
	double edge_low, double edge_high, double edge_width)
{
	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t xy = static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int k = static_cast<int>(elem / xy);
		const size_t rem = elem - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(H));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(H));
		const long long kp = (k < H) ? k : (k - Z);
		const long long ip = (i < H) ? i : (i - Y);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(j) * static_cast<long long>(j);
		const double res = sqrt(static_cast<double>(r2)) / static_cast<double>(ori_size);
		if (res < edge_low)
		{
			continue;
		}
		else if (res > edge_high)
		{
			cufftDoubleComplex z;
			z.x = 0.0;
			z.y = 0.0;
			d_FT[elem] = z;
		}
		else if (edge_width > 0.0)
		{
			const double w = 0.5 + 0.5 * cos(PP_PI * (res - edge_low) / edge_width);
			cufftDoubleComplex v = d_FT[elem];
			v.x *= w;
			v.y *= w;
			d_FT[elem] = v;
		}
	}
}

void buildGuinierPointsFromShells(
	const std::vector<double> &lnF,
	const std::vector<unsigned long long> &cnt,
	int box_x,
	double angpix,
	double fit_minres,
	double fit_maxres,
	std::vector<fit_point2D> &guinier)
{
	guinier.clear();
	const RFLOAT xsize = static_cast<RFLOAT>(box_x);
	const RFLOAT apix = static_cast<RFLOAT>(angpix);
	const RFLOAT fmin = static_cast<RFLOAT>(fit_minres);
	const RFLOAT fmax = static_cast<RFLOAT>(fit_maxres);

	for (size_t i = 0; i < cnt.size(); i++)
	{
		const RFLOAT res = (xsize * apix) / static_cast<RFLOAT>(i);
		if (res >= apix * static_cast<RFLOAT>(2.0))
		{
			fit_point2D pt;
			pt.x = static_cast<RFLOAT>(1.0) / (res * res);
			if (lnF[i] > 0.0)
			{
				pt.y = static_cast<RFLOAT>(std::log(lnF[i] / static_cast<double>(cnt[i])));
				pt.w = (res <= fmin && res >= fmax) ? static_cast<RFLOAT>(1.0) : static_cast<RFLOAT>(0.0);
			}
			else
			{
				pt.y = static_cast<RFLOAT>(-99.0);
				pt.w = static_cast<RFLOAT>(0.0);
			}
			guinier.push_back(pt);
		}
	}
}

} // anonymous namespace

// ==================== Public API: cudaPostprocessRunLocres ====================

bool cudaPostprocessRunLocres(
	const CudaLocresConfig &cfg,
	const RFLOAT *h_I1,
	const RFLOAT *h_I2,
	const RFLOAT *h_I1p,
	const RFLOAT *h_I2p,
	const Complex *h_FTsum,
	const RFLOAT *h_fsc_unmasked,
	const double *h_sphere_tpl,
	int R_out,
	const std::vector<CudaLocresPoint> &my_points,
	std::vector<uint8_t> &point_done,
	const CudaLocresPointDoneFn &on_point_done,
	const CudaLocresAbortCheckFn &should_abort,
	bool &aborted_out,
	std::string &fail_reason)
{
	aborted_out = false;
	fail_reason.clear();
	(void)h_fsc_unmasked;

	if (my_points.empty())
		return true;

	if (cfg.N <= 0 || R_out < 0 || !h_I1 || !h_I2 || !h_I1p || !h_I2p || !h_FTsum || !h_sphere_tpl)
	{
		fail_reason = "Invalid arguments to cudaPostprocessRunLocres";
		return false;
	}

	std::vector<int> raw_devs;
	if (!cudaResolveGpuDevices(cfg.gpu_ids, raw_devs) || raw_devs.empty())
	{
		fail_reason = "No usable CUDA devices found for --gpu";
		return false;
	}

	// Select worker GPU(s):
	// - MPI mode (mpi_size > 1): 1 GPU per rank via rank % raw_devs.size()
	// - Standalone mode (mpi_size <= 1): deduplicate raw_devs (--gpu 0:0 safe!)
	std::vector<int> worker_devs;
	if (cfg.mpi_size > 1)
	{
		const int my_dev = raw_devs[static_cast<size_t>(std::max(0, cfg.rank)) % raw_devs.size()];
		worker_devs.push_back(my_dev);
	}
	else
	{
		for (int d : raw_devs)
		{
			if (std::find(worker_devs.begin(), worker_devs.end(), d) == worker_devs.end())
				worker_devs.push_back(d);
		}
		if (worker_devs.size() > my_points.size())
			worker_devs.resize(my_points.size());
	}

	const int N = cfg.N;
	const int H = N / 2 + 1;
	const int L_tpl = 2 * R_out + 1;
	const int L_max = std::min(N, L_tpl);
	const double inv_n3 = 1.0 / (static_cast<double>(N) * static_cast<double>(N) * static_cast<double>(N));

	// Precompute active (ky, kx) pencils inside Nyquist disk ip^2 + kx^2 < H^2,
	// sorted by ascending ip^2 + kx^2 so inverse active pencils are a contiguous O(log N^2) prefix!
	struct PencilEntry { int ky; int kx; long long d2; };
	std::vector<PencilEntry> pencil_entries;
	pencil_entries.reserve(static_cast<size_t>(N) * static_cast<size_t>(H));
	const long long H2 = static_cast<long long>(H) * static_cast<long long>(H);
	for (int ky = 0; ky < N; ky++)
	{
		const long long ip = (ky < H) ? ky : (ky - N);
		const long long ip2 = ip * ip;
		if (ip2 >= H2) continue;
		for (int kx = 0; kx < H; kx++)
		{
			const long long d2 = ip2 + static_cast<long long>(kx) * static_cast<long long>(kx);
			if (d2 >= H2) break;
			pencil_entries.push_back({ky, kx, d2});
		}
	}
	std::sort(pencil_entries.begin(), pencil_entries.end(),
		[](const PencilEntry &a, const PencilEntry &b) {
			if (a.d2 != b.d2) return a.d2 < b.d2;
			if (a.kx != b.kx) return a.kx < b.kx;
			return a.ky < b.ky;
		});

	const int num_fwd_pencils = static_cast<int>(pencil_entries.size());
	const int B_z = std::min(LOCRES_MAX_BZ, std::max(1, num_fwd_pencils));
	std::vector<int2> h_pencils(pencil_entries.size());
	std::vector<long long> h_pencil_d2(pencil_entries.size());
	for (size_t i = 0; i < pencil_entries.size(); i++)
	{
		h_pencils[i] = make_int2(pencil_entries[i].ky, pencil_entries[i].kx);
		h_pencil_d2[i] = pencil_entries[i].d2;
	}
	pencil_entries.clear();

	const int fast_mode = locresGpuFastMode();

	// Initialize per-GPU workers up front (drops any GPU that fails OOM/init; fallback if 0 succeed)
	std::vector<LocresGpuWorker> workers(worker_devs.size());
	std::vector<int> active_worker_indices;
	std::string last_init_err;
	for (size_t wi = 0; wi < worker_devs.size(); wi++)
	{
		std::string err;
		if (initLocresWorker(workers[wi], worker_devs[wi], N, L_max, L_tpl, B_z,
		                     num_fwd_pencils, fast_mode, cfg.mpi_size, my_points.size(),
		                     h_pencils, h_I1, h_I2, h_I1p, h_I2p, h_FTsum, h_sphere_tpl,
		                     cfg.min_free_bytes, err))
		{
			active_worker_indices.push_back(static_cast<int>(wi));
		}
		else
		{
			last_init_err = err;
		}
	}

	if (active_worker_indices.empty())
	{
		fail_reason = last_init_err.empty() ? "All GPU workers failed to initialize" : last_init_err;
		return false;
	}

	if (point_done.size() != my_points.size())
		point_done.assign(my_points.size(), 0);

	std::atomic<size_t> next_idx(0);
	std::atomic<bool> abort_requested(false);
	std::atomic<bool> runtime_failed(false);
	std::atomic<bool> self_check_failed(false);
	std::mutex host_mutex;
	std::string runtime_err;
	std::string self_check_err;
	size_t processed_count = 0;

	const size_t N_sz = static_cast<size_t>(N);
	const size_t NN_sz = N_sz * N_sz;

	// Legacy per-point worker (RELION_LOCRES_GPU_FAST=0 or RELION_STOCK_PARITY=1)
	auto legacyWorkerLoop = [&](int wi)
	{
		LocresGpuWorker &w = workers[static_cast<size_t>(wi)];
		ScopedCudaDeviceGuard dev_guard(true, w.dev_id);
		if (!dev_guard.ok())
		{
			runtime_failed.store(true);
			return;
		}

		std::vector<double> fsc_w(static_cast<size_t>(H), 0.0);

		while (!abort_requested.load(std::memory_order_relaxed))
		{
			const size_t local_idx = next_idx.fetch_add(1, std::memory_order_relaxed);
			if (local_idx >= my_points.size())
				break;
			if (point_done[local_idx])
				continue;

			const CudaLocresPoint &pt = my_points[local_idx];

			// Preserve stock center mapping: raisedCosineMask(..., kk, ii, jj) -> cx=kk, cy=ii, cz=jj
			const int cz = static_cast<int>(pt.jj) - cfg.zinit;
			const int cy = static_cast<int>(pt.ii) - cfg.yinit;
			const int cx = static_cast<int>(pt.kk) - cfg.xinit;

			const int z0 = std::max(0, cz - R_out);
			const int z1 = std::min(N - 1, cz + R_out);
			const int y0 = std::max(0, cy - R_out);
			const int y1 = std::min(N - 1, cy + R_out);
			const int x0 = std::max(0, cx - R_out);
			const int x1 = std::min(N - 1, cx + R_out);

			const int Lz = z1 - z0 + 1;
			const int Ly = y1 - y0 + 1;
			const int Lx = x1 - x0 + 1;
			if (Lz <= 0 || Ly <= 0 || Lx <= 0)
			{
				CudaLocresPointResult empty_res;
				empty_res.kk = pt.kk;
				empty_res.ii = pt.ii;
				empty_res.jj = pt.jj;
				empty_res.global_nn = pt.global_nn;
				empty_res.local_resol = std::min<float>(static_cast<float>(cfg.locres_minres), 999.f);
				std::lock_guard<std::mutex> lk(host_mutex);
				if (cfg.rank == 0 && on_point_done)
					on_point_done(local_idx, nullptr, 0, 0, 0, 0, 0, 0, empty_res);
				point_done[local_idx] = 1;
				continue;
			}

			const int dz_off = (z0 - cz) + R_out;
			const int dy_off = (y0 - cy) + R_out;
			const int dx_off = (x0 - cx) + R_out;

			stagePointBboxesToPinned(
				h_I1, h_I2, h_I1p, h_I2p, N_sz, NN_sz,
				z0, y0, x0, Lz, Ly, Lx,
				w.h_pin_b1, w.h_pin_b2, w.h_pin_b1p, w.h_pin_b2p);

			CudaLocresPointResult res;
			res.kk = pt.kk;
			res.ii = pt.ii;
			res.jj = pt.jj;
			res.global_nn = pt.global_nn;
			LocresFilterParams fp;
			bool ok = true;

			{
				CudaDeviceSemGuard sem_guard;
				if (!sem_guard.lock(w.dev_id, PP_SEM_MAGIC))
				{
					ok = false;
				}
				else
				{
					const size_t bb_bytes = static_cast<size_t>(Lz) * static_cast<size_t>(Ly) * static_cast<size_t>(Lx) * sizeof(double);
					if (cudaMemcpyAsync(w.d_b1,  w.h_pin_b1,  bb_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess ||
						cudaMemcpyAsync(w.d_b2,  w.h_pin_b2,  bb_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess ||
						cudaMemcpyAsync(w.d_b1p, w.h_pin_b1p, bb_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess ||
						cudaMemcpyAsync(w.d_b2p, w.h_pin_b2p, bb_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess)
					{
						ok = false;
					}

					if (ok)
					{
						ok = runLocresForwardPairGpu(
							w, w.d_b1, w.d_b2, z0, z1, y0, x0, x1, Lz, Ly, Lx,
							dz_off, dy_off, dx_off, L_tpl, inv_n3, num_fwd_pencils, res.fsc_masked);
					}
					if (ok)
					{
						ok = runLocresForwardPairGpu(
							w, w.d_b1p, w.d_b2p, z0, z1, y0, x0, x1, Lz, Ly, Lx,
							dz_off, dy_off, dx_off, L_tpl, inv_n3, num_fwd_pencils, res.fsc_random_masked);
					}

					if (ok)
					{
						computeLocresFilterFromFscs(cfg, N, H, h_pencil_d2, res, fsc_w.data(), fp);
						if (fp.r2_cut >= 0 && fp.num_inv_pencils > 0)
						{
							ok = runLocresInverseGpu(
								w, fsc_w.data(), fp.ires_max, fp.r2_cut,
								fp.edge_low, fp.edge_high, fp.edge_width,
								fp.num_inv_pencils, z0, y0, x0, Lz, Ly, Lx,
								w.h_pin_out[0]);
						}
					}

					if (!ok)
						cudaGetLastError();
				}
			}

			if (!ok)
			{
				std::lock_guard<std::mutex> lk(host_mutex);
				runtime_failed.store(true);
				if (runtime_err.empty())
					runtime_err = "CUDA/cuFFT runtime error on GPU " + std::to_string(w.dev_id);
				break;
			}

			{
				std::lock_guard<std::mutex> lk(host_mutex);
				on_point_done(local_idx, (fp.r2_cut >= 0 ? w.h_pin_out[0] : nullptr), z0, y0, x0, Lz, Ly, Lx, res);
				point_done[local_idx] = 1;
				processed_count++;
				if (cfg.rank == 0 && should_abort && (processed_count % 16 == 0))
				{
					if (should_abort())
					{
						aborted_out = true;
						abort_requested.store(true, std::memory_order_relaxed);
					}
				}
			}
		}
	};

	// Fast multi-point batched worker (RELION_LOCRES_GPU_FAST=1|2)
	struct BatchPointItem
	{
		size_t local_idx = 0;
		int z0 = 0, z1 = -1, y0 = 0, y1 = -1, x0 = 0, x1 = -1;
		int Lz = 0, Ly = 0, Lx = 0;
		int dz_off = 0, dy_off = 0, dx_off = 0;
		bool is_empty = true;
		CudaLocresPointResult res;
		LocresFilterParams fp;
	};

	auto fastWorkerLoop = [&](int wi)
	{
		LocresGpuWorker &w = workers[static_cast<size_t>(wi)];
		ScopedCudaDeviceGuard dev_guard(true, w.dev_id);
		if (!dev_guard.ok())
		{
			runtime_failed.store(true);
			return;
		}

		const bool use_mpi_sem = (cfg.mpi_size > 1);
		std::vector<BatchPointItem> cur_batch;
		std::vector<BatchPointItem> prev_batch;
		cur_batch.reserve(static_cast<size_t>(w.M));
		prev_batch.reserve(static_cast<size_t>(w.M));
		bool has_prev = false;
		int cur_slot = 0;
		int prev_slot = 0;

		auto makeBatchItem = [&](size_t local_idx) -> BatchPointItem
		{
			const CudaLocresPoint &pt = my_points[local_idx];
			BatchPointItem item;
			item.local_idx = local_idx;
			item.res.kk = pt.kk;
			item.res.ii = pt.ii;
			item.res.jj = pt.jj;
			item.res.global_nn = pt.global_nn;

			const int cz = static_cast<int>(pt.jj) - cfg.zinit;
			const int cy = static_cast<int>(pt.ii) - cfg.yinit;
			const int cx = static_cast<int>(pt.kk) - cfg.xinit;

			item.z0 = std::max(0, cz - R_out);
			item.z1 = std::min(N - 1, cz + R_out);
			item.y0 = std::max(0, cy - R_out);
			item.y1 = std::min(N - 1, cy + R_out);
			item.x0 = std::max(0, cx - R_out);
			item.x1 = std::min(N - 1, cx + R_out);

			item.Lz = item.z1 - item.z0 + 1;
			item.Ly = item.y1 - item.y0 + 1;
			item.Lx = item.x1 - item.x0 + 1;
			item.is_empty = (item.Lz <= 0 || item.Ly <= 0 || item.Lx <= 0);
			if (item.is_empty)
			{
				item.res.local_resol = std::min<float>(static_cast<float>(cfg.locres_minres), 999.f);
			}
			else
			{
				item.dz_off = (item.z0 - cz) + R_out;
				item.dy_off = (item.y0 - cy) + R_out;
				item.dx_off = (item.x0 - cx) + R_out;
			}
			return item;
		};

		// Commit completed batch on host (serialized under host_mutex, preserves exact
		// deterministic STAR flush order and every-16-points should_abort cadence).
		auto commitBatchHost = [&](const std::vector<BatchPointItem> &batch, int slot)
		{
			std::lock_guard<std::mutex> lk(host_mutex);
			for (size_t k = 0; k < batch.size(); k++)
			{
				if (abort_requested.load(std::memory_order_relaxed))
					break;
				const BatchPointItem &it = batch[k];
				if (it.is_empty)
				{
					if (cfg.rank == 0 && on_point_done)
						on_point_done(it.local_idx, nullptr, 0, 0, 0, 0, 0, 0, it.res);
					point_done[it.local_idx] = 1;
					continue;
				}
				const double *bbox_ptr = (it.fp.r2_cut >= 0)
					? (w.h_pin_out[slot] + k * w.bbox_elems)
					: nullptr;
				on_point_done(it.local_idx, bbox_ptr, it.z0, it.y0, it.x0, it.Lz, it.Ly, it.Lx, it.res);
				point_done[it.local_idx] = 1;
				processed_count++;
				if (cfg.rank == 0 && should_abort && (processed_count % 16 == 0))
				{
					if (should_abort())
					{
						aborted_out = true;
						abort_requested.store(true, std::memory_order_relaxed);
					}
				}
			}
		};

		// Live self-check (fast_mode == 2): verify checked points in batch against legacy GPU path
		auto runSelfCheckOnBatch = [&](const std::vector<BatchPointItem> &batch, int slot) -> bool
		{
			std::vector<double> ref_fsc_w(static_cast<size_t>(H), 0.0);
			for (size_t k = 0; k < batch.size(); k++)
			{
				const BatchPointItem &it = batch[k];
				if (it.is_empty || it.local_idx >= static_cast<size_t>(LOCRES_SELF_CHECK_POINTS))
					continue;

				stagePointBboxesToPinned(
					h_I1, h_I2, h_I1p, h_I2p, N_sz, NN_sz,
					it.z0, it.y0, it.x0, it.Lz, it.Ly, it.Lx,
					w.h_pin_b1, w.h_pin_b2, w.h_pin_b1p, w.h_pin_b2p);

				const size_t bb_elems = static_cast<size_t>(it.Lz) * static_cast<size_t>(it.Ly) * static_cast<size_t>(it.Lx);
				const size_t bb_bytes = bb_elems * sizeof(double);
				if (cudaMemcpyAsync(w.d_b1,  w.h_pin_b1,  bb_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess ||
					cudaMemcpyAsync(w.d_b2,  w.h_pin_b2,  bb_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess ||
					cudaMemcpyAsync(w.d_b1p, w.h_pin_b1p, bb_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess ||
					cudaMemcpyAsync(w.d_b2p, w.h_pin_b2p, bb_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess)
					return false;

				CudaLocresPointResult ref_res;
				ref_res.kk = it.res.kk;
				ref_res.ii = it.res.ii;
				ref_res.jj = it.res.jj;
				ref_res.global_nn = it.res.global_nn;
				if (!runLocresForwardPairGpu(
						w, w.d_b1, w.d_b2, it.z0, it.z1, it.y0, it.x0, it.x1, it.Lz, it.Ly, it.Lx,
						it.dz_off, it.dy_off, it.dx_off, L_tpl, inv_n3, num_fwd_pencils, ref_res.fsc_masked) ||
					!runLocresForwardPairGpu(
						w, w.d_b1p, w.d_b2p, it.z0, it.z1, it.y0, it.x0, it.x1, it.Lz, it.Ly, it.Lx,
						it.dz_off, it.dy_off, it.dx_off, L_tpl, inv_n3, num_fwd_pencils, ref_res.fsc_random_masked))
					return false;

				LocresFilterParams ref_fp;
				computeLocresFilterFromFscs(cfg, N, H, h_pencil_d2, ref_res, ref_fsc_w.data(), ref_fp);
				if (ref_fp.r2_cut >= 0 && ref_fp.num_inv_pencils > 0)
				{
					if (!runLocresInverseGpu(
							w, ref_fsc_w.data(), ref_fp.ires_max, ref_fp.r2_cut,
							ref_fp.edge_low, ref_fp.edge_high, ref_fp.edge_width,
							ref_fp.num_inv_pencils, it.z0, it.y0, it.x0, it.Lz, it.Ly, it.Lx,
							w.h_pin_out_legacy))
						return false;
				}

				bool non_finite = false;
				double max_fsc_err = 0.0;
				if (it.res.fsc_true.size() != ref_res.fsc_true.size())
				{
					max_fsc_err = 1e9;
				}
				else
				{
					for (size_t s = 0; s < it.res.fsc_true.size(); s++)
					{
						const double fv = static_cast<double>(it.res.fsc_true[s]);
						const double rv = static_cast<double>(ref_res.fsc_true[s]);
						if (!std::isfinite(fv) || !std::isfinite(rv))
							non_finite = true;
						else
							max_fsc_err = std::max(max_fsc_err, std::fabs(fv - rv));
					}
				}

				const double fast_lr = static_cast<double>(it.res.local_resol);
				const double ref_lr  = static_cast<double>(ref_res.local_resol);
				double lr_err = 0.0;
				if (!std::isfinite(fast_lr) || !std::isfinite(ref_lr))
					non_finite = true;
				else
					lr_err = std::fabs(fast_lr - ref_lr);

				const double *fast_bb = (it.fp.r2_cut >= 0) ? (w.h_pin_out[slot] + k * w.bbox_elems) : nullptr;
				const double *ref_bb  = (ref_fp.r2_cut >= 0) ? w.h_pin_out_legacy : nullptr;
				double max_bb_err = 0.0;
				for (size_t e = 0; e < bb_elems; e++)
				{
					const double fv = fast_bb ? fast_bb[e] : 0.0;
					const double rv = ref_bb  ? ref_bb[e]  : 0.0;
					if (!std::isfinite(fv) || !std::isfinite(rv))
						non_finite = true;
					else
						max_bb_err = std::max(max_bb_err, std::fabs(fv - rv));
				}

				constexpr double SELF_CHECK_TOL = 1e-11;
				if (non_finite || max_fsc_err > SELF_CHECK_TOL || lr_err > SELF_CHECK_TOL || max_bb_err > SELF_CHECK_TOL)
				{
					std::ostringstream oss;
					oss << "RELION_LOCRES_GPU_FAST=2 self-check failed at point local_idx=" << it.local_idx
					    << " (non_finite=" << (non_finite ? 1 : 0)
					    << ", max_fsc_true_err=" << max_fsc_err
					    << ", local_resol_err=" << lr_err
					    << ", max_bbox_fil_err=" << max_bb_err << ", tol=1e-11)";
					std::lock_guard<std::mutex> lk(host_mutex);
					if (!self_check_failed.load())
					{
						self_check_err = oss.str();
						self_check_failed.store(true);
					}
					abort_requested.store(true, std::memory_order_relaxed);
					return true;
				}
			}
			return true;
		};

		while (!abort_requested.load(std::memory_order_relaxed))
		{
			const size_t base_idx = next_idx.fetch_add(static_cast<size_t>(w.M), std::memory_order_relaxed);
			if (base_idx >= my_points.size())
				break;

			cur_batch.clear();
			const size_t end_idx = std::min(my_points.size(), base_idx + static_cast<size_t>(w.M));
			for (size_t idx = base_idx; idx < end_idx; idx++)
			{
				if (!point_done[idx])
					cur_batch.push_back(makeBatchItem(idx));
			}
			if (cur_batch.empty())
				continue;

			const size_t m = cur_batch.size();
			bool any_non_empty = false;
			bool batch_needs_check = false;
			for (size_t k = 0; k < m; k++)
			{
				if (!cur_batch[k].is_empty)
				{
					any_non_empty = true;
					if (fast_mode == 2 && cur_batch[k].local_idx < static_cast<size_t>(LOCRES_SELF_CHECK_POINTS))
						batch_needs_check = true;
				}
			}

			// If self-check is needed on this batch, drain any previous overlapped batch first
			if (batch_needs_check && has_prev)
			{
				if (cudaEventSynchronize(w.ev_inv_done) != cudaSuccess)
				{
					std::lock_guard<std::mutex> lk(host_mutex);
					runtime_failed.store(true);
					if (runtime_err.empty())
						runtime_err = "CUDA event sync (prev inverse) failed on GPU " + std::to_string(w.dev_id);
					has_prev = false;
					break;
				}
				commitBatchHost(prev_batch, prev_slot);
				has_prev = false;
				if (abort_requested.load(std::memory_order_relaxed))
					break;
			}

			// If !use_resident_vols, stage bboxes for batch b on host BEFORE forward enqueue
			// (overlaps with previous batch's GPU inverse when has_prev is true!)
			if (!w.use_resident_vols && any_non_empty)
			{
				for (size_t k = 0; k < m; k++)
				{
					const BatchPointItem &it = cur_batch[k];
					if (it.is_empty) continue;
					const size_t off = k * w.bbox_elems;
					stagePointBboxesToPinned(
						h_I1, h_I2, h_I1p, h_I2p, N_sz, NN_sz,
						it.z0, it.y0, it.x0, it.Lz, it.Ly, it.Lx,
						w.h_pin_b1 + off, w.h_pin_b2 + off, w.h_pin_b1p + off, w.h_pin_b2p + off);
				}
			}

			bool ok = true;
			{
				// In MPI mode (mpi_size > 1), acquire PCI-bus-ID semaphore ONCE per batch of M points.
				// In standalone mode (mpi_size <= 1), skip semaphore completely!
				CudaDeviceSemGuard sem_guard;
				if (use_mpi_sem && !sem_guard.lock(w.dev_id, PP_SEM_MAGIC))
				{
					ok = false;
				}
				else
				{
					// Phase 1: Enqueue ALL 2m forward pairs into d_fsc_accum[m * 6 * H]
					if (any_non_empty)
					{
						const size_t batch_accum_bytes = m * static_cast<size_t>(6 * H) * sizeof(double);
						if (cudaMemsetAsync(w.d_fsc_accum, 0, batch_accum_bytes, w.stream) != cudaSuccess)
							ok = false;

						for (size_t k = 0; ok && k < m; k++)
						{
							const BatchPointItem &it = cur_batch[k];
							if (it.is_empty) continue;
							const size_t pin_off = k * w.bbox_elems;
							double *acc1 = w.d_fsc_accum + k * static_cast<size_t>(6 * H);
							double *acc2 = acc1 + static_cast<size_t>(3 * H);

							ok = enqueueLocresForwardPairFast(
								w, w.d_I1, w.d_I2,
								w.use_resident_vols ? nullptr : (w.h_pin_b1 + pin_off),
								w.use_resident_vols ? nullptr : (w.h_pin_b2 + pin_off),
								it.z0, it.z1, it.y0, it.x0, it.x1, it.Lz, it.Ly, it.Lx,
								it.dz_off, it.dy_off, it.dx_off, L_tpl, inv_n3, num_fwd_pencils, acc1);
							if (ok)
							{
								ok = enqueueLocresForwardPairFast(
									w, w.d_I1p, w.d_I2p,
									w.use_resident_vols ? nullptr : (w.h_pin_b1p + pin_off),
									w.use_resident_vols ? nullptr : (w.h_pin_b2p + pin_off),
									it.z0, it.z1, it.y0, it.x0, it.x1, it.Lz, it.Ly, it.Lx,
									it.dz_off, it.dy_off, it.dx_off, L_tpl, inv_n3, num_fwd_pencils, acc2);
							}
						}

						if (ok && cudaMemcpyAsync(w.h_pin_fsc_accum, w.d_fsc_accum, batch_accum_bytes, cudaMemcpyDeviceToHost, w.stream) != cudaSuccess)
							ok = false;
						if (ok && cudaEventRecord(w.ev_fwd_done, w.stream) != cudaSuccess)
							ok = false;
					}

					// Overlap: while GPU executes batch b's 2m forward FFTs, finish host on_point_done for batch b-1!
					if (ok && has_prev)
					{
						if (cudaEventSynchronize(w.ev_inv_done) != cudaSuccess)
						{
							ok = false;
						}
						else
						{
							commitBatchHost(prev_batch, prev_slot);
							has_prev = false;
						}
					}

					if (ok && abort_requested.load(std::memory_order_relaxed))
					{
						if (use_mpi_sem)
							cudaStreamSynchronize(w.stream);
						break;
					}

					// Sync ONCE for all 2m forward pairs of batch b
					if (ok && any_non_empty)
					{
						if (cudaEventSynchronize(w.ev_fwd_done) != cudaSuccess)
							ok = false;
					}

					// Phase 2 (Host): Compute all m fsc_true / local_resol / fsc_w / r2_cut / kx_max
					bool any_inv = false;
					if (ok && any_non_empty)
					{
						for (size_t k = 0; k < m; k++)
						{
							BatchPointItem &it = cur_batch[k];
							if (it.is_empty) continue;
							const double *acc1 = w.h_pin_fsc_accum + k * static_cast<size_t>(6 * H);
							const double *acc2 = acc1 + static_cast<size_t>(3 * H);
							computeFscFromAccum(acc1, H, it.res.fsc_masked);
							computeFscFromAccum(acc2, H, it.res.fsc_random_masked);
							double *fsc_w_dst = w.h_pin_fsc_w + k * static_cast<size_t>(H);
							computeLocresFilterFromFscs(cfg, N, H, h_pencil_d2, it.res, fsc_w_dst, it.fp);
							if (it.fp.r2_cut >= 0 && it.fp.num_inv_pencils > 0)
								any_inv = true;
						}
					}

					// Phase 3: Enqueue ALL m inverse transforms into d_b_out[M] -> h_pin_out[cur_slot][M]
					if (ok && any_inv)
					{
						const size_t batch_fsc_w_bytes = m * static_cast<size_t>(H) * sizeof(double);
						if (cudaMemcpyAsync(w.d_fsc_w, w.h_pin_fsc_w, batch_fsc_w_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess)
							ok = false;

						for (size_t k = 0; ok && k < m; k++)
						{
							const BatchPointItem &it = cur_batch[k];
							if (it.is_empty || it.fp.r2_cut < 0 || it.fp.num_inv_pencils <= 0)
								continue;
							ok = enqueueLocresInverseFast(
								w,
								w.d_fsc_w + k * static_cast<size_t>(H),
								it.fp,
								it.z0, it.y0, it.x0, it.Lz, it.Ly, it.Lx,
								w.d_b_out + k * w.bbox_elems,
								w.h_pin_out[cur_slot] + k * w.bbox_elems);
						}
					}

					if (ok && cudaEventRecord(w.ev_inv_done, w.stream) != cudaSuccess)
						ok = false;

					// In MPI mode (before releasing semaphore) or self-check mode: sync inverse now
					if (ok && (use_mpi_sem || batch_needs_check))
					{
						if (cudaEventSynchronize(w.ev_inv_done) != cudaSuccess)
							ok = false;
					}

					if (ok && batch_needs_check)
					{
						ok = runSelfCheckOnBatch(cur_batch, cur_slot);
					}

					if (!ok)
						cudaGetLastError();
				}
			} // MPI semaphore (if used) released here!

			if (!ok)
			{
				std::lock_guard<std::mutex> lk(host_mutex);
				runtime_failed.store(true);
				if (runtime_err.empty())
					runtime_err = "CUDA/cuFFT runtime error on GPU " + std::to_string(w.dev_id);
				has_prev = false;
				break;
			}

			if (abort_requested.load(std::memory_order_relaxed))
				break;

			if (use_mpi_sem || batch_needs_check)
			{
				// Already synced inverse (and passed self-check if enabled): commit on host outside semaphore
				commitBatchHost(cur_batch, cur_slot);
			}
			else
			{
				// Keep inverse in-flight and overlap host commit with next batch's forward GPU pass!
				prev_batch.swap(cur_batch);
				prev_slot = cur_slot;
				cur_slot = 1 - cur_slot;
				has_prev = true;
			}
		}

		// Flush final overlapped batch
		if (has_prev && !runtime_failed.load() && !self_check_failed.load())
		{
			if (cudaEventSynchronize(w.ev_inv_done) != cudaSuccess)
			{
				std::lock_guard<std::mutex> lk(host_mutex);
				runtime_failed.store(true);
				if (runtime_err.empty())
					runtime_err = "CUDA event sync (final inverse) failed on GPU " + std::to_string(w.dev_id);
			}
			else if (!abort_requested.load(std::memory_order_relaxed))
			{
				commitBatchHost(prev_batch, prev_slot);
			}
		}
	};

	auto runWorker = [&](int wi)
	{
		if (fast_mode == 0)
			legacyWorkerLoop(wi);
		else
			fastWorkerLoop(wi);
	};

	if (active_worker_indices.size() == 1)
	{
		runWorker(active_worker_indices[0]);
	}
	else
	{
		std::vector<std::thread> threads;
		threads.reserve(active_worker_indices.size());
		for (int wi : active_worker_indices)
			threads.emplace_back(runWorker, wi);
		for (auto &t : threads)
			t.join();
	}

	// Clean up all GPU workers explicitly before returning or throwing
	for (auto &w : workers)
		w.destroy();

	if (self_check_failed.load())
	{
		REPORT_ERROR(self_check_err);
	}

	if (aborted_out)
		return true;

	if (runtime_failed.load())
	{
		fail_reason = runtime_err.empty() ? "CUDA/cuFFT runtime error in locres" : runtime_err;
		return false;
	}

	return true;
}

// ==================== Public API: cudaPostprocessRunStandard ====================

bool cudaPostprocessRunStandard(
	const CudaPostprocessStdConfig &cfg,
	const RFLOAT *h_I1_in,
	const RFLOAT *h_I2_in,
	const RFLOAT *h_Im_in,
	RFLOAT *h_I1_out,
	const CudaPostprocessStdCallbacks &cbs,
	bool &rng_consumed_out,
	bool &host_mutated_out,
	bool &user_error_out,
	std::string &fail_reason)
{
	rng_consumed_out = false;
	host_mutated_out = false;
	user_error_out = false;
	fail_reason.clear();

	const int Z = cfg.box_z;
	const int Y = cfg.box_y;
	const int X = cfg.box_x;
	if (Z <= 0 || Y <= 0 || X <= 0 || !h_I1_in || !h_I2_in || !h_I1_out)
	{
		fail_reason = "Invalid arguments to cudaPostprocessRunStandard";
		return false;
	}
	if (cfg.do_mask && !h_Im_in)
	{
		fail_reason = "Missing mask buffer for cudaPostprocessRunStandard";
		return false;
	}

	std::vector<int> devs;
	if (!cudaResolveGpuDevices(cfg.gpu_ids, devs) || devs.empty())
	{
		fail_reason = "No usable CUDA devices found for --gpu";
		return false;
	}
	const int dev_id = devs[0];

	ScopedCudaDeviceGuard dev_guard(true, dev_id);
	if (!dev_guard.ok())
	{
		fail_reason = "cudaSetDevice failed on GPU " + std::to_string(dev_id);
		return false;
	}

	CudaDeviceSemGuard sem_guard;
	if (!sem_guard.lock(dev_id, PP_SEM_MAGIC))
	{
		fail_reason = "Failed to acquire GPU semaphore on GPU " + std::to_string(dev_id);
		return false;
	}

	const int H = X / 2 + 1;
	const int real_pitch = 2 * H;
	const size_t r_elems = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(X);
	const size_t f_elems = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const double inv_r_elems = 1.0 / static_cast<double>(r_elems);

	// RAII device resource guard declared AFTER dev_guard (and sem_guard) so any early
	// return or exception thrown inside host callbacks releases cuFFT plans & VRAM while
	// dev_id is still active (after synchronizing device before cufftDestroy).
	struct StdGpuResources
	{
		cufftHandle plan_d2z = 0;
		cufftHandle plan_z2d = 0;
		bool has_d2z = false;
		bool has_z2d = false;
		cufftDoubleComplex *d_buf1 = nullptr;
		cufftDoubleComplex *d_buf2 = nullptr;
		double *d_mask = nullptr;
		double *d_fsc_accum = nullptr;
		double *d_lnF = nullptr;
		unsigned long long *d_cnt = nullptr;
		double *d_fsc_w = nullptr;
		double *d_mtf_resol = nullptr;
		double *d_mtf_value = nullptr;
		void *d_work = nullptr;

		void release()
		{
			if (has_d2z || has_z2d || d_work || d_buf1 || d_buf2)
				cudaDeviceSynchronize();
			if (has_d2z) { cufftDestroy(plan_d2z); has_d2z = false; }
			if (has_z2d) { cufftDestroy(plan_z2d); has_z2d = false; }
			if (d_work) { cudaFree(d_work); d_work = nullptr; }
			if (d_mtf_value) { cudaFree(d_mtf_value); d_mtf_value = nullptr; }
			if (d_mtf_resol) { cudaFree(d_mtf_resol); d_mtf_resol = nullptr; }
			if (d_fsc_w) { cudaFree(d_fsc_w); d_fsc_w = nullptr; }
			if (d_cnt) { cudaFree(d_cnt); d_cnt = nullptr; }
			if (d_lnF) { cudaFree(d_lnF); d_lnF = nullptr; }
			if (d_fsc_accum) { cudaFree(d_fsc_accum); d_fsc_accum = nullptr; }
			if (d_mask) { cudaFree(d_mask); d_mask = nullptr; }
			if (d_buf2) { cudaFree(d_buf2); d_buf2 = nullptr; }
			if (d_buf1) { cudaFree(d_buf1); d_buf1 = nullptr; }
			cudaGetLastError();
		}

		~StdGpuResources() { release(); }
	} gpu;

	cufftHandle &plan_d2z = gpu.plan_d2z;
	cufftHandle &plan_z2d = gpu.plan_z2d;
	bool &has_d2z = gpu.has_d2z;
	bool &has_z2d = gpu.has_z2d;
	cufftDoubleComplex *&d_buf1 = gpu.d_buf1;
	cufftDoubleComplex *&d_buf2 = gpu.d_buf2;
	double *&d_mask = gpu.d_mask;
	double *&d_fsc_accum = gpu.d_fsc_accum;
	double *&d_lnF = gpu.d_lnF;
	unsigned long long *&d_cnt = gpu.d_cnt;
	double *&d_fsc_w = gpu.d_fsc_w;
	double *&d_mtf_resol = gpu.d_mtf_resol;
	double *&d_mtf_value = gpu.d_mtf_value;
	void *&d_work = gpu.d_work;

	// Create 3D in-place D2Z & Z2D plans with manual workspace allocation BEFORE memory check
	long long int n[3] = { Z, Y, X };
	long long int r_embed[3] = { Z, Y, real_pitch };
	long long int c_embed[3] = { Z, Y, H };
	const long long int rdist = static_cast<long long int>(Z) * static_cast<long long int>(Y) * static_cast<long long int>(real_pitch);
	const long long int cdist = static_cast<long long int>(Z) * static_cast<long long int>(Y) * static_cast<long long int>(H);
	size_t ws_d2z = 0, ws_z2d = 0;

	if (cufftCreate(&plan_d2z) != CUFFT_SUCCESS) { fail_reason = "cufftCreate(3d d2z) failed"; return false; }
	has_d2z = true;
	if (cufftSetAutoAllocation(plan_d2z, 0) != CUFFT_SUCCESS ||
		cufftMakePlanMany64(plan_d2z, 3, n, r_embed, 1, rdist, c_embed, 1, cdist, CUFFT_D2Z, 1, &ws_d2z) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftMakePlanMany64(3d d2z) failed";
		return false;
	}

	if (cufftCreate(&plan_z2d) != CUFFT_SUCCESS) { fail_reason = "cufftCreate(3d z2d) failed"; return false; }
	has_z2d = true;
	if (cufftSetAutoAllocation(plan_z2d, 0) != CUFFT_SUCCESS ||
		cufftMakePlanMany64(plan_z2d, 3, n, c_embed, 1, cdist, r_embed, 1, rdist, CUFFT_Z2D, 1, &ws_z2d) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftMakePlanMany64(3d z2d) failed";
		return false;
	}

	const size_t ws_max = std::max(ws_d2z, ws_z2d);
	const size_t buf_bytes = f_elems * sizeof(cufftDoubleComplex);
	const size_t mask_bytes = cfg.do_mask ? (r_elems * sizeof(double)) : 0;
	const size_t accum_bytes = static_cast<size_t>(3 * H) * sizeof(double);
	const size_t lnf_bytes = static_cast<size_t>(H) * sizeof(double);
	const size_t cnt_bytes = static_cast<size_t>(H) * sizeof(unsigned long long);
	const size_t mtf_bytes = cfg.has_mtf ? (cfg.mtf_resol.size() * sizeof(double)) : 0;
	const size_t total_req = 2 * buf_bytes + mask_bytes + ws_max + accum_bytes + 2 * lnf_bytes + cnt_bytes + 2 * mtf_bytes;

	size_t mem_free = 0, mem_tot = 0;
	const bool vram_ok = (cudaMemGetInfo(&mem_free, &mem_tot) == cudaSuccess)
	                  && (mem_free > PP_BASE_VRAM_MARGIN)
	                  && ((mem_free - PP_BASE_VRAM_MARGIN) > cfg.min_free_bytes)
	                  && ((mem_free - PP_BASE_VRAM_MARGIN - cfg.min_free_bytes) > total_req);
	if (!vram_ok)
	{
		fail_reason = "Insufficient GPU memory on GPU " + std::to_string(dev_id)
		            + " (need " + std::to_string(total_req >> 20) + " MiB, free " + std::to_string(mem_free >> 20) + " MiB)";
		return false;
	}

	if (cudaMalloc(&d_buf1, buf_bytes) != cudaSuccess ||
		cudaMalloc(&d_buf2, buf_bytes) != cudaSuccess ||
		(mask_bytes > 0 && cudaMalloc(&d_mask, mask_bytes) != cudaSuccess) ||
		cudaMalloc(&d_fsc_accum, accum_bytes) != cudaSuccess ||
		cudaMalloc(&d_lnF, lnf_bytes) != cudaSuccess ||
		cudaMalloc(&d_cnt, cnt_bytes) != cudaSuccess ||
		cudaMalloc(&d_fsc_w, lnf_bytes) != cudaSuccess ||
		(mtf_bytes > 0 && cudaMalloc(&d_mtf_resol, mtf_bytes) != cudaSuccess) ||
		(mtf_bytes > 0 && cudaMalloc(&d_mtf_value, mtf_bytes) != cudaSuccess) ||
		(ws_max > 0 && cudaMalloc(&d_work, ws_max) != cudaSuccess))
	{
		fail_reason = "cudaMalloc failed in cudaPostprocessRunStandard";
		return false;
	}

	if (ws_max > 0)
	{
		if (cufftSetWorkArea(plan_d2z, d_work) != CUFFT_SUCCESS ||
			cufftSetWorkArea(plan_z2d, d_work) != CUFFT_SUCCESS)
		{
			fail_reason = "cufftSetWorkArea failed in cudaPostprocessRunStandard";
			return false;
		}
	}

	if (cfg.has_mtf && !cfg.mtf_resol.empty())
	{
		if (cudaMemcpy(d_mtf_resol, cfg.mtf_resol.data(), mtf_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
			cudaMemcpy(d_mtf_value, cfg.mtf_value.data(), mtf_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
		{
			fail_reason = "H2D MTF copy failed";
			return false;
		}
	}

	const int threads = 256;
	const int blocks_f = static_cast<int>(std::min<size_t>((f_elems + threads - 1) / threads, 65535ULL));
	const int blocks_r = static_cast<int>(std::min<size_t>((r_elems + threads - 1) / threads, 65535ULL));
	const int blocks_red = static_cast<int>(std::min<size_t>((f_elems + threads - 1) / threads, 256ULL));

	// Helper: upload real [Z, Y, X] into pitched in-place d_buf [Z, Y, 2*H]
	auto uploadRealPitched = [&](const RFLOAT *h_src, cufftDoubleComplex *d_dst) -> bool
	{
		if (sizeof(RFLOAT) == sizeof(double))
		{
			return cudaMemcpy2D(
				reinterpret_cast<double *>(d_dst),
				static_cast<size_t>(real_pitch) * sizeof(double),
				h_src,
				static_cast<size_t>(X) * sizeof(double),
				static_cast<size_t>(X) * sizeof(double),
				static_cast<size_t>(Z) * static_cast<size_t>(Y),
				cudaMemcpyHostToDevice) == cudaSuccess;
		}
		else
		{
			std::vector<double> tmp(r_elems);
			for (size_t i = 0; i < r_elems; i++)
				tmp[i] = static_cast<double>(h_src[i]);
			return cudaMemcpy2D(
				reinterpret_cast<double *>(d_dst),
				static_cast<size_t>(real_pitch) * sizeof(double),
				tmp.data(),
				static_cast<size_t>(X) * sizeof(double),
				static_cast<size_t>(X) * sizeof(double),
				static_cast<size_t>(Z) * static_cast<size_t>(Y),
				cudaMemcpyHostToDevice) == cudaSuccess;
		}
	};

	auto downloadRealPitched = [&](const cufftDoubleComplex *d_src, RFLOAT *h_dst) -> bool
	{
		if (sizeof(RFLOAT) == sizeof(double))
		{
			return cudaMemcpy2D(
				h_dst,
				static_cast<size_t>(X) * sizeof(double),
				reinterpret_cast<const double *>(d_src),
				static_cast<size_t>(real_pitch) * sizeof(double),
				static_cast<size_t>(X) * sizeof(double),
				static_cast<size_t>(Z) * static_cast<size_t>(Y),
				cudaMemcpyDeviceToHost) == cudaSuccess;
		}
		else
		{
			std::vector<double> tmp(r_elems);
			if (cudaMemcpy2D(
				tmp.data(),
				static_cast<size_t>(X) * sizeof(double),
				reinterpret_cast<const double *>(d_src),
				static_cast<size_t>(real_pitch) * sizeof(double),
				static_cast<size_t>(X) * sizeof(double),
				static_cast<size_t>(Z) * static_cast<size_t>(Y),
				cudaMemcpyDeviceToHost) != cudaSuccess)
				return false;
			for (size_t i = 0; i < r_elems; i++)
				h_dst[i] = static_cast<RFLOAT>(tmp[i]);
			return true;
		}
	};

	auto downloadFT = [&](const cufftDoubleComplex *d_src, std::vector<Complex> &h_dst) -> bool
	{
		h_dst.resize(f_elems);
		if (sizeof(Complex) == sizeof(cufftDoubleComplex))
		{
			return cudaMemcpy(h_dst.data(), d_src, buf_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
		}
		else
		{
			std::vector<cufftDoubleComplex> tmp(f_elems);
			if (cudaMemcpy(tmp.data(), d_src, buf_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
				return false;
			for (size_t i = 0; i < f_elems; i++)
				h_dst[i] = Complex(static_cast<RFLOAT>(tmp[i].x), static_cast<RFLOAT>(tmp[i].y));
			return true;
		}
	};

	auto uploadFT = [&](const std::vector<Complex> &h_src, cufftDoubleComplex *d_dst) -> bool
	{
		if (sizeof(Complex) == sizeof(cufftDoubleComplex))
		{
			return cudaMemcpy(d_dst, h_src.data(), buf_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
		}
		else
		{
			std::vector<cufftDoubleComplex> tmp(f_elems);
			for (size_t i = 0; i < f_elems; i++)
			{
				tmp[i].x = static_cast<double>(h_src[i].real);
				tmp[i].y = static_cast<double>(h_src[i].imag);
			}
			return cudaMemcpy(d_dst, tmp.data(), buf_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
		}
	};

	auto computeFscOnGpu = [&](std::vector<RFLOAT> &fsc_out) -> bool
	{
		if (cudaMemset(d_fsc_accum, 0, accum_bytes) != cudaSuccess) return false;
		if (H <= LOCRES_SHMEM_SHELLS)
			k_getFSC3DShared<<<blocks_red, threads>>>(d_buf1, d_buf2, Z, Y, H, d_fsc_accum);
		else
			k_getFSC3DGlobal<<<blocks_f, threads>>>(d_buf1, d_buf2, Z, Y, H, d_fsc_accum);
		if (cudaGetLastError() != cudaSuccess) return false;
		std::vector<double> h_acc(static_cast<size_t>(3 * H));
		if (cudaMemcpy(h_acc.data(), d_fsc_accum, accum_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
		fsc_out.resize(static_cast<size_t>(H));
		for (int s = 0; s < H; s++)
			fsc_out[static_cast<size_t>(s)] = static_cast<RFLOAT>(h_acc[s] / std::sqrt(h_acc[H + s] * h_acc[2 * H + s]));
		return true;
	};

	auto computeGuinierOnGpu = [&](std::vector<fit_point2D> &guinier) -> bool
	{
		if (cudaMemset(d_lnF, 0, lnf_bytes) != cudaSuccess ||
			cudaMemset(d_cnt, 0, cnt_bytes) != cudaSuccess)
			return false;
		if (H <= LOCRES_SHMEM_SHELLS)
			k_makeGuinier3DShared<<<blocks_red, threads>>>(d_buf1, Z, Y, H, d_lnF, d_cnt);
		else
			k_makeGuinier3DGlobal<<<blocks_f, threads>>>(d_buf1, Z, Y, H, d_lnF, d_cnt);
		if (cudaGetLastError() != cudaSuccess) return false;
		std::vector<double> h_lnF(static_cast<size_t>(H));
		std::vector<unsigned long long> h_cnt(static_cast<size_t>(H));
		if (cudaMemcpy(h_lnF.data(), d_lnF, lnf_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
			cudaMemcpy(h_cnt.data(), d_cnt, cnt_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
			return false;
		buildGuinierPointsFromShells(h_lnF, h_cnt, X, cfg.angpix, cfg.fit_minres, cfg.fit_maxres, guinier);
		return true;
	};

	// Step 1: Forward 3D FFT of I1 and I2 + unmasked FSC
	if (!uploadRealPitched(h_I1_in, d_buf1) ||
		cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf1), d_buf1) != CUFFT_SUCCESS)
	{
		fail_reason = "Forward D2Z(I1) failed";
		return false;
	}
	k_scaleComplex<<<blocks_f, threads>>>(d_buf1, f_elems, inv_r_elems);
	if (cudaGetLastError() != cudaSuccess) { fail_reason = "k_scaleComplex(I1) failed"; return false; }

	if (!uploadRealPitched(h_I2_in, d_buf2) ||
		cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf2), d_buf2) != CUFFT_SUCCESS)
	{
		fail_reason = "Forward D2Z(I2) failed";
		return false;
	}
	k_scaleComplex<<<blocks_f, threads>>>(d_buf2, f_elems, inv_r_elems);
	if (cudaGetLastError() != cudaSuccess) { fail_reason = "k_scaleComplex(I2) failed"; return false; }

	std::vector<RFLOAT> fsc_unmasked, fsc_masked, fsc_random_masked;
	if (!computeFscOnGpu(fsc_unmasked))
	{
		fail_reason = "GPU unmasked getFSC failed";
		return false;
	}

	std::vector<Complex> h_FT1, h_FT2, h_FTsum;

	if (cfg.do_mask)
	{
		int randomize_at = -1;
		if (!cbs.on_unmasked_fsc(fsc_unmasked, randomize_at))
		{
			user_error_out = true;
			return false;
		}

		// Save FT1, FT2 to host for host-side RNG randomization + FTsum formation (and optional --half_maps)
		if (!downloadFT(d_buf1, h_FT1) || !downloadFT(d_buf2, h_FT2))
		{
			fail_reason = "D2H FT1/FT2 failed";
			return false;
		}

		// Form FTsum = 0.5 * (FT1 + FT2) BEFORE phase randomization!
		h_FTsum.resize(f_elems);
		for (size_t i = 0; i < f_elems; i++)
		{
			h_FTsum[i] = Complex(
				static_cast<RFLOAT>(0.5) * (h_FT1[i].real + h_FT2[i].real),
				static_cast<RFLOAT>(0.5) * (h_FT1[i].imag + h_FT2[i].imag));
		}

		// Upload mask
		if (sizeof(RFLOAT) == sizeof(double))
		{
			if (cudaMemcpy(d_mask, h_Im_in, mask_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
			{
				fail_reason = "H2D mask failed";
				return false;
			}
		}
		else
		{
			std::vector<double> tmp_m(r_elems);
			for (size_t i = 0; i < r_elems; i++)
				tmp_m[i] = static_cast<double>(h_Im_in[i]);
			if (cudaMemcpy(d_mask, tmp_m.data(), mask_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
			{
				fail_reason = "H2D mask fp32->fp64 failed";
				return false;
			}
		}

		// Compute fsc_masked on GPU
		if (!uploadRealPitched(h_I1_in, d_buf1)) { fail_reason = "H2D I1 (masked) failed"; return false; }
		k_multiplyPitchedMask3D<<<blocks_r, threads>>>(reinterpret_cast<double *>(d_buf1), d_mask, Z, Y, X, real_pitch);
		if (cudaGetLastError() != cudaSuccess ||
			cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf1), d_buf1) != CUFFT_SUCCESS)
		{
			fail_reason = "Masked D2Z(I1) failed";
			return false;
		}
		k_scaleComplex<<<blocks_f, threads>>>(d_buf1, f_elems, inv_r_elems);
		if (cudaGetLastError() != cudaSuccess) { fail_reason = "k_scaleComplex(I1m) failed"; return false; }

		if (!uploadRealPitched(h_I2_in, d_buf2)) { fail_reason = "H2D I2 (masked) failed"; return false; }
		k_multiplyPitchedMask3D<<<blocks_r, threads>>>(reinterpret_cast<double *>(d_buf2), d_mask, Z, Y, X, real_pitch);
		if (cudaGetLastError() != cudaSuccess ||
			cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf2), d_buf2) != CUFFT_SUCCESS)
		{
			fail_reason = "Masked D2Z(I2) failed";
			return false;
		}
		k_scaleComplex<<<blocks_f, threads>>>(d_buf2, f_elems, inv_r_elems);
		if (cudaGetLastError() != cudaSuccess) { fail_reason = "k_scaleComplex(I2m) failed"; return false; }

		if (!computeFscOnGpu(fsc_masked))
		{
			fail_reason = "GPU masked getFSC failed";
			return false;
		}

		// Strictly HOST-SIDE RNG phase randomization (exact sequential RNG order: half1 then half2)
		rng_consumed_out = true;
		host_mutated_out = true;
		if (!cfg.write_halfmaps)
		{
			cbs.on_randomize_ft(h_FT1.data(), Z, Y, H, randomize_at);
			if (!uploadFT(h_FT1, d_buf1)) { fail_reason = "H2D rand FT1 failed"; return false; }
			std::vector<Complex>().swap(h_FT1);

			if (cufftExecZ2D(plan_z2d, d_buf1, reinterpret_cast<cufftDoubleReal *>(d_buf1)) != CUFFT_SUCCESS)
			{
				fail_reason = "Z2D(rand FT1) failed";
				return false;
			}
			k_multiplyPitchedMask3D<<<blocks_r, threads>>>(reinterpret_cast<double *>(d_buf1), d_mask, Z, Y, X, real_pitch);
			if (cudaGetLastError() != cudaSuccess ||
				cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf1), d_buf1) != CUFFT_SUCCESS)
			{
				fail_reason = "D2Z(rand I1*Im) failed";
				return false;
			}
			k_scaleComplex<<<blocks_f, threads>>>(d_buf1, f_elems, inv_r_elems);

			cbs.on_randomize_ft(h_FT2.data(), Z, Y, H, randomize_at);
			if (!uploadFT(h_FT2, d_buf2)) { fail_reason = "H2D rand FT2 failed"; return false; }
			std::vector<Complex>().swap(h_FT2);

			if (cufftExecZ2D(plan_z2d, d_buf2, reinterpret_cast<cufftDoubleReal *>(d_buf2)) != CUFFT_SUCCESS)
			{
				fail_reason = "Z2D(rand FT2) failed";
				return false;
			}
			k_multiplyPitchedMask3D<<<blocks_r, threads>>>(reinterpret_cast<double *>(d_buf2), d_mask, Z, Y, X, real_pitch);
			if (cudaGetLastError() != cudaSuccess ||
				cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf2), d_buf2) != CUFFT_SUCCESS)
			{
				fail_reason = "D2Z(rand I2*Im) failed";
				return false;
			}
			k_scaleComplex<<<blocks_f, threads>>>(d_buf2, f_elems, inv_r_elems);
		}
		else
		{
			// Preserve un-randomized h_FT1, h_FT2 for --half_maps
			std::vector<Complex> h_tmp = h_FT1;
			cbs.on_randomize_ft(h_tmp.data(), Z, Y, H, randomize_at);
			if (!uploadFT(h_tmp, d_buf1)) { fail_reason = "H2D rand FT1 failed"; return false; }
			if (cufftExecZ2D(plan_z2d, d_buf1, reinterpret_cast<cufftDoubleReal *>(d_buf1)) != CUFFT_SUCCESS)
			{
				fail_reason = "Z2D(rand FT1) failed";
				return false;
			}
			k_multiplyPitchedMask3D<<<blocks_r, threads>>>(reinterpret_cast<double *>(d_buf1), d_mask, Z, Y, X, real_pitch);
			if (cudaGetLastError() != cudaSuccess ||
				cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf1), d_buf1) != CUFFT_SUCCESS)
			{
				fail_reason = "D2Z(rand I1*Im) failed";
				return false;
			}
			k_scaleComplex<<<blocks_f, threads>>>(d_buf1, f_elems, inv_r_elems);

			h_tmp = h_FT2;
			cbs.on_randomize_ft(h_tmp.data(), Z, Y, H, randomize_at);
			if (!uploadFT(h_tmp, d_buf2)) { fail_reason = "H2D rand FT2 failed"; return false; }
			std::vector<Complex>().swap(h_tmp);
			if (cufftExecZ2D(plan_z2d, d_buf2, reinterpret_cast<cufftDoubleReal *>(d_buf2)) != CUFFT_SUCCESS)
			{
				fail_reason = "Z2D(rand FT2) failed";
				return false;
			}
			k_multiplyPitchedMask3D<<<blocks_r, threads>>>(reinterpret_cast<double *>(d_buf2), d_mask, Z, Y, X, real_pitch);
			if (cudaGetLastError() != cudaSuccess ||
				cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf2), d_buf2) != CUFFT_SUCCESS)
			{
				fail_reason = "D2Z(rand I2*Im) failed";
				return false;
			}
			k_scaleComplex<<<blocks_f, threads>>>(d_buf2, f_elems, inv_r_elems);
		}

		if (cudaGetLastError() != cudaSuccess || !computeFscOnGpu(fsc_random_masked))
		{
			fail_reason = "GPU random-masked getFSC failed";
			return false;
		}

		// Upload FTsum into d_buf1 for sharpening
		if (!uploadFT(h_FTsum, d_buf1))
		{
			fail_reason = "H2D FTsum failed";
			return false;
		}
		std::vector<Complex>().swap(h_FTsum);
	}
	else
	{
		// !do_mask: keep un-randomized FT1/FT2 only if --half_maps, form FTsum = 0.5*(FT1+FT2) directly on GPU!
		if (cfg.write_halfmaps)
		{
			if (!downloadFT(d_buf1, h_FT1) || !downloadFT(d_buf2, h_FT2))
			{
				fail_reason = "D2H FT1/FT2 (--half_maps) failed";
				return false;
			}
		}
		k_averageComplexInPlace<<<blocks_f, threads>>>(d_buf1, d_buf2, f_elems);
		if (cudaGetLastError() != cudaSuccess)
		{
			fail_reason = "k_averageComplexInPlace failed";
			return false;
		}
	}

	// Host computes fsc_true, global_resol, fract_resol, mask checks, and applied_low_pass
	std::vector<RFLOAT> fsc_true;
	double applied_low_pass = 0.0;
	cbs.on_fscs_ready(fsc_unmasked, fsc_masked, fsc_random_masked, fsc_true, applied_low_pass);

	// Prepare FSC weights on GPU (if do_fsc_weighting)
	int ires_max = 0;
	long long r2_fsc_max = 0;
	if (cfg.do_fsc_weighting && !fsc_true.empty())
	{
		for (int i = 0; i < static_cast<int>(fsc_true.size()); i++)
		{
			if (fsc_true[static_cast<size_t>(i)] < static_cast<RFLOAT>(0.0001))
				break;
			ires_max = i;
		}
		std::vector<double> h_fsc_w(static_cast<size_t>(H), 0.0);
		for (int i = 0; i <= ires_max; i++)
		{
			const double fsc = static_cast<double>(fsc_true[static_cast<size_t>(i)]);
			h_fsc_w[static_cast<size_t>(i)] = (fsc > 0.0) ? std::sqrt((2.0 * fsc) / (1.0 + fsc)) : 0.0;
		}
		r2_fsc_max = static_cast<long long>(ires_max) * static_cast<long long>(ires_max) + static_cast<long long>(ires_max);
		if (cudaMemcpy(d_fsc_w, h_fsc_w.data(), lnf_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
		{
			fail_reason = "H2D fsc_w failed";
			return false;
		}
	}

	// GPU sharpen helper operating in-place on d_buf1 -> downloads real map into h_I1_out
	auto sharpenInPlaceOnGpu = [&](
		bool record_guinier,
		bool use_auto_bfac_cb,
		double &bfac_inout,
		std::vector<fit_point2D> &guinierin,
		std::vector<fit_point2D> &guinierinvmtf,
		std::vector<fit_point2D> &guinierweighted,
		std::vector<fit_point2D> &guiniersharpen) -> bool
	{
		if (record_guinier)
		{
			if (!computeGuinierOnGpu(guinierin)) return false;
		}

		if (cfg.has_mtf && !cfg.mtf_resol.empty())
		{
			const double xsize_ang = cfg.angpix * static_cast<double>(X);
			const double nyq = 1.0 / (2.0 * cfg.angpix);
			k_divideByMtf3D<<<blocks_f, threads>>>(
				d_buf1, Z, Y, H, d_mtf_resol, d_mtf_value,
				static_cast<int>(cfg.mtf_resol.size()), cfg.mtf_res_per_elem, xsize_ang, nyq);
			if (cudaGetLastError() != cudaSuccess) return false;
			if (record_guinier)
			{
				if (!computeGuinierOnGpu(guinierinvmtf)) return false;
			}
		}

		if (cfg.do_fsc_weighting)
		{
			if (fsc_true.empty())
			{
				if (cudaMemset(d_buf1, 0, buf_bytes) != cudaSuccess) return false;
			}
			else
			{
				k_applyFscWeighting3D<<<blocks_f, threads>>>(d_buf1, Z, Y, H, d_fsc_w, ires_max, r2_fsc_max);
				if (cudaGetLastError() != cudaSuccess) return false;
			}
			if (record_guinier || use_auto_bfac_cb)
			{
				if (!computeGuinierOnGpu(guinierweighted)) return false;
			}
		}
		else if (use_auto_bfac_cb)
		{
			// BLOCKER B3: !do_fsc_weighting && do_auto_bfac -> reuse without redundant GPU scan
			if (record_guinier)
				guinierweighted = cfg.has_mtf ? guinierinvmtf : guinierin;
			else if (!computeGuinierOnGpu(guinierweighted))
				return false;
		}

		if (use_auto_bfac_cb)
		{
			bfac_inout = cbs.on_determine_bfactor(guinierweighted);
		}

		if (std::fabs(bfac_inout) > 0.0)
		{
			const double ori_ang = static_cast<double>(X) * cfg.angpix;
			const double nyq = 1.0 / (cfg.angpix * 2.0);
			const double neg_bf_4 = -(bfac_inout / 4.0);
			k_applyBFactor3D<<<blocks_f, threads>>>(d_buf1, Z, Y, H, ori_ang, nyq, neg_bf_4);
			if (cudaGetLastError() != cudaSuccess) return false;
		}

		if (record_guinier && (cfg.do_auto_bfac || std::fabs(cfg.adhoc_bfac) > 0.0))
		{
			if (std::fabs(bfac_inout) > 0.0)
			{
				if (!computeGuinierOnGpu(guiniersharpen)) return false;
			}
			else
			{
				guiniersharpen = guinierweighted;
			}
		}

		if (applied_low_pass != 0.0)
		{
			const int ires_filter = ROUND((static_cast<double>(X) * cfg.angpix) / applied_low_pass);
			const int edge_half = cfg.filter_edge_width / 2;
			const double edge_low = std::max(0.0, static_cast<double>(ires_filter - edge_half) / static_cast<double>(X));
			const double edge_high = std::min(static_cast<double>(H), static_cast<double>(ires_filter + edge_half) / static_cast<double>(X));
			const double edge_width = edge_high - edge_low;
			if (edge_high < 0.0)
			{
				if (cudaMemset(d_buf1, 0, buf_bytes) != cudaSuccess) return false;
			}
			else
			{
				k_lowPassFilter3D<<<blocks_f, threads>>>(d_buf1, Z, Y, H, X, edge_low, edge_high, edge_width);
				if (cudaGetLastError() != cudaSuccess) return false;
			}
		}

		// Inverse 3D Z2D (NO 1/R division!)
		if (cufftExecZ2D(plan_z2d, d_buf1, reinterpret_cast<cufftDoubleReal *>(d_buf1)) != CUFFT_SUCCESS ||
			cudaDeviceSynchronize() != cudaSuccess)
			return false;

		host_mutated_out = true;
		if (!downloadRealPitched(d_buf1, h_I1_out) || cudaDeviceSynchronize() != cudaSuccess)
			return false;

		return true;
	};

	// Sharpen merged map
	std::vector<fit_point2D> guinierin, guinierinvmtf, guinierweighted, guiniersharpen;
	double global_bfac = cfg.adhoc_bfac;
	if (!sharpenInPlaceOnGpu(true, true, global_bfac, guinierin, guinierinvmtf, guinierweighted, guiniersharpen))
	{
		fail_reason = "GPU sharpenMap(merged) failed";
		return false;
	}

	// Release GPU semaphore during NAS writes (and if !write_halfmaps, release all GPU resources now!)
	if (!cfg.write_halfmaps)
	{
		gpu.release();
		sem_guard.unlock();
		host_mutated_out = true;
		cbs.on_merged_ready(guinierin, guinierinvmtf, guinierweighted, guiniersharpen, applied_low_pass);
		return true;
	}

	sem_guard.unlock();
	host_mutated_out = true;
	cbs.on_merged_ready(guinierin, guinierinvmtf, guinierweighted, guiniersharpen, applied_low_pass);

	// Sharpen half1 and half2 (with record_guinier = false: skips all 4 Guinier plots!)
	std::vector<fit_point2D> dummy_g1, dummy_g2, dummy_g3, dummy_g4;
	for (int half = 1; half <= 2; half++)
	{
		const std::vector<Complex> &h_half = (half == 1) ? h_FT1 : h_FT2;
		if (!sem_guard.lock(dev_id, PP_SEM_MAGIC))
		{
			fail_reason = "Failed to re-acquire GPU semaphore for halfmap";
			return false;
		}
		if (!uploadFT(h_half, d_buf1))
		{
			fail_reason = "H2D halfmap FT failed";
			return false;
		}
		double half_bfac = global_bfac;
		if (!sharpenInPlaceOnGpu(false, false, half_bfac, dummy_g1, dummy_g2, dummy_g3, dummy_g4))
		{
			fail_reason = "GPU sharpenMap(halfmap) failed";
			return false;
		}
		if (half == 2)
			gpu.release();
		sem_guard.unlock();
		host_mutated_out = true;
		cbs.on_halfmap_ready(half);
	}

	return true;
}

#endif // _CUDA_ENABLED
