// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Strictly opt-in (--gpu) FP32-FFT / FP64-math CUDA acceleration for
 * RELION's own motion correction (--use_own in relion_run_motioncorr[_mpi]).
 *
 * Architecture-portable across sm_75, sm_86, sm_89, sm_120:
 *   - All static shared memory <= 12 KiB per block (<= 48 KiB sm_75 cap)
 *   - cufftSetAutoAllocation(plan, 0) on EVERY cuFFT plan + single shared d_work
 *   - Chunked full-frame batch B = 1..4 (B = 1 for > 30M-pixel super-res)
 *   - CudaDeviceSemGuard ('MCRT') around VRAM budgeting & persistent allocation
 *   - relion_float2half_dev & relion_atomicAdd_double from cuda_float16.cuh
 *   - Zero global CUDA constructors; all internal helpers inside anonymous namespace
 *
 ***************************************************************************/
#include "src/acc/cuda/cuda_motioncorr.h"

#ifdef _CUDA_ENABLED

#include "src/acc/cuda/cuda_float16.cuh"
#include "src/acc/cuda/cuda_reconstruct.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <cufft.h>
#include <map>
#include <sstream>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

// Defined in src/funcs.cpp (host RNG matching stock RELION hot-pixel repair)
float rnd_gaus(float mu, float sigma);

bool cudaMotionCorrGetPciBusId(int dev_id, char out_bus_id[64])
{
	std::memset(out_bus_id, 0, 64);
	if (dev_id < 0)
		return false;
	if (cudaDeviceGetPCIBusId(out_bus_id, 64, dev_id) != cudaSuccess || out_bus_id[0] == '\0')
	{
		cudaGetLastError();
		return false;
	}
	return true;
}

namespace
{

constexpr uint32_t kMotionCorrSemMagic = 0x4D435254u; // 'MCRT'
constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr size_t kMinHeadroomBytes = 768ULL << 20; // 768 MiB safety headroom

struct PatchSpec
{
	int iy, ix;
	int x_start, x_end, y_start, y_end;
	int pnx, pny;
	int x_center, y_center;
	int ccf_nx, ccf_ny, ccf_nfx, ccf_nfy, ccf_nfy_half;
	double ccf_scale_x, ccf_scale_y;
	int search_range;
	size_t ccf_offset_elems; // element offset in d_Fccf_pool
};

struct CcfDims
{
	int ccf_nx = 0, ccf_ny = 0;
	int ccf_nfx = 0, ccf_nfy = 0, ccf_nfy_half = 0;
	double ccf_scale_x = 1.0, ccf_scale_y = 1.0;
	int search_range = 1;
};

struct BlockStatsFP64
{
	double mn;
	double mx;
	double sum;
	double sum2;
};

struct PolyFrameCoeffs
{
	double xC0, xC1, xC2, xC3, xC4, xC5;
	double yC0, yC1, yC2, yC3, yC4, yC5;
};

static int findGoodSizeLocal(int request)
{
	static const int good_numbers[] = {
		192, 216, 256, 288, 324,
		384, 432, 486, 512, 576, 648,
		768, 800, 864, 972, 1024,
		1296, 1536, 1728, 1944,
		2048, 2304, 2592, 3072, 3200,
		3456, 3888, 4096, 4608, 5000, 5184,
		6144, 6250, 6400, 6912, 7776, 8192,
		9216, 10240, 12288, 12500, -1
	};
	for (int i = 0; good_numbers[i] != -1; i++)
	{
		if (good_numbers[i] >= request)
			return good_numbers[i];
	}
	return request;
}

static CcfDims computeCcfDims(int pnx, int pny, double scaled_B, double ccf_downsample)
{
	CcfDims d;
	float ccf_requested_scale = static_cast<float>(ccf_downsample);
	if (ccf_downsample <= 0.0)
	{
		ccf_requested_scale = static_cast<float>(std::sqrt(-std::log(1E-8) / (2.0 * scaled_B)));
	}
	d.ccf_nx = findGoodSizeLocal(static_cast<int>(pnx * ccf_requested_scale));
	d.ccf_ny = findGoodSizeLocal(static_cast<int>(pny * ccf_requested_scale));
	if (d.ccf_nx > pnx) d.ccf_nx = pnx;
	if (d.ccf_ny > pny) d.ccf_ny = pny;
	if (d.ccf_nx % 2 == 1) d.ccf_nx++;
	if (d.ccf_ny % 2 == 1) d.ccf_ny++;
	d.ccf_nfx = d.ccf_nx / 2 + 1;
	d.ccf_nfy = d.ccf_ny;
	d.ccf_nfy_half = d.ccf_ny / 2;
	d.ccf_scale_x = static_cast<double>(pnx) / static_cast<double>(d.ccf_nx);
	d.ccf_scale_y = static_cast<double>(pny) / static_cast<double>(d.ccf_ny);

	int sr = 50;
	sr = static_cast<int>(sr / ((d.ccf_scale_x > d.ccf_scale_y) ? d.ccf_scale_x : d.ccf_scale_y));
	if (sr * 2 + 1 > d.ccf_nx) sr = d.ccf_nx / 2 - 1;
	if (sr * 2 + 1 > d.ccf_ny) sr = d.ccf_ny / 2 - 1;
	if (sr < 1) sr = 1;
	d.search_range = sr;
	return d;
}

static bool createPlan2DManyNoAlloc(
	cufftHandle &plan, int ny, int nx, cufftType type, int batch, size_t &ws_out)
{
	plan = 0;
	ws_out = 0;
	if (cufftCreate(&plan) != CUFFT_SUCCESS)
	{
		plan = 0;
		return false;
	}
	if (cufftSetAutoAllocation(plan, 0) != CUFFT_SUCCESS)
	{
		cufftDestroy(plan);
		plan = 0;
		return false;
	}
	int n[2] = {ny, nx};
	const int nfx = nx / 2 + 1;
	int inembed[2], onembed[2];
	int idist = 0, odist = 0;
	if (type == CUFFT_R2C)
	{
		inembed[0] = ny; inembed[1] = nx;
		onembed[0] = ny; onembed[1] = nfx;
		idist = ny * nx;
		odist = ny * nfx;
	}
	else
	{
		inembed[0] = ny; inembed[1] = nfx;
		onembed[0] = ny; onembed[1] = nx;
		idist = ny * nfx;
		odist = ny * nx;
	}
	cufftResult res = cufftMakePlanMany(
		plan, 2, n,
		inembed, 1, idist,
		onembed, 1, odist,
		type, batch, &ws_out);
	if (res != CUFFT_SUCCESS)
	{
		cufftDestroy(plan);
		plan = 0;
		ws_out = 0;
		return false;
	}
	return true;
}

// ============================================================================
// CUDA Kernels (all static shared memory <= 12 KiB; sm_75..sm_120 safe)
// ============================================================================

__global__ void k_accumFrames(
	const float * __restrict__ d_src,
	float * __restrict__ d_dst,
	size_t npix,
	int B)
{
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= npix) return;
	float s = d_dst[idx];
	for (int b = 0; b < B; b++)
		s += d_src[static_cast<size_t>(b) * npix + idx];
	d_dst[idx] = s;
}

__global__ void k_reduceStatsBlockFP64(
	const float * __restrict__ d_src,
	BlockStatsFP64 * __restrict__ d_out,
	size_t n)
{
	__shared__ double s_min[256];
	__shared__ double s_max[256];
	__shared__ double s_sum[256];
	__shared__ double s_sum2[256];

	const int tid = static_cast<int>(threadIdx.x);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(tid);

	double mn = DBL_MAX;
	double mx = -DBL_MAX;
	double sm = 0.0;
	double sm2 = 0.0;

	for (; idx < n; idx += stride)
	{
		const double v = static_cast<double>(d_src[idx]);
		if (v < mn) mn = v;
		if (v > mx) mx = v;
		sm += v;
		sm2 += v * v;
	}

	s_min[tid] = mn;
	s_max[tid] = mx;
	s_sum[tid] = sm;
	s_sum2[tid] = sm2;
	__syncthreads();

	for (int s = 128; s > 0; s >>= 1)
	{
		if (tid < s)
		{
			if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
			if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
			s_sum[tid] += s_sum[tid + s];
			s_sum2[tid] += s_sum2[tid + s];
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		d_out[blockIdx.x].mn = s_min[0];
		d_out[blockIdx.x].mx = s_max[0];
		d_out[blockIdx.x].sum = s_sum[0];
		d_out[blockIdx.x].sum2 = s_sum2[0];
	}
}

__global__ void k_quantizeF16AndStatsBlockFP64(
	const float * __restrict__ d_src,
	uint16_t * __restrict__ d_f16,
	BlockStatsFP64 * __restrict__ d_out,
	size_t n)
{
	__shared__ double s_min[256];
	__shared__ double s_max[256];
	__shared__ double s_sum[256];
	__shared__ double s_sum2[256];

	const int tid = static_cast<int>(threadIdx.x);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(tid);

	double mn = DBL_MAX;
	double mx = -DBL_MAX;
	double sm = 0.0;
	double sm2 = 0.0;

	for (; idx < n; idx += stride)
	{
		const float vf = d_src[idx];
		d_f16[idx] = relion_float2half_dev(vf);
		const double v = static_cast<double>(vf);
		if (v < mn) mn = v;
		if (v > mx) mx = v;
		sm += v;
		sm2 += v * v;
	}

	s_min[tid] = mn;
	s_max[tid] = mx;
	s_sum[tid] = sm;
	s_sum2[tid] = sm2;
	__syncthreads();

	for (int s = 128; s > 0; s >>= 1)
	{
		if (tid < s)
		{
			if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
			if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
			s_sum[tid] += s_sum[tid + s];
			s_sum2[tid] += s_sum2[tid + s];
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		d_out[blockIdx.x].mn = s_min[0];
		d_out[blockIdx.x].mx = s_max[0];
		d_out[blockIdx.x].sum = s_sum[0];
		d_out[blockIdx.x].sum2 = s_sum2[0];
	}
}

__global__ void k_reduceVarIsumBlockFP64(
	const float * __restrict__ d_Isum,
	double mean,
	double * __restrict__ d_out,
	size_t n)
{
	__shared__ double s_var[256];
	const int tid = static_cast<int>(threadIdx.x);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(tid);

	double vsum = 0.0;
	for (; idx < n; idx += stride)
	{
		const double d = static_cast<double>(d_Isum[idx]) - mean;
		vsum += d * d;
	}
	s_var[tid] = vsum;
	__syncthreads();

	for (int s = 128; s > 0; s >>= 1)
	{
		if (tid < s) s_var[tid] += s_var[tid + s];
		__syncthreads();
	}
	if (tid == 0)
		d_out[blockIdx.x] = s_var[0];
}

// Marks newly detected hot pixels with 2 in d_bBad (preserving static defect/gain==0 == 1)
// and appends all bad pixels (1 or 2) into d_all_bad_idx / d_all_bad_tag up to cap.
__global__ void k_detectHotAndCollectBad(
	const float * __restrict__ d_Isum,
	unsigned char * __restrict__ d_bBad,
	double threshold,
	uint32_t * __restrict__ d_bad_idx,
	unsigned char * __restrict__ d_bad_tag,
	unsigned int * __restrict__ d_bad_count,
	unsigned int cap,
	size_t npix)
{
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= npix) return;

	unsigned char tag = d_bBad[idx];
	if (tag == 0 && static_cast<double>(d_Isum[idx]) > threshold)
	{
		tag = 2;
		d_bBad[idx] = 2;
	}
	if (tag != 0)
	{
		const unsigned int pos = atomicAdd(d_bad_count, 1u);
		if (pos < cap)
		{
			d_bad_idx[pos] = static_cast<uint32_t>(idx);
			d_bad_tag[pos] = tag;
		}
	}
}

__global__ void k_countBadNeighbors(
	const unsigned char * __restrict__ d_bBad,
	const uint32_t * __restrict__ d_bad_idx,
	int * __restrict__ d_bad_nok,
	int n_bad,
	int nx,
	int ny,
	int d_max)
{
	const int k = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	if (k >= n_bad) return;
	const uint32_t idx = d_bad_idx[k];
	const int i = static_cast<int>(idx / static_cast<uint32_t>(nx));
	const int j = static_cast<int>(idx - static_cast<uint32_t>(i) * static_cast<uint32_t>(nx));

	int n_ok = 0;
	for (int dy = -d_max; dy <= d_max; dy++)
	{
		const int y = i + dy;
		if (y < 0 || y >= ny) continue;
		const unsigned char *row = d_bBad + static_cast<size_t>(y) * static_cast<size_t>(nx);
		for (int dx = -d_max; dx <= d_max; dx++)
		{
			const int x = j + dx;
			if (x < 0 || x >= nx) continue;
			if (row[x] == 0) n_ok++;
		}
	}
	d_bad_nok[k] = n_ok;
}

// Repairs bad pixels in B frames inside d_Ibuf using pre-drawn host RNG decisions:
// If d_pick[b * n_bad + k] != 255, select the pick-th valid neighbor in exact (dy, dx) order.
// Otherwise write d_gaus[b * n_bad + k].
__global__ void k_repairHotPixelsBatch(
	float * __restrict__ d_Ibuf,
	const unsigned char * __restrict__ d_bBad,
	const uint32_t * __restrict__ d_bad_idx,
	const uint8_t * __restrict__ d_pick,
	const float * __restrict__ d_gaus,
	int n_bad,
	int B,
	int nx,
	int ny,
	int d_max)
{
	const int k = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int b = static_cast<int>(blockIdx.y);
	if (k >= n_bad || b >= B) return;

	const size_t npix = static_cast<size_t>(nx) * static_cast<size_t>(ny);
	const uint32_t idx = d_bad_idx[k];
	const size_t slot = static_cast<size_t>(b) * static_cast<size_t>(n_bad) + static_cast<size_t>(k);
	const uint8_t pick = d_pick[slot];
	float *frame = d_Ibuf + static_cast<size_t>(b) * npix;

	if (pick == 255u)
	{
		frame[idx] = d_gaus[slot];
		return;
	}

	const int i = static_cast<int>(idx / static_cast<uint32_t>(nx));
	const int j = static_cast<int>(idx - static_cast<uint32_t>(i) * static_cast<uint32_t>(nx));
	int cur = 0;
	for (int dy = -d_max; dy <= d_max; dy++)
	{
		const int y = i + dy;
		if (y < 0 || y >= ny) continue;
		const unsigned char *brow = d_bBad + static_cast<size_t>(y) * static_cast<size_t>(nx);
		const float *frow = frame + static_cast<size_t>(y) * static_cast<size_t>(nx);
		for (int dx = -d_max; dx <= d_max; dx++)
		{
			const int x = j + dx;
			if (x < 0 || x >= nx) continue;
			if (brow[x] != 0) continue;
			if (cur == static_cast<int>(pick))
			{
				frame[idx] = frow[x];
				return;
			}
			cur++;
		}
	}
}

// Exact NewFFT::FwdOnly scaling (/ (float)(nx_src * ny_src)) + optional cropInFourierSpace
__global__ void k_scaleAndCropR2C(
	const cufftComplex * __restrict__ d_src,
	cufftComplex * __restrict__ d_dst,
	int ny_src,
	int nfx_src,
	int ny_dst,
	int nfx_dst,
	float scale,
	int B)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= B) return;

	const size_t n_dst = static_cast<size_t>(ny_dst) * static_cast<size_t>(nfx_dst);
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= n_dst) return;

	const int y = static_cast<int>(idx / static_cast<size_t>(nfx_dst));
	const int x = static_cast<int>(idx - static_cast<size_t>(y) * static_cast<size_t>(nfx_dst));
	const int half_ny_dst = ny_dst / 2;
	const int src_y = (y < half_ny_dst) ? y : (ny_src - ny_dst + y);

	const cufftComplex v = d_src[(static_cast<size_t>(b) * static_cast<size_t>(ny_src) + static_cast<size_t>(src_y)) * static_cast<size_t>(nfx_src) + static_cast<size_t>(x)];
	cufftComplex out;
	out.x = v.x / scale;
	out.y = v.y / scale;
	d_dst[static_cast<size_t>(b) * n_dst + idx] = out;
}

__global__ void k_scaleR2CInPlace(
	cufftComplex * __restrict__ d_data,
	size_t total_elems,
	float scale)
{
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= total_elems) return;
	cufftComplex v = d_data[idx];
	v.x /= scale;
	v.y /= scale;
	d_data[idx] = v;
}

// Extract (ccf_nfy, ccf_nfx) sub-cube from B full working frames using stock L2352 mapping:
// ly = (y > ccf_nfy/2) ? (y - ccf_nfy + nfy) : y
__global__ void k_extractCcfSubcube(
	const cufftComplex * __restrict__ d_src,
	cufftComplex * __restrict__ d_dst,
	int nfy,
	int nfx,
	int ccf_nfy,
	int ccf_nfx,
	int B)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= B) return;

	const size_t ccf_plane = static_cast<size_t>(ccf_nfy) * static_cast<size_t>(ccf_nfx);
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= ccf_plane) return;

	const int y = static_cast<int>(idx / static_cast<size_t>(ccf_nfx));
	const int x = static_cast<int>(idx - static_cast<size_t>(y) * static_cast<size_t>(ccf_nfx));
	const int ccf_half = ccf_nfy / 2;
	const int ly = (y > ccf_half) ? (y - ccf_nfy + nfy) : y;

	d_dst[static_cast<size_t>(b) * ccf_plane + idx] =
		d_src[(static_cast<size_t>(b) * static_cast<size_t>(nfy) + static_cast<size_t>(ly)) * static_cast<size_t>(nfx) + static_cast<size_t>(x)];
}

// Scale R2C output by 1/scale and directly extract (ccf_nfy, ccf_nfx) sub-cube for patch alignment
__global__ void k_scaleAndExtractPatchCcf(
	const cufftComplex * __restrict__ d_src,
	cufftComplex * __restrict__ d_dst,
	int nfy,
	int nfx,
	int ccf_nfy,
	int ccf_nfx,
	float scale)
{
	const size_t ccf_plane = static_cast<size_t>(ccf_nfy) * static_cast<size_t>(ccf_nfx);
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= ccf_plane) return;

	const int y = static_cast<int>(idx / static_cast<size_t>(ccf_nfx));
	const int x = static_cast<int>(idx - static_cast<size_t>(y) * static_cast<size_t>(ccf_nfx));
	const int ccf_half = ccf_nfy / 2;
	const int ly = (y > ccf_half) ? (y - ccf_nfy + nfy) : y;

	cufftComplex v = d_src[static_cast<size_t>(ly) * static_cast<size_t>(nfx) + static_cast<size_t>(x)];
	v.x /= scale;
	v.y /= scale;
	d_dst[idx] = v;
}

// Batched variant of k_scaleAndExtractPatchCcf for P patches sharing identical (nfy, nfx)
__global__ void k_scaleAndExtractPatchCcfBatch(
	const cufftComplex * __restrict__ d_src,
	cufftComplex * __restrict__ d_Fccf_pool,
	const size_t * __restrict__ d_dst_offsets,
	int igroup,
	int nfy,
	int nfx,
	int ccf_nfy,
	int ccf_nfx,
	float scale,
	int P)
{
	const int p = static_cast<int>(blockIdx.y);
	if (p >= P) return;
	const size_t ccf_plane = static_cast<size_t>(ccf_nfy) * static_cast<size_t>(ccf_nfx);
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= ccf_plane) return;

	const int y = static_cast<int>(idx / static_cast<size_t>(ccf_nfx));
	const int x = static_cast<int>(idx - static_cast<size_t>(y) * static_cast<size_t>(ccf_nfx));
	const int ccf_half = ccf_nfy / 2;
	const int ly = (y > ccf_half) ? (y - ccf_nfy + nfy) : y;

	const size_t src_plane = static_cast<size_t>(nfy) * static_cast<size_t>(nfx);
	cufftComplex v = d_src[static_cast<size_t>(p) * src_plane + static_cast<size_t>(ly) * static_cast<size_t>(nfx) + static_cast<size_t>(x)];
	v.x /= scale;
	v.y /= scale;
	cufftComplex *d_dst = d_Fccf_pool + d_dst_offsets[p] + static_cast<size_t>(igroup) * ccf_plane;
	d_dst[idx] = v;
}

// Power spectrum accumulation from a group of frames in d_Fgroup [g_len * ny * nfx]
// Matches stock motioncorr_runner.cpp:1424-1440 bit-for-bit!
__global__ void k_accumPsFromFrames(
	const cufftComplex * __restrict__ d_Fstart,
	float * __restrict__ d_PS,
	int nx,
	int ny,
	int nfx,
	int g_len)
{
	const size_t npix = static_cast<size_t>(nx) * static_cast<size_t>(ny);
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= npix) return;

	const int r = static_cast<int>(idx / static_cast<size_t>(nx));
	const int c = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(nx));
	const int i = r - ny / 2;
	const int j = c - nx / 2;

	int fy, fx;
	if (j > 0)
	{
		fy = (i < 0) ? (i + ny) : i;
		fx = j;
	}
	else
	{
		const int mi = -i;
		fy = (mi < 0) ? (mi + ny) : mi;
		fx = -j;
	}

	const size_t plane = static_cast<size_t>(ny) * static_cast<size_t>(nfx);
	const size_t fidx = static_cast<size_t>(fy) * static_cast<size_t>(nfx) + static_cast<size_t>(fx);

	cufftComplex s = d_Fstart[fidx];
	for (int f = 1; f < g_len; f++)
	{
		const cufftComplex v = d_Fstart[static_cast<size_t>(f) * plane + fidx];
		s.x += v.x;
		s.y += v.y;
	}
	d_PS[idx] += sqrtf(s.x * s.x + s.y * s.y);
}

__global__ void k_addComplexInPlace(
	const cufftComplex * __restrict__ d_src,
	cufftComplex * __restrict__ d_dst,
	size_t n)
{
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	d_dst[idx].x += d_src[idx].x;
	d_dst[idx].y += d_src[idx].y;
}

__global__ void k_cropCenter2D(
	const float * __restrict__ d_src,
	float * __restrict__ d_dst,
	int src_w,
	int src_h,
	int dst_w,
	int dst_h)
{
	const size_t n = static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h);
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	const int y = static_cast<int>(idx / static_cast<size_t>(dst_w));
	const int x = static_cast<int>(idx - static_cast<size_t>(y) * static_cast<size_t>(dst_w));
	const int y_off = src_h / 2 - dst_h / 2;
	const int x_off = src_w / 2 - dst_w / 2;
	d_dst[idx] = d_src[static_cast<size_t>(y + y_off) * static_cast<size_t>(src_w) + static_cast<size_t>(x + x_off)];
}

__global__ void k_clipPatch2D(
	const float * __restrict__ d_src,
	float * __restrict__ d_dst,
	int src_nx,
	int x_start,
	int y_start,
	int pnx,
	int pny)
{
	const size_t n = static_cast<size_t>(pnx) * static_cast<size_t>(pny);
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	const int py = static_cast<int>(idx / static_cast<size_t>(pnx));
	const int px = static_cast<int>(idx - static_cast<size_t>(py) * static_cast<size_t>(pnx));
	d_dst[idx] = d_src[static_cast<size_t>(y_start + py) * static_cast<size_t>(src_nx) + static_cast<size_t>(x_start + px)];
}

// Batched variant of k_clipPatch2D for P patches sharing identical (pny, pnx)
__global__ void k_clipPatchBatch2D(
	const float * __restrict__ d_src,
	float * __restrict__ d_dst,
	int src_nx,
	const int * __restrict__ d_patch_xy, // [2 * P]: (x_start, y_start)
	int pnx,
	int pny,
	int P)
{
	const int p = static_cast<int>(blockIdx.y);
	if (p >= P) return;
	const size_t n = static_cast<size_t>(pnx) * static_cast<size_t>(pny);
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	const int py = static_cast<int>(idx / static_cast<size_t>(pnx));
	const int px = static_cast<int>(idx - static_cast<size_t>(py) * static_cast<size_t>(pnx));
	const int x_start = d_patch_xy[2 * p + 0];
	const int y_start = d_patch_xy[2 * p + 1];
	d_dst[static_cast<size_t>(p) * n + idx] =
		d_src[static_cast<size_t>(y_start + py) * static_cast<size_t>(src_nx) + static_cast<size_t>(x_start + px)];
}

// Precompute B-factor weight matching stock motioncorr_runner.cpp:2335-2343
// Preserves exact stock quirk: nfx = pnx/2 + 1 in x denominator!
__global__ void k_makeAlignWeight(
	float * __restrict__ d_weight,
	int nfy,
	int nfx,
	int ccf_nfy,
	int ccf_nfx,
	double scaled_B)
{
	const size_t n = static_cast<size_t>(ccf_nfy) * static_cast<size_t>(ccf_nfx);
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	const int y = static_cast<int>(idx / static_cast<size_t>(ccf_nfx));
	const int x = static_cast<int>(idx - static_cast<size_t>(y) * static_cast<size_t>(ccf_nfx));
	const int ccf_half = ccf_nfy / 2;
	const int ly = (y > ccf_half) ? (y - ccf_nfy) : y;
	const double ly2 = static_cast<double>(ly) * static_cast<double>(ly) / (static_cast<double>(nfy) * static_cast<double>(nfy));
	const double dist2 = ly2 + static_cast<double>(x) * static_cast<double>(x) / (static_cast<double>(nfx) * static_cast<double>(nfx));
	d_weight[idx] = static_cast<float>(exp(-2.0 * dist2 * scaled_B));
}

// Sum d_Fccf[0..n_frames-1] into d_Fref in exact frame order 0..n_frames-1
__global__ void k_alignMakeRef(
	const cufftComplex * __restrict__ d_Fccf,
	cufftComplex * __restrict__ d_Fref,
	size_t ccf_plane,
	int n_frames)
{
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= ccf_plane) return;
	float rx = 0.0f, ry = 0.0f;
	for (int f = 0; f < n_frames; f++)
	{
		const cufftComplex v = d_Fccf[static_cast<size_t>(f) * ccf_plane + idx];
		rx += v.x;
		ry += v.y;
	}
	cufftComplex out;
	out.x = rx;
	out.y = ry;
	d_Fref[idx] = out;
}

__global__ void k_alignMakeCcfBatch(
	const cufftComplex * __restrict__ d_Fref,
	const cufftComplex * __restrict__ d_Fccf_start,
	const float * __restrict__ d_weight,
	cufftComplex * __restrict__ d_Fccs,
	size_t ccf_plane,
	int B_ccf)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= B_ccf) return;
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= ccf_plane) return;

	const cufftComplex r = d_Fref[idx];
	const cufftComplex f = d_Fccf_start[static_cast<size_t>(b) * ccf_plane + idx];
	const float w = d_weight[idx];
	const float dx = r.x - f.x;
	const float dy = r.y - f.y;
	// (r - f) * conj(f) * w = ((dx*f.x + dy*f.y) + i*(dy*f.x - dx*f.y)) * w
	cufftComplex out;
	out.x = (dx * f.x + dy * f.y) * w;
	out.y = (dy * f.x - dx * f.y) * w;
	d_Fccs[static_cast<size_t>(b) * ccf_plane + idx] = out;
}

// 1 block of 256 threads per frame in batch B_ccf.
// Preserves exact strict `val > maxval` row-major (y, x) tie-break and FP64 parabolic > 1e-15!
__global__ void k_alignFindPeakBatch(
	const float * __restrict__ d_Iccs,
	double * __restrict__ d_shifts_xy, // [B_ccf * 2]
	int ccf_nx,
	int ccf_ny,
	int search_range,
	double ccf_scale_x,
	double ccf_scale_y,
	int B_ccf)
{
	const int b = static_cast<int>(blockIdx.x);
	if (b >= B_ccf) return;

	__shared__ double s_val[256];
	__shared__ int s_idx[256];

	const int tid = static_cast<int>(threadIdx.x);
	const int win_w = 2 * search_range + 1;
	const int total = win_w * win_w;
	const float *icc = d_Iccs + static_cast<size_t>(b) * static_cast<size_t>(ccf_nx) * static_cast<size_t>(ccf_ny);

	double best_v = -1E30;
	int best_rm = total;

	for (int k = tid; k < total; k += 256)
	{
		const int ry = k / win_w;
		const int rx = k - ry * win_w;
		const int y = ry - search_range;
		const int x = rx - search_range;
		const int iy = (y < 0) ? (ccf_ny + y) : y;
		const int ix = (x < 0) ? (ccf_nx + x) : x;
		const double val = static_cast<double>(icc[static_cast<size_t>(iy) * static_cast<size_t>(ccf_nx) + static_cast<size_t>(ix)]);
		if (val > best_v || (val == best_v && k < best_rm))
		{
			best_v = val;
			best_rm = k;
		}
	}

	s_val[tid] = best_v;
	s_idx[tid] = best_rm;
	__syncthreads();

	for (int s = 128; s > 0; s >>= 1)
	{
		if (tid < s)
		{
			const double ov = s_val[tid + s];
			const int oi = s_idx[tid + s];
			if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid]))
			{
				s_val[tid] = ov;
				s_idx[tid] = oi;
			}
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		const double maxval = s_val[0];
		const int rm = s_idx[0];
		int posx = 0, posy = 0;
		if (rm < total)
		{
			const int ry = rm / win_w;
			const int rx = rm - ry * win_w;
			posy = ry - search_range;
			posx = rx - search_range;
		}

		int ipx_n = posx - 1, ipx = posx, ipx_p = posx + 1;
		int ipy_n = posy - 1, ipy = posy, ipy_p = posy + 1;
		if (ipx_n < 0) ipx_n += ccf_nx;
		if (ipx < 0)   ipx += ccf_nx;
		if (ipx_p < 0) ipx_p += ccf_nx;
		if (ipy_n < 0) ipy_n += ccf_ny;
		if (ipy < 0)   ipy += ccf_ny;
		if (ipy_p < 0) ipy_p += ccf_ny;

		const double EPS = 1e-15;
		double sx_out = static_cast<double>(posx);
		double sy_out = static_cast<double>(posy);

		const double vxp = static_cast<double>(icc[static_cast<size_t>(ipy) * static_cast<size_t>(ccf_nx) + static_cast<size_t>(ipx_p)]);
		const double vxn = static_cast<double>(icc[static_cast<size_t>(ipy) * static_cast<size_t>(ccf_nx) + static_cast<size_t>(ipx_n)]);
		if (fabs(vxp + vxn - 2.0 * maxval) > EPS)
			sx_out = static_cast<double>(posx) - 0.5 * (vxp - vxn) / (vxp + vxn - 2.0 * maxval);

		const double vyp = static_cast<double>(icc[static_cast<size_t>(ipy_p) * static_cast<size_t>(ccf_nx) + static_cast<size_t>(ipx)]);
		const double vyn = static_cast<double>(icc[static_cast<size_t>(ipy_n) * static_cast<size_t>(ccf_nx) + static_cast<size_t>(ipx)]);
		if (fabs(vyp + vyn - 2.0 * maxval) > EPS)
			sy_out = static_cast<double>(posy) - 0.5 * (vyp - vyn) / (vyp + vyn - 2.0 * maxval);

		d_shifts_xy[2 * b + 0] = sx_out * ccf_scale_x;
		d_shifts_xy[2 * b + 1] = sy_out * ccf_scale_y;
	}
}

// Precompute 1D FP64 (cosx, sinx) and (cosy, siny) tables for B frames (matches stock USE_TABLE bit-for-bit!)
__global__ void k_makeShiftTables1D(
	const double * __restrict__ d_shift_xy, // [B * 2]: (shiftx_rel, shifty_rel)
	double * __restrict__ d_cosx,           // [B * nfx]
	double * __restrict__ d_sinx,           // [B * nfx]
	double * __restrict__ d_cosy,           // [B * nfy]
	double * __restrict__ d_siny,           // [B * nfy]
	int nfx,
	int nfy,
	int B)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= B) return;
	const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int nfy_half = nfy / 2;

	if (i < nfx)
	{
		const double sx_rel = d_shift_xy[2 * b + 0];
		double s, c;
		sincos(kTwoPi * static_cast<double>(i) * sx_rel, &s, &c);
		d_sinx[static_cast<size_t>(b) * static_cast<size_t>(nfx) + static_cast<size_t>(i)] = s;
		d_cosx[static_cast<size_t>(b) * static_cast<size_t>(nfx) + static_cast<size_t>(i)] = c;
	}
	if (i < nfy)
	{
		const double sy_rel = d_shift_xy[2 * b + 1];
		const int ly = (i > nfy_half) ? (i - nfy) : i;
		double s, c;
		sincos(kTwoPi * static_cast<double>(ly) * sy_rel, &s, &c);
		d_siny[static_cast<size_t>(b) * static_cast<size_t>(nfy) + static_cast<size_t>(i)] = s;
		d_cosy[static_cast<size_t>(b) * static_cast<size_t>(nfy) + static_cast<size_t>(i)] = c;
	}
}

__global__ void k_applyFourierShiftBatch(
	cufftComplex * __restrict__ d_F,
	const double * __restrict__ d_cosx,
	const double * __restrict__ d_sinx,
	const double * __restrict__ d_cosy,
	const double * __restrict__ d_siny,
	int nfx,
	int nfy,
	int B)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= B) return;
	const size_t plane = static_cast<size_t>(nfx) * static_cast<size_t>(nfy);
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= plane) return;

	const int y = static_cast<int>(idx / static_cast<size_t>(nfx));
	const int x = static_cast<int>(idx - static_cast<size_t>(y) * static_cast<size_t>(nfx));

	const double cx = d_cosx[static_cast<size_t>(b) * static_cast<size_t>(nfx) + static_cast<size_t>(x)];
	const double sx = d_sinx[static_cast<size_t>(b) * static_cast<size_t>(nfx) + static_cast<size_t>(x)];
	const double cy = d_cosy[static_cast<size_t>(b) * static_cast<size_t>(nfy) + static_cast<size_t>(y)];
	const double sy = d_siny[static_cast<size_t>(b) * static_cast<size_t>(nfy) + static_cast<size_t>(y)];

	const double a = cx * cy - sx * sy;
	const double bv = sx * cy + cx * sy;

	cufftComplex v = d_F[static_cast<size_t>(b) * plane + idx];
	const double c = static_cast<double>(v.x);
	const double d = static_cast<double>(v.y);
	const double ac = a * c;
	const double bd = bv * d;
	const double ab_cd = (a + bv) * (c + d);

	cufftComplex out;
	out.x = static_cast<float>(ac - bd);
	out.y = static_cast<float>(ab_cd - ac - bd);
	d_F[static_cast<size_t>(b) * plane + idx] = out;
}

// In-place Tier 1 dose weighting over d_Fframes [n_frames * nfy * nfx].
// Exact Grant & Grigorieff (2015) with DC (0,0) NaN guard and 2-exp FP64 recurrence for uniform doses.
__global__ void k_doseWeightInPlace(
	cufftComplex * __restrict__ d_Fframes,
	const double * __restrict__ d_doses,
	int n_frames,
	int nfy,
	int nfx,
	double apix,
	int is_uniform,
	double dose0,
	double ddose)
{
	const size_t plane = static_cast<size_t>(nfy) * static_cast<size_t>(nfx);
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= plane) return;

	const int y = static_cast<int>(idx / static_cast<size_t>(nfx));
	const int x = static_cast<int>(idx - static_cast<size_t>(y) * static_cast<size_t>(nfx));
	const int nfy_half = nfy / 2;
	const int ly = (y > nfy_half) ? (y - nfy) : y;

	const double nfy2 = static_cast<double>(nfy) * static_cast<double>(nfy);
	const double nfx2 = static_cast<double>(nfx - 1) * static_cast<double>(nfx - 1) * 4.0;
	const double dinv2 = static_cast<double>(ly) * static_cast<double>(ly) / nfy2
	                   + static_cast<double>(x) * static_cast<double>(x) / nfx2;

	if (dinv2 == 0.0)
	{
		// DC (0,0): inv_Ne = 0.0 -> exp(-0.0) = 1.0 -> sum_weight_sq = sqrt(n_frames)
		const float sf = static_cast<float>(sqrt(static_cast<double>(n_frames)));
		for (int f = 0; f < n_frames; f++)
		{
			cufftComplex v = d_Fframes[static_cast<size_t>(f) * plane + idx];
			v.x /= sf;
			v.y /= sf;
			d_Fframes[static_cast<size_t>(f) * plane + idx] = v;
		}
		return;
	}

	const double A = 0.245, B = -1.665, C = 2.81;
	const double dinv = sqrt(dinv2) / apix;
	const double Ne = (A * pow(dinv, B) + C) * 2.0;

	double sum_w2 = 0.0;
	if (is_uniform)
	{
		const double w0 = exp(-dose0 / Ne);
		const double r  = exp(-ddose / Ne);
		double w = w0;
		for (int f = 0; f < n_frames; f++)
		{
			sum_w2 += w * w;
			w *= r;
		}
		const double inv_sf = (sum_w2 > 0.0) ? (1.0 / sqrt(sum_w2)) : 0.0;
		w = w0;
		for (int f = 0; f < n_frames; f++)
		{
			const float wf = static_cast<float>(w * inv_sf);
			cufftComplex v = d_Fframes[static_cast<size_t>(f) * plane + idx];
			v.x *= wf;
			v.y *= wf;
			d_Fframes[static_cast<size_t>(f) * plane + idx] = v;
			w *= r;
		}
	}
	else
	{
		for (int f = 0; f < n_frames; f++)
		{
			const double w = exp(-d_doses[f] / Ne);
			sum_w2 += w * w;
		}
		const double inv_sf = (sum_w2 > 0.0) ? (1.0 / sqrt(sum_w2)) : 0.0;
		for (int f = 0; f < n_frames; f++)
		{
			const float wf = static_cast<float>(exp(-d_doses[f] / Ne) * inv_sf);
			cufftComplex v = d_Fframes[static_cast<size_t>(f) * plane + idx];
			v.x *= wf;
			v.y *= wf;
			d_Fframes[static_cast<size_t>(f) * plane + idx] = v;
		}
	}
}

// Analytical Tier 2 dose weighting on a batch [f0..f0+B-1] inside d_Fbuf (zero d_Fframes needed!)
__global__ void k_doseWeightBatchAnalytical(
	cufftComplex * __restrict__ d_Fbuf,
	const double * __restrict__ d_doses,
	int f0,
	int B_cur,
	int n_frames,
	int nfy,
	int nfx,
	double apix,
	int is_uniform,
	double dose0,
	double ddose)
{
	const size_t plane = static_cast<size_t>(nfy) * static_cast<size_t>(nfx);
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= plane) return;

	const int y = static_cast<int>(idx / static_cast<size_t>(nfx));
	const int x = static_cast<int>(idx - static_cast<size_t>(y) * static_cast<size_t>(nfx));
	const int nfy_half = nfy / 2;
	const int ly = (y > nfy_half) ? (y - nfy) : y;

	const double nfy2 = static_cast<double>(nfy) * static_cast<double>(nfy);
	const double nfx2 = static_cast<double>(nfx - 1) * static_cast<double>(nfx - 1) * 4.0;
	const double dinv2 = static_cast<double>(ly) * static_cast<double>(ly) / nfy2
	                   + static_cast<double>(x) * static_cast<double>(x) / nfx2;

	if (dinv2 == 0.0)
	{
		const float sf = static_cast<float>(sqrt(static_cast<double>(n_frames)));
		for (int b = 0; b < B_cur; b++)
		{
			cufftComplex v = d_Fbuf[static_cast<size_t>(b) * plane + idx];
			v.x /= sf;
			v.y /= sf;
			d_Fbuf[static_cast<size_t>(b) * plane + idx] = v;
		}
		return;
	}

	const double A = 0.245, B = -1.665, C = 2.81;
	const double dinv = sqrt(dinv2) / apix;
	const double Ne = (A * pow(dinv, B) + C) * 2.0;

	double sum_w2 = 0.0;
	if (is_uniform)
	{
		const double w0 = exp(-dose0 / Ne);
		const double r  = exp(-ddose / Ne);
		double w = w0;
		for (int f = 0; f < n_frames; f++)
		{
			sum_w2 += w * w;
			w *= r;
		}
		const double inv_sf = (sum_w2 > 0.0) ? (1.0 / sqrt(sum_w2)) : 0.0;
		double wb = exp(-d_doses[f0] / Ne);
		for (int b = 0; b < B_cur; b++)
		{
			const float wf = static_cast<float>(wb * inv_sf);
			cufftComplex v = d_Fbuf[static_cast<size_t>(b) * plane + idx];
			v.x *= wf;
			v.y *= wf;
			d_Fbuf[static_cast<size_t>(b) * plane + idx] = v;
			wb *= r;
		}
	}
	else
	{
		for (int f = 0; f < n_frames; f++)
		{
			const double w = exp(-d_doses[f] / Ne);
			sum_w2 += w * w;
		}
		const double inv_sf = (sum_w2 > 0.0) ? (1.0 / sqrt(sum_w2)) : 0.0;
		for (int b = 0; b < B_cur; b++)
		{
			const float wf = static_cast<float>(exp(-d_doses[f0 + b] / Ne) * inv_sf);
			cufftComplex v = d_Fbuf[static_cast<size_t>(b) * plane + idx];
			v.x *= wf;
			v.y *= wf;
			d_Fbuf[static_cast<size_t>(b) * plane + idx] = v;
		}
	}
}

// Fused FP64-polynomial bilinear warp + accumulation directly into d_Iref (+ optional even/odd).
// Preserves exact float+float (is_noDW==1) vs double+double->float (is_noDW==0) accumulation!
__global__ void k_realSpaceInterpBatch(
	const float * __restrict__ d_Ibuf,
	float * __restrict__ d_Iref,
	float * __restrict__ d_Iref_even,
	float * __restrict__ d_Iref_odd,
	const PolyFrameCoeffs * __restrict__ d_poly, // NULL when no local model
	int f0,
	int B_cur,
	int nx,
	int ny,
	int is_noDW)
{
	const size_t npix = static_cast<size_t>(nx) * static_cast<size_t>(ny);
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= npix) return;

	const int iy = static_cast<int>(idx / static_cast<size_t>(nx));
	const int ix = static_cast<int>(idx - static_cast<size_t>(iy) * static_cast<size_t>(nx));

	float acc = d_Iref[idx];
	const bool do_eo = (d_Iref_even != NULL && d_Iref_odd != NULL);
	float acc_e = do_eo ? d_Iref_even[idx] : 0.0f;
	float acc_o = do_eo ? d_Iref_odd[idx] : 0.0f;

	if (d_poly == NULL)
	{
		for (int b = 0; b < B_cur; b++)
		{
			const float v = d_Ibuf[static_cast<size_t>(b) * npix + idx];
			acc += v;
			if (do_eo)
			{
				if (((f0 + b) & 1) == 0) acc_e += v;
				else acc_o += v;
			}
		}
		d_Iref[idx] = acc;
		if (do_eo)
		{
			d_Iref_even[idx] = acc_e;
			d_Iref_odd[idx] = acc_o;
		}
		return;
	}

	const double x = static_cast<double>(ix) / static_cast<double>(nx) - 0.5;
	const double y = static_cast<double>(iy) / static_cast<double>(ny) - 0.5;

	for (int b = 0; b < B_cur; b++)
	{
		const PolyFrameCoeffs c = d_poly[f0 + b];
		const double x_shift = c.xC0 + (c.xC1 + c.xC2 * x) * x + (c.xC3 + c.xC4 * y + c.xC5 * x) * y;
		const double y_shift = c.yC0 + (c.yC1 + c.yC2 * x) * x + (c.yC3 + c.yC4 * y + c.yC5 * x) * y;

		const double x_fitted = static_cast<double>(ix) - x_shift;
		const double y_fitted = static_cast<double>(iy) - y_shift;

		bool valid = true;
		int x0, y0;
		if (!(x_fitted >= 0.0))
		{
			x0 = 0;
			valid = false;
		}
		else if (x_fitted >= static_cast<double>(nx - 1))
		{
			x0 = nx - 1;
			valid = false;
		}
		else
		{
			x0 = static_cast<int>(floor(x_fitted));
		}

		if (!(y_fitted >= 0.0))
		{
			y0 = 0;
			valid = false;
		}
		else if (y_fitted >= static_cast<double>(ny - 1))
		{
			y0 = ny - 1;
			valid = false;
		}
		else
		{
			y0 = static_cast<int>(floor(y_fitted));
		}

		const float *frame = d_Ibuf + static_cast<size_t>(b) * npix;
		double val_d;
		if (!valid)
		{
			val_d = static_cast<double>(frame[static_cast<size_t>(y0) * static_cast<size_t>(nx) + static_cast<size_t>(x0)]);
		}
		else
		{
			const int x1 = x0 + 1;
			const int y1 = y0 + 1;
			const double fx = x_fitted - static_cast<double>(x0);
			const double fy = y_fitted - static_cast<double>(y0);
			const double d00 = static_cast<double>(frame[static_cast<size_t>(y0) * static_cast<size_t>(nx) + static_cast<size_t>(x0)]);
			const double d01 = static_cast<double>(frame[static_cast<size_t>(y0) * static_cast<size_t>(nx) + static_cast<size_t>(x1)]);
			const double d10 = static_cast<double>(frame[static_cast<size_t>(y1) * static_cast<size_t>(nx) + static_cast<size_t>(x0)]);
			const double d11 = static_cast<double>(frame[static_cast<size_t>(y1) * static_cast<size_t>(nx) + static_cast<size_t>(x1)]);
			const double dx0 = d00 + (d01 - d00) * fx;
			const double dx1 = d10 + (d11 - d10) * fx;
			val_d = dx0 + (dx1 - dx0) * fy;
		}

		if (is_noDW)
		{
			const float vf = static_cast<float>(val_d);
			acc += vf;
			if (do_eo)
			{
				if (((f0 + b) & 1) == 0) acc_e += vf;
				else acc_o += vf;
			}
		}
		else
		{
			acc = static_cast<float>(static_cast<double>(acc) + val_d);
		}
	}

	d_Iref[idx] = acc;
	if (do_eo)
	{
		d_Iref_even[idx] = acc_e;
		d_Iref_odd[idx] = acc_o;
	}
}

} // anonymous namespace

// ============================================================================
// Persistent Context Implementation
// ============================================================================

struct CudaMotionCorrEngine::Impl
{
	bool allocated = false;
	int dev_id = -1;
	int *shared_alloc_counter = NULL;
	bool registered_in_shared_counter = false;

	// Shape signature & high-water-mark capacities for reuse across variable-frame movies
	int nx_raw = 0, ny_raw = 0, n_frames = 0, cap_frames = 0;
	int nx = 0, ny = 0, out_nx = 0, out_ny = 0;
	bool early_binning = false, late_binning = false;
	bool do_local = false, skip_defect = false;
	bool do_dose_weighting = false, save_noDW = false, even_odd_split = false;
	int patch_x = 1, patch_y = 1, n_groups = 0, cap_groups = 0;
	int grouping_for_ps = -1, ps_size = 512;
	double bfactor = 150.0, ccf_downsample = 0.0, prescaling = 1.0;
	double ps_angpix_in = 1.0;

	// Chosen tier & batch size
	int tier = 0;       // 1 or 2
	int B = 1;          // full-frame batch size
	int B_ccf_g = 1;    // global align CCF batch size
	int B_ccf_p = 1;    // patch align CCF batch size
	int ps_sq = 0;
	int ps_nx_needed = 0;
	double ps_angpix_out = 1.0;
	CcfDims global_ccf;
	std::vector<PatchSpec> patches;
	struct PatchBatchGroup
	{
		int pny = 0, pnx = 0;
		int ccf_nx = 0, ccf_nfy = 0, ccf_nfx = 0;
		std::vector<int> patch_indices;
		size_t dev_offset = 0;
	};
	std::vector<PatchBatchGroup> patch_batch_groups;

	cudaStream_t compute_stream = NULL;
	cudaStream_t copy_stream = NULL;
	cudaEvent_t h2d_done[2] = {NULL, NULL};
	cudaEvent_t r2c_done[2] = {NULL, NULL};
	bool pipe_allocated = false;
	bool dual_ibuf = false;
	bool h2d_inflight[2] = {false, false};
	bool ibuf_inflight[2] = {false, false};

	// cuFFT plans (ALL with cufftSetAutoAllocation(plan, 0), sharing d_work!)
	cufftHandle plan_r2c_raw_B = 0;
	cufftHandle plan_r2c_raw_1 = 0;
	cufftHandle plan_c2r_work_B = 0;
	cufftHandle plan_c2r_work_1 = 0;
	cufftHandle plan_ccf_g_B = 0;
	cufftHandle plan_ccf_g_1 = 0;
	cufftHandle plan_ps_r2c_full = 0;
	cufftHandle plan_ps_c2r_sq = 0;
	cufftHandle plan_ps_r2c_crop = 0;
	cufftHandle plan_ps_c2r_out = 0;
	cufftHandle plan_bin_c2r = 0;

	struct PatchPlanSet
	{
		cufftHandle r2c_1 = 0;
		cufftHandle r2c_batch = 0;
		int r2c_B = 1;
		cufftHandle ccf_B = 0;
		cufftHandle ccf_1 = 0;
	};
	std::map<std::pair<int, int>, PatchPlanSet> patch_plans; // keyed by (pny, pnx)

	// Shared cuFFT work area
	void *d_work = NULL;
	size_t work_bytes = 0;

	// Persistent GPU buffers
	cufftComplex *d_Fframes = NULL;   // Tier 1 only: [n_frames * ny * nfx]
	float *d_Ibuf[2] = {NULL, NULL};  // [B * max(raw, work)] x (2 when dual_ibuf, else 1)
	cufftComplex *d_Fbuf = NULL;      // [B * max(raw_f, work_f)]
	cufftComplex *d_Fbuf2 = NULL;     // Tier 2: [max(B, 1) * ny * nfx] for noDW+DW / PS group
	float *d_aux_real = NULL;         // [max(raw, work)] shared by Isum / PS / Igroup / out_f16
	float *d_Iref = NULL;             // [max(work, out)]
	float *d_Iref_noDW = NULL;        // Tier 2 when do_dose_weighting && save_noDW
	float *d_Iref_even = NULL;        // when even_odd_split && (!do_DW || save_noDW)
	float *d_Iref_odd = NULL;         // when even_odd_split && (!do_DW || save_noDW)

	cufftComplex *d_Fccf_pool = NULL; // max(global_ccf, patches_ccf)
	cufftComplex *d_Fref = NULL;      // max single CCF plane
	cufftComplex *d_Fccs = NULL;      // max(B_ccf_g * global, B_ccf_p * patch)
	float *d_Iccs = NULL;             // max(B_ccf_g * global_r, B_ccf_p * patch_r)
	float *d_weight = NULL;           // max single CCF plane
	float *d_patch_real = NULL;       // max(r2c_B * pny * pnx)
	cufftComplex *d_patch_fft = NULL; // max(r2c_B * pny * (pnx/2+1))
	int *d_patch_xy = NULL;           // [2 * patches.size()]
	size_t *d_patch_ccf_off = NULL;   // [patches.size()]

	// Small helper buffers
	double *d_shifts_xy = NULL;       // [max(n_frames, n_groups) * 2]
	double *d_cosx = NULL, *d_sinx = NULL; // [max_B_shift * max_nfx]
	double *d_cosy = NULL, *d_siny = NULL; // [max_B_shift * max_nfy]
	int shift_table_B = 0;
	int shift_table_nfx = 0;
	int shift_table_nfy = 0;

	double *d_doses = NULL;           // [n_frames]
	PolyFrameCoeffs *d_poly = NULL;   // [n_frames]
	BlockStatsFP64 *d_block_stats = NULL; // [256]
	double *d_block_var = NULL;       // [256]
	unsigned char *d_bBad = NULL;     // [!skip_defect]: [ny_raw * nx_raw]
	uint32_t *d_bad_idx = NULL;       // hot/bad indices
	unsigned char *d_bad_tag = NULL;  // 1=static, 2=hot
	unsigned int *d_bad_count = NULL; // scalar counter
	int *d_bad_nok = NULL;
	uint8_t *d_pick = NULL;
	float *d_gaus = NULL;
	size_t bad_cap = 0;
	size_t repair_cap = 0;

	// Host staging (double-buffered pinned when pipelined; pageable fallback)
	float *h_stage[2] = {NULL, NULL};
	bool h_stage_pinned[2] = {false, false};
	size_t h_stage_elems = 0;

	// Saved Pass-1 RNG plan for RELION_MC_GPU_PIPE=2 self-check replay
	int saved_pass1_n_bad = 0;
	std::vector<uint8_t> saved_pass1_pick;
	std::vector<float> saved_pass1_gaus;

	void destroyPlans()
	{
		auto killPlan = [](cufftHandle &p) {
			if (p != 0) { cufftDestroy(p); p = 0; }
		};
		killPlan(plan_r2c_raw_B);
		killPlan(plan_r2c_raw_1);
		killPlan(plan_c2r_work_B);
		killPlan(plan_c2r_work_1);
		killPlan(plan_ccf_g_B);
		killPlan(plan_ccf_g_1);
		killPlan(plan_ps_r2c_full);
		killPlan(plan_ps_c2r_sq);
		killPlan(plan_ps_r2c_crop);
		killPlan(plan_ps_c2r_out);
		killPlan(plan_bin_c2r);
		for (auto &kv : patch_plans)
		{
			killPlan(kv.second.r2c_1);
			killPlan(kv.second.r2c_batch);
			killPlan(kv.second.ccf_B);
			killPlan(kv.second.ccf_1);
		}
		patch_plans.clear();
	}

	void freeDeviceBuffers()
	{
		auto dfree = [](auto *&p) {
			if (p != NULL) { cudaFree(p); p = NULL; }
		};
		dfree(d_work); work_bytes = 0;
		dfree(d_Fframes);
		dfree(d_Ibuf[0]);
		dfree(d_Ibuf[1]);
		dual_ibuf = false;
		dfree(d_Fbuf);
		dfree(d_Fbuf2);
		dfree(d_aux_real);
		dfree(d_Iref);
		dfree(d_Iref_noDW);
		dfree(d_Iref_even);
		dfree(d_Iref_odd);
		dfree(d_Fccf_pool);
		dfree(d_Fref);
		dfree(d_Fccs);
		dfree(d_Iccs);
		dfree(d_weight);
		dfree(d_patch_real);
		dfree(d_patch_fft);
		dfree(d_patch_xy);
		dfree(d_patch_ccf_off);
		dfree(d_shifts_xy);
		dfree(d_cosx); dfree(d_sinx);
		dfree(d_cosy); dfree(d_siny);
		shift_table_B = shift_table_nfx = shift_table_nfy = 0;
		dfree(d_doses);
		dfree(d_poly);
		dfree(d_block_stats);
		dfree(d_block_var);
		dfree(d_bBad);
		dfree(d_bad_idx);
		dfree(d_bad_tag);
		dfree(d_bad_count);
		dfree(d_bad_nok);
		dfree(d_pick);
		dfree(d_gaus);
		bad_cap = 0;
		repair_cap = 0;

		for (int s = 0; s < 2; s++)
		{
			if (h_stage[s] != NULL)
			{
				if (h_stage_pinned[s]) cudaFreeHost(h_stage[s]);
				else delete[] h_stage[s];
				h_stage[s] = NULL;
				h_stage_pinned[s] = false;
			}
		}
		h_stage_elems = 0;
		h2d_inflight[0] = h2d_inflight[1] = false;
		ibuf_inflight[0] = ibuf_inflight[1] = false;
	}

	void releaseAll()
	{
		if (dev_id >= 0)
		{
			ScopedCudaDeviceGuard dev_guard(true, dev_id);
			if (dev_guard.ok())
			{
				if (copy_stream != NULL)
					cudaStreamSynchronize(copy_stream);
				if (compute_stream != NULL)
					cudaStreamSynchronize(compute_stream);
				destroyPlans();
				freeDeviceBuffers();
				for (int s = 0; s < 2; s++)
				{
					if (h2d_done[s] != NULL) { cudaEventDestroy(h2d_done[s]); h2d_done[s] = NULL; }
					if (r2c_done[s] != NULL) { cudaEventDestroy(r2c_done[s]); r2c_done[s] = NULL; }
				}
				if (copy_stream != NULL)
				{
					cudaStreamDestroy(copy_stream);
					copy_stream = NULL;
				}
				if (compute_stream != NULL)
				{
					cudaStreamDestroy(compute_stream);
					compute_stream = NULL;
				}
			}
			if (registered_in_shared_counter && shared_alloc_counter != NULL)
			{
				CudaDeviceSemGuard sem;
				sem.lock(dev_id, kMotionCorrSemMagic);
				if (*shared_alloc_counter > 0)
					(*shared_alloc_counter)--;
				sem.unlock();
				registered_in_shared_counter = false;
			}
		}
		shared_alloc_counter = NULL;
		allocated = false;
		pipe_allocated = false;
		dual_ibuf = false;
		tier = 0;
		cap_frames = 0;
		cap_groups = 0;
		patch_batch_groups.clear();
	}

	bool matchesConfig(const CudaMotionCorrConfig &cfg) const
	{
		if (!allocated) return false;
		if (cfg.gpu_pipe_mode > 0 && !pipe_allocated) return false;
		return dev_id == cfg.gpu_dev_id &&
		       nx_raw == cfg.nx_raw && ny_raw == cfg.ny_raw &&
		       cfg.n_frames > 0 && cfg.n_frames <= cap_frames &&
		       nx == cfg.nx && ny == cfg.ny && out_nx == cfg.out_nx && out_ny == cfg.out_ny &&
		       early_binning == cfg.early_binning && late_binning == cfg.late_binning &&
		       do_local == cfg.do_local && skip_defect == cfg.skip_defect &&
		       do_dose_weighting == cfg.do_dose_weighting && save_noDW == cfg.save_noDW &&
		       even_odd_split == cfg.even_odd_split &&
		       patch_x == cfg.patch_x && patch_y == cfg.patch_y &&
		       cfg.n_groups >= 0 && cfg.n_groups <= cap_groups &&
		       grouping_for_ps == cfg.grouping_for_ps && ps_size == cfg.ps_size &&
		       bfactor == cfg.bfactor && ccf_downsample == cfg.ccf_downsample &&
		       prescaling == cfg.prescaling && ps_angpix_in == cfg.ps_angpix_in;
	}

	bool tryBuildVariant(
		const CudaMotionCorrConfig &cfg,
		int try_tier,
		int try_B,
		bool want_pipe,
		bool try_dual_ibuf,
		int try_patch_r2c_cap,
		size_t vram_budget,
		std::string &fail_reason)
	{
		destroyPlans();
		freeDeviceBuffers();

		const int nfx_raw = cfg.nx_raw / 2 + 1;
		const int nfx = cfg.nx / 2 + 1;
		const size_t raw_real_elems = static_cast<size_t>(cfg.nx_raw) * static_cast<size_t>(cfg.ny_raw);
		const size_t raw_comp_elems = static_cast<size_t>(nfx_raw) * static_cast<size_t>(cfg.ny_raw);
		const size_t work_real_elems = static_cast<size_t>(cfg.nx) * static_cast<size_t>(cfg.ny);
		const size_t work_comp_elems = static_cast<size_t>(nfx) * static_cast<size_t>(cfg.ny);
		const size_t out_real_elems = static_cast<size_t>(cfg.out_nx) * static_cast<size_t>(cfg.out_ny);
		const size_t max_real_elems = std::max(raw_real_elems, std::max(work_real_elems, out_real_elems));
		const size_t max_comp_elems = std::max(raw_comp_elems, work_comp_elems);

		// Build all cuFFT plans with cufftSetAutoAllocation(0) FIRST to obtain exact workSizes!
		size_t max_ws = 0, ws = 0;
		auto accPlan = [&](cufftHandle &p, int pny, int pnx, cufftType t, int batch) -> bool {
			if (!createPlan2DManyNoAlloc(p, pny, pnx, t, batch, ws))
				return false;
			if (ws > max_ws) max_ws = ws;
			return true;
		};

		if (!accPlan(plan_r2c_raw_B, cfg.ny_raw, cfg.nx_raw, CUFFT_R2C, try_B))
		{
			fail_reason = "cufftMakePlanMany(r2c_raw_B) failed";
			return false;
		}
		if (try_B > 1)
		{
			if (!accPlan(plan_r2c_raw_1, cfg.ny_raw, cfg.nx_raw, CUFFT_R2C, 1))
			{
				fail_reason = "cufftMakePlanMany(r2c_raw_1) failed";
				return false;
			}
		}
		else
		{
			plan_r2c_raw_1 = 0;
		}

		if (!accPlan(plan_c2r_work_B, cfg.ny, cfg.nx, CUFFT_C2R, try_B))
		{
			fail_reason = "cufftMakePlanMany(c2r_work_B) failed";
			return false;
		}
		if (try_B > 1)
		{
			if (!accPlan(plan_c2r_work_1, cfg.ny, cfg.nx, CUFFT_C2R, 1))
			{
				fail_reason = "cufftMakePlanMany(c2r_work_1) failed";
				return false;
			}
		}
		else
		{
			plan_c2r_work_1 = 0;
		}

		B_ccf_g = std::min(cfg.n_frames, (try_tier == 1) ? 8 : 4);
		if (B_ccf_g < 1) B_ccf_g = 1;
		if (!accPlan(plan_ccf_g_B, global_ccf.ccf_ny, global_ccf.ccf_nx, CUFFT_C2R, B_ccf_g))
		{
			fail_reason = "cufftMakePlanMany(ccf_g_B) failed";
			return false;
		}
		if (B_ccf_g > 1)
		{
			if (!accPlan(plan_ccf_g_1, global_ccf.ccf_ny, global_ccf.ccf_nx, CUFFT_C2R, 1))
			{
				fail_reason = "cufftMakePlanMany(ccf_g_1) failed";
				return false;
			}
		}
		else
		{
			plan_ccf_g_1 = 0;
		}

		// Power spectrum plans
		if (cfg.grouping_for_ps > 0)
		{
			if (cfg.nx != cfg.ny)
			{
				if (!accPlan(plan_ps_r2c_full, cfg.ny, cfg.nx, CUFFT_R2C, 1) ||
				    !accPlan(plan_ps_c2r_sq, ps_sq, ps_sq, CUFFT_C2R, 1))
				{
					fail_reason = "cufftMakePlanMany(ps_square) failed";
					return false;
				}
			}
			if (!accPlan(plan_ps_r2c_crop, ps_nx_needed, ps_nx_needed, CUFFT_R2C, 1) ||
			    !accPlan(plan_ps_c2r_out, cfg.ps_size, cfg.ps_size, CUFFT_C2R, 1))
			{
				fail_reason = "cufftMakePlanMany(ps_out) failed";
				return false;
			}
		}

		// Late binning plan (when !early_binning && bin_factor != 1)
		if (cfg.late_binning)
		{
			if (!accPlan(plan_bin_c2r, cfg.out_ny, cfg.out_nx, CUFFT_C2R, 1))
			{
				fail_reason = "cufftMakePlanMany(bin_c2r) failed";
				return false;
			}
		}

		// Patch plans (exact stock (pny, pnx) dimensions, ZERO padding; batched per identical (pny, pnx)!)
		size_t max_patch_real = 0;
		size_t max_patch_fft = 0;
		size_t max_patch_ccf_plane = 0;
		size_t max_patch_ccf_real = 0;
		size_t total_patches_ccf_elems = 0;
		B_ccf_p = std::min(cfg.n_groups, 8);
		if (B_ccf_p < 1) B_ccf_p = 1;

		if (cfg.do_local)
		{
			for (const auto &ps : patches)
			{
				const size_t pplane = static_cast<size_t>(ps.ccf_nfx) * static_cast<size_t>(ps.ccf_nfy);
				const size_t preal = static_cast<size_t>(ps.ccf_nx) * static_cast<size_t>(ps.ccf_ny);
				max_patch_ccf_plane = std::max(max_patch_ccf_plane, pplane);
				max_patch_ccf_real = std::max(max_patch_ccf_real, preal);
				total_patches_ccf_elems += static_cast<size_t>(cfg.n_groups) * pplane;
			}

			for (const auto &grp : patch_batch_groups)
			{
				const std::pair<int, int> key(grp.pny, grp.pnx);
				const int grp_n = static_cast<int>(grp.patch_indices.size());
				const int r2c_B = std::max(1, std::min(grp_n, try_patch_r2c_cap));
				max_patch_real = std::max(
					max_patch_real,
					static_cast<size_t>(r2c_B) * static_cast<size_t>(grp.pnx) * static_cast<size_t>(grp.pny));
				max_patch_fft = std::max(
					max_patch_fft,
					static_cast<size_t>(r2c_B) * static_cast<size_t>(grp.pnx / 2 + 1) * static_cast<size_t>(grp.pny));

				PatchPlanSet pset;
				pset.r2c_B = r2c_B;
				if (!accPlan(pset.r2c_1, grp.pny, grp.pnx, CUFFT_R2C, 1) ||
				    !accPlan(pset.ccf_B, grp.ccf_nfy, grp.ccf_nx, CUFFT_C2R, B_ccf_p))
				{
					fail_reason = "cufftMakePlanMany(patch) failed";
					return false;
				}
				if (r2c_B > 1)
				{
					if (!accPlan(pset.r2c_batch, grp.pny, grp.pnx, CUFFT_R2C, r2c_B))
					{
						fail_reason = "cufftMakePlanMany(patch_r2c_batch) failed";
						return false;
					}
				}
				if (B_ccf_p > 1)
				{
					if (!accPlan(pset.ccf_1, grp.ccf_nfy, grp.ccf_nx, CUFFT_C2R, 1))
					{
						fail_reason = "cufftMakePlanMany(patch_1) failed";
						return false;
					}
				}
				patch_plans[key] = pset;
			}
		}

		// Compute EXACT persistent device VRAM footprint!
		const size_t global_ccf_plane = static_cast<size_t>(global_ccf.ccf_nfx) * static_cast<size_t>(global_ccf.ccf_nfy);
		const size_t global_ccf_real = static_cast<size_t>(global_ccf.ccf_nx) * static_cast<size_t>(global_ccf.ccf_ny);
		const size_t global_ccf_elems = static_cast<size_t>(cfg.n_frames) * global_ccf_plane;

		const size_t pool_ccf_elems = std::max(global_ccf_elems, total_patches_ccf_elems);
		const size_t max_ccf_plane = std::max(global_ccf_plane, max_patch_ccf_plane);
		const size_t max_fccs_elems = std::max(
			static_cast<size_t>(B_ccf_g) * global_ccf_plane,
			static_cast<size_t>(B_ccf_p) * max_patch_ccf_plane);
		const size_t max_iccs_elems = std::max(
			static_cast<size_t>(B_ccf_g) * global_ccf_real,
			static_cast<size_t>(B_ccf_p) * max_patch_ccf_real);

		const bool need_Fbuf2 = (try_tier == 2) &&
			((cfg.do_dose_weighting && cfg.save_noDW) || (cfg.grouping_for_ps > 1));
		if (try_tier == 2 && cfg.early_binning)
		{
			const size_t need_b = static_cast<size_t>(try_B) * work_comp_elems * sizeof(cufftComplex);
			const size_t ibuf_b = static_cast<size_t>(try_B) * max_real_elems * sizeof(float);
			if (need_b > ibuf_b)
			{
				fail_reason = "Tier 2 early_binning requires bin_factor >= 1.05";
				destroyPlans();
				return false;
			}
		}
		if (cfg.late_binning)
		{
			const size_t out_comp_b = static_cast<size_t>(cfg.out_ny) * static_cast<size_t>(cfg.out_nx / 2 + 1) * sizeof(cufftComplex);
			const size_t ibuf_b = static_cast<size_t>(try_B) * max_real_elems * sizeof(float);
			if (out_comp_b > ibuf_b)
			{
				fail_reason = "Late binning output exceeds scratch buffer capacity";
				destroyPlans();
				return false;
			}
		}
		const bool need_Iref_noDW = (try_tier == 2) && (cfg.do_dose_weighting && cfg.save_noDW);
		const bool need_even_odd = cfg.even_odd_split && (!cfg.do_dose_weighting || cfg.save_noDW);

		const int st_B = std::max(try_B, std::max(cfg.n_frames, cfg.n_groups));
		const int st_nfx = std::max(nfx, global_ccf.ccf_nfx);
		const int st_nfy = std::max(cfg.ny, global_ccf.ccf_nfy);
		const int st_B_alloc = std::min(st_B, std::max(try_B, 16));

		const size_t ibuf_single_bytes = static_cast<size_t>(try_B) * max_real_elems * sizeof(float);
		const int n_ibuf = try_dual_ibuf ? 2 : 1;

		size_t total_bytes = 0;
		total_bytes += max_ws;
		if (try_tier == 1)
			total_bytes += static_cast<size_t>(cfg.n_frames) * work_comp_elems * sizeof(cufftComplex);
		total_bytes += static_cast<size_t>(n_ibuf) * ibuf_single_bytes;                   // d_Ibuf[0..n_ibuf-1]
		total_bytes += static_cast<size_t>(try_B) * max_comp_elems * sizeof(cufftComplex); // d_Fbuf
		if (need_Fbuf2)
			total_bytes += static_cast<size_t>(try_B) * work_comp_elems * sizeof(cufftComplex);
		total_bytes += max_real_elems * sizeof(float); // d_aux_real
		total_bytes += max_real_elems * sizeof(float); // d_Iref
		if (need_Iref_noDW)
			total_bytes += max_real_elems * sizeof(float);
		if (need_even_odd)
			total_bytes += 2ULL * max_real_elems * sizeof(float);
		total_bytes += pool_ccf_elems * sizeof(cufftComplex);
		total_bytes += max_ccf_plane * sizeof(cufftComplex); // d_Fref
		total_bytes += max_fccs_elems * sizeof(cufftComplex); // d_Fccs
		total_bytes += max_iccs_elems * sizeof(float); // d_Iccs
		total_bytes += max_ccf_plane * sizeof(float); // d_weight
		if (cfg.do_local)
		{
			total_bytes += max_patch_real * sizeof(float);
			total_bytes += max_patch_fft * sizeof(cufftComplex);
			total_bytes += patches.size() * (2ULL * sizeof(int) + sizeof(size_t));
		}
		total_bytes += static_cast<size_t>(st_B_alloc) * (static_cast<size_t>(st_nfx) + static_cast<size_t>(st_nfy)) * 2ULL * sizeof(double);
		if (!cfg.skip_defect)
			total_bytes += raw_real_elems * sizeof(unsigned char) + (4ULL << 20); // d_bBad + hot lists

		// Add 64 MiB + 3% overhead margin for CUDA driver allocations
		const size_t required_with_margin = total_bytes + (64ULL << 20) + (total_bytes / 32ULL);
		if (required_with_margin > vram_budget)
		{
			std::ostringstream oss;
			oss << "Tier " << try_tier << " (B=" << try_B << ") requires "
			    << (required_with_margin / (1024.0 * 1024.0 * 1024.0))
			    << " GiB > budget " << (vram_budget / (1024.0 * 1024.0 * 1024.0)) << " GiB";
			fail_reason = oss.str();
			destroyPlans();
			return false;
		}

		// Allocate 100% of persistent GPU buffers now
		auto dalloc = [&](auto *&ptr, size_t bytes) -> bool {
			if (bytes == 0) { ptr = NULL; return true; }
			cudaError_t err = cudaMalloc(&ptr, bytes);
			if (err != cudaSuccess)
			{
				cudaGetLastError();
				ptr = NULL;
				return false;
			}
			return true;
		};

		work_bytes = std::max<size_t>(max_ws, 256ULL);
		bool ok = true;
		ok = ok && dalloc(d_work, work_bytes);
		if (try_tier == 1)
			ok = ok && dalloc(d_Fframes, static_cast<size_t>(cfg.n_frames) * work_comp_elems * sizeof(cufftComplex));
		ok = ok && dalloc(d_Ibuf[0], ibuf_single_bytes);
		if (try_dual_ibuf)
			ok = ok && dalloc(d_Ibuf[1], ibuf_single_bytes);
		ok = ok && dalloc(d_Fbuf, static_cast<size_t>(try_B) * max_comp_elems * sizeof(cufftComplex));
		if (need_Fbuf2)
			ok = ok && dalloc(d_Fbuf2, static_cast<size_t>(try_B) * work_comp_elems * sizeof(cufftComplex));
		ok = ok && dalloc(d_aux_real, max_real_elems * sizeof(float));
		ok = ok && dalloc(d_Iref, max_real_elems * sizeof(float));
		if (need_Iref_noDW)
			ok = ok && dalloc(d_Iref_noDW, max_real_elems * sizeof(float));
		if (need_even_odd)
		{
			ok = ok && dalloc(d_Iref_even, max_real_elems * sizeof(float));
			ok = ok && dalloc(d_Iref_odd, max_real_elems * sizeof(float));
		}
		ok = ok && dalloc(d_Fccf_pool, pool_ccf_elems * sizeof(cufftComplex));
		ok = ok && dalloc(d_Fref, max_ccf_plane * sizeof(cufftComplex));
		ok = ok && dalloc(d_Fccs, max_fccs_elems * sizeof(cufftComplex));
		ok = ok && dalloc(d_Iccs, max_iccs_elems * sizeof(float));
		ok = ok && dalloc(d_weight, max_ccf_plane * sizeof(float));
		if (cfg.do_local)
		{
			ok = ok && dalloc(d_patch_real, max_patch_real * sizeof(float));
			ok = ok && dalloc(d_patch_fft, max_patch_fft * sizeof(cufftComplex));
			ok = ok && dalloc(d_patch_xy, patches.size() * 2ULL * sizeof(int));
			ok = ok && dalloc(d_patch_ccf_off, patches.size() * sizeof(size_t));
		}

		const size_t max_sh = static_cast<size_t>(std::max(std::max(cfg.n_frames, cfg.n_groups), std::max(st_B_alloc, 1)));
		ok = ok && dalloc(d_shifts_xy, max_sh * 2ULL * sizeof(double));
		shift_table_B = st_B_alloc;
		shift_table_nfx = st_nfx;
		shift_table_nfy = st_nfy;
		ok = ok && dalloc(d_cosx, static_cast<size_t>(shift_table_B) * static_cast<size_t>(shift_table_nfx) * sizeof(double));
		ok = ok && dalloc(d_sinx, static_cast<size_t>(shift_table_B) * static_cast<size_t>(shift_table_nfx) * sizeof(double));
		ok = ok && dalloc(d_cosy, static_cast<size_t>(shift_table_B) * static_cast<size_t>(shift_table_nfy) * sizeof(double));
		ok = ok && dalloc(d_siny, static_cast<size_t>(shift_table_B) * static_cast<size_t>(shift_table_nfy) * sizeof(double));
		ok = ok && dalloc(d_doses, static_cast<size_t>(cfg.n_frames) * sizeof(double));
		ok = ok && dalloc(d_poly, static_cast<size_t>(cfg.n_frames) * sizeof(PolyFrameCoeffs));
		ok = ok && dalloc(d_block_stats, 256ULL * sizeof(BlockStatsFP64));
		ok = ok && dalloc(d_block_var, 256ULL * sizeof(double));
		if (!cfg.skip_defect)
		{
			ok = ok && dalloc(d_bBad, raw_real_elems * sizeof(unsigned char));
			ok = ok && dalloc(d_bad_count, sizeof(unsigned int));
		}

		if (!ok)
		{
			fail_reason = "cudaMalloc failed during persistent GPU allocation";
			destroyPlans();
			freeDeviceBuffers();
			return false;
		}

		// Upload static patch geometry metadata once for batched patch R2C
		if (cfg.do_local && !patches.empty())
		{
			std::vector<int> h_xy;
			std::vector<size_t> h_off;
			h_xy.reserve(patches.size() * 2);
			h_off.reserve(patches.size());
			for (const auto &grp : patch_batch_groups)
			{
				for (int pidx : grp.patch_indices)
				{
					h_xy.push_back(patches[pidx].x_start);
					h_xy.push_back(patches[pidx].y_start);
					h_off.push_back(patches[pidx].ccf_offset_elems);
				}
			}
			if (cudaMemcpy(d_patch_xy, h_xy.data(), h_xy.size() * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
			    cudaMemcpy(d_patch_ccf_off, h_off.data(), h_off.size() * sizeof(size_t), cudaMemcpyHostToDevice) != cudaSuccess)
			{
				cudaGetLastError();
				fail_reason = "cudaMemcpy failed for patch metadata";
				destroyPlans();
				freeDeviceBuffers();
				return false;
			}
		}

		// Attach shared d_work and compute_stream to EVERY cuFFT plan
		auto bindPlan = [&](cufftHandle p) -> bool {
			if (p == 0) return true;
			if (cufftSetWorkArea(p, d_work) != CUFFT_SUCCESS) return false;
			if (cufftSetStream(p, compute_stream) != CUFFT_SUCCESS) return false;
			return true;
		};
		ok = ok && bindPlan(plan_r2c_raw_B);
		ok = ok && bindPlan(plan_r2c_raw_1);
		ok = ok && bindPlan(plan_c2r_work_B);
		ok = ok && bindPlan(plan_c2r_work_1);
		ok = ok && bindPlan(plan_ccf_g_B);
		ok = ok && bindPlan(plan_ccf_g_1);
		ok = ok && bindPlan(plan_ps_r2c_full);
		ok = ok && bindPlan(plan_ps_c2r_sq);
		ok = ok && bindPlan(plan_ps_r2c_crop);
		ok = ok && bindPlan(plan_ps_c2r_out);
		ok = ok && bindPlan(plan_bin_c2r);
		for (auto &kv : patch_plans)
		{
			ok = ok && bindPlan(kv.second.r2c_1);
			ok = ok && bindPlan(kv.second.r2c_batch);
			ok = ok && bindPlan(kv.second.ccf_B);
			ok = ok && bindPlan(kv.second.ccf_1);
		}
		if (!ok)
		{
			fail_reason = "cufftSetWorkArea / cufftSetStream failed";
			destroyPlans();
			freeDeviceBuffers();
			return false;
		}

		// Allocate pinned host staging buffer(s) [try_B * raw_real_elems] (2 slots when pipelined)
		h_stage_elems = static_cast<size_t>(try_B) * raw_real_elems;
		const int n_stage = want_pipe ? 2 : 1;
		for (int s = 0; s < n_stage; s++)
		{
			if (cudaHostAlloc(&h_stage[s], h_stage_elems * sizeof(float), cudaHostAllocDefault) == cudaSuccess)
			{
				h_stage_pinned[s] = true;
			}
			else
			{
				cudaGetLastError();
				h_stage[s] = new float[h_stage_elems];
				h_stage_pinned[s] = false;
			}
		}

		tier = try_tier;
		B = try_B;
		dual_ibuf = try_dual_ibuf;
		return true;
	}

	bool tryBuildForTierAndBatch(
		const CudaMotionCorrConfig &cfg,
		int try_tier,
		int try_B,
		bool want_pipe,
		size_t vram_budget,
		std::string &fail_reason)
	{
		if (!want_pipe)
		{
			return tryBuildVariant(cfg, try_tier, try_B, false, false, 1, vram_budget, fail_reason);
		}

		const size_t raw_pix = static_cast<size_t>(cfg.nx_raw) * static_cast<size_t>(cfg.ny_raw);
		const int full_patch_cap = cfg.do_local ? ((raw_pix > 30000000ULL) ? 8 : 64) : 1;

		// Prefer dual d_Ibuf[2] + full batched patch R2C; gracefully step down under tight VRAM
		// without downgrading Tier or full-frame batch B!
		if (tryBuildVariant(cfg, try_tier, try_B, true, true, full_patch_cap, vram_budget, fail_reason))
			return true;
		if (tryBuildVariant(cfg, try_tier, try_B, true, false, full_patch_cap, vram_budget, fail_reason))
			return true;
		if (full_patch_cap > 1 &&
		    tryBuildVariant(cfg, try_tier, try_B, true, false, 1, vram_budget, fail_reason))
			return true;
		return false;
	}

	bool ensureContext(const CudaMotionCorrConfig &cfg, std::string &fail_reason)
	{
		if (matchesConfig(cfg))
		{
			// Reuse high-water-mark device buffers and cuFFT plans with updated live counts
			n_frames = cfg.n_frames;
			n_groups = cfg.n_groups;
			return true;
		}

		// Release any previous context before acquiring semaphore and re-allocating
		releaseAll();

		dev_id = cfg.gpu_dev_id;
		shared_alloc_counter = cfg.shared_gpu_alloc_counter;
		const bool want_pipe = (cfg.gpu_pipe_mode > 0);

		ScopedCudaDeviceGuard dev_guard(true, dev_id);
		if (!dev_guard.ok())
		{
			fail_reason = "cudaSetDevice failed";
			return false;
		}

		// Precompute static alignment/patch/PS geometry
		const double scaled_B = cfg.bfactor / (cfg.prescaling * cfg.prescaling);
		global_ccf = computeCcfDims(cfg.nx, cfg.ny, scaled_B, cfg.ccf_downsample);

		ps_sq = std::min(cfg.nx, cfg.ny);
		ps_angpix_out = cfg.ps_angpix_in;
		ps_nx_needed = ps_sq;
		if (cfg.grouping_for_ps > 0)
		{
			const double target_pixel_size = 1.4;
			if (ps_angpix_out < target_pixel_size)
			{
				ps_nx_needed = static_cast<int>(std::ceil(ps_sq * ps_angpix_out / target_pixel_size));
				ps_nx_needed += ps_nx_needed % 2;
				ps_angpix_out = ps_sq * ps_angpix_out / ps_nx_needed;
			}
			if (cfg.ps_size > ps_nx_needed)
			{
				fail_reason = "ps_size exceeds cropped PS dimension";
				return false;
			}
		}

		patches.clear();
		patch_batch_groups.clear();
		if (cfg.do_local)
		{
			const int patch_nx = cfg.nx / cfg.patch_x;
			const int patch_ny = cfg.ny / cfg.patch_y;
			size_t cur_off = 0;
			std::map<std::pair<int, int>, size_t> grp_map;
			for (int iy = 0; iy < cfg.patch_y; iy++)
			{
				for (int ix = 0; ix < cfg.patch_x; ix++)
				{
					int x_start = ix * patch_nx, y_start = iy * patch_ny;
					int x_end = std::min(x_start + patch_nx, cfg.nx);
					int y_end = std::min(y_start + patch_ny, cfg.ny);
					if ((x_end - x_start) % 2 == 1)
					{
						if (x_end == cfg.nx) x_start++;
						else x_end--;
					}
					if ((y_end - y_start) % 2 == 1)
					{
						if (y_end == cfg.ny) y_start++;
						else y_end--;
					}
					PatchSpec ps;
					ps.iy = iy; ps.ix = ix;
					ps.x_start = x_start; ps.x_end = x_end;
					ps.y_start = y_start; ps.y_end = y_end;
					ps.pnx = x_end - x_start;
					ps.pny = y_end - y_start;
					ps.x_center = (x_start + x_end - 1) / 2;
					ps.y_center = (y_start + y_end - 1) / 2;
					CcfDims pc = computeCcfDims(ps.pnx, ps.pny, scaled_B, cfg.ccf_downsample);
					ps.ccf_nx = pc.ccf_nx; ps.ccf_ny = pc.ccf_ny;
					ps.ccf_nfx = pc.ccf_nfx; ps.ccf_nfy = pc.ccf_nfy;
					ps.ccf_nfy_half = pc.ccf_nfy_half;
					ps.ccf_scale_x = pc.ccf_scale_x; ps.ccf_scale_y = pc.ccf_scale_y;
					ps.search_range = pc.search_range;
					ps.ccf_offset_elems = cur_off;
					cur_off += static_cast<size_t>(cfg.n_groups) * static_cast<size_t>(ps.ccf_nfx) * static_cast<size_t>(ps.ccf_nfy);
					const int pidx = static_cast<int>(patches.size());
					patches.push_back(ps);

					const std::pair<int, int> key(ps.pny, ps.pnx);
					auto it = grp_map.find(key);
					if (it == grp_map.end())
					{
						PatchBatchGroup g;
						g.pny = ps.pny;
						g.pnx = ps.pnx;
						g.ccf_nx = ps.ccf_nx;
						g.ccf_nfy = ps.ccf_nfy;
						g.ccf_nfx = ps.ccf_nfx;
						g.patch_indices.push_back(pidx);
						grp_map[key] = patch_batch_groups.size();
						patch_batch_groups.push_back(std::move(g));
					}
					else
					{
						patch_batch_groups[it->second].patch_indices.push_back(pidx);
					}
				}
			}
			size_t doff = 0;
			for (auto &grp : patch_batch_groups)
			{
				grp.dev_offset = doff;
				doff += grp.patch_indices.size();
			}
		}

		if (cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking) != cudaSuccess)
		{
			cudaGetLastError();
			fail_reason = "cudaStreamCreateWithFlags(compute) failed";
			return false;
		}
		if (want_pipe)
		{
			if (cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) != cudaSuccess)
			{
				cudaGetLastError();
				fail_reason = "cudaStreamCreateWithFlags(copy) failed";
				releaseAll();
				return false;
			}
			for (int s = 0; s < 2; s++)
			{
				if (cudaEventCreateWithFlags(&h2d_done[s], cudaEventDisableTiming) != cudaSuccess ||
				    cudaEventCreateWithFlags(&r2c_done[s], cudaEventDisableTiming) != cudaSuccess)
				{
					cudaGetLastError();
					fail_reason = "cudaEventCreateWithFlags failed";
					releaseAll();
					return false;
				}
			}
		}

		// Acquire per-physical-GPU semaphore ONLY around VRAM budgeting & persistent allocation
		CudaDeviceSemGuard sem;
		sem.lock(dev_id, kMotionCorrSemMagic);

		size_t free_bytes = 0, total_bytes = 0;
		if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess)
		{
			cudaGetLastError();
			sem.unlock();
			fail_reason = "cudaMemGetInfo failed";
			releaseAll();
			return false;
		}

		const int alloc_done = (shared_alloc_counter != NULL) ? std::max(0, *shared_alloc_counter) : 0;
		const int remaining_ranks = std::max(1, cfg.ranks_on_this_gpu - alloc_done);
		const size_t headroom = cfg.min_free_gpu_bytes + kMinHeadroomBytes;
		const size_t my_vram_budget = (free_bytes > headroom)
			? ((free_bytes - headroom) / static_cast<size_t>(remaining_ranks))
			: 0ULL;

		// Build ordered candidate list (tier, B):
		// Super-res (> 30M pixels, e.g. 11520x8184) strictly B = 1!
		const size_t raw_pix = static_cast<size_t>(cfg.nx_raw) * static_cast<size_t>(cfg.ny_raw);
		std::vector<std::pair<int, int>> candidates;
		if (raw_pix > 30000000ULL)
		{
			candidates.push_back({1, 1});
			candidates.push_back({2, 1});
		}
		else
		{
			const int b4 = std::min(4, cfg.n_frames);
			const int b2 = std::min(2, cfg.n_frames);
			if (b4 > 2) candidates.push_back({1, b4});
			if (b2 > 1) candidates.push_back({1, b2});
			candidates.push_back({1, 1});
			if (b2 > 1) candidates.push_back({2, b2});
			candidates.push_back({2, 1});
		}

		bool built = false;
		std::string last_err;
		for (const auto &cand : candidates)
		{
			if (tryBuildForTierAndBatch(cfg, cand.first, cand.second, want_pipe, my_vram_budget, last_err))
			{
				built = true;
				break;
			}
		}

		if (!built)
		{
			sem.unlock();
			fail_reason = last_err.empty() ? "Insufficient GPU VRAM for Tier 2" : last_err;
			releaseAll();
			return false;
		}

		if (shared_alloc_counter != NULL)
		{
			(*shared_alloc_counter)++;
			registered_in_shared_counter = true;
		}
		sem.unlock();

		// Record config signature & high-water-mark capacities
		nx_raw = cfg.nx_raw; ny_raw = cfg.ny_raw;
		n_frames = cfg.n_frames; cap_frames = cfg.n_frames;
		nx = cfg.nx; ny = cfg.ny; out_nx = cfg.out_nx; out_ny = cfg.out_ny;
		early_binning = cfg.early_binning; late_binning = cfg.late_binning;
		do_local = cfg.do_local; skip_defect = cfg.skip_defect;
		do_dose_weighting = cfg.do_dose_weighting; save_noDW = cfg.save_noDW;
		even_odd_split = cfg.even_odd_split;
		patch_x = cfg.patch_x; patch_y = cfg.patch_y;
		n_groups = cfg.n_groups; cap_groups = cfg.n_groups;
		grouping_for_ps = cfg.grouping_for_ps; ps_size = cfg.ps_size;
		bfactor = cfg.bfactor; ccf_downsample = cfg.ccf_downsample;
		prescaling = cfg.prescaling; ps_angpix_in = cfg.ps_angpix_in;
		pipe_allocated = want_pipe;
		allocated = true;
		return true;
	}

	int ibufIdxFor(int batch_idx, bool use_pipe) const
	{
		return (use_pipe && dual_ibuf) ? (batch_idx & 1) : 0;
	}

	bool markIbufComputeDone(int ibuf_idx, bool use_pipe)
	{
		if (!use_pipe) return true;
		if (cudaEventRecord(r2c_done[ibuf_idx], compute_stream) != cudaSuccess)
			return false;
		ibuf_inflight[ibuf_idx] = true;
		return true;
	}

	bool syncPipeHostAndDevice(bool use_pipe)
	{
		if (use_pipe)
		{
			for (int s = 0; s < 2; s++)
			{
				if (h2d_inflight[s])
				{
					if (cudaEventSynchronize(h2d_done[s]) != cudaSuccess)
						return false;
					h2d_inflight[s] = false;
				}
			}
		}
		if (cudaStreamSynchronize(compute_stream) != cudaSuccess)
			return false;
		ibuf_inflight[0] = false;
		ibuf_inflight[1] = false;
		return true;
	}

	static void copyHostFramesToStage(
		const float * const *host_repaired_frames,
		int f0,
		int cnt,
		size_t raw_elems,
		float *dst_stage,
		int n_host_threads,
		bool use_pipe)
	{
		const size_t frame_bytes = raw_elems * sizeof(float);
#ifdef _OPENMP
		const int copy_thr = use_pipe ? std::min(4, std::max(1, n_host_threads)) : 1;
		if (copy_thr > 1 && static_cast<size_t>(cnt) * frame_bytes >= (4ULL << 20))
		{
			const int stripes = (cnt >= copy_thr) ? 1 : copy_thr;
			const int total_tasks = cnt * stripes;
			#pragma omp parallel for schedule(static) num_threads(copy_thr)
			for (int t = 0; t < total_tasks; t++)
			{
				const int b = t / stripes;
				const int s = t % stripes;
				const size_t b0 = (frame_bytes * static_cast<size_t>(s)) / static_cast<size_t>(stripes);
				const size_t b1 = (frame_bytes * static_cast<size_t>(s + 1)) / static_cast<size_t>(stripes);
				std::memcpy(
					reinterpret_cast<char*>(dst_stage + static_cast<size_t>(b) * raw_elems) + b0,
					reinterpret_cast<const char*>(host_repaired_frames[f0 + b]) + b0,
					b1 - b0);
			}
			return;
		}
#endif
		(void)n_host_threads;
		(void)use_pipe;
		for (int b = 0; b < cnt; b++)
			std::memcpy(dst_stage + static_cast<size_t>(b) * raw_elems,
			            host_repaired_frames[f0 + b], frame_bytes);
	}

	// Execute R2C on cnt frames in d_Isrc -> d_Fdst (size cnt * ny_raw * nfx_raw)
	bool execRawR2C(int cnt, float *d_Isrc, cufftComplex *d_Fdst)
	{
		if (cnt == B)
		{
			return cufftExecR2C(plan_r2c_raw_B, d_Isrc, d_Fdst) == CUFFT_SUCCESS;
		}
		const size_t r_stride = static_cast<size_t>(nx_raw) * static_cast<size_t>(ny_raw);
		const size_t c_stride = static_cast<size_t>(nx_raw / 2 + 1) * static_cast<size_t>(ny_raw);
		for (int b = 0; b < cnt; b++)
		{
			if (cufftExecR2C(plan_r2c_raw_1, d_Isrc + static_cast<size_t>(b) * r_stride,
			                 d_Fdst + static_cast<size_t>(b) * c_stride) != CUFFT_SUCCESS)
				return false;
		}
		return true;
	}

	// Execute C2R on cnt frames in d_Fsrc (clobbered!) -> d_Idst
	bool execWorkC2R(int cnt, cufftComplex *d_Fsrc, float *d_Idst = NULL)
	{
		if (d_Idst == NULL) d_Idst = d_Ibuf[0];
		if (cnt == B)
		{
			return cufftExecC2R(plan_c2r_work_B, d_Fsrc, d_Idst) == CUFFT_SUCCESS;
		}
		const size_t c_stride = static_cast<size_t>(nx / 2 + 1) * static_cast<size_t>(ny);
		const size_t r_stride = static_cast<size_t>(nx) * static_cast<size_t>(ny);
		for (int b = 0; b < cnt; b++)
		{
			if (cufftExecC2R(plan_c2r_work_1, d_Fsrc + static_cast<size_t>(b) * c_stride,
			                 d_Idst + static_cast<size_t>(b) * r_stride) != CUFFT_SUCCESS)
				return false;
		}
		return true;
	}

	// Apply Fourier shifts to cnt frames starting at d_Fstart (each nfy * nfx)
	bool applyFourierShiftRange(
		cufftComplex *d_Fstart,
		int nfy_cur,
		int nfx_cur,
		const double *h_shift_xy_rel, // [cnt * 2]
		int cnt)
	{
		const size_t plane = static_cast<size_t>(nfy_cur) * static_cast<size_t>(nfx_cur);
		for (int s0 = 0; s0 < cnt; s0 += shift_table_B)
		{
			const int cur = std::min(shift_table_B, cnt - s0);
			if (cudaMemcpyAsync(d_shifts_xy, h_shift_xy_rel + static_cast<size_t>(s0) * 2,
			                    static_cast<size_t>(cur) * 2 * sizeof(double),
			                    cudaMemcpyHostToDevice, compute_stream) != cudaSuccess)
				return false;

			const int max_dim = std::max(nfx_cur, nfy_cur);
			dim3 g1((max_dim + 255) / 256, cur);
			k_makeShiftTables1D<<<g1, 256, 0, compute_stream>>>(
				d_shifts_xy, d_cosx, d_sinx, d_cosy, d_siny, nfx_cur, nfy_cur, cur);

			dim3 g2(static_cast<unsigned int>((plane + 255) / 256), cur);
			k_applyFourierShiftBatch<<<g2, 256, 0, compute_stream>>>(
				d_Fstart + static_cast<size_t>(s0) * plane,
				d_cosx, d_sinx, d_cosy, d_siny, nfx_cur, nfy_cur, cur);
		}
		return cudaGetLastError() == cudaSuccess;
	}

	// Run full iterative alignPatch on a resident CCF sub-cube d_Fccf [nf * ccf_nfy * ccf_nfx]
	bool runAlignPatchGpu(
		cufftComplex *d_Fccf,
		int nf,
		int pnx,
		int pny,
		const CcfDims &cd,
		cufftHandle ccf_plan_B,
		cufftHandle ccf_plan_1,
		int B_ccf,
		double scaled_B,
		int max_iter,
		std::vector<double> &xshifts,
		std::vector<double> &yshifts,
		std::vector<double> &iter_rmsds,
		bool &converged)
	{
		converged = false;
		xshifts.assign(nf, 0.0);
		yshifts.assign(nf, 0.0);
		iter_rmsds.clear();

		const int nfx_orig = pnx / 2 + 1;
		const int nfy_orig = pny;
		const size_t ccf_plane = static_cast<size_t>(cd.ccf_nfx) * static_cast<size_t>(cd.ccf_nfy);

		k_makeAlignWeight<<<static_cast<unsigned int>((ccf_plane + 255) / 256), 256, 0, compute_stream>>>(
			d_weight, nfy_orig, nfx_orig, cd.ccf_nfy, cd.ccf_nfx, scaled_B);

		std::vector<double> h_cur_xy(static_cast<size_t>(nf) * 2, 0.0);
		std::vector<double> cur_x(nf, 0.0), cur_y(nf, 0.0);
		std::vector<double> rel_xy(static_cast<size_t>(std::max(1, nf - 1)) * 2, 0.0);
		const double tolerance = 0.5;

		for (int iter = 1; iter <= max_iter; iter++)
		{
			k_alignMakeRef<<<static_cast<unsigned int>((ccf_plane + 255) / 256), 256, 0, compute_stream>>>(
				d_Fccf, d_Fref, ccf_plane, nf);

			for (int f0 = 0; f0 < nf; f0 += B_ccf)
			{
				const int cur = std::min(B_ccf, nf - f0);
				dim3 gc(static_cast<unsigned int>((ccf_plane + 255) / 256), cur);
				k_alignMakeCcfBatch<<<gc, 256, 0, compute_stream>>>(
					d_Fref, d_Fccf + static_cast<size_t>(f0) * ccf_plane,
					d_weight, d_Fccs, ccf_plane, cur);

				if (cur == B_ccf)
				{
					if (cufftExecC2R(ccf_plan_B, d_Fccs, d_Iccs) != CUFFT_SUCCESS)
						return false;
				}
				else
				{
					const size_t r_stride = static_cast<size_t>(cd.ccf_nx) * static_cast<size_t>(cd.ccf_ny);
					for (int b = 0; b < cur; b++)
					{
						if (cufftExecC2R(ccf_plan_1, d_Fccs + static_cast<size_t>(b) * ccf_plane,
						                 d_Iccs + static_cast<size_t>(b) * r_stride) != CUFFT_SUCCESS)
							return false;
					}
				}

				k_alignFindPeakBatch<<<cur, 256, 0, compute_stream>>>(
					d_Iccs, d_shifts_xy + static_cast<size_t>(f0) * 2,
					cd.ccf_nx, cd.ccf_ny, cd.search_range,
					cd.ccf_scale_x, cd.ccf_scale_y, cur);
			}

			if (cudaMemcpyAsync(h_cur_xy.data(), d_shifts_xy,
			                    static_cast<size_t>(nf) * 2 * sizeof(double),
			                    cudaMemcpyDeviceToHost, compute_stream) != cudaSuccess)
				return false;
			if (cudaStreamSynchronize(compute_stream) != cudaSuccess)
				return false;

			for (int f = 0; f < nf; f++)
			{
				cur_x[f] = h_cur_xy[2 * f + 0];
				cur_y[f] = h_cur_xy[2 * f + 1];
			}

			double x_sumsq = 0.0, y_sumsq = 0.0;
			for (int f = nf - 1; f >= 0; f--)
			{
				cur_x[f] -= cur_x[0];
				cur_y[f] -= cur_y[0];
				x_sumsq += cur_x[f] * cur_x[f];
				y_sumsq += cur_y[f] * cur_y[f];
			}
			cur_x[0] = 0.0;
			cur_y[0] = 0.0;

			for (int f = 0; f < nf; f++)
			{
				xshifts[f] += cur_x[f];
				yshifts[f] += cur_y[f];
			}

			// Exact shift-before-break semantics
			if (nf > 1)
			{
				for (int f = 1; f < nf; f++)
				{
					rel_xy[2 * (f - 1) + 0] = -cur_x[f] / static_cast<double>(pnx);
					rel_xy[2 * (f - 1) + 1] = -cur_y[f] / static_cast<double>(pny);
				}
				if (!applyFourierShiftRange(d_Fccf + ccf_plane, cd.ccf_nfy, cd.ccf_nfx, rel_xy.data(), nf - 1))
					return false;
			}

			const double rmsd = std::sqrt((x_sumsq + y_sumsq) / static_cast<double>(nf));
			iter_rmsds.push_back(rmsd);
			if (rmsd < tolerance)
			{
				converged = true;
				break;
			}
		}

		return cudaGetLastError() == cudaSuccess;
	}

	// Clean, race-free PS finalizer using the proven d_Iref bound when nx != ny
	bool finalizePowerSpectrumClean(CudaMotionCorrResult &out)
	{
		const int nfx = nx / 2 + 1;
		float *d_ps_sq = d_aux_real;

		if (nx != ny)
		{
			if (cufftExecR2C(plan_ps_r2c_full, d_aux_real, d_Fbuf) != CUFFT_SUCCESS)
				return false;
			const int sq_nfx = ps_sq / 2 + 1;
			cufftComplex *d_Fsq = reinterpret_cast<cufftComplex*>(d_Iref);
			const float scale = static_cast<float>(static_cast<size_t>(nx) * static_cast<size_t>(ny));
			const size_t n_sq_comp = static_cast<size_t>(ps_sq) * static_cast<size_t>(sq_nfx);
			dim3 g(static_cast<unsigned int>((n_sq_comp + 255) / 256), 1);
			k_scaleAndCropR2C<<<g, 256, 0, compute_stream>>>(
				d_Fbuf, d_Fsq, ny, nfx, ps_sq, sq_nfx, scale, 1);
			if (cufftExecC2R(plan_ps_c2r_sq, d_Fsq, d_aux_real) != CUFFT_SUCCESS)
				return false;
			d_ps_sq = d_aux_real;
		}

		// Step 2: Crop center (ps_nx_needed x ps_nx_needed) into d_Ibuf[0]
		const size_t crop_elems = static_cast<size_t>(ps_nx_needed) * static_cast<size_t>(ps_nx_needed);
		k_cropCenter2D<<<static_cast<unsigned int>((crop_elems + 255) / 256), 256, 0, compute_stream>>>(
			d_ps_sq, d_Ibuf[0], ps_sq, ps_sq, ps_nx_needed, ps_nx_needed);

		// Step 3: R2C(ps_nx_needed) -> crop to (ps_size, ps_size/2+1) -> C2R(ps_size)
		if (cufftExecR2C(plan_ps_r2c_crop, d_Ibuf[0], d_Fbuf) != CUFFT_SUCCESS)
			return false;
		const int crop_nfx = ps_nx_needed / 2 + 1;
		const int out_nfx = ps_size / 2 + 1;
		const float scale2 = static_cast<float>(crop_elems);
		const size_t out_comp = static_cast<size_t>(ps_size) * static_cast<size_t>(out_nfx);
		cufftComplex *d_Fout = NULL;
		if (ps_size == ps_nx_needed)
		{
			k_scaleR2CInPlace<<<static_cast<unsigned int>((out_comp + 255) / 256), 256, 0, compute_stream>>>(
				d_Fbuf, out_comp, scale2);
			d_Fout = d_Fbuf;
		}
		else
		{
			d_Fout = reinterpret_cast<cufftComplex*>(d_Iref);
			dim3 g2(static_cast<unsigned int>((out_comp + 255) / 256), 1);
			k_scaleAndCropR2C<<<g2, 256, 0, compute_stream>>>(
				d_Fbuf, d_Fout, ps_nx_needed, crop_nfx, ps_size, out_nfx, scale2, 1);
		}
		if (cufftExecC2R(plan_ps_c2r_out, d_Fout, d_aux_real) != CUFFT_SUCCESS)
			return false;

		const size_t ps_out_elems = static_cast<size_t>(ps_size) * static_cast<size_t>(ps_size);
		out.ps_data.resize(ps_out_elems);
		if (cudaMemcpyAsync(out.ps_data.data(), d_aux_real, ps_out_elems * sizeof(float),
		                    cudaMemcpyDeviceToHost, compute_stream) != cudaSuccess)
			return false;
		if (cudaStreamSynchronize(compute_stream) != cudaSuccess)
			return false;

		out.has_ps = true;
		out.ps_angpix_out = ps_angpix_out;
		return cudaGetLastError() == cudaSuccess;
	}

	// Optional late GPU bin + FP64 stats + optional FP16 quantization + D2H
	bool finalizeOutputImage(float *d_img, CudaMotionCorrOutputImage &img_out, bool write_f16)
	{
		float *d_final = d_img;
		if (late_binning)
		{
			// !early_binning => (ny, nx) == (ny_raw, nx_raw)
			cufftHandle r2c_1 = (B == 1) ? plan_r2c_raw_B : plan_r2c_raw_1;
			if (cufftExecR2C(r2c_1, d_img, d_Fbuf) != CUFFT_SUCCESS)
				return false;
			const int nfx = nx / 2 + 1;
			const int out_nfx = out_nx / 2 + 1;
			const float scale = static_cast<float>(static_cast<size_t>(nx) * static_cast<size_t>(ny));
			const size_t out_comp = static_cast<size_t>(out_ny) * static_cast<size_t>(out_nfx);
			cufftComplex *d_Fbin = reinterpret_cast<cufftComplex*>(d_Ibuf[0]);
			dim3 g(static_cast<unsigned int>((out_comp + 255) / 256), 1);
			k_scaleAndCropR2C<<<g, 256, 0, compute_stream>>>(
				d_Fbuf, d_Fbin, ny, nfx, out_ny, out_nfx, scale, 1);
			if (cufftExecC2R(plan_bin_c2r, d_Fbin, d_img) != CUFFT_SUCCESS)
				return false;
			d_final = d_img;
		}

		const size_t out_elems = static_cast<size_t>(out_nx) * static_cast<size_t>(out_ny);
		const int nblocks = static_cast<int>(std::min<size_t>(256, (out_elems + 255) / 256));

		img_out.nx = out_nx;
		img_out.ny = out_ny;
		img_out.is_float16 = write_f16;

		if (write_f16)
		{
			uint16_t *d_f16 = reinterpret_cast<uint16_t*>(d_aux_real);
			k_quantizeF16AndStatsBlockFP64<<<nblocks, 256, 0, compute_stream>>>(d_final, d_f16, d_block_stats, out_elems);
			img_out.data_f16.resize(out_elems);
			img_out.data_f32.clear();
			if (cudaMemcpyAsync(img_out.data_f16.data(), d_f16, out_elems * sizeof(uint16_t),
			                    cudaMemcpyDeviceToHost, compute_stream) != cudaSuccess)
				return false;
		}
		else
		{
			k_reduceStatsBlockFP64<<<nblocks, 256, 0, compute_stream>>>(d_final, d_block_stats, out_elems);
			img_out.data_f32.resize(out_elems);
			img_out.data_f16.clear();
			if (cudaMemcpyAsync(img_out.data_f32.data(), d_final, out_elems * sizeof(float),
			                    cudaMemcpyDeviceToHost, compute_stream) != cudaSuccess)
				return false;
		}

		std::vector<BlockStatsFP64> h_stats(nblocks);
		if (cudaMemcpyAsync(h_stats.data(), d_block_stats,
		                    static_cast<size_t>(nblocks) * sizeof(BlockStatsFP64),
		                    cudaMemcpyDeviceToHost, compute_stream) != cudaSuccess)
			return false;
		if (cudaStreamSynchronize(compute_stream) != cudaSuccess)
			return false;

		double mn = DBL_MAX, mx = -DBL_MAX, sm = 0.0, sm2 = 0.0;
		for (int i = 0; i < nblocks; i++)
		{
			if (h_stats[i].mn < mn) mn = h_stats[i].mn;
			if (h_stats[i].mx > mx) mx = h_stats[i].mx;
			sm += h_stats[i].sum;
			sm2 += h_stats[i].sum2;
		}
		const double avg = sm / static_cast<double>(out_elems);
		double var = sm2 / static_cast<double>(out_elems) - avg * avg;
		if (out_elems == 2) var *= 2.0;
		const double stdev = (var > 0.0) ? std::sqrt(var) : 0.0;

		img_out.stats.min_val = mn;
		img_out.stats.max_val = mx;
		img_out.stats.avg_val = avg;
		img_out.stats.std_val = stdev;
		return cudaGetLastError() == cudaSuccess;
	}

	// Ensure GPU repair buffers can hold n_bad bad pixels and B frames
	bool ensureBadBuffers(size_t want_bad, size_t want_repair)
	{
		if (want_bad > bad_cap)
		{
			if (d_bad_idx) { cudaFree(d_bad_idx); d_bad_idx = NULL; }
			if (d_bad_tag) { cudaFree(d_bad_tag); d_bad_tag = NULL; }
			if (d_bad_nok) { cudaFree(d_bad_nok); d_bad_nok = NULL; }
			bad_cap = std::max<size_t>(want_bad, 16384);
			if (cudaMalloc(&d_bad_idx, bad_cap * sizeof(uint32_t)) != cudaSuccess ||
			    cudaMalloc(&d_bad_tag, bad_cap * sizeof(unsigned char)) != cudaSuccess ||
			    cudaMalloc(&d_bad_nok, bad_cap * sizeof(int)) != cudaSuccess)
			{
				cudaGetLastError();
				bad_cap = 0;
				return false;
			}
		}
		if (want_repair > repair_cap)
		{
			if (d_pick) { cudaFree(d_pick); d_pick = NULL; }
			if (d_gaus) { cudaFree(d_gaus); d_gaus = NULL; }
			repair_cap = std::max<size_t>(want_repair, 65536);
			if (cudaMalloc(&d_pick, repair_cap * sizeof(uint8_t)) != cudaSuccess ||
			    cudaMalloc(&d_gaus, repair_cap * sizeof(float)) != cudaSuccess)
			{
				cudaGetLastError();
				repair_cap = 0;
				return false;
			}
		}
		return true;
	}

	// Pass 1 GPU hot-pixel detection & deterministic host RNG repair plan (when host_repaired_frames == NULL && !skip_defect)
	bool runGpuPass1HotPixels(
		const CudaMotionCorrConfig &cfg,
		bool use_pipe,
		const CudaMotionCorrFrameReader &frame_reader,
		const unsigned char *static_bad_mask,
		CudaMotionCorrResult &out,
		int &out_n_all_bad,
		std::vector<uint8_t> &h_pick_all, // [n_frames * n_all_bad]
		std::vector<float> &h_gaus_all)   // [n_frames * n_all_bad]
	{
		out_n_all_bad = 0;
		h_pick_all.clear();
		h_gaus_all.clear();

		const size_t raw_elems = static_cast<size_t>(nx_raw) * static_cast<size_t>(ny_raw);
		if (cudaMemsetAsync(d_aux_real, 0, raw_elems * sizeof(float), compute_stream) != cudaSuccess)
			return false;

		std::vector<float*> stage_ptrs[2];
		const int n_slots = use_pipe ? 2 : 1;
		for (int s = 0; s < n_slots; s++)
		{
			stage_ptrs[s].resize(B);
			for (int b = 0; b < B; b++)
				stage_ptrs[s][b] = h_stage[s] + static_cast<size_t>(b) * raw_elems;
		}

		int batch_idx = 0;
		for (int f0 = 0; f0 < n_frames; f0 += B, batch_idx++)
		{
			const int cnt = std::min(B, n_frames - f0);
			if (use_pipe)
			{
				const int slot = batch_idx & 1;
				const int ibuf_idx = ibufIdxFor(batch_idx, true);
				if (h2d_inflight[slot])
				{
					if (cudaEventSynchronize(h2d_done[slot]) != cudaSuccess)
						return false;
					h2d_inflight[slot] = false;
				}
				frame_reader(f0, cnt, stage_ptrs[slot].data());
				if (ibuf_inflight[ibuf_idx])
				{
					if (cudaStreamWaitEvent(copy_stream, r2c_done[ibuf_idx], 0) != cudaSuccess)
						return false;
					ibuf_inflight[ibuf_idx] = false;
				}
				if (cudaMemcpyAsync(d_Ibuf[ibuf_idx], h_stage[slot],
				                    static_cast<size_t>(cnt) * raw_elems * sizeof(float),
				                    cudaMemcpyHostToDevice, copy_stream) != cudaSuccess ||
				    cudaEventRecord(h2d_done[slot], copy_stream) != cudaSuccess)
					return false;
				h2d_inflight[slot] = true;

				if (cudaStreamWaitEvent(compute_stream, h2d_done[slot], 0) != cudaSuccess)
					return false;
				k_accumFrames<<<static_cast<unsigned int>((raw_elems + 255) / 256), 256, 0, compute_stream>>>(
					d_Ibuf[ibuf_idx], d_aux_real, raw_elems, cnt);
				if (!markIbufComputeDone(ibuf_idx, true))
					return false;
			}
			else
			{
				frame_reader(f0, cnt, stage_ptrs[0].data());
				if (cudaMemcpyAsync(d_Ibuf[0], h_stage[0], static_cast<size_t>(cnt) * raw_elems * sizeof(float),
				                    cudaMemcpyHostToDevice, compute_stream) != cudaSuccess)
					return false;
				k_accumFrames<<<static_cast<unsigned int>((raw_elems + 255) / 256), 256, 0, compute_stream>>>(
					d_Ibuf[0], d_aux_real, raw_elems, cnt);
				if (cudaStreamSynchronize(compute_stream) != cudaSuccess)
					return false;
			}
		}

		// Compute FP64 mean & std of d_Isum (d_aux_real)
		const int nblocks = static_cast<int>(std::min<size_t>(256, (raw_elems + 255) / 256));
		k_reduceStatsBlockFP64<<<nblocks, 256, 0, compute_stream>>>(d_aux_real, d_block_stats, raw_elems);
		std::vector<BlockStatsFP64> h_st(nblocks);
		if (cudaMemcpyAsync(h_st.data(), d_block_stats, nblocks * sizeof(BlockStatsFP64),
		                    cudaMemcpyDeviceToHost, compute_stream) != cudaSuccess)
			return false;
		if (!syncPipeHostAndDevice(use_pipe))
			return false;

		double sm = 0.0;
		for (int i = 0; i < nblocks; i++) sm += h_st[i].sum;
		const double mean = sm / static_cast<double>(raw_elems);

		k_reduceVarIsumBlockFP64<<<nblocks, 256, 0, compute_stream>>>(d_aux_real, mean, d_block_var, raw_elems);
		std::vector<double> h_var(nblocks);
		if (cudaMemcpyAsync(h_var.data(), d_block_var, nblocks * sizeof(double),
		                    cudaMemcpyDeviceToHost, compute_stream) != cudaSuccess)
			return false;
		if (cudaStreamSynchronize(compute_stream) != cudaSuccess)
			return false;

		double vsum = 0.0;
		for (int i = 0; i < nblocks; i++) vsum += h_var[i];
		const double stdev = std::sqrt(vsum / static_cast<double>(raw_elems));
		const double threshold = mean + static_cast<double>(cfg.hotpixel_sigma) * stdev;

		out.has_hotpixel_stats = true;
		out.sum_mean = mean;
		out.sum_std = stdev;
		out.hot_threshold = threshold;
		out.hotpixel_x.clear();
		out.hotpixel_y.clear();

		// Initialize d_bBad from static_bad_mask (1=static defect or gain==0, 0=good)
		if (static_bad_mask != NULL)
		{
			if (cudaMemcpyAsync(d_bBad, static_bad_mask, raw_elems * sizeof(unsigned char),
			                    cudaMemcpyHostToDevice, compute_stream) != cudaSuccess)
				return false;
		}
		else
		{
			if (cudaMemsetAsync(d_bBad, 0, raw_elems * sizeof(unsigned char), compute_stream) != cudaSuccess)
				return false;
		}

		// Collect bad pixels (grow buffer once if overflow occurs)
		if (!ensureBadBuffers(65536, 65536))
			return false;
		if (cudaMemsetAsync(d_bad_count, 0, sizeof(unsigned int), compute_stream) != cudaSuccess)
			return false;

		k_detectHotAndCollectBad<<<static_cast<unsigned int>((raw_elems + 255) / 256), 256, 0, compute_stream>>>(
			d_aux_real, d_bBad, threshold, d_bad_idx, d_bad_tag, d_bad_count,
			static_cast<unsigned int>(bad_cap), raw_elems);
		unsigned int total_bad = 0;
		if (cudaMemcpyAsync(&total_bad, d_bad_count, sizeof(unsigned int), cudaMemcpyDeviceToHost, compute_stream) != cudaSuccess)
			return false;
		if (cudaStreamSynchronize(compute_stream) != cudaSuccess)
			return false;

		if (total_bad > static_cast<unsigned int>(bad_cap))
		{
			if (!ensureBadBuffers(total_bad, static_cast<size_t>(B) * total_bad))
				return false;
			if (static_bad_mask != NULL)
				cudaMemcpyAsync(d_bBad, static_bad_mask, raw_elems, cudaMemcpyHostToDevice, compute_stream);
			else
				cudaMemsetAsync(d_bBad, 0, raw_elems, compute_stream);
			cudaMemsetAsync(d_bad_count, 0, sizeof(unsigned int), compute_stream);
			k_detectHotAndCollectBad<<<static_cast<unsigned int>((raw_elems + 255) / 256), 256, 0, compute_stream>>>(
				d_aux_real, d_bBad, threshold, d_bad_idx, d_bad_tag, d_bad_count,
				static_cast<unsigned int>(bad_cap), raw_elems);
			if (cudaStreamSynchronize(compute_stream) != cudaSuccess)
				return false;
		}

		if (total_bad == 0)
		{
			if (!cfg.replay_last_pass1_rng)
			{
				saved_pass1_n_bad = 0;
				saved_pass1_pick.clear();
				saved_pass1_gaus.clear();
			}
			return true;
		}

		if (!ensureBadBuffers(total_bad, static_cast<size_t>(B) * total_bad))
			return false;

		std::vector<uint32_t> h_idx(total_bad);
		std::vector<unsigned char> h_tag(total_bad);
		if (cudaMemcpyAsync(h_idx.data(), d_bad_idx, total_bad * sizeof(uint32_t), cudaMemcpyDeviceToHost, compute_stream) != cudaSuccess ||
		    cudaMemcpyAsync(h_tag.data(), d_bad_tag, total_bad * sizeof(unsigned char), cudaMemcpyDeviceToHost, compute_stream) != cudaSuccess ||
		    cudaStreamSynchronize(compute_stream) != cudaSuccess)
			return false;

		// Sort into EXACT row-major order (idx ascending)!
		std::vector<std::pair<uint32_t, unsigned char>> sorted_bad(total_bad);
		for (unsigned int k = 0; k < total_bad; k++)
			sorted_bad[k] = {h_idx[k], h_tag[k]};
		std::sort(sorted_bad.begin(), sorted_bad.end(),
			[](const std::pair<uint32_t, unsigned char> &a, const std::pair<uint32_t, unsigned char> &b) {
				return a.first < b.first;
			});

		for (unsigned int k = 0; k < total_bad; k++)
		{
			h_idx[k] = sorted_bad[k].first;
			if (sorted_bad[k].second == 2)
			{
				out.hotpixel_x.push_back(static_cast<int>(h_idx[k] % static_cast<uint32_t>(nx_raw)));
				out.hotpixel_y.push_back(static_cast<int>(h_idx[k] / static_cast<uint32_t>(nx_raw)));
			}
		}

		// Upload sorted d_bad_idx and count valid neighbors per bad pixel on GPU
		if (cudaMemcpyAsync(d_bad_idx, h_idx.data(), total_bad * sizeof(uint32_t), cudaMemcpyHostToDevice, compute_stream) != cudaSuccess)
			return false;
		const int d_max = cfg.is_eer ? 4 : 2;
		k_countBadNeighbors<<<static_cast<unsigned int>((total_bad + 255) / 256), 256, 0, compute_stream>>>(
			d_bBad, d_bad_idx, d_bad_nok, static_cast<int>(total_bad), nx_raw, ny_raw, d_max);

		std::vector<int> h_nok(total_bad);
		if (cudaMemcpyAsync(h_nok.data(), d_bad_nok, total_bad * sizeof(int), cudaMemcpyDeviceToHost, compute_stream) != cudaSuccess ||
		    cudaStreamSynchronize(compute_stream) != cudaSuccess)
			return false;

		if (cfg.replay_last_pass1_rng)
		{
			const size_t expected = static_cast<size_t>(n_frames) * static_cast<size_t>(total_bad);
			if (saved_pass1_n_bad != static_cast<int>(total_bad) ||
			    saved_pass1_pick.size() != expected || saved_pass1_gaus.size() != expected)
				return false;
			h_pick_all = saved_pass1_pick;
			h_gaus_all = saved_pass1_gaus;
		}
		else
		{
			// Deterministic serial host RNG pre-draw in EXACT stock order: (i, j) outer, iframe inner!
			const double frame_mean = mean / static_cast<double>(n_frames);
			const double frame_std = stdev / static_cast<double>(n_frames);
			const int NUM_MIN_OK = 6;
			h_pick_all.assign(static_cast<size_t>(n_frames) * static_cast<size_t>(total_bad), 255u);
			h_gaus_all.assign(static_cast<size_t>(n_frames) * static_cast<size_t>(total_bad), 0.0f);

			for (unsigned int k = 0; k < total_bad; k++)
			{
				const int nok = h_nok[k];
				if (nok > NUM_MIN_OK)
				{
					for (int f = 0; f < n_frames; f++)
					{
						h_pick_all[static_cast<size_t>(f) * static_cast<size_t>(total_bad) + k] =
							static_cast<uint8_t>(std::rand() % nok);
					}
				}
				else
				{
					for (int f = 0; f < n_frames; f++)
					{
						h_gaus_all[static_cast<size_t>(f) * static_cast<size_t>(total_bad) + k] =
							rnd_gaus(static_cast<float>(frame_mean), static_cast<float>(frame_std));
					}
				}
			}

			if (cfg.gpu_pipe_mode > 0)
			{
				saved_pass1_n_bad = static_cast<int>(total_bad);
				saved_pass1_pick = h_pick_all;
				saved_pass1_gaus = h_gaus_all;
			}
		}

		out_n_all_bad = static_cast<int>(total_bad);
		return cudaGetLastError() == cudaSuccess;
	}

	// Helper: load frames [f0..f0+cnt-1] into d_Ibuf[ibuf_idx], apply optional GPU hot-pixel repair,
	// run R2C + scaling + optional early_binning crop into d_Fdst (size cnt * ny * nfx).
	// When use_pipe == true, overlaps host staging + copy_stream H2D + compute_stream R2C via events!
	bool ingestBatchToFourier(
		const CudaMotionCorrConfig &cfg,
		int f0,
		int cnt,
		int batch_idx,
		bool use_pipe,
		bool record_r2c_done_here,
		const float * const *host_repaired_frames,
		const CudaMotionCorrFrameReader &frame_reader,
		int n_all_bad,
		const std::vector<uint8_t> &h_pick_all,
		const std::vector<float> &h_gaus_all,
		cufftComplex *d_Fdst)
	{
		const size_t raw_elems = static_cast<size_t>(nx_raw) * static_cast<size_t>(ny_raw);
		const int nfx_raw = nx_raw / 2 + 1;
		const int nfx = nx / 2 + 1;
		const int slot = use_pipe ? (batch_idx & 1) : 0;
		const int ibuf_idx = ibufIdxFor(batch_idx, use_pipe);
		float *dst_stage = h_stage[slot];
		float *d_ibuf_cur = d_Ibuf[ibuf_idx];

		// Wait ONLY for the previous H2D copy reading h_stage[slot] (NOT full compute_stream sync!)
		if (use_pipe && h2d_inflight[slot])
		{
			if (cudaEventSynchronize(h2d_done[slot]) != cudaSuccess)
				return false;
			h2d_inflight[slot] = false;
		}

		if (host_repaired_frames != NULL)
		{
			copyHostFramesToStage(host_repaired_frames, f0, cnt, raw_elems,
			                      dst_stage, cfg.n_host_threads, use_pipe);
		}
		else
		{
			std::vector<float*> ptrs(cnt);
			for (int b = 0; b < cnt; b++)
				ptrs[b] = dst_stage + static_cast<size_t>(b) * raw_elems;
			frame_reader(f0, cnt, ptrs.data());
		}

		if (use_pipe)
		{
			if (ibuf_inflight[ibuf_idx])
			{
				if (cudaStreamWaitEvent(copy_stream, r2c_done[ibuf_idx], 0) != cudaSuccess)
					return false;
				ibuf_inflight[ibuf_idx] = false;
			}
			if (cudaMemcpyAsync(d_ibuf_cur, dst_stage, static_cast<size_t>(cnt) * raw_elems * sizeof(float),
			                    cudaMemcpyHostToDevice, copy_stream) != cudaSuccess ||
			    cudaEventRecord(h2d_done[slot], copy_stream) != cudaSuccess)
				return false;
			h2d_inflight[slot] = true;

			if (cudaStreamWaitEvent(compute_stream, h2d_done[slot], 0) != cudaSuccess)
				return false;
		}
		else
		{
			if (cudaMemcpyAsync(d_ibuf_cur, dst_stage, static_cast<size_t>(cnt) * raw_elems * sizeof(float),
			                    cudaMemcpyHostToDevice, compute_stream) != cudaSuccess)
				return false;
		}

		if (host_repaired_frames == NULL && n_all_bad > 0)
		{
			const size_t off = static_cast<size_t>(f0) * static_cast<size_t>(n_all_bad);
			const size_t nbytes_p = static_cast<size_t>(cnt) * static_cast<size_t>(n_all_bad);
			if (cudaMemcpyAsync(d_pick, h_pick_all.data() + off, nbytes_p * sizeof(uint8_t),
			                    cudaMemcpyHostToDevice, compute_stream) != cudaSuccess ||
			    cudaMemcpyAsync(d_gaus, h_gaus_all.data() + off, nbytes_p * sizeof(float),
			                    cudaMemcpyHostToDevice, compute_stream) != cudaSuccess)
				return false;
			const int d_max = cfg.is_eer ? 4 : 2;
			dim3 gr(static_cast<unsigned int>((n_all_bad + 255) / 256), cnt);
			k_repairHotPixelsBatch<<<gr, 256, 0, compute_stream>>>(
				d_ibuf_cur, d_bBad, d_bad_idx, d_pick, d_gaus,
				n_all_bad, cnt, nx_raw, ny_raw, d_max);
		}

		const float scale = static_cast<float>(raw_elems);
		if (early_binning)
		{
			if (!execRawR2C(cnt, d_ibuf_cur, d_Fbuf))
				return false;
			const size_t work_plane = static_cast<size_t>(ny) * static_cast<size_t>(nfx);
			dim3 gc(static_cast<unsigned int>((work_plane + 255) / 256), cnt);
			k_scaleAndCropR2C<<<gc, 256, 0, compute_stream>>>(
				d_Fbuf, d_Fdst, ny_raw, nfx_raw, ny, nfx, scale, cnt);
		}
		else
		{
			if (!execRawR2C(cnt, d_ibuf_cur, d_Fdst))
				return false;
			const size_t total_comp = static_cast<size_t>(cnt) * static_cast<size_t>(ny) * static_cast<size_t>(nfx);
			k_scaleR2CInPlace<<<static_cast<unsigned int>((total_comp + 255) / 256), 256, 0, compute_stream>>>(
				d_Fdst, total_comp, scale);
		}

		if (use_pipe)
		{
			if (record_r2c_done_here)
			{
				if (!markIbufComputeDone(ibuf_idx, true))
					return false;
			}
			return cudaGetLastError() == cudaSuccess;
		}

		// Sync mode (RELION_MC_GPU_PIPE=0): sync before next host overwrite of h_stage[0]
		return cudaStreamSynchronize(compute_stream) == cudaSuccess;
	}

	// Build & upload per-frame FP64 polynomial warp coefficients
	bool uploadPolyCoeffs(const double coeffX[18], const double coeffY[18])
	{
		std::vector<PolyFrameCoeffs> h_poly(n_frames);
		for (int f = 0; f < n_frames; f++)
		{
			const double z = static_cast<double>(f);
			const double z2 = z * z;
			const double z3 = z * z2;
			PolyFrameCoeffs &c = h_poly[f];
			c.xC0 = coeffX[0]  * z + coeffX[1]  * z2 + coeffX[2]  * z3;
			c.xC1 = coeffX[3]  * z + coeffX[4]  * z2 + coeffX[5]  * z3;
			c.xC2 = coeffX[6]  * z + coeffX[7]  * z2 + coeffX[8]  * z3;
			c.xC3 = coeffX[9]  * z + coeffX[10] * z2 + coeffX[11] * z3;
			c.xC4 = coeffX[12] * z + coeffX[13] * z2 + coeffX[14] * z3;
			c.xC5 = coeffX[15] * z + coeffX[16] * z2 + coeffX[17] * z3;
			c.yC0 = coeffY[0]  * z + coeffY[1]  * z2 + coeffY[2]  * z3;
			c.yC1 = coeffY[3]  * z + coeffY[4]  * z2 + coeffY[5]  * z3;
			c.yC2 = coeffY[6]  * z + coeffY[7]  * z2 + coeffY[8]  * z3;
			c.yC3 = coeffY[9]  * z + coeffY[10] * z2 + coeffY[11] * z3;
			c.yC4 = coeffY[12] * z + coeffY[13] * z2 + coeffY[14] * z3;
			c.yC5 = coeffY[15] * z + coeffY[16] * z2 + coeffY[17] * z3;
		}
		return cudaMemcpyAsync(d_poly, h_poly.data(), static_cast<size_t>(n_frames) * sizeof(PolyFrameCoeffs),
		                       cudaMemcpyHostToDevice, compute_stream) == cudaSuccess;
	}

	bool checkUniformDose(const std::vector<double> &doses, double &d0, double &dd) const
	{
		if (doses.empty()) return false;
		d0 = doses[0];
		if (doses.size() == 1) { dd = 0.0; return true; }
		dd = doses[1] - doses[0];
		const double tol = 1e-12 * std::max(1.0, std::fabs(doses.back()));
		for (size_t i = 2; i < doses.size(); i++)
		{
			if (std::fabs(doses[i] - (d0 + static_cast<double>(i) * dd)) > tol)
				return false;
		}
		return true;
	}

	// Extract all patches from current group real-space sum d_aux_real into d_Fccf_pool.
	// When use_batched == true, groups patches sharing identical (pny, pnx) and executes
	// math-preserving batched cufftExecR2C (exact stock dimensions, zero FFT padding!).
	bool extractPatchesForGroup(int igroup, bool use_batched)
	{
		if (!use_batched)
		{
			for (const auto &ps : patches)
			{
				const size_t p_real = static_cast<size_t>(ps.pnx) * static_cast<size_t>(ps.pny);
				k_clipPatch2D<<<static_cast<unsigned int>((p_real + 255) / 256), 256, 0, compute_stream>>>(
					d_aux_real, d_patch_real, nx, ps.x_start, ps.y_start, ps.pnx, ps.pny);

				const PatchPlanSet &pset = patch_plans.at({ps.pny, ps.pnx});
				if (cufftExecR2C(pset.r2c_1, d_patch_real, d_patch_fft) != CUFFT_SUCCESS)
					return false;

				const size_t p_ccf_plane = static_cast<size_t>(ps.ccf_nfx) * static_cast<size_t>(ps.ccf_nfy);
				cufftComplex *d_dst = d_Fccf_pool + ps.ccf_offset_elems + static_cast<size_t>(igroup) * p_ccf_plane;
				const float scale = static_cast<float>(p_real);
				k_scaleAndExtractPatchCcf<<<static_cast<unsigned int>((p_ccf_plane + 255) / 256), 256, 0, compute_stream>>>(
					d_patch_fft, d_dst, ps.pny, ps.pnx / 2 + 1, ps.ccf_nfy, ps.ccf_nfx, scale);
			}
			return cudaGetLastError() == cudaSuccess;
		}

		for (const auto &grp : patch_batch_groups)
		{
			const PatchPlanSet &pset = patch_plans.at({grp.pny, grp.pnx});
			const int total_p = static_cast<int>(grp.patch_indices.size());
			const int step = std::max(1, pset.r2c_B);
			const size_t p_real = static_cast<size_t>(grp.pnx) * static_cast<size_t>(grp.pny);
			const int p_nfx = grp.pnx / 2 + 1;
			const size_t p_fft_plane = static_cast<size_t>(grp.pny) * static_cast<size_t>(p_nfx);
			const size_t p_ccf_plane = static_cast<size_t>(grp.ccf_nfx) * static_cast<size_t>(grp.ccf_nfy);
			const float scale = static_cast<float>(p_real);

			for (int p0 = 0; p0 < total_p; p0 += step)
			{
				const int cur = std::min(step, total_p - p0);
				const size_t meta_off = grp.dev_offset + static_cast<size_t>(p0);

				dim3 gclip(static_cast<unsigned int>((p_real + 255) / 256), cur);
				k_clipPatchBatch2D<<<gclip, 256, 0, compute_stream>>>(
					d_aux_real, d_patch_real, nx,
					d_patch_xy + meta_off * 2, grp.pnx, grp.pny, cur);

				if (cur == pset.r2c_B && pset.r2c_batch != 0)
				{
					if (cufftExecR2C(pset.r2c_batch, d_patch_real, d_patch_fft) != CUFFT_SUCCESS)
						return false;
				}
				else
				{
					for (int b = 0; b < cur; b++)
					{
						if (cufftExecR2C(pset.r2c_1,
						                 d_patch_real + static_cast<size_t>(b) * p_real,
						                 d_patch_fft + static_cast<size_t>(b) * p_fft_plane) != CUFFT_SUCCESS)
							return false;
					}
				}

				dim3 gext(static_cast<unsigned int>((p_ccf_plane + 255) / 256), cur);
				k_scaleAndExtractPatchCcfBatch<<<gext, 256, 0, compute_stream>>>(
					d_patch_fft, d_Fccf_pool,
					d_patch_ccf_off + meta_off,
					igroup, grp.pny, p_nfx, grp.ccf_nfy, grp.ccf_nfx, scale, cur);
			}
		}
		return cudaGetLastError() == cudaSuccess;
	}

	bool runAllPatchAlignments(
		const CudaMotionCorrConfig &cfg,
		const CudaMotionCorrModelFitter &model_fitter,
		bool &has_poly,
		double coeffX[18],
		double coeffY[18])
	{
		has_poly = false;
		const double scaled_B = cfg.bfactor / (cfg.prescaling * cfg.prescaling);
		std::vector<CudaMotionCorrPatchResult> results;
		results.reserve(patches.size());

		for (const auto &ps : patches)
		{
			CudaMotionCorrPatchResult pr;
			pr.iy = ps.iy; pr.ix = ps.ix;
			pr.x_start = ps.x_start; pr.x_end = ps.x_end;
			pr.y_start = ps.y_start; pr.y_end = ps.y_end;
			pr.x_center = ps.x_center; pr.y_center = ps.y_center;

			CcfDims cd;
			cd.ccf_nx = ps.ccf_nx; cd.ccf_ny = ps.ccf_ny;
			cd.ccf_nfx = ps.ccf_nfx; cd.ccf_nfy = ps.ccf_nfy;
			cd.ccf_nfy_half = ps.ccf_nfy_half;
			cd.ccf_scale_x = ps.ccf_scale_x; cd.ccf_scale_y = ps.ccf_scale_y;
			cd.search_range = ps.search_range;

			const PatchPlanSet &pset = patch_plans.at({ps.pny, ps.pnx});
			if (!runAlignPatchGpu(
					d_Fccf_pool + ps.ccf_offset_elems,
					cfg.n_groups, ps.pnx, ps.pny, cd,
					pset.ccf_B, pset.ccf_1, B_ccf_p,
					scaled_B, cfg.max_iter,
					pr.local_xshifts, pr.local_yshifts, pr.iter_rmsds, pr.converged))
				return false;

			results.push_back(std::move(pr));
		}

		has_poly = model_fitter(results, coeffX, coeffY);
		if (has_poly)
		{
			if (!uploadPolyCoeffs(coeffX, coeffY))
				return false;
		}
		return true;
	}

	// =========================================================================
	// Tier 1: Slim Full-Resident d_Fframes (~2.4-6.2 GiB)
	// =========================================================================
	bool executeTier1(
		const CudaMotionCorrConfig &cfg,
		const float * const *host_repaired_frames,
		const CudaMotionCorrFrameReader &frame_reader,
		const unsigned char *static_bad_mask,
		const CudaMotionCorrModelFitter &model_fitter,
		CudaMotionCorrResult &out,
		std::string &fail_reason)
	{
		const bool use_pipe = (cfg.gpu_pipe_mode > 0) && pipe_allocated;
		const bool use_batched_patches = use_pipe && !patch_batch_groups.empty();
		const int nfx = nx / 2 + 1;
		const size_t work_real = static_cast<size_t>(nx) * static_cast<size_t>(ny);
		const size_t work_comp = static_cast<size_t>(nfx) * static_cast<size_t>(ny);
		const double scaled_B = cfg.bfactor / (cfg.prescaling * cfg.prescaling);

		h2d_inflight[0] = h2d_inflight[1] = false;
		ibuf_inflight[0] = ibuf_inflight[1] = false;

		// Optional GPU Pass 1 hot-pixel detection (when host didn't already repair frames)
		int n_all_bad = 0;
		std::vector<uint8_t> h_pick_all;
		std::vector<float> h_gaus_all;
		if (host_repaired_frames == NULL && !cfg.skip_defect)
		{
			if (!runGpuPass1HotPixels(cfg, use_pipe, frame_reader, static_bad_mask, out, n_all_bad, h_pick_all, h_gaus_all))
			{
				fail_reason = "Tier 1 Pass 1 hot-pixel detection failed";
				return false;
			}
		}

		// Step 1: Ingest frames in chunks B -> d_Fframes (double-buffered H2D/R2C overlap when use_pipe!)
		int batch_idx = 0;
		for (int f0 = 0; f0 < n_frames; f0 += B, batch_idx++)
		{
			const int cnt = std::min(B, n_frames - f0);
			cufftComplex *d_dst = d_Fframes + static_cast<size_t>(f0) * work_comp;
			if (!ingestBatchToFourier(cfg, f0, cnt, batch_idx, use_pipe, /*record_r2c_done_here=*/true,
			                          host_repaired_frames, frame_reader,
			                          n_all_bad, h_pick_all, h_gaus_all, d_dst))
			{
				fail_reason = "Tier 1 ingestBatchToFourier failed";
				return false;
			}
		}

		// Step 2: Power spectrum on UNSHIFTED d_Fframes
		if (cfg.grouping_for_ps > 0)
		{
			if (cudaMemsetAsync(d_aux_real, 0, work_real * sizeof(float), compute_stream) != cudaSuccess)
				return false;
			for (int f0 = 0; f0 < n_frames; f0 += cfg.grouping_for_ps)
			{
				const int glen = std::min(cfg.grouping_for_ps, n_frames - f0);
				k_accumPsFromFrames<<<static_cast<unsigned int>((work_real + 255) / 256), 256, 0, compute_stream>>>(
					d_Fframes + static_cast<size_t>(f0) * work_comp,
					d_aux_real, nx, ny, nfx, glen);
			}
			if (!finalizePowerSpectrumClean(out))
			{
				fail_reason = "Tier 1 power spectrum failed";
				return false;
			}
		}

		// Step 3: Global alignment via (ccf_nfy, ccf_nfx) sub-cube -> single shift on full d_Fframes
		const size_t g_ccf_plane = static_cast<size_t>(global_ccf.ccf_nfx) * static_cast<size_t>(global_ccf.ccf_nfy);
		for (int f0 = 0; f0 < n_frames; f0 += B)
		{
			const int cnt = std::min(B, n_frames - f0);
			dim3 ge(static_cast<unsigned int>((g_ccf_plane + 255) / 256), cnt);
			k_extractCcfSubcube<<<ge, 256, 0, compute_stream>>>(
				d_Fframes + static_cast<size_t>(f0) * work_comp,
				d_Fccf_pool + static_cast<size_t>(f0) * g_ccf_plane,
				ny, nfx, global_ccf.ccf_nfy, global_ccf.ccf_nfx, cnt);
		}

		bool g_conv = false;
		if (!runAlignPatchGpu(
				d_Fccf_pool, n_frames, nx, ny, global_ccf,
				plan_ccf_g_B, plan_ccf_g_1, B_ccf_g,
				scaled_B, cfg.max_iter,
				out.global_xshifts, out.global_yshifts, out.global_iter_rmsds, g_conv))
		{
			fail_reason = "Tier 1 global alignPatch failed";
			return false;
		}

		if (n_frames > 1)
		{
			std::vector<double> rel_xy(static_cast<size_t>(n_frames - 1) * 2);
			for (int f = 1; f < n_frames; f++)
			{
				rel_xy[2 * (f - 1) + 0] = -out.global_xshifts[f] / static_cast<double>(nx);
				rel_xy[2 * (f - 1) + 1] = -out.global_yshifts[f] / static_cast<double>(ny);
			}
			if (!applyFourierShiftRange(d_Fframes + work_comp, ny, nfx, rel_xy.data(), n_frames - 1))
			{
				fail_reason = "Tier 1 global Fourier shift failed";
				return false;
			}
		}

		// Step 4: Local patch alignment (chunked C2R into d_Ibuf[0] -> group sum d_aux_real -> patches)
		bool has_poly = false;
		double coeffX[18] = {0}, coeffY[18] = {0};
		if (cfg.do_local)
		{
			for (int igroup = 0; igroup < cfg.n_groups; igroup++)
			{
				if (cudaMemsetAsync(d_aux_real, 0, work_real * sizeof(float), compute_stream) != cudaSuccess)
					return false;
				const int g0 = cfg.group_start[igroup];
				const int g_end = g0 + cfg.group_size[igroup];
				for (int f = g0; f < g_end; f += B)
				{
					const int cnt = std::min(B, g_end - f);
					if (cudaMemcpyAsync(d_Fbuf, d_Fframes + static_cast<size_t>(f) * work_comp,
					                    static_cast<size_t>(cnt) * work_comp * sizeof(cufftComplex),
					                    cudaMemcpyDeviceToDevice, compute_stream) != cudaSuccess)
						return false;
					if (!execWorkC2R(cnt, d_Fbuf, d_Ibuf[0]))
					{
						fail_reason = "Tier 1 patch C2R failed";
						return false;
					}
					k_accumFrames<<<static_cast<unsigned int>((work_real + 255) / 256), 256, 0, compute_stream>>>(
						d_Ibuf[0], d_aux_real, work_real, cnt);
				}
				if (!extractPatchesForGroup(igroup, use_batched_patches))
				{
					fail_reason = "Tier 1 extractPatchesForGroup failed";
					return false;
				}
			}
			if (!runAllPatchAlignments(cfg, model_fitter, has_poly, coeffX, coeffY))
			{
				fail_reason = "Tier 1 patch alignment failed";
				return false;
			}
		}

		// Step 5: noDW output (if !do_dose_weighting || save_noDW)
		if (!cfg.do_dose_weighting || cfg.save_noDW)
		{
			if (cudaMemsetAsync(d_Iref, 0, work_real * sizeof(float), compute_stream) != cudaSuccess)
				return false;
			if (cfg.even_odd_split)
			{
				if (cudaMemsetAsync(d_Iref_even, 0, work_real * sizeof(float), compute_stream) != cudaSuccess ||
				    cudaMemsetAsync(d_Iref_odd, 0, work_real * sizeof(float), compute_stream) != cudaSuccess)
					return false;
			}

			for (int f0 = 0; f0 < n_frames; f0 += B)
			{
				const int cnt = std::min(B, n_frames - f0);
				cufftComplex *d_src_f = d_Fframes + static_cast<size_t>(f0) * work_comp;
				if (cfg.do_dose_weighting)
				{
					// Must preserve d_Fframes for Step 6 dose weighting
					if (cudaMemcpyAsync(d_Fbuf, d_src_f,
					                    static_cast<size_t>(cnt) * work_comp * sizeof(cufftComplex),
					                    cudaMemcpyDeviceToDevice, compute_stream) != cudaSuccess)
						return false;
					d_src_f = d_Fbuf;
				}
				if (!execWorkC2R(cnt, d_src_f, d_Ibuf[0]))
				{
					fail_reason = "Tier 1 noDW C2R failed";
					return false;
				}
				k_realSpaceInterpBatch<<<static_cast<unsigned int>((work_real + 255) / 256), 256, 0, compute_stream>>>(
					d_Ibuf[0], d_Iref,
					cfg.even_odd_split ? d_Iref_even : NULL,
					cfg.even_odd_split ? d_Iref_odd : NULL,
					has_poly ? d_poly : NULL,
					f0, cnt, nx, ny, 1);
			}

			if (!finalizeOutputImage(d_Iref, out.img_noDW, cfg.write_float16))
			{
				fail_reason = "Tier 1 finalizeOutputImage(noDW) failed";
				return false;
			}
			out.has_noDW = true;
			if (cfg.even_odd_split)
			{
				if (!finalizeOutputImage(d_Iref_even, out.img_even, cfg.write_float16) ||
				    !finalizeOutputImage(d_Iref_odd, out.img_odd, cfg.write_float16))
				{
					fail_reason = "Tier 1 finalizeOutputImage(even/odd) failed";
					return false;
				}
				out.has_even_odd = true;
			}
		}

		// Step 6: Dose weighting + DW output
		if (cfg.do_dose_weighting)
		{
			if (cudaMemcpyAsync(d_doses, cfg.doses.data(),
			                    static_cast<size_t>(n_frames) * sizeof(double),
			                    cudaMemcpyHostToDevice, compute_stream) != cudaSuccess)
				return false;
			double d0 = 0.0, dd = 0.0;
			const int is_unif = checkUniformDose(cfg.doses, d0, dd) ? 1 : 0;
			k_doseWeightInPlace<<<static_cast<unsigned int>((work_comp + 255) / 256), 256, 0, compute_stream>>>(
				d_Fframes, d_doses, n_frames, ny, nfx, cfg.dw_angpix, is_unif, d0, dd);

			if (cudaMemsetAsync(d_Iref, 0, work_real * sizeof(float), compute_stream) != cudaSuccess)
				return false;
			for (int f0 = 0; f0 < n_frames; f0 += B)
			{
				const int cnt = std::min(B, n_frames - f0);
				// Last use of d_Fframes: destructive C2R directly!
				if (!execWorkC2R(cnt, d_Fframes + static_cast<size_t>(f0) * work_comp, d_Ibuf[0]))
				{
					fail_reason = "Tier 1 DW C2R failed";
					return false;
				}
				k_realSpaceInterpBatch<<<static_cast<unsigned int>((work_real + 255) / 256), 256, 0, compute_stream>>>(
					d_Ibuf[0], d_Iref, NULL, NULL,
					has_poly ? d_poly : NULL,
					f0, cnt, nx, ny, 0);
			}
			if (!finalizeOutputImage(d_Iref, out.img_DW, cfg.write_float16))
			{
				fail_reason = "Tier 1 finalizeOutputImage(DW) failed";
				return false;
			}
			out.has_DW = true;
		}

		if (!syncPipeHostAndDevice(use_pipe))
			return false;

		out.tier_used = 1;
		return cudaGetLastError() == cudaSuccess;
	}

	// =========================================================================
	// Tier 2: 2-Pass / Chunked Streaming (~1.3-4.5 GiB; zero d_Fframes!)
	// =========================================================================
	bool executeTier2(
		const CudaMotionCorrConfig &cfg,
		const float * const *host_repaired_frames,
		const CudaMotionCorrFrameReader &frame_reader,
		const unsigned char *static_bad_mask,
		const CudaMotionCorrModelFitter &model_fitter,
		CudaMotionCorrResult &out,
		std::string &fail_reason)
	{
		const bool use_pipe = (cfg.gpu_pipe_mode > 0) && pipe_allocated;
		const bool use_batched_patches = use_pipe && !patch_batch_groups.empty();
		const int nfx = nx / 2 + 1;
		const size_t work_real = static_cast<size_t>(nx) * static_cast<size_t>(ny);
		const size_t work_comp = static_cast<size_t>(nfx) * static_cast<size_t>(ny);
		const double scaled_B = cfg.bfactor / (cfg.prescaling * cfg.prescaling);

		h2d_inflight[0] = h2d_inflight[1] = false;
		ibuf_inflight[0] = ibuf_inflight[1] = false;

		// Pass 1: GPU Isum + hot-pixel detection (ONLY when !skip_defect and not already host-repaired)
		int n_all_bad = 0;
		std::vector<uint8_t> h_pick_all;
		std::vector<float> h_gaus_all;
		if (host_repaired_frames == NULL && !cfg.skip_defect)
		{
			if (!runGpuPass1HotPixels(cfg, use_pipe, frame_reader, static_bad_mask, out, n_all_bad, h_pick_all, h_gaus_all))
			{
				fail_reason = "Tier 2 Pass 1 hot-pixel detection failed";
				return false;
			}
		}

		// Pass 2: Chunked H2D -> R2C -> extract low-pass (ccf_nfy, ccf_nfx) sub-cube + accumulate PS
		if (cfg.grouping_for_ps > 0)
		{
			if (cudaMemsetAsync(d_aux_real, 0, work_real * sizeof(float), compute_stream) != cudaSuccess)
				return false;
			if (cfg.grouping_for_ps > 1 && d_Fbuf2 != NULL)
			{
				if (cudaMemsetAsync(d_Fbuf2, 0, work_comp * sizeof(cufftComplex), compute_stream) != cudaSuccess)
					return false;
			}
		}

		const size_t g_ccf_plane = static_cast<size_t>(global_ccf.ccf_nfx) * static_cast<size_t>(global_ccf.ccf_nfy);
		int ps_in_group = 0;
		int batch_idx = 0;

		for (int f0 = 0; f0 < n_frames; f0 += B, batch_idx++)
		{
			const int cnt = std::min(B, n_frames - f0);
			const int ibuf_idx = ibufIdxFor(batch_idx, use_pipe);
			cufftComplex *d_Fwork = d_Fbuf;
			bool fwork_uses_ibuf = false;
			if (early_binning)
			{
				const size_t need_b = static_cast<size_t>(cnt) * work_comp * sizeof(cufftComplex);
				const size_t ibuf_b = static_cast<size_t>(B) * std::max(static_cast<size_t>(nx_raw) * ny_raw, work_real) * sizeof(float);
				if (need_b <= ibuf_b)
				{
					d_Fwork = reinterpret_cast<cufftComplex*>(d_Ibuf[ibuf_idx]);
					fwork_uses_ibuf = true;
				}
				else if (d_Fbuf2 != NULL)
				{
					d_Fwork = d_Fbuf2;
				}
				else
				{
					fail_reason = "Tier 2 early_binning scratch too small for tiny bin_factor";
					return false;
				}
			}

			if (!ingestBatchToFourier(cfg, f0, cnt, batch_idx, use_pipe, /*record_r2c_done_here=*/!fwork_uses_ibuf,
			                          host_repaired_frames, frame_reader,
			                          n_all_bad, h_pick_all, h_gaus_all, d_Fwork))
			{
				fail_reason = "Tier 2 Pass 2 ingestBatchToFourier failed";
				return false;
			}

			dim3 ge(static_cast<unsigned int>((g_ccf_plane + 255) / 256), cnt);
			k_extractCcfSubcube<<<ge, 256, 0, compute_stream>>>(
				d_Fwork, d_Fccf_pool + static_cast<size_t>(f0) * g_ccf_plane,
				ny, nfx, global_ccf.ccf_nfy, global_ccf.ccf_nfx, cnt);

			if (cfg.grouping_for_ps > 0)
			{
				if (cfg.grouping_for_ps == 1)
				{
					for (int b = 0; b < cnt; b++)
					{
						k_accumPsFromFrames<<<static_cast<unsigned int>((work_real + 255) / 256), 256, 0, compute_stream>>>(
							d_Fwork + static_cast<size_t>(b) * work_comp,
							d_aux_real, nx, ny, nfx, 1);
					}
				}
				else
				{
					for (int b = 0; b < cnt; b++)
					{
						k_addComplexInPlace<<<static_cast<unsigned int>((work_comp + 255) / 256), 256, 0, compute_stream>>>(
							d_Fwork + static_cast<size_t>(b) * work_comp, d_Fbuf2, work_comp);
						ps_in_group++;
						const bool is_last = (f0 + b == n_frames - 1);
						if (ps_in_group == cfg.grouping_for_ps || is_last)
						{
							k_accumPsFromFrames<<<static_cast<unsigned int>((work_real + 255) / 256), 256, 0, compute_stream>>>(
								d_Fbuf2, d_aux_real, nx, ny, nfx, 1);
							if (!is_last)
								cudaMemsetAsync(d_Fbuf2, 0, work_comp * sizeof(cufftComplex), compute_stream);
							ps_in_group = 0;
						}
					}
				}
			}

			if (use_pipe)
			{
				if (fwork_uses_ibuf && !markIbufComputeDone(ibuf_idx, true))
					return false;
			}
			else
			{
				if (cudaStreamSynchronize(compute_stream) != cudaSuccess)
					return false;
			}
		}

		if (cfg.grouping_for_ps > 0)
		{
			if (!finalizePowerSpectrumClean(out))
			{
				fail_reason = "Tier 2 power spectrum failed";
				return false;
			}
		}

		// Global alignment on d_Fccf_pool
		bool g_conv = false;
		if (!runAlignPatchGpu(
				d_Fccf_pool, n_frames, nx, ny, global_ccf,
				plan_ccf_g_B, plan_ccf_g_1, B_ccf_g,
				scaled_B, cfg.max_iter,
				out.global_xshifts, out.global_yshifts, out.global_iter_rmsds, g_conv))
		{
			fail_reason = "Tier 2 global alignPatch failed";
			return false;
		}

		// Precompute per-frame relative global shifts
		std::vector<double> all_rel_xy(static_cast<size_t>(n_frames) * 2, 0.0);
		for (int f = 1; f < n_frames; f++)
		{
			all_rel_xy[2 * f + 0] = -out.global_xshifts[f] / static_cast<double>(nx);
			all_rel_xy[2 * f + 1] = -out.global_yshifts[f] / static_cast<double>(ny);
		}

		// Helper for Tier 2: ingest [f0..f0+cnt-1] into d_Fbuf (with early_binning safely handled) and apply global shift.
		// Caller records r2c_done[ibuf_idx] AFTER its subsequent C2R + accum/interp on d_Ibuf[ibuf_idx]!
		auto ingestAndShiftToFbuf = [&](int f0, int cnt, int b_idx) -> bool {
			const int ibuf_idx = ibufIdxFor(b_idx, use_pipe);
			if (early_binning)
			{
				const size_t need_b = static_cast<size_t>(cnt) * work_comp * sizeof(cufftComplex);
				const size_t ibuf_b = static_cast<size_t>(B) * std::max(static_cast<size_t>(nx_raw) * ny_raw, work_real) * sizeof(float);
				if (need_b > ibuf_b) return false;
				cufftComplex *d_tmp = reinterpret_cast<cufftComplex*>(d_Ibuf[ibuf_idx]);
				if (!ingestBatchToFourier(cfg, f0, cnt, b_idx, use_pipe, /*record_r2c_done_here=*/false,
				                          host_repaired_frames, frame_reader,
				                          n_all_bad, h_pick_all, h_gaus_all, d_tmp))
					return false;
				if (cudaMemcpyAsync(d_Fbuf, d_tmp, need_b, cudaMemcpyDeviceToDevice, compute_stream) != cudaSuccess)
					return false;
			}
			else
			{
				if (!ingestBatchToFourier(cfg, f0, cnt, b_idx, use_pipe, /*record_r2c_done_here=*/false,
				                          host_repaired_frames, frame_reader,
				                          n_all_bad, h_pick_all, h_gaus_all, d_Fbuf))
					return false;
			}
			return applyFourierShiftRange(d_Fbuf, ny, nfx, all_rel_xy.data() + static_cast<size_t>(f0) * 2, cnt);
		};

		// Guard d_Ibuf[0] against any preceding compute_stream work (e.g. PS) before Pass 3/4 copy_stream writes
		if (use_pipe && !markIbufComputeDone(0, true))
			return false;

		// Pass 3: Local patch alignment (only if do_local)
		bool has_poly = false;
		double coeffX[18] = {0}, coeffY[18] = {0};
		if (cfg.do_local)
		{
			int pass3_batch = 0;
			for (int igroup = 0; igroup < cfg.n_groups; igroup++)
			{
				if (cudaMemsetAsync(d_aux_real, 0, work_real * sizeof(float), compute_stream) != cudaSuccess)
					return false;
				const int g0 = cfg.group_start[igroup];
				const int g_end = g0 + cfg.group_size[igroup];
				for (int f = g0; f < g_end; f += B, pass3_batch++)
				{
					const int cnt = std::min(B, g_end - f);
					const int ibuf_idx = ibufIdxFor(pass3_batch, use_pipe);
					if (!ingestAndShiftToFbuf(f, cnt, pass3_batch))
					{
						fail_reason = "Tier 2 Pass 3 ingest/shift failed";
						return false;
					}
					if (!execWorkC2R(cnt, d_Fbuf, d_Ibuf[ibuf_idx]))
					{
						fail_reason = "Tier 2 Pass 3 C2R failed";
						return false;
					}
					k_accumFrames<<<static_cast<unsigned int>((work_real + 255) / 256), 256, 0, compute_stream>>>(
						d_Ibuf[ibuf_idx], d_aux_real, work_real, cnt);
					if (use_pipe)
					{
						if (!markIbufComputeDone(ibuf_idx, true))
							return false;
					}
					else
					{
						if (cudaStreamSynchronize(compute_stream) != cudaSuccess)
							return false;
					}
				}
				if (!extractPatchesForGroup(igroup, use_batched_patches))
				{
					fail_reason = "Tier 2 Pass 3 extractPatchesForGroup failed";
					return false;
				}
			}
			if (!runAllPatchAlignments(cfg, model_fitter, has_poly, coeffX, coeffY))
			{
				fail_reason = "Tier 2 Pass 3 patch alignment failed";
				return false;
			}
		}

		// Pass 4: Final streaming pass (handles noDW, even/odd, and analytical DW in ONE pass!)
		const bool want_noDW = (!cfg.do_dose_weighting || cfg.save_noDW);
		const bool want_DW = cfg.do_dose_weighting;
		float *d_noDW_target = (want_noDW && want_DW) ? d_Iref_noDW : d_Iref;

		if (want_DW)
		{
			if (cudaMemsetAsync(d_Iref, 0, work_real * sizeof(float), compute_stream) != cudaSuccess)
				return false;
			if (cudaMemcpyAsync(d_doses, cfg.doses.data(),
			                    static_cast<size_t>(n_frames) * sizeof(double),
			                    cudaMemcpyHostToDevice, compute_stream) != cudaSuccess)
				return false;
		}
		if (want_noDW)
		{
			if (cudaMemsetAsync(d_noDW_target, 0, work_real * sizeof(float), compute_stream) != cudaSuccess)
				return false;
			if (cfg.even_odd_split)
			{
				if (cudaMemsetAsync(d_Iref_even, 0, work_real * sizeof(float), compute_stream) != cudaSuccess ||
				    cudaMemsetAsync(d_Iref_odd, 0, work_real * sizeof(float), compute_stream) != cudaSuccess)
					return false;
			}
		}

		double d0 = 0.0, dd = 0.0;
		const int is_unif = want_DW ? (checkUniformDose(cfg.doses, d0, dd) ? 1 : 0) : 0;

		int pass4_batch = 0;
		for (int f0 = 0; f0 < n_frames; f0 += B, pass4_batch++)
		{
			const int cnt = std::min(B, n_frames - f0);
			const int ibuf_idx = ibufIdxFor(pass4_batch, use_pipe);
			if (!ingestAndShiftToFbuf(f0, cnt, pass4_batch))
			{
				fail_reason = "Tier 2 Pass 4 ingest/shift failed";
				return false;
			}

			if (want_noDW)
			{
				cufftComplex *d_src_noDW = d_Fbuf;
				if (want_DW)
				{
					if (cudaMemcpyAsync(d_Fbuf2, d_Fbuf,
					                    static_cast<size_t>(cnt) * work_comp * sizeof(cufftComplex),
					                    cudaMemcpyDeviceToDevice, compute_stream) != cudaSuccess)
						return false;
					d_src_noDW = d_Fbuf2;
				}
				if (!execWorkC2R(cnt, d_src_noDW, d_Ibuf[ibuf_idx]))
				{
					fail_reason = "Tier 2 Pass 4 noDW C2R failed";
					return false;
				}
				k_realSpaceInterpBatch<<<static_cast<unsigned int>((work_real + 255) / 256), 256, 0, compute_stream>>>(
					d_Ibuf[ibuf_idx], d_noDW_target,
					cfg.even_odd_split ? d_Iref_even : NULL,
					cfg.even_odd_split ? d_Iref_odd : NULL,
					has_poly ? d_poly : NULL,
					f0, cnt, nx, ny, 1);
			}

			if (want_DW)
			{
				k_doseWeightBatchAnalytical<<<static_cast<unsigned int>((work_comp + 255) / 256), 256, 0, compute_stream>>>(
					d_Fbuf, d_doses, f0, cnt, n_frames, ny, nfx, cfg.dw_angpix, is_unif, d0, dd);
				if (!execWorkC2R(cnt, d_Fbuf, d_Ibuf[ibuf_idx]))
				{
					fail_reason = "Tier 2 Pass 4 DW C2R failed";
					return false;
				}
				k_realSpaceInterpBatch<<<static_cast<unsigned int>((work_real + 255) / 256), 256, 0, compute_stream>>>(
					d_Ibuf[ibuf_idx], d_Iref, NULL, NULL,
					has_poly ? d_poly : NULL,
					f0, cnt, nx, ny, 0);
			}

			if (use_pipe)
			{
				if (!markIbufComputeDone(ibuf_idx, true))
					return false;
			}
			else
			{
				if (cudaStreamSynchronize(compute_stream) != cudaSuccess)
					return false;
			}
		}

		if (want_noDW)
		{
			if (!finalizeOutputImage(d_noDW_target, out.img_noDW, cfg.write_float16))
			{
				fail_reason = "Tier 2 finalizeOutputImage(noDW) failed";
				return false;
			}
			out.has_noDW = true;
			if (cfg.even_odd_split)
			{
				if (!finalizeOutputImage(d_Iref_even, out.img_even, cfg.write_float16) ||
				    !finalizeOutputImage(d_Iref_odd, out.img_odd, cfg.write_float16))
				{
					fail_reason = "Tier 2 finalizeOutputImage(even/odd) failed";
					return false;
				}
				out.has_even_odd = true;
			}
		}

		if (want_DW)
		{
			if (!finalizeOutputImage(d_Iref, out.img_DW, cfg.write_float16))
			{
				fail_reason = "Tier 2 finalizeOutputImage(DW) failed";
				return false;
			}
			out.has_DW = true;
		}

		if (!syncPipeHostAndDevice(use_pipe))
			return false;

		out.tier_used = 2;
		return cudaGetLastError() == cudaSuccess;
	}
};

// ============================================================================
// Public CudaMotionCorrEngine Wrapper
// ============================================================================

CudaMotionCorrEngine::CudaMotionCorrEngine()
	: impl_(new Impl())
{
}

CudaMotionCorrEngine::~CudaMotionCorrEngine()
{
	if (impl_ != NULL)
	{
		impl_->releaseAll();
		delete impl_;
		impl_ = NULL;
	}
}

void CudaMotionCorrEngine::release()
{
	if (impl_ != NULL)
		impl_->releaseAll();
}

bool CudaMotionCorrEngine::execute(
	const CudaMotionCorrConfig &cfg,
	const float * const *host_repaired_frames,
	const CudaMotionCorrFrameReader &frame_reader,
	const unsigned char *static_bad_mask,
	const CudaMotionCorrModelFitter &model_fitter,
	CudaMotionCorrResult &out,
	std::string &fail_reason)
{
	out = CudaMotionCorrResult();
	fail_reason.clear();

	if (cfg.gpu_dev_id < 0 || cfg.nx_raw <= 0 || cfg.ny_raw <= 0 || cfg.n_frames <= 0 ||
	    cfg.nx <= 0 || cfg.ny <= 0 || (cfg.nx % 2) != 0 || (cfg.ny % 2) != 0)
	{
		fail_reason = "Invalid GPU MotionCorr configuration";
		return false;
	}

	if (!impl_->ensureContext(cfg, fail_reason))
		return false;

	ScopedCudaDeviceGuard dev_guard(true, cfg.gpu_dev_id);
	if (!dev_guard.ok())
	{
		fail_reason = "cudaSetDevice failed on execute";
		impl_->releaseAll();
		return false;
	}

	bool ok = false;
	if (impl_->tier == 1)
	{
		ok = impl_->executeTier1(cfg, host_repaired_frames, frame_reader,
		                         static_bad_mask, model_fitter, out, fail_reason);
	}
	else if (impl_->tier == 2)
	{
		ok = impl_->executeTier2(cfg, host_repaired_frames, frame_reader,
		                         static_bad_mask, model_fitter, out, fail_reason);
	}
	else
	{
		fail_reason = "Unknown GPU tier";
		ok = false;
	}

	if (!ok)
	{
		cudaGetLastError();
		impl_->releaseAll();
	}
	return ok;
}

#endif // _CUDA_ENABLED
