// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#ifndef DIFF2_FINE_2D_CUH_
#define DIFF2_FINE_2D_CUH_

/*
 * Wave F-B (Class2D E-Step Engine):
 *   - d10_2d: Runtime control & telemetry for 2D sparse coarse->fine candidates (RELION_D10_2D=0|1|2)
 *   - fine2d: Multi-class fused 2D register-tiled fine diff2 (fd2fine-2D) over layered2DTex,
 *             compact layered-2D coarse fallback for standalone D10-2D, and live =2 self-checks
 *             (RELION_FINE_2D=0|1|2, default 1).
 */

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)

#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <limits>
#include "src/acc/acc_ptr.h"
#include "src/acc/acc_projector.h"
#include "src/acc/cuda/cuda_kernels/cuda_device_utils.cuh"
#include "src/acc/cuda/cuda_kernels/diff2.cuh"

namespace d10_2d {

inline int mode()
{
	static const int m = []() {
		const char *e = std::getenv("RELION_D10_2D");
		if (e == nullptr || *e == '\0') return 1;
		int v = std::atoi(e);
		if (v < 0) v = 0;
		if (v > 2) v = 2;
		return v;
	}();
	return m;
}

inline bool enabled()  { return mode() != 0; }
inline bool checking() { return mode() == 2; }

struct Totals
{
	std::atomic<unsigned long long> checked{0}, mismatches{0};
	~Totals()
	{
		if (checking() && checked.load() > 0)
			std::fprintf(stderr, "D10_2D_CHECK %s checked=%llu mismatches=%llu\n",
					mismatches.load() ? "mismatch" : "ok",
					(unsigned long long)checked.load(),
					(unsigned long long)mismatches.load());
	}
};

inline Totals &totals() { static Totals t; return t; }

} // namespace d10_2d

namespace fine2d {

inline int mode()
{
	static const int m = []() {
		const char *e = std::getenv("RELION_FINE_2D");
		if (e == nullptr || *e == '\0') return 1;
		int v = std::atoi(e);
		if (v < 0) v = 0;
		if (v > 2) v = 2;
		return v;
	}();
	return m;
}

inline bool enabled()  { return mode() != 0; }
inline bool checking() { return mode() == 2; }

struct Totals
{
	std::atomic<unsigned long long> fd2_checked{0}, fd2_mismatches{0};
	std::atomic<unsigned long long> wavg_checked{0}, wavg_mismatches{0};
	~Totals()
	{
		if (checking() && (fd2_checked.load() > 0 || wavg_checked.load() > 0))
			std::fprintf(stderr, "FINE_2D_CHECK %s fd2_checked=%llu fd2_mismatches=%llu wavg_checked=%llu wavg_mismatches=%llu\n",
					(fd2_mismatches.load() || wavg_mismatches.load()) ? "mismatch" : "ok",
					(unsigned long long)fd2_checked.load(),
					(unsigned long long)fd2_mismatches.load(),
					(unsigned long long)wavg_checked.load(),
					(unsigned long long)wavg_mismatches.load());
	}
};

inline Totals &totals() { static Totals t; return t; }

// Per-thread double-buffered pinned H2D staging slab (eliminates per-particle/per-batch
// cudaHostAlloc / cudaFreeHost syscalls while keeping H2D transfers truly asynchronous).
struct PinnedStage
{
	static constexpr size_t kHalfBytes = 2ULL << 20; // 2 MiB per half -> 4 MiB total per thread
	uint8_t    *buf[2]   = {nullptr, nullptr};
	cudaEvent_t ev[2]    = {nullptr, nullptr};
	bool        evSet[2] = {false, false};
	int         cur      = 0;
	size_t      off      = 0;
	int         dev      = -1;

	void resetEvents(bool syncInflight)
	{
		if (ev[0] == nullptr && ev[1] == nullptr && !syncInflight)
		{
			evSet[0] = evSet[1] = false;
			return;
		}
		int prevDev = -1;
		cudaError_t err = cudaGetDevice(&prevDev);
		if (err == cudaErrorCudartUnloading)
		{
			ev[0] = ev[1] = nullptr;
			evSet[0] = evSet[1] = false;
			return;
		}
		const bool switched = (dev >= 0 && err == cudaSuccess && prevDev != dev);
		if (switched)
		{
			if (cudaSetDevice(dev) != cudaSuccess)
			{
				cudaGetLastError();
				ev[0] = ev[1] = nullptr;
				evSet[0] = evSet[1] = false;
				return;
			}
		}
		if (syncInflight && dev >= 0)
		{
			for (int i = 0; i < 2; i++)
				if (evSet[i] && ev[i] != nullptr)
					cudaEventSynchronize(ev[i]);
			if (off > 0)
				cudaDeviceSynchronize();
		}
		for (int i = 0; i < 2; i++)
		{
			if (ev[i] != nullptr)
			{
				cudaEventDestroy(ev[i]);
				ev[i] = nullptr;
			}
			evSet[i] = false;
		}
		if (switched)
			cudaSetDevice(prevDev);
	}

	~PinnedStage()
	{
		int tmpDev = 0;
		cudaError_t err = cudaGetDevice(&tmpDev);
		if (err == cudaErrorCudartUnloading)
			return;
		resetEvents(false);
		for (int i = 0; i < 2; i++)
		{
			if (buf[i] != nullptr)
			{
				cudaFreeHost(buf[i]);
				buf[i] = nullptr;
			}
		}
	}

	bool ensureInit()
	{
		int curDev = 0;
		if (cudaGetDevice(&curDev) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}
		if (dev != curDev)
		{
			resetEvents(dev >= 0);
			dev = curDev;
			cur = 0;
			off = 0;
		}
		if (buf[0] == nullptr)
		{
			if (cudaHostAlloc((void **)&buf[0], kHalfBytes, cudaHostAllocDefault) != cudaSuccess ||
			    cudaHostAlloc((void **)&buf[1], kHalfBytes, cudaHostAllocDefault) != cudaSuccess)
			{
				cudaGetLastError();
				if (buf[0]) { cudaFreeHost(buf[0]); buf[0] = nullptr; }
				if (buf[1]) { cudaFreeHost(buf[1]); buf[1] = nullptr; }
				return false;
			}
		}
		if (ev[0] == nullptr)
		{
			if (cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) != cudaSuccess ||
			    cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) != cudaSuccess)
			{
				cudaGetLastError();
				resetEvents(false);
				return false;
			}
		}
		return true;
	}

	bool upload(void *dstDev, const void *srcHost, size_t bytes, cudaStream_t stream)
	{
		if (bytes == 0) return true;
		const size_t aligned = (bytes + 63u) & ~((size_t)63u);
		if (aligned > kHalfBytes || !ensureInit())
		{
			// Fallback: pageable async copy (CUDA driver stages internally)
			return cudaMemcpyAsync(dstDev, srcHost, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
		}
		if (off + aligned > kHalfBytes)
		{
			// Close current half with an event and flip to the other half
			cudaEventRecord(ev[cur], stream);
			evSet[cur] = true;
			cur ^= 1;
			off = 0;
			if (evSet[cur])
			{
				cudaEventSynchronize(ev[cur]);
				evSet[cur] = false;
			}
		}
		uint8_t *slot = buf[cur] + off;
		off += aligned;
		std::memcpy(slot, srcHost, bytes);
		return cudaMemcpyAsync(dstDev, slot, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
	}
};

inline PinnedStage &tlsPinnedStage()
{
	static thread_local PinnedStage s;
	return s;
}

template <typename T>
inline bool uploadViaPinnedStage(AccPtr<T> &dst, const T *src, size_t count, cudaStream_t stream)
{
	if (count == 0) return true;
	if (dst.getSize() != count) dst.setSize(count);
	if (dst.getDevicePtr() == nullptr) dst.deviceAlloc();
	return tlsPinnedStage().upload((void *)(~dst), (const void *)src, count * sizeof(T), stream);
}

// Compact shift-map builder supporting up to 4096 fine translations (no 256 cap).
inline unsigned buildCompactShiftMap2D(
	const unsigned long *h_trans_idx,
	size_t total_weights,
	unsigned long translation_num,
	std::vector<uint16_t> &h_shift_ids,
	std::vector<uint16_t> &h_orig_to_compact)
{
	h_shift_ids.clear();
	if (h_trans_idx == nullptr || total_weights == 0 || translation_num == 0 || translation_num > 4096ul)
		return 0u;
	h_orig_to_compact.assign((size_t)translation_num, UINT16_MAX);
	h_shift_ids.reserve(std::min<size_t>((size_t)translation_num, 128u));
	for (size_t i = 0; i < total_weights; i++)
	{
		const unsigned long t = h_trans_idx[i];
		if (t >= translation_num)
			return 0u;
		if (h_orig_to_compact[t] == UINT16_MAX)
		{
			h_orig_to_compact[t] = (uint16_t)h_shift_ids.size();
			h_shift_ids.push_back((uint16_t)t);
		}
	}
	return (unsigned)h_shift_ids.size();
}

static constexpr int kMaxOG = 4;
static constexpr int kMaxTW = 8;

struct alignas(16) Fine2DTask
{
	int      iclass;
	uint16_t ng;
	uint16_t nt;
	float    e[kMaxOG][4];       // premultiplied (e0*pf, e1*pf, e3*pf, e4*pf)
	uint32_t out_base[kMaxOG];   // offset into FinePassWeights.weights
	uint16_t shift[kMaxTW];      // compact shift indices
};

static __global__ void fine2d_init_seed_kernel(float * __restrict__ dst, size_t n, float seed)
{
	for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
		dst[i] = seed;
}

#ifdef RELION_CUDA_FLOAT2_TEX
// Compact layered-2D coarse kernel writing directly into compact allWeights[(active_idx * O + o) * T + t]
// so D10-2D works cleanly even when A2-2D is disabled (RELION_A2_2D=0, RELION_D10_2D=1|2).
template<int block_sz, int eulers_per_block, int prefetch_fraction>
__global__ void cuda_kernel_diff2_coarse_2d_multiclass_compact(
	const XFLOAT * __restrict__ g_eulers,
	const XFLOAT * __restrict__ trans_x,
	const XFLOAT * __restrict__ trans_y,
	const XFLOAT * __restrict__ g_real,
	const XFLOAT * __restrict__ g_imag,
	cudaTextureObject_t texLayered,
	int imgX,
	int imgY,
	int mdlInitY,
	int maxR,
	int maxR2_padded,
	XFLOAT padding_factor,
	const XFLOAT * __restrict__ g_corr,
	XFLOAT * __restrict__ g_allWeights,
	const int * __restrict__ d_active_classes,
	int orientation_num,
	int translation_num,
	int image_size,
	XFLOAT half_highres_Xi2)
{
	const int tid = threadIdx.x;
	const int iclass = d_active_classes[blockIdx.y];
	const int euler_base = blockIdx.x * eulers_per_block;
	const int valid_eulers = min(eulers_per_block, orientation_num - euler_base);

	constexpr int PREFETCH_PIXELS = block_sz / prefetch_fraction;
	constexpr int REF_STRIDE =
		(eulers_per_block > 1 && (eulers_per_block % 2 == 0))
		? (eulers_per_block + 1) : eulers_per_block;

	__shared__ XFLOAT s_eulers[eulers_per_block * 4];
	if (tid < eulers_per_block * 4)
	{
		const int e = tid >> 2;
		const int comp = tid & 3;
		if (e < valid_eulers)
		{
			const int src_comp = (comp < 2) ? comp : (comp + 1);
			s_eulers[tid] = g_eulers[(size_t)(euler_base + e) * 9ULL + (size_t)src_comp] * padding_factor;
		}
		else
		{
			s_eulers[tid] = (XFLOAT)0.0;
		}
	}

	__shared__ XFLOAT s_ref_real[PREFETCH_PIXELS * REF_STRIDE];
	__shared__ XFLOAT s_ref_imag[PREFETCH_PIXELS * REF_STRIDE];
	__shared__ XFLOAT s_real[block_sz];
	__shared__ XFLOAT s_imag[block_sz];
	__shared__ XFLOAT s_corr[block_sz];
	__shared__ int16_t s_x[PREFETCH_PIXELS];
	__shared__ int16_t s_y[PREFETCH_PIXELS];

	XFLOAT diff2s[eulers_per_block];
#pragma unroll
	for (int e = 0; e < eulers_per_block; e++)
		diff2s[e] = (XFLOAT)0.0;

	const int t_idx = tid % translation_num;
	const int group_id = tid / translation_num;
	const int num_groups = block_sz / translation_num;
	const XFLOAT tx = trans_x[t_idx];
	const XFLOAT ty = trans_y[t_idx];
	const int p_local = tid / prefetch_fraction;
	const int p_lane  = tid % prefetch_fraction;
	const float mdlInitYf = (float)mdlInitY;

	for (int init_pixel = 0; init_pixel < image_size; init_pixel += PREFETCH_PIXELS)
	{
		__syncthreads();
		const int pix = init_pixel + p_local;
		if (pix < image_size)
		{
			int y = pix / imgX;
			int x = pix - y * imgX;
			if (y > maxR)
				y -= imgY;
			if (p_lane == 0)
			{
				s_x[p_local] = (int16_t)x;
				s_y[p_local] = (int16_t)y;
			}
			for (int i = p_lane; i < valid_eulers; i += prefetch_fraction)
			{
				XFLOAT xp = s_eulers[i * 4 + 0] * (XFLOAT)x + s_eulers[i * 4 + 1] * (XFLOAT)y;
				XFLOAT yp = s_eulers[i * 4 + 2] * (XFLOAT)x + s_eulers[i * 4 + 3] * (XFLOAT)y;
				int r2 = (int)(xp * xp + yp * yp);
				XFLOAT rr = (XFLOAT)0.0, ri = (XFLOAT)0.0;
				if (r2 <= maxR2_padded)
				{
					bool invers = (xp < (XFLOAT)0.0);
					if (invers) { xp = -xp; yp = -yp; }
					float2 v = ::tex2DLayered<float2>(texLayered, xp + 0.5f, yp - mdlInitYf + 0.5f, iclass);
					rr = v.x;
					ri = invers ? -v.y : v.y;
				}
				s_ref_real[REF_STRIDE * p_local + i] = rr;
				s_ref_imag[REF_STRIDE * p_local + i] = ri;
			}
		}
		const int block_offset = init_pixel % block_sz;
		if (block_offset == 0 && init_pixel + tid < image_size)
		{
			s_real[tid] = g_real[init_pixel + tid];
			s_imag[tid] = g_imag[init_pixel + tid];
			s_corr[tid] = g_corr[init_pixel + tid] * (XFLOAT)0.5;
		}
		__syncthreads();

		if (group_id < num_groups)
		{
			for (int i = group_id; i < PREFETCH_PIXELS; i += num_groups)
			{
				if ((init_pixel + i) >= image_size)
					break;
				const int x = (int)s_x[i];
				const int y = (int)s_y[i];
				const int s_idx = i + block_offset;
				const XFLOAT in_real = s_real[s_idx];
				const XFLOAT in_imag = s_imag[s_idx];
				const XFLOAT corr    = s_corr[s_idx];
				XFLOAT real, imag;
				translatePixel(x, y, tx, ty, in_real, in_imag, real, imag);
#pragma unroll
				for (int j = 0; j < eulers_per_block; j++)
				{
					if (j < valid_eulers)
					{
						XFLOAT diff_real = s_ref_real[REF_STRIDE * i + j] - real;
						XFLOAT diff_imag = s_ref_imag[REF_STRIDE * i + j] - imag;
						diff2s[j] += (diff_real * diff_real + diff_imag * diff_imag) * corr;
					}
				}
			}
		}
	}

	const size_t cls_base = (size_t)blockIdx.y * (size_t)orientation_num;
	if (num_groups == 1)
	{
		if (tid < translation_num)
		{
#pragma unroll
			for (int e = 0; e < eulers_per_block; e++)
			{
				if (e < valid_eulers)
				{
					g_allWeights[(cls_base + (size_t)(euler_base + e)) * (size_t)translation_num + (size_t)tid] =
						diff2s[e] + half_highres_Xi2;
				}
			}
		}
	}
	else
	{
		for (int e0 = 0; e0 < valid_eulers; e0 += 3)
		{
			__syncthreads();
			s_real[tid] = diff2s[e0];
			if (e0 + 1 < valid_eulers) s_imag[tid] = diff2s[e0 + 1];
			if (e0 + 2 < valid_eulers) s_corr[tid] = diff2s[e0 + 2];
			__syncthreads();
			for (int rem = num_groups; rem > 1; )
			{
				int half = (rem + 1) >> 1;
				int stride = half * translation_num;
				if (tid + stride < rem * translation_num)
				{
					s_real[tid] += s_real[tid + stride];
					if (e0 + 1 < valid_eulers) s_imag[tid] += s_imag[tid + stride];
					if (e0 + 2 < valid_eulers) s_corr[tid] += s_corr[tid + stride];
				}
				rem = half;
				__syncthreads();
			}
			if (tid < translation_num)
			{
				g_allWeights[(cls_base + (size_t)(euler_base + e0)) * (size_t)translation_num + (size_t)tid] =
					s_real[tid] + half_highres_Xi2;
				if (e0 + 1 < valid_eulers)
					g_allWeights[(cls_base + (size_t)(euler_base + e0 + 1)) * (size_t)translation_num + (size_t)tid] =
						s_imag[tid] + half_highres_Xi2;
				if (e0 + 2 < valid_eulers)
					g_allWeights[(cls_base + (size_t)(euler_base + e0 + 2)) * (size_t)translation_num + (size_t)tid] =
						s_corr[tid] + half_highres_Xi2;
			}
		}
	}
}

// Multi-class fused register-tiled 2D fine diff2 kernel reading layered2DTex.
// Grid: dim3(n_tasks, splitP), Block: 128 threads.
// ZERO __syncthreads() and ZERO shared-memory RMW in the pixel loop!
template<int OG, int TW, int BLOCK_SZ = 128>
__global__ void __launch_bounds__(BLOCK_SZ)
cuda_kernel_diff2_fine_2d_layered(
	cudaTextureObject_t texLayered,
	int maxR2_padded,
	float offY,
	const float2 * __restrict__ g_shifted,
	const float2 * __restrict__ g_pxy,
	const float * __restrict__ g_corr_half_act,
	float * __restrict__ g_diff2s,
	const Fine2DTask * __restrict__ d_tasks,
	unsigned act_n,
	float sum_init)
{
	constexpr int NWARPS = BLOCK_SZ / 32;
	__shared__ float s_e[OG][4];
	__shared__ uint32_t s_out_base[OG];
	__shared__ uint16_t s_shift[TW];
	__shared__ float s_red[NWARPS][OG * TW];

	const unsigned tid = threadIdx.x;
	const Fine2DTask &task = d_tasks[blockIdx.x];
	const int iclass = task.iclass;
	const int ng = (int)task.ng;
	const int nt = (int)task.nt;

	if ((int)tid < ng * 4)
	{
		const int o = (int)tid >> 2;
		const int k = (int)tid & 3;
		s_e[o][k] = task.e[o][k];
	}
	if ((int)tid < ng)
		s_out_base[tid] = task.out_base[tid];
	if ((int)tid < nt)
		s_shift[tid] = task.shift[tid];
	__syncthreads();

	const unsigned pix_per_split = (act_n + gridDim.y - 1u) / gridDim.y;
	const unsigned p_beg = blockIdx.y * pix_per_split;
	const unsigned p_end = min(act_n, p_beg + pix_per_split);

	float acc[OG][TW];
#pragma unroll
	for (int o = 0; o < OG; o++)
#pragma unroll
		for (int t = 0; t < TW; t++)
			acc[o][t] = 0.0f;

	for (unsigned ap = p_beg + tid; ap < p_end; ap += BLOCK_SZ)
	{
		const float2 xy = __ldg(&g_pxy[ap]);
		const float fx = xy.x;
		const float fy = xy.y;
		const float ch = __ldg(&g_corr_half_act[ap]);
		const float sc = (ch > 0.0f) ? sqrtf(ch) : 0.0f;

		float2 ref[OG];
#pragma unroll
		for (int o = 0; o < OG; o++)
		{
			if (o < ng)
			{
				const float xp = __fmaf_rn(s_e[o][0], fx, s_e[o][1] * fy);
				const float yp = __fmaf_rn(s_e[o][2], fx, s_e[o][3] * fy);
				const int r2 = (int)(xp * xp + yp * yp);
				float rr = 0.0f, ri = 0.0f;
				if (r2 <= maxR2_padded)
				{
					const float sgn = (xp < 0.0f) ? -1.0f : 1.0f;
					const float2 v = ::tex2DLayered<float2>(texLayered,
						__fmaf_rn(xp, sgn, 0.5f),
						__fmaf_rn(yp, sgn, offY),
						iclass);
					rr = v.x;
					ri = sgn * v.y;
				}
				ref[o] = make_float2(rr * sc, ri * sc);
			}
		}

#pragma unroll
		for (int t = 0; t < TW; t++)
		{
			if (t < nt)
			{
				const size_t s = (size_t)s_shift[t];
				const float2 sh = __ldg(&g_shifted[s * (size_t)act_n + (size_t)ap]);
				const float sr = sh.x * sc;
				const float si = sh.y * sc;
#pragma unroll
				for (int o = 0; o < OG; o++)
				{
					if (o < ng)
					{
						const float dr = ref[o].x - sr;
						const float di = ref[o].y - si;
						acc[o][t] = fmaf(dr, dr, acc[o][t]);
						acc[o][t] = fmaf(di, di, acc[o][t]);
					}
				}
			}
		}
	}

	const int lane = (int)(tid & 31u);
	const int warp = (int)(tid >> 5);
#pragma unroll
	for (int o = 0; o < OG; o++)
	{
		if (o < ng)
		{
#pragma unroll
			for (int t = 0; t < TW; t++)
			{
				if (t < nt)
				{
					float v = acc[o][t];
#pragma unroll
					for (int off = 16; off > 0; off >>= 1)
						v += __shfl_down_sync(0xffffffffu, v, off);
					if (lane == 0)
						s_red[warp][o * TW + t] = v;
				}
			}
		}
	}
	__syncthreads();

	const int total_out = ng * nt;
	if ((int)tid < total_out)
	{
		const int o = (int)tid / nt;
		const int t = (int)tid % nt;
		float sum = 0.0f;
#pragma unroll
		for (int w = 0; w < NWARPS; w++)
			sum += s_red[w][o * TW + t];
		const size_t out_idx = (size_t)s_out_base[o] + (size_t)t;
		if (gridDim.y == 1u)
			g_diff2s[out_idx] = sum_init + sum;
		else
			atomicAdd(&g_diff2s[out_idx], sum);
	}
}
#endif // RELION_CUDA_FLOAT2_TEX

// Single-class fallback register-tiled 2D fine diff2 kernel (when !layered2DValid, e.g., K == 1).
template<int OG, int TW, int BLOCK_SZ = 128>
__global__ void __launch_bounds__(BLOCK_SZ)
cuda_kernel_diff2_fine_2d_single(
	AccProjectorKernel projector,
	const float2 * __restrict__ g_shifted,
	const float2 * __restrict__ g_pxy,
	const float * __restrict__ g_corr_half_act,
	float * __restrict__ g_diff2s,
	const Fine2DTask * __restrict__ d_tasks,
	unsigned act_n,
	float sum_init)
{
	constexpr int NWARPS = BLOCK_SZ / 32;
	__shared__ float s_e[OG][4];
	__shared__ uint32_t s_out_base[OG];
	__shared__ uint16_t s_shift[TW];
	__shared__ float s_red[NWARPS][OG * TW];

	const unsigned tid = threadIdx.x;
	const Fine2DTask &task = d_tasks[blockIdx.x];
	const int ng = (int)task.ng;
	const int nt = (int)task.nt;

	if ((int)tid < ng * 4)
	{
		const int o = (int)tid >> 2;
		const int k = (int)tid & 3;
		s_e[o][k] = task.e[o][k];
	}
	if ((int)tid < ng)
		s_out_base[tid] = task.out_base[tid];
	if ((int)tid < nt)
		s_shift[tid] = task.shift[tid];
	__syncthreads();

	const unsigned pix_per_split = (act_n + gridDim.y - 1u) / gridDim.y;
	const unsigned p_beg = blockIdx.y * pix_per_split;
	const unsigned p_end = min(act_n, p_beg + pix_per_split);

	float acc[OG][TW];
#pragma unroll
	for (int o = 0; o < OG; o++)
#pragma unroll
		for (int t = 0; t < TW; t++)
			acc[o][t] = 0.0f;

	for (unsigned ap = p_beg + tid; ap < p_end; ap += BLOCK_SZ)
	{
		const float2 xy = __ldg(&g_pxy[ap]);
		const int ix = (int)xy.x;
		const int iy = (int)xy.y;
		const float ch = __ldg(&g_corr_half_act[ap]);
		const float sc = (ch > 0.0f) ? sqrtf(ch) : 0.0f;

		float2 ref[OG];
#pragma unroll
		for (int o = 0; o < OG; o++)
		{
			if (o < ng)
			{
				XFLOAT rr = 0.0f, ri = 0.0f;
				projector.project2Dmodel_premul(ix, iy, s_e[o][0], s_e[o][1], s_e[o][2], s_e[o][3], rr, ri);
				ref[o] = make_float2(rr * sc, ri * sc);
			}
		}

#pragma unroll
		for (int t = 0; t < TW; t++)
		{
			if (t < nt)
			{
				const size_t s = (size_t)s_shift[t];
				const float2 sh = __ldg(&g_shifted[s * (size_t)act_n + (size_t)ap]);
				const float sr = sh.x * sc;
				const float si = sh.y * sc;
#pragma unroll
				for (int o = 0; o < OG; o++)
				{
					if (o < ng)
					{
						const float dr = ref[o].x - sr;
						const float di = ref[o].y - si;
						acc[o][t] = fmaf(dr, dr, acc[o][t]);
						acc[o][t] = fmaf(di, di, acc[o][t]);
					}
				}
			}
		}
	}

	const int lane = (int)(tid & 31u);
	const int warp = (int)(tid >> 5);
#pragma unroll
	for (int o = 0; o < OG; o++)
	{
		if (o < ng)
		{
#pragma unroll
			for (int t = 0; t < TW; t++)
			{
				if (t < nt)
				{
					float v = acc[o][t];
#pragma unroll
					for (int off = 16; off > 0; off >>= 1)
						v += __shfl_down_sync(0xffffffffu, v, off);
					if (lane == 0)
						s_red[warp][o * TW + t] = v;
				}
			}
		}
	}
	__syncthreads();

	const int total_out = ng * nt;
	if ((int)tid < total_out)
	{
		const int o = (int)tid / nt;
		const int t = (int)tid % nt;
		float sum = 0.0f;
#pragma unroll
		for (int w = 0; w < NWARPS; w++)
			sum += s_red[w][o * TW + t];
		const size_t out_idx = (size_t)s_out_base[o] + (size_t)t;
		if (gridDim.y == 1u)
			g_diff2s[out_idx] = sum_init + sum;
		else
			atomicAdd(&g_diff2s[out_idx], sum);
	}
}

// Build grouped Fine2DTask list for a single class iclass and append to out_tasks.
// Packs up to OG=4 consecutive orientations sharing identical translation lists,
// splitting translation runs into chunks of <= TW=8 shifts.
inline bool appendClassTasks(
	int iclass,
	float pf,
	const XFLOAT *h_eulers,
	const unsigned long *h_rot_idx,
	const unsigned long *h_trans_idx,
	const unsigned long *h_job_idx,
	const unsigned long *h_job_num,
	size_t job_num_count,
	size_t firstPos,
	const std::vector<uint16_t> &h_orig_to_compact,
	unsigned long translation_num,
	std::vector<Fine2DTask> &out_tasks,
	uint16_t &max_nt_out)
{
	if (job_num_count == 0)
		return true;
	if (h_eulers == nullptr || h_rot_idx == nullptr || h_trans_idx == nullptr ||
	    h_job_idx == nullptr || h_job_num == nullptr)
		return false;

	struct Span { uint32_t rot; uint32_t w_start; uint32_t w_len; };
	std::vector<Span> spans;
	spans.reserve(job_num_count);
	for (size_t j = 0; j < job_num_count; j++)
	{
		const unsigned long cnt = h_job_num[j];
		if (cnt == 0) continue;
		const unsigned long w0 = h_job_idx[j];
		const unsigned long rot = h_rot_idx[w0];
		if (firstPos + w0 + cnt > (size_t)UINT32_MAX || rot > (unsigned long)UINT32_MAX)
			return false;
		if (!spans.empty() && spans.back().rot == (uint32_t)rot &&
		    (unsigned long)spans.back().w_start + (unsigned long)spans.back().w_len == w0)
		{
			spans.back().w_len += (uint32_t)cnt;
		}
		else
		{
			spans.push_back(Span{(uint32_t)rot, (uint32_t)w0, (uint32_t)cnt});
		}
	}

	size_t si = 0;
	while (si < spans.size())
	{
		const Span &lead = spans[si];
		uint16_t ng = 1;
		while (si + ng < spans.size() && ng < (uint16_t)kMaxOG)
		{
			const Span &cand = spans[si + ng];
			if (cand.w_len != lead.w_len)
				break;
			if (std::memcmp(h_trans_idx + lead.w_start,
			                h_trans_idx + cand.w_start,
			                (size_t)lead.w_len * sizeof(unsigned long)) != 0)
				break;
			ng++;
		}

		for (uint32_t t_off = 0; t_off < lead.w_len; t_off += (uint32_t)kMaxTW)
		{
			const uint16_t nt = (uint16_t)std::min<uint32_t>((uint32_t)kMaxTW, lead.w_len - t_off);
			Fine2DTask task{};
			task.iclass = iclass;
			task.ng = ng;
			task.nt = nt;
			for (uint16_t o = 0; o < ng; o++)
			{
				const Span &sp = spans[si + o];
				const XFLOAT *ep = h_eulers + (size_t)sp.rot * 9u;
				task.e[o][0] = (float)ep[0] * pf;
				task.e[o][1] = (float)ep[1] * pf;
				task.e[o][2] = (float)ep[3] * pf;
				task.e[o][3] = (float)ep[4] * pf;
				task.out_base[o] = (uint32_t)(firstPos + sp.w_start + t_off);
			}
			for (uint16_t t = 0; t < nt; t++)
			{
				const unsigned long orig_t = h_trans_idx[lead.w_start + t_off + t];
				if (orig_t >= translation_num || h_orig_to_compact[orig_t] == UINT16_MAX)
					return false;
				task.shift[t] = h_orig_to_compact[orig_t];
			}
			out_tasks.push_back(task);
			if (nt > max_nt_out) max_nt_out = nt;
		}
		si += ng;
	}
	return true;
}

#ifdef RELION_CUDA_FLOAT2_TEX
inline bool launchFusedLayered(
	cudaTextureObject_t texLayered,
	int maxR2_padded,
	int mdlInitY,
	const float2 *d_shifted_compact,
	const float2 *d_pxy,
	const float *d_corr_half_act,
	float *d_diff2s_all,
	size_t total_weights,
	const std::vector<Fine2DTask> &h_tasks,
	uint16_t max_nt,
	unsigned act_n,
	float sum_init,
	AccPtrFactory &ptrFactory,
	cudaStream_t stream)
{
	if (h_tasks.empty() || act_n == 0u)
		return true;
	const size_t n_tasks = h_tasks.size();
	AccPtr<Fine2DTask> d_tasks = ptrFactory.make<Fine2DTask>(n_tasks);
	if (!uploadViaPinnedStage(d_tasks, h_tasks.data(), n_tasks, stream))
		return false;

	unsigned splitP = 1u;
	if (n_tasks < 256u && act_n >= 1024u)
	{
		unsigned want = (unsigned)((256u + n_tasks - 1u) / n_tasks);
		unsigned max_by_pix = act_n / 256u;
		splitP = std::max(1u, std::min({want, max_by_pix, 8u}));
	}
	if (splitP > 1u && total_weights > 0)
	{
		const unsigned ig = (unsigned)std::min<size_t>((total_weights + 255u) / 256u, 65535u);
		fine2d_init_seed_kernel<<<ig, 256, 0, stream>>>(d_diff2s_all, total_weights, sum_init);
	}

	const dim3 grid((unsigned)n_tasks, splitP);
	const float offY = 0.5f - (float)mdlInitY;
	if (max_nt <= 4u)
		cuda_kernel_diff2_fine_2d_layered<4, 4, 128><<<grid, 128, 0, stream>>>(
			texLayered, maxR2_padded, offY,
			d_shifted_compact, d_pxy, d_corr_half_act,
			d_diff2s_all, ~d_tasks, act_n, sum_init);
	else
		cuda_kernel_diff2_fine_2d_layered<4, 8, 128><<<grid, 128, 0, stream>>>(
			texLayered, maxR2_padded, offY,
			d_shifted_compact, d_pxy, d_corr_half_act,
			d_diff2s_all, ~d_tasks, act_n, sum_init);
	return cudaGetLastError() == cudaSuccess;
}
#endif // RELION_CUDA_FLOAT2_TEX

inline bool launchSingleClass(
	AccProjectorKernel projector,
	const float2 *d_shifted_compact,
	const float2 *d_pxy,
	const float *d_corr_half_act,
	float *d_diff2s_all,
	size_t firstPos,
	size_t class_weights,
	const std::vector<Fine2DTask> &h_tasks,
	uint16_t max_nt,
	unsigned act_n,
	float sum_init,
	AccPtrFactory &ptrFactory,
	cudaStream_t stream)
{
	if (h_tasks.empty() || act_n == 0u)
		return true;
	const size_t n_tasks = h_tasks.size();
	AccPtr<Fine2DTask> d_tasks = ptrFactory.make<Fine2DTask>(n_tasks);
	if (!uploadViaPinnedStage(d_tasks, h_tasks.data(), n_tasks, stream))
		return false;

	unsigned splitP = 1u;
	if (n_tasks < 256u && act_n >= 1024u)
	{
		unsigned want = (unsigned)((256u + n_tasks - 1u) / n_tasks);
		unsigned max_by_pix = act_n / 256u;
		splitP = std::max(1u, std::min({want, max_by_pix, 8u}));
	}
	if (splitP > 1u && class_weights > 0)
	{
		const unsigned ig = (unsigned)std::min<size_t>((class_weights + 255u) / 256u, 65535u);
		fine2d_init_seed_kernel<<<ig, 256, 0, stream>>>(d_diff2s_all + firstPos, class_weights, sum_init);
	}

	const dim3 grid((unsigned)n_tasks, splitP);
	if (max_nt <= 4u)
		cuda_kernel_diff2_fine_2d_single<4, 4, 128><<<grid, 128, 0, stream>>>(
			projector, d_shifted_compact, d_pxy, d_corr_half_act,
			d_diff2s_all, ~d_tasks, act_n, sum_init);
	else
		cuda_kernel_diff2_fine_2d_single<4, 8, 128><<<grid, 128, 0, stream>>>(
			projector, d_shifted_compact, d_pxy, d_corr_half_act,
			d_diff2s_all, ~d_tasks, act_n, sum_init);
	return cudaGetLastError() == cudaSuccess;
}

// ---------------------------------------------------------------------------
// Multi-Class Fused 2D Weighted Averaging (wavg_2d_multi) over layered2DTex
// Replaces K tiny per-class wavg_tiled_grp launches (47 KiB smem -> low occupancy)
// with a single unified multi-class pixel-tiled launch (4 KiB smem -> full occupancy)
// reading layered2DTex + i86tab pre-shifted Fourier images.
// ---------------------------------------------------------------------------

#ifdef RELION_CUDA_FLOAT2_TEX
static constexpr unsigned kWavgThreads     = 128;
static constexpr unsigned kWavgTileOrients = 4;
static constexpr int      kWavgMaxSigSmem  = 512;

struct Wavg2DClassDesc
{
	const XFLOAT *g_eulers;
	const XFLOAT *g_weights;
	XFLOAT       *g_wdiff2s_AA;
	XFLOAT       *g_wdiff2s_XA;
	int           iclass;
	unsigned      ori_num;
	int           max_r2_pad;
	int           mdl_inity;
	XFLOAT        padding_factor;
};

struct Wavg2DTileDesc
{
	int      class_idx;
	unsigned o_beg;
	unsigned o_end;
};

template <bool REFCTF, bool DO_SCALE, int TAB>
__global__ void __launch_bounds__(kWavgThreads)
cuda_kernel_wavg_2d_multi(
	const Wavg2DClassDesc * __restrict__ d_classes,
	const Wavg2DTileDesc  * __restrict__ d_tiles,
	cudaTextureObject_t texLayered,
	const XFLOAT * __restrict__ g_img_real,
	const XFLOAT * __restrict__ g_img_imag,
	const XFLOAT * __restrict__ g_trans_x,
	const XFLOAT * __restrict__ g_trans_y,
	const XFLOAT * __restrict__ g_ctfs,
	const float2 * __restrict__ g_tab,
	const unsigned * __restrict__ g_act,
	unsigned n_slots,
	unsigned image_size,
	int imgX,
	int imgY,
	int maxR,
	unsigned long translation_num,
	XFLOAT inv_weight_norm,
	XFLOAT significant_weight,
	XFLOAT part_scale,
	XFLOAT *g_wdiff2s_parts)
{
	__shared__ float2 s_pwt[kWavgMaxSigSmem];
	__shared__ XFLOAT s_eul[4];
	__shared__ int    s_nsig;
	__shared__ XFLOAT s_sum_w;

	const unsigned tid = threadIdx.x;
	const Wavg2DTileDesc  tile = d_tiles[blockIdx.x];
	const Wavg2DClassDesc cls  = d_classes[tile.class_idx];

	const unsigned slot = blockIdx.y * kWavgThreads + tid;
	const bool pix_active = (slot < n_slots);
	unsigned pixel = 0;
	int x = 0, y = 0;
	XFLOAT ref_scale = 0.0f;
	XFLOAT img_real = 0.0f, img_imag = 0.0f;

	if (pix_active)
	{
		pixel = (g_act != nullptr) ? __ldg(&g_act[slot]) : slot;
		x = (int)(pixel % (unsigned)imgX);
		y = (int)(pixel / (unsigned)imgX);
		if (y > maxR)
		{
			if (y >= imgY - maxR)
				y -= imgY;
			else
				x = maxR;
		}
		ref_scale = REFCTF ? __ldg(&g_ctfs[pixel]) : part_scale;
		if (TAB == 0)
		{
			img_real = __ldg(&g_img_real[pixel]);
			img_imag = __ldg(&g_img_imag[pixel]);
		}
	}

	const float offY = 0.5f - (float)cls.mdl_inity;
	XFLOAT wdiff2_tot = 0.0f;
	XFLOAT aa_tot     = 0.0f;
	XFLOAT xa_tot     = 0.0f;

	for (unsigned o = tile.o_beg; o < tile.o_end; o++)
	{
		if (tid == 0)
		{
			s_eul[0] = cls.g_eulers[(size_t)o * 9 + 0] * cls.padding_factor;
			s_eul[1] = cls.g_eulers[(size_t)o * 9 + 1] * cls.padding_factor;
			s_eul[2] = cls.g_eulers[(size_t)o * 9 + 3] * cls.padding_factor;
			s_eul[3] = cls.g_eulers[(size_t)o * 9 + 4] * cls.padding_factor;
		}
		if (tid < 32)
		{
			int base = 0;
			XFLOAT lsum = 0.0f;
			const XFLOAT *w_row = cls.g_weights + (size_t)o * translation_num;
			for (unsigned long t0 = 0; t0 < translation_num; t0 += 32)
			{
				const unsigned long it = t0 + tid;
				XFLOAT w = 0.0f;
				bool sig = false;
				if (it < translation_num)
				{
					w = __ldg(&w_row[it]);
					sig = (w >= significant_weight);
				}
				const unsigned mask = __ballot_sync(0xffffffffu, sig);
				if (sig)
				{
					const XFLOAT wn = w * inv_weight_norm;
					lsum += wn;
					const int pos = base + __popc(mask & ((1u << tid) - 1u));
					if (pos < kWavgMaxSigSmem)
						s_pwt[pos] = make_float2(wn, __uint_as_float((unsigned)it));
				}
				base += __popc(mask);
			}
#pragma unroll
			for (int off = 16; off > 0; off >>= 1)
				lsum += __shfl_down_sync(0xffffffffu, lsum, off);
			if (tid == 0)
			{
				s_nsig  = base;
				s_sum_w = lsum;
			}
		}
		__syncthreads();

		const int nsig = s_nsig;
		const XFLOAT sum_w = s_sum_w;

		if (nsig > 0 && pix_active)
		{
			const XFLOAT xp = s_eul[0] * (XFLOAT)x + s_eul[1] * (XFLOAT)y;
			const XFLOAT yp = s_eul[2] * (XFLOAT)x + s_eul[3] * (XFLOAT)y;
			const int r2 = (int)(xp * xp + yp * yp);
			XFLOAT rr = 0.0f, ri = 0.0f;
			if (r2 <= cls.max_r2_pad)
			{
				const float sgn = (xp < 0.0f) ? -1.0f : 1.0f;
				const float2 v = ::tex2DLayered<float2>(texLayered,
					__fmaf_rn(xp, sgn, 0.5f),
					__fmaf_rn(yp, sgn, offY),
					cls.iclass);
				rr = v.x * ref_scale;
				ri = (sgn * v.y) * ref_scale;
			}

			if (nsig <= kWavgMaxSigSmem)
			{
				int k = 0;
				if (TAB == 1)
				{
					for (; k + 4 <= nsig; k += 4)
					{
						const float2 e0 = s_pwt[k + 0], e1 = s_pwt[k + 1], e2 = s_pwt[k + 2], e3 = s_pwt[k + 3];
						const float2 v0 = g_tab[(size_t)__float_as_uint(e0.y) * image_size + pixel];
						const float2 v1 = g_tab[(size_t)__float_as_uint(e1.y) * image_size + pixel];
						const float2 v2 = g_tab[(size_t)__float_as_uint(e2.y) * image_size + pixel];
						const float2 v3 = g_tab[(size_t)__float_as_uint(e3.y) * image_size + pixel];
						const XFLOAT d0r = rr - v0.x, d0i = ri - v0.y;
						const XFLOAT d1r = rr - v1.x, d1i = ri - v1.y;
						const XFLOAT d2r = rr - v2.x, d2i = ri - v2.y;
						const XFLOAT d3r = rr - v3.x, d3i = ri - v3.y;
						wdiff2_tot = fmaf(e0.x, d0r * d0r + d0i * d0i,
							fmaf(e1.x, d1r * d1r + d1i * d1i,
							fmaf(e2.x, d2r * d2r + d2i * d2i,
							fmaf(e3.x, d3r * d3r + d3i * d3i, wdiff2_tot))));
						if (DO_SCALE)
						{
							xa_tot = fmaf(e0.x, rr * v0.x + ri * v0.y,
								fmaf(e1.x, rr * v1.x + ri * v1.y,
								fmaf(e2.x, rr * v2.x + ri * v2.y,
								fmaf(e3.x, rr * v3.x + ri * v3.y, xa_tot))));
						}
					}
				}
				for (; k < nsig; k++)
				{
					const float2 ek = s_pwt[k];
					const unsigned it = __float_as_uint(ek.y);
					XFLOAT tr, ti;
					if (TAB == 1)
					{
						const float2 v = g_tab[(size_t)it * image_size + pixel];
						tr = v.x;
						ti = v.y;
					}
					else
					{
						translatePixel(x, y, __ldg(&g_trans_x[it]), __ldg(&g_trans_y[it]), img_real, img_imag, tr, ti);
					}
					const XFLOAT dr = rr - tr, di = ri - ti;
					wdiff2_tot = fmaf(ek.x, dr * dr + di * di, wdiff2_tot);
					if (DO_SCALE)
						xa_tot = fmaf(ek.x, rr * tr + ri * ti, xa_tot);
				}
			}
			else
			{
				const XFLOAT *w_row = cls.g_weights + (size_t)o * translation_num;
				for (unsigned long it = 0; it < translation_num; it++)
				{
					const XFLOAT w = __ldg(&w_row[it]);
					if (w >= significant_weight)
					{
						const XFLOAT wn = w * inv_weight_norm;
						XFLOAT tr, ti;
						if (TAB == 1)
						{
							const float2 v = g_tab[(size_t)it * image_size + pixel];
							tr = v.x;
							ti = v.y;
						}
						else
						{
							translatePixel(x, y, __ldg(&g_trans_x[it]), __ldg(&g_trans_y[it]), img_real, img_imag, tr, ti);
						}
						const XFLOAT dr = rr - tr, di = ri - ti;
						wdiff2_tot = fmaf(wn, dr * dr + di * di, wdiff2_tot);
						if (DO_SCALE)
							xa_tot = fmaf(wn, rr * tr + ri * ti, xa_tot);
					}
				}
			}
			if (DO_SCALE)
				aa_tot = fmaf(sum_w, rr * rr + ri * ri, aa_tot);
		}
		__syncthreads();
	}

	if (pix_active)
	{
		if (wdiff2_tot != 0.0f)
			cuda_atomic_add(&g_wdiff2s_parts[pixel], wdiff2_tot);
		if (DO_SCALE)
		{
			if (aa_tot != 0.0f)
				cuda_atomic_add(&cls.g_wdiff2s_AA[pixel], aa_tot);
			if (xa_tot != 0.0f)
				cuda_atomic_add(&cls.g_wdiff2s_XA[pixel], xa_tot);
		}
	}
}

inline bool launchWavgMultiClass(
	const std::vector<Wavg2DClassDesc> &h_classes,
	cudaTextureObject_t texLayered,
	const XFLOAT *d_img_real,
	const XFLOAT *d_img_imag,
	const XFLOAT *d_trans_x,
	const XFLOAT *d_trans_y,
	const XFLOAT *d_ctfs,
	const float2 *d_tab,
	const unsigned *d_act,
	unsigned n_slots,
	unsigned image_size,
	int imgX,
	int imgY,
	int maxR,
	unsigned long translation_num,
	XFLOAT weight_norm,
	XFLOAT significant_weight,
	XFLOAT part_scale,
	bool refs_are_ctf_corrected,
	bool do_scale,
	XFLOAT *d_wdiff2s_parts,
	AccPtrFactory &ptrFactory,
	cudaStream_t stream)
{
	if (h_classes.empty() || n_slots == 0u || image_size == 0u)
		return true;

	std::vector<Wavg2DTileDesc> h_tiles;
	h_tiles.reserve(h_classes.size() * 2u);
	for (size_t ci = 0; ci < h_classes.size(); ci++)
	{
		const unsigned onum = h_classes[ci].ori_num;
		for (unsigned o0 = 0; o0 < onum; o0 += kWavgTileOrients)
			h_tiles.push_back(Wavg2DTileDesc{(int)ci, o0, std::min(onum, o0 + kWavgTileOrients)});
	}
	if (h_tiles.empty())
		return true;

	AccPtr<Wavg2DClassDesc> d_classes = ptrFactory.make<Wavg2DClassDesc>(h_classes.size());
	AccPtr<Wavg2DTileDesc>  d_tiles   = ptrFactory.make<Wavg2DTileDesc>(h_tiles.size());
	if (!uploadViaPinnedStage(d_classes, h_classes.data(), h_classes.size(), stream) ||
	    !uploadViaPinnedStage(d_tiles, h_tiles.data(), h_tiles.size(), stream))
		return false;

	const unsigned npxb = (n_slots + kWavgThreads - 1u) / kWavgThreads;
	if (npxb > 65535u)
		return false;
	const dim3 grid((unsigned)h_tiles.size(), npxb);
	const XFLOAT inv_wn = (XFLOAT)1.0 / weight_norm;
	const bool use_tab = (d_tab != nullptr);

#define WAVG_2D_MULTI_LAUNCH(R, S, T) \
	cuda_kernel_wavg_2d_multi<R, S, T><<<grid, kWavgThreads, 0, stream>>>( \
		~d_classes, ~d_tiles, texLayered, d_img_real, d_img_imag, d_trans_x, d_trans_y, \
		d_ctfs, d_tab, d_act, n_slots, image_size, imgX, imgY, maxR, translation_num, \
		inv_wn, significant_weight, part_scale, d_wdiff2s_parts)

	if (refs_are_ctf_corrected)
	{
		if (do_scale) { if (use_tab) WAVG_2D_MULTI_LAUNCH(true, true, 1);  else WAVG_2D_MULTI_LAUNCH(true, true, 0); }
		else          { if (use_tab) WAVG_2D_MULTI_LAUNCH(true, false, 1); else WAVG_2D_MULTI_LAUNCH(true, false, 0); }
	}
	else
	{
		if (do_scale) { if (use_tab) WAVG_2D_MULTI_LAUNCH(false, true, 1);  else WAVG_2D_MULTI_LAUNCH(false, true, 0); }
		else          { if (use_tab) WAVG_2D_MULTI_LAUNCH(false, false, 1); else WAVG_2D_MULTI_LAUNCH(false, false, 0); }
	}
#undef WAVG_2D_MULTI_LAUNCH
	return cudaGetLastError() == cudaSuccess;
}
#endif // RELION_CUDA_FLOAT2_TEX

} // namespace fine2d

#endif // _CUDA_ENABLED && !ACC_DOUBLE_PRECISION
#endif // DIFF2_FINE_2D_CUH_
