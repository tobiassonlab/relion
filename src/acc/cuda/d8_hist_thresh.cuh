// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from ideas in moritztng/tt-cryo (Moritz Thüning & contributors, GPL-2.0/MIT)
// Implemented and modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef D8_HIST_THRESH_CUH_
#define D8_HIST_THRESH_CUH_

/*
 * Wave 14C (D8): Single-pass GPU IEEE-754 top-bit histogram thresholding + fused ArgMax.
 * Concept adapted from moritztng/tt-cryo (relion5-fine-sort-fast.patch, relion5-cand-sig-fast.patch, GPL-2.0)
 * and engineered for NVIDIA CUDA (sm_75..sm_120) to replace:
 *   SelectIf + CUB::DeviceRadixSort + CUB::DeviceScan::InclusiveSum + extractThresholdAndSumOnDevice + getArgMaxOnDevice
 * with zero filtered/sorted/cumulative_sum allocations and exact FP64 cumulative sums.
 *
 * Runtime controls:
 *   RELION_D8_HIST_THRESH = 1 (default): enable GPU histogram thresholding (FP32 ACC)
 *                         = 0          : disable (use stock CUB sort + scan)
 *                         = 2          : enable + self-check against CUB sort + scan
 */

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <limits>
#include <string>
#include "src/acc/acc_ptr.h"
#include "src/acc/cuda/cuda_settings.h"

namespace d8hist {

inline int mode()
{
	static const int m = []() {
		const char *e = std::getenv("RELION_D8_HIST_THRESH");
		return (e && *e) ? std::atoi(e) : 1;
	}();
	return m;
}

// SPA-2 runtime toggle for device-chained single-particle d10/d8:
//   RELION_D10_CHAIN = 0 : legacy unchained multi-sync path (forced under RELION_STOCK_PARITY=1)
//                    = 1 : device-chained 2-sync d10 / 1-sync d8 with maxb-tie fast-exit (default)
//                    = 2 : chained path + live bit-for-bit verification against legacy unchained path
inline int chainMode()
{
	static const int m = []() {
		const char *sp = std::getenv("RELION_STOCK_PARITY");
		if (sp != nullptr && sp[0] != '\0' && std::atoi(sp) != 0)
			return 0;
		const char *e = std::getenv("RELION_D10_CHAIN");
		if (e == nullptr || e[0] == '\0')
			return 1;
		int v = std::atoi(e);
		if (v < 0) v = 0;
		if (v > 2) v = 2;
		return v;
	}();
	return m;
}

constexpr int kBins1 = 2048;
constexpr int kBinsSub = 1024;
constexpr int kMaxBlocks = 128;
constexpr int kThreads = 256;

struct D8Pass1Global
{
	uint32_t cnt[kBins1];
	double   sum[kBins1];
	uint32_t minb[kBins1];
	uint32_t zcnt;
	uint32_t nonfinite;
	uint32_t nblocks;
	uint32_t pad;
	float    blk_maxv[kMaxBlocks];
	uint64_t blk_maxi[kMaxBlocks];
};

struct D8SubGlobal
{
	uint32_t cnt[kBinsSub];
	double   sum[kBinsSub];
	uint32_t minb[kBinsSub];
};

struct D8MinGlobal
{
	float    minv;
	uint32_t nonfinite;
};

struct D8Pass1ChainedGlobal
{
	uint32_t cnt[kBins1];
	double   sum[kBins1];
	uint32_t minb[kBins1];
	uint32_t maxb[kBins1];
	uint32_t zcnt;
	uint32_t nonfinite;
	uint32_t nblocks;
	uint32_t pad;
	float    blk_maxv[kMaxBlocks];
	uint64_t blk_maxi[kMaxBlocks];
};

struct D8SubChainedGlobal
{
	uint32_t cnt[kBinsSub];
	double   sum[kBinsSub];
	uint32_t minb[kBinsSub];
	uint32_t maxb[kBinsSub];
};

struct D8DeviceState
{
	uint32_t ok;
	uint32_t done;
	uint32_t need_sub;
	uint32_t rank_mode;
	uint32_t filter_gt_zero;
	uint32_t prefix_mask;
	uint32_t prefix_val;
	uint32_t final_bits;
	uint32_t zcnt;
	uint32_t pad;
	uint64_t n;
	uint64_t filtered_size;
	uint64_t cum_cnt;
	uint64_t min_idx_cap;
	uint64_t threshold_idx;
	uint64_t nr_significant;
	uint64_t max_idx;
	double   sum_weight;
	double   cum_sum;
	double   target;
	float    significant_weight;
	float    max_val;
};

struct D8Result
{
	bool   ok;
	size_t filtered_size;
	size_t zero_count;
	size_t threshold_idx;
	size_t nr_significant;
	double sum_weight;
	float  significant_weight;
	float  max_val;
	size_t max_idx;
};

struct D8ThreadScratch
{
	D8Pass1Global *h_p1 = nullptr;
	D8SubGlobal   *h_sub = nullptr;
	D8MinGlobal   *h_min = nullptr;
	D8DeviceState *h_state = nullptr;
	int dev = -1;

	void ensure(int cur_dev)
	{
		if (h_p1 != nullptr && dev == cur_dev)
			return;
		release();
		dev = cur_dev;
		if (cudaHostAlloc((void **)&h_p1, sizeof(D8Pass1Global), cudaHostAllocDefault) != cudaSuccess)
			h_p1 = nullptr;
		if (cudaHostAlloc((void **)&h_sub, sizeof(D8SubGlobal), cudaHostAllocDefault) != cudaSuccess)
			h_sub = nullptr;
		if (cudaHostAlloc((void **)&h_min, sizeof(D8MinGlobal), cudaHostAllocDefault) != cudaSuccess)
			h_min = nullptr;
		if (cudaHostAlloc((void **)&h_state, sizeof(D8DeviceState), cudaHostAllocDefault) != cudaSuccess)
			h_state = nullptr;
		if (!h_p1 || !h_sub || !h_min || !h_state)
		{
			cudaGetLastError();
			release();
		}
	}

	void release()
	{
		if (h_p1 || h_sub || h_min || h_state)
		{
			int prev_dev = -1;
			cudaError_t derr = cudaGetDevice(&prev_dev);
			if (derr != cudaErrorCudartUnloading)
			{
				if (dev >= 0 && dev != prev_dev) cudaSetDevice(dev);
				if (h_p1)    cudaFreeHost(h_p1);
				if (h_sub)   cudaFreeHost(h_sub);
				if (h_min)   cudaFreeHost(h_min);
				if (h_state) cudaFreeHost(h_state);
				if (dev >= 0 && prev_dev >= 0 && dev != prev_dev) cudaSetDevice(prev_dev);
			}
			h_p1 = nullptr; h_sub = nullptr; h_min = nullptr; h_state = nullptr;
		}
		dev = -1;
	}

	~D8ThreadScratch() { release(); }
};

inline D8ThreadScratch &tlsScratch()
{
	static thread_local D8ThreadScratch s;
	return s;
}

static __global__ void d8_init_pass1_kernel(D8Pass1Global *g, uint32_t nblocks)
{
	const int tid = threadIdx.x;
	for (int b = tid; b < kBins1; b += blockDim.x)
	{
		g->cnt[b] = 0u;
		g->sum[b] = 0.0;
		g->minb[b] = 0xFFFFFFFFu;
	}
	if (tid == 0)
	{
		g->zcnt = 0u;
		g->nonfinite = 0u;
		g->nblocks = nblocks;
		g->pad = 0u;
	}
	if (tid < kMaxBlocks)
	{
		g->blk_maxv[tid] = -INFINITY;
		g->blk_maxi[tid] = 0ULL;
	}
}

static __global__ void d8_init_sub_kernel(D8SubGlobal *g)
{
	for (int b = threadIdx.x; b < kBinsSub; b += blockDim.x)
	{
		g->cnt[b] = 0u;
		g->sum[b] = 0.0;
		g->minb[b] = 0xFFFFFFFFu;
	}
}

static __global__ void __launch_bounds__(kThreads)
d8_pass1_kernel(const float * __restrict__ weights, size_t n, D8Pass1Global *g)
{
	__shared__ uint32_t s_cnt[kBins1];
	__shared__ double   s_sum[kBins1];
	__shared__ uint32_t s_minb[kBins1];
	__shared__ uint32_t s_zcnt;
	__shared__ uint32_t s_nonfinite;
	__shared__ float    s_wmaxv[kThreads / 32];
	__shared__ uint64_t s_wmaxi[kThreads / 32];

	const int tid = threadIdx.x;
	for (int b = tid; b < kBins1; b += kThreads)
	{
		s_cnt[b] = 0u;
		s_sum[b] = 0.0;
		s_minb[b] = 0xFFFFFFFFu;
	}
	if (tid == 0)
	{
		s_zcnt = 0u;
		s_nonfinite = 0u;
	}
	__syncthreads();

	float best_v = -INFINITY;
	uint64_t best_i = 0ULL;
	uint32_t local_z = 0u;
	uint32_t local_nf = 0u;

	// Thread-local run-length coalescing avoids shared-mem atomic contention on flat iter-1 weights
	uint32_t prev_bin = 0xFFFFFFFFu;
	uint32_t run_c = 0u;
	double   run_s = 0.0;
	uint32_t run_minb = 0xFFFFFFFFu;

	const size_t stride = (size_t)gridDim.x * (size_t)kThreads;
	for (size_t i = (size_t)blockIdx.x * (size_t)kThreads + (size_t)tid; i < n; i += stride)
	{
		const float w = weights[i];
		if (!isfinite(w) || w < 0.0f)
		{
			local_nf = 1u;
			continue;
		}
		if (w > best_v || (w == best_v && (uint64_t)i < best_i))
		{
			best_v = w;
			best_i = (uint64_t)i;
		}
		if (w > 0.0f)
		{
			const uint32_t bits = __float_as_uint(w);
			const uint32_t bin = bits >> 20;
			if (bin == prev_bin)
			{
				run_c++;
				run_s += (double)w;
				if (bits < run_minb) run_minb = bits;
			}
			else
			{
				if (run_c > 0u)
				{
					atomicAdd(&s_cnt[prev_bin], run_c);
					atomicAdd(&s_sum[prev_bin], run_s);
					atomicMin(&s_minb[prev_bin], run_minb);
				}
				prev_bin = bin;
				run_c = 1u;
				run_s = (double)w;
				run_minb = bits;
			}
		}
		else
		{
			local_z++;
		}
	}
	if (run_c > 0u)
	{
		atomicAdd(&s_cnt[prev_bin], run_c);
		atomicAdd(&s_sum[prev_bin], run_s);
		atomicMin(&s_minb[prev_bin], run_minb);
	}
	if (local_z > 0u) atomicAdd(&s_zcnt, local_z);
	if (local_nf > 0u) atomicOr(&s_nonfinite, 1u);

	// Warp & block ArgMax reduction (lowest-index tie-break)
	const int lane = tid & 31;
	const int warp = tid >> 5;
	for (int off = 16; off > 0; off >>= 1)
	{
		const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
		const uint64_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
		if (ov > best_v || (ov == best_v && oi < best_i))
		{
			best_v = ov;
			best_i = oi;
		}
	}
	if (lane == 0)
	{
		s_wmaxv[warp] = best_v;
		s_wmaxi[warp] = best_i;
	}
	__syncthreads();

	if (tid == 0)
	{
		float bv = s_wmaxv[0];
		uint64_t bi = s_wmaxi[0];
		for (int w = 1; w < kThreads / 32; w++)
		{
			if (s_wmaxv[w] > bv || (s_wmaxv[w] == bv && s_wmaxi[w] < bi))
			{
				bv = s_wmaxv[w];
				bi = s_wmaxi[w];
			}
		}
		g->blk_maxv[blockIdx.x] = bv;
		g->blk_maxi[blockIdx.x] = bi;
		if (s_zcnt > 0u) atomicAdd(&g->zcnt, s_zcnt);
		if (s_nonfinite > 0u) atomicOr(&g->nonfinite, 1u);
	}

	for (int b = tid; b < kBins1; b += kThreads)
	{
		const uint32_t c = s_cnt[b];
		if (c > 0u)
		{
			atomicAdd(&g->cnt[b], c);
			atomicAdd(&g->sum[b], s_sum[b]);
			atomicMin(&g->minb[b], s_minb[b]);
		}
	}
}

static __global__ void __launch_bounds__(kThreads)
d8_subhist_kernel(const float * __restrict__ weights, size_t n,
                  uint32_t prefix_mask, uint32_t prefix_val, int shift,
                  D8SubGlobal *g)
{
	__shared__ uint32_t s_cnt[kBinsSub];
	__shared__ double   s_sum[kBinsSub];
	__shared__ uint32_t s_minb[kBinsSub];

	const int tid = threadIdx.x;
	for (int b = tid; b < kBinsSub; b += kThreads)
	{
		s_cnt[b] = 0u;
		s_sum[b] = 0.0;
		s_minb[b] = 0xFFFFFFFFu;
	}
	__syncthreads();

	uint32_t prev_bin = 0xFFFFFFFFu;
	uint32_t run_c = 0u;
	double   run_s = 0.0;
	uint32_t run_minb = 0xFFFFFFFFu;

	const size_t stride = (size_t)gridDim.x * (size_t)kThreads;
	for (size_t i = (size_t)blockIdx.x * (size_t)kThreads + (size_t)tid; i < n; i += stride)
	{
		const float w = weights[i];
		if (w > 0.0f)
		{
			const uint32_t bits = __float_as_uint(w);
			if ((bits & prefix_mask) == prefix_val)
			{
				const uint32_t bin = (bits >> shift) & 1023u;
				if (bin == prev_bin)
				{
					run_c++;
					run_s += (double)w;
					if (bits < run_minb) run_minb = bits;
				}
				else
				{
					if (run_c > 0u)
					{
						atomicAdd(&s_cnt[prev_bin], run_c);
						atomicAdd(&s_sum[prev_bin], run_s);
						atomicMin(&s_minb[prev_bin], run_minb);
					}
					prev_bin = bin;
					run_c = 1u;
					run_s = (double)w;
					run_minb = bits;
				}
			}
		}
	}
	if (run_c > 0u)
	{
		atomicAdd(&s_cnt[prev_bin], run_c);
		atomicAdd(&s_sum[prev_bin], run_s);
		atomicMin(&s_minb[prev_bin], run_minb);
	}
	__syncthreads();

	for (int b = tid; b < kBinsSub; b += kThreads)
	{
		const uint32_t c = s_cnt[b];
		if (c > 0u)
		{
			atomicAdd(&g->cnt[b], c);
			atomicAdd(&g->sum[b], s_sum[b]);
			atomicMin(&g->minb[b], s_minb[b]);
		}
	}
}

static __global__ void d8_min_kernel(const float * __restrict__ weights, size_t n, D8MinGlobal *g)
{
	__shared__ float s_min[kThreads / 32];
	const int tid = threadIdx.x;
	float mv = INFINITY;
	uint32_t nf = 0u;
	const size_t stride = (size_t)gridDim.x * (size_t)kThreads;
	for (size_t i = (size_t)blockIdx.x * (size_t)kThreads + (size_t)tid; i < n; i += stride)
	{
		const float w = weights[i];
		if (!isfinite(w) || w < 0.0f) nf = 1u;
		else if (w < mv) mv = w;
	}
	for (int off = 16; off > 0; off >>= 1)
	{
		const float ov = __shfl_down_sync(0xffffffffu, mv, off);
		if (ov < mv) mv = ov;
	}
	if ((tid & 31) == 0) s_min[tid >> 5] = mv;
	const int any_nf = __syncthreads_or(nf != 0u);
	if (tid == 0)
	{
		float bmv = s_min[0];
		for (int w = 1; w < kThreads / 32; w++)
			if (s_min[w] < bmv) bmv = s_min[w];
		// Non-negative float32 bits are monotonically ordered (canonicalize -0.0f -> +0.0f)
		if (isfinite(bmv))
		{
			if (bmv == 0.0f) bmv = 0.0f;
			atomicMin(reinterpret_cast<unsigned int *>(&g->minv), __float_as_uint(bmv));
		}
		if (any_nf)
			atomicOr(&g->nonfinite, 1u);
	}
}

inline float uintBitsToFloat(uint32_t u)
{
	float f;
	std::memcpy(&f, &u, sizeof(float));
	return f;
}

inline bool computeMinOnly(AccPtr<float> &weights, float &out_min)
{
	const size_t n = weights.getSize();
	if (n == 0)
		return false;
	cudaStream_t stream = weights.getStream();
	int cur_dev = 0;
	cudaGetDevice(&cur_dev);
	D8ThreadScratch &sc = tlsScratch();
	sc.ensure(cur_dev);
	if (!sc.h_min)
		return false;

	CudaCustomAllocator::Alloc *alloc = weights.getAllocator()->alloc(sizeof(D8MinGlobal), stream, true);
	D8MinGlobal *d_min = reinterpret_cast<D8MinGlobal *>(alloc->getPtr());
	D8MinGlobal init_val;
	init_val.minv = std::numeric_limits<float>::infinity();
	init_val.nonfinite = 0u;
	cudaMemcpyAsync(d_min, &init_val, sizeof(D8MinGlobal), cudaMemcpyHostToDevice, stream);

	const int grid = (int)std::min<size_t>((size_t)kMaxBlocks, (n + kThreads - 1) / kThreads);
	d8_min_kernel<<<grid, kThreads, 0, stream>>>(~weights, n, d_min);
	cudaMemcpyAsync(sc.h_min, d_min, sizeof(D8MinGlobal), cudaMemcpyDeviceToHost, stream);
	cudaStreamSynchronize(stream);
	weights.getAllocator()->free(alloc);

	if (sc.h_min->nonfinite || !std::isfinite(sc.h_min->minv))
		return false;
	out_min = sc.h_min->minv;
	return true;
}

inline D8Result computeThresholdAndArgMaxLegacy(
	AccPtr<float> &weights,
	bool filter_gt_zero,
	double adaptive_fraction,
	long int maximum_significants)
{
	D8Result res;
	res.ok = false;
	res.filtered_size = 0;
	res.zero_count = 0;
	res.threshold_idx = 0;
	res.nr_significant = 0;
	res.sum_weight = 0.0;
	res.significant_weight = 0.0f;
	res.max_val = 0.0f;
	res.max_idx = 0;

	const size_t n = weights.getSize();
	if (n == 0)
		return res;

	cudaStream_t stream = weights.getStream();
	int cur_dev = 0;
	cudaGetDevice(&cur_dev);
	D8ThreadScratch &sc = tlsScratch();
	sc.ensure(cur_dev);
	if (!sc.h_p1 || !sc.h_sub)
		return res;

	const uint32_t grid = (uint32_t)std::min<size_t>((size_t)kMaxBlocks, (n + kThreads - 1) / kThreads);
	const size_t dev_bytes = sizeof(D8Pass1Global) + sizeof(D8SubGlobal);
	CudaCustomAllocator::Alloc *alloc = weights.getAllocator()->alloc(dev_bytes, stream, true);
	D8Pass1Global *d_p1 = reinterpret_cast<D8Pass1Global *>(alloc->getPtr());
	D8SubGlobal *d_sub = reinterpret_cast<D8SubGlobal *>(reinterpret_cast<char *>(alloc->getPtr()) + sizeof(D8Pass1Global));

	d8_init_pass1_kernel<<<1, 256, 0, stream>>>(d_p1, grid);
	d8_pass1_kernel<<<grid, kThreads, 0, stream>>>(~weights, n, d_p1);
	cudaMemcpyAsync(sc.h_p1, d_p1, sizeof(D8Pass1Global), cudaMemcpyDeviceToHost, stream);
	cudaStreamSynchronize(stream);

	if (sc.h_p1->nonfinite != 0u)
	{
		weights.getAllocator()->free(alloc);
		return res;
	}

	// ArgMax across blocks (lowest-index tie-break)
	float best_v = sc.h_p1->blk_maxv[0];
	uint64_t best_i = sc.h_p1->blk_maxi[0];
	for (uint32_t b = 1; b < grid; b++)
	{
		const float bv = sc.h_p1->blk_maxv[b];
		const uint64_t bi = sc.h_p1->blk_maxi[b];
		if (bv > best_v || (bv == best_v && bi < best_i))
		{
			best_v = bv;
			best_i = bi;
		}
	}
	res.max_val = best_v;
	res.max_idx = (size_t)best_i;
	res.zero_count = (size_t)sc.h_p1->zcnt;

	size_t pos_count = 0;
	double total_sum = 0.0;
	int first_pos_bin = -1;
	for (int b = 0; b < kBins1; b++)
	{
		const uint32_t c = sc.h_p1->cnt[b];
		if (c > 0u)
		{
			if (first_pos_bin < 0) first_pos_bin = b;
			pos_count += (size_t)c;
			total_sum += sc.h_p1->sum[b];
		}
	}

	res.filtered_size = filter_gt_zero ? pos_count : n;
	res.sum_weight = total_sum;

	if ((filter_gt_zero && pos_count == 0) || (!filter_gt_zero && total_sum == 0.0))
	{
		weights.getAllocator()->free(alloc);
		res.ok = true;
		return res;
	}

	const double target = (1.0 - adaptive_fraction) * total_sum;
	const size_t min_idx_cap = (maximum_significants > 0 && res.filtered_size > (size_t)maximum_significants)
		? (res.filtered_size - (size_t)maximum_significants)
		: 0;

	// Edge case: target >= total_sum -> match cuda_kernel_extract_threshold_and_sum (thresh_idx = 0)
	bool rank_mode = false;
	size_t target_rank = min_idx_cap;
	if (target >= total_sum)
	{
		if (min_idx_cap == 0)
		{
			res.threshold_idx = 0;
			res.nr_significant = res.filtered_size;
			res.significant_weight = (!filter_gt_zero && res.zero_count > 0)
				? 0.0f
				: uintBitsToFloat(sc.h_p1->minb[first_pos_bin]);
			weights.getAllocator()->free(alloc);
			res.ok = true;
			return res;
		}
		rank_mode = true;
	}

	if (rank_mode && !filter_gt_zero && min_idx_cap < res.zero_count)
	{
		res.threshold_idx = min_idx_cap;
		res.nr_significant = res.filtered_size - min_idx_cap;
		res.significant_weight = 0.0f;
		weights.getAllocator()->free(alloc);
		res.ok = true;
		return res;
	}

	// Walk Pass 1 bins ascending (in fine pass, zero_count exact zeros occupy [0..zero_count-1])
	size_t cum_cnt = filter_gt_zero ? 0 : res.zero_count;
	double cum_sum = 0.0;
	int b_star = -1;
	for (int b = 0; b < kBins1; b++)
	{
		const uint32_t c = sc.h_p1->cnt[b];
		if (c == 0u) continue;
		const size_t next_cnt = cum_cnt + (size_t)c;
		const double next_sum = cum_sum + sc.h_p1->sum[b];
		if (!rank_mode && next_sum > target)
		{
			b_star = b;
			break;
		}
		if (rank_mode && next_cnt > target_rank)
		{
			b_star = b;
			break;
		}
		cum_cnt = next_cnt;
		cum_sum = next_sum;
	}

	// Apply maximum_significants cap: if sum-threshold landed below min_idx_cap, advance to rank min_idx_cap
	if (!rank_mode && b_star >= 0)
	{
		const size_t b_end = cum_cnt + (size_t)sc.h_p1->cnt[b_star];
		if (min_idx_cap >= b_end)
		{
			rank_mode = true;
			b_star = -1;
			cum_cnt = filter_gt_zero ? 0 : res.zero_count;
			cum_sum = 0.0;
			for (int b = 0; b < kBins1; b++)
			{
				const uint32_t c = sc.h_p1->cnt[b];
				if (c == 0u) continue;
				if (cum_cnt + (size_t)c > min_idx_cap)
				{
					b_star = b;
					break;
				}
				cum_cnt += (size_t)c;
				cum_sum += sc.h_p1->sum[b];
			}
		}
	}

	if (b_star < 0)
	{
		// Defensive fallback (should not occur for finite positive weights)
		weights.getAllocator()->free(alloc);
		return res;
	}

	// Fast exit (1 kernel launch!) when straddling bin has 1 element, or rank_mode lands on bin start,
	// or target <= cum_sum (e.g. adaptive_fraction == 1.0) with min_idx_cap <= cum_cnt
	if (sc.h_p1->cnt[b_star] == 1u ||
	    (rank_mode && cum_cnt == min_idx_cap) ||
	    (!rank_mode && target <= cum_sum && min_idx_cap <= cum_cnt))
	{
		res.threshold_idx = cum_cnt;
		res.nr_significant = res.filtered_size - res.threshold_idx;
		res.significant_weight = uintBitsToFloat(sc.h_p1->minb[b_star]);
		weights.getAllocator()->free(alloc);
		res.ok = true;
		return res;
	}

	// Bounded exact refinement: Pass 2 (bits [19:10]), and if needed Pass 3 (bits [9:0], exact float32!)
	uint32_t prefix_mask = 0xFFF00000u;
	uint32_t prefix_val = ((uint32_t)b_star) << 20;
	int shifts[2] = { 10, 0 };
	uint32_t next_masks[2] = { 0xFFFFFC00u, 0xFFFFFFFFu };
	uint32_t final_bits = sc.h_p1->minb[b_star];

	for (int stage = 0; stage < 2; stage++)
	{
		const int sh = shifts[stage];
		d8_init_sub_kernel<<<1, 256, 0, stream>>>(d_sub);
		d8_subhist_kernel<<<grid, kThreads, 0, stream>>>(~weights, n, prefix_mask, prefix_val, sh, d_sub);
		cudaMemcpyAsync(sc.h_sub, d_sub, sizeof(D8SubGlobal), cudaMemcpyDeviceToHost, stream);
		cudaStreamSynchronize(stream);

		int sb_star = -1;
		for (int sb = 0; sb < kBinsSub; sb++)
		{
			const uint32_t c = sc.h_sub->cnt[sb];
			if (c == 0u) continue;
			const size_t next_cnt = cum_cnt + (size_t)c;
			const double next_sum = cum_sum + sc.h_sub->sum[sb];
			if (!rank_mode && next_sum > target)
			{
				sb_star = sb;
				break;
			}
			if (rank_mode && next_cnt > min_idx_cap)
			{
				sb_star = sb;
				break;
			}
			cum_cnt = next_cnt;
			cum_sum = next_sum;
		}
		if (sb_star < 0)
		{
			weights.getAllocator()->free(alloc);
			return res;
		}
		// Check if min_idx_cap forces advancing past sb_star
		if (!rank_mode && min_idx_cap >= cum_cnt + (size_t)sc.h_sub->cnt[sb_star])
		{
			rank_mode = true;
			cum_cnt += (size_t)sc.h_sub->cnt[sb_star];
			cum_sum += sc.h_sub->sum[sb_star];
			int next_sb = -1;
			for (int sb = sb_star + 1; sb < kBinsSub; sb++)
			{
				const uint32_t c = sc.h_sub->cnt[sb];
				if (c == 0u) continue;
				if (cum_cnt + (size_t)c > min_idx_cap)
				{
					next_sb = sb;
					break;
				}
				cum_cnt += (size_t)c;
				cum_sum += sc.h_sub->sum[sb];
			}
			if (next_sb < 0)
			{
				weights.getAllocator()->free(alloc);
				return res;
			}
			sb_star = next_sb;
		}

		final_bits = sc.h_sub->minb[sb_star];
		if (sc.h_sub->cnt[sb_star] == 1u || stage == 1)
		{
			// At stage == 1 (shift == 0), every element in sb_star has identical float32 value final_bits!
			size_t idx_in_bin = 0;
			if (rank_mode)
			{
				idx_in_bin = (min_idx_cap > cum_cnt) ? (min_idx_cap - cum_cnt) : 0;
			}
			else if (sc.h_sub->cnt[sb_star] > 1u && stage == 1)
			{
				const double val = (double)uintBitsToFloat(final_bits);
				if (val > 0.0 && target > cum_sum)
				{
					const size_t skip = (size_t)std::floor((target - cum_sum) / val);
					idx_in_bin = std::min<size_t>(skip, (size_t)sc.h_sub->cnt[sb_star] - 1);
					// Advance while cum_sum + (idx_in_bin+1)*val <= target
					while (idx_in_bin + 1 < (size_t)sc.h_sub->cnt[sb_star] &&
					       cum_sum + (double)(idx_in_bin + 1) * val <= target)
						idx_in_bin++;
				}
				if (min_idx_cap > cum_cnt + idx_in_bin)
					idx_in_bin = std::min<size_t>(min_idx_cap - cum_cnt, (size_t)sc.h_sub->cnt[sb_star] - 1);
			}
			res.threshold_idx = cum_cnt + idx_in_bin;
			res.nr_significant = res.filtered_size - res.threshold_idx;
			res.significant_weight = uintBitsToFloat(final_bits);
			weights.getAllocator()->free(alloc);
			res.ok = true;
			return res;
		}

		prefix_mask = next_masks[stage];
		prefix_val |= ((uint32_t)sb_star) << sh;
	}

	weights.getAllocator()->free(alloc);
	return res;
}

// ---------------------------------------------------------------------------
// SPA-2 Device-Chained D8 Kernels (zero intermediate host syncs + maxb-tie fast-exit)
// ---------------------------------------------------------------------------

static __global__ void d8_init_pass1_chained_kernel(
	D8Pass1ChainedGlobal * __restrict__ g,
	D8DeviceState * __restrict__ st,
	uint32_t nblocks)
{
	const int tid = threadIdx.x;
	for (int b = tid; b < kBins1; b += blockDim.x)
	{
		g->cnt[b]  = 0u;
		g->sum[b]  = 0.0;
		g->minb[b] = 0xFFFFFFFFu;
		g->maxb[b] = 0u;
	}
	if (tid == 0)
	{
		g->zcnt      = 0u;
		g->nonfinite = 0u;
		g->nblocks   = nblocks;
		g->pad       = 0u;
		if (st != nullptr)
		{
			st->ok                 = 0u;
			st->done               = 1u;
			st->need_sub           = 0u;
			st->rank_mode          = 0u;
			st->filter_gt_zero     = 0u;
			st->prefix_mask        = 0u;
			st->prefix_val         = 0u;
			st->final_bits         = 0u;
			st->zcnt               = 0u;
			st->pad                = 0u;
			st->n                  = 0ULL;
			st->filtered_size      = 0ULL;
			st->cum_cnt            = 0ULL;
			st->min_idx_cap        = 0ULL;
			st->threshold_idx      = 0ULL;
			st->nr_significant     = 0ULL;
			st->max_idx            = 0ULL;
			st->sum_weight         = 0.0;
			st->cum_sum            = 0.0;
			st->target             = 0.0;
			st->significant_weight = 0.0f;
			st->max_val            = 0.0f;
		}
	}
	if (tid < kMaxBlocks)
	{
		g->blk_maxv[tid] = -INFINITY;
		g->blk_maxi[tid] = 0ULL;
	}
}

static __global__ void __launch_bounds__(kThreads)
d8_pass1_chained_kernel(
	const float * __restrict__ weights,
	const uint32_t * __restrict__ d_n_ptr,
	uint32_t n_cap,
	size_t n_const,
	D8Pass1ChainedGlobal * __restrict__ g)
{
	size_t n = n_const;
	if (d_n_ptr != nullptr)
	{
		const uint32_t cnt = *d_n_ptr;
		if (cnt == 0u || (n_cap > 0u && cnt > n_cap))
			return;
		n = (size_t)cnt;
	}
	if (n == 0 || (size_t)blockIdx.x * (size_t)kThreads >= n)
		return;

	__shared__ uint32_t s_cnt[kBins1];
	__shared__ double   s_sum[kBins1];
	__shared__ uint32_t s_minb[kBins1];
	__shared__ uint32_t s_maxb[kBins1];
	__shared__ uint32_t s_zcnt;
	__shared__ uint32_t s_nonfinite;
	__shared__ float    s_wmaxv[kThreads / 32];
	__shared__ uint64_t s_wmaxi[kThreads / 32];

	const int tid = threadIdx.x;
	for (int b = tid; b < kBins1; b += kThreads)
	{
		s_cnt[b]  = 0u;
		s_sum[b]  = 0.0;
		s_minb[b] = 0xFFFFFFFFu;
		s_maxb[b] = 0u;
	}
	if (tid == 0)
	{
		s_zcnt = 0u;
		s_nonfinite = 0u;
	}
	__syncthreads();

	float best_v = -INFINITY;
	uint64_t best_i = 0ULL;
	uint32_t local_z = 0u;
	uint32_t local_nf = 0u;

	uint32_t prev_bin = 0xFFFFFFFFu;
	uint32_t run_c = 0u;
	double   run_s = 0.0;
	uint32_t run_minb = 0xFFFFFFFFu;
	uint32_t run_maxb = 0u;

	const size_t stride = (size_t)gridDim.x * (size_t)kThreads;
	for (size_t i = (size_t)blockIdx.x * (size_t)kThreads + (size_t)tid; i < n; i += stride)
	{
		const float w = weights[i];
		if (!isfinite(w) || w < 0.0f)
		{
			local_nf = 1u;
			continue;
		}
		if (w > best_v || (w == best_v && (uint64_t)i < best_i))
		{
			best_v = w;
			best_i = (uint64_t)i;
		}
		if (w > 0.0f)
		{
			const uint32_t bits = __float_as_uint(w);
			const uint32_t bin = bits >> 20;
			if (bin == prev_bin)
			{
				run_c++;
				run_s += (double)w;
				if (bits < run_minb) run_minb = bits;
				if (bits > run_maxb) run_maxb = bits;
			}
			else
			{
				if (run_c > 0u)
				{
					atomicAdd(&s_cnt[prev_bin], run_c);
					atomicAdd(&s_sum[prev_bin], run_s);
					atomicMin(&s_minb[prev_bin], run_minb);
					atomicMax(&s_maxb[prev_bin], run_maxb);
				}
				prev_bin = bin;
				run_c = 1u;
				run_s = (double)w;
				run_minb = bits;
				run_maxb = bits;
			}
		}
		else
		{
			local_z++;
		}
	}
	if (run_c > 0u)
	{
		atomicAdd(&s_cnt[prev_bin], run_c);
		atomicAdd(&s_sum[prev_bin], run_s);
		atomicMin(&s_minb[prev_bin], run_minb);
		atomicMax(&s_maxb[prev_bin], run_maxb);
	}
	if (local_z > 0u) atomicAdd(&s_zcnt, local_z);
	if (local_nf > 0u) atomicOr(&s_nonfinite, 1u);

	const int lane = tid & 31;
	const int warp = tid >> 5;
	for (int off = 16; off > 0; off >>= 1)
	{
		const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
		const uint64_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
		if (ov > best_v || (ov == best_v && oi < best_i))
		{
			best_v = ov;
			best_i = oi;
		}
	}
	if (lane == 0)
	{
		s_wmaxv[warp] = best_v;
		s_wmaxi[warp] = best_i;
	}
	__syncthreads();

	if (tid == 0)
	{
		float bv = s_wmaxv[0];
		uint64_t bi = s_wmaxi[0];
		for (int w = 1; w < kThreads / 32; w++)
		{
			if (s_wmaxv[w] > bv || (s_wmaxv[w] == bv && s_wmaxi[w] < bi))
			{
				bv = s_wmaxv[w];
				bi = s_wmaxi[w];
			}
		}
		g->blk_maxv[blockIdx.x] = bv;
		g->blk_maxi[blockIdx.x] = bi;
		if (s_zcnt > 0u) atomicAdd(&g->zcnt, s_zcnt);
		if (s_nonfinite > 0u) atomicOr(&g->nonfinite, 1u);
	}

	for (int b = tid; b < kBins1; b += kThreads)
	{
		const uint32_t c = s_cnt[b];
		if (c > 0u)
		{
			atomicAdd(&g->cnt[b], c);
			atomicAdd(&g->sum[b], s_sum[b]);
			atomicMin(&g->minb[b], s_minb[b]);
			atomicMax(&g->maxb[b], s_maxb[b]);
		}
	}
}

static __global__ void d8_resolve_pass1_kernel(
	const D8Pass1ChainedGlobal * __restrict__ g,
	const uint32_t * __restrict__ d_n_ptr,
	uint32_t n_cap,
	size_t n_const,
	int filter_gt_zero,
	double adaptive_fraction,
	long int maximum_significants,
	D8DeviceState * __restrict__ st)
{
	if (blockIdx.x != 0 || threadIdx.x != 0)
		return;

	st->ok                 = 0u;
	st->done               = 1u;
	st->need_sub           = 0u;
	st->rank_mode          = 0u;
	st->filter_gt_zero     = filter_gt_zero ? 1u : 0u;
	st->prefix_mask        = 0u;
	st->prefix_val         = 0u;
	st->final_bits         = 0u;
	st->zcnt               = 0u;
	st->n                  = 0ULL;
	st->filtered_size      = 0ULL;
	st->cum_cnt            = 0ULL;
	st->min_idx_cap        = 0ULL;
	st->threshold_idx      = 0ULL;
	st->nr_significant     = 0ULL;
	st->max_idx            = 0ULL;
	st->sum_weight         = 0.0;
	st->cum_sum            = 0.0;
	st->target             = 0.0;
	st->significant_weight = 0.0f;
	st->max_val            = 0.0f;

	uint64_t n = (uint64_t)n_const;
	if (d_n_ptr != nullptr)
	{
		const uint32_t cnt = *d_n_ptr;
		if (cnt == 0u || (n_cap > 0u && cnt > n_cap))
			return;
		n = (uint64_t)cnt;
	}
	if (n == 0ULL || g->nonfinite != 0u)
		return;
	st->n = n;

	const uint32_t nblocks = (g->nblocks < (uint32_t)kMaxBlocks) ? g->nblocks : (uint32_t)kMaxBlocks;
	if (nblocks == 0u)
		return;

	float best_v = g->blk_maxv[0];
	uint64_t best_i = g->blk_maxi[0];
	for (uint32_t b = 1u; b < nblocks; b++)
	{
		const float bv = g->blk_maxv[b];
		const uint64_t bi = g->blk_maxi[b];
		if (bv > best_v || (bv == best_v && bi < best_i))
		{
			best_v = bv;
			best_i = bi;
		}
	}
	st->max_val = best_v;
	st->max_idx = best_i;
	st->zcnt = g->zcnt;

	uint64_t pos_count = 0ULL;
	double total_sum = 0.0;
	int first_pos_bin = -1;
	for (int b = 0; b < kBins1; b++)
	{
		const uint32_t c = g->cnt[b];
		if (c > 0u)
		{
			if (first_pos_bin < 0) first_pos_bin = b;
			pos_count += (uint64_t)c;
			total_sum += g->sum[b];
		}
	}

	const uint64_t filtered_size = filter_gt_zero ? pos_count : n;
	st->filtered_size = filtered_size;
	st->sum_weight = total_sum;

	if ((filter_gt_zero && pos_count == 0ULL) || (!filter_gt_zero && total_sum == 0.0))
	{
		st->ok = 1u;
		return;
	}

	const double target = (1.0 - adaptive_fraction) * total_sum;
	const uint64_t min_idx_cap = (maximum_significants > 0 && filtered_size > (uint64_t)maximum_significants)
		? (filtered_size - (uint64_t)maximum_significants)
		: 0ULL;
	st->target = target;
	st->min_idx_cap = min_idx_cap;

	bool rank_mode = false;
	const uint64_t target_rank = min_idx_cap;
	if (target >= total_sum)
	{
		if (min_idx_cap == 0ULL)
		{
			st->threshold_idx = 0ULL;
			st->nr_significant = filtered_size;
			st->significant_weight = (!filter_gt_zero && g->zcnt > 0u)
				? 0.0f
				: __uint_as_float(g->minb[first_pos_bin]);
			st->ok = 1u;
			return;
		}
		rank_mode = true;
	}

	if (rank_mode && !filter_gt_zero && min_idx_cap < (uint64_t)g->zcnt)
	{
		st->threshold_idx = min_idx_cap;
		st->nr_significant = filtered_size - min_idx_cap;
		st->significant_weight = 0.0f;
		st->ok = 1u;
		return;
	}

	uint64_t cum_cnt = filter_gt_zero ? 0ULL : (uint64_t)g->zcnt;
	double cum_sum = 0.0;
	int b_star = -1;
	for (int b = 0; b < kBins1; b++)
	{
		const uint32_t c = g->cnt[b];
		if (c == 0u) continue;
		const uint64_t next_cnt = cum_cnt + (uint64_t)c;
		const double next_sum = cum_sum + g->sum[b];
		if (!rank_mode && next_sum > target)
		{
			b_star = b;
			break;
		}
		if (rank_mode && next_cnt > target_rank)
		{
			b_star = b;
			break;
		}
		cum_cnt = next_cnt;
		cum_sum = next_sum;
	}

	if (!rank_mode && b_star >= 0)
	{
		const uint64_t b_end = cum_cnt + (uint64_t)g->cnt[b_star];
		if (min_idx_cap >= b_end)
		{
			rank_mode = true;
			b_star = -1;
			cum_cnt = filter_gt_zero ? 0ULL : (uint64_t)g->zcnt;
			cum_sum = 0.0;
			for (int b = 0; b < kBins1; b++)
			{
				const uint32_t c = g->cnt[b];
				if (c == 0u) continue;
				if (cum_cnt + (uint64_t)c > min_idx_cap)
				{
					b_star = b;
					break;
				}
				cum_cnt += (uint64_t)c;
				cum_sum += g->sum[b];
			}
		}
	}

	if (b_star < 0)
		return;

	const uint32_t c_star = g->cnt[b_star];
	const uint32_t minb_star = g->minb[b_star];
	const uint32_t maxb_star = g->maxb[b_star];

	if (c_star == 1u ||
	    (rank_mode && cum_cnt == min_idx_cap) ||
	    (!rank_mode && target <= cum_sum && min_idx_cap <= cum_cnt))
	{
		st->threshold_idx = cum_cnt;
		st->nr_significant = filtered_size - cum_cnt;
		st->significant_weight = __uint_as_float(minb_star);
		st->ok = 1u;
		return;
	}

	// Fast-exit when every element in straddling bin has identical float32 bit pattern (minb == maxb)
	if (minb_star == maxb_star)
	{
		uint64_t idx_in_bin = 0ULL;
		if (rank_mode)
		{
			idx_in_bin = (min_idx_cap > cum_cnt) ? (min_idx_cap - cum_cnt) : 0ULL;
		}
		else
		{
			const double val = (double)__uint_as_float(minb_star);
			if (val > 0.0 && target > cum_sum)
			{
				const uint64_t skip = (uint64_t)floor((target - cum_sum) / val);
				idx_in_bin = (skip < (uint64_t)c_star - 1ULL) ? skip : ((uint64_t)c_star - 1ULL);
				while (idx_in_bin + 1ULL < (uint64_t)c_star &&
				       cum_sum + (double)(idx_in_bin + 1ULL) * val <= target)
					idx_in_bin++;
			}
			if (min_idx_cap > cum_cnt + idx_in_bin)
			{
				const uint64_t cap_off = min_idx_cap - cum_cnt;
				idx_in_bin = (cap_off < (uint64_t)c_star - 1ULL) ? cap_off : ((uint64_t)c_star - 1ULL);
			}
		}
		st->threshold_idx = cum_cnt + idx_in_bin;
		st->nr_significant = filtered_size - st->threshold_idx;
		st->significant_weight = __uint_as_float(minb_star);
		st->ok = 1u;
		return;
	}

	st->done = 0u;
	st->need_sub = 1u;
	st->rank_mode = rank_mode ? 1u : 0u;
	st->cum_cnt = cum_cnt;
	st->cum_sum = cum_sum;
	st->prefix_mask = 0xFFF00000u;
	st->prefix_val = ((uint32_t)b_star) << 20;
	st->final_bits = minb_star;
}

static __global__ void d8_init_sub_chained_kernel(
	const D8DeviceState * __restrict__ st,
	D8SubChainedGlobal * __restrict__ g)
{
	if (!st->need_sub)
		return;
	for (int b = threadIdx.x; b < kBinsSub; b += blockDim.x)
	{
		g->cnt[b]  = 0u;
		g->sum[b]  = 0.0;
		g->minb[b] = 0xFFFFFFFFu;
		g->maxb[b] = 0u;
	}
}

static __global__ void __launch_bounds__(kThreads)
d8_subhist_chained_kernel(
	const float * __restrict__ weights,
	const D8DeviceState * __restrict__ st,
	int shift,
	D8SubChainedGlobal * __restrict__ g)
{
	if (!st->need_sub)
		return;
	const size_t n = (size_t)st->n;
	if (n == 0 || (size_t)blockIdx.x * (size_t)kThreads >= n)
		return;

	__shared__ uint32_t s_cnt[kBinsSub];
	__shared__ double   s_sum[kBinsSub];
	__shared__ uint32_t s_minb[kBinsSub];
	__shared__ uint32_t s_maxb[kBinsSub];

	const int tid = threadIdx.x;
	for (int b = tid; b < kBinsSub; b += kThreads)
	{
		s_cnt[b]  = 0u;
		s_sum[b]  = 0.0;
		s_minb[b] = 0xFFFFFFFFu;
		s_maxb[b] = 0u;
	}
	__syncthreads();

	const uint32_t prefix_mask = st->prefix_mask;
	const uint32_t prefix_val  = st->prefix_val;

	uint32_t prev_bin = 0xFFFFFFFFu;
	uint32_t run_c = 0u;
	double   run_s = 0.0;
	uint32_t run_minb = 0xFFFFFFFFu;
	uint32_t run_maxb = 0u;

	const size_t stride = (size_t)gridDim.x * (size_t)kThreads;
	for (size_t i = (size_t)blockIdx.x * (size_t)kThreads + (size_t)tid; i < n; i += stride)
	{
		const float w = weights[i];
		if (w > 0.0f)
		{
			const uint32_t bits = __float_as_uint(w);
			if ((bits & prefix_mask) == prefix_val)
			{
				const uint32_t bin = (bits >> shift) & 1023u;
				if (bin == prev_bin)
				{
					run_c++;
					run_s += (double)w;
					if (bits < run_minb) run_minb = bits;
					if (bits > run_maxb) run_maxb = bits;
				}
				else
				{
					if (run_c > 0u)
					{
						atomicAdd(&s_cnt[prev_bin], run_c);
						atomicAdd(&s_sum[prev_bin], run_s);
						atomicMin(&s_minb[prev_bin], run_minb);
						atomicMax(&s_maxb[prev_bin], run_maxb);
					}
					prev_bin = bin;
					run_c = 1u;
					run_s = (double)w;
					run_minb = bits;
					run_maxb = bits;
				}
			}
		}
	}
	if (run_c > 0u)
	{
		atomicAdd(&s_cnt[prev_bin], run_c);
		atomicAdd(&s_sum[prev_bin], run_s);
		atomicMin(&s_minb[prev_bin], run_minb);
		atomicMax(&s_maxb[prev_bin], run_maxb);
	}
	__syncthreads();

	for (int b = tid; b < kBinsSub; b += kThreads)
	{
		const uint32_t c = s_cnt[b];
		if (c > 0u)
		{
			atomicAdd(&g->cnt[b], c);
			atomicAdd(&g->sum[b], s_sum[b]);
			atomicMin(&g->minb[b], s_minb[b]);
			atomicMax(&g->maxb[b], s_maxb[b]);
		}
	}
}

static __global__ void d8_resolve_sub_kernel(
	const D8SubChainedGlobal * __restrict__ sub,
	int stage,
	int shift,
	uint32_t next_mask,
	D8DeviceState * __restrict__ st)
{
	if (blockIdx.x != 0 || threadIdx.x != 0 || !st->need_sub)
		return;

	bool rank_mode = (st->rank_mode != 0u);
	uint64_t cum_cnt = st->cum_cnt;
	double cum_sum = st->cum_sum;
	const double target = st->target;
	const uint64_t min_idx_cap = st->min_idx_cap;

	int sb_star = -1;
	for (int sb = 0; sb < kBinsSub; sb++)
	{
		const uint32_t c = sub->cnt[sb];
		if (c == 0u) continue;
		const uint64_t next_cnt = cum_cnt + (uint64_t)c;
		const double next_sum = cum_sum + sub->sum[sb];
		if (!rank_mode && next_sum > target)
		{
			sb_star = sb;
			break;
		}
		if (rank_mode && next_cnt > min_idx_cap)
		{
			sb_star = sb;
			break;
		}
		cum_cnt = next_cnt;
		cum_sum = next_sum;
	}
	if (sb_star < 0)
	{
		st->ok = 0u;
		st->done = 1u;
		st->need_sub = 0u;
		return;
	}

	if (!rank_mode && min_idx_cap >= cum_cnt + (uint64_t)sub->cnt[sb_star])
	{
		rank_mode = true;
		cum_cnt += (uint64_t)sub->cnt[sb_star];
		cum_sum += sub->sum[sb_star];
		int next_sb = -1;
		for (int sb = sb_star + 1; sb < kBinsSub; sb++)
		{
			const uint32_t c = sub->cnt[sb];
			if (c == 0u) continue;
			if (cum_cnt + (uint64_t)c > min_idx_cap)
			{
				next_sb = sb;
				break;
			}
			cum_cnt += (uint64_t)c;
			cum_sum += sub->sum[sb];
		}
		if (next_sb < 0)
		{
			st->ok = 0u;
			st->done = 1u;
			st->need_sub = 0u;
			return;
		}
		sb_star = next_sb;
	}

	const uint32_t c_star = sub->cnt[sb_star];
	const uint32_t minb_star = sub->minb[sb_star];
	const uint32_t maxb_star = sub->maxb[sb_star];
	st->final_bits = minb_star;

	if (c_star == 1u || stage == 1 || minb_star == maxb_star)
	{
		uint64_t idx_in_bin = 0ULL;
		if (rank_mode)
		{
			idx_in_bin = (min_idx_cap > cum_cnt) ? (min_idx_cap - cum_cnt) : 0ULL;
		}
		else if (c_star > 1u && (stage == 1 || minb_star == maxb_star))
		{
			const double val = (double)__uint_as_float(minb_star);
			if (val > 0.0 && target > cum_sum)
			{
				const uint64_t skip = (uint64_t)floor((target - cum_sum) / val);
				idx_in_bin = (skip < (uint64_t)c_star - 1ULL) ? skip : ((uint64_t)c_star - 1ULL);
				while (idx_in_bin + 1ULL < (uint64_t)c_star &&
				       cum_sum + (double)(idx_in_bin + 1ULL) * val <= target)
					idx_in_bin++;
			}
			if (min_idx_cap > cum_cnt + idx_in_bin)
			{
				const uint64_t cap_off = min_idx_cap - cum_cnt;
				idx_in_bin = (cap_off < (uint64_t)c_star - 1ULL) ? cap_off : ((uint64_t)c_star - 1ULL);
			}
		}
		st->threshold_idx = cum_cnt + idx_in_bin;
		st->nr_significant = st->filtered_size - st->threshold_idx;
		st->significant_weight = __uint_as_float(minb_star);
		st->ok = 1u;
		st->done = 1u;
		st->need_sub = 0u;
		return;
	}

	st->rank_mode = rank_mode ? 1u : 0u;
	st->cum_cnt = cum_cnt;
	st->cum_sum = cum_sum;
	st->prefix_mask = next_mask;
	st->prefix_val |= ((uint32_t)sb_star) << shift;
	st->need_sub = 1u;
}

inline D8Result computeThresholdAndArgMaxChained(
	AccPtr<float> &weights,
	bool filter_gt_zero,
	double adaptive_fraction,
	long int maximum_significants)
{
	D8Result res;
	res.ok = false;
	res.filtered_size = 0;
	res.zero_count = 0;
	res.threshold_idx = 0;
	res.nr_significant = 0;
	res.sum_weight = 0.0;
	res.significant_weight = 0.0f;
	res.max_val = 0.0f;
	res.max_idx = 0;

	const size_t n = weights.getSize();
	if (n == 0)
		return res;

	cudaStream_t stream = weights.getStream();
	int cur_dev = 0;
	cudaGetDevice(&cur_dev);
	D8ThreadScratch &sc = tlsScratch();
	sc.ensure(cur_dev);
	if (!sc.h_state)
		return res;

	const uint32_t grid = (uint32_t)std::min<size_t>((size_t)kMaxBlocks, (n + kThreads - 1) / kThreads);
	const size_t off_p1    = 0;
	const size_t off_sub   = (off_p1  + sizeof(D8Pass1ChainedGlobal) + 15ul) & ~size_t(15);
	const size_t off_state = (off_sub + sizeof(D8SubChainedGlobal)   + 15ul) & ~size_t(15);
	const size_t dev_bytes = off_state + sizeof(D8DeviceState);

	CudaCustomAllocator::Alloc *alloc = weights.getAllocator()->alloc(dev_bytes, stream, true);
	char *base = reinterpret_cast<char *>(alloc->getPtr());
	D8Pass1ChainedGlobal *d_p1    = reinterpret_cast<D8Pass1ChainedGlobal *>(base + off_p1);
	D8SubChainedGlobal   *d_sub   = reinterpret_cast<D8SubChainedGlobal *>(base + off_sub);
	D8DeviceState        *d_state = reinterpret_cast<D8DeviceState *>(base + off_state);

	d8_init_pass1_chained_kernel<<<1, 256, 0, stream>>>(d_p1, d_state, grid);
	d8_pass1_chained_kernel<<<grid, kThreads, 0, stream>>>(~weights, nullptr, 0u, n, d_p1);
	d8_resolve_pass1_kernel<<<1, 1, 0, stream>>>(
		d_p1, nullptr, 0u, n, filter_gt_zero ? 1 : 0, adaptive_fraction, maximum_significants, d_state);
	d8_init_sub_chained_kernel<<<1, 256, 0, stream>>>(d_state, d_sub);
	d8_subhist_chained_kernel<<<grid, kThreads, 0, stream>>>(~weights, d_state, 10, d_sub);
	d8_resolve_sub_kernel<<<1, 1, 0, stream>>>(d_sub, 0, 10, 0xFFFFFC00u, d_state);
	d8_init_sub_chained_kernel<<<1, 256, 0, stream>>>(d_state, d_sub);
	d8_subhist_chained_kernel<<<grid, kThreads, 0, stream>>>(~weights, d_state, 0, d_sub);
	d8_resolve_sub_kernel<<<1, 1, 0, stream>>>(d_sub, 1, 0, 0xFFFFFFFFu, d_state);

	cudaError_t ce = cudaGetLastError();
	if (ce == cudaSuccess)
		ce = cudaMemcpyAsync(sc.h_state, d_state, sizeof(D8DeviceState), cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess)
		ce = cudaStreamSynchronize(stream);
	weights.getAllocator()->free(alloc);
	if (ce != cudaSuccess)
	{
		cudaStreamSynchronize(stream);
		cudaGetLastError();
		return res;
	}

	const D8DeviceState &st = *sc.h_state;
	res.ok                 = (st.ok != 0u);
	res.filtered_size      = (size_t)st.filtered_size;
	res.zero_count         = (size_t)st.zcnt;
	res.threshold_idx      = (size_t)st.threshold_idx;
	res.nr_significant     = (size_t)st.nr_significant;
	res.sum_weight         = st.sum_weight;
	res.significant_weight = st.significant_weight;
	res.max_val            = st.max_val;
	res.max_idx            = (size_t)st.max_idx;
	return res;
}

inline D8Result computeThresholdAndArgMax(
	AccPtr<float> &weights,
	bool filter_gt_zero,
	double adaptive_fraction,
	long int maximum_significants)
{
	const int cm = chainMode();
	// Chained D8 uses a ~41 KiB shared-memory kernel; gate auto mode (cm == 1) to N >= 32768
	// so small local/Multi-Body search spaces keep full SM occupancy. Always exercise in cm == 2.
	if (cm == 0 || (cm == 1 && weights.getSize() < 32768))
		return computeThresholdAndArgMaxLegacy(weights, filter_gt_zero, adaptive_fraction, maximum_significants);

	D8Result res = computeThresholdAndArgMaxChained(weights, filter_gt_zero, adaptive_fraction, maximum_significants);
	if (cm == 2)
	{
		D8Result ref = computeThresholdAndArgMaxLegacy(weights, filter_gt_zero, adaptive_fraction, maximum_significants);
		if (res.ok != ref.ok)
			REPORT_ERROR("RELION_D10_CHAIN=2 D8 self-check FAILED: ok mismatch (chained=" +
			             std::to_string(res.ok ? 1 : 0) + " vs legacy=" + std::to_string(ref.ok ? 1 : 0) + ")");
		if (res.ok)
		{
			const double d_thresh = std::fabs((double)res.significant_weight - (double)ref.significant_weight);
			const double d_max    = std::fabs((double)res.max_val - (double)ref.max_val);
			const double d_sum    = std::fabs(res.sum_weight - ref.sum_weight);
			const double sum_tol  = 1e-12 * std::max(1.0, std::fabs(ref.sum_weight));
			if (res.filtered_size != ref.filtered_size ||
			    res.zero_count != ref.zero_count ||
			    res.threshold_idx != ref.threshold_idx ||
			    res.nr_significant != ref.nr_significant ||
			    res.max_idx != ref.max_idx ||
			    !std::isfinite(d_thresh) || d_thresh > 1e-6 ||
			    !std::isfinite(d_max) || d_max > 1e-6 ||
			    !std::isfinite(d_sum) || d_sum > sum_tol)
			{
				REPORT_ERROR("RELION_D10_CHAIN=2 D8 self-check FAILED: thresh_diff=" + std::to_string(d_thresh) +
				             " max_diff=" + std::to_string(d_max) +
				             " sum_diff=" + std::to_string(d_sum) +
				             " nr_sig=" + std::to_string(res.nr_significant) + "/" + std::to_string(ref.nr_significant) +
				             " max_idx=" + std::to_string(res.max_idx) + "/" + std::to_string(ref.max_idx));
			}
		}
	}
	return res;
}

} // namespace d8hist

#endif // D8_HIST_THRESH_CUH_
