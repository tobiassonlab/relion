// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#ifndef E1_BATCHED_FINE_CUH_
#define E1_BATCHED_FINE_CUH_

/*
 * RELION-5 Neon Version E (E1): Batched GPU Fine Pipeline + Zero-Sync D10->D8->Fine
 *
 * Collapses per-particle coarse D10 + D8 + compact (~7 host syncs per particle)
 * into a single device-chained batched pipeline for B <= 64 particles:
 *   1 sync (d_min + d_cand_cnt + d_p1)
 * + 0..2 batched syncs (d_sub only for active members needing stage 0/1 refinement)
 * + 1 sync (d_sig_cnt + best_pair + packed sig_pairs)
 *
 * Also provides:
 *   - runBatchedFineD8: batched Fine-pass D8 histogram thresholding + argmax
 *     with optional bundled d_weights_max[B] D2H in the exact same sync.
 *   - MicroTileArena: bounded RAII async device arena sized for b_sub = subTile()
 *     members' compacted FD1 shifted images or I86 shift tables, enabling
 *     ceil(B / b_sub) async tiles on cudaStreamPerThread with zero intermediate
 *     host syncs and zero allocator leaks.
 *
 * Runtime controls:
 *   RELION_E1_BATCH_FINE = 1 (default): enable E1 batched fine pipeline
 *                        = 0          : disable (use per-particle stageC)
 *                        = 2          : enable + live self-check vs single-particle stageC
 *   RELION_E1_SUBTILE    = 4 (default, clamped 1..8): micro-tile width b_sub
 *   RELION_E1_MAX_P      = auto (default, clamped >= 1): max coarse Fourier pixel count P
 *                          for standalone E1 (without global A2 or local E2 GEMM); dynamically
 *                          scales box cap [166..512] -> P in [14000..131584] to GPU SM count,
 *                          L2 cache, and free VRAM (forced to baseline 14000 under RELION_STOCK_PARITY=1)
 */

#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cfloat>
#include <vector>
#include <algorithm>
#include <limits>
#include <utility>

#include "src/acc/acc_ptr.h"
#include "src/acc/cuda/custom_allocator.cuh"
#include "src/acc/cuda/d8_hist_thresh.cuh"
#include "src/acc/cuda/d10_sparse_cand.cuh"
#include "src/acc/cuda/e2_local_batch.cuh"

namespace e1 {

// ---------------------------------------------------------------------------
// 1. Runtime environment controls
// ---------------------------------------------------------------------------

inline int mode()
{
	static const int m = []() {
		const char *e = std::getenv("RELION_E1_BATCH_FINE");
		return (e && *e) ? std::atoi(e) : 1;
	}();
	return m;
}

inline bool enabled()  { return mode() != 0; }
inline bool checking() { return mode() == 2; }

inline int subTile()
{
	static const int s = []() {
		const char *e = std::getenv("RELION_E1_SUBTILE");
		int v = (e && *e) ? std::atoi(e) : 4;
		if (v < 1) v = 1;
		if (v > 8) v = 8;
		return v;
	}();
	return s;
}

inline long maxStandaloneP()
{
	return e2::e1MaxStandaloneP(-1);
}

constexpr int kE1Threads = 256;
constexpr int kE1MaxBatch = 64;
constexpr unsigned kE1MaxCompactShifts = 256;

// ---------------------------------------------------------------------------
// 2. Device descriptor & telemetry structs (POD)
// ---------------------------------------------------------------------------

struct BatchedD10Desc
{
	uint32_t     slice_off;
	uint32_t     n_slices;
	size_t       total_n;
	size_t       ori_base;
	size_t       nr_trans;
	uint32_t     iclass_min;
	const float *pdf_ori;
	const bool  *pdf_ori_zero;
	const float *pdf_off;
	const bool  *pdf_off_zero;
	uint32_t     cand_off;
	uint32_t     cand_cap;
};

struct D8SubTask
{
	int          b;
	const float *weights_ptr;
	size_t       n;
	uint32_t     prefix_mask;
	uint32_t     prefix_val;
	int          shift;
};

struct BatchedCompactDesc
{
	uint32_t cand_off;
	uint32_t cand_cnt;
	uint32_t sig_off;
	uint32_t sig_cap;
	float    sig_weight;
	uint32_t best_idx;
};

struct CompactShiftList
{
	unsigned n;
	unsigned short t[kE1MaxCompactShifts];
};

struct E1BatchStats
{
	int syncs = 0;
	int subhist_stages = 0;
	int n_ok = 0;
	int n_fallback = 0;
};

// ---------------------------------------------------------------------------
// 3. Device-chained Batched D10 + Batched D8 + Compact + Compact-FD1 Kernels
// ---------------------------------------------------------------------------

static __global__ void __launch_bounds__(kE1Threads)
e1_init_coarse_batched_kernel(
	d10cand::D10MinState * __restrict__ d_min,
	uint32_t * __restrict__ d_cand_cnt,
	d8hist::D8Pass1Global * __restrict__ d_p1,
	uint32_t p1_blocks)
{
	const int b = blockIdx.x;
	const int tid = threadIdx.x;
	d8hist::D8Pass1Global *g = &d_p1[b];
	for (int bin = tid; bin < d8hist::kBins1; bin += kE1Threads)
	{
		g->cnt[bin]  = 0u;
		g->sum[bin]  = 0.0;
		g->minb[bin] = 0xFFFFFFFFu;
	}
	if (tid == 0)
	{
		d_min[b].min_diff2 = INFINITY;
		d_min[b].best_e    = INFINITY;
		d_min[b].valid_any = 0u;
		d_min[b].nonfinite = 0u;
		d_cand_cnt[b]      = 0u;
		g->zcnt            = 0u;
		g->nonfinite       = 0u;
		g->nblocks         = p1_blocks;
		g->pad             = 0u;
	}
	if (tid < d8hist::kMaxBlocks)
	{
		g->blk_maxv[tid] = -INFINITY;
		g->blk_maxi[tid] = 0ULL;
	}
}

static __global__ void __launch_bounds__(kE1Threads)
d8_init_pass1_batched_kernel(
	d8hist::D8Pass1Global * __restrict__ d_p1,
	uint32_t nblocks)
{
	const int b = blockIdx.x;
	const int tid = threadIdx.x;
	d8hist::D8Pass1Global *g = &d_p1[b];
	for (int bin = tid; bin < d8hist::kBins1; bin += kE1Threads)
	{
		g->cnt[bin]  = 0u;
		g->sum[bin]  = 0.0;
		g->minb[bin] = 0xFFFFFFFFu;
	}
	if (tid == 0)
	{
		g->zcnt      = 0u;
		g->nonfinite = 0u;
		g->nblocks   = nblocks;
		g->pad       = 0u;
	}
	if (tid < d8hist::kMaxBlocks)
	{
		g->blk_maxv[tid] = -INFINITY;
		g->blk_maxi[tid] = 0ULL;
	}
}

static __global__ void __launch_bounds__(kE1Threads)
d8_init_sub_batched_kernel(d8hist::D8SubGlobal * __restrict__ d_sub)
{
	const int a = blockIdx.x;
	d8hist::D8SubGlobal *g = &d_sub[a];
	for (int bin = threadIdx.x; bin < d8hist::kBinsSub; bin += kE1Threads)
	{
		g->cnt[bin]  = 0u;
		g->sum[bin]  = 0.0;
		g->minb[bin] = 0xFFFFFFFFu;
	}
}

// Batched D10 min_diff2 / best_e reduction: grid = dim3(blocks_per_part, B), block = 256.
// Uses exact same arithmetic as d10cand::d10_find_min_e_kernel.
static __global__ void __launch_bounds__(kE1Threads)
d10_find_min_e_batched_kernel(
	const d10cand::ClassSlice * __restrict__ slices,
	const size_t * __restrict__ slice_offsets,
	const BatchedD10Desc * __restrict__ descs,
	d10cand::D10MinState * __restrict__ d_min)
{
	const int b = blockIdx.y;
	const BatchedD10Desc desc = descs[b];
	if (desc.n_slices == 0u || desc.total_n == 0 || desc.nr_trans == 0 ||
	    (size_t)blockIdx.x * (size_t)kE1Threads >= desc.total_n)
		return;

	__shared__ float s_min_d2[kE1Threads / 32];
	__shared__ float s_min_e[kE1Threads / 32];
	__shared__ uint32_t s_valid;
	__shared__ uint32_t s_nf;

	const int tid = threadIdx.x;
	if (tid == 0) { s_valid = 0u; s_nf = 0u; }
	__syncthreads();

	float my_d2 = INFINITY;
	float my_e  = INFINITY;
	uint32_t my_valid = 0u;
	uint32_t my_nf    = 0u;

	const int n_slices = (int)desc.n_slices;
	const uint32_t soff = desc.slice_off;
	const size_t total_n = desc.total_n;
	const size_t nr_trans = desc.nr_trans;
	const size_t ori_base = desc.ori_base;
	const uint32_t iclass_min = desc.iclass_min;
	const float *pdf_ori = desc.pdf_ori;
	const bool  *pdf_ori_zero = desc.pdf_ori_zero;
	const float *pdf_off = desc.pdf_off;
	const bool  *pdf_off_zero = desc.pdf_off_zero;

	const size_t stride = (size_t)gridDim.x * (size_t)kE1Threads;
	for (size_t g = (size_t)blockIdx.x * (size_t)kE1Threads + (size_t)tid; g < total_n; g += stride)
	{
		int lo = 0, hi = n_slices - 1;
		while (lo < hi)
		{
			const int mid = (lo + hi + 1) >> 1;
			if (slice_offsets[soff + (uint32_t)mid] <= g) lo = mid;
			else hi = mid - 1;
		}
		const d10cand::ClassSlice &sl = slices[soff + (uint32_t)lo];
		const size_t loc = g - slice_offsets[soff + (uint32_t)lo];
		const float d2 = sl.d_allWeights[loc];
		if (!isfinite(d2)) { my_nf = 1u; continue; }
		if (d2 < my_d2) my_d2 = d2;

		const size_t o = loc / nr_trans;
		const size_t t = loc - o * nr_trans;
		const size_t ioc = (size_t)sl.d_iorientclasses[o];
		const size_t ori_idx = ioc - ori_base;
		const size_t off_idx = (size_t)(sl.iclass - iclass_min) * nr_trans + t;
		if (!pdf_ori_zero[ori_idx] && !pdf_off_zero[off_idx])
		{
			const float e = d2 - pdf_ori[ori_idx] - pdf_off[off_idx];
			if (isfinite(e))
			{
				if (e < my_e) my_e = e;
				my_valid = 1u;
			}
			else
				my_nf = 1u;
		}
	}

	for (int off = 16; off > 0; off >>= 1)
	{
		const float od2 = __shfl_down_sync(0xffffffffu, my_d2, off);
		const float oe  = __shfl_down_sync(0xffffffffu, my_e, off);
		if (od2 < my_d2) my_d2 = od2;
		if (oe  < my_e)  my_e  = oe;
	}
	if ((tid & 31) == 0)
	{
		s_min_d2[tid >> 5] = my_d2;
		s_min_e[tid >> 5]  = my_e;
	}
	if (my_valid) atomicOr(&s_valid, 1u);
	if (my_nf)    atomicOr(&s_nf, 1u);
	__syncthreads();

	if (tid == 0)
	{
		float bd2 = s_min_d2[0], be = s_min_e[0];
		for (int w = 1; w < kE1Threads / 32; w++)
		{
			if (s_min_d2[w] < bd2) bd2 = s_min_d2[w];
			if (s_min_e[w]  < be)  be  = s_min_e[w];
		}
		if (isfinite(bd2)) d10cand::atomicMinFloat(&d_min[b].min_diff2, bd2);
		if (isfinite(be))  d10cand::atomicMinFloat(&d_min[b].best_e, be);
		if (s_valid) atomicOr(&d_min[b].valid_any, 1u);
		if (s_nf)    atomicOr(&d_min[b].nonfinite, 1u);
	}
}

// ZERO-SYNC batched candidate extraction: reads d_min[b] directly on GPU.
// Clamps writes to cand_cap while still incrementing d_cand_cnt[b] so overflow is detected.
static __global__ void __launch_bounds__(kE1Threads)
d10_extract_cands_batched_kernel(
	const d10cand::ClassSlice * __restrict__ slices,
	const size_t * __restrict__ slice_offsets,
	const BatchedD10Desc * __restrict__ descs,
	const d10cand::D10MinState * __restrict__ d_min,
	float win_W,
	uint32_t * __restrict__ d_cand_cnt,
	d10cand::CandPair * __restrict__ d_cands,
	float * __restrict__ d_cand_w)
{
	const int b = blockIdx.y;
	const d10cand::D10MinState ms = d_min[b];
	if (ms.nonfinite != 0u || ms.valid_any == 0u ||
	    !isfinite(ms.min_diff2) || !isfinite(ms.best_e))
		return;

	const BatchedD10Desc desc = descs[b];
	if (desc.n_slices == 0u || desc.total_n == 0 || desc.nr_trans == 0 || desc.cand_cap == 0u ||
	    (size_t)blockIdx.x * (size_t)kE1Threads >= desc.total_n)
		return;

	const float best_e = ms.best_e;
	const int n_slices = (int)desc.n_slices;
	const uint32_t soff = desc.slice_off;
	const size_t total_n = desc.total_n;
	const size_t nr_trans = desc.nr_trans;
	const size_t ori_base = desc.ori_base;
	const uint32_t iclass_min = desc.iclass_min;
	const float *pdf_ori = desc.pdf_ori;
	const bool  *pdf_ori_zero = desc.pdf_ori_zero;
	const float *pdf_off = desc.pdf_off;
	const bool  *pdf_off_zero = desc.pdf_off_zero;
	const uint32_t cand_off = desc.cand_off;
	const uint32_t cand_cap = desc.cand_cap;

	const size_t stride = (size_t)gridDim.x * (size_t)kE1Threads;
	for (size_t g = (size_t)blockIdx.x * (size_t)kE1Threads + (size_t)threadIdx.x; g < total_n; g += stride)
	{
		int lo = 0, hi = n_slices - 1;
		while (lo < hi)
		{
			const int mid = (lo + hi + 1) >> 1;
			if (slice_offsets[soff + (uint32_t)mid] <= g) lo = mid;
			else hi = mid - 1;
		}
		const d10cand::ClassSlice &sl = slices[soff + (uint32_t)lo];
		const size_t loc = g - slice_offsets[soff + (uint32_t)lo];
		const size_t o = loc / nr_trans;
		const size_t t = loc - o * nr_trans;
		const size_t ioc = (size_t)sl.d_iorientclasses[o];
		const size_t ori_idx = ioc - ori_base;
		const size_t off_idx = (size_t)(sl.iclass - iclass_min) * nr_trans + t;
		if (!pdf_ori_zero[ori_idx] && !pdf_off_zero[off_idx])
		{
			const float e = sl.d_allWeights[loc] - pdf_ori[ori_idx] - pdf_off[off_idx];
			const float de = e - best_e;
			if (de <= win_W)
			{
				const float a = 50.0f - de;
				const float w = (a < -88.0f) ? 0.0f : expf(a);
				if (w > 0.0f)
				{
					const uint32_t pos = atomicAdd(&d_cand_cnt[b], 1u);
					if (pos < cand_cap)
					{
						const size_t dst = (size_t)cand_off + (size_t)pos;
						d_cands[dst].iorientclass = (uint32_t)ioc;
						d_cands[dst].itrans = (uint32_t)t;
						d_cand_w[dst] = w;
					}
				}
			}
		}
	}
}

// ZERO-SYNC batched D8 Pass 1 histogram + fused ArgMax: grid = dim3(blocks_per_part, B), block = 256.
// Supports BOTH:
//   - Chained D10 coarse mode: d_counts != nullptr, d_caps != nullptr, d_weights_flat + d_offsets[b]
//     (skips member b cleanly if cnt == 0 || cnt > cap).
//   - Batched Fine D8 mode: d_sizes != nullptr, d_weight_ptrs[b] (or d_weights_flat + d_offsets[b]),
//     plus optional bundled d_wmax_ptrs[b] -> d_wmax_out[b] gather in the exact same sync.
static __global__ void __launch_bounds__(kE1Threads)
d8_pass1_batched_kernel(
	const float * const * __restrict__ d_weight_ptrs,
	const float * __restrict__ d_weights_flat,
	const size_t * __restrict__ d_offsets,
	const uint32_t * __restrict__ d_counts,
	const uint32_t * __restrict__ d_caps,
	const size_t * __restrict__ d_sizes,
	d8hist::D8Pass1Global * __restrict__ d_p1,
	const float * const * __restrict__ d_wmax_ptrs = nullptr,
	float * __restrict__ d_wmax_out = nullptr)
{
	const int b = blockIdx.y;
	const int tid = threadIdx.x;

	if (blockIdx.x == 0 && tid == 0 && d_wmax_ptrs != nullptr && d_wmax_out != nullptr)
	{
		const float *wp = d_wmax_ptrs[b];
		d_wmax_out[b] = (wp != nullptr) ? *wp : 0.0f;
	}

	size_t n = 0;
	if (d_counts != nullptr)
	{
		const uint32_t cnt = d_counts[b];
		if (cnt == 0u || (d_caps != nullptr && cnt > d_caps[b]))
			return;
		n = (size_t)cnt;
	}
	else
	{
		n = d_sizes[b];
		if (n == 0)
			return;
	}

	if ((size_t)blockIdx.x * (size_t)kE1Threads >= n)
		return;

	const float *weights = (d_weight_ptrs != nullptr)
		? d_weight_ptrs[b]
		: (d_weights_flat + (d_offsets != nullptr ? d_offsets[b] : 0));
	if (weights == nullptr)
		return;

	d8hist::D8Pass1Global *g = &d_p1[b];

	__shared__ uint32_t s_cnt[d8hist::kBins1];
	__shared__ double   s_sum[d8hist::kBins1];
	__shared__ uint32_t s_minb[d8hist::kBins1];
	__shared__ uint32_t s_zcnt;
	__shared__ uint32_t s_nonfinite;
	__shared__ float    s_wmaxv[kE1Threads / 32];
	__shared__ uint64_t s_wmaxi[kE1Threads / 32];

	for (int bin = tid; bin < d8hist::kBins1; bin += kE1Threads)
	{
		s_cnt[bin]  = 0u;
		s_sum[bin]  = 0.0;
		s_minb[bin] = 0xFFFFFFFFu;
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

	const size_t stride = (size_t)gridDim.x * (size_t)kE1Threads;
	for (size_t i = (size_t)blockIdx.x * (size_t)kE1Threads + (size_t)tid; i < n; i += stride)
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
		for (int w = 1; w < kE1Threads / 32; w++)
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

	for (int bin = tid; bin < d8hist::kBins1; bin += kE1Threads)
	{
		const uint32_t c = s_cnt[bin];
		if (c > 0u)
		{
			atomicAdd(&g->cnt[bin], c);
			atomicAdd(&g->sum[bin], s_sum[bin]);
			atomicMin(&g->minb[bin], s_minb[bin]);
		}
	}
}

// Batched D8 sub-histogram refinement: grid = dim3(blocks_per_part, n_active), block = 256.
static __global__ void __launch_bounds__(kE1Threads)
d8_subhist_batched_kernel(
	const D8SubTask * __restrict__ d_sub_tasks,
	d8hist::D8SubGlobal * __restrict__ d_sub)
{
	const int a = blockIdx.y;
	const D8SubTask task = d_sub_tasks[a];
	if (task.n == 0 || task.weights_ptr == nullptr ||
	    (size_t)blockIdx.x * (size_t)kE1Threads >= task.n)
		return;

	__shared__ uint32_t s_cnt[d8hist::kBinsSub];
	__shared__ double   s_sum[d8hist::kBinsSub];
	__shared__ uint32_t s_minb[d8hist::kBinsSub];

	const int tid = threadIdx.x;
	for (int bin = tid; bin < d8hist::kBinsSub; bin += kE1Threads)
	{
		s_cnt[bin]  = 0u;
		s_sum[bin]  = 0.0;
		s_minb[bin] = 0xFFFFFFFFu;
	}
	__syncthreads();

	uint32_t prev_bin = 0xFFFFFFFFu;
	uint32_t run_c = 0u;
	double   run_s = 0.0;
	uint32_t run_minb = 0xFFFFFFFFu;

	const float *weights = task.weights_ptr;
	const size_t n = task.n;
	const uint32_t prefix_mask = task.prefix_mask;
	const uint32_t prefix_val = task.prefix_val;
	const int shift = task.shift;

	const size_t stride = (size_t)gridDim.x * (size_t)kE1Threads;
	for (size_t i = (size_t)blockIdx.x * (size_t)kE1Threads + (size_t)tid; i < n; i += stride)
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

	d8hist::D8SubGlobal *g = &d_sub[a];
	for (int bin = tid; bin < d8hist::kBinsSub; bin += kE1Threads)
	{
		const uint32_t c = s_cnt[bin];
		if (c > 0u)
		{
			atomicAdd(&g->cnt[bin], c);
			atomicAdd(&g->sum[bin], s_sum[bin]);
			atomicMin(&g->minb[bin], s_minb[bin]);
		}
	}
}

// Batched D10 significant-pair compaction + best_pair GPU extraction:
// grid = dim3(blocks_per_part, B), block = 256.
static __global__ void __launch_bounds__(kE1Threads)
d10_compact_sig_batched_kernel(
	const d10cand::CandPair * __restrict__ d_cands,
	const float * __restrict__ d_cand_w,
	const BatchedCompactDesc * __restrict__ descs,
	uint32_t * __restrict__ d_sig_cnt,
	d10cand::CandPair * __restrict__ d_sig_out,
	d10cand::CandPair * __restrict__ d_best_pair)
{
	const int b = blockIdx.y;
	const BatchedCompactDesc cd = descs[b];
	if (cd.cand_cnt == 0u)
		return;

	if (blockIdx.x == 0 && threadIdx.x == 0 && cd.best_idx < cd.cand_cnt)
		d_best_pair[b] = d_cands[(size_t)cd.cand_off + (size_t)cd.best_idx];

	if ((size_t)blockIdx.x * (size_t)kE1Threads >= (size_t)cd.cand_cnt)
		return;

	const size_t stride = (size_t)gridDim.x * (size_t)kE1Threads;
	for (size_t i = (size_t)blockIdx.x * (size_t)kE1Threads + (size_t)threadIdx.x; i < (size_t)cd.cand_cnt; i += stride)
	{
		const size_t src = (size_t)cd.cand_off + i;
		if (d_cand_w[src] >= cd.sig_weight)
		{
			const uint32_t pos = atomicAdd(&d_sig_cnt[b], 1u);
			if (pos < cd.sig_cap)
				d_sig_out[(size_t)cd.sig_off + (size_t)pos] = d_cands[src];
		}
	}
}

// Compacted FD1 2D shift precomputation: writes ONLY active `list.n` translations
// densely at slot `0 .. list.n - 1` (g_shifted_compact[2 * (slot * image_size + pixel)]),
// bounding MicroTileArena VRAM to `b_sub * 2 * sl.n * image_size * sizeof(XFLOAT)`.
static __global__ void cuda_kernel_shift_images_2d_compact(
	const XFLOAT * __restrict__ g_imgs_real,
	const XFLOAT * __restrict__ g_imgs_imag,
	const XFLOAT * __restrict__ trans_x,
	const XFLOAT * __restrict__ trans_y,
	XFLOAT * __restrict__ g_shifted_compact,
	unsigned image_size,
	const CompactShiftList list,
	int imgX, int imgY, int maxR)
{
	const unsigned pixel = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned slot = blockIdx.y;
	if (pixel >= image_size || slot >= list.n)
		return;
	const unsigned itrans = list.t[slot];
	int x = (int)(pixel % (unsigned)imgX);
	int y = (int)(pixel / (unsigned)imgX);
	if (y > maxR)
	{
		if (y >= imgY - maxR)
			y = y - imgY;
		else
			x = maxR;
	}
	const XFLOAT img_real = g_imgs_real[pixel];
	const XFLOAT img_imag = g_imgs_imag[pixel];
	const XFLOAT tx = trans_x[itrans];
	const XFLOAT ty = trans_y[itrans];
	XFLOAT s, c;
#ifdef ACC_DOUBLE_PRECISION
	sincos((XFLOAT)x * tx + (XFLOAT)y * ty, &s, &c);
#else
	sincosf((XFLOAT)x * tx + (XFLOAT)y * ty, &s, &c);
#endif
	const size_t o = 2 * ((size_t)slot * (size_t)image_size + (size_t)pixel);
	g_shifted_compact[o]     = c * img_real - s * img_imag;
	g_shifted_compact[o + 1] = c * img_imag + s * img_real;
}

// Pointer-based compacted FD1 shift kernel (for sl.n > kE1MaxCompactShifts).
static __global__ void cuda_kernel_shift_images_2d_compact_ptr(
	const XFLOAT * __restrict__ g_imgs_real,
	const XFLOAT * __restrict__ g_imgs_imag,
	const XFLOAT * __restrict__ trans_x,
	const XFLOAT * __restrict__ trans_y,
	const uint16_t * __restrict__ d_active_t,
	unsigned n_active,
	XFLOAT * __restrict__ g_shifted_compact,
	unsigned image_size,
	int imgX, int imgY, int maxR)
{
	const unsigned pixel = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned slot = blockIdx.y;
	if (pixel >= image_size || slot >= n_active)
		return;
	const unsigned itrans = (unsigned)d_active_t[slot];
	int x = (int)(pixel % (unsigned)imgX);
	int y = (int)(pixel / (unsigned)imgX);
	if (y > maxR)
	{
		if (y >= imgY - maxR)
			y = y - imgY;
		else
			x = maxR;
	}
	const XFLOAT img_real = g_imgs_real[pixel];
	const XFLOAT img_imag = g_imgs_imag[pixel];
	const XFLOAT tx = trans_x[itrans];
	const XFLOAT ty = trans_y[itrans];
	XFLOAT s, c;
#ifdef ACC_DOUBLE_PRECISION
	sincos((XFLOAT)x * tx + (XFLOAT)y * ty, &s, &c);
#else
	sincosf((XFLOAT)x * tx + (XFLOAT)y * ty, &s, &c);
#endif
	const size_t o = 2 * ((size_t)slot * (size_t)image_size + (size_t)pixel);
	g_shifted_compact[o]     = c * img_real - s * img_imag;
	g_shifted_compact[o + 1] = c * img_imag + s * img_real;
}

// ---------------------------------------------------------------------------
// 4. Thread-local pinned host scratch (keyed by CUDA device)
// ---------------------------------------------------------------------------

struct E1HostScratch
{
	int dev = -1;
	size_t cap_batch = 0;
	size_t cap_sig = 0;
	size_t cap_slices = 0;

	d10cand::D10MinState  *h_min           = nullptr;
	uint32_t              *h_cand_cnt      = nullptr;
	d8hist::D8Pass1Global *h_p1            = nullptr;
	d8hist::D8SubGlobal   *h_sub           = nullptr;
	uint32_t              *h_sig_cnt       = nullptr;
	d10cand::CandPair     *h_best_pair     = nullptr;
	float                 *h_wmax          = nullptr;

	BatchedD10Desc        *h_d10_descs     = nullptr;
	size_t                *h_cand_offs     = nullptr;
	uint32_t              *h_cand_caps     = nullptr;
	D8SubTask             *h_sub_tasks     = nullptr;
	BatchedCompactDesc    *h_compact_descs = nullptr;
	const float          **h_fine_ptrs     = nullptr;
	size_t                *h_fine_sizes    = nullptr;
	const float          **h_wmax_ptrs     = nullptr;

	d10cand::CandPair     *h_sig_out       = nullptr;
	d10cand::ClassSlice   *h_slices        = nullptr;
	size_t                *h_slice_offs    = nullptr;

	static bool allocPinned(void **ptr, size_t bytes)
	{
		if (cudaHostAlloc(ptr, bytes, cudaHostAllocDefault) != cudaSuccess)
		{
			cudaGetLastError();
			*ptr = nullptr;
			return false;
		}
		return true;
	}

	bool ensureBatch(int cur_dev, size_t req_batch)
	{
		const size_t need = std::max<size_t>(req_batch, (size_t)kE1MaxBatch);
		if (dev == cur_dev && cap_batch >= need && h_p1 != nullptr)
			return true;
		if (dev != cur_dev)
			releaseAll();
		else
			releaseBatch();
		dev = cur_dev;
		bool ok = true;
		ok &= allocPinned((void **)&h_min,           need * sizeof(d10cand::D10MinState));
		ok &= allocPinned((void **)&h_cand_cnt,      need * sizeof(uint32_t));
		ok &= allocPinned((void **)&h_p1,            need * sizeof(d8hist::D8Pass1Global));
		ok &= allocPinned((void **)&h_sub,           need * sizeof(d8hist::D8SubGlobal));
		ok &= allocPinned((void **)&h_sig_cnt,       need * sizeof(uint32_t));
		ok &= allocPinned((void **)&h_best_pair,     need * sizeof(d10cand::CandPair));
		ok &= allocPinned((void **)&h_wmax,          need * sizeof(float));
		ok &= allocPinned((void **)&h_d10_descs,     need * sizeof(BatchedD10Desc));
		ok &= allocPinned((void **)&h_cand_offs,     need * sizeof(size_t));
		ok &= allocPinned((void **)&h_cand_caps,     need * sizeof(uint32_t));
		ok &= allocPinned((void **)&h_sub_tasks,     need * sizeof(D8SubTask));
		ok &= allocPinned((void **)&h_compact_descs, need * sizeof(BatchedCompactDesc));
		ok &= allocPinned((void **)&h_fine_ptrs,     need * sizeof(const float *));
		ok &= allocPinned((void **)&h_fine_sizes,    need * sizeof(size_t));
		ok &= allocPinned((void **)&h_wmax_ptrs,     need * sizeof(const float *));
		if (!ok)
		{
			releaseBatch();
			return false;
		}
		cap_batch = need;
		return true;
	}

	bool ensureSlices(int cur_dev, size_t req_slices)
	{
		if (req_slices == 0) return true;
		const size_t need = std::max<size_t>(req_slices, (size_t)256);
		if (dev == cur_dev && cap_slices >= need && h_slices != nullptr)
			return true;
		const size_t old_cap = cap_slices;
		releaseSlices();
		size_t target = (old_cap == 0) ? need : std::max(need, old_cap * 2);
		bool ok = allocPinned((void **)&h_slices, target * sizeof(d10cand::ClassSlice)) &&
		          allocPinned((void **)&h_slice_offs, target * sizeof(size_t));
		if (!ok)
		{
			releaseSlices();
			return false;
		}
		cap_slices = target;
		return true;
	}

	bool ensureSig(int cur_dev, size_t req_sig)
	{
		if (req_sig == 0) return true;
		if (dev == cur_dev && cap_sig >= req_sig && h_sig_out != nullptr)
			return true;
		const size_t old_cap = cap_sig;
		releaseSig();
		size_t target = std::max<size_t>(req_sig, (size_t)65536);
		if (old_cap > 0 && target < old_cap * 2)
			target = old_cap * 2;
		if (!allocPinned((void **)&h_sig_out, target * sizeof(d10cand::CandPair)))
		{
			if (target > req_sig && allocPinned((void **)&h_sig_out, req_sig * sizeof(d10cand::CandPair)))
			{
				cap_sig = req_sig;
				return true;
			}
			releaseSig();
			return false;
		}
		cap_sig = target;
		return true;
	}

	void releaseBatch()
	{
		auto fh = [](auto *&p) { if (p) { cudaFreeHost(p); p = nullptr; } };
		fh(h_min); fh(h_cand_cnt); fh(h_p1); fh(h_sub);
		fh(h_sig_cnt); fh(h_best_pair); fh(h_wmax);
		fh(h_d10_descs); fh(h_cand_offs); fh(h_cand_caps);
		fh(h_sub_tasks); fh(h_compact_descs);
		fh(h_fine_ptrs); fh(h_fine_sizes); fh(h_wmax_ptrs);
		cap_batch = 0;
	}

	void releaseSlices()
	{
		if (h_slices)     { cudaFreeHost(h_slices);     h_slices = nullptr; }
		if (h_slice_offs) { cudaFreeHost(h_slice_offs); h_slice_offs = nullptr; }
		cap_slices = 0;
	}

	void releaseSig()
	{
		if (h_sig_out) { cudaFreeHost(h_sig_out); h_sig_out = nullptr; }
		cap_sig = 0;
	}

	void releaseAll()
	{
		int prev_dev = -1;
		cudaError_t err = cudaGetDevice(&prev_dev);
		if (err == cudaErrorCudartUnloading)
		{
			h_min = nullptr; h_cand_cnt = nullptr; h_p1 = nullptr; h_sub = nullptr;
			h_sig_cnt = nullptr; h_best_pair = nullptr; h_wmax = nullptr;
			h_d10_descs = nullptr; h_cand_offs = nullptr; h_cand_caps = nullptr;
			h_sub_tasks = nullptr; h_compact_descs = nullptr;
			h_fine_ptrs = nullptr; h_fine_sizes = nullptr; h_wmax_ptrs = nullptr;
			h_slices = nullptr; h_slice_offs = nullptr; h_sig_out = nullptr;
			cap_batch = 0; cap_slices = 0; cap_sig = 0;
			dev = -1;
			return;
		}
		if (err != cudaSuccess)
		{
			cudaGetLastError();
			prev_dev = -1;
		}
		bool switched = false;
		if (dev >= 0 && dev != prev_dev)
		{
			if (cudaSetDevice(dev) == cudaSuccess)
				switched = true;
			else
				cudaGetLastError();
		}
		releaseBatch();
		releaseSlices();
		releaseSig();
		if (switched && prev_dev >= 0)
			cudaSetDevice(prev_dev);
		dev = -1;
		cudaGetLastError();
	}

	~E1HostScratch() { releaseAll(); }
};

inline E1HostScratch &tlsScratch()
{
	static thread_local E1HostScratch s;
	return s;
}

// Internal RAII guard: stream-ordered freeWhenReady prevents async UAF across OpenMP threads
// if unwinding occurs before cudaStreamSynchronize(stream).
struct ScopedAlloc
{
	CudaCustomAllocator *alloc = nullptr;
	CudaCustomAllocator::Alloc *a = nullptr;
	cudaStream_t stream_ = cudaStreamPerThread;

	ScopedAlloc() = default;
	ScopedAlloc(CudaCustomAllocator *al, size_t bytes, cudaStream_t stream)
		: alloc(al), stream_(stream)
	{
		if (al && bytes > 0)
			a = al->alloc(bytes, stream, true);
	}
	ScopedAlloc(const ScopedAlloc &) = delete;
	ScopedAlloc &operator=(const ScopedAlloc &) = delete;
	~ScopedAlloc() { reset(); }

	void reset()
	{
		if (alloc && a)
			alloc->freeWhenReady(a, stream_);
		a = nullptr;
	}
	unsigned char *ptr() const { return a ? a->getPtr() : nullptr; }
	bool valid() const { return a != nullptr; }
};

inline size_t align16(size_t n) { return (n + 15ul) & ~size_t(15); }

inline int chooseBlocksPerPart(size_t max_n, int B, bool is_hist)
{
	if (max_n == 0)
		return 1;
	const size_t natural = (max_n + (size_t)kE1Threads - 1) / (size_t)kE1Threads;
	const int max_cap = is_hist ? d8hist::kMaxBlocks : d10cand::kD10MaxBlocks;
	const int target_total = is_hist ? 256 : 512;
	const int per_part_cap = std::max(1, std::min(max_cap, target_total / std::max(1, B)));
	return (int)std::max<size_t>(1, std::min<size_t>((size_t)per_part_cap, natural));
}

// ---------------------------------------------------------------------------
// 5. Shared host D8 Pass 1 + batched sub-histogram refinement engine
// ---------------------------------------------------------------------------

namespace detail {

struct D8MemberState
{
	bool     active = false;      // needs stage 0/1 subhist refinement
	bool     filter_gt_zero = false;
	bool     rank_mode = false;
	size_t   n = 0;
	const float *d_weights = nullptr;
	size_t   cum_cnt = 0;         // count of elements strictly below current bin/subbin
	double   cum_sum = 0.0;
	double   target = 0.0;
	size_t   min_idx_cap = 0;
	uint32_t prefix_mask = 0u;
	uint32_t prefix_val = 0u;
	uint32_t final_bits = 0u;
	size_t   exact_ge_count = 0;  // exact count of positive elements >= significant_weight
};

inline void evalPass1Member(
	const d8hist::D8Pass1Global &p1,
	size_t n,
	const float *d_weights,
	bool filter_gt_zero,
	double adaptive_fraction,
	long int maximum_significants,
	d8hist::D8Result &res,
	D8MemberState &st)
{
	res.ok = false;
	res.filtered_size = 0;
	res.zero_count = 0;
	res.threshold_idx = 0;
	res.nr_significant = 0;
	res.sum_weight = 0.0;
	res.significant_weight = 0.0f;
	res.max_val = 0.0f;
	res.max_idx = 0;
	st = D8MemberState();
	st.filter_gt_zero = filter_gt_zero;
	st.n = n;
	st.d_weights = d_weights;

	if (n == 0 || p1.nonfinite != 0u)
		return;

	const uint32_t nblocks = std::min<uint32_t>(p1.nblocks, (uint32_t)d8hist::kMaxBlocks);
	if (nblocks == 0u)
		return;

	// ArgMax across blocks (lowest-index tie-break)
	float best_v = p1.blk_maxv[0];
	uint64_t best_i = p1.blk_maxi[0];
	for (uint32_t k = 1; k < nblocks; k++)
	{
		const float bv = p1.blk_maxv[k];
		const uint64_t bi = p1.blk_maxi[k];
		if (bv > best_v || (bv == best_v && bi < best_i))
		{
			best_v = bv;
			best_i = bi;
		}
	}
	res.max_val = best_v;
	res.max_idx = (size_t)best_i;
	res.zero_count = (size_t)p1.zcnt;

	size_t pos_count = 0;
	double total_sum = 0.0;
	int first_pos_bin = -1;
	for (int bin = 0; bin < d8hist::kBins1; bin++)
	{
		const uint32_t c = p1.cnt[bin];
		if (c > 0u)
		{
			if (first_pos_bin < 0) first_pos_bin = bin;
			pos_count += (size_t)c;
			total_sum += p1.sum[bin];
		}
	}

	res.filtered_size = filter_gt_zero ? pos_count : n;
	res.sum_weight = total_sum;

	if ((filter_gt_zero && pos_count == 0) || (!filter_gt_zero && total_sum == 0.0))
	{
		res.ok = true;
		st.exact_ge_count = 0;
		return;
	}

	const double target = (1.0 - adaptive_fraction) * total_sum;
	const size_t min_idx_cap = (maximum_significants > 0 && res.filtered_size > (size_t)maximum_significants)
		? (res.filtered_size - (size_t)maximum_significants)
		: 0;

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
				: d8hist::uintBitsToFloat(p1.minb[first_pos_bin]);
			res.ok = true;
			st.exact_ge_count = res.filtered_size;
			return;
		}
		rank_mode = true;
	}

	if (rank_mode && !filter_gt_zero && min_idx_cap < res.zero_count)
	{
		res.threshold_idx = min_idx_cap;
		res.nr_significant = res.filtered_size - min_idx_cap;
		res.significant_weight = 0.0f;
		res.ok = true;
		st.exact_ge_count = res.filtered_size;
		return;
	}

	size_t cum_cnt = filter_gt_zero ? 0 : res.zero_count;
	double cum_sum = 0.0;
	int b_star = -1;
	for (int bin = 0; bin < d8hist::kBins1; bin++)
	{
		const uint32_t c = p1.cnt[bin];
		if (c == 0u) continue;
		const size_t next_cnt = cum_cnt + (size_t)c;
		const double next_sum = cum_sum + p1.sum[bin];
		if (!rank_mode && next_sum > target)
		{
			b_star = bin;
			break;
		}
		if (rank_mode && next_cnt > target_rank)
		{
			b_star = bin;
			break;
		}
		cum_cnt = next_cnt;
		cum_sum = next_sum;
	}

	if (!rank_mode && b_star >= 0)
	{
		const size_t b_end = cum_cnt + (size_t)p1.cnt[b_star];
		if (min_idx_cap >= b_end)
		{
			rank_mode = true;
			b_star = -1;
			cum_cnt = filter_gt_zero ? 0 : res.zero_count;
			cum_sum = 0.0;
			for (int bin = 0; bin < d8hist::kBins1; bin++)
			{
				const uint32_t c = p1.cnt[bin];
				if (c == 0u) continue;
				if (cum_cnt + (size_t)c > min_idx_cap)
				{
					b_star = bin;
					break;
				}
				cum_cnt += (size_t)c;
				cum_sum += p1.sum[bin];
			}
		}
	}

	if (b_star < 0)
		return;

	if (p1.cnt[b_star] == 1u ||
	    (rank_mode && cum_cnt == min_idx_cap) ||
	    (!rank_mode && target <= cum_sum && min_idx_cap <= cum_cnt))
	{
		res.threshold_idx = cum_cnt;
		res.nr_significant = res.filtered_size - res.threshold_idx;
		res.significant_weight = d8hist::uintBitsToFloat(p1.minb[b_star]);
		res.ok = true;
		st.exact_ge_count = res.filtered_size - cum_cnt;
		return;
	}

	// Needs stage 0 (and possibly stage 1) sub-histogram refinement
	st.active      = true;
	st.rank_mode   = rank_mode;
	st.cum_cnt     = cum_cnt;
	st.cum_sum     = cum_sum;
	st.target      = target;
	st.min_idx_cap = min_idx_cap;
	st.prefix_mask = 0xFFF00000u;
	st.prefix_val  = ((uint32_t)b_star) << 20;
	st.final_bits  = p1.minb[b_star];
}

inline void runBatchedD8Refinement(
	int B,
	std::vector<D8MemberState> &states,
	std::vector<d8hist::D8Result> &results,
	E1HostScratch &sc,
	D8SubTask *d_sub_tasks,
	d8hist::D8SubGlobal *d_sub,
	cudaStream_t stream,
	E1BatchStats *stats)
{
	const int shifts[2] = { 10, 0 };
	const uint32_t next_masks[2] = { 0xFFFFFC00u, 0xFFFFFFFFu };

	for (int stage = 0; stage < 2; stage++)
	{
		const int sh = shifts[stage];
		int n_active = 0;
		size_t max_active_n = 0;
		for (int b = 0; b < B; b++)
		{
			if (!states[b].active) continue;
			D8SubTask &t = sc.h_sub_tasks[n_active++];
			t.b           = b;
			t.weights_ptr = states[b].d_weights;
			t.n           = states[b].n;
			t.prefix_mask = states[b].prefix_mask;
			t.prefix_val  = states[b].prefix_val;
			t.shift       = sh;
			if (states[b].n > max_active_n)
				max_active_n = states[b].n;
		}
		if (n_active == 0)
			break;

		if (cudaMemcpyAsync(d_sub_tasks, sc.h_sub_tasks, sizeof(D8SubTask) * (size_t)n_active, cudaMemcpyHostToDevice, stream) != cudaSuccess)
		{
			cudaGetLastError();
			for (int a = 0; a < n_active; a++) { int b = sc.h_sub_tasks[a].b; states[b].active = false; results[b].ok = false; }
			return;
		}
		const int sub_bpp = chooseBlocksPerPart(max_active_n, n_active, /*is_hist=*/true);
		d8_init_sub_batched_kernel<<<n_active, kE1Threads, 0, stream>>>(d_sub);
		d8_subhist_batched_kernel<<<dim3(sub_bpp, n_active), kE1Threads, 0, stream>>>(d_sub_tasks, d_sub);
		cudaError_t err = cudaGetLastError();
		if (err == cudaSuccess)
			err = cudaMemcpyAsync(sc.h_sub, d_sub, sizeof(d8hist::D8SubGlobal) * (size_t)n_active, cudaMemcpyDeviceToHost, stream);
		if (err == cudaSuccess)
			err = cudaStreamSynchronize(stream);
		if (err != cudaSuccess)
		{
			cudaStreamSynchronize(stream);
			cudaGetLastError();
			for (int a = 0; a < n_active; a++) { int b = sc.h_sub_tasks[a].b; states[b].active = false; results[b].ok = false; }
			return;
		}
		if (stats)
		{
			stats->syncs++;
			stats->subhist_stages++;
		}

		for (int a = 0; a < n_active; a++)
		{
			const int b = sc.h_sub_tasks[a].b;
			D8MemberState &st = states[b];
			d8hist::D8Result &res = results[b];
			const d8hist::D8SubGlobal &sub = sc.h_sub[a];

			int sb_star = -1;
			for (int sb = 0; sb < d8hist::kBinsSub; sb++)
			{
				const uint32_t c = sub.cnt[sb];
				if (c == 0u) continue;
				const size_t next_cnt = st.cum_cnt + (size_t)c;
				const double next_sum = st.cum_sum + sub.sum[sb];
				if (!st.rank_mode && next_sum > st.target)
				{
					sb_star = sb;
					break;
				}
				if (st.rank_mode && next_cnt > st.min_idx_cap)
				{
					sb_star = sb;
					break;
				}
				st.cum_cnt = next_cnt;
				st.cum_sum = next_sum;
			}
			if (sb_star < 0)
			{
				st.active = false;
				res.ok = false;
				continue;
			}
			if (!st.rank_mode && st.min_idx_cap >= st.cum_cnt + (size_t)sub.cnt[sb_star])
			{
				st.rank_mode = true;
				st.cum_cnt += (size_t)sub.cnt[sb_star];
				st.cum_sum += sub.sum[sb_star];
				int next_sb = -1;
				for (int sb = sb_star + 1; sb < d8hist::kBinsSub; sb++)
				{
					const uint32_t c = sub.cnt[sb];
					if (c == 0u) continue;
					if (st.cum_cnt + (size_t)c > st.min_idx_cap)
					{
						next_sb = sb;
						break;
					}
					st.cum_cnt += (size_t)c;
					st.cum_sum += sub.sum[sb];
				}
				if (next_sb < 0)
				{
					st.active = false;
					res.ok = false;
					continue;
				}
				sb_star = next_sb;
			}

			st.final_bits = sub.minb[sb_star];
			if (sub.cnt[sb_star] == 1u || stage == 1)
			{
				size_t idx_in_bin = 0;
				if (st.rank_mode)
				{
					idx_in_bin = (st.min_idx_cap > st.cum_cnt) ? (st.min_idx_cap - st.cum_cnt) : 0;
				}
				else if (sub.cnt[sb_star] > 1u && stage == 1)
				{
					const double val = (double)d8hist::uintBitsToFloat(st.final_bits);
					if (val > 0.0 && st.target > st.cum_sum)
					{
						const size_t skip = (size_t)std::floor((st.target - st.cum_sum) / val);
						idx_in_bin = std::min<size_t>(skip, (size_t)sub.cnt[sb_star] - 1);
						while (idx_in_bin + 1 < (size_t)sub.cnt[sb_star] &&
						       st.cum_sum + (double)(idx_in_bin + 1) * val <= st.target)
							idx_in_bin++;
					}
					if (st.min_idx_cap > st.cum_cnt + idx_in_bin)
						idx_in_bin = std::min<size_t>(st.min_idx_cap - st.cum_cnt, (size_t)sub.cnt[sb_star] - 1);
				}
				res.threshold_idx = st.cum_cnt + idx_in_bin;
				res.nr_significant = res.filtered_size - res.threshold_idx;
				res.significant_weight = d8hist::uintBitsToFloat(st.final_bits);
				res.ok = true;
				// Every element in sb_star and higher bins has value >= significant_weight
				st.exact_ge_count = res.filtered_size - st.cum_cnt;
				st.active = false;
			}
			else
			{
				st.prefix_mask = next_masks[stage];
				st.prefix_val |= ((uint32_t)sb_star) << sh;
			}
		}
	}
}

} // namespace detail

// ---------------------------------------------------------------------------
// 6. Clean Host Drivers
// ---------------------------------------------------------------------------

struct BatchedCoarseInput
{
	std::vector<d10cand::ClassSlice> slices;
	size_t       nr_dir = 0;
	size_t       nr_psi = 0;
	size_t       nr_trans = 0;
	uint32_t     iclass_min = 0;
	const float *d_pdf_ori = nullptr;
	const bool  *d_pdf_ori_zero = nullptr;
	const float *d_pdf_off = nullptr;
	const bool  *d_pdf_off_zero = nullptr;
};

struct BatchedFineD8Input
{
	const float *d_weights = nullptr;
	size_t       n = 0;
	bool         filter_gt_zero = false;
	// Optional bundled scalar D2H (e.g. d_weights_max[0]) read in the exact same sync as Pass 1
	const float *d_weights_max = nullptr;
	float       *h_weights_max_out = nullptr;
};

inline void runBatchedCoarseD10D8Chunk(
	const BatchedCoarseInput *inputs,
	d10cand::SparseCoarseResult *outputs,
	int B,
	double adaptive_fraction,
	long int maximum_significants,
	AccPtrFactory &ptrFactory,
	E1BatchStats *stats)
{
	if (B <= 0 || adaptive_fraction >= 1.0)
	{
		if (stats) stats->n_fallback += std::max(0, B);
		return;
	}

	AccPtr<char> probe = ptrFactory.make<char>();
	cudaStream_t stream = probe.getStream();
	CudaCustomAllocator *alloc = probe.getAllocator();
	if (!alloc)
	{
		if (stats) stats->n_fallback += B;
		return;
	}

	int cur_dev = 0;
	cudaGetDevice(&cur_dev);
	E1HostScratch &sc = tlsScratch();
	if (!sc.ensureBatch(cur_dev, (size_t)B))
	{
		if (stats) stats->n_fallback += B;
		return;
	}

	// Count slices & per-member candidate capacities
	size_t total_slices = 0;
	for (int b = 0; b < B; b++)
		total_slices += inputs[b].slices.size();

	if (total_slices == 0)
	{
		if (stats) stats->n_fallback += B;
		return;
	}

	const bool pinned_slices = sc.ensureSlices(cur_dev, total_slices);
	std::vector<d10cand::ClassSlice> fallback_slices;
	std::vector<size_t> fallback_slice_offs;
	d10cand::ClassSlice *h_slices_ptr = sc.h_slices;
	size_t *h_slice_offs_ptr = sc.h_slice_offs;
	if (!pinned_slices)
	{
		fallback_slices.resize(total_slices);
		fallback_slice_offs.resize(total_slices);
		h_slices_ptr = fallback_slices.data();
		h_slice_offs_ptr = fallback_slice_offs.data();
	}

	std::vector<uint8_t> eligible((size_t)B, 0u);
	size_t slice_cursor = 0;
	size_t total_cand_cap = 0;
	size_t max_total_n = 0;
	size_t max_cand_cap = 0;

	for (int b = 0; b < B; b++)
	{
		const BatchedCoarseInput &in = inputs[b];
		BatchedD10Desc &desc = sc.h_d10_descs[b];
		desc = BatchedD10Desc();

		const uint32_t ns = (uint32_t)in.slices.size();
		size_t running = 0;
		for (uint32_t s = 0; s < ns; s++)
		{
			h_slices_ptr[slice_cursor + s] = in.slices[s];
			h_slice_offs_ptr[slice_cursor + s] = running;
			running += in.slices[s].ori_num * in.nr_trans;
		}
		const size_t total_n = running;
		const bool ok_in = (ns > 0u && in.nr_trans > 0 && total_n > 1 &&
		                    in.d_pdf_ori != nullptr && in.d_pdf_ori_zero != nullptr &&
		                    in.d_pdf_off != nullptr && in.d_pdf_off_zero != nullptr);
		if (ok_in)
		{
			const size_t cap_sz = std::min<size_t>(
					(size_t)std::numeric_limits<uint32_t>::max(),
					std::min<size_t>(total_n, std::max<size_t>(65536ul, total_n / 8ul)));
			const uint32_t cap = (uint32_t)cap_sz;
			// Guard uint32_t cand_off overflow
			if (total_cand_cap + (size_t)cap <= (size_t)std::numeric_limits<uint32_t>::max())
			{
				eligible[(size_t)b] = 1u;
				desc.slice_off    = (uint32_t)slice_cursor;
				desc.n_slices     = ns;
				desc.total_n      = total_n;
				desc.ori_base     = (size_t)in.iclass_min * in.nr_dir * in.nr_psi;
				desc.nr_trans     = in.nr_trans;
				desc.iclass_min   = in.iclass_min;
				desc.pdf_ori      = in.d_pdf_ori;
				desc.pdf_ori_zero = in.d_pdf_ori_zero;
				desc.pdf_off      = in.d_pdf_off;
				desc.pdf_off_zero = in.d_pdf_off_zero;
				desc.cand_off     = (uint32_t)total_cand_cap;
				desc.cand_cap     = cap;

				sc.h_cand_offs[b] = total_cand_cap;
				sc.h_cand_caps[b] = cap;
				total_cand_cap += (size_t)cap;
				if (total_n > max_total_n) max_total_n = total_n;
				if ((size_t)cap > max_cand_cap) max_cand_cap = (size_t)cap;
			}
			else
			{
				sc.h_cand_offs[b] = 0;
				sc.h_cand_caps[b] = 0u;
			}
		}
		else
		{
			sc.h_cand_offs[b] = 0;
			sc.h_cand_caps[b] = 0u;
		}
		slice_cursor += ns;
	}

	if (total_cand_cap == 0)
	{
		if (stats) stats->n_fallback += B;
		return;
	}

	// Allocate single packed device metadata block + single packed candidate block
	size_t off_slices       = 0;
	size_t off_slice_offs   = off_slices       + align16(sizeof(d10cand::ClassSlice) * total_slices);
	size_t off_descs        = off_slice_offs   + align16(sizeof(size_t) * total_slices);
	size_t off_cand_offs    = off_descs        + align16(sizeof(BatchedD10Desc) * (size_t)B);
	size_t off_cand_caps    = off_cand_offs    + align16(sizeof(size_t) * (size_t)B);
	size_t off_min          = off_cand_caps    + align16(sizeof(uint32_t) * (size_t)B);
	size_t off_cand_cnt     = off_min          + align16(sizeof(d10cand::D10MinState) * (size_t)B);
	size_t off_p1           = off_cand_cnt     + align16(sizeof(uint32_t) * (size_t)B);
	size_t off_sub_tasks    = off_p1           + align16(sizeof(d8hist::D8Pass1Global) * (size_t)B);
	size_t off_sub          = off_sub_tasks    + align16(sizeof(D8SubTask) * (size_t)B);
	size_t off_compact_desc = off_sub          + align16(sizeof(d8hist::D8SubGlobal) * (size_t)B);
	size_t off_sig_cnt      = off_compact_desc + align16(sizeof(BatchedCompactDesc) * (size_t)B);
	size_t off_best_pair    = off_sig_cnt      + align16(sizeof(uint32_t) * (size_t)B);
	size_t meta_bytes       = off_best_pair    + align16(sizeof(d10cand::CandPair) * (size_t)B);

	ScopedAlloc meta_a(alloc, meta_bytes, stream);
	if (!meta_a.valid())
	{
		if (stats) stats->n_fallback += B;
		return;
	}
	unsigned char *mb = meta_a.ptr();
	d10cand::ClassSlice   *d_slices        = reinterpret_cast<d10cand::ClassSlice *>(mb + off_slices);
	size_t                *d_slice_offs    = reinterpret_cast<size_t *>(mb + off_slice_offs);
	BatchedD10Desc        *d_descs         = reinterpret_cast<BatchedD10Desc *>(mb + off_descs);
	size_t                *d_cand_offs     = reinterpret_cast<size_t *>(mb + off_cand_offs);
	uint32_t              *d_cand_caps     = reinterpret_cast<uint32_t *>(mb + off_cand_caps);
	d10cand::D10MinState  *d_min           = reinterpret_cast<d10cand::D10MinState *>(mb + off_min);
	uint32_t              *d_cand_cnt      = reinterpret_cast<uint32_t *>(mb + off_cand_cnt);
	d8hist::D8Pass1Global *d_p1            = reinterpret_cast<d8hist::D8Pass1Global *>(mb + off_p1);
	D8SubTask             *d_sub_tasks     = reinterpret_cast<D8SubTask *>(mb + off_sub_tasks);
	d8hist::D8SubGlobal   *d_sub           = reinterpret_cast<d8hist::D8SubGlobal *>(mb + off_sub);
	BatchedCompactDesc    *d_compact_descs = reinterpret_cast<BatchedCompactDesc *>(mb + off_compact_desc);
	uint32_t              *d_sig_cnt       = reinterpret_cast<uint32_t *>(mb + off_sig_cnt);
	d10cand::CandPair     *d_best_pair     = reinterpret_cast<d10cand::CandPair *>(mb + off_best_pair);

	const size_t off_cand_w = align16(sizeof(d10cand::CandPair) * total_cand_cap);
	const size_t cand_bytes = off_cand_w + align16(sizeof(float) * total_cand_cap);
	ScopedAlloc cand_a(alloc, cand_bytes, stream);
	if (!cand_a.valid())
	{
		if (stats) stats->n_fallback += B;
		return;
	}
	d10cand::CandPair *d_cands  = reinterpret_cast<d10cand::CandPair *>(cand_a.ptr());
	float             *d_cand_w = reinterpret_cast<float *>(cand_a.ptr() + off_cand_w);

	// Async H2D descriptor upload
	cudaError_t ce = cudaSuccess;
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_slices,     h_slices_ptr,     sizeof(d10cand::ClassSlice) * total_slices, cudaMemcpyHostToDevice, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_slice_offs, h_slice_offs_ptr, sizeof(size_t) * total_slices,              cudaMemcpyHostToDevice, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_descs,      sc.h_d10_descs,   sizeof(BatchedD10Desc) * (size_t)B,         cudaMemcpyHostToDevice, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_cand_offs,  sc.h_cand_offs,   sizeof(size_t) * (size_t)B,                 cudaMemcpyHostToDevice, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_cand_caps,  sc.h_cand_caps,   sizeof(uint32_t) * (size_t)B,               cudaMemcpyHostToDevice, stream);
	if (ce != cudaSuccess) { cudaStreamSynchronize(stream); cudaGetLastError(); if (stats) stats->n_fallback += B; return; }

	const float win_W = d10cand::window();
	const int d10_bpp = chooseBlocksPerPart(max_total_n, B, /*is_hist=*/false);
	const int p1_bpp  = chooseBlocksPerPart(max_cand_cap, B, /*is_hist=*/true);

	// ZERO-SYNC DEVICE-CHAINED PIPELINE: Init -> FindMinE -> ExtractCands -> D8 Pass1
	e1_init_coarse_batched_kernel<<<B, kE1Threads, 0, stream>>>(d_min, d_cand_cnt, d_p1, (uint32_t)p1_bpp);
	d10_find_min_e_batched_kernel<<<dim3(d10_bpp, B), kE1Threads, 0, stream>>>(
		d_slices, d_slice_offs, d_descs, d_min);
	d10_extract_cands_batched_kernel<<<dim3(d10_bpp, B), kE1Threads, 0, stream>>>(
		d_slices, d_slice_offs, d_descs, d_min, win_W, d_cand_cnt, d_cands, d_cand_w);
	d8_pass1_batched_kernel<<<dim3(p1_bpp, B), kE1Threads, 0, stream>>>(
		nullptr, d_cand_w, d_cand_offs, d_cand_cnt, d_cand_caps, nullptr, d_p1);

	// SYNC 1: read d_min[B] + d_cand_cnt[B] + d_p1[B]
	ce = cudaGetLastError();
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(sc.h_min,      d_min,      sizeof(d10cand::D10MinState) * (size_t)B,  cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(sc.h_cand_cnt, d_cand_cnt, sizeof(uint32_t) * (size_t)B,              cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(sc.h_p1,       d_p1,       sizeof(d8hist::D8Pass1Global) * (size_t)B, cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
	if (ce != cudaSuccess) { cudaStreamSynchronize(stream); cudaGetLastError(); if (stats) stats->n_fallback += B; return; }
	if (stats) stats->syncs++;

	// Evaluate Pass 1 independently per member
	std::vector<d8hist::D8Result> d8_res((size_t)B);
	std::vector<detail::D8MemberState> d8_st((size_t)B);

	for (int b = 0; b < B; b++)
	{
		if (!eligible[(size_t)b])
			continue;
		const d10cand::D10MinState &ms = sc.h_min[b];
		const uint32_t cnt = sc.h_cand_cnt[b];
		const uint32_t cap = sc.h_d10_descs[b].cand_cap;
		if (ms.nonfinite != 0u || ms.valid_any == 0u ||
		    !std::isfinite(ms.min_diff2) || !std::isfinite(ms.best_e) ||
		    cnt == 0u || cnt > cap)
		{
			eligible[(size_t)b] = 0u;
			continue;
		}
		detail::evalPass1Member(
			sc.h_p1[b],
			(size_t)cnt,
			d_cand_w + sc.h_d10_descs[b].cand_off,
			/*filter_gt_zero=*/true,
			adaptive_fraction,
			maximum_significants,
			d8_res[(size_t)b],
			d8_st[(size_t)b]);
	}

	// SYNC 2..3 (0..2 batched syncs): refine only members whose straddling bin needs stage 0/1
	detail::runBatchedD8Refinement(B, d8_st, d8_res, sc, d_sub_tasks, d_sub, stream, stats);

	// Per-member tail-mass guard + packed compaction descriptors
	size_t total_sig_cap = 0;
	size_t max_compact_n = 0;
	bool any_compact = false;
	const double tail_weight_bound = std::exp(50.0 - (double)win_W);

	for (int b = 0; b < B; b++)
	{
		BatchedCompactDesc &cd = sc.h_compact_descs[b];
		cd = BatchedCompactDesc();
		if (!eligible[(size_t)b])
			continue;
		const d8hist::D8Result &d8 = d8_res[(size_t)b];
		if (!d8.ok || d8.filtered_size == 0 || d8.nr_significant == 0)
		{
			eligible[(size_t)b] = 0u;
			continue;
		}
		const uint32_t cnt = sc.h_cand_cnt[b];
		const size_t total_n = sc.h_d10_descs[b].total_n;
		// Lossless tail-mass guard (exact match with d10cand::runCoarseSparse)
		const double omitted_max_mass = (double)(total_n - (size_t)cnt) * tail_weight_bound;
		if (omitted_max_mass >= 0.01 * (1.0 - adaptive_fraction) * d8.sum_weight)
		{
			eligible[(size_t)b] = 0u;
			continue;
		}

		// Exact count of elements >= significant_weight from D8 histogram (bounded by cnt)
		size_t ge_cap = d8_st[(size_t)b].exact_ge_count;
		if (ge_cap == 0 || ge_cap > (size_t)cnt)
			ge_cap = (size_t)cnt;
		if (total_sig_cap + ge_cap > (size_t)std::numeric_limits<uint32_t>::max())
		{
			eligible[(size_t)b] = 0u;
			continue;
		}

		cd.cand_off   = sc.h_d10_descs[b].cand_off;
		cd.cand_cnt   = cnt;
		cd.sig_off    = (uint32_t)total_sig_cap;
		cd.sig_cap    = (uint32_t)ge_cap;
		cd.sig_weight = d8.significant_weight;
		cd.best_idx   = (uint32_t)d8.max_idx;
		total_sig_cap += ge_cap;
		if ((size_t)cnt > max_compact_n) max_compact_n = (size_t)cnt;
		any_compact = true;
	}

	if (!any_compact)
	{
		if (stats) stats->n_fallback += B;
		return;
	}

	ScopedAlloc sig_a(alloc, sizeof(d10cand::CandPair) * total_sig_cap, stream);
	if (!sig_a.valid())
	{
		if (stats) stats->n_fallback += B;
		return;
	}
	d10cand::CandPair *d_sig_out = reinterpret_cast<d10cand::CandPair *>(sig_a.ptr());

	std::vector<d10cand::CandPair> fallback_sig_host;
	d10cand::CandPair *h_sig_dst = nullptr;
	if (sc.ensureSig(cur_dev, total_sig_cap))
	{
		h_sig_dst = sc.h_sig_out;
	}
	else
	{
		fallback_sig_host.resize(total_sig_cap);
		h_sig_dst = fallback_sig_host.data();
	}

	ce = cudaMemcpyAsync(d_compact_descs, sc.h_compact_descs, sizeof(BatchedCompactDesc) * (size_t)B, cudaMemcpyHostToDevice, stream);
	if (ce == cudaSuccess) ce = cudaMemsetAsync(d_sig_cnt, 0, sizeof(uint32_t) * (size_t)B, stream);
	if (ce != cudaSuccess) { cudaStreamSynchronize(stream); cudaGetLastError(); if (stats) stats->n_fallback += B; return; }

	const int compact_bpp = chooseBlocksPerPart(max_compact_n, B, /*is_hist=*/false);
	d10_compact_sig_batched_kernel<<<dim3(compact_bpp, B), kE1Threads, 0, stream>>>(
		d_cands, d_cand_w, d_compact_descs, d_sig_cnt, d_sig_out, d_best_pair);

	// FINAL SYNC: read d_sig_cnt[B] + d_best_pair[B] + packed sig_pairs[total_sig_cap]
	ce = cudaGetLastError();
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(sc.h_sig_cnt,   d_sig_cnt,   sizeof(uint32_t) * (size_t)B,                cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(sc.h_best_pair, d_best_pair, sizeof(d10cand::CandPair) * (size_t)B,       cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_sig_dst,      d_sig_out,   sizeof(d10cand::CandPair) * total_sig_cap,   cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
	if (ce != cudaSuccess) { cudaStreamSynchronize(stream); cudaGetLastError(); if (stats) stats->n_fallback += B; return; }
	if (stats) stats->syncs++;

	for (int b = 0; b < B; b++)
	{
		const BatchedCompactDesc &cd = sc.h_compact_descs[b];
		if (!eligible[(size_t)b] || cd.cand_cnt == 0u)
		{
			if (stats) stats->n_fallback++;
			continue;
		}
		const uint32_t sig_cnt = sc.h_sig_cnt[b];
		if (sig_cnt == 0u || sig_cnt > cd.sig_cap)
		{
			if (stats) stats->n_fallback++;
			continue;
		}

		d10cand::SparseCoarseResult &res = outputs[b];
		const d8hist::D8Result &d8 = d8_res[(size_t)b];
		const d10cand::CandPair bp = sc.h_best_pair[b];
		const BatchedD10Desc &desc = sc.h_d10_descs[b];

		res.sig_pairs.assign(h_sig_dst + cd.sig_off, h_sig_dst + cd.sig_off + sig_cnt);
		std::sort(res.sig_pairs.begin(), res.sig_pairs.end());

		res.min_diff2          = sc.h_min[b].min_diff2;
		res.sum_weight         = d8.sum_weight;
		res.significant_weight = d8.significant_weight;
		res.max_weight         = d8.max_val;
		res.max_coarse_idx     = ((size_t)bp.iorientclass - desc.ori_base) * desc.nr_trans + (size_t)bp.itrans;
		res.nr_significant     = (long int)d8.nr_significant;
		res.ok                 = true;
		if (stats) stats->n_ok++;
	}
}

inline void runBatchedCoarseD10D8(
	const std::vector<BatchedCoarseInput> &inputs,
	std::vector<d10cand::SparseCoarseResult> &outputs,
	double adaptive_fraction,
	long int maximum_significants,
	AccPtrFactory &ptrFactory,
	E1BatchStats *stats = nullptr)
{
	if (stats) *stats = E1BatchStats();
	const size_t B_all = inputs.size();
	outputs.assign(B_all, d10cand::SparseCoarseResult());
	if (B_all == 0 || adaptive_fraction >= 1.0)
	{
		if (stats) stats->n_fallback = (int)B_all;
		return;
	}

	for (size_t off = 0; off < B_all; off += (size_t)kE1MaxBatch)
	{
		const int chunk = (int)std::min<size_t>((size_t)kE1MaxBatch, B_all - off);
		runBatchedCoarseD10D8Chunk(
			inputs.data() + off,
			outputs.data() + off,
			chunk,
			adaptive_fraction,
			maximum_significants,
			ptrFactory,
			stats);
	}
}

inline void runBatchedFineD8Chunk(
	const BatchedFineD8Input *inputs,
	d8hist::D8Result *outputs,
	int B,
	double adaptive_fraction,
	long int maximum_significants,
	AccPtrFactory &ptrFactory,
	E1BatchStats *stats)
{
	if (B <= 0)
		return;

	AccPtr<char> probe = ptrFactory.make<char>();
	cudaStream_t stream = probe.getStream();
	CudaCustomAllocator *alloc = probe.getAllocator();
	if (!alloc)
	{
		if (stats) stats->n_fallback += B;
		return;
	}

	int cur_dev = 0;
	cudaGetDevice(&cur_dev);
	E1HostScratch &sc = tlsScratch();
	if (!sc.ensureBatch(cur_dev, (size_t)B))
	{
		if (stats) stats->n_fallback += B;
		return;
	}

	size_t max_n = 0;
	bool any_valid = false;
	bool any_wmax = false;
	for (int b = 0; b < B; b++)
	{
		sc.h_fine_ptrs[b]  = inputs[b].d_weights;
		sc.h_fine_sizes[b] = (inputs[b].d_weights != nullptr) ? inputs[b].n : 0;
		sc.h_wmax_ptrs[b]  = inputs[b].d_weights_max;
		if (sc.h_fine_sizes[b] > 0)
		{
			any_valid = true;
			if (sc.h_fine_sizes[b] > max_n) max_n = sc.h_fine_sizes[b];
		}
		if (inputs[b].d_weights_max != nullptr && inputs[b].h_weights_max_out != nullptr)
			any_wmax = true;
	}

	if (!any_valid && !any_wmax)
	{
		if (stats) stats->n_fallback += B;
		return;
	}

	size_t off_ptrs      = 0;
	size_t off_sizes     = off_ptrs      + align16(sizeof(const float *) * (size_t)B);
	size_t off_wmax_ptrs = off_sizes     + align16(sizeof(size_t) * (size_t)B);
	size_t off_wmax_out  = off_wmax_ptrs + align16(sizeof(const float *) * (size_t)B);
	size_t off_p1        = off_wmax_out  + align16(sizeof(float) * (size_t)B);
	size_t off_sub_tasks = off_p1        + align16(sizeof(d8hist::D8Pass1Global) * (size_t)B);
	size_t off_sub       = off_sub_tasks + align16(sizeof(D8SubTask) * (size_t)B);
	size_t meta_bytes    = off_sub       + align16(sizeof(d8hist::D8SubGlobal) * (size_t)B);

	ScopedAlloc meta_a(alloc, meta_bytes, stream);
	if (!meta_a.valid())
	{
		if (stats) stats->n_fallback += B;
		return;
	}
	unsigned char *mb = meta_a.ptr();
	const float          **d_ptrs      = reinterpret_cast<const float **>(mb + off_ptrs);
	size_t                *d_sizes     = reinterpret_cast<size_t *>(mb + off_sizes);
	const float          **d_wmax_ptrs = reinterpret_cast<const float **>(mb + off_wmax_ptrs);
	float                 *d_wmax_out  = reinterpret_cast<float *>(mb + off_wmax_out);
	d8hist::D8Pass1Global *d_p1        = reinterpret_cast<d8hist::D8Pass1Global *>(mb + off_p1);
	D8SubTask             *d_sub_tasks = reinterpret_cast<D8SubTask *>(mb + off_sub_tasks);
	d8hist::D8SubGlobal   *d_sub       = reinterpret_cast<d8hist::D8SubGlobal *>(mb + off_sub);

	cudaError_t ce = cudaMemcpyAsync(d_ptrs,  sc.h_fine_ptrs,  sizeof(const float *) * (size_t)B, cudaMemcpyHostToDevice, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_sizes, sc.h_fine_sizes, sizeof(size_t) * (size_t)B,        cudaMemcpyHostToDevice, stream);
	if (ce == cudaSuccess && any_wmax)
		ce = cudaMemcpyAsync(d_wmax_ptrs, sc.h_wmax_ptrs, sizeof(const float *) * (size_t)B, cudaMemcpyHostToDevice, stream);
	if (ce != cudaSuccess) { cudaStreamSynchronize(stream); cudaGetLastError(); if (stats) stats->n_fallback += B; return; }

	const int p1_bpp = chooseBlocksPerPart(max_n, B, /*is_hist=*/true);
	d8_init_pass1_batched_kernel<<<B, kE1Threads, 0, stream>>>(d_p1, (uint32_t)p1_bpp);
	d8_pass1_batched_kernel<<<dim3(p1_bpp, B), kE1Threads, 0, stream>>>(
		d_ptrs, nullptr, nullptr, nullptr, nullptr, d_sizes, d_p1,
		any_wmax ? d_wmax_ptrs : nullptr,
		any_wmax ? d_wmax_out  : nullptr);

	// SYNC 1: read d_p1[B] (and optional bundled d_weights_max[B])
	ce = cudaGetLastError();
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(sc.h_p1, d_p1, sizeof(d8hist::D8Pass1Global) * (size_t)B, cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess && any_wmax)
		ce = cudaMemcpyAsync(sc.h_wmax, d_wmax_out, sizeof(float) * (size_t)B, cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
	if (ce != cudaSuccess) { cudaStreamSynchronize(stream); cudaGetLastError(); if (stats) stats->n_fallback += B; return; }
	if (stats) stats->syncs++;

	std::vector<d8hist::D8Result> d8_res((size_t)B);
	std::vector<detail::D8MemberState> d8_st((size_t)B);

	for (int b = 0; b < B; b++)
	{
		if (inputs[b].d_weights_max != nullptr && inputs[b].h_weights_max_out != nullptr)
			*inputs[b].h_weights_max_out = sc.h_wmax[b];
		detail::evalPass1Member(
			sc.h_p1[b],
			sc.h_fine_sizes[b],
			inputs[b].d_weights,
			inputs[b].filter_gt_zero,
			adaptive_fraction,
			maximum_significants,
			d8_res[(size_t)b],
			d8_st[(size_t)b]);
	}

	// 0..2 batched refinement syncs
	detail::runBatchedD8Refinement(B, d8_st, d8_res, sc, d_sub_tasks, d_sub, stream, stats);

	for (int b = 0; b < B; b++)
	{
		outputs[b] = d8_res[(size_t)b];
		if (stats)
		{
			if (outputs[b].ok) stats->n_ok++;
			else               stats->n_fallback++;
		}
	}
}

inline void runBatchedFineD8(
	const std::vector<BatchedFineD8Input> &inputs,
	std::vector<d8hist::D8Result> &outputs,
	double adaptive_fraction,
	long int maximum_significants,
	AccPtrFactory &ptrFactory,
	E1BatchStats *stats = nullptr)
{
	if (stats) *stats = E1BatchStats();
	const size_t B_all = inputs.size();
	outputs.assign(B_all, d8hist::D8Result{false, 0, 0, 0, 0, 0.0, 0.0f, 0.0f, 0});
	if (B_all == 0)
		return;

	for (size_t off = 0; off < B_all; off += (size_t)kE1MaxBatch)
	{
		const int chunk = (int)std::min<size_t>((size_t)kE1MaxBatch, B_all - off);
		runBatchedFineD8Chunk(
			inputs.data() + off,
			outputs.data() + off,
			chunk,
			adaptive_fraction,
			maximum_significants,
			ptrFactory,
			stats);
	}
}

// Batched minimum reduction for Phase B fine diff2 (collapses B getMinOnDevice syncs -> 1 sync)
static __global__ void e1_batched_min_kernel(
	const float * const * __restrict__ d_ptrs,
	const size_t * __restrict__ d_sizes,
	float * __restrict__ d_out_min)
{
	const int b = (int)blockIdx.y;
	const float *p = d_ptrs[b];
	const size_t n = d_sizes[b];
	if (p == nullptr || n == 0)
		return;

	float best = FLT_MAX;
	const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
	for (size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x; i < n; i += stride)
	{
		const float v = p[i];
		if (v < best) best = v;
	}
	for (int off = 16; off > 0; off >>= 1)
	{
		const float o = __shfl_down_sync(0xffffffffu, best, off);
		if (o < best) best = o;
	}
	__shared__ float sm[8];
	const int lane = threadIdx.x & 31;
	const int warp = threadIdx.x >> 5;
	if (lane == 0) sm[warp] = best;
	__syncthreads();
	if (warp == 0)
	{
		float wv = (lane < (blockDim.x >> 5)) ? sm[lane] : FLT_MAX;
		for (int off = 4; off > 0; off >>= 1)
		{
			const float o = __shfl_down_sync(0xffffffffu, wv, off);
			if (o < wv) wv = o;
		}
		if (lane == 0)
		{
			int *addr = reinterpret_cast<int *>(&d_out_min[b]);
			int old = *addr, assumed;
			do {
				assumed = old;
				if (__int_as_float(assumed) <= wv) break;
				old = atomicCAS(addr, assumed, __float_as_int(wv));
			} while (assumed != old);
		}
	}
}

inline bool runBatchedMin(
	const std::vector<const float *> &ptrs,
	const std::vector<size_t> &sizes,
	std::vector<float> &out_min,
	AccPtrFactory &ptrFactory)
{
	const int B = (int)ptrs.size();
	out_min.assign((size_t)B, 0.0f);
	if (B <= 0) return true;
	AccPtr<char> probe = ptrFactory.make<char>();
	cudaStream_t stream = probe.getStream();
	CudaCustomAllocator *alloc = probe.getAllocator();
	if (!alloc) return false;

	size_t max_n = 0;
	for (int b = 0; b < B; b++)
		if (ptrs[(size_t)b] != nullptr && sizes[(size_t)b] > max_n)
			max_n = sizes[(size_t)b];
	if (max_n == 0) return true;

	std::vector<float> init_min((size_t)B, FLT_MAX);
	const size_t off_p = 0;
	const size_t off_s = off_p + align16(sizeof(const float *) * (size_t)B);
	const size_t off_o = off_s + align16(sizeof(size_t) * (size_t)B);
	const size_t tot   = off_o + align16(sizeof(float) * (size_t)B);
	ScopedAlloc mem(alloc, tot, stream);
	if (!mem.valid()) return false;

	const float **d_p = reinterpret_cast<const float **>(mem.ptr() + off_p);
	size_t       *d_s = reinterpret_cast<size_t *>(mem.ptr() + off_s);
	float        *d_o = reinterpret_cast<float *>(mem.ptr() + off_o);

	cudaError_t ce = cudaMemcpyAsync(d_p, ptrs.data(), sizeof(const float *) * (size_t)B, cudaMemcpyHostToDevice, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_s, sizes.data(), sizeof(size_t) * (size_t)B, cudaMemcpyHostToDevice, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_o, init_min.data(), sizeof(float) * (size_t)B, cudaMemcpyHostToDevice, stream);
	if (ce != cudaSuccess) { cudaStreamSynchronize(stream); cudaGetLastError(); return false; }

	const int bpp = chooseBlocksPerPart(max_n, B, /*is_hist=*/false);
	e1_batched_min_kernel<<<dim3(bpp, B), kE1Threads, 0, stream>>>(d_p, d_s, d_o);
	ce = cudaGetLastError();
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(out_min.data(), d_o, sizeof(float) * (size_t)B, cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
	if (ce != cudaSuccess) { cudaStreamSynchronize(stream); cudaGetLastError(); return false; }
	for (int b = 0; b < B; b++)
		if (ptrs[(size_t)b] == nullptr || sizes[(size_t)b] == 0)
			out_min[(size_t)b] = 0.0f;
	return true;
}

// ---------------------------------------------------------------------------
// 7. Bounded Async MicroTileArena (RAII)
// ---------------------------------------------------------------------------

class MicroTileArena
{
	CudaCustomAllocator        *alloc_       = nullptr;
	CudaCustomAllocator::Alloc *dev_alloc_   = nullptr;
	cudaStream_t                stream_      = cudaStreamPerThread;
	int                         num_slots_   = 0;
	size_t                      slot_bytes_  = 0;
	size_t                      total_bytes_ = 0;

public:
	MicroTileArena() = default;

	MicroTileArena(CudaCustomAllocator *alloc, cudaStream_t stream,
	               int num_slots, size_t bytes_per_slot)
	{
		init(alloc, stream, num_slots, bytes_per_slot);
	}

	MicroTileArena(const MicroTileArena &) = delete;
	MicroTileArena &operator=(const MicroTileArena &) = delete;

	MicroTileArena(MicroTileArena &&o) noexcept
		: alloc_(o.alloc_), dev_alloc_(o.dev_alloc_), stream_(o.stream_),
		  num_slots_(o.num_slots_), slot_bytes_(o.slot_bytes_), total_bytes_(o.total_bytes_)
	{
		o.alloc_ = nullptr;
		o.dev_alloc_ = nullptr;
		o.num_slots_ = 0;
		o.slot_bytes_ = 0;
		o.total_bytes_ = 0;
	}

	MicroTileArena &operator=(MicroTileArena &&o) noexcept
	{
		if (this != &o)
		{
			release();
			alloc_       = o.alloc_;
			dev_alloc_   = o.dev_alloc_;
			stream_      = o.stream_;
			num_slots_   = o.num_slots_;
			slot_bytes_  = o.slot_bytes_;
			total_bytes_ = o.total_bytes_;
			o.alloc_ = nullptr;
			o.dev_alloc_ = nullptr;
			o.num_slots_ = 0;
			o.slot_bytes_ = 0;
			o.total_bytes_ = 0;
		}
		return *this;
	}

	~MicroTileArena() { release(); }

	// Allocate fixed-capacity arena for `num_slots` (typically b_sub = subTile())
	// members; every slot is 256-byte aligned for coalesced CUDA vector loads.
	bool init(CudaCustomAllocator *alloc, cudaStream_t stream,
	          int num_slots, size_t bytes_per_slot)
	{
		release();
		if (!alloc || num_slots <= 0 || bytes_per_slot == 0)
			return false;
		const size_t aligned_slot = (bytes_per_slot + 255ul) & ~size_t(255);
		const size_t tot = aligned_slot * (size_t)num_slots;
		dev_alloc_ = alloc->alloc(tot, stream, true);
		if (!dev_alloc_)
			return false;
		alloc_       = alloc;
		stream_      = stream;
		num_slots_   = num_slots;
		slot_bytes_  = aligned_slot;
		total_bytes_ = tot;
		return true;
	}

	// Variable-slot-size arena: allocate a single slab of `total_bytes` (e.g. max over
	// all ceil(B / b_sub) tiles of sum_{m in tile} compact_bytes(m)) and carve with offsetPtr().
	bool initBytes(CudaCustomAllocator *alloc, cudaStream_t stream,
	               size_t total_bytes, int num_slots = 1)
	{
		release();
		if (!alloc || total_bytes == 0 || num_slots <= 0)
			return false;
		const size_t aligned_tot = (total_bytes + 255ul) & ~size_t(255);
		dev_alloc_ = alloc->alloc(aligned_tot, stream, true);
		if (!dev_alloc_)
			return false;
		alloc_       = alloc;
		stream_      = stream;
		num_slots_   = num_slots;
		slot_bytes_  = aligned_tot / (size_t)num_slots;
		total_bytes_ = aligned_tot;
		return true;
	}

	// Safe async deferred free on stream (zero host syncs, zero leaks)
	void release()
	{
		if (dev_alloc_ && alloc_)
			alloc_->freeWhenReady(dev_alloc_, stream_);
		dev_alloc_   = nullptr;
		alloc_       = nullptr;
		num_slots_   = 0;
		slot_bytes_  = 0;
		total_bytes_ = 0;
	}

	// Immediate free (only call after stream has been synchronized)
	void releaseImmediate()
	{
		if (dev_alloc_ && alloc_)
			alloc_->free(dev_alloc_);
		dev_alloc_   = nullptr;
		alloc_       = nullptr;
		num_slots_   = 0;
		slot_bytes_  = 0;
		total_bytes_ = 0;
	}

	bool valid() const { return dev_alloc_ != nullptr; }
	int numSlots() const { return num_slots_; }
	size_t slotBytes() const { return slot_bytes_; }
	size_t totalBytes() const { return total_bytes_; }
	cudaStream_t stream() const { return stream_; }

	// Returns typed device pointer for async tile slot `slot_idx % num_slots_`.
	// Safe across ceil(B / b_sub) async tiles on the SAME stream with zero host syncs.
	template <typename T>
	T *slotPtr(int slot_idx) const
	{
		if (!dev_alloc_ || num_slots_ <= 0) return nullptr;
		const size_t idx = (size_t)((slot_idx % num_slots_ + num_slots_) % num_slots_);
		return reinterpret_cast<T *>(dev_alloc_->getPtr() + idx * slot_bytes_);
	}

	// Returns typed device pointer at 256-byte-aligned offset inside the arena.
	template <typename T>
	T *offsetPtr(size_t byte_offset) const
	{
		if (!dev_alloc_ || byte_offset >= total_bytes_) return nullptr;
		return reinterpret_cast<T *>(dev_alloc_->getPtr() + byte_offset);
	}
};

} // namespace e1

#endif // E1_BATCHED_FINE_CUH_
