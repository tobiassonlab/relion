// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from ideas in moritztng/tt-cryo (Moritz Thüning & contributors, GPL-2.0/MIT)
// Implemented and modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef D10_SPARSE_CAND_CUH_
#define D10_SPARSE_CAND_CUH_

/*
 * Wave 14C (D10): Sparse coarse->fine candidate list (W=40) eliminating dense Mweight
 * and dense Mcoarse_significant allocation/scan when adaptive_oversampling > 0.
 * Concept adapted from moritztng/tt-cryo (relion5-tt-candidates.patch, GPL-2.0) and
 * integrated cleanly with BOTH single-particle CUDA and Wave 13 A2+A0 stageC + D8 GPU histogram
 * + FD3 / I61 / H13-S4 fine job building.
 *
 * Runtime controls:
 *   RELION_D10_SPARSE_CAND = 1 (default): enable sparse coarse->fine candidate bridge
 *                          = 0          : disable (use dense Mweight + Mcoarse_significant)
 *                          = 2          : enable + self-check significant (iorientclass, itrans) set vs dense
 *   RELION_D10_WINDOW      = 40.0 (default): log-likelihood window above best_e
 */

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>
#include <string>
#include "src/acc/acc_ptr.h"
#include "src/acc/cuda/d8_hist_thresh.cuh"

namespace d10cand {

inline int mode()
{
	static const int m = []() {
		const char *e = std::getenv("RELION_D10_SPARSE_CAND");
		return (e && *e) ? std::atoi(e) : 1;
	}();
	return m;
}

inline float window()
{
	static const float w = []() {
		const char *e = std::getenv("RELION_D10_WINDOW");
		float v = (e && *e) ? (float)std::atof(e) : 40.0f;
		return (v >= 20.0f) ? v : 40.0f;
	}();
	return w;
}

struct ClassSlice
{
	const unsigned long *d_iorientclasses;
	const float         *d_allWeights;
	size_t               ori_num;
	uint32_t             iclass;
};

struct CandPair
{
	uint32_t iorientclass;
	uint32_t itrans;
	bool operator<(const CandPair &o) const
	{
		return (iorientclass < o.iorientclass) ||
		       (iorientclass == o.iorientclass && itrans < o.itrans);
	}
	bool operator==(const CandPair &o) const
	{
		return iorientclass == o.iorientclass && itrans == o.itrans;
	}
};

struct D10MinState
{
	float    min_diff2;
	float    best_e;
	uint32_t valid_any;
	uint32_t nonfinite;
};

struct D10ChainHeader
{
	D10MinState           min_state;
	uint32_t              cand_cnt;
	uint32_t              sig_cnt;
	CandPair              best_pair;
	uint32_t              tail_guard_ok;
	uint32_t              pad;
	d8hist::D8DeviceState d8;
};

struct D10HostScratch
{
	D10MinState    *h_min = nullptr;
	uint32_t       *h_cnt = nullptr;
	D10ChainHeader *h_hdr = nullptr;
	int dev = -1;

	void ensure(int cur_dev)
	{
		if (h_min != nullptr && dev == cur_dev)
			return;
		release();
		dev = cur_dev;
		if (cudaHostAlloc((void **)&h_min, sizeof(D10MinState), cudaHostAllocDefault) != cudaSuccess)
			h_min = nullptr;
		if (cudaHostAlloc((void **)&h_cnt, sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess)
			h_cnt = nullptr;
		if (cudaHostAlloc((void **)&h_hdr, sizeof(D10ChainHeader), cudaHostAllocDefault) != cudaSuccess)
			h_hdr = nullptr;
		if (!h_min || !h_cnt || !h_hdr)
		{
			cudaGetLastError();
			release();
		}
	}

	void release()
	{
		if (h_min || h_cnt || h_hdr)
		{
			int prev_dev = -1;
			cudaError_t derr = cudaGetDevice(&prev_dev);
			if (derr != cudaErrorCudartUnloading)
			{
				if (dev >= 0 && dev != prev_dev) cudaSetDevice(dev);
				if (h_min) cudaFreeHost(h_min);
				if (h_cnt) cudaFreeHost(h_cnt);
				if (h_hdr) cudaFreeHost(h_hdr);
				if (dev >= 0 && prev_dev >= 0 && dev != prev_dev) cudaSetDevice(prev_dev);
			}
			h_min = nullptr; h_cnt = nullptr; h_hdr = nullptr;
		}
		dev = -1;
	}

	~D10HostScratch() { release(); }
};

inline D10HostScratch &tlsScratch()
{
	static thread_local D10HostScratch s;
	return s;
}

struct SparseCoarseResult
{
	bool ok = false;
	float min_diff2 = 0.0f;
	double sum_weight = 0.0;
	float significant_weight = 0.0f;
	float max_weight = 0.0f;
	size_t max_coarse_idx = 0;
	long int nr_significant = 0;
	std::vector<CandPair> sig_pairs; // sorted ascending by (iorientclass, itrans)
};

constexpr int kD10Threads = 256;
constexpr int kD10MaxBlocks = 128;

__device__ __forceinline__ void atomicMinFloat(float *addr, float val)
{
	int *addr_as_i = reinterpret_cast<int *>(addr);
	int old = *addr_as_i, assumed;
	do {
		assumed = old;
		if (__int_as_float(assumed) <= val)
			break;
		old = atomicCAS(addr_as_i, assumed, __float_as_int(val));
	} while (assumed != old);
}

static __global__ void __launch_bounds__(kD10Threads)
d10_find_min_e_kernel(
	const ClassSlice * __restrict__ slices,
	const size_t * __restrict__ slice_offsets,
	int n_slices,
	size_t total_n,
	size_t nr_trans,
	size_t ori_base,
	uint32_t iclass_min,
	const float * __restrict__ pdf_ori,
	const bool  * __restrict__ pdf_ori_zero,
	const float * __restrict__ pdf_off,
	const bool  * __restrict__ pdf_off_zero,
	D10MinState *out)
{
	__shared__ float s_min_d2[kD10Threads / 32];
	__shared__ float s_min_e[kD10Threads / 32];
	__shared__ uint32_t s_valid;
	__shared__ uint32_t s_nf;

	const int tid = threadIdx.x;
	if (tid == 0) { s_valid = 0u; s_nf = 0u; }
	__syncthreads();

	float my_d2 = INFINITY;
	float my_e  = INFINITY;
	uint32_t my_valid = 0u;
	uint32_t my_nf = 0u;

	const size_t stride = (size_t)gridDim.x * (size_t)kD10Threads;
	for (size_t g = (size_t)blockIdx.x * (size_t)kD10Threads + (size_t)tid; g < total_n; g += stride)
	{
		// Binary search slice (typically 1..8 slices)
		int lo = 0, hi = n_slices - 1;
		while (lo < hi)
		{
			const int mid = (lo + hi + 1) >> 1;
			if (slice_offsets[mid] <= g) lo = mid;
			else hi = mid - 1;
		}
		const ClassSlice &sl = slices[lo];
		const size_t loc = g - slice_offsets[lo];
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
			// pdf_ori / pdf_off store log(prior) (non-positive), matching weights_exponent_coarse:
			// diff2 - min_diff2 - log(pdf_ori) - log(pdf_off) = e - min_diff2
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
		for (int w = 1; w < kD10Threads / 32; w++)
		{
			if (s_min_d2[w] < bd2) bd2 = s_min_d2[w];
			if (s_min_e[w]  < be)  be  = s_min_e[w];
		}
		if (isfinite(bd2)) atomicMinFloat(&out->min_diff2, bd2);
		if (isfinite(be))  atomicMinFloat(&out->best_e, be);
		if (s_valid) atomicOr(&out->valid_any, 1u);
		if (s_nf)    atomicOr(&out->nonfinite, 1u);
	}
}

static __global__ void __launch_bounds__(kD10Threads)
d10_extract_cands_kernel(
	const ClassSlice * __restrict__ slices,
	const size_t * __restrict__ slice_offsets,
	int n_slices,
	size_t total_n,
	size_t nr_trans,
	size_t ori_base,
	uint32_t iclass_min,
	const float * __restrict__ pdf_ori,
	const bool  * __restrict__ pdf_ori_zero,
	const float * __restrict__ pdf_off,
	const bool  * __restrict__ pdf_off_zero,
	float best_e,
	float win_W,
	uint32_t cap,
	uint32_t *d_cand_cnt,
	CandPair *d_cands,
	float    *d_cand_w)
{
	const size_t stride = (size_t)gridDim.x * (size_t)kD10Threads;
	for (size_t g = (size_t)blockIdx.x * (size_t)kD10Threads + (size_t)threadIdx.x; g < total_n; g += stride)
	{
		int lo = 0, hi = n_slices - 1;
		while (lo < hi)
		{
			const int mid = (lo + hi + 1) >> 1;
			if (slice_offsets[mid] <= g) lo = mid;
			else hi = mid - 1;
		}
		const ClassSlice &sl = slices[lo];
		const size_t loc = g - slice_offsets[lo];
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
					const uint32_t pos = atomicAdd(d_cand_cnt, 1u);
					if (pos < cap)
					{
						d_cands[pos].iorientclass = (uint32_t)ioc;
						d_cands[pos].itrans = (uint32_t)t;
						d_cand_w[pos] = w;
					}
				}
			}
		}
	}
}

static __global__ void __launch_bounds__(kD10Threads)
d10_compact_sig_kernel(
	const CandPair * __restrict__ d_cands,
	const float    * __restrict__ d_cand_w,
	uint32_t n_cands,
	float sig_weight,
	uint32_t *d_sig_cnt,
	CandPair *d_sig_out)
{
	const size_t stride = (size_t)gridDim.x * (size_t)kD10Threads;
	for (size_t i = (size_t)blockIdx.x * (size_t)kD10Threads + (size_t)threadIdx.x; i < (size_t)n_cands; i += stride)
	{
		if (d_cand_w[i] >= sig_weight)
		{
			const uint32_t pos = atomicAdd(d_sig_cnt, 1u);
			d_sig_out[pos] = d_cands[i];
		}
	}
}

inline SparseCoarseResult runCoarseSparseLegacy(
	const std::vector<ClassSlice> &h_slices,
	size_t nr_dir,
	size_t nr_psi,
	size_t nr_trans,
	uint32_t iclass_min,
	AccPtr<float> &pdf_ori,
	AccPtr<bool>  &pdf_ori_zero,
	AccPtr<float> &pdf_off,
	AccPtr<bool>  &pdf_off_zero,
	double adaptive_fraction,
	long int maximum_significants,
	AccPtrFactory &ptrFactory)
{
	SparseCoarseResult res;
	if (h_slices.empty() || nr_trans == 0 || adaptive_fraction >= 1.0)
		return res;

	const int n_slices = (int)h_slices.size();
	std::vector<size_t> h_offs((size_t)n_slices + 1, 0);
	for (int s = 0; s < n_slices; s++)
		h_offs[(size_t)s + 1] = h_offs[(size_t)s] + h_slices[(size_t)s].ori_num * nr_trans;
	const size_t total_n = h_offs[(size_t)n_slices];
	if (total_n <= 1)
		return res;

	cudaStream_t stream = pdf_ori.getStream();
	CudaCustomAllocator *alloc = pdf_ori.getAllocator();
	int cur_dev = 0;
	cudaGetDevice(&cur_dev);
	D10HostScratch &sc = tlsScratch();
	sc.ensure(cur_dev);
	if (!sc.h_min || !sc.h_cnt)
		return res;

	const size_t ori_base = (size_t)iclass_min * nr_dir * nr_psi;
	const float win_W = window();

	// Upload slice descriptors + offsets + min_state in one small device allocation
	const size_t meta_bytes = sizeof(ClassSlice) * (size_t)n_slices +
	                          sizeof(size_t) * ((size_t)n_slices + 1) +
	                          sizeof(D10MinState) + sizeof(uint32_t) + 64;
	CudaCustomAllocator::Alloc *meta_a = alloc->alloc(meta_bytes, stream, true);
	char *p = reinterpret_cast<char *>(meta_a->getPtr());
	ClassSlice *d_slices = reinterpret_cast<ClassSlice *>(p);
	p += ((sizeof(ClassSlice) * (size_t)n_slices + 15) & ~size_t(15));
	size_t *d_offs = reinterpret_cast<size_t *>(p);
	p += ((sizeof(size_t) * ((size_t)n_slices + 1) + 15) & ~size_t(15));
	D10MinState *d_min = reinterpret_cast<D10MinState *>(p);
	p += ((sizeof(D10MinState) + 15) & ~size_t(15));
	uint32_t *d_cnt = reinterpret_cast<uint32_t *>(p);

	D10MinState init_min;
	init_min.min_diff2 = std::numeric_limits<float>::infinity();
	init_min.best_e = std::numeric_limits<float>::infinity();
	init_min.valid_any = 0u;
	init_min.nonfinite = 0u;

	cudaMemcpyAsync(d_slices, h_slices.data(), sizeof(ClassSlice) * (size_t)n_slices, cudaMemcpyHostToDevice, stream);
	cudaMemcpyAsync(d_offs, h_offs.data(), sizeof(size_t) * ((size_t)n_slices + 1), cudaMemcpyHostToDevice, stream);
	cudaMemcpyAsync(d_min, &init_min, sizeof(D10MinState), cudaMemcpyHostToDevice, stream);

	const int grid = (int)std::min<size_t>((size_t)kD10MaxBlocks, (total_n + kD10Threads - 1) / kD10Threads);
	d10_find_min_e_kernel<<<grid, kD10Threads, 0, stream>>>(
		d_slices, d_offs, n_slices, total_n, nr_trans, ori_base, iclass_min,
		~pdf_ori, ~pdf_ori_zero, ~pdf_off, ~pdf_off_zero, d_min);
	cudaMemcpyAsync(sc.h_min, d_min, sizeof(D10MinState), cudaMemcpyDeviceToHost, stream);
	cudaStreamSynchronize(stream);

	if (sc.h_min->nonfinite || !sc.h_min->valid_any || !std::isfinite(sc.h_min->min_diff2) || !std::isfinite(sc.h_min->best_e))
	{
		alloc->free(meta_a);
		return res;
	}
	res.min_diff2 = sc.h_min->min_diff2;
	const float best_e = sc.h_min->best_e;

	// Compact candidate buffer cap (auto-fallback to dense if a flat early iteration exceeds cap)
	const uint32_t cap = (uint32_t)std::min<size_t>(total_n, std::max<size_t>(65536ul, total_n / 8ul));
	AccPtr<CandPair> d_cands = ptrFactory.make<CandPair>((size_t)cap);
	AccPtr<float>    d_cand_w = ptrFactory.make<float>((size_t)cap);
	d_cands.deviceAlloc();
	d_cand_w.deviceAlloc();

	uint32_t zero_u = 0u;
	cudaMemcpyAsync(d_cnt, &zero_u, sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
	d10_extract_cands_kernel<<<grid, kD10Threads, 0, stream>>>(
		d_slices, d_offs, n_slices, total_n, nr_trans, ori_base, iclass_min,
		~pdf_ori, ~pdf_ori_zero, ~pdf_off, ~pdf_off_zero,
		best_e, win_W, cap, d_cnt, ~d_cands, ~d_cand_w);
	cudaMemcpyAsync(sc.h_cnt, d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
	cudaStreamSynchronize(stream);

	const uint32_t cand_cnt = *sc.h_cnt;
	if (cand_cnt == 0u || cand_cnt > cap)
	{
		alloc->free(meta_a);
		return res;
	}

	d_cand_w.setSize((size_t)cand_cnt);
	d8hist::D8Result d8 = d8hist::computeThresholdAndArgMaxLegacy(d_cand_w, /*filter_gt_zero=*/true, adaptive_fraction, maximum_significants);
	if (!d8.ok || d8.filtered_size == 0 || d8.nr_significant == 0)
	{
		alloc->free(meta_a);
		return res;
	}

	// Lossless tail-mass guard: verify omitted tail mass cannot shift the adaptive_fraction cutoff
	const double omitted_max_mass = (double)(total_n - (size_t)cand_cnt) * std::exp(50.0 - (double)win_W);
	if (omitted_max_mass >= 0.01 * (1.0 - adaptive_fraction) * d8.sum_weight)
	{
		alloc->free(meta_a);
		return res;
	}

	// Read best candidate's (iorientclass, itrans) for max_index.coarseIdx
	CandPair best_pair;
	cudaMemcpyAsync(&best_pair, (~d_cands) + d8.max_idx, sizeof(CandPair), cudaMemcpyDeviceToHost, stream);

	// Compact significant (iorientclass, itrans) pairs on device (at most cand_cnt)
	AccPtr<CandPair> d_sig = ptrFactory.make<CandPair>((size_t)cand_cnt);
	d_sig.deviceAlloc();
	cudaMemcpyAsync(d_cnt, &zero_u, sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
	const int sgrid = (int)std::min<size_t>((size_t)kD10MaxBlocks, ((size_t)cand_cnt + kD10Threads - 1) / kD10Threads);
	d10_compact_sig_kernel<<<sgrid, kD10Threads, 0, stream>>>(~d_cands, ~d_cand_w, cand_cnt, d8.significant_weight, d_cnt, ~d_sig);
	cudaMemcpyAsync(sc.h_cnt, d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
	cudaStreamSynchronize(stream);

	const uint32_t sig_cnt = *sc.h_cnt;
	if (sig_cnt == 0u)
	{
		alloc->free(meta_a);
		return res;
	}

	res.sig_pairs.resize((size_t)sig_cnt);
	cudaMemcpyAsync(res.sig_pairs.data(), ~d_sig, sizeof(CandPair) * (size_t)sig_cnt, cudaMemcpyDeviceToHost, stream);
	cudaStreamSynchronize(stream);
	alloc->free(meta_a);

	std::sort(res.sig_pairs.begin(), res.sig_pairs.end());

	res.sum_weight = d8.sum_weight;
	res.significant_weight = d8.significant_weight;
	res.max_weight = d8.max_val;
	// Match unsorted_ipart offset (0-based from sp.iclass_min * nr_dir * nr_psi)
	res.max_coarse_idx = ((size_t)best_pair.iorientclass - ori_base) * nr_trans + (size_t)best_pair.itrans;
	res.nr_significant = (long int)d8.nr_significant;
	res.ok = true;
	return res;
}

// ---------------------------------------------------------------------------
// SPA-2 Device-Chained Single-Particle D10 + D8 Pipeline (2 host syncs total)
// ---------------------------------------------------------------------------

static __global__ void d10_chain_init_kernel(
	D10ChainHeader * __restrict__ hdr,
	d8hist::D8Pass1ChainedGlobal * __restrict__ p1,
	uint32_t p1_nblocks)
{
	const int tid = threadIdx.x;
	for (int b = tid; b < d8hist::kBins1; b += blockDim.x)
	{
		p1->cnt[b]  = 0u;
		p1->sum[b]  = 0.0;
		p1->minb[b] = 0xFFFFFFFFu;
		p1->maxb[b] = 0u;
	}
	if (tid == 0)
	{
		p1->zcnt      = 0u;
		p1->nonfinite = 0u;
		p1->nblocks   = p1_nblocks;
		p1->pad       = 0u;

		hdr->min_state.min_diff2 = INFINITY;
		hdr->min_state.best_e    = INFINITY;
		hdr->min_state.valid_any = 0u;
		hdr->min_state.nonfinite = 0u;
		hdr->cand_cnt            = 0u;
		hdr->sig_cnt             = 0u;
		hdr->best_pair.iorientclass = 0u;
		hdr->best_pair.itrans       = 0u;
		hdr->tail_guard_ok       = 0u;
		hdr->pad                 = 0u;

		hdr->d8.ok                 = 0u;
		hdr->d8.done               = 1u;
		hdr->d8.need_sub           = 0u;
		hdr->d8.rank_mode          = 0u;
		hdr->d8.filter_gt_zero     = 1u;
		hdr->d8.prefix_mask        = 0u;
		hdr->d8.prefix_val         = 0u;
		hdr->d8.final_bits         = 0u;
		hdr->d8.zcnt               = 0u;
		hdr->d8.pad                = 0u;
		hdr->d8.n                  = 0ULL;
		hdr->d8.filtered_size      = 0ULL;
		hdr->d8.cum_cnt            = 0ULL;
		hdr->d8.min_idx_cap        = 0ULL;
		hdr->d8.threshold_idx      = 0ULL;
		hdr->d8.nr_significant     = 0ULL;
		hdr->d8.max_idx            = 0ULL;
		hdr->d8.sum_weight         = 0.0;
		hdr->d8.cum_sum            = 0.0;
		hdr->d8.target             = 0.0;
		hdr->d8.significant_weight = 0.0f;
		hdr->d8.max_val            = 0.0f;
	}
	if (tid < d8hist::kMaxBlocks)
	{
		p1->blk_maxv[tid] = -INFINITY;
		p1->blk_maxi[tid] = 0ULL;
	}
}

static __global__ void __launch_bounds__(kD10Threads)
d10_extract_cands_chained_kernel(
	const ClassSlice * __restrict__ slices,
	const size_t * __restrict__ slice_offsets,
	int n_slices,
	size_t total_n,
	size_t nr_trans,
	size_t ori_base,
	uint32_t iclass_min,
	const float * __restrict__ pdf_ori,
	const bool  * __restrict__ pdf_ori_zero,
	const float * __restrict__ pdf_off,
	const bool  * __restrict__ pdf_off_zero,
	const D10MinState * __restrict__ d_min,
	float win_W,
	uint32_t cap,
	uint32_t * __restrict__ d_cand_cnt,
	CandPair * __restrict__ d_cands,
	float    * __restrict__ d_cand_w)
{
	const D10MinState ms = *d_min;
	if (ms.nonfinite != 0u || ms.valid_any == 0u ||
	    !isfinite(ms.min_diff2) || !isfinite(ms.best_e))
		return;

	const float best_e = ms.best_e;
	const size_t stride = (size_t)gridDim.x * (size_t)kD10Threads;
	for (size_t g = (size_t)blockIdx.x * (size_t)kD10Threads + (size_t)threadIdx.x; g < total_n; g += stride)
	{
		int lo = 0, hi = n_slices - 1;
		while (lo < hi)
		{
			const int mid = (lo + hi + 1) >> 1;
			if (slice_offsets[mid] <= g) lo = mid;
			else hi = mid - 1;
		}
		const ClassSlice &sl = slices[lo];
		const size_t loc = g - slice_offsets[lo];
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
					const uint32_t pos = atomicAdd(d_cand_cnt, 1u);
					if (pos < cap)
					{
						d_cands[pos].iorientclass = (uint32_t)ioc;
						d_cands[pos].itrans = (uint32_t)t;
						d_cand_w[pos] = w;
					}
				}
			}
		}
	}
}

static __global__ void __launch_bounds__(kD10Threads)
d10_compact_sig_chained_kernel(
	const CandPair * __restrict__ d_cands,
	const float    * __restrict__ d_cand_w,
	uint32_t cap,
	size_t total_n,
	double adaptive_fraction,
	double tail_weight_bound,
	D10ChainHeader * __restrict__ hdr,
	CandPair * __restrict__ d_sig_out)
{
	const uint32_t cand_cnt = hdr->cand_cnt;
	if (cand_cnt == 0u || cand_cnt > cap ||
	    hdr->d8.ok == 0u || hdr->d8.filtered_size == 0ULL || hdr->d8.nr_significant == 0ULL)
		return;

	// Lossless tail-mass guard evaluated directly on device
	const double omitted_max_mass = (double)(total_n - (size_t)cand_cnt) * tail_weight_bound;
	if (omitted_max_mass >= 0.01 * (1.0 - adaptive_fraction) * hdr->d8.sum_weight)
		return;

	if (blockIdx.x == 0 && threadIdx.x == 0)
	{
		hdr->tail_guard_ok = 1u;
		if (hdr->d8.max_idx < (uint64_t)cand_cnt)
			hdr->best_pair = d_cands[hdr->d8.max_idx];
	}

	if ((size_t)blockIdx.x * (size_t)kD10Threads >= (size_t)cand_cnt)
		return;

	const float sig_weight = hdr->d8.significant_weight;
	const size_t stride = (size_t)gridDim.x * (size_t)kD10Threads;
	for (size_t i = (size_t)blockIdx.x * (size_t)kD10Threads + (size_t)threadIdx.x; i < (size_t)cand_cnt; i += stride)
	{
		if (d_cand_w[i] >= sig_weight)
		{
			const uint32_t pos = atomicAdd(&hdr->sig_cnt, 1u);
			if (pos < cap)
				d_sig_out[pos] = d_cands[i];
		}
	}
}

inline SparseCoarseResult runCoarseSparseChained(
	const std::vector<ClassSlice> &h_slices,
	size_t nr_dir,
	size_t nr_psi,
	size_t nr_trans,
	uint32_t iclass_min,
	AccPtr<float> &pdf_ori,
	AccPtr<bool>  &pdf_ori_zero,
	AccPtr<float> &pdf_off,
	AccPtr<bool>  &pdf_off_zero,
	double adaptive_fraction,
	long int maximum_significants,
	AccPtrFactory &ptrFactory)
{
	SparseCoarseResult res;
	if (h_slices.empty() || nr_trans == 0 || adaptive_fraction >= 1.0)
		return res;

	const int n_slices = (int)h_slices.size();
	std::vector<size_t> h_offs((size_t)n_slices + 1, 0);
	for (int s = 0; s < n_slices; s++)
		h_offs[(size_t)s + 1] = h_offs[(size_t)s] + h_slices[(size_t)s].ori_num * nr_trans;
	const size_t total_n = h_offs[(size_t)n_slices];
	if (total_n <= 1)
		return res;

	cudaStream_t stream = pdf_ori.getStream();
	CudaCustomAllocator *alloc = pdf_ori.getAllocator();
	int cur_dev = 0;
	cudaGetDevice(&cur_dev);
	D10HostScratch &sc = tlsScratch();
	sc.ensure(cur_dev);
	if (!sc.h_hdr)
		return res;

	const size_t ori_base = (size_t)iclass_min * nr_dir * nr_psi;
	const float win_W = window();
	const double tail_weight_bound = std::exp(50.0 - (double)win_W);
	const uint32_t cap = (uint32_t)std::min<size_t>(total_n, std::max<size_t>(65536ul, total_n / 8ul));

	// Single packed device metadata allocation for slices + offsets + header + D8 scratch
	const size_t off_slices = 0;
	const size_t off_offs   = (off_slices + sizeof(ClassSlice) * (size_t)n_slices + 15ul) & ~size_t(15);
	const size_t off_hdr    = (off_offs   + sizeof(size_t) * ((size_t)n_slices + 1) + 15ul) & ~size_t(15);
	const size_t off_p1     = (off_hdr    + sizeof(D10ChainHeader) + 15ul) & ~size_t(15);
	const size_t off_sub    = (off_p1     + sizeof(d8hist::D8Pass1ChainedGlobal) + 15ul) & ~size_t(15);
	const size_t meta_bytes = off_sub     + sizeof(d8hist::D8SubChainedGlobal) + 16ul;

	CudaCustomAllocator::Alloc *meta_a = alloc->alloc(meta_bytes, stream, true);
	char *base = reinterpret_cast<char *>(meta_a->getPtr());
	ClassSlice                   *d_slices = reinterpret_cast<ClassSlice *>(base + off_slices);
	size_t                       *d_offs   = reinterpret_cast<size_t *>(base + off_offs);
	D10ChainHeader               *d_hdr    = reinterpret_cast<D10ChainHeader *>(base + off_hdr);
	d8hist::D8Pass1ChainedGlobal *d_p1     = reinterpret_cast<d8hist::D8Pass1ChainedGlobal *>(base + off_p1);
	d8hist::D8SubChainedGlobal   *d_sub    = reinterpret_cast<d8hist::D8SubChainedGlobal *>(base + off_sub);

	AccPtr<CandPair> d_cands  = ptrFactory.make<CandPair>((size_t)cap);
	AccPtr<float>    d_cand_w = ptrFactory.make<float>((size_t)cap);
	AccPtr<CandPair> d_sig    = ptrFactory.make<CandPair>((size_t)cap);
	d_cands.deviceAlloc();
	d_cand_w.deviceAlloc();
	d_sig.deviceAlloc();

	const int grid = (int)std::min<size_t>((size_t)kD10MaxBlocks, (total_n + kD10Threads - 1) / kD10Threads);
	const uint32_t p1_grid = (uint32_t)std::min<size_t>(
		(size_t)d8hist::kMaxBlocks, ((size_t)cap + d8hist::kThreads - 1) / d8hist::kThreads);

	cudaError_t ce = cudaMemcpyAsync(d_slices, h_slices.data(), sizeof(ClassSlice) * (size_t)n_slices, cudaMemcpyHostToDevice, stream);
	if (ce == cudaSuccess)
		ce = cudaMemcpyAsync(d_offs, h_offs.data(), sizeof(size_t) * ((size_t)n_slices + 1), cudaMemcpyHostToDevice, stream);
	if (ce != cudaSuccess)
	{
		cudaStreamSynchronize(stream);
		cudaGetLastError();
		alloc->free(meta_a);
		return res;
	}

	// Device-chained pipeline: Init -> FindMinE -> ExtractCands -> D8 Pass1/Resolve -> Sub0/Resolve -> Sub1/Resolve -> CompactSig
	d10_chain_init_kernel<<<1, 256, 0, stream>>>(d_hdr, d_p1, p1_grid);
	d10_find_min_e_kernel<<<grid, kD10Threads, 0, stream>>>(
		d_slices, d_offs, n_slices, total_n, nr_trans, ori_base, iclass_min,
		~pdf_ori, ~pdf_ori_zero, ~pdf_off, ~pdf_off_zero, &d_hdr->min_state);
	d10_extract_cands_chained_kernel<<<grid, kD10Threads, 0, stream>>>(
		d_slices, d_offs, n_slices, total_n, nr_trans, ori_base, iclass_min,
		~pdf_ori, ~pdf_ori_zero, ~pdf_off, ~pdf_off_zero,
		&d_hdr->min_state, win_W, cap, &d_hdr->cand_cnt, ~d_cands, ~d_cand_w);
	d8hist::d8_pass1_chained_kernel<<<p1_grid, d8hist::kThreads, 0, stream>>>(
		~d_cand_w, &d_hdr->cand_cnt, cap, 0, d_p1);
	d8hist::d8_resolve_pass1_kernel<<<1, 1, 0, stream>>>(
		d_p1, &d_hdr->cand_cnt, cap, 0, /*filter_gt_zero=*/1, adaptive_fraction, maximum_significants, &d_hdr->d8);
	d8hist::d8_init_sub_chained_kernel<<<1, 256, 0, stream>>>(&d_hdr->d8, d_sub);
	d8hist::d8_subhist_chained_kernel<<<p1_grid, d8hist::kThreads, 0, stream>>>(~d_cand_w, &d_hdr->d8, 10, d_sub);
	d8hist::d8_resolve_sub_kernel<<<1, 1, 0, stream>>>(d_sub, 0, 10, 0xFFFFFC00u, &d_hdr->d8);
	d8hist::d8_init_sub_chained_kernel<<<1, 256, 0, stream>>>(&d_hdr->d8, d_sub);
	d8hist::d8_subhist_chained_kernel<<<p1_grid, d8hist::kThreads, 0, stream>>>(~d_cand_w, &d_hdr->d8, 0, d_sub);
	d8hist::d8_resolve_sub_kernel<<<1, 1, 0, stream>>>(d_sub, 1, 0, 0xFFFFFFFFu, &d_hdr->d8);
	d10_compact_sig_chained_kernel<<<p1_grid, kD10Threads, 0, stream>>>(
		~d_cands, ~d_cand_w, cap, total_n, adaptive_fraction, tail_weight_bound, d_hdr, ~d_sig);

	// SYNC 1: read compact D10ChainHeader (min_state, cand_cnt, D8 state, tail_guard_ok, sig_cnt, best_pair)
	ce = cudaGetLastError();
	if (ce == cudaSuccess)
		ce = cudaMemcpyAsync(sc.h_hdr, d_hdr, sizeof(D10ChainHeader), cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess)
		ce = cudaStreamSynchronize(stream);
	if (ce != cudaSuccess)
	{
		cudaStreamSynchronize(stream);
		cudaGetLastError();
		alloc->free(meta_a);
		return res;
	}

	const D10ChainHeader &h = *sc.h_hdr;
	if (h.min_state.nonfinite != 0u || h.min_state.valid_any == 0u ||
	    !std::isfinite(h.min_state.min_diff2) || !std::isfinite(h.min_state.best_e) ||
	    h.cand_cnt == 0u || h.cand_cnt > cap ||
	    h.d8.ok == 0u || h.d8.filtered_size == 0ULL || h.d8.nr_significant == 0ULL ||
	    h.tail_guard_ok == 0u || h.sig_cnt == 0u || h.sig_cnt > cap)
	{
		alloc->free(meta_a);
		return res;
	}

	// SYNC 2: transfer exact compacted sig_pairs
	res.sig_pairs.resize((size_t)h.sig_cnt);
	ce = cudaMemcpyAsync(res.sig_pairs.data(), ~d_sig, sizeof(CandPair) * (size_t)h.sig_cnt, cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess)
		ce = cudaStreamSynchronize(stream);
	alloc->free(meta_a);
	if (ce != cudaSuccess)
	{
		cudaStreamSynchronize(stream);
		cudaGetLastError();
		res.sig_pairs.clear();
		return res;
	}

	std::sort(res.sig_pairs.begin(), res.sig_pairs.end());

	res.min_diff2          = h.min_state.min_diff2;
	res.sum_weight         = h.d8.sum_weight;
	res.significant_weight = h.d8.significant_weight;
	res.max_weight         = h.d8.max_val;
	res.max_coarse_idx     = ((size_t)h.best_pair.iorientclass - ori_base) * nr_trans + (size_t)h.best_pair.itrans;
	res.nr_significant     = (long int)h.d8.nr_significant;
	res.ok                 = true;
	return res;
}

inline SparseCoarseResult runCoarseSparse(
	const std::vector<ClassSlice> &h_slices,
	size_t nr_dir,
	size_t nr_psi,
	size_t nr_trans,
	uint32_t iclass_min,
	AccPtr<float> &pdf_ori,
	AccPtr<bool>  &pdf_ori_zero,
	AccPtr<float> &pdf_off,
	AccPtr<bool>  &pdf_off_zero,
	double adaptive_fraction,
	long int maximum_significants,
	AccPtrFactory &ptrFactory)
{
	const int cm = d8hist::chainMode();
	size_t total_n = 0;
	for (const auto &sl : h_slices)
		total_n += sl.ori_num * nr_trans;
	// Chained D10+D8 uses a ~41 KiB shared-memory block (low SM occupancy); only win over
	// lightweight legacy D10/D8 on large search spaces (N >= 32768). Always exercise in cm == 2.
	if (cm == 0 || (cm == 1 && total_n < 32768))
	{
		return runCoarseSparseLegacy(
			h_slices, nr_dir, nr_psi, nr_trans, iclass_min,
			pdf_ori, pdf_ori_zero, pdf_off, pdf_off_zero,
			adaptive_fraction, maximum_significants, ptrFactory);
	}

	SparseCoarseResult res = runCoarseSparseChained(
		h_slices, nr_dir, nr_psi, nr_trans, iclass_min,
		pdf_ori, pdf_ori_zero, pdf_off, pdf_off_zero,
		adaptive_fraction, maximum_significants, ptrFactory);

	if (cm == 2)
	{
		SparseCoarseResult ref = runCoarseSparseLegacy(
			h_slices, nr_dir, nr_psi, nr_trans, iclass_min,
			pdf_ori, pdf_ori_zero, pdf_off, pdf_off_zero,
			adaptive_fraction, maximum_significants, ptrFactory);

		if (res.ok != ref.ok)
		{
			REPORT_ERROR("RELION_D10_CHAIN=2 self-check FAILED: ok mismatch (chained=" +
			             std::to_string(res.ok ? 1 : 0) + " vs legacy=" + std::to_string(ref.ok ? 1 : 0) + ")");
		}
		if (res.ok)
		{
			if (!std::isfinite(res.significant_weight) || !std::isfinite(res.min_diff2) ||
			    !std::isfinite(res.sum_weight) || !std::isfinite(res.max_weight))
				REPORT_ERROR("RELION_D10_CHAIN=2 self-check FAILED: non-finite scalar in chained result");
			if (res.sig_pairs.size() != ref.sig_pairs.size() || res.nr_significant != ref.nr_significant)
			{
				REPORT_ERROR("RELION_D10_CHAIN=2 self-check FAILED: candidate count mismatch (chained n_cand=" +
				             std::to_string(res.sig_pairs.size()) + ", nr_sig=" + std::to_string(res.nr_significant) +
				             " vs legacy n_cand=" + std::to_string(ref.sig_pairs.size()) +
				             ", nr_sig=" + std::to_string(ref.nr_significant) + ")");
			}
			if (res.sig_pairs != ref.sig_pairs)
			{
				REPORT_ERROR("RELION_D10_CHAIN=2 self-check FAILED: sparse candidate indices mismatch (n_cand=" +
				             std::to_string(res.sig_pairs.size()) + ")");
			}
			const double d_thresh = std::fabs((double)res.significant_weight - (double)ref.significant_weight);
			const double d_min    = std::fabs((double)res.min_diff2 - (double)ref.min_diff2);
			const double d_max    = std::fabs((double)res.max_weight - (double)ref.max_weight);
			const double max_abs  = std::max(d_thresh, std::max(d_min, d_max));
			if (!std::isfinite(max_abs) || max_abs > 1e-6)
			{
				REPORT_ERROR("RELION_D10_CHAIN=2 self-check FAILED: scalar mismatch max_abs=" +
				             std::to_string(max_abs) + " (d_thresh=" + std::to_string(d_thresh) +
				             ", d_min=" + std::to_string(d_min) + ", d_max=" + std::to_string(d_max) + ")");
			}
		}
	}

	return res;
}

} // namespace d10cand

#endif // D10_SPARSE_CAND_CUH_
