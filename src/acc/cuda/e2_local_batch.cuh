// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#ifndef E2_LOCAL_BATCH_CUH_
#define E2_LOCAL_BATCH_CUH_

/*
 * RELION-5 Neon Version E — E2: Prior-Bucketed Tensor Core Local Coarse Search.
 *
 * Host-safe header: compiles cleanly with pure C++ (g++/mpicxx) when __CUDACC__ is not
 * defined, exposing e2 runtime controls, exact union-cone construction (e2::UnionCone),
 * and canonical symmetry-invariant Gold-Standard-pure bucketing (namespace e2bucket).
 * When compiled by nvcc with A2_COMPILED == 1, also provides the gather-map CUDA kernels
 * that operate on existing A2 TF32/FP32 GEMM outputs (X, R, I) and compact projection
 * tables (proj, kmap) with prior-aware A0 direct-form rescoring.
 */

#ifdef __CUDACC__
#include "src/acc/cuda/a2_batch.cuh"
#endif
#ifdef _CUDA_ENABLED
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace e2 {

// ---------------------------------------------------------------- runtime controls

inline int envInt(const char *name, int dflt)
{
	const char *s = std::getenv(name);
	return (s && *s) ? std::atoi(s) : dflt;
}

inline double envDouble(const char *name, double dflt)
{
	const char *s = std::getenv(name);
	return (s && *s) ? std::atof(s) : dflt;
}

// RELION_E2_LOCAL_BATCH: 0 = off, 1 = on (default), 2 = live self-check vs d2c_tiled + D10 sig_pairs
inline int mode()
{
	static const int v = []() {
		int m = envInt("RELION_E2_LOCAL_BATCH", 1);
		return (m < 0) ? 0 : ((m > 2) ? 2 : m);
	}();
	return v;
}

// RELION_E2_BATCH: target local coarse batch size (default 16, clamped to [4, 32])
inline int batchSize()
{
	static const int v = []() {
		int b = envInt("RELION_E2_BATCH", 16);
		if (b < 4) b = 4;
		if (b > 32) b = 32;
		return b;
	}();
	return v;
}

// SPA-2: Device-aware standalone E1 coarse Fourier pixel cap P = (box/2 + 1) * box.
// Honors RELION_STOCK_PARITY=1 (-> 14000L), explicit RELION_E1_MAX_P, and optional RELION_E1_MAX_P_SCALE.
// Safe to call from both pure C++ (.cpp) and NVCC (.cu) translation units.
inline long e1MaxStandaloneP(int dev_id = -1)
{
	static const bool stock_parity = []() {
		const char *sp = std::getenv("RELION_STOCK_PARITY");
		return (sp != nullptr && sp[0] != '\0' && std::atoi(sp) != 0);
	}();
	if (stock_parity)
		return 14000L;

	static const long explicit_override = []() {
		const char *e = std::getenv("RELION_E1_MAX_P");
		if (e == nullptr || e[0] == '\0')
			return 0L;
		long v = std::atol(e);
		return (v < 1L) ? 1L : v;
	}();
	if (explicit_override > 0L)
		return explicit_override;

#ifdef _CUDA_ENABLED
	static const double scale_factor = []() {
		double s = envDouble("RELION_E1_MAX_P_SCALE", 1.0);
		return (std::isfinite(s) && s > 0.0) ? std::min(4.0, std::max(0.25, s)) : 1.0;
	}();

	static std::atomic<long> cached_per_dev[64];
	int dev = dev_id;
	if (dev < 0)
	{
		if (cudaGetDevice(&dev) != cudaSuccess || dev < 0)
		{
			cudaGetLastError();
			return 14000L;
		}
	}
	if (dev >= 0 && dev < 64)
	{
		const long cached = cached_per_dev[dev].load(std::memory_order_relaxed);
		if (cached > 0L)
			return cached;
	}

	int sm_count = 0;
	if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm_count <= 0)
	{
		cudaGetLastError();
		sm_count = 32;
	}
	int l2_bytes = 0;
	if (cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2_bytes <= 0)
	{
		cudaGetLastError();
		l2_bytes = 4 * 1024 * 1024;
	}
	size_t free_vram = 0, total_vram = 0;
	{
		int prev_dev = -1;
		const bool switched = (dev_id >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != dev);
		if (switched)
			cudaSetDevice(dev);
		if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess)
		{
			cudaGetLastError();
			free_vram = 8ULL << 30;
		}
		if (switched)
			cudaSetDevice(prev_dev);
		cudaGetLastError();
	}

	const int box_sm = std::min(512, std::max(166, sm_count * 4));
	const int l2_mib = l2_bytes / (1024 * 1024);
	const int box_l2 = std::min(512, std::max(256, 192 + l2_mib * 8));
	const size_t free_gib = free_vram >> 30;
	const int box_vram = (free_gib >= 28ULL) ? 512
	                   : (free_gib >= 16ULL) ? 384
	                   : (free_gib >= 8ULL)  ? 256
	                   : 166;

	const int raw_box = std::max(166, std::min(512, std::min(box_sm, std::min(box_l2, box_vram))));
	const int box_cap = std::max(166, std::min(512, (int)std::llround((double)raw_box * scale_factor)));
	const long max_p = std::max(14000L, ((long)box_cap / 2L + 1L) * (long)box_cap);

	if (dev >= 0 && dev < 64)
		cached_per_dev[dev].store(max_p, std::memory_order_relaxed);
	return max_p;
#else
	(void)dev_id;
	return 14000L;
#endif
}

// RELION_E2_MIN_REUSE: minimum sum(O_b)/O_u reuse ratio to dispatch E2 GEMM instead of d2c_tiled
inline float minReuse()
{
	static const float v = []() {
		float r = (float)envDouble("RELION_E2_MIN_REUSE", 2.5);
		return (r > 0.0f && std::isfinite(r)) ? r : 2.5f;
	}();
	return v;
}

// RELION_E2_MIN_N: minimum N = B * T to keep Tensor Core GEMM compute-bound over fused d2c_tiled
inline int minN()
{
	static const int v = []() {
		int n = envInt("RELION_E2_MIN_N", 128);
		return (n < 1) ? 1 : n;
	}();
	return v;
}

// RELION_E2_MAX_P: maximum Fourier pixel count P for E2 local GEMM (default 14000, ~box_c 166 px).
// Above this, TF32 scoreBound + d_proj/d_rhs/rescore DRAM traffic exceeds fused register-tiled d2c_tiled.
inline long maxP()
{
	static const long v = []() {
		long p = (long)envInt("RELION_E2_MAX_P", 14000);
		return (p < 1) ? 1 : p;
	}();
	return v;
}

// RELION_E2_MAX_RESC_FRAC: adaptive per-iteration rescore-fraction circuit breaker (default 0.05 = 5%).
// Empirically, E2 slows below fused d2c_tiled around ~7-8% rescore while clean local-search jobs stay <1-3%.
inline float maxRescoreFrac()
{
	static const float v = []() {
		float f = (float)envDouble("RELION_E2_MAX_RESC_FRAC", 0.05);
		return (f > 0.0f && std::isfinite(f)) ? f : 0.05f;
	}();
	return v;
}

// RELION_E2_ALLOW_FP32: allow FP32 local GEMM when TF32 is unavailable (default 0: fused d2c_tiled is faster in FP32).
inline bool allowFp32()
{
	static const bool v = (envInt("RELION_E2_ALLOW_FP32", 0) != 0);
	return v;
}

// RELION_E2_GRAD_BUCKET: within-subset E2 prior bucketing for do_grad / subset_size > 0
//   0 = off (legacy v4.0 behavior), 1 = on (default), 2 = live multiset & outside-slice invariance assert
inline int gradBucketMode()
{
	static const int v = []() {
		int m = envInt("RELION_E2_GRAD_BUCKET", 1);
		return (m < 0) ? 0 : ((m > 2) ? 2 : m);
	}();
	return v;
}

// RELION_E2_GRAD_RESILIENT: resilient E2 local batching (FP32 GEMM fallback on TF32 overflow + global-cache fast route)
//   0 = off (legacy v4.0 behavior), 1 = on (default), 2 = live self-check vs d2c_tiled on sampled batches
inline int gradResilient()
{
	static const int v = []() {
		int m = envInt("RELION_E2_GRAD_RESILIENT", 1);
		return (m < 0) ? 0 : ((m > 2) ? 2 : m);
	}();
	return v;
}

// RELION_E2_CACHE_SLOTS: per-thread/class union-projection cache slots (default 2, clamped to [0, 8])
inline int cacheSlots()
{
	static const int v = []() {
		int c = envInt("RELION_E2_CACHE_SLOTS", 2);
		if (c < 0) c = 0;
		if (c > 8) c = 8;
		return c;
	}();
	return v;
}

// RELION_E2_TWOBAND: exact 2-band mixed-precision E2 (Band L FP32 low-res ~25%, Band H TF32 high-res ~75%).
// Default 1 (active when Pk >= twobandMinPk() and tf == 1); 0 = 1-band only.
inline int twoband()
{
	static const int v = (envInt("RELION_E2_TWOBAND", 1) != 0) ? 1 : 0;
	return v;
}

inline int twobandMinPk()
{
	static const int v = envInt("RELION_E2_TWOBAND_MIN_PK", 4096);
	return v > 0 ? v : 4096;
}

// Partition kept pixels [0..kept.size()-1] by squared Fourier radius r^2 = x^2 + y^2 into:
//   Band L: lowest ~25% of kept pixels (padded to multiple of 4 -> out_Pk_L) -> runs FP32 GEMM
//   Band H: remaining ~75% of kept pixels (padded to multiple of 4 -> out_Pk_H) -> runs TF32 GEMM
// Preserves strictly ascending pixel index order within each band for coalesced RHS/rescore reads.
// Produces unified h_idx[out_Pk_L + out_Pk_H] (-1 for padding) and h_kmap[P] (-1 for dropped).
// Pixels with 0 <= h_kmap[p] < out_Pk_L belong to Band L; h_kmap[p] >= out_Pk_L belong to Band H.
inline void buildTwoBandPixelLayout(
	const std::vector<int> &kept,
	int P, int imgX, int imgY, int maxR,
	long &out_Pk_L, long &out_Pk_H,
	std::vector<int> &h_idx,
	std::vector<int> &h_kmap)
{
	const size_t keptN = kept.size();
	if (keptN < 2)
	{
		out_Pk_L = (((long)keptN + 3) / 4) * 4;
		out_Pk_H = 0;
		h_idx.assign((size_t)out_Pk_L, -1);
		h_kmap.assign((size_t)P, -1);
		for (size_t j = 0; j < keptN; j++) { h_idx[j] = kept[j]; h_kmap[(size_t)kept[j]] = (int)j; }
		return;
	}

	const size_t nL = std::max<size_t>(1, std::min<size_t>(keptN - 1, keptN / 4));
	const size_t nH = keptN - nL;

	std::vector<uint64_t> keys(keptN);
	for (size_t i = 0; i < keptN; i++)
	{
		const int p = kept[i];
		const int x = p % imgX;
		int y = p / imgX;
		if (y > maxR) y -= imgY;
		const uint32_t r2 = static_cast<uint32_t>(x * x + y * y);
		keys[i] = (static_cast<uint64_t>(r2) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(p));
	}

	std::nth_element(keys.begin(), keys.begin() + static_cast<std::ptrdiff_t>(nL - 1), keys.end());
	const uint64_t thresh_key = keys[nL - 1];

	out_Pk_L = (((long)nL + 3) / 4) * 4;
	out_Pk_H = (((long)nH + 3) / 4) * 4;
	const long Pk_tot = out_Pk_L + out_Pk_H;

	h_idx.assign((size_t)Pk_tot, -1);
	h_kmap.assign((size_t)P, -1);

	long jl = 0;
	long jh = out_Pk_L;
	for (size_t i = 0; i < keptN; i++)
	{
		const int p = kept[i];
		const int x = p % imgX;
		int y = p / imgX;
		if (y > maxR) y -= imgY;
		const uint32_t r2 = static_cast<uint32_t>(x * x + y * y);
		const uint64_t key = (static_cast<uint64_t>(r2) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(p));
		if (key <= thresh_key)
		{
			h_idx[(size_t)jl] = p;
			h_kmap[(size_t)p] = (int)jl;
			jl++;
		}
		else
		{
			h_idx[(size_t)jh] = p;
			h_kmap[(size_t)p] = (int)jh;
			jh++;
		}
	}
}

// ---------------------------------------------------------------- exact union-cone builder

inline uint64_t splitmix64Host(uint64_t x)
{
	x += 0x9e3779b97f4a7c15ull;
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
	x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
	return x ^ (x >> 31);
}

struct UnionCone
{
	std::vector<uint32_t> u_dir;      // size O_u: unique global dir index, sorted canonically by (gdir, gpsi)
	std::vector<uint32_t> u_psi;      // size O_u: unique global psi index
	std::vector<uint32_t> u_of_o;     // size sum_Ob: maps member b's local o_b -> u in [0, O_u)
	std::vector<uint32_t> o_off;      // size B + 1: prefix sums of O_b
	std::vector<float>    prior_span; // size B: exact max_o(-log(dp*pp)) - min_o(-log(dp*pp)), clamped [0, 50]
	size_t O_u = 0;
	size_t sum_Ob = 0;
	double reuse = 0.0;
	uint64_t hash = 0;                // deterministic canonical 64-bit hash of sorted (u_dir, u_psi)
};

template <typename RealT>
inline void buildExactUnionCone(
	const std::vector<const std::vector<int>*> &dirs_list,
	const std::vector<const std::vector<int>*> &psis_list,
	const std::vector<const std::vector<RealT>*> &dir_priors,
	const std::vector<const std::vector<RealT>*> &psi_priors,
	UnionCone &out)
{
	const size_t B = dirs_list.size();
	out.u_dir.clear();
	out.u_psi.clear();
	out.u_of_o.clear();
	out.o_off.assign(B + 1, 0u);
	out.prior_span.assign(B, 0.0f);
	out.O_u = 0;
	out.sum_Ob = 0;
	out.reuse = 0.0;
	out.hash = 0;

	if (B == 0)
		return;

	// Prefix sums of O_b and exact per-member prior_span
	size_t total_Ob = 0;
	for (size_t b = 0; b < B; b++)
	{
		const std::vector<int> *dvec = dirs_list[b];
		const std::vector<int> *pvec = (b < psis_list.size()) ? psis_list[b] : nullptr;
		const size_t nd = dvec ? dvec->size() : 0;
		const size_t np = pvec ? pvec->size() : 0;
		const size_t ob = nd * np;
		if (total_Ob + ob > (size_t)std::numeric_limits<uint32_t>::max())
		{
			out.O_u = 0;
			out.sum_Ob = 0;
			return;
		}
		total_Ob += ob;
		out.o_off[b + 1] = static_cast<uint32_t>(total_Ob);

		// Compute exact max_o(-log(dir_p * psi_p)) - min_o(-log(dir_p * psi_p))
		// Using -log(dp * pp) = (-log dp) + (-log pp) when all factors are finite and > 0.
		const std::vector<RealT> *dpv = (b < dir_priors.size()) ? dir_priors[b] : nullptr;
		const std::vector<RealT> *ppv = (b < psi_priors.size()) ? psi_priors[b] : nullptr;
		if (ob > 0 && dpv && ppv && dpv->size() >= nd && ppv->size() >= np)
		{
			double d_min = std::numeric_limits<double>::infinity();
			double d_max = -std::numeric_limits<double>::infinity();
			bool d_ok = false;
			for (size_t i = 0; i < nd; i++)
			{
				const double p = (*dpv)[i];
				if (p > 0.0 && std::isfinite(p))
				{
					const double nl = -std::log(p);
					if (std::isfinite(nl))
					{
						if (nl < d_min) d_min = nl;
						if (nl > d_max) d_max = nl;
						d_ok = true;
					}
				}
			}

			double p_min = std::numeric_limits<double>::infinity();
			double p_max = -std::numeric_limits<double>::infinity();
			bool p_ok = false;
			for (size_t j = 0; j < np; j++)
			{
				const double p = (*ppv)[j];
				if (p > 0.0 && std::isfinite(p))
				{
					const double nl = -std::log(p);
					if (std::isfinite(nl))
					{
						if (nl < p_min) p_min = nl;
						if (nl > p_max) p_max = nl;
						p_ok = true;
					}
				}
			}

			if (d_ok && p_ok)
			{
				const double span = (d_max - d_min) + (p_max - p_min);
				if (!std::isfinite(span) || span >= 50.0)
					out.prior_span[b] = 50.0f;
				else if (span <= 0.0)
					out.prior_span[b] = 0.0f;
				else
					out.prior_span[b] = static_cast<float>(span);
			}
		}
	}

	out.sum_Ob = total_Ob;
	if (total_Ob == 0)
		return;

	struct KeyPos
	{
		uint64_t key;
		uint32_t pos;
	};

	std::vector<KeyPos> items;
	items.resize(total_Ob);

	uint32_t cursor = 0;
	for (size_t b = 0; b < B; b++)
	{
		const std::vector<int> *dvec = dirs_list[b];
		const std::vector<int> *pvec = (b < psis_list.size()) ? psis_list[b] : nullptr;
		if (!dvec || !pvec || dvec->empty() || pvec->empty())
			continue;
		const int *dd = dvec->data();
		const int *pp = pvec->data();
		const size_t nd = dvec->size();
		const size_t np = pvec->size();
		for (size_t id = 0; id < nd; id++)
		{
			const uint64_t dhi = static_cast<uint64_t>(static_cast<uint32_t>(dd[id])) << 32;
			for (size_t ip = 0; ip < np; ip++)
			{
				items[cursor].key = dhi | static_cast<uint64_t>(static_cast<uint32_t>(pp[ip]));
				items[cursor].pos = cursor;
				cursor++;
			}
		}
	}

	std::sort(items.begin(), items.end(), [](const KeyPos &a, const KeyPos &b) {
		return a.key < b.key;
	});

	out.u_of_o.resize(total_Ob);
	out.u_dir.reserve(total_Ob);
	out.u_psi.reserve(total_Ob);

	uint32_t cur_u = 0;
	uint64_t h = 0x517cc1b727220a95ull ^ static_cast<uint64_t>(total_Ob);
	for (size_t i = 0; i < total_Ob; i++)
	{
		if (i == 0 || items[i].key != items[i - 1].key)
		{
			cur_u = static_cast<uint32_t>(out.u_dir.size());
			const uint32_t gd = static_cast<uint32_t>(items[i].key >> 32);
			const uint32_t gp = static_cast<uint32_t>(items[i].key & 0xffffffffull);
			out.u_dir.push_back(gd);
			out.u_psi.push_back(gp);
			h ^= splitmix64Host(items[i].key ^ (static_cast<uint64_t>(cur_u) * 0x9e3779b97f4a7c15ull));
			h = (h << 13) | (h >> 51);
		}
		out.u_of_o[items[i].pos] = cur_u;
	}

	out.O_u = out.u_dir.size();
	out.reuse = (out.O_u > 0) ? (static_cast<double>(out.sum_Ob) / static_cast<double>(out.O_u)) : 0.0;
	out.hash = splitmix64Host(h ^ static_cast<uint64_t>(out.O_u));
}

// ---------------------------------------------------------------- Gather-Map CUDA kernels

#if defined(__CUDACC__) && A2_COMPILED

__device__ __forceinline__ void atomicMinFloat(float *addr, float val)
{
	if (isnan(val)) return;
	int *addr_as_i = reinterpret_cast<int *>(addr);
	int old = *addr_as_i, assumed;
	do {
		assumed = old;
		if (__int_as_float(assumed) <= val)
			break;
		old = atomicCAS(addr_as_i, assumed, __float_as_int(val));
	} while (assumed != old);
}

// Exact 2-band mixed-precision score bound:
//   Band L (Pk_L low-res kept pixels): exact FP32 GEMM (tf = 0)
//   Band H (Pk_H high-res kept pixels): TF32 Tensor Core GEMM for X_H, FP32 for R_H (tf = 1)
//   Plus explicit 2*u*(|v| + I_tot) margin for dropped pixels I_D, FP64->FP32 cast, and bound addition.
__device__ __forceinline__ float scoreBoundTwoBand(
	float R_L, double I_L, int Pk_L,
	float R_H, double I_H, int Pk_H,
	double I_tot, float seed, float v)
{
	const float bL = a2::scoreBound(R_L, I_L, seed, Pk_L, 0);
	const float bH = a2::scoreBound(R_H, I_H, 0.0f, Pk_H, 1);
	const float combine_margin = 2.0f * 5.9604645e-8f * (fabsf(v) + fmaxf(0.0f, (float)I_tot));
	return __fadd_ru(__fadd_ru(bL, bH), combine_margin);
}

/*
 * e2_image_norm_twoband_kernel:
 *   Single-pass FP64 image-norm accumulation over all P pixels for member b:
 *     inorm_tot[b*T+t] = sum_{p=0..P-1} |img_t[p,t]|^2
 *     inorm_L[b*T+t]   = sum_{p in Band L (0 <= kmap[p] < Pk_L)} |img_t[p,t]|^2
 *     inorm_H[b*T+t]   = sum_{p in Band H (kmap[p] >= Pk_L)}     |img_t[p,t]|^2
 *   One block (256 threads) per translation t.
 */
__global__ void e2_image_norm_twoband_kernel(
	const float2 * __restrict__ img_t,
	const int * __restrict__ d_kmap,
	double * __restrict__ inorm_tot,
	double * __restrict__ inorm_L,
	double * __restrict__ inorm_H,
	int T, int P, int Pk_L, int b)
{
	const int t = (int)blockIdx.x;
	double s_tot = 0.0, s_L = 0.0, s_H = 0.0;
	for (int p = (int)threadIdx.x; p < P; p += (int)blockDim.x)
	{
		const float2 m = img_t[(size_t)p * (size_t)T + (size_t)t];
		const double mx = (double)m.x, my = (double)m.y;
		const double e = fma(mx, mx, my * my);
		s_tot += e;
		const int j = d_kmap[p];
		if (j >= 0)
		{
			if (j < Pk_L) s_L += e;
			else          s_H += e;
		}
	}
	__shared__ double red_tot[32], red_L[32], red_H[32];
	for (int off = 16; off > 0; off >>= 1)
	{
		s_tot += __shfl_down_sync(0xffffffffu, s_tot, off);
		s_L   += __shfl_down_sync(0xffffffffu, s_L, off);
		s_H   += __shfl_down_sync(0xffffffffu, s_H, off);
	}
	if ((threadIdx.x & 31) == 0)
	{
		const int w = threadIdx.x >> 5;
		red_tot[w] = s_tot;
		red_L[w]   = s_L;
		red_H[w]   = s_H;
	}
	__syncthreads();
	if (threadIdx.x < 32)
	{
		const int nw = blockDim.x >> 5;
		s_tot = (threadIdx.x < nw) ? red_tot[threadIdx.x] : 0.0;
		s_L   = (threadIdx.x < nw) ? red_L[threadIdx.x]   : 0.0;
		s_H   = (threadIdx.x < nw) ? red_H[threadIdx.x]   : 0.0;
		for (int off = 16; off > 0; off >>= 1)
		{
			s_tot += __shfl_down_sync(0xffffffffu, s_tot, off);
			s_L   += __shfl_down_sync(0xffffffffu, s_L, off);
			s_H   += __shfl_down_sync(0xffffffffu, s_H, off);
		}
		if (threadIdx.x == 0)
		{
			const size_t n = (size_t)b * (size_t)T + (size_t)t;
			inorm_tot[n] = s_tot;
			inorm_L[n]   = s_L;
			inorm_H[n]   = s_H;
		}
	}
}

/*
 * e2_combine_gather_kernel:
 *   Grid: blockIdx.y = b in [0, B), gridDim.x covers member b's own O_b * T entries.
 *   For each (b, o_b, t) in [0, O_b * T):
 *     u = d_u_of_o[d_o_off[b] + o_b]
 *     r = d_R[u * B + b], im = d_I[b * T + t] (FP64), x = d_X[u * N + b * T + t]  (N = B * T)
 *     v = (float)((double)d_seeds[b] + (double)r + im - 2.0 * (double)x)
 *     d_outs[b][o_b * T + t] = v   (exact raw diff2!)
 *   Also folds exact direct prior-aware per-member upper bound over finite-prior poses:
 *     d_ubound[b] = min_{o_b, t: finite prior} (v + a2::scoreBound(r, im, d_seeds[b], Pk, tf) + nl_ori + nl_off)
 *   via directed rounding + atomicMinFloat strictly over member b's own local cone!
 *   (d_ubound must be initialized to +INFINITY before launch; may be nullptr if rescore is off.)
 */
__global__ void e2_combine_gather_kernel(
	const XFLOAT * __restrict__ d_X,
	const XFLOAT * __restrict__ d_R,
	const double * __restrict__ d_I,
	const uint32_t * __restrict__ d_u_of_o,
	const uint32_t * __restrict__ d_o_off,
	const float * __restrict__ d_nl_ori,
	const float * __restrict__ d_nl_off,
	const XFLOAT * __restrict__ d_seeds,
	XFLOAT * const * __restrict__ d_outs,
	int B, int T, int Pk, int tf,
	float * __restrict__ d_ubound)
{
	const int b = (int)blockIdx.y;
	if (b >= B) return;

	const uint32_t off_b = d_o_off[b];
	const uint32_t O_b   = d_o_off[b + 1] - off_b;
	const size_t   OT_b  = (size_t)O_b * (size_t)T;
	const size_t   N     = (size_t)B * (size_t)T;
	const XFLOAT   seed_b = d_seeds[b];
	XFLOAT * __restrict__ out_b = d_outs[b];

	float key = INFINITY;
	const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
	for (size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x; i < OT_b; i += stride)
	{
		const uint32_t o_b = (uint32_t)(i / (size_t)T);
		const uint32_t t   = (uint32_t)(i - (size_t)o_b * (size_t)T);
		const uint32_t u   = (d_u_of_o != nullptr) ? d_u_of_o[off_b + o_b] : o_b;
		const size_t   n   = (size_t)b * (size_t)T + (size_t)t;
		const XFLOAT   r   = d_R[(size_t)u * (size_t)B + (size_t)b];
		const double   im  = d_I[n];
		const XFLOAT   x   = d_X[(size_t)u * N + n];
		const XFLOAT   v   = (XFLOAT)((double)seed_b + (double)r + im - 2.0 * (double)x);
		out_b[i] = v;
		if (d_ubound != nullptr)
		{
			const float nl_o = (d_nl_ori != nullptr) ? d_nl_ori[off_b + o_b] : 0.0f;
			const float nl_t = (d_nl_off != nullptr) ? d_nl_off[n] : 0.0f;
			if (isfinite(nl_o) && isfinite(nl_t))
			{
				const float sb = a2::scoreBound(r, im, seed_b, Pk, tf);
				const float ub = __fadd_ru(__fadd_ru(v, sb), __fadd_ru(nl_o, nl_t));
				key = fminf(key, ub);
			}
		}
	}

	if (d_ubound != nullptr)
	{
		for (int off = 16; off > 0; off >>= 1)
			key = fminf(key, __shfl_down_sync(0xffffffffu, key, off));
		if ((threadIdx.x & 31) == 0 && !isnan(key) && key < INFINITY)
			atomicMinFloat(&d_ubound[b], key);
	}
}

/*
 * e2_rescore_select_gather_kernel:
 *   Grid: blockIdx.y = b in [0, B), gridDim.x covers member b's own O_b * T entries.
 *   Direct prior-aware selection test:
 *     !(v >= seed_b) || (isfinite(nl_ori) && isfinite(nl_off) && (v - sb + nl_ori + nl_off <= d_ubound[b] + d_win[b]))
 *   where d_win[b] = base_win (30.0f only — zero prior_span or off_span bloat!).
 *   Appends local index (o_b * T + t) into d_list[b * cap + slot] up to cap, and increments d_cnt[b].
 */
__global__ void e2_rescore_select_gather_kernel(
	const XFLOAT * __restrict__ d_R,
	const double * __restrict__ d_I,
	const uint32_t * __restrict__ d_u_of_o,
	const uint32_t * __restrict__ d_o_off,
	const float * __restrict__ d_nl_ori,
	const float * __restrict__ d_nl_off,
	const XFLOAT * __restrict__ d_seeds,
	const XFLOAT * const * __restrict__ d_outs,
	const float * __restrict__ d_ubound,
	const float * __restrict__ d_win,
	int B, int T, int Pk, int tf, int cap,
	unsigned int * __restrict__ d_cnt,
	unsigned int * __restrict__ d_list,
	unsigned long long * __restrict__ dstats)
{
	const int b = (int)blockIdx.y;
	if (b >= B) return;

	const uint32_t off_b  = d_o_off[b];
	const uint32_t O_b    = d_o_off[b + 1] - off_b;
	const size_t   OT_b   = (size_t)O_b * (size_t)T;
	const XFLOAT   seed_b = d_seeds[b];
	const float    ub_win = __fadd_ru(d_ubound[b], d_win[b]);
	const XFLOAT * __restrict__ out_b = d_outs[b];

	const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
	for (size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x; i < OT_b; i += stride)
	{
		const uint32_t o_b = (uint32_t)(i / (size_t)T);
		const uint32_t t   = (uint32_t)(i - (size_t)o_b * (size_t)T);
		const uint32_t u   = (d_u_of_o != nullptr) ? d_u_of_o[off_b + o_b] : o_b;
		const size_t   n   = (size_t)b * (size_t)T + (size_t)t;
		const XFLOAT   v   = out_b[i];
		const bool     neg = !(v >= seed_b);
		bool sel = neg;
		if (!sel)
		{
			const float nl_o = (d_nl_ori != nullptr) ? d_nl_ori[off_b + o_b] : 0.0f;
			const float nl_t = (d_nl_off != nullptr) ? d_nl_off[n] : 0.0f;
			if (isfinite(nl_o) && isfinite(nl_t))
			{
				const float sb = a2::scoreBound(d_R[(size_t)u * (size_t)B + (size_t)b],
				                                d_I[n], seed_b, Pk, tf);
				const float lb = __fadd_rd(__fsub_rd(v, sb), __fadd_rd(nl_o, nl_t));
				sel = (lb <= ub_win);
			}
		}
		if (sel)
		{
			const unsigned int slot = atomicAdd(&d_cnt[b], 1u);
			if (slot < (unsigned int)cap)
				d_list[(size_t)b * (size_t)cap + (size_t)slot] = (unsigned int)i;
			if (neg && dstats != nullptr)
				atomicAdd(&dstats[3], 1ull);
		}
	}
}

/*
 * e2_combine_gather_twoband_kernel:
 *   Exact 2-band mixed-precision combine (Band L FP32 + Band H TF32) + direct prior-aware upper bound.
 */
__global__ void e2_combine_gather_twoband_kernel(
	const XFLOAT * __restrict__ d_X_L,
	const XFLOAT * __restrict__ d_X_H,
	const XFLOAT * __restrict__ d_R_L,
	const XFLOAT * __restrict__ d_R_H,
	const double * __restrict__ d_I_tot,
	const double * __restrict__ d_I_L,
	const double * __restrict__ d_I_H,
	const uint32_t * __restrict__ d_u_of_o,
	const uint32_t * __restrict__ d_o_off,
	const float * __restrict__ d_nl_ori,
	const float * __restrict__ d_nl_off,
	const XFLOAT * __restrict__ d_seeds,
	XFLOAT * const * __restrict__ d_outs,
	int B, int T, int Pk_L, int Pk_H,
	float * __restrict__ d_ubound)
{
	const int b = (int)blockIdx.y;
	if (b >= B) return;

	const uint32_t off_b  = d_o_off[b];
	const uint32_t O_b    = d_o_off[b + 1] - off_b;
	const size_t   OT_b   = (size_t)O_b * (size_t)T;
	const size_t   N      = (size_t)B * (size_t)T;
	const XFLOAT   seed_b = d_seeds[b];
	XFLOAT * __restrict__ out_b = d_outs[b];

	float key = INFINITY;
	const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
	for (size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x; i < OT_b; i += stride)
	{
		const uint32_t o_b = (uint32_t)(i / (size_t)T);
		const uint32_t t   = (uint32_t)(i - (size_t)o_b * (size_t)T);
		const uint32_t u   = (d_u_of_o != nullptr) ? d_u_of_o[off_b + o_b] : o_b;
		const size_t   n   = (size_t)b * (size_t)T + (size_t)t;
		const size_t   rb  = (size_t)u * (size_t)B + (size_t)b;
		const size_t   xn  = (size_t)u * N + n;
		const XFLOAT   r_L = d_R_L[rb];
		const XFLOAT   r_H = d_R_H[rb];
		const double   im_tot = d_I_tot[n];
		const XFLOAT   x_L = d_X_L[xn];
		const XFLOAT   x_H = d_X_H[xn];
		const XFLOAT   v   = (XFLOAT)((double)seed_b + ((double)r_L + (double)r_H) + im_tot - 2.0 * ((double)x_L + (double)x_H));
		out_b[i] = v;
		if (d_ubound != nullptr)
		{
			const float nl_o = (d_nl_ori != nullptr) ? d_nl_ori[off_b + o_b] : 0.0f;
			const float nl_t = (d_nl_off != nullptr) ? d_nl_off[n] : 0.0f;
			if (isfinite(nl_o) && isfinite(nl_t))
			{
				const float sb = scoreBoundTwoBand(r_L, d_I_L[n], Pk_L, r_H, d_I_H[n], Pk_H, im_tot, seed_b, v);
				const float ub = __fadd_ru(__fadd_ru(v, sb), __fadd_ru(nl_o, nl_t));
				key = fminf(key, ub);
			}
		}
	}

	if (d_ubound != nullptr)
	{
		for (int off = 16; off > 0; off >>= 1)
			key = fminf(key, __shfl_down_sync(0xffffffffu, key, off));
		if ((threadIdx.x & 31) == 0 && !isnan(key) && key < INFINITY)
			atomicMinFloat(&d_ubound[b], key);
	}
}

/*
 * e2_rescore_select_gather_twoband_kernel:
 *   Exact 2-band mixed-precision + direct prior-aware rescore selection.
 */
__global__ void e2_rescore_select_gather_twoband_kernel(
	const XFLOAT * __restrict__ d_R_L,
	const XFLOAT * __restrict__ d_R_H,
	const double * __restrict__ d_I_tot,
	const double * __restrict__ d_I_L,
	const double * __restrict__ d_I_H,
	const uint32_t * __restrict__ d_u_of_o,
	const uint32_t * __restrict__ d_o_off,
	const float * __restrict__ d_nl_ori,
	const float * __restrict__ d_nl_off,
	const XFLOAT * __restrict__ d_seeds,
	const XFLOAT * const * __restrict__ d_outs,
	const float * __restrict__ d_ubound,
	const float * __restrict__ d_win,
	int B, int T, int Pk_L, int Pk_H, int cap,
	unsigned int * __restrict__ d_cnt,
	unsigned int * __restrict__ d_list,
	unsigned long long * __restrict__ dstats)
{
	const int b = (int)blockIdx.y;
	if (b >= B) return;

	const uint32_t off_b  = d_o_off[b];
	const uint32_t O_b    = d_o_off[b + 1] - off_b;
	const size_t   OT_b   = (size_t)O_b * (size_t)T;
	const XFLOAT   seed_b = d_seeds[b];
	const float    ub_win = __fadd_ru(d_ubound[b], d_win[b]);
	const XFLOAT * __restrict__ out_b = d_outs[b];

	const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
	for (size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x; i < OT_b; i += stride)
	{
		const uint32_t o_b = (uint32_t)(i / (size_t)T);
		const uint32_t t   = (uint32_t)(i - (size_t)o_b * (size_t)T);
		const uint32_t u   = (d_u_of_o != nullptr) ? d_u_of_o[off_b + o_b] : o_b;
		const size_t   n   = (size_t)b * (size_t)T + (size_t)t;
		const XFLOAT   v   = out_b[i];
		const bool     neg = !(v >= seed_b);
		bool sel = neg;
		if (!sel)
		{
			const float nl_o = (d_nl_ori != nullptr) ? d_nl_ori[off_b + o_b] : 0.0f;
			const float nl_t = (d_nl_off != nullptr) ? d_nl_off[n] : 0.0f;
			if (isfinite(nl_o) && isfinite(nl_t))
			{
				const size_t rb = (size_t)u * (size_t)B + (size_t)b;
				const float sb = scoreBoundTwoBand(d_R_L[rb], d_I_L[n], Pk_L,
				                                   d_R_H[rb], d_I_H[n], Pk_H,
				                                   d_I_tot[n], seed_b, v);
				const float lb = __fadd_rd(__fsub_rd(v, sb), __fadd_rd(nl_o, nl_t));
				sel = (lb <= ub_win);
			}
		}
		if (sel)
		{
			const unsigned int slot = atomicAdd(&d_cnt[b], 1u);
			if (slot < (unsigned int)cap)
				d_list[(size_t)b * (size_t)cap + (size_t)slot] = (unsigned int)i;
			if (neg && dstats != nullptr)
				atomicAdd(&dstats[3], 1ull);
		}
	}
}

/*
 * e2_rescore_gather_kernel:
 *   Exact FP32 direct-form rescore for selected entries of members with 0 < d_cnt[b] <= cap.
 *   One warp per selected entry (idx = o_b * T + t, u = d_u_of_o[o_off[b] + o_b]),
 *   evaluating sum_{p=0..P-1} using proj[u * Pk + kmap[p]] with identical warp-stride
 *   accumulation and fmaf order to a2::rescore_kernel (bit-for-bit identical!).
 *   Members with d_cnt[b] > cap are handled by e2_full_rescore_gather_kernel.
 */
__global__ void e2_rescore_gather_kernel(
	const float2 * __restrict__ d_proj,
	const int * __restrict__ d_kmap,
	int Pk,
	const float2 * const * __restrict__ d_img_ts,
	const XFLOAT * const * __restrict__ d_fps,
	const uint32_t * __restrict__ d_u_of_o,
	const uint32_t * __restrict__ d_o_off,
	const XFLOAT * __restrict__ d_seeds,
	XFLOAT * const * __restrict__ d_outs,
	const unsigned int * __restrict__ d_cnt,
	const unsigned int * __restrict__ d_list,
	int B, int T, int P, int cap,
	unsigned long long * __restrict__ dstats)
{
	const int b = (int)blockIdx.y;
	if (b >= B) return;

	const uint32_t off_b = d_o_off[b];
	const uint32_t O_b   = d_o_off[b + 1] - off_b;
	const size_t   OT_b  = (size_t)O_b * (size_t)T;
	const unsigned int c = d_cnt[b];
	const unsigned int full_thresh = (unsigned int)min((size_t)cap, OT_b >> 1);

	if (dstats != nullptr && blockIdx.x == 0 && threadIdx.x == 0)
	{
		atomicAdd(&dstats[2], (unsigned long long)OT_b);
		if (c <= full_thresh)
			atomicAdd(&dstats[0], (unsigned long long)c);
	}

	if (c == 0u || c > full_thresh)
		return;

	const int lane = threadIdx.x & 31;
	const size_t warp   = ((size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x) >> 5;
	const size_t nwarps = ((size_t)gridDim.x * (size_t)blockDim.x) >> 5;

	const float2 * __restrict__ img_t  = d_img_ts[b];
	const XFLOAT * __restrict__ fp     = d_fps[b];
	XFLOAT * __restrict__       out_b  = d_outs[b];
	const XFLOAT                seed_b = d_seeds[b];
	const unsigned int * __restrict__ list_b = d_list + (size_t)b * (size_t)cap;

	for (size_t k = warp; k < (size_t)c; k += nwarps)
	{
		const size_t   idx = (size_t)list_b[k];
		const uint32_t o_b = (uint32_t)(idx / (size_t)T);
		const uint32_t t   = (uint32_t)(idx - (size_t)o_b * (size_t)T);
		const uint32_t u   = (d_u_of_o != nullptr) ? d_u_of_o[off_b + o_b] : o_b;

		float acc = 0.0f;
		for (int p = lane; p < P; p += 32)
		{
			const int j = d_kmap[p];
			float2 v = (j >= 0) ? d_proj[(size_t)u * (size_t)Pk + (size_t)j] : make_float2(0.0f, 0.0f);
			const XFLOAT f = fp[p];
			v.x *= f;
			v.y *= f;
			const float2 m = img_t[(size_t)p * (size_t)T + (size_t)t];
			const XFLOAT dx = v.x - m.x;
			const XFLOAT dy = v.y - m.y;
			acc = fmaf(dx, dx, acc);
			acc = fmaf(dy, dy, acc);
		}
		for (int off = 16; off > 0; off >>= 1)
			acc += __shfl_down_sync(0xffffffffu, acc, off);
		if (lane == 0)
			out_b[idx] = seed_b + acc;
	}
}

/*
 * e2_full_rescore_gather_kernel:
 *   Coalesced 4-orientation x 32-translation register-tiled exact FP32 direct-form fallback
 *   for any member b where d_cnt == nullptr OR d_cnt[b] > min(cap, O_b * T / 4).
 *   Adjacent warp lanes read contiguous img_t[p * T + t] (unit stride) while sharing
 *   uniform L1-broadcast d_proj[u * Pk + j] and fp[p] across all 32 translations (~3x faster
 *   than uncoalesced warp-per-entry rescore on high-rescore low-SNR small proteins).
 *   Launches immediately after e2_rescore_gather_kernel on the same stream with zero host sync.
 */
__global__ void e2_full_rescore_gather_kernel(
	const float2 * __restrict__ d_proj,
	const int * __restrict__ d_kmap,
	int Pk,
	const float2 * const * __restrict__ d_img_ts,
	const XFLOAT * const * __restrict__ d_fps,
	const uint32_t * __restrict__ d_u_of_o,
	const uint32_t * __restrict__ d_o_off,
	const XFLOAT * __restrict__ d_seeds,
	XFLOAT * const * __restrict__ d_outs,
	const unsigned int * __restrict__ d_cnt,
	int B, int T, int P, int cap,
	unsigned long long * __restrict__ dstats)
{
	const int b = (int)blockIdx.y;
	if (b >= B) return;

	const uint32_t off_b = d_o_off[b];
	const uint32_t O_b   = d_o_off[b + 1] - off_b;
	const size_t   OT_b  = (size_t)O_b * (size_t)T;
	const unsigned int full_thresh = (unsigned int)min((size_t)cap, OT_b >> 1);
	const bool cnt_null = (d_cnt == nullptr);
	const unsigned int c = cnt_null ? 0u : d_cnt[b];
	if (!cnt_null && (c == 0u || c <= full_thresh))
		return;

	if (dstats != nullptr && blockIdx.x == 0 && threadIdx.x == 0)
	{
		atomicAdd(&dstats[0], (unsigned long long)OT_b);
		if (cnt_null || c > (unsigned int)cap)
			atomicAdd(&dstats[1], 1ull);
	}

	const int lane = threadIdx.x & 31;
	const size_t warp   = ((size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x) >> 5;
	const size_t nwarps = ((size_t)gridDim.x * (size_t)blockDim.x) >> 5;

	const float2 * __restrict__ img_t  = d_img_ts[b];
	const XFLOAT * __restrict__ fp     = d_fps[b];
	XFLOAT * __restrict__       out_b  = d_outs[b];
	const XFLOAT                seed_b = d_seeds[b];

	const uint32_t n_ttiles = (uint32_t)((T + 31) >> 5);
	const uint32_t n_otiles = (O_b + 3u) >> 2;
	const size_t total_tasks = (size_t)n_otiles * (size_t)n_ttiles;

	for (size_t task = warp; task < total_tasks; task += nwarps)
	{
		const uint32_t ot = (uint32_t)(task / (size_t)n_ttiles);
		const uint32_t tt = (uint32_t)(task - (size_t)ot * (size_t)n_ttiles);
		const uint32_t o0 = ot << 2;
		const int t = (int)(tt << 5) + lane;
		const bool valid_t = (t < T);
		const uint32_t cnt_o = min(4u, O_b - o0);

		const uint32_t u0 = (d_u_of_o != nullptr) ? d_u_of_o[off_b + o0] : o0;
		const uint32_t u1 = (cnt_o > 1u) ? ((d_u_of_o != nullptr) ? d_u_of_o[off_b + o0 + 1u] : (o0 + 1u)) : u0;
		const uint32_t u2 = (cnt_o > 2u) ? ((d_u_of_o != nullptr) ? d_u_of_o[off_b + o0 + 2u] : (o0 + 2u)) : u0;
		const uint32_t u3 = (cnt_o > 3u) ? ((d_u_of_o != nullptr) ? d_u_of_o[off_b + o0 + 3u] : (o0 + 3u)) : u0;
		const float2 *p0 = d_proj + (size_t)u0 * (size_t)Pk;
		const float2 *p1 = d_proj + (size_t)u1 * (size_t)Pk;
		const float2 *p2 = d_proj + (size_t)u2 * (size_t)Pk;
		const float2 *p3 = d_proj + (size_t)u3 * (size_t)Pk;

		// Two-level chunked FP32 accumulation (64-pixel blocks) keeps rounding error
		// at O((64 + P/64) * eps) ~ 1e-7 (matching warp-reduced direct FP32 and d2c_tiled).
		float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
		for (int p0_blk = 0; p0_blk < P; p0_blk += 64)
		{
			const int p_end = min(P, p0_blk + 64);
			float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
			for (int p = p0_blk; p < p_end; p++)
			{
				const float2 m = valid_t ? img_t[(size_t)p * (size_t)T + (size_t)t] : make_float2(0.0f, 0.0f);
				const int j = d_kmap[p];
				if (j >= 0)
				{
					const XFLOAT f = fp[p];
					const float2 v0 = p0[j];
					const float2 v1 = p1[j];
					const float2 v2 = p2[j];
					const float2 v3 = p3[j];
					XFLOAT dx, dy;
					dx = v0.x * f - m.x; dy = v0.y * f - m.y; s0 = fmaf(dx, dx, fmaf(dy, dy, s0));
					dx = v1.x * f - m.x; dy = v1.y * f - m.y; s1 = fmaf(dx, dx, fmaf(dy, dy, s1));
					dx = v2.x * f - m.x; dy = v2.y * f - m.y; s2 = fmaf(dx, dx, fmaf(dy, dy, s2));
					dx = v3.x * f - m.x; dy = v3.y * f - m.y; s3 = fmaf(dx, dx, fmaf(dy, dy, s3));
				}
				else
				{
					const float m2 = fmaf(m.x, m.x, m.y * m.y);
					s0 += m2; s1 += m2; s2 += m2; s3 += m2;
				}
			}
			a0 += s0; a1 += s1; a2 += s2; a3 += s3;
		}
		if (valid_t)
		{
			out_b[(size_t)o0 * (size_t)T + (size_t)t] = seed_b + a0;
			if (cnt_o > 1u) out_b[(size_t)(o0 + 1u) * (size_t)T + (size_t)t] = seed_b + a1;
			if (cnt_o > 2u) out_b[(size_t)(o0 + 2u) * (size_t)T + (size_t)t] = seed_b + a2;
			if (cnt_o > 3u) out_b[(size_t)(o0 + 3u) * (size_t)T + (size_t)t] = seed_b + a3;
		}
	}
}

#endif // defined(__CUDACC__) && A2_COMPILED

} // namespace e2

// ---------------------------------------------------------------- canonical bucketing & partition sorter

namespace e2bucket {

// Flat 3x3 row-major symmetry matrix representing M_j^T = R_j * L_j^T acting on unit direction vectors.
struct SymMat3
{
	double m[9];
};

// Exact header-only Morton bit spread (matches Healpix_Base::xyf2nest for order <= 13).
inline uint32_t spreadBits16(uint32_t x)
{
	x &= 0x0000ffffu;
	x = (x | (x << 8)) & 0x00ff00ffu;
	x = (x | (x << 4)) & 0x0f0f0f0fu;
	x = (x | (x << 2)) & 0x33333333u;
	x = (x | (x << 1)) & 0x55555555u;
	return x;
}

// Exact header-only NESTED HEALPix vec2pix (matches Healpix_2.15a Healpix_Base(order, NEST)::vec2pix).
inline uint32_t vec2pix_nest(int order, double vx, double vy, double vz)
{
	if (order < 0) order = 0;
	if (order > 13) order = 13;
	const int nside = 1 << order;

	const double len = std::sqrt(vx * vx + vy * vy + vz * vz);
	if (!std::isfinite(len) || len <= 0.0)
		return 0u;
	double z = vz / len;
	if (!std::isfinite(z)) return 0u;
	if (z > 1.0) z = 1.0;
	else if (z < -1.0) z = -1.0;

	const double phi = (vx == 0.0 && vy == 0.0) ? 0.0 : std::atan2(vy, vx);
	if (!std::isfinite(phi)) return 0u;
	constexpr double kTwoPi = 6.283185307179586476925286766559;
	constexpr double kInvHalfPi = 0.63661977236758134307553505349006;
	constexpr double kTwoThird = 2.0 / 3.0;

	double phi_mod = std::fmod(phi, kTwoPi);
	if (phi_mod < 0.0) phi_mod += kTwoPi;
	double tt = phi_mod * kInvHalfPi; // in [0, 4)
	if (tt >= 4.0) tt = 0.0;

	const double za = std::fabs(z);
	int face_num = 0, ix = 0, iy = 0;

	if (za <= kTwoThird) // Equatorial region
	{
		const double temp1 = static_cast<double>(nside) * (0.5 + tt);
		const double temp2 = static_cast<double>(nside) * (z * 0.75);
		const int jp = static_cast<int>(temp1 - temp2);
		const int jm = static_cast<int>(temp1 + temp2);
		const int ifp = jp >> order;
		const int ifm = jm >> order;
		if (ifp == ifm)
			face_num = (ifp == 4) ? 4 : (ifp + 4);
		else if (ifp < ifm)
			face_num = ifp;
		else
			face_num = ifm + 8;

		ix = jm & (nside - 1);
		iy = nside - (jp & (nside - 1)) - 1;
	}
	else // North & South polar caps
	{
		int ntt = static_cast<int>(tt);
		if (ntt >= 4) ntt = 3;
		const double tp = tt - static_cast<double>(ntt);
		const double tmp = static_cast<double>(nside) * std::sqrt(std::max(0.0, 3.0 * (1.0 - za)));
		int jp = static_cast<int>(tp * tmp);
		int jm = static_cast<int>((1.0 - tp) * tmp);
		if (jp >= nside) jp = nside - 1;
		if (jm >= nside) jm = nside - 1;
		if (z >= 0.0)
		{
			face_num = ntt;
			ix = nside - jm - 1;
			iy = nside - jp - 1;
		}
		else
		{
			face_num = ntt + 8;
			ix = jp;
			iy = jm;
		}
	}

	const uint32_t nest_in_face = spreadBits16(static_cast<uint32_t>(ix)) |
	                              (spreadBits16(static_cast<uint32_t>(iy)) << 1);
	return (static_cast<uint32_t>(face_num) << (2 * order)) + nest_in_face;
}

/*
 * computeCanonicalPatchAndPsiKey:
 *   Maps (rot_deg, tilt_deg) to unit vector v = (sin(tilt)*cos(rot), sin(tilt)*sin(rot), cos(tilt))
 *   (identical to RELION Euler_angles2direction / HealpixSampling::rebuildDirectionCache),
 *   evaluates NESTED HEALPix vec2pix(patch_order, M_j^T * v) over all symmetry operators,
 *   takes min_patch = min_j pix (100% invariant under any point group symmetry!),
 *   and packs ((uint64_t)min_patch << 16) | (uint64_t)(psi_bin & 0xffffu).
 */
inline uint64_t computeCanonicalPatchAndPsiKey(
	double rot_deg,
	double tilt_deg,
	double psi_deg,
	const std::vector<SymMat3> &sym_mats,
	int patch_order,
	double psi_bin_deg)
{
	constexpr double kDeg2Rad = 0.01745329251994329576923690768489;
	const double alpha = rot_deg * kDeg2Rad;
	const double beta  = tilt_deg * kDeg2Rad;
	const double sb = std::sin(beta);
	const double cb = std::cos(beta);
	const double vx = sb * std::cos(alpha);
	const double vy = sb * std::sin(alpha);
	const double vz = cb;

	uint32_t min_patch = std::numeric_limits<uint32_t>::max();
	if (sym_mats.empty())
	{
		min_patch = vec2pix_nest(patch_order, vx, vy, vz);
	}
	else
	{
		for (size_t j = 0; j < sym_mats.size(); j++)
		{
			const double *m = sym_mats[j].m;
			const double wx = m[0] * vx + m[1] * vy + m[2] * vz;
			const double wy = m[3] * vx + m[4] * vy + m[5] * vz;
			const double wz = m[6] * vx + m[7] * vy + m[8] * vz;
			const uint32_t pix = vec2pix_nest(patch_order, wx, wy, wz);
			if (pix < min_patch)
				min_patch = pix;
		}
	}

	double psi_w = std::isfinite(psi_deg) ? std::fmod(psi_deg, 360.0) : 0.0;
	if (!std::isfinite(psi_w)) psi_w = 0.0;
	if (psi_w < 0.0) psi_w += 360.0;
	if (psi_w >= 360.0) psi_w = 0.0;

	uint32_t psi_bin = 0u;
	if (psi_bin_deg > 0.0 && std::isfinite(psi_bin_deg))
	{
		const uint32_t nbins = std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(360.0 / psi_bin_deg)));
		const double bin_w = 360.0 / static_cast<double>(nbins);
		psi_bin = static_cast<uint32_t>(std::floor(psi_w / bin_w));
		if (psi_bin >= nbins) psi_bin = nbins - 1u;
		if (psi_bin > 0xffffu) psi_bin = 0xffffu;
	}

	return (static_cast<uint64_t>(min_patch) << 16) | static_cast<uint64_t>(psi_bin & 0xffffu);
}

/*
 * choosePatchOrderAndPsiBin:
 *   Selects the optimal (patch_order, psi_bin_deg) for a partition of `partition_size` particles,
 *   point-group order `sym_order`, sampling `healpix_order`, batch size `B`, and local cone radius
 *   `cone_radius_deg` (3 * sigma_ang; if <= 0, defaults to 4.5 * coarse_angular_sampling).
 *   Uses a fine psi bin (1.0 deg -> 360 bins) so particles within each spatial patch are sorted
 *   continuously in psi with zero coarse-bin boundary quantization loss, and minimizes the
 *   analytical SO(3) union-cone volume:
 *     V(p) = (spatial_w(p) + 2*r)^2 * min(360, 360 * (B / M_p) + 2*r)
 *   over p in [0, min(6, healpix_order - 1)].
 */
inline void choosePatchOrderAndPsiBin(
	size_t partition_size,
	size_t sym_order,
	int healpix_order,
	int batch_size,
	int &out_patch_order,
	double &out_psi_bin_deg,
	double cone_radius_deg = -1.0)
{
	if (sym_order == 0) sym_order = 1;
	if (batch_size < 1) batch_size = 16;
	out_psi_bin_deg = 1.0;

	const double ang_step = 360.0 / (6.0 * static_cast<double>(1 << std::max(0, std::min(12, healpix_order))));
	const double r = (cone_radius_deg > 0.0 && std::isfinite(cone_radius_deg)) ? cone_radius_deg : (4.5 * ang_step);
	const int max_order = std::max(0, std::min(6, healpix_order - 1));

	int best_order = 0;
	double best_vol = std::numeric_limits<double>::infinity();
	for (int p = 0; p <= max_order; p++)
	{
		// Exact HEALPix pixel side sqrt(4*pi / (12 * 4^p)) in degrees
		const double delta_p = 58.63230142835039 / static_cast<double>(1 << p);
		const double n_occ = std::max(1.0, static_cast<double>(12ull << (2 * p)) / static_cast<double>(sym_order));
		const double m_p = std::max(1.0, static_cast<double>(partition_size) / n_occ);
		const double frac = static_cast<double>(batch_size) / m_p;
		const double spatial_w = (frac <= 1.0) ? delta_p : (delta_p * std::sqrt(frac));
		const double psi_span = std::min(360.0, 360.0 * frac + 2.0 * r);
		const double diam = spatial_w + 2.0 * r;
		const double vol = diam * diam * psi_span;
		if (vol < best_vol)
		{
			best_vol = vol;
			best_order = p;
		}
	}
	out_patch_order = best_order;
}

/*
 * sortPartitionsByBucketKey:
 *   Gold-Standard-pure, optics-group-pure, subset-boundary-pure in-place bucket sorter.
 *   Calls std::stable_sort strictly inside each contiguous (random_subset, optics_group)
 *   sub-range within:
 *     - if do_split_halves: [0, min(max_nr1, nr_half1)) and [nr_half1, min(nr_half1 + max_nr2, N))
 *     - else:               [0, min(max_nr1, N))
 *   Never crosses halfset boundaries, optics-group boundaries, or subset_size boundaries.
 */
inline void sortPartitionsByBucketKey(
	std::vector<long int> &sorted_idx,
	const std::vector<int> &subset_of_part,
	const std::vector<int> &og_of_part,
	const std::vector<uint64_t> &key_of_part,
	size_t max_nr1,
	size_t max_nr2,
	bool do_split_halves)
{
	const size_t N = sorted_idx.size();
	if (N <= 1)
		return;

	auto sortRange = [&](size_t beg, size_t end) {
		if (beg >= end || end > N)
			return;
		size_t lo = beg;
		while (lo < end)
		{
			const long int p0 = sorted_idx[lo];
			const int s0 = subset_of_part[p0];
			const int g0 = og_of_part[p0];
			size_t hi = lo + 1;
			while (hi < end)
			{
				const long int pk = sorted_idx[hi];
				if (subset_of_part[pk] != s0 || og_of_part[pk] != g0)
					break;
				hi++;
			}
			if (hi - lo > 1)
			{
				std::stable_sort(
					sorted_idx.begin() + static_cast<std::ptrdiff_t>(lo),
					sorted_idx.begin() + static_cast<std::ptrdiff_t>(hi),
					[&](long int a, long int b) {
						return key_of_part[a] < key_of_part[b];
					});
			}
			lo = hi;
		}
	};

	if (do_split_halves)
	{
		// Locate nr_half1: end of the leading contiguous random_subset block (RELION convention: half1 then half2)
		const int first_subset = subset_of_part[sorted_idx[0]];
		size_t nr_half1 = 0;
		while (nr_half1 < N && subset_of_part[sorted_idx[nr_half1]] == first_subset)
			nr_half1++;

		const size_t r1_end = std::min(max_nr1, nr_half1);
		sortRange(0, r1_end);

		if (nr_half1 < N)
		{
			const size_t r2_end = std::min(nr_half1 + max_nr2, N);
			sortRange(nr_half1, r2_end);
		}
	}
	else
	{
		const size_t r_end = std::min(max_nr1, N);
		sortRange(0, r_end);
	}
}

} // namespace e2bucket

#endif // E2_LOCAL_BATCH_CUH_
