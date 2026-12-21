// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#ifndef A2_2D_BATCH_DRIVER_CUH_
#define A2_2D_BATCH_DRIVER_CUH_

/*
 * Wave F-B (Class2D E-Step Engine):
 *   Multi-class Batched 2D Coarse GEMM (A2-2D) + Sparse Coarse->Fine (D10-2D)
 *   + Batched 2D Fine Pipeline (E1-2D).
 *
 * All active 2D classes share the exact same O = nr_psi in-plane rotations.
 * A2-2D builds a single compact (K_active * O) x Pk rotated-reference matrix ONCE per
 * iteration (auto-tiled across K_tile chunks if VRAM budget is exceeded, sm_75 safe)
 * and scores B = 8..16 particles x T translations simultaneously via cuBLAS
 * TF32 (+ exact FP32 direct-form rescore window) or FP32 GEMM, supporting both
 * standard likelihood (!cc) and first-iter/always CC (cc).
 *
 * Runtime controls:
 *   RELION_A2_2D       = 1 (default): enable multi-class batched 2D coarse GEMM
 *                      = 0          : disable (use layered2D / production coarse)
 *                      = 2          : enable + live self-check vs legacy coarse kernel
 *   RELION_E1_2D       = 1 (default): enable batched 2D fine pipeline (D10->D8->Fine->SWS)
 *                      = 0          : disable (per-particle fine pass)
 *                      = 2          : enable + live self-check vs single-particle D10/D8
 *   RELION_A2_2D_BATCH = 16 (default, clamped 2..32): particles per 2D batch
 *   RELION_A2_2D_MAX_MB= 0 (default: dynamic against free VRAM; >0 caps cached Proj/Q MiB)
 *   RELION_A2_2D_TF32  = 1 (default): TF32 Tensor Core + exact FP32 rescore window (sm_80+)
 */

#include "src/acc/cuda/a2_batch.cuh"

#if A2_COMPILED

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <atomic>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

#include "src/acc/cuda/e1_batched_fine.cuh"
#include "src/acc/cuda/cuda_kernels/diff2_fine_2d.cuh"
#include "src/acc/cuda/cuda_kernels/bp8_2d.cuh"

namespace a2_2d {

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

inline int mode()
{
	static const int m = []() {
		int v = envInt("RELION_A2_2D", 1);
		if (v < 0) v = 0;
		if (v > 2) v = 2;
		return v;
	}();
	return m;
}
inline bool enabled()  { return mode() != 0; }
inline bool checking() { return mode() == 2; }

inline int e1Mode()
{
	static const int m = []() {
		int v = envInt("RELION_E1_2D", 1);
		if (v < 0) v = 0;
		if (v > 2) v = 2;
		return v;
	}();
	return m;
}
inline bool e1Enabled()  { return e1Mode() != 0; }
inline bool e1Checking() { return e1Mode() == 2; }

inline int batchSize()
{
	static const int b = []() {
		int v = envInt("RELION_A2_2D_BATCH", 16);
		if (v < 2) v = 2;
		if (v > 32) v = 32;
		return v;
	}();
	return b;
}

// Optional explicit MiB cap (0 = auto-dynamic against actual free VRAM so 24 GiB+ GPUs keep
// the full (K_active * O) x Pk matrix resident without unnecessary tiling while 11-12 GiB GPUs tile cleanly).
inline size_t maxCacheBytes()
{
	static const size_t b = []() {
		const int mb = envInt("RELION_A2_2D_MAX_MB", 0);
		return (mb > 0) ? ((size_t)mb << 20) : (size_t)0;
	}();
	return b;
}

inline int tf32On()      { static const int v = envInt("RELION_A2_2D_TF32", 1); return v; }
inline int tf32MinPk()   { static const int v = envInt("RELION_A2_2D_TF32_MIN_PK", 3072); return v; }
inline int ccTf32On()    { static const int v = envInt("RELION_A2_2D_CC_TF32", 0); return v; }
inline int rescoreOn()   { static const int v = envInt("RELION_A2_2D_RESCORE", 1); return v; }
inline float window()    { static const float v = (float)envDouble("RELION_A2_2D_WINDOW", 30.0); return v; }
inline int rescoreCap()  { static const int v = std::max(256, envInt("RELION_A2_2D_RESCORE_CAP", 32768)); return v; }
inline int kcompactOn()  { static const int v = envInt("RELION_A2_2D_KCOMPACT", 1); return v; }
inline int verbose()     { static const int v = envInt("RELION_A2_2D_VERBOSE", 0); return v; }

struct CheckTotals
{
	std::atomic<unsigned long long> a2_checked{0}, a2_mismatches{0};
	std::atomic<unsigned long long> e1_checked{0}, e1_mismatches{0};
	std::atomic<unsigned long long> particles_gemm{0}, particles_fb{0}, cache_builds{0}, tiled_runs{0};
	~CheckTotals()
	{
		if (checking() && a2_checked.load() > 0)
			std::fprintf(stderr, "A2_2D_CHECK %s checked=%llu mismatches=%llu\n",
					a2_mismatches.load() ? "mismatch" : "ok",
					(unsigned long long)a2_checked.load(),
					(unsigned long long)a2_mismatches.load());
		if (e1Checking() && e1_checked.load() > 0)
			std::fprintf(stderr, "E1_2D_CHECK %s checked=%llu mismatches=%llu\n",
					e1_mismatches.load() ? "mismatch" : "ok",
					(unsigned long long)e1_checked.load(),
					(unsigned long long)e1_mismatches.load());
		if (verbose() && (particles_gemm.load() > 0 || particles_fb.load() > 0))
			std::fprintf(stderr, "A2_2D_STATS gemm_particles=%llu fb_particles=%llu cache_builds=%llu tiled_runs=%llu\n",
					(unsigned long long)particles_gemm.load(),
					(unsigned long long)particles_fb.load(),
					(unsigned long long)cache_builds.load(),
					(unsigned long long)tiled_runs.load());
	}
};

inline CheckTotals &totals() { static CheckTotals t; return t; }

// ---------------------------------------------------------------------------
// 2D Device Kernels
// ---------------------------------------------------------------------------

// 2D Euler Gram eigenvalue bound: computes min lambda_min(M^T M) and max ||M||_F^2
// over M = [[e0, e1], [e3, e4]] for all O in-plane orientations.
__global__ void euler_gram_2d_kernel(const XFLOAT * __restrict__ eulers, long O, unsigned int * __restrict__ out)
{
	double lmin = 1e300, fmx = 0.0;
	for (long o = (long)blockIdx.x * blockDim.x + threadIdx.x; o < O; o += (long)gridDim.x * blockDim.x)
	{
		const XFLOAT *e = eulers + (size_t)o * 9;
		const double a0 = e[0], a1 = e[3], b0 = e[1], b1 = e[4];
		const double A = a0 * a0 + a1 * a1;
		const double C = b0 * b0 + b1 * b1;
		const double Bc = a0 * b0 + a1 * b1;
		const double h = 0.5 * (A - C);
		const double l = 0.5 * (A + C) - sqrt(h * h + Bc * Bc);
		lmin = fmin(lmin, l);
		fmx = fmax(fmx, A + C);
	}
	const float lf = (lmin >= 0.0) ? __double2float_rd(lmin) : 0.0f;
	const float ff = __double2float_ru(fmx);
	unsigned int kl = __float_as_uint(lf), kf = __float_as_uint(ff);
	for (int off = 16; off > 0; off >>= 1)
	{
		kl = min(kl, __shfl_down_sync(0xffffffffu, kl, off));
		kf = max(kf, __shfl_down_sync(0xffffffffu, kf, off));
	}
	if ((threadIdx.x & 31) == 0)
	{
		atomicMin(&out[0], kl);
		atomicMax(&out[1], kf);
	}
}

#ifdef RELION_CUDA_FLOAT2_TEX
// Build multi-class (K_tile * O) x Pk rotated-reference matrix [Proj | Q] from layered2DTex.
// 1D grid: blockIdx.x = row * pBlocks + pBlock (supports K_tile * O > 65535).
__global__ void __launch_bounds__(128)
build_proj_2d_layered_kernel(
	cudaTextureObject_t texLayered,
	const XFLOAT * __restrict__ eulers,
	const int * __restrict__ d_classes,
	const int * __restrict__ idx,
	float2 * __restrict__ proj,
	XFLOAT * __restrict__ q,
	int K_tile,
	int O,
	int Pk,
	int pBlocks,
	int imgX,
	int imgY,
	int mdlInitY,
	int maxR,
	int maxR2_padded,
	XFLOAT pf)
{
	const int row = (int)(blockIdx.x / (unsigned)pBlocks);
	const int j = (int)(blockIdx.x % (unsigned)pBlocks) * 128 + (int)threadIdx.x;
	if (j >= Pk || row >= K_tile * O)
		return;
	const int ci = row / O;
	const int o  = row - ci * O;
	const int iclass = d_classes[ci];
	const int p = idx[j];
	float2 v = make_float2(0.0f, 0.0f);
	if (p >= 0)
	{
		int y = p / imgX;
		int x = p - y * imgX;
		if (y > maxR)
			y -= imgY;
		const XFLOAT *e = eulers + (size_t)o * 9;
		const XFLOAT e0 = e[0] * pf;
		const XFLOAT e1 = e[1] * pf;
		const XFLOAT e3 = e[3] * pf;
		const XFLOAT e4 = e[4] * pf;
		XFLOAT xp = e0 * (XFLOAT)x + e1 * (XFLOAT)y;
		XFLOAT yp = e3 * (XFLOAT)x + e4 * (XFLOAT)y;
		const int r2 = (int)(xp * xp + yp * yp);
		if (r2 <= maxR2_padded)
		{
			const bool inv = (xp < 0.0f);
			if (inv) { xp = -xp; yp = -yp; }
			const float2 raw = ::tex2DLayered<float2>(texLayered, xp + 0.5f, yp - (float)mdlInitY + 0.5f, iclass);
			v = make_float2(raw.x, inv ? -raw.y : raw.y);
		}
	}
	proj[(size_t)row * (size_t)Pk + (size_t)j] = v;
	q[(size_t)row * (size_t)Pk + (size_t)j] = v.x * v.x + v.y * v.y;
}
#endif // RELION_CUDA_FLOAT2_TEX

// Single-class fallback projection builder using AccProjectorKernel (when !layered2DValid).
__global__ void __launch_bounds__(128)
build_proj_2d_single_kernel(
	AccProjectorKernel pk,
	const XFLOAT * __restrict__ eulers,
	const int * __restrict__ idx,
	float2 * __restrict__ proj,
	XFLOAT * __restrict__ q,
	int row_offset,
	int O,
	int Pk)
{
	const int o = (int)blockIdx.y;
	const int j = (int)blockIdx.x * 128 + (int)threadIdx.x;
	if (j >= Pk || o >= O)
		return;
	const int p = idx[j];
	float2 v = make_float2(0.0f, 0.0f);
	if (p >= 0)
	{
		int y = p / pk.imgX;
		int x = p - y * pk.imgX;
		if (y > pk.maxR)
			y -= pk.imgY;
		const XFLOAT *e = eulers + (size_t)o * 9;
		const XFLOAT pf = pk.padding_factor;
		XFLOAT rr = 0.0f, ri = 0.0f;
		pk.project2Dmodel_premul(x, y, e[0] * pf, e[1] * pf, e[3] * pf, e[4] * pf, rr, ri);
		v = make_float2(rr, ri);
	}
	const size_t row = (size_t)(row_offset + o);
	proj[row * (size_t)Pk + (size_t)j] = v;
	q[row * (size_t)Pk + (size_t)j] = v.x * v.x + v.y * v.y;
}

// 2D direct-form prep kernel: computes img_t[p * T + t] = f[p] * translatePixel(img[p], t)
// and fp[p] = sqrt(corr[p] * 0.5) using identical arithmetic to d2c_tiled::prep_kernel.
__global__ void __launch_bounds__(128)
prep_2d_kernel(
	const XFLOAT * __restrict__ trans_x,
	const XFLOAT * __restrict__ trans_y,
	const XFLOAT * __restrict__ g_real,
	const XFLOAT * __restrict__ g_imag,
	const XFLOAT * __restrict__ g_corr,
	float2 * __restrict__ img_t,
	XFLOAT * __restrict__ fp,
	int T,
	int P,
	int imgX,
	int imgY,
	int maxR)
{
	constexpr int BP = 32;
	constexpr int NT = 128;
	__shared__ int s_x[BP], s_y[BP];
	__shared__ XFLOAT s_re[BP], s_im[BP], s_f[BP];
	__shared__ XFLOAT s_tx[128], s_ty[128];

	const int tid = (int)threadIdx.x;
	const int p0 = (int)blockIdx.x * BP;
	const int n_p = min(BP, P - p0);
	if (n_p <= 0) return;

	if (tid < n_p)
	{
		const int p = p0 + tid;
		int y = p / imgX;
		int x = p - y * imgX;
		if (y > maxR)
			y -= imgY;
		const XFLOAT re = g_real[p];
		const XFLOAT im = g_imag[p];
		const XFLOAT c2 = g_corr[p] * 0.5f;
		const XFLOAT f = (c2 > 0.0f) ? sqrtf(c2) : 0.0f;
		fp[p] = f;
		s_x[tid] = x;
		s_y[tid] = y;
		s_re[tid] = re;
		s_im[tid] = im;
		s_f[tid] = f;
	}
	if (T <= 128 && tid < T)
	{
		s_tx[tid] = trans_x[tid];
		s_ty[tid] = trans_y[tid];
	}
	__syncthreads();

	const int n_out = n_p * T;
	if (tid >= n_out) return;

	const size_t base = (size_t)p0 * (size_t)T;
	for (int idx = tid; idx < n_out; idx += NT)
	{
		const int pl = idx / T;
		const int t  = idx - pl * T;
		const XFLOAT tx = (T <= 128) ? s_tx[t] : trans_x[t];
		const XFLOAT ty = (T <= 128) ? s_ty[t] : trans_y[t];
		const XFLOAT arg = __fmaf_rn((XFLOAT)s_x[pl], tx, __fmul_rn((XFLOAT)s_y[pl], ty));
		XFLOAT s, c;
		sincosf(arg, &s, &c);
		const XFLOAT re = s_re[pl];
		const XFLOAT im = s_im[pl];
		const XFLOAT f  = s_f[pl];
		const XFLOAT tr = __fmaf_rn(c, re, -__fmul_rn(s, im));
		const XFLOAT ti = __fmaf_rn(c, im,  __fmul_rn(s, re));
		img_t[base + (size_t)idx] = make_float2(__fmul_rn(tr, f), __fmul_rn(ti, f));
	}
}

// Batched multi-class combine kernel across all B members simultaneously:
// Grid: dim3((M_tile * T + 255) / 256, B), Block: 256.
// Writes out_b[(tile_row0 + row) * T + t] = seed_b + R[row*B + b] + I[b*T + t] - 2*X[row*N + b*T + t]
// and folds global multi-class min upper bound into d_ubound[b].
__global__ void __launch_bounds__(256)
combine_2d_batched_kernel(
	const XFLOAT * __restrict__ X,
	const XFLOAT * __restrict__ R,
	const double * __restrict__ inorm,
	XFLOAT * const * __restrict__ d_out_ptrs,
	const XFLOAT * __restrict__ d_seeds,
	int tile_row0,
	int M_tile,
	int T,
	int B,
	int Pk,
	unsigned int * __restrict__ d_ubound,
	int tf)
{
	const int b = (int)blockIdx.y;
	const size_t i = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
	const size_t total = (size_t)M_tile * (size_t)T;
	float key = __int_as_float(0x7f800000); // +inf
	if (i < total)
	{
		const int row = (int)(i / (size_t)T);
		const int t   = (int)(i - (size_t)row * (size_t)T);
		const size_t N = (size_t)B * (size_t)T;
		const size_t n = (size_t)b * (size_t)T + (size_t)t;
		const XFLOAT r = R[(size_t)row * (size_t)B + (size_t)b];
		const double im = inorm[n];
		const XFLOAT seed = d_seeds[b];
		const XFLOAT v = (XFLOAT)((double)seed + (double)r + im - 2.0 * (double)X[(size_t)row * N + n]);
		const size_t out_idx = ((size_t)(tile_row0 + row)) * (size_t)T + (size_t)t;
		d_out_ptrs[b][out_idx] = v;
		key = __fadd_ru(v, a2::scoreBound(r, im, seed, Pk, tf));
	}
	if (d_ubound != nullptr)
	{
		for (int off = 16; off > 0; off >>= 1)
			key = fminf(key, __shfl_down_sync(0xffffffffu, key, off));
		if ((threadIdx.x & 31) == 0)
			atomicMin(&d_ubound[b], a2::fkey(key));
	}
}

// Batched multi-class CC combine kernel:
// Matches cuda_kernel_diff2_CC_coarse: out = -(2X / sqrtf(2R)).
__global__ void __launch_bounds__(256)
combine_cc_2d_batched_kernel(
	const XFLOAT * __restrict__ X,
	const XFLOAT * __restrict__ R,
	XFLOAT * const * __restrict__ d_out_ptrs,
	int tile_row0,
	int M_tile,
	int T,
	int B)
{
	const int b = (int)blockIdx.y;
	const size_t i = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
	const size_t total = (size_t)M_tile * (size_t)T;
	if (i >= total) return;
	const int row = (int)(i / (size_t)T);
	const int t   = (int)(i - (size_t)row * (size_t)T);
	const size_t N = (size_t)B * (size_t)T;
	const XFLOAT s_weight = 2.0f * X[(size_t)row * N + (size_t)b * (size_t)T + (size_t)t];
	const XFLOAT s_norm   = 2.0f * R[(size_t)row * (size_t)B + (size_t)b];
	const size_t out_idx  = ((size_t)(tile_row0 + row)) * (size_t)T + (size_t)t;
	d_out_ptrs[b][out_idx] = -(s_weight / sqrtf(s_norm));
}

// Batched rescore selection across all B particles and M_tile * T entries.
__global__ void __launch_bounds__(256)
rescore_select_2d_batched_kernel(
	const XFLOAT * __restrict__ R,
	const double * __restrict__ inorm,
	XFLOAT * const * __restrict__ d_out_ptrs,
	const XFLOAT * __restrict__ d_seeds,
	int tile_row0,
	int M_tile,
	int T,
	int B,
	int Pk,
	float win,
	const unsigned int * __restrict__ d_ubound,
	unsigned int * __restrict__ d_cnt,
	unsigned int * __restrict__ d_list,
	int cap,
	int tf)
{
	const int b = (int)blockIdx.y;
	const size_t i = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
	const size_t total = (size_t)M_tile * (size_t)T;
	if (i >= total) return;
	const int row = (int)(i / (size_t)T);
	const int t   = (int)(i - (size_t)row * (size_t)T);
	const size_t out_idx = ((size_t)(tile_row0 + row)) * (size_t)T + (size_t)t;
	const XFLOAT v = d_out_ptrs[b][out_idx];
	const XFLOAT seed = d_seeds[b];
	const float u = a2::funkey(d_ubound[b]);
	const bool neg = !(v >= seed);
	if (neg || __fsub_rd(v, a2::scoreBound(R[(size_t)row * (size_t)B + (size_t)b],
	                                        inorm[(size_t)b * (size_t)T + (size_t)t],
	                                        seed, Pk, tf)) <= __fadd_ru(u, win))
	{
		const unsigned int k = atomicAdd(&d_cnt[b], 1u);
		if (k < (unsigned int)cap)
			d_list[(size_t)b * (size_t)cap + (size_t)k] = (unsigned int)i;
	}
}

// Batched exact FP32 direct-form rescore kernel: Grid = dim3(64, B), Block = 256 (8 warps/block).
__global__ void __launch_bounds__(256)
rescore_2d_batched_kernel(
	const float2 * __restrict__ proj,
	const int * __restrict__ kmap,
	int Pk,
	const float2 * __restrict__ img_t_all, // [B][P * T]
	const XFLOAT * __restrict__ fp_all,    // [B][P]
	XFLOAT * const * __restrict__ d_out_ptrs,
	const XFLOAT * __restrict__ d_seeds,
	int tile_row0,
	int M_tile,
	int T,
	int P,
	const unsigned int * __restrict__ d_cnt,
	const unsigned int * __restrict__ d_list,
	int cap)
{
	const int b = (int)blockIdx.y;
	const unsigned int c = d_cnt[b];
	if (c == 0u) return;
	const bool all = (c > (unsigned int)cap);
	const size_t n = all ? ((size_t)M_tile * (size_t)T) : (size_t)c;
	const int lane = (int)(threadIdx.x & 31u);
	const size_t warp = ((size_t)blockIdx.x * 256u + (size_t)threadIdx.x) >> 5;
	const size_t nwarps = ((size_t)gridDim.x * 256u) >> 5;

	const float2 *img_t = img_t_all + (size_t)b * (size_t)P * (size_t)T;
	const XFLOAT *fp    = fp_all    + (size_t)b * (size_t)P;
	XFLOAT *out         = d_out_ptrs[b];
	const XFLOAT seed   = d_seeds[b];

	for (size_t k = warp; k < n; k += nwarps)
	{
		const size_t i = all ? k : (size_t)d_list[(size_t)b * (size_t)cap + k];
		const int row = (int)(i / (size_t)T);
		const int t   = (int)(i - (size_t)row * (size_t)T);
		float acc = 0.0f;
		for (int p = lane; p < P; p += 32)
		{
			const int j = kmap[p];
			float2 v = (j >= 0) ? proj[(size_t)row * (size_t)Pk + (size_t)j] : make_float2(0.0f, 0.0f);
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
		{
			const size_t out_idx = ((size_t)(tile_row0 + row)) * (size_t)T + (size_t)t;
			out[out_idx] = seed + acc;
		}
	}
}

// ---------------------------------------------------------------------------
// Per-iteration shared 2D rotated-reference matrix cache on MlDeviceBundle
// ---------------------------------------------------------------------------

struct CacheKey2D
{
	int iter = -1;
	uint64_t layeredGen = 0;
	long O = 0, P = 0, imgX = 0, imgY = 0, maxR = 0, maxR2_padded = 0;
	unsigned int padBits = 0;
	unsigned long long eulerHash = 0;
	std::vector<int> activeClasses;

	bool operator==(const CacheKey2D &o) const
	{
		return iter == o.iter && layeredGen == o.layeredGen &&
		       O == o.O && P == o.P && imgX == o.imgX && imgY == o.imgY &&
		       maxR == o.maxR && maxR2_padded == o.maxR2_padded &&
		       padBits == o.padBits && eulerHash == o.eulerHash &&
		       activeClasses == o.activeClasses;
	}
};

struct CacheEntry2D
{
	bool valid = false;
	bool tiled = false; // true if full K_active matrix exceeded budget -> only idx/kmap cached, Proj/Q built per K_tile
	CacheKey2D key;
	CudaCustomAllocator::Alloc *alloc = nullptr;
	float2 *proj = nullptr; // [K_active * O][Pk] when !tiled
	XFLOAT *q    = nullptr; // [K_active * O][Pk] when !tiled
	int    *idx  = nullptr; // [Pk]
	int    *kmap = nullptr; // [P]
	long    Pk   = 0;
	long    kept = 0;
	int     K_tile = 0;
	size_t  bytes = 0;
	std::atomic<bool> tf32_disabled{false};
	std::atomic<bool> tf32_probed{false};
};

struct CachedEulerHash2D
{
	const XFLOAT *ptr;
	size_t        count;
	unsigned long long hash;
};

struct BundleCache2D
{
	std::mutex m;
	std::vector<std::unique_ptr<CacheEntry2D>> entries;
	std::vector<CachedEulerHash2D> eulerHashes;
};

static std::mutex g_cache2d_create_mutex;

inline BundleCache2D *getBundleCache(MlDeviceBundle *bundle)
{
	std::lock_guard<std::mutex> lk(g_cache2d_create_mutex);
	if (bundle->a2_2dcache == NULL)
		bundle->a2_2dcache = (void *)(new BundleCache2D());
	return (BundleCache2D *)bundle->a2_2dcache;
}

inline bool keptPixels2D(int imgX, int imgY, int maxR, int maxR2_padded, float pf, long P, float lmin, float F, std::vector<int> &kept)
{
	kept.clear();
	const double s = (double)lmin - 1e-4 * (double)F;
	if (!(s > 0.0) || !std::isfinite(s))
		return false;
	const double pad2 = (double)pf * (double)pf;
	const double lim = (double)maxR2_padded + 1.0;
	for (long p = 0; p < P; p++)
	{
		long y = p / imgX;
		long x = p - y * imgX;
		if (y > maxR)
			y -= imgY;
		if (pad2 * (double)(x * x + y * y) * s < lim)
			kept.push_back((int)p);
	}
	return true;
}

inline CacheEntry2D *ensureCache(
	MlOptimiserCuda *inst,
	const CacheKey2D &key,
	const XFLOAT *d_eulers,
	AccPtrFactory &ptrFactory)
{
	BundleCache2D *bcache = getBundleCache(inst->bundle);
	std::lock_guard<std::mutex> lk(bcache->m);
	for (auto &ep : bcache->entries)
		if (ep->valid && ep->key == key)
			return ep.get();

	// Cap cached entries per iteration (thread-safe: never free in-use entries until a2_2dReleaseCache)
	if (bcache->entries.size() >= 8u)
		return nullptr;

	std::unique_ptr<CacheEntry2D> bc(new CacheEntry2D());
	cudaStream_t st = cudaStreamPerThread;
	const int P = (int)key.P;
	const int O = (int)key.O;
	const int K = (int)key.activeClasses.size();
	float pf = 0.0f;
	std::memcpy(&pf, &key.padBits, sizeof(pf));

	std::vector<int> kept;
	bool compact = false;
	if (kcompactOn())
	{
		AccPtr<unsigned int> d_g = ptrFactory.make<unsigned int>((size_t)2);
		d_g.allAlloc();
		HANDLE_ERROR(cudaMemsetAsync(~d_g, 0xff, sizeof(unsigned int), st));
		HANDLE_ERROR(cudaMemsetAsync(~d_g + 1, 0, sizeof(unsigned int), st));
		euler_gram_2d_kernel<<<16, 128, 0, st>>>(d_eulers, key.O, ~d_g);
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
		d_g.cpToHost();
		d_g.streamSync();
		float lmin = 0.0f, F = 0.0f;
		unsigned int hg0 = d_g[0], hg1 = d_g[1];
		std::memcpy(&lmin, &hg0, sizeof(float));
		std::memcpy(&F, &hg1, sizeof(float));
		compact = keptPixels2D((int)key.imgX, (int)key.imgY, (int)key.maxR, (int)key.maxR2_padded, pf, key.P, lmin, F, kept);
	}
	if (!compact)
	{
		kept.resize((size_t)P);
		for (int p = 0; p < P; p++) kept[p] = p;
	}

	const long nkept = (long)kept.size();
	const long Pk = compact ? ((nkept + 3) / 4) * 4 : (long)P;
	std::vector<int> h_idx((size_t)Pk, -1);
	std::vector<int> h_kmap((size_t)P, -1);
	for (long j = 0; j < nkept; j++)
	{
		h_idx[j] = kept[j];
		h_kmap[kept[j]] = (int)j;
	}

	auto al = [](size_t b) { return ((b + 255) / 256) * 256; };
	const size_t b_idx  = al((size_t)Pk * sizeof(int));
	const size_t b_kmap = al((size_t)P * sizeof(int));
	const size_t M_tot  = (size_t)K * (size_t)O;
	const size_t b_proj = al(M_tot * (size_t)Pk * sizeof(float2));
	const size_t b_q    = al(M_tot * (size_t)Pk * sizeof(XFLOAT));
	const size_t full_bytes = b_proj + b_q + b_idx + b_kmap;

	// Strictly dynamic VRAM budget against actual free VRAM:
	// - 24 GiB+ GPUs: up to freeB/3 (e.g. ~7.5 GiB on 24 GiB RTX 4090) -> full (K_active*O) x Pk resident, zero unnecessary tiling
	// - 11-12 GiB GPUs: up to freeB/3 with >= 1 GiB headroom -> auto-tiles cleanly across K_tile chunks with 0 OOMs
	size_t freeB = 0, totalB = 0;
	if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess)
	{
		cudaGetLastError();
		freeB = inst->allocator->getInitFreeBytes();
	}
	const size_t minHeadroom = (totalB >= (16ULL << 30)) ? (2ULL << 30) : (1ULL << 30);
	const size_t availForCache = (freeB > minHeadroom) ? (freeB - minHeadroom) : (64ULL << 20);
	const size_t vramCap = std::max<size_t>((64ULL << 20), std::min(availForCache, freeB / 3));
	const size_t explicitCap = maxCacheBytes();
	const size_t budget = (explicitCap > 0) ? std::min(explicitCap, vramCap) : vramCap;
	const size_t keepFree = std::min<size_t>(a2::keepFreeBytes() / 2, (512ULL << 20));

	bool wantFull = (full_bytes <= budget) && (M_tot * (size_t)Pk * 2 <= (size_t)INT_MAX);
	if (wantFull)
		bc->alloc = inst->allocator->tryAlloc(full_bytes, keepFree);

	if (bc->alloc != nullptr)
	{
		bc->tiled = false;
		bc->K_tile = K;
		bc->bytes = full_bytes;
		bc->proj = reinterpret_cast<float2 *>(bc->alloc->getPtr());
		bc->q    = reinterpret_cast<XFLOAT *>(bc->alloc->getPtr() + b_proj);
		bc->idx  = reinterpret_cast<int *>(bc->alloc->getPtr() + b_proj + b_q);
		bc->kmap = reinterpret_cast<int *>(bc->alloc->getPtr() + b_proj + b_q + b_idx);
		HANDLE_ERROR(cudaMemcpyAsync(bc->idx,  h_idx.data(),  (size_t)Pk * sizeof(int), cudaMemcpyHostToDevice, st));
		HANDLE_ERROR(cudaMemcpyAsync(bc->kmap, h_kmap.data(), (size_t)P * sizeof(int),  cudaMemcpyHostToDevice, st));

		const int pBlocks = (int)((Pk + 127) / 128);
#ifdef RELION_CUDA_FLOAT2_TEX
		if (inst->bundle->layered2DValid &&
		    key.activeClasses.back() < inst->bundle->layered2DLayers)
		{
			AccPtr<int> d_cls = ptrFactory.make<int>((size_t)K);
			fine2d::uploadViaPinnedStage(d_cls, key.activeClasses.data(), (size_t)K, st);
			const unsigned nblocks = (unsigned)((size_t)K * (size_t)O * (size_t)pBlocks);
			build_proj_2d_layered_kernel<<<nblocks, 128, 0, st>>>(
				inst->bundle->layered2DTex, d_eulers, ~d_cls, bc->idx,
				bc->proj, bc->q, K, O, (int)Pk, pBlocks,
				(int)key.imgX, (int)key.imgY, inst->bundle->layered2DInitY,
				(int)key.maxR, (int)key.maxR2_padded, pf);
		}
		else
#endif
		{
			for (int ci = 0; ci < K; ci++)
			{
				const int ic = key.activeClasses[(size_t)ci];
				AccProjectorKernel pk = AccProjectorKernel::makeKernel(
					inst->bundle->projectors[ic],
					(int)key.imgX, (int)key.imgY, 1, (int)key.imgX - 1);
				dim3 g((unsigned)pBlocks, (unsigned)O);
				build_proj_2d_single_kernel<<<g, 128, 0, st>>>(
					pk, d_eulers, bc->idx, bc->proj, bc->q, ci * O, O, (int)Pk);
			}
		}
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
		HANDLE_ERROR(cudaStreamSynchronize(st));
	}
	else
	{
		// Tiled mode: cache ONLY idx & kmap; build K_tile chunks on the fly in per-batch workspace
		const size_t meta_bytes = b_idx + b_kmap;
		bc->alloc = inst->allocator->tryAlloc(meta_bytes, (64ULL << 20));
		if (bc->alloc == nullptr)
			return nullptr;
		bc->tiled = true;
		const size_t per_class_bytes = (size_t)O * (size_t)Pk * (sizeof(float2) + sizeof(XFLOAT));
		const size_t tile_budget = std::max<size_t>(per_class_bytes, std::min<size_t>(budget, (256ULL << 20)));
		bc->K_tile = (int)std::max<size_t>(1u, std::min<size_t>((size_t)K, tile_budget / std::max<size_t>(1u, per_class_bytes)));
		bc->bytes = meta_bytes;
		bc->proj = nullptr;
		bc->q    = nullptr;
		bc->idx  = reinterpret_cast<int *>(bc->alloc->getPtr());
		bc->kmap = reinterpret_cast<int *>(bc->alloc->getPtr() + b_idx);
		HANDLE_ERROR(cudaMemcpyAsync(bc->idx,  h_idx.data(),  (size_t)Pk * sizeof(int), cudaMemcpyHostToDevice, st));
		HANDLE_ERROR(cudaMemcpyAsync(bc->kmap, h_kmap.data(), (size_t)P * sizeof(int),  cudaMemcpyHostToDevice, st));
		HANDLE_ERROR(cudaStreamSynchronize(st));
	}

	bc->Pk = Pk;
	bc->kept = nkept;
	bc->key = key;
	bc->valid = true;
	totals().cache_builds++;
	CacheEntry2D *ret = bc.get();
	bcache->entries.push_back(std::move(bc));
	return ret;
}

// ---------------------------------------------------------------------------
// Member & Stage A / B / C for 2D Batched Engine
// ---------------------------------------------------------------------------

struct Member2D
{
	unsigned long part_id_sorted;
	long int part_id;
	SamplingParameters sp;
	OptimisationParamters op;
	IndexedDataArray CoarsePassWeights;
	IndexedDataArray FinePassWeights;
	std::vector<IndexedDataArrayMask> FinePassClassMasks;
	ProjectionParams FineProjectionData;
	AccPtr<XFLOAT> Mweight;
	std::vector<AccProjectorPlan> projectorPlans;
	AccPtr<XFLOAT> allWeights, Fimg_, trans_xyz, corr_img;
	unsigned long translation_num = 0, image_size = 0, weightsPerPart = 0;
	size_t allWeights_size = 0;
	XFLOAT seed = 0;
	std::vector<int> activeClasses;
	std::vector<size_t> classPos;
	unsigned long sharedO = 0;
	const XFLOAT *sharedEulers = nullptr;
	bool uniform2D = false;
	bool scored = false;

	Member2D(AccPtrFactory &ptrFactory, unsigned long pid_sorted, long int pid, int nr_classes, CudaCustomAllocator *allocator):
		part_id_sorted(pid_sorted), part_id(pid),
		op(1, pid, false),
		CoarsePassWeights(ptrFactory),
		FinePassWeights(ptrFactory),
		FinePassClassMasks(std::vector<IndexedDataArrayMask>(nr_classes, ptrFactory)),
		FineProjectionData(nr_classes),
		Mweight(ptrFactory.make<XFLOAT>()),
		projectorPlans(0, allocator),
		allWeights(ptrFactory.make<XFLOAT>((size_t)0)),
		Fimg_(ptrFactory.make<XFLOAT>((size_t)0)),
		trans_xyz(ptrFactory.make<XFLOAT>((size_t)0)),
		corr_img(ptrFactory.make<XFLOAT>((size_t)0)),
		classPos((size_t)nr_classes, 0)
	{}

	void releaseCoarseInputs()
	{
		Fimg_.freeIfSet();
		trans_xyz.freeIfSet();
		corr_img.freeIfSet();
	}
};

template <class MlClass>
inline bool isBlockEligible2D(MlClass *inst)
{
	MlOptimiser *b = inst->baseMLO;
	if (inst->refIs3D || inst->dataIs3D || b->mymodel.ref_dim != 2 || b->mymodel.data_dim != 2)
		return false;
	if (!enabled() && !e1Enabled())
		return false;
	if (b->mymodel.nr_bodies != 1 || b->mydata.is_tomo || b->do_helical_refine ||
	    b->do_skip_align || b->do_skip_rotate || b->do_only_sample_tilt)
		return false;
	if (b->mymodel.orientational_prior_mode != NOPRIOR)
		return false;
#ifdef RELION_PPS_EXP
	if (b->shouldUseDeepJointPPS())
		return false;
#endif
	if (b->adaptive_oversampling <= 0)
		return false;
	return relion_cuda::allowsBatchedScoring(inst->bundle->compute_capability_major);
}

template <class MlClass>
void stageAPrepare2D(MlClass *accMLO, Member2D &m, int thread_id, AccPtrFactory &ptrFactory)
{
	MlOptimiser *baseMLO = accMLO->baseMLO;
	SamplingParameters &sp = m.sp;
	OptimisationParamters &op = m.op;
	const int ibody = 0;
	sp.nr_images = 1;
	sp.iclass_min = 0;
	sp.iclass_max = baseMLO->mymodel.nr_classes - 1;

	if (baseMLO->do_generate_seeds)
	{
		if (baseMLO->do_firstiter_cc && baseMLO->iter == 1)
			sp.iclass_min = sp.iclass_max = 0;
		else if ((baseMLO->do_firstiter_cc && baseMLO->iter == 2) ||
		         (!baseMLO->do_firstiter_cc && baseMLO->iter == 1))
		{
			long int idx = m.part_id_sorted - baseMLO->exp_my_first_part_id;
			if (idx >= (long int)baseMLO->exp_random_class_some_particles.size())
				REPORT_ERROR("BUG: expectationOneParticle idx>random_class_some_particles.size()");
			sp.iclass_min = sp.iclass_max = baseMLO->exp_random_class_some_particles[idx];
		}
	}

	op.metadata_offset = (unsigned)(m.part_id_sorted - baseMLO->exp_my_first_part_id);
	getFourierTransformsAndCtfs<MlClass>(m.part_id, op, sp, baseMLO, accMLO, ptrFactory, ibody, NULL);

	sp.itrans_min = 0;
	sp.itrans_max = baseMLO->sampling.NrTranslationalSamplings() - 1;
	sp.idir_min = sp.ipsi_min = 0;
	sp.idir_max = baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior) - 1;
	sp.ipsi_max = baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior) - 1;
	op.significant_weight = -1.;
	sp.current_oversampling = 0;
	sp.nr_dir = baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior);
	sp.nr_psi = baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior);
	sp.nr_trans = baseMLO->sampling.NrTranslationalSamplings();
	sp.nr_oversampled_rot = baseMLO->sampling.oversamplingFactorOrientations(sp.current_oversampling);
	sp.nr_oversampled_trans = baseMLO->sampling.oversamplingFactorTranslations(sp.current_oversampling);
	op.min_diff2 = 0.;

	const bool cc = (baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc;
	m.weightsPerPart = baseMLO->mymodel.nr_classes * sp.nr_dir * sp.nr_psi * sp.nr_trans * sp.nr_oversampled_rot * sp.nr_oversampled_trans;
	if (cc)
		op.Mweight.resizeNoCp(1, 1, 1, m.weightsPerPart);

	std::vector<MultidimArray<Complex>> dummy;
	std::vector<std::vector<MultidimArray<Complex>>> dummy2;
	MultidimArray<RFLOAT> dummyRF;
	baseMLO->precalculateShiftedImagesCtfsAndInvSigma2s(false, false, op.part_id, sp.current_oversampling, op.metadata_offset,
		sp.itrans_min, sp.itrans_max, op.Fimg, dummy, op.Fctf, op.old_offset, dummy2, dummy2,
		op.local_Fctf, op.local_sqrtXi2, op.local_Minvsigma2, op.FstMulti, dummyRF);

	int optics_group = baseMLO->mydata.getOpticsGroup(op.part_id);
	int group_id = baseMLO->mydata.getGroupId(op.part_id);
	RFLOAT my_pixel_size = baseMLO->mydata.getImagePixelSize(op.part_id);

	if (accMLO->generateProjectionPlanOnTheFly)
	{
		m.projectorPlans.resize(baseMLO->mymodel.nr_classes, (CudaCustomAllocator *)accMLO->getAllocator());
		Matrix2D<RFLOAT> mag;
		mag.initIdentity(3);
		mag = baseMLO->mydata.obsModel.applyAnisoMag(mag, optics_group);
		mag = baseMLO->mydata.obsModel.applyScaleDifference(mag, optics_group, baseMLO->mymodel.ori_size, baseMLO->mymodel.pixel_size);
		Matrix2D<RFLOAT> MBL, MBR;
		if (!mag.isIdentity()) MBL = mag;
		auto sameDirMask = [&](unsigned long a, unsigned long b) -> bool {
			const auto &pa = baseMLO->mymodel.pdf_direction[a];
			const auto &pb = baseMLO->mymodel.pdf_direction[b];
			if (pa.nzyxdim != pb.nzyxdim) return false;
			for (size_t k = 0; k < (size_t)pa.nzyxdim; k++)
				if ((pa.data[k] > 0.) != (pb.data[k] > 0.)) return false;
			return true;
		};
		long shared_src = -1;
		for (unsigned long ic = sp.iclass_min; ic <= sp.iclass_max; ic++)
		{
			if (baseMLO->mymodel.pdf_class[ic] > 0.)
			{
				if (shared_src >= 0 && sameDirMask(ic, (unsigned long)shared_src))
				{
					m.projectorPlans[ic].setupSharingEulers(
						m.projectorPlans[(unsigned long)shared_src],
						(ic - (unsigned long)shared_src) * sp.nr_dir * sp.nr_psi);
				}
				else
				{
					m.projectorPlans[ic].setup(
						baseMLO->sampling, op.directions_prior, op.psi_prior,
						op.pointer_dir_nonzeroprior, op.pointer_psi_nonzeroprior, NULL,
						baseMLO->mymodel.pdf_class, baseMLO->mymodel.pdf_direction,
						sp.nr_dir, sp.nr_psi, sp.idir_min, sp.idir_max, sp.ipsi_min, sp.ipsi_max,
						sp.itrans_min, sp.itrans_max, 0, 1, ic, true, !IS_NOT_INV,
						baseMLO->do_skip_align, baseMLO->do_skip_rotate,
						baseMLO->mymodel.orientational_prior_mode, MBL, MBR);
					if (shared_src < 0) shared_src = (long)ic;
				}
			}
		}
	}
	else
	{
		m.projectorPlans = accMLO->bundle->coarseProjectionPlans;
	}

	m.translation_num = (sp.itrans_max - sp.itrans_min + 1) * sp.nr_oversampled_trans;
	m.image_size = op.local_Minvsigma2.nzyxdim;

	m.activeClasses.clear();
	m.allWeights_size = 0;
	m.sharedO = 0;
	m.sharedEulers = nullptr;
	m.uniform2D = true;

	for (unsigned long ic = sp.iclass_min; ic <= sp.iclass_max; ic++)
	{
		m.classPos[ic] = m.allWeights_size;
		const unsigned long onum = m.projectorPlans[ic].orientation_num;
		if (onum > 0)
		{
			m.activeClasses.push_back((int)ic);
			m.allWeights_size += onum * m.translation_num;
			if (m.sharedO == 0)
			{
				m.sharedO = onum;
				m.sharedEulers = ~m.projectorPlans[ic].eulers;
			}
			else if (onum != m.sharedO || ~m.projectorPlans[ic].eulers != m.sharedEulers)
			{
				m.uniform2D = false;
			}
		}
	}
	if (m.activeClasses.empty() || m.sharedO == 0 || m.sharedEulers == nullptr || m.translation_num == 0 || m.image_size == 0)
		m.uniform2D = false;

	m.allWeights.setSize(m.allWeights_size);
	m.allWeights.deviceAlloc();
	m.Fimg_.setSize((size_t)m.image_size * 2);
	m.trans_xyz.setSize((size_t)m.translation_num * 3);
	m.corr_img.setSize((size_t)m.image_size);

	if (getVdamPipeOptMode() > 0)
	{
		struct TransXyzCache
		{
			const MlOptimiser *owner = nullptr;
			int iter = -1;
			int optics_group = -1;
			unsigned long translation_num = 0;
			int full_size = 0;
			RFLOAT pixel_size = 0.0;
			RFLOAT offset_range = 0.0;
			RFLOAT offset_step = 0.0;
			RFLOAT random_perturbation = 0.0;
			std::vector<XFLOAT> data;
		};
		static thread_local TransXyzCache tcache;
		const int full_sz = baseMLO->image_full_size[optics_group];
		const RFLOAT cur_off_range = baseMLO->sampling.offset_range;
		const RFLOAT cur_off_step  = baseMLO->sampling.offset_step;
		const RFLOAT cur_pert      = baseMLO->sampling.random_perturbation;
		if (tcache.owner != baseMLO || tcache.iter != baseMLO->iter ||
		    tcache.optics_group != optics_group || tcache.translation_num != m.translation_num ||
		    tcache.full_size != full_sz || tcache.pixel_size != my_pixel_size ||
		    tcache.offset_range != cur_off_range || tcache.offset_step != cur_off_step ||
		    tcache.random_perturbation != cur_pert)
		{
			tcache.data.resize((size_t)m.translation_num * 3);
			std::vector<RFLOAT> txv, tyv, tzv;
			for (long int it = 0; it < (long int)m.translation_num; it++)
			{
				baseMLO->sampling.getTranslationsInPixel(it, 0, my_pixel_size, txv, tyv, tzv, false);
				tcache.data[it]                         = (XFLOAT)(-2.0 * PI * txv[0] / (double)full_sz);
				tcache.data[m.translation_num + it]     = (XFLOAT)(-2.0 * PI * tyv[0] / (double)full_sz);
				tcache.data[2 * m.translation_num + it] = (XFLOAT)0.0;
			}
			tcache.owner = baseMLO;
			tcache.iter = baseMLO->iter;
			tcache.optics_group = optics_group;
			tcache.translation_num = m.translation_num;
			tcache.full_size = full_sz;
			tcache.pixel_size = my_pixel_size;
			tcache.offset_range = cur_off_range;
			tcache.offset_step = cur_off_step;
			tcache.random_perturbation = cur_pert;
		}
		fine2d::uploadViaPinnedStage(m.trans_xyz, tcache.data.data(), tcache.data.size(), cudaStreamPerThread);
	}
	else
	{
		std::vector<XFLOAT> h_trans_xyz((size_t)m.translation_num * 3);
		std::vector<RFLOAT> txv, tyv, tzv;
		for (long int it = 0; it < (long int)m.translation_num; it++)
		{
			baseMLO->sampling.getTranslationsInPixel(it, 0, my_pixel_size, txv, tyv, tzv, false);
			h_trans_xyz[it]                         = (XFLOAT)(-2.0 * PI * txv[0] / (double)baseMLO->image_full_size[optics_group]);
			h_trans_xyz[m.translation_num + it]     = (XFLOAT)(-2.0 * PI * tyv[0] / (double)baseMLO->image_full_size[optics_group]);
			h_trans_xyz[2 * m.translation_num + it] = (XFLOAT)0.0;
		}
		fine2d::uploadViaPinnedStage(m.trans_xyz, h_trans_xyz.data(), h_trans_xyz.size(), cudaStreamPerThread);
	}

	const XFLOAT scale_correction = baseMLO->do_scale_correction ? (XFLOAT)baseMLO->mymodel.scale_correction[group_id] : (XFLOAT)1.0;
	const int exp_current_image_size = (baseMLO->strict_highres_exp > 0. || baseMLO->adaptive_oversampling > 0)
		? baseMLO->image_coarse_size[optics_group]
		: baseMLO->image_current_size[optics_group];

	XFLOAT *s10minv = h7s10PassMinv(accMLO, op, ptrFactory, m.image_size, exp_current_image_size, optics_group);
	const bool s10host = (s10minv == NULL) || h7s10::checking();
	if (s10host)
	{
		m.Fimg_.allAlloc();
		m.corr_img.allAlloc();
		h7s10EnsureHost(op);
		MultidimArray<Complex> Fimg;
		windowFourierTransform(op.Fimg[0], Fimg, exp_current_image_size);
		for (unsigned long i = 0; i < m.image_size; i++)
		{
			XFLOAT pixel_correction = (XFLOAT)1.0 / scale_correction;
			if (baseMLO->do_ctf_correction && fabs(op.local_Fctf[0].data[i]) > 1e-8 && baseMLO->refs_are_ctf_corrected)
				pixel_correction /= (XFLOAT)op.local_Fctf[0].data[i];
			m.Fimg_[i]                = (XFLOAT)Fimg.data[i].real * pixel_correction;
			m.Fimg_[m.image_size + i] = (XFLOAT)Fimg.data[i].imag * pixel_correction;
		}
		buildCorrImage(baseMLO, op, m.corr_img, 0, group_id);
	}
	else
	{
		m.Fimg_.deviceAlloc();
		m.corr_img.deviceAlloc();
	}
	if (s10minv != NULL)
		h7s10PassLaunch(baseMLO, accMLO, op, s10minv, m.Fimg_, m.corr_img, m.image_size, exp_current_image_size, group_id, scale_correction);
	else
	{
		m.Fimg_.cpToDevice();
		m.corr_img.cpToDevice();
	}

	m.seed = cc ? (XFLOAT)0.0 : (XFLOAT)(op.highres_Xi2_img[0] / 2.0);
}

// Fallback coarse scorer for a single 2D member (writes compact weights into outWeights).
template <class MlClass>
void runFallbackCoarse2D(MlClass *accMLO, Member2D &m, AccPtr<XFLOAT> &outWeights, AccPtrFactory &ptrFactory)
{
	MlOptimiser *baseMLO = accMLO->baseMLO;
	const bool cc = (baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc;
	cudaStream_t st = cudaStreamPerThread;
#ifdef RELION_CUDA_FLOAT2_TEX
	if (!cc && m.uniform2D && accMLO->bundle->layered2DValid &&
	    m.activeClasses.size() > 1 && m.translation_num <= D2C_BLOCK_SIZE_2D &&
	    m.activeClasses.back() < accMLO->bundle->layered2DLayers)
	{
		const int num_active = (int)m.activeClasses.size();
		const int num_orient_blocks = (int)((m.sharedO + (unsigned long)D2C_EULERS_PER_BLOCK_2D - 1ul) / (unsigned long)D2C_EULERS_PER_BLOCK_2D);
		const int imgMaxR = m.op.local_Minvsigma2.xdim - 1;
		const int maxR = (accMLO->bundle->layered2DMaxR >= imgMaxR) ? imgMaxR : accMLO->bundle->layered2DMaxR;
		const XFLOAT pf = accMLO->bundle->layered2DPadFactor;
		const int maxR2_padded = (int)((XFLOAT)(maxR * maxR) * pf * pf);

		AccPtr<int> d_ac = ptrFactory.make<int>((size_t)num_active);
		fine2d::uploadViaPinnedStage(d_ac, m.activeClasses.data(), (size_t)num_active, st);

		dim3 grid_mc((unsigned)num_orient_blocks, (unsigned)num_active);
		fine2d::cuda_kernel_diff2_coarse_2d_multiclass_compact<D2C_BLOCK_SIZE_2D, D2C_EULERS_PER_BLOCK_2D, 4>
			<<<grid_mc, D2C_BLOCK_SIZE_2D, 0, st>>>(
				m.sharedEulers,
				&(~m.trans_xyz)[0],
				&(~m.trans_xyz)[m.translation_num],
				&(~m.Fimg_)[0],
				&(~m.Fimg_)[m.image_size],
				accMLO->bundle->layered2DTex,
				m.op.local_Minvsigma2.xdim,
				m.op.local_Minvsigma2.ydim,
				accMLO->bundle->layered2DInitY,
				maxR,
				maxR2_padded,
				pf,
				~m.corr_img,
				~outWeights,
				~d_ac,
				(int)m.sharedO,
				(int)m.translation_num,
				(int)m.image_size,
				m.seed);
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
		return;
	}
#endif
	// General per-class fallback (handles CC, K=1, non-uniform plans, T > D2C_BLOCK_SIZE_2D)
	deviceInitValue<XFLOAT>(outWeights, cc ? (XFLOAT)0.0 : m.seed);
	DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->mainEvent, st));
	const unsigned n_cstreams = (unsigned)std::max<size_t>(1, accMLO->classStreams.size());
	uint16_t touched_mask = 0;
	for (int ic : m.activeClasses)
	{
		const unsigned sidx = (unsigned)((unsigned)ic % n_cstreams);
		if (!(touched_mask & (1u << sidx)))
		{
			DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(accMLO->classStreams[sidx], accMLO->mainEvent, 0));
			touched_mask |= (uint16_t)(1u << sidx);
		}
		AccProjectorKernel pk = AccProjectorKernel::makeKernel(
			accMLO->bundle->projectors[ic],
			m.op.local_Minvsigma2.xdim, m.op.local_Minvsigma2.ydim, m.op.local_Minvsigma2.zdim,
			m.op.local_Minvsigma2.xdim - 1);
		runDiff2KernelCoarse(
			pk,
			&(~m.trans_xyz)[0],
			&(~m.trans_xyz)[m.translation_num],
			&(~m.trans_xyz)[2 * m.translation_num],
			~m.corr_img,
			&(~m.Fimg_)[0],
			&(~m.Fimg_)[m.image_size],
			~m.projectorPlans[ic].eulers,
			&(~outWeights)[m.classPos[ic]],
			(XFLOAT)m.op.local_sqrtXi2[0],
			m.projectorPlans[ic].orientation_num,
			m.translation_num,
			m.image_size,
			accMLO->classStreams[sidx],
			cc,
			false);
	}
	for (unsigned s = 0; s < n_cstreams; s++)
	{
		if (touched_mask & (1u << s))
		{
			DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->classEvents[s], accMLO->classStreams[s]));
			DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(st, accMLO->classEvents[s], 0));
		}
	}
}

template <class MlClass>
void runFallbackCoarse2D(MlClass *accMLO, Member2D &m, AccPtrFactory &ptrFactory)
{
	runFallbackCoarse2D(accMLO, m, m.allWeights, ptrFactory);
	m.scored = true;
}

// RELION_A2_2D=2 live self-check: compares A2-2D coarse diff2 directly against legacy kernel.
template <class MlClass>
void verifyCoarse2D(MlClass *accMLO, Member2D &m, bool cc, bool usedTf32, AccPtrFactory &ptrFactory)
{
	static std::atomic<int> chk_cnt{0};
	if (chk_cnt.fetch_add(1) >= 32)
		return;
	const size_t n = m.allWeights_size;
	if (n == 0) return;

	cudaStream_t st = cudaStreamPerThread;
	std::vector<XFLOAT> got(n), ref(n);
	HANDLE_ERROR(cudaMemcpyAsync(got.data(), ~m.allWeights, n * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));

	AccPtr<XFLOAT> refBuf = ptrFactory.make<XFLOAT>(n);
	refBuf.deviceAlloc();
	runFallbackCoarse2D(accMLO, m, refBuf, ptrFactory);

	HANDLE_ERROR(cudaMemcpyAsync(ref.data(), ~refBuf, n * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
	HANDLE_ERROR(cudaStreamSynchronize(st));

	double min_got = std::numeric_limits<double>::infinity();
	double min_ref = std::numeric_limits<double>::infinity();
	for (size_t i = 0; i < n; i++)
	{
		if ((double)got[i] < min_got) min_got = (double)got[i];
		if ((double)ref[i] < min_ref) min_ref = (double)ref[i];
	}
	const double min_rel = std::fabs(min_got - min_ref) / std::max(1.0, std::fabs(min_ref));
	if (min_rel > 1e-4)
	{
		totals().a2_mismatches++;
		std::fprintf(stderr, "A2_2D=2 min_diff2 mismatch: got=%.8g ref=%.8g rel=%.6g cc=%d tf=%d\n",
				min_got, min_ref, min_rel, (int)cc, (int)usedTf32);
		REPORT_ERROR("RELION_A2_2D=2 self-check: min_diff2 mismatch");
	}

	const double check_win = (cc || !usedTf32) ? 1e30 : (double)std::max(1.0f, window() - 5.0f);
	size_t n_sig_got = 0, n_sig_ref = 0;
	for (size_t i = 0; i < n; i++)
	{
		const double rv = (double)ref[i];
		const double gv = (double)got[i];
		if (!cc)
		{
			if (rv - min_ref <= 20.0) n_sig_ref++;
			if (gv - min_got <= 20.0) n_sig_got++;
		}
		if (cc || !usedTf32 || (rv <= min_ref + check_win))
		{
			const double err = std::fabs(gv - rv);
			const double tol = 1e-4 * std::max(1.0, std::fabs(rv));
			if (err > tol)
			{
				totals().a2_mismatches++;
				std::fprintf(stderr, "A2_2D=2 entry mismatch idx=%zu: got=%.8g ref=%.8g err=%.6g tol=%.6g cc=%d tf=%d\n",
						i, gv, rv, err, tol, (int)cc, (int)usedTf32);
				REPORT_ERROR("RELION_A2_2D=2 self-check: coarse diff2 value mismatch");
			}
		}
	}
	(void)n_sig_got; (void)n_sig_ref;
	totals().a2_checked++;
}

// Stage B: Multi-Class Batched 2D Coarse GEMM (A2-2D) across B particles x K_active classes.
template <class MlClass>
void stageB_2d(MlClass *accMLO, std::vector<std::unique_ptr<Member2D>> &M, AccPtrFactory &ptrFactory)
{
	MlOptimiser *baseMLO = accMLO->baseMLO;
	const bool cc = (baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc;
	cudaStream_t st = cudaStreamPerThread;

	if (!enabled())
	{
		for (auto &mp : M)
		{
			runFallbackCoarse2D(accMLO, *mp, ptrFactory);
			totals().particles_fb++;
		}
		return;
	}

	// Collect uniform2D members and hash unique Euler buffers
	std::vector<Member2D *> eligible;
	std::vector<const XFLOAT *> eulerPtrs;
	std::vector<size_t> eulerSizes;
	std::vector<int> memberHashSlot;
	for (auto &mp : M)
	{
		if (!mp->uniform2D)
		{
			runFallbackCoarse2D(accMLO, *mp, ptrFactory);
			totals().particles_fb++;
			continue;
		}
		const XFLOAT *ep = mp->sharedEulers;
		size_t slot = 0;
		for (; slot < eulerPtrs.size(); slot++)
			if (eulerPtrs[slot] == ep) break;
		if (slot == eulerPtrs.size())
		{
			eulerPtrs.push_back(ep);
			eulerSizes.push_back((size_t)mp->sharedO * 9u);
		}
		eligible.push_back(mp.get());
		memberHashSlot.push_back((int)slot);
	}
	if (eligible.empty())
		return;

	// Cache Euler hashes per iteration when coarseProjectionPlans are immutable (!generateProjectionPlanOnTheFly)
	std::vector<unsigned long long> h_hashes(eulerPtrs.size(), 0ULL);
	std::vector<size_t> missSlots;
	BundleCache2D *bcache = getBundleCache(accMLO->bundle);
	if (!accMLO->generateProjectionPlanOnTheFly)
	{
		std::lock_guard<std::mutex> lk(bcache->m);
		for (size_t k = 0; k < eulerPtrs.size(); k++)
		{
			bool found = false;
			for (const auto &ch : bcache->eulerHashes)
			{
				if (ch.ptr == eulerPtrs[k] && ch.count == eulerSizes[k])
				{
					h_hashes[k] = ch.hash;
					found = true;
					break;
				}
			}
			if (!found) missSlots.push_back(k);
		}
	}
	else
	{
		for (size_t k = 0; k < eulerPtrs.size(); k++)
			missSlots.push_back(k);
	}
	if (!missSlots.empty())
	{
		AccPtr<unsigned long long> d_hashes = ptrFactory.make<unsigned long long>(missSlots.size());
		d_hashes.deviceAlloc();
		HANDLE_ERROR(cudaMemsetAsync(~d_hashes, 0, missSlots.size() * sizeof(unsigned long long), st));
		for (size_t mi = 0; mi < missSlots.size(); mi++)
		{
			const size_t k = missSlots[mi];
			a2::hash_kernel<<<32, 256, 0, st>>>(eulerPtrs[k], eulerSizes[k], &(~d_hashes)[mi]);
		}
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
		std::vector<unsigned long long> tmp_h(missSlots.size(), 0ULL);
		HANDLE_ERROR(cudaMemcpyAsync(tmp_h.data(), ~d_hashes, missSlots.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost, st));
		HANDLE_ERROR(cudaStreamSynchronize(st));
		for (size_t mi = 0; mi < missSlots.size(); mi++)
			h_hashes[missSlots[mi]] = tmp_h[mi];
		if (!accMLO->generateProjectionPlanOnTheFly)
		{
			std::lock_guard<std::mutex> lk(bcache->m);
			for (size_t mi = 0; mi < missSlots.size(); mi++)
			{
				const size_t k = missSlots[mi];
				bool dup = false;
				for (const auto &ch : bcache->eulerHashes)
					if (ch.ptr == eulerPtrs[k] && ch.count == eulerSizes[k]) { dup = true; break; }
				if (!dup)
					bcache->eulerHashes.push_back(CachedEulerHash2D{eulerPtrs[k], eulerSizes[k], h_hashes[k]});
			}
		}
	}

	a2::ThreadState *ts = a2::threadState(accMLO);
	if (ts->failed)
	{
		for (Member2D *mp : eligible)
		{
			runFallbackCoarse2D(accMLO, *mp, ptrFactory);
			totals().particles_fb++;
		}
		return;
	}

	auto makeKey = [&](Member2D &m, unsigned long long h) -> CacheKey2D {
		CacheKey2D k;
		const int c0 = m.activeClasses[0];
		AccProjectorKernel pk0 = AccProjectorKernel::makeKernel(
			accMLO->bundle->projectors[c0],
			m.op.local_Minvsigma2.xdim, m.op.local_Minvsigma2.ydim, 1,
			m.op.local_Minvsigma2.xdim - 1);
		k.iter = baseMLO->iter;
#ifdef RELION_CUDA_FLOAT2_TEX
		k.layeredGen = accMLO->bundle->layered2DGen;
#else
		k.layeredGen = 0;
#endif
		k.O = (long)m.sharedO;
		k.P = (long)m.image_size;
		k.imgX = pk0.imgX;
		k.imgY = pk0.imgY;
		k.maxR = pk0.maxR;
		k.maxR2_padded = pk0.maxR2_padded;
		std::memcpy(&k.padBits, &pk0.padding_factor, sizeof(k.padBits));
		k.eulerHash = h;
		k.activeClasses = m.activeClasses;
		return k;
	};

	// Group eligible members by matching (CacheKey2D, translation_num)
	std::vector<uint8_t> done(eligible.size(), 0u);
	for (size_t lead_i = 0; lead_i < eligible.size(); lead_i++)
	{
		if (done[lead_i]) continue;
		const CacheKey2D key = makeKey(*eligible[lead_i], h_hashes[memberHashSlot[lead_i]]);
		const unsigned long T_u = eligible[lead_i]->translation_num;

		std::vector<Member2D *> batch;
		for (size_t j = lead_i; j < eligible.size(); j++)
		{
			if (done[j]) continue;
			if (eligible[j]->translation_num == T_u &&
			    makeKey(*eligible[j], h_hashes[memberHashSlot[j]]) == key)
			{
				batch.push_back(eligible[j]);
				done[j] = 1u;
			}
		}

		const int B = (int)batch.size();
		const int K = (int)key.activeClasses.size();
		const int O = (int)key.O;
		const int P = (int)key.P;
		const int T = (int)T_u;
		const size_t N = (size_t)B * (size_t)T;

		CacheEntry2D *bc = ensureCache(accMLO, key, batch[0]->sharedEulers, ptrFactory);
		if (bc == nullptr)
		{
			for (Member2D *mp : batch)
			{
				runFallbackCoarse2D(accMLO, *mp, ptrFactory);
				totals().particles_fb++;
			}
			continue;
		}

		const long Pk = bc->Pk;
		const int K_tile = bc->tiled ? bc->K_tile : K;
		const int M_tile_max = K_tile * O;
		const bool do_rescore = (!cc && rescoreOn() != 0);
		const int cap = rescoreCap();
		const int computeMajor = accMLO->bundle->compute_capability_major;
		const int tfMode = tf32On();
		const bool tfWant = (tfMode == 2) ||
		                    (tfMode == 1 && Pk >= (long)tf32MinPk() && !bc->tf32_disabled.load(std::memory_order_relaxed));
		const int tf = (relion_cuda::allowsTf32(computeMajor) &&
		                (cc ? (ccTf32On() != 0) : (do_rescore && tfWant))) ? 1 : 0;

		if (!a2::geometryOk(M_tile_max, Pk, (long)N))
		{
			for (Member2D *mp : batch)
			{
				runFallbackCoarse2D(accMLO, *mp, ptrFactory);
				totals().particles_fb++;
			}
			continue;
		}

		// Allocate single transient Workspace for RHS, W, img_t, fp, I, X, R, rescore, optional tile Proj/Q
		auto al = [](size_t floats) { return ((floats + 63) / 64) * 64; };
		const size_t f_imgt  = al(2 * (size_t)B * (size_t)P * (size_t)T);
		const size_t f_fp    = al((size_t)B * (size_t)P);
		const size_t f_rhs   = al(2 * (size_t)Pk * N);
		const size_t f_w     = al((size_t)Pk * (size_t)B);
		const size_t f_X     = al(N * (size_t)M_tile_max);
		const size_t f_R     = al((size_t)B * (size_t)M_tile_max);
		const size_t f_I     = al(N * (sizeof(double) / sizeof(XFLOAT)));
		const size_t f_u     = do_rescore ? al((size_t)B) : 0;
		const size_t f_c     = do_rescore ? al((size_t)B) : 0;
		const size_t f_l     = do_rescore ? al((size_t)B * (size_t)cap) : 0;
		const size_t f_tproj = bc->tiled ? al(2 * (size_t)M_tile_max * (size_t)Pk) : 0;
		const size_t f_tq    = bc->tiled ? al((size_t)M_tile_max * (size_t)Pk) : 0;
		const size_t wsBytes = (f_imgt + f_fp + f_rhs + f_w + f_X + f_R + f_I + f_u + f_c + f_l + f_tproj + f_tq) * sizeof(XFLOAT);

		a2::Workspace ws;
		if (!ws.get(accMLO->allocator, wsBytes, (64ULL << 20), st))
		{
			for (Member2D *mp : batch)
			{
				runFallbackCoarse2D(accMLO, *mp, ptrFactory);
				totals().particles_fb++;
			}
			continue;
		}

		XFLOAT *base = ws.ptr<XFLOAT>();
		float2 *d_imgt_all = reinterpret_cast<float2 *>(base);
		XFLOAT *d_fp_all   = base + f_imgt;
		float2 *d_rhs      = reinterpret_cast<float2 *>(d_fp_all + f_fp);
		XFLOAT *d_w        = reinterpret_cast<XFLOAT *>(d_rhs) + f_rhs;
		XFLOAT *d_X        = d_w + f_w;
		XFLOAT *d_R        = d_X + f_X;
		double *d_I        = reinterpret_cast<double *>(d_R + f_R);
		unsigned int *d_u  = do_rescore ? reinterpret_cast<unsigned int *>(d_R + f_R + f_I) : nullptr;
		unsigned int *d_cnt = do_rescore ? (d_u + f_u) : nullptr;
		unsigned int *d_list = do_rescore ? (d_cnt + f_c) : nullptr;
		float2 *d_tproj    = bc->tiled ? reinterpret_cast<float2 *>(d_R + f_R + f_I + f_u + f_c + f_l) : nullptr;
		XFLOAT *d_tq       = bc->tiled ? (d_R + f_R + f_I + f_u + f_c + f_l + f_tproj) : nullptr;

		// Upload per-member output pointers & seeds via thread-local pinned stage (0 cudaHostAlloc)
		std::vector<XFLOAT *> h_out_ptrs((size_t)B);
		std::vector<XFLOAT>   h_seeds((size_t)B);
		for (int b = 0; b < B; b++)
		{
			h_out_ptrs[b] = ~batch[b]->allWeights;
			h_seeds[b]    = batch[b]->seed;
		}
		AccPtr<XFLOAT *> d_out_ptrs = ptrFactory.make<XFLOAT *>((size_t)B);
		AccPtr<XFLOAT>   d_seeds    = ptrFactory.make<XFLOAT>((size_t)B);
		fine2d::uploadViaPinnedStage(d_out_ptrs, h_out_ptrs.data(), (size_t)B, st);
		fine2d::uploadViaPinnedStage(d_seeds, h_seeds.data(), (size_t)B, st);

		// Prepare shifted images, RHS, W, and FP64 image norm I for all B particles
		const unsigned prepGrid = (unsigned)((P + 31) / 32);
		const unsigned rhsGrid  = (unsigned)((Pk + 127) / 128);
		for (int b = 0; b < B; b++)
		{
			Member2D &m = *batch[b];
			float2 *img_t = d_imgt_all + (size_t)b * (size_t)P * (size_t)T;
			XFLOAT *fp    = d_fp_all   + (size_t)b * (size_t)P;
			prep_2d_kernel<<<prepGrid, 128, 0, st>>>(
				&(~m.trans_xyz)[0], &(~m.trans_xyz)[T],
				&(~m.Fimg_)[0], &(~m.Fimg_)[P], ~m.corr_img,
				img_t, fp, T, P, (int)key.imgX, (int)key.imgY, (int)key.maxR);
			a2::build_rhs_kernel<<<rhsGrid, 128, 0, st>>>(img_t, fp, bc->idx, d_rhs, d_w, T, (int)Pk, b);
			if (!cc)
				a2::image_norm_kernel<<<(unsigned)T, 256, 0, st>>>(img_t, d_I, T, P, b);
		}
		LAUNCH_HANDLE_ERROR(cudaGetLastError());

		if (do_rescore)
			HANDLE_ERROR(cudaMemsetAsync(d_u, 0xff, sizeof(unsigned int) * (size_t)B, st));

		bool gemmOk = true;
		float pf = 0.0f;
		std::memcpy(&pf, &key.padBits, sizeof(pf));
		if (bc->tiled) totals().tiled_runs++;

		for (int c0 = 0; c0 < K && gemmOk; c0 += K_tile)
		{
			const int kc = std::min(K_tile, K - c0);
			const int M_tile = kc * O;
			const float2 *projPtr = bc->tiled ? d_tproj : (bc->proj + (size_t)(c0 * O) * (size_t)Pk);
			const XFLOAT *qPtr    = bc->tiled ? d_tq    : (bc->q    + (size_t)(c0 * O) * (size_t)Pk);

			if (bc->tiled)
			{
				const int pBlocks = (int)((Pk + 127) / 128);
#ifdef RELION_CUDA_FLOAT2_TEX
				if (accMLO->bundle->layered2DValid &&
				    key.activeClasses.back() < accMLO->bundle->layered2DLayers)
				{
					AccPtr<int> d_cls = ptrFactory.make<int>((size_t)kc);
					fine2d::uploadViaPinnedStage(d_cls, &key.activeClasses[(size_t)c0], (size_t)kc, st);
					const unsigned nblocks = (unsigned)((size_t)M_tile * (size_t)pBlocks);
					build_proj_2d_layered_kernel<<<nblocks, 128, 0, st>>>(
						accMLO->bundle->layered2DTex, batch[0]->sharedEulers, ~d_cls, bc->idx,
						d_tproj, d_tq, kc, O, (int)Pk, pBlocks,
						(int)key.imgX, (int)key.imgY, accMLO->bundle->layered2DInitY,
						(int)key.maxR, (int)key.maxR2_padded, pf);
				}
				else
#endif
				{
					for (int ci = 0; ci < kc; ci++)
					{
						const int ic = key.activeClasses[(size_t)(c0 + ci)];
						AccProjectorKernel pk = AccProjectorKernel::makeKernel(
							accMLO->bundle->projectors[ic],
							(int)key.imgX, (int)key.imgY, 1, (int)key.imgX - 1);
						dim3 g((unsigned)pBlocks, (unsigned)O);
						build_proj_2d_single_kernel<<<g, 128, 0, st>>>(
							pk, batch[0]->sharedEulers, bc->idx, d_tproj, d_tq, ci * O, O, (int)Pk);
					}
				}
				LAUNCH_HANDLE_ERROR(cudaGetLastError());
			}

			const float one = 1.0f, zero = 0.0f;
			cublasStatus_t s1 = cublasGemmEx(
				ts->h, CUBLAS_OP_T, CUBLAS_OP_N,
				(int)N, M_tile, (int)(2 * Pk),
				&one, d_rhs, CUDA_R_32F, (int)(2 * Pk),
				projPtr, CUDA_R_32F, (int)(2 * Pk),
				&zero, d_X, CUDA_R_32F, (int)N,
				tf ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
				CUBLAS_GEMM_DEFAULT);
			cublasStatus_t s2 = (s1 == CUBLAS_STATUS_SUCCESS)
				? cublasGemmEx(
					ts->h, CUBLAS_OP_T, CUBLAS_OP_N,
					B, M_tile, (int)Pk,
					&one, d_w, CUDA_R_32F, (int)Pk,
					qPtr, CUDA_R_32F, (int)Pk,
					&zero, d_R, CUDA_R_32F, B,
					CUBLAS_COMPUTE_32F,
					CUBLAS_GEMM_DEFAULT)
				: s1;

			if (s1 != CUBLAS_STATUS_SUCCESS || s2 != CUBLAS_STATUS_SUCCESS)
			{
				gemmOk = false;
				break;
			}

			const size_t MT = (size_t)M_tile * (size_t)T;
			const dim3 combGrid((unsigned)((MT + 255u) / 256u), (unsigned)B);
			if (cc)
			{
				combine_cc_2d_batched_kernel<<<combGrid, 256, 0, st>>>(
					d_X, d_R, ~d_out_ptrs, c0 * O, M_tile, T, B);
			}
			else
			{
				combine_2d_batched_kernel<<<combGrid, 256, 0, st>>>(
					d_X, d_R, d_I, ~d_out_ptrs, ~d_seeds, c0 * O, M_tile, T, B, (int)Pk, d_u, tf);
				if (do_rescore)
				{
					HANDLE_ERROR(cudaMemsetAsync(d_cnt, 0, sizeof(unsigned int) * (size_t)B, st));
					rescore_select_2d_batched_kernel<<<combGrid, 256, 0, st>>>(
						d_R, d_I, ~d_out_ptrs, ~d_seeds, c0 * O, M_tile, T, B, (int)Pk,
						tf ? window() : 0.0f, d_u, d_cnt, d_list, cap, tf);
					dim3 rGrid(64u, (unsigned)B);
					rescore_2d_batched_kernel<<<rGrid, 256, 0, st>>>(
						projPtr, bc->kmap, (int)Pk, d_imgt_all, d_fp_all,
						~d_out_ptrs, ~d_seeds, c0 * O, M_tile, T, P, d_cnt, d_list, cap);
					// One-shot adaptive TF32 overflow probe per iteration: if flat early/high-res
					// posteriors trigger heavy rescore (>cap or >15% of M*T), switch iteration to FP32.
					if (tf != 0 && tfMode == 1 && c0 == 0 && !bc->tf32_probed.exchange(true, std::memory_order_relaxed))
					{
						std::vector<unsigned int> h_cnt((size_t)B, 0u);
						HANDLE_ERROR(cudaMemcpyAsync(h_cnt.data(), d_cnt, sizeof(unsigned int) * (size_t)B, cudaMemcpyDeviceToHost, st));
						HANDLE_ERROR(cudaStreamSynchronize(st));
						unsigned int mx = 0u;
						for (unsigned int cv : h_cnt) if (cv > mx) mx = cv;
						if (mx > (unsigned int)cap || (size_t)mx * 7u > MT)
							bc->tf32_disabled.store(true, std::memory_order_relaxed);
					}
				}
			}
			LAUNCH_HANDLE_ERROR(cudaGetLastError());
		}

		if (gemmOk)
		{
			for (Member2D *mp : batch)
			{
				mp->scored = true;
				totals().particles_gemm++;
			}
			if (checking())
				verifyCoarse2D(accMLO, *batch[0], cc, (tf != 0), ptrFactory);
		}
		else
		{
			for (Member2D *mp : batch)
			{
				runFallbackCoarse2D(accMLO, *mp, ptrFactory);
				totals().particles_fb++;
			}
		}
	}
}

// Single-particle Stage C completion (for CC, adaptive_oversampling==0, RELION_E1_2D=0, or fallback member).
template <class MlClass>
void stageCSingle2D(MlClass *accMLO, Member2D &m, int thread_id, AccPtrFactory &ptrFactory)
{
	MlOptimiser *baseMLO = accMLO->baseMLO;
	SamplingParameters &sp = m.sp;
	OptimisationParamters &op = m.op;
	const int ibody = 0;
	const bool cc = (baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc;
	cudaStream_t st = cudaStreamPerThread;

	d10cand::SparseCoarseResult d10_res;
	bool d10_used = false;
	const bool try_d10 = d10Eligible(baseMLO, accMLO, op, sp, ibody);

	if (try_d10)
	{
		std::vector<d10cand::ClassSlice> slices;
		for (int ic : m.activeClasses)
		{
			slices.push_back({
				~m.projectorPlans[ic].iorientclasses,
				&(~m.allWeights)[m.classPos[ic]],
				(size_t)m.projectorPlans[ic].orientation_num,
				(uint32_t)ic
			});
		}
		AccPtr<XFLOAT> pdf_ori, pdf_off;
		AccPtr<bool>   pdf_ori_z, pdf_off_z;
		d10BuildCoarsePriors(op, sp, baseMLO, accMLO, ptrFactory, pdf_ori, pdf_ori_z, pdf_off, pdf_off_z);
		d10_res = d10cand::runCoarseSparse(
			slices, (size_t)sp.nr_dir, (size_t)sp.nr_psi, (size_t)sp.nr_trans,
			(uint32_t)sp.iclass_min, pdf_ori, pdf_ori_z, pdf_off, pdf_off_z,
			(double)baseMLO->adaptive_fraction, baseMLO->maximum_significants, ptrFactory);
		if (d10_res.ok && !d10_2d::checking() && d10cand::mode() == 1)
		{
			op.min_diff2 = (RFLOAT)d10_res.min_diff2;
			op.sum_weight = (RFLOAT)d10_res.sum_weight;
			op.significant_weight = (RFLOAT)d10_res.significant_weight;
			op.max_weight = (XFLOAT)d10_res.max_weight;
			op.max_index.coarseIdx = d10_res.max_coarse_idx;
			DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_NR_SIGN) = (RFLOAT)d10_res.nr_significant;
			d10_used = true;
		}
	}

	if (!d10_used)
	{
		m.Mweight.setSize(m.weightsPerPart);
		if (cc) m.Mweight.setHostPtr(op.Mweight.data);
		m.Mweight.deviceAlloc();
		deviceInitValue<XFLOAT>(m.Mweight, std::numeric_limits<XFLOAT>::lowest());
		for (int ic : m.activeClasses)
		{
			mapAllWeightsToMweights(
				~m.projectorPlans[ic].iorientclasses,
				&(~m.allWeights)[m.classPos[ic]],
				&(~m.Mweight)[0],
				m.projectorPlans[ic].orientation_num,
				m.translation_num,
				st);
		}
		op.min_diff2 = AccUtilities::getMinOnDevice<XFLOAT>(m.allWeights);
		convertAllSquaredDifferencesToWeights<MlClass>(0, op, sp, baseMLO, accMLO, m.CoarsePassWeights, m.FinePassClassMasks, m.Mweight, ptrFactory, ibody);
		if (try_d10 && d10_res.ok && (d10_2d::checking() || d10cand::mode() == 2))
		{
			// Verify D10-2D sparse result against exact FP64 Stock RELION Bayesian coarse reference
			const double sw_rel = std::fabs((double)op.sum_weight - d10_res.sum_weight) / std::max(1.0, (double)op.sum_weight);
			const double mw_rel = std::fabs((double)op.max_weight - (double)d10_res.max_weight) / std::max(1.0, (double)op.max_weight);
			if (sw_rel > 5e-3 || mw_rel > 1e-4 || d10_res.sig_pairs.empty())
			{
				d10_2d::totals().mismatches++;
				std::fprintf(stderr, "D10_2D_SINGLE=2 mismatch: sparse_n=%zu sw_rel=%.6g mw_rel=%.6g\n",
						d10_res.sig_pairs.size(), sw_rel, mw_rel);
				REPORT_ERROR("RELION_D10_2D=2 self-check mismatch in stageCSingle2D");
			}
			d10_2d::totals().checked++;
		}
	}
	m.allWeights.freeIfSet();

	const int nr_passes = (baseMLO->adaptive_oversampling > 0) ? 2 : 1;
	AccPtrBundle savedFineEulers = ptrFactory.makeBundle();
	std::vector<size_t> savedFineEulerOffsets((size_t)baseMLO->mymodel.nr_classes, 0);
	bool haveSavedFineEulers = false;

	if (nr_passes == 2)
	{
		sp.current_oversampling = baseMLO->adaptive_oversampling;
		sp.nr_dir = baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior);
		sp.nr_psi = baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior);
		sp.nr_trans = baseMLO->sampling.NrTranslationalSamplings();
		sp.nr_oversampled_rot = baseMLO->sampling.oversamplingFactorOrientations(sp.current_oversampling);
		sp.nr_oversampled_trans = baseMLO->sampling.oversamplingFactorTranslations(sp.current_oversampling);
		op.min_diff2 = 0.;

		m.FineProjectionData.orientationNumAllClasses = 0;
		size_t dataSize = 0;
		if (d10_used)
		{
			d10GenerateProjectionSetupFineSparse(d10_res.sig_pairs, op, sp, baseMLO, m.FineProjectionData);
			dataSize = d10_res.sig_pairs.size() * (size_t)sp.nr_oversampled_rot * (size_t)sp.nr_oversampled_trans;
		}
		else
		{
			for (int ic = (int)sp.iclass_min; ic <= (int)sp.iclass_max; ic++)
			{
				if (ic > 0)
					m.FineProjectionData.class_idx[ic] = m.FineProjectionData.rots.size();
				m.FineProjectionData.class_entries[ic] = 0;
				m.FineProjectionData.orientationNumAllClasses += generateProjectionSetupFine(op, sp, baseMLO, ic, m.FineProjectionData);
			}
			dataSize = m.FineProjectionData.orientationNumAllClasses * sp.nr_trans * sp.nr_oversampled_trans;
		}
		m.FinePassWeights.setDataSize(dataSize);
		m.FinePassWeights.dual_alloc_all();

		getAllSquaredDifferencesFine<MlClass>(1, op, sp, baseMLO, accMLO,
			m.FinePassWeights, m.FinePassClassMasks, m.FineProjectionData, ptrFactory, ibody,
			&savedFineEulers, &savedFineEulerOffsets, &haveSavedFineEulers
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
			, NULL
#endif
			, d10_used ? &d10_res.sig_pairs : nullptr, false);

		AccPtr<XFLOAT> dummyMw = ptrFactory.make<XFLOAT>();
		convertAllSquaredDifferencesToWeights<MlClass>(1, op, sp, baseMLO, accMLO,
			m.FinePassWeights, m.FinePassClassMasks, dummyMw, ptrFactory, ibody);
	}
	else
	{
		// adaptive_oversampling == 0: promote coarse to fine
		m.FineProjectionData.orientationNumAllClasses = 0;
		for (int ic = (int)sp.iclass_min; ic <= (int)sp.iclass_max; ic++)
		{
			if (ic > 0) m.FineProjectionData.class_idx[ic] = m.FineProjectionData.rots.size();
			m.FineProjectionData.class_entries[ic] = 0;
			m.FineProjectionData.orientationNumAllClasses += generateProjectionSetupFine(op, sp, baseMLO, ic, m.FineProjectionData);
		}
		m.FinePassWeights = m.CoarsePassWeights;
	}

	sp.current_image_size = baseMLO->mymodel.current_size;
	AccPtrBundle bundleSWS(ptrFactory.makeBundle());
	bundleSWS.setSize(2 * (m.FineProjectionData.orientationNumAllClasses) * sizeof(unsigned long));
	bundleSWS.allAlloc();
	storeWeightedSums<MlClass>(op, sp, baseMLO, accMLO,
		m.FinePassWeights, m.FineProjectionData, m.FinePassClassMasks,
		ptrFactory, ibody, bundleSWS,
		haveSavedFineEulers ? &savedFineEulers : NULL,
		haveSavedFineEulers ? &savedFineEulerOffsets : NULL,
		haveSavedFineEulers);
	m.FinePassWeights.dual_free_all();
}

// 2D-aware Batched Coarse D10+D8 driver: reuses e1:: kernels with dynamic full-cap sizing
// so flat early Class2D iterations (e.g. K=100, O=60, T=81 -> 486k entries) NEVER overflow
// the 65536 cap and NEVER fall back to dense Mweight / allweights_to_mweights!
inline void runBatchedCoarseD10D8_2D(
	const std::vector<e1::BatchedCoarseInput> &inputs,
	std::vector<d10cand::SparseCoarseResult> &outputs,
	double adaptive_fraction,
	long int maximum_significants,
	AccPtrFactory &ptrFactory)
{
	const int B = (int)inputs.size();
	outputs.assign((size_t)B, d10cand::SparseCoarseResult());
	if (B <= 0 || adaptive_fraction >= 1.0)
		return;

	AccPtr<char> probe = ptrFactory.make<char>();
	cudaStream_t stream = probe.getStream();
	CudaCustomAllocator *alloc = probe.getAllocator();
	if (!alloc)
		return;

	int cur_dev = 0;
	cudaGetDevice(&cur_dev);
	e1::E1HostScratch &sc = e1::tlsScratch();
	if (!sc.ensureBatch(cur_dev, (size_t)B))
		return;

	size_t total_slices = 0;
	for (int b = 0; b < B; b++)
		total_slices += inputs[(size_t)b].slices.size();
	if (total_slices == 0)
		return;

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

	// Dynamic candidate buffer budget against actual free VRAM
	size_t freeB = 0, totalB = 0;
	if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess)
	{
		cudaGetLastError();
		freeB = alloc->getInitFreeBytes();
	}
	const size_t candBudget = std::max<size_t>((64ULL << 20), std::min<size_t>(freeB / 6, (512ULL << 20)));
	const size_t per_member_max_cap = candBudget / ((size_t)B * (sizeof(d10cand::CandPair) + sizeof(float)));

	std::vector<uint8_t> eligible((size_t)B, 0u);
	size_t slice_cursor = 0;
	size_t total_cand_cap = 0;
	size_t max_total_n = 0;
	size_t max_cand_cap = 0;

	for (int b = 0; b < B; b++)
	{
		const e1::BatchedCoarseInput &in = inputs[(size_t)b];
		e1::BatchedD10Desc &desc = sc.h_d10_descs[b];
		desc = e1::BatchedD10Desc();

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
				std::min<size_t>(total_n, std::max<size_t>(65536ul, per_member_max_cap)));
			const uint32_t cap = (uint32_t)cap_sz;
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
		return;

	size_t off_slices       = 0;
	size_t off_slice_offs   = off_slices       + e1::align16(sizeof(d10cand::ClassSlice) * total_slices);
	size_t off_descs        = off_slice_offs   + e1::align16(sizeof(size_t) * total_slices);
	size_t off_cand_offs    = off_descs        + e1::align16(sizeof(e1::BatchedD10Desc) * (size_t)B);
	size_t off_cand_caps    = off_cand_offs    + e1::align16(sizeof(size_t) * (size_t)B);
	size_t off_min          = off_cand_caps    + e1::align16(sizeof(uint32_t) * (size_t)B);
	size_t off_cand_cnt     = off_min          + e1::align16(sizeof(d10cand::D10MinState) * (size_t)B);
	size_t off_p1           = off_cand_cnt     + e1::align16(sizeof(uint32_t) * (size_t)B);
	size_t off_sub_tasks    = off_p1           + e1::align16(sizeof(d8hist::D8Pass1Global) * (size_t)B);
	size_t off_sub          = off_sub_tasks    + e1::align16(sizeof(e1::D8SubTask) * (size_t)B);
	size_t off_compact_desc = off_sub          + e1::align16(sizeof(d8hist::D8SubGlobal) * (size_t)B);
	size_t off_sig_cnt      = off_compact_desc + e1::align16(sizeof(e1::BatchedCompactDesc) * (size_t)B);
	size_t off_best_pair    = off_sig_cnt      + e1::align16(sizeof(uint32_t) * (size_t)B);
	size_t meta_bytes       = off_best_pair    + e1::align16(sizeof(d10cand::CandPair) * (size_t)B);

	e1::ScopedAlloc meta_a(alloc, meta_bytes, stream);
	if (!meta_a.valid()) return;
	unsigned char *mb = meta_a.ptr();
	d10cand::ClassSlice   *d_slices        = reinterpret_cast<d10cand::ClassSlice *>(mb + off_slices);
	size_t                *d_slice_offs    = reinterpret_cast<size_t *>(mb + off_slice_offs);
	e1::BatchedD10Desc    *d_descs         = reinterpret_cast<e1::BatchedD10Desc *>(mb + off_descs);
	size_t                *d_cand_offs     = reinterpret_cast<size_t *>(mb + off_cand_offs);
	uint32_t              *d_cand_caps     = reinterpret_cast<uint32_t *>(mb + off_cand_caps);
	d10cand::D10MinState  *d_min           = reinterpret_cast<d10cand::D10MinState *>(mb + off_min);
	uint32_t              *d_cand_cnt      = reinterpret_cast<uint32_t *>(mb + off_cand_cnt);
	d8hist::D8Pass1Global *d_p1            = reinterpret_cast<d8hist::D8Pass1Global *>(mb + off_p1);
	e1::D8SubTask         *d_sub_tasks     = reinterpret_cast<e1::D8SubTask *>(mb + off_sub_tasks);
	d8hist::D8SubGlobal   *d_sub           = reinterpret_cast<d8hist::D8SubGlobal *>(mb + off_sub);
	e1::BatchedCompactDesc *d_compact_descs = reinterpret_cast<e1::BatchedCompactDesc *>(mb + off_compact_desc);
	uint32_t              *d_sig_cnt       = reinterpret_cast<uint32_t *>(mb + off_sig_cnt);
	d10cand::CandPair     *d_best_pair     = reinterpret_cast<d10cand::CandPair *>(mb + off_best_pair);

	const size_t off_cand_w = e1::align16(sizeof(d10cand::CandPair) * total_cand_cap);
	const size_t cand_bytes = off_cand_w + e1::align16(sizeof(float) * total_cand_cap);
	e1::ScopedAlloc cand_a(alloc, cand_bytes, stream);
	if (!cand_a.valid()) return;
	d10cand::CandPair *d_cands  = reinterpret_cast<d10cand::CandPair *>(cand_a.ptr());
	float             *d_cand_w = reinterpret_cast<float *>(cand_a.ptr() + off_cand_w);

	cudaError_t ce = cudaSuccess;
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_slices,     h_slices_ptr,     sizeof(d10cand::ClassSlice) * total_slices, cudaMemcpyHostToDevice, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_slice_offs, h_slice_offs_ptr, sizeof(size_t) * total_slices,              cudaMemcpyHostToDevice, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_descs,      sc.h_d10_descs,   sizeof(e1::BatchedD10Desc) * (size_t)B,     cudaMemcpyHostToDevice, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_cand_offs,  sc.h_cand_offs,   sizeof(size_t) * (size_t)B,                 cudaMemcpyHostToDevice, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_cand_caps,  sc.h_cand_caps,   sizeof(uint32_t) * (size_t)B,               cudaMemcpyHostToDevice, stream);
	if (ce != cudaSuccess) { cudaStreamSynchronize(stream); cudaGetLastError(); return; }

	const float win_W = d10cand::window();
	const int d10_bpp = e1::chooseBlocksPerPart(max_total_n, B, false);
	const int p1_bpp  = e1::chooseBlocksPerPart(max_cand_cap, B, true);

	e1::e1_init_coarse_batched_kernel<<<B, e1::kE1Threads, 0, stream>>>(d_min, d_cand_cnt, d_p1, (uint32_t)p1_bpp);
	e1::d10_find_min_e_batched_kernel<<<dim3(d10_bpp, B), e1::kE1Threads, 0, stream>>>(
		d_slices, d_slice_offs, d_descs, d_min);
	e1::d10_extract_cands_batched_kernel<<<dim3(d10_bpp, B), e1::kE1Threads, 0, stream>>>(
		d_slices, d_slice_offs, d_descs, d_min, win_W, d_cand_cnt, d_cands, d_cand_w);
	e1::d8_pass1_batched_kernel<<<dim3(p1_bpp, B), e1::kE1Threads, 0, stream>>>(
		nullptr, d_cand_w, d_cand_offs, d_cand_cnt, d_cand_caps, nullptr, d_p1);

	ce = cudaGetLastError();
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(sc.h_min,      d_min,      sizeof(d10cand::D10MinState) * (size_t)B,  cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(sc.h_cand_cnt, d_cand_cnt, sizeof(uint32_t) * (size_t)B,              cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(sc.h_p1,       d_p1,       sizeof(d8hist::D8Pass1Global) * (size_t)B, cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
	if (ce != cudaSuccess) { cudaStreamSynchronize(stream); cudaGetLastError(); return; }

	std::vector<d8hist::D8Result> d8_res((size_t)B);
	std::vector<e1::detail::D8MemberState> d8_st((size_t)B);

	for (int b = 0; b < B; b++)
	{
		if (!eligible[(size_t)b]) continue;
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
		e1::detail::evalPass1Member(
			sc.h_p1[b], (size_t)cnt, d_cand_w + sc.h_d10_descs[b].cand_off,
			true, adaptive_fraction, maximum_significants,
			d8_res[(size_t)b], d8_st[(size_t)b]);
	}

	e1::detail::runBatchedD8Refinement(B, d8_st, d8_res, sc, d_sub_tasks, d_sub, stream, nullptr);

	size_t total_sig_cap = 0;
	size_t max_compact_n = 0;
	bool any_compact = false;
	const double tail_weight_bound = std::exp(50.0 - (double)win_W);

	for (int b = 0; b < B; b++)
	{
		e1::BatchedCompactDesc &cd = sc.h_compact_descs[b];
		cd = e1::BatchedCompactDesc();
		if (!eligible[(size_t)b]) continue;
		const d8hist::D8Result &d8 = d8_res[(size_t)b];
		if (!d8.ok || d8.filtered_size == 0 || d8.nr_significant == 0)
		{
			eligible[(size_t)b] = 0u;
			continue;
		}
		const uint32_t cnt = sc.h_cand_cnt[b];
		const size_t total_n = sc.h_d10_descs[b].total_n;
		const double omitted_max_mass = (double)(total_n - (size_t)cnt) * tail_weight_bound;
		if (omitted_max_mass >= 0.01 * (1.0 - adaptive_fraction) * d8.sum_weight)
		{
			eligible[(size_t)b] = 0u;
			continue;
		}
		size_t ge_cap = d8_st[(size_t)b].exact_ge_count;
		if (ge_cap == 0 || ge_cap > (size_t)cnt) ge_cap = (size_t)cnt;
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
		return;

	e1::ScopedAlloc sig_a(alloc, sizeof(d10cand::CandPair) * total_sig_cap, stream);
	if (!sig_a.valid()) return;
	d10cand::CandPair *d_sig_out = reinterpret_cast<d10cand::CandPair *>(sig_a.ptr());

	std::vector<d10cand::CandPair> fallback_sig_host;
	d10cand::CandPair *h_sig_dst = nullptr;
	if (sc.ensureSig(cur_dev, total_sig_cap))
		h_sig_dst = sc.h_sig_out;
	else
	{
		fallback_sig_host.resize(total_sig_cap);
		h_sig_dst = fallback_sig_host.data();
	}

	ce = cudaMemcpyAsync(d_compact_descs, sc.h_compact_descs, sizeof(e1::BatchedCompactDesc) * (size_t)B, cudaMemcpyHostToDevice, stream);
	if (ce == cudaSuccess) ce = cudaMemsetAsync(d_sig_cnt, 0, sizeof(uint32_t) * (size_t)B, stream);
	if (ce != cudaSuccess) { cudaStreamSynchronize(stream); cudaGetLastError(); return; }

	const int compact_bpp = e1::chooseBlocksPerPart(max_compact_n, B, false);
	e1::d10_compact_sig_batched_kernel<<<dim3(compact_bpp, B), e1::kE1Threads, 0, stream>>>(
		d_cands, d_cand_w, d_compact_descs, d_sig_cnt, d_sig_out, d_best_pair);

	ce = cudaGetLastError();
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(sc.h_sig_cnt,   d_sig_cnt,   sizeof(uint32_t) * (size_t)B,              cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(sc.h_best_pair, d_best_pair, sizeof(d10cand::CandPair) * (size_t)B,     cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_sig_dst,      d_sig_out,   sizeof(d10cand::CandPair) * total_sig_cap, cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
	if (ce != cudaSuccess) { cudaStreamSynchronize(stream); cudaGetLastError(); return; }

	for (int b = 0; b < B; b++)
	{
		const e1::BatchedCompactDesc &cd = sc.h_compact_descs[b];
		if (!eligible[(size_t)b] || cd.cand_cnt == 0u) continue;
		const uint32_t sig_cnt = sc.h_sig_cnt[b];
		if (sig_cnt == 0u || sig_cnt > cd.sig_cap) continue;

		const e1::BatchedD10Desc &desc = sc.h_d10_descs[b];
		const d8hist::D8Result &d8 = d8_res[(size_t)b];
		const d10cand::CandPair bp = sc.h_best_pair[b];
		d10cand::SparseCoarseResult &res = outputs[(size_t)b];

		res.sig_pairs.assign(h_sig_dst + cd.sig_off, h_sig_dst + cd.sig_off + sig_cnt);
		std::sort(res.sig_pairs.begin(), res.sig_pairs.end());

		res.min_diff2          = sc.h_min[b].min_diff2;
		res.sum_weight         = d8.sum_weight;
		res.significant_weight = d8.significant_weight;
		res.max_weight         = d8.max_val;
		res.max_coarse_idx     = ((size_t)bp.iorientclass - desc.ori_base) * desc.nr_trans + (size_t)bp.itrans;
		res.nr_significant     = (long int)d8.nr_significant;
		res.ok                 = true;
	}
}

// Stage C: Batched 2D Fine Pipeline (D10-2D + E1-2D) across B particles.
template <class MlClass>
void stageCBatchedE1_2D(MlClass *accMLO, std::vector<std::unique_ptr<Member2D>> &M, int thread_id, AccPtrFactory &ptrFactory)
{
	MlOptimiser *baseMLO = accMLO->baseMLO;
	const int ibody = 0;
	const int B = (int)M.size();
	if (B == 0) return;

	// ---- Phase A: Single Batched Coarse D10 + D8 across all B particles ----
	struct CoarsePriorHold
	{
		AccPtr<XFLOAT> pdf_ori, pdf_off;
		AccPtr<bool>   pdf_ori_z, pdf_off_z;
		explicit CoarsePriorHold(AccPtrFactory &pf)
			: pdf_ori(pf.make<XFLOAT>()), pdf_off(pf.make<XFLOAT>()),
			  pdf_ori_z(pf.make<bool>()), pdf_off_z(pf.make<bool>()) {}
		CoarsePriorHold(const CoarsePriorHold &) = delete;
		CoarsePriorHold &operator=(const CoarsePriorHold &) = delete;
	};

	std::vector<std::unique_ptr<CoarsePriorHold>> prior_holds;
	prior_holds.reserve((size_t)B);
	std::vector<e1::BatchedCoarseInput> c_in((size_t)B);

	for (int b = 0; b < B; b++)
	{
		Member2D &m = *M[(size_t)b];
		prior_holds.emplace_back(new CoarsePriorHold(ptrFactory));
		if (!d10Eligible(baseMLO, accMLO, m.op, m.sp, ibody))
			continue;
		e1::BatchedCoarseInput &in = c_in[(size_t)b];
		for (int ic : m.activeClasses)
		{
			in.slices.push_back({
				~m.projectorPlans[ic].iorientclasses,
				&(~m.allWeights)[m.classPos[ic]],
				(size_t)m.projectorPlans[ic].orientation_num,
				(uint32_t)ic
			});
		}
		if (in.slices.empty()) continue;
		CoarsePriorHold &ph = *prior_holds[(size_t)b];
		d10BuildCoarsePriors(m.op, m.sp, baseMLO, accMLO, ptrFactory, ph.pdf_ori, ph.pdf_ori_z, ph.pdf_off, ph.pdf_off_z);
		in.nr_dir         = (size_t)m.sp.nr_dir;
		in.nr_psi         = (size_t)m.sp.nr_psi;
		in.nr_trans       = (size_t)m.sp.nr_trans;
		in.iclass_min     = (uint32_t)m.sp.iclass_min;
		in.d_pdf_ori      = ~ph.pdf_ori;
		in.d_pdf_ori_zero = ~ph.pdf_ori_z;
		in.d_pdf_off      = ~ph.pdf_off;
		in.d_pdf_off_zero = ~ph.pdf_off_z;
	}

	std::vector<d10cand::SparseCoarseResult> d10_results;
	runBatchedCoarseD10D8_2D(c_in, d10_results, (double)baseMLO->adaptive_fraction, baseMLO->maximum_significants, ptrFactory);

	// Optional E1_2D=2 self-check vs single-particle d10cand::runCoarseSparse (when single-particle cap suffices)
	if (e1Checking())
	{
		static std::atomic<int> e1_chk_cnt{0};
		for (int b = 0; b < B; b++)
		{
			if (!d10_results[(size_t)b].ok) continue;
			if (e1_chk_cnt.fetch_add(1) >= 64) break;
			CoarsePriorHold &ph = *prior_holds[(size_t)b];
			d10cand::SparseCoarseResult ref = d10cand::runCoarseSparse(
				c_in[(size_t)b].slices, c_in[(size_t)b].nr_dir, c_in[(size_t)b].nr_psi, c_in[(size_t)b].nr_trans,
				c_in[(size_t)b].iclass_min, ph.pdf_ori, ph.pdf_ori_z, ph.pdf_off, ph.pdf_off_z,
				(double)baseMLO->adaptive_fraction, baseMLO->maximum_significants, ptrFactory);
			if (!ref.ok) continue; // single-particle d10cand has fixed 65536 cap; D10_2D=2 FP64 check covers high-cap cases
			const bool max_idx_mis = (ref.max_coarse_idx != d10_results[(size_t)b].max_coarse_idx) &&
				(std::fabs((double)ref.max_weight - (double)d10_results[(size_t)b].max_weight) >
				 1e-6 * std::max(1.0, (double)ref.max_weight));
			if (ref.sig_pairs != d10_results[(size_t)b].sig_pairs || max_idx_mis ||
			    std::fabs(ref.sum_weight - d10_results[(size_t)b].sum_weight) > 1e-6 * std::max(1.0, ref.sum_weight))
			{
				totals().e1_mismatches++;
				REPORT_ERROR("RELION_E1_2D=2 self-check mismatch in batched coarse D10+D8");
			}
			totals().e1_checked++;
		}
	}

	// Optional D10_2D=2 self-check: verify sparse candidates, sum_weight, max_weight vs exact host FP64 reference
	if (d10_2d::checking())
	{
		static std::atomic<int> d10_chk_cnt{0};
		for (int b = 0; b < B; b++)
		{
			if (!d10_results[(size_t)b].ok) continue;
			if (d10_chk_cnt.fetch_add(1) >= 32) break;
			Member2D &m = *M[(size_t)b];
			CoarsePriorHold &ph = *prior_holds[(size_t)b];
			const size_t n_aw = m.allWeights_size;
			const size_t n_ori_tot = ph.pdf_ori.getSize();
			const size_t n_off_tot = ph.pdf_off.getSize();
			std::vector<XFLOAT> h_aw(n_aw), h_po(n_ori_tot), h_pf(n_off_tot);
			std::vector<uint8_t> h_poz(n_ori_tot), h_pfz(n_off_tot);
			cudaStream_t st = cudaStreamPerThread;
			HANDLE_ERROR(cudaMemcpyAsync(h_aw.data(), ~m.allWeights, n_aw * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
			HANDLE_ERROR(cudaMemcpyAsync(h_po.data(), ~ph.pdf_ori, n_ori_tot * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
			HANDLE_ERROR(cudaMemcpyAsync(h_pf.data(), ~ph.pdf_off, n_off_tot * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
			HANDLE_ERROR(cudaMemcpyAsync(h_poz.data(), ~ph.pdf_ori_z, n_ori_tot * sizeof(bool), cudaMemcpyDeviceToHost, st));
			HANDLE_ERROR(cudaMemcpyAsync(h_pfz.data(), ~ph.pdf_off_z, n_off_tot * sizeof(bool), cudaMemcpyDeviceToHost, st));
			HANDLE_ERROR(cudaStreamSynchronize(st));

			const size_t ori_base = (size_t)m.sp.iclass_min * (size_t)m.sp.nr_dir * (size_t)m.sp.nr_psi;
			const size_t nr_tr = (size_t)m.sp.nr_trans;
			std::vector<std::vector<unsigned long>> h_iocs(m.activeClasses.size());
			for (size_t ci = 0; ci < m.activeClasses.size(); ci++)
			{
				const int ic = m.activeClasses[ci];
				const size_t onum = (size_t)m.projectorPlans[ic].orientation_num;
				h_iocs[ci].resize(onum);
				HANDLE_ERROR(cudaMemcpyAsync(h_iocs[ci].data(), ~m.projectorPlans[ic].iorientclasses,
					onum * sizeof(unsigned long), cudaMemcpyDeviceToHost, st));
			}
			HANDLE_ERROR(cudaStreamSynchronize(st));

			double min_d2 = std::numeric_limits<double>::infinity();
			double best_e = std::numeric_limits<double>::infinity();
			for (size_t ci = 0; ci < m.activeClasses.size(); ci++)
			{
				const int ic = m.activeClasses[ci];
				const size_t onum = h_iocs[ci].size();
				const unsigned long *h_ioc = h_iocs[ci].data();
				const XFLOAT *aw_c = h_aw.data() + m.classPos[ic];
				for (size_t o = 0; o < onum; o++)
				{
					const size_t ioc = (size_t)h_ioc[o];
					const size_t oi = ioc - ori_base;
					for (size_t t = 0; t < nr_tr; t++)
					{
						const double d2 = (double)aw_c[o * nr_tr + t];
						if (d2 < min_d2) min_d2 = d2;
						const size_t fi = (size_t)(ic - (int)m.sp.iclass_min) * nr_tr + t;
						if (!h_poz[oi] && !h_pfz[fi])
						{
							const double e = d2 - (double)h_po[oi] - (double)h_pf[fi];
							if (e < best_e) best_e = e;
						}
					}
				}
			}
			std::vector<std::pair<double, d10cand::CandPair>> ref_w;
			ref_w.reserve(4096);
			double ref_sw = 0.0, ref_mw = 0.0;
			for (size_t ci = 0; ci < m.activeClasses.size(); ci++)
			{
				const int ic = m.activeClasses[ci];
				const size_t onum = h_iocs[ci].size();
				const unsigned long *h_ioc = h_iocs[ci].data();
				const XFLOAT *aw_c = h_aw.data() + m.classPos[ic];
				for (size_t o = 0; o < onum; o++)
				{
					const size_t ioc = (size_t)h_ioc[o];
					const size_t oi = ioc - ori_base;
					for (size_t t = 0; t < nr_tr; t++)
					{
						const size_t fi = (size_t)(ic - (int)m.sp.iclass_min) * nr_tr + t;
						if (!h_poz[oi] && !h_pfz[fi])
						{
							const double de = ((double)aw_c[o * nr_tr + t] - (double)h_po[oi] - (double)h_pf[fi]) - best_e;
							const double a = 50.0 - de;
							const double w = (a < -88.0) ? 0.0 : std::exp(a);
							if (w > 0.0)
							{
								ref_sw += w;
								if (w > ref_mw) ref_mw = w;
								if (de <= (double)d10cand::window())
									ref_w.push_back({w, {(uint32_t)ioc, (uint32_t)t}});
							}
						}
					}
				}
			}
			std::sort(ref_w.begin(), ref_w.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
			const double target_mass = (double)baseMLO->adaptive_fraction * ref_sw;
			double acc_m = 0.0;
			double ref_sig_w = 0.0;
			size_t ref_nsig = 0;
			for (size_t i = 0; i < ref_w.size(); i++)
			{
				acc_m += ref_w[i].first;
				ref_sig_w = ref_w[i].first;
				ref_nsig = i + 1;
				if (acc_m >= target_mass || (baseMLO->maximum_significants > 0 && (long)ref_nsig >= baseMLO->maximum_significants))
					break;
			}
			const auto &got = d10_results[(size_t)b];
			const double sw_rel = std::fabs(ref_sw - got.sum_weight) / std::max(1.0, ref_sw);
			const double mw_rel = std::fabs(ref_mw - (double)got.max_weight) / std::max(1.0, ref_mw);
			const double d2_rel = std::fabs(min_d2 - (double)got.min_diff2) / std::max(1.0, std::fabs(min_d2));
			// Allow tiny FP32 ULP boundary jitter on flat posteriors (<= max(2, 1% of nsig))
			const size_t n_diff = (ref_nsig > got.sig_pairs.size()) ? (ref_nsig - got.sig_pairs.size()) : (got.sig_pairs.size() - ref_nsig);
			const size_t n_tol = std::max<size_t>(2u, ref_nsig / 50u);
			if (d2_rel > 1e-6 || sw_rel > 5e-3 || mw_rel > 1e-4 || n_diff > n_tol)
			{
				d10_2d::totals().mismatches++;
				std::fprintf(stderr, "D10_2D=2 mismatch: ref_n=%zu got_n=%zu d2_rel=%.3e sw_rel=%.3e mw_rel=%.3e ref_sig=%.3e got_sig=%.3e\n",
						ref_nsig, got.sig_pairs.size(), d2_rel, sw_rel, mw_rel, ref_sig_w, (double)got.significant_weight);
				REPORT_ERROR("RELION_D10_2D=2 self-check mismatch vs FP64 reference");
			}
			d10_2d::totals().checked++;
		}
	}

	prior_holds.clear();
	std::vector<int> e1_idx;
	e1_idx.reserve((size_t)B);
	for (int b = 0; b < B; b++)
	{
		Member2D &m = *M[(size_t)b];
		if (d10_results[(size_t)b].ok)
		{
			const d10cand::SparseCoarseResult &r = d10_results[(size_t)b];
			m.op.min_diff2 = (RFLOAT)r.min_diff2;
			m.op.sum_weight = (RFLOAT)r.sum_weight;
			m.op.significant_weight = (RFLOAT)r.significant_weight;
			m.op.max_weight = (XFLOAT)r.max_weight;
			m.op.max_index.coarseIdx = r.max_coarse_idx;
			DIRECT_A2D_ELEM(baseMLO->exp_metadata, m.op.metadata_offset, METADATA_NR_SIGN) = (RFLOAT)r.nr_significant;
			m.allWeights.freeIfSet();
			e1_idx.push_back(b);
		}
		else
		{
			stageCSingle2D(accMLO, m, thread_id, ptrFactory);
			M[(size_t)b].reset();
		}
	}

	const int Be = (int)e1_idx.size();
	if (Be == 0) return;

	// ---- Phase B + C (Micro-tiled in chunks of <= 8 to bound peak fine VRAM while amortizing syncs) ----
	struct FineHold2D
	{
		AccPtrBundle savedFineEulers;
		std::vector<size_t> savedFineEulerOffsets;
		bool haveSavedFineEulers = false;
		E1FineConvertDeferred defer;
		float h_wmax = std::numeric_limits<float>::lowest();
		FineHold2D(AccPtrFactory &pf, int nr_classes)
			: savedFineEulers(pf.makeBundle()),
			  savedFineEulerOffsets((size_t)nr_classes, 0),
			  defer(pf) {}
		FineHold2D(const FineHold2D &) = delete;
		FineHold2D &operator=(const FineHold2D &) = delete;
	};

	const int fineTile = std::min(Be, 8);
	for (int tile_start = 0; tile_start < Be; tile_start += fineTile)
	{
		const int tile_len = std::min(fineTile, Be - tile_start);
		std::vector<std::unique_ptr<FineHold2D>> fholds;
		fholds.reserve((size_t)tile_len);
		std::vector<const float *> min_ptrs((size_t)tile_len, nullptr);
		std::vector<size_t> min_sizes((size_t)tile_len, 0);

		// Step B1: Enqueue all tile_len fine diff2 kernels with ZERO host sync!
		for (int j = 0; j < tile_len; j++)
		{
			const int b = e1_idx[(size_t)(tile_start + j)];
			Member2D &m = *M[(size_t)b];
			SamplingParameters &sp = m.sp;
			OptimisationParamters &op = m.op;
			fholds.emplace_back(new FineHold2D(ptrFactory, baseMLO->mymodel.nr_classes));
			FineHold2D &fh = *fholds[(size_t)j];

			sp.current_oversampling = baseMLO->adaptive_oversampling;
			sp.nr_dir = baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior);
			sp.nr_psi = baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior);
			sp.nr_trans = baseMLO->sampling.NrTranslationalSamplings();
			sp.nr_oversampled_rot = baseMLO->sampling.oversamplingFactorOrientations(sp.current_oversampling);
			sp.nr_oversampled_trans = baseMLO->sampling.oversamplingFactorTranslations(sp.current_oversampling);
			op.min_diff2 = 0.;

			m.FineProjectionData.orientationNumAllClasses = 0;
			d10GenerateProjectionSetupFineSparse(d10_results[(size_t)b].sig_pairs, op, sp, baseMLO, m.FineProjectionData);
			const size_t dataSize = d10_results[(size_t)b].sig_pairs.size() * (size_t)sp.nr_oversampled_rot * (size_t)sp.nr_oversampled_trans;
			m.FinePassWeights.setDataSize(dataSize);
			m.FinePassWeights.dual_alloc_all();

			getAllSquaredDifferencesFine<MlClass>(1, op, sp, baseMLO, accMLO,
				m.FinePassWeights, m.FinePassClassMasks, m.FineProjectionData, ptrFactory, ibody,
				&fh.savedFineEulers, &fh.savedFineEulerOffsets, &fh.haveSavedFineEulers
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
				, NULL
#endif
				, &d10_results[(size_t)b].sig_pairs, /*skip_min_diff2_sync=*/true);

			const size_t nw = m.FinePassWeights.weights.getSize();
			if (nw > 0)
			{
				min_ptrs[(size_t)j] = ~m.FinePassWeights.weights;
				min_sizes[(size_t)j] = nw;
			}
		}

		// Single batched min_diff2 reduction across tile_len members (1 sync!)
		std::vector<float> h_fine_mins;
		const bool bmin_ok = e1::runBatchedMin(min_ptrs, min_sizes, h_fine_mins, ptrFactory);

		// Step B2: Async fine exponentiation across tile_len members
		std::vector<e1::BatchedFineD8Input> fd8_in;
		std::vector<int> fd8_map;
		for (int j = 0; j < tile_len; j++)
		{
			const int b = e1_idx[(size_t)(tile_start + j)];
			Member2D &m = *M[(size_t)b];
			FineHold2D &fh = *fholds[(size_t)j];
			if (min_sizes[(size_t)j] > 0)
			{
				m.op.min_diff2 = bmin_ok
					? (RFLOAT)h_fine_mins[(size_t)j]
					: (RFLOAT)AccUtilities::getMinOnDevice<XFLOAT>(m.FinePassWeights.weights);
			}
			AccPtr<XFLOAT> dummyMw = ptrFactory.make<XFLOAT>();
			convertAllSquaredDifferencesToWeights<MlClass>(1, m.op, m.sp, baseMLO, accMLO,
				m.FinePassWeights, m.FinePassClassMasks, dummyMw, ptrFactory, ibody, &fh.defer);
			if (fh.defer.deferred && fh.defer.n_active_classes > 0)
			{
				e1::BatchedFineD8Input fi;
				fi.d_weights = ~m.FinePassWeights.weights;
				fi.n = m.FinePassWeights.weights.getSize();
				fi.filter_gt_zero = false;
				fi.d_weights_max = ~fh.defer.d_weights_max;
				fi.h_weights_max_out = &fh.h_wmax;
				fd8_in.push_back(fi);
				fd8_map.push_back(j);
			}
		}

		// Single batched Fine D8 across tile_len particles
		std::vector<d8hist::D8Result> fd8_out;
		if (!fd8_in.empty())
			e1::runBatchedFineD8(fd8_in, fd8_out, (double)baseMLO->adaptive_fraction, 0, ptrFactory);

		std::vector<uint8_t> fine_ok((size_t)tile_len, 0u);
		for (size_t k = 0; k < fd8_map.size(); k++)
		{
			const int j = fd8_map[k];
			const int b = e1_idx[(size_t)(tile_start + j)];
			Member2D &m = *M[(size_t)b];
			FineHold2D &fh = *fholds[(size_t)j];
			const d8hist::D8Result &r = fd8_out[k];

			if (e1Checking() && r.ok)
			{
				static std::atomic<int> fd8_chk_cnt{0};
				if (fd8_chk_cnt.fetch_add(1) < 64)
				{
					d8hist::D8Result ref = d8hist::computeThresholdAndArgMax(
						m.FinePassWeights.weights, false, (double)baseMLO->adaptive_fraction, 0);
					if (!ref.ok || ref.significant_weight != r.significant_weight ||
					    ref.max_idx != r.max_idx || ref.max_val != r.max_val ||
					    std::fabs(ref.sum_weight - r.sum_weight) > 1e-6 * std::max(1.0, ref.sum_weight))
					{
						totals().e1_mismatches++;
						REPORT_ERROR("RELION_E1_2D=2 self-check mismatch in batched fine D8");
					}
					totals().e1_checked++;
				}
			}

			if (r.ok)
			{
				m.op.min_diff2 += (RFLOAT)(50.0f - fh.h_wmax);
				m.op.sum_weight = (RFLOAT)r.sum_weight;
				if (m.op.sum_weight == 0.)
				{
					std::cerr << std::endl << " zero sum_weight! part_id= " << m.op.part_id << std::endl;
					CRITICAL(ERRSUMWEIGHTZERO);
				}
				m.op.significant_weight = (RFLOAT)r.significant_weight;
				m.op.nr_significant_fine_samples = (long int)r.nr_significant;
				m.op.max_index.fineIdx = m.FinePassWeights.ihidden_overs[r.max_idx];
				m.op.max_weight = (XFLOAT)r.max_val;
				fine_ok[(size_t)j] = 1u;
			}
			else
			{
				m.op.min_diff2 = 0.;
				fh.savedFineEulers.freeIfSet();
				fh.haveSavedFineEulers = false;
				AccPtr<XFLOAT> dummyMw = ptrFactory.make<XFLOAT>();
				getAllSquaredDifferencesFine<MlClass>(1, m.op, m.sp, baseMLO, accMLO,
					m.FinePassWeights, m.FinePassClassMasks, m.FineProjectionData, ptrFactory, ibody,
					&fh.savedFineEulers, &fh.savedFineEulerOffsets, &fh.haveSavedFineEulers
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
					, NULL
#endif
					, &d10_results[(size_t)b].sig_pairs, false);
				convertAllSquaredDifferencesToWeights<MlClass>(1, m.op, m.sp, baseMLO, accMLO,
					m.FinePassWeights, m.FinePassClassMasks, dummyMw, ptrFactory, ibody);
				fine_ok[(size_t)j] = 1u;
			}
		}
		for (int j = 0; j < tile_len; j++)
		{
			if (fine_ok[(size_t)j]) continue;
			const int b = e1_idx[(size_t)(tile_start + j)];
			Member2D &m = *M[(size_t)b];
			FineHold2D &fh = *fholds[(size_t)j];
			if (fh.defer.deferred)
			{
				AccPtr<XFLOAT> dummyMw = ptrFactory.make<XFLOAT>();
				convertAllSquaredDifferencesToWeights<MlClass>(1, m.op, m.sp, baseMLO, accMLO,
					m.FinePassWeights, m.FinePassClassMasks, dummyMw, ptrFactory, ibody);
			}
			fine_ok[(size_t)j] = 1u;
		}

		// ---- Phase C: Async Collect2 + Wavg + BP8-2D + H14-S2 -> 1 Sync + 1 Global Lock per tile ----
		std::vector<std::unique_ptr<E1StoreWSDeferred>> sws_batch;
		sws_batch.reserve((size_t)tile_len);
		for (int j = 0; j < tile_len; j++)
		{
			const int b = e1_idx[(size_t)(tile_start + j)];
			Member2D &m = *M[(size_t)b];
			FineHold2D &fh = *fholds[(size_t)j];
			m.sp.current_image_size = baseMLO->mymodel.current_size;
			AccPtrBundle bundleSWS(ptrFactory.makeBundle());
			bundleSWS.setSize(2 * (m.FineProjectionData.orientationNumAllClasses) * sizeof(unsigned long));
			bundleSWS.allAlloc();

			sws_batch.emplace_back(new E1StoreWSDeferred(ptrFactory));
			storeWeightedSums<MlClass>(m.op, m.sp, baseMLO, accMLO,
				m.FinePassWeights, m.FineProjectionData, m.FinePassClassMasks,
				ptrFactory, ibody, bundleSWS,
				fh.haveSavedFineEulers ? &fh.savedFineEulers : NULL,
				fh.haveSavedFineEulers ? &fh.savedFineEulerOffsets : NULL,
				fh.haveSavedFineEulers,
				sws_batch.back().get());

			m.FinePassWeights.dual_free_all();
			fholds[(size_t)j].reset();
			M[(size_t)b].reset();
		}

		finalizeStoreWeightedSumsBatch(baseMLO, sws_batch, cudaStreamPerThread);
	}
}

template <class MlClass>
void doBatch(MlClass *inst, const std::vector<size_t> &iparts, int thread_id)
{
	MlOptimiser *baseMLO = inst->baseMLO;
	if (iparts.empty())
		return;
	if (!isBlockEligible2D(inst) || iparts.size() <= 1)
	{
		for (size_t ipart : iparts)
		{
			AccPtrFactory ptrFactory(inst->allocator, cudaStreamPerThread);
			accDoExpectationOneParticle<MlClass>(inst, baseMLO->exp_my_first_part_id + ipart, thread_id, ptrFactory);
		}
		return;
	}

	const int tier = a2::effectiveVramTier(inst->allocator);
	int targetB = batchSize();
	if (tier >= 2) targetB = 1;
	else if (tier == 1) targetB = std::min(targetB, 8);
	if (targetB <= 1)
	{
		for (size_t ipart : iparts)
		{
			AccPtrFactory ptrFactory(inst->allocator, cudaStreamPerThread);
			accDoExpectationOneParticle<MlClass>(inst, baseMLO->exp_my_first_part_id + ipart, thread_id, ptrFactory);
		}
		return;
	}

	const bool cc = (baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc;
	const bool use_e1 = e1Enabled() && d10_2d::enabled() && !cc && baseMLO->adaptive_oversampling > 0 &&
	                    baseMLO->adaptive_fraction < 1.0 && !baseMLO->is_som_iter;

	AccPtrFactory ptrFactory(inst->allocator, cudaStreamPerThread);
	size_t idx = 0;
	while (idx < iparts.size())
	{
		std::vector<std::unique_ptr<Member2D>> M;
		M.reserve((size_t)targetB);
		while (idx < iparts.size() && (int)M.size() < targetB)
		{
			const size_t ipart = iparts[idx++];
			const unsigned long pid_sorted = baseMLO->exp_my_first_part_id + ipart;
			const long int pid = baseMLO->mydata.sorted_idx[pid_sorted];
			if (baseMLO->mydata.numberOfImagesInParticle(pid) != 1)
			{
				AccPtrFactory pfSingle(inst->allocator, cudaStreamPerThread);
				accDoExpectationOneParticle<MlClass>(inst, pid_sorted, thread_id, pfSingle);
				continue;
			}
			std::unique_ptr<Member2D> mp(new Member2D(ptrFactory, pid_sorted, pid,
				baseMLO->mymodel.nr_classes, (CudaCustomAllocator *)inst->getAllocator()));
			stageAPrepare2D(inst, *mp, thread_id, ptrFactory);
			M.push_back(std::move(mp));
		}
		if (M.empty())
			continue;

		stageB_2d(inst, M, ptrFactory);
		for (auto &mp : M)
			mp->releaseCoarseInputs();

		if (use_e1 && M.size() > 1)
		{
			stageCBatchedE1_2D(inst, M, thread_id, ptrFactory);
		}
		else
		{
			for (auto &mp : M)
			{
				stageCSingle2D(inst, *mp, thread_id, ptrFactory);
				mp.reset();
			}
		}
	}
}

template <class MlClass>
void doBlock(MlClass *inst, size_t first_ipart, size_t last_ipart, int thread_id)
{
	std::vector<size_t> iparts;
	iparts.reserve(last_ipart - first_ipart + 1);
	for (size_t ip = first_ipart; ip <= last_ipart; ip++)
		iparts.push_back(ip);
	doBatch(inst, iparts, thread_id);
}

} // namespace a2_2d

void MlDeviceBundle::a2_2dReleaseCache()
{
	a2_2d::BundleCache2D *bcache = (a2_2d::BundleCache2D *)a2_2dcache;
	if (bcache == NULL) return;
	const int prev = a2::selectDevice(device_id);
	HANDLE_ERROR(cudaDeviceSynchronize());
	for (auto &ep : bcache->entries)
	{
		if (ep && ep->alloc != nullptr)
		{
			allocator->free(ep->alloc);
			ep->alloc = nullptr;
		}
	}
	bcache->entries.clear();
	delete bcache;
	a2_2dcache = NULL;
	a2::restoreDevice(prev, device_id);
}

#else

void MlDeviceBundle::a2_2dReleaseCache() {}

#endif // A2_COMPILED
#endif // A2_2D_BATCH_DRIVER_CUH_
