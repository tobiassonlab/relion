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
 *   RELION_A2_2D_P2P   = 1 (default, forced 0 under RELION_STOCK_PARITY=1):
 *                        host-shared A2_2D geometry + verified interconnect-guarded P2P /
 *                        pinned broadcast of shared 2D class references (=2: bit-exact check)
 *   RELION_A2_2D_DESC_BATCH = 1 (default, forced 0 under RELION_STOCK_PARITY=1):
 *                        batched stageB_2d descriptor launches (~48->3), shared NOPRIOR prior
 *                        cache, coalesced D10/D8 H2D/D2H, k_scatterProj2DPitched (=2: self-check)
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

inline bool stockParityOn()
{
	static const bool sp = []() {
		const char *s = std::getenv("RELION_STOCK_PARITY");
		return (s != nullptr && s[0] != '\0' && std::atoi(s) != 0);
	}();
	return sp;
}

inline int p2pMode()
{
	static const int m = []() {
		if (stockParityOn()) return 0;
		int v = envInt("RELION_A2_2D_P2P", 1);
		if (v < 0) v = 0;
		if (v > 2) v = 2;
		return v;
	}();
	return m;
}
inline bool p2pEnabled()  { return p2pMode() != 0; }
inline bool p2pChecking() { return p2pMode() == 2; }

inline int descBatchMode()
{
	static const int m = []() {
		if (stockParityOn()) return 0;
		int v = envInt("RELION_A2_2D_DESC_BATCH", 1);
		if (v < 0) v = 0;
		if (v > 2) v = 2;
		return v;
	}();
	return m;
}
inline bool descBatchEnabled()  { return descBatchMode() != 0; }
inline bool descBatchChecking() { return descBatchMode() == 2; }

struct CheckTotals
{
	std::atomic<unsigned long long> a2_checked{0}, a2_mismatches{0};
	std::atomic<unsigned long long> e1_checked{0}, e1_mismatches{0};
	std::atomic<unsigned long long> p2p_checked{0}, p2p_mismatches{0};
	std::atomic<unsigned long long> desc_checked{0}, desc_mismatches{0};
	std::atomic<unsigned long long> geom_hits{0}, p2p_hits{0}, pinned_hits{0}, prior_hits{0};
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
		if (p2pChecking() && p2p_checked.load() > 0)
			std::fprintf(stderr, "A2_2D_P2P_CHECK %s checked=%llu mismatches=%llu\n",
					p2p_mismatches.load() ? "mismatch" : "ok",
					(unsigned long long)p2p_checked.load(),
					(unsigned long long)p2p_mismatches.load());
		if (descBatchChecking() && desc_checked.load() > 0)
			std::fprintf(stderr, "A2_2D_DESC_BATCH_CHECK %s checked=%llu mismatches=%llu\n",
					desc_mismatches.load() ? "mismatch" : "ok",
					(unsigned long long)desc_checked.load(),
					(unsigned long long)desc_mismatches.load());
		if (verbose() && (particles_gemm.load() > 0 || particles_fb.load() > 0))
			std::fprintf(stderr, "A2_2D_STATS gemm_particles=%llu fb_particles=%llu cache_builds=%llu tiled_runs=%llu geom_hits=%llu p2p_hits=%llu pinned_hits=%llu prior_hits=%llu\n",
					(unsigned long long)particles_gemm.load(),
					(unsigned long long)particles_fb.load(),
					(unsigned long long)cache_builds.load(),
					(unsigned long long)tiled_runs.load(),
					(unsigned long long)geom_hits.load(),
					(unsigned long long)p2p_hits.load(),
					(unsigned long long)pinned_hits.load(),
					(unsigned long long)prior_hits.load());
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

// Compact POD descriptor for pitched/coalesced multi-class 2D projection scatter.
struct Proj2DPitchedDesc
{
	AccProjectorKernel pk;
};

// Batched coalesced 2D projection scatter across K_tile classes x O orientations x Pk kept pixels.
// Replaces K_tile per-class build_proj_2d_single_kernel launches with 1 launch using a 1D grid
// (blockIdx.x = row * pBlocks + pBlock, supporting K_tile * O > 65535) and coalesced pitched row writes.
__global__ void __launch_bounds__(128)
k_scatterProj2DPitched(
	const Proj2DPitchedDesc * __restrict__ d_descs,
	const XFLOAT * __restrict__ eulers,
	const int * __restrict__ idx,
	float2 * __restrict__ proj,
	XFLOAT * __restrict__ q,
	int K_tile,
	int O,
	int Pk,
	int pBlocks)
{
	const int row = (int)(blockIdx.x / (unsigned)pBlocks);
	const int j   = (int)(blockIdx.x % (unsigned)pBlocks) * 128 + (int)threadIdx.x;
	if (j >= Pk || row >= K_tile * O)
		return;
	const int ci = row / O;
	const int o  = row - ci * O;
	const AccProjectorKernel pk = d_descs[ci].pk;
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
	const size_t dst = (size_t)row * (size_t)Pk + (size_t)j;
	proj[dst] = v;
	q[dst] = v.x * v.x + v.y * v.y;
}

// Compact POD per-particle descriptor for batched stageB_2d launches (uploaded in 1 coalesced H2D copy).
struct StageB2DDesc
{
	const XFLOAT *trans_x;
	const XFLOAT *trans_y;
	const XFLOAT *g_real;
	const XFLOAT *g_imag;
	const XFLOAT *g_corr;
	XFLOAT       *out_ptr;
	XFLOAT        seed;
	int           _pad;
};

// Batched 2D direct-form prep kernel across all B members: Grid = dim3((P+31)/32, B), Block = 128.
// Exact instruction-level arithmetic parity with prep_2d_kernel.
__global__ void __launch_bounds__(128)
prep_2d_batched_kernel(
	const StageB2DDesc * __restrict__ d_descs,
	float2 * __restrict__ img_t_all,
	XFLOAT * __restrict__ fp_all,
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

	const int b   = (int)blockIdx.y;
	const int tid = (int)threadIdx.x;
	const int p0  = (int)blockIdx.x * BP;
	const int n_p = min(BP, P - p0);
	if (n_p <= 0) return;

	const StageB2DDesc desc = d_descs[b];
	float2 *img_t = img_t_all + (size_t)b * (size_t)P * (size_t)T;
	XFLOAT *fp    = fp_all    + (size_t)b * (size_t)P;

	if (tid < n_p)
	{
		const int p = p0 + tid;
		int y = p / imgX;
		int x = p - y * imgX;
		if (y > maxR)
			y -= imgY;
		const XFLOAT re = desc.g_real[p];
		const XFLOAT im = desc.g_imag[p];
		const XFLOAT c2 = desc.g_corr[p] * 0.5f;
		const XFLOAT f  = (c2 > 0.0f) ? sqrtf(c2) : 0.0f;
		fp[p] = f;
		s_x[tid]  = x;
		s_y[tid]  = y;
		s_re[tid] = re;
		s_im[tid] = im;
		s_f[tid]  = f;
	}
	if (T <= 128 && tid < T)
	{
		s_tx[tid] = desc.trans_x[tid];
		s_ty[tid] = desc.trans_y[tid];
	}
	__syncthreads();

	const int n_out = n_p * T;
	if (tid >= n_out) return;

	const size_t base = (size_t)p0 * (size_t)T;
	for (int idx = tid; idx < n_out; idx += NT)
	{
		const int pl = idx / T;
		const int t  = idx - pl * T;
		const XFLOAT tx = (T <= 128) ? s_tx[t] : desc.trans_x[t];
		const XFLOAT ty = (T <= 128) ? s_ty[t] : desc.trans_y[t];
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

// Batched RHS & W builder across all B members: Grid = dim3((Pk+127)/128, B), Block = 128.
// Exact arithmetic parity with a2::build_rhs_kernel.
__global__ void __launch_bounds__(128)
build_rhs_2d_batched_kernel(
	const float2 * __restrict__ img_t_all,
	const XFLOAT * __restrict__ fp_all,
	const int * __restrict__ idx,
	float2 * __restrict__ rhs,
	XFLOAT * __restrict__ w,
	int T,
	int P,
	int Pk)
{
	const int b = (int)blockIdx.y;
	const int j = (int)blockIdx.x * 128 + (int)threadIdx.x;
	if (j >= Pk) return;
	const int p = idx[j];
	if (p < 0)
	{
		for (int t = 0; t < T; t++)
			rhs[(size_t)(b * T + t) * (size_t)Pk + (size_t)j] = make_float2(0.0f, 0.0f);
		w[(size_t)b * (size_t)Pk + (size_t)j] = 0.0f;
		return;
	}
	const float2 *img_t = img_t_all + (size_t)b * (size_t)P * (size_t)T;
	const XFLOAT f = fp_all[(size_t)b * (size_t)P + (size_t)p];
	for (int t = 0; t < T; t++)
	{
		const float2 m = img_t[(size_t)p * (size_t)T + (size_t)t];
		rhs[(size_t)(b * T + t) * (size_t)Pk + (size_t)j] = make_float2(f * m.x, f * m.y);
	}
	w[(size_t)b * (size_t)Pk + (size_t)j] = f * f;
}

// Batched FP64 image norm across all B members: Grid = dim3(T, B), Block = 256.
// Exact arithmetic parity with a2::image_norm_kernel.
__global__ void __launch_bounds__(256)
image_norm_2d_batched_kernel(
	const float2 * __restrict__ img_t_all,
	double * __restrict__ inorm,
	int T,
	int P)
{
	const int b = (int)blockIdx.y;
	const int t = (int)blockIdx.x;
	const float2 *img_t = img_t_all + (size_t)b * (size_t)P * (size_t)T;
	double s = 0.0;
	for (int p = (int)threadIdx.x; p < P; p += 256)
	{
		const float2 m = img_t[(size_t)p * (size_t)T + (size_t)t];
		const double mx = (double)m.x, my = (double)m.y;
		s = fma(mx, mx, fma(my, my, s));
	}
	__shared__ double red[32];
	for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
	if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
	__syncthreads();
	if (threadIdx.x < 32)
	{
		s = (threadIdx.x < 8) ? red[threadIdx.x] : 0.0;
		for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
		if (threadIdx.x == 0) inorm[(size_t)b * (size_t)T + (size_t)t] = s;
	}
}

// Descriptor-driven combine / rescore kernels (read out_ptr & seed directly from StageB2DDesc).
__global__ void __launch_bounds__(256)
combine_2d_desc_kernel(
	const XFLOAT * __restrict__ X,
	const XFLOAT * __restrict__ R,
	const double * __restrict__ inorm,
	const StageB2DDesc * __restrict__ d_descs,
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
	float key = __int_as_float(0x7f800000);
	if (i < total)
	{
		const StageB2DDesc desc = d_descs[b];
		const int row = (int)(i / (size_t)T);
		const int t   = (int)(i - (size_t)row * (size_t)T);
		const size_t N = (size_t)B * (size_t)T;
		const size_t n = (size_t)b * (size_t)T + (size_t)t;
		const XFLOAT r = R[(size_t)row * (size_t)B + (size_t)b];
		const double im = inorm[n];
		const XFLOAT seed = desc.seed;
		const XFLOAT v = (XFLOAT)((double)seed + (double)r + im - 2.0 * (double)X[(size_t)row * N + n]);
		const size_t out_idx = ((size_t)(tile_row0 + row)) * (size_t)T + (size_t)t;
		desc.out_ptr[out_idx] = v;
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

__global__ void __launch_bounds__(256)
combine_cc_2d_desc_kernel(
	const XFLOAT * __restrict__ X,
	const XFLOAT * __restrict__ R,
	const StageB2DDesc * __restrict__ d_descs,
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
	d_descs[b].out_ptr[out_idx] = -(s_weight / sqrtf(s_norm));
}

__global__ void __launch_bounds__(256)
rescore_select_2d_desc_kernel(
	const XFLOAT * __restrict__ R,
	const double * __restrict__ inorm,
	const StageB2DDesc * __restrict__ d_descs,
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
	const StageB2DDesc desc = d_descs[b];
	const int row = (int)(i / (size_t)T);
	const int t   = (int)(i - (size_t)row * (size_t)T);
	const size_t out_idx = ((size_t)(tile_row0 + row)) * (size_t)T + (size_t)t;
	const XFLOAT v = desc.out_ptr[out_idx];
	const XFLOAT seed = desc.seed;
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

__global__ void __launch_bounds__(256)
rescore_2d_desc_kernel(
	const float2 * __restrict__ proj,
	const int * __restrict__ kmap,
	int Pk,
	const float2 * __restrict__ img_t_all,
	const XFLOAT * __restrict__ fp_all,
	const StageB2DDesc * __restrict__ d_descs,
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

	const StageB2DDesc desc = d_descs[b];
	const float2 *img_t = img_t_all + (size_t)b * (size_t)P * (size_t)T;
	const XFLOAT *fp    = fp_all    + (size_t)b * (size_t)P;
	XFLOAT *out         = desc.out_ptr;
	const XFLOAT seed   = desc.seed;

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

// ---------------------------------------------------------------------------
// SPA-3: Host-Shared A2_2D Geometry + Interconnect-Guarded Verified P2P Cache
// ---------------------------------------------------------------------------

struct ScopedDevNonFatal
{
	int prev = -1;
	bool switched = false;
	bool ok = false;
	explicit ScopedDevNonFatal(int dev)
	{
		if (dev < 0) return;
		if (cudaGetDevice(&prev) != cudaSuccess) { cudaGetLastError(); prev = -1; return; }
		if (prev != dev)
		{
			if (cudaSetDevice(dev) != cudaSuccess) { cudaGetLastError(); return; }
			switched = true;
		}
		ok = true;
	}
	~ScopedDevNonFatal()
	{
		if (switched && prev >= 0)
		{
			if (cudaSetDevice(prev) != cudaSuccess)
				cudaGetLastError();
		}
	}
};

// One-time live 4-byte cudaMemcpyPeerAsync probe per (devDst, devSrc) pair.
// Catches silent P2P drops under AMD-Vi IOMMU / PCIe ACS and mixed-arch GPUs cleanly.
struct PeerProbeEntry2D
{
	int devDst;
	int devSrc;
	bool verified;
};

inline bool canUseVerifiedP2P(int devDst, int devSrc)
{
	if (devDst == devSrc || devDst < 0 || devSrc < 0 || !p2pEnabled())
		return false;
	static const bool cuda_p2p_disabled = []() {
		const char *e = std::getenv("RELION_CUDA_P2P");
		return (e != nullptr && e[0] != '\0' && std::atoi(e) == 0);
	}();
	if (cuda_p2p_disabled)
		return false;

	static std::mutex probe_mu;
	static std::vector<PeerProbeEntry2D> probe_cache;
	std::lock_guard<std::mutex> lk(probe_mu);
	for (const auto &e : probe_cache)
		if (e.devDst == devDst && e.devSrc == devSrc)
			return e.verified;

	bool verified = false;
	int can = 0;
	if (cudaDeviceCanAccessPeer(&can, devDst, devSrc) == cudaSuccess && can != 0)
	{
		bool peer_enabled = false;
		{
			ScopedDevNonFatal gd(devDst);
			if (gd.ok)
			{
				cudaError_t err = cudaDeviceEnablePeerAccess(devSrc, 0);
				if (err == cudaSuccess || err == cudaErrorPeerAccessAlreadyEnabled)
				{
					if (err == cudaErrorPeerAccessAlreadyEnabled)
						cudaGetLastError();
					peer_enabled = true;
				}
				else
				{
					cudaGetLastError();
				}
			}
		}

		if (peer_enabled)
		{
			constexpr int kWords = 64; // 256 bytes, matching vdam_gpu_mstep.cu tryEnablePeerAccess
			constexpr size_t kProbeBytes = kWords * sizeof(uint32_t);
			uint32_t h_pat[kWords], h_poison[kWords], h_readback[kWords];
			for (int i = 0; i < kWords; i++)
			{
				h_pat[i]      = 0xA55A1234u ^ (uint32_t)(i * 0x01010101u + 0x13579BDFu);
				h_poison[i]   = ~h_pat[i];
				h_readback[i] = 0u;
			}
			uint32_t *d_src = nullptr;
			uint32_t *d_dst = nullptr;
			cudaStream_t probe_st = nullptr;
			bool setup_ok = false;

			{
				ScopedDevNonFatal gs(devSrc);
				if (gs.ok &&
				    cudaMalloc((void **)&d_src, kProbeBytes) == cudaSuccess &&
				    cudaMemcpy(d_src, h_pat, kProbeBytes, cudaMemcpyHostToDevice) == cudaSuccess &&
				    cudaDeviceSynchronize() == cudaSuccess)
				{
					ScopedDevNonFatal gd(devDst);
					if (gd.ok &&
					    cudaMalloc((void **)&d_dst, kProbeBytes) == cudaSuccess &&
					    cudaMemcpy(d_dst, h_poison, kProbeBytes, cudaMemcpyHostToDevice) == cudaSuccess &&
					    cudaStreamCreateWithFlags(&probe_st, cudaStreamNonBlocking) == cudaSuccess &&
					    cudaDeviceSynchronize() == cudaSuccess)
					{
						setup_ok = true;
					}
				}
				if (!setup_ok)
					cudaGetLastError();
			}

			if (setup_ok)
			{
				ScopedDevNonFatal gd(devDst);
				if (gd.ok &&
				    cudaMemcpyPeerAsync(d_dst, devDst, d_src, devSrc, kProbeBytes, probe_st) == cudaSuccess &&
				    cudaStreamSynchronize(probe_st) == cudaSuccess &&
				    cudaMemcpy(h_readback, d_dst, kProbeBytes, cudaMemcpyDeviceToHost) == cudaSuccess)
				{
					bool all_ok = true;
					for (int i = 0; i < kWords; i++)
					{
						if (h_readback[i] != h_pat[i]) { all_ok = false; break; }
					}
					verified = all_ok;
				}
				else
				{
					cudaGetLastError();
				}
			}

			if (probe_st != nullptr)
			{
				ScopedDevNonFatal gd(devDst);
				cudaStreamDestroy(probe_st);
			}
			if (d_dst != nullptr)
			{
				ScopedDevNonFatal gd(devDst);
				cudaFree(d_dst);
			}
			if (d_src != nullptr)
			{
				ScopedDevNonFatal gs(devSrc);
				cudaFree(d_src);
			}
			if (!verified)
			{
				ScopedDevNonFatal gd(devDst);
				if (gd.ok)
					cudaDeviceDisablePeerAccess(devSrc);
				std::fprintf(stderr,
					"RELION_A2_2D_P2P: peer DMA integrity probe failed for GPU %d <- GPU %d "
					"(e.g. PCIe ACS / IOMMU); disabled peer access and using host-pinned fallback.\n",
					devDst, devSrc);
			}
			cudaGetLastError();
		}
	}
	else
	{
		cudaGetLastError();
	}

	probe_cache.push_back(PeerProbeEntry2D{devDst, devSrc, verified});
	return verified;
}

// Process-wide host-shared A2_2D geometry table (invariant idx/kmap/Pk/kept across GPUs & iterations).
struct GeomKey2D
{
	long O = 0, P = 0, imgX = 0, imgY = 0, maxR = 0, maxR2_padded = 0;
	unsigned int padBits = 0;
	unsigned long long eulerHash = 0;
	int kcompact = 1;
	bool operator==(const GeomKey2D &o) const
	{
		return O == o.O && P == o.P && imgX == o.imgX && imgY == o.imgY &&
		       maxR == o.maxR && maxR2_padded == o.maxR2_padded &&
		       padBits == o.padBits && eulerHash == o.eulerHash &&
		       kcompact == o.kcompact;
	}
};

struct HostGeom2D
{
	GeomKey2D key;
	long Pk = 0;
	long kept = 0;
	std::vector<int> h_idx;
	std::vector<int> h_kmap;
};

inline std::mutex &hostGeomMutex() { static std::mutex m; return m; }
inline std::vector<std::shared_ptr<const HostGeom2D>> &hostGeomCache()
{
	static std::vector<std::shared_ptr<const HostGeom2D>> c;
	return c;
}

// Process-wide shared 2D rotated-reference [proj | q] registry across GPUs within an iteration.
struct SharedProjKey2D
{
	const MlOptimiser *owner = nullptr;
	int iter = -1;
	long O = 0, P = 0, imgX = 0, imgY = 0, maxR = 0, maxR2_padded = 0;
	unsigned int padBits = 0;
	unsigned long long eulerHash = 0;
	bool layeredValid = false;
	int layeredInitY = 0;
	std::vector<int> activeClasses;
	bool operator==(const SharedProjKey2D &o) const
	{
		return owner == o.owner && iter == o.iter &&
		       O == o.O && P == o.P && imgX == o.imgX && imgY == o.imgY &&
		       maxR == o.maxR && maxR2_padded == o.maxR2_padded &&
		       padBits == o.padBits && eulerHash == o.eulerHash &&
		       layeredValid == o.layeredValid && layeredInitY == o.layeredInitY &&
		       activeClasses == o.activeClasses;
	}
};

struct SharedProjRecord2D
{
	SharedProjKey2D key;
	const MlDeviceBundle *src_bundle = nullptr;
	int src_device = -1;
	unsigned char *dev_base = nullptr; // contiguous [proj | q] on src_device
	size_t b_proj = 0;
	size_t b_q = 0;
	size_t pq_bytes = 0;
	long Pk = 0;
	std::mutex copy_mu;
	bool alive = true;
	unsigned char *h_pinned_pq = nullptr;
	size_t h_pinned_bytes = 0;

	~SharedProjRecord2D()
	{
		if (h_pinned_pq != nullptr)
		{
			int tmp = 0;
			if (cudaGetDevice(&tmp) != cudaErrorCudartUnloading)
				cudaFreeHost(h_pinned_pq);
			h_pinned_pq = nullptr;
		}
	}
};

inline std::mutex &sharedProjMutex() { static std::mutex m; return m; }
inline std::vector<std::shared_ptr<SharedProjRecord2D>> &sharedProjRegistry()
{
	static std::vector<std::shared_ptr<SharedProjRecord2D>> r;
	return r;
}

inline void invalidateSharedProjForBundle(const MlDeviceBundle *bundle)
{
	std::vector<std::shared_ptr<SharedProjRecord2D>> dead;
	{
		std::lock_guard<std::mutex> lk(sharedProjMutex());
		auto &reg = sharedProjRegistry();
		for (auto it = reg.begin(); it != reg.end(); )
		{
			if ((*it)->src_bundle == bundle)
			{
				dead.push_back(*it);
				it = reg.erase(it);
			}
			else
			{
				++it;
			}
		}
	}
	// Drain any in-flight peer/pinned copy before caller frees device memory.
	for (auto &rec : dead)
	{
		std::lock_guard<std::mutex> clk(rec->copy_mu);
		rec->alive = false;
		rec->dev_base = nullptr;
	}
}

// Helper to build [proj | q] locally into (dst_proj, dst_q) for K classes.
inline void buildProj2DLocal(
	MlOptimiserCuda *inst,
	const CacheKey2D &key,
	const XFLOAT *d_eulers,
	const int *d_idx,
	float2 *dst_proj,
	XFLOAT *dst_q,
	int K,
	int O,
	long Pk,
	float pf,
	bool use_desc_scatter,
	AccPtrFactory &ptrFactory,
	cudaStream_t st)
{
	const int pBlocks = (int)((Pk + 127) / 128);
#ifdef RELION_CUDA_FLOAT2_TEX
	if (inst->bundle->layered2DValid &&
	    key.activeClasses.back() < inst->bundle->layered2DLayers)
	{
		AccPtr<int> d_cls = ptrFactory.make<int>((size_t)K);
		fine2d::uploadViaPinnedStage(d_cls, key.activeClasses.data(), (size_t)K, st);
		const unsigned nblocks = (unsigned)((size_t)K * (size_t)O * (size_t)pBlocks);
		build_proj_2d_layered_kernel<<<nblocks, 128, 0, st>>>(
			inst->bundle->layered2DTex, d_eulers, ~d_cls, d_idx,
			dst_proj, dst_q, K, O, (int)Pk, pBlocks,
			(int)key.imgX, (int)key.imgY, inst->bundle->layered2DInitY,
			(int)key.maxR, (int)key.maxR2_padded, pf);
		return;
	}
#endif
	if (use_desc_scatter && K > 1)
	{
		std::vector<Proj2DPitchedDesc> h_pdescs((size_t)K);
		for (int ci = 0; ci < K; ci++)
		{
			const int ic = key.activeClasses[(size_t)ci];
			h_pdescs[(size_t)ci].pk = AccProjectorKernel::makeKernel(
				inst->bundle->projectors[ic],
				(int)key.imgX, (int)key.imgY, 1, (int)key.imgX - 1);
		}
		AccPtr<Proj2DPitchedDesc> d_pdescs = ptrFactory.make<Proj2DPitchedDesc>((size_t)K);
		fine2d::uploadViaPinnedStage(d_pdescs, h_pdescs.data(), (size_t)K, st);
		const unsigned nblocks = (unsigned)((size_t)K * (size_t)O * (size_t)pBlocks);
		k_scatterProj2DPitched<<<nblocks, 128, 0, st>>>(
			~d_pdescs, d_eulers, d_idx, dst_proj, dst_q, K, O, (int)Pk, pBlocks);
	}
	else
	{
		for (int ci = 0; ci < K; ci++)
		{
			const int ic = key.activeClasses[(size_t)ci];
			AccProjectorKernel pk = AccProjectorKernel::makeKernel(
				inst->bundle->projectors[ic],
				(int)key.imgX, (int)key.imgY, 1, (int)key.imgX - 1);
			dim3 g((unsigned)pBlocks, (unsigned)O);
			build_proj_2d_single_kernel<<<g, 128, 0, st>>>(
				pk, d_eulers, d_idx, dst_proj, dst_q, ci * O, O, (int)Pk);
		}
	}
}

// RELION_A2_2D_DESC_BATCH=2 self-check for k_scatterProj2DPitched vs legacy per-class launches.
inline void verifyScatterProj2DPitched(
	MlOptimiserCuda *inst,
	const CacheKey2D &key,
	const XFLOAT *d_eulers,
	const int *d_idx,
	int O,
	long Pk,
	AccPtrFactory &ptrFactory,
	cudaStream_t st)
{
	static std::atomic<int> scatter_chk_cnt{0};
	if (scatter_chk_cnt.fetch_add(1) >= 8)
		return;
	const int K_chk = std::min<int>((int)key.activeClasses.size(), 8);
	if (K_chk <= 0) return;

	const int pBlocks = (int)((Pk + 127) / 128);
	const size_t elems = (size_t)K_chk * (size_t)O * (size_t)Pk;
	std::vector<Proj2DPitchedDesc> h_pdescs((size_t)K_chk);
	for (int ci = 0; ci < K_chk; ci++)
	{
		const int ic = key.activeClasses[(size_t)ci];
		h_pdescs[(size_t)ci].pk = AccProjectorKernel::makeKernel(
			inst->bundle->projectors[ic],
			(int)key.imgX, (int)key.imgY, 1, (int)key.imgX - 1);
	}
	AccPtr<Proj2DPitchedDesc> d_pdescs = ptrFactory.make<Proj2DPitchedDesc>((size_t)K_chk);
	fine2d::uploadViaPinnedStage(d_pdescs, h_pdescs.data(), (size_t)K_chk, st);

	AccPtr<float2> d_got_p = ptrFactory.make<float2>(elems);
	AccPtr<XFLOAT> d_got_q = ptrFactory.make<XFLOAT>(elems);
	AccPtr<float2> d_ref_p = ptrFactory.make<float2>(elems);
	AccPtr<XFLOAT> d_ref_q = ptrFactory.make<XFLOAT>(elems);
	d_got_p.deviceAlloc(); d_got_q.deviceAlloc();
	d_ref_p.deviceAlloc(); d_ref_q.deviceAlloc();

	const unsigned nblocks = (unsigned)((size_t)K_chk * (size_t)O * (size_t)pBlocks);
	k_scatterProj2DPitched<<<nblocks, 128, 0, st>>>(
		~d_pdescs, d_eulers, d_idx, ~d_got_p, ~d_got_q, K_chk, O, (int)Pk, pBlocks);
	for (int ci = 0; ci < K_chk; ci++)
	{
		dim3 g((unsigned)pBlocks, (unsigned)O);
		build_proj_2d_single_kernel<<<g, 128, 0, st>>>(
			h_pdescs[(size_t)ci].pk, d_eulers, d_idx, ~d_ref_p, ~d_ref_q, ci * O, O, (int)Pk);
	}
	LAUNCH_HANDLE_ERROR(cudaGetLastError());

	std::vector<float2> h_gp(elems), h_rp(elems);
	std::vector<XFLOAT> h_gq(elems), h_rq(elems);
	HANDLE_ERROR(cudaMemcpyAsync(h_gp.data(), ~d_got_p, elems * sizeof(float2), cudaMemcpyDeviceToHost, st));
	HANDLE_ERROR(cudaMemcpyAsync(h_rp.data(), ~d_ref_p, elems * sizeof(float2), cudaMemcpyDeviceToHost, st));
	HANDLE_ERROR(cudaMemcpyAsync(h_gq.data(), ~d_got_q, elems * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
	HANDLE_ERROR(cudaMemcpyAsync(h_rq.data(), ~d_ref_q, elems * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
	HANDLE_ERROR(cudaStreamSynchronize(st));

	double max_rel = 0.0;
	for (size_t i = 0; i < elems; i++)
	{
		if (!std::isfinite(h_gp[i].x) || !std::isfinite(h_gp[i].y) || !std::isfinite(h_gq[i]) ||
		    !std::isfinite(h_rp[i].x) || !std::isfinite(h_rp[i].y) || !std::isfinite(h_rq[i]))
		{
			totals().desc_mismatches++;
			REPORT_ERROR("RELION_A2_2D_DESC_BATCH=2 k_scatterProj2DPitched non-finite value detected");
		}
		const double rx = std::fabs((double)h_gp[i].x - (double)h_rp[i].x) / std::max(1.0, std::fabs((double)h_rp[i].x));
		const double ry = std::fabs((double)h_gp[i].y - (double)h_rp[i].y) / std::max(1.0, std::fabs((double)h_rp[i].y));
		const double rq = std::fabs((double)h_gq[i]   - (double)h_rq[i])   / std::max(1.0, std::fabs((double)h_rq[i]));
		max_rel = std::max(max_rel, std::max(rx, std::max(ry, rq)));
		if (max_rel > 1e-6)
		{
			totals().desc_mismatches++;
			std::fprintf(stderr, "A2_2D_DESC_BATCH=2 k_scatterProj2DPitched mismatch idx=%zu max_rel=%.3e\n", i, max_rel);
			REPORT_ERROR("RELION_A2_2D_DESC_BATCH=2 k_scatterProj2DPitched mismatch vs legacy per-class launches");
		}
	}
	totals().desc_checked++;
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

	// Compute or reuse process-wide host-shared A2_2D geometry (idx / kmap / Pk / kept)
	auto computeLocalGeom = [&](long &out_Pk, long &out_kept, std::vector<int> &out_idx, std::vector<int> &out_kmap) {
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
		out_kept = (long)kept.size();
		out_Pk = compact ? ((out_kept + 3) / 4) * 4 : (long)P;
		out_idx.assign((size_t)out_Pk, -1);
		out_kmap.assign((size_t)P, -1);
		for (long j = 0; j < out_kept; j++)
		{
			out_idx[j] = kept[j];
			out_kmap[kept[j]] = (int)j;
		}
	};

	long nkept = 0;
	long Pk = 0;
	std::vector<int> local_idx, local_kmap;
	const int *h_idx_ptr = nullptr;
	const int *h_kmap_ptr = nullptr;
	std::shared_ptr<const HostGeom2D> shared_geom;

	if (p2pEnabled())
	{
		GeomKey2D gkey;
		gkey.O = key.O;
		gkey.P = key.P;
		gkey.imgX = key.imgX;
		gkey.imgY = key.imgY;
		gkey.maxR = key.maxR;
		gkey.maxR2_padded = key.maxR2_padded;
		gkey.padBits = key.padBits;
		gkey.eulerHash = key.eulerHash;
		gkey.kcompact = kcompactOn() ? 1 : 0;

		{
			std::lock_guard<std::mutex> glk(hostGeomMutex());
			for (const auto &ge : hostGeomCache())
			{
				if (ge->key == gkey)
				{
					shared_geom = ge;
					break;
				}
			}
		}

		if (shared_geom)
		{
			totals().geom_hits++;
			Pk = shared_geom->Pk;
			nkept = shared_geom->kept;
			h_idx_ptr = shared_geom->h_idx.data();
			h_kmap_ptr = shared_geom->h_kmap.data();
			if (p2pChecking())
			{
				long ref_Pk = 0, ref_kept = 0;
				std::vector<int> ref_idx, ref_kmap;
				computeLocalGeom(ref_Pk, ref_kept, ref_idx, ref_kmap);
				if (ref_Pk != Pk || ref_kept != nkept ||
				    ref_idx != shared_geom->h_idx || ref_kmap != shared_geom->h_kmap)
				{
					totals().p2p_mismatches++;
					REPORT_ERROR("RELION_A2_2D_P2P=2 host-shared geometry mismatch vs local computation");
				}
				totals().p2p_checked++;
			}
		}
		else
		{
			std::shared_ptr<HostGeom2D> ng(new HostGeom2D());
			ng->key = gkey;
			computeLocalGeom(ng->Pk, ng->kept, ng->h_idx, ng->h_kmap);
			shared_geom = ng;
			Pk = ng->Pk;
			nkept = ng->kept;
			h_idx_ptr = ng->h_idx.data();
			h_kmap_ptr = ng->h_kmap.data();
			{
				std::lock_guard<std::mutex> glk(hostGeomMutex());
				auto &gc = hostGeomCache();
				bool dup = false;
				for (const auto &ge : gc)
					if (ge->key == gkey) { dup = true; break; }
				if (!dup)
				{
					if (gc.size() >= 64u)
						gc.erase(gc.begin());
					gc.push_back(shared_geom);
				}
			}
		}
	}
	else
	{
		computeLocalGeom(Pk, nkept, local_idx, local_kmap);
		h_idx_ptr = local_idx.data();
		h_kmap_ptr = local_kmap.data();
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
		HANDLE_ERROR(cudaMemcpyAsync(bc->idx,  h_idx_ptr,  (size_t)Pk * sizeof(int), cudaMemcpyHostToDevice, st));
		HANDLE_ERROR(cudaMemcpyAsync(bc->kmap, h_kmap_ptr, (size_t)P * sizeof(int),  cudaMemcpyHostToDevice, st));

		const size_t pq_bytes = b_proj + b_q;
		const int cur_dev = inst->bundle->device_id;
		bool cur_layered = false;
		int cur_layered_inity = 0;
#ifdef RELION_CUDA_FLOAT2_TEX
		cur_layered = (inst->bundle->layered2DValid &&
		               key.activeClasses.back() < inst->bundle->layered2DLayers);
		cur_layered_inity = cur_layered ? inst->bundle->layered2DInitY : 0;
#endif
		SharedProjKey2D skey;
		skey.owner = inst->baseMLO;
		skey.iter = key.iter;
		skey.O = key.O;
		skey.P = key.P;
		skey.imgX = key.imgX;
		skey.imgY = key.imgY;
		skey.maxR = key.maxR;
		skey.maxR2_padded = key.maxR2_padded;
		skey.padBits = key.padBits;
		skey.eulerHash = key.eulerHash;
		skey.layeredValid = cur_layered;
		skey.layeredInitY = cur_layered_inity;
		skey.activeClasses = key.activeClasses;

		bool filled_from_shared = false;
		if (p2pEnabled() && cur_dev >= 0)
		{
			std::shared_ptr<SharedProjRecord2D> src_rec;
			{
				std::lock_guard<std::mutex> rlk(sharedProjMutex());
				for (const auto &r : sharedProjRegistry())
				{
					if (r->src_device != cur_dev && r->Pk == Pk &&
					    r->pq_bytes == pq_bytes && r->key == skey)
					{
						src_rec = r;
						break;
					}
				}
			}
			if (src_rec)
			{
				std::lock_guard<std::mutex> clk(src_rec->copy_mu);
				if (src_rec->alive && src_rec->dev_base != nullptr)
				{
					if (canUseVerifiedP2P(cur_dev, src_rec->src_device))
					{
						cudaError_t perr = cudaMemcpyPeerAsync(
							bc->alloc->getPtr(), cur_dev,
							src_rec->dev_base, src_rec->src_device,
							pq_bytes, st);
						if (perr == cudaSuccess)
							perr = cudaStreamSynchronize(st);
						if (perr == cudaSuccess)
						{
							filled_from_shared = true;
							totals().p2p_hits++;
						}
						else
						{
							cudaGetLastError();
						}
					}
					if (!filled_from_shared && pq_bytes <= (512ULL << 20))
					{
						// Clean host-pinned staging fallback (IOMMU/ACS or mixed-arch dual-GPU)
						if (src_rec->h_pinned_pq == nullptr)
						{
							unsigned char *hp = nullptr;
							if (cudaHostAlloc((void **)&hp, pq_bytes, cudaHostAllocPortable) == cudaSuccess)
							{
								bool d2h_ok = false;
								{
									ScopedDevNonFatal gs(src_rec->src_device);
									if (gs.ok &&
									    cudaMemcpy(hp, src_rec->dev_base, pq_bytes, cudaMemcpyDeviceToHost) == cudaSuccess)
									{
										d2h_ok = true;
									}
									else
									{
										cudaGetLastError();
									}
								}
								if (d2h_ok)
								{
									src_rec->h_pinned_pq = hp;
									src_rec->h_pinned_bytes = pq_bytes;
								}
								else
								{
									cudaFreeHost(hp);
								}
							}
							else
							{
								cudaGetLastError();
							}
						}
						if (src_rec->h_pinned_pq != nullptr && src_rec->h_pinned_bytes == pq_bytes)
						{
							cudaError_t herr = cudaMemcpyAsync(
								bc->alloc->getPtr(), src_rec->h_pinned_pq,
								pq_bytes, cudaMemcpyHostToDevice, st);
							if (herr == cudaSuccess)
								herr = cudaStreamSynchronize(st);
							if (herr == cudaSuccess)
							{
								filled_from_shared = true;
								totals().pinned_hits++;
							}
							else
							{
								cudaGetLastError();
							}
						}
					}
				}
			}
		}

		if (filled_from_shared && p2pChecking())
		{
			// RELION_A2_2D_P2P=2: verify shared/P2P [proj | q] matches local per-device computation bit-for-bit (max_abs == 0.0)
			CudaCustomAllocator::Alloc *ref_alloc = inst->allocator->tryAlloc(pq_bytes, (16ULL << 20));
			if (ref_alloc == nullptr)
			{
				std::fprintf(stderr, "WARNING: RELION_A2_2D_P2P=2 skipped live verification (insufficient VRAM for %zu MiB reference buffer)\n",
					(size_t)(pq_bytes >> 20));
			}
			if (ref_alloc != nullptr)
			{
				float2 *d_ref_p = reinterpret_cast<float2 *>(ref_alloc->getPtr());
				XFLOAT *d_ref_q = reinterpret_cast<XFLOAT *>(ref_alloc->getPtr() + b_proj);
				buildProj2DLocal(inst, key, d_eulers, bc->idx, d_ref_p, d_ref_q, K, O, Pk, pf, descBatchEnabled(), ptrFactory, st);
				LAUNCH_HANDLE_ERROR(cudaGetLastError());

				const size_t n_elems = M_tot * (size_t)Pk;
				std::vector<float2> h_gp(n_elems), h_rp(n_elems);
				std::vector<XFLOAT> h_gq(n_elems), h_rq(n_elems);
				HANDLE_ERROR(cudaMemcpyAsync(h_gp.data(), bc->proj, n_elems * sizeof(float2), cudaMemcpyDeviceToHost, st));
				HANDLE_ERROR(cudaMemcpyAsync(h_rp.data(), d_ref_p,  n_elems * sizeof(float2), cudaMemcpyDeviceToHost, st));
				HANDLE_ERROR(cudaMemcpyAsync(h_gq.data(), bc->q,    n_elems * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
				HANDLE_ERROR(cudaMemcpyAsync(h_rq.data(), d_ref_q,  n_elems * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
				HANDLE_ERROR(cudaStreamSynchronize(st));
				inst->allocator->free(ref_alloc);

				double max_abs = 0.0;
				for (size_t i = 0; i < n_elems; i++)
				{
					if (!std::isfinite(h_gp[i].x) || !std::isfinite(h_gp[i].y) || !std::isfinite(h_gq[i]) ||
					    !std::isfinite(h_rp[i].x) || !std::isfinite(h_rp[i].y) || !std::isfinite(h_rq[i]))
					{
						totals().p2p_mismatches++;
						REPORT_ERROR("RELION_A2_2D_P2P=2 non-finite value in shared/P2P buffer");
					}
					max_abs = std::max(max_abs, std::fabs((double)h_gp[i].x - (double)h_rp[i].x));
					max_abs = std::max(max_abs, std::fabs((double)h_gp[i].y - (double)h_rp[i].y));
					max_abs = std::max(max_abs, std::fabs((double)h_gq[i]   - (double)h_rq[i]));
				}
				if (!(max_abs == 0.0))
				{
					totals().p2p_mismatches++;
					std::fprintf(stderr, "A2_2D_P2P=2 mismatch vs local build: max_abs=%.6e\n", max_abs);
					REPORT_ERROR("RELION_A2_2D_P2P=2 shared/P2P buffer differs from per-device local build");
				}
				totals().p2p_checked++;
			}
		}

		if (!filled_from_shared)
		{
			buildProj2DLocal(inst, key, d_eulers, bc->idx, bc->proj, bc->q, K, O, Pk, pf, descBatchEnabled(), ptrFactory, st);
			LAUNCH_HANDLE_ERROR(cudaGetLastError());
			HANDLE_ERROR(cudaStreamSynchronize(st));

			if (p2pEnabled() && cur_dev >= 0)
			{
				std::shared_ptr<SharedProjRecord2D> rec(new SharedProjRecord2D());
				rec->key = skey;
				rec->src_bundle = inst->bundle;
				rec->src_device = cur_dev;
				rec->dev_base = bc->alloc->getPtr();
				rec->b_proj = b_proj;
				rec->b_q = b_q;
				rec->pq_bytes = pq_bytes;
				rec->Pk = Pk;
				rec->alive = true;
				std::lock_guard<std::mutex> rlk(sharedProjMutex());
				sharedProjRegistry().push_back(std::move(rec));
			}
		}

		if (descBatchChecking())
			verifyScatterProj2DPitched(inst, key, d_eulers, bc->idx, O, Pk, ptrFactory, st);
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
		HANDLE_ERROR(cudaMemcpyAsync(bc->idx,  h_idx_ptr,  (size_t)Pk * sizeof(int), cudaMemcpyHostToDevice, st));
		HANDLE_ERROR(cudaMemcpyAsync(bc->kmap, h_kmap_ptr, (size_t)P * sizeof(int),  cudaMemcpyHostToDevice, st));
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

		// Allocate single transient Workspace for RHS, W, img_t, fp, I, X, R, rescore, optional tile Proj/Q, optional StageB2DDesc
		const bool use_desc_batch = descBatchEnabled();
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
		const size_t f_desc  = use_desc_batch ? al(((size_t)B * sizeof(StageB2DDesc) + sizeof(XFLOAT) - 1) / sizeof(XFLOAT)) : 0;
		const size_t wsBytes = (f_imgt + f_fp + f_rhs + f_w + f_X + f_R + f_I + f_u + f_c + f_l + f_tproj + f_tq + f_desc) * sizeof(XFLOAT);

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
		StageB2DDesc *d_descs = use_desc_batch ? reinterpret_cast<StageB2DDesc *>(d_R + f_R + f_I + f_u + f_c + f_l + f_tproj + f_tq) : nullptr;

		AccPtr<XFLOAT *> d_out_ptrs = ptrFactory.make<XFLOAT *>((size_t)0);
		AccPtr<XFLOAT>   d_seeds    = ptrFactory.make<XFLOAT>((size_t)0);
		const unsigned prepGrid = (unsigned)((P + 31) / 32);
		const unsigned rhsGrid  = (unsigned)((Pk + 127) / 128);

		if (use_desc_batch)
		{
			// Single coalesced H2D upload of compact per-particle descriptors -> 3 batched kernel launches (~48 -> 3)
			std::vector<StageB2DDesc> h_descs((size_t)B);
			for (int b = 0; b < B; b++)
			{
				Member2D &m = *batch[b];
				h_descs[(size_t)b].trans_x = &(~m.trans_xyz)[0];
				h_descs[(size_t)b].trans_y = &(~m.trans_xyz)[T];
				h_descs[(size_t)b].g_real  = &(~m.Fimg_)[0];
				h_descs[(size_t)b].g_imag  = &(~m.Fimg_)[P];
				h_descs[(size_t)b].g_corr  = ~m.corr_img;
				h_descs[(size_t)b].out_ptr = ~m.allWeights;
				h_descs[(size_t)b].seed    = m.seed;
				h_descs[(size_t)b]._pad    = 0;
			}
			const size_t desc_bytes = (size_t)B * sizeof(StageB2DDesc);
			if (!fine2d::tlsPinnedStage().upload(d_descs, h_descs.data(), desc_bytes, st))
				HANDLE_ERROR(cudaMemcpyAsync(d_descs, h_descs.data(), desc_bytes, cudaMemcpyHostToDevice, st));

			prep_2d_batched_kernel<<<dim3(prepGrid, (unsigned)B), 128, 0, st>>>(
				d_descs, d_imgt_all, d_fp_all, T, P, (int)key.imgX, (int)key.imgY, (int)key.maxR);
			build_rhs_2d_batched_kernel<<<dim3(rhsGrid, (unsigned)B), 128, 0, st>>>(
				d_imgt_all, d_fp_all, bc->idx, d_rhs, d_w, T, P, (int)Pk);
			if (!cc)
				image_norm_2d_batched_kernel<<<dim3((unsigned)T, (unsigned)B), 256, 0, st>>>(
					d_imgt_all, d_I, T, P);
			LAUNCH_HANDLE_ERROR(cudaGetLastError());

			// RELION_A2_2D_DESC_BATCH=2: verify batched 3-kernel prep/rhs/inorm outputs vs legacy per-member launches
			if (descBatchChecking())
			{
				static std::atomic<int> stageb_chk_cnt{0};
				if (stageb_chk_cnt.fetch_add(1) < 16)
				{
					const size_t n_rhs_f = 2 * (size_t)Pk * N;
					const size_t n_w_f   = (size_t)Pk * (size_t)B;
					std::vector<float> h_rhs_got(n_rhs_f), h_rhs_ref(n_rhs_f);
					std::vector<float> h_w_got(n_w_f), h_w_ref(n_w_f);
					std::vector<double> h_I_got(cc ? 0 : N), h_I_ref(cc ? 0 : N);
					HANDLE_ERROR(cudaMemcpyAsync(h_rhs_got.data(), d_rhs, n_rhs_f * sizeof(float), cudaMemcpyDeviceToHost, st));
					HANDLE_ERROR(cudaMemcpyAsync(h_w_got.data(),   d_w,   n_w_f * sizeof(float),   cudaMemcpyDeviceToHost, st));
					if (!cc)
						HANDLE_ERROR(cudaMemcpyAsync(h_I_got.data(), d_I, N * sizeof(double), cudaMemcpyDeviceToHost, st));
					HANDLE_ERROR(cudaStreamSynchronize(st));

					// Re-run legacy per-member launches into same buffers and verify bit/1e-6 parity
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
					HANDLE_ERROR(cudaMemcpyAsync(h_rhs_ref.data(), d_rhs, n_rhs_f * sizeof(float), cudaMemcpyDeviceToHost, st));
					HANDLE_ERROR(cudaMemcpyAsync(h_w_ref.data(),   d_w,   n_w_f * sizeof(float),   cudaMemcpyDeviceToHost, st));
					if (!cc)
						HANDLE_ERROR(cudaMemcpyAsync(h_I_ref.data(), d_I, N * sizeof(double), cudaMemcpyDeviceToHost, st));
					HANDLE_ERROR(cudaStreamSynchronize(st));

					for (size_t i = 0; i < n_rhs_f; i++)
					{
						const double g = (double)h_rhs_got[i], r = (double)h_rhs_ref[i];
						if (!std::isfinite(g) || !std::isfinite(r) ||
						    std::fabs(g - r) / std::max(1.0, std::fabs(r)) > 1e-6)
						{
							totals().desc_mismatches++;
							REPORT_ERROR("RELION_A2_2D_DESC_BATCH=2 stageB_2d RHS mismatch vs legacy per-member launches");
						}
					}
					for (size_t i = 0; i < n_w_f; i++)
					{
						const double g = (double)h_w_got[i], r = (double)h_w_ref[i];
						if (!std::isfinite(g) || !std::isfinite(r) ||
						    std::fabs(g - r) / std::max(1.0, std::fabs(r)) > 1e-6)
						{
							totals().desc_mismatches++;
							REPORT_ERROR("RELION_A2_2D_DESC_BATCH=2 stageB_2d W mismatch vs legacy per-member launches");
						}
					}
					for (size_t i = 0; i < h_I_got.size(); i++)
					{
						const double g = h_I_got[i], r = h_I_ref[i];
						if (!std::isfinite(g) || !std::isfinite(r) ||
						    std::fabs(g - r) / std::max(1.0, std::fabs(r)) > 1e-6)
						{
							totals().desc_mismatches++;
							REPORT_ERROR("RELION_A2_2D_DESC_BATCH=2 stageB_2d image_norm mismatch vs legacy per-member launches");
						}
					}
					totals().desc_checked++;
				}
			}
		}
		else
		{
			// Legacy per-member path (RELION_A2_2D_DESC_BATCH=0 or RELION_STOCK_PARITY=1)
			std::vector<XFLOAT *> h_out_ptrs((size_t)B);
			std::vector<XFLOAT>   h_seeds((size_t)B);
			for (int b = 0; b < B; b++)
			{
				h_out_ptrs[b] = ~batch[b]->allWeights;
				h_seeds[b]    = batch[b]->seed;
			}
			d_out_ptrs = ptrFactory.make<XFLOAT *>((size_t)B);
			d_seeds    = ptrFactory.make<XFLOAT>((size_t)B);
			fine2d::uploadViaPinnedStage(d_out_ptrs, h_out_ptrs.data(), (size_t)B, st);
			fine2d::uploadViaPinnedStage(d_seeds, h_seeds.data(), (size_t)B, st);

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
		}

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
				if (use_desc_batch && kc > 1)
				{
					std::vector<Proj2DPitchedDesc> h_pdescs((size_t)kc);
					for (int ci = 0; ci < kc; ci++)
					{
						const int ic = key.activeClasses[(size_t)(c0 + ci)];
						h_pdescs[(size_t)ci].pk = AccProjectorKernel::makeKernel(
							accMLO->bundle->projectors[ic],
							(int)key.imgX, (int)key.imgY, 1, (int)key.imgX - 1);
					}
					AccPtr<Proj2DPitchedDesc> d_pdescs = ptrFactory.make<Proj2DPitchedDesc>((size_t)kc);
					fine2d::uploadViaPinnedStage(d_pdescs, h_pdescs.data(), (size_t)kc, st);
					const unsigned nblocks = (unsigned)((size_t)M_tile * (size_t)pBlocks);
					k_scatterProj2DPitched<<<nblocks, 128, 0, st>>>(
						~d_pdescs, batch[0]->sharedEulers, bc->idx, d_tproj, d_tq, kc, O, (int)Pk, pBlocks);
				}
				else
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
				if (use_desc_batch)
					combine_cc_2d_desc_kernel<<<combGrid, 256, 0, st>>>(
						d_X, d_R, d_descs, c0 * O, M_tile, T, B);
				else
					combine_cc_2d_batched_kernel<<<combGrid, 256, 0, st>>>(
						d_X, d_R, ~d_out_ptrs, c0 * O, M_tile, T, B);
			}
			else
			{
				if (use_desc_batch)
					combine_2d_desc_kernel<<<combGrid, 256, 0, st>>>(
						d_X, d_R, d_I, d_descs, c0 * O, M_tile, T, B, (int)Pk, d_u, tf);
				else
					combine_2d_batched_kernel<<<combGrid, 256, 0, st>>>(
						d_X, d_R, d_I, ~d_out_ptrs, ~d_seeds, c0 * O, M_tile, T, B, (int)Pk, d_u, tf);
				if (do_rescore)
				{
					HANDLE_ERROR(cudaMemsetAsync(d_cnt, 0, sizeof(unsigned int) * (size_t)B, st));
					if (use_desc_batch)
					{
						rescore_select_2d_desc_kernel<<<combGrid, 256, 0, st>>>(
							d_R, d_I, d_descs, c0 * O, M_tile, T, B, (int)Pk,
							tf ? window() : 0.0f, d_u, d_cnt, d_list, cap, tf);
						dim3 rGrid(64u, (unsigned)B);
						rescore_2d_desc_kernel<<<rGrid, 256, 0, st>>>(
							projPtr, bc->kmap, (int)Pk, d_imgt_all, d_fp_all,
							d_descs, c0 * O, M_tile, T, P, d_cnt, d_list, cap);
					}
					else
					{
						rescore_select_2d_batched_kernel<<<combGrid, 256, 0, st>>>(
							d_R, d_I, ~d_out_ptrs, ~d_seeds, c0 * O, M_tile, T, B, (int)Pk,
							tf ? window() : 0.0f, d_u, d_cnt, d_list, cap, tf);
						dim3 rGrid(64u, (unsigned)B);
						rescore_2d_batched_kernel<<<rGrid, 256, 0, st>>>(
							projPtr, bc->kmap, (int)Pk, d_imgt_all, d_fp_all,
							~d_out_ptrs, ~d_seeds, c0 * O, M_tile, T, P, d_cnt, d_list, cap);
					}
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

// Thread-local pinned host staging buffer for coalesced D10/D8 metadata H2D/D2H batch transfers.
struct PinnedBatchMeta2D
{
	int dev = -1;
	uint8_t *h_in = nullptr;
	uint8_t *h_out = nullptr;
	size_t cap_in = 0;
	size_t cap_out = 0;

	bool ensure(int cur_dev, size_t req_in, size_t req_out)
	{
		if (dev != cur_dev)
		{
			release();
			dev = cur_dev;
		}
		if (req_in > cap_in)
		{
			if (h_in) { cudaFreeHost(h_in); h_in = nullptr; cap_in = 0; }
			const size_t target = std::max<size_t>(req_in, 65536u);
			if (cudaHostAlloc((void **)&h_in, target, cudaHostAllocDefault) != cudaSuccess)
			{
				cudaGetLastError();
				return false;
			}
			cap_in = target;
		}
		if (req_out > cap_out)
		{
			if (h_out) { cudaFreeHost(h_out); h_out = nullptr; cap_out = 0; }
			const size_t target = std::max<size_t>(req_out, 65536u);
			if (cudaHostAlloc((void **)&h_out, target, cudaHostAllocDefault) != cudaSuccess)
			{
				cudaGetLastError();
				return false;
			}
			cap_out = target;
		}
		return (h_in != nullptr && h_out != nullptr);
	}

	void release()
	{
		int tmp = -1;
		cudaError_t err = cudaGetDevice(&tmp);
		if (err == cudaErrorCudartUnloading)
		{
			h_in = nullptr; h_out = nullptr; cap_in = cap_out = 0; dev = -1;
			return;
		}
		if (err != cudaSuccess) { cudaGetLastError(); tmp = -1; }
		if (h_in)  { cudaFreeHost(h_in);  h_in = nullptr; }
		if (h_out) { cudaFreeHost(h_out); h_out = nullptr; }
		cap_in = cap_out = 0;
		dev = -1;
	}

	~PinnedBatchMeta2D() { release(); }
};

inline PinnedBatchMeta2D &tlsBatchMeta()
{
	static thread_local PinnedBatchMeta2D s;
	return s;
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

	const bool coalesce_xfer = descBatchEnabled();
	const size_t h2d_meta_bytes     = off_min;
	const size_t d2h_pass1_bytes    = off_sub_tasks - off_min;
	const size_t d2h_sigmeta_bytes  = meta_bytes - off_sig_cnt;
	PinnedBatchMeta2D &pmeta = tlsBatchMeta();
	const bool have_pmeta = coalesce_xfer &&
		pmeta.ensure(cur_dev, h2d_meta_bytes, std::max(d2h_pass1_bytes, d2h_sigmeta_bytes));

	cudaError_t ce = cudaSuccess;
	if (have_pmeta)
	{
		// Coalesce 5 metadata H2D transfers into 1 pinned batch H2D transfer
		std::memcpy(pmeta.h_in + off_slices,     h_slices_ptr,     sizeof(d10cand::ClassSlice) * total_slices);
		std::memcpy(pmeta.h_in + off_slice_offs, h_slice_offs_ptr, sizeof(size_t) * total_slices);
		std::memcpy(pmeta.h_in + off_descs,      sc.h_d10_descs,   sizeof(e1::BatchedD10Desc) * (size_t)B);
		std::memcpy(pmeta.h_in + off_cand_offs,  sc.h_cand_offs,   sizeof(size_t) * (size_t)B);
		std::memcpy(pmeta.h_in + off_cand_caps,  sc.h_cand_caps,   sizeof(uint32_t) * (size_t)B);
		ce = cudaMemcpyAsync(mb + off_slices, pmeta.h_in, h2d_meta_bytes, cudaMemcpyHostToDevice, stream);
	}
	else
	{
		if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_slices,     h_slices_ptr,     sizeof(d10cand::ClassSlice) * total_slices, cudaMemcpyHostToDevice, stream);
		if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_slice_offs, h_slice_offs_ptr, sizeof(size_t) * total_slices,              cudaMemcpyHostToDevice, stream);
		if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_descs,      sc.h_d10_descs,   sizeof(e1::BatchedD10Desc) * (size_t)B,     cudaMemcpyHostToDevice, stream);
		if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_cand_offs,  sc.h_cand_offs,   sizeof(size_t) * (size_t)B,                 cudaMemcpyHostToDevice, stream);
		if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_cand_caps,  sc.h_cand_caps,   sizeof(uint32_t) * (size_t)B,               cudaMemcpyHostToDevice, stream);
	}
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
	if (have_pmeta)
	{
		// Coalesce 3 Pass-1 metadata D2H transfers into 1 pinned batch D2H transfer
		if (ce == cudaSuccess) ce = cudaMemcpyAsync(pmeta.h_out, mb + off_min, d2h_pass1_bytes, cudaMemcpyDeviceToHost, stream);
		if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
		if (ce != cudaSuccess) { cudaStreamSynchronize(stream); cudaGetLastError(); return; }
		std::memcpy(sc.h_min,      pmeta.h_out + (off_min - off_min),      sizeof(d10cand::D10MinState) * (size_t)B);
		std::memcpy(sc.h_cand_cnt, pmeta.h_out + (off_cand_cnt - off_min), sizeof(uint32_t) * (size_t)B);
		std::memcpy(sc.h_p1,       pmeta.h_out + (off_p1 - off_min),       sizeof(d8hist::D8Pass1Global) * (size_t)B);
	}
	else
	{
		if (ce == cudaSuccess) ce = cudaMemcpyAsync(sc.h_min,      d_min,      sizeof(d10cand::D10MinState) * (size_t)B,  cudaMemcpyDeviceToHost, stream);
		if (ce == cudaSuccess) ce = cudaMemcpyAsync(sc.h_cand_cnt, d_cand_cnt, sizeof(uint32_t) * (size_t)B,              cudaMemcpyDeviceToHost, stream);
		if (ce == cudaSuccess) ce = cudaMemcpyAsync(sc.h_p1,       d_p1,       sizeof(d8hist::D8Pass1Global) * (size_t)B, cudaMemcpyDeviceToHost, stream);
		if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
		if (ce != cudaSuccess) { cudaStreamSynchronize(stream); cudaGetLastError(); return; }
	}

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
	if (have_pmeta)
	{
		// Coalesce sig_cnt + best_pair D2H transfers into 1 pinned batch D2H transfer
		if (ce == cudaSuccess) ce = cudaMemcpyAsync(pmeta.h_out, mb + off_sig_cnt, d2h_sigmeta_bytes, cudaMemcpyDeviceToHost, stream);
		if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_sig_dst,   d_sig_out,        sizeof(d10cand::CandPair) * total_sig_cap, cudaMemcpyDeviceToHost, stream);
		if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
		if (ce != cudaSuccess) { cudaStreamSynchronize(stream); cudaGetLastError(); return; }
		std::memcpy(sc.h_sig_cnt,   pmeta.h_out,                                sizeof(uint32_t) * (size_t)B);
		std::memcpy(sc.h_best_pair, pmeta.h_out + (off_best_pair - off_sig_cnt), sizeof(d10cand::CandPair) * (size_t)B);
	}
	else
	{
		if (ce == cudaSuccess) ce = cudaMemcpyAsync(sc.h_sig_cnt,   d_sig_cnt,   sizeof(uint32_t) * (size_t)B,              cudaMemcpyDeviceToHost, stream);
		if (ce == cudaSuccess) ce = cudaMemcpyAsync(sc.h_best_pair, d_best_pair, sizeof(d10cand::CandPair) * (size_t)B,     cudaMemcpyDeviceToHost, stream);
		if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_sig_dst,      d_sig_out,   sizeof(d10cand::CandPair) * total_sig_cap, cudaMemcpyDeviceToHost, stream);
		if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
		if (ce != cudaSuccess) { cudaStreamSynchronize(stream); cudaGetLastError(); return; }
	}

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
	std::vector<size_t> n_ori_per_b((size_t)B, 0);
	std::vector<size_t> n_off_per_b((size_t)B, 0);

	// SPA-3: Share NOPRIOR orientation prior directly across all matching particles in the batch
	// (0 per-particle allocs / D2D copies) and coalesce all unique 2D offset priors into 1 H2D copy.
	const bool use_shared_priors = descBatchEnabled() && !e1Checking() && A2PriorCache::enabled() &&
	                               !(baseMLO->do_skip_align || baseMLO->do_skip_rotate) &&
	                               baseMLO->mymodel.orientational_prior_mode == NOPRIOR &&
	                               baseMLO->mymodel.nr_bodies == 1 && baseMLO->mymodel.ref_dim == 2 &&
	                               !baseMLO->do_helical_refine && !accMLO->shiftsIs3D;

	std::unique_ptr<e1::ScopedAlloc> d_off_blob;
	std::vector<std::unique_ptr<CoarsePriorHold>> shared_ori_holds;

	if (use_shared_priors)
	{
		cudaStream_t st = cudaStreamPerThread;
		struct OriKey2D
		{
			unsigned long k[6];
			bool operator==(const OriKey2D &o) const { return std::memcmp(k, o.k, sizeof(k)) == 0; }
		};
		struct OffKey2D
		{
			unsigned long icmin, icmax, itmin, itmax, ntr;
			double pix, ox, oy;
			bool operator==(const OffKey2D &o) const
			{
				return icmin == o.icmin && icmax == o.icmax && itmin == o.itmin && itmax == o.itmax &&
				       ntr == o.ntr && pix == o.pix && ox == o.ox && oy == o.oy;
			}
		};

		std::vector<int> elig_b;
		std::vector<OriKey2D> uniq_ori;
		std::vector<int> b_to_ori((size_t)B, -1);
		std::vector<OffKey2D> uniq_off;
		std::vector<int> b_to_off((size_t)B, -1);

		for (int b = 0; b < B; b++)
		{
			Member2D &m = *M[(size_t)b];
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
			elig_b.push_back(b);

			OriKey2D ok{{m.sp.iclass_min, m.sp.iclass_max, m.sp.idir_min, m.sp.idir_max, m.sp.ipsi_min, m.sp.ipsi_max}};
			int os = -1;
			for (size_t u = 0; u < uniq_ori.size(); u++)
				if (uniq_ori[u] == ok) { os = (int)u; break; }
			if (os < 0) { os = (int)uniq_ori.size(); uniq_ori.push_back(ok); }
			b_to_ori[(size_t)b] = os;

			const RFLOAT my_pix = baseMLO->mydata.getImagePixelSize(m.op.part_id);
			OffKey2D fk{m.sp.iclass_min, m.sp.iclass_max, m.sp.itrans_min, m.sp.itrans_max, m.sp.nr_trans,
			            (double)my_pix, (double)XX(m.op.old_offset), (double)YY(m.op.old_offset)};
			int fs = -1;
			for (size_t u = 0; u < uniq_off.size(); u++)
				if (uniq_off[u] == fk) { fs = (int)u; break; }
			if (fs < 0) { fs = (int)uniq_off.size(); uniq_off.push_back(fk); }
			b_to_off[(size_t)b] = fs;
		}

		// 1. Build/reuse shared NOPRIOR orientation priors (1 per unique key; 0 allocs/D2D when single key hits priorCache)
		std::vector<const XFLOAT *> ori_ptrs(uniq_ori.size(), nullptr);
		std::vector<const bool *>   ori_zptrs(uniq_ori.size(), nullptr);
		std::vector<size_t>         ori_sizes(uniq_ori.size(), 0);

		if (uniq_ori.size() == 1u && !elig_b.empty())
		{
			Member2D &m0 = *M[(size_t)elig_b[0]];
			const SamplingParameters &sp = m0.sp;
			const size_t n_ori = (size_t)(sp.iclass_max - sp.iclass_min + 1) * (size_t)sp.nr_dir * (size_t)sp.nr_psi;
			A2PriorCache &pc = accMLO->priorCache;
			const size_t ndir = sp.idir_max - sp.idir_min + 1;
			bool same = pc.valid && pc.device == accMLO->device_id &&
			            std::memcmp(uniq_ori[0].k, pc.key, sizeof(uniq_ori[0].k)) == 0 && pc.n == n_ori &&
			            pc.pdfdir.size() == (sp.iclass_max - sp.iclass_min + 1) * ndir;
			for (unsigned long c = sp.iclass_min; same && c <= sp.iclass_max; c++)
			{
				const size_t base_d = (c - sp.iclass_min) * ndir;
				for (size_t d = 0; d < ndir; d++)
				{
					if (pc.pdfdir[base_d + d] != (double)DIRECT_MULTIDIM_ELEM(baseMLO->mymodel.pdf_direction[c], sp.idir_min + d))
					{
						same = false;
						break;
					}
				}
			}
			if (!same)
			{
				AccPtr<RFLOAT> pdfs = ptrFactory.make<RFLOAT>(n_ori);
				AccPtr<XFLOAT> tmp_o = ptrFactory.make<XFLOAT>(n_ori);
				AccPtr<bool>   tmp_z = ptrFactory.make<bool>(n_ori);
				pdfs.allAlloc(); tmp_o.accAlloc(); tmp_z.accAlloc();
				for (unsigned long ic = sp.iclass_min; ic <= sp.iclass_max; ic++)
					for (unsigned long id = sp.idir_min, ioc = (ic - sp.iclass_min) * sp.nr_dir * sp.nr_psi; id <= sp.idir_max; id++)
						for (unsigned long ip = sp.ipsi_min; ip <= sp.ipsi_max; ip++, ioc++)
							pdfs[ioc] = DIRECT_MULTIDIM_ELEM(baseMLO->mymodel.pdf_direction[ic], id);
				pdfs.cpToDevice();
				AccUtilities::initOrientations(pdfs, tmp_o, tmp_z);
				if (n_ori > pc.cap || pc.device != accMLO->device_id)
				{
					pc.release();
					HANDLE_ERROR(cudaMalloc((void **)&pc.d_orient, n_ori * sizeof(float)));
					HANDLE_ERROR(cudaMalloc((void **)&pc.d_zeros,  n_ori * sizeof(bool)));
					pc.cap = n_ori;
					pc.device = accMLO->device_id;
				}
				HANDLE_ERROR(cudaMemcpyAsync(pc.d_orient, ~tmp_o, n_ori * sizeof(float), cudaMemcpyDeviceToDevice, st));
				HANDLE_ERROR(cudaMemcpyAsync(pc.d_zeros,  ~tmp_z, n_ori * sizeof(bool),  cudaMemcpyDeviceToDevice, st));
				std::memcpy(pc.key, uniq_ori[0].k, sizeof(pc.key));
				pc.n = n_ori;
				pc.pdfdir.resize((sp.iclass_max - sp.iclass_min + 1) * ndir);
				for (unsigned long c = sp.iclass_min; c <= sp.iclass_max; c++)
				{
					const size_t base_d = (c - sp.iclass_min) * ndir;
					for (size_t d = 0; d < ndir; d++)
						pc.pdfdir[base_d + d] = (double)DIRECT_MULTIDIM_ELEM(baseMLO->mymodel.pdf_direction[c], sp.idir_min + d);
				}
				pc.valid = true;
				pc.builds++;
			}
			else
			{
				pc.hits += (unsigned long long)elig_b.size();
				totals().prior_hits += (unsigned long long)elig_b.size();
			}
			ori_ptrs[0]  = pc.d_orient;
			ori_zptrs[0] = pc.d_zeros;
			ori_sizes[0] = n_ori;
		}
		else
		{
			shared_ori_holds.reserve(uniq_ori.size());
			for (size_t u = 0; u < uniq_ori.size(); u++)
			{
				int rep_b = -1;
				for (int b : elig_b)
					if (b_to_ori[(size_t)b] == (int)u) { rep_b = b; break; }
				const SamplingParameters &sp = M[(size_t)rep_b]->sp;
				const size_t n_ori = (size_t)(sp.iclass_max - sp.iclass_min + 1) * (size_t)sp.nr_dir * (size_t)sp.nr_psi;
				shared_ori_holds.emplace_back(new CoarsePriorHold(ptrFactory));
				CoarsePriorHold &sh = *shared_ori_holds.back();
				sh.pdf_ori = ptrFactory.make<XFLOAT>(n_ori);
				sh.pdf_ori_z = ptrFactory.make<bool>(n_ori);
				sh.pdf_ori.accAlloc();
				sh.pdf_ori_z.accAlloc();
				AccPtr<RFLOAT> pdfs = ptrFactory.make<RFLOAT>(n_ori);
				pdfs.allAlloc();
				for (unsigned long ic = sp.iclass_min; ic <= sp.iclass_max; ic++)
					for (unsigned long id = sp.idir_min, ioc = (ic - sp.iclass_min) * sp.nr_dir * sp.nr_psi; id <= sp.idir_max; id++)
						for (unsigned long ip = sp.ipsi_min; ip <= sp.ipsi_max; ip++, ioc++)
							pdfs[ioc] = DIRECT_MULTIDIM_ELEM(baseMLO->mymodel.pdf_direction[ic], id);
				pdfs.cpToDevice();
				AccUtilities::initOrientations(pdfs, sh.pdf_ori, sh.pdf_ori_z);
				ori_ptrs[u]  = ~sh.pdf_ori;
				ori_zptrs[u] = ~sh.pdf_ori_z;
				ori_sizes[u] = n_ori;
			}
		}

		// 2. Pack all unique 2D offset priors into 1 contiguous host+device blob -> 1 coalesced pinned H2D upload
		RFLOAT sig2_x, sig2_y;
		if (baseMLO->offset_range_x > 0.)
		{
			sig2_x = (baseMLO->offset_range_x * baseMLO->offset_range_x) / 9.;
			sig2_y = (baseMLO->offset_range_y * baseMLO->offset_range_y) / 9.;
		}
		else
		{
			sig2_x = sig2_y = baseMLO->mymodel.sigma2_offset;
		}
		std::vector<size_t> off_val_byte(uniq_off.size(), 0);
		std::vector<size_t> off_z_byte(uniq_off.size(), 0);
		std::vector<size_t> off_counts(uniq_off.size(), 0);
		size_t total_off_bytes = 0;
		for (size_t u = 0; u < uniq_off.size(); u++)
		{
			const size_t n_off = (size_t)(uniq_off[u].icmax - uniq_off[u].icmin + 1) * (size_t)uniq_off[u].ntr;
			off_counts[u] = n_off;
			off_val_byte[u] = total_off_bytes;
			total_off_bytes += e1::align16(n_off * sizeof(XFLOAT));
			off_z_byte[u] = total_off_bytes;
			total_off_bytes += e1::align16(n_off * sizeof(bool));
		}

		bool off_ok = (total_off_bytes == 0);
		if (total_off_bytes > 0)
		{
			std::vector<uint8_t> h_off_blob(total_off_bytes, 0u);
			for (size_t u = 0; u < uniq_off.size(); u++)
			{
				const OffKey2D &fk = uniq_off[u];
				XFLOAT *dst_v = reinterpret_cast<XFLOAT *>(h_off_blob.data() + off_val_byte[u]);
				bool   *dst_z = reinterpret_cast<bool   *>(h_off_blob.data() + off_z_byte[u]);
				const RFLOAT pix2 = (RFLOAT)(fk.pix * fk.pix);
				for (unsigned long ic = fk.icmin; ic <= fk.icmax; ic++)
				{
					const RFLOAT px = XX(baseMLO->mymodel.prior_offset_class[ic]);
					const RFLOAT py = YY(baseMLO->mymodel.prior_offset_class[ic]);
					const size_t row_base = (size_t)(ic - fk.icmin) * (size_t)fk.ntr;
					for (unsigned long it = fk.itmin; it <= fk.itmax; it++)
					{
						const RFLOAT ox = (RFLOAT)fk.ox + baseMLO->sampling.translations_x[it];
						const RFLOAT oy = (RFLOAT)fk.oy + baseMLO->sampling.translations_y[it];
						double tdiff2 = (double)((ox - px) * (ox - px) / (-2. * sig2_x) +
						                         (oy - py) * (oy - py) / (-2. * sig2_y)) * (double)pix2;
						double pdf = 0., pdf_zeros = 0.;
						if (sig2_x < 0.0001)
						{
							pdf_zeros = tdiff2 > 0.;
							pdf = pdf_zeros ? 0. : 1.;
						}
						else
						{
							pdf_zeros = false;
							pdf = tdiff2;
						}
						dst_z[row_base + it] = (bool)pdf_zeros;
						dst_v[row_base + it] = (XFLOAT)pdf;
					}
				}
			}

			d_off_blob.reset(new e1::ScopedAlloc((CudaCustomAllocator *)accMLO->getAllocator(), total_off_bytes, st));
			if (d_off_blob && d_off_blob->valid())
			{
				if (!fine2d::tlsPinnedStage().upload(d_off_blob->ptr(), h_off_blob.data(), total_off_bytes, st))
					HANDLE_ERROR(cudaMemcpyAsync(d_off_blob->ptr(), h_off_blob.data(), total_off_bytes, cudaMemcpyHostToDevice, st));
				off_ok = true;
			}
		}

		if (off_ok)
		{
			for (int b : elig_b)
			{
				Member2D &m = *M[(size_t)b];
				e1::BatchedCoarseInput &in = c_in[(size_t)b];
				const int os = b_to_ori[(size_t)b];
				const int fs = b_to_off[(size_t)b];
				in.nr_dir         = (size_t)m.sp.nr_dir;
				in.nr_psi         = (size_t)m.sp.nr_psi;
				in.nr_trans       = (size_t)m.sp.nr_trans;
				in.iclass_min     = (uint32_t)m.sp.iclass_min;
				in.d_pdf_ori      = ori_ptrs[(size_t)os];
				in.d_pdf_ori_zero = ori_zptrs[(size_t)os];
				in.d_pdf_off      = d_off_blob ? reinterpret_cast<const XFLOAT *>(d_off_blob->ptr() + off_val_byte[(size_t)fs]) : nullptr;
				in.d_pdf_off_zero = d_off_blob ? reinterpret_cast<const bool   *>(d_off_blob->ptr() + off_z_byte[(size_t)fs]) : nullptr;
				n_ori_per_b[(size_t)b] = ori_sizes[(size_t)os];
				n_off_per_b[(size_t)b] = off_counts[(size_t)fs];
			}

			// RELION_A2_2D_DESC_BATCH=2: verify shared NOPRIOR & coalesced offset priors bit-for-bit vs d10BuildCoarsePriors
			if (descBatchChecking() && !elig_b.empty())
			{
				static std::atomic<int> prior_chk_cnt{0};
				if (prior_chk_cnt.fetch_add(1) < 16)
				{
					const int b0 = elig_b[0];
					Member2D &m0 = *M[(size_t)b0];
					AccPtr<XFLOAT> ref_po, ref_pf;
					AccPtr<bool>   ref_poz, ref_pfz;
					d10BuildCoarsePriors(m0.op, m0.sp, baseMLO, accMLO, ptrFactory, ref_po, ref_poz, ref_pf, ref_pfz);
					const size_t no = n_ori_per_b[(size_t)b0];
					const size_t nf = n_off_per_b[(size_t)b0];
					std::vector<XFLOAT> g_po(no), r_po(no), g_pf(nf), r_pf(nf);
					std::vector<uint8_t> g_poz(no), r_poz(no), g_pfz(nf), r_pfz(nf);
					HANDLE_ERROR(cudaMemcpyAsync(g_po.data(),  c_in[(size_t)b0].d_pdf_ori,      no * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
					HANDLE_ERROR(cudaMemcpyAsync(r_po.data(),  ~ref_po,                         no * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
					HANDLE_ERROR(cudaMemcpyAsync(g_poz.data(), c_in[(size_t)b0].d_pdf_ori_zero, no * sizeof(bool),   cudaMemcpyDeviceToHost, st));
					HANDLE_ERROR(cudaMemcpyAsync(r_poz.data(), ~ref_poz,                        no * sizeof(bool),   cudaMemcpyDeviceToHost, st));
					HANDLE_ERROR(cudaMemcpyAsync(g_pf.data(),  c_in[(size_t)b0].d_pdf_off,      nf * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
					HANDLE_ERROR(cudaMemcpyAsync(r_pf.data(),  ~ref_pf,                         nf * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
					HANDLE_ERROR(cudaMemcpyAsync(g_pfz.data(), c_in[(size_t)b0].d_pdf_off_zero, nf * sizeof(bool),   cudaMemcpyDeviceToHost, st));
					HANDLE_ERROR(cudaMemcpyAsync(r_pfz.data(), ~ref_pfz,                        nf * sizeof(bool),   cudaMemcpyDeviceToHost, st));
					HANDLE_ERROR(cudaStreamSynchronize(st));

					if (g_poz != r_poz || g_pfz != r_pfz)
					{
						totals().desc_mismatches++;
						REPORT_ERROR("RELION_A2_2D_DESC_BATCH=2 shared prior zero-mask mismatch vs d10BuildCoarsePriors");
					}
					for (size_t i = 0; i < no; i++)
					{
						if (!std::isfinite(g_po[i]) || !std::isfinite(r_po[i]) ||
						    std::fabs((double)g_po[i] - (double)r_po[i]) / std::max(1.0, std::fabs((double)r_po[i])) > 1e-6)
						{
							totals().desc_mismatches++;
							REPORT_ERROR("RELION_A2_2D_DESC_BATCH=2 shared orientation prior mismatch vs d10BuildCoarsePriors");
						}
					}
					for (size_t i = 0; i < nf; i++)
					{
						if (!std::isfinite(g_pf[i]) || !std::isfinite(r_pf[i]) ||
						    std::fabs((double)g_pf[i] - (double)r_pf[i]) / std::max(1.0, std::fabs((double)r_pf[i])) > 1e-6)
						{
							totals().desc_mismatches++;
							REPORT_ERROR("RELION_A2_2D_DESC_BATCH=2 coalesced offset prior mismatch vs d10BuildCoarsePriors");
						}
					}
					totals().desc_checked++;
				}
			}
		}
		else
		{
			// Fallback to per-particle prior build if offset blob allocation failed
			for (int b : elig_b)
				c_in[(size_t)b] = e1::BatchedCoarseInput();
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
				n_ori_per_b[(size_t)b] = ph.pdf_ori.getSize();
				n_off_per_b[(size_t)b] = ph.pdf_off.getSize();
			}
		}
	}
	else
	{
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
			n_ori_per_b[(size_t)b] = ph.pdf_ori.getSize();
			n_off_per_b[(size_t)b] = ph.pdf_off.getSize();
		}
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
			const e1::BatchedCoarseInput &cin = c_in[(size_t)b];
			const size_t n_aw = m.allWeights_size;
			const size_t n_ori_tot = n_ori_per_b[(size_t)b];
			const size_t n_off_tot = n_off_per_b[(size_t)b];
			std::vector<XFLOAT> h_aw(n_aw), h_po(n_ori_tot), h_pf(n_off_tot);
			std::vector<uint8_t> h_poz(n_ori_tot), h_pfz(n_off_tot);
			cudaStream_t st = cudaStreamPerThread;
			HANDLE_ERROR(cudaMemcpyAsync(h_aw.data(), ~m.allWeights, n_aw * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
			HANDLE_ERROR(cudaMemcpyAsync(h_po.data(), cin.d_pdf_ori, n_ori_tot * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
			HANDLE_ERROR(cudaMemcpyAsync(h_pf.data(), cin.d_pdf_off, n_off_tot * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
			HANDLE_ERROR(cudaMemcpyAsync(h_poz.data(), cin.d_pdf_ori_zero, n_ori_tot * sizeof(bool), cudaMemcpyDeviceToHost, st));
			HANDLE_ERROR(cudaMemcpyAsync(h_pfz.data(), cin.d_pdf_off_zero, n_off_tot * sizeof(bool), cudaMemcpyDeviceToHost, st));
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
	shared_ori_holds.clear();
	d_off_blob.reset();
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
	a2_2d::invalidateSharedProjForBundle(this);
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
