// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef CUDA_DIFF2_COARSE_TILED_CUH_
#define CUDA_DIFF2_COARSE_TILED_CUH_
/*
 * Register-tiled replacement for cuda_kernel_diff2_coarse (REF3D && !DATA3D, i.e. 3D reference, 2D data).
 *
 * Selected at run time with the environment variable RELION_D2C_IMPL:
 *   0 = original kernel (cuda_kernel_diff2_coarse)
 *   1 = tiled, direct form      sum_p (s_p*ref - s_p*img_t)^2 ,           s_p = sqrt(corr_p/2)   (4 FP32 instr / (o,t,p))
 *   2 = tiled, expanded form    sum_p c_p/2|ref|^2 + c_p/2|img_t|^2 - c_p Re(ref conj img_t)   (2 FP32 instr / (o,t,p))
 * Default: D2C_IMPL_DEFAULT (below).
 * RELION_D2C_CFG=<n>    force tile configuration n (see launch()), for tuning.
 * RELION_D2C_KSPLIT=<n> force the number of pixel splits (split-K), for tuning.
 * RELION_D2C_CHECK=1    also run the original kernel on a copy and report diff2 deviations at exit (slow, debug).
 *
 * Per particle-image and class, a preparation kernel computes the T translated, weighted particle images once
 * (accurate sincosf, same arithmetic as translatePixel) into a scratch buffer, instead of every block recomputing
 * sincosf for every (pixel, translation). The main kernel then tiles (orientations x translations) per thread:
 * each projected reference value and each translated image value loaded from shared memory is reused RT resp. RO
 * times from registers. Orientation tail is handled in the same launch (bounds checks), pixels are split over
 * gridDim.y (split-K) so that small local searches still fill the GPU; partial sums are atomically added to
 * g_diff2s (which, as for the original kernel, is pre-initialised by the caller).
 */
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdio>
#include <mutex>
#include <atomic>
#include <vector>
#include <cmath>
#include "src/acc/acc_projector.h"
#include "src/acc/acc_projectorkernel_impl.h"
#include "src/acc/cuda/architecture_policy.h"
#include "src/acc/cuda/cuda_settings.h"
#include "src/acc/settings.h"
#include "src/error.h"

#ifndef D2C_R2_VARIANT
#define D2C_R2_VARIANT 1
#endif
#ifndef D2C_IMPL_DEFAULT
#define D2C_IMPL_DEFAULT 1
#endif

namespace d2c_tiled {

inline int envInt(const char *name, int dflt)
{
	const char *s = getenv(name);
	return (s && *s) ? atoi(s) : dflt;
}
inline int impl()      { static const int v = envInt("RELION_D2C_IMPL", D2C_IMPL_DEFAULT); return v; }
inline int forcedCfg() { static const int v = envInt("RELION_D2C_CFG", -1); return v; }
inline int forcedKsplit() { static const int v = envInt("RELION_D2C_KSPLIT", 0); return v; }
inline int checkMode() { static const int v = envInt("RELION_D2C_CHECK", 0); return v; }
inline int dbgMode() { static const int v = envInt("RELION_D2C_DBG", 0); return v; }   // tuning only: 1 = skip projection, 2 = skip FMA loop
// B2-1: Wide-T direct-form specialization for T in (21, 64]:
//   0 = off (legacy cfg=50), 1 = on (default), 2 = live self-check vs cfg=50 (max_rel <= 5e-5)
inline int wideTMode() { static const int v = envInt("RELION_D2C_WIDET", 1); return v; }
inline int wideTForcedCfg() { static const int v = envInt("RELION_D2C_WIDET_CFG", -1); return v; }

// Scratch layout (in XFLOATs): [ img_t : float2[P][T] ][ pxy : float2[P] (x, y as exact floats) ][ fp : P ][ Bt : T ]
// pxy follows img_t (2*T*P floats, always even) so it is 8-byte aligned for any P. A3: float coordinates remove the
// per-projection int16 unpack + I2F (XU pipe) chain that the v3 kernel stalled on; x, y are small integers, so
// float(x) is exact and every projection is bitwise identical.
// Per-class scratch stride, rounded up to 4 floats (16 B): callers place one slice per active class back to back, and every
// slice starts with float2 arrays (img_t, pxy). An odd stride (odd T with even P) misaligned the 2nd class's float2 slice (I57).
inline size_t scratchFloats(size_t T, size_t P) { return (2*T*P + 3*P + T + 8 + 3) & ~(size_t)3; }

/*
 * Preparation: img_t[p][t] = f_img(p) * translate(img_p, t)
 *   direct   (EXPANDED=false): f_img = sqrt(c/2), fp[p] = sqrt(c/2)  (ref is scaled by fp at projection time)
 *   expanded (EXPANDED=true ): f_img = c,         fp[p] = c/2,  Bt[t] = sum_p c/2 |translate(img_p,t)|^2
 */
template<bool EXPANDED>
__global__ void __launch_bounds__(128) prep_kernel(
		const XFLOAT *__restrict__ trans_x,
		const XFLOAT *__restrict__ trans_y,
		const XFLOAT *__restrict__ g_real,
		const XFLOAT *__restrict__ g_imag,
		const XFLOAT *__restrict__ g_corr,
		float2 *__restrict__ img_t,
		XFLOAT *__restrict__ fp,
		XFLOAT *__restrict__ Bt,
		float2 *__restrict__ pxy,
		int T, int P, int imgX, int imgY, int maxR,
		const unsigned *__restrict__ act)   // I93-P1: P active pixels act[0..P) (packed outputs), or nullptr = all
{
	int p = blockIdx.x * blockDim.x + threadIdx.x;
	bool valid = p < P;
	int x = 0, y = 0;
	XFLOAT re = 0.f, im = 0.f, c2 = 0.f, f = 0.f;
	if (valid)
	{
		const int ps = act ? (int)act[p] : p;   // source pixel; outputs stay at slot p
		x = ps % imgX;
		y = ps / imgX;
		if (y > maxR)
			y -= imgY;
		re = g_real[ps];
		im = g_imag[ps];
		c2 = g_corr[ps] / 2;
		f = EXPANDED ? g_corr[ps] : sqrtf(c2);
		fp[p] = EXPANDED ? c2 : f;
		pxy[p] = make_float2((XFLOAT)x, (XFLOAT)y);
	}
	for (int t = 0; t < T; t++)
	{
		XFLOAT tr = 0.f, ti = 0.f;
		if (valid)
		{
			XFLOAT s, c;
			sincosf(x * trans_x[t] + y * trans_y[t], &s, &c);   // identical to translatePixel()
			tr = c * re - s * im;
			ti = c * im + s * re;
			img_t[(size_t)p * T + t] = make_float2(tr * f, ti * f);
		}
		if (EXPANDED)
		{
			XFLOAT b = c2 * (tr * tr + ti * ti);
			for (int off = 16; off > 0; off >>= 1)
				b += __shfl_down_sync(0xffffffff, b, off);
			if ((threadIdx.x & 31) == 0)
				atomicAdd(&Bt[t], b);
		}
	}
}

/*
 * B2-1: Coalesced direct-form (EXPANDED=false) preparation kernel.
 * Preserves the exact [p * T + t] layout and bitwise-identical FP32 arithmetic (0 ULP vs prep_kernel<false>),
 * so all callers including A2/E2 GEMM, legacy v1/v2/v3, and wide-T share the same scratch layout without
 * increasing scratchFloats(T, P). Each 128-thread CTA loads BP=32 pixels coalesced into shared memory, then
 * writes all BP*T translated pixels linearly in contiguous [p0*T + idx] order (100% coalesced 256B stores).
 */
static __global__ void __launch_bounds__(128) prep_kernel_coalesced(
		const XFLOAT *__restrict__ trans_x,
		const XFLOAT *__restrict__ trans_y,
		const XFLOAT *__restrict__ g_real,
		const XFLOAT *__restrict__ g_imag,
		const XFLOAT *__restrict__ g_corr,
		float2 *__restrict__ img_t,
		XFLOAT *__restrict__ fp,
		float2 *__restrict__ pxy,
		int T, int P, int imgX, int imgY, int maxR,
		const unsigned *__restrict__ act)
{
	constexpr int BP = 32;
	constexpr int NT = 128;
	__shared__ int s_x[BP], s_y[BP];
	__shared__ XFLOAT s_re[BP], s_im[BP], s_f[BP];
	__shared__ XFLOAT s_tx[128], s_ty[128];

	const int tid = threadIdx.x;
	const int p0 = blockIdx.x * BP;
	const int n_p = min(BP, P - p0);
	if (n_p <= 0)
		return;

	if (tid < n_p)
	{
		const int p = p0 + tid;
		const int ps = act ? (int)act[p] : p;
		int x = ps % imgX;
		int y = ps / imgX;
		if (y > maxR)
			y -= imgY;
		const XFLOAT re = g_real[ps];
		const XFLOAT im = g_imag[ps];
		const XFLOAT c2 = g_corr[ps] / 2;
		const XFLOAT f = sqrtf(c2);
		fp[p] = f;
		pxy[p] = make_float2((XFLOAT)x, (XFLOAT)y);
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
	if (tid >= n_out)
		return;

	const int dpl = NT / T;
	const int dt = NT - dpl * T;
	int pl = tid / T;
	int t = tid - pl * T;
	const size_t base = (size_t)p0 * (size_t)T;
	for (int idx = tid; idx < n_out; idx += NT)
	{
		const XFLOAT tx = (T <= 128) ? s_tx[t] : trans_x[t];
		const XFLOAT ty = (T <= 128) ? s_ty[t] : trans_y[t];
		const XFLOAT arg = __fmaf_rn((XFLOAT)s_x[pl], tx, __fmul_rn((XFLOAT)s_y[pl], ty));
		XFLOAT s, c;
		sincosf(arg, &s, &c);   // bitwise identical (0-ULP) to translatePixel() / prep_kernel<false>
		const XFLOAT re = s_re[pl];
		const XFLOAT im = s_im[pl];
		const XFLOAT f = s_f[pl];
		const XFLOAT tr = __fmaf_rn(c, re, -__fmul_rn(s, im));
		const XFLOAT ti = __fmaf_rn(c, im,  __fmul_rn(s, re));
		img_t[base + (size_t)idx] = make_float2(__fmul_rn(tr, f), __fmul_rn(ti, f));
		pl += dpl;
		t += dt;
		if (t >= T)
		{
			t -= T;
			pl++;
		}
	}
}


/*
 * Same arithmetic as AccProjectorKernel::project3Dmodel(x,y,e0,e1,e3,e4,e6,e7) (texture path), but branch-free:
 * the Hermitian-conjugate case is handled with a sign factor instead of an if/else, so a warp issues 2 instead of
 * 4 (predicated) texture instructions per projection. Results are bitwise identical (negation is exact).
 */
// A3: deferred form. Returns the raw texture value and the Hermitian sign without consuming the fetch, so a
// software-pipelined caller can apply imag = sg * raw.y after independent work (the v3 kernel stalled ~30% of its
// samples on that multiply issued right behind the TEX). real = raw.x, imag = sg * raw.y is exactly what
// project3D_bf computes: outside the radius raw = (0, 0) and sg = 1, giving +0 for both.
__device__ __forceinline__ void project3D_bf_deferred(const AccProjectorKernel &pk, XFLOAT fx, XFLOAT fy,
		XFLOAT e0, XFLOAT e1, XFLOAT e3, XFLOAT e4, XFLOAT e6, XFLOAT e7, float2 &raw, XFLOAT &sg)
{
	raw = make_float2((XFLOAT)0, (XFLOAT)0);
	sg = (XFLOAT)1;
#ifdef PROJECTOR_NO_TEXTURES
	pk.project3Dmodel((int)fx, (int)fy, e0, e1, e3, e4, e6, e7, raw.x, raw.y);
#else
	// explicit rounding/contraction (instead of leaving FMA contraction to the compiler, which may choose
	// differently per kernel): r2 is truncated to int and texture weights are quantised, so 1-ulp coordinate
	// differences can change results; this order reproduces the original kernel's SASS.
	// fx, fy are integer-valued pixel coordinates (exact in XFLOAT).
	XFLOAT xp = __fmul_rn(__fmaf_rn(e0, fx, __fmul_rn(e1, fy)), pk.padding_factor);
	XFLOAT yp = __fmul_rn(__fmaf_rn(e3, fx, __fmul_rn(e4, fy)), pk.padding_factor);
	XFLOAT zp = __fmul_rn(__fmaf_rn(e6, fx, __fmul_rn(e7, fy)), pk.padding_factor);
	int r2 = D2C_R2_VARIANT ? (int)__fmaf_rn(zp, zp, __fmaf_rn(xp, xp, __fmul_rn(yp, yp)))
	                        : (int)__fmaf_rn(zp, zp, __fmaf_rn(yp, yp, __fmul_rn(xp, xp)));
	if (r2 <= pk.maxR2_padded)
	{
		XFLOAT sgn = (xp < 0) ? (XFLOAT)-1 : (XFLOAT)1;
		xp *= sgn;
		yp *= sgn;
		zp *= sgn;
		yp -= pk.mdlInitY;
		zp -= pk.mdlInitZ;
		sg = sgn;
#ifdef RELION_CUDA_FLOAT2_TEX
		raw = tex3D<float2>(pk.mdlComplex, xp + (XFLOAT)0.5, yp + (XFLOAT)0.5, zp + (XFLOAT)0.5);
#else
		raw.x = tex3D<XFLOAT>(pk.mdlReal, xp + (XFLOAT)0.5, yp + (XFLOAT)0.5, zp + (XFLOAT)0.5);
		raw.y = tex3D<XFLOAT>(pk.mdlImag, xp + (XFLOAT)0.5, yp + (XFLOAT)0.5, zp + (XFLOAT)0.5);
#endif
	}
#endif
}

__device__ __forceinline__ void project3D_bf(const AccProjectorKernel &pk, XFLOAT fx, XFLOAT fy,
		XFLOAT e0, XFLOAT e1, XFLOAT e3, XFLOAT e4, XFLOAT e6, XFLOAT e7, XFLOAT &real, XFLOAT &imag)
{
	float2 raw; XFLOAT sg;
	project3D_bf_deferred(pk, fx, fy, e0, e1, e3, e4, e6, e7, raw, sg);
	real = raw.x;
	imag = sg * raw.y;
}

__device__ __forceinline__ void project3D_bf(const AccProjectorKernel &pk, int x, int y,
		XFLOAT e0, XFLOAT e1, XFLOAT e3, XFLOAT e4, XFLOAT e6, XFLOAT e7, XFLOAT &real, XFLOAT &imag)
{
	project3D_bf(pk, (XFLOAT)x, (XFLOAT)y, e0, e1, e3, e4, e6, e7, real, imag);
}

/*
 * Main kernel. Block tile: OB = TO*RO orientations x TB = TT*RT translations. G groups of TO*TT threads; each
 * thread holds a RO x RT register tile; group g processes pixel sub-chunk g of every super-chunk of G*PC pixels
 * (in-block split-K, so that a block covers few orientations -> small texture working set) and the group partial
 * sums are reduced in shared memory at the end. Pixel range additionally split over gridDim.y.
 */
template<int RO, int RT, int TO, int TT, int PC, int G, bool EXPANDED>
__global__ void __launch_bounds__(TO*TT*G) diff2_coarse_tiled_kernel(
		const XFLOAT *__restrict__ g_eulers,
		const float2 *__restrict__ img_t,
		const XFLOAT *__restrict__ fp,
		const XFLOAT *__restrict__ Bt,
		AccProjectorKernel projector,
		XFLOAT *__restrict__ g_diff2s,
		int O, int T, int P, int chunks_per_split, int dbg)
{
	constexpr int NT1 = TO * TT;
	constexpr int NT = NT1 * G;
	constexpr int OB = TO * RO;
	constexpr int TB = TT * RT;
	constexpr int SPC = PC * G;
	constexpr int OBP = OB + 4;  // padded row (float2) -> conflict-free projection stores; keeps 16-byte alignment
	static_assert(SPC % 8 == 0, "G*PC must be a multiple of 8");
	static_assert(OB % 4 == 0, "OB must be a multiple of 4");
	static_assert((OB * SPC) % 32 == 0, "OB*SPC must be a multiple of 32");
	constexpr int MAIN_BYTES = SPC * OBP * 8 + (EXPANDED ? SPC * OBP * 4 : 0) + SPC * TB * 8;
	constexpr int RED_BYTES = (G - 1) * NT1 * RO * RT * 4;
	constexpr int SMEM_BYTES = MAIN_BYTES > RED_BYTES ? MAIN_BYTES : RED_BYTES;

	__shared__ XFLOAT s_e[OB * 6];
	__shared__ __align__(16) unsigned char s_raw[SMEM_BYTES];
	float2 *s_ref = reinterpret_cast<float2 *>(s_raw);
	float2 *s_img = reinterpret_cast<float2 *>(s_raw + SPC * OBP * 8);
	XFLOAT *s_w   = reinterpret_cast<XFLOAT *>(s_raw + SPC * OBP * 8 + SPC * TB * 8);
	XFLOAT *s_red = reinterpret_cast<XFLOAT *>(s_raw);

	const int tid = threadIdx.x;
	const int grp = tid / NT1;
	const int ltid = tid % NT1;
	const int tt = ltid % TT;
	const int to = ltid / TT;
	const bool swizzle_l2 = (dbg & 4) != 0;
	const int ob = swizzle_l2 ? (int)blockIdx.y : (int)blockIdx.x;
	const int pb = swizzle_l2 ? (int)blockIdx.z : (int)blockIdx.y;
	const int tb = swizzle_l2 ? (int)blockIdx.x : (int)blockIdx.z;
	const int o0 = ob * OB;
	const int t0 = tb * TB;

	for (int i = tid; i < OB * 6; i += NT)
	{
		int o = i / 6, k = i % 6;
		int kk = (k >> 1) * 3 + (k & 1);   // e0,e1,e3,e4,e6,e7
		s_e[i] = (o0 + o < O) ? g_eulers[(size_t)(o0 + o) * 9 + kk] : (XFLOAT)0;
	}

	XFLOAT acc[RO][RT];
	XFLOAT aw[RO];
#pragma unroll
	for (int k = 0; k < RO; k++)
	{
		aw[k] = 0.f;
#pragma unroll
		for (int j = 0; j < RT; j++)
			acc[k][j] = 0.f;
	}

	const int pbeg = pb * chunks_per_split * SPC;
	const int pend = min(P, pbeg + chunks_per_split * SPC);

	for (int pc = pbeg; pc < pend; pc += SPC)
	{
		__syncthreads();
		// --- project OB orientations x SPC pixels into shared memory (warp = 8 pixels x 4 orientations)
#pragma unroll 4
		for (int i = tid; i < OB * SPC; i += NT)
		{
			int wg = i >> 5, lane = i & 31;
			int pl = (wg % (SPC / 8)) * 8 + (lane & 7);
			int ol = (wg / (SPC / 8)) * 4 + (lane >> 3);
			int p = pc + pl;
			XFLOAT re = 0.f, im = 0.f, w = 0.f;
			if (p < pend && o0 + ol < O && !(dbg & 1))
			{
				int x = p % projector.imgX;
				int y = p / projector.imgX;
				if (y > projector.maxR)
					y -= projector.imgY;
				const XFLOAT *e = &s_e[ol * 6];
				project3D_bf(projector, x, y, e[0], e[1], e[2], e[3], e[4], e[5], re, im);
				XFLOAT f = fp[p];
				if (EXPANDED)
					w = f * (re * re + im * im);
				else
				{
					re *= f;
					im *= f;
				}
			}
			s_ref[pl * OBP + ol] = make_float2(re, im);
			if (EXPANDED)
				s_w[pl * OBP + ol] = w;
		}
		// --- translated images for this pixel super-chunk / translation tile
		for (int i = tid; i < SPC * TB; i += NT)
		{
			int pl = i / TB, tl = i % TB;
			int p = pc + pl, t = t0 + tl;
			s_img[i] = (p < pend && t < T) ? img_t[(size_t)p * T + t] : make_float2(0.f, 0.f);
		}
		__syncthreads();
		if (dbg & 2) continue;

#pragma unroll 2
		for (int pl = grp * PC; pl < grp * PC + PC; pl++)
		{
			float2 r[RO], m[RT];
			const float2 *rp = &s_ref[pl * OBP + to * RO];
			const float2 *mp = &s_img[pl * TB + tt * RT];
			if (RO % 2 == 0)
			{
#pragma unroll
				for (int k = 0; k < RO; k += 2)
				{
					float4 v = *reinterpret_cast<const float4 *>(rp + k);
					r[k] = make_float2(v.x, v.y);
					r[k + 1] = make_float2(v.z, v.w);
				}
			}
			else
			{
#pragma unroll
				for (int k = 0; k < RO; k++)
					r[k] = rp[k];
			}
			if (RT % 2 == 0 && TB % 2 == 0)
			{
#pragma unroll
				for (int j = 0; j < RT; j += 2)
				{
					float4 v = *reinterpret_cast<const float4 *>(mp + j);
					m[j] = make_float2(v.x, v.y);
					m[j + 1] = make_float2(v.z, v.w);
				}
			}
			else
			{
#pragma unroll
				for (int j = 0; j < RT; j++)
					m[j] = mp[j];
			}
			if (EXPANDED)
			{
#pragma unroll
				for (int k = 0; k < RO; k++)
					aw[k] += s_w[pl * OBP + to * RO + k];
			}
#pragma unroll
			for (int k = 0; k < RO; k++)
#pragma unroll
				for (int j = 0; j < RT; j++)
				{
					if (EXPANDED)
					{
						acc[k][j] = fmaf(r[k].x, m[j].x, acc[k][j]);
						acc[k][j] = fmaf(r[k].y, m[j].y, acc[k][j]);
					}
					else
					{
						XFLOAT dx = r[k].x - m[j].x;
						XFLOAT dy = r[k].y - m[j].y;
						acc[k][j] = fmaf(dx, dx, acc[k][j]);
						acc[k][j] = fmaf(dy, dy, acc[k][j]);
					}
				}
		}
	}

	// per-thread partial result (expanded: |ref|^2 term minus cross term)
#pragma unroll
	for (int k = 0; k < RO; k++)
#pragma unroll
		for (int j = 0; j < RT; j++)
			if (EXPANDED)
				acc[k][j] = aw[k] - acc[k][j];

	if (G > 1)
	{
		__syncthreads();
		if (grp > 0)
		{
#pragma unroll
			for (int k = 0; k < RO; k++)
#pragma unroll
				for (int j = 0; j < RT; j++)
					s_red[((grp - 1) * RO * RT + k * RT + j) * NT1 + ltid] = acc[k][j];
		}
		__syncthreads();
		if (grp > 0)
			return;
#pragma unroll
		for (int g = 1; g < G; g++)
#pragma unroll
			for (int k = 0; k < RO; k++)
#pragma unroll
				for (int j = 0; j < RT; j++)
					acc[k][j] += s_red[((g - 1) * RO * RT + k * RT + j) * NT1 + ltid];
	}

#pragma unroll
	for (int k = 0; k < RO; k++)
	{
		int o = o0 + to * RO + k;
#pragma unroll
		for (int j = 0; j < RT; j++)
		{
			int t = t0 + tt * RT + j;
			if (o < O && t < T)
			{
				XFLOAT v = acc[k][j];
				if (EXPANDED && pb == 0)
					v += Bt[t];
				atomicAdd(&g_diff2s[(size_t)o * T + t], v);
			}
		}
	}
}

/*
 * v3 (default): software-pipelined kernel with a static projection mapping. Same (orientation x translation)
 * register tiling and in-block pixel groups as diff2_coarse_tiled_kernel, plus:
 *  - every thread projects ONE fixed orientation (rotation coefficients kept in registers) for NPROJ fixed pixel
 *    offsets per super-chunk (8 consecutive pixels per 8 lanes); pixel coordinates come from a precomputed table
 *    (no integer division per projection);
 *  - the reduction over pixel groups runs in G-1 rounds through a small shared buffer;
 *  - the texture fetches (projections) of
 * super-chunk n+1 are issued into registers before the FMA loop of super-chunk n, so texture latency/throughput and
 * FP32 work overlap inside every thread; shared memory is double-buffered (one __syncthreads per super-chunk).
 */
template<int RO, int RT, int TO, int TT, int PC, int G, bool EXPANDED>
__global__ void __launch_bounds__(TO*TT*G) diff2_coarse_v3_kernel(
		const XFLOAT *__restrict__ g_eulers,
		const float2 *__restrict__ img_t,
		const XFLOAT *__restrict__ fp,
		const XFLOAT *__restrict__ Bt,
		const float2 *__restrict__ pxy,
		AccProjectorKernel projector,
		XFLOAT *__restrict__ g_diff2s,
		int O, int T, int P, int chunks_per_split, int dbg)
{
	constexpr int NT1 = TO * TT;
	constexpr int NT = NT1 * G;
	constexpr int OB = TO * RO;
	constexpr int TB = TT * RT;
	constexpr int SPC = PC * G;
	constexpr int OBP = OB + 4;
	constexpr int MG = NT / 8 / OB;                   // pixel groups per orientation
	static_assert(NT % (8 * OB) == 0, "NT must be a multiple of 8*OB");
	static_assert(SPC % (8 * MG) == 0, "SPC must be a multiple of 8*MG");
	constexpr int NPROJ = SPC / (8 * MG);             // projections per thread per super-chunk
	constexpr int NIMG = (SPC * TB + NT - 1) / NT;    // translated-image values per thread per super-chunk
	static_assert(SPC % 8 == 0, "G*PC must be a multiple of 8");
	static_assert(OB % 4 == 0, "OB must be a multiple of 4");
	static_assert((OB * SPC) % 32 == 0, "OB*SPC must be a multiple of 32");
	constexpr int BUF_FLOATS = SPC * OBP * 2 + (EXPANDED ? SPC * OBP : 0) + SPC * TB * 2;
	constexpr int MAIN_BYTES = 2 * BUF_FLOATS * 4;
	constexpr int RED_BYTES = NT1 * RO * RT * 4;   // reduction in G-1 rounds
	constexpr int SMEM_BYTES = MAIN_BYTES > RED_BYTES ? MAIN_BYTES : RED_BYTES;

	__shared__ XFLOAT s_e[OB * 6];
	__shared__ __align__(16) unsigned char s_raw[SMEM_BYTES];
	XFLOAT *s_red = reinterpret_cast<XFLOAT *>(s_raw);

	const int tid = threadIdx.x;
	const int grp = tid / NT1;
	const int ltid = tid % NT1;
	const int tt = ltid % TT;
	const int to = ltid / TT;
	const bool swizzle_l2 = (dbg & 4) != 0;
	const int ob = swizzle_l2 ? (int)blockIdx.y : (int)blockIdx.x;
	const int pb = swizzle_l2 ? (int)blockIdx.z : (int)blockIdx.y;
	const int tb = swizzle_l2 ? (int)blockIdx.x : (int)blockIdx.z;
	const int o0 = ob * OB;
	const int t0 = tb * TB;

	for (int i = tid; i < OB * 6; i += NT)
	{
		int o = i / 6, k = i % 6;
		int kk = (k >> 1) * 3 + (k & 1);
		s_e[i] = (o0 + o < O) ? g_eulers[(size_t)(o0 + o) * 9 + kk] : (XFLOAT)0;
	}
	__syncthreads();

	XFLOAT acc[RO][RT];
	XFLOAT aw[RO];
#pragma unroll
	for (int k = 0; k < RO; k++)
	{
		aw[k] = 0.f;
#pragma unroll
		for (int j = 0; j < RT; j++)
			acc[k][j] = 0.f;
	}

	const int pbeg = pb * chunks_per_split * SPC;
	const int pend = min(P, pbeg + chunks_per_split * SPC);

	float2 pre[NPROJ];
	XFLOAT psg[NPROJ];
	float2 pim[NIMG];

	const int pq = tid & 7;
	const int ol_me = (tid >> 3) % OB;
	const int mg_me = (tid >> 3) / OB;
	const bool o_ok = (o0 + ol_me < O) && !(dbg & 1);
	XFLOAT me0 = s_e[ol_me * 6 + 0], me1 = s_e[ol_me * 6 + 1], me2 = s_e[ol_me * 6 + 2],
	       me3 = s_e[ol_me * 6 + 3], me4 = s_e[ol_me * 6 + 4], me5 = s_e[ol_me * 6 + 5];
	auto fetch = [&](int pc) {
#pragma unroll
		for (int q = 0; q < NPROJ; q++)
		{
			int pl = (mg_me * NPROJ + q) * 8 + pq;
			int p = pc + pl;
			pre[q] = make_float2(0.f, 0.f);
			psg[q] = 1.f;
			if (o_ok && p < pend)
			{
				const float2 c = pxy[p];
				project3D_bf_deferred(projector, c.x, c.y, me0, me1, me2, me3, me4, me5, pre[q], psg[q]);
			}
		}
#pragma unroll
		for (int q = 0; q < NIMG; q++)
		{
			int i = tid + q * NT;
			int pl = i / TB, tl = i % TB;
			int p = pc + pl, t = t0 + tl;
			pim[q] = ((NIMG * NT == SPC * TB || i < SPC * TB) && p < pend && t < T) ? img_t[(size_t)p * T + t] : make_float2(0.f, 0.f);
		}
	};
	auto store = [&](int pc, int buf) {
		XFLOAT *base = reinterpret_cast<XFLOAT *>(s_raw) + buf * BUF_FLOATS;
		float2 *s_ref = reinterpret_cast<float2 *>(base);
		float2 *s_img = reinterpret_cast<float2 *>(base + SPC * OBP * 2);
		XFLOAT *s_w = base + SPC * OBP * 2 + SPC * TB * 2;
#pragma unroll
		for (int q = 0; q < NPROJ; q++)
		{
			int pl = (mg_me * NPROJ + q) * 8 + pq;
			int p = pc + pl;
			XFLOAT f = (p < pend) ? fp[p] : (XFLOAT)0;
			float2 v = make_float2(pre[q].x, psg[q] * pre[q].y);   // deferred Hermitian sign (see project3D_bf_deferred)
			if (EXPANDED)
				s_w[pl * OBP + ol_me] = f * (v.x * v.x + v.y * v.y);
			else
			{
				v.x *= f;
				v.y *= f;
			}
			s_ref[pl * OBP + ol_me] = v;
		}
#pragma unroll
		for (int q = 0; q < NIMG; q++)
		{
			int i = tid + q * NT;
			if (NIMG * NT == SPC * TB || i < SPC * TB)
				s_img[i] = pim[q];
		}
	};

	if (pbeg < pend)
	{
		fetch(pbeg);
		store(pbeg, 0);
	}
	__syncthreads();
	int buf = 0;
	for (int pc = pbeg; pc < pend; pc += SPC, buf ^= 1)
	{
		const bool more = pc + SPC < pend;
		if (more)
			fetch(pc + SPC);   // texture fetches in flight during the FMA loop below

		const XFLOAT *base = reinterpret_cast<const XFLOAT *>(s_raw) + buf * BUF_FLOATS;
		const float2 *s_ref = reinterpret_cast<const float2 *>(base);
		const float2 *s_img = reinterpret_cast<const float2 *>(base + SPC * OBP * 2);
		const XFLOAT *s_w = base + SPC * OBP * 2 + SPC * TB * 2;
#pragma unroll 2
		for (int pl = grp * PC; pl < grp * PC + PC; pl++)
		{
			float2 r[RO], m[RT];
			const float2 *rp = &s_ref[pl * OBP + to * RO];
			const float2 *mp = &s_img[pl * TB + tt * RT];
			if (RO % 2 == 0)
			{
#pragma unroll
				for (int k = 0; k < RO; k += 2)
				{
					float4 v = *reinterpret_cast<const float4 *>(rp + k);
					r[k] = make_float2(v.x, v.y);
					r[k + 1] = make_float2(v.z, v.w);
				}
			}
			else
			{
#pragma unroll
				for (int k = 0; k < RO; k++)
					r[k] = rp[k];
			}
			if (RT % 2 == 0 && TB % 2 == 0)
			{
#pragma unroll
				for (int j = 0; j < RT; j += 2)
				{
					float4 v = *reinterpret_cast<const float4 *>(mp + j);
					m[j] = make_float2(v.x, v.y);
					m[j + 1] = make_float2(v.z, v.w);
				}
			}
			else
			{
#pragma unroll
				for (int j = 0; j < RT; j++)
					m[j] = mp[j];
			}
			if (EXPANDED)
			{
#pragma unroll
				for (int k = 0; k < RO; k++)
					aw[k] += s_w[pl * OBP + to * RO + k];
			}
#pragma unroll
			for (int k = 0; k < RO; k++)
#pragma unroll
				for (int j = 0; j < RT; j++)
				{
					if (EXPANDED)
					{
						acc[k][j] = fmaf(r[k].x, m[j].x, acc[k][j]);
						acc[k][j] = fmaf(r[k].y, m[j].y, acc[k][j]);
					}
					else
					{
						XFLOAT dx = r[k].x - m[j].x;
						XFLOAT dy = r[k].y - m[j].y;
						acc[k][j] = fmaf(dx, dx, acc[k][j]);
						acc[k][j] = fmaf(dy, dy, acc[k][j]);
					}
				}
		}
		if (more)
			store(pc + SPC, buf ^ 1);
		__syncthreads();
	}

#pragma unroll
	for (int k = 0; k < RO; k++)
#pragma unroll
		for (int j = 0; j < RT; j++)
			if (EXPANDED)
				acc[k][j] = aw[k] - acc[k][j];

	if (G > 1)
	{
		// s_red aliases the buffers: the loop ended with __syncthreads(), so all reads are done
		for (int g = 1; g < G; g++)
		{
			if (grp == g)
			{
#pragma unroll
				for (int k = 0; k < RO; k++)
#pragma unroll
					for (int j = 0; j < RT; j++)
						s_red[(k * RT + j) * NT1 + ltid] = acc[k][j];
			}
			__syncthreads();
			if (grp == 0)
			{
#pragma unroll
				for (int k = 0; k < RO; k++)
#pragma unroll
					for (int j = 0; j < RT; j++)
						acc[k][j] += s_red[(k * RT + j) * NT1 + ltid];
			}
			__syncthreads();
		}
		if (grp > 0)
			return;
	}

#pragma unroll
	for (int k = 0; k < RO; k++)
	{
		int o = o0 + to * RO + k;
#pragma unroll
		for (int j = 0; j < RT; j++)
		{
			int t = t0 + tt * RT + j;
			if (o < O && t < T)
			{
				XFLOAT v = acc[k][j];
				if (EXPANDED && pb == 0)
					v += Bt[t];
				atomicAdd(&g_diff2s[(size_t)o * T + t], v);
			}
		}
	}
}

/*
 * B2-1: Wide-T direct-form (!EXPANDED) software-pipelined kernel for T in (21, 64].
 * Launches gz = 1: projects OB orientations ONCE per super-chunk into s_ref, then loops over NTILES
 * translation tiles of width TB (covering TALL = NTILES * TB >= T translations) while keeping RO and RT
 * even so both s_ref and s_img use 16-byte aligned LDS.128 (float4) loads with zero bank conflicts.
 * Coalesced global reads of img_t[(pc + pl) * T + tl] use precomputed (pl, s_img_off) maps outside the
 * pixel loop (zero integer divisions in the inner loop).
 */
template<int RO, int RT, int TO, int TT, int PC, int G, int NTILES, int MIN_BLOCKS>
__global__ void __launch_bounds__(TO*TT*G, MIN_BLOCKS) diff2_coarse_widet_kernel(
		const XFLOAT *__restrict__ g_eulers,
		const float2 *__restrict__ img_t,
		const XFLOAT *__restrict__ fp,
		const float2 *__restrict__ pxy,
		AccProjectorKernel projector,
		XFLOAT *__restrict__ g_diff2s,
		int O, int T, int P, int chunks_per_split, int dbg)
{
	constexpr int NT1 = TO * TT;
	constexpr int NT = NT1 * G;
	constexpr int OB = TO * RO;
	constexpr int TB = TT * RT;
	constexpr int TALL = NTILES * TB;
	constexpr int SPC = PC * G;
	constexpr int OBP = OB + 4;                       // 16B aligned float2 stride, conflict-free stores
	constexpr int MG = NT / 8 / OB;                   // pixel groups per orientation
	static_assert(RO % 2 == 0, "RO must be even for LDS.128");
	static_assert(RT % 2 == 0, "RT must be even for LDS.128");
	static_assert(TB % 2 == 0, "TB must be even for LDS.128");
	static_assert(NT % (8 * OB) == 0, "NT must be a multiple of 8*OB");
	static_assert(SPC % (8 * MG) == 0, "SPC must be a multiple of 8*MG");
	static_assert(SPC % 8 == 0, "G*PC must be a multiple of 8");
	static_assert(OB % 4 == 0, "OB must be a multiple of 4");
	constexpr int NPROJ = SPC / (8 * MG);
	constexpr int NIMG_MAX = (SPC * TALL + NT - 1) / NT;
	constexpr int BUF_FLOATS = SPC * OBP * 2 + SPC * TALL * 2;
	constexpr int MAIN_BYTES = 2 * BUF_FLOATS * 4;
	constexpr int RED_BYTES = NT1 * RO * RT * NTILES * 4;
	constexpr int SMEM_BYTES = MAIN_BYTES > RED_BYTES ? MAIN_BYTES : RED_BYTES;
	static_assert(SMEM_BYTES + OB * 6 * 4 <= 32768, "Wide-T static smem must be <= 32 KiB");

	__shared__ XFLOAT s_e[OB * 6];
	__shared__ __align__(16) unsigned char s_raw[SMEM_BYTES];
	XFLOAT *s_red = reinterpret_cast<XFLOAT *>(s_raw);

	const int tid = threadIdx.x;
	const int grp = tid / NT1;
	const int ltid = tid % NT1;

	// Conflict-free LDS.128 (to, tt) warp-tiled mapping
	int to, tt;
	int t_warp_min_t1 = 0;   // warp-uniform minimum t for ti == 1 (used for warp-uniform skip when TO==8 && TT==8)
	if constexpr (TO == 8 && TT == 4)
	{
		// NT1 = 32 (1 warp): quarter-warp has 2 distinct to, 4 distinct tt (stride RT=6 -> 12w -> 0 bank conflicts)
		to = ltid >> 2;
		tt = ltid & 3;
	}
	else if constexpr (TO == 8 && TT == 8)
	{
		// NT1 = 64 (2 warps): quarter-warp has 4 distinct to, 2 distinct tt -> 0 bank conflicts on both s_ref & s_img;
		// warp 0 owns tt=0..3 (t=32..47 in tile 1), warp 1 owns tt=4..7 (t=48..63 in tile 1 -> skips when T <= 48)
		const int warp = ltid >> 5;
		const int lane = ltid & 31;
		to = ((lane >> 4) << 2) | (lane & 3);
		tt = (warp << 2) | ((lane >> 2) & 3);
		t_warp_min_t1 = TB + (warp << 2) * RT;
	}
	else if constexpr (TO == 12 && TT == 8)
	{
		// NT1 = 96 (3 warps): quarter-warp has 4 distinct to, 2 distinct tt -> 0 bank conflicts on both s_ref & s_img
		const int warp = ltid >> 5;
		const int lane = ltid & 31;
		to = (warp << 2) | (lane & 3);
		tt = lane >> 2;
	}
	else
	{
		to = ltid / TT;
		tt = ltid % TT;
	}

	const int o0 = blockIdx.x * OB;

	for (int i = tid; i < OB * 6; i += NT)
	{
		int o = i / 6, k = i % 6;
		int kk = (k >> 1) * 3 + (k & 1);
		s_e[i] = (o0 + o < O) ? g_eulers[(size_t)(o0 + o) * 9 + kk] : (XFLOAT)0;
	}
	// Zero both s_img buffers once so padding slots tl >= T stay 0.0f throughout the loop
	for (int bi = 0; bi < 2; bi++)
	{
		float2 *si = reinterpret_cast<float2 *>(reinterpret_cast<XFLOAT *>(s_raw) + bi * BUF_FLOATS + SPC * OBP * 2);
		for (int i = tid; i < SPC * TALL; i += NT)
			si[i] = make_float2(0.f, 0.f);
	}
	__syncthreads();

	XFLOAT acc[NTILES][RO][RT];
#pragma unroll
	for (int ti = 0; ti < NTILES; ti++)
#pragma unroll
		for (int k = 0; k < RO; k++)
#pragma unroll
			for (int j = 0; j < RT; j++)
				acc[ti][k][j] = 0.f;

	const int pbeg = blockIdx.y * chunks_per_split * SPC;
	const int pend = min(P, pbeg + chunks_per_split * SPC);

	// Precompute coalesced img_t -> s_img mapping outside the pixel loop (zero div in inner loop)
	const int n_img_tot = SPC * T;
	int img_map[NIMG_MAX];
#pragma unroll
	for (int q = 0; q < NIMG_MAX; q++)
	{
		int i = tid + q * NT;
		if (i < n_img_tot)
		{
			int pl = i / T;
			int tl = i - pl * T;
			img_map[q] = (pl << 16) | (pl * TALL + tl);
		}
		else
		{
			img_map[q] = -1;
		}
	}

	float2 pre[NPROJ];
	XFLOAT psg[NPROJ];

	const int pq = tid & 7;
	const int ol_me = (tid >> 3) % OB;
	const int mg_me = (tid >> 3) / OB;
	const bool o_ok = (o0 + ol_me < O) && !(dbg & 1);

	auto fetch = [&](int pc, int dst_buf) {
		const XFLOAT me0 = s_e[ol_me * 6 + 0], me1 = s_e[ol_me * 6 + 1], me2 = s_e[ol_me * 6 + 2],
		             me3 = s_e[ol_me * 6 + 3], me4 = s_e[ol_me * 6 + 4], me5 = s_e[ol_me * 6 + 5];
#pragma unroll
		for (int q = 0; q < NPROJ; q++)
		{
			int pl = (mg_me * NPROJ + q) * 8 + pq;
			int p = pc + pl;
			pre[q] = make_float2(0.f, 0.f);
			psg[q] = 1.f;
			if (o_ok && p < pend)
			{
				const float2 c = pxy[p];
				project3D_bf_deferred(projector, c.x, c.y, me0, me1, me2, me3, me4, me5, pre[q], psg[q]);
			}
		}
		float2 *s_img_dst = reinterpret_cast<float2 *>(
				reinterpret_cast<XFLOAT *>(s_raw) + dst_buf * BUF_FLOATS + SPC * OBP * 2);
		const int rem_p = pend - pc;
		const size_t img_base = (size_t)pc * (size_t)T;
#pragma unroll
		for (int q = 0; q < NIMG_MAX; q++)
		{
			int m = img_map[q];
			if (m >= 0)
			{
				int i = tid + q * NT;
				s_img_dst[m & 0xFFFF] = ((m >> 16) < rem_p) ? img_t[img_base + (size_t)i] : make_float2(0.f, 0.f);
			}
		}
	};

	auto store_ref = [&](int pc, int dst_buf) {
		float2 *s_ref_dst = reinterpret_cast<float2 *>(reinterpret_cast<XFLOAT *>(s_raw) + dst_buf * BUF_FLOATS);
#pragma unroll
		for (int q = 0; q < NPROJ; q++)
		{
			int pl = (mg_me * NPROJ + q) * 8 + pq;
			int p = pc + pl;
			XFLOAT f = (p < pend) ? fp[p] : (XFLOAT)0;
			float2 v = make_float2(pre[q].x * f, (psg[q] * pre[q].y) * f);
			s_ref_dst[pl * OBP + ol_me] = v;
		}
	};

	if (pbeg < pend)
	{
		fetch(pbeg, 0);
		store_ref(pbeg, 0);
	}
	__syncthreads();
	int buf = 0;
	for (int pc = pbeg; pc < pend; pc += SPC, buf ^= 1)
	{
		const bool more = pc + SPC < pend;
		if (more)
			fetch(pc + SPC, buf ^ 1);   // overlap 3D TEX + img_t LDG of next super-chunk with current FMA loop

		if (!(dbg & 2))
		{
			const XFLOAT *base = reinterpret_cast<const XFLOAT *>(s_raw) + buf * BUF_FLOATS;
			const float2 *s_ref = reinterpret_cast<const float2 *>(base);
			const float2 *s_img = reinterpret_cast<const float2 *>(base + SPC * OBP * 2);
#pragma unroll 1
			for (int pl = grp * PC; pl < grp * PC + PC; pl++)
			{
				float2 r[RO];
				const float2 *rp = &s_ref[pl * OBP + to * RO];
#pragma unroll
				for (int k = 0; k < RO; k += 2)
				{
					float4 v = *reinterpret_cast<const float4 *>(rp + k);
					r[k] = make_float2(v.x, v.y);
					r[k + 1] = make_float2(v.z, v.w);
				}
#pragma unroll
				for (int ti = 0; ti < NTILES; ti++)
				{
					if constexpr (TO == 8 && TT == 8)
					{
						if (ti > 0 && t_warp_min_t1 >= T)
							break;
					}
					float2 m[RT];
					const float2 *mp = &s_img[pl * TALL + ti * TB + tt * RT];
#pragma unroll
					for (int j = 0; j < RT; j += 2)
					{
						float4 v = *reinterpret_cast<const float4 *>(mp + j);
						m[j] = make_float2(v.x, v.y);
						m[j + 1] = make_float2(v.z, v.w);
					}
#pragma unroll
					for (int k = 0; k < RO; k++)
#pragma unroll
						for (int j = 0; j < RT; j++)
						{
							XFLOAT dx = r[k].x - m[j].x;
							XFLOAT dy = r[k].y - m[j].y;
							acc[ti][k][j] = fmaf(dx, dx, acc[ti][k][j]);
							acc[ti][k][j] = fmaf(dy, dy, acc[ti][k][j]);
						}
				}
			}
		}
		if (more)
			store_ref(pc + SPC, buf ^ 1);
		__syncthreads();
	}

	if (G > 1)
	{
		for (int g = 1; g < G; g++)
		{
			if (grp == g)
			{
#pragma unroll
				for (int ti = 0; ti < NTILES; ti++)
#pragma unroll
					for (int k = 0; k < RO; k++)
#pragma unroll
						for (int j = 0; j < RT; j++)
							s_red[((ti * RO + k) * RT + j) * NT1 + ltid] = acc[ti][k][j];
			}
			__syncthreads();
			if (grp == 0)
			{
#pragma unroll
				for (int ti = 0; ti < NTILES; ti++)
#pragma unroll
					for (int k = 0; k < RO; k++)
#pragma unroll
						for (int j = 0; j < RT; j++)
							acc[ti][k][j] += s_red[((ti * RO + k) * RT + j) * NT1 + ltid];
			}
			__syncthreads();
		}
		if (grp > 0)
			return;
	}

#pragma unroll
	for (int ti = 0; ti < NTILES; ti++)
	{
#pragma unroll
		for (int k = 0; k < RO; k++)
		{
			int o = o0 + to * RO + k;
#pragma unroll
			for (int j = 0; j < RT; j++)
			{
				int t = ti * TB + tt * RT + j;
				if (o < O && t < T)
					atomicAdd(&g_diff2s[(size_t)o * T + t], acc[ti][k][j]);
			}
		}
	}
}
// kernel selection: V = 0 tiled (v1/v2), 2 = v3
template<int V, int RO, int RT, int TO, int TT, int PC, int G, bool EXPANDED> struct KSel;
template<int RO, int RT, int TO, int TT, int PC, int G, bool EXPANDED> struct KSel<0, RO, RT, TO, TT, PC, G, EXPANDED>
{
	static constexpr auto fn = diff2_coarse_tiled_kernel<RO, RT, TO, TT, PC, G, EXPANDED>;
	static void launch(dim3 grid, int nt, cudaStream_t st, const XFLOAT *e, const float2 *it, const XFLOAT *fp, const XFLOAT *Bt, const float2 *pxy,
			AccProjectorKernel &pk, XFLOAT *d, int O, int T, int P, int cps, int dbg)
	{ fn<<<grid, nt, 0, st>>>(e, it, fp, Bt, pk, d, O, T, P, cps, dbg); }
};
template<int RO, int RT, int TO, int TT, int PC, int G, bool EXPANDED> struct KSel<2, RO, RT, TO, TT, PC, G, EXPANDED>
{
	static constexpr auto fn = diff2_coarse_v3_kernel<RO, RT, TO, TT, PC, G, EXPANDED>;
	static void launch(dim3 grid, int nt, cudaStream_t st, const XFLOAT *e, const float2 *it, const XFLOAT *fp, const XFLOAT *Bt, const float2 *pxy,
			AccProjectorKernel &pk, XFLOAT *d, int O, int T, int P, int cps, int dbg)
	{ fn<<<grid, nt, 0, st>>>(e, it, fp, Bt, pxy, pk, d, O, T, P, cps, dbg); }
};

inline int numSMs()
{
	static std::atomic<int> sm_cache[64];
	int dev = 0;
	if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
	if (dev < 64)
	{
		int cached = sm_cache[dev].load(std::memory_order_relaxed);
		if (cached > 0) return cached;
	}
	int n = 1;
	cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
	if (n <= 0) n = 1;
	if (dev < 64) sm_cache[dev].store(n, std::memory_order_relaxed);
	return n;
}

template<int RO, int RT, int TO, int TT, int PC, int G, int PIPE, bool EXPANDED>
void launchCfg(const XFLOAT *eulers, const float2 *img_t, const XFLOAT *fp, const XFLOAT *Bt, const float2 *pxy,
		AccProjectorKernel &projector, XFLOAT *diff2s, int O, int T, int P, cudaStream_t stream)
{
	constexpr int NT = TO * TT * G, OB = TO * RO, TB = TT * RT, SPC = PC * G;
	static std::atomic<int> bps_cache[64];
	int dev = 0;
	if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
	int bps = (dev < 64) ? bps_cache[dev].load(std::memory_order_relaxed) : 0;
	if (bps <= 0)
	{
		auto kfn = KSel<PIPE, RO, RT, TO, TT, PC, G, EXPANDED>::fn;
		const int env_carve = envInt("RELION_D2C_CARVEOUT", -1);
		if (env_carve >= 0)
		{
			cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout, env_carve);
		}
		cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kfn, NT, 0);
		if (bps <= 0) bps = 1;
		if (dev < 64) bps_cache[dev].store(bps, std::memory_order_relaxed);
	}
	int gx = (O + OB - 1) / OB;
	int gz = (T + TB - 1) / TB;
	int chunks = (P + SPC - 1) / SPC;
	int base = gx * gz;
	int target = 2 * numSMs() * bps;             // aim for ~2 full waves
	int ksplit = forcedKsplit() > 0 ? forcedKsplit() : (target + base - 1) / base;
	// H13: scale pixel-split cap with SM count (16 on <=64 SM GPUs, up to 42 on 170-SM GPUs)
	// so high-SM GPUs (L40S/H100/RTX 5090/B200) saturate on small local searches while avoiding
	// excess partial-sum atomics on mid/low SM cards. RELION_H13_KSPLIT_CAP=<n> (0 = uncapped).
	static const int env_ksplit_cap = envInt("RELION_H13_KSPLIT_CAP", -1);
	const int ksplit_cap = (env_ksplit_cap >= 0) ? env_ksplit_cap : std::max(16, numSMs() / 4);
	const int l2_opt = getSmallL2OptMode();
	const relion_cuda::DeviceProfile &dev_prof = relion_cuda::getDeviceProfile(dev);
	const bool sub_tex_l2 = (dev_prof.l2Bytes > 0 && dev_prof.l2Bytes < (64 << 20));
	if (forcedKsplit() <= 0 && ksplit_cap > 0 && ksplit > ksplit_cap) ksplit = ksplit_cap;
	int maxsplit = (chunks + 1) / 2;              // keep >= 2 super-chunks per split
	if (ksplit > maxsplit) ksplit = maxsplit;
	if (ksplit < 1) ksplit = 1;
	int cps = (chunks + ksplit - 1) / ksplit;
	ksplit = (chunks + cps - 1) / cps;

	// Swizzling dim3(gz, gx, ksplit) only changes CTA launch order when gz > 1 (when gz == 1,
	// dim3(1, gx, ksplit) and dim3(gx, ksplit, 1) have identical linear CTA order).
	const bool do_swizzle = (l2_opt >= 1) && (sub_tex_l2 || l2_opt == 2)
	                     && (gz > 1)
	                     && (gx <= 65535) && (ksplit <= 65535);
	const int kdbg = (dbgMode() & ~4) | (do_swizzle ? 4 : 0);
	dim3 grid = do_swizzle ? dim3(gz, gx, ksplit) : dim3(gx, ksplit, gz);

	if (l2_opt == 2 && do_swizzle && O > 0 && T > 0)
	{
		static std::atomic<int> l2_checks(0);
		if (l2_checks.load(std::memory_order_relaxed) < 4)
		{
			const size_t n_ot = (size_t)O * (size_t)T;
			XFLOAT *d_swz = nullptr, *d_ref = nullptr;
			if (cudaMalloc(&d_swz, n_ot * sizeof(XFLOAT)) == cudaSuccess &&
			    cudaMalloc(&d_ref, n_ot * sizeof(XFLOAT)) == cudaSuccess)
			{
				if (l2_checks.fetch_add(1, std::memory_order_relaxed) < 4)
				{
					bool ok = (cudaMemsetAsync(d_swz, 0, n_ot * sizeof(XFLOAT), stream) == cudaSuccess)
					       && (cudaMemsetAsync(d_ref, 0, n_ot * sizeof(XFLOAT), stream) == cudaSuccess);
					if (ok)
					{
						KSel<PIPE, RO, RT, TO, TT, PC, G, EXPANDED>::launch(dim3(gz, gx, ksplit), NT, stream,
								eulers, img_t, fp, Bt, pxy, projector, d_swz, O, T, P, cps, (dbgMode() & ~4) | 4);
						ok = (cudaPeekAtLastError() == cudaSuccess);
					}
					if (ok)
					{
						KSel<PIPE, RO, RT, TO, TT, PC, G, EXPANDED>::launch(dim3(gx, ksplit, gz), NT, stream,
								eulers, img_t, fp, Bt, pxy, projector, d_ref, O, T, P, cps, (dbgMode() & ~4));
						ok = (cudaPeekAtLastError() == cudaSuccess);
					}
					std::vector<XFLOAT> h_swz(n_ot), h_ref(n_ot);
					if (ok)
					{
						ok = (cudaMemcpyAsync(h_swz.data(), d_swz, n_ot * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream) == cudaSuccess)
						  && (cudaMemcpyAsync(h_ref.data(), d_ref, n_ot * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
					}
					// Always synchronize before freeing device buffers and host vectors
					const bool sync_ok = (cudaStreamSynchronize(stream) == cudaSuccess);
					cudaFree(d_swz);
					cudaFree(d_ref);
					if (!ok || !sync_ok)
						REPORT_ERROR("RELION_SMALL_L2_OPT=2 self-check FAILED: CUDA launch/copy/sync error");
					double max_ad = 0.0, max_ref = 0.0;
					for (size_t i = 0; i < n_ot; i++)
					{
						const double vr = (double)h_ref[i];
						const double vt = (double)h_swz[i];
						if (!std::isfinite(vr) || !std::isfinite(vt))
							REPORT_ERROR("RELION_SMALL_L2_OPT=2 self-check FAILED: non-finite diff2 value");
						const double ad = std::fabs(vt - vr);
						if (ad > max_ad) max_ad = ad;
						if (std::fabs(vr) > max_ref) max_ref = std::fabs(vr);
					}
					const double rel = max_ad / std::max(1e-30, max_ref);
					if (max_ad > 1e-6 + 5e-5 * max_ref)
					{
						REPORT_ERROR("RELION_SMALL_L2_OPT=2 self-check FAILED in diff2_coarse swizzle: max_rel=" + std::to_string(rel));
					}
					std::printf(" [RELION_SMALL_L2_OPT=2] PASS diff2_coarse swizzle (O=%d, T=%d, P=%d, ksplit=%d, max_rel=%.3e)\n",
					            O, T, P, ksplit, rel);
					std::fflush(stdout);
				}
				else
				{
					cudaFree(d_swz);
					cudaFree(d_ref);
				}
			}
			else
			{
				if (d_swz) cudaFree(d_swz);
				if (d_ref) cudaFree(d_ref);
				cudaGetLastError();
			}
		}
	}

	KSel<PIPE, RO, RT, TO, TT, PC, G, EXPANDED>::launch(grid, NT, stream,
			eulers, img_t, fp, Bt, pxy, projector, diff2s, O, T, P, cps, kdbg);
}

template<bool EXPANDED>
void launchAll(int cfg, const XFLOAT *eulers, const float2 *img_t, const XFLOAT *fp, const XFLOAT *Bt, const float2 *pxy,
		AccProjectorKernel &projector, XFLOAT *diff2s, int O, int T, int P, cudaStream_t stream)
{
	if (cfg < 0)
		cfg = (T <= 9) ? 57 : 50;   // v3 kernel; translations beyond 21 are tiled over gridDim.z
	switch (cfg)
	{
#define D2C_CFG(n, RO, RT, TO, TT, PC, G) case n: launchCfg<RO, RT, TO, TT, PC, G, 0, EXPANDED>(eulers, img_t, fp, Bt, pxy, projector, diff2s, O, T, P, stream); break;
#define D2C_VCFG(n, RO, RT, TO, TT, PC, G) case n: launchCfg<RO, RT, TO, TT, PC, G, 2, EXPANDED>(eulers, img_t, fp, Bt, pxy, projector, diff2s, O, T, P, stream); break;
	//          RO RT  TO TT  PC  G      block tile (orient x trans), threads
	D2C_CFG( 0, 4, 5, 16, 8, 32, 1)   // 64 x 40, 128
	D2C_CFG( 1, 8, 5, 16, 8, 16, 1)   // 128 x 40, 128
	D2C_CFG( 2, 4, 5, 16, 8, 16, 2)   // 64 x 40, 256
	D2C_CFG( 3, 2, 9, 64, 1, 16, 1)   // 128 x 9, 64
	D2C_CFG( 4, 4, 3, 32, 3, 16, 1)   // 128 x 9, 96
	D2C_CFG( 5, 3, 3, 16, 3,  8, 4)   // 48 x 9, 192
	D2C_CFG( 6, 2, 3, 16, 3,  8, 8)   // 32 x 9, 384
	D2C_CFG( 7, 4, 3, 16, 3,  8, 4)   // 64 x 9, 192
	D2C_CFG( 8, 4, 3, 16, 7, 16, 1)   // 64 x 21, 112
	D2C_CFG( 9, 3, 3, 16, 7,  8, 4)   // 48 x 21, 448
	D2C_CFG(10, 4, 7, 32, 3, 16, 1)   // 128 x 21, 96
	D2C_CFG(11, 3, 3, 16, 7, 16, 2)   // 48 x 21, 224
	D2C_CFG(12, 2, 3, 16, 7,  8, 4)   // 32 x 21, 448
	D2C_CFG(13, 3, 7, 16, 3,  8, 4)   // 48 x 21, 192
	D2C_CFG(14, 3, 7, 16, 3,  8, 6)   // 48 x 21, 288
	D2C_CFG(15, 4, 3, 16, 7, 16, 2)   // 64 x 21, 224
	D2C_CFG(16, 3, 3, 16, 7,  8, 6)   // 48 x 21, 672
	D2C_CFG(17, 3, 3, 16, 7,  8, 7)   // 48 x 21, 784
	D2C_CFG(18, 3, 3, 16, 3,  4, 16)  // 48 x 9, 768
	D2C_CFG(19, 4, 3, 16, 3,  4, 12)  // 64 x 9, 576
	D2C_CFG(20, 3, 3, 16, 3,  4, 8)   // 48 x 9, 384
	D2C_CFG(21, 3, 3, 16, 3,  8, 8)   // 48 x 9, 384 (PC 8)
	D2C_CFG(22, 2, 3, 16, 7,  8, 6)   // 32 x 21, 672
	D2C_CFG(23, 3, 7, 16, 3,  4, 12)  // 48 x 21, 576
	// v3: NT must be a multiple of 8*OB, G*PC a multiple of 8*NT/(8*OB)
	D2C_VCFG(50, 3, 7, 16, 3,  3, 8)  // 48 x 21, 384, SPC 24, NPROJ 3
	D2C_VCFG(51, 3, 7, 16, 3,  2, 8)  // 48 x 21, 384, SPC 16, NPROJ 2
	D2C_VCFG(52, 3, 7, 16, 3,  1, 16) // 48 x 21, 768, SPC 16, NPROJ 1
	D2C_VCFG(53, 3, 7, 16, 3,  1, 8)  // 48 x 21, 384, SPC 8, NPROJ 1
	D2C_VCFG(54, 3, 3, 16, 3,  4, 8)  // 48 x 9, 384, SPC 32, NPROJ 4
	D2C_VCFG(55, 3, 3, 16, 3,  2, 8)  // 48 x 9, 384, SPC 16, NPROJ 2
	D2C_VCFG(56, 3, 3, 16, 3,  2, 16) // 48 x 9, 768, SPC 32, NPROJ 2
	D2C_VCFG(57, 3, 3, 16, 3,  3, 8)  // 48 x 9, 384, SPC 24, NPROJ 3
#undef D2C_CFG
#undef D2C_VCFG
	default: launchCfg<4, 5, 16, 8, 32, 1, 0, EXPANDED>(eulers, img_t, fp, Bt, pxy, projector, diff2s, O, T, P, stream); break;
	}
}

template<int RO, int RT, int TO, int TT, int PC, int G, int NTILES, int MIN_BLOCKS>
void launchWideTCfg(const XFLOAT *eulers, const float2 *img_t, const XFLOAT *fp, const float2 *pxy,
		AccProjectorKernel &projector, XFLOAT *diff2s, int O, int T, int P, cudaStream_t stream)
{
	if (O <= 0 || T <= 0 || P <= 0)
		return;
	constexpr int NT = TO * TT * G, OB = TO * RO, SPC = PC * G;
	auto kfn = diff2_coarse_widet_kernel<RO, RT, TO, TT, PC, G, NTILES, MIN_BLOCKS>;
	static std::atomic<int> bps_cache[64];
	int dev = 0;
	if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
	int bps = (dev < 64) ? bps_cache[dev].load(std::memory_order_relaxed) : 0;
	if (bps <= 0)
	{
		const int env_carve = envInt("RELION_D2C_CARVEOUT", -1);
		if (env_carve >= 0)
		{
			cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout, env_carve);
		}
		cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kfn, NT, 0);
		if (bps <= 0) bps = 1;
		if (dev < 64) bps_cache[dev].store(bps, std::memory_order_relaxed);
	}
	int gx = (O + OB - 1) / OB;
	int chunks = (P + SPC - 1) / SPC;
	int base = gx;                                // gz = 1: all T <= 64 handled in one CTA!
	int target = 2 * numSMs() * bps;              // aim for ~2 full waves across all SMs
	int ksplit = forcedKsplit() > 0 ? forcedKsplit() : (target + base - 1) / base;
	// With gz=1, scale pixel-split cap with SM count (>=32, up to 42+ on 170-SM GPUs);
	// explicit RELION_D2C_WIDET_KSPLIT_CAP or RELION_H13_KSPLIT_CAP overrides.
	static const int env_widet_ksplit_cap = []() {
		if (const char *s = getenv("RELION_D2C_WIDET_KSPLIT_CAP"))
			if (*s) return atoi(s);
		if (const char *s = getenv("RELION_H13_KSPLIT_CAP"))
			if (*s) return atoi(s);
		return -1;
	}();
	const int widet_ksplit_cap = (env_widet_ksplit_cap >= 0) ? env_widet_ksplit_cap : std::max(32, numSMs() / 4);
	if (forcedKsplit() <= 0 && widet_ksplit_cap > 0 && ksplit > widet_ksplit_cap)
		ksplit = widet_ksplit_cap;
	int maxsplit = (chunks + 1) / 2;              // keep >= 2 super-chunks per split
	if (ksplit > maxsplit) ksplit = maxsplit;
	if (ksplit < 1) ksplit = 1;
	int cps = (chunks + ksplit - 1) / ksplit;
	ksplit = (chunks + cps - 1) / cps;
	dim3 grid(gx, ksplit, 1);
	kfn<<<grid, NT, 0, stream>>>(eulers, img_t, fp, pxy, projector, diff2s, O, T, P, cps, dbgMode());
}

/*
 * B2-1 wide-T dispatch (direct form, !EXPANDED, T <= 64, gz = 1):
 *   cfg 100: OB=48, TB=32, RO=4, RT=4, TO=12, TT=8, PC=4, G=4, NT=384, NTILES=1 (T <= 32, 22.1 KiB smem)
 *   cfg 101: OB=48, TB=32, RO=4, RT=4, TO=12, TT=8, PC=4, G=4, NT=384, NTILES=2 (T <= 64, 30.1 KiB smem)
 *   cfg 102: OB=32, TB=32, RO=4, RT=4, TO=8,  TT=8, PC=4, G=4, NT=256, NTILES=1 (T <= 32, 17.8 KiB smem)
 *   cfg 103: OB=32, TB=32, RO=4, RT=4, TO=8,  TT=8, PC=4, G=4, NT=256, NTILES=2 (T <= 64, 25.8 KiB smem, warp-skip T<=48)
 *   cfg 104: OB=32, TB=24, RO=4, RT=6, TO=8,  TT=4, PC=2, G=8, NT=256, NTILES=2 (T <= 48, 21.8 KiB smem)
 */
inline void launchWideT(const XFLOAT *eulers, const float2 *img_t, const XFLOAT *fp, const float2 *pxy,
		AccProjectorKernel &projector, XFLOAT *diff2s, int O, int T, int P, cudaStream_t stream, int wcfg = -1)
{
	if (wcfg < 0)
		wcfg = wideTForcedCfg();
	if (wcfg < 0)
	{
		if (T <= 32)
			wcfg = 100;   // OB=48, TB=32, NTILES=1, NT=384 (22.1 KiB smem, beats c102 by +8%)
		else
			wcfg = 101;   // OB=48, TB=32, NTILES=2, NT=384 (30.1 KiB smem, beats c103 by +8%)
	}
	// Safety fallback if a forced cfg cannot cover T
	if ((wcfg == 100 || wcfg == 102) && T > 32) wcfg += 1;
	if (wcfg == 104 && T > 48) wcfg = 101;

	switch (wcfg)
	{
	case 100: launchWideTCfg<4, 4, 12, 8, 4, 4, 1, 2>(eulers, img_t, fp, pxy, projector, diff2s, O, T, P, stream); break;
	case 101: launchWideTCfg<4, 4, 12, 8, 4, 4, 2, 2>(eulers, img_t, fp, pxy, projector, diff2s, O, T, P, stream); break;
	case 102: launchWideTCfg<4, 4,  8, 8, 4, 4, 1, 3>(eulers, img_t, fp, pxy, projector, diff2s, O, T, P, stream); break;
	case 103: launchWideTCfg<4, 4,  8, 8, 4, 4, 2, 3>(eulers, img_t, fp, pxy, projector, diff2s, O, T, P, stream); break;
	case 104: launchWideTCfg<4, 6,  8, 4, 2, 8, 2, 2>(eulers, img_t, fp, pxy, projector, diff2s, O, T, P, stream); break;
	default:  launchWideTCfg<4, 4, 12, 8, 4, 4, 2, 2>(eulers, img_t, fp, pxy, projector, diff2s, O, T, P, stream); break;
	}
}

inline void prepareLegacy(XFLOAT *scratch, const XFLOAT *trans_x, const XFLOAT *trans_y,
		const XFLOAT *g_real, const XFLOAT *g_imag, const XFLOAT *g_corr,
		int T, int P, const AccProjectorKernel &projector, cudaStream_t stream, bool expanded,
		const unsigned *act = nullptr)
{
	if (P <= 0 || T <= 0)
		return;
	float2 *img_t = reinterpret_cast<float2 *>(scratch);
	float2 *pxy = reinterpret_cast<float2 *>(scratch + 2 * (size_t)T * P);
	XFLOAT *fp = scratch + 2 * (size_t)T * P + 2 * (size_t)P;
	XFLOAT *Bt = fp + (size_t)P;
	int blocks = (P + 127) / 128;
	if (expanded)
	{
		cudaMemsetAsync(Bt, 0, sizeof(XFLOAT) * T, stream);
		prep_kernel<true><<<blocks, 128, 0, stream>>>(trans_x, trans_y, g_real, g_imag, g_corr, img_t, fp, Bt, pxy,
				T, P, projector.imgX, projector.imgY, projector.maxR, act);
	}
	else
		prep_kernel<false><<<blocks, 128, 0, stream>>>(trans_x, trans_y, g_real, g_imag, g_corr, img_t, fp, Bt, pxy,
				T, P, projector.imgX, projector.imgY, projector.maxR, act);
}

inline void prepare(XFLOAT *scratch, const XFLOAT *trans_x, const XFLOAT *trans_y,
		const XFLOAT *g_real, const XFLOAT *g_imag, const XFLOAT *g_corr,
		int T, int P, const AccProjectorKernel &projector, cudaStream_t stream, bool expanded,
		const unsigned *act = nullptr)   // I93-P1: P = number of active pixels when act != nullptr
{
	if (P <= 0 || T <= 0)
		return;
	if (!expanded && T >= 4 && wideTMode() > 0)
	{
		float2 *img_t = reinterpret_cast<float2 *>(scratch);
		float2 *pxy = reinterpret_cast<float2 *>(scratch + 2 * (size_t)T * P);
		XFLOAT *fp = scratch + 2 * (size_t)T * P + 2 * (size_t)P;
		int blocks = (P + 31) / 32;
		prep_kernel_coalesced<<<blocks, 128, 0, stream>>>(trans_x, trans_y, g_real, g_imag, g_corr, img_t, fp, pxy,
				T, P, projector.imgX, projector.imgY, projector.maxR, act);
		return;
	}
	prepareLegacy(scratch, trans_x, trans_y, g_real, g_imag, g_corr, T, P, projector, stream, expanded, act);
}

struct WideTCheckStats
{
	std::mutex mtx;
	long calls = 0, values = 0;
	double max_abs = 0.0, max_rel = 0.0;
	~WideTCheckStats()
	{
		if (calls)
			fprintf(stderr, "D2C_WIDET_CHECK calls=%ld values=%ld max_abs=%.6g max_rel=%.6g\n",
					calls, values, max_abs, max_rel);
	}
};
inline WideTCheckStats &wideTCheckStats() { static WideTCheckStats s; return s; }

/* Returns true if the tiled kernel handled the call. */
inline bool run(XFLOAT *scratch, AccProjectorKernel &projector,
		const XFLOAT *trans_x, const XFLOAT *trans_y,
		const XFLOAT *corr_img, const XFLOAT *Fimg_real, const XFLOAT *Fimg_imag,
		const XFLOAT *eulers, XFLOAT *diff2s,
		unsigned long orientation_num, unsigned long translation_num, unsigned long image_size,
		cudaStream_t stream, const unsigned *act = nullptr, int act_n = 0)
{
	int mode = impl();
	if (mode <= 0 || scratch == nullptr || orientation_num == 0)
		return false;
	// I93-P1: only the v3 and wide-T kernels read pixel coordinates from pxy (v1/v2 configs 0-23 derive them from p)
	if (act != nullptr && (act_n <= 0 || (unsigned long)act_n >= image_size || (forcedCfg() >= 0 && forcedCfg() < 50)))
		act = nullptr;
	if (envInt("RELION_D2C_VERBOSE", 0))
	{
		static std::mutex m; static int nprint = 0;
		std::lock_guard<std::mutex> lk(m);
		if (nprint++ < 5)
			fprintf(stderr, "D2C O=%lu T=%lu P=%lu imgX=%d imgY=%d maxR=%d mdlX=%d mdlXY=%d mdlZ=%d initY=%d initZ=%d pad=%g widet=%d\n",
				orientation_num, translation_num, image_size, projector.imgX, projector.imgY, projector.maxR,
				projector.mdlX, projector.mdlXY, projector.mdlZ, projector.mdlInitY, projector.mdlInitZ,
				(double)projector.padding_factor, wideTMode());
	}
	bool expanded = (mode == 2);
	int O = (int)orientation_num, T = (int)translation_num, P = act ? act_n : (int)image_size;
	prepare(scratch, trans_x, trans_y, Fimg_real, Fimg_imag, corr_img, T, P, projector, stream, expanded, act);
	const float2 *img_t = reinterpret_cast<const float2 *>(scratch);
	const float2 *pxy = reinterpret_cast<const float2 *>(scratch + 2 * (size_t)T * P);
	const XFLOAT *fp = scratch + 2 * (size_t)T * P + 2 * (size_t)P;
	const XFLOAT *Bt = fp + (size_t)P;

	const int wt = wideTMode();
	const bool use_widet = !expanded && forcedCfg() < 0 && wt > 0 && T > 21 && T <= 64;
	if (use_widet)
	{
		if (wt == 2 && !dbgMode())
		{
			const size_t nvals = (size_t)O * (size_t)T;
			XFLOAT *d_ref = nullptr;
			if (cudaMalloc((void **)&d_ref, nvals * sizeof(XFLOAT)) == cudaSuccess && d_ref != nullptr)
			{
				cudaMemcpyAsync(d_ref, diff2s, nvals * sizeof(XFLOAT), cudaMemcpyDeviceToDevice, stream);
				launchAll<false>(50, eulers, img_t, fp, Bt, pxy, projector, d_ref, O, T, P, stream);
				launchWideT(eulers, img_t, fp, pxy, projector, diff2s, O, T, P, stream);
				std::vector<XFLOAT> h_ref(nvals), h_new(nvals);
				cudaMemcpyAsync(h_ref.data(), d_ref, nvals * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream);
				cudaMemcpyAsync(h_new.data(), diff2s, nvals * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream);
				cudaStreamSynchronize(stream);
				cudaFree(d_ref);
				double mabs = 0.0, mrel = 0.0;
				for (size_t i = 0; i < nvals; i++)
				{
					const double a = (double)h_ref[i];
					const double b = (double)h_new[i];
					const double d = fabs(a - b);
					const double denom = std::max(fabs(a), 1e-12);
					mabs = std::max(mabs, d);
					mrel = std::max(mrel, d / denom);
				}
				{
					WideTCheckStats &s = wideTCheckStats();
					std::lock_guard<std::mutex> lk(s.mtx);
					s.calls++;
					s.values += (long)nvals;
					s.max_abs = std::max(s.max_abs, mabs);
					s.max_rel = std::max(s.max_rel, mrel);
				}
				if (mrel > 5e-5)
				{
					fprintf(stderr, "D2C_WIDET SELF-CHECK FAILED: O=%d T=%d P=%d max_rel=%.6g (> 5e-5) max_abs=%.6g\n",
							O, T, P, mrel, mabs);
					std::abort();
				}
				return true;
			}
			cudaGetLastError();
			if (d_ref) cudaFree(d_ref);
		}
		launchWideT(eulers, img_t, fp, pxy, projector, diff2s, O, T, P, stream);
		return true;
	}

	if (expanded)
		launchAll<true>(forcedCfg(), eulers, img_t, fp, Bt, pxy, projector, diff2s, O, T, P, stream);
	else
		launchAll<false>(forcedCfg(), eulers, img_t, fp, Bt, pxy, projector, diff2s, O, T, P, stream);
	return true;
}

/* ---------------- debug comparison against the original kernel (RELION_D2C_CHECK=1) ---------------- */
struct CheckStats
{
	std::mutex mtx;
	long calls = 0, values = 0;
	double max_abs = 0, max_rel = 0;          // on raw diff2 values
	double max_abs_rel_to_min = 0;            // on diff2 - min(diff2) (what the weights see), all values
	double max_abs_rel_to_min_sig = 0;        // same, only where orig - min < 30 (non-negligible weights)
	double sum_abs = 0;
	double max_val = 0;
	~CheckStats()
	{
		if (calls)
			fprintf(stderr, "D2C_CHECK impl=%d calls=%ld values=%ld max_abs=%.6g max_rel=%.6g mean_abs=%.6g "
					"max_abs(d2-min)=%.6g max_abs(d2-min | d2-min<30)=%.6g max_diff2=%.6g\n",
					impl(), calls, values, max_abs, max_rel, sum_abs / (double)values,
					max_abs_rel_to_min, max_abs_rel_to_min_sig, max_val);
	}
};
inline CheckStats &checkStats() { static CheckStats s; return s; }

inline void compare(const XFLOAT *d_orig, const XFLOAT *d_new, size_t n, cudaStream_t stream)
{
	std::vector<XFLOAT> a(n), b(n);
	cudaMemcpyAsync(a.data(), d_orig, n * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream);
	cudaMemcpyAsync(b.data(), d_new, n * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream);
	cudaStreamSynchronize(stream);
	double mina = 1e300, minb = 1e300;
	for (size_t i = 0; i < n; i++) { mina = std::min(mina, (double)a[i]); minb = std::min(minb, (double)b[i]); }
	double mabs = 0, mrel = 0, mmin = 0, mmins = 0, sabs = 0, mval = 0;
	for (size_t i = 0; i < n; i++)
	{
		double d = fabs((double)a[i] - (double)b[i]);
		if (d > 0.05 && envInt("RELION_D2C_CHECKPRINT", 0))
		{
			static std::atomic<int> np(0);
			if (np++ < 40) fprintf(stderr, "D2C_DEV n=%zu i=%zu orig=%.6f new=%.6f\n", n, i, (double)a[i], (double)b[i]);
		}
		mabs = std::max(mabs, d);
		sabs += d;
		mval = std::max(mval, fabs((double)a[i]));
		if (a[i] != 0) mrel = std::max(mrel, d / fabs((double)a[i]));
		double dm = fabs(((double)a[i] - mina) - ((double)b[i] - minb));
		mmin = std::max(mmin, dm);
		if ((double)a[i] - mina < 30.) mmins = std::max(mmins, dm);
	}
	CheckStats &s = checkStats();
	std::lock_guard<std::mutex> lk(s.mtx);
	s.calls++; s.values += n; s.sum_abs += sabs;
	s.max_abs = std::max(s.max_abs, mabs); s.max_rel = std::max(s.max_rel, mrel);
	s.max_abs_rel_to_min = std::max(s.max_abs_rel_to_min, mmin);
	s.max_abs_rel_to_min_sig = std::max(s.max_abs_rel_to_min_sig, mmins);
	s.max_val = std::max(s.max_val, mval);
}

} // namespace d2c_tiled

#endif
