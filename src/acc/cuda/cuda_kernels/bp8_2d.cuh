// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#ifndef BP8_2D_CUH_
#define BP8_2D_CUH_

/*
 * Wave F-B (Class2D E-Step Engine): Multi-Class Pixel-Tiled BP8-2D<DO_GRAD>
 *
 * Replaces K tiny per-class <<<orientation_num, 128>>> 2D backprojection launches
 * with a single unified pixel-tiled multi-class grid across all active classes:
 *   - Uses i86tab pre-shifted Fourier images (TAB=1) to eliminate inner-loop sincosf
 *   - Hoists `- ref * sum_w` out of the translation loop for VDAM (DO_GRAD=true)
 *   - Samples 2D references directly from layered2DTex (or AccProjectorKernel in single-class mode)
 *   - Coalesces adjacent orientations hitting the same 2D bilinear (x0, y0) cell in registers
 *
 * Runtime control:
 *   RELION_BP8_2D = 1 (default): enable BP8-2D
 *                 = 0          : disable (use legacy cuda_kernel_backproject2D[_SGD])
 *                 = 2          : enable + live self-check vs legacy backproject2D[_SGD]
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
#include "src/acc/acc_ptr.h"
#include "src/acc/acc_projector.h"
#include "src/acc/acc_backprojector.h"
#include "src/acc/cuda/cuda_kernels/cuda_device_utils.cuh"
#include "src/acc/cuda/cuda_kernels/BP.cuh"

namespace bp8_2d {

inline int mode()
{
	static const int m = []() {
		const char *e = std::getenv("RELION_BP8_2D");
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
			std::fprintf(stderr, "BP8_2D_CHECK %s checked=%llu mismatches=%llu\n",
					mismatches.load() ? "mismatch" : "ok",
					(unsigned long long)checked.load(),
					(unsigned long long)mismatches.load());
	}
};

inline Totals &totals() { static Totals t; return t; }

static constexpr unsigned kThreads    = 128;
static constexpr unsigned kTileOrients = 4;
static constexpr int      kMaxSigSmem = 512;

struct Bp2DClassDesc
{
	const XFLOAT *g_eulers;
	const XFLOAT *g_weights;
	XFLOAT       *g_model_real;
	XFLOAT       *g_model_imag;
	XFLOAT       *g_model_weight;
	XFLOAT        inv_weight_norm;
	int           iclass;          // layer index into layered2DTex
	unsigned      ori_num;
	unsigned      mdl_x;
	int           mdl_inity;
	int           max_r2_out;
	XFLOAT        padding_factor;
	XFLOAT        pad_ratio;
	int           proj_max_r2_pad;
	int           proj_mdl_inity;
};

struct Bp2DTileDesc
{
	int      class_idx; // index into d_classes[]
	unsigned o_beg;
	unsigned o_end;
};

__device__ __forceinline__ void scatter2DCell(
	size_t base,
	size_t mdl_x,
	const XFLOAT *acc_r,
	const XFLOAT *acc_i,
	const XFLOAT *acc_w,
	XFLOAT *g_r,
	XFLOAT *g_i,
	XFLOAT *g_w)
{
	const size_t idx[4] = { base, base + 1, base + mdl_x, base + mdl_x + 1 };
#pragma unroll
	for (int k = 0; k < 4; k++)
	{
		if (acc_w[k] != (XFLOAT)0.0 || acc_r[k] != (XFLOAT)0.0 || acc_i[k] != (XFLOAT)0.0)
		{
			cuda_atomic_add(&g_r[idx[k]], acc_r[k]);
			cuda_atomic_add(&g_i[idx[k]], acc_i[k]);
			cuda_atomic_add(&g_w[idx[k]], acc_w[k]);
		}
	}
}

#ifdef RELION_CUDA_FLOAT2_TEX
template <bool DO_GRAD, bool CTF_PREMULTIPLIED, int TAB>
__global__ void __launch_bounds__(kThreads)
cuda_kernel_bp8_2d_multi(
	const Bp2DClassDesc * __restrict__ d_classes,
	const Bp2DTileDesc  * __restrict__ d_tiles,
	cudaTextureObject_t texLayered,
	const XFLOAT * __restrict__ g_img_real,
	const XFLOAT * __restrict__ g_img_imag,
	const XFLOAT * __restrict__ g_trans_x,
	const XFLOAT * __restrict__ g_trans_y,
	const XFLOAT * __restrict__ g_Minvsigma2s,
	const XFLOAT * __restrict__ g_ctfs,
	const float2 * __restrict__ g_tab,
	unsigned long translation_num,
	XFLOAT significant_weight,
	unsigned img_x,
	unsigned img_y,
	unsigned img_xy)
{
	__shared__ float2 s_pwt[kMaxSigSmem]; // (wn, uint_as_float(itrans))
	__shared__ XFLOAT s_eul[4];
	__shared__ int    s_nsig;
	__shared__ XFLOAT s_sum_w;

	const unsigned tid = threadIdx.x;
	const Bp2DTileDesc tile = d_tiles[blockIdx.x];
	const Bp2DClassDesc cls = d_classes[tile.class_idx];

	const unsigned px = blockIdx.y * kThreads + tid;
	bool pix_active = (px < img_xy);

	int x = 0, y = 0;
	XFLOAT minvsigma2 = 0.0f, ctf = 0.0f, scale_w = 0.0f, scale_w_ctf = 0.0f;
	XFLOAT img_real = 0.0f, img_imag = 0.0f;
	if (pix_active)
	{
		y = (int)(px / img_x);
		x = (int)(px - (unsigned)y * img_x);
		if (y > (int)(img_y / 2))
			y -= (int)img_y;
		minvsigma2 = __ldg(&g_Minvsigma2s[px]);
		ctf        = __ldg(&g_ctfs[px]);
		scale_w    = CTF_PREMULTIPLIED ? minvsigma2 : (ctf * minvsigma2);
		scale_w_ctf = scale_w * ctf;
		if (scale_w_ctf <= 0.0f)
			pix_active = false;
		else if (TAB == 0)
		{
			img_real = __ldg(&g_img_real[px]);
			img_imag = __ldg(&g_img_imag[px]);
		}
	}

	const size_t mdl_x_sz = (size_t)cls.mdl_x;
	const float proj_offY = 0.5f - (float)cls.proj_mdl_inity;
	const bool same_pad = (cls.pad_ratio == 1.0f);

	bool have = false;
	size_t cur_base = 0;
	XFLOAT acc_r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	XFLOAT acc_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	XFLOAT acc_w[4] = {0.0f, 0.0f, 0.0f, 0.0f};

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
					const XFLOAT wn = w * cls.inv_weight_norm;
					lsum += wn;
					const int pos = base + __popc(mask & ((1u << tid) - 1u));
					if (pos < kMaxSigSmem)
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
			XFLOAT xp = s_eul[0] * x + s_eul[1] * y;
			XFLOAT yp = s_eul[2] * x + s_eul[3] * y;
			if ((xp * xp + yp * yp) <= cls.max_r2_out)
			{
				const XFLOAT Fweight = sum_w * scale_w_ctf;
				if (Fweight > 0.0f)
				{
					XFLOAT real = 0.0f, imag = 0.0f;
					if (nsig <= kMaxSigSmem)
					{
						int k = 0;
						if (TAB == 1)
						{
							for (; k + 4 <= nsig; k += 4)
							{
								float2 e0 = s_pwt[k + 0], e1 = s_pwt[k + 1], e2 = s_pwt[k + 2], e3 = s_pwt[k + 3];
								float2 v0 = g_tab[(size_t)__float_as_uint(e0.y) * img_xy + px];
								float2 v1 = g_tab[(size_t)__float_as_uint(e1.y) * img_xy + px];
								float2 v2 = g_tab[(size_t)__float_as_uint(e2.y) * img_xy + px];
								float2 v3 = g_tab[(size_t)__float_as_uint(e3.y) * img_xy + px];
								real = fmaf(v0.x, e0.x, fmaf(v1.x, e1.x, fmaf(v2.x, e2.x, fmaf(v3.x, e3.x, real))));
								imag = fmaf(v0.y, e0.x, fmaf(v1.y, e1.x, fmaf(v2.y, e2.x, fmaf(v3.y, e3.x, imag))));
							}
						}
						for (; k < nsig; k++)
						{
							const float2 ek = s_pwt[k];
							const unsigned it = __float_as_uint(ek.y);
							XFLOAT tr, ti;
							if (TAB == 1)
							{
								const float2 v = g_tab[(size_t)it * img_xy + px];
								tr = v.x;
								ti = v.y;
							}
							else
							{
								translatePixel(x, y, __ldg(&g_trans_x[it]), __ldg(&g_trans_y[it]), img_real, img_imag, tr, ti);
							}
							real = fmaf(tr, ek.x, real);
							imag = fmaf(ti, ek.x, imag);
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
								const XFLOAT wn = w * cls.inv_weight_norm;
								XFLOAT tr, ti;
								if (TAB == 1)
								{
									const float2 v = g_tab[(size_t)it * img_xy + px];
									tr = v.x;
									ti = v.y;
								}
								else
								{
									translatePixel(x, y, __ldg(&g_trans_x[it]), __ldg(&g_trans_y[it]), img_real, img_imag, tr, ti);
								}
								real = fmaf(tr, wn, real);
								imag = fmaf(ti, wn, imag);
							}
						}
					}

					if (DO_GRAD)
					{
						const XFLOAT xs = same_pad ? xp : (xp * cls.pad_ratio);
						const XFLOAT ys = same_pad ? yp : (yp * cls.pad_ratio);
						const int r2s = (int)(xs * xs + ys * ys);
						XFLOAT rr = 0.0f, ri = 0.0f;
						if (r2s <= cls.proj_max_r2_pad)
						{
							const float sgn = (xs < 0.0f) ? -1.0f : 1.0f;
							const float2 v = ::tex2DLayered<float2>(texLayered,
								__fmaf_rn(xs, sgn, 0.5f),
								__fmaf_rn(ys, sgn, proj_offY),
								cls.iclass);
							rr = v.x * ctf;
							ri = (sgn * v.y) * ctf;
						}
						real = fmaf(-rr, sum_w, real);
						imag = fmaf(-ri, sum_w, imag);
					}

					real *= scale_w;
					imag *= scale_w;

					if (xp < 0.0f)
					{
						xp = -xp;
						yp = -yp;
						imag = -imag;
					}

					const int x0 = (int)floorf(xp);
					const XFLOAT fx = xp - (XFLOAT)x0;
					int y0 = (int)floorf(yp);
					const XFLOAT fy = yp - (XFLOAT)y0;
					y0 -= cls.mdl_inity;

					const XFLOAT mfx = 1.0f - fx;
					const XFLOAT mfy = 1.0f - fy;
					const XFLOAT dd[4] = { mfy * mfx, mfy * fx, fy * mfx, fy * fx };
					const size_t base = (size_t)y0 * mdl_x_sz + (size_t)x0;

					if (have && base != cur_base)
					{
						scatter2DCell(cur_base, mdl_x_sz, acc_r, acc_i, acc_w,
							cls.g_model_real, cls.g_model_imag, cls.g_model_weight);
#pragma unroll
						for (int k = 0; k < 4; k++) { acc_r[k] = 0.0f; acc_i[k] = 0.0f; acc_w[k] = 0.0f; }
					}
#pragma unroll
					for (int k = 0; k < 4; k++)
					{
						if (dd[k] > (XFLOAT)0.0)
						{
							acc_r[k] = fmaf(dd[k], real, acc_r[k]);
							acc_i[k] = fmaf(dd[k], imag, acc_i[k]);
							acc_w[k] = fmaf(dd[k], Fweight, acc_w[k]);
						}
					}
					cur_base = base;
					have = true;
				}
			}
		}
		__syncthreads();
	}

	if (have)
		scatter2DCell(cur_base, mdl_x_sz, acc_r, acc_i, acc_w,
			cls.g_model_real, cls.g_model_imag, cls.g_model_weight);
}
#endif // RELION_CUDA_FLOAT2_TEX

// Single-class pixel-tiled BP8-2D (used by runBackProjectKernel and when !layered2DValid).
template <bool DO_GRAD, bool CTF_PREMULTIPLIED, int TAB>
__global__ void __launch_bounds__(kThreads)
cuda_kernel_bp8_2d_single(
	AccProjectorKernel projector,
	const XFLOAT * __restrict__ g_img_real,
	const XFLOAT * __restrict__ g_img_imag,
	const XFLOAT * __restrict__ g_trans_x,
	const XFLOAT * __restrict__ g_trans_y,
	const XFLOAT * __restrict__ g_weights,
	const XFLOAT * __restrict__ g_Minvsigma2s,
	const XFLOAT * __restrict__ g_ctfs,
	const float2 * __restrict__ g_tab,
	unsigned long translation_num,
	unsigned long orientation_num,
	XFLOAT significant_weight,
	XFLOAT inv_weight_norm,
	const XFLOAT * __restrict__ g_eulers,
	XFLOAT *g_model_real,
	XFLOAT *g_model_imag,
	XFLOAT *g_model_weight,
	int max_r2_out,
	XFLOAT padding_factor,
	unsigned img_x,
	unsigned img_y,
	unsigned img_xy,
	unsigned mdl_x,
	int mdl_inity)
{
	__shared__ float2 s_pwt[kMaxSigSmem];
	__shared__ XFLOAT s_eul[4];
	__shared__ int    s_nsig;
	__shared__ XFLOAT s_sum_w;

	const unsigned tid = threadIdx.x;
	const unsigned o_beg = blockIdx.y * kTileOrients;
	const unsigned o_end = min((unsigned)orientation_num, o_beg + kTileOrients);
	if (o_beg >= o_end) return;

	const unsigned px = blockIdx.x * kThreads + tid;
	bool pix_active = (px < img_xy);

	int x = 0, y = 0;
	XFLOAT minvsigma2 = 0.0f, ctf = 0.0f, scale_w = 0.0f, scale_w_ctf = 0.0f;
	XFLOAT img_real = 0.0f, img_imag = 0.0f;
	if (pix_active)
	{
		y = (int)(px / img_x);
		x = (int)(px - (unsigned)y * img_x);
		if (y > (int)(img_y / 2))
			y -= (int)img_y;
		minvsigma2 = __ldg(&g_Minvsigma2s[px]);
		ctf        = __ldg(&g_ctfs[px]);
		scale_w    = CTF_PREMULTIPLIED ? minvsigma2 : (ctf * minvsigma2);
		scale_w_ctf = scale_w * ctf;
		if (scale_w_ctf <= 0.0f)
			pix_active = false;
		else if (TAB == 0)
		{
			img_real = __ldg(&g_img_real[px]);
			img_imag = __ldg(&g_img_imag[px]);
		}
	}

	const size_t mdl_x_sz = (size_t)mdl_x;
	const bool same_pad = (projector.padding_factor == padding_factor);
	const XFLOAT pad_ratio = same_pad ? 1.0f : (projector.padding_factor / padding_factor);

	bool have = false;
	size_t cur_base = 0;
	XFLOAT acc_r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	XFLOAT acc_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	XFLOAT acc_w[4] = {0.0f, 0.0f, 0.0f, 0.0f};

	for (unsigned o = o_beg; o < o_end; o++)
	{
		if (tid == 0)
		{
			s_eul[0] = g_eulers[(size_t)o * 9 + 0] * padding_factor;
			s_eul[1] = g_eulers[(size_t)o * 9 + 1] * padding_factor;
			s_eul[2] = g_eulers[(size_t)o * 9 + 3] * padding_factor;
			s_eul[3] = g_eulers[(size_t)o * 9 + 4] * padding_factor;
		}
		if (tid < 32)
		{
			int base = 0;
			XFLOAT lsum = 0.0f;
			const XFLOAT *w_row = g_weights + (size_t)o * translation_num;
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
					if (pos < kMaxSigSmem)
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
			XFLOAT xp = s_eul[0] * x + s_eul[1] * y;
			XFLOAT yp = s_eul[2] * x + s_eul[3] * y;
			if ((xp * xp + yp * yp) <= max_r2_out)
			{
				const XFLOAT Fweight = sum_w * scale_w_ctf;
				if (Fweight > 0.0f)
				{
					XFLOAT real = 0.0f, imag = 0.0f;
					if (nsig <= kMaxSigSmem)
					{
						int k = 0;
						if (TAB == 1)
						{
							for (; k + 4 <= nsig; k += 4)
							{
								float2 e0 = s_pwt[k + 0], e1 = s_pwt[k + 1], e2 = s_pwt[k + 2], e3 = s_pwt[k + 3];
								float2 v0 = g_tab[(size_t)__float_as_uint(e0.y) * img_xy + px];
								float2 v1 = g_tab[(size_t)__float_as_uint(e1.y) * img_xy + px];
								float2 v2 = g_tab[(size_t)__float_as_uint(e2.y) * img_xy + px];
								float2 v3 = g_tab[(size_t)__float_as_uint(e3.y) * img_xy + px];
								real = fmaf(v0.x, e0.x, fmaf(v1.x, e1.x, fmaf(v2.x, e2.x, fmaf(v3.x, e3.x, real))));
								imag = fmaf(v0.y, e0.x, fmaf(v1.y, e1.x, fmaf(v2.y, e2.x, fmaf(v3.y, e3.x, imag))));
							}
						}
						for (; k < nsig; k++)
						{
							const float2 ek = s_pwt[k];
							const unsigned it = __float_as_uint(ek.y);
							XFLOAT tr, ti;
							if (TAB == 1)
							{
								const float2 v = g_tab[(size_t)it * img_xy + px];
								tr = v.x;
								ti = v.y;
							}
							else
							{
								translatePixel(x, y, __ldg(&g_trans_x[it]), __ldg(&g_trans_y[it]), img_real, img_imag, tr, ti);
							}
							real = fmaf(tr, ek.x, real);
							imag = fmaf(ti, ek.x, imag);
						}
					}
					else
					{
						const XFLOAT *w_row = g_weights + (size_t)o * translation_num;
						for (unsigned long it = 0; it < translation_num; it++)
						{
							const XFLOAT w = __ldg(&w_row[it]);
							if (w >= significant_weight)
							{
								const XFLOAT wn = w * inv_weight_norm;
								XFLOAT tr, ti;
								if (TAB == 1)
								{
									const float2 v = g_tab[(size_t)it * img_xy + px];
									tr = v.x;
									ti = v.y;
								}
								else
								{
									translatePixel(x, y, __ldg(&g_trans_x[it]), __ldg(&g_trans_y[it]), img_real, img_imag, tr, ti);
								}
								real = fmaf(tr, wn, real);
								imag = fmaf(ti, wn, imag);
							}
						}
					}

					if (DO_GRAD)
					{
						XFLOAT rr = 0.0f, ri = 0.0f;
						if (same_pad)
							projector.sample2D(xp, yp, rr, ri);
						else
							projector.sample2D(xp * pad_ratio, yp * pad_ratio, rr, ri);
						rr *= ctf;
						ri *= ctf;
						real = fmaf(-rr, sum_w, real);
						imag = fmaf(-ri, sum_w, imag);
					}

					real *= scale_w;
					imag *= scale_w;

					if (xp < 0.0f)
					{
						xp = -xp;
						yp = -yp;
						imag = -imag;
					}

					const int x0 = (int)floorf(xp);
					const XFLOAT fx = xp - (XFLOAT)x0;
					int y0 = (int)floorf(yp);
					const XFLOAT fy = yp - (XFLOAT)y0;
					y0 -= mdl_inity;

					const XFLOAT mfx = 1.0f - fx;
					const XFLOAT mfy = 1.0f - fy;
					const XFLOAT dd[4] = { mfy * mfx, mfy * fx, fy * mfx, fy * fx };
					const size_t base = (size_t)y0 * mdl_x_sz + (size_t)x0;

					if (have && base != cur_base)
					{
						scatter2DCell(cur_base, mdl_x_sz, acc_r, acc_i, acc_w,
							g_model_real, g_model_imag, g_model_weight);
#pragma unroll
						for (int k = 0; k < 4; k++) { acc_r[k] = 0.0f; acc_i[k] = 0.0f; acc_w[k] = 0.0f; }
					}
#pragma unroll
					for (int k = 0; k < 4; k++)
					{
						if (dd[k] > (XFLOAT)0.0)
						{
							acc_r[k] = fmaf(dd[k], real, acc_r[k]);
							acc_i[k] = fmaf(dd[k], imag, acc_i[k]);
							acc_w[k] = fmaf(dd[k], Fweight, acc_w[k]);
						}
					}
					cur_base = base;
					have = true;
				}
			}
		}
		__syncthreads();
	}

	if (have)
		scatter2DCell(cur_base, mdl_x_sz, acc_r, acc_i, acc_w,
			g_model_real, g_model_imag, g_model_weight);
}

inline void launchSingleClassRaw(
	AccBackprojector &BP,
	AccProjectorKernel &projector,
	XFLOAT *d_img_real,
	XFLOAT *d_img_imag,
	XFLOAT *trans_x,
	XFLOAT *trans_y,
	XFLOAT *d_weights,
	XFLOAT *d_Minvsigma2s,
	XFLOAT *d_ctfs,
	const float2 *d_tab,
	unsigned long translation_num,
	XFLOAT significant_weight,
	XFLOAT weight_norm,
	XFLOAT *d_eulers,
	int imgX,
	int imgY,
	unsigned long imageCount,
	bool do_grad,
	bool ctf_premultiplied,
	XFLOAT *dst_real,
	XFLOAT *dst_imag,
	XFLOAT *dst_weight,
	cudaStream_t stream)
{
	if (imageCount == 0 || imgX <= 0 || imgY <= 0)
		return;
	const unsigned img_xy = (unsigned)imgX * (unsigned)imgY;
	const unsigned npxb = (img_xy + kThreads - 1u) / kThreads;
	const unsigned ntiles = (unsigned)((imageCount + kTileOrients - 1ul) / kTileOrients);
	const dim3 grid(npxb, ntiles);
	const int max_r2_out = (int)(BP.maxR2 * BP.padding_factor * BP.padding_factor);
	const XFLOAT inv_wn = (XFLOAT)1.0 / weight_norm;

#define BP8_2D_SINGLE_LAUNCH(G, C, T) \
	cuda_kernel_bp8_2d_single<G, C, T><<<grid, kThreads, 0, stream>>>( \
		projector, d_img_real, d_img_imag, trans_x, trans_y, d_weights, d_Minvsigma2s, d_ctfs, d_tab, \
		translation_num, imageCount, significant_weight, inv_wn, d_eulers, \
		dst_real, dst_imag, dst_weight, max_r2_out, BP.padding_factor, \
		(unsigned)imgX, (unsigned)imgY, img_xy, (unsigned)BP.mdlX, BP.mdlInitY)

	const bool use_tab = (d_tab != nullptr);
	if (do_grad)
	{
		if (ctf_premultiplied) { if (use_tab) BP8_2D_SINGLE_LAUNCH(true, true, 1);  else BP8_2D_SINGLE_LAUNCH(true, true, 0); }
		else                   { if (use_tab) BP8_2D_SINGLE_LAUNCH(true, false, 1); else BP8_2D_SINGLE_LAUNCH(true, false, 0); }
	}
	else
	{
		if (ctf_premultiplied) { if (use_tab) BP8_2D_SINGLE_LAUNCH(false, true, 1);  else BP8_2D_SINGLE_LAUNCH(false, true, 0); }
		else                   { if (use_tab) BP8_2D_SINGLE_LAUNCH(false, false, 1); else BP8_2D_SINGLE_LAUNCH(false, false, 0); }
	}
#undef BP8_2D_SINGLE_LAUNCH
}

inline void verifySingleClass(
	AccBackprojector &BP,
	AccProjectorKernel &projector,
	XFLOAT *d_img_real,
	XFLOAT *d_img_imag,
	XFLOAT *trans_x,
	XFLOAT *trans_y,
	XFLOAT *d_weights,
	XFLOAT *d_Minvsigma2s,
	XFLOAT *d_ctfs,
	const float2 *d_tab,
	unsigned long translation_num,
	XFLOAT significant_weight,
	XFLOAT weight_norm,
	XFLOAT *d_eulers,
	int imgX,
	int imgY,
	unsigned long imageCount,
	bool do_grad,
	bool ctf_premultiplied,
	cudaStream_t stream)
{
	static std::atomic<int> chk_cnt{0};
	if (chk_cnt.fetch_add(1) >= 128)
		return;
	const size_t n = (size_t)BP.mdlXYZ;
	if (n == 0) return;
	const size_t bytes = n * sizeof(XFLOAT);
	XFLOAT *gr = nullptr, *gi = nullptr, *gw = nullptr;
	XFLOAT *rr = nullptr, *ri = nullptr, *rw = nullptr;
	if (cudaMalloc(&gr, bytes) != cudaSuccess || cudaMalloc(&gi, bytes) != cudaSuccess || cudaMalloc(&gw, bytes) != cudaSuccess ||
	    cudaMalloc(&rr, bytes) != cudaSuccess || cudaMalloc(&ri, bytes) != cudaSuccess || cudaMalloc(&rw, bytes) != cudaSuccess)
	{
		cudaGetLastError();
		if (gr) cudaFree(gr); if (gi) cudaFree(gi); if (gw) cudaFree(gw);
		if (rr) cudaFree(rr); if (ri) cudaFree(ri); if (rw) cudaFree(rw);
		return;
	}
	cudaMemsetAsync(gr, 0, bytes, stream); cudaMemsetAsync(gi, 0, bytes, stream); cudaMemsetAsync(gw, 0, bytes, stream);
	cudaMemsetAsync(rr, 0, bytes, stream); cudaMemsetAsync(ri, 0, bytes, stream); cudaMemsetAsync(rw, 0, bytes, stream);

	launchSingleClassRaw(BP, projector, d_img_real, d_img_imag, trans_x, trans_y, d_weights, d_Minvsigma2s, d_ctfs,
		d_tab, translation_num, significant_weight, weight_norm, d_eulers, imgX, imgY, imageCount,
		do_grad, ctf_premultiplied, gr, gi, gw, stream);

	if (do_grad)
	{
		if (ctf_premultiplied)
			cuda_kernel_backproject2D_SGD<true><<<imageCount, BP_2D_BLOCK_SIZE, 0, stream>>>(
				projector, d_img_real, d_img_imag, trans_x, trans_y, d_weights, d_Minvsigma2s, d_ctfs,
				translation_num, significant_weight, weight_norm, d_eulers, rr, ri, rw,
				BP.maxR, BP.maxR2, BP.padding_factor, imgX, imgY, imgX * imgY, BP.mdlX, BP.mdlInitY);
		else
			cuda_kernel_backproject2D_SGD<false><<<imageCount, BP_2D_BLOCK_SIZE, 0, stream>>>(
				projector, d_img_real, d_img_imag, trans_x, trans_y, d_weights, d_Minvsigma2s, d_ctfs,
				translation_num, significant_weight, weight_norm, d_eulers, rr, ri, rw,
				BP.maxR, BP.maxR2, BP.padding_factor, imgX, imgY, imgX * imgY, BP.mdlX, BP.mdlInitY);
	}
	else
	{
		if (ctf_premultiplied)
			cuda_kernel_backproject2D<true><<<imageCount, BP_2D_BLOCK_SIZE, 0, stream>>>(
				d_img_real, d_img_imag, trans_x, trans_y, d_weights, d_Minvsigma2s, d_ctfs,
				translation_num, significant_weight, weight_norm, d_eulers, rr, ri, rw,
				BP.maxR, BP.maxR2, BP.padding_factor, imgX, imgY, imgX * imgY, BP.mdlX, BP.mdlInitY);
		else
			cuda_kernel_backproject2D<false><<<imageCount, BP_2D_BLOCK_SIZE, 0, stream>>>(
				d_img_real, d_img_imag, trans_x, trans_y, d_weights, d_Minvsigma2s, d_ctfs,
				translation_num, significant_weight, weight_norm, d_eulers, rr, ri, rw,
				BP.maxR, BP.maxR2, BP.padding_factor, imgX, imgY, imgX * imgY, BP.mdlX, BP.mdlInitY);
	}

	std::vector<XFLOAT> h_gr(n), h_gi(n), h_gw(n), h_rr(n), h_ri(n), h_rw(n);
	cudaMemcpyAsync(h_gr.data(), gr, bytes, cudaMemcpyDeviceToHost, stream);
	cudaMemcpyAsync(h_gi.data(), gi, bytes, cudaMemcpyDeviceToHost, stream);
	cudaMemcpyAsync(h_gw.data(), gw, bytes, cudaMemcpyDeviceToHost, stream);
	cudaMemcpyAsync(h_rr.data(), rr, bytes, cudaMemcpyDeviceToHost, stream);
	cudaMemcpyAsync(h_ri.data(), ri, bytes, cudaMemcpyDeviceToHost, stream);
	cudaMemcpyAsync(h_rw.data(), rw, bytes, cudaMemcpyDeviceToHost, stream);
	cudaStreamSynchronize(stream);

	cudaFree(gr); cudaFree(gi); cudaFree(gw);
	cudaFree(rr); cudaFree(ri); cudaFree(rw);

	auto checkArr = [&](const std::vector<XFLOAT> &a, const std::vector<XFLOAT> &b, const char *tag) {
		double e2 = 0.0, r2 = 0.0;
		for (size_t i = 0; i < n; i++)
		{
			const double rv = (double)b[i];
			const double dv = (double)a[i] - rv;
			e2 += dv * dv;
			r2 += rv * rv;
		}
		if (r2 > 1e-12 && std::sqrt(e2 / r2) > 5e-4)
		{
			totals().mismatches++;
			std::fprintf(stderr, "BP8_2D=2 mismatch (%s): rel_l2=%.6g do_grad=%d\n",
					tag, std::sqrt(e2 / r2), (int)do_grad);
			REPORT_ERROR(std::string("RELION_BP8_2D=2 self-check mismatch on ") + tag);
		}
	};
	checkArr(h_gr, h_rr, "mdlReal");
	checkArr(h_gi, h_ri, "mdlImag");
	checkArr(h_gw, h_rw, "mdlWeight");
	totals().checked++;
}

inline void launchSingleClass(
	AccBackprojector &BP,
	AccProjectorKernel &projector,
	XFLOAT *d_img_real,
	XFLOAT *d_img_imag,
	XFLOAT *trans_x,
	XFLOAT *trans_y,
	XFLOAT *d_weights,
	XFLOAT *d_Minvsigma2s,
	XFLOAT *d_ctfs,
	const float2 *d_tab,
	unsigned long translation_num,
	XFLOAT significant_weight,
	XFLOAT weight_norm,
	XFLOAT *d_eulers,
	int imgX,
	int imgY,
	unsigned long imageCount,
	bool do_grad,
	bool ctf_premultiplied,
	cudaStream_t stream)
{
	if (checking())
	{
		verifySingleClass(BP, projector, d_img_real, d_img_imag, trans_x, trans_y, d_weights, d_Minvsigma2s, d_ctfs,
			d_tab, translation_num, significant_weight, weight_norm, d_eulers, imgX, imgY, imageCount,
			do_grad, ctf_premultiplied, stream);
	}
	launchSingleClassRaw(BP, projector, d_img_real, d_img_imag, trans_x, trans_y, d_weights, d_Minvsigma2s, d_ctfs,
		d_tab, translation_num, significant_weight, weight_norm, d_eulers, imgX, imgY, imageCount,
		do_grad, ctf_premultiplied, BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight, stream);
}

#ifdef RELION_CUDA_FLOAT2_TEX
struct BpPinnedStage
{
	static constexpr size_t kHalfBytes = 512ULL << 10; // 512 KiB per half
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
			if (ev[i] != nullptr) { cudaEventDestroy(ev[i]); ev[i] = nullptr; }
			evSet[i] = false;
		}
		if (switched)
			cudaSetDevice(prevDev);
	}
	~BpPinnedStage()
	{
		int tmpDev = 0;
		if (cudaGetDevice(&tmpDev) == cudaErrorCudartUnloading)
			return;
		resetEvents(false);
		for (int i = 0; i < 2; i++)
			if (buf[i] != nullptr) { cudaFreeHost(buf[i]); buf[i] = nullptr; }
	}
	bool ensureInit()
	{
		int curDev = 0;
		if (cudaGetDevice(&curDev) != cudaSuccess) { cudaGetLastError(); return false; }
		if (dev != curDev) { resetEvents(dev >= 0); dev = curDev; cur = 0; off = 0; }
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
			return cudaMemcpyAsync(dstDev, srcHost, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
		if (off + aligned > kHalfBytes)
		{
			cudaEventRecord(ev[cur], stream);
			evSet[cur] = true;
			cur ^= 1;
			off = 0;
			if (evSet[cur]) { cudaEventSynchronize(ev[cur]); evSet[cur] = false; }
		}
		uint8_t *slot = buf[cur] + off;
		off += aligned;
		std::memcpy(slot, srcHost, bytes);
		return cudaMemcpyAsync(dstDev, slot, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
	}
};

template <typename T>
inline bool uploadDesc(AccPtr<T> &dst, const T *src, size_t count, cudaStream_t stream)
{
	static thread_local BpPinnedStage stage;
	if (count == 0) return true;
	if (dst.getSize() != count) dst.setSize(count);
	if (dst.getDevicePtr() == nullptr) dst.deviceAlloc();
	return stage.upload((void *)(~dst), (const void *)src, count * sizeof(T), stream);
}

inline bool launchMultiClass(
	const std::vector<Bp2DClassDesc> &h_classes,
	cudaTextureObject_t texLayered,
	const XFLOAT *d_img_real,
	const XFLOAT *d_img_imag,
	const XFLOAT *d_trans_x,
	const XFLOAT *d_trans_y,
	const XFLOAT *d_Minvsigma2s,
	const XFLOAT *d_ctfs,
	const float2 *d_tab,
	unsigned long translation_num,
	XFLOAT significant_weight,
	int imgX,
	int imgY,
	bool do_grad,
	bool ctf_premultiplied,
	AccPtrFactory &ptrFactory,
	cudaStream_t stream)
{
	if (h_classes.empty() || imgX <= 0 || imgY <= 0)
		return true;

	std::vector<Bp2DTileDesc> h_tiles;
	h_tiles.reserve(h_classes.size() * 2);
	for (size_t ci = 0; ci < h_classes.size(); ci++)
	{
		const unsigned onum = h_classes[ci].ori_num;
		for (unsigned o0 = 0; o0 < onum; o0 += kTileOrients)
		{
			h_tiles.push_back(Bp2DTileDesc{
				(int)ci,
				o0,
				std::min(onum, o0 + kTileOrients)
			});
		}
	}
	if (h_tiles.empty())
		return true;

	AccPtr<Bp2DClassDesc> d_classes = ptrFactory.make<Bp2DClassDesc>(h_classes.size());
	AccPtr<Bp2DTileDesc>  d_tiles   = ptrFactory.make<Bp2DTileDesc>(h_tiles.size());
	if (!uploadDesc(d_classes, h_classes.data(), h_classes.size(), stream) ||
	    !uploadDesc(d_tiles, h_tiles.data(), h_tiles.size(), stream))
		return false;

	const unsigned img_xy = (unsigned)imgX * (unsigned)imgY;
	const unsigned npxb = (img_xy + kThreads - 1u) / kThreads;
	if (npxb > 65535u)
		return false;
	const dim3 grid((unsigned)h_tiles.size(), npxb);
	const bool use_tab = (d_tab != nullptr);

#define BP8_2D_MULTI_LAUNCH(G, C, T) \
	cuda_kernel_bp8_2d_multi<G, C, T><<<grid, kThreads, 0, stream>>>( \
		~d_classes, ~d_tiles, texLayered, d_img_real, d_img_imag, d_trans_x, d_trans_y, \
		d_Minvsigma2s, d_ctfs, d_tab, translation_num, significant_weight, \
		(unsigned)imgX, (unsigned)imgY, img_xy)

	if (do_grad)
	{
		if (ctf_premultiplied) { if (use_tab) BP8_2D_MULTI_LAUNCH(true, true, 1);  else BP8_2D_MULTI_LAUNCH(true, true, 0); }
		else                   { if (use_tab) BP8_2D_MULTI_LAUNCH(true, false, 1); else BP8_2D_MULTI_LAUNCH(true, false, 0); }
	}
	else
	{
		if (ctf_premultiplied) { if (use_tab) BP8_2D_MULTI_LAUNCH(false, true, 1);  else BP8_2D_MULTI_LAUNCH(false, true, 0); }
		else                   { if (use_tab) BP8_2D_MULTI_LAUNCH(false, false, 1); else BP8_2D_MULTI_LAUNCH(false, false, 0); }
	}
#undef BP8_2D_MULTI_LAUNCH
	return cudaGetLastError() == cudaSuccess;
}

inline void verifyMultiClass(
	const std::vector<Bp2DClassDesc> &h_classes,
	const std::vector<AccBackprojector *> &bps,
	const std::vector<AccProjectorKernel> &projs,
	const std::vector<XFLOAT> &wnorms,
	cudaTextureObject_t texLayered,
	XFLOAT *d_img_real,
	XFLOAT *d_img_imag,
	XFLOAT *d_trans_x,
	XFLOAT *d_trans_y,
	XFLOAT *d_Minvsigma2s,
	XFLOAT *d_ctfs,
	const float2 *d_tab,
	unsigned long translation_num,
	XFLOAT significant_weight,
	int imgX,
	int imgY,
	bool do_grad,
	bool ctf_premultiplied,
	AccPtrFactory &ptrFactory,
	cudaStream_t stream)
{
	static std::atomic<int> chk_cnt{0};
	if (h_classes.empty() || chk_cnt.fetch_add(1) >= 64)
		return;

	const size_t nchk = std::min<size_t>(h_classes.size(), 4u);
	std::vector<Bp2DClassDesc> chk_classes(h_classes.begin(), h_classes.begin() + nchk);
	std::vector<XFLOAT *> gr(nchk, nullptr), gi(nchk, nullptr), gw(nchk, nullptr);
	std::vector<XFLOAT *> rr(nchk, nullptr), ri(nchk, nullptr), rw(nchk, nullptr);
	bool ok = true;
	for (size_t i = 0; i < nchk; i++)
	{
		const size_t bytes = (size_t)bps[i]->mdlXYZ * sizeof(XFLOAT);
		if (bytes == 0 ||
		    cudaMalloc(&gr[i], bytes) != cudaSuccess || cudaMalloc(&gi[i], bytes) != cudaSuccess || cudaMalloc(&gw[i], bytes) != cudaSuccess ||
		    cudaMalloc(&rr[i], bytes) != cudaSuccess || cudaMalloc(&ri[i], bytes) != cudaSuccess || cudaMalloc(&rw[i], bytes) != cudaSuccess)
		{
			cudaGetLastError();
			ok = false;
			break;
		}
		cudaMemsetAsync(gr[i], 0, bytes, stream); cudaMemsetAsync(gi[i], 0, bytes, stream); cudaMemsetAsync(gw[i], 0, bytes, stream);
		cudaMemsetAsync(rr[i], 0, bytes, stream); cudaMemsetAsync(ri[i], 0, bytes, stream); cudaMemsetAsync(rw[i], 0, bytes, stream);
		chk_classes[i].g_model_real   = gr[i];
		chk_classes[i].g_model_imag   = gi[i];
		chk_classes[i].g_model_weight = gw[i];
	}

	if (ok)
	{
		if (!launchMultiClass(chk_classes, texLayered, d_img_real, d_img_imag, d_trans_x, d_trans_y,
			d_Minvsigma2s, d_ctfs, d_tab, translation_num, significant_weight,
			imgX, imgY, do_grad, ctf_premultiplied, ptrFactory, stream))
		{
			totals().mismatches++;
			REPORT_ERROR("RELION_BP8_2D=2 multi-class self-check: launchMultiClass failed");
		}

		for (size_t i = 0; i < nchk; i++)
		{
			AccBackprojector &BP = *bps[i];
			const unsigned long ori = chk_classes[i].ori_num;
			if (do_grad)
			{
				if (ctf_premultiplied)
					cuda_kernel_backproject2D_SGD<true><<<ori, BP_2D_BLOCK_SIZE, 0, stream>>>(
						projs[i], d_img_real, d_img_imag, d_trans_x, d_trans_y,
						(XFLOAT *)chk_classes[i].g_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, wnorms[i], (XFLOAT *)chk_classes[i].g_eulers,
						rr[i], ri[i], rw[i], BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgX * imgY, BP.mdlX, BP.mdlInitY);
				else
					cuda_kernel_backproject2D_SGD<false><<<ori, BP_2D_BLOCK_SIZE, 0, stream>>>(
						projs[i], d_img_real, d_img_imag, d_trans_x, d_trans_y,
						(XFLOAT *)chk_classes[i].g_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, wnorms[i], (XFLOAT *)chk_classes[i].g_eulers,
						rr[i], ri[i], rw[i], BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgX * imgY, BP.mdlX, BP.mdlInitY);
			}
			else
			{
				if (ctf_premultiplied)
					cuda_kernel_backproject2D<true><<<ori, BP_2D_BLOCK_SIZE, 0, stream>>>(
						d_img_real, d_img_imag, d_trans_x, d_trans_y,
						(XFLOAT *)chk_classes[i].g_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, wnorms[i], (XFLOAT *)chk_classes[i].g_eulers,
						rr[i], ri[i], rw[i], BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgX * imgY, BP.mdlX, BP.mdlInitY);
				else
					cuda_kernel_backproject2D<false><<<ori, BP_2D_BLOCK_SIZE, 0, stream>>>(
						d_img_real, d_img_imag, d_trans_x, d_trans_y,
						(XFLOAT *)chk_classes[i].g_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, wnorms[i], (XFLOAT *)chk_classes[i].g_eulers,
						rr[i], ri[i], rw[i], BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgX * imgY, BP.mdlX, BP.mdlInitY);
			}
		}

		cudaStreamSynchronize(stream);

		for (size_t i = 0; i < nchk; i++)
		{
			const size_t n = (size_t)bps[i]->mdlXYZ;
			const size_t bytes = n * sizeof(XFLOAT);
			std::vector<XFLOAT> h_gr(n), h_gi(n), h_gw(n), h_rr(n), h_ri(n), h_rw(n);
			cudaMemcpy(h_gr.data(), gr[i], bytes, cudaMemcpyDeviceToHost);
			cudaMemcpy(h_gi.data(), gi[i], bytes, cudaMemcpyDeviceToHost);
			cudaMemcpy(h_gw.data(), gw[i], bytes, cudaMemcpyDeviceToHost);
			cudaMemcpy(h_rr.data(), rr[i], bytes, cudaMemcpyDeviceToHost);
			cudaMemcpy(h_ri.data(), ri[i], bytes, cudaMemcpyDeviceToHost);
			cudaMemcpy(h_rw.data(), rw[i], bytes, cudaMemcpyDeviceToHost);

			auto checkArr = [&](const std::vector<XFLOAT> &a, const std::vector<XFLOAT> &b, const char *tag) {
				double e2 = 0.0, r2 = 0.0;
				for (size_t k = 0; k < n; k++)
				{
					const double rv = (double)b[k];
					const double dv = (double)a[k] - rv;
					e2 += dv * dv;
					r2 += rv * rv;
				}
				if (r2 > 1e-12 && std::sqrt(e2 / r2) > 5e-4)
				{
					totals().mismatches++;
					std::fprintf(stderr, "BP8_2D_MULTI=2 mismatch (%s) class=%d do_grad=%d rel_l2=%.6g\n",
							tag, chk_classes[i].iclass, (int)do_grad, std::sqrt(e2 / r2));
					REPORT_ERROR(std::string("RELION_BP8_2D=2 multi-class self-check mismatch on ") + tag);
				}
			};
			checkArr(h_gr, h_rr, "mdlReal");
			checkArr(h_gi, h_ri, "mdlImag");
			checkArr(h_gw, h_rw, "mdlWeight");
			totals().checked++;
		}
	}

	for (size_t i = 0; i < nchk; i++)
	{
		if (gr[i]) cudaFree(gr[i]); if (gi[i]) cudaFree(gi[i]); if (gw[i]) cudaFree(gw[i]);
		if (rr[i]) cudaFree(rr[i]); if (ri[i]) cudaFree(ri[i]); if (rw[i]) cudaFree(rw[i]);
	}
}
#endif // RELION_CUDA_FLOAT2_TEX

} // namespace bp8_2d

#endif // _CUDA_ENABLED && !ACC_DOUBLE_PRECISION
#endif // BP8_2D_CUH_
