// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#ifndef CUDA_SKIP_ALIGN_KERNELS_CUH_
#define CUDA_SKIP_ALIGN_KERNELS_CUH_

#include <cstdlib>
#include <cuda_runtime.h>
#include "src/acc/cuda/cuda_settings.h"
#ifndef ACC_DOUBLE_PRECISION
#include "src/acc/cuda/bp_compact.h"
#endif
#include "src/acc/acc_projector.h"
#include "src/acc/acc_projectorkernel_impl.h"
#include "src/acc/cuda/cuda_kernels/cuda_device_utils.cuh"

#define SKIP_ALIGN_BLOCK_SIZE 256
#define SKIP_ALIGN_WARPS (SKIP_ALIGN_BLOCK_SIZE / 32)
#define SKIP_ALIGN_SHMEM_SHELLS 512

// Double-buffered --skip_align chunk pipeline toggle:
// 0 = single-slot, 1 = double-buffered 2-slot (default), 2 = double-buffered + live self-check vs single-slot.
// Respects RELION_STOCK_PARITY=1 -> 0.
inline int skipAlignDbufMode()
{
	static const int mode = []() {
		const char *sp = std::getenv("RELION_STOCK_PARITY");
		if (sp != nullptr && sp[0] != '\0' && std::atoi(sp) != 0)
			return 0;
		const char *e = std::getenv("RELION_SKIP_ALIGN_DBUF");
		if (e == nullptr || e[0] == '\0')
			return 1;
		int v = std::atoi(e);
		if (v < 0) v = 0;
		if (v > 2) v = 2;
		return v;
	}();
	return mode;
}

struct SkipAlignBPParam
{
	XFLOAT *d_mdlReal;
	XFLOAT *d_mdlImag;
	XFLOAT *d_mdlWeight;
#ifndef ACC_DOUBLE_PRECISION
	const bpcompact::BpCompactPlane *d_compactPlanes;
#endif
	int mdlX;
	int mdlY;
	int mdlZ;
	int mdlInitY;
	int mdlInitZ;
	int maxR2_vol;
	XFLOAT pad_ratio;
};

struct SkipAlignPrepMeta
{
	int shift_dx;
	int shift_dy;
	XFLOAT norm_scale;
	XFLOAT frac_tx;
	XFLOAT frac_ty;
	double K1_Axx;
	double K1_2Axy;
	double K1_Ayy;
	double K2;
	double gamma_const;
	double K4;
	double ctf_scale;
	double ctf2_group_scale;
};

__device__ __forceinline__ double skip_align_warp_reduce_sum(double v)
{
	#pragma unroll
	for (int offset = 16; offset > 0; offset >>= 1)
		v += __shfl_down_sync(0xffffffffu, v, offset);
	return v;
}

__device__ __forceinline__ double skip_align_atomic_add_double(double *addr, double val)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
	return atomicAdd(addr, val);
#else
	unsigned long long int *addr_ull = (unsigned long long int *)addr;
	unsigned long long int old = *addr_ull, assumed;
	do
	{
		assumed = old;
		old = atomicCAS(addr_ull, assumed,
		                __double_as_longlong(val + __longlong_as_double(assumed)));
	} while (assumed != old);
	return __longlong_as_double(old);
#endif
}

/**
 * Batched real-space norm_correction + integer translation (DONT_WRAP).
 * out(y, x) = in(y - dy, x - dx) * norm_scale (or 0 outside bounds).
 * Grid: dim3((fullY*fullY + 255)/256, B), Block: 256.
 */
__global__ void cuda_kernel_skip_align_shift_norm_2d(
	const XFLOAT * __restrict__ d_raw_in,
	XFLOAT * __restrict__ d_work_real,
	const SkipAlignPrepMeta * __restrict__ d_meta,
	int fullY)
{
	const int b = blockIdx.y;
	const int full_pix = fullY * fullY;
	const int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= full_pix)
		return;

	const SkipAlignPrepMeta m = d_meta[b];
	const int y = idx / fullY;
	const int x = idx - y * fullY;
	const int sy = y - m.shift_dy;
	const int sx = x - m.shift_dx;
	const size_t base = (size_t)b * (size_t)full_pix;

	XFLOAT val = (XFLOAT)0;
	if (sy >= 0 && sy < fullY && sx >= 0 && sx < fullY)
		val = d_raw_in[base + (size_t)sy * (size_t)fullY + (size_t)sx] * m.norm_scale;
	d_work_real[base + (size_t)idx] = val;
}

/**
 * In-place 1-block-per-particle exact FP64 2D softMaskOutsideMap (do_zero_mask == true).
 * Grid: dim3(B), Block: 256.
 */
__global__ void cuda_kernel_skip_align_softmask_2d(
	XFLOAT * __restrict__ d_work_real,
	int fullY,
	double radius,
	double cosine_width)
{
	const int b = blockIdx.x;
	const int tid = threadIdx.x;
	const int full_pix = fullY * fullY;
	const int halfY = fullY / 2;
	XFLOAT *img = d_work_real + (size_t)b * (size_t)full_pix;

	if (radius < 0.0)
		radius = 0.5 * (double)fullY;
	const double radius_p = radius + cosine_width;
	const double radius2 = radius * radius;
	const double radius_p2 = radius_p * radius_p;
	const double pi_over_cw = (cosine_width > 0.0) ? (3.14159265358979323846264338327950288 / cosine_width) : 0.0;

	double l_sum = 0.0;
	double l_sum_bg = 0.0;
	for (int idx = tid; idx < full_pix; idx += 256)
	{
		const int oy = idx / fullY;
		const int ox = idx - oy * fullY;
		const int i = oy - halfY;
		const int j = ox - halfY;
		const double r2 = (double)(i * i + j * j);
		if (r2 < radius2)
			continue;
		const double v = (double)img[idx];
		if (r2 > radius_p2)
		{
			l_sum += 1.0;
			l_sum_bg += v;
		}
		else
		{
			const double r = sqrt(r2);
			const double rc = 0.5 + 0.5 * cos(pi_over_cw * (radius_p - r));
			l_sum += rc;
			l_sum_bg += rc * v;
		}
	}

	__shared__ double s_sum[256];
	__shared__ double s_bg[256];
	s_sum[tid] = l_sum;
	s_bg[tid] = l_sum_bg;
	__syncthreads();

	for (int s = 128; s > 0; s >>= 1)
	{
		if (tid < s)
		{
			s_sum[tid] += s_sum[tid + s];
			s_bg[tid] += s_bg[tid + s];
		}
		__syncthreads();
	}

	const double sum_bg = (s_sum[0] != 0.0) ? (s_bg[0] / s_sum[0]) : 0.0;
	__syncthreads();

	for (int idx = tid; idx < full_pix; idx += 256)
	{
		const int oy = idx / fullY;
		const int ox = idx - oy * fullY;
		const int i = oy - halfY;
		const int j = ox - halfY;
		const double r2 = (double)(i * i + j * j);
		if (r2 < radius2)
			continue;
		if (r2 > radius_p2)
		{
			img[idx] = (XFLOAT)sum_bg;
		}
		else
		{
			const double r = sqrt(r2);
			const double rc = 0.5 + 0.5 * cos(pi_over_cw * (radius_p - r));
			const double v = (double)img[idx];
			img[idx] = (XFLOAT)((1.0 - rc) * v + rc * sum_bg);
		}
	}
}

/**
 * Fused post-2D-FFT windowing (fullY -> imgY), 1/fullY^2 normalization, CenterFFTbySign,
 * optional odd-Zernike phase demodulation, optional multi-MTF correction, and fractional
 * Fourier phase shift into split (d_out_r, d_out_i).
 * Grid: dim3((imgSize + 255)/256, B), Block: 256.
 */
__global__ void cuda_kernel_skip_align_post_fft_window_shift_2d(
	const ACCCOMPLEX * __restrict__ d_fft_full,
	XFLOAT * __restrict__ d_out_r,
	XFLOAT * __restrict__ d_out_i,
	const SkipAlignPrepMeta * __restrict__ d_meta,
	const XFLOAT * __restrict__ d_phase_corr_r, // pre-conjugated (real) or NULL
	const XFLOAT * __restrict__ d_phase_corr_i, // pre-conjugated (-imag) or NULL
	const XFLOAT * __restrict__ d_mtf_scale,    // avgmtf/mtf or NULL
	int fullY,
	int fullX,
	int imgY,
	int imgX,
	int imgSize)
{
	const int b = blockIdx.y;
	const int n = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= imgSize)
		return;

	const int y = n / imgX;
	const int x = n - y * imgX;
	const int yp = (y < imgX) ? y : (y - imgY);
	const int src_y = (yp < 0) ? (yp + fullY) : yp;

	const size_t full_off = (size_t)b * (size_t)(fullY * fullX) + (size_t)src_y * (size_t)fullX + (size_t)x;
	const ACCCOMPLEX raw = d_fft_full[full_off];
	const XFLOAT inv_n2 = (XFLOAT)(1.0 / ((double)fullY * (double)fullY));
	const XFLOAT sign = (((x + src_y) & 1) != 0) ? (XFLOAT)(-1.0) : (XFLOAT)(1.0);
	const XFLOAT s = inv_n2 * sign;

	XFLOAT re = raw.x * s;
	XFLOAT im = raw.y * s;

	if (d_phase_corr_r != NULL)
	{
		const XFLOAT cr = d_phase_corr_r[n];
		const XFLOAT ci = d_phase_corr_i[n];
		const XFLOAT nr = re * cr - im * ci;
		const XFLOAT ni = re * ci + im * cr;
		re = nr;
		im = ni;
	}
	if (d_mtf_scale != NULL)
	{
		const XFLOAT ms = d_mtf_scale[n];
		re *= ms;
		im *= ms;
	}

	const SkipAlignPrepMeta m = d_meta[b];
	if (fabs(m.frac_tx) >= (XFLOAT)1e-6 || fabs(m.frac_ty) >= (XFLOAT)1e-6)
	{
		const XFLOAT dotp = (XFLOAT)(2.0 * PI) * ((XFLOAT)x * m.frac_tx + (XFLOAT)yp * m.frac_ty);
		XFLOAT sn, cs;
#ifdef ACC_DOUBLE_PRECISION
		sincos(dotp, &sn, &cs);
#else
		sincosf(dotp, &sn, &cs);
#endif
		const XFLOAT nr = cs * re - sn * im;
		const XFLOAT ni = cs * im + sn * re;
		re = nr;
		im = ni;
	}

	const size_t out_idx = (size_t)b * (size_t)imgSize + (size_t)n;
	d_out_r[out_idx] = re;
	d_out_i[out_idx] = im;
}

/**
 * Compute per-particle highres_Xi2 (ires >= nr_shells) and accumulate chunk-summed
 * high-res power spectrum d_highres_sigma2_chunk[nr_shells..fullX-1] in exact FP64.
 * Grid: dim3(B), Block: 256.
 */
__global__ void cuda_kernel_skip_align_highres_power_2d(
	const ACCCOMPLEX * __restrict__ d_fft_full,
	double * __restrict__ d_highres_Xi2,
	double * __restrict__ d_highres_sigma2_chunk,
	int fullY,
	int fullX,
	int nr_shells)
{
	const int b = blockIdx.x;
	const int tid = threadIdx.x;
	const int full_sz = fullY * fullX;
	const ACCCOMPLEX *fft = d_fft_full + (size_t)b * (size_t)full_sz;
	const double inv_n4 = 1.0 / ((double)fullY * (double)fullY * (double)fullY * (double)fullY);

	double l_xi2 = 0.0;
	for (int n = tid; n < full_sz; n += 256)
	{
		const int i = n / fullX;
		const int jp = n - i * fullX;
		const int ip = (i < fullX) ? i : (i - fullY);
		if (jp == 0 && ip < 0)
			continue;
		const int ires = (int)floor(sqrt((double)(ip * ip + jp * jp)) + 0.5);
		if (ires >= nr_shells && ires < fullX)
		{
			const ACCCOMPLEX c = fft[n];
			const double pval = ((double)c.x * (double)c.x + (double)c.y * (double)c.y) * inv_n4;
			l_xi2 += pval;
			skip_align_atomic_add_double(&d_highres_sigma2_chunk[ires], pval);
		}
	}

	__shared__ double s_xi2[256];
	s_xi2[tid] = l_xi2;
	__syncthreads();
	for (int s = 128; s > 0; s >>= 1)
	{
		if (tid < s)
			s_xi2[tid] += s_xi2[tid + s];
		__syncthreads();
	}
	if (tid == 0)
		d_highres_Xi2[b] = s_xi2[0];
}

/**
 * Exact FP64-phase batched 2D CTF generator matching CTF::getFftwImage() + ctf_premultiplied
 * squaring AFTER the 1e-8 floor + optional GPU wsum_ctf2 accumulation.
 * Grid: dim3((imgSize + 255)/256, B), Block: 256.
 */
__global__ void cuda_kernel_skip_align_ctf_2d(
	XFLOAT * __restrict__ d_Fctf,
	const SkipAlignPrepMeta * __restrict__ d_meta,
	const double * __restrict__ d_gamma_offset, // pre-sliced to (imgY, imgX) or NULL
	const int * __restrict__ d_Mresol,          // needed only when ctf_premultiplied
	double * __restrict__ d_wsum_ctf2,          // [nr_shells] or NULL
	int imgY,
	int imgX,
	int imgSize,
	double inv_xs,
	double inv_ys,
	bool has_mag,
	double M00, double M01, double M10, double M11,
	bool do_abs,
	bool only_flip_phases,
	bool intact_first_peak,
	bool ctf_premultiplied)
{
	const int b = blockIdx.y;
	const int n = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= imgSize)
		return;

	const int y1 = n / imgX;
	const int x1 = n - y1 * imgX;
	const int half_y = imgY / 2;

	double x = (double)x1 * inv_xs;
	double y = (y1 <= half_y) ? ((double)y1 * inv_ys) : ((double)(y1 - imgY) * inv_ys);
	if (has_mag)
	{
		const double xd = M00 * x + M01 * y;
		const double yd = M10 * x + M11 * y;
		x = xd;
		y = yd;
	}

	const SkipAlignPrepMeta m = d_meta[b];
	const double u2 = x * x + y * y;
	const double goff = (d_gamma_offset != NULL) ? d_gamma_offset[n] : 0.0;
	const double gamma = m.K1_Axx * x * x + m.K1_2Axy * x * y + m.K1_Ayy * y * y
	                   + m.K2 * (u2 * u2) + m.gamma_const + goff;

	double retval;
	if (intact_first_peak && fabs(gamma) < 1.57079632679489661923)
		retval = 1.0;
	else
		retval = -sin(gamma);

	if (m.K4 != 0.0)
		retval *= exp(m.K4 * u2);

	if (do_abs)
		retval = fabs(retval);
	else if (only_flip_phases)
		retval = (retval < 0.0) ? -1.0 : 1.0;

	retval *= m.ctf_scale;

	if (fabs(retval) < 1e-8)
		retval = (retval < 0.0) ? -1e-8 : 1e-8;

	if (ctf_premultiplied)
	{
		retval = retval * retval;
		if (d_wsum_ctf2 != NULL && d_Mresol != NULL)
		{
			const int ires = d_Mresol[n];
			if (ires > -1)
				skip_align_atomic_add_double(&d_wsum_ctf2[ires], m.ctf2_group_scale * retval);
		}
	}

	d_Fctf[(size_t)b * (size_t)imgSize + (size_t)n] = (XFLOAT)retval;
}

/**
 * In-place batched 2D Fourier phase shift for masked and unmasked particle images.
 * d_shift_x[b] = -xshift / (XFLOAT)mymodel.ori_size
 * d_shift_y[b] = -yshift / (XFLOAT)mymodel.ori_size
 */
__global__ void cuda_kernel_skip_align_shift_images(
		XFLOAT * __restrict__ d_Fimg_r,
		XFLOAT * __restrict__ d_Fimg_i,
		XFLOAT * __restrict__ d_Fimg_nomask_r,
		XFLOAT * __restrict__ d_Fimg_nomask_i,
		const XFLOAT * __restrict__ d_shift_x,
		const XFLOAT * __restrict__ d_shift_y,
		int imgX,
		int imgY,
		int imgSize)
{
	const int b = blockIdx.y;
	const int n = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= imgSize)
		return;

	const XFLOAT tx = d_shift_x[b];
	const XFLOAT ty = d_shift_y[b];
	if (fabs(tx) < (XFLOAT)1e-6 && fabs(ty) < (XFLOAT)1e-6)
		return;

	const int y_idx = n / imgX;
	const int x = n - y_idx * imgX;
	const int y = (y_idx < imgX) ? y_idx : (y_idx - imgY);

	const XFLOAT dotp = (XFLOAT)(2.0 * PI) * ((XFLOAT)x * tx + (XFLOAT)y * ty);
	XFLOAT s, c;
#ifdef ACC_DOUBLE_PRECISION
	sincos(dotp, &s, &c);
#else
	sincosf(dotp, &s, &c);
#endif

	const size_t idx = (size_t)b * (size_t)imgSize + (size_t)n;
	{
		const XFLOAT r = d_Fimg_r[idx];
		const XFLOAT i = d_Fimg_i[idx];
		d_Fimg_r[idx] = c * r - s * i;
		d_Fimg_i[idx] = c * i + s * r;
	}
	{
		const XFLOAT r = d_Fimg_nomask_r[idx];
		const XFLOAT i = d_Fimg_nomask_i[idx];
		d_Fimg_nomask_r[idx] = c * r - s * i;
		d_Fimg_nomask_i[idx] = c * i + s * r;
	}
}

/**
 * Batched 3D-to-2D projection + weighted squared difference across (B particles x K classes).
 * Grid: dim3(B, K), Block: SKIP_ALIGN_BLOCK_SIZE (256).
 * d_Minvsigma2[0] MUST be 0 (excluding DC pixel from probability calculation).
 */
__global__ void cuda_kernel_skip_align_diff2(
		const AccProjectorKernel * __restrict__ d_projs,
		const XFLOAT * __restrict__ d_eulers,
		const XFLOAT * __restrict__ d_Fimg_r,
		const XFLOAT * __restrict__ d_Fimg_i,
		const XFLOAT * __restrict__ d_Fctf,
		const XFLOAT * __restrict__ d_Minvsigma2,
		const XFLOAT * __restrict__ d_scale_raw,
		const int * __restrict__ d_iclass_min,
		const int * __restrict__ d_iclass_max,
		const char * __restrict__ d_active_class,
		double * __restrict__ d_diff2,
		int imgX,
		int imgY,
		int imgSize,
		int nr_classes)
{
	const int b = blockIdx.x;
	const int c = blockIdx.y;
	const int tid = threadIdx.x;

	if (c < d_iclass_min[b] || c > d_iclass_max[b] || !d_active_class[c])
	{
		if (tid == 0)
			d_diff2[(size_t)b * (size_t)nr_classes + (size_t)c] = -999.0;
		return;
	}

	const AccProjectorKernel proj = d_projs[c];

	__shared__ XFLOAT s_eulers[6];
	__shared__ double s_warp[SKIP_ALIGN_WARPS];

	if (tid < 6)
		s_eulers[tid] = d_eulers[(size_t)b * 6 + tid] * proj.padding_factor;
	__syncthreads();

	const XFLOAT e0 = s_eulers[0], e1 = s_eulers[1];
	const XFLOAT e3 = s_eulers[2], e4 = s_eulers[3];
	const XFLOAT e6 = s_eulers[4], e7 = s_eulers[5];

	const int r_max_out_2 = (imgX - 1) * (imgX - 1);
	const XFLOAT myscale = (d_scale_raw != NULL) ? d_scale_raw[b] : (XFLOAT)1;
	const bool apply_ctf = (d_Fctf != NULL);
	const bool apply_scale = (d_scale_raw != NULL);
	const size_t img_off = (size_t)b * (size_t)imgSize;

	double acc = 0.0;
	for (int n = tid; n < imgSize; n += SKIP_ALIGN_BLOCK_SIZE)
	{
		const XFLOAT invs2 = d_Minvsigma2[n];
		if (invs2 <= (XFLOAT)0)
			continue;

		const int y_idx = n / imgX;
		const int x = n - y_idx * imgX;
		const int y = (y_idx < imgX) ? y_idx : (y_idx - imgY);

		XFLOAT ref_r = (XFLOAT)0;
		XFLOAT ref_i = (XFLOAT)0;
		if (x * x + y * y <= r_max_out_2)
		{
			const XFLOAT xp = e0 * (XFLOAT)x + e1 * (XFLOAT)y;
			const XFLOAT yp = e3 * (XFLOAT)x + e4 * (XFLOAT)y;
			const XFLOAT zp = e6 * (XFLOAT)x + e7 * (XFLOAT)y;
			proj.sample3D(xp, yp, zp, ref_r, ref_i);
		}

		if (apply_ctf)
		{
			const XFLOAT ctf = d_Fctf[img_off + (size_t)n];
			ref_r *= ctf;
			ref_i *= ctf;
		}
		if (apply_scale)
		{
			ref_r *= myscale;
			ref_i *= myscale;
		}

		const double dr = (double)ref_r - (double)d_Fimg_r[img_off + (size_t)n];
		const double di = (double)ref_i - (double)d_Fimg_i[img_off + (size_t)n];
		acc += (dr * dr + di * di) * 0.5 * (double)invs2;
	}

	acc = skip_align_warp_reduce_sum(acc);
	const int lane = tid & 31;
	const int warp = tid >> 5;
	if (lane == 0)
		s_warp[warp] = acc;
	__syncthreads();

	if (warp == 0)
	{
		double val = (lane < SKIP_ALIGN_WARPS) ? s_warp[lane] : 0.0;
		val = skip_align_warp_reduce_sum(val);
		if (lane == 0)
			d_diff2[(size_t)b * (size_t)nr_classes + (size_t)c] = val;
	}
}

/**
 * Fused batched wdiff2 / norm_correction / XA / AA + 3D Fourier trilinear backprojection
 * across (B particles x K classes).
 * Grid: dim3(B, K), Block: SKIP_ALIGN_BLOCK_SIZE (256).
 */
__global__ void cuda_kernel_skip_align_wavg_bp(
		const AccProjectorKernel * __restrict__ d_projs,
		const SkipAlignBPParam * __restrict__ d_bps,
		const XFLOAT * __restrict__ d_eulers,
		const XFLOAT * __restrict__ d_Fimg_r,
		const XFLOAT * __restrict__ d_Fimg_i,
		const XFLOAT * __restrict__ d_Fimg_nomask_r,
		const XFLOAT * __restrict__ d_Fimg_nomask_i,
		const XFLOAT * __restrict__ d_Fctf,
		const XFLOAT * __restrict__ d_Minvsigma2,
		const int * __restrict__ d_Mresol,
		const XFLOAT * __restrict__ d_scale_clamped,
		const XFLOAT * __restrict__ d_norm_weights,
		const char * __restrict__ d_dvp_gt3,
		double * __restrict__ d_wsum_sigma2,
		double * __restrict__ d_norm_corr,
		double * __restrict__ d_XA,
		double * __restrict__ d_AA,
		XFLOAT dc_invsigma2,
		int imgX,
		int imgY,
		int imgSize,
		int nr_shells,
		int nr_classes,
		bool apply_ctf_to_ref,
		bool do_ctf_correction,
		bool ctf_premultiplied,
		bool weight_scale_by_invsigma2 = false)
{
	const int b = blockIdx.x;
	const int c = blockIdx.y;
	const int tid = threadIdx.x;

	const XFLOAT nw = d_norm_weights[(size_t)b * (size_t)nr_classes + (size_t)c];
	if (nw <= (XFLOAT)0)
		return;

	const AccProjectorKernel proj = d_projs[c];
	const bool do_bp = (d_bps != NULL);
	SkipAlignBPParam bp;
	if (do_bp)
		bp = d_bps[c];
	const bool use_shmem_sigma2 = (nr_shells <= SKIP_ALIGN_SHMEM_SHELLS);

	__shared__ XFLOAT s_eulers[6];
	__shared__ double s_sigma2[SKIP_ALIGN_SHMEM_SHELLS];
	__shared__ double s_warp_norm[SKIP_ALIGN_WARPS];
	__shared__ double s_warp_XA[SKIP_ALIGN_WARPS];
	__shared__ double s_warp_AA[SKIP_ALIGN_WARPS];

	if (tid < 6)
		s_eulers[tid] = d_eulers[(size_t)b * 6 + tid] * proj.padding_factor;
	if (use_shmem_sigma2)
	{
		for (int s = tid; s < nr_shells; s += SKIP_ALIGN_BLOCK_SIZE)
			s_sigma2[s] = 0.0;
	}
	__syncthreads();

	const XFLOAT e0 = s_eulers[0], e1 = s_eulers[1];
	const XFLOAT e3 = s_eulers[2], e4 = s_eulers[3];
	const XFLOAT e6 = s_eulers[4], e7 = s_eulers[5];

	const int r_max_out_2 = (imgX - 1) * (imgX - 1);
	const bool has_scale = (d_scale_clamped != NULL);
	const XFLOAT clamped_scale = has_scale ? d_scale_clamped[b] : (XFLOAT)1;
	const bool do_scale_accum = (d_dvp_gt3 != NULL && d_XA != NULL && d_AA != NULL);
	const size_t img_off = (size_t)b * (size_t)imgSize;
	const size_t dvp_off = (size_t)c * (size_t)nr_shells;
	const size_t bp_mdlX = do_bp ? (size_t)bp.mdlX : (size_t)0;
	const size_t bp_mdlXY = do_bp ? ((size_t)bp.mdlX * (size_t)bp.mdlY) : (size_t)0;

	double t_norm = 0.0;
	double t_XA = 0.0;
	double t_AA = 0.0;

	for (int n = tid; n < imgSize; n += SKIP_ALIGN_BLOCK_SIZE)
	{
		const int ires = d_Mresol[n];
		const XFLOAT invs2 = (n == 0) ? dc_invsigma2 : d_Minvsigma2[n];
		if (ires <= -1 && invs2 <= (XFLOAT)0)
			continue;

		const int y_idx = n / imgX;
		const int x = n - y_idx * imgX;
		const int y = (y_idx < imgX) ? y_idx : (y_idx - imgY);

		const XFLOAT xp = e0 * (XFLOAT)x + e1 * (XFLOAT)y;
		const XFLOAT yp = e3 * (XFLOAT)x + e4 * (XFLOAT)y;
		const XFLOAT zp = e6 * (XFLOAT)x + e7 * (XFLOAT)y;

		const XFLOAT ctf_val = (do_ctf_correction && d_Fctf != NULL) ? d_Fctf[img_off + (size_t)n] : (XFLOAT)1;

		// Part 1: wdiff2 (sigma2_noise & norm_correction) and XA/AA (scale_correction)
		if (ires > -1)
		{
			XFLOAT ref_r = (XFLOAT)0;
			XFLOAT ref_i = (XFLOAT)0;
			if (x * x + y * y <= r_max_out_2)
				proj.sample3D(xp, yp, zp, ref_r, ref_i);

			if (apply_ctf_to_ref)
			{
				ref_r *= ctf_val;
				ref_i *= ctf_val;
			}
			if (has_scale)
			{
				ref_r *= clamped_scale;
				ref_i *= clamped_scale;
			}

			const XFLOAT img_r = d_Fimg_r[img_off + (size_t)n];
			const XFLOAT img_i = d_Fimg_i[img_off + (size_t)n];
			const double dr = (double)ref_r - (double)img_r;
			const double di = (double)ref_i - (double)img_i;
			const double wd2 = (double)nw * (dr * dr + di * di);

			t_norm += wd2;
			if (use_shmem_sigma2)
				skip_align_atomic_add_double(&s_sigma2[ires], wd2);
			else
				skip_align_atomic_add_double(&d_wsum_sigma2[ires], wd2);

			if (do_scale_accum && d_dvp_gt3[dvp_off + (size_t)ires])
			{
				const double w_sc = weight_scale_by_invsigma2
					? ((ires > 0 && invs2 > (XFLOAT)0) ? (double)invs2 : 0.0)
					: 1.0;
				if (w_sc != 0.0)
				{
					t_XA += (double)nw * w_sc * ((double)ref_r * (double)img_r + (double)ref_i * (double)img_i);
					t_AA += (double)nw * w_sc * ((double)ref_r * (double)ref_r + (double)ref_i * (double)ref_i);
				}
			}
		}

		// Part 2: 3D Fourier trilinear backprojection (skipping Friedel duplicates x==0, y<0)
		if (do_bp && invs2 > (XFLOAT)0 && !(x == 0 && y < 0))
		{
			XFLOAT bxp = xp * bp.pad_ratio;
			XFLOAT byp = yp * bp.pad_ratio;
			XFLOAT bzp = zp * bp.pad_ratio;
			const XFLOAT r2_3d = bxp * bxp + byp * byp + bzp * bzp;
			if (r2_3d <= (XFLOAT)bp.maxR2_vol)
			{
				const XFLOAT mctf = ctf_val * clamped_scale;
				const XFLOAT wxinv = ctf_premultiplied ? (nw * invs2) : (nw * mctf * invs2);
				const XFLOAT fw = wxinv * mctf;
				if (fw > (XFLOAT)0)
				{
					XFLOAT vr = d_Fimg_nomask_r[img_off + (size_t)n] * wxinv;
					XFLOAT vi = d_Fimg_nomask_i[img_off + (size_t)n] * wxinv;
					if (bxp < (XFLOAT)0)
					{
						bxp = -bxp;
						byp = -byp;
						bzp = -bzp;
						vi = -vi;
					}

					const int x0 = (int)floor(bxp);
					const XFLOAT fx = bxp - (XFLOAT)x0;
					int y0 = (int)floor(byp);
					const XFLOAT fy = byp - (XFLOAT)y0;
					y0 -= bp.mdlInitY;
					int z0 = (int)floor(bzp);
					const XFLOAT fz = bzp - (XFLOAT)z0;
					z0 -= bp.mdlInitZ;

					if (x0 >= 0 && x0 + 1 < bp.mdlX &&
					    y0 >= 0 && y0 + 1 < bp.mdlY &&
					    z0 >= 0 && z0 + 1 < bp.mdlZ)
					{
						const XFLOAT mfx = (XFLOAT)1 - fx;
						const XFLOAT mfy = (XFLOAT)1 - fy;
						const XFLOAT mfz = (XFLOAT)1 - fz;
						const XFLOAT mfz_mfy = mfz * mfy;
						const XFLOAT mfz_fy  = mfz * fy;
						const XFLOAT fz_mfy  = fz * mfy;
						const XFLOAT fz_fy   = fz * fy;

						const XFLOAT dd000 = mfz_mfy * mfx;
						const XFLOAT dd001 = mfz_mfy * fx;
						const XFLOAT dd010 = mfz_fy  * mfx;
						const XFLOAT dd011 = mfz_fy  * fx;
						const XFLOAT dd100 = fz_mfy  * mfx;
						const XFLOAT dd101 = fz_mfy  * fx;
						const XFLOAT dd110 = fz_fy   * mfx;
						const XFLOAT dd111 = fz_fy   * fx;

						size_t idx[8];
#ifndef ACC_DOUBLE_PRECISION
						if (bp.d_compactPlanes != NULL)
						{
							bpcompact::bpCompactCellIndices(x0, y0, z0, bp.d_compactPlanes, idx);
						}
						else
#endif
						{
							const size_t base00 = (size_t)z0 * bp_mdlXY + (size_t)y0 * bp_mdlX + (size_t)x0;
							const size_t base01 = base00 + bp_mdlX;
							const size_t base10 = base00 + bp_mdlXY;
							const size_t base11 = base10 + bp_mdlX;
							idx[0] = base00;
							idx[1] = base00 + 1;
							idx[2] = base01;
							idx[3] = base01 + 1;
							idx[4] = base10;
							idx[5] = base10 + 1;
							idx[6] = base11;
							idx[7] = base11 + 1;
						}

						#define SKIP_ALIGN_BP_CORNER(IDX, DD) \
							if ((DD) != (XFLOAT)0) { \
								cuda_atomic_add(&bp.d_mdlReal[(IDX)],   (DD) * vr); \
								cuda_atomic_add(&bp.d_mdlImag[(IDX)],   (DD) * vi); \
								cuda_atomic_add(&bp.d_mdlWeight[(IDX)], (DD) * fw); \
							}

						SKIP_ALIGN_BP_CORNER(idx[0], dd000)
						SKIP_ALIGN_BP_CORNER(idx[1], dd001)
						SKIP_ALIGN_BP_CORNER(idx[2], dd010)
						SKIP_ALIGN_BP_CORNER(idx[3], dd011)
						SKIP_ALIGN_BP_CORNER(idx[4], dd100)
						SKIP_ALIGN_BP_CORNER(idx[5], dd101)
						SKIP_ALIGN_BP_CORNER(idx[6], dd110)
						SKIP_ALIGN_BP_CORNER(idx[7], dd111)

						#undef SKIP_ALIGN_BP_CORNER
					}
				}
			}
		}
	}

	if (use_shmem_sigma2)
	{
		__syncthreads();
		for (int s = tid; s < nr_shells; s += SKIP_ALIGN_BLOCK_SIZE)
		{
			const double v = s_sigma2[s];
			if (v != 0.0)
				skip_align_atomic_add_double(&d_wsum_sigma2[s], v);
		}
	}

	const int lane = tid & 31;
	const int warp = tid >> 5;

	t_norm = skip_align_warp_reduce_sum(t_norm);
	if (lane == 0)
		s_warp_norm[warp] = t_norm;

	if (do_scale_accum)
	{
		t_XA = skip_align_warp_reduce_sum(t_XA);
		t_AA = skip_align_warp_reduce_sum(t_AA);
		if (lane == 0)
		{
			s_warp_XA[warp] = t_XA;
			s_warp_AA[warp] = t_AA;
		}
	}
	__syncthreads();

	if (warp == 0)
	{
		double vnorm = (lane < SKIP_ALIGN_WARPS) ? s_warp_norm[lane] : 0.0;
		vnorm = skip_align_warp_reduce_sum(vnorm);
		if (lane == 0 && vnorm != 0.0)
			skip_align_atomic_add_double(&d_norm_corr[b], vnorm);

		if (do_scale_accum)
		{
			double vXA = (lane < SKIP_ALIGN_WARPS) ? s_warp_XA[lane] : 0.0;
			double vAA = (lane < SKIP_ALIGN_WARPS) ? s_warp_AA[lane] : 0.0;
			vXA = skip_align_warp_reduce_sum(vXA);
			vAA = skip_align_warp_reduce_sum(vAA);
			if (lane == 0)
			{
				if (vXA != 0.0) skip_align_atomic_add_double(&d_XA[b], vXA);
				if (vAA != 0.0) skip_align_atomic_add_double(&d_AA[b], vAA);
			}
		}
	}
}

/**
 * Batched 2D-to-2D projection + weighted squared difference across (B particles x K classes).
 * Grid: dim3(B, K), Block: SKIP_ALIGN_BLOCK_SIZE (256).
 * d_Minvsigma2[0] MUST be 0 (excluding DC pixel from probability calculation).
 */
__global__ void cuda_kernel_skip_align_diff2_2d(
		const AccProjectorKernel * __restrict__ d_projs,
		const XFLOAT * __restrict__ d_eulers,
		const XFLOAT * __restrict__ d_Fimg_r,
		const XFLOAT * __restrict__ d_Fimg_i,
		const XFLOAT * __restrict__ d_Fctf,
		const XFLOAT * __restrict__ d_Minvsigma2,
		const XFLOAT * __restrict__ d_scale_raw,
		const int * __restrict__ d_iclass_min,
		const int * __restrict__ d_iclass_max,
		const char * __restrict__ d_active_class,
		double * __restrict__ d_diff2,
		int imgX,
		int imgY,
		int imgSize,
		int nr_classes)
{
	const int b = blockIdx.x;
	const int c = blockIdx.y;
	const int tid = threadIdx.x;

	if (c < d_iclass_min[b] || c > d_iclass_max[b] || !d_active_class[c])
	{
		if (tid == 0)
			d_diff2[(size_t)b * (size_t)nr_classes + (size_t)c] = -999.0;
		return;
	}

	const AccProjectorKernel proj = d_projs[c];

	__shared__ XFLOAT s_eulers[4];
	__shared__ double s_warp[SKIP_ALIGN_WARPS];

	if (tid < 4)
		s_eulers[tid] = d_eulers[(size_t)b * 6 + tid] * proj.padding_factor;
	__syncthreads();

	const XFLOAT e0 = s_eulers[0], e1 = s_eulers[1];
	const XFLOAT e3 = s_eulers[2], e4 = s_eulers[3];

	const int r_max_out_2 = (imgX - 1) * (imgX - 1);
	const XFLOAT myscale = (d_scale_raw != NULL) ? d_scale_raw[b] : (XFLOAT)1;
	const bool apply_ctf = (d_Fctf != NULL);
	const bool apply_scale = (d_scale_raw != NULL);
	const size_t img_off = (size_t)b * (size_t)imgSize;

	double acc = 0.0;
	for (int n = tid; n < imgSize; n += SKIP_ALIGN_BLOCK_SIZE)
	{
		const XFLOAT invs2 = d_Minvsigma2[n];
		if (invs2 <= (XFLOAT)0)
			continue;

		const int y_idx = n / imgX;
		const int x = n - y_idx * imgX;
		const int y = (y_idx < imgX) ? y_idx : (y_idx - imgY);

		XFLOAT ref_r = (XFLOAT)0;
		XFLOAT ref_i = (XFLOAT)0;
		if (x * x + y * y <= r_max_out_2)
		{
			const XFLOAT xp = e0 * (XFLOAT)x + e1 * (XFLOAT)y;
			const XFLOAT yp = e3 * (XFLOAT)x + e4 * (XFLOAT)y;
			proj.sample2D(xp, yp, ref_r, ref_i);
		}

		if (apply_ctf)
		{
			const XFLOAT ctf = d_Fctf[img_off + (size_t)n];
			ref_r *= ctf;
			ref_i *= ctf;
		}
		if (apply_scale)
		{
			ref_r *= myscale;
			ref_i *= myscale;
		}

		const double dr = (double)ref_r - (double)d_Fimg_r[img_off + (size_t)n];
		const double di = (double)ref_i - (double)d_Fimg_i[img_off + (size_t)n];
		acc += (dr * dr + di * di) * 0.5 * (double)invs2;
	}

	acc = skip_align_warp_reduce_sum(acc);
	const int lane = tid & 31;
	const int warp = tid >> 5;
	if (lane == 0)
		s_warp[warp] = acc;
	__syncthreads();

	if (warp == 0)
	{
		double val = (lane < SKIP_ALIGN_WARPS) ? s_warp[lane] : 0.0;
		val = skip_align_warp_reduce_sum(val);
		if (lane == 0)
			d_diff2[(size_t)b * (size_t)nr_classes + (size_t)c] = val;
	}
}

/**
 * Fused batched wdiff2 / norm_correction / XA / AA + 2D Fourier bilinear backprojection
 * across (B particles x K classes).
 * Grid: dim3(B, K), Block: SKIP_ALIGN_BLOCK_SIZE (256).
 */
__global__ void cuda_kernel_skip_align_wavg_bp_2d(
		const AccProjectorKernel * __restrict__ d_projs,
		const SkipAlignBPParam * __restrict__ d_bps,
		const XFLOAT * __restrict__ d_eulers,
		const XFLOAT * __restrict__ d_Fimg_r,
		const XFLOAT * __restrict__ d_Fimg_i,
		const XFLOAT * __restrict__ d_Fimg_nomask_r,
		const XFLOAT * __restrict__ d_Fimg_nomask_i,
		const XFLOAT * __restrict__ d_Fctf,
		const XFLOAT * __restrict__ d_Minvsigma2,
		const int * __restrict__ d_Mresol,
		const XFLOAT * __restrict__ d_scale_clamped,
		const XFLOAT * __restrict__ d_norm_weights,
		const char * __restrict__ d_dvp_gt3,
		double * __restrict__ d_wsum_sigma2,
		double * __restrict__ d_norm_corr,
		double * __restrict__ d_XA,
		double * __restrict__ d_AA,
		XFLOAT dc_invsigma2,
		int imgX,
		int imgY,
		int imgSize,
		int nr_shells,
		int nr_classes,
		bool apply_ctf_to_ref,
		bool do_ctf_correction,
		bool ctf_premultiplied,
		bool weight_scale_by_invsigma2 = false)
{
	const int b = blockIdx.x;
	const int c = blockIdx.y;
	const int tid = threadIdx.x;

	const XFLOAT nw = d_norm_weights[(size_t)b * (size_t)nr_classes + (size_t)c];
	if (nw <= (XFLOAT)0)
		return;

	const AccProjectorKernel proj = d_projs[c];
	const bool do_bp = (d_bps != NULL);
	SkipAlignBPParam bp;
	if (do_bp)
		bp = d_bps[c];
	const bool use_shmem_sigma2 = (nr_shells <= SKIP_ALIGN_SHMEM_SHELLS);

	__shared__ XFLOAT s_eulers[4];
	__shared__ double s_sigma2[SKIP_ALIGN_SHMEM_SHELLS];
	__shared__ double s_warp_norm[SKIP_ALIGN_WARPS];
	__shared__ double s_warp_XA[SKIP_ALIGN_WARPS];
	__shared__ double s_warp_AA[SKIP_ALIGN_WARPS];

	if (tid < 4)
		s_eulers[tid] = d_eulers[(size_t)b * 6 + tid] * proj.padding_factor;
	if (use_shmem_sigma2)
	{
		for (int s = tid; s < nr_shells; s += SKIP_ALIGN_BLOCK_SIZE)
			s_sigma2[s] = 0.0;
	}
	__syncthreads();

	const XFLOAT e0 = s_eulers[0], e1 = s_eulers[1];
	const XFLOAT e3 = s_eulers[2], e4 = s_eulers[3];

	const int r_max_out_2 = (imgX - 1) * (imgX - 1);
	const bool has_scale = (d_scale_clamped != NULL);
	const XFLOAT clamped_scale = has_scale ? d_scale_clamped[b] : (XFLOAT)1;
	const bool do_scale_accum = (d_dvp_gt3 != NULL && d_XA != NULL && d_AA != NULL);
	const size_t img_off = (size_t)b * (size_t)imgSize;
	const size_t dvp_off = (size_t)c * (size_t)nr_shells;
	const size_t bp_mdlX = do_bp ? (size_t)bp.mdlX : (size_t)0;

	double t_norm = 0.0;
	double t_XA = 0.0;
	double t_AA = 0.0;

	for (int n = tid; n < imgSize; n += SKIP_ALIGN_BLOCK_SIZE)
	{
		const int ires = d_Mresol[n];
		const XFLOAT invs2 = (n == 0) ? dc_invsigma2 : d_Minvsigma2[n];
		if (ires <= -1 && invs2 <= (XFLOAT)0)
			continue;

		const int y_idx = n / imgX;
		const int x = n - y_idx * imgX;
		const int y = (y_idx < imgX) ? y_idx : (y_idx - imgY);

		const XFLOAT xp = e0 * (XFLOAT)x + e1 * (XFLOAT)y;
		const XFLOAT yp = e3 * (XFLOAT)x + e4 * (XFLOAT)y;

		const XFLOAT ctf_val = (do_ctf_correction && d_Fctf != NULL) ? d_Fctf[img_off + (size_t)n] : (XFLOAT)1;

		// Part 1: wdiff2 (sigma2_noise & norm_correction) and XA/AA (scale_correction)
		if (ires > -1)
		{
			XFLOAT ref_r = (XFLOAT)0;
			XFLOAT ref_i = (XFLOAT)0;
			if (x * x + y * y <= r_max_out_2)
				proj.sample2D(xp, yp, ref_r, ref_i);

			if (apply_ctf_to_ref)
			{
				ref_r *= ctf_val;
				ref_i *= ctf_val;
			}
			if (has_scale)
			{
				ref_r *= clamped_scale;
				ref_i *= clamped_scale;
			}

			const XFLOAT img_r = d_Fimg_r[img_off + (size_t)n];
			const XFLOAT img_i = d_Fimg_i[img_off + (size_t)n];
			const double dr = (double)ref_r - (double)img_r;
			const double di = (double)ref_i - (double)img_i;
			const double wd2 = (double)nw * (dr * dr + di * di);

			t_norm += wd2;
			if (use_shmem_sigma2)
				skip_align_atomic_add_double(&s_sigma2[ires], wd2);
			else
				skip_align_atomic_add_double(&d_wsum_sigma2[ires], wd2);

			if (do_scale_accum && d_dvp_gt3[dvp_off + (size_t)ires])
			{
				const double w_sc = weight_scale_by_invsigma2
					? ((ires > 0 && invs2 > (XFLOAT)0) ? (double)invs2 : 0.0)
					: 1.0;
				if (w_sc != 0.0)
				{
					t_XA += (double)nw * w_sc * ((double)ref_r * (double)img_r + (double)ref_i * (double)img_i);
					t_AA += (double)nw * w_sc * ((double)ref_r * (double)ref_r + (double)ref_i * (double)ref_i);
				}
			}
		}

		// Part 2: 2D Fourier bilinear backprojection (skipping Friedel duplicates x==0, y<0)
		if (do_bp && invs2 > (XFLOAT)0 && !(x == 0 && y < 0))
		{
			XFLOAT bxp = xp * bp.pad_ratio;
			XFLOAT byp = yp * bp.pad_ratio;
			const XFLOAT r2_2d = bxp * bxp + byp * byp;
			if (r2_2d <= (XFLOAT)bp.maxR2_vol)
			{
				const XFLOAT mctf = ctf_val * clamped_scale;
				const XFLOAT wxinv = ctf_premultiplied ? (nw * invs2) : (nw * mctf * invs2);
				const XFLOAT fw = wxinv * mctf;
				if (fw > (XFLOAT)0)
				{
					XFLOAT vr = d_Fimg_nomask_r[img_off + (size_t)n] * wxinv;
					XFLOAT vi = d_Fimg_nomask_i[img_off + (size_t)n] * wxinv;
					if (bxp < (XFLOAT)0)
					{
						bxp = -bxp;
						byp = -byp;
						vi = -vi;
					}

					const int x0 = (int)floor(bxp);
					const XFLOAT fx = bxp - (XFLOAT)x0;
					int y0 = (int)floor(byp);
					const XFLOAT fy = byp - (XFLOAT)y0;
					y0 -= bp.mdlInitY;

					if (x0 >= 0 && x0 + 1 < bp.mdlX &&
					    y0 >= 0 && y0 + 1 < bp.mdlY)
					{
						const XFLOAT mfx = (XFLOAT)1 - fx;
						const XFLOAT mfy = (XFLOAT)1 - fy;

						const XFLOAT dd00 = mfy * mfx;
						const XFLOAT dd01 = mfy * fx;
						const XFLOAT dd10 = fy  * mfx;
						const XFLOAT dd11 = fy  * fx;

						const size_t base0 = (size_t)y0 * bp_mdlX + (size_t)x0;
						const size_t base1 = base0 + bp_mdlX;

						#define SKIP_ALIGN_BP2D_CORNER(IDX, DD) \
							if ((DD) != (XFLOAT)0) { \
								cuda_atomic_add(&bp.d_mdlReal[(IDX)],   (DD) * vr); \
								cuda_atomic_add(&bp.d_mdlImag[(IDX)],   (DD) * vi); \
								cuda_atomic_add(&bp.d_mdlWeight[(IDX)], (DD) * fw); \
							}

						SKIP_ALIGN_BP2D_CORNER(base0,     dd00)
						SKIP_ALIGN_BP2D_CORNER(base0 + 1, dd01)
						SKIP_ALIGN_BP2D_CORNER(base1,     dd10)
						SKIP_ALIGN_BP2D_CORNER(base1 + 1, dd11)

						#undef SKIP_ALIGN_BP2D_CORNER
					}
				}
			}
		}
	}

	if (use_shmem_sigma2)
	{
		__syncthreads();
		for (int s = tid; s < nr_shells; s += SKIP_ALIGN_BLOCK_SIZE)
		{
			const double v = s_sigma2[s];
			if (v != 0.0)
				skip_align_atomic_add_double(&d_wsum_sigma2[s], v);
		}
	}

	const int lane = tid & 31;
	const int warp = tid >> 5;

	t_norm = skip_align_warp_reduce_sum(t_norm);
	if (lane == 0)
		s_warp_norm[warp] = t_norm;

	if (do_scale_accum)
	{
		t_XA = skip_align_warp_reduce_sum(t_XA);
		t_AA = skip_align_warp_reduce_sum(t_AA);
		if (lane == 0)
		{
			s_warp_XA[warp] = t_XA;
			s_warp_AA[warp] = t_AA;
		}
	}
	__syncthreads();

	if (warp == 0)
	{
		double vnorm = (lane < SKIP_ALIGN_WARPS) ? s_warp_norm[lane] : 0.0;
		vnorm = skip_align_warp_reduce_sum(vnorm);
		if (lane == 0 && vnorm != 0.0)
			skip_align_atomic_add_double(&d_norm_corr[b], vnorm);

		if (do_scale_accum)
		{
			double vXA = (lane < SKIP_ALIGN_WARPS) ? s_warp_XA[lane] : 0.0;
			double vAA = (lane < SKIP_ALIGN_WARPS) ? s_warp_AA[lane] : 0.0;
			vXA = skip_align_warp_reduce_sum(vXA);
			vAA = skip_align_warp_reduce_sum(vAA);
			if (lane == 0)
			{
				if (vXA != 0.0) skip_align_atomic_add_double(&d_XA[b], vXA);
				if (vAA != 0.0) skip_align_atomic_add_double(&d_AA[b], vAA);
			}
		}
	}
}

#endif // CUDA_SKIP_ALIGN_KERNELS_CUH_
