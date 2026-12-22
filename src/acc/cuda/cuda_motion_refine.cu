// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Strictly opt-in (--gpu) exact IEEE-754 FP64 CUDA acceleration for
 * Bayesian Polishing (relion_motion_refine & relion_motion_refine_mpi).
 *
 * Architecture-portable across sm_75, sm_86, sm_89, sm_120:
 *   - All static shared memory <= 12 KiB per block (<= 48 KiB sm_75 cap)
 *   - relion_atomicAdd_double & relion_float2half_dev from cuda_float16.cuh
 *   - cufftSetAutoAllocation(0) + single shared d_work workspace
 *   - ScopedCudaDeviceGuard on every API entry
 *   - CudaDeviceSemGuard ('MOTN') held ONLY inside Create()
 *
 ***************************************************************************/
#include "src/acc/cuda/cuda_motion_refine.h"

#ifdef _CUDA_ENABLED

#include "src/acc/cuda/cuda_float16.cuh"
#include "src/acc/cuda/cuda_reconstruct.h"
#include "src/acc/settings.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <cufft.h>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

namespace
{

constexpr uint32_t kMotionSemMagic = 0x4D4F544Eu; // 'MOTN'
constexpr double kTwoPi = 6.283185307179586476925286766559;

__device__ __forceinline__ cufftDoubleComplex ldg_cpx(const cufftDoubleComplex *ptr)
{
	cufftDoubleComplex v;
	v.x = __ldg(&ptr->x);
	v.y = __ldg(&ptr->y);
	return v;
}

__device__ __forceinline__ cufftDoubleComplex lin_interp_cpx(
	double a, const cufftDoubleComplex &l, const cufftDoubleComplex &h)
{
	cufftDoubleComplex out;
	out.x = l.x + (h.x - l.x) * a;
	out.y = l.y + (h.y - l.y) * a;
	return out;
}

__device__ __forceinline__ cufftDoubleComplex mul_cpx(
	const cufftDoubleComplex &a, const cufftDoubleComplex &b)
{
	cufftDoubleComplex out;
	out.x = a.x * b.x - a.y * b.y;
	out.y = a.x * b.y + a.y * b.x;
	return out;
}

// Exact IEEE-754 FP64 match to CTF::getFftwImage(do_abs=false, do_only_flip=false,
// do_intact_until=false, do_damping=true, do_ctf_padding=false, do_intact_after=false)
template <typename CtfParamsT>
__device__ __forceinline__ double eval_ctf_fp64(
	const CtfParamsT &p,
	int xi, int yi, int box_size, int idx2d,
	const double * const *d_gamma_ptrs,
	const int *d_og_has_mag,
	const double *d_og_mag)
{
	const int og = p.og_idx;
	const int y_log = (yi <= box_size / 2) ? yi : (yi - box_size);
	double fx = static_cast<double>(xi) * p.inv_s_angpix;
	double fy = static_cast<double>(y_log) * p.inv_s_angpix;

	if (d_og_has_mag != NULL && d_og_has_mag[og])
	{
		const double *M = &d_og_mag[static_cast<size_t>(og) * 4];
		const double xd = M[0] * fx + M[1] * fy;
		const double yd = M[2] * fx + M[3] * fy;
		fx = xd;
		fy = yd;
	}

	const double u2 = fx * fx + fy * fy;
	double gamma = p.K1_Axx * fx * fx + p.K1_2Axy * fx * fy + p.K1_Ayy * fy * fy
	             + p.K2 * (u2 * u2) + p.gamma_const;
	if (d_gamma_ptrs != NULL)
	{
		const double *g_arr = d_gamma_ptrs[og];
		if (g_arr != NULL)
			gamma += __ldg(&g_arr[idx2d]);
	}

	double retval = -sin(gamma);

	if (p.dose >= 0.0)
	{
		if (u2 > 0.0)
		{
			const double d0 = 0.245 * pow(u2, -0.8325) + 2.81;
			retval *= exp(-0.5 * p.dose / d0);
		}
	}
	else if (p.K4 != 0.0)
	{
		retval *= exp(p.K4 * u2);
	}

	retval *= p.scale;

	// Exact match to RELION SGN(x) = ((x >= 0) ? 1 : -1)
	if (fabs(retval) < 1e-8)
		retval = (retval >= 0.0) ? 1e-8 : -1e-8;

	return retval;
}

__global__ void k_floatToDouble(
	const float * __restrict__ src,
	double * __restrict__ dst,
	size_t n)
{
	const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (i < n)
		dst[i] = static_cast<double>(src[i]);
}

__global__ void k_scaleDouble(
	double * __restrict__ data,
	double factor,
	size_t n)
{
	const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (i < n)
		data[i] *= factor;
}

__global__ void k_scaleFloatToDouble(
	const float * __restrict__ src,
	double * __restrict__ dst,
	double factor,
	size_t n)
{
	const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (i < n)
		dst[i] = factor * static_cast<double>(src[i]);
}

// Fused scale (s*s) + periodic wrap crop of (crop_dim x crop_dim) CC patch around (ox, oy)
// right after CUFFT_Z2D / CUFFT_C2R, cutting Stage 1b PCIe D2H and host RAM by 15-30x!
template <typename CcRealT>
__global__ void k_stage1bScaleAndCropCC(
	const CcRealT * __restrict__ d_cc_full, // [n_p * s2 * s2]
	const int * __restrict__ d_origins_xy,  // [n_p * 2] = (ox, oy)
	double * __restrict__ d_cc_crop,        // [n_p * crop_dim * crop_dim]
	int n_p,
	int s2,
	int crop_dim,
	double s_sq)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= n_p) return;

	const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int n_crop = crop_dim * crop_dim;
	if (idx >= n_crop) return;

	const int ly = idx / crop_dim;
	const int lx = idx - ly * crop_dim;
	const int ox = d_origins_xy[b * 2];
	const int oy = d_origins_xy[b * 2 + 1];

	int sx = (ox + lx) % s2;
	if (sx < 0) sx += s2;
	int sy = (oy + ly) % s2;
	if (sy < 0) sy += s2;

	const double v = static_cast<double>(
		d_cc_full[(static_cast<size_t>(b) * static_cast<size_t>(s2) + static_cast<size_t>(sy))
		          * static_cast<size_t>(s2) + static_cast<size_t>(sx)]);
	d_cc_crop[static_cast<size_t>(b) * static_cast<size_t>(n_crop) + static_cast<size_t>(idx)] = s_sq * v;
}

// =========================================================================
// Pass 1 Kernels
// =========================================================================

// Stage 1a: /sqMg^2 + negative-Nyquist cropCorner2D + zero DC + accumulate raw_var[p] & raw_pow[p][r].
// Static shared memory: 256*8 + 512*8 = 6 KiB (<= 48 KiB sm_75 cap).
template <typename FftCpxT>
__global__ void k_stage1aCropNormAndStats(
	const FftCpxT * __restrict__ d_fft_sq,
	cufftDoubleComplex * __restrict__ d_out_dst,
	double * __restrict__ d_raw_var,
	double * __restrict__ d_raw_pow,
	int n_p,
	int p0,
	int f,
	int fc,
	int sqMg,
	int sh_sq,
	int s,
	int sh,
	int use_vram_cache)
{
	const int b = static_cast<int>(blockIdx.x);
	if (b >= n_p) return;

	const int p = p0 + b;
	const int tid = static_cast<int>(threadIdx.x);
	const int n2d = s * sh;
	const int half_s  = s / 2;
	const int half_sq = sqMg / 2;
	const double sq_scale = static_cast<double>(sqMg) * static_cast<double>(sqMg);

	const FftCpxT *src_base = d_fft_sq + static_cast<size_t>(b) * static_cast<size_t>(sqMg) * static_cast<size_t>(sh_sq);
	cufftDoubleComplex *dst_base = use_vram_cache
		? (d_out_dst + (static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f)) * static_cast<size_t>(n2d))
		: (d_out_dst + static_cast<size_t>(b) * static_cast<size_t>(n2d));

	__shared__ double s_var[256];
	__shared__ double s_pow[512];

	const bool use_smem_pow = (sh <= 512);
	if (use_smem_pow)
	{
		for (int k = tid; k < sh; k += 256)
			s_pow[k] = 0.0;
	}
	__syncthreads();

	double loc_var = 0.0;
	double *pow_row = d_raw_pow + static_cast<size_t>(p) * static_cast<size_t>(sh);

	for (int idx2d = tid; idx2d < n2d; idx2d += 256)
	{
		const int yi = idx2d / sh;
		const int xi = idx2d - yi * sh;

		// Negative Nyquist matching FilterHelper::cropCorner2D (filter_helper.cpp:396)
		const int y1 = (yi < half_s) ? yi : (yi - s);

		cufftDoubleComplex val;
		val.x = 0.0;
		val.y = 0.0;

		if (!(yi == 0 && xi == 0) && y1 < half_sq && y1 >= -half_sq && xi < sh_sq)
		{
			const int y_in = (y1 < 0) ? (y1 + sqMg) : y1;
			const FftCpxT raw = src_base[static_cast<size_t>(y_in) * static_cast<size_t>(sh_sq) + static_cast<size_t>(xi)];
			val.x = static_cast<double>(raw.x) / sq_scale;
			val.y = static_cast<double>(raw.y) / sq_scale;
		}

		dst_base[idx2d] = val;

		const double p2 = val.x * val.x + val.y * val.y;

		// Exact match to StackHelper::computePower(movie[p], false)
		if (!(yi == 0 && xi == 0))
		{
			loc_var += ((xi > 0) ? 2.0 : 1.0) * p2;
		}

		// Exact match to StackHelper::powerSpectrum(movie): positive Nyquist, truncating (int)sqrt
		const int y_pos = (yi < sh) ? yi : (yi - s);
		const int r = static_cast<int>(sqrt(static_cast<double>(xi * xi + y_pos * y_pos)));
		if (r < sh)
		{
			if (use_smem_pow)
				relion_atomicAdd_double(&s_pow[r], p2);
			else
				relion_atomicAdd_double(&pow_row[r], p2);
		}
	}

	s_var[tid] = loc_var;
	__syncthreads();

	for (int stride = 128; stride > 0; stride >>= 1)
	{
		if (tid < stride)
			s_var[tid] += s_var[tid + stride];
		__syncthreads();
	}

	if (tid == 0)
		d_raw_var[p] += s_var[0];

	if (use_smem_pow)
	{
		for (int k = tid; k < sh; k += 256)
			pow_row[k] += s_pow[k];
	}
}

// Stage 1b & 1d: Exact FP64 3D trilinear slicing + positive-Nyquist shift + CTF + phaseCorr + MTF
// Matches ObservationModel::predictObservation() (src/jaz/single_particle/obs_model.cpp:388-443)
__global__ void k_project3DSliceMotionFP64(
	const cufftDoubleComplex * __restrict__ d_proj0,
	const cufftDoubleComplex * __restrict__ d_proj1,
	const CudaMotionParticleParams * __restrict__ d_params,
	const double * const * __restrict__ d_gamma_ptrs,
	const cufftDoubleComplex * const * __restrict__ d_phase_ptrs,
	const double * const * __restrict__ d_mtf_ptrs,
	const int * __restrict__ d_og_has_mag,
	const double * __restrict__ d_og_mag,
	cufftDoubleComplex * __restrict__ d_pred,
	int n_p,
	int s,
	int sh,
	int vol_xdim,
	int vol_ydim,
	int vol_zdim,
	int vol_start_y,
	int vol_start_z,
	int r_max_ref_2)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= n_p) return;

	const int idx2d = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int n2d = s * sh;
	if (idx2d >= n2d) return;

	const int yi = idx2d / sh;
	const int xi = idx2d - yi * sh;
	const int r_max_out = sh - 1;
	const int r_max_out_2 = r_max_out * r_max_out;
	const int y_pos = (yi <= r_max_out) ? yi : (yi - s);

	cufftDoubleComplex val;
	val.x = 0.0;
	val.y = 0.0;

	const CudaMotionParticleParams &p = d_params[b];

	if (xi * xi + y_pos * y_pos <= r_max_out_2)
	{
		double xp = p.a00 * static_cast<double>(xi) + p.a01 * static_cast<double>(y_pos);
		double yp = p.a10 * static_cast<double>(xi) + p.a11 * static_cast<double>(y_pos);
		double zp = p.a20 * static_cast<double>(xi) + p.a21 * static_cast<double>(y_pos);

		const double r_ref_2 = xp * xp + yp * yp + zp * zp;
		if (r_ref_2 <= static_cast<double>(r_max_ref_2))
		{
			const bool is_neg_x = (xp < 0.0);
			if (is_neg_x)
			{
				xp = -xp;
				yp = -yp;
				zp = -zp;
			}

			const double x_fl = floor(xp);
			const int x0 = static_cast<int>(x_fl);
			const double fx = xp - x_fl;
			const int x1 = x0 + 1;

			const double y_fl = floor(yp);
			const double fy = yp - y_fl;
			const int y0 = static_cast<int>(y_fl) - vol_start_y;
			const int y1 = y0 + 1;

			const double z_fl = floor(zp);
			const double fz = zp - z_fl;
			const int z0 = static_cast<int>(z_fl) - vol_start_z;
			const int z1 = z0 + 1;

			if (x0 >= 0 && x1 < vol_xdim && y0 >= 0 && y1 < vol_ydim && z0 >= 0 && z1 < vol_zdim)
			{
				const cufftDoubleComplex *vol = (p.half_idx == 0) ? d_proj0 : d_proj1;
				const size_t xs = static_cast<size_t>(vol_xdim);
				const size_t ys = static_cast<size_t>(vol_ydim);

				const size_t z0y0 = (static_cast<size_t>(z0) * ys + static_cast<size_t>(y0)) * xs;
				const size_t z0y1 = (static_cast<size_t>(z0) * ys + static_cast<size_t>(y1)) * xs;
				const size_t z1y0 = (static_cast<size_t>(z1) * ys + static_cast<size_t>(y0)) * xs;
				const size_t z1y1 = (static_cast<size_t>(z1) * ys + static_cast<size_t>(y1)) * xs;

				const cufftDoubleComplex d000 = ldg_cpx(&vol[z0y0 + static_cast<size_t>(x0)]);
				const cufftDoubleComplex d001 = ldg_cpx(&vol[z0y0 + static_cast<size_t>(x1)]);
				const cufftDoubleComplex d010 = ldg_cpx(&vol[z0y1 + static_cast<size_t>(x0)]);
				const cufftDoubleComplex d011 = ldg_cpx(&vol[z0y1 + static_cast<size_t>(x1)]);
				const cufftDoubleComplex d100 = ldg_cpx(&vol[z1y0 + static_cast<size_t>(x0)]);
				const cufftDoubleComplex d101 = ldg_cpx(&vol[z1y0 + static_cast<size_t>(x1)]);
				const cufftDoubleComplex d110 = ldg_cpx(&vol[z1y1 + static_cast<size_t>(x0)]);
				const cufftDoubleComplex d111 = ldg_cpx(&vol[z1y1 + static_cast<size_t>(x1)]);

				const cufftDoubleComplex dx00 = lin_interp_cpx(fx, d000, d001);
				const cufftDoubleComplex dx01 = lin_interp_cpx(fx, d100, d101);
				const cufftDoubleComplex dx10 = lin_interp_cpx(fx, d010, d011);
				const cufftDoubleComplex dx11 = lin_interp_cpx(fx, d110, d111);
				const cufftDoubleComplex dxy0 = lin_interp_cpx(fy, dx00, dx10);
				const cufftDoubleComplex dxy1 = lin_interp_cpx(fy, dx01, dx11);
				val = lin_interp_cpx(fz, dxy0, dxy1);

				if (is_neg_x)
					val.y = -val.y;
			}
		}
	}

	// Step 2: Shift in Fourier space (positive Nyquist, matching fftw.cpp:1282)
	if (p.has_shift)
	{
		const double dotp = p.twopi_xshift * static_cast<double>(xi)
		                  + p.twopi_yshift * static_cast<double>(y_pos);
		double sb, ca;
		sincos(dotp, &sb, &ca);
		const double nr = ca * val.x - sb * val.y;
		const double ni = ca * val.y + sb * val.x;
		val.x = nr;
		val.y = ni;
	}

	// Step 3: Analytic CTF (honoring ctf_corrected & ctf_premultiplied)
	if (!p.ctf_corrected)
	{
		double c = eval_ctf_fp64(p, xi, yi, s, idx2d, d_gamma_ptrs, d_og_has_mag, d_og_mag);
		if (p.ctf_premultiplied)
			c = c * c;
		val.x *= c;
		val.y *= c;
	}

	// Step 4: Antisymmetric aberration phase correction
	const int og = p.og_idx;
	if (d_phase_ptrs != NULL)
	{
		const cufftDoubleComplex *corr_arr = d_phase_ptrs[og];
		if (corr_arr != NULL)
			val = mul_cpx(val, ldg_cpx(&corr_arr[idx2d]));
	}

	// Step 5: Detector MTF
	if (d_mtf_ptrs != NULL)
	{
		const double *mtf_arr = d_mtf_ptrs[og];
		if (mtf_arr != NULL)
		{
			const double m = __ldg(&mtf_arr[idx2d]);
			val.x *= m;
			val.y *= m;
		}
	}

	d_pred[static_cast<size_t>(b) * static_cast<size_t>(n2d) + static_cast<size_t>(idx2d)] = val;
}

// Stage 1b: Build zero-padded (s2, sh2) CC Fourier input for batch [p0..p0+n_p) at frame f.
// Explicitly zeros all padded pixels outside (s, sh) before every Z2D / C2R!
template <typename CcCpxT>
__global__ void k_stage1bBuildCCInput(
	const cufftDoubleComplex * __restrict__ d_fraw_src,
	const cufftDoubleComplex * __restrict__ d_pred,
	const double * __restrict__ d_dmg_frame,
	const double * __restrict__ d_alpha,
	const double * __restrict__ d_inv_norm,
	CcCpxT * __restrict__ d_cc_in,
	int n_p,
	int p0,
	int f,
	int fc,
	int s,
	int sh,
	int s2,
	int sh2,
	int no_whitening,
	int use_vram_cache)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= n_p) return;

	const int idx2 = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int n_c2 = s2 * sh2;
	if (idx2 >= n_c2) return;

	const int yi2 = idx2 / sh2;
	const int xi2 = idx2 - yi2 * sh2;

	double out_x = 0.0;
	double out_y = 0.0;

	const int neg_start = s2 - (s - sh);
	if (xi2 < sh && (yi2 < sh || yi2 >= neg_start))
	{
		const int yi = (yi2 < sh) ? yi2 : (yi2 - (s2 - s));
		const int xi = xi2;
		const int idx2d = yi * sh + xi;
		const int n2d = s * sh;
		const int p = p0 + b;

		const cufftDoubleComplex *obs_base = use_vram_cache
			? (d_fraw_src + (static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f)) * static_cast<size_t>(n2d))
			: (d_fraw_src + static_cast<size_t>(b) * static_cast<size_t>(n2d));

		const double a = d_alpha[p];
		cufftDoubleComplex obs = obs_base[idx2d];
		obs.x *= a;
		obs.y *= a;

		cufftDoubleComplex pr = d_pred[static_cast<size_t>(b) * static_cast<size_t>(n2d) + static_cast<size_t>(idx2d)];

		if (!no_whitening)
		{
			double w = 0.0;
			if (!(yi == 0 && xi == 0))
			{
				const int y_pos = (yi < sh) ? yi : (yi - s);
				const int r = static_cast<int>(sqrt(static_cast<double>(xi * xi + y_pos * y_pos)));
				if (r < sh)
					w = __ldg(&d_inv_norm[r]);
			}
			obs.x *= w;
			obs.y *= w;
			pr.x *= w;
			pr.y *= w;
		}

		const double dmg = __ldg(&d_dmg_frame[idx2d]);
		const double mr = obs.x * dmg;
		const double mi = obs.y * dmg;

		// (mr + i*mi) * conj(pr.x + i*pr.y)
		out_x = mr * pr.x + mi * pr.y;
		out_y = mi * pr.x - mr * pr.y;
	}

	CcCpxT res;
	res.x = static_cast<decltype(res.x)>(out_x);
	res.y = static_cast<decltype(res.y)>(out_y);
	d_cc_in[static_cast<size_t>(b) * static_cast<size_t>(n_c2) + static_cast<size_t>(idx2)] = res;
}

// Stage 1d: Unwhitened Opposite 3D slice + shifted whitened obs -> shared-memory reduced FCC.
// Static shared memory: 3 * 512 * 8 = 12 KiB (<= 48 KiB sm_75 cap).
__global__ void k_stage1dAccumFccFP64(
	const cufftDoubleComplex * __restrict__ d_fraw_src,
	const cufftDoubleComplex * __restrict__ d_pred_opp,
	const double * __restrict__ d_alpha,
	const double * __restrict__ d_inv_norm,
	const double * __restrict__ d_tracks_xy, // [pc * fc * 2]
	double * __restrict__ d_fcc_cc,          // [fc * sh_ref]
	double * __restrict__ d_fcc_w0,
	double * __restrict__ d_fcc_w1,
	int n_p,
	int p0,
	int f_start,
	int n_f,
	int fc,
	int s,
	int sh,
	int sh_ref,
	double scale_fcc,
	int no_whitening,
	int use_vram_cache)
{
	const int b = static_cast<int>(blockIdx.x);
	const int fb = static_cast<int>(blockIdx.y);
	if (b >= n_p || fb >= n_f) return;

	const int p = p0 + b;
	const int f = f_start + fb;
	const int tid = static_cast<int>(threadIdx.x);
	const int n2d = s * sh;
	const int max_w = (sh < sh_ref) ? sh : sh_ref;

	__shared__ double s_cc[512];
	__shared__ double s_w0[512];
	__shared__ double s_w1[512];

	const bool use_smem = (max_w <= 512);
	if (use_smem)
	{
		for (int k = tid; k < max_w; k += 256)
		{
			s_cc[k] = 0.0;
			s_w0[k] = 0.0;
			s_w1[k] = 0.0;
		}
	}
	__syncthreads();

	const size_t tr_idx = (static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f)) * 2;
	const double tx = d_tracks_xy[tr_idx];
	const double ty = d_tracks_xy[tr_idx + 1];
	const double xshift = tx / static_cast<double>(s);
	const double yshift = ty / static_cast<double>(s);
	const bool do_shift = !(fabs(xshift) < XMIPP_EQUAL_ACCURACY && fabs(yshift) < XMIPP_EQUAL_ACCURACY);
	const double twopi_x = kTwoPi * xshift;
	const double twopi_y = kTwoPi * yshift;
	const double alpha_p = d_alpha[p];

	const cufftDoubleComplex *obs_base = use_vram_cache
		? (d_fraw_src + (static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f)) * static_cast<size_t>(n2d))
		: (d_fraw_src + static_cast<size_t>(b) * static_cast<size_t>(n2d));
	const cufftDoubleComplex *pred_base = d_pred_opp + static_cast<size_t>(b) * static_cast<size_t>(n2d);

	double *g_cc_row = d_fcc_cc + static_cast<size_t>(f) * static_cast<size_t>(sh_ref);
	double *g_w0_row = d_fcc_w0 + static_cast<size_t>(f) * static_cast<size_t>(sh_ref);
	double *g_w1_row = d_fcc_w1 + static_cast<size_t>(f) * static_cast<size_t>(sh_ref);

	for (int idx2d = tid; idx2d < n2d; idx2d += 256)
	{
		const int yi = idx2d / sh;
		const int xi = idx2d - yi * sh;
		const int y_pos = (yi < sh) ? yi : (yi - s);

		const double r_f = sqrt(static_cast<double>(xi * xi + y_pos * y_pos));
		const int idx = static_cast<int>(scale_fcc * r_f + 0.5);
		if (idx < 0 || idx >= max_w) continue;

		cufftDoubleComplex z1 = obs_base[idx2d];
		z1.x *= alpha_p;
		z1.y *= alpha_p;

		if (!no_whitening)
		{
			double w = 0.0;
			if (!(yi == 0 && xi == 0))
			{
				const int r_int = static_cast<int>(r_f);
				if (r_int < sh)
					w = __ldg(&d_inv_norm[r_int]);
			}
			z1.x *= w;
			z1.y *= w;
		}

		if (do_shift)
		{
			const double dotp = twopi_x * static_cast<double>(xi) + twopi_y * static_cast<double>(y_pos);
			double sb, ca;
			sincos(dotp, &sb, &ca);
			const double nr = ca * z1.x - sb * z1.y;
			const double ni = ca * z1.y + sb * z1.x;
			z1.x = nr;
			z1.y = ni;
		}

		// Opposite prediction is UNWHITENED (matches MotionEstimator::updateFCC!)
		const cufftDoubleComplex z2 = pred_base[idx2d];

		const double cc_v = z1.x * z2.x + z1.y * z2.y;
		const double w0_v = z1.x * z1.x + z1.y * z1.y;
		const double w1_v = z2.x * z2.x + z2.y * z2.y;

		if (use_smem)
		{
			relion_atomicAdd_double(&s_cc[idx], cc_v);
			relion_atomicAdd_double(&s_w0[idx], w0_v);
			relion_atomicAdd_double(&s_w1[idx], w1_v);
		}
		else
		{
			relion_atomicAdd_double(&g_cc_row[idx], cc_v);
			relion_atomicAdd_double(&g_w0_row[idx], w0_v);
			relion_atomicAdd_double(&g_w1_row[idx], w1_v);
		}
	}

	__syncthreads();

	if (use_smem)
	{
		for (int k = tid; k < max_w; k += 256)
		{
			if (s_cc[k] != 0.0) relion_atomicAdd_double(&g_cc_row[k], s_cc[k]);
			if (s_w0[k] != 0.0) relion_atomicAdd_double(&g_w0_row[k], s_w0[k]);
			if (s_w1[k] != 0.0) relion_atomicAdd_double(&g_w1_row[k], s_w1[k]);
		}
	}
}

// =========================================================================
// Pass 2 (FrameRecombiner) Kernels
// =========================================================================

// Fused /sqMg^2 + negative-Nyquist cropCorner2D + zero DC + negative-Nyquist (-s_out/2)
// Fourier shift + freqWeights accumulation directly into d_sumStack[p0 + b].
template <typename FftCpxT>
__global__ void k_pass2CropShiftAccum(
	const FftCpxT * __restrict__ d_fft_sq,
	const double * __restrict__ d_shifts,      // [n_p * 2] = (dxR, dyR)
	const double * __restrict__ d_fw_frame,    // [s_out * sh_out]
	cufftDoubleComplex * __restrict__ d_sumStack,
	int n_p,
	int p0,
	int sqMg,
	int sh_sq,
	int s_out,
	int sh_out)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= n_p) return;

	const int idx2d = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int n2d = s_out * sh_out;
	if (idx2d >= n2d) return;

	const int yi = idx2d / sh_out;
	const int xi = idx2d - yi * sh_out;
	if (yi == 0 && xi == 0) return; // DC is always zeroed

	const int half_out = s_out / 2;
	const int half_sq  = sqMg / 2;
	// Negative Nyquist for BOTH cropCorner2D and Translation::shiftInFourierSpace2D
	const int y1 = (yi < half_out) ? yi : (yi - s_out);

	if (!(y1 < half_sq && y1 >= -half_sq && xi < sh_sq))
		return;

	const int y_in = (y1 < 0) ? (y1 + sqMg) : y1;
	const double sq_scale = static_cast<double>(sqMg) * static_cast<double>(sqMg);
	const FftCpxT raw = d_fft_sq[static_cast<size_t>(b) * static_cast<size_t>(sqMg) * static_cast<size_t>(sh_sq)
	                             + static_cast<size_t>(y_in) * static_cast<size_t>(sh_sq)
	                             + static_cast<size_t>(xi)];
	const double vr = static_cast<double>(raw.x) / sq_scale;
	const double vi = static_cast<double>(raw.y) / sq_scale;

	// Exact match to Translation::shiftInFourierSpace2D(obs, -dxR, -dyR):
	// xshift = +dxR / s_out, yshift = +dyR / s_out, yy = y1 (negative Nyquist)
	const double dxR = d_shifts[b * 2];
	const double dyR = d_shifts[b * 2 + 1];
	const double dotp = (kTwoPi / static_cast<double>(s_out))
	                  * (static_cast<double>(xi) * dxR + static_cast<double>(y1) * dyR);
	double sb, ca;
	sincos(dotp, &sb, &ca);

	const double sr = ca * vr - sb * vi;
	const double si = ca * vi + sb * vr;
	const double fw = __ldg(&d_fw_frame[idx2d]);

	const size_t out_idx = static_cast<size_t>(p0 + b) * static_cast<size_t>(n2d) + static_cast<size_t>(idx2d);
	d_sumStack[out_idx].x += fw * sr;
	d_sumStack[out_idx].y += fw * si;
}

// Optional single Fctf multiply + exact computePower (weighting all x > 0 by 2.0) -> inv_norm.
// Static shared memory: 256 * 8 = 2 KiB.
__global__ void k_pass2CtfAndPowerFP64(
	const cufftDoubleComplex * __restrict__ d_sumStack,
	cufftDoubleComplex * __restrict__ d_fin_cpx,
	const CudaMotionPass2CtfParams * __restrict__ d_ctf_params,
	const double * const * __restrict__ d_gamma_ptrs,
	const int * __restrict__ d_og_has_mag,
	const double * __restrict__ d_og_mag,
	double * __restrict__ d_inv_norm_batch,
	int n_p,
	int p0,
	int s_out,
	int sh_out,
	int out_size,
	int do_ctf_multiply)
{
	const int b = static_cast<int>(blockIdx.x);
	if (b >= n_p) return;

	const int tid = static_cast<int>(threadIdx.x);
	const int n2d = s_out * sh_out;

	const cufftDoubleComplex *src = d_sumStack + static_cast<size_t>(p0 + b) * static_cast<size_t>(n2d);
	cufftDoubleComplex *dst = d_fin_cpx + static_cast<size_t>(b) * static_cast<size_t>(n2d);

	double loc_pow = 0.0;
	for (int idx2d = tid; idx2d < n2d; idx2d += 256)
	{
		const int yi = idx2d / sh_out;
		const int xi = idx2d - yi * sh_out;
		cufftDoubleComplex v = src[idx2d];

		if (do_ctf_multiply)
		{
			const double c = eval_ctf_fp64(d_ctf_params[b], xi, yi, s_out, idx2d,
			                               d_gamma_ptrs, d_og_has_mag, d_og_mag);
			v.x *= c;
			v.y *= c;
		}

		dst[idx2d] = v;

		if (!(yi == 0 && xi == 0))
		{
			loc_pow += ((xi > 0) ? 2.0 : 1.0) * (v.x * v.x + v.y * v.y);
		}
	}

	__shared__ double s_pow[256];
	s_pow[tid] = loc_pow;
	__syncthreads();

	for (int stride = 128; stride > 0; stride >>= 1)
	{
		if (tid < stride)
			s_pow[tid] += s_pow[tid + stride];
		__syncthreads();
	}

	if (tid == 0)
	{
		const double cnt = static_cast<double>(s_out) * static_cast<double>(2 * sh_out - 1) - 1.0;
		const double scale2 = (cnt > 0.0) ? (s_pow[0] / cnt) : 0.0;
		const double denom = static_cast<double>(out_size) * sqrt(scale2);
		d_inv_norm_batch[b] = (denom > 0.0) ? (1.0 / denom) : 0.0;
	}
}

__global__ void k_pass2ScaleCpxFP64(
	cufftDoubleComplex * __restrict__ d_fin_cpx,
	const double * __restrict__ d_inv_norm_batch,
	int n_p,
	int n2d)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= n_p) return;

	const int idx2d = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	if (idx2d >= n2d) return;

	const double inv_n = d_inv_norm_batch[b];
	const size_t flat = static_cast<size_t>(b) * static_cast<size_t>(n2d) + static_cast<size_t>(idx2d);
	d_fin_cpx[flat].x *= inv_n;
	d_fin_cpx[flat].y *= inv_n;
}

// Center-crop real-space particle, convert to float16/float32, and compute exact FP64 slice stats.
// Static shared memory: 4 * 256 * 8 = 8 KiB.
__global__ void k_pass2CropConvertStatsFP64(
	const double * __restrict__ d_fin_real,
	unsigned char * __restrict__ d_out_bytes,
	CudaMotionSliceStats * __restrict__ d_stats,
	int n_p,
	int s_out,
	int out_size,
	int write_float16)
{
	const int b = static_cast<int>(blockIdx.x);
	if (b >= n_p) return;

	const int tid = static_cast<int>(threadIdx.x);
	const int bx = (s_out - out_size) / 2;
	const int by = (s_out - out_size) / 2;
	const int npix = out_size * out_size;

	const double *src = d_fin_real + static_cast<size_t>(b) * static_cast<size_t>(s_out) * static_cast<size_t>(s_out);

	double loc_min = DBL_MAX;
	double loc_max = -DBL_MAX;
	double loc_sum = 0.0;
	double loc_sum2 = 0.0;

	if (write_float16)
	{
		unsigned short *dst16 = reinterpret_cast<unsigned short *>(d_out_bytes)
		                      + static_cast<size_t>(b) * static_cast<size_t>(npix);
		for (int k = tid; k < npix; k += 256)
		{
			const int y = k / out_size;
			const int x = k - y * out_size;
			const double v = src[static_cast<size_t>(y + by) * static_cast<size_t>(s_out) + static_cast<size_t>(x + bx)];
			dst16[k] = relion_float2half_dev(static_cast<float>(v));
			if (v < loc_min) loc_min = v;
			if (v > loc_max) loc_max = v;
			loc_sum += v;
			loc_sum2 += v * v;
		}
	}
	else
	{
		float *dst32 = reinterpret_cast<float *>(d_out_bytes)
		             + static_cast<size_t>(b) * static_cast<size_t>(npix);
		for (int k = tid; k < npix; k += 256)
		{
			const int y = k / out_size;
			const int x = k - y * out_size;
			const double v = src[static_cast<size_t>(y + by) * static_cast<size_t>(s_out) + static_cast<size_t>(x + bx)];
			dst32[k] = static_cast<float>(v);
			if (v < loc_min) loc_min = v;
			if (v > loc_max) loc_max = v;
			loc_sum += v;
			loc_sum2 += v * v;
		}
	}

	__shared__ double s_min[256];
	__shared__ double s_max[256];
	__shared__ double s_sum[256];
	__shared__ double s_sum2[256];

	s_min[tid] = loc_min;
	s_max[tid] = loc_max;
	s_sum[tid] = loc_sum;
	s_sum2[tid] = loc_sum2;
	__syncthreads();

	for (int stride = 128; stride > 0; stride >>= 1)
	{
		if (tid < stride)
		{
			if (s_min[tid + stride] < s_min[tid]) s_min[tid] = s_min[tid + stride];
			if (s_max[tid + stride] > s_max[tid]) s_max[tid] = s_max[tid + stride];
			s_sum[tid] += s_sum[tid + stride];
			s_sum2[tid] += s_sum2[tid + stride];
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		d_stats[b].min_val = s_min[0];
		d_stats[b].max_val = s_max[0];
		d_stats[b].sum_val = s_sum[0];
		d_stats[b].sum2_val = s_sum2[0];
	}
}

// Helper to create 2D batched cuFFT plan with cufftSetAutoAllocation(0)
static bool makeBatchedPlan2D(
	cufftHandle &plan,
	int dim_y, int dim_x,
	int in_x, int out_x,
	cufftType type,
	int batch,
	size_t &ws_out)
{
	plan = 0;
	if (cufftCreate(&plan) != CUFFT_SUCCESS) { plan = 0; return false; }
	if (cufftSetAutoAllocation(plan, 0) != CUFFT_SUCCESS)
	{
		cufftDestroy(plan); plan = 0; return false;
	}
	long long int n[2] = { static_cast<long long int>(dim_y), static_cast<long long int>(dim_x) };
	long long int inembed[2] = { static_cast<long long int>(dim_y), static_cast<long long int>(in_x) };
	long long int onembed[2] = { static_cast<long long int>(dim_y), static_cast<long long int>(out_x) };
	const long long int idist = static_cast<long long int>(dim_y) * static_cast<long long int>(in_x);
	const long long int odist = static_cast<long long int>(dim_y) * static_cast<long long int>(out_x);

	if (cufftMakePlanMany64(plan, 2, n, inembed, 1, idist, onembed, 1, odist, type,
	                        static_cast<long long int>(batch), &ws_out) != CUFFT_SUCCESS)
	{
		cufftDestroy(plan); plan = 0; return false;
	}
	return true;
}

// Tail-batch sub-plan bundle sharing a single d_work area so partial batches
// (n_p < batch_p) never execute wasted FFTs on padding slots.
struct SubBatchedCufftPlan
{
	cufftHandle plan_full = 0; bool has_full = false; int batch_full = 0;
	cufftHandle plan_half = 0; bool has_half = false; int batch_half = 0;
	cufftHandle plan_8 = 0;    bool has_8 = false;
	cufftHandle plan_4 = 0;    bool has_4 = false;
	cufftHandle plan_1 = 0;    bool has_1 = false;

	void destroy()
	{
		if (has_full) { cufftDestroy(plan_full); has_full = false; }
		if (has_half) { cufftDestroy(plan_half); has_half = false; }
		if (has_8)    { cufftDestroy(plan_8);    has_8 = false; }
		if (has_4)    { cufftDestroy(plan_4);    has_4 = false; }
		if (has_1)    { cufftDestroy(plan_1);    has_1 = false; }
	}

	bool create(int dim_y, int dim_x, int in_x, int out_x, cufftType type, int bp, bool create_subs, size_t &ws_max_io)
	{
		destroy();
		batch_full = bp;
		size_t ws = 0;
		if (!makeBatchedPlan2D(plan_full, dim_y, dim_x, in_x, out_x, type, bp, ws))
			return false;
		has_full = true;
		if (ws > ws_max_io) ws_max_io = ws;
		if (!create_subs) return true;

		if (bp >= 4 && (bp / 2) != 8 && (bp / 2) != 4 && (bp / 2) != 1)
		{
			if (!makeBatchedPlan2D(plan_half, dim_y, dim_x, in_x, out_x, type, bp / 2, ws))
				return false;
			has_half = true;
			batch_half = bp / 2;
			if (ws > ws_max_io) ws_max_io = ws;
		}
		if (bp > 8)
		{
			if (!makeBatchedPlan2D(plan_8, dim_y, dim_x, in_x, out_x, type, 8, ws))
				return false;
			has_8 = true;
			if (ws > ws_max_io) ws_max_io = ws;
		}
		if (bp > 4)
		{
			if (!makeBatchedPlan2D(plan_4, dim_y, dim_x, in_x, out_x, type, 4, ws))
				return false;
			has_4 = true;
			if (ws > ws_max_io) ws_max_io = ws;
		}
		if (bp > 1)
		{
			if (!makeBatchedPlan2D(plan_1, dim_y, dim_x, in_x, out_x, type, 1, ws))
				return false;
			has_1 = true;
			if (ws > ws_max_io) ws_max_io = ws;
		}
		return true;
	}

	bool bind(void *d_work, cudaStream_t stream) const
	{
		auto bindOne = [&](cufftHandle p, bool has) -> bool {
			if (!has) return true;
			return cufftSetWorkArea(p, d_work) == CUFFT_SUCCESS &&
			       cufftSetStream(p, stream) == CUFFT_SUCCESS;
		};
		return bindOne(plan_full, has_full) &&
		       bindOne(plan_half, has_half) &&
		       bindOne(plan_8, has_8) &&
		       bindOne(plan_4, has_4) &&
		       bindOne(plan_1, has_1);
	}

	bool execD2Z(cufftDoubleReal *d_in, cufftDoubleComplex *d_out, size_t in_stride, size_t out_stride, int n_p, bool use_sub) const
	{
		if (!use_sub || n_p >= batch_full)
			return cufftExecD2Z(plan_full, d_in, d_out) == CUFFT_SUCCESS;
		int off = 0;
		while (off < n_p)
		{
			const int rem = n_p - off;
			if (has_half && rem >= batch_half)
			{
				if (cufftExecD2Z(plan_half, d_in + static_cast<size_t>(off) * in_stride,
				                 d_out + static_cast<size_t>(off) * out_stride) != CUFFT_SUCCESS) return false;
				off += batch_half;
			}
			else if (has_8 && rem >= 8)
			{
				if (cufftExecD2Z(plan_8, d_in + static_cast<size_t>(off) * in_stride,
				                 d_out + static_cast<size_t>(off) * out_stride) != CUFFT_SUCCESS) return false;
				off += 8;
			}
			else if (has_4 && rem >= 4)
			{
				if (cufftExecD2Z(plan_4, d_in + static_cast<size_t>(off) * in_stride,
				                 d_out + static_cast<size_t>(off) * out_stride) != CUFFT_SUCCESS) return false;
				off += 4;
			}
			else if (has_1)
			{
				if (cufftExecD2Z(plan_1, d_in + static_cast<size_t>(off) * in_stride,
				                 d_out + static_cast<size_t>(off) * out_stride) != CUFFT_SUCCESS) return false;
				off += 1;
			}
			else
			{
				return cufftExecD2Z(plan_full, d_in, d_out) == CUFFT_SUCCESS;
			}
		}
		return true;
	}

	bool execZ2D(cufftDoubleComplex *d_in, cufftDoubleReal *d_out, size_t in_stride, size_t out_stride, int n_p, bool use_sub) const
	{
		if (!use_sub || n_p >= batch_full)
			return cufftExecZ2D(plan_full, d_in, d_out) == CUFFT_SUCCESS;
		int off = 0;
		while (off < n_p)
		{
			const int rem = n_p - off;
			if (has_half && rem >= batch_half)
			{
				if (cufftExecZ2D(plan_half, d_in + static_cast<size_t>(off) * in_stride,
				                 d_out + static_cast<size_t>(off) * out_stride) != CUFFT_SUCCESS) return false;
				off += batch_half;
			}
			else if (has_8 && rem >= 8)
			{
				if (cufftExecZ2D(plan_8, d_in + static_cast<size_t>(off) * in_stride,
				                 d_out + static_cast<size_t>(off) * out_stride) != CUFFT_SUCCESS) return false;
				off += 8;
			}
			else if (has_4 && rem >= 4)
			{
				if (cufftExecZ2D(plan_4, d_in + static_cast<size_t>(off) * in_stride,
				                 d_out + static_cast<size_t>(off) * out_stride) != CUFFT_SUCCESS) return false;
				off += 4;
			}
			else if (has_1)
			{
				if (cufftExecZ2D(plan_1, d_in + static_cast<size_t>(off) * in_stride,
				                 d_out + static_cast<size_t>(off) * out_stride) != CUFFT_SUCCESS) return false;
				off += 1;
			}
			else
			{
				return cufftExecZ2D(plan_full, d_in, d_out) == CUFFT_SUCCESS;
			}
		}
		return true;
	}

	bool execR2C(cufftReal *d_in, cufftComplex *d_out, size_t in_stride, size_t out_stride, int n_p, bool use_sub) const
	{
		if (!use_sub || n_p >= batch_full)
			return cufftExecR2C(plan_full, d_in, d_out) == CUFFT_SUCCESS;
		int off = 0;
		while (off < n_p)
		{
			const int rem = n_p - off;
			if (has_half && rem >= batch_half)
			{
				if (cufftExecR2C(plan_half, d_in + static_cast<size_t>(off) * in_stride,
				                 d_out + static_cast<size_t>(off) * out_stride) != CUFFT_SUCCESS) return false;
				off += batch_half;
			}
			else if (has_8 && rem >= 8)
			{
				if (cufftExecR2C(plan_8, d_in + static_cast<size_t>(off) * in_stride,
				                 d_out + static_cast<size_t>(off) * out_stride) != CUFFT_SUCCESS) return false;
				off += 8;
			}
			else if (has_4 && rem >= 4)
			{
				if (cufftExecR2C(plan_4, d_in + static_cast<size_t>(off) * in_stride,
				                 d_out + static_cast<size_t>(off) * out_stride) != CUFFT_SUCCESS) return false;
				off += 4;
			}
			else if (has_1)
			{
				if (cufftExecR2C(plan_1, d_in + static_cast<size_t>(off) * in_stride,
				                 d_out + static_cast<size_t>(off) * out_stride) != CUFFT_SUCCESS) return false;
				off += 1;
			}
			else
			{
				return cufftExecR2C(plan_full, d_in, d_out) == CUFFT_SUCCESS;
			}
		}
		return true;
	}

	bool execC2R(cufftComplex *d_in, cufftReal *d_out, size_t in_stride, size_t out_stride, int n_p, bool use_sub) const
	{
		if (!use_sub || n_p >= batch_full)
			return cufftExecC2R(plan_full, d_in, d_out) == CUFFT_SUCCESS;
		int off = 0;
		while (off < n_p)
		{
			const int rem = n_p - off;
			if (has_half && rem >= batch_half)
			{
				if (cufftExecC2R(plan_half, d_in + static_cast<size_t>(off) * in_stride,
				                 d_out + static_cast<size_t>(off) * out_stride) != CUFFT_SUCCESS) return false;
				off += batch_half;
			}
			else if (has_8 && rem >= 8)
			{
				if (cufftExecC2R(plan_8, d_in + static_cast<size_t>(off) * in_stride,
				                 d_out + static_cast<size_t>(off) * out_stride) != CUFFT_SUCCESS) return false;
				off += 8;
			}
			else if (has_4 && rem >= 4)
			{
				if (cufftExecC2R(plan_4, d_in + static_cast<size_t>(off) * in_stride,
				                 d_out + static_cast<size_t>(off) * out_stride) != CUFFT_SUCCESS) return false;
				off += 4;
			}
			else if (has_1)
			{
				if (cufftExecC2R(plan_1, d_in + static_cast<size_t>(off) * in_stride,
				                 d_out + static_cast<size_t>(off) * out_stride) != CUFFT_SUCCESS) return false;
				off += 1;
			}
			else
			{
				return cufftExecC2R(plan_full, d_in, d_out) == CUFFT_SUCCESS;
			}
		}
		return true;
	}
};

// Compute Pearson correlation and relative RMS between two FP64 vectors (for =2 self-checks)
static void computeParityStats(const double *ref, const double *test, size_t n, double &out_r, double &out_rms_rel, double &out_max_rel)
{
	double mean_r = 0.0, mean_t = 0.0;
	for (size_t i = 0; i < n; i++)
	{
		const double vr = ref[i], vt = test[i];
		if (!std::isfinite(vr) || !std::isfinite(vt))
		{
			out_r = std::numeric_limits<double>::quiet_NaN();
			out_rms_rel = std::numeric_limits<double>::quiet_NaN();
			out_max_rel = std::numeric_limits<double>::quiet_NaN();
			return;
		}
		mean_r += vr;
		mean_t += vt;
	}
	if (n > 0) { mean_r /= static_cast<double>(n); mean_t /= static_cast<double>(n); }

	double num = 0.0, dr2 = 0.0, dt2 = 0.0, diff2 = 0.0, ref2 = 0.0, max_ad = 0.0, max_ref = 0.0;
	for (size_t i = 0; i < n; i++)
	{
		const double vr = ref[i], vt = test[i];
		const double cr = vr - mean_r, ct = vt - mean_t;
		num += cr * ct;
		dr2 += cr * cr;
		dt2 += ct * ct;
		const double ad = std::fabs(vt - vr);
		diff2 += ad * ad;
		ref2 += vr * vr;
		if (ad > max_ad) max_ad = ad;
		if (std::fabs(vr) > max_ref) max_ref = std::fabs(vr);
	}
	out_r = (dr2 > 0.0 && dt2 > 0.0) ? (num / std::sqrt(dr2 * dt2)) : ((diff2 == 0.0) ? 1.0 : 0.0);
	out_rms_rel = std::sqrt(diff2 / std::max(1e-30, ref2));
	out_max_rel = max_ad / std::max(1e-30, max_ref);
}

} // anonymous namespace

// =========================================================================
// Pass 1 Context & API Implementation
// =========================================================================

struct CudaMotionPass1Context
{
	int gpu_dev_id = -1;
	size_t min_free_bytes = 0;
	int sqMg = 0, sh_sq = 0;
	int s = 0, sh = 0;
	int s2 = 0, sh2 = 0;
	int fc = 0;
	int batch_p = 0;
	int vol_xdim = 0, vol_ydim = 0, vol_zdim = 0;
	int vol_start_y = 0, vol_start_z = 0, r_max_ref_2 = 0;
	int num_optics = 0;
	int async_mode = 1;
	int fp32_mode = 0;

	cudaStream_t stream = NULL;
	SubBatchedCufftPlan plan_d2z;
	SubBatchedCufftPlan plan_z2d;
	SubBatchedCufftPlan plan_r2c;
	SubBatchedCufftPlan plan_c2r;
	void *d_work = NULL;

	// Resident 3D half-map projectors
	cufftDoubleComplex *d_proj0 = NULL;
	cufftDoubleComplex *d_proj1 = NULL;

	// Per-optics-group GPU tables
	std::vector<double*> d_gamma_alloc;
	std::vector<cufftDoubleComplex*> d_phase_alloc;
	std::vector<double*> d_mtf_alloc;
	double **d_gamma_ptrs = NULL;
	cufftDoubleComplex **d_phase_ptrs = NULL;
	double **d_mtf_ptrs = NULL;
	int *d_og_has_mag = NULL;
	double *d_og_mag = NULL;

	// Cached damage weights [fc * s * sh]
	double *d_dmg = NULL;
	int last_dmg_og = -999999;

	// Bounded batch scratch (2-slot pinned ring for async H2D/D2H overlap)
	float *h_patch_pin[2] = { NULL, NULL };
	cudaEvent_t ev_patch_done[2] = { NULL, NULL };
	int cur_patch_slot = 0;
	float *d_patch_f32 = NULL;
	double *d_real_sq = NULL;
	cufftDoubleComplex *d_fft_sq = NULL;
	cufftDoubleComplex *d_fraw_batch = NULL;
	cufftDoubleComplex *h_fraw_pin = NULL;
	cufftDoubleComplex *d_pred = NULL;
	cufftDoubleComplex *d_cc_in = NULL;
	double *d_cc_out = NULL;
	double *h_cc_pin[2] = { NULL, NULL };
	cudaEvent_t ev_cc_done[2] = { NULL, NULL };
	CudaMotionParticleParams *d_params = NULL;
	CudaMotionParticleParams *h_params_pin = NULL;
	int *d_origins_xy = NULL;
	int *h_origins_pin[2] = { NULL, NULL };

	// Optional resident VRAM movie cache (1 full slot or 2 ping-pong slots for CPU/GPU overlap)
	cufftDoubleComplex *d_movie_cache = NULL;
	size_t d_movie_cache_bytes = 0;

	// Per-micrograph stats & per-slot normalization buffers (grow on demand)
	int cap_pc = 0;
	double *d_raw_var = NULL;
	double *d_raw_pow = NULL;
	int slot_pc[2] = { 0, 0 };
	int slot_fc[2] = { 0, 0 };
	bool slot_use_vram[2] = { false, false };
	size_t slot_vram_offset_elems[2] = { 0, 0 };
	int cap_alpha_slot[2] = { 0, 0 };
	double *d_alpha_slot[2] = { NULL, NULL };
	double *d_inv_norm_slot[2] = { NULL, NULL };
	double *d_tracks_xy = NULL;
	size_t cap_tracks_doubles = 0;

	// FCC output buffers [fc * sh_ref]
	double *d_fcc_cc = NULL;
	double *d_fcc_w0 = NULL;
	double *d_fcc_w1 = NULL;
	size_t cap_fcc_elems = 0;

	// Host precomputed shell counts wgh1[sh]
	std::vector<int> h_wgh1;
	std::vector<double> h_raw_var;
	std::vector<double> h_raw_pow;
};

void cudaMotionPass1Destroy(CudaMotionPass1Context *ctx)
{
	if (ctx == NULL) return;
	ScopedCudaDeviceGuard dev_guard(true, ctx->gpu_dev_id);

	if (ctx->stream != NULL)
		cudaStreamSynchronize(ctx->stream);

	ctx->plan_d2z.destroy();
	ctx->plan_z2d.destroy();
	ctx->plan_r2c.destroy();
	ctx->plan_c2r.destroy();
	if (ctx->d_work != NULL) cudaFree(ctx->d_work);

	if (ctx->d_proj0 != NULL) cudaFree(ctx->d_proj0);
	if (ctx->d_proj1 != NULL) cudaFree(ctx->d_proj1);

	for (auto *p : ctx->d_gamma_alloc) if (p != NULL) cudaFree(p);
	for (auto *p : ctx->d_phase_alloc) if (p != NULL) cudaFree(p);
	for (auto *p : ctx->d_mtf_alloc)   if (p != NULL) cudaFree(p);
	if (ctx->d_gamma_ptrs != NULL) cudaFree(ctx->d_gamma_ptrs);
	if (ctx->d_phase_ptrs != NULL) cudaFree(ctx->d_phase_ptrs);
	if (ctx->d_mtf_ptrs != NULL)   cudaFree(ctx->d_mtf_ptrs);
	if (ctx->d_og_has_mag != NULL) cudaFree(ctx->d_og_has_mag);
	if (ctx->d_og_mag != NULL)     cudaFree(ctx->d_og_mag);

	if (ctx->d_dmg != NULL) cudaFree(ctx->d_dmg);

	for (int sl = 0; sl < 2; sl++)
	{
		if (ctx->ev_patch_done[sl] != NULL) cudaEventDestroy(ctx->ev_patch_done[sl]);
		if (ctx->h_patch_pin[sl] != NULL)   cudaFreeHost(ctx->h_patch_pin[sl]);
		if (ctx->ev_cc_done[sl] != NULL)    cudaEventDestroy(ctx->ev_cc_done[sl]);
		if (ctx->h_cc_pin[sl] != NULL)      cudaFreeHost(ctx->h_cc_pin[sl]);
		if (ctx->h_origins_pin[sl] != NULL) cudaFreeHost(ctx->h_origins_pin[sl]);
	}
	if (ctx->d_patch_f32 != NULL)  cudaFree(ctx->d_patch_f32);
	if (ctx->d_real_sq != NULL)    cudaFree(ctx->d_real_sq);
	if (ctx->d_fft_sq != NULL)     cudaFree(ctx->d_fft_sq);
	if (ctx->d_fraw_batch != NULL) cudaFree(ctx->d_fraw_batch);
	if (ctx->h_fraw_pin != NULL)   cudaFreeHost(ctx->h_fraw_pin);
	if (ctx->d_pred != NULL)       cudaFree(ctx->d_pred);
	if (ctx->d_cc_in != NULL)      cudaFree(ctx->d_cc_in);
	if (ctx->d_cc_out != NULL)     cudaFree(ctx->d_cc_out);
	if (ctx->d_params != NULL)      cudaFree(ctx->d_params);
	if (ctx->h_params_pin != NULL)  cudaFreeHost(ctx->h_params_pin);
	if (ctx->d_origins_xy != NULL)  cudaFree(ctx->d_origins_xy);

	if (ctx->d_movie_cache != NULL) cudaFree(ctx->d_movie_cache);

	if (ctx->d_raw_var != NULL)   cudaFree(ctx->d_raw_var);
	if (ctx->d_raw_pow != NULL)   cudaFree(ctx->d_raw_pow);
	for (int sl = 0; sl < 2; sl++)
	{
		if (ctx->d_alpha_slot[sl] != NULL)    cudaFree(ctx->d_alpha_slot[sl]);
		if (ctx->d_inv_norm_slot[sl] != NULL) cudaFree(ctx->d_inv_norm_slot[sl]);
	}
	if (ctx->d_tracks_xy != NULL) cudaFree(ctx->d_tracks_xy);

	if (ctx->d_fcc_cc != NULL) cudaFree(ctx->d_fcc_cc);
	if (ctx->d_fcc_w0 != NULL) cudaFree(ctx->d_fcc_w0);
	if (ctx->d_fcc_w1 != NULL) cudaFree(ctx->d_fcc_w1);

	if (ctx->stream != NULL) cudaStreamDestroy(ctx->stream);

	delete ctx;
}

CudaMotionPass1Context *cudaMotionPass1Create(
	const CudaMotionPass1Config &cfg,
	const Complex *h_proj0,
	const Complex *h_proj1,
	const CudaMotionOpticsHost *optics,
	int num_optics,
	int &out_batch_p,
	std::string &fail_reason)
{
	out_batch_p = 0;
	fail_reason.clear();

	if (cfg.sqMg <= 0 || cfg.box_size <= 0 || (cfg.box_size % 2) != 0 ||
	    cfg.cc_size < cfg.box_size || cfg.fc <= 0 || h_proj0 == NULL || h_proj1 == NULL ||
	    num_optics <= 0 || optics == NULL)
	{
		fail_reason = "invalid Pass 1 GPU config parameters";
		return NULL;
	}

	ScopedCudaDeviceGuard dev_guard(true, cfg.gpu_dev_id);
	if (!dev_guard.ok())
	{
		fail_reason = "failed to select CUDA device";
		return NULL;
	}

	// Hold per-physical-GPU semaphore ONLY inside Create() (NEVER across MPI collectives!)
	CudaDeviceSemGuard sem;
	sem.lock(cfg.gpu_dev_id, kMotionSemMagic);

	size_t free_b = 0, total_b = 0;
	if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
	{
		fail_reason = "cudaMemGetInfo failed";
		return NULL;
	}

	const int sqMg = cfg.sqMg;
	const int sh_sq = sqMg / 2 + 1;
	const int s = cfg.box_size;
	const int sh = s / 2 + 1;
	const int s2 = cfg.cc_size;
	const int sh2 = s2 / 2 + 1;
	const size_t n2d = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t vol_elems = static_cast<size_t>(cfg.vol_xdim)
	                       * static_cast<size_t>(cfg.vol_ydim)
	                       * static_cast<size_t>(cfg.vol_zdim);
	const size_t proj_bytes = vol_elems * sizeof(cufftDoubleComplex);

	size_t optics_bytes = static_cast<size_t>(num_optics) * (3 * sizeof(void*) + sizeof(int) + 4 * sizeof(double));
	for (int og = 0; og < num_optics; og++)
	{
		if (optics[og].gamma_offset != NULL) optics_bytes += n2d * sizeof(double);
		if (optics[og].phase_corr != NULL)   optics_bytes += n2d * sizeof(cufftDoubleComplex);
		if (optics[og].mtf_img != NULL)      optics_bytes += n2d * sizeof(double);
	}
	const size_t dmg_bytes = static_cast<size_t>(cfg.fc) * n2d * sizeof(double);

	const size_t per_p_scratch =
		static_cast<size_t>(sqMg) * static_cast<size_t>(sqMg) * (sizeof(float) + sizeof(double))
		+ static_cast<size_t>(sqMg) * static_cast<size_t>(sh_sq) * sizeof(cufftDoubleComplex)
		+ n2d * sizeof(cufftDoubleComplex) * 2 // d_fraw_batch + d_pred
		+ static_cast<size_t>(s2) * static_cast<size_t>(sh2) * sizeof(cufftDoubleComplex)
		+ static_cast<size_t>(s2) * static_cast<size_t>(s2) * sizeof(double)
		+ sizeof(CudaMotionParticleParams);

	const size_t safety_margin = cfg.min_free_bytes + (512ULL << 20);
	const size_t fixed_bytes = 2 * proj_bytes + optics_bytes + dmg_bytes + (64ULL << 20);
	if (free_b <= safety_margin + fixed_bytes)
	{
		std::ostringstream oss;
		oss << "insufficient VRAM for Pass 1 projectors ("
		    << ((fixed_bytes + safety_margin) >> 20) << " MiB required, "
		    << (free_b >> 20) << " MiB free)";
		fail_reason = oss.str();
		return NULL;
	}

	const size_t avail_for_scratch = std::min<size_t>(1ULL << 30, free_b - safety_margin - fixed_bytes);
	const int candidates[] = { 64, 32, 16, 8, 4, 2, 1 };
	int chosen_bp = 0;
	for (int bp : candidates)
	{
		// Estimate cuFFT work <= ~2x FFT buffer size
		const size_t est = static_cast<size_t>(bp) * per_p_scratch * 2;
		if (est <= avail_for_scratch)
		{
			chosen_bp = bp;
			break;
		}
	}
	if (chosen_bp == 0) chosen_bp = 1;

	CudaMotionPass1Context *ctx = new CudaMotionPass1Context();
	ctx->gpu_dev_id = cfg.gpu_dev_id;
	ctx->min_free_bytes = cfg.min_free_bytes;
	ctx->sqMg = sqMg; ctx->sh_sq = sh_sq;
	ctx->s = s; ctx->sh = sh;
	ctx->s2 = s2; ctx->sh2 = sh2;
	ctx->fc = cfg.fc;
	ctx->batch_p = chosen_bp;
	ctx->vol_xdim = cfg.vol_xdim;
	ctx->vol_ydim = cfg.vol_ydim;
	ctx->vol_zdim = cfg.vol_zdim;
	ctx->vol_start_y = cfg.vol_start_y;
	ctx->vol_start_z = cfg.vol_start_z;
	ctx->r_max_ref_2 = cfg.r_max_ref_2;
	ctx->num_optics = num_optics;

	// Precompute host shell counts wgh1[sh] matching StackHelper::powerSpectrum
	ctx->h_wgh1.assign(sh, 0);
	for (int yi = 0; yi < s; yi++)
	{
		const int y_pos = (yi < sh) ? yi : (yi - s);
		const double yy2 = static_cast<double>(y_pos) * static_cast<double>(y_pos);
		for (int xi = 0; xi < sh; xi++)
		{
			const int r = static_cast<int>(std::sqrt(static_cast<double>(xi * xi) + yy2));
			if (r < sh) ctx->h_wgh1[r]++;
		}
	}

	auto failClean = [&](const std::string &msg) -> CudaMotionPass1Context* {
		fail_reason = msg;
		cudaMotionPass1Destroy(ctx);
		return NULL;
	};

	if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess)
		return failClean("cudaStreamCreateWithFlags failed");

	ctx->async_mode = getPolishGpuAsyncMode();
	ctx->fp32_mode = getPolishGpuFp32Mode();
	const bool create_subs = (ctx->async_mode >= 1);

	// Create cuFFT plans with AutoAllocation(0) & step chosen_bp down if actual Bluestein ws_max
	// + batch scratch exceeds available VRAM (prevents unnecessary CPU fallback on 8 GB GPUs).
	size_t ws_max = 4096ULL;
	bool plans_fit = false;
	for (int bp_try = chosen_bp; bp_try >= 1; bp_try = (bp_try > 1) ? (bp_try / 2) : 0)
	{
		ws_max = 4096ULL;
		ctx->plan_d2z.destroy();
		ctx->plan_z2d.destroy();
		ctx->plan_r2c.destroy();
		ctx->plan_c2r.destroy();
		bool ok_p = ctx->plan_d2z.create(sqMg, sqMg, sqMg, sh_sq, CUFFT_D2Z, bp_try, create_subs, ws_max) &&
		            ctx->plan_z2d.create(s2, s2, sh2, s2, CUFFT_Z2D, bp_try, create_subs, ws_max);
		if (ok_p && ctx->fp32_mode >= 1)
		{
			ok_p = ctx->plan_r2c.create(sqMg, sqMg, sqMg, sh_sq, CUFFT_R2C, bp_try, create_subs, ws_max) &&
			       ctx->plan_c2r.create(s2, s2, sh2, s2, CUFFT_C2R, bp_try, create_subs, ws_max);
		}
		if (!ok_p)
			continue;
		const size_t total_batch_need = static_cast<size_t>(bp_try) * per_p_scratch + ws_max;
		if (total_batch_need <= avail_for_scratch || bp_try == 1)
		{
			if (cudaMalloc(&ctx->d_work, ws_max) == cudaSuccess)
			{
				chosen_bp = bp_try;
				ctx->batch_p = chosen_bp;
				plans_fit = true;
				break;
			}
			cudaGetLastError();
		}
	}
	if (!plans_fit)
		return failClean("cufftMakePlanMany64/cudaMalloc(d_work) failed after batch step-down");
	if (!ctx->plan_d2z.bind(ctx->d_work, ctx->stream) ||
	    !ctx->plan_z2d.bind(ctx->d_work, ctx->stream) ||
	    (ctx->fp32_mode >= 1 && (!ctx->plan_r2c.bind(ctx->d_work, ctx->stream) ||
	                             !ctx->plan_c2r.bind(ctx->d_work, ctx->stream))))
		return failClean("cufftSetWorkArea/SetStream failed");

	// Upload resident 3D half-map projectors (exact FP64)
	if (cudaMalloc(&ctx->d_proj0, proj_bytes) != cudaSuccess ||
	    cudaMalloc(&ctx->d_proj1, proj_bytes) != cudaSuccess)
		return failClean("cudaMalloc(d_proj0/1) failed");

	if (sizeof(Complex) == sizeof(cufftDoubleComplex))
	{
		if (cudaMemcpy(ctx->d_proj0, h_proj0, proj_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
		    cudaMemcpy(ctx->d_proj1, h_proj1, proj_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
			return failClean("cudaMemcpy(d_proj0/1) failed");
	}
	else
	{
		std::vector<cufftDoubleComplex> tmp(vol_elems);
		for (size_t i = 0; i < vol_elems; i++) { tmp[i].x = h_proj0[i].real; tmp[i].y = h_proj0[i].imag; }
		if (cudaMemcpy(ctx->d_proj0, tmp.data(), proj_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
			return failClean("cudaMemcpy(d_proj0) failed");
		for (size_t i = 0; i < vol_elems; i++) { tmp[i].x = h_proj1[i].real; tmp[i].y = h_proj1[i].imag; }
		if (cudaMemcpy(ctx->d_proj1, tmp.data(), proj_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
			return failClean("cudaMemcpy(d_proj1) failed");
	}

	// Upload per-optics-group arrays
	ctx->d_gamma_alloc.assign(num_optics, NULL);
	ctx->d_phase_alloc.assign(num_optics, NULL);
	ctx->d_mtf_alloc.assign(num_optics, NULL);
	std::vector<int> h_has_mag(num_optics, 0);
	std::vector<double> h_mag(num_optics * 4, 0.0);

	for (int og = 0; og < num_optics; og++)
	{
		h_has_mag[og] = optics[og].has_mag;
		h_mag[og * 4 + 0] = optics[og].m00;
		h_mag[og * 4 + 1] = optics[og].m01;
		h_mag[og * 4 + 2] = optics[og].m10;
		h_mag[og * 4 + 3] = optics[og].m11;

		if (optics[og].gamma_offset != NULL)
		{
			if (cudaMalloc(&ctx->d_gamma_alloc[og], n2d * sizeof(double)) != cudaSuccess)
				return failClean("cudaMalloc(gamma_offset) failed");
			if (sizeof(RFLOAT) == sizeof(double))
			{
				if (cudaMemcpy(ctx->d_gamma_alloc[og], optics[og].gamma_offset, n2d * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
					return failClean("cudaMemcpy(gamma_offset) failed");
			}
			else
			{
				std::vector<double> t(n2d);
				for (size_t i = 0; i < n2d; i++) t[i] = optics[og].gamma_offset[i];
				if (cudaMemcpy(ctx->d_gamma_alloc[og], t.data(), n2d * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
					return failClean("cudaMemcpy(gamma_offset) failed");
			}
		}
		if (optics[og].phase_corr != NULL)
		{
			if (cudaMalloc(&ctx->d_phase_alloc[og], n2d * sizeof(cufftDoubleComplex)) != cudaSuccess)
				return failClean("cudaMalloc(phase_corr) failed");
			if (sizeof(Complex) == sizeof(cufftDoubleComplex))
			{
				if (cudaMemcpy(ctx->d_phase_alloc[og], optics[og].phase_corr, n2d * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice) != cudaSuccess)
					return failClean("cudaMemcpy(phase_corr) failed");
			}
			else
			{
				std::vector<cufftDoubleComplex> t(n2d);
				for (size_t i = 0; i < n2d; i++) { t[i].x = optics[og].phase_corr[i].real; t[i].y = optics[og].phase_corr[i].imag; }
				if (cudaMemcpy(ctx->d_phase_alloc[og], t.data(), n2d * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice) != cudaSuccess)
					return failClean("cudaMemcpy(phase_corr) failed");
			}
		}
		if (optics[og].mtf_img != NULL)
		{
			if (cudaMalloc(&ctx->d_mtf_alloc[og], n2d * sizeof(double)) != cudaSuccess)
				return failClean("cudaMalloc(mtf_img) failed");
			if (sizeof(RFLOAT) == sizeof(double))
			{
				if (cudaMemcpy(ctx->d_mtf_alloc[og], optics[og].mtf_img, n2d * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
					return failClean("cudaMemcpy(mtf_img) failed");
			}
			else
			{
				std::vector<double> t(n2d);
				for (size_t i = 0; i < n2d; i++) t[i] = optics[og].mtf_img[i];
				if (cudaMemcpy(ctx->d_mtf_alloc[og], t.data(), n2d * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
					return failClean("cudaMemcpy(mtf_img) failed");
			}
		}
	}

	if (cudaMalloc(&ctx->d_gamma_ptrs, num_optics * sizeof(double*)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_phase_ptrs, num_optics * sizeof(cufftDoubleComplex*)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_mtf_ptrs, num_optics * sizeof(double*)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_og_has_mag, num_optics * sizeof(int)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_og_mag, num_optics * 4 * sizeof(double)) != cudaSuccess ||
	    cudaMemcpy(ctx->d_gamma_ptrs, ctx->d_gamma_alloc.data(), num_optics * sizeof(double*), cudaMemcpyHostToDevice) != cudaSuccess ||
	    cudaMemcpy(ctx->d_phase_ptrs, ctx->d_phase_alloc.data(), num_optics * sizeof(cufftDoubleComplex*), cudaMemcpyHostToDevice) != cudaSuccess ||
	    cudaMemcpy(ctx->d_mtf_ptrs, ctx->d_mtf_alloc.data(), num_optics * sizeof(double*), cudaMemcpyHostToDevice) != cudaSuccess ||
	    cudaMemcpy(ctx->d_og_has_mag, h_has_mag.data(), num_optics * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
	    cudaMemcpy(ctx->d_og_mag, h_mag.data(), num_optics * 4 * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
		return failClean("failed to upload optics tables");

	// Allocate damage weights & bounded batch scratch buffers
	const size_t patch_elems = static_cast<size_t>(chosen_bp) * static_cast<size_t>(sqMg) * static_cast<size_t>(sqMg);
	const size_t fft_sq_elems = static_cast<size_t>(chosen_bp) * static_cast<size_t>(sqMg) * static_cast<size_t>(sh_sq);
	const size_t fraw_elems = static_cast<size_t>(chosen_bp) * n2d;
	const size_t cc_in_elems = static_cast<size_t>(chosen_bp) * static_cast<size_t>(s2) * static_cast<size_t>(sh2);
	const size_t cc_out_elems = static_cast<size_t>(chosen_bp) * static_cast<size_t>(s2) * static_cast<size_t>(s2);

	const int num_ring = (ctx->async_mode >= 1) ? 2 : 1;
	for (int sl = 0; sl < num_ring; sl++)
	{
		if (cudaMallocHost(&ctx->h_patch_pin[sl], patch_elems * sizeof(float)) != cudaSuccess ||
		    cudaEventCreateWithFlags(&ctx->ev_patch_done[sl], cudaEventDisableTiming) != cudaSuccess ||
		    cudaMallocHost(&ctx->h_cc_pin[sl], cc_out_elems * sizeof(double)) != cudaSuccess ||
		    cudaEventCreateWithFlags(&ctx->ev_cc_done[sl], cudaEventDisableTiming) != cudaSuccess ||
		    cudaMallocHost(&ctx->h_origins_pin[sl], static_cast<size_t>(chosen_bp) * 2 * sizeof(int)) != cudaSuccess)
			return failClean("failed to allocate Pass 1 pinned ring buffers/events");
	}

	if (cudaMalloc(&ctx->d_dmg, dmg_bytes) != cudaSuccess ||
	    cudaMalloc(&ctx->d_patch_f32, patch_elems * sizeof(float)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_real_sq, patch_elems * sizeof(double)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_fft_sq, fft_sq_elems * sizeof(cufftDoubleComplex)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_fraw_batch, fraw_elems * sizeof(cufftDoubleComplex)) != cudaSuccess ||
	    cudaMallocHost(&ctx->h_fraw_pin, fraw_elems * sizeof(cufftDoubleComplex)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_pred, fraw_elems * sizeof(cufftDoubleComplex)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_cc_in, cc_in_elems * sizeof(cufftDoubleComplex)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_cc_out, cc_out_elems * sizeof(double)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_params, chosen_bp * sizeof(CudaMotionParticleParams)) != cudaSuccess ||
	    cudaMallocHost(&ctx->h_params_pin, chosen_bp * sizeof(CudaMotionParticleParams)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_origins_xy, static_cast<size_t>(chosen_bp) * 2 * sizeof(int)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_inv_norm_slot[0], sh * sizeof(double)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_inv_norm_slot[1], sh * sizeof(double)) != cudaSuccess)
		return failClean("failed to allocate Pass 1 scratch buffers");

	// Zero scratch once so unused batch tail slots never hold uninitialized/NaN bits
	cudaMemset(ctx->d_patch_f32, 0, patch_elems * sizeof(float));
	cudaMemset(ctx->d_real_sq, 0, patch_elems * sizeof(double));
	cudaMemset(ctx->d_cc_in, 0, cc_in_elems * sizeof(cufftDoubleComplex));

	// Optionally allocate bounded resident VRAM movie cache if spare VRAM > min_free + 1.5 GiB.
	// Divide available spare VRAM fairly when multiple local MPI ranks share the same GPU.
	size_t free_after = 0;
	if (cudaMemGetInfo(&free_after, &total_b) == cudaSuccess)
	{
		int est_ranks_per_gpu = 1;
		{
			int local_ranks = 1;
			const char *e_loc = std::getenv("OMPI_COMM_WORLD_LOCAL_SIZE");
			if (!e_loc || !*e_loc) e_loc = std::getenv("MPI_LOCALNRANKS");
			if (!e_loc || !*e_loc) e_loc = std::getenv("PMI_LOCAL_SIZE");
			if (!e_loc || !*e_loc) e_loc = std::getenv("SLURM_NTASKS_PER_NODE");
			if (e_loc && *e_loc)
			{
				int lr = std::atoi(e_loc);
				if (lr > 1) local_ranks = lr;
			}
			int n_vis_gpus = 1;
			if (cudaGetDeviceCount(&n_vis_gpus) != cudaSuccess || n_vis_gpus < 1)
				n_vis_gpus = 1;
			if (local_ranks > n_vis_gpus)
				est_ranks_per_gpu = (local_ranks + n_vis_gpus - 1) / n_vis_gpus;
		}
		const size_t reserve = cfg.min_free_bytes + (1024ULL << 20);
		if (free_after > reserve + (512ULL << 20))
		{
			const size_t spare = (free_after - reserve) / static_cast<size_t>(est_ranks_per_gpu);
			// Scale resident movie cache cap to total GPU VRAM divided by sharing ranks (up to 64 GiB on HBM GPUs)
			const size_t vram_cap = std::max<size_t>(
				(8ULL << 30) / static_cast<size_t>(est_ranks_per_gpu),
				std::min<size_t>(64ULL << 30, total_b / (2ULL * static_cast<size_t>(est_ranks_per_gpu))));
			const size_t cache_bytes = std::min<size_t>(spare, vram_cap);
			if (cache_bytes >= (64ULL << 20) && cudaMalloc(&ctx->d_movie_cache, cache_bytes) == cudaSuccess)
			{
				ctx->d_movie_cache_bytes = cache_bytes;
			}
			else
			{
				cudaGetLastError();
				ctx->d_movie_cache = NULL;
				ctx->d_movie_cache_bytes = 0;
			}
		}
	}

	out_batch_p = chosen_bp;
	return ctx;
}

bool cudaMotionPass1CanUseTwoVramSlots(const CudaMotionPass1Context *ctx, int pc, int fc)
{
	if (ctx == NULL || pc <= 0 || fc <= 0 || ctx->d_movie_cache == NULL || ctx->d_movie_cache_bytes == 0)
		return false;
	const size_t need_movie_bytes = static_cast<size_t>(pc) * static_cast<size_t>(fc)
	                              * static_cast<size_t>(ctx->s) * static_cast<size_t>(ctx->sh)
	                              * sizeof(cufftDoubleComplex);
	const size_t total_elems = ctx->d_movie_cache_bytes / sizeof(cufftDoubleComplex);
	const size_t half_budget_bytes = (total_elems / 2) * sizeof(cufftDoubleComplex);
	// Never downgrade a micrograph from VRAM-resident (1 slot) to PCIe host-spill (2 slots).
	return (need_movie_bytes <= half_budget_bytes);
}

bool cudaMotionPass1BeginMicrograph(
	CudaMotionPass1Context *ctx,
	int pc,
	int fc,
	bool force_host_movie,
	bool &out_use_vram_cache,
	int slot,
	int num_slots)
{
	out_use_vram_cache = false;
	if (ctx == NULL || pc <= 0 || fc <= 0 || fc != ctx->fc) return false;
	if (slot < 0 || slot > 1 || (num_slots != 1 && num_slots != 2)) return false;
	if (num_slots == 1 && slot != 0) return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->gpu_dev_id);
	if (!dev_guard.ok()) return false;

	ctx->slot_pc[slot] = pc;
	ctx->slot_fc[slot] = fc;

	if (pc > ctx->cap_pc)
	{
		if (ctx->d_raw_var != NULL) { cudaFree(ctx->d_raw_var); ctx->d_raw_var = NULL; }
		if (ctx->d_raw_pow != NULL) { cudaFree(ctx->d_raw_pow); ctx->d_raw_pow = NULL; }

		if (cudaMalloc(&ctx->d_raw_var, static_cast<size_t>(pc) * sizeof(double)) != cudaSuccess ||
		    cudaMalloc(&ctx->d_raw_pow, static_cast<size_t>(pc) * static_cast<size_t>(ctx->sh) * sizeof(double)) != cudaSuccess)
		{
			ctx->cap_pc = 0;
			return false;
		}
		ctx->cap_pc = pc;
	}

	if (pc > ctx->cap_alpha_slot[slot])
	{
		if (ctx->d_alpha_slot[slot] != NULL) { cudaFree(ctx->d_alpha_slot[slot]); ctx->d_alpha_slot[slot] = NULL; }
		if (cudaMalloc(&ctx->d_alpha_slot[slot], static_cast<size_t>(pc) * sizeof(double)) != cudaSuccess)
		{
			ctx->cap_alpha_slot[slot] = 0;
			return false;
		}
		ctx->cap_alpha_slot[slot] = pc;
	}

	if (cudaMemsetAsync(ctx->d_raw_var, 0, static_cast<size_t>(pc) * sizeof(double), ctx->stream) != cudaSuccess ||
	    cudaMemsetAsync(ctx->d_raw_pow, 0, static_cast<size_t>(pc) * static_cast<size_t>(ctx->sh) * sizeof(double), ctx->stream) != cudaSuccess)
		return false;

	const size_t need_movie_bytes = static_cast<size_t>(pc) * static_cast<size_t>(fc)
	                              * static_cast<size_t>(ctx->s) * static_cast<size_t>(ctx->sh)
	                              * sizeof(cufftDoubleComplex);
	const size_t total_elems = ctx->d_movie_cache_bytes / sizeof(cufftDoubleComplex);
	const size_t slot_elems = (num_slots == 2) ? (total_elems / 2) : total_elems;
	const size_t slot_budget_bytes = slot_elems * sizeof(cufftDoubleComplex);

	ctx->slot_vram_offset_elems[slot] = (num_slots == 2 && slot == 1) ? slot_elems : 0;
	ctx->slot_use_vram[slot] = (!force_host_movie && ctx->d_movie_cache != NULL && need_movie_bytes <= slot_budget_bytes);
	out_use_vram_cache = ctx->slot_use_vram[slot];
	return true;
}

float *cudaMotionPass1AcquirePatchBuf(CudaMotionPass1Context *ctx)
{
	if (ctx == NULL) return NULL;
	const int pslot = (ctx->async_mode >= 1) ? ctx->cur_patch_slot : 0;
	if (ctx->async_mode >= 1 && ctx->ev_patch_done[pslot] != NULL)
	{
		ScopedCudaDeviceGuard dev_guard(true, ctx->gpu_dev_id);
		if (!dev_guard.ok()) return NULL;
		if (cudaEventSynchronize(ctx->ev_patch_done[pslot]) != cudaSuccess)
			return NULL;
	}
	return ctx->h_patch_pin[pslot];
}

bool cudaMotionPass1Stage1aBatch(
	CudaMotionPass1Context *ctx,
	int f,
	int p0,
	int n_p,
	Complex *h_movie_raw_out,
	int slot)
{
	if (ctx == NULL || n_p <= 0 || n_p > ctx->batch_p || slot < 0 || slot > 1) return false;
	const bool use_vram = ctx->slot_use_vram[slot];
	if (!use_vram && h_movie_raw_out == NULL) return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const size_t sq_pix = static_cast<size_t>(ctx->sqMg) * static_cast<size_t>(ctx->sqMg);
	const size_t fft_sq_stride = static_cast<size_t>(ctx->sqMg) * static_cast<size_t>(ctx->sh_sq);
	const size_t n_pix = static_cast<size_t>(n_p) * sq_pix;
	const int pslot = (ctx->async_mode >= 1) ? ctx->cur_patch_slot : 0;
	const bool use_sub = (ctx->async_mode >= 1);

	if (cudaMemcpyAsync(ctx->d_patch_f32, ctx->h_patch_pin[pslot], n_pix * sizeof(float),
	                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		return false;

	if (ctx->async_mode >= 1 && ctx->ev_patch_done[pslot] != NULL)
	{
		if (cudaEventRecord(ctx->ev_patch_done[pslot], ctx->stream) != cudaSuccess)
			return false;
	}

	const int blk = 256;
	cufftDoubleComplex *out_dst = use_vram
		? (ctx->d_movie_cache + ctx->slot_vram_offset_elems[slot])
		: ctx->d_fraw_batch;

	if (ctx->fp32_mode >= 1)
	{
		cufftComplex *d_fft_f32 = reinterpret_cast<cufftComplex*>(ctx->d_fft_sq);
		if (!ctx->plan_r2c.execR2C(ctx->d_patch_f32, d_fft_f32, sq_pix, fft_sq_stride, n_p, use_sub))
			return false;
		k_stage1aCropNormAndStats<cufftComplex><<<n_p, 256, 0, ctx->stream>>>(
			d_fft_f32, out_dst, ctx->d_raw_var, ctx->d_raw_pow,
			n_p, p0, f, ctx->fc, ctx->sqMg, ctx->sh_sq, ctx->s, ctx->sh,
			use_vram ? 1 : 0);

		if (ctx->fp32_mode == 2)
		{
			static std::atomic<int> fp32_s1a_checks(0);
			if (fp32_s1a_checks.fetch_add(1, std::memory_order_relaxed) < 2)
			{
				const size_t cmp_elems = static_cast<size_t>(n_p) * fft_sq_stride;
				std::vector<cufftComplex> h_f32(cmp_elems);
				std::vector<cufftDoubleComplex> h_f64(cmp_elems);
				const int grd = static_cast<int>((n_pix + blk - 1) / blk);
				if (cudaMemcpyAsync(h_f32.data(), d_fft_f32, cmp_elems * sizeof(cufftComplex), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
				    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
					return false;
				k_floatToDouble<<<grd, blk, 0, ctx->stream>>>(ctx->d_patch_f32, ctx->d_real_sq, n_pix);
				if (!ctx->plan_d2z.execD2Z(ctx->d_real_sq, ctx->d_fft_sq, sq_pix, fft_sq_stride, n_p, false) ||
				    cudaMemcpyAsync(h_f64.data(), ctx->d_fft_sq, cmp_elems * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
				    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
					return false;
				std::vector<double> vf32(cmp_elems * 2), vf64(cmp_elems * 2);
				for (size_t i = 0; i < cmp_elems; i++)
				{
					vf32[2 * i] = h_f32[i].x; vf32[2 * i + 1] = h_f32[i].y;
					vf64[2 * i] = h_f64[i].x; vf64[2 * i + 1] = h_f64[i].y;
				}
				double r = 0.0, rms_rel = 0.0, max_rel = 0.0;
				computeParityStats(vf64.data(), vf32.data(), cmp_elems * 2, r, rms_rel, max_rel);
				if (!std::isfinite(r) || !std::isfinite(rms_rel) || r < 0.9999 || rms_rel > 1e-2)
					REPORT_ERROR("RELION_POLISH_GPU_FP32=2 self-check FAILED in Pass1 Stage1a: pearson_r="
						+ std::to_string(r) + " rms_rel=" + std::to_string(rms_rel));
				std::cout << " [RELION_POLISH_GPU_FP32=2] PASS Pass1 Stage1a (n_p=" << n_p
				          << ", pearson_r=" << r << ", rms_rel=" << rms_rel << ")" << std::endl;
			}
		}
	}
	else
	{
		const int grd = static_cast<int>((n_pix + blk - 1) / blk);
		k_floatToDouble<<<grd, blk, 0, ctx->stream>>>(ctx->d_patch_f32, ctx->d_real_sq, n_pix);

		if (!ctx->plan_d2z.execD2Z(ctx->d_real_sq, ctx->d_fft_sq, sq_pix, fft_sq_stride, n_p, use_sub))
			return false;

		if (ctx->async_mode == 2)
		{
			static std::atomic<int> async_s1a_checks(0);
			if ((n_p < ctx->batch_p && async_s1a_checks.fetch_add(1, std::memory_order_relaxed) < 2) ||
			    (f == 0 && p0 == 0 && async_s1a_checks.fetch_add(1, std::memory_order_relaxed) < 2))
			{
				const size_t cmp_elems = static_cast<size_t>(n_p) * fft_sq_stride;
				std::vector<cufftDoubleComplex> h_sub(cmp_elems), h_full(cmp_elems);
				if (cudaMemcpyAsync(h_sub.data(), ctx->d_fft_sq, cmp_elems * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
				    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
					return false;
				if (!ctx->plan_d2z.execD2Z(ctx->d_real_sq, ctx->d_fft_sq, sq_pix, fft_sq_stride, n_p, false) ||
				    cudaMemcpyAsync(h_full.data(), ctx->d_fft_sq, cmp_elems * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
				    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
					return false;
				double r = 0.0, rms_rel = 0.0, max_rel = 0.0;
				computeParityStats(reinterpret_cast<const double*>(h_full.data()),
				                   reinterpret_cast<const double*>(h_sub.data()),
				                   cmp_elems * 2, r, rms_rel, max_rel);
				if (!std::isfinite(max_rel) || max_rel > 1e-13)
					REPORT_ERROR("RELION_POLISH_GPU_ASYNC=2 self-check FAILED in Pass1 Stage1a: max_rel=" + std::to_string(max_rel));
				std::cout << " [RELION_POLISH_GPU_ASYNC=2] PASS Pass1 Stage1a (n_p=" << n_p
				          << "/" << ctx->batch_p << ", max_rel=" << max_rel << ")" << std::endl;
			}
		}

		k_stage1aCropNormAndStats<cufftDoubleComplex><<<n_p, 256, 0, ctx->stream>>>(
			ctx->d_fft_sq, out_dst, ctx->d_raw_var, ctx->d_raw_pow,
			n_p, p0, f, ctx->fc, ctx->sqMg, ctx->sh_sq, ctx->s, ctx->sh,
			use_vram ? 1 : 0);
	}

	if (!use_vram)
	{
		const size_t n2d = static_cast<size_t>(ctx->s) * static_cast<size_t>(ctx->sh);
		const size_t copy_bytes = static_cast<size_t>(n_p) * n2d * sizeof(cufftDoubleComplex);
		if (cudaMemcpyAsync(ctx->h_fraw_pin, ctx->d_fraw_batch, copy_bytes,
		                    cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess)
			return false;
		if (cudaStreamSynchronize(ctx->stream) != cudaSuccess)
			return false;

		for (int b = 0; b < n_p; b++)
		{
			const int p = p0 + b;
			Complex *dst_pf = h_movie_raw_out
				+ (static_cast<size_t>(p) * static_cast<size_t>(ctx->fc) + static_cast<size_t>(f)) * n2d;
			const cufftDoubleComplex *src_b = ctx->h_fraw_pin + static_cast<size_t>(b) * n2d;
			if (sizeof(Complex) == sizeof(cufftDoubleComplex))
			{
				std::memcpy(dst_pf, src_b, n2d * sizeof(cufftDoubleComplex));
			}
			else
			{
				for (size_t k = 0; k < n2d; k++)
				{
					dst_pf[k].real = static_cast<RFLOAT>(src_b[k].x);
					dst_pf[k].imag = static_cast<RFLOAT>(src_b[k].y);
				}
			}
		}
	}
	else if (ctx->async_mode == 0)
	{
		// Legacy sync so caller can safely refill h_patch_pin[0] for the next batch
		if (cudaStreamSynchronize(ctx->stream) != cudaSuccess)
			return false;
	}
	else
	{
		// Flip 2-slot pinned ring; AcquirePatchBuf() waits only on ev_patch_done[next_slot]
		ctx->cur_patch_slot ^= 1;
	}

	return (cudaGetLastError() == cudaSuccess);
}

bool cudaMotionPass1FinishStage1a(
	CudaMotionPass1Context *ctx,
	bool no_whitening,
	std::vector<double> *h_alpha_out,
	std::vector<double> *h_inv_norm_out,
	int slot)
{
	if (ctx == NULL || slot < 0 || slot > 1 || ctx->slot_pc[slot] <= 0 || ctx->slot_fc[slot] <= 0) return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const int pc = ctx->slot_pc[slot];
	const int fc = ctx->slot_fc[slot];
	const int s = ctx->s;
	const int sh = ctx->sh;

	ctx->h_raw_var.resize(pc);
	ctx->h_raw_pow.resize(static_cast<size_t>(pc) * static_cast<size_t>(sh));

	if (cudaMemcpyAsync(ctx->h_raw_var.data(), ctx->d_raw_var,
	                    static_cast<size_t>(pc) * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
	    cudaMemcpyAsync(ctx->h_raw_pow.data(), ctx->d_raw_pow,
	                    static_cast<size_t>(pc) * static_cast<size_t>(sh) * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
	    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
		return false;

	// Exact algebraic parity with loadMovie() + StackHelper::powerSpectrum() + MotionHelper::noiseNormalize()
	const double cnt = static_cast<double>(fc) * (static_cast<double>(s) * static_cast<double>(2 * sh - 1) - 1.0);
	std::vector<double> alpha(pc, 0.0);
	for (int p = 0; p < pc; p++)
	{
		const double scale2 = (cnt > 0.0) ? (ctx->h_raw_var[p] / cnt) : 0.0;
		const double denom = static_cast<double>(s) * std::sqrt(scale2 / static_cast<double>(fc));
		alpha[p] = (denom > 0.0) ? (1.0 / denom) : 0.0;
	}

	const double area = 0.25 * PI * static_cast<double>(2 * sh - 1) * static_cast<double>(s);
	std::vector<double> inv_norm(sh, 1.0);
	if (!no_whitening)
	{
		for (int r = 0; r < sh; r++)
		{
			double sum_r = 0.0;
			for (int p = 0; p < pc; p++)
			{
				const double a2 = alpha[p] * alpha[p];
				sum_r += a2 * ctx->h_raw_pow[static_cast<size_t>(p) * static_cast<size_t>(sh) + static_cast<size_t>(r)];
			}
			const double denom_w = static_cast<double>(pc) * static_cast<double>(fc) * static_cast<double>(ctx->h_wgh1[r]);
			const double sigma2_r = (denom_w > 0.0) ? (sum_r / denom_w) : 0.0;
			const double s_area = sigma2_r * area;
			inv_norm[r] = (s_area > 0.0) ? (1.0 / std::sqrt(s_area)) : 0.0;
		}
	}

	if (cudaMemcpyAsync(ctx->d_alpha_slot[slot], alpha.data(), static_cast<size_t>(pc) * sizeof(double),
	                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
	    cudaMemcpyAsync(ctx->d_inv_norm_slot[slot], inv_norm.data(), static_cast<size_t>(sh) * sizeof(double),
	                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
	    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
		return false;

	if (h_alpha_out != NULL) *h_alpha_out = std::move(alpha);
	if (h_inv_norm_out != NULL) *h_inv_norm_out = std::move(inv_norm);
	return true;
}

bool cudaMotionPass1SetDamageWeights(
	CudaMotionPass1Context *ctx,
	int og_key,
	const double *h_dmg_weights,
	int fc)
{
	if (ctx == NULL || h_dmg_weights == NULL || fc != ctx->fc) return false;
	if (og_key >= 0 && og_key == ctx->last_dmg_og) return true;

	ScopedCudaDeviceGuard dev_guard(true, ctx->gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const size_t nbytes = static_cast<size_t>(fc) * static_cast<size_t>(ctx->s) * static_cast<size_t>(ctx->sh) * sizeof(double);
	if (cudaMemcpyAsync(ctx->d_dmg, h_dmg_weights, nbytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
	    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
		return false;

	ctx->last_dmg_og = og_key;
	return true;
}

bool cudaMotionPass1RunStage1b(
	CudaMotionPass1Context *ctx,
	const CudaMotionParticleParams *h_params_own,
	bool no_whitening,
	const Complex *h_movie_raw,
	RFLOAT * const *h_cc_out_ptrs,
	int crop_dim,
	const int *h_crop_origins_xy,
	int slot)
{
	if (ctx == NULL || h_params_own == NULL || h_cc_out_ptrs == NULL || slot < 0 || slot > 1) return false;
	const bool use_vram = ctx->slot_use_vram[slot];
	if (!use_vram && h_movie_raw == NULL) return false;

	const bool do_crop = (crop_dim > 0 && crop_dim < ctx->s2);
	if (do_crop && h_crop_origins_xy == NULL) return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const int pc = ctx->slot_pc[slot];
	const int fc = ctx->slot_fc[slot];
	const int s = ctx->s;
	const int sh = ctx->sh;
	const int s2 = ctx->s2;
	const int sh2 = ctx->sh2;
	const size_t n2d = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t n_c2 = static_cast<size_t>(s2) * static_cast<size_t>(sh2);
	const size_t n_r2 = static_cast<size_t>(s2) * static_cast<size_t>(s2);
	const size_t n_out = do_crop
		? (static_cast<size_t>(crop_dim) * static_cast<size_t>(crop_dim))
		: n_r2;
	const double s_sq = static_cast<double>(s) * static_cast<double>(s);

	const int blk = 256;
	const int grd_pred_x = static_cast<int>((n2d + blk - 1) / blk);
	const int grd_cc_x   = static_cast<int>((n_c2 + blk - 1) / blk);
	const int grd_crop_x = do_crop ? static_cast<int>((n_out + blk - 1) / blk) : 0;

	const cufftDoubleComplex *slot_cache = ctx->d_movie_cache + ctx->slot_vram_offset_elems[slot];
	const double *slot_alpha = ctx->d_alpha_slot[slot];
	const double *slot_inv_norm = ctx->d_inv_norm_slot[slot];

	for (int p0 = 0; p0 < pc; p0 += ctx->batch_p)
	{
		const int n_p = std::min(ctx->batch_p, pc - p0);
		std::memcpy(ctx->h_params_pin, h_params_own + p0, static_cast<size_t>(n_p) * sizeof(CudaMotionParticleParams));
		if (cudaMemcpyAsync(ctx->d_params, ctx->h_params_pin,
		                    static_cast<size_t>(n_p) * sizeof(CudaMotionParticleParams),
		                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
			return false;

		// Compute Own 3D slice + shift + CTF + phaseCorr + MTF ONCE per particle batch
		k_project3DSliceMotionFP64<<<dim3(grd_pred_x, n_p), blk, 0, ctx->stream>>>(
			ctx->d_proj0, ctx->d_proj1, ctx->d_params,
			ctx->d_gamma_ptrs, ctx->d_phase_ptrs, ctx->d_mtf_ptrs,
			ctx->d_og_has_mag, ctx->d_og_mag, ctx->d_pred,
			n_p, s, sh,
			ctx->vol_xdim, ctx->vol_ydim, ctx->vol_zdim,
			ctx->vol_start_y, ctx->vol_start_z, ctx->r_max_ref_2);

		const bool use_sub = (ctx->async_mode >= 1);
		const bool use_dbl_cc = (ctx->async_mode >= 1 && use_vram && fc > 1);
		bool has_prev = false;
		int prev_slot = 0;
		int prev_f = 0;

		auto drainFrameCC = [&](int cslot, int f_idx) -> bool
		{
			if (cudaEventSynchronize(ctx->ev_cc_done[cslot]) != cudaSuccess)
				return false;
			for (int b = 0; b < n_p; b++)
			{
				const int p = p0 + b;
				RFLOAT *dst = h_cc_out_ptrs[static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f_idx)];
				const double *src = ctx->h_cc_pin[cslot] + static_cast<size_t>(b) * n_out;
				if (sizeof(RFLOAT) == sizeof(double))
				{
					std::memcpy(dst, src, n_out * sizeof(double));
				}
				else
				{
					for (size_t k = 0; k < n_out; k++) dst[k] = static_cast<RFLOAT>(src[k]);
				}
			}
			return true;
		};

		for (int f = 0; f < fc; f++)
		{
			const int cslot = use_dbl_cc ? (f & 1) : 0;
			if (use_dbl_cc && f >= 2)
			{
				// Ensure previous use of h_cc_pin[cslot] & h_origins_pin[cslot] has finished
				if (cudaEventSynchronize(ctx->ev_cc_done[cslot]) != cudaSuccess)
					return false;
			}

			const cufftDoubleComplex *fraw_src = slot_cache;
			if (!use_vram)
			{
				for (int b = 0; b < n_p; b++)
				{
					const int p = p0 + b;
					const Complex *src_pf = h_movie_raw
						+ (static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f)) * n2d;
					cufftDoubleComplex *dst_b = ctx->h_fraw_pin + static_cast<size_t>(b) * n2d;
					if (sizeof(Complex) == sizeof(cufftDoubleComplex))
					{
						std::memcpy(dst_b, src_pf, n2d * sizeof(cufftDoubleComplex));
					}
					else
					{
						for (size_t k = 0; k < n2d; k++) { dst_b[k].x = src_pf[k].real; dst_b[k].y = src_pf[k].imag; }
					}
				}
				if (cudaMemcpyAsync(ctx->d_fraw_batch, ctx->h_fraw_pin,
				                    static_cast<size_t>(n_p) * n2d * sizeof(cufftDoubleComplex),
				                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
					return false;
				fraw_src = ctx->d_fraw_batch;
			}

			const double *d_dmg_f = ctx->d_dmg + static_cast<size_t>(f) * n2d;

			if (ctx->fp32_mode >= 1)
			{
				cufftComplex *d_cc_in_f32 = reinterpret_cast<cufftComplex*>(ctx->d_cc_in);
				float *d_cc_out_f32 = reinterpret_cast<float*>(ctx->d_cc_out);
				k_stage1bBuildCCInput<cufftComplex><<<dim3(grd_cc_x, n_p), blk, 0, ctx->stream>>>(
					fraw_src, ctx->d_pred, d_dmg_f, slot_alpha, slot_inv_norm, d_cc_in_f32,
					n_p, p0, f, fc, s, sh, s2, sh2,
					no_whitening ? 1 : 0, use_vram ? 1 : 0);

				if (!ctx->plan_c2r.execC2R(d_cc_in_f32, d_cc_out_f32, n_c2, n_r2, n_p, use_sub))
					return false;

				if (do_crop)
				{
					for (int b = 0; b < n_p; b++)
					{
						const int p = p0 + b;
						const size_t pf = static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f);
						ctx->h_origins_pin[cslot][b * 2]     = h_crop_origins_xy[pf * 2];
						ctx->h_origins_pin[cslot][b * 2 + 1] = h_crop_origins_xy[pf * 2 + 1];
					}
					if (cudaMemcpyAsync(ctx->d_origins_xy, ctx->h_origins_pin[cslot],
					                    static_cast<size_t>(n_p) * 2 * sizeof(int),
					                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
						return false;

					double *d_cc_crop = reinterpret_cast<double*>(ctx->d_cc_in);
					k_stage1bScaleAndCropCC<float><<<dim3(grd_crop_x, n_p), blk, 0, ctx->stream>>>(
						d_cc_out_f32, ctx->d_origins_xy, d_cc_crop, n_p, s2, crop_dim, s_sq);

					const size_t total_crop = static_cast<size_t>(n_p) * n_out;
					if (cudaMemcpyAsync(ctx->h_cc_pin[cslot], d_cc_crop, total_crop * sizeof(double),
					                    cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess)
						return false;
				}
				else
				{
					const size_t total_r2 = static_cast<size_t>(n_p) * n_r2;
					const int grd_sc = static_cast<int>((total_r2 + blk - 1) / blk);
					// Reuse dead d_cc_in (size batch_p * s2 * sh2 * 16 > batch_p * s2 * s2 * 8)
					double *d_cc_full_f64 = reinterpret_cast<double*>(ctx->d_cc_in);
					k_scaleFloatToDouble<<<grd_sc, blk, 0, ctx->stream>>>(d_cc_out_f32, d_cc_full_f64, s_sq, total_r2);

					if (cudaMemcpyAsync(ctx->h_cc_pin[cslot], d_cc_full_f64, total_r2 * sizeof(double),
					                    cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess)
						return false;
				}
			}
			else
			{
				k_stage1bBuildCCInput<cufftDoubleComplex><<<dim3(grd_cc_x, n_p), blk, 0, ctx->stream>>>(
					fraw_src, ctx->d_pred, d_dmg_f, slot_alpha, slot_inv_norm, ctx->d_cc_in,
					n_p, p0, f, fc, s, sh, s2, sh2,
					no_whitening ? 1 : 0, use_vram ? 1 : 0);

				if (!ctx->plan_z2d.execZ2D(ctx->d_cc_in, ctx->d_cc_out, n_c2, n_r2, n_p, use_sub))
					return false;

				if (do_crop)
				{
					for (int b = 0; b < n_p; b++)
					{
						const int p = p0 + b;
						const size_t pf = static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f);
						ctx->h_origins_pin[cslot][b * 2]     = h_crop_origins_xy[pf * 2];
						ctx->h_origins_pin[cslot][b * 2 + 1] = h_crop_origins_xy[pf * 2 + 1];
					}
					if (cudaMemcpyAsync(ctx->d_origins_xy, ctx->h_origins_pin[cslot],
					                    static_cast<size_t>(n_p) * 2 * sizeof(int),
					                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
						return false;

					// Reuse dead d_cc_in buffer (size n_p * s2 * sh2 * 16 > n_p * crop_dim^2 * 8)
					double *d_cc_crop = reinterpret_cast<double*>(ctx->d_cc_in);
					k_stage1bScaleAndCropCC<double><<<dim3(grd_crop_x, n_p), blk, 0, ctx->stream>>>(
						ctx->d_cc_out, ctx->d_origins_xy, d_cc_crop, n_p, s2, crop_dim, s_sq);

					const size_t total_crop = static_cast<size_t>(n_p) * n_out;
					if (cudaMemcpyAsync(ctx->h_cc_pin[cslot], d_cc_crop, total_crop * sizeof(double),
					                    cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess)
						return false;
				}
				else
				{
					const size_t total_r2 = static_cast<size_t>(n_p) * n_r2;
					const int grd_sc = static_cast<int>((total_r2 + blk - 1) / blk);
					k_scaleDouble<<<grd_sc, blk, 0, ctx->stream>>>(ctx->d_cc_out, s_sq, total_r2);

					if (cudaMemcpyAsync(ctx->h_cc_pin[cslot], ctx->d_cc_out, total_r2 * sizeof(double),
					                    cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess)
						return false;
				}
			}

			if (use_dbl_cc)
			{
				if (cudaEventRecord(ctx->ev_cc_done[cslot], ctx->stream) != cudaSuccess)
					return false;

				if (has_prev)
				{
					if (!drainFrameCC(prev_slot, prev_f))
						return false;
				}
				has_prev = true;
				prev_slot = cslot;
				prev_f = f;
			}
			else
			{
				if (cudaStreamSynchronize(ctx->stream) != cudaSuccess)
					return false;
				for (int b = 0; b < n_p; b++)
				{
					const int p = p0 + b;
					RFLOAT *dst = h_cc_out_ptrs[static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f)];
					const double *src = ctx->h_cc_pin[0] + static_cast<size_t>(b) * n_out;
					if (sizeof(RFLOAT) == sizeof(double))
					{
						std::memcpy(dst, src, n_out * sizeof(double));
					}
					else
					{
						for (size_t k = 0; k < n_out; k++) dst[k] = static_cast<RFLOAT>(src[k]);
					}
				}
			}

			// Optional live self-check on frame 0 (RELION_POLISH_GPU_FP32=2 or RELION_POLISH_GPU_ASYNC=2)
			if (f == 0 && (ctx->fp32_mode == 2 || (ctx->async_mode == 2 && ctx->fp32_mode == 0)))
			{
				static std::atomic<int> s1b_full_checks(0);
				static std::atomic<int> s1b_tail_checks(0);
				const bool do_check = (n_p < ctx->batch_p)
					? (s1b_tail_checks.fetch_add(1, std::memory_order_relaxed) < 2)
					: (s1b_full_checks.fetch_add(1, std::memory_order_relaxed) < 1);
				if (do_check)
				{
					if (use_dbl_cc && has_prev)
					{
						if (!drainFrameCC(prev_slot, prev_f)) return false;
						has_prev = false;
					}
					const size_t total_out = static_cast<size_t>(n_p) * n_out;
					std::vector<double> test_cc(total_out);
					std::memcpy(test_cc.data(), ctx->h_cc_pin[cslot], total_out * sizeof(double));

					k_stage1bBuildCCInput<cufftDoubleComplex><<<dim3(grd_cc_x, n_p), blk, 0, ctx->stream>>>(
						fraw_src, ctx->d_pred, d_dmg_f, slot_alpha, slot_inv_norm, ctx->d_cc_in,
						n_p, p0, f, fc, s, sh, s2, sh2,
						no_whitening ? 1 : 0, use_vram ? 1 : 0);
					if (!ctx->plan_z2d.execZ2D(ctx->d_cc_in, ctx->d_cc_out, n_c2, n_r2, n_p, false))
						return false;
					std::vector<double> ref_cc(total_out);
					if (do_crop)
					{
						double *d_cc_crop = reinterpret_cast<double*>(ctx->d_cc_in);
						k_stage1bScaleAndCropCC<double><<<dim3(grd_crop_x, n_p), blk, 0, ctx->stream>>>(
							ctx->d_cc_out, ctx->d_origins_xy, d_cc_crop, n_p, s2, crop_dim, s_sq);
						if (cudaMemcpyAsync(ref_cc.data(), d_cc_crop, total_out * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
						    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
							return false;
					}
					else
					{
						const int grd_sc = static_cast<int>((total_out + blk - 1) / blk);
						k_scaleDouble<<<grd_sc, blk, 0, ctx->stream>>>(ctx->d_cc_out, s_sq, total_out);
						if (cudaMemcpyAsync(ref_cc.data(), ctx->d_cc_out, total_out * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
						    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
							return false;
					}
					double r = 0.0, rms_rel = 0.0, max_rel = 0.0;
					computeParityStats(ref_cc.data(), test_cc.data(), total_out, r, rms_rel, max_rel);
					if (ctx->fp32_mode == 2)
					{
						if (!std::isfinite(r) || !std::isfinite(rms_rel) || r < 0.9999 || rms_rel > 1e-2)
							REPORT_ERROR("RELION_POLISH_GPU_FP32=2 self-check FAILED in Pass1 Stage1b: pearson_r="
								+ std::to_string(r) + " rms_rel=" + std::to_string(rms_rel));
						std::cout << " [RELION_POLISH_GPU_FP32=2] PASS Pass1 Stage1b (n_p=" << n_p
						          << ", pearson_r=" << r << ", rms_rel=" << rms_rel << ")" << std::endl;
					}
					else
					{
						if (!std::isfinite(max_rel) || max_rel > 1e-13)
							REPORT_ERROR("RELION_POLISH_GPU_ASYNC=2 self-check FAILED in Pass1 Stage1b: max_rel=" + std::to_string(max_rel));
						std::cout << " [RELION_POLISH_GPU_ASYNC=2] PASS Pass1 Stage1b (n_p=" << n_p
						          << "/" << ctx->batch_p << ", max_rel=" << max_rel << ")" << std::endl;
					}
				}
			}
		}

		if (use_dbl_cc && has_prev)
		{
			if (!drainFrameCC(prev_slot, prev_f))
				return false;
		}
	}

	return (cudaGetLastError() == cudaSuccess);
}

bool cudaMotionPass1RunStage1d(
	CudaMotionPass1Context *ctx,
	const CudaMotionParticleParams *h_params_opp,
	const double *h_tracks_xy,
	double scale_fcc,
	int sh_ref,
	bool no_whitening,
	const Complex *h_movie_raw,
	double *h_fcc_cc,
	double *h_fcc_w0,
	double *h_fcc_w1,
	int slot)
{
	if (ctx == NULL || h_params_opp == NULL || h_tracks_xy == NULL ||
	    h_fcc_cc == NULL || h_fcc_w0 == NULL || h_fcc_w1 == NULL || sh_ref <= 0 ||
	    slot < 0 || slot > 1)
		return false;
	const bool use_vram = ctx->slot_use_vram[slot];
	if (!use_vram && h_movie_raw == NULL) return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const int pc = ctx->slot_pc[slot];
	const int fc = ctx->slot_fc[slot];
	const int s = ctx->s;
	const int sh = ctx->sh;
	const size_t n2d = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t tracks_doubles = static_cast<size_t>(pc) * static_cast<size_t>(fc) * 2;
	const size_t fcc_elems = static_cast<size_t>(fc) * static_cast<size_t>(sh_ref);

	const cufftDoubleComplex *slot_cache = ctx->d_movie_cache + ctx->slot_vram_offset_elems[slot];
	const double *slot_alpha = ctx->d_alpha_slot[slot];
	const double *slot_inv_norm = ctx->d_inv_norm_slot[slot];

	if (tracks_doubles > ctx->cap_tracks_doubles)
	{
		if (ctx->d_tracks_xy != NULL) { cudaFree(ctx->d_tracks_xy); ctx->d_tracks_xy = NULL; }
		if (cudaMalloc(&ctx->d_tracks_xy, tracks_doubles * sizeof(double)) != cudaSuccess)
		{
			ctx->cap_tracks_doubles = 0;
			return false;
		}
		ctx->cap_tracks_doubles = tracks_doubles;
	}

	if (fcc_elems > ctx->cap_fcc_elems)
	{
		if (ctx->d_fcc_cc != NULL) { cudaFree(ctx->d_fcc_cc); ctx->d_fcc_cc = NULL; }
		if (ctx->d_fcc_w0 != NULL) { cudaFree(ctx->d_fcc_w0); ctx->d_fcc_w0 = NULL; }
		if (ctx->d_fcc_w1 != NULL) { cudaFree(ctx->d_fcc_w1); ctx->d_fcc_w1 = NULL; }
		if (cudaMalloc(&ctx->d_fcc_cc, fcc_elems * sizeof(double)) != cudaSuccess ||
		    cudaMalloc(&ctx->d_fcc_w0, fcc_elems * sizeof(double)) != cudaSuccess ||
		    cudaMalloc(&ctx->d_fcc_w1, fcc_elems * sizeof(double)) != cudaSuccess)
		{
			ctx->cap_fcc_elems = 0;
			return false;
		}
		ctx->cap_fcc_elems = fcc_elems;
	}

	if (cudaMemcpyAsync(ctx->d_tracks_xy, h_tracks_xy, tracks_doubles * sizeof(double),
	                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
	    cudaMemsetAsync(ctx->d_fcc_cc, 0, fcc_elems * sizeof(double), ctx->stream) != cudaSuccess ||
	    cudaMemsetAsync(ctx->d_fcc_w0, 0, fcc_elems * sizeof(double), ctx->stream) != cudaSuccess ||
	    cudaMemsetAsync(ctx->d_fcc_w1, 0, fcc_elems * sizeof(double), ctx->stream) != cudaSuccess)
		return false;

	const int blk = 256;
	const int grd_pred_x = static_cast<int>((n2d + blk - 1) / blk);

	for (int p0 = 0; p0 < pc; p0 += ctx->batch_p)
	{
		const int n_p = std::min(ctx->batch_p, pc - p0);
		std::memcpy(ctx->h_params_pin, h_params_opp + p0, static_cast<size_t>(n_p) * sizeof(CudaMotionParticleParams));
		if (cudaMemcpyAsync(ctx->d_params, ctx->h_params_pin,
		                    static_cast<size_t>(n_p) * sizeof(CudaMotionParticleParams),
		                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
			return false;

		// Opposite 3D slice + shift + CTF + phaseCorr + MTF (UNWHITENED)
		k_project3DSliceMotionFP64<<<dim3(grd_pred_x, n_p), blk, 0, ctx->stream>>>(
			ctx->d_proj0, ctx->d_proj1, ctx->d_params,
			ctx->d_gamma_ptrs, ctx->d_phase_ptrs, ctx->d_mtf_ptrs,
			ctx->d_og_has_mag, ctx->d_og_mag, ctx->d_pred,
			n_p, s, sh,
			ctx->vol_xdim, ctx->vol_ydim, ctx->vol_zdim,
			ctx->vol_start_y, ctx->vol_start_z, ctx->r_max_ref_2);

		if (use_vram)
		{
			k_stage1dAccumFccFP64<<<dim3(n_p, fc), blk, 0, ctx->stream>>>(
				slot_cache, ctx->d_pred, slot_alpha, slot_inv_norm, ctx->d_tracks_xy,
				ctx->d_fcc_cc, ctx->d_fcc_w0, ctx->d_fcc_w1,
				n_p, p0, 0, fc, fc, s, sh, sh_ref, scale_fcc,
				no_whitening ? 1 : 0, 1);
		}
		else
		{
			for (int f = 0; f < fc; f++)
			{
				for (int b = 0; b < n_p; b++)
				{
					const int p = p0 + b;
					const Complex *src_pf = h_movie_raw
						+ (static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f)) * n2d;
					cufftDoubleComplex *dst_b = ctx->h_fraw_pin + static_cast<size_t>(b) * n2d;
					if (sizeof(Complex) == sizeof(cufftDoubleComplex))
					{
						std::memcpy(dst_b, src_pf, n2d * sizeof(cufftDoubleComplex));
					}
					else
					{
						for (size_t k = 0; k < n2d; k++) { dst_b[k].x = src_pf[k].real; dst_b[k].y = src_pf[k].imag; }
					}
				}
				if (cudaMemcpyAsync(ctx->d_fraw_batch, ctx->h_fraw_pin,
				                    static_cast<size_t>(n_p) * n2d * sizeof(cufftDoubleComplex),
				                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
					return false;

				k_stage1dAccumFccFP64<<<dim3(n_p, 1), blk, 0, ctx->stream>>>(
					ctx->d_fraw_batch, ctx->d_pred, slot_alpha, slot_inv_norm, ctx->d_tracks_xy,
					ctx->d_fcc_cc, ctx->d_fcc_w0, ctx->d_fcc_w1,
					n_p, p0, f, 1, fc, s, sh, sh_ref, scale_fcc,
					no_whitening ? 1 : 0, 0);

				if (cudaStreamSynchronize(ctx->stream) != cudaSuccess)
					return false;
			}
		}
	}

	if (cudaMemcpyAsync(h_fcc_cc, ctx->d_fcc_cc, fcc_elems * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
	    cudaMemcpyAsync(h_fcc_w0, ctx->d_fcc_w0, fcc_elems * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
	    cudaMemcpyAsync(h_fcc_w1, ctx->d_fcc_w1, fcc_elems * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
	    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
		return false;

	return (cudaGetLastError() == cudaSuccess);
}

// =========================================================================
// Pass 2 (FrameRecombiner) Context & API Implementation
// =========================================================================

struct CudaMotionPass2Context
{
	int gpu_dev_id = -1;
	size_t min_free_bytes = 0;
	int sqMg = 0, sh_sq = 0;
	int s_out = 0, sh_out = 0;
	int out_size = 0;
	int fc = 0;
	int batch_p = 0;
	int max_pc = 0;
	int cur_pc = 0;
	int num_optics = 0;
	int async_mode = 1;
	int fp32_mode = 0;

	cudaStream_t stream = NULL;
	SubBatchedCufftPlan plan_d2z;
	SubBatchedCufftPlan plan_z2d;
	SubBatchedCufftPlan plan_r2c;
	void *d_work = NULL;

	// Optics tables for optional --ctf_multiply
	std::vector<double*> d_gamma_alloc;
	double **d_gamma_ptrs = NULL;
	int *d_og_has_mag = NULL;
	double *d_og_mag = NULL;

	// Cached freqWeights [fc * s_out * sh_out]
	double *d_fw = NULL;
	int last_fw_og = -999999;

	// Accumulator d_sumStack [max_pc * s_out * sh_out]
	cufftDoubleComplex *d_sumStack = NULL;

	// Bounded batch scratch (2-slot pinned ring for async H2D overlap)
	float *h_patch_pin[2] = { NULL, NULL };
	double *h_shifts_pin[2] = { NULL, NULL };
	cudaEvent_t ev_patch_done[2] = { NULL, NULL };
	int cur_patch_slot = 0;
	float *d_patch_f32 = NULL;
	double *d_real_sq = NULL;
	cufftDoubleComplex *d_fft_sq = NULL;
	double *d_shifts = NULL;

	cufftDoubleComplex *d_fin_cpx = NULL;
	double *d_fin_real = NULL;
	double *d_inv_norm_batch = NULL;
	CudaMotionPass2CtfParams *h_ctf_pin = NULL;
	CudaMotionPass2CtfParams *d_ctf_params = NULL;
	unsigned char *d_out_bytes = NULL;
	unsigned char *h_out_pin = NULL;
	CudaMotionSliceStats *d_stats = NULL;
	CudaMotionSliceStats *h_stats_pin = NULL;
};

void cudaMotionPass2Destroy(CudaMotionPass2Context *ctx)
{
	if (ctx == NULL) return;
	ScopedCudaDeviceGuard dev_guard(true, ctx->gpu_dev_id);

	if (ctx->stream != NULL)
		cudaStreamSynchronize(ctx->stream);

	ctx->plan_d2z.destroy();
	ctx->plan_z2d.destroy();
	ctx->plan_r2c.destroy();
	if (ctx->d_work != NULL) cudaFree(ctx->d_work);

	for (auto *p : ctx->d_gamma_alloc) if (p != NULL) cudaFree(p);
	if (ctx->d_gamma_ptrs != NULL) cudaFree(ctx->d_gamma_ptrs);
	if (ctx->d_og_has_mag != NULL) cudaFree(ctx->d_og_has_mag);
	if (ctx->d_og_mag != NULL)     cudaFree(ctx->d_og_mag);

	if (ctx->d_fw != NULL)       cudaFree(ctx->d_fw);
	if (ctx->d_sumStack != NULL) cudaFree(ctx->d_sumStack);

	for (int sl = 0; sl < 2; sl++)
	{
		if (ctx->ev_patch_done[sl] != NULL) cudaEventDestroy(ctx->ev_patch_done[sl]);
		if (ctx->h_patch_pin[sl] != NULL)   cudaFreeHost(ctx->h_patch_pin[sl]);
		if (ctx->h_shifts_pin[sl] != NULL)  cudaFreeHost(ctx->h_shifts_pin[sl]);
	}
	if (ctx->d_patch_f32 != NULL)      cudaFree(ctx->d_patch_f32);
	if (ctx->d_real_sq != NULL)        cudaFree(ctx->d_real_sq);
	if (ctx->d_fft_sq != NULL)         cudaFree(ctx->d_fft_sq);
	if (ctx->d_shifts != NULL)         cudaFree(ctx->d_shifts);
	if (ctx->d_fin_cpx != NULL)        cudaFree(ctx->d_fin_cpx);
	if (ctx->d_fin_real != NULL)       cudaFree(ctx->d_fin_real);
	if (ctx->d_inv_norm_batch != NULL) cudaFree(ctx->d_inv_norm_batch);
	if (ctx->h_ctf_pin != NULL)        cudaFreeHost(ctx->h_ctf_pin);
	if (ctx->d_ctf_params != NULL)     cudaFree(ctx->d_ctf_params);
	if (ctx->d_out_bytes != NULL)      cudaFree(ctx->d_out_bytes);
	if (ctx->h_out_pin != NULL)        cudaFreeHost(ctx->h_out_pin);
	if (ctx->d_stats != NULL)          cudaFree(ctx->d_stats);
	if (ctx->h_stats_pin != NULL)      cudaFreeHost(ctx->h_stats_pin);

	if (ctx->stream != NULL) cudaStreamDestroy(ctx->stream);

	delete ctx;
}

CudaMotionPass2Context *cudaMotionPass2Create(
	const CudaMotionPass2Config &cfg,
	const CudaMotionOpticsHost *optics,
	int num_optics,
	int &out_batch_p,
	int &out_max_pc,
	std::string &fail_reason)
{
	out_batch_p = 0;
	out_max_pc = 0;
	fail_reason.clear();

	if (cfg.sqMg <= 0 || cfg.s_out <= 0 || (cfg.s_out % 2) != 0 ||
	    cfg.out_size <= 0 || cfg.out_size > cfg.s_out || cfg.fc <= 0 ||
	    num_optics <= 0 || optics == NULL)
	{
		fail_reason = "invalid Pass 2 GPU config parameters";
		return NULL;
	}

	ScopedCudaDeviceGuard dev_guard(true, cfg.gpu_dev_id);
	if (!dev_guard.ok())
	{
		fail_reason = "failed to select CUDA device";
		return NULL;
	}

	// Hold per-physical-GPU semaphore ONLY inside Create()
	CudaDeviceSemGuard sem;
	sem.lock(cfg.gpu_dev_id, kMotionSemMagic);

	size_t free_b = 0, total_b = 0;
	if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
	{
		fail_reason = "cudaMemGetInfo failed";
		return NULL;
	}

	const int sqMg = cfg.sqMg;
	const int sh_sq = sqMg / 2 + 1;
	const int s_out = cfg.s_out;
	const int sh_out = s_out / 2 + 1;
	const int out_size = cfg.out_size;
	const size_t n2d = static_cast<size_t>(s_out) * static_cast<size_t>(sh_out);
	const size_t fw_bytes = static_cast<size_t>(cfg.fc) * n2d * sizeof(double);

	size_t optics_bytes = static_cast<size_t>(num_optics) * (sizeof(void*) + sizeof(int) + 4 * sizeof(double));
	for (int og = 0; og < num_optics; og++)
	{
		if (optics[og].gamma_offset != NULL) optics_bytes += n2d * sizeof(double);
	}

	const size_t per_p_scratch =
		static_cast<size_t>(sqMg) * static_cast<size_t>(sqMg) * (sizeof(float) + sizeof(double))
		+ static_cast<size_t>(sqMg) * static_cast<size_t>(sh_sq) * sizeof(cufftDoubleComplex)
		+ n2d * sizeof(cufftDoubleComplex)
		+ static_cast<size_t>(s_out) * static_cast<size_t>(s_out) * sizeof(double)
		+ static_cast<size_t>(out_size) * static_cast<size_t>(out_size) * 4;

	const size_t safety_margin = cfg.min_free_bytes + (512ULL << 20);
	const size_t fixed_bytes = fw_bytes + optics_bytes + (32ULL << 20);
	if (free_b <= safety_margin + fixed_bytes + per_p_scratch * 4)
	{
		fail_reason = "insufficient VRAM for Pass 2 FrameRecombiner";
		return NULL;
	}

	const size_t avail_budget = std::min<size_t>(1536ULL << 20, free_b - safety_margin - fixed_bytes);
	const size_t scratch_cap = avail_budget / 2;
	const int candidates[] = { 64, 32, 16, 8, 4, 2, 1 };
	int chosen_bp = 1;
	for (int bp : candidates)
	{
		if (static_cast<size_t>(bp) * per_p_scratch * 2 <= scratch_cap)
		{
			chosen_bp = bp;
			break;
		}
	}

	CudaMotionPass2Context *ctx = new CudaMotionPass2Context();
	ctx->gpu_dev_id = cfg.gpu_dev_id;
	ctx->min_free_bytes = cfg.min_free_bytes;
	ctx->sqMg = sqMg; ctx->sh_sq = sh_sq;
	ctx->s_out = s_out; ctx->sh_out = sh_out;
	ctx->out_size = out_size;
	ctx->fc = cfg.fc;
	ctx->batch_p = chosen_bp;
	ctx->num_optics = num_optics;

	auto failClean = [&](const std::string &msg) -> CudaMotionPass2Context* {
		fail_reason = msg;
		cudaMotionPass2Destroy(ctx);
		return NULL;
	};

	if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess)
		return failClean("cudaStreamCreateWithFlags failed");

	ctx->async_mode = getPolishGpuAsyncMode();
	ctx->fp32_mode = getPolishGpuFp32Mode();
	const bool create_subs = (ctx->async_mode >= 1);

	size_t ws_max = 4096ULL;
	bool plans_fit = false;
	for (int bp_try = chosen_bp; bp_try >= 1; bp_try = (bp_try > 1) ? (bp_try / 2) : 0)
	{
		ws_max = 4096ULL;
		ctx->plan_d2z.destroy();
		ctx->plan_z2d.destroy();
		ctx->plan_r2c.destroy();
		bool ok_p = ctx->plan_d2z.create(sqMg, sqMg, sqMg, sh_sq, CUFFT_D2Z, bp_try, create_subs, ws_max) &&
		            ctx->plan_z2d.create(s_out, s_out, sh_out, s_out, CUFFT_Z2D, bp_try, create_subs, ws_max);
		if (ok_p && ctx->fp32_mode >= 1)
		{
			ok_p = ctx->plan_r2c.create(sqMg, sqMg, sqMg, sh_sq, CUFFT_R2C, bp_try, create_subs, ws_max);
		}
		if (!ok_p)
			continue;
		const size_t total_batch_need = static_cast<size_t>(bp_try) * per_p_scratch + ws_max;
		if (total_batch_need <= scratch_cap || bp_try == 1)
		{
			if (cudaMalloc(&ctx->d_work, ws_max) == cudaSuccess)
			{
				chosen_bp = bp_try;
				ctx->batch_p = chosen_bp;
				plans_fit = true;
				break;
			}
			cudaGetLastError();
		}
	}
	if (!plans_fit)
		return failClean("cufftMakePlanMany64/cudaMalloc(Pass2 d_work) failed after batch step-down");
	if (!ctx->plan_d2z.bind(ctx->d_work, ctx->stream) ||
	    !ctx->plan_z2d.bind(ctx->d_work, ctx->stream) ||
	    (ctx->fp32_mode >= 1 && !ctx->plan_r2c.bind(ctx->d_work, ctx->stream)))
		return failClean("cufftSetWorkArea/SetStream(Pass2) failed");

	// Upload optics tables for optional --ctf_multiply
	ctx->d_gamma_alloc.assign(num_optics, NULL);
	std::vector<int> h_has_mag(num_optics, 0);
	std::vector<double> h_mag(num_optics * 4, 0.0);
	for (int og = 0; og < num_optics; og++)
	{
		h_has_mag[og] = optics[og].has_mag;
		h_mag[og * 4 + 0] = optics[og].m00;
		h_mag[og * 4 + 1] = optics[og].m01;
		h_mag[og * 4 + 2] = optics[og].m10;
		h_mag[og * 4 + 3] = optics[og].m11;

		if (optics[og].gamma_offset != NULL)
		{
			if (cudaMalloc(&ctx->d_gamma_alloc[og], n2d * sizeof(double)) != cudaSuccess)
				return failClean("cudaMalloc(Pass2 gamma_offset) failed");
			if (sizeof(RFLOAT) == sizeof(double))
			{
				if (cudaMemcpy(ctx->d_gamma_alloc[og], optics[og].gamma_offset, n2d * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
					return failClean("cudaMemcpy(Pass2 gamma_offset) failed");
			}
			else
			{
				std::vector<double> t(n2d);
				for (size_t i = 0; i < n2d; i++) t[i] = optics[og].gamma_offset[i];
				if (cudaMemcpy(ctx->d_gamma_alloc[og], t.data(), n2d * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
					return failClean("cudaMemcpy(Pass2 gamma_offset) failed");
			}
		}
	}

	if (cudaMalloc(&ctx->d_gamma_ptrs, num_optics * sizeof(double*)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_og_has_mag, num_optics * sizeof(int)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_og_mag, num_optics * 4 * sizeof(double)) != cudaSuccess ||
	    cudaMemcpy(ctx->d_gamma_ptrs, ctx->d_gamma_alloc.data(), num_optics * sizeof(double*), cudaMemcpyHostToDevice) != cudaSuccess ||
	    cudaMemcpy(ctx->d_og_has_mag, h_has_mag.data(), num_optics * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
	    cudaMemcpy(ctx->d_og_mag, h_mag.data(), num_optics * 4 * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
		return failClean("failed to upload Pass2 optics tables");

	const size_t patch_elems = static_cast<size_t>(chosen_bp) * static_cast<size_t>(sqMg) * static_cast<size_t>(sqMg);
	const size_t fft_sq_elems = static_cast<size_t>(chosen_bp) * static_cast<size_t>(sqMg) * static_cast<size_t>(sh_sq);
	const size_t fin_cpx_elems = static_cast<size_t>(chosen_bp) * n2d;
	const size_t fin_real_elems = static_cast<size_t>(chosen_bp) * static_cast<size_t>(s_out) * static_cast<size_t>(s_out);
	const size_t out_max_bytes = static_cast<size_t>(chosen_bp) * static_cast<size_t>(out_size) * static_cast<size_t>(out_size) * 4;

	const int num_ring = (ctx->async_mode >= 1) ? 2 : 1;
	for (int sl = 0; sl < num_ring; sl++)
	{
		if (cudaMallocHost(&ctx->h_patch_pin[sl], patch_elems * sizeof(float)) != cudaSuccess ||
		    cudaMallocHost(&ctx->h_shifts_pin[sl], static_cast<size_t>(chosen_bp) * 2 * sizeof(double)) != cudaSuccess ||
		    cudaEventCreateWithFlags(&ctx->ev_patch_done[sl], cudaEventDisableTiming) != cudaSuccess)
			return failClean("failed to allocate Pass 2 pinned ring buffers/events");
	}

	if (cudaMalloc(&ctx->d_fw, fw_bytes) != cudaSuccess ||
	    cudaMalloc(&ctx->d_patch_f32, patch_elems * sizeof(float)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_real_sq, patch_elems * sizeof(double)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_fft_sq, fft_sq_elems * sizeof(cufftDoubleComplex)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_shifts, static_cast<size_t>(chosen_bp) * 2 * sizeof(double)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_fin_cpx, fin_cpx_elems * sizeof(cufftDoubleComplex)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_fin_real, fin_real_elems * sizeof(double)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_inv_norm_batch, chosen_bp * sizeof(double)) != cudaSuccess ||
	    cudaMallocHost(&ctx->h_ctf_pin, chosen_bp * sizeof(CudaMotionPass2CtfParams)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_ctf_params, chosen_bp * sizeof(CudaMotionPass2CtfParams)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_out_bytes, out_max_bytes) != cudaSuccess ||
	    cudaMallocHost(&ctx->h_out_pin, out_max_bytes) != cudaSuccess ||
	    cudaMalloc(&ctx->d_stats, chosen_bp * sizeof(CudaMotionSliceStats)) != cudaSuccess ||
	    cudaMallocHost(&ctx->h_stats_pin, chosen_bp * sizeof(CudaMotionSliceStats)) != cudaSuccess)
		return failClean("failed to allocate Pass 2 scratch buffers");

	cudaMemset(ctx->d_patch_f32, 0, patch_elems * sizeof(float));
	cudaMemset(ctx->d_real_sq, 0, patch_elems * sizeof(double));
	cudaMemset(ctx->d_fin_cpx, 0, fin_cpx_elems * sizeof(cufftDoubleComplex));

	// Size d_sumStack from remaining VRAM (capped at 1 GiB or 2048 particles)
	size_t free_after = 0;
	if (cudaMemGetInfo(&free_after, &total_b) != cudaSuccess || free_after <= safety_margin)
		return failClean("insufficient VRAM for Pass 2 d_sumStack");

	const size_t one_part_bytes = n2d * sizeof(cufftDoubleComplex);
	const size_t sum_budget = std::min<size_t>(free_after - safety_margin, 1ULL << 30);
	int max_pc = static_cast<int>(sum_budget / std::max<size_t>(1ULL, one_part_bytes));
	max_pc = std::min(max_pc, 2048);
	if (max_pc < 1)
		return failClean("insufficient VRAM for even 1 Pass 2 particle accumulator");

	if (cudaMalloc(&ctx->d_sumStack, static_cast<size_t>(max_pc) * one_part_bytes) != cudaSuccess)
		return failClean("cudaMalloc(Pass2 d_sumStack) failed");

	ctx->max_pc = max_pc;
	out_batch_p = chosen_bp;
	out_max_pc = max_pc;
	return ctx;
}

bool cudaMotionPass2SetFreqWeights(
	CudaMotionPass2Context *ctx,
	int og_key,
	const double *h_freq_weights,
	int fc)
{
	if (ctx == NULL || h_freq_weights == NULL || fc != ctx->fc) return false;
	if (og_key >= 0 && og_key == ctx->last_fw_og) return true;

	ScopedCudaDeviceGuard dev_guard(true, ctx->gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const size_t nbytes = static_cast<size_t>(fc) * static_cast<size_t>(ctx->s_out) * static_cast<size_t>(ctx->sh_out) * sizeof(double);
	if (cudaMemcpyAsync(ctx->d_fw, h_freq_weights, nbytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
	    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
		return false;

	ctx->last_fw_og = og_key;
	return true;
}

bool cudaMotionPass2BeginMicrograph(
	CudaMotionPass2Context *ctx,
	int pc)
{
	if (ctx == NULL || pc <= 0 || pc > ctx->max_pc) return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->gpu_dev_id);
	if (!dev_guard.ok()) return false;

	ctx->cur_pc = pc;
	const size_t bytes = static_cast<size_t>(pc) * static_cast<size_t>(ctx->s_out) * static_cast<size_t>(ctx->sh_out) * sizeof(cufftDoubleComplex);
	if (cudaMemsetAsync(ctx->d_sumStack, 0, bytes, ctx->stream) != cudaSuccess)
		return false;
	return true;
}

float *cudaMotionPass2AcquirePatchBuf(CudaMotionPass2Context *ctx)
{
	if (ctx == NULL) return NULL;
	const int pslot = (ctx->async_mode >= 1) ? ctx->cur_patch_slot : 0;
	if (ctx->async_mode >= 1 && ctx->ev_patch_done[pslot] != NULL)
	{
		ScopedCudaDeviceGuard dev_guard(true, ctx->gpu_dev_id);
		if (!dev_guard.ok()) return NULL;
		if (cudaEventSynchronize(ctx->ev_patch_done[pslot]) != cudaSuccess)
			return NULL;
	}
	return ctx->h_patch_pin[pslot];
}

bool cudaMotionPass2AccumFrameBatch(
	CudaMotionPass2Context *ctx,
	int f,
	int p0,
	int n_p,
	const double *h_shifts_dxR_dyR)
{
	if (ctx == NULL || n_p <= 0 || n_p > ctx->batch_p || p0 + n_p > ctx->cur_pc || h_shifts_dxR_dyR == NULL)
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const size_t sq_pix = static_cast<size_t>(ctx->sqMg) * static_cast<size_t>(ctx->sqMg);
	const size_t fft_sq_stride = static_cast<size_t>(ctx->sqMg) * static_cast<size_t>(ctx->sh_sq);
	const size_t n_pix = static_cast<size_t>(n_p) * sq_pix;
	const int pslot = (ctx->async_mode >= 1) ? ctx->cur_patch_slot : 0;
	const bool use_sub = (ctx->async_mode >= 1);

	std::memcpy(ctx->h_shifts_pin[pslot], h_shifts_dxR_dyR, static_cast<size_t>(n_p) * 2 * sizeof(double));

	if (cudaMemcpyAsync(ctx->d_patch_f32, ctx->h_patch_pin[pslot], n_pix * sizeof(float),
	                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
	    cudaMemcpyAsync(ctx->d_shifts, ctx->h_shifts_pin[pslot], static_cast<size_t>(n_p) * 2 * sizeof(double),
	                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		return false;

	if (ctx->async_mode >= 1 && ctx->ev_patch_done[pslot] != NULL)
	{
		if (cudaEventRecord(ctx->ev_patch_done[pslot], ctx->stream) != cudaSuccess)
			return false;
	}

	const int blk = 256;
	const size_t n2d = static_cast<size_t>(ctx->s_out) * static_cast<size_t>(ctx->sh_out);
	const int grd_x = static_cast<int>((n2d + blk - 1) / blk);
	const double *d_fw_f = ctx->d_fw + static_cast<size_t>(f) * n2d;

	if (ctx->fp32_mode >= 1)
	{
		cufftComplex *d_fft_f32 = reinterpret_cast<cufftComplex*>(ctx->d_fft_sq);
		if (!ctx->plan_r2c.execR2C(ctx->d_patch_f32, d_fft_f32, sq_pix, fft_sq_stride, n_p, use_sub))
			return false;
		k_pass2CropShiftAccum<cufftComplex><<<dim3(grd_x, n_p), blk, 0, ctx->stream>>>(
			d_fft_f32, ctx->d_shifts, d_fw_f, ctx->d_sumStack,
			n_p, p0, ctx->sqMg, ctx->sh_sq, ctx->s_out, ctx->sh_out);

		if (ctx->fp32_mode == 2)
		{
			static std::atomic<int> fp32_p2_checks(0);
			if (fp32_p2_checks.fetch_add(1, std::memory_order_relaxed) < 2)
			{
				const size_t cmp_elems = static_cast<size_t>(n_p) * fft_sq_stride;
				std::vector<cufftComplex> h_f32(cmp_elems);
				std::vector<cufftDoubleComplex> h_f64(cmp_elems);
				const int grd_cv = static_cast<int>((n_pix + blk - 1) / blk);
				if (cudaMemcpyAsync(h_f32.data(), d_fft_f32, cmp_elems * sizeof(cufftComplex), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
				    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
					return false;
				k_floatToDouble<<<grd_cv, blk, 0, ctx->stream>>>(ctx->d_patch_f32, ctx->d_real_sq, n_pix);
				if (!ctx->plan_d2z.execD2Z(ctx->d_real_sq, ctx->d_fft_sq, sq_pix, fft_sq_stride, n_p, false) ||
				    cudaMemcpyAsync(h_f64.data(), ctx->d_fft_sq, cmp_elems * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
				    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
					return false;
				std::vector<double> vf32(cmp_elems * 2), vf64(cmp_elems * 2);
				for (size_t i = 0; i < cmp_elems; i++)
				{
					vf32[2 * i] = h_f32[i].x; vf32[2 * i + 1] = h_f32[i].y;
					vf64[2 * i] = h_f64[i].x; vf64[2 * i + 1] = h_f64[i].y;
				}
				double r = 0.0, rms_rel = 0.0, max_rel = 0.0;
				computeParityStats(vf64.data(), vf32.data(), cmp_elems * 2, r, rms_rel, max_rel);
				if (!std::isfinite(r) || !std::isfinite(rms_rel) || r < 0.9999 || rms_rel > 1e-2)
					REPORT_ERROR("RELION_POLISH_GPU_FP32=2 self-check FAILED in Pass2 Accum: pearson_r="
						+ std::to_string(r) + " rms_rel=" + std::to_string(rms_rel));
				std::cout << " [RELION_POLISH_GPU_FP32=2] PASS Pass2 Accum (n_p=" << n_p
				          << ", pearson_r=" << r << ", rms_rel=" << rms_rel << ")" << std::endl;
			}
		}
	}
	else
	{
		const int grd_cv = static_cast<int>((n_pix + blk - 1) / blk);
		k_floatToDouble<<<grd_cv, blk, 0, ctx->stream>>>(ctx->d_patch_f32, ctx->d_real_sq, n_pix);

		if (!ctx->plan_d2z.execD2Z(ctx->d_real_sq, ctx->d_fft_sq, sq_pix, fft_sq_stride, n_p, use_sub))
			return false;

		if (ctx->async_mode == 2)
		{
			static std::atomic<int> async_p2_checks(0);
			if ((n_p < ctx->batch_p && async_p2_checks.fetch_add(1, std::memory_order_relaxed) < 2) ||
			    (f == 0 && p0 == 0 && async_p2_checks.fetch_add(1, std::memory_order_relaxed) < 2))
			{
				const size_t cmp_elems = static_cast<size_t>(n_p) * fft_sq_stride;
				std::vector<cufftDoubleComplex> h_sub(cmp_elems), h_full(cmp_elems);
				if (cudaMemcpyAsync(h_sub.data(), ctx->d_fft_sq, cmp_elems * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
				    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
					return false;
				if (!ctx->plan_d2z.execD2Z(ctx->d_real_sq, ctx->d_fft_sq, sq_pix, fft_sq_stride, n_p, false) ||
				    cudaMemcpyAsync(h_full.data(), ctx->d_fft_sq, cmp_elems * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
				    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
					return false;
				double r = 0.0, rms_rel = 0.0, max_rel = 0.0;
				computeParityStats(reinterpret_cast<const double*>(h_full.data()),
				                   reinterpret_cast<const double*>(h_sub.data()),
				                   cmp_elems * 2, r, rms_rel, max_rel);
				if (!std::isfinite(max_rel) || max_rel > 1e-13)
					REPORT_ERROR("RELION_POLISH_GPU_ASYNC=2 self-check FAILED in Pass2 Accum: max_rel=" + std::to_string(max_rel));
				std::cout << " [RELION_POLISH_GPU_ASYNC=2] PASS Pass2 Accum (n_p=" << n_p
				          << "/" << ctx->batch_p << ", max_rel=" << max_rel << ")" << std::endl;
			}
		}

		k_pass2CropShiftAccum<cufftDoubleComplex><<<dim3(grd_x, n_p), blk, 0, ctx->stream>>>(
			ctx->d_fft_sq, ctx->d_shifts, d_fw_f, ctx->d_sumStack,
			n_p, p0, ctx->sqMg, ctx->sh_sq, ctx->s_out, ctx->sh_out);
	}

	if (ctx->async_mode == 0)
	{
		if (cudaStreamSynchronize(ctx->stream) != cudaSuccess)
			return false;
	}
	else
	{
		ctx->cur_patch_slot ^= 1;
	}

	return (cudaGetLastError() == cudaSuccess);
}

bool cudaMotionPass2FinalizeBatch(
	CudaMotionPass2Context *ctx,
	int p0,
	int n_p,
	bool do_ctf_multiply,
	const CudaMotionPass2CtfParams *h_ctf_params,
	bool write_float16,
	void *h_out_bytes,
	CudaMotionSliceStats *h_stats_out)
{
	if (ctx == NULL || n_p <= 0 || n_p > ctx->batch_p || p0 + n_p > ctx->cur_pc ||
	    h_out_bytes == NULL || h_stats_out == NULL)
		return false;
	if (do_ctf_multiply && h_ctf_params == NULL) return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->gpu_dev_id);
	if (!dev_guard.ok()) return false;

	if (do_ctf_multiply)
	{
		std::memcpy(ctx->h_ctf_pin, h_ctf_params, static_cast<size_t>(n_p) * sizeof(CudaMotionPass2CtfParams));
		if (cudaMemcpyAsync(ctx->d_ctf_params, ctx->h_ctf_pin,
		                    static_cast<size_t>(n_p) * sizeof(CudaMotionPass2CtfParams),
		                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
			return false;
	}

	const int blk = 256;
	const int n2d = ctx->s_out * ctx->sh_out;
	k_pass2CtfAndPowerFP64<<<n_p, blk, 0, ctx->stream>>>(
		ctx->d_sumStack, ctx->d_fin_cpx, ctx->d_ctf_params,
		ctx->d_gamma_ptrs, ctx->d_og_has_mag, ctx->d_og_mag,
		ctx->d_inv_norm_batch,
		n_p, p0, ctx->s_out, ctx->sh_out, ctx->out_size,
		do_ctf_multiply ? 1 : 0);

	const int grd_sc_x = (n2d + blk - 1) / blk;
	k_pass2ScaleCpxFP64<<<dim3(grd_sc_x, n_p), blk, 0, ctx->stream>>>(
		ctx->d_fin_cpx, ctx->d_inv_norm_batch, n_p, n2d);

	const size_t n_fin_cpx = static_cast<size_t>(ctx->s_out) * static_cast<size_t>(ctx->sh_out);
	const size_t n_fin_real = static_cast<size_t>(ctx->s_out) * static_cast<size_t>(ctx->s_out);
	if (!ctx->plan_z2d.execZ2D(ctx->d_fin_cpx, ctx->d_fin_real, n_fin_cpx, n_fin_real, n_p, ctx->async_mode >= 1))
		return false;

	k_pass2CropConvertStatsFP64<<<n_p, blk, 0, ctx->stream>>>(
		ctx->d_fin_real, ctx->d_out_bytes, ctx->d_stats,
		n_p, ctx->s_out, ctx->out_size, write_float16 ? 1 : 0);

	const size_t out_bytes = static_cast<size_t>(n_p) * static_cast<size_t>(ctx->out_size)
	                       * static_cast<size_t>(ctx->out_size) * (write_float16 ? 2ULL : 4ULL);

	if (cudaMemcpyAsync(ctx->h_out_pin, ctx->d_out_bytes, out_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
	    cudaMemcpyAsync(ctx->h_stats_pin, ctx->d_stats, static_cast<size_t>(n_p) * sizeof(CudaMotionSliceStats),
	                    cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
	    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
		return false;

	std::memcpy(h_out_bytes, ctx->h_out_pin, out_bytes);
	std::memcpy(h_stats_out, ctx->h_stats_pin, static_cast<size_t>(n_p) * sizeof(CudaMotionSliceStats));
	return (cudaGetLastError() == cudaSuccess);
}

#endif // _CUDA_ENABLED
