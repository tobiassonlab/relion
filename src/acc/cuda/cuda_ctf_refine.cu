// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Strictly opt-in (--gpu) exact IEEE-754 FP64 CUDA acceleration for
 * relion_ctf_refine & relion_ctf_refine_mpi (Tier 2).
 *
 ***************************************************************************/
#include "src/acc/cuda/cuda_ctf_refine.h"

#ifdef _CUDA_ENABLED

#include "src/acc/cuda/cuda_reconstruct.h"
#include "src/acc/settings.h"
#include "src/error.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <cufft.h>
#include <iostream>
#include <vector>

namespace
{

__device__ __forceinline__ double ctf_atomic_add_double(double *addr, double val)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
	return atomicAdd(addr, val);
#else
	unsigned long long int *addr_ull = reinterpret_cast<unsigned long long int *>(addr);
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

__device__ __forceinline__ cufftDoubleComplex sub_cpx(
	const cufftDoubleComplex &a, const cufftDoubleComplex &b)
{
	cufftDoubleComplex out;
	out.x = a.x - b.x;
	out.y = a.y - b.y;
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
__device__ __forceinline__ double eval_ctf_fp64(
	const CudaCtfParticleParams &p,
	int xi, int yi, int box_size, int sh, int idx2d,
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

// Kernel 1: Normalize 2D cuFFT D2Z output by 1/(s*s) and apply exact Fourier centering shift
__global__ void k_normalizeAndShiftObsFP64(
	cufftDoubleComplex * __restrict__ d_obs,
	const CudaCtfParticleParams * __restrict__ d_params,
	int n_particles,
	int box_size,
	int sh)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= n_particles) return;

	const int idx2d = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int n2d = box_size * sh;
	if (idx2d >= n2d) return;

	const int yi = idx2d / sh;
	const int xi = idx2d - yi * sh;
	const double scale = static_cast<double>(box_size) * static_cast<double>(box_size);

	const size_t flat = static_cast<size_t>(b) * static_cast<size_t>(n2d) + static_cast<size_t>(idx2d);
	cufftDoubleComplex v = d_obs[flat];
	v.x /= scale;
	v.y /= scale;

	const CudaCtfParticleParams &p = d_params[b];
	if (p.has_shift)
	{
		const int y = (yi < sh) ? yi : (yi - box_size);
		const double dotp = p.twopi_xshift * static_cast<double>(xi)
		                  + p.twopi_yshift * static_cast<double>(y);
		double sb, ca;
		sincos(dotp, &sb, &ca);
		const double nr = ca * v.x - sb * v.y;
		const double ni = ca * v.y + sb * v.x;
		v.x = nr;
		v.y = ni;
	}

	d_obs[flat] = v;
}

// Kernel 2: Exact IEEE-754 FP64 3D trilinear Fourier slicing via __ldg (Projector::project)
// Applies phase correction (for d_predT) and MTF (for both d_predT and d_predNT).
__global__ void k_project3DSliceFP64(
	const cufftDoubleComplex * __restrict__ d_proj0,
	const cufftDoubleComplex * __restrict__ d_proj1,
	const CudaCtfParticleParams * __restrict__ d_params,
	const cufftDoubleComplex * const * __restrict__ d_phase_ptrs,
	const double * const * __restrict__ d_mtf_ptrs,
	cufftDoubleComplex * __restrict__ d_predT,
	cufftDoubleComplex * __restrict__ d_predNT,
	int n_particles,
	int box_size,
	int sh,
	int vol_xdim,
	int vol_ydim,
	int vol_zdim,
	int vol_start_y,
	int vol_start_z,
	int r_max_ref_2)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= n_particles) return;

	const int idx2d = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int n2d = box_size * sh;
	if (idx2d >= n2d) return;

	const int yi = idx2d / sh;
	const int xi = idx2d - yi * sh;
	const int r_max_out = sh - 1;
	const int r_max_out_2 = r_max_out * r_max_out;
	const int y = (yi <= r_max_out) ? yi : (yi - box_size);

	cufftDoubleComplex raw;
	raw.x = 0.0;
	raw.y = 0.0;

	const CudaCtfParticleParams &p = d_params[b];

	if (xi * xi + y * y <= r_max_out_2)
	{
		double xp = p.a00 * static_cast<double>(xi) + p.a01 * static_cast<double>(y);
		double yp = p.a10 * static_cast<double>(xi) + p.a11 * static_cast<double>(y);
		double zp = p.a20 * static_cast<double>(xi) + p.a21 * static_cast<double>(y);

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
				raw = lin_interp_cpx(fz, dxy0, dxy1);

				// Exact Friedel conjugate (re, -im)
				if (is_neg_x)
					raw.y = -raw.y;
			}
		}
	}

	const int og = p.og_idx;
	const cufftDoubleComplex *corr_arr = (d_phase_ptrs != NULL) ? d_phase_ptrs[og] : NULL;
	const double *mtf_arr = (d_mtf_ptrs != NULL) ? d_mtf_ptrs[og] : NULL;
	const double mtf_val = (mtf_arr != NULL) ? __ldg(&mtf_arr[idx2d]) : 1.0;

	const size_t flat = static_cast<size_t>(b) * static_cast<size_t>(n2d) + static_cast<size_t>(idx2d);

	if (d_predT != NULL)
	{
		cufftDoubleComplex valT = raw;
		if (corr_arr != NULL)
			valT = mul_cpx(valT, ldg_cpx(&corr_arr[idx2d]));
		if (mtf_arr != NULL)
		{
			valT.x *= mtf_val;
			valT.y *= mtf_val;
		}
		d_predT[flat] = valT;
	}

	if (d_predNT != NULL)
	{
		cufftDoubleComplex valNT = raw;
		if (mtf_arr != NULL)
		{
			valNT.x *= mtf_val;
			valNT.y *= mtf_val;
		}
		d_predNT[flat] = valNT;
	}
}

__device__ __forceinline__ double warpReduceSumFP64(double val)
{
	#pragma unroll
	for (int offset = 16; offset > 0; offset >>= 1)
		val += __shfl_down_sync(0xffffffffu, val, offset);
	return val;
}

// Kernel 3: Extract compact (P2, OP, O2_sum) per particle for ModularCtfOptimisation.
// Optionally writes directly into L-BFGS buffers with (kf*env) folding and precomputed gamma0.
__global__ void k_extractDefocusCompactFP64(
	const cufftDoubleComplex * __restrict__ d_obs,
	const cufftDoubleComplex * __restrict__ d_predT,
	const CudaCtfParticleParams * __restrict__ d_params,
	const int * __restrict__ d_og_n_active,
	const int * const * __restrict__ d_active_pix_ptrs,
	const double * const * __restrict__ d_active_w_ptrs,
	const double * const * __restrict__ d_xu2_ptrs,
	const double * const * __restrict__ d_yu2_ptrs,
	const double * const * __restrict__ d_two_xuyu_ptrs,
	const double * const * __restrict__ d_u4_ptrs,
	const double * const * __restrict__ d_goff_ptrs,
	const size_t * __restrict__ d_batch_offsets,
	double * __restrict__ d_batch_P2,
	double * __restrict__ d_batch_OP,
	double * __restrict__ d_batch_O2,
	double * __restrict__ d_lbfgs_P2,
	double * __restrict__ d_lbfgs_OP,
	double * __restrict__ d_lbfgs_O2,
	double * __restrict__ d_lbfgs_gamma0,
	int n_particles,
	int n2d,
	int fold_bf_kf)
{
	const int b = static_cast<int>(blockIdx.x);
	if (b >= n_particles) return;

	const CudaCtfParticleParams p = d_params[b];
	const int og = p.og_idx;
	const int n_act = d_og_n_active[og];
	const int *pix_arr = d_active_pix_ptrs[og];
	const double *w_arr = d_active_w_ptrs[og];
	const size_t out_off = d_batch_offsets[b];
	const cufftDoubleComplex *obs_p = d_obs + static_cast<size_t>(b) * static_cast<size_t>(n2d);
	const cufftDoubleComplex *prd_p = d_predT + static_cast<size_t>(b) * static_cast<size_t>(n2d);

	const bool want_fold = (d_lbfgs_P2 != NULL && fold_bf_kf != 0);
	const bool want_gamma0 = (d_lbfgs_gamma0 != NULL);
	const double *xu2_arr  = (want_fold || want_gamma0) ? d_xu2_ptrs[og] : NULL;
	const double *yu2_arr  = (want_fold || want_gamma0) ? d_yu2_ptrs[og] : NULL;
	const double *xy2_arr  = want_gamma0 ? d_two_xuyu_ptrs[og] : NULL;
	const double *u4_arr   = want_gamma0 ? d_u4_ptrs[og] : NULL;
	const double *goff_arr = (want_gamma0 && d_goff_ptrs != NULL) ? d_goff_ptrs[og] : NULL;

	const double a1 = 0.5 * (p.K1_Axx - p.K1_Ayy);
	const double a2 = 0.5 * p.K1_2Axy;
	const bool k4_zero = (p.K4 == 0.0);

	double local_o2 = 0.0;
	for (int k = static_cast<int>(threadIdx.x); k < n_act; k += static_cast<int>(blockDim.x))
	{
		const int idx2d = pix_arr[k];
		const double w = w_arr[k];
		const cufftDoubleComplex o = obs_p[idx2d];
		const cufftDoubleComplex pr = prd_p[idx2d];
		const double p2 = w * (pr.x * pr.x + pr.y * pr.y);
		const double op = w * (o.x * pr.x + o.y * pr.y);
		local_o2 += w * (o.x * o.x + o.y * o.y);

		const size_t dst_idx = out_off + static_cast<size_t>(k);
		if (d_batch_P2 != NULL)
		{
			d_batch_P2[dst_idx] = p2;
			d_batch_OP[dst_idx] = op;
		}
		if (d_lbfgs_P2 != NULL)
		{
			double x2 = 0.0, y2 = 0.0;
			if (want_fold || want_gamma0)
			{
				x2 = __ldg(&xu2_arr[k]);
				y2 = __ldg(&yu2_arr[k]);
			}
			if (want_fold)
			{
				const double u2 = x2 + y2;
				const double env = k4_zero ? 1.0 : exp(p.K4 * u2);
				const double kf_env = p.scale * env;
				d_lbfgs_P2[dst_idx] = p2 * (kf_env * kf_env);
				d_lbfgs_OP[dst_idx] = op * kf_env;
			}
			else
			{
				d_lbfgs_P2[dst_idx] = p2;
				d_lbfgs_OP[dst_idx] = op;
			}
			if (want_gamma0)
			{
				const double xy2 = __ldg(&xy2_arr[k]);
				const double u4k = __ldg(&u4_arr[k]);
				const double goff = (goff_arr != NULL) ? __ldg(&goff_arr[k]) : 0.0;
				d_lbfgs_gamma0[dst_idx] = p.gamma_const + a1 * (x2 - y2) + a2 * xy2 + p.K2 * u4k + goff;
			}
		}
	}

	const int tid = static_cast<int>(threadIdx.x);
	const int lane = tid & 31;
	const int warp = tid >> 5;
	__shared__ double s_warp[8];

	double v = warpReduceSumFP64(local_o2);
	if (lane == 0) s_warp[warp] = v;
	__syncthreads();

	if (warp == 0)
	{
		double sum = warpReduceSumFP64((lane < 8) ? s_warp[lane] : 0.0);
		if (lane == 0)
		{
			if (d_batch_O2 != NULL) d_batch_O2[b] = sum;
			if (d_lbfgs_O2 != NULL) d_lbfgs_O2[b] = sum;
		}
	}
}

enum EvalMaskMode
{
	MASK_DEFOCUS_ONLY  = 0,
	MASK_DEFOCUS_ASTIG = 1,
	MASK_GENERIC       = 2
};

// Kernel 4a-fast: Register-lean DefocusOnly (0x02) kernel using precomputed gamma0 + u2 + folded (P2_eff, OP_eff).
// Reads 32 B/px (-43% vs 56 B/px), zero exp(), zero stack spill.
template <bool SPLIT_K>
__global__ __launch_bounds__(256, 4) void k_evalDefocusOnlyFoldedFP64(
	const double * __restrict__ d_P2_eff,
	const double * __restrict__ d_OP_eff,
	const double * __restrict__ d_O2,
	const double * __restrict__ d_gamma0,
	const int * __restrict__ d_part_og,
	const size_t * __restrict__ d_part_offsets,
	const int * __restrict__ d_og_n_active,
	const double * const * __restrict__ d_u2_ptrs,
	const double * __restrict__ d_part_params, // [pc * 7]
	double * __restrict__ d_out,               // [pc * 8] or split_buf [pc * s_blk * 8]
	int total_particles,
	int s_blk)
{
	const int p = static_cast<int>(blockIdx.x);
	if (p >= total_particles) return;

	const int og = d_part_og[p];
	const int n_act = d_og_n_active[og];
	const size_t off = d_part_offsets[p];

	const double *p2_arr = d_P2_eff + off;
	const double *op_arr = d_OP_eff + off;
	const double *g0_arr = d_gamma0 + off;
	const double *u2_arr = d_u2_ptrs[og];

	const double dz = d_part_params[static_cast<size_t>(p) * 7 + 1];

	int k_start = 0;
	int k_end = n_act;
	if constexpr (SPLIT_K)
	{
		const int sb = static_cast<int>(blockIdx.y);
		const int chunk = (n_act + s_blk - 1) / s_blk;
		k_start = sb * chunk;
		k_end = (k_start + chunk < n_act) ? (k_start + chunk) : n_act;
	}

	double e_sum = 0.0;
	double g_dz = 0.0;

	for (int k = k_start + static_cast<int>(threadIdx.x); k < k_end; k += 256)
	{
		const double g0  = g0_arr[k];
		const double u2  = __ldg(&u2_arr[k]);
		const double p2e = p2_arr[k];
		const double ope = op_arr[k];

		const double gamma = g0 + dz * u2;
		double sg, cg;
		sincos(gamma, &sg, &cg);

		const double t = sg * p2e + ope;
		e_sum += sg * (t + ope);
		g_dz  += (t * cg) * u2;
	}

	const int tid = static_cast<int>(threadIdx.x);
	const int lane = tid & 31;
	const int warp = tid >> 5;
	__shared__ double s_warp[2][8];

	const double ve = warpReduceSumFP64(e_sum);
	const double vg = warpReduceSumFP64(g_dz);
	if (lane == 0)
	{
		s_warp[0][warp] = ve;
		s_warp[1][warp] = vg;
	}
	__syncthreads();

	if (warp == 0)
	{
		const double fe = warpReduceSumFP64((lane < 8) ? s_warp[0][lane] : 0.0);
		const double fg = warpReduceSumFP64((lane < 8) ? s_warp[1][lane] : 0.0);
		if (lane == 0)
		{
			if constexpr (SPLIT_K)
			{
				const int sb = static_cast<int>(blockIdx.y);
				double *out_p = d_out + (static_cast<size_t>(p) * static_cast<size_t>(s_blk) + static_cast<size_t>(sb)) * 8ULL;
				out_p[0] = fe;
				out_p[2] = 2.0 * fg;
			}
			else
			{
				double *out_p = d_out + static_cast<size_t>(p) * 8ULL;
				out_p[0] = fe + d_O2[p];
				out_p[1] = 0.0;
				out_p[2] = 2.0 * fg;
				out_p[3] = 0.0;
				out_p[4] = 0.0;
				out_p[5] = 0.0;
				out_p[6] = 0.0;
				out_p[7] = 0.0;
			}
		}
	}
}

// Kernel 4: Register-lean template-specialized GPU L-BFGS gradAndValue (0 B local stack spill).
template <int MASK_MODE, bool HAS_GOFF, bool BF_ZERO, bool FOLDED_BF_KF, bool SPLIT_K>
__global__ __launch_bounds__(256, 4) void k_evalDefocusGradAndValueFP64(
	const double * __restrict__ d_P2,
	const double * __restrict__ d_OP,
	const double * __restrict__ d_O2,
	const int * __restrict__ d_part_og,
	const size_t * __restrict__ d_part_offsets,
	const int * __restrict__ d_og_n_active,
	const double * const * __restrict__ d_xu2_ptrs,
	const double * const * __restrict__ d_yu2_ptrs,
	const double * const * __restrict__ d_two_xuyu_ptrs,
	const double * const * __restrict__ d_u4_ptrs,
	const double * const * __restrict__ d_goff_ptrs,
	const double * __restrict__ d_part_params, // [pc * 7]
	double * __restrict__ d_out,               // [pc * 8] or split_buf [pc * s_blk * 8]
	int total_particles,
	int s_blk,
	unsigned int active_param_mask)
{
	const int p = static_cast<int>(blockIdx.x);
	if (p >= total_particles) return;

	const int og = d_part_og[p];
	const int n_act = d_og_n_active[og];
	const size_t off = d_part_offsets[p];

	const double *p2_arr = d_P2 + off;
	const double *op_arr = d_OP + off;
	const double *xu2_arr = d_xu2_ptrs[og];
	const double *yu2_arr = d_yu2_ptrs[og];
	const double *xy2_arr = d_two_xuyu_ptrs[og];
	const double *u4_arr  = d_u4_ptrs[og];
	const double *goff_arr = (HAS_GOFF && d_goff_ptrs != NULL) ? d_goff_ptrs[og] : NULL;

	const double *pp = d_part_params + static_cast<size_t>(p) * 7ULL;
	const double ph = pp[0];
	const double dz = pp[1];
	const double a1 = pp[2];
	const double a2 = pp[3];
	const double cs = pp[4];
	const double bf = FOLDED_BF_KF ? 0.0 : pp[5];
	const double kf = FOLDED_BF_KF ? 1.0 : pp[6];

	const double dz_p_a1 = dz + a1;
	const double dz_m_a1 = dz - a1;
	const double neg_bf_4 = -0.25 * bf;

	int k_start = 0;
	int k_end = n_act;
	if constexpr (SPLIT_K)
	{
		const int sb = static_cast<int>(blockIdx.y);
		const int chunk = (n_act + s_blk - 1) / s_blk;
		k_start = sb * chunk;
		k_end = (k_start + chunk < n_act) ? (k_start + chunk) : n_act;
	}

	const int tid = static_cast<int>(threadIdx.x);
	const int lane = tid & 31;
	const int warp = tid >> 5;

	if constexpr (MASK_MODE == MASK_DEFOCUS_ONLY)
	{
		double e_sum = 0.0;
		double g_dz = 0.0;

		for (int k = k_start + tid; k < k_end; k += 256)
		{
			const double x2  = __ldg(&xu2_arr[k]);
			const double y2  = __ldg(&yu2_arr[k]);
			const double xy2 = __ldg(&xy2_arr[k]);
			const double u4k = __ldg(&u4_arr[k]);
			const double u2  = x2 + y2;

			double gamma = ph + dz_p_a1 * x2 + a2 * xy2 + dz_m_a1 * y2 + cs * u4k;
			if constexpr (HAS_GOFF)
			{
				if (goff_arr != NULL) gamma += __ldg(&goff_arr[k]);
			}

			double sg, cg;
			sincos(gamma, &sg, &cg);

			const double p2 = p2_arr[k];
			const double op = op_arr[k];

			if constexpr (FOLDED_BF_KF)
			{
				const double t = sg * p2 + op;
				e_sum += sg * (t + op);
				g_dz  += (t * cg) * u2;
			}
			else
			{
				const double env = BF_ZERO ? 1.0 : exp(neg_bf_4 * u2);
				const double kf_env = kf * env;
				const double ctfVal = kf_env * (-sg);
				e_sum += ctfVal * (ctfVal * p2 - 2.0 * op);
				g_dz  += (ctfVal * p2 - op) * kf_env * (-cg) * u2;
			}
		}

		__shared__ double s_warp[2][8];
		const double ve = warpReduceSumFP64(e_sum);
		const double vg = warpReduceSumFP64(g_dz);
		if (lane == 0)
		{
			s_warp[0][warp] = ve;
			s_warp[1][warp] = vg;
		}
		__syncthreads();

		if (warp == 0)
		{
			const double fe = warpReduceSumFP64((lane < 8) ? s_warp[0][lane] : 0.0);
			const double fg = warpReduceSumFP64((lane < 8) ? s_warp[1][lane] : 0.0);
			if (lane == 0)
			{
				if constexpr (SPLIT_K)
				{
					const int sb = static_cast<int>(blockIdx.y);
					double *out_p = d_out + (static_cast<size_t>(p) * static_cast<size_t>(s_blk) + static_cast<size_t>(sb)) * 8ULL;
					out_p[0] = fe;
					out_p[2] = 2.0 * fg;
				}
				else
				{
					double *out_p = d_out + static_cast<size_t>(p) * 8ULL;
					out_p[0] = fe + d_O2[p];
					out_p[1] = 0.0;
					out_p[2] = 2.0 * fg;
					out_p[3] = 0.0;
					out_p[4] = 0.0;
					out_p[5] = 0.0;
					out_p[6] = 0.0;
					out_p[7] = 0.0;
				}
			}
		}
	}
	else if constexpr (MASK_MODE == MASK_DEFOCUS_ASTIG)
	{
		double e_sum = 0.0;
		double g_dz = 0.0, g_a1 = 0.0, g_a2 = 0.0;

		for (int k = k_start + tid; k < k_end; k += 256)
		{
			const double x2  = __ldg(&xu2_arr[k]);
			const double y2  = __ldg(&yu2_arr[k]);
			const double xy2 = __ldg(&xy2_arr[k]);
			const double u4k = __ldg(&u4_arr[k]);
			const double u2  = x2 + y2;

			double gamma = ph + dz_p_a1 * x2 + a2 * xy2 + dz_m_a1 * y2 + cs * u4k;
			if constexpr (HAS_GOFF)
			{
				if (goff_arr != NULL) gamma += __ldg(&goff_arr[k]);
			}

			double sg, cg;
			sincos(gamma, &sg, &cg);

			const double p2 = p2_arr[k];
			const double op = op_arr[k];

			double dE_dGamma_half;
			if constexpr (FOLDED_BF_KF)
			{
				const double t = sg * p2 + op;
				e_sum += sg * (t + op);
				dE_dGamma_half = t * cg;
			}
			else
			{
				const double env = BF_ZERO ? 1.0 : exp(neg_bf_4 * u2);
				const double kf_env = kf * env;
				const double ctfVal = kf_env * (-sg);
				e_sum += ctfVal * (ctfVal * p2 - 2.0 * op);
				dE_dGamma_half = (ctfVal * p2 - op) * kf_env * (-cg);
			}

			g_dz += dE_dGamma_half * u2;
			g_a1 += dE_dGamma_half * (x2 - y2);
			g_a2 += dE_dGamma_half * xy2;
		}

		__shared__ double s_warp[4][8];
		const double ve  = warpReduceSumFP64(e_sum);
		const double vdz = warpReduceSumFP64(g_dz);
		const double va1 = warpReduceSumFP64(g_a1);
		const double va2 = warpReduceSumFP64(g_a2);
		if (lane == 0)
		{
			s_warp[0][warp] = ve;
			s_warp[1][warp] = vdz;
			s_warp[2][warp] = va1;
			s_warp[3][warp] = va2;
		}
		__syncthreads();

		if (warp == 0)
		{
			const double fe  = warpReduceSumFP64((lane < 8) ? s_warp[0][lane] : 0.0);
			const double fdz = warpReduceSumFP64((lane < 8) ? s_warp[1][lane] : 0.0);
			const double fa1 = warpReduceSumFP64((lane < 8) ? s_warp[2][lane] : 0.0);
			const double fa2 = warpReduceSumFP64((lane < 8) ? s_warp[3][lane] : 0.0);
			if (lane == 0)
			{
				if constexpr (SPLIT_K)
				{
					const int sb = static_cast<int>(blockIdx.y);
					double *out_p = d_out + (static_cast<size_t>(p) * static_cast<size_t>(s_blk) + static_cast<size_t>(sb)) * 8ULL;
					out_p[0] = fe;
					out_p[2] = 2.0 * fdz;
					out_p[3] = 2.0 * fa1;
					out_p[4] = 2.0 * fa2;
				}
				else
				{
					double *out_p = d_out + static_cast<size_t>(p) * 8ULL;
					out_p[0] = fe + d_O2[p];
					out_p[1] = 0.0;
					out_p[2] = 2.0 * fdz;
					out_p[3] = 2.0 * fa1;
					out_p[4] = 2.0 * fa2;
					out_p[5] = 0.0;
					out_p[6] = 0.0;
					out_p[7] = 0.0;
				}
			}
		}
	}
	else // MASK_GENERIC
	{
		const bool need_ph = (active_param_mask & (1u << 0)) != 0;
		const bool need_dz = (active_param_mask & (1u << 1)) != 0;
		const bool need_a1 = (active_param_mask & (1u << 2)) != 0;
		const bool need_a2 = (active_param_mask & (1u << 3)) != 0;
		const bool need_cs = (active_param_mask & (1u << 4)) != 0;
		const bool need_bf = (!FOLDED_BF_KF) && ((active_param_mask & (1u << 5)) != 0);
		const bool need_kf = (!FOLDED_BF_KF) && ((active_param_mask & (1u << 6)) != 0);
		const bool need_gamma_grad = need_ph || need_dz || need_a1 || need_a2 || need_cs;

		double e_sum = 0.0;
		double g_ph = 0.0, g_dz = 0.0, g_a1 = 0.0, g_a2 = 0.0;
		double g_cs = 0.0, g_bf = 0.0, g_kf = 0.0;

		for (int k = k_start + tid; k < k_end; k += 256)
		{
			const double x2  = __ldg(&xu2_arr[k]);
			const double y2  = __ldg(&yu2_arr[k]);
			const double xy2 = __ldg(&xy2_arr[k]);
			const double u4k = __ldg(&u4_arr[k]);
			const double u2  = x2 + y2;

			double gamma = ph + dz_p_a1 * x2 + a2 * xy2 + dz_m_a1 * y2 + cs * u4k;
			if constexpr (HAS_GOFF)
			{
				if (goff_arr != NULL) gamma += __ldg(&goff_arr[k]);
			}

			double sg, cg;
			sincos(gamma, &sg, &cg);

			const double p2 = p2_arr[k];
			const double op = op_arr[k];

			if constexpr (FOLDED_BF_KF)
			{
				const double t = sg * p2 + op;
				e_sum += sg * (t + op);
				if (need_gamma_grad)
				{
					const double dE_dGamma = 2.0 * t * cg;
					if (need_ph) g_ph += dE_dGamma;
					if (need_dz) g_dz += dE_dGamma * u2;
					if (need_a1) g_a1 += dE_dGamma * (x2 - y2);
					if (need_a2) g_a2 += dE_dGamma * xy2;
					if (need_cs) g_cs += dE_dGamma * u4k;
				}
			}
			else
			{
				const double env = BF_ZERO ? 1.0 : exp(neg_bf_4 * u2);
				const double wave = -sg;
				const double kf_env = kf * env;
				const double ctfVal = kf_env * wave;

				e_sum += ctfVal * (ctfVal * p2 - 2.0 * op);

				const double dE_dCtf = 2.0 * (ctfVal * p2 - op);
				if (need_gamma_grad)
				{
					const double dE_dGamma = dE_dCtf * kf_env * (-cg);
					if (need_ph) g_ph += dE_dGamma;
					if (need_dz) g_dz += dE_dGamma * u2;
					if (need_a1) g_a1 += dE_dGamma * (x2 - y2);
					if (need_a2) g_a2 += dE_dGamma * xy2;
					if (need_cs) g_cs += dE_dGamma * u4k;
				}
				if (need_bf) g_bf += dE_dCtf * ctfVal * (-0.25 * u2);
				if (need_kf) g_kf += dE_dCtf * env * wave;
			}
		}

		// Direct scalar warp reductions (eliminates double vals[8] local stack array -> 0 B spill)
		__shared__ double s_warp[8][8];
		{ double v = warpReduceSumFP64(e_sum); if (lane == 0) s_warp[0][warp] = v; }
		if (need_ph) { double v = warpReduceSumFP64(g_ph); if (lane == 0) s_warp[1][warp] = v; } else if (lane == 0) s_warp[1][warp] = 0.0;
		if (need_dz) { double v = warpReduceSumFP64(g_dz); if (lane == 0) s_warp[2][warp] = v; } else if (lane == 0) s_warp[2][warp] = 0.0;
		if (need_a1) { double v = warpReduceSumFP64(g_a1); if (lane == 0) s_warp[3][warp] = v; } else if (lane == 0) s_warp[3][warp] = 0.0;
		if (need_a2) { double v = warpReduceSumFP64(g_a2); if (lane == 0) s_warp[4][warp] = v; } else if (lane == 0) s_warp[4][warp] = 0.0;
		if (need_cs) { double v = warpReduceSumFP64(g_cs); if (lane == 0) s_warp[5][warp] = v; } else if (lane == 0) s_warp[5][warp] = 0.0;
		if (need_bf) { double v = warpReduceSumFP64(g_bf); if (lane == 0) s_warp[6][warp] = v; } else if (lane == 0) s_warp[6][warp] = 0.0;
		if (need_kf) { double v = warpReduceSumFP64(g_kf); if (lane == 0) s_warp[7][warp] = v; } else if (lane == 0) s_warp[7][warp] = 0.0;
		__syncthreads();

		if (warp == 0)
		{
			double *out_p = SPLIT_K
				? (d_out + (static_cast<size_t>(p) * static_cast<size_t>(s_blk) + static_cast<size_t>(blockIdx.y)) * 8ULL)
				: (d_out + static_cast<size_t>(p) * 8ULL);

			{
				double v = warpReduceSumFP64((lane < 8) ? s_warp[0][lane] : 0.0);
				if (lane == 0) out_p[0] = SPLIT_K ? v : (v + d_O2[p]);
			}
			if (need_ph) { double v = warpReduceSumFP64((lane < 8) ? s_warp[1][lane] : 0.0); if (lane == 0) out_p[1] = v; } else if (lane == 0) out_p[1] = 0.0;
			if (need_dz) { double v = warpReduceSumFP64((lane < 8) ? s_warp[2][lane] : 0.0); if (lane == 0) out_p[2] = v; } else if (lane == 0) out_p[2] = 0.0;
			if (need_a1) { double v = warpReduceSumFP64((lane < 8) ? s_warp[3][lane] : 0.0); if (lane == 0) out_p[3] = v; } else if (lane == 0) out_p[3] = 0.0;
			if (need_a2) { double v = warpReduceSumFP64((lane < 8) ? s_warp[4][lane] : 0.0); if (lane == 0) out_p[4] = v; } else if (lane == 0) out_p[4] = 0.0;
			if (need_cs) { double v = warpReduceSumFP64((lane < 8) ? s_warp[5][lane] : 0.0); if (lane == 0) out_p[5] = v; } else if (lane == 0) out_p[5] = 0.0;
			if (need_bf) { double v = warpReduceSumFP64((lane < 8) ? s_warp[6][lane] : 0.0); if (lane == 0) out_p[6] = v; } else if (lane == 0) out_p[6] = 0.0;
			if (need_kf) { double v = warpReduceSumFP64((lane < 8) ? s_warp[7][lane] : 0.0); if (lane == 0) out_p[7] = v; } else if (lane == 0) out_p[7] = 0.0;
		}
	}
}

// Deterministic ascending-sb reduction for Split-K gradAndValue
__global__ void k_reduceSplitGradAndValueFP64(
	const double * __restrict__ d_split_buf,
	const double * __restrict__ d_O2,
	double * __restrict__ d_part_out,
	int total_particles,
	int s_blk,
	unsigned int active_param_mask)
{
	const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int p = idx >> 3;
	const int r = idx & 7;
	if (p >= total_particles) return;

	if (r > 0 && ((active_param_mask & (1u << (r - 1))) == 0))
	{
		d_part_out[static_cast<size_t>(p) * 8ULL + static_cast<size_t>(r)] = 0.0;
		return;
	}

	double acc = 0.0;
	const size_t base = static_cast<size_t>(p) * static_cast<size_t>(s_blk) * 8ULL + static_cast<size_t>(r);
	for (int sb = 0; sb < s_blk; sb++)
		acc += d_split_buf[base + static_cast<size_t>(sb) * 8ULL];
	if (r == 0)
		acc += d_O2[p];
	d_part_out[static_cast<size_t>(p) * 8ULL + static_cast<size_t>(r)] = acc;
}

// Kernel 4b: Stage-1 empirical-Bayes diagnostics (E[p], H[p], V[p]) in exact FP64 (0 B stack spill)
template <bool USE_GAMMA0, bool FOLDED_BF_KF>
__global__ __launch_bounds__(256, 4) void k_evalDefocusDiagnosticsFP64(
	const double * __restrict__ d_P2,
	const double * __restrict__ d_OP,
	const double * __restrict__ d_O2,
	const double * __restrict__ d_gamma0,
	const int * __restrict__ d_part_og,
	const size_t * __restrict__ d_part_offsets,
	const int * __restrict__ d_og_n_active,
	const double * const * __restrict__ d_u2_ptrs,
	const double * const * __restrict__ d_xu2_ptrs,
	const double * const * __restrict__ d_yu2_ptrs,
	const double * const * __restrict__ d_two_xuyu_ptrs,
	const double * const * __restrict__ d_u4_ptrs,
	const double * const * __restrict__ d_goff_ptrs,
	const double * const * __restrict__ d_f_freq_ptrs,
	const double * __restrict__ d_part_params_k1, // [pc * 8]: ph, dz, a1, a2, cs, bf, kf, K1
	double * __restrict__ d_ehv_out,              // [pc * 3]: E, H, V
	int total_particles)
{
	const int p = static_cast<int>(blockIdx.x);
	if (p >= total_particles) return;

	const int og = d_part_og[p];
	const int n_act = d_og_n_active[og];
	const size_t off = d_part_offsets[p];

	const double *p2_arr = d_P2 + off;
	const double *op_arr = d_OP + off;
	const double *ff_arr = d_f_freq_ptrs[og];

	const double *pp = d_part_params_k1 + static_cast<size_t>(p) * 8ULL;
	const double ph = pp[0];
	const double dz = pp[1];
	const double a1 = pp[2];
	const double a2 = pp[3];
	const double cs = pp[4];
	const double bf = pp[5];
	const double kf = pp[6];
	const double K1 = pp[7];

	double e_sum = 0.0;
	double h_sum = 0.0;
	double v_sum = 0.0;

	if constexpr (USE_GAMMA0 && FOLDED_BF_KF)
	{
		const double *g0_arr = d_gamma0 + off;
		const double *u2_arr = d_u2_ptrs[og];
		for (int k = static_cast<int>(threadIdx.x); k < n_act; k += 256)
		{
			const double u2  = __ldg(&u2_arr[k]);
			const double gamma = g0_arr[k] + dz * u2;
			double sg, cg;
			sincos(gamma, &sg, &cg);

			const double p2e = p2_arr[k];
			const double ope = op_arr[k];

			e_sum += sg * (sg * p2e + 2.0 * ope);
			const double tmp = K1 * u2 * cg;
			const double cp2_p2 = (tmp * tmp) * p2e;
			h_sum += cp2_p2;
			v_sum += __ldg(&ff_arr[k]) * cp2_p2;
		}
	}
	else
	{
		const double *xu2_arr = d_xu2_ptrs[og];
		const double *yu2_arr = d_yu2_ptrs[og];
		const double *xy2_arr = d_two_xuyu_ptrs[og];
		const double *u4_arr  = d_u4_ptrs[og];
		const double *goff_arr = (d_goff_ptrs != NULL) ? d_goff_ptrs[og] : NULL;
		const double dz_p_a1 = dz + a1;
		const double dz_m_a1 = dz - a1;
		const bool bf_zero = (bf == 0.0);
		const double neg_bf_4 = -0.25 * bf;

		for (int k = static_cast<int>(threadIdx.x); k < n_act; k += 256)
		{
			const double x2  = __ldg(&xu2_arr[k]);
			const double y2  = __ldg(&yu2_arr[k]);
			const double xy2 = __ldg(&xy2_arr[k]);
			const double u4k = __ldg(&u4_arr[k]);
			const double u2  = x2 + y2;
			const double goff = (goff_arr != NULL) ? __ldg(&goff_arr[k]) : 0.0;

			const double gamma = ph + dz_p_a1 * x2 + a2 * xy2 + dz_m_a1 * y2 + cs * u4k + goff;
			double sg, cg;
			sincos(gamma, &sg, &cg);

			const double p2 = p2_arr[k];
			const double op = op_arr[k];

			if constexpr (FOLDED_BF_KF)
			{
				e_sum += sg * (sg * p2 + 2.0 * op);
				const double tmp = K1 * u2 * cg;
				const double cp2_p2 = (tmp * tmp) * p2;
				h_sum += cp2_p2;
				v_sum += __ldg(&ff_arr[k]) * cp2_p2;
			}
			else
			{
				const double env = bf_zero ? 1.0 : exp(neg_bf_4 * u2);
				const double kf_env = kf * env;
				const double ctfVal = kf_env * (-sg);
				e_sum += ctfVal * (ctfVal * p2 - 2.0 * op);
				const double c_prime = K1 * u2 * kf_env * cg;
				const double cp2_p2 = (c_prime * c_prime) * p2;
				h_sum += cp2_p2;
				v_sum += __ldg(&ff_arr[k]) * cp2_p2;
			}
		}
	}

	const int tid = static_cast<int>(threadIdx.x);
	const int lane = tid & 31;
	const int warp = tid >> 5;
	__shared__ double s_warp[3][8];

	const double ve = warpReduceSumFP64(e_sum);
	const double vh = warpReduceSumFP64(h_sum);
	const double vv = warpReduceSumFP64(v_sum);
	if (lane == 0)
	{
		s_warp[0][warp] = ve;
		s_warp[1][warp] = vh;
		s_warp[2][warp] = vv;
	}
	__syncthreads();

	if (warp == 0)
	{
		const double fe = warpReduceSumFP64((lane < 8) ? s_warp[0][lane] : 0.0);
		const double fh = warpReduceSumFP64((lane < 8) ? s_warp[1][lane] : 0.0);
		const double fv = warpReduceSumFP64((lane < 8) ? s_warp[2][lane] : 0.0);
		if (lane == 0)
		{
			double *out_p = d_ehv_out + static_cast<size_t>(p) * 3ULL;
			out_p[0] = fe + d_O2[p];
			out_p[1] = 2.0 * fh;
			out_p[2] = 2.0 * fv;
		}
	}
}

// Kernel 4c: Exact 1D defocus data cost using sin(gamma) only (for Stage 3A basin escape)
template <bool USE_GAMMA0, bool FOLDED_BF_KF>
__global__ __launch_bounds__(256, 4) void k_evalDefocus1DCostFP64(
	const double * __restrict__ d_P2,
	const double * __restrict__ d_OP,
	const double * __restrict__ d_O2,
	const double * __restrict__ d_gamma0,
	const int * __restrict__ d_part_og,
	const size_t * __restrict__ d_part_offsets,
	const int * __restrict__ d_og_n_active,
	const double * const * __restrict__ d_u2_ptrs,
	const double * const * __restrict__ d_xu2_ptrs,
	const double * const * __restrict__ d_yu2_ptrs,
	const double * const * __restrict__ d_two_xuyu_ptrs,
	const double * const * __restrict__ d_u4_ptrs,
	const double * const * __restrict__ d_goff_ptrs,
	const double * __restrict__ d_part_params, // [pc * 7]
	double * __restrict__ d_cost_out,          // [pc]
	int total_particles)
{
	const int p = static_cast<int>(blockIdx.x);
	if (p >= total_particles) return;

	const int og = d_part_og[p];
	const int n_act = d_og_n_active[og];
	const size_t off = d_part_offsets[p];

	const double *p2_arr = d_P2 + off;
	const double *op_arr = d_OP + off;

	const double *pp = d_part_params + static_cast<size_t>(p) * 7ULL;
	const double dz = pp[1];

	double e_sum = 0.0;
	if constexpr (USE_GAMMA0 && FOLDED_BF_KF)
	{
		const double *g0_arr = d_gamma0 + off;
		const double *u2_arr = d_u2_ptrs[og];
		for (int k = static_cast<int>(threadIdx.x); k < n_act; k += 256)
		{
			const double u2 = __ldg(&u2_arr[k]);
			const double sg = sin(g0_arr[k] + dz * u2);
			e_sum += sg * (sg * p2_arr[k] + 2.0 * op_arr[k]);
		}
	}
	else
	{
		const double *xu2_arr = d_xu2_ptrs[og];
		const double *yu2_arr = d_yu2_ptrs[og];
		const double *xy2_arr = d_two_xuyu_ptrs[og];
		const double *u4_arr  = d_u4_ptrs[og];
		const double *goff_arr = (d_goff_ptrs != NULL) ? d_goff_ptrs[og] : NULL;
		const double ph = pp[0];
		const double a1 = pp[2];
		const double a2 = pp[3];
		const double cs = pp[4];
		const double bf = pp[5];
		const double kf = pp[6];
		const double dz_p_a1 = dz + a1;
		const double dz_m_a1 = dz - a1;
		const bool bf_zero = (bf == 0.0);
		const double neg_bf_4 = -0.25 * bf;

		for (int k = static_cast<int>(threadIdx.x); k < n_act; k += 256)
		{
			const double x2  = __ldg(&xu2_arr[k]);
			const double y2  = __ldg(&yu2_arr[k]);
			const double xy2 = __ldg(&xy2_arr[k]);
			const double u4k = __ldg(&u4_arr[k]);
			const double u2  = x2 + y2;
			const double goff = (goff_arr != NULL) ? __ldg(&goff_arr[k]) : 0.0;

			const double gamma = ph + dz_p_a1 * x2 + a2 * xy2 + dz_m_a1 * y2 + cs * u4k + goff;
			const double sg = sin(gamma);
			if constexpr (FOLDED_BF_KF)
			{
				e_sum += sg * (sg * p2_arr[k] + 2.0 * op_arr[k]);
			}
			else
			{
				const double env = bf_zero ? 1.0 : exp(neg_bf_4 * u2);
				const double ctfVal = kf * env * (-sg);
				e_sum += ctfVal * (ctfVal * p2_arr[k] - 2.0 * op_arr[k]);
			}
		}
	}

	const int tid = static_cast<int>(threadIdx.x);
	const int lane = tid & 31;
	const int warp = tid >> 5;
	__shared__ double s_warp[8];

	double v = warpReduceSumFP64(e_sum);
	if (lane == 0) s_warp[warp] = v;
	__syncthreads();

	if (warp == 0)
	{
		double sum = warpReduceSumFP64((lane < 8) ? s_warp[lane] : 0.0);
		if (lane == 0)
			d_cost_out[p] = sum + d_O2[p];
	}
}

struct Defocus1DState
{
	double dz_cur;
	double f_cur;
	double g_cur;
	double hex_cur;
	double hgn_cur;
	double g0_abs;
	double d_dir;
	double step;
	double dz_eval;
	int iter;
	int ls_iter;
	int phase;
	int conv;
	int done;
};

// Kernel 4d: GPU-resident per-particle 1D safeguarded Newton + Armijo backtracking solver
// for decoupled fpfff mode (Stage 1 MLE and Stage 3A soft prior).
// Collapses ~30-50 host<->GPU syncs/micrograph to 1 sync/micrograph.
template <bool USE_GAMMA0, bool FOLDED_BF_KF>
__global__ __launch_bounds__(256, 4) void k_solveDefocus1DFP64(
	const double * __restrict__ d_P2,
	const double * __restrict__ d_OP,
	const double * __restrict__ d_O2,
	const double * __restrict__ d_gamma0,
	const int * __restrict__ d_part_og,
	const size_t * __restrict__ d_part_offsets,
	const int * __restrict__ d_og_n_active,
	const double * const * __restrict__ d_u2_ptrs,
	const double * const * __restrict__ d_xu2_ptrs,
	const double * const * __restrict__ d_yu2_ptrs,
	const double * const * __restrict__ d_two_xuyu_ptrs,
	const double * const * __restrict__ d_u4_ptrs,
	const double * const * __restrict__ d_goff_ptrs,
	const double * __restrict__ d_part_params,    // [pc * 7]
	const double * __restrict__ d_prior_dz_plane, // [pc] or NULL
	const double * __restrict__ d_prior_alpha,    // [pc] or NULL
	double * __restrict__ d_dz_out,               // [pc]
	int * __restrict__ d_conv_out,                // [pc]
	int total_particles,
	int max_iters,
	double eps_tol)
{
	const int p = static_cast<int>(blockIdx.x);
	if (p >= total_particles) return;

	const int tid = static_cast<int>(threadIdx.x);
	const int lane = tid & 31;
	const int warp = tid >> 5;

	const int og = d_part_og[p];
	const int n_act = d_og_n_active[og];
	const size_t off = d_part_offsets[p];

	const double *p2_arr = d_P2 + off;
	const double *op_arr = d_OP + off;
	const double *g0_arr = USE_GAMMA0 ? (d_gamma0 + off) : NULL;
	const double *u2_arr = USE_GAMMA0 ? d_u2_ptrs[og] : NULL;
	const double *xu2_arr = USE_GAMMA0 ? NULL : d_xu2_ptrs[og];
	const double *yu2_arr = USE_GAMMA0 ? NULL : d_yu2_ptrs[og];
	const double *xy2_arr = USE_GAMMA0 ? NULL : d_two_xuyu_ptrs[og];
	const double *u4_arr  = USE_GAMMA0 ? NULL : d_u4_ptrs[og];
	const double *goff_arr = (!USE_GAMMA0 && d_goff_ptrs != NULL) ? d_goff_ptrs[og] : NULL;

	const double *pp = d_part_params + static_cast<size_t>(p) * 7ULL;
	const double dz_init = pp[1];
	const double ph = USE_GAMMA0 ? 0.0 : pp[0];
	const double a1 = USE_GAMMA0 ? 0.0 : pp[2];
	const double a2 = USE_GAMMA0 ? 0.0 : pp[3];
	const double cs = USE_GAMMA0 ? 0.0 : pp[4];
	const double bf = FOLDED_BF_KF ? 0.0 : pp[5];
	const double kf = FOLDED_BF_KF ? 1.0 : pp[6];
	const bool bf_zero = (bf == 0.0);
	const double neg_bf_4 = -0.25 * bf;

	const double o2_p = d_O2[p];
	const double alpha_p = (d_prior_alpha != NULL) ? d_prior_alpha[p] : 0.0;
	const double dz_plane_p = (d_prior_dz_plane != NULL) ? d_prior_dz_plane[p] : 0.0;

	__shared__ double s_warp[4][8];
	__shared__ Defocus1DState s_st;

	if (tid == 0)
	{
		s_st.dz_cur = dz_init;
		s_st.f_cur = 0.0;
		s_st.g_cur = 0.0;
		s_st.hex_cur = 0.0;
		s_st.hgn_cur = 0.0;
		s_st.g0_abs = 0.0;
		s_st.d_dir = 0.0;
		s_st.step = 1.0;
		s_st.dz_eval = dz_init;
		s_st.iter = 0;
		s_st.ls_iter = 0;
		s_st.phase = 0;
		s_st.conv = 0;
		s_st.done = (max_iters <= 0 || !isfinite(dz_init)) ? 1 : 0;
	}
	__syncthreads();

	while (!s_st.done)
	{
		const double dz = s_st.dz_eval;
		double e_sum = 0.0;
		double g_sum = 0.0;
		double hex_sum = 0.0;
		double hgn_sum = 0.0;

		if constexpr (USE_GAMMA0 && FOLDED_BF_KF)
		{
			for (int k = tid; k < n_act; k += 256)
			{
				const double g0  = g0_arr[k];
				const double u2  = __ldg(&u2_arr[k]);
				const double p2e = p2_arr[k];
				const double ope = op_arr[k];

				const double gamma = g0 + dz * u2;
				double sg, cg;
				sincos(gamma, &sg, &cg);

				const double t = sg * p2e + ope;
				e_sum += sg * (t + ope);
				const double cg_u2 = cg * u2;
				g_sum += t * cg_u2;
				hex_sum += ((cg * cg - sg * sg) * p2e - sg * ope) * (u2 * u2);
				hgn_sum += (cg_u2 * cg_u2) * p2e;
			}
		}
		else
		{
			const double dz_p_a1 = dz + a1;
			const double dz_m_a1 = dz - a1;
			for (int k = tid; k < n_act; k += 256)
			{
				const double x2  = __ldg(&xu2_arr[k]);
				const double y2  = __ldg(&yu2_arr[k]);
				const double xy2 = __ldg(&xy2_arr[k]);
				const double u4k = __ldg(&u4_arr[k]);
				const double u2  = x2 + y2;
				const double goff = (goff_arr != NULL) ? __ldg(&goff_arr[k]) : 0.0;

				const double gamma = ph + dz_p_a1 * x2 + a2 * xy2 + dz_m_a1 * y2 + cs * u4k + goff;
				double sg, cg;
				sincos(gamma, &sg, &cg);

				double p2e = p2_arr[k];
				double ope = op_arr[k];
				if constexpr (!FOLDED_BF_KF)
				{
					const double env = bf_zero ? 1.0 : exp(neg_bf_4 * u2);
					const double kf_env = kf * env;
					p2e *= (kf_env * kf_env);
					ope *= kf_env;
				}

				const double t = sg * p2e + ope;
				e_sum += sg * (t + ope);
				const double cg_u2 = cg * u2;
				g_sum += t * cg_u2;
				hex_sum += ((cg * cg - sg * sg) * p2e - sg * ope) * (u2 * u2);
				hgn_sum += (cg_u2 * cg_u2) * p2e;
			}
		}

		const double ve  = warpReduceSumFP64(e_sum);
		const double vg  = warpReduceSumFP64(g_sum);
		const double vhx = warpReduceSumFP64(hex_sum);
		const double vhn = warpReduceSumFP64(hgn_sum);
		if (lane == 0)
		{
			s_warp[0][warp] = ve;
			s_warp[1][warp] = vg;
			s_warp[2][warp] = vhx;
			s_warp[3][warp] = vhn;
		}
		__syncthreads();

		if (warp == 0)
		{
			const double fe  = warpReduceSumFP64((lane < 8) ? s_warp[0][lane] : 0.0);
			const double fg  = warpReduceSumFP64((lane < 8) ? s_warp[1][lane] : 0.0);
			const double fhx = warpReduceSumFP64((lane < 8) ? s_warp[2][lane] : 0.0);
			const double fhn = warpReduceSumFP64((lane < 8) ? s_warp[3][lane] : 0.0);

			if (lane == 0)
			{
				double f_val = fe + o2_p;
				double g_val = 2.0 * fg;
				double hex_val = 2.0 * fhx;
				double hgn_val = 2.0 * fhn;
				if (alpha_p > 0.0)
				{
					const double diff = dz - dz_plane_p;
					f_val   += 0.5 * alpha_p * diff * diff;
					g_val   += alpha_p * diff;
					hex_val += alpha_p;
					hgn_val += alpha_p;
				}

				const bool finite_ok = isfinite(f_val) && isfinite(g_val) && isfinite(hex_val) && isfinite(hgn_val);

				if (s_st.phase == 0)
				{
					if (!finite_ok)
					{
						s_st.conv = 0;
						s_st.done = 1;
					}
					else
					{
						s_st.f_cur = f_val;
						s_st.g_cur = g_val;
						s_st.hex_cur = hex_val;
						s_st.hgn_cur = hgn_val;
						s_st.g0_abs = fabs(g_val);

						const double base_tol = eps_tol * fmax(1.0, fabs(s_st.dz_cur));
						if (s_st.g0_abs == 0.0 ||
						    (alpha_p <= 0.0 && s_st.g0_abs <= base_tol &&
						     (hex_val <= 0.0 || s_st.g0_abs <= 1e-5 * hex_val)))
						{
							s_st.conv = 1;
							s_st.done = 1;
						}
						else
						{
							const double curv = (hex_val > 1e-3 * hgn_val && hex_val > 0.0)
							                  ? hex_val
							                  : fmax(hgn_val, 1e-30);
							double d = -g_val / curv;
							const double max_step = 20.0;
							if (fabs(d) > max_step) d = copysign(max_step, d);
							if (!(g_val * d < 0.0) || !isfinite(d)) d = (g_val > 0.0) ? -1.0 : 1.0;

							s_st.d_dir = d;
							s_st.step = 1.0;
							s_st.ls_iter = 0;
							s_st.phase = 1;
							s_st.dz_eval = s_st.dz_cur + s_st.d_dir;
						}
					}
				}
				else // s_st.phase == 1 (Armijo backtracking line search)
				{
					const double dg0 = s_st.g_cur * s_st.d_dir;
					const bool armijo_ok = finite_ok && (f_val <= s_st.f_cur + 1e-4 * s_st.step * dg0);
					const bool floor_ok = finite_ok && (f_val <= s_st.f_cur)
					                   && (fabs(g_val) < 0.5 * fabs(s_st.g_cur)) && (s_st.step <= 1e-4);

					if (armijo_ok || floor_ok)
					{
						const double dx_abs = fabs(s_st.step * s_st.d_dir);
						s_st.dz_cur = s_st.dz_eval;
						s_st.f_cur = f_val;
						s_st.g_cur = g_val;
						s_st.hex_cur = hex_val;
						s_st.hgn_cur = hgn_val;
						s_st.iter++;

						const double cur_base_tol = eps_tol * fmax(1.0, fabs(s_st.dz_cur));
						const double cur_g_tol = (alpha_p > 0.0 && s_st.g0_abs > 0.0)
						                       ? fmin(cur_base_tol, fmax(1e-18, 1e-5 * s_st.g0_abs))
						                       : cur_base_tol;
						const bool grad_ok = (fabs(g_val) <= cur_g_tol);
						const bool step_ok = (hex_val > 0.0)
						                   ? (fabs(g_val) <= 1e-5 * hex_val || dx_abs <= 1e-6)
						                   : (dx_abs <= 1e-6);

						if (grad_ok && step_ok)
						{
							s_st.conv = 1;
							s_st.done = 1;
						}
						else if (s_st.iter >= max_iters)
						{
							const bool near_ok = (fabs(g_val) <= 1e-9 * fmax(1.0, fabs(s_st.dz_cur)))
							                  && (hex_val <= 0.0 || fabs(g_val) <= 1e-4 * hex_val);
							s_st.conv = near_ok ? 1 : 0;
							s_st.done = 1;
						}
						else
						{
							const double curv = (hex_val > 1e-3 * hgn_val && hex_val > 0.0)
							                  ? hex_val
							                  : fmax(hgn_val, 1e-30);
							double d = -g_val / curv;
							const double max_step = 20.0;
							if (fabs(d) > max_step) d = copysign(max_step, d);
							if (!(g_val * d < 0.0) || !isfinite(d)) d = (g_val > 0.0) ? -1.0 : 1.0;

							s_st.d_dir = d;
							s_st.step = 1.0;
							s_st.ls_iter = 0;
							s_st.dz_eval = s_st.dz_cur + s_st.d_dir;
						}
					}
					else
					{
						s_st.ls_iter++;
						double next_step = 0.5 * s_st.step;
						if (finite_ok)
						{
							const double denom = 2.0 * (f_val - s_st.f_cur - s_st.step * dg0);
							if (denom > 0.0 && isfinite(denom))
							{
								const double sq = -(dg0 * s_st.step * s_st.step) / denom;
								if (isfinite(sq))
									next_step = fmin(0.5 * s_st.step, fmax(0.1 * s_st.step, sq));
							}
						}
						s_st.step = next_step;

						if (s_st.ls_iter >= 25 ||
						    fabs(s_st.step * s_st.d_dir) <= 1e-14 * fmax(1.0, fabs(s_st.dz_cur)))
						{
							const bool near_ok = (fabs(s_st.g_cur) <= 1e-9 * fmax(1.0, fabs(s_st.dz_cur)))
							                  && (s_st.hex_cur <= 0.0 || fabs(s_st.g_cur) <= 1e-4 * s_st.hex_cur);
							s_st.conv = near_ok ? 1 : 0;
							s_st.done = 1;
						}
						else
						{
							s_st.dz_eval = s_st.dz_cur + s_st.step * s_st.d_dir;
						}
					}
				}
			}
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		d_dz_out[p] = s_st.dz_cur;
		d_conv_out[p] = s_st.conv;
	}
}

// Kernel 5: Fused FP64 Tilt accumulation (exact match to TiltHelper::updateTiltShift)
__global__ void k_accumulateTiltFP64(
	const cufftDoubleComplex * __restrict__ d_obs,
	const cufftDoubleComplex * __restrict__ d_predNT,
	const CudaCtfParticleParams * __restrict__ d_params,
	const double * const * __restrict__ d_gamma_ptrs,
	const int * __restrict__ d_og_has_mag,
	const double * __restrict__ d_og_mag,
	cufftDoubleComplex * const * __restrict__ d_tilt_xy_ptrs,
	double * const * __restrict__ d_tilt_w_ptrs,
	int n_particles,
	int box_size,
	int sh)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= n_particles) return;

	const int idx2d = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int n2d = box_size * sh;
	if (idx2d >= n2d) return;

	const int yi = idx2d / sh;
	const int xi = idx2d - yi * sh;
	const CudaCtfParticleParams &p = d_params[b];
	const int og = p.og_idx;

	const size_t flat = static_cast<size_t>(b) * static_cast<size_t>(n2d) + static_cast<size_t>(idx2d);
	const cufftDoubleComplex vx = d_predNT[flat];
	const cufftDoubleComplex vy = d_obs[flat];

	const double c = eval_ctf_fp64(p, xi, yi, box_size, sh, idx2d, d_gamma_ptrs, d_og_has_mag, d_og_mag);

	// c * vx.conj() * vy
	const double xy_re = c * (vx.x * vy.x + vx.y * vy.y);
	const double xy_im = c * (vx.x * vy.y - vx.y * vy.x);
	const double w_val = c * c * (vx.x * vx.x + vx.y * vx.y);

	cufftDoubleComplex *dst_xy = d_tilt_xy_ptrs[og];
	double *dst_w = d_tilt_w_ptrs[og];
	ctf_atomic_add_double(&dst_xy[idx2d].x, xy_re);
	ctf_atomic_add_double(&dst_xy[idx2d].y, xy_im);
	ctf_atomic_add_double(&dst_w[idx2d], w_val);
}

// Kernel 6: Fused FP64 Symmetric Aberration accumulation (exact match to AberrationEstimator::processMicrograph)
__global__ void k_accumulateAberrFP64(
	const cufftDoubleComplex * __restrict__ d_obs,
	const cufftDoubleComplex * __restrict__ d_predT,
	const CudaCtfParticleParams * __restrict__ d_params,
	const int * __restrict__ d_og_has_mag,
	const double * __restrict__ d_og_mag,
	double * const * __restrict__ d_aberr_ptrs, // per og: 5 * n2d doubles (Axx, Axy, Ayy, bx, by)
	int n_particles,
	int box_size,
	int sh)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= n_particles) return;

	const int idx2d = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int n2d = box_size * sh;
	if (idx2d >= n2d) return;

	const int yi = idx2d / sh;
	const int xi = idx2d - yi * sh;
	const CudaCtfParticleParams &p = d_params[b];
	const int og = p.og_idx;

	// Exact Nyquist convention from aberration_estimator.cpp:112: yf = (y < sh) ? y : y - s
	const int yf = (yi < sh) ? yi : (yi - box_size);
	double fx = static_cast<double>(xi) * p.inv_s_angpix;
	double fy = static_cast<double>(yf) * p.inv_s_angpix;

	if (d_og_has_mag != NULL && d_og_has_mag[og])
	{
		const double *M = &d_og_mag[static_cast<size_t>(og) * 4];
		const double xd = M[0] * fx + M[1] * fy;
		const double yd = M[2] * fx + M[3] * fy;
		fx = xd;
		fy = yd;
	}

	const double u2 = fx * fx + fy * fy;
	const double gamma_i = p.K1_Axx * fx * fx + p.K1_2Axy * fx * fy + p.K1_Ayy * fy * fy
	                     + p.K2 * (u2 * u2) + p.gamma_const;
	double sg, cg;
	sincos(gamma_i, &sg, &cg);

	const size_t flat = static_cast<size_t>(b) * static_cast<size_t>(n2d) + static_cast<size_t>(idx2d);
	const cufftDoubleComplex zobs = d_obs[flat];
	const cufftDoubleComplex zprd = d_predT[flat];

	const double zz = zobs.x * zprd.x + zobs.y * zprd.y;
	const double nr = zprd.x * zprd.x + zprd.y * zprd.y;

	double *base = d_aberr_ptrs[og];
	const size_t n2d_s = static_cast<size_t>(n2d);
	ctf_atomic_add_double(&base[0 * n2d_s + static_cast<size_t>(idx2d)], nr * sg * sg);
	ctf_atomic_add_double(&base[1 * n2d_s + static_cast<size_t>(idx2d)], nr * cg * sg);
	ctf_atomic_add_double(&base[2 * n2d_s + static_cast<size_t>(idx2d)], nr * cg * cg);
	ctf_atomic_add_double(&base[3 * n2d_s + static_cast<size_t>(idx2d)], -zz * sg);
	ctf_atomic_add_double(&base[4 * n2d_s + static_cast<size_t>(idx2d)], -zz * cg);
}

// Kernel 7: Fused FP64 3D trilinear projectGradient (Opposite half, exact (-re, +im) Friedel
// sign & x^2+y^2 <= sh^2) + MagnificationHelper::updateScaleFreq accumulation
__global__ void k_accumulateMagFP64(
	const cufftDoubleComplex * __restrict__ d_proj0,
	const cufftDoubleComplex * __restrict__ d_proj1,
	const cufftDoubleComplex * __restrict__ d_obs,
	const cufftDoubleComplex * __restrict__ d_predT,
	const CudaCtfParticleParams * __restrict__ d_params,
	const double * const * __restrict__ d_gamma_ptrs,
	const cufftDoubleComplex * const * __restrict__ d_phase_ptrs,
	const double * const * __restrict__ d_mtf_ptrs,
	const int * __restrict__ d_og_has_mag,
	const double * __restrict__ d_og_mag,
	double * const * __restrict__ d_mag_ptrs, // per og: n2d * 5 doubles (Equation2x2 layout)
	int n_particles,
	int box_size,
	int sh,
	int vol_xdim,
	int vol_ydim,
	int vol_zdim,
	int vol_start_y,
	int vol_start_z)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= n_particles) return;

	const int idx2d = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int n2d = box_size * sh;
	if (idx2d >= n2d) return;

	const int yi = idx2d / sh;
	const int xi = idx2d - yi * sh;
	const double x = static_cast<double>(xi);
	const double y = (yi < sh) ? static_cast<double>(yi) : static_cast<double>(yi - box_size);

	// Exact radius condition from Projector::projectGradient: x^2 + y^2 <= sh^2 (NO r_ref_2 check!)
	if (x * x + y * y > static_cast<double>(sh) * static_cast<double>(sh))
		return;

	const CudaCtfParticleParams &p = d_params[b];

	double xp = p.a00 * x + p.a01 * y;
	double yp = p.a10 * x + p.a11 * y;
	double zp = p.a20 * x + p.a21 * y;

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

	if (x0 < 0 || x1 >= vol_xdim || y0 < 0 || y1 >= vol_ydim || z0 < 0 || z1 >= vol_zdim)
		return;

	// Opposite half-map (1 - randSubset) matching ctf_refiner.cpp:332
	const cufftDoubleComplex *vol = (p.half_idx == 0) ? d_proj1 : d_proj0;
	const size_t xs = static_cast<size_t>(vol_xdim);
	const size_t ys = static_cast<size_t>(vol_ydim);

	const size_t z0y0 = (static_cast<size_t>(z0) * ys + static_cast<size_t>(y0)) * xs;
	const size_t z0y1 = (static_cast<size_t>(z0) * ys + static_cast<size_t>(y1)) * xs;
	const size_t z1y0 = (static_cast<size_t>(z1) * ys + static_cast<size_t>(y0)) * xs;
	const size_t z1y1 = (static_cast<size_t>(z1) * ys + static_cast<size_t>(y1)) * xs;

	const cufftDoubleComplex v000 = ldg_cpx(&vol[z0y0 + static_cast<size_t>(x0)]);
	const cufftDoubleComplex v001 = ldg_cpx(&vol[z0y0 + static_cast<size_t>(x1)]);
	const cufftDoubleComplex v010 = ldg_cpx(&vol[z0y1 + static_cast<size_t>(x0)]);
	const cufftDoubleComplex v011 = ldg_cpx(&vol[z0y1 + static_cast<size_t>(x1)]);
	const cufftDoubleComplex v100 = ldg_cpx(&vol[z1y0 + static_cast<size_t>(x0)]);
	const cufftDoubleComplex v101 = ldg_cpx(&vol[z1y0 + static_cast<size_t>(x1)]);
	const cufftDoubleComplex v110 = ldg_cpx(&vol[z1y1 + static_cast<size_t>(x0)]);
	const cufftDoubleComplex v111 = ldg_cpx(&vol[z1y1 + static_cast<size_t>(x1)]);

	const cufftDoubleComplex v00 = lin_interp_cpx(fx, v000, v001);
	const cufftDoubleComplex v10 = lin_interp_cpx(fx, v100, v101);
	const cufftDoubleComplex v01 = lin_interp_cpx(fx, v010, v011);
	const cufftDoubleComplex v11 = lin_interp_cpx(fx, v110, v111);

	const cufftDoubleComplex v0 = lin_interp_cpx(fy, v00, v01);
	const cufftDoubleComplex v1 = lin_interp_cpx(fy, v10, v11);

	const cufftDoubleComplex v00_dx = sub_cpx(v001, v000);
	const cufftDoubleComplex v10_dx = sub_cpx(v101, v100);
	const cufftDoubleComplex v01_dx = sub_cpx(v011, v010);
	const cufftDoubleComplex v11_dx = sub_cpx(v111, v110);
	const cufftDoubleComplex v0_dx = lin_interp_cpx(fy, v00_dx, v01_dx);
	const cufftDoubleComplex v1_dx = lin_interp_cpx(fy, v10_dx, v11_dx);
	cufftDoubleComplex v_dx = lin_interp_cpx(fz, v0_dx, v1_dx);

	const cufftDoubleComplex v0_dy = sub_cpx(v01, v00);
	const cufftDoubleComplex v1_dy = sub_cpx(v11, v10);
	cufftDoubleComplex v_dy = lin_interp_cpx(fz, v0_dy, v1_dy);

	cufftDoubleComplex v_dz = sub_cpx(v1, v0);

	// Exact Friedel gradient sign from Projector::projectGradient: -(g).conj() = (-re, +im)
	if (is_neg_x)
	{
		v_dx.x = -v_dx.x;
		v_dy.x = -v_dy.x;
		v_dz.x = -v_dz.x;
	}

	cufftDoubleComplex gx, gy;
	gx.x = p.a00 * v_dx.x + p.a10 * v_dy.x + p.a20 * v_dz.x;
	gx.y = p.a00 * v_dx.y + p.a10 * v_dy.y + p.a20 * v_dz.y;
	gy.x = p.a01 * v_dx.x + p.a11 * v_dy.x + p.a21 * v_dz.x;
	gy.y = p.a01 * v_dx.y + p.a11 * v_dy.y + p.a21 * v_dz.y;

	const int og = p.og_idx;
	if (d_phase_ptrs != NULL)
	{
		const cufftDoubleComplex *corr_arr = d_phase_ptrs[og];
		if (corr_arr != NULL)
		{
			const cufftDoubleComplex corr = ldg_cpx(&corr_arr[idx2d]);
			gx = mul_cpx(gx, corr);
			gy = mul_cpx(gy, corr);
		}
	}
	if (d_mtf_ptrs != NULL)
	{
		const double *mtf_arr = d_mtf_ptrs[og];
		if (mtf_arr != NULL)
		{
			const double m = __ldg(&mtf_arr[idx2d]);
			gx.x *= m; gx.y *= m;
			gy.x *= m; gy.y *= m;
		}
	}

	const double c = eval_ctf_fp64(p, xi, yi, box_size, sh, idx2d, d_gamma_ptrs, d_og_has_mag, d_og_mag);

	const size_t flat = static_cast<size_t>(b) * static_cast<size_t>(n2d) + static_cast<size_t>(idx2d);
	const cufftDoubleComplex vx = d_predT[flat];
	const cufftDoubleComplex vy = d_obs[flat];

	const double cc = c * c;
	const double dr = vy.x - c * vx.x;
	const double di = vy.y - c * vx.y;

	const double axx = cc * (gx.x * gx.x + gx.y * gx.y);
	const double axy = cc * (gx.x * gy.x + gx.y * gy.y);
	const double ayy = cc * (gy.x * gy.x + gy.y * gy.y);
	const double bx  = c * (gx.x * dr + gx.y * di);
	const double by  = c * (gy.x * dr + gy.y * di);

	double *dst = d_mag_ptrs[og] + static_cast<size_t>(idx2d) * 5;
	ctf_atomic_add_double(&dst[0], axx);
	ctf_atomic_add_double(&dst[1], axy);
	ctf_atomic_add_double(&dst[2], ayy);
	ctf_atomic_add_double(&dst[3], bx);
	ctf_atomic_add_double(&dst[4], by);
}

// Kernel 5-opt: Zero-atomic pixel-stationary FP64 Tilt accumulation.
// Thread owns idx2d exclusively, loops ascending b=0..n_particles-1 in FP64 registers,
// computes pixel-invariant (xi, yi, fx, fy, u2, gamma_off[idx2d]) once per unique og,
// and flushes on og transition & loop end (exact deterministic Stock order, ZERO atomics).
__global__ __launch_bounds__(256, 2) void k_accumulateTiltPixelStationaryFP64(
	const cufftDoubleComplex * __restrict__ d_obs,
	const cufftDoubleComplex * __restrict__ d_predNT,
	const CudaCtfParticleParams * __restrict__ d_params,
	const double * const * __restrict__ d_gamma_ptrs,
	const int * __restrict__ d_og_has_mag,
	const double * __restrict__ d_og_mag,
	cufftDoubleComplex * const * __restrict__ d_tilt_xy_ptrs,
	double * const * __restrict__ d_tilt_w_ptrs,
	int n_particles,
	int box_size,
	int sh)
{
	const int idx2d = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int n2d = box_size * sh;
	if (idx2d >= n2d) return;

	const int yi = idx2d / sh;
	const int xi = idx2d - yi * sh;
	const int y_log = (yi <= box_size / 2) ? yi : (yi - box_size);
	const double dxi = static_cast<double>(xi);
	const double dy_log = static_cast<double>(y_log);

	int cur_og = -1;
	double cur_inv_s_ap = -1.0;
	double fx2 = 0.0, fxfy = 0.0, fy2 = 0.0, u2 = 0.0, u4 = 0.0;
	double goff_cur = 0.0;
	double d0_cur = 0.0;
	bool d0_valid = false;
	int has_mag_cur = 0;
	double m00_cur = 1.0, m01_cur = 0.0, m10_cur = 0.0, m11_cur = 1.0;

	double acc_xy_re = 0.0;
	double acc_xy_im = 0.0;
	double acc_w = 0.0;

	for (int b = 0; b < n_particles; b++)
	{
		const CudaCtfParticleParams p = d_params[b];
		const int og = p.og_idx;
		if (og != cur_og)
		{
			if (cur_og >= 0)
			{
				cufftDoubleComplex *dst_xy = d_tilt_xy_ptrs[cur_og];
				double *dst_w = d_tilt_w_ptrs[cur_og];
				dst_xy[idx2d].x += acc_xy_re;
				dst_xy[idx2d].y += acc_xy_im;
				dst_w[idx2d]    += acc_w;
				acc_xy_re = 0.0;
				acc_xy_im = 0.0;
				acc_w = 0.0;
			}
			cur_og = og;
			const double *g_arr = (d_gamma_ptrs != NULL) ? d_gamma_ptrs[og] : NULL;
			goff_cur = (g_arr != NULL) ? __ldg(&g_arr[idx2d]) : 0.0;
			has_mag_cur = (d_og_has_mag != NULL) ? d_og_has_mag[og] : 0;
			if (has_mag_cur)
			{
				const double *M = &d_og_mag[static_cast<size_t>(og) * 4ULL];
				m00_cur = M[0]; m01_cur = M[1];
				m10_cur = M[2]; m11_cur = M[3];
			}
			cur_inv_s_ap = -1.0; // force frequency recompute for new og
		}

		if (p.inv_s_angpix != cur_inv_s_ap)
		{
			cur_inv_s_ap = p.inv_s_angpix;
			double fx = dxi * cur_inv_s_ap;
			double fy = dy_log * cur_inv_s_ap;
			if (has_mag_cur)
			{
				const double xd = m00_cur * fx + m01_cur * fy;
				const double yd = m10_cur * fx + m11_cur * fy;
				fx = xd;
				fy = yd;
			}
			fx2 = fx * fx;
			fxfy = fx * fy;
			fy2 = fy * fy;
			u2 = fx2 + fy2;
			u4 = u2 * u2;
			d0_valid = false;
		}

		double gamma = p.K1_Axx * fx2 + p.K1_2Axy * fxfy + p.K1_Ayy * fy2
		             + p.K2 * u4 + p.gamma_const + goff_cur;
		double c = -sin(gamma);

		if (p.dose >= 0.0)
		{
			if (u2 > 0.0)
			{
				if (!d0_valid)
				{
					d0_cur = 0.245 * pow(u2, -0.8325) + 2.81;
					d0_valid = true;
				}
				c *= exp(-0.5 * p.dose / d0_cur);
			}
		}
		else if (p.K4 != 0.0)
		{
			c *= exp(p.K4 * u2);
		}

		c *= p.scale;
		if (fabs(c) < 1e-8)
			c = (c >= 0.0) ? 1e-8 : -1e-8;

		const size_t flat = static_cast<size_t>(b) * static_cast<size_t>(n2d) + static_cast<size_t>(idx2d);
		const cufftDoubleComplex vx = d_predNT[flat];
		const cufftDoubleComplex vy = d_obs[flat];

		acc_xy_re += c * (vx.x * vy.x + vx.y * vy.y);
		acc_xy_im += c * (vx.x * vy.y - vx.y * vy.x);
		acc_w     += c * c * (vx.x * vx.x + vx.y * vx.y);
	}

	if (cur_og >= 0)
	{
		cufftDoubleComplex *dst_xy = d_tilt_xy_ptrs[cur_og];
		double *dst_w = d_tilt_w_ptrs[cur_og];
		dst_xy[idx2d].x += acc_xy_re;
		dst_xy[idx2d].y += acc_xy_im;
		dst_w[idx2d]    += acc_w;
	}
}

// Kernel 6-opt: Zero-atomic pixel-stationary FP64 Symmetric Aberration accumulation.
__global__ __launch_bounds__(256, 2) void k_accumulateAberrPixelStationaryFP64(
	const cufftDoubleComplex * __restrict__ d_obs,
	const cufftDoubleComplex * __restrict__ d_predT,
	const CudaCtfParticleParams * __restrict__ d_params,
	const int * __restrict__ d_og_has_mag,
	const double * __restrict__ d_og_mag,
	double * const * __restrict__ d_aberr_ptrs,
	int n_particles,
	int box_size,
	int sh)
{
	const int idx2d = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int n2d = box_size * sh;
	if (idx2d >= n2d) return;

	const int yi = idx2d / sh;
	const int xi = idx2d - yi * sh;
	const int yf = (yi < sh) ? yi : (yi - box_size);
	const double dxi = static_cast<double>(xi);
	const double dyf = static_cast<double>(yf);
	const size_t n2d_s = static_cast<size_t>(n2d);

	int cur_og = -1;
	double cur_inv_s_ap = -1.0;
	double fx2 = 0.0, fxfy = 0.0, fy2 = 0.0, u4 = 0.0;
	int has_mag_cur = 0;
	double m00_cur = 1.0, m01_cur = 0.0, m10_cur = 0.0, m11_cur = 1.0;

	double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0, acc4 = 0.0;

	for (int b = 0; b < n_particles; b++)
	{
		const CudaCtfParticleParams p = d_params[b];
		const int og = p.og_idx;
		if (og != cur_og)
		{
			if (cur_og >= 0)
			{
				double *base = d_aberr_ptrs[cur_og];
				base[0 * n2d_s + static_cast<size_t>(idx2d)] += acc0;
				base[1 * n2d_s + static_cast<size_t>(idx2d)] += acc1;
				base[2 * n2d_s + static_cast<size_t>(idx2d)] += acc2;
				base[3 * n2d_s + static_cast<size_t>(idx2d)] += acc3;
				base[4 * n2d_s + static_cast<size_t>(idx2d)] += acc4;
				acc0 = 0.0; acc1 = 0.0; acc2 = 0.0; acc3 = 0.0; acc4 = 0.0;
			}
			cur_og = og;
			has_mag_cur = (d_og_has_mag != NULL) ? d_og_has_mag[og] : 0;
			if (has_mag_cur)
			{
				const double *M = &d_og_mag[static_cast<size_t>(og) * 4ULL];
				m00_cur = M[0]; m01_cur = M[1];
				m10_cur = M[2]; m11_cur = M[3];
			}
			cur_inv_s_ap = -1.0;
		}

		if (p.inv_s_angpix != cur_inv_s_ap)
		{
			cur_inv_s_ap = p.inv_s_angpix;
			double fx = dxi * cur_inv_s_ap;
			double fy = dyf * cur_inv_s_ap;
			if (has_mag_cur)
			{
				const double xd = m00_cur * fx + m01_cur * fy;
				const double yd = m10_cur * fx + m11_cur * fy;
				fx = xd;
				fy = yd;
			}
			fx2 = fx * fx;
			fxfy = fx * fy;
			fy2 = fy * fy;
			const double u2 = fx2 + fy2;
			u4 = u2 * u2;
		}

		const double gamma_i = p.K1_Axx * fx2 + p.K1_2Axy * fxfy + p.K1_Ayy * fy2
		                     + p.K2 * u4 + p.gamma_const;
		double sg, cg;
		sincos(gamma_i, &sg, &cg);

		const size_t flat = static_cast<size_t>(b) * n2d_s + static_cast<size_t>(idx2d);
		const cufftDoubleComplex zobs = d_obs[flat];
		const cufftDoubleComplex zprd = d_predT[flat];

		const double zz = zobs.x * zprd.x + zobs.y * zprd.y;
		const double nr = zprd.x * zprd.x + zprd.y * zprd.y;

		acc0 += nr * sg * sg;
		acc1 += nr * cg * sg;
		acc2 += nr * cg * cg;
		acc3 += -zz * sg;
		acc4 += -zz * cg;
	}

	if (cur_og >= 0)
	{
		double *base = d_aberr_ptrs[cur_og];
		base[0 * n2d_s + static_cast<size_t>(idx2d)] += acc0;
		base[1 * n2d_s + static_cast<size_t>(idx2d)] += acc1;
		base[2 * n2d_s + static_cast<size_t>(idx2d)] += acc2;
		base[3 * n2d_s + static_cast<size_t>(idx2d)] += acc3;
		base[4 * n2d_s + static_cast<size_t>(idx2d)] += acc4;
	}
}

// Kernel 7-opt: Zero-atomic pixel-stationary FP64 3D trilinear projectGradient + Magnification accumulation.
__global__ __launch_bounds__(256, 2) void k_accumulateMagPixelStationaryFP64(
	const cufftDoubleComplex * __restrict__ d_proj0,
	const cufftDoubleComplex * __restrict__ d_proj1,
	const cufftDoubleComplex * __restrict__ d_obs,
	const cufftDoubleComplex * __restrict__ d_predT,
	const CudaCtfParticleParams * __restrict__ d_params,
	const double * const * __restrict__ d_gamma_ptrs,
	const cufftDoubleComplex * const * __restrict__ d_phase_ptrs,
	const double * const * __restrict__ d_mtf_ptrs,
	const int * __restrict__ d_og_has_mag,
	const double * __restrict__ d_og_mag,
	double * const * __restrict__ d_mag_ptrs,
	int n_particles,
	int box_size,
	int sh,
	int vol_xdim,
	int vol_ydim,
	int vol_zdim,
	int vol_start_y,
	int vol_start_z)
{
	const int idx2d = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int n2d = box_size * sh;
	if (idx2d >= n2d) return;

	const int yi = idx2d / sh;
	const int xi = idx2d - yi * sh;
	const double x = static_cast<double>(xi);
	const double y = (yi < sh) ? static_cast<double>(yi) : static_cast<double>(yi - box_size);

	if (x * x + y * y > static_cast<double>(sh) * static_cast<double>(sh))
		return;

	const int y_log = (yi <= box_size / 2) ? yi : (yi - box_size);
	const double dy_log = static_cast<double>(y_log);
	const size_t xs = static_cast<size_t>(vol_xdim);
	const size_t ys = static_cast<size_t>(vol_ydim);

	int cur_og = -1;
	double cur_inv_s_ap = -1.0;
	double fx2 = 0.0, fxfy = 0.0, fy2 = 0.0, u2 = 0.0, u4 = 0.0;
	double goff_cur = 0.0;
	double d0_cur = 0.0;
	bool d0_valid = false;
	int has_mag_cur = 0;
	double m00_cur = 1.0, m01_cur = 0.0, m10_cur = 0.0, m11_cur = 1.0;
	bool has_corr_cur = false;
	cufftDoubleComplex corr_cur = {1.0, 0.0};
	bool has_mtf_cur = false;
	double mtf_cur = 1.0;

	double acc_axx = 0.0, acc_axy = 0.0, acc_ayy = 0.0, acc_bx = 0.0, acc_by = 0.0;
	bool has_accum = false;

	for (int b = 0; b < n_particles; b++)
	{
		const CudaCtfParticleParams p = d_params[b];
		const int og = p.og_idx;
		if (og != cur_og)
		{
			if (cur_og >= 0 && has_accum)
			{
				double *dst = d_mag_ptrs[cur_og] + static_cast<size_t>(idx2d) * 5ULL;
				dst[0] += acc_axx;
				dst[1] += acc_axy;
				dst[2] += acc_ayy;
				dst[3] += acc_bx;
				dst[4] += acc_by;
				acc_axx = 0.0; acc_axy = 0.0; acc_ayy = 0.0; acc_bx = 0.0; acc_by = 0.0;
				has_accum = false;
			}
			cur_og = og;
			const double *g_arr = (d_gamma_ptrs != NULL) ? d_gamma_ptrs[og] : NULL;
			goff_cur = (g_arr != NULL) ? __ldg(&g_arr[idx2d]) : 0.0;
			const cufftDoubleComplex *corr_arr = (d_phase_ptrs != NULL) ? d_phase_ptrs[og] : NULL;
			has_corr_cur = (corr_arr != NULL);
			if (has_corr_cur) corr_cur = ldg_cpx(&corr_arr[idx2d]);
			const double *mtf_arr = (d_mtf_ptrs != NULL) ? d_mtf_ptrs[og] : NULL;
			has_mtf_cur = (mtf_arr != NULL);
			if (has_mtf_cur) mtf_cur = __ldg(&mtf_arr[idx2d]);
			has_mag_cur = (d_og_has_mag != NULL) ? d_og_has_mag[og] : 0;
			if (has_mag_cur)
			{
				const double *M = &d_og_mag[static_cast<size_t>(og) * 4ULL];
				m00_cur = M[0]; m01_cur = M[1];
				m10_cur = M[2]; m11_cur = M[3];
			}
			cur_inv_s_ap = -1.0;
		}

		double xp = p.a00 * x + p.a01 * y;
		double yp = p.a10 * x + p.a11 * y;
		double zp = p.a20 * x + p.a21 * y;

		const bool is_neg_x = (xp < 0.0);
		if (is_neg_x)
		{
			xp = -xp;
			yp = -yp;
			zp = -zp;
		}

		const double x_fl = floor(xp);
		const int x0 = static_cast<int>(x_fl);
		const double fx_i = xp - x_fl;
		const int x1 = x0 + 1;

		const double y_fl = floor(yp);
		const double fy_i = yp - y_fl;
		const int y0 = static_cast<int>(y_fl) - vol_start_y;
		const int y1 = y0 + 1;

		const double z_fl = floor(zp);
		const double fz_i = zp - z_fl;
		const int z0 = static_cast<int>(z_fl) - vol_start_z;
		const int z1 = z0 + 1;

		if (x0 < 0 || x1 >= vol_xdim || y0 < 0 || y1 >= vol_ydim || z0 < 0 || z1 >= vol_zdim)
			continue;

		const cufftDoubleComplex *vol = (p.half_idx == 0) ? d_proj1 : d_proj0;

		const size_t z0y0 = (static_cast<size_t>(z0) * ys + static_cast<size_t>(y0)) * xs;
		const size_t z0y1 = (static_cast<size_t>(z0) * ys + static_cast<size_t>(y1)) * xs;
		const size_t z1y0 = (static_cast<size_t>(z1) * ys + static_cast<size_t>(y0)) * xs;
		const size_t z1y1 = (static_cast<size_t>(z1) * ys + static_cast<size_t>(y1)) * xs;

		const cufftDoubleComplex v000 = ldg_cpx(&vol[z0y0 + static_cast<size_t>(x0)]);
		const cufftDoubleComplex v001 = ldg_cpx(&vol[z0y0 + static_cast<size_t>(x1)]);
		const cufftDoubleComplex v010 = ldg_cpx(&vol[z0y1 + static_cast<size_t>(x0)]);
		const cufftDoubleComplex v011 = ldg_cpx(&vol[z0y1 + static_cast<size_t>(x1)]);
		const cufftDoubleComplex v100 = ldg_cpx(&vol[z1y0 + static_cast<size_t>(x0)]);
		const cufftDoubleComplex v101 = ldg_cpx(&vol[z1y0 + static_cast<size_t>(x1)]);
		const cufftDoubleComplex v110 = ldg_cpx(&vol[z1y1 + static_cast<size_t>(x0)]);
		const cufftDoubleComplex v111 = ldg_cpx(&vol[z1y1 + static_cast<size_t>(x1)]);

		const cufftDoubleComplex v00 = lin_interp_cpx(fx_i, v000, v001);
		const cufftDoubleComplex v10 = lin_interp_cpx(fx_i, v100, v101);
		const cufftDoubleComplex v01 = lin_interp_cpx(fx_i, v010, v011);
		const cufftDoubleComplex v11 = lin_interp_cpx(fx_i, v110, v111);

		const cufftDoubleComplex v0 = lin_interp_cpx(fy_i, v00, v01);
		const cufftDoubleComplex v1 = lin_interp_cpx(fy_i, v10, v11);

		const cufftDoubleComplex v00_dx = sub_cpx(v001, v000);
		const cufftDoubleComplex v10_dx = sub_cpx(v101, v100);
		const cufftDoubleComplex v01_dx = sub_cpx(v011, v010);
		const cufftDoubleComplex v11_dx = sub_cpx(v111, v110);
		const cufftDoubleComplex v0_dx = lin_interp_cpx(fy_i, v00_dx, v01_dx);
		const cufftDoubleComplex v1_dx = lin_interp_cpx(fy_i, v10_dx, v11_dx);
		cufftDoubleComplex v_dx = lin_interp_cpx(fz_i, v0_dx, v1_dx);

		const cufftDoubleComplex v0_dy = sub_cpx(v01, v00);
		const cufftDoubleComplex v1_dy = sub_cpx(v11, v10);
		cufftDoubleComplex v_dy = lin_interp_cpx(fz_i, v0_dy, v1_dy);

		cufftDoubleComplex v_dz = sub_cpx(v1, v0);

		if (is_neg_x)
		{
			v_dx.x = -v_dx.x;
			v_dy.x = -v_dy.x;
			v_dz.x = -v_dz.x;
		}

		cufftDoubleComplex gx, gy;
		gx.x = p.a00 * v_dx.x + p.a10 * v_dy.x + p.a20 * v_dz.x;
		gx.y = p.a00 * v_dx.y + p.a10 * v_dy.y + p.a20 * v_dz.y;
		gy.x = p.a01 * v_dx.x + p.a11 * v_dy.x + p.a21 * v_dz.x;
		gy.y = p.a01 * v_dx.y + p.a11 * v_dy.y + p.a21 * v_dz.y;

		if (has_corr_cur)
		{
			gx = mul_cpx(gx, corr_cur);
			gy = mul_cpx(gy, corr_cur);
		}
		if (has_mtf_cur)
		{
			gx.x *= mtf_cur; gx.y *= mtf_cur;
			gy.x *= mtf_cur; gy.y *= mtf_cur;
		}

		if (p.inv_s_angpix != cur_inv_s_ap)
		{
			cur_inv_s_ap = p.inv_s_angpix;
			double fx = x * cur_inv_s_ap;
			double fy = dy_log * cur_inv_s_ap;
			if (has_mag_cur)
			{
				const double xd = m00_cur * fx + m01_cur * fy;
				const double yd = m10_cur * fx + m11_cur * fy;
				fx = xd;
				fy = yd;
			}
			fx2 = fx * fx;
			fxfy = fx * fy;
			fy2 = fy * fy;
			u2 = fx2 + fy2;
			u4 = u2 * u2;
			d0_valid = false;
		}

		double gamma = p.K1_Axx * fx2 + p.K1_2Axy * fxfy + p.K1_Ayy * fy2
		             + p.K2 * u4 + p.gamma_const + goff_cur;
		double c = -sin(gamma);

		if (p.dose >= 0.0)
		{
			if (u2 > 0.0)
			{
				if (!d0_valid)
				{
					d0_cur = 0.245 * pow(u2, -0.8325) + 2.81;
					d0_valid = true;
				}
				c *= exp(-0.5 * p.dose / d0_cur);
			}
		}
		else if (p.K4 != 0.0)
		{
			c *= exp(p.K4 * u2);
		}

		c *= p.scale;
		if (fabs(c) < 1e-8)
			c = (c >= 0.0) ? 1e-8 : -1e-8;

		const size_t flat = static_cast<size_t>(b) * static_cast<size_t>(n2d) + static_cast<size_t>(idx2d);
		const cufftDoubleComplex vx = d_predT[flat];
		const cufftDoubleComplex vy = d_obs[flat];

		const double cc = c * c;
		const double dr = vy.x - c * vx.x;
		const double di = vy.y - c * vx.y;

		acc_axx += cc * (gx.x * gx.x + gx.y * gx.y);
		acc_axy += cc * (gx.x * gy.x + gx.y * gy.y);
		acc_ayy += cc * (gy.x * gy.x + gy.y * gy.y);
		acc_bx  += c * (gx.x * dr + gx.y * di);
		acc_by  += c * (gy.x * dr + gy.y * di);
		has_accum = true;
	}

	if (cur_og >= 0 && has_accum)
	{
		double *dst = d_mag_ptrs[cur_og] + static_cast<size_t>(idx2d) * 5ULL;
		dst[0] += acc_axx;
		dst[1] += acc_axy;
		dst[2] += acc_ayy;
		dst[3] += acc_bx;
		dst[4] += acc_by;
	}
}

// Host copy helpers handling both FP64 and FP32 RFLOAT builds cleanly
bool uploadRfloatToDouble(double *d_dst, const RFLOAT *h_src, size_t n, cudaStream_t stream)
{
	if constexpr (sizeof(RFLOAT) == sizeof(double))
	{
		return cudaMemcpyAsync(d_dst, h_src, n * sizeof(double), cudaMemcpyHostToDevice, stream) == cudaSuccess;
	}
	else
	{
		std::vector<double> tmp(n);
		for (size_t i = 0; i < n; i++) tmp[i] = static_cast<double>(h_src[i]);
		return cudaMemcpy(d_dst, tmp.data(), n * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess;
	}
}

bool uploadComplexToDouble(cufftDoubleComplex *d_dst, const Complex *h_src, size_t n, cudaStream_t stream)
{
	if constexpr (sizeof(RFLOAT) == sizeof(double))
	{
		return cudaMemcpyAsync(d_dst, h_src, n * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice, stream) == cudaSuccess;
	}
	else
	{
		std::vector<cufftDoubleComplex> tmp(n);
		for (size_t i = 0; i < n; i++)
		{
			tmp[i].x = static_cast<double>(h_src[i].real);
			tmp[i].y = static_cast<double>(h_src[i].imag);
		}
		return cudaMemcpy(d_dst, tmp.data(), n * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice) == cudaSuccess;
	}
}

bool downloadDoubleToRfloat(RFLOAT *h_dst, const double *d_src, size_t n, cudaStream_t stream)
{
	if constexpr (sizeof(RFLOAT) == sizeof(double))
	{
		return cudaMemcpyAsync(h_dst, d_src, n * sizeof(double), cudaMemcpyDeviceToHost, stream) == cudaSuccess
		    && cudaStreamSynchronize(stream) == cudaSuccess;
	}
	else
	{
		std::vector<double> tmp(n);
		if (cudaMemcpyAsync(tmp.data(), d_src, n * sizeof(double), cudaMemcpyDeviceToHost, stream) != cudaSuccess
		 || cudaStreamSynchronize(stream) != cudaSuccess)
			return false;
		for (size_t i = 0; i < n; i++) h_dst[i] = static_cast<RFLOAT>(tmp[i]);
		return true;
	}
}

bool downloadDoubleToComplex(Complex *h_dst, const cufftDoubleComplex *d_src, size_t n, cudaStream_t stream)
{
	if constexpr (sizeof(RFLOAT) == sizeof(double))
	{
		return cudaMemcpyAsync(h_dst, d_src, n * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost, stream) == cudaSuccess
		    && cudaStreamSynchronize(stream) == cudaSuccess;
	}
	else
	{
		std::vector<cufftDoubleComplex> tmp(n);
		if (cudaMemcpyAsync(tmp.data(), d_src, n * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost, stream) != cudaSuccess
		 || cudaStreamSynchronize(stream) != cudaSuccess)
			return false;
		for (size_t i = 0; i < n; i++)
		{
			h_dst[i].real = static_cast<RFLOAT>(tmp[i].x);
			h_dst[i].imag = static_cast<RFLOAT>(tmp[i].y);
		}
		return true;
	}
}

} // anonymous namespace

struct CudaCtfRefineContext
{
	CudaCtfRefineConfig cfg;
	int sh = 0;
	int n2d = 0;
	int num_optics = 0;
	int batch_cap = 0;
	int fp64_ratio = 32;
	int sm_count = 32;
	int max_n_active = 0;
	bool any_odd_zernike = false;
	bool use_gpu_lbfgs = false;
	bool has_lbfgs_f_freq = false;
	bool any_lbfgs_goff = false;
	bool lbfgs_folded_ready = false;
	bool lbfgs_gamma0_ready = false;
	int lbfgs_max_particles = 0;
	int lbfgs_max_split_blocks = 0;
	size_t lbfgs_max_active_total = 0;
	size_t vol_elems = 0;

	cudaStream_t stream = NULL;
	bool has_stream = false;

	cufftHandle plan_batch = 0;
	bool has_plan_batch = false;
	cufftHandle plan_single = 0;
	bool has_plan_single = false;
	void *d_work = NULL;

	// Resident FP64 padded 3D half-map projectors
	cufftDoubleComplex *d_proj0 = NULL;
	cufftDoubleComplex *d_proj1 = NULL;

	// Batch scratch buffers
	double *d_real = NULL;
	cufftDoubleComplex *d_obs = NULL;
	cufftDoubleComplex *d_predT = NULL;
	cufftDoubleComplex *d_predNT = NULL;
	CudaCtfParticleParams *d_params = NULL;

	// Double-buffered pinned host staging for batch inputs (slot 0 & slot 1)
	int num_staging_slots = 1;
	int next_slot = 0;
	int cur_slot = 0;
	double *h_real[2] = {NULL, NULL};
	CudaCtfParticleParams *h_params[2] = {NULL, NULL};
	size_t *h_batch_offsets[2] = {NULL, NULL};
	cudaEvent_t h2d_done[2] = {NULL, NULL};
	bool h2d_pending[2] = {false, false};

	// Optics LUTs
	std::vector<double *> d_gamma_vec;
	std::vector<cufftDoubleComplex *> d_phase_vec;
	std::vector<double *> d_mtf_vec;
	double **d_gamma_ptrs = NULL;
	cufftDoubleComplex **d_phase_ptrs = NULL;
	double **d_mtf_ptrs = NULL;
	int *d_og_has_mag = NULL;
	double *d_og_mag = NULL;

	// Defocus compact extraction & optional GPU L-BFGS
	int *d_og_n_active = NULL;
	std::vector<int *> d_active_pix_vec;
	std::vector<double *> d_active_w_vec;
	std::vector<double *> d_u2_vec;
	std::vector<double *> d_xu2_vec;
	std::vector<double *> d_yu2_vec;
	std::vector<double *> d_two_xuyu_vec;
	std::vector<double *> d_u4_vec;
	std::vector<double *> d_goff_vec;
	std::vector<double *> d_f_freq_vec;
	std::vector<std::vector<double>> h_og_u2_vec;

	int **d_active_pix_ptrs = NULL;
	double **d_active_w_ptrs = NULL;
	double **d_u2_ptrs = NULL;
	double **d_xu2_ptrs = NULL;
	double **d_yu2_ptrs = NULL;
	double **d_two_xuyu_ptrs = NULL;
	double **d_u4_ptrs = NULL;
	double **d_goff_ptrs = NULL;
	double **d_f_freq_ptrs = NULL;

	size_t *d_batch_offsets = NULL;
	double *d_batch_P2 = NULL;
	double *d_batch_OP = NULL;
	double *d_batch_O2 = NULL;

	// GPU L-BFGS persistent micrograph staging
	double *d_lbfgs_P2 = NULL;
	double *d_lbfgs_OP = NULL;
	double *d_lbfgs_O2 = NULL;
	double *d_lbfgs_gamma0 = NULL;
	double *d_lbfgs_split_buf = NULL;
	double *d_lbfgs_prior_dz = NULL;
	double *d_lbfgs_prior_alpha = NULL;
	int *d_lbfgs_conv = NULL;
	int *d_lbfgs_part_og = NULL;
	size_t *d_lbfgs_part_offsets = NULL;
	double *d_lbfgs_params = NULL;
	double *d_lbfgs_out = NULL;
	double *h_lbfgs_params = NULL;
	double *h_lbfgs_out = NULL;
	int *h_lbfgs_conv = NULL;
	std::vector<double> h_lbfgs_k4;
	std::vector<double> h_lbfgs_scale;

	// Estimator device accumulators (per optics group)
	std::vector<cufftDoubleComplex *> d_tilt_xy_vec;
	std::vector<double *> d_tilt_w_vec;
	cufftDoubleComplex **d_tilt_xy_ptrs = NULL;
	double **d_tilt_w_ptrs = NULL;

	std::vector<double *> d_aberr_vec;
	double **d_aberr_ptrs = NULL;

	std::vector<double *> d_mag_vec;
	double **d_mag_ptrs = NULL;
};

void cudaCtfRefineDestroy(CudaCtfRefineContext *ctx)
{
	if (!ctx) return;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);

	if (ctx->has_stream)
		cudaStreamSynchronize(ctx->stream);

	for (int s = 0; s < 2; s++)
	{
		if (ctx->h2d_done[s]) cudaEventDestroy(ctx->h2d_done[s]);
		if (ctx->h_real[s]) cudaFreeHost(ctx->h_real[s]);
		if (ctx->h_params[s]) cudaFreeHost(ctx->h_params[s]);
		if (ctx->h_batch_offsets[s]) cudaFreeHost(ctx->h_batch_offsets[s]);
	}
	if (ctx->h_lbfgs_params) cudaFreeHost(ctx->h_lbfgs_params);
	if (ctx->h_lbfgs_out) cudaFreeHost(ctx->h_lbfgs_out);
	if (ctx->h_lbfgs_conv) cudaFreeHost(ctx->h_lbfgs_conv);

	if (ctx->has_plan_batch) cufftDestroy(ctx->plan_batch);
	if (ctx->has_plan_single) cufftDestroy(ctx->plan_single);
	if (ctx->d_work) cudaFree(ctx->d_work);

	if (ctx->d_proj0) cudaFree(ctx->d_proj0);
	if (ctx->d_proj1) cudaFree(ctx->d_proj1);
	if (ctx->d_real) cudaFree(ctx->d_real);
	if (ctx->d_obs) cudaFree(ctx->d_obs);
	if (ctx->d_predT) cudaFree(ctx->d_predT);
	if (ctx->d_predNT) cudaFree(ctx->d_predNT);
	if (ctx->d_params) cudaFree(ctx->d_params);

	for (double *p : ctx->d_gamma_vec) if (p) cudaFree(p);
	for (cufftDoubleComplex *p : ctx->d_phase_vec) if (p) cudaFree(p);
	for (double *p : ctx->d_mtf_vec) if (p) cudaFree(p);
	if (ctx->d_gamma_ptrs) cudaFree(ctx->d_gamma_ptrs);
	if (ctx->d_phase_ptrs) cudaFree(ctx->d_phase_ptrs);
	if (ctx->d_mtf_ptrs) cudaFree(ctx->d_mtf_ptrs);
	if (ctx->d_og_has_mag) cudaFree(ctx->d_og_has_mag);
	if (ctx->d_og_mag) cudaFree(ctx->d_og_mag);

	if (ctx->d_og_n_active) cudaFree(ctx->d_og_n_active);
	for (int *p : ctx->d_active_pix_vec) if (p) cudaFree(p);
	for (double *p : ctx->d_active_w_vec) if (p) cudaFree(p);
	for (double *p : ctx->d_u2_vec) if (p) cudaFree(p);
	for (double *p : ctx->d_xu2_vec) if (p) cudaFree(p);
	for (double *p : ctx->d_yu2_vec) if (p) cudaFree(p);
	for (double *p : ctx->d_two_xuyu_vec) if (p) cudaFree(p);
	for (double *p : ctx->d_u4_vec) if (p) cudaFree(p);
	for (double *p : ctx->d_goff_vec) if (p) cudaFree(p);
	for (double *p : ctx->d_f_freq_vec) if (p) cudaFree(p);

	if (ctx->d_active_pix_ptrs) cudaFree(ctx->d_active_pix_ptrs);
	if (ctx->d_active_w_ptrs) cudaFree(ctx->d_active_w_ptrs);
	if (ctx->d_u2_ptrs) cudaFree(ctx->d_u2_ptrs);
	if (ctx->d_xu2_ptrs) cudaFree(ctx->d_xu2_ptrs);
	if (ctx->d_yu2_ptrs) cudaFree(ctx->d_yu2_ptrs);
	if (ctx->d_two_xuyu_ptrs) cudaFree(ctx->d_two_xuyu_ptrs);
	if (ctx->d_u4_ptrs) cudaFree(ctx->d_u4_ptrs);
	if (ctx->d_goff_ptrs) cudaFree(ctx->d_goff_ptrs);
	if (ctx->d_f_freq_ptrs) cudaFree(ctx->d_f_freq_ptrs);

	if (ctx->d_batch_offsets) cudaFree(ctx->d_batch_offsets);
	if (ctx->d_batch_P2) cudaFree(ctx->d_batch_P2);
	if (ctx->d_batch_OP) cudaFree(ctx->d_batch_OP);
	if (ctx->d_batch_O2) cudaFree(ctx->d_batch_O2);

	if (ctx->d_lbfgs_P2) cudaFree(ctx->d_lbfgs_P2);
	if (ctx->d_lbfgs_OP) cudaFree(ctx->d_lbfgs_OP);
	if (ctx->d_lbfgs_O2) cudaFree(ctx->d_lbfgs_O2);
	if (ctx->d_lbfgs_gamma0) cudaFree(ctx->d_lbfgs_gamma0);
	if (ctx->d_lbfgs_split_buf) cudaFree(ctx->d_lbfgs_split_buf);
	if (ctx->d_lbfgs_prior_dz) cudaFree(ctx->d_lbfgs_prior_dz);
	if (ctx->d_lbfgs_prior_alpha) cudaFree(ctx->d_lbfgs_prior_alpha);
	if (ctx->d_lbfgs_conv) cudaFree(ctx->d_lbfgs_conv);
	if (ctx->d_lbfgs_part_og) cudaFree(ctx->d_lbfgs_part_og);
	if (ctx->d_lbfgs_part_offsets) cudaFree(ctx->d_lbfgs_part_offsets);
	if (ctx->d_lbfgs_params) cudaFree(ctx->d_lbfgs_params);
	if (ctx->d_lbfgs_out) cudaFree(ctx->d_lbfgs_out);

	for (cufftDoubleComplex *p : ctx->d_tilt_xy_vec) if (p) cudaFree(p);
	for (double *p : ctx->d_tilt_w_vec) if (p) cudaFree(p);
	if (ctx->d_tilt_xy_ptrs) cudaFree(ctx->d_tilt_xy_ptrs);
	if (ctx->d_tilt_w_ptrs) cudaFree(ctx->d_tilt_w_ptrs);

	for (double *p : ctx->d_aberr_vec) if (p) cudaFree(p);
	if (ctx->d_aberr_ptrs) cudaFree(ctx->d_aberr_ptrs);

	for (double *p : ctx->d_mag_vec) if (p) cudaFree(p);
	if (ctx->d_mag_ptrs) cudaFree(ctx->d_mag_ptrs);

	if (ctx->has_stream)
		cudaStreamDestroy(ctx->stream);

	cudaGetLastError();
	delete ctx;
}

CudaCtfRefineContext *cudaCtfRefineCreate(
	const CudaCtfRefineConfig &cfg,
	const Complex *h_proj0,
	const Complex *h_proj1,
	const CudaCtfOpticsHost *optics,
	int num_optics,
	int &out_batch_cap,
	int &out_fp64_ratio,
	std::string &fail_reason)
{
	out_batch_cap = 0;
	out_fp64_ratio = 32;
	fail_reason.clear();

	if (!h_proj0 || !h_proj1 || !optics || num_optics <= 0 ||
	    cfg.box_size <= 0 || (cfg.box_size & 1) != 0 ||
	    cfg.vol_xdim <= 0 || cfg.vol_ydim <= 0 || cfg.vol_zdim <= 0)
	{
		fail_reason = "invalid box, volume, or optics configuration";
		return NULL;
	}

	// Serialize GPU VRAM check + resident allocation across concurrent MPI ranks on the same physical GPU
	CudaDeviceSemGuard sem_guard;
	if (!sem_guard.lock(cfg.gpu_dev_id, 0x43544652u))
	{
		fail_reason = "failed to acquire per-GPU PCI semaphore";
		return NULL;
	}

	ScopedCudaDeviceGuard dev_guard(true, cfg.gpu_dev_id);
	if (!dev_guard.ok())
	{
		fail_reason = "cudaSetDevice failed";
		return NULL;
	}

	CudaCtfRefineContext *ctx = new CudaCtfRefineContext();
	ctx->cfg = cfg;
	ctx->sh = cfg.box_size / 2 + 1;
	ctx->n2d = cfg.box_size * ctx->sh;
	ctx->num_optics = num_optics;
	ctx->vol_elems = static_cast<size_t>(cfg.vol_zdim) * static_cast<size_t>(cfg.vol_ydim)
	               * static_cast<size_t>(cfg.vol_xdim);

	// Query FP64/FP32 throughput ratio for L-BFGS CPU vs GPU dispatch
	int fp64_ratio = 32;
	if (cudaDeviceGetAttribute(&fp64_ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, cfg.gpu_dev_id) != cudaSuccess)
	{
		cudaGetLastError();
		fp64_ratio = 32;
	}
	ctx->fp64_ratio = fp64_ratio;
	out_fp64_ratio = fp64_ratio;

	// Dynamic batch size (~32 MiB real buffer per batch)
	const size_t box_pix = static_cast<size_t>(cfg.box_size) * static_cast<size_t>(cfg.box_size);
	int batch_cap = static_cast<int>(4194304ULL / std::max<size_t>(1, box_pix));
	batch_cap = std::max(4, std::min(64, batch_cap));
	ctx->batch_cap = batch_cap;

	// Inspect optics groups
	int max_n_active = 0;
	bool any_odd = false;
	size_t optics_bytes = 0;
	for (int og = 0; og < num_optics; og++)
	{
		if (optics[og].gamma_offset) optics_bytes += static_cast<size_t>(ctx->n2d) * sizeof(double);
		if (optics[og].phase_corr)
		{
			any_odd = true;
			optics_bytes += static_cast<size_t>(ctx->n2d) * sizeof(cufftDoubleComplex);
		}
		if (optics[og].mtf_img) optics_bytes += static_cast<size_t>(ctx->n2d) * sizeof(double);
		if (cfg.do_defocus && optics[og].n_active > 0)
		{
			max_n_active = std::max(max_n_active, optics[og].n_active);
			optics_bytes += static_cast<size_t>(optics[og].n_active) * (sizeof(int) + sizeof(double));
		}
	}
	ctx->max_n_active = max_n_active;
	ctx->any_odd_zernike = any_odd;

	if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess)
	{
		fail_reason = "cudaStreamCreateWithFlags failed";
		cudaCtfRefineDestroy(ctx);
		return NULL;
	}
	ctx->has_stream = true;

	// Create 2D batched & single D2Z cuFFT plans using modern 64-bit API + manual work area
	long long int n2d_dims[2] = {cfg.box_size, cfg.box_size};
	long long int r_embed[2]  = {cfg.box_size, cfg.box_size};
	long long int c_embed[2]  = {cfg.box_size, ctx->sh};
	const long long int rdist = static_cast<long long int>(box_pix);
	const long long int cdist = static_cast<long long int>(ctx->n2d);
	size_t ws_batch = 0, ws_single = 0;

	if (cufftCreate(&ctx->plan_batch) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftCreate(plan_batch) failed";
		cudaCtfRefineDestroy(ctx);
		return NULL;
	}
	ctx->has_plan_batch = true;
	if (cufftSetAutoAllocation(ctx->plan_batch, 0) != CUFFT_SUCCESS ||
	    cufftMakePlanMany64(ctx->plan_batch, 2, n2d_dims,
	                        r_embed, 1, rdist,
	                        c_embed, 1, cdist,
	                        CUFFT_D2Z, static_cast<long long int>(batch_cap), &ws_batch) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftMakePlanMany64(batch) failed";
		cudaCtfRefineDestroy(ctx);
		return NULL;
	}

	if (cufftCreate(&ctx->plan_single) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftCreate(plan_single) failed";
		cudaCtfRefineDestroy(ctx);
		return NULL;
	}
	ctx->has_plan_single = true;
	if (cufftSetAutoAllocation(ctx->plan_single, 0) != CUFFT_SUCCESS ||
	    cufftMakePlanMany64(ctx->plan_single, 2, n2d_dims,
	                        r_embed, 1, rdist,
	                        c_embed, 1, cdist,
	                        CUFFT_D2Z, 1LL, &ws_single) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftMakePlanMany64(single) failed";
		cudaCtfRefineDestroy(ctx);
		return NULL;
	}

	const size_t ws_bytes = std::max(ws_batch, ws_single);

	// Calculate exact VRAM requirements (MUST fit BOTH half-maps + scratch + accumulators + min_free + 512 MiB!)
	const size_t vol_bytes = ctx->vol_elems * sizeof(cufftDoubleComplex);
	const size_t both_vols_bytes = 2ULL * vol_bytes;

	const bool need_predT_buf = (cfg.do_defocus || cfg.do_bfac || cfg.do_aberr || cfg.do_mag || (cfg.do_tilt && !any_odd));
	const bool need_predNT_buf = (cfg.do_tilt && any_odd);

	const size_t real_bytes = static_cast<size_t>(batch_cap) * box_pix * sizeof(double);
	const size_t cpx_batch_bytes = static_cast<size_t>(batch_cap) * static_cast<size_t>(ctx->n2d) * sizeof(cufftDoubleComplex);
	const size_t params_bytes = static_cast<size_t>(batch_cap) * sizeof(CudaCtfParticleParams);

	size_t scratch_bytes = real_bytes + cpx_batch_bytes + params_bytes + ws_bytes;
	if (need_predT_buf) scratch_bytes += cpx_batch_bytes;
	if (need_predNT_buf) scratch_bytes += cpx_batch_bytes;

	size_t compact_bytes = 0;
	if (cfg.do_defocus && max_n_active > 0)
	{
		compact_bytes = static_cast<size_t>(batch_cap) * static_cast<size_t>(max_n_active) * 2ULL * sizeof(double)
		              + static_cast<size_t>(batch_cap) * (sizeof(double) + sizeof(size_t));
	}

	size_t accum_bytes = 0;
	if (cfg.do_tilt)
		accum_bytes += static_cast<size_t>(num_optics) * static_cast<size_t>(ctx->n2d) * (sizeof(cufftDoubleComplex) + sizeof(double));
	if (cfg.do_aberr)
		accum_bytes += static_cast<size_t>(num_optics) * static_cast<size_t>(ctx->n2d) * 5ULL * sizeof(double);
	if (cfg.do_mag)
		accum_bytes += static_cast<size_t>(num_optics) * static_cast<size_t>(ctx->n2d) * 5ULL * sizeof(double);

	size_t mem_free = 0, mem_tot = 0;
	if (cudaMemGetInfo(&mem_free, &mem_tot) != cudaSuccess)
	{
		fail_reason = "cudaMemGetInfo failed";
		cudaCtfRefineDestroy(ctx);
		return NULL;
	}

	const size_t safety_margin = cfg.min_free_bytes + (512ULL << 20);
	const size_t base_required = both_vols_bytes + scratch_bytes + optics_bytes + compact_bytes + accum_bytes;
	if (mem_free <= base_required + safety_margin)
	{
		fail_reason = "insufficient GPU VRAM for both FP64 half-maps + scratch + safety margin";
		cudaCtfRefineDestroy(ctx);
		return NULL;
	}

	// Optional GPU L-BFGS + diagnostics/1D-cost buffer budget.
	// Enabled on native FP64 GPUs (ratio <= 4) always; on 1:32/1:64 consumer GPUs when
	// RELION_CTF_REG_FAST >= 1 AND GPU SM count can beat host CPU FP64 throughput
	// (avoids regressing 24-SM 1:64 GPUs vs 32-128 core CPUs; override via RELION_CTF_GPU_LBFGS=0|1).
	int sm_count = 32;
	if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, cfg.gpu_dev_id) != cudaSuccess || sm_count <= 0)
	{
		cudaGetLastError();
		sm_count = 32;
	}
	ctx->sm_count = sm_count;
	const int opt_mode = getCtfGpuOptMode();
	const int host_thr = std::max(1, cfg.nr_omp_threads);
	bool allow_gpu_lbfgs = (fp64_ratio <= 4) ||
	                       ((getCtfRegFastMode() >= 1 || opt_mode >= 1) && sm_count >= 40 && sm_count >= host_thr * 2);
	if (const char *env_lbfgs = std::getenv("RELION_CTF_GPU_LBFGS"))
	{
		if (env_lbfgs[0] != '\0')
			allow_gpu_lbfgs = (std::atoi(env_lbfgs) != 0);
	}
	const bool want_folded = (opt_mode >= 1) && (cfg.defocus_bf_kf_fixed != 0);
	const bool want_gamma0 = want_folded && (cfg.defocus_only != 0);

	if (cfg.do_defocus && max_n_active > 0 && allow_gpu_lbfgs)
	{
		const size_t headroom = mem_free - base_required - safety_margin;
		size_t lbfgs_optics_bytes = 0;
		for (int og = 0; og < num_optics; og++)
		{
			if (optics[og].n_active > 0)
				lbfgs_optics_bytes += static_cast<size_t>(optics[og].n_active) * 7ULL * sizeof(double);
		}
		if (headroom > lbfgs_optics_bytes + (32ULL << 20))
		{
			const size_t avail_for_parts = headroom - lbfgs_optics_bytes;
			const size_t max_budget = (avail_for_parts >= (768ULL << 20)) ? (384ULL << 20)
			                        : ((avail_for_parts >= (512ULL << 20)) ? (256ULL << 20)
			                                                               : std::min<size_t>(128ULL << 20, avail_for_parts / 2ULL));
			const size_t per_part = static_cast<size_t>(max_n_active) * (want_gamma0 ? 3ULL : 2ULL) * sizeof(double) + 256ULL;
			const int lbfgs_max_p = static_cast<int>(std::min<size_t>(1024ULL, max_budget / std::max<size_t>(1, per_part)));
			if (lbfgs_max_p >= 16)
			{
				ctx->use_gpu_lbfgs = true;
				ctx->lbfgs_max_particles = lbfgs_max_p;
				ctx->lbfgs_max_active_total = static_cast<size_t>(lbfgs_max_p) * static_cast<size_t>(max_n_active);
				ctx->lbfgs_folded_ready = want_folded;
				ctx->lbfgs_gamma0_ready = want_gamma0;
				ctx->lbfgs_max_split_blocks = std::max(2048, 4 * sm_count);
			}
		}
	}

	// Commit device allocations
	if (ws_bytes > 0)
	{
		if (cudaMalloc(&ctx->d_work, ws_bytes) != cudaSuccess ||
		    cufftSetWorkArea(ctx->plan_batch, ctx->d_work) != CUFFT_SUCCESS ||
		    cufftSetWorkArea(ctx->plan_single, ctx->d_work) != CUFFT_SUCCESS)
		{
			fail_reason = "cuFFT work area allocation/binding failed";
			cudaCtfRefineDestroy(ctx);
			return NULL;
		}
	}
	if (cufftSetStream(ctx->plan_batch, ctx->stream) != CUFFT_SUCCESS ||
	    cufftSetStream(ctx->plan_single, ctx->stream) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftSetStream failed";
		cudaCtfRefineDestroy(ctx);
		return NULL;
	}

	// Allocate & upload BOTH FP64 half-maps (strictly resident, never streamed per micrograph)
	if (cudaMalloc(&ctx->d_proj0, vol_bytes) != cudaSuccess ||
	    cudaMalloc(&ctx->d_proj1, vol_bytes) != cudaSuccess ||
	    !uploadComplexToDouble(ctx->d_proj0, h_proj0, ctx->vol_elems, ctx->stream) ||
	    !uploadComplexToDouble(ctx->d_proj1, h_proj1, ctx->vol_elems, ctx->stream))
	{
		fail_reason = "failed to allocate/upload FP64 half-maps";
		cudaCtfRefineDestroy(ctx);
		return NULL;
	}

	// Allocate batch scratch & double-buffered pinned host staging
	const size_t offsets_bytes = static_cast<size_t>(batch_cap) * sizeof(size_t);
	if (cudaMalloc(&ctx->d_real, real_bytes) != cudaSuccess ||
	    cudaMemsetAsync(ctx->d_real, 0, real_bytes, ctx->stream) != cudaSuccess ||
	    cudaMalloc(&ctx->d_obs, cpx_batch_bytes) != cudaSuccess ||
	    cudaMalloc(&ctx->d_params, params_bytes) != cudaSuccess ||
	    (need_predT_buf && cudaMalloc(&ctx->d_predT, cpx_batch_bytes) != cudaSuccess) ||
	    (need_predNT_buf && cudaMalloc(&ctx->d_predNT, cpx_batch_bytes) != cudaSuccess) ||
	    cudaMallocHost(&ctx->h_real[0], real_bytes) != cudaSuccess ||
	    cudaMallocHost(&ctx->h_params[0], params_bytes) != cudaSuccess ||
	    cudaMallocHost(&ctx->h_batch_offsets[0], offsets_bytes) != cudaSuccess ||
	    cudaEventCreateWithFlags(&ctx->h2d_done[0], cudaEventDisableTiming) != cudaSuccess)
	{
		fail_reason = "failed to allocate batch scratch or pinned buffers";
		cudaCtfRefineDestroy(ctx);
		return NULL;
	}
	ctx->num_staging_slots = 1;
	if (opt_mode >= 1)
	{
		if (cudaMallocHost(&ctx->h_real[1], real_bytes) == cudaSuccess &&
		    cudaMallocHost(&ctx->h_params[1], params_bytes) == cudaSuccess &&
		    cudaMallocHost(&ctx->h_batch_offsets[1], offsets_bytes) == cudaSuccess &&
		    cudaEventCreateWithFlags(&ctx->h2d_done[1], cudaEventDisableTiming) == cudaSuccess)
		{
			ctx->num_staging_slots = 2;
		}
		else
		{
			cudaGetLastError();
			if (ctx->h2d_done[1]) { cudaEventDestroy(ctx->h2d_done[1]); ctx->h2d_done[1] = NULL; }
			if (ctx->h_real[1]) { cudaFreeHost(ctx->h_real[1]); ctx->h_real[1] = NULL; }
			if (ctx->h_params[1]) { cudaFreeHost(ctx->h_params[1]); ctx->h_params[1] = NULL; }
			if (ctx->h_batch_offsets[1]) { cudaFreeHost(ctx->h_batch_offsets[1]); ctx->h_batch_offsets[1] = NULL; }
		}
	}

	// Upload optics LUTs
	ctx->d_gamma_vec.assign(num_optics, NULL);
	ctx->d_phase_vec.assign(num_optics, NULL);
	ctx->d_mtf_vec.assign(num_optics, NULL);
	std::vector<int> h_has_mag(num_optics, 0);
	std::vector<double> h_mag(static_cast<size_t>(num_optics) * 4, 0.0);

	for (int og = 0; og < num_optics; og++)
	{
		if (optics[og].gamma_offset)
		{
			if (cudaMalloc(&ctx->d_gamma_vec[og], static_cast<size_t>(ctx->n2d) * sizeof(double)) != cudaSuccess ||
			    !uploadRfloatToDouble(ctx->d_gamma_vec[og], optics[og].gamma_offset, static_cast<size_t>(ctx->n2d), ctx->stream))
			{
				fail_reason = "failed to upload gamma_offset LUT";
				cudaCtfRefineDestroy(ctx);
				return NULL;
			}
		}
		if (optics[og].phase_corr)
		{
			if (cudaMalloc(&ctx->d_phase_vec[og], static_cast<size_t>(ctx->n2d) * sizeof(cufftDoubleComplex)) != cudaSuccess ||
			    !uploadComplexToDouble(ctx->d_phase_vec[og], optics[og].phase_corr, static_cast<size_t>(ctx->n2d), ctx->stream))
			{
				fail_reason = "failed to upload phase_corr LUT";
				cudaCtfRefineDestroy(ctx);
				return NULL;
			}
		}
		if (optics[og].mtf_img)
		{
			if (cudaMalloc(&ctx->d_mtf_vec[og], static_cast<size_t>(ctx->n2d) * sizeof(double)) != cudaSuccess ||
			    !uploadRfloatToDouble(ctx->d_mtf_vec[og], optics[og].mtf_img, static_cast<size_t>(ctx->n2d), ctx->stream))
			{
				fail_reason = "failed to upload mtf_img LUT";
				cudaCtfRefineDestroy(ctx);
				return NULL;
			}
		}
		h_has_mag[og] = optics[og].has_mag;
		h_mag[static_cast<size_t>(og) * 4 + 0] = optics[og].m00;
		h_mag[static_cast<size_t>(og) * 4 + 1] = optics[og].m01;
		h_mag[static_cast<size_t>(og) * 4 + 2] = optics[og].m10;
		h_mag[static_cast<size_t>(og) * 4 + 3] = optics[og].m11;
	}

	if (cudaMalloc(&ctx->d_gamma_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_phase_ptrs, static_cast<size_t>(num_optics) * sizeof(cufftDoubleComplex *)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_mtf_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_og_has_mag, static_cast<size_t>(num_optics) * sizeof(int)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_og_mag, static_cast<size_t>(num_optics) * 4ULL * sizeof(double)) != cudaSuccess ||
	    cudaMemcpyAsync(ctx->d_gamma_ptrs, ctx->d_gamma_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
	    cudaMemcpyAsync(ctx->d_phase_ptrs, ctx->d_phase_vec.data(), static_cast<size_t>(num_optics) * sizeof(cufftDoubleComplex *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
	    cudaMemcpyAsync(ctx->d_mtf_ptrs, ctx->d_mtf_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
	    cudaMemcpyAsync(ctx->d_og_has_mag, h_has_mag.data(), static_cast<size_t>(num_optics) * sizeof(int), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
	    cudaMemcpyAsync(ctx->d_og_mag, h_mag.data(), static_cast<size_t>(num_optics) * 4ULL * sizeof(double), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
	{
		fail_reason = "failed to upload optics pointer tables";
		cudaCtfRefineDestroy(ctx);
		return NULL;
	}

	// Upload Defocus compact extraction tables (+ GPU L-BFGS / diagnostics buffers)
	if (cfg.do_defocus && max_n_active > 0)
	{
		std::vector<int> h_n_act(num_optics, 0);
		ctx->d_active_pix_vec.assign(num_optics, NULL);
		ctx->d_active_w_vec.assign(num_optics, NULL);
		ctx->d_u2_vec.assign(num_optics, NULL);
		ctx->d_xu2_vec.assign(num_optics, NULL);
		ctx->d_yu2_vec.assign(num_optics, NULL);
		ctx->d_two_xuyu_vec.assign(num_optics, NULL);
		ctx->d_u4_vec.assign(num_optics, NULL);
		ctx->d_goff_vec.assign(num_optics, NULL);
		ctx->d_f_freq_vec.assign(num_optics, NULL);
		ctx->h_og_u2_vec.resize(num_optics);
		bool all_have_f_freq = ctx->use_gpu_lbfgs;
		bool any_goff = false;

		for (int og = 0; og < num_optics; og++)
		{
			const int na = optics[og].n_active;
			h_n_act[og] = na;
			if (na <= 0) continue;

			const size_t na_s = static_cast<size_t>(na);
			if (cudaMalloc(&ctx->d_active_pix_vec[og], na_s * sizeof(int)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_active_w_vec[og], na_s * sizeof(double)) != cudaSuccess ||
			    cudaMemcpyAsync(ctx->d_active_pix_vec[og], optics[og].active_pix, na_s * sizeof(int), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
			    cudaMemcpyAsync(ctx->d_active_w_vec[og], optics[og].active_w, na_s * sizeof(double), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
			{
				fail_reason = "failed to upload defocus active pixel tables";
				cudaCtfRefineDestroy(ctx);
				return NULL;
			}

			if (ctx->use_gpu_lbfgs)
			{
				ctx->h_og_u2_vec[og].resize(na_s);
				for (size_t k = 0; k < na_s; k++)
					ctx->h_og_u2_vec[og][k] = optics[og].active_xu2[k] + optics[og].active_yu2[k];

				if (cudaMalloc(&ctx->d_u2_vec[og], na_s * sizeof(double)) != cudaSuccess ||
				    cudaMalloc(&ctx->d_xu2_vec[og], na_s * sizeof(double)) != cudaSuccess ||
				    cudaMalloc(&ctx->d_yu2_vec[og], na_s * sizeof(double)) != cudaSuccess ||
				    cudaMalloc(&ctx->d_two_xuyu_vec[og], na_s * sizeof(double)) != cudaSuccess ||
				    cudaMalloc(&ctx->d_u4_vec[og], na_s * sizeof(double)) != cudaSuccess ||
				    cudaMemcpyAsync(ctx->d_u2_vec[og], ctx->h_og_u2_vec[og].data(), na_s * sizeof(double), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
				    cudaMemcpyAsync(ctx->d_xu2_vec[og], optics[og].active_xu2, na_s * sizeof(double), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
				    cudaMemcpyAsync(ctx->d_yu2_vec[og], optics[og].active_yu2, na_s * sizeof(double), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
				    cudaMemcpyAsync(ctx->d_two_xuyu_vec[og], optics[og].active_two_xuyu, na_s * sizeof(double), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
				    cudaMemcpyAsync(ctx->d_u4_vec[og], optics[og].active_u4, na_s * sizeof(double), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
				{
					fail_reason = "failed to upload GPU L-BFGS geometry";
					cudaCtfRefineDestroy(ctx);
					return NULL;
				}
				if (optics[og].active_gamma_off != NULL)
				{
					any_goff = true;
					if (cudaMalloc(&ctx->d_goff_vec[og], na_s * sizeof(double)) != cudaSuccess ||
					    cudaMemcpyAsync(ctx->d_goff_vec[og], optics[og].active_gamma_off, na_s * sizeof(double), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
					{
						fail_reason = "failed to upload GPU L-BFGS gamma offset";
						cudaCtfRefineDestroy(ctx);
						return NULL;
					}
				}
				if (optics[og].active_f_freq != NULL)
				{
					if (cudaMalloc(&ctx->d_f_freq_vec[og], na_s * sizeof(double)) != cudaSuccess ||
					    cudaMemcpyAsync(ctx->d_f_freq_vec[og], optics[og].active_f_freq, na_s * sizeof(double), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
					{
						fail_reason = "failed to upload GPU L-BFGS f_freq";
						cudaCtfRefineDestroy(ctx);
						return NULL;
					}
				}
				else
				{
					all_have_f_freq = false;
				}
			}
		}

		const size_t max_batch_act = static_cast<size_t>(batch_cap) * static_cast<size_t>(max_n_active);
		if (cudaMalloc(&ctx->d_og_n_active, static_cast<size_t>(num_optics) * sizeof(int)) != cudaSuccess ||
		    cudaMalloc(&ctx->d_active_pix_ptrs, static_cast<size_t>(num_optics) * sizeof(int *)) != cudaSuccess ||
		    cudaMalloc(&ctx->d_active_w_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
		    cudaMalloc(&ctx->d_batch_offsets, static_cast<size_t>(batch_cap) * sizeof(size_t)) != cudaSuccess ||
		    cudaMalloc(&ctx->d_batch_P2, max_batch_act * sizeof(double)) != cudaSuccess ||
		    cudaMalloc(&ctx->d_batch_OP, max_batch_act * sizeof(double)) != cudaSuccess ||
		    cudaMalloc(&ctx->d_batch_O2, static_cast<size_t>(batch_cap) * sizeof(double)) != cudaSuccess ||
		    cudaMemcpyAsync(ctx->d_og_n_active, h_n_act.data(), static_cast<size_t>(num_optics) * sizeof(int), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
		    cudaMemcpyAsync(ctx->d_active_pix_ptrs, ctx->d_active_pix_vec.data(), static_cast<size_t>(num_optics) * sizeof(int *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
		    cudaMemcpyAsync(ctx->d_active_w_ptrs, ctx->d_active_w_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		{
			fail_reason = "failed to allocate defocus compact extraction buffers";
			cudaCtfRefineDestroy(ctx);
			return NULL;
		}

		if (ctx->use_gpu_lbfgs)
		{
			const size_t mp = static_cast<size_t>(ctx->lbfgs_max_particles);
			const size_t split_bytes = static_cast<size_t>(ctx->lbfgs_max_split_blocks) * 8ULL * sizeof(double);
			if (cudaMalloc(&ctx->d_u2_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_xu2_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_yu2_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_two_xuyu_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_u4_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_goff_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_f_freq_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
			    cudaMemcpyAsync(ctx->d_u2_ptrs, ctx->d_u2_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
			    cudaMemcpyAsync(ctx->d_xu2_ptrs, ctx->d_xu2_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
			    cudaMemcpyAsync(ctx->d_yu2_ptrs, ctx->d_yu2_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
			    cudaMemcpyAsync(ctx->d_two_xuyu_ptrs, ctx->d_two_xuyu_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
			    cudaMemcpyAsync(ctx->d_u4_ptrs, ctx->d_u4_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
			    cudaMemcpyAsync(ctx->d_goff_ptrs, ctx->d_goff_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
			    cudaMemcpyAsync(ctx->d_f_freq_ptrs, ctx->d_f_freq_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_P2, ctx->lbfgs_max_active_total * sizeof(double)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_OP, ctx->lbfgs_max_active_total * sizeof(double)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_O2, mp * sizeof(double)) != cudaSuccess ||
			    (ctx->lbfgs_gamma0_ready && cudaMalloc(&ctx->d_lbfgs_gamma0, ctx->lbfgs_max_active_total * sizeof(double)) != cudaSuccess) ||
			    cudaMalloc(&ctx->d_lbfgs_split_buf, split_bytes) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_prior_dz, mp * sizeof(double)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_prior_alpha, mp * sizeof(double)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_conv, mp * sizeof(int)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_part_og, mp * sizeof(int)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_part_offsets, mp * sizeof(size_t)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_params, mp * 8ULL * sizeof(double)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_out, mp * 8ULL * sizeof(double)) != cudaSuccess ||
			    cudaMallocHost(&ctx->h_lbfgs_params, mp * 8ULL * sizeof(double)) != cudaSuccess ||
			    cudaMallocHost(&ctx->h_lbfgs_out, mp * 8ULL * sizeof(double)) != cudaSuccess ||
			    cudaMallocHost(&ctx->h_lbfgs_conv, mp * sizeof(int)) != cudaSuccess)
			{
				fail_reason = "failed to allocate GPU L-BFGS buffers";
				cudaCtfRefineDestroy(ctx);
				return NULL;
			}
			ctx->has_lbfgs_f_freq = all_have_f_freq;
			ctx->any_lbfgs_goff = any_goff;
			ctx->h_lbfgs_k4.assign(mp, 0.0);
			ctx->h_lbfgs_scale.assign(mp, 1.0);
		}
	}

	// Allocate & zero per-og estimator accumulators
	if (cfg.do_tilt)
	{
		ctx->d_tilt_xy_vec.assign(num_optics, NULL);
		ctx->d_tilt_w_vec.assign(num_optics, NULL);
		for (int og = 0; og < num_optics; og++)
		{
			if (cudaMalloc(&ctx->d_tilt_xy_vec[og], static_cast<size_t>(ctx->n2d) * sizeof(cufftDoubleComplex)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_tilt_w_vec[og], static_cast<size_t>(ctx->n2d) * sizeof(double)) != cudaSuccess ||
			    cudaMemsetAsync(ctx->d_tilt_xy_vec[og], 0, static_cast<size_t>(ctx->n2d) * sizeof(cufftDoubleComplex), ctx->stream) != cudaSuccess ||
			    cudaMemsetAsync(ctx->d_tilt_w_vec[og], 0, static_cast<size_t>(ctx->n2d) * sizeof(double), ctx->stream) != cudaSuccess)
			{
				fail_reason = "failed to allocate tilt device accumulators";
				cudaCtfRefineDestroy(ctx);
				return NULL;
			}
		}
		if (cudaMalloc(&ctx->d_tilt_xy_ptrs, static_cast<size_t>(num_optics) * sizeof(cufftDoubleComplex *)) != cudaSuccess ||
		    cudaMalloc(&ctx->d_tilt_w_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
		    cudaMemcpyAsync(ctx->d_tilt_xy_ptrs, ctx->d_tilt_xy_vec.data(), static_cast<size_t>(num_optics) * sizeof(cufftDoubleComplex *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
		    cudaMemcpyAsync(ctx->d_tilt_w_ptrs, ctx->d_tilt_w_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		{
			fail_reason = "failed to upload tilt accumulator pointers";
			cudaCtfRefineDestroy(ctx);
			return NULL;
		}
	}

	if (cfg.do_aberr)
	{
		ctx->d_aberr_vec.assign(num_optics, NULL);
		for (int og = 0; og < num_optics; og++)
		{
			const size_t ab_bytes = static_cast<size_t>(ctx->n2d) * 5ULL * sizeof(double);
			if (cudaMalloc(&ctx->d_aberr_vec[og], ab_bytes) != cudaSuccess ||
			    cudaMemsetAsync(ctx->d_aberr_vec[og], 0, ab_bytes, ctx->stream) != cudaSuccess)
			{
				fail_reason = "failed to allocate aberration device accumulators";
				cudaCtfRefineDestroy(ctx);
				return NULL;
			}
		}
		if (cudaMalloc(&ctx->d_aberr_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
		    cudaMemcpyAsync(ctx->d_aberr_ptrs, ctx->d_aberr_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		{
			fail_reason = "failed to upload aberration accumulator pointers";
			cudaCtfRefineDestroy(ctx);
			return NULL;
		}
	}

	if (cfg.do_mag)
	{
		ctx->d_mag_vec.assign(num_optics, NULL);
		for (int og = 0; og < num_optics; og++)
		{
			const size_t mg_bytes = static_cast<size_t>(ctx->n2d) * 5ULL * sizeof(double);
			if (cudaMalloc(&ctx->d_mag_vec[og], mg_bytes) != cudaSuccess ||
			    cudaMemsetAsync(ctx->d_mag_vec[og], 0, mg_bytes, ctx->stream) != cudaSuccess)
			{
				fail_reason = "failed to allocate magnification device accumulators";
				cudaCtfRefineDestroy(ctx);
				return NULL;
			}
		}
		if (cudaMalloc(&ctx->d_mag_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
		    cudaMemcpyAsync(ctx->d_mag_ptrs, ctx->d_mag_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		{
			fail_reason = "failed to upload magnification accumulator pointers";
			cudaCtfRefineDestroy(ctx);
			return NULL;
		}
	}

	if (cudaStreamSynchronize(ctx->stream) != cudaSuccess)
	{
		fail_reason = "initial GPU setup sync failed";
		cudaCtfRefineDestroy(ctx);
		return NULL;
	}

	out_batch_cap = ctx->batch_cap;
	return ctx;
}

bool cudaCtfRefineUseGpuLbfgs(const CudaCtfRefineContext *ctx, int &max_lbfgs_particles)
{
	if (!ctx || !ctx->use_gpu_lbfgs)
	{
		max_lbfgs_particles = 0;
		return false;
	}
	max_lbfgs_particles = ctx->lbfgs_max_particles;
	return true;
}

bool cudaCtfRefineGetLbfgsPinnedBuffers(
	CudaCtfRefineContext *ctx,
	double **out_h_params,
	double **out_h_out)
{
	if (!ctx || !ctx->use_gpu_lbfgs || !ctx->h_lbfgs_params || !ctx->h_lbfgs_out)
		return false;
	if (out_h_params) *out_h_params = ctx->h_lbfgs_params;
	if (out_h_out) *out_h_out = ctx->h_lbfgs_out;
	return true;
}

bool cudaCtfRefineDownloadLbfgsCompact(
	CudaCtfRefineContext *ctx,
	int total_particles,
	const int *h_part_og,
	const size_t *h_part_offsets,
	size_t total_active,
	double *h_P2_out,
	double *h_OP_out,
	double *h_O2_out)
{
	if (!ctx || !ctx->use_gpu_lbfgs || total_particles <= 0 || total_particles > ctx->lbfgs_max_particles ||
	    total_active > ctx->lbfgs_max_active_total)
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	if (h_P2_out != NULL && total_active > 0)
	{
		if (cudaMemcpyAsync(h_P2_out, ctx->d_lbfgs_P2, total_active * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess)
			return false;
	}
	if (h_OP_out != NULL && total_active > 0)
	{
		if (cudaMemcpyAsync(h_OP_out, ctx->d_lbfgs_OP, total_active * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess)
			return false;
	}
	if (h_O2_out != NULL)
	{
		if (cudaMemcpyAsync(h_O2_out, ctx->d_lbfgs_O2, static_cast<size_t>(total_particles) * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess)
			return false;
	}
	if (cudaStreamSynchronize(ctx->stream) != cudaSuccess)
		return false;

	// If device L-BFGS buffers stored (kf*env)-folded values, un-fold back to raw P2/OP on host
	if (ctx->lbfgs_folded_ready && h_part_og != NULL && h_part_offsets != NULL && (h_P2_out != NULL || h_OP_out != NULL))
	{
		for (int p = 0; p < total_particles; p++)
		{
			const int og = h_part_og[p];
			if (og < 0 || og >= static_cast<int>(ctx->h_og_u2_vec.size())) continue;
			const std::vector<double> &u2_v = ctx->h_og_u2_vec[og];
			const size_t n_act = u2_v.size();
			const size_t off = h_part_offsets[p];
			const double k4 = ctx->h_lbfgs_k4[p];
			const double sc = ctx->h_lbfgs_scale[p];
			const bool k4_zero = (k4 == 0.0);

			for (size_t k = 0; k < n_act; k++)
			{
				const double env = k4_zero ? 1.0 : std::exp(k4 * u2_v[k]);
				const double ke = sc * env;
				if (std::fabs(ke) > 0.0)
				{
					if (h_P2_out != NULL) h_P2_out[off + k] /= (ke * ke);
					if (h_OP_out != NULL) h_OP_out[off + k] /= ke;
				}
				else
				{
					if (h_P2_out != NULL) h_P2_out[off + k] = 0.0;
					if (h_OP_out != NULL) h_OP_out[off + k] = 0.0;
				}
			}
		}
	}

	return true;
}

double *cudaCtfRefineAcquireBatchInput(
	CudaCtfRefineContext *ctx,
	CudaCtfParticleParams **out_params)
{
	if (!ctx) return NULL;
	const int slot = (ctx->num_staging_slots > 1) ? ctx->next_slot : 0;
	if (ctx->num_staging_slots > 1)
		ctx->next_slot ^= 1;

	if (ctx->h2d_pending[slot])
	{
		ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
		if (!dev_guard.ok()) return NULL;
		if (cudaEventSynchronize(ctx->h2d_done[slot]) != cudaSuccess)
			return NULL;
		ctx->h2d_pending[slot] = false;
	}

	ctx->cur_slot = slot;
	if (out_params) *out_params = ctx->h_params[slot];
	return ctx->h_real[slot];
}

bool cudaCtfRefineRunObsAndPred(
	CudaCtfRefineContext *ctx,
	int n_particles,
	bool need_predT,
	bool need_predNT)
{
	if (!ctx || n_particles <= 0 || n_particles > ctx->batch_cap)
		return false;

	const bool want_predT = need_predT || (need_predNT && !ctx->any_odd_zernike);
	const bool want_predNT = need_predNT && ctx->any_odd_zernike;
	if ((want_predT && ctx->d_predT == NULL) || (want_predNT && ctx->d_predNT == NULL))
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const int slot = ctx->cur_slot;
	const size_t box_pix = static_cast<size_t>(ctx->cfg.box_size) * static_cast<size_t>(ctx->cfg.box_size);
	const size_t real_bytes = static_cast<size_t>(n_particles) * box_pix * sizeof(double);
	const size_t params_bytes = static_cast<size_t>(n_particles) * sizeof(CudaCtfParticleParams);

	if (cudaMemcpyAsync(ctx->d_real, ctx->h_real[slot], real_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
	    cudaMemcpyAsync(ctx->d_params, ctx->h_params[slot], params_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
	    cudaEventRecord(ctx->h2d_done[slot], ctx->stream) != cudaSuccess)
		return false;
	ctx->h2d_pending[slot] = true;

	// Execute batched or single FP64 2D D2Z FFT
	if (n_particles <= 4)
	{
		for (int b = 0; b < n_particles; b++)
		{
			if (cufftExecD2Z(ctx->plan_single,
			                 ctx->d_real + static_cast<size_t>(b) * box_pix,
			                 ctx->d_obs + static_cast<size_t>(b) * static_cast<size_t>(ctx->n2d)) != CUFFT_SUCCESS)
				return false;
		}
	}
	else
	{
		if (cufftExecD2Z(ctx->plan_batch, ctx->d_real, ctx->d_obs) != CUFFT_SUCCESS)
			return false;
	}

	const int block_x = 256;
	const dim3 grid((ctx->n2d + block_x - 1) / block_x, n_particles, 1);

	k_normalizeAndShiftObsFP64<<<grid, block_x, 0, ctx->stream>>>(
		ctx->d_obs, ctx->d_params, n_particles, ctx->cfg.box_size, ctx->sh);

	// Decide which prediction buffers to populate
	cufftDoubleComplex *dst_predT = want_predT ? ctx->d_predT : NULL;
	cufftDoubleComplex *dst_predNT = want_predNT ? ctx->d_predNT : NULL;

	if (dst_predT != NULL || dst_predNT != NULL)
	{
		k_project3DSliceFP64<<<grid, block_x, 0, ctx->stream>>>(
			ctx->d_proj0, ctx->d_proj1, ctx->d_params,
			ctx->d_phase_ptrs, ctx->d_mtf_ptrs,
			dst_predT, dst_predNT,
			n_particles, ctx->cfg.box_size, ctx->sh,
			ctx->cfg.vol_xdim, ctx->cfg.vol_ydim, ctx->cfg.vol_zdim,
			ctx->cfg.vol_start_y, ctx->cfg.vol_start_z,
			ctx->cfg.r_max_ref_2);
	}

	return cudaGetLastError() == cudaSuccess;
}

bool cudaCtfRefineDownloadObsPred(
	CudaCtfRefineContext *ctx,
	int n_particles,
	Complex *h_obs_dst,
	Complex *h_predT_dst)
{
	if (!ctx || n_particles <= 0 || n_particles > ctx->batch_cap)
		return false;
	if (h_predT_dst != NULL && ctx->d_predT == NULL)
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const size_t total = static_cast<size_t>(n_particles) * static_cast<size_t>(ctx->n2d);
	if (h_obs_dst != NULL)
	{
		if (!downloadDoubleToComplex(h_obs_dst, ctx->d_obs, total, ctx->stream))
			return false;
	}
	if (h_predT_dst != NULL)
	{
		if (!downloadDoubleToComplex(h_predT_dst, ctx->d_predT, total, ctx->stream))
			return false;
	}
	return true;
}

bool cudaCtfRefineExtractDefocusCompact(
	CudaCtfRefineContext *ctx,
	int n_particles,
	int dst_part_offset,
	const size_t *part_active_offsets,
	size_t total_batch_active,
	double *h_P2_out,
	double *h_OP_out,
	double *h_O2_out,
	bool stage_for_gpu_lbfgs)
{
	if (!ctx || n_particles <= 0 || n_particles > ctx->batch_cap || !ctx->d_batch_P2 || !ctx->d_predT)
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const int slot = ctx->cur_slot;
	const size_t base_off = (n_particles > 0) ? part_active_offsets[0] : 0;
	for (int b = 0; b < n_particles; b++)
		ctx->h_batch_offsets[slot][b] = part_active_offsets[b] - base_off;

	if (cudaMemcpyAsync(ctx->d_batch_offsets, ctx->h_batch_offsets[slot],
	                    static_cast<size_t>(n_particles) * sizeof(size_t),
	                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
	    cudaEventRecord(ctx->h2d_done[slot], ctx->stream) != cudaSuccess)
		return false;
	ctx->h2d_pending[slot] = true;

	const bool do_lbfgs_stage = stage_for_gpu_lbfgs && ctx->use_gpu_lbfgs;
	if (do_lbfgs_stage)
	{
		if (base_off + total_batch_active > ctx->lbfgs_max_active_total ||
		    dst_part_offset + n_particles > ctx->lbfgs_max_particles)
			return false;
		// Record per-particle K4/scale on host for lazy unfolding fallback if ever needed
		const CudaCtfParticleParams *hp = ctx->h_params[slot];
		for (int b = 0; b < n_particles; b++)
		{
			ctx->h_lbfgs_k4[dst_part_offset + b] = hp[b].K4;
			ctx->h_lbfgs_scale[dst_part_offset + b] = hp[b].scale;
		}
	}

	const bool want_raw_batch = (h_P2_out != NULL || h_OP_out != NULL || !do_lbfgs_stage);
	const bool want_raw_o2 = (h_O2_out != NULL || !do_lbfgs_stage);
	const int fold_flag = (do_lbfgs_stage && ctx->lbfgs_folded_ready) ? 1 : 0;
	double *dst_lbfgs_p2 = do_lbfgs_stage ? (ctx->d_lbfgs_P2 + base_off) : NULL;
	double *dst_lbfgs_op = do_lbfgs_stage ? (ctx->d_lbfgs_OP + base_off) : NULL;
	double *dst_lbfgs_o2 = do_lbfgs_stage ? (ctx->d_lbfgs_O2 + dst_part_offset) : NULL;
	double *dst_lbfgs_g0 = (do_lbfgs_stage && ctx->lbfgs_gamma0_ready && ctx->d_lbfgs_gamma0 != NULL)
	                     ? (ctx->d_lbfgs_gamma0 + base_off) : NULL;

	k_extractDefocusCompactFP64<<<n_particles, 256, 0, ctx->stream>>>(
		ctx->d_obs, ctx->d_predT, ctx->d_params,
		ctx->d_og_n_active, ctx->d_active_pix_ptrs, ctx->d_active_w_ptrs,
		ctx->d_xu2_ptrs, ctx->d_yu2_ptrs, ctx->d_two_xuyu_ptrs, ctx->d_u4_ptrs, ctx->d_goff_ptrs,
		ctx->d_batch_offsets,
		want_raw_batch ? ctx->d_batch_P2 : NULL,
		want_raw_batch ? ctx->d_batch_OP : NULL,
		want_raw_o2 ? ctx->d_batch_O2 : NULL,
		dst_lbfgs_p2, dst_lbfgs_op, dst_lbfgs_o2, dst_lbfgs_g0,
		n_particles, ctx->n2d, fold_flag);

	if (cudaGetLastError() != cudaSuccess)
		return false;

	bool any_d2h = false;
	if (h_P2_out != NULL && total_batch_active > 0)
	{
		if (cudaMemcpyAsync(h_P2_out, ctx->d_batch_P2, total_batch_active * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess)
			return false;
		any_d2h = true;
	}
	if (h_OP_out != NULL && total_batch_active > 0)
	{
		if (cudaMemcpyAsync(h_OP_out, ctx->d_batch_OP, total_batch_active * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess)
			return false;
		any_d2h = true;
	}
	if (h_O2_out != NULL)
	{
		if (cudaMemcpyAsync(h_O2_out, ctx->d_batch_O2, static_cast<size_t>(n_particles) * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess)
			return false;
		any_d2h = true;
	}

	if (any_d2h || getCtfGpuOptMode() == 0)
		return cudaStreamSynchronize(ctx->stream) == cudaSuccess;

	return true;
}

bool cudaCtfRefinePrepareGpuLbfgs(
	CudaCtfRefineContext *ctx,
	int total_particles,
	const int *h_part_og,
	const size_t *h_part_offsets)
{
	if (!ctx || !ctx->use_gpu_lbfgs || total_particles <= 0 || total_particles > ctx->lbfgs_max_particles)
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	return cudaMemcpyAsync(ctx->d_lbfgs_part_og, h_part_og,
	                       static_cast<size_t>(total_particles) * sizeof(int), cudaMemcpyHostToDevice, ctx->stream) == cudaSuccess
	    && cudaMemcpyAsync(ctx->d_lbfgs_part_offsets, h_part_offsets,
	                       static_cast<size_t>(total_particles) * sizeof(size_t), cudaMemcpyHostToDevice, ctx->stream) == cudaSuccess
	    && cudaStreamSynchronize(ctx->stream) == cudaSuccess;
}

namespace
{

template <int MASK_MODE, bool HAS_GOFF, bool BF_ZERO, bool FOLDED_BF_KF>
void launchGradAndValueWithSplit(
	CudaCtfRefineContext *ctx,
	int total_particles,
	int s_blk,
	unsigned int active_param_mask)
{
	if (s_blk > 1)
	{
		const dim3 grid(total_particles, s_blk, 1);
		k_evalDefocusGradAndValueFP64<MASK_MODE, HAS_GOFF, BF_ZERO, FOLDED_BF_KF, true><<<grid, 256, 0, ctx->stream>>>(
			ctx->d_lbfgs_P2, ctx->d_lbfgs_OP, ctx->d_lbfgs_O2,
			ctx->d_lbfgs_part_og, ctx->d_lbfgs_part_offsets,
			ctx->d_og_n_active,
			ctx->d_xu2_ptrs, ctx->d_yu2_ptrs, ctx->d_two_xuyu_ptrs, ctx->d_u4_ptrs, ctx->d_goff_ptrs,
			ctx->d_lbfgs_params, ctx->d_lbfgs_split_buf, total_particles, s_blk, active_param_mask);
		const int red_blocks = (total_particles * 8 + 127) / 128;
		k_reduceSplitGradAndValueFP64<<<red_blocks, 128, 0, ctx->stream>>>(
			ctx->d_lbfgs_split_buf, ctx->d_lbfgs_O2, ctx->d_lbfgs_out,
			total_particles, s_blk, active_param_mask);
	}
	else
	{
		k_evalDefocusGradAndValueFP64<MASK_MODE, HAS_GOFF, BF_ZERO, FOLDED_BF_KF, false><<<total_particles, 256, 0, ctx->stream>>>(
			ctx->d_lbfgs_P2, ctx->d_lbfgs_OP, ctx->d_lbfgs_O2,
			ctx->d_lbfgs_part_og, ctx->d_lbfgs_part_offsets,
			ctx->d_og_n_active,
			ctx->d_xu2_ptrs, ctx->d_yu2_ptrs, ctx->d_two_xuyu_ptrs, ctx->d_u4_ptrs, ctx->d_goff_ptrs,
			ctx->d_lbfgs_params, ctx->d_lbfgs_out, total_particles, 1, active_param_mask);
	}
}

template <int MASK_MODE>
void dispatchGradAndValueSpec(
	CudaCtfRefineContext *ctx,
	int total_particles,
	int s_blk,
	unsigned int active_param_mask,
	bool has_goff,
	bool bf_all_zero,
	bool use_folded)
{
	if (use_folded)
	{
		if (has_goff)
			launchGradAndValueWithSplit<MASK_MODE, true, true, true>(ctx, total_particles, s_blk, active_param_mask);
		else
			launchGradAndValueWithSplit<MASK_MODE, false, true, true>(ctx, total_particles, s_blk, active_param_mask);
	}
	else
	{
		if (has_goff)
		{
			if (bf_all_zero)
				launchGradAndValueWithSplit<MASK_MODE, true, true, false>(ctx, total_particles, s_blk, active_param_mask);
			else
				launchGradAndValueWithSplit<MASK_MODE, true, false, false>(ctx, total_particles, s_blk, active_param_mask);
		}
		else
		{
			if (bf_all_zero)
				launchGradAndValueWithSplit<MASK_MODE, false, true, false>(ctx, total_particles, s_blk, active_param_mask);
			else
				launchGradAndValueWithSplit<MASK_MODE, false, false, false>(ctx, total_particles, s_blk, active_param_mask);
		}
	}
}

} // anonymous namespace

bool cudaCtfRefineEvalDefocusGradAndValue(
	CudaCtfRefineContext *ctx,
	int total_particles,
	const double *h_part_params,
	double *h_part_out,
	unsigned int active_param_mask)
{
	if (!ctx || !ctx->use_gpu_lbfgs || total_particles <= 0 || total_particles > ctx->lbfgs_max_particles ||
	    h_part_params == NULL || h_part_out == NULL)
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const size_t in_bytes  = static_cast<size_t>(total_particles) * 7ULL * sizeof(double);
	const size_t out_bytes = static_cast<size_t>(total_particles) * 8ULL * sizeof(double);

	if (h_part_params != ctx->h_lbfgs_params)
		std::memcpy(ctx->h_lbfgs_params, h_part_params, in_bytes);

	if (cudaMemcpyAsync(ctx->d_lbfgs_params, ctx->h_lbfgs_params, in_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		return false;

	const int opt_mode = getCtfGpuOptMode();
	if (opt_mode == 0)
	{
		launchGradAndValueWithSplit<MASK_GENERIC, true, false, false>(
			ctx, total_particles, 1, active_param_mask);
	}
	else
	{
		int s_blk = 1;
		if (total_particles < 2 * ctx->sm_count && ctx->max_n_active >= 4096 && ctx->d_lbfgs_split_buf != NULL)
		{
			s_blk = (2 * ctx->sm_count) / total_particles;
			s_blk = std::min(s_blk, 16);
			s_blk = std::min(s_blk, std::max(1, ctx->max_n_active / 1024));
			s_blk = std::min(s_blk, ctx->lbfgs_max_split_blocks / total_particles);
			if (s_blk < 2) s_blk = 1;
		}

		const bool use_folded = ctx->lbfgs_folded_ready && ((active_param_mask & 0x60u) == 0u);
		const bool use_gamma0 = use_folded && ctx->lbfgs_gamma0_ready && (ctx->d_lbfgs_gamma0 != NULL)
		                     && (active_param_mask == 0x02u);

		if (use_gamma0)
		{
			if (s_blk > 1)
			{
				const dim3 grid(total_particles, s_blk, 1);
				k_evalDefocusOnlyFoldedFP64<true><<<grid, 256, 0, ctx->stream>>>(
					ctx->d_lbfgs_P2, ctx->d_lbfgs_OP, ctx->d_lbfgs_O2, ctx->d_lbfgs_gamma0,
					ctx->d_lbfgs_part_og, ctx->d_lbfgs_part_offsets,
					ctx->d_og_n_active, ctx->d_u2_ptrs,
					ctx->d_lbfgs_params, ctx->d_lbfgs_split_buf, total_particles, s_blk);
				const int red_blocks = (total_particles * 8 + 127) / 128;
				k_reduceSplitGradAndValueFP64<<<red_blocks, 128, 0, ctx->stream>>>(
					ctx->d_lbfgs_split_buf, ctx->d_lbfgs_O2, ctx->d_lbfgs_out,
					total_particles, s_blk, active_param_mask);
			}
			else
			{
				k_evalDefocusOnlyFoldedFP64<false><<<total_particles, 256, 0, ctx->stream>>>(
					ctx->d_lbfgs_P2, ctx->d_lbfgs_OP, ctx->d_lbfgs_O2, ctx->d_lbfgs_gamma0,
					ctx->d_lbfgs_part_og, ctx->d_lbfgs_part_offsets,
					ctx->d_og_n_active, ctx->d_u2_ptrs,
					ctx->d_lbfgs_params, ctx->d_lbfgs_out, total_particles, 1);
			}
		}
		else
		{
			bool bf_all_zero = true;
			if (!use_folded)
			{
				for (int p = 0; p < total_particles; p++)
				{
					if (ctx->h_lbfgs_params[static_cast<size_t>(p) * 7ULL + 5ULL] != 0.0)
					{
						bf_all_zero = false;
						break;
					}
				}
			}

			if (active_param_mask == 0x02u)
				dispatchGradAndValueSpec<MASK_DEFOCUS_ONLY>(ctx, total_particles, s_blk, active_param_mask, ctx->any_lbfgs_goff, bf_all_zero, use_folded);
			else if (active_param_mask == 0x0Eu)
				dispatchGradAndValueSpec<MASK_DEFOCUS_ASTIG>(ctx, total_particles, s_blk, active_param_mask, ctx->any_lbfgs_goff, bf_all_zero, use_folded);
			else
				dispatchGradAndValueSpec<MASK_GENERIC>(ctx, total_particles, s_blk, active_param_mask, ctx->any_lbfgs_goff, bf_all_zero, use_folded);
		}
	}

	if (cudaGetLastError() != cudaSuccess)
		return false;

	if (cudaMemcpyAsync(ctx->h_lbfgs_out, ctx->d_lbfgs_out, out_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
	    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
		return false;

	if (h_part_out != ctx->h_lbfgs_out)
		std::memcpy(h_part_out, ctx->h_lbfgs_out, out_bytes);
	return true;
}

bool cudaCtfRefineEvalDefocusDiagnostics(
	CudaCtfRefineContext *ctx,
	int total_particles,
	const double *h_part_params_k1,
	double *h_ehv_out)
{
	if (!ctx || !ctx->use_gpu_lbfgs || !ctx->has_lbfgs_f_freq ||
	    total_particles <= 0 || total_particles > ctx->lbfgs_max_particles ||
	    h_part_params_k1 == NULL || h_ehv_out == NULL)
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const size_t in_bytes  = static_cast<size_t>(total_particles) * 8ULL * sizeof(double);
	const size_t out_bytes = static_cast<size_t>(total_particles) * 3ULL * sizeof(double);

	if (h_part_params_k1 != ctx->h_lbfgs_params)
		std::memcpy(ctx->h_lbfgs_params, h_part_params_k1, in_bytes);

	if (cudaMemcpyAsync(ctx->d_lbfgs_params, ctx->h_lbfgs_params, in_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		return false;

	if (ctx->lbfgs_folded_ready && ctx->lbfgs_gamma0_ready && ctx->d_lbfgs_gamma0 != NULL)
	{
		k_evalDefocusDiagnosticsFP64<true, true><<<total_particles, 256, 0, ctx->stream>>>(
			ctx->d_lbfgs_P2, ctx->d_lbfgs_OP, ctx->d_lbfgs_O2, ctx->d_lbfgs_gamma0,
			ctx->d_lbfgs_part_og, ctx->d_lbfgs_part_offsets,
			ctx->d_og_n_active, ctx->d_u2_ptrs,
			ctx->d_xu2_ptrs, ctx->d_yu2_ptrs, ctx->d_two_xuyu_ptrs, ctx->d_u4_ptrs,
			ctx->d_goff_ptrs, ctx->d_f_freq_ptrs,
			ctx->d_lbfgs_params, ctx->d_lbfgs_out, total_particles);
	}
	else if (ctx->lbfgs_folded_ready)
	{
		k_evalDefocusDiagnosticsFP64<false, true><<<total_particles, 256, 0, ctx->stream>>>(
			ctx->d_lbfgs_P2, ctx->d_lbfgs_OP, ctx->d_lbfgs_O2, NULL,
			ctx->d_lbfgs_part_og, ctx->d_lbfgs_part_offsets,
			ctx->d_og_n_active, ctx->d_u2_ptrs,
			ctx->d_xu2_ptrs, ctx->d_yu2_ptrs, ctx->d_two_xuyu_ptrs, ctx->d_u4_ptrs,
			ctx->d_goff_ptrs, ctx->d_f_freq_ptrs,
			ctx->d_lbfgs_params, ctx->d_lbfgs_out, total_particles);
	}
	else
	{
		k_evalDefocusDiagnosticsFP64<false, false><<<total_particles, 256, 0, ctx->stream>>>(
			ctx->d_lbfgs_P2, ctx->d_lbfgs_OP, ctx->d_lbfgs_O2, NULL,
			ctx->d_lbfgs_part_og, ctx->d_lbfgs_part_offsets,
			ctx->d_og_n_active, ctx->d_u2_ptrs,
			ctx->d_xu2_ptrs, ctx->d_yu2_ptrs, ctx->d_two_xuyu_ptrs, ctx->d_u4_ptrs,
			ctx->d_goff_ptrs, ctx->d_f_freq_ptrs,
			ctx->d_lbfgs_params, ctx->d_lbfgs_out, total_particles);
	}

	if (cudaGetLastError() != cudaSuccess)
		return false;

	if (cudaMemcpyAsync(ctx->h_lbfgs_out, ctx->d_lbfgs_out, out_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
	    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
		return false;

	if (h_ehv_out != ctx->h_lbfgs_out)
		std::memcpy(h_ehv_out, ctx->h_lbfgs_out, out_bytes);
	return true;
}

bool cudaCtfRefineEvalDefocus1DCost(
	CudaCtfRefineContext *ctx,
	int total_particles,
	const double *h_part_params,
	double *h_cost_out)
{
	if (!ctx || !ctx->use_gpu_lbfgs || total_particles <= 0 || total_particles > ctx->lbfgs_max_particles ||
	    h_part_params == NULL || h_cost_out == NULL)
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const size_t in_bytes  = static_cast<size_t>(total_particles) * 7ULL * sizeof(double);
	const size_t out_bytes = static_cast<size_t>(total_particles) * sizeof(double);

	if (h_part_params != ctx->h_lbfgs_params)
		std::memcpy(ctx->h_lbfgs_params, h_part_params, in_bytes);

	if (cudaMemcpyAsync(ctx->d_lbfgs_params, ctx->h_lbfgs_params, in_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		return false;

	if (ctx->lbfgs_folded_ready && ctx->lbfgs_gamma0_ready && ctx->d_lbfgs_gamma0 != NULL)
	{
		k_evalDefocus1DCostFP64<true, true><<<total_particles, 256, 0, ctx->stream>>>(
			ctx->d_lbfgs_P2, ctx->d_lbfgs_OP, ctx->d_lbfgs_O2, ctx->d_lbfgs_gamma0,
			ctx->d_lbfgs_part_og, ctx->d_lbfgs_part_offsets,
			ctx->d_og_n_active, ctx->d_u2_ptrs,
			ctx->d_xu2_ptrs, ctx->d_yu2_ptrs, ctx->d_two_xuyu_ptrs, ctx->d_u4_ptrs, ctx->d_goff_ptrs,
			ctx->d_lbfgs_params, ctx->d_lbfgs_out, total_particles);
	}
	else if (ctx->lbfgs_folded_ready)
	{
		k_evalDefocus1DCostFP64<false, true><<<total_particles, 256, 0, ctx->stream>>>(
			ctx->d_lbfgs_P2, ctx->d_lbfgs_OP, ctx->d_lbfgs_O2, NULL,
			ctx->d_lbfgs_part_og, ctx->d_lbfgs_part_offsets,
			ctx->d_og_n_active, ctx->d_u2_ptrs,
			ctx->d_xu2_ptrs, ctx->d_yu2_ptrs, ctx->d_two_xuyu_ptrs, ctx->d_u4_ptrs, ctx->d_goff_ptrs,
			ctx->d_lbfgs_params, ctx->d_lbfgs_out, total_particles);
	}
	else
	{
		k_evalDefocus1DCostFP64<false, false><<<total_particles, 256, 0, ctx->stream>>>(
			ctx->d_lbfgs_P2, ctx->d_lbfgs_OP, ctx->d_lbfgs_O2, NULL,
			ctx->d_lbfgs_part_og, ctx->d_lbfgs_part_offsets,
			ctx->d_og_n_active, ctx->d_u2_ptrs,
			ctx->d_xu2_ptrs, ctx->d_yu2_ptrs, ctx->d_two_xuyu_ptrs, ctx->d_u4_ptrs, ctx->d_goff_ptrs,
			ctx->d_lbfgs_params, ctx->d_lbfgs_out, total_particles);
	}

	if (cudaGetLastError() != cudaSuccess)
		return false;

	if (cudaMemcpyAsync(ctx->h_lbfgs_out, ctx->d_lbfgs_out, out_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
	    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
		return false;

	if (h_cost_out != ctx->h_lbfgs_out)
		std::memcpy(h_cost_out, ctx->h_lbfgs_out, out_bytes);
	return true;
}

bool cudaCtfRefineSolveDefocus1D(
	CudaCtfRefineContext *ctx,
	int total_particles,
	const double *h_part_params,
	const double *h_prior_dz_plane,
	const double *h_prior_alpha,
	int max_iters,
	double eps_tol,
	double *h_dz_out,
	int *h_conv_out)
{
	if (!ctx || !ctx->use_gpu_lbfgs || total_particles <= 0 || total_particles > ctx->lbfgs_max_particles ||
	    h_part_params == NULL || h_dz_out == NULL || h_conv_out == NULL)
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const size_t in_bytes = static_cast<size_t>(total_particles) * 7ULL * sizeof(double);
	const size_t p_bytes  = static_cast<size_t>(total_particles) * sizeof(double);
	const size_t c_bytes  = static_cast<size_t>(total_particles) * sizeof(int);

	if (h_part_params != ctx->h_lbfgs_params)
		std::memcpy(ctx->h_lbfgs_params, h_part_params, in_bytes);

	if (cudaMemcpyAsync(ctx->d_lbfgs_params, ctx->h_lbfgs_params, in_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		return false;

	const double *d_prior_dz = NULL;
	const double *d_prior_al = NULL;
	if (h_prior_dz_plane != NULL && h_prior_alpha != NULL)
	{
		if (cudaMemcpyAsync(ctx->d_lbfgs_prior_dz, h_prior_dz_plane, p_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
		    cudaMemcpyAsync(ctx->d_lbfgs_prior_alpha, h_prior_alpha, p_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
			return false;
		d_prior_dz = ctx->d_lbfgs_prior_dz;
		d_prior_al = ctx->d_lbfgs_prior_alpha;
	}

	if (ctx->lbfgs_folded_ready && ctx->lbfgs_gamma0_ready && ctx->d_lbfgs_gamma0 != NULL)
	{
		k_solveDefocus1DFP64<true, true><<<total_particles, 256, 0, ctx->stream>>>(
			ctx->d_lbfgs_P2, ctx->d_lbfgs_OP, ctx->d_lbfgs_O2, ctx->d_lbfgs_gamma0,
			ctx->d_lbfgs_part_og, ctx->d_lbfgs_part_offsets,
			ctx->d_og_n_active, ctx->d_u2_ptrs,
			ctx->d_xu2_ptrs, ctx->d_yu2_ptrs, ctx->d_two_xuyu_ptrs, ctx->d_u4_ptrs, ctx->d_goff_ptrs,
			ctx->d_lbfgs_params, d_prior_dz, d_prior_al,
			ctx->d_lbfgs_out, ctx->d_lbfgs_conv,
			total_particles, max_iters, eps_tol);
	}
	else if (ctx->lbfgs_folded_ready)
	{
		k_solveDefocus1DFP64<false, true><<<total_particles, 256, 0, ctx->stream>>>(
			ctx->d_lbfgs_P2, ctx->d_lbfgs_OP, ctx->d_lbfgs_O2, NULL,
			ctx->d_lbfgs_part_og, ctx->d_lbfgs_part_offsets,
			ctx->d_og_n_active, ctx->d_u2_ptrs,
			ctx->d_xu2_ptrs, ctx->d_yu2_ptrs, ctx->d_two_xuyu_ptrs, ctx->d_u4_ptrs, ctx->d_goff_ptrs,
			ctx->d_lbfgs_params, d_prior_dz, d_prior_al,
			ctx->d_lbfgs_out, ctx->d_lbfgs_conv,
			total_particles, max_iters, eps_tol);
	}
	else
	{
		k_solveDefocus1DFP64<false, false><<<total_particles, 256, 0, ctx->stream>>>(
			ctx->d_lbfgs_P2, ctx->d_lbfgs_OP, ctx->d_lbfgs_O2, NULL,
			ctx->d_lbfgs_part_og, ctx->d_lbfgs_part_offsets,
			ctx->d_og_n_active, ctx->d_u2_ptrs,
			ctx->d_xu2_ptrs, ctx->d_yu2_ptrs, ctx->d_two_xuyu_ptrs, ctx->d_u4_ptrs, ctx->d_goff_ptrs,
			ctx->d_lbfgs_params, d_prior_dz, d_prior_al,
			ctx->d_lbfgs_out, ctx->d_lbfgs_conv,
			total_particles, max_iters, eps_tol);
	}

	if (cudaGetLastError() != cudaSuccess)
		return false;

	if (cudaMemcpyAsync(ctx->h_lbfgs_out, ctx->d_lbfgs_out, p_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
	    cudaMemcpyAsync(ctx->h_lbfgs_conv, ctx->d_lbfgs_conv, c_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
	    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
		return false;

	if (h_dz_out != ctx->h_lbfgs_out)
		std::memcpy(h_dz_out, ctx->h_lbfgs_out, p_bytes);
	if (h_conv_out != ctx->h_lbfgs_conv)
		std::memcpy(h_conv_out, ctx->h_lbfgs_conv, c_bytes);
	return true;
}

bool cudaCtfRefineUpdateBatchParams(
	CudaCtfRefineContext *ctx,
	int n_particles)
{
	if (!ctx || n_particles <= 0 || n_particles > ctx->batch_cap)
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const int slot = ctx->cur_slot;
	const size_t params_bytes = static_cast<size_t>(n_particles) * sizeof(CudaCtfParticleParams);
	if (cudaMemcpyAsync(ctx->d_params, ctx->h_params[slot], params_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
	    cudaEventRecord(ctx->h2d_done[slot], ctx->stream) != cudaSuccess)
		return false;
	ctx->h2d_pending[slot] = true;
	return true;
}

bool cudaCtfRefineAccumulateEstimators(
	CudaCtfRefineContext *ctx,
	int n_particles,
	bool do_tilt,
	bool do_aberr,
	bool do_mag,
	bool sync_stream)
{
	if (!ctx || n_particles <= 0 || n_particles > ctx->batch_cap)
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const int opt_mode = getCtfGpuOptMode();
	const int block_x = 256;

	// Live =2 self-check: compare zero-atomic pixel-stationary Stage B vs legacy atomic Stage B
	if (opt_mode == 2)
	{
		static std::atomic<int> stageb_checks(0);
		if (stageb_checks.fetch_add(1, std::memory_order_relaxed) < 8)
		{
			const int ogc = ctx->num_optics;
			const size_t n2d = static_cast<size_t>(ctx->n2d);
			const dim3 grid_legacy((ctx->n2d + block_x - 1) / block_x, n_particles, 1);
			const dim3 grid_stat((ctx->n2d + block_x - 1) / block_x, 1, 1);

			double max_rel_err = 0.0;
			auto verifyPair = [&](const char *name, const double *opt_h, const double *ref_h, size_t count)
			{
				for (size_t i = 0; i < count; i++)
				{
					const double ov = opt_h[i];
					const double rv = ref_h[i];
					if (!std::isfinite(ov) || !std::isfinite(rv))
					{
						REPORT_ERROR(std::string("RELION_CTF_GPU_OPT=2 Stage B self-check FAILED (non-finite) in ") + name);
					}
					const double ad = std::fabs(ov - rv);
					const double rel = ad / std::max(1e-30, std::fabs(rv));
					if (ad > 1e-18 + 1e-11 * std::fabs(rv))
					{
						REPORT_ERROR(std::string("RELION_CTF_GPU_OPT=2 Stage B self-check FAILED in ") + name
							+ ": abs_err=" + std::to_string(ad) + " rel_err=" + std::to_string(rel));
					}
					if (rel > max_rel_err) max_rel_err = rel;
				}
			};

			if (do_tilt && ctx->d_tilt_xy_ptrs != NULL)
			{
				const cufftDoubleComplex *pred_for_tilt = ctx->any_odd_zernike ? ctx->d_predNT : ctx->d_predT;
				std::vector<cufftDoubleComplex *> d_ref_xy(ogc, NULL), d_opt_xy(ogc, NULL);
				std::vector<double *> d_ref_w(ogc, NULL), d_opt_w(ogc, NULL);
				cufftDoubleComplex **dp_ref_xy = NULL, **dp_opt_xy = NULL;
				double **dp_ref_w = NULL, **dp_opt_w = NULL;
				bool ok = true;
				for (int og = 0; og < ogc && ok; og++)
				{
					ok = (cudaMalloc(&d_ref_xy[og], n2d * sizeof(cufftDoubleComplex)) == cudaSuccess
					   && cudaMalloc(&d_opt_xy[og], n2d * sizeof(cufftDoubleComplex)) == cudaSuccess
					   && cudaMalloc(&d_ref_w[og], n2d * sizeof(double)) == cudaSuccess
					   && cudaMalloc(&d_opt_w[og], n2d * sizeof(double)) == cudaSuccess
					   && cudaMemsetAsync(d_ref_xy[og], 0, n2d * sizeof(cufftDoubleComplex), ctx->stream) == cudaSuccess
					   && cudaMemsetAsync(d_opt_xy[og], 0, n2d * sizeof(cufftDoubleComplex), ctx->stream) == cudaSuccess
					   && cudaMemsetAsync(d_ref_w[og], 0, n2d * sizeof(double), ctx->stream) == cudaSuccess
					   && cudaMemsetAsync(d_opt_w[og], 0, n2d * sizeof(double), ctx->stream) == cudaSuccess);
				}
				if (ok)
				{
					ok = (cudaMalloc(&dp_ref_xy, ogc * sizeof(cufftDoubleComplex *)) == cudaSuccess
					   && cudaMalloc(&dp_opt_xy, ogc * sizeof(cufftDoubleComplex *)) == cudaSuccess
					   && cudaMalloc(&dp_ref_w, ogc * sizeof(double *)) == cudaSuccess
					   && cudaMalloc(&dp_opt_w, ogc * sizeof(double *)) == cudaSuccess
					   && cudaMemcpyAsync(dp_ref_xy, d_ref_xy.data(), ogc * sizeof(cufftDoubleComplex *), cudaMemcpyHostToDevice, ctx->stream) == cudaSuccess
					   && cudaMemcpyAsync(dp_opt_xy, d_opt_xy.data(), ogc * sizeof(cufftDoubleComplex *), cudaMemcpyHostToDevice, ctx->stream) == cudaSuccess
					   && cudaMemcpyAsync(dp_ref_w, d_ref_w.data(), ogc * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) == cudaSuccess
					   && cudaMemcpyAsync(dp_opt_w, d_opt_w.data(), ogc * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) == cudaSuccess);
				}
				if (ok)
				{
					k_accumulateTiltFP64<<<grid_legacy, block_x, 0, ctx->stream>>>(
						ctx->d_obs, pred_for_tilt, ctx->d_params,
						ctx->d_gamma_ptrs, ctx->d_og_has_mag, ctx->d_og_mag,
						dp_ref_xy, dp_ref_w, n_particles, ctx->cfg.box_size, ctx->sh);
					k_accumulateTiltPixelStationaryFP64<<<grid_stat, block_x, 0, ctx->stream>>>(
						ctx->d_obs, pred_for_tilt, ctx->d_params,
						ctx->d_gamma_ptrs, ctx->d_og_has_mag, ctx->d_og_mag,
						dp_opt_xy, dp_opt_w, n_particles, ctx->cfg.box_size, ctx->sh);
					std::vector<double> h_ref_xy(n2d * 2), h_opt_xy(n2d * 2), h_ref_w(n2d), h_opt_w(n2d);
					for (int og = 0; og < ogc && ok; og++)
					{
						ok = (cudaMemcpyAsync(h_ref_xy.data(), d_ref_xy[og], n2d * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost, ctx->stream) == cudaSuccess
						   && cudaMemcpyAsync(h_opt_xy.data(), d_opt_xy[og], n2d * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost, ctx->stream) == cudaSuccess
						   && cudaMemcpyAsync(h_ref_w.data(), d_ref_w[og], n2d * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) == cudaSuccess
						   && cudaMemcpyAsync(h_opt_w.data(), d_opt_w[og], n2d * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) == cudaSuccess
						   && cudaStreamSynchronize(ctx->stream) == cudaSuccess);
						if (ok)
						{
							verifyPair("Tilt.xy", h_opt_xy.data(), h_ref_xy.data(), n2d * 2);
							verifyPair("Tilt.w",  h_opt_w.data(),  h_ref_w.data(),  n2d);
						}
					}
				}
				for (int og = 0; og < ogc; og++)
				{
					if (d_ref_xy[og]) cudaFree(d_ref_xy[og]);
					if (d_opt_xy[og]) cudaFree(d_opt_xy[og]);
					if (d_ref_w[og])  cudaFree(d_ref_w[og]);
					if (d_opt_w[og])  cudaFree(d_opt_w[og]);
				}
				if (dp_ref_xy) cudaFree(dp_ref_xy);
				if (dp_opt_xy) cudaFree(dp_opt_xy);
				if (dp_ref_w)  cudaFree(dp_ref_w);
				if (dp_opt_w)  cudaFree(dp_opt_w);
				if (!ok) REPORT_ERROR("RELION_CTF_GPU_OPT=2 Stage B Tilt self-check CUDA error.");
			}

			if (do_aberr && ctx->d_aberr_ptrs != NULL)
			{
				const size_t cnt = n2d * 5ULL;
				std::vector<double *> d_ref_ab(ogc, NULL), d_opt_ab(ogc, NULL);
				double **dp_ref_ab = NULL, **dp_opt_ab = NULL;
				bool ok = true;
				for (int og = 0; og < ogc && ok; og++)
				{
					ok = (cudaMalloc(&d_ref_ab[og], cnt * sizeof(double)) == cudaSuccess
					   && cudaMalloc(&d_opt_ab[og], cnt * sizeof(double)) == cudaSuccess
					   && cudaMemsetAsync(d_ref_ab[og], 0, cnt * sizeof(double), ctx->stream) == cudaSuccess
					   && cudaMemsetAsync(d_opt_ab[og], 0, cnt * sizeof(double), ctx->stream) == cudaSuccess);
				}
				if (ok)
				{
					ok = (cudaMalloc(&dp_ref_ab, ogc * sizeof(double *)) == cudaSuccess
					   && cudaMalloc(&dp_opt_ab, ogc * sizeof(double *)) == cudaSuccess
					   && cudaMemcpyAsync(dp_ref_ab, d_ref_ab.data(), ogc * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) == cudaSuccess
					   && cudaMemcpyAsync(dp_opt_ab, d_opt_ab.data(), ogc * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) == cudaSuccess);
				}
				if (ok)
				{
					k_accumulateAberrFP64<<<grid_legacy, block_x, 0, ctx->stream>>>(
						ctx->d_obs, ctx->d_predT, ctx->d_params,
						ctx->d_og_has_mag, ctx->d_og_mag,
						dp_ref_ab, n_particles, ctx->cfg.box_size, ctx->sh);
					k_accumulateAberrPixelStationaryFP64<<<grid_stat, block_x, 0, ctx->stream>>>(
						ctx->d_obs, ctx->d_predT, ctx->d_params,
						ctx->d_og_has_mag, ctx->d_og_mag,
						dp_opt_ab, n_particles, ctx->cfg.box_size, ctx->sh);
					std::vector<double> h_ref(cnt), h_opt(cnt);
					for (int og = 0; og < ogc && ok; og++)
					{
						ok = (cudaMemcpyAsync(h_ref.data(), d_ref_ab[og], cnt * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) == cudaSuccess
						   && cudaMemcpyAsync(h_opt.data(), d_opt_ab[og], cnt * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) == cudaSuccess
						   && cudaStreamSynchronize(ctx->stream) == cudaSuccess);
						if (ok) verifyPair("Aberr", h_opt.data(), h_ref.data(), cnt);
					}
				}
				for (int og = 0; og < ogc; og++)
				{
					if (d_ref_ab[og]) cudaFree(d_ref_ab[og]);
					if (d_opt_ab[og]) cudaFree(d_opt_ab[og]);
				}
				if (dp_ref_ab) cudaFree(dp_ref_ab);
				if (dp_opt_ab) cudaFree(dp_opt_ab);
				if (!ok) REPORT_ERROR("RELION_CTF_GPU_OPT=2 Stage B Aberr self-check CUDA error.");
			}

			if (do_mag && ctx->d_mag_ptrs != NULL)
			{
				const size_t cnt = n2d * 5ULL;
				std::vector<double *> d_ref_mg(ogc, NULL), d_opt_mg(ogc, NULL);
				double **dp_ref_mg = NULL, **dp_opt_mg = NULL;
				bool ok = true;
				for (int og = 0; og < ogc && ok; og++)
				{
					ok = (cudaMalloc(&d_ref_mg[og], cnt * sizeof(double)) == cudaSuccess
					   && cudaMalloc(&d_opt_mg[og], cnt * sizeof(double)) == cudaSuccess
					   && cudaMemsetAsync(d_ref_mg[og], 0, cnt * sizeof(double), ctx->stream) == cudaSuccess
					   && cudaMemsetAsync(d_opt_mg[og], 0, cnt * sizeof(double), ctx->stream) == cudaSuccess);
				}
				if (ok)
				{
					ok = (cudaMalloc(&dp_ref_mg, ogc * sizeof(double *)) == cudaSuccess
					   && cudaMalloc(&dp_opt_mg, ogc * sizeof(double *)) == cudaSuccess
					   && cudaMemcpyAsync(dp_ref_mg, d_ref_mg.data(), ogc * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) == cudaSuccess
					   && cudaMemcpyAsync(dp_opt_mg, d_opt_mg.data(), ogc * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) == cudaSuccess);
				}
				if (ok)
				{
					k_accumulateMagFP64<<<grid_legacy, block_x, 0, ctx->stream>>>(
						ctx->d_proj0, ctx->d_proj1, ctx->d_obs, ctx->d_predT, ctx->d_params,
						ctx->d_gamma_ptrs, ctx->d_phase_ptrs, ctx->d_mtf_ptrs,
						ctx->d_og_has_mag, ctx->d_og_mag, dp_ref_mg,
						n_particles, ctx->cfg.box_size, ctx->sh,
						ctx->cfg.vol_xdim, ctx->cfg.vol_ydim, ctx->cfg.vol_zdim,
						ctx->cfg.vol_start_y, ctx->cfg.vol_start_z);
					k_accumulateMagPixelStationaryFP64<<<grid_stat, block_x, 0, ctx->stream>>>(
						ctx->d_proj0, ctx->d_proj1, ctx->d_obs, ctx->d_predT, ctx->d_params,
						ctx->d_gamma_ptrs, ctx->d_phase_ptrs, ctx->d_mtf_ptrs,
						ctx->d_og_has_mag, ctx->d_og_mag, dp_opt_mg,
						n_particles, ctx->cfg.box_size, ctx->sh,
						ctx->cfg.vol_xdim, ctx->cfg.vol_ydim, ctx->cfg.vol_zdim,
						ctx->cfg.vol_start_y, ctx->cfg.vol_start_z);
					std::vector<double> h_ref(cnt), h_opt(cnt);
					for (int og = 0; og < ogc && ok; og++)
					{
						ok = (cudaMemcpyAsync(h_ref.data(), d_ref_mg[og], cnt * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) == cudaSuccess
						   && cudaMemcpyAsync(h_opt.data(), d_opt_mg[og], cnt * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) == cudaSuccess
						   && cudaStreamSynchronize(ctx->stream) == cudaSuccess);
						if (ok) verifyPair("Mag", h_opt.data(), h_ref.data(), cnt);
					}
				}
				for (int og = 0; og < ogc; og++)
				{
					if (d_ref_mg[og]) cudaFree(d_ref_mg[og]);
					if (d_opt_mg[og]) cudaFree(d_opt_mg[og]);
				}
				if (dp_ref_mg) cudaFree(dp_ref_mg);
				if (dp_opt_mg) cudaFree(dp_opt_mg);
				if (!ok) REPORT_ERROR("RELION_CTF_GPU_OPT=2 Stage B Mag self-check CUDA error.");
			}

			std::cout << " [RELION_CTF_GPU_OPT=2] PASS Stage B zero-atomic self-check (n=" << n_particles
			          << ", tilt=" << (do_tilt ? 1 : 0) << ", aberr=" << (do_aberr ? 1 : 0)
			          << ", mag=" << (do_mag ? 1 : 0) << ", max_rel_err=" << max_rel_err << ")" << std::endl;
		}
	}

	if (opt_mode == 0)
	{
		const dim3 grid((ctx->n2d + block_x - 1) / block_x, n_particles, 1);

		if (do_tilt && ctx->d_tilt_xy_ptrs != NULL)
		{
			const cufftDoubleComplex *pred_for_tilt = ctx->any_odd_zernike ? ctx->d_predNT : ctx->d_predT;
			k_accumulateTiltFP64<<<grid, block_x, 0, ctx->stream>>>(
				ctx->d_obs, pred_for_tilt, ctx->d_params,
				ctx->d_gamma_ptrs, ctx->d_og_has_mag, ctx->d_og_mag,
				ctx->d_tilt_xy_ptrs, ctx->d_tilt_w_ptrs,
				n_particles, ctx->cfg.box_size, ctx->sh);
		}

		if (do_aberr && ctx->d_aberr_ptrs != NULL)
		{
			k_accumulateAberrFP64<<<grid, block_x, 0, ctx->stream>>>(
				ctx->d_obs, ctx->d_predT, ctx->d_params,
				ctx->d_og_has_mag, ctx->d_og_mag,
				ctx->d_aberr_ptrs,
				n_particles, ctx->cfg.box_size, ctx->sh);
		}

		if (do_mag && ctx->d_mag_ptrs != NULL)
		{
			k_accumulateMagFP64<<<grid, block_x, 0, ctx->stream>>>(
				ctx->d_proj0, ctx->d_proj1,
				ctx->d_obs, ctx->d_predT, ctx->d_params,
				ctx->d_gamma_ptrs, ctx->d_phase_ptrs, ctx->d_mtf_ptrs,
				ctx->d_og_has_mag, ctx->d_og_mag,
				ctx->d_mag_ptrs,
				n_particles, ctx->cfg.box_size, ctx->sh,
				ctx->cfg.vol_xdim, ctx->cfg.vol_ydim, ctx->cfg.vol_zdim,
				ctx->cfg.vol_start_y, ctx->cfg.vol_start_z);
		}

		return cudaGetLastError() == cudaSuccess
		    && cudaStreamSynchronize(ctx->stream) == cudaSuccess;
	}

	// Zero-atomic pixel-stationary Stage B launch
	const dim3 grid((ctx->n2d + block_x - 1) / block_x, 1, 1);

	if (do_tilt && ctx->d_tilt_xy_ptrs != NULL)
	{
		const cufftDoubleComplex *pred_for_tilt = ctx->any_odd_zernike ? ctx->d_predNT : ctx->d_predT;
		k_accumulateTiltPixelStationaryFP64<<<grid, block_x, 0, ctx->stream>>>(
			ctx->d_obs, pred_for_tilt, ctx->d_params,
			ctx->d_gamma_ptrs, ctx->d_og_has_mag, ctx->d_og_mag,
			ctx->d_tilt_xy_ptrs, ctx->d_tilt_w_ptrs,
			n_particles, ctx->cfg.box_size, ctx->sh);
	}

	if (do_aberr && ctx->d_aberr_ptrs != NULL)
	{
		k_accumulateAberrPixelStationaryFP64<<<grid, block_x, 0, ctx->stream>>>(
			ctx->d_obs, ctx->d_predT, ctx->d_params,
			ctx->d_og_has_mag, ctx->d_og_mag,
			ctx->d_aberr_ptrs,
			n_particles, ctx->cfg.box_size, ctx->sh);
	}

	if (do_mag && ctx->d_mag_ptrs != NULL)
	{
		k_accumulateMagPixelStationaryFP64<<<grid, block_x, 0, ctx->stream>>>(
			ctx->d_proj0, ctx->d_proj1,
			ctx->d_obs, ctx->d_predT, ctx->d_params,
			ctx->d_gamma_ptrs, ctx->d_phase_ptrs, ctx->d_mtf_ptrs,
			ctx->d_og_has_mag, ctx->d_og_mag,
			ctx->d_mag_ptrs,
			n_particles, ctx->cfg.box_size, ctx->sh,
			ctx->cfg.vol_xdim, ctx->cfg.vol_ydim, ctx->cfg.vol_zdim,
			ctx->cfg.vol_start_y, ctx->cfg.vol_start_z);
	}

	if (cudaGetLastError() != cudaSuccess)
		return false;

	if (sync_stream)
		return cudaStreamSynchronize(ctx->stream) == cudaSuccess;

	return true;
}

bool cudaCtfRefineResetOpticsAccumulators(
	CudaCtfRefineContext *ctx,
	int og,
	bool reset_tilt,
	bool reset_aberr,
	bool reset_mag)
{
	if (!ctx || og < 0 || og >= ctx->num_optics)
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	if (reset_tilt && og < static_cast<int>(ctx->d_tilt_xy_vec.size()) && ctx->d_tilt_xy_vec[og])
	{
		if (cudaMemsetAsync(ctx->d_tilt_xy_vec[og], 0, static_cast<size_t>(ctx->n2d) * sizeof(cufftDoubleComplex), ctx->stream) != cudaSuccess ||
		    cudaMemsetAsync(ctx->d_tilt_w_vec[og], 0, static_cast<size_t>(ctx->n2d) * sizeof(double), ctx->stream) != cudaSuccess)
			return false;
	}
	if (reset_aberr && og < static_cast<int>(ctx->d_aberr_vec.size()) && ctx->d_aberr_vec[og])
	{
		if (cudaMemsetAsync(ctx->d_aberr_vec[og], 0, static_cast<size_t>(ctx->n2d) * 5ULL * sizeof(double), ctx->stream) != cudaSuccess)
			return false;
	}
	if (reset_mag && og < static_cast<int>(ctx->d_mag_vec.size()) && ctx->d_mag_vec[og])
	{
		if (cudaMemsetAsync(ctx->d_mag_vec[og], 0, static_cast<size_t>(ctx->n2d) * 5ULL * sizeof(double), ctx->stream) != cudaSuccess)
			return false;
	}
	return cudaStreamSynchronize(ctx->stream) == cudaSuccess;
}

bool cudaCtfRefineDownloadTilt(
	CudaCtfRefineContext *ctx,
	int og,
	Complex *h_xy,
	RFLOAT *h_w)
{
	if (!ctx || og < 0 || og >= static_cast<int>(ctx->d_tilt_xy_vec.size()) || !ctx->d_tilt_xy_vec[og])
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	return downloadDoubleToComplex(h_xy, ctx->d_tilt_xy_vec[og], static_cast<size_t>(ctx->n2d), ctx->stream)
	    && downloadDoubleToRfloat(h_w, ctx->d_tilt_w_vec[og], static_cast<size_t>(ctx->n2d), ctx->stream);
}

bool cudaCtfRefineDownloadAberr(
	CudaCtfRefineContext *ctx,
	int og,
	RFLOAT *h_Axx,
	RFLOAT *h_Axy,
	RFLOAT *h_Ayy,
	RFLOAT *h_bx,
	RFLOAT *h_by)
{
	if (!ctx || og < 0 || og >= static_cast<int>(ctx->d_aberr_vec.size()) || !ctx->d_aberr_vec[og])
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const size_t n = static_cast<size_t>(ctx->n2d);
	const double *base = ctx->d_aberr_vec[og];
	return downloadDoubleToRfloat(h_Axx, base + 0 * n, n, ctx->stream)
	    && downloadDoubleToRfloat(h_Axy, base + 1 * n, n, ctx->stream)
	    && downloadDoubleToRfloat(h_Ayy, base + 2 * n, n, ctx->stream)
	    && downloadDoubleToRfloat(h_bx,  base + 3 * n, n, ctx->stream)
	    && downloadDoubleToRfloat(h_by,  base + 4 * n, n, ctx->stream);
}

bool cudaCtfRefineDownloadMag(
	CudaCtfRefineContext *ctx,
	int og,
	double *h_mag_eqs_5doubles)
{
	if (!ctx || og < 0 || og >= static_cast<int>(ctx->d_mag_vec.size()) || !ctx->d_mag_vec[og])
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const size_t bytes = static_cast<size_t>(ctx->n2d) * 5ULL * sizeof(double);
	return cudaMemcpyAsync(h_mag_eqs_5doubles, ctx->d_mag_vec[og], bytes, cudaMemcpyDeviceToHost, ctx->stream) == cudaSuccess
	    && cudaStreamSynchronize(ctx->stream) == cudaSuccess;
}

#endif // _CUDA_ENABLED
