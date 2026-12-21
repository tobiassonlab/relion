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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <cufft.h>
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

// Kernel 3: Extract compact (P2, OP, O2_sum) per particle for ModularCtfOptimisation
__global__ void k_extractDefocusCompactFP64(
	const cufftDoubleComplex * __restrict__ d_obs,
	const cufftDoubleComplex * __restrict__ d_predT,
	const CudaCtfParticleParams * __restrict__ d_params,
	const int * __restrict__ d_og_n_active,
	const int * const * __restrict__ d_active_pix_ptrs,
	const double * const * __restrict__ d_active_w_ptrs,
	const size_t * __restrict__ d_batch_offsets,
	double * __restrict__ d_P2,
	double * __restrict__ d_OP,
	double * __restrict__ d_O2,
	int n_particles,
	int n2d)
{
	const int b = static_cast<int>(blockIdx.x);
	if (b >= n_particles) return;

	const int og = d_params[b].og_idx;
	const int n_act = d_og_n_active[og];
	const int *pix_arr = d_active_pix_ptrs[og];
	const double *w_arr = d_active_w_ptrs[og];
	const size_t out_off = d_batch_offsets[b];
	const cufftDoubleComplex *obs_p = d_obs + static_cast<size_t>(b) * static_cast<size_t>(n2d);
	const cufftDoubleComplex *prd_p = d_predT + static_cast<size_t>(b) * static_cast<size_t>(n2d);

	double local_o2 = 0.0;
	for (int k = static_cast<int>(threadIdx.x); k < n_act; k += static_cast<int>(blockDim.x))
	{
		const int idx2d = pix_arr[k];
		const double w = w_arr[k];
		const cufftDoubleComplex o = obs_p[idx2d];
		const cufftDoubleComplex pr = prd_p[idx2d];
		d_P2[out_off + static_cast<size_t>(k)] = w * (pr.x * pr.x + pr.y * pr.y);
		d_OP[out_off + static_cast<size_t>(k)] = w * (o.x * pr.x + o.y * pr.y);
		local_o2 += w * (o.x * o.x + o.y * o.y);
	}

	__shared__ double s_o2[256];
	const int tid = static_cast<int>(threadIdx.x);
	s_o2[tid] = local_o2;
	__syncthreads();

	for (int stride = 128; stride > 0; stride >>= 1)
	{
		if (tid < stride)
			s_o2[tid] += s_o2[tid + stride];
		__syncthreads();
	}

	if (tid == 0)
		d_O2[b] = s_o2[0];
}

__device__ __forceinline__ double warpReduceSumFP64(double val)
{
	#pragma unroll
	for (int offset = 16; offset > 0; offset >>= 1)
		val += __shfl_down_sync(0xffffffffu, val, offset);
	return val;
}

// Kernel 4: GPU L-BFGS gradAndValue for ModularCtfOptimisation
// Uses warp-shuffle reduction (512 B shared memory vs 16 KiB) and active_param_mask.
__global__ void k_evalDefocusGradAndValueFP64(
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
	double * __restrict__ d_part_out,          // [pc * 8]
	int total_particles,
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
	const double *goff_arr = (d_goff_ptrs != NULL) ? d_goff_ptrs[og] : NULL;

	const double *pp = d_part_params + static_cast<size_t>(p) * 7;
	const double ph = pp[0];
	const double dz = pp[1];
	const double a1 = pp[2];
	const double a2 = pp[3];
	const double cs = pp[4];
	const double bf = pp[5];
	const double kf = pp[6];

	const double dz_p_a1 = dz + a1;
	const double dz_m_a1 = dz - a1;
	const bool bf_zero = (bf == 0.0);
	const double neg_bf_4 = -0.25 * bf;
	const bool need_ph = (active_param_mask & (1u << 0)) != 0;
	const bool need_dz = (active_param_mask & (1u << 1)) != 0;
	const bool need_a1 = (active_param_mask & (1u << 2)) != 0;
	const bool need_a2 = (active_param_mask & (1u << 3)) != 0;
	const bool need_cs = (active_param_mask & (1u << 4)) != 0;
	const bool need_bf = (active_param_mask & (1u << 5)) != 0;
	const bool need_kf = (active_param_mask & (1u << 6)) != 0;
	const bool need_gamma_grad = need_ph || need_dz || need_a1 || need_a2 || need_cs;

	double e_sum = 0.0;
	double g_ph = 0.0, g_dz = 0.0, g_a1 = 0.0, g_a2 = 0.0;
	double g_cs = 0.0, g_bf = 0.0, g_kf = 0.0;

	for (int k = static_cast<int>(threadIdx.x); k < n_act; k += static_cast<int>(blockDim.x))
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

		const double env = bf_zero ? 1.0 : exp(neg_bf_4 * u2);
		const double wave = -sg;
		const double kf_env = kf * env;
		const double ctfVal = kf_env * wave;

		const double p2 = p2_arr[k];
		const double op = op_arr[k];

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

	const int tid = static_cast<int>(threadIdx.x);
	const int lane = tid & 31;
	const int warp = tid >> 5;

	double vals[8] = {e_sum, g_ph, g_dz, g_a1, g_a2, g_cs, g_bf, g_kf};
	__shared__ double s_warp[8][8];

	#pragma unroll
	for (int r = 0; r < 8; r++)
	{
		if (r == 0 || ((active_param_mask & (1u << (r - 1))) != 0))
		{
			double v = warpReduceSumFP64(vals[r]);
			if (lane == 0) s_warp[r][warp] = v;
		}
		else if (lane == 0)
		{
			s_warp[r][warp] = 0.0;
		}
	}
	__syncthreads();

	if (warp == 0)
	{
		double *out_p = d_part_out + static_cast<size_t>(p) * 8;
		#pragma unroll
		for (int r = 0; r < 8; r++)
		{
			if (r == 0 || ((active_param_mask & (1u << (r - 1))) != 0))
			{
				double v = (lane < 8) ? s_warp[r][lane] : 0.0;
				v = warpReduceSumFP64(v);
				if (lane == 0)
					out_p[r] = (r == 0) ? (v + d_O2[p]) : v;
			}
			else if (lane == 0)
			{
				out_p[r] = 0.0;
			}
		}
	}
}

// Kernel 4b: Stage-1 empirical-Bayes diagnostics (E[p], H[p], V[p]) in exact FP64
__global__ void k_evalDefocusDiagnosticsFP64(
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
	const double *xu2_arr = d_xu2_ptrs[og];
	const double *yu2_arr = d_yu2_ptrs[og];
	const double *xy2_arr = d_two_xuyu_ptrs[og];
	const double *u4_arr  = d_u4_ptrs[og];
	const double *goff_arr = (d_goff_ptrs != NULL) ? d_goff_ptrs[og] : NULL;
	const double *ff_arr   = d_f_freq_ptrs[og];

	const double *pp = d_part_params_k1 + static_cast<size_t>(p) * 8;
	const double ph = pp[0];
	const double dz = pp[1];
	const double a1 = pp[2];
	const double a2 = pp[3];
	const double cs = pp[4];
	const double bf = pp[5];
	const double kf = pp[6];
	const double K1 = pp[7];

	const double dz_p_a1 = dz + a1;
	const double dz_m_a1 = dz - a1;
	const bool bf_zero = (bf == 0.0);
	const double neg_bf_4 = -0.25 * bf;

	double e_sum = 0.0;
	double h_sum = 0.0;
	double v_sum = 0.0;

	for (int k = static_cast<int>(threadIdx.x); k < n_act; k += static_cast<int>(blockDim.x))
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

		const double env = bf_zero ? 1.0 : exp(neg_bf_4 * u2);
		const double kf_env = kf * env;
		const double ctfVal = kf_env * (-sg);

		const double p2 = p2_arr[k];
		const double op = op_arr[k];

		e_sum += ctfVal * (ctfVal * p2 - 2.0 * op);

		const double c_prime = K1 * u2 * kf_env * cg;
		const double cp2_p2 = (c_prime * c_prime) * p2;
		h_sum += cp2_p2;
		v_sum += __ldg(&ff_arr[k]) * cp2_p2;
	}

	const int tid = static_cast<int>(threadIdx.x);
	const int lane = tid & 31;
	const int warp = tid >> 5;
	__shared__ double s_warp[3][8];

	double vals[3] = {e_sum, h_sum, v_sum};
	#pragma unroll
	for (int r = 0; r < 3; r++)
	{
		double v = warpReduceSumFP64(vals[r]);
		if (lane == 0) s_warp[r][warp] = v;
	}
	__syncthreads();

	if (warp == 0)
	{
		double *out_p = d_ehv_out + static_cast<size_t>(p) * 3;
		#pragma unroll
		for (int r = 0; r < 3; r++)
		{
			double v = (lane < 8) ? s_warp[r][lane] : 0.0;
			v = warpReduceSumFP64(v);
			if (lane == 0)
				out_p[r] = (r == 0) ? (v + d_O2[p]) : (2.0 * v);
		}
	}
}

// Kernel 4c: Exact 1D defocus data cost using sin(gamma) only (for Stage 3A basin escape)
__global__ void k_evalDefocus1DCostFP64(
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
	const double *xu2_arr = d_xu2_ptrs[og];
	const double *yu2_arr = d_yu2_ptrs[og];
	const double *xy2_arr = d_two_xuyu_ptrs[og];
	const double *u4_arr  = d_u4_ptrs[og];
	const double *goff_arr = (d_goff_ptrs != NULL) ? d_goff_ptrs[og] : NULL;

	const double *pp = d_part_params + static_cast<size_t>(p) * 7;
	const double ph = pp[0];
	const double dz = pp[1];
	const double a1 = pp[2];
	const double a2 = pp[3];
	const double cs = pp[4];
	const double bf = pp[5];
	const double kf = pp[6];

	const double dz_p_a1 = dz + a1;
	const double dz_m_a1 = dz - a1;
	const bool bf_zero = (bf == 0.0);
	const double neg_bf_4 = -0.25 * bf;

	double e_sum = 0.0;
	for (int k = static_cast<int>(threadIdx.x); k < n_act; k += static_cast<int>(blockDim.x))
	{
		const double x2  = __ldg(&xu2_arr[k]);
		const double y2  = __ldg(&yu2_arr[k]);
		const double xy2 = __ldg(&xy2_arr[k]);
		const double u4k = __ldg(&u4_arr[k]);
		const double u2  = x2 + y2;
		const double goff = (goff_arr != NULL) ? __ldg(&goff_arr[k]) : 0.0;

		const double gamma = ph + dz_p_a1 * x2 + a2 * xy2 + dz_m_a1 * y2 + cs * u4k + goff;
		const double sg = sin(gamma);
		const double env = bf_zero ? 1.0 : exp(neg_bf_4 * u2);
		const double ctfVal = kf * env * (-sg);

		e_sum += ctfVal * (ctfVal * p2_arr[k] - 2.0 * op_arr[k]);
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
		double sum = (lane < 8) ? s_warp[lane] : 0.0;
		sum = warpReduceSumFP64(sum);
		if (lane == 0)
			d_cost_out[p] = sum + d_O2[p];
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
	int max_n_active = 0;
	bool any_odd_zernike = false;
	bool use_gpu_lbfgs = false;
	bool has_lbfgs_f_freq = false;
	int lbfgs_max_particles = 0;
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

	// Pinned host staging for batch inputs
	double *h_real = NULL;
	CudaCtfParticleParams *h_params = NULL;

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
	std::vector<double *> d_xu2_vec;
	std::vector<double *> d_yu2_vec;
	std::vector<double *> d_two_xuyu_vec;
	std::vector<double *> d_u4_vec;
	std::vector<double *> d_goff_vec;
	std::vector<double *> d_f_freq_vec;

	int **d_active_pix_ptrs = NULL;
	double **d_active_w_ptrs = NULL;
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
	int *d_lbfgs_part_og = NULL;
	size_t *d_lbfgs_part_offsets = NULL;
	double *d_lbfgs_params = NULL;
	double *d_lbfgs_out = NULL;
	double *h_lbfgs_params = NULL;
	double *h_lbfgs_out = NULL;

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

	if (ctx->h_real) cudaFreeHost(ctx->h_real);
	if (ctx->h_params) cudaFreeHost(ctx->h_params);
	if (ctx->h_lbfgs_params) cudaFreeHost(ctx->h_lbfgs_params);
	if (ctx->h_lbfgs_out) cudaFreeHost(ctx->h_lbfgs_out);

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
	for (double *p : ctx->d_xu2_vec) if (p) cudaFree(p);
	for (double *p : ctx->d_yu2_vec) if (p) cudaFree(p);
	for (double *p : ctx->d_two_xuyu_vec) if (p) cudaFree(p);
	for (double *p : ctx->d_u4_vec) if (p) cudaFree(p);
	for (double *p : ctx->d_goff_vec) if (p) cudaFree(p);
	for (double *p : ctx->d_f_freq_vec) if (p) cudaFree(p);

	if (ctx->d_active_pix_ptrs) cudaFree(ctx->d_active_pix_ptrs);
	if (ctx->d_active_w_ptrs) cudaFree(ctx->d_active_w_ptrs);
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
	const int host_thr = std::max(1, cfg.nr_omp_threads);
	bool allow_gpu_lbfgs = (fp64_ratio <= 4) ||
	                       (getCtfRegFastMode() >= 1 && sm_count >= 40 && sm_count >= host_thr * 2);
	if (const char *env_lbfgs = std::getenv("RELION_CTF_GPU_LBFGS"))
	{
		if (env_lbfgs[0] != '\0')
			allow_gpu_lbfgs = (std::atoi(env_lbfgs) != 0);
	}
	if (cfg.do_defocus && max_n_active > 0 && allow_gpu_lbfgs)
	{
		const size_t headroom = mem_free - base_required - safety_margin;
		size_t lbfgs_optics_bytes = 0;
		for (int og = 0; og < num_optics; og++)
		{
			if (optics[og].n_active > 0)
				lbfgs_optics_bytes += static_cast<size_t>(optics[og].n_active) * 6ULL * sizeof(double);
		}
		if (headroom > lbfgs_optics_bytes + (32ULL << 20))
		{
			const size_t avail_for_parts = headroom - lbfgs_optics_bytes;
			const size_t max_budget = (avail_for_parts >= (512ULL << 20)) ? (256ULL << 20) : std::min<size_t>(128ULL << 20, avail_for_parts / 2ULL);
			const size_t per_part = static_cast<size_t>(max_n_active) * 2ULL * sizeof(double) + 192ULL;
			const int lbfgs_max_p = static_cast<int>(std::min<size_t>(1024ULL, max_budget / std::max<size_t>(1, per_part)));
			if (lbfgs_max_p >= 16)
			{
				ctx->use_gpu_lbfgs = true;
				ctx->lbfgs_max_particles = lbfgs_max_p;
				ctx->lbfgs_max_active_total = static_cast<size_t>(lbfgs_max_p) * static_cast<size_t>(max_n_active);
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

	// Allocate batch scratch & pinned host staging
	if (cudaMalloc(&ctx->d_real, real_bytes) != cudaSuccess ||
	    cudaMemsetAsync(ctx->d_real, 0, real_bytes, ctx->stream) != cudaSuccess ||
	    cudaMalloc(&ctx->d_obs, cpx_batch_bytes) != cudaSuccess ||
	    cudaMalloc(&ctx->d_params, params_bytes) != cudaSuccess ||
	    (need_predT_buf && cudaMalloc(&ctx->d_predT, cpx_batch_bytes) != cudaSuccess) ||
	    (need_predNT_buf && cudaMalloc(&ctx->d_predNT, cpx_batch_bytes) != cudaSuccess) ||
	    cudaMallocHost(&ctx->h_real, real_bytes) != cudaSuccess ||
	    cudaMallocHost(&ctx->h_params, params_bytes) != cudaSuccess)
	{
		fail_reason = "failed to allocate batch scratch or pinned buffers";
		cudaCtfRefineDestroy(ctx);
		return NULL;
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
		ctx->d_xu2_vec.assign(num_optics, NULL);
		ctx->d_yu2_vec.assign(num_optics, NULL);
		ctx->d_two_xuyu_vec.assign(num_optics, NULL);
		ctx->d_u4_vec.assign(num_optics, NULL);
		ctx->d_goff_vec.assign(num_optics, NULL);
		ctx->d_f_freq_vec.assign(num_optics, NULL);
		bool all_have_f_freq = ctx->use_gpu_lbfgs;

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
				if (cudaMalloc(&ctx->d_xu2_vec[og], na_s * sizeof(double)) != cudaSuccess ||
				    cudaMalloc(&ctx->d_yu2_vec[og], na_s * sizeof(double)) != cudaSuccess ||
				    cudaMalloc(&ctx->d_two_xuyu_vec[og], na_s * sizeof(double)) != cudaSuccess ||
				    cudaMalloc(&ctx->d_u4_vec[og], na_s * sizeof(double)) != cudaSuccess ||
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
			if (cudaMalloc(&ctx->d_xu2_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_yu2_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_two_xuyu_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_u4_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_goff_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_f_freq_ptrs, static_cast<size_t>(num_optics) * sizeof(double *)) != cudaSuccess ||
			    cudaMemcpyAsync(ctx->d_xu2_ptrs, ctx->d_xu2_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
			    cudaMemcpyAsync(ctx->d_yu2_ptrs, ctx->d_yu2_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
			    cudaMemcpyAsync(ctx->d_two_xuyu_ptrs, ctx->d_two_xuyu_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
			    cudaMemcpyAsync(ctx->d_u4_ptrs, ctx->d_u4_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
			    cudaMemcpyAsync(ctx->d_goff_ptrs, ctx->d_goff_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
			    cudaMemcpyAsync(ctx->d_f_freq_ptrs, ctx->d_f_freq_vec.data(), static_cast<size_t>(num_optics) * sizeof(double *), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_P2, ctx->lbfgs_max_active_total * sizeof(double)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_OP, ctx->lbfgs_max_active_total * sizeof(double)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_O2, mp * sizeof(double)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_part_og, mp * sizeof(int)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_part_offsets, mp * sizeof(size_t)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_params, mp * 8ULL * sizeof(double)) != cudaSuccess ||
			    cudaMalloc(&ctx->d_lbfgs_out, mp * 8ULL * sizeof(double)) != cudaSuccess ||
			    cudaMallocHost(&ctx->h_lbfgs_params, mp * 8ULL * sizeof(double)) != cudaSuccess ||
			    cudaMallocHost(&ctx->h_lbfgs_out, mp * 8ULL * sizeof(double)) != cudaSuccess)
			{
				fail_reason = "failed to allocate GPU L-BFGS buffers";
				cudaCtfRefineDestroy(ctx);
				return NULL;
			}
			ctx->has_lbfgs_f_freq = all_have_f_freq;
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

double *cudaCtfRefineAcquireBatchInput(
	CudaCtfRefineContext *ctx,
	CudaCtfParticleParams **out_params)
{
	if (!ctx) return NULL;
	if (out_params) *out_params = ctx->h_params;
	return ctx->h_real;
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

	const size_t box_pix = static_cast<size_t>(ctx->cfg.box_size) * static_cast<size_t>(ctx->cfg.box_size);
	const size_t real_bytes = static_cast<size_t>(n_particles) * box_pix * sizeof(double);
	const size_t params_bytes = static_cast<size_t>(n_particles) * sizeof(CudaCtfParticleParams);

	if (cudaMemcpyAsync(ctx->d_real, ctx->h_real, real_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
	    cudaMemcpyAsync(ctx->d_params, ctx->h_params, params_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		return false;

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

	// Build local batch offsets (0-based for d_batch_P2/OP)
	std::vector<size_t> local_off(n_particles);
	const size_t base_off = (n_particles > 0) ? part_active_offsets[0] : 0;
	for (int b = 0; b < n_particles; b++)
		local_off[b] = part_active_offsets[b] - base_off;

	if (cudaMemcpyAsync(ctx->d_batch_offsets, local_off.data(),
	                    static_cast<size_t>(n_particles) * sizeof(size_t),
	                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		return false;

	k_extractDefocusCompactFP64<<<n_particles, 256, 0, ctx->stream>>>(
		ctx->d_obs, ctx->d_predT, ctx->d_params,
		ctx->d_og_n_active, ctx->d_active_pix_ptrs, ctx->d_active_w_ptrs,
		ctx->d_batch_offsets, ctx->d_batch_P2, ctx->d_batch_OP, ctx->d_batch_O2,
		n_particles, ctx->n2d);

	if (cudaGetLastError() != cudaSuccess)
		return false;

	if (stage_for_gpu_lbfgs && ctx->use_gpu_lbfgs)
	{
		if (base_off + total_batch_active > ctx->lbfgs_max_active_total ||
		    dst_part_offset + n_particles > ctx->lbfgs_max_particles)
			return false;

		if (total_batch_active > 0)
		{
			if (cudaMemcpyAsync(ctx->d_lbfgs_P2 + base_off, ctx->d_batch_P2,
			                    total_batch_active * sizeof(double), cudaMemcpyDeviceToDevice, ctx->stream) != cudaSuccess ||
			    cudaMemcpyAsync(ctx->d_lbfgs_OP + base_off, ctx->d_batch_OP,
			                    total_batch_active * sizeof(double), cudaMemcpyDeviceToDevice, ctx->stream) != cudaSuccess)
				return false;
		}
		if (cudaMemcpyAsync(ctx->d_lbfgs_O2 + dst_part_offset, ctx->d_batch_O2,
		                    static_cast<size_t>(n_particles) * sizeof(double), cudaMemcpyDeviceToDevice, ctx->stream) != cudaSuccess)
			return false;
	}

	if (h_P2_out != NULL && total_batch_active > 0)
	{
		if (cudaMemcpyAsync(h_P2_out, ctx->d_batch_P2, total_batch_active * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess)
			return false;
	}
	if (h_OP_out != NULL && total_batch_active > 0)
	{
		if (cudaMemcpyAsync(h_OP_out, ctx->d_batch_OP, total_batch_active * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess)
			return false;
	}
	if (h_O2_out != NULL)
	{
		if (cudaMemcpyAsync(h_O2_out, ctx->d_batch_O2, static_cast<size_t>(n_particles) * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess)
			return false;
	}

	return cudaStreamSynchronize(ctx->stream) == cudaSuccess;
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

	std::memcpy(ctx->h_lbfgs_params, h_part_params, in_bytes);

	if (cudaMemcpyAsync(ctx->d_lbfgs_params, ctx->h_lbfgs_params, in_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		return false;

	k_evalDefocusGradAndValueFP64<<<total_particles, 256, 0, ctx->stream>>>(
		ctx->d_lbfgs_P2, ctx->d_lbfgs_OP, ctx->d_lbfgs_O2,
		ctx->d_lbfgs_part_og, ctx->d_lbfgs_part_offsets,
		ctx->d_og_n_active,
		ctx->d_xu2_ptrs, ctx->d_yu2_ptrs, ctx->d_two_xuyu_ptrs, ctx->d_u4_ptrs, ctx->d_goff_ptrs,
		ctx->d_lbfgs_params, ctx->d_lbfgs_out, total_particles, active_param_mask);

	if (cudaGetLastError() != cudaSuccess)
		return false;

	if (cudaMemcpyAsync(ctx->h_lbfgs_out, ctx->d_lbfgs_out, out_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
	    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
		return false;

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

	std::memcpy(ctx->h_lbfgs_params, h_part_params_k1, in_bytes);

	if (cudaMemcpyAsync(ctx->d_lbfgs_params, ctx->h_lbfgs_params, in_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		return false;

	k_evalDefocusDiagnosticsFP64<<<total_particles, 256, 0, ctx->stream>>>(
		ctx->d_lbfgs_P2, ctx->d_lbfgs_OP, ctx->d_lbfgs_O2,
		ctx->d_lbfgs_part_og, ctx->d_lbfgs_part_offsets,
		ctx->d_og_n_active,
		ctx->d_xu2_ptrs, ctx->d_yu2_ptrs, ctx->d_two_xuyu_ptrs, ctx->d_u4_ptrs,
		ctx->d_goff_ptrs, ctx->d_f_freq_ptrs,
		ctx->d_lbfgs_params, ctx->d_lbfgs_out, total_particles);

	if (cudaGetLastError() != cudaSuccess)
		return false;

	if (cudaMemcpyAsync(ctx->h_lbfgs_out, ctx->d_lbfgs_out, out_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
	    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
		return false;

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

	std::memcpy(ctx->h_lbfgs_params, h_part_params, in_bytes);

	if (cudaMemcpyAsync(ctx->d_lbfgs_params, ctx->h_lbfgs_params, in_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		return false;

	k_evalDefocus1DCostFP64<<<total_particles, 256, 0, ctx->stream>>>(
		ctx->d_lbfgs_P2, ctx->d_lbfgs_OP, ctx->d_lbfgs_O2,
		ctx->d_lbfgs_part_og, ctx->d_lbfgs_part_offsets,
		ctx->d_og_n_active,
		ctx->d_xu2_ptrs, ctx->d_yu2_ptrs, ctx->d_two_xuyu_ptrs, ctx->d_u4_ptrs, ctx->d_goff_ptrs,
		ctx->d_lbfgs_params, ctx->d_lbfgs_out, total_particles);

	if (cudaGetLastError() != cudaSuccess)
		return false;

	if (cudaMemcpyAsync(ctx->h_lbfgs_out, ctx->d_lbfgs_out, out_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
	    cudaStreamSynchronize(ctx->stream) != cudaSuccess)
		return false;

	std::memcpy(h_cost_out, ctx->h_lbfgs_out, out_bytes);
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

	const size_t params_bytes = static_cast<size_t>(n_particles) * sizeof(CudaCtfParticleParams);
	return cudaMemcpyAsync(ctx->d_params, ctx->h_params, params_bytes, cudaMemcpyHostToDevice, ctx->stream) == cudaSuccess;
}

bool cudaCtfRefineAccumulateEstimators(
	CudaCtfRefineContext *ctx,
	int n_particles,
	bool do_tilt,
	bool do_aberr,
	bool do_mag)
{
	if (!ctx || n_particles <= 0 || n_particles > ctx->batch_cap)
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const int block_x = 256;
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
