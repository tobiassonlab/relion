// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Strictly opt-in (--gpu) exact IEEE-754 FP64 CUDA acceleration for
 * relion_ctf_refine & relion_ctf_refine_mpi (Tier 2).
 *
 * Capabilities:
 *  - Resident FP64 padded 3D half-map projectors (both half-maps required to
 *    fit in VRAM with min_free_bytes + 512 MiB margin; clean CPU fallback).
 *  - Batched FP64 2D CUFFT_D2Z (cufftMakePlanMany64, auto-allocation off)
 *    + exact 1/(s*s) normalization + exact Fourier centering phase shift.
 *  - Exact IEEE-754 FP64 3D trilinear Fourier slicing via __ldg (never FP32
 *    tex3D): exact Friedel (re, -im) for Projector::project and exact
 *    (-re, +im) for Projector::projectGradient.
 *  - Fused FP64 GPU accumulation for TiltEstimator, AberrationEstimator, and
 *    MagnificationEstimator (with < sm_60 CAS double atomicAdd fallback).
 *  - GPU extraction of compact (P2, OP, O2_sum) for ModularCtfOptimisation,
 *    plus GPU L-BFGS gradAndValue, Stage-1 diagnostics, and 1D cost evaluation.
 *
 ***************************************************************************/
#ifndef CUDA_CTF_REFINE_H_
#define CUDA_CTF_REFINE_H_

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>
#include "src/macros.h"
#include "src/complex.h"

// Runtime toggle for SPA-U2 CtfRefine --gpu optimizations (RELION_CTF_GPU_OPT):
//   0 = legacy Tier 2 GPU kernels & synchronous batch staging (forced under RELION_STOCK_PARITY=1 or -DCUDA=OFF)
//   1 = register-lean specialized L-BFGS kernels + precomputed gamma0/(kf*env) folding,
//       GPU-resident 1D solver for decoupled fpfff mode, zero-atomic pixel-stationary Stage B kernels,
//       double-buffered pinned staging, and skipped redundant compact P2/OP D2H [default]
//   2 = optimized + live self-check (GPU 1D solver vs liblbfgs; zero-atomic vs legacy Stage B)
inline int getCtfGpuOptMode()
{
#ifndef _CUDA_ENABLED
	return 0;
#else
	static const int mode = []() -> int {
		const char *sp = std::getenv("RELION_STOCK_PARITY");
		if (sp != nullptr && sp[0] != '\0' && std::atoi(sp) != 0)
			return 0;
		const char *env = std::getenv("RELION_CTF_GPU_OPT");
		if (env == nullptr || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
#endif
}

#ifdef _CUDA_ENABLED

struct CudaCtfRefineConfig
{
	int gpu_dev_id;
	size_t min_free_bytes;
	int box_size;        // even square 2D image dimension s (sh = s/2 + 1)
	int vol_xdim;        // projectors[0/1].data.xdim
	int vol_ydim;        // projectors[0/1].data.ydim
	int vol_zdim;        // projectors[0/1].data.zdim
	int vol_start_y;     // STARTINGY(projectors[0/1].data)
	int vol_start_z;     // STARTINGZ(projectors[0/1].data)
	int r_max_ref_2;     // (int)(r_max * padding_factor) squared
	int do_defocus;
	int do_bfac;
	int do_tilt;
	int do_aberr;
	int do_mag;
	int keep_accum_in_vram; // 1 = RAM mode (accumulate across micrographs), 0 = Disk mode (per-micrograph)
	int nr_omp_threads;     // host CPU OpenMP threads (for hardware-adaptive GPU vs CPU FP64 L-BFGS dispatch)
	int defocus_bf_kf_fixed;// 1 = BFactor & ScaleFactor are fixed ((active_param_mask & 0x60) == 0)
	int defocus_only;       // 1 = only Defocus is active (0x02) and no bruteForcePre mutates a1/a2
};

struct CudaCtfOpticsHost
{
	const RFLOAT *gamma_offset;    // [s * sh] or NULL
	const Complex *phase_corr;     // [s * sh] unconjugated as returned by getPhaseCorrection, or NULL
	const RFLOAT *mtf_img;         // [s * sh] or NULL
	int has_mag;
	double m00, m01, m10, m11;

	// Compact active pixels for DefocusEstimator / ModularCtfOptimisation (when do_defocus != 0)
	int n_active;
	const int *active_pix;         // [n_active] flat yi * sh + xi
	const double *active_w;        // [n_active] freqWgh * ((xi == 0) ? 1.0 : 2.0)
	const double *active_xu2;      // [n_active]
	const double *active_yu2;      // [n_active]
	const double *active_two_xuyu; // [n_active]
	const double *active_u4;       // [n_active]
	const double *active_gamma_off;// [n_active] or NULL if !hasEvenZernike
	const double *active_f_freq;   // [n_active] raw freqWgh (for Stage 1 diagnostics V)
};

struct CudaCtfParticleParams
{
	// Ainv * padding_factor (first two columns, rows 0..2)
	double a00, a01;
	double a10, a11;
	double a20, a21;
	// Centering shift parameters: 2*pi*(xoff - s/2)/(-s)
	double twopi_xshift, twopi_yshift;
	int has_shift;
	int half_idx; // randSubset in {0, 1}
	int og_idx;
	int _pad0;
	// Exact CTF parameters
	double K1_Axx, K1_2Axy, K1_Ayy, K2, gamma_const, K4, scale, dose;
	double inv_s_angpix;
};

struct CudaCtfRefineContext;

/**
 * Create a Tier 2 FP64 GPU context holding BOTH padded half-map projectors
 * resident in VRAM. Checks VRAM budget against cudaMemGetInfo() requiring
 * (2 * half_map + scratch + accumulators + cuFFT work area + min_free + 512 MiB)
 * under CudaDeviceSemGuard. Returns NULL (with clean GPU state and fail_reason)
 * if VRAM does not fit or any CUDA/cuFFT error occurs.
 */
CudaCtfRefineContext *cudaCtfRefineCreate(
	const CudaCtfRefineConfig &cfg,
	const Complex *h_proj0,
	const Complex *h_proj1,
	const CudaCtfOpticsHost *optics,
	int num_optics,
	int &out_batch_cap,
	int &out_fp64_ratio,
	std::string &fail_reason);

void cudaCtfRefineDestroy(CudaCtfRefineContext *ctx);

/**
 * Returns true if GPU-resident L-BFGS gradAndValue evaluation is enabled
 * for up to max_lbfgs_particles.
 */
bool cudaCtfRefineUseGpuLbfgs(const CudaCtfRefineContext *ctx, int &max_lbfgs_particles);

/**
 * Return direct pointers to pinned host L-BFGS staging buffers
 * ([lbfgs_max_particles * 8] doubles each) so callers can write/read
 * in-place without extra host std::memcpy.
 */
bool cudaCtfRefineGetLbfgsPinnedBuffers(
	CudaCtfRefineContext *ctx,
	double **out_h_params,
	double **out_h_out);

/**
 * Lazily download raw (unfolded) compact P2, OP, O2_sum arrays from GPU L-BFGS
 * buffers to host (used only as recovery fallback if GPU L-BFGS fails after
 * skipping initial compact D2H).
 */
bool cudaCtfRefineDownloadLbfgsCompact(
	CudaCtfRefineContext *ctx,
	int total_particles,
	const int *h_part_og,
	const size_t *h_part_offsets,
	size_t total_active,
	double *h_P2_out,
	double *h_OP_out,
	double *h_O2_out);

/**
 * Acquire pinned host real-space buffer [batch_cap * s * s] and pinned
 * parameter buffer [batch_cap] for uploading a batch of particles.
 */
double *cudaCtfRefineAcquireBatchInput(
	CudaCtfRefineContext *ctx,
	CudaCtfParticleParams **out_params);

/**
 * Stage 1: Execute batched FP64 2D D2Z FFT + 1/(s*s) normalization + centering
 * shift -> d_obs, and exact FP64 3D trilinear slicing -> d_predT (and d_predNT
 * when need_predNT != 0 and odd Zernike is present).
 */
bool cudaCtfRefineRunObsAndPred(
	CudaCtfRefineContext *ctx,
	int n_particles,
	bool need_predT,
	bool need_predNT);

/**
 * Download d_obs and/or d_predT for the current batch (used only when
 * do_bfac_fit or brute-force defocus search requires full 2D images on host).
 */
bool cudaCtfRefineDownloadObsPred(
	CudaCtfRefineContext *ctx,
	int n_particles,
	Complex *h_obs_dst,
	Complex *h_predT_dst);

/**
 * Extract compact (P2, OP, O2_sum) for the current batch from resident
 * d_obs and d_predT.
 * - Always writes h_P2_out, h_OP_out, h_O2_out if non-NULL (packed according
 *   to particle_offsets[p], each particle having optics[og].n_active entries).
 * - If stage_for_gpu_lbfgs == true, also copies into device-resident L-BFGS
 *   buffers at particle range [dst_part_offset, dst_part_offset + n_particles).
 */
bool cudaCtfRefineExtractDefocusCompact(
	CudaCtfRefineContext *ctx,
	int n_particles,
	int dst_part_offset,
	const size_t *part_active_offsets,
	size_t total_batch_active,
	double *h_P2_out,
	double *h_OP_out,
	double *h_O2_out,
	bool stage_for_gpu_lbfgs);

/**
 * Finalize metadata for GPU-resident L-BFGS on the current micrograph
 * (total_particles particles staged via cudaCtfRefineExtractDefocusCompact).
 */
bool cudaCtfRefinePrepareGpuLbfgs(
	CudaCtfRefineContext *ctx,
	int total_particles,
	const int *h_part_og,
	const size_t *h_part_offsets);

/**
 * Evaluate ModularCtfOptimisation value and 7 per-particle gradients on GPU
 * for all total_particles in the current micrograph.
 * h_part_params: [total_particles * 7] (ph, dz, a1, a2, cs, bf, kf)
 * h_part_out:    [total_particles * 8] (cost_with_O2, g_ph, g_dz, g_a1, g_a2, g_cs, g_bf, g_kf)
 * active_param_mask: bitmask of non-Fixed CtfParam indices (0x7Fu = all 7).
 */
bool cudaCtfRefineEvalDefocusGradAndValue(
	CudaCtfRefineContext *ctx,
	int total_particles,
	const double *h_part_params,
	double *h_part_out,
	unsigned int active_param_mask = 0x7Fu);

/**
 * Evaluate Stage-1 empirical-Bayes diagnostics (E[p], H[p], V[p]) on GPU
 * over resident compact arrays.
 * h_part_params_k1: [total_particles * 8] (ph, dz, a1, a2, cs, bf, kf, K1)
 * h_ehv_out:        [total_particles * 3] (E, H, V)
 */
bool cudaCtfRefineEvalDefocusDiagnostics(
	CudaCtfRefineContext *ctx,
	int total_particles,
	const double *h_part_params_k1,
	double *h_ehv_out);

/**
 * Evaluate exact 1D defocus data cost (without prior term) for all particles
 * on GPU using sin(gamma) over resident compact arrays.
 * h_part_params: [total_particles * 7] (ph, dz_candidate, a1, a2, cs, bf, kf)
 * h_cost_out:    [total_particles] (e_sum + O2_sum)
 */
bool cudaCtfRefineEvalDefocus1DCost(
	CudaCtfRefineContext *ctx,
	int total_particles,
	const double *h_part_params,
	double *h_cost_out);

/**
 * GPU-resident per-particle 1D safeguarded Newton + Armijo backtracking solver
 * for decoupled fpfff mode (Stage 1 MLE and Stage 3A soft prior).
 * Collapses ~30-50 host<->GPU syncs/micrograph to 1 sync/micrograph.
 * h_part_params:    [total_particles * 7] (ph, dz_init, a1, a2, cs, bf, kf)
 * h_prior_dz_plane: [total_particles] or NULL if no prior
 * h_prior_alpha:    [total_particles] or NULL if no prior
 * h_dz_out:         [total_particles] optimized dz per particle
 * h_conv_out:       [total_particles] 1 if converged cleanly, 0 if host fallback needed
 */
bool cudaCtfRefineSolveDefocus1D(
	CudaCtfRefineContext *ctx,
	int total_particles,
	const double *h_part_params,
	const double *h_prior_dz_plane,
	const double *h_prior_alpha,
	int max_iters,
	double eps_tol,
	double *h_dz_out,
	int *h_conv_out);

/**
 * Update only d_params for the current batch (e.g. after defocus/bfactor fit
 * updated CTF parameters on a single-batch micrograph whose d_obs/d_predT are
 * still resident in VRAM).
 */
bool cudaCtfRefineUpdateBatchParams(
	CudaCtfRefineContext *ctx,
	int n_particles);

/**
 * Stage 2: Launch fused FP64 accumulation kernels for Tilt, Aberration, and/or
 * Magnification (with fused FP64 3D trilinear projectGradient on Opposite half)
 * using the current batch's resident d_obs, d_predT, d_predNT, and d_params.
 */
bool cudaCtfRefineAccumulateEstimators(
	CudaCtfRefineContext *ctx,
	int n_particles,
	bool do_tilt,
	bool do_aberr,
	bool do_mag,
	bool sync_stream = true);

/**
 * Reset per-og device accumulators (used per micrograph in Disk mode).
 */
bool cudaCtfRefineResetOpticsAccumulators(
	CudaCtfRefineContext *ctx,
	int og,
	bool reset_tilt,
	bool reset_aberr,
	bool reset_mag);

/**
 * Download accumulated Tilt / Aberration / Magnification arrays for optics group og.
 * h_mag_eqs expects 5 doubles per pixel: (Axx, Axy, Ayy, bx, by).
 */
bool cudaCtfRefineDownloadTilt(
	CudaCtfRefineContext *ctx,
	int og,
	Complex *h_xy,
	RFLOAT *h_w);

bool cudaCtfRefineDownloadAberr(
	CudaCtfRefineContext *ctx,
	int og,
	RFLOAT *h_Axx,
	RFLOAT *h_Axy,
	RFLOAT *h_Ayy,
	RFLOAT *h_bx,
	RFLOAT *h_by);

bool cudaCtfRefineDownloadMag(
	CudaCtfRefineContext *ctx,
	int og,
	double *h_mag_eqs_5doubles);

#endif // _CUDA_ENABLED

#endif // CUDA_CTF_REFINE_H_
