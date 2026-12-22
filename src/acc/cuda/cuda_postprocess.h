// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Exact-FP64 CUDA/cuFFT acceleration for Postprocessing (standard run() and
 * --locres pruned separable 1D batched cuFFT).
 *
 * Strictly opt-in: callers must NEVER invoke any function here unless --gpu
 * was explicitly requested. Automatically falls back to CPU on OOM or error.
 *
 ***************************************************************************/
#ifndef CUDA_POSTPROCESS_H_
#define CUDA_POSTPROCESS_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include "src/macros.h"
#include "src/complex.h"
#include "src/funcs.h"

#ifdef _CUDA_ENABLED

// -------------------- Local-Resolution (--locres) GPU API --------------------

struct CudaLocresPoint
{
	long int kk, ii, jj;
	long int global_nn;
};

struct CudaLocresPointResult
{
	long int kk, ii, jj;
	long int global_nn;
	float local_resol;
	std::vector<RFLOAT> fsc_masked;
	std::vector<RFLOAT> fsc_random_masked;
	std::vector<RFLOAT> fsc_true;
};

struct CudaLocresConfig
{
	int N;                      // cubic box size (X == Y == Z == N)
	int zinit, yinit, xinit;    // Xmipp origin (-(N/2))
	int maskrad_pix;
	int edgewidth_pix;
	int randomize_at;
	int filter_edge_width;
	double angpix;
	double locres_minres;
	int rank;
	int mpi_size;
	int verb;
	long int nr_samplings;
	std::string gpu_ids;
	size_t min_free_bytes;
};

// Invoked on host (serialized under an internal mutex across multi-GPU threads)
// right after a point finishes on GPU (and AFTER releasing the GPU semaphore).
// bbox_fil is NULL if r2_cut < 0 (filtered output is identically zero).
using CudaLocresPointDoneFn = std::function<void(
	size_t local_idx,
	const double *bbox_fil,
	int z0, int y0, int x0,
	int Lz, int Ly, int Lx,
	const CudaLocresPointResult &res)>;

// Invoked periodically on host (rank 0, every 16 processed points, under mutex).
// Returning true requests a clean early exit (workers release GPU semaphores and return).
using CudaLocresAbortCheckFn = std::function<bool()>;

/**
 * Run exact-FP64 pruned separable 1D batched cuFFT local-resolution sampling on GPU(s).
 *
 * - Controlled by RELION_LOCRES_GPU_FAST=0|1|2 (default 1; forced 0 under RELION_STOCK_PARITY=1):
 *   0 = legacy per-point path, 1 = fast batched/resident/bucketed path, 2 = fast + live self-check.
 * - Deduplicates GPU IDs in standalone multi-GPU mode (mpi_size == 1); assigns
 *   rank % num_devs in MPI mode (mpi_size > 1).
 * - In MPI mode (mpi_size > 1), locks CudaDeviceSemGuard (PCI bus ID, magic 0x504F5354u)
 *   once per batch (or per point in legacy mode) so multiple ranks safely share a GPU;
 *   skips semaphore locking in standalone mode (mpi_size <= 1).
 * - Marks point_done[local_idx] = 1 for every completed point after invoking
 *   on_point_done. Returns true if all points completed (or aborted cleanly);
 *   returns false with fail_reason populated if caller should run/finish remaining
 *   (point_done == 0) points on CPU.
 */
bool cudaPostprocessRunLocres(
	const CudaLocresConfig &cfg,
	const RFLOAT *h_I1,
	const RFLOAT *h_I2,
	const RFLOAT *h_I1p,
	const RFLOAT *h_I2p,
	const Complex *h_FTsum,
	const RFLOAT *h_fsc_unmasked,
	const double *h_sphere_tpl,
	int R_out,
	const std::vector<CudaLocresPoint> &my_points,
	std::vector<uint8_t> &point_done,
	const CudaLocresPointDoneFn &on_point_done,
	const CudaLocresAbortCheckFn &should_abort,
	bool &aborted_out,
	std::string &fail_reason);

// -------------------- Standard Postprocessing::run() GPU API --------------------

struct CudaPostprocessStdConfig
{
	int box_z, box_y, box_x;
	double angpix;
	bool do_mask;
	bool write_halfmaps;
	bool has_mtf;
	bool do_fsc_weighting;
	bool do_auto_bfac;
	double adhoc_bfac;
	double fit_minres;
	double fit_maxres;
	double low_pass_freq;
	int filter_edge_width;
	std::string gpu_ids;
	size_t min_free_bytes;
	// Pre-parsed MTF curve (populated when has_mtf == true)
	std::vector<double> mtf_resol;
	std::vector<double> mtf_value;
	double mtf_res_per_elem;
};

struct CudaPostprocessStdCallbacks
{
	// Called right after unmasked FSC is computed (only when do_mask == true).
	// Computes randomize_at; return false if invalid (e.g. FSC never drops below threshold)
	// so caller can REPORT_ERROR without CPU fallback.
	std::function<bool(const std::vector<RFLOAT> &fsc_unmasked, int &randomize_at_out)> on_unmasked_fsc;

	// Called strictly on host to randomize phases in-place on FT (preserving exact RNG order).
	std::function<void(Complex *ft_data, long int zdim, long int ydim, long int xdim, int randomize_at)> on_randomize_ft;

	// Called after masked + random-masked FSCs (or unmasked FSC if !do_mask) are ready.
	// Populates fsc_true_out (length H) and applied_low_pass_out (0 if disabled, >0 in Angstroms).
	std::function<void(
		const std::vector<RFLOAT> &fsc_unmasked,
		const std::vector<RFLOAT> &fsc_masked,
		const std::vector<RFLOAT> &fsc_random_masked,
		std::vector<RFLOAT> &fsc_true_out,
		double &applied_low_pass_out)> on_fscs_ready;

	// Called right before B-factor application on the merged map so host can fit the
	// Guinier plot (if do_auto_bfac) and print standard verbosity messages.
	// Returns global_bfactor_out.
	std::function<double(const std::vector<fit_point2D> &guinierweighted)> on_determine_bfactor;

	// Called after the merged map is sharpened and copied to h_I1_out (GPU semaphore
	// is temporarily unlocked during this callback so NAS writes don't hold the GPU).
	std::function<void(
		const std::vector<fit_point2D> &guinierin,
		const std::vector<fit_point2D> &guinierinvmtf,
		const std::vector<fit_point2D> &guinierweighted,
		const std::vector<fit_point2D> &guiniersharpen,
		double applied_filter)> on_merged_ready;

	// Called when write_halfmaps == true after half1 (which_half == 1) and half2 (which_half == 2)
	// are sharpened and copied to h_I1_out (GPU semaphore unlocked during disk write).
	std::function<void(int which_half)> on_halfmap_ready;
};

/**
 * Run exact-FP64 GPU acceleration for standard Postprocessing::run() (!do_ampl_corr).
 *
 * - Keeps all RNG (randomizePhasesBeyondFourier) strictly host-side.
 * - Uses in-place 3D CUFFT_D2Z / CUFFT_Z2D with cufftSetAutoAllocation(0),
 *   cufftMakePlanMany64, and upfront cudaMemGetInfo check (min_free + 512 MiB).
 * - Returns true on success. On failure before RNG consumption or host mutation, sets
 *   rng_consumed_out = false and host_mutated_out = false so caller can fall back transparently
 *   to CPU. If RNG was consumed or host state/output was mutated before a runtime failure, caller
 *   must emit REPORT_ERROR instead of falling back to CPU. If on_unmasked_fsc returned false, sets
 *   user_error_out = true so caller emits REPORT_ERROR without CPU fallback.
 */
bool cudaPostprocessRunStandard(
	const CudaPostprocessStdConfig &cfg,
	const RFLOAT *h_I1_in,
	const RFLOAT *h_I2_in,
	const RFLOAT *h_Im_in,
	RFLOAT *h_I1_out,
	const CudaPostprocessStdCallbacks &cbs,
	bool &rng_consumed_out,
	bool &host_mutated_out,
	bool &user_error_out,
	std::string &fail_reason);

#endif // _CUDA_ENABLED

#endif // CUDA_POSTPROCESS_H_
