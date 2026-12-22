// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Strictly opt-in (--gpu) FP32-FFT / FP64-math CUDA acceleration for
 * RELION's own motion correction (--use_own in relion_run_motioncorr[_mpi]).
 *
 * Architecture-portable across sm_75, sm_86, sm_89, sm_120:
 *   - 3-Tier VRAM-safe design:
 *       Tier 1 (Slim resident d_Fframes, ~2.4-6.2 GiB)
 *       Tier 2 (2-Pass chunked streaming, ~1.3-4.5 GiB, handles 11520x8184 & 11-12 GB GPUs)
 *       Tier 3 (Graceful CPU fallback if VRAM budget < Tier 2 minimum)
 *   - Bluestein prime-factor guard (4092 = 2^2 * 3 * 11 * 31):
 *       cufftSetAutoAllocation(plan, 0) on EVERY plan, chunked batch B = 1..4
 *       (B = 1 for > 30M-pixel super-res), sharing ONE d_work buffer.
 *   - Shared-GPU coordination via CudaDeviceSemGuard ('MCRT') + PCI bus ID.
 *   - Strictly NO CUDA headers included here; guarded by #ifdef _CUDA_ENABLED.
 *
 ***************************************************************************/
#ifndef CUDA_MOTIONCORR_H_
#define CUDA_MOTIONCORR_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#ifdef _CUDA_ENABLED

// Query physical GPU PCI bus ID string (returns false on failure; clears CUDA error).
bool cudaMotionCorrGetPciBusId(int dev_id, char out_bus_id[64]);

struct CudaMotionCorrImageStats
{
	double min_val = 0.0;
	double max_val = 0.0;
	double avg_val = 0.0;
	double std_val = 0.0;
};

struct CudaMotionCorrOutputImage
{
	int nx = 0;
	int ny = 0;
	bool is_float16 = false;
	CudaMotionCorrImageStats stats;
	std::vector<float> data_f32;    // populated when !is_float16
	std::vector<uint16_t> data_f16; // populated when is_float16
};

struct CudaMotionCorrConfig
{
	int gpu_dev_id = -1;
	size_t min_free_gpu_bytes = 0;
	int ranks_on_this_gpu = 1;
	// Optional pointer to intra-node shared counter of ranks that have already
	// allocated persistent buffers on this physical GPU (accessed ONLY under
	// CudaDeviceSemGuard 'MCRT'). NULL for single-rank / non-shared usage.
	int *shared_gpu_alloc_counter = NULL;

	// Raw movie dimensions & selected frame count
	int nx_raw = 0;
	int ny_raw = 0;
	int n_frames = 0;

	// Working dimensions (after early_binning if enabled)
	int nx = 0;
	int ny = 0;
	bool early_binning = false;
	double bin_factor = 1.0;
	double prescaling = 1.0;

	// Final output dimensions (after optional late binning)
	int out_nx = 0;
	int out_ny = 0;
	bool late_binning = false;

	// Alignment parameters
	double bfactor = 150.0;
	double ccf_downsample = 0.0;
	int max_iter = 5;
	bool do_local = false;
	int patch_x = 1;
	int patch_y = 1;
	int n_groups = 0;
	std::vector<int> group_start;
	std::vector<int> group_size;

	// Defect / hot-pixel parameters
	bool skip_defect = false;
	bool is_eer = false;
	int hotpixel_sigma = 6;

	// Power spectrum parameters
	int grouping_for_ps = -1;
	int ps_size = 512;
	double ps_angpix_in = 1.0;

	// Output / Dose weighting parameters
	bool do_dose_weighting = false;
	bool save_noDW = false;
	bool even_odd_split = false;
	bool write_float16 = false;
	double dw_angpix = 1.0;
	std::vector<double> doses; // length n_frames (when do_dose_weighting)

	// SPA-U3 pipeline toggle & host copy concurrency:
	//   gpu_pipe_mode = 0: synchronous single-buffer / batch-1 patch R2C baseline
	//   gpu_pipe_mode >= 1: double-buffered pinned h_stage[2] + dual-stream copy/compute + batched patch R2C
	int gpu_pipe_mode = 0;
	int n_host_threads = 1;
	// Internal self-check helper: replay hot-pixel RNG decisions captured during previous Pass-1 GPU run
	bool replay_last_pass1_rng = false;
};

// Callback to decode frames [f_start, f_start + count) directly into caller-provided
// float buffers dst_ptrs[0..count-1] (each of length nx_raw * ny_raw).
using CudaMotionCorrFrameReader = std::function<void(int f_start, int count, float * const *dst_ptrs)>;

struct CudaMotionCorrPatchResult
{
	int iy = 0, ix = 0;
	int x_start = 0, x_end = 0, y_start = 0, y_end = 0;
	int x_center = 0, y_center = 0;
	bool converged = false;
	std::vector<double> iter_rmsds;
	std::vector<double> local_xshifts; // length n_groups
	std::vector<double> local_yshifts; // length n_groups
};

// Callback executed on CPU after GPU patch alignment: fits the 18-param SVD polynomial model
// (exact CPU SVD 1e-10) and fills coeffX[18], coeffY[18]; returns true iff local model accepted.
using CudaMotionCorrModelFitter = std::function<bool(
	const std::vector<CudaMotionCorrPatchResult> &patch_results,
	double out_coeffX[18],
	double out_coeffY[18])>;

struct CudaMotionCorrResult
{
	int tier_used = 0; // 1 = Slim Tier 1, 2 = 2-Pass Tier 2

	// Hot pixel stats (populated when !skip_defect and computed on GPU)
	bool has_hotpixel_stats = false;
	double sum_mean = 0.0;
	double sum_std = 0.0;
	double hot_threshold = 0.0;
	std::vector<int> hotpixel_x;
	std::vector<int> hotpixel_y;

	// Global shifts (in working pixel units; caller multiplies by prescaling)
	std::vector<double> global_xshifts;
	std::vector<double> global_yshifts;
	std::vector<double> global_iter_rmsds;

	// Power spectrum (when grouping_for_ps > 0)
	bool has_ps = false;
	double ps_angpix_out = 0.0;
	std::vector<float> ps_data; // ps_size * ps_size

	// Final images
	bool has_noDW = false;
	CudaMotionCorrOutputImage img_noDW;
	bool has_even_odd = false;
	CudaMotionCorrOutputImage img_even;
	CudaMotionCorrOutputImage img_odd;
	bool has_DW = false;
	CudaMotionCorrOutputImage img_DW;
};

class CudaMotionCorrEngine
{
public:
	CudaMotionCorrEngine();
	~CudaMotionCorrEngine();
	CudaMotionCorrEngine(const CudaMotionCorrEngine &) = delete;
	CudaMotionCorrEngine &operator=(const CudaMotionCorrEngine &) = delete;

	// Release all GPU allocations & decrement shared_gpu_alloc_counter if registered.
	// Must be called BEFORE MPI_Win_free when shared_gpu_alloc_counter lives in MPI shared mem.
	void release();

	// Execute own motion correction for one movie on GPU.
	// Returns true on success; returns false (with fail_reason) if VRAM budget is below
	// Tier 2 minimum or a CUDA/cuFFT error occurs, signaling clean CPU fallback.
	//
	// If host_repaired_frames != NULL (length n_frames, each nx_raw * ny_raw floats),
	// frames were already decoded & hot-pixel-repaired on host (avoiding a 2nd TIFF decode!).
	// Otherwise, frame_reader streams frames directly into pinned staging (with GPU 2-pass
	// hot-pixel detection/repair when !cfg.skip_defect).
	bool execute(
		const CudaMotionCorrConfig &cfg,
		const float * const *host_repaired_frames,
		const CudaMotionCorrFrameReader &frame_reader,
		const unsigned char *static_bad_mask,
		const CudaMotionCorrModelFitter &model_fitter,
		CudaMotionCorrResult &out,
		std::string &fail_reason);

private:
	struct Impl;
	Impl *impl_;
};

#endif // _CUDA_ENABLED
#endif // CUDA_MOTIONCORR_H_
