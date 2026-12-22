// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Opt-in exact-FP64 GPU acceleration for 2D particle extraction and
 * stack operations (relion_preprocess / relion_preprocess_mpi).
 *
 * Strictly FP64 math matching CPU FFTW Preprocessing, exact two-stage
 * FFT pipeline (Stage A CTF premultiply/phase-flip -> edge clamp,
 * Stage B Fourier rescale), optional rewindow, bit-exact host-RNG
 * two-phase dust removal, fused ramp/norm/invert/stats/quantization.
 *
 * Public header is strictly free of CUDA runtime/cuFFT headers so it
 * compiles cleanly with -DCUDA=OFF.
 *
 ***************************************************************************/
#ifndef CUDA_PREPROCESS_H_
#define CUDA_PREPROCESS_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "src/macros.h"

#ifdef _CUDA_ENABLED

struct CudaPreprocess2DSliceStats
{
	double min_val;
	double max_val;
	double sum_val;
	double sum2_val;
	double slice_std;
};

struct CudaPreprocess2DCtfParam
{
	double K1_Axx;
	double K1_2Axy;
	double K1_Ayy;
	double K2;
	double gamma_const;
	double K4;
	double scale;
	double dose;
	double inv_s_angpix;
	int og_idx;
	int _pad0;
};

struct CudaPreprocess2DOpticsHost
{
	const RFLOAT *gamma_offset; // [ctf_extract_size * (ctf_extract_size/2 + 1)] or NULL
	int has_mag;
	double m00, m01, m10, m11;
};

struct CudaPreprocess2DParticle
{
	long int xpos;
	long int ypos;
	CudaPreprocess2DCtfParam ctf;
};

struct CudaPreprocess2DConfig
{
	int gpu_dev_id;
	size_t min_free_bytes;
	int extract_size;      // box size after CTF (or input square size in --operate_on)
	int ctf_extract_size;  // box size before CTF (== extract_size if !do_ctf)
	int scale;             // target rescale size (== extract_size if !do_rescale)
	int window;            // target rewindow size (== scale if !do_rewindow)
	int out_size;          // final output box size
	int do_ctf;            // do_phase_flip || do_premultiply_ctf
	int do_phase_flip;
	int do_ctf_intact_first_peak;
	int do_rescale;
	int do_rewindow;
	int do_normalise;
	int do_ramp;
	int do_invert_contrast;
	int bg_radius;
	double white_dust_stddev;
	double black_dust_stddev;
	int write_float16;
	size_t init_mic_pixels; // initial float32 micrograph capacity (0 for --operate_on)
	int is_operate_mode;    // 1 for --operate_on, 0 for --extract
};

typedef float (*CudaPreprocessRndGausFn)(float mu, float sigma);

struct CudaPreprocess2DContext;

/**
 * Create a persistent exact-FP64 GPU preprocessing session for 2D --extract
 * or --operate_on. Acquires CudaDeviceSemGuard ('PREP') ONLY during VRAM check
 * and fixed allocations inside Create() - NEVER held across micrographs or MPI!
 * Returns NULL (with fail_reason set) on VRAM shortage, disabled env, or error.
 */
CudaPreprocess2DContext *cudaPreprocess2DCreate(
	const CudaPreprocess2DConfig &cfg,
	const CudaPreprocess2DOpticsHost *optics,
	int num_optics,
	std::string &fail_reason);

/**
 * Upload a single 2D float32 micrograph (and optional micrograph-constant FP64
 * Fctf image of size ctf_extract_size * (ctf_extract_size/2 + 1)) to GPU.
 * Returns false if micrograph cannot fit in available VRAM or on CUDA error.
 */
bool cudaPreprocess2DUploadMicrograph(
	CudaPreprocess2DContext *ctx,
	const float *h_mic,
	int nx_mic,
	int ny_mic,
	const double *h_shared_Fctf);

/**
 * Process n_particles from the currently uploaded 2D micrograph on GPU.
 * Output slices are written contiguously into h_out_payload (float16 or float32),
 * FP64 per-slice stats into h_out_stats[0..n_particles-1], and stddev<1e-10
 * skip-norm flags into h_out_skip_norm[0..n_particles-1].
 */
bool cudaPreprocess2DProcessMicrographChunk(
	CudaPreprocess2DContext *ctx,
	double mic_avg,
	const CudaPreprocess2DParticle *h_particles,
	int n_particles,
	bool use_shared_ctf,
	CudaPreprocessRndGausFn rnd_gaus_fn,
	unsigned char *h_out_payload,
	CudaPreprocess2DSliceStats *h_out_stats,
	int *h_out_skip_norm);

/**
 * Process n_slices square float32 input images for --operate_on on GPU.
 */
bool cudaPreprocess2DProcessOperateChunk(
	CudaPreprocess2DContext *ctx,
	const float *h_in_slices_f32,
	int n_slices,
	CudaPreprocessRndGausFn rnd_gaus_fn,
	unsigned char *h_out_payload,
	CudaPreprocess2DSliceStats *h_out_stats,
	int *h_out_skip_norm);

void cudaPreprocess2DDestroy(CudaPreprocess2DContext *ctx);

#endif // _CUDA_ENABLED

#endif // CUDA_PREPROCESS_H_
