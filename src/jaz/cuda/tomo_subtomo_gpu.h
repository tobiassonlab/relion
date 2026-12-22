// SPDX-License-Identifier: GPL-2.0-or-later
#ifndef RELION_TOMO_SUBTOMO_GPU_H
#define RELION_TOMO_SUBTOMO_GPU_H

#include <string>

namespace relion_tomo
{

struct SubtomoGpuConfig
{
	int w0 = 0;
	int h0 = 0;
	int fc = 0;
	int s02D = 0;
	int s2D = 0;
	int s3D = 0;
	int boundary = 0;
	int out2D = 0;

	double binning = 1.0;
	double binned_pixel_size = 1.0;
	double relative_box_scale = 1.0;
	float sign = 1.0f;

	bool do_stack2d = false;
	bool do_ctf = true;
	bool do_whiten = false;
	bool do_circle_precrop = false;
	bool do_circle_crop = true;
	bool do_narrow_circle_crop = true;
	bool do_gridding_precorrection = false;
	bool need_ctf_vol = false;
	bool need_mult_vol = false;

	int num_optics_groups = 0;
	bool has_sym_aberr = false;
	bool has_antisym_aberr = false;

	int opt_mode = 1;
	int max_particles_hint = 0;
};

struct SubtomoSliceParams
{
	int part_idx;
	int frame_idx;
	int origin_x;
	int origin_y;
	int og;
	int has_mag;

	double mx;
	double my;

	double K1;
	double K2;
	double K3;
	double K4;
	double K5;
	double Axx;
	double Axy;
	double Ayy;
	double scale;
	double dose;
	double m00;
	double m01;
	double m10;
	double m11;

	double ux;
	double uy;
	double uz;
	double vx;
	double vy;
	double vz;
	double proj_scale;
};

#ifdef _CUDA_ENABLED

class TomoSubtomoGpuRunner
{
public:
	TomoSubtomoGpuRunner();
	~TomoSubtomoGpuRunner();

	TomoSubtomoGpuRunner(const TomoSubtomoGpuRunner&) = delete;
	TomoSubtomoGpuRunner& operator=(const TomoSubtomoGpuRunner&) = delete;

	// Upload per-tomogram buffers and size dynamic batching to live free VRAM.
	// Returns false (with fallback_reason) if the tomogram stack exceeds 60% of
	// free VRAM or device workspace allocation fails, allowing clean CPU fallback.
	bool initTomogram(
		const SubtomoGpuConfig& cfg,
		const float* h_tomo_stack,
		const float* h_dose_weights,
		const float* h_noise_weights,
		const int* h_x_ranges,
		const double* h_sym_aberr,
		const float* h_antisym_aberr_ri,
		int num_particles,
		std::string& fallback_reason);

	int maxBatchParticles() const;
	int maxBatchSlices() const;

	// Pinned host input slice descriptor buffer for slot (0 or 1), sized for maxBatchSlices().
	SubtomoSliceParams* hostSlicesPtr(int slot);

	// Execute one particle batch synchronously and copy results to pinned host buffer `slot` (0 or 1).
	void runBatch(
		int slot,
		int batch_particles,
		const SubtomoSliceParams* h_slices,
		int num_slices);

	// Enqueue H2D, GPU kernels, and D2H asynchronously for `slot` (0 or 1).
	// Assumes caller has already populated hostSlicesPtr(slot) with `num_slices` entries.
	void submitBatchAsync(
		int slot,
		int batch_particles,
		int num_slices);

	// Block until D2H for `slot` (0 or 1) has completed.
	void waitBatch(int slot);

	const float* hostStack2dPtr(int slot) const;
	const float* hostVolDataPtr(int slot) const;
	const float* hostVolCtfPtr(int slot) const;
	const float* hostVolMultPtr(int slot) const;

	void release();

private:
	struct Impl;
	Impl* impl_;
};

#endif // _CUDA_ENABLED

} // namespace relion_tomo

#endif // RELION_TOMO_SUBTOMO_GPU_H
