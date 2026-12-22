/***************************************************************************
 *
 * CUDA GPU acceleration for relion_tomo_reconstruct_tomogram[_mpi]:
 *  - Batched 2D cuFFT CTF modulation (applyCtf)
 *  - Z-slab-tiled real-space backprojection (backproject & backprojectPsf)
 *    with explicit software FP64 bilinear interpolation and FP64 accumulation
 *  - GPU 3D Wiener deconvolution (correct3D_RS) with automatic VRAM gating
 *
 ***************************************************************************/

#ifndef RELION_TOMO_RECONSTRUCT_TOMOGRAM_GPU_H
#define RELION_TOMO_RECONSTRUCT_TOMOGRAM_GPU_H

#include <cstddef>
#include <string>
#include <vector>

namespace relion_tomo
{

// Compute exact output 2D dimensions matching Resampling::downsampleFiltStack_2D_full
// and Resampling::FourierCrop_fullStack.
inline void tomoResample2DOutputDims(
	int w,
	int h,
	bool do_resample,
	double factor,
	bool keep_size_even,
	int& w_out,
	int& h_out)
{
	if (!do_resample || factor == 1.0)
	{
		w_out = w;
		h_out = h;
		return;
	}
	w_out = static_cast<int>(w / factor);
	h_out = static_cast<int>(h / factor);
	if (keep_size_even)
	{
		w_out -= w_out % 2;
		h_out -= h_out % 2;
	}
}

// First two rows of a 4x4 projection matrix in FP64.
struct TomoReconProj2x4
{
	double r00, r01, r02, r03;
	double r10, r11, r12, r13;
};

// Exact CTF::getCTF parameters per tilt frame for real-space WBP applyCtf
// (do_abs=false, do_only_flip_phases=false, do_intact_until_first_peak=true,
//  do_damping=false, gammaOffset=0.0, do_intact_after_first_peak=false).
struct TomoReconCtfParams
{
	double K1;
	double K2;
	double K3;
	double K5;
	double Axx;
	double Axy;
	double Ayy;
	double scale;
	double m00, m01, m10, m11;
	int has_mag;
	int _pad;
};

#ifdef _CUDA_ENABLED

// Batched GPU 2D Zero-DC + Resampling matching Normalization::zeroDC_stack +
// Resampling::downsampleFiltStack_2D_full (default) or Resampling::FourierCrop_fullStack (--Fc).
// Dynamically chunks frames to <= 45% of live free VRAM (minimum 1 frame).
// Pre-allocates all GPU resources before modifying h_out so CPU fallback is safe.
bool tomoGpuZeroDcAndResample2D(
	const float* h_in,
	int w,
	int h,
	int fc,
	bool do_zero_dc,
	bool do_resample,
	bool fourier_crop,
	double factor,
	bool keep_size_even,
	float* h_out_ptr,
	int w_out,
	int h_out,
	int gpu_dev_id,
	size_t min_free_gpu_bytes,
	std::string* fail_reason = nullptr);

// Batched 2D cuFFT CTF modulation for stackAct (in-place) and optional psfStack (out).
// Dynamically chunks frames to fit within <= 50% of live free VRAM.
// Pre-allocates all GPU resources before modifying host outputs so CPU fallback is safe.
bool tomoGpuApplyCtf(
	float* h_stackAct,
	float* h_psfStack,
	int w,
	int h,
	int fc,
	double pixelSizeAct,
	const TomoReconCtfParams* h_ctfs,
	int gpu_dev_id,
	size_t min_free_gpu_bytes,
	std::string* fail_reason = nullptr);

// Z-slab-tiled CUDA real-space backprojection matching RealSpaceBackprojection::backproject
// (Linear interpolation, explicit software bilinear interpolation from FP32 stack,
//  FP64 projection & accumulation, exact Tapering::getTaperWeight2D).
bool tomoGpuBackproject(
	const float* h_stack,
	int sx,
	int sy,
	int fc,
	const TomoReconProj2x4* h_proj,
	float* h_out,
	int nx,
	int ny,
	int nz,
	double origin_x,
	double origin_y,
	double origin_z,
	double spacing,
	double taperFalloff,
	double taperDist,
	bool accumulate,
	int gpu_dev_id,
	size_t min_free_gpu_bytes,
	std::string* fail_reason = nullptr);

// Z-slab-tiled CUDA real-space PSF backprojection matching RealSpaceBackprojection::backprojectPsf
// (Linear interpolation, exact linearXYkernel, FP64 coordinates & accumulation).
bool tomoGpuBackprojectPsf(
	const TomoReconProj2x4* h_proj,
	int fc,
	float* h_psf,
	int nx,
	int ny,
	int nz,
	double spacing,
	bool accumulate,
	int gpu_dev_id,
	size_t min_free_gpu_bytes,
	std::string* fail_reason = nullptr);

// GPU 3D Wiener deconvolution matching Reconstruction::correct3D_RS (FFT::Both scaling).
// Runs on GPU when d_real + d_dataFS + d_psfFS + cuFFT workspace fits within 75% of live
// free VRAM; otherwise returns false cleanly (leaving h_out untouched) for CPU fallback.
bool tomoGpuCorrect3D_RS(
	const float* h_data,
	const float* h_psf,
	float* h_out,
	int nx,
	int ny,
	int nz,
	double wiener_offset,
	int gpu_dev_id,
	size_t min_free_gpu_bytes,
	std::string* fail_reason = nullptr);

// GPU-resident WBP pipeline session avoiding unnecessary D2H -> H2D round-trips
// across Zero-DC + 2D Resampling -> applyCtf -> backproject (+ PSF) -> 3D Wiener.
// Automatically VRAM-gated (<= 65% live free VRAM) with clean RAII release and fallback.
class TomoReconGpuSession
{
public:
	TomoReconGpuSession();
	~TomoReconGpuSession();

	TomoReconGpuSession(const TomoReconGpuSession&) = delete;
	TomoReconGpuSession& operator=(const TomoReconGpuSession&) = delete;

	void release();

	bool hasResidentStack() const { return d_stackAct_ != nullptr; }
	bool hasResidentPsfStack() const { return d_psfStack_ != nullptr; }
	int stackWidth() const { return stack_w_; }
	int stackHeight() const { return stack_h_; }
	int frameCount() const { return stack_fc_; }

	// Stage 1: Run batched 2D Zero-DC + Resampling directly into GPU-resident d_stackAct_
	// when d_stackAct_ (+ optional d_psfStack_ reservation) fits in <= 65% live free VRAM.
	// Returns false cleanly (nothing retained on GPU) if VRAM is tight or invalid args.
	bool runZeroDcAndResample2DResident(
		const float* h_in,
		int w,
		int h,
		int fc,
		bool do_zero_dc,
		bool do_resample,
		bool fourier_crop,
		double factor,
		bool keep_size_even,
		int w_out,
		int h_out,
		bool reserve_psf_stack,
		int gpu_dev_id,
		size_t min_free_gpu_bytes,
		std::string* fail_reason = nullptr);

	// Copy a single frame (0 <= f < fc) or full stack from device to host (for self-check or fallback).
	bool copyStackFrameToHost(int f, float* h_frame) const;
	bool copyPsfFrameToHost(int f, float* h_frame) const;
	bool copyStackToHost(float* h_dst) const;
	bool copyPsfStackToHost(float* h_dst) const;

	// Stage 2: In-place GPU applyCtf on resident d_stackAct_, producing resident d_psfStack_ if do_psf.
	// Pre-allocates all GPU resources before modifying d_stackAct_ so fallback is safe.
	bool runApplyCtfResident(
		bool do_psf,
		double pixelSizeAct,
		const TomoReconCtfParams* h_ctfs,
		std::string* fail_reason = nullptr);

	// Stage 3+4+5: GPU-resident backproject (+ optional PSF backproject + optional 3D Wiener).
	// - When 3D volume (and 3D Wiener buffers when do_wiener=true) fit in <= 65% live free VRAM,
	//   runs fully GPU-resident with zero intermediate D2H/H2D round-trips and writes the final
	//   volume directly to h_out (dimensions: do_wiener ? 2*(nx/2) : nx, ny, nz).
	// - When 3D Wiener cannot fit in 65% VRAM, still performs Z-slab backproject directly from
	//   resident d_stackAct_ / d_psfStack_ (avoiding H2D of stacks), populates *h_psf_fallback_vec
	//   if do_wiener=true, sets *out_wiener_done=false, and returns true so caller runs
	//   tomoGpuCorrect3D_RS (75% budget after stacks freed) or CPU fallback.
	// - Optional debug vectors (non-null only in =2 self-check mode) receive pre-Wiener data & PSF.
	bool runBackprojectAndOptionalWienerResident(
		const TomoReconProj2x4* h_proj,
		float* h_out,
		std::vector<float>* h_psf_fallback_vec,
		int nx,
		int ny,
		int nz,
		double origin_x,
		double origin_y,
		double origin_z,
		double spacing,
		double taperFalloff,
		double taperDist,
		bool do_wiener,
		bool apply_ctf_psf,
		double wiener_offset,
		bool* out_wiener_done,
		std::vector<float>* h_out_pre_wiener_debug = nullptr,
		std::vector<float>* h_psf_debug = nullptr,
		std::string* fail_reason = nullptr);

private:
	int dev_id_;
	size_t min_free_gpu_bytes_;
	int stack_w_;
	int stack_h_;
	int stack_fc_;
	float* d_stackAct_;
	float* d_psfStack_;
};

#endif // _CUDA_ENABLED

} // namespace relion_tomo

#endif // RELION_TOMO_RECONSTRUCT_TOMOGRAM_GPU_H
