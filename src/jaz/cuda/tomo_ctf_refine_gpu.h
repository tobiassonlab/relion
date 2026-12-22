#ifndef RELION_TOMO_CTF_REFINE_GPU_H
#define RELION_TOMO_CTF_REFINE_GPU_H

#include <vector>
#include <src/jaz/image/buffered_image.h>
#include <src/jaz/optics/aberration_fit.h>
#include <src/jaz/tomography/tomo_neon_opt.h>

class Tomogram;
class ParticleSet;
class ParticleIndex;
class AberrationsCache;

namespace relion_tomo
{

enum class CtfRefineCacheTier
{
	None = 0,
	TierA = 1,
	TierB = 2,
	TierC = 3
};

// Per-tomogram Fourier slice cache toggle (RELION_TOMO_CTF_CACHE=0|1|2):
//   0 = disabled (Tier C batched streaming)
//   1 = auto VRAM-budgeted Tier A/B/C when >= 2 stages are active (default)
//   2 = live self-check (run both cached and uncached GPU accumulators; verify max_rel_err <= 1e-11)
// Forced to 0 when RELION_STOCK_PARITY=1, RELION_TOMO_STOCK_BUG_COMPAT=1, or RELION_TOMO_CTF_GPU=0.
inline int ctfRefineCacheMode()
{
	if (stockBugCompat() || ctfRefineGpuMode() == 0)
	{
		return 0;
	}
	static const int mode = parseToggleEnv("RELION_TOMO_CTF_CACHE", 1);
	return mode;
}

#ifdef _CUDA_ENABLED

// Manages GPU-resident reference half-maps (strictly isolated OwnHalf),
// aberration caches, per-tomogram tilt stack (or streaming fallback for
// 11-12 GiB GPUs), VRAM-budgeted per-tomogram Fourier slice cache (Tier A/B/C),
// and batched FP64 accumulation for relion_tomo_refine_ctf[_mpi].
class TomoCtfRefineGpuContext
{
	public:
		TomoCtfRefineGpuContext();
		~TomoCtfRefineGpuContext();

		TomoCtfRefineGpuContext(const TomoCtfRefineGpuContext&) = delete;
		TomoCtfRefineGpuContext& operator=(const TomoCtfRefineGpuContext&) = delete;

		// Upload both half-set Fourier reference maps (image_FS[0] and image_FS[1]),
		// aberration caches (symmetrical / phaseShift), and circular crop mask LUT once per run.
		// Returns false if live free VRAM is insufficient (caller falls back to CPU).
		bool init(
				const std::vector<BufferedImage<fComplex>>& referenceFS,
				const AberrationsCache& aberrationsCache,
				int boxSize,
				int opticsGroupCount,
				bool verbose);

		// Release all persistent and per-tomogram GPU allocations.
		void release();

		bool isInitialized() const;

		// Upload per-tomogram auxiliary tables (doseWeights, freqWeights, xRanges),
		// upload tomogram.stack (FP32) if VRAM permits, and build VRAM-budgeted
		// per-tomogram Fourier slice cache (Tier A: zobs+prd, Tier B: zobs, Tier C: streaming)
		// when >= 2 stages are active (or under RELION_TOMO_CTF_CACHE=2).
		// Returns false if VRAM is insufficient for auxiliary tables (caller falls back to CPU).
		bool beginTomogram(
				const Tomogram& tomogram,
				const ParticleSet& particleSet,
				const std::vector<ParticleIndex>& tomoParticles,
				const BufferedImage<float>& freqWeights,
				const BufferedImage<float>& doseWeights,
				const BufferedImage<int>& xRanges,
				int f0, int f1,
				int cpu_threads,
				bool need_defocus,
				bool need_scale,
				bool need_aberr,
				bool verbose);

		// Release per-tomogram GPU allocations (including slice cache) while keeping
		// reference maps, aberration caches, and circular crop mask LUT.
		void endTomogram();

		bool isTomogramReady() const;
		bool isStackOnGpu() const;
		CtfRefineCacheTier cacheTier() const;

		// Stage 1 (refineDefocus): Exact GPU extraction + batched 2D R2C cuFFT +
		// FP64 Fourier phase shift + 3D OwnHalf trilinear forward projection +
		// FP64 EvenData accumulation per frame (sh x s x fc).
		// Returns false ONLY on pre-flight VRAM/plan failure (before accumulation starts);
		// runtime CUDA/cuFFT failures during accumulation clean up and call REPORT_ERROR.
		bool accumulateDefocus(
				const Tomogram& tomogram,
				const ParticleSet& particleSet,
				const std::vector<ParticleIndex>& tomoParticles,
				int f0, int f1,
				int cpu_threads,
				BufferedImage<aberration::EvenData>& evenData,
				bool verbose);

		// Stage 2 (updateScale): Exact GPU extraction + batched 2D R2C cuFFT +
		// FP64 Fourier phase shift + 3D OwnHalf trilinear forward projection +
		// unscaled AmplitudeModulated CTF + doseWeight + FP64 sum_prdObs_f / sum_prdSqr_f.
		// Returns false ONLY on pre-flight VRAM/plan failure; runtime errors call REPORT_ERROR.
		bool accumulateScale(
				const Tomogram& tomogram,
				const ParticleSet& particleSet,
				const std::vector<ParticleIndex>& tomoParticles,
				int f0, int f1,
				int cpu_threads,
				std::vector<double>& sum_prdObs_f,
				std::vector<double>& sum_prdSqr_f,
				bool verbose);

		// Stage 3 (updateAberrations): Exact GPU extraction + batched 2D R2C cuFFT +
		// FP64 Fourier phase shift + 3D OwnHalf trilinear forward projection +
		// FP64 EvenData & OddData accumulation per optics group (sh x s per group).
		// Returns false ONLY on pre-flight VRAM/plan failure; runtime errors call REPORT_ERROR.
		bool accumulateAberrations(
				const Tomogram& tomogram,
				const ParticleSet& particleSet,
				const std::vector<ParticleIndex>& tomoParticles,
				int f0, int f1,
				int cpu_threads,
				std::vector<BufferedImage<aberration::EvenData>>& evenData_perGroup,
				std::vector<BufferedImage<aberration::OddData>>& oddData_perGroup,
				bool verbose);

	private:
		struct Impl;
		Impl* impl_;
};

#endif // _CUDA_ENABLED

} // namespace relion_tomo

#endif // RELION_TOMO_CTF_REFINE_GPU_H
