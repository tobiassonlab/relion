#ifndef RELION_TOMO_RECONSTRUCT_PARTICLE_GPU_H
#define RELION_TOMO_RECONSTRUCT_PARTICLE_GPU_H

#include <vector>
#include <src/jaz/image/buffered_image.h>
#include <src/jaz/gravis/t4Matrix.h>

class Tomogram;
class ParticleSet;
class ParticleIndex;
class AberrationsCache;

namespace relion_tomo
{

#ifdef _CUDA_ENABLED

// Manages GPU-resident (or Z-slab partitioned) FP64 3D Fourier accumulators
// with strictly isolated half-sets (half1 and half2) for relion_tomo_reconstruct_particle.
class TomoReconPartGpuContext
{
	public:
		TomoReconPartGpuContext();
		~TomoReconPartGpuContext();

		TomoReconPartGpuContext(const TomoReconPartGpuContext&) = delete;
		TomoReconPartGpuContext& operator=(const TomoReconPartGpuContext&) = delete;

		// Allocate FP64 accumulators for boxSize x boxSize x boxSize (half-FFT xdim = boxSize/2+1)
		// and halfCount in {1, 2}. Automatically chooses full-volume residency or Z-slab mode
		// based on live free VRAM. Returns false if VRAM is insufficient (caller falls back to CPU).
		bool init(int boxSize, int halfCount, bool verbose);

		// Release all GPU allocations so VRAM is free for subsequent stages (e.g. finalise()).
		void release();

		bool isInitialized() const;
		bool isFullVolumeResident() const;
		int  zSlabSize() const;

		// Upload initial host accumulators into full-volume GPU accumulators (for --only_do_unfinished).
		bool uploadAccumulators(
				const std::vector<BufferedImage<dComplex>>& dataImgFS,
				const std::vector<BufferedImage<double>>& ctfImgFS);

		// Download full-volume GPU accumulators into host dataImgFS[0..halfCount-1], ctfImgFS[0..halfCount-1].
		bool downloadAccumulators(
				std::vector<BufferedImage<dComplex>>& dataImgFS,
				std::vector<BufferedImage<double>>& ctfImgFS);

		// Zero GPU accumulators (used for isolated live self-check).
		bool zeroAccumulators();

		// Extract, FFT, CTF/aberration/whiten-weight, and deterministically gather-backproject all
		// visible particle tilt slices for one tomogram on GPU.
		// - In full-volume mode: accumulates directly into GPU resident d_data[h] / d_ctf[h].
		// - In Z-slab mode: iterates Z-slabs and adds each slab into hostDataImgFS / hostCtfImgFS.
		// Returns false if GPU cannot process this tomogram (caller falls back cleanly to CPU).
		bool processTomogram(
				const Tomogram& tomogram,
				const ParticleSet& particleSet,
				const std::vector<ParticleIndex>& tomoParticles,
				const AberrationsCache& aberrationsCache,
				const BufferedImage<float>& doseWeights,
				const BufferedImage<int>& xRanges,
				const BufferedImage<float>* noiseWeights,
				double binnedOutPixelSize,
				double binning,
				int s02D,
				bool do_ctf,
				bool flip_value,
				bool do_circle_crop,
				bool do_whiten,
				int cpu_threads,
				std::vector<BufferedImage<dComplex>>& hostDataImgFS,
				std::vector<BufferedImage<double>>& hostCtfImgFS,
				bool verbose);

	private:
		struct Impl;
		Impl* impl_;
};

// RAII GPU session for Rank-0 FP64 3D finalise reconstruction.
// Reuses 3D cuFFT plans (Z2D, D2Z), shared cuFFT work area, volume buffers
// (d_fs, d_ctf, d_rs), and heuristic radial-average buffers across half1,
// half2, and merged reconstructions whenever (w, h, d) match.
class TomoReconPartFinaliseGpuSession
{
	public:
		TomoReconPartFinaliseGpuSession();
		~TomoReconPartFinaliseGpuSession();

		TomoReconPartFinaliseGpuSession(const TomoReconPartFinaliseGpuSession&) = delete;
		TomoReconPartFinaliseGpuSession& operator=(const TomoReconPartFinaliseGpuSession&) = delete;

		bool ensureAllocated(int w, int h, int d, bool needHeuristic, bool verbose);
		void release();
		bool isAllocatedFor(int w, int h, int d) const;

		struct Impl;
		Impl* impl() const { return impl_; }

	private:
		Impl* impl_;
};

// Rank-0 FP64 GPU point-group symmetrisation (exact match to Symmetry::symmetrise_FS_complex/real).
// Returns false if live free VRAM headroom (< 75% free) is insufficient (caller falls back to CPU).
bool gpuSymmetriseFS(
		BufferedImage<dComplex>& dataImgFS,
		BufferedImage<double>& ctfImgFS,
		const std::vector<gravis::d4Matrix>& symmetryMatrices,
		bool verbose);

// Rank-0 FP64 GPU 3D gridding correction + Wiener/heuristic CTF correction.
// Produces dataImgRS and dataImgDivRS without mutating host dataImgFS.
// When session != nullptr, reuses cached 3D cuFFT plans and GPU buffers across calls.
// Returns false if live free VRAM headroom (< 75% free) is insufficient (caller falls back to CPU).
bool gpuReconstruct3D(
		BufferedImage<double>& dataImgRS,
		BufferedImage<double>& dataImgDivRS,
		const BufferedImage<double>& ctfImgFS,
		const BufferedImage<dComplex>& dataImgFS,
		double SNR,
		bool verbose,
		TomoReconPartFinaliseGpuSession* session = nullptr);

// Rank-0 FP64 GPU 3D spherical taper (exact match to Reconstruction::taper).
// Returns false if live free VRAM headroom (< 75% free) is insufficient (caller falls back to CPU).
bool gpuTaper3D(
		BufferedImage<double>& img,
		double dist,
		bool do_subtract_mean,
		bool verbose);

#endif // _CUDA_ENABLED

} // namespace relion_tomo

#endif // RELION_TOMO_RECONSTRUCT_PARTICLE_GPU_H
