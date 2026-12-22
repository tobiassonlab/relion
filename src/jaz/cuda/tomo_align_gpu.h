#ifndef RELION_TOMO_ALIGN_GPU_H
#define RELION_TOMO_ALIGN_GPU_H

#include <cstdlib>
#include <vector>
#include <src/jaz/image/buffered_image.h>
#include <src/jaz/gravis/t2Vector.h>
#include <src/jaz/gravis/t3Vector.h>
#include <src/jaz/gravis/t4Matrix.h>
#include <src/jaz/tomography/prediction.h>

class Tomogram;
class ParticleSet;
class ParticleIndex;
class AberrationsCache;
class TomoReferenceMap;

namespace relion_tomo
{

enum class AlignGpuDeformType : int
{
	None = 0,
	Linear = 1,
	Spline = 2
};

struct AlignGpuMotionDesc
{
	bool hasMotion = false;
	int bc = 0;
	const double* basis = nullptr; // pc x bc row-major FP64
};

struct AlignGpuDeformDesc
{
	AlignGpuDeformType type = AlignGpuDeformType::None;
	double imageCentreX = 0.0;
	double imageCentreY = 0.0;
	int gridWidth = 0;
	int gridHeight = 0;
	double gridSpacingX = 1.0;
	double gridSpacingY = 1.0;
};

struct AlignGpuLbfgsConfig
{
	int pc = 0;
	int fc = 0;
	int diam = 0;
	int firstFrame = 0;
	int lastFrame = -1;
	int fs = 0;
	int xs = 0;
	int posBlock = 0;
	int motBlock = 0;
	int defBlock = 0;
	int mpc = 0;
	int dc = 0;

	bool constParticles = false;
	bool constAngles = false;
	bool constShifts = false;
	bool perFrame2DDeformation = false;
	bool alignFirstFrame = true;

	int maxRange = 0;
	double paddingFactor = 1.0;
	double rangeRegulariser = 0.0;
	double angleScale = 0.001;

	AlignGpuMotionDesc motion;
	AlignGpuDeformDesc deform;
};

// STA-2 Phase B GPU optimization toggle:
// 0 = legacy unspecialized Phase B GPU kernel + host frameMats
// 1 = optimized specialized kernel + 2-stage deterministic reduction + GPU frameMats + CUDA Graph (default)
// 2 = live self-check of optimized path vs legacy Phase B GPU path (evals 0, 1, 2 and every 64th)
// Forced to 0 under RELION_STOCK_PARITY=1 or RELION_TOMO_ALIGN_GPU=0.
inline int tomoAlignGpuOptMode()
{
	static const int mode = []() -> int {
		const char* sp = std::getenv("RELION_STOCK_PARITY");
		if (sp && sp[0] != '\0' && std::atoi(sp) != 0)
			return 0;

		const char* ag = std::getenv("RELION_TOMO_ALIGN_GPU");
		if (ag && ag[0] != '\0' && std::atoi(ag) <= 0)
			return 0;

		const char* val = std::getenv("RELION_TOMO_ALIGN_GPU_OPT");
		if (!val || val[0] == '\0')
			return 1;
		int parsed = std::atoi(val);
		if (parsed < 0) parsed = 0;
		if (parsed > 2) parsed = 2;
		return parsed;
	}();
	return mode;
}

#ifdef _CUDA_ENABLED

// Phase A: GPU-accelerated Prediction::computeCroppedCCs.
// Strictly enforces gold-standard half-set isolation (referenceMap.image_FS[hs]).
// Returns true on success (output written to outCCs).
// Returns false on clean pre-flight fallback (e.g. VRAM headroom) without mutating outCCs.
// Reports fatal error via REPORT_ERROR_STR on post-mutation CUDA/cuFFT failures.
bool gpuComputeCroppedCCs(
		const ParticleSet& dataSet,
		const std::vector<ParticleIndex>& partIndices,
		const Tomogram& tomogram,
		const AberrationsCache& aberrationsCache,
		const TomoReferenceMap& referenceMap,
		const BufferedImage<float>& freqWeights,
		const BufferedImage<float>& doseWeights,
		const std::vector<int>& sequence,
		const BufferedImage<int>& xRanges,
		int maxRange,
		bool flip_value,
		int num_threads,
		double paddingFactor,
		Prediction::HalfSet halfSet,
		std::vector<BufferedImage<double>>& outCCs,
		bool verbose);

// Phase B: GPU-resident FP64 ModularAlignment::gradAndValue evaluator.
// Uploads CCs and optional GP motion basis once before LBFGS::optimize.
// Evaluates data-term cost and data-term gradient in FP64 on GPU;
// caller adds motion and deformation priors identically on host.
class TomoAlignLbfgsGpuContext
{
	public:
		TomoAlignLbfgsGpuContext();
		~TomoAlignLbfgsGpuContext();

		TomoAlignLbfgsGpuContext(const TomoAlignLbfgsGpuContext&) = delete;
		TomoAlignLbfgsGpuContext& operator=(const TomoAlignLbfgsGpuContext&) = delete;

		// Pre-flight VRAM check (<= 60% live free VRAM for d_CCs) and one-time upload.
		// Returns false cleanly on insufficient VRAM or unsupported model configuration.
		bool init(
				const AlignGpuLbfgsConfig& cfg,
				const std::vector<BufferedImage<double>>& CCs,
				const std::vector<gravis::d3Vector>& initialPos,
				const std::vector<gravis::d2Vector>& original2DPos,
				const std::vector<gravis::d4Matrix>& frameProj,
				const gravis::d4Matrix& minusCentre,
				const gravis::d4Matrix& plusCentre,
				bool verbose);

		void release();
		bool isInitialized() const;

		// Fast STA-2 path: constructs frame projection matrices on GPU from persistent
		// centProj + x, runs specialized low-register kernel + deterministic 2-stage
		// block reduction inside a lazily-captured CUDA Graph on a dedicated stream.
		// Reports fatal error via REPORT_ERROR_STR on CUDA/cuBLAS execution failures.
		double evalDataTerm(
				const std::vector<double>& x,
				std::vector<double>& gradDest) const;

		// Legacy Phase B path: accepts host-computed frame matrices and runs unspecialized kernel.
		// Used when RELION_TOMO_ALIGN_GPU_OPT=0 and for RELION_TOMO_ALIGN_GPU_OPT=2 self-check.
		double evalDataTerm(
				const std::vector<double>& x,
				const std::vector<gravis::d4Matrix>& P,
				const std::vector<gravis::d4Matrix>& P_phi,
				const std::vector<gravis::d4Matrix>& P_theta,
				const std::vector<gravis::d4Matrix>& P_psi,
				std::vector<double>& gradDest) const;

	private:
		struct Impl;
		Impl* impl_;
};

#endif // _CUDA_ENABLED

} // namespace relion_tomo

#endif // RELION_TOMO_ALIGN_GPU_H
