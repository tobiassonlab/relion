#include "ctf_refinement.h"
#include <src/jaz/tomography/projection/projection.h>
#include <src/jaz/tomography/projection/Fourier_backprojection.h>
#include <src/jaz/tomography/reconstruction.h>
#include <src/jaz/image/centering.h>
#include <src/jaz/image/padding.h>
#include <src/jaz/tomography/tomo_ctf_helper.h>
#include <src/jaz/image/power_spectrum.h>
#include <src/jaz/tomography/tomolist.h>
#include <src/jaz/tomography/particle_set.h>
#include <src/jaz/tomography/tomo_ctf_helper.h>
#include <src/jaz/tomography/prediction.h>
#include <src/jaz/tomography/projection/projection.h>
#include <src/jaz/tomography/tomogram.h>
#include <src/jaz/tomography/tomo_neon_opt.h>
#include <src/jaz/cuda/tomo_gpu_common.h>
#ifdef _CUDA_ENABLED
#include <src/jaz/cuda/tomo_ctf_refine_gpu.h>
#endif
#include <src/jaz/tomography/tilt_geometry.h>
#include <src/jaz/math/Zernike_helper.h>
#include <src/jaz/optimization/nelder_mead.h>
#include <src/jaz/optimization/lbfgs.h>
#include <src/jaz/optics/damage.h>
#include <src/jaz/optics/magnification_helper.h>
#include <src/jaz/util/zio.h>
#include <src/jaz/util/log.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <src/time.h>
#include <mpi.h>

#define TIMING 0


using namespace gravis;
using namespace aberration;

namespace
{

#ifdef _CUDA_ENABLED
void verifyEvenDataParity(
		const BufferedImage<EvenData>& gpuEven,
		const BufferedImage<EvenData>& cpuEven,
		double tol,
		const char* label,
		double& out_max_rel_err)
{
	const int sh = gpuEven.xdim;
	const int s  = gpuEven.ydim;
	const int fc = gpuEven.zdim;

	double max_diff_A = 0.0, max_ref_A = 0.0;
	double max_diff_b = 0.0, max_ref_b = 0.0;

	for (int f = 0; f < fc; f++)
	for (int y = 0; y < s;  y++)
	for (int x = 0; x < sh; x++)
	{
		const EvenData& g = gpuEven(x, y, f);
		const EvenData& c = cpuEven(x, y, f);
		const double gA[3] = {g.Axx, g.Axy, g.Ayy};
		const double cA[3] = {c.Axx, c.Axy, c.Ayy};
		for (int k = 0; k < 3; k++)
		{
			if (!std::isfinite(gA[k]) || !std::isfinite(cA[k]))
			{
				REPORT_ERROR_STR(label << ": non-finite EvenData.A detected in GPU/CPU self-check at ("
						<< x << "," << y << "," << f << ")");
			}
			const double d = std::abs(gA[k] - cA[k]);
			const double r = std::abs(cA[k]);
			if (d > max_diff_A) max_diff_A = d;
			if (r > max_ref_A) max_ref_A = r;
		}
		const double gb[2] = {g.bx, g.by};
		const double cb[2] = {c.bx, c.by};
		for (int k = 0; k < 2; k++)
		{
			if (!std::isfinite(gb[k]) || !std::isfinite(cb[k]))
			{
				REPORT_ERROR_STR(label << ": non-finite EvenData.b detected in GPU/CPU self-check at ("
						<< x << "," << y << "," << f << ")");
			}
			const double d = std::abs(gb[k] - cb[k]);
			const double r = std::abs(cb[k]);
			if (d > max_diff_b) max_diff_b = d;
			if (r > max_ref_b) max_ref_b = r;
		}
	}

	const double rel_A = max_diff_A / std::max(1e-12, max_ref_A);
	const double rel_b = max_diff_b / std::max(1e-12, max_ref_b);
	const double max_rel = std::max(rel_A, rel_b);
	out_max_rel_err = max_rel;

	if (!std::isfinite(rel_A) || !std::isfinite(rel_b) || !(max_rel <= tol))
	{
		REPORT_ERROR_STR(label << ": GPU/CPU self-check FAILED (rel_A=" << rel_A
				<< ", rel_b=" << rel_b << ", tol=" << tol << ")");
	}
}

void verifyOddDataParity(
		const BufferedImage<OddData>& gpuOdd,
		const BufferedImage<OddData>& cpuOdd,
		double tol,
		const char* label,
		double& out_max_rel_err)
{
	const int sh = gpuOdd.xdim;
	const int s  = gpuOdd.ydim;
	const int fc = gpuOdd.zdim;

	double max_diff_a = 0.0, max_ref_a = 0.0;
	double max_diff_b = 0.0, max_ref_b = 0.0;

	for (int f = 0; f < fc; f++)
	for (int y = 0; y < s;  y++)
	for (int x = 0; x < sh; x++)
	{
		const OddData& g = gpuOdd(x, y, f);
		const OddData& c = cpuOdd(x, y, f);
		if (!std::isfinite(g.a) || !std::isfinite(c.a) ||
		    !std::isfinite(g.b.real) || !std::isfinite(c.b.real) ||
		    !std::isfinite(g.b.imag) || !std::isfinite(c.b.imag))
		{
			REPORT_ERROR_STR(label << ": non-finite OddData detected in GPU/CPU self-check at ("
					<< x << "," << y << "," << f << ")");
		}
		const double da = std::abs(g.a - c.a);
		const double ra = std::abs(c.a);
		if (da > max_diff_a) max_diff_a = da;
		if (ra > max_ref_a) max_ref_a = ra;

		const double dbr = std::abs(g.b.real - c.b.real);
		const double dbi = std::abs(g.b.imag - c.b.imag);
		const double db = (dbr > dbi) ? dbr : dbi;
		const double rbr = std::abs(c.b.real);
		const double rbi = std::abs(c.b.imag);
		const double rb = (rbr > rbi) ? rbr : rbi;
		if (db > max_diff_b) max_diff_b = db;
		if (rb > max_ref_b) max_ref_b = rb;
	}

	const double rel_a = max_diff_a / std::max(1e-12, max_ref_a);
	const double rel_b = max_diff_b / std::max(1e-12, max_ref_b);
	const double max_rel = std::max(rel_a, rel_b);
	out_max_rel_err = max_rel;

	if (!std::isfinite(rel_a) || !std::isfinite(rel_b) || !(max_rel <= tol))
	{
		REPORT_ERROR_STR(label << ": GPU/CPU self-check FAILED (rel_a=" << rel_a
				<< ", rel_b=" << rel_b << ", tol=" << tol << ")");
	}
}

void verifyVectorParity(
		const std::vector<double>& gpuVec,
		const std::vector<double>& cpuVec,
		double tol,
		const char* label,
		double& out_max_rel_err)
{
	if (gpuVec.size() != cpuVec.size())
	{
		REPORT_ERROR_STR(label << ": GPU/CPU self-check size mismatch ("
				<< gpuVec.size() << " vs " << cpuVec.size() << ")");
	}
	double max_diff = 0.0;
	double max_ref = 0.0;
	for (size_t i = 0; i < gpuVec.size(); i++)
	{
		const double g = gpuVec[i];
		const double c = cpuVec[i];
		if (!std::isfinite(g) || !std::isfinite(c))
		{
			REPORT_ERROR_STR(label << ": non-finite value detected in GPU/CPU self-check at index " << i);
		}
		const double d = std::abs(g - c);
		const double r = std::abs(c);
		if (d > max_diff) max_diff = d;
		if (r > max_ref) max_ref = r;
	}
	const double rel_err = max_diff / std::max(1e-12, max_ref);
	out_max_rel_err = rel_err;
	if (!std::isfinite(rel_err) || !(rel_err <= tol))
	{
		REPORT_ERROR_STR(label << ": GPU/CPU self-check FAILED (max_rel_err=" << rel_err
				<< ", max_diff=" << max_diff << ", max_ref=" << max_ref << ", tol=" << tol << ")");
	}
}

struct TomoGpuScopeGuard
{
	relion_tomo::TomoCtfRefineGpuContext* ctx;
	~TomoGpuScopeGuard()
	{
		if (ctx != nullptr)
		{
			ctx->endTomogram();
		}
	}
};
#endif // _CUDA_ENABLED

} // anonymous namespace


CtfRefinementProgram::CtfRefinementProgram(int argc, char *argv[])
	: RefinementProgram(argc, argv),
	  do_gpu(false),
	  use_gpu(false),
	  gpu_device_id(-1)
{
}

void CtfRefinementProgram::run()
{
	parseInput();

	Log::beginSection("Initialising");

		use_gpu = initGpuDevice(0, 1, "relion_tomo_refine_ctf", verbosity > 0);

		RefinementProgram::init();

		initTempDirectories();

		AberrationsCache aberrationsCache(particleSet.optTable, boxSize, particleSet.getTiltSeriesPixelSize(0));

	Log::endSection();


	std::vector<int> tomoIndices = ParticleSet::enumerate(particles);

	processTomograms(tomoIndices, aberrationsCache, true);


	finalise();
}

bool CtfRefinementProgram::initGpuDevice(
		int mpi_rank,
		int mpi_size,
		const char* prog_name,
		bool verbose)
{
	gpu_device_id = -1;
	if (!do_gpu) return false;

	if (relion_tomo::stockBugCompat())
	{
		if (verbose)
		{
			Log::print("RELION_TOMO_STOCK_BUG_COMPAT=1: forcing CPU fallback.");
		}
		return false;
	}

	const int gpu_mode = relion_tomo::ctfRefineGpuMode();
	if (gpu_mode == 0)
	{
		if (verbose)
		{
			Log::print("RELION_TOMO_CTF_GPU=0: forcing CPU fallback.");
		}
		return false;
	}

#ifdef _CUDA_ENABLED
	gpu_device_id = relion_tomo::selectTomoGpuDevice(
			gpu_ids, mpi_rank, mpi_size, prog_name, verbose);
	if (gpu_device_id < 0)
	{
		if (verbose)
		{
			Log::warn("No usable CUDA GPU found for --gpu; falling back to CPU.");
		}
		return false;
	}
	return true;
#else
	(void)mpi_rank;
	(void)mpi_size;
	(void)prog_name;
	if (verbose)
	{
		Log::warn("RELION was compiled without CUDA - ignoring --gpu and running on CPU.");
	}
	return false;
#endif
}

void CtfRefinementProgram::parseInput()
{
	IOParser parser;
	parser.setCommandLine(argc, argv);

	_readParams(parser);


	int defocus_section = parser.addSection("Defocus refinement options");

	do_refine_defocus = parser.checkOption("--do_defocus", "Refine the (astigmatic) defocus.");
	do_regularise_defocus = parser.checkOption("--do_reg_defocus", "Regularise defocus estimation (i.e. require tilts to have similar defoci).");
	lambda_reg = textToDouble(parser.getOption("--lambda", "Defocus regularisation scale", "0.001"));
	if (lambda_reg < 0.0) lambda_reg = 0.0;

	minDelta = textToDouble(parser.getOption("--d0", "Min. defocus offset to test [Å]", "-3000"));
	maxDelta = textToDouble(parser.getOption("--d1", "Max. defocus offset to test [Å]", "3000"));
	deltaSteps = textToInteger(parser.getOption("--ds", "Number of defocus steps in-between", "100"));

	k_min_Ang = textToDouble(parser.getOption("--kmin", "Lowest spatial frequency to consider [Å]", "30"));
	do_reset_to_common = parser.checkOption("--reset_to_common", "Reset the CTFs of all tilts to a common one prior to local refinement.");


	int scale_section = parser.addSection("Scale estimation options");

	do_refine_scale = parser.checkOption("--do_scale", "Refine the contrast scale");
	bool per_frame_scale = parser.checkOption("--per_frame_scale", "Estimate the scale per frame (no Lambert fit)");
	bool per_tomogram_scale = parser.checkOption("--per_tomogram_scale", "Estimate the scale per tomogram (luminance may become unstable)");
	if (parser.checkOption("--per_tomo_scale", "Alias for --per_tomogram_scale (compatibility with legacy GUI command strings)"))
	{
		per_tomogram_scale = true;
	}

	if (per_frame_scale && per_tomogram_scale)
	{
		parser.reportError("ERROR: The options --per_frame_scale and --per_tomogram_scale are mutually exclusive");
	}

	do_fit_Lambert_per_tomo = do_refine_scale && per_tomogram_scale;
	do_fit_Lambert_globally = do_refine_scale && !per_frame_scale && !per_tomogram_scale;


	int aberr_section = parser.addSection("Aberration refinement options");

	do_even_aberrations = parser.checkOption("--do_even_aberrations", "Refine even higher-order aberrations");
	do_odd_aberrations = parser.checkOption("--do_odd_aberrations", "Refine odd higher-order aberrations");
	do_refine_aberrations = do_odd_aberrations || do_even_aberrations;

	n_even = textToInteger(parser.getOption("--ne", "Maximal N for even aberrations", "4"));
	n_odd = textToInteger(parser.getOption("--no", "Maximal N for odd aberrations", "3"));

	int expert_section = parser.addSection("Expert options");

	min_frame = textToInteger(parser.getOption("--min_frame", "First frame to consider", "0"));
	max_frame = textToInteger(parser.getOption("--max_frame", "Last frame to consider", "-1"));
	freqCutoffFract = textToDouble(parser.getOption("--cutoff_fract", "Ignore shells for which the relative dose or frequency weight falls below this fraction of the average", "0.02"));

	do_gpu = parser.checkOption("--gpu", "Use available GPU resources for CTF refinement (optional device ids: \"\", \"0\", \"0:1\")");
	gpu_ids = parser.getOption("--gpu", "Device ids for GPU acceleration (e.g. \"\", \"0\", \"0:1\")", "default");
	if (gpu_ids == "default" || gpu_ids.rfind("--", 0) == 0)
	{
		gpu_ids.clear();
	}

	Log::readParams(parser);

	if (parser.checkForErrors())
	{
		REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
	}
}

void CtfRefinementProgram::initTempDirectories()
{
	if (do_refine_defocus)
	{
		ZIO::ensureParentDir(getDefocusTempFilenameRoot(""));
	}

	if (do_refine_scale)
	{
		ZIO::ensureParentDir(getScaleTempFilenameRoot(""));
	}

	if (do_refine_aberrations)
	{
		if (do_even_aberrations)
		{
			ZIO::ensureParentDir(getEvenAberrationsTempFilename("", 0));
		}

		if (do_odd_aberrations)
		{
			ZIO::ensureParentDir(getOddAberrationsTempFilename("", 0));
		}
	}
}

bool CtfRefinementProgram::isTomogramFinished(int t)
{
	if (!only_do_unfinished) return false;
	const std::string tomogram_name = tomogramSet.getTomogramName(t);
	const int gc = particleSet.numberOfOpticsGroups();
	return defocusAlreadyDone(tomogram_name) &&
	       scaleAlreadyDone(tomogram_name) &&
	       aberrationsAlreadyDone(tomogram_name, gc);
}

void CtfRefinementProgram::processTomograms(
		const std::vector<int>& tomoIndices,
		const AberrationsCache& aberrationsCache,
		bool per_tomogram_progress,
		relion_tomo::TomoCtfRefineGpuContext* externalGpuCtx,
		bool* externalSelfChecks)
{
	const int ttc = tomoIndices.size();

#ifdef _CUDA_ENABLED
	relion_tomo::TomoCtfRefineGpuContext localGpuCtx;
	relion_tomo::TomoCtfRefineGpuContext* activeGpuCtx = externalGpuCtx ? externalGpuCtx : &localGpuCtx;
	bool gpu_init_attempted = (externalGpuCtx != nullptr);
	bool gpu_active = (externalGpuCtx != nullptr) ? externalGpuCtx->isInitialized() : false;
	bool local_self_checks[3] = {false, false, false};
	bool* self_checks = externalSelfChecks ? externalSelfChecks : local_self_checks;
	bool& self_check_defocus_done = self_checks[0];
	bool& self_check_scale_done   = self_checks[1];
	bool& self_check_aberr_done   = self_checks[2];
#else
	(void)externalGpuCtx;
	(void)externalSelfChecks;
#endif

	if (verbosity > 0 && !per_tomogram_progress)
	{
		Log::beginProgress("Processing tomograms", ttc);
	}

	for (int tt = 0; tt < ttc; tt++)
	{
		if (verbosity > 0 && !per_tomogram_progress)
		{
			Log::updateProgress(tt);
		}

		abortIfNeeded();

		const int t = tomoIndices[tt];

		int pc = particles[t].size();
		if (pc == 0) continue;

		const std::string tomogram_name = tomogramSet.getTomogramName(t);
		const int gc = particleSet.numberOfOpticsGroups();

		if (only_do_unfinished &&
				defocusAlreadyDone(tomogram_name) &&
				scaleAlreadyDone(tomogram_name) &&
				aberrationsAlreadyDone(tomogram_name, gc) )
		{
			continue;
		}

#ifdef _CUDA_ENABLED
		if (!gpu_init_attempted && use_gpu && !relion_tomo::stockBugCompat() && relion_tomo::ctfRefineGpuMode() > 0)
		{
			gpu_init_attempted = true;
			gpu_active = activeGpuCtx->init(
					referenceMap.image_FS,
					aberrationsCache,
					boxSize,
					particleSet.numberOfOpticsGroups(),
					verbosity > 0);
		}
#endif

		if (verbosity > 0 && per_tomogram_progress)
		{
			Log::beginSection(
				"Tomogram " + ZIO::itoa(tt + 1) + " / " + ZIO::itoa(ttc));

			Log::print("Loading");
		}

		Tomogram tomogram = tomogramSet.loadTomogram(t, true);
		tomogram.validateParticleOptics(particles[t], particleSet);

		const int fc = tomogram.frameCount;

		const double k_min_px = boxSize * tomogram.optics.pixelSize / k_min_Ang;


		particleSet.checkTrajectoryLengths(
				particles[t], fc, "CtfRefinementProgram::run");

		BufferedImage<float> freqWeights = computeFrequencyWeights(
			tomogram, true, 0.0, 0.0, false, num_threads);

		BufferedImage<float> doseWeights = tomogram.computeDoseWeight(boxSize, 1);


		BufferedImage<int> xRanges = findXRanges(freqWeights, doseWeights, freqCutoffFract);

		const int item_verbosity = per_tomogram_progress? verbosity : 0;

		abortIfNeeded();

		relion_tomo::TomoCtfRefineGpuContext* tomoGpuPtr = nullptr;
#ifdef _CUDA_ENABLED
		TomoGpuScopeGuard tomoGpuGuard{nullptr};
		if (gpu_active && activeGpuCtx != nullptr)
		{
			const bool need_defocus = do_refine_defocus && !(only_do_unfinished && defocusAlreadyDone(tomogram.name));
			const bool need_scale   = do_refine_scale   && !(only_do_unfinished && scaleAlreadyDone(tomogram.name));
			const bool need_aberr   = do_refine_aberrations && !(only_do_unfinished && aberrationsAlreadyDone(tomogram.name, gc));
			if (need_defocus || need_scale || need_aberr)
			{
				const int f0 = std::max(0, min_frame);
				const int f1 = (max_frame >= 0) ? std::min(max_frame, fc - 1) : (fc - 1);
				if (activeGpuCtx->beginTomogram(
						tomogram, particleSet, particles[t],
						freqWeights, doseWeights, xRanges,
						f0, f1, num_threads,
						need_defocus, need_scale, need_aberr,
						verbosity > 0))
				{
					tomoGpuPtr = activeGpuCtx;
					tomoGpuGuard.ctx = activeGpuCtx;
				}
			}
		}
#endif

		if (do_refine_defocus)
		{
			refineDefocus(
				t, tomogram, aberrationsCache, freqWeights, doseWeights, xRanges,
				k_min_px, item_verbosity,
				tomoGpuPtr
#ifdef _CUDA_ENABLED
				, &self_check_defocus_done
#else
				, nullptr
#endif
				);

			abortIfNeeded();
		}


		if (do_refine_scale)
		{
			updateScale(
				t, tomogram, aberrationsCache, freqWeights, doseWeights,
				item_verbosity,
				tomoGpuPtr
#ifdef _CUDA_ENABLED
				, &self_check_scale_done
#else
				, nullptr
#endif
				);

			abortIfNeeded();
		}


		if (do_refine_aberrations)
		{
			updateAberrations(
				t, tomogram, aberrationsCache, freqWeights, doseWeights, xRanges,
				item_verbosity,
				tomoGpuPtr
#ifdef _CUDA_ENABLED
				, &self_check_aberr_done
#else
				, nullptr
#endif
				);

			abortIfNeeded();
		}


		if (verbosity > 0 && per_tomogram_progress)
		{
			Log::endSection();
		}

	} // all tomograms

	if (verbosity > 0 && !per_tomogram_progress)
	{
		Log::endProgress();
	}
}

void CtfRefinementProgram::finalise()
{
	if (!do_fit_Lambert_globally && !do_refine_aberrations)
	{
		Log::print("Merging temporary data");
	}
	else
	{
		Log::print("Merging temporary data and performing global fits");
	}

	if (do_refine_defocus)
	{
		collectDefocus();
	}

	if (do_refine_scale)
	{
		if (do_fit_Lambert_globally)
		{
			fitGlobalScale();
		}
		else
		{
			collectScale();
		}
	}

	if (do_refine_aberrations)
	{
		Tomogram tomogram = tomogramSet.loadTomogram(0, false);
		const double k_min_px = boxSize * tomogram.optics.pixelSize / k_min_Ang;

		fitAberrations(k_min_px);
	}

	Log::print("Writing output data");

	if (do_refine_aberrations)
	{
		particleSet.write(outDir + "particles.star");
		optimisationSet.particles = outDir + "particles.star";
	}

	if (do_refine_defocus || do_refine_scale)
	{
		tomogramSet.write(outDir + "tomograms.star");
		optimisationSet.tomograms = outDir + "tomograms.star";
	}

	optimisationSet.write(outDir + "optimisation_set.star");

	mergeLogFiles();

	std::cout << std::endl;
}



void CtfRefinementProgram::refineDefocus(
		int t,
		Tomogram& tomogram,
		const AberrationsCache& aberrationsCache,
		const BufferedImage<float>& freqWeights,
		const BufferedImage<float>& doseWeights,
		const BufferedImage<int>& xRanges,
		double k_min_px,
		int verbosity,
		relion_tomo::TomoCtfRefineGpuContext* gpuCtx,
		bool* selfCheckDone)
{
	const int s = boxSize;
	const int sh = s/2 + 1;
	const int fc = tomogram.frameCount;
	const int pc = particles[t].size();

	EvenData evenZero({0.0, 0.0, 0.0, 0.0, 0.0});
	OddData oddZero({0.0, dComplex(0.0, 0.0)});

	if (only_do_unfinished && defocusAlreadyDone(tomogram.name))
	{
		return;
	}

	if (verbosity > 0)
	{
		Log::beginSection("Refining defocus");
	}

	BufferedImage<EvenData> evenData(sh,s,fc);
	evenData.fill(evenZero);

	if (do_regularise_defocus && do_reset_to_common)
	{
		// temporarily set all CTFs to that of the (chronologically) first frame:

		std::vector<int> chronoOrder = IndexSort<double>::sortIndices(tomogram.cumulativeDose);

		for (int f = 1; f < fc; f++)
		{
			tomogram.centralCTFs[chronoOrder[f]] = tomogram.centralCTFs[chronoOrder[0]];
		}
	}

	const int f0 = std::max(0, min_frame);
	const int f1 = (max_frame >= 0) ? std::min(max_frame, fc - 1) : (fc - 1);
	if (f0 >= fc || f0 > f1)
	{
		REPORT_ERROR_STR("CtfRefinementProgram::refineDefocus: invalid frame range ["
			<< min_frame << ", " << max_frame << "] for tomogram " << tomogram.name
			<< " with " << fc << " frames.");
	}
	const int optMode = relion_tomo::cpuOptMode();

	auto accumulateDefocusCpu = [&](BufferedImage<EvenData>& dstEven, bool showProgress)
	{
		if (showProgress)
		{
			Log::beginProgress("Accumulating defocus evidence", fc);
		}

		if (optMode > 0)
		{
			// Hoist per-particle trajectory/visibility/position/optics lookup outside the frame loop
			// and skip unused oddData allocation, accumulation, and reduction.
			std::vector<std::vector<d3Vector>> partTraj(pc);
			std::vector<std::vector<bool>> partVisible(pc);
			std::vector<d3Vector> partPos(pc);
			std::vector<int> partOg(pc);

			#pragma omp parallel for num_threads(num_threads)
			for (int p = 0; p < pc; p++)
			{
				const ParticleIndex part_id = particles[t][p];
				partTraj[p] = particleSet.getTrajectoryInPixels(
					part_id, fc, tomogram.centre, tomogram.optics.pixelSize);
				partVisible[p] = tomogram.determineVisiblity(partTraj[p], s/2.0);
				partPos[p] = particleSet.getPosition(part_id, tomogram.centre);
				partOg[p] = particleSet.getOpticsGroup(part_id);
			}

			// Hoist thread-local EvenData buffers outside the frame loop
			std::vector<BufferedImage<EvenData>> evenData_thread(num_threads);
			for (int th = 0; th < num_threads; th++)
			{
				evenData_thread[th] = BufferedImage<EvenData>(sh, s);
			}

			const double pix2ang = 1.0 / ((double)s * tomogram.optics.pixelSize);
			const float signScale = -1.f;

			for (int f = f0; f <= f1; f++)
			{
				if (showProgress)
				{
					Log::updateProgress(f);
				}

				for (int th = 0; th < num_threads; th++)
				{
					evenData_thread[th].fill(evenZero);
				}

				const RawImage<float> doseSlice = doseWeights.getConstSliceRef(f);

				#pragma omp parallel for num_threads(num_threads)
				for (int p = 0; p < pc; p++)
				{
					if (!partVisible[p][f]) continue;

					const int th = omp_get_thread_num();
					const ParticleIndex part_id = particles[t][p];
					const int og = partOg[p];

					d4Matrix projCut;
					BufferedImage<fComplex> observation(sh, s);

					TomoExtraction::extractFrameAt3D_Fourier(
						tomogram.stack, f, s, 1.0, tomogram, partTraj[p][f],
						observation, projCut, 1, true);

					CTF ctf = tomogram.getCtf(f, partPos[p]);

					BufferedImage<fComplex> prediction = Prediction::predictModulated(
						part_id, particleSet, projCut, s,
						ctf, tomogram.centre, tomogram.optics.pixelSize,
						aberrationsCache, referenceMap.image_FS,
						Prediction::OwnHalf, Prediction::Unmodulated,
						&doseSlice, Prediction::CtfScaled, &xRanges(0, f));

					observation(0,0) = fComplex(0.f, 0.f);
					prediction(0,0) = fComplex(0.f, 0.f);

					BufferedImage<EvenData>& even_out = evenData_thread[th];
					const double prdScale = static_cast<double>(signScale) * ctf.scale;

					for (int y = 0; y < s; y++)
					{
						const double y_ang = pix2ang * (y < s/2 ? y : y - s);
						const int xMax = xRanges(y, f);

						for (int x = 0; x < xMax; x++)
						{
							const double x_ang = pix2ang * x;

							double gamma = ctf.getLowOrderGamma(x_ang, y_ang);
							if (aberrationsCache.hasSymmetrical)
							{
								gamma += aberrationsCache.symmetrical[og](x, y);
							}

							const double cg = cos(gamma);
							const double sg = sin(gamma);

							fComplex zobs = observation(x, y);
							const fComplex zprd = prdScale * prediction(x, y);

							if (aberrationsCache.hasAntisymmetrical)
							{
								const fComplex r = aberrationsCache.phaseShift[og](x, y);
								const fComplex z = zobs;
								zobs.real = z.real * r.real + z.imag * r.imag;
								zobs.imag = z.imag * r.real - z.real * r.imag;
							}

							const double zz = zobs.real * zprd.real + zobs.imag * zprd.imag;
							const double nr = zprd.norm();
							const double wg = freqWeights(x, y, f);

							EvenData& ed = even_out(x, y);
							ed.Axx += wg * nr * sg * sg;
							ed.Axy += wg * nr * cg * sg;
							ed.Ayy += wg * nr * cg * cg;
							ed.bx  -= wg * zz * sg;
							ed.by  -= wg * zz * cg;
						}
					}
				}

				for (int th = 0; th < num_threads; th++)
				{
					dstEven.getSliceRef(f) += evenData_thread[th];
				}
			}

			relion_tomo::checkPendingSelfCheckError();

			if (optMode == 2 && f0 <= f1)
			{
				BufferedImage<EvenData> refEven(sh, s);
				BufferedImage<OddData> refOdd(sh, s);
				refEven.fill(evenZero);
				refOdd.fill(oddZero);
				for (int p = 0; p < pc; p++)
				{
					AberrationFit::considerParticle(
						particles[t][p], tomogram, referenceMap, particleSet,
						aberrationsCache, true,
						freqWeights, doseWeights, xRanges,
						f0, f0, refEven, refOdd);
				}
				double maxDiff = 0.0;
				double maxRef = 0.0;
				for (int y = 0; y < s; y++)
				for (int x = 0; x < sh; x++)
				{
					const EvenData& g = dstEven(x, y, f0);
					const EvenData& r = refEven(x, y);
					const double gv[5] = {g.Axx, g.Axy, g.Ayy, g.bx, g.by};
					const double rv[5] = {r.Axx, r.Axy, r.Ayy, r.bx, r.by};
					for (int k = 0; k < 5; k++)
					{
						if (!std::isfinite(gv[k]) || !std::isfinite(rv[k]))
						{
							REPORT_ERROR_STR("CtfRefinementProgram::refineDefocus live self-check non-finite EvenData at ("
								<< x << "," << y << "," << f0 << ")");
						}
						const double d = std::abs(gv[k] - rv[k]);
						const double a = std::abs(rv[k]);
						if (d > maxDiff) maxDiff = d;
						if (a > maxRef) maxRef = a;
					}
				}
				const double tol = 1e-10 * std::max(1.0, maxRef);
				if (!(maxDiff <= tol))
				{
					REPORT_ERROR_STR("CtfRefinementProgram::refineDefocus live self-check failed on frame " << f0
						<< ": maxDiff=" << maxDiff << ", tol=" << tol);
				}
			}
		}
		else
		{
			BufferedImage<OddData> oddData(sh,s,fc);
			oddData.fill(oddZero);

			for (int f = f0; f <= f1; f++)
			{
				if (showProgress)
				{
					Log::updateProgress(f);
				}

				std::vector<BufferedImage<EvenData>> evenData_thread(num_threads);
				std::vector<BufferedImage<OddData>> oddData_thread(num_threads);

				for (int th = 0; th < num_threads; th++)
				{
					evenData_thread[th] = BufferedImage<EvenData>(sh,s);
					evenData_thread[th].fill(evenZero);

					oddData_thread[th] = BufferedImage<OddData>(sh,s);
					oddData_thread[th].fill(oddZero);
				}

				#pragma omp parallel for num_threads(num_threads)
				for (int p = 0; p < pc; p++)
				{
					const int th = omp_get_thread_num();

					AberrationFit::considerParticle(
						particles[t][p], tomogram, referenceMap, particleSet,
						aberrationsCache, true, freqWeights, doseWeights, xRanges,
						f, f,
						evenData_thread[th], oddData_thread[th]);
				}

				for (int th = 0; th < num_threads; th++)
				{
					dstEven.getSliceRef(f) += evenData_thread[th];
					oddData.getSliceRef(f) += oddData_thread[th];
				}
			}
		}

		if (showProgress)
		{
			Log::endProgress();
		}
	};

	bool done_on_gpu = false;
#ifdef _CUDA_ENABLED
	if (gpuCtx != nullptr && gpuCtx->isTomogramReady())
	{
		if (verbosity > 0)
		{
			Log::print("Accumulating defocus evidence on GPU");
		}
		done_on_gpu = gpuCtx->accumulateDefocus(
				tomogram, particleSet, particles[t],
				f0, f1, num_threads, evenData, verbosity > 0);
		if (done_on_gpu && relion_tomo::ctfRefineGpuMode() == 2 &&
		    selfCheckDone != nullptr && !(*selfCheckDone))
		{
			BufferedImage<EvenData> cpuEvenData(sh, s, fc);
			cpuEvenData.fill(evenZero);
			accumulateDefocusCpu(cpuEvenData, false);
			double max_rel = 0.0;
			verifyEvenDataParity(evenData, cpuEvenData, 1e-4, "CtfRefinementProgram::refineDefocus", max_rel);
			if (verbosity > 0)
			{
				std::cout << " + relion_tomo_refine_ctf GPU/CPU self-check PASSED (refineDefocus, max_rel_err="
				          << max_rel << ")" << std::endl;
			}
			*selfCheckDone = true;
		}
	}
#else
	(void)gpuCtx;
	(void)selfCheckDone;
#endif

	if (!done_on_gpu)
	{
		accumulateDefocusCpu(evenData, verbosity > 0);
	}

	if (verbosity > 0)
	{
		Log::print("Fitting");
	}

	const BufferedImage<double> dataTerm = evaluateDefocusRange(
			evenData, tomogram.optics.pixelSize, tomogram.centralCTFs,
			minDelta, maxDelta, deltaSteps, k_min_px);

	if (diag)
	{
		dataTerm.write(outDir + tomogram.name + "_dataTerm.mrc");
	}


	std::vector<d3Vector> astigmatism(fc);

	if (do_regularise_defocus)
	{
		int best_di = deltaSteps / 2;
		double minCost = std::numeric_limits<double>::max();

		for (int di = 0; di < deltaSteps; di++)
		{
			double dataTermSum = 0.0;

			for (int f = 0; f < fc; f++)
			{
				dataTermSum += dataTerm(f,di);
			}

			if (dataTermSum < minCost)
			{
				minCost = dataTermSum;
				best_di = di;
			}
		}

		const double deltaStep = (maxDelta - minDelta) / (double) (deltaSteps - 1);
		const double bestDeltaZ = minDelta + best_di * deltaStep;

		if (verbosity > 0)
		{
			Log::print("Refining astigmatic defocus");
		}

		EvenSolution solution = AberrationFit::solveEven(evenData);

		astigmatism = findMultiAstigmatism(
			solution, tomogram.centralCTFs, bestDeltaZ, tomogram.optics.pixelSize,
			lambda_reg, k_min_px, num_threads);
	}
	else
	{
		#pragma omp parallel for num_threads(num_threads) if(optMode > 0)
		for (int f = f0; f <= f1; f++)
		{
			int best_di = deltaSteps / 2;
			double minCost = std::numeric_limits<double>::max();

			for (int di = 0; di < deltaSteps; di++)
			{
				if (dataTerm(f,di) < minCost)
				{
					minCost = dataTerm(f,di);
					best_di = di;
				}
			}

			const double deltaStep = (maxDelta - minDelta) / (double) (deltaSteps - 1);
			const double bestDeltaZ = minDelta + best_di * deltaStep;

			RawImage<EvenData> evenDataSlice = evenData.getSliceRef(f);
			EvenSolution solutionSlice = AberrationFit::solveEven(evenDataSlice);

			astigmatism[f] = findAstigmatism(
				solutionSlice, tomogram.centralCTFs[f], bestDeltaZ,
				tomogram.optics.pixelSize,
				0.02, k_min_px);
		}
	}

	MetaDataTable tempTable;

	for (int f = 0; f < fc; f++)
	{
		CTF ctf = tomogram.centralCTFs[f];

		if (f >= f0 && f <= f1)
		{
			ctf.DeltafU = astigmatism[f][0];
			ctf.DeltafV = astigmatism[f][1];
			ctf.azimuthal_angle = astigmatism[f][2];
		}

		tempTable.addObject();
		tempTable.setValue(EMDL_CTF_DEFOCUSU, ctf.DeltafU, f);
		tempTable.setValue(EMDL_CTF_DEFOCUSV, ctf.DeltafV, f);
		tempTable.setValue(EMDL_CTF_DEFOCUS_ANGLE, ctf.azimuthal_angle, f);

		// Also store the new defoci in the tomogram set, so they can be
		// used for consecutive fits on the same node.
		// Note: this does not work when a run has been resumed.

		tomogramSet.setCtf(t, f, ctf);
		tomogram.centralCTFs[f] = ctf;
	}

	tempTable.write(getDefocusTempFilenameRoot(tomogram.name) + ".star");

	writeDefocusEps(tempTable, tomogram.name);

	if (verbosity > 0)
	{
		Log::endSection();
	}
}

void CtfRefinementProgram::updateScale(
		int t,
		Tomogram& tomogram,
		const AberrationsCache& aberrationsCache,
		const BufferedImage<float>& freqWeights,
		const BufferedImage<float>& doseWeights,
		int verbosity,
		relion_tomo::TomoCtfRefineGpuContext* gpuCtx,
		bool* selfCheckDone)
{
	const int s = boxSize;
	const int sh = s/2 + 1;
	const int fc = tomogram.frameCount;
	const int pc = particles[t].size();

	const int f0 = std::max(0, min_frame);
	const int f1 = (max_frame >= 0) ? std::min(max_frame, fc - 1) : (fc - 1);
	if (f0 >= fc || f0 > f1)
	{
		REPORT_ERROR_STR("CtfRefinementProgram::updateScale: invalid frame range ["
			<< min_frame << ", " << max_frame << "] for tomogram " << tomogram.name
			<< " with " << fc << " frames.");
	}

	if (only_do_unfinished && scaleAlreadyDone(tomogram.name))
	{
		return;
	}

	if (verbosity > 0)
	{
		Log::beginSection("Refining scale");
	}

	std::vector<double> sum_prdObs_f(fc, 0.0);
	std::vector<double> sum_prdSqr_f(fc, 0.0);

	auto accumulateScaleCpu = [&](std::vector<double>& dst_prdObs, std::vector<double>& dst_prdSqr, bool showProgress)
	{
		if (showProgress)
		{
			Log::beginProgress("Accumulating scale evidence", pc);
		}

		for (int p = 0; p < pc; p++)
		{
			if (showProgress)
			{
				Log::updateProgress(p);
			}

			const ParticleIndex part_id = particles[t][p];

			const std::vector<d3Vector> traj = particleSet.getTrajectoryInPixels(
						part_id, fc, tomogram.centre, tomogram.optics.pixelSize);
			
			const std::vector<bool> isVisible = tomogram.determineVisiblity(traj, s/2.0);

			#pragma omp parallel for num_threads(num_threads)
			for (int f = f0; f <= f1; f++)
			{
				if (!isVisible[f]) continue;
				
				d4Matrix projCut;

				BufferedImage<tComplex<float>> observation(sh,s);

				TomoExtraction::extractFrameAt3D_Fourier(
					tomogram.stack, f, s, 1.0, tomogram, traj[f],
					observation, projCut, 1, true);

				CTF ctf = tomogram.getCtf(f, particleSet.getPosition(part_id, tomogram.centre, true));

				const RawImage<float> doseSlice = doseWeights.getConstSliceRef(f);

				BufferedImage<fComplex> prediction = Prediction::predictModulated(
					part_id, particleSet, tomogram.projectionMatrices[f], s,
					ctf, tomogram.centre, tomogram.optics.pixelSize, aberrationsCache,
					referenceMap.image_FS,
					Prediction::OwnHalf,
					Prediction::AmplitudeModulated,
					&doseSlice,
					Prediction::CtfUnscaled);

				if (!relion_tomo::stockBugCompat())
				{
					for (int y = 0; y < s;  y++)
					for (int x = 0; x < sh; x++)
					{
						const double xx = x;
						const double yy = y < s/2? y : y - s;
						const double r = sqrt(xx*xx + yy*yy);

						const fComplex obs = -observation(x,y);
						const fComplex prd =  prediction(x,y);

						const int ri = (int) r;

						if (ri < sh)
						{
							const float fw = freqWeights(x,y,f);
							dst_prdObs[f] += fw * (prd.real * obs.real + prd.imag * obs.imag);
							dst_prdSqr[f] += fw * (prd.real * prd.real + prd.imag * prd.imag);
						}
					}
				}
				else
				{
					for (int y = 0; y < sh; y++)
					for (int x = 0; x < s;  x++)
					{
						const double xx = x;
						const double yy = y < s/2? y : y - s;
						const double r = sqrt(xx*xx + yy*yy);

						const fComplex obs = -observation(x,y);
						const fComplex prd =  prediction(x,y);

						const int ri = (int) r;

						if (ri < sh)
						{
							dst_prdObs[f] += freqWeights(x,y) * (prd.real * obs.real + prd.imag * obs.imag);
							dst_prdSqr[f] += freqWeights(x,y) * (prd.real * prd.real + prd.imag * prd.imag);
						}
					}
				}

			} // all frames

		} // all particles

		if (showProgress)
		{
			Log::endProgress();
		}
	};

	bool done_on_gpu = false;
#ifdef _CUDA_ENABLED
	if (gpuCtx != nullptr && gpuCtx->isTomogramReady())
	{
		if (verbosity > 0)
		{
			Log::print("Accumulating scale evidence on GPU");
		}
		done_on_gpu = gpuCtx->accumulateScale(
				tomogram, particleSet, particles[t],
				f0, f1, num_threads, sum_prdObs_f, sum_prdSqr_f, verbosity > 0);
		if (done_on_gpu && relion_tomo::ctfRefineGpuMode() == 2 &&
		    selfCheckDone != nullptr && !(*selfCheckDone))
		{
			std::vector<double> cpu_prdObs(fc, 0.0);
			std::vector<double> cpu_prdSqr(fc, 0.0);
			accumulateScaleCpu(cpu_prdObs, cpu_prdSqr, false);
			double rel_obs = 0.0, rel_sqr = 0.0;
			verifyVectorParity(sum_prdObs_f, cpu_prdObs, 1e-4, "CtfRefinementProgram::updateScale(sum_prdObs)", rel_obs);
			verifyVectorParity(sum_prdSqr_f, cpu_prdSqr, 1e-4, "CtfRefinementProgram::updateScale(sum_prdSqr)", rel_sqr);
			if (verbosity > 0)
			{
				std::cout << " + relion_tomo_refine_ctf GPU/CPU self-check PASSED (updateScale, max_rel_err="
				          << std::max(rel_obs, rel_sqr) << ")" << std::endl;
			}
			*selfCheckDone = true;
		}
	}
#else
	(void)gpuCtx;
	(void)selfCheckDone;
#endif

	if (!done_on_gpu)
	{
		accumulateScaleCpu(sum_prdObs_f, sum_prdSqr_f, verbosity > 0);
	}


	std::vector<double> per_frame_scale(fc);

	for (int f = f0; f <= f1; f++)
	{
		per_frame_scale[f] = sum_prdObs_f[f] / sum_prdSqr_f[f];
	}

	if (diag)
	{
		std::ofstream scaleFile(outDir + tomogram.name + "_raw_scale.dat");

		for (int f = f0; f <= f1; f++)
		{
			scaleFile << f << ' ' << per_frame_scale[f] << '\n';
		}

		scaleFile.flush();
	}

	if (do_fit_Lambert_globally)
	{
		MetaDataTable tempFile;

		for (int f = 0; f < fc; f++)
		{
			tempFile.addObject();
			tempFile.setValue(EMDL_TOMO_TEMP_PRED_TIMES_OBS, sum_prdObs_f[f], f);
			tempFile.setValue(EMDL_TOMO_TEMP_PRED_SQUARED, sum_prdSqr_f[f], f);
		}

		const std::string tempFilename = getScaleTempFilenameRoot(tomogram.name) + ".star";
		tempFile.write(tempFilename);
	}
	else if (do_fit_Lambert_per_tomo)
	{
		double max_scale = 0.0;
		int max_scale_f = 0;

		for (int f = f0; f <= f1; f++)
		{
			if (per_frame_scale[f] > max_scale)
			{
				max_scale = per_frame_scale[f];
				max_scale_f = f;
			}
		}

		d3Vector max_scale_view;

		for (int i = 0; i < 3; i++)
		{
			max_scale_view[i] = tomogram.projectionMatrices[max_scale_f](2,i);
		}

		LambertFit blf(
			tomogram.projectionMatrices,
			sum_prdObs_f,
			sum_prdSqr_f);

		std::vector<double> initial {
			2.0 * max_scale,
			0.5,
			atan2(max_scale_view.dot(blf.tilt_p), max_scale_view.dot(blf.tilt_q))};

		std::vector<double> opt = NelderMead::optimize(initial, blf, 0.01, 0.0001, 10000);


		MetaDataTable tempGlobalTable, tempPerFrameTable;

		for (int f = 0; f < fc; f++)
		{
			CTF ctf = tomogram.centralCTFs[f];

			if (f >= f0 && f <= f1)
			{
				ctf.scale = blf.getScale(f, opt);
			}

			tempPerFrameTable.addObject();
			tempPerFrameTable.setValue(EMDL_CTF_SCALEFACTOR, ctf.scale, f);

			tomogramSet.setCtf(t, f, ctf);
			tomogram.centralCTFs[f] = ctf;
		}

		const double rel_thickness = -log(opt[1]);
		d3Vector ice_normal = sin(opt[2]) * blf.tilt_p + cos(opt[2]) * blf.tilt_q;
		ice_normal.normalize();

		tempGlobalTable.addObject();

		tempGlobalTable.setValue(EMDL_TOMO_RELATIVE_LUMINANCE, opt[0], 0);
		tempGlobalTable.setValue(EMDL_TOMO_RELATIVE_ICE_THICKNESS, rel_thickness, 0);
		tempGlobalTable.setValue(EMDL_TOMO_ICE_NORMAL_X, ice_normal.x, 0);
		tempGlobalTable.setValue(EMDL_TOMO_ICE_NORMAL_Y, ice_normal.y, 0);
		tempGlobalTable.setValue(EMDL_TOMO_ICE_NORMAL_Z, ice_normal.z, 0);

		{
			const std::string tempFilename = getScaleTempFilenameRoot(tomogram.name) + ".star";
			std::ofstream ofs(tempFilename);

			if (!ofs)
			{
				REPORT_ERROR("TomogramSet::write: unable to write to "+tempFilename);
			}

			tempGlobalTable.write(ofs);
			tempPerFrameTable.write(ofs);
		}

		// Also store the new scale in the tomogram set, so it can be
		// used for consecutive fits on the same MPI node.
		// Note: this does not work when a run has been resumed.

		tomogramSet.globalTable.setValue(EMDL_TOMO_RELATIVE_LUMINANCE, opt[0], t);
		tomogramSet.globalTable.setValue(EMDL_TOMO_RELATIVE_ICE_THICKNESS, rel_thickness, t);
		tomogramSet.globalTable.setValue(EMDL_TOMO_ICE_NORMAL_X, ice_normal.x, t);
		tomogramSet.globalTable.setValue(EMDL_TOMO_ICE_NORMAL_Y, ice_normal.y, t);
		tomogramSet.globalTable.setValue(EMDL_TOMO_ICE_NORMAL_Z, ice_normal.z, t);


		if (diag)
		{
			std::ofstream scaleFile(outDir + tomogram.name + "_fitted_scale.dat");

			for (int f = f0; f <= f1; f++)
			{
				const double est = blf.getScale(f, opt);

				scaleFile << f << ' ' << est << '\n';
			}

			scaleFile.flush();
		}
	}
	else // !do_fit_Lambert_per_tomo && !do_fit_Lambert_globally
	{
		MetaDataTable tempPerFrameTable;

		for (int f = 0; f < fc; f++)
		{
			CTF ctf = tomogram.centralCTFs[f];

			if (f >= f0 && f <= f1)
			{
				ctf.scale = per_frame_scale[f];
			}

			tempPerFrameTable.addObject();
			tempPerFrameTable.setValue(EMDL_CTF_SCALEFACTOR, ctf.scale, f);

			// Also store the new scale in the tomogram set, so it can be
			// used for consecutive fits on the same MPI node.
			// Note: this does not work when a run has been resumed.

			tomogramSet.setCtf(t, f, ctf);
			tomogram.centralCTFs[f] = ctf;
		}

		tempPerFrameTable.write(getScaleTempFilenameRoot(tomogram.name) + ".star");
	}

	if (verbosity > 0)
	{
		Log::endSection();
	}
}

void CtfRefinementProgram::updateAberrations(
		int t,
		const Tomogram& tomogram,
		const AberrationsCache& aberrationsCache,
		const BufferedImage<float>& freqWeights,
		const BufferedImage<float>& doseWeights,
		const BufferedImage<int>& xRanges,
		int verbosity,
		relion_tomo::TomoCtfRefineGpuContext* gpuCtx,
		bool* selfCheckDone)
{
	const int s = boxSize;
	const int sh = s/2 + 1;
	const int fc = tomogram.frameCount;
	const int pc = particles[t].size();
	const int gc = particleSet.numberOfOpticsGroups();

	const int f0 = std::max(0, min_frame);
	const int f1 = (max_frame >= 0) ? std::min(max_frame, fc - 1) : (fc - 1);
	if (f0 >= fc || f0 > f1)
	{
		REPORT_ERROR_STR("CtfRefinementProgram::updateAberrations: invalid frame range ["
			<< min_frame << ", " << max_frame << "] for tomogram " << tomogram.name
			<< " with " << fc << " frames.");
	}


	if (only_do_unfinished && aberrationsAlreadyDone(tomogram.name, gc))
	{
		return;
	}

	if (verbosity > 0)
	{
		Log::beginSection("Updating aberrations");
	}


	std::vector<BufferedImage<EvenData>> evenData_perGroup(gc);
	std::vector<BufferedImage<OddData>>  oddData_perGroup(gc);

	EvenData evenZero({0.0, 0.0, 0.0, 0.0, 0.0});
	OddData oddZero({0.0, dComplex(0.0, 0.0)});

	for (int g = 0; g < gc; g++)
	{
		evenData_perGroup[g] = BufferedImage<EvenData>(sh,s);
		evenData_perGroup[g].fill(evenZero);

		oddData_perGroup[g] = BufferedImage<OddData>(sh,s);
		oddData_perGroup[g].fill(oddZero);
	}

	auto accumulateAberrationsCpu = [&](
			std::vector<BufferedImage<EvenData>>& dstEven,
			std::vector<BufferedImage<OddData>>& dstOdd,
			bool showProgress)
	{
		std::vector<std::vector<BufferedImage<EvenData>>> evenData_perGroup_perThread(gc);
		std::vector<std::vector<BufferedImage<OddData>>> oddData_perGroup_perThread(gc);

		for (int g = 0; g < gc; g++)
		{
			evenData_perGroup_perThread[g] = std::vector<BufferedImage<EvenData>>(num_threads);
			oddData_perGroup_perThread[g]  = std::vector<BufferedImage<OddData>>(num_threads);

			for (int th = 0; th < num_threads; th++)
			{
				evenData_perGroup_perThread[g][th] = BufferedImage<EvenData>(sh,s);
				evenData_perGroup_perThread[g][th].fill(evenZero);

				oddData_perGroup_perThread[g][th] = BufferedImage<OddData>(sh,s);
				oddData_perGroup_perThread[g][th].fill(oddZero);
			}
		}

		if (showProgress)
		{
			Log::beginProgress("Accumulating aberrations evidence", pc/num_threads);
		}

		#pragma omp parallel for num_threads(num_threads)
		for (int p = 0; p < pc; p++)
		{
			const int th = omp_get_thread_num();

			if (th == 0 && showProgress)
			{
				Log::updateProgress(p);
			}

			const int g = particleSet.getOpticsGroup(particles[t][p]);

			AberrationFit::considerParticle(
				particles[t][p], tomogram, referenceMap, particleSet,
				aberrationsCache, true, freqWeights, doseWeights, xRanges,
				f0, f1,
				evenData_perGroup_perThread[g][th],
				oddData_perGroup_perThread[g][th]);
		}

		if (showProgress)
		{
			Log::endProgress();
		}

		for (int g = 0; g < gc; g++)
		{
			for (int th = 0; th < num_threads; th++)
			{
				dstEven[g] += evenData_perGroup_perThread[g][th];
				dstOdd[g]  += oddData_perGroup_perThread[g][th];
			}
		}
	};

	bool done_on_gpu = false;
#ifdef _CUDA_ENABLED
	if (gpuCtx != nullptr && gpuCtx->isTomogramReady())
	{
		if (verbosity > 0)
		{
			Log::print("Accumulating aberrations evidence on GPU");
		}
		done_on_gpu = gpuCtx->accumulateAberrations(
				tomogram, particleSet, particles[t],
				f0, f1, num_threads, evenData_perGroup, oddData_perGroup, verbosity > 0);
		if (done_on_gpu && relion_tomo::ctfRefineGpuMode() == 2 &&
		    selfCheckDone != nullptr && !(*selfCheckDone))
		{
			std::vector<BufferedImage<EvenData>> cpuEven(gc);
			std::vector<BufferedImage<OddData>> cpuOdd(gc);
			for (int g = 0; g < gc; g++)
			{
				cpuEven[g] = BufferedImage<EvenData>(sh, s);
				cpuEven[g].fill(evenZero);
				cpuOdd[g] = BufferedImage<OddData>(sh, s);
				cpuOdd[g].fill(oddZero);
			}
			accumulateAberrationsCpu(cpuEven, cpuOdd, false);

			double max_rel = 0.0;
			for (int g = 0; g < gc; g++)
			{
				double rel_e = 0.0, rel_o = 0.0;
				verifyEvenDataParity(evenData_perGroup[g], cpuEven[g], 1e-4, "CtfRefinementProgram::updateAberrations(EvenData)", rel_e);
				verifyOddDataParity(oddData_perGroup[g], cpuOdd[g], 1e-4, "CtfRefinementProgram::updateAberrations(OddData)", rel_o);
				max_rel = std::max(max_rel, std::max(rel_e, rel_o));
			}
			if (verbosity > 0)
			{
				std::cout << " + relion_tomo_refine_ctf GPU/CPU self-check PASSED (updateAberrations, max_rel_err="
				          << max_rel << ")" << std::endl;
			}
			*selfCheckDone = true;
		}
	}
#else
	(void)gpuCtx;
	(void)selfCheckDone;
#endif

	if (!done_on_gpu)
	{
		accumulateAberrationsCpu(evenData_perGroup, oddData_perGroup, verbosity > 0);
	}

	for (int g = 0; g < gc; g++)
	{
		EvenData::write(
			evenData_perGroup[g],
			getEvenAberrationsTempFilename(tomogram.name, g));

		OddData::write(
			oddData_perGroup[g],
			getOddAberrationsTempFilename(tomogram.name, g));
	}

	if (verbosity > 0)
	{
		Log::endSection();
	}
}



void CtfRefinementProgram::collectDefocus()
{
	const int tc = tomogramSet.size();

	for (int t = 0; t < tc; t++)
	{
		Tomogram tomogram = tomogramSet.loadTomogram(t, false);

		const std::string tempFilename = getDefocusTempFilenameRoot(tomogram.name) + ".star";

		if (!ZIO::fileExists(tempFilename)) continue;

		MetaDataTable tempTable;
		tempTable.read(tempFilename);

		const int fc = tomogram.frameCount;

		for (int f = 0; f < fc; f++)
		{
			CTF& ctf = tomogram.centralCTFs[f];

			ctf.DeltafU = tempTable.getDouble(EMDL_CTF_DEFOCUSU, f);
			ctf.DeltafV = tempTable.getDouble(EMDL_CTF_DEFOCUSV, f);
			ctf.azimuthal_angle = tempTable.getDouble(EMDL_CTF_DEFOCUS_ANGLE, f);

			ctf.initialise();

			tomogramSet.setCtf(t, f, ctf);
		}
	}
}

void CtfRefinementProgram::fitGlobalScale()
{
	std::vector<int> tomoIndices = ParticleSet::enumerateNonEmpty(particles);
	const int tc = tomoIndices.size();

	std::vector<std::vector<double>> all_sum_prdObs(tc), all_sum_prdSqr(tc);
	std::vector<std::vector<d4Matrix>> all_proj_matrices(tc);
	std::vector<double> all_fract_doses(tc);

	std::vector<bool> tomo_good(tc, false);


	for (int t = 0; t < tc; t++)
	{
		Tomogram tomogram = tomogramSet.loadTomogram(tomoIndices[t], false);

		const std::string tempFilename = getScaleTempFilenameRoot(tomogram.name) + ".star";
		MetaDataTable tempFile;

		if (!ZIO::fileExists(tempFilename))
		{
			Log::warn("Temporary file "+tempFilename+" not found.");
			continue;
		}

		tempFile.read(tempFilename);

		const int fc = tomogram.frameCount;

		if (tempFile.numberOfObjects() != fc)
		{
			REPORT_ERROR("CtfRefinementProgram::fitGlobalScale: temporary file "+tempFilename+" is corrupted.");
		}

		all_sum_prdObs[t] = std::vector<double>(fc);
		all_sum_prdSqr[t] = std::vector<double>(fc);

		for (int f = 0; f < fc; f++)
		{
			all_sum_prdObs[t][f] = tempFile.getDouble(EMDL_TOMO_TEMP_PRED_TIMES_OBS, f);
			all_sum_prdSqr[t][f] = tempFile.getDouble(EMDL_TOMO_TEMP_PRED_SQUARED, f);
		}

		all_proj_matrices[t] = tomogram.projectionMatrices;
		all_fract_doses[t] = tomogram.getFrameDose();

		tomo_good[t] = true;
	}

	std::vector<double> initial(2*tc + 1);

	double avg_max_scale = 0.0;
	double nonempty_tomos = 0.0;

	for (int t = 0; t < tc; t++)
	{
		const int fc = all_sum_prdObs[t].size();

		if (fc > 0)
		{
			std::vector<double> per_frame_scale(fc);

			for (int f = 0; f < fc; f++)
			{
				per_frame_scale[f] = all_sum_prdObs[t][f] / all_sum_prdSqr[t][f];
			}

			double max_scale = 0.0;
			int max_scale_f = 0;

			for (int f = 0; f < fc; f++)
			{
				if (per_frame_scale[f] > max_scale)
				{
					max_scale = per_frame_scale[f];
					max_scale_f = f;
				}
			}

			d3Vector max_scale_view;

			for (int i = 0; i < 3; i++)
			{
				max_scale_view[i] = all_proj_matrices[t][max_scale_f](2,i);
			}

			d3Matrix w2t = TiltGeometry::worldToTiltSpace(all_proj_matrices[t]);

			d3Vector tilt_p = d3Vector(w2t(0,0), w2t(0,1), w2t(0,2));
			d3Vector tilt_q = d3Vector(w2t(1,0), w2t(1,1), w2t(1,2));

			initial[2*t + 1] = 0.5;
			initial[2*t + 2] = atan2(max_scale_view.dot(tilt_p), max_scale_view.dot(tilt_q));

			avg_max_scale += max_scale;
			nonempty_tomos += 1.0;
		}
		else
		{
			initial[2*t + 1] = 0.5;
			initial[2*t + 2] = 0.0;
		}
	}

	avg_max_scale /= nonempty_tomos;

	initial[0] = 2.0 * avg_max_scale;

	MultiLambertFit mlf(
			all_proj_matrices, all_sum_prdObs,
			all_sum_prdSqr,
			all_fract_doses);

	std::vector<double> opt = LBFGS::optimize(initial, mlf, 0, 1000, 1e-5, 1e-4);


	for (int t = 0; t < tc; t++)
	{
		if (!tomo_good[t]) continue;

		const int tt = tomoIndices[t];

		Tomogram tomogram = tomogramSet.loadTomogram(tt, false);

		const int fc = tomogram.frameCount;

		const double lum    = opt[0];
		const double kappa  = opt[2*t + 1];
		const double phi    = opt[2*t + 2];

		const bool failed = kappa <= 0.0;

		if (failed)
		{
			Log::warn("Scale estimation for "+tomogram.name+" has failed.");
		}
		else
		{
			for (int f = 0; f < fc; f++)
			{
				const double est = mlf.getScale(t, f, opt);

				CTF ctf = tomogram.centralCTFs[f];

				ctf.scale = est;

				tomogramSet.setCtf(tt, f, ctf);
				tomogram.centralCTFs[f] = ctf;

				const double rel_thickness = -log(kappa);
				d3Vector ice_normal = sin(phi) * mlf.tilt_p[t] + cos(phi) * mlf.tilt_q[t];
				ice_normal.normalize();

				tomogramSet.globalTable.setValue(EMDL_TOMO_RELATIVE_LUMINANCE, lum, tt);
				tomogramSet.globalTable.setValue(EMDL_TOMO_RELATIVE_ICE_THICKNESS, rel_thickness, tt);
				tomogramSet.globalTable.setValue(EMDL_TOMO_ICE_NORMAL_X, ice_normal.x, tt);
				tomogramSet.globalTable.setValue(EMDL_TOMO_ICE_NORMAL_Y, ice_normal.y, tt);
				tomogramSet.globalTable.setValue(EMDL_TOMO_ICE_NORMAL_Z, ice_normal.z, tt);
			}

			writeScaleEps(tomogramSet.tomogramTables[tt], tomogram.name);
		}
	}
}

void CtfRefinementProgram::collectScale()
{
	const int tc = tomogramSet.size();

	for (int t = 0; t < tc; t++)
	{
		Tomogram tomogram = tomogramSet.loadTomogram(t, false);
		std::string tempFilename = getScaleTempFilenameRoot(tomogram.name) + ".star";

		if (!ZIO::fileExists(tempFilename))
		{
			continue;
		}

		std::ifstream ifs(tempFilename);

		if (!ifs)
		{
			REPORT_ERROR_STR("CtfRefinementProgram::collectScale: Unable to read " << tempFilename);
		}

		const int fc = tomogram.frameCount;

		if (do_fit_Lambert_per_tomo)
		{
			std::vector<MetaDataTable> bothTables = MetaDataTable::readAll(ifs, 2);

			MetaDataTable& tempGlobalTable = bothTables[0];
			MetaDataTable& tempPerFrameTable = bothTables[1];

			tomogramSet.globalTable.setValue(EMDL_TOMO_RELATIVE_LUMINANCE,
				   tempGlobalTable.getDouble(EMDL_TOMO_RELATIVE_LUMINANCE, 0), t);

			tomogramSet.globalTable.setValue(EMDL_TOMO_RELATIVE_ICE_THICKNESS,
				   tempGlobalTable.getDouble(EMDL_TOMO_RELATIVE_ICE_THICKNESS, 0), t);

			tomogramSet.globalTable.setValue(EMDL_TOMO_ICE_NORMAL_X,
				   tempGlobalTable.getDouble(EMDL_TOMO_ICE_NORMAL_X, 0), t);

			tomogramSet.globalTable.setValue(EMDL_TOMO_ICE_NORMAL_Y,
				   tempGlobalTable.getDouble(EMDL_TOMO_ICE_NORMAL_Y, 0), t);

			tomogramSet.globalTable.setValue(EMDL_TOMO_ICE_NORMAL_Z,
				   tempGlobalTable.getDouble(EMDL_TOMO_ICE_NORMAL_Z, 0), t);


			for (int f = 0; f < fc; f++)
			{
				CTF& ctf = tomogram.centralCTFs[f];
				ctf.scale = tempPerFrameTable.getDouble(EMDL_CTF_SCALEFACTOR, f);
				ctf.initialise();

				tomogramSet.setCtf(t, f, ctf);
			}
		}
		else
		{
			MetaDataTable tempPerFrameTable;
			tempPerFrameTable.read(getScaleTempFilenameRoot(tomogram.name) + ".star");

			for (int f = 0; f < fc; f++)
			{
				CTF& ctf = tomogram.centralCTFs[f];
				ctf.scale = tempPerFrameTable.getDouble(EMDL_CTF_SCALEFACTOR, f);
				ctf.initialise();

				tomogramSet.setCtf(t, f, ctf);
			}
		}

		writeScaleEps(tomogramSet.tomogramTables[t], tomogram.name);
	}
}

void CtfRefinementProgram::fitAberrations(int k_min_px)
{
	const int s  = boxSize;
	const int sh = s/2 + 1;
	const int gc = particleSet.numberOfOpticsGroups();
	const int tc = tomogramSet.size();

	Tomogram tomogram0 = tomogramSet.loadTomogram(0, false);
	const double pixelSize = tomogram0.optics.pixelSize;

	for (int g = 0; g < gc; g++)
	{
		if (do_even_aberrations)
		{
			EvenData evenZero({0.0, 0.0, 0.0, 0.0, 0.0});
			BufferedImage<EvenData> even_data_sum(sh,s);
			even_data_sum.fill(evenZero);

			for (int t = 0; t < tc; t++)
			{
				const std::string fn = getEvenAberrationsTempFilename(tomogramSet.getTomogramName(t), g);

				if (ZIO::fileExists(fn + "_by.mrc"))
				{
					BufferedImage<EvenData> even = EvenData::read(fn);
					even_data_sum += even;
				}
			}

			for (int yy = 0; yy < s;  yy++)
			for (int xx = 0; xx < sh; xx++)
			{
				const double x = xx;
				const double y = yy < s/2? yy : yy - s;
				const double r = sqrt(x*x + y*y);

				if (r < k_min_px)
				{
					even_data_sum(xx,yy) *= 0.0;
				}
			}

			std::vector<double> initialEven(Zernike::numberOfEvenCoeffs(n_even), 0.0);

			std::vector<double> evenCoeffs = AberrationFit::solveAndFitEven(
				even_data_sum, n_even, initialEven,
				pixelSize, outDir + "group_" + ZIO::itoa(g+1) + "_", true);

			if (particleSet.optTable.containsLabel(EMDL_IMAGE_EVEN_ZERNIKE_COEFFS))
			{
				const std::vector<double> evenCoeffs0 = particleSet.optTable.getDoubleVector(
					EMDL_IMAGE_EVEN_ZERNIKE_COEFFS, g);

				for (int i = 0; i < evenCoeffs.size(); i++)
				{
					if (i < evenCoeffs0.size())
					{
						evenCoeffs[i] += evenCoeffs0[i];
					}
				}
			}

			particleSet.optTable.setValue(
				EMDL_IMAGE_EVEN_ZERNIKE_COEFFS, evenCoeffs, g);
		}

		if (do_odd_aberrations)
		{
			OddData oddZero({0.0, dComplex(0.0, 0.0)});
			BufferedImage<OddData> odd_data_sum(sh,s);
			odd_data_sum.fill(oddZero);

			for (int t = 0; t < tc; t++)
			{
				const std::string fn = getOddAberrationsTempFilename(tomogramSet.getTomogramName(t), g);

				if (ZIO::fileExists(fn + "_b_real.mrc"))
				{
					BufferedImage<OddData> odd = OddData::read(fn);
					odd_data_sum += odd;
				}
			}

			for (int yy = 0; yy < s;  yy++)
			for (int xx = 0; xx < sh; xx++)
			{
				const double x = xx;
				const double y = yy < s/2? yy : yy - s;
				const double r = sqrt(x*x + y*y);

				if (r < k_min_px)
				{
					odd_data_sum(xx,yy) *= 0.0;
				}
			}

			std::vector<double> initialOdd(Zernike::numberOfOddCoeffs(n_odd), 0.0);

			std::vector<double> oddCoeffs = AberrationFit::solveAndFitOdd(
				odd_data_sum, n_odd, initialOdd,
				pixelSize, outDir + "group_" + ZIO::itoa(g+1) + "_", true);

			if (particleSet.optTable.containsLabel(EMDL_IMAGE_ODD_ZERNIKE_COEFFS))
			{
				const std::vector<double> oddCoeffs0 = particleSet.optTable.getDoubleVector(
					EMDL_IMAGE_ODD_ZERNIKE_COEFFS, g);

				for (int i = 0; i < oddCoeffs.size(); i++)
				{
					if (i < oddCoeffs0.size())
					{
						oddCoeffs[i] += oddCoeffs0[i];
					}
				}
			}

			particleSet.optTable.setValue(
				EMDL_IMAGE_ODD_ZERNIKE_COEFFS, oddCoeffs, g);
		}
	}
}



BufferedImage<double> CtfRefinementProgram::evaluateDefocusRange(
		const BufferedImage<EvenData>& evenData,
		double pixelSize,
		const std::vector<CTF>& ctfs,
		double minDefocus,
		double maxDefocus,
		int steps,
		double k_min_px)
{
	const int s  = evenData.ydim;
	const int sh = evenData.xdim;
	const int fc = evenData.zdim;

	const double as = s * pixelSize;
	const double eps = 1e-30;
	const double deltaStep = (maxDefocus - minDefocus) / (double) (steps - 1);

	const double k_min_sq = k_min_px * k_min_px;


	BufferedImage<double> out(fc,steps);

	const int optMode = relion_tomo::cpuOptMode();

	auto computeStock = [&](BufferedImage<double>& dst)
	{
		for (int f = 0; f < fc; f++)
		{
			CTF ctfz = ctfs[f];

			for (int di = 0; di < steps; di++)
			{
				const double deltaZ = minDefocus + di * deltaStep;

				ctfz.DeltafU = ctfs[f].DeltafU + deltaZ;
				ctfz.DeltafV = ctfs[f].DeltafV + deltaZ;

				ctfz.initialise();

				double cost = 0.0;

				for (int y = 0; y < s;  y++)
				for (int x = 0; x < sh; x++)
				{
					const double xx = x;
					const double yy = y < s/2? y : y - s;
					const double r2 = xx * xx + yy * yy;

					if (r2 < s*s/4 && r2 >= k_min_sq)
					{
						EvenData d = evenData(x,y,f);

						d2Vector b(d.bx, d.by);
						d2Matrix A(d.Axx, d.Axy, d.Axy, d.Ayy);

						const double det = A(0,0) * A(1,1) - A(0,1) * A(1,0);

						if (std::abs(det) > eps)
						{
							d2Matrix Ai = A;
							Ai.invert();

							const d2Vector opt = Ai * b;

							const double gamma_0 = ctfs[f].getLowOrderGamma(xx/as, yy/as);
							const double gamma_z = ctfz.getLowOrderGamma(xx/as, yy/as);
							const double delta = gamma_z - gamma_0;

							const d2Vector dx = d2Vector(cos(delta), sin(delta)) - opt;

							cost += dx.dot(A * dx);
						}
					}
				}

				dst(f,di) = cost / (s*s);
			}
		}
	};

	if (optMode == 0)
	{
		computeStock(out);
		return out;
	}

	const double as2 = as * as;
	const double inv_s2 = 1.0 / (double)(s * s);
	const int r2_lim = s * s / 4;

	#pragma omp parallel for num_threads(num_threads)
	for (int f = 0; f < fc; f++)
	{
		CTF ctf0 = ctfs[f];
		ctf0.initialise();
		const double K1 = ctf0.getK1();
		bool hasMag = false;
		RFLOAT m00 = 1.0, m01 = 0.0, m10 = 0.0, m11 = 1.0;
		ctf0.getMagMatrixCoeffs(hasMag, m00, m01, m10, m11);

		std::vector<double> costs(steps, 0.0);

		for (int y = 0; y < s; y++)
		{
			const double yy = y < s/2 ? y : y - s;
			const double yy2 = yy * yy;

			for (int x = 0; x < sh; x++)
			{
				const double xx = x;
				const double r2 = xx * xx + yy2;

				if (r2 < r2_lim && r2 >= k_min_sq)
				{
					const EvenData d = evenData(x, y, f);
					const double Axx = d.Axx;
					const double Axy = d.Axy;
					const double Ayy = d.Ayy;
					const double det = Axx * Ayy - Axy * Axy;

					if (std::abs(det) > eps)
					{
						const double invDet = 1.0 / det;
						const double optx = ( Ayy * d.bx - Axy * d.by) * invDet;
						const double opty = (-Axy * d.bx + Axx * d.by) * invDet;

						double u2;
						if (hasMag)
						{
							const double X = xx / as;
							const double Y = yy / as;
							const double XX = m00 * X + m01 * Y;
							const double YY = m10 * X + m11 * Y;
							u2 = XX * XX + YY * YY;
						}
						else
						{
							u2 = r2 / as2;
						}

						const double coeff = -K1 * u2;
						for (int di = 0; di < steps; di++)
						{
							const double deltaZ = minDefocus + di * deltaStep;
							const double delta = coeff * deltaZ;
							const double dx0 = cos(delta) - optx;
							const double dx1 = sin(delta) - opty;
							costs[di] += dx0 * (Axx * dx0 + Axy * dx1) + dx1 * (Axy * dx0 + Ayy * dx1);
						}
					}
				}
			}
		}

		for (int di = 0; di < steps; di++)
		{
			out(f, di) = costs[di] * inv_s2;
		}
	}

	if (optMode == 2)
	{
		BufferedImage<double> ref(fc, steps);
		computeStock(ref);

		double maxAbsDiff = 0.0;
		double maxRelDiff = 0.0;
		for (int di = 0; di < steps; di++)
		for (int f = 0; f < fc; f++)
		{
			if (!std::isfinite(out(f, di)) || !std::isfinite(ref(f, di)))
			{
				REPORT_ERROR_STR("CtfRefinementProgram::evaluateDefocusRange live self-check non-finite value at f="
					<< f << ", di=" << di);
			}
			const double diff = std::abs(out(f, di) - ref(f, di));
			const double denom = std::max(1.0, std::abs(ref(f, di)));
			if (diff > maxAbsDiff) maxAbsDiff = diff;
			if (diff / denom > maxRelDiff) maxRelDiff = diff / denom;
		}
		if (!(maxRelDiff <= 1e-9))
		{
			REPORT_ERROR_STR("CtfRefinementProgram::evaluateDefocusRange live self-check failed: maxAbsDiff="
				<< maxAbsDiff << ", maxRelDiff=" << maxRelDiff);
		}
	}

	return out;
}

gravis::d3Vector CtfRefinementProgram::findAstigmatism(
		const EvenSolution& solution,
		const CTF& referenceCtf,
		double initialDeltaZ,
		double pixelSize,
		double initialStep,
		double k_min_px)
{
	const int s = solution.optimum.ydim;
	const int sh = solution.optimum.xdim;
	const double K1 = PI * referenceCtf.lambda;

	BufferedImage<double> astigBasis(sh,s,3);

	const double as = s * pixelSize;

	for (int yi = 0; yi < s;  yi++)
	for (int xi = 0; xi < sh; xi++)
	{
		const double xf = xi;
		const double yf = (yi < s/2)? yi : yi - s;

		const double r2 = xf * xf + yf * yf;

		if (r2 > k_min_px * k_min_px)
		{
			const double xx = xf / as;
			const double yy = yf / as;

			astigBasis(xi,yi,0) = xx * xx + yy * yy;
			astigBasis(xi,yi,1) = xx * xx - yy * yy;
			astigBasis(xi,yi,2) = 2.0 * xx * yy;
		}
		else
		{
			astigBasis(xi,yi,0) = 0.0;
			astigBasis(xi,yi,1) = 0.0;
			astigBasis(xi,yi,2) = 0.0;
		}
	}

	ZernikeHelper::AnisoBasisOptimisation problem(
				solution.optimum, solution.weight, astigBasis, false);

	std::vector<double> nmOpt = NelderMead::optimize(
		{-initialDeltaZ * K1, 0.0, 0.0},
		problem, initialStep, 0.000001, 2000, 1.0, 2.0, 0.5, 0.5, false);

	const double dz = nmOpt[0];
	const double a1 = nmOpt[1];
	const double a2 = nmOpt[2];

	d2Matrix A_delta((dz+a1)/ K1,      a2 / K1,
						 a2 / K1,  (dz-a1)/ K1);

	d2Matrix A_ref(referenceCtf.getAxx(), referenceCtf.getAxy(),
				   referenceCtf.getAxy(), referenceCtf.getAyy());

	d2Matrix A_total = A_ref + A_delta;

	RFLOAT defocusU, defocusV, angleDeg;
	MagnificationHelper::matrixToPolar(
			A_total, defocusU, defocusV, angleDeg);

	return d3Vector(-defocusU, -defocusV, angleDeg);
}

std::vector<d3Vector> CtfRefinementProgram::findMultiAstigmatism(
		const EvenSolution& solution,
		const std::vector<CTF>& referenceCtfs,
		double initialDeltaZ,
		double pixelSize,
		double lambda_reg,
		double k_min_px,
		int num_threads)
{
	const int s  = solution.optimum.ydim;
	const int sh = solution.optimum.xdim;
	const int fc = solution.optimum.zdim;

	BufferedImage<double> astigBasis(sh,s,3);

	const double as = s * pixelSize;

	for (int yi = 0; yi < s;  yi++)
	for (int xi = 0; xi < sh; xi++)
	{
		const double xf = xi;
		const double yf = (yi < s/2)? yi : yi - s;

		const double r2 = xf * xf + yf * yf;

		if (r2 > k_min_px * k_min_px)
		{
			const double xx = xf / as;
			const double yy = yf / as;

			astigBasis(xi,yi,0) = xx * xx + yy * yy;
			astigBasis(xi,yi,1) = xx * xx - yy * yy;
			astigBasis(xi,yi,2) = 2.0 * xx * yy;
		}
		else
		{
			astigBasis(xi,yi,0) = 0.0;
			astigBasis(xi,yi,1) = 0.0;
			astigBasis(xi,yi,2) = 0.0;
		}
	}

	ZernikeHelper::MultiAnisoBasisOptimisation problem(
			solution.optimum, solution.weight, astigBasis, lambda_reg, false, num_threads);

	std::vector<double> initial(3 * fc + 3, 0.0);

	for (int f = 0; f < fc+1; f++)
	{
		initial[3*f] = -initialDeltaZ * PI * referenceCtfs[0].lambda;
	}

	std::vector<double> nmOpt = LBFGS::optimize(initial, problem, false, 300, 1e-7, 1e-6);

	std::vector<d3Vector> out(fc);

	for (int f = 0; f < fc; f++)
	{
		const double dz = nmOpt[3*f + 3];
		const double a1 = nmOpt[3*f + 4];
		const double a2 = nmOpt[3*f + 5];

		const double K1 = PI * referenceCtfs[f].lambda;

		d2Matrix A_delta((dz+a1)/ K1,      a2 / K1,
							 a2 / K1,  (dz-a1)/ K1);

		d2Matrix A_ref(referenceCtfs[f].getAxx(), referenceCtfs[f].getAxy(),
					   referenceCtfs[f].getAxy(), referenceCtfs[f].getAyy());

		d2Matrix A_total = A_ref + A_delta;

		RFLOAT defocusU, defocusV, angleDeg;

		MagnificationHelper::matrixToPolar(
				A_total, defocusU, defocusV, angleDeg);

		out[f] = d3Vector(-defocusU, -defocusV, angleDeg);
	}

	return out;
}



std::string CtfRefinementProgram::getDefocusTempFilenameRoot(const std::string &tomogram_name)
{
	return outDir + "temp/defocus/" + tomogram_name;
}

std::string CtfRefinementProgram::getScaleTempFilenameRoot(const std::string& tomogram_name)
{
	return outDir + "temp/scale/" + tomogram_name;
}

std::string CtfRefinementProgram::getEvenAberrationsTempFilename(
		const std::string& tomogram_name, int opticsGroup)
{
	return outDir + "temp/aberrations/" + tomogram_name
			+ "_group_" + ZIO::itoa(opticsGroup) + "_even";
}

std::string CtfRefinementProgram::getOddAberrationsTempFilename(
		const std::string& tomogram_name, int opticsGroup)
{
	return outDir + "temp/aberrations/" + tomogram_name
			+ "_group_" + ZIO::itoa(opticsGroup) + "_odd";
}


bool CtfRefinementProgram::defocusAlreadyDone(const std::string &tomogram_name)
{
	return !do_refine_defocus || ZIO::fileExists(getDefocusTempFilenameRoot(tomogram_name) + ".star");
}

bool CtfRefinementProgram::scaleAlreadyDone(const std::string &tomogram_name)
{
	return !do_refine_scale || ZIO::fileExists(getScaleTempFilenameRoot(tomogram_name) + ".star");
}

bool CtfRefinementProgram::aberrationsAlreadyDone(
		const std::string &tomogram_name, int group_count)
{
	return
		(!do_even_aberrations ||
			ZIO::fileExists(getEvenAberrationsTempFilename(
					tomogram_name, group_count-1) + "_by.mrc") ) &&
		(!do_odd_aberrations  ||
			ZIO::fileExists(getOddAberrationsTempFilename(
								tomogram_name, group_count-1) + "_b_imag.mrc") );
}

void CtfRefinementProgram::writeDefocusEps(const MetaDataTable& table, const std::string& tomo_name)
{
	const std::string root_name = getDefocusTempFilenameRoot(tomo_name);

	CPlot2D plot2D(tomo_name + " Defocus");

	plot2D.SetXAxisSize(600);
	plot2D.SetYAxisSize(600);
	plot2D.SetDrawLegend(true);
	plot2D.SetFlipY(true);

	const int fc = table.numberOfObjects();

	for (int dim = 0; dim < 2; dim++)
	{
		CDataSet dataSet;

		dataSet.SetDrawMarker(false);
		dataSet.SetDrawLine(true);
		dataSet.SetLineWidth(1.0);
		dataSet.SetMarkerSize(10);
		dataSet.SetDatasetColor(0.1, 0.1, 0.1);

		for (int f = 0; f < fc; f++)
		{
			double delta_Z = 0.0;

			if (dim == 0)
			{
				table.getValue(EMDL_CTF_DEFOCUSU, delta_Z, f);
			}
			else
			{
				table.getValue(EMDL_CTF_DEFOCUSV, delta_Z, f);
			}

			dataSet.AddDataPoint(CDataPoint(f, delta_Z));
		}

		plot2D.AddDataSet(dataSet);
	}

	plot2D.SetXAxisTitle("frame");
	plot2D.SetYAxisTitle("defocus U & V");
	plot2D.OutputPostScriptPlot(root_name + ".eps");


	std::ofstream defocusFile(root_name + ".dat");

	for (int f = 0; f < fc; f++)
	{
		defocusFile << f << ' ' << table.getDouble(EMDL_CTF_DEFOCUSU, f) << '\n';
	}

	defocusFile << '\n';

	for (int f = 0; f < fc; f++)
	{
		defocusFile << f << ' ' << table.getDouble(EMDL_CTF_DEFOCUSV, f) << '\n';
	}

	defocusFile.flush();
}

void CtfRefinementProgram::writeScaleEps(
		const MetaDataTable& table,
		const std::string& tomo_name)
{
	const std::string root_name = getScaleTempFilenameRoot(tomo_name);

	CPlot2D plot2D(tomo_name + " Contrast Scale");

	plot2D.SetXAxisSize(600);
	plot2D.SetYAxisSize(600);
	plot2D.SetDrawLegend(true);
	plot2D.SetFlipY(false);

	const int fc = table.numberOfObjects();

	CDataSet dataSet;

	dataSet.SetDrawMarker(false);
	dataSet.SetDrawLine(true);
	dataSet.SetLineWidth(1.0);
	dataSet.SetMarkerSize(10);
	dataSet.SetDatasetColor(0.1, 0.1, 0.1);

	for (int f = 0; f < fc; f++)
	{
		dataSet.AddDataPoint(CDataPoint(f, table.getDouble(EMDL_CTF_SCALEFACTOR, f)));
	}

	plot2D.AddDataSet(dataSet);

	plot2D.SetXAxisTitle("frame");
	plot2D.SetYAxisTitle("scale");
	plot2D.OutputPostScriptPlot(root_name + ".eps");


	std::ofstream scaleFile(root_name + ".dat");

	for (int f = 0; f < fc; f++)
	{
		scaleFile << f << ' ' << table.getDouble(EMDL_CTF_SCALEFACTOR, f) << '\n';
	}

	scaleFile.flush();
}

void CtfRefinementProgram::mergeLogFiles()
{
	const int tc = tomogramSet.size();

	std::vector<FileName> fn_eps(0);

	for (int t = 0; t < tc; t++)
	{
		const std::string tomo_name = tomogramSet.getTomogramName(t);

		const std::string fn_defocus = getDefocusTempFilenameRoot(tomo_name) + ".eps";

		if (do_refine_defocus && ZIO::fileExists(fn_defocus))
		{
			fn_eps.push_back(fn_defocus);
		}

		const std::string fn_scale = getScaleTempFilenameRoot(tomo_name) + ".eps";

		if (do_refine_scale && ZIO::fileExists(fn_scale))
		{
			fn_eps.push_back(fn_scale);
		}
	}

	if (fn_eps.size() > 0)
	{
		joinMultipleEPSIntoSinglePDF(outDir + "logfile.pdf", fn_eps);
	}
}

void CtfRefinementProgram::abortIfNeeded()
{
	if (run_from_GUI && pipeline_control_check_abort_job())
	{
		if (run_from_MPI)
		{
			MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
			exit(RELION_EXIT_ABORTED);
		}
		else
		{
			exit(RELION_EXIT_ABORTED);
		}
	}
}



LambertFit::LambertFit(
	const std::vector<d4Matrix> &projections,
	const std::vector<double> &sum_prdObs,
	const std::vector<double> &sum_prdSqr)
:
  projections(projections),
  sum_prdObs(sum_prdObs),
  sum_prdSqr(sum_prdSqr)
{
	const int fc = projections.size();
	view_dir = std::vector<d3Vector>(fc);

	for (int f = 0; f < fc; f++)
	{
		for (int i = 0; i < 3; i++)
		{
			view_dir[f][i] = projections[f](2,i);
		}

		view_dir[f].normalize();
	}

	d3Matrix w2t = TiltGeometry::worldToTiltSpace(projections);

	tilt_p = d3Vector(w2t(0,0), w2t(0,1), w2t(0,2));
	tilt_q = d3Vector(w2t(1,0), w2t(1,1), w2t(1,2));
}

double LambertFit::f(const std::vector<double> &x, void *tempStorage) const
{
	const double a      = x[0];
	const double kappa  = x[1];
	const double phi    = x[2];

	d3Vector n = cos(phi) * tilt_q + sin(phi) * tilt_p;
	n.normalize();

	const int fc = projections.size();

	double out = 0.0;

	for (int f = 0; f < fc; f++)
	{
		const double cos_f = n.dot(view_dir[f]);
		const double est = a * pow(kappa, 1.0 / std::abs(cos_f));
		const double d = sum_prdSqr[f] * est - sum_prdObs[f];

		out += d * d;
	}

	return out;
}

double LambertFit::gradAndValue(const std::vector<double> &x, std::vector<double> &gradDest) const
{
	const double a      = x[0];
	const double kappa  = x[1];
	const double phi    = x[2];

	d3Vector n = cos(phi) * tilt_q + sin(phi) * tilt_p;
	n.normalize();

	const int fc = projections.size();

	double out = 0.0;

	for (int i = 0; i < 3; i++)
	{
		gradDest[i] = 0.0;
	}

	for (int f = 0; f < fc; f++)
	{
		const double cos_f = n.dot(view_dir[f]);
		const double est = a * pow(kappa, 1.0 / std::abs(cos_f));
		const double d = sum_prdSqr[f] * est - sum_prdObs[f];

		out += d * d;

		const double dout_dd = 2.0 * d;
		const double dd_dest = sum_prdSqr[f];
		const double dest_da = pow(kappa, 1.0 / std::abs(cos_f));
		const double dest_dkappa = a * pow(kappa, 1.0 / std::abs(cos_f)) / (kappa * cos_f);
		const d3Vector dn_dphi = cos(phi) * tilt_p - sin(phi) * tilt_q;
		const double dcosf_dphi = view_dir[f].dot(dn_dphi);
		const double dest_dphi = a * pow(kappa, 1.0 / std::abs(cos_f)) * log(kappa) * dcosf_dphi / (-cos_f * cos_f);

		gradDest[0] += dout_dd * dd_dest * dest_da;
		gradDest[1] += dout_dd * dd_dest * dest_dkappa;
		gradDest[2] += dout_dd * dd_dest * dest_dphi;
	}

	return out;
}

double LambertFit::getScale(int f, const std::vector<double> &x)
{
	const double a      = x[0];
	const double kappa  = x[1];
	const double phi    = x[2];

	d3Vector n = cos(phi) * tilt_q + sin(phi) * tilt_p;
	n.normalize();

	const double cos_f = n.dot(view_dir[f]);

	return a * pow(kappa, 1.0 / std::abs(cos_f));
}


MultiLambertFit::MultiLambertFit(
	const std::vector<std::vector<d4Matrix>>& projections,
	const std::vector<std::vector<double>>& sum_prdObs,
	const std::vector<std::vector<double>>& sum_prdSqr,
	const std::vector<double>& fractional_dose)
:
  projections(projections),
  sum_prdObs(sum_prdObs),
  sum_prdSqr(sum_prdSqr),
  fractional_dose(fractional_dose)
{
	const int tc = projections.size();

	view_dir = std::vector<std::vector<d3Vector>>(tc);
	tilt_p = std::vector<d3Vector>(tc);
	tilt_q = std::vector<d3Vector>(tc);

	for (int t = 0; t < tc; t++)
	{
		const int fc = projections[t].size();

		if (fc == 0) continue;

		view_dir[t].resize(fc);

		for (int f = 0; f < fc; f++)
		{
			for (int i = 0; i < 3; i++)
			{
				view_dir[t][f][i] = projections[t][f](2,i);
			}

			view_dir[t][f].normalize();
		}

		d3Matrix w2t = TiltGeometry::worldToTiltSpace(projections[t]);

		tilt_p[t] = d3Vector(w2t(0,0), w2t(0,1), w2t(0,2));
		tilt_q[t] = d3Vector(w2t(1,0), w2t(1,1), w2t(1,2));
	}
}

double MultiLambertFit::gradAndValue(const std::vector<double> &x, std::vector<double> &gradDest) const
{
	// @TODO: add fractional dose!

	const double a0 = x[0];
	const int tc = projections.size();

	const double kappa_min = 1e-3;

	double out = 0.0;

	for (int i = 0; i < 2*tc + 1; i++)
	{
		gradDest[i] = 0.0;
	}

	const bool stockCompat = relion_tomo::stockBugCompat();

	for (int t = 0; t < tc; t++)
	{
		const bool kappa_clamped = (x[2*t + 1] <= kappa_min);
		const double kappa  = kappa_clamped ? kappa_min : x[2*t + 1];
		const double phi    = x[2*t + 2];

		d3Vector n = cos(phi) * tilt_q[t] + sin(phi) * tilt_p[t];
		n.normalize();

		const double a = a0 * fractional_dose[t];

		const int fc = projections[t].size();

		for (int f = 0; f < fc; f++)
		{
			const double cos_f = n.dot(view_dir[t][f]);
			const double abs_cos_f = std::abs(cos_f);
			const double pow_k = pow(kappa, 1.0 / abs_cos_f);
			const double est = a * pow_k;
			const double d = sum_prdSqr[t][f] * est - sum_prdObs[t][f];

			out += d * d;

			const double dout_dd = 2.0 * d;
			const double dd_dest = sum_prdSqr[t][f];
			const d3Vector dn_dphi = cos(phi) * tilt_p[t] - sin(phi) * tilt_q[t];
			const double dcosf_dphi = view_dir[t][f].dot(dn_dphi);

			if (!stockCompat)
			{
				const double dest_da = fractional_dose[t] * pow_k;
				const double dest_dkappa = a * pow_k / (kappa * abs_cos_f);
				const double dest_dphi = a * pow_k * log(kappa) * dcosf_dphi / (-cos_f * abs_cos_f);

				gradDest[0] += dout_dd * dd_dest * dest_da;
				if (!kappa_clamped)
				{
					gradDest[2*t + 1] += dout_dd * dd_dest * dest_dkappa;
				}
				gradDest[2*t + 2] += dout_dd * dd_dest * dest_dphi;
			}
			else
			{
				const double dest_da = pow_k;
				const double dest_dkappa = a * pow_k / (kappa * cos_f);
				const double dest_dphi = a * pow_k * log(kappa) * dcosf_dphi / (-cos_f * cos_f);

				gradDest[0] += dout_dd * dd_dest * dest_da;
				gradDest[2*t + 1] += dout_dd * dd_dest * dest_dkappa;
				gradDest[2*t + 2] += dout_dd * dd_dest * dest_dphi;
			}
		}
	}

	return out;
}

double MultiLambertFit::getScale(int t, int f, const std::vector<double> &x)
{
	const double a = x[0] * fractional_dose[t];

	const double kappa  = x[2*t + 1];
	const double phi    = x[2*t + 2];

	d3Vector n = cos(phi) * tilt_q[t] + sin(phi) * tilt_p[t];
	n.normalize();

	const double cos_f = n.dot(view_dir[t][f]);

	return a * pow(kappa, 1.0 / std::abs(cos_f));
}

void MultiLambertFit::report(int iteration, double cost, const std::vector<double> &x) const
{
	std::cout.precision(16);

	std::cout << iteration << ": " << cost << std::endl;
}
