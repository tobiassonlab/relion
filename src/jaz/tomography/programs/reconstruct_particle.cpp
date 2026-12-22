#include "reconstruct_particle.h"
#include <src/jaz/tomography/projection/projection.h>
#include <src/jaz/tomography/projection/Fourier_backprojection.h>
#include <src/jaz/tomography/reconstruction.h>
#include <src/jaz/image/centering.h>
#include <src/jaz/image/padding.h>
#include <src/jaz/image/power_spectrum.h>
#include <src/jaz/image/symmetry.h>
#include <src/jaz/tomography/tomolist.h>
#include <src/jaz/tomography/tomo_ctf_helper.h>
#include <src/jaz/tomography/tomogram.h>
#include <src/jaz/tomography/tomogram_set.h>
#include <src/jaz/tomography/particle_set.h>
#include <src/jaz/optics/damage.h>
#include <src/jaz/optics/aberrations_cache.h>
#include <src/jaz/util/zio.h>
#include <src/jaz/util/log.h>
#include <src/jaz/tomography/tomo_neon_opt.h>
#include <src/jaz/cuda/tomo_gpu_common.h>
#ifdef _CUDA_ENABLED
#include <src/jaz/cuda/tomo_reconstruct_particle_gpu.h>
#endif
#include <src/fftw.h>
#include <src/time.h>
#include <mpi.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace gravis;

namespace
{

#ifdef _CUDA_ENABLED
void verifyComplexParity(
		const BufferedImage<dComplex>& gpuImg,
		const BufferedImage<dComplex>& cpuImg,
		double tol,
		const char* label,
		double& out_rel_err)
{
	const size_t n = static_cast<size_t>(gpuImg.xdim) * static_cast<size_t>(gpuImg.ydim) * static_cast<size_t>(gpuImg.zdim);
	double max_diff = 0.0;
	double max_ref = 0.0;
	for (size_t i = 0; i < n; i++)
	{
		const dComplex& g = gpuImg.data[i];
		const dComplex& c = cpuImg.data[i];
		if (!std::isfinite(g.real) || !std::isfinite(g.imag) ||
		    !std::isfinite(c.real) || !std::isfinite(c.imag))
		{
			REPORT_ERROR_STR(label << ": non-finite value detected in GPU/CPU self-check at index " << i);
		}
		const double dr = std::abs(g.real - c.real);
		const double di = std::abs(g.imag - c.imag);
		const double d = (dr > di) ? dr : di;
		const double rr = std::abs(c.real);
		const double ri = std::abs(c.imag);
		const double r = (rr > ri) ? rr : ri;
		if (d > max_diff) max_diff = d;
		if (r > max_ref) max_ref = r;
	}
	const double denom = std::max(1.0e-12, max_ref);
	const double rel_err = max_diff / denom;
	out_rel_err = rel_err;
	if (!std::isfinite(rel_err) || !(rel_err <= tol))
	{
		REPORT_ERROR_STR(label << ": GPU/CPU self-check FAILED (max_rel_err=" << rel_err
				<< ", max_diff=" << max_diff << ", max_ref=" << max_ref << ", tol=" << tol << ")");
	}
}

void verifyRealParity(
		const BufferedImage<double>& gpuImg,
		const BufferedImage<double>& cpuImg,
		double tol,
		const char* label,
		double& out_rel_err)
{
	const size_t n = static_cast<size_t>(gpuImg.xdim) * static_cast<size_t>(gpuImg.ydim) * static_cast<size_t>(gpuImg.zdim);
	double max_diff = 0.0;
	double max_ref = 0.0;
	for (size_t i = 0; i < n; i++)
	{
		const double g = gpuImg.data[i];
		const double c = cpuImg.data[i];
		if (!std::isfinite(g) || !std::isfinite(c))
		{
			REPORT_ERROR_STR(label << ": non-finite value detected in GPU/CPU self-check at index " << i);
		}
		const double d = std::abs(g - c);
		const double r = std::abs(c);
		if (d > max_diff) max_diff = d;
		if (r > max_ref) max_ref = r;
	}
	const double denom = std::max(1.0e-12, max_ref);
	const double rel_err = max_diff / denom;
	out_rel_err = rel_err;
	if (!std::isfinite(rel_err) || !(rel_err <= tol))
	{
		REPORT_ERROR_STR(label << ": GPU/CPU self-check FAILED (max_rel_err=" << rel_err
				<< ", max_diff=" << max_diff << ", max_ref=" << max_ref << ", tol=" << tol << ")");
	}
}
#endif // _CUDA_ENABLED

inline bool tomoAsyncBackupEnabled()
{
	static const bool enabled = (relion_tomo::parseToggleEnv("RELION_TOMO_ASYNC_BACKUP", 1) != 0);
	return enabled;
}

size_t queryHostMemAvailableBytes()
{
	std::ifstream ifs("/proc/meminfo");
	if (!ifs.is_open()) return 0;
	std::string line;
	while (std::getline(ifs, line))
	{
		if (line.rfind("MemAvailable:", 0) == 0)
		{
			std::istringstream iss(line.substr(13));
			size_t kb = 0;
			if (iss >> kb)
			{
				return kb * 1024ULL;
			}
			break;
		}
	}
	return 0;
}

void writeBackupCheckpoint(
		const std::string& tmpOutRoot,
		int tt,
		int ttPrev,
		int halfmax,
		int s,
		int sh,
		const std::vector<BufferedImage<dComplex>>& dataBuf,
		const std::vector<BufferedImage<double>>& ctfBuf)
{
	const std::string tmpOutRootTT = tmpOutRoot + ZIO::itoa(tt);

	auto writeAtomicMrc = [](const BufferedImage<double>& img, const std::string& finalPath)
	{
		// Keep .mrc extension on temp path so RELION Image::write writes MRC format,
		// while ensuring the temp filename never matches *_data_half{halfmax-1}.mrc.
		const size_t dot = finalPath.find_last_of('.');
		const std::string tmpPath = (dot != std::string::npos)
				? (finalPath.substr(0, dot) + ".tmp" + finalPath.substr(dot))
				: (finalPath + ".tmp.mrc");
		img.write(tmpPath);
		if (std::rename(tmpPath.c_str(), finalPath.c_str()) != 0)
		{
			const int err = errno;
			std::remove(tmpPath.c_str());
			REPORT_ERROR_STR("reconstruct_particle: failed to atomically rename backup '"
					<< tmpPath << "' to '" << finalPath << "' (errno=" << err << ")");
		}
	};

	// Write all CTF weight files FIRST so _data_half{halfmax-1}.mrc commits LAST
	// (matching --only_do_unfinished completion check).
	for (int half = 0; half < halfmax; half++)
	{
		writeAtomicMrc(ctfBuf[half], tmpOutRootTT + "_ctf_half" + ZIO::itoa(half) + ".mrc");
	}

	BufferedImage<double> tmpDataImg(sh, s, s * 2);
	for (int half = 0; half < halfmax; half++)
	{
		for (int z = 0; z < s;  z++)
		for (int y = 0; y < s;  y++)
		for (int x = 0; x < sh; x++)
		{
			const fComplex pv = dataBuf[half](x, y, z);
			tmpDataImg(x, y, z) = pv.real;
			tmpDataImg(x, y, z + s) = pv.imag;
		}
		writeAtomicMrc(tmpDataImg, tmpOutRootTT + "_data_half" + ZIO::itoa(half) + ".mrc");
	}

	// Remove previous tomogram's checkpoint files using std::remove (no shell fork)
	if (ttPrev > -1)
	{
		const std::string prevRoot = tmpOutRoot + ZIO::itoa(ttPrev);
		for (int half = 0; half < halfmax; half++)
		{
			std::remove((prevRoot + "_ctf_half" + ZIO::itoa(half) + ".mrc").c_str());
			std::remove((prevRoot + "_data_half" + ZIO::itoa(half) + ".mrc").c_str());
		}
	}
}

} // anonymous namespace


ReconstructParticleProgram::ReconstructParticleProgram()
: run_from_MPI(false), do_gpu(false), gpu_device_id(-1)
{

}

ReconstructParticleProgram::~ReconstructParticleProgram()
{
	joinPendingBackup(false);
}

void ReconstructParticleProgram::joinPendingBackup(bool rethrow)
{
	if (backup_thread_.joinable())
	{
		backup_thread_.join();
	}
	if (backup_exception_)
	{
		std::exception_ptr err = backup_exception_;
		backup_exception_ = nullptr;
		if (rethrow)
		{
			std::rethrow_exception(err);
		}
	}
}

void ReconstructParticleProgram::readParameters(int argc, char *argv[])
{
	readBasicParameters(argc, argv);

	outDir = ZIO::prepareTomoOutputDirectory(outDir, argc, argv);

	ZIO::makeDir(outDir + "temp");
	tmpOutRoot = outDir + "temp/sum_";

	run_from_GUI = is_under_pipeline_control();
}

void ReconstructParticleProgram::readBasicParameters(int argc, char *argv[])
{
	IOParser parser;

	parser.setCommandLine(argc, argv);

	optimisationSet.read(
		parser,
		true,           // optimisation set
		true,   true,   // particles
		true,   true,   // tomograms
		true,   false,  // trajectories
		false,  false,  // manifolds
		false,  false); // reference

	int gen_section = parser.addSection("Reconstruction options");

	boxSize = textToInteger(parser.getOption("--b", "Box size"));
	cropSize = textToInteger(parser.getOption("--crop", "Size of (additionally output) cropped image", "-1"));

	do_whiten = parser.checkOption("--whiten", "Whiten the noise by flattening the power spectrum");
    do_ctf = !parser.checkOption("--no_ctf", "Do not apply CTFs");

	binning = textToDouble(parser.getOption("--bin", "Binning factor", "1"));
	taper = textToDouble(parser.getOption("--taper", "Taper against the sphere by this number of pixels (only if cropping)", "10"));
	SNR = textToDouble(parser.getOption("--SNR", "Assumed signal-to-noise ratio (negative means use a heuristic)", "-1"));
	symmName = parser.getOption("--sym", "Symmetry group", "C1");

	nr_helical_asu = textToInteger(parser.getOption("--nr_helical_asu", "Number of helical asymmetrical units", "1"));
	helical_rise = textToFloat(parser.getOption("--helical_rise", "Helical rise (in Angstroms)", "0."));
	helical_twist = textToFloat(parser.getOption("--helical_twist", "Helical twist (in degrees, + for right-handedness)", "0."));

	max_mem_GB = textToInteger(parser.getOption("--mem", "Max. amount of memory (in GB) to use for accumulation (--j_out will be reduced)", "-1"));

	only_do_unfinished = parser.checkOption("--only_do_unfinished", "Only process undone subtomograms");
	no_backup = parser.checkOption("--no_backup", "Do not make backups (makes it impossible to use --only_do_unfinished)");

	do_circle_crop = !parser.checkOption("--no_circle_crop", "Do not crop 2D images to a circle prior to insertion");

	num_threads = textToInteger(parser.getOption("--j", "Number of OMP threads", "6"));
	inner_threads = textToInteger(parser.getOption("--j_in", "Number of inner threads (slower, needs less memory)", "3"));
	outer_threads = textToInteger(parser.getOption("--j_out", "Number of outer threads (faster, needs more memory)", "2"));

	no_reconstruction = parser.checkOption("--no_recon", "Do not reconstruct the volume, only backproject (for benchmarking purposes)");
	freqCutoffFract = textToDouble(parser.getOption("--cutoff_fract", "Ignore shells for which the dose weight falls below this value", "0.01"));

	do_gpu = parser.checkOption("--gpu", "Use available GPU resources for exact-FP64 backprojection and reconstruction (optional device ids: \"\", \"0\", \"0:1\")");
	gpu_ids = parser.getOption("--gpu", "Device ids for GPU acceleration (e.g. \"\", \"0\", \"0:1\")", "default");
	if (gpu_ids == "default" || gpu_ids.rfind("--", 0) == 0)
	{
		gpu_ids.clear();
	}

	outDir = parser.getOption("--o", "Output directory");

	Log::readParams(parser);

	if (parser.checkForErrors())
	{
		REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
	}

	relionInitCpuThreading(num_threads);
}

bool ReconstructParticleProgram::initGpuDevice(
		int mpi_rank,
		int mpi_size,
		const char* prog_name,
		bool verbose)
{
	gpu_device_id = -1;
	if (!do_gpu) return false;

	const int gpu_mode = relion_tomo::reconPartGpuMode();
	if (gpu_mode == 0)
	{
		if (verbose)
		{
			Log::print("RELION_TOMO_RECON_PART_GPU=0: forcing CPU fallback.");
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

void ReconstructParticleProgram::run()
{
	Log::beginSection("Initialising");

	const bool use_gpu = initGpuDevice(0, 1, "relion_tomo_reconstruct_particle", true);
	const int gpu_mode = relion_tomo::reconPartGpuMode();

	TomogramSet tomoSet(optimisationSet.tomograms, true);
	ParticleSet particleSet(optimisationSet.particles, optimisationSet.trajectories, true, &tomoSet);

    if (!particleSet.hasHalfSets())
        Log::warn("The input particles  in "+optimisationSet.particles+ " have no rlnRandomSubset to specify halfsets, joining all particles in half1");

    std::vector<std::vector<ParticleIndex>> particles = particleSet.splitByTomogram(tomoSet, true);
	
	const int tc = particles.size();
	const int s = boxSize;
	const int sh = s/2 + 1;
	
	const int s02D = (int)(binning * s + 0.5);
	
	const bool flip_value = true;

	Tomogram tomo0 = tomoSet.loadTomogram(0, false);
	const double binnedOutPixelSize = tomo0.optics.pixelSize * binning;

	
	const long int voxelNum = (long int) sh * (long int) s * (long int) s;

	const double GB_per_thread =
			2.0 * voxelNum * 3.0 * sizeof(double)   // two halves  *  box size  *  (data (x2) + ctf)
			/ (1024.0 * 1024.0 * 1024.0);           // in GB

	int outCount = 2 * outer_threads;
	if (use_gpu && gpu_mode != 2)
	{
		outCount = 2;
		Log::print("Memory required for accumulation (GPU mode, 2 host halves): " + ZIO::itoa(GB_per_thread) + " GB");
	}
	else
	{
		if (max_mem_GB > 0)
		{
			const double maxThreads = max_mem_GB / GB_per_thread;
			
			if (maxThreads < outer_threads)
			{
				int lastOuterThreads = outer_threads;
				outer_threads = std::max(1, (int) maxThreads);
			
				Log::print("Outer thread number reduced from " + ZIO::itoa(lastOuterThreads) + 
						  " to " + ZIO::itoa(outer_threads) + " due to memory constraints (--mem).");
			}
		}
		
		outCount = 2 * outer_threads;
			
		Log::print("Memory required for accumulation: " + ZIO::itoa(GB_per_thread  * outer_threads) + " GB");
	}
	
	std::vector<BufferedImage<double>> ctfImgFS(outCount);
	std::vector<BufferedImage<dComplex>> dataImgFS(outCount);
	
	for (int i = 0; i < outCount; i++)
	{	
		dataImgFS[i] = BufferedImage<dComplex>(sh,s,s);
		ctfImgFS[i] = BufferedImage<double>(sh,s,s);
		
		dataImgFS[i].fill(dComplex(0.0, 0.0));
		ctfImgFS[i].fill(0.0);
	}

	AberrationsCache aberrationsCache(particleSet.optTable, boxSize, binnedOutPixelSize);

	Log::endSection();
	

	std::vector<int> tomoIndices = ParticleSet::enumerate(particles);

	processTomograms(
		tomoIndices, tomoSet, particleSet, particles, aberrationsCache,
		dataImgFS, ctfImgFS, binnedOutPixelSize,
		s02D, do_ctf, flip_value, 1, true);

	if (no_reconstruction) return;

	finalise(dataImgFS, ctfImgFS, particleSet, binnedOutPixelSize);

	// Delete temporary files
	// No error checking - do not bother the user if it fails
	if (system(("rm -rf "+ tmpOutRoot + "*.mrc").c_str()))
	{
		Log::warn("Deleting temporary files in folder "+tmpOutRoot+" failed.");
	}
}

void ReconstructParticleProgram::processTomograms(
	const std::vector<int>& tomoIndices,
	const TomogramSet& tomoSet,
	const ParticleSet& particleSet,
	const std::vector<std::vector<ParticleIndex>>& particles,
	const AberrationsCache& aberrationsCache,
	std::vector<BufferedImage<dComplex>>& dataImgFS,
	std::vector<BufferedImage<double>>& ctfImgFS,
	const double binnedOutPixelSize,
	int s02D,
	bool do_ctf,
	bool flip_value,
	int verbosity,
	bool per_tomogram_progress
#ifdef _CUDA_ENABLED
	, relion_tomo::TomoReconPartGpuContext* externalGpuCtx,
	bool* externalDidSelfCheck,
	bool* externalGpuAccumDirty
#endif
)
{
	const int s = dataImgFS[0].ydim;
	const int sh = s/2 + 1;
	const int tc = tomoIndices.size();
	const int halfmax = particleSet.hasHalfSets() ? 2 : 1;

    if (verbosity > 0 && !per_tomogram_progress)
	{
		int total_particles_on_first_thread = 0;

		for (int tt = 0; tt < tc; tt++)
		{
			const int t = tomoIndices[tt];
			const int pc_all = particles[t].size();
			const int pc_th0 = (int)ceil(pc_all/(double)outer_threads);

			total_particles_on_first_thread += pc_th0;
		}

		Log::beginProgress("Backprojecting", total_particles_on_first_thread);
	}

	int particles_in_previous_tomograms = 0;


	int ttIni = 0, ttPrevious = -1;

	if (only_do_unfinished)
	{
		const std::string checkSuffix = "_data_half" + ZIO::itoa(halfmax - 1) + ".mrc";

		for (int tt = tc-1; tt > -1; tt--)
		{
			if (ZIO::fileExists(tmpOutRoot + ZIO::itoa(tt) + checkSuffix))
			{
				ttPrevious = tt;
				ttIni = tt + 1;
				break;
			}
		}

		if (ttIni > 0)
		{
			//Read temporary files
			std::vector<BufferedImage<double>> tmpDataImg(halfmax);

			std::string tmpOutRootTT = tmpOutRoot + ZIO::itoa(ttIni-1);

			for (int half = 0; half < halfmax; half++)
			{
				tmpDataImg[half].read(tmpOutRootTT + "_data_half" + ZIO::itoa(half) + ".mrc");
				ctfImgFS[half].read(tmpOutRootTT + "_ctf_half" + ZIO::itoa(half) + ".mrc");

				for (int z = 0; z < s;  z++)
				for (int y = 0; y < s;  y++)
				for (int x = 0; x < sh; x++)
				{
					dataImgFS[half](x,y,z) = dComplex(tmpDataImg[half](x,y,z), tmpDataImg[half](x,y,z+s));
				}
			}
		}
	}

#ifdef _CUDA_ENABLED
	const int gpu_mode = relion_tomo::reconPartGpuMode();
	bool local_did_tomo_self_check = false;
	bool local_gpu_accum_dirty = false;
	bool& did_tomo_self_check = externalDidSelfCheck ? *externalDidSelfCheck : local_did_tomo_self_check;
	bool& gpu_accum_dirty = externalGpuAccumDirty ? *externalGpuAccumDirty : local_gpu_accum_dirty;
	relion_tomo::TomoReconPartGpuContext localGpuCtx;
	relion_tomo::TomoReconPartGpuContext& gpuCtx = externalGpuCtx ? *externalGpuCtx : localGpuCtx;
	if (externalGpuCtx == nullptr && do_gpu && gpu_device_id >= 0 && gpu_mode > 0 && ttIni < tc)
	{
		if (gpuCtx.init(s, halfmax, verbosity > 0))
		{
			if (gpuCtx.isFullVolumeResident() && ttIni > 0)
			{
				if (!gpuCtx.uploadAccumulators(dataImgFS, ctfImgFS))
				{
					gpuCtx.release();
				}
			}
		}
	}
#endif

	struct BackupJoinGuard
	{
		ReconstructParticleProgram* self;
		~BackupJoinGuard() { self->joinPendingBackup(false); }
	} backupJoinGuard{this};

	for (int tt = ttIni; tt < tc; tt++)
	{
		if (run_from_GUI && pipeline_control_check_abort_job())
		{
			joinPendingBackup(false);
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

		const int t = tomoIndices[tt];
		const int pc = particles[t].size();

		if (pc == 0) continue;

		if (verbosity > 0)
		{
			if (per_tomogram_progress)
			{
				Log::beginSection("Tomogram " + ZIO::itoa(tt+1) + " / " + ZIO::itoa(tc));
				Log::print("Loading");
			}
		}

		Tomogram tomogram = tomoSet.loadTomogram(t, true);
		tomogram.validateParticleOptics(particles[t], particleSet);

		const int fc = tomogram.frameCount;

		particleSet.checkTrajectoryLengths(particles[t], fc, "reconstruct_particle");

		BufferedImage<float> doseWeights = tomogram.computeDoseWeight(s, binning);

		BufferedImage<int> xRanges = tomogram.findDoseXRanges(doseWeights, freqCutoffFract);

		BufferedImage<float> noiseWeights;

		if (do_whiten)
		{
			noiseWeights = tomogram.computeNoiseWeight(s, binning);
		}

		const double binnedPixelSize = tomogram.optics.pixelSize * binning;

		if (verbosity > 0 && per_tomogram_progress)
		{
			Log::beginProgress("Backprojecting", (int)ceil(pc/(double)outer_threads));
		}

		auto runCpuTomogram = [&](
				std::vector<BufferedImage<dComplex>>& dstData,
				std::vector<BufferedImage<double>>& dstCtf,
				bool report_progress)
		{
			const int max_outer = std::max(1, static_cast<int>(dstData.size() / 2));
			const int eff_outer = std::min(outer_threads, max_outer);
			const int eff_inner = (eff_outer < outer_threads)
					? std::max(inner_threads, num_threads / eff_outer)
					: inner_threads;

			std::vector<BufferedImage<float>> weightStack(eff_outer, BufferedImage<float>(sh,s,fc));
			std::vector<BufferedImage<fComplex>> particleStack(eff_outer, BufferedImage<fComplex>(sh,s,fc));

			if (!do_ctf)
			{
				for (int i = 0; i < eff_outer; i++)
				{
					weightStack[i].fill(1.f);
				}
			}

			#pragma omp parallel for num_threads(eff_outer)
			for (int p = 0; p < pc; p++)
			{
				const int th = omp_get_thread_num();

				if (report_progress && th == 0 && verbosity > 0)
				{
					if (per_tomogram_progress)
					{
						Log::updateProgress(p);
					}
					else
					{
						Log::updateProgress(particles_in_previous_tomograms + p);
					}
				}

				const ParticleIndex part_id = particles[t][p];

				const d3Vector pos = particleSet.getPosition(part_id, tomogram.centre);
				const std::vector<d3Vector> traj = particleSet.getTrajectoryInPixels(
							part_id, fc, tomogram.centre, tomogram.optics.pixelSize);
				std::vector<d4Matrix> projCut(fc), projPart(fc);

				const std::vector<bool> isVisible = tomogram.determineVisiblity(traj, binning * s / 2.0);

				const bool circle_crop = do_circle_crop;

				TomoExtraction::extractAt3D_Fourier(
						tomogram.stack, s02D, binning, tomogram, traj, isVisible,
						particleStack[th], projCut, eff_inner, circle_crop);

				const d4Matrix particleToTomo = particleSet.getMatrix4x4(part_id, tomogram.centre, s,s,s);

				const int halfSet = (particleSet.hasHalfSets()) ? particleSet.getHalfSet(part_id) : 0;

				const int og = particleSet.getOpticsGroup(part_id);

				const BufferedImage<double>* gammaOffset =
					aberrationsCache.hasSymmetrical? &aberrationsCache.symmetrical[og] : 0;

				const float sign = flip_value? -1.f : 1.f;
				for (int f = 0; f < fc; f++)
				{
					if (!isVisible[f]) continue;
					
					const double scaleRatio = binnedOutPixelSize / binnedPixelSize;
					projPart[f] = scaleRatio * projCut[f] * particleToTomo;

					if (do_ctf)
					{
						CTF ctf = tomogram.getCtf(f, pos);
						BufferedImage<float> ctfImg(sh,s);
						ctf.draw(s, s, binnedPixelSize, gammaOffset, &ctfImg(0,0,0));

						for (int y = 0; y < s;  y++)
						{
							for (int x = 0; x < xRanges(y,f); x++)
							{
								const float c = sign * ctfImg(x,y) * doseWeights(x,y,f);

								particleStack[th](x,y,f) *= c;
								weightStack[th](x,y,f) = c * c;
							}
							for (int x = xRanges(y,f); x < sh; x++)
							{
								particleStack[th](x,y,f) = fComplex(0.f, 0.f);
								weightStack[th](x,y,f) = 0.f;
							}
						}
					}
				}

				if (!do_ctf) particleStack[th] *= sign;

				if (aberrationsCache.hasAntisymmetrical)
				{
					aberrationsCache.correctObservations(particleStack[th], og);
				}

				if (do_whiten)
				{
					particleStack[th] *= noiseWeights;
					weightStack[th] *= noiseWeights;
				}

				for (int f = 0; f < fc; f++)
				{
					if (isVisible[f])
					{
						FourierBackprojection::backprojectSlice_backward(
							xRanges(0,f),
							particleStack[th].getSliceRef(f),
							weightStack[th].getSliceRef(f),
							projPart[f],
							dstData[2*th + halfSet],
							dstCtf[2*th + halfSet],
							eff_inner);
					}
				}
			} // particles

			relion_tomo::checkPendingSelfCheckError();
		};

		bool gpu_used_this_tomo = false;

#ifdef _CUDA_ENABLED
		if (gpuCtx.isInitialized())
		{
			const BufferedImage<float>* nwPtr = do_whiten ? &noiseWeights : nullptr;

			if (gpu_mode == 2 && !did_tomo_self_check)
			{
				// Live self-check on first non-empty tomogram: run GPU and CPU side-by-side on isolated buffers
				std::vector<BufferedImage<dComplex>> gpuData(halfmax);
				std::vector<BufferedImage<double>> gpuCtf(halfmax);
				for (int h = 0; h < halfmax; h++)
				{
					gpuData[h] = BufferedImage<dComplex>(sh, s, s);
					gpuCtf[h] = BufferedImage<double>(sh, s, s);
					gpuData[h].fill(dComplex(0.0, 0.0));
					gpuCtf[h].fill(0.0);
				}

				bool gpu_ok = true;
				if (gpuCtx.isFullVolumeResident())
				{
					gpu_ok = gpuCtx.zeroAccumulators();
				}
				if (gpu_ok)
				{
					gpu_ok = gpuCtx.processTomogram(
							tomogram, particleSet, particles[t], aberrationsCache,
							doseWeights, xRanges, nwPtr,
							binnedOutPixelSize, binning, s02D,
							do_ctf, flip_value, do_circle_crop, do_whiten,
							num_threads, gpuData, gpuCtf, verbosity > 0);
				}
				if (gpu_ok && gpuCtx.isFullVolumeResident())
				{
					gpu_ok = gpuCtx.downloadAccumulators(gpuData, gpuCtf);
				}

				if (gpu_ok)
				{
					const int cpuSlots = 2 * outer_threads;
					std::vector<BufferedImage<dComplex>> cpuData(cpuSlots);
					std::vector<BufferedImage<double>> cpuCtf(cpuSlots);
					for (int i = 0; i < cpuSlots; i++)
					{
						cpuData[i] = BufferedImage<dComplex>(sh, s, s);
						cpuCtf[i] = BufferedImage<double>(sh, s, s);
						cpuData[i].fill(dComplex(0.0, 0.0));
						cpuCtf[i].fill(0.0);
					}
					runCpuTomogram(cpuData, cpuCtf, false);
					for (int i = 2; i < cpuSlots; i++)
					{
						cpuData[i % 2] += cpuData[i];
						cpuCtf[i % 2] += cpuCtf[i];
					}

					double max_data_err = 0.0;
					double max_ctf_err = 0.0;
					for (int h = 0; h < halfmax; h++)
					{
						double de = 0.0, ce = 0.0;
						verifyComplexParity(gpuData[h], cpuData[h], 1e-4, "reconstruct_particle GPU backproject data", de);
						verifyRealParity(gpuCtf[h], cpuCtf[h], 1e-4, "reconstruct_particle GPU backproject ctf", ce);
						if (de > max_data_err) max_data_err = de;
						if (ce > max_ctf_err) max_ctf_err = ce;
					}

					if (verbosity > 0)
					{
						std::ostringstream oss;
						oss << "GPU backprojection self-check PASSED (data_max_rel_err=" << max_data_err
						    << ", ctf_max_rel_err=" << max_ctf_err << ")";
						Log::print(oss.str());
					}

					for (int h = 0; h < halfmax; h++)
					{
						dataImgFS[h] += gpuData[h];
						ctfImgFS[h] += gpuCtf[h];
					}
					if (gpuCtx.isFullVolumeResident())
					{
						if (!gpuCtx.uploadAccumulators(dataImgFS, ctfImgFS))
						{
							gpuCtx.release();
						}
					}

					did_tomo_self_check = true;
					gpu_used_this_tomo = true;
					gpu_accum_dirty = false;
				}
				else
				{
					gpuCtx.release();
				}
			}
			else
			{
				if (gpuCtx.processTomogram(
						tomogram, particleSet, particles[t], aberrationsCache,
						doseWeights, xRanges, nwPtr,
						binnedOutPixelSize, binning, s02D,
						do_ctf, flip_value, do_circle_crop, do_whiten,
						num_threads, dataImgFS, ctfImgFS, verbosity > 0))
				{
					gpu_used_this_tomo = true;
					if (gpuCtx.isFullVolumeResident())
					{
						if (!no_backup)
						{
							if (!gpuCtx.downloadAccumulators(dataImgFS, ctfImgFS))
							{
								REPORT_ERROR("relion_tomo_reconstruct_particle GPU: failed to download GPU accumulators for backup.");
							}
							gpu_accum_dirty = false;
						}
						else
						{
							gpu_accum_dirty = true;
						}
					}
					else
					{
						gpu_accum_dirty = false;
					}
				}
				else
				{
					if (gpuCtx.isFullVolumeResident() && gpu_accum_dirty)
					{
						if (!gpuCtx.downloadAccumulators(dataImgFS, ctfImgFS))
						{
							REPORT_ERROR("relion_tomo_reconstruct_particle GPU: failed to recover GPU accumulators before CPU fallback.");
						}
						gpu_accum_dirty = false;
					}
					gpuCtx.release();
				}
			}

			if (gpu_used_this_tomo && verbosity > 0)
			{
				const int done_units = (int)ceil(pc / (double)outer_threads);
				if (per_tomogram_progress)
				{
					Log::updateProgress(done_units);
				}
				else
				{
					Log::updateProgress(particles_in_previous_tomograms + done_units);
				}
			}
		}
#endif

		if (!gpu_used_this_tomo)
		{
			runCpuTomogram(dataImgFS, ctfImgFS, true);
		}

		if (!no_backup)
		{
			for (int i = 2; i < dataImgFS.size(); i++)
			{
				dataImgFS[i%2] += dataImgFS[i];
				ctfImgFS[i%2]  += ctfImgFS[i];
			}

			for (int i = 2; i < dataImgFS.size(); i++)
			{
				dataImgFS[i].fill(dComplex(0.0, 0.0));
				ctfImgFS[i].fill(0.0);
			}

			// Ensure any previous async backup finished and propagate errors before starting the next backup
			joinPendingBackup(true);

			const size_t half_voxels = static_cast<size_t>(sh) * static_cast<size_t>(s) * static_cast<size_t>(s);
			const size_t accum_bytes = static_cast<size_t>(halfmax) * half_voxels * (sizeof(dComplex) + sizeof(double));
			size_t held_backup_bytes = 0;
			if (static_cast<int>(backup_data_buf_.size()) == halfmax &&
			    static_cast<int>(backup_ctf_buf_.size()) == halfmax &&
			    backup_data_buf_[0].xdim == static_cast<size_t>(sh) &&
			    backup_data_buf_[0].ydim == static_cast<size_t>(s) &&
			    backup_data_buf_[0].zdim == static_cast<size_t>(s))
			{
				held_backup_bytes = accum_bytes;
			}

			const bool use_async_backup =
					tomoAsyncBackupEnabled() &&
					(queryHostMemAvailableBytes() + held_backup_bytes > static_cast<size_t>(2.5 * static_cast<double>(accum_bytes)));

			if (use_async_backup)
			{
				if (held_backup_bytes == 0)
				{
					backup_data_buf_.resize(halfmax);
					backup_ctf_buf_.resize(halfmax);
					for (int half = 0; half < halfmax; half++)
					{
						backup_data_buf_[half] = BufferedImage<dComplex>(sh, s, s);
						backup_ctf_buf_[half] = BufferedImage<double>(sh, s, s);
					}
				}
				for (int half = 0; half < halfmax; half++)
				{
					std::memcpy(backup_data_buf_[half].data, dataImgFS[half].data, half_voxels * sizeof(dComplex));
					std::memcpy(backup_ctf_buf_[half].data, ctfImgFS[half].data, half_voxels * sizeof(double));
				}

				const std::string rootCopy = tmpOutRoot;
				const int ttCopy = tt;
				const int ttPrevCopy = ttPrevious;
				backup_exception_ = nullptr;
				backup_thread_ = std::thread([this, rootCopy, ttCopy, ttPrevCopy, halfmax, s, sh]() {
					try
					{
						writeBackupCheckpoint(rootCopy, ttCopy, ttPrevCopy, halfmax, s, sh,
								backup_data_buf_, backup_ctf_buf_);
					}
					catch (...)
					{
						backup_exception_ = std::current_exception();
					}
				});
			}
			else
			{
				if (!backup_data_buf_.empty() || !backup_ctf_buf_.empty())
				{
					std::vector<BufferedImage<dComplex>>().swap(backup_data_buf_);
					std::vector<BufferedImage<double>>().swap(backup_ctf_buf_);
				}
				writeBackupCheckpoint(tmpOutRoot, tt, ttPrevious, halfmax, s, sh, dataImgFS, ctfImgFS);
			}

			ttPrevious = tt;
		}

		if (verbosity > 0 && per_tomogram_progress)
		{
			Log::endProgress();
			Log::endSection();
		}


		particles_in_previous_tomograms += (int)ceil(pc/(double)outer_threads);

	} // tomograms

#ifdef _CUDA_ENABLED
	if (externalGpuCtx == nullptr && gpuCtx.isInitialized())
	{
		if (gpuCtx.isFullVolumeResident() && gpu_accum_dirty)
		{
			if (!gpuCtx.downloadAccumulators(dataImgFS, ctfImgFS))
			{
				REPORT_ERROR("relion_tomo_reconstruct_particle GPU: failed to download final GPU accumulators.");
			}
			gpu_accum_dirty = false;
		}
		gpuCtx.release();
	}
#endif

	if (no_backup)
	{
		for (int i = 2; i < dataImgFS.size(); i++)
		{
			dataImgFS[i%2] += dataImgFS[i];
			ctfImgFS[i%2]  += ctfImgFS[i];
		}
	}

	// Always join any in-flight async backup before returning (prior to MPI_Reduce / finalise)
	// and release dedicated backup buffers to minimize peak RAM during reduction/finalise.
	joinPendingBackup(true);
	if (!backup_data_buf_.empty() || !backup_ctf_buf_.empty())
	{
		std::vector<BufferedImage<dComplex>>().swap(backup_data_buf_);
		std::vector<BufferedImage<double>>().swap(backup_ctf_buf_);
	}

	if (verbosity > 0 && !per_tomogram_progress)
	{
		Log::endProgress();
	}
}

void ReconstructParticleProgram::finalise(
	std::vector<BufferedImage<dComplex>>& dataImgFS,
	std::vector<BufferedImage<double>>& ctfImgFS,
    const ParticleSet& particleSet,
	const double binnedOutPixelSize)
{
	joinPendingBackup(true);

	const int s = dataImgFS[0].ydim;

	symmetrise(dataImgFS, ctfImgFS, binnedOutPixelSize);

	std::vector<BufferedImage<double>> dataImgRS(2), dataImgDivRS(2);

	BufferedImage<dComplex> dataImgFS_both;
	BufferedImage<double> ctfImgFS_both;


	Log::beginSection("Reconstructing");

#ifdef _CUDA_ENABLED
	relion_tomo::TomoReconPartFinaliseGpuSession gpuReconSession;
#endif

    if (particleSet.hasHalfSets())
    {
        dataImgFS_both = dataImgFS[0] + dataImgFS[1];
        ctfImgFS_both = ctfImgFS[0] + ctfImgFS[1];

        for (int half = 0; half < 2; half++)
        {
            Log::print("Half " + ZIO::itoa(half));

            dataImgRS[half] = BufferedImage<double>(s,s,s);
            dataImgDivRS[half] = BufferedImage<double>(s,s,s);

            reconstruct(
                    dataImgRS[half], dataImgDivRS[half], ctfImgFS[half],
                    dataImgFS[half]
#ifdef _CUDA_ENABLED
                    , &gpuReconSession
#endif
                    );

            writeOutput(
                    dataImgDivRS[half], dataImgRS[half], ctfImgFS[half],
                    "half"+ZIO::itoa(half+1), binnedOutPixelSize);
        }
    }
    else
    {
        dataImgFS_both = dataImgFS[0];
        ctfImgFS_both = ctfImgFS[0];

        dataImgRS[0] = BufferedImage<double>(s,s,s);
        dataImgDivRS[0] = BufferedImage<double>(s,s,s);
    }

	reconstruct(
		dataImgRS[0], dataImgDivRS[0], ctfImgFS_both,
		dataImgFS_both
#ifdef _CUDA_ENABLED
		, &gpuReconSession
#endif
		);

#ifdef _CUDA_ENABLED
	gpuReconSession.release();
#endif

	writeOutput(
		dataImgDivRS[0], dataImgRS[0], ctfImgFS_both,
			"merged", binnedOutPixelSize);

    Log::endSection();
}

void ReconstructParticleProgram::symmetrise(
		std::vector<BufferedImage<dComplex> >& dataImgFS,
		std::vector<BufferedImage<double> >& ctfImgFS,
		double binnedOutPixelSize)
{
	if ((symmName != "C1" && symmName != "c1") || nr_helical_asu > 1)
	{
		std::vector<gravis::d4Matrix> symmetryMatrices;

        if (symmName != "C1" && symmName != "c1")
        {
            Log::print("Applying point-group symmetries");

            symmetryMatrices = Symmetry::getPointGroupMatrices(symmName);
        }
        if (nr_helical_asu > 1)
		{
			Log::print("Applying helical symmetries");

			std::vector<gravis::d4Matrix> helicalSymmetryMatrices;
            helicalSymmetryMatrices = Symmetry::getHelicalSymmetryMatrices(
						nr_helical_asu, helical_twist, helical_rise/binnedOutPixelSize);
            symmetryMatrices.insert(symmetryMatrices.end(),
                        helicalSymmetryMatrices.begin(),
                        helicalSymmetryMatrices.end());
		}

#ifdef _CUDA_ENABLED
		const int gpu_mode = relion_tomo::reconPartGpuMode();
		const bool try_gpu_sym = (do_gpu && gpu_device_id >= 0 && gpu_mode > 0 && nr_helical_asu <= 1);
#endif

		for (int half = 0; half < 2; half++)
		{
			bool done_gpu = false;
#ifdef _CUDA_ENABLED
			if (try_gpu_sym)
			{
				if (gpu_mode == 2)
				{
					BufferedImage<dComplex> cpuData = dataImgFS[half];
					BufferedImage<double> cpuCtf = ctfImgFS[half];
					if (relion_tomo::gpuSymmetriseFS(dataImgFS[half], ctfImgFS[half], symmetryMatrices, true))
					{
						cpuData = Symmetry::symmetrise_FS_complex(cpuData, symmetryMatrices, num_threads);
						cpuCtf = Symmetry::symmetrise_FS_real(cpuCtf, symmetryMatrices, num_threads);
						double de = 0.0, ce = 0.0;
						verifyComplexParity(dataImgFS[half], cpuData, 1e-4, "reconstruct_particle GPU symmetrise data", de);
						verifyRealParity(ctfImgFS[half], cpuCtf, 1e-4, "reconstruct_particle GPU symmetrise ctf", ce);
						std::ostringstream oss;
						oss << "GPU symmetrise self-check PASSED (half=" << half
						    << ", data_rel_err=" << de << ", ctf_rel_err=" << ce << ")";
						Log::print(oss.str());
						done_gpu = true;
					}
				}
				else
				{
					done_gpu = relion_tomo::gpuSymmetriseFS(dataImgFS[half], ctfImgFS[half], symmetryMatrices, true);
				}
			}
#endif
			if (!done_gpu)
			{
				dataImgFS[half] = Symmetry::symmetrise_FS_complex(
							dataImgFS[half], symmetryMatrices, num_threads);

				ctfImgFS[half] = Symmetry::symmetrise_FS_real(
							ctfImgFS[half], symmetryMatrices, num_threads);
			}
		}
	}
}

void ReconstructParticleProgram::reconstruct(
		BufferedImage<double>& dataImgRS,
		BufferedImage<double>& dataImgDivRS,
		BufferedImage<double>& ctfImgFS,
		BufferedImage<dComplex>& dataImgFS
#ifdef _CUDA_ENABLED
		, relion_tomo::TomoReconPartFinaliseGpuSession* gpuSession
#endif
		)
{
#ifdef _CUDA_ENABLED
	const int gpu_mode = relion_tomo::reconPartGpuMode();
	if (do_gpu && gpu_device_id >= 0 && gpu_mode > 0)
	{
		if (gpu_mode == 2)
		{
			BufferedImage<dComplex> cpuDataFS = dataImgFS;
			BufferedImage<double> cpuCtfFS = ctfImgFS;
			BufferedImage<double> cpuRS(dataImgRS.xdim, dataImgRS.ydim, dataImgRS.zdim);
			BufferedImage<double> cpuDivRS(dataImgDivRS.xdim, dataImgDivRS.ydim, dataImgDivRS.zdim);

			if (relion_tomo::gpuReconstruct3D(dataImgRS, dataImgDivRS, ctfImgFS, dataImgFS, SNR, true, gpuSession))
			{
				Reconstruction::griddingCorrect3D_sinc2(cpuDataFS, cpuRS, true, num_threads);
				if (SNR > 0.0)
				{
					Reconstruction::ctfCorrect3D_Wiener(cpuRS, cpuCtfFS, cpuDivRS, 1.0 / SNR, num_threads);
				}
				else
				{
					Reconstruction::ctfCorrect3D_heuristic(cpuRS, cpuCtfFS, cpuDivRS, 0.001, num_threads);
				}
				double re1 = 0.0, re2 = 0.0;
				verifyRealParity(dataImgRS, cpuRS, 1e-4, "reconstruct_particle GPU griddingCorrect3D", re1);
				verifyRealParity(dataImgDivRS, cpuDivRS, 1e-4, "reconstruct_particle GPU ctfCorrect3D", re2);
				std::ostringstream oss;
				oss << "GPU finalise reconstruct self-check PASSED (gridding_rel_err=" << re1
				    << ", ctf_corr_rel_err=" << re2 << ")";
				Log::print(oss.str());
				return;
			}
		}
		else
		{
			if (relion_tomo::gpuReconstruct3D(dataImgRS, dataImgDivRS, ctfImgFS, dataImgFS, SNR, true, gpuSession))
			{
				return;
			}
		}
	}
#endif

	Reconstruction::griddingCorrect3D_sinc2(
			dataImgFS, dataImgRS, true, num_threads);

	if (SNR > 0.0)
	{
		Reconstruction::ctfCorrect3D_Wiener(
			dataImgRS, ctfImgFS, dataImgDivRS,
			1.0 / SNR, num_threads);
	}
	else
	{
		Reconstruction::ctfCorrect3D_heuristic(
			dataImgRS, ctfImgFS, dataImgDivRS,
			0.001, num_threads);
	}
}


void ReconstructParticleProgram::writeOutput(
		const BufferedImage<double>& corrected,
		const BufferedImage<double>& data,
		const BufferedImage<double>& weight,
		const std::string& tag,
		double pixelSize)
{
	auto applyTaper = [&](BufferedImage<double>& vol)
	{
		bool done_gpu = false;
#ifdef _CUDA_ENABLED
		const int gpu_mode = relion_tomo::reconPartGpuMode();
		if (do_gpu && gpu_device_id >= 0 && gpu_mode > 0)
		{
			if (gpu_mode == 2)
			{
				BufferedImage<double> cpuVol = vol;
				if (relion_tomo::gpuTaper3D(vol, taper, true, true))
				{
					Reconstruction::taper(cpuVol, taper, true, num_threads);
					double te = 0.0;
					verifyRealParity(vol, cpuVol, 1e-4, "reconstruct_particle GPU taper", te);
					std::ostringstream oss;
					oss << "GPU taper self-check PASSED (tag=" << tag << ", rel_err=" << te << ")";
					Log::print(oss.str());
					done_gpu = true;
				}
			}
			else
			{
				done_gpu = relion_tomo::gpuTaper3D(vol, taper, true, false);
			}
		}
#endif
		if (!done_gpu)
		{
			Reconstruction::taper(vol, taper, true, num_threads);
		}
	};

	data.write(outDir+"data_"+tag+".mrc", pixelSize);

	Centering::fftwHalfToHumanFull(weight).write(outDir+"weight_"+tag+".mrc", pixelSize);

	if (cropSize > 0 && cropSize < boxSize)
	{
		corrected.write(outDir+tag+"_full.mrc", pixelSize);

		BufferedImage<double> cropped = Padding::unpadCenter3D_full(
					corrected, (boxSize - cropSize)/2);

		applyTaper(cropped);

		cropped.write(outDir+tag+".mrc", pixelSize);
	}
	else
	{
		BufferedImage<double> tapered = corrected;
		applyTaper(tapered);

		tapered.write(outDir+tag+".mrc", pixelSize);
	}

}
