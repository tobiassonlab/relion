/***************************************************************************
 *
 * Author: "Jasenko Zivanov"
 * MRC Laboratory of Molecular Biology
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/

#include "motion_estimator.h"
#include "motion_helper.h"
#include "gp_motion_fit.h"
#include "motion_refiner.h"

#include <src/mpi.h>
#include <src/ctf.h>
#include <src/acc/settings.h>
#include <src/jaz/single_particle/micrograph_handler.h>
#include <src/jaz/single_particle/movie_loader.h>
#include <src/jaz/single_particle/spa_extraction.h>
#include <src/jaz/single_particle/obs_model.h>
#include <src/jaz/single_particle/reference_map.h>
#include <src/jaz/single_particle/damage_helper.h>
#include <src/jaz/single_particle/img_proc/filter_helper.h>
#include <src/jaz/single_particle/fsc_helper.h>
#include <src/jaz/single_particle/stack_helper.h>
#include <src/jaz/single_particle/img_proc/image_op.h>
#include <src/jaz/single_particle/image_log.h>
#include <src/jaz/single_particle/interpolation.h>

#include <src/jaz/optimization/lbfgs.h>
#include <src/jaz/util/zio.h>

#ifdef _CUDA_ENABLED
#include <src/acc/cuda/cuda_motion_refine.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <thread>

using namespace gravis;

namespace
{
inline void abortMotionJobCleanly()
{
	int inited = 0, finalized = 0;
	MPI_Initialized(&inited);
	if (inited) MPI_Finalized(&finalized);
	if (inited && !finalized)
		MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
	else
		exit(RELION_EXIT_ABORTED);
}

inline int parseEnvMode012(const char* name, int defaultVal)
{
	const char* v = std::getenv(name);
	if (!v || v[0] == '\0') return defaultVal;
	if (std::strcmp(v, "0") == 0) return 0;
	if (std::strcmp(v, "2") == 0) return 2;
	return 1;
}
} // anonymous namespace

MotionEstimator::MotionEstimator()
	:   paramsRead(false),
	    ready(false),
	    mg_workers(0), cc_crop_radius(-1), local_mpi_ranks(1), local_mpi_rank(0), mg_bind("auto"),
	    cache_last_movie_for_recomb(false),
	    do_gpu(false),
	    gpu_dev_id(-1),
	    min_free_gpu_bytes(0),
	    gpu_disabled_after_fail(false),
	    gpu_ctx_sqMg(0),
	    gpu_ctx_s(0),
	    gpu_ctx_s2(0),
	    gpu_ctx_fc(0),
	    gpu_batch_p(0)
#ifdef _CUDA_ENABLED
	    , gpu_ctx(NULL)
#endif
{
}

MotionEstimator::~MotionEstimator()
{
	releaseGpu();
}

void MotionEstimator::configureGpu(bool do_gpu_in, int gpu_dev_id_in, size_t min_free_gpu_bytes_in)
{
	if (do_gpu != do_gpu_in || gpu_dev_id != gpu_dev_id_in)
	{
		releaseGpu();
	}
	do_gpu = do_gpu_in;
	gpu_dev_id = gpu_dev_id_in;
	min_free_gpu_bytes = min_free_gpu_bytes_in;
	gpu_disabled_after_fail = false;
}

void MotionEstimator::releaseGpu()
{
#ifdef _CUDA_ENABLED
	if (gpu_ctx != NULL)
	{
		cudaMotionPass1Destroy(gpu_ctx);
		gpu_ctx = NULL;
	}
#endif
	gpu_ctx_sqMg = 0;
	gpu_ctx_s = 0;
	gpu_ctx_s2 = 0;
	gpu_ctx_fc = 0;
	gpu_batch_p = 0;
}

void MotionEstimator::setCacheLastMovieForRecomb(bool enable)
{
	cache_last_movie_for_recomb = enable;
}

void MotionEstimator::resetRamFcc()
{
	ramFccData.assign(static_cast<size_t>(std::max(0, fc)) * static_cast<size_t>(std::max(0, sh_ref)), 0.0);
	ramFccWgh0.assign(ramFccData.size(), 0.0);
	ramFccWgh1.assign(ramFccData.size(), 0.0);
	ramFccRoots.clear();
}

void MotionEstimator::read(IOParser& parser, int argc, char *argv[])
{
	parser.addSection("Motion fit options (basic)");

	dosePerFrame = textToDouble(parser.getOption("--fdose", "Electron dose per frame (in e^-/A^2)", "-1"));
	sig_vel = textToDouble(parser.getOption("--s_vel", "Velocity sigma [Angst/dose]", "0.5"));
	sig_div = textToDouble(parser.getOption("--s_div", "Divergence sigma [Angst]", "5000.0"));
	sig_acc = textToDouble(parser.getOption("--s_acc", "Acceleration sigma [Angst/dose]", "2.0"));

	paramsFn = parser.getOption("--params_file", "File containing s_vel, s_div and s_acc (overrides command line parameters)", "");
	group = textToInteger(parser.getOption("--only_group", "Only align micrographs containing particles from this optics group (negative means off)", "-1")) - 1;
	all_groups = group < 0;

	diag = parser.checkOption("--diag", "Write out diagnostic data");

	parser.addSection("Motion fit options (advanced)");

	cc_pad = textToDouble(parser.getOption("--cc_pad", "Cross-correlation Fourier-padding", "1.0"));

	dmga = textToDouble(parser.getOption("--dmg_a", "Damage model, parameter a", " 3.40"));
	dmgb = textToDouble(parser.getOption("--dmg_b", "                        b", "-1.06"));
	dmgc = textToDouble(parser.getOption("--dmg_c", "                        c", "-0.54"));

	maxIters = textToInteger(parser.getOption("--max_iters", "Maximum number of iterations", "10000"));
	optEps = textToDouble(parser.getOption("--eps", "Terminate optimization after gradient length falls below this value", "1e-5"));

	no_whitening = parser.checkOption("--no_whiten", "Do not whiten the noise spectrum");
	unregGlob = parser.checkOption("--unreg_glob", "Do not regularize global component of motion");
	globOff = parser.checkOption("--glob_off", "Compute initial per-particle offsets");
	globOffMax = textToInteger(parser.getOption("--glob_off_max", "Maximum per-particle offset range [Pixels]", "10"));
	params_scaled_by_dose = !parser.checkOption("--absolute_params", "Do not scale input motion parameters by dose");

	debugOpt = parser.checkOption("--debug_opt", "Write optimization debugging info");

	global_init = parser.checkOption("--gi", "Initialize with global trajectories instead of loading them from metadata file");
	expKer = !parser.checkOption("--sq_exp_ker", "Use a square-exponential kernel instead of an exponential one");
	maxEDs = textToInteger(parser.getOption("--max_ed", "Maximum number of eigendeformations", "-1"));

	cutoffOut = parser.checkOption("--out_cut", "Do not consider frequencies beyond the 0.143-FSC threshold for alignment");

	parser.addSection("CPU polishing engine (used without --gpu and when the GPU path is unavailable)");
	mg_workers = textToInteger(parser.getOption("--mg_workers", "Concurrent micrograph workers per rank; each uses --j / N threads (0 = auto: 4 for --j >= 20, 2 for --j >= 8, with one rank per node)", "0"));
	mg_bind = parser.getOption("--mg_bind", "Bind concurrent micrograph workers: auto (one socket each, homogeneous multi-socket nodes), cores (disjoint whole cores), off", "auto");
	cc_crop_radius = textToInteger(parser.getOption("--cc_crop_radius", "Half-width [px] of the cropped correlation maps around the initial tracks (0 = full maps, -1 = auto: 64 on the fast path)", "-1"));

	paramsRead = true;
}

void MotionEstimator::init(
		int verb, int fc, int nr_omp_threads,
		bool debug, std::string outPath,
		ReferenceMap* reference,
		ObservationModel* obsModel,
		MicrographHandler* micrographHandler)
{
	if (!paramsRead)
	{
		REPORT_ERROR("ERROR: MotionEstimator::init: MotionEstimator has not read its cmd-line parameters.");
	}

	this->verb = verb;
	obsModel->getBoxSizes(s, sh);
	this->fc = fc;
	this->nr_omp_threads = nr_omp_threads;
	this->debug = debug;
	this->outPath = outPath;
	this->reference = reference;
	this->obsModel = obsModel;
	this->micrographHandler = micrographHandler;
	angpix = obsModel->getPixelSizes();

	s_ref = reference->s;
	sh_ref = s_ref/2 + 1;
	angpix_ref = reference->angpix;

	if (!global_init && micrographHandler->corrMicFn == "")
	{
		if (verb > 0)
		{
			std::cerr << " - Warning: in the absence of a corrected_micrographs.star file"
			          << " (--corr_mic), global paths are used for initialization." << std::endl;
		}

		global_init = true;
	}

	if (verb > 0 && cutoffOut)
	{
		std::cout << " + maximum frequency to consider: "
		          << (s_ref * angpix_ref)/(RFLOAT)reference->k_out << " A (" << reference->k_out << " ref. px)"
		          << std::endl;
	}

	if (paramsFn != "")
	{
		if (verb > 0)
		{
			std::cout << " + using parameters from: " << paramsFn << std::endl;
		}

		std::ifstream ifs(paramsFn);

		if (ifs.fail())
		{
			REPORT_ERROR("Unable to read " + paramsFn);
		}

		ifs >> sig_vel;
		ifs >> sig_div;
		ifs >> sig_acc;

		if (verb > 0)
		{
			std::cout << "   s_vel: " << sig_vel << ", s_div: " << sig_div
					  << ", s_acc: " << sig_acc << std::endl;
		}
	}

	if (debug) std::cout << "computing damage weights..." << std::endl;

	damageWeights.resize(obsModel->numberOfOpticsGroups());

	for (int g = 0; g < obsModel->numberOfOpticsGroups(); g++)
	{
		damageWeights[g] = computeDamageWeights(g);

		// @TODO: make filter flank width (around FSC=.143) a parameter (and greater than 3 pixels)
		for (int f = 0; f < fc; f++)
		{
			damageWeights[g][f].data.xinit = 0;
			damageWeights[g][f].data.yinit = 0;

			if (cutoffOut)
			{
				double conv_fact = (s[g] * angpix[g]) / (s_ref * angpix_ref);

				damageWeights[g][f] = FilterHelper::raisedCosEnvFreq2D(
					damageWeights[g][f],
					conv_fact * (reference->k_out - 1),
					conv_fact * (reference->k_out + 1));
			}
		}
	}

	resetRamFcc();

	ready = true;
}

#ifdef _CUDA_ENABLED
bool MotionEstimator::ensureGpuPass1Context(int ogmg)
{
	if (!do_gpu || gpu_dev_id < 0 || gpu_disabled_after_fail)
		return false;
	if (reference == NULL || !reference->projectorsLoaded)
		return false;
	if (reference->projectors[0].interpolator != TRILINEAR ||
	    reference->projectors[1].interpolator != TRILINEAR)
		return false;

	const int s_box = s[ogmg];
	const int s2 = static_cast<int>(cc_pad * s_box);
	if (s_box <= 0 || (s_box % 2) != 0 || s2 < s_box || fc <= 0)
		return false;

	const int sqMg = 2 * static_cast<int>(0.5 * s_box * angpix[ogmg] / micrographHandler->movie_angpix + 0.5);
	if (sqMg <= 0)
		return false;

	if (gpu_ctx != NULL &&
	    gpu_ctx_sqMg == sqMg &&
	    gpu_ctx_s == s_box &&
	    gpu_ctx_s2 == s2 &&
	    gpu_ctx_fc == fc)
	{
		return true;
	}

	releaseGpu();

	const Projector& p0 = reference->projectors[0];
	const Projector& p1 = reference->projectors[1];
	const int ogc = obsModel->numberOfOpticsGroups();
	std::vector<CudaMotionOpticsHost> opticsHost(ogc);

	for (int og = 0; og < ogc; og++)
	{
		CudaMotionOpticsHost& oh = opticsHost[og];
		oh.gamma_offset = obsModel->hasEvenZernike ? obsModel->getGammaOffset(og, s_box).getData() : NULL;
		oh.phase_corr   = obsModel->hasOddZernikeForGroup(og) ? obsModel->getPhaseCorrection(og, s_box).getData() : NULL;
		oh.mtf_img      = obsModel->hasMtfImageForGroup(og) ? obsModel->getMtfImage(og, s_box).getData() : NULL;
		oh.has_mag      = obsModel->hasMagMatrices ? 1 : 0;
		if (oh.has_mag)
		{
			const Matrix2D<RFLOAT>& M = obsModel->getMagMatrix(og);
			oh.m00 = M(0, 0); oh.m01 = M(0, 1);
			oh.m10 = M(1, 0); oh.m11 = M(1, 1);
		}
		else
		{
			oh.m00 = 1.0; oh.m01 = 0.0;
			oh.m10 = 0.0; oh.m11 = 1.0;
		}
	}

	CudaMotionPass1Config cfg;
	cfg.gpu_dev_id     = gpu_dev_id;
	cfg.min_free_bytes = min_free_gpu_bytes;
	cfg.sqMg           = sqMg;
	cfg.box_size       = s_box;
	cfg.cc_size        = s2;
	cfg.fc             = fc;
	cfg.vol_xdim       = static_cast<int>(p0.data.xdim);
	cfg.vol_ydim       = static_cast<int>(p0.data.ydim);
	cfg.vol_zdim       = static_cast<int>(p0.data.zdim);
	cfg.vol_start_y    = static_cast<int>(STARTINGY(p0.data));
	cfg.vol_start_z    = static_cast<int>(STARTINGZ(p0.data));
	const int r_max_ref = static_cast<int>(p0.r_max * p0.padding_factor);
	cfg.r_max_ref_2    = r_max_ref * r_max_ref;

	std::string fail_reason;
	gpu_ctx = cudaMotionPass1Create(
		cfg,
		MULTIDIM_ARRAY(p0.data),
		MULTIDIM_ARRAY(p1.data),
		opticsHost.data(),
		ogc,
		gpu_batch_p,
		fail_reason);

	if (gpu_ctx == NULL)
	{
		if (verb > 0)
		{
			std::cout << " + GPU Pass 1 unavailable (" << fail_reason
			          << "); falling back to multi-threaded CPU." << std::endl;
		}
		gpu_disabled_after_fail = true;
		return false;
	}

	gpu_ctx_sqMg = sqMg;
	gpu_ctx_s = s_box;
	gpu_ctx_s2 = s2;
	gpu_ctx_fc = fc;
	if (verb > 0)
	{
		std::cout << " + GPU Pass 1 (exact FP64) initialized on device " << gpu_dev_id
		          << " (batch_p=" << gpu_batch_p << ", sqMg=" << sqMg << ", s=" << s_box << ")." << std::endl;
	}
	return true;
}
#endif

void MotionEstimator::process(
		const std::vector<MetaDataTable>& mdts, long g_start, long g_end, bool do_update_FCC)
{
	std::vector<long> mg_indices;
	if (g_end >= g_start)
	{
		mg_indices.reserve(static_cast<size_t>(g_end - g_start + 1));
		for (long g = g_start; g <= g_end; g++)
		{
			mg_indices.push_back(g);
		}
	}
	processList(mdts, mg_indices, do_update_FCC);
}

void MotionEstimator::processList(
		const std::vector<MetaDataTable>& mdts, const std::vector<long>& mg_indices, bool do_update_FCC)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: MotionEstimator::process: MotionEstimator not initialized.");
	}

	const long my_nr_micrographs = static_cast<long>(mg_indices.size());
	if (my_nr_micrographs <= 0) return;

	// CPU polishing engine: the default CPU path. It also takes over when
	// the opt-in GPU path is unavailable (no device, insufficient VRAM for
	// the Pass 1 projectors) or fails at run time (see below).
	bool cpuEngine = cpuEngineEnabled();
	bool gpuWanted = false;
#ifdef _CUDA_ENABLED
	gpuWanted = do_gpu && gpu_dev_id >= 0 && !gpu_disabled_after_fail;
#endif
	if (!gpuWanted && cpuEngine)
	{
		if (processListCpu(mdts, mg_indices, do_update_FCC))
			return;
		cpuEngine = false;
	}

	int barstep = 1;

	if (verb > 0)
	{
		std::cout << " + Performing loop over micrographs ... " << std::endl;
		if (!debug) init_progress_bar(my_nr_micrographs);
	}

	std::vector<ParFourierTransformer> fts(nr_omp_threads);

	std::vector<Image<RFLOAT>>
			tables(nr_omp_threads),
			weights0(nr_omp_threads),
			weights1(nr_omp_threads);

	if (do_update_FCC)
	{
		for (int i = 0; i < nr_omp_threads; i++)
		{
			FscHelper::initFscTable(sh_ref, fc, tables[i], weights0[i], weights1[i]);
		}
	}

	const bool use_prefetch = (!micrographHandler->saveMem && my_nr_micrographs > 1
	                           && MovieLoader::AsyncMoviePrefetcher::getMoviePrefetchMode() > 0);
	MovieLoader::AsyncMoviePrefetcher prefetcher;
	prefetcher.setRamBudget(local_mpi_ranks);
	auto enqueuePrefetchFor = [&](long next_idx)
	{
		if (!use_prefetch || next_idx < 0 || next_idx >= my_nr_micrographs)
			return;
		const long g_next = mg_indices[next_idx];
		if (mdts[g_next].numberOfObjects() > 0)
		{
			MovieLoader::AsyncMoviePrefetcher::Request req;
			if (micrographHandler->buildPrefetchRequest(
					mdts[g_next], micrographHandler->firstFrame, fc, req))
				prefetcher.enqueue(req);
		}
	};
	if (use_prefetch)
		enqueuePrefetchFor(0);

#ifdef _CUDA_ENABLED
	const int gpuCropMode = parseEnvMode012("RELION_POLISH_GPU_CROP_CC", 1);
	const int gpuPipeMode = parseEnvMode012("RELION_POLISH_GPU_PIPE", 1);
	int gpuCropRadius = cc_crop_radius;
	if (const char* envC = std::getenv("RELION_POL_CC_CROP_RADIUS"))
	{
		if (envC[0] != '\0') gpuCropRadius = std::atoi(envC);
	}
	if (gpuCropRadius < 0) gpuCropRadius = 64; // auto = 64 px
	const bool useGpuPipe = (gpuPipeMode > 0 && my_nr_micrographs > 1
	                         && (gpuPipeMode == 2 || nr_omp_threads >= 6));
	// Keep Stage 1a TIFF decoding well-fed: cropped-CC L-BFGS takes only a fraction of Stage 1a time.
	const int gpuOptThreads = useGpuPipe ? std::max(1, std::min(4, nr_omp_threads / 4)) : nr_omp_threads;
	const int gpuMainThreads = useGpuPipe ? std::max(1, nr_omp_threads - gpuOptThreads) : nr_omp_threads;
	bool gpuCropSelfChecked = false;
	bool gpuPipeSelfChecked = false;

	// In-order FCC reorder buffer (ported from PR #2) for deterministic list-order FCC accumulation
	struct GpuFccFlat
	{
		std::vector<double> d, w0, w1;
		std::string root;
		bool valid = false;
	};
	std::map<long, GpuFccFlat> pendingFcc;
	long nextFccCommit = 0;
	auto commitGpuFcc = [&](long slotIdx, GpuFccFlat&& flat)
	{
		if (slotIdx < nextFccCommit || pendingFcc.count(slotIdx) > 0) return;
		pendingFcc[slotIdx] = std::move(flat);
		while (!pendingFcc.empty() && pendingFcc.begin()->first == nextFccCommit)
		{
			GpuFccFlat& f = pendingFcc.begin()->second;
			if (f.valid) accumulateRamFcc(f.d, f.w0, f.w1, f.root);
			pendingFcc.erase(pendingFcc.begin());
			nextFccCommit++;
		}
	};

	struct GpuPipeJob
	{
		long idx = 0, g = 0;
		int ogmg = 0, pc = 0, slot = 0;
		std::string fn_root;
		bool use_vram_cache = false;
		bool used_crop = false;
		bool oob = false;
		std::vector<d2Vector> positions;
		std::vector<d2Vector> globComp;
		std::vector<std::vector<d2Vector>> initialTracks;
		std::vector<std::vector<Image<RFLOAT>>> movieCC;
		std::vector<std::vector<t2Vector<int>>> cropOrigins;
		std::vector<Complex> h_movie_raw;
		std::vector<CudaMotionParticleParams> gpu_params;
		std::vector<std::vector<d2Vector>> tracks;
		std::exception_ptr err;
	};
	std::unique_ptr<GpuPipeJob> inflightJob;
	std::thread inflightThread;
	int nextSlotToggle = 0;

	struct InflightJoinGuard
	{
		std::thread& t;
		~InflightJoinGuard() { if (t.joinable()) t.join(); }
	} joinGuard{inflightThread};
#endif

	int pctot = 0;
	long nr_done = 0;
	FileName prevdir = "";

	// Legacy Neon sequential CPU processing for a single micrograph slot (used both for
	// CPU fallback and for recovering any pipelined GPU job that failed during Stage 1b/1d).
	auto runLegacyCpuOne = [&](long oneIdx, bool allowPrefetch)
	{
		const long g_one = mg_indices[oneIdx];
		const int pc_one = mdts[g_one].numberOfObjects();
		if (pc_one == 0)
		{
#ifdef _CUDA_ENABLED
			commitGpuFcc(oneIdx, GpuFccFlat{});
#endif
			return;
		}
		const int ogmg_one = obsModel->getOpticsGroup(mdts[g_one], 0);
		const std::string fn_root_one = MotionRefiner::getOutputFileNameRoot(outPath, mdts[g_one]);
		FileName newdir_one = fn_root_one;
		newdir_one = newdir_one.beforeLastOf("/");
		if (newdir_one != prevdir)
		{
			ZIO::makeDir(newdir_one);
			prevdir = newdir_one;
		}

		std::vector<std::vector<Image<Complex>>> movie;
		std::vector<std::vector<Image<RFLOAT>>> movieCC;
		std::vector<d2Vector> positions(pc_one);
		std::vector<std::vector<d2Vector>> initialTracks(pc_one, std::vector<d2Vector>(fc));
		std::vector<d2Vector> globComp(fc);

		try
		{
			for (int p = 0; p < pc_one; p++)
			{
				mdts[g_one].getValue(EMDL_IMAGE_COORD_X, positions[p].x, p);
				mdts[g_one].getValue(EMDL_IMAGE_COORD_Y, positions[p].y, p);
			}

			movie = micrographHandler->loadMovie(
				mdts[g_one], s[ogmg_one], angpix[ogmg_one], fts,
				NULL, NULL, -1, -1,
				(allowPrefetch && use_prefetch) ? &prefetcher : NULL,
				cache_last_movie_for_recomb);
			if (allowPrefetch && use_prefetch)
				enqueuePrefetchFor(oneIdx + 1);

			micrographHandler->loadInitialTracks(
				mdts[g_one], angpix[ogmg_one], positions, initialTracks, unregGlob, globComp);

			std::vector<Image<Complex>> preds = reference->predictAll(
				mdts[g_one], *obsModel, ReferenceMap::Own, nr_omp_threads);

			if (!no_whitening)
			{
				std::vector<double> sigma2 = StackHelper::powerSpectrum(movie, nr_omp_threads);
				MotionHelper::NoiseNormLut lut;
				lut.build(s[ogmg_one], sh[ogmg_one], sigma2);

				#pragma omp parallel for num_threads(nr_omp_threads)
				for (int p = 0; p < pc_one; p++)
				{
					MotionHelper::noiseNormalize(preds[p], lut, preds[p]);
					for (int f = 0; f < fc; f++)
					{
						MotionHelper::noiseNormalize(movie[p][f], lut, movie[p][f]);
					}
				}
			}

			movieCC = MotionHelper::movieCC(movie, preds, damageWeights[ogmg_one], cc_pad, nr_omp_threads);

			// Free movie immediately when FCC will not be updated!
			if (!do_update_FCC)
			{
				movie.clear();
				movie.shrink_to_fit();
			}

			finalizeInitialTracksFromCC(mdts[g_one], ogmg_one, movieCC, initialTracks, globComp);
		}
		catch (RelionError e)
		{
			std::string mgName;
			mdts[g_one].getValue(EMDL_MICROGRAPH_NAME, mgName, 0);

			std::cerr << " - Warning: unable to load raw movie frames for " << mgName << ". "
			          << " Possible reasons include lack of the metadata STAR file, "
			          << "the gain reference and/or the movie." << std::endl;
#ifdef _CUDA_ENABLED
			commitGpuFcc(oneIdx, GpuFccFlat{});
#endif
			return;
		}

		pctot += pc_one;

		const double sig_vel_px = normalizeSigVel(sig_vel, angpix[ogmg_one]);
		const double sig_acc_px = normalizeSigAcc(sig_acc, angpix[ogmg_one]);
		const double sig_div_px = normalizeSigDiv(sig_div, angpix[ogmg_one]);

		std::vector<std::vector<gravis::d2Vector>> tracks;
		if (pc_one > 1)
		{
			tracks = optimize(
				movieCC, initialTracks,
				sig_vel_px, sig_acc_px, sig_div_px,
				positions, globComp);
		}
		else
		{
			tracks = initialTracks;
		}

		// Free movieCC immediately after L-BFGS before updateFCC!
		movieCC.clear();
		movieCC.shrink_to_fit();

		bool hasNaNs = false;
		for (int p = 0; p < pc_one; p++)
		for (int f = 0; f < fc; f++)
		{
			if (!(tracks[p][f].x == tracks[p][f].x)
			 || !(tracks[p][f].y == tracks[p][f].y))
			{
				tracks[p][f] = d2Vector(0.0, 0.0);
				hasNaNs = true;
			}
		}

		if (hasNaNs)
		{
			std::cerr << "NaNs detected in " << fn_root_one
			          << "! Please inspect this movie." << std::endl;
		}

		if (do_update_FCC)
		{
			updateFCC(movie, tracks, mdts[g_one], tables, weights0, weights1);
			writeFCC(tables, weights0, weights1, fn_root_one);

			for (int i = 0; i < nr_omp_threads; i++)
			{
				tables[i].data.initZeros();
				weights0[i].data.initZeros();
				weights1[i].data.initZeros();
			}
		}

		writeTracks(tracks, angpix[ogmg_one], positions, fn_root_one, 30.0);
#ifdef _CUDA_ENABLED
		commitGpuFcc(oneIdx, GpuFccFlat{});
#endif
		nr_done++;

		if (!debug && verb > 0 && nr_done % barstep == 0)
		{
			progress_bar(nr_done);
		}
	};

#ifdef _CUDA_ENABLED
	// Drain the background CPU optimize() job, run OOB full-CC retry if needed, run GPU Stage 1d,
	// write tracks/FCC files, and commit FCC in strict list order (ONLY when ok == true).
	auto finishInflightJob = [&](long* outFailedIdx) -> bool
	{
		if (outFailedIdx) *outFailedIdx = -1;
		if (inflightThread.joinable()) inflightThread.join();
		if (!inflightJob) return true;

		std::unique_ptr<GpuPipeJob> job = std::move(inflightJob);
		if (job->err) std::rethrow_exception(job->err);

		const int pc = job->pc;
		const int ogmg = job->ogmg;
		bool ok = true;

		if (job->used_crop && job->oob)
		{
			if (verb > 0)
			{
				std::cerr << " - GPU Pass 1: cropped CC hit boundary on micrograph " << job->g
				          << "; retrying with full CC map." << std::endl;
			}
			job->movieCC.clear();
			job->movieCC.shrink_to_fit();

			// Ensure shared ctx->d_dmg holds job->ogmg's damage weights (slot 1-s may have
			// uploaded a different optics group's weights while this job was optimizing on CPU).
			const size_t n2d_retry = static_cast<size_t>(s[ogmg]) * static_cast<size_t>(sh[ogmg]);
			std::vector<double> h_dmg_retry(static_cast<size_t>(fc) * n2d_retry);
			for (int f = 0; f < fc; f++)
			{
				const RFLOAT* src = MULTIDIM_ARRAY(damageWeights[ogmg][f].data);
				double* dst = h_dmg_retry.data() + static_cast<size_t>(f) * n2d_retry;
				for (size_t k = 0; k < n2d_retry; k++) dst[k] = static_cast<double>(src[k]);
			}
			ok = cudaMotionPass1SetDamageWeights(gpu_ctx, ogmg, h_dmg_retry.data(), fc);

			if (ok)
			{
				const int s2 = gpu_ctx_s2;
				std::vector<std::vector<Image<RFLOAT>>> fullCC(pc);
				std::vector<RFLOAT*> full_ptrs(static_cast<size_t>(pc) * static_cast<size_t>(fc));
				for (int p = 0; p < pc; p++)
				{
					fullCC[p].resize(fc);
					for (int f = 0; f < fc; f++)
					{
						fullCC[p][f].data.resizeNoCp(1, 1, s2, s2);
						fullCC[p][f].data.xinit = 0;
						fullCC[p][f].data.yinit = 0;
						full_ptrs[static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f)] =
							MULTIDIM_ARRAY(fullCC[p][f].data);
					}
				}

				ok = cudaMotionPass1RunStage1b(
					gpu_ctx, job->gpu_params.data(), no_whitening,
					job->use_vram_cache ? NULL : job->h_movie_raw.data(),
					full_ptrs.data(), 0, NULL, job->slot);

				if (ok)
				{
					const double sv = normalizeSigVel(sig_vel, angpix[ogmg]);
					const double sa = normalizeSigAcc(sig_acc, angpix[ogmg]);
					const double sd = normalizeSigDiv(sig_div, angpix[ogmg]);
					job->tracks = optimize(fullCC, job->initialTracks, sv, sa, sd, job->positions, job->globComp);
				}
			}
		}

		// RELION_POLISH_GPU_PIPE=2: cross-check pipelined tracks (computed with gpuOptThreads)
		// against synchronous full-thread optimizeInternal on the same movieCC before freeing it!
		if (ok && gpuPipeMode == 2 && !gpuPipeSelfChecked && pc > 1 && !job->movieCC.empty())
		{
			const double sv = normalizeSigVel(sig_vel, angpix[ogmg]);
			const double sa = normalizeSigAcc(sig_acc, angpix[ogmg]);
			const double sd = normalizeSigDiv(sig_div, angpix[ogmg]);
			bool oobSync = false;
			std::vector<std::vector<d2Vector>> syncTracks = optimizeInternal(
				job->movieCC, job->initialTracks, sv, sa, sd, job->positions, job->globComp,
				nr_omp_threads, job->used_crop ? &job->cropOrigins : NULL, &oobSync);
			double maxTrDiff = 0.0;
			for (int p = 0; p < pc; p++)
			for (int f = 0; f < fc; f++)
			{
				const double d = std::hypot(job->tracks[p][f].x - syncTracks[p][f].x,
				                            job->tracks[p][f].y - syncTracks[p][f].y);
				if (!std::isfinite(d) || d > maxTrDiff) maxTrDiff = d;
			}
			std::printf(" + [GPU_PIPE=2 self-check] movie=%ld slot=%d optThreads=%d/%d maxTrackDiff=%.3e px\n",
			            job->g, job->slot, gpuOptThreads, nr_omp_threads, maxTrDiff);
			std::fflush(stdout);
			if (!std::isfinite(maxTrDiff) || maxTrDiff > 1e-12)
			{
				REPORT_ERROR_STR("RELION_POLISH_GPU_PIPE=2 self-check FAILED: maxTrackDiff=" << maxTrDiff);
			}
			gpuPipeSelfChecked = true;
		}

		// Free movieCC before Stage 1d
		job->movieCC.clear();
		job->movieCC.shrink_to_fit();

		bool hasNaNs = false;
		for (int p = 0; p < pc; p++)
		for (int f = 0; f < fc; f++)
		{
			if (!(job->tracks[p][f].x == job->tracks[p][f].x) || !(job->tracks[p][f].y == job->tracks[p][f].y))
			{
				job->tracks[p][f] = d2Vector(0.0, 0.0);
				hasNaNs = true;
			}
		}
		if (hasNaNs)
		{
			std::cerr << "NaNs detected in " << job->fn_root
			          << "! Please inspect this movie." << std::endl;
		}

		GpuFccFlat flat;
		if (ok && do_update_FCC)
		{
			for (int p = 0; p < pc; p++)
				job->gpu_params[p].half_idx = 1 - job->gpu_params[p].half_idx; // Opposite

			std::vector<double> h_tracks_xy(static_cast<size_t>(pc) * static_cast<size_t>(fc) * 2);
			for (int p = 0; p < pc; p++)
			for (int f = 0; f < fc; f++)
			{
				const size_t k = (static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f)) * 2;
				h_tracks_xy[k]     = job->tracks[p][f].x;
				h_tracks_xy[k + 1] = job->tracks[p][f].y;
			}

			const double scale_fcc = (s_ref * angpix_ref) / (s[ogmg] * angpix[ogmg]);
			const size_t fcc_elems = static_cast<size_t>(fc) * static_cast<size_t>(sh_ref);
			flat.d.assign(fcc_elems, 0.0);
			flat.w0.assign(fcc_elems, 0.0);
			flat.w1.assign(fcc_elems, 0.0);

			ok = cudaMotionPass1RunStage1d(
				gpu_ctx, job->gpu_params.data(), h_tracks_xy.data(),
				scale_fcc, sh_ref, no_whitening,
				job->use_vram_cache ? NULL : job->h_movie_raw.data(),
				flat.d.data(), flat.w0.data(), flat.w1.data(), job->slot);

			if (ok)
			{
				writeFCCFiles(flat.d, flat.w0, flat.w1, job->fn_root);
				flat.root = job->fn_root;
				flat.valid = true;
			}
		}

		if (ok)
		{
			writeTracks(job->tracks, angpix[ogmg], job->positions, job->fn_root, 30.0);
			commitGpuFcc(job->idx, std::move(flat));
			nr_done++;
			if (!debug && verb > 0 && nr_done % barstep == 0)
			{
				progress_bar(nr_done);
			}
			return true;
		}

		// Do NOT commit an empty FCC slot on failure; caller will recover job->idx on CPU!
		if (outFailedIdx) *outFailedIdx = job->idx;
		return false;
	};

	// Drain any prior pipelined GPU job; if Stage 1b/1d failed, disable GPU and recover
	// that exact micrograph on CPU so no micrograph is ever dropped.
	auto drainInflightAndRecover = [&]() -> bool
	{
		if (!inflightJob) return true;
		long failedIdx = -1;
		if (finishInflightJob(&failedIdx)) return true;
		if (verb > 0)
		{
			std::cout << " + GPU Pass 1 runtime error on micrograph " << mg_indices[failedIdx]
			          << "; recovering on multi-threaded CPU." << std::endl;
		}
		releaseGpu();
		gpu_disabled_after_fail = true;
		runLegacyCpuOne(failedIdx, false);
		return false;
	};
	// Hoisted decoded-frame ring (eliminates multi-GiB mmap/page-fault churn per movie)
	std::vector<std::vector<float>> gpu_batch_frames[2];
#endif

	for (long idx = 0; idx < my_nr_micrographs; idx++)
	{
		const long g = mg_indices[idx];

		// Abort cleanly (joining inflight thread & stopping async prefetcher first)
		if (pipeline_control_check_abort_job())
		{
#ifdef _CUDA_ENABLED
			if (inflightThread.joinable()) inflightThread.join();
			inflightJob.reset();
#endif
			prefetcher.stop();
			abortMotionJobCleanly();
		}

		// Prefetch for idx+1 is enqueued strictly AFTER openMovieStream(idx) calls take(idx)
		// so the worker never evicts ready_ before movie idx consumes it.

		const int pc = mdts[g].numberOfObjects();
		if (pc == 0)
		{
#ifdef _CUDA_ENABLED
			commitGpuFcc(idx, GpuFccFlat{});
#endif
			continue;
		}

		if (debug)
		{
			std::cout << g << "/" << mg_indices.back() << " (" << pc << " particles)" << std::endl;
		}

		// optics group representative of this micrograph
		// (only the pixel and box sizes have to be identical)
		const int ogmg = obsModel->getOpticsGroup(mdts[g], 0);

		if (!obsModel->allPixelAndBoxSizesIdentical(mdts[g]))
		{
			std::cerr << "WARNING: varying pixel or box sizes detected in "
					  << MotionRefiner::getOutputFileNameRoot(outPath, mdts[g])
					  << " - skipping micrograph." << std::endl;
#ifdef _CUDA_ENABLED
			commitGpuFcc(idx, GpuFccFlat{});
#endif
			continue;
		}

		if (!all_groups && !obsModel->containsGroup(mdts[g], group))
		{
#ifdef _CUDA_ENABLED
			commitGpuFcc(idx, GpuFccFlat{});
#endif
			continue;
		}

		// Make sure output directory exists (fix stock missing prevdir = newdir!)
		FileName newdir = MotionRefiner::getOutputFileNameRoot(outPath, mdts[g]);
		newdir = newdir.beforeLastOf("/");

		if (debug)
		{
			std::string mgName;
			mdts[g].getValue(EMDL_MICROGRAPH_NAME, mgName, 0);

			std::cout << "    movie = " << mgName << std::endl;
		}

		if (newdir != prevdir)
		{
			ZIO::makeDir(newdir);
			prevdir = newdir;
		}

		std::string fn_root = MotionRefiner::getOutputFileNameRoot(outPath, mdts[g]);

		bool handled_on_gpu = false;
#ifdef _CUDA_ENABLED
		// If geometry changed and would recreate gpu_ctx, drain any inflight job first!
		if (inflightJob)
		{
			const int s_chk = s[ogmg];
			const int s2_chk = static_cast<int>(cc_pad * s_chk);
			const int sqMg_chk = 2 * static_cast<int>(0.5 * s_chk * angpix[ogmg] / micrographHandler->movie_angpix + 0.5);
			if (gpu_ctx == NULL || gpu_ctx_sqMg != sqMg_chk || gpu_ctx_s != s_chk || gpu_ctx_s2 != s2_chk || gpu_ctx_fc != fc)
			{
				drainInflightAndRecover();
			}
		}

		if (ensureGpuPass1Context(ogmg))
		{
			const bool pipeThisMg = useGpuPipe
				&& (gpuPipeMode == 2 || cudaMotionPass1CanUseTwoVramSlots(gpu_ctx, pc, fc));
			if (!pipeThisMg && inflightJob)
			{
				drainInflightAndRecover();
			}
			const int curSlot = pipeThisMg ? nextSlotToggle : 0;
			const int numSlots = pipeThisMg ? 2 : 1;
			const int stage1aThreads = inflightJob ? gpuMainThreads : nr_omp_threads;

			auto job = std::unique_ptr<GpuPipeJob>(new GpuPipeJob());
			job->idx = idx;
			job->g = g;
			job->ogmg = ogmg;
			job->pc = pc;
			job->slot = curSlot;
			job->fn_root = fn_root;
			job->positions.resize(pc);
			for (int p = 0; p < pc; p++)
			{
				mdts[g].getValue(EMDL_IMAGE_COORD_X, job->positions[p].x, p);
				mdts[g].getValue(EMDL_IMAGE_COORD_Y, job->positions[p].y, p);
			}

			job->initialTracks.assign(pc, std::vector<d2Vector>(fc));
			job->globComp.assign(fc, d2Vector(0.0, 0.0));
			bool movie_io_failed = false;
			bool gpu_ok = true;

			try
			{
				MovieLoader::MovieStreamSession session;
				micrographHandler->openMovieStream(
					mdts[g], micrographHandler->firstFrame, fc,
					session, stage1aThreads, NULL, true,
					use_prefetch ? &prefetcher : NULL);
				enqueuePrefetchFor(idx + 1);

				micrographHandler->loadInitialTracks(
					mdts[g], angpix[ogmg], job->positions, job->initialTracks, unregGlob, job->globComp);

				if (!cudaMotionPass1BeginMicrograph(
						gpu_ctx, pc, fc, false, job->use_vram_cache, curSlot, numSlots))
				{
					gpu_ok = false;
				}
				else
				{
					const int s_box = s[ogmg];
					const int sh_box = sh[ogmg];
					const int sqMg = gpu_ctx_sqMg;
					const size_t n2d = static_cast<size_t>(s_box) * static_cast<size_t>(sh_box);
					if (!job->use_vram_cache)
					{
						job->h_movie_raw.resize(static_cast<size_t>(pc) * static_cast<size_t>(fc) * n2d);
					}

					SpaExtraction::ParticleCoordCache coords;
					coords.init(mdts[g], s_box, angpix[ogmg],
					            micrographHandler->coords_angpix, micrographHandler->movie_angpix, -1.0);

					const int w0 = static_cast<int>(session.getWidth());
					const int h0 = static_cast<int>(session.getHeight());
					const int raw_batch_sz = std::max(1, std::min(session.getBatchSize(), fc));
					const bool async_polish = (getPolishGpuAsyncMode() >= 1);
					const bool overlap_decode = async_polish && !micrographHandler->saveMem
					                         && fc > 1 && stage1aThreads >= 2;
					// Account for the 2-slot double-buffered frame ring (gpu_batch_frames[2]):
					// on 11K super-res movies (~380 MiB/frame), halve raw_batch_sz so 2 rings fit
					// comfortably within MovieLoader's per-rank RAM budget.
					const int max_ring_batch = std::max(1, raw_batch_sz / 2);
					const int batch_sz = overlap_decode
						? std::max(1, std::min(std::min(raw_batch_sz, 4), max_ring_batch))
						: raw_batch_sz;
					const int nt_extract = overlap_decode
						? std::max(1, std::min(8, stage1aThreads / 4))
						: stage1aThreads;
					const int nt_decode = overlap_decode
						? std::max(1, stage1aThreads - nt_extract)
						: stage1aThreads;
					const size_t sq_pix = static_cast<size_t>(sqMg) * static_cast<size_t>(sqMg);

					auto feedDecodedBatch = [&](int f0, int cnt, const std::vector<std::vector<float>>& frames)
					{
						for (int bf = 0; bf < cnt && gpu_ok; bf++)
						{
							const int f = f0 + bf;
							const float* frame_ptr = frames[bf].data();

							for (int p0 = 0; p0 < pc && gpu_ok; p0 += gpu_batch_p)
							{
								const int n_p = std::min(gpu_batch_p, pc - p0);
								float* h_pin = cudaMotionPass1AcquirePatchBuf(gpu_ctx);
								if (h_pin == NULL)
								{
									gpu_ok = false;
									break;
								}
								#pragma omp parallel for schedule(static) num_threads(nt_extract) if(nt_extract > 1 && n_p > 1)
								for (int bi = 0; bi < n_p; bi++)
								{
									const int p = p0 + bi;
									SpaExtraction::extractPatchF32(
										frame_ptr, w0, h0,
										coords.x0_base[p], coords.y0_base[p],
										sqMg, h_pin + static_cast<size_t>(bi) * sq_pix);
								}
								if (!cudaMotionPass1Stage1aBatch(
										gpu_ctx, f, p0, n_p,
										job->use_vram_cache ? NULL : job->h_movie_raw.data(),
										curSlot))
								{
									gpu_ok = false;
								}
							}
						}
					};

					if (overlap_decode && fc > batch_sz)
					{
						int cur_buf = 0;
						std::thread decode_thr;
						std::exception_ptr decode_exc = nullptr;
						struct JoinGuard {
							std::thread& t;
							~JoinGuard() { if (t.joinable()) t.join(); }
						} join_guard{decode_thr};

						// Decode first batch synchronously (using full stage1aThreads for minimal cold start)
						const int first_cnt = std::min(batch_sz, fc);
						session.readBatch(0, first_cnt, gpu_batch_frames[cur_buf], stage1aThreads);

						for (int f0 = 0; f0 < fc && gpu_ok; f0 += batch_sz)
						{
							const int cnt = std::min(batch_sz, fc - f0);
							const int next_f0 = f0 + batch_sz;
							const int next_buf = cur_buf ^ 1;
							const bool has_next = (next_f0 < fc);

							if (has_next)
							{
								const int next_cnt = std::min(batch_sz, fc - next_f0);
								decode_exc = nullptr;
								decode_thr = std::thread([&, next_f0, next_cnt, next_buf]() {
									try
									{
										session.readBatch(next_f0, next_cnt, gpu_batch_frames[next_buf], nt_decode);
									}
									catch (...)
									{
										decode_exc = std::current_exception();
									}
								});
							}

							feedDecodedBatch(f0, cnt, gpu_batch_frames[cur_buf]);

							if (decode_thr.joinable())
								decode_thr.join();
							if (decode_exc)
								std::rethrow_exception(decode_exc);
							cur_buf = next_buf;
						}
					}
					else
					{
						for (int f0 = 0; f0 < fc && gpu_ok; f0 += batch_sz)
						{
							const int cnt = std::min(batch_sz, fc - f0);
							session.readBatch(f0, cnt, gpu_batch_frames[0]);
							feedDecodedBatch(f0, cnt, gpu_batch_frames[0]);
						}
					}

					if (cache_last_movie_for_recomb)
					{
						micrographHandler->cacheMovieFromSession(session);
					}
					session.close();
				}
			}
			catch (RelionError e)
			{
				if (e.msg.find("self-check FAILED") != std::string::npos)
					throw;
				std::string mgName;
				mdts[g].getValue(EMDL_MICROGRAPH_NAME, mgName, 0);

				std::cerr << " - Warning: unable to load raw movie frames for " << mgName << ". "
				          << " Possible reasons include lack of the metadata STAR file, "
				          << "the gain reference and/or the movie." << std::endl;
				movie_io_failed = true;
			}

			if (movie_io_failed)
			{
				commitGpuFcc(idx, GpuFccFlat{});
				continue;
			}

			if (gpu_ok)
			{
				gpu_ok = cudaMotionPass1FinishStage1a(gpu_ctx, no_whitening, NULL, NULL, curSlot);
			}

			// Upload/cache damage weights for ogmg
			if (gpu_ok)
			{
				const size_t n2d = static_cast<size_t>(s[ogmg]) * static_cast<size_t>(sh[ogmg]);
				std::vector<double> h_dmg_flat(static_cast<size_t>(fc) * n2d);
				for (int f = 0; f < fc; f++)
				{
					const RFLOAT* src = MULTIDIM_ARRAY(damageWeights[ogmg][f].data);
					double* dst = h_dmg_flat.data() + static_cast<size_t>(f) * n2d;
					for (size_t k = 0; k < n2d; k++) dst[k] = static_cast<double>(src[k]);
				}
				gpu_ok = cudaMotionPass1SetDamageWeights(gpu_ctx, ogmg, h_dmg_flat.data(), fc);
			}

			// Prepare particle params for Own (Stage 1b) and later Opposite (Stage 1d)
			if (gpu_ok)
			{
				const int s_box = s[ogmg];
				const int s2 = gpu_ctx_s2;
				const int s_ref_proj = reference->projectors[0].ori_size;
				const double pad = reference->projectors[0].padding_factor;
				const double ap_ref = reference->angpix;

				job->gpu_params.resize(pc);
				#pragma omp parallel for schedule(static) num_threads(stage1aThreads) if(stage1aThreads > 1 && pc >= 8)
				for (int p = 0; p < pc; p++)
				{
					const int og = obsModel->getOpticsGroup(mdts[g], p);
					const double ap = obsModel->getPixelSize(og);

					int randSubset = 1;
					mdts[g].getValue(EMDL_PARTICLE_RANDOM_SUBSET, randSubset, p);

					double xoff = 0.0, yoff = 0.0;
					mdts[g].getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xoff, p);
					mdts[g].getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, yoff, p);
					xoff /= ap;
					yoff /= ap;
					// Exact match to shiftImageInFourierTransform(..., s_box, s_box/2 - xoff, s_box/2 - yoff)
					const double xshift = (xoff - static_cast<double>(s_box / 2)) / static_cast<double>(s_box);
					const double yshift = (yoff - static_cast<double>(s_box / 2)) / static_cast<double>(s_box);

					double rot = 0.0, tilt = 0.0, psi = 0.0;
					mdts[g].getValue(EMDL_ORIENT_ROT, rot, p);
					mdts[g].getValue(EMDL_ORIENT_TILT, tilt, p);
					mdts[g].getValue(EMDL_ORIENT_PSI, psi, p);

					Matrix2D<RFLOAT> A3D;
					Euler_angles2matrix(rot, tilt, psi, A3D);
					A3D = obsModel->applyAnisoMag(A3D, og);
					A3D = obsModel->applyScaleDifference(A3D, og, s_ref_proj, ap_ref);
					Matrix2D<RFLOAT> Ainv = A3D.inv() * static_cast<RFLOAT>(pad);

					CudaMotionParticleParams& pp = job->gpu_params[p];
					pp.a00 = Ainv(0, 0); pp.a01 = Ainv(0, 1);
					pp.a10 = Ainv(1, 0); pp.a11 = Ainv(1, 1);
					pp.a20 = Ainv(2, 0); pp.a21 = Ainv(2, 1);
					pp.twopi_xshift = 2.0 * PI * xshift;
					pp.twopi_yshift = 2.0 * PI * yshift;
					pp.has_shift = !(ABS(xshift) < XMIPP_EQUAL_ACCURACY && ABS(yshift) < XMIPP_EQUAL_ACCURACY) ? 1 : 0;
					pp.half_idx = randSubset - 1; // Own
					pp.og_idx = og;
					pp.ctf_corrected = obsModel->getCtfCorrected(og) ? 1 : 0;
					pp.ctf_premultiplied = obsModel->getCtfPremultiplied(og) ? 1 : 0;
					pp._pad0 = 0;

					if (!pp.ctf_corrected)
					{
						CTF ctf;
						ctf.readByGroup(mdts[g], obsModel, p);
						const double K1 = ctf.getK1();
						pp.K1_Axx = K1 * ctf.getAxx();
						pp.K1_2Axy = 2.0 * K1 * ctf.getAxy();
						pp.K1_Ayy = K1 * ctf.getAyy();
						pp.K2 = ctf.getK2();
						pp.gamma_const = -ctf.getK5() - ctf.getK3();
						pp.K4 = ctf.getK4();
						pp.scale = ctf.scale;
						pp.dose = ctf.dose;
						pp.inv_s_angpix = 1.0 / (static_cast<double>(s_box) * ap);
					}
					else
					{
						pp.K1_Axx = pp.K1_2Axy = pp.K1_Ayy = pp.K2 = pp.gamma_const = pp.K4 = 0.0;
						pp.scale = 1.0; pp.dose = -1.0; pp.inv_s_angpix = 1.0;
					}
				}

				const bool canCropGpu = (gpuCropMode > 0)
					&& (gpuCropRadius > 0)
					&& (2 * gpuCropRadius + 1 < s2)
					&& !global_init
					&& (static_cast<int>(job->initialTracks.size()) == pc)
					&& !globOff
					&& !diag;
				const int cropDim = canCropGpu ? (2 * gpuCropRadius + 1) : 0;
				const int ccDim = canCropGpu ? cropDim : s2;
				job->used_crop = canCropGpu;

				std::vector<int> h_crop_origins_xy;
				if (canCropGpu)
				{
					job->cropOrigins.assign(pc, std::vector<t2Vector<int>>(fc));
					h_crop_origins_xy.resize(static_cast<size_t>(pc) * static_cast<size_t>(fc) * 2);
					for (int p = 0; p < pc; p++)
					for (int f = 0; f < fc; f++)
					{
						const int cx = static_cast<int>(std::llround(cc_pad * (job->initialTracks[p][f].x + job->globComp[f].x)));
						const int cy = static_cast<int>(std::llround(cc_pad * (job->initialTracks[p][f].y + job->globComp[f].y)));
						const int ox = cx - gpuCropRadius;
						const int oy = cy - gpuCropRadius;
						job->cropOrigins[p][f] = t2Vector<int>(ox, oy);
						const size_t pf = static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f);
						h_crop_origins_xy[pf * 2]     = ox;
						h_crop_origins_xy[pf * 2 + 1] = oy;
					}
				}

				job->movieCC.resize(pc);
				std::vector<RFLOAT*> cc_ptrs(static_cast<size_t>(pc) * static_cast<size_t>(fc));
				for (int p = 0; p < pc; p++)
				{
					job->movieCC[p].resize(fc);
					for (int f = 0; f < fc; f++)
					{
						job->movieCC[p][f].data.resizeNoCp(1, 1, ccDim, ccDim);
						job->movieCC[p][f].data.xinit = 0;
						job->movieCC[p][f].data.yinit = 0;
						cc_ptrs[static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f)] =
							MULTIDIM_ARRAY(job->movieCC[p][f].data);
					}
				}

				gpu_ok = cudaMotionPass1RunStage1b(
					gpu_ctx, job->gpu_params.data(), no_whitening,
					job->use_vram_cache ? NULL : job->h_movie_raw.data(),
					cc_ptrs.data(),
					cropDim, canCropGpu ? h_crop_origins_xy.data() : NULL,
					curSlot);

				// RELION_POLISH_GPU_CROP_CC=2: bit-exact CC patch check + trajectory parity vs full GPU CC!
				if (gpu_ok && canCropGpu && gpuCropMode == 2 && !gpuCropSelfChecked)
				{
					std::vector<std::vector<Image<RFLOAT>>> fullCC(pc);
					std::vector<RFLOAT*> full_ptrs(static_cast<size_t>(pc) * static_cast<size_t>(fc));
					for (int p = 0; p < pc; p++)
					{
						fullCC[p].resize(fc);
						for (int f = 0; f < fc; f++)
						{
							fullCC[p][f].data.resizeNoCp(1, 1, s2, s2);
							fullCC[p][f].data.xinit = 0;
							fullCC[p][f].data.yinit = 0;
							full_ptrs[static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f)] =
								MULTIDIM_ARRAY(fullCC[p][f].data);
						}
					}
					if (!cudaMotionPass1RunStage1b(
							gpu_ctx, job->gpu_params.data(), no_whitening,
							job->use_vram_cache ? NULL : job->h_movie_raw.data(),
							full_ptrs.data(), 0, NULL, curSlot))
					{
						REPORT_ERROR("RELION_POLISH_GPU_CROP_CC=2 self-check: full Stage 1b failed");
					}

					double maxPatchDiff = 0.0;
					long long badPix = 0;
					for (int p = 0; p < pc; p++)
					for (int f = 0; f < fc; f++)
					{
						const int ox = job->cropOrigins[p][f].x;
						const int oy = job->cropOrigins[p][f].y;
						for (int ly = 0; ly < cropDim; ly++)
						{
							const int sy = INTERPOL_WRAP(oy + ly, s2);
							for (int lx = 0; lx < cropDim; lx++)
							{
								const int sx = INTERPOL_WRAP(ox + lx, s2);
								const double cVal = static_cast<double>(job->movieCC[p][f](ly, lx));
								const double fVal = static_cast<double>(fullCC[p][f](sy, sx));
								const double diff = std::abs(cVal - fVal);
								if (!(diff == 0.0)) badPix++;
								if (!std::isfinite(diff) || diff > maxPatchDiff) maxPatchDiff = diff;
							}
						}
					}

					double maxTrDiff = 0.0;
					bool oobChk = false;
					if (pc > 1)
					{
						// Drain any overlapped background CPU optimize() thread before spawning full-width self-check
						if (inflightJob)
						{
							if (!drainInflightAndRecover())
							{
								gpu_ok = false;
							}
						}
						const double sv = normalizeSigVel(sig_vel, angpix[ogmg]);
						const double sa = normalizeSigAcc(sig_acc, angpix[ogmg]);
						const double sd = normalizeSigDiv(sig_div, angpix[ogmg]);
						auto trCrop = optimizeInternal(
							job->movieCC, job->initialTracks, sv, sa, sd, job->positions, job->globComp,
							nr_omp_threads, &job->cropOrigins, &oobChk);
						auto trFull = optimize(
							fullCC, job->initialTracks, sv, sa, sd, job->positions, job->globComp, nr_omp_threads);
						for (int p = 0; p < pc; p++)
						for (int f = 0; f < fc; f++)
						{
							const double d = std::hypot(trCrop[p][f].x - trFull[p][f].x,
							                            trCrop[p][f].y - trFull[p][f].y);
							if (!std::isfinite(d) || d > maxTrDiff) maxTrDiff = d;
						}
					}

					std::printf(" + [GPU_CROP_CC=2 self-check] movie=%ld s2=%d cropDim=%d badPix=%lld maxPatchDiff=%.3e maxTrackDiff=%.3e px oob=%d\n",
					            g, s2, cropDim, badPix, maxPatchDiff, maxTrDiff, oobChk ? 1 : 0);
					std::fflush(stdout);
					if (badPix > 0 || !std::isfinite(maxPatchDiff) || (!oobChk && maxTrDiff > 1e-3))
					{
						REPORT_ERROR_STR("RELION_POLISH_GPU_CROP_CC=2 self-check FAILED: badPix=" << badPix
						                 << " maxPatchDiff=" << maxPatchDiff << " maxTrackDiff=" << maxTrDiff);
					}
					gpuCropSelfChecked = true;
				}
			}

			if (gpu_ok)
			{
				if (!job->used_crop)
				{
					finalizeInitialTracksFromCC(mdts[g], ogmg, job->movieCC, job->initialTracks, job->globComp);
				}

				pctot += pc;

				// Harvest previous overlapped CPU optimize() job (and run its GPU Stage 1d + in-order FCC commit)
				if (inflightJob)
				{
					if (!drainInflightAndRecover())
					{
						gpu_ok = false;
					}
				}

				if (gpu_ok)
				{
					const double sv = normalizeSigVel(sig_vel, angpix[ogmg]);
					const double sa = normalizeSigAcc(sig_acc, angpix[ogmg]);
					const double sd = normalizeSigDiv(sig_div, angpix[ogmg]);

					if (pipeThisMg)
					{
						// Hand off CPU optimize() to background thread while GPU moves on to micrograph g+1!
						inflightJob = std::move(job);
						GpuPipeJob* rawJob = inflightJob.get();
						nextSlotToggle = 1 - curSlot;
						inflightThread = std::thread([this, rawJob, sv, sa, sd, gpuOptThreads]()
						{
							try
							{
								if (rawJob->pc > 1)
								{
									rawJob->tracks = optimizeInternal(
										rawJob->movieCC, rawJob->initialTracks,
										sv, sa, sd, rawJob->positions, rawJob->globComp,
										gpuOptThreads,
										rawJob->used_crop ? &rawJob->cropOrigins : NULL,
										&rawJob->oob);
								}
								else
								{
									rawJob->tracks = rawJob->initialTracks;
								}
							}
							catch (...)
							{
								rawJob->err = std::current_exception();
							}
						});
						handled_on_gpu = true;
					}
					else
					{
						// Synchronous GPU Pass 1 (RELION_POLISH_GPU_PIPE=0 or single micrograph)
						if (pc > 1)
						{
							job->tracks = job->used_crop
								? optimizeInternal(job->movieCC, job->initialTracks, sv, sa, sd,
								                   job->positions, job->globComp, nr_omp_threads,
								                   &job->cropOrigins, &job->oob)
								: optimize(job->movieCC, job->initialTracks, sv, sa, sd,
								           job->positions, job->globComp, nr_omp_threads);
						}
						else
						{
							job->tracks = job->initialTracks;
						}
						inflightJob = std::move(job);
						if (finishInflightJob(NULL))
						{
							handled_on_gpu = true;
						}
					}
				}
			}

			if (!handled_on_gpu)
			{
				if (inflightJob) drainInflightAndRecover();
				if (!gpu_disabled_after_fail)
				{
					if (verb > 0)
					{
						std::cout << " + GPU Pass 1 runtime error; falling back to multi-threaded CPU." << std::endl;
					}
					releaseGpu();
					gpu_disabled_after_fail = true;
				}
			}
		}
#endif

		if (!handled_on_gpu && cpuEngine)
		{
#ifdef _CUDA_ENABLED
			if (inflightJob) drainInflightAndRecover();
#endif
			// hand this and all remaining micrographs to the CPU engine
			prefetcher.stop();
			if (verb > 0)
			{
				std::cout << "\n + GPU Pass 1 unavailable; the CPU engine processes the remaining "
				          << (my_nr_micrographs - idx) << " micrograph(s)." << std::endl;
			}
			releaseGpu();
			gpu_disabled_after_fail = true;
			const std::vector<long> rest(mg_indices.begin() + idx, mg_indices.end());
			if (processListCpu(mdts, rest, do_update_FCC))
				return;
			cpuEngine = false;
		}

		if (!handled_on_gpu)
		{
#ifdef _CUDA_ENABLED
			if (inflightJob) drainInflightAndRecover();
#endif
			runLegacyCpuOne(idx, true);
		}
	}

#ifdef _CUDA_ENABLED
	if (inflightJob)
	{
		drainInflightAndRecover();
	}
	if (gpuPipeMode == 2 && (!pendingFcc.empty() || nextFccCommit != my_nr_micrographs))
	{
		REPORT_ERROR_STR("RELION_POLISH_GPU_PIPE=2 self-check FAILED: pendingFcc.size()=" << pendingFcc.size()
		                 << " nextFccCommit=" << nextFccCommit << " expected=" << my_nr_micrographs);
	}
#endif

	prefetcher.stop();

	if (!debug && verb > 0)
	{
		progress_bar(my_nr_micrographs);
	}
}

void MotionEstimator::finalizeInitialTracksFromCC(
		const MetaDataTable& mdt,
		int ogmg,
		const std::vector<std::vector<Image<RFLOAT>>>& movieCC,
		std::vector<std::vector<d2Vector>>& myInitialTracks,
		std::vector<d2Vector>& myGlobComp)
{
	const int pc = static_cast<int>(mdt.numberOfObjects());

	if (global_init || myInitialTracks.size() == 0)
	{
		std::vector<Image<RFLOAT>> ccSum = MotionHelper::addCCs(movieCC);
		std::vector<gravis::d2Vector> globTrack = MotionHelper::getGlobalTrack(ccSum, cc_pad);
		std::vector<gravis::d2Vector> globOffsets;

		if (!globOff)
		{
			globOffsets = std::vector<d2Vector>(pc, d2Vector(0,0));
		}
		else
		{
			std::vector<std::vector<gravis::d2Vector>> initTracksTmp(pc, globTrack);

			globOffsets = MotionHelper::getGlobalOffsets(
						movieCC, initTracksTmp, cc_pad, 0.25 * s[ogmg],
						globOffMax, globOffMax, nr_omp_threads);
		}

		if (diag)
		{
			ImageLog::write(
				ccSum,
				MotionRefiner::getOutputFileNameRoot(outPath, mdt) + "_CCsum",
				ImageLog::CenterXY);
		}

		myInitialTracks.resize(pc);

		for (int p = 0; p < pc; p++)
		{
			myInitialTracks[p] = std::vector<d2Vector>(fc);

			for (int f = 0; f < fc; f++)
			{
				if (unregGlob)
				{
					myInitialTracks[p][f] = globOffsets[p];
				}
				else
				{
					myInitialTracks[p][f] = globTrack[f] + globOffsets[p];
				}
			}
		}

		myGlobComp = unregGlob ? globTrack : std::vector<d2Vector>(fc, d2Vector(0,0));
	}
	else if (globOff)
	{
		std::vector<gravis::d2Vector> globOffsets = MotionHelper::getGlobalOffsets(
					movieCC, myInitialTracks, cc_pad, 0.25*s[ogmg], globOffMax, globOffMax, nr_omp_threads);

		for (int p = 0; p < pc; p++)
		{
			for (int f = 0; f < fc; f++)
			{
				myInitialTracks[p][f] += globOffsets[p];
			}
		}
	}
}


void MotionEstimator::prepMicrograph(
		const MetaDataTable &mdt, std::vector<ParFourierTransformer>& fts,
		const std::vector<Image<RFLOAT>>& dmgWeight,
		int ogmg,
		std::vector<std::vector<Image<Complex>>>& movie,
		std::vector<std::vector<Image<RFLOAT>>>& movieCC,
		std::vector<d2Vector>& positions,
		std::vector<std::vector<d2Vector>>& initialTracks,
		std::vector<d2Vector>& globComp)
{
	const int pc = mdt.numberOfObjects();

	std::vector<std::vector<d2Vector>> myInitialTracks;
	std::vector<d2Vector> myGlobComp;

	for (int p = 0; p < pc; p++)
	{
		mdt.getValue(EMDL_IMAGE_COORD_X, positions[p].x, p);
		mdt.getValue(EMDL_IMAGE_COORD_Y, positions[p].y, p);
	}

	bool gpu_done = false;
#ifdef _CUDA_ENABLED
	if (ensureGpuPass1Context(ogmg))
	{
		bool use_vram_cache = false;
		bool gpu_ok = true;
		std::vector<Complex> h_movie_raw;
		std::vector<double> alpha_vec, inv_norm_vec;

		// Stream movie frames (let RelionError propagate to caller just like stock!)
		MovieLoader::MovieStreamSession session;
		micrographHandler->openMovieStream(
			mdt, micrographHandler->firstFrame, fc, session, nr_omp_threads, NULL, true, NULL);
		micrographHandler->loadInitialTracks(
			mdt, angpix[ogmg], positions, myInitialTracks, unregGlob, myGlobComp);

		// force_host_movie = true because prepMicrograph caller (MotionParamEstimator) needs host whitened movie
		if (!cudaMotionPass1BeginMicrograph(gpu_ctx, pc, fc, true, use_vram_cache))
		{
			gpu_ok = false;
		}
		else
		{
			const int s_box = s[ogmg];
			const int sh_box = sh[ogmg];
			const int sqMg = gpu_ctx_sqMg;
			const size_t n2d = static_cast<size_t>(s_box) * static_cast<size_t>(sh_box);
			h_movie_raw.resize(static_cast<size_t>(pc) * static_cast<size_t>(fc) * n2d);

			SpaExtraction::ParticleCoordCache coords;
			coords.init(mdt, s_box, angpix[ogmg],
			            micrographHandler->coords_angpix, micrographHandler->movie_angpix, -1.0);

			const int w0 = static_cast<int>(session.getWidth());
			const int h0 = static_cast<int>(session.getHeight());
			const int batch_sz = std::max(1, std::min(session.getBatchSize(), fc));
			std::vector<std::vector<float>> batch_frames;
			const size_t sq_pix = static_cast<size_t>(sqMg) * static_cast<size_t>(sqMg);

			for (int f0 = 0; f0 < fc && gpu_ok; f0 += batch_sz)
			{
				const int cnt = std::min(batch_sz, fc - f0);
				session.readBatch(f0, cnt, batch_frames);

				for (int bf = 0; bf < cnt && gpu_ok; bf++)
				{
					const int f = f0 + bf;
					const float* frame_ptr = batch_frames[bf].data();

					for (int p0 = 0; p0 < pc && gpu_ok; p0 += gpu_batch_p)
					{
						const int n_p = std::min(gpu_batch_p, pc - p0);
						float* h_pin = cudaMotionPass1AcquirePatchBuf(gpu_ctx);
						#pragma omp parallel for schedule(static) num_threads(nr_omp_threads) if(nr_omp_threads > 1 && n_p > 1)
						for (int bi = 0; bi < n_p; bi++)
						{
							const int p = p0 + bi;
							SpaExtraction::extractPatchF32(
								frame_ptr, w0, h0,
								coords.x0_base[p], coords.y0_base[p],
								sqMg, h_pin + static_cast<size_t>(bi) * sq_pix);
						}
						if (!cudaMotionPass1Stage1aBatch(gpu_ctx, f, p0, n_p, h_movie_raw.data()))
							gpu_ok = false;
					}
				}
			}
			session.close();
		}

		if (gpu_ok)
		{
			gpu_ok = cudaMotionPass1FinishStage1a(gpu_ctx, no_whitening, &alpha_vec, &inv_norm_vec);
		}

		if (gpu_ok)
		{
			const size_t n2d = static_cast<size_t>(s[ogmg]) * static_cast<size_t>(sh[ogmg]);
			std::vector<double> h_dmg_flat(static_cast<size_t>(fc) * n2d);
			for (int f = 0; f < fc; f++)
			{
				const RFLOAT* src = MULTIDIM_ARRAY(dmgWeight[f].data);
				double* dst = h_dmg_flat.data() + static_cast<size_t>(f) * n2d;
				for (size_t k = 0; k < n2d; k++) dst[k] = static_cast<double>(src[k]);
			}
			// og_key = -1 forces upload because MotionParamEstimator passes custom alignDmgWgh
			gpu_ok = cudaMotionPass1SetDamageWeights(gpu_ctx, -1, h_dmg_flat.data(), fc);
		}

		if (gpu_ok)
		{
			const int s_box = s[ogmg];
			const int s2 = gpu_ctx_s2;
			const int s_ref_proj = reference->projectors[0].ori_size;
			const double pad = reference->projectors[0].padding_factor;
			const double ap_ref = reference->angpix;

			std::vector<CudaMotionParticleParams> gpu_params(pc);
			#pragma omp parallel for schedule(static) num_threads(nr_omp_threads) if(nr_omp_threads > 1 && pc >= 8)
			for (int p = 0; p < pc; p++)
			{
				const int og = obsModel->getOpticsGroup(mdt, p);
				const double ap = obsModel->getPixelSize(og);
				int randSubset = 1;
				mdt.getValue(EMDL_PARTICLE_RANDOM_SUBSET, randSubset, p);

				double xoff = 0.0, yoff = 0.0;
				mdt.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xoff, p);
				mdt.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, yoff, p);
				xoff /= ap; yoff /= ap;
				const double xshift = (xoff - static_cast<double>(s_box / 2)) / static_cast<double>(s_box);
				const double yshift = (yoff - static_cast<double>(s_box / 2)) / static_cast<double>(s_box);

				double rot = 0.0, tilt = 0.0, psi = 0.0;
				mdt.getValue(EMDL_ORIENT_ROT, rot, p);
				mdt.getValue(EMDL_ORIENT_TILT, tilt, p);
				mdt.getValue(EMDL_ORIENT_PSI, psi, p);

				Matrix2D<RFLOAT> A3D;
				Euler_angles2matrix(rot, tilt, psi, A3D);
				A3D = obsModel->applyAnisoMag(A3D, og);
				A3D = obsModel->applyScaleDifference(A3D, og, s_ref_proj, ap_ref);
				Matrix2D<RFLOAT> Ainv = A3D.inv() * static_cast<RFLOAT>(pad);

				CudaMotionParticleParams& pp = gpu_params[p];
				pp.a00 = Ainv(0, 0); pp.a01 = Ainv(0, 1);
				pp.a10 = Ainv(1, 0); pp.a11 = Ainv(1, 1);
				pp.a20 = Ainv(2, 0); pp.a21 = Ainv(2, 1);
				pp.twopi_xshift = 2.0 * PI * xshift;
				pp.twopi_yshift = 2.0 * PI * yshift;
				pp.has_shift = !(ABS(xshift) < XMIPP_EQUAL_ACCURACY && ABS(yshift) < XMIPP_EQUAL_ACCURACY) ? 1 : 0;
				pp.half_idx = randSubset - 1;
				pp.og_idx = og;
				pp.ctf_corrected = obsModel->getCtfCorrected(og) ? 1 : 0;
				pp.ctf_premultiplied = obsModel->getCtfPremultiplied(og) ? 1 : 0;
				pp._pad0 = 0;

				if (!pp.ctf_corrected)
				{
					CTF ctf;
					ctf.readByGroup(mdt, obsModel, p);
					const double K1 = ctf.getK1();
					pp.K1_Axx = K1 * ctf.getAxx();
					pp.K1_2Axy = 2.0 * K1 * ctf.getAxy();
					pp.K1_Ayy = K1 * ctf.getAyy();
					pp.K2 = ctf.getK2();
					pp.gamma_const = -ctf.getK5() - ctf.getK3();
					pp.K4 = ctf.getK4();
					pp.scale = ctf.scale;
					pp.dose = ctf.dose;
					pp.inv_s_angpix = 1.0 / (static_cast<double>(s_box) * ap);
				}
				else
				{
					pp.K1_Axx = pp.K1_2Axy = pp.K1_Ayy = pp.K2 = pp.gamma_const = pp.K4 = 0.0;
					pp.scale = 1.0; pp.dose = -1.0; pp.inv_s_angpix = 1.0;
				}
			}

			movieCC.resize(pc);
			std::vector<RFLOAT*> cc_ptrs(static_cast<size_t>(pc) * static_cast<size_t>(fc));
			for (int p = 0; p < pc; p++)
			{
				movieCC[p].resize(fc);
				for (int f = 0; f < fc; f++)
				{
					movieCC[p][f].data.resizeNoCp(1, 1, s2, s2);
					movieCC[p][f].data.xinit = 0;
					movieCC[p][f].data.yinit = 0;
					cc_ptrs[static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f)] =
						MULTIDIM_ARRAY(movieCC[p][f].data);
				}
			}

			gpu_ok = cudaMotionPass1RunStage1b(
				gpu_ctx, gpu_params.data(), no_whitening,
				h_movie_raw.data(), cc_ptrs.data());
		}

		if (gpu_ok)
		{
			// Materialize normalized (+ optionally whitened) host movie[p][f] for caller
			const int s_box = s[ogmg];
			const int sh_box = sh[ogmg];
			const size_t n2d = static_cast<size_t>(s_box) * static_cast<size_t>(sh_box);

			std::vector<double> w_lut(n2d, 1.0);
			if (!no_whitening)
			{
				for (int yi = 0; yi < s_box; yi++)
				{
					const int y_pos = (yi < sh_box) ? yi : (yi - s_box);
					const double yy2 = static_cast<double>(y_pos) * static_cast<double>(y_pos);
					for (int xi = 0; xi < sh_box; xi++)
					{
						const int r = static_cast<int>(std::sqrt(static_cast<double>(xi * xi) + yy2));
						w_lut[static_cast<size_t>(yi) * static_cast<size_t>(sh_box) + static_cast<size_t>(xi)] =
							(r < sh_box) ? inv_norm_vec[r] : 0.0;
					}
				}
				w_lut[0] = 0.0;
			}

			movie.resize(pc);
			for (int p = 0; p < pc; p++) movie[p].resize(fc);

			#pragma omp parallel for num_threads(nr_omp_threads)
			for (int p = 0; p < pc; p++)
			{
				const double a = alpha_vec[p];
				for (int f = 0; f < fc; f++)
				{
					movie[p][f].data.resizeNoCp(1, 1, s_box, sh_box);
					movie[p][f].data.xinit = 0;
					movie[p][f].data.yinit = 0;
					const Complex* src = h_movie_raw.data()
						+ (static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f)) * n2d;
					Complex* dst = MULTIDIM_ARRAY(movie[p][f].data);
					if (no_whitening)
					{
						for (size_t k = 0; k < n2d; k++)
						{
							dst[k].real = static_cast<RFLOAT>(src[k].real * a);
							dst[k].imag = static_cast<RFLOAT>(src[k].imag * a);
						}
					}
					else
					{
						for (size_t k = 0; k < n2d; k++)
						{
							const double sc = a * w_lut[k];
							dst[k].real = static_cast<RFLOAT>(src[k].real * sc);
							dst[k].imag = static_cast<RFLOAT>(src[k].imag * sc);
						}
					}
				}
			}

			gpu_done = true;
		}
		else
		{
			releaseGpu();
			gpu_disabled_after_fail = true;
		}
	}
#endif

	if (!gpu_done)
	{
		movie = micrographHandler->loadMovie(mdt, s[ogmg], angpix[ogmg], fts);
		micrographHandler->loadInitialTracks(mdt, angpix[ogmg], positions, myInitialTracks, unregGlob, myGlobComp);

		std::vector<Image<Complex>> preds = reference->predictAll(
					mdt, *obsModel, ReferenceMap::Own, nr_omp_threads);

		if (!no_whitening)
		{
			std::vector<double> sigma2 = StackHelper::powerSpectrum(movie, nr_omp_threads);
			MotionHelper::NoiseNormLut lut;
			lut.build(s[ogmg], sh[ogmg], sigma2);

			#pragma omp parallel for num_threads(nr_omp_threads)
			for (int p = 0; p < pc; p++)
			{
				MotionHelper::noiseNormalize(preds[p], lut, preds[p]);

				for (int f = 0; f < fc; f++)
				{
					MotionHelper::noiseNormalize(movie[p][f], lut, movie[p][f]);
				}
			}
		}

		movieCC = MotionHelper::movieCC(movie, preds, dmgWeight, cc_pad, nr_omp_threads);
	}

	finalizeInitialTracksFromCC(mdt, ogmg, movieCC, myInitialTracks, myGlobComp);

	for (int p = 0; p < pc; p++)
	{
		for (int f = 0; f < fc; f++)
		{
			initialTracks[p][f] = myInitialTracks[p][f];
		}
	}

	for (int f = 0; f < fc; f++)
	{
		globComp[f] = myGlobComp[f];
	}
}

std::vector<std::vector<d2Vector>> MotionEstimator::optimize(
		const std::vector<std::vector<Image<double>>>& movieCC,
		const std::vector<std::vector<gravis::d2Vector>>& inTracks,
		double sig_vel_px, double sig_acc_px, double sig_div_px,
		const std::vector<gravis::d2Vector>& positions,
		const std::vector<gravis::d2Vector>& globComp,
		int threads_override,
		const GaussianProcess::UnitEigenDecomp* cachedUnitDecomp) const
{
	if (maxIters == 0) return inTracks;

	const double eps = 1e-20;

	if (sig_vel_px < eps)
	{
		sig_vel_px = eps;
	}

	if (sig_div_px < eps)
	{
		sig_div_px = eps;
	}

	const int pc = inTracks.size();

	if (pc == 0) return std::vector<std::vector<d2Vector>>(0);

	const int fc = inTracks[0].size();
	const int nthreads = (threads_override > 0) ? threads_override : nr_omp_threads;

	GpMotionFit gpmf(movieCC, cc_pad, sig_vel_px, sig_div_px, sig_acc_px,
					 maxEDs, positions, globComp, nthreads, expKer, cachedUnitDecomp);

	std::vector<double> initialCoeffs;

	gpmf.posToParams(inTracks, initialCoeffs);

	std::vector<double> optCoeffs = LBFGS::optimize(
				initialCoeffs, gpmf, debugOpt, maxIters, optEps);

	std::vector<std::vector<d2Vector>> out(pc, std::vector<d2Vector>(fc));
	gpmf.paramsToPos(optCoeffs, out);

	for (int p = 0; p < pc; p++)
	for (int f = 0; f < fc; f++)
	{
		out[p][f] += globComp[f];
	}

	return out;
}

std::vector<std::vector<d2Vector>> MotionEstimator::optimize(
		const std::vector<std::vector<Image<float>>>& movieCC,
		const std::vector<std::vector<gravis::d2Vector>>& inTracks,
		double sig_vel_px, double sig_acc_px, double sig_div_px,
		const std::vector<gravis::d2Vector>& positions,
		const std::vector<gravis::d2Vector>& globComp,
		int threads_override,
		const GaussianProcess::UnitEigenDecomp* cachedUnitDecomp) const
{
	if (maxIters == 0) return inTracks;

	const double eps = 1e-20;

	if (sig_vel_px < eps)
	{
		sig_vel_px = eps;
	}

	if (sig_div_px < eps)
	{
		sig_div_px = eps;
	}

	const int pc = inTracks.size();

	if (pc == 0) return std::vector<std::vector<d2Vector>>(0);

	const int fc = inTracks[0].size();
	const int nthreads = (threads_override > 0) ? threads_override : nr_omp_threads;

	// Read Image<float> CCs directly — zero float->double allocation/copy!
	GpMotionFit gpmf(movieCC, cc_pad, sig_vel_px, sig_div_px, sig_acc_px,
					 maxEDs, positions, globComp, nthreads, expKer, cachedUnitDecomp);

	std::vector<double> initialCoeffs;

	gpmf.posToParams(inTracks, initialCoeffs);

	std::vector<double> optCoeffs = LBFGS::optimize(
				initialCoeffs, gpmf, debugOpt, maxIters, optEps);

	std::vector<std::vector<d2Vector>> out(pc, std::vector<d2Vector>(fc));
	gpmf.paramsToPos(optCoeffs, out);

	for (int p = 0; p < pc; p++)
	for (int f = 0; f < fc; f++)
	{
		out[p][f] += globComp[f];
	}

	return out;
}

std::vector<Image<RFLOAT>> MotionEstimator::computeDamageWeights(int opticsGroup)
{
	return DamageHelper::damageWeights(
		s[opticsGroup], angpix[opticsGroup], micrographHandler->firstFrame, fc,
		dosePerFrame, dmga, dmgb, dmgc);
}

void MotionEstimator::updateFCC(
		const std::vector<std::vector<Image<Complex>>>& movie,
		const std::vector<std::vector<d2Vector>>& tracks,
		const MetaDataTable& mdt,
		std::vector<Image<RFLOAT>>& tables,
		std::vector<Image<RFLOAT>>& weights0,
		std::vector<Image<RFLOAT>>& weights1)
{
	const int pc = mdt.numberOfObjects();
	if (pc == 0) return;

	const int og0 = obsModel->getOpticsGroup(mdt, 0);
	const double scale0 = (s_ref * angpix_ref) / (s[og0] * angpix[og0]);
	const int max_w = std::min(sh[og0], sh_ref);
	std::vector<int> shell_lut;
	FscHelper::buildFscShellLut(s[og0], sh[og0], scale0, max_w, shell_lut);

	#pragma omp parallel for num_threads(nr_omp_threads)
	for (int p = 0; p < pc; p++)
	{
		const int threadnum = omp_get_thread_num();

		Image<Complex> pred = reference->predict(
				mdt, p, *obsModel, ReferenceMap::Opposite);

		// Zero-copy fused Fourier shift + FCC accumulation (positive Nyquist)
		FscHelper::updateFscTableShifted(
			movie[p], tracks[p], pred, shell_lut,
			tables[threadnum],
			weights0[threadnum], weights1[threadnum]);
	}
}

void MotionEstimator::writeFCC(
		const std::vector<Image<RFLOAT>>& fccData,
		const std::vector<Image<RFLOAT>>& fccWeight0,
		const std::vector<Image<RFLOAT>>& fccWeight1,
		std::string fn_root)
{
	const size_t n = static_cast<size_t>(fc) * static_cast<size_t>(sh_ref);
	std::vector<double> sumData(n, 0.0), sumWgh0(n, 0.0), sumWgh1(n, 0.0);

	for (size_t i = 0; i < fccData.size(); i++)
	{
		for (int y = 0; y < fc; y++)
		for (int x = 0; x < sh_ref; x++)
		{
			const size_t k = static_cast<size_t>(y) * static_cast<size_t>(sh_ref) + static_cast<size_t>(x);
			sumData[k] += static_cast<double>(fccData[i](y, x));
			sumWgh0[k] += static_cast<double>(fccWeight0[i](y, x));
			sumWgh1[k] += static_cast<double>(fccWeight1[i](y, x));
		}
	}

	writeFCCFromFlat(sumData, sumWgh0, sumWgh1, fn_root);
}

void MotionEstimator::writeFCCFromFlat(
		const std::vector<double>& fccDataFlat,
		const std::vector<double>& fccWgh0Flat,
		const std::vector<double>& fccWgh1Flat,
		std::string fn_root)
{
	accumulateRamFcc(fccDataFlat, fccWgh0Flat, fccWgh1Flat, fn_root);
	writeFCCFiles(fccDataFlat, fccWgh0Flat, fccWgh1Flat, fn_root);
}

void MotionEstimator::writeFCCFiles(
		const std::vector<double>& fccDataFlat,
		const std::vector<double>& fccWgh0Flat,
		const std::vector<double>& fccWgh1Flat,
		const std::string& fn_root) const
{
	Image<RFLOAT> fccDataSum(sh_ref, fc), fccWeight0Sum(sh_ref, fc), fccWeight1Sum(sh_ref, fc);

	for (int y = 0; y < fc; y++)
	for (int x = 0; x < sh_ref; x++)
	{
		const size_t k = static_cast<size_t>(y) * static_cast<size_t>(sh_ref) + static_cast<size_t>(x);
		fccDataSum(y, x)    = static_cast<RFLOAT>(fccDataFlat[k]);
		fccWeight0Sum(y, x) = static_cast<RFLOAT>(fccWgh0Flat[k]);
		fccWeight1Sum(y, x) = static_cast<RFLOAT>(fccWgh1Flat[k]);
	}

	fccDataSum.write(fn_root + "_FCC_cc.mrc");
	fccWeight0Sum.write(fn_root + "_FCC_w0.mrc");
	fccWeight1Sum.write(fn_root + "_FCC_w1.mrc");
}

void MotionEstimator::accumulateRamFcc(
		const std::vector<double>& fccDataFlat,
		const std::vector<double>& fccWgh0Flat,
		const std::vector<double>& fccWgh1Flat,
		const std::string& fn_root)
{
	const size_t n = static_cast<size_t>(fc) * static_cast<size_t>(sh_ref);
	if (ramFccData.size() != n)
	{
		ramFccData.assign(n, 0.0);
		ramFccWgh0.assign(n, 0.0);
		ramFccWgh1.assign(n, 0.0);
	}

	for (size_t k = 0; k < n; k++)
	{
		// Quantize to float32 (matching MRC mode-2 disk round-trip) with NaN guard
		const float df = static_cast<float>(fccDataFlat[k]);
		const float w0f = static_cast<float>(fccWgh0Flat[k]);
		const float w1f = static_cast<float>(fccWgh1Flat[k]);
		if (df == df)   ramFccData[k] += static_cast<double>(df);
		if (w0f == w0f) ramFccWgh0[k] += static_cast<double>(w0f);
		if (w1f == w1f) ramFccWgh1[k] += static_cast<double>(w1f);
	}

	ramFccRoots.insert(fn_root);
}

void MotionEstimator::writeTracks(
		const std::vector<std::vector<d2Vector>>& tracks,
		double angpix_mg,
		const std::vector<d2Vector>& positions,
		std::string fn_root, double visScale)
{
	const int pc = tracks.size();

	if (pc == 0) return;

	const int fc = tracks[0].size();

	MotionHelper::writeTracks(tracks, fn_root + "_tracks.star", angpix_mg);

	// plot EPS graph with all observed and fitted tracks
	std::vector<std::vector<gravis::d2Vector>> visTracks(pc);

	for (int p = 0; p < pc; p++)
	{
		visTracks[p] = std::vector<gravis::d2Vector>(fc);
	}

	std::vector<gravis::d2Vector> globalTrack(fc);

	for (int f = 0; f < fc; f++)
	{
		globalTrack[f] = d2Vector(0,0);

		for (int p = 0; p < pc; p++)
		{
			globalTrack[f] += tracks[p][f];
		}

		globalTrack[f] /= pc;

		for (int p = 0; p < pc; p++)
		{
			visTracks[p][f] = positions[p] + visScale * tracks[p][f];
		}
	}

	// Make a postscript with the tracks
	FileName fn_eps = fn_root + "_tracks.eps";
	CPlot2D *plot2D=new CPlot2D(fn_eps);
	plot2D->SetXAxisSize(600);
	plot2D->SetYAxisSize(600);
	plot2D->SetDrawLegend(false);
	plot2D->SetFlipY(true);

	// Global track in the middle
	CDataSet dataSet;
	dataSet.SetDrawMarker(false);
	dataSet.SetDatasetColor(0.0,0.0,1.0);
	dataSet.SetLineWidth(1.);

	const RFLOAT xcenterMg =  micrographHandler->micrograph_size.x / 2.0;
	const RFLOAT ycenterMg =  micrographHandler->micrograph_size.y / 2.0;

	const RFLOAT xcenterCoord = micrographHandler->movie_angpix * xcenterMg
			/ micrographHandler->coords_angpix;

	const RFLOAT ycenterCoord = micrographHandler->movie_angpix * ycenterMg
			/ micrographHandler->coords_angpix;

	for (int f = 0; f < fc; f++)
	{
		CDataPoint point(xcenterCoord + visScale * globalTrack[f].x,
						 ycenterCoord + visScale * globalTrack[f].y);
		dataSet.AddDataPoint(point);
	}

	plot2D->AddDataSet(dataSet);

	// Mark starting point global track
	CDataSet dataSetStart;
	dataSetStart.SetDrawMarker(true);
	dataSetStart.SetMarkerSize(2);
	dataSetStart.SetDatasetColor(1.0,0.0,0.0);
	CDataPoint point2(
				xcenterCoord + visScale * globalTrack[0].x,
				ycenterCoord + visScale * globalTrack[0].y);
	dataSetStart.AddDataPoint(point2);
	plot2D->AddDataSet(dataSetStart);

	// Now loop over all particles for local tracks
	for (int p = 0; p < pc; p++)
	{
		// Mark start of each track
		CDataSet patch_start;
		patch_start.SetDrawMarker(true);
		patch_start.SetMarkerSize(8);
		patch_start.SetDatasetColor(0.2,0.5,1.0);
		CDataPoint point3(visTracks[p][0].x, visTracks[p][0].y);
		patch_start.AddDataPoint(point3);
		plot2D->AddDataSet(patch_start);
	}

	// Now loop over all particles for local tracks
	for (int p = 0; p < pc; p++)
	{
		CDataSet fit;
		fit.SetDrawMarker(false);
		fit.SetDatasetColor(0.0,0.0,0.0);
		fit.SetLineWidth(0.5);

		for (int f = 0; f < fc; f++)
		{
			CDataPoint point(visTracks[p][f].x, visTracks[p][f].y);
			fit.AddDataPoint(point);
		}
		plot2D->AddDataSet(fit);
	}

	char title[256];
	snprintf(title, 255, "X (in pixels; trajectory scaled by %.0f)", visScale);
	plot2D->SetXAxisTitle(title);
	title[0] = 'Y';
	plot2D->SetYAxisTitle(title);

	plot2D->OutputPostScriptPlot(fn_eps);

	delete plot2D;

	// Compatibility with Jasenko's diagnostic .dat files
	// TONOTDO: remove this
	// Don't! It's the only way to plot tracks on top of each other.
	// We'll probably need this in the future.
	// (e.g. each time there is something wrong with the polynomial tracks)

	if (!diag) return;

	std::ofstream rawOut(fn_root + "_tracks.dat");
	std::ofstream visOut(fn_root + "_visTracks.dat");
	std::ofstream visOut15(fn_root + "_visTracks_first15.dat");

	for (int p = 0; p < pc; p++)
	{
		rawOut << "#particle " << p << std::endl;
		visOut << "#particle " << p << std::endl;
		visOut15 << "#particle " << p << std::endl;

		for (int f = 0; f < fc; f++)
		{
			rawOut << tracks[p][f].x << " " << tracks[p][f].y << std::endl;
			visOut << visTracks[p][f].x << " " << visTracks[p][f].y << std::endl;

			if (f < 15) visOut15 << visTracks[p][f].x << " " << visTracks[p][f].y << std::endl;
		}

		rawOut << std::endl;
		visOut << std::endl;
		visOut15 << std::endl;
	}

	std::ofstream glbOut(fn_root + "_globTrack.dat");

	for (int f = 0; f < fc; f++)
	{
		glbOut << globalTrack[f].x << " " << globalTrack[f].y << std::endl;
	}
}

bool MotionEstimator::isReady()
{
	return ready;
}

double MotionEstimator::getDosePerFrame()
{
	return dosePerFrame;
}

void MotionEstimator::proposeDosePerFrame(double dpf, std::string metaFn, int verb)
{
	if (dosePerFrame < 0)
	{
		if (metaFn == "")
		{
			REPORT_ERROR_STR("ERROR: No electron dose available. Please provide one "
							 << "through the command line (--fdose).");
		}
		else
		{
			dosePerFrame = dpf;

			if (verb > 0)
			{
				std::cout << " + Using dose per frame from " << metaFn << ": "
						  << dosePerFrame << " e/A^2" << std::endl;
			}
		}
	}
	else
	{
		if (verb > 0)
		{
			std::cout << " + Using dose per frame from cmd. line: "
					  << dosePerFrame << " e/A^2" << std::endl;
		}
	}
}

double MotionEstimator::getCCPad()
{
	return cc_pad;
}

std::vector<bool> MotionEstimator::findUnfinishedJobs(
		const std::vector<MetaDataTable> &mdts, std::string path)
{
	const int gc = mdts.size();

	std::vector<bool> out(gc);

	for (int g = 0; g < gc; g++)
	{
		std::string fn_root = MotionRefiner::getOutputFileNameRoot(path, mdts[g]);

		out[g] = !isJobFinished(fn_root);
	}

	return out;
}

double MotionEstimator::normalizeSigVel(double sig_vel, double angpix)
{
	return params_scaled_by_dose? dosePerFrame * sig_vel / angpix : sig_vel / angpix;
}

double MotionEstimator::normalizeSigDiv(double sig_div, double angpix)
{
	return sig_div / micrographHandler->coords_angpix;
}

double MotionEstimator::normalizeSigAcc(double sig_acc, double angpix)
{
	return params_scaled_by_dose? dosePerFrame * sig_acc / angpix : sig_acc / angpix;
}

int MotionEstimator::getVerbosity()
{
	return verb;
}

void MotionEstimator::setVerbosity(int v)
{
	verb = v;
}

bool MotionEstimator::isJobFinished(std::string filenameRoot)
{
	return exists(filenameRoot+"_tracks.star")
			&& exists(filenameRoot+"_FCC_cc.mrc")
			&& exists(filenameRoot+"_FCC_w0.mrc")
			&& exists(filenameRoot+"_FCC_w1.mrc");
}
