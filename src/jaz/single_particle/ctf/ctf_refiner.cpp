/***************************************************************************
 *
 * Authors: "Jasenko Zivanov & Sjors H.W. Scheres"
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

#include "ctf_refiner.h"
#include "tilt_helper.h"
#include "src/local_cache.h"

#include <src/jaz/single_particle/image_log.h>
#include <src/jaz/single_particle/img_proc/filter_helper.h>
#include <src/jaz/single_particle/complex_io.h>
#include <src/jaz/single_particle/fftw_helper.h>
#include <src/jaz/single_particle/resampling_helper.h>
#include <src/jaz/single_particle/ctf_helper.h>
#include <src/jaz/single_particle/refinement_helper.h>
#include <src/jaz/single_particle/stack_helper.h>
#include <src/jaz/single_particle/img_proc/image_op.h>

#include <src/jaz/util/zio.h>

#include <src/ctf.h>
#include <src/euler.h>
#include <src/image.h>
#include <src/fftw.h>
#include <src/mrcs_reader.h>
#include <src/pool_prefetch.h>
#include <src/time.h>
#include <src/acc/settings.h>

#ifdef _CUDA_ENABLED
#include <src/acc/cuda/cuda_reconstruct.h>
#include <src/acc/cuda/cuda_ctf_refine.h>
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sys/stat.h>
#include <unordered_map>
#include <omp.h>

using namespace gravis;

namespace
{

bool isEnvFlagEnabled(const char* name)
{
	const char* val = std::getenv(name);
	if (!val || val[0] == '\0')
		return false;
	std::string s(val);
	for (char& c : s)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return (s == "1" || s == "true" || s == "yes" || s == "on");
}

void ensureDirectoryExists(const std::string& dir)
{
	if (dir.empty())
		return;

	struct stat st;
	if (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode))
		return;

	std::string cur;
	cur.reserve(dir.size());
	size_t i = 0;
	if (dir[0] == '/')
	{
		cur.push_back('/');
		i = 1;
	}
	while (i < dir.size())
	{
		size_t slash = dir.find('/', i);
		std::string part = (slash == std::string::npos) ? dir.substr(i) : dir.substr(i, slash - i);
		if (!part.empty())
		{
			if (!cur.empty() && cur.back() != '/')
				cur.push_back('/');
			cur += part;
			if (::mkdir(cur.c_str(), 0777) != 0 && errno != EEXIST)
			{
				if (::stat(cur.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
				{
					REPORT_ERROR("ERROR: CtfRefiner failed to create output directory: " + cur);
				}
			}
		}
		if (slash == std::string::npos)
			break;
		i = slash + 1;
	}
}

#ifdef _CUDA_ENABLED
struct ScopedCudaCtfRefineCtx
{
	CudaCtfRefineContext* ptr;
	explicit ScopedCudaCtfRefineCtx(CudaCtfRefineContext* p = nullptr) : ptr(p) {}
	~ScopedCudaCtfRefineCtx()
	{
		if (ptr)
			cudaCtfRefineDestroy(ptr);
	}
	ScopedCudaCtfRefineCtx(const ScopedCudaCtfRefineCtx&) = delete;
	ScopedCudaCtfRefineCtx& operator=(const ScopedCudaCtfRefineCtx&) = delete;
	void reset(CudaCtfRefineContext* p = nullptr)
	{
		if (ptr)
			cudaCtfRefineDestroy(ptr);
		ptr = p;
	}
};
#endif

} // anonymous namespace


CtfRefiner::CtfRefiner()
	:	verb(1), only_do_unfinished(false), write_temp_files(false),
		do_defocus_fit(false), do_bfac_fit(false), do_tilt_fit(false),
		do_aberr_fit(false), do_mag_fit(false), do_ctf_padding(false),
		debug(false), diag(false), do_gpu(false),
		min_free_gpu_bytes(0), gpu_dev_id(-1),
		mpi_rank(0), mpi_size(1),
		maxMG(-1), minMG(0), nr_omp_threads(1)
{}

void CtfRefiner::abortJob()
{
	exit(RELION_EXIT_ABORTED);
}

void CtfRefiner::read(int argc, char **argv)
{
	IOParser parser;

	parser.setCommandLine(argc, argv);
	int gen_section = parser.addSection("General options");
	starFn = parser.getOption("--i", "Input STAR file containing the particles");

	reference.read(parser, argc, argv);

	outPath = parser.getOption("--o", "Output directory, e.g. CtfRefine/job041/");
	only_do_unfinished = parser.checkOption("--only_do_unfinished",
		"Skip those steps for which output files already exist.");
	write_temp_files = parser.checkOption("--write_temp_files",
		"Write per-micrograph intermediate .mrc/.star checkpoint files to disk (automatically enabled by --only_do_unfinished)");
	if (!write_temp_files && isEnvFlagEnabled("RELION_CTF_WRITE_TEMP"))
	{
		write_temp_files = true;
	}
	if (only_do_unfinished)
	{
		write_temp_files = true;
	}

	do_ctf_padding = parser.checkOption("--ctf_pad", "Use larger box to calculate CTF and then downscale to mimic boxing operation in real space");
	diag = parser.checkOption("--diag", "Write out diagnostic data (slower)");

	int fit_section = parser.addSection("Defocus fit options");
	do_defocus_fit = parser.checkOption("--fit_defocus",
		"Perform refinement of per-particle defocus values?");

	defocusEstimator.read(parser, argc, argv);

	int bfac_section = parser.addSection("B-factor options");
	do_bfac_fit = parser.checkOption("--fit_bfacs",
		"Estimate CTF B-factors");

	bfactorEstimator.read(parser, argc, argv);

	int tilt_section = parser.addSection("Beam-tilt options");
	do_tilt_fit = parser.checkOption("--fit_beamtilt",
		"Perform refinement of beamtilt");

	tiltEstimator.read(parser, argc, argv);

	int aberr_section = parser.addSection("Symmetric aberrations options");
	do_aberr_fit = parser.checkOption("--fit_aberr",
		"Estimate symmetric aberrations");

	aberrationEstimator.read(parser, argc, argv);

	int aniso_section = parser.addSection("Anisotropic magnification options");
	do_mag_fit = parser.checkOption("--fit_aniso",
		"Estimate anisotropic magnification");

	magnificationEstimator.read(parser, argc, argv);

	int comp_section = parser.addSection("Computational options");
	nr_omp_threads = textToInteger(parser.getOption("--j", "Number of (OMP) threads", "1"));
	if (nr_omp_threads < 1)
		nr_omp_threads = 1;
	minMG = textToInteger(parser.getOption("--min_MG", "First micrograph index", "0"));
	maxMG = textToInteger(parser.getOption("--max_MG", "Last micrograph index (default is to process all)", "-1"));

	fn_scratch = parser.getOption("--scratch_dir",
		"Optional local scratch directory containing staged particle stacks (transparently mirrors particle stack paths if present)", "");

	do_gpu = parser.checkOption("--gpu",
		"Use available GPU resources for exact-FP64 reference FFT/slicing and CTF refinement (optional device ids: \"\", \"0\", \"0:1\")");
	gpu_ids = parser.getOption("--gpu",
		"Device ids for GPU acceleration (e.g. \"\", \"0\", \"0:1\")", "default");
	double raw_free_gpu_mb = textToDouble(parser.getOption("--free_gpu_memory",
		"GPU device memory (in Mb) to leave free after allocation.", "0"));
	if (!std::isfinite(raw_free_gpu_mb) || raw_free_gpu_mb < 0.0 || raw_free_gpu_mb > 1e12)
	{
		REPORT_ERROR("Invalid --free_gpu_memory value.");
	}
	min_free_gpu_bytes = static_cast<size_t>(raw_free_gpu_mb * 1024.0 * 1024.0);

	debug = parser.checkOption("--debug", "Write debugging data");
	verb = textToInteger(parser.getOption("--verb", "Verbosity", "1"));

#ifndef _CUDA_ENABLED
	if (do_gpu)
	{
		if (mpi_rank == 0 && verb > 0)
		{
			std::cerr << "+ WARNING: Relion was compiled without CUDA - ignoring --gpu and running on CPU." << std::endl;
		}
		do_gpu = false;
	}
#endif

	JazConfig::writeMrc = !debug;
	JazConfig::writeVtk = debug;

	// Check for errors in the command-line option
	if (parser.checkForErrors())
	{
		REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
	}

	// Make sure outPath ends with a slash and exists
	outPath = ZIO::prepareSpaOutputDirectory(outPath);
}

void CtfRefiner::init()
{
	// Configure OpenMP, multi-threaded FFTW & soft RLIMIT_NOFILE once for this process
	relionInitCpuThreading(nr_omp_threads);
	if (!fn_scratch.empty())
		relion_cache::setLegacyScratchActive(true);

	// Resolve target CUDA device ONLY when --gpu is explicitly passed (ZERO CUDA calls otherwise!)
	gpu_dev_id = -1;
#ifdef _CUDA_ENABLED
	if (do_gpu)
	{
		std::vector<int> devs;
		if (cudaResolveGpuDevices(gpu_ids, devs) && !devs.empty())
		{
			gpu_dev_id = devs[static_cast<size_t>(mpi_rank) % devs.size()];
			if (verb > 0)
			{
				std::cout << " + Using opt-in GPU acceleration (--gpu " << gpu_ids
				          << "), rank " << mpi_rank << " assigned CUDA device " << gpu_dev_id << std::endl;
			}
		}
		else
		{
			if (verb > 0)
			{
				std::cerr << " + WARNING: --gpu requested but no usable CUDA device resolved ("
				          << gpu_ids << "); falling back to CPU." << std::endl;
			}
			do_gpu = false;
			gpu_dev_id = -1;
		}
	}
#endif

	if (verb > 0)
	{
		std::cout << " + Reading " << starFn << "..." << std::endl;
	}

	// Make sure output directory ends in a '/'
	if (outPath[outPath.length()-1] != '/')
	{
		outPath += "/";
	}

	ObservationModel::loadSafely(starFn, obsModel, mdt0);

	if (!ObservationModel::containsAllColumnsNeededForPrediction(mdt0))
	{
		REPORT_ERROR_STR(starFn << " does not contain all columns needed for view prediction: \n"
						 << "rlnOriginXAngst, rlnOriginYAngst, "
						 << "rlnAngleRot, rlnAngleTilt, rlnAnglePsi and rlnRandomSubset");
	}


/* // TAKANORI: TODO Put it somewhere
	if (Cs <= 0.1 && verb > 0)
	{
		std::cerr << "WARNING: Your Cs value is very small. Beam tilt refinement might be unnecessary. Sometimes it gives unrealistically large tilts." << std::endl;
	}
*/

	// after all the necessary changes to mdt0 have been applied
	// in ObservationModel::loadSafely(), split it by micrograph

	allMdts = StackHelper::splitByMicrographName(mdt0);

	// Only work on a user-specified subset of the micrographs
	if (maxMG < 0 || maxMG >= static_cast<long>(allMdts.size()))
	{
		maxMG = static_cast<long>(allMdts.size()) - 1;
	}

	if (minMG < 0 || minMG >= static_cast<long>(allMdts.size()))
	{
		minMG = 0;
	}

	if (!allMdts.empty() && (minMG > 0 || maxMG < static_cast<long>(allMdts.size()) - 1))
	{
		if (verb > 0)
		{
			std::cout << "   - Will only process micrographs in range: ["
					  << minMG << "-" << maxMG << "]"  << std::endl;
		}

		std::vector<MetaDataTable> todo_mdts;
		if (maxMG >= minMG)
		{
			todo_mdts.reserve(static_cast<size_t>(maxMG - minMG + 1));
		}

		for (long int g = minMG; g <= maxMG; g++)
		{
			todo_mdts.push_back(allMdts[g]);
		}

		allMdts = std::move(todo_mdts);
	}

	if (verb > 0)
	{
		std::cout << " + Reading references ..." << std::endl;
	}

	// Stage 1: Load reference header metadata & FSC weights first (always needed by estimators & finalise)
	reference.loadMetadataAndFsc(verb, debug);

	tiltEstimator.init(verb, nr_omp_threads, debug, diag, outPath, &reference, &obsModel, write_temp_files);
	aberrationEstimator.init(verb, nr_omp_threads, debug, diag, outPath, &reference, &obsModel, write_temp_files);
	defocusEstimator.init(verb && do_defocus_fit, nr_omp_threads, debug, diag, outPath, &reference, &obsModel, write_temp_files);
	if (verb > 0 && do_defocus_fit && defocusEstimator.isScalePerMicrograph())
	{
		bool has_any_scale = false;
		double min_s = std::numeric_limits<double>::max();
		double max_s = -std::numeric_limits<double>::max();
		for (size_t g = 0; g < allMdts.size(); g++)
		{
			const MetaDataTable& mdt = allMdts[g];
			if (!mdt.containsLabel(EMDL_CTF_SCALEFACTOR))
				continue;
			const long pc = mdt.numberOfObjects();
			for (long p = 0; p < pc; p++)
			{
				RFLOAT sc = 1.0;
				if (mdt.getValue(EMDL_CTF_SCALEFACTOR, sc, p))
				{
					const double d = static_cast<double>(sc);
					if (d < min_s) min_s = d;
					if (d > max_s) max_s = d;
					has_any_scale = true;
				}
			}
		}
		if (has_any_scale && (max_s - min_s) > 1e-3)
		{
			std::cerr << "WARNING: --fit_defocus with --fit_mode " << defocusEstimator.getFittingMode()
			          << " fits B/scale factors per micrograph ('m' in 5th position, CLI default 'fpmfm'),\n"
			          << "         which will OVERWRITE the varying per-particle _rlnCtfScalefactor values\n"
			          << "         detected in the input STAR file (range [" << min_s << ", " << max_s << "]).\n"
			          << "         Pass --fit_mode fpmff (or set the 5th character to 'f') to preserve per-particle scales!"
			          << std::endl;
		}
	}
	if (verb > 0 && !do_defocus_fit && defocusEstimator.hasRegularizationFlags())
	{
		std::cerr << "WARNING: --reg_defocus_sigma / --reg_defocus_plane was passed without --fit_defocus; "
		          << "defocus refinement and spatial regularization will not run." << std::endl;
	}
	if (verb > 0 && do_defocus_fit && defocusEstimator.isRegularizationEffective())
	{
		if (!mdt0.containsLabel(EMDL_IMAGE_COORD_X) || !mdt0.containsLabel(EMDL_IMAGE_COORD_Y))
		{
			std::cerr << "WARNING: Spatial defocus regularization is enabled, but rlnCoordinateX / rlnCoordinateY "
			          << "are missing from " << starFn << "; 2D plane fitting will be skipped / fall back to 1-DOF per micrograph."
			          << std::endl;
		}
		if (defocusEstimator.useTiltPrior())
		{
			if (!mdt0.containsLabel(EMDL_MICROGRAPH_TILT_ANGLE) || !mdt0.containsLabel(EMDL_MICROGRAPH_TILT_AXIS_DIRECTION))
			{
				std::cerr << "NOTE: --reg_defocus_use_tilt_prior is enabled, but rlnMicrographTiltAngle / "
				          << "rlnMicrographTiltAxisDirection are not present in " << starFn
				          << "; using flat-grid slope prior (0, 0)." << std::endl;
			}
			if (defocusEstimator.isAutoIceSigma() && !mdt0.containsLabel(EMDL_MICROGRAPH_ICE_THICKNESS))
			{
				std::cerr << "NOTE: --reg_defocus_sigma 0 with --reg_defocus_use_tilt_prior requested, "
				          << "but rlnMicrographIceThickness is not present in " << starFn
				          << "; using default sigma_z = 300 A." << std::endl;
			}
		}
	}
	bfactorEstimator.init(verb, nr_omp_threads, debug, diag, outPath, &reference, &obsModel, write_temp_files);
	magnificationEstimator.init(verb, nr_omp_threads, debug, diag, outPath, &reference, &obsModel, write_temp_files);

	// check whether output files exist and skip the micrographs for which they do
	unfinishedMdts.clear();
	if (only_do_unfinished)
	{
		for (size_t g = 0; g < allMdts.size(); g++)
		{
			bool is_done =
				   (!do_defocus_fit || defocusEstimator.isFinished(allMdts[g]))
				&& (!do_bfac_fit    || bfactorEstimator.isFinished(allMdts[g]))
				&& (!do_tilt_fit    || tiltEstimator.isFinished(allMdts[g]))
				&& (!do_aberr_fit   || aberrationEstimator.isFinished(allMdts[g]))
				&& (!do_mag_fit     || magnificationEstimator.isFinished(allMdts[g]));

			if (!is_done)
			{
				unfinishedMdts.push_back(allMdts[g]);
			}
		}

		if (verb > 0)
		{
			if (unfinishedMdts.size() < allMdts.size())
			{
				std::cout << "   - Will only process " << unfinishedMdts.size()
					  << " unfinished (out of " << allMdts.size()
					  << ") micrographs" << std::endl;
			}
			else
			{
				std::cout << "   - Will process all " << unfinishedMdts.size()
					  << " micrographs" << std::endl;
			}
		}
	}
	else
	{
		unfinishedMdts = allMdts;
	}

	// Stage 2: Load & 3D-FFT half-map projectors ONLY if unfinished micrographs remain to be processed
	const bool any_fit = do_defocus_fit || do_bfac_fit || do_tilt_fit || do_aberr_fit || do_mag_fit;
	if (any_fit && !unfinishedMdts.empty())
	{
		reference.loadProjectors(verb, debug, nr_omp_threads, do_gpu, gpu_dev_id, min_free_gpu_bytes);
	}
}

void CtfRefiner::processSubsetMicrographs(long g_start, long g_end)
{
	std::vector<long> mg_indices;
	if (g_start <= g_end && g_start >= 0 && g_end < static_cast<long>(unfinishedMdts.size()))
	{
		mg_indices.reserve(static_cast<size_t>(g_end - g_start + 1));
		for (long g = g_start; g <= g_end; g++)
		{
			mg_indices.push_back(g);
		}
	}
	processMicrographList(mg_indices);
}

void CtfRefiner::processMicrographList(const std::vector<long>& mg_indices)
{
	const long my_nr_micrographs = static_cast<long>(mg_indices.size());
	if (my_nr_micrographs <= 0)
		return;

	int barstep = 1;
	if (verb > 0)
	{
		std::cout << " + Performing loop over all micrographs ... " << std::endl;
		init_progress_bar(my_nr_micrographs);
		barstep = XMIPP_MAX(1, static_cast<int>(my_nr_micrographs / 60));
	}

	const bool need_subdirs = write_temp_files || only_do_unfinished || do_defocus_fit || do_bfac_fit;
	const bool need_predT_flag = do_defocus_fit || do_bfac_fit || do_aberr_fit || do_mag_fit;
	const bool need_predNT_flag = do_tilt_fit;
	const bool has_odd_zernike = obsModel.hasOddZernike;

	// Optional Tier 2 opt-in GPU context (ZERO CUDA calls when !do_gpu)
#ifdef _CUDA_ENABLED
	ScopedCudaCtfRefineCtx gpu_ctx_guard;
	int gpu_batch_cap = 0;
	int gpu_fp64_ratio = 32;
	int gpu_box_size = 0;
	bool gpu_can_lbfgs = false;
	int gpu_max_lbfgs_particles = 0;
	std::vector<int> gpu_og_used;

	if (do_gpu && gpu_dev_id >= 0)
	{
		const bool ctf_pad_blocks_gpu = do_ctf_padding && (do_tilt_fit || do_mag_fit);
		const Projector& p0 = reference.projectors[0];
		const Projector& p1 = reference.projectors[1];
		const bool proj_ok = reference.projectorsLoaded
		                  && p0.ref_dim == 3 && p1.ref_dim == 3
		                  && p0.interpolator == TRILINEAR && p1.interpolator == TRILINEAR
		                  && p0.data.xdim == p1.data.xdim && p0.data.ydim == p1.data.ydim && p0.data.zdim == p1.data.zdim
		                  && STARTINGX(p0.data) == 0 && STARTINGX(p1.data) == 0
		                  && STARTINGY(p0.data) == STARTINGY(p1.data)
		                  && STARTINGZ(p0.data) == STARTINGZ(p1.data)
		                  && p0.r_max == p1.r_max && p0.padding_factor == p1.padding_factor
		                  && p0.ori_size == p1.ori_size;
		const bool box_ok = obsModel.hasBoxSizes && obsModel.allBoxSizesIdentical()
		                 && obsModel.numberOfOpticsGroups() > 0;

		if (!ctf_pad_blocks_gpu && proj_ok && box_ok)
		{
			gpu_box_size = obsModel.getBoxSize(0);
			if (gpu_box_size > 0 && (gpu_box_size % 2) == 0)
			{
				const int ogc = obsModel.numberOfOpticsGroups();
				std::vector<CudaCtfOpticsHost> opticsHost(ogc);
				const auto& activeByOg = defocusEstimator.getActivePixelsByGroup();
				const bool want_defocus_compact = do_defocus_fit && !defocusEstimator.isBruteForceOnly();

				for (int og = 0; og < ogc; og++)
				{
					CudaCtfOpticsHost& oh = opticsHost[og];
					oh.gamma_offset = obsModel.hasEvenZernike ? obsModel.getGammaOffset(og, gpu_box_size).getData() : nullptr;
					oh.phase_corr = obsModel.hasOddZernikeForGroup(og) ? obsModel.getPhaseCorrection(og, gpu_box_size).getData() : nullptr;
					oh.mtf_img = obsModel.hasMtfImageForGroup(og) ? obsModel.getMtfImage(og, gpu_box_size).getData() : nullptr;
					oh.has_mag = obsModel.hasMagMatrices ? 1 : 0;
					if (oh.has_mag)
					{
						const Matrix2D<RFLOAT>& M = obsModel.getMagMatrix(og);
						oh.m00 = M(0, 0); oh.m01 = M(0, 1);
						oh.m10 = M(1, 0); oh.m11 = M(1, 1);
					}
					else
					{
						oh.m00 = 1.0; oh.m01 = 0.0;
						oh.m10 = 0.0; oh.m11 = 1.0;
					}

					if (want_defocus_compact && og < static_cast<int>(activeByOg.size()))
					{
						const auto& act = activeByOg[og];
						oh.n_active = static_cast<int>(act.pix_idx.size());
						oh.active_pix = act.pix_idx.empty() ? nullptr : act.pix_idx.data();
						oh.active_w = act.w_freq.empty() ? nullptr : act.w_freq.data();
						oh.active_xu2 = act.xu2.empty() ? nullptr : act.xu2.data();
						oh.active_yu2 = act.yu2.empty() ? nullptr : act.yu2.data();
						oh.active_two_xuyu = act.two_xuyu.empty() ? nullptr : act.two_xuyu.data();
						oh.active_u4 = act.u4.empty() ? nullptr : act.u4.data();
						oh.active_gamma_off = (act.has_even_zernike && !act.gamma_off.empty()) ? act.gamma_off.data() : nullptr;
						oh.active_f_freq = act.f_freq.empty() ? nullptr : act.f_freq.data();
					}
					else
					{
						oh.n_active = 0;
						oh.active_pix = nullptr;
						oh.active_w = nullptr;
						oh.active_xu2 = nullptr;
						oh.active_yu2 = nullptr;
						oh.active_two_xuyu = nullptr;
						oh.active_u4 = nullptr;
						oh.active_gamma_off = nullptr;
						oh.active_f_freq = nullptr;
					}
				}

				CudaCtfRefineConfig cfg;
				cfg.gpu_dev_id = gpu_dev_id;
				cfg.min_free_bytes = min_free_gpu_bytes;
				cfg.box_size = gpu_box_size;
				cfg.vol_xdim = static_cast<int>(p0.data.xdim);
				cfg.vol_ydim = static_cast<int>(p0.data.ydim);
				cfg.vol_zdim = static_cast<int>(p0.data.zdim);
				cfg.vol_start_y = static_cast<int>(STARTINGY(p0.data));
				cfg.vol_start_z = static_cast<int>(STARTINGZ(p0.data));
				const int r_max_ref = static_cast<int>(p0.r_max * p0.padding_factor);
				cfg.r_max_ref_2 = r_max_ref * r_max_ref;
				cfg.do_defocus = do_defocus_fit ? 1 : 0;
				cfg.do_bfac = do_bfac_fit ? 1 : 0;
				cfg.do_tilt = do_tilt_fit ? 1 : 0;
				cfg.do_aberr = do_aberr_fit ? 1 : 0;
				cfg.do_mag = do_mag_fit ? 1 : 0;
				cfg.keep_accum_in_vram = write_temp_files ? 0 : 1;
				cfg.nr_omp_threads = std::max(1, nr_omp_threads);
				const std::string effDefocusMode = do_defocus_fit ? defocusEstimator.getEffectiveFittingMode() : std::string();
				cfg.defocus_bf_kf_fixed = (want_defocus_compact && effDefocusMode.size() == 5 && effDefocusMode[4] == 'f') ? 1 : 0;
				cfg.defocus_only = (cfg.defocus_bf_kf_fixed && !defocusEstimator.needsFullObsPred()
				                 && effDefocusMode[0] == 'f' && effDefocusMode[1] != 'f'
				                 && effDefocusMode[2] == 'f' && effDefocusMode[3] == 'f') ? 1 : 0;

				std::string fail_reason;
				CudaCtfRefineContext* raw_ctx = cudaCtfRefineCreate(
					cfg,
					MULTIDIM_ARRAY(p0.data),
					MULTIDIM_ARRAY(p1.data),
					opticsHost.data(),
					ogc,
					gpu_batch_cap,
					gpu_fp64_ratio,
					fail_reason);

				if (raw_ctx)
				{
					gpu_ctx_guard.reset(raw_ctx);
					gpu_can_lbfgs = cudaCtfRefineUseGpuLbfgs(raw_ctx, gpu_max_lbfgs_particles);
					gpu_og_used.assign(ogc, 0);
					if (verb > 0)
					{
						std::cout << " + GPU Tier 2 active on device " << gpu_dev_id
						          << " (batch=" << gpu_batch_cap
						          << ", FP32:FP64=" << gpu_fp64_ratio
						          << ":1, L-BFGS=" << (gpu_can_lbfgs ? "GPU" : "CPU")
						          << ", opt=" << getCtfGpuOptMode() << ")" << std::endl;
					}
				}
				else if (verb > 0)
				{
					std::cout << " + GPU Tier 2 inactive (" << fail_reason
					          << "); continuing with fast CPU execution." << std::endl;
				}
			}
		}
		else if (verb > 0)
		{
			std::cout << " + GPU Tier 2 skipped ("
			          << (ctf_pad_blocks_gpu ? "--ctf_pad active for tilt/mag"
			                                 : (!box_ok ? "mixed optics box sizes" : "non-trilinear/non-3D reference"))
			          << "); continuing with fast CPU execution." << std::endl;
		}
	}

	auto drainGpuAccumulatorsToRam = [&]()
	{
		CudaCtfRefineContext* gpu_ctx = gpu_ctx_guard.ptr;
		if (!gpu_ctx || write_temp_files)
			return;
		const int ogc = obsModel.numberOfOpticsGroups();
		const size_t n2d = static_cast<size_t>(gpu_box_size) * static_cast<size_t>(gpu_box_size / 2 + 1);
		for (int og = 0; og < ogc; og++)
		{
			if (og >= static_cast<int>(gpu_og_used.size()) || !gpu_og_used[og])
				continue;

			if (do_tilt_fit)
			{
				std::vector<Complex> tmpXy(n2d);
				std::vector<RFLOAT> tmpW(n2d);
				if (cudaCtfRefineDownloadTilt(gpu_ctx, og, tmpXy.data(), tmpW.data()))
				{
					Complex* dstXy = nullptr;
					RFLOAT* dstW = nullptr;
					size_t cnt = 0;
					tiltEstimator.getRamBuffers(og, dstXy, dstW, cnt);
					for (size_t i = 0; i < cnt; i++)
					{
						dstXy[i] += tmpXy[i];
						dstW[i]  += tmpW[i];
					}
					tiltEstimator.markRamGroupUsed(og);
				}
			}
			if (do_aberr_fit)
			{
				std::vector<RFLOAT> tAxx(n2d), tAxy(n2d), tAyy(n2d), tBx(n2d), tBy(n2d);
				if (cudaCtfRefineDownloadAberr(gpu_ctx, og, tAxx.data(), tAxy.data(), tAyy.data(), tBx.data(), tBy.data()))
				{
					RFLOAT *dAxx = nullptr, *dAxy = nullptr, *dAyy = nullptr, *dBx = nullptr, *dBy = nullptr;
					size_t cnt = 0;
					aberrationEstimator.getRamBuffers(og, dAxx, dAxy, dAyy, dBx, dBy, cnt);
					for (size_t i = 0; i < cnt; i++)
					{
						dAxx[i] += tAxx[i];
						dAxy[i] += tAxy[i];
						dAyy[i] += tAyy[i];
						dBx[i]  += tBx[i];
						dBy[i]  += tBy[i];
					}
					aberrationEstimator.markRamGroupUsed(og);
				}
			}
			if (do_mag_fit)
			{
				std::vector<double> tMag(n2d * 5);
				if (cudaCtfRefineDownloadMag(gpu_ctx, og, tMag.data()))
				{
					double* dMag = nullptr;
					size_t numDoubles = 0;
					magnificationEstimator.getRamBuffer(og, dMag, numDoubles);
					for (size_t i = 0; i < numDoubles; i++)
					{
						dMag[i] += tMag[i];
					}
					magnificationEstimator.markRamGroupUsed(og);
				}
			}
			cudaCtfRefineResetOpticsAccumulators(gpu_ctx, og, do_tilt_fit, do_aberr_fit, do_mag_fit);
			gpu_og_used[og] = 0;
		}
	};

	auto fillGpuBatchParams = [&](const MetaDataTable& mdt, int b0, int n_b, CudaCtfParticleParams* outParams)
	{
		const int s_ref = reference.projectors[0].ori_size;
		const double pad = reference.projectors[0].padding_factor;
		const double angpix_ref = reference.angpix;

		#pragma omp parallel for num_threads(nr_omp_threads) if (n_b >= 8)
		for (int b = 0; b < n_b; b++)
		{
			const int p = b0 + b;
			const int og = obsModel.getOpticsGroup(mdt, p);
			const double ap = obsModel.getPixelSize(og);

			int randSubset = 1;
			mdt.getValue(EMDL_PARTICLE_RANDOM_SUBSET, randSubset, p);

			double xoff = 0.0, yoff = 0.0;
			mdt.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xoff, p);
			mdt.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, yoff, p);
			xoff /= ap;
			yoff /= ap;
			const double xshift = (xoff - gpu_box_size / 2) / static_cast<double>(-gpu_box_size);
			const double yshift = (yoff - gpu_box_size / 2) / static_cast<double>(-gpu_box_size);

			double rot = 0.0, tilt = 0.0, psi = 0.0;
			mdt.getValue(EMDL_ORIENT_ROT, rot, p);
			mdt.getValue(EMDL_ORIENT_TILT, tilt, p);
			mdt.getValue(EMDL_ORIENT_PSI, psi, p);

			Matrix2D<RFLOAT> A3D;
			Euler_angles2matrix(rot, tilt, psi, A3D);
			A3D = obsModel.applyAnisoMag(A3D, og);
			A3D = obsModel.applyScaleDifference(A3D, og, s_ref, angpix_ref);
			Matrix2D<RFLOAT> Ainv = A3D.inv() * static_cast<RFLOAT>(pad);

			CTF ctf;
			ctf.readByGroup(mdt, &obsModel, p);
			const double K1 = ctf.getK1();

			CudaCtfParticleParams& pp = outParams[b];
			pp.a00 = Ainv(0, 0); pp.a01 = Ainv(0, 1);
			pp.a10 = Ainv(1, 0); pp.a11 = Ainv(1, 1);
			pp.a20 = Ainv(2, 0); pp.a21 = Ainv(2, 1);
			pp.twopi_xshift = 2.0 * PI * xshift;
			pp.twopi_yshift = 2.0 * PI * yshift;
			pp.has_shift = !(ABS(xshift) < XMIPP_EQUAL_ACCURACY && ABS(yshift) < XMIPP_EQUAL_ACCURACY) ? 1 : 0;
			pp.half_idx = randSubset - 1;
			pp.og_idx = og;
			pp._pad0 = 0;
			pp.K1_Axx = K1 * ctf.getAxx();
			pp.K1_2Axy = 2.0 * K1 * ctf.getAxy();
			pp.K1_Ayy = K1 * ctf.getAyy();
			pp.K2 = ctf.getK2();
			pp.gamma_const = -ctf.getK5() - ctf.getK3();
			pp.K4 = ctf.getK4();
			pp.scale = ctf.scale;
			pp.dose = ctf.dose;
			pp.inv_s_angpix = 1.0 / (static_cast<double>(gpu_box_size) * ap);
		}
	};

	auto copyRealBatchToPinned = [&](const std::vector<MultidimArray<RFLOAT>>& realImgs, int b0, int n_b, double* h_real)
	{
		const size_t box_pix = static_cast<size_t>(gpu_box_size) * static_cast<size_t>(gpu_box_size);
		#pragma omp parallel for num_threads(nr_omp_threads) if (n_b >= 8)
		for (int b = 0; b < n_b; b++)
		{
			const RFLOAT* src = MULTIDIM_ARRAY(realImgs[b0 + b]);
			double* dst = h_real + static_cast<size_t>(b) * box_pix;
			if constexpr (sizeof(RFLOAT) == sizeof(double))
			{
				std::memcpy(dst, src, box_pix * sizeof(double));
			}
			else
			{
				for (size_t k = 0; k < box_pix; k++)
					dst[k] = static_cast<double>(src[k]);
			}
		}
	};
#endif // _CUDA_ENABLED

	// Single-micrograph async I/O prefetch with ref-counted FD cache and ranged POSIX_FADV_DONTNEED
	MrcsFastReader::MrcsFdCache fd_cache;
	PoolPrefetch::AsyncPoolLoader prefetcher;
	prefetcher.setFdCache(&fd_cache, /*advise_dontneed=*/true);

	std::unordered_map<std::string, std::string> scratch_stack_cache;
	auto buildMicrographImageList = [&](const MetaDataTable& mdt) -> std::vector<FileName>
	{
		const long pc = mdt.numberOfObjects();
		std::vector<FileName> fns(pc);
		for (long p = 0; p < pc; p++)
		{
			FileName fn_img;
			mdt.getValue(EMDL_IMAGE_NAME, fn_img, p);
			if (!fn_scratch.empty())
			{
				long int imgno = 0;
				FileName fn_stack;
				fn_img.decompose(imgno, fn_stack);
				if (!fn_stack.empty())
				{
					auto it = scratch_stack_cache.find(fn_stack);
					if (it == scratch_stack_cache.end())
					{
						FileName fn_path = (fn_stack.find('#') == std::string::npos) ? fn_stack.removeFileFormat() : fn_stack;
						std::string fmt_suffix = (fn_path.size() < fn_stack.size()) ? fn_stack.substr(fn_path.size()) : std::string();
						std::string rel = fn_path;
						while (!rel.empty() && rel[0] == '/')
							rel.erase(rel.begin());
						std::string cand = fn_scratch;
						if (!cand.empty() && cand.back() != '/')
							cand.push_back('/');
						cand += rel;
						struct stat st;
						if (!rel.empty() && ::stat(cand.c_str(), &st) == 0 && S_ISREG(st.st_mode))
							it = scratch_stack_cache.emplace(fn_stack, cand + fmt_suffix).first;
						else
							it = scratch_stack_cache.emplace(fn_stack, std::string()).first;
					}
					if (!it->second.empty())
					{
						if (imgno > 0)
						{
							FileName composed;
							composed.compose(imgno, it->second);
							fn_img = composed;
						}
						else
						{
							fn_img = it->second;
						}
					}
				}
			}
			fns[p] = fn_img;
		}
		return fns;
	};

	// Prime async prefetcher with first micrograph
	prefetcher.submit(buildMicrographImageList(unfinishedMdts[mg_indices[0]]));

	long nr_done = 0;
	FileName prevdir = "";

	for (long idx = 0; idx < my_nr_micrographs; idx++)
	{
		// Abort through the pipeline_control system (calls MPI_Abort under MPI to prevent deadlock)
		if (pipeline_control_check_abort_job())
		{
			prefetcher.shutdown();
			abortJob();
		}

		const long g = mg_indices[idx];
		MetaDataTable& mdt = unfinishedMdts[g];

		// Take prefetched real-space particle images and immediately submit next micrograph
		std::vector<MultidimArray<RFLOAT>> realImgs;
		prefetcher.waitAndTake(realImgs);
		if (idx + 1 < my_nr_micrographs)
		{
			prefetcher.submit(buildMicrographImageList(unfinishedMdts[mg_indices[idx + 1]]));
		}

		// Make sure output directory exists whenever per-micrograph files (.star/.mrc/.eps) may be written
		if (need_subdirs)
		{
			FileName newdir = getOutputFilenameRoot(mdt, outPath);
			newdir = newdir.beforeLastOf("/");
			if (newdir != prevdir)
			{
				ensureDirectoryExists(newdir);
				prevdir = newdir;
			}
		}

		bool handled_on_gpu = false;
		bool stageA_done_on_gpu = false;

#ifdef _CUDA_ENABLED
		if (gpu_ctx_guard.ptr != nullptr)
		{
			const int pc = static_cast<int>(mdt.numberOfObjects());
			bool dims_match = (pc == static_cast<int>(realImgs.size()) && pc > 0);
			for (int p = 0; dims_match && p < pc; p++)
			{
				if (realImgs[p].ydim != gpu_box_size || realImgs[p].xdim != gpu_box_size)
					dims_match = false;
			}

			if (dims_match)
			{
				CudaCtfRefineContext* gpu_ctx = gpu_ctx_guard.ptr;
				const int gpu_sh = gpu_box_size / 2 + 1;
				const size_t n2d = static_cast<size_t>(gpu_box_size) * static_cast<size_t>(gpu_sh);
				const bool need_stageA = do_defocus_fit || do_bfac_fit;
				const bool need_stageB = do_tilt_fit || do_aberr_fit || do_mag_fit;
				const bool need_host_obs_pred = do_bfac_fit || (do_defocus_fit && defocusEstimator.needsFullObsPred());
				const bool need_defocus_compact = do_defocus_fit && !defocusEstimator.isBruteForceOnly();
				const bool single_batch = (pc <= gpu_batch_cap);

				std::vector<int> presentOgs;
				if (need_stageB)
				{
					presentOgs = obsModel.getOptGroupsPresent_zeroBased(mdt);
					if (write_temp_files)
					{
						for (int og : presentOgs)
							cudaCtfRefineResetOpticsAccumulators(gpu_ctx, og, do_tilt_fit, do_aberr_fit, do_mag_fit);
					}
				}

				bool gpu_ok = true;
				bool stageB_partial = false;
				const bool async_stageB = (getCtfGpuOptMode() >= 1);

				if (!need_stageA)
				{
					// Pure Stage B (Tilt / Aberration / Magnification): zero host 2D downloads per micrograph
					// With RELION_CTF_GPU_OPT >= 1, double-buffered pinned staging overlaps host packing with GPU work.
					for (int b0 = 0; gpu_ok && b0 < pc; b0 += gpu_batch_cap)
					{
						const int n_b = std::min(gpu_batch_cap, pc - b0);
						CudaCtfParticleParams* h_params = nullptr;
						double* h_real = cudaCtfRefineAcquireBatchInput(gpu_ctx, &h_params);
						if (!h_real || !h_params) { gpu_ok = false; break; }

						copyRealBatchToPinned(realImgs, b0, n_b, h_real);
						fillGpuBatchParams(mdt, b0, n_b, h_params);

						if (!cudaCtfRefineRunObsAndPred(gpu_ctx, n_b, do_aberr_fit || do_mag_fit, do_tilt_fit))
						{
							gpu_ok = false;
							break;
						}
						stageB_partial = true;
						if (!cudaCtfRefineAccumulateEstimators(gpu_ctx, n_b, do_tilt_fit, do_aberr_fit, do_mag_fit, !async_stageB))
						{
							gpu_ok = false;
						}
					}
				}
				else
				{
					// Stage A (Defocus and/or B-factor) -> updates mdt -> optional Stage B using updated CTF
					const bool need_predT_A = true;
					const bool need_predNT_A = single_batch && do_tilt_fit;

					std::vector<int> partOg;
					std::vector<size_t> partOffsets;
					std::vector<double> compactP2, compactOP, partO2Sum;
					size_t totalActive = 0;
					bool use_gpu_lbfgs_mg = false;
					bool skip_host_compact = false;

					if (need_defocus_compact)
					{
						const auto& activeByOg = defocusEstimator.getActivePixelsByGroup();
						partOg.resize(pc);
						partOffsets.resize(pc);
						for (int p = 0; p < pc; p++)
						{
							const int og = obsModel.getOpticsGroup(mdt, p);
							partOg[p] = og;
							partOffsets[p] = totalActive;
							totalActive += activeByOg[og].pix_idx.size();
						}
						use_gpu_lbfgs_mg = gpu_can_lbfgs && (pc <= gpu_max_lbfgs_particles);
						skip_host_compact = use_gpu_lbfgs_mg && (getCtfGpuOptMode() >= 1) && (getCtfRegFastMode() == 1);
						if (!skip_host_compact)
						{
							compactP2.resize(totalActive);
							compactOP.resize(totalActive);
						}
						partO2Sum.resize(pc, 0.0);
					}

					std::vector<Image<Complex>> hostObs, hostPredT;
					std::vector<Complex> batchObsTmp, batchPredTmp;
					if (need_host_obs_pred)
					{
						hostObs.resize(pc);
						hostPredT.resize(pc);
						batchObsTmp.resize(static_cast<size_t>(std::min(pc, gpu_batch_cap)) * n2d);
						batchPredTmp.resize(static_cast<size_t>(std::min(pc, gpu_batch_cap)) * n2d);
					}

					for (int b0 = 0; gpu_ok && b0 < pc; b0 += gpu_batch_cap)
					{
						const int n_b = std::min(gpu_batch_cap, pc - b0);
						CudaCtfParticleParams* h_params = nullptr;
						double* h_real = cudaCtfRefineAcquireBatchInput(gpu_ctx, &h_params);
						if (!h_real || !h_params) { gpu_ok = false; break; }

						copyRealBatchToPinned(realImgs, b0, n_b, h_real);
						fillGpuBatchParams(mdt, b0, n_b, h_params);

						if (!cudaCtfRefineRunObsAndPred(gpu_ctx, n_b, need_predT_A, need_predNT_A))
						{
							gpu_ok = false;
							break;
						}

						if (need_defocus_compact)
						{
							const auto& activeByOg = defocusEstimator.getActivePixelsByGroup();
							size_t batch_active = 0;
							for (int b = 0; b < n_b; b++)
								batch_active += activeByOg[partOg[b0 + b]].pix_idx.size();

							if (!cudaCtfRefineExtractDefocusCompact(
									gpu_ctx, n_b, b0,
									partOffsets.data() + b0, batch_active,
									(skip_host_compact || compactP2.empty()) ? nullptr : (compactP2.data() + partOffsets[b0]),
									(skip_host_compact || compactOP.empty()) ? nullptr : (compactOP.data() + partOffsets[b0]),
									skip_host_compact ? nullptr : (partO2Sum.data() + b0),
									use_gpu_lbfgs_mg))
							{
								gpu_ok = false;
								break;
							}
						}

						if (need_host_obs_pred)
						{
							if (!cudaCtfRefineDownloadObsPred(gpu_ctx, n_b, batchObsTmp.data(), batchPredTmp.data()))
							{
								gpu_ok = false;
								break;
							}
							for (int b = 0; b < n_b; b++)
							{
								hostObs[b0 + b].data.resizeNoCp(1, 1, gpu_box_size, gpu_sh);
								hostPredT[b0 + b].data.resizeNoCp(1, 1, gpu_box_size, gpu_sh);
								std::memcpy(MULTIDIM_ARRAY(hostObs[b0 + b].data),
								            batchObsTmp.data() + static_cast<size_t>(b) * n2d,
								            n2d * sizeof(Complex));
								std::memcpy(MULTIDIM_ARRAY(hostPredT[b0 + b].data),
								            batchPredTmp.data() + static_cast<size_t>(b) * n2d,
								            n2d * sizeof(Complex));
							}
						}
					}

					if (gpu_ok)
					{
						if (use_gpu_lbfgs_mg)
						{
							if (!cudaCtfRefinePrepareGpuLbfgs(gpu_ctx, pc, partOg.data(), partOffsets.data()))
							{
								if (skip_host_compact && totalActive > 0)
								{
									compactP2.resize(totalActive);
									compactOP.resize(totalActive);
									if (!cudaCtfRefineDownloadLbfgsCompact(
											gpu_ctx, pc, partOg.data(), partOffsets.data(), totalActive,
											compactP2.data(), compactOP.data(), partO2Sum.data()))
									{
										gpu_ok = false;
									}
								}
								use_gpu_lbfgs_mg = false;
							}
						}

						if (gpu_ok && do_defocus_fit)
						{
							if (need_defocus_compact)
							{
								defocusEstimator.processMicrographCompact(
									g, mdt, partOg, partOffsets,
									std::move(compactP2), std::move(compactOP), std::move(partO2Sum),
									use_gpu_lbfgs_mg ? gpu_ctx : nullptr,
									need_host_obs_pred ? &hostObs : nullptr,
									need_host_obs_pred ? &hostPredT : nullptr);
							}
							else
							{
								defocusEstimator.processMicrograph(g, mdt, hostObs, hostPredT);
							}
						}

						if (gpu_ok && do_bfac_fit)
						{
							bfactorEstimator.processMicrograph(g, mdt, hostObs, hostPredT, do_ctf_padding);
						}
						if (gpu_ok)
							stageA_done_on_gpu = true;

						if (gpu_ok && need_stageB)
						{
							if (single_batch)
							{
								// Reuse resident d_obs / d_predT / d_predNT with updated CTF params
								CudaCtfParticleParams* h_params = nullptr;
								if (!cudaCtfRefineAcquireBatchInput(gpu_ctx, &h_params) || !h_params)
								{
									gpu_ok = false;
								}
								else
								{
									fillGpuBatchParams(mdt, 0, pc, h_params);
									if (!cudaCtfRefineUpdateBatchParams(gpu_ctx, pc))
									{
										gpu_ok = false;
									}
									else
									{
										stageB_partial = true;
										if (!cudaCtfRefineAccumulateEstimators(gpu_ctx, pc, do_tilt_fit, do_aberr_fit, do_mag_fit, !async_stageB))
										{
											gpu_ok = false;
										}
									}
								}
							}
							else
							{
								for (int b0 = 0; gpu_ok && b0 < pc; b0 += gpu_batch_cap)
								{
									const int n_b = std::min(gpu_batch_cap, pc - b0);
									CudaCtfParticleParams* h_params = nullptr;
									double* h_real = cudaCtfRefineAcquireBatchInput(gpu_ctx, &h_params);
									if (!h_real || !h_params) { gpu_ok = false; break; }

									copyRealBatchToPinned(realImgs, b0, n_b, h_real);
									fillGpuBatchParams(mdt, b0, n_b, h_params);

									if (!cudaCtfRefineRunObsAndPred(gpu_ctx, n_b, do_aberr_fit || do_mag_fit, do_tilt_fit))
									{
										gpu_ok = false;
										break;
									}
									stageB_partial = true;
									if (!cudaCtfRefineAccumulateEstimators(gpu_ctx, n_b, do_tilt_fit, do_aberr_fit, do_mag_fit, !async_stageB))
									{
										gpu_ok = false;
									}
								}
							}
						}
					}
				}

				if (gpu_ok)
				{
					if (need_stageB)
					{
						if (write_temp_files)
						{
							// Disk mode: download per-micrograph accumulators and write .mrc checkpoints
							for (int og : presentOgs)
							{
								if (do_tilt_fit)
								{
									Image<Complex> xySum(gpu_sh, gpu_box_size);
									Image<RFLOAT> wSum(gpu_sh, gpu_box_size);
									if (!cudaCtfRefineDownloadTilt(gpu_ctx, og, MULTIDIM_ARRAY(xySum.data), MULTIDIM_ARRAY(wSum.data)))
										gpu_ok = false;
									else
										tiltEstimator.writeMicrographResults(mdt, og, xySum, wSum);
								}
								if (gpu_ok && do_aberr_fit)
								{
									Image<RFLOAT> Axx(gpu_sh, gpu_box_size), Axy(gpu_sh, gpu_box_size),
									              Ayy(gpu_sh, gpu_box_size), bx(gpu_sh, gpu_box_size),
									              by(gpu_sh, gpu_box_size);
									if (!cudaCtfRefineDownloadAberr(gpu_ctx, og,
											MULTIDIM_ARRAY(Axx.data), MULTIDIM_ARRAY(Axy.data),
											MULTIDIM_ARRAY(Ayy.data), MULTIDIM_ARRAY(bx.data),
											MULTIDIM_ARRAY(by.data)))
										gpu_ok = false;
									else
										aberrationEstimator.writeMicrographResults(mdt, og, Axx, Axy, Ayy, bx, by);
								}
								if (gpu_ok && do_mag_fit)
								{
									Volume<Equation2x2> magEq(gpu_sh, gpu_box_size, 1);
									if (!cudaCtfRefineDownloadMag(gpu_ctx, og, reinterpret_cast<double*>(magEq.data())))
										gpu_ok = false;
									else
										magnificationEstimator.writeMicrographResults(mdt, og, magEq);
								}
								cudaCtfRefineResetOpticsAccumulators(gpu_ctx, og, do_tilt_fit, do_aberr_fit, do_mag_fit);
							}
						}
						else
						{
							for (int og : presentOgs)
							{
								if (og >= 0 && og < static_cast<int>(gpu_og_used.size()))
									gpu_og_used[og] = 1;
							}
						}
					}
				}

				if (gpu_ok)
				{
					handled_on_gpu = true;
				}
				else
				{
					if (stageB_partial && !write_temp_files)
					{
						prefetcher.shutdown();
						gpu_ctx_guard.reset(nullptr);
						REPORT_ERROR_STR("ERROR: CUDA runtime error mid-accumulation on micrograph " << g
						                 << " in RAM mode (cannot safely resume without double-counting). Re-run on CPU or with --write_temp_files.");
					}
					// Drain any previously accumulated RAM-mode GPU results before disabling GPU Tier 2
					if (verb > 0)
					{
						std::cerr << " + WARNING: GPU Tier 2 runtime error on micrograph " << g
						          << "; falling back to CPU for remaining micrographs." << std::endl;
					}
					drainGpuAccumulatorsToRam();
					gpu_ctx_guard.reset(nullptr);
				}
			}
			else
			{
				// Dimension mismatch on this micrograph: drain RAM accumulators and use CPU for this micrograph
				drainGpuAccumulatorsToRam();
			}
		}
#endif // _CUDA_ENABLED

		if (!handled_on_gpu)
		{
			// Fast CPU path: aligned cached R2C FFT + fused normalization/centering
			std::vector<Image<Complex>> obs =
				StackHelper::transformLoadedStackFS(realImgs, mdt, nr_omp_threads, true, &obsModel);

			// Deduplicated reference predictions (applyCtf=false, applyShift=false, applyMtf=true):
			// - predSameT (defocus/bfac) and predOppT (aberr/mag) are 100% identical -> share predT!
			// - When both predNT (tilt) and predT are needed, extract 3D slice ONCE via predictAllPair!
			std::vector<Image<Complex>> predT, predNT;
			const std::vector<Image<Complex>>* predTiltPtr = nullptr;

			if (need_predT_flag && need_predNT_flag)
			{
				if (has_odd_zernike)
				{
					reference.predictAllPair(
						mdt, obsModel, ReferenceMap::Own, nr_omp_threads,
						predNT, predT, /*applyMtf=*/true);
					predTiltPtr = &predNT;
				}
				else
				{
					predT = reference.predictAll(
						mdt, obsModel, ReferenceMap::Own, nr_omp_threads,
						false, false, false, true, false);
					predTiltPtr = &predT;
				}
			}
			else if (need_predT_flag)
			{
				predT = reference.predictAll(
					mdt, obsModel, ReferenceMap::Own, nr_omp_threads,
					false, true, false, true, false);
			}
			else if (need_predNT_flag)
			{
				predNT = reference.predictAll(
					mdt, obsModel, ReferenceMap::Own, nr_omp_threads,
					false, false, false, true, false);
				predTiltPtr = &predNT;
			}

			if (do_defocus_fit && !stageA_done_on_gpu)
			{
				defocusEstimator.processMicrograph(g, mdt, obs, predT);
			}

			// B-factor fit is always performed after the defocus fit (so it can use the optimal CTFs)
			// The prediction is *not* CTF-weighted, so an up-to-date CTF can be used internally
			if (do_bfac_fit && !stageA_done_on_gpu)
			{
				bfactorEstimator.processMicrograph(g, mdt, obs, predT, do_ctf_padding);
			}

			if (do_tilt_fit)
			{
				tiltEstimator.processMicrograph(g, mdt, obs, *predTiltPtr, do_ctf_padding);
			}

			if (do_aberr_fit)
			{
				aberrationEstimator.processMicrograph(g, mdt, obs, predT);
			}

			if (do_mag_fit)
			{
				// Fix --ctf_pad --fit_aniso crash: applyCtf == false, so applyCtfPadding MUST be false
				std::vector<Volume<t2Vector<Complex>>> predGradient =
					reference.predictAllComplexGradients(
						mdt, obsModel, ReferenceMap::Opposite, nr_omp_threads,
						false, true, false, true, false);

				magnificationEstimator.processMicrograph(g, mdt, obs, predT, predGradient, do_ctf_padding);
			}
		}

		nr_done++;

		if (verb > 0 && nr_done % barstep == 0)
		{
			progress_bar(nr_done);
		}
	}

	prefetcher.shutdown();

#ifdef _CUDA_ENABLED
	// In RAM mode, download all GPU-resident per-optics-group accumulators once after the loop
	drainGpuAccumulatorsToRam();
	gpu_ctx_guard.reset(nullptr);
#endif

	if (verb > 0)
	{
		progress_bar(my_nr_micrographs);
	}
}

void CtfRefiner::run()
{
	if (do_defocus_fit || do_bfac_fit || do_tilt_fit || do_aberr_fit || do_mag_fit)
	{
		processSubsetMicrographs(0, static_cast<long>(unfinishedMdts.size()) - 1);
	}

	finalise();
}

void CtfRefiner::finalise()
{
	std::vector<MetaDataTable> mdtOut;
	std::vector<FileName> fn_eps, fn_eps_earlier, fn_eps_later;

	// Combine metadata-tables and eps-plots for the B-factor or defocus fit.
	// Note: only micrographs for which the defoci or B-factors were estimated (either now or before)
	// will end up in mdtOut - micrographs excluded through min_MG and max_MG will not.

	if (do_bfac_fit || do_defocus_fit)
	{
		mdtOut = merge(allMdts, fn_eps_later);
	}
	else
	{
		mdtOut = allMdts;
	}

	// ...and for the magnification fit
	if (do_mag_fit)
	{
		magnificationEstimator.parametricFit(mdtOut, obsModel.opticsMdt, fn_eps_earlier);
	}

	// Sum up the per-pixel beamtilt fits of all micrographs and fit a parametric model to them.
	// Then, write the beamtilt parameters into obsModel.opticsMdt
	if (do_tilt_fit)
	{
		tiltEstimator.parametricFit(mdtOut, obsModel.opticsMdt, fn_eps_earlier);
	}

	// Do the equivalent for the symmetrical aberrations...
	if (do_aberr_fit)
	{
		aberrationEstimator.parametricFit(mdtOut, obsModel.opticsMdt, fn_eps_earlier);
	}

	// Make sure to have the EPS from fn_eps_earlier before the ones from fn_eps_later
	// Sort earlier fn_eps, because openMP may have resulted in random order in optics groups
	std::sort(fn_eps_earlier.begin(), fn_eps_earlier.end());
	fn_eps.reserve( fn_eps_earlier.size() + fn_eps_later.size() ); // preallocate memory
	fn_eps.insert( fn_eps.end(), fn_eps_earlier.begin(), fn_eps_earlier.end() );
	fn_eps.insert( fn_eps.end(), fn_eps_later.begin(), fn_eps_later.end() );
	if (fn_eps.size() > 0)
	{
		joinMultipleEPSIntoSinglePDF(outPath + "logfile.pdf", fn_eps);
		if (verb > 0)
		{
			std::cout << " + Written out : " << outPath << "logfile.pdf" << std::endl;
		}
	}

	MetaDataTable mdtOutAll = StackHelper::merge(mdtOut);

	obsModel.save(mdtOutAll, outPath + "particles_ctf_refine.star");

	if (verb > 0)
	{
		std::cout << " + Done! Written out : " << outPath << "particles_ctf_refine.star" << std::endl;
	}
}

std::vector<MetaDataTable> CtfRefiner::merge(const std::vector<MetaDataTable>& mdts, std::vector<FileName> &fn_eps )
{
	const long gc = static_cast<long>(mdts.size());

	if (verb > 0)
	{
		std::cout << " + Combining data for all micrographs " << std::endl;
		init_progress_bar(gc);
	}

	std::vector<MetaDataTable> mdtOut;
	mdtOut.reserve(static_cast<size_t>(gc));

	if (!write_temp_files)
	{
		// RAM mode: unfinishedMdts already contains all updated CTF columns (gathered across MPI ranks in run())
		for (long g = 0; g < gc; g++)
		{
			mdtOut.push_back(unfinishedMdts[g]);

			std::string outRoot = getOutputFilenameRoot(unfinishedMdts[g], outPath);
			if (exists(outRoot + "_ctf-refine_fit.eps"))
			{
				fn_eps.push_back(outRoot + "_ctf-refine_fit.eps");
			}
			if (exists(outRoot + "_bfactor_fit.eps"))
			{
				fn_eps.push_back(outRoot + "_bfactor_fit.eps");
			}

			if (verb > 0)
			{
				progress_bar(g);
			}
		}
	}
	else
	{
		// Disk-backed / continuation mode: read back per-micrograph STAR checkpoints
		for (long g = 0; g < gc; g++)
		{
			std::string outRoot = getOutputFilenameRoot(mdts[g], outPath);

			MetaDataTable mdt;

			// If a B-factor fit has been performed, then this has been done after a potential defocus fit,
			// so the B-factor fit files are always more up-to-date.
			if (do_bfac_fit)
			{
				// Read in STAR file with B-factor fit data
				mdt.read(outRoot+"_bfactor_fit.star");
			}
			else if (do_defocus_fit)
			{
				// Read in STAR file with defocus fit data
				mdt.read(outRoot+"_defocus_fit.star");
			}

			mdtOut.push_back(mdt);

			if (exists(outRoot+"_ctf-refine_fit.eps"))
			{
				fn_eps.push_back(outRoot+"_ctf-refine_fit.eps");
			}

			if (exists(outRoot+"_bfactor_fit.eps"))
			{
				fn_eps.push_back(outRoot+"_bfactor_fit.eps");
			}

			if (verb > 0)
			{
				progress_bar(g);
			}
		}
	}

	if (verb > 0)
	{
		progress_bar(gc);
	}

	return mdtOut;
}

int CtfRefiner::getVerbosityLevel()
{
	return verb;
}

FileName CtfRefiner::getOutputFilenameRoot(const MetaDataTable &mdt, std::string outPath)
{
	FileName fn_mic;
	mdt.getValue(EMDL_MICROGRAPH_NAME, fn_mic, 0);
	FileName fn_pre, fn_jobnr, fn_post;
	decomposePipelineFileName(fn_mic, fn_pre, fn_jobnr, fn_post);

	return outPath + fn_post.withoutExtension();
}
