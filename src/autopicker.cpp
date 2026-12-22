
/***************************************************************************
 *
 * Author: "Sjors H.W. Scheres"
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
#include "src/autopicker.h"
#include "src/topaz_daemon.h"
#include "src/fftw_plan_cache.h"
#include <src/jaz/single_particle/new_ft.h>
#ifdef _CUDA_ENABLED
#include "src/acc/cuda/cuda_reconstruct.h"
#endif

#include <algorithm>
#include <atomic>
#include <exception>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/statvfs.h>
#include <thread>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// Intentionally leaked process-wide cache of reusable single-precision NewFFT::FloatPlan
// instances (FFTW_UNALIGNED). NEVER a function-local static with destructor because
// NewFFT::FloatPlan::Plan::~Plan() uses `#pragma omp critical(...)`, which crashes if run
// during atexit after libgomp teardown.
class TopazFloatPlanCache
{
public:
	static TopazFloatPlanCache& instance()
	{
		static TopazFloatPlanCache *inst = new TopazFloatPlanCache();
		return *inst;
	}

	NewFFT::FloatPlan get(int w, int h)
	{
		const std::pair<int, int> key(w, h);
		std::lock_guard<std::mutex> lk(mu_);
		auto it = plans_.find(key);
		if (it != plans_.end())
			return it->second;
		NewFFT::FloatPlan plan(w, h, 1, FFTW_ESTIMATE);
		plans_.emplace(key, plan);
		return plan;
	}

private:
	std::mutex mu_;
	std::map<std::pair<int, int>, NewFFT::FloatPlan> plans_;
};

// Bit-exact per-thread Gaussian RNG matching stock RELION's init_random_generator() + rnd_gaus()
// (glibc TYPE_3 31-word LFSR via initstate_r/random_r + local Box-Muller state).
struct ThreadGausRng
{
#ifdef __GLIBC__
	char statebuf[128];
	struct random_data rdata;
#else
	std::mt19937 gen;
#endif
	float X1, X2;
	int call;

	explicit ThreadGausRng(unsigned int seed) : X1(0.f), X2(0.f), call(0)
	{
#ifdef __GLIBC__
		std::memset(&rdata, 0, sizeof(rdata));
		std::memset(statebuf, 0, sizeof(statebuf));
		initstate_r(seed, statebuf, sizeof(statebuf), &rdata);
#else
		gen.seed(seed);
#endif
	}

	inline int nextInt()
	{
#ifdef __GLIBC__
		int32_t val = 0;
		random_r(&rdata, &val);
		return (int)val;
#else
		return (int)(gen() % ((unsigned)RAND_MAX + 1u));
#endif
	}

	inline float gaus(float mu, float sigma)
	{
		if (sigma == 0.f)
			return mu;
		if (call == 1)
		{
			call = 0;
			return (mu + sigma * (float)X2);
		}
		float U1, U2, W, mult;
		do
		{
			U1 = -1 + ((float)nextInt() / RAND_MAX) * 2;
			U2 = -1 + ((float)nextInt() / RAND_MAX) * 2;
			W = pow(U1, 2) + pow(U2, 2);
		}
		while (W >= 1 || W == 0);

		mult = sqrt((-2 * log(W)) / W);
		X1 = U1 * mult;
		X2 = U2 * mult;
		call = 1;
		return (mu + sigma * (float)X1);
	}
};

struct LoGThreadFftContext
{
#ifndef RELION_SINGLE_PRECISION
	relion_fftw::AlignedBuffer<double> mic_real;
	relion_fftw::AlignedBuffer<fftw_complex> mic_fourier;
	relion_fftw::AlignedBuffer<fftw_complex> work_fourier;
	relion_fftw::AlignedBuffer<double> work_real;
	fftw_plan plan_r2c;
	fftw_plan plan_c2r;
	int cached_mic_size;
	int cached_work_size;

	LoGThreadFftContext()
		: plan_r2c(NULL), plan_c2r(NULL), cached_mic_size(0), cached_work_size(0) {}

	void ensure(int mic_size, int work_size)
	{
		if (cached_mic_size != mic_size)
		{
			mic_real.ensure((size_t)mic_size * (size_t)mic_size);
			mic_fourier.ensure((size_t)mic_size * (size_t)(mic_size / 2 + 1));
			plan_r2c = relion_fftw::AlignedPlanCache2D::getR2C(mic_size, mic_size);
			cached_mic_size = mic_size;
		}
		if (cached_work_size != work_size)
		{
			work_fourier.ensure((size_t)work_size * (size_t)(work_size / 2 + 1));
			work_real.ensure((size_t)work_size * (size_t)work_size);
			plan_c2r = relion_fftw::AlignedPlanCache2D::getC2R(work_size, work_size);
			cached_work_size = work_size;
		}
	}
#endif
};

// Recursively remove a directory tree (used for /dev/shm and $TMPDIR staging cleanup)
void removeDirTree(const std::string &dir_path)
{
	if (dir_path.empty() || dir_path == "/" || dir_path == "/dev/shm" || dir_path == "/tmp")
		return;
	DIR *dp = opendir(dir_path.c_str());
	if (dp == NULL)
	{
		unlink(dir_path.c_str());
		return;
	}
	struct dirent *de;
	while ((de = readdir(dp)) != NULL)
	{
		if (std::strcmp(de->d_name, ".") == 0 || std::strcmp(de->d_name, "..") == 0)
			continue;
		std::string child = dir_path + "/" + de->d_name;
		struct stat st;
		if (lstat(child.c_str(), &st) == 0 && S_ISDIR(st.st_mode))
			removeDirTree(child);
		else
			unlink(child.c_str());
	}
	closedir(dp);
	rmdir(dir_path.c_str());
}

// Signal-guarded cleanup for Topaz training /dev/shm or $TMPDIR staging directory
static char g_train_stage_dir[PATH_MAX] = {0};
static void (*g_prev_sigterm)(int) = SIG_DFL;
static void (*g_prev_sigint)(int) = SIG_DFL;

void topazTrainSignalHandler(int sig)
{
	if (g_train_stage_dir[0] != '\0')
	{
#if defined(__linux__) && defined(SYS_getdents64)
		// Async-signal-safe cleanup using open/SYS_getdents64/unlinkat/rmdir (zero heap/stdio calls)
		int dirfd = open(g_train_stage_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
		if (dirfd >= 0)
		{
			struct linux_dirent64_local
			{
				uint64_t d_ino;
				int64_t d_off;
				unsigned short d_reclen;
				unsigned char d_type;
				char d_name[];
			};
			alignas(8) char buf[4096];
			for (;;)
			{
				long nread = syscall(SYS_getdents64, dirfd, buf, sizeof(buf));
				if (nread <= 0) break;
				for (long bpos = 0; bpos + static_cast<long>(offsetof(linux_dirent64_local, d_name)) < nread; )
				{
					const struct linux_dirent64_local *d =
						reinterpret_cast<const struct linux_dirent64_local *>(buf + bpos);
					if (d->d_reclen == 0 || bpos + d->d_reclen > nread) break;
					const char *nm = d->d_name;
					if (!(nm[0] == '.' && (nm[1] == '\0' || (nm[1] == '.' && nm[2] == '\0'))))
						unlinkat(dirfd, nm, 0);
					bpos += d->d_reclen;
				}
			}
			close(dirfd);
		}
#endif
		rmdir(g_train_stage_dir);
		g_train_stage_dir[0] = '\0';
	}
	std::signal(sig, SIG_DFL);
	raise(sig);
}

struct TrainStageCleanupGuard
{
	std::string stage_dir;
	bool own_stage;
	bool active;

	TrainStageCleanupGuard(const std::string &dir, bool own)
		: stage_dir(dir), own_stage(own), active(false)
	{
		if (own_stage && !stage_dir.empty() && stage_dir.size() < sizeof(g_train_stage_dir))
		{
			std::strncpy(g_train_stage_dir, stage_dir.c_str(), sizeof(g_train_stage_dir) - 1);
			g_train_stage_dir[sizeof(g_train_stage_dir) - 1] = '\0';
			g_prev_sigterm = std::signal(SIGTERM, topazTrainSignalHandler);
			g_prev_sigint = std::signal(SIGINT, topazTrainSignalHandler);
			active = true;
		}
	}

	void cleanupNow()
	{
		if (active)
		{
			g_train_stage_dir[0] = '\0';
			std::signal(SIGTERM, g_prev_sigterm);
			std::signal(SIGINT, g_prev_sigint);
			active = false;
		}
		if (own_stage && !stage_dir.empty())
		{
			removeDirTree(stage_dir);
			own_stage = false;
		}
	}

	~TrainStageCleanupGuard()
	{
		cleanupNow();
	}
};

// Parse GPU IDs without CUDA runtime (used for Topaz when RELION is compiled with -DCUDA=OFF)
bool parseGpuIdsNoCuda(const std::string &gpu_ids, std::vector<int> &devices_out)
{
	devices_out.clear();
	if (gpu_ids.empty() || gpu_ids == "default" || gpu_ids.rfind("--", 0) == 0)
	{
		devices_out.push_back(0);
		return true;
	}
	size_t pos = 0;
	while (pos < gpu_ids.size())
	{
		while (pos < gpu_ids.size() && (gpu_ids[pos] == ':' || gpu_ids[pos] == ',' || gpu_ids[pos] == ' ' || gpu_ids[pos] == '\t'))
			pos++;
		if (pos >= gpu_ids.size())
			break;
		size_t end = pos;
		while (end < gpu_ids.size() && gpu_ids[end] != ':' && gpu_ids[end] != ',' && gpu_ids[end] != ' ' && gpu_ids[end] != '\t')
			end++;
		std::string tok = gpu_ids.substr(pos, end - pos);
		char *eptr = NULL;
		long val = std::strtol(tok.c_str(), &eptr, 10);
		if (eptr != tok.c_str() && *eptr == '\0' && val >= 0)
			devices_out.push_back((int)val);
		pos = end;
	}
	return !devices_out.empty();
}

int getAutopickIoThreads(int nr_threads)
{
	int cap = 4;
	const char *env = std::getenv("RELION_AUTOPICK_IO_THREADS");
	if (env != NULL && env[0] != '\0')
	{
		int v = std::atoi(env);
		if (v >= 1 && v <= 16)
			cap = v;
	}
	return std::max(1, std::min(cap, std::max(1, nr_threads)));
}

} // anonymous namespace

//#define DEBUG
//#define DEBUG_HELIX

void ccfPeak::clear()
{
	id = ref = nr_peak_pixel = -1;
	x = y = r = area_percentage = fom_max = psi = dist = fom_thres = (-1.);
	ccf_pixel_list.clear();
}

bool ccfPeak::isValid() const
{
	// Invalid parameters
	if ( (r < 0.) || (area_percentage < 0.) || (ccf_pixel_list.size() < 1) )
		return false;
	// TODO: check ccf values in ccf_pixel_list?
	for (int id = 0; id < ccf_pixel_list.size(); id++)
	{
		if (ccf_pixel_list[id].fom > fom_thres)
			return true;
	}
	return false;
}

bool ccfPeak::operator<(const ccfPeak& b) const
{
	if (fabs(r - b.r) < 0.01)
		return (fom_max < b.fom_max);
	return (r < b.r);
}

bool ccfPeak::refresh()
{
	RFLOAT x_avg, y_avg;
	int nr_valid_pixel;

	area_percentage = (-1.);

	if (ccf_pixel_list.size() < 1)
		return false;

	fom_max = (-99.e99);
	nr_valid_pixel = 0;
	x_avg = y_avg = 0.;
	for (int id = 0; id < ccf_pixel_list.size(); id++)
	{
		if (ccf_pixel_list[id].fom > fom_thres)
		{
			nr_valid_pixel++;

			if (ccf_pixel_list[id].fom > fom_max)
				fom_max = ccf_pixel_list[id].fom;

			x_avg += ccf_pixel_list[id].x;
			y_avg += ccf_pixel_list[id].y;
		}
	}
	nr_peak_pixel = nr_valid_pixel;

	if (nr_valid_pixel < 1)
		return false;

	x = x_avg / (RFLOAT)(nr_valid_pixel);
	y = y_avg / (RFLOAT)(nr_valid_pixel);
	area_percentage = (RFLOAT)(nr_valid_pixel) / ccf_pixel_list.size();

	return true;
};

void AutoPicker::read(int argc, char **argv)
{
	parser.setCommandLine(argc, argv);

	int gen_section = parser.addSection("General options");
	fn_in = parser.getOption("--i", "Micrograph STAR file OR filenames from which to autopick particles, e.g. \"Micrographs/*.mrc\"");
	fn_out = parser.getOption("--pickname", "Rootname for coordinate STAR files", "autopick");
	fn_odir = parser.getOption("--odir", "Output directory for coordinate files (default is to store next to micrographs)", "AutoPick/");
	angpix = textToFloat(parser.getOption("--angpix", "Pixel size of the micrographs in Angstroms", "1"));
	particle_diameter = textToFloat(parser.getOption("--particle_diameter", "Diameter of the circular mask that will be applied to the experimental images (in Angstroms, default=automatic)", "-1"));
	decrease_radius = textToInteger(parser.getOption("--shrink_particle_mask", "Shrink the particle mask by this many pixels (to detect Einstein-from-noise classes)", "2"));
	outlier_removal_zscore= textToFloat(parser.getOption("--outlier_removal_zscore", "Remove pixels that are this many sigma away from the mean", "8."));
	do_write_fom_maps = parser.checkOption("--write_fom_maps", "Write calculated probability-ratio maps to disc (for re-reading in subsequent runs)");
	no_fom_limit = parser.checkOption("--no_fom_limit", "Ignore default maximum limit of 30 fom maps being written","false");
	do_read_fom_maps = parser.checkOption("--read_fom_maps", "Skip probability calculations, re-read precalculated maps from disc");
	do_optimise_scale = !parser.checkOption("--skip_optimise_scale", "Skip the optimisation of the micrograph scale for better prime factors in the FFTs. This runs slower, but at exactly the requested resolution.");
	do_only_unfinished = parser.checkOption("--only_do_unfinished", "Only autopick those micrographs for which the coordinate file does not yet exist");
	do_gpu = parser.checkOption("--gpu", "Use GPU acceleration when availiable");
	gpu_ids = parser.getOption("--gpu", "Device ids for each MPI-thread","default");
	double raw_free_gpu_mb = textToDouble(parser.getOption("--free_gpu_memory", "GPU device memory (in Mb) to leave free after allocation.", "0"));
	if (raw_free_gpu_mb < 0.0)
		REPORT_ERROR("Invalid --free_gpu_memory value.");
	explicit_free_gpu_memory = (raw_free_gpu_mb > 0.0);
	min_free_gpu_bytes = (size_t)(raw_free_gpu_mb * 1000.0 * 1000.0);
	nr_threads = textToInteger(parser.getOption("--j", "Number of CPU threads to run in parallel (LoG picking, Topaz preprocessing, logfile generation)", "1"));
	if (nr_threads < 1) nr_threads = 1;
	int ref_section = parser.addSection("References options");
	fn_ref = parser.getOption("--ref", "STAR file with the reference names, or an MRC stack with all references, or \"gauss\" for blob-picking","");
	angpix_ref = textToFloat(parser.getOption("--angpix_ref", "Pixel size of the references in Angstroms (default is same as micrographs)", "-1"));
	do_invert = parser.checkOption("--invert", "Density in micrograph is inverted w.r.t. density in template");
	psi_sampling = textToFloat(parser.getOption("--ang", "Angular sampling (in degrees); use 360 for no rotations", "10"));
	lowpass = textToFloat(parser.getOption("--lowpass", "Lowpass filter in Angstroms for the references (prevent Einstein-from-noise!)","-1"));
	highpass = textToFloat(parser.getOption("--highpass", "Highpass filter in Angstroms for the micrographs","-1"));
	do_ctf = parser.checkOption("--ctf", "Perform CTF correction on the references?");
	intact_ctf_first_peak = parser.checkOption("--ctf_intact_first_peak", "Ignore CTFs until their first peak?");
	gauss_max_value = textToFloat(parser.getOption("--gauss_max", "Value of the peak in the Gaussian blob reference","0.1"));
	healpix_order = textToInteger(parser.getOption("--healpix_order", "Healpix order for projecting a 3D reference (hp0=60deg; hp1=30deg; hp2=15deg)", "1"));
	symmetry = parser.getOption("--sym", "Symmetry point group for a 3D reference","C1");


	int log_section = parser.addSection("Laplacian-of-Gaussian options");
	do_LoG = parser.checkOption("--LoG", "Use Laplacian-of-Gaussian filter-based picking, instead of template matching");
	LoG_min_diameter = textToFloat(parser.getOption("--LoG_diam_min", "Smallest particle diameter (in Angstroms) for blob-detection by Laplacian-of-Gaussian filter", "-1"));
	LoG_max_diameter = textToFloat(parser.getOption("--LoG_diam_max", "Largest particle diameter (in Angstroms) for blob-detection by Laplacian-of-Gaussian filter", "-1"));
	LoG_neighbour_fudge = textToFloat(parser.getOption("--LoG_neighbour", "Avoid neighbouring particles within (the detected diameter + the minimum diameter) times this percent", "100"));
	LoG_neighbour_fudge /= 100.0;
	LoG_invert = parser.checkOption("--Log_invert", "Use this option if the particles are white instead of black");
	LoG_adjust_threshold = textToFloat(parser.getOption("--LoG_adjust_threshold", "Use this option to adjust the picking threshold: positive for less particles, negative for more", "0."));
	LoG_upper_limit = textToFloat(parser.getOption("--LoG_upper_threshold", "Use this option to set the upper limit of the picking threshold", "99999"));
	LoG_use_ctf = parser.checkOption("--LoG_use_ctf", "Use CTF until the first peak in Laplacian-of-Gaussian picker");

	if (do_gpu && do_LoG)
	{
		REPORT_ERROR("The Laplacian-of-Gaussian picker does not support GPU acceleration. Please remove --gpu option.");
	}

	int topaz_section = parser.addSection("Topaz wrapper options");
	do_topaz_train = parser.checkOption("--topaz_train", "Use wrapper to the topaz train command");
	do_topaz_extract = parser.checkOption("--topaz_extract", "Use wrapper to the topaz extract command (i.e. predict particle positions)");
	topaz_nr_particles = textToInteger(parser.getOption("--topaz_nr_particles", "Expected number of particles per micrograph for topaz", "200"));
	topaz_threshold = textToFloat(parser.getOption("--topaz_threshold", "Minimum threshold for topaz picking", "-6"));
	topaz_train_picks = parser.getOption("--topaz_train_picks", "Name of picking coordinates for topaz training", "");
	topaz_train_parts = parser.getOption("--topaz_train_parts", "OR: name of particle star file for topaz training", "");
	topaz_test_ratio = textToFloat(parser.getOption("--topaz_test_ratio", "Ratio of picks in the test set for cross-validation in topaz training", "0.2"));
	topaz_downscale = textToInteger(parser.getOption("--topaz_downscale", "Downscale factor for topaz", "-1"));
	topaz_model = parser.getOption("--topaz_model", "Saved model model from topaz train for topaz extract. Leave this empty to use the default (general) model.", "");
	topaz_radius = textToInteger(parser.getOption("--topaz_radius", "Particle radius (in pix) for topaz extract (default is from particle diameter)", "-1"));
	topaz_additional_args = parser.getOption("--topaz_args", "Additional arguments to be passed to topaz", "");
	topaz_workers = textToInteger(parser.getOption("--topaz_workers", "Number of topaz workers for parallelized training (default: min(8, --j))", "-1"));
	if (topaz_workers < 1)
		topaz_workers = std::min(8, std::max(1, nr_threads));
	do_topaz_plot = parser.checkOption("--topaz_plot", "Plot intermediate information for helical picking in topaz (developmental)");
    fn_topaz_exe = parser.getOption("--fn_topaz_exe", "Topaz executable (default is using relion_python_topaz from conda install)", "relion_python_topaz");
#if !defined _CUDA_ENABLED && !defined _HIP_ENABLED
	if (do_gpu && !(do_topaz_train || do_topaz_extract))
	{
		std::cerr << "+ WARNING : Relion was compiled without CUDA >= 7.0 or HIP with ROCm >= 4.0 - you do NOT have support for GPUs" << std::endl;
		do_gpu = false;
	}
#endif

	int helix_section = parser.addSection("Helix options");
	autopick_helical_segments = parser.checkOption("--helix", "Are the references 2D helical segments? If so, in-plane rotation angles (psi) are estimated for the references.");
	helical_tube_curvature_factor_max = textToFloat(parser.getOption("--helical_tube_kappa_max", "Factor of maximum curvature relative to that of a circle", "0.25"));
	helical_tube_diameter = textToFloat(parser.getOption("--helical_tube_outer_diameter", "Tube diameter in Angstroms", "-1"));
	helical_tube_length_min = textToFloat(parser.getOption("--helical_tube_length_min", "Minimum tube length in Angstroms", "-1"));
	do_amyloid = parser.checkOption("--amyloid", "Activate specific algorithm for amyloid picking?");
	max_local_avg_diameter = textToFloat(parser.getOption("--max_diam_local_avg", "Maximum diameter to calculate local average density in Angstroms", "-1"));

	int peak_section = parser.addSection("Peak-search options");
	min_fraction_expected_Pratio = textToFloat(parser.getOption("--threshold", "Fraction of expected probability ratio in order to consider peaks?", "0.25"));
	min_particle_distance = textToFloat(parser.getOption("--min_distance", "Minimum distance (in A) between any two particles (default is half the box size)","-1"));
	max_stddev_noise = textToFloat(parser.getOption("--max_stddev_noise", "Maximum standard deviation in the noise area to use for picking peaks (default is no maximum)","-1"));
	min_avg_noise = textToFloat(parser.getOption("--min_avg_noise", "Minimum average in the noise area to use for picking peaks (default is no minimum)","-999."));
	autopick_skip_side = textToInteger(parser.getOption("--skip_side", "Keep this many extra pixels (apart from particle_size/2) away from the edge of the micrograph ","0"));

	int expert_section = parser.addSection("Expert options");
	verb = textToInteger(parser.getOption("--verb", "Verbosity", "1"));
	padding = textToInteger(parser.getOption("--pad", "Padding factor for Fourier transforms", "2"));
	random_seed = textToInteger(parser.getOption("--random_seed", "Number for the random seed generator", "1"));
	workFrac = textToFloat(parser.getOption("--shrink", "Reduce micrograph to this fraction size, during correlation calc (saves memory and time)", "1.0"));
	LoG_max_search = textToFloat(parser.getOption("--Log_max_search", "Maximum diameter in LoG-picking multi-scale approach is this many times the min/max diameter", "5."));
	extra_padding = textToInteger(parser.getOption("--extra_pad", "Number of pixels for additional padding of the original micrograph", "0"));

	// Check for errors in the command-line option
	if (parser.checkForErrors())
		REPORT_ERROR("Errors encountered on the command line (see above), exiting...");

	if (autopick_helical_segments && !do_topaz_extract)
	{
		if ( (helical_tube_curvature_factor_max < 0.0001) || (helical_tube_curvature_factor_max > 1.0001) )
			REPORT_ERROR("Error: Maximum curvature factor should be 0~1!");
		if (!(min_particle_distance > 0.))
			REPORT_ERROR("Error: Helical rise and the number of asymmetrical units between neighbouring helical segments should be positive!");
	}

	fn_shell = "/bin/sh";
	char *shell_name;
	shell_name = getenv("RELION_SHELL");
	if (shell_name != NULL)
		fn_shell = (std::string)shell_name;
}

void AutoPicker::usage()
{
	parser.writeUsage(std::cout);
}

void AutoPicker::initialise(int rank)
{
	relionLiftNofileLimit();
#ifdef TIMING
	TIMING_A0  =           timer.setNew("Initialise()");
	TIMING_A1  =           timer.setNew("--Init");
	TIMING_A2  =           timer.setNew("--Read Reference(s)");
	TIMING_A3  =           timer.setNew("--Read Micrograph(s)");
	TIMING_A4  =           timer.setNew("--Prep projectors");
	TIMING_A5  =           timer.setNew("autoPickOneMicrograph()");
	TIMING_A6  =           timer.setNew("--Read Micrographs(s)");
	TIMING_A7  =           timer.setNew("--Micrograph computestats");
	TIMING_A8  =           timer.setNew("--CTF-correct micrograph");
	TIMING_A9  =           timer.setNew("--Resize CCF and PSI-maps");
	TIMING_B1  =           timer.setNew("--FOM prep");
	TIMING_B2  =           timer.setNew("--Read reference(s) via FOM");
	TIMING_B3  =           timer.setNew("--Psi-dep correlation calc");
	TIMING_B4  =           timer.setNew("----ctf-correction");
	TIMING_B5  =           timer.setNew("----first psi");
	TIMING_B6  =           timer.setNew("----rest of psis");
	TIMING_B7  =           timer.setNew("----write fom maps");
	TIMING_B8  =           timer.setNew("----peak-prune/-search");
	TIMING_B9  =           timer.setNew("--final peak-prune");
#endif

#ifdef TIMING
		timer.tic(TIMING_A0);
		timer.tic(TIMING_A1);
#endif
	if (random_seed == -1) random_seed = time(NULL);

	if (fn_in.isStarFile())
	{
		ObservationModel::loadSafely(fn_in, obsModel, MDmic, "micrographs", verb);
		fn_micrographs.clear();
		mic_to_md_idx.clear();
		mic_to_md_idx.reserve(MDmic.numberOfObjects());
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDmic)
		{
			FileName fn_mic;
			MDmic.getValue(EMDL_MICROGRAPH_NAME, fn_mic);
			fn_micrographs.push_back(fn_mic);
			mic_to_md_idx.emplace(std::string(fn_mic), current_object);
		}

		// Check all optics groups have the same pixel size (check for same micrograph size is performed while running through all of them)
		if (!obsModel.opticsMdt.containsLabel(EMDL_MICROGRAPH_PIXEL_SIZE))
			REPORT_ERROR("The input does not contain the rlnMicrographPixelSize column.");
		obsModel.opticsMdt.getValue(EMDL_MICROGRAPH_PIXEL_SIZE, angpix, 0);
		for (int optics_group = 1; optics_group < obsModel.numberOfOpticsGroups(); optics_group++)
		{
			RFLOAT my_angpix;
			obsModel.opticsMdt.getValue(EMDL_MICROGRAPH_PIXEL_SIZE, my_angpix, optics_group);
			if (fabs(angpix - my_angpix) > 0.01)
			{
				REPORT_ERROR("ERROR: different pixel size for the different optics groups, perform autopicking separately per optics group.");
			}
		}
	}
	else
	{
		if (do_ctf)
			REPORT_ERROR("AutoPicker::initialise ERROR: use an input STAR file with the CTF information when using --ctf");

		fn_in.globFiles(fn_micrographs);
		if (fn_micrographs.size() == 0)
			REPORT_ERROR("Cannot find any micrograph called: "+fns_autopick);
	}

	fn_ori_micrographs = fn_micrographs;
	mic_to_ori_idx.clear();
	mic_to_ori_idx.reserve(fn_ori_micrographs.size());
	for (long int imic = 0; imic < (long int)fn_ori_micrographs.size(); imic++)
		mic_to_ori_idx.emplace(std::string(fn_ori_micrographs[imic]), imic);
	picked_stats.clear();
	local_picked_stats.clear();
	// If we're continuing an old run, see which micrographs have not been finished yet...
	if (do_only_unfinished)
	{
		if (verb > 0)
			std::cout << " + Skipping those micrographs for which coordinate file already exists" << std::endl;
		std::vector<FileName> fns_todo;
		for (long int imic = 0; imic < fn_micrographs.size(); imic++)
		{

			FileName fn_tmp = getOutputRootName(fn_micrographs[imic]) + "_" + fn_out + ".star";
			if (!exists(fn_tmp))
				fns_todo.push_back(fn_micrographs[imic]);
		}

		fn_micrographs = fns_todo;
	}

	// If there is nothing to do, then go out of initialise
	todo_anything = true;
	if (fn_micrographs.size() == 0)
	{
		if (verb > 0)
			std::cout << " + No new micrographs to do, so exiting autopicking ..." << std::endl;
		todo_anything = false;
		return;
	}

	if (verb > 0)
	{
		if((fn_micrographs.size() > 30 && do_write_fom_maps) && !no_fom_limit)
		{
			REPORT_ERROR("\n If you really want to write this many (" + integerToString(fn_micrographs.size()) + ") FOM-maps, add --no_fom_limit");
		}
		std::cout << " + Run autopicking on the following micrographs: " << std::endl;
		for(unsigned  int  i = 0; i < fn_micrographs.size(); ++i)
			std::cout << "    * " << fn_micrographs[i] << std::endl;
	}
#ifdef TIMING
	timer.toc(TIMING_A1);
#endif
#ifdef TIMING
	timer.tic(TIMING_A2);
#endif
	// Make sure that psi-sampling is even around the circle
	RFLOAT old_sampling = psi_sampling;
	int n_sampling = ROUND(360. / psi_sampling);
	psi_sampling = 360. / (RFLOAT) n_sampling;
	if (verb > 0 && fabs(old_sampling - psi_sampling) > 1e-3)
		std::cout << " + Changed psi-sampling rate to: " << psi_sampling << std::endl;

	// Read in the references
	Mrefs.clear();
	if (do_LoG)
	{
		if (LoG_min_diameter < 0)
			REPORT_ERROR("ERROR: Provide --LoG_diam_min when using the LoG-filter for autopicking");
		if (LoG_max_diameter < 0)
			REPORT_ERROR("ERROR: Provide --LoG_diam_max when using the LoG-filter for autopicking");

		// Always use skip_side, as algorithms tends to pick on the sides of micrographs
		autopick_skip_side = XMIPP_MAX(autopick_skip_side, 0.5*LoG_min_diameter/angpix);

		// Fill vector with diameters to be searched
		diams_LoG.clear();
		for (int i = LoG_max_search; i > 1; i--)
			diams_LoG.push_back(ROUND(LoG_min_diameter/(RFLOAT)(i)));
		diams_LoG.push_back(LoG_min_diameter);
		diams_LoG.push_back((LoG_max_diameter+LoG_min_diameter)/2.);
		diams_LoG.push_back(LoG_max_diameter);
		for (int i = 2; i <= LoG_max_search; i++)
			diams_LoG.push_back(ROUND(LoG_max_diameter*(RFLOAT)(i)));

		if (verb > 0)
		{
			std::cout << " + Will use following diameters for Laplacian-of-Gaussian filter: " << std::endl;
			for (int i = 0; i < diams_LoG.size(); i++)
			{
				RFLOAT myd = diams_LoG[i];
				if (myd < LoG_min_diameter)
					std::cout << "   * " << myd << " (too low)" << std::endl;
				else if (myd > LoG_max_diameter)
					std::cout << "   * " << myd << " (too high)" << std::endl;
				else
					std::cout << "   * " << myd << " (ok)" << std::endl;
			}
		}
	}
	else if (do_topaz_train)
	{
		if (verb > 0)
		{
			std::cout << " + Will use topaz for training a model " << std::endl;
		}

		int icheck = 0;
		if (topaz_train_picks == "" && topaz_train_parts == "") REPORT_ERROR("ERROR: provide either --topaz_train_picks OR --topaz_train_parts with picked coordinates for training!");
		if (topaz_train_picks != "")
		{
			MDtrain.read(topaz_train_picks, "coordinate_files");
		}
		else if (topaz_train_parts != "")
		{
			// Generate MDtrain from input particles.star file
			ObservationModel obsModel;
			MetaDataTable MDparts;
			ObservationModel::loadSafely(topaz_train_parts, obsModel, MDparts, "particles");
			MDtrain = getMDtrainFromParticleStar(MDparts, obsModel);
		}
		if (MDtrain.numberOfObjects() < 1) REPORT_ERROR("ERROR: there are no micrographs to train topaz on!");
	}
	else if (do_topaz_extract)
	{
		if (verb > 0)
		{
			std::cout << " + Will use topaz for picking particle coordinates" << std::endl;
            if (autopick_helical_segments)
                std::cout << " + Will use modified topaz algorithm for helical segment picking" << std::endl;
		}
	}
	else if (fn_ref == "")
	{
		REPORT_ERROR("ERROR: Provide either --ref, --topaz_train, --topaz_extract, or --LoG.");
	}
	else if (fn_ref == "gauss")
	{
		if (verb > 0)
			std::cout << " + Will use Gaussian blob as reference, with peak value of " << gauss_max_value << std::endl;

		if(particle_diameter<=0)
			CRITICAL(ERR_GAUSSBLOBSIZE);

		// Set particle boxsize to be 1.5x bigger than circle with particle_diameter
		particle_size =  1.5 * ROUND(particle_diameter/angpix);
		particle_size += particle_size%2;
		psi_sampling = 360.;
		do_ctf = false;

		Image<RFLOAT> Iref;
		Iref().initZeros(particle_size, particle_size);
		Iref().setXmippOrigin();
		// Make a Gaussian reference. sigma is 1/6th of the particle size, such that 3 sigma is at the image edge
		RFLOAT normgauss = gaussian1D(0., particle_size/6., 0.);
		FOR_ALL_ELEMENTS_IN_ARRAY2D(Iref())
		{
			double r = sqrt((RFLOAT)(i*i + j*j));
			A2D_ELEM(Iref(), i, j) = gauss_max_value * gaussian1D(r, particle_size/6., 0.) / normgauss;
		}
		Mrefs.push_back(Iref());

	}
	else if (fn_ref.isStarFile())
	{
		MetaDataTable MDref;
		MDref.read(fn_ref);
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDref)
		{
			// Get all reference images and their names
			Image<RFLOAT> Iref;

			FileName fn_img;
			if (!MDref.getValue(EMDL_MLMODEL_REF_IMAGE, fn_img))
			{
				if (!MDref.getValue(EMDL_IMAGE_NAME, fn_img))
					REPORT_ERROR("AutoPicker::initialise ERROR: either provide rlnReferenceImage or rlnImageName in the reference STAR file!");
			}
#ifdef DEBUG
			std::cerr << " Reference fn= " << fn_img << std::endl;
#endif
			Iref.read(fn_img);
			Iref().setXmippOrigin();
			Mrefs.push_back(Iref());

			if (Mrefs.size() == 1) // Check only the first reference
			{
				// Check pixel size in the header is consistent with angpix_ref. Otherwise, raise a warning
				RFLOAT angpix_header = Iref.samplingRateX();
				if (angpix_ref < 0)
				{
					if (verb > 0 && fabs(angpix_header - angpix) > 1e-3)
					{
						std::cout << " + Using pixel size in reference image header= " << angpix_header << std::endl;
					}
					angpix_ref = angpix_header;
				}
				else
				{
					if (verb > 0 && fabs(angpix_header - angpix_ref) > 1e-3)
					{
						std::cerr << " WARNING!!! Pixel size in reference image header= " << angpix_header << " but you have provided --angpix_ref " << angpix_ref << std::endl;
					}
				}
			}
		}
	}
	else
	{
		Image<RFLOAT> Istk, Iref;
		Istk.read(fn_ref);

		// Check pixel size in the header is consistent with angpix_ref. Otherwise, raise a warning
		RFLOAT angpix_header = Istk.samplingRateX();
		if (verb > 0)
		{
			if (angpix_ref < 0)
			{
				if (fabs(angpix_header - angpix) > 1e-3)
				{
					std::cerr << " WARNING!!! Pixel size in reference image header= " << angpix_header << " but you have not provided --angpix_ref." << std::endl;
					std::cerr << " The pixel size of the reference is assumed to be the same as that of the input micrographs (= " << angpix << ")" << std::endl;
				}
			}
			else
			{
				if (fabs(angpix_header - angpix_ref) > 1e-3)
				{
					std::cerr << " WARNING!!! Pixel size in reference image header= " << angpix_header << " but you have provided --angpix_ref " << angpix_ref << std::endl;
				}
			}
		}

		if (ZSIZE(Istk()) > 1)
		{
			if (autopick_helical_segments)
			{
				REPORT_ERROR("Filament picker (--helix) does not support 3D references. Please use 2D class averages instead.");
			}

			// Re-scale references if necessary
			if (angpix_ref < 0)
				angpix_ref = angpix;

			HealpixSampling sampling;
			sampling.healpix_order = healpix_order;
			sampling.fn_sym = symmetry;
			sampling.perturbation_factor = 0.;
			sampling.offset_step = 1;
			sampling.limit_tilt = -91.;
			sampling.is_3D = true;
			sampling.initialise();

			if (verb > 0)
			{
				std::cout << " Projecting a 3D reference with " << symmetry << " symmetry, using angular sampling rate of "
				          << sampling.getAngularSampling() << " degrees, i.e. in " << sampling.NrDirections() << " directions ... "
				          << std::endl;
			}

			int my_ori_size = XSIZE(Istk());
			Projector projector(my_ori_size, TRILINEAR, padding);
			MultidimArray<RFLOAT> dummy;
   			int lowpass_size = 2 * CEIL(my_ori_size * angpix_ref / lowpass);
			projector.computeFourierTransformMap(Istk(), dummy, lowpass_size);
			MultidimArray<RFLOAT> Mref(my_ori_size, my_ori_size);
			MultidimArray<Complex> Fref;
			FourierTransformer transformer;
			transformer.setReal(Mref);
			transformer.getFourierAlias(Fref);

			Image<RFLOAT> Iprojs;
			FileName fn_img, fn_proj = fn_odir + "reference_projections.mrcs";
			for (long int idir = 0; idir < sampling.NrDirections(); idir++)
			{
				RFLOAT rot = sampling.rot_angles[idir];
				RFLOAT tilt = sampling.tilt_angles[idir];
				Matrix2D<RFLOAT> A;

				Euler_angles2matrix(rot, tilt, 0., A, false);
				Fref.initZeros();
				projector.get2DFourierTransform(Fref, A);
				// Shift the image back to the center...
				CenterFFTbySign(Fref);
				transformer.inverseFourierTransform();
				Mref.setXmippOrigin();
				Mrefs.push_back(Mref);

				if (verb > 0)
				{
					// Also write out a stack with the 2D reference projections
					Iprojs()=Mref;
					fn_img.compose(idir+1,fn_proj);
					if (idir == 0)
						Iprojs.write(fn_img, -1, false, WRITE_OVERWRITE);
					else
						Iprojs.write(fn_img, -1, false, WRITE_APPEND);
				}
			}
		}
		else
		{
			// Stack of 2D references
			for (int n = 0; n < NSIZE(Istk()); n++)
			{
				Istk().getImage(n, Iref());
				Iref().setXmippOrigin();
				Mrefs.push_back(Iref());
			}
		}
	}
#ifdef TIMING
	timer.toc(TIMING_A2);
#endif
#ifdef TIMING
	timer.tic(TIMING_A3);
#endif

	if (!(do_LoG  || do_topaz_train || do_topaz_extract))
	{
		// Re-scale references if necessary
		if (angpix_ref < 0)
			angpix_ref = angpix;

		// Automated determination of bg_radius (same code as in particle_sorter.cpp!)
		if (particle_diameter < 0.)
		{
			RFLOAT sumr=0.;
			for (int iref = 0; iref < Mrefs.size(); iref++)
			{
				RFLOAT cornerval = DIRECT_MULTIDIM_ELEM(Mrefs[iref], 0);
				// Look on the central X-axis, which first and last values are NOT equal to the corner value
				bool has_set_first=false;
				bool has_set_last=false;
				int last_corner=FINISHINGX(Mrefs[iref]), first_corner=STARTINGX(Mrefs[iref]);
				for (long int j=STARTINGX(Mrefs[iref]); j<=FINISHINGX(Mrefs[iref]); j++)
				{
					if (!has_set_first)
					{
						if (fabs(A3D_ELEM(Mrefs[iref], 0,0,j) - cornerval) > 1e-6)
						{
							first_corner = j;
							has_set_first = true;
						}
					}
					else if (!has_set_last)
					{
						if (fabs(A3D_ELEM(Mrefs[iref], 0,0,j) - cornerval) < 1e-6)
						{
							last_corner = j - 1;
							has_set_last = true;
						}
					}
				}
				sumr += (last_corner - first_corner);
			}
			particle_diameter = sumr / Mrefs.size();
			// diameter is in Angstroms
			particle_diameter *= angpix_ref;
			if (verb>0)
			{
				std::cout << " + Automatically set the background diameter to " << particle_diameter << " Angstrom" << std::endl;
				std::cout << " + You can override this by providing --particle_diameter (in Angstroms)" << std::endl;
			}
		}

		// Now bring Mrefs from angpix_ref to angpix!
		if (fabs(angpix_ref - angpix) > 1e-3)
		{
			int halfoldsize = XSIZE(Mrefs[0]) / 2;
			int newsize = ROUND(halfoldsize * (angpix_ref/angpix));
			newsize *= 2;
			RFLOAT rescale_greyvalue = 1.;
			// If the references came from downscaled particles, then those were normalised differently
			// (the stddev is N times smaller after downscaling N times)
			// This needs to be corrected again
			RFLOAT rescale_factor = 1.;
			if (newsize > XSIZE(Mrefs[0]))
				rescale_factor *= (RFLOAT)(XSIZE(Mrefs[0]))/(RFLOAT)newsize;
			for (int iref = 0; iref < Mrefs.size(); iref++)
			{
				resizeMap(Mrefs[iref], newsize);
				Mrefs[iref] *= rescale_factor;
				Mrefs[iref].setXmippOrigin();
			}
		}

		// Get particle boxsize from the input reference images
		particle_size = XSIZE(Mrefs[0]);

		if (particle_diameter > particle_size * angpix)
		{
			std::cerr << " mask_diameter (A): " << particle_diameter << " box_size (pix): " << particle_size << " pixel size (A): " << angpix << std::endl;
			REPORT_ERROR("ERROR: the particle mask diameter is larger than the size of the box.");
		}

		if ( (verb > 0) && (autopick_helical_segments))
		{
			std::cout << " + Helical tube diameter = " << helical_tube_diameter << " Angstroms " << std::endl;
		}
		if ( (autopick_helical_segments) && (helical_tube_diameter > particle_diameter) )
		{
			REPORT_ERROR("Error: Helical tube diameter should be smaller than the particle mask diameter!");
		}


		if (autopick_helical_segments && do_amyloid)
		{

			amyloid_max_psidiff = RAD2DEG(helical_tube_curvature_factor_max*2.);
			if (verb > 0)
				std::cout << " + Setting amyloid max_psidiff to: " << amyloid_max_psidiff << std::endl;

			if (max_local_avg_diameter < 0.)
			{
				max_local_avg_diameter = 3. * helical_tube_diameter;
				if (verb > 0)
					std::cout << " + Setting amyloid max_local_avg_diameter to: " << max_local_avg_diameter << std::endl;
			}
		}


		// Get the squared particle radius (in integer pixels)
		particle_radius2 = ROUND(particle_diameter/(2. * angpix));
		particle_radius2 -= decrease_radius;
		particle_radius2*= particle_radius2;
#ifdef DEBUG
		std::cerr << " particle_size= " << particle_size << " sqrt(particle_radius2)= " << sqrt(particle_radius2) << std::endl;
#endif
		// Invert references if necessary (do this AFTER automasking them!)
		if (do_invert)
		{
			for (int iref = 0; iref < Mrefs.size(); iref++)
			{
				Mrefs[iref] *= -1.;
			}
		}

	} // end if !do_LoG

	if ( (do_topaz_train || do_topaz_extract) )
	{
		// Only create NAS proc/ directory if training or if Topaz daemon is disabled/bypassed
		if (do_topaz_train || do_topaz_plot || TopazDaemonClient::envFlagTrue("RELION_TOPAZ_NO_DAEMON"))
			mktree(fn_odir + "/proc");

		// Get topaz_downscale from particle_diameter and micrograph pixel size
		if (topaz_downscale < 0)
		{
			// Perceptive window of default resnet8 is 71 pixels, which should encapsulate particle_diameter*2
			RFLOAT particle_box_pix = 2 * particle_diameter / angpix;
			topaz_downscale = XMIPP_MAX(4, ROUND(particle_box_pix/71));
			if (verb > 0)
				std::cout << " + Setting topaz downscale factor to " << topaz_downscale << " (assuming resnet8 model and 2*particle_diameter receptive box)" << std::endl;
		}

		// Get topaz_radius to particle_diameter / 2
		if (topaz_radius < 0)
		{
			if (do_topaz_train)
			{
				topaz_radius = ROUND((particle_diameter) / (8. * angpix * topaz_downscale)); // 25% of particle radius for training!
				if (verb > 0)
					std::cout << " + Setting topaz radius to " << topaz_radius << " downscaled pixels (based on 25% of particle_diameter/2)" << std::endl;
			}
			else if (do_topaz_extract)
			{
                topaz_radius = ROUND((particle_diameter) / (2. * angpix * topaz_downscale)); // 100% of particle radius for picking!
                if (verb > 0)
                    std::cout << " + Setting topaz radius to " << topaz_radius << " downscaled pixels (based on particle_diameter/2)" << std::endl;
			}
		}

	}
	else
	{
		// Get micrograph_size
		Image<RFLOAT> Imic;
		Imic.read(fn_micrographs[0], false);
		micrograph_xsize = XSIZE(Imic());
		micrograph_ysize = YSIZE(Imic());
		micrograph_size = (micrograph_xsize != micrograph_ysize) ? XMIPP_MAX(micrograph_xsize, micrograph_ysize) : micrograph_xsize;
		if (extra_padding > 0)
			micrograph_size += 2*extra_padding;

		if (lowpass < 0.)
		{
			downsize_mic = micrograph_size;
		}
		else
		{
			downsize_mic = 2 * ROUND(micrograph_size * angpix / lowpass);
		}

		/*
		 * Here we set the size of the micrographs during cross-correlation calculation. The final size is still the same size as
		 * the input micrographs, we simply adjust the frequencies used in fourier space by cropping the frequency-space images in
		 * intermediate calculations.
		 */

		if(workFrac>1) // set size directly
		{
			int tempFrac = (int)ROUND(workFrac);
			tempFrac -= tempFrac%2;
			if(tempFrac<micrograph_size)
			{
				workSize = getGoodFourierDims(tempFrac,micrograph_size);
			}
			else
				REPORT_ERROR("workFrac larger than micrograph_size (--shrink) cannot be used. Choose a fraction 0<frac<1  OR  size<micrograph_size");
		}
		else if(workFrac<=1) // set size as fraction of original
		{

			if(workFrac>0)
			{
				int tempFrac = (int)ROUND(workFrac*(RFLOAT)micrograph_size);
				tempFrac -= tempFrac%2;
				workSize = getGoodFourierDims(tempFrac,micrograph_size);
			}
			else if(workFrac==0)
			{
				workSize = getGoodFourierDims((int)downsize_mic,micrograph_size);
			}
			else
				REPORT_ERROR("negative workFrac (--shrink) cannot be used. Choose a fraction 0<frac<1  OR size<micrograph_size");
		}
		workSize -= workSize%2; //make even in case it is not already

		if ( verb > 0 && workSize < downsize_mic)
		{
			std::cout << " + WARNING: The calculations will be done at a lower resolution than requested." << std::endl;
		}

		if ( verb > 0 && (autopick_helical_segments) && (!do_amyloid) && ((float(workSize) / float(micrograph_size)) < 0.4999) )
		{
			std::cerr << " + WARNING: Please consider using a shrink value 0.5~1 for picking helical segments. Smaller values may lead to poor results." << std::endl;
		}

		//printf("workSize = %d, corresponding to a resolution of %g for these settings. \n", workSize, 2*(((RFLOAT)micrograph_size*angpix)/(RFLOAT)workSize));

		if (min_particle_distance < 0)
		{
			min_particle_distance = particle_size * angpix / 2.;
		}
	#ifdef TIMING
		timer.toc(TIMING_A3);
	#endif
	#ifdef TIMING
		timer.tic(TIMING_A4);
	#endif

		// Pre-calculate and store Projectors for all references at the right size
		if (!do_read_fom_maps && !do_LoG)
		{
			if (verb > 0)
			{
				std::cout << " Initialising FFTs for the references and masks ... " << std::endl;
			}

			// Calculate a circular mask based on the particle_diameter and then store its FT
			FourierTransformer transformer;
			MultidimArray<RFLOAT> Mcirc_mask(particle_size, particle_size);
			MultidimArray<RFLOAT> Maux(micrograph_size, micrograph_size);
			Mcirc_mask.setXmippOrigin();
			Maux.setXmippOrigin();

			// Sjors 17jan2018; also make a specific circular mask to calculate local average value, for removal of carbon areas with helices
			if (autopick_helical_segments)
			{

				Mcirc_mask.initConstant(1.);
				nr_pixels_avg_mask = Mcirc_mask.nzyxdim;

				long int inner_radius = ROUND(helical_tube_diameter/(2.*angpix));
				FOR_ALL_ELEMENTS_IN_ARRAY2D(Mcirc_mask)
				{
					if (i*i + j*j < inner_radius*inner_radius)
					{
						A2D_ELEM(Mcirc_mask, i, j) = 0.;
						nr_pixels_avg_mask--;
					}
				}

				if (max_local_avg_diameter > 0)
				{
					long int outer_radius = ROUND(max_local_avg_diameter/(2.*angpix));
					FOR_ALL_ELEMENTS_IN_ARRAY2D(Mcirc_mask)
					{
						if (i*i + j*j > outer_radius*outer_radius)
						{
							A2D_ELEM(Mcirc_mask, i, j) = 0.;
							nr_pixels_avg_mask--;
						}
					}

				}

				// Now set the mask in the large square and store its FFT
				Maux.initZeros();
				FOR_ALL_ELEMENTS_IN_ARRAY2D(Mcirc_mask)
				{
					A2D_ELEM(Maux, i, j ) = A2D_ELEM(Mcirc_mask, i, j);
				}
				transformer.FourierTransform(Maux, Favgmsk);
				CenterFFTbySign(Favgmsk);

			}


			// For squared difference, need the mask of the background to locally normalise the micrograph
			nr_pixels_circular_invmask = 0;
			Mcirc_mask.initZeros();
			FOR_ALL_ELEMENTS_IN_ARRAY2D(Mcirc_mask)
			{
				if (i*i + j*j >= particle_radius2)
				{
					A2D_ELEM(Mcirc_mask, i, j) = 1.;
					nr_pixels_circular_invmask++;
				}
			}

			// Now set the mask in the large square and store its FFT
			Maux.initZeros();
			FOR_ALL_ELEMENTS_IN_ARRAY2D(Mcirc_mask)
			{
				A2D_ELEM(Maux, i, j ) = A2D_ELEM(Mcirc_mask, i, j);
			}
			transformer.FourierTransform(Maux, Finvmsk);
			CenterFFTbySign(Finvmsk);

			// Also get the particle-area mask
			nr_pixels_circular_mask = 0;
			Mcirc_mask.initZeros();
			FOR_ALL_ELEMENTS_IN_ARRAY2D(Mcirc_mask)
			{
				if (i*i + j*j < particle_radius2)
				{
					A2D_ELEM(Mcirc_mask, i, j) = 1.;
					nr_pixels_circular_mask++;
				}
			}

	#ifdef DEBUG
			std::cerr << " min_particle_distance= " << min_particle_distance << " micrograph_size= " << micrograph_size << " downsize_mic= " << downsize_mic << std::endl;
			std::cerr << " nr_pixels_circular_mask= " << nr_pixels_circular_mask << " nr_pixels_circular_invmask= " << nr_pixels_circular_invmask << std::endl;
	#endif


			PPref.clear();
			if (verb > 0)
				init_progress_bar(Mrefs.size());

			Projector PP(micrograph_size, TRILINEAR, padding);
			MultidimArray<RFLOAT> dummy;

			for (int iref = 0; iref < Mrefs.size(); iref++)
			{

				// (Re-)apply the mask to the references
				FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mrefs[iref])
				{
					DIRECT_MULTIDIM_ELEM(Mrefs[iref], n) *= DIRECT_MULTIDIM_ELEM(Mcirc_mask, n);
				}

				// Set reference in the large box of the micrograph
				Maux.initZeros();
				Maux.setXmippOrigin();
				FOR_ALL_ELEMENTS_IN_ARRAY2D(Mrefs[iref])
				{
					A2D_ELEM(Maux, i, j) = A2D_ELEM(Mrefs[iref], i, j);
				}

				// And compute its Fourier Transform inside the Projector
				PP.computeFourierTransformMap(Maux, dummy, downsize_mic, 1, false);
				PPref.push_back(PP);

				if (verb > 0)
					progress_bar(iref+1);

			}

			if (verb > 0)
				progress_bar(Mrefs.size());
		}
		else if (do_LoG && !do_read_fom_maps)
		{
			// Precompute real 2D LoG filter weight arrays once for all micrographs
			const int fx = workSize / 2 + 1;
			const size_t fsize = (size_t)workSize * (size_t)fx;
			LoG_weights.resize(diams_LoG.size());
			for (size_t id = 0; id < diams_LoG.size(); id++)
			{
				const RFLOAT myd = diams_LoG[id];
				RFLOAT isigma2 = (0.5 * (RFLOAT)micrograph_size * angpix) / myd;
				isigma2 *= isigma2;
				LoG_weights[id].resize(fsize);
				RFLOAT *w = LoG_weights[id].data();
				for (long int i = 0; i < workSize; i++)
				{
					const long int ip = (i < fx) ? i : (i - workSize);
					const RFLOAT ip2 = (RFLOAT)ip * (RFLOAT)ip;
					RFLOAT *wrow = w + (size_t)i * (size_t)fx;
					for (long int j = 0; j < fx; j++)
					{
						const RFLOAT r2 = ip2 + (RFLOAT)j * (RFLOAT)j;
						wrow[j] = r2 * exp(-0.5 * r2 / isigma2) / isigma2;
					}
				}
			}
		}
	}

#ifdef TIMING
	timer.toc(TIMING_A4);
	timer.toc(TIMING_A0);
#endif
#ifdef DEBUG
	std::cerr << "Finishing initialise" << std::endl;
#endif
}

void AutoPicker::deviceInitialise()
{
	resolved_gpu_devices.clear();
	device_id = -1;
	ranks_on_gpu = 1;
	local_gpu_rank = 0;

	if (!do_gpu)
		return;

#ifdef _CUDA_ENABLED
	if (!cudaResolveGpuDevices(gpu_ids, resolved_gpu_devices) || resolved_gpu_devices.empty())
	{
		if (verb > 0)
			std::cerr << " + WARNING: No usable CUDA devices found for --gpu \"" << gpu_ids
			          << "\"; falling back cleanly to CPU (zero silent GPU hijack)." << std::endl;
		do_gpu = false;
		device_id = -1;
		return;
	}
	// Deduplicate resolved devices preserving order
	{
		std::vector<int> uniq;
		for (size_t i = 0; i < resolved_gpu_devices.size(); i++)
		{
			if (std::find(uniq.begin(), uniq.end(), resolved_gpu_devices[i]) == uniq.end())
				uniq.push_back(resolved_gpu_devices[i]);
		}
		resolved_gpu_devices.swap(uniq);
	}
	device_id = resolved_gpu_devices[0];
#elif defined _HIP_ENABLED
	int devCount = 0;
	accGPUGetDeviceCount(&devCount);
	if (devCount <= 0)
	{
		do_gpu = false;
		device_id = -1;
		return;
	}
	std::vector<int> parsed;
	if (!parseGpuIdsNoCuda(gpu_ids, parsed))
	{
		do_gpu = false;
		device_id = -1;
		return;
	}
	for (size_t i = 0; i < parsed.size(); i++)
	{
		if (parsed[i] >= 0 && parsed[i] < devCount &&
		    std::find(resolved_gpu_devices.begin(), resolved_gpu_devices.end(), parsed[i]) == resolved_gpu_devices.end())
			resolved_gpu_devices.push_back(parsed[i]);
	}
	if (resolved_gpu_devices.empty())
	{
		do_gpu = false;
		device_id = -1;
		return;
	}
	device_id = resolved_gpu_devices[0];
#else
	if (do_topaz_train || do_topaz_extract)
	{
		if (parseGpuIdsNoCuda(gpu_ids, resolved_gpu_devices) && !resolved_gpu_devices.empty())
			device_id = resolved_gpu_devices[0];
		else
		{
			do_gpu = false;
			device_id = -1;
			return;
		}
	}
	else
	{
		do_gpu = false;
		device_id = -1;
		return;
	}
#endif

	if (verb > 0)
	{
		if (do_topaz_extract && resolved_gpu_devices.size() > 1)
		{
			std::cout << " + Using GPU devices";
			for (size_t i = 0; i < resolved_gpu_devices.size(); i++)
				std::cout << (i == 0 ? " " : ",") << resolved_gpu_devices[i];
			std::cout << " (multi-GPU Topaz sharding)" << std::endl;
		}
		else
		{
			std::cout << " + Using GPU device " << device_id << std::endl;
		}
	}
}

void AutoPicker::ensureOutputDirsForMicrographs()
{
	std::set<std::string> dirs;
	for (size_t imic = 0; imic < fn_micrographs.size(); imic++)
	{
		FileName fn_oroot = getOutputRootName(fn_micrographs[imic]);
		FileName fn_dir = fn_oroot.beforeLastOf("/");
		if (!fn_dir.empty())
			dirs.insert(std::string(fn_dir));
	}
	for (std::set<std::string>::const_iterator it = dirs.begin(); it != dirs.end(); ++it)
		mktree(FileName(*it));
}

void AutoPicker::recordLocalPickStat(const FileName &fn_mic, long int nr_picks, double sum_fom, bool has_file, bool has_fom)
{
	auto it = mic_to_ori_idx.find(std::string(fn_mic));
	if (it == mic_to_ori_idx.end())
		return;
	PickStatRecord rec;
	rec.ori_imic = it->second;
	rec.nr_picks = nr_picks;
	rec.sum_fom = sum_fom;
	rec.has_file = has_file ? 1 : 0;
	rec.has_fom = has_fom ? 1 : 0;
	local_picked_stats.push_back(rec);
}

void AutoPicker::runTopazExtractSingleRank()
{
	const size_t n_mics = fn_micrographs.size();
	if (n_mics == 0)
		return;

	ensureOutputDirsForMicrographs();

	// Fall back cleanly from daemon when --topaz_plot is requested or RELION_TOPAZ_NO_DAEMON=1
	if (do_topaz_plot || TopazDaemonClient::envFlagTrue("RELION_TOPAZ_NO_DAEMON"))
	{
		mktree(fn_odir + "/proc");
		int barstep = XMIPP_MAX(1, (int)(n_mics / 60));
		if (verb > 0)
		{
			std::cout << " Autopicking ..." << std::endl;
			init_progress_bar(n_mics);
		}
		for (long int imic = 0; imic < (long int)n_mics; imic++)
		{
			if (pipeline_control_check_abort_job())
				exit(RELION_EXIT_ABORTED);
			if (verb > 0 && imic % barstep == 0)
				progress_bar(imic);
			autoPickTopazOneMicrograph(fn_micrographs[imic]);
		}
		if (verb > 0)
			progress_bar(n_mics);
		return;
	}

	// Determine daemon devices: single-rank supports multi-GPU sharding (--gpu 0,1 or 0:1)
	std::vector<int> devs;
	if (do_gpu && !resolved_gpu_devices.empty())
		devs = resolved_gpu_devices;
	else
		devs.push_back(-1); // CPU daemon (zero silent GPU hijack!)

	std::vector<std::unique_ptr<TopazDaemonClient> > daemons;
	const std::string model_str = topaz_model.empty() ? std::string("resnet16") : std::string(topaz_model);
	const std::string extra_str = std::string(topaz_additional_args);
	for (size_t i = 0; i < devs.size(); i++)
	{
		std::unique_ptr<TopazDaemonClient> cli(new TopazDaemonClient());
		const int py_threads = (devs[i] < 0) ? nr_threads : 0;
		if (cli->start(std::string(fn_topaz_exe), devs[i], model_str, extra_str, py_threads, 1, verb))
			daemons.push_back(std::move(cli));
	}

	if (daemons.empty())
	{
		if (verb > 0)
			std::cerr << " + WARNING: Falling back to per-micrograph Topaz CLI extraction." << std::endl;
		mktree(fn_odir + "/proc");
		int barstep = XMIPP_MAX(1, (int)(n_mics / 60));
		if (verb > 0)
		{
			std::cout << " Autopicking ..." << std::endl;
			init_progress_bar(n_mics);
		}
		for (long int imic = 0; imic < (long int)n_mics; imic++)
		{
			if (pipeline_control_check_abort_job())
				exit(RELION_EXIT_ABORTED);
			if (verb > 0 && imic % barstep == 0)
				progress_bar(imic);
			autoPickTopazOneMicrograph(fn_micrographs[imic]);
		}
		if (verb > 0)
			progress_bar(n_mics);
		return;
	}

	const int filaments_length_pix = (autopick_helical_segments && helical_tube_length_min > 0)
			? (int)ROUND(helical_tube_length_min / (topaz_downscale * angpix))
			: -1;

	// Bounded producer-consumer pipeline:
	// - Up to 4 NAS reader + FFT-preprocess threads -> bounded queue -> consumer threads per daemon
	struct PrefetchedTopazMic
	{
		long int imic;
		int nx;
		int ny;
		std::vector<float> pixels;
		std::string read_err;
	};

	const int n_daemons = (int)daemons.size();
	const int n_producers = std::min((int)n_mics, std::min(4, std::max(1, std::max(nr_threads, n_daemons * 2))));
	const size_t queue_cap = (size_t)std::max(4, n_daemons * 2);

	std::mutex q_mu;
	std::condition_variable q_not_empty;
	std::condition_variable q_not_full;
	std::deque<PrefetchedTopazMic> q;
	std::atomic<long int> next_produce(0);
	std::atomic<int> active_producers(n_producers);
	std::atomic<bool> stop_flag(false);
	std::atomic<bool> abort_flag(false);
	std::atomic<long int> done_count(0);
	std::mutex stats_mu;

	int barstep = XMIPP_MAX(1, (int)(n_mics / 60));
	if (verb > 0)
	{
		std::cout << " Autopicking ..." << std::endl;
		init_progress_bar(n_mics);
	}

	std::vector<std::thread> producers;
	producers.reserve((size_t)n_producers);
	for (int p = 0; p < n_producers; p++)
	{
		producers.emplace_back([&]() {
			while (!stop_flag.load(std::memory_order_relaxed))
			{
				long int imic = next_produce.fetch_add(1, std::memory_order_relaxed);
				if (imic >= (long int)n_mics)
					break;
				if (pipeline_control_check_abort_job())
				{
					{
						std::lock_guard<std::mutex> lk(q_mu);
						abort_flag.store(true, std::memory_order_relaxed);
						stop_flag.store(true, std::memory_order_relaxed);
					}
					q_not_full.notify_all();
					q_not_empty.notify_all();
					break;
				}
				PrefetchedTopazMic item;
				item.imic = imic;
				item.nx = 0;
				item.ny = 0;
				try
				{
					preprocessMicrographTopazToBuffer(fn_micrographs[imic], topaz_downscale, item.pixels, item.nx, item.ny);
				}
				catch (const std::exception &e)
				{
					item.read_err = e.what();
				}
				catch (RelionError &re)
				{
					item.read_err = re.msg;
				}
				catch (...)
				{
					item.read_err = "Unknown error preprocessing micrograph";
				}
				std::unique_lock<std::mutex> lk(q_mu);
				q_not_full.wait(lk, [&]() { return q.size() < queue_cap || stop_flag.load(std::memory_order_relaxed); });
				if (stop_flag.load(std::memory_order_relaxed))
					break;
				q.push_back(std::move(item));
				lk.unlock();
				q_not_empty.notify_one();
			}
			if (active_producers.fetch_sub(1, std::memory_order_acq_rel) == 1)
			{
				std::lock_guard<std::mutex> lk(q_mu);
				q_not_empty.notify_all();
			}
		});
	}

	// Consumer workers: 2 concurrent request threads per GPU daemon (overlap GPU inference + nogil NMS),
	// 1 thread per CPU daemon.
	std::vector<std::thread> consumers;
	for (int d = 0; d < n_daemons; d++)
	{
		TopazDaemonClient *cli = daemons[d].get();
		const int workers_per_daemon = (cli->deviceId() >= 0 && n_mics > 1) ? 2 : 1;
		for (int w = 0; w < workers_per_daemon; w++)
		{
			consumers.emplace_back([&, cli]() {
				std::vector<TopazPick> picks;
				std::string err;
				while (true)
				{
					PrefetchedTopazMic item;
					{
						std::unique_lock<std::mutex> lk(q_mu);
						q_not_empty.wait(lk, [&]() {
							return !q.empty() || active_producers.load(std::memory_order_acquire) == 0 ||
							       stop_flag.load(std::memory_order_relaxed);
						});
						if (stop_flag.load(std::memory_order_relaxed))
							break;
						if (q.empty())
							break;
						item = std::move(q.front());
						q.pop_front();
					}
					q_not_full.notify_one();

					if (pipeline_control_check_abort_job())
					{
						{
							std::lock_guard<std::mutex> lk(q_mu);
							abort_flag.store(true, std::memory_order_relaxed);
							stop_flag.store(true, std::memory_order_relaxed);
						}
						q_not_full.notify_all();
						q_not_empty.notify_all();
						break;
					}

					const FileName &fn_mic = fn_micrographs[item.imic];
					if (!item.read_err.empty())
					{
						std::cerr << "WARNING: Topaz preprocessing failed for " << fn_mic << ": " << item.read_err << std::endl;
					}
					else
					{
						picks.clear();
						err.clear();
						bool ok = cli->extractFromBuffer(
								item.pixels.data(),
								item.ny,
								item.nx,
								topaz_radius,
								(double)topaz_threshold,
								(double)topaz_downscale,
								autopick_helical_segments,
								filaments_length_pix,
								"",
								picks,
								err);
						if (!ok)
						{
							std::cerr << "WARNING: Topaz daemon error on " << fn_mic << ": " << err << std::endl;
						}
						else
						{
							bool wrote = false;
							double sum_fom = 0.0;
							if (!picks.empty())
							{
								if (verb > 1)
									std::cerr << "Picked " << picks.size() << " of particles " << std::endl;
								FileName fn_pick = getOutputRootName(fn_mic) + "_" + fn_out + ".star";
								wrote = TopazDaemonClient::writeCoordsStarAtomic(fn_pick, picks);
								if (!wrote)
									std::cerr << "WARNING: Failed writing coordinate STAR file: " << fn_pick << std::endl;
								for (size_t k = 0; k < picks.size(); k++)
									sum_fom += picks[k].score;
							}
							std::lock_guard<std::mutex> slk(stats_mu);
							recordLocalPickStat(fn_mic, (long int)picks.size(), sum_fom, wrote, wrote);
						}
					}

					long int done = done_count.fetch_add(1, std::memory_order_relaxed) + 1;
					if (verb > 0 && done % barstep == 0)
					{
						std::lock_guard<std::mutex> slk(stats_mu);
						progress_bar(done);
					}
				}
			});
		}
	}

	for (size_t i = 0; i < producers.size(); i++)
		producers[i].join();
	for (size_t i = 0; i < consumers.size(); i++)
		consumers[i].join();

	for (size_t i = 0; i < daemons.size(); i++)
		daemons[i]->shutdown();
	daemons.clear();

	if (abort_flag.load(std::memory_order_relaxed))
	{
		TopazDaemonClient::shutdownAll();
		exit(RELION_EXIT_ABORTED);
	}

	if (verb > 0)
		progress_bar(n_mics);
}

void AutoPicker::runLoGSingleRank()
{
	const size_t n_mics = fn_micrographs.size();
	if (n_mics == 0)
		return;

	ensureOutputDirsForMicrographs();

	int barstep = XMIPP_MAX(1, (int)(n_mics / 60));
	if (verb > 0)
	{
		std::cout << " Autopicking ..." << std::endl;
		init_progress_bar(n_mics);
	}

	// Bounded 4-thread NAS prefetch pool feeding nr_threads compute workers
	// (when do_read_fom_maps is true, skip raw micrograph prefetch and run directly)
	if (do_read_fom_maps)
	{
		std::atomic<bool> abort_flag(false);
		std::atomic<bool> has_error(false);
		std::exception_ptr caught_ex;
		std::atomic<long int> done_count(0);
		std::mutex stats_mu;
		#pragma omp parallel num_threads(nr_threads)
		{
			LoGThreadFftContext fft_ctx;
			#pragma omp for schedule(dynamic, 1)
			for (long int imic = 0; imic < (long int)n_mics; imic++)
			{
				if (abort_flag.load(std::memory_order_relaxed) || has_error.load(std::memory_order_relaxed))
					continue;
				if (pipeline_control_check_abort_job())
				{
					abort_flag.store(true, std::memory_order_relaxed);
					continue;
				}
				try
				{
					PickStatRecord rec;
					rec.ori_imic = -1;
					autoPickLoGOneMicrographCore(fn_micrographs[imic], imic, NULL, &fft_ctx, &rec);
					long int done = done_count.fetch_add(1, std::memory_order_relaxed) + 1;
					{
						std::lock_guard<std::mutex> lk(stats_mu);
						if (rec.ori_imic >= 0)
							local_picked_stats.push_back(rec);
						if (verb > 0 && done % barstep == 0)
							progress_bar(done);
					}
				}
				catch (...)
				{
					std::lock_guard<std::mutex> lk(stats_mu);
					if (!has_error.load(std::memory_order_relaxed))
					{
						caught_ex = std::current_exception();
						has_error.store(true, std::memory_order_relaxed);
					}
				}
			}
		}
		if (caught_ex)
			std::rethrow_exception(caught_ex);
		if (abort_flag.load(std::memory_order_relaxed))
			exit(RELION_EXIT_ABORTED);
		if (verb > 0)
			progress_bar(n_mics);
		return;
	}

	struct PrefetchedLoGMic
	{
		long int imic;
		Image<RFLOAT> img;
		std::string err;
	};

	const int n_io = std::min((int)n_mics, getAutopickIoThreads(std::max(nr_threads, 4)));
	const int n_compute = std::min((int)n_mics, std::max(1, nr_threads));
	const size_t queue_cap = (size_t)std::max(4, std::min(8, n_compute * 2));

	std::mutex q_mu;
	std::condition_variable q_not_empty;
	std::condition_variable q_not_full;
	std::deque<PrefetchedLoGMic> q;
	std::atomic<long int> next_read(0);
	std::atomic<int> active_readers(n_io);
	std::atomic<bool> stop_flag(false);
	std::atomic<bool> abort_flag(false);
	std::atomic<long int> done_count(0);
	std::mutex stats_mu;
	std::string fatal_err;

	std::vector<std::thread> readers;
	readers.reserve((size_t)n_io);
	for (int r = 0; r < n_io; r++)
	{
		readers.emplace_back([&]() {
			while (!stop_flag.load(std::memory_order_relaxed))
			{
				long int imic = next_read.fetch_add(1, std::memory_order_relaxed);
				if (imic >= (long int)n_mics)
					break;
				if (pipeline_control_check_abort_job())
				{
					{
						std::lock_guard<std::mutex> lk(q_mu);
						abort_flag.store(true, std::memory_order_relaxed);
						stop_flag.store(true, std::memory_order_relaxed);
					}
					q_not_full.notify_all();
					q_not_empty.notify_all();
					break;
				}
				PrefetchedLoGMic item;
				item.imic = imic;
				try
				{
					item.img.read(fn_micrographs[imic]);
				}
				catch (RelionError &re)
				{
					item.err = re.msg;
				}
				catch (const std::exception &e)
				{
					item.err = e.what();
				}
				std::unique_lock<std::mutex> lk(q_mu);
				q_not_full.wait(lk, [&]() { return q.size() < queue_cap || stop_flag.load(std::memory_order_relaxed); });
				if (stop_flag.load(std::memory_order_relaxed))
					break;
				q.push_back(std::move(item));
				lk.unlock();
				q_not_empty.notify_one();
			}
			if (active_readers.fetch_sub(1, std::memory_order_acq_rel) == 1)
			{
				std::lock_guard<std::mutex> lk(q_mu);
				q_not_empty.notify_all();
			}
		});
	}

	std::vector<std::thread> workers;
	workers.reserve((size_t)n_compute);
	for (int w = 0; w < n_compute; w++)
	{
		workers.emplace_back([&]() {
			LoGThreadFftContext fft_ctx;
			while (true)
			{
				PrefetchedLoGMic item;
				{
					std::unique_lock<std::mutex> lk(q_mu);
					q_not_empty.wait(lk, [&]() {
						return !q.empty() || active_readers.load(std::memory_order_acquire) == 0 ||
						       stop_flag.load(std::memory_order_relaxed);
					});
					if (stop_flag.load(std::memory_order_relaxed))
						break;
					if (q.empty())
						break;
					item = std::move(q.front());
					q.pop_front();
				}
				q_not_full.notify_one();

				if (pipeline_control_check_abort_job())
				{
					{
						std::lock_guard<std::mutex> lk(q_mu);
						abort_flag.store(true, std::memory_order_relaxed);
						stop_flag.store(true, std::memory_order_relaxed);
					}
					q_not_full.notify_all();
					q_not_empty.notify_all();
					break;
				}

				if (!item.err.empty())
				{
					{
						std::lock_guard<std::mutex> lk(stats_mu);
						if (fatal_err.empty())
							fatal_err = item.err;
					}
					{
						std::lock_guard<std::mutex> lk(q_mu);
						stop_flag.store(true, std::memory_order_relaxed);
					}
					q_not_full.notify_all();
					q_not_empty.notify_all();
					break;
				}

				PickStatRecord rec;
				rec.ori_imic = -1;
				try
				{
					autoPickLoGOneMicrographCore(fn_micrographs[item.imic], item.imic, &item.img, &fft_ctx, &rec);
				}
				catch (RelionError &re)
				{
					{
						std::lock_guard<std::mutex> lk(stats_mu);
						if (fatal_err.empty())
							fatal_err = re.msg;
					}
					{
						std::lock_guard<std::mutex> lk(q_mu);
						stop_flag.store(true, std::memory_order_relaxed);
					}
					q_not_full.notify_all();
					q_not_empty.notify_all();
					break;
				}
				catch (const std::exception &e)
				{
					{
						std::lock_guard<std::mutex> lk(stats_mu);
						if (fatal_err.empty())
							fatal_err = e.what();
					}
					{
						std::lock_guard<std::mutex> lk(q_mu);
						stop_flag.store(true, std::memory_order_relaxed);
					}
					q_not_full.notify_all();
					q_not_empty.notify_all();
					break;
				}
				catch (...)
				{
					{
						std::lock_guard<std::mutex> lk(stats_mu);
						if (fatal_err.empty())
							fatal_err = "Unknown exception in AutoPicker::runLoGSingleRank";
					}
					{
						std::lock_guard<std::mutex> lk(q_mu);
						stop_flag.store(true, std::memory_order_relaxed);
					}
					q_not_full.notify_all();
					q_not_empty.notify_all();
					break;
				}

				long int done = done_count.fetch_add(1, std::memory_order_relaxed) + 1;
				{
					std::lock_guard<std::mutex> lk(stats_mu);
					if (rec.ori_imic >= 0)
						local_picked_stats.push_back(rec);
					if (verb > 0 && done % barstep == 0)
						progress_bar(done);
				}
			}
		});
	}

	for (size_t i = 0; i < readers.size(); i++)
		readers[i].join();
	for (size_t i = 0; i < workers.size(); i++)
		workers[i].join();

	if (abort_flag.load(std::memory_order_relaxed))
		exit(RELION_EXIT_ABORTED);
	if (!fatal_err.empty())
		REPORT_ERROR(fatal_err);

	if (verb > 0)
		progress_bar(n_mics);
}

void AutoPicker::run()
{
	if (do_topaz_extract)
	{
		runTopazExtractSingleRank();
		return;
	}
	if (do_LoG)
	{
		runLoGSingleRank();
		return;
	}

	int barstep;
	if (verb > 0)
	{
		std::cout << " Autopicking ..." << std::endl;
		init_progress_bar(fn_micrographs.size());
		barstep = XMIPP_MAX(1, fn_micrographs.size() / 60);
	}

	FileName fn_olddir="";
	for (long int imic = 0; imic < fn_micrographs.size(); imic++)
	{

		// Abort through the pipeline_control system
		if (pipeline_control_check_abort_job())
			exit(RELION_EXIT_ABORTED);

		if (verb > 0 && imic % barstep == 0)
			progress_bar(imic);

		// Check new-style outputdirectory exists and make it if not!
		FileName fn_oroot = getOutputRootName(fn_micrographs[imic]);
		FileName fn_dir = fn_oroot.beforeLastOf("/");
		if (fn_dir != fn_olddir)
		{
			// Make a Particles directory
			mktree(fn_dir);
			fn_olddir = fn_dir;
		}
#ifdef TIMING
		timer.tic(TIMING_A5);
#endif
		autoPickOneMicrograph(fn_micrographs[imic], imic);

#ifdef TIMING
		timer.toc(TIMING_A5);
#endif
	}

	if (verb > 0)
		progress_bar(fn_micrographs.size());
}

void AutoPicker::generatePDFLogfile()
{
	const size_t n_ori = fn_ori_micrographs.size();
	long int barstep = XMIPP_MAX(1, (long int)(n_ori / 60));
	if (verb > 0)
	{
		std::cout << " Generating  output list of coordinate files ... " << std::endl;
		init_progress_bar(n_ori);
	}

	// Merge any single-rank local_picked_stats into picked_stats (indexed by ori_imic)
	std::vector<PickStatRecord> stats(n_ori);
	std::vector<uint8_t> has_cached(n_ori, 0);
	for (size_t i = 0; i < picked_stats.size(); i++)
	{
		long int idx = picked_stats[i].ori_imic;
		if (idx >= 0 && (size_t)idx < n_ori)
		{
			stats[(size_t)idx] = picked_stats[i];
			has_cached[(size_t)idx] = 1;
		}
	}
	for (size_t i = 0; i < local_picked_stats.size(); i++)
	{
		long int idx = local_picked_stats[i].ori_imic;
		if (idx >= 0 && (size_t)idx < n_ori)
		{
			stats[(size_t)idx] = local_picked_stats[i];
			has_cached[(size_t)idx] = 1;
		}
	}

	// Identify micrographs whose coordinate STAR files need disk inspection
	// (e.g. --only_do_unfinished skipped files or non-cached paths)
	std::vector<size_t> missing_idx;
	for (size_t imic = 0; imic < n_ori; imic++)
	{
		if (!has_cached[imic])
			missing_idx.push_back(imic);
	}

	if (!missing_idx.empty())
	{
		const int n_io = std::min((int)missing_idx.size(), getAutopickIoThreads(std::max(nr_threads, 4)));
		#pragma omp parallel for schedule(dynamic, 4) num_threads(n_io)
		for (size_t k = 0; k < missing_idx.size(); k++)
		{
			const size_t imic = missing_idx[k];
			PickStatRecord rec;
			rec.ori_imic = (long int)imic;
			rec.nr_picks = 0;
			rec.sum_fom = 0.0;
			rec.has_file = 0;
			rec.has_fom = 0;

			FileName fn_pick = getOutputRootName(fn_ori_micrographs[imic]) + "_" + fn_out + ".star";
			if (exists(fn_pick))
			{
				rec.has_file = 1;
				MetaDataTable MD;
				MD.read(fn_pick);
				rec.nr_picks = MD.numberOfObjects();
				if (MD.containsLabel(EMDL_PARTICLE_AUTOPICK_FOM))
				{
					rec.has_fom = 1;
					double sum_fom = 0.0;
					RFLOAT fom = 0.0;
					FOR_ALL_OBJECTS_IN_METADATA_TABLE(MD)
					{
						MD.getValue(EMDL_PARTICLE_AUTOPICK_FOM, fom);
						sum_fom += fom;
					}
					rec.sum_fom = sum_fom;
				}
			}
			stats[imic] = rec;
		}
	}

	MetaDataTable MDcoords;
	MetaDataTable MDresult;
	long total_nr_picked = 0;
	int nr_coord_files = 0;
	for (size_t imic = 0; imic < n_ori; imic++)
	{
		const PickStatRecord &rec = stats[imic];
		if (rec.has_file)
		{
			FileName fn_pick = getOutputRootName(fn_ori_micrographs[imic]) + "_" + fn_out + ".star";
			MDcoords.addObject();
			MDcoords.setValue(EMDL_MICROGRAPH_NAME, fn_ori_micrographs[imic]);
			MDcoords.setValue(EMDL_MICROGRAPH_COORDINATES, fn_pick);
			nr_coord_files++;

			total_nr_picked += rec.nr_picks;
			if (rec.has_fom)
			{
				RFLOAT avg_fom = (rec.nr_picks > 0) ? (RFLOAT)(rec.sum_fom / (double)rec.nr_picks) : (RFLOAT)0.;
				// mis-use MetadataTable to conveniently make histograms and value-plots
				MDresult.addObject();
				MDresult.setValue(EMDL_MICROGRAPH_NAME, fn_ori_micrographs[imic]);
				MDresult.setValue(EMDL_PARTICLE_AUTOPICK_FOM, avg_fom);
				MDresult.setValue(EMDL_MLMODEL_GROUP_NR_PARTICLES, rec.nr_picks);
			}
		}

		if (verb > 0 && (long int)imic % barstep == 0) progress_bar(imic);
	}


	FileName fn_coords = fn_odir + fn_out + ".star";
	MDcoords.setName("coordinate_files");

    MetaDataTable MDhead;
    MDhead.setName("general");
    MDhead.setIsList(true);
    MDhead.addObject();
    std::string picktype("particles");
    if (autopick_helical_segments) picktype = "startend";
    MDhead.setValue(EMDL_MICROGRAPH_PICKTYPE, picktype);

    std::vector<MetaDataTable> MDins;
    MDins.push_back(MDhead);
    MDins.push_back(MDcoords);
    writeMultipleTablesToStar(MDins, fn_coords);

	if (verb > 0 )
	{
		progress_bar(fn_ori_micrographs.size());
		std::cout << " Saved list with " << nr_coord_files << " coordinate files in: " << fn_coords << std::endl;
	}

	if (verb > 0)
	{
		std::cout << " Total number of particles from " << fn_ori_micrographs.size() << " micrographs is " << total_nr_picked << std::endl;

		long avg = 0;
		if (fn_ori_micrographs.size() > 0) avg = ROUND((RFLOAT)total_nr_picked/fn_ori_micrographs.size());
		std::cout << " i.e. on average there were " << avg << " particles per micrograph" << std::endl;
		if (do_topaz_extract)
			std::cout << " but for Topaz picking, you will want to select on rlnAutopickFigureOfMerit in the Particle extraction." << std::endl;

		std::cout << " Now generating logfile.pdf ... " << std::endl;
	}

	// Values for all micrographs
	FileName fn_eps;
	std::vector<FileName> all_fn_eps;
	std::vector<RFLOAT> histX, histY;

	MDresult.write(fn_odir + "summary.star");
	CPlot2D *plot2Db=new CPlot2D("Nr of picked particles for all micrographs");
	MDresult.addToCPlot2D(plot2Db, EMDL_UNDEFINED, EMDL_MLMODEL_GROUP_NR_PARTICLES, 1.);
	plot2Db->SetDrawLegend(false);
	fn_eps = fn_odir + "all_nr_parts.eps";
	plot2Db->OutputPostScriptPlot(fn_eps);
	all_fn_eps.push_back(fn_eps);
	delete plot2Db;
	if (MDresult.numberOfObjects() > 3)
	{
		CPlot2D *plot2D=new CPlot2D("");
		MDresult.columnHistogram(EMDL_MLMODEL_GROUP_NR_PARTICLES,histX,histY,0, plot2D);
		fn_eps = fn_odir + "histogram_nrparts.eps";
		plot2D->SetTitle("Histogram of nr of picked particles per micrograph");
		plot2D->OutputPostScriptPlot(fn_eps);
		all_fn_eps.push_back(fn_eps);
		delete plot2D;
	}

	CPlot2D *plot2Dc=new CPlot2D("Average autopick FOM for all micrographs");
	MDresult.addToCPlot2D(plot2Dc, EMDL_UNDEFINED, EMDL_PARTICLE_AUTOPICK_FOM, 1.);
	plot2Dc->SetDrawLegend(false);
	fn_eps = fn_odir + "all_FOMs.eps";
	plot2Dc->OutputPostScriptPlot(fn_eps);
	all_fn_eps.push_back(fn_eps);
	delete plot2Dc;
	if (MDresult.numberOfObjects() > 3)
	{
		CPlot2D *plot2Dd=new CPlot2D("");
		MDresult.columnHistogram(EMDL_PARTICLE_AUTOPICK_FOM,histX,histY,0, plot2Dd);
		fn_eps = fn_odir + "histogram_FOMs.eps";
		plot2Dd->SetTitle("Histogram of average autopick FOM per micrograph");
		plot2Dd->OutputPostScriptPlot(fn_eps);
		all_fn_eps.push_back(fn_eps);
		delete plot2Dd;
	}

	joinMultipleEPSIntoSinglePDF(fn_odir + "logfile.pdf", all_fn_eps);

	if (verb > 0)
	{
		std::cout << " Done! Written: " << fn_odir << "logfile.pdf " << std::endl;
	}

}

std::vector<AmyloidCoord> AutoPicker::findNextCandidateCoordinates(AmyloidCoord &mycoord, std::vector<AmyloidCoord> &circle,
		RFLOAT threshold_value, RFLOAT max_psidiff, int skip_side, float scale,
		MultidimArray<RFLOAT> &Mccf, MultidimArray<RFLOAT> &Mpsi)
{

    std::vector<AmyloidCoord> result;

	int new_micrograph_xsize = (int)((float)micrograph_xsize*scale);
    int new_micrograph_ysize = (int)((float)micrograph_ysize*scale);
    int skip_side_pix = ROUND(skip_side * scale);
	Matrix2D<RFLOAT> A2D;
	Matrix1D<RFLOAT> vec_c(2), vec_p(2);
	rotation2DMatrix(-mycoord.psi, A2D, false);

	for (int icoor = 0; icoor < circle.size(); icoor++)
	{
		// Rotate the circle-vector coordinates along the mycoord.psi
		XX(vec_c) = (circle[icoor]).x;
		YY(vec_c) = (circle[icoor]).y;
		vec_p = A2D * vec_c;

		long int jj = ROUND(mycoord.x + XX(vec_p));
		long int ii = ROUND(mycoord.y + YY(vec_p));

        if ( (jj >= (FIRST_XMIPP_INDEX(new_micrograph_xsize) + skip_side_pix + 1))
          && (jj <  (LAST_XMIPP_INDEX(new_micrograph_xsize) - skip_side_pix - 1))
          && (ii >= (FIRST_XMIPP_INDEX(new_micrograph_ysize) + skip_side_pix + 1))
          && (ii <  (LAST_XMIPP_INDEX(new_micrograph_ysize) - skip_side_pix - 1)) )
        {
        	RFLOAT myccf = A2D_ELEM(Mccf, ii, jj);
        	RFLOAT mypsi = A2D_ELEM(Mpsi, ii, jj);

        	// Small difference in psi-angle with mycoord
			RFLOAT psidiff = fabs(mycoord.psi - mypsi);
			psidiff = realWRAP(psidiff, 0., 360.);
			if (psidiff > 180.)
					psidiff -= 180.;
			if (psidiff > 90.)
					psidiff -= 180.;

			if (fabs(psidiff) < max_psidiff && myccf > threshold_value)
			{
        		AmyloidCoord newcoord;
        		newcoord.x = mycoord.x + XX(vec_p);
        		newcoord.y = mycoord.y + YY(vec_p);
        		newcoord.psi = A2D_ELEM(Mpsi, ii, jj);
        		newcoord.fom = myccf;
        		//std::cerr << " myccf= " << myccf << " psi= " << newcoord.psi << std::endl;
        		result.push_back(newcoord);
        	}
        }
	}

	return result;

}



AmyloidCoord AutoPicker::findNextAmyloidCoordinate(AmyloidCoord &mycoord, std::vector<AmyloidCoord> &circle, RFLOAT threshold_value,
		RFLOAT max_psidiff, RFLOAT amyloid_diameter_pix, int skip_side, float scale,
		MultidimArray<RFLOAT> &Mccf, MultidimArray<RFLOAT> &Mpsi)
{

	int new_micrograph_xsize = (int)((float)micrograph_xsize*scale);
    int new_micrograph_ysize = (int)((float)micrograph_ysize*scale);
    int skip_side_pix = ROUND(skip_side * scale);

	// Return if this one has been done already..
	AmyloidCoord result;
	result.x = result.y = result.psi = 0.;
	result.fom = -999.;
	if (A2D_ELEM(Mccf, ROUND(mycoord.y), ROUND(mycoord.x)) < threshold_value)
		return result;

	// Set FOM to small value in circle around mycoord
	int myrad = ROUND(0.5*helical_tube_diameter/angpix*scale);
    float myrad2 = (float)myrad * (float)myrad;
    for (int ii = -myrad; ii <= myrad; ii++)
    {
    	for (int jj = -myrad; jj <= myrad; jj++)
    	{
    		float r2 = (float)(ii*ii) + (float)(jj*jj);
    		if (r2 < myrad2)
    		{

    			long int jp = ROUND(mycoord.x + jj);
    			long int ip = ROUND(mycoord.y + ii);
    			//std::cerr << " jp= " << jp << " ip= " << ip << " jj= " << jj  << " ii= " << ii<< std::endl;
    	        //std::cerr << " FIRST_XMIPP_INDEX(new_micrograph_xsize)= " << FIRST_XMIPP_INDEX(new_micrograph_xsize) + skip_side_pix + 1<< " LAST_XMIPP_INDEX(new_micrograph_xsize)= " << LAST_XMIPP_INDEX(new_micrograph_xsize)- skip_side_pix - 1 << std::endl;
    	        //std::cerr << " FIRST_XMIPP_INDEX(new_micrograph_ysize)= " << FIRST_XMIPP_INDEX(new_micrograph_ysize) + skip_side_pix + 1<< " LAST_XMIPP_INDEX(new_micrograph_ysize)= " << LAST_XMIPP_INDEX(new_micrograph_ysize)- skip_side_pix - 1 << std::endl;
    			if ( (jp >= (FIRST_XMIPP_INDEX(XSIZE(Mccf)) ))
    	          && (jp <=  (LAST_XMIPP_INDEX(XSIZE(Mccf)) ))
    	          && (ip >= (FIRST_XMIPP_INDEX(YSIZE(Mccf)) ))
    	          && (ip <=  (LAST_XMIPP_INDEX(YSIZE(Mccf)) )) )
    	        	 A2D_ELEM(Mccf, ip, jp) = -999.;
    		}
    	}
    }

	// See how far we can grow in any of the circle directions....
	// Recursive call to findNextCandidateCoordinates....
	// Let's search 3 layers deep...
	std::vector<AmyloidCoord> new1coords;
	new1coords = findNextCandidateCoordinates(mycoord, circle, threshold_value, max_psidiff, skip_side, scale, Mccf, Mpsi);

	long int N = new1coords.size();
	std::vector<int> max_depths(N, 0);
	std::vector<RFLOAT> max_sumfoms(N, -9999.);

	RFLOAT sumfom = 0.;
	RFLOAT max_sumfom = -9999.;
	int best_inew1=-1;
	for (int inew1 = 0; inew1 < new1coords.size(); inew1++)
	{
		sumfom = new1coords[inew1].fom;
		if (sumfom > max_sumfom)
		{
			max_sumfom = sumfom;
			best_inew1 = inew1;
		}

		std::vector<AmyloidCoord> new2coords;
		new2coords = findNextCandidateCoordinates(new1coords[inew1], circle, threshold_value, max_psidiff, skip_side, scale, Mccf, Mpsi);
		for (int inew2 = 0; inew2 < new2coords.size(); inew2++)
		{

			sumfom = new1coords[inew1].fom + new2coords[inew2].fom;
			if (sumfom > max_sumfom)
			{
				max_sumfom = sumfom;
				best_inew1 = inew1;
			}

			std::vector<AmyloidCoord> new3coords;
			new3coords = findNextCandidateCoordinates(new2coords[inew2], circle, threshold_value, max_psidiff, skip_side, scale, Mccf, Mpsi);
			for (int inew3 = 0; inew3 < new3coords.size(); inew3++)
			{
				sumfom = new1coords[inew1].fom + new2coords[inew2].fom + new3coords[inew3].fom;
				if (sumfom > max_sumfom)
				{
					max_sumfom = sumfom;
					best_inew1 = inew1;
				}

				std::vector<AmyloidCoord> new4coords;
				new4coords = findNextCandidateCoordinates(new3coords[inew3], circle, threshold_value, max_psidiff, skip_side, scale, Mccf, Mpsi);
				for (int inew4 = 0; inew4 < new4coords.size(); inew4++)
				{
					sumfom = new1coords[inew1].fom + new2coords[inew2].fom + new3coords[inew3].fom + new4coords[inew4].fom;
					if (sumfom > max_sumfom)
					{
						max_sumfom = sumfom;
						best_inew1 = inew1;
					}
				}
			}
		}
	}

	if (best_inew1 < 0)
	{
		return result;
	}
	else
	{
		/*
		RFLOAT prevpsi = (best_inew1 > 0) ? new1coords[best_inew1-1].psi : -99999.;
		RFLOAT nextpsi = (new1coords.size() - best_inew1 > 1) ? new1coords[best_inew1+1].psi : -99999.;

		RFLOAT nextpsidiff = -9999., prevpsidiff=-9999.;
		if (prevpsi > -999.)
		{
			RFLOAT psidiff = fabs(mycoord.psi - prevpsi);
			psidiff = realWRAP(psidiff, 0., 360.);
			if (psidiff > 180.)
					psidiff -= 180.;
			if (psidiff > 90.)
					psidiff -= 180.;
			prevpsidiff = psidiff;
		}
		if (nextpsi > -999.)
		{
			RFLOAT psidiff = fabs(mycoord.psi - nextpsi);
			psidiff = realWRAP(psidiff, 0., 360.);
			if (psidiff > 180.)
					psidiff -= 180.;
			if (psidiff > 90.)
					psidiff -= 180.;
			nextpsidiff = psidiff;
		}



		std::cerr << " new1coords[best_inew1].fom= " << new1coords[best_inew1].fom
				<< " x= " << new1coords[best_inew1].x
				<< " y= " << new1coords[best_inew1].y
				<< " myx= " << mycoord.x
				<< " myy= " << mycoord.y
				<< " mypsi= " << mycoord.psi
				<< " new1coords[best_inew1].psi= " << new1coords[best_inew1].psi
				<< " prevpsi= " << prevpsi << " prevpsidiff= " << prevpsidiff
				<< " nextpsi= " << nextpsi << " nextpsidiff= " << nextpsidiff
				<< std::endl;
		*/
		return new1coords[best_inew1];
	}
}

void AutoPicker::pickAmyloids(
		MultidimArray<RFLOAT>& Mccf,
		MultidimArray<RFLOAT>& Mpsi,
		MultidimArray<RFLOAT>& Mstddev,
		MultidimArray<RFLOAT>& Mavg,
		RFLOAT threshold_value,
		RFLOAT max_psidiff,
		FileName& fn_mic_in,
		FileName& fn_star_out,
		RFLOAT amyloid_width,
		int skip_side, float scale)
{


	// Set up a vector with coordinates of feasible next coordinates regarding distance and psi-angle
    std::vector<AmyloidCoord> circle;
	int myrad = ROUND(0.5*helical_tube_diameter/angpix*scale);
    int myradb = myrad + 1;
    float myrad2 = (float)myrad * (float)myrad;
    float myradb2 = (float)myradb * (float)myradb;
    for (int ii = -myradb; ii <= myradb; ii++)
    {
    	for (int jj = -myradb; jj <= myradb; jj++)
    	{
    		float r2 = (float)(ii*ii) + (float)(jj*jj);
    		if (r2 > myrad2 && r2 <= myradb2)
    		{
                float myang = RAD2DEG(atan2((float)(ii),(float)(jj)));
                if (myang > 90.)
                    myang -= 180.;
                if (myang < -90.)
                    myang += 180.;
                if (fabs(myang) < max_psidiff)
                {
                	AmyloidCoord circlecoord;
                	circlecoord.x = (RFLOAT)jj;
                	circlecoord.y = (RFLOAT)ii;
                	circlecoord.fom =0.;
                	circlecoord.psi =myang;
                	circle.push_back(circlecoord);
                	//std::cerr << " circlecoord.x= " << circlecoord.x << " circlecoord.y= " << circlecoord.y << " psi= " << circlecoord.psi << std::endl;
                }
    		}
    	}
    }

	std::vector< std::vector <AmyloidCoord> > helices;
	bool no_more_ccf_peaks = false;
	while (!no_more_ccf_peaks)
	{
		long int imax, jmax;
		float myccf = Mccf.maxIndex(imax, jmax);
		float mypsi = Mpsi(imax, jmax);

		// Stop searching if all pixels are below min_ccf!
		//std::cerr << " myccf= " << myccf << " imax= " << imax << " jmax= " << jmax << std::endl;
		//std::cerr << " helices.size()= " << helices.size() << " threshold_value= " << threshold_value << " mypsi= " << mypsi << std::endl;
		if (myccf < threshold_value)
			no_more_ccf_peaks = true;

		std::vector<AmyloidCoord> helix;
		AmyloidCoord coord, newcoord;
		coord.x = jmax;
		coord.y = imax;
		coord.fom = myccf;
		coord.psi = mypsi;
		helix.push_back(coord);

		bool is_done_start = false;
		bool is_done_end = false;
		while ( (!is_done_start) || (!is_done_end) )
		{
			if (!is_done_start)
			{
				newcoord = findNextAmyloidCoordinate(helix[0], circle, threshold_value, max_psidiff,
						helical_tube_diameter/angpix, ROUND(skip_side), scale, Mccf, Mpsi);
				//std::cerr << " START newcoord.x= " << newcoord.x << " newcoord.y= " << newcoord.y << " newcoord.fom= " << newcoord.fom
				//		<< " stddev = " << A2D_ELEM(Mstddev, ROUND(newcoord.y), ROUND(newcoord.x))
				//		<< " avg= " <<	A2D_ELEM(Mavg, ROUND(newcoord.y), ROUND(newcoord.x))	<< std::endl;
				// Also check for Mstddev value
				if (newcoord.fom > threshold_value &&
						!(max_stddev_noise > 0. && A2D_ELEM(Mstddev, ROUND(newcoord.y), ROUND(newcoord.x)) > max_stddev_noise) &&
						!(min_avg_noise > -900. && A2D_ELEM(Mavg, ROUND(newcoord.y), ROUND(newcoord.x)) < min_avg_noise) )
					helix.insert(helix.begin(), newcoord);
				else
					is_done_start = true;
			}
			if (!is_done_end)
			{
				newcoord = findNextAmyloidCoordinate(helix[helix.size()-1], circle, threshold_value, max_psidiff,
						helical_tube_diameter/angpix, ROUND(skip_side), scale, Mccf, Mpsi);
				//std::cerr << " END newcoord.x= " << newcoord.x << " newcoord.y= " << newcoord.y << " newcoord.fom= " << newcoord.fom << std::endl;
				if (newcoord.fom > threshold_value &&
						!(max_stddev_noise > 0. && A2D_ELEM(Mstddev, ROUND(newcoord.y), ROUND(newcoord.x)) > max_stddev_noise) &&
						!(min_avg_noise > -900. && A2D_ELEM(Mavg, ROUND(newcoord.y), ROUND(newcoord.x)) < min_avg_noise) )
					helix.push_back(newcoord);
				else
					is_done_end = true;
			}
			//std::cerr << " is_done_start= " << is_done_start << " is_done_end= " << is_done_end << std::endl;
		}

		//std::cerr << " helix.size()= " << helix.size() << std::endl;
		if (helical_tube_diameter*0.5*helix.size() > helical_tube_length_min)
		{
			helices.push_back(helix);
			/*
			std::cerr << "PUSHING BACK HELIX " << helices.size() << " << WITH SIZE= " << helix.size() << std::endl;
			char c;
			std::cerr << " helices.size()= " << helices.size() << std::endl;
			std::cerr << "press any key" << std::endl;
			//std::cin >> c;
			Image<RFLOAT> It;
			It()=Mccf;
			It.write("Mccf.spi");

			// TMP
			//no_more_ccf_peaks=true;
			 */
		}

	} // end while (!no_more_ccf_peaks)

	// Now write out in a STAR file
	// Write out a STAR file with the coordinates
	FileName fn_tmp;
	MetaDataTable MDout;

	// Only output STAR header if there are no tubes...
	MDout.clear();
	MDout.addLabel(EMDL_IMAGE_COORD_X);
	MDout.addLabel(EMDL_IMAGE_COORD_Y);
	MDout.addLabel(EMDL_PARTICLE_AUTOPICK_FOM);
	MDout.addLabel(EMDL_PARTICLE_HELICAL_TUBE_ID);
	MDout.addLabel(EMDL_ORIENT_TILT_PRIOR);
	MDout.addLabel(EMDL_ORIENT_PSI_PRIOR);
	MDout.addLabel(EMDL_PARTICLE_HELICAL_TRACK_LENGTH_ANGSTROM);
	MDout.addLabel(EMDL_ORIENT_PSI_PRIOR_FLIP_RATIO);
	MDout.addLabel(EMDL_ORIENT_ROT_PRIOR_FLIP_RATIO);	// KThurber


	float interbox_dist = (min_particle_distance / angpix);
	// Write out segments all all helices
	int helixid = 0;
	for (int ihelix = 0; ihelix < helices.size(); ihelix++)
	{
		RFLOAT leftover_dist = 0.;
		RFLOAT tube_length = 0.;
		for (long int iseg = 0; iseg < helices[ihelix].size()-1; iseg++)
		//for (long int iseg = 0; iseg < helices[ihelix].size(); iseg++)
		{

			/*

 				RFLOAT xval =  (helices[ihelix][iseg].x / scale) - (RFLOAT)(FIRST_XMIPP_INDEX(micrograph_xsize));
				RFLOAT yval =  (helices[ihelix][iseg].y / scale) - (RFLOAT)(FIRST_XMIPP_INDEX(micrograph_ysize));
				MDout.addObject();
				MDout.setValue(EMDL_IMAGE_COORD_X, xval);
				MDout.setValue(EMDL_IMAGE_COORD_Y, yval);
				MDout.setValue(EMDL_PARTICLE_HELICAL_TUBE_ID, ihelix+1); // start counting at 1
				MDout.setValue(EMDL_ORIENT_PSI_PRIOR, helices[ihelix][iseg].psi);
 	 	 	 */

			// Distance to next segment
			float dx = (float)(helices[ihelix][iseg+1].x - helices[ihelix][iseg].x)/ scale;
			float dy = (float)(helices[ihelix][iseg+1].y - helices[ihelix][iseg].y)/ scale;
			float distnex = sqrt(dx*dx + dy*dy);
			float myang = -1. * RAD2DEG(atan2(dy,dx));
			for (float position = leftover_dist; position < distnex; position+= interbox_dist)
			{
				RFLOAT frac = position/distnex;
				RFLOAT xval =  (helices[ihelix][iseg].x / scale) - (RFLOAT)(FIRST_XMIPP_INDEX(micrograph_xsize)) + frac * dx;
				RFLOAT yval =  (helices[ihelix][iseg].y / scale) - (RFLOAT)(FIRST_XMIPP_INDEX(micrograph_ysize)) + frac * dy;

				MDout.addObject();
				MDout.setValue(EMDL_IMAGE_COORD_X, xval);
				MDout.setValue(EMDL_IMAGE_COORD_Y, yval);
				MDout.setValue(EMDL_PARTICLE_AUTOPICK_FOM, helices[ihelix][iseg].fom);
				MDout.setValue(EMDL_PARTICLE_HELICAL_TUBE_ID, ihelix+1); // start counting at 1
				MDout.setValue(EMDL_ORIENT_TILT_PRIOR, 90.);
				MDout.setValue(EMDL_ORIENT_PSI_PRIOR, myang);
				MDout.setValue(EMDL_PARTICLE_HELICAL_TRACK_LENGTH_ANGSTROM, angpix * tube_length);
				MDout.setValue(EMDL_ORIENT_PSI_PRIOR_FLIP_RATIO, 0.5);
				MDout.setValue(EMDL_ORIENT_ROT_PRIOR_FLIP_RATIO, 0.5);	// KThurber

				leftover_dist = interbox_dist + (distnex - position);
				tube_length += interbox_dist;
			}
		}
		helixid++;
	}

	fn_tmp = getOutputRootName(fn_mic_in) + "_" + fn_star_out + ".star";
	MDout.write(fn_tmp);


}

void AutoPicker::pickCCFPeaks(
		const MultidimArray<RFLOAT>& Mccf,
		const MultidimArray<RFLOAT>& Mstddev,
		const MultidimArray<RFLOAT>& Mavg,
		const MultidimArray<int>& Mclass,
		RFLOAT threshold_value,
		int peak_r_min,
		RFLOAT particle_diameter_pix,
		std::vector<ccfPeak>& ccf_peak_list,
		MultidimArray<RFLOAT>& Mccfplot,
		int skip_side, float scale)
{
	MultidimArray<int> Mrec;
	std::vector<ccfPixel> ccf_pixel_list;
	ccfPeak ccf_peak_small, ccf_peak_big;
	std::vector<ccfPeak> ccf_peak_list_aux;
	int new_micrograph_xsize = (int)((float)micrograph_xsize*scale);
	int new_micrograph_ysize = (int)((float)micrograph_ysize*scale);
	int nr_pixels;
	RFLOAT ratio;

	// Rescale skip_side and particle_diameter_pix
	skip_side = (int)((float)skip_side*scale);
	particle_diameter_pix *= scale;
	//int micrograph_core_size = XMIPP_MIN(micrograph_xsize, micrograph_ysize) - skip_side * 2 - 2;

	if ( (NSIZE(Mccf) != 1) || (ZSIZE(Mccf) != 1) || (YSIZE(Mccf) != XSIZE(Mccf)) )
		REPORT_ERROR("autopicker.cpp::pickCCFPeaks: The micrograph should be a 2D square!");
	if ( (XSIZE(Mccf) < new_micrograph_xsize) || (YSIZE(Mccf) < new_micrograph_ysize) )
		REPORT_ERROR("autopicker.cpp::pickCCFPeaks: Invalid dimensions for Mccf!");
	//if (micrograph_core_size < 100*scale)
	//	REPORT_ERROR("autopicker.cpp::pickCCFPeaks: Size of the micrograph is too small compared to that of the particle box!");
	if ( (STARTINGY(Mccf) != FIRST_XMIPP_INDEX(YSIZE(Mccf))) || (STARTINGX(Mccf) != FIRST_XMIPP_INDEX(XSIZE(Mccf))) )
		REPORT_ERROR("autopicker.cpp::pickCCFPeaks: The origin of input 3D MultidimArray is not at the center (use v.setXmippOrigin() before calling this function)!");
	if (Mccf.sameShape(Mclass) == false)
		REPORT_ERROR("autopicker.cpp::pickCCFPeaks: Mccf and Mclass should have the same shape!");
	if (peak_r_min < 1)
		REPORT_ERROR("autopicker.cpp::pickCCFPeaks: Radii of peak should be positive!");
	if (particle_diameter_pix < 5. * scale)
		REPORT_ERROR("autopicker.cpp::pickCCFPeaks: Particle diameter should be larger than 5 pixels!");

	// Init output
	ccf_peak_list.clear();
	Mccfplot.clear();
	Mccfplot.resize(Mccf);
	Mccfplot.initZeros();
	Mccfplot.setXmippOrigin();

	RFLOAT avg0, stddev0, maxccf0, minccf0;
	Mccf.computeStats(avg0, stddev0, minccf0, maxccf0);

	// Collect all high ccf pixels
	Mrec.clear();
	Mrec.resize(Mccf);
	Mrec.initConstant(0);
	Mrec.setXmippOrigin();
	nr_pixels = 0;
	for (int ii = FIRST_XMIPP_INDEX(new_micrograph_ysize) + skip_side; ii <= LAST_XMIPP_INDEX(new_micrograph_ysize) - skip_side; ii++)
	{
		for (int jj = FIRST_XMIPP_INDEX(new_micrograph_xsize) + skip_side; jj <= LAST_XMIPP_INDEX(new_micrograph_xsize) - skip_side; jj++)
		{
			// Only check stddev in the noise areas if max_stddev_noise is positive!
			if (max_stddev_noise > 0. && A2D_ELEM(Mstddev, ii, jj) > max_stddev_noise)
				continue;

			if (min_avg_noise > -900. && A2D_ELEM(Mavg, ii, jj) < min_avg_noise)
				continue;

			RFLOAT fom = A2D_ELEM(Mccf, ii, jj);
			nr_pixels++;
			if (fom > threshold_value)
			{
				A2D_ELEM(Mrec, ii, jj) = 1;
				ccf_pixel_list.push_back(ccfPixel(jj, ii, fom));
			}
		}
	}
	std::sort(ccf_pixel_list.begin(), ccf_pixel_list.end());
#ifdef DEBUG_HELIX
	std::cout << " nr_high_ccf_pixels= " << ccf_pixel_list.size() << std::endl;
#endif

	// Do not do anything if nr_high_ccf_pixels is too small or too large! Thres is restricted to 0.01%-10% beforehand.
	if ( (nr_pixels < 100) || (ccf_pixel_list.size() < 10) )
	{
		ccf_peak_list.clear();
		return;
	}
	ratio = ((RFLOAT)(ccf_pixel_list.size())) / ((RFLOAT)(nr_pixels));
#ifdef DEBUG_HELIX
	std::cout << " ratio= " << ratio << std::endl;
#endif
	// Sjors changed ratio threshold to 0.5 on 21nov2017 for tau filaments
	//if (ratio > 0.1)
	if (ratio > 0.5)
	{
		ccf_peak_list.clear();
		return;
	}

	// Find all peaks! (From the highest fom values)
	ccf_peak_list.clear();
	for (int id = ccf_pixel_list.size() - 1; id >= 0; id--)
	{
		int x_new, y_new, x_old, y_old, rmax, rmax2, iref;
		int rmax_min = peak_r_min;
		int rmax_max;
		int iter_max = 3;
		RFLOAT fom_max;
		RFLOAT area_percentage_min = 0.8;

		// Deal with very small shrink values. But it still not performs well if workFrac < 0.2
		if ( (scale < 0.5) && (scale > 0.2) )
			area_percentage_min = 0.2 + (2. * (scale - 0.2));
		else if (scale < 0.2)
			area_percentage_min = 0.2;

		// Check if this ccf pixel is covered by another peak
		x_old = x_new = ROUND(ccf_pixel_list[id].x);
		y_old = y_new = ROUND(ccf_pixel_list[id].y);
		if (A2D_ELEM(Mrec, y_new, x_new) == 0)
			continue;

		iref = A2D_ELEM(Mclass, y_new, x_new);
		fom_max = A2D_ELEM(Mccf, y_new, x_new);

		// Pick a peak starting from this ccf pixel
		ccf_peak_small.clear();
		ccf_peak_big.clear();
		rmax_max = ROUND(particle_diameter_pix / 2.); // Sep29,2015 ????????????
		// Sjors 21nov2017 try to adapt for tau fibrils ....
		//if (rmax_max < 100)
		//	rmax_max = 100;
		for (rmax = rmax_min; rmax < rmax_max; rmax++)
		{
			// Record the smaller peak
			ccf_peak_small = ccf_peak_big;

			//std::cout << " id= " << id << ", rmax= " << rmax << ", p= " << ccf_peak_small.area_percentage << std::endl;

			// 5 iterations to guarantee convergence??????????????
			// Require 5 iterations for stablising the center of this peak under this rmax
			for (int iter = 0; iter < iter_max; iter++)
			{
				// Empty this peak
				ccf_peak_big.clear();

				// New rmax
				rmax2 = rmax * rmax;

				// Get all ccf pixels within this rmax
				for (int dx = -rmax; dx <= rmax; dx++)
				{
					for (int dy = -rmax; dy <= rmax; dy++)
					{
						// Boundary checks
						if ( (dx * dx + dy * dy) > rmax2)
							continue;

						x_new = x_old + dx;
						y_new = y_old + dy;
						if ( (x_new < (FIRST_XMIPP_INDEX(new_micrograph_xsize) + skip_side + 1))
								|| (x_new > (LAST_XMIPP_INDEX(new_micrograph_xsize) - skip_side - 1))
								|| (y_new < (FIRST_XMIPP_INDEX(new_micrograph_ysize) + skip_side + 1))
								|| (y_new > (LAST_XMIPP_INDEX(new_micrograph_ysize) - skip_side - 1)) )
							continue;

						// Push back all ccf pixels within this rmax
						RFLOAT ccf = A2D_ELEM(Mccf, y_new, x_new);
						if (A2D_ELEM(Mrec, y_new, x_new) == 0)
							ccf = minccf0;
						ccf_peak_big.ccf_pixel_list.push_back(ccfPixel(x_new, y_new, ccf));
					}
				}
				// Check ccf_peak.ccf_pixel_list.size() below!

				// Refresh
				ccf_peak_big.r = rmax;
				ccf_peak_big.fom_thres = threshold_value;
				if (ccf_peak_big.refresh() == false)
				{
					//std::cout << " x_old, y_old = " << x_old << ", " << y_old << std::endl;
					//REPORT_ERROR("autopicker.cpp::CFFPeaks(): BUG No ccf pixels found within the small circle!");
					break;
				}
				x_new = ROUND(ccf_peak_big.x);
				y_new = ROUND(ccf_peak_big.y);

				// Out of range
				if ( (x_new < (FIRST_XMIPP_INDEX(new_micrograph_xsize) + skip_side + 1))
						|| (x_new > (LAST_XMIPP_INDEX(new_micrograph_xsize) - skip_side - 1))
						|| (y_new < (FIRST_XMIPP_INDEX(new_micrograph_ysize) + skip_side + 1))
						|| (y_new > (LAST_XMIPP_INDEX(new_micrograph_ysize) - skip_side - 1)) )
					break;

				// Converge
				if ( (x_old == x_new) && (y_old == y_new) )
					break;

				x_old = x_new;
				y_old = y_new;

			} // iter++ ends

			// Peak finding is over if peak area does not expand
			if (ccf_peak_big.area_percentage < area_percentage_min)
				break;

		} // rmax++ ends

		// A peak is found
		if (ccf_peak_small.isValid())
		{
			for (int ii = 0; ii < ccf_peak_small.ccf_pixel_list.size(); ii++)
			{
				x_new = ROUND(ccf_peak_small.ccf_pixel_list[ii].x);
				y_new = ROUND(ccf_peak_small.ccf_pixel_list[ii].y);
				A2D_ELEM(Mrec, y_new, x_new) = 0;
			}
			// TODO: if r > ...? do not include this peak?
			ccf_peak_small.ref = iref;
			ccf_peak_small.fom_max = fom_max;
			ccf_peak_list.push_back(ccf_peak_small);
			//std::cout << ccf_peak_list.size() << ", "<< std::flush;
		}
	}// id-- ends
	// Sort the peaks from the weakest to the strongest
	std::sort(ccf_peak_list.begin(), ccf_peak_list.end());
#ifdef DEBUG_HELIX
	std::cout << " nr_peaks= " << ccf_peak_list.size() << std::endl;
#endif

	// Remove too close peaks (retain the stronger ones while remove the weaker)
	Mrec.clear();
	Mrec.resize(Mccf);
	Mrec.initConstant(-1);
	Mrec.setXmippOrigin();
	// Sort the peaks from the weakest to the strongest
	for (int new_id = 0; new_id < ccf_peak_list.size(); new_id++)
	{
		int x, y, peak_r, old_id;
		RFLOAT dist2;
		RFLOAT peak_r2 = ccf_peak_list[new_id].r * ccf_peak_list[new_id].r;
		if (ccf_peak_list[new_id].r > 0.)
			peak_r = CEIL(ccf_peak_list[new_id].r);
		else
			peak_r = (-1.);

		// Remove peaks with too small/big radii!
		if ( (peak_r <= 1) || (peak_r > (particle_diameter_pix / 2.)) )
		{
			ccf_peak_list[new_id].r = (-1.);
			continue;
		}
		for (int dx = -peak_r; dx <= peak_r; dx++)
		{
			for (int dy = -peak_r; dy <= peak_r; dy++)
			{
				dist2 = (RFLOAT)(dx * dx + dy * dy);
				if (dist2 > peak_r2)
					continue;

				x = dx + ROUND(ccf_peak_list[new_id].x);
				y = dy + ROUND(ccf_peak_list[new_id].y);

				// Out of range
				if ( (x < (FIRST_XMIPP_INDEX(new_micrograph_xsize) + skip_side + 1))
						|| (x > (LAST_XMIPP_INDEX(new_micrograph_xsize) - skip_side - 1))
						|| (y < (FIRST_XMIPP_INDEX(new_micrograph_ysize) + skip_side + 1))
						|| (y > (LAST_XMIPP_INDEX(new_micrograph_ysize) - skip_side - 1)) )
					continue;

				old_id = A2D_ELEM(Mrec, y, x);
				if (old_id >= 0)
					ccf_peak_list[old_id].r = (-1.);
				A2D_ELEM(Mrec, y, x) = new_id;
			}
		}
	}

	// Collect all valid peaks
	ccf_peak_list_aux.clear();
	for (int id = 0; id < ccf_peak_list.size(); id++)
	{
		if (ccf_peak_list[id].isValid())
			ccf_peak_list_aux.push_back(ccf_peak_list[id]);
	}
	ccf_peak_list.clear();
	ccf_peak_list = ccf_peak_list_aux;
	ccf_peak_list_aux.clear();
#ifdef DEBUG_HELIX
	std::cout << " nr_peaks_pruned= " << ccf_peak_list.size() << std::endl;
#endif

	// TODO: Remove all discrete peaks (one peak should have at least two neighbouring peaks within r=particle_radius)

	// Plot
	for (int ii = 0; ii < ccf_peak_list.size(); ii++)
	{
		for (int jj = 0; jj < ccf_peak_list[ii].ccf_pixel_list.size(); jj++)
		{
			int x, y;

			if (ccf_peak_list[ii].ccf_pixel_list[jj].fom < ccf_peak_list[ii].fom_thres)
				continue;

			x = ROUND(ccf_peak_list[ii].ccf_pixel_list[jj].x);
			y = ROUND(ccf_peak_list[ii].ccf_pixel_list[jj].y);
			A2D_ELEM(Mccfplot, y, x) = 1.;
		}
	}

	return;
}

void AutoPicker::extractHelicalTubes(
		std::vector<ccfPeak>& peak_list,
		std::vector<std::vector<ccfPeak> >& tube_coord_list,
		std::vector<RFLOAT>& tube_len_list,
		std::vector<std::vector<ccfPeak> >& tube_track_list,
		RFLOAT particle_diameter_pix,
		RFLOAT curvature_factor_max,
		RFLOAT interbox_distance_pix,
		RFLOAT tube_diameter_pix,
		float scale)
{
	std::vector<int> is_peak_on_other_tubes;
	std::vector<int> is_peak_on_this_tube;
	int tube_id;
	RFLOAT curvature_max;

	tube_coord_list.clear();
	tube_len_list.clear();
	tube_track_list.clear();

	//Rescaling
	particle_diameter_pix *= scale;
	interbox_distance_pix *= scale;
	tube_diameter_pix *= scale;

	if (particle_diameter_pix < 5. * scale)
		REPORT_ERROR("autopicker.cpp::extractHelicalTubes: Particle diameter should be larger than 5 pixels!");
	if ( (curvature_factor_max < 0.0001) || (curvature_factor_max > 1.0001) )
		REPORT_ERROR("autopicker.cpp::extractHelicalTubes: Factor of curvature should be 0~1!");
	if ( (interbox_distance_pix < 0.9999) || (interbox_distance_pix > particle_diameter_pix) )
		REPORT_ERROR("autopicker.cpp::extractHelicalTubes: Interbox distance should be > 1 pixel and < particle diameter!");
	if ( (tube_diameter_pix < 1.) || (tube_diameter_pix > particle_diameter_pix) )
		REPORT_ERROR("autopicker.cpp::extractHelicalTubes: Tube diameter should be > 1 pixel and < particle diameter!");
	if (peak_list.size() < 5)
		return;

	// Calculate the maximum curvature
	curvature_max = curvature_factor_max / (particle_diameter_pix / 2.);
	//curvature_max = (sqrt(1. / scale)) * curvature_factor_max / (particle_diameter_pix / 2.);

	// Sort the peaks from the weakest to the strongest
	std::sort(peak_list.begin(), peak_list.end());

	is_peak_on_other_tubes.resize(peak_list.size());
	is_peak_on_this_tube.resize(peak_list.size());
	for (int peak_id0 = 0; peak_id0 < is_peak_on_other_tubes.size(); peak_id0++)
		is_peak_on_other_tubes[peak_id0] = is_peak_on_this_tube[peak_id0] = -1;

	// Traverse peaks from the strongest to the weakest
	tube_id = 0;
	for (int peak_id0 = peak_list.size() - 1; peak_id0 >= 0; peak_id0--)
	{
		RFLOAT rmax2;
		std::vector<ccfPeak> selected_peaks;

		// Check whether this peak is included on other tubes
		if (is_peak_on_other_tubes[peak_id0] > 0)
			continue;

		// Probably a new tube
		tube_id++;
		is_peak_on_other_tubes[peak_id0] = tube_id;
		for (int peak_id1 = 0; peak_id1 < peak_list.size(); peak_id1++)
			is_peak_on_this_tube[peak_id1] = -1;
		is_peak_on_this_tube[peak_id0] = tube_id;

		// Gather all neighboring peaks around
		selected_peaks.clear(); // don't push itself in? No do not push itself!!!
		rmax2 = particle_diameter_pix * particle_diameter_pix / 4.;
		for (int peak_id1 = 0; peak_id1 < peak_list.size(); peak_id1++)
		{
			if (peak_id0 == peak_id1)
				continue;
			if (is_peak_on_other_tubes[peak_id1] > 0)
				continue;

			RFLOAT dx, dy, dist2;
			dx = peak_list[peak_id1].x - peak_list[peak_id0].x;
			dy = peak_list[peak_id1].y - peak_list[peak_id0].y;
			dist2 = dx * dx + dy * dy;
			if (dist2 < rmax2)
			{
				ccfPeak myPeak = peak_list[peak_id1];
				myPeak.dist = sqrt(dist2);
				if ( (fabs(dx) < 0.01) && (fabs(dy) < 0.01) )
					myPeak.psi = 0.;
				else
					myPeak.psi = RAD2DEG(atan2(dy, dx));
				selected_peaks.push_back(myPeak);
			}
		}

		// Sep29,2015 ????????????
		// If less than 3 neighboring peaks are found, this is not a peak along a helical tube!
		if (selected_peaks.size() <= 2)
			continue;

		// This peak has >=2 neighboring peaks! Try to find an orientation!
		RFLOAT local_psi, local_dev, best_local_psi, best_local_dev, dev0, dev1, dev_weights;
		RFLOAT local_psi_sampling = 0.1;
		std::vector<ccfPeak> selected_peaks_dir1, selected_peaks_dir2, helical_track_dir1, helical_track_dir2, helical_track, helical_segments;
		RFLOAT psi_dir1, psi_dir2, len_dir1, len_dir2;

		selected_peaks_dir1.clear();
		selected_peaks_dir2.clear();

		// Find the averaged psi
		best_local_psi = -1.;
		best_local_dev = (1e30);
		// Traverse every possible value of local_psi and calculate the dev
		for (local_psi = 0.; local_psi < 180.; local_psi += local_psi_sampling)
		{
			local_dev = 0.;
			dev_weights = 0.;
			for (int peak_id1 = 0; peak_id1 < selected_peaks.size(); peak_id1++)
			{
				dev0 = ABS(selected_peaks[peak_id1].psi - local_psi);
				if (dev0 > 180.)
					dev0 = ABS(dev0 - 360.);
				if (dev0 > 90.)
					dev0 = ABS(dev0 - 180.);

				RFLOAT pixel_count = (RFLOAT)(selected_peaks[peak_id1].nr_peak_pixel);
				if (pixel_count < 1.)
					pixel_count = 1.;
				local_dev += dev0 * pixel_count;
				dev_weights += pixel_count;
			}
			local_dev /= dev_weights;

			// Refresh if a better local psi is found
			if (local_dev < best_local_dev)
			{
				best_local_psi = local_psi;
				best_local_dev = local_dev;
			}
		}
		// Sort all peaks into dir1, dir2 and others
		psi_dir1 = psi_dir2 = 0.;
		for (int peak_id1 = 0; peak_id1 < selected_peaks.size(); peak_id1++)
		{
			dev0 = ABS(selected_peaks[peak_id1].psi - best_local_psi);
			dev1 = dev0;
			if (dev1 > 180.)
				dev1 = ABS(dev1 - 360.);
			if (dev1 > 90.)
				dev1 = ABS(dev1 - 180.);
			RFLOAT curvature1 = DEG2RAD(dev1) / selected_peaks[peak_id1].dist;

			// Cannot fall into the estimated direction
			if (curvature1 > curvature_max)
				continue;

			// Psi direction or the opposite direction
			if (fabs(dev1 - dev0) < 0.1)
			{
				selected_peaks_dir2.push_back(selected_peaks[peak_id1]);
				psi_dir2 += selected_peaks[peak_id1].psi;
			}
			else
			{
				selected_peaks_dir1.push_back(selected_peaks[peak_id1]);
				psi_dir1 += selected_peaks[peak_id1].psi;
			}
		}

		RFLOAT xc, yc, xc_new, yc_new, xc_old, yc_old, dist_max, nr_psi_within_range;

		//std::cout << " nr Dir1 peaks= " << selected_peaks_dir1.size() << std::endl;
		// Dir1
		if (selected_peaks_dir1.size() >= 1)
		{
			// Init
			psi_dir1 /= selected_peaks_dir1.size();
			dist_max = -1.;
			for (int peak_id1 = 0; peak_id1 < selected_peaks_dir1.size(); peak_id1++)
			{
				if (selected_peaks_dir1[peak_id1].dist > dist_max)
					dist_max = selected_peaks_dir1[peak_id1].dist;
			}
			len_dir1 = 0.;
			xc_old = peak_list[peak_id0].x;
			yc_old = peak_list[peak_id0].y;
			helical_track_dir1.clear();

			while(1)
			{
				// A new center along helical track dir1 is found, record it
				xc_new = xc_old + cos(DEG2RAD(psi_dir1)) * dist_max;
				yc_new = yc_old + sin(DEG2RAD(psi_dir1)) * dist_max;
				len_dir1 += dist_max;

				ccfPeak myPeak;
				myPeak.x = xc_new;
				myPeak.y = yc_new;
				myPeak.psi = psi_dir1;
				helical_track_dir1.push_back(myPeak);
				//std::cout << " Dir1 new center: x, y, psi= " << xc << ", " << yc << ", " << psi_dir1 << std::endl;
				// TODO: other parameters to add?

				// TODO: mark peaks along helical tracks
				xc = (xc_old + xc_new) / 2.;
				yc = (yc_old + yc_new) / 2.;
				rmax2 = ((dist_max + tube_diameter_pix) / 2.) * ((dist_max + tube_diameter_pix) / 2.);
				bool is_new_peak_found = false;
				bool is_combined_with_another_tube = true;
				for (int peak_id1 = 0; peak_id1 < peak_list.size(); peak_id1++)
				{
					RFLOAT dx, dy, dist, dist2, dpsi, h, r;
					dx = peak_list[peak_id1].x - xc;
					dy = peak_list[peak_id1].y - yc;
					dist2 = dx * dx + dy * dy;

					if (dist2 > rmax2)
						continue;

					if ( (fabs(dx) < 0.01) && (fabs(dy) < 0.01) ) // atan2(0,0)
						dpsi = 0.;
					else
						dpsi = RAD2DEG(atan2(dy, dx)) - psi_dir1;
					dist = sqrt(dist2);
					h = dist * fabs(cos(DEG2RAD(dpsi)));
					r = dist * fabs(sin(DEG2RAD(dpsi)));

					if ( (h < ((dist_max + tube_diameter_pix) / 2.)) && (r < (tube_diameter_pix / 2.)) )
					{
						if (is_peak_on_this_tube[peak_id1] < 0)
						{
							is_new_peak_found = true;
							is_peak_on_this_tube[peak_id1] = tube_id;
							if (is_peak_on_other_tubes[peak_id1] < 0)
							{
								is_combined_with_another_tube = false;
								is_peak_on_other_tubes[peak_id1] = tube_id;
							}
						}
					}
				}
				if ( (is_new_peak_found == false) || (is_combined_with_another_tube == true) )
				{
					// TODO: delete the end of this track list or not?
					//helical_track_dir1.pop_back();
					break;
				}

				// TODO: try to find another new center if possible
				xc_old = xc_new;
				yc_old = yc_new;
				rmax2 = particle_diameter_pix * particle_diameter_pix / 4.;
				selected_peaks_dir1.clear();
				for (int peak_id1 = 0; peak_id1 < peak_list.size(); peak_id1++)
				{
					if (is_peak_on_this_tube[peak_id1] > 0)
						continue;

					RFLOAT dx, dy, dist, dist2, dpsi, h, r;
					dx = peak_list[peak_id1].x - xc_old;
					dy = peak_list[peak_id1].y - yc_old;
					dist2 = dx * dx + dy * dy;
					if (dist2 < rmax2)
					{
						myPeak = peak_list[peak_id1];
						myPeak.dist = sqrt(dist2);
						if ( (fabs(dx) < 0.01) && (fabs(dy) < 0.01) ) // atan2(0,0)
							myPeak.psi = 0.;
						else
							myPeak.psi = RAD2DEG(atan2(dy, dx));
						selected_peaks_dir1.push_back(myPeak);
					}
				}

				dist_max = -1.;
				RFLOAT psi_sum = 0.;
				RFLOAT psi_weights = 0.;
				nr_psi_within_range = 0.;
				int id_peak_dist_max;
				for (int peak_id1 = 0; peak_id1 < selected_peaks_dir1.size(); peak_id1++)
				{
					//std::cout << "  Peak id " << selected_peaks_dir1[ii].id << " x, y, r, psi, psidir1= " << selected_peaks_dir1[ii].x << ", " << selected_peaks_dir1[ii].y
					//		<< ", " << selected_peaks_dir1[ii].r << ", " << selected_peaks_dir1[ii].psi << ", " << psi_dir1 << std::endl;

					RFLOAT curvature = DEG2RAD(ABS(selected_peaks_dir1[peak_id1].psi - psi_dir1)) / selected_peaks_dir1[peak_id1].dist;
					if (curvature < curvature_max)
					{
						nr_psi_within_range += 1.;

						RFLOAT pixel_count = (RFLOAT)(selected_peaks_dir1[peak_id1].nr_peak_pixel);
						if (pixel_count < 1.)
							pixel_count = 1.;
						psi_sum += selected_peaks_dir1[peak_id1].psi * pixel_count;
						psi_weights += pixel_count;

						if (selected_peaks_dir1[peak_id1].dist > dist_max)
						{
							dist_max = selected_peaks_dir1[peak_id1].dist;
							id_peak_dist_max = peak_id1;
						}
					}
				}

				// If no peaks are found in this round, the helical track stops, exit
				if (nr_psi_within_range < 0.5)
					break;
				psi_dir1 = psi_sum / psi_weights;
			}
		}

		//std::cout << " nr Dir2 peaks= " << selected_peaks_dir2.size() << std::endl;
		// Dir2
		// ================================================================================================
		if (selected_peaks_dir2.size() >= 1)
		{
			// Init
			psi_dir2 /= selected_peaks_dir2.size();
			dist_max = -1.;
			for (int peak_id1 = 0; peak_id1 < selected_peaks_dir2.size(); peak_id1++)
			{
				if (selected_peaks_dir2[peak_id1].dist > dist_max)
					dist_max = selected_peaks_dir2[peak_id1].dist;
			}
			len_dir2 = 0.;
			xc_old = peak_list[peak_id0].x;
			yc_old = peak_list[peak_id0].y;
			helical_track_dir2.clear();

			while(1)
			{
				// A new center along helical track dir1 is found, record it
				xc_new = xc_old + cos(DEG2RAD(psi_dir2)) * dist_max;
				yc_new = yc_old + sin(DEG2RAD(psi_dir2)) * dist_max;
				len_dir2 += dist_max;

				ccfPeak myPeak;
				myPeak.x = xc_new;
				myPeak.y = yc_new;
				myPeak.psi = psi_dir2;
				helical_track_dir2.push_back(myPeak);
				//std::cout << " Dir1 new center: x, y, psi= " << xc << ", " << yc << ", " << psi_dir1 << std::endl;
				// TODO: other parameters to add?

				// TODO: mark peaks along helical tracks
				xc = (xc_old + xc_new) / 2.;
				yc = (yc_old + yc_new) / 2.;
				rmax2 = ((dist_max + tube_diameter_pix) / 2.) * ((dist_max + tube_diameter_pix) / 2.);
				bool is_new_peak_found = false;
				bool is_combined_with_another_tube = true;
				for (int peak_id1 = 0; peak_id1 < peak_list.size(); peak_id1++)
				{
					RFLOAT dx, dy, dist, dist2, dpsi, h, r;
					dx = peak_list[peak_id1].x - xc;
					dy = peak_list[peak_id1].y - yc;
					dist2 = dx * dx + dy * dy;

					if (dist2 > rmax2)
						continue;

					if ( (fabs(dx) < 0.01) && (fabs(dy) < 0.01) ) // atan2(0,0)
						dpsi = 0.;
					else
						dpsi = RAD2DEG(atan2(dy, dx)) - psi_dir2;
					dist = sqrt(dist2);
					h = dist * fabs(cos(DEG2RAD(dpsi)));
					r = dist * fabs(sin(DEG2RAD(dpsi)));

					if ( (h < ((dist_max + tube_diameter_pix) / 2.)) && (r < (tube_diameter_pix / 2.)) )
					{
						if (is_peak_on_this_tube[peak_id1] < 0)
						{
							is_new_peak_found = true;
							is_peak_on_this_tube[peak_id1] = tube_id;
							if (is_peak_on_other_tubes[peak_id1] < 0)
							{
								is_combined_with_another_tube = false;
								is_peak_on_other_tubes[peak_id1] = tube_id;
							}
						}
					}
				}
				if ( (is_new_peak_found == false) || (is_combined_with_another_tube == true) )
				{
					// TODO: delete the end of this track list or not?
					break;
				}

				// TODO: try to find another new center if possible
				xc_old = xc_new;
				yc_old = yc_new;
				rmax2 = particle_diameter_pix * particle_diameter_pix / 4.;
				selected_peaks_dir2.clear();
				for (int peak_id1 = 0; peak_id1 < peak_list.size(); peak_id1++)
				{
					if (is_peak_on_this_tube[peak_id1] > 0)
						continue;

					RFLOAT dx, dy, dist, dist2, dpsi, h, r;
					dx = peak_list[peak_id1].x - xc_old;
					dy = peak_list[peak_id1].y - yc_old;
					dist2 = dx * dx + dy * dy;
					if (dist2 < rmax2)
					{
						myPeak = peak_list[peak_id1];
						myPeak.dist = sqrt(dist2);
						if ( (fabs(dx) < 0.01) && (fabs(dy) < 0.01) ) // atan2(0,0)
							myPeak.psi = 0.;
						else
							myPeak.psi = RAD2DEG(atan2(dy, dx));
						selected_peaks_dir2.push_back(myPeak);
					}
				}

				dist_max = -1.;
				RFLOAT psi_sum = 0.;
				RFLOAT psi_weights = 0.;
				nr_psi_within_range = 0.;
				int id_peak_dist_max;
				for (int peak_id1 = 0; peak_id1 < selected_peaks_dir2.size(); peak_id1++)
				{
					//std::cout << "  Peak id " << selected_peaks_dir2[ii].id << " x, y, r, psi, psidir2= " << selected_peaks_dir2[ii].x << ", " << selected_peaks_dir2[ii].y
					//		<< ", " << selected_peaks_dir2[ii].r << ", " << selected_peaks_dir2[ii].psi << ", " << psi_dir2 << std::endl;

					RFLOAT curvature = DEG2RAD(ABS(selected_peaks_dir2[peak_id1].psi - psi_dir2)) / selected_peaks_dir2[peak_id1].dist;
					if (curvature < curvature_max)
					{
						nr_psi_within_range += 1.;

						RFLOAT pixel_count = (RFLOAT)(selected_peaks_dir2[peak_id1].nr_peak_pixel);
						if (pixel_count < 1.)
							pixel_count = 1.;
						psi_sum += selected_peaks_dir2[peak_id1].psi * pixel_count;
						psi_weights += pixel_count;

						if (selected_peaks_dir2[peak_id1].dist > dist_max)
						{
							dist_max = selected_peaks_dir2[peak_id1].dist;
							id_peak_dist_max = peak_id1;
						}
					}
				}

				// If no peaks are found in this round, the helical track stops, exit
				if (nr_psi_within_range < 0.5)
					break;
				psi_dir2 = psi_sum / psi_weights;
			}
		}


		// Get a full track
		helical_track.clear();
		for (int ii = helical_track_dir2.size() - 1; ii >= 0; ii--)
			helical_track.push_back(helical_track_dir2[ii]);
		helical_track.push_back(peak_list[peak_id0]);
		for (int ii = 0; ii < helical_track_dir1.size(); ii++)
			helical_track.push_back(helical_track_dir1[ii]);

		// TODO: check below !!!
		if ( (helical_track.size() < 3)
				|| ((len_dir1 + len_dir2) < particle_diameter_pix)
				|| ((len_dir1 + len_dir2) < interbox_distance_pix) )
		{
			helical_track.clear();
		}
		else
		{
			ccfPeak newSegment;
			RFLOAT dist_left, len_total;

			helical_segments.clear();

			// Get the first segment
			newSegment.x = helical_track[0].x;
			newSegment.y = helical_track[0].y;
			newSegment.psi = RAD2DEG(atan2(helical_track[1].y - helical_track[0].y, helical_track[1].x - helical_track[0].x));
			newSegment.ref = helical_track[0].ref;
			helical_segments.push_back(newSegment);

			// Get segments along the track
			dist_left = 0.;
			for (int inext = 1; inext < helical_track.size(); inext++)
			{
				RFLOAT x0, y0, dx, dy, dist, dist_total, psi, nr_segments_float;
				int nr_segments_int;

				x0 = helical_track[inext - 1].x;
				y0 = helical_track[inext - 1].y;
				dx = helical_track[inext].x - helical_track[inext - 1].x;
				dy = helical_track[inext].y - helical_track[inext - 1].y;
				psi = RAD2DEG(atan2(dy, dx));
				dist_total = sqrt(dx * dx + dy * dy);

				nr_segments_float = (dist_left + dist_total) / interbox_distance_pix;
				nr_segments_int = FLOOR(nr_segments_float);
				if (nr_segments_int >= 1)
				{
					for (int iseg = 1; iseg <= nr_segments_int; iseg++)
					{
						dist = (RFLOAT)(iseg) * interbox_distance_pix - dist_left;
						dx = cos(DEG2RAD(psi)) * dist;
						dy = sin(DEG2RAD(psi)) * dist;

						newSegment.x = x0 + dx;
						newSegment.y = y0 + dy;
						newSegment.psi = psi;
						if ( (iseg * 2) < nr_segments_int)
							newSegment.ref = helical_track[inext - 1].ref;
						else
							newSegment.ref = helical_track[inext].ref;
						helical_segments.push_back(newSegment);
					}
				}

				dist_left = (dist_left + dist_total) - ((RFLOAT)(nr_segments_int) * interbox_distance_pix);
			}

			// Get the last segment and mark it as invalid (different from what I did for the first segment)
			int last_id = helical_track.size();
			last_id -= 1;
			newSegment.x = helical_track[last_id].x;
			newSegment.y = helical_track[last_id].y;
			newSegment.psi = (1e30);
			newSegment.ref = helical_track[last_id].ref;
			helical_segments.push_back(newSegment);

			len_total = len_dir1 + len_dir2;
			tube_coord_list.push_back(helical_segments);
			tube_len_list.push_back(len_total);
			tube_track_list.push_back(helical_track);

			// DEBUG
#ifdef DEBUG_HELIX
			for (int ii = 0; ii < helical_track.size(); ii++)
				std::cout << "Track point x, y, psi= " << helical_track[ii].x << ", " << helical_track[ii].y << ", " << helical_track[ii].psi << std::endl;
			std::cout << " Track length= " << (len_dir1 + len_dir2) << std::endl;
#endif
		}
	}

	return;
}

void AutoPicker::exportHelicalTubes(
		const MultidimArray<RFLOAT>& Mccf,
		MultidimArray<RFLOAT>& Mccfplot,
		const MultidimArray<int>& Mclass,
		std::vector<std::vector<ccfPeak> >& tube_coord_list,
		std::vector<std::vector<ccfPeak> >& tube_track_list,
		std::vector<RFLOAT>& tube_len_list,
		FileName& fn_mic_in,
		FileName& fn_star_out,
		RFLOAT particle_diameter_pix,
		RFLOAT tube_length_min_pix,
		int skip_side, float scale)
{
	// Rescale particle_diameter_pix, tube_length_min_pix, skip_side
	tube_length_min_pix *= scale;
	particle_diameter_pix *= scale;
	skip_side = (int)((float)skip_side*scale);

	if ( (tube_coord_list.size() != tube_track_list.size()) || (tube_track_list.size() != tube_len_list.size()) )
		REPORT_ERROR("autopicker.cpp::exportHelicalTubes: BUG tube_coord_list.size() != tube_track_list.size() != tube_len_list.size()");
	if ( (STARTINGY(Mccf) != FIRST_XMIPP_INDEX(YSIZE(Mccf))) || (STARTINGX(Mccf) != FIRST_XMIPP_INDEX(XSIZE(Mccf))) )
		REPORT_ERROR("autopicker.cpp::exportHelicalTubes: The origin of input 3D MultidimArray is not at the center (use v.setXmippOrigin() before calling this function)!");
	if (particle_diameter_pix < 5.) // TODO: 5?
		REPORT_ERROR("autopicker.cpp::exportHelicalTubes: Particle diameter should be larger than 5 pixels!");

	// Mark tracks on Mccfplot
	Mccfplot.setXmippOrigin();
	for (int itrack = 0; itrack < tube_track_list.size(); itrack++)
	{
		for (int icoord = 1; icoord < tube_track_list[itrack].size(); icoord++)
		{
			RFLOAT x0, y0, x1, y1, dx, dy, psi_rad, dist_total;
			int x_int, y_int;

			x0 = tube_track_list[itrack][icoord - 1].x;
			y0 = tube_track_list[itrack][icoord - 1].y;
			x1 = tube_track_list[itrack][icoord].x;
			y1 = tube_track_list[itrack][icoord].y;
			dx = x1 - x0;
			dy = y1 - y0;
			if ( (fabs(dx) < 0.1) && (fabs(dy) < 0.1) )
				psi_rad = 0.;
			psi_rad = atan2(dy, dx);

			dist_total = sqrt(dx * dx + dy * dy);
			if (dist_total < 2.)
				continue;

			for (RFLOAT fdist = 1.; fdist < dist_total; fdist += 1.)
			{
				dx = cos(psi_rad) * fdist;
				dy = sin(psi_rad) * fdist;
				x1 = x0 + dx;
				y1 = y0 + dy;
				x_int = ROUND(x1);
				y_int = ROUND(y1);

				if ( (x_int < (FIRST_XMIPP_INDEX(micrograph_xsize) + 1))
						|| (x_int > (LAST_XMIPP_INDEX(micrograph_xsize) - 1))
						|| (y_int < (FIRST_XMIPP_INDEX(micrograph_ysize) + 1))
						|| (y_int > (LAST_XMIPP_INDEX(micrograph_ysize) - 1)) )
					continue;

				A2D_ELEM(Mccfplot, y_int, x_int) = 1.;
			}
		}
	}

	// Detect crossovers
	RFLOAT dist2_min = particle_diameter_pix * particle_diameter_pix / 4.;
	for (int itube1 = 0; (itube1 + 1) < tube_coord_list.size(); itube1++)
	{
		for (int icoord1 = 0; icoord1 < tube_coord_list[itube1].size(); icoord1++)
		{
			// Coord1 selected
			for (int itube2 = (itube1 + 1); itube2 < tube_coord_list.size(); itube2++)
			{
				for (int icoord2 = 0; icoord2 < tube_coord_list[itube2].size(); icoord2++)
				{
					// Coord2 selected
					RFLOAT x1, y1, x2, y2, dist2;
					x1 = tube_coord_list[itube1][icoord1].x;
					y1 = tube_coord_list[itube1][icoord1].y;
					x2 = tube_coord_list[itube2][icoord2].x;
					y2 = tube_coord_list[itube2][icoord2].y;
					dist2 = (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1);

					// If this point is around the crossover
					if (dist2 < dist2_min)
						tube_coord_list[itube1][icoord1].psi = tube_coord_list[itube2][icoord2].psi = (1e30);
				}
			}
		}
	}

	// Cancel segments close to the ends of tubes
	/*
	for (int itube = 0; itube < tube_coord_list.size(); itube++)
	{
		if (tube_track_list[itube].size() < 2)
			continue;

		RFLOAT x_start, y_start, x_end, y_end, particle_radius_pix2;
		int last_id;

		last_id = tube_track_list[itube].size();
		last_id -= 1;

		x_start = tube_track_list[itube][0].x;
		y_start = tube_track_list[itube][0].y;
		x_end = tube_track_list[itube][last_id].x;
		y_end = tube_track_list[itube][last_id].y;
		particle_radius_pix2 = particle_diameter_pix * particle_diameter_pix / 4.;

		for (int icoord = 0; icoord < tube_coord_list[itube].size(); icoord++)
		{
			if (fabs(tube_coord_list[itube][icoord].psi) > 360.)
				continue;

			RFLOAT x, y, dx1, dy1, dx2, dy2, dist21, dist22;

			x = tube_coord_list[itube][icoord].x;
			y = tube_coord_list[itube][icoord].y;
			dx1 = x - x_start;
			dy1 = y - y_start;
			dx2 = x - x_end;
			dy2 = y - y_end;
			dist21 = dx1 * dx1 + dy1 * dy1;
			dist22 = dx2 * dx2 + dy2 * dy2;

			if ( (dist21 < particle_radius_pix2) || (dist22 < particle_radius_pix2) )
				tube_coord_list[itube][icoord].psi = (1e30);
		}
	}
	*/

	// Write out a STAR file with the coordinates
	FileName fn_tmp;
	MetaDataTable MDout;
	int helical_tube_id;
	RFLOAT helical_tube_len;

	// Only output STAR header if there are no tubes...
	MDout.clear();
	MDout.addLabel(EMDL_IMAGE_COORD_X);
	MDout.addLabel(EMDL_IMAGE_COORD_Y);
	MDout.addLabel(EMDL_PARTICLE_CLASS);
	MDout.addLabel(EMDL_PARTICLE_AUTOPICK_FOM);
	MDout.addLabel(EMDL_PARTICLE_HELICAL_TUBE_ID);
	MDout.addLabel(EMDL_ORIENT_TILT_PRIOR);
	MDout.addLabel(EMDL_ORIENT_PSI_PRIOR);
	MDout.addLabel(EMDL_PARTICLE_HELICAL_TRACK_LENGTH_ANGSTROM);
	MDout.addLabel(EMDL_ORIENT_PSI_PRIOR_FLIP_RATIO);
	MDout.addLabel(EMDL_ORIENT_ROT_PRIOR_FLIP_RATIO);  //KThurber

	helical_tube_id = 0;
	for (int itube = 0; itube < tube_coord_list.size(); itube++)
	{
		if (tube_length_min_pix > particle_diameter_pix)
		{
			if (tube_len_list[itube] < tube_length_min_pix)
				continue;
		}
		helical_tube_id++;
		helical_tube_len = 0.;
		for (int icoord = 0; icoord < tube_coord_list[itube].size(); icoord++)
		{
			int x_int, y_int, iref;
			RFLOAT fom;

			if (icoord > 0)
			{
				RFLOAT dx = ((RFLOAT)(tube_coord_list[itube][icoord].x)) - ((RFLOAT)(tube_coord_list[itube][icoord - 1].x));
				RFLOAT dy = ((RFLOAT)(tube_coord_list[itube][icoord].y)) - ((RFLOAT)(tube_coord_list[itube][icoord - 1].y));
				helical_tube_len += sqrt(dx * dx + dy * dy);
			}

			// Invalid psi (crossover)
			if (fabs(tube_coord_list[itube][icoord].psi) > 360.)
				continue;

			x_int = ROUND(tube_coord_list[itube][icoord].x);
			y_int = ROUND(tube_coord_list[itube][icoord].y);

			// Out of range
			if ( (x_int < (FIRST_XMIPP_INDEX(micrograph_xsize) + skip_side + 1))
					|| (x_int > (LAST_XMIPP_INDEX(micrograph_xsize) - skip_side - 1))
					|| (y_int < (FIRST_XMIPP_INDEX(micrograph_ysize) + skip_side + 1))
					|| (y_int > (LAST_XMIPP_INDEX(micrograph_ysize) - skip_side - 1)) )
				continue;

			iref = A2D_ELEM(Mclass, y_int, x_int);
			fom = A2D_ELEM(Mccf, y_int, x_int);

			MDout.addObject();
			RFLOAT xval = (tube_coord_list[itube][icoord].x / scale) - (RFLOAT)(FIRST_XMIPP_INDEX(micrograph_xsize));
			RFLOAT yval = (tube_coord_list[itube][icoord].y / scale) - (RFLOAT)(FIRST_XMIPP_INDEX(micrograph_ysize));
			MDout.setValue(EMDL_IMAGE_COORD_X, xval);
			MDout.setValue(EMDL_IMAGE_COORD_Y, yval);
			MDout.setValue(EMDL_PARTICLE_CLASS, iref + 1); // start counting at 1
			MDout.setValue(EMDL_PARTICLE_AUTOPICK_FOM, fom);
			MDout.setValue(EMDL_PARTICLE_HELICAL_TUBE_ID, helical_tube_id);
			MDout.setValue(EMDL_ORIENT_TILT_PRIOR, 90.);
			MDout.setValue(EMDL_ORIENT_PSI_PRIOR, (-1.) * (tube_coord_list[itube][icoord].psi)); // Beware! Multiplied by -1!
			MDout.setValue(EMDL_PARTICLE_HELICAL_TRACK_LENGTH_ANGSTROM, angpix * helical_tube_len);
			MDout.setValue(EMDL_ORIENT_PSI_PRIOR_FLIP_RATIO, BIMODAL_PSI_PRIOR_FLIP_RATIO);
			MDout.setValue(EMDL_ORIENT_ROT_PRIOR_FLIP_RATIO, BIMODAL_PSI_PRIOR_FLIP_RATIO);	// KThurber
		}
	}

	fn_tmp = getOutputRootName(fn_mic_in) + "_" + fn_star_out + ".star";
	MDout.write(fn_tmp);

	return;
}

MetaDataTable AutoPicker::getMDtrainFromParticleStar(MetaDataTable &MDparts, ObservationModel &obsModelParts)
{
	// Sort input particle star file on micrographname, so that searching can be linear instead of quadratic
	MDparts.newSort(EMDL_MICROGRAPH_NAME);

	MetaDataTable MDresult;
	FileName fn_last_mic = "", fn_olddir = "";
	std::vector<FileName> fn_mics;

	// First, get list of all unique micrograph names
	FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDparts)
	{
		FileName fn_mic;
		MDparts.getValue(EMDL_MICROGRAPH_NAME, fn_mic);
		if (fn_mic != fn_last_mic)
		{
			fn_last_mic = fn_mic;
			fn_mics.push_back(fn_mic);
		}
	}

	// Second, make a particle STAR file for each micrograph name
	long int my_start_object = MDparts.firstObject();
	for (int imic = 0; imic < fn_mics.size(); imic++)
	{
		MetaDataTable MDcoords;
		for (long current_object = my_start_object;
				current_object < MDparts.numberOfObjects() && current_object >= 0;
				current_object = MDparts.nextObject())
		{
			FileName fn_mic;
			MDparts.getValue(EMDL_MICROGRAPH_NAME, fn_mic);
			if (fn_mic == fn_mics[imic])
			{
				MDcoords.addObject();
				RFLOAT xcoord, ycoord, xoff, yoff, fom, psi;
				int classnr;
				MDparts.getValue(EMDL_IMAGE_COORD_X, xcoord);
				MDparts.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xoff);
				xcoord -= ROUND(xoff/angpix);
				MDcoords.setValue(EMDL_IMAGE_COORD_X, xcoord);
				MDparts.getValue(EMDL_IMAGE_COORD_Y, ycoord);
				MDparts.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, yoff);
				ycoord -= ROUND(yoff/angpix);
				MDcoords.setValue(EMDL_IMAGE_COORD_Y, ycoord);
				if (MDparts.containsLabel(EMDL_ORIENT_PSI))
				{
					MDparts.getValue(EMDL_ORIENT_PSI, psi);
					MDcoords.setValue(EMDL_ORIENT_PSI, psi);
				}
				if (MDparts.containsLabel(EMDL_PARTICLE_CLASS))
				{
					MDparts.getValue(EMDL_PARTICLE_CLASS, classnr);
					MDcoords.setValue(EMDL_PARTICLE_CLASS, classnr);
				}
				if (MDparts.containsLabel(EMDL_PARTICLE_AUTOPICK_FOM))
				{
					MDparts.getValue(EMDL_PARTICLE_AUTOPICK_FOM, fom);
					MDcoords.setValue(EMDL_PARTICLE_AUTOPICK_FOM, fom);
				}
			}
			else
			{
				break; // We can break now, as MDparts is sorted on EMDL_MICROGRAPH_NAME
			}
			my_start_object = current_object;
		}

		// Write the output coordinate file
		FileName fn_coords;
		FileName fn_pre, fn_jobnr, fn_post;
		decomposePipelineFileName(fn_mics[imic], fn_pre, fn_jobnr, fn_post);
		fn_coords = fn_odir + fn_post.withoutExtension() + "_train.star";
		FileName fn_dir = fn_coords.beforeLastOf("/");
		if (fn_dir != fn_olddir)
		{
			// Make a Particles directory
			mktree(fn_dir);
			fn_olddir = fn_dir;
		}
		MDcoords.write(fn_coords);

		// And fill the MDtrain table
		MDresult.addObject();
		MDresult.setValue(EMDL_MICROGRAPH_NAME, fn_mics[imic]);
		MDresult.setValue(EMDL_MICROGRAPH_COORDINATES, fn_coords);
	}

	FileName fn_train = fn_odir + "input_training_coords.star";
	MDresult.setName("coordinate_files");
	MDresult.write(fn_train);
	std::cout << " + Written out list of input training coordinates: " << fn_train << std::endl;

	return MDresult;
}

MetaDataTable AutoPicker::readTopazCoordinates(FileName fn_coord,  int _topaz_downscale)
{
	std::ifstream fin;
	std::string line;
	std::vector<std::string> words;
	fin.open(fn_coord.c_str(), std::ios_base::in);
	if (fin.fail())
		REPORT_ERROR("AutoPicker::readTopazCoordinate ERROR: Cannot open input file " + fn_coord);

	// First line is the header
	getline(fin, line, '\n');
	tokenize(line, words);
	int nr_cols = words.size();
	if (nr_cols < 3) REPORT_ERROR("AutoPicker::readTopazCoordinate ERROR: topaz .txt file with less than 3 columns: " + fn_coord);

	int xcol=-1, ycol=-1, scol=-1;
	for (int i = 0; i < nr_cols; i++)
	{
		if (words[i].find("x_coord") < words[i].length() ) xcol = i;
		else if (words[i].find("y_coord") < words[i].length() ) ycol = i;
		else if (words[i].find("score") < words[i].length() ) scol = i;
	}
	if (xcol <0 || ycol < 0 || scol < 0) REPORT_ERROR("AutoPicker::readTopazCoordinate ERROR: topaz .txt file has unexpected header: " + fn_coord);

	// Rest of the lines are coordinates
	MetaDataTable MDcoord;
	while (getline(fin, line, '\n'))
	{

		// Read in new coordinate line
		if (line.size() < 2) // End of file
			break;
		words.clear();
		tokenize(line, words);

		RFLOAT xcoord, ycoord, score;
		xcoord = _topaz_downscale * textToFloat(words[xcol]);
		ycoord = _topaz_downscale * textToFloat(words[ycol]);
		score  = textToFloat(words[scol]);

		MDcoord.addObject();
		MDcoord.setValue(EMDL_IMAGE_COORD_X, xcoord);
		MDcoord.setValue(EMDL_IMAGE_COORD_Y, ycoord);
		MDcoord.setValue(EMDL_PARTICLE_AUTOPICK_FOM, score);
		MDcoord.setValue(EMDL_PARTICLE_CLASS, 0); // Dummy values to avoid problems in JoinStar
		MDcoord.setValue(EMDL_ORIENT_PSI, 0.0);

	}

	return MDcoord;
}
void AutoPicker::preprocessMicrographTopazToBuffer(
		const FileName &fn_in,
		int bin_factor,
		std::vector<float> &out_buf,
		int &out_nx,
		int &out_ny)
{
	Image<float> Iwork;
	Iwork.read(fn_in);

	const int nx = XSIZE(Iwork()), ny = YSIZE(Iwork());
	const int new_nx = nx / bin_factor, new_ny = ny / bin_factor;

	MultidimArray<fComplex> Fref(ny, nx / 2 + 1), Fbinned(new_ny, new_nx / 2 + 1);
	NewFFT::FloatPlan plan_fwd = TopazFloatPlanCache::instance().get(nx, ny);
	NewFFT::FloatPlan plan_inv = TopazFloatPlanCache::instance().get(new_nx, new_ny);

	NewFFT::FourierTransform(Iwork(), Fref, plan_fwd, NewFFT::FwdOnly);

	cropInFourierSpace(Fref, Fbinned);

	Iwork().reshape(new_ny, new_nx);
	// Fbinned is disposable -> preserveInput = false avoids full complex array copy
	NewFFT::inverseFourierTransform(Fbinned, Iwork(), plan_inv, NewFFT::FwdOnly, false);

	// Calculate avg and stddev (exact match with stock two-pass float statistics)
	float avg = 0.0f, stddev = 0.0f;
	const long int npix = NZYXSIZE(Iwork());
	float *data = MULTIDIM_ARRAY(Iwork());
	for (long int n = 0; n < npix; n++)
		avg += data[n];
	avg /= (float)npix;

	for (long int n = 0; n < npix; n++)
	{
		float d = data[n] - avg;
		stddev += d * d;
	}
	stddev = sqrtf(stddev / (float)npix);

	if (stddev < 1e-10f)
	{
		std::cerr << " WARNING! Stddev of image " << fn_in << " is zero after downscaling! Skipping normalisation..." << std::endl;
	}
	else
	{
		for (long int n = 0; n < npix; n++)
			data[n] = (data[n] - avg) / stddev;
	}

	out_nx = new_nx;
	out_ny = new_ny;
	out_buf.assign(data, data + npix);
}

void AutoPicker::preprocessMicrographTopaz(FileName fn_in, FileName fn_out, int bin_factor)
{
	std::vector<float> buf;
	int new_nx = 0, new_ny = 0;
	preprocessMicrographTopazToBuffer(fn_in, bin_factor, buf, new_nx, new_ny);

	Image<float> Iwork;
	Iwork().resizeNoCp(1, 1, new_ny, new_nx);
	std::memcpy(MULTIDIM_ARRAY(Iwork()), buf.data(), buf.size() * sizeof(float));
	Iwork.write(fn_out);
}

std::string AutoPicker::prepareTopazTrainStaging(
		std::vector<FileName> &mic_paths_out,
		std::vector<FileName> &staged_paths_out,
		bool &is_local_stage_out)
{
	mic_paths_out.clear();
	staged_paths_out.clear();
	is_local_stage_out = false;

	// Let's randomise the order of the input micrographs
	MDtrain.randomiseOrder();

	const long int n_train_mics = MDtrain.numberOfObjects();
	mktree(fn_odir + "/proc");

	// Estimate staged .mrc footprint from first micrograph header
	uint64_t total_est_bytes = 0;
	if (n_train_mics > 0)
	{
		FileName fn_first;
		MDtrain.getValue(EMDL_MICROGRAPH_NAME, fn_first, 0);
		Image<float> Ihdr;
		Ihdr.read(fn_first, false);
		const uint64_t nx = (uint64_t)std::max(1L, XSIZE(Ihdr())) / (uint64_t)std::max(1, topaz_downscale);
		const uint64_t ny = (uint64_t)std::max(1L, YSIZE(Ihdr())) / (uint64_t)std::max(1, topaz_downscale);
		total_est_bytes = (uint64_t)n_train_mics * (nx * ny * sizeof(float) + 4096ULL);
	}

	// Stage preprocessed training micrographs in /dev/shm if < 25% of /dev/shm free space,
	// else fall back to $TMPDIR (if < 50% free), else NAS fn_odir + "proc".
	std::string stage_dir;
	struct statvfs st;
	if (access("/dev/shm", W_OK | X_OK) == 0 && statvfs("/dev/shm", &st) == 0)
	{
		const uint64_t avail = (uint64_t)st.f_bavail * (uint64_t)st.f_frsize;
		if (total_est_bytes > 0 && total_est_bytes * 4ULL < avail)
		{
			std::ostringstream oss;
			oss << "/dev/shm/rtopaz_train_" << (unsigned long)getuid() << "_" << (unsigned long)getpid();
			stage_dir = oss.str();
			is_local_stage_out = true;
		}
	}
	if (stage_dir.empty())
	{
		const char *tmpdir = std::getenv("TMPDIR");
		if (tmpdir != NULL && tmpdir[0] != '\0' && access(tmpdir, W_OK | X_OK) == 0 && statvfs(tmpdir, &st) == 0)
		{
			const uint64_t avail = (uint64_t)st.f_bavail * (uint64_t)st.f_frsize;
			if (total_est_bytes > 0 && total_est_bytes * 2ULL < avail)
			{
				std::ostringstream oss;
				oss << tmpdir << "/rtopaz_train_" << (unsigned long)getuid() << "_" << (unsigned long)getpid();
				stage_dir = oss.str();
				is_local_stage_out = true;
			}
		}
	}
	if (stage_dir.empty())
	{
		stage_dir = std::string(fn_odir) + "proc";
		is_local_stage_out = false;
	}
	else
	{
		mktree(FileName(stage_dir));
		if (verb > 0)
			std::cout << " + Staging preprocessed Topaz training micrographs in: " << stage_dir << std::endl;
	}

	// Single-pass read of all training coordinate STAR tables (eliminates duplicate NAS reads)
	std::vector<MetaDataTable> pick_tables((size_t)n_train_mics);
	mic_paths_out.resize((size_t)n_train_mics);
	staged_paths_out.resize((size_t)n_train_mics);
	std::vector<FileName> pick_files((size_t)n_train_mics);
	for (long int imic = 0; imic < n_train_mics; imic++)
	{
		MDtrain.getValue(EMDL_MICROGRAPH_NAME, mic_paths_out[(size_t)imic], imic);
		MDtrain.getValue(EMDL_MICROGRAPH_COORDINATES, pick_files[(size_t)imic], imic);
		FileName fn_staged;
		fn_staged.compose(stage_dir + "/mic", imic, "mrc");
		staged_paths_out[(size_t)imic] = fn_staged;
	}

	const int n_io = std::min((int)n_train_mics, getAutopickIoThreads(std::max(nr_threads, 4)));
	#pragma omp parallel for schedule(dynamic, 4) num_threads(n_io)
	for (long int imic = 0; imic < n_train_mics; imic++)
		pick_tables[(size_t)imic].read(pick_files[(size_t)imic]);

	long int total_nr_pick = 0;
	for (long int imic = 0; imic < n_train_mics; imic++)
		total_nr_pick += pick_tables[(size_t)imic].numberOfObjects();

	FileName fn_mic_list_train = fn_odir + "proc/image_list_train.txt";
	FileName fn_mic_list_test  = fn_odir + "proc/image_list_test.txt";
	FileName fn_pick_list_train = fn_odir + "proc/target_list_train.txt";
	FileName fn_pick_list_test = fn_odir + "proc/target_list_test.txt";
	std::ofstream fh_mic_list_train(fn_mic_list_train.c_str(), std::ios::out);
	if (!fh_mic_list_train)
		REPORT_ERROR((std::string)"AutoPicker::trainTopaz cannot create file: " + fn_mic_list_train);
	std::ofstream fh_mic_list_test(fn_mic_list_test.c_str(), std::ios::out);
	if (!fh_mic_list_test)
		REPORT_ERROR((std::string)"AutoPicker::trainTopaz cannot create file: " + fn_mic_list_test);
	std::ofstream fh_pick_list_train(fn_pick_list_train.c_str(), std::ios::out);
	if (!fh_pick_list_train)
		REPORT_ERROR((std::string)"AutoPicker::trainTopaz cannot create file: " + fn_pick_list_train);
	std::ofstream fh_pick_list_test(fn_pick_list_test.c_str(), std::ios::out);
	if (!fh_pick_list_test)
		REPORT_ERROR((std::string)"AutoPicker::trainTopaz cannot create file: " + fn_pick_list_test);

	fh_mic_list_train  << "image_name\tpath\n";
	fh_mic_list_test   << "image_name\tpath\n";
	fh_pick_list_train << "image_name\tx_coord\ty_coord\n";
	fh_pick_list_test  << "image_name\tx_coord\ty_coord\n";

	long int total_nr_test = 0, total_nr_train = 0, nr_test_micrographs = 0;
	bool have_enough_test = false;
	for (long int imic = 0; imic < n_train_mics; imic++)
	{
		const FileName &fn_local_mic_proc = staged_paths_out[(size_t)imic];
		FileName abspath = realpath(fn_local_mic_proc, true); // allow non-existing path before staging
		std::string img_name = std::string(fn_local_mic_proc.withoutExtension().afterLastOf("/"));
		MetaDataTable &MDpick = pick_tables[(size_t)imic];

		if (imic % 2 == 0 || have_enough_test)
		{
			fh_mic_list_train << img_name << '\t' << abspath << '\n';
			FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDpick)
			{
				RFLOAT xcoord, ycoord;
				MDpick.getValue(EMDL_IMAGE_COORD_X, xcoord);
				MDpick.getValue(EMDL_IMAGE_COORD_Y, ycoord);
				fh_pick_list_train << img_name
				                   << '\t' << integerToString(ROUND(xcoord / topaz_downscale))
				                   << '\t' << integerToString(ROUND(ycoord / topaz_downscale)) << '\n';
				total_nr_train++;
			}
		}
		else
		{
			fh_mic_list_test << img_name << '\t' << abspath << '\n';
			FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDpick)
			{
				RFLOAT xcoord, ycoord;
				MDpick.getValue(EMDL_IMAGE_COORD_X, xcoord);
				MDpick.getValue(EMDL_IMAGE_COORD_Y, ycoord);
				fh_pick_list_test << img_name
				                  << '\t' << integerToString(ROUND(xcoord / topaz_downscale))
				                  << '\t' << integerToString(ROUND(ycoord / topaz_downscale)) << '\n';
				total_nr_test++;
			}
			nr_test_micrographs++;
			if ((float)(total_nr_test) / (float)(total_nr_pick) > topaz_test_ratio)
				have_enough_test = true;
		}
	}

	if (total_nr_test == 0)
		REPORT_ERROR("ERROR: there are no particle picks in the test set for topaz training!");
	if (total_nr_train == 0)
		REPORT_ERROR("ERROR: there are no particle picks in the work set for topaz training!");

	if (verb > 0)
	{
		std::cout << " + Training with " << total_nr_test << " picks in test set; and " << total_nr_train << " picks in work set" << std::endl;
		std::cout << " + By setting aside " << nr_test_micrographs << " micrographs for the test set " << std::endl;
	}

	fh_mic_list_train.close();
	fh_mic_list_test.close();
	fh_pick_list_train.close();
	fh_pick_list_test.close();

	return stage_dir;
}

void AutoPicker::executeTopazTrainScript(const std::string &stage_dir, bool own_stage)
{
	TrainStageCleanupGuard stage_guard(stage_dir, own_stage);

	// Now generate the topaz bash script
	FileName fn_script = fn_odir + "topaz_train.bash";
	FileName fn_log    = fn_odir + "run.out";
	std::ofstream fh(fn_script.c_str(), std::ios::out);
	if (!fh)
		REPORT_ERROR((std::string)"AutoPicker::trainTopaz cannot create file: " + fn_script);

	fh << "#!" << fn_shell << std::endl;

	// Call Topaz to train the network
	// Always pass explicit -d <device_id> (including -d -1 on CPU -> zero silent GPU hijack!)
	fh << fn_topaz_exe << " train ";
	fh << " -n " << integerToString(topaz_nr_particles);
	fh << " -r " << integerToString(topaz_radius);
	fh << " -d " << integerToString(do_gpu ? device_id : -1);
	fh << " -o " << fn_odir << "model_training.txt";
	fh << " --num-threads=" << integerToString(topaz_workers);
	fh << " --num-workers=" << integerToString(topaz_workers);
	fh << " --train-images=" << fn_odir << "proc/image_list_train.txt";
	fh << " --test-images=" << fn_odir << "proc/image_list_test.txt";
	fh << " --train-targets=" << fn_odir << "proc/target_list_train.txt";
	fh << " --test-targets=" << fn_odir << "proc/target_list_test.txt";
	fh << " --save-prefix=" << fn_odir << "model";
	fh << " " << topaz_additional_args;
	fh << std::endl;
	fh.close();

	std::string command = fn_shell + " " + fn_script + " >> " + fn_log + " 2>&1";
	if (system(command.c_str()))
		std::cerr << "WARNING: there was an error in executing: " << command << std::endl;

	// Clean up staged directory and NAS proc directory
	stage_guard.cleanupNow();
	command = "rm -rf " + fn_odir + "proc/";
	if (system(command.c_str()))
		std::cerr << "WARNING: there was an error in executing: " << command << std::endl;

	std::cout << " Done with training! Launch another Auto-picking job to use the model for picking coordinates. " << std::endl;
}

void AutoPicker::trainTopaz()
{
	std::vector<FileName> mic_paths, staged_paths;
	bool is_local_stage = false;
	std::string stage_dir = prepareTopazTrainStaging(mic_paths, staged_paths, is_local_stage);
	TrainStageCleanupGuard stage_guard(stage_dir, is_local_stage);

	const size_t n_mics = mic_paths.size();
	const int n_io = std::min((int)n_mics, getAutopickIoThreads(std::max(nr_threads, 4)));
	std::atomic<bool> abort_flag(false);
	std::string err_msg;
	std::mutex err_mu;

	#pragma omp parallel for schedule(dynamic, 1) num_threads(n_io)
	for (long int imic = 0; imic < (long int)n_mics; imic++)
	{
		if (abort_flag.load(std::memory_order_relaxed))
			continue;
		if (pipeline_control_check_abort_job())
		{
			abort_flag.store(true, std::memory_order_relaxed);
			continue;
		}
		try
		{
			preprocessMicrographTopaz(mic_paths[(size_t)imic], staged_paths[(size_t)imic], topaz_downscale);
		}
		catch (RelionError &re)
		{
			std::lock_guard<std::mutex> lk(err_mu);
			if (err_msg.empty()) err_msg = re.msg;
			abort_flag.store(true, std::memory_order_relaxed);
		}
		catch (const std::exception &e)
		{
			std::lock_guard<std::mutex> lk(err_mu);
			if (err_msg.empty()) err_msg = e.what();
			abort_flag.store(true, std::memory_order_relaxed);
		}
	}

	if (!err_msg.empty())
	{
		stage_guard.cleanupNow();
		REPORT_ERROR(err_msg);
	}
	if (abort_flag.load(std::memory_order_relaxed))
	{
		stage_guard.cleanupNow();
		exit(RELION_EXIT_ABORTED);
	}

	// Hand ownership of stage_dir cleanup to executeTopazTrainScript
	stage_guard.own_stage = false;
	executeTopazTrainScript(stage_dir, is_local_stage);
}

void AutoPicker::autoPickTopazOneMicrograph(FileName &fn_mic, int rank)
{
	// Local filenames
	FileName fn_local_mic, fn_local_pick, fn_script, fn_log;
	fn_local_mic.compose("rank", rank, "mrc");
	fn_local_pick.compose("rank", rank, "txt");
	fn_local_mic = fn_odir + "proc/" + fn_local_mic;
	fn_local_pick = fn_odir + "proc/" + fn_local_pick;
	fn_script.compose(fn_odir + "rank", rank, "bash");
	fn_log.compose(fn_odir + "rank", rank, "log");
	// each rank has its own proc directory, so they can be deleted below independently
	// that's necessary as topaz cannot have this directory existing already when outputing to it in preprocess...

	// Preprocess analogous to --afine option in topaz, but use RELION code
	mktree(fn_odir + "/proc");
	preprocessMicrographTopaz(fn_mic, fn_local_mic, topaz_downscale);

	// Then call Topaz to predict coordinates
	std::ofstream  fh;
	fh.open((fn_script).c_str(), std::ios::out);
	if (!fh)
	 REPORT_ERROR( (std::string)"AutoPicker::autoPickTopazOneMicrograph cannot create file: " + fn_script);

	fh << "#!" << fn_shell  << std::endl;
	fh << fn_topaz_exe << " extract ";
	if (autopick_helical_segments)
	{
		fh << " --filaments ";
		if (helical_tube_length_min > 0)
		{
			int length_min_pix = ROUND(helical_tube_length_min / (topaz_downscale *angpix ));
			fh << " --filaments_length " << integerToString(length_min_pix);
		}
		if (do_topaz_plot)
		{
			fh << " --filaments_plot ";
		}

	}
	fh << " -t " << floatToString(topaz_threshold);
	fh << " -r " << integerToString(topaz_radius);
	fh << " -d " << integerToString(do_gpu ? device_id : -1);
	fh << " -x " << integerToString(topaz_downscale);
	if (topaz_model != "")
		fh << " -m " << topaz_model;
	fh << " -o " << fn_local_pick;
	fh << " " << fn_local_mic;
	fh << " " << topaz_additional_args;
	fh << std::endl;
	fh.close();

	// "&>" merges stdout and stderr but this is not POSIX comliant.
	//  https://unix.stackexchange.com/questions/590694/posix-compliant-way-to-redirect-stdout-and-stderr-to-a-file
	// csh is NOT POSIX compliant and does not support redirects by fd.
	//  https://www.mkssoftware.com/docs/man1/csh.1.asp
	// Fortunately, system() always uses sh, regardless of $SHELL. So we can ignore csh.
	// sh is not fully POSIX compliant but at least supports 2>&1.
	//  http://heirloom.sourceforge.net/sh/sh.1.html
	//  https://unix.stackexchange.com/questions/590694/posix-compliant-way-to-redirect-stdout-and-stderr-to-a-file
	std::string command = fn_shell + " " + fn_script + " > " + fn_log + " 2>&1";
	if (system(command.c_str())) std::cerr << "WARNING: there was an error in picking: " << fn_mic << std::endl;

	// Now convert output .txt into Relion-style .star files!
	// No need to pass downscale factor, as picks are already up-scaled using -x in topaz extract command above!
	MetaDataTable MDout = readTopazCoordinates(fn_local_pick);
	if (MDout.numberOfObjects() > 0)
	{
		if (verb > 1)
			std::cerr << "Picked " << MDout.numberOfObjects() << " of particles " << std::endl;
		FileName fn_pick = getOutputRootName(fn_mic) + "_" + fn_out + ".star";
		MDout.write(fn_pick);
	}

	// Delete rank-specific process directory to remove all intermediate results
	if (std::remove(fn_local_mic.c_str())) REPORT_ERROR("ERROR: in removing file "+fn_local_mic);
	if (std::remove(fn_local_pick.c_str())) REPORT_ERROR("ERROR: in removing file "+fn_local_pick);

}

void* AutoPicker::createLoGThreadContext()
{
	return static_cast<void*>(new LoGThreadFftContext());
}

void AutoPicker::destroyLoGThreadContext(void *ctx)
{
	delete static_cast<LoGThreadFftContext*>(ctx);
}

void AutoPicker::autoPickLoGOneMicrograph(FileName &fn_mic, long int imic)
{
	LoGThreadFftContext fft_ctx;
	PickStatRecord rec;
	rec.ori_imic = -1;
	autoPickLoGOneMicrographCore(fn_mic, imic, NULL, &fft_ctx, &rec);
	if (rec.ori_imic >= 0)
		local_picked_stats.push_back(rec);
}

void AutoPicker::autoPickLoGOneMicrographCore(
		FileName &fn_mic,
		long int imic,
		Image<RFLOAT> *prefetched_img,
		void *thread_fft_ctx_ptr,
		PickStatRecord *stat_out)
{
	Image<RFLOAT> Imic_local;
	Image<RFLOAT> &Imic = (prefetched_img != NULL) ? *prefetched_img : Imic_local;
	MultidimArray<Complex> Fmic;
	MultidimArray<float> Mbest_size, Mbest_fom;
	const float scale = (float)workSize / (float)micrograph_size;
	const long int work_npix = (long int)workSize * (long int)workSize;
	const int work_fx = workSize / 2 + 1;
	const long int work_fsize = (long int)workSize * (long int)work_fx;

	Mbest_size.resize(workSize, workSize);
	Mbest_size.initConstant(-999.f);
	Mbest_size.setXmippOrigin();
	Mbest_fom.resize(workSize, workSize);
	Mbest_fom.initConstant(-999.f);
	Mbest_fom.setXmippOrigin();

	if (!do_read_fom_maps)
	{
		// Read in the micrograph if not prefetched
		if (prefetched_img == NULL)
			Imic.read(fn_mic);
		Imic().setXmippOrigin();

		// Verify micrograph dimensions
		const RFLOAT my_xsize = XSIZE(Imic());
		const RFLOAT my_ysize = YSIZE(Imic());
		const RFLOAT my_size = (my_xsize != my_ysize) ? XMIPP_MAX(my_xsize, my_ysize) : my_xsize;

		if (my_size != micrograph_size || my_xsize != micrograph_xsize || my_ysize != micrograph_ysize)
		{
			Imic().printShape();
			std::cerr << " micrograph_size= " << micrograph_size << " micrograph_xsize= " << micrograph_xsize << " micrograph_ysize= " << micrograph_ysize << std::endl;
			REPORT_ERROR("AutoPicker::autoPickOneMicrograph ERROR: No differently sized micrographs are allowed in one run, sorry you will have to run separately for each size...");
		}

		// Set mean to zero and stddev to 1 (exact match with stock)
		RFLOAT avg0, stddev0, minval0, maxval0;
		Imic().computeStats(avg0, stddev0, minval0, maxval0);
		RFLOAT *im_data = MULTIDIM_ARRAY(Imic());
		const long int im_npix = NZYXSIZE(Imic());
		for (long int n = 0; n < im_npix; n++)
		{
			RFLOAT v = im_data[n];
			if (ABS(v - avg0) / stddev0 > outlier_removal_zscore)
				v = avg0;
			im_data[n] = (v - avg0) / stddev0;
		}

		// Have positive LoG maps
		if (!LoG_invert)
		{
			for (long int n = 0; n < im_npix; n++)
				im_data[n] = -im_data[n];
		}

		if (micrograph_xsize != micrograph_size || micrograph_ysize != micrograph_size)
		{
			// Window non-square micrographs to be a square with the largest side
			rewindow(Imic, micrograph_size);

			// Fill region outside the original window with bit-exact per-thread white Gaussian noise
			ThreadGausRng rng(static_cast<unsigned int>(random_seed + imic));
			const long int y_lo = FIRST_XMIPP_INDEX(micrograph_ysize);
			const long int y_hi = LAST_XMIPP_INDEX(micrograph_ysize);
			const long int x_lo = FIRST_XMIPP_INDEX(micrograph_xsize);
			const long int x_hi = LAST_XMIPP_INDEX(micrograph_xsize);
			FOR_ALL_ELEMENTS_IN_ARRAY2D(Imic())
			{
				if (i < y_lo || i > y_hi || j < x_lo || j > x_hi)
					A2D_ELEM(Imic(), i, j) = rng.gaus(0.f, 1.f);
			}
		}

		// Forward FFT of micrograph + fused normalization & windowFourierTransform to workSize
		Fmic.resizeNoCp(1, 1, workSize, work_fx);
#ifndef RELION_SINGLE_PRECISION
		LoGThreadFftContext local_ctx;
		LoGThreadFftContext *ctx = (thread_fft_ctx_ptr != NULL)
				? static_cast<LoGThreadFftContext*>(thread_fft_ctx_ptr)
				: &local_ctx;
		ctx->ensure(micrograph_size, workSize);

		const size_t mic_npix = (size_t)micrograph_size * (size_t)micrograph_size;
		std::memcpy(ctx->mic_real.data(), MULTIDIM_ARRAY(Imic()), mic_npix * sizeof(double));
		fftw_execute_dft_r2c(ctx->plan_r2c, ctx->mic_real.data(), ctx->mic_fourier.data());

		const double inv_mic_size = 1.0 / (double)mic_npix;
		const int mic_fx = micrograph_size / 2 + 1;
		const fftw_complex *src_f = ctx->mic_fourier.data();
		Complex *dst_f = MULTIDIM_ARRAY(Fmic);
		for (int i = 0; i < workSize; i++)
		{
			const int ip = (i < work_fx) ? i : (i - workSize);
			const int ii = (ip < 0) ? (ip + micrograph_size) : ip;
			const fftw_complex *srow = src_f + (size_t)ii * (size_t)mic_fx;
			Complex *drow = dst_f + (size_t)i * (size_t)work_fx;
			for (int j = 0; j < work_fx; j++)
			{
				drow[j].real = srow[j][0] * inv_mic_size;
				drow[j].imag = srow[j][1] * inv_mic_size;
			}
		}
#else
		FourierTransformer transformer;
		MultidimArray<Complex> Faux;
		transformer.FourierTransform(Imic(), Faux);
		windowFourierTransform(Faux, Fmic, workSize);
#endif

		if (LoG_use_ctf)
		{
			MultidimArray<RFLOAT> Fctf(workSize, work_fx);
			CTF ctf;

			auto it = mic_to_md_idx.find(std::string(fn_mic));
			if (it == mic_to_md_idx.end())
				REPORT_ERROR("Logic error: failed to find CTF information for " + fn_mic);
			ctf.readByGroup(MDmic, &obsModel, it->second);

			ctf.getFftwImage(Fctf, micrograph_size, micrograph_size, angpix, false, false, false, false, false, true);
			Complex *fmic_ptr = MULTIDIM_ARRAY(Fmic);
			const RFLOAT *fctf_ptr = MULTIDIM_ARRAY(Fctf);
			for (long int n = 0; n < work_fsize; n++)
				fmic_ptr[n] /= fctf_ptr[n];
		}

		// Apply all precomputed LoG filters and accumulate Mbest_fom / Mbest_size
		float *best_fom_ptr = MULTIDIM_ARRAY(Mbest_fom);
		float *best_size_ptr = MULTIDIM_ARRAY(Mbest_size);
		const Complex *fmic_ptr = MULTIDIM_ARRAY(Fmic);

		for (size_t id = 0; id < diams_LoG.size(); id++)
		{
			const RFLOAT myd = diams_LoG[id];
			const float myd_f = (float)myd;
			const RFLOAT *w = (id < LoG_weights.size() && (long int)LoG_weights[id].size() == work_fsize)
					? LoG_weights[id].data()
					: NULL;

#ifndef RELION_SINGLE_PRECISION
			fftw_complex *wf = ctx->work_fourier.data();
			if (w != NULL)
			{
				for (long int n = 0; n < work_fsize; n++)
				{
					const double wt = w[n];
					wf[n][0] = fmic_ptr[n].real * wt;
					wf[n][1] = fmic_ptr[n].imag * wt;
				}
			}
			else
			{
				MultidimArray<Complex> Faux = Fmic;
				LoGFilterMap(Faux, micrograph_size, myd, angpix);
				const Complex *fp = MULTIDIM_ARRAY(Faux);
				for (long int n = 0; n < work_fsize; n++)
				{
					wf[n][0] = fp[n].real;
					wf[n][1] = fp[n].imag;
				}
			}
			fftw_execute_dft_c2r(ctx->plan_c2r, wf, ctx->work_real.data());
			const double *maux_ptr = ctx->work_real.data();

			if (do_write_fom_maps)
			{
				Image<RFLOAT> Maux(workSize, workSize);
				std::memcpy(MULTIDIM_ARRAY(Maux()), maux_ptr, (size_t)work_npix * sizeof(double));
				FileName fn_tmp = getOutputRootName(fn_mic) + "_" + fn_out + "_LoG" + integerToString(ROUND(myd)) + ".spi";
				Maux.write(fn_tmp);
			}

			for (long int n = 0; n < work_npix; n++)
			{
				if (maux_ptr[n] > best_fom_ptr[n])
				{
					best_fom_ptr[n] = (float)maux_ptr[n];
					best_size_ptr[n] = myd_f;
				}
			}
#else
			Image<RFLOAT> Maux(workSize, workSize);
			MultidimArray<Complex> Faux = Fmic;
			if (w != NULL)
			{
				Complex *fp = MULTIDIM_ARRAY(Faux);
				for (long int n = 0; n < work_fsize; n++)
					fp[n] *= w[n];
			}
			else
			{
				LoGFilterMap(Faux, micrograph_size, myd, angpix);
			}
			transformer.inverseFourierTransform(Faux, Maux());

			if (do_write_fom_maps)
			{
				FileName fn_tmp = getOutputRootName(fn_mic) + "_" + fn_out + "_LoG" + integerToString(ROUND(myd)) + ".spi";
				Maux.write(fn_tmp);
			}

			const RFLOAT *maux_ptr = MULTIDIM_ARRAY(Maux());
			for (long int n = 0; n < work_npix; n++)
			{
				if (maux_ptr[n] > best_fom_ptr[n])
				{
					best_fom_ptr[n] = (float)maux_ptr[n];
					best_size_ptr[n] = myd_f;
				}
			}
#endif
		}
	} // end if !do_read_fom_maps
	else
	{
		Image<RFLOAT> Maux;
		float *best_fom_ptr = MULTIDIM_ARRAY(Mbest_fom);
		float *best_size_ptr = MULTIDIM_ARRAY(Mbest_size);

		// Read back in pre-calculated LoG maps
		for (size_t id = 0; id < diams_LoG.size(); id++)
		{
			const RFLOAT myd = diams_LoG[id];
			const float myd_f = (float)myd;

			FileName fn_tmp = getOutputRootName(fn_mic) + "_" + fn_out + "_LoG" + integerToString(ROUND(myd)) + ".spi";
			Maux.read(fn_tmp);

			const RFLOAT *maux_ptr = MULTIDIM_ARRAY(Maux());
			for (long int n = 0; n < work_npix; n++)
			{
				if (maux_ptr[n] > best_fom_ptr[n])
				{
					best_fom_ptr[n] = (float)maux_ptr[n];
					best_size_ptr[n] = myd_f;
				}
			}
		}
	}

	Image<float> Maux2;
	FileName fn_tmp;
	if (do_write_fom_maps)
	{
		Maux2() = Mbest_fom;
		fn_tmp = getOutputRootName(fn_mic) + "_" + fn_out + "_bestLoG.spi";
		Maux2.write(fn_tmp);
		Maux2() = Mbest_size;
		fn_tmp = getOutputRootName(fn_mic) + "_" + fn_out + "_bestSize.spi";
		Maux2.write(fn_tmp);
	}

	// In-place 4-strip border masking (bit-exact with stock zero-copy replacement, zero extra allocation)
	const int my_skip_side = (int)((float)autopick_skip_side * scale);
	if (my_skip_side > 0)
	{
		const int keep_y0 = std::max(0, (int)(FIRST_XMIPP_INDEX((int)((float)micrograph_ysize * scale)) + my_skip_side - STARTINGY(Mbest_fom)));
		const int keep_y1 = std::min(workSize - 1, (int)(LAST_XMIPP_INDEX((int)((float)micrograph_ysize * scale)) - my_skip_side - STARTINGY(Mbest_fom)));
		const int keep_x0 = std::max(0, (int)(FIRST_XMIPP_INDEX((int)((float)micrograph_xsize * scale)) + my_skip_side - STARTINGX(Mbest_fom)));
		const int keep_x1 = std::min(workSize - 1, (int)(LAST_XMIPP_INDEX((int)((float)micrograph_xsize * scale)) - my_skip_side - STARTINGX(Mbest_fom)));

		float *fom_ptr = MULTIDIM_ARRAY(Mbest_fom);
		if (keep_y0 > keep_y1 || keep_x0 > keep_x1)
		{
			std::memset(fom_ptr, 0, (size_t)work_npix * sizeof(float));
		}
		else
		{
			if (keep_y0 > 0)
				std::memset(fom_ptr, 0, (size_t)keep_y0 * (size_t)workSize * sizeof(float));
			if (keep_y1 + 1 < workSize)
				std::memset(fom_ptr + (size_t)(keep_y1 + 1) * (size_t)workSize, 0,
				            (size_t)(workSize - 1 - keep_y1) * (size_t)workSize * sizeof(float));
			if (keep_x0 > 0 || keep_x1 + 1 < workSize)
			{
				const size_t left_bytes = (size_t)keep_x0 * sizeof(float);
				const size_t right_off = (size_t)(keep_x1 + 1);
				const size_t right_bytes = (size_t)(workSize - 1 - keep_x1) * sizeof(float);
				for (int r = keep_y0; r <= keep_y1; r++)
				{
					float *row = fom_ptr + (size_t)r * (size_t)workSize;
					if (left_bytes > 0)
						std::memset(row, 0, left_bytes);
					if (right_bytes > 0)
						std::memset(row + right_off, 0, right_bytes);
				}
			}
		}
	}

	// See which pixels have the best diameters within the desired diameter range
	RFLOAT sum_fom_low = 0., sum_fom_high = 0., sum_fom_ok = 0.;
	RFLOAT sum2_fom_low = 0., sum2_fom_high = 0., sum2_fom_ok = 0.;
	RFLOAT count_low = 0., count_high = 0., count_ok = 0.;
	float *fom_ptr = MULTIDIM_ARRAY(Mbest_fom);
	const float *size_ptr = MULTIDIM_ARRAY(Mbest_size);
	for (long int n = 0; n < work_npix; n++)
	{
		const float sz = size_ptr[n];
		const float fm = fom_ptr[n];
		if (sz > LoG_max_diameter)
		{
			sum_fom_high += fm;
			sum2_fom_high += fm * fm;
			count_high += 1.;
			fom_ptr[n] = 0.f;
		}
		else if (sz < LoG_min_diameter)
		{
			sum_fom_low += fm;
			sum2_fom_low += fm * fm;
			count_low += 1.;
			fom_ptr[n] = 0.f;
		}
		else
		{
			sum_fom_ok += fm;
			sum2_fom_ok += fm * fm;
			count_ok += 1.;
		}
	}

	if (do_write_fom_maps)
	{
		Maux2() = Mbest_fom;
		fn_tmp = getOutputRootName(fn_mic) + "_" + fn_out + "_bestLoGb.spi";
		Maux2.write(fn_tmp);
	}

	RFLOAT sum_fom_outside = (sum_fom_low + sum_fom_high) / (count_low + count_high);
	sum_fom_low /= count_low;
	sum_fom_high /= count_high;
	sum_fom_ok /= count_ok;
	sum2_fom_low = sum2_fom_low / count_low - sum_fom_low * sum_fom_low;
	sum2_fom_high = sum2_fom_high / count_high - sum_fom_high * sum_fom_high;
	sum2_fom_ok = sum2_fom_ok / count_ok - sum_fom_ok * sum_fom_ok;
	(void)sum_fom_outside;
	const float my_threshold = (float)(sum_fom_ok + LoG_adjust_threshold * sqrt(sum2_fom_ok));
	const float my_upper_limit = (float)(sum_fom_ok + LoG_upper_limit * sqrt(sum2_fom_ok));

	// Threshold the best_fom map and collect all strictly positive candidates in one pass
	struct LoGCandidate
	{
		float val;
		long int idx;
	};
	std::vector<LoGCandidate> cands;
	for (long int n = 0; n < work_npix; n++)
	{
		float v = fom_ptr[n];
		if (v < my_threshold)
		{
			fom_ptr[n] = 0.f;
		}
		else if (v > 0.f)
		{
			cands.push_back(LoGCandidate{v, n});
		}
	}

	if (do_write_fom_maps)
	{
		Maux2() = Mbest_fom;
		fn_tmp = getOutputRootName(fn_mic) + "_" + fn_out + "_bestLoGc.spi";
		Maux2.write(fn_tmp);
	}

	// Bit-exact sorted NMS: descending val, ascending linear idx (exact tie-break of maxIndex)
	std::sort(cands.begin(), cands.end(), [](const LoGCandidate &a, const LoGCandidate &b) {
		if (a.val != b.val) return a.val > b.val;
		return a.idx < b.idx;
	});

	MetaDataTable MDout;
	const long int start_y = STARTINGY(Mbest_fom);
	const long int start_x = STARTINGX(Mbest_fom);
	const long int first_x_scaled = FIRST_XMIPP_INDEX((int)((float)micrograph_xsize * scale));
	const long int first_y_scaled = FIRST_XMIPP_INDEX((int)((float)micrograph_ysize * scale));
	double sum_picked_fom = 0.0;

	for (size_t ic = 0; ic < cands.size(); ic++)
	{
		const long int idx = cands[ic].idx;
		const float fom_here = fom_ptr[idx];
		if (fom_here <= 0.f)
			continue;

		const long int row = idx / (long int)workSize;
		const long int col = idx - row * (long int)workSize;
		const long int imax = row + start_y;
		const long int jmax = col + start_x;

		if (fom_here < my_upper_limit)
		{
			MDout.addObject();
			const long int xx = jmax - first_x_scaled;
			const long int yy = imax - first_y_scaled;
			MDout.setValue(EMDL_IMAGE_COORD_X, (RFLOAT)(xx) / scale);
			MDout.setValue(EMDL_IMAGE_COORD_Y, (RFLOAT)(yy) / scale);
			MDout.setValue(EMDL_PARTICLE_AUTOPICK_FOM, (RFLOAT)fom_here);
			MDout.setValue(EMDL_PARTICLE_CLASS, 0); // Dummy values to avoid problems in JoinStar
			MDout.setValue(EMDL_ORIENT_PSI, (RFLOAT)0.0);
			sum_picked_fom += (double)fom_here;
		}

		// Suppress pixels within r2 < myrad2 (and always suppress self for safety if myrad == 0)
		fom_ptr[idx] = 0.f;
		const long int myrad = ROUND(scale * ((RFLOAT)size_ptr[idx] + LoG_min_diameter) * LoG_neighbour_fudge / 2. / angpix);
		if (myrad > 0)
		{
			const long int myrad2 = myrad * myrad;
			const long int r0 = std::max(0L, row - myrad);
			const long int r1 = std::min((long int)workSize - 1, row + myrad);
			for (long int r = r0; r <= r1; r++)
			{
				const long int dy = r - row;
				const long int rem = myrad2 - dy * dy;
				if (rem <= 0)
					continue;
				// Strict r2 < myrad2 => dx^2 <= rem - 1
				long int dxmax = (long int)std::sqrt((double)(rem - 1));
				while ((dxmax + 1) * (dxmax + 1) < rem) dxmax++;
				while (dxmax >= 0 && dxmax * dxmax >= rem) dxmax--;
				if (dxmax < 0)
					continue;
				const long int c0 = std::max(0L, col - dxmax);
				const long int c1 = std::min((long int)workSize - 1, col + dxmax);
				std::memset(fom_ptr + r * (long int)workSize + c0, 0, (size_t)(c1 - c0 + 1) * sizeof(float));
			}
		}
	}

	const long int nr_picked = MDout.numberOfObjects();
	if (verb > 1)
		std::cerr << "Picked " << nr_picked << " of particles " << std::endl;

	// Atomic temp+rename STAR write (zero partial writes on NAS)
	fn_tmp = getOutputRootName(fn_mic) + "_" + fn_out + ".star";
	static std::atomic<unsigned long long> g_log_tmp_seq(0);
	std::ostringstream tss;
	tss << fn_tmp << ".tmp." << (unsigned long)getpid() << "." << g_log_tmp_seq.fetch_add(1, std::memory_order_relaxed);
	const FileName fn_atomic_tmp(tss.str());
	MDout.write(fn_atomic_tmp);
	if (rename(fn_atomic_tmp.c_str(), fn_tmp.c_str()) != 0)
	{
		unlink(fn_atomic_tmp.c_str());
		MDout.write(fn_tmp);
	}

	if (stat_out != NULL)
	{
		auto it = mic_to_ori_idx.find(std::string(fn_mic));
		stat_out->ori_imic = (it != mic_to_ori_idx.end()) ? it->second : -1;
		stat_out->nr_picks = nr_picked;
		stat_out->sum_fom = sum_picked_fom;
		stat_out->has_file = 1;
		stat_out->has_fom = (nr_picked > 0) ? 1 : 0;
	}
}

void AutoPicker::autoPickOneMicrograph(FileName &fn_mic, long int imic)
{
	Image<RFLOAT> Imic;
	MultidimArray<Complex > Faux, Faux2, Fmic;
	MultidimArray<RFLOAT> Maux, Mstddev, Mmean, Mstddev2, Mavg, Mdiff2, MsumX2, Mccf_best, Mpsi_best, Fctf, Mccf_best_combined, Mpsi_best_combined;
	MultidimArray<int> Mclass_best_combined;
	FourierTransformer transformer;
	RFLOAT sum_ref_under_circ_mask, sum_ref2_under_circ_mask;
	int my_skip_side = autopick_skip_side + particle_size/2;
	CTF ctf;

	int min_distance_pix = ROUND(min_particle_distance / angpix);
	float scale = (float)workSize / (float)micrograph_size;

	// Always use the same random seed
	init_random_generator(random_seed + imic);

#ifdef DEBUG
	Image<RFLOAT> tt;
	tt().resize(micrograph_size, micrograph_size);
	std::cerr << " fn_mic= " << fn_mic << std::endl;
#endif
#ifdef TIMING
	timer.tic(TIMING_A6);
#endif
	// Read in the micrograph
	Imic.read(fn_mic);
	Imic().setXmippOrigin();
#ifdef TIMING
	timer.toc(TIMING_A6);
#endif
	// Let's just check the square size again....
	RFLOAT my_size, my_xsize, my_ysize;
	my_xsize = XSIZE(Imic());
	my_ysize = YSIZE(Imic());
	my_size = (my_xsize != my_ysize) ? XMIPP_MAX(my_xsize, my_ysize) : my_xsize;
	if (extra_padding > 0)
	my_size += 2 * extra_padding;

	if (my_size != micrograph_size || my_xsize != micrograph_xsize || my_ysize != micrograph_ysize)
	{
		Imic().printShape();
		std::cerr << " micrograph_size= " << micrograph_size << " micrograph_xsize= " << micrograph_xsize << " micrograph_ysize= " << micrograph_ysize << std::endl;
		REPORT_ERROR("AutoPicker::autoPickOneMicrograph ERROR: No differently sized micrographs are allowed in one run, sorry you will have to run separately for each size...");
	}
#ifdef TIMING
	timer.tic(TIMING_A7);
#endif
	// Set mean to zero and stddev to 1 to prevent numerical problems with one-sweep stddev calculations....
	RFLOAT avg0, stddev0, minval0, maxval0;
	Imic().computeStats(avg0, stddev0, minval0, maxval0);
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Imic())
	{
		// Remove pixel values that are too far away from the mean
		if ( ABS(DIRECT_MULTIDIM_ELEM(Imic(), n) - avg0) / stddev0 > outlier_removal_zscore)
			DIRECT_MULTIDIM_ELEM(Imic(), n) = avg0;

		DIRECT_MULTIDIM_ELEM(Imic(), n) = (DIRECT_MULTIDIM_ELEM(Imic(), n) - avg0) / stddev0;
	}

	if (micrograph_xsize != micrograph_size || micrograph_ysize != micrograph_size)
	{
		// Window non-square micrographs to be a square with the largest side
		rewindow(Imic, micrograph_size);

		// Fill region outside the original window with white Gaussian noise to prevent all-zeros in Mstddev
		FOR_ALL_ELEMENTS_IN_ARRAY2D(Imic())
		{
			if (i < FIRST_XMIPP_INDEX(micrograph_ysize)
					|| i > LAST_XMIPP_INDEX(micrograph_ysize)
					|| j < FIRST_XMIPP_INDEX(micrograph_xsize)
					|| j > LAST_XMIPP_INDEX(micrograph_xsize) )
				A2D_ELEM(Imic(), i, j) = rnd_gaus(0.,1.);
		}
	}
#ifdef TIMING
	timer.toc(TIMING_A7);
#endif
#ifdef TIMING
	timer.tic(TIMING_A8);
#endif
	// Read in the CTF information if needed (O(1) lookup via mic_to_md_idx)
	if (do_ctf)
	{
		auto it = mic_to_md_idx.find(std::string(fn_mic));
		if (it == mic_to_md_idx.end())
			REPORT_ERROR("Logic error: failed to find CTF information for " + fn_mic);
		ctf.readByGroup(MDmic, &obsModel, it->second);
		Fctf.resize(downsize_mic, downsize_mic/2 + 1);
		ctf.getFftwImage(Fctf, micrograph_size, micrograph_size, angpix, false, false, intact_ctf_first_peak, true);

#ifdef DEBUG
		std::cerr << " Read CTF info from" << fn_mic.withoutExtension()<<"_ctf.star" << std::endl;
		Image<RFLOAT> Ictf;
		Ictf()=Fctf;
		Ictf.write("Mmic_ctf.spi");
#endif
	}
#ifdef TIMING
	timer.toc(TIMING_A8);
#endif
#ifdef TIMING
	timer.tic(TIMING_A9);
#endif
	Mccf_best.resize(workSize, workSize);
	Mpsi_best.resize(workSize, workSize);
#ifdef TIMING
	timer.toc(TIMING_A9);
#endif
#ifdef TIMING
	timer.tic(TIMING_B1);
#endif
	//Sjors 18apr2016
	RFLOAT normfft = (RFLOAT)(micrograph_size * micrograph_size) / (RFLOAT)nr_pixels_circular_mask;
	if (do_read_fom_maps)
	{
		FileName fn_tmp=getOutputRootName(fn_mic)+"_"+fn_out+"_stddevNoise.spi";
		Image<RFLOAT> It;
		It.read(fn_tmp);
		if (autopick_helical_segments)
			Mstddev2 = It();
		else
			Mstddev = It();
		fn_tmp=getOutputRootName(fn_mic)+"_"+fn_out+"_avgNoise.spi";
		It.read(fn_tmp);
		if (autopick_helical_segments)
			Mavg = It();
		else
			Mmean = It();
	}
	else
	{
		/*
		 * Squared difference FOM:
		 * Sum ( (X-mu)/sig  - A )^2 =
		 *  = Sum((X-mu)/sig)^2 - 2 Sum (A*(X-mu)/sig) + Sum(A)^2
		 *  = (1/sig^2)*Sum(X^2) - (2*mu/sig^2)*Sum(X) + (mu^2/sig^2)*Sum(1) - (2/sig)*Sum(AX) + (2*mu/sig)*Sum(A) + Sum(A^2)
		 *
		 * However, the squared difference with an "empty" ie all-zero reference is:
		 * Sum ( (X-mu)/sig)^2
		 *
		 * The ratio of the probabilities thereby becomes:
		 * P(ref) = 1/sqrt(2pi) * exp (( (X-mu)/sig  - A )^2 / -2 )   // assuming sigma = 1!
		 * P(zero) = 1/sqrt(2pi) * exp (( (X-mu)/sig )^2 / -2 )
		 *
		 * P(ref)/P(zero) = exp(( (X-mu)/sig  - A )^2 / -2) / exp ( ( (X-mu)/sig )^2 / -2)
		 *                = exp( (- (2/sig)*Sum(AX) + (2*mu/sig)*Sum(A) + Sum(A^2)) / - 2 )
		 *
		 *                Therefore, I do not need to calculate (X-mu)/sig beforehand!!!
		 *
		 */

        // Fourier Transform (and downscale) Imic()
		transformer.FourierTransform(Imic(), Fmic);

		if (highpass > 0.)
		{
			lowPassFilterMap(Fmic, micrograph_size, highpass, angpix, 2, true); // true means highpass instead of lowpass!
			transformer.inverseFourierTransform(Fmic, Imic()); // also calculate inverse transform again for squared calculation below
		}

		CenterFFTbySign(Fmic);


		// Also calculate the FFT of the squared micrograph
		Maux.resize(micrograph_size,micrograph_size);
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Maux)
		{
			DIRECT_MULTIDIM_ELEM(Maux, n) = DIRECT_MULTIDIM_ELEM(Imic(), n) * DIRECT_MULTIDIM_ELEM(Imic(), n);
		}
		MultidimArray<Complex> Fmic2;
		transformer.FourierTransform(Maux, Fmic2);
		CenterFFTbySign(Fmic2);

		Maux.resize(workSize,workSize);

#ifdef DEBUG
		std::cerr << " nr_pixels_circular_invmask= " << nr_pixels_circular_invmask << std::endl;
		std::cerr << " nr_pixels_circular_mask= " << nr_pixels_circular_mask << std::endl;
		windowFourierTransform(Finvmsk, Faux2, micrograph_size);
		CenterFFTbySign(Faux2);
		transformer.inverseFourierTransform(Faux2, tt());
		tt.write("Minvmask.spi");
#endif

		// The following calculate mu and sig under the solvent area at every position in the micrograph
		if (autopick_helical_segments)
			calculateStddevAndMeanUnderMask(Fmic, Fmic2, Favgmsk, nr_pixels_avg_mask, Mstddev2, Mavg);
		calculateStddevAndMeanUnderMask(Fmic, Fmic2, Finvmsk, nr_pixels_circular_invmask, Mstddev, Mmean);

		if (do_write_fom_maps)
		{
			FileName fn_tmp=getOutputRootName(fn_mic)+"_"+fn_out+"_stddevNoise.spi";
			Image<RFLOAT> It;
			It() = (autopick_helical_segments) ? Mstddev2 : Mstddev;
			It.write(fn_tmp);

			fn_tmp=getOutputRootName(fn_mic)+"_"+fn_out+"_avgNoise.spi";
			It() = (autopick_helical_segments) ? Mavg : Mmean;
			It.write(fn_tmp);
		}

		// From now on use downsized Fmic, as the cross-correlation with the references can be done at lower resolution
		windowFourierTransform(Fmic, Faux, downsize_mic);
		Fmic = Faux;

	}// end if do_read_fom_maps
#ifdef TIMING
	timer.toc(TIMING_B1);
#endif

	// Now start looking for the peaks of all references
	// Clear the output vector with all peaks
	std::vector<Peak> peaks;
	peaks.clear();

	if (autopick_helical_segments)
	{
		if (do_read_fom_maps)
		{
			FileName fn_tmp;
			Image<RFLOAT> It_float;
			Image<int> It_int;

			fn_tmp = getOutputRootName(fn_mic)+"_"+fn_out+"_combinedCCF.spi";
			It_float.read(fn_tmp);
			Mccf_best_combined = It_float();

			if (do_amyloid)
			{
				fn_tmp = getOutputRootName(fn_mic)+"_"+fn_out+"_combinedPSI.spi";
				It_float.read(fn_tmp);
				Mpsi_best_combined = It_float();
			}
			else
			{
				fn_tmp = getOutputRootName(fn_mic)+"_"+fn_out+"_combinedCLASS.spi";
				It_int.read(fn_tmp);
				Mclass_best_combined = It_int();
			}
		}
		else
		{
			Mccf_best_combined.clear();
			Mccf_best_combined.resize(workSize, workSize);
			Mccf_best_combined.initConstant(-99.e99);
			Mpsi_best_combined.clear();
			Mpsi_best_combined.resize(workSize, workSize);
			Mpsi_best_combined.initConstant(-99.e99);
			Mclass_best_combined.clear();
			Mclass_best_combined.resize(workSize, workSize);
			Mclass_best_combined.initConstant(-1.);
		}
	}

	for (int iref = 0; iref < Mrefs.size(); iref++)
	{
		RFLOAT expected_Pratio; // the expectedFOM for this (ctf-corrected) reference
		if (do_read_fom_maps)
		{
#ifdef TIMING
			timer.tic(TIMING_B2);
#endif
			if (!autopick_helical_segments)
			{
				FileName fn_tmp;
				Image<RFLOAT> It;

				fn_tmp.compose(getOutputRootName(fn_mic)+"_"+fn_out+"_ref", iref,"_bestCCF.spi");
				It.read(fn_tmp);
				Mccf_best = It();
				It.MDMainHeader.getValue(EMDL_IMAGE_STATS_MAX, expected_Pratio);  // Retrieve expected_Pratio from the header of the image

				fn_tmp.compose(getOutputRootName(fn_mic)+"_"+fn_out+"_ref", iref,"_bestPSI.spi");
				It.read(fn_tmp);
				Mpsi_best = It();
			}
#ifdef TIMING
			timer.toc(TIMING_B2);
#endif
		} //end else if do_read_fom_maps
		else
		{
#ifdef TIMING
			timer.tic(TIMING_B3);
#endif
			Mccf_best.initConstant(-LARGE_NUMBER);
			bool is_first_psi = true;
			for (RFLOAT psi = 0. ; psi < 360.; psi+=psi_sampling)
			{
				// Get the Euler matrix
				Matrix2D<RFLOAT> A(3,3);
				Euler_angles2matrix(0., 0., psi, A);

				// Now get the FT of the rotated (non-ctf-corrected) template
				Faux.initZeros(downsize_mic, downsize_mic/2 + 1);
				PPref[iref].get2DFourierTransform(Faux, A);

#ifdef DEBUG
				std::cerr << " psi= " << psi << std::endl;
				windowFourierTransform(Faux, Faux2, micrograph_size);
				CenterFFTbySign(Faux2);
				tt().resize(micrograph_size, micrograph_size);
				transformer.inverseFourierTransform(Faux2, tt());
				tt.write("Mref_rot.spi");

				windowFourierTransform(Fmic, Faux2, micrograph_size);
				CenterFFTbySign(Faux2);
				transformer.inverseFourierTransform(Faux2, tt());
				tt.write("Mmic.spi");

#endif
#ifdef TIMING
	timer.tic(TIMING_B4);
#endif
				// Apply the CTF on-the-fly (so same PPref can be used for many different micrographs)
				if (do_ctf)
				{
					FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Faux)
					{
						DIRECT_MULTIDIM_ELEM(Faux, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
					}
#ifdef TIMING
	timer.toc(TIMING_B4);
#endif
#ifdef DEBUG
				MultidimArray<RFLOAT> ttt(micrograph_size, micrograph_size);
				windowFourierTransform(Faux, Faux2, micrograph_size);
				CenterFFTbySign(Faux2);
				transformer.inverseFourierTransform(Faux2, ttt);
				ttt.setXmippOrigin();
				tt().resize(particle_size, particle_size);
				tt().setXmippOrigin();
				FOR_ALL_ELEMENTS_IN_ARRAY2D(tt())
				{
					A2D_ELEM(tt(), i, j) = A2D_ELEM(ttt, i, j);
				}
				tt.write("Mref_rot_ctf.spi");
#endif
				}

				if (is_first_psi)
				{
#ifdef TIMING
	timer.tic(TIMING_B5);
#endif
					// Calculate the expected ratio of probabilities for this CTF-corrected reference
					// and the sum_ref_under_circ_mask and sum_ref_under_circ_mask2
					// Do this also if we're not recalculating the fom maps...
					// This calculation needs to be done on an "non-shrinked" micrograph, in order to get the correct I^2 statistics
					windowFourierTransform(Faux, Faux2, micrograph_size);
					CenterFFTbySign(Faux2);
					Maux.resize(micrograph_size, micrograph_size);
					transformer.inverseFourierTransform(Faux2, Maux);
					Maux.setXmippOrigin();
#ifdef DEBUG
					Image<RFLOAT> ttt;
					ttt()=Maux;
					ttt.write("Maux.spi");
#endif
					sum_ref_under_circ_mask = 0.;
					sum_ref2_under_circ_mask = 0.;
					RFLOAT suma2 = 0.;
					RFLOAT sumn = 1.;
					MultidimArray<RFLOAT> Mctfref(particle_size, particle_size);
					Mctfref.setXmippOrigin();
					FOR_ALL_ELEMENTS_IN_ARRAY2D(Mctfref) // only loop over smaller Mctfref, but take values from large Maux!
					{
						if (i*i + j*j < particle_radius2)
						{
							suma2 += A2D_ELEM(Maux, i, j) * A2D_ELEM(Maux, i, j);
							suma2 += 2. * A2D_ELEM(Maux, i, j) * rnd_gaus(0., 1.);
							sum_ref_under_circ_mask += A2D_ELEM(Maux, i, j);
							sum_ref2_under_circ_mask += A2D_ELEM(Maux, i, j) * A2D_ELEM(Maux, i, j);
							sumn += 1.;
						}
#ifdef DEBUG
						A2D_ELEM(Mctfref, i, j) = A2D_ELEM(Maux, i, j);
#endif
					}
					sum_ref_under_circ_mask /= sumn;
					sum_ref2_under_circ_mask /= sumn;
					expected_Pratio = exp(suma2 / (2. * sumn));
#ifdef DEBUG
					std::cerr << " expected_Pratio["<<iref<<"]= " << expected_Pratio << std::endl;
					tt()=Mctfref;
					tt.write("Mctfref.spi");
					std::cerr << "suma2 " << suma2<< " sumn " << sumn << " suma2/2sumn="<< suma2 / (2. * sumn) << std::endl;
					std::cerr << " nr_pixels_under_mask= " << nr_pixels_circular_mask << " nr_pixels_under_invmask= " << nr_pixels_circular_invmask << std::endl;
					std::cerr << "sum_ref_under_circ_mask " << sum_ref_under_circ_mask << std::endl;
					std::cerr << "sum_ref2_under_circ_mask " << sum_ref2_under_circ_mask << std::endl;
					std::cerr << "expected_Pratio " << expected_Pratio << std::endl;
#endif

					// Maux goes back to the workSize
					Maux.resize(workSize, workSize);
#ifdef TIMING
					timer.toc(TIMING_B5);
#endif
				}

#ifdef TIMING
				timer.tic(TIMING_B6);
#endif
				// Now multiply template and micrograph to calculate the cross-correlation
				FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Faux)
				{
					DIRECT_MULTIDIM_ELEM(Faux, n) = conj(DIRECT_MULTIDIM_ELEM(Faux, n)) * DIRECT_MULTIDIM_ELEM(Fmic, n);
				}

				// If we're not doing shrink, then Faux is bigger than Faux2!
				windowFourierTransform(Faux, Faux2, workSize);
				CenterFFTbySign(Faux2);
				transformer.inverseFourierTransform(Faux2, Maux);
#ifdef DEBUG
				tt()=Maux*normfft;
				tt.write("Mcc.spi");
#endif

				// Calculate ratio of prabilities P(ref)/P(zero)
				// Keep track of the best values and their corresponding iref and psi

				// So now we already had precalculated: Mdiff2 = 1/sig*Sum(X^2) - 2/sig*Sum(X) + mu^2/sig*Sum(1)
				// Still to do (per reference): - 2/sig*Sum(AX) + 2*mu/sig*Sum(A) + Sum(A^2)
				FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Maux)
				{
					RFLOAT diff2 = - 2. * normfft * DIRECT_MULTIDIM_ELEM(Maux, n);
					diff2 += 2. * DIRECT_MULTIDIM_ELEM(Mmean, n) * sum_ref_under_circ_mask;
					if (DIRECT_MULTIDIM_ELEM(Mstddev, n) > 1E-10)
						diff2 /= DIRECT_MULTIDIM_ELEM(Mstddev, n);
					diff2 += sum_ref2_under_circ_mask;
					diff2 = exp(- diff2 / 2.); // exponentiate to reflect the Gaussian error model. sigma=1 after normalization, 0.4=1/sqrt(2pi)

					// Store fraction of (1 - probability-ratio) wrt  (1 - expected Pratio)
					diff2 = (diff2 - 1.) / (expected_Pratio - 1.);
#ifdef DEBUG
					DIRECT_MULTIDIM_ELEM(Maux, n) = diff2;
#endif
					if (diff2 > DIRECT_MULTIDIM_ELEM(Mccf_best, n))
					{
						DIRECT_MULTIDIM_ELEM(Mccf_best, n) = diff2;
						DIRECT_MULTIDIM_ELEM(Mpsi_best, n) = psi;
					}
				}
#ifdef DEBUG
				std::cerr << " Maux.computeMax()= " << Maux.computeMax() << std::endl;
				tt()=Maux;
				tt.write("Mccf.spi");
			    std::cerr << " Press any key to continue... "  << std::endl;
			    char c;
			    std::cin >> c;
#endif
			    is_first_psi = false;
#ifdef TIMING
	timer.toc(TIMING_B6);
#endif
			} // end for psi
#ifdef TIMING
	timer.toc(TIMING_B3);
#endif
#ifdef TIMING
	timer.tic(TIMING_B7);
#endif
			if (do_write_fom_maps && !autopick_helical_segments)
			{
				FileName fn_tmp;
				Image<RFLOAT> It;

				It() = Mccf_best;
				It.MDMainHeader.setValue(EMDL_IMAGE_STATS_MAX, expected_Pratio);  // Store expected_Pratio in the header of the image
				fn_tmp.compose(getOutputRootName(fn_mic)+"_"+fn_out+"_ref", iref,"_bestCCF.spi");
				It.write(fn_tmp);

				It() = Mpsi_best;
				fn_tmp.compose(getOutputRootName(fn_mic)+"_"+fn_out+"_ref", iref,"_bestPSI.spi");
				It.write(fn_tmp);

//				for (long int n=0; n<((Mccf_best).nzyxdim/10); n+=1)
//				{
//					std::cerr << DIRECT_MULTIDIM_ELEM(Mccf_best, n) << std::endl;
//				}
//				exit(0);
			} // end if do_write_fom_maps
#ifdef TIMING
			timer.toc(TIMING_B7);
#endif
		} // end if do_read_fom_maps
#ifdef TIMING
		timer.tic(TIMING_B8);
#endif
		if (autopick_helical_segments)
		{
			if (!do_read_fom_maps)
			{
				// Combine Mccf_best and Mpsi_best from all refs
				FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mccf_best)
				{
					RFLOAT new_ccf = DIRECT_MULTIDIM_ELEM(Mccf_best, n);
					RFLOAT old_ccf = DIRECT_MULTIDIM_ELEM(Mccf_best_combined, n);
					if (new_ccf > old_ccf)
					{
						DIRECT_MULTIDIM_ELEM(Mccf_best_combined, n) = new_ccf;
						if (do_amyloid)
							DIRECT_MULTIDIM_ELEM(Mpsi_best_combined, n) = DIRECT_MULTIDIM_ELEM(Mpsi_best, n);
						else
							DIRECT_MULTIDIM_ELEM(Mclass_best_combined, n) = iref;
					}
				}
			}
		}
		else
		{
			// Now that we have Mccf_best and Mpsi_best, get the peaks
			std::vector<Peak> my_ref_peaks;

			Mstddev.setXmippOrigin();
			Mmean.setXmippOrigin();
			Mccf_best.setXmippOrigin();
			Mpsi_best.setXmippOrigin();

			peakSearch(Mccf_best, Mpsi_best, Mstddev, Mmean, iref, my_skip_side, my_ref_peaks, scale);
			prunePeakClusters(my_ref_peaks, min_distance_pix, scale);
			peaks.insert(peaks.end(), my_ref_peaks.begin(), my_ref_peaks.end());  // append the peaks of this reference to all the other peaks
		}
#ifdef TIMING
	timer.toc(TIMING_B8);
#endif
	} // end for iref


	if (autopick_helical_segments)
	{
		RFLOAT thres = min_fraction_expected_Pratio;
		int peak_r_min = 1;
		std::vector<ccfPeak> ccf_peak_list;
		std::vector<std::vector<ccfPeak> > tube_coord_list, tube_track_list;
		std::vector<RFLOAT> tube_len_list;
		MultidimArray<RFLOAT> Mccfplot;

		if (do_write_fom_maps)
		{
			FileName fn_tmp;
			Image<RFLOAT> It_float;
			Image<int> It_int;

			It_float() = Mccf_best_combined;
			fn_tmp = getOutputRootName(fn_mic) + "_" + fn_out + "_combinedCCF.spi";
			It_float.write(fn_tmp);

			if (do_amyloid)
			{
				It_float() = Mpsi_best_combined;
				fn_tmp = getOutputRootName(fn_mic) + "_" + fn_out + "_combinedPSI.spi";
				It_float.write(fn_tmp);
			}
			else
			{
				It_int() = Mclass_best_combined;
				fn_tmp = getOutputRootName(fn_mic) + + "_" + fn_out + "_combinedCLASS.spi";
				It_int.write(fn_tmp);
			}

		} // end if do_write_fom_maps

		Mccf_best_combined.setXmippOrigin();
		Mclass_best_combined.setXmippOrigin();
		Mpsi_best_combined.setXmippOrigin();
		Mstddev2.setXmippOrigin();
		Mavg.setXmippOrigin();
		if (do_amyloid)
		{
			pickAmyloids(Mccf_best_combined, Mpsi_best_combined, Mstddev2, Mavg, thres, amyloid_max_psidiff, fn_mic, fn_out,
					(helical_tube_diameter / angpix), autopick_skip_side, scale);
		}
		else
		{
			pickCCFPeaks(Mccf_best_combined, Mstddev2, Mavg, Mclass_best_combined, thres, peak_r_min, (particle_diameter / angpix),
					ccf_peak_list, Mccfplot, my_skip_side, scale);
			extractHelicalTubes(ccf_peak_list, tube_coord_list, tube_len_list, tube_track_list,
					(particle_diameter / angpix), helical_tube_curvature_factor_max,
					(min_particle_distance / angpix), (helical_tube_diameter / angpix), scale);
			exportHelicalTubes(Mccf_best_combined, Mccfplot, Mclass_best_combined,
						tube_coord_list, tube_track_list, tube_len_list,
						fn_mic, fn_out,
						(particle_diameter / angpix),
						(helical_tube_length_min / angpix),
						my_skip_side, scale);
		}


		if ((do_write_fom_maps || do_read_fom_maps) && !do_amyloid)
		{
			FileName fn_tmp;
			Image<RFLOAT> It;

			It() = Mccfplot;
			fn_tmp =  getOutputRootName(fn_mic) + "_" + fn_out + "_combinedPLOT.spi";
			It.write(fn_tmp);
		}
	}
	else
	{
#ifdef TIMING
	timer.tic(TIMING_B9);
#endif
		//Now that we have done all references, prune the list again...
		prunePeakClusters(peaks, min_distance_pix, scale);
		// And remove all too close neighbours
		removeTooCloselyNeighbouringPeaks(peaks, min_distance_pix, scale);
		// Write out a STAR file with the coordinates
		MetaDataTable MDout;
		for (int ipeak =0; ipeak < peaks.size(); ipeak++)
		{
			MDout.addObject();
			MDout.setValue(EMDL_IMAGE_COORD_X, (RFLOAT)(peaks[ipeak].x) / scale);
			MDout.setValue(EMDL_IMAGE_COORD_Y, (RFLOAT)(peaks[ipeak].y) / scale);
			MDout.setValue(EMDL_PARTICLE_CLASS, peaks[ipeak].ref + 1); // start counting at 1
			MDout.setValue(EMDL_PARTICLE_AUTOPICK_FOM, peaks[ipeak].fom);
			MDout.setValue(EMDL_ORIENT_PSI, peaks[ipeak].psi);
		}
		FileName fn_tmp = getOutputRootName(fn_mic) + "_" + fn_out + ".star";
		MDout.write(fn_tmp);
#ifdef TIMING
	timer.toc(TIMING_B9);
#endif
	}
}

FileName AutoPicker::getOutputRootName(FileName fn_mic)
{
	FileName fn_pre, fn_jobnr, fn_post;
	decomposePipelineFileName(fn_mic, fn_pre, fn_jobnr, fn_post);
	return fn_odir + fn_post.withoutExtension();
}

void AutoPicker::calculateStddevAndMeanUnderMask(const MultidimArray<Complex > &_Fmic, const MultidimArray<Complex > &_Fmic2,
		MultidimArray<Complex > &_Fmsk, int nr_nonzero_pixels_mask, MultidimArray<RFLOAT> &_Mstddev, MultidimArray<RFLOAT> &_Mmean)
{

	MultidimArray<Complex > Faux, Faux2;
	MultidimArray<RFLOAT> Maux(workSize, workSize);
	FourierTransformer transformer;

	_Mstddev.initZeros(workSize, workSize);
	RFLOAT normfft = (RFLOAT)(micrograph_size * micrograph_size) / (RFLOAT)nr_nonzero_pixels_mask;

	// Calculate convolution of micrograph and mask, to get average under mask at all points
	Faux.resize(_Fmic);
#ifdef DEBUG
	Image<RFLOAT> tt;
#endif

	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Faux)
	{
		DIRECT_MULTIDIM_ELEM(Faux, n) = DIRECT_MULTIDIM_ELEM(_Fmic, n) * conj(DIRECT_MULTIDIM_ELEM(_Fmsk, n));
	}
	windowFourierTransform(Faux, Faux2, workSize);
	CenterFFTbySign(Faux2);
	transformer.inverseFourierTransform(Faux2, Maux);
	Maux *= normfft;
	_Mmean = Maux;

#ifdef DEBUG
	tt()=Maux;
	tt.write("Mavg_mic.spi");
#endif

	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(_Mstddev)
	{
		// store minus average-squared already in _Mstddev
		DIRECT_MULTIDIM_ELEM(_Mstddev, n) = -DIRECT_MULTIDIM_ELEM(Maux, n) * DIRECT_MULTIDIM_ELEM(Maux, n);
	}

	// Calculate convolution of micrograph-squared and mask
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Faux)
	{
		DIRECT_MULTIDIM_ELEM(Faux, n) = DIRECT_MULTIDIM_ELEM(_Fmic2, n) * conj(DIRECT_MULTIDIM_ELEM(_Fmsk, n));
	}
	windowFourierTransform(Faux, Faux2, workSize);
	CenterFFTbySign(Faux2);
	transformer.inverseFourierTransform(Faux2, Maux);

	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(_Mstddev)
	{
		// we already stored minus average-squared in _Mstddev
		DIRECT_MULTIDIM_ELEM(_Mstddev, n) += normfft * DIRECT_MULTIDIM_ELEM(Maux, n);
		if (DIRECT_MULTIDIM_ELEM(_Mstddev, n) > (RFLOAT)1E-10)
			DIRECT_MULTIDIM_ELEM(_Mstddev, n) = sqrt(DIRECT_MULTIDIM_ELEM(_Mstddev, n) );
		else
			DIRECT_MULTIDIM_ELEM(_Mstddev, n) = 1.;
	}

#ifdef DEBUG
	tt()=_Mstddev;
	tt.write("Msig_mic.spi");
#endif
}

void AutoPicker::peakSearch(const MultidimArray<RFLOAT> &Mfom, const MultidimArray<RFLOAT> &Mpsi, const MultidimArray<RFLOAT> &Mstddev, const MultidimArray<RFLOAT> &Mmean, int iref,
		int skip_side, std::vector<Peak> &peaks, float scale)
{

	peaks.clear();
	Peak peak;
	peak.ref = iref;

	skip_side = (int)((float)skip_side*scale);

	// Skip the pixels along the side of the micrograph!
	// At least 1, so dont have to check for the borders!
	skip_side = XMIPP_MAX(1, skip_side);
	for (int i = FIRST_XMIPP_INDEX((int)((float)micrograph_ysize*scale)) + skip_side; i <= LAST_XMIPP_INDEX((int)((float)micrograph_ysize*scale)) - skip_side; i++)
	{
		for (int j = FIRST_XMIPP_INDEX((int)((float)micrograph_xsize*scale)) + skip_side; j <= LAST_XMIPP_INDEX((int)((float)micrograph_xsize*scale)) - skip_side; j++)
		{

			RFLOAT myval = A2D_ELEM(Mfom, i, j);
			// check if this element is above the threshold
			if (myval  >= min_fraction_expected_Pratio)
			{

				// Only check stddev in the noise areas if max_stddev_noise is positive!
				if (max_stddev_noise > 0. && A2D_ELEM(Mstddev, i, j) > max_stddev_noise)
					continue;
				if (min_avg_noise > -900. && A2D_ELEM(Mmean, i, j) < min_avg_noise)
					continue;

				if (scale < 1.)
				{
					// When we use shrink, then often peaks aren't 5 pixels big anymore....
					if (A2D_ELEM(Mfom, i-1, j) > myval )
						continue;
					if (A2D_ELEM(Mfom, i+1, j) > myval )
						continue;
					if (A2D_ELEM(Mfom, i, j-1) > myval )
						continue;
					if (A2D_ELEM(Mfom, i, j+1) > myval )
						continue;
				}
				else
				{
					// This is a peak if all four neighbours are also above the threshold, AND have lower values than myval
					if (A2D_ELEM(Mfom, i-1, j) < min_fraction_expected_Pratio || A2D_ELEM(Mfom, i-1, j) > myval )
						continue;
					if (A2D_ELEM(Mfom, i+1, j) < min_fraction_expected_Pratio || A2D_ELEM(Mfom, i+1, j) > myval )
						continue;
					if (A2D_ELEM(Mfom, i, j-1) < min_fraction_expected_Pratio || A2D_ELEM(Mfom, i, j-1) > myval )
						continue;
					if (A2D_ELEM(Mfom, i, j+1) < min_fraction_expected_Pratio || A2D_ELEM(Mfom, i, j+1) > myval )
						continue;
				}
				peak.x = j - FIRST_XMIPP_INDEX((int)((float)micrograph_xsize*scale));
				peak.y = i - FIRST_XMIPP_INDEX((int)((float)micrograph_ysize*scale));
				peak.psi = A2D_ELEM(Mpsi, i, j);
				peak.fom = A2D_ELEM(Mfom, i, j);
				peak.relative_fom = myval;
				peaks.push_back(peak);
			}
		}
	}

}

void AutoPicker::prunePeakClusters(std::vector<Peak> &peaks, int min_distance, float scale)
{
	const size_t N = peaks.size();
	if (N == 0)
		return;

	const float mind2 = ((float)min_distance * (float)min_distance) * scale * scale;
	const float prad2 = (float)(particle_radius2) * scale * scale;
	const double cell = (prad2 > 0.f) ? (std::max(1.0, std::sqrt(static_cast<double>(prad2))) * (1.0 + 1e-6)) : 1.0;

	// Build spatial hash grid storing peak indices in ascending original index order
	auto makeCellKey = [](int64_t cx, int64_t cy) -> uint64_t {
		return (static_cast<uint64_t>(static_cast<uint32_t>(cx)) << 32) |
		        static_cast<uint64_t>(static_cast<uint32_t>(cy));
	};

	std::unordered_map<uint64_t, std::vector<int> > grid;
	if (prad2 > 0.f)
	{
		grid.reserve(N);
		for (size_t i = 0; i < N; i++)
		{
			const int64_t cx = static_cast<int64_t>(std::floor(static_cast<double>(peaks[i].x) / cell));
			const int64_t cy = static_cast<int64_t>(std::floor(static_cast<double>(peaks[i].y) / cell));
			grid[makeCellKey(cx, cy)].push_back((int)i);
		}
	}

	std::vector<uint8_t> visited(N, 0);
	std::vector<Peak> pruned_peaks;
	pruned_peaks.reserve(N);
	std::vector<int> cluster_idx;
	std::vector<int> neighbors;
	std::vector<Peak> cluster;

	// Start BFS in ascending unvisited original index, sorting each vertex's newly discovered
	// neighbors by original index before pushing to cluster (100% bit-exact tie-breaking!).
	for (size_t seed = 0; seed < N; seed++)
	{
		if (visited[seed])
			continue;
		visited[seed] = 1;
		cluster_idx.clear();
		cluster_idx.push_back((int)seed);

		if (prad2 > 0.f)
		{
			for (size_t qpos = 0; qpos < cluster_idx.size(); qpos++)
			{
				const int u = cluster_idx[qpos];
				const int my_x = peaks[(size_t)u].x;
				const int my_y = peaks[(size_t)u].y;
				const int64_t cx = static_cast<int64_t>(std::floor(static_cast<double>(my_x) / cell));
				const int64_t cy = static_cast<int64_t>(std::floor(static_cast<double>(my_y) / cell));

				neighbors.clear();
				for (int64_t oy = -1; oy <= 1; oy++)
				{
					for (int64_t ox = -1; ox <= 1; ox++)
					{
						auto it = grid.find(makeCellKey(cx + ox, cy + oy));
						if (it == grid.end())
							continue;
						const std::vector<int> &bucket = it->second;
						for (size_t b = 0; b < bucket.size(); b++)
						{
							const int v = bucket[b];
							if (visited[(size_t)v])
								continue;
							const float dx = (float)(my_x - peaks[(size_t)v].x);
							const float dy = (float)(my_y - peaks[(size_t)v].y);
							if (dx * dx + dy * dy < prad2)
							{
								visited[(size_t)v] = 1;
								neighbors.push_back(v);
							}
						}
					}
				}
				if (neighbors.size() > 1)
					std::sort(neighbors.begin(), neighbors.end());
				cluster_idx.insert(cluster_idx.end(), neighbors.begin(), neighbors.end());
			}
		}

		cluster.resize(cluster_idx.size());
		for (size_t k = 0; k < cluster_idx.size(); k++)
			cluster[k] = peaks[(size_t)cluster_idx[k]];

		// Repeatedly extract highest-relative_fom peak and compact remaining in-place
		while (!cluster.empty())
		{
			RFLOAT best_relative_fom = -1.;
			Peak bestpeak = cluster[0];
			for (size_t iclus = 0; iclus < cluster.size(); iclus++)
			{
				if (cluster[iclus].relative_fom > best_relative_fom)
				{
					best_relative_fom = cluster[iclus].relative_fom;
					bestpeak = cluster[iclus];
				}
			}

			pruned_peaks.push_back(bestpeak);

			// In-place compaction preserving exact relative order
			size_t write = 0;
			for (size_t iclus = 0; iclus < cluster.size(); iclus++)
			{
				const float dx = (float)(cluster[iclus].x - bestpeak.x);
				const float dy = (float)(cluster[iclus].y - bestpeak.y);
				if (!(dx * dx + dy * dy < mind2))
				{
					if (write != iclus)
						cluster[write] = cluster[iclus];
					write++;
				}
			}
			cluster.resize(write);
		}
	}

	peaks.swap(pruned_peaks);
}

void AutoPicker::removeTooCloselyNeighbouringPeaks(std::vector<Peak> &peaks, int min_distance, float scale)
{
	const size_t N = peaks.size();
	if (N == 0)
		return;

	const float mind2 = ((float)min_distance * (float)min_distance) * scale * scale;
	if (!(9999999999.f > mind2))
	{
		peaks.clear();
		return;
	}
	if (N == 1 || mind2 < 0.f)
		return;

	const double cell = std::max(1.0, std::sqrt(static_cast<double>(mind2))) * (1.0 + 1e-6);

	auto makeCellKey = [](int64_t cx, int64_t cy) -> uint64_t {
		return (static_cast<uint64_t>(static_cast<uint32_t>(cx)) << 32) |
		        static_cast<uint64_t>(static_cast<uint32_t>(cy));
	};

	std::unordered_map<uint64_t, std::vector<int> > grid;
	grid.reserve(N);
	for (size_t i = 0; i < N; i++)
	{
		const int64_t cx = static_cast<int64_t>(std::floor(static_cast<double>(peaks[i].x) / cell));
		const int64_t cy = static_cast<int64_t>(std::floor(static_cast<double>(peaks[i].y) / cell));
		grid[makeCellKey(cx, cy)].push_back((int)i);
	}

	// Non-cascading check: keep peak i iff NO other peak j != i has (float)(dx^2 + dy^2) <= mind2
	std::vector<Peak> pruned_peaks;
	pruned_peaks.reserve(N);
	for (size_t i = 0; i < N; i++)
	{
		const int my_x = peaks[i].x;
		const int my_y = peaks[i].y;
		const int64_t cx = static_cast<int64_t>(std::floor(static_cast<double>(my_x) / cell));
		const int64_t cy = static_cast<int64_t>(std::floor(static_cast<double>(my_y) / cell));
		bool has_close = false;
		for (int64_t oy = -1; oy <= 1 && !has_close; oy++)
		{
			for (int64_t ox = -1; ox <= 1 && !has_close; ox++)
			{
				auto it = grid.find(makeCellKey(cx + ox, cy + oy));
				if (it == grid.end())
					continue;
				const std::vector<int> &bucket = it->second;
				for (size_t b = 0; b < bucket.size(); b++)
				{
					const int j = bucket[b];
					if (j == (int)i)
						continue;
					const int dx = peaks[(size_t)j].x - my_x;
					const int dy = peaks[(size_t)j].y - my_y;
					const int d2 = dx * dx + dy * dy;
					if ((float)d2 <= mind2)
					{
						has_close = true;
						break;
					}
				}
			}
		}
		if (!has_close)
			pruned_peaks.push_back(peaks[i]);
	}

	peaks.swap(pruned_peaks);
}

int AutoPicker::largestPrime(int query)
{
	int i(2), primeF(query);
	while (i*i<=primeF)
	{
		if(primeF%i!=0)
			i+=1;
		else
			primeF /= i;
	}
	return primeF;
}

int AutoPicker::getGoodFourierDims(int requestedSizeRealX, int lim)
{

	if (!do_optimise_scale)
		return requestedSizeRealX;

	int inputPrimeF =XMIPP_MAX(largestPrime(requestedSizeRealX),largestPrime(requestedSizeRealX/2+1));
	if(inputPrimeF<=LARGEST_ACCEPTABLE_PRIME)
	{
		if (verb > 0)
			std::cout << " + Will use micrographs scaled to " << requestedSizeRealX << " pixels as requested. The largest prime factor in FFTs is " << inputPrimeF << std::endl;
		return requestedSizeRealX;
	}

	int S_up = LARGEST_ACCEPTABLE_PRIME;
	int S_down = LARGEST_ACCEPTABLE_PRIME;

	// Search upwards - can take a long time if unlucky and/or small LARGEST_ACCEPTABLE_PRIME
	int currentU = requestedSizeRealX;
	S_up = 			 largestPrime(currentU);
	S_up = XMIPP_MAX(largestPrime(currentU/2+1),S_up);
	while(S_up>=LARGEST_ACCEPTABLE_PRIME  && currentU<=(lim+2))
	{
		currentU += 2;
		S_up = 			 largestPrime(currentU);
		S_up = XMIPP_MAX(largestPrime(currentU/2+1),S_up);
	}


	// Search downwards - guaranteed to find in reasonable time
	int currentD = requestedSizeRealX;
	S_down = 		   largestPrime(currentD);
	S_down = XMIPP_MAX(largestPrime(currentD/2+1),S_down);
	while(S_down>=LARGEST_ACCEPTABLE_PRIME)
	{
		currentD -= 2;
		S_down = 		   largestPrime(currentD);
		S_down = XMIPP_MAX(largestPrime(currentD/2+1),S_down);
	}


	if (verb > 0)
	{
		std::cout << " + WARNING: Requested rescale of micrographs is " << requestedSizeRealX << " pixels. The largest prime factor in FFTs is " << inputPrimeF << std::endl;
	}
	if((currentU-requestedSizeRealX)>(requestedSizeRealX-currentD) || (currentU>lim))
	{
		if (verb > 0)
		{
			std::cout << " + WARNING: Will change rescaling of micrographs to " << currentD << " pixels, because the prime factor then becomes " <<  S_down << std::endl;
			std::cout << " + WARNING: add --skip_optimise_scale to your autopick command to prevent rescaling " << std::endl;
		}
		return currentD;
	}
	else
	{
		if (verb > 0)
		{
			std::cout << " + WARNING: Will change rescaling of micrographs to " << currentU << " pixels, because the prime factor then becomes " <<  S_up << std::endl;
			std::cout << " + WARNING: add --skip_optimise_scale to your autopick command to prevent rescaling " << std::endl;
		}
		return currentU;
	}

}
