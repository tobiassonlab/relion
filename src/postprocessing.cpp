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

#include "src/postprocessing.h"
#ifdef _CUDA_ENABLED
#include "src/acc/cuda/cuda_postprocess.h"
#include "src/acc/cuda/cuda_mask_create.h"
#include "src/acc/cuda/cuda_reconstruct.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace
{

inline void multiplyInPlaceOmp(MultidimArray<RFLOAT> &dst, const MultidimArray<RFLOAT> &mask)
{
	const long int ntot = NZYXSIZE(dst);
	RFLOAT *d = MULTIDIM_ARRAY(dst);
	const RFLOAT *m = MULTIDIM_ARRAY(mask);
	const bool use_omp = (ntot > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	#pragma omp parallel for schedule(static) if(use_omp)
	for (long int n = 0; n < ntot; n++)
		d[n] *= m[n];
}

inline void averageComplexOmp(const MultidimArray<Complex> &A, const MultidimArray<Complex> &B, MultidimArray<Complex> &out)
{
	out.reshape(A);
	const long int ntot = NZYXSIZE(A);
	const Complex *pa = MULTIDIM_ARRAY(A);
	const Complex *pb = MULTIDIM_ARRAY(B);
	Complex *po = MULTIDIM_ARRAY(out);
	const bool use_omp = (ntot > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	#pragma omp parallel for schedule(static) if(use_omp)
	for (long int n = 0; n < ntot; n++)
	{
		po[n].real = static_cast<RFLOAT>(0.5) * (pa[n].real + pb[n].real);
		po[n].imag = static_cast<RFLOAT>(0.5) * (pa[n].imag + pb[n].imag);
	}
}

#ifdef RELION_SINGLE_PRECISION
using RelionFftwPlan = fftwf_plan;
using RelionFftwComplex = fftwf_complex;
#else
using RelionFftwPlan = fftw_plan;
using RelionFftwComplex = fftw_complex;
#endif

template <typename T>
struct FftwAlignedBuf
{
	T *ptr = nullptr;
	size_t count = 0;

	FftwAlignedBuf() = default;
	explicit FftwAlignedBuf(size_t n) { alloc(n); }
	~FftwAlignedBuf() { free(); }
	FftwAlignedBuf(const FftwAlignedBuf &) = delete;
	FftwAlignedBuf &operator=(const FftwAlignedBuf &) = delete;
	FftwAlignedBuf(FftwAlignedBuf &&o) noexcept : ptr(o.ptr), count(o.count)
	{
		o.ptr = nullptr;
		o.count = 0;
	}
	FftwAlignedBuf &operator=(FftwAlignedBuf &&o) noexcept
	{
		if (this != &o)
		{
			free();
			ptr = o.ptr;
			count = o.count;
			o.ptr = nullptr;
			o.count = 0;
		}
		return *this;
	}

	void alloc(size_t n)
	{
		free();
		if (n > 0)
		{
#ifdef RELION_SINGLE_PRECISION
			ptr = static_cast<T *>(fftwf_malloc(n * sizeof(T)));
#else
			ptr = static_cast<T *>(fftw_malloc(n * sizeof(T)));
#endif
			if (!ptr)
				REPORT_ERROR("Postprocessing: fftw_malloc failed!");
			count = n;
		}
	}

	void free()
	{
		if (ptr)
		{
#ifdef RELION_SINGLE_PRECISION
			fftwf_free(ptr);
#else
			fftw_free(ptr);
#endif
			ptr = nullptr;
			count = 0;
		}
	}
};

struct PrunedFft1DPlans
{
	int N = 0;
	RelionFftwPlan plan_r2c_x = nullptr;
	RelionFftwPlan plan_c2c_fwd = nullptr;
	RelionFftwPlan plan_c2c_bwd = nullptr;
	RelionFftwPlan plan_c2r_x = nullptr;

	PrunedFft1DPlans() = default;
	~PrunedFft1DPlans() { destroy(); }
	PrunedFft1DPlans(const PrunedFft1DPlans &) = delete;
	PrunedFft1DPlans &operator=(const PrunedFft1DPlans &) = delete;

	void create(int box_n)
	{
		destroy();
		N = box_n;
		const int H = N / 2 + 1;
		FftwAlignedBuf<RFLOAT> dummy_r(static_cast<size_t>(N));
		FftwAlignedBuf<RelionFftwComplex> dummy_c1(static_cast<size_t>(std::max(N, H)));
		FftwAlignedBuf<RelionFftwComplex> dummy_c2(static_cast<size_t>(std::max(N, H)));

		#pragma omp critical(FourierTransformer_fftw_plan)
		{
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
			const int saved_threads = FourierTransformer::getFftwPlanThreads();
			if (saved_threads != 1)
			{
#ifdef RELION_SINGLE_PRECISION
				fftwf_plan_with_nthreads(1);
#else
				fftw_plan_with_nthreads(1);
#endif
			}
#endif
#ifdef RELION_SINGLE_PRECISION
			plan_r2c_x   = fftwf_plan_dft_r2c_1d(N, dummy_r.ptr, dummy_c1.ptr, FFTW_ESTIMATE);
			plan_c2c_fwd = fftwf_plan_dft_1d(N, dummy_c1.ptr, dummy_c2.ptr, FFTW_FORWARD, FFTW_ESTIMATE);
			plan_c2c_bwd = fftwf_plan_dft_1d(N, dummy_c1.ptr, dummy_c2.ptr, FFTW_BACKWARD, FFTW_ESTIMATE);
			plan_c2r_x   = fftwf_plan_dft_c2r_1d(N, dummy_c1.ptr, dummy_r.ptr, FFTW_ESTIMATE);
#else
			plan_r2c_x   = fftw_plan_dft_r2c_1d(N, dummy_r.ptr, dummy_c1.ptr, FFTW_ESTIMATE);
			plan_c2c_fwd = fftw_plan_dft_1d(N, dummy_c1.ptr, dummy_c2.ptr, FFTW_FORWARD, FFTW_ESTIMATE);
			plan_c2c_bwd = fftw_plan_dft_1d(N, dummy_c1.ptr, dummy_c2.ptr, FFTW_BACKWARD, FFTW_ESTIMATE);
			plan_c2r_x   = fftw_plan_dft_c2r_1d(N, dummy_c1.ptr, dummy_r.ptr, FFTW_ESTIMATE);
#endif
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
			if (saved_threads != 1)
			{
#ifdef RELION_SINGLE_PRECISION
				fftwf_plan_with_nthreads(saved_threads);
#else
				fftw_plan_with_nthreads(saved_threads);
#endif
			}
#endif
		}

		if (!plan_r2c_x || !plan_c2c_fwd || !plan_c2c_bwd || !plan_c2r_x)
			REPORT_ERROR("Postprocessing::run_locres ERROR: Failed to create 1D FFTW plans!");
	}

	void destroy()
	{
		if (!plan_r2c_x && !plan_c2c_fwd && !plan_c2c_bwd && !plan_c2r_x)
			return;
		#pragma omp critical(FourierTransformer_fftw_plan)
		{
#ifdef RELION_SINGLE_PRECISION
			if (plan_r2c_x)   { fftwf_destroy_plan(plan_r2c_x);   plan_r2c_x = nullptr; }
			if (plan_c2c_fwd) { fftwf_destroy_plan(plan_c2c_fwd); plan_c2c_fwd = nullptr; }
			if (plan_c2c_bwd) { fftwf_destroy_plan(plan_c2c_bwd); plan_c2c_bwd = nullptr; }
			if (plan_c2r_x)   { fftwf_destroy_plan(plan_c2r_x);   plan_c2r_x = nullptr; }
#else
			if (plan_r2c_x)   { fftw_destroy_plan(plan_r2c_x);   plan_r2c_x = nullptr; }
			if (plan_c2c_fwd) { fftw_destroy_plan(plan_c2c_fwd); plan_c2c_fwd = nullptr; }
			if (plan_c2c_bwd) { fftw_destroy_plan(plan_c2c_bwd); plan_c2c_bwd = nullptr; }
			if (plan_c2r_x)   { fftw_destroy_plan(plan_c2r_x);   plan_c2r_x = nullptr; }
#endif
		}
		N = 0;
	}
};

inline void execR2C1D(RelionFftwPlan p, RFLOAT *in, RelionFftwComplex *out)
{
#ifdef RELION_SINGLE_PRECISION
	fftwf_execute_dft_r2c(p, in, out);
#else
	fftw_execute_dft_r2c(p, in, out);
#endif
}

inline void execC2C1D(RelionFftwPlan p, RelionFftwComplex *in, RelionFftwComplex *out)
{
#ifdef RELION_SINGLE_PRECISION
	fftwf_execute_dft(p, in, out);
#else
	fftw_execute_dft(p, in, out);
#endif
}

inline void execC2R1D(RelionFftwPlan p, RelionFftwComplex *in, RFLOAT *out)
{
#ifdef RELION_SINGLE_PRECISION
	fftwf_execute_dft_c2r(p, in, out);
#else
	fftw_execute_dft_c2r(p, in, out);
#endif
}

inline int exactIntSqrtLess(long long limit)
{
	if (limit <= 0)
		return -1;
	int r = static_cast<int>(std::sqrt(static_cast<double>(limit - 1)));
	while (static_cast<long long>(r + 1) * static_cast<long long>(r + 1) < limit)
		r++;
	while (r >= 0 && static_cast<long long>(r) * static_cast<long long>(r) >= limit)
		r--;
	return r;
}

inline int exactIntSqrtLeq(long long limit)
{
	if (limit < 0)
		return -1;
	int r = static_cast<int>(std::sqrt(static_cast<double>(limit)));
	while (static_cast<long long>(r + 1) * static_cast<long long>(r + 1) <= limit)
		r++;
	while (r >= 0 && static_cast<long long>(r) * static_cast<long long>(r) > limit)
		r--;
	return r;
}

} // anonymous namespace

void Postprocessing::read(int argc, char **argv)
{
	parser.setCommandLine(argc, argv);
	int gen_section = parser.addSection("General options");
	fn_I1 = parser.getOption("--i", "Input name of half1, e.g. run_half1_class001_unfil.mrc", "");
	fn_I2 = parser.getOption("--i2", "Input name of half2, (default replaces half1 from --i with half2)", "");
	fn_OS = parser.getOption("--ios", "Input tomo optimiser set file. It is used to set --i if not provided. Updated output optimiser set is created.", "");
	fn_out = parser.getOption("--o", "Output rootname", "postprocess");
	angpix = textToFloat(parser.getOption("--angpix", "Pixel size in Angstroms", "-1"));
	write_halfmaps = parser.checkOption("--half_maps", "Write post-processed half maps for validation");
	mtf_angpix  = textToFloat(parser.getOption("--mtf_angpix", "Pixel size in the original micrographs/movies (in Angstroms)", "-1."));
	molweight = textToFloat(parser.getOption("--molweight", "Molecular weight (in kDa) of ordered protein mass", "-1"));

	int mask_section = parser.addSection("Masking options");
	do_auto_mask = parser.checkOption("--auto_mask", "Perform Neon automated solvent masking directly from the half-maps");
	auto_mask_lowpass = textToFloat(parser.getOption("--automask_lowpass", "Low-pass filter (A) for Neon automated solvent masking", "15."));
	auto_mask_extend_A = textToFloat(parser.getOption("--automask_extend", "Extend binary auto-mask by this many Angstroms", "6."));
	auto_mask_edge_A = textToFloat(parser.getOption("--automask_edge", "Width of raised-cosine soft mask edge for auto-mask (in Angstroms)", "12."));
	auto_mask_thresh = textToFloat(parser.getOption("--automask_threshold", "Optional manual density threshold on low-pass map for auto-mask (<0: automatic)", "-1."));
	ini_mask_density_threshold = textToFloat(parser.getOption("--inimask_threshold", "Legacy density threshold option (prefer --automask_threshold)", "-1."));
	extend_ini_mask = textToFloat(parser.getOption("--extend_inimask", "Legacy extend in pixels (prefer --automask_extend in Angstroms)", "-1."));
	width_soft_mask_edge  = textToFloat(parser.getOption("--width_mask_edge", "Legacy soft edge in pixels (prefer --automask_edge in Angstroms)", "-1."));
	fn_mask = parser.getOption("--mask", "Filename of a user-provided mask (1=protein, 0=solvent, all values in range [0,1])", "");
	force_mask = parser.checkOption("--force_mask", "Use the mask even when the masked resolution is worse than the unmasked resolution");

	int sharp_section = parser.addSection("Sharpening options");
	fn_mtf = parser.getOption("--mtf", "User-provided STAR-file with the MTF-curve of the detector", "");
	do_auto_bfac = parser.checkOption("--auto_bfac", "Perform automated B-factor determination (Rosenthal and Henderson, 2003)");
	fit_minres = textToFloat(parser.getOption("--autob_lowres", "Lowest resolution (in A) to include in fitting of the B-factor", "10."));
	fit_maxres = textToFloat(parser.getOption("--autob_highres", "Highest resolution (in A) to include in fitting of the B-factor", "0."));
	adhoc_bfac =  textToFloat(parser.getOption("--adhoc_bfac", "User-provided B-factor (in A^2) for map sharpening, e.g. -400", "0."));

	int filter_section = parser.addSection("Filtering options");
	do_fsc_weighting = !parser.checkOption("--skip_fsc_weighting", "Do not use FSC-weighting (Rosenthal and Henderson, 2003) in the sharpening process");
	// include low-pass filter option in the program? This could be useful for structurally heterogeneous reconstructions (instead of FSC-weighting)
	low_pass_freq = textToFloat(parser.getOption("--low_pass", "Resolution (in Angstroms) at which to low-pass filter the final map (0: disable, negative: resolution at FSC=0.143)", "0"));

	int locres_section = parser.addSection("Local-resolution options");
	do_locres = parser.checkOption("--locres", "Perform local resolution estimation");
	locres_sampling = textToFloat(parser.getOption("--locres_sampling", "Sampling rate (in Angstroms) with which to sample the local-resolution map", "25."));
	locres_maskrad = textToFloat(parser.getOption("--locres_maskrad", "Radius (in A) of spherical mask for local-resolution map (default = 0.5*sampling)", "-1"));
	locres_edgwidth = textToFloat(parser.getOption("--locres_edgwidth", "Width of soft edge (in A) on masks for local-resolution map (default = sampling)", "-1"));
	locres_randomize_fsc = textToFloat(parser.getOption("--locres_randomize_at", "Randomize phases from this resolution (in A)", "25."));
	locres_minres = textToFloat(parser.getOption("--locres_minres", "Lowest local resolution allowed (in A)", "50."));

	int expert_section = parser.addSection("Expert options");
	do_ampl_corr = parser.checkOption("--ampl_corr", "Perform amplitude correlation and DPR, also re-normalize amplitudes for non-uniform angular distributions");
	randomize_fsc_at = textToFloat(parser.getOption("--randomize_at_fsc", "Randomize phases from the resolution where FSC drops below this value", "0.8"));
	randomize_at_A  = textToFloat(parser.getOption("--randomize_at_A", "Randomize phases from this resolution (in A) onwards (if positive)", "-1"));
	filter_edge_width = textToInteger(parser.getOption("--filter_edge_width", "Width of the raised cosine on the low-pass filter edge (in resolution shells)", "2"));
	do_interpolate = parser.checkOption("--interpolate", "Interpolate the FSC to obtain an additional, more precise resolution estimate");
	verb = textToInteger(parser.getOption("--verb", "Verbosity", "1"));
	nr_threads = textToInteger(parser.getOption("--j", "Number of CPU threads for parallel post-processing and FFTW", "1"));
	if (nr_threads < 1)
		nr_threads = 1;
	do_gpu = parser.checkOption("--gpu", "Use available GPU resources for exact-FP64 post-processing / local resolution (optional device ids: \"\", \"0\", \"0:1\")");
	gpu_ids = parser.getOption("--gpu", "Device ids for GPU acceleration (e.g. \"\", \"0\", \"0:1\")", "default");
	free_gpu_memory_mb = textToDouble(parser.getOption("--free_gpu_memory", "GPU device memory (in Mb) to leave free after allocation", "0"));
	if (!std::isfinite(free_gpu_memory_mb) || free_gpu_memory_mb < 0.0 || free_gpu_memory_mb > 1e12)
		REPORT_ERROR("Postprocessing::read ERROR: Invalid --free_gpu_memory value.");
	min_free_gpu_bytes = static_cast<size_t>(free_gpu_memory_mb * 1024.0 * 1024.0);
	int random_seed = textToInteger(parser.getOption("--random_seed", "Seed for random number generator (negative value for truly random)", "0"));

	init_random_generator(random_seed);

	// Check for errors in the command-line option
	if (parser.checkForErrors())
		REPORT_ERROR("Errors encountered on the command line (see above), exiting...");

	relionInitCpuThreading(nr_threads);
}

void Postprocessing::usage()
{
	parser.writeUsage(std::cout);
}

void Postprocessing::clear()
{
	fn_I1 = fn_I2 = fn_OS = "";
	fn_out="postprocess";
	angpix = 1.;
	mtf_angpix = 1.;
	do_auto_mask = false;
	auto_mask_lowpass = 15.;
	auto_mask_extend_A = 6.;
	auto_mask_edge_A = 12.;
	auto_mask_thresh = -1.;
	write_halfmaps = false;
	ini_mask_density_threshold = -1.;
	extend_ini_mask = -1.;
	width_soft_mask_edge = -1.;
	fn_mask = "";
	frac_solvent_mask = 0.;
	frac_molweight = 0.;
	molweight = -1.;
	molweight_frommask = 0.;
	force_mask = false;
	do_locres = false;
	locres_sampling = 25.;
	locres_maskrad = -1.;
	locres_edgwidth = -1.;
	locres_randomize_fsc = 25.;
	locres_minres = 50.;
	fn_mtf = "";
	do_auto_bfac = false;
	do_mask = false;
	fit_minres = 10.;
	fit_maxres = 0.;
	adhoc_bfac = 0.;
	do_fsc_weighting = true;
	low_pass_freq = 0.;
	randomize_fsc_at = 0.8;
	randomize_at_A = -1.;
	filter_edge_width = 2;
	randomize_at = 0;
	do_interpolate = false;
	global_intercept = global_slope = global_corr_coeff = global_bfactor = 0.;
	global_resol = fract_resol = 999.;
	verb = 1;
	do_ampl_corr = false;
	nr_threads = 1;
	do_gpu = false;
	gpu_ids = "default";
	free_gpu_memory_mb = 0.;
	min_free_gpu_bytes = 0;
	box_x = box_y = box_z = 0;
}

void Postprocessing::initialise()
{
	// Check if input is a tomo optimisation set file
	if (fn_OS != "")
	{
		optimisationSet.read(fn_OS);

		if (fn_I1 == "")
		{
			if (!optimisationSet.getValue(EMDL_TOMO_REFERENCE_MAP_1_FILE_NAME, fn_I1) ||
				!optimisationSet.getValue(EMDL_TOMO_REFERENCE_MAP_2_FILE_NAME, fn_I2))
				REPORT_ERROR("No halfmap filenames were found in file " + fn_OS);
		}
		else
		{
			if (fn_I2 == "" && !fn_I1.getTheOtherHalf(fn_I2))
				REPORT_ERROR("The input filename does not contain 'half1' or 'half2'");

			optimisationSet.setValue(EMDL_TOMO_REFERENCE_MAP_1_FILE_NAME, fn_I1);
			optimisationSet.setValue(EMDL_TOMO_REFERENCE_MAP_2_FILE_NAME, fn_I2);
		}
	}
	else if (fn_I1 != "") // Read in the input maps
	{
		if (fn_I2 == "" && !fn_I1.getTheOtherHalf(fn_I2))
			REPORT_ERROR("The input filename does not contain 'half1' or 'half2'");
	}
	else
	{
		REPORT_ERROR("Input file is missing. Provide, at least, --i or --ios input.");
	}

	if (verb > 0)
	{
		std::cout <<"== Reading input half-reconstructions: " <<std::endl;
		std::cout.width(35); std::cout << std::left <<"  + half1-map: "; std::cout << fn_I1 << std::endl;
		std::cout.width(35); std::cout << std::left <<"  + half2-map: "; std::cout << fn_I2 << std::endl;
	}

    // Check if output directory exists, otherwise create it
    if (fn_out.contains("/"))
    {
        FileName fn_dir = fn_out.beforeLastOf("/");
        if (!exists(fn_dir)) mktree(fn_dir);
    }


	I1.read(fn_I1);
	I2.read(fn_I2);
	I1().setXmippOrigin();
	I2().setXmippOrigin();

	if (!I1().sameShape(I2()))
	{
		std::cerr << " Size of half1 map: "; I1().printShape(std::cerr); std::cerr << std::endl;
		std::cerr << " Size of half2 map: "; I2().printShape(std::cerr); std::cerr << std::endl;
		REPORT_ERROR("Postprocessing::initialise ERROR: The two half reconstructions are not of the same size!");
	}

	// Cache box dimensions once so freeing I1() never divides by zero
	box_x = XSIZE(I1());
	box_y = YSIZE(I1());
	box_z = ZSIZE(I1());

	if (angpix <= 0)
	{
		angpix = I1.samplingRateX();
		std::cerr << "WARNING: You did not specify --angpix. The pixel size in the image header, " << angpix << " A/px, is used." << std::endl;
	}

	if (mtf_angpix < 0.)
	{
		if (verb > 0) std::cout << " + --mtf_angpix was not provided, assuming pixel size in raw micrographs is the same as in particles, " << angpix << " A/px." << std::endl;
		mtf_angpix = angpix;
	}

	// Calculate what fraction of voxels in the box is protein according to the expected ordered molecular weight
	// Protein density is 1.35 g/cm^3, Nav=6.022 E+23, so protein volume = (MW /0.81 Da) A^3
	// 47.6% is volume of sphere relative to box
	if (molweight > 0.)
	{
		frac_molweight = 0.476 * std::pow(box_x * angpix, 3) * 0.81 / ( molweight*1000) ;
		if (verb > 0)
		{
			std::cout.width(35); std::cout << std::left   << "  + ordered molecular weight (kDa): "; std::cout  << molweight <<std::endl;
			std::cout.width(35); std::cout << std::left   << "  + fraction f (molweight based): "; std::cout  << frac_molweight <<std::endl;
		}
	}

	if (do_locres)
	{
		if (locres_maskrad < 0.0)
			locres_maskrad = 0.5*locres_sampling;
		if (locres_edgwidth < 0.0)
			locres_edgwidth = locres_sampling;

		if (fn_mask != "" && verb > 0)
			std::cerr << " WARNING: --mask is used only to make a histogram of local resolutions; it is not used for local resolution calculation itself." << std::endl;
		if (do_auto_bfac)
			REPORT_ERROR("Postprocessing::initialise ERROR: for --locres, you cannot do --auto_bfac, use --adhoc_bfac instead!");
	}

	if (do_auto_mask)
	{
		if (do_locres)
			REPORT_ERROR("Postprocessing::initialise ERROR: --auto_mask is not supported with --locres (supply an explicit --mask for local-resolution histograms).");
		if (fn_mask != "")
			REPORT_ERROR("Postprocessing::initialise ERROR: provide either --mask OR --auto_mask, not both!");
		if (box_x != box_y || box_y != box_z)
			REPORT_ERROR("Postprocessing::initialise ERROR: --auto_mask requires cubic 3D half-maps (box_x == box_y == box_z). Supply a manual --mask for non-cubic maps.");
		if (auto_mask_lowpass <= 0. || auto_mask_extend_A < 0. || auto_mask_edge_A < 0.)
			REPORT_ERROR("Postprocessing::initialise ERROR: --automask_lowpass must be > 0 and --automask_extend / --automask_edge >= 0.");
	}

	if (do_auto_bfac && ABS(adhoc_bfac) > 0.)
		REPORT_ERROR("Postprocessing::initialise ERROR: provide either --auto_bfac OR --adhoc_bfac, but not both!");
}

bool Postprocessing::getMask()
{
	if (fn_mask != "")
	{
		if (verb > 0)
		{
			std::cout << "== Using a user-provided mask ... " <<std::endl;
			std::cout.width(35); std::cout << std::left   << "  + input mask: "; std::cout  << fn_mask <<std::endl;
		}

		// Read the mask in memory
		Im.read(fn_mask);
		Im().setXmippOrigin();

		// Check values are between 0 and 1
		RFLOAT avg, stddev, minval, maxval;
		Im().computeStats(avg, stddev, minval, maxval);

		long summask = 0;
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Im())
		{
			if (DIRECT_MULTIDIM_ELEM(Im(), n) > 0.5) summask++;
		}
		avg = (RFLOAT)summask / (RFLOAT)NZYXSIZE(Im());
		frac_solvent_mask = 0.476 /avg;
		molweight_frommask = avg * std::pow(XSIZE(Im()) * angpix, 3) * 0.81;

		if (verb > 0)
		{
			std::cout.width(35); std::cout << std::left   << "  + fraction f (solvent mask based): "; std::cout  << frac_solvent_mask <<std::endl;
			std::cout.width(35); std::cout << std::left   << "  + molecular weight inside protein mask: "; std::cout  << molweight_frommask <<std::endl;

		}

		if (minval < -1e-6 || maxval - 1. > 1.e-6)
		{
			std::cerr << " minval= " << minval << " maxval= " << maxval << std::endl;
			REPORT_ERROR("Postprocessing::mask ERROR: mask values not in range [0,1]!");
		}

		// Also check the mask is the same size as the input maps
		if (!Im().sameShape(I2()))
		{
			std::cerr << " Size of input mask: "; Im().printShape(std::cerr); std::cerr<< std::endl;
			std::cerr << " Size of input maps: "; I1().printShape(std::cerr); std::cerr<< std::endl;
			REPORT_ERROR("Postprocessing::mask ERROR: mask and input maps do not have the same size!");
		}

	}
	else if (do_auto_mask)
	{
		if (verb > 0)
		{
			std::cout << "== Generating Neon automated solvent mask from half-maps ... " << std::endl;
			std::cout.width(35); std::cout << std::left << "  + low-pass filter (A): "; std::cout << auto_mask_lowpass << std::endl;
		}

		// Step 1: Average half-maps and low-pass filter to auto_mask_lowpass (default 15 A)
		const long int n_total = (long int)NZYXSIZE(I1());
		MultidimArray<RFLOAT> avg_lp;
		avg_lp.reshape(I1());
		avg_lp.setXmippOrigin();
		{
			const RFLOAT *p1 = MULTIDIM_ARRAY(I1());
			const RFLOAT *p2 = MULTIDIM_ARRAY(I2());
			RFLOAT *pa = MULTIDIM_ARRAY(avg_lp);
			#pragma omp parallel for schedule(static) num_threads(nr_threads) if(n_total > 65536)
			for (long int n = 0; n < n_total; n++)
				pa[n] = (RFLOAT)0.5 * (p1[n] + p2[n]);
		}
		lowPassFilterMap(avg_lp, auto_mask_lowpass, angpix);

		// Step 2: Estimate solvent background (outer corners r > 0.45 * min_dim) and 99.9th percentile inside
		const long int z0 = STARTINGZ(avg_lp), z1 = FINISHINGZ(avg_lp);
		const long int y0 = STARTINGY(avg_lp), y1 = FINISHINGY(avg_lp);
		const long int x0 = STARTINGX(avg_lp), x1 = FINISHINGX(avg_lp);
		const double min_dim = (double)std::min(box_x, std::min(box_y, box_z));
		const double r_bg = 0.45 * min_dim;
		const double r_bg2 = r_bg * r_bg;
		const double r_cap = 0.48 * min_dim;
		const double r_cap2 = r_cap * r_cap;

		double bg_sum = 0.0;
		long int n_bg = 0;
		std::vector<double> inside_vals;
		inside_vals.reserve((size_t)(n_total / 2 + 1));
		for (long int k = z0; k <= z1; k++)
		{
			const double k2 = (double)(k * k);
			for (long int i = y0; i <= y1; i++)
			{
				const double ki2 = k2 + (double)(i * i);
				const RFLOAT *row = &A3D_ELEM(avg_lp, k, i, 0);
				for (long int j = x0; j <= x1; j++)
				{
					const double r2 = ki2 + (double)(j * j);
					const double v = (double)row[j];
					if (r2 > r_bg2)
					{
						bg_sum += v;
						n_bg++;
					}
					else
					{
						inside_vals.push_back(v);
					}
				}
			}
		}
		const double mu_bg = (n_bg > 0) ? (bg_sum / (double)n_bg) : 0.0;
		double bg_var_sum = 0.0;
		if (n_bg > 1)
		{
			for (long int k = z0; k <= z1; k++)
			{
				const double k2 = (double)(k * k);
				for (long int i = y0; i <= y1; i++)
				{
					const double ki2 = k2 + (double)(i * i);
					const RFLOAT *row = &A3D_ELEM(avg_lp, k, i, 0);
					for (long int j = x0; j <= x1; j++)
					{
						if (ki2 + (double)(j * j) > r_bg2)
						{
							const double d = (double)row[j] - mu_bg;
							bg_var_sum += d * d;
						}
					}
				}
			}
		}
		const double sigma_bg = (n_bg > 1) ? std::sqrt(bg_var_sum / (double)(n_bg - 1)) : 0.0;

		double v_999 = 0.0;
		if (!inside_vals.empty())
		{
			const size_t idx_999 = std::min<size_t>(
				inside_vals.size() - 1,
				(size_t)std::floor(0.999 * (double)(inside_vals.size() - 1)));
			std::nth_element(inside_vals.begin(), inside_vals.begin() + idx_999, inside_vals.end());
			v_999 = inside_vals[idx_999];
		}
		inside_vals.clear();
		inside_vals.shrink_to_fit();

		const RFLOAT user_thresh = (auto_mask_thresh >= (RFLOAT)0.) ? auto_mask_thresh : ini_mask_density_threshold;
		const double thresh = (user_thresh >= (RFLOAT)0.)
			? (double)user_thresh
			: std::max(mu_bg + 5.0 * sigma_bg, 0.15 * v_999);

		// Step 3: Binarize inside r <= 0.48 * min_dim
		MultidimArray<RFLOAT> bin_mask;
		bin_mask.reshape(avg_lp);
		bin_mask.setXmippOrigin();
		long int n_bin_ones = 0;
		#pragma omp parallel for schedule(static) num_threads(nr_threads) reduction(+:n_bin_ones) if(n_total > 65536)
		for (long int k = z0; k <= z1; k++)
		{
			const double k2 = (double)(k * k);
			for (long int i = y0; i <= y1; i++)
			{
				const double ki2 = k2 + (double)(i * i);
				const RFLOAT *src_row = &A3D_ELEM(avg_lp, k, i, 0);
				RFLOAT *dst_row = &A3D_ELEM(bin_mask, k, i, 0);
				for (long int j = x0; j <= x1; j++)
				{
					if (ki2 + (double)(j * j) <= r_cap2 && (double)src_row[j] >= thresh)
					{
						dst_row[j] = (RFLOAT)1.0;
						n_bin_ones++;
					}
					else
					{
						dst_row[j] = (RFLOAT)0.0;
					}
				}
			}
		}
		avg_lp.clear();

		const double bin_frac = (n_total > 0) ? ((double)n_bin_ones / (double)n_total) : 0.0;
		if (!std::isfinite(thresh) || (user_thresh < (RFLOAT)0. && thresh <= 0.0) || bin_frac < 0.0005 || bin_frac > 0.50)
		{
			REPORT_ERROR_STR("Postprocessing::getMask ERROR: automated mask threshold (" << thresh
				<< ") yielded degenerate binary volume fraction (" << (100.0 * bin_frac)
				<< "%). Pass --automask_threshold explicitly or supply a manual --mask.");
		}

		// Step 4: Extend + raised-cosine soft edge (GPU if --gpu enabled, else multi-threaded CPU)
		const double extend_pix = (extend_ini_mask >= (RFLOAT)0.)
			? (double)extend_ini_mask
			: ((double)auto_mask_extend_A / (double)angpix);
		const double edge_pix = (width_soft_mask_edge >= (RFLOAT)0.)
			? (double)width_soft_mask_edge
			: ((double)auto_mask_edge_A / (double)angpix);

		bool used_gpu_mask = false;
#ifdef _CUDA_ENABLED
		if (do_gpu)
		{
			std::vector<int> devs;
			if (cudaResolveGpuDevices(gpu_ids, devs) && !devs.empty())
			{
				CudaMaskCreateConfig cfg;
				cfg.Z = (int)ZSIZE(bin_mask);
				cfg.Y = (int)YSIZE(bin_mask);
				cfg.X = (int)XSIZE(bin_mask);
				cfg.lowpass = -1.0;
				cfg.angpix = (double)angpix;
				cfg.filter_edge_width = 2;
				cfg.bool_op = CUDA_MASK_BOOL_NONE;
				cfg.ini_threshold = 0.5;
				cfg.extend_ini_mask = extend_pix;
				cfg.width_soft_edge = edge_pix;
				cfg.do_helix = false;
				cfg.helical_z_percentage = 0.0;
				cfg.do_invert = false;
				cfg.gpu_dev_id = devs[0];
				cfg.min_free_bytes = min_free_gpu_bytes;
				used_gpu_mask = cudaMaskCreateFromVolume3D(MULTIDIM_ARRAY(bin_mask), NULL, cfg);
			}
		}
#endif
		if (used_gpu_mask)
		{
			Im().moveFrom(bin_mask);
			Im().setXmippOrigin();
		}
		else
		{
			autoMask(bin_mask, Im(), (RFLOAT)0.5, (RFLOAT)extend_pix, (RFLOAT)edge_pix, false, nr_threads);
			Im().setXmippOrigin();
		}

		long summask = 0;
		double soft_sum = 0.0;
		RFLOAT *mp = MULTIDIM_ARRAY(Im());
		#pragma omp parallel for schedule(static) num_threads(nr_threads) reduction(+:summask, soft_sum) if(n_total > 65536)
		for (long int n = 0; n < n_total; n++)
		{
			RFLOAT v = mp[n];
			if (!std::isfinite((double)v) || v < (RFLOAT)0.) v = (RFLOAT)0.;
			else if (v > (RFLOAT)1.) v = (RFLOAT)1.;
			mp[n] = v;
			soft_sum += (double)v;
			if (v > (RFLOAT)0.5) summask++;
		}
		const double soft_frac = (n_total > 0) ? (soft_sum / (double)n_total) : 0.0;
		if (summask <= 0 || soft_frac < 0.001 || soft_frac > 0.85)
		{
			REPORT_ERROR_STR("Postprocessing::getMask ERROR: automated soft mask fraction ("
				<< (100.0 * soft_frac) << "%) is outside valid range [0.1%, 85%]. Supply a manual --mask.");
		}

		const FileName fn_automask = fn_out + "_automask.mrc";
		Im.setSamplingRateInHeader(angpix);
		Im.setStatisticsInHeader();
		Im.write(fn_automask);
		fn_mask = fn_automask;

		// Register automask in RELION_OUTPUT_NODES.star when invoked via CLI under --pipeline_control
		if (pipeline_control_outputname != "")
		{
			const FileName fn_outnodes = pipeline_control_outputname + "RELION_OUTPUT_NODES.star";
			MetaDataTable MDnodes;
			bool already_present = false;
			if (exists(fn_outnodes))
			{
				MDnodes.read(fn_outnodes, "output_nodes");
				FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDnodes)
				{
					FileName existing_name;
					if (MDnodes.getValue(EMDL_PIPELINE_NODE_NAME, existing_name) && existing_name == fn_automask)
					{
						already_present = true;
						break;
					}
				}
			}
			if (!already_present)
			{
				MDnodes.setName("output_nodes");
				MDnodes.addObject();
				MDnodes.setValue(EMDL_PIPELINE_NODE_NAME, fn_automask);
				MDnodes.setValue(EMDL_PIPELINE_NODE_TYPE_LABEL, std::string("Mask3D.mrc.relion"));
				MDnodes.write(fn_outnodes);
			}
		}

		const RFLOAT avg_frac = (RFLOAT)summask / (RFLOAT)n_total;
		frac_solvent_mask = (RFLOAT)0.476 / avg_frac;
		molweight_frommask = avg_frac * std::pow(XSIZE(Im()) * angpix, 3) * 0.81;

		if (verb > 0)
		{
			std::cout.width(35); std::cout << std::left << "  + auto-mask threshold: "; std::cout << thresh << std::endl;
			std::cout.width(35); std::cout << std::left << "  + extend / soft edge (px): "; std::cout << extend_pix << " / " << edge_pix << std::endl;
			std::cout.width(35); std::cout << std::left << "  + binary / soft fraction (%): "; std::cout << (100.0 * bin_frac) << " / " << (100.0 * soft_frac) << std::endl;
			std::cout.width(35); std::cout << std::left << "  + mask backend: "; std::cout << (used_gpu_mask ? "GPU" : "CPU") << std::endl;
			std::cout.width(35); std::cout << std::left << "  + saved auto-mask: "; std::cout << fn_automask << std::endl;
			std::cout.width(35); std::cout << std::left << "  + fraction f (solvent mask based): "; std::cout << frac_solvent_mask << std::endl;
			std::cout.width(35); std::cout << std::left << "  + molecular weight inside protein mask: "; std::cout << molweight_frommask << std::endl;
		}
	}
	else
	{
		frac_solvent_mask = 0.;
		if (verb > 0)
		{
			std::cout << "== Not performing any masking ... " << std::endl;
		}
		return false;
	}

	return true;
}

bool Postprocessing::loadMtfCurve(std::vector<double> &mtf_resol, std::vector<double> &mtf_value, double &res_per_elem)
{
	mtf_resol.clear();
	mtf_value.clear();
	res_per_elem = 0.0;
	if (fn_mtf == "")
		return false;

	if (!fn_mtf.isStarFile())
		REPORT_ERROR("Postprocessing::divideByMtf ERROR: input MTF file is not a STAR file.");

	MetaDataTable MDmtf;
	MDmtf.read(fn_mtf);
	const long int n_obj = MDmtf.numberOfObjects();
	if (n_obj <= 0)
		REPORT_ERROR("Postprocessing::divideByMtf ERROR: input MTF STAR file is empty.");

	mtf_resol.resize(static_cast<size_t>(n_obj));
	mtf_value.resize(static_cast<size_t>(n_obj));

	RFLOAT resol_inv_pixel;
	int i = 0;
	FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDmtf)
	{
		MDmtf.getValue(EMDL_RESOLUTION_INVPIXEL, resol_inv_pixel);
		mtf_resol[static_cast<size_t>(i)] = static_cast<double>(resol_inv_pixel / mtf_angpix); // resolution needs to be given in 1/Ang
		RFLOAT val = 0.;
		MDmtf.getValue(EMDL_POSTPROCESS_MTF_VALUE, val);
		mtf_value[static_cast<size_t>(i)] = static_cast<double>(val);
		if (val < 1e-10)
		{
			std::cerr << " i= " << i <<  " mtf_value[i]= " << val << std::endl;
			REPORT_ERROR("Postprocessing::sharpenMap ERROR: zero or negative values encountered in MTF curve!");
		}
		i++;
	}

	// Calculate slope of resolution (in 1/A) per element in the MTF array (preserve exact stock / (RFLOAT)i)
	res_per_elem = (mtf_resol[static_cast<size_t>(i - 1)] - mtf_resol[0]) / static_cast<double>(i);
	if (res_per_elem < 1e-10)
		REPORT_ERROR(" ERROR: the resolution in the MTF star file does not go up....");

	return true;
}

void Postprocessing::divideByMtf(MultidimArray<Complex > &FT)
{
	if (fn_mtf != "")
	{
		if (verb > 0)
		{
			std::cout << "== Dividing map by the MTF of the detector ..." << std::endl;
			std::cout.width(35); std::cout << std::left <<"  + mtf STAR-file: "; std::cout << fn_mtf << std::endl;
		}

		std::vector<double> mtf_resol, mtf_value;
		double res_per_elem_d = 0.0;
		loadMtfCurve(mtf_resol, mtf_value, res_per_elem_d);
		const RFLOAT res_per_elem = static_cast<RFLOAT>(res_per_elem_d);
		const long int n_mtf = static_cast<long int>(mtf_value.size());

		const long int zdim = ZSIZE(FT);
		const long int ydim = YSIZE(FT);
		const long int xdim = XSIZE(FT);
		const RFLOAT xsize_ang = angpix * static_cast<RFLOAT>(getBoxX());
		const RFLOAT nyq = static_cast<RFLOAT>(1.) / (static_cast<RFLOAT>(2.) * angpix);
		const double *mtf_res_p = mtf_resol.data();
		const double *mtf_val_p = mtf_value.data();
		const bool use_omp = (zdim > 1 && NZYXSIZE(FT) > 262144)
#ifdef _OPENMP
			&& !omp_in_parallel()
#endif
			;

		#pragma omp parallel for schedule(static) if(use_omp)
		for (long int k = 0; k < zdim; k++)
		{
			const long int kp = (k < xdim) ? k : (k - zdim);
			const long int kp2 = kp * kp;
			for (long int i = 0; i < ydim; i++)
			{
				const long int ip = (i < xdim) ? i : (i - ydim);
				const long int kip2 = kp2 + ip * ip;
				Complex *row = &DIRECT_A3D_ELEM(FT, k, i, 0);
				for (long int j = 0; j < xdim; j++)
				{
					const long int r2 = kip2 + j * j;
					const RFLOAT res = sqrt(static_cast<RFLOAT>(r2)) / xsize_ang; // get resolution in 1/Ang
					if (res < nyq)
					{
						const int i_0 = FLOOR(res / res_per_elem);
						RFLOAT mtf;
						// check boundaries of the array
						if (i_0 >= n_mtf - 1)
							mtf = static_cast<RFLOAT>(mtf_val_p[n_mtf - 1]);
						else if (i_0 <= 0)
							mtf = static_cast<RFLOAT>(mtf_val_p[0]);
						else
						{
							// linear interpolation:
							const RFLOAT x_0 = static_cast<RFLOAT>(mtf_res_p[i_0]);
							const RFLOAT y_0 = static_cast<RFLOAT>(mtf_val_p[i_0]);
							const RFLOAT x_1 = static_cast<RFLOAT>(mtf_res_p[i_0 + 1]);
							const RFLOAT y_1 = static_cast<RFLOAT>(mtf_val_p[i_0 + 1]);
							mtf = y_0 + (y_1 - y_0) * (res - x_0) / (x_1 - x_0);
						}

						// Divide Fourier component by the MTF
						row[j] /= mtf;
					}
				}
			}
		}
	}
}

bool Postprocessing::findSurfacePixel(int idx, int kp, int ip, int jp,
		int &best_kpp, int &best_ipp, int &best_jpp,
		int myradius_count, int search)
{
	// bring kp, ip, jp onto the sphere
	RFLOAT frac = (RFLOAT)(myradius_count)/(RFLOAT)idx;
	int kpp = ROUND(frac*kp);
	int ipp = ROUND(frac*ip);
	int jpp = ROUND(frac*jp);

	// Search +/- 2 pixels in all directions and choose voxel closest to the circle
	int best_dist = 999;
	best_kpp=kpp;
	best_ipp=ipp;
	best_jpp=jpp;
	bool found = false;
	for (int kppp = kpp-search; kppp <= kpp+search; kppp++)
	{
		for (int ippp = ipp-search; ippp <= ipp+search; ippp++)
		{
			for (int jppp = jpp-search; jppp <= jpp+search; jppp++)
	 		{
				// Distance to surface on the sphere
				int dist = ABS(ROUND(sqrt((RFLOAT)(kppp*kppp + ippp*ippp + jppp*jppp))) - myradius_count);
				int reldist2 = (kppp-kpp)*(kppp-kpp) + (ippp-ipp)*(ippp-ipp) + (jppp-jpp)*(jppp-jpp);
				if (dist < 0.5 && reldist2 < best_dist)
				{
					best_kpp=kppp;
					best_ipp=ippp;
					best_jpp=jppp;
					best_dist=reldist2;
					found=true;
				}
			}
    		}
	}

	return found;
}

void Postprocessing::correctRadialAmplitudeDistribution(MultidimArray<RFLOAT > &I)
{
	MultidimArray<Complex > FT;
	FourierTransformer transformer;
	transformer.FourierTransform(I, FT, false);

	// First calculate radial average, to normalize the power spectrum
	int myradius = XSIZE(FT);
	MultidimArray< int > radial_count(myradius);
	MultidimArray<RFLOAT> num, ravg;
	num.initZeros(myradius);
	ravg.initZeros(myradius);
	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(FT)
	{
		int idx = ROUND(sqrt(kp*kp + ip*ip + jp*jp));
		if (idx >= myradius)
	    		continue;
		ravg(idx)+= norm(DIRECT_A3D_ELEM(FT, k, i, j));
		radial_count(idx)++;
	}
	FOR_ALL_ELEMENTS_IN_ARRAY1D(ravg)
	{
		if (radial_count(i) > 0)
		{
    			ravg(i) /= radial_count(i);
	    	}
	}

	// Apply correction only beyond low-res fitting of B-factors
	int minr = FLOOR(XSIZE(FT) * angpix / fit_minres);
	int myradius_count = minr;
	MultidimArray<RFLOAT> sum3d;
	MultidimArray<int> count3d;
	sum3d.resize(2*myradius_count+4, 2*myradius_count+4, 2*myradius_count+4);
	sum3d.setXmippOrigin();
	count3d.resize(sum3d);
	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(FT)
	{
		int idx = ROUND(sqrt(kp*kp + ip*ip + jp*jp));
		// only correct from fit_minres to Nyquist
		if (idx < minr || idx >= myradius)
	     		continue;

		int best_kpp, best_ipp, best_jpp;
		if (!findSurfacePixel(idx, kp, ip, jp, best_kpp, best_ipp, best_jpp, myradius_count, 2))
		{
			std::cerr << "Postprocessing::correctRadialAmplitudeDistribution ERROR! kp= " << kp << " ip= " << ip << " jp= " << jp << std::endl;
		}

		// Apply correction on the spectrum-corrected values!
		RFLOAT aux = norm(DIRECT_A3D_ELEM(FT, k, i, j)) / ravg(idx);
		A3D_ELEM(sum3d, best_kpp, best_ipp, best_jpp) += aux;
		A3D_ELEM(count3d, best_kpp, best_ipp, best_jpp) += 1;
	}

	// Average
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(sum3d)
	{
		if (DIRECT_MULTIDIM_ELEM(count3d, n) > 0)
		{
			DIRECT_MULTIDIM_ELEM(sum3d, n) /= DIRECT_MULTIDIM_ELEM(count3d, n);
		}
	}

	// Now divide all elements by the normalized correction term
	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(FT)
	{
		int idx = ROUND(sqrt(kp*kp + ip*ip + jp*jp));
		// only correct from fit_minres to Nyquist
		if (idx < minr || idx >= myradius)
		     	continue;

		int best_kpp, best_ipp, best_jpp;
		if (!findSurfacePixel(idx, kp, ip, jp, best_kpp, best_ipp, best_jpp, myradius_count, 2))
		{
			std::cerr << "Postprocessing::correctRadialAmplitudeDistribution ERROR!  kp= " << kp << " ip= " << ip << " jp= " << jp << std::endl;
		}

		// Apply correction on the spectrum-corrected values!
		RFLOAT aux = sqrt(A3D_ELEM(sum3d, best_kpp, best_ipp, best_jpp));
		DIRECT_A3D_ELEM(FT, k, i, j) /= aux;
	}

	transformer.inverseFourierTransform(FT, I);
}

RFLOAT Postprocessing::sharpenMapFromFourier(MultidimArray<Complex > &FT, FourierTransformer &transformer, bool record_guinier)
{
	const long int cur_box_x = getBoxX();

	if (record_guinier)
		makeGuinierPlot(FT, guinierin);

	// A. If MTF curve is given, first divide by the MTF
	divideByMtf(FT);
	if (record_guinier && fn_mtf != "")
		makeGuinierPlot(FT, guinierinvmtf);

	// B. Then perform B-factor sharpening
	if (do_fsc_weighting)
	{
		if (verb > 0)
		{
			std::cout <<"== Applying sqrt(2*FSC/(FSC+1)) weighting (as in Rosenthal & Henderson, 2003) ..." <<std::endl;
		}
		applyFscWeighting(FT, fsc_true);
		if (record_guinier || do_auto_bfac)
			makeGuinierPlot(FT, guinierweighted);
	}
	else if (do_auto_bfac)
	{
		// BLOCKER B3: FT unchanged since after divideByMtf -> copy without redundant scan
		if (record_guinier)
			guinierweighted = (fn_mtf != "") ? guinierinvmtf : guinierin;
		else
			makeGuinierPlot(FT, guinierweighted);
	}

	global_bfactor = 0.;
	if (do_auto_bfac)
	{
		if (verb > 0)
		{
			std::cout <<"== Fitting straight line through Guinier plot to find B-factor ..." <<std::endl;
			std::cout.width(35); std::cout << std::left <<"  + fit from resolution: "; std::cout << fit_minres << std::endl;
			std::cout.width(35); std::cout << std::left  <<"  + fit until resolution: "; std::cout << fit_maxres << std::endl;
		}

		fitStraightLine(guinierweighted, global_slope, global_intercept, global_corr_coeff);
		global_bfactor = 4. * global_slope;
		if (verb > 0)
		{
			std::cout.width(35); std::cout << std::left  <<"  + slope of fit: "; std::cout << global_slope << std::endl;
			std::cout.width(35); std::cout << std::left  <<"  + intercept of fit: "; std::cout << global_intercept << std::endl;
			std::cout.width(35); std::cout << std::left  <<"  + correlation of fit: "; std::cout << global_corr_coeff << std::endl;
		}
	}
	else if (ABS(adhoc_bfac) > 0.)
	{
		if (verb > 0)
		{
			std::cout <<"== Using a user-provided (ad-hoc) B-factor ..." <<std::endl;
		}
		if (adhoc_bfac > 0.)
			std::cout <<" WARNING: using a positive B-factor. This will effectively dampen your map. Use negative value to sharpen it!" << std::endl;
		global_bfactor = adhoc_bfac;
	}

	// Now apply the B-factor
	if (ABS(global_bfactor) > 0.)
	{
		if (verb > 0)
		{
			std::cout.width(35); std::cout << std::left  <<"  + apply b-factor of: "; std::cout << global_bfactor << std::endl;
		}
		applyBFactorToMap(FT, static_cast<int>(cur_box_x), global_bfactor, angpix);
	}
	else
	{
		// Write a warning that the map will not be sharpened
		std::cerr << " WARNING: map will not be sharpened. This map may be used as reference for subsequent refinements, but you would need to run a postprocessing job with B-factor sharpening to better visualise high-resolution features." << std::endl;
	}

	if (record_guinier && (do_auto_bfac || ABS(adhoc_bfac) > 0.))
	{
		if (ABS(global_bfactor) > 0.)
			makeGuinierPlot(FT, guiniersharpen);
		else
			guiniersharpen = guinierweighted;
	}

	RFLOAT applied_filter = low_pass_freq;
	if (low_pass_freq != 0)
	{
		if (low_pass_freq < 0)
			applied_filter = global_resol;

		if (verb > 0)
		{
			std::cout << "== Low-pass filtering final map ... " << std::endl;
			std::cout.width(35); std::cout << std::left  <<"  + filter frequency: "; std::cout << applied_filter << std::endl;
		}

		lowPassFilterMap(FT, static_cast<int>(cur_box_x), applied_filter, angpix, filter_edge_width);
	}

	transformer.inverseFourierTransform(FT, I1());

	return applied_filter;
}

RFLOAT Postprocessing::sharpenMap(bool record_guinier)
{
	MultidimArray<Complex > FT;
	FourierTransformer transformer;
	transformer.FourierTransform(I1(), FT, true);
	return sharpenMapFromFourier(FT, transformer, record_guinier);
}

void Postprocessing::calculateFSCtrue(MultidimArray<RFLOAT> &fsc_true, MultidimArray<RFLOAT> &fsc_unmasked,
		MultidimArray<RFLOAT> &fsc_masked, MultidimArray<RFLOAT> &fsc_random_masked, int randomize_at)
{
	// Now that we have fsc_masked and fsc_random_masked, calculate fsc_true according to Richard's formula
	// FSC_true = FSC_t - FSC_n / ( )

	// Sometimes FSc at origin becomes -1!
	if (DIRECT_A1D_ELEM(fsc_masked, 0) <= 0.)
		DIRECT_A1D_ELEM(fsc_masked, 0) = 1.;
	if (DIRECT_A1D_ELEM(fsc_unmasked, 0) <= 0.)
		DIRECT_A1D_ELEM(fsc_unmasked, 0) = 1.;
	if (DIRECT_A1D_ELEM(fsc_random_masked, 0) <= 0.)
		DIRECT_A1D_ELEM(fsc_random_masked, 0) = 1.;


	fsc_true.resize(fsc_masked);
	FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fsc_true)
	{
		// 29jan2015: let's move this 2 shells upwards, because of small artefacts near the resolution of randomisation!
		if (i < randomize_at + 2)
		{
			DIRECT_A1D_ELEM(fsc_true, i) = DIRECT_A1D_ELEM(fsc_masked, i);
		}
		else
		{
			RFLOAT fsct = DIRECT_A1D_ELEM(fsc_masked, i);
			RFLOAT fscn = DIRECT_A1D_ELEM(fsc_random_masked, i);
			DIRECT_A1D_ELEM(fsc_true, i) = (fsct - fscn) / (1. - fscn);
		}
	}
    
}

void Postprocessing::calculateFSCpart(const MultidimArray<RFLOAT> fsc_unmasked, RFLOAT fraction, MultidimArray<RFLOAT> &fsc_part)
{
	// Now that we have fsc_masked and fsc_random_masked, calculate fsc_true according to Richard's formula
	// FSC_true = FSC_t - FSC_n / ( )

	// Sometimes FSc at origin becomes -1! (Guard XSIZE > 0 for --molweight without --mask)
	if (XSIZE(fsc_masked) > 0 && DIRECT_A1D_ELEM(fsc_masked, 0) <= 0.)
		DIRECT_A1D_ELEM(fsc_masked, 0) = 1.;
	if (XSIZE(fsc_random_masked) > 0 && DIRECT_A1D_ELEM(fsc_random_masked, 0) <= 0.)
		DIRECT_A1D_ELEM(fsc_random_masked, 0) = 1.;


	fsc_part.resize(fsc_unmasked);
	FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fsc_part)
	{
		DIRECT_A1D_ELEM(fsc_part, i) = fraction * DIRECT_A1D_ELEM(fsc_unmasked, i) / (1. + (fraction-1) * DIRECT_A1D_ELEM(fsc_unmasked, i));
	}

}

void Postprocessing::applyFscWeighting(MultidimArray<Complex > &FT, MultidimArray<RFLOAT> my_fsc)
{
	const long int zdim = ZSIZE(FT);
	const long int ydim = YSIZE(FT);
	const long int xdim = XSIZE(FT);
	if (XSIZE(my_fsc) <= 0)
	{
		if (NZYXSIZE(FT) > 0)
			std::memset(MULTIDIM_ARRAY(FT), 0, static_cast<size_t>(NZYXSIZE(FT)) * sizeof(Complex));
		return;
	}

	// Find resolution where fsc_true drops below zero for the first time
	// Set all weights to zero beyond that resolution
	int ires_max = 0;

	FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(my_fsc)
	{
		if (DIRECT_A1D_ELEM(my_fsc, i) < 0.0001)
			break;
		ires_max = static_cast<int>(i);
	}

	// Precompute 1D weight LUT for sqrt(2*f/(1+f))
	std::vector<RFLOAT> w_lut(static_cast<size_t>(ires_max + 1), static_cast<RFLOAT>(0.));
	for (int s = 0; s <= ires_max; s++)
	{
		const RFLOAT fsc = DIRECT_A1D_ELEM(my_fsc, s);
		w_lut[static_cast<size_t>(s)] = (fsc > 0.) ? sqrt((2. * fsc) / (1. + fsc)) : static_cast<RFLOAT>(0.);
	}
	const RFLOAT *w_lut_p = w_lut.data();

	// Exact integer shell bound: ROUND(sqrt(r2)) <= ires_max  <=>  r2 <= ires_max*(ires_max + 1)
	const long long r2_max = static_cast<long long>(ires_max) * static_cast<long long>(ires_max) + static_cast<long long>(ires_max);
	const bool use_omp = (zdim > 1 && NZYXSIZE(FT) > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	#pragma omp parallel for schedule(static) if(use_omp)
	for (long int k = 0; k < zdim; k++)
	{
		const long int kp = (k < xdim) ? k : (k - zdim);
		const long long kp2 = static_cast<long long>(kp) * static_cast<long long>(kp);
		if (kp2 > r2_max)
		{
			std::memset(&DIRECT_A3D_ELEM(FT, k, 0, 0), 0, static_cast<size_t>(ydim * xdim) * sizeof(Complex));
			continue;
		}
		for (long int i = 0; i < ydim; i++)
		{
			const long int ip = (i < xdim) ? i : (i - ydim);
			const long long kip2 = kp2 + static_cast<long long>(ip) * static_cast<long long>(ip);
			Complex *row = &DIRECT_A3D_ELEM(FT, k, i, 0);
			if (kip2 > r2_max)
			{
				std::memset(row, 0, static_cast<size_t>(xdim) * sizeof(Complex));
				continue;
			}
			for (long int j = 0; j < xdim; j++)
			{
				const long long r2 = kip2 + static_cast<long long>(j) * static_cast<long long>(j);
				if (r2 > r2_max)
				{
					std::memset(row + j, 0, static_cast<size_t>(xdim - j) * sizeof(Complex));
					break;
				}
				const int ires = ROUND(sqrt(static_cast<RFLOAT>(r2)));
				if (ires <= ires_max)
					row[j] *= w_lut_p[ires];
				else
					row[j] = 0.;
			}
		}
	}
}

void Postprocessing::makeGuinierPlot(MultidimArray<Complex > &FT, std::vector<fit_point2D> &guinier)
{
	const long int zdim = ZSIZE(FT);
	const long int ydim = YSIZE(FT);
	const long int xdim = XSIZE(FT);
	MultidimArray<long int> radial_count(xdim);
	MultidimArray<RFLOAT> lnF(xdim);
	radial_count.initZeros();
	lnF.initZeros();
	fit_point2D onepoint;

	const long long max_r2_skip = static_cast<long long>(xdim) * static_cast<long long>(xdim);
	const bool use_omp = (zdim > 1 && NZYXSIZE(FT) > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	if (use_omp)
	{
		int nthreads = 1;
#ifdef _OPENMP
		nthreads = omp_get_max_threads();
#endif
		std::vector<RFLOAT> t_lnF(static_cast<size_t>(nthreads) * static_cast<size_t>(xdim), static_cast<RFLOAT>(0.));
		std::vector<long int> t_cnt(static_cast<size_t>(nthreads) * static_cast<size_t>(xdim), 0);

		#pragma omp parallel num_threads(nthreads)
		{
			int tid = 0;
#ifdef _OPENMP
			tid = omp_get_thread_num();
#endif
			RFLOAT *llnF = &t_lnF[static_cast<size_t>(tid) * static_cast<size_t>(xdim)];
			long int *lcnt = &t_cnt[static_cast<size_t>(tid) * static_cast<size_t>(xdim)];

			#pragma omp for schedule(static)
			for (long int k = 0; k < zdim; k++)
			{
				const long int kp = (k < xdim) ? k : (k - zdim);
				const long long kp2 = static_cast<long long>(kp) * static_cast<long long>(kp);
				if (kp2 >= max_r2_skip) continue;
				for (long int i = 0; i < ydim; i++)
				{
					const long int ip = (i < xdim) ? i : (i - ydim);
					const long long kip2 = kp2 + static_cast<long long>(ip) * static_cast<long long>(ip);
					if (kip2 >= max_r2_skip) continue;
					const Complex *row = &DIRECT_A3D_ELEM(FT, k, i, 0);
					for (long int j = 0; j < xdim; j++)
					{
						const long long r2 = kip2 + static_cast<long long>(j) * static_cast<long long>(j);
						if (r2 >= max_r2_skip) break;
						const int ires = ROUND(sqrt(static_cast<RFLOAT>(r2)));
						if (ires < xdim)
						{
							llnF[ires] += abs(row[j]);
							lcnt[ires]++;
						}
					}
				}
			}
		}

		// Deterministic thread-index ordered reduction
		for (int t = 0; t < nthreads; t++)
		{
			const RFLOAT *llnF = &t_lnF[static_cast<size_t>(t) * static_cast<size_t>(xdim)];
			const long int *lcnt = &t_cnt[static_cast<size_t>(t) * static_cast<size_t>(xdim)];
			for (long int s = 0; s < xdim; s++)
			{
				DIRECT_A1D_ELEM(lnF, s) += llnF[s];
				DIRECT_A1D_ELEM(radial_count, s) += lcnt[s];
			}
		}
	}
	else
	{
		for (long int k = 0; k < zdim; k++)
		{
			const long int kp = (k < xdim) ? k : (k - zdim);
			const long long kp2 = static_cast<long long>(kp) * static_cast<long long>(kp);
			if (kp2 >= max_r2_skip) continue;
			for (long int i = 0; i < ydim; i++)
			{
				const long int ip = (i < xdim) ? i : (i - ydim);
				const long long kip2 = kp2 + static_cast<long long>(ip) * static_cast<long long>(ip);
				if (kip2 >= max_r2_skip) continue;
				const Complex *row = &DIRECT_A3D_ELEM(FT, k, i, 0);
				for (long int j = 0; j < xdim; j++)
				{
					const long long r2 = kip2 + static_cast<long long>(j) * static_cast<long long>(j);
					if (r2 >= max_r2_skip) break;
					const int ires = ROUND(sqrt(static_cast<RFLOAT>(r2)));
					if (ires < xdim)
					{
						DIRECT_A1D_ELEM(lnF, ires) += abs(row[j]);
						DIRECT_A1D_ELEM(radial_count, ires)++;
					}
				}
			}
		}
	}

	const RFLOAT xsize = static_cast<RFLOAT>(getBoxX());
	guinier.clear();
	FOR_ALL_ELEMENTS_IN_ARRAY1D(radial_count)
	{
		RFLOAT res = (xsize * angpix)/(RFLOAT)i; // resolution in Angstrom
		if (res >= angpix * 2.) // Apply B-factor sharpening until Nyquist, then low-pass filter later on (with a soft edge)
		{
			onepoint.x = 1. / (res * res);
			if (DIRECT_A1D_ELEM(lnF, i) > 0.)
			{
				onepoint.y = log ( DIRECT_A1D_ELEM(lnF, i) / DIRECT_A1D_ELEM(radial_count, i) );
				if (res <= fit_minres && res >= fit_maxres)
				{
					onepoint.w = 1.;
				}
				else
				{
					onepoint.w = 0.;
				}
			}
			else
			{
				onepoint.y = -99.;
				onepoint.w = 0.;
			}
			guinier.push_back(onepoint);
		}
	}
}

void Postprocessing::writeOutput()
{
	FileName fn_tmp;

	if (verb > 0)
	{
		std::cout <<"== Writing output files ..." <<std::endl;
	}

	writeMaps(fn_out);

	// Write an output STAR file with FSC curves, Guinier plots etc
	std::ofstream  fh;
	fn_tmp = fn_out + ".star";
	if (verb > 0)
	{
		std::cout.width(35); std::cout << std::left <<"  + Metadata file: "; std::cout << fn_tmp<< std::endl;
	}

	fh.open((fn_tmp).c_str(), std::ios::out);
	if (!fh)
		REPORT_ERROR( (std::string)"MlOptimiser::write: Cannot write file: " + fn_tmp);

	// Write the command line as a comment in the header
	fh << "# RELION postprocess; version " << g_RELION_VERSION << std::endl;
	fh << "# ";
	parser.writeCommandLine(fh);

	MetaDataTable MDlist, MDfsc, MDguinier;

	MDlist.setIsList(true);
	MDlist.setName("general");
	MDlist.addObject();
	MDlist.setValue(EMDL_POSTPROCESS_FINAL_RESOLUTION, global_resol);
	MDlist.setValue(EMDL_POSTPROCESS_BFACTOR, global_bfactor );
	MDlist.setValue(EMDL_POSTPROCESS_UNFIL_HALFMAP1, fn_I1);
	MDlist.setValue(EMDL_POSTPROCESS_UNFIL_HALFMAP2, fn_I2);
	MDlist.setValue(EMDL_POSTPROCESSED_MAP, fn_out + ".mrc");
	if (molweight > 0.)
	{
		MDlist.setValue(EMDL_POSTPROCESS_MOLWEIGHT, molweight);
		MDlist.setValue(EMDL_POSTPROCESS_FRACTION_MOLWEIGHT, frac_molweight);
	}
	if (do_mask)
	{
		MDlist.setValue(EMDL_POSTPROCESS_FRACTION_SOLVENT_MASK, frac_solvent_mask);
		RFLOAT randomize_at_Ang = static_cast<RFLOAT>(getBoxX()) * angpix / randomize_at;
		MDlist.setValue(EMDL_MASK_NAME, fn_mask);
		MDlist.setValue(EMDL_POSTPROCESS_RANDOMISE_FROM, randomize_at_Ang);
		MDlist.setValue(EMDL_POSTPROCESSED_MAP_MASKED, fn_out + "_masked.mrc");
	}
	if (do_auto_bfac)
	{
		MDlist.setValue(EMDL_POSTPROCESS_GUINIER_FIT_SLOPE, global_slope);
		MDlist.setValue(EMDL_POSTPROCESS_GUINIER_FIT_INTERCEPT, global_intercept);
		MDlist.setValue(EMDL_POSTPROCESS_GUINIER_FIT_CORRELATION, global_corr_coeff);
	}
	MDlist.write(fh);

	// If input optimisation set is provided, also crete it as output
	if (!optimisationSet.isEmpty())
	{
		optimisationSet.setValue(EMDL_TOMO_REFERENCE_FSC_FILE_NAME, fn_tmp);
		optimisationSet.write(fn_out + "_optimisation_set.star");
	}

	MDfsc.setName("fsc");
	const RFLOAT box_x_ang = static_cast<RFLOAT>(getBoxX()) * angpix;
	FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fsc_true)
	{
		MDfsc.addObject();
		RFLOAT res = (i > 0) ? (box_x_ang / (RFLOAT)i) : 999.;
		MDfsc.setValue(EMDL_SPECTRAL_IDX, (int)i);
		MDfsc.setValue(EMDL_RESOLUTION, 1./res);
		MDfsc.setValue(EMDL_RESOLUTION_ANGSTROM, res);
		if (do_mask)
		{
			MDfsc.setValue(EMDL_POSTPROCESS_FSC_TRUE, DIRECT_A1D_ELEM(fsc_true, i) );
			MDfsc.setValue(EMDL_POSTPROCESS_FSC_PART_FRACMASK, DIRECT_A1D_ELEM(fsc_part_fracmask, i) );
			if (molweight > 0.)
				MDfsc.setValue(EMDL_POSTPROCESS_FSC_PART_MOLWEIGHT, DIRECT_A1D_ELEM(fsc_part_molweight, i) );
			MDfsc.setValue(EMDL_POSTPROCESS_FSC_UNMASKED, DIRECT_A1D_ELEM(fsc_unmasked, i) );
			MDfsc.setValue(EMDL_POSTPROCESS_FSC_MASKED, DIRECT_A1D_ELEM(fsc_masked, i) );
			MDfsc.setValue(EMDL_POSTPROCESS_FSC_RANDOM_MASKED, DIRECT_A1D_ELEM(fsc_random_masked, i) );
			if (do_ampl_corr)
			{
				MDfsc.setValue(EMDL_POSTPROCESS_AMPLCORR_UNMASKED, DIRECT_A1D_ELEM(acorr_unmasked, i) );
				MDfsc.setValue(EMDL_POSTPROCESS_AMPLCORR_MASKED, DIRECT_A1D_ELEM(acorr_masked, i) );
				MDfsc.setValue(EMDL_POSTPROCESS_DPR_UNMASKED, DIRECT_A1D_ELEM(dpr_unmasked, i) );
				MDfsc.setValue(EMDL_POSTPROCESS_DPR_MASKED, DIRECT_A1D_ELEM(dpr_masked, i) );
			}
		}
		else
		{
			MDfsc.setValue(EMDL_POSTPROCESS_FSC_UNMASKED, DIRECT_A1D_ELEM(fsc_true, i) );
			if (molweight > 0.)
				MDfsc.setValue(EMDL_POSTPROCESS_FSC_PART_MOLWEIGHT, DIRECT_A1D_ELEM(fsc_part_molweight, i) );
			if (do_ampl_corr)
			{
				MDfsc.setValue(EMDL_POSTPROCESS_AMPLCORR_UNMASKED, DIRECT_A1D_ELEM(acorr_unmasked, i) );
				MDfsc.setValue(EMDL_POSTPROCESS_DPR_UNMASKED, DIRECT_A1D_ELEM(dpr_unmasked, i) );
			}
		}
	}
	MDfsc.write(fh);

	// Write a plot with the FSC curves
	std::string title= "Final resolution = " + floatToString(global_resol, 5, 2) + " Angstroms";
	if (do_mask)
    {
        CPlot2D *plot2D = new CPlot2D(title);
        plot2D->SetXAxisSize(600);
        plot2D->SetYAxisSize(400);
        MDfsc.addToCPlot2D(plot2D, EMDL_RESOLUTION, EMDL_POSTPROCESS_FSC_TRUE, 0., 0., 0., 2.);
        MDfsc.addToCPlot2D(plot2D, EMDL_RESOLUTION, EMDL_POSTPROCESS_FSC_UNMASKED, 0., 1., 0.);
        MDfsc.addToCPlot2D(plot2D, EMDL_RESOLUTION, EMDL_POSTPROCESS_FSC_MASKED, 0., 0., 1.);
        MDfsc.addToCPlot2D(plot2D, EMDL_RESOLUTION, EMDL_POSTPROCESS_FSC_RANDOM_MASKED, 1., 0., 0.);
        plot2D->SetXAxisTitle("resolution (1/A)");
        plot2D->SetYAxisTitle("Fourier Shell Correlation");
        plot2D->OutputPostScriptPlot(fn_out + "_fsc.eps");
        delete plot2D;
    }
//#define CISTEMFSC
#ifdef CISTEMFSC
	// Write a plot with the FSC curves
	std::string title2= "RELION/cisTEM FSC comparison; MW_mask = " +  floatToString(molweight_frommask/1000., 8,2) + " kDa";
	CPlot2D *plot2Db = new CPlot2D(title2);
	plot2Db->SetXAxisSize(600);
	plot2Db->SetYAxisSize(400);
	MDfsc.addToCPlot2D(plot2Db, EMDL_RESOLUTION, EMDL_POSTPROCESS_FSC_TRUE, 0., 0., 0., 2.);
	MDfsc.addToCPlot2D(plot2Db, EMDL_RESOLUTION, EMDL_POSTPROCESS_FSC_PART_FRACMASK, 1., 0.66, 0., 1.);
	if (molweight > 0.)
		MDfsc.addToCPlot2D(plot2Db, EMDL_RESOLUTION, EMDL_POSTPROCESS_FSC_PART_MOLWEIGHT, 0., 1., 1., 2.);
	plot2Db->SetXAxisTitle("resolution (1/A)");
	plot2Db->SetYAxisTitle("Fourier Shell Correlation");
	plot2Db->OutputPostScriptPlot(fn_out + "_fsc_part.eps");
	delete plot2Db;
#endif

	// Also write XML file with FSC_true curve for EMDB submission
	writeFscXml(MDfsc);

	// Write a DAT file for easier plotting in xmgrace (JZ, June 2nd, 2020)
	writeFscDat(MDfsc);

	MDguinier.setName("guinier");
	MetaDataTable MDextra1, MDextra2; // for postscript plot
	for (int i = 0; i < guinierin.size(); i++)
	{
		MDguinier.addObject();
		MDguinier.setValue(EMDL_POSTPROCESS_GUINIER_RESOL_SQUARED, guinierin[i].x);
		MDguinier.setValue(EMDL_POSTPROCESS_GUINIER_VALUE_IN, guinierin[i].y);
		if (fn_mtf != "")
			MDguinier.setValue(EMDL_POSTPROCESS_GUINIER_VALUE_INVMTF, guinierinvmtf[i].y);
		if (do_fsc_weighting)
		{
			MDguinier.setValue(EMDL_POSTPROCESS_GUINIER_VALUE_WEIGHTED, guinierweighted[i].y);
			if (guinierweighted[i].y > -99.)
			{
				MDextra1.addObject();
				MDextra1.setValue(EMDL_POSTPROCESS_GUINIER_RESOL_SQUARED, guinierin[i].x);
				MDextra1.setValue(EMDL_POSTPROCESS_GUINIER_VALUE_WEIGHTED, guinierweighted[i].y);
			}
		}
		if (do_auto_bfac || ABS(adhoc_bfac) > 0.)
		{
			MDguinier.setValue(EMDL_POSTPROCESS_GUINIER_VALUE_SHARPENED, guiniersharpen[i].y);
			if (guiniersharpen[i].y > -99.)
			{
				MDextra2.addObject();
				MDextra2.setValue(EMDL_POSTPROCESS_GUINIER_RESOL_SQUARED, guinierin[i].x);
				MDextra2.setValue(EMDL_POSTPROCESS_GUINIER_VALUE_SHARPENED, guiniersharpen[i].y);
			}
		}
		if (do_auto_bfac)
			MDguinier.setValue(EMDL_POSTPROCESS_GUINIER_VALUE_INTERCEPT, global_intercept);
	}
	MDguinier.write(fh);
	fh.close();

	CPlot2D *plot2Dc = new CPlot2D("Guinier plots");
	plot2Dc->SetXAxisSize(600);
	plot2Dc->SetYAxisSize(400);
	MDguinier.addToCPlot2D(plot2Dc, EMDL_POSTPROCESS_GUINIER_RESOL_SQUARED, EMDL_POSTPROCESS_GUINIER_VALUE_IN, 0., 0., 0.);
	if (fn_mtf != "")
		MDguinier.addToCPlot2D(plot2Dc, EMDL_POSTPROCESS_GUINIER_RESOL_SQUARED, EMDL_POSTPROCESS_GUINIER_VALUE_INVMTF, 0., 1., 0.);
	if (do_fsc_weighting)
	{
		MDextra1.addToCPlot2D(plot2Dc, EMDL_POSTPROCESS_GUINIER_RESOL_SQUARED, EMDL_POSTPROCESS_GUINIER_VALUE_WEIGHTED, 0., 0., 1.);
	}
	if (do_auto_bfac || ABS(adhoc_bfac) > 0.)
	{
		MDextra2.addToCPlot2D(plot2Dc, EMDL_POSTPROCESS_GUINIER_RESOL_SQUARED, EMDL_POSTPROCESS_GUINIER_VALUE_SHARPENED, 1., 0., 0.);
	}
	plot2Dc->SetXAxisTitle("resolution^2 (1/A^2)");
	plot2Dc->SetYAxisTitle("ln(amplitudes)");
	plot2Dc->OutputPostScriptPlot(fn_out + "_guinier.eps");
	delete plot2Dc;

	FileName fn_log = fn_out.beforeLastOf("/") + "/logfile.pdf";
	std::vector<FileName> fn_eps;
	fn_eps.push_back(fn_out + "_fsc.eps");
	fn_eps.push_back(fn_out + "_fsc_part.eps");
	fn_eps.push_back(fn_out + "_guinier.eps");
	joinMultipleEPSIntoSinglePDF(fn_log, fn_eps);

	if (verb > 0)
	{
		if (do_interpolate)
		{
			std::cout.width(35);
			std::cout << std::left   <<"  + FINAL RESOLUTION: ";
			std::cout << global_resol << " (" << fract_resol << ')' << std::endl;
		}
		else
		{
			std::cout.width(35); std::cout << std::left   <<"  + FINAL RESOLUTION: "; std::cout << global_resol<< std::endl;
		}
	}
}

// This masks I1!
void Postprocessing::writeMaps(FileName fn_root) {
	FileName fn_tmp = fn_root + ".mrc";

	I1.setStatisticsInHeader();
	I1.setSamplingRateInHeader(angpix);
	I1.write(fn_tmp);
	if (verb > 0)
	{
		std::cout.width(35); std::cout << std::left   <<"  + Processed map: "; std::cout << fn_tmp<< std::endl;
	}

	// Also write the masked postprocessed map
	if (fn_mask != "")
	{
		fn_tmp = fn_root + "_masked.mrc";
		multiplyInPlaceOmp(I1(), Im());
		I1.setStatisticsInHeader();
		I1.write(fn_tmp);
		if (verb > 0)
		{
			std::cout.width(35); std::cout << std::left   <<"  + Processed masked map: "; std::cout << fn_tmp<< std::endl;
		}
	}
}

void Postprocessing::writeFscXml(MetaDataTable &MDfsc)
{
	FileName fn_fsc = fn_out + "_fsc.xml";
	std::ofstream  fh;
	fh.open((fn_fsc).c_str(), std::ios::out);
	if (!fh)
		REPORT_ERROR( (std::string)"MetaDataTable::write Cannot write to file: " + fn_fsc);

	fh << "<fsc title=\"RELION masked-corrected FSC\" xaxis=\"Resolution (A-1)\" yaxis=\"Correlation Coefficient\">"<<std::endl;

	FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDfsc)
	{
		RFLOAT xx, yy;
		MDfsc.getValue(EMDL_RESOLUTION, xx);
		MDfsc.getValue(EMDL_POSTPROCESS_FSC_TRUE, yy);
		fh << "  <coordinate>" << std::endl;
		fh << "    <x>" << xx << "</x>" << std::endl;
		fh << "    <y>" << yy << "</y>" << std::endl;
		fh << "  </coordinate>" << std::endl;
	}
	fh << "</fsc>" << std::endl;
	fh.close();
}

void Postprocessing::writeFscDat(MetaDataTable &MDfsc)
{
	const std::string fn_fsc = fn_out + "_fsc.dat";

	std::ofstream fh(fn_fsc);

	if (!fh)
	{
		REPORT_ERROR( (std::string)"MetaDataTable::write Cannot write to file: " + fn_fsc);
	}

	for (int i = 0; i < MDfsc.numberOfObjects(); i++)
	{
		const RFLOAT xx = MDfsc.getRfloat(EMDL_RESOLUTION, i);
		const RFLOAT yy = MDfsc.getRfloat(EMDL_POSTPROCESS_FSC_TRUE, i);

		fh << xx << ' ' << yy << '\n';
	}
}

void Postprocessing::run_locres(int rank, int size)
{
	// Read input maps and perform some checks
	initialise();

	// Initialise local-resolution maps, weights etc
	MultidimArray<RFLOAT> I1p, I2p, Ilocres, Ifil, Isumw;
	Ifil.initZeros(I1());
	Ilocres.initZeros(I1());
	Isumw.initZeros(I1());

	// Startup deduplication: compute FT1, FT2 once -> unmasked FSC, FTsum = 0.5*(FT1+FT2),
	// then randomize FT1/FT2 -> I1p/I2p (4 FFTs instead of 7; drops dead Isum & full locmask!)
	FourierTransformer transformer;
	MultidimArray<Complex > FT1, FT2, FTsum;
	transformer.FourierTransform(I1(), FT1, true);
	transformer.FourierTransform(I2(), FT2, true);
	getFSC(FT1, FT2, fsc_unmasked);

	// Pre-sharpen the sum of the two half-maps with the provided MTF curve and adhoc B-factor
	do_fsc_weighting = false;
	averageComplexOmp(FT1, FT2, FTsum);
	divideByMtf(FTsum);
	applyBFactorToMap(FTsum, static_cast<int>(box_x), adhoc_bfac, angpix);

	// Step size of locres-sampling in pixels
	int step_size = ROUND(locres_sampling / angpix);
	if (step_size < 1)
		REPORT_ERROR("Postprocessing::run_locres ERROR: locres_sampling is too small for this pixel size!");
	int maskrad_pix = ROUND(locres_maskrad / angpix);
	int edgewidth_pix = ROUND(locres_edgwidth / angpix);

	// Randomize phases of unmasked maps from user-provided resolution
	int loc_randomize_at = static_cast<int>(box_x * angpix / locres_randomize_fsc);
	if (verb > 0)
	{
		std::cout.width(35); std::cout << std::left << "  + randomize phases beyond: "; std::cout << static_cast<RFLOAT>(box_x) * angpix / loc_randomize_at << " Angstroms" << std::endl;
	}
	// Preserve exact sequential RNG draw order: I1 first, then I2
	I1p.resize(I1());
	I1p.setXmippOrigin();
	randomizePhasesBeyondFourier(FT1, loc_randomize_at);
	transformer.inverseFourierTransform(FT1, I1p);
	FT1.clear();

	I2p.resize(I2());
	I2p.setXmippOrigin();
	randomizePhasesBeyondFourier(FT2, loc_randomize_at);
	transformer.inverseFourierTransform(FT2, I2p);
	FT2.clear();

	// Match calculateFSCtrue shell-0 clamping on fsc_unmasked once upfront
	if (XSIZE(fsc_unmasked) > 0 && DIRECT_A1D_ELEM(fsc_unmasked, 0) <= 0.)
		DIRECT_A1D_ELEM(fsc_unmasked, 0) = 1.;

	// Write an output STAR file with FSC curves, Guinier plots etc
	FileName fn_tmp = fn_out + "_locres_fscs.star";
	std::ofstream  fh;
	if (rank == 0)
	{
		if (verb > 0)
		{
			std::cout.width(35); std::cout << std::left <<"  + Metadata output file: "; std::cout << fn_tmp<< std::endl;
		}

		fh.open((fn_tmp).c_str(), std::ios::out);
		if (!fh)
			REPORT_ERROR( (std::string)"MlOptimiser::write: Cannot write file: " + fn_tmp);
	}

	// Sample the entire volume (within the provided mask)
	int myrad = static_cast<int>(box_x) / 2 - maskrad_pix;
	float myradf = (float)myrad / (float)step_size;
	long int nr_samplings = ROUND((4. * PI / 3.) * (myradf * myradf * myradf));
	if (verb > 0)
	{
		std::cout << " Calculating local resolution in " << nr_samplings << " sampling points ..." << std::endl;
		init_progress_bar(nr_samplings);
	}

	// Precompute (2*R_out + 1)^3 FP64 spherical raised-cosine template once
	const int R_out = std::max(0, maskrad_pix + edgewidth_pix);
	const int L_tpl = 2 * R_out + 1;
	std::vector<double> sphere_tpl(static_cast<size_t>(L_tpl) * static_cast<size_t>(L_tpl) * static_cast<size_t>(L_tpl), 0.0);
	{
		const double r_in = static_cast<double>(maskrad_pix);
		const double r_out_d = static_cast<double>(maskrad_pix + edgewidth_pix);
		const double edge_w = static_cast<double>(edgewidth_pix);
		for (int dz = -R_out; dz <= R_out; dz++)
		{
			const double dz2 = static_cast<double>(dz * dz);
			for (int dy = -R_out; dy <= R_out; dy++)
			{
				const double dzy2 = dz2 + static_cast<double>(dy * dy);
				double *row = &sphere_tpl[(static_cast<size_t>(dz + R_out) * static_cast<size_t>(L_tpl)
				                         + static_cast<size_t>(dy + R_out)) * static_cast<size_t>(L_tpl)];
				for (int dx = -R_out; dx <= R_out; dx++)
				{
					const double d = std::sqrt(dzy2 + static_cast<double>(dx * dx));
					double w;
					if (d > r_out_d)
						w = 0.0;
					else if (d < r_in)
						w = 1.0;
					else if (edge_w > 0.0)
						w = 0.5 - 0.5 * std::cos(PI * (r_out_d - d) / edge_w);
					else
						w = 0.0;
					row[dx + R_out] = w;
				}
			}
		}
	}

	// Pre-collect exact sampling points assigned to this rank in stock loop order
	struct LocalSamplingPoint
	{
		long int kk, ii, jj;
		long int global_nn;
	};
	std::vector<LocalSamplingPoint> my_points;
	{
		const long int z0_l = STARTINGZ(I1()), z1_l = FINISHINGZ(I1());
		const long int y0_l = STARTINGY(I1()), y1_l = FINISHINGY(I1());
		const long int x0_l = STARTINGX(I1()), x1_l = FINISHINGX(I1());
		long int nn = 0;
		for (long int kk = z0_l; kk <= z1_l; kk += step_size)
		{
			for (long int ii = y0_l; ii <= y1_l; ii += step_size)
			{
				for (long int jj = x0_l; jj <= x1_l; jj += step_size)
				{
					float rad = static_cast<float>(std::sqrt(static_cast<double>(kk * kk + ii * ii + jj * jj)));
					if (rad < myrad)
					{
						if (nn % size == rank)
							my_points.push_back({kk, ii, jj, nn});
						nn++;
					}
				}
			}
		}
	}

	// Rank-0 STAR writer & deterministic out-of-order buffer (used by multi-GPU & CPU)
	const RFLOAT box_x_ang = static_cast<RFLOAT>(box_x) * angpix;
	auto writeStarEntry = [&](
		long int kk, long int ii, long int jj,
		float local_resol,
		const RFLOAT *fsc_t_p,
		const RFLOAT *fsc_m_p,
		const RFLOAT *fsc_rm_p,
		long int fsc_len)
	{
		MetaDataTable MDfsc;
		FileName fn_name = "fsc_" + integerToString(kk, 5) + "_" + integerToString(ii, 5) + "_" + integerToString(jj, 5);
		MDfsc.setName(fn_name);
		for (long int i = 0; i < fsc_len; i++)
		{
			MDfsc.addObject();
			RFLOAT res = (i > 0) ? (box_x_ang / (RFLOAT)i) : 999.;
			MDfsc.setValue(EMDL_SPECTRAL_IDX, (int)i);
			MDfsc.setValue(EMDL_RESOLUTION, 1. / res);
			MDfsc.setValue(EMDL_RESOLUTION_ANGSTROM, res);
			MDfsc.setValue(EMDL_POSTPROCESS_FSC_TRUE, fsc_t_p[i]);
			MDfsc.setValue(EMDL_POSTPROCESS_FSC_UNMASKED, DIRECT_A1D_ELEM(fsc_unmasked, i));
			MDfsc.setValue(EMDL_POSTPROCESS_FSC_MASKED, fsc_m_p[i]);
			MDfsc.setValue(EMDL_POSTPROCESS_FSC_RANDOM_MASKED, fsc_rm_p[i]);
		}
		MDfsc.write(fh);
		fh << " kk= " << kk << " ii= " << ii << " jj= " << jj << " local resolution= " << local_resol << std::endl;
	};

	// MAJOR M4: Throttled rank-0 abort (closes fh, MPI_Abort when size > 1, never MPI_Bcast)
	auto triggerAbort = [&]()
	{
		if (rank == 0 && fh.is_open())
			fh.close();
		if (size > 1)
			MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
		else
			exit(RELION_EXIT_ABORTED);
	};

	const bool is_cubic = (box_z == box_y && box_y == box_x && box_x > 0);
	std::vector<uint8_t> point_done(my_points.size(), 0);
	size_t next_star_idx = 0;

	struct BufferedStarRow
	{
		long int kk, ii, jj;
		float local_resol;
		std::vector<RFLOAT> fsc_true;
		std::vector<RFLOAT> fsc_masked;
		std::vector<RFLOAT> fsc_random_masked;
	};
	std::map<size_t, BufferedStarRow> pending_star;

	auto flushPendingStar = [&]()
	{
		if (rank != 0)
			return;
		while (true)
		{
			auto it = pending_star.find(next_star_idx);
			if (it == pending_star.end())
				break;
			const BufferedStarRow &r = it->second;
			writeStarEntry(
				r.kk, r.ii, r.jj, r.local_resol,
				r.fsc_true.data(), r.fsc_masked.data(), r.fsc_random_masked.data(),
				static_cast<long int>(r.fsc_true.size()));
			pending_star.erase(it);
			next_star_idx++;
		}
	};

	const long int locres_barstep = XMIPP_MAX(1L, nr_samplings / 60);
	long int max_progress_shown = 0;
	auto reportProgress = [&](long int global_nn)
	{
		if (verb > 0)
		{
			const long int cap = (nr_samplings > 1) ? (nr_samplings - 1) : nr_samplings;
			const long int target = std::min<long int>(global_nn + 1, cap);
			if (target > max_progress_shown &&
			    (target - max_progress_shown >= locres_barstep || max_progress_shown == 0))
			{
				max_progress_shown = target;
				progress_bar(max_progress_shown);
			}
		}
	};

	// Opt-in --gpu exact FP64 pruned separable 1D batched cuFFT path (cubic volumes only)
	if (do_gpu && !my_points.empty())
	{
#ifdef _CUDA_ENABLED
		if (is_cubic)
		{
			CudaLocresConfig gcfg;
			gcfg.N = static_cast<int>(box_x);
			gcfg.zinit = static_cast<int>(STARTINGZ(I1()));
			gcfg.yinit = static_cast<int>(STARTINGY(I1()));
			gcfg.xinit = static_cast<int>(STARTINGX(I1()));
			gcfg.maskrad_pix = maskrad_pix;
			gcfg.edgewidth_pix = edgewidth_pix;
			gcfg.randomize_at = loc_randomize_at;
			gcfg.filter_edge_width = filter_edge_width;
			gcfg.angpix = static_cast<double>(angpix);
			gcfg.locres_minres = static_cast<double>(locres_minres);
			gcfg.rank = rank;
			gcfg.mpi_size = size;
			gcfg.verb = verb;
			gcfg.nr_samplings = nr_samplings;
			gcfg.gpu_ids = gpu_ids;
			gcfg.min_free_bytes = min_free_gpu_bytes;

			std::vector<CudaLocresPoint> gpu_pts(my_points.size());
			for (size_t idx = 0; idx < my_points.size(); idx++)
				gpu_pts[idx] = { my_points[idx].kk, my_points[idx].ii, my_points[idx].jj, my_points[idx].global_nn };

			const int zinit_i = gcfg.zinit;
			const int yinit_i = gcfg.yinit;
			const int xinit_i = gcfg.xinit;

			auto onPointDone = [&](
				size_t local_idx,
				const double *bbox_fil,
				int z0, int y0, int x0,
				int Lz, int Ly, int Lx,
				const CudaLocresPointResult &res)
			{
				const int cz = static_cast<int>(res.jj) - zinit_i;
				const int cy = static_cast<int>(res.ii) - yinit_i;
				const int cx = static_cast<int>(res.kk) - xinit_i;
				const int dz_off = (z0 - cz) + R_out;
				const int dy_off = (y0 - cy) + R_out;
				const int dx_off = (x0 - cx) + R_out;

				for (int dz = 0; dz < Lz; dz++)
				{
					const long int z = z0 + dz;
					for (int dy = 0; dy < Ly; dy++)
					{
						const long int y = y0 + dy;
						const double *tpl_row = &sphere_tpl[(static_cast<size_t>(dz + dz_off) * static_cast<size_t>(L_tpl)
						                                   + static_cast<size_t>(dy + dy_off)) * static_cast<size_t>(L_tpl)
						                                   + static_cast<size_t>(dx_off)];
						const double *fil_in = bbox_fil ? (bbox_fil + (static_cast<size_t>(dz) * static_cast<size_t>(Ly) + static_cast<size_t>(dy)) * static_cast<size_t>(Lx)) : nullptr;
						RFLOAT *fil_row    = &DIRECT_A3D_ELEM(Ifil,    z, y, x0);
						RFLOAT *locres_row = &DIRECT_A3D_ELEM(Ilocres, z, y, x0);
						RFLOAT *sumw_row   = &DIRECT_A3D_ELEM(Isumw,   z, y, x0);
						if (fil_in)
						{
							for (int dx = 0; dx < Lx; dx++)
							{
								const double w = tpl_row[dx];
								if (w > 0.0)
								{
									fil_row[dx]    += static_cast<RFLOAT>(w * fil_in[dx]);
									locres_row[dx] += static_cast<RFLOAT>(w) / static_cast<RFLOAT>(res.local_resol);
									sumw_row[dx]   += static_cast<RFLOAT>(w);
								}
							}
						}
						else
						{
							for (int dx = 0; dx < Lx; dx++)
							{
								const double w = tpl_row[dx];
								if (w > 0.0)
								{
									locres_row[dx] += static_cast<RFLOAT>(w) / static_cast<RFLOAT>(res.local_resol);
									sumw_row[dx]   += static_cast<RFLOAT>(w);
								}
							}
						}
					}
				}

				if (rank == 0)
				{
					BufferedStarRow row;
					row.kk = res.kk;
					row.ii = res.ii;
					row.jj = res.jj;
					row.local_resol = res.local_resol;
					row.fsc_true = res.fsc_true;
					row.fsc_masked = res.fsc_masked;
					row.fsc_random_masked = res.fsc_random_masked;
					pending_star.emplace(local_idx, std::move(row));
					flushPendingStar();
				}
				reportProgress(res.global_nn);
			};

			auto shouldAbort = [&]() -> bool
			{
				return pipeline_control_check_abort_job();
			};

			bool gpu_aborted = false;
			std::string gpu_fail_reason;
			const bool gpu_ok = cudaPostprocessRunLocres(
				gcfg,
				MULTIDIM_ARRAY(I1()),
				MULTIDIM_ARRAY(I2()),
				MULTIDIM_ARRAY(I1p),
				MULTIDIM_ARRAY(I2p),
				MULTIDIM_ARRAY(FTsum),
				MULTIDIM_ARRAY(fsc_unmasked),
				sphere_tpl.data(),
				R_out,
				gpu_pts,
				point_done,
				onPointDone,
				shouldAbort,
				gpu_aborted,
				gpu_fail_reason);

			if (gpu_aborted)
				triggerAbort();

			if (!gpu_ok && verb > 0)
			{
				std::cerr << "+ WARNING: GPU --locres fallback to CPU (" << gpu_fail_reason << ")." << std::endl;
			}
		}
		else if (verb > 0)
		{
			std::cerr << "+ WARNING: Non-cubic volume detected for --locres; using CPU fallback." << std::endl;
		}
#else
		if (verb > 0)
			std::cerr << "+ WARNING: Relion was compiled without CUDA - ignoring --gpu and running on CPU." << std::endl;
#endif
	}

	// Count remaining unprocessed points (0 if GPU completed all points)
	bool has_remaining = false;
	for (size_t idx = 0; idx < my_points.size(); idx++)
	{
		if (!point_done[idx])
		{
			has_remaining = true;
			break;
		}
	}

	if (has_remaining && is_cubic)
	{
		// Exact Pruned Separable 3D FFT CPU Path (full N^3 frequency grid, never crops box!)
		const int N = static_cast<int>(box_x);
		const int H = N / 2 + 1;
		const int N_pad = (N + 7) & ~7;
		const int L_max = std::min(N, L_tpl);
		const long long H2 = static_cast<long long>(H) * static_cast<long long>(H);
		const double inv_n3 = 1.0 / (static_cast<double>(N) * static_cast<double>(N) * static_cast<double>(N));
		const int zinit_i = static_cast<int>(STARTINGZ(I1()));
		const int yinit_i = static_cast<int>(STARTINGY(I1()));
		const int xinit_i = static_cast<int>(STARTINGX(I1()));

		int nthreads = 1;
#ifdef _OPENMP
		nthreads = std::max(1, omp_get_max_threads());
#endif
		// Create single-threaded 1D FFTW plans ONCE before the sampling loop
		PrunedFft1DPlans plans1d;
		plans1d.create(N);

		const int T_KX = (L_max <= 128) ? 4 : 1;

		// Compact cross-stage scratch (S1 reused as B_inv during inverse pass!)
		std::vector<Complex> S1(static_cast<size_t>(L_max) * static_cast<size_t>(H) * static_cast<size_t>(L_max));
		std::vector<Complex> S2(static_cast<size_t>(L_max) * static_cast<size_t>(H) * static_cast<size_t>(L_max));

		// Per-thread aligned scratch buffers (reused across all sampling points)
		struct ThreadScratch
		{
			FftwAlignedBuf<RFLOAT> rx1, rx2;
			FftwAlignedBuf<RelionFftwComplex> fx1, fx2;
			FftwAlignedBuf<RelionFftwComplex> cy1_in, cy2_in;
			FftwAlignedBuf<RelionFftwComplex> cz1_in, cz2_in, cz1_out, cz2_out;
			FftwAlignedBuf<RelionFftwComplex> slab1, slab2;
			FftwAlignedBuf<RelionFftwComplex> fz_tile[4];
			FftwAlignedBuf<RelionFftwComplex> inv_slab;
			FftwAlignedBuf<RelionFftwComplex> cx_tmp;
		};
		std::vector<ThreadScratch> tbuf(static_cast<size_t>(nthreads));
		for (int t = 0; t < nthreads; t++)
		{
			tbuf[static_cast<size_t>(t)].rx1.alloc(static_cast<size_t>(N));
			tbuf[static_cast<size_t>(t)].rx2.alloc(static_cast<size_t>(N));
			tbuf[static_cast<size_t>(t)].fx1.alloc(static_cast<size_t>(H));
			tbuf[static_cast<size_t>(t)].fx2.alloc(static_cast<size_t>(H));
			tbuf[static_cast<size_t>(t)].cy1_in.alloc(static_cast<size_t>(N));
			tbuf[static_cast<size_t>(t)].cy2_in.alloc(static_cast<size_t>(N));
			tbuf[static_cast<size_t>(t)].cz1_in.alloc(static_cast<size_t>(N));
			tbuf[static_cast<size_t>(t)].cz2_in.alloc(static_cast<size_t>(N));
			tbuf[static_cast<size_t>(t)].cz1_out.alloc(static_cast<size_t>(N));
			tbuf[static_cast<size_t>(t)].cz2_out.alloc(static_cast<size_t>(N));
			tbuf[static_cast<size_t>(t)].slab1.alloc(static_cast<size_t>(L_max) * static_cast<size_t>(N_pad));
			tbuf[static_cast<size_t>(t)].slab2.alloc(static_cast<size_t>(L_max) * static_cast<size_t>(N_pad));
			for (int q = 0; q < T_KX; q++)
				tbuf[static_cast<size_t>(t)].fz_tile[q].alloc(static_cast<size_t>(N));
			tbuf[static_cast<size_t>(t)].inv_slab.alloc(static_cast<size_t>(T_KX) * static_cast<size_t>(L_max) * static_cast<size_t>(N_pad));
			tbuf[static_cast<size_t>(t)].cx_tmp.alloc(static_cast<size_t>(H));
		}

		std::vector<double> t_num(static_cast<size_t>(nthreads) * static_cast<size_t>(H));
		std::vector<double> t_den1(static_cast<size_t>(nthreads) * static_cast<size_t>(H));
		std::vector<double> t_den2(static_cast<size_t>(nthreads) * static_cast<size_t>(H));
		std::vector<double> fsc_w(static_cast<size_t>(H), 0.0);

		// Helper: Exact Pruned Separable 3D Forward FFT + L1/L2-Fused getFSC
		auto prunedForwardFsc = [&](
			const MultidimArray<RFLOAT> &M1,
			const MultidimArray<RFLOAT> &M2,
			int z0, int z1, int y0, int y1, int x0, int x1,
			int Lz, int Ly, int Lx,
			int dz_off, int dy_off, int dx_off,
			MultidimArray<RFLOAT> &fsc_out)
		{
			std::fill(t_num.begin(), t_num.end(), 0.0);
			std::fill(t_den1.begin(), t_den1.end(), 0.0);
			std::fill(t_den2.begin(), t_den2.end(), 0.0);

			#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
			{
				int tid = 0;
#ifdef _OPENMP
				tid = omp_get_thread_num();
#endif
				ThreadScratch &ts = tbuf[static_cast<size_t>(tid)];
				RFLOAT *rx1 = ts.rx1.ptr;
				RFLOAT *rx2 = ts.rx2.ptr;
				RelionFftwComplex *fx1 = ts.fx1.ptr;
				RelionFftwComplex *fx2 = ts.fx2.ptr;

				// Stage 1: 1D X r2c length N on Lz * Ly rows -> compact S1/S2 [Lz][H][Ly]
				const int total_rows = Lz * Ly;
				#pragma omp for schedule(static)
				for (int r = 0; r < total_rows; r++)
				{
					const int dz = r / Ly;
					const int dy = r - dz * Ly;
					const long int z = z0 + dz;
					const long int y = y0 + dy;

					if (x0 > 0)
					{
						std::memset(rx1, 0, static_cast<size_t>(x0) * sizeof(RFLOAT));
						std::memset(rx2, 0, static_cast<size_t>(x0) * sizeof(RFLOAT));
					}
					if (x1 + 1 < N)
					{
						std::memset(rx1 + x1 + 1, 0, static_cast<size_t>(N - 1 - x1) * sizeof(RFLOAT));
						std::memset(rx2 + x1 + 1, 0, static_cast<size_t>(N - 1 - x1) * sizeof(RFLOAT));
					}

					const RFLOAT *m1_row = &DIRECT_A3D_ELEM(M1, z, y, x0);
					const RFLOAT *m2_row = &DIRECT_A3D_ELEM(M2, z, y, x0);
					const double *tpl_row = &sphere_tpl[(static_cast<size_t>(dz + dz_off) * static_cast<size_t>(L_tpl)
					                                   + static_cast<size_t>(dy + dy_off)) * static_cast<size_t>(L_tpl)
					                                   + static_cast<size_t>(dx_off)];
					for (int dx = 0; dx < Lx; dx++)
					{
						const double wn = tpl_row[dx] * inv_n3;
						rx1[x0 + dx] = static_cast<RFLOAT>(static_cast<double>(m1_row[dx]) * wn);
						rx2[x0 + dx] = static_cast<RFLOAT>(static_cast<double>(m2_row[dx]) * wn);
					}

					execR2C1D(plans1d.plan_r2c_x, rx1, fx1);
					execR2C1D(plans1d.plan_r2c_x, rx2, fx2);

					const size_t dz_base = static_cast<size_t>(dz) * static_cast<size_t>(H) * static_cast<size_t>(Ly) + static_cast<size_t>(dy);
					for (int kx = 0; kx < H; kx++)
					{
						const size_t sidx = dz_base + static_cast<size_t>(kx) * static_cast<size_t>(Ly);
						S1[sidx] = Complex(fx1[kx][0], fx1[kx][1]);
						S2[sidx] = Complex(fx2[kx][0], fx2[kx][1]);
					}
				}
				// Implicit barrier at end of Stage 1 omp for!

				// Stage 2 (Y 1D c2c) + Stage 3 (Z 1D c2c) fused per kx in L1/L2 cache!
				RelionFftwComplex *cy1_in = ts.cy1_in.ptr;
				RelionFftwComplex *cy2_in = ts.cy2_in.ptr;
				RelionFftwComplex *cz1_in = ts.cz1_in.ptr;
				RelionFftwComplex *cz2_in = ts.cz2_in.ptr;
				RelionFftwComplex *cz1_out = ts.cz1_out.ptr;
				RelionFftwComplex *cz2_out = ts.cz2_out.ptr;
				RelionFftwComplex *slab1 = ts.slab1.ptr;
				RelionFftwComplex *slab2 = ts.slab2.ptr;
				double *lnum = &t_num[static_cast<size_t>(tid) * static_cast<size_t>(H)];
				double *lden1 = &t_den1[static_cast<size_t>(tid) * static_cast<size_t>(H)];
				double *lden2 = &t_den2[static_cast<size_t>(tid) * static_cast<size_t>(H)];

				#pragma omp for schedule(static, 1)
				for (int kx = 0; kx < H; kx++)
				{
					const long long kx2 = static_cast<long long>(kx) * static_cast<long long>(kx);
					const int ky_max = exactIntSqrtLess(H2 - kx2);
					if (ky_max < 0)
						continue;

					// Stage 2: Lz 1D Y-FFTs into L2-resident slab1, slab2 [Lz][N_pad]
					for (int dz = 0; dz < Lz; dz++)
					{
						if (y0 > 0)
						{
							std::memset(cy1_in, 0, static_cast<size_t>(y0) * sizeof(RelionFftwComplex));
							std::memset(cy2_in, 0, static_cast<size_t>(y0) * sizeof(RelionFftwComplex));
						}
						if (y1 + 1 < N)
						{
							std::memset(cy1_in + y1 + 1, 0, static_cast<size_t>(N - 1 - y1) * sizeof(RelionFftwComplex));
							std::memset(cy2_in + y1 + 1, 0, static_cast<size_t>(N - 1 - y1) * sizeof(RelionFftwComplex));
						}
						const size_t sbase = (static_cast<size_t>(dz) * static_cast<size_t>(H) + static_cast<size_t>(kx)) * static_cast<size_t>(Ly);
						for (int dy = 0; dy < Ly; dy++)
						{
							cy1_in[y0 + dy][0] = S1[sbase + dy].real;
							cy1_in[y0 + dy][1] = S1[sbase + dy].imag;
							cy2_in[y0 + dy][0] = S2[sbase + dy].real;
							cy2_in[y0 + dy][1] = S2[sbase + dy].imag;
						}
						execC2C1D(plans1d.plan_c2c_fwd, cy1_in, slab1 + static_cast<size_t>(dz) * static_cast<size_t>(N_pad));
						execC2C1D(plans1d.plan_c2c_fwd, cy2_in, slab2 + static_cast<size_t>(dz) * static_cast<size_t>(N_pad));
					}

					// Stage 3: 1D Z-FFTs on Nyquist disk ky^2 + kx^2 < H^2 fused with L1 getFSC accumulation
					auto processKy = [&](int ky, long long ip)
					{
						const long long d2_xy = ip * ip + kx2;
						const int kp_max = exactIntSqrtLess(H2 - d2_xy);
						if (kp_max < 0)
							return;

						if (z0 > 0)
						{
							std::memset(cz1_in, 0, static_cast<size_t>(z0) * sizeof(RelionFftwComplex));
							std::memset(cz2_in, 0, static_cast<size_t>(z0) * sizeof(RelionFftwComplex));
						}
						if (z1 + 1 < N)
						{
							std::memset(cz1_in + z1 + 1, 0, static_cast<size_t>(N - 1 - z1) * sizeof(RelionFftwComplex));
							std::memset(cz2_in + z1 + 1, 0, static_cast<size_t>(N - 1 - z1) * sizeof(RelionFftwComplex));
						}
						for (int dz = 0; dz < Lz; dz++)
						{
							const size_t off = static_cast<size_t>(dz) * static_cast<size_t>(N_pad) + static_cast<size_t>(ky);
							cz1_in[z0 + dz][0] = slab1[off][0];
							cz1_in[z0 + dz][1] = slab1[off][1];
							cz2_in[z0 + dz][0] = slab2[off][0];
							cz2_in[z0 + dz][1] = slab2[off][1];
						}

						execC2C1D(plans1d.plan_c2c_fwd, cz1_in, cz1_out);
						execC2C1D(plans1d.plan_c2c_fwd, cz2_in, cz2_out);

						const int kz_pos_end = std::min(kp_max, H - 1);
						for (int kz = 0; kz <= kz_pos_end; kz++)
						{
							const long long r2 = static_cast<long long>(kz) * static_cast<long long>(kz) + d2_xy;
							const int idx = ROUND(std::sqrt(static_cast<double>(r2)));
							if (idx < H)
							{
								const double a1 = static_cast<double>(cz1_out[kz][0]), b1 = static_cast<double>(cz1_out[kz][1]);
								const double a2 = static_cast<double>(cz2_out[kz][0]), b2 = static_cast<double>(cz2_out[kz][1]);
								lnum[idx]  += a1 * a2 + b1 * b2;
								lden1[idx] += a1 * a1 + b1 * b1;
								lden2[idx] += a2 * a2 + b2 * b2;
							}
						}
						const int kz_neg_beg = std::max(H, N - kp_max);
						for (int kz = kz_neg_beg; kz < N; kz++)
						{
							const long long kp = kz - N;
							const long long r2 = kp * kp + d2_xy;
							const int idx = ROUND(std::sqrt(static_cast<double>(r2)));
							if (idx < H)
							{
								const double a1 = static_cast<double>(cz1_out[kz][0]), b1 = static_cast<double>(cz1_out[kz][1]);
								const double a2 = static_cast<double>(cz2_out[kz][0]), b2 = static_cast<double>(cz2_out[kz][1]);
								lnum[idx]  += a1 * a2 + b1 * b2;
								lden1[idx] += a1 * a1 + b1 * b1;
								lden2[idx] += a2 * a2 + b2 * b2;
							}
						}
					};

					const int ky_pos_end = std::min(ky_max, H - 1);
					for (int ky = 0; ky <= ky_pos_end; ky++)
						processKy(ky, ky);
					const int ky_neg_beg = std::max(H, N - ky_max);
					for (int ky = ky_neg_beg; ky < N; ky++)
						processKy(ky, ky - N);
				}
			}

			// Deterministic thread-ordered shell reduction
			fsc_out.resize(H);
			for (int s = 0; s < H; s++)
			{
				double sn = 0.0, sd1 = 0.0, sd2 = 0.0;
				for (int t = 0; t < nthreads; t++)
				{
					sn  += t_num[static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(s)];
					sd1 += t_den1[static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(s)];
					sd2 += t_den2[static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(s)];
				}
				DIRECT_A1D_ELEM(fsc_out, s) = static_cast<RFLOAT>(sn / std::sqrt(sd1 * sd2));
			}
		};

		size_t processed_local = 0;
		for (size_t local_idx = 0; local_idx < my_points.size(); local_idx++)
		{
			if (point_done[local_idx])
				continue;

			const LocalSamplingPoint &pt = my_points[local_idx];
			const long int kk = pt.kk, ii = pt.ii, jj = pt.jj;

			// Preserve stock center mapping: raisedCosineMask(..., kk, ii, jj) -> cx=kk, cy=ii, cz=jj
			const int cz = static_cast<int>(jj) - zinit_i;
			const int cy = static_cast<int>(ii) - yinit_i;
			const int cx = static_cast<int>(kk) - xinit_i;

			const int z0 = std::max(0, cz - R_out);
			const int z1 = std::min(N - 1, cz + R_out);
			const int y0 = std::max(0, cy - R_out);
			const int y1 = std::min(N - 1, cy + R_out);
			const int x0 = std::max(0, cx - R_out);
			const int x1 = std::min(N - 1, cx + R_out);

			const int Lz = z1 - z0 + 1;
			const int Ly = y1 - y0 + 1;
			const int Lx = x1 - x0 + 1;
			if (Lz <= 0 || Ly <= 0 || Lx <= 0)
			{
				point_done[local_idx] = 1;
				continue;
			}
			const int dz_off = (z0 - cz) + R_out;
			const int dy_off = (y0 - cy) + R_out;
			const int dx_off = (x0 - cx) + R_out;

			// Forward Pair A: masked half-maps -> fsc_masked
			prunedForwardFsc(I1(), I2(), z0, z1, y0, y1, x0, x1, Lz, Ly, Lx, dz_off, dy_off, dx_off, fsc_masked);

			// Forward Pair B: masked randomized-phase half-maps -> fsc_random_masked
			prunedForwardFsc(I1p, I2p, z0, z1, y0, y1, x0, x1, Lz, Ly, Lx, dz_off, dy_off, dx_off, fsc_random_masked);

			// Calculate FSC_true
			calculateFSCtrue(fsc_true, fsc_unmasked, fsc_masked, fsc_random_masked, loc_randomize_at);

			float local_resol = 999.f;
			FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fsc_true)
			{
				if (DIRECT_A1D_ELEM(fsc_true, i) < 0.143)
					break;
				local_resol = (i > 0) ? static_cast<float>(box_x_ang / (RFLOAT)i) : 999.f;
			}
			local_resol = XMIPP_MIN(locres_minres, local_resol);

			if (rank == 0)
			{
				if (local_idx == next_star_idx)
				{
					writeStarEntry(
						kk, ii, jj, local_resol,
						MULTIDIM_ARRAY(fsc_true), MULTIDIM_ARRAY(fsc_masked), MULTIDIM_ARRAY(fsc_random_masked),
						XSIZE(fsc_true));
					next_star_idx++;
					flushPendingStar();
				}
				else
				{
					BufferedStarRow row;
					row.kk = kk; row.ii = ii; row.jj = jj;
					row.local_resol = local_resol;
					row.fsc_true.assign(MULTIDIM_ARRAY(fsc_true), MULTIDIM_ARRAY(fsc_true) + XSIZE(fsc_true));
					row.fsc_masked.assign(MULTIDIM_ARRAY(fsc_masked), MULTIDIM_ARRAY(fsc_masked) + XSIZE(fsc_masked));
					row.fsc_random_masked.assign(MULTIDIM_ARRAY(fsc_random_masked), MULTIDIM_ARRAY(fsc_random_masked) + XSIZE(fsc_random_masked));
					pending_star.emplace(local_idx, std::move(row));
					flushPendingStar();
				}
			}

			// Exact combined filter cutoff r2_cut = min(r2_fsc_max, r2_lp_max)
			int ires_max = 0;
			FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fsc_true)
			{
				if (DIRECT_A1D_ELEM(fsc_true, i) < 0.0001)
					break;
				ires_max = static_cast<int>(i);
			}
			for (int s = 0; s <= ires_max; s++)
			{
				const double fsc = static_cast<double>(DIRECT_A1D_ELEM(fsc_true, s));
				fsc_w[static_cast<size_t>(s)] = (fsc > 0.0) ? std::sqrt((2.0 * fsc) / (1.0 + fsc)) : 0.0;
			}
			const long long r2_fsc_max = static_cast<long long>(ires_max) * static_cast<long long>(ires_max) + static_cast<long long>(ires_max);

			const int ires_filter = ROUND((static_cast<double>(N) * static_cast<double>(angpix)) / static_cast<double>(local_resol));
			const int edge_half = filter_edge_width / 2;
			const double edge_low = std::max(0.0, static_cast<double>(ires_filter - edge_half) / static_cast<double>(N));
			const double edge_high = std::min(static_cast<double>(H), static_cast<double>(ires_filter + edge_half) / static_cast<double>(N));
			const double edge_width = edge_high - edge_low;
			const double lo_lim = std::max(0.0, edge_low * static_cast<double>(N) * (1.0 - 1e-12) - 1e-9);
			const double r2_lo_safe = lo_lim * lo_lim;

			long long r2_cut = -1;
			if (edge_high >= 0.0)
			{
				const double hi_lim = std::max(0.0, edge_high * static_cast<double>(N) * (1.0 + 1e-12) + 1e-9);
				const long long r2_lp_max = static_cast<long long>(std::ceil(hi_lim * hi_lim));
				r2_cut = std::min(r2_fsc_max, r2_lp_max);
			}

			if (r2_cut < 0)
			{
				// Filtered volume is identically zero; still accumulate Ilocres and Isumw on bbox
				for (int dz = 0; dz < Lz; dz++)
				{
					const long int z = z0 + dz;
					for (int dy = 0; dy < Ly; dy++)
					{
						const long int y = y0 + dy;
						const double *tpl_row = &sphere_tpl[(static_cast<size_t>(dz + dz_off) * static_cast<size_t>(L_tpl)
						                                   + static_cast<size_t>(dy + dy_off)) * static_cast<size_t>(L_tpl)
						                                   + static_cast<size_t>(dx_off)];
						RFLOAT *locres_row = &DIRECT_A3D_ELEM(Ilocres, z, y, x0);
						RFLOAT *sumw_row   = &DIRECT_A3D_ELEM(Isumw,   z, y, x0);
						for (int dx = 0; dx < Lx; dx++)
						{
							const double w = tpl_row[dx];
							if (w > 0.0)
							{
								locres_row[dx] += static_cast<RFLOAT>(w) / static_cast<RFLOAT>(local_resol);
								sumw_row[dx]   += static_cast<RFLOAT>(w);
							}
						}
					}
				}
			}
			else
			{
				// Exact Pruned Separable 3D Inverse FFT (Z -> Y -> X c2r, NO 1/N^3 double-division!)
				const int r_cut_int = exactIntSqrtLeq(r2_cut);
				const int kx_max = std::min(r_cut_int, H - 1);
				const int num_tiles = (kx_max + T_KX) / T_KX;
				Complex *B_inv = S1.data(); // Reuse S1 as [Lz * Ly][H]
				const double inv_N = 1.0 / static_cast<double>(N);

				#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
				{
					int tid = 0;
#ifdef _OPENMP
					tid = omp_get_thread_num();
#endif
					ThreadScratch &ts = tbuf[static_cast<size_t>(tid)];
					RelionFftwComplex *cz_out = ts.cz1_out.ptr;
					RelionFftwComplex *cy_out = ts.cz2_out.ptr;
					RelionFftwComplex *inv_slab = ts.inv_slab.ptr;

					// Stage 1 (Fused Filter + Z FFTW_BACKWARD) + Stage 2 (Y FFTW_BACKWARD) per cache-line kx tile
					#pragma omp for schedule(static, 1)
					for (int tile_idx = 0; tile_idx < num_tiles; tile_idx++)
					{
						const int kx0 = tile_idx * T_KX;
						const int tw = std::min(T_KX, kx_max + 1 - kx0);
						std::memset(inv_slab, 0, static_cast<size_t>(tw) * static_cast<size_t>(Lz) * static_cast<size_t>(N_pad) * sizeof(RelionFftwComplex));

						const long long kx0_2 = static_cast<long long>(kx0) * static_cast<long long>(kx0);
						const int ky_max_tile = exactIntSqrtLeq(r2_cut - kx0_2);

						auto processInvKy = [&](int ky, long long ip)
						{
							const long long ip2 = ip * ip;
							int tw_active = 0;
							for (int t = 0; t < tw; t++)
							{
								const long long kx = kx0 + t;
								if (ip2 + kx * kx <= r2_cut)
									tw_active = t + 1;
								else
									break;
							}
							if (tw_active <= 0)
								return;

							for (int t = 0; t < tw_active; t++)
								std::memset(ts.fz_tile[t].ptr, 0, static_cast<size_t>(N) * sizeof(RelionFftwComplex));

							const int kp_max_row = exactIntSqrtLeq(r2_cut - ip2 - kx0_2);

							auto fillKz = [&](int kz, long long kp)
							{
								const long long kip2 = kp * kp + ip2;
								const Complex *ft_ptr = &DIRECT_A3D_ELEM(FTsum, kz, ky, kx0);
								for (int t = 0; t < tw_active; t++)
								{
									const long long kx = kx0 + t;
									const long long r2 = kip2 + kx * kx;
									if (r2 > r2_cut)
										break;
									const double r = std::sqrt(static_cast<double>(r2));
									const int ires = ROUND(r);
									if (ires > ires_max)
										continue;
									double w = fsc_w[static_cast<size_t>(ires)];
									if (w == 0.0)
										continue;
									if (static_cast<double>(r2) >= r2_lo_safe)
									{
										const double res = r * inv_N;
										if (res > edge_high)
											continue;
										if (res >= edge_low && edge_width > 0.0)
											w *= (0.5 + 0.5 * std::cos(PI * (res - edge_low) / edge_width));
									}
									ts.fz_tile[t].ptr[kz][0] = static_cast<RFLOAT>(static_cast<double>(ft_ptr[t].real) * w);
									ts.fz_tile[t].ptr[kz][1] = static_cast<RFLOAT>(static_cast<double>(ft_ptr[t].imag) * w);
								}
							};

							const int kz_pos_end = std::min(kp_max_row, H - 1);
							for (int kz = 0; kz <= kz_pos_end; kz++)
								fillKz(kz, kz);
							const int kz_neg_beg = std::max(H, N - kp_max_row);
							for (int kz = kz_neg_beg; kz < N; kz++)
								fillKz(kz, kz - N);

							for (int t = 0; t < tw_active; t++)
							{
								execC2C1D(plans1d.plan_c2c_bwd, ts.fz_tile[t].ptr, cz_out);
								const size_t t_base = static_cast<size_t>(t) * static_cast<size_t>(Lz) * static_cast<size_t>(N_pad);
								for (int dz = 0; dz < Lz; dz++)
								{
									const size_t dst_off = t_base + static_cast<size_t>(dz) * static_cast<size_t>(N_pad) + static_cast<size_t>(ky);
									inv_slab[dst_off][0] = cz_out[z0 + dz][0];
									inv_slab[dst_off][1] = cz_out[z0 + dz][1];
								}
							}
						};

						if (ky_max_tile >= 0)
						{
							const int ky_pos_end = std::min(ky_max_tile, H - 1);
							for (int ky = 0; ky <= ky_pos_end; ky++)
								processInvKy(ky, ky);
							const int ky_neg_beg = std::max(H, N - ky_max_tile);
							for (int ky = ky_neg_beg; ky < N; ky++)
								processInvKy(ky, ky - N);
						}

						// Stage 2: 1D Y FFTW_BACKWARD storing only y in [y0..y1] into B_inv
						for (int t = 0; t < tw; t++)
						{
							const int kx = kx0 + t;
							const size_t t_base = static_cast<size_t>(t) * static_cast<size_t>(Lz) * static_cast<size_t>(N_pad);
							for (int dz = 0; dz < Lz; dz++)
							{
								execC2C1D(plans1d.plan_c2c_bwd, inv_slab + t_base + static_cast<size_t>(dz) * static_cast<size_t>(N_pad), cy_out);
								const size_t dz_row_base = static_cast<size_t>(dz) * static_cast<size_t>(Ly);
								for (int dy = 0; dy < Ly; dy++)
								{
									B_inv[(dz_row_base + static_cast<size_t>(dy)) * static_cast<size_t>(H) + static_cast<size_t>(kx)] =
										Complex(cy_out[y0 + dy][0], cy_out[y0 + dy][1]);
								}
							}
						}
					}
					// Implicit barrier before Stage 3!

					// Stage 3: 1D X c2r using temporary aligned L1 cx_tmp (NO 1/N^3!) + immediate bbox accumulation
					RelionFftwComplex *cx_tmp = ts.cx_tmp.ptr;
					RFLOAT *rx_out = ts.rx1.ptr;
					const int total_rows = Lz * Ly;
					#pragma omp for schedule(static)
					for (int r = 0; r < total_rows; r++)
					{
						const int dz = r / Ly;
						const int dy = r - dz * Ly;
						const Complex *src_row = B_inv + static_cast<size_t>(r) * static_cast<size_t>(H);
						for (int kx = 0; kx <= kx_max; kx++)
						{
							cx_tmp[kx][0] = src_row[kx].real;
							cx_tmp[kx][1] = src_row[kx].imag;
						}
						if (kx_max + 1 < H)
						{
							std::memset(cx_tmp + kx_max + 1, 0, static_cast<size_t>(H - 1 - kx_max) * sizeof(RelionFftwComplex));
						}

						execC2R1D(plans1d.plan_c2r_x, cx_tmp, rx_out);

						const double *tpl_row = &sphere_tpl[(static_cast<size_t>(dz + dz_off) * static_cast<size_t>(L_tpl)
						                                   + static_cast<size_t>(dy + dy_off)) * static_cast<size_t>(L_tpl)
						                                   + static_cast<size_t>(dx_off)];
						RFLOAT *fil_row    = &DIRECT_A3D_ELEM(Ifil,    z0 + dz, y0 + dy, x0);
						RFLOAT *locres_row = &DIRECT_A3D_ELEM(Ilocres, z0 + dz, y0 + dy, x0);
						RFLOAT *sumw_row   = &DIRECT_A3D_ELEM(Isumw,   z0 + dz, y0 + dy, x0);
						for (int dx = 0; dx < Lx; dx++)
						{
							const double w = tpl_row[dx];
							if (w > 0.0)
							{
								fil_row[dx]    += static_cast<RFLOAT>(w * static_cast<double>(rx_out[x0 + dx]));
								locres_row[dx] += static_cast<RFLOAT>(w) / static_cast<RFLOAT>(local_resol);
								sumw_row[dx]   += static_cast<RFLOAT>(w);
							}
						}
					}
				}
			}

			point_done[local_idx] = 1;
			processed_local++;
			reportProgress(pt.global_nn);

			// MAJOR M4: Throttled rank-0 abort check every 16 processed points
			if (rank == 0 && (processed_local % 16 == 0) && pipeline_control_check_abort_job())
				triggerAbort();
		}
	}
	else if (has_remaining)
	{
		// Non-cubic fallback: standard full 3D FFT with reused multi-threaded FourierTransformer + sphere_tpl bbox
		MultidimArray<RFLOAT> I1m, I2m;
		I1m.resize(I1());
		I2m.resize(I1());
		MultidimArray<Complex> FTa, FTb, FT;
		const long int zinit_l = STARTINGZ(I1());
		const long int yinit_l = STARTINGY(I1());
		const long int xinit_l = STARTINGX(I1());

		size_t processed_local = 0;
		for (size_t local_idx = 0; local_idx < my_points.size(); local_idx++)
		{
			if (point_done[local_idx])
				continue;

			const LocalSamplingPoint &pt = my_points[local_idx];
			const long int kk = pt.kk, ii = pt.ii, jj = pt.jj;

			const long int cz = jj - zinit_l;
			const long int cy = ii - yinit_l;
			const long int cx = kk - xinit_l;

			const long int z0 = std::max<long int>(0, cz - R_out);
			const long int z1 = std::min<long int>(box_z - 1, cz + R_out);
			const long int y0 = std::max<long int>(0, cy - R_out);
			const long int y1 = std::min<long int>(box_y - 1, cy + R_out);
			const long int x0 = std::max<long int>(0, cx - R_out);
			const long int x1 = std::min<long int>(box_x - 1, cx + R_out);
			const long int Lz = z1 - z0 + 1;
			const long int Ly = y1 - y0 + 1;
			const long int Lx = x1 - x0 + 1;
			if (Lz <= 0 || Ly <= 0 || Lx <= 0)
			{
				point_done[local_idx] = 1;
				continue;
			}
			const long int dz_off = (z0 - cz) + R_out;
			const long int dy_off = (y0 - cy) + R_out;
			const long int dx_off = (x0 - cx) + R_out;

			auto fillMaskedPair = [&](const MultidimArray<RFLOAT> &A, const MultidimArray<RFLOAT> &B)
			{
				I1m.initZeros();
				I2m.initZeros();
				for (long int dz = 0; dz < Lz; dz++)
				{
					const long int z = z0 + dz;
					for (long int dy = 0; dy < Ly; dy++)
					{
						const long int y = y0 + dy;
						const double *tpl_row = &sphere_tpl[(static_cast<size_t>(dz + dz_off) * static_cast<size_t>(L_tpl)
						                                   + static_cast<size_t>(dy + dy_off)) * static_cast<size_t>(L_tpl)
						                                   + static_cast<size_t>(dx_off)];
						const RFLOAT *a_row = &DIRECT_A3D_ELEM(A, z, y, x0);
						const RFLOAT *b_row = &DIRECT_A3D_ELEM(B, z, y, x0);
						RFLOAT *o1_row = &DIRECT_A3D_ELEM(I1m, z, y, x0);
						RFLOAT *o2_row = &DIRECT_A3D_ELEM(I2m, z, y, x0);
						for (long int dx = 0; dx < Lx; dx++)
						{
							const RFLOAT w = static_cast<RFLOAT>(tpl_row[dx]);
							o1_row[dx] = a_row[dx] * w;
							o2_row[dx] = b_row[dx] * w;
						}
					}
				}
			};

			fillMaskedPair(I1(), I2());
			transformer.FourierTransform(I1m, FTa, true);
			transformer.FourierTransform(I2m, FTb, false);
			getFSC(FTa, FTb, fsc_masked);

			fillMaskedPair(I1p, I2p);
			transformer.FourierTransform(I1m, FTa, true);
			transformer.FourierTransform(I2m, FTb, false);
			getFSC(FTa, FTb, fsc_random_masked);

			calculateFSCtrue(fsc_true, fsc_unmasked, fsc_masked, fsc_random_masked, loc_randomize_at);

			float local_resol = 999.f;
			FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fsc_true)
			{
				if (DIRECT_A1D_ELEM(fsc_true, i) < 0.143)
					break;
				local_resol = (i > 0) ? static_cast<float>(box_x_ang / (RFLOAT)i) : 999.f;
			}
			local_resol = XMIPP_MIN(locres_minres, local_resol);

			if (rank == 0)
			{
				writeStarEntry(
					kk, ii, jj, local_resol,
					MULTIDIM_ARRAY(fsc_true), MULTIDIM_ARRAY(fsc_masked), MULTIDIM_ARRAY(fsc_random_masked),
					XSIZE(fsc_true));
				next_star_idx++;
			}

			FT = FTsum;
			applyFscWeighting(FT, fsc_true);
			lowPassFilterMap(FT, static_cast<int>(box_x), local_resol, angpix, filter_edge_width);
			transformer.inverseFourierTransform(FT, I1m);

			for (long int dz = 0; dz < Lz; dz++)
			{
				const long int z = z0 + dz;
				for (long int dy = 0; dy < Ly; dy++)
				{
					const long int y = y0 + dy;
					const double *tpl_row = &sphere_tpl[(static_cast<size_t>(dz + dz_off) * static_cast<size_t>(L_tpl)
					                                   + static_cast<size_t>(dy + dy_off)) * static_cast<size_t>(L_tpl)
					                                   + static_cast<size_t>(dx_off)];
					const RFLOAT *im_row = &DIRECT_A3D_ELEM(I1m, z, y, x0);
					RFLOAT *fil_row    = &DIRECT_A3D_ELEM(Ifil,    z, y, x0);
					RFLOAT *locres_row = &DIRECT_A3D_ELEM(Ilocres, z, y, x0);
					RFLOAT *sumw_row   = &DIRECT_A3D_ELEM(Isumw,   z, y, x0);
					for (long int dx = 0; dx < Lx; dx++)
					{
						const double w = tpl_row[dx];
						if (w > 0.0)
						{
							fil_row[dx]    += static_cast<RFLOAT>(w) * im_row[dx];
							locres_row[dx] += static_cast<RFLOAT>(w) / static_cast<RFLOAT>(local_resol);
							sumw_row[dx]   += static_cast<RFLOAT>(w);
						}
					}
				}
			}

			point_done[local_idx] = 1;
			processed_local++;
			reportProgress(pt.global_nn);

			if (rank == 0 && (processed_local % 16 == 0) && pipeline_control_check_abort_job())
				triggerAbort();
		}
	}

	// Flush any remaining buffered STAR rows and close fh ONLY on rank 0
	flushPendingStar();
	if (rank == 0 && fh.is_open())
		fh.close();
	if (verb > 0)
		progress_bar(nr_samplings);

	// Free large temporaries prior to MPI reduction
	I1p.clear();
	I2p.clear();
	FTsum.clear();
	transformer.clear();

	// 64 MiB chunked MPI_Reduce(MPI_IN_PLACE, ...) to rank 0 with MPI error checking (no 32-bit overflow!)
	if (size > 1)
	{
		const size_t max_chunk_elems = std::max<size_t>(1, (64ULL << 20) / sizeof(RFLOAT));
		auto reduceArrayToRoot = [&](RFLOAT *ptr, size_t total_elems)
		{
			size_t offset = 0;
			while (offset < total_elems)
			{
				const int chunk = static_cast<int>(std::min<size_t>(max_chunk_elems, total_elems - offset));
				int err;
				if (rank == 0)
				{
					err = MPI_Reduce(MPI_IN_PLACE, ptr + offset, chunk, MY_MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
				}
				else
				{
					err = MPI_Reduce(ptr + offset, NULL, chunk, MY_MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
				}
				if (err != MPI_SUCCESS)
				{
					char err_str[MPI_MAX_ERROR_STRING];
					int err_len = 0;
					MPI_Error_string(err, err_str, &err_len);
					std::cerr << "Postprocessing::run_locres MPI_Reduce ERROR on rank " << rank << ": " << err_str << std::endl;
					MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_FAILURE);
				}
				offset += static_cast<size_t>(chunk);
			}
		};

		reduceArrayToRoot(MULTIDIM_ARRAY(Ifil), static_cast<size_t>(MULTIDIM_SIZE(Ifil)));
		reduceArrayToRoot(MULTIDIM_ARRAY(Ilocres), static_cast<size_t>(MULTIDIM_SIZE(Ilocres)));
		reduceArrayToRoot(MULTIDIM_ARRAY(Isumw), static_cast<size_t>(MULTIDIM_SIZE(Isumw)));
	}

	if (rank == 0)
	{
		// BLOCKER B4: Iterate over Isumw (not removed I1m!) to normalize locres and filtered maps
		const long int ntot = NZYXSIZE(Isumw);
		const RFLOAT *p_sumw = MULTIDIM_ARRAY(Isumw);
		const RFLOAT *p_locres = MULTIDIM_ARRAY(Ilocres);
		const RFLOAT *p_fil = MULTIDIM_ARRAY(Ifil);
		RFLOAT *p_out_locres = MULTIDIM_ARRAY(I1());
		RFLOAT *p_out_fil = MULTIDIM_ARRAY(I2());
		const bool use_omp_out = (ntot > 262144)
#ifdef _OPENMP
			&& !omp_in_parallel()
#endif
			;

		#pragma omp parallel for schedule(static) if(use_omp_out)
		for (long int n = 0; n < ntot; n++)
		{
			const RFLOAT sw = p_sumw[n];
			if (sw > 0.)
			{
				p_out_locres[n] = 1. / (p_locres[n] / sw);
				p_out_fil[n] = p_fil[n] / sw;
			}
			else
			{
				p_out_locres[n] = 0.;
				p_out_fil[n] = 0.;
			}
		}

		fn_tmp = fn_out + "_locres.mrc";
		I1.setStatisticsInHeader();
		I1.setSamplingRateInHeader(angpix);
		I1.write(fn_tmp);
		fn_tmp = fn_out + "_locres_filtered.mrc";
		I2.setStatisticsInHeader();
		I2.setSamplingRateInHeader(angpix);
		I2.write(fn_tmp);

#ifdef DEBUG
		I1() = Isumw;
		fn_tmp = fn_out + "_locres_sumw.mrc";
		I1.write(fn_tmp);
#endif

		if (fn_mask != "")
		{
			std::cout << "Calculating a histogram of local resolutions within the mask." << std::endl;

			std::vector<RFLOAT> values;
			Image<RFLOAT> Imask;
			Imask.read(fn_mask);

			if (!I1().sameShape(Imask(), true))
				REPORT_ERROR("The shape of the input half maps and the mask is not the same.");

			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Imask())
				if (DIRECT_MULTIDIM_ELEM(Imask(), n) > 0.5)
					values.push_back(DIRECT_MULTIDIM_ELEM(I1(), n));

			std::vector <RFLOAT> histX, histY;
			CPlot2D *plot2D = new CPlot2D("");
			FileName fn_eps = fn_out + "_histogram.eps";
			MetaDataTable::histogram(values, histX, histY, verb, "local resolution", plot2D);
			plot2D->OutputPostScriptPlot(fn_eps);
			delete plot2D;
			FileName fn_log = fn_out.beforeLastOf("/") + "/histogram.pdf";
			std::vector<FileName> to_convert;
			to_convert.push_back(fn_eps);
			joinMultipleEPSIntoSinglePDF(fn_log, to_convert);
			std::cout << "Written the histogram to " << fn_log << std::endl;
		}
	}

	if (verb > 0)
		std::cout << " done! " << std::endl;

	if (size > 1)
		MPI_Barrier(MPI_COMM_WORLD);
}

void Postprocessing::run()
{
	// Read input maps and perform some checks
	initialise();

	// Helper: compute global_resol, fract_resol, and mask warnings (uses cached box_x)
	auto finalizeFscResolution = [&]()
	{
		global_resol = 999.;
		int global_resol_i = 0;
		FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fsc_true)
		{
			if (DIRECT_A1D_ELEM(fsc_true, i) < 0.143)
				break;
			global_resol = static_cast<RFLOAT>(box_x) * angpix / (RFLOAT)i;
			global_resol_i = static_cast<int>(i);
		}

		if (do_interpolate && global_resol_i < fsc_true.xdim - 1)
		{
			const double v0 = DIRECT_A1D_ELEM(fsc_true, global_resol_i) - 0.143;
			const double v1 = DIRECT_A1D_ELEM(fsc_true, global_resol_i + 1) - 0.143;
			const double r = v0 / (v0 - v1);

			fract_resol = static_cast<RFLOAT>(box_x) * angpix / (global_resol_i + r);
		}
		else
		{
			fract_resol = global_resol;
		}

		// Perform some checks on phase-randomisation..
		if (do_mask)
		{
			int unmasked_resol_i = 0;
			FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fsc_unmasked)
			{
				if (DIRECT_A1D_ELEM(fsc_unmasked, i) < 0.143)
					break;
				unmasked_resol_i = static_cast<int>(i);
			}
			// Check whether global_resol is worse than the unmasked one
			if (unmasked_resol_i > global_resol_i)
			{
				if (force_mask)
				{
					std::cerr << " WARNING: the unmasked FSC extends beyond the solvent-corrected FSC." << std::endl;
				}
				else
				{
					std::cerr << " WARNING: the unmasked FSC extends beyond the solvent-corrected FSC. Skip masking for now, but you may want to adjust you mask!" << std::endl;
					std::cerr << "          You can force the mask by the '--force_mask' option." << std::endl;
					fsc_true = fsc_unmasked;
					global_resol = static_cast<RFLOAT>(box_x) * angpix / (RFLOAT)unmasked_resol_i;
				}
			}
			// Check whether the phase-randomised FSC is less than 5% at the resolution estimate, otherwise warn the user
			else if (DIRECT_A1D_ELEM(fsc_random_masked, global_resol_i) > 0.1)
			{
				std::cerr << " WARNING: The phase-randomised FSC is larger than 0.10 at the estimated resolution!" << std::endl;
				std::cerr << " WARNING: This may result in an incorrect resolution estimation. Provide a softer mask with less features to get lower phase-randomised FSCs." << std::endl;
			}
		}
	};

	// When do_ampl_corr == true, preserve stock disk re-reads for exact parity!
	if (do_ampl_corr)
	{
		correctRadialAmplitudeDistribution(I1());
		correctRadialAmplitudeDistribution(I2());

		getFSC(I1(), I2(), fsc_unmasked);
		getAmplitudeCorrelationAndDifferentialPhaseResidual(I1(), I2(), acorr_unmasked, dpr_unmasked);

		do_mask = getMask();
		if (do_mask)
		{
			if (verb > 0)
				std::cout << "== Masking input maps ..." << std::endl;
			multiplyInPlaceOmp(I1(), Im());
			multiplyInPlaceOmp(I2(), Im());
			getFSC(I1(), I2(), fsc_masked);
			getAmplitudeCorrelationAndDifferentialPhaseResidual(I1(), I2(), acorr_masked, dpr_masked);

			I1.read(fn_I1);
			I2.read(fn_I2);
			I1().setXmippOrigin();
			I2().setXmippOrigin();

			randomize_at = -1;
			if (randomize_at_A > 0.)
			{
				randomize_at = (int)(angpix * box_x / randomize_at_A);
			}
			else
			{
				FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fsc_unmasked)
				{
					if (i > 0 && DIRECT_A1D_ELEM(fsc_unmasked, i) < randomize_fsc_at)
					{
						randomize_at = static_cast<int>(i);
						break;
					}
				}
			}
			if (verb > 0)
			{
				std::cout.width(35); std::cout << std::left << "  + randomize phases beyond: "; std::cout << static_cast<RFLOAT>(box_x) * angpix / randomize_at << " Angstroms" << std::endl;
			}
			if (randomize_at > 0)
			{
				randomizePhasesBeyond(I1(), randomize_at);
				randomizePhasesBeyond(I2(), randomize_at);
				multiplyInPlaceOmp(I1(), Im());
				multiplyInPlaceOmp(I2(), Im());
				getFSC(I1(), I2(), fsc_random_masked);
			}
			else
				REPORT_ERROR("Postprocessing::run ERROR: FSC curve never drops below randomize_fsc_at.");

			calculateFSCtrue(fsc_true, fsc_unmasked, fsc_masked, fsc_random_masked, randomize_at);
			calculateFSCpart(fsc_unmasked, frac_molweight, fsc_part_molweight);
			calculateFSCpart(fsc_unmasked, frac_solvent_mask, fsc_part_fracmask);

			I1.read(fn_I1);
			I2.read(fn_I2);
			I1().setXmippOrigin();
			I2().setXmippOrigin();
		}
		else
		{
			fsc_true = fsc_unmasked;
			if (molweight > 0.)
				calculateFSCpart(fsc_unmasked, frac_molweight, fsc_part_molweight);
		}

		finalizeFscResolution();

		// Add the two half-maps together for subsequent sharpening
		{
			const long int ntot = NZYXSIZE(I1());
			RFLOAT *p1 = MULTIDIM_ARRAY(I1());
			const RFLOAT *p2 = MULTIDIM_ARRAY(I2());
			const bool use_omp = (ntot > 262144)
#ifdef _OPENMP
				&& !omp_in_parallel()
#endif
				;
			#pragma omp parallel for schedule(static) if(use_omp)
			for (long int n = 0; n < ntot; n++)
				p1[n] = static_cast<RFLOAT>(0.5) * (p1[n] + p2[n]);
		}

		RFLOAT applied_filter = sharpenMap(true);
		writeOutput();

		if (write_halfmaps)
		{
			std::cout << "== Writing half maps after applying same sharpening and low-pass filter" << std::endl;
			do_auto_bfac = false;
			adhoc_bfac = global_bfactor;
			low_pass_freq = applied_filter;
			verb = 0;

			std::cout << "  + half1" << std::endl;
			I1.read(fn_I1);
			I1().setXmippOrigin();
			sharpenMap(false);
			writeMaps(fn_out + "_half1");

			std::cout << "  + half2" << std::endl;
			I1.read(fn_I2);
			I1().setXmippOrigin();
			sharpenMap(false);
			writeMaps(fn_out + "_half2");
		}
		return;
	}

	// Standard !do_ampl_corr path: read mask once (total NAS reads: 3 vs stock 7 or 9)
	do_mask = getMask();

	// Opt-in --gpu exact FP64 3D cuFFT path (ZERO CUDA calls when !do_gpu!)
	if (do_gpu)
	{
#ifdef _CUDA_ENABLED
		CudaPostprocessStdConfig gcfg;
		gcfg.box_z = static_cast<int>(box_z);
		gcfg.box_y = static_cast<int>(box_y);
		gcfg.box_x = static_cast<int>(box_x);
		gcfg.angpix = static_cast<double>(angpix);
		gcfg.do_mask = do_mask;
		gcfg.write_halfmaps = write_halfmaps;
		gcfg.has_mtf = loadMtfCurve(gcfg.mtf_resol, gcfg.mtf_value, gcfg.mtf_res_per_elem);
		gcfg.do_fsc_weighting = do_fsc_weighting;
		gcfg.do_auto_bfac = do_auto_bfac;
		gcfg.adhoc_bfac = static_cast<double>(adhoc_bfac);
		gcfg.fit_minres = static_cast<double>(fit_minres);
		gcfg.fit_maxres = static_cast<double>(fit_maxres);
		gcfg.low_pass_freq = static_cast<double>(low_pass_freq);
		gcfg.filter_edge_width = filter_edge_width;
		gcfg.gpu_ids = gpu_ids;
		gcfg.min_free_bytes = min_free_gpu_bytes;

		CudaPostprocessStdCallbacks cbs;
		cbs.on_unmasked_fsc = [&](const std::vector<RFLOAT> &fsc_u, int &rand_at_out) -> bool
		{
			if (verb > 0)
				std::cout << "== Masking input maps ..." << std::endl;
			randomize_at = -1;
			if (randomize_at_A > 0.)
			{
				randomize_at = (int)(angpix * box_x / randomize_at_A);
			}
			else
			{
				for (size_t i = 1; i < fsc_u.size(); i++)
				{
					if (fsc_u[i] < randomize_fsc_at)
					{
						randomize_at = static_cast<int>(i);
						break;
					}
				}
			}
			if (verb > 0)
			{
				std::cout.width(35); std::cout << std::left << "  + randomize phases beyond: "; std::cout << static_cast<RFLOAT>(box_x) * angpix / randomize_at << " Angstroms" << std::endl;
			}
			rand_at_out = randomize_at;
			return (randomize_at > 0);
		};

		cbs.on_randomize_ft = [&](Complex *ft_data, long int zdim, long int ydim, long int xdim, int rand_at)
		{
			MultidimArray<Complex> alias_ft;
			alias_ft.setDimensions(xdim, ydim, zdim, 1);
			alias_ft.data = ft_data;
			alias_ft.destroyData = false;
			randomizePhasesBeyondFourier(alias_ft, rand_at);
		};

		cbs.on_fscs_ready = [&](
			const std::vector<RFLOAT> &fsc_u,
			const std::vector<RFLOAT> &fsc_m,
			const std::vector<RFLOAT> &fsc_rm,
			std::vector<RFLOAT> &fsc_true_out,
			double &applied_low_pass_out)
		{
			fsc_unmasked.resize(static_cast<long int>(fsc_u.size()));
			std::memcpy(MULTIDIM_ARRAY(fsc_unmasked), fsc_u.data(), fsc_u.size() * sizeof(RFLOAT));
			if (do_mask)
			{
				fsc_masked.resize(static_cast<long int>(fsc_m.size()));
				std::memcpy(MULTIDIM_ARRAY(fsc_masked), fsc_m.data(), fsc_m.size() * sizeof(RFLOAT));
				fsc_random_masked.resize(static_cast<long int>(fsc_rm.size()));
				std::memcpy(MULTIDIM_ARRAY(fsc_random_masked), fsc_rm.data(), fsc_rm.size() * sizeof(RFLOAT));
				calculateFSCtrue(fsc_true, fsc_unmasked, fsc_masked, fsc_random_masked, randomize_at);
				calculateFSCpart(fsc_unmasked, frac_molweight, fsc_part_molweight);
				calculateFSCpart(fsc_unmasked, frac_solvent_mask, fsc_part_fracmask);
			}
			else
			{
				fsc_true = fsc_unmasked;
				if (molweight > 0.)
					calculateFSCpart(fsc_unmasked, frac_molweight, fsc_part_molweight);
			}

			finalizeFscResolution();

			fsc_true_out.assign(MULTIDIM_ARRAY(fsc_true), MULTIDIM_ARRAY(fsc_true) + XSIZE(fsc_true));
			applied_low_pass_out = (low_pass_freq < 0.) ? static_cast<double>(global_resol) : static_cast<double>(low_pass_freq);

			if (verb > 0 && fn_mtf != "")
			{
				std::cout << "== Dividing map by the MTF of the detector ..." << std::endl;
				std::cout.width(35); std::cout << std::left << "  + mtf STAR-file: "; std::cout << fn_mtf << std::endl;
			}
			if (verb > 0 && do_fsc_weighting)
			{
				std::cout << "== Applying sqrt(2*FSC/(FSC+1)) weighting (as in Rosenthal & Henderson, 2003) ..." << std::endl;
			}
		};

		cbs.on_determine_bfactor = [&](const std::vector<fit_point2D> &g_weighted) -> double
		{
			global_bfactor = 0.;
			if (do_auto_bfac)
			{
				if (verb > 0)
				{
					std::cout << "== Fitting straight line through Guinier plot to find B-factor ..." << std::endl;
					std::cout.width(35); std::cout << std::left << "  + fit from resolution: "; std::cout << fit_minres << std::endl;
					std::cout.width(35); std::cout << std::left << "  + fit until resolution: "; std::cout << fit_maxres << std::endl;
				}
				fitStraightLine(g_weighted, global_slope, global_intercept, global_corr_coeff);
				global_bfactor = 4. * global_slope;
				if (verb > 0)
				{
					std::cout.width(35); std::cout << std::left << "  + slope of fit: "; std::cout << global_slope << std::endl;
					std::cout.width(35); std::cout << std::left << "  + intercept of fit: "; std::cout << global_intercept << std::endl;
					std::cout.width(35); std::cout << std::left << "  + correlation of fit: "; std::cout << global_corr_coeff << std::endl;
				}
			}
			else if (ABS(adhoc_bfac) > 0.)
			{
				if (verb > 0)
					std::cout << "== Using a user-provided (ad-hoc) B-factor ..." << std::endl;
				if (adhoc_bfac > 0.)
					std::cout << " WARNING: using a positive B-factor. This will effectively dampen your map. Use negative value to sharpen it!" << std::endl;
				global_bfactor = adhoc_bfac;
			}

			if (ABS(global_bfactor) > 0.)
			{
				if (verb > 0)
				{
					std::cout.width(35); std::cout << std::left << "  + apply b-factor of: "; std::cout << global_bfactor << std::endl;
				}
			}
			else
			{
				std::cerr << " WARNING: map will not be sharpened. This map may be used as reference for subsequent refinements, but you would need to run a postprocessing job with B-factor sharpening to better visualise high-resolution features." << std::endl;
			}

			if (low_pass_freq != 0 && verb > 0)
			{
				const RFLOAT af = (low_pass_freq < 0) ? global_resol : low_pass_freq;
				std::cout << "== Low-pass filtering final map ... " << std::endl;
				std::cout.width(35); std::cout << std::left << "  + filter frequency: "; std::cout << af << std::endl;
			}

			return static_cast<double>(global_bfactor);
		};

		cbs.on_merged_ready = [&](
			const std::vector<fit_point2D> &g_in,
			const std::vector<fit_point2D> &g_invmtf,
			const std::vector<fit_point2D> &g_weighted,
			const std::vector<fit_point2D> &g_sharpen,
			double applied_filter)
		{
			guinierin = g_in;
			guinierinvmtf = g_invmtf;
			guinierweighted = g_weighted;
			guiniersharpen = g_sharpen;
			writeOutput();
			if (write_halfmaps)
			{
				std::cout << "== Writing half maps after applying same sharpening and low-pass filter" << std::endl;
				do_auto_bfac = false;
				adhoc_bfac = global_bfactor;
				low_pass_freq = static_cast<RFLOAT>(applied_filter);
				verb = 0;
			}
		};

		cbs.on_halfmap_ready = [&](int which_half)
		{
			if (which_half == 1)
			{
				std::cout << "  + half1" << std::endl;
				writeMaps(fn_out + "_half1");
			}
			else
			{
				std::cout << "  + half2" << std::endl;
				writeMaps(fn_out + "_half2");
			}
		};

		bool rng_consumed = false;
		bool host_mutated = false;
		bool user_error = false;
		std::string gpu_fail_reason;
		const bool gpu_ok = cudaPostprocessRunStandard(
			gcfg,
			MULTIDIM_ARRAY(I1()),
			MULTIDIM_ARRAY(I2()),
			do_mask ? MULTIDIM_ARRAY(Im()) : nullptr,
			MULTIDIM_ARRAY(I1()),
			cbs,
			rng_consumed,
			host_mutated,
			user_error,
			gpu_fail_reason);

		if (gpu_ok)
			return;
		if (user_error)
			REPORT_ERROR("Postprocessing::run ERROR: FSC curve never drops below randomize_fsc_at.");
		if (rng_consumed || host_mutated)
			REPORT_ERROR("Postprocessing::run ERROR: CUDA runtime failure after host/RNG state mutation: " + gpu_fail_reason);
		if (verb > 0)
			std::cerr << "+ WARNING: GPU postprocess fallback to CPU (" << gpu_fail_reason << ")." << std::endl;
#else
		if (verb > 0)
			std::cerr << "+ WARNING: Relion was compiled without CUDA - ignoring --gpu and running on CPU." << std::endl;
#endif
	}

	// Exact-Math Multi-Threaded CPU Path (!do_ampl_corr):
	// Reuses ONE FourierTransformer; NAS reads 7->3 (9->3 w/ --half_maps), FFTs 12->9 (16->11)
	FourierTransformer transformer;
	MultidimArray<Complex > FT1, FT2, FTsum;
	transformer.FourierTransform(I1(), FT1, true); // FFT #1
	transformer.FourierTransform(I2(), FT2, true); // FFT #2
	getFSC(FT1, FT2, fsc_unmasked);

	// BLOCKER B2 & M3: Compute FTsum = 0.5*(FT1 + FT2) BEFORE phase randomization!
	averageComplexOmp(FT1, FT2, FTsum);

	if (do_mask)
	{
		if (verb > 0)
		{
			std::cout <<"== Masking input maps ..." <<std::endl;
		}
		// Mask I1 and I2 and calculate fsc_masked
		multiplyInPlaceOmp(I1(), Im());
		multiplyInPlaceOmp(I2(), Im());
		MultidimArray<Complex > FTm1, FTm2;
		transformer.FourierTransform(I1(), FTm1, true);  // FFT #3
		transformer.FourierTransform(I2(), FTm2, false); // FFT #4 (alias)
		getFSC(FTm1, FTm2, fsc_masked);
		FTm1.clear();

		// Check at which resolution shell the FSC drops below randomize_fsc_at
		randomize_at = -1;
		if (randomize_at_A > 0.)
		{
			randomize_at = (int)(angpix * box_x / randomize_at_A);
		}
		else
		{
			FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fsc_unmasked)
			{
				if (i > 0 && DIRECT_A1D_ELEM(fsc_unmasked, i) < randomize_fsc_at)
				{
					randomize_at = static_cast<int>(i);
					break;
				}
			}
		}
		if (verb > 0)
		{
			std::cout.width(35); std::cout << std::left << "  + randomize phases beyond: "; std::cout << static_cast<RFLOAT>(box_x) * angpix / randomize_at << " Angstroms" << std::endl;
		}
		if (randomize_at > 0)
		{
			// Exact RNG order: half1 first, then half2; preserve un-randomized FT1/FT2 if write_halfmaps!
			if (!write_halfmaps)
			{
				randomizePhasesBeyondFourier(FT1, randomize_at);
				transformer.inverseFourierTransform(FT1, I1()); // FFT #5
				FT1.clear();

				randomizePhasesBeyondFourier(FT2, randomize_at);
				transformer.inverseFourierTransform(FT2, I2()); // FFT #6
				FT2.clear();
			}
			else
			{
				transformer.setReal(I1());
				transformer.setFourier(FT1);
				randomizePhasesBeyondFourier(transformer.getFourierReference(), randomize_at);
				transformer.inverseFourierTransform(); // FFT #5 (FT1 preserved!)

				transformer.setReal(I2());
				transformer.setFourier(FT2);
				randomizePhasesBeyondFourier(transformer.getFourierReference(), randomize_at);
				transformer.inverseFourierTransform(); // FFT #6 (FT2 preserved!)
			}

			// Mask randomized phases maps and calculate fsc_random_masked
			multiplyInPlaceOmp(I1(), Im());
			multiplyInPlaceOmp(I2(), Im());
			transformer.FourierTransform(I1(), FTm1, true);  // FFT #7
			transformer.FourierTransform(I2(), FTm2, false); // FFT #8 (alias)
			getFSC(FTm1, FTm2, fsc_random_masked);
			FTm1.clear();
		}
		else
			REPORT_ERROR("Postprocessing::run ERROR: FSC curve never drops below randomize_fsc_at.");

		// Calculate FSC_true and cisTEM-like corrected part_FSCs
		calculateFSCtrue(fsc_true, fsc_unmasked, fsc_masked, fsc_random_masked, randomize_at);
		calculateFSCpart(fsc_unmasked, frac_molweight, fsc_part_molweight);
		calculateFSCpart(fsc_unmasked, frac_solvent_mask, fsc_part_fracmask);
		I2().clear();
	}
	else
	{
		if (!write_halfmaps)
		{
			FT1.clear();
			FT2.clear();
		}
		I2().clear();
		fsc_true = fsc_unmasked;
		if (molweight > 0.)
			calculateFSCpart(fsc_unmasked, frac_molweight, fsc_part_molweight);
	}

	finalizeFscResolution();

	// Divide by MTF and perform FSC-weighted B-factor sharpening, as in Rosenthal and Henderson, 2003
	// also low-pass filters... (FFT #9: inverse FFT directly into I1())
	RFLOAT applied_filter = sharpenMapFromFourier(FTsum, transformer, true);
	FTsum.clear();

	// Write original and corrected FSC curve, Guinier plot, etc.
	writeOutput();

	if (write_halfmaps)
	{
		std::cout << "== Writing half maps after applying same sharpening and low-pass filter" << std::endl;
		// Force the filtering as merged map
		do_auto_bfac = false;
		adhoc_bfac = global_bfactor;
		low_pass_freq = applied_filter;
		verb = 0;

		std::cout << "  + half1" << std::endl;
		sharpenMapFromFourier(FT1, transformer, false); // FFT #10
		FT1.clear();
		writeMaps(fn_out + "_half1");

		std::cout << "  + half2" << std::endl;
		sharpenMapFromFourier(FT2, transformer, false); // FFT #11
		FT2.clear();
		writeMaps(fn_out + "_half2");
	}
}
