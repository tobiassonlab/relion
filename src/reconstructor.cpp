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
#include "src/reconstructor.h"
#include "src/mrcs_reader.h"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <map>
#include <memory>
#include <sstream>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _CUDA_ENABLED
#include "src/acc/cuda/cuda_reconstruct.h"
#endif

namespace
{

inline bool isEnvFlagEnabled(const char *name)
{
	const char *env = std::getenv(name);
	if (env == NULL || env[0] == '\0')
		return false;
	std::string s(env);
	for (char &c : s)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return (s == "1" || s == "true" || s == "on" || s == "yes");
}

inline bool isNoGpuReconEnvSet()
{
	const char *env = std::getenv("RELION_NO_GPU_RECONSTRUCT");
	if (env == NULL || env[0] == '\0')
		return false;
	return !(env[0] == '0' && env[1] == '\0');
}

} // anonymous namespace

void Reconstructor::read(int argc, char **argv)
{
	parser.setCommandLine(argc, argv);

	int general_section = parser.addSection("General options");
	fn_sel = parser.getOption("--i", "Input STAR file with the projection images and their orientations", "");
	fn_out = parser.getOption("--o", "Name for output reconstruction","relion.mrc");
	fn_sym = parser.getOption("--sym", "Symmetry group", "c1");
	maxres = textToFloat(parser.getOption("--maxres", "Maximum resolution (in Angstrom) to consider in Fourier space (default Nyquist)", "-1"));
	padding_factor = textToFloat(parser.getOption("--pad", "Padding factor", "2"));
	image_path = parser.getOption("--img", "Optional: image path prefix", "");
	subset = textToInteger(parser.getOption("--subset", "Subset of images to consider (1: only reconstruct half1; 2: only half2; other: reconstruct all)", "-1"));
	chosen_class = textToInteger(parser.getOption("--class", "Consider only this class (-1: use all classes)", "-1"));
	angpix  = textToFloat(parser.getOption("--angpix", "Pixel size in the reconstruction (take from first optics group by default)", "-1"));

	int ctf_section = parser.addSection("CTF options");
	do_ctf = parser.checkOption("--ctf", "Apply CTF correction");
	intact_ctf_first_peak = parser.checkOption("--ctf_intact_first_peak", "Leave CTFs intact until first peak");
	ctf_phase_flipped = parser.checkOption("--ctf_phase_flipped", "Images have been phase flipped");
	only_flip_phases = parser.checkOption("--only_flip_phases", "Do not correct CTF-amplitudes, only flip phases");

	int ewald_section = parser.addSection("Ewald-sphere correction options");
	do_ewald = parser.checkOption("--ewald", "Correct for Ewald-sphere curvature (developmental)");
	mask_diameter  = textToFloat(parser.getOption("--mask_diameter", "Diameter (in A) of mask for Ewald-sphere curvature correction", "-1."));
	width_mask_edge = textToInteger(parser.getOption("--width_mask_edge", "Width (in pixels) of the soft edge on the mask", "3"));
	is_reverse = parser.checkOption("--reverse_curvature", "Try curvature the other way around");
	newbox = textToInteger(parser.getOption("--newbox", "Box size of reconstruction after Ewald sphere correction", "-1"));
	nr_sectors = textToInteger(parser.getOption("--sectors", "Number of sectors for Ewald sphere correction", "2"));
	skip_mask = parser.checkOption("--skip_mask", "Do not apply real space mask during Ewald sphere correction");
	skip_weighting = parser.checkOption("--skip_weighting", "Do not apply weighting during Ewald sphere correction");

	if (verb > 0 && do_ewald && mask_diameter < 0 && !(skip_mask && skip_weighting))
		REPORT_ERROR("To apply Ewald sphere correction (--ewald), you have to specify the mask diameter(--mask_diameter).");

	int helical_section = parser.addSection("Helical options");
	nr_helical_asu = textToInteger(parser.getOption("--nr_helical_asu", "Number of helical asymmetrical units", "1"));
	helical_rise = textToFloat(parser.getOption("--helical_rise", "Helical rise (in Angstroms)", "0."));
	helical_twist = textToFloat(parser.getOption("--helical_twist", "Helical twist (in degrees, + for right-handedness)", "0."));

	int subtomogram_section = parser.addSection("Subtomogram averaging");
	normalised_subtomo = parser.checkOption("--normalised_subtomo", "Have subtomograms been multiplicity normalised? (Default=False)");
	skip_subtomo_correction = parser.checkOption("--skip_subtomo_multi", "Skip subtomo multiplicity correction? (For nomalised subtomos only)");
	ctf3d_squared = !parser.checkOption("--ctf3d_not_squared", "CTF3D files contain sqrt(CTF^2) patterns");

	int expert_section = parser.addSection("Expert options");
	fn_sub = parser.getOption("--subtract","Subtract projections of this map from the images used for reconstruction", "");
	if (parser.checkOption("--NN", "Use nearest-neighbour instead of linear interpolation before gridding correction"))
		interpolator = NEAREST_NEIGHBOUR;
	else
		interpolator = TRILINEAR;
	blob_radius = textToFloat(parser.getOption("--blob_r", "Radius of blob for gridding interpolation", "1.9"));
	blob_order = textToInteger(parser.getOption("--blob_m", "Order of blob for gridding interpolation", "0"));
	blob_alpha = textToFloat(parser.getOption("--blob_a", "Alpha-value of blob for gridding interpolation", "15"));
	iter = textToInteger(parser.getOption("--iter", "Number of gridding-correction iterations", "10"));
	ref_dim = textToInteger(parser.getOption("--refdim", "Dimension of the reconstruction (2D or 3D)", "3"));
	angular_error = textToFloat(parser.getOption("--angular_error", "Apply random deviations with this standard deviation (in degrees) to each of the 3 Euler angles", "0."));
	shift_error = textToFloat(parser.getOption("--shift_error", "Apply random deviations with this standard deviation (in Angstrom) to each of the 2 translations", "0."));
	do_fom_weighting = parser.checkOption("--fom_weighting", "Weight particles according to their figure-of-merit (_rlnParticleFigureOfMerit)");
	fn_fsc = parser.getOption("--fsc", "FSC-curve for regularized reconstruction", "");
	do_3d_rot = parser.checkOption("--3d_rot", "Perform 3D rotations instead of backprojections from 2D images");
	ctf_dim  = textToInteger(parser.getOption("--reconstruct_ctf", "Perform a 3D reconstruction from 2D CTF-images, with the given size in pixels", "-1"));
	do_reconstruct_ctf2 = parser.checkOption("--ctf2", "Reconstruct CTF^2 and then take the sqrt of that");
	skip_gridding = !parser.checkOption("--dont_skip_gridding", "Perform gridding in the reconstruction (obsolete?)");
	fn_debug = parser.getOption("--debug", "Rootname for debug reconstruction files", "");
	debug_ori_size =  textToInteger(parser.getOption("--debug_ori_size", "Rootname for debug reconstruction files", "1"));
	debug_size =  textToInteger(parser.getOption("--debug_size", "Rootname for debug reconstruction files", "1"));
	fn_noise = parser.getOption("--reconstruct_noise","Reconstruct noise using sigma2 values in this model STAR file", "");
	read_weights = parser.checkOption("--read_weights", "Developmental: read freq. weight files");
	do_debug = parser.checkOption("--write_debug_output", "Write out arrays with data and weight terms prior to reconstruct");
	do_external_reconstruct = parser.checkOption("--external_reconstruct", "Write out BP denominator and numerator for external_reconstruct program");
	verb = textToInteger(parser.getOption("--verb", "Verbosity", "1"));
	nr_threads = textToInteger(parser.getOption("--j", "Number of CPU threads for parallel backprojection, symmetrisation, and reconstruction", "1"));
	if (nr_threads < 1)
		nr_threads = 1;

	do_gpu = parser.checkOption("--gpu", "Use available GPU resources for exact-FP64 2D->3D backprojection and 3D reconstruction (optional device ids: \"\", \"0\", \"0:1\")");
	gpu_ids = parser.getOption("--gpu", "Device ids for GPU acceleration (e.g. \"\", \"0\", \"0:1\")", "default");
	double raw_free_gpu_mb = textToDouble(parser.getOption("--free_gpu_memory", "GPU device memory (in Mb) to leave free after allocation.", "0"));
	if (!std::isfinite(raw_free_gpu_mb) || raw_free_gpu_mb < 0.0 || raw_free_gpu_mb > 1e12)
		REPORT_ERROR("Invalid --free_gpu_memory value.");
	min_free_gpu_bytes = static_cast<size_t>(raw_free_gpu_mb * 1024.0 * 1024.0);

	if (!do_gpu && isEnvFlagEnabled("RELION_RECONSTRUCT_GPU"))
	{
		do_gpu = true;
		gpu_ids = "default";
	}
#ifndef _CUDA_ENABLED
	if (do_gpu)
	{
		if (verb > 0)
			std::cerr << "+ WARNING: Relion was compiled without CUDA - ignoring --gpu and running on CPU." << std::endl;
		do_gpu = false;
	}
#endif

	// Hidden
	r_min_nn = textToInteger(getParameter(argc, argv, "--r_min_nn", "10"));

	// Check for errors in the command-line option
	if (parser.checkForErrors())
		REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
}

void Reconstructor::usage()
{
	parser.writeUsage(std::cout);
}

void Reconstructor::initThreading()
{
	nr_threads = std::max(1, nr_threads);
	relionInitCpuThreading(nr_threads);
}

void Reconstructor::resolveGpuDevice(int rank)
{
	recon_gpu_id = 0;
	if (isNoGpuReconEnvSet())
	{
		do_gpu = false;
		return;
	}
	if (!do_gpu)
		return; // Strictly ZERO CUDA API calls when GPU is not requested

#ifdef _CUDA_ENABLED
	std::vector<int> devs;
	if (!cudaResolveGpuDevices(gpu_ids, devs) || devs.empty())
	{
		if (verb > 0)
			std::cerr << "+ WARNING: No usable CUDA devices found for --gpu; falling back to CPU." << std::endl;
		do_gpu = false;
		return;
	}
	recon_gpu_id = devs[static_cast<size_t>(std::max(0, rank)) % devs.size()];
#else
	(void)rank;
	do_gpu = false;
#endif
}

void Reconstructor::initialise()
{
	do_reconstruct_ctf = (ctf_dim > 0);
	if (do_reconstruct_ctf)
	{
		do_ctf = false;
		padding_factor = 1.;
	}

	do_ignore_optics = false;
	// Read MetaData file, which should have the image names and their angles!
	if (fn_debug == "")
	{
        ObservationModel::loadSafely(fn_sel, obsModel, DF, "particles", 0, false);
        if (obsModel.isTomoStack2D) REPORT_ERROR("ERROR: reconstruct does not yet work with 2D subtomogram stacks....");

		if (obsModel.opticsMdt.numberOfObjects() == 0)
		{
			do_ignore_optics = true;
			DF.read(fn_sel);
		}
	}

	if (verb > 0 && (subset == 1 || subset == 2) && !DF.containsLabel(EMDL_PARTICLE_RANDOM_SUBSET))
	{
		REPORT_ERROR("The rlnRandomSubset column is missing in the input STAR file.");
	}

	if (verb > 0 && (chosen_class >= 0) && !DF.containsLabel(EMDL_PARTICLE_CLASS))
	{
		REPORT_ERROR("The rlnClassNumber column is missing in the input STAR file.");
	}

	randomize_random_generator();

	if (do_ewald) do_ctf = true;

	// Is this 2D or 3D data?
	data_dim = 2; // Initial default value

	if (fn_noise != "")
	{
		model.read(fn_noise, obsModel.numberOfOpticsGroups());
	}

	// Get dimension of the images
	if (do_reconstruct_ctf)
	{
		output_boxsize = ctf_dim;
	}
	else
	{
		(DF).firstObject();
		DF.getValue(EMDL_IMAGE_NAME, fn_img);

		if (image_path != "")
		{
			fn_img = image_path + "/" + fn_img.substr(fn_img.find_last_of("/")+1);
		}

		Image<RFLOAT> img0;
		img0.read(fn_img, false);
		output_boxsize=(int)XSIZE(img0());
		// When doing Ewald-curvature correction or when having optics groups: allow reconstructing smaller box than the input images (which should have large boxes!!)
		if ((do_ewald || !do_ignore_optics) && newbox > 0)
		{
			output_boxsize = newbox;
		}

		if (do_3d_rot)
			data_dim = 3;
		else // If not specifically provided, we autodetect it
		{
			if (do_ignore_optics)
			{
				data_dim = img0().getDim();
				std::cout << " + Taking data dimensions from the first image: " << data_dim << std::endl;
			}
			else
			{
				obsModel.opticsMdt.getValue(EMDL_IMAGE_DIMENSIONALITY, data_dim, 0);
				std::cout << " + Taking data dimensions from the first optics group: " << data_dim << std::endl;
			}
		}
	}

	if (angpix < 0.)
	{
		if (do_ignore_optics)
		{
			if (DF.containsLabel(EMDL_CTF_MAGNIFICATION) && DF.containsLabel(EMDL_CTF_DETECTOR_PIXEL_SIZE))
			{
				RFLOAT mag, dstep;
				DF.getValue(EMDL_CTF_MAGNIFICATION, mag);
				DF.getValue(EMDL_CTF_DETECTOR_PIXEL_SIZE, dstep);
				angpix = 10000. * dstep / mag;
				if (verb > 0)
					std::cout << " + Using pixel size calculated from magnification and detector pixel size in the input STAR file: " << angpix << std::endl;
			}
			else
			{
				REPORT_ERROR("ERROR: cannot find pixel size in input STAR file, provide it using --angpix");
			}
		}
		else
		{
			angpix = obsModel.getPixelSize(0);
			std::cout << " + Taking angpix from the first optics group: " << angpix << std::endl;
		}
	}

	if (maxres < 0.)
		r_max = -1;
	else
		r_max = CEIL(output_boxsize * angpix / maxres);

}

void Reconstructor::run()
{
	initThreading();
	resolveGpuDevice(0);

	if (fn_debug != "")
	{
		readDebugArrays();
	}
	else
	{
		initialise();
		backproject();
	}

	reconstruct();
}

void Reconstructor::readDebugArrays()
{
	if (verb > 0)
		std::cout << " + Reading in the debug arrays ... " << std::endl;

	// We first read the image to set the data_dim automatically from backprojector data
	Image<RFLOAT> It;
	It.read(fn_debug+"_data_real.mrc");
	data_dim = It().getDim();

	backprojector = BackProjector(debug_ori_size, 3, fn_sym, interpolator, padding_factor, r_min_nn, blob_order, blob_radius, blob_alpha, data_dim, skip_gridding);

	backprojector.initialiseDataAndWeight(debug_size);
	if (verb > 0)
	{
		std::cout << " Size of data array: " ;
		backprojector.data.printShape();
		std::cout << " Size of weight array: " ;
		backprojector.weight.printShape();
	}

	It().setXmippOrigin();
	It().xinit=0;

	if (verb > 0)
	{
		std::cout << " Size of reconstruction: " ;
		It().printShape();
	}
	FOR_ALL_ELEMENTS_IN_ARRAY3D(It())
	{
		A3D_ELEM(backprojector.data, k, i, j).real = A3D_ELEM(It(), k, i, j);
	}
	It.read(fn_debug+"_data_imag.mrc");
	It().setXmippOrigin();
	It().xinit=0;
	FOR_ALL_ELEMENTS_IN_ARRAY3D(It())
	{
		A3D_ELEM(backprojector.data, k, i, j).imag = A3D_ELEM(It(), k, i, j);
	}
	It.read(fn_debug+"_weight.mrc");
	It().setXmippOrigin();
	It().xinit=0;
	FOR_ALL_ELEMENTS_IN_ARRAY3D(It())
	{
		A3D_ELEM(backprojector.weight, k, i, j) = A3D_ELEM(It(), k, i, j);
	}
	output_boxsize = debug_ori_size;
}

void Reconstructor::backproject(int rank, int size)
{
	if (fn_sub != "")
	{
		projector = Projector(output_boxsize, interpolator, padding_factor, r_min_nn);
		Image<RFLOAT> sub;
		sub.read(fn_sub);
		MultidimArray<RFLOAT> dummy;
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
		FourierTransformer::setFftwPlanThreads(nr_threads);
#endif
#ifdef _CUDA_ENABLED
		ScopedCudaDeviceGuard dev_guard(do_gpu, recon_gpu_id);
		const bool use_gpu_proj = do_gpu && dev_guard.ok();
#else
		const bool use_gpu_proj = false;
#endif
		projector.computeFourierTransformMap(sub(), dummy, 2 * r_max, nr_threads, true, true, -1, NULL,
		                                     use_gpu_proj, min_free_gpu_bytes);
	}

	backprojector = BackProjector(output_boxsize, ref_dim, fn_sym, interpolator,
					padding_factor, r_min_nn, blob_order,
					blob_radius, blob_alpha, data_dim, skip_gridding);
	backprojector.initZeros(2 * r_max);

	const long int nr_parts = DF.numberOfObjects();
	const bool has_rng = (angular_error > 0. || shift_error > 0. || fn_noise != "");

	if (do_ewald && verb > 0)
	{
		const bool df_has_scale = DF.containsLabel(EMDL_CTF_SCALEFACTOR);
		const bool opt_has_scale = (!do_ignore_optics && obsModel.opticsMdt.containsLabel(EMDL_CTF_SCALEFACTOR));
		bool any_non_unit_scale = false;
		if (df_has_scale || opt_has_scale)
		{
			for (long int p = 0; p < nr_parts; p++)
			{
				if (subset >= 1 && subset <= 2)
				{
					int randSubset = 0;
					DF.getValue(EMDL_PARTICLE_RANDOM_SUBSET, randSubset, p);
					if (randSubset != subset)
						continue;
				}
				if (chosen_class >= 0)
				{
					int classid = 0;
					DF.getValue(EMDL_PARTICLE_CLASS, classid, p);
					if (classid != chosen_class)
						continue;
				}
				RFLOAT sc = 1.0;
				if (!df_has_scale || !DF.getValue(EMDL_CTF_SCALEFACTOR, sc, p))
				{
					if (opt_has_scale)
					{
						const int og = obsModel.getOpticsGroup(DF, p);
						if (!obsModel.opticsMdt.getValue(EMDL_CTF_SCALEFACTOR, sc, og))
							sc = 1.0;
					}
				}
				if (std::fabs(static_cast<double>(sc) - 1.0) > 1e-4)
				{
					any_non_unit_scale = true;
					break;
				}
			}
		}
		if (any_non_unit_scale)
		{
			std::cerr << "WARNING: --ewald detected non-unit _rlnCtfScalefactor values in input particles.\n"
			          << "         Because Ewald-sphere correction ignores per-particle scale in applyCTFPandCTFQ(),\n"
			          << "         ctf.scale is reset to 1.0 during Ewald reconstruction to prevent numerator/denominator\n"
			          << "         mismatch." << std::endl;
		}
	}

	// Preserve exact sequential RNG sequence when random perturbations / noise synthesis are active
	if (has_rng)
	{
		long int barstep = XMIPP_MAX(1, nr_parts / (size * 120));
		if (verb > 0)
		{
			std::cout << " + Back-projecting all images ..." << std::endl;
			time_config();
			init_progress_bar(nr_parts);
		}
		BackprojectScratch sc;
		for (long int ipart = 0; ipart < nr_parts; ipart++)
		{
			if (ipart % size == rank)
				backprojectOneParticleWithScratch(ipart, sc, NULL, 0, 0, false);

			if (ipart % barstep == 0 && verb > 0)
				progress_bar(ipart);
		}
		if (verb > 0)
			progress_bar(nr_parts);
		return;
	}

	// Deterministic additive path: pre-filter active particles and sort by (stack, slice_idx)
	struct ActivePart
	{
		long int particle_id;
		FileName fn_stack;
		long int slice_idx; // 0-based
		bool fast_mrcs;
	};

	const bool check_subset = (subset >= 1 && subset <= 2);
	const bool check_class = (chosen_class >= 0);
	const bool need_image_files = (!do_reconstruct_ctf && fn_noise == "");

	std::vector<ActivePart> active;
	active.reserve(static_cast<size_t>(nr_parts));

	for (long int p = 0; p < nr_parts; p++)
	{
		if (check_subset)
		{
			int randSubset = 0;
			DF.getValue(EMDL_PARTICLE_RANDOM_SUBSET, randSubset, p);
			if (randSubset != subset)
				continue;
		}
		if (check_class)
		{
			int classid = 0;
			DF.getValue(EMDL_PARTICLE_CLASS, classid, p);
			if (classid != chosen_class)
				continue;
		}

		ActivePart ap;
		ap.particle_id = p;
		ap.slice_idx = -1;
		ap.fast_mrcs = false;

		if (need_image_files && data_dim == 2)
		{
			FileName fn_img_p, fn_stack;
			long int imgno = -1;
			DF.getValue(EMDL_IMAGE_NAME, fn_img_p, p);
			fn_img_p.decompose(imgno, fn_stack);
			if (MrcsFastReader::isFastMrcsEligible(fn_stack, imgno))
			{
				ap.fn_stack = fn_stack;
				ap.slice_idx = imgno - 1; // 1-based -> 0-based
				ap.fast_mrcs = true;
			}
		}
		active.push_back(ap);
	}

	std::stable_sort(active.begin(), active.end(), [](const ActivePart &a, const ActivePart &b) {
		if (a.fast_mrcs != b.fast_mrcs)
			return a.fast_mrcs > b.fast_mrcs;
		if (a.fast_mrcs)
		{
			if (a.fn_stack != b.fn_stack)
				return a.fn_stack < b.fn_stack;
			if (a.slice_idx != b.slice_idx)
				return a.slice_idx < b.slice_idx;
		}
		return a.particle_id < b.particle_id;
	});

	// Deterministic contiguous slice per MPI rank (preserves stack locality and exact +/-1 balance)
	const size_t total_active = active.size();
	const size_t r_begin = (static_cast<size_t>(rank) * total_active) / static_cast<size_t>(size);
	const size_t r_end   = (static_cast<size_t>(rank + 1) * total_active) / static_cast<size_t>(size);
	const size_t my_count = (r_end > r_begin) ? (r_end - r_begin) : 0;

	if (verb > 0)
	{
		std::cout << " + Back-projecting all images ..." << std::endl;
		time_config();
		init_progress_bar(static_cast<long int>(std::max<size_t>(1, my_count)));
	}

	if (my_count == 0)
	{
		if (verb > 0)
			progress_bar(1);
		return;
	}

	// Pre-warm ObservationModel lazy caches single-threaded across all active (og, box_size) pairs
	std::map<int, int> og_to_box;
	if (!do_ignore_optics)
	{
		for (size_t idx = r_begin; idx < r_end; idx++)
		{
			const int og = obsModel.getOpticsGroup(DF, active[idx].particle_id);
			if (og_to_box.find(og) == og_to_box.end())
			{
				const int bs = obsModel.getBoxSize(og);
				og_to_box[og] = bs;
				if ((do_ctf || do_reconstruct_ctf) && data_dim == 2)
				{
					if (obsModel.hasEvenZernike)
						(void)obsModel.getGammaOffset(og, bs);
					if (obsModel.hasOddZernikeForGroup(og))
						(void)obsModel.getPhaseCorrection(og, bs);
					if (obsModel.hasMtfForGroup(og))
					{
						(void)obsModel.getMtfImage(og, bs);
						(void)obsModel.getAverageMtfImage(bs);
					}
				}
			}
		}
	}

	// ---- Phase 1A: Exact-FP64 GPU 2D->3D Backprojection (opt-in via --gpu) ----
#ifdef _CUDA_ENABLED
	bool gpu_bp_done = false;
	if (do_gpu && data_dim == 2 && ref_dim == 3 && !do_ewald && !do_reconstruct_ctf &&
	    fn_noise == "" && fn_sub == "" && !read_weights &&
	    (interpolator == TRILINEAR || interpolator == NEAREST_NEIGHBOUR))
	{
		int uniform_box = -1;
		bool box_ok = true;
		if (do_ignore_optics)
		{
			uniform_box = output_boxsize;
		}
		else
		{
			for (const auto &kv : og_to_box)
			{
				if (uniform_box < 0)
					uniform_box = kv.second;
				else if (uniform_box != kv.second)
				{
					box_ok = false;
					break;
				}
			}
		}

		if (box_ok && uniform_box > 0 && (uniform_box & 1) == 0)
		{
			// Build compact active optics-group LUT table (og -> dense slot 0..K-1)
			std::map<int, int> og_to_slot;
			std::vector<CudaBp2DOpticsHost> optics_host;
			const RFLOAT *avg_mtf_ptr = NULL;

			if (do_ctf && !do_ignore_optics)
			{
				bool any_mtf = false;
				for (const auto &kv : og_to_box)
				{
					const int og = kv.first;
					const int slot_id = static_cast<int>(optics_host.size());
					og_to_slot[og] = slot_id;

					CudaBp2DOpticsHost oh;
					oh.gamma_offset = NULL;
					oh.phase_corr = NULL;
					oh.mtf_img = NULL;
					oh.has_mag = 0;
					oh.m00 = 1.0; oh.m01 = 0.0; oh.m10 = 0.0; oh.m11 = 1.0;

					if (obsModel.hasEvenZernike)
						oh.gamma_offset = obsModel.getGammaOffset(og, uniform_box).getData();
					if (obsModel.hasOddZernikeForGroup(og))
						oh.phase_corr = obsModel.getPhaseCorrection(og, uniform_box).getData();
					if (obsModel.hasMtfForGroup(og))
					{
						oh.mtf_img = obsModel.getMtfImage(og, uniform_box).getData();
						any_mtf = true;
					}
					if (obsModel.hasMagMatrices)
					{
						Matrix2D<RFLOAT> M = obsModel.getMagMatrix(og);
						oh.has_mag = 1;
						oh.m00 = static_cast<double>(M(0, 0));
						oh.m01 = static_cast<double>(M(0, 1));
						oh.m10 = static_cast<double>(M(1, 0));
						oh.m11 = static_cast<double>(M(1, 1));
					}
					optics_host.push_back(oh);
				}
				if (any_mtf)
					avg_mtf_ptr = obsModel.getAverageMtfImage(uniform_box).getData();
			}

			CudaBp2DConfig cfg;
			cfg.gpu_dev_id = recon_gpu_id;
			cfg.min_free_bytes = min_free_gpu_bytes;
			cfg.box_size = uniform_box;
			cfg.vol_xdim = static_cast<int>(backprojector.data.xdim);
			cfg.vol_ydim = static_cast<int>(backprojector.data.ydim);
			cfg.vol_zdim = static_cast<int>(backprojector.data.zdim);
			cfg.vol_start_y = static_cast<int>(STARTINGY(backprojector.data));
			cfg.vol_start_z = static_cast<int>(STARTINGZ(backprojector.data));
			const int max_r_pad = ROUND(backprojector.r_max * backprojector.padding_factor);
			const int min_r_nn_pad = ROUND(backprojector.r_min_nn * backprojector.padding_factor);
			cfg.max_r2 = max_r_pad * max_r_pad;
			cfg.min_r2_nn = min_r_nn_pad * min_r_nn_pad;
			cfg.is_trilinear = (interpolator == TRILINEAR) ? 1 : 0;
			cfg.do_ctf = do_ctf ? 1 : 0;
			cfg.do_ignore_optics = do_ignore_optics ? 1 : 0;
			cfg.ctf_phase_flipped = ctf_phase_flipped ? 1 : 0;
			cfg.only_flip_phases = only_flip_phases ? 1 : 0;
			cfg.intact_ctf_first_peak = intact_ctf_first_peak ? 1 : 0;
			cfg.do_fom_weighting = do_fom_weighting ? 1 : 0;
			cfg.avg_mtf = avg_mtf_ptr;
			cfg.force_num_slabs = 0;

			auto fillParams = [&](long int p, CudaBp2DParticleParams &out_p)
			{
				RFLOAT rot = 0., tilt = 0., psi = 0.;
				DF.getValue(EMDL_ORIENT_ROT, rot, p);
				DF.getValue(EMDL_ORIENT_TILT, tilt, p);
				DF.getValue(EMDL_ORIENT_PSI, psi, p);
				Matrix2D<RFLOAT> A3D;
				Euler_angles2matrix(rot, tilt, psi, A3D);

				int og = -1;
				int og_slot = -1;
				RFLOAT myPixelSize = angpix;
				bool ctf_premult = false;
				if (!do_ignore_optics)
				{
					og = obsModel.getOpticsGroup(DF, p);
					myPixelSize = obsModel.getPixelSize(og);
					ctf_premult = obsModel.getCtfPremultiplied(og);
					A3D = obsModel.applyAnisoMag(A3D, og);
					A3D = obsModel.applyScaleDifference(A3D, og, output_boxsize, angpix);
					auto it = og_to_slot.find(og);
					if (it != og_to_slot.end())
						og_slot = it->second;
				}
				Matrix2D<RFLOAT> Ainv = A3D.inv();
				Ainv *= static_cast<RFLOAT>(backprojector.padding_factor);

				RFLOAT tx = 0., ty = 0.;
				DF.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, tx, p);
				DF.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, ty, p);
				tx /= myPixelSize;
				ty /= myPixelSize;

				const double xshift = static_cast<double>(tx) / -static_cast<double>(uniform_box);
				const double yshift = static_cast<double>(ty) / -static_cast<double>(uniform_box);
				const bool has_shift = (std::fabs(static_cast<double>(tx)) > 0.0 || std::fabs(static_cast<double>(ty)) > 0.0) &&
				                       !(std::fabs(xshift) < XMIPP_EQUAL_ACCURACY && std::fabs(yshift) < XMIPP_EQUAL_ACCURACY);

				RFLOAT fom_val = 1.0;
				if (do_fom_weighting)
					DF.getValue(EMDL_PARTICLE_FOM, fom_val, p);

				out_p.a00 = static_cast<double>(Ainv(0, 0));
				out_p.a01 = static_cast<double>(Ainv(0, 1));
				out_p.a10 = static_cast<double>(Ainv(1, 0));
				out_p.a11 = static_cast<double>(Ainv(1, 1));
				out_p.a20 = static_cast<double>(Ainv(2, 0));
				out_p.a21 = static_cast<double>(Ainv(2, 1));
				out_p.twopi_xshift = 2.0 * PI * xshift;
				out_p.twopi_yshift = 2.0 * PI * yshift;
				out_p.has_shift = has_shift ? 1 : 0;
				out_p.og_idx = og_slot;
				out_p.ctf_premultiplied = ctf_premult ? 1 : 0;
				out_p._pad0 = 0;
				out_p.inv_s_angpix = 1.0 / (static_cast<double>(uniform_box) * static_cast<double>(myPixelSize));
				out_p.fom = static_cast<double>(fom_val);

				if (do_ctf)
				{
					CTF ctf;
					if (do_ignore_optics)
						ctf.read(DF, DF, p);
					else
						ctf.readByGroup(DF, &obsModel, p);
					const double k1 = static_cast<double>(ctf.getK1());
					out_p.K1_Axx = k1 * static_cast<double>(ctf.getAxx());
					out_p.K1_2Axy = k1 * 2.0 * static_cast<double>(ctf.getAxy());
					out_p.K1_Ayy = k1 * static_cast<double>(ctf.getAyy());
					out_p.K2 = static_cast<double>(ctf.getK2());
					out_p.gamma_const = -static_cast<double>(ctf.getK5()) - static_cast<double>(ctf.getK3());
					out_p.K4 = static_cast<double>(ctf.getK4());
					out_p.scale = static_cast<double>(ctf.scale);
					out_p.dose = static_cast<double>(ctf.dose);
				}
				else
				{
					out_p.K1_Axx = out_p.K1_2Axy = out_p.K1_Ayy = out_p.K2 = 0.0;
					out_p.gamma_const = out_p.K4 = out_p.dose = 0.0;
					out_p.scale = 1.0;
				}
			};

			auto runGpuBpSession = [&](const CudaBp2DConfig &run_cfg,
			                           Complex *dst_data,
			                           RFLOAT *dst_weight,
			                           size_t dst_elems,
			                           int &out_num_slabs,
			                           bool show_progress,
			                           std::string &out_fail) -> bool
			{
				out_num_slabs = 0;
				out_fail.clear();
				int batch_cap = 0;
				CudaBackproject2DContext *ctx = cudaBackproject2DCreate(
					run_cfg,
					optics_host.empty() ? NULL : optics_host.data(),
					static_cast<int>(optics_host.size()),
					batch_cap,
					out_fail);
				if (ctx == NULL)
					return false;

				std::unique_ptr<CudaBackproject2DContext, decltype(&cudaBackproject2DDestroy)>
					ctx_guard(ctx, &cudaBackproject2DDestroy);

				const int num_slabs = cudaBackproject2DGetNumSlabs(ctx);
				out_num_slabs = num_slabs;

				const size_t box_pix = static_cast<size_t>(uniform_box) * static_cast<size_t>(uniform_box);
				const int sh = uniform_box / 2 + 1;
				const size_t max_sbytes = box_pix * 4ULL; // all supported MRC modes are <= 4 bytes/pixel
				const size_t max_coalesce_bytes = std::max<size_t>(16ULL << 20, static_cast<size_t>(batch_cap) * max_sbytes);
				const bool use_nfs_opt = (MrcsFastReader::getIoNfsOptMode() > 0);
				const size_t max_gap_bytes = use_nfs_opt ? MrcsFastReader::getMaxCoalesceGapBytes() : 0ULL;

				// For multi-slab mode (num_slabs > 1): precompute exact particle params once in parallel
				// and build per-slab Z-range-culled particle lists preserving stack locality.
				std::vector<CudaBp2DParticleParams> precomp_params;
				std::vector<std::vector<size_t>> slab_lists;
				size_t total_work = my_count;
				const bool use_multi_slab = (num_slabs > 1);
				if (use_multi_slab)
				{
					precomp_params.resize(my_count);
					std::vector<int> p_zmin(my_count, 0);
					std::vector<int> p_zmax(my_count, run_cfg.vol_zdim - 1);
					const double max_r_d = std::sqrt(static_cast<double>(run_cfg.max_r2));
					const double sh_m1 = static_cast<double>(sh - 1);
					const int prep_thr = static_cast<int>(std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(nr_threads), my_count)));
					#pragma omp parallel for schedule(static) num_threads(prep_thr) if(prep_thr > 1 && my_count >= 64)
					for (size_t li = 0; li < my_count; li++)
					{
						fillParams(active[r_begin + li].particle_id, precomp_params[li]);
						const CudaBp2DParticleParams &pp = precomp_params[li];
						// Exact ellipsoid bound: max |a20*j + a21*y| s.t. ||Ainv * [j,y]^T||^2 <= max_r2
						const double g00 = pp.a00 * pp.a00 + pp.a10 * pp.a10 + pp.a20 * pp.a20;
						const double g01 = pp.a00 * pp.a01 + pp.a10 * pp.a11 + pp.a20 * pp.a21;
						const double g11 = pp.a01 * pp.a01 + pp.a11 * pp.a11 + pp.a21 * pp.a21;
						const double det = g00 * g11 - g01 * g01;
						double z_bound = max_r_d;
						if (det > 1e-24)
						{
							const double quad = (g11 * pp.a20 * pp.a20 - 2.0 * g01 * pp.a20 * pp.a21 + g00 * pp.a21 * pp.a21) / det;
							if (quad >= 0.0)
								z_bound = std::min(z_bound, std::sqrt(static_cast<double>(run_cfg.max_r2) * quad));
						}
						// Exact 2D square bound: |j| <= sh-1, |y| <= sh-1
						z_bound = std::min(z_bound, (std::fabs(pp.a20) + std::fabs(pp.a21)) * sh_m1);
						if (!std::isfinite(z_bound))
							z_bound = max_r_d;
						p_zmin[li] = static_cast<int>(std::floor(-z_bound)) - run_cfg.vol_start_z - 2;
						p_zmax[li] = static_cast<int>(std::ceil(z_bound)) - run_cfg.vol_start_z + 2;
					}

					slab_lists.resize(static_cast<size_t>(num_slabs));
					total_work = 0;
					for (int s = 0; s < num_slabs; s++)
					{
						int zs = 0, ze = 0;
						cudaBackproject2DGetSlabRange(ctx, s, zs, ze);
						auto &sl = slab_lists[static_cast<size_t>(s)];
						sl.reserve(my_count / static_cast<size_t>(std::max(1, num_slabs / 2)));
						for (size_t li = 0; li < my_count; li++)
						{
							if (!(p_zmax[li] < zs || p_zmin[li] >= ze))
								sl.push_back(li);
						}
						total_work += sl.size();
					}
					if (show_progress && verb > 0)
					{
						int zs0 = 0, ze0 = 0;
						cudaBackproject2DGetSlabRange(ctx, 0, zs0, ze0);
						const double avg_pct = (my_count > 0)
							? (100.0 * static_cast<double>(total_work) / (static_cast<double>(num_slabs) * static_cast<double>(my_count)))
							: 0.0;
						std::cout << " + NOTE: GPU 2D->3D backprojection using Z-slab mode ("
						          << num_slabs << " slabs, slab_z=" << (ze0 - zs0)
						          << ", avg " << static_cast<int>(avg_pct + 0.5) << "% particles/slab)." << std::endl;
					}
				}

				const size_t barstep = std::max<size_t>(1, total_work / 120);
				size_t done_work = 0;
				bool ok = true;

				struct PendingSlice
				{
					size_t pass_pos;
					const uint8_t *raw_ptr;
					int mode;
					bool swap;
				};
				std::vector<uint8_t> raw_buf;
				std::vector<MrcsFastReader::SliceRequest> reqs;
				std::vector<PendingSlice> pending;
				reqs.reserve(static_cast<size_t>(batch_cap));
				pending.reserve(static_cast<size_t>(batch_cap));
				Image<RFLOAT> fallback_img;
				MrcsFastReader::MrcsFdCache recon_fd_cache;

				for (int s = 0; ok && s < num_slabs; s++)
				{
					if (!cudaBackproject2DBeginSlab(ctx, s))
					{
						ok = false;
						out_fail = "GPU slab initialization failed";
						break;
					}

					const size_t pass_count = use_multi_slab ? slab_lists[static_cast<size_t>(s)].size() : my_count;
					const size_t *slab_ptr = (use_multi_slab && !slab_lists[static_cast<size_t>(s)].empty())
						? slab_lists[static_cast<size_t>(s)].data() : NULL;
					auto getLocalIdx = [&](size_t pos) -> size_t {
						return use_multi_slab ? slab_ptr[pos] : pos;
					};

					int cur_slot = 0;
					int cur_n = 0;
					CudaBp2DParticleParams *cur_params = NULL;
					double *cur_real = NULL;
					if (pass_count > 0)
					{
						cur_real = cudaBackproject2DAcquireSlot(ctx, cur_slot, &cur_params);
						if (!cur_real)
						{
							ok = false;
							out_fail = "GPU initial slot acquisition failed";
							break;
						}
					}

					auto flushSlotIfFull = [&](bool force) -> bool
					{
						if (cur_n == 0 || (!force && cur_n < batch_cap))
							return true;
						if (!cudaBackproject2DSubmitSlot(ctx, cur_slot, cur_n))
						{
							ok = false;
							out_fail = "GPU batch submission failed";
							return false;
						}
						done_work += static_cast<size_t>(cur_n);
						if (show_progress && verb > 0 && (force || (done_work % barstep) < static_cast<size_t>(cur_n)))
						{
							const size_t mapped = (total_work > 0)
								? std::min(my_count, (done_work * my_count) / total_work)
								: my_count;
							progress_bar(static_cast<long int>(mapped));
						}
						cur_n = 0;
						if (!force)
						{
							cur_slot ^= 1;
							cur_real = cudaBackproject2DAcquireSlot(ctx, cur_slot, &cur_params);
							if (!cur_real)
							{
								ok = false;
								out_fail = "GPU slot synchronization failed";
								return false;
							}
						}
						return true;
					};

					size_t pos = 0;
					while (ok && pos < pass_count)
					{
						const size_t active_idx0 = r_begin + getLocalIdx(pos);
						if (active[active_idx0].fast_mrcs)
						{
							const FileName &stk = active[active_idx0].fn_stack;
							size_t run_end = pos + 1;
							while (run_end < pass_count)
							{
								const size_t aidx = r_begin + getLocalIdx(run_end);
								if (!active[aidx].fast_mrcs || active[aidx].fn_stack != stk)
									break;
								run_end++;
							}

							size_t sub_pos = pos;
							while (ok && sub_pos < run_end)
							{
								const size_t avail_slots = static_cast<size_t>(batch_cap - cur_n);
								reqs.clear();
								const long int first_slice = active[r_begin + getLocalIdx(sub_pos)].slice_idx;
								long int last_slice = first_slice;
								size_t sub_end = sub_pos;
								while (sub_end < run_end && reqs.size() < avail_slots)
								{
									const long int sidx = active[r_begin + getLocalIdx(sub_end)].slice_idx;
									if (sub_end > sub_pos)
									{
										if (sidx < last_slice)
											break;
										const uint64_t gap = static_cast<uint64_t>(sidx - last_slice);
										if (use_nfs_opt)
										{
											const uint64_t gap_bytes = (gap > 1ULL) ? (gap - 1ULL) * static_cast<uint64_t>(max_sbytes) : 0ULL;
											if (gap > 2ULL && gap_bytes > static_cast<uint64_t>(max_gap_bytes))
												break;
										}
										else if (gap > 2ULL)
										{
											break;
										}
										const uint64_t span_slices = static_cast<uint64_t>(sidx - first_slice) + 1ULL;
										if (span_slices > static_cast<uint64_t>(max_coalesce_bytes) / static_cast<uint64_t>(max_sbytes))
											break;
									}
									reqs.push_back({sidx, sub_end});
									last_slice = sidx;
									sub_end++;
								}

								pending.clear();
								bool dim_mismatch = false;
								bool fast_ok = MrcsFastReader::readSortedStackRaw(
									stk, reqs, raw_buf,
									[&](size_t p_pos, const uint8_t *raw_ptr, const MrcsFastReader::MrcsStackMeta &meta) -> bool
									{
										if (meta.nx != uniform_box || meta.ny != uniform_box)
										{
											dim_mismatch = true;
											return false;
										}
										pending.push_back({p_pos, raw_ptr, meta.mode, meta.swap});
										return true;
									},
									/*advise_dontneed=*/false,
									max_coalesce_bytes,
									&recon_fd_cache);

								if (fast_ok && pending.size() == reqs.size())
								{
									const int base_n = cur_n;
									const int m_cnt = static_cast<int>(pending.size());
									const int dec_thr = std::max(1, std::min<int>(nr_threads, m_cnt));
									// Parallelize decodeSlice + fillParams across the batch into pinned slot cur_slot
									// while GPU asynchronously processes cur_slot ^ 1
									#pragma omp parallel for schedule(static) num_threads(dec_thr) if(dec_thr > 1 && m_cnt >= 2)
									for (int t = 0; t < m_cnt; t++)
									{
										const PendingSlice &ps = pending[static_cast<size_t>(t)];
										const size_t l_idx = getLocalIdx(ps.pass_pos);
										double *dst_pix = cur_real + static_cast<size_t>(base_n + t) * box_pix;
										MrcsFastReader::decodeSlice<double>(ps.raw_ptr, box_pix, ps.mode, ps.swap, dst_pix);
										if (use_multi_slab)
											cur_params[base_n + t] = precomp_params[l_idx];
										else
											fillParams(active[r_begin + l_idx].particle_id, cur_params[base_n + t]);
									}
									cur_n += m_cnt;
									if (!flushSlotIfFull(false))
										ok = false;
								}
								else if (dim_mismatch)
								{
									out_fail = "image dimensions differ from uniform box size";
									ok = false;
								}
								else
								{
									for (size_t k = sub_pos; ok && k < sub_end; k++)
									{
										const size_t l_idx = getLocalIdx(k);
										FileName fn_img_p;
										DF.getValue(EMDL_IMAGE_NAME, fn_img_p, active[r_begin + l_idx].particle_id);
										fallback_img.read(fn_img_p);
										if (static_cast<int>(XSIZE(fallback_img())) != uniform_box ||
											static_cast<int>(YSIZE(fallback_img())) != uniform_box ||
											static_cast<int>(ZSIZE(fallback_img())) != 1 ||
											static_cast<int>(NSIZE(fallback_img())) != 1)
										{
											out_fail = "image dimensions differ from uniform box size";
											ok = false;
											break;
										}
										double *dst_pix = cur_real + static_cast<size_t>(cur_n) * box_pix;
										const RFLOAT *src_pix = MULTIDIM_ARRAY(fallback_img());
										for (size_t q = 0; q < box_pix; q++)
											dst_pix[q] = static_cast<double>(src_pix[q]);
										if (use_multi_slab)
											cur_params[cur_n] = precomp_params[l_idx];
										else
											fillParams(active[r_begin + l_idx].particle_id, cur_params[cur_n]);
										cur_n++;
										if (!flushSlotIfFull(false))
											ok = false;
									}
								}
								sub_pos = sub_end;
							}
							pos = run_end;
						}
						else
						{
							const size_t l_idx = getLocalIdx(pos);
							FileName fn_img_p;
							DF.getValue(EMDL_IMAGE_NAME, fn_img_p, active[r_begin + l_idx].particle_id);
							fallback_img.read(fn_img_p);
							if (static_cast<int>(XSIZE(fallback_img())) != uniform_box ||
								static_cast<int>(YSIZE(fallback_img())) != uniform_box ||
								static_cast<int>(ZSIZE(fallback_img())) != 1 ||
								static_cast<int>(NSIZE(fallback_img())) != 1)
							{
								out_fail = "image dimensions differ from uniform box size";
								ok = false;
								break;
							}
							double *dst_pix = cur_real + static_cast<size_t>(cur_n) * box_pix;
							const RFLOAT *src_pix = MULTIDIM_ARRAY(fallback_img());
							for (size_t q = 0; q < box_pix; q++)
								dst_pix[q] = static_cast<double>(src_pix[q]);
							if (use_multi_slab)
								cur_params[cur_n] = precomp_params[l_idx];
							else
								fillParams(active[r_begin + l_idx].particle_id, cur_params[cur_n]);
							cur_n++;
							if (!flushSlotIfFull(false))
								ok = false;
							pos++;
						}
					}

					if (ok && !flushSlotIfFull(true))
						ok = false;

					if (ok)
					{
						ok = use_multi_slab
							? cudaBackproject2DFinishSlabAndCopy(ctx, s, dst_data, dst_weight, dst_elems)
							: cudaBackproject2DFinishAndCopy(ctx, dst_data, dst_weight, dst_elems);
						if (!ok)
							out_fail = "GPU D2H copy failed";
					}
				}

				ctx_guard.reset();
				if (ok && show_progress && verb > 0)
					progress_bar(static_cast<long int>(my_count));
				return ok;
			};

			int actual_num_slabs = 0;
			std::string fail_reason;
			const size_t vol_elems = static_cast<size_t>(MULTIDIM_SIZE(backprojector.data));
			bool ok = runGpuBpSession(
				cfg,
				MULTIDIM_ARRAY(backprojector.data),
				MULTIDIM_ARRAY(backprojector.weight),
				vol_elems,
				actual_num_slabs,
				/*show_progress=*/true,
				fail_reason);

			if (ok)
			{
				gpu_bp_done = true;

				// Live self-check (RELION_RECON_BP_SLAB=2): force num_slabs=2 on a fitting box and compare vs num_slabs=1
				if (cudaReconBpSlabMode() == 2)
				{
					if (actual_num_slabs == 1 && cfg.vol_zdim >= 2)
					{
						CudaBp2DConfig chk_cfg = cfg;
						chk_cfg.force_num_slabs = 2;
						MultidimArray<Complex> chk_data;
						MultidimArray<RFLOAT> chk_weight;
						chk_data.initZeros(backprojector.data);
						chk_weight.initZeros(backprojector.weight);
						int chk_slabs = 0;
						std::string chk_fail;
						if (!runGpuBpSession(chk_cfg, MULTIDIM_ARRAY(chk_data), MULTIDIM_ARRAY(chk_weight),
						                     vol_elems, chk_slabs, /*show_progress=*/false, chk_fail) ||
						    chk_slabs < 2)
						{
							REPORT_ERROR("RELION_RECON_BP_SLAB=2 self-check FAILED: forced 2-slab run failed (" + chk_fail + ")");
						}
						double max_d = 0.0, ref_d = 0.0, max_w = 0.0, ref_w = 0.0;
						const Complex *ref_dp = MULTIDIM_ARRAY(backprojector.data);
						const Complex *chk_dp = MULTIDIM_ARRAY(chk_data);
						const RFLOAT *ref_wp = MULTIDIM_ARRAY(backprojector.weight);
						const RFLOAT *chk_wp = MULTIDIM_ARRAY(chk_weight);
						for (size_t q = 0; q < vol_elems; q++)
						{
							const double rdr = static_cast<double>(ref_dp[q].real);
							const double rdi = static_cast<double>(ref_dp[q].imag);
							const double cdr = static_cast<double>(chk_dp[q].real);
							const double cdi = static_cast<double>(chk_dp[q].imag);
							const double rw  = static_cast<double>(ref_wp[q]);
							const double cw  = static_cast<double>(chk_wp[q]);
							if (!std::isfinite(rdr) || !std::isfinite(rdi) || !std::isfinite(cdr) ||
							    !std::isfinite(cdi) || !std::isfinite(rw) || !std::isfinite(cw))
							{
								REPORT_ERROR("RELION_RECON_BP_SLAB=2 self-check FAILED: non-finite value detected");
							}
							ref_d = std::max(ref_d, std::max(std::fabs(rdr), std::fabs(rdi)));
							max_d = std::max(max_d, std::max(std::fabs(rdr - cdr), std::fabs(rdi - cdi)));
							ref_w = std::max(ref_w, std::fabs(rw));
							max_w = std::max(max_w, std::fabs(rw - cw));
						}
						const double rel_d = (ref_d > 0.0) ? (max_d / ref_d) : max_d;
						const double rel_w = (ref_w > 0.0) ? (max_w / ref_w) : max_w;
						const double slab_tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-12 : 1e-6;
						if (!std::isfinite(rel_d) || !std::isfinite(rel_w) || rel_d > slab_tol || rel_w > slab_tol)
						{
							std::ostringstream oss;
							oss << "RELION_RECON_BP_SLAB=2 self-check FAILED: rel_data=" << rel_d
							    << " rel_weight=" << rel_w << " (tol=1e-12)";
							REPORT_ERROR(oss.str());
						}
						if (verb > 0)
						{
							std::cout << " [RELION_RECON_BP_SLAB=2] PASS (vol_zdim=" << cfg.vol_zdim
							          << ", num_slabs=" << chk_slabs
							          << ", rel_data=" << rel_d
							          << ", rel_weight=" << rel_w << ")" << std::endl;
						}
					}
					else if (actual_num_slabs >= 2)
					{
						const Complex *dp = MULTIDIM_ARRAY(backprojector.data);
						const RFLOAT *wp = MULTIDIM_ARRAY(backprojector.weight);
						for (size_t q = 0; q < vol_elems; q++)
						{
							if (!std::isfinite(static_cast<double>(dp[q].real)) ||
							    !std::isfinite(static_cast<double>(dp[q].imag)) ||
							    !std::isfinite(static_cast<double>(wp[q])))
							{
								REPORT_ERROR("RELION_RECON_BP_SLAB=2 self-check FAILED: non-finite value in multi-slab output");
							}
						}
						if (verb > 0)
						{
							std::cout << " [RELION_RECON_BP_SLAB=2] INFO (vol_zdim=" << cfg.vol_zdim
							          << ", num_slabs=" << actual_num_slabs
							          << "; volume already exceeded single-slab VRAM, finiteness verified)" << std::endl;
						}
					}
				}
			}
			else
			{
				if (actual_num_slabs > 0)
				{
					// Reset host accumulators cleanly before falling back to Phase 1B CPU
					backprojector.data.initZeros();
					backprojector.weight.initZeros();
					if (verb > 0)
						std::cerr << " + NOTE: GPU 2D->3D backprojection fell back to CPU (" << fail_reason << ")." << std::endl;
				}
				else if (verb > 0 && !fail_reason.empty())
				{
					std::cerr << " + NOTE: GPU 2D->3D backprojection unavailable (" << fail_reason << "); using multi-threaded CPU." << std::endl;
				}
			}
		}
	}

	if (gpu_bp_done)
		return;
#endif // _CUDA_ENABLED

	// ---- Phase 1B: Multi-Threaded OpenMP CPU Backprojection (stack-grouped MrcsFastReader + reused FFTW plans) ----
	struct Chunk
	{
		size_t begin;
		size_t end;
		bool fast_mrcs;
	};
	std::vector<Chunk> chunks;
	{
		const size_t max_chunk_parts = 128;
		size_t idx = r_begin;
		while (idx < r_end)
		{
			if (active[idx].fast_mrcs)
			{
				const FileName &stk = active[idx].fn_stack;
				size_t run_end = idx + 1;
				while (run_end < r_end && active[run_end].fast_mrcs && active[run_end].fn_stack == stk)
					run_end++;
				for (size_t c = idx; c < run_end; c += max_chunk_parts)
					chunks.push_back({c, std::min(c + max_chunk_parts, run_end), true});
				idx = run_end;
			}
			else
			{
				size_t run_end = idx + 1;
				while (run_end < r_end && !active[run_end].fast_mrcs && (run_end - idx) < max_chunk_parts)
					run_end++;
				chunks.push_back({idx, run_end, false});
				idx = run_end;
			}
		}
	}

	const int n_thr = std::max(1, std::min<int>(nr_threads, static_cast<int>(chunks.size())));
	const bool use_thread_safe = (n_thr > 1);
	const size_t barstep = std::max<size_t>(1, my_count / 120);
	std::atomic<size_t> done_atomic(0);
	size_t last_progress_reported = 0;
	std::atomic<bool> abort_flag(false);
	std::exception_ptr first_exc = nullptr;

	{
		ScopedFftwPlanThreads plan_guard(1);
		MrcsFastReader::MrcsFdCache cpu_fd_cache;
		MrcsFastReader::MrcsFdCache *cpu_fd_ptr =
			(MrcsFastReader::getIoNfsOptMode() > 0) ? &cpu_fd_cache : nullptr;

		#pragma omp parallel num_threads(n_thr) if(n_thr > 1)
		{
			BackprojectScratch sc;
			std::vector<uint8_t> raw_buf;
			std::vector<RFLOAT> dec_buf;
			std::vector<MrcsFastReader::SliceRequest> reqs;

			#pragma omp for schedule(dynamic, 1)
			for (size_t ci = 0; ci < chunks.size(); ci++)
			{
				if (abort_flag.load(std::memory_order_relaxed))
					continue;
				try
				{
					const Chunk &ch = chunks[ci];
					if (ch.fast_mrcs)
					{
						const FileName &stk = active[ch.begin].fn_stack;
						reqs.clear();
						reqs.reserve(ch.end - ch.begin);
						for (size_t k = ch.begin; k < ch.end; k++)
							reqs.push_back({active[k].slice_idx, k});

						size_t processed_in_chunk = 0;
						bool fast_ok = MrcsFastReader::readSortedStackRaw(
							stk, reqs, raw_buf,
							[&](size_t item_idx, const uint8_t *raw_ptr, const MrcsFastReader::MrcsStackMeta &meta) -> bool
							{
								const size_t npix = static_cast<size_t>(meta.nx) * static_cast<size_t>(meta.ny);
								if (dec_buf.size() < npix)
									dec_buf.resize(npix);
								MrcsFastReader::decodeSlice<RFLOAT>(raw_ptr, npix, meta.mode, meta.swap, dec_buf.data());
								backprojectOneParticleWithScratch(active[item_idx].particle_id, sc,
								                                  dec_buf.data(), meta.nx, meta.ny, use_thread_safe);
								processed_in_chunk++;
								size_t prev = done_atomic.fetch_add(1, std::memory_order_relaxed);
								if (verb > 0 && ((prev + 1) % barstep == 0))
								{
									#pragma omp critical(recon_progress_bar)
									{
										const size_t cur_done = done_atomic.load(std::memory_order_relaxed);
										if (cur_done > last_progress_reported)
										{
											last_progress_reported = cur_done;
											progress_bar(static_cast<long int>(cur_done));
										}
									}
								}
								return !abort_flag.load(std::memory_order_relaxed);
							},
							/*advise_dontneed=*/false,
							(8ULL << 20),
							cpu_fd_ptr);

						if (!fast_ok && !abort_flag.load(std::memory_order_relaxed))
						{
							for (size_t k = ch.begin + processed_in_chunk; k < ch.end; k++)
							{
								if (abort_flag.load(std::memory_order_relaxed))
									break;
								backprojectOneParticleWithScratch(active[k].particle_id, sc, NULL, 0, 0, use_thread_safe);
								size_t prev = done_atomic.fetch_add(1, std::memory_order_relaxed);
								if (verb > 0 && ((prev + 1) % barstep == 0))
								{
									#pragma omp critical(recon_progress_bar)
									{
										const size_t cur_done = done_atomic.load(std::memory_order_relaxed);
										if (cur_done > last_progress_reported)
										{
											last_progress_reported = cur_done;
											progress_bar(static_cast<long int>(cur_done));
										}
									}
								}
							}
						}
					}
					else
					{
						for (size_t k = ch.begin; k < ch.end; k++)
						{
							if (abort_flag.load(std::memory_order_relaxed))
								break;
							backprojectOneParticleWithScratch(active[k].particle_id, sc, NULL, 0, 0, use_thread_safe);
							size_t prev = done_atomic.fetch_add(1, std::memory_order_relaxed);
							if (verb > 0 && ((prev + 1) % barstep == 0))
							{
								#pragma omp critical(recon_progress_bar)
								{
									const size_t cur_done = done_atomic.load(std::memory_order_relaxed);
									if (cur_done > last_progress_reported)
									{
										last_progress_reported = cur_done;
										progress_bar(static_cast<long int>(cur_done));
									}
								}
							}
						}
					}
				}
				catch (...)
				{
					#pragma omp critical(recon_exception)
					{
						if (!first_exc)
							first_exc = std::current_exception();
						abort_flag.store(true, std::memory_order_release);
					}
				}
			}
		}
	}

	if (first_exc)
		std::rethrow_exception(first_exc);

	if (verb > 0)
		progress_bar(static_cast<long int>(my_count));
}

void Reconstructor::backprojectOneParticle(long int p)
{
	BackprojectScratch sc;
	backprojectOneParticleWithScratch(p, sc, NULL, 0, 0, false);
}

void Reconstructor::backprojectOneParticleWithScratch(long int p, BackprojectScratch &sc,
                                                      const RFLOAT *preloaded_img,
                                                      int preloaded_nx, int preloaded_ny,
                                                      bool thread_safe)
{
	RFLOAT rot = 0., tilt = 0., psi = 0., fom = 1., r_ewald_sphere = -1.;
	Matrix2D<RFLOAT> A3D;
	MultidimArray<RFLOAT> &Fctf = sc.Fctf;
	MultidimArray<RFLOAT> &FstMulti = sc.FstMulti;
	Matrix1D<RFLOAT> trans(2);
	FourierTransformer &transformer = sc.transformer;

	bool do_subtomo_correction = false;

	int randSubset = 0, classid = 0;
	DF.getValue(EMDL_PARTICLE_RANDOM_SUBSET, randSubset, p);
	DF.getValue(EMDL_PARTICLE_CLASS, classid, p);

	if (subset >= 1 && subset <= 2 && randSubset != subset)
		return;

	if (chosen_class >= 0 && chosen_class != classid)
		return;

	// Rotations
	if (ref_dim == 2)
	{
		rot = tilt = 0.;
	}
	else
	{
		DF.getValue(EMDL_ORIENT_ROT, rot, p);
		DF.getValue(EMDL_ORIENT_TILT, tilt, p);
	}

	psi = 0.;
	DF.getValue(EMDL_ORIENT_PSI, psi, p);

	if (angular_error > 0.)
	{
		rot += rnd_gaus(0., angular_error);
		tilt += rnd_gaus(0., angular_error);
		psi += rnd_gaus(0., angular_error);
		//std::cout << rnd_gaus(0., angular_error) << std::endl;
	}

	Euler_angles2matrix(rot, tilt, psi, A3D);

	// If we are considering Ewald sphere curvature, the mag. matrix
	// has to be provided to the backprojector explicitly
	// (to avoid creating an Ewald ellipsoid)
	int opticsGroup=-1;
	int myBoxSize = output_boxsize; // Without optics groups, the output box size is always the same as the one from the input images
	RFLOAT myPixelSize = angpix; // Without optics groups, the pixel size is always the same as the one from the input images
	bool ctf_premultiplied = false;
	if (!do_ignore_optics)
	{
		opticsGroup = obsModel.getOpticsGroup(DF, p);
		myBoxSize = obsModel.getBoxSize(opticsGroup);
		myPixelSize = obsModel.getPixelSize(opticsGroup);
		ctf_premultiplied = obsModel.getCtfPremultiplied(opticsGroup);
		if (do_ewald && ctf_premultiplied)
			REPORT_ERROR("We cannot perform Ewald sphere correction on CTF premultiplied particles.");
		Matrix2D<RFLOAT> magMat;
		if (!do_ewald)
		{
			A3D = obsModel.applyAnisoMag(A3D, opticsGroup);
		}
		A3D = obsModel.applyScaleDifference(A3D, opticsGroup, output_boxsize, angpix);
	}

	// Translations (either through phase-shifts or in real space
	trans.initZeros();
	DF.getValue( EMDL_ORIENT_ORIGIN_X_ANGSTROM, XX(trans), p);
	DF.getValue( EMDL_ORIENT_ORIGIN_Y_ANGSTROM, YY(trans), p);

	if (shift_error > 0.)
	{
		XX(trans) += rnd_gaus(0., shift_error);
		YY(trans) += rnd_gaus(0., shift_error);
	}

	if (data_dim == 3)
	{
		trans.resize(3);
		DF.getValue( EMDL_ORIENT_ORIGIN_Z_ANGSTROM, ZZ(trans), p);

		if (shift_error > 0.)
		{
			ZZ(trans) += rnd_gaus(0., shift_error);
		}
	}

	// As of v3.1, shifts are in Angstroms in the STAR files, convert back to pixels here
	trans/= myPixelSize;

	if (do_fom_weighting)
	{
		DF.getValue( EMDL_PARTICLE_FOM, fom, p);
	}

	// Use either selfTranslate OR shiftImageInFourierTransform!!
	//selfTranslate(img(), trans, WRAP);

	MultidimArray<Complex> &Fsub = sc.Fsub;
	MultidimArray<Complex> &F2D = sc.F2D;
	MultidimArray<Complex> &F2DP = sc.F2DP;
	MultidimArray<Complex> &F2DQ = sc.F2DQ;
	FileName fn_img;
	Image<RFLOAT> &img = sc.img;

	if (!do_reconstruct_ctf && fn_noise == "")
	{
		if (preloaded_img != NULL && preloaded_nx > 0 && preloaded_ny > 0)
		{
			img().reshape(preloaded_ny, preloaded_nx);
			std::memcpy(MULTIDIM_ARRAY(img()), preloaded_img,
			            static_cast<size_t>(preloaded_nx) * static_cast<size_t>(preloaded_ny) * sizeof(RFLOAT));
		}
		else
		{
			DF.getValue(EMDL_IMAGE_NAME, fn_img, p);
			if (thread_safe)
			{
				#pragma omp critical(recon_img_read)
				{
					img.read(fn_img);
				}
			}
			else
			{
				img.read(fn_img);
			}
		}
		img().setXmippOrigin();
		transformer.FourierTransform(img(), F2D);
		CenterFFTbySign(F2D);

		if (ABS(XX(trans)) > 0. || ABS(YY(trans)) > 0. || ABS(ZZ(trans)) > 0. ) // ZZ(trans) is 0 in case data_dim=2
		{
			shiftImageInFourierTransform(F2D, F2D, XSIZE(img()), XX(trans), YY(trans), ZZ(trans));
		}
	}
	else
	{
		// Explicitly zero hoisted F2D (fn_noise accumulates with +=!)
		if (data_dim == 3) F2D.initZeros(myBoxSize, myBoxSize, myBoxSize / 2 + 1);
		else F2D.initZeros(myBoxSize, myBoxSize / 2 + 1);
	}

	if (fn_noise != "")
	{

		int optics_group = 0;
		DF.getValue(EMDL_IMAGE_OPTICS_GROUP, optics_group);

		// Make coloured noise image
		FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(F2D)
		{
			int ires = ROUND(sqrt((RFLOAT)(kp*kp + ip*ip + jp*jp)));
			ires = XMIPP_MIN(ires, myBoxSize/2); // at freqs higher than Nyquist: use last sigma2 value

			RFLOAT sigma = sqrt(DIRECT_A1D_ELEM(model.sigma2_noise[optics_group], ires));
			DIRECT_A3D_ELEM(F2D, k, i, j).real += rnd_gaus(0., sigma);
			DIRECT_A3D_ELEM(F2D, k, i, j).imag += rnd_gaus(0., sigma);
		}
	}

	Fctf.resize(F2D);
	Fctf.initConstant(1.);

	// Apply CTF if necessary
	if (do_ctf || do_reconstruct_ctf)
	{

		// Also allow 3D CTF correction here
		if (data_dim == 3)
		{
			Image<RFLOAT> Ictf;
			FileName fn_ctf;
			if (!DF.getValue(EMDL_CTF_IMAGE, fn_ctf, p))
				REPORT_ERROR("ERROR: cannot find rlnCtfImage for 3D CTF correction!");
			if (thread_safe)
			{
				#pragma omp critical(recon_img_read)
				{
					Ictf.read(fn_ctf);
				}
			}
			else
			{
				Ictf.read(fn_ctf);
			}

			// If there is a redundant half, get rid of it
			if (XSIZE(Ictf()) == YSIZE(Ictf()))
			{
				Ictf().setXmippOrigin();
				FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fctf)
				{
					// Use negative kp,ip and jp indices, because the origin in the ctf_img lies half a pixel to the right of the actual center....
					DIRECT_A3D_ELEM(Fctf, k, i, j) = A3D_ELEM(Ictf(), -kp, -ip, -jp);
				}
			}
			// otherwise, just window the CTF to the current resolution
			else if (XSIZE(Ictf()) == YSIZE(Ictf()) / 2 + 1)
			{
				// If subtomos are not normalised MULTI is included and we don't need to read it
				if (ZSIZE(Ictf()) == YSIZE(Ictf()))
				{
					windowFourierTransform(Ictf(), Fctf, YSIZE(Fctf));
				}
				else if (ZSIZE(Ictf()) == YSIZE(Ictf())*2) // Subtomo multiplicity weights included in the CTF file
				{
					MultidimArray<RFLOAT> &Mctf = Ictf();
					long int max_r2 = (XSIZE(Mctf) - 1) * (XSIZE(Mctf) - 1);

					if (!normalised_subtomo || skip_subtomo_correction)
					{
						FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fctf)
						{
							// Make sure windowed FT has nothing in the corners, otherwise we end up with an asymmetric FT!
							if (kp * kp + ip * ip + jp * jp <= max_r2)
							{
								FFTW_ELEM(Fctf, kp, ip, jp) = DIRECT_A3D_ELEM(Mctf, ((kp < 0) ? (kp + YSIZE(Mctf)) : (kp)), \
								((ip < 0) ? (ip + YSIZE(Mctf)) : (ip)), jp);
							}
							else
								FFTW_ELEM(Fctf, kp, ip, jp) = 0.;
						}
					}
					else
					{
						FstMulti.resize(F2D);
						do_subtomo_correction = true;
						FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fctf)
						{
							// Make sure windowed FT has nothing in the corners, otherwise we end up with an asymmetric FT!
							if (kp * kp + ip * ip + jp * jp <= max_r2)
							{
								FFTW_ELEM(Fctf, kp, ip, jp) = DIRECT_A3D_ELEM(Mctf, ((kp < 0) ? (kp + YSIZE(Mctf)): (kp)), \
								((ip < 0) ? (ip + YSIZE(Mctf)) : (ip)), jp);
								FFTW_ELEM(FstMulti, kp, ip, jp) = DIRECT_A3D_ELEM(Mctf, ((kp < 0) ? (kp + ZSIZE(Mctf)) : (kp + YSIZE(Mctf))), \
								((ip < 0) ? (ip + YSIZE(Mctf)) : (ip)), jp);
							}
							else
							{
								FFTW_ELEM(Fctf, kp, ip, jp) = 0.;
								FFTW_ELEM(FstMulti, kp, ip, jp) = 0.;
							}
						}
					}
				}
			}
			// if dimensions are neither cubical nor FFTW, stop
			else
			{
				REPORT_ERROR("3D CTF volume must be either cubical or adhere to FFTW format!");
			}
		}
		else
		{
			CTF ctf;
			if (do_ignore_optics)
			{
				ctf.read(DF, DF, p);
			}
			else
			{
				ctf.readByGroup(DF, &obsModel, p);
			}

			if (do_ewald)
			{
				ctf.scale = 1.0;
			}

			ctf.getFftwImage(Fctf, myBoxSize, myBoxSize, myPixelSize,
			                 ctf_phase_flipped, only_flip_phases,
			                 intact_ctf_first_peak, true);

			if (!do_ignore_optics)
			{
				obsModel.demodulatePhase(DF, p, F2D);
				obsModel.divideByMtf(DF, p, F2D);
			}

			// Ewald-sphere curvature correction
			if (do_ewald)
			{
				applyCTFPandCTFQ(F2D, ctf, transformer, F2DP, F2DQ, skip_mask);

				if (!skip_weighting)
				{
					// Also calculate W, store again in Fctf
					ctf.applyWeightEwaldSphereCurvature_noAniso(Fctf, myBoxSize, myBoxSize, myPixelSize, mask_diameter);
				}

				// Also calculate the radius of the Ewald sphere (in pixels)
				r_ewald_sphere = myBoxSize * myPixelSize / ctf.lambda;
			}
		}
	}

	// Subtract reference projection
	if (fn_sub != "")
	{
		// Explicitly zero hoisted Fsub (Projector::project assumes zeroed outside r_max!)
		Fsub.initZeros(F2D);
		projector.get2DFourierTransform(Fsub, A3D);

		// Apply CTF if necessary
		if (do_ctf)
		{
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fsub)
			{
				DIRECT_MULTIDIM_ELEM(Fsub, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
			}
		}

		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fsub)
		{
			DIRECT_MULTIDIM_ELEM(F2D, n) -= DIRECT_MULTIDIM_ELEM(Fsub, n);
		}
		// Back-project difference image
		backprojector.set2DFourierTransform(F2D, A3D, NULL, -1., true, 0, thread_safe);
	}
	else
	{
		if (do_reconstruct_ctf)
		{
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(F2D)
			{
				DIRECT_MULTIDIM_ELEM(F2D, n)  = DIRECT_MULTIDIM_ELEM(Fctf, n);
				if (do_reconstruct_ctf2)
					DIRECT_MULTIDIM_ELEM(F2D, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
				DIRECT_MULTIDIM_ELEM(Fctf, n) = 1.;
			}
		}
		else if (do_ewald)
		{
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(F2D)
			{
				DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
			}
		}
		// "Normal" reconstruction, multiply X by CTF, and W by CTF^2
		else if (do_ctf)
		{
			if (!ctf_premultiplied)
			{
				FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(F2D)
				{
					DIRECT_MULTIDIM_ELEM(F2D, n)  *= DIRECT_MULTIDIM_ELEM(Fctf, n);
				}
			}
			if (do_subtomo_correction && normalised_subtomo) // Subtomos have always to be reconstructed ctf_premultiplied
			{
				if (ctf3d_squared)
				{
					Image<RFLOAT> tt;
					FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(F2D)
					{
						DIRECT_MULTIDIM_ELEM(F2D, n)  *= DIRECT_MULTIDIM_ELEM(FstMulti, n);
						DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(FstMulti, n);
					}
				}
				else
				{
					Image<RFLOAT> tt;
					FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(F2D)
					{
						DIRECT_MULTIDIM_ELEM(F2D, n)  *= DIRECT_MULTIDIM_ELEM(FstMulti, n);
						DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n) * DIRECT_MULTIDIM_ELEM(FstMulti, n);
					}
				}
			}
			else if (data_dim == 2 || !ctf3d_squared)
			{
				FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf)
				{
					DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
				}
			}
		}

		// Do the following after squaring the CTFs!
		if (do_fom_weighting)
		{
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(F2D)
			{
				DIRECT_MULTIDIM_ELEM(F2D, n)  *= fom;
				DIRECT_MULTIDIM_ELEM(Fctf, n) *= fom;
			}
		}

		if (read_weights)
		{
			std::string name, fullName;

			DF.getValue(EMDL_IMAGE_NAME, fullName, 0);
			name = fullName.substr(fullName.find("@")+1);

			if (image_path != "")
			{
				name = image_path + "/" + name.substr(name.find_last_of("/")+1);
			}

			std::string wghName = name;
			wghName = wghName.substr(0, wghName.find_last_of('.')) + "_weight.mrc";

			Image<RFLOAT> wgh;
			if (thread_safe)
			{
				#pragma omp critical(recon_img_read)
				{
					wgh.read(wghName);
				}
			}
			else
			{
				wgh.read(wghName);
			}

			if (   Fctf.ndim != wgh().ndim
			    || Fctf.zdim != wgh().zdim
			    || Fctf.ydim != wgh().ydim
			    || Fctf.xdim != wgh().xdim)
			{
				REPORT_ERROR(wghName + " and " + name + " are of unequal size.\n");
			}

			for (long int n = 0; n < Fctf.ndim; n++)
			for (long int z = 0; z < Fctf.zdim; z++)
			for (long int y = 0; y < Fctf.ydim; y++)
			for (long int x = 0; x < Fctf.xdim; x++)
			{
				DIRECT_NZYX_ELEM(Fctf, n, z, y, x) *= DIRECT_NZYX_ELEM(wgh(), n, z, y, x);
			}
		}

		DIRECT_A2D_ELEM(F2D, 0, 0) = 0.0;

		if (do_ewald)
		{
			Matrix2D<RFLOAT> magMat;

			if (!do_ignore_optics && obsModel.hasMagMatrices)
			{
				magMat = obsModel.getMagMatrix(opticsGroup);
			}
			else
			{
				magMat = Matrix2D<RFLOAT>(2,2);
				magMat.initIdentity();
			}

			backprojector.set2DFourierTransform(F2DP, A3D, &Fctf, r_ewald_sphere, true, &magMat, thread_safe);
			backprojector.set2DFourierTransform(F2DQ, A3D, &Fctf, r_ewald_sphere, false, &magMat, thread_safe);
		}
		else
		{
			backprojector.set2DFourierTransform(F2D, A3D, &Fctf, -1., true, 0, thread_safe);
		}
	}


}

void Reconstructor::reconstruct()
{
	bool do_map = false;
	bool do_use_fsc = false;
	MultidimArray<RFLOAT> fsc, dummy;
	Image<RFLOAT> vol;
	fsc.resize(output_boxsize/2+1);

	if (fn_fsc != "")
	{
		do_map = true;
		do_use_fsc =true;
		MetaDataTable MDfsc;
		MDfsc.read(fn_fsc);
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDfsc)
		{
			int idx;
			RFLOAT val;
			MDfsc.getValue(EMDL_SPECTRAL_IDX, idx);
			MDfsc.getValue(EMDL_MLMODEL_FSC_HALVES_REF, val);
			fsc(idx) = val;
		}
	}

	if (verb > 0)
		std::cout << " + Starting the reconstruction ..." << std::endl;

	backprojector.symmetrise(nr_helical_asu, helical_twist, helical_rise/angpix, nr_threads,
	                         do_gpu, recon_gpu_id, min_free_gpu_bytes);

	if (do_reconstruct_ctf)
	{

		vol().initZeros(ctf_dim, ctf_dim, ctf_dim);
		vol().setXmippOrigin();

		FOR_ALL_ELEMENTS_IN_ARRAY3D(vol())
		{
			int jp = j;
			int ip = i;
			int kp = k;

			// for negative j's: use inverse
			if (j < 0)
			{
				jp = -j;
				ip = -i;
				kp = -k;
			}

			if (jp >= STARTINGX(backprojector.data) && jp <= FINISHINGX(backprojector.data) &&
					ip >= STARTINGY(backprojector.data) && ip <= FINISHINGY(backprojector.data) &&
					kp >= STARTINGZ(backprojector.data) && kp <= FINISHINGZ(backprojector.data))
			{
				if (A3D_ELEM(backprojector.weight, kp, ip, jp) > 0.)
				{
					A3D_ELEM(vol(), k, i, j) = A3D_ELEM(backprojector.data, kp, ip, jp) / A3D_ELEM(backprojector.weight, kp, ip, jp);
					if (do_reconstruct_ctf2)
						A3D_ELEM(vol(), k, i, j) = sqrt(A3D_ELEM(vol(), k, i, j));
				}
			}
		}
	}
	else
	{

		if (do_debug)
		{
			Image<RFLOAT> It;
			FileName fn_tmp = fn_out.withoutExtension();
			It().resize(backprojector.data);
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(It())
			{
				DIRECT_MULTIDIM_ELEM(It(), n) = (DIRECT_MULTIDIM_ELEM(backprojector.data, n)).real;
			}
			It.write(fn_tmp+"_data_real.mrc");
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(It())
			{
				DIRECT_MULTIDIM_ELEM(It(), n) = (DIRECT_MULTIDIM_ELEM(backprojector.data, n)).imag;
			}
			It.write(fn_tmp+"_data_imag.mrc");
			It()=backprojector.weight;
			It.write(fn_tmp+"_weight.mrc");
		}

		MultidimArray<RFLOAT> tau2;
		if (do_use_fsc) backprojector.updateSSNRarrays(1., tau2, dummy, dummy, dummy, fsc, do_use_fsc, true);

		if (do_external_reconstruct)
		{
			FileName fn_root = fn_out.withoutExtension();
			backprojector.externalReconstruct(vol(),
					fn_root,
					tau2, dummy, dummy, dummy, false, 1., 1);
		}
		else
		{
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
			FourierTransformer::setFftwPlanThreads(nr_threads);
#endif
			backprojector.reconstruct(vol(), iter, do_map, tau2,
			                          1., 1., -1, false, NULL,
			                          do_gpu, recon_gpu_id, min_free_gpu_bytes);
		}
	}


	vol.setSamplingRateInHeader(angpix);
	vol.write(fn_out);
	if (verb > 0)
		std::cout << " + Done! Written output map in: "<<fn_out<<std::endl;


}

void Reconstructor::applyCTFPandCTFQ(MultidimArray<Complex> &Fin, CTF &ctf, FourierTransformer &transformer,
		MultidimArray<Complex> &outP, MultidimArray<Complex> &outQ, bool skip_mask)
{
	// Explicitly zero hoisted outP / outQ (only sector elements are written)
	outP.initZeros(Fin);
	outQ.initZeros(Fin);
	float angle_step = 180./nr_sectors;
	for (float angle = 0.; angle < 180.;  angle +=angle_step)
	{
		MultidimArray<Complex> CTFP(Fin), Fapp(Fin);
		MultidimArray<RFLOAT> Iapp(YSIZE(Fin), YSIZE(Fin));
		// Two passes: one for CTFP, one for CTFQ
		for (int ipass = 0; ipass < 2; ipass++)
		{
			bool is_my_positive = (ipass == 1) ? is_reverse : !is_reverse;

			// Get CTFP and multiply the Fapp with it
			ctf.getCTFPImage(CTFP, YSIZE(Fin), YSIZE(Fin), angpix, is_my_positive, angle);

			Fapp = Fin * CTFP; // element-wise complex multiplication!

			if (!skip_mask)
			{
				// inverse transform and mask out the particle....
				CenterFFTbySign(Fapp);
				transformer.inverseFourierTransform(Fapp, Iapp);

				softMaskOutsideMap(Iapp, ROUND(mask_diameter/(angpix*2.)), (RFLOAT)width_mask_edge);

				// Back into Fourier-space
				transformer.FourierTransform(Iapp, Fapp, false); // false means: leave Fapp in the transformer
				CenterFFTbySign(Fapp);
			}

			// First time round: resize the output arrays
			if (ipass == 0 && fabs(angle) < XMIPP_EQUAL_ACCURACY)
			{
				outP.resize(Fapp);
				outQ.resize(Fapp);
			}

			// Now set back the right parts into outP (first pass) or outQ (second pass)
			float anglemin = angle + 90. - (0.5*angle_step);
			float anglemax = angle + 90. + (0.5*angle_step);

			// angles larger than 180
			bool is_angle_reverse = false;
			if (anglemin >= 180.)
			{
				anglemin -= 180.;
				anglemax -= 180.;
				is_angle_reverse = true;
			}
			MultidimArray<Complex> *myCTFPorQ, *myCTFPorQb;
			if (is_angle_reverse)
			{
				myCTFPorQ  = (ipass == 0) ? &outQ : &outP;
				myCTFPorQb = (ipass == 0) ? &outP : &outQ;
			}
			else
			{
				myCTFPorQ  = (ipass == 0) ? &outP : &outQ;
				myCTFPorQb = (ipass == 0) ? &outQ : &outP;
			}

			// Deal with sectors with the Y-axis in the middle of the sector...
			bool do_wrap_max = false;
			if (anglemin < 180. && anglemax > 180.)
			{
				anglemax -= 180.;
				do_wrap_max = true;
			}

			// use radians instead of degrees
			anglemin = DEG2RAD(anglemin);
			anglemax = DEG2RAD(anglemax);
			FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM2D(CTFP)
			{
				RFLOAT x = (RFLOAT)jp;
				RFLOAT y = (RFLOAT)ip;
				RFLOAT myangle = (x*x+y*y > 0) ? acos(y/sqrt(x*x+y*y)) : 0; // dot-product with Y-axis: (0,1)
				// Only take the relevant sector now...
				if (do_wrap_max)
				{
					if (myangle >= anglemin)
						DIRECT_A2D_ELEM(*myCTFPorQ, i, j) = DIRECT_A2D_ELEM(Fapp, i, j);
					else if (myangle < anglemax)
						DIRECT_A2D_ELEM(*myCTFPorQb, i, j) = DIRECT_A2D_ELEM(Fapp, i, j);
				}
				else
				{
					if (myangle >= anglemin && myangle < anglemax)
						DIRECT_A2D_ELEM(*myCTFPorQ, i, j) = DIRECT_A2D_ELEM(Fapp, i, j);
				}
			}
		}
	}
}
