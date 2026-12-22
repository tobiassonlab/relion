#include "subtomo.h"
#include <src/jaz/tomography/dynamo/catalogue.h>
#include <src/jaz/tomography/projection/projection.h>
#include <src/jaz/tomography/projection/Fourier_backprojection.h>
#include <src/jaz/tomography/reconstruction.h>
#include <src/jaz/tomography/tomogram_set.h>
#include <src/jaz/tomography/tomo_ctf_helper.h>
#include <src/jaz/tomography/projection/point_insertion.h>
#include <src/jaz/image/centering.h>
#include <src/jaz/image/padding.h>
#include <src/jaz/image/power_spectrum.h>
#include <src/jaz/tomography/tomo_ctf_helper.h>
#include <src/jaz/tomography/tomogram.h>
#include <src/jaz/tomography/particle_set.h>
#include <src/jaz/optics/damage.h>
#include <src/jaz/optics/aberrations_cache.h>
#include <src/time.h>
#include <src/jaz/util/zio.h>
#include <src/jaz/util/log.h>
#include <src/jaz/tomography/tomo_neon_opt.h>
#include <src/jaz/tomography/tomo_mpi_balance.h>
#ifdef _CUDA_ENABLED
#include <src/jaz/cuda/tomo_gpu_common.h>
#include <src/jaz/cuda/tomo_subtomo_gpu.h>
#endif
#include <src/fftw.h>
#include <src/jaz/math/Euler_angles_relion.h>
#include <mpi.h>
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <sstream>
#include <thread>

using namespace gravis;

namespace
{
// STA Extract optimization toggle:
//   0 = stock behavior (also forced under RELION_STOCK_PARITY=1)
//   1 = optimized GPU/CPU/MPI pipeline (default)
//   2 = live self-check comparing fast paths vs stock reference
inline int subtomoOptMode()
{
	static const int mode = relion_tomo::parseToggleEnv("RELION_TOMO_SUBTOMO_OPT", 1);
	return mode;
}
} // anonymous namespace


SubtomoProgram::SubtomoProgram()
: do_not_write_any(false),
  run_from_MPI(false),
  do_gpu(false),
  gpu_ids(""),
  mpi_rank(0),
  mpi_size(1)
{

}

void SubtomoProgram::readBasicParameters(IOParser& parser)
{
	optimisationSet.read(
		parser,
		true,           // optimisation set
		true,   true,   // particles
		true,   true,   // tomograms
		true,   false,  // trajectories
		false,  false,  // manifolds
		false,  false); // reference

	int gen_section = parser.addSection("Reconstruction options");



    boxSize = textToInteger(parser.getOption("--b", "Binned projection box size", "-1"));
	cropSize = textToInteger(parser.getOption("--crop", "Output box size", "-1"));
	binning = textToDouble(parser.getOption("--bin", "Binning factor", "1"));
    boxSizeAngst = textToDouble(parser.getOption("--box_size_A", "OR: Final (cropped) box size (in Angstrom)", "-1"));
    precropSizeAngst = textToDouble(parser.getOption("--precrop_size_A", "OR: Pre-cropped box size for extraction from tilt series (in Angstrom)", "-1"));
    binnedSizePixel  = textToInteger(parser.getOption("--binned_size_pix", "OR: Binned box size (in pixels)", "-1"));

    do_stack2d = parser.checkOption("--stack2d", "Write out 2D stacks of cropped images for each particle, instead of pseudo-subtomograms");
	write_multiplicity = parser.checkOption("--multi", "Write out multiplicity volumes");
	SNR = textToDouble(parser.getOption("--SNR", "Assumed signal-to-noise ratio (negative means use a heuristic)", "-1"));
    min_frames = textToInteger(parser.getOption("--min_frames", "Minimum number of lowest-dose tilt series frames that needs to be inside the box", "1"));
    maxDose = textToDouble(parser.getOption("--max_dose", "Maximum dose (in e/A^2) of tilt series frames to be included (negative means use all frames)", "-1"));

	do_cone_weight = parser.checkOption("--cone_weight", "Weight down a double cone along Z");
	const double alpha = 0.5 * textToDouble(parser.getOption("--cone_angle", "Opening angle of the cone in degrees", "10"));
	cone_slope = sin(DEG2RAD(alpha));
	cone_sig0 = textToDouble(parser.getOption("--cone_sig0", "Cone width at Z = 0", "2"));

	do_circle_crop = !parser.checkOption("--no_circle_crop", "Do not crop 2D images to a circle");
	do_circle_precrop = parser.checkOption("--circle_precrop", "Crop 2D images to the large circle (--b) prior to CTF modulation");
	do_narrow_circle_crop = true;
	do_gridding_precorrection = parser.checkOption("--grid_precorr", "Perform gridding pre-correction on 2D images");

	taper = textToDouble(parser.getOption("--taper", "Taper against the sphere by this number of pixels", "5"));
	env_sigma = textToDouble(parser.getOption("--env", "Sigma of a Gaussian envelope applied before cropping", "-1"));

	do_whiten = parser.checkOption("--whiten", "Whiten the noise by flattening the power spectrum");
	do_center = !parser.checkOption("--no_center", "Do not subtract the mean from the voxel values");

	flip_value = !parser.checkOption("--no_ic", "Do not invert contrast (keep particles dark)");
    do_ctf = !parser.checkOption("--no_ctf", "Do not apply CTFs");
	write_combined = !parser.checkOption("--no_comb", "Do not write the concatenated CTF-multiplicity image");
	write_ctf = parser.checkOption("--ctf", "Write 3D CTFs");
	write_divided = parser.checkOption("--div", "Write CTF-corrected subtomograms");
	write_normalised = parser.checkOption("--nrm", "Write multiplicity-normalised subtomograms");

    apply_offsets = !parser.checkOption("--dont_apply_offsets", "By default, rlnOriginX/Y/ZAngst are combined with rlnCoordinateX/Y/Z to construct the particles in their refined translations. Use this argument to skip that.");
    apply_orientations = parser.checkOption("--apply_orientations", "rlnAngle<Rot/Tilt/Psi> are combined with rlnTomoSubtomogram<Rot/Tilt/Psi> to construct the particles in their refined orientations. This will also apply translations!");
    if (apply_orientations) apply_offsets = true;

	only_do_unfinished = parser.checkOption("--only_do_unfinished", "Only process undone subtomograms");

	write_float16  = parser.checkOption("--float16", "Write in half-precision 16 bit floating point numbers (MRC mode 12), instead of 32 bit (MRC mode 0).");


	diag = parser.checkOption("--diag", "Write out diagnostic information");

	num_threads = textToInteger(parser.getOption("--j", "Number of OMP threads", "6"));

	do_gpu = parser.checkOption("--gpu", "Use available GPU resources for 2D stack and 3D pseudo-subtomogram extraction (optional device ids: \"\", \"0\", \"0:1\")");
	gpu_ids = parser.getOption("--gpu", "Device ids for GPU acceleration (e.g. \"\", \"0\", \"0:1\")", "");
	if (gpu_ids == "default" || gpu_ids.rfind("--", 0) == 0)
	{
		gpu_ids.clear();
	}

	freqCutoffFract = textToDouble(parser.getOption("--cutoff_fract", "Ignore shells for which the dose weight falls below this value", "0.01"));

	outDir = parser.getOption("--o", "Output filename pattern");

	run_from_GUI = is_under_pipeline_control();

    do_real_subtomo = parser.checkOption("--real_subtomo", "Extract true subtomograms and write those out as 3D volumes, together with their 3D CTFs and 2D projections along Z");

}

void SubtomoProgram::readParameters(int argc, char *argv[])
{
	IOParser parser;

	parser.setCommandLine(argc, argv);

	readBasicParameters(parser);

	do_sum_all = parser.checkOption("--sum", "Sum up all subtomograms (for debugging)");
	do_not_write_any = parser.checkOption("--no_writing", "Do not write out any files, only a sum");

	Log::readParams(parser);

	if (parser.checkForErrors())
	{
		REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
	}

	if (do_gridding_precorrection)
	{
		do_narrow_circle_crop = true;
	}

	outDir = ZIO::prepareTomoOutputDirectory(outDir, argc, argv);
}


void SubtomoProgram::setBoxsizes(TomogramSet &tomogramSet, bool verb)
{
    if (boxSizeAngst > 0.)
    {
        double angpix = tomogramSet.getTiltSeriesPixelSize(0);
        binning =  boxSizeAngst / (binnedSizePixel * angpix);
        cropSize = binnedSizePixel;

        if (precropSizeAngst < 0.)
        {
            boxSize = cropSize;
        }
        else
        {
            boxSize = precropSizeAngst / (binning * angpix);
            if (boxSize%2 != 0) boxSize++;
        }
        if (verb) Log::print("Setting boxSize= " + ZIO::itoa(boxSize)+" cropSize= " +  ZIO::itoa(cropSize) + " binning= " +  ZIO::itoa(binning));
    }

    if (cropSize < 0) cropSize = boxSize;

    relionInitCpuThreading(num_threads);

}

void SubtomoProgram::run()
{
	TomogramSet tomogramSet(optimisationSet.tomograms, true);

	ParticleSet particleSet(optimisationSet.particles, optimisationSet.trajectories, true, &tomogramSet);
	std::vector<std::vector<ParticleIndex> > particles = particleSet.splitByTomogram(tomogramSet, true);

    setBoxsizes(tomogramSet);

	const long int s2D = boxSize;

	const long int s3D = cropSize;
	const long int sh3D = s3D / 2 + 1;

	const long int s02D = (int)(binning * s2D + 0.5);

	const double relative_box_scale = cropSize / (double) boxSize;
	const double binned_pixel_size = binning * particleSet.getTiltSeriesPixelSize(0);

    initialise(particleSet, particles, tomogramSet);

    BufferedImage<float> sum_data, sum_weights;

    if (do_stack2d) do_sum_all = false;

	if (do_sum_all)
	{
		sum_data.resize(s3D,s3D,s3D);
		sum_data.fill(0.0);

		sum_weights.resize(sh3D,s3D,s3D);
		sum_weights.fill(0.0);
	}

	AberrationsCache aberrationsCache(particleSet.optTable, s2D, binned_pixel_size);


	std::vector<int> tomoIndices = ParticleSet::enumerate(particles);

	processTomograms(
		tomoIndices,
		tomogramSet,
		particleSet,
		particles,
		aberrationsCache,
		s02D,
		s2D,
		s3D,
		relative_box_scale,
		1,
		sum_data,
		sum_weights);


	if (do_sum_all)
	{
		const double pixel_size = binning * tomogramSet.getTiltSeriesPixelSize(0);

		sum_data.write(outDir + "sum_data.mrc", pixel_size);
		Centering::fftwHalfToHumanFull(sum_weights).write(outDir + "sum_weight.mrc", pixel_size);

		BufferedImage<float> dataImgDivRS(s3D,s3D,s3D);
		dataImgDivRS.fill(0.0);

		if (SNR > 0.0)
		{
			Reconstruction::ctfCorrect3D_Wiener(
				sum_data, sum_weights, dataImgDivRS,
				1.0 / SNR, num_threads);
		}
		else
		{
			Reconstruction::ctfCorrect3D_heuristic(
				sum_data, sum_weights, dataImgDivRS,
				0.001, num_threads);
		}

		dataImgDivRS.write(outDir + "sum_div.mrc", pixel_size);
	}
}

void SubtomoProgram::initialise(
		ParticleSet& particleSet,
		const std::vector<std::vector<ParticleIndex>>& particles,
		const TomogramSet& tomogramSet,
        bool verbose)
{
	const int tc = tomogramSet.size();

	int firstGoodTomo = 0;

	for (int t = 0; t < tc; t++)
	{
		if (particles[t].size() > 0)
		{
			firstGoodTomo = t;
			break;
		}
	}

	const std::string firstName = particleSet.getName(particles[firstGoodTomo][0]);

	directoriesPerTomogram = firstName.find_first_of('/') == std::string::npos;

    if (verbose)
    {
        if (directoriesPerTomogram)
        {
            Log::print("No slashes found in first particle name: creating subdirectories for each tomogram");
        }
        else
        {
            Log::print("Slash found in first particle name: not creating subdirectories for each tomogram");
        }
        if (do_real_subtomo)
        {
            Log::print("Extracting true subtomogram volumes for relion-3-style averaging in 3D; will also write out projections along Z for 2D classification");
        }
    }

	for (int t = 0; t < tc; t++)
	{
		if (particles[t].size() > 0)
		{
			ZIO::ensureParentDir(getOutputFilename(
				particles[t][0], t, particleSet, tomogramSet));
		}
	}

    if (verbose) writeParticleSet(particleSet, particles, tomogramSet);
}

std::string SubtomoProgram::getOutputFilename(
		ParticleIndex p,
		int tomogramIndex,
		const ParticleSet& particleSet,
		const TomogramSet& tomogramSet)
{
	if (directoriesPerTomogram)
	{
		return outDir + "Subtomograms/"
				+ tomogramSet.getTomogramName(tomogramIndex) + "/"
				+ particleSet.getName(p);
	}
	else
	{
		return outDir + "Subtomograms/" + particleSet.getName(p);
	}
}

void SubtomoProgram::writeParticleSet(
		const ParticleSet& particleSet,
		const std::vector<std::vector<ParticleIndex>>& particles,
		const TomogramSet& tomogramSet)
{
	const int tc = particles.size();

	ParticleSet copy2d, copy = particleSet;
	copy.clearParticles();
    copy.is_stack2d = do_stack2d;

    if (do_real_subtomo)
    {
        copy2d = particleSet;
        copy2d.clearParticles();
        copy2d.is_stack2d = false;
    }

	int particles_removed = 0;

    RFLOAT real_subtomo_binning = 0.;
    int cropSize_tomogram = 0;
    bool is_first = true;

    const int opt_mode = subtomoOptMode();
    int non_empty_tc = 0;
    int single_non_empty_t = -1;
    for (int t = 0; t < tc; t++)
    {
        if (!particles[t].empty())
        {
            non_empty_tc++;
            single_non_empty_t = t;
        }
    }

    if (opt_mode >= 1 && num_threads > 1 && non_empty_tc > 0)
    {
        // Validate real_subtomo binning sequentially first for exact error parity
        if (do_real_subtomo)
        {
            for (int t = 0; t < tc; t++)
            {
                if (particles[t].empty()) continue;
                RFLOAT tomogram_binning;
                tomogramSet.globalTable.getValue(EMDL_TOMO_TOMOGRAM_BINNING, tomogram_binning, t);
                if (is_first)
                {
                    real_subtomo_binning = tomogram_binning;
                    is_first = false;
                }
                else if (fabs(real_subtomo_binning - tomogram_binning) > 0.01)
                {
                    REPORT_ERROR("ERROR: not all tomograms have the same binning; can't do real subtomos");
                }
                cropSize_tomogram = ROUND(cropSize * binning / tomogram_binning);
                if (cropSize_tomogram % 2 != 0)
                {
                    if ((cropSize * binning / tomogram_binning) - cropSize_tomogram >= 0.) cropSize_tomogram++;
                    else cropSize_tomogram--;
                }
            }
        }

        struct PartVisEntry
        {
            int p = 0;
            ParticleIndex part_id;
            std::vector<int> isVisibleInt;
            d3Vector pos;
            d3Vector ang;
            double defocusU = 0.0;
            double defocusV = 0.0;
            double defocusAngle = 0.0;
        };

        struct TomoVisResult
        {
            d3Vector centre;
            std::string outProj;
            std::vector<PartVisEntry> kept;
            int removed = 0;
        };

        std::vector<TomoVisResult> tomo_results(tc);
        std::mutex err_mu;
        std::exception_ptr first_err = nullptr;

        if (non_empty_tc > 1)
        {
            const int vis_threads = std::min(num_threads, non_empty_tc);
            #pragma omp parallel for num_threads(vis_threads) schedule(dynamic, 1)
            for (int t = 0; t < tc; t++)
            {
                const int pc = static_cast<int>(particles[t].size());
                if (pc == 0) continue;

                try
                {
                    Tomogram tomogram = tomogramSet.loadTomogram(t, false);
                    TomoVisResult& res = tomo_results[t];
                    res.centre = tomogram.centre;
                    res.kept.reserve(pc);

                    int least_tilt_frame = 0;
                    if (do_real_subtomo)
                    {
                        res.outProj = outDir + "Subtomograms/" + tomogram.name + "/proj2d.mrcs";
                        std::vector<bool> dummy;
                        least_tilt_frame = tomogramSet.getImageIndexWithSmallestVisibleTiltAngle(t, dummy);
                    }

                    std::vector<bool> isVisible;
                    for (int p = 0; p < pc; p++)
                    {
                        const ParticleIndex part_id = particles[t][p];
                        const std::vector<d3Vector> traj = particleSet.getTrajectoryInPixels(
                                part_id, tomogram.frameCount, tomogram.centre, tomogram.optics.pixelSize, !apply_offsets);

                        if (tomogram.getVisibilityMinFramesMaxDose(
                                traj, binning * cropSize / 2.0, maxDose, min_frames, isVisible))
                        {
                            PartVisEntry entry;
                            entry.p = p;
                            entry.part_id = part_id;
                            if (do_stack2d)
                            {
                                entry.isVisibleInt.assign(isVisible.size(), 0);
                                for (int f = 0; f < tomogram.frameCount; f++)
                                    if (isVisible[f]) entry.isVisibleInt[f] = 1;
                            }
                            if (apply_offsets || do_real_subtomo)
                            {
                                entry.pos = particleSet.getPosition(part_id, tomogram.centre, apply_offsets);
                            }
                            if (apply_orientations)
                            {
                                d3Matrix A = particleSet.getMatrix3x3(part_id);
                                entry.ang = Euler::matrixToAngles(A);
                            }
                            if (do_real_subtomo)
                            {
                                CTF ctf = tomogram.getCtf(least_tilt_frame, entry.pos);
                                entry.defocusU = ctf.DeltafU;
                                entry.defocusV = ctf.DeltafV;
                                entry.defocusAngle = ctf.azimuthal_angle;
                            }
                            res.kept.push_back(std::move(entry));
                        }
                        else
                        {
                            res.removed++;
                        }
                    }
                }
                catch (...)
                {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
            }
            if (first_err) std::rethrow_exception(first_err);
        }
        else
        {
            const int t = single_non_empty_t;
            const int pc = static_cast<int>(particles[t].size());
            Tomogram tomogram = tomogramSet.loadTomogram(t, false);
            TomoVisResult& res = tomo_results[t];
            res.centre = tomogram.centre;

            int least_tilt_frame = 0;
            if (do_real_subtomo)
            {
                res.outProj = outDir + "Subtomograms/" + tomogram.name + "/proj2d.mrcs";
                std::vector<bool> dummy;
                least_tilt_frame = tomogramSet.getImageIndexWithSmallestVisibleTiltAngle(t, dummy);
            }

            std::vector<char> keep_flag(pc, 0);
            std::vector<PartVisEntry> entries(pc);

            #pragma omp parallel for num_threads(num_threads) schedule(static) if(pc > 64)
            for (int p = 0; p < pc; p++)
            {
                const ParticleIndex part_id = particles[t][p];
                const std::vector<d3Vector> traj = particleSet.getTrajectoryInPixels(
                        part_id, tomogram.frameCount, tomogram.centre, tomogram.optics.pixelSize, !apply_offsets);

                std::vector<bool> isVisible;
                if (tomogram.getVisibilityMinFramesMaxDose(
                        traj, binning * cropSize / 2.0, maxDose, min_frames, isVisible))
                {
                    PartVisEntry& entry = entries[p];
                    entry.p = p;
                    entry.part_id = part_id;
                    if (do_stack2d)
                    {
                        entry.isVisibleInt.assign(isVisible.size(), 0);
                        for (int f = 0; f < tomogram.frameCount; f++)
                            if (isVisible[f]) entry.isVisibleInt[f] = 1;
                    }
                    if (apply_offsets || do_real_subtomo)
                    {
                        entry.pos = particleSet.getPosition(part_id, tomogram.centre, apply_offsets);
                    }
                    if (apply_orientations)
                    {
                        d3Matrix A = particleSet.getMatrix3x3(part_id);
                        entry.ang = Euler::matrixToAngles(A);
                    }
                    if (do_real_subtomo)
                    {
                        CTF ctf = tomogram.getCtf(least_tilt_frame, entry.pos);
                        entry.defocusU = ctf.DeltafU;
                        entry.defocusV = ctf.DeltafV;
                        entry.defocusAngle = ctf.azimuthal_angle;
                    }
                    keep_flag[p] = 1;
                }
            }

            res.kept.reserve(pc);
            for (int p = 0; p < pc; p++)
            {
                if (keep_flag[p]) res.kept.push_back(std::move(entries[p]));
                else res.removed++;
            }
        }

        // Materialize output STAR tables sequentially in exact deterministic (t, p) order
        for (int t = 0; t < tc; t++)
        {
            const TomoVisResult& res = tomo_results[t];
            particles_removed += res.removed;
            for (size_t k = 0; k < res.kept.size(); k++)
            {
                const PartVisEntry& entry = res.kept[k];
                const ParticleIndex part_id = entry.part_id;
                const ParticleIndex new_id = copy.addParticle(particleSet, part_id);

                if (do_stack2d)
                {
                    copy.partTable.setValue(EMDL_TOMO_VISIBLE_FRAMES, entry.isVisibleInt);
                }

                const int opticsGroup = particleSet.getOpticsGroup(part_id);
                const double tiltSeriesPixelSize = particleSet.getTiltSeriesPixelSize(opticsGroup);

                const std::string filenameRoot = getOutputFilename(
                    part_id, t, particleSet, tomogramSet);

                std::string outCtf;
                std::string outData = (do_stack2d) ? filenameRoot + "_stack2d.mrcs" : filenameRoot + "_data.mrc";
                std::string outWeight = (do_stack2d) ? "" : filenameRoot + "_weights.mrc";
                copy.setImageFileNames(outData, outWeight, new_id);
                if (do_real_subtomo)
                {
                    outData = filenameRoot + "_subtomo.mrc";
                    outCtf = filenameRoot + "_ctf.mrc";
                    copy.setImageFileNames(outData, outCtf, new_id);
                }

                if (apply_offsets)
                {
                    copy.setParticleOffset(new_id, d3Vector(0, 0, 0));
                    copy.setParticleCoordDecenteredPixel(new_id, entry.pos, res.centre, tiltSeriesPixelSize);
                }

                if (apply_orientations)
                {
                    copy.partTable.setValue(EMDL_TOMO_SUBTOMOGRAM_ROT, RAD2DEG(entry.ang[0]), new_id.value);
                    copy.partTable.setValue(EMDL_TOMO_SUBTOMOGRAM_TILT, RAD2DEG(entry.ang[1]), new_id.value);
                    copy.partTable.setValue(EMDL_TOMO_SUBTOMOGRAM_PSI, RAD2DEG(entry.ang[2]), new_id.value);

                    copy.partTable.setValue(EMDL_ORIENT_ROT, 0.0, new_id.value);
                    copy.partTable.setValue(EMDL_ORIENT_TILT, 0.0, new_id.value);
                    copy.partTable.setValue(EMDL_ORIENT_PSI, 0.0, new_id.value);
                }

                if (do_real_subtomo)
                {
                    copy2d.partTable.addObject(copy.partTable.getObject(new_id.value));
                    std::string outData2d = integerToString(entry.p + 1) + "@" + res.outProj;
                    copy2d.partTable.setValue(EMDL_IMAGE_NAME, outData2d);

                    copy2d.partTable.setValue(EMDL_CTF_DEFOCUSU, entry.defocusU);
                    copy2d.partTable.setValue(EMDL_CTF_DEFOCUSV, entry.defocusV);
                    copy2d.partTable.setValue(EMDL_CTF_DEFOCUS_ANGLE, entry.defocusAngle);
                }
            }
        }
    }
    else
    {
        for (int t = 0; t < tc; t++)
        {
            const int pc = particles[t].size();

            if (pc == 0) continue;

            Tomogram tomogram = tomogramSet.loadTomogram(t, false);

            std::string outProj;
            if (do_real_subtomo)
            {
                RFLOAT tomogram_binning;
                tomogramSet.globalTable.getValue(EMDL_TOMO_TOMOGRAM_BINNING, tomogram_binning, t);
                if (is_first)
                {
                    real_subtomo_binning = tomogram_binning;
                    is_first = false;
                }
                else if (fabs(real_subtomo_binning - tomogram_binning) > 0.01)
                {
                    REPORT_ERROR("ERROR: not all tomograms have the same binning; can't do real subtomos");
                }
                cropSize_tomogram = ROUND(cropSize * binning / tomogram_binning);
                if (cropSize_tomogram%2 != 0)
                {
                    if ( (cropSize * binning / tomogram_binning) - cropSize_tomogram >= 0. ) cropSize_tomogram++;
                    else cropSize_tomogram--;
                }

                outProj = outDir + "Subtomograms/" + tomogram.name + "/proj2d.mrcs";

            }

            int least_tilt_frame;
            if (do_real_subtomo)
            {
                 std::vector<bool> dummy;
                 least_tilt_frame = tomogramSet.getImageIndexWithSmallestVisibleTiltAngle(t, dummy);
            }

            for (int p = 0; p < pc; p++)
            {
                const ParticleIndex part_id = particles[t][p];

                const std::vector<d3Vector> traj = particleSet.getTrajectoryInPixels(
                            part_id, tomogram.frameCount, tomogram.centre, tomogram.optics.pixelSize, !apply_offsets);

                std::vector<bool> isVisible;
                if (tomogram.getVisibilityMinFramesMaxDose(traj, binning * cropSize / 2.0, maxDose, min_frames, isVisible))
                {

                    // Get all the particle metadata
                    const ParticleIndex new_id = copy.addParticle(particleSet, part_id);

                    // Also set isVisible in the output particle STAR file
                    if (do_stack2d)
                    {
                        std::vector<int> isVisibleInt(isVisible.size(), 0);
                        for (int f = 0; f < tomogram.frameCount; f++)
                            if (isVisible[f]) isVisibleInt[f] = 1;

                        copy.partTable.setValue(EMDL_TOMO_VISIBLE_FRAMES, isVisibleInt);
                    }

                    const int opticsGroup = particleSet.getOpticsGroup(part_id);
                    const double tiltSeriesPixelSize = particleSet.getTiltSeriesPixelSize(opticsGroup);

                    const std::string filenameRoot = getOutputFilename(
                        part_id, t, particleSet, tomogramSet);

                    std::string outCtf;
                    std::string outData = (do_stack2d) ? filenameRoot + "_stack2d.mrcs" : filenameRoot + "_data.mrc";
                    std::string outWeight = (do_stack2d) ? "" : filenameRoot + "_weights.mrc";
                    copy.setImageFileNames(outData, outWeight, new_id);
                    if (do_real_subtomo)
                    {
                        outData = filenameRoot + "_subtomo.mrc";
                        outCtf = filenameRoot + "_ctf.mrc";
                        copy.setImageFileNames(outData, outCtf, new_id);
                    }

                    const d3Vector pos = particleSet.getPosition(part_id, tomogram.centre, apply_offsets);
                    if (apply_offsets)
                    {
                        copy.setParticleOffset(new_id, d3Vector(0,0,0));
                        copy.setParticleCoordDecenteredPixel(new_id, pos, tomogram.centre, tiltSeriesPixelSize);
                    }

                    if (apply_orientations)
                    {
                        d3Matrix A = particleSet.getMatrix3x3(part_id);
                        const gravis::d3Vector ang = Euler::matrixToAngles(A);

                        copy.partTable.setValue(EMDL_TOMO_SUBTOMOGRAM_ROT, RAD2DEG(ang[0]), new_id.value);
                        copy.partTable.setValue(EMDL_TOMO_SUBTOMOGRAM_TILT, RAD2DEG(ang[1]), new_id.value);
                        copy.partTable.setValue(EMDL_TOMO_SUBTOMOGRAM_PSI, RAD2DEG(ang[2]), new_id.value);

                        copy.partTable.setValue(EMDL_ORIENT_ROT, 0.0, new_id.value);
                        copy.partTable.setValue(EMDL_ORIENT_TILT, 0.0, new_id.value);
                        copy.partTable.setValue(EMDL_ORIENT_PSI, 0.0, new_id.value);
                    }

                    if (do_real_subtomo)
                    {
                        // Also make a particle star file for 2D classification
                        copy2d.partTable.addObject( copy.partTable.getObject(new_id.value) );
                        std::string outData2d = integerToString(p+1) + "@" + outProj;
                        copy2d.partTable.setValue(EMDL_IMAGE_NAME, outData2d);

                        // And get the defocus of the untilted image
                        CTF ctf = tomogram.getCtf(least_tilt_frame, pos);
                        copy2d.partTable.setValue(EMDL_CTF_DEFOCUSU, ctf.DeltafU);
                        copy2d.partTable.setValue(EMDL_CTF_DEFOCUSV, ctf.DeltafV);
                        copy2d.partTable.setValue(EMDL_CTF_DEFOCUS_ANGLE, ctf.azimuthal_angle);

                    }
                }
                else
                {
                    particles_removed++;
                }
            }
        }
    }

	if (particles_removed == 1)
	{
		Log::warn("One particle was removed because it was too close to the edge in all images.");
	}
	else if (particles_removed > 1)
	{
		Log::warn(ZIO::itoa(particles_removed)+" particles were removed because they were too close to the edge in all images.");
	}

	for (int og = 0; og < copy.numberOfOpticsGroups(); og++)
	{

        bool is_premultiplied = true; // default for pseudo-subtomo
        if (do_stack2d) is_premultiplied = do_ctf;
        if (do_real_subtomo) is_premultiplied = false;
        
		copy.optTable.setValue(EMDL_OPTIMISER_DATA_ARE_CTF_PREMULTIPLIED, is_premultiplied, og);
		int datadim = (do_stack2d) ? 2 : 3;
        copy.optTable.setValue(EMDL_IMAGE_DIMENSIONALITY, datadim, og);

        RFLOAT mybinning = (do_real_subtomo) ? real_subtomo_binning : binning;
		copy.optTable.setValue(EMDL_TOMO_SUBTOMOGRAM_BINNING, mybinning, og);
        const double ps_img = copy.optTable.getDouble(EMDL_TOMO_TILT_SERIES_PIXEL_SIZE, og);
        const double ps_out = mybinning * ps_img;
		copy.optTable.setValue(EMDL_IMAGE_PIXEL_SIZE, ps_out, og);
		int mysize = (do_real_subtomo) ? cropSize_tomogram : cropSize;
        copy.optTable.setValue(EMDL_IMAGE_SIZE, mysize, og);

	}

    if (copy.partTable.containsLabel(EMDL_IMAGE_COORD_X)) copy.partTable.deactivateLabel(EMDL_IMAGE_COORD_X);
    if (copy.partTable.containsLabel(EMDL_IMAGE_COORD_Y)) copy.partTable.deactivateLabel(EMDL_IMAGE_COORD_Y);
    if (copy.partTable.containsLabel(EMDL_IMAGE_COORD_Z)) copy.partTable.deactivateLabel(EMDL_IMAGE_COORD_Z);
    // remove CTF image name that could be there from old pseudo-subtomo jobs if we're writing 2D stacks
    if (do_stack2d && copy.partTable.containsLabel(EMDL_CTF_IMAGE))  copy.partTable.deactivateLabel(EMDL_CTF_IMAGE);

    copy.write(outDir + "particles.star");

    if (do_real_subtomo)
    {

        if (copy2d.partTable.containsLabel(EMDL_IMAGE_COORD_X)) copy2d.partTable.deactivateLabel(EMDL_IMAGE_COORD_X);
        if (copy2d.partTable.containsLabel(EMDL_IMAGE_COORD_Y)) copy2d.partTable.deactivateLabel(EMDL_IMAGE_COORD_Y);
        if (copy2d.partTable.containsLabel(EMDL_IMAGE_COORD_Z)) copy2d.partTable.deactivateLabel(EMDL_IMAGE_COORD_Z);
        if (copy2d.partTable.containsLabel(EMDL_CTF_IMAGE))  copy2d.partTable.deactivateLabel(EMDL_CTF_IMAGE);

        copy2d.optTable.clear();
        copy2d.optTable = copy.optTable;
        for (int og = 0; og < copy.numberOfOpticsGroups(); og++)
            copy2d.optTable.setValue(EMDL_IMAGE_DIMENSIONALITY, 2, og);

        copy2d.write(outDir + "particles_for_class2d.star");
    }


	if (copy.hasMotion && particles_removed > 0)
	{
		copy.writeTrajectories(outDir + "motion.star");
		optimisationSet.trajectories = outDir + "motion.star";
	}

	optimisationSet.particles = outDir + "particles.star";
	optimisationSet.write(outDir + "optimisation_set.star");
}

namespace
{
BufferedImage<float> extractRealSubtomogramsWithDose(
        ParticleIndex part_id, MultidimArray<RFLOAT> &recTomo,
        const Tomogram& tomogram, const ParticleSet &particleSet,
        RFLOAT tomogram_angpix, int cropSize_tomogram,
        bool apply_offsets, float sign,
        const BufferedImage<float> &doseWeights,
        BufferedImage<float> &ctfImage, BufferedImage<float> &projImage)
{
    // get decentered coordinates of the particle (in tilt series pixels)
    d3Vector pos = particleSet.getPosition(part_id, tomogram.centre, apply_offsets);
    // convert from tilt series pixel to tomogram pixel
    d3Vector tomopos = pos * (tomogram.optics.pixelSize / tomogram_angpix);

    MultidimArray<RFLOAT> subtom(cropSize_tomogram, cropSize_tomogram, cropSize_tomogram);
    subtom.setXmippOrigin();
    // Only extract central sphere with diameter cropSize_tomogram!
    RFLOAT edge_width = 2.;
    long int r2_max_smaller = ROUND((cropSize_tomogram - 2*edge_width) * (cropSize_tomogram - 2*edge_width) / 4.);
    long int r2_max = ROUND(cropSize_tomogram * cropSize_tomogram / 4.);
    RFLOAT sum= 0., sum2 = 0., nn= 0.;
    for (long int k= FIRST_XMIPP_INDEX(cropSize_tomogram); k<= LAST_XMIPP_INDEX(cropSize_tomogram); k++)
        for (long int i= FIRST_XMIPP_INDEX(cropSize_tomogram); i<= LAST_XMIPP_INDEX(cropSize_tomogram); i++)
            for (long int j= FIRST_XMIPP_INDEX(cropSize_tomogram); j<= LAST_XMIPP_INDEX(cropSize_tomogram); j++)
            {
                int kp = k + tomopos.z;
                int ip = i + tomopos.y;
                int jp = j + tomopos.x;
                long int r2 = k*k + i*i + j*j;
                if (r2 <= r2_max &&
                        jp > 0  && jp < XSIZE(recTomo)  &&
                        ip > 0  && ip < YSIZE(recTomo)  &&
                        kp > 0  && kp < ZSIZE(recTomo))
                {
                    A3D_ELEM(subtom, k, i, j) = sign * DIRECT_A3D_ELEM(recTomo, kp, ip, jp);
                    if (r2 >= r2_max_smaller)
                    {
                        sum += A3D_ELEM(subtom, k, i, j);
                        sum2 += A3D_ELEM(subtom, k, i, j) * A3D_ELEM(subtom, k, i, j);
                        nn += 1.;
                    }
                }
                else
                    A3D_ELEM(subtom, k, i, j) = 0.;
            }

    // Calculate the background mean in a shell of edge_width around the particle
    RFLOAT bg_mean = sum / nn;
    RFLOAT stddev = sqrt( (sum2 / nn - bg_mean * bg_mean));
    if (stddev < 0.00000001)
        REPORT_ERROR("ERROR: all-zero subtomogram should not happen here!");

    // Apply background subtraction and a slightly softer edge
    for (long int k= FIRST_XMIPP_INDEX(cropSize_tomogram); k<= LAST_XMIPP_INDEX(cropSize_tomogram); k++)
        for (long int i= FIRST_XMIPP_INDEX(cropSize_tomogram); i<= LAST_XMIPP_INDEX(cropSize_tomogram); i++)
            for (long int j= FIRST_XMIPP_INDEX(cropSize_tomogram); j<= LAST_XMIPP_INDEX(cropSize_tomogram); j++)
            {
                int kp = k + tomopos.z;
                int ip = i + tomopos.y;
                int jp = j + tomopos.x;
                long int r2 = k*k + i*i + j*j;
                if (r2 <= r2_max &&
                        jp > 0  && jp < XSIZE(recTomo)  &&
                        ip > 0  && ip < YSIZE(recTomo)  &&
                        kp > 0  && kp < ZSIZE(recTomo))
                {
                    A3D_ELEM(subtom, k, i, j) -= bg_mean;
                    // Also apply a slightly softer edge
                    if (r2 >= r2_max_smaller)
                    {
                        RFLOAT frac = (cropSize_tomogram/2. - sqrt(r2))/edge_width;
                        A3D_ELEM(subtom, k, i, j) *= frac;
                    }
                }
            }

    // Make 2D projection along Z-axis
    BufferedImage<float> resultImg;
    resultImg.resize(cropSize_tomogram, cropSize_tomogram, cropSize_tomogram);
    projImage.resize(cropSize_tomogram, cropSize_tomogram);
    projImage.fill(0.f);
    ctfImage.resize(cropSize_tomogram / 2 + 1, cropSize_tomogram, cropSize_tomogram);
    FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY3D(subtom)
    {
        projImage(j, i) += DIRECT_A3D_ELEM(subtom, k, i, j);
        resultImg(j, i, k) = DIRECT_A3D_ELEM(subtom, k, i, j);
    }

    // Normalise the projected image to zero-mean and unity-stddev
    RFLOAT psum = 0., psum2 = 0., pn = 0.;
    FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(projImage)
    {
        psum  += projImage(j, i);
        psum2 += projImage(j, i) * projImage(j, i);
        pn   += 1.;
    }
    psum /= pn;
    psum2 = sqrt( (psum2 / pn) - psum * psum);
    if (psum2 > 0.)
    {
        FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(projImage)
        {
            projImage(j, i) = (projImage(j, i) - psum) / psum2;
        }
    }

    // Now make 3D-CTF and store in ctfImage
    BackProjector backprojector(cropSize_tomogram, 3, "C1", TRILINEAR,
                                1, 10, 0, 1.9, 15., 2, true);
    backprojector.initZeros();

    MultidimArray<RFLOAT> Fw(cropSize_tomogram, cropSize_tomogram/2 + 1), Fctf(cropSize_tomogram, cropSize_tomogram/2 + 1);
    MultidimArray<Complex> F2D;
    F2D.initZeros(cropSize_tomogram, cropSize_tomogram/2 + 1);
    Fw.initConstant(1.);

    for (int f = 0; f < tomogram.frameCount; f++)
    {
        d4Matrix Aproj = tomogram.projectionMatrices[f];
        Matrix2D<RFLOAT> A(3,3);
        for (int row= 0; row < 3; row++)
            for (int col = 0; col < 3; col++)
                MAT_ELEM(A, row, col) = Aproj(row, col);

        CTF ctf = tomogram.getCtf(f, pos);
        BufferedImage<float> ctfImg(cropSize_tomogram/2 + 1, cropSize_tomogram);
        ctf.draw(cropSize_tomogram, cropSize_tomogram, tomogram_angpix, 0, &ctfImg(0, 0, 0));

        FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(Fctf)
        {
            RFLOAT c = ctfImg(j, i) * doseWeights(j, i, f);
            DIRECT_A2D_ELEM(F2D, i, j) = c * c;
        }

        backprojector.set2DFourierTransform(F2D, A, &Fw);
    }

    // Do division in 3D
    MultidimArray<RFLOAT> CTF3D;
    CTF3D.initZeros(cropSize_tomogram, cropSize_tomogram, cropSize_tomogram);
    CTF3D.setXmippOrigin();
    FOR_ALL_ELEMENTS_IN_ARRAY3D(CTF3D)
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
            if (A3D_ELEM(backprojector.weight, kp, ip, jp) > 0.01)
            {
                A3D_ELEM(CTF3D, k, i, j) = sqrt(A3D_ELEM(backprojector.data, kp, ip, jp) / A3D_ELEM(backprojector.weight, kp, ip, jp));
            }
            else
            {
                A3D_ELEM(CTF3D, k, i, j) = 0.;
            }
        }
    }

    // FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM
    for (long int k = 0, kp = 0; k<ctfImage.zdim; k++, kp = (k < ctfImage.xdim) ? k : k - ctfImage.zdim)
        for (long int i = 0, ip = 0 ; i<ctfImage.ydim; i++, ip = (i < ctfImage.xdim) ? i : i - ctfImage.ydim)
            for (long int j = 0, jp = 0; j<ctfImage.xdim; j++, jp = j)
            {
                // Use negative kp,ip and jp indices, because the origin in the ctf_img lies half a pixel to the right of the actual center....
                ctfImage(j, i, k) = A3D_ELEM(CTF3D, -kp, -ip, -jp);
            }

    return resultImg;
}

// Per-thread reusable workspace for --real_subtomo (avoids per-particle BackProjector
// construction, critical-section symmetry table reads, blob-table init, and buffer reallocs).
struct RealSubtomoThreadWorkspace
{
    int crop_size = 0;
    std::unique_ptr<BackProjector> backprojector;
    MultidimArray<RFLOAT> subtom;
    MultidimArray<RFLOAT> Fw;
    MultidimArray<Complex> F2D;
    MultidimArray<RFLOAT> CTF3D;
    Matrix2D<RFLOAT> A;
    BufferedImage<float> ctfImg2D;
    BufferedImage<float> resultImg;
    BufferedImage<float> ctfImage;
    BufferedImage<float> projImage;

    void initForSize(int cs)
    {
        if (crop_size == cs && backprojector) return;
        crop_size = cs;
        const int csh = cs / 2 + 1;
        backprojector.reset(new BackProjector(
            cs, 3, "C1", TRILINEAR, 1, 10, 0, 1.9, 15., 2, true));
        backprojector->initZeros();
        subtom.resize(cs, cs, cs);
        subtom.setXmippOrigin();
        Fw.resize(cs, csh);
        Fw.initConstant(1.);
        F2D.initZeros(cs, csh);
        CTF3D.initZeros(cs, cs, cs);
        CTF3D.setXmippOrigin();
        A.resize(3, 3);
        ctfImg2D.resize(csh, cs);
        resultImg.resize(cs, cs, cs);
        ctfImage.resize(csh, cs, cs);
        projImage.resize(cs, cs);
    }
};

void extractRealSubtomogramsWithWorkspace(
        ParticleIndex part_id, MultidimArray<RFLOAT> &recTomo,
        const Tomogram& tomogram, const ParticleSet &particleSet,
        RFLOAT tomogram_angpix, int cropSize_tomogram,
        bool apply_offsets, float sign,
        const BufferedImage<float> &doseWeights,
        RealSubtomoThreadWorkspace &ws)
{
    ws.initForSize(cropSize_tomogram);

    d3Vector pos = particleSet.getPosition(part_id, tomogram.centre, apply_offsets);
    d3Vector tomopos = pos * (tomogram.optics.pixelSize / tomogram_angpix);

    MultidimArray<RFLOAT>& subtom = ws.subtom;
    RFLOAT edge_width = 2.;
    long int r2_max_smaller = ROUND((cropSize_tomogram - 2 * edge_width) * (cropSize_tomogram - 2 * edge_width) / 4.);
    long int r2_max = ROUND(cropSize_tomogram * cropSize_tomogram / 4.);
    RFLOAT sum = 0., sum2 = 0., nn = 0.;
    for (long int k = FIRST_XMIPP_INDEX(cropSize_tomogram); k <= LAST_XMIPP_INDEX(cropSize_tomogram); k++)
        for (long int i = FIRST_XMIPP_INDEX(cropSize_tomogram); i <= LAST_XMIPP_INDEX(cropSize_tomogram); i++)
            for (long int j = FIRST_XMIPP_INDEX(cropSize_tomogram); j <= LAST_XMIPP_INDEX(cropSize_tomogram); j++)
            {
                int kp = k + tomopos.z;
                int ip = i + tomopos.y;
                int jp = j + tomopos.x;
                long int r2 = k * k + i * i + j * j;
                if (r2 <= r2_max &&
                        jp > 0 && jp < XSIZE(recTomo) &&
                        ip > 0 && ip < YSIZE(recTomo) &&
                        kp > 0 && kp < ZSIZE(recTomo))
                {
                    A3D_ELEM(subtom, k, i, j) = sign * DIRECT_A3D_ELEM(recTomo, kp, ip, jp);
                    if (r2 >= r2_max_smaller)
                    {
                        sum += A3D_ELEM(subtom, k, i, j);
                        sum2 += A3D_ELEM(subtom, k, i, j) * A3D_ELEM(subtom, k, i, j);
                        nn += 1.;
                    }
                }
                else
                {
                    A3D_ELEM(subtom, k, i, j) = 0.;
                }
            }

    RFLOAT bg_mean = sum / nn;
    RFLOAT stddev = sqrt((sum2 / nn - bg_mean * bg_mean));
    if (stddev < 0.00000001)
        REPORT_ERROR("ERROR: all-zero subtomogram should not happen here!");

    for (long int k = FIRST_XMIPP_INDEX(cropSize_tomogram); k <= LAST_XMIPP_INDEX(cropSize_tomogram); k++)
        for (long int i = FIRST_XMIPP_INDEX(cropSize_tomogram); i <= LAST_XMIPP_INDEX(cropSize_tomogram); i++)
            for (long int j = FIRST_XMIPP_INDEX(cropSize_tomogram); j <= LAST_XMIPP_INDEX(cropSize_tomogram); j++)
            {
                int kp = k + tomopos.z;
                int ip = i + tomopos.y;
                int jp = j + tomopos.x;
                long int r2 = k * k + i * i + j * j;
                if (r2 <= r2_max &&
                        jp > 0 && jp < XSIZE(recTomo) &&
                        ip > 0 && ip < YSIZE(recTomo) &&
                        kp > 0 && kp < ZSIZE(recTomo))
                {
                    A3D_ELEM(subtom, k, i, j) -= bg_mean;
                    if (r2 >= r2_max_smaller)
                    {
                        RFLOAT frac = (cropSize_tomogram / 2. - sqrt(r2)) / edge_width;
                        A3D_ELEM(subtom, k, i, j) *= frac;
                    }
                }
            }

    ws.projImage.fill(0.f);
    FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY3D(subtom)
    {
        ws.projImage(j, i) += DIRECT_A3D_ELEM(subtom, k, i, j);
        ws.resultImg(j, i, k) = DIRECT_A3D_ELEM(subtom, k, i, j);
    }

    RFLOAT psum = 0., psum2 = 0., pn = 0.;
    FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(ws.projImage)
    {
        psum  += ws.projImage(j, i);
        psum2 += ws.projImage(j, i) * ws.projImage(j, i);
        pn    += 1.;
    }
    psum /= pn;
    psum2 = sqrt((psum2 / pn) - psum * psum);
    if (psum2 > 0.)
    {
        FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(ws.projImage)
        {
            ws.projImage(j, i) = (ws.projImage(j, i) - psum) / psum2;
        }
    }

    BackProjector& backprojector = *ws.backprojector;
    backprojector.initZeros();

    const int csh = cropSize_tomogram / 2 + 1;
    for (int f = 0; f < tomogram.frameCount; f++)
    {
        const d4Matrix& Aproj = tomogram.projectionMatrices[f];
        for (int row = 0; row < 3; row++)
            for (int col = 0; col < 3; col++)
                MAT_ELEM(ws.A, row, col) = Aproj(row, col);

        CTF ctf = tomogram.getCtf(f, pos);
        ctf.draw(cropSize_tomogram, cropSize_tomogram, tomogram_angpix, 0, ws.ctfImg2D.getData());

        for (int i = 0; i < cropSize_tomogram; i++)
            for (int j = 0; j < csh; j++)
            {
                RFLOAT c = ws.ctfImg2D(j, i) * doseWeights(j, i, f);
                DIRECT_A2D_ELEM(ws.F2D, i, j) = c * c;
            }

        backprojector.set2DFourierTransform(ws.F2D, ws.A, &ws.Fw);
    }

    MultidimArray<RFLOAT>& CTF3D = ws.CTF3D;
    CTF3D.initZeros();
    CTF3D.setXmippOrigin();
    FOR_ALL_ELEMENTS_IN_ARRAY3D(CTF3D)
    {
        int jp = j;
        int ip = i;
        int kp = k;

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
            if (A3D_ELEM(backprojector.weight, kp, ip, jp) > 0.01)
            {
                A3D_ELEM(CTF3D, k, i, j) = sqrt(A3D_ELEM(backprojector.data, kp, ip, jp) / A3D_ELEM(backprojector.weight, kp, ip, jp));
            }
            else
            {
                A3D_ELEM(CTF3D, k, i, j) = 0.;
            }
        }
    }

    for (long int k = 0, kp = 0; k < ws.ctfImage.zdim; k++, kp = (k < ws.ctfImage.xdim) ? k : k - ws.ctfImage.zdim)
        for (long int i = 0, ip = 0; i < ws.ctfImage.ydim; i++, ip = (i < ws.ctfImage.xdim) ? i : i - ws.ctfImage.ydim)
            for (long int j = 0, jp = 0; j < ws.ctfImage.xdim; j++, jp = j)
            {
                ws.ctfImage(j, i, k) = A3D_ELEM(CTF3D, -kp, -ip, -jp);
            }
}

#ifdef _CUDA_ENABLED

// Parse comma/colon/whitespace-separated GPU ids from --gpu string.
std::vector<int> parseGpuIdList(const std::string& gpu_ids_str, const char* prog_name)
{
	std::vector<int> parsed_ids;
	std::string cur;
	for (size_t i = 0; i <= gpu_ids_str.size(); i++)
	{
		const char c = (i < gpu_ids_str.size()) ? gpu_ids_str[i] : ',';
		if (c == ':' || c == ',' || std::isspace(static_cast<unsigned char>(c)))
		{
			if (!cur.empty())
			{
				char* endp = nullptr;
				long val = std::strtol(cur.c_str(), &endp, 10);
				if (endp == cur.c_str() || *endp != '\0' || val < 0)
				{
					REPORT_ERROR_STR(prog_name << ": invalid GPU id token '" << cur
							<< "' in --gpu '" << gpu_ids_str << "'");
				}
				parsed_ids.push_back(static_cast<int>(val));
				cur.clear();
			}
		}
		else
		{
			cur.push_back(c);
		}
	}
	return parsed_ids;
}

class SubtomoAsyncWriter
{
public:
	explicit SubtomoAsyncWriter(int num_workers)
	: stop_(false)
	{
		pending_slot_[0] = 0;
		pending_slot_[1] = 0;
		const int nw = std::max(1, std::min(num_workers, 8));
		workers_.reserve(nw);
		for (int i = 0; i < nw; i++)
		{
			workers_.emplace_back([this]() { workerLoop(); });
		}
	}

	~SubtomoAsyncWriter()
	{
		{
			std::lock_guard<std::mutex> lk(mu_);
			stop_ = true;
		}
		work_cv_.notify_all();
		for (std::thread& th : workers_)
		{
			if (th.joinable()) th.join();
		}
	}

	SubtomoAsyncWriter(const SubtomoAsyncWriter&) = delete;
	SubtomoAsyncWriter& operator=(const SubtomoAsyncWriter&) = delete;

	void submitBatch(int slot, std::vector<std::function<void()>>&& tasks)
	{
		if (tasks.empty()) return;
		const int s = slot & 1;
		{
			std::lock_guard<std::mutex> lk(mu_);
			pending_slot_[s] += tasks.size();
			for (auto& fn : tasks)
			{
				queue_.push(TaskItem{s, std::move(fn)});
			}
		}
		work_cv_.notify_all();
	}

	void waitSlot(int slot)
	{
		const int s = slot & 1;
		std::exception_ptr err_copy;
		{
			std::unique_lock<std::mutex> lk(mu_);
			done_cv_.wait(lk, [&]() { return pending_slot_[s] == 0; });
			if (first_error_)
			{
				err_copy = first_error_;
				first_error_ = nullptr;
			}
		}
		if (err_copy)
		{
			waitAllNoThrow();
			std::rethrow_exception(err_copy);
		}
	}

	void waitAll()
	{
		std::exception_ptr err_copy;
		{
			std::unique_lock<std::mutex> lk(mu_);
			done_cv_.wait(lk, [&]() { return pending_slot_[0] == 0 && pending_slot_[1] == 0; });
			if (first_error_)
			{
				err_copy = first_error_;
				first_error_ = nullptr;
			}
		}
		if (err_copy)
		{
			std::rethrow_exception(err_copy);
		}
	}

	void waitAllNoThrow()
	{
		std::unique_lock<std::mutex> lk(mu_);
		done_cv_.wait(lk, [&]() { return pending_slot_[0] == 0 && pending_slot_[1] == 0; });
	}

private:
	struct TaskItem
	{
		int slot;
		std::function<void()> fn;
	};

	void workerLoop()
	{
		for (;;)
		{
			TaskItem item;
			{
				std::unique_lock<std::mutex> lk(mu_);
				work_cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
				if (stop_ && queue_.empty()) return;
				item = std::move(queue_.front());
				queue_.pop();
			}

			try
			{
				if (item.fn) item.fn();
			}
			catch (...)
			{
				std::lock_guard<std::mutex> lk(mu_);
				if (!first_error_)
				{
					first_error_ = std::current_exception();
				}
			}

			{
				std::lock_guard<std::mutex> lk(mu_);
				pending_slot_[item.slot] -= 1;
				if (pending_slot_[item.slot] == 0)
				{
					done_cv_.notify_all();
				}
			}
		}
	}

	std::mutex mu_;
	std::condition_variable work_cv_;
	std::condition_variable done_cv_;
	std::queue<TaskItem> queue_;
	size_t pending_slot_[2];
	bool stop_;
	std::exception_ptr first_error_;
	std::vector<std::thread> workers_;
};

#endif // _CUDA_ENABLED

bool verifyFastVsRefImage(
	const RawImage<float>& fast_img,
	const RawImage<float>& ref_img,
	double tol,
	double& out_rel_err,
	double& out_max_abs,
	double& out_max_ref)
{
	out_rel_err = 0.0;
	out_max_abs = 0.0;
	out_max_ref = 0.0;

	if (fast_img.xdim != ref_img.xdim || fast_img.ydim != ref_img.ydim || fast_img.zdim != ref_img.zdim)
	{
		out_rel_err = 1e30;
		return false;
	}

	const size_t n = static_cast<size_t>(fast_img.xdim)
	               * static_cast<size_t>(fast_img.ydim)
	               * static_cast<size_t>(fast_img.zdim);
	const float* gp = fast_img.getData();
	const float* cp = ref_img.getData();

	bool all_finite = true;
	double max_abs = 0.0;
	double max_ref = 0.0;

	for (size_t i = 0; i < n; i++)
	{
		const double gv = static_cast<double>(gp[i]);
		const double cv = static_cast<double>(cp[i]);
		if (!std::isfinite(gv) || !std::isfinite(cv))
		{
			all_finite = false;
			break;
		}
		const double diff = std::abs(gv - cv);
		const double av = std::abs(cv);
		if (diff > max_abs) max_abs = diff;
		if (av > max_ref) max_ref = av;
	}

	const double denom = std::max(1e-6, max_ref);
	const double rel = max_abs / denom;
	out_max_abs = max_abs;
	out_max_ref = max_ref;
	out_rel_err = rel;
	return all_finite && (rel <= tol);
}

struct CpuSubtomoRefResult
{
	BufferedImage<float> stack2d;
	BufferedImage<float> dataImgRS;
	BufferedImage<float> ctfImgFS;
	BufferedImage<float> multiImageFS;
};

CpuSubtomoRefResult computeCpuReferenceParticle(
	ParticleIndex part_id,
	const Tomogram& tomogram,
	const ParticleSet& particleSet,
	const AberrationsCache& aberrationsCache,
	const BufferedImage<float>& doseWeights,
	const BufferedImage<float>& noiseWeights,
	const BufferedImage<int>& xRanges,
	const std::vector<d3Vector>& traj,
	const std::vector<bool>& isVisible,
	long int s02D,
	long int s2D,
	long int s3D,
	int boxSize,
	int cropSize,
	double binning,
	double binnedPixelSize,
	double relative_box_scale,
	bool flip_value,
	bool do_ctf,
	bool do_stack2d,
	bool do_whiten,
	bool do_circle_precrop,
	bool do_circle_crop,
	bool do_narrow_circle_crop,
	bool do_gridding_precorrection,
	bool apply_offsets,
	bool apply_orientations)
{
	CpuSubtomoRefResult res;
	const int fc = tomogram.frameCount;
	const int sh2D = s2D / 2 + 1;
	const int sh3D = s3D / 2 + 1;

	std::vector<d4Matrix> projCut(fc);
	std::vector<d4Matrix> projPart;
	if (!do_stack2d) projPart.resize(fc);

	BufferedImage<fComplex> particleStack(sh2D, s2D, fc);
	BufferedImage<float> weightStack;
	if (!do_stack2d) weightStack = BufferedImage<float>(sh2D, s2D, fc);

	TomoExtraction::extractAt3D_Fourier(
		tomogram.stack, s02D, binning, tomogram, traj, isVisible,
		particleStack, projCut, 1, do_circle_precrop);

	if (!do_ctf && !do_stack2d) weightStack.fill(1.f);

	const int og = particleSet.getOpticsGroup(part_id);
	const BufferedImage<double>* gammaOffset =
		aberrationsCache.hasSymmetrical ? &aberrationsCache.symmetrical[og] : 0;

	const float sign = flip_value ? -1.f : 1.f;
	const d3Vector pos = do_ctf ? particleSet.getPosition(part_id, tomogram.centre, apply_offsets) : d3Vector(0.0, 0.0, 0.0);
	d4Matrix A4;
	if (!do_stack2d)
	{
		d3Matrix A = apply_orientations ? particleSet.getMatrix3x3(part_id)
		                                : particleSet.getSubtomogramMatrix(part_id);
		A4 = d4Matrix(A);
	}

	for (int f = 0; f < fc; f++)
	{
		if (!isVisible[f]) continue;

		if (!do_stack2d)
		{
			projPart[f] = projCut[f] * A4;
		}

		if (do_ctf)
		{
			CTF ctf = tomogram.getCtf(f, pos);
			BufferedImage<float> ctfImg(sh2D, s2D);
			ctf.draw(s2D, s2D, binnedPixelSize, gammaOffset, &ctfImg(0, 0, 0));

			if (do_stack2d)
			{
				for (int y = 0; y < s2D; y++)
				for (int x = 0; x < sh2D; x++)
				{
					const double c = ctfImg(x, y) * doseWeights(x, y, f);
					particleStack(x, y, f) *= sign * c;
				}
			}
			else
			{
				for (int y = 0; y < s2D; y++)
				for (int x = 0; x < sh2D; x++)
				{
					const double c = ctfImg(x, y) * doseWeights(x, y, f);
					particleStack(x, y, f) *= sign * c;
					weightStack(x, y, f) = c * c;
				}
			}
		}
	}

	if (!do_ctf) particleStack *= sign;

	aberrationsCache.correctObservations(particleStack, og);

	if (do_whiten)
	{
		particleStack *= noiseWeights;
		if (!do_stack2d) weightStack *= noiseWeights;
	}

	if (do_stack2d) particleStack /= (float)binning;

	const int boundary = (boxSize - cropSize) / 2;

	BufferedImage<float> particlesRS;
	if (do_gridding_precorrection || do_circle_crop || do_stack2d)
	{
		particlesRS = NewStackHelper::inverseFourierTransformStack(particleStack);
	}

	if (do_circle_crop)
	{
		const double crop_boundary = do_narrow_circle_crop ? boundary : 0.0;
		TomoExtraction::cropCircle(particlesRS, crop_boundary, 5, 1);
	}

	if (do_gridding_precorrection)
	{
		TomoExtraction::griddingPreCorrect(particlesRS, boundary, 1);
	}

	if (do_stack2d)
	{
		BufferedImage<float> cropParticlesRS = Padding::unpadCenter2D_full(particlesRS, boundary);
		res.stack2d = NewStackHelper::getVisibleSlices(cropParticlesRS, isVisible);
	}
	else
	{
		if (do_gridding_precorrection || do_circle_crop)
		{
			particleStack = NewStackHelper::FourierTransformStack(particlesRS);
		}

		BufferedImage<fComplex> dataImgFS(sh3D, s3D, s3D);
		dataImgFS.fill(fComplex(0.0, 0.0));

		res.ctfImgFS.resize(sh3D, s3D, s3D);
		res.ctfImgFS.fill(0.0f);
		res.multiImageFS.resize(sh3D, s3D, s3D);
		res.multiImageFS.fill(0.0f);
		res.dataImgRS.resize(s3D, s3D, s3D);
		res.dataImgRS.fill(0.0f);

		for (int f = 0; f < fc; f++)
		{
			if (isVisible[f])
			{
				FourierBackprojection::backprojectSlice_forward_with_multiplicity(
					&xRanges(0, f),
					particleStack.getSliceRef(f),
					weightStack.getSliceRef(f),
					projPart[f] * relative_box_scale,
					dataImgFS,
					res.ctfImgFS,
					res.multiImageFS);
			}
		}

		Centering::shiftInSitu(dataImgFS);

		float normfft = (float)s2D / ((float)s3D * sqrt((float)(binning)));
		if (fabs(normfft - 1.) > 0.0001)
			dataImgFS *= normfft;

		FFT::inverseFourierTransform(dataImgFS, res.dataImgRS, FFT::Both);
	}

	return res;
}

// Per-thread reusable scratch workspace for CPU particle extraction (T4: zero per-particle
// heap churn + visible-frame packed slice-by-slice 2D FFT pipeline).
struct CpuSubtomoThreadWorkspace
{
	int s02D = 0;
	int sh02D = 0;
	int s2D = 0;
	int sh2D = 0;
	int s3D = 0;
	int sh3D = 0;
	int out2D = 0;
	int fc_cap = 0;
	bool initialized = false;

	std::vector<int> vis_frames;
	std::vector<double> ex_r;
	std::vector<double> ex_i;
	std::vector<double> ey_r;
	std::vector<double> ey_i;

	BufferedImage<float> smallSliceRS;
	BufferedImage<float> fftTempRS0;
	BufferedImage<fComplex> fftTempFS0;
	BufferedImage<fComplex> sliceFS;
	BufferedImage<float> sliceWeight;
	BufferedImage<float> ctfImg;
	BufferedImage<fComplex> tempFS2;
	BufferedImage<float> sliceRS;
	BufferedImage<float> tempRS2;
	BufferedImage<float> outStack2d;

	BufferedImage<fComplex> dataImgFS;
	BufferedImage<float> ctfImgFS;
	BufferedImage<float> multiImageFS;
	BufferedImage<float> dataImgRS;
	BufferedImage<float> dataImgDivRS;
	BufferedImage<float> ctfAndMultiplicity;
	BufferedImage<float> ctfImgFSnrm;
	BufferedImage<fComplex> dataImgCorrFS;

	void init(
		int in_s02D, int in_s2D, int in_s3D, int in_out2D, int fc,
		bool do_stack2d, bool do_ctf, bool do_circle_precrop,
		bool need_real_s2d, bool need_r2c_s2d,
		bool write_combined, bool write_normalised, bool write_divided)
	{
		if (!initialized || s02D != in_s02D || s2D != in_s2D || s3D != in_s3D || out2D != in_out2D)
		{
			s02D = in_s02D;
			sh02D = s02D / 2 + 1;
			s2D = in_s2D;
			sh2D = s2D / 2 + 1;
			s3D = in_s3D;
			sh3D = s3D / 2 + 1;
			out2D = in_out2D;

			ex_r.resize(static_cast<size_t>(sh2D));
			ex_i.resize(static_cast<size_t>(sh2D));
			ey_r.resize(static_cast<size_t>(s2D));
			ey_i.resize(static_cast<size_t>(s2D));

			if (do_circle_precrop) smallSliceRS.resize(s02D, s02D);
			fftTempRS0.resize(s02D, s02D);
			fftTempFS0.resize(sh02D, s02D);
			sliceFS.resize(sh2D, s2D);
			if (!do_stack2d) sliceWeight.resize(sh2D, s2D);
			if (do_ctf) ctfImg.resize(sh2D, s2D);
			if (need_real_s2d)
			{
				tempFS2.resize(sh2D, s2D);
				sliceRS.resize(s2D, s2D);
			}
			if (need_r2c_s2d)
			{
				tempRS2.resize(s2D, s2D);
			}
			if (!do_stack2d)
			{
				dataImgFS.resize(sh3D, s3D, s3D);
				ctfImgFS.resize(sh3D, s3D, s3D);
				multiImageFS.resize(sh3D, s3D, s3D);
				dataImgRS.resize(s3D, s3D, s3D);
				if (write_normalised || write_divided) dataImgDivRS.resize(s3D, s3D, s3D);
				if (write_combined) ctfAndMultiplicity.resize(sh3D, s3D, 2 * s3D);
				if (write_normalised)
				{
					ctfImgFSnrm.resize(sh3D, s3D, s3D);
					dataImgCorrFS.resize(sh3D, s3D, s3D);
				}
			}
			fc_cap = 0;
			initialized = true;
		}
		if (do_stack2d && fc > fc_cap)
		{
			outStack2d.resize(out2D, out2D, fc);
			fc_cap = fc;
		}
		vis_frames.reserve(static_cast<size_t>(fc));
	}
};

// STA-6 env toggle: RELION_TOMO_ASYNC_IO=0|1 (default 1, forced 0 under RELION_STOCK_PARITY=1)
inline int tomoAsyncIoMode()
{
	static const int mode = []() {
		const int v = relion_tomo::parseToggleEnv("RELION_TOMO_ASYNC_IO", 1);
		return (v > 0) ? 1 : 0;
	}();
	return mode;
}

size_t queryAvailableSystemRamBytes()
{
	std::ifstream ifs("/proc/meminfo");
	if (!ifs) return 0;
	std::string line;
	size_t mem_available_kb = 0;
	size_t mem_free_kb = 0;
	size_t buffers_kb = 0;
	size_t cached_kb = 0;
	while (std::getline(ifs, line))
	{
		if (line.compare(0, 13, "MemAvailable:") == 0)
		{
			std::istringstream iss(line.substr(13));
			iss >> mem_available_kb;
			return mem_available_kb * 1024ULL;
		}
		else if (line.compare(0, 8, "MemFree:") == 0)
		{
			std::istringstream iss(line.substr(8));
			iss >> mem_free_kb;
		}
		else if (line.compare(0, 8, "Buffers:") == 0)
		{
			std::istringstream iss(line.substr(8));
			iss >> buffers_kb;
		}
		else if (line.compare(0, 7, "Cached:") == 0)
		{
			std::istringstream iss(line.substr(7));
			iss >> cached_kb;
		}
	}
	return (mem_free_kb + buffers_kb + cached_kb) * 1024ULL;
}

// RAM-gated depth-1 async tomogram prefetcher for SubtomoProgram::processTomograms().
// Strictly read-only on `tomogramSet`; caps internal OpenMP threads inside loadTomogram
// to prevent thread oversubscription while compute/writer threads are active;
// RAII-joins on abort or exception unwind.
class SubtomoTomogramPrefetcher
{
public:
	SubtomoTomogramPrefetcher() = default;
	~SubtomoTomogramPrefetcher()
	{
		cancelAndJoinNoThrow();
	}
	SubtomoTomogramPrefetcher(const SubtomoTomogramPrefetcher&) = delete;
	SubtomoTomogramPrefetcher& operator=(const SubtomoTomogramPrefetcher&) = delete;

	bool active() const { return active_; }
	bool matches(int tomoIndex) const { return active_ && target_idx_ == tomoIndex; }

	void start(const TomogramSet& tomogramSet, int tomoIndex, int max_omp_threads = 0)
	{
		cancelAndJoinNoThrow();
		target_idx_ = tomoIndex;
		result_.reset();
		error_ = nullptr;
		active_ = true;

		worker_ = std::thread([this, &tomogramSet, tomoIndex, max_omp_threads]() {
			try
			{
				#ifdef _OPENMP
				if (max_omp_threads > 0)
				{
					omp_set_num_threads(max_omp_threads);
				}
				#endif
				std::unique_ptr<Tomogram> loaded(new Tomogram(
					tomogramSet.loadTomogram(tomoIndex, true)));
				result_ = std::move(loaded);
			}
			catch (...)
			{
				error_ = std::current_exception();
			}
		});
	}

	std::unique_ptr<Tomogram> take()
	{
		if (worker_.joinable())
		{
			worker_.join();
		}
		active_ = false;
		target_idx_ = -1;
		if (error_)
		{
			std::exception_ptr e = error_;
			error_ = nullptr;
			result_.reset();
			std::rethrow_exception(e);
		}
		return std::move(result_);
	}

	void cancelAndJoinNoThrow()
	{
		if (worker_.joinable())
		{
			worker_.join();
		}
		active_ = false;
		target_idx_ = -1;
		result_.reset();
		error_ = nullptr;
	}

private:
	std::thread worker_;
	std::unique_ptr<Tomogram> result_;
	std::exception_ptr error_;
	bool active_ = false;
	int target_idx_ = -1;
};

} // anonymous namespace

BufferedImage<float> SubtomoProgram::extractRealSubtomograms(
        ParticleIndex part_id, MultidimArray<RFLOAT> &recTomo,
        const Tomogram& tomogram, const ParticleSet &particleSet,
        RFLOAT tomogram_angpix, BufferedImage<float> &ctfImage, BufferedImage<float> &projImage)
{
    const float sign = flip_value ? -1.f : 1.f;
    const RFLOAT tomogram_binning = tomogram_angpix / tomogram.optics.pixelSize;

    // Center the subtomo in a box that is as wide as the cropSize in Angstroms, but only fill the center sphere. Leave the rest at zero
    int cropSize_tomogram = ROUND(cropSize * binning * tomogram.optics.pixelSize / tomogram_angpix);
    if (cropSize_tomogram%2 != 0)
    {
        if ( (cropSize * binning * tomogram.optics.pixelSize / tomogram_angpix) - cropSize_tomogram >= 0. ) cropSize_tomogram++;
        else cropSize_tomogram--;
    }

    BufferedImage<float> doseWeights = tomogram.computeDoseWeight(cropSize_tomogram, tomogram_binning);
    return extractRealSubtomogramsWithDose(
            part_id, recTomo, tomogram, particleSet, tomogram_angpix, cropSize_tomogram,
            apply_offsets, sign, doseWeights, ctfImage, projImage);
}

void SubtomoProgram::processTomograms(
		const std::vector<int>& tomoIndices,
		const TomogramSet& tomogramSet,
		const ParticleSet& particleSet,
		const std::vector<std::vector<ParticleIndex>>& particles,
		const AberrationsCache& aberrationsCache,
		long int s02D,
		long int s2D,
		long int s3D,
		double relative_box_scale,
		int verbosity,
		BufferedImage<float>& sum_data,
		BufferedImage<float>& sum_weights,
		relion_tomo::TomoMpiWorkQueue* mpi_queue )
{
	const int tc = static_cast<int>(tomoIndices.size());
	const int sh2D = s2D / 2 + 1;
	const int sh3D = s3D / 2 + 1;
	const int opt_mode = subtomoOptMode();

	const int boundary_box = (boxSize - cropSize) / 2;
	const int out2D_box = static_cast<int>(s2D) - 2 * boundary_box;
	const bool bin_is_one = (binning == 1.0);
	const int sb_w_check = static_cast<int>(((s02D / 2) * 2) / binning + 0.5);
	const int sb_h_check = static_cast<int>(s02D / binning + 0.5);
	const bool geom_ok_fast =
		(s2D > 0 && s3D > 0 && s02D >= s2D &&
		 (s2D % 2 == 0) && (s3D % 2 == 0) &&
		 boundary_box >= 0 && out2D_box > 0 &&
		 (bin_is_one ? (s02D == s2D) : (sb_w_check == s2D && sb_h_check == s2D)));

	bool use_gpu = false;
	int gpu_mode = 0;
#ifdef _CUDA_ENABLED
	std::vector<double> sym_aberr_flat;
	std::vector<float> antisym_aberr_flat;
	int num_optics_groups = 0;
	std::vector<int> multi_gpu_devs;

	if (do_gpu && !do_real_subtomo)
	{
		gpu_mode = relion_tomo::subtomoGpuMode();
		if (gpu_mode > 0)
		{
			if (!geom_ok_fast)
			{
				if (verbosity > 0)
				{
					Log::warn("relion_tomo_subtomo: unsupported box/binning geometry for GPU path; falling back to CPU.");
				}
			}
			else
			{
				// Check for standalone multi-GPU device list (e.g. --gpu 0:1)
				if (!run_from_MPI && mpi_queue == nullptr && opt_mode >= 1 && tc > 1 && !gpu_ids.empty())
				{
					std::vector<int> parsed = parseGpuIdList(gpu_ids, "relion_tomo_subtomo");
					if (parsed.size() >= 2)
					{
						int dev_count = 0;
						if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0)
						{
							for (size_t i = 0; i < parsed.size(); i++)
							{
								if (parsed[i] < 0 || parsed[i] >= dev_count)
								{
									REPORT_ERROR_STR("relion_tomo_subtomo: requested GPU id " << parsed[i]
										<< " is out of range (visible CUDA devices: " << dev_count << ")");
								}
							}
							multi_gpu_devs = parsed;
							use_gpu = true;
						}
						else
						{
							cudaGetLastError();
						}
					}
				}

				if (multi_gpu_devs.empty())
				{
					const int dev = relion_tomo::selectTomoGpuDevice(
						gpu_ids, mpi_rank, mpi_size, "relion_tomo_subtomo", verbosity > 0);
					if (dev >= 0)
					{
						use_gpu = true;
					}
					else if (verbosity > 0)
					{
						Log::warn("relion_tomo_subtomo: no usable CUDA GPU found; falling back to CPU.");
					}
				}
			}
		}
		else if (verbosity > 0)
		{
			Log::print("relion_tomo_subtomo: GPU disabled via RELION_TOMO_SUBTOMO_GPU=0 (or RELION_STOCK_PARITY=1); running on CPU.");
		}
	}

	if (use_gpu)
	{
		num_optics_groups = particleSet.optTable.numberOfObjects();
		const size_t slice2d_elems = static_cast<size_t>(sh2D) * static_cast<size_t>(s2D);

		if (aberrationsCache.hasSymmetrical && num_optics_groups > 0
			&& static_cast<int>(aberrationsCache.symmetrical.size()) >= num_optics_groups)
		{
			sym_aberr_flat.resize(static_cast<size_t>(num_optics_groups) * slice2d_elems);
			for (int g = 0; g < num_optics_groups; g++)
			{
				std::memcpy(
					sym_aberr_flat.data() + static_cast<size_t>(g) * slice2d_elems,
					aberrationsCache.symmetrical[g].getData(),
					slice2d_elems * sizeof(double));
			}
		}

		if (aberrationsCache.hasAntisymmetrical && num_optics_groups > 0
			&& static_cast<int>(aberrationsCache.phaseShift.size()) >= num_optics_groups)
		{
			antisym_aberr_flat.resize(static_cast<size_t>(num_optics_groups) * slice2d_elems * 2ULL);
			for (int g = 0; g < num_optics_groups; g++)
			{
				const fComplex* ps = aberrationsCache.phaseShift[g].getData();
				float* dst = antisym_aberr_flat.data() + static_cast<size_t>(g) * slice2d_elems * 2ULL;
				for (size_t i = 0; i < slice2d_elems; i++)
				{
					dst[2 * i] = ps[i].real;
					dst[2 * i + 1] = ps[i].imag;
				}
			}
		}
	}
#else
	(void)gpu_mode;
	if (do_gpu && verbosity > 0)
	{
		Log::warn("relion_tomo_subtomo: compiled without CUDA support; ignoring --gpu and running on CPU.");
	}
#endif

	// Compute max particle count across all tomograms once for persistent GPU batch sizing
	int max_particles_hint = 0;
	for (size_t t = 0; t < particles.size(); t++)
	{
		const int pc_t = static_cast<int>(particles[t].size());
		if (pc_t > max_particles_hint) max_particles_hint = pc_t;
	}

	std::mutex shared_sum_mutex;
	std::mutex shared_log_mutex;
	std::atomic<bool> shared_abort_flag(false);

	// Unified per-worker stream processor: keeps ONE persistent TomoSubtomoGpuRunner,
	// ONE persistent SubtomoAsyncWriter, and depth-1 RAM-gated SubtomoTomogramPrefetcher
	// across all tomograms pulled from `pullNext` (static list, dynamic MPI queue, or
	// standalone multi-GPU atomic index).
	auto runTomogramStream = [&](
		std::function<bool(int&, int&)> pullNext,
		std::function<void(int)> onTomoFinished,
		int stream_total_tomos,
		int stream_verbosity,
		bool stream_use_prefetch,
		int worker_threads,
		int ram_worker_mult,
		bool stream_use_gpu,
		int assigned_gpu_dev)
	{
		const int inner_thread_num = 1;
		const int outer_thread_num = std::max(1, worker_threads / inner_thread_num);
		const int prefetch_omp_threads = (opt_mode >= 1) ? std::min(2, outer_thread_num) : 0;
		const size_t ram_headroom_mult = 2ULL + static_cast<size_t>(std::max(1, ram_worker_mult));

		SubtomoTomogramPrefetcher prefetcher;

#ifdef _CUDA_ENABLED
		if (stream_use_gpu && assigned_gpu_dev >= 0)
		{
			cudaError_t serr = cudaSetDevice(assigned_gpu_dev);
			if (serr != cudaSuccess)
			{
				REPORT_ERROR_STR("relion_tomo_subtomo: cudaSetDevice(" << assigned_gpu_dev
					<< ") failed: " << cudaGetErrorString(serr));
			}
		}
		relion_tomo::TomoSubtomoGpuRunner gpu_runner;
		std::unique_ptr<SubtomoAsyncWriter> gpu_writer;
		const bool do_gpu_self_check = (gpu_mode == 2 || opt_mode == 2);
		const int writer_threads = std::max(1, std::min(outer_thread_num, 8));
#else
		(void)stream_use_gpu;
		(void)assigned_gpu_dev;
#endif

		int cur_t = -1;
		int cur_pidx = 0;
		if (!pullNext(cur_t, cur_pidx))
		{
			return;
		}

		bool has_pending_next = false;
		int pending_next_t = -1;
		int pending_next_pidx = 0;

		for (;;)
		{
			const int t = cur_t;
			const int pc = static_cast<int>(particles[t].size());

			if (shared_abort_flag.load(std::memory_order_relaxed) ||
			    (run_from_GUI && pipeline_control_check_abort_job()))
			{
				shared_abort_flag.store(true, std::memory_order_relaxed);
				prefetcher.cancelAndJoinNoThrow();
#ifdef _CUDA_ENABLED
				if (gpu_writer) gpu_writer->waitAllNoThrow();
				gpu_runner.release();
#endif
				if (ram_worker_mult > 1)
				{
					return;
				}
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

			if (pc > 0)
			{
				if (stream_verbosity > 0)
				{
					Log::beginSection("Tomogram " + ZIO::itoa(cur_pidx + 1) + " / " + ZIO::itoa(stream_total_tomos));
					Log::print("Loading");
				}

				std::unique_ptr<Tomogram> tomogramPtr;
				if (prefetcher.matches(t))
				{
					tomogramPtr = prefetcher.take();
				}
				else
				{
					if (prefetcher.active()) prefetcher.cancelAndJoinNoThrow();
					tomogramPtr.reset(new Tomogram(tomogramSet.loadTomogram(t, true)));
				}
				Tomogram& tomogram = *tomogramPtr;

				// Overlap loading the next non-empty tomogram when system RAM has sufficient headroom
				if (stream_use_prefetch && !has_pending_next && tomogram.stack.xdim > 0 && tomogram.stack.ydim > 0)
				{
					const size_t frame_bytes =
						static_cast<size_t>(tomogram.stack.xdim) * static_cast<size_t>(tomogram.stack.ydim) * sizeof(float);
					const int cur_fc = std::max(1, tomogram.frameCount);
					if (frame_bytes > 0 &&
					    static_cast<size_t>(cur_fc) <= (std::numeric_limits<size_t>::max() / (ram_headroom_mult + 1ULL)) / frame_bytes)
					{
						const size_t cur_est_bytes = frame_bytes * static_cast<size_t>(cur_fc);
						const size_t avail_ram = queryAvailableSystemRamBytes();
						if (avail_ram > ram_headroom_mult * cur_est_bytes)
						{
							int next_t = -1;
							int next_pidx = 0;
							if (pullNext(next_t, next_pidx))
							{
								has_pending_next = true;
								pending_next_t = next_t;
								pending_next_pidx = next_pidx;

								const int next_fc = std::max(1, tomogramSet.getFrameCount(next_t));
								if (static_cast<size_t>(next_fc) <=
								    (std::numeric_limits<size_t>::max() / (ram_headroom_mult + 1ULL)) / frame_bytes)
								{
									const size_t next_est_bytes = frame_bytes * static_cast<size_t>(next_fc);
									if (avail_ram > ram_headroom_mult * next_est_bytes)
									{
										prefetcher.start(tomogramSet, next_t, prefetch_omp_threads);
									}
								}
							}
						}
					}
				}

				tomogram.validateParticleOptics(particles[t], particleSet);

				// If using the real_subtomo approach, read in the reconstructed tomogram volume
				Image<RFLOAT> recTomo;
				RFLOAT tomogram_angpix = 0., tomogram_binning = 1.;
				if (do_real_subtomo)
				{
					FileName fn_tomo, fn_tomo2 = "";
					if (tomogramSet.globalTable.containsLabel(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_FILE_NAME))
					{
						tomogramSet.globalTable.getValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_FILE_NAME, fn_tomo, t);
					}
					else if (tomogramSet.globalTable.containsLabel(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_HALF1_FILE_NAME))
					{
						tomogramSet.globalTable.getValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_HALF1_FILE_NAME, fn_tomo, t);
						tomogramSet.globalTable.getValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_HALF2_FILE_NAME, fn_tomo2, t);
					}
					else
					{
						REPORT_ERROR("ERROR: cannot find rlnTomoReconstructedTomogram or rlnTomoReconstructedTomogramHalf1 in tomogram star file");
					}

					tomogramSet.globalTable.getValue(EMDL_TOMO_TOMOGRAM_BINNING, tomogram_binning, t);
					recTomo.read(fn_tomo);
					if (fn_tomo2 != "")
					{
						Image<RFLOAT> recTomo2;
						recTomo2.read(fn_tomo2);
						recTomo() += recTomo2();
					}
					tomogram_angpix = tomogram.optics.pixelSize * tomogram_binning;
				}

				const int fc = tomogram.frameCount;

				particleSet.checkTrajectoryLengths(particles[t], fc, "subtomo");

				BufferedImage<float> doseWeights = tomogram.computeDoseWeight(s2D, binning);
				BufferedImage<float> noiseWeights;
				if (do_whiten)
				{
					noiseWeights = tomogram.computeNoiseWeight(s2D, binning);
				}

				BufferedImage<int> xRanges = tomogram.findDoseXRanges(doseWeights, freqCutoffFract);
				const double binnedPixelSize = tomogram.optics.pixelSize * binning;

#ifdef _CUDA_ENABLED
				bool ran_tomo_on_gpu = false;
				if (stream_use_gpu && !do_real_subtomo)
				{
					struct ActivePartInfo
					{
						ParticleIndex part_id;
						std::string filenameRoot;
						std::string outData;
						std::vector<d3Vector> traj;
						std::vector<bool> isVisible;
						int n_vis = 0;
					};

					std::vector<ActivePartInfo> cand(pc);
					std::vector<char> keep(pc, 0);

					#pragma omp parallel for num_threads(outer_thread_num) schedule(dynamic, 16)
					for (int p = 0; p < pc; p++)
					{
						const ParticleIndex part_id = particles[t][p];
						const std::string filenameRoot = getOutputFilename(
							part_id, t, particleSet, tomogramSet);
						const std::string outData = do_stack2d
							? (filenameRoot + "_stack2d.mrcs")
							: (filenameRoot + "_data.mrc");

						if (only_do_unfinished && ZIO::fileExists(outData))
						{
							continue;
						}

						std::vector<d3Vector> traj = particleSet.getTrajectoryInPixels(
							part_id, fc, tomogram.centre, tomogram.optics.pixelSize, !apply_offsets);

						std::vector<bool> isVisible;
						if (!tomogram.getVisibilityMinFramesMaxDose(
								traj, binning * cropSize / 2.0, maxDose, min_frames, isVisible))
						{
							continue;
						}

						int n_vis = 0;
						for (int f = 0; f < fc; f++)
						{
							if (isVisible[f]) n_vis++;
						}
						if (n_vis <= 0) continue;

						cand[p].part_id = part_id;
						cand[p].filenameRoot = filenameRoot;
						cand[p].outData = outData;
						cand[p].traj = std::move(traj);
						cand[p].isVisible = std::move(isVisible);
						cand[p].n_vis = n_vis;
						keep[p] = 1;
					}

					std::vector<ActivePartInfo> active_parts;
					active_parts.reserve(pc);
					for (int p = 0; p < pc; p++)
					{
						if (keep[p])
						{
							active_parts.push_back(std::move(cand[p]));
						}
					}

					if (active_parts.empty())
					{
						ran_tomo_on_gpu = true;
						if (stream_verbosity > 0)
						{
							Log::beginProgress("Extracting particles", 1);
							Log::updateProgress(1);
							Log::endProgress();
							Log::endSection();
						}
					}
					else
					{
						relion_tomo::SubtomoGpuConfig gcfg;
						gcfg.w0 = tomogram.stack.xdim;
						gcfg.h0 = tomogram.stack.ydim;
						gcfg.fc = fc;
						gcfg.s02D = static_cast<int>(s02D);
						gcfg.s2D = static_cast<int>(s2D);
						gcfg.s3D = static_cast<int>(s3D);
						gcfg.boundary = boundary_box;
						gcfg.out2D = out2D_box;
						gcfg.binning = binning;
						gcfg.binned_pixel_size = binnedPixelSize;
						gcfg.relative_box_scale = relative_box_scale;
						gcfg.sign = flip_value ? -1.f : 1.f;
						gcfg.do_stack2d = do_stack2d;
						gcfg.do_ctf = do_ctf;
						gcfg.do_whiten = do_whiten;
						gcfg.do_circle_precrop = do_circle_precrop;
						gcfg.do_circle_crop = do_circle_crop;
						gcfg.do_narrow_circle_crop = do_narrow_circle_crop;
						gcfg.do_gridding_precorrection = do_gridding_precorrection;
						gcfg.need_ctf_vol = (!do_stack2d) && (do_sum_all || write_combined || write_ctf || write_normalised || write_divided || do_cone_weight || do_gpu_self_check);
						gcfg.need_mult_vol = (!do_stack2d) && (write_combined || write_multiplicity || write_normalised || do_cone_weight || do_gpu_self_check);
						gcfg.num_optics_groups = num_optics_groups;
						gcfg.has_sym_aberr = !sym_aberr_flat.empty();
						gcfg.has_antisym_aberr = !antisym_aberr_flat.empty();
						gcfg.opt_mode = opt_mode;
						gcfg.max_particles_hint = (opt_mode >= 1) ? max_particles_hint : 0;

						if (gpu_writer)
						{
							gpu_writer->waitAll();
						}

						std::string fallback_reason;
						const bool gpu_ready = gpu_runner.initTomogram(
							gcfg,
							tomogram.stack.getData(),
							do_ctf ? doseWeights.getData() : nullptr,
							do_whiten ? noiseWeights.getData() : nullptr,
							(!do_stack2d) ? xRanges.getData() : nullptr,
							!sym_aberr_flat.empty() ? sym_aberr_flat.data() : nullptr,
							!antisym_aberr_flat.empty() ? antisym_aberr_flat.data() : nullptr,
							static_cast<int>(active_parts.size()),
							fallback_reason);

						if (!gpu_ready)
						{
							if (stream_verbosity > 0)
							{
								Log::warn("relion_tomo_subtomo GPU fallback to CPU for tomogram "
									+ tomogram.name + ": " + fallback_reason);
							}
						}
						else
						{
							ran_tomo_on_gpu = true;
							const int n_active = static_cast<int>(active_parts.size());
							if (stream_verbosity > 0)
							{
								Log::beginProgress("Extracting particles", n_active);
							}

							if (!gpu_writer)
							{
								gpu_writer.reset(new SubtomoAsyncWriter(writer_threads));
							}

							const int max_B = gpu_runner.maxBatchParticles();
							const int max_S = gpu_runner.maxBatchSlices();
							const size_t vol_rs_elems = static_cast<size_t>(s3D) * static_cast<size_t>(s3D) * static_cast<size_t>(s3D);
							const size_t vol_fs_elems = static_cast<size_t>(sh3D) * static_cast<size_t>(s3D) * static_cast<size_t>(s3D);
							const size_t out2d_elems = static_cast<size_t>(out2D_box) * static_cast<size_t>(out2D_box);
							const bool need_buffered_3d = (opt_mode == 0) || do_cone_weight || write_normalised || write_divided;

							struct GpuBatchMeta
							{
								int slot = 0;
								int idx_start = 0;
								int idx_end = 0;
								int B_cur = 0;
								std::vector<int> part_slice_off;
								std::vector<d3Matrix> cone_rot_mats;
							};

							auto fillBatchHostSlices = [&](
								int idx_start, int B_cur,
								const std::vector<int>& part_slice_off,
								std::vector<d3Matrix>& cone_rot_mats,
								relion_tomo::SubtomoSliceParams* dst_slices)
							{
								if (!do_stack2d && do_cone_weight)
								{
									cone_rot_mats.resize(B_cur);
								}
								else
								{
									cone_rot_mats.clear();
								}

								#pragma omp parallel for num_threads(outer_thread_num) if(B_cur > 1)
								for (int b = 0; b < B_cur; b++)
								{
									const ActivePartInfo& ap = active_parts[idx_start + b];
									const int og = particleSet.getOpticsGroup(ap.part_id);
									const d3Vector pos = do_ctf
										? particleSet.getPosition(ap.part_id, tomogram.centre, apply_offsets)
										: d3Vector(0.0, 0.0, 0.0);

									d4Matrix A4;
									if (!do_stack2d)
									{
										const d3Matrix A = apply_orientations
											? particleSet.getMatrix3x3(ap.part_id)
											: particleSet.getSubtomogramMatrix(ap.part_id);
										A4 = d4Matrix(A);
										if (do_cone_weight)
										{
											cone_rot_mats[b] = particleSet.getMatrix3x3(ap.part_id);
										}
									}

									int out_s = part_slice_off[b];
									for (int f = 0; f < fc; f++)
									{
										if (!ap.isVisible[f]) continue;

										relion_tomo::SubtomoSliceParams sp;
										std::memset(&sp, 0, sizeof(sp));
										sp.part_idx = b;
										sp.frame_idx = f;
										sp.og = og;

										const d2Vector center = tomogram.projectPoint(ap.traj[f], f);
										const double isx = std::round(center.x) - static_cast<double>(s02D / 2);
										const double isy = std::round(center.y) - static_cast<double>(s02D / 2);
										sp.origin_x = static_cast<int>(isx);
										sp.origin_y = static_cast<int>(isy);

										const double pos_x = (center.x - isx) / binning;
										const double pos_y = (center.y - isy) / binning;
										const double tx = pos_x - static_cast<double>(s2D / 2);
										const double ty = pos_y - static_cast<double>(s2D / 2);
										sp.mx = 2.0 * PI * tx / static_cast<double>(s2D);
										sp.my = 2.0 * PI * ty / static_cast<double>(s2D);

										if (do_ctf)
										{
											const CTF ctf = tomogram.getCtf(f, pos);
											sp.K1 = ctf.getK1();
											sp.K2 = ctf.getK2();
											sp.K3 = ctf.getK3();
											sp.K4 = ctf.getK4();
											sp.K5 = ctf.getK5();
											sp.Axx = ctf.getAxx();
											sp.Axy = ctf.getAxy();
											sp.Ayy = ctf.getAyy();
											sp.scale = ctf.scale;
											sp.dose = ctf.dose;
											bool hasMag = false;
											RFLOAT m00 = 1.0, m01 = 0.0, m10 = 0.0, m11 = 1.0;
											ctf.getMagMatrixCoeffs(hasMag, m00, m01, m10, m11);
											sp.has_mag = hasMag ? 1 : 0;
											sp.m00 = m00;
											sp.m01 = m01;
											sp.m10 = m10;
											sp.m11 = m11;
										}

										if (!do_stack2d)
										{
											d4Matrix projCut = tomogram.projectionMatrices[f];
											projCut(0, 3) += s2D / 2 - center.x;
											projCut(1, 3) += s2D / 2 - center.y;
											const d4Matrix P = (projCut * A4) * relative_box_scale;
											const d3Vector u(P(0, 0), P(0, 1), P(0, 2));
											const d3Vector v(P(1, 0), P(1, 1), P(1, 2));
											sp.ux = u.x; sp.uy = u.y; sp.uz = u.z;
											sp.vx = v.x; sp.vy = v.y; sp.vz = v.z;
											sp.proj_scale = u.length() * v.length();
										}

										dst_slices[out_s] = sp;
										out_s++;
									}
								}
							};

							auto completeAndDispatchBatch = [&](const GpuBatchMeta& bm)
							{
								gpu_runner.waitBatch(bm.slot);

								// Live self-check (RELION_TOMO_SUBTOMO_GPU=2 or RELION_TOMO_SUBTOMO_OPT=2):
								// verify first 2 active particles AND final tail-batch particle per tomogram.
								if (do_gpu_self_check)
								{
									for (int b = 0; b < bm.B_cur; b++)
									{
										const int global_active_idx = bm.idx_start + b;
										const bool should_check =
											(global_active_idx < 2) ||
											(n_active > 2 && global_active_idx == n_active - 1);
										if (!should_check) continue;

										const ActivePartInfo& ap = active_parts[global_active_idx];
										CpuSubtomoRefResult ref = computeCpuReferenceParticle(
											ap.part_id, tomogram, particleSet, aberrationsCache,
											doseWeights, noiseWeights, xRanges,
											ap.traj, ap.isVisible,
											s02D, s2D, s3D, boxSize, cropSize,
											binning, binnedPixelSize, relative_box_scale,
											flip_value, do_ctf, do_stack2d, do_whiten,
											do_circle_precrop, do_circle_crop, do_narrow_circle_crop,
											do_gridding_precorrection, apply_offsets, apply_orientations);

										const double tol = 1e-4;
										if (do_stack2d)
										{
											const float* gpu_ptr = gpu_runner.hostStack2dPtr(bm.slot)
												+ static_cast<size_t>(bm.part_slice_off[b]) * out2d_elems;
											const RawImage<float> gpu_view(
												out2D_box, out2D_box, ap.n_vis, const_cast<float*>(gpu_ptr));
											double rel = 0.0, mabs = 0.0, mref = 0.0;
											if (!verifyFastVsRefImage(gpu_view, ref.stack2d, tol, rel, mabs, mref))
											{
												gpu_writer->waitAllNoThrow();
												gpu_runner.release();
												REPORT_ERROR_STR(
													"RELION_TOMO_SUBTOMO_OPT=2 / GPU=2 self-check FAILED (stack2d, tomo="
													<< tomogram.name << ", part_idx=" << global_active_idx
													<< ", max_rel_err=" << rel << ", max_abs=" << mabs
													<< ", max_ref=" << mref << ", tol=" << tol << ")");
											}
											if (stream_verbosity > 0)
											{
												std::lock_guard<std::mutex> lk(shared_log_mutex);
												std::cout << " [RELION_TOMO_SUBTOMO_OPT=" << opt_mode
												          << " GPU=" << gpu_mode << "] PASS stack2d tomo=" << tomogram.name
												          << " part=" << global_active_idx
												          << " max_rel_err=" << rel << std::endl;
											}
										}
										else
										{
											const float* gd = gpu_runner.hostVolDataPtr(bm.slot) + static_cast<size_t>(b) * vol_rs_elems;
											const float* gc = gpu_runner.hostVolCtfPtr(bm.slot) + static_cast<size_t>(b) * vol_fs_elems;
											const float* gm = gpu_runner.hostVolMultPtr(bm.slot) + static_cast<size_t>(b) * vol_fs_elems;
											const RawImage<float> v_data(s3D, s3D, s3D, const_cast<float*>(gd));
											const RawImage<float> v_ctf(sh3D, s3D, s3D, const_cast<float*>(gc));
											const RawImage<float> v_mult(sh3D, s3D, s3D, const_cast<float*>(gm));

											double rel_d = 0.0, abs_d = 0.0, ref_d = 0.0;
											double rel_c = 0.0, abs_c = 0.0, ref_c = 0.0;
											double rel_m = 0.0, abs_m = 0.0, ref_m = 0.0;
											const bool ok_d = verifyFastVsRefImage(v_data, ref.dataImgRS, tol, rel_d, abs_d, ref_d);
											const bool ok_c = verifyFastVsRefImage(v_ctf, ref.ctfImgFS, tol, rel_c, abs_c, ref_c);
											const bool ok_m = verifyFastVsRefImage(v_mult, ref.multiImageFS, tol, rel_m, abs_m, ref_m);

											if (!ok_d || !ok_c || !ok_m)
											{
												gpu_writer->waitAllNoThrow();
												gpu_runner.release();
												REPORT_ERROR_STR(
													"RELION_TOMO_SUBTOMO_OPT=2 / GPU=2 self-check FAILED (3D, tomo="
													<< tomogram.name << ", part_idx=" << global_active_idx
													<< ", rel_data=" << rel_d << ", rel_ctf=" << rel_c
													<< ", rel_mult=" << rel_m << ", tol=" << tol << ")");
											}
											if (stream_verbosity > 0)
											{
												std::lock_guard<std::mutex> lk(shared_log_mutex);
												std::cout << " [RELION_TOMO_SUBTOMO_OPT=" << opt_mode
												          << " GPU=" << gpu_mode << "] PASS 3D tomo=" << tomogram.name
												          << " part=" << global_active_idx
												          << " rel_data=" << rel_d << " rel_ctf=" << rel_c
												          << " rel_mult=" << rel_m << std::endl;
											}
										}
									}
								}

								// Dispatch async multi-threaded writes for completed slot
								std::vector<std::function<void()>> write_tasks;
								write_tasks.reserve(bm.B_cur);

								if (do_stack2d)
								{
									if (!do_not_write_any)
									{
										const float* slot_base = gpu_runner.hostStack2dPtr(bm.slot);
										for (int b = 0; b < bm.B_cur; b++)
										{
											const std::string outData = active_parts[bm.idx_start + b].outData;
											const int n_vis = active_parts[bm.idx_start + b].n_vis;
											const float* part_ptr = slot_base + static_cast<size_t>(bm.part_slice_off[b]) * out2d_elems;
											const double px_size = binnedPixelSize;
											const bool f16 = write_float16;
											const int out_w = out2D_box;

											write_tasks.emplace_back([part_ptr, out_w, n_vis, outData, px_size, f16]() {
												const RawImage<float> img_view(out_w, out_w, n_vis, const_cast<float*>(part_ptr));
												img_view.write(outData, px_size, f16);
											});
										}
									}
								}
								else
								{
									const float* data_base = gpu_runner.hostVolDataPtr(bm.slot);
									const float* ctf_base = gpu_runner.hostVolCtfPtr(bm.slot);
									const float* mult_base = gpu_runner.hostVolMultPtr(bm.slot);

									for (int b = 0; b < bm.B_cur; b++)
									{
										const std::string filenameRoot = active_parts[bm.idx_start + b].filenameRoot;
										const std::string outData = active_parts[bm.idx_start + b].outData;
										const std::string outWeight = filenameRoot + "_weights.mrc";
										const std::string outCTF = filenameRoot + "_CTF2.mrc";
										const std::string outDiv = filenameRoot + "_div.mrc";
										const std::string outMulti = filenameRoot + "_multi.mrc";
										const std::string outNrm = filenameRoot + "_data_nrm.mrc";
										const std::string outWeightNrm = filenameRoot + "_CTF2_nrm.mrc";

										const float* d_ptr = data_base + static_cast<size_t>(b) * vol_rs_elems;
										const float* c_ptr = ctf_base ? (ctf_base + static_cast<size_t>(b) * vol_fs_elems) : nullptr;
										const float* m_ptr = mult_base ? (mult_base + static_cast<size_t>(b) * vol_fs_elems) : nullptr;
										const d3Matrix R_cone = do_cone_weight ? bm.cone_rot_mats[b] : d3Matrix();

										if (!need_buffered_3d)
										{
											// Zero-copy 3D GPU writer via RawImage views of pinned staging slot
											write_tasks.emplace_back([this, s3D, sh3D, vol_fs_elems,
												binnedPixelSize, d_ptr, c_ptr, m_ptr,
												outData, outWeight, outCTF, outMulti,
												&shared_sum_mutex, &sum_data, &sum_weights]() {
												const RawImage<float> dataView(s3D, s3D, s3D, const_cast<float*>(d_ptr));
												const RawImage<float> ctfView(sh3D, s3D, s3D, const_cast<float*>(c_ptr));
												const RawImage<float> multView(sh3D, s3D, s3D, const_cast<float*>(m_ptr));

												if (do_sum_all)
												{
													std::lock_guard<std::mutex> lk(shared_sum_mutex);
													sum_data += dataView;
													if (c_ptr) sum_weights += ctfView;
												}

												if (do_not_write_any) return;

												dataView.write(outData, binnedPixelSize, write_float16);

												if (write_combined && c_ptr && m_ptr)
												{
													thread_local BufferedImage<float> tl_ctfAndMult;
													if (tl_ctfAndMult.xdim != sh3D ||
													    tl_ctfAndMult.ydim != s3D ||
													    tl_ctfAndMult.zdim != 2 * s3D)
													{
														tl_ctfAndMult.resize(sh3D, s3D, 2 * s3D);
													}
													std::memcpy(tl_ctfAndMult.getData(), c_ptr, vol_fs_elems * sizeof(float));
													std::memcpy(tl_ctfAndMult.getData() + vol_fs_elems, m_ptr, vol_fs_elems * sizeof(float));
													tl_ctfAndMult.write(outWeight, 1.0 / binnedPixelSize, write_float16);
												}

												if (write_ctf && c_ptr)
												{
													Centering::fftwHalfToHumanFull(ctfView).write(outCTF, 1.0 / binnedPixelSize, write_float16);
												}

												if (write_multiplicity && m_ptr)
												{
													Centering::fftwHalfToHumanFull(multView).write(outMulti, 1.0 / binnedPixelSize, write_float16);
												}
											});
										}
										else
										{
											write_tasks.emplace_back([this, s3D, sh3D, vol_rs_elems, vol_fs_elems,
												binnedPixelSize, inner_thread_num, d_ptr, c_ptr, m_ptr, R_cone,
												outData, outWeight, outCTF, outDiv, outMulti, outNrm, outWeightNrm,
												&shared_sum_mutex, &sum_data, &sum_weights]() {
												BufferedImage<float> dataImgRS(s3D, s3D, s3D);
												std::memcpy(dataImgRS.getData(), d_ptr, vol_rs_elems * sizeof(float));

												BufferedImage<float> ctfImgFS;
												if (c_ptr)
												{
													ctfImgFS.resize(sh3D, s3D, s3D);
													std::memcpy(ctfImgFS.getData(), c_ptr, vol_fs_elems * sizeof(float));
												}

												BufferedImage<float> multiImageFS;
												if (m_ptr)
												{
													multiImageFS.resize(sh3D, s3D, s3D);
													std::memcpy(multiImageFS.getData(), m_ptr, vol_fs_elems * sizeof(float));
												}

												if (do_cone_weight)
												{
													BufferedImage<fComplex> dataImgFS(sh3D, s3D, s3D);
													FFT::FourierTransform(dataImgRS, dataImgFS);

													for (int z = 0; z < s3D; z++)
													for (int y = 0; y < s3D; y++)
													for (int x = 0; x < sh3D; x++)
													{
														const d3Vector p0(
															x,
															y < s3D / 2 ? y : y - s3D,
															z < s3D / 2 ? z : z - s3D);
														const d3Vector p = R_cone * p0;
														const double rho = sqrt(p.x * p.x + p.y * p.y);
														const double tv = rho / (std::abs(p.z) * cone_slope + cone_sig0);
														const double m = 1.0 - exp(-0.5 * tv * tv);

														dataImgFS(x, y, z) *= m;
														ctfImgFS(x, y, z) *= m;
														multiImageFS(x, y, z) *= m;
													}

													FFT::inverseFourierTransform(dataImgFS, dataImgRS);
												}

												if (do_sum_all)
												{
													std::lock_guard<std::mutex> lk(shared_sum_mutex);
													sum_data += dataImgRS;
													sum_weights += ctfImgFS;
												}

												if (do_not_write_any) return;

												dataImgRS.write(outData, binnedPixelSize, write_float16);

												if (write_combined)
												{
													BufferedImage<float> ctfAndMultiplicity(sh3D, s3D, 2 * s3D);
													ctfAndMultiplicity.getSlabRef(0, s3D).copyFrom(ctfImgFS);
													ctfAndMultiplicity.getSlabRef(s3D, s3D).copyFrom(multiImageFS);
													ctfAndMultiplicity.write(outWeight, 1.0 / binnedPixelSize, write_float16);
												}

												if (write_ctf)
												{
													Centering::fftwHalfToHumanFull(ctfImgFS).write(outCTF, 1.0 / binnedPixelSize, write_float16);
												}

												if (write_multiplicity)
												{
													Centering::fftwHalfToHumanFull(multiImageFS).write(outMulti, 1.0 / binnedPixelSize, write_float16);
												}

												if (write_normalised)
												{
													BufferedImage<float> ctfImgFSnrm = ctfImgFS;
													BufferedImage<fComplex> dataImgCorrFS;
													BufferedImage<float> dataImgDivRS(s3D, s3D, s3D);

													FFT::FourierTransform(dataImgRS, dataImgCorrFS, FFT::Both);

													for (long int i = 0; i < ctfImgFSnrm.getSize(); i++)
													{
														const float n = multiImageFS[i];
														ctfImgFSnrm[i] = n > 0.f ? ctfImgFS[i] / n : 0.f;
														dataImgCorrFS[i] = n > 0.f ? dataImgCorrFS[i] / n : fComplex(0.f, 0.f);
													}

													FFT::inverseFourierTransform(dataImgCorrFS, dataImgDivRS, FFT::Both);

													dataImgDivRS.write(outNrm, binnedPixelSize, write_float16);
													Centering::fftwHalfToHumanFull(ctfImgFSnrm).write(
														outWeightNrm, 1.0 / binnedPixelSize, write_float16);
												}

												if (write_divided)
												{
													BufferedImage<float> dataImgDivRS(s3D, s3D, s3D);
													dataImgDivRS.fill(0.0f);
													if (SNR > 0.0)
													{
														Reconstruction::ctfCorrect3D_Wiener(
															dataImgRS, ctfImgFS, dataImgDivRS,
															1.0 / SNR, inner_thread_num);
													}
													else
													{
														Reconstruction::ctfCorrect3D_heuristic(
															dataImgRS, ctfImgFS, dataImgDivRS,
															0.001, inner_thread_num);
													}

													Reconstruction::taper(dataImgDivRS, taper, do_center, inner_thread_num);
													dataImgDivRS.write(outDiv, binnedPixelSize, write_float16);
												}
											});
										}
									}
								}

								gpu_writer->submitBatch(bm.slot, std::move(write_tasks));

								if (stream_verbosity > 0)
								{
									Log::updateProgress(bm.idx_end);
								}
							};

							int idx = 0;
							int batch_id = 0;
							bool has_inflight = false;
							GpuBatchMeta inflight_meta;

							while (idx < n_active)
							{
								if (shared_abort_flag.load(std::memory_order_relaxed) ||
								    (run_from_GUI && pipeline_control_check_abort_job()))
								{
									shared_abort_flag.store(true, std::memory_order_relaxed);
									break;
								}
								const int slot = batch_id & 1;
								gpu_writer->waitSlot(slot);

								GpuBatchMeta cur_meta;
								cur_meta.slot = slot;
								cur_meta.idx_start = idx;
								cur_meta.part_slice_off.reserve(max_B);

								int b_end = idx;
								int num_slices = 0;
								while (b_end < n_active && (b_end - idx) < max_B)
								{
									const int nv = active_parts[b_end].n_vis;
									if (b_end > idx && (num_slices + nv) > max_S)
									{
										break;
									}
									cur_meta.part_slice_off.push_back(num_slices);
									num_slices += nv;
									b_end++;
								}

								cur_meta.idx_end = b_end;
								cur_meta.B_cur = b_end - idx;

								// Populate pinned host slice descriptor buffer directly (overlapped with
								// GPU execution of inflight batch when opt_mode >= 1)
								fillBatchHostSlices(
									cur_meta.idx_start, cur_meta.B_cur,
									cur_meta.part_slice_off, cur_meta.cone_rot_mats,
									gpu_runner.hostSlicesPtr(slot));

								gpu_runner.submitBatchAsync(slot, cur_meta.B_cur, num_slices);

								if (opt_mode >= 1)
								{
									if (has_inflight)
									{
										completeAndDispatchBatch(inflight_meta);
									}
									inflight_meta = std::move(cur_meta);
									has_inflight = true;
								}
								else
								{
									completeAndDispatchBatch(cur_meta);
								}

								idx = b_end;
								batch_id++;
							}

							if (has_inflight)
							{
								completeAndDispatchBatch(inflight_meta);
							}

							gpu_writer->waitAll();
							if (opt_mode == 0)
							{
								gpu_runner.release();
							}
							relion_tomo::checkPendingSelfCheckError();

							if (stream_verbosity > 0)
							{
								Log::endProgress();
								Log::endSection();
							}
						}
					}
				}
#else
				const bool ran_tomo_on_gpu = false;
#endif // _CUDA_ENABLED

				if (!ran_tomo_on_gpu)
				{
					if (stream_verbosity > 0)
					{
						Log::beginProgress("Extracting particles", (opt_mode >= 1) ? pc : (int)ceil(pc / (double)outer_thread_num));
					}

					BufferedImage<float> proj2d;
					BufferedImage<float> realDoseWeights;
					int cropSize_tomogram = 0;
					std::string outProj;
					if (do_real_subtomo)
					{
						cropSize_tomogram = ROUND(cropSize * binning * tomogram.optics.pixelSize / tomogram_angpix);
						if (cropSize_tomogram % 2 != 0)
						{
							if ((cropSize * binning * tomogram.optics.pixelSize / tomogram_angpix) - cropSize_tomogram >= 0.)
								cropSize_tomogram++;
							else
								cropSize_tomogram--;
						}
						proj2d.resize(cropSize_tomogram, cropSize_tomogram, pc);
						realDoseWeights = tomogram.computeDoseWeight(cropSize_tomogram, tomogram_binning);
						outProj = outDir + "Subtomograms/" + tomogram.name + "/proj2d.mrcs";
					}

					const bool use_packed_cpu = (opt_mode >= 1) && geom_ok_fast && !do_real_subtomo;
					const bool need_real_s2d_cpu = do_gridding_precorrection || do_circle_crop || do_stack2d;
					const bool need_r2c_s2d_cpu = !do_stack2d && (do_gridding_precorrection || do_circle_crop);
					const double crop_boundary_cpu = do_narrow_circle_crop ? static_cast<double>(boundary_box) : 0.0;
					const int w0_cpu = tomogram.stack.xdim;
					const int h0_cpu = tomogram.stack.ydim;
					const int half_s02D = static_cast<int>(s02D / 2);
					const int half_s2D = static_cast<int>(s2D / 2);
					const size_t slice2d_elems = static_cast<size_t>(sh2D) * static_cast<size_t>(s2D);

					std::atomic<int> cpu_done_count(0);
					std::atomic<int> cpu_selfcheck_count(0);

					#pragma omp parallel num_threads(outer_thread_num)
					{
						const int th = omp_get_thread_num();
						RealSubtomoThreadWorkspace real_ws;
						CpuSubtomoThreadWorkspace cpu_ws;
						if (use_packed_cpu)
						{
							cpu_ws.init(
								static_cast<int>(s02D), static_cast<int>(s2D), static_cast<int>(s3D),
								out2D_box, fc,
								do_stack2d, do_ctf, do_circle_precrop,
								need_real_s2d_cpu, need_r2c_s2d_cpu,
								write_combined, write_normalised, write_divided);
						}

						#pragma omp for schedule(dynamic, 1)
						for (int p = 0; p < pc; p++)
						{
							if (stream_verbosity > 0 && th == 0)
							{
								const int prog = (opt_mode >= 1)
									? cpu_done_count.load(std::memory_order_relaxed)
									: p;
								Log::updateProgress(prog);
							}

							const ParticleIndex part_id = particles[t][p];
							const std::string filenameRoot = getOutputFilename(
								part_id, t, particleSet, tomogramSet);

							std::string outCtf;
							std::string outData = (do_stack2d) ? filenameRoot + "_stack2d.mrcs" : filenameRoot + "_data.mrc";
							if (do_real_subtomo)
							{
								outData = filenameRoot + "_subtomo.mrc";
								outCtf = filenameRoot + "_ctf.mrc";
							}
							std::string outWeight = (do_stack2d) ? "" : filenameRoot + "_weights.mrc";
							std::string outCTF = filenameRoot + "_CTF2.mrc";
							std::string outDiv = filenameRoot + "_div.mrc";
							std::string outMulti = filenameRoot + "_multi.mrc";
							std::string outNrm = filenameRoot + "_data_nrm.mrc";
							std::string outWeightNrm = filenameRoot + "_CTF2_nrm.mrc";

							if (only_do_unfinished && ZIO::fileExists(outData))
							{
								cpu_done_count.fetch_add(1, std::memory_order_relaxed);
								continue;
							}

							const std::vector<d3Vector> traj = particleSet.getTrajectoryInPixels(
								part_id, fc, tomogram.centre, tomogram.optics.pixelSize, !apply_offsets);

							std::vector<bool> isVisible;
							if (!tomogram.getVisibilityMinFramesMaxDose(traj, binning * cropSize / 2.0, maxDose, min_frames, isVisible))
							{
								cpu_done_count.fetch_add(1, std::memory_order_relaxed);
								continue;
							}

							if (do_real_subtomo)
							{
								const float sign = flip_value ? -1.f : 1.f;
								if (opt_mode >= 1)
								{
									extractRealSubtomogramsWithWorkspace(
										part_id, recTomo(), tomogram, particleSet, tomogram_angpix, cropSize_tomogram,
										apply_offsets, sign, realDoseWeights, real_ws);

									if (opt_mode == 2 && cpu_selfcheck_count.fetch_add(1, std::memory_order_relaxed) < 2)
									{
										BufferedImage<float> refCtf, refProj;
										BufferedImage<float> refSub = extractRealSubtomogramsWithDose(
											part_id, recTomo(), tomogram, particleSet, tomogram_angpix, cropSize_tomogram,
											apply_offsets, sign, realDoseWeights, refCtf, refProj);
										double r1 = 0., a1 = 0., m1 = 0.;
										double r2 = 0., a2 = 0., m2 = 0.;
										double r3 = 0., a3 = 0., m3 = 0.;
										const bool ok1 = verifyFastVsRefImage(real_ws.resultImg, refSub, 1e-5, r1, a1, m1);
										const bool ok2 = verifyFastVsRefImage(real_ws.ctfImage, refCtf, 1e-5, r2, a2, m2);
										const bool ok3 = verifyFastVsRefImage(real_ws.projImage, refProj, 1e-5, r3, a3, m3);
										if (!ok1 || !ok2 || !ok3)
										{
											std::ostringstream oss;
											oss << "RELION_TOMO_SUBTOMO_OPT=2 self-check FAILED (real_subtomo, tomo="
											    << tomogram.name << ", p=" << p
											    << ", rel_sub=" << r1 << ", rel_ctf=" << r2 << ", rel_proj=" << r3 << ")";
											relion_tomo::reportSelfCheckFailure(oss.str());
										}
									}

									real_ws.resultImg.write(outData, tomogram_angpix, write_float16);
									real_ws.ctfImage.write(outCtf, tomogram_angpix, write_float16);
									NewStackHelper::insertSliceZ(real_ws.projImage, proj2d, p);
								}
								else
								{
									BufferedImage<float> ctfImage, projImage;
									BufferedImage<float> subtomo = extractRealSubtomogramsWithDose(
										part_id, recTomo(), tomogram, particleSet, tomogram_angpix, cropSize_tomogram,
										apply_offsets, sign, realDoseWeights, ctfImage, projImage);

									subtomo.write(outData, tomogram_angpix, write_float16);
									ctfImage.write(outCtf, tomogram_angpix, write_float16);
									NewStackHelper::insertSliceZ(projImage, proj2d, p);
								}
							}
							else if (use_packed_cpu)
							{
								// Collect only visible frames to skip wasted 2D FFTs on zeroed slices
								cpu_ws.vis_frames.clear();
								for (int f = 0; f < fc; f++)
								{
									if (isVisible[f]) cpu_ws.vis_frames.push_back(f);
								}
								const int n_vis = static_cast<int>(cpu_ws.vis_frames.size());

								const int og = particleSet.getOpticsGroup(part_id);
								const BufferedImage<double>* gammaOffset =
									aberrationsCache.hasSymmetrical ? &aberrationsCache.symmetrical[og] : 0;
								const float sign = flip_value ? -1.f : 1.f;
								const d3Vector pos = do_ctf
									? particleSet.getPosition(part_id, tomogram.centre, apply_offsets)
									: d3Vector(0.0, 0.0, 0.0);

								d4Matrix A4;
								if (!do_stack2d)
								{
									d3Matrix A = apply_orientations
										? particleSet.getMatrix3x3(part_id)
										: particleSet.getSubtomogramMatrix(part_id);
									A4 = d4Matrix(A);

									cpu_ws.dataImgFS.fill(fComplex(0.0f, 0.0f));
									cpu_ws.ctfImgFS.fill(0.0f);
									cpu_ws.multiImageFS.fill(0.0f);
								}

								const float bin_f = static_cast<float>(binning);
								const float* tomo_data = tomogram.stack.getData();
								const size_t tomo_slice_elems = static_cast<size_t>(w0_cpu) * static_cast<size_t>(h0_cpu);

								for (int v = 0; v < n_vis; v++)
								{
									const int f = cpu_ws.vis_frames[v];
									const d2Vector center = tomogram.projectPoint(traj[f], f);
									const double isx = std::round(center.x) - static_cast<double>(half_s02D);
									const double isy = std::round(center.y) - static_cast<double>(half_s02D);
									const int ox0 = static_cast<int>(isx);
									const int oy0 = static_cast<int>(isy);
									const float* src_frame = tomo_data + static_cast<size_t>(f) * tomo_slice_elems;

									// 1. Extract s02D x s02D square + optional circle_precrop + center-shift
									if (do_circle_precrop)
									{
										for (int y = 0; y < s02D; y++)
										{
											int yy = y + oy0;
											if (yy < 0) yy = 0;
											else if (yy >= h0_cpu) yy = h0_cpu - 1;
											const float* src_row = src_frame + static_cast<size_t>(yy) * static_cast<size_t>(w0_cpu);
											for (int x = 0; x < s02D; x++)
											{
												int xx = x + ox0;
												if (xx < 0) xx = 0;
												else if (xx >= w0_cpu) xx = w0_cpu - 1;
												cpu_ws.smallSliceRS(x, y) = src_row[xx];
											}
										}
										TomoExtraction::cropCircle(cpu_ws.smallSliceRS, 0, EDGE_FALLOFF, 1);
										for (int y = 0; y < s02D; y++)
										{
											const int sy = (y + half_s02D) % s02D;
											for (int x = 0; x < s02D; x++)
											{
												const int sx = (x + half_s02D) % s02D;
												cpu_ws.fftTempRS0(x, y) = cpu_ws.smallSliceRS(sx, sy);
											}
										}
									}
									else
									{
										for (int y = 0; y < s02D; y++)
										{
											const int sy = (y + half_s02D) % s02D;
											int yy = sy + oy0;
											if (yy < 0) yy = 0;
											else if (yy >= h0_cpu) yy = h0_cpu - 1;
											const float* src_row = src_frame + static_cast<size_t>(yy) * static_cast<size_t>(w0_cpu);
											for (int x = 0; x < s02D; x++)
											{
												const int sx = (x + half_s02D) % s02D;
												int xx = sx + ox0;
												if (xx < 0) xx = 0;
												else if (xx >= w0_cpu) xx = w0_cpu - 1;
												cpu_ws.fftTempRS0(x, y) = src_row[xx];
											}
										}
									}

									// 2. Cached 2D R2C FFT
									FFT::FourierTransform2D_cached(cpu_ws.fftTempRS0, cpu_ws.fftTempFS0, FFT::Both);

									// 3. Fused FourierCrop + /binning + separable 1D FP64 shiftStack
									const double pos_x = (center.x - isx) / binning;
									const double pos_y = (center.y - isy) / binning;
									const double tx = pos_x - static_cast<double>(half_s2D);
									const double ty = pos_y - static_cast<double>(half_s2D);
									const double mx = 2.0 * PI * tx / static_cast<double>(s2D);
									const double my = 2.0 * PI * ty / static_cast<double>(s2D);

									for (int x = 0; x < sh2D; x++)
									{
										const double px = mx * static_cast<double>(x);
										cpu_ws.ex_r[x] = cos(px);
										cpu_ws.ex_i[x] = sin(px);
									}
									for (int y = 0; y < s2D; y++)
									{
										const double yy = (y < half_s2D) ? static_cast<double>(y) : static_cast<double>(y - s2D);
										const double py = my * yy;
										cpu_ws.ey_r[y] = cos(py);
										cpu_ws.ey_i[y] = sin(py);
									}

									for (int y = 0; y < s2D; y++)
									{
										const int src_y = (bin_is_one || y < half_s2D) ? y : (y - static_cast<int>(s2D) + static_cast<int>(s02D));
										const double cy = cpu_ws.ey_r[y];
										const double sy = cpu_ws.ey_i[y];
										for (int x = 0; x < sh2D; x++)
										{
											fComplex in_val = cpu_ws.fftTempFS0(x, src_y);
											if (!bin_is_one)
											{
												in_val /= bin_f;
											}
											const double zr = cpu_ws.ex_r[x] * cy - cpu_ws.ex_i[x] * sy;
											const double zi = cpu_ws.ex_r[x] * sy + cpu_ws.ex_i[x] * cy;
											const fComplex z(static_cast<float>(zr), static_cast<float>(zi));
											cpu_ws.sliceFS(x, y) = z * in_val;
										}
									}

									// 4. CTF + doseWeights + sign
									if (do_ctf)
									{
										CTF ctf = tomogram.getCtf(f, pos);
										ctf.draw(s2D, s2D, binnedPixelSize, gammaOffset, cpu_ws.ctfImg.getData());
										const float* dw_slice = doseWeights.getData() + static_cast<size_t>(f) * slice2d_elems;
										const float* ctf_ptr = cpu_ws.ctfImg.getData();
										fComplex* fs_ptr = cpu_ws.sliceFS.getData();

										if (do_stack2d)
										{
											for (size_t i = 0; i < slice2d_elems; i++)
											{
												const double c = static_cast<double>(ctf_ptr[i]) * static_cast<double>(dw_slice[i]);
												fs_ptr[i] *= sign * c;
											}
										}
										else
										{
											float* w_ptr = cpu_ws.sliceWeight.getData();
											for (size_t i = 0; i < slice2d_elems; i++)
											{
												const double c = static_cast<double>(ctf_ptr[i]) * static_cast<double>(dw_slice[i]);
												fs_ptr[i] *= sign * c;
												w_ptr[i] = static_cast<float>(c * c);
											}
										}
									}
									else
									{
										fComplex* fs_ptr = cpu_ws.sliceFS.getData();
										for (size_t i = 0; i < slice2d_elems; i++)
										{
											fs_ptr[i] *= sign;
										}
										if (!do_stack2d)
										{
											cpu_ws.sliceWeight.fill(1.f);
										}
									}

									// 5. Antisymmetrical aberrations + noise whitening + stack2d /binning
									aberrationsCache.correctObservations(cpu_ws.sliceFS, og);

									if (do_whiten)
									{
										const float* nw_slice = noiseWeights.getData() + static_cast<size_t>(f) * slice2d_elems;
										fComplex* fs_ptr = cpu_ws.sliceFS.getData();
										if (do_stack2d)
										{
											for (size_t i = 0; i < slice2d_elems; i++) fs_ptr[i] *= nw_slice[i];
										}
										else
										{
											float* w_ptr = cpu_ws.sliceWeight.getData();
											for (size_t i = 0; i < slice2d_elems; i++)
											{
												const float nw = nw_slice[i];
												fs_ptr[i] *= nw;
												w_ptr[i] *= nw;
											}
										}
									}

									if (do_stack2d)
									{
										fComplex* fs_ptr = cpu_ws.sliceFS.getData();
										for (size_t i = 0; i < slice2d_elems; i++) fs_ptr[i] /= bin_f;
									}

									// 6. Optional real-space roundtrip (cropCircle / griddingPreCorrect / stack2d)
									if (need_real_s2d_cpu)
									{
										for (int y = 0; y < s2D; y++)
										{
											for (int x = 0; x < sh2D; x++)
											{
												const float mod = (((x + y) & 1) != 0) ? -1.f : 1.f;
												cpu_ws.tempFS2(x, y) = mod * cpu_ws.sliceFS(x, y);
											}
										}
										FFT::inverseFourierTransform2D_cached(cpu_ws.tempFS2, cpu_ws.sliceRS, FFT::Both, false);

										if (do_circle_crop)
										{
											TomoExtraction::cropCircle(cpu_ws.sliceRS, crop_boundary_cpu, 5, 1);
										}
										if (do_gridding_precorrection)
										{
											TomoExtraction::griddingPreCorrect(cpu_ws.sliceRS, boundary_box, 1);
										}

										if (do_stack2d)
										{
											for (int y = 0; y < out2D_box; y++)
											{
												for (int x = 0; x < out2D_box; x++)
												{
													cpu_ws.outStack2d(x, y, v) = cpu_ws.sliceRS(x + boundary_box, y + boundary_box);
												}
											}
										}
										else if (need_r2c_s2d_cpu)
										{
											for (int y = 0; y < s2D; y++)
											{
												const int sy = (y + half_s2D) % s2D;
												for (int x = 0; x < s2D; x++)
												{
													const int sx = (x + half_s2D) % s2D;
													cpu_ws.tempRS2(x, y) = cpu_ws.sliceRS(sx, sy);
												}
											}
											FFT::FourierTransform2D_cached(cpu_ws.tempRS2, cpu_ws.sliceFS, FFT::Both);
										}
									}

									// 7. 3D trilinear scatter directly from visible slice
									if (!do_stack2d)
									{
										d4Matrix projCut = tomogram.projectionMatrices[f];
										projCut(0, 3) += half_s2D - center.x;
										projCut(1, 3) += half_s2D - center.y;
										FourierBackprojection::backprojectSlice_forward_with_multiplicity(
											&xRanges(0, f),
											cpu_ws.sliceFS,
											cpu_ws.sliceWeight,
											(projCut * A4) * relative_box_scale,
											cpu_ws.dataImgFS,
											cpu_ws.ctfImgFS,
											cpu_ws.multiImageFS);
									}
								}

								if (do_stack2d)
								{
									const RawImage<float> out_view(out2D_box, out2D_box, n_vis, cpu_ws.outStack2d.getData());

									if (opt_mode == 2 && cpu_selfcheck_count.fetch_add(1, std::memory_order_relaxed) < 2)
									{
										CpuSubtomoRefResult ref = computeCpuReferenceParticle(
											part_id, tomogram, particleSet, aberrationsCache,
											doseWeights, noiseWeights, xRanges,
											traj, isVisible,
											s02D, s2D, s3D, boxSize, cropSize,
											binning, binnedPixelSize, relative_box_scale,
											flip_value, do_ctf, do_stack2d, do_whiten,
											do_circle_precrop, do_circle_crop, do_narrow_circle_crop,
											do_gridding_precorrection, apply_offsets, apply_orientations);
										double rel = 0., mabs = 0., mref = 0.;
										if (!verifyFastVsRefImage(out_view, ref.stack2d, 1e-4, rel, mabs, mref))
										{
											std::ostringstream oss;
											oss << "RELION_TOMO_SUBTOMO_OPT=2 CPU self-check FAILED (stack2d, tomo="
											    << tomogram.name << ", p=" << p
											    << ", max_rel_err=" << rel << ", max_abs=" << mabs << ")";
											relion_tomo::reportSelfCheckFailure(oss.str());
										}
									}

									if (!do_not_write_any)
									{
										out_view.write(outData, binnedPixelSize, write_float16);
									}
								}
								else
								{
									Centering::shiftInSitu(cpu_ws.dataImgFS);

									float normfft = (float)s2D / ((float)s3D * sqrt((float)(binning)));
									if (fabs(normfft - 1.) > 0.0001)
										cpu_ws.dataImgFS *= normfft;

									FFT::inverseFourierTransform(cpu_ws.dataImgFS, cpu_ws.dataImgRS, FFT::Both);

									if (opt_mode == 2 && cpu_selfcheck_count.fetch_add(1, std::memory_order_relaxed) < 2)
									{
										CpuSubtomoRefResult ref = computeCpuReferenceParticle(
											part_id, tomogram, particleSet, aberrationsCache,
											doseWeights, noiseWeights, xRanges,
											traj, isVisible,
											s02D, s2D, s3D, boxSize, cropSize,
											binning, binnedPixelSize, relative_box_scale,
											flip_value, do_ctf, do_stack2d, do_whiten,
											do_circle_precrop, do_circle_crop, do_narrow_circle_crop,
											do_gridding_precorrection, apply_offsets, apply_orientations);
										double rd = 0., ad = 0., md = 0.;
										double rc = 0., ac = 0., mc = 0.;
										double rm = 0., am = 0., mm = 0.;
										const bool ok_d = verifyFastVsRefImage(cpu_ws.dataImgRS, ref.dataImgRS, 1e-4, rd, ad, md);
										const bool ok_c = verifyFastVsRefImage(cpu_ws.ctfImgFS, ref.ctfImgFS, 1e-4, rc, ac, mc);
										const bool ok_m = verifyFastVsRefImage(cpu_ws.multiImageFS, ref.multiImageFS, 1e-4, rm, am, mm);
										if (!ok_d || !ok_c || !ok_m)
										{
											std::ostringstream oss;
											oss << "RELION_TOMO_SUBTOMO_OPT=2 CPU self-check FAILED (3D, tomo="
											    << tomogram.name << ", p=" << p
											    << ", rel_data=" << rd << ", rel_ctf=" << rc << ", rel_mult=" << rm << ")";
											relion_tomo::reportSelfCheckFailure(oss.str());
										}
									}

									if (do_cone_weight)
									{
										FFT::FourierTransform(cpu_ws.dataImgRS, cpu_ws.dataImgFS);
										d3Matrix R = particleSet.getMatrix3x3(part_id);

										for (int z = 0; z < s3D; z++)
											for (int y = 0; y < s3D; y++)
												for (int x = 0; x < sh3D; x++)
												{
													const d3Vector p0(
														x,
														y < s3D / 2 ? y : y - s3D,
														z < s3D / 2 ? z : z - s3D);
													const d3Vector pt = R * p0;
													const double rho = sqrt(pt.x * pt.x + pt.y * pt.y);
													const double tv = rho / (std::abs(pt.z) * cone_slope + cone_sig0);
													const double m = 1.0 - exp(-0.5 * tv * tv);

													cpu_ws.dataImgFS(x, y, z) *= m;
													cpu_ws.ctfImgFS(x, y, z) *= m;
													cpu_ws.multiImageFS(x, y, z) *= m;
												}

										FFT::inverseFourierTransform(cpu_ws.dataImgFS, cpu_ws.dataImgRS);
									}

									if (do_sum_all)
									{
										std::lock_guard<std::mutex> lk(shared_sum_mutex);
										sum_data += cpu_ws.dataImgRS;
										sum_weights += cpu_ws.ctfImgFS;
									}

									if (!do_not_write_any)
									{
										cpu_ws.dataImgRS.write(outData, binnedPixelSize, write_float16);

										if (write_combined)
										{
											cpu_ws.ctfAndMultiplicity.getSlabRef(0, s3D).copyFrom(cpu_ws.ctfImgFS);
											cpu_ws.ctfAndMultiplicity.getSlabRef(s3D, s3D).copyFrom(cpu_ws.multiImageFS);
											cpu_ws.ctfAndMultiplicity.write(outWeight, 1.0 / binnedPixelSize, write_float16);
										}

										if (write_ctf)
										{
											Centering::fftwHalfToHumanFull(cpu_ws.ctfImgFS).write(outCTF, 1.0 / binnedPixelSize, write_float16);
										}

										if (write_multiplicity)
										{
											Centering::fftwHalfToHumanFull(cpu_ws.multiImageFS).write(outMulti, 1.0 / binnedPixelSize, write_float16);
										}

										if (write_normalised)
										{
											FFT::FourierTransform(cpu_ws.dataImgRS, cpu_ws.dataImgCorrFS, FFT::Both);
											for (long int i = 0; i < cpu_ws.ctfImgFSnrm.getSize(); i++)
											{
												const float n = cpu_ws.multiImageFS[i];
												cpu_ws.ctfImgFSnrm[i] = n > 0.f ? cpu_ws.ctfImgFS[i] / n : 0.f;
												cpu_ws.dataImgCorrFS[i] = n > 0.f ? cpu_ws.dataImgCorrFS[i] / n : fComplex(0.f, 0.f);
											}
											FFT::inverseFourierTransform(cpu_ws.dataImgCorrFS, cpu_ws.dataImgDivRS, FFT::Both);

											cpu_ws.dataImgDivRS.write(outNrm, binnedPixelSize, write_float16);
											Centering::fftwHalfToHumanFull(cpu_ws.ctfImgFSnrm).write(
												outWeightNrm, 1.0 / binnedPixelSize, write_float16);
										}

										if (write_divided)
										{
											cpu_ws.dataImgDivRS.fill(0.0f);
											if (SNR > 0.0)
											{
												Reconstruction::ctfCorrect3D_Wiener(
													cpu_ws.dataImgRS, cpu_ws.ctfImgFS, cpu_ws.dataImgDivRS,
													1.0 / SNR, inner_thread_num);
											}
											else
											{
												Reconstruction::ctfCorrect3D_heuristic(
													cpu_ws.dataImgRS, cpu_ws.ctfImgFS, cpu_ws.dataImgDivRS,
													0.001, inner_thread_num);
											}
											Reconstruction::taper(cpu_ws.dataImgDivRS, taper, do_center, inner_thread_num);
											cpu_ws.dataImgDivRS.write(outDiv, binnedPixelSize, write_float16);
										}
									}
								}
							}
							else
							{
								// Stock CPU extraction path (RELION_TOMO_SUBTOMO_OPT=0 or non-standard geometry)
								std::vector<d4Matrix> projCut(fc);
								std::vector<d4Matrix> projPart;
								if (!do_stack2d) projPart.resize(fc);

								BufferedImage<fComplex> particleStack(sh2D, s2D, fc);
								BufferedImage<float> weightStack;
								if (!do_stack2d) weightStack = BufferedImage<float>(sh2D, s2D, fc);

								TomoExtraction::extractAt3D_Fourier(
									tomogram.stack, s02D, binning, tomogram, traj, isVisible,
									particleStack, projCut, inner_thread_num, do_circle_precrop);

								if (!do_ctf && !do_stack2d) weightStack.fill(1.f);

								const int og = particleSet.getOpticsGroup(part_id);
								const BufferedImage<double>* gammaOffset =
									aberrationsCache.hasSymmetrical ? &aberrationsCache.symmetrical[og] : 0;

								const float sign = flip_value ? -1.f : 1.f;
								const d3Vector pos = do_ctf ? particleSet.getPosition(part_id, tomogram.centre, apply_offsets) : d3Vector(0.0, 0.0, 0.0);
								d4Matrix A4;
								if (!do_stack2d)
								{
									d3Matrix A = apply_orientations ? particleSet.getMatrix3x3(part_id)
									                                : particleSet.getSubtomogramMatrix(part_id);
									A4 = d4Matrix(A);
								}

								for (int f = 0; f < fc; f++)
								{
									if (!isVisible[f]) continue;

									if (!do_stack2d)
									{
										projPart[f] = projCut[f] * A4;
									}

									if (do_ctf)
									{
										CTF ctf = tomogram.getCtf(f, pos);
										BufferedImage<float> ctfImg(sh2D, s2D);
										ctf.draw(s2D, s2D, binnedPixelSize, gammaOffset, &ctfImg(0, 0, 0));

										if (do_stack2d)
										{
											for (int y = 0; y < s2D; y++)
											{
												for (int x = 0; x < sh2D; x++)
												{
													const double c = ctfImg(x, y) * doseWeights(x, y, f);
													particleStack(x, y, f) *= sign * c;
												}
											}
										}
										else
										{
											for (int y = 0; y < s2D; y++)
											{
												for (int x = 0; x < sh2D; x++)
												{
													const double c = ctfImg(x, y) * doseWeights(x, y, f);
													particleStack(x, y, f) *= sign * c;
													weightStack(x, y, f) = c * c;
												}
											}
										}
									}
								}

								if (!do_ctf) particleStack *= sign;

								aberrationsCache.correctObservations(particleStack, og);

								if (do_whiten)
								{
									particleStack *= noiseWeights;
									if (!do_stack2d) weightStack *= noiseWeights;
								}

								if (do_stack2d) particleStack /= (float)binning;

								const int boundary = (boxSize - cropSize) / 2;

								BufferedImage<float> particlesRS;
								if (do_gridding_precorrection || do_circle_crop || do_stack2d)
								{
									particlesRS = NewStackHelper::inverseFourierTransformStack(particleStack);
								}

								if (do_circle_crop)
								{
									const double crop_boundary = do_narrow_circle_crop ? boundary : 0.0;
									TomoExtraction::cropCircle(particlesRS, crop_boundary, 5, inner_thread_num);
								}

								if (do_gridding_precorrection)
								{
									TomoExtraction::griddingPreCorrect(particlesRS, boundary, inner_thread_num);
								}

								if (do_stack2d)
								{
									BufferedImage<float> cropParticlesRS = Padding::unpadCenter2D_full(particlesRS, boundary);
									BufferedImage<float> cropParticlesRS2 = NewStackHelper::getVisibleSlices(cropParticlesRS, isVisible);
									if (!do_not_write_any)
									{
										cropParticlesRS2.write(outData, binnedPixelSize, write_float16);
									}
								}
								else
								{
									if (do_gridding_precorrection || do_circle_crop)
									{
										particleStack = NewStackHelper::FourierTransformStack(particlesRS);
									}

									BufferedImage<fComplex> dataImgFS(sh3D, s3D, s3D);
									dataImgFS.fill(fComplex(0.0, 0.0));

									BufferedImage<float> ctfImgFS(sh3D, s3D, s3D),
										dataImgRS(s3D, s3D, s3D), dataImgDivRS(s3D, s3D, s3D),
										multiImageFS(sh3D, s3D, s3D);

									ctfImgFS.fill(0.0);
									dataImgRS.fill(0.0);
									dataImgDivRS.fill(0.0);

									for (int f = 0; f < fc; f++)
									{
										if (isVisible[f])
										{
											FourierBackprojection::backprojectSlice_forward_with_multiplicity(
												&xRanges(0, f),
												particleStack.getSliceRef(f),
												weightStack.getSliceRef(f),
												projPart[f] * relative_box_scale,
												dataImgFS,
												ctfImgFS,
												multiImageFS);
										}
									}

									Centering::shiftInSitu(dataImgFS);

									float normfft = (float)s2D / ((float)s3D * sqrt((float)(binning)));
									if (fabs(normfft - 1.) > 0.0001)
										dataImgFS *= normfft;

									FFT::inverseFourierTransform(dataImgFS, dataImgRS, FFT::Both);

									if (do_cone_weight)
									{
										FFT::FourierTransform(dataImgRS, dataImgFS);
										d3Matrix R = particleSet.getMatrix3x3(part_id);

										for (int z = 0; z < s3D; z++)
											for (int y = 0; y < s3D; y++)
												for (int x = 0; x < sh3D; x++)
												{
													const d3Vector p0(
														x,
														y < s3D / 2 ? y : y - s3D,
														z < s3D / 2 ? z : z - s3D);
													const d3Vector pt = R * p0;
													const double rho = sqrt(pt.x * pt.x + pt.y * pt.y);
													const double tv = rho / (std::abs(pt.z) * cone_slope + cone_sig0);
													const double m = 1.0 - exp(-0.5 * tv * tv);

													dataImgFS(x, y, z) *= m;
													ctfImgFS(x, y, z) *= m;
													multiImageFS(x, y, z) *= m;
												}

										FFT::inverseFourierTransform(dataImgFS, dataImgRS);
									}

									if (do_sum_all)
									{
										std::lock_guard<std::mutex> lk(shared_sum_mutex);
										sum_data += dataImgRS;
										sum_weights += ctfImgFS;
									}

									if (!do_not_write_any)
									{
										dataImgRS.write(outData, binnedPixelSize, write_float16);

										if (write_combined)
										{
											BufferedImage<float> ctfAndMultiplicity(sh3D, s3D, 2 * s3D);
											ctfAndMultiplicity.getSlabRef(0, s3D).copyFrom(ctfImgFS);
											ctfAndMultiplicity.getSlabRef(s3D, s3D).copyFrom(multiImageFS);
											ctfAndMultiplicity.write(outWeight, 1.0 / binnedPixelSize, write_float16);
										}

										if (write_ctf)
										{
											Centering::fftwHalfToHumanFull(ctfImgFS).write(outCTF, 1.0 / binnedPixelSize, write_float16);
										}

										if (write_multiplicity)
										{
											Centering::fftwHalfToHumanFull(multiImageFS).write(outMulti, 1.0 / binnedPixelSize, write_float16);
										}

										if (write_normalised)
										{
											BufferedImage<float> ctfImgFSnrm = ctfImgFS;
											BufferedImage<fComplex> dataImgCorrFS;

											FFT::FourierTransform(dataImgRS, dataImgCorrFS, FFT::Both);

											for (long int i = 0; i < ctfImgFSnrm.getSize(); i++)
											{
												const float n = multiImageFS[i];
												ctfImgFSnrm[i] = n > 0.f ? ctfImgFS[i] / n : 0.f;
												dataImgCorrFS[i] = n > 0.f ? dataImgCorrFS[i] / n : fComplex(0.f, 0.f);
											}

											FFT::inverseFourierTransform(dataImgCorrFS, dataImgDivRS, FFT::Both);

											dataImgDivRS.write(outNrm, binnedPixelSize, write_float16);
											Centering::fftwHalfToHumanFull(ctfImgFSnrm).write(
												outWeightNrm, 1.0 / binnedPixelSize, write_float16);
										}

										if (write_divided)
										{
											if (SNR > 0.0)
											{
												Reconstruction::ctfCorrect3D_Wiener(
													dataImgRS, ctfImgFS, dataImgDivRS,
													1.0 / SNR, inner_thread_num);
											}
											else
											{
												Reconstruction::ctfCorrect3D_heuristic(
													dataImgRS, ctfImgFS, dataImgDivRS,
													0.001, inner_thread_num);
											}

											Reconstruction::taper(dataImgDivRS, taper, do_center, inner_thread_num);
											dataImgDivRS.write(outDiv, binnedPixelSize, write_float16);
										}
									}
								}
							}

							cpu_done_count.fetch_add(1, std::memory_order_relaxed);
						} // end loop particles p
					} // end omp parallel

					relion_tomo::checkPendingSelfCheckError();

					if (do_real_subtomo) proj2d.write(outProj, tomogram_angpix, write_float16);

					if (stream_verbosity > 0)
					{
						Log::endProgress();
						Log::endSection();
					}
				}
			}

			if (shared_abort_flag.load(std::memory_order_relaxed))
			{
				prefetcher.cancelAndJoinNoThrow();
#ifdef _CUDA_ENABLED
				if (gpu_writer) gpu_writer->waitAllNoThrow();
				gpu_runner.release();
#endif
				if (ram_worker_mult > 1)
				{
					return;
				}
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

			if (onTomoFinished)
			{
				onTomoFinished(cur_pidx);
			}

			if (has_pending_next)
			{
				cur_t = pending_next_t;
				cur_pidx = pending_next_pidx;
				has_pending_next = false;
			}
			else
			{
				if (!pullNext(cur_t, cur_pidx))
				{
					break;
				}
			}
		}

#ifdef _CUDA_ENABLED
		if (gpu_writer) gpu_writer->waitAll();
		gpu_runner.release();
#endif
		prefetcher.cancelAndJoinNoThrow();
	};

#ifdef _CUDA_ENABLED
	// Standalone multi-GPU dispatch: 1 worker thread per requested GPU pulling tomograms atomically
	if (use_gpu && multi_gpu_devs.size() >= 2 && mpi_queue == nullptr)
	{
		std::vector<int> non_empty_tomos;
		non_empty_tomos.reserve(tc);
		for (int tt = 0; tt < tc; tt++)
		{
			if (!particles[tomoIndices[tt]].empty())
			{
				non_empty_tomos.push_back(tomoIndices[tt]);
			}
		}

		const int n_todo = static_cast<int>(non_empty_tomos.size());
		if (n_todo > 1)
		{
			const int num_workers = std::min(static_cast<int>(multi_gpu_devs.size()), n_todo);
			const int per_worker_threads = std::max(1, num_threads / num_workers);

			if (verbosity > 0)
			{
				std::ostringstream oss;
				oss << " + relion_tomo_subtomo standalone multi-GPU enabled across " << num_workers << " devices (";
				for (int w = 0; w < num_workers; w++)
				{
					if (w > 0) oss << ",";
					oss << multi_gpu_devs[w];
				}
				oss << ") for " << n_todo << " tomograms.";
				Log::print(oss.str());
				Log::beginProgress("Processing tomograms", n_todo);
			}

			std::atomic<int> next_idx(0);
			std::atomic<int> completed_count(0);
			std::mutex err_mu;
			std::exception_ptr first_err = nullptr;
			std::vector<std::thread> gpu_workers;
			gpu_workers.reserve(num_workers);

			for (int w = 0; w < num_workers; w++)
			{
				const int dev_id = multi_gpu_devs[w];
				gpu_workers.emplace_back([&, dev_id]() {
					try
					{
						auto pullAtomic = [&](int& out_t, int& out_idx) -> bool {
							const int k = next_idx.fetch_add(1, std::memory_order_relaxed);
							if (k >= n_todo) return false;
							out_t = non_empty_tomos[k];
							out_idx = k;
							return true;
						};
						auto onDone = [&](int) {
							const int done = completed_count.fetch_add(1, std::memory_order_relaxed) + 1;
							if (verbosity > 0)
							{
								std::lock_guard<std::mutex> lk(shared_log_mutex);
								Log::updateProgress(std::min(n_todo, done));
							}
						};
						runTomogramStream(
							pullAtomic,
							onDone,
							n_todo,
							0,
							tomoAsyncIoMode() > 0 && n_todo > num_workers,
							per_worker_threads,
							num_workers,
							true,
							dev_id);
					}
					catch (...)
					{
						std::lock_guard<std::mutex> lk(err_mu);
						if (!first_err) first_err = std::current_exception();
					}
				});
			}

			for (std::thread& th : gpu_workers)
			{
				if (th.joinable()) th.join();
			}

			if (verbosity > 0)
			{
				Log::endProgress();
			}

			if (first_err) std::rethrow_exception(first_err);
			if (shared_abort_flag.load(std::memory_order_relaxed))
			{
				exit(RELION_EXIT_ABORTED);
			}
			return;
		}
		else if (n_todo == 1)
		{
			// Only 1 non-empty tomogram: run directly on first requested GPU without spawning extra threads
			const int dev = relion_tomo::selectTomoGpuDevice(
				ZIO::itoa(multi_gpu_devs[0]), mpi_rank, mpi_size, "relion_tomo_subtomo", verbosity > 0);
			use_gpu = (dev >= 0);
		}
	}
#endif

	// Dynamic MPI work-stealing queue mode (T1: persistent GPU runner + async writer + depth-1 prefetch)
	if (mpi_queue != nullptr)
	{
		const int node_todo = static_cast<int>(mpi_queue->nodeItemCount());
		const bool show_queue_progress = (verbosity > 0 && node_todo > 0);
		if (show_queue_progress)
		{
			Log::beginProgress("Processing tomograms", node_todo);
		}

		auto pullMpi = [&](int& out_t, int& out_q_idx) -> bool {
			while (mpi_queue->next(out_t, &out_q_idx))
			{
				if (out_t >= 0 && static_cast<size_t>(out_t) < particles.size() && !particles[out_t].empty())
				{
					return true;
				}
			}
			return false;
		};
		auto onMpiDone = [&](int q_idx) {
			if (show_queue_progress)
			{
				Log::updateProgress(std::min(node_todo, q_idx + 1));
			}
		};

		const bool use_mpi_prefetch = (tomoAsyncIoMode() > 0 && opt_mode >= 1 && node_todo > 1);
		runTomogramStream(
			pullMpi,
			onMpiDone,
			node_todo,
			0,
			use_mpi_prefetch,
			num_threads,
			1,
			use_gpu,
			-1);

		if (show_queue_progress)
		{
			Log::endProgress();
		}
		return;
	}

	// Static tomogram list mode (non-MPI or MPI balance_mode 0 / 2)
	int next_tt = 0;
	auto pullStatic = [&](int& out_t, int& out_tt) -> bool {
		while (next_tt < tc)
		{
			const int cur = next_tt++;
			const int t = tomoIndices[cur];
			if (!particles[t].empty())
			{
				out_t = t;
				out_tt = cur;
				return true;
			}
		}
		return false;
	};

	const bool use_static_prefetch = (tomoAsyncIoMode() > 0 && tc > 1);
	runTomogramStream(
		pullStatic,
		nullptr,
		tc,
		verbosity,
		use_static_prefetch,
		num_threads,
		1,
		use_gpu,
		-1);
}

BufferedImage<float> SubtomoProgram::cropAndTaper(const BufferedImage<float>& imgFS, int boundary, int num_threads) const
{
	BufferedImage<fComplex> ctfImgFS_complex = FFT::toComplex(imgFS);
	
	BufferedImage<float> ctfImgRS;
	FFT::inverseFourierTransform(ctfImgFS_complex, ctfImgRS);
	
	ctfImgRS = Centering::fftwFullToHumanFull(ctfImgRS);
	ctfImgRS = Padding::unpadCenter3D_full(ctfImgRS, boundary);

    Reconstruction::GaussEnvelope(ctfImgRS, env_sigma, do_center, num_threads);
	Reconstruction::taper(ctfImgRS, taper, do_center, num_threads);
	
	BufferedImage<float> ctfImgRS_cent = Centering::humanFullToFftwFull(ctfImgRS);
	
	FFT::FourierTransform(ctfImgRS_cent, ctfImgFS_complex);
	
	return FFT::toReal(ctfImgFS_complex);
}
