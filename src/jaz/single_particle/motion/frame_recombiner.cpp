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

#include "frame_recombiner.h"
#include "motion_refiner.h"
#include "motion_estimator.h"
#include "motion_helper.h"

#include <src/mpi.h>
#include <src/ctf.h>
#include <src/acc/settings.h>
#include <src/float16.h>
#include <src/fftw_plan_cache.h>
#include <src/mrcs_writer.h>
#include <src/async_stack_flusher.h>
#include <src/jaz/single_particle/micrograph_handler.h>
#include <src/jaz/single_particle/movie_loader.h>
#include <src/jaz/single_particle/spa_extraction.h>
#include <src/jaz/single_particle/obs_model.h>
#include <src/jaz/single_particle/stack_helper.h>
#include <src/jaz/single_particle/vtk_helper.h>
#include <src/jaz/single_particle/damage_helper.h>
#include <src/jaz/single_particle/image_log.h>
#include <src/jaz/single_particle/img_proc/filter_helper.h>
#include <src/jaz/image/translation.h>
#include <src/jaz/image/padding.h>
#include <src/jaz/math/fft.h>
#include <src/jaz/util/zio.h>
#include <src/filename.h>

#ifdef _CUDA_ENABLED
#include <src/acc/cuda/cuda_motion_refine.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>

using namespace gravis;

namespace
{
inline bool isRecombMpiActive()
{
	int inited = 0, finalized = 0;
	MPI_Initialized(&inited);
	if (inited) MPI_Finalized(&finalized);
	return (inited && !finalized);
}

inline void abortRecombJobCleanly()
{
	if (isRecombMpiActive())
		MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
	else
		exit(RELION_EXIT_ABORTED);
}
} // anonymous namespace

FrameRecombiner::FrameRecombiner()
	: mpi_rank(0),
	  mpi_size(1),
	  do_gpu(false),
	  gpu_dev_id(-1),
	  min_free_gpu_bytes(0),
	  gpu_disabled_after_fail(false),
	  gpu_ctx_sqMg(0),
	  gpu_ctx_s_out(0),
	  gpu_ctx_out_size(0),
	  gpu_ctx_fc(0),
	  gpu_batch_p(0),
	  gpu_max_pc(0)
#ifdef _CUDA_ENABLED
	  , gpu_ctx(NULL)
#endif
{}

FrameRecombiner::~FrameRecombiner()
{
	releaseGpu();
}

void FrameRecombiner::configureGpu(bool do_gpu_in, int gpu_dev_id_in, size_t min_free_gpu_bytes_in)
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

void FrameRecombiner::releaseGpu()
{
#ifdef _CUDA_ENABLED
	if (gpu_ctx != NULL)
	{
		cudaMotionPass2Destroy(gpu_ctx);
		gpu_ctx = NULL;
	}
#endif
	gpu_ctx_sqMg = 0;
	gpu_ctx_s_out = 0;
	gpu_ctx_out_size = 0;
	gpu_ctx_fc = 0;
	gpu_batch_p = 0;
	gpu_max_pc = 0;
}

void FrameRecombiner::read(IOParser& parser, int argc, char* argv[])
{
	parser.addSection("Combine frames options");

	doCombineFrames = parser.checkOption("--combine_frames", "Combine movie frames into polished particles.");
	write_float16  = parser.checkOption("--float16", "Write in half-precision 16 bit floating point numbers (MRC mode 12), instead of 32 bit (MRC mode 0).");
	scale_arg = textToInteger(parser.getOption("--scale", "Re-scale the particles to this size (by default read from particles star file)", "-1"));
	box_arg = textToInteger(parser.getOption("--window", "Re-window the particles to this size (in movie-pixels; by default read from particles star file)", "-1"));
	crop_arg = textToInteger(parser.getOption("--crop", "Crop the scaled particles to this size after CTF pre-multiplication", "-1"));
	do_ctf_multiply = parser.checkOption("--ctf_multiply", "Premultiply by CTF.");
	k0a = textToDouble(parser.getOption("--bfac_minfreq", "Min. frequency used in B-factor fit [Angst]", "20"));
	k1a = textToDouble(parser.getOption("--bfac_maxfreq", "Max. frequency used in B-factor fit [Angst]", "-1"));
	bfacFn = parser.getOption("--bfactors", "A .star file with external B/k-factors", "");
	bfac_diag = parser.checkOption("--diag_bfactor", "Write out B/k-factor diagnostic data");
	suffix = parser.getOption("--suffix", "Add this suffix to shiny MRCS and STAR files", "");
	recomb_workers = textToInteger(parser.getOption("--recomb_workers", "CPU engine: concurrent movies per rank in frame recombination (-1 = same as --mg_workers, 0 = auto, 1 = off)", "-1"));

	do_recenter = parser.checkOption("--recenter", "Re-center particle according to rlnOriginX/Y in --reextract_data_star STAR file");
	recenter_x = textToFloat(parser.getOption("--recenter_x", "X-coordinate (in pixel inside the reference) to recenter re-extracted data on", "0."));
	recenter_y = textToFloat(parser.getOption("--recenter_y", "Y-coordinate (in pixel inside the reference) to recenter re-extracted data on", "0."));
	recenter_z = textToFloat(parser.getOption("--recenter_z", "Z-coordinate (in pixel inside the reference) to recenter re-extracted data on", "0."));

	if (box_arg > 0 || scale_arg > 0)
	{
		std::cerr << "WARNING: Changing the box size (--window and/or --scale) might "
		          << "invalidate the current particle offsets.\nPlease remember to "
		          << "run relion_refine again." << std::endl;
	}

	if (box_arg > 0 && box_arg % 2 != 0)
	{
		REPORT_ERROR_STR("The window size (--window) has to be an even number.\n");
	}

	if (scale_arg > 0 && scale_arg % 2 != 0)
	{
		REPORT_ERROR_STR("The rescaled window size (--scale) has to be an even number.\n");
	}

	if (crop_arg > 0 && !do_ctf_multiply)
	{
		REPORT_ERROR("--crop is meaningless without --ctf_multiply");
	}

	if (box_arg > 0 && box_arg % 2 != 0)
	{
		REPORT_ERROR("--window must be an even number");
	}

	if (scale_arg > 0 && scale_arg % 2 != 0)
	{
		REPORT_ERROR("--scale must be an even number");
	}

	if (crop_arg > 0 && crop_arg % 2 != 0)
	{
		REPORT_ERROR("--crop must be an even number");
	}
}

void FrameRecombiner::init(
	const std::vector<MetaDataTable>& allMdts,
	int verb, int s_ref, int fc, double maxFreq, double angpix_ref,
	int nr_omp_threads, std::string outPath, bool debug,
	ReferenceMap* reference,
	ObservationModel* obsModel,
	MicrographHandler* micrographHandler,
	int mpi_rank_in,
	int mpi_size_in,
	const MotionEstimator* motionEst)
{
	this->verb = verb;
	this->s_ref = s_ref;
	this->sh_ref = s_ref/2 + 1;
	this->fc = fc;
	this->nr_omp_threads = nr_omp_threads;
	this->outPath = outPath;
	this->debug = debug;
	this->reference = reference;
	this->obsModel = obsModel;
	this->micrographHandler = micrographHandler;
	this->angpix_ref = angpix_ref;
	this->maxFreq = maxFreq;
	this->mpi_rank = mpi_rank_in;
	this->mpi_size = std::max(1, mpi_size_in);

	const int nog = obsModel->numberOfOpticsGroups();

	s_mov.resize(nog);
	s_out.resize(nog);
	sh_out.resize(nog);
	angpix_out.resize(nog);
	data_angpix.resize(nog);
	freqWeights.resize(nog);

	const double angpix_mov = micrographHandler->movie_angpix;

	for (int og = 0; og < nog; og++)
	{
		if (box_arg > 0) s_mov[og] = box_arg;
		else s_mov[og] = 2 * (int)(0.5 * s_ref * angpix_ref / angpix_mov + 0.5);

		if (scale_arg > 0)
		{
			s_out[og] = scale_arg;
			angpix_out[og] = angpix_mov * s_mov[og] / (double) scale_arg;
		}
		else
		{
			s_out[og] = 2 * (int)(0.5 * s_mov[og] * angpix_mov / angpix_ref + 0.5);
			angpix_out[og] = angpix_ref;
		}

		sh_out[og] = s_out[og]/2 + 1;
		data_angpix[og] = obsModel->getPixelSize(og);

		if (debug)
		{
			std::cout << "optics group " << og << "\n";
			std::cout << "s_out: " << s_out[og] << "\n";
			std::cout << "s_mov: " << s_mov[og] << "\n";
			std::cout << "angpix_out: " << angpix_out[og] << "\n";
			std::cout << "data_angpix: " << data_angpix[og] << "\n";
		}

		if (s_out[og] > s_mov[og])
		{
			REPORT_ERROR_STR("Images can only be scaled down, not up!\n"
			                 << "You are trying to extract squares of size " << s_mov[og] << " px from the movies and "
			                 << "scale them up to " << s_out[og] << " px\n");
		}
	}

	// Either calculate weights from FCC (in-RAM MPI_Reduce + rank-0-only disk fallback & write + MPI_Bcast)
	// or from user-provided B-factors
	const bool hasBfacs = (bfacFn != "");

	if (!hasBfacs)
	{
		const size_t n_mgs = allMdts.size();
		const size_t n_fcc = static_cast<size_t>(std::max(0, this->fc)) * static_cast<size_t>(std::max(0, this->sh_ref));
		const bool use_mpi = (mpi_size > 1 && isRecombMpiActive());

		std::vector<double> local_data(n_fcc, 0.0), local_wgh0(n_fcc, 0.0), local_wgh1(n_fcc, 0.0);
		std::vector<unsigned char> local_inc(n_mgs, 0);

		if (motionEst != NULL && motionEst->hasRamFcc() &&
		    motionEst->getRamFccShRef() == this->sh_ref &&
		    motionEst->getRamFccFc() == this->fc)
		{
			local_data = motionEst->getRamFccData();
			local_wgh0 = motionEst->getRamFccWgh0();
			local_wgh1 = motionEst->getRamFccWgh1();
			const std::set<std::string>& roots = motionEst->getRamFccRoots();
			for (size_t g = 0; g < n_mgs; g++)
			{
				FileName fn_root = MotionRefiner::getOutputFileNameRoot(outPath, allMdts[g]);
				if (roots.count(fn_root) > 0)
					local_inc[g] = 1;
			}
		}

		std::vector<double> global_data, global_wgh0, global_wgh1;
		std::vector<unsigned char> global_inc;

		if (use_mpi)
		{
			if (mpi_rank == 0)
			{
				global_data.assign(n_fcc, 0.0);
				global_wgh0.assign(n_fcc, 0.0);
				global_wgh1.assign(n_fcc, 0.0);
				global_inc.assign(n_mgs, 0);
			}
			if (n_fcc > 0)
			{
				MPI_Reduce(local_data.data(), mpi_rank == 0 ? global_data.data() : NULL,
				           static_cast<int>(n_fcc), MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
				MPI_Reduce(local_wgh0.data(), mpi_rank == 0 ? global_wgh0.data() : NULL,
				           static_cast<int>(n_fcc), MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
				MPI_Reduce(local_wgh1.data(), mpi_rank == 0 ? global_wgh1.data() : NULL,
				           static_cast<int>(n_fcc), MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
			}
			if (n_mgs > 0)
			{
				MPI_Reduce(local_inc.data(), mpi_rank == 0 ? global_inc.data() : NULL,
				           static_cast<int>(n_mgs), MPI_UNSIGNED_CHAR, MPI_MAX, 0, MPI_COMM_WORLD);
			}
		}
		else
		{
			global_data = std::move(local_data);
			global_wgh0 = std::move(local_wgh0);
			global_wgh1 = std::move(local_wgh1);
			global_inc  = std::move(local_inc);
		}

		int hdr_bcast[3] = { this->sh_ref, this->s_ref, this->fc };
		std::vector<double> bk_flat;

		// Rank 0 ONLY reads any missing disk FCCs (e.g. from --only_do_unfinished), fits B/k, and writes outputs!
		if (mpi_rank == 0)
		{
			if (debug && verb > 0)
			{
				std::cout << " + Summing up FCCs..." << std::endl;
			}

			bool has_ram_any = false;
			for (size_t g = 0; g < n_mgs; g++)
			{
				if (global_inc[g]) { has_ram_any = true; break; }
			}

			Image<RFLOAT> fccData(this->sh_ref, this->fc);
			Image<RFLOAT> fccWgh0(this->sh_ref, this->fc);
			Image<RFLOAT> fccWgh1(this->sh_ref, this->fc);
			fccData.data.initZeros();
			fccWgh0.data.initZeros();
			fccWgh1.data.initZeros();

			bool first_dim = !has_ram_any;
			if (has_ram_any)
			{
				for (int y = 0; y < this->fc; y++)
				for (int x = 0; x < this->sh_ref; x++)
				{
					const size_t k = static_cast<size_t>(y) * static_cast<size_t>(this->sh_ref) + static_cast<size_t>(x);
					fccData(y, x) = global_data[k];
					fccWgh0(y, x) = global_wgh0[k];
					fccWgh1(y, x) = global_wgh1[k];
				}
			}

			Image<RFLOAT> fccDataMg, fccWgh0Mg, fccWgh1Mg;
			for (size_t g = 0; g < n_mgs; g++)
			{
				if (global_inc[g]) continue;

				FileName fn_root = MotionRefiner::getOutputFileNameRoot(outPath, allMdts[g]);
				if (!( exists(fn_root + "_FCC_cc.mrc")
					&& exists(fn_root + "_FCC_w0.mrc")
					&& exists(fn_root + "_FCC_w1.mrc")))
				{
					continue;
				}

				fccDataMg.read(fn_root + "_FCC_cc.mrc");
				fccWgh0Mg.read(fn_root + "_FCC_w0.mrc");
				fccWgh1Mg.read(fn_root + "_FCC_w1.mrc");

				if (first_dim)
				{
					this->sh_ref = fccDataMg.data.xdim;
					this->s_ref  = 2 * (this->sh_ref - 1);
					this->fc     = fccDataMg.data.ydim;

					fccData = Image<RFLOAT>(this->sh_ref, this->fc);
					fccWgh0 = Image<RFLOAT>(this->sh_ref, this->fc);
					fccWgh1 = Image<RFLOAT>(this->sh_ref, this->fc);
					fccData.data.initZeros();
					fccWgh0.data.initZeros();
					fccWgh1.data.initZeros();
					first_dim = false;
				}

				const int y_lim = std::min<int>(this->fc, fccDataMg.data.ydim);
				const int x_lim = std::min<int>(this->sh_ref, fccDataMg.data.xdim);
				for (int y = 0; y < y_lim; y++)
				for (int x = 0; x < x_lim; x++)
				{
					if (fccDataMg(y, x) == fccDataMg(y, x)) fccData(y, x) += fccDataMg(y, x);
					if (fccWgh0Mg(y, x) == fccWgh0Mg(y, x)) fccWgh0(y, x) += fccWgh0Mg(y, x);
					if (fccWgh1Mg(y, x) == fccWgh1Mg(y, x)) fccWgh1(y, x) += fccWgh1Mg(y, x);
				}
			}

			Image<RFLOAT> fcc(this->sh_ref, this->fc);
			for (int y = 0; y < this->fc; y++)
			for (int x = 0; x < this->sh_ref; x++)
			{
				const double wgh = sqrt(fccWgh0(y, x) * fccWgh1(y, x));
				fcc(y, x) = (wgh > 0.0) ? (fccData(y, x) / wgh) : 0.0;
			}

			if (debug) std::cout << "done\n";

			k0 = (int) reference->angToPix(k0a);
			if (!outerFreqKnown())
			{
				k1a = maxFreq;
			}
			k1 = (int) reference->angToPix(k1a);

			if (verb > 0)
			{
				std::cout << " + Fitting B/k-factors using FCCs from all particles between " << k0 << " and " << k1 << " pixels, or "
				          << k0a << " and " << k1a << " Angstrom ..." << std::endl;
			}

			std::pair<std::vector<d2Vector>, std::vector<double>> bkFacs = DamageHelper::fitBkFactors(fcc, k0, k1);

			const double cf = 8.0 * angpix_ref * angpix_ref * this->sh_ref * this->sh_ref;

			if (bfac_diag)
			{
				mktree(outPath + "/bfacs");

				Image<RFLOAT> bfacFit = DamageHelper::renderBkFit(bkFacs, this->sh_ref, this->fc);
				Image<RFLOAT> bfacFitNoScale = DamageHelper::renderBkFit(bkFacs, this->sh_ref, this->fc, true);

				ImageLog::write(bfacFit, outPath + "/bfacs/glob_Bk-fit");
				ImageLog::write(bfacFitNoScale, outPath + "/bfacs/glob_Bk-fit_noScale");
				ImageLog::write(fcc, outPath + "/bfacs/glob_Bk-data");

				std::ofstream bfacsDat(outPath + "/bfacs/Bfac.dat");
				std::ofstream kfacsDat(outPath + "/bfacs/kfac.dat");

				for (int i = 0; i < this->fc; i++)
				{
					double sig = bkFacs.first[i].x;
					double b = -cf / (sig * sig);

					bfacsDat << i << " " << b << std::endl;
					kfacsDat << i << " " << log(bkFacs.first[i].y) << std::endl;
				}
				bfacsDat.close();
				kfacsDat.close();
			}

			MetaDataTable mdt;
			mdt.setName("perframe_bfactors");
			for (int f = 0; f < this->fc; f++)
			{
				double sig = bkFacs.first[f].x;
				double b = -cf / (sig * sig);
				double k = log(bkFacs.first[f].y);

				mdt.addObject();
				mdt.setValue(EMDL_IMAGE_FRAME_NR, f);
				mdt.setValue(EMDL_POSTPROCESS_BFACTOR, b);
				mdt.setValue(EMDL_POSTPROCESS_GUINIER_FIT_INTERCEPT, k);
			}
			mdt.write(outPath + "/bfactors.star");

			CPlot2D plot2D("Polishing B-factors");
			plot2D.SetXAxisSize(600);
			plot2D.SetYAxisSize(400);
			plot2D.SetDrawLegend(false);
			plot2D.SetXAxisTitle("movie frame");
			plot2D.SetYAxisTitle("B-factor");
			mdt.addToCPlot2D(&plot2D, EMDL_IMAGE_FRAME_NR, EMDL_POSTPROCESS_BFACTOR);
			plot2D.OutputPostScriptPlot(outPath + "bfactors.eps");

			CPlot2D plot2Db("Polishing scale-factors");
			plot2Db.SetXAxisSize(600);
			plot2Db.SetYAxisSize(400);
			plot2Db.SetDrawLegend(false);
			plot2Db.SetXAxisTitle("movie frame");
			plot2Db.SetYAxisTitle("Scale-factor");
			mdt.addToCPlot2D(&plot2Db, EMDL_IMAGE_FRAME_NR, EMDL_POSTPROCESS_GUINIER_FIT_INTERCEPT);
			plot2Db.OutputPostScriptPlot(outPath + "scalefactors.eps");

			hdr_bcast[0] = this->sh_ref;
			hdr_bcast[1] = this->s_ref;
			hdr_bcast[2] = this->fc;
			bk_flat.resize(static_cast<size_t>(this->fc) * 2);
			for (int f = 0; f < this->fc; f++)
			{
				bk_flat[f * 2 + 0] = bkFacs.first[f].x;
				bk_flat[f * 2 + 1] = bkFacs.first[f].y;
			}
		}

		if (use_mpi)
		{
			MPI_Bcast(hdr_bcast, 3, MPI_INT, 0, MPI_COMM_WORLD);
			this->sh_ref = hdr_bcast[0];
			this->s_ref  = hdr_bcast[1];
			this->fc     = hdr_bcast[2];
			if (mpi_rank != 0)
			{
				bk_flat.resize(static_cast<size_t>(this->fc) * 2);
			}
			if (this->fc > 0)
			{
				MPI_Bcast(bk_flat.data(), this->fc * 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
			}
		}

		std::vector<d2Vector> bkFacsFirst(this->fc);
		for (int f = 0; f < this->fc; f++)
		{
			bkFacsFirst[f] = d2Vector(bk_flat[f * 2 + 0], bk_flat[f * 2 + 1]);
		}

		// Every rank computes freqWeights[og] locally preserving the EXACT stock if (s == s_ref) branch!
		for (int og = 0; og < nog; og++)
		{
			std::vector<d2Vector> bkFacsRescaled(this->fc);
			if (s_out[og] == this->s_ref)
			{
				bkFacsRescaled = bkFacsFirst;
			}
			else
			{
				for (int f = 0; f < this->fc; f++)
				{
					bkFacsRescaled[f].x = (s_out[og] * angpix_out[og]) * bkFacsFirst[f].x / (double)(this->s_ref * angpix_ref);
					bkFacsRescaled[f].y = bkFacsFirst[f].y;
				}
			}

			freqWeights[og] = DamageHelper::computeWeights(bkFacsRescaled, sh_out[og]);
		}

		if (bfac_diag && mpi_rank == 0 && nog > 0)
		{
			ImageLog::write(freqWeights[nog - 1], outPath + "/bfacs/freqWeights");
		}
	}
	else
	{
		for (int og = 0; og < nog; og++)
		{
			freqWeights[og] = weightsFromBfacs(allMdts, s_out[og], angpix_out[og]);
		}
	}
}

#ifdef _CUDA_ENABLED
bool FrameRecombiner::ensureGpuPass2Context(int sqMg, int s_out_mg, int out_size)
{
	if (!do_gpu || gpu_dev_id < 0 || gpu_disabled_after_fail)
		return false;
	if (sqMg <= 0 || s_out_mg <= 0 || (s_out_mg % 2) != 0 || out_size <= 0 || out_size > s_out_mg || fc <= 0)
		return false;

	if (gpu_ctx != NULL &&
	    gpu_ctx_sqMg == sqMg &&
	    gpu_ctx_s_out == s_out_mg &&
	    gpu_ctx_out_size == out_size &&
	    gpu_ctx_fc == fc)
	{
		return true;
	}

	releaseGpu();

	const int ogc = obsModel->numberOfOpticsGroups();
	std::vector<CudaMotionOpticsHost> opticsHost(ogc);
	for (int og = 0; og < ogc; og++)
	{
		CudaMotionOpticsHost& oh = opticsHost[og];
		oh.gamma_offset = (do_ctf_multiply && obsModel->hasEvenZernike)
			? obsModel->getGammaOffset(og, s_out_mg).getData() : NULL;
		oh.phase_corr = NULL;
		oh.mtf_img = NULL;
		oh.has_mag = obsModel->hasMagMatrices ? 1 : 0;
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

	CudaMotionPass2Config cfg;
	cfg.gpu_dev_id     = gpu_dev_id;
	cfg.min_free_bytes = min_free_gpu_bytes;
	cfg.sqMg           = sqMg;
	cfg.s_out          = s_out_mg;
	cfg.out_size       = out_size;
	cfg.fc             = fc;

	std::string fail_reason;
	gpu_ctx = cudaMotionPass2Create(
		cfg, opticsHost.data(), ogc,
		gpu_batch_p, gpu_max_pc, fail_reason);

	if (gpu_ctx == NULL)
	{
		if (verb > 0)
		{
			std::cout << " + GPU Pass 2 unavailable (" << fail_reason
			          << "); falling back to multi-threaded CPU." << std::endl;
		}
		gpu_disabled_after_fail = true;
		return false;
	}

	gpu_ctx_sqMg = sqMg;
	gpu_ctx_s_out = s_out_mg;
	gpu_ctx_out_size = out_size;
	gpu_ctx_fc = fc;
	if (verb > 0)
	{
		std::cout << " + GPU Pass 2 (exact FP64) initialized on device " << gpu_dev_id
		          << " (batch_p=" << gpu_batch_p << ", max_pc=" << gpu_max_pc
		          << ", sqMg=" << sqMg << ", s_out=" << s_out_mg << ")." << std::endl;
	}
	return true;
}
#endif

void FrameRecombiner::process(const std::vector<MetaDataTable>& mdts, long g_start, long g_end)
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
	processList(mdts, mg_indices);
}

void FrameRecombiner::validateTracks(
		const std::vector<std::vector<d2Vector>>& priorShift,
		int pc, int fc, const std::string& fn_root)
{
	std::string bad;
	if (static_cast<int>(priorShift.size()) != pc)
	{
		bad = std::to_string(priorShift.size()) + " tracks for " + std::to_string(pc) + " particles";
	}
	for (int p = 0; bad.empty() && p < pc; p++)
	{
		if (static_cast<int>(priorShift[p].size()) < fc)
		{
			bad = "particle " + std::to_string(p + 1) + " has " + std::to_string(priorShift[p].size())
			    + " of " + std::to_string(fc) + " frames";
		}
		for (int f = 0; bad.empty() && f < fc; f++)
		{
			const d2Vector v = priorShift[p][f];
			if (!std::isfinite(v.x) || !std::isfinite(v.y) || std::abs(v.x) > 1e6 || std::abs(v.y) > 1e6)
			{
				bad = "particle " + std::to_string(p + 1) + ", frame " + std::to_string(f + 1)
				    + " has an invalid shift";
			}
		}
	}
	if (!bad.empty())
	{
		REPORT_ERROR("FrameRecombiner: invalid motion tracks in " + fn_root + "_tracks.star: " + bad
		             + ". Delete it (and the FCC files) and re-run the motion fit for this micrograph.");
	}
}

void FrameRecombiner::processList(const std::vector<MetaDataTable>& mdts, const std::vector<long>& mg_indices)
{
	const long my_nr_micrographs = static_cast<long>(mg_indices.size());
	if (my_nr_micrographs <= 0) return;

	// CPU polishing engine: the default CPU path. It also takes over when
	// the opt-in GPU path is unavailable or fails (see below).
	bool cpuEngine = MotionEstimator::cpuEngineEnabled();
	bool gpuWanted = false;
#ifdef _CUDA_ENABLED
	gpuWanted = do_gpu && gpu_dev_id >= 0 && !gpu_disabled_after_fail;
#endif
	if (!gpuWanted && cpuEngine)
	{
		if (processListCpu(mdts, mg_indices))
			return;
		cpuEngine = false;
	}

	int barstep = 1;
	const RFLOAT ref_angpix = reference->angpix;
	const RFLOAT coords_angpix = micrographHandler->coords_angpix;

	if (verb > 0)
	{
		std::cout << " + Combining frames for micrographs ... " << std::endl;
		init_progress_bar(my_nr_micrographs);
		barstep = XMIPP_MAX(1, my_nr_micrographs / 60);
	}

	const bool use_prefetch = (!micrographHandler->saveMem && my_nr_micrographs > 1
	                           && MovieLoader::AsyncMoviePrefetcher::getMoviePrefetchMode() > 0);
	MovieLoader::AsyncMoviePrefetcher prefetcher;
	prefetcher.setRamBudget(std::max(1, local_ranks));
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

	const bool use_async_flusher = (relion_io::getLocalStageOutMode() >= 1 && my_nr_micrographs > 1);
	const bool nfs_out = use_async_flusher && relion_cache::isRemotePath(outPath.empty() ? "." : outPath);
	std::unique_ptr<relion_io::AsyncStackFlusher> stack_flusher;
	if (use_async_flusher)
		stack_flusher.reset(new relion_io::AsyncStackFlusher(nfs_out ? 3 : 1));

	int pctot = 0;
	long nr_done = 0;
	FileName prevdir = "";
#ifdef _CUDA_ENABLED
	// Hoisted decoded-frame ring (eliminates multi-GiB mmap/page-fault churn per movie)
	std::vector<std::vector<float>> gpu_batch_frames[2];
#endif

	for (long idx = 0; idx < my_nr_micrographs; idx++)
	{
		const long g = mg_indices[idx];

		if (pipeline_control_check_abort_job())
		{
			prefetcher.stop();
			if (stack_flusher) stack_flusher->shutdownAndJoin();
			abortRecombJobCleanly();
		}

		// Prefetch for idx+1 is enqueued strictly AFTER openMovieStream(idx) calls take(idx)
		// so the worker never evicts ready_ before movie idx consumes it.

		const int pc = mdts[g].numberOfObjects();
		if (pc == 0) continue;

		pctot += pc;

		MetaDataTable mdtOut = mdts[g];

		// optics group representative of this micrograph
		// (only the pixel and box sizes have to be identical)
		const int ogmg = obsModel->getOpticsGroup(mdtOut, 0);

		if (!obsModel->allPixelAndBoxSizesIdentical(mdtOut))
		{
			std::cerr << "WARNING: varying pixel or box sizes detected in "
			          << MotionRefiner::getOutputFileNameRoot(outPath, mdtOut)
			          << " - skipping micrograph." << std::endl;
			continue;
		}

		FileName fn_root = MotionRefiner::getOutputFileNameRoot(outPath, mdtOut);
		FileName newdir = fn_root.beforeLastOf("/");
		if (newdir != prevdir)
		{
			ZIO::makeDir(newdir);
			prevdir = newdir;
		}

		std::vector<std::vector<d2Vector>> priorShift =
			MotionHelper::readTracksInPix(fn_root + "_tracks.star", angpix_out[ogmg]);

		validateTracks(priorShift, pc, fc, fn_root);

		for (int p = 0; p < pc; p++)
		{
			const int og = obsModel->getOpticsGroup(mdtOut, p);

			if (obsModel->getBoxSize(og) != s_out[og])
			{
				obsModel->setBoxSize(og, s_out[og]);
			}
			if (obsModel->getPixelSize(og) != angpix_out[og])
			{
				obsModel->setPixelSize(og, angpix_out[og]);
			}
		}

		if (do_recenter)
		{
			recenterParticles(mdtOut, ref_angpix, coords_angpix);
		}

		const int s_out_mg  = s_out[ogmg];
		const int sh_out_mg = sh_out[ogmg];
		const int out_size  = (crop_arg > 0) ? crop_arg : s_out_mg;
		if (out_size > s_out_mg)
		{
			REPORT_ERROR_STR("FrameRecombiner::process: --crop (" << out_size
			                 << ") cannot exceed output box size (" << s_out_mg << ").");
		}

		const size_t n2d = static_cast<size_t>(s_out_mg) * static_cast<size_t>(sh_out_mg);

		SpaExtraction::ParticleCoordCache coords;
		coords.init(mdtOut, s_out_mg, angpix_out[ogmg],
		            coords_angpix, micrographHandler->movie_angpix, data_angpix[ogmg]);
		const int sqMg = coords.sqMg;

		// Precompute exact integer extraction offsets & residual Fourier shifts for all (p, f)
		const double out_over_mov = angpix_out[ogmg] / micrographHandler->movie_angpix;
		const double mov_over_out = micrographHandler->movie_angpix / angpix_out[ogmg];
		const size_t pf_total = static_cast<size_t>(pc) * static_cast<size_t>(fc);
		std::vector<int> x0_pf(pf_total), y0_pf(pf_total);
		std::vector<double> dxR_pf(pf_total), dyR_pf(pf_total);

		for (int p = 0; p < pc; p++)
		{
			for (int f = 0; f < fc; f++)
			{
				const size_t k = static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f);
				const double dxM = priorShift[p][f].x * out_over_mov;
				const double dyM = priorShift[p][f].y * out_over_mov;
				const int dxI = static_cast<int>(std::round(dxM));
				const int dyI = static_cast<int>(std::round(dyM));
				x0_pf[k]  = coords.x0_base[p] + dxI;
				y0_pf[k]  = coords.y0_base[p] + dyI;
				dxR_pf[k] = (dxM - dxI) * mov_over_out;
				dyR_pf[k] = (dyM - dyI) * mov_over_out;
			}
		}

		// Open movie ONCE (honoring firstFrame + fc, reusing alternating cache or prefetch!)
		MovieLoader::MovieStreamSession session;
		micrographHandler->openMovieStream(
			mdtOut, micrographHandler->firstFrame, fc,
			session, nr_omp_threads, NULL, true,
			use_prefetch ? &prefetcher : NULL);
		enqueuePrefetchFor(idx + 1);

		const std::string stackFn = fn_root + "_shiny" + suffix + ".mrcs";
		const size_t slice_bytes = static_cast<size_t>(out_size) * static_cast<size_t>(out_size)
		                         * (write_float16 ? 2ULL : 4ULL);

		resetCtfScaleForPremultiply(mdtOut, pc);

		bool handled_on_gpu = false;
		bool flushed_async = false;
		bool gpuCtxOk = false;
#ifdef _CUDA_ENABLED
		gpuCtxOk = ensureGpuPass2Context(sqMg, s_out_mg, out_size);
		if (gpuCtxOk && pc <= gpu_max_pc)
		{
			bool gpu_ok = true;

			// Upload/cache freqWeights[ogmg]
			std::vector<double> h_fw_flat(static_cast<size_t>(fc) * n2d);
			for (int f = 0; f < fc; f++)
			{
				const RFLOAT* src = MULTIDIM_ARRAY(freqWeights[ogmg][f].data);
				double* dst = h_fw_flat.data() + static_cast<size_t>(f) * n2d;
				for (size_t k = 0; k < n2d; k++) dst[k] = static_cast<double>(src[k]);
			}
			gpu_ok = cudaMotionPass2SetFreqWeights(gpu_ctx, ogmg, h_fw_flat.data(), fc);

			if (gpu_ok)
				gpu_ok = cudaMotionPass2BeginMicrograph(gpu_ctx, pc);

			if (gpu_ok)
			{
				const int w0 = static_cast<int>(session.getWidth());
				const int h0 = static_cast<int>(session.getHeight());
				const int raw_batch_sz = std::max(1, std::min(session.getBatchSize(), fc));
				const bool async_polish = (getPolishGpuAsyncMode() >= 1);
				const bool overlap_decode = async_polish && !micrographHandler->saveMem
				                         && fc > 1 && nr_omp_threads >= 2;
				const int max_ring_batch = std::max(1, raw_batch_sz / 2);
				const int batch_sz = overlap_decode
					? std::max(1, std::min(std::min(raw_batch_sz, 4), max_ring_batch))
					: raw_batch_sz;
				const int nt_extract = overlap_decode
					? std::max(1, std::min(8, nr_omp_threads / 4))
					: nr_omp_threads;
				const int nt_decode = overlap_decode
					? std::max(1, nr_omp_threads - nt_extract)
					: nr_omp_threads;
				const size_t sq_pix = static_cast<size_t>(sqMg) * static_cast<size_t>(sqMg);
				std::vector<double> h_shifts(static_cast<size_t>(gpu_batch_p) * 2);

				auto feedDecodedBatch = [&](int f0, int cnt, const std::vector<std::vector<float>>& frames)
				{
					for (int bf = 0; bf < cnt && gpu_ok; bf++)
					{
						const int f = f0 + bf;
						const float* frame_ptr = frames[bf].data();

						for (int p0 = 0; p0 < pc && gpu_ok; p0 += gpu_batch_p)
						{
							const int n_p = std::min(gpu_batch_p, pc - p0);
							float* h_pin = cudaMotionPass2AcquirePatchBuf(gpu_ctx);
							if (h_pin == NULL)
							{
								gpu_ok = false;
								break;
							}

							#pragma omp parallel for schedule(static) num_threads(nt_extract) if(nt_extract > 1 && n_p > 1)
							for (int bi = 0; bi < n_p; bi++)
							{
								const int p = p0 + bi;
								const size_t pf = static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f);
								SpaExtraction::extractPatchF32(
									frame_ptr, w0, h0,
									x0_pf[pf], y0_pf[pf], sqMg,
									h_pin + static_cast<size_t>(bi) * sq_pix);
								h_shifts[bi * 2 + 0] = dxR_pf[pf];
								h_shifts[bi * 2 + 1] = dyR_pf[pf];
							}

							if (!cudaMotionPass2AccumFrameBatch(gpu_ctx, f, p0, n_p, h_shifts.data()))
								gpu_ok = false;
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

					const int first_cnt = std::min(batch_sz, fc);
					session.readBatch(0, first_cnt, gpu_batch_frames[cur_buf], nr_omp_threads);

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
			}

			if (gpu_ok)
			{
				session.close();

				const size_t total_stack_bytes = static_cast<size_t>(pc) * slice_bytes;
				const bool do_async_out = (stack_flusher != nullptr && total_stack_bytes <= (256ULL << 20));
				relion_io::MrcsBufferedStackWriter writer;
				relion_io::AsyncStackFlusher::Job async_job;
				double a_min = std::numeric_limits<double>::max();
				double a_max = -std::numeric_limits<double>::max();
				double a_sum = 0.0, a_sum2 = 0.0;
				bool a_has = false;

				if (do_async_out)
				{
					async_job.fn_mrcs = stackFn;
					async_job.nx = out_size;
					async_job.ny = out_size;
					async_job.nz = pc;
					async_job.angpix = angpix_out[ogmg];
					async_job.write_float16 = write_float16;
					async_job.payload.resize(total_stack_bytes);
				}
				else
				{
					writer.open(stackFn, out_size, out_size, angpix_out[ogmg],
					            write_float16, relion_io::MrcsBufferedStackWriter::StatsMode::GLOBAL_STDDEV);
				}

				std::vector<unsigned char> batch_bytes(static_cast<size_t>(gpu_batch_p) * slice_bytes);
				std::vector<CudaMotionSliceStats> batch_stats(gpu_batch_p);
				std::vector<CudaMotionPass2CtfParams> ctf_params(do_ctf_multiply ? gpu_batch_p : 0);

				for (int p0 = 0; p0 < pc && gpu_ok; p0 += gpu_batch_p)
				{
					const int n_p = std::min(gpu_batch_p, pc - p0);

					if (do_ctf_multiply)
					{
						for (int bi = 0; bi < n_p; bi++)
						{
							const int p = p0 + bi;
							const int og = obsModel->getOpticsGroup(mdtOut, p);
							CTF ctf;
							ctf.readByGroup(mdtOut, obsModel, p);
							const double K1 = ctf.getK1();
							CudaMotionPass2CtfParams& cp = ctf_params[bi];
							cp.og_idx = og;
							cp._pad0 = 0;
							cp.K1_Axx = K1 * ctf.getAxx();
							cp.K1_2Axy = 2.0 * K1 * ctf.getAxy();
							cp.K1_Ayy = K1 * ctf.getAyy();
							cp.K2 = ctf.getK2();
							cp.gamma_const = -ctf.getK5() - ctf.getK3();
							cp.K4 = ctf.getK4();
							cp.scale = 1.0;
							cp.dose = ctf.dose;
							cp.inv_s_angpix = 1.0 / (static_cast<double>(s_out[og]) * angpix_out[og]);
						}
					}

					if (!cudaMotionPass2FinalizeBatch(
							gpu_ctx, p0, n_p,
							do_ctf_multiply,
							do_ctf_multiply ? ctf_params.data() : NULL,
							write_float16,
							batch_bytes.data(),
							batch_stats.data()))
					{
						gpu_ok = false;
						break;
					}

					if (do_async_out)
					{
						std::memcpy(
							async_job.payload.data() + static_cast<size_t>(p0) * slice_bytes,
							batch_bytes.data(),
							static_cast<size_t>(n_p) * slice_bytes);
						for (int bi = 0; bi < n_p; bi++)
						{
							if (!a_has) { a_min = batch_stats[bi].min_val; a_max = batch_stats[bi].max_val; a_has = true; }
							else {
								if (batch_stats[bi].min_val < a_min) a_min = batch_stats[bi].min_val;
								if (batch_stats[bi].max_val > a_max) a_max = batch_stats[bi].max_val;
							}
							a_sum += batch_stats[bi].sum_val;
							a_sum2 += batch_stats[bi].sum2_val;
						}
					}
					else
					{
						for (int bi = 0; bi < n_p; bi++)
						{
							relion_io::MrcsBufferedStackWriter::SliceStats st;
							st.min_val = batch_stats[bi].min_val;
							st.max_val = batch_stats[bi].max_val;
							st.sum_val = batch_stats[bi].sum_val;
							st.sum2_val = batch_stats[bi].sum2_val;
							st.slice_std = 0.0;
							writer.appendPreconvertedSlice(batch_bytes.data() + static_cast<size_t>(bi) * slice_bytes, st);
						}
					}
				}

				if (gpu_ok)
				{
					if (do_async_out)
					{
						const double total_pix = static_cast<double>(out_size) * static_cast<double>(out_size) * static_cast<double>(pc);
						if (a_has && total_pix > 0.0)
						{
							async_job.amin = a_min;
							async_job.amax = a_max;
							async_job.amean = a_sum / total_pix;
							double var = a_sum2 / total_pix - async_job.amean * async_job.amean;
							async_job.arms = std::sqrt(var > 0.0 ? var : 0.0);
						}
						for (int p = 0; p < pc; p++)
							mdtOut.setValue(EMDL_IMAGE_NAME, ZIO::itoa(p + 1) + "@" + stackFn, p);
						std::ostringstream oss;
						mdtOut.write(oss);
						async_job.fn_star = fn_root + "_shiny" + suffix + ".star";
						async_job.star_bytes = oss.str();
						stack_flusher->enqueue(std::move(async_job));
						flushed_async = true;
					}
					else
					{
						writer.finalize();
					}
					handled_on_gpu = true;
				}
			}

			if (!handled_on_gpu)
			{
				if (verb > 0)
				{
					std::cout << " + GPU Pass 2 runtime error; falling back to multi-threaded CPU." << std::endl;
				}
				releaseGpu();
				gpu_disabled_after_fail = true;
				session.close();
				// Reopen cleanly for CPU fallback
				micrographHandler->openMovieStream(
					mdtOut, micrographHandler->firstFrame, fc,
					session, nr_omp_threads, NULL, true, NULL);
			}
		}
#endif

		if (!handled_on_gpu && cpuEngine)
		{
			session.close();
			if (!gpuCtxOk || gpu_disabled_after_fail)
			{
				// no usable GPU context: the CPU engine takes all remaining movies
				prefetcher.stop();
				if (verb > 0)
				{
					progress_bar(my_nr_micrographs);
					std::cout << " + GPU Pass 2 unavailable; the CPU engine processes the remaining "
					          << (my_nr_micrographs - idx) << " micrograph(s)." << std::endl;
				}
				releaseGpu();
				gpu_disabled_after_fail = true;
#ifdef _CUDA_ENABLED
				gpu_batch_frames[0].clear();
				gpu_batch_frames[0].shrink_to_fit();
				gpu_batch_frames[1].clear();
				gpu_batch_frames[1].shrink_to_fit();
#endif
				const std::vector<long> rest(mg_indices.begin() + idx, mg_indices.end());
				if (processListCpu(mdts, rest))
					return;
				cpuEngine = false;
				// If fast TIFF CPU engine declined (e.g. EER/MRC), continue on Neon sequential CPU path below
				micrographHandler->openMovieStream(
					mdtOut, micrographHandler->firstFrame, fc,
					session, nr_omp_threads, NULL, true, NULL);
			}
			else
			{
				// this movie only (e.g. more particles than one GPU batch holds)
				const int savedVerb = verb;
				verb = 0;
				const bool didFast = processListCpu(mdts, std::vector<long>(1, g));
				verb = savedVerb;

				if (didFast)
				{
					nr_done++;
					if (verb > 0 && nr_done % barstep == 0)
					{
						progress_bar(nr_done);
					}
					continue;
				}
				micrographHandler->openMovieStream(
					mdtOut, micrographHandler->firstFrame, fc,
					session, nr_omp_threads, NULL, true, NULL);
			}
		}

		if (!handled_on_gpu)
		{
			const int sh_sq = sqMg / 2 + 1;
			const int w0 = static_cast<int>(session.getWidth());
			const int h0 = static_cast<int>(session.getHeight());
			const int batch_sz = std::max(1, std::min(session.getBatchSize(), fc));
			const int half_out = s_out_mg / 2;
			const double twopi_over_s = (2.0 * PI) / static_cast<double>(s_out_mg);

			std::vector<Complex> sumStack(static_cast<size_t>(pc) * n2d, Complex(0.0, 0.0));
			fftw_plan plan_r2c = relion_fftw::AlignedPlanCache2D::getR2C(sqMg, sqMg);

			std::vector<std::vector<float>> batch_frames;

			for (int f0 = 0; f0 < fc; f0 += batch_sz)
			{
				const int cnt = std::min(batch_sz, fc - f0);
				session.readBatch(f0, cnt, batch_frames);

				// Parallelize across particles p = 0..pc-1 (full --j scaling, exclusive sumStack[p] ownership!)
				#pragma omp parallel num_threads(nr_omp_threads) if(nr_omp_threads > 1 && pc > 1)
				{
					relion_fftw::AlignedBuffer<double> real_buf(static_cast<size_t>(sqMg) * static_cast<size_t>(sqMg));
					relion_fftw::AlignedBuffer<fftw_complex> fft_buf(static_cast<size_t>(sqMg) * static_cast<size_t>(sh_sq));
					std::vector<Complex> crop_buf(n2d);
					std::vector<double> cx(sh_out_mg), sx(sh_out_mg);

					double* r_ptr = real_buf.data();
					fftw_complex* c_ptr = fft_buf.data();

					#pragma omp for schedule(static)
					for (int p = 0; p < pc; p++)
					{
						Complex* sum_p = sumStack.data() + static_cast<size_t>(p) * n2d;

						for (int bf = 0; bf < cnt; bf++)
						{
							const int f = f0 + bf;
							const size_t pf = static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f);

							SpaExtraction::extractPatchF64(
								batch_frames[bf].data(), w0, h0,
								x0_pf[pf], y0_pf[pf], sqMg, r_ptr);
							fftw_execute_dft_r2c(plan_r2c, r_ptr, c_ptr);
							SpaExtraction::cropAndNormalizeR2C(c_ptr, sqMg, s_out_mg, crop_buf.data());

							// Fused separable 1D SINCOS shift (NEGATIVE Nyquist -s_out/2, matching translation.h:33)
							// + freqWeights[ogmg][f] accumulation directly into sumStack[p]
							const double twopi_x = twopi_over_s * dxR_pf[pf];
							const double twopi_y = twopi_over_s * dyR_pf[pf];
							for (int x = 0; x < sh_out_mg; x++)
							{
								SINCOS(twopi_x * static_cast<double>(x), &sx[x], &cx[x]);
							}

							const RFLOAT* fw_ptr = MULTIDIM_ARRAY(freqWeights[ogmg][f].data);
							for (int y = 0; y < s_out_mg; y++)
							{
								const int yy = (y < half_out) ? y : (y - s_out_mg);
								double sy, cy;
								SINCOS(twopi_y * static_cast<double>(yy), &sy, &cy);

								const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(sh_out_mg);
								const Complex* src_row = crop_buf.data() + row_off;
								const RFLOAT* fw_row   = fw_ptr + row_off;
								Complex* dst_row       = sum_p + row_off;

								for (int x = 0; x < sh_out_mg; x++)
								{
									const double ca = cx[x] * cy - sx[x] * sy;
									const double sb = sx[x] * cy + cx[x] * sy;
									const double vr = static_cast<double>(src_row[x].real);
									const double vi = static_cast<double>(src_row[x].imag);
									const double sr = ca * vr - sb * vi;
									const double si = ca * vi + sb * vr;
									const double fw = static_cast<double>(fw_row[x]);
									dst_row[x].real += static_cast<RFLOAT>(fw * sr);
									dst_row[x].imag += static_cast<RFLOAT>(fw * si);
								}
							}
						}
					}
				}
			}

			session.close();

			// Parallel finalize (optional single Fctf + exact out_size*sqrt(scale2) + aligned C2R + center crop)
			// streamed into contiguous buffered MrcsBufferedStackWriter(StatsMode::GLOBAL_STDDEV)
			fftw_plan plan_c2r = relion_fftw::AlignedPlanCache2D::getC2R(s_out_mg, s_out_mg);

			relion_io::MrcsBufferedStackWriter writer;
			writer.open(stackFn, out_size, out_size, angpix_out[ogmg],
			            write_float16, relion_io::MrcsBufferedStackWriter::StatsMode::GLOBAL_STDDEV);

			const int chunk_p = std::min(pc, 64);
			std::vector<unsigned char> chunk_bytes(static_cast<size_t>(chunk_p) * slice_bytes);
			std::vector<relion_io::MrcsBufferedStackWriter::SliceStats> chunk_stats(chunk_p);
			const double power_cnt = static_cast<double>(s_out_mg) * static_cast<double>(2 * sh_out_mg - 1) - 1.0;
			const int bx = (s_out_mg - out_size) / 2;
			const int by = (s_out_mg - out_size) / 2;
			const size_t out_npix = static_cast<size_t>(out_size) * static_cast<size_t>(out_size);

			for (int p0 = 0; p0 < pc; p0 += chunk_p)
			{
				const int n_p = std::min(chunk_p, pc - p0);

				#pragma omp parallel num_threads(nr_omp_threads) if(nr_omp_threads > 1 && n_p > 1)
				{
					relion_fftw::AlignedBuffer<fftw_complex> c_in(n2d);
					relion_fftw::AlignedBuffer<double> r_out(static_cast<size_t>(s_out_mg) * static_cast<size_t>(s_out_mg));
					MultidimArray<RFLOAT> ctfImg_xmipp;

					#pragma omp for schedule(static)
					for (int bi = 0; bi < n_p; bi++)
					{
						const int p = p0 + bi;
						const Complex* src_p = sumStack.data() + static_cast<size_t>(p) * n2d;
						fftw_complex* c_ptr = c_in.data();

						if (do_ctf_multiply)
						{
							CTF ctf;
							ctf.readByGroup(mdtOut, obsModel, p);
							ctf.scale = 1.0;
							const int og = obsModel->getOpticsGroup(mdtOut, p);
							ctfImg_xmipp.resizeNoCp(1, 1, s_out[og], sh_out[og]);
							ctf.getFftwImage(
								ctfImg_xmipp, s_out[og], s_out[og], angpix_out[og],
								false, false, false, true, false);
							const RFLOAT* ctf_ptr = MULTIDIM_ARRAY(ctfImg_xmipp);
							for (size_t k = 0; k < n2d; k++)
							{
								const double cv = static_cast<double>(ctf_ptr[k]);
								c_ptr[k][0] = static_cast<double>(src_p[k].real) * cv;
								c_ptr[k][1] = static_cast<double>(src_p[k].imag) * cv;
							}
						}
						else
						{
							for (size_t k = 0; k < n2d; k++)
							{
								c_ptr[k][0] = static_cast<double>(src_p[k].real);
								c_ptr[k][1] = static_cast<double>(src_p[k].imag);
							}
						}

						// Exact match to StackHelper::computePower(sumCopy, false):
						// weight ALL x > 0 (including Nyquist x == sh_out - 1) by 2.0, exclude DC
						double sum_pow = 0.0;
						for (int y = 0; y < s_out_mg; y++)
						{
							const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(sh_out_mg);
							for (int x = 0; x < sh_out_mg; x++)
							{
								if (y == 0 && x == 0) continue;
								const double vr = c_ptr[row_off + x][0];
								const double vi = c_ptr[row_off + x][1];
								sum_pow += ((x > 0) ? 2.0 : 1.0) * (vr * vr + vi * vi);
							}
						}
						const double scale2 = (power_cnt > 0.0) ? (sum_pow / power_cnt) : 0.0;
						const double denom = static_cast<double>(out_size) * std::sqrt(scale2);
						const double inv_norm = (denom > 0.0) ? (1.0 / denom) : 0.0;
						for (size_t k = 0; k < n2d; k++)
						{
							c_ptr[k][0] *= inv_norm;
							c_ptr[k][1] *= inv_norm;
						}

						fftw_execute_dft_c2r(plan_c2r, c_ptr, r_out.data());

						const double* r_ptr = r_out.data();
						double mn = std::numeric_limits<double>::max();
						double mx = -std::numeric_limits<double>::max();
						double s1 = 0.0, s2 = 0.0;

						unsigned char* dst_raw = chunk_bytes.data() + static_cast<size_t>(bi) * slice_bytes;
						if (write_float16)
						{
							uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst_raw);
							for (int y = 0; y < out_size; y++)
							{
								const double* srow = r_ptr + static_cast<size_t>(y + by) * static_cast<size_t>(s_out_mg) + static_cast<size_t>(bx);
								uint16_t* drow = dst16 + static_cast<size_t>(y) * static_cast<size_t>(out_size);
								for (int x = 0; x < out_size; x++)
								{
									const double v = srow[x];
									if (v < mn) mn = v;
									if (v > mx) mx = v;
									s1 += v;
									s2 += v * v;
									drow[x] = float2half(static_cast<float>(v));
								}
							}
						}
						else
						{
							float* dst32 = reinterpret_cast<float*>(dst_raw);
							for (int y = 0; y < out_size; y++)
							{
								const double* srow = r_ptr + static_cast<size_t>(y + by) * static_cast<size_t>(s_out_mg) + static_cast<size_t>(bx);
								float* drow = dst32 + static_cast<size_t>(y) * static_cast<size_t>(out_size);
								for (int x = 0; x < out_size; x++)
								{
									const double v = srow[x];
									if (v < mn) mn = v;
									if (v > mx) mx = v;
									s1 += v;
									s2 += v * v;
									drow[x] = static_cast<float>(v);
								}
							}
						}

						relion_io::MrcsBufferedStackWriter::SliceStats& st = chunk_stats[bi];
						st.min_val = (out_npix > 0) ? mn : 0.0;
						st.max_val = (out_npix > 0) ? mx : 0.0;
						st.sum_val = s1;
						st.sum2_val = s2;
						st.slice_std = 0.0;
					}
				}

				for (int bi = 0; bi < n_p; bi++)
				{
					writer.appendPreconvertedSlice(
						chunk_bytes.data() + static_cast<size_t>(bi) * slice_bytes,
						chunk_stats[bi]);
				}
			}

			writer.finalize();
		}

		// Write _shiny.star atomically strictly AFTER .mrcs finalize/close succeeds!
		// (When flushed_async is true, AsyncStackFlusher already owns both .mrcs and .star.)
		if (!flushed_async)
		{
			for (int p = 0; p < pc; p++)
			{
				mdtOut.setValue(EMDL_IMAGE_NAME, ZIO::itoa(p + 1) + "@" + stackFn, p);
			}
			std::ostringstream oss;
			mdtOut.write(oss);
			const std::string star_str = oss.str();
			relion_io::writeBytesAtomically(
				fn_root + "_shiny" + suffix + ".star",
				star_str.data(), star_str.size());
		}

		nr_done++;

		if (verb > 0 && nr_done % barstep == 0)
		{
			progress_bar(nr_done);
		}
	}

	prefetcher.stop();
	if (stack_flusher)
		stack_flusher->finishAndJoin();

	if (verb > 0)
	{
		progress_bar(my_nr_micrographs);
	}
}

void FrameRecombiner::recenterParticles(
		MetaDataTable& mdtOut,
		RFLOAT ref_angpix,
		RFLOAT coords_angpix)
{
	const int pc = mdtOut.numberOfObjects();
	
	for (int p = 0; p < pc; p++)
	{
		// FIXME: code duplication from preprocess.cpp
		RFLOAT xoff, yoff, xcoord, ycoord;
		Matrix1D<RFLOAT> my_projected_center(3);
		my_projected_center.initZeros();

		mdtOut.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xoff, p); // in A
		mdtOut.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, yoff, p);

		xoff /= ref_angpix; // Now in reference pixels
		yoff /= ref_angpix;

		if (fabs(recenter_x) > 0. || fabs(recenter_y) > 0. || fabs(recenter_z) > 0.)
		{
			RFLOAT rot, tilt, psi;
			mdtOut.getValue(EMDL_ORIENT_ROT, rot, p);
			mdtOut.getValue(EMDL_ORIENT_TILT, tilt, p);
			mdtOut.getValue(EMDL_ORIENT_PSI, psi, p);

			// Project the center-coordinates
			Matrix1D<RFLOAT> my_center(3);
			Matrix2D<RFLOAT> A3D;
			XX(my_center) = recenter_x; // in reference pixels
			YY(my_center) = recenter_y;
			ZZ(my_center) = recenter_z;
			Euler_angles2matrix(rot, tilt, psi, A3D, false);
			my_projected_center = A3D * my_center;
		}

		xoff -= XX(my_projected_center);
		yoff -= YY(my_projected_center);
		xoff = xoff * ref_angpix / coords_angpix; // Now in (possibly binned) micrograph's pixel
		yoff = yoff * ref_angpix / coords_angpix;

		mdtOut.getValue(EMDL_IMAGE_COORD_X, xcoord, p);
		mdtOut.getValue(EMDL_IMAGE_COORD_Y, ycoord, p);

		xcoord -= ROUND(xoff);
		ycoord -= ROUND(yoff);
		xoff -= ROUND(xoff);
		yoff -= ROUND(yoff);
		
		mdtOut.setValue(EMDL_IMAGE_COORD_X, xcoord, p);
		mdtOut.setValue(EMDL_IMAGE_COORD_Y, ycoord, p);

		mdtOut.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, coords_angpix * xoff, p);
		mdtOut.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, coords_angpix * yoff, p);
	}
}

std::vector<Image<RFLOAT>> FrameRecombiner::weightsFromFCC(
		const std::vector<MetaDataTable>& allMdts,
		int s, double angpix, std::string og_name)
{
	if (debug && verb > 0)
	{
		std::cout << " + Summing up FCCs..." << std::endl;
	}

	Image<RFLOAT> fccData, fccWgh0, fccWgh1;
	Image<RFLOAT> fccDataMg, fccWgh0Mg, fccWgh1Mg;

	bool first = true;

	// Compute B/k-factors from all available FCCs (allMdts),
	// even if only a subset of micrographs (chosenMdts) is being recombined.
	// TODO: BUG: og_name is not used.
	for (long g = 0; g < allMdts.size(); g++)
	{
		FileName fn_root = MotionRefiner::getOutputFileNameRoot(outPath, allMdts[g]);

		if (!( exists(fn_root + "_FCC_cc.mrc")
			&& exists(fn_root + "_FCC_w0.mrc")
			&& exists(fn_root + "_FCC_w1.mrc")))
		{
			continue;
		}

		fccDataMg.read(fn_root + "_FCC_cc.mrc");
		fccWgh0Mg.read(fn_root + "_FCC_w0.mrc");
		fccWgh1Mg.read(fn_root + "_FCC_w1.mrc");

		if (first)
		{
			sh_ref = fccDataMg.data.xdim;
			s_ref = 2 * (sh_ref-1);

			fc = fccDataMg.data.ydim;

			fccData = Image<RFLOAT>(sh_ref,fc);
			fccWgh0 = Image<RFLOAT>(sh_ref,fc);
			fccWgh1 = Image<RFLOAT>(sh_ref,fc);

			fccData.data.initZeros();
			fccWgh0.data.initZeros();
			fccWgh1.data.initZeros();

			first = false;
		}

		for (int y = 0; y < fc; y++)
		for (int x = 0; x < sh_ref; x++)
		{
			if (fccDataMg(y,x) == fccDataMg(y,x)) fccData(y,x) += fccDataMg(y,x);
			if (fccWgh0Mg(y,x) == fccWgh0Mg(y,x)) fccWgh0(y,x) += fccWgh0Mg(y,x);
			if (fccWgh1Mg(y,x) == fccWgh1Mg(y,x)) fccWgh1(y,x) += fccWgh1Mg(y,x);
		}
	}

	Image<RFLOAT> fcc(sh_ref,fc);

	for (int y = 0; y < fc; y++)
	for (int x = 0; x < sh_ref; x++)
	{
		const double wgh = sqrt(fccWgh0(y,x) * fccWgh1(y,x));

		if (wgh > 0.0)
		{
			fcc(y,x) = fccData(y,x) / wgh;
		}
		else
		{
			fcc(y,x) = 0.0;
		}
	}

	if (debug) std::cout << "done\n";

	k0 = (int) reference->angToPix(k0a);

	if (!outerFreqKnown())
	{
		k1a = maxFreq;
	}

	k1 = (int) reference->angToPix(k1a);

	if (verb > 0)
	{
		std::cout << " + Fitting B/k-factors for " << og_name << " using FCCs from all particles between " << k0 << " and " << k1 << " pixels, or "
		          << k0a << " and " << k1a << " Angstrom ..." << std::endl;
	}

	std::pair<std::vector<d2Vector>,std::vector<double>> bkFacs = DamageHelper::fitBkFactors(fcc, k0, k1);

	// sigmas (bkFacs[f].x) are given in pixels;
	// rescale if a different box size is to be extracted
	std::vector<d2Vector> bkFacsRescaled(fc);

	if (s == s_ref)
	{
		bkFacsRescaled = bkFacs.first;
	}
	else
	{
		for (int f = 0; f < fc; f++)
		{
			bkFacsRescaled[f].x = (s * angpix) * bkFacs.first[f].x / (double) (s_ref * angpix_ref);
			bkFacsRescaled[f].y = bkFacs.first[f].y;
		}
	}

	const int sh = s/2 + 1;

	std::vector<Image<RFLOAT>> freqWeights;
	freqWeights = DamageHelper::computeWeights(bkFacsRescaled, sh);

	const double cf = 8.0 * angpix_ref * angpix_ref * sh_ref * sh_ref;

	if (bfac_diag)
	{
		mktree(outPath + "/bfacs");

		Image<RFLOAT> bfacFit = DamageHelper::renderBkFit(bkFacs, sh_ref, fc);
		Image<RFLOAT> bfacFitNoScale = DamageHelper::renderBkFit(bkFacs, sh_ref, fc, true);

		ImageLog::write(bfacFit, outPath + "/bfacs/glob_Bk-fit");
		ImageLog::write(bfacFitNoScale, outPath + "/bfacs/glob_Bk-fit_noScale");
		ImageLog::write(fcc, outPath + "/bfacs/glob_Bk-data");
		ImageLog::write(freqWeights, outPath + "/bfacs/freqWeights");

		std::ofstream bfacsDat(outPath + "/bfacs/Bfac.dat");
		std::ofstream kfacsDat(outPath + "/bfacs/kfac.dat");

		for (int i = 0; i < fc; i++)
		{
			double sig = bkFacs.first[i].x;
			double b = -cf/(sig*sig);

			bfacsDat << i << " " << b << std::endl;
			kfacsDat << i << " " << log(bkFacs.first[i].y) << std::endl;
		}

		bfacsDat.close();
		kfacsDat.close();
	}

	MetaDataTable mdt;
	mdt.setName("perframe_bfactors");

	for (int f = 0; f < fc; f++ )
	{
		double sig = bkFacs.first[f].x;
		double b = -cf/(sig*sig);
		double k = log(bkFacs.first[f].y);

		mdt.addObject();
		mdt.setValue(EMDL_IMAGE_FRAME_NR, f);
		mdt.setValue(EMDL_POSTPROCESS_BFACTOR, b);
		mdt.setValue(EMDL_POSTPROCESS_GUINIER_FIT_INTERCEPT, k);
	}

	mdt.write(outPath + "/bfactors.star");

	// Also write out EPS plots of the B-factors and scale factors
	CPlot2D plot2D("Polishing B-factors");
	plot2D.SetXAxisSize(600);
	plot2D.SetYAxisSize(400);
	plot2D.SetDrawLegend(false);
	plot2D.SetXAxisTitle("movie frame");
	plot2D.SetYAxisTitle("B-factor");
	mdt.addToCPlot2D(&plot2D, EMDL_IMAGE_FRAME_NR, EMDL_POSTPROCESS_BFACTOR);
	plot2D.OutputPostScriptPlot(outPath + "bfactors.eps");

	CPlot2D plot2Db("Polishing scale-factors");
	plot2Db.SetXAxisSize(600);
	plot2Db.SetYAxisSize(400);
	plot2Db.SetDrawLegend(false);
	plot2Db.SetXAxisTitle("movie frame");
	plot2Db.SetYAxisTitle("Scale-factor");
	mdt.addToCPlot2D(&plot2Db, EMDL_IMAGE_FRAME_NR, EMDL_POSTPROCESS_GUINIER_FIT_INTERCEPT);
	plot2Db.OutputPostScriptPlot(outPath + "scalefactors.eps");

	return freqWeights;
}

std::vector<Image<RFLOAT>> FrameRecombiner::weightsFromBfacs(
		const std::vector<MetaDataTable>& allMdts,
		int s, double angpix)
{
	const int sh = s/2 + 1;

	// initialization on the first line to avoid copying of return value
	std::vector<Image<RFLOAT>> freqWeights;

	MetaDataTable mdt;
	mdt.read(bfacFn);

	fc = mdt.numberOfObjects();

	std::vector<d2Vector> bkFacs(fc);

	double bfacOff = 0.0;

	for (int f = 0; f < fc; f++)
	{
		double b;
		mdt.getValue(EMDL_POSTPROCESS_BFACTOR, b, f);

		if (b > bfacOff) bfacOff = b;
	}

	const double cf = 8.0 * angpix_ref * angpix_ref * sh * sh;

	for (int f = 0; f < fc; f++)
	{
		double b, k;
		mdt.getValue(EMDL_POSTPROCESS_BFACTOR, b, f);
		mdt.getValue(EMDL_POSTPROCESS_GUINIER_FIT_INTERCEPT, k, f);

		bkFacs[f] = d2Vector(sqrt(-cf/(b-bfacOff-1)), exp(k));
	}

	freqWeights = DamageHelper::computeWeights(bkFacs, sh);

	if (bfac_diag && mpi_rank == 0)
	{
		mktree(outPath + "bfacs");

		std::pair<std::vector<d2Vector>,std::vector<double>> bkFacs2;
		bkFacs2.first = bkFacs;
		bkFacs2.second = std::vector<double>(fc, 1.0);

		Image<RFLOAT> bfacFitNoScale = DamageHelper::renderBkFit(bkFacs2, sh, fc, true);

		ImageLog::write(bfacFitNoScale, outPath + "/bfacs/glob_Bk-fit_noScale");
		ImageLog::write(freqWeights, outPath + "/bfacs/freqWeights");

		std::ofstream bfacsDat(outPath + "/bfacs/Bfac.dat");
		std::ofstream kfacsDat(outPath + "/bfacs/kfac.dat");

		for (int i = 0; i < fc; i++)
		{
			double sig = bkFacs[i].x;
			double b = -cf/(sig*sig);

			bfacsDat << i << " " << b << std::endl;
			kfacsDat << i << " " << log(bkFacs[i].y) << std::endl;
		}

		bfacsDat.close();
		kfacsDat.close();
	}

	return freqWeights;
}

bool FrameRecombiner::doingRecombination()
{
	return doCombineFrames;
}

bool FrameRecombiner::outerFreqKnown()
{
	return k1a > 0.0;
}

std::vector<bool> FrameRecombiner::findUnfinishedJobs(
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

double FrameRecombiner::getOutputPixelSize(int opticsGroup)
{
	return angpix_out[opticsGroup];
}

int FrameRecombiner::getOutputBoxSize(int opticsGroup)
{
	if (crop_arg > 0)
		return crop_arg;
	else
		return s_out[opticsGroup];
}

bool FrameRecombiner::isCtfMultiplied(int opticsGroup)
{
	return do_ctf_multiply;
}

int FrameRecombiner::getVerbosity()
{
	return verb;
}

void FrameRecombiner::setVerbosity(int v)
{
	verb = v;
}

std::string FrameRecombiner::getOutputSuffix()
{
	return suffix;
}

// --ctf_multiply: _rlnCtfScalefactor is cancelled by the noise-RMS normalisation
// of the premultiplied particles; reset it to 1 in the shiny STAR file (shared
// by the GPU, sequential CPU and CPU-engine recombination paths).
void FrameRecombiner::resetCtfScaleForPremultiply(MetaDataTable& mdtOut, int pc) const
{
	if (do_ctf_multiply)
	{
		const bool mdt_has_scale = mdtOut.containsLabel(EMDL_CTF_SCALEFACTOR);
		const bool opt_has_scale = (obsModel != NULL && obsModel->opticsMdt.containsLabel(EMDL_CTF_SCALEFACTOR));
		bool opt_any_non_unit = false;
		if (opt_has_scale)
		{
			const int nog_check = obsModel->opticsMdt.numberOfObjects();
			for (int og = 0; og < nog_check; og++)
			{
				RFLOAT og_sc = 1.0;
				if (obsModel->opticsMdt.getValue(EMDL_CTF_SCALEFACTOR, og_sc, og) && og_sc != 1.0)
				{
					opt_any_non_unit = true;
					break;
				}
			}
		}

		bool any_non_unit_scale = false;
		if (mdt_has_scale || opt_has_scale)
		{
			for (int p = 0; p < pc; p++)
			{
				RFLOAT sc = 1.0;
				if (!mdt_has_scale || !mdtOut.getValue(EMDL_CTF_SCALEFACTOR, sc, p))
				{
					if (opt_has_scale)
					{
						const int og = obsModel->getOpticsGroup(mdtOut, p);
						if (!obsModel->opticsMdt.getValue(EMDL_CTF_SCALEFACTOR, sc, og))
							sc = 1.0;
					}
					else
						sc = 1.0;
				}
				if (std::fabs(static_cast<double>(sc) - 1.0) > 1e-4)
				{
					any_non_unit_scale = true;
					break;
				}
			}
		}

		if (any_non_unit_scale && verb > 0)
		{
			static std::atomic<bool> warned_ctf_mult_scale(false);
			if (!warned_ctf_mult_scale.exchange(true))
			{
				std::cerr << "WARNING: --ctf_multiply detected non-unit _rlnCtfScalefactor values in input particles.\n"
				          << "         Because --ctf_multiply with noise-RMS normalisation cancels scalar _rlnCtfScalefactor\n"
				          << "         in shiny.mrcs while setting rlnCtfDataAreCtfPremultiplied = 1, _rlnCtfScalefactor is\n"
				          << "         reset to 1.0 in shiny.star (and forced to 1.0 during CTF premultiplication) to prevent\n"
				          << "         downstream alpha vs alpha^2 corruption. Re-estimate per-particle scales after polishing if desired."
				          << std::endl;
			}
		}

		if (mdt_has_scale)
		{
			for (int p = 0; p < pc; p++)
			{
				RFLOAT sc = 1.0;
				if (mdtOut.getValue(EMDL_CTF_SCALEFACTOR, sc, p) && sc != 1.0)
				{
					mdtOut.setValue(EMDL_CTF_SCALEFACTOR, static_cast<RFLOAT>(1.0), p);
				}
			}
		}
		else if (opt_any_non_unit)
		{
			// Optics-group table carried a non-unit fallback scale; override uniformly per particle in _shiny.star.
			for (int p = 0; p < pc; p++)
			{
				mdtOut.setValue(EMDL_CTF_SCALEFACTOR, static_cast<RFLOAT>(1.0), p);
			}
		}
	}
}

bool FrameRecombiner::isJobFinished(std::string filenameRoot)
{
	return exists(filenameRoot+"_shiny" + suffix + ".mrcs")
	    && exists(filenameRoot+"_shiny" + suffix + ".star");
}
