// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * CPU polishing engine, frame-recombination driver (relion-opt POL-R1).
 *
 * FrameRecombiner::processListCpu recombines a list of micrographs with K
 * concurrent movie workers inside one MPI rank (--recomb_workers, default:
 * the fitting workers --mg_workers; same --mg_bind placement). Per movie the
 * fast path (M11FitLoader::recombine) decodes frame batches strip-parallel
 * with gain and defect correction, extracts every particle window at its
 * rounded track offset with a single-precision, output-pruned FFT, applies
 * the residual sub-pixel shift and the dose weight, and sums the frames in
 * frame order in double precision. The result does not depend on --j, the
 * worker count or the MPI layout. CTF multiplication, normalisation, inverse
 * FFT, crop and the written files are the stock code. Inputs the fast path
 * does not handle (EER, compressed MRC, non-LZW TIFF, --first_frame > 1)
 * use the stock arithmetic per movie.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 ***************************************************************************/

#include "frame_recombiner.h"
#include "motion_refiner.h"
#include "motion_helper.h"
#include "m11_fit_loader.h"
#include "m11_affinity.h"
#include "m11_omp_error.h"

#include <functional>
#include <src/ctf.h>
#include <src/fftw.h>
#include <src/async_stack_flusher.h>
#include <src/jaz/single_particle/movie_loader.h>
#include <src/fftw_plan_cache.h>
#include <src/float16.h>
#include <src/mrcs_writer.h>
#include <src/pipeline_control.h>
#include <src/jaz/single_particle/micrograph_handler.h>
#include <src/jaz/single_particle/movie_loader.h>
#include <src/jaz/single_particle/spa_extraction.h>
#include <src/jaz/single_particle/obs_model.h>
#include <src/jaz/single_particle/stack_helper.h>
#include <src/jaz/single_particle/parallel_ft.h>
#include <src/jaz/image/translation.h>
#include <src/jaz/image/padding.h>
#include <src/jaz/math/fft.h>
#include <src/jaz/util/zio.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <system_error>
#include <thread>
#include <omp.h>
#include <mpi.h>
#include <sys/resource.h>

using namespace gravis;

namespace
{
	bool r1EnvIs(const char* name, const char* value)
	{
		const char* v = std::getenv(name);
		return v && std::strcmp(v, value) == 0;
	}

	double r1Since(std::chrono::steady_clock::time_point a)
	{
		return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
	}

	// as the sequential recombination loop: abort all MPI ranks (called on the
	// thread that called processListCpu, never on a worker thread)
	void r1AbortJob()
	{
		int inited = 0, finalized = 0;
		MPI_Initialized(&inited);
		if (inited) MPI_Finalized(&finalized);
		if (inited && !finalized)
			MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
		else
			exit(RELION_EXIT_ABORTED);
	}

	double r1CpuSeconds()
	{
		struct rusage ru;
		getrusage(RUSAGE_SELF, &ru);
		return ru.ru_utime.tv_sec + 1e-6 * ru.ru_utime.tv_usec
		     + ru.ru_stime.tv_sec + 1e-6 * ru.ru_stime.tv_usec;
	}
}

void FrameRecombiner::setConcurrency(int mgWorkers, const std::string& mgBind, int localRanks, int localRank)
{
	mg_workers_fit = mgWorkers;
	mg_bind = mgBind;
	local_ranks = localRanks > 0 ? localRanks : 1;
	local_rank = (localRank >= 0 && localRank < local_ranks) ? localRank : 0;
}

bool FrameRecombiner::processListCpu(const std::vector<MetaDataTable>& mdts, const std::vector<long>& mg_indices)
{
	const long my_nr_micrographs = static_cast<long>(mg_indices.size());
	if (my_nr_micrographs <= 0) return true;

	const RFLOAT ref_angpix = reference->angpix;
	const RFLOAT coords_angpix = micrographHandler->coords_angpix;
	const int cpuMode = MotionEstimator::cpuEngineMode();
	const bool exactEnv = r1EnvIs("RELION_M11_EXACT", "1") || r1EnvIs("RELION_M11_STOCK_RNG", "1");

	// exact mode: stock per-movie arithmetic (bitwise = stock --j 1 with
	// RELION_M11_STOCK_RNG=1), still concurrent across movies otherwise
	const bool fast = !(r1EnvIs("RELION_M11_EXACT", "1") || r1EnvIs("RELION_R1_FAST", "0"));

	// Pre-probe the first eligible movie BEFORE mutating obsModel or spawning K > 1 workers!
	// If the fast TIFF path does not apply (4-bit packed TIFF, EER, MRC, --first_frame > 1, etc.),
	// delegate immediately to Neon's sequential streaming path for ZERO serialization regression.
	long firstEligibleG = -1;
	int firstOg = 0;
	long maxPc = 0;
	int maxSOut = 0;
	int maxSqMg = 0;
	for (long idx = 0; idx < my_nr_micrographs; idx++)
	{
		const long g = mg_indices[idx];
		const long pc = mdts[g].numberOfObjects();
		if (pc == 0) continue;
		if (!obsModel->allPixelAndBoxSizesIdentical(mdts[g])) continue;
		const int og0 = obsModel->getOpticsGroup(mdts[g], 0);
		if (firstEligibleG < 0)
		{
			firstEligibleG = g;
			firstOg = og0;
		}
		if (pc > maxPc) maxPc = pc;
		if (s_out[og0] > maxSOut) maxSOut = s_out[og0];
		const int sq = 2 * (int)(0.5 * s_out[og0] * angpix_out[og0] / micrographHandler->movie_angpix + 0.5);
		if (sq > maxSqMg) maxSqMg = sq;
	}

	long probeW = micrographHandler->micrograph_size.x;
	long probeH = micrographHandler->micrograph_size.y;
	bool firstMovieFastOk = false;
	if (fast && firstEligibleG >= 0)
	{
		long pw = 0, ph = 0;
		firstMovieFastOk = M11FitLoader::probeMovieFast(
			mdts[firstEligibleG], *micrographHandler,
			s_out[firstOg], angpix_out[firstOg], fc, true, &pw, &ph);
		if (pw > 0 && ph > 0) { probeW = pw; probeH = ph; }
	}

	if (!firstMovieFastOk && !exactEnv && firstEligibleG >= 0)
	{
		if (verb > 0)
		{
			std::cout << " + CPU engine recombination: movie format/geometry outside fast TIFF path; "
			          << "delegating to Neon sequential streaming (" << nr_omp_threads << " threads)." << std::endl;
		}
		return false;
	}

	// --- workers: --recomb_workers, else the fitting workers (--mg_workers) ---
	int K = recomb_workers;
	if (const char* e = std::getenv("RELION_R1_WORKERS"))
	{
		if (e[0] != '\0') K = std::atoi(e);
	}
	if (K < 0) K = mg_workers_fit;
	K = MotionEstimator::resolveWorkerCount(K, nr_omp_threads, local_ranks, my_nr_micrographs);
	const bool stockRng = r1EnvIs("RELION_M11_STOCK_RNG", "1");
	if (stockRng || micrographHandler->saveMem || !firstMovieFastOk) K = 1;

	// The stock loop checks each movie's optics, then updates the shared
	// optics model per particle. Do both once, in list order, before any
	// worker runs: identical final state, and the per-movie skip decision is
	// taken against the model as the sequential loop saw it (workers must not
	// re-evaluate it against the already-updated model).
	std::vector<char> eligible(my_nr_micrographs, 0);
	bool anyEER = false;
	std::map<std::string, long> roots;
	std::string dupRoot;
	for (long idx = 0; idx < my_nr_micrographs; idx++)
	{
		const long g = mg_indices[idx];
		const int pc = mdts[g].numberOfObjects();
		if (pc == 0) continue;

		if (!obsModel->allPixelAndBoxSizesIdentical(mdts[g]))
		{
			std::cerr << "WARNING: varying pixel or box sizes detected in "
			          << MotionRefiner::getOutputFileNameRoot(outPath, mdts[g])
			          << " - skipping micrograph." << std::endl;
			continue;
		}
		eligible[idx] = 1;

		{
			const int og0 = obsModel->getOpticsGroup(mdts[g], 0);
			if (crop_arg > 0 && crop_arg > s_out[og0])
			{
				REPORT_ERROR_STR("FrameRecombiner::process: --crop (" << crop_arg
				                 << ") cannot exceed output box size (" << s_out[og0] << ").");
			}
		}

		for (int p = 0; p < pc; p++)
		{
			const int og = obsModel->getOpticsGroup(mdts[g], p);
			if (obsModel->getBoxSize(og) != s_out[og]) obsModel->setBoxSize(og, s_out[og]);
			if (obsModel->getPixelSize(og) != angpix_out[og]) obsModel->setPixelSize(og, angpix_out[og]);
		}

		const std::string root = MotionRefiner::getOutputFileNameRoot(outPath, mdts[g]);
		if (!roots.emplace(root, g).second && dupRoot.empty()) dupRoot = root;

		if (!anyEER)
		{
			const FileName mf = micrographHandler->getMovieFilename(mdts[g]);
			anyEER = EERRenderer::isEER(mf);
		}
	}

	// Concurrent movies would write the same stack/STAR (the sequential loop
	// overwrites them in order): keep the serial order.
	if (K > 1 && !dupRoot.empty())
	{
		if (verb > 0)
		{
			std::cerr << "WARNING: CPU engine: several micrographs map to the output root " << dupRoot
			          << "; recombining with one worker." << std::endl;
		}
		K = 1;
	}
	// Automatic EER upsampling/grouping is latched from the first EER movie
	// a handler loads (in movie order): keep one handler.
	if (K > 1 && anyEER && (micrographHandler->eer_upsampling < 0 || micrographHandler->eer_grouping < 0))
	{
		if (verb > 0)
		{
			std::cout << " + CPU engine: EER movies with automatic --eer_upsampling/--eer_grouping: one recombination worker" << std::endl;
		}
		K = 1;
	}
	// Auto-cap K by available per-rank RAM (keeping >=25% headroom)
	if (K > 1 && maxPc > 0)
	{
		MotionEstimator::CpuPolishRamParams rp;
		rp.max_pc = maxPc;
		rp.fc = fc;
		rp.box_s = maxSOut;
		rp.sqMg = maxSqMg;
		rp.frame_w = probeW > 0 ? probeW : 4096;
		rp.frame_h = probeH > 0 ? probeH : 4096;
		rp.crop_radius = 0;
		rp.threads_total = nr_omp_threads;
		rp.is_recombine = true;
		const uint64_t availRam = MovieLoader::getPerRankAvailableRamBytes(local_ranks);
		const int cappedK = MotionEstimator::capWorkersByRamBudget(K, rp, availRam, micrographHandler->saveMem);
		if (cappedK < K)
		{
			if (verb > 0)
			{
				const uint64_t estBytes = MotionEstimator::estimatePerWorkerPeakRamBytes(rp, K);
				std::cout << " + CPU engine recombination: RAM-budget auto-cap reduced recomb_workers from " << K
				          << " to " << cappedK << " (avail=" << (availRam >> 20) << " MiB/rank, est="
				          << (estBytes >> 20) << " MiB/worker)." << std::endl;
			}
			K = cappedK;
		}
	}
	const int Tw = std::max(1, nr_omp_threads / K);

	std::vector<m11::WorkerPlace> placement;
	std::string placeNote = "off";
	{
		std::string bindMode = mg_bind;
		if (const char* e = std::getenv("RELION_POL_MG_BIND"))
		{
			if (e[0] != '\0') bindMode = e;
		}
		const bool bindOff = (bindMode == "off" || bindMode == "0" || bindMode == "none" || bindMode == "false");
		const bool bindForce = (bindMode == "cores" || bindMode == "force");
		if (!bindOff && K > 1)
		{
			placement = m11::planWorkerPlacement(K, Tw, local_ranks, local_rank, bindForce, placeNote);
		}
	}

	const int barstep = XMIPP_MAX(1, my_nr_micrographs / 60);
	if (verb > 0)
	{
		std::cout << " + Combining frames for micrographs ... " << std::endl;
		std::cout << " + CPU engine: recomb_workers=" << K << " (" << Tw << " threads/worker), "
		          << (fast ? "fast path (single-precision transforms)" : "exact path") << std::endl;
		if (K > 1)
		{
			if (placement.empty())
			{
				std::cout << " + CPU engine: worker placement: none (" << placeNote << ")" << std::endl;
			}
			else
			{
				std::cout << " + CPU engine: worker placement (" << placeNote << "):";
				for (size_t w = 0; w < placement.size(); w++)
				{
					std::cout << " w" << w << "=s" << placement[w].socket << ":" << placement[w].cores
					          << "c[" << m11::cpuListString(placement[w].cpus) << "]";
				}
				std::cout << std::endl;
			}
		}
		init_progress_bar(my_nr_micrographs);
	}

	// FFTW plans made by the workers (std::threads) must be single-threaded
	const int savedPlanThreads = FourierTransformer::getFftwPlanThreads();
	FourierTransformer::setFftwPlanThreads(1);

	std::atomic<long> next_idx(0);
	std::atomic<long> nr_done(0), nr_movies(0), nr_particles(0), nr_fast(0);
	std::atomic<bool> abortRequested(false);
	std::atomic<bool> recombSelfChecked(false);
	std::mutex io_mutex, stat_mutex, stockMutex;
	const int Kw = K;
	const bool use_async_flusher = (relion_io::getLocalStageOutMode() >= 1 && my_nr_micrographs > 1);
	const bool nfs_out = use_async_flusher && relion_cache::isRemotePath(outPath.empty() ? "." : outPath);
	std::unique_ptr<relion_io::AsyncStackFlusher> stack_flusher;
	if (use_async_flusher)
		stack_flusher.reset(new relion_io::AsyncStackFlusher(nfs_out ? 3 : 1));
	double sDecode = 0, sDefect = 0, sExtract = 0, sSum = 0, sStock = 0, sFinal = 0, sWrite = 0;
	const auto tLoop0 = std::chrono::steady_clock::now();
	const double cpu0 = r1CpuSeconds();

	auto processOne = [&](long idx, MicrographHandler& mh, M11FitLoader& loader,
	                      std::vector<ParFourierTransformer>& fts, FileName& prevdir,
	                      MovieLoader::AsyncMoviePrefetcher* prefetcher = NULL,
	                      const std::function<void(long)>* onMovieOpened = NULL)
	{
		if (abortRequested.load()) return;
		if (pipeline_control_check_abort_job())
		{
			// stop handing out movies; the job is aborted after the join
			abortRequested.store(true);
			next_idx.store(my_nr_micrographs);
			return;
		}

		const long g = mg_indices[idx];
		const int pc = mdts[g].numberOfObjects();
		if (pc == 0) return;

		// decision taken in the prepass (see above)
		if (!eligible[idx]) return;

		MetaDataTable mdtOut = mdts[g];
		const int ogmg = obsModel->getOpticsGroup(mdtOut, 0);

		FileName fn_root = MotionRefiner::getOutputFileNameRoot(outPath, mdtOut);
		{
			FileName newdir = fn_root.beforeLastOf("/");
			if (newdir != prevdir)
			{
				std::lock_guard<std::mutex> lock(io_mutex);
				ZIO::makeDir(newdir);
				prevdir = newdir;
			}
		}

		std::vector<std::vector<d2Vector>> priorShift =
			MotionHelper::readTracksInPix(fn_root + "_tracks.star", angpix_out[ogmg]);

		validateTracks(priorShift, pc, fc, fn_root);

		const std::string movieFn = mh.getMovieFilename(mdtOut);
		const bool readAtOnce = CompressedMRCReader::isCompressedMRC(movieFn);

		if (do_recenter)
		{
			recenterParticles(mdtOut, ref_angpix, coords_angpix);
		}

		resetCtfScaleForPremultiply(mdtOut, pc);

		const int out_size = crop_arg > 0 ? crop_arg : s_out[ogmg];

		BufferedImage<Complex> sumStack;
		bool done = false;
		double dDec = 0, dDef = 0, dExt = 0, dSum = 0, dStock = 0;

		if (fast && !readAtOnce)
		{
			try
			{
				done = loader.recombine(mdtOut, mh, s_out[ogmg], angpix_out[ogmg], data_angpix[ogmg],
				                        Tw, priorShift, freqWeights[ogmg], sumStack);
			}
			catch (const RelionError&)
			{
				// unreadable on the fast reader: the stock reader below
				// reports (and stops the job) exactly as before
				done = false;
			}
			if (done)
			{
				dDec = loader.tRDecode; dDef = loader.tRDefect;
				dExt = loader.tRExtract; dSum = loader.tRSum;
				nr_fast.fetch_add(1);
				if (mh.saveMem || loader.decodedFramesBytes() >= (64ULL << 20))
				{
					loader.releaseFrames();
				}

				// RELION_POLISH_CPU_ENGINE=2: verify fast recombination sumStack against
				// exact Neon FP64 recombination on the first eligible movie.
				if (cpuMode == 2 && !recombSelfChecked.exchange(true))
				{
					const int s_out_mg = s_out[ogmg];
					const int sh_out_mg = sh_out[ogmg];
					const size_t n2d = static_cast<size_t>(s_out_mg) * static_cast<size_t>(sh_out_mg);
					SpaExtraction::ParticleCoordCache coords;
					coords.init(mdtOut, s_out_mg, angpix_out[ogmg],
					            coords_angpix, mh.movie_angpix, data_angpix[ogmg]);
					const int sqMg = coords.sqMg;
					const int sh_sq = sqMg / 2 + 1;
					const double out_over_mov = angpix_out[ogmg] / mh.movie_angpix;
					const double mov_over_out = mh.movie_angpix / angpix_out[ogmg];
					const double twopi_over_s = (2.0 * PI) / static_cast<double>(s_out_mg);
					const int half_out = s_out_mg / 2;

					MicrographHandler refMh = *micrographHandler;
					MovieLoader::MovieStreamSession refSess;
					refMh.openMovieStream(mdtOut, refMh.firstFrame, fc, refSess, Tw, NULL, false, NULL);
					const int w0 = static_cast<int>(refSess.getWidth());
					const int h0 = static_cast<int>(refSess.getHeight());
					const int bsz = std::max(1, std::min(refSess.getBatchSize(), fc));
					fftw_plan plan_r2c = relion_fftw::AlignedPlanCache2D::getR2C(sqMg, sqMg);

					std::vector<Complex> refSum(n2d, Complex(0.0, 0.0));
					relion_fftw::AlignedBuffer<double> rbuf(static_cast<size_t>(sqMg) * static_cast<size_t>(sqMg));
					relion_fftw::AlignedBuffer<fftw_complex> cbuf(static_cast<size_t>(sqMg) * static_cast<size_t>(sh_sq));
					std::vector<Complex> crop(n2d);
					std::vector<double> cx(sh_out_mg), sx(sh_out_mg);
					std::vector<std::vector<float>> bframes;
					for (int f0 = 0; f0 < fc; f0 += bsz)
					{
						const int cnt = std::min(bsz, fc - f0);
						refSess.readBatch(f0, cnt, bframes);
						for (int bf = 0; bf < cnt; bf++)
						{
							const int f = f0 + bf;
							const double dxM = priorShift[0][f].x * out_over_mov;
							const double dyM = priorShift[0][f].y * out_over_mov;
							const int dxI = static_cast<int>(std::round(dxM));
							const int dyI = static_cast<int>(std::round(dyM));
							const double dxR = (dxM - dxI) * mov_over_out;
							const double dyR = (dyM - dyI) * mov_over_out;
							SpaExtraction::extractPatchF64(
								bframes[bf].data(), w0, h0,
								coords.x0_base[0] + dxI, coords.y0_base[0] + dyI, sqMg, rbuf.data());
							fftw_execute_dft_r2c(plan_r2c, rbuf.data(), cbuf.data());
							SpaExtraction::cropAndNormalizeR2C(cbuf.data(), sqMg, s_out_mg, crop.data());
							const double twopi_x = twopi_over_s * dxR;
							const double twopi_y = twopi_over_s * dyR;
							for (int x = 0; x < sh_out_mg; x++) SINCOS(twopi_x * x, &sx[x], &cx[x]);
							const RFLOAT* fw_ptr = MULTIDIM_ARRAY(freqWeights[ogmg][f].data);
							for (int y = 0; y < s_out_mg; y++)
							{
								const int yy = (y < half_out) ? y : (y - s_out_mg);
								double sy, cy;
								SINCOS(twopi_y * yy, &sy, &cy);
								for (int x = 0; x < sh_out_mg; x++)
								{
									const size_t k = static_cast<size_t>(y) * sh_out_mg + x;
									const double ca = cx[x] * cy - sx[x] * sy;
									const double sb = sx[x] * cy + cx[x] * sy;
									const double sr = ca * crop[k].real - sb * crop[k].imag;
									const double si = ca * crop[k].imag + sb * crop[k].real;
									refSum[k].real += static_cast<RFLOAT>(fw_ptr[k] * sr);
									refSum[k].imag += static_cast<RFLOAT>(fw_ptr[k] * si);
								}
							}
						}
					}
					refSess.close();

					const Complex* fastP0 = &sumStack(0, 0, 0);
					double maxRef = 0.0, maxDiff = 0.0;
					for (size_t k = 1; k < n2d; k++)
					{
						const double rm = std::hypot(refSum[k].real, refSum[k].imag);
						const double dm = std::hypot(fastP0[k].real - refSum[k].real, fastP0[k].imag - refSum[k].imag);
						if (rm > maxRef) maxRef = rm;
						if (dm > maxDiff) maxDiff = dm;
					}
					const double relDiff = maxDiff / std::max(1e-12, maxRef);
					{
						std::lock_guard<std::mutex> lock(io_mutex);
						std::printf(" + [CPU_ENGINE=2 recombine self-check] movie=%ld p=0 maxRelDiff=%.3e\n", g, relDiff);
						std::fflush(stdout);
					}
					if (!std::isfinite(relDiff) || relDiff > 5e-3)
					{
						REPORT_ERROR_STR("RELION_POLISH_CPU_ENGINE=2 recombine self-check FAILED: maxRelDiff=" << relDiff);
					}
				}
			}
		}

		if (!done)
		{
			// stock arithmetic, one movie at a time across workers when it
			// reads a whole movie (memory: compressed MRC holds every frame and
			// every particle-frame spectrum) or repairs defects (process-global
			// rand()/rnd_gaus())
			FileName srcFn;
			bool srcGain = false, srcDefect = false, srcEER = false;
			mh.prepareMovieSource(mdtOut, srcFn, srcGain, srcDefect, srcEER);
			std::unique_lock<std::mutex> stockLock(stockMutex, std::defer_lock);
			if (Kw > 1 && (readAtOnce || srcDefect)) stockLock.lock();

			const auto tS = std::chrono::steady_clock::now();
			std::vector<std::vector<d2Vector>> shift(pc);
			for (int p = 0; p < pc; p++) shift[p].resize(readAtOnce ? fc : 1, d2Vector(0));

			sumStack = BufferedImage<Complex>(sh_out[ogmg], s_out[ogmg], pc);
			sumStack.fill(Complex(0,0));

			if (readAtOnce)
			{
				std::vector<std::vector<Image<Complex>>> fullFrame = mh.loadMovie(
							mdtOut, s_out[ogmg], angpix_out[ogmg], fts,
							&priorShift, &shift, data_angpix[ogmg]);

				for (int f = 0; f < fc; f++)
				{
					#pragma omp parallel for num_threads(Tw)
					for (int p = 0; p < pc; p++)
					{
						RawImage<Complex> obs(fullFrame[p][f]);
						Translation::shiftInFourierSpace2D(obs, -shift[p][f].x, -shift[p][f].y);

						for (int y = 0; y < s_out[ogmg]; y++)
						for (int x = 0; x < sh_out[ogmg]; x++)
						{
							sumStack(x,y,p) += freqWeights[ogmg][f](y,x) * obs(x,y);
						}
					}
				}
			}
			else
			{
				// read the movie once: the per-frame loads below reuse its payload
				// (no-op with --sbs, which keeps nothing cached by design)
				{
					MovieLoader::MovieStreamSession session;
					mh.openMovieStream(mdtOut, mh.firstFrame, fc, session, Tw, NULL, true, prefetcher);
					if (onMovieOpened && *onMovieOpened) (*onMovieOpened)(idx + 1);
					mh.cacheMovieFromSession(session);
				}
				struct CacheGuard { MicrographHandler& m; ~CacheGuard() { m.clearMovieCache(); } } cacheGuard{mh};

				for (int f = 0; f < fc; f++)
				{
					std::vector<std::vector<gravis::d2Vector>> priorShift_f(pc);
					for (int p = 0; p < pc; p++) priorShift_f[p] = {priorShift[p][f]};

					std::vector<std::vector<Image<Complex>>> fullFrame = mh.loadMovie(
								mdtOut, s_out[ogmg], angpix_out[ogmg], fts,
								&priorShift_f, &shift, data_angpix[ogmg], f);

					#pragma omp parallel for num_threads(Tw)
					for (int p = 0; p < pc; p++)
					{
						RawImage<Complex> obs(fullFrame[p][0]);
						Translation::shiftInFourierSpace2D(obs, -shift[p][0].x, -shift[p][0].y);

						for (int y = 0; y < s_out[ogmg]; y++)
						for (int x = 0; x < sh_out[ogmg]; x++)
						{
							sumStack(x,y,p) += freqWeights[ogmg][f](y,x) * obs(x,y);
						}
					}
				}
			}
			dStock = r1Since(tS);
		}

		// Finalize & stream chunked output using lock-free AlignedPlanCache2D::getC2R +
		// per-thread AlignedBuffers + MrcsBufferedStackWriter (eliminates per-particle
		// FFTW plan lock contention and full FP64 outStack_xmipp RAM footprint).
		const auto tF = std::chrono::steady_clock::now();
		const int s_out_mg = s_out[ogmg];
		const int sh_out_mg = sh_out[ogmg];
		const size_t n2d = static_cast<size_t>(s_out_mg) * static_cast<size_t>(sh_out_mg);
		const std::string stackFn = fn_root + "_shiny" + suffix + ".mrcs";
		const size_t slice_bytes = static_cast<size_t>(out_size) * static_cast<size_t>(out_size)
		                         * (write_float16 ? 2ULL : 4ULL);

		fftw_plan plan_c2r = relion_fftw::AlignedPlanCache2D::getC2R(s_out_mg, s_out_mg);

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

		const int chunk_p = std::min(pc, 64);
		std::vector<unsigned char> chunk_bytes(static_cast<size_t>(chunk_p) * slice_bytes);
		std::vector<relion_io::MrcsBufferedStackWriter::SliceStats> chunk_stats(chunk_p);
		const double power_cnt = static_cast<double>(s_out_mg) * static_cast<double>(2 * sh_out_mg - 1) - 1.0;
		const int bx = (s_out_mg - out_size) / 2;
		const int by = (s_out_mg - out_size) / 2;
		const size_t out_npix = static_cast<size_t>(out_size) * static_cast<size_t>(out_size);

		double dFin = 0.0, dW = 0.0;
		for (int p0 = 0; p0 < pc; p0 += chunk_p)
		{
			const int n_p = std::min(chunk_p, pc - p0);
			const auto tChunkF = std::chrono::steady_clock::now();
			m11::OmpError finErr;

			#pragma omp parallel num_threads(Tw) if(Tw > 1 && n_p > 1)
			{
				relion_fftw::AlignedBuffer<fftw_complex> c_in;
				relion_fftw::AlignedBuffer<double> r_out;
				MultidimArray<RFLOAT> ctfImg_xmipp;
				try
				{
					c_in.ensure(n2d);
					r_out.ensure(static_cast<size_t>(s_out_mg) * static_cast<size_t>(s_out_mg));
				}
				catch (...) { finErr.capture(); }

				#pragma omp for schedule(static)
				for (int bi = 0; bi < n_p; bi++)
				{
					if (finErr.failed()) continue;
					try
					{
						const int p = p0 + bi;
						const Complex* src_p = &sumStack(0, 0, p);
						fftw_complex* c_ptr = c_in.data();

						if (do_ctf_multiply)
						{
							CTF ctf;
							ctf.readByGroup(mdtOut, obsModel, p);
							ctf.scale = 1.0; // see resetCtfScaleForPremultiply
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
					catch (...) { finErr.capture(); }
				}
			}
			finErr.rethrow();
			dFin += r1Since(tChunkF);

			const auto tChunkW = std::chrono::steady_clock::now();
			if (do_async_out)
			{
				std::memcpy(
					async_job.payload.data() + static_cast<size_t>(p0) * slice_bytes,
					chunk_bytes.data(),
					static_cast<size_t>(n_p) * slice_bytes);
				for (int bi = 0; bi < n_p; bi++)
				{
					const auto& st = chunk_stats[bi];
					if (!a_has) { a_min = st.min_val; a_max = st.max_val; a_has = true; }
					else {
						if (st.min_val < a_min) a_min = st.min_val;
						if (st.max_val > a_max) a_max = st.max_val;
					}
					a_sum += st.sum_val;
					a_sum2 += st.sum2_val;
				}
			}
			else
			{
				for (int bi = 0; bi < n_p; bi++)
				{
					writer.appendPreconvertedSlice(
						chunk_bytes.data() + static_cast<size_t>(bi) * slice_bytes,
						chunk_stats[bi]);
				}
			}
			dW += r1Since(tChunkW);
		}
		(void)tF;

		const auto tWEnd = std::chrono::steady_clock::now();
		for (int p = 0; p < pc; p++)
		{
			mdtOut.setValue(EMDL_IMAGE_NAME, ZIO::itoa(p+1) + "@" + stackFn, p);
		}
		std::string star_str;
		{
			std::ostringstream oss;
			mdtOut.write(oss);
			star_str = oss.str();
		}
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
			async_job.fn_star = fn_root + "_shiny" + suffix + ".star";
			async_job.star_bytes = std::move(star_str);
			stack_flusher->enqueue(std::move(async_job));
		}
		else
		{
			writer.finalize();
			relion_io::writeBytesAtomically(fn_root + "_shiny" + suffix + ".star",
			                                star_str.data(), star_str.size());
		}
		dW += r1Since(tWEnd);

		{
			std::lock_guard<std::mutex> lock(stat_mutex);
			sDecode += dDec; sDefect += dDef; sExtract += dExt; sSum += dSum;
			sStock += dStock; sFinal += dFin; sWrite += dW;
		}
		nr_movies.fetch_add(1);
		nr_particles.fetch_add(pc);

		const long doneNow = nr_done.fetch_add(1) + 1;
		if (verb > 0 && doneNow % barstep == 0)
		{
			std::lock_guard<std::mutex> lock(io_mutex);
			progress_bar(doneNow);
		}
	};

	std::exception_ptr workerError;
	if (K == 1)
	{
		MovieLoader::AsyncMoviePrefetcher prefetcher;
		const bool use_cpu_prefetch = (!micrographHandler->saveMem && my_nr_micrographs > 1
		                               && MovieLoader::AsyncMoviePrefetcher::getMoviePrefetchMode() > 0);
		prefetcher.setRamBudget(std::max(1, local_ranks));
		long last_enqueued = -1;
		std::function<void(long)> enqueueNext = [&](long next_i)
		{
			if (!use_cpu_prefetch || next_i < 0 || next_i >= my_nr_micrographs || next_i == last_enqueued)
				return;
			last_enqueued = next_i;
			const long g_next = mg_indices[next_i];
			if (mdts[g_next].numberOfObjects() > 0)
			{
				MovieLoader::AsyncMoviePrefetcher::Request req;
				if (micrographHandler->buildPrefetchRequest(
						mdts[g_next], micrographHandler->firstFrame, fc, req))
					prefetcher.enqueue(req);
			}
		};
		if (use_cpu_prefetch)
			enqueueNext(0);
		try
		{
			M11FitLoader loader;
			std::vector<ParFourierTransformer> fts(Tw);
			FileName prevdir = "";
			for (long idx = 0; idx < my_nr_micrographs && next_idx.load() < my_nr_micrographs; idx++)
			{
				processOne(idx, *micrographHandler, loader, fts, prevdir,
				           use_cpu_prefetch ? &prefetcher : NULL,
				           use_cpu_prefetch ? &enqueueNext : NULL);
				// If M11FitLoader handled this movie without calling openMovieStream, advance prefetch now
				if (use_cpu_prefetch)
					enqueueNext(idx + 1);
			}
			prefetcher.stop();
		}
		catch (...)
		{
			prefetcher.stop();
			workerError = std::current_exception();
		}
	}
	else
	{
		// one std::thread per worker (persistent level-1 OpenMP pools);
		// the first error stops the hand-out and is rethrown here
		std::mutex errorMutex;
		auto recordError = [&](std::exception_ptr e)
		{
			{
				std::lock_guard<std::mutex> lock(errorMutex);
				if (!workerError) workerError = e;
			}
			next_idx.store(my_nr_micrographs);
		};

		std::vector<std::thread> workers;
		workers.reserve(K);
		for (int w = 0; w < K; w++)
		{
			try
			{
				workers.emplace_back([&, w]()
				{
					try
					{
						if (w < (int) placement.size())
						{
							m11::bindThisThread(placement[w].cpus);
						}
						MicrographHandler localHandler = *micrographHandler;
						M11FitLoader loader;
						std::vector<ParFourierTransformer> fts(Tw);
						FileName prevdir = "";

						while (true)
						{
							const long idx = next_idx.fetch_add(1);
							if (idx >= my_nr_micrographs) break;
							processOne(idx, localHandler, loader, fts, prevdir);
						}
					}
					catch (const RelionError&)
					{
						recordError(std::current_exception());
					}
					catch (const std::exception& e)
					{
						recordError(std::make_exception_ptr(RelionError(
							std::string("CPU engine: recombination worker failed: ") + e.what(), __FILE__, __LINE__)));
					}
					catch (...)
					{
						recordError(std::make_exception_ptr(RelionError(
							"CPU engine: recombination worker failed with an unknown exception", __FILE__, __LINE__)));
					}
				});
			}
			catch (const std::system_error& e)
			{
				recordError(std::make_exception_ptr(RelionError(
					std::string("CPU engine: unable to start recombination worker: ") + e.what(), __FILE__, __LINE__)));
				break;
			}
		}
		for (auto& t : workers) t.join();
	}

	FourierTransformer::setFftwPlanThreads(savedPlanThreads);
	if (workerError)
	{
		if (stack_flusher) stack_flusher->shutdownAndJoin();
		std::rethrow_exception(workerError);
	}
	if (abortRequested.load())
	{
		if (stack_flusher) stack_flusher->shutdownAndJoin();
		r1AbortJob();
	}
	if (stack_flusher)
		stack_flusher->finishAndJoin();

	if (verb > 0)
	{
		progress_bar(my_nr_micrographs);

		const double wall = r1Since(tLoop0);
		const double cpu = r1CpuSeconds() - cpu0;
		const long nm = std::max(1L, nr_movies.load());
		std::printf(" + CPU engine recombination loop: %ld movies (%ld fast), %ld particles, wall %.2f s (%.2f s/movie), cpu %.1f s/movie\n",
		            nr_movies.load(), nr_fast.load(), nr_particles.load(), wall, wall / nm, cpu / nm);
		std::printf(" + CPU engine recombination phases [s/movie, summed over workers]: decode %.3f defect %.3f extract %.3f sum %.3f stock %.3f finalize %.3f write %.3f\n",
		            sDecode / nm, sDefect / nm, sExtract / nm, sSum / nm, sStock / nm, sFinal / nm, sWrite / nm);
		std::fflush(stdout);
	}
	return true;
}
