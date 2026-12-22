// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * CPU polishing engine, motion-fit driver (relion-opt POL-M05 / POL-M11).
 *
 * MotionEstimator::processListCpu runs the CPU motion fit of a list of
 * micrographs with K concurrent micrograph workers inside one MPI rank
 * (--mg_workers; each worker = one std::thread with its own OpenMP team of
 * --j / K threads, optionally bound to one socket, --mg_bind). Per movie it
 * uses the fused single-precision fit loader (m11_fast_fit.cpp); inputs the
 * fast loader does not handle use the exact M11 loader or the stock reader.
 *
 * Every micrograph is computed independently and with a fixed summation
 * order, so tracks and FCC files do not depend on --j, the worker count or
 * the MPI layout. The in-RAM FCC sums used by FrameRecombiner are committed
 * in list order (a small reorder buffer), i.e. exactly the sums the
 * sequential loop would form.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 ***************************************************************************/

#include "motion_estimator.h"
#include "motion_helper.h"
#include "motion_refiner.h"
#include "m11_gp_motion_fit.h"
#include "m11_fit_timers.h"
#include "m11_fit_loader.h"
#include "m11_fit_kernels.h"
#include "m11_affinity.h"

#include <src/jaz/single_particle/micrograph_handler.h>
#include <src/jaz/single_particle/movie_loader.h>
#include <src/jaz/single_particle/obs_model.h>
#include <src/jaz/single_particle/reference_map.h>
#include <src/jaz/single_particle/fsc_helper.h>
#include <src/jaz/single_particle/stack_helper.h>
#include <src/jaz/single_particle/image_log.h>
#include <src/jaz/optimization/lbfgs.h>
#include <src/jaz/util/zio.h>
#include <src/pipeline_control.h>
#include <src/fftw.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <omp.h>
#include <mpi.h>
#include <sys/resource.h>

using namespace gravis;

namespace
{
	// as the sequential loop: abort all MPI ranks (calling thread only)
	void cpuAbortJob()
	{
		int inited = 0, finalized = 0;
		MPI_Initialized(&inited);
		if (inited) MPI_Finalized(&finalized);
		if (inited && !finalized)
			MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
		else
			exit(RELION_EXIT_ABORTED);
	}

	bool envIs(const char* name, const char* value)
	{
		const char* e = std::getenv(name);
		return e && std::string(e) == value;
	}
}

int MotionEstimator::cpuEngineMode()
{
	if (!M11FitLoader::enabled()) return 0;
	const char* e = std::getenv("RELION_POLISH_CPU_ENGINE");
	if (e && e[0] != '\0')
	{
		if (std::string(e) == "0" || std::string(e) == "neon") return 0;
		if (std::string(e) == "2") return 2;
		return 1;
	}
	return 1;
}

bool MotionEstimator::cpuEngineEnabled()
{
	return cpuEngineMode() > 0;
}

int MotionEstimator::resolveWorkerCount(int option, int nthreads, int localRanks, long items)
{
	int k = option;
	if (const char* e = std::getenv("RELION_POL_MG_WORKERS"))
	{
		if (e[0] != '\0') k = std::atoi(e);
	}
	if (k <= 0)
	{
		// auto: concurrent movies only when this rank owns a large thread budget
		k = (localRanks <= 1 && nthreads >= 8) ? ((nthreads >= 20) ? 4 : 2) : 1;
	}
	if (k > items) k = (int) items;
	if (k > nthreads) k = nthreads;
	if (k < 1) k = 1;
	return k;
}

uint64_t MotionEstimator::estimatePerWorkerPeakRamBytes(const CpuPolishRamParams& p, int K)
{
	const int kEff = std::max(1, K);
	const int Tw = std::max(1, p.threads_total / kEff);
	const uint64_t pc = static_cast<uint64_t>(std::max<long>(1L, p.max_pc));
	const uint64_t fcU = static_cast<uint64_t>(std::max(1, p.fc));
	const uint64_t sU = static_cast<uint64_t>(std::max(2, p.box_s));
	const uint64_t whU = sU / 2 + 1;
	const uint64_t sqU = static_cast<uint64_t>(std::max<int>(p.box_s, p.sqMg));
	const uint64_t framePix = static_cast<uint64_t>(std::max<long>(1L, p.frame_w))
	                        * static_cast<uint64_t>(std::max<long>(1L, p.frame_h));
	const uint64_t frameBytes = framePix * sizeof(float);

	const int bRaw = static_cast<int>(std::ceil(2.0 * Tw / static_cast<double>(pc)));
	const int maxB = static_cast<int>(std::max<uint64_t>(1ULL, (1ULL << 30) / std::max<uint64_t>(1ULL, frameBytes)));
	const int B = std::max(1, std::min(std::min(std::min(bRaw, 8), maxB), std::max(1, p.fc)));
	const uint64_t framesPeak = static_cast<uint64_t>(B) * frameBytes;

	if (p.is_recombine)
	{
		const uint64_t sumStackBytes = pc * sU * whU * sizeof(Complex);
		const uint64_t obsBufBytes = std::min<uint64_t>(
			256ULL << 20,
			pc * static_cast<uint64_t>(B) * sU * whU * 2ULL * sizeof(float));
		const uint64_t fftScratch = static_cast<uint64_t>(Tw)
			* (sqU * whU * 8ULL + 8ULL * sqU * 12ULL + sU * sU * 8ULL);
		const uint64_t chunkOutBytes = std::min<uint64_t>(pc, 64ULL) * sU * sU * sizeof(float);
		const uint64_t overhead = 64ULL << 20;
		return sumStackBytes + std::max(framesPeak + obsBufBytes + fftScratch, chunkOutBytes) + overhead;
	}

	// Pass 1 fast-fit: M11FastObs (float interleaved complex) + peak of (frames | preds+A | float cropped CC)
	const uint64_t obsBytes = pc * fcU * sU * whU * 2ULL * sizeof(float);
	const uint64_t predsBytes = pc * sU * whU * sizeof(Complex);
	const uint64_t aBytes = pc * sU * whU * 2ULL * sizeof(float);
	const uint64_t ccDim = (p.crop_radius > 0 && 2 * p.crop_radius + 1 < p.box_s)
		? static_cast<uint64_t>(2 * p.crop_radius + 1)
		: sU;
	const uint64_t ccBytes = pc * fcU * ccDim * ccDim * sizeof(float);
	const uint64_t fftScratch = static_cast<uint64_t>(Tw) * (sqU * whU * 8ULL + sU * whU * 8ULL);
	const uint64_t loadPeak = obsBytes + framesPeak + fftScratch;
	const uint64_t fitPeak = obsBytes + std::max(predsBytes + aBytes, ccBytes + aBytes);
	const uint64_t overhead = 128ULL << 20;
	return std::max(loadPeak, fitPeak) + overhead;
}

int MotionEstimator::capWorkersByRamBudget(
		int requestedK, const CpuPolishRamParams& p,
		uint64_t availPerRankBytes, bool saveMem)
{
	if (saveMem || requestedK <= 1) return 1;
	// Keep >= 25% headroom above estimated worker footprint (shared 3D projectors
	// are already resident when MemAvailable is queried).
	const uint64_t budget = static_cast<uint64_t>(static_cast<double>(availPerRankBytes) * 0.75);
	for (int k = requestedK; k >= 1; k--)
	{
		const uint64_t perWorker = estimatePerWorkerPeakRamBytes(p, k);
		if (perWorker > 0 && static_cast<uint64_t>(k) <= budget / perWorker)
		{
			return k;
		}
	}
	return 1;
}

void MotionEstimator::splitFccFlat(
		const std::vector<Image<RFLOAT>>& tables,
		const std::vector<Image<RFLOAT>>& weights0,
		const std::vector<Image<RFLOAT>>& weights1,
		std::vector<double>& d, std::vector<double>& w0, std::vector<double>& w1) const
{
	// same summation as writeFCC
	const size_t n = static_cast<size_t>(fc) * static_cast<size_t>(sh_ref);
	d.assign(n, 0.0); w0.assign(n, 0.0); w1.assign(n, 0.0);
	for (size_t i = 0; i < tables.size(); i++)
	{
		for (int y = 0; y < fc; y++)
		for (int x = 0; x < sh_ref; x++)
		{
			const size_t k = static_cast<size_t>(y) * static_cast<size_t>(sh_ref) + static_cast<size_t>(x);
			d[k] += static_cast<double>(tables[i](y, x));
			w0[k] += static_cast<double>(weights0[i](y, x));
			w1[k] += static_cast<double>(weights1[i](y, x));
		}
	}
}

bool MotionEstimator::processListCpu(
		const std::vector<MetaDataTable>& mdts, const std::vector<long>& mg_indices, bool do_update_FCC)
{
	const long my_nr_micrographs = static_cast<long>(mg_indices.size());
	if (my_nr_micrographs <= 0) return true;

	const int cpuMode = cpuEngineMode();
	const bool exactEnv = envIs("RELION_M11_EXACT", "1") || envIs("RELION_M11_STOCK_RNG", "1");

	int activeWorkers = resolveWorkerCount(mg_workers, nr_omp_threads, local_mpi_ranks, my_nr_micrographs);

	// --sbs (saveMem) strictly forces K = 1
	if (micrographHandler->saveMem && activeWorkers > 1)
	{
		if (verb > 0)
		{
			std::cout << " + CPU engine: --sbs enabled; using 1 micrograph worker." << std::endl;
		}
		activeWorkers = 1;
	}

	// the stock rand()/rnd_gaus() defect repair (RELION_M11_STOCK_RNG=1, the
	// bitwise-reference mode) is process-global state in stock movie order
	if (envIs("RELION_M11_STOCK_RNG", "1") && activeWorkers > 1)
	{
		if (verb > 0)
		{
			std::cout << " + CPU engine: RELION_M11_STOCK_RNG=1 needs stock movie order; using 1 micrograph worker." << std::endl;
		}
		activeWorkers = 1;
	}

	// Pre-probe the first eligible movie BEFORE spawning K > 1 workers (checks format,
	// bit depth, compression, outPs/sqMg >= s, frame range) so unsupported inputs
	// (4-bit packed TIFF, MRC, EER, Fourier upsampling, etc.) NEVER serialize behind
	// K > 1 workers and instead delegate cleanly to Neon's sequential streaming path!
	const bool m11FastGlobal = m11FastSupported();
	long firstEligibleG = -1;
	int firstOgmg = 0;
	long maxPc = 0;
	int maxS = 0;
	int maxSqMg = 0;
	bool anyUpsample = false;
	for (long idx = 0; idx < my_nr_micrographs; idx++)
	{
		const long g = mg_indices[idx];
		const long pc = mdts[g].numberOfObjects();
		if (pc == 0) continue;
		if (!obsModel->allPixelAndBoxSizesIdentical(mdts[g])) continue;
		if (!all_groups && !obsModel->containsGroup(mdts[g], group)) continue;
		const int ogmg = obsModel->getOpticsGroup(mdts[g], 0);
		if (firstEligibleG < 0)
		{
			firstEligibleG = g;
			firstOgmg = ogmg;
		}
		if (pc > maxPc) maxPc = pc;
		if (s[ogmg] > maxS) maxS = s[ogmg];
		const int sq = 2 * (int)(0.5 * s[ogmg] * angpix[ogmg] / micrographHandler->movie_angpix + 0.5);
		if (sq < s[ogmg] || (s[ogmg] % 2) != 0) anyUpsample = true;
		if (sq > maxSqMg) maxSqMg = sq;
	}

	long probeW = micrographHandler->micrograph_size.x;
	long probeH = micrographHandler->micrograph_size.y;
	bool firstMovieFastOk = false;
	if (m11FastGlobal && !anyUpsample && firstEligibleG >= 0)
	{
		long pw = 0, ph = 0;
		firstMovieFastOk = M11FitLoader::probeMovieFast(
			mdts[firstEligibleG], *micrographHandler,
			s[firstOgmg], angpix[firstOgmg], fc, false, &pw, &ph);
		if (pw > 0 && ph > 0) { probeW = pw; probeH = ph; }
	}

	if (!firstMovieFastOk)
	{
		if (!exactEnv && firstEligibleG >= 0)
		{
			if (verb > 0)
			{
				std::cout << " + CPU engine: movie format/geometry outside fast TIFF path; delegating to Neon sequential streaming ("
				          << nr_omp_threads << " threads)." << std::endl;
			}
			return false;
		}
		if (activeWorkers > 1)
		{
			if (verb > 0)
			{
				std::cout << " + CPU engine: exact fit path: using 1 micrograph worker with "
				          << nr_omp_threads << " threads." << std::endl;
			}
			activeWorkers = 1;
		}
	}

	int reqCropRadius = cc_crop_radius;
	if (const char* envC = std::getenv("RELION_POL_CC_CROP_RADIUS"))
	{
		if (envC[0] != '\0') reqCropRadius = std::atoi(envC);
	}
	// auto (-1) = 64 px on the fast path, full maps on the exact path
	const bool m11Fast = m11FastGlobal && firstMovieFastOk;
	const int fastCropRadius = reqCropRadius < 0 ? 64 : reqCropRadius;
	if (reqCropRadius < 0) reqCropRadius = 0;

	if (activeWorkers > 1)
	{
		// Concurrent movies would write the same tracks/FCC files when two
		// micrographs map to one output root, and automatic EER upsampling /
		// grouping is latched from the first EER movie a handler loads (in
		// movie order): keep the sequential order in both cases.
		std::set<std::string> roots;
		bool dupRoot = false, anyEER = false;
		for (long idx = 0; idx < my_nr_micrographs; idx++)
		{
			const long g = mg_indices[idx];
			if (mdts[g].numberOfObjects() == 0) continue;
			if (!roots.insert(MotionRefiner::getOutputFileNameRoot(outPath, mdts[g])).second) dupRoot = true;
			if (!anyEER) anyEER = EERRenderer::isEER(micrographHandler->getMovieFilename(mdts[g]));
		}
		const bool eerAuto = anyEER && (micrographHandler->eer_upsampling < 0 || micrographHandler->eer_grouping < 0);
		if (dupRoot || eerAuto)
		{
			if (verb > 0)
			{
				std::cout << " + CPU engine: " << (dupRoot ? "several micrographs share an output root"
				                                           : "EER movies with automatic --eer_upsampling/--eer_grouping")
				          << "; using 1 micrograph worker." << std::endl;
			}
			activeWorkers = 1;
		}
	}

	// Auto-cap K by available per-rank RAM (keeping >=25% headroom after shared 3D projectors)
	if (activeWorkers > 1 && maxPc > 0)
	{
		CpuPolishRamParams rp;
		rp.max_pc = maxPc;
		rp.fc = fc;
		rp.box_s = maxS;
		rp.sqMg = maxSqMg;
		rp.frame_w = probeW > 0 ? probeW : 4096;
		rp.frame_h = probeH > 0 ? probeH : 4096;
		rp.crop_radius = fastCropRadius;
		rp.threads_total = nr_omp_threads;
		rp.is_recombine = false;
		const uint64_t availRam = MovieLoader::getPerRankAvailableRamBytes(local_mpi_ranks);
		const int cappedK = capWorkersByRamBudget(activeWorkers, rp, availRam, micrographHandler->saveMem);
		if (cappedK < activeWorkers)
		{
			if (verb > 0)
			{
				const uint64_t estBytes = estimatePerWorkerPeakRamBytes(rp, activeWorkers);
				std::cout << " + CPU engine: RAM-budget auto-cap reduced mg_workers from " << activeWorkers
				          << " to " << cappedK << " (avail=" << (availRam >> 20) << " MiB/rank, est="
				          << (estBytes >> 20) << " MiB/worker)." << std::endl;
			}
			activeWorkers = cappedK;
		}
	}
	const int workerThreads = std::max(1, nr_omp_threads / activeWorkers);

	// socket/core placement of the concurrent workers (threads only; results
	// do not depend on it)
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
		if (!bindOff && activeWorkers > 1)
		{
			placement = m11::planWorkerPlacement(activeWorkers, workerThreads,
			                                     local_mpi_ranks, local_mpi_rank, bindForce, placeNote);
		}
	}

	int barstep = 1;
	if (verb > 0)
	{
		std::cout << " + Performing loop over micrographs ... " << std::endl;
		std::cout << " + CPU engine: mg_workers=" << activeWorkers
		          << " (" << workerThreads << " threads/worker), cc_crop_radius="
		          << (m11Fast ? fastCropRadius : reqCropRadius) << ", "
		          << (m11Fast ? "fast fit path (single-precision transforms)" : "exact fit path") << std::endl;
		if (activeWorkers > 1)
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
		if (!debug) init_progress_bar(my_nr_micrographs);
		barstep = XMIPP_MAX(1, my_nr_micrographs / 60);
	}

	// FFTW plans made by the workers must be single-threaded: the workers are
	// std::threads (outside any OpenMP region), so the process-wide plan
	// thread count (--j) would otherwise apply to every plan they create.
	const int savedPlanThreads = FourierTransformer::getFftwPlanThreads();
	struct PlanThreadsRestoreGuard
	{
		int saved;
		explicit PlanThreadsRestoreGuard(int s) : saved(s) {}
		~PlanThreadsRestoreGuard() { FourierTransformer::setFftwPlanThreads(saved); }
	} planThreadsGuard(savedPlanThreads);
	FourierTransformer::setFftwPlanThreads(1);

	m11::fitStats().reset();
	const auto m11Loop0 = std::chrono::steady_clock::now();
	struct rusage m11Ru0;
	getrusage(RUSAGE_SELF, &m11Ru0);
	const double m11Read0 = micrographHandler->timeRead, m11Extract0 = micrographHandler->timeExtract;

	std::atomic<long> next_idx(0);
	std::atomic<long> nr_done(0);
	std::atomic<bool> abortRequested(false);
	std::atomic<bool> cpuSelfChecked(false);
	std::mutex fullPathMutex; // at most one worker in the full-precision fit
	std::exception_ptr commitError;
	std::mutex commitErrorMutex;
	std::mutex io_mutex;

	// in-order commit of the per-movie FCC sums into the in-RAM accumulators
	struct FccFlat { std::vector<double> d, w0, w1; std::string root; bool valid = false; };
	std::mutex commitMutex;
	std::map<long, FccFlat> pending;
	long nextCommit = 0;
	auto commit = [&](long idx, FccFlat&& flat)
	{
		std::lock_guard<std::mutex> lock(commitMutex);
		pending[idx] = std::move(flat);
		while (!pending.empty() && pending.begin()->first == nextCommit)
		{
			FccFlat& f = pending.begin()->second;
			if (f.valid) accumulateRamFcc(f.d, f.w0, f.w1, f.root);
			pending.erase(pending.begin());
			nextCommit++;
		}
	};

	auto processOne = [&](long idx,
	                      MicrographHandler& localHandler,
	                      M11FitLoader& m11Loader,
	                      M11FastObs& m11Obs,
	                      std::vector<ParFourierTransformer>& fts,
	                      std::vector<Image<RFLOAT>>& tables,
	                      std::vector<Image<RFLOAT>>& weights0,
	                      std::vector<Image<RFLOAT>>& weights1,
	                      FileName& prevdir)
	{
		const long g = mg_indices[idx];
		FccFlat flat;

		// every exit (skips included) commits its list slot, so later movies
		// are never held back
		// (a destructor must not throw: a failing commit is recorded and
		// rethrown after the join)
		struct SlotGuard
		{
			std::function<void()> f;
			~SlotGuard() { try { f(); } catch (...) { } }
		} slot{[&]()
		{
			try { commit(idx, std::move(flat)); }
			catch (...)
			{
				{
					std::lock_guard<std::mutex> lock(commitErrorMutex);
					if (!commitError) commitError = std::current_exception();
				}
				next_idx.store(my_nr_micrographs);
			}
		}};

		if (abortRequested.load()) return;
		if (pipeline_control_check_abort_job())
		{
			// stop handing out micrographs; the job is aborted after the join
			abortRequested.store(true);
			next_idx.store(my_nr_micrographs);
			return;
		}

		const int pc = mdts[g].numberOfObjects();
		if (pc == 0) return;

		if (debug)
		{
			std::lock_guard<std::mutex> lock(io_mutex);
			std::cout << g << "/" << mg_indices.back() << " (" << pc << " particles)" << std::endl;
		}

		// optics group representative of this micrograph
		// (only the pixel and box sizes have to be identical)
		const int ogmg = obsModel->getOpticsGroup(mdts[g], 0);

		if (!obsModel->allPixelAndBoxSizesIdentical(mdts[g]))
		{
			std::lock_guard<std::mutex> lock(io_mutex);
			std::cerr << "WARNING: varying pixel or box sizes detected in "
			          << MotionRefiner::getOutputFileNameRoot(outPath, mdts[g])
			          << " - skipping micrograph." << std::endl;
			return;
		}

		if (!all_groups && !obsModel->containsGroup(mdts[g], group)) return;

		const std::string fn_root = MotionRefiner::getOutputFileNameRoot(outPath, mdts[g]);
		FileName newdir = fn_root;
		newdir = newdir.beforeLastOf("/");

		if (debug)
		{
			std::string mgName;
			mdts[g].getValue(EMDL_MICROGRAPH_NAME, mgName, 0);
			std::lock_guard<std::mutex> lock(io_mutex);
			std::cout << "    movie = " << mgName << std::endl;
		}

		if (newdir != prevdir)
		{
			std::lock_guard<std::mutex> lock(io_mutex);
			ZIO::makeDir(newdir);
			prevdir = newdir;
		}

		std::vector<d2Vector> positions(pc);
		std::vector<std::vector<gravis::d2Vector>> tracks;
		bool hasNaNs = false;
		bool done = false;
		bool m11LoadFailed = false;

		if (m11Fast)
		{
			const M11FastResult fr = m11FastFit(mdts[g], ogmg, localHandler, m11Loader, m11Obs,
			               workerThreads, fastCropRadius, do_update_FCC,
			               positions, tracks, hasNaNs,
			               tables[0], weights0[0], weights1[0]);
			m11LoadFailed = (fr == M11FastResult::LoadFailed);
			done = (fr == M11FastResult::Done);

			// RELION_POLISH_CPU_ENGINE=2: live self-check comparing hardened fast-fit
			// tracks and FCC against legacy Neon exact FP64 path on the first movie.
			if (done && cpuMode == 2 && !cpuSelfChecked.exchange(true))
			{
				std::vector<std::vector<Image<Complex>>> refMovie;
				std::vector<std::vector<Image<RFLOAT>>> refCC;
				std::vector<d2Vector> refPos(pc);
				std::vector<std::vector<d2Vector>> refInitTracks(pc, std::vector<d2Vector>(fc));
				std::vector<d2Vector> refGlobComp(fc);
				std::vector<std::vector<t2Vector<int>>> refCropOrg;
				bool refUsedCrop = false;
				std::vector<double> refSigma2;
				MicrographHandler refHandler = *micrographHandler;

				prepMicrographInternal(
					mdts[g], fts, damageWeights[ogmg], ogmg,
					refHandler, NULL, workerThreads, 0,
					refMovie, refCC, refPos, refInitTracks, refGlobComp,
					refCropOrg, refUsedCrop, refSigma2);

				const double sv = normalizeSigVel(sig_vel, angpix[ogmg]);
				const double sa = normalizeSigAcc(sig_acc, angpix[ogmg]);
				const double sd = normalizeSigDiv(sig_div, angpix[ogmg]);
				std::vector<std::vector<d2Vector>> refTracks = (pc > 1)
					? optimize(refCC, refInitTracks, sv, sa, sd, refPos, refGlobComp, workerThreads)
					: refInitTracks;

				double maxTrackDiff = 0.0, sumSqDiff = 0.0;
				long nPts = 0;
				for (int p = 0; p < pc; p++)
				for (int f = 0; f < fc; f++)
				{
					const double dx = tracks[p][f].x - refTracks[p][f].x;
					const double dy = tracks[p][f].y - refTracks[p][f].y;
					const double d = std::sqrt(dx * dx + dy * dy);
					if (!std::isfinite(d) || d > maxTrackDiff) maxTrackDiff = d;
					sumSqDiff += d * d;
					nPts++;
				}
				const double rmsTrackDiff = (nPts > 0) ? std::sqrt(sumSqDiff / nPts) : 0.0;

				double maxFccRelDiff = 0.0;
				if (do_update_FCC)
				{
					std::vector<Image<RFLOAT>> refTab(1), refW0(1), refW1(1);
					FscHelper::initFscTable(sh_ref, fc, refTab[0], refW0[0], refW1[0]);
					m11::updateFCC(refMovie, refTracks, mdts[g], reference, obsModel,
						s, angpix, s_ref, angpix_ref,
						refTab[0], refW0[0], refW1[0], workerThreads);
					std::vector<double> fastD, fastW0, fastW1, refD, refW0F, refW1F;
					splitFccFlat(tables, weights0, weights1, fastD, fastW0, fastW1);
					splitFccFlat(refTab, refW0, refW1, refD, refW0F, refW1F);
					double maxRefD = 0.0;
					for (double v : refD) maxRefD = std::max(maxRefD, std::abs(v));
					const double denom = std::max(1e-12, maxRefD);
					for (size_t k = 0; k < fastD.size(); k++)
					{
						maxFccRelDiff = std::max(maxFccRelDiff, std::abs(fastD[k] - refD[k]) / denom);
					}
				}

				{
					std::lock_guard<std::mutex> lock(io_mutex);
					std::printf(" + [CPU_ENGINE=2 self-check] movie=%ld pc=%d fc=%d maxTrackDiff=%.3e px rmsTrackDiff=%.3e px maxFccRelDiff=%.3e\n",
					            g, pc, fc, maxTrackDiff, rmsTrackDiff, maxFccRelDiff);
					std::fflush(stdout);
				}
				if (!std::isfinite(maxTrackDiff) || maxTrackDiff > 0.25 || rmsTrackDiff > 0.05)
				{
					REPORT_ERROR_STR("RELION_POLISH_CPU_ENGINE=2 self-check FAILED: maxTrackDiff="
					                 << maxTrackDiff << " px, rmsTrackDiff=" << rmsTrackDiff << " px");
				}
			}
		}

		std::vector<std::vector<Image<Complex>>> movie;

		// a TIFF the fast loader declines (rare): bound the memory by letting
		// one worker at a time use the full-precision path
		std::unique_lock<std::mutex> fullPathLock(fullPathMutex, std::defer_lock);
		if (!done && activeWorkers > 1) fullPathLock.lock();

		if (!done)
		{
			std::vector<std::vector<Image<RFLOAT>>> movieCC;
			std::vector<std::vector<d2Vector>> initialTracks(pc, std::vector<d2Vector>(fc));
			std::vector<d2Vector> globComp(fc);
			std::vector<std::vector<t2Vector<int>>> cropOrigins;
			bool usedCrop = false;
			std::vector<double> sigma2;

			try
			{
				prepMicrographInternal(
					mdts[g], fts, damageWeights[ogmg], ogmg,
					localHandler, (m11LoadFailed ? NULL : &m11Loader), workerThreads, reqCropRadius,
					movie, movieCC, positions, initialTracks, globComp,
					cropOrigins, usedCrop, sigma2);
			}
			catch (RelionError e)
			{
				std::string mgName;
				mdts[g].getValue(EMDL_MICROGRAPH_NAME, mgName, 0);

				std::lock_guard<std::mutex> lock(io_mutex);
				std::cerr << " - Warning: unable to load raw movie frames for " << mgName << ". "
				          << " Possible reasons include lack of the metadata STAR file, "
				          << "the gain reference and/or the movie." << std::endl;
				return;
			}

			const double sig_vel_px = normalizeSigVel(sig_vel, angpix[ogmg]);
			const double sig_acc_px = normalizeSigAcc(sig_acc, angpix[ogmg]);
			const double sig_div_px = normalizeSigDiv(sig_div, angpix[ogmg]);

			if (pc > 1)
			{
				bool oob = false;
				m11::Scope m11sOpt(m11::OPT);
				tracks = optimizeInternal(
					movieCC, initialTracks,
					sig_vel_px, sig_acc_px, sig_div_px,
					positions, globComp, workerThreads,
					usedCrop ? &cropOrigins : NULL, &oob);

				if (usedCrop && oob)
				{
					if (verb > 0)
					{
						std::lock_guard<std::mutex> lock(io_mutex);
						std::cerr << " - CPU engine: cropped CC hit boundary on micrograph " << g
						          << "; retrying with full CC map." << std::endl;
					}
					movieCC.clear();
					movieCC.shrink_to_fit();
					m11Loader.releaseFrames();
					std::lock_guard<std::mutex> retryLock(m11::fullRetryMutex());
					m11::fitStats().retries.fetch_add(1);
					std::vector<Image<Complex>> preds = reference->predictAll(
						mdts[g], *obsModel, ReferenceMap::Own, workerThreads);
					if (!no_whitening)
					{
						#pragma omp parallel for num_threads(workerThreads)
						for (int p = 0; p < pc; p++)
						{
							MotionHelper::noiseNormalize(preds[p], sigma2, preds[p]);
						}
					}
					movieCC = MotionHelper::movieCC(movie, preds, damageWeights[ogmg], cc_pad, workerThreads);
					preds.clear();
					preds.shrink_to_fit();
					tracks = optimizeInternal(
						movieCC, initialTracks,
						sig_vel_px, sig_acc_px, sig_div_px,
						positions, globComp, workerThreads,
						NULL, NULL);
				}
			}
			else
			{
				tracks = initialTracks;
			}

			// release the correlation maps before the FCC accumulation
			movieCC.clear();
			movieCC.shrink_to_fit();

			for (int p = 0; p < pc; p++)
			for (int f = 0; f < fc; f++)
			{
				if (!(tracks[p][f].x == tracks[p][f].x)
				 || !(tracks[p][f].y == tracks[p][f].y))
				{
					tracks[p][f] = d2Vector(0.0, 0.0);
					hasNaNs = true;
				}
			}

			if (do_update_FCC)
			{
				m11::Scope m11sFcc(m11::FCC);
				m11::updateFCC(movie, tracks, mdts[g], reference, obsModel,
					s, angpix, s_ref, angpix_ref,
					tables[0], weights0[0], weights1[0], workerThreads);
			}
		}

		if (hasNaNs)
		{
			std::lock_guard<std::mutex> lock(io_mutex);
			std::cerr << "NaNs detected in " << fn_root
			          << "! Please inspect this movie." << std::endl;
		}

		{
			m11::Scope m11sWrite(m11::WRITE);
			if (do_update_FCC)
			{
				splitFccFlat(tables, weights0, weights1, flat.d, flat.w0, flat.w1);
				writeFCCFiles(flat.d, flat.w0, flat.w1, fn_root);
				flat.root = fn_root;
				flat.valid = true;

				for (int i = 0; i < (int) tables.size(); i++)
				{
					tables[i].data.initZeros();
					weights0[i].data.initZeros();
					weights1[i].data.initZeros();
				}
			}
			writeTracks(tracks, angpix[ogmg], positions, fn_root, 30.0);
		}
		m11::fitStats().movies.fetch_add(1);
		m11::fitStats().particles.fetch_add(pc);

		const long doneNow = nr_done.fetch_add(1) + 1;

		if (!debug && verb > 0 && doneNow % barstep == 0)
		{
			std::lock_guard<std::mutex> lock(io_mutex);
			progress_bar(doneNow);
		}
	};

	auto makeTables = [&](int n, std::vector<Image<RFLOAT>>& t,
	                      std::vector<Image<RFLOAT>>& w0, std::vector<Image<RFLOAT>>& w1)
	{
		t.resize(n); w0.resize(n); w1.resize(n);
		if (do_update_FCC)
		{
			for (int i = 0; i < n; i++)
			{
				FscHelper::initFscTable(sh_ref, fc, t[i], w0[i], w1[i]);
			}
		}
	};

	if (activeWorkers == 1)
	{
		std::vector<ParFourierTransformer> fts(workerThreads);
		std::vector<Image<RFLOAT>> tables, weights0, weights1;
		makeTables(1, tables, weights0, weights1);
		FileName prevdir = "";
		M11FitLoader m11Loader;
		M11FastObs m11Obs;
		for (long idx = 0; idx < my_nr_micrographs && next_idx.load() < my_nr_micrographs; idx++)
		{
			processOne(idx, *micrographHandler, m11Loader, m11Obs, fts, tables, weights0, weights1, prevdir);
		}
	}
	else
	{
		// One std::thread per concurrent micrograph worker, so that its inner
		// OpenMP regions run at level 1 with a persistent thread pool. An
		// exception escaping a std::thread would std::terminate the rank:
		// capture the first one, stop handing out micrographs, join, rethrow.
		std::exception_ptr workerError;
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
		workers.reserve(activeWorkers);
		for (int w = 0; w < activeWorkers; w++)
		{
			try
			{
				workers.emplace_back([&, w]()
				{
					try
					{
						// bind before this thread starts its OpenMP team and
						// allocates (first touch) its private buffers
						if (w < (int) placement.size())
						{
							m11::bindThisThread(placement[w].cpus);
						}
						MicrographHandler localHandler = *micrographHandler;
						std::vector<ParFourierTransformer> fts(workerThreads);
						std::vector<Image<RFLOAT>> tables, weights0, weights1;
						makeTables(1, tables, weights0, weights1);
						FileName prevdir = "";
						M11FitLoader m11Loader;
						M11FastObs m11Obs;

						while (true)
						{
							const long idx = next_idx.fetch_add(1);
							if (idx >= my_nr_micrographs) break;
							processOne(idx, localHandler, m11Loader, m11Obs, fts, tables, weights0, weights1, prevdir);
						}
					}
					catch (const RelionError&)
					{
						recordError(std::current_exception());
					}
					catch (const std::exception& e)
					{
						recordError(std::make_exception_ptr(RelionError(
							std::string("CPU engine: micrograph worker failed: ") + e.what(), __FILE__, __LINE__)));
					}
					catch (...)
					{
						recordError(std::make_exception_ptr(RelionError(
							"CPU engine: micrograph worker failed with an unknown exception", __FILE__, __LINE__)));
					}
				});
			}
			catch (const std::system_error& e)
			{
				recordError(std::make_exception_ptr(RelionError(
					std::string("CPU engine: unable to start micrograph worker: ") + e.what(), __FILE__, __LINE__)));
				break;
			}
		}
		for (auto& t : workers) t.join();
		if (workerError)
		{
			FourierTransformer::setFftwPlanThreads(savedPlanThreads);
			std::rethrow_exception(workerError);
		}
	}

	FourierTransformer::setFftwPlanThreads(savedPlanThreads);
	if (commitError) std::rethrow_exception(commitError);
	if (abortRequested.load()) cpuAbortJob();

	if (!debug && verb > 0)
	{
		progress_bar(my_nr_micrographs);
	}

	if (verb > 0)
	{
		m11::FitStats& st = m11::fitStats();
		st.add(m11::DECODE, micrographHandler->timeRead - m11Read0);
		st.add(m11::EXTRACT, micrographHandler->timeExtract - m11Extract0);
		const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - m11Loop0).count();
		const long long nm = std::max(1LL, st.movies.load());
		struct rusage m11Ru1;
		getrusage(RUSAGE_SELF, &m11Ru1);
		const double cpu = (m11Ru1.ru_utime.tv_sec - m11Ru0.ru_utime.tv_sec) + 1e-6 * (m11Ru1.ru_utime.tv_usec - m11Ru0.ru_utime.tv_usec)
		                 + (m11Ru1.ru_stime.tv_sec - m11Ru0.ru_stime.tv_sec) + 1e-6 * (m11Ru1.ru_stime.tv_usec - m11Ru0.ru_stime.tv_usec);
		std::printf(" + CPU engine fit loop: %lld movies, %lld particles, wall %.2f s (%.2f s/movie), cpu %.1f s/movie, L-BFGS evals %lld, full-CC retries %lld\n",
		            st.movies.load(), st.particles.load(), wall, wall / nm, cpu / nm, st.evals.load(), st.retries.load());
		std::printf(" + CPU engine fit phases [s/movie, summed over workers]:");
		for (int i = 0; i < m11::NPHASE; i++) std::printf(" %s %.3f", m11::phaseName(i), st.sec(i) / nm);
		std::printf("\n");
		std::fflush(stdout);
	}
	return true;
}

void MotionEstimator::prepMicrographInternal(
		const MetaDataTable &mdt, std::vector<ParFourierTransformer>& fts,
		const std::vector<Image<RFLOAT>>& dmgWeight,
		int ogmg,
		MicrographHandler& mh,
		M11FitLoader* m11Loader,
		int nthreads,
		int cropRadius,
		std::vector<std::vector<Image<Complex>>>& movie,
		std::vector<std::vector<Image<RFLOAT>>>& movieCC,
		std::vector<d2Vector>& positions,
		std::vector<std::vector<d2Vector>>& initialTracks,
		std::vector<d2Vector>& globComp,
		std::vector<std::vector<t2Vector<int>>>& cropOrigins,
		bool& usedCrop,
		std::vector<double>& sigma2Out)
{
	const int pc = mdt.numberOfObjects();
	usedCrop = false;
	cropOrigins.clear();
	sigma2Out.clear();

	std::vector<std::vector<d2Vector>> myInitialTracks;
	std::vector<d2Vector> myGlobComp;

	for (int p = 0; p < pc; p++)
	{
		mdt.getValue(EMDL_IMAGE_COORD_X, positions[p].x, p);
		mdt.getValue(EMDL_IMAGE_COORD_Y, positions[p].y, p);
	}

	std::unique_ptr<m11::Scope> m11sLoad(new m11::Scope(m11::LOAD));
	bool m11Loaded = false;
	if (m11Loader != NULL)
	{
		// a failing M11 read falls back to the stock reader below, which then
		// reports/skips the micrograph exactly as stock does
		try
		{
			m11Loaded = m11Loader->load(mdt, mh, s[ogmg], angpix[ogmg], nthreads, movie);
		}
		catch (const RelionError&)
		{
			m11Loaded = false;
			movie.clear();
		}
	}
	if (m11Loaded)
	{
		// fused loader: observations already normalised
	}
	else if (mh.saveMem)
	{
		// Keep Fourier observations for whitening and the post-fit FCC, but
		// never retain all corrected full-resolution movie frames at once.
		movie.resize(pc);
		for (int p = 0; p < pc; p++) movie[p].resize(fc);
		for (int f = 0; f < fc; f++)
		{
			std::vector<std::vector<Image<Complex>>> frame =
				mh.loadMovie(mdt, s[ogmg], angpix[ogmg], fts,
					NULL, NULL, -1, f); // index relative to --first_frame
			for (int p = 0; p < pc; p++) movie[p][f] = frame[p][0];
		}

		m11sLoad.reset(new m11::Scope(m11::NORM));
		// the multi-frame loader performs this normalisation after extraction
		#pragma omp parallel for num_threads(nthreads)
		for (int p = 0; p < pc; p++)
		{
			RFLOAT scale2 = StackHelper::computePower(movie[p], false);
			for (int f = 0; f < fc; f++)
				RawImage<Complex>(movie[p][f]) /= s[ogmg] * sqrt(scale2 / fc);
		}
	}
	else
	{
		movie = mh.loadMovie(mdt, s[ogmg], angpix[ogmg], fts);
	}
	m11sLoad.reset();
	{
		m11::Scope m11sTracks(m11::TRACKS);
		mh.loadInitialTracks(mdt, angpix[ogmg], positions, myInitialTracks, unregGlob, myGlobComp);
	}

	std::unique_ptr<m11::Scope> m11sPred(new m11::Scope(m11::PRED));
	std::vector<Image<Complex>> preds = reference->predictAll(
				mdt, *obsModel, ReferenceMap::Own, nthreads);
	m11sPred.reset();

	std::unique_ptr<m11::Scope> m11sWhiten(new m11::Scope(m11::WHITEN));
	if (!no_whitening)
	{
		sigma2Out = m11::powerSpectrum(movie, nthreads);
		m11::noiseNormalizeAll(preds, movie, sigma2Out, nthreads);
	}
	m11sWhiten.reset();

	std::unique_ptr<m11::Scope> m11sCC(new m11::Scope(m11::CC));
	const int s2 = (int)(cc_pad * s[ogmg]);
	const bool canCrop = (cropRadius > 0)
	                  && !global_init
	                  && (myInitialTracks.size() == (size_t)pc)
	                  && !globOff
	                  && !diag
	                  && (2 * cropRadius + 1 < s2);

	movieCC = m11::movieCC(
		movie, preds, dmgWeight, cc_pad, nthreads,
		canCrop ? &myInitialTracks : NULL, canCrop ? &myGlobComp : NULL,
		canCrop ? cropRadius : 0, canCrop ? &cropOrigins : NULL);
	usedCrop = canCrop;
	m11sCC.reset();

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
			std::vector<std::vector<gravis::d2Vector>> tracks0(pc, globTrack);

			globOffsets = MotionHelper::getGlobalOffsets(
						movieCC, tracks0, cc_pad, 0.25 * s[ogmg],
						globOffMax, globOffMax, nthreads);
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

		myGlobComp = unregGlob? globTrack : std::vector<d2Vector>(fc, d2Vector(0,0));
	}
	else if (globOff)
	{
		std::vector<gravis::d2Vector> globOffsets;

		globOffsets = MotionHelper::getGlobalOffsets(
					movieCC, myInitialTracks, cc_pad, 0.25*s[ogmg], globOffMax, globOffMax, nthreads);

		for (int p = 0; p < pc; p++)
		{
			for (int f = 0; f < fc; f++)
			{
				myInitialTracks[p][f] += globOffsets[p];
			}
		}
	}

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

std::vector<std::vector<d2Vector>> MotionEstimator::optimizeInternal(
		const std::vector<std::vector<Image<double>>>& movieCC,
		const std::vector<std::vector<gravis::d2Vector>>& inTracks,
		double sig_vel_px, double sig_acc_px, double sig_div_px,
		const std::vector<gravis::d2Vector>& positions,
		const std::vector<gravis::d2Vector>& globComp,
		int nthreads,
		const std::vector<std::vector<gravis::t2Vector<int>>>* cropOrigins,
		bool* outOfBounds) const
{
	if (outOfBounds) *outOfBounds = false;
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

	M11GpMotionFit gpmf(movieCC, cc_pad, sig_vel_px, sig_div_px, sig_acc_px,
	                    maxEDs, positions, globComp, nthreads, expKer, cropOrigins);

	std::vector<double> initialCoeffs;

	gpmf.posToParams(inTracks, initialCoeffs);

	std::vector<double> optCoeffs = LBFGS::optimize(
				initialCoeffs, gpmf, debugOpt, maxIters, optEps);
	m11::fitStats().evals.fetch_add(gpmf.evaluations());

	if (outOfBounds) *outOfBounds = gpmf.hadCropOutOfBounds();

	std::vector<std::vector<d2Vector>> out(pc, std::vector<d2Vector>(fc));
	gpmf.paramsToPos(optCoeffs, out);

	for (int p = 0; p < pc; p++)
	for (int f = 0; f < fc; f++)
	{
		out[p][f] += globComp[f];
	}

	return out;
}

std::vector<std::vector<d2Vector>> MotionEstimator::optimizeInternal(
		const std::vector<std::vector<Image<float>>>& movieCC,
		const std::vector<std::vector<gravis::d2Vector>>& inTracks,
		double sig_vel_px, double sig_acc_px, double sig_div_px,
		const std::vector<gravis::d2Vector>& positions,
		const std::vector<gravis::d2Vector>& globComp,
		int nthreads,
		const std::vector<std::vector<gravis::t2Vector<int>>>* cropOrigins,
		bool* outOfBounds) const
{
	if (outOfBounds) *outOfBounds = false;
	if (maxIters == 0) return inTracks;

	const double eps = 1e-20;
	if (sig_vel_px < eps) sig_vel_px = eps;
	if (sig_div_px < eps) sig_div_px = eps;

	const int pc = inTracks.size();
	if (pc == 0) return std::vector<std::vector<d2Vector>>(0);

	const int fc = inTracks[0].size();

	M11GpMotionFit gpmf(movieCC, cc_pad, sig_vel_px, sig_div_px, sig_acc_px,
	                    maxEDs, positions, globComp, nthreads, expKer, cropOrigins);

	std::vector<double> initialCoeffs;
	gpmf.posToParams(inTracks, initialCoeffs);

	std::vector<double> optCoeffs = LBFGS::optimize(
				initialCoeffs, gpmf, debugOpt, maxIters, optEps);
	m11::fitStats().evals.fetch_add(gpmf.evaluations());

	if (outOfBounds) *outOfBounds = gpmf.hadCropOutOfBounds();

	std::vector<std::vector<d2Vector>> out(pc, std::vector<d2Vector>(fc));
	gpmf.paramsToPos(optCoeffs, out);

	for (int p = 0; p < pc; p++)
	for (int f = 0; f < fc; f++)
	{
		out[p][f] += globComp[f];
	}

	return out;
}
