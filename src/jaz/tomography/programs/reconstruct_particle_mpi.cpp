#include "reconstruct_particle_mpi.h"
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
#include <src/jaz/tomography/tomo_mpi_balance.h>
#ifdef _CUDA_ENABLED
#include <src/jaz/cuda/tomo_reconstruct_particle_gpu.h>
#endif
#include <src/time.h>
#include <algorithm>
#include <iostream>
#include <limits>


using namespace gravis;


void ReconstructParticleProgramMpi::readParameters(int argc, char *argv[])
{
	run_from_MPI = true;

	// Define a new MpiNode
	node = new MpiNode(argc, argv);
	rank = node->rank;
	nodeCount = node->size;

	// Don't put any output to screen for mpi followers
	verb = (node->isLeader()) ? 1 : 0;

	readBasicParameters(argc, argv);

	if (nodeCount < 2)
	{
		REPORT_ERROR("ReconstructParticleProgramMpi::read: this program needs to be run with at least two MPI processes!");
	}

	// Print out MPI info
	printMpiNodesMachineNames(*node);

	if (rank == 0)
	{
		outDir = ZIO::prepareTomoOutputDirectory(outDir, argc, argv);
	}
	else
	{
		outDir = ZIO::ensureEndingSlash(outDir);
	}

	ZIO::makeDir(outDir + "temp");
	tmpOutRootBase = outDir + "temp/sum_rank_";
	tmpOutRoot = tmpOutRootBase + ZIO::itoa(rank) + "_";
}

void ReconstructParticleProgramMpi::run()
{
	if (verb > 0)
	{
		Log::beginSection("Initialising");
	}

	const bool use_gpu = initGpuDevice(rank, nodeCount, "relion_tomo_reconstruct_particle_mpi", verb > 0);
	const int gpu_mode = relion_tomo::reconPartGpuMode();

	TomogramSet tomoSet(optimisationSet.tomograms, verb > 0);
	ParticleSet particleSet(optimisationSet.particles, optimisationSet.trajectories, verb > 0, &tomoSet);

    if (verb > 0 && !particleSet.hasHalfSets())
        Log::warn("The input particles  in "+optimisationSet.particles+ " have no rlnRandomSubset to specify halfsets, joining all particles in half1");

	std::vector<std::vector<ParticleIndex>> particles = particleSet.splitByTomogram(tomoSet, verb > 0);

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
		if (verb > 0)
		{
			Log::print("Memory required for accumulation (GPU mode, 2 host halves): " + ZIO::itoa(GB_per_thread) + " GB");
		}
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

				if (verb > 0)
				{
					Log::print("Outer thread number reduced from " + ZIO::itoa(lastOuterThreads) +
						  " to " + ZIO::itoa(outer_threads) + " due to memory constraints (--mem).");
				}
			}
		}

		outCount = 2 * outer_threads; // One more count for the accumulated sum

		if (verb > 0)
		{
			Log::print("Memory required for accumulation: " + ZIO::itoa(GB_per_thread  * outer_threads) + " GB");
		}
	}

	std::vector<BufferedImage<double>> ctfImgFS(outCount);
	std::vector<BufferedImage<dComplex>> dataImgFS(outCount);

	for (int i = 0; i < outCount; i++)
	{
		dataImgFS[i] = BufferedImage<dComplex>(sh,s,s);
		ctfImgFS[i] = BufferedImage<double>(sh,s,s),

		dataImgFS[i].fill(dComplex(0.0, 0.0));
		ctfImgFS[i].fill(0.0);
	}

	AberrationsCache aberrationsCache(particleSet.optTable, boxSize, binnedOutPixelSize);

	if (verb > 0)
	{
		Log::endSection();
	}

	const int halfmax = (particleSet.hasHalfSets()) ? 2 : 1;
	const int balance_mode = relion_tomo::tomoMpiBalanceMode();
	int effective_mode = balance_mode;
	if (only_do_unfinished && effective_mode != 0)
	{
		if (verb > 0)
		{
			Log::print("Note: --only_do_unfinished is active; using Stock static splitEvenly to preserve per-rank checkpoint compatibility.");
		}
		effective_mode = 0;
	}

	if (effective_mode == 0)
	{
		std::vector<std::vector<int>> tomoIndices = ParticleSet::splitEvenly(particles, nodeCount);

		processTomograms(
			tomoIndices[rank], tomoSet, particleSet, particles, aberrationsCache,
			dataImgFS, ctfImgFS, binnedOutPixelSize,
			s02D, do_ctf, flip_value, verb, false);
	}
	else
	{
		std::vector<relion_tomo::WeightedWorkItem> workItems;
		std::vector<int> todoIds;
		workItems.reserve(static_cast<size_t>(tc));
		todoIds.reserve(static_cast<size_t>(tc));
		uint64_t totalWeight = 0ULL;

		for (int t = 0; t < tc; t++)
		{
			const size_t pc = particles[t].size();
			if (pc == 0) continue;
			const int fc = std::max(1, tomoSet.getFrameCount(t));
			const uint64_t w = static_cast<uint64_t>(pc) * static_cast<uint64_t>(fc);
			workItems.push_back(relion_tomo::WeightedWorkItem{t, w});
			todoIds.push_back(t);
			totalWeight += w;
		}

		if (effective_mode == 2)
		{
			std::vector<uint64_t> bucketWeights;
			std::vector<std::vector<int>> tomoIndices =
					relion_tomo::partitionWeightedLpt(workItems, nodeCount, &bucketWeights);

			if (verb > 0)
			{
				relion_tomo::logMpiLptBalanceDiagnostic(
						"relion_tomo_reconstruct_particle_mpi",
						tomoIndices, bucketWeights, workItems.size(), totalWeight);
			}

			if (!tomoIndices[rank].empty())
			{
				processTomograms(
					tomoIndices[rank], tomoSet, particleSet, particles, aberrationsCache,
					dataImgFS, ctfImgFS, binnedOutPixelSize,
					s02D, do_ctf, flip_value, verb, false);
			}

			relion_tomo::verifyMpiTodoExactOnce(
					todoIds, tomoIndices[rank], tc,
					"relion_tomo_reconstruct_particle_mpi", MPI_COMM_WORLD, verb > 0);
		}
		else
		{
			// effective_mode == 1: Weighted LPT + intra-node MPI_Win_allocate_shared dynamic work-stealing
			// (only_do_unfinished is guaranteed false here).
			relion_tomo::TomoMpiWorkQueue queue(workItems, MPI_COMM_WORLD);
			const int nodeTodo = static_cast<int>(queue.nodeItemCount());

			if (verb > 0)
			{
				Log::print("Using dynamic MPI work-stealing (Weighted LPT) across "
						+ ZIO::itoa(nodeCount) + " ranks ("
						+ ZIO::itoa(static_cast<int>(workItems.size())) + " non-empty tomograms, "
						+ ZIO::itoa(queue.numNodes()) + " node(s)).");
				if (nodeTodo > 0)
				{
					Log::beginProgress("Backprojecting", nodeTodo);
				}
			}

			// Disable per-tomogram rank-indexed backup files during dynamic stealing (non-resumable by rank index)
			// and ensure per-tomogram accumulation is exact across both GPU full-volume and CPU multi-slot paths.
			const bool orig_no_backup = no_backup;
			no_backup = true;

			if (use_gpu)
			{
#ifdef _CUDA_ENABLED
				relion_tomo::TomoReconPartGpuContext persistentGpuCtx;
				bool didSelfCheck = false;
				bool gpuAccumDirty = false;
				const int gpu_mode = relion_tomo::reconPartGpuMode();
				if (nodeTodo > 0 && do_gpu && gpu_device_id >= 0 && gpu_mode > 0)
				{
					persistentGpuCtx.init(s, halfmax, verb > 0);
				}

				int t = -1;
				int q_idx = 0;
				while (queue.next(t, &q_idx))
				{
					std::vector<int> singleTomo(1, t);
					processTomograms(
						singleTomo, tomoSet, particleSet, particles, aberrationsCache,
						dataImgFS, ctfImgFS, binnedOutPixelSize,
						s02D, do_ctf, flip_value, 0, false,
						&persistentGpuCtx, &didSelfCheck, &gpuAccumDirty);

					for (int i = 2; i < outCount; i++)
					{
						dataImgFS[i].fill(dComplex(0.0, 0.0));
						ctfImgFS[i].fill(0.0);
					}

					if (verb > 0 && nodeTodo > 0)
					{
						Log::updateProgress(std::min(nodeTodo, q_idx + 1));
					}
				}

				if (persistentGpuCtx.isInitialized())
				{
					if (persistentGpuCtx.isFullVolumeResident() && gpuAccumDirty)
					{
						if (!persistentGpuCtx.downloadAccumulators(dataImgFS, ctfImgFS))
						{
							REPORT_ERROR("relion_tomo_reconstruct_particle_mpi GPU: failed to download final GPU accumulators.");
						}
						gpuAccumDirty = false;
					}
					persistentGpuCtx.release();
				}
#else
				int t = -1;
				int q_idx = 0;
				while (queue.next(t, &q_idx))
				{
					std::vector<int> singleTomo(1, t);
					processTomograms(
						singleTomo, tomoSet, particleSet, particles, aberrationsCache,
						dataImgFS, ctfImgFS, binnedOutPixelSize,
						s02D, do_ctf, flip_value, 0, false);

					for (int i = 2; i < outCount; i++)
					{
						dataImgFS[i].fill(dComplex(0.0, 0.0));
						ctfImgFS[i].fill(0.0);
					}

					if (verb > 0 && nodeTodo > 0)
					{
						Log::updateProgress(std::min(nodeTodo, q_idx + 1));
					}
				}
#endif
			}
			else
			{
				int t = -1;
				int q_idx = 0;
				while (queue.next(t, &q_idx))
				{
					std::vector<int> singleTomo(1, t);
					processTomograms(
						singleTomo, tomoSet, particleSet, particles, aberrationsCache,
						dataImgFS, ctfImgFS, binnedOutPixelSize,
						s02D, do_ctf, flip_value, 0, false);

					// processTomograms with no_backup=true already reduced slots [2..outCount-1] into [0..1];
					// zero auxiliary thread slots so the next tomogram does not double-count them.
					for (int i = 2; i < outCount; i++)
					{
						dataImgFS[i].fill(dComplex(0.0, 0.0));
						ctfImgFS[i].fill(0.0);
					}

					if (verb > 0 && nodeTodo > 0)
					{
						Log::updateProgress(std::min(nodeTodo, q_idx + 1));
					}
				}
			}

			no_backup = orig_no_backup;

			if (verb > 0 && nodeTodo > 0)
			{
				Log::endProgress();
			}

			queue.close();
		}
	}

	std::vector<BufferedImage<double>> sumCtfImgFS(2);
	std::vector<BufferedImage<dComplex>> sumDataImgFS(2);

	const size_t sizeData = static_cast<size_t>(sh) * static_cast<size_t>(s) * static_cast<size_t>(s);

	if (node->isLeader())
	{
		for (int i = 0; i < 2; i++)
		{
			sumDataImgFS[i] = BufferedImage<dComplex>(sh,s,s);
			sumCtfImgFS[i] = BufferedImage<double>(sh,s,s);
			sumDataImgFS[i].fill(dComplex(0.0, 0.0));
			sumCtfImgFS[i].fill(0.0);
		}
	}

	// Keep each MPI_Reduce well below 2 GiB (1<<25 complex doubles = 512 MiB)
	const size_t maxChunk = static_cast<size_t>(1ULL << 25);
	for (int i = 0; i < halfmax; i++)
	{
		if (node->isLeader())
		{
			Log::print("Gathering half "+ZIO::itoa(i+1));
		}

		for (size_t off = 0; off < sizeData; off += maxChunk)
		{
			const int cnt = static_cast<int>(std::min(maxChunk, sizeData - off));
			MPI_Reduce(dataImgFS[i].data + off,
					node->isLeader() ? (sumDataImgFS[i].data + off) : nullptr,
					cnt, MPI_C_DOUBLE_COMPLEX, MPI_SUM, 0, MPI_COMM_WORLD);

			MPI_Reduce(ctfImgFS[i].data + off,
					node->isLeader() ? (sumCtfImgFS[i].data + off) : nullptr,
					cnt, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
		}
	}

	if (no_reconstruction) return;

	if (rank == 0)
	{
		finalise(sumDataImgFS, sumCtfImgFS, particleSet, binnedOutPixelSize);
	}

	MPI_Barrier(MPI_COMM_WORLD);

	if (node->rank == 0)
	{
		// Delete temporary files (or try to; no error checking intentional)
		if (system(("rm -rf "+ tmpOutRootBase + "*.mrc").c_str()))
			std::cerr << "WARNING: deleting temporary files in folder " << tmpOutRootBase <<
			" failed." << std::endl;
	}
}

