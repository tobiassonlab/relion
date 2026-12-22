#include <src/args.h>
#include <mpi.h>
#include <src/ctf.h>
#include <src/jaz/tomography/tomogram.h>
#include <src/jaz/tomography/motion/motion_fit.h>
#include <src/jaz/tomography/motion/proto_alignment.h>
#include <src/jaz/tomography/motion/trajectory_set.h>
#include <src/jaz/tomography/projection_IO.h>
#include <src/jaz/tomography/prediction.h>
#include <src/jaz/tomography/extraction.h>
#include <src/jaz/image/interpolation.h>
#include <src/jaz/util/zio.h>
#include <src/jaz/util/index_sort.h>
#include <src/jaz/optimization/nelder_mead.h>
#include <src/jaz/optimization/gradient_descent.h>
#include <src/jaz/optimization/lbfgs.h>
#include <src/jaz/math/fcc.h>
#include <src/jaz/util/log.h>
#include <src/jaz/tomography/tomo_mpi_balance.h>
#include <src/jaz/tomography/programs/align_mpi.h>

using namespace gravis;

AlignProgramMpi::AlignProgramMpi(int argc, char *argv[])
		: AlignProgram(argc, argv)
{
	run_from_MPI = true;

	// Define a new MpiNode
	node = new MpiNode(argc, argv);
	rank = node->rank;
	nodeCount = node->size;

	// Don't put any output to screen for mpi followers
	verbosity = (node->isLeader()) ? 1 : 0;
}

void AlignProgramMpi::run()
{
	parseInput();

	if (verbosity > 0)
	{
		Log::beginSection("Initialising");
	}

	initGpuDevice(rank, nodeCount, "relion_tomo_align_mpi", verbosity > 0);

	initialise();

	AberrationsCache aberrationsCache(particleSet.optTable, boxSize, particleSet.getTiltSeriesPixelSize(0));

	if (verbosity > 0)
	{
		Log::endSection();
	}

	const int balance_mode = relion_tomo::tomoMpiBalanceMode();

	if (balance_mode == 0)
	{
		std::vector<std::vector<int>> tomoIndices = ParticleSet::splitEvenly(particles, nodeCount);
		if (verbosity > 0)
		{
			Log::beginSection("Parallel tasks will be distributed as follows");
			for (int i = 0; i < nodeCount; i++)
			{
				Log::print(" Rank " + ZIO::itoa(i) + " will process " + ZIO::itoa(tomoIndices[i].size()) + " tomograms");
			}
			Log::print(" Progress below is only given for the process on Rank 0 ...");
			Log::endSection();
		}

		processTomograms(tomoIndices[rank], aberrationsCache, true);
	}
	else
	{
		const int tc = static_cast<int>(particles.size());

		// Compute finished-tomogram filter on rank 0 and broadcast so all ranks build an identical worklist.
		std::vector<char> isTodo(static_cast<size_t>(tc), 0);
		if (rank == 0)
		{
			for (int t = 0; t < tc; t++)
			{
				if (particles[t].empty()) continue;
				if (only_do_unfinished)
				{
					const std::string temp_root = getTempFilenameRoot(tomogramSet.getTomogramName(t));
					if (ZIO::fileExists(temp_root + "_projections.star")) continue;
				}
				isTodo[static_cast<size_t>(t)] = 1;
			}
		}
		if (tc > 0)
		{
			MPI_Bcast(isTodo.data(), tc, MPI_CHAR, 0, MPI_COMM_WORLD);
		}

		std::vector<relion_tomo::WeightedWorkItem> workItems;
		std::vector<int> todoIds;
		workItems.reserve(static_cast<size_t>(tc));
		todoIds.reserve(static_cast<size_t>(tc));
		uint64_t totalWeight = 0ULL;

		for (int t = 0; t < tc; t++)
		{
			if (!isTodo[static_cast<size_t>(t)]) continue;
			const size_t pc = particles[t].size();
			const int fc = std::max(1, tomogramSet.getFrameCount(t));
			const uint64_t w = static_cast<uint64_t>(pc) * static_cast<uint64_t>(fc);
			workItems.push_back(relion_tomo::WeightedWorkItem{t, w});
			todoIds.push_back(t);
			totalWeight += w;
		}

		if (balance_mode == 2)
		{
			std::vector<uint64_t> bucketWeights;
			std::vector<std::vector<int>> tomoIndices =
					relion_tomo::partitionWeightedLpt(workItems, nodeCount, &bucketWeights);

			if (verbosity > 0)
			{
				Log::beginSection("Parallel tasks will be distributed as follows");
				relion_tomo::logMpiLptBalanceDiagnostic(
						"relion_tomo_align_mpi",
						tomoIndices, bucketWeights, workItems.size(), totalWeight);
				Log::print(" Progress below is only given for the process on Rank 0 ...");
				Log::endSection();
			}

			if (!tomoIndices[rank].empty())
			{
				processTomograms(tomoIndices[rank], aberrationsCache, true);
			}

			relion_tomo::verifyMpiTodoExactOnce(
					todoIds, tomoIndices[rank], tc,
					"relion_tomo_align_mpi", MPI_COMM_WORLD, verbosity > 0);
		}
		else
		{
			relion_tomo::TomoMpiWorkQueue queue(workItems, MPI_COMM_WORLD);
			const int nodeTodo = static_cast<int>(queue.nodeItemCount());

			if (verbosity > 0)
			{
				Log::print("Using dynamic MPI work-stealing (Weighted LPT) across "
						+ ZIO::itoa(nodeCount) + " ranks ("
						+ ZIO::itoa(static_cast<int>(workItems.size())) + " todo tomograms, "
						+ ZIO::itoa(queue.numNodes()) + " node(s)).");
				if (nodeTodo > 0)
				{
					Log::beginProgress("Processing tomograms", nodeTodo);
				}
			}

			const int savedVerbosity = verbosity;
			verbosity = 0;

			int t = -1;
			int q_idx = 0;
			while (queue.next(t, &q_idx))
			{
				std::vector<int> singleTomo(1, t);
				processTomograms(singleTomo, aberrationsCache, false);

				if (savedVerbosity > 0 && nodeTodo > 0)
				{
					Log::updateProgress(std::min(nodeTodo, q_idx + 1));
				}
			}

			verbosity = savedVerbosity;

			if (verbosity > 0 && nodeTodo > 0)
			{
				Log::endProgress();
			}

			queue.close();
		}
	}

	MPI_Barrier(MPI_COMM_WORLD);

	if (node->isLeader())
	{
		finalise();
	}
}
