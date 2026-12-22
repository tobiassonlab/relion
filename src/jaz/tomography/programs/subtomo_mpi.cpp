#include "subtomo_mpi.h"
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
#include <src/jaz/tomography/tomo_mpi_balance.h>
#include <src/jaz/optics/damage.h>
#include <src/jaz/optics/aberrations_cache.h>
#include <src/time.h>
#include <src/jaz/util/zio.h>
#include <src/jaz/util/log.h>
#include <iostream>

using namespace gravis;

void SubtomoProgramMpi::readParameters(int argc, char *argv[])
{
	run_from_MPI = true;

	// Define a new MpiNode
	node = new MpiNode(argc, argv);
	rank = node->rank;
	nodeCount = node->size;
	mpi_rank = rank;
	mpi_size = nodeCount;

	// Don't put any output to screen for mpi followers
	verb = (node->isLeader()) ? 1 : 0;

	IOParser parser;

	parser.setCommandLine(argc, argv);

	readBasicParameters(parser);
	do_sum_all = false;

	Log::readParams(parser);

	if (parser.checkForErrors())
	{
		REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
	}

	if (nodeCount < 2)
	{
		REPORT_ERROR("SubtomoProgramMpi::read: this program needs to be run with at least two MPI processes!");
	}

	// Print out MPI info
	printMpiNodesMachineNames(*node);

	if (do_gridding_precorrection)
	{
		do_narrow_circle_crop = true;
	}

	outDir = ZIO::prepareTomoOutputDirectory(outDir, argc, argv);

	if (node->isLeader())
	{
		ZIO::makeDir(outDir + "/Subtomograms");
	}
}

void SubtomoProgramMpi::run()
{
	TomogramSet tomogramSet(optimisationSet.tomograms, node->isLeader());

	ParticleSet particleSet(optimisationSet.particles, optimisationSet.trajectories, node->isLeader(), &tomogramSet);
	std::vector<std::vector<ParticleIndex> > particles = particleSet.splitByTomogram(tomogramSet, node->isLeader());

    setBoxsizes(tomogramSet, node->isLeader());

	const long int s2D = boxSize;

	const long int s3D = cropSize;
	const long int sh3D = s3D / 2 + 1;

	const long int s02D = (int)(binning * s2D + 0.5);

	const double relative_box_scale = cropSize / (double) boxSize;
	const double binned_pixel_size = binning * particleSet.getTiltSeriesPixelSize(0);

    initialise(particleSet, particles, tomogramSet, node->isLeader());

	MPI_Barrier(MPI_COMM_WORLD);


	BufferedImage<float> dummy;

	AberrationsCache aberrationsCache(particleSet.optTable, s2D, binned_pixel_size);


	const int balance_mode = relion_tomo::tomoMpiBalanceMode();

	if (balance_mode == 0)
	{
		std::vector<std::vector<int>> tomoIndices = ParticleSet::splitEvenly(particles, nodeCount);
		if (verb > 0)
		{
			Log::beginSection("Parallel tasks will be distributed as follows");
			for (int i = 0; i < nodeCount; i++)
			{
				Log::print(" Rank " + ZIO::itoa(i) + " will process " + ZIO::itoa(tomoIndices[i].size()) + " tomograms");
			}
			Log::print(" Progress below is only given for the process on Rank 0 ...");
			Log::endSection();
		}

		processTomograms(
				tomoIndices[rank],
				tomogramSet,
				particleSet,
				particles,
				aberrationsCache,
				s02D,
				s2D,
				s3D,
				relative_box_scale,
				verb,
				dummy,
				dummy);
	}
	else
	{
		const int tc = static_cast<int>(particles.size());
		std::vector<relion_tomo::WeightedWorkItem> workItems;
		std::vector<int> todoIds;
		workItems.reserve(static_cast<size_t>(tc));
		todoIds.reserve(static_cast<size_t>(tc));
		uint64_t totalWeight = 0ULL;

		for (int t = 0; t < tc; t++)
		{
			const size_t pc = particles[t].size();
			if (pc == 0) continue;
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

			if (verb > 0)
			{
				Log::beginSection("Parallel tasks will be distributed as follows");
				relion_tomo::logMpiLptBalanceDiagnostic(
						"relion_tomo_subtomo_mpi",
						tomoIndices, bucketWeights, workItems.size(), totalWeight);
				Log::print(" Progress below is only given for the process on Rank 0 ...");
				Log::endSection();
			}

			if (!tomoIndices[rank].empty())
			{
				processTomograms(
						tomoIndices[rank],
						tomogramSet,
						particleSet,
						particles,
						aberrationsCache,
						s02D,
						s2D,
						s3D,
						relative_box_scale,
						verb,
						dummy,
						dummy);
			}

			relion_tomo::verifyMpiTodoExactOnce(
					todoIds, tomoIndices[rank], tc,
					"relion_tomo_subtomo_mpi", MPI_COMM_WORLD, verb > 0);
		}
		else
		{
			relion_tomo::TomoMpiWorkQueue queue(workItems, MPI_COMM_WORLD);

			if (verb > 0)
			{
				Log::print("Using dynamic MPI work-stealing (Weighted LPT) across "
						+ ZIO::itoa(nodeCount) + " ranks ("
						+ ZIO::itoa(static_cast<int>(workItems.size())) + " non-empty tomograms, "
						+ ZIO::itoa(queue.numNodes()) + " node(s)).");
			}

			std::vector<int> emptyTomos;
			processTomograms(
					emptyTomos,
					tomogramSet,
					particleSet,
					particles,
					aberrationsCache,
					s02D,
					s2D,
					s3D,
					relative_box_scale,
					verb,
					dummy,
					dummy,
					&queue);

			queue.close();
		}
	}
}
