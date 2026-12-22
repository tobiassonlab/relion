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
#include "src/motioncorr_runner_mpi.h"
#include <src/jaz/single_particle/movie_loader.h> // includes src/renderEER.h (unguarded)
#ifdef _CUDA_ENABLED
#include "src/acc/cuda/cuda_motioncorr.h"
#endif

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

namespace
{

struct MpiMotionStatRecord
{
	int64_t ori_imic;
	double sum_total;
	double sum_early;
	double sum_late;
};

struct alignas(64) ShmWorkStateHeader
{
	std::atomic<int64_t> next_imic;
};

static bool isMpiPrefetchDisabled()
{
	const char *env = std::getenv("RELION_NO_MOVIE_PREFETCH");
	if (env == NULL || env[0] == '\0')
		return false;
	return !(env[0] == '0' && env[1] == '\0');
}

} // anonymous namespace

void MotioncorrRunnerMpi::read(int argc, char **argv)
{
	// Define a new MpiNode
	node = new MpiNode(argc, argv);

	// First read in non-parallelisation-dependent variables (pass MPI rank)
	MotioncorrRunner::read(argc, argv, node->rank);

	// Don't put any output to screen for mpi followers
	verb = (node->isLeader()) ? 1 : 0;

	// Print out MPI info
	printMpiNodesMachineNames(*node);
}

void MotioncorrRunnerMpi::initialise()
{
	// Discover per-node shared-memory MPI ranks for RAM budgeting, dynamic stealing & GPU sharing
	if (shm_comm != MPI_COMM_NULL)
	{
		MPI_Comm_free(&shm_comm);
		shm_comm = MPI_COMM_NULL;
	}
	MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, node->rank, MPI_INFO_NULL, &shm_comm);
	MPI_Comm_rank(shm_comm, &shm_rank);
	MPI_Comm_size(shm_comm, &shm_size);
	local_mpi_ranks = shm_size;

	std::vector<FileName> fn_mic_given_all;
	std::vector<int> optics_group_given_all;
	std::vector<RFLOAT> pre_exp_given_all;
	initialiseCommonPreScan(fn_mic_given_all, optics_group_given_all, pre_exp_given_all);

	const size_t n_given = fn_mic_given_all.size();
	std::vector<uint8_t> flags(n_given, 0);

	// Rank 0 ONLY runs --only_do_unfinished NFS scan + mktree() once and MPI_Bcasts bitmask!
	if (node->isLeader())
	{
		bool warned = false;
		long count_to_process = 0;

		for (size_t imic = 0; imic < n_given; imic++)
		{
			bool ignore_this = false;
			bool process_this = true;

			if (continue_old)
			{
				FileName fn_avg = getOutputFileNames(fn_mic_given_all[imic]);
				const bool expect_even_odd = even_odd_split && (!do_own || !do_dose_weighting || save_noDW);
				const bool expect_nodw = do_dose_weighting && save_noDW;
				if (exists(fn_avg) && exists(fn_avg.withoutExtension() + ".star") &&
				    (!expect_nodw || exists(fn_avg.withoutExtension() + "_noDW.mrc")) &&
				    (grouping_for_ps <= 0 || exists(fn_avg.withoutExtension() + "_PS.mrc")) &&
				    (!expect_even_odd || (exists(fn_avg.withoutExtension() + "_EVN.mrc") &&
				                          exists(fn_avg.withoutExtension() + "_ODD.mrc"))))
				{
					process_this = false;
				}
			}

			if (do_at_most >= 0 && count_to_process >= do_at_most)
			{
				if (process_this)
				{
					ignore_this = true;
					process_this = false;
					if (!warned)
					{
						warned = true;
						std::cout << "NOTE: processing of some micrographs will be skipped as requested by --do_at_most" << std::endl;
					}
				}
			}

			if (process_this) count_to_process++;
			flags[imic] = static_cast<uint8_t>((process_this ? 1u : 0u) | (ignore_this ? 2u : 0u));
		}

		// Create all required output directories ONCE on rank 0
		FileName prevdir = "";
		for (size_t imic = 0; imic < n_given; imic++)
		{
			if ((flags[imic] & 1u) == 0) continue;
			FileName newdir = getOutputFileNames(fn_mic_given_all[imic]);
			if (!newdir.contains("/")) continue;
			newdir = newdir.beforeLastOf("/");
			if (newdir != prevdir)
			{
				mktree(newdir);
				prevdir = newdir;
			}
		}
	}

	if (n_given > 0)
	{
		MPI_Bcast(flags.data(), static_cast<int>(n_given), MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
	}
	// Ensure rank 0 directory creation is visible before workers run
	MPI_Barrier(MPI_COMM_WORLD);

	buildWorkListsFromFlags(fn_mic_given_all, optics_group_given_all, pre_exp_given_all, flags);
	initialiseResolveOwnGpu();

	// Exchange physical GPU PCI bus IDs across MPI_COMM_TYPE_SHARED to count ranks sharing each GPU
	ranks_on_this_gpu = 1;
	my_gpu_group_idx = shm_rank;
#ifdef _CUDA_ENABLED
	if (do_own)
	{
		char my_bus[64];
		std::memset(my_bus, 0, sizeof(my_bus));
		if (do_gpu_own && gpu_dev_id >= 0)
		{
			(void)cudaMotionCorrGetPciBusId(gpu_dev_id, my_bus);
		}
		std::vector<char> all_bus(static_cast<size_t>(shm_size) * 64, 0);
		MPI_Allgather(my_bus, 64, MPI_CHAR, all_bus.data(), 64, MPI_CHAR, shm_comm);

		if (my_bus[0] != '\0')
		{
			int count = 0;
			int first_rank = shm_rank;
			for (int r = 0; r < shm_size; r++)
			{
				if (std::strncmp(my_bus, all_bus.data() + static_cast<size_t>(r) * 64, 64) == 0)
				{
					if (count == 0) first_rank = r;
					count++;
				}
			}
			ranks_on_this_gpu = std::max(1, count);
			my_gpu_group_idx = first_rank;
		}
	}
#endif

	printInitialiseSummary();
}

void MotioncorrRunnerMpi::run()
{
	prepareGainReference(node->isLeader());
	MPI_Barrier(MPI_COMM_WORLD); // wait for the leader to write the gain reference

	const int64_t total_mics = static_cast<int64_t>(fn_micrographs.size());
	const bool use_shm_stealing = (shm_size == node->size);

	int barstep = 1;
	int64_t progress_total = use_shm_stealing
		? total_mics
		: ((total_mics > node->rank) ? ((total_mics - 1 - node->rank) / node->size + 1) : 0);
	if (verb > 0)
	{
		if (do_own)
			std::cout << " Correcting beam-induced motions using our own implementation ..." << std::endl;
		else if (do_motioncor2)
			std::cout << " Correcting beam-induced motions using Shawn Zheng's MOTIONCOR2 ..." << std::endl;
		else
			REPORT_ERROR("Bug: by now it should be clear whether to use MotionCor2 or our own implementation...");

		init_progress_bar(progress_total);
		barstep = XMIPP_MAX(1, progress_total / 60);
	}

	// Allocate intra-node shared-memory window on shm_comm:
	//  - Single-node (shm_size == world_size): holds atomic<int64_t> dynamic counter + gpu_alloc_counters[shm_size]
	//  - Multi-node (shm_size < world_size): holds gpu_alloc_counters[shm_size] for per-node GPU sharing
	MPI_Win shm_win = MPI_WIN_NULL;
	void *local_ptr = NULL;
	void *base_ptr = NULL;
	const size_t hdr_bytes = sizeof(ShmWorkStateHeader);
	const size_t total_shm_bytes = hdr_bytes + static_cast<size_t>(shm_size) * sizeof(int);
	const MPI_Aint alloc_bytes = (shm_rank == 0) ? static_cast<MPI_Aint>(total_shm_bytes) : 0;

	MPI_Win_allocate_shared(alloc_bytes, 1, MPI_INFO_NULL, shm_comm, &local_ptr, &shm_win);
	MPI_Aint qsize = 0;
	int qdisp = 1;
	MPI_Win_shared_query(shm_win, 0, &qsize, &qdisp, &base_ptr);

	if (shm_rank == 0)
	{
		new (base_ptr) ShmWorkStateHeader();
		reinterpret_cast<ShmWorkStateHeader*>(base_ptr)->next_imic.store(0, std::memory_order_relaxed);
		int *cnts = reinterpret_cast<int*>(static_cast<char*>(base_ptr) + hdr_bytes);
		for (int r = 0; r < shm_size; r++)
			cnts[r] = 0;
	}
	MPI_Barrier(shm_comm);

	std::atomic<int64_t> *shared_counter = &(reinterpret_cast<ShmWorkStateHeader*>(base_ptr)->next_imic);
	int *gpu_alloc_counters = reinterpret_cast<int*>(static_cast<char*>(base_ptr) + hdr_bytes);

	if (do_gpu_own && gpu_dev_id >= 0)
		shared_gpu_alloc_counter = &gpu_alloc_counters[my_gpu_group_idx];
	else
		shared_gpu_alloc_counter = NULL;

	MovieLoader::AsyncMoviePrefetcher prefetcher;
	const bool use_prefetch = do_own && total_mics > 1
	                        && (MovieLoader::AsyncMoviePrefetcher::getMoviePrefetchMode() > 0)
	                        && !isMpiPrefetchDisabled();

	// RAII local teardown guard guarantees prefetcher.stop() -> releaseGpuEngine() on throw
	// without calling collective MPI_Win_free during single-rank stack unwinding (avoids deadlock before MPI_Abort).
	struct MpiLoopGuard
	{
		MovieLoader::AsyncMoviePrefetcher &pf;
		MotioncorrRunnerMpi *self;
		~MpiLoopGuard()
		{
			pf.stop();
			self->releaseGpuEngine();
		}
	} loop_guard{prefetcher, this};

	auto enqueuePrefetchFor = [&](int64_t idx)
	{
		if (!use_prefetch || idx < 0 || idx >= total_mics)
			return;
		prefetcher.setRamBudget(local_mpi_ranks, last_movie_frame_bytes);
		MovieLoader::AsyncMoviePrefetcher::Request req;
		req.movieFn = fn_micrographs[idx];
		req.isEER = EERRenderer::isEER(req.movieFn);
		req.eer_upsampling = eer_upsampling;
		req.eer_grouping = eer_grouping;
		req.frame0 = first_frame_sum - 1;
		req.fc = (last_frame_sum > 0) ? std::max(0, last_frame_sum - first_frame_sum + 1) : -1;
		req.clamp_frames = true;
		prefetcher.enqueue(req);
	};

	int64_t strided_cursor = static_cast<int64_t>(node->rank);
	auto claimNext = [&]() -> int64_t
	{
		if (use_shm_stealing)
			return shared_counter->fetch_add(1, std::memory_order_relaxed);
		const int64_t idx = strided_cursor;
		strided_cursor += static_cast<int64_t>(node->size);
		return idx;
	};

	auto remainingAfterClaim = [&]() -> int64_t
	{
		if (use_shm_stealing)
		{
			const int64_t claimed = shared_counter->load(std::memory_order_relaxed);
			return (claimed < total_mics) ? (total_mics - claimed) : 0;
		}
		return (strided_cursor < total_mics)
			? ((total_mics - 1 - strided_cursor) / node->size + 1)
			: 0;
	};

	std::vector<MpiMotionStatRecord> local_stats;
	bool has_preclaimed = false;
	int64_t preclaimed_imic = -1;
	int64_t local_done_count = 0;
	int64_t last_bar_reported = 0;

	while (true)
	{
		int64_t imic = -1;
		if (has_preclaimed)
		{
			imic = preclaimed_imic;
			has_preclaimed = false;
		}
		else
		{
			imic = claimNext();
		}
		if (imic < 0 || imic >= total_mics)
			break;

		if (verb > 0)
		{
			if (use_shm_stealing)
			{
				const int64_t cap = (total_mics > 1) ? (total_mics - 1) : total_mics;
				const int64_t done_est = std::min(cap, shared_counter->load(std::memory_order_relaxed));
				if (done_est > last_bar_reported &&
				    (done_est - last_bar_reported >= barstep || last_bar_reported == 0))
				{
					last_bar_reported = done_est;
					progress_bar(done_est);
				}
			}
			else
			{
				const int64_t cap = (progress_total > 1) ? (progress_total - 1) : progress_total;
				const int64_t disp = std::min(cap, local_done_count);
				if (disp > last_bar_reported &&
				    (disp - last_bar_reported >= barstep || last_bar_reported == 0))
				{
					last_bar_reported = disp;
					progress_bar(disp);
				}
			}
		}

		// Abort through the pipeline_control system (stop prefetcher & release GPU before MPI_Abort!)
		if (pipeline_control_check_abort_job())
		{
			prefetcher.stop();
			releaseGpuEngine();
			MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
		}

		// Take prefetched payload for imic and apply tail-safe pre-claim ONLY when remaining > local_size!
		MovieLoader::ReusableMoviePayload payload;
		bool have_payload = false;
		if (do_own && use_prefetch)
		{
			have_payload = prefetcher.take(fn_micrographs[imic], payload);
			const int64_t rem = remainingAfterClaim();
			const bool allow_preclaim = use_shm_stealing
				? (rem > static_cast<int64_t>(shm_size))
				: (rem > 0);
			if (allow_preclaim)
			{
				const int64_t cand = claimNext();
				if (cand >= 0 && cand < total_mics)
				{
					preclaimed_imic = cand;
					has_preclaimed = true;
					enqueuePrefetchFor(preclaimed_imic);
				}
			}
		}

		// Get angpix and voltage from the optics groups:
		obsModel.opticsMdt.getValue(EMDL_CTF_VOLTAGE, voltage, optics_group_micrographs[imic] - 1);
		obsModel.opticsMdt.getValue(EMDL_MICROGRAPH_ORIGINAL_PIXEL_SIZE, angpix, optics_group_micrographs[imic] - 1);
		const RFLOAT my_pre_exp = pre_exposure + ((imic < static_cast<int64_t>(pre_exposure_todo.size())) ? pre_exposure_todo[imic] : 0.0);

		bool result = false;
		if (do_own)
		{
			Micrograph mic;
			mic.pre_exposure = my_pre_exp;
			result = executeOwnMotionCorrectionWithPrefetch(fn_micrographs[imic], mic, have_payload ? &payload : NULL);
			if (result)
			{
				saveModel(mic);
				plotShifts(fn_micrographs[imic], mic);
				if (imic < static_cast<int64_t>(ori_index_for_micrographs.size()) && ori_index_for_micrographs[imic] >= 0)
				{
					RFLOAT st_tot = 0., st_early = 0., st_late = 0.;
					computeMicMotionStats(mic, dose_motionstats_cutoff, st_tot, st_early, st_late);
					local_stats.push_back(MpiMotionStatRecord{
						static_cast<int64_t>(ori_index_for_micrographs[imic]),
						static_cast<double>(st_tot),
						static_cast<double>(st_early),
						static_cast<double>(st_late)
					});
				}
			}
		}
		else if (do_motioncor2)
		{
			Micrograph mic(fn_micrographs[imic], fn_gain_reference, bin_factor, eer_upsampling, eer_grouping);
			mic.pre_exposure = my_pre_exp;
			result = executeMotioncor2(mic, node->rank);
			if (result)
			{
				saveModel(mic);
				plotShifts(fn_micrographs[imic], mic);
				if (imic < static_cast<int64_t>(ori_index_for_micrographs.size()) && ori_index_for_micrographs[imic] >= 0)
				{
					RFLOAT st_tot = 0., st_early = 0., st_late = 0.;
					computeMicMotionStats(mic, dose_motionstats_cutoff, st_tot, st_early, st_late);
					local_stats.push_back(MpiMotionStatRecord{
						static_cast<int64_t>(ori_index_for_micrographs[imic]),
						static_cast<double>(st_tot),
						static_cast<double>(st_early),
						static_cast<double>(st_late)
					});
				}
			}
		}
		else
		{
			REPORT_ERROR("Bug: by now it should be clear whether to use MotionCor2 or Unblur...");
		}

		local_done_count++;
	}

	// Mandatory ordered teardown: stop prefetcher -> release GPU engine -> barrier -> MPI_Win_free!
	prefetcher.stop();
	releaseGpuEngine();
	MPI_Barrier(shm_comm);
	if (shm_win != MPI_WIN_NULL)
	{
		MPI_Win_free(&shm_win);
		shm_win = MPI_WIN_NULL;
	}

	if (verb > 0)
		progress_bar(progress_total);

	// MPI_Gatherv (ori_imic, sum_total, sum_early, sum_late) for successful movies ONLY -> rank 0 skips NAS .star re-reads!
	const int my_stat_count = static_cast<int>(local_stats.size());
	std::vector<int> recv_counts;
	if (node->isLeader())
		recv_counts.resize(node->size, 0);

	MPI_Gather(&my_stat_count, 1, MPI_INT,
	           node->isLeader() ? recv_counts.data() : NULL, 1, MPI_INT,
	           0, MPI_COMM_WORLD);

	std::vector<int> byte_counts, byte_displs;
	std::vector<MpiMotionStatRecord> all_stats;
	if (node->isLeader())
	{
		byte_counts.resize(node->size, 0);
		byte_displs.resize(node->size, 0);
		int total_records = 0;
		for (int r = 0; r < node->size; r++)
		{
			byte_counts[r] = recv_counts[r] * static_cast<int>(sizeof(MpiMotionStatRecord));
			byte_displs[r] = total_records * static_cast<int>(sizeof(MpiMotionStatRecord));
			total_records += recv_counts[r];
		}
		all_stats.resize(total_records);
	}

	MPI_Gatherv(
		local_stats.empty() ? NULL : local_stats.data(),
		my_stat_count * static_cast<int>(sizeof(MpiMotionStatRecord)),
		MPI_BYTE,
		all_stats.empty() ? NULL : all_stats.data(),
		node->isLeader() ? byte_counts.data() : NULL,
		node->isLeader() ? byte_displs.data() : NULL,
		MPI_BYTE,
		0,
		MPI_COMM_WORLD);

	MPI_Barrier(MPI_COMM_WORLD);

	// Only the leader writes the joined result file
	if (node->isLeader())
	{
		cached_motion_stats.clear();
		for (const auto &rec : all_stats)
		{
			MicMotionStats st;
			st.ori_imic = static_cast<long int>(rec.ori_imic);
			st.sum_total = static_cast<RFLOAT>(rec.sum_total);
			st.sum_early = static_cast<RFLOAT>(rec.sum_early);
			st.sum_late = static_cast<RFLOAT>(rec.sum_late);
			cached_motion_stats[st.ori_imic] = st;
		}
		generateLogFilePDFAndWriteStarFiles();
	}
}
