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
#include "src/ctffind_runner_mpi.h"
#include <algorithm>
#include <atomic>
#include <exception>
#include <cstring>
#include <new>
#include <semaphore.h>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct CtffindShmSharedState
{
	std::atomic<long int> next_mic;
	std::atomic<long int> completed_mics;
	std::atomic<int>      abort_flag;
	sem_t                 io_sem;
};

static void initEmptyMpiResult(CtffindMicrographResult &r, long int orig_idx)
{
	std::memset(&r, 0, sizeof(r));
	r.orig_index    = orig_idx;
	r.valid         = 0;
	r.has_tilt      = 0;
	r.has_thickness = 0;
	r.maxres        = -999.;
	r.valscore      = -999.;
	r.phaseshift    = -999.;
}

} // anonymous namespace

void CtffindRunnerMpi::read(int argc, char **argv)
{
	// Define a new MpiNode
	node = new MpiNode(argc, argv);

	// First read in non-parallelisation-dependent variables
	CtffindRunner::read(argc, argv);

	// Don't put any output to screen for mpi followers
	verb = (node->isLeader()) ? 1 : 0;

	// Print out MPI info
	printMpiNodesMachineNames(*node);
}

void CtffindRunnerMpi::initialise(bool is_leader)
{
	fn_shell = "/bin/sh";
	char *shell_name = std::getenv("RELION_SHELL");
	if (shell_name != NULL)
		fn_shell = std::string(shell_name);

	// 1. Resolve CTFFIND executable & probe version ONCE on rank 0, then MPI_Bcast
	int probe_info[6] = {0, 0, 0, 0, 0, 0};
	int exe_len = 0;
	std::string exe_str;

	if (is_leader)
	{
		resolveCtffindExecutable();
		probeCtffindExecutable();
		exe_str = std::string(fn_ctffind_exe);
		exe_len = (int)exe_str.size();
		probe_info[0] = ctffind_ver_major;
		probe_info[1] = ctffind_ver_minor;
		probe_info[2] = ctffind_ver_patch;
		probe_info[3] = is_ctffind4 ? 1 : 0;
		probe_info[4] = is_ctffind5 ? 1 : 0;
		probe_info[5] = supports_batch_stdin ? 1 : 0;
	}

	MPI_Bcast(probe_info, 6, MPI_INT, 0, MPI_COMM_WORLD);
	MPI_Bcast(&exe_len, 1, MPI_INT, 0, MPI_COMM_WORLD);
	if (!is_leader)
		exe_str.resize((size_t)exe_len);
	if (exe_len > 0)
		MPI_Bcast(&exe_str[0], exe_len, MPI_CHAR, 0, MPI_COMM_WORLD);

	fn_ctffind_exe       = exe_str;
	ctffind_ver_major    = probe_info[0];
	ctffind_ver_minor    = probe_info[1];
	ctffind_ver_patch    = probe_info[2];
	is_ctffind4          = (probe_info[3] != 0);
	is_ctffind5          = (probe_info[4] != 0);
	supports_batch_stdin = (probe_info[5] != 0);

	validateCtffindOptions();

	if (fn_out[fn_out.length() - 1] != '/')
		fn_out += "/";

	// 2. Load input micrographs STAR file
	std::vector<FileName> fn_mic_given_all, fn_mic_ctf_given_all;
	std::vector<int> optics_group_given_all;
	std::vector<RFLOAT> pre_exp_given_all, nom_def_given_all;
	loadInputMicrographs(fn_mic_given_all, fn_mic_ctf_given_all, optics_group_given_all,
	                     pre_exp_given_all, nom_def_given_all);

	const long int n_given = (long int)fn_mic_given_all.size();

	// 3. Rank-0-only --only_do_unfinished scan + MPI_Bcast of done bitmask (eliminates P x N NFS log reads!)
	std::vector<unsigned char> done_mask((size_t)n_given, 0);
	if (continue_old && n_given > 0)
	{
		if (is_leader)
		{
			EMDLabel pix_label = (is_tomo) ? EMDL_TOMO_TILT_SERIES_PIXEL_SIZE : EMDL_MICROGRAPH_PIXEL_SIZE;
			for (long int imic = 0; imic < n_given; imic++)
			{
				FileName fn_microot = fn_mic_ctf_given_all[imic].withoutExtension();
				CtffindMicrographResult tmp_res;
				RFLOAT mic_apix = -1.;
				obsModel.opticsMdt.getValue(pix_label, mic_apix, optics_group_given_all[imic] - 1);
				if (getCtffindResults(fn_microot, fn_mic_ctf_given_all[imic], mic_apix, tmp_res, false))
					done_mask[imic] = 1;
			}
		}
		MPI_Bcast(done_mask.data(), (int)n_given, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
	}

	optics_group_micrographs_all.clear();
	fn_micrographs_all.clear();
	fn_micrographs_ctf_all.clear();
	pre_exposure_micrographs_all.clear();
	nominal_defocus_micrographs_all.clear();

	optics_group_micrographs.clear();
	fn_micrographs.clear();
	fn_micrographs_ctf.clear();
	pre_exposure_micrographs.clear();
	nominal_defocus_micrographs.clear();
	mic_to_all_idx.clear();

	bool warned = false;
	for (long int imic = 0; imic < n_given; imic++)
	{
		bool ignore_this = false;
		bool process_this = (done_mask[imic] == 0);

		if (do_at_most >= 0 && (long)fn_micrographs.size() >= do_at_most)
		{
			if (process_this)
			{
				ignore_this = true;
				process_this = false;
				if (is_leader && !warned)
				{
					warned = true;
					std::cout << "NOTE: processing of some micrographs will be skipped as requested by --do_at_most" << std::endl;
				}
			}
		}

		long int all_idx = -1;
		if (!ignore_this)
		{
			all_idx = (long int)fn_micrographs_all.size();
			optics_group_micrographs_all.push_back(optics_group_given_all[imic]);
			fn_micrographs_all.push_back(fn_mic_given_all[imic]);
			fn_micrographs_ctf_all.push_back(fn_mic_ctf_given_all[imic]);
			if (is_tomo)
			{
				pre_exposure_micrographs_all.push_back(pre_exp_given_all[imic]);
				if (!nom_def_given_all.empty())
					nominal_defocus_micrographs_all.push_back(nom_def_given_all[imic]);
			}
		}

		if (process_this)
		{
			optics_group_micrographs.push_back(optics_group_given_all[imic]);
			fn_micrographs.push_back(fn_mic_given_all[imic]);
			fn_micrographs_ctf.push_back(fn_mic_ctf_given_all[imic]);
			mic_to_all_idx.push_back(all_idx);
			if (is_tomo)
			{
				pre_exposure_micrographs.push_back(pre_exp_given_all[imic]);
				if (!nom_def_given_all.empty())
					nominal_defocus_micrographs.push_back(nom_def_given_all[imic]);
			}
		}
	}

	if (is_leader && do_at_most >= 0)
	{
		std::cout << fn_mic_given_all.size() << " micrographs were given but we process only ";
		std::cout << do_at_most << " micrographs as specified in --do_at_most." << std::endl;
	}

	// 4. Rank-0-only directory creation (and legacy CTFFIND 3 symlinks if !is_ctffind4)
	if (is_leader)
	{
		createOutputDirectoriesAndLegacySymlinks();
	}

	if (verb > 0)
	{
		std::cout << " Using CTFFIND executable in: " << fn_ctffind_exe;
		if (ctffind_ver_major > 0)
		{
			std::cout << " (version " << ctffind_ver_major << "." << ctffind_ver_minor << "." << ctffind_ver_patch;
			if (supports_batch_stdin) std::cout << ", persistent --batch-stdin";
			std::cout << ")";
		}
		std::cout << std::endl;
		std::cout << " to estimate CTF parameters for the following micrographs: " << std::endl;
		if (continue_old)
			std::cout << " (skipping all micrographs for which a logfile with Final values already exists " << std::endl;
		for (unsigned int i = 0; i < fn_micrographs.size(); ++i)
			std::cout << "  * " << fn_micrographs[i] << std::endl;
	}
}

void CtffindRunnerMpi::run()
{
	in_memory_results.clear();
	std::vector<CtffindMicrographResult> local_results;

	if (!do_only_join_results && !fn_micrographs.empty())
	{
		const long int n_mics = (long int)fn_micrographs.size();
		const std::vector<OpticsCtfParams> optics_params = extractOpticsParams();

		// Create intra-node shared-memory communicator for dynamic work-stealing + 4-slot NAS IO semaphore
		MPI_Comm shm_comm = MPI_COMM_NULL;
		MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, node->rank, MPI_INFO_NULL, &shm_comm);
		int local_rank = 0, local_size = 1;
		MPI_Comm_rank(shm_comm, &local_rank);
		MPI_Comm_size(shm_comm, &local_size);

		const bool single_node_dynamic = (local_size == node->size);
		const int  io_slots            = getCtffindIoThreads();

		MPI_Win shm_win = MPI_WIN_NULL;
		void   *shm_ptr = NULL;
		MPI_Aint alloc_bytes = (local_rank == 0) ? (MPI_Aint)sizeof(CtffindShmSharedState) : (MPI_Aint)0;
		MPI_Win_allocate_shared(alloc_bytes, (int)sizeof(long int), MPI_INFO_NULL, shm_comm, &shm_ptr, &shm_win);

		CtffindShmSharedState *shm = NULL;
		if (local_rank == 0)
		{
			shm = new (shm_ptr) CtffindShmSharedState();
			shm->next_mic.store(0, std::memory_order_relaxed);
			shm->completed_mics.store(0, std::memory_order_relaxed);
			shm->abort_flag.store(0, std::memory_order_relaxed);
			sem_init(&shm->io_sem, 1 /* pshared */, (unsigned int)io_slots);
		}
		else
		{
			MPI_Aint qsize = 0;
			int qdisp = 0;
			void *baseptr = NULL;
			MPI_Win_shared_query(shm_win, 0, &qsize, &qdisp, &baseptr);
			shm = reinterpret_cast<CtffindShmSharedState*>(baseptr);
		}
		MPI_Barrier(shm_comm);

		const int barstep = XMIPP_MAX(1, (int)(n_mics / 60));
		if (verb > 0)
		{
			if (is_ctffind5 || ctffind_ver_major >= 5)
				std::cout << " Estimating CTF parameters using CTFFIND 5.0 (Elferich, Kong, Zivanov & Grigorieff) ..." << std::endl;
			else if (is_ctffind4)
				std::cout << " Estimating CTF parameters using Alexis Rohou's and Niko Grigorieff's CTFFIND4.1 ..." << std::endl;
			else
				std::cout << " Estimating CTF parameters using Niko Grigorieff's CTFFIND ..." << std::endl;
			init_progress_bar(single_node_dynamic ? n_mics : XMIPP_MAX(1L, (n_mics + node->size - 1) / node->size));
		}

		std::exception_ptr rank_ex = nullptr;
		if (is_ctffind4)
		{
			initStageDir();

			// Thread split per MPI rank: honor --j (1 by default in MPI, or hybrid MPI + --j)
			const int total_threads   = std::max(1, nr_threads);
			const int target_per_rank = std::max<int>(1, (int)((n_mics + node->size - 1) / node->size));
			const int n_workers       = std::min(total_threads, target_per_rank);
			const int inner_threads   = std::max(1, total_threads / n_workers);

			// Spawn persistent --batch-stdin workers sequentially on the main thread BEFORE #pragma omp parallel!
			std::vector<CtffindBatchWorker*> workers((size_t)n_workers, NULL);
			if (supports_batch_stdin)
			{
				for (int w = 0; w < n_workers; w++)
					workers[w] = spawnBatchWorker(inner_threads);
			}

			// Multi-node strided index counter (used only when local_size < node->size)
			std::atomic<long int> strided_step(0);
			long int last_bar_reported = 0;
			std::vector<std::vector<CtffindMicrographResult> > thread_results((size_t)n_workers);
			std::atomic<bool> has_error(false);
			std::exception_ptr caught_ex;

#pragma omp parallel num_threads(n_workers) if(n_workers > 1)
			{
				int tid = 0;
#ifdef _OPENMP
				tid = omp_get_thread_num();
#endif
				CtffindBatchWorker *my_worker = (tid < n_workers) ? workers[tid] : NULL;
				while (true)
				{
					if (shm->abort_flag.load(std::memory_order_relaxed) || has_error.load(std::memory_order_relaxed))
						break;

					long int imic = -1;
					if (single_node_dynamic)
					{
						imic = shm->next_mic.fetch_add(1, std::memory_order_relaxed);
					}
					else
					{
						long int k = strided_step.fetch_add(1, std::memory_order_relaxed);
						imic = (long int)node->rank + k * (long int)node->size;
					}
					if (imic >= n_mics)
						break;

					if (tid == 0 && pipeline_control_check_abort_job())
					{
						shm->abort_flag.store(1, std::memory_order_relaxed);
						break;
					}

					try
					{
						CtffindMicrographResult res;
						initEmptyMpiResult(res, mic_to_all_idx[imic]);
						executeCtffind4(imic, optics_params[imic], tid, inner_threads, my_worker, &shm->io_sem, &res);

						if (res.valid)
							thread_results[tid].push_back(res);

						if (single_node_dynamic)
						{
							long int finished = shm->completed_mics.fetch_add(1, std::memory_order_relaxed) + 1;
							if (verb > 0)
							{
								const long int disp = (n_mics > 1) ? XMIPP_MIN(finished, n_mics - 1) : finished;
#pragma omp critical(ctffind_mpi_progress_bar)
								{
									if (disp > last_bar_reported &&
									    (disp - last_bar_reported >= barstep || last_bar_reported == 0))
									{
										last_bar_reported = disp;
										progress_bar(disp);
									}
								}
							}
						}
						else if (verb > 0)
						{
							long int done_rank = (long int)thread_results[tid].size();
							long int est_total = XMIPP_MAX(1L, (n_mics + node->size - 1) / node->size);
							long int rstep = XMIPP_MAX(1L, est_total / 60);
							if (tid == 0)
							{
								const long int disp = (est_total > 1)
									? XMIPP_MIN(done_rank * n_workers, est_total - 1)
									: est_total;
								if (disp > last_bar_reported &&
								    (disp - last_bar_reported >= rstep || last_bar_reported == 0))
								{
									last_bar_reported = disp;
									progress_bar(disp);
								}
							}
						}
					}
					catch (...)
					{
#pragma omp critical(ctffind_mpi_omp_err)
						{
							if (!has_error.load(std::memory_order_relaxed))
							{
								caught_ex = std::current_exception();
								has_error.store(true, std::memory_order_relaxed);
								shm->abort_flag.store(2, std::memory_order_release);
							}
						}
						break;
					}
				}
				if (tid < n_workers)
					workers[tid] = my_worker;
			}

			// Reap all persistent workers cleanly before MPI collectives
			for (int w = 0; w < n_workers; w++)
			{
				destroyBatchWorker(workers[w]);
				workers[w] = NULL;
			}
			cleanupStageDir();

			if (caught_ex)
			{
				rank_ex = caught_ex;
			}
			else
			{
				for (int w = 0; w < n_workers; w++)
				{
					local_results.insert(local_results.end(), thread_results[w].begin(), thread_results[w].end());
				}
			}
		}
		else
		{
			// Legacy CTFFIND 3 MPI path
			long int my_first_micrograph, my_last_micrograph;
			divide_equally(n_mics, node->size, node->rank, my_first_micrograph, my_last_micrograph);
			for (long int imic = my_first_micrograph; imic <= my_last_micrograph; imic++)
			{
				if (pipeline_control_check_abort_job())
				{
					shm->abort_flag.store(1, std::memory_order_relaxed);
					break;
				}
				Cs = optics_params[imic].Cs;
				Voltage = optics_params[imic].Voltage;
				AmplitudeConstrast = optics_params[imic].AmplitudeContrast;
				angpix = optics_params[imic].angpix;
				executeCtffind3(imic);
				if (verb > 0 && imic % barstep == 0)
					progress_bar(imic - my_first_micrograph);
			}
		}

		MPI_Barrier(shm_comm);
		const int abort_val = shm->abort_flag.load(std::memory_order_acquire);
		if (local_rank == 0)
		{
			sem_destroy(&shm->io_sem);
		}
		MPI_Win_free(&shm_win);
		MPI_Comm_free(&shm_comm);

		if (rank_ex)
		{
			cleanupStageDir();
			std::rethrow_exception(rank_ex);
		}
		if (abort_val == 2)
		{
			cleanupStageDir();
			MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_FAILURE);
		}
		if (abort_val == 1)
		{
			cleanupStageDir();
			MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
		}

		if (verb > 0)
		{
			progress_bar(single_node_dynamic ? n_mics : XMIPP_MAX(1L, (n_mics + node->size - 1) / node->size));
		}
	}

	MPI_Barrier(MPI_COMM_WORLD);

	// MPI_Gatherv of parsed result structs so rank 0 does zero redundant NFS re-reads in joinCtffindResults()
	if (!do_only_join_results && is_ctffind4 && !fn_micrographs.empty())
	{
		MPI_Datatype result_type;
		MPI_Type_contiguous((int)sizeof(CtffindMicrographResult), MPI_BYTE, &result_type);
		MPI_Type_commit(&result_type);

		int local_count = (int)local_results.size();
		std::vector<int> recv_counts;
		std::vector<int> displs;
		if (node->isLeader())
		{
			recv_counts.assign((size_t)node->size, 0);
			displs.assign((size_t)node->size, 0);
		}

		MPI_Gather(&local_count, 1, MPI_INT,
		           node->isLeader() ? recv_counts.data() : NULL, 1, MPI_INT,
		           0, MPI_COMM_WORLD);

		std::vector<CtffindMicrographResult> gathered;
		if (node->isLeader())
		{
			int total_gathered = 0;
			for (int r = 0; r < node->size; r++)
			{
				displs[r] = total_gathered;
				total_gathered += recv_counts[r];
			}
			gathered.resize((size_t)total_gathered);
		}

		MPI_Gatherv(local_results.empty() ? NULL : local_results.data(), local_count, result_type,
		            (node->isLeader() && !gathered.empty()) ? gathered.data() : NULL,
		            node->isLeader() ? recv_counts.data() : NULL,
		            node->isLeader() ? displs.data() : NULL,
		            result_type, 0, MPI_COMM_WORLD);

		MPI_Type_free(&result_type);

		if (node->isLeader())
		{
			in_memory_results.resize(fn_micrographs_all.size());
			for (size_t i = 0; i < in_memory_results.size(); i++)
				initEmptyMpiResult(in_memory_results[i], (long int)i);

			for (size_t i = 0; i < gathered.size(); i++)
			{
				long int idx = gathered[i].orig_index;
				if (gathered[i].valid && idx >= 0 && idx < (long int)in_memory_results.size())
					in_memory_results[idx] = gathered[i];
			}
		}
	}

	// Only the leader writes the joined result file
	if (node->isLeader())
	{
		joinCtffindResults();
	}
}
