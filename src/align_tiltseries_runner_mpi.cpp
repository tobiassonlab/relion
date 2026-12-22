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
#include "src/align_tiltseries_runner_mpi.h"
#include "src/jaz/tomography/tomo_neon_opt.h"
#include <atomic>
#include <new>

namespace {

struct AlignTiltseriesShmState
{
    std::atomic<long int> next_tomo;
    std::atomic<long int> completed_tomos;
    std::atomic<int>      abort_flag;
};

} // anonymous namespace

void AlignTiltseriesRunnerMpi::read(int argc, char **argv)
{
    // Define a new MpiNode
    node = new MpiNode(argc, argv);

    // First read in non-parallelisation-dependent variables
    AlignTiltseriesRunner::read(argc, argv);

    // Don't put any output to screen for mpi followers
    verb = (node->isLeader()) ? 1 : 0;

    // Possibly also read parallelisation-dependent variables here

    // Print out MPI info
    printMpiNodesMachineNames(*node);
}

void AlignTiltseriesRunnerMpi::run()
{
    const long int n_tomos = static_cast<long int>(idx_tomograms.size());

    if (relion_tomo::cpuOptMode() > 0 && node->size > 1 && n_tomos > 0)
    {
        // Dynamic work-stealing across intra-node MPI ranks (zero stall while ranks block in system(),
        // zero deadlock when n_tomos < node->size), with strided fallback across multiple nodes.
        MPI_Comm shm_comm = MPI_COMM_NULL;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, node->rank, MPI_INFO_NULL, &shm_comm);
        int local_rank = 0, local_size = 1;
        MPI_Comm_rank(shm_comm, &local_rank);
        MPI_Comm_size(shm_comm, &local_size);

        const bool single_node_dynamic = (local_size == node->size);

        MPI_Win shm_win = MPI_WIN_NULL;
        void *shm_ptr = NULL;
        MPI_Aint alloc_bytes = (local_rank == 0) ? static_cast<MPI_Aint>(sizeof(AlignTiltseriesShmState)) : static_cast<MPI_Aint>(0);
        MPI_Win_allocate_shared(alloc_bytes, static_cast<int>(sizeof(long int)), MPI_INFO_NULL, shm_comm, &shm_ptr, &shm_win);

        AlignTiltseriesShmState *shm = NULL;
        if (local_rank == 0)
        {
            shm = new (shm_ptr) AlignTiltseriesShmState();
            shm->next_tomo.store(0, std::memory_order_relaxed);
            shm->completed_tomos.store(0, std::memory_order_relaxed);
            shm->abort_flag.store(0, std::memory_order_relaxed);
        }
        else
        {
            MPI_Aint qsize = 0;
            int qdisp = 0;
            void *baseptr = NULL;
            MPI_Win_shared_query(shm_win, 0, &qsize, &qdisp, &baseptr);
            shm = reinterpret_cast<AlignTiltseriesShmState*>(baseptr);
        }
        MPI_Barrier(shm_comm);

        const long int prog_total = single_node_dynamic
            ? n_tomos
            : XMIPP_MAX(1L, (n_tomos + node->size - 1) / node->size);
        const long int barstep = XMIPP_MAX(1L, prog_total / 60);
        if (verb > 0)
        {
            std::cout << " Aligning tilt series ..." << std::endl;
            init_progress_bar(prog_total);
        }

        if (single_node_dynamic)
        {
            while (true)
            {
                if (shm->abort_flag.load(std::memory_order_relaxed) != 0)
                    break;

                if (pipeline_control_check_abort_job())
                {
                    shm->abort_flag.store(1, std::memory_order_relaxed);
                    break;
                }

                long int itomo = shm->next_tomo.fetch_add(1, std::memory_order_relaxed);
                if (itomo >= n_tomos)
                    break;

                if (do_aretomo)
                {
                    executeAreTomo(idx_tomograms[itomo], node->rank);
                }
                else if (do_imod_fiducials || do_imod_patchtrack)
                {
                    executeIMOD(idx_tomograms[itomo], node->rank);
                }

                long int finished = shm->completed_tomos.fetch_add(1, std::memory_order_relaxed) + 1;
                if (verb > 0 && (finished % barstep == 0 || finished == n_tomos))
                    progress_bar(finished);
            }
        }
        else
        {
            long int local_done = 0;
            for (long int itomo = node->rank; itomo < n_tomos; itomo += node->size)
            {
                if (shm->abort_flag.load(std::memory_order_relaxed) != 0)
                    break;

                if (pipeline_control_check_abort_job())
                {
                    shm->abort_flag.store(1, std::memory_order_relaxed);
                    break;
                }

                if (do_aretomo)
                {
                    executeAreTomo(idx_tomograms[itomo], node->rank);
                }
                else if (do_imod_fiducials || do_imod_patchtrack)
                {
                    executeIMOD(idx_tomograms[itomo], node->rank);
                }

                local_done++;
                if (verb > 0 && (local_done % barstep == 0 || local_done == prog_total))
                    progress_bar(local_done);
            }
        }

        MPI_Barrier(shm_comm);
        const bool was_aborted = (shm->abort_flag.load(std::memory_order_relaxed) != 0);
        MPI_Win_free(&shm_win);
        MPI_Comm_free(&shm_comm);

        if (was_aborted)
            MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);

        if (verb > 0)
            progress_bar(prog_total);

        MPI_Barrier(MPI_COMM_WORLD);
        return;
    }

    // Stock static divide_equally path
    long int my_first_tomogram, my_last_tomogram, my_nr_tomograms;
    divide_equally(idx_tomograms.size(), node->size, node->rank, my_first_tomogram, my_last_tomogram);
    my_nr_tomograms = my_last_tomogram - my_first_tomogram + 1;

    int barstep;
    if (verb > 0)
    {
        std::cout << " Aligning tilt series ..." << std::endl;
        init_progress_bar(my_nr_tomograms);
        barstep = XMIPP_MAX(1, my_nr_tomograms / 60);
    }

    std::vector<std::string> allmicnames;
    for (long int itomo = my_first_tomogram; itomo <= my_last_tomogram; itomo++)
    {

        // Abort through the pipeline_control system
        if (pipeline_control_check_abort_job())
            MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);

        if (do_aretomo)
        {
            executeAreTomo(idx_tomograms[itomo], node->rank);
        }
        else if (do_imod_fiducials || do_imod_patchtrack)
        {
            executeIMOD(idx_tomograms[itomo], node->rank);
        }

        if (verb > 0 && itomo % barstep == 0) progress_bar(itomo);

    }

    if (verb > 0) progress_bar(my_nr_tomograms);

    MPI_Barrier(MPI_COMM_WORLD);

}
