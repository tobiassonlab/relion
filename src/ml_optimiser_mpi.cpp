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
#include "src/ml_optimiser_mpi.h"
#include "src/peer_memory.h"
#include "src/ml_optimiser.h"
#include "src/cpu_skip_align_kernels.h"
#include "src/blush_daemon.h"
#include "src/pool_prefetch.h"
#include "src/local_cache.h"
#include "src/acc/acc_ctf_cache_job.h"
#include "src/i49_writer.h"
#include <sys/statvfs.h>
#ifdef __linux__
#include <sys/vfs.h>
#endif
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#endif
#include <fstream>
#include <sstream>
#ifdef _CUDA_ENABLED
	#include "src/acc/cuda/cuda_ml_optimiser.h"
	#include "src/acc/cuda/cuda_settings.h"
	#include "src/acc/cuda/cuda_mask_create.h"
	#include "src/acc/cuda/vdam_gpu_mstep.h"
#elif _HIP_ENABLED
	#include "src/acc/hip/hip_ml_optimiser.h"
#elif _SYCL_ENABLED
    #include <vector>
	#include <cstring>
	#include <tuple>
    #include <algorithm>
    #include "src/acc/sycl/sycl_ml_optimiser.h"
#elif ALTCPU
	#include <tbb/tbb.h>
	#include "src/acc/cpu/cpu_ml_optimiser.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <deque>
#include <limits>
#include <memory>
#include <exception>
#include <thread>
#ifdef _OPENMP
#include <omp.h>
#endif

// SPA-4: Multi-Body M-step & setup pipelining toggle:
//   0 = synchronous stock execution (forced when RELION_STOCK_PARITY=1)
//   1 = overlapped CPU/GPU/MPI Multi-Body pipelining + direct-to-GPU PPref upload (default)
//   2 = live self-check vs synchronous execution (fails loudly on mismatch)
static int multibodyMstepPipeMode()
{
	static const int mode = []() -> int {
		const char *sp = std::getenv("RELION_STOCK_PARITY");
		if (sp != NULL && sp[0] != '\0' && std::atoi(sp) != 0)
			return 0;
		const char *e = std::getenv("RELION_MULTIBODY_MSTEP_PIPE");
		if (e == NULL || e[0] == '\0')
			return 1;
		const int v = std::atoi(e);
		return v < 0 ? 0 : (v > 2 ? 2 : v);
	}();
	return mode;
}

#ifdef _CUDA_ENABLED
static std::vector<bool> computeMultibodyHostReadMask(const MlModel &model)
{
	const int n_ppref = (int)model.PPref.size();
	std::vector<bool> host_read(n_ppref, false);
	for (int ib = 0; ib < model.nr_bodies; ib++)
		for (int ob = 0; ob < model.nr_bodies; ob++)
			if (ib != ob)
			{
				const int e = DIRECT_A2D_ELEM(model.pointer_body_overlap, ib, ob);
				if (e >= 0 && e < n_ppref)
					host_read[e] = true;
			}
	return host_read;
}
#endif

// I102: multi-body host-memory helpers.
//  - RELION_MULTIBODY_HOST_MEM=0 keeps the stock lifetime of the host projectors (PPref); 1 (default) and 2 release them
//    early (see MlModel::multibodyHostMemMode()).
//  - RELION_MULTIBODY_HOST_MEM_LOG=1 prints one "I102_MEM" line per rank and phase (RSS, HWM and the main model
//    arrays); =2 also prints an FNV-1a hash of every host projector ("I102_PPREF_HASH") to compare runs.
static bool i102PprefRelease()
{
	return MlModel::multibodyHostMemMode() >= 1;
}

static int i102LogLevel()
{
	static const int lvl = []() { const char *e = getenv("RELION_MULTIBODY_HOST_MEM_LOG"); return (e != NULL) ? atoi(e) : 0; }();
	return lvl;
}

static bool i102MemLogOn()
{
	return i102LogLevel() >= 1;
}

// RELION_MULTIBODY_HOST_MEM_LOG=2: FNV-1a hash of every host projector, to compare runs with and without compact masks.
static void i102PprefHash(int rank, int iter, const MlModel &model)
{
	if (i102LogLevel() < 2)
		return;
	for (size_t e = 0; e < model.PPref.size(); e++)
	{
		const unsigned char *p = (const unsigned char *)MULTIDIM_ARRAY(model.PPref[e].data);
		const size_t nb = (p != NULL) ? ((size_t)MULTIDIM_SIZE(model.PPref[e].data) * sizeof(Complex)) : 0;
		unsigned long long h = 1469598103934665603ULL;
		for (size_t k = 0; k < nb; k++)
		{
			h ^= p[k];
			h *= 1099511628211ULL;
		}
		printf("I102_PPREF_HASH rank=%d iter=%d entry=%d bytes=%zu fnv=%016llx\n", rank, iter, (int)e, nb, h);
	}
	fflush(stdout);
}

static void i102MemLog(int rank, int iter, const char *phase, const MlModel &model, const MlWsumModel &wsum)
{
	if (!i102MemLogOn())
		return;
	long rss_kb = -1, hwm_kb = -1;
	std::ifstream st("/proc/self/status");
	std::string line;
	while (std::getline(st, line))
	{
		if (line.compare(0, 6, "VmRSS:") == 0) rss_kb = atol(line.c_str() + 6);
		else if (line.compare(0, 6, "VmHWM:") == 0) hwm_kb = atol(line.c_str() + 6);
	}
	double masks = 0., iref = 0., ppref = 0., bpref = 0.;
	masks = model.bodyMaskBytes();
	for (size_t i = 0; i < model.Iref.size(); i++) iref += (double)MULTIDIM_SIZE(model.Iref[i]) * sizeof(RFLOAT);
	for (size_t i = 0; i < model.PPref.size(); i++)
		if (model.PPref[i].data.data != NULL)
			ppref += (double)MULTIDIM_SIZE(model.PPref[i].data) * sizeof(Complex);
	for (size_t i = 0; i < wsum.BPref.size(); i++)
		bpref += (double)MULTIDIM_SIZE(wsum.BPref[i].data) * sizeof(Complex) + (double)MULTIDIM_SIZE(wsum.BPref[i].weight) * sizeof(RFLOAT);
	const double MiB = 1024. * 1024.;
	printf("I102_MEM rank=%d iter=%d phase=%s rss_MiB=%ld hwm_MiB=%ld masks_MiB=%.0f iref_MiB=%.0f ppref_MiB=%.0f bpref_alloc_MiB=%.0f n_masks=%d n_ppref=%d\n",
	       rank, iter, phase, rss_kb / 1024, hwm_kb / 1024, masks / MiB, iref / MiB, ppref / MiB, bpref / MiB,
	       (int)model.masks_bodies.size(), (int)model.PPref.size());
	fflush(stdout);
}

//#define PRINT_GPU_MEM_INFO
//#define DEBUG
//#define DEBUG_MPIEXP2

#ifdef TIMING
        int TIMING_MPIPACK, TIMING_MPIWAIT, TIMING_MPICOMBINEDISC, TIMING_MPICOMBINENETW, TIMING_MPISLAVEWORK;
        int TIMING_MPISLAVEWAIT1, TIMING_MPISLAVEWAIT2, TIMING_MPISLAVEWAIT3;
		#define RCTIC(timer,label) (timer.tic(label))
		#define RCTOC(timer,label) (timer.toc(label))
#else
		#define RCTIC(timer,label)
    	#define RCTOC(timer,label)
#endif

void MlOptimiserMpi::read(int argc, char **argv)
{
#ifdef DEBUG
    std::cerr<<"MlOptimiserMpi::read Entering "<<std::endl;
#endif

    // Define a new MpiNode
    node = new MpiNode(argc, argv);
    is_mpi_run = (node->size > 1);
    is_mpi_leader = (node->size > 1 && node->isLeader());

    if (node->isLeader())
    	PRINT_VERSION_INFO();

    // First read in non-parallelisation-dependent variables
    MlOptimiser::read(argc, argv, node->rank);

    int mpi_section = parser.addSection("MPI options");
    halt_all_followers_except_this = textToInteger(parser.getOption("--halt_all_followers_except", "For debugging: keep all followers except this one waiting", "-1"));
    do_keep_debug_reconstruct_files  = parser.checkOption("--keep_debug_reconstruct_files", "For debugging: keep temporary data and weight files for debug-reconstructions.");

    // Don't put any output to screen for mpi followers
    ori_verb = verb;
    if (verb != 0)
    	verb = (node->isLeader()) ? ori_verb : 0;

//#define DEBUG_BODIES
#ifdef DEBUG_BODIES
    verb = (node->rank==1) ? ori_verb : 0;
#endif

    // TMP for debugging only
    //if (node->rank==1)
    //	verb = 1;
    // Possibly also read parallelisation-dependent variables here

#ifdef DEBUG
    std::cerr<<"MlOptimiserMpi::read done"<<std::endl;
#endif

}
void MlOptimiserMpi::finalise()
{
	delete node;
}

// BB6: Open MPI commonly binds each rank to 1 core (2 hardware threads) for small -np,
// starving --j worker threads. If a follower rank is bound to fewer CPUs than nr_threads
// (and not matching SLURM_CPUS_PER_TASK), widen affinity to the process's own cgroup cpuset
// (adapted from genisvalentin/relion, GPLv2). Opt-out: RELION_BB6_AFFINITY=0.
static void bb6WidenAffinity(int nr_threads, int rank, bool is_leader)
{
#ifdef __linux__
	if (is_leader || nr_threads <= 1) return;
	const char *e = std::getenv("RELION_BB6_AFFINITY");
	if (e != nullptr && e[0] == '0') return;
	cpu_set_t cur;
	if (sched_getaffinity(0, sizeof(cur), &cur) != 0) return;
	const int ncur = CPU_COUNT(&cur);
	if (ncur >= nr_threads) return;
	const char *slurm_cpt = std::getenv("SLURM_CPUS_PER_TASK");
	if (slurm_cpt != nullptr && *slurm_cpt && std::atoi(slurm_cpt) == ncur) return;

	// Resolve this process's own cgroup v2 path from /proc/self/cgroup before falling back
	std::vector<std::string> cg_paths;
	{
		std::ifstream cg("/proc/self/cgroup");
		std::string line;
		while (std::getline(cg, line))
		{
			if (line.rfind("0::", 0) == 0)
			{
				std::string rel = line.substr(3);
				if (!rel.empty() && rel[0] == '/')
					cg_paths.push_back("/sys/fs/cgroup" + rel + "/cpuset.cpus.effective");
			}
		}
	}
	cg_paths.push_back("/sys/fs/cgroup/cpuset.cpus.effective");
	cg_paths.push_back("/sys/fs/cgroup/cpuset/cpuset.effective_cpus");

	cpu_set_t all;
	CPU_ZERO(&all);
	bool parsed = false;
	for (const std::string &fn : cg_paths)
	{
		std::ifstream f(fn.c_str());
		std::string s;
		if (!(f >> s) || s.empty()) continue;
		std::stringstream ss(s);
		std::string tok;
		while (std::getline(ss, tok, ','))
		{
			int a = -1, b = -1;
			if (sscanf(tok.c_str(), "%d-%d", &a, &b) == 2 && a >= 0)
			{
				for (int i = a; i <= b && i < CPU_SETSIZE; i++)
					CPU_SET(i, &all);
			}
			else if (sscanf(tok.c_str(), "%d", &a) == 1 && a >= 0 && a < CPU_SETSIZE)
			{
				CPU_SET(a, &all);
			}
		}
		parsed = CPU_COUNT(&all) > 0;
		if (parsed) break;
	}
	if (!parsed)
	{
		const long n = sysconf(_SC_NPROCESSORS_ONLN);
		for (long i = 0; i < n && i < CPU_SETSIZE; i++)
			CPU_SET(i, &all);
	}
	if (CPU_COUNT(&all) <= ncur) return;
	if (sched_setaffinity(0, sizeof(all), &all) == 0)
	{
		cpu_set_t after;
		int nafter = CPU_COUNT(&all);
		if (sched_getaffinity(0, sizeof(after), &after) == 0)
			nafter = CPU_COUNT(&after);
		if (nafter > ncur)
			std::cerr << " NOTE: MPI rank " << rank << " was bound to " << ncur << " CPU(s) for --j " << nr_threads
			          << "; widened its CPU affinity to " << nafter << " CPUs (RELION_BB6_AFFINITY=0 keeps the binding)" << std::endl;
	}
#else
	(void)nr_threads;
	(void)rank;
	(void)is_leader;
#endif
}

#ifdef _CUDA_ENABLED
// I103 (with RELION_MULTIBODY_HOST_MEM_LOG=1): device memory at the end of the E-step, per bundle: free/total VRAM,
// the dynamic pool's largest size this iteration and the bytes of compact overlap projectors. Calibrates the I103
// VRAM reserve.
static void i103VramLog(int rank, int iter, MlDeviceBundle *b)
{
	static const bool on = []() { const char *e = std::getenv("RELION_MULTIBODY_HOST_MEM_LOG"); return e != NULL && e[0] == '1'; }();
	if (!on || b == NULL)
		return;
	size_t free_b = 0, total_b = 0;
	if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
		cudaGetLastError();
	std::cout << "I103_VRAM rank=" << rank << " iter=" << iter << " device=" << b->device_id
	          << " free_MiB=" << (free_b >> 20) << " total_MiB=" << (total_b >> 20)
	          << " pool_peak_MiB=" << ((b->allocator != NULL ? b->allocator->i103PeakPoolBytes() : 0) >> 20)
	          << " overlap_MiB=" << (b->i103OverlapBytes() >> 20) << std::endl;
}
#endif

// H11: Sleep between MPI_Test polls on leader job-request wait so rank 0 does not
// busy-spin a CPU core during the E-step (adapted from genisvalentin/relion, GPLv2).
// Opt-out: RELION_H11_LEADER_SLEEP=0.
static bool h11LeaderSleep()
{
	static const bool on = !(std::getenv("RELION_H11_LEADER_SLEEP") != nullptr && std::getenv("RELION_H11_LEADER_SLEEP")[0] == '0');
	return on;
}

static void h11SleepyRecv(MpiNode *node, void *buf, int count, MPI_Datatype type, int source, int tag, MPI_Status &status)
{
	MPI_Request rq;
	int rc = MPI_Irecv(buf, count, type, source, tag, MPI_COMM_WORLD, &rq);
	if (rc != MPI_SUCCESS)
		node->report_MPI_ERROR(rc);
	int done = 0;
	int k = 0;
	for (;;)
	{
		rc = MPI_Test(&rq, &done, &status);
		if (rc != MPI_SUCCESS)
			node->report_MPI_ERROR(rc);
		if (done)
			break;
		if (k < 32)
			k++;
		else
			usleep(100);
	}
}

void MlOptimiserMpi::initialise()
{
	bb6WidenAffinity(nr_threads, node->rank, node->isLeader());

#ifdef DEBUG
	std::cerr<<"MlOptimiserMpi::initialise Entering"<<std::endl;
#endif

	// Print information about MPI nodes:
	printMpiNodesMachineNames(*node, nr_threads);

	if (gradient_refine && !do_split_random_halves) {
		if (node->isLeader())
			REPORT_ERROR("Gradient refinement is not supported together with MPI. \nPlease rerun with Number of MPI processes: 1");
		else
			exit(1);
	}

	grad_pseudo_halfsets = gradient_refine && !do_split_random_halves;
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
    /************************************************************************/
	//Setup GPU related resources
	int devCount, deviceAffinity;
	bool is_split(false);

	if (do_gpu)
	{
		MPI_Status status;

		std::vector<std::string> deviceIdentifiers;
		std::vector<std::string> uniqueDeviceIdentifiers;
		std::vector<int> deviceCounts(node->size,0);

		std::vector<std::string> uniqueHosts;
		std::vector<int>  hostId(node->size);
		std::vector<int>         ranksOnHost;
		std::vector<int>       devicesOnHost;


		// ------------------------------ FIGURE OUT GLOBAL DEVICE MAP------------------------------------------
		if (!node->isLeader())
		{
			accGPUDeviceProp deviceProp;
			int compatibleDevices(0);
			// Send device count seen by this follower
			HANDLE_ERROR(accGPUGetDeviceCount(&devCount));
			for(int i=0; i<devCount; i++ )
			{
				HANDLE_ERROR(accGPUGetDeviceProperties(&deviceProp, i));
			#ifdef _CUDA_ENABLED
				if(deviceProp.major>CUDA_CC_MAJOR)
					compatibleDevices+=1;
				else if(deviceProp.major==CUDA_CC_MAJOR && deviceProp.minor>=CUDA_CC_MINOR)
					compatibleDevices+=1;
			#elif _HIP_ENABLED
				compatibleDevices+=1;
			#endif
				//else
				//std::cout << "Rank " << node->rank  << " found a " << deviceProp.name << " GPU with compute-capability " << deviceProp.major << "." << deviceProp.minor << std::endl;
			}
			if(compatibleDevices==0)
				REPORT_ERROR("You have no GPUs compatible with RELION (CUDA/HIP-capable with supported GPU targets");
			else if(compatibleDevices!=devCount)
				std::cerr << "WARNING : at least one of your GPUs is not compatible with RELION (CUDA/HIP-capable with supported GPU targets)" << std::endl;


			node->relion_MPI_Send(&devCount, 1, MPI_INT, 0, MPITAG_INT, MPI_COMM_WORLD);

			// Send host-name seen by this follower
			char buffer[BUFSIZ];
			int len;
			MPI_Get_processor_name(buffer, &len);
			std::string didS(buffer, len);
			node->relion_MPI_Send(buffer, didS.length()+1, MPI_CHAR, 0, MPITAG_IDENTIFIER, MPI_COMM_WORLD);

		}
		else
		{

			for (int follower = 1; follower < node->size; follower++)
			{
				// Receive device count seen by this follower
				node->relion_MPI_Recv(&devCount, 1, MPI_INT, follower, MPITAG_INT, MPI_COMM_WORLD, status);
				deviceCounts[follower] = devCount;

				// Receive host-name seen by this follower
				char buffer[BUFSIZ];
				node->relion_MPI_Recv(&buffer, BUFSIZ, MPI_CHAR, follower, MPITAG_IDENTIFIER, MPI_COMM_WORLD, status);
				std::string hostName(buffer);

				// push_back unique host names and count followers on them
				int idi(-1);

				//check for novel host
				for (int j = 0; j < uniqueHosts.size(); j++)
					if (uniqueHosts[j] == hostName)
						idi = j;

				if (idi >= 0)// if known, increment counter and assign host-id to follower
				{
					ranksOnHost[idi]++;
					hostId[follower] = idi;
				}
				else // if unknown, push new name and counter, and assign host-id to follower
				{
					uniqueHosts.push_back(hostName);
					ranksOnHost.push_back(1);
					hostId[follower] = ranksOnHost.size()-1;
				}
			}
		}

		MPI_Barrier(MPI_COMM_WORLD);



		// ------------------------------ SET DEVICE INDICES BASED ON HOST DEVICE-COUNTS ------------------------------------------
		if (node->isLeader())
		{
			for (int i = 0; i < uniqueHosts.size(); i++)
			{
				std::cout << " uniqueHost " << uniqueHosts[i] << " has " << ranksOnHost[i] << " ranks." << std::endl;
			}
			std::vector < std::vector < std::string > > allThreadIDs;
			untangleDeviceIDs(gpu_ids, allThreadIDs);

			/*if(allThreadIDs.size()==1) // if devices are specified for exactly one rank, use it for all ranks
			{
				allThreadIDs.resize(node->size-1);
				for (int rank = 1; rank<(node->size-1); rank++)
					allThreadIDs[rank] = allThreadIDs[0];
			}*/
			if( allThreadIDs.size()>0 && allThreadIDs.size()<(node->size-1) ) // if one or more devices are specified, but not for all ranks, extend selection to all ranks by modulus
			{
				int N = allThreadIDs.size();
				allThreadIDs.resize(node->size-1);
				for (int rank = 1; rank<(node->size-1); rank++)
					allThreadIDs[rank] = allThreadIDs[rank%N];
			}

			// Sequential initialisation of GPUs on all ranks
			bool fullAutomaticMapping(true);
			bool semiAutomaticMapping(true);
			for (int rank = 1; rank < node->size; rank++)
			{
				fullAutomaticMapping = true;
				semiAutomaticMapping = true; // possible to set fully manual for specific ranks

				if ((allThreadIDs.size()<rank) || allThreadIDs[0].size()==0 || (!std::isdigit(*gpu_ids.begin())) )
				{
					std::cout << "GPU-ids not specified for this rank, threads will automatically be mapped to available devices."<< std::endl;
				}
				else
				{
					fullAutomaticMapping=false;
					if(allThreadIDs[rank-1].size()!=nr_threads)
					{
						std::cout << " Follower " << rank << " will distribute threads over devices ";
						for (int j = 0; j < allThreadIDs[rank-1].size(); j++)
							std::cout << " "  << allThreadIDs[rank-1][j];
						std::cout  << std::endl;
					}
					else
					{
						semiAutomaticMapping = false;
						std::cout << " Using explicit indexing on follower " << rank << " to assign devices ";
						for (int j = 0; j < allThreadIDs[rank-1].size(); j++)
							std::cout << " "  << allThreadIDs[rank-1][j];
						std::cout  << std::endl;
					}
				}

				for (int i = 0; i < nr_threads; i ++)
				{
					int dev_id;
					if (semiAutomaticMapping)
					{
						if (fullAutomaticMapping)
						{
							int ranksOnThisHost = ranksOnHost[hostId[rank]];
							//std::cout << rank << ", " << hostId[rank] << ", "  << hostId.size()  << std::endl;
							if(ranksOnThisHost > 1)
								dev_id = (deviceCounts[rank]*(  ((rank-1)%ranksOnThisHost)*nr_threads + i ) )  / (ranksOnThisHost*nr_threads);
							else
								dev_id = deviceCounts[rank]*i / nr_threads;
							//std::cout << deviceCounts[rank] << "," << (rank-1) << "," << ranksOnThisHost << "," << nr_threads << "," << i << "," << dev_id << std::endl;
						}
						else
						{
							dev_id = textToInteger(allThreadIDs[rank-1][i % (allThreadIDs[rank-1]).size()].c_str());
						}
					}
					else
					{
						dev_id = textToInteger(allThreadIDs[rank-1][i].c_str());
					}

					std::cout << " Thread " << i << " on follower " << rank << " mapped to device " << dev_id << std::endl;
					node->relion_MPI_Send(&dev_id, 1, MPI_INT, rank, MPITAG_INT, MPI_COMM_WORLD);
				}
			}
		}
		else
		{
			for (int i = 0; i < nr_threads; i ++)
			{
				node->relion_MPI_Recv(&deviceAffinity, 1, MPI_INT, 0, MPITAG_INT, MPI_COMM_WORLD, status);

				//Only make a new bundle of not existing on device
				int bundleId(-1);

				for (int j = 0; j < gpuDevices.size(); j++)
					if (gpuDevices[j] == deviceAffinity)
						bundleId = j;

				if (bundleId == -1)
				{
					bundleId = gpuDevices.size();
					gpuDevices.push_back(deviceAffinity);
					gpuDeviceShares.push_back(1);
				}
				HANDLE_ERROR(accGPUSetDevice(deviceAffinity));
				gpuOptimiserDeviceMap.push_back(bundleId);
			}
		}


		MPI_Barrier(MPI_COMM_WORLD);


        if (! node->isLeader())
        {
            int devCount = gpuDevices.size();
            node->relion_MPI_Send(&devCount, 1, MPI_INT, 0, MPITAG_INT, MPI_COMM_WORLD);

            for (int i = 0; i < devCount; i++)
            {
                char buffer[BUFSIZ];
                int len;
				MPI_Get_processor_name(buffer, &len);
				std::string didS(buffer, len);
				std::stringstream didSs;

				didSs << "Device " << gpuDevices[i] << " on " << didS;
				didS = didSs.str();

//				std::cout << "SENDING: " << didS << std::endl;

				strcpy(buffer, didS.c_str());
				node->relion_MPI_Send(buffer, didS.length()+1, MPI_CHAR, 0, MPITAG_IDENTIFIER, MPI_COMM_WORLD);
			}

            for (int i = 0; i < devCount; i++)
			{
	        	node->relion_MPI_Recv(&gpuDeviceShares[i], 1, MPI_INT, 0, MPITAG_INT, MPI_COMM_WORLD, status);
//	        	std::cout << "Received: " << bundle->rank_shared_count << std::endl;
            }
		}
        else
		{
			int devCount;
			std::vector<std::string> deviceIdentifiers;
			std::vector<std::string> uniqueDeviceIdentifiers;
			std::vector<int> uniqueDeviceIdentifierCounts;
			std::vector<int> deviceCounts(node->size-1,0);

		        for (int follower = 1; follower < node->size; follower++)
		        {
	        	node->relion_MPI_Recv(&devCount, 1, MPI_INT, follower, MPITAG_INT, MPI_COMM_WORLD, status);

	        	deviceCounts[follower-1] = devCount;

				for (int i = 0; i < devCount; i++)
				{
					char buffer[BUFSIZ];
			        	node->relion_MPI_Recv(&buffer, BUFSIZ, MPI_CHAR, follower, MPITAG_IDENTIFIER, MPI_COMM_WORLD, status);
					std::string deviceIdentifier(buffer);

					deviceIdentifiers.push_back(deviceIdentifier);

					int idi(-1);

					for (int j = 0; j < uniqueDeviceIdentifiers.size(); j++)
						if (uniqueDeviceIdentifiers[j] == deviceIdentifier)
							idi = j;

					if (idi >= 0)
						uniqueDeviceIdentifierCounts[idi] ++;
					else
					{
						uniqueDeviceIdentifiers.push_back(deviceIdentifier);
						uniqueDeviceIdentifierCounts.push_back(1);
					}

//					std::cout << "RECEIVING: " << deviceIdentifier << std::endl;
				}
	        }

			for (int i = 0; i < uniqueDeviceIdentifiers.size(); i++)
				if (uniqueDeviceIdentifierCounts[i] > 1)
				{
					std::cout << uniqueDeviceIdentifiers[i] << " is split between " << uniqueDeviceIdentifierCounts[i] << " followers" << std::endl;
					is_split = true;
				}
	        int global_did = 0;

	        for (int follower = 1; follower < node->size; follower++)
	        {
	        	devCount = deviceCounts[follower - 1];

				for (int i = 0; i < devCount; i++)
				{
					int idi(-1);

					for (int j = 0; j < uniqueDeviceIdentifiers.size(); j++)
						if (uniqueDeviceIdentifiers[j] == deviceIdentifiers[global_did])
							idi = j;

					node->relion_MPI_Send(&uniqueDeviceIdentifierCounts[idi], 1, MPI_INT, follower, MPITAG_INT, MPI_COMM_WORLD);

					global_did ++;
				}
	        }
		}
		MPI_Barrier(MPI_COMM_WORLD);

		if(do_auto_refine)
		{
			if (!node->isLeader())
			{
				unsigned long long boxLim (10000);
				for (int i = 0; i < gpuDevices.size(); i ++)
				{
					MlDeviceBundle b(this);
					b.setDevice(gpuDevices[i]);
					unsigned long long t = b.checkFixedSizedObjects(gpuDeviceShares[i]);
					boxLim = ((t < boxLim) ? t : boxLim );
				}
				node->relion_MPI_Send(&boxLim, 1, MPI_UNSIGNED_LONG_LONG, 0, MPITAG_INT, MPI_COMM_WORLD);
			}
			else
			{
				unsigned long long boxLim, LowBoxLim(10000);
				for(int follower = 1; follower < node->size; follower++)
				{
					node->relion_MPI_Recv(&boxLim, 1, MPI_UNSIGNED_LONG_LONG, follower, MPITAG_INT, MPI_COMM_WORLD, status);
					LowBoxLim = (boxLim < LowBoxLim ? boxLim : LowBoxLim );
				}

				int t_ori_size = 0;
				if (fn_tomo == "" && fn_motion == "")
				{
					MetaDataTable MDopt;
					MDopt.read(fn_data, "optics");
					if (MDopt.numberOfObjects() > 0)
						MDopt.getValue(EMDL_IMAGE_SIZE, t_ori_size, 0);
				}
				if (t_ori_size <= 0)
				{
					Experiment temp;
					temp.read(fn_data, fn_tomo, fn_motion, true, true);
					t_ori_size = temp.getOpticsImageSize(0);
				}

				if(LowBoxLim < t_ori_size)
				{
					anticipate_oom = true;
					std::cerr << "\n\n                         ***WARNING***\n\nWith the current settings and hardware, you will be able to \n\
use an estimated image-size of " << LowBoxLim << " pixels during the last iteration...\n\n\
...but your input box-size (image_size) is however " << t_ori_size << ". This means that \n\
you will likely run out of memory on the GPU(s), and will have to then re-start \n\
from the last completed iteration (i.e. continue from it) *without* the use of GPUs.\n " << std::endl;

					if(is_split)
					{
						std::cerr << "You are also splitting at least one GPU between two or more mpi-followers, which \n\
might be the limiting factor, since each mpi-follower that shares a GPU increases the \n\
use of memory. In this case we recommend running a single mpi-follower per GPU, which \n\
will still yield good performance and possibly a more stable execution. \n" << std::endl;
					}
#ifdef ACC_DOUBLE_PRECISION
					int sLowBoxLim = (int)((float)LowBoxLim*pow(2,1.0/3.0));
					std::cerr << "You are also using double precison on the GPU. If you were using single precision\n\
(which in all tested cases is perfectly fine), then you could use an box-size of ~"  << sLowBoxLim << "." << std::endl;
#endif
					std::cerr << std::endl << std::endl;
				}
			}
		}
		mymodel.do_gpu = do_gpu;
		mymodel.gpu_device_id = (!node->isLeader() && do_gpu && !gpuDevices.empty())
				? gpuDevices[(size_t)(node->rank - 1) % gpuDevices.size()]
				: -1;
		mymodel.free_gpu_memory_bytes = requested_free_gpu_memory;
	}
	/************************************************************************/
#endif // _CUDA_ENABLED or _HIP_ENABLED
#ifdef _SYCL_ENABLED
	/************************************************************************/
	//Setup SYCL
	/************************************************************************/
	if (do_sycl)
	{
		if (node->isLeader())
		{
			if (! std::isdigit(*gpu_ids.begin()))
			{
				std::cout << std::string(80, '*') << std::endl;
				std::cout << "GPU-ids not specified and MPI/threads will automatically be mapped to available devices."<< std::endl;
			}

			std::vector<std::vector<std::string>> allThreadIDs;
			untangleDeviceIDs(gpu_ids, allThreadIDs);
			if( allThreadIDs.size()>0 && allThreadIDs.size()<(node->size-1) ) // if one or more devices are specified, but not for all ranks, extend selection to all ranks by modulus
			{
				const int N = allThreadIDs.size();
				allThreadIDs.resize(node->size-1);
				for (int rank = 1; rank<(node->size-1); rank++)
					allThreadIDs[rank] = allThreadIDs[rank%N];
			}

			MPI_Status status;
			int nHead, cSize, nodeSize, devCount;
			std::cout << std::string(80, '*') << std::endl;
			for (int follower = 1; follower < node->size; follower++)
			{
				if (allThreadIDs[follower-1].size() == 0)
				{
					std::cout << std::string(80, '*') << std::endl;
					std::cout << "GPU-ids not specified for this rank, threads will automatically be mapped to available devices."<< std::endl;
				}

				MPI_Probe(follower, MPITAG_IDENTIFIER, MPI_COMM_WORLD, &status);
				MPI_Get_count(&status, MPI_CHAR, &cSize);
				char *hName = (char*)malloc((cSize+1) * sizeof(char));
				MPI_Recv(hName, cSize, MPI_CHAR, follower, MPITAG_IDENTIFIER, MPI_COMM_WORLD, &status);
				hName[cSize] = '\0';

				MPI_Recv(&nHead, 1, MPI_INT, follower, MPITAG_INT+100, MPI_COMM_WORLD, &status);
				if (nHead == 1)
				{
					MPI_Recv(&nodeSize, 1, MPI_INT, follower, MPITAG_INT+200, MPI_COMM_WORLD, &status);
					std::cout << "Host " << hName << " has " << nodeSize << " rank(s).\n";
				}

				if(allThreadIDs[follower-1].size() != nr_threads)
				{
					std::cout << " Follower " << follower << " @ " << hName << " will distribute threads over devices: ";
					for (int j = 0; j < allThreadIDs[follower-1].size(); j++)
						std::cout << " "  << allThreadIDs[follower-1][j];
					std::cout  << std::endl;
				}
				else
				{
					std::cout << " Follower " << follower << " @ " << hName << " will use explicit mapping to assign devices: ";
					for (int j = 0; j < allThreadIDs[follower-1].size(); j++)
						std::cout << " "  << allThreadIDs[follower-1][j];
					std::cout  << std::endl;
				}

				MPI_Recv(&devCount, 1, MPI_INT, follower, MPITAG_INT+300, MPI_COMM_WORLD, &status);
				for (int k = 0; k < devCount; k++)
				{
					int devIndex;
					MPI_Recv(&devIndex, 1, MPI_INT, follower, MPITAG_INT+400, MPI_COMM_WORLD, &status);
					int nSplit;
					MPI_Recv(&nSplit, 1, MPI_INT, follower, MPITAG_INT+500, MPI_COMM_WORLD, &status);
					std::cout << "  Device " << devIndex << " on follower " << follower << " is split between " << nSplit << " thread(s).\n";
				}
				for (int j = 0; j < nr_threads; j++)
				{
					MPI_Probe(follower, MPITAG_IDENTIFIER+100, MPI_COMM_WORLD, &status);
					MPI_Get_count(&status, MPI_CHAR, &cSize);
					char *dName = (char*)malloc((cSize+1) * sizeof(char));
					MPI_Recv(dName, cSize, MPI_CHAR, follower, MPITAG_IDENTIFIER+100, MPI_COMM_WORLD, &status);
					dName[cSize] = '\0';

					std::cout << "   Thread " << j << " on follower " << follower << " mapped to device " << dName << std::endl;
					free(dName);
				}
				free(hName);
			}
			std::cout << std::string(80, '*') << std::endl << std::flush;
		}
		else
		{
			char* pEnvSubSub = std::getenv("relionSyclUseSubSubDevice");
			char* pEnvInOrderQueue = std::getenv("relionSyclUseInOrderQueue");
			char* pEnvAsyncSubmission = std::getenv("relionSyclUseAsyncSubmission");

			std::string strSubSub = (pEnvSubSub == nullptr) ? "0" : pEnvSubSub;
			std::string strInOrderQueue = (pEnvInOrderQueue == nullptr) ? "0" : pEnvInOrderQueue;
			std::string strAsyncSubmission = (pEnvAsyncSubmission == nullptr) ? "0" : pEnvAsyncSubmission;

			std::transform(strSubSub.begin(), strSubSub.end(), strSubSub.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
			std::transform(strInOrderQueue.begin(), strInOrderQueue.end(), strInOrderQueue.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
			std::transform(strAsyncSubmission.begin(), strAsyncSubmission.end(), strAsyncSubmission.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});

			const bool isSubSub = (strSubSub == "1" || strSubSub == "on") ? true : false;
			const bool isInOrderQueue = (strInOrderQueue == "1" || strInOrderQueue == "on") ? true : false;
			const bool isAsyncSubmission = (strAsyncSubmission == "1" || strAsyncSubmission == "on") ? true : false;
			const auto syclOpt = std::make_tuple(isSubSub, isInOrderQueue, isAsyncSubmission);

			if (node->rank == 1)
			{	// Only MPI rank 1 prints SYCL device information
				if (do_sycl_levelzero)
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::levelZero, true);
				else if (do_sycl_cuda)
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::CUDA, true);
				else if (do_sycl_hip)
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::HIP, true);
				else if (do_sycl_opencl)
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::openCL, true);
				else
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::cpu, syclOpt, syclBackendType::openCL, true);
			}
			else
			{
				if (do_sycl_levelzero)
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::levelZero, false);
				else if (do_sycl_cuda)
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::CUDA, false);
				else if (do_sycl_hip)
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::HIP, false);
				else if (do_sycl_opencl)
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::openCL, false);
				else
					syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::cpu, syclOpt, syclBackendType::openCL, false);
			}

			const int devCount = syclDeviceList.size();
			if (devCount == 0)
				REPORT_ERROR("You have no SYCL device available");

			std::vector<std::vector<std::string>> allThreadIDs;
			untangleDeviceIDs(gpu_ids, allThreadIDs);
			if( allThreadIDs.size()>0 && allThreadIDs.size()<(node->size-1) ) // if one or more devices are specified, but not for all ranks, extend selection to all ranks by modulus
			{
				const int N = allThreadIDs.size();
				allThreadIDs.resize(node->size-1);
				for (int rank = 1; rank<(node->size-1); rank++)
					allThreadIDs[rank] = allThreadIDs[rank%N];
			}

			bool fullAutomaticMapping;
			bool semiAutomaticMapping;
			if (allThreadIDs[node->rank-1].size()==0 || ! std::isdigit(*gpu_ids.begin()) )
			{
				fullAutomaticMapping = true;
				semiAutomaticMapping = true;
			}
			else
			{
				fullAutomaticMapping=false;
				if(allThreadIDs[node->rank-1].size() != nr_threads)
					semiAutomaticMapping = true;
				else
					semiAutomaticMapping = false;
			}

			// MPI-3 standard support this MPI_COMM_TYPE_SHARED type
			MPI_Comm nodeComm;
			MPI_Comm_split_type(node->followerC, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm);

			int nodeRank, nodeSize;
			MPI_Comm_rank(nodeComm, &nodeRank);
			MPI_Comm_size(nodeComm, &nodeSize);

			for (int i = 0; i < nr_threads; i ++)
			{
				int dev_id;
				if (semiAutomaticMapping)
				{
					if (fullAutomaticMapping)
					{
#if 1
						// Do not span multiple devices between threads for automatic mapping
						dev_id = devCount * ((node->rank-1)%nodeSize) / nodeSize;
#else
						if (nodeSize > 1)
							dev_id = (devCount*( ((node->rank-1)%nodeSize)*nr_threads + i )) / (nodeSize*nr_threads);
						else
							dev_id = devCount*i / nr_threads;
#endif
					}
					else
						dev_id = textToInteger(allThreadIDs[node->rank-1][i % (allThreadIDs[node->rank-1]).size()].c_str());
				}
				else
					dev_id = textToInteger(allThreadIDs[node->rank-1][i].c_str());

				if (dev_id < 0 || dev_id > devCount-1)
					REPORT_ERROR("You have specified SYCL device number which is not available");

				//Only make a new bundle of not existing on device
				int bundleId(-1);

				for (int j = 0; j < gpuDevices.size(); j++)
					if (gpuDevices[j] == dev_id)
						bundleId = j;

				if (bundleId == -1)
				{
					bundleId = gpuDevices.size();
					gpuDevices.push_back(dev_id);
				}
				gpuOptimiserDeviceMap.push_back(bundleId);
			}

			std::string hostName = node->getHostName();
			MPI_Send(hostName.c_str(), hostName.size(), MPI_CHAR, 0, MPITAG_IDENTIFIER, MPI_COMM_WORLD);
			if (nodeRank == 0)  // Print only once per node
			{
				const int nHead = 1;
				MPI_Send(&nHead, 1, MPI_INT, 0, MPITAG_INT+100, MPI_COMM_WORLD);
				MPI_Send(&nodeSize, 1, MPI_INT, 0, MPITAG_INT+200, MPI_COMM_WORLD);
			}
			else
			{
				const int nHead = 0;
				MPI_Send(&nHead, 1, MPI_INT, 0, MPITAG_INT+100, MPI_COMM_WORLD);
			}

			const int usedDeviceCount = gpuDevices.size();
			MPI_Send(&usedDeviceCount, 1, MPI_INT, 0, MPITAG_INT+300, MPI_COMM_WORLD);
			for (int k = 0; k < usedDeviceCount; k++)
			{
				MPI_Send(&gpuDevices[k], 1, MPI_INT, 0, MPITAG_INT+400, MPI_COMM_WORLD);
				const int nSplit = std::count(gpuOptimiserDeviceMap.cbegin(), gpuOptimiserDeviceMap.cend(), k);
				MPI_Send(&nSplit, 1, MPI_INT, 0, MPITAG_INT+500, MPI_COMM_WORLD);
			}

			for (int j = 0; j < nr_threads; j++)
			{
				std::string devName = syclDeviceList[gpuDevices[gpuOptimiserDeviceMap[j]]]->getName();
				MPI_Send(devName.c_str(), devName.size(), MPI_CHAR, 0, MPITAG_IDENTIFIER+100, MPI_COMM_WORLD);
			}
		}
		node->barrierWait();
	}
#endif	// End of SYCL

	// Split the data into two random halves
	if (do_split_random_halves)
	{
		my_halfset = node->myRandomSubset();
		// If a halfmap file is passed we read the proper halfset number
		fn_ref.getHalf(fn_ref, my_halfset);
	}

	nr_threads = std::max(1, nr_threads);
	relionInitCpuThreading(nr_threads);

	MlOptimiser::initialiseGeneral(node->rank);

	// Gold-Standard-pure --continue --scale absorption into per-particle _rlnCtfScalefactor
	if (do_per_particle_scale && iter > 0 && do_scale_correction && !do_reset_per_particle_scale)
	{
		const int n_grp = (int)mymodel.scale_correction.size();
		if (do_split_random_halves && node->size >= 2)
		{
			// In MlOptimiser::read(), rank 1 (odd) loaded half 1 (fn_model) and rank 0 (even) loaded half 2 (fn_model2).
			std::vector<RFLOAT> scale_half1((size_t)std::max(1, n_grp), (RFLOAT)1.0);
			if (n_grp > 0)
			{
				if (node->rank == 1)
				{
					node->relion_MPI_Send(mymodel.scale_correction.data(), n_grp, MY_MPI_DOUBLE, 0, MPITAG_RFLOAT, MPI_COMM_WORLD);
				}
				else if (node->isLeader())
				{
					MPI_Status status;
					node->relion_MPI_Recv(scale_half1.data(), n_grp, MY_MPI_DOUBLE, 1, MPITAG_RFLOAT, MPI_COMM_WORLD, status);
				}
			}
			if (node->isLeader())
			{
				const std::vector<RFLOAT> &scale_half2 = mymodel.scale_correction;
				const long int n_img = mydata.MDimg.numberOfObjects();
				const bool has_rs = mydata.MDimg.containsLabel(EMDL_PARTICLE_RANDOM_SUBSET);
				for (long int i = 0; i < n_img; i++)
				{
					const long int gid = mydata.getGroupId(i);
					int rs = 1;
					if (has_rs)
						mydata.MDimg.getValue(EMDL_PARTICLE_RANDOM_SUBSET, rs, i);
					double gscale = 1.0;
					if (gid >= 0 && gid < (long int)n_grp)
						gscale = (rs == 2) ? (double)scale_half2[(size_t)gid] : (double)scale_half1[(size_t)gid];
					if (!std::isfinite(gscale) || gscale <= 0.0)
						gscale = 1.0;
					RFLOAT kfac = 1.0;
					if (!mydata.MDimg.getValue(EMDL_CTF_SCALEFACTOR, kfac, i) || !std::isfinite((double)kfac) || kfac <= 0.)
						kfac = 1.0;
					mydata.MDimg.setValue(EMDL_CTF_SCALEFACTOR, (RFLOAT)((double)kfac * gscale), i);
				}
				if (verb > 0)
					std::cout << " + Absorbed continued per-group scale_correction independently per half-set into _rlnCtfScalefactor and disabled --scale." << std::endl;
			}
		}
		else
		{
			if (node->isLeader())
			{
				const long int n_img = mydata.MDimg.numberOfObjects();
				for (long int i = 0; i < n_img; i++)
				{
					const long int gid = mydata.getGroupId(i);
					double gscale = (gid >= 0 && gid < (long int)n_grp)
						? (double)mymodel.scale_correction[(size_t)gid] : 1.0;
					if (!std::isfinite(gscale) || gscale <= 0.0)
						gscale = 1.0;
					RFLOAT kfac = 1.0;
					if (!mydata.MDimg.getValue(EMDL_CTF_SCALEFACTOR, kfac, i) || !std::isfinite((double)kfac) || kfac <= 0.)
						kfac = 1.0;
					mydata.MDimg.setValue(EMDL_CTF_SCALEFACTOR, (RFLOAT)((double)kfac * gscale), i);
				}
				if (verb > 0)
					std::cout << " + Absorbed continued per-group scale_correction into per-particle _rlnCtfScalefactor and disabled --scale." << std::endl;
			}
		}
		for (size_t g = 0; g < mymodel.scale_correction.size(); g++)
			mymodel.scale_correction[g] = 1.0;
		do_scale_correction = false;
	}

	initialiseWorkLoad();

	// Only the first follower calculates the sigma2_noise spectra (and if fn_ref == None, later sets initial guesses for Iref)
	if (node->rank == 1) MlOptimiser::initialiseSigma2Noise();

        MlOptimiser::initialiseReferences();

	// Now the first follower broadcasts resulting sigma2_noise to everyone else
	for (int i = 0; i < mymodel.sigma2_noise.size(); i++)
	{
		node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.sigma2_noise[i]),
							   MULTIDIM_SIZE(mymodel.sigma2_noise[i]), MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);
	}

	// Also broadcast Iref if that was set in initialiseSigma2Noise
        if (fn_ref == "None")
        {
            for (int i = 0; i < mymodel.Iref.size(); i++)
            {
		node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.Iref[i]),
                                       MULTIDIM_SIZE(mymodel.Iref[i]), MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);
            }
        }
        
	// Initialise the data_versus_prior ratio to get the initial current_size right
	if (iter == 0 && !do_initialise_bodies && !node->isLeader())
		mymodel.initialiseDataVersusPrior(fix_tau); // fix_tau was set in initialiseGeneral

	// Only leader writes out initial mymodel (do not gather metadata yet)
	int my_nr_subsets = (do_split_random_halves) ? 2 : 1;
	if (node->isLeader())
	{
		MlOptimiser::write(DONT_WRITE_SAMPLING, DO_WRITE_DATA, DONT_WRITE_OPTIMISER, DONT_WRITE_MODEL, node->rank);
    }
	else if (node->rank <= my_nr_subsets)
	{
		//Only the first_follower of each subset writes model to disc
		MlOptimiser::write(DO_WRITE_SAMPLING, DONT_WRITE_DATA, DO_WRITE_OPTIMISER, DO_WRITE_MODEL, node->rank);
	}

	i102MemLog(node->rank, iter, "init", mymodel, wsum_model);

#ifdef DEBUG
    std::cerr<<"MlOptimiserMpi::initialise Done"<<std::endl;
#endif
}

void MlOptimiserMpi::initialiseWorkLoad()
{
	if (do_split_random_halves)
	{
		if (node->size <= 2)
			REPORT_ERROR("MlOptimiserMpi::initialiseWorkLoad: at least 3 MPI processes are required when splitting data into random halves");
		if (node->size % 2 == 0)
			REPORT_ERROR("MlOptimiserMpi::initialiseWorkLoad: the number of MPI processes must be an odd number when gold-standard seperation is applied.");
	}
	else if (node->size <= 1)
		REPORT_ERROR("MlOptimiserMpi::initialiseWorkLoad: at least 2 MPI processes are required, otherwise use the sequential program");

	// Get the same random number generator seed for all mpi nodes
	if (random_seed == -1)
	{
#ifdef USE_MPI_COLLECTIVE
		if (node->isLeader())
			random_seed = random_device_seed();

		node->relion_MPI_Bcast(&random_seed, 1, MPI_INT, 0, MPI_COMM_WORLD);
#else
		if (node->isLeader())
		{
			random_seed = random_device_seed();
		        for (int follower = 1; follower < node->size; follower++)
	        		node->relion_MPI_Send(&random_seed, 1, MPI_INT, follower, MPITAG_RANDOMSEED, MPI_COMM_WORLD);
		}
		else
		{
			MPI_Status status;
			node->relion_MPI_Recv(&random_seed, 1, MPI_INT, 0, MPITAG_RANDOMSEED, MPI_COMM_WORLD, status);
		}
#endif
	}

	// Split the data into two random halves
	if (do_split_random_halves)
	{
		mydata.divideParticlesInRandomHalves(random_seed, do_helical_refine);
	}

	// Set the number of particles per group, but only Leader has full data.star in memory!
	// Pre-relion-4-onesigma-branch, mymodel.nr_particles_per_group was set in initial noise estimation, but this is no longer the case...
	if (do_split_random_halves)
	{
		// First do half-set 1
		if (node->isLeader()) mydata.getNumberOfParticlesPerGroup(mymodel.nr_particles_per_group, 1);
#ifdef USE_MPI_COLLECTIVE
		if (node->myRandomSubset() != 2)
			node->relion_MPI_Bcast(&mymodel.nr_particles_per_group[0], mymodel.nr_particles_per_group.size(), MPI_LONG, 0, node->root_oddC);
#else
		for (int follower = 1; follower < node->size; follower+=2)
		{
			MPI_Status status;
			if (node->isLeader()) node->relion_MPI_Send(&mymodel.nr_particles_per_group[0], mymodel.nr_particles_per_group.size(), MPI_LONG, follower, MPITAG_METADATA, MPI_COMM_WORLD);
			else if (node->rank == follower) node->relion_MPI_Recv(&mymodel.nr_particles_per_group[0], mymodel.nr_particles_per_group.size(), MPI_LONG, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
		}
#endif

		// Then do half-set 2
		if (node->isLeader()) mydata.getNumberOfParticlesPerGroup(mymodel.nr_particles_per_group, 2);
#ifdef USE_MPI_COLLECTIVE
		if (node->myRandomSubset() != 1)
			node->relion_MPI_Bcast(&mymodel.nr_particles_per_group[0], mymodel.nr_particles_per_group.size(), MPI_LONG, 0, node->root_evenC);
#else
		for (int follower = 2; follower < node->size; follower+=2)
		{
			MPI_Status status;
			if (node->isLeader()) node->relion_MPI_Send(&mymodel.nr_particles_per_group[0], mymodel.nr_particles_per_group.size(), MPI_LONG, follower, MPITAG_METADATA, MPI_COMM_WORLD);
			else if (node->rank == follower) node->relion_MPI_Recv(&mymodel.nr_particles_per_group[0], mymodel.nr_particles_per_group.size(), MPI_LONG, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
		}
#endif
	}
	else
	{
		if (node->isLeader()) mydata.getNumberOfParticlesPerGroup(mymodel.nr_particles_per_group);
		node->relion_MPI_Bcast(&mymodel.nr_particles_per_group[0], mymodel.nr_particles_per_group.size(), MPI_LONG, 0, MPI_COMM_WORLD);
	}

	if (node->isLeader())
	{
		// The leader never participates in any actual work
		my_first_particle_id = 0;
		my_last_particle_id = -1;
	}
	else
	{
		if (do_split_random_halves)
		{
			int nr_followers_halfset1 = (node->size - 1) / 2;
			int nr_followers_halfset2 = nr_followers_halfset1;
			if ((node->size - 1) % 2 != 0)
				nr_followers_halfset1 += 1;
		    	if (node->myRandomSubset() == 1)
		    	{
	 			// Divide first half of the images
				divide_equally(mydata.numberOfParticles(1), nr_followers_halfset1, node->rank / 2, my_first_particle_id, my_last_particle_id);
			}
			else
			{
				// Divide second half of the images
				divide_equally(mydata.numberOfParticles(2), nr_followers_halfset2, node->rank / 2 - 1, my_first_particle_id, my_last_particle_id);
				my_first_particle_id += mydata.numberOfParticles(1);
				my_last_particle_id += mydata.numberOfParticles(1);
			}
		}
		else
		{
			int nr_followers = (node->size - 1);
			divide_equally(mydata.numberOfParticles(), nr_followers, node->rank - 1, my_first_particle_id, my_last_particle_id);
		}
	}

	// Opt-in --auto_scratch: collectively validate local scratch root & free space on every participating rank
	if (do_auto_scratch && fn_scratch == "" && !do_preread_images)
	{
		if (do_reuse_scratch)
		{
			if (node->isLeader())
				std::cout << " WARNING: --auto_scratch cannot be combined with --reuse_scratch; streaming directly." << std::endl;
		}
		else if (mydata.is_3D || mydata.is_tomo || mymodel.data_dim != 2)
		{
			if (node->isLeader())
				std::cout << " WARNING: --auto_scratch is only supported for 2D single-particle stacks; streaming directly." << std::endl;
		}
		else
		{
			const uint64_t est_bytes = mydata.estimateScratchBytes();
			const uint64_t keep_bytes = static_cast<uint64_t>(std::max<RFLOAT>(0.0, keep_free_scratch_Gb) * 1024.0 * 1024.0 * 1024.0);
			const uint64_t need_bytes = (est_bytes > (UINT64_MAX - keep_bytes) / 2ULL) ? UINT64_MAX : (2ULL * est_bytes + keep_bytes);

			std::vector<std::pair<std::string, int> > candidates;
			if (node->isLeader())
			{
				if (const char *e = std::getenv("RELION_AUTO_SCRATCH_ROOT"))
					if (e[0] != '\0') candidates.emplace_back(e, 1);
				if (const char *e = std::getenv("TMPDIR"))
					if (e[0] != '\0') candidates.emplace_back(e, 0);
				candidates.emplace_back("/tmp", 0);
			}
			int n_cand = (int)candidates.size();
			node->relion_MPI_Bcast(&n_cand, 1, MPI_INT, 0, MPI_COMM_WORLD);

			std::string chosen_dir;
			for (int c = 0; c < n_cand && est_bytes > 0; c++)
			{
				std::string root = node->isLeader() ? candidates[c].first : std::string();
				int is_explicit_root = node->isLeader() ? candidates[c].second : 0;
				int rlen = (int)root.size();
				node->relion_MPI_Bcast(&rlen, 1, MPI_INT, 0, MPI_COMM_WORLD);
				node->relion_MPI_Bcast(&is_explicit_root, 1, MPI_INT, 0, MPI_COMM_WORLD);
				if (!node->isLeader())
					root.resize((size_t)rlen);
				if (rlen > 0)
					node->relion_MPI_Bcast(&root[0], rlen, MPI_CHAR, 0, MPI_COMM_WORLD);
				while (root.size() > 1 && root.back() == '/')
					root.pop_back();

				// Check path safety, non-tmpfs (unless explicit root), write access, and >= need_bytes
				const bool rank_stages = do_parallel_disc_io ? !node->isLeader() : node->isLeader();
				int local_ok = 1;
				if (rank_stages)
				{
					local_ok = 0;
					bool safe = !root.empty();
					for (size_t i = 0; safe && i < root.size(); i++)
					{
						const unsigned char ch = static_cast<unsigned char>(root[i]);
						if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
						      (ch >= '0' && ch <= '9') || ch == '/' || ch == '_' || ch == '-' || ch == '.'))
							safe = false;
					}
#ifdef __linux__
					if (safe && !is_explicit_root)
					{
						struct statfs sfs;
						if (::statfs(root.c_str(), &sfs) == 0)
						{
							const unsigned long ft = static_cast<unsigned long>(sfs.f_type);
							if (ft == 0x01021994UL /* TMPFS_MAGIC */ || ft == 0x858458f6UL /* RAMFS_MAGIC */)
								safe = false;
						}
					}
#endif
					if (safe && ::access(root.c_str(), W_OK | X_OK) == 0)
					{
						struct statvfs vfs;
						if (::statvfs(root.c_str(), &vfs) == 0)
						{
							const uint64_t blk_sz = (vfs.f_frsize > 0) ? static_cast<uint64_t>(vfs.f_frsize) : static_cast<uint64_t>(vfs.f_bsize);
							const uint64_t free_bytes = static_cast<uint64_t>(vfs.f_bavail) * blk_sz;
							if (free_bytes >= need_bytes)
								local_ok = 1;
						}
					}
				}
				int all_ok = 0;
				MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
				if (!all_ok)
					continue;

				std::string cand_dir;
				if (node->isLeader())
				{
					cand_dir = root + "/relion_auto_" + std::to_string(static_cast<long long>(::getpid()))
					         + "_" + std::to_string(static_cast<long long>(::getuid()));
				}
				int dlen = (int)cand_dir.size();
				node->relion_MPI_Bcast(&dlen, 1, MPI_INT, 0, MPI_COMM_WORLD);
				if (!node->isLeader())
					cand_dir.resize((size_t)dlen);
				if (dlen > 0)
					node->relion_MPI_Bcast(&cand_dir[0], dlen, MPI_CHAR, 0, MPI_COMM_WORLD);

				int mk_ok = 1;
				bool created_here = false;
				if (rank_stages)
				{
					if (::mkdir(cand_dir.c_str(), 0700) == 0)
					{
						created_here = true;
					}
					else if (errno == EEXIST)
					{
						struct stat st;
						if (::lstat(cand_dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != ::getuid())
							mk_ok = 0;
					}
					else
					{
						mk_ok = 0;
					}
				}
				int all_mk_ok = 0;
				MPI_Allreduce(&mk_ok, &all_mk_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
				if (!all_mk_ok)
				{
					if (created_here)
						(void)::rmdir(cand_dir.c_str());
					continue;
				}
				chosen_dir = cand_dir;
				break;
			}

			if (!chosen_dir.empty())
			{
				fn_scratch = chosen_dir;
				auto_scratch_parent_dir = chosen_dir;
				// In !do_parallel_disc_io mode only leader stages & cleans up (prevents concurrent rm -rf race)
				keep_scratch = (!do_parallel_disc_io && !node->isLeader());
				if (node->isLeader())
				{
					std::cout << " Auto-scratch enabled (--auto_scratch): staging ~"
					          << (static_cast<double>(est_bytes) / (1024.0 * 1024.0 * 1024.0))
					          << " GiB to " << chosen_dir << " (verified across all staging ranks)." << std::endl;
				}
			}
			else if (node->isLeader() && est_bytes > 0)
			{
				std::cout << " WARNING: --auto_scratch found no writable local scratch root with >= "
				          << (static_cast<double>(need_bytes) / (1024.0 * 1024.0 * 1024.0))
				          << " GiB free across all staging ranks; streaming particles directly." << std::endl;
			}
		}
	}

	// Preserve legacy scratch / preread workflows unchanged; only use persistent
	// source-mirrored local NVMe cache when no legacy scratch/preread flag is active.
	if (fn_scratch != "" || do_preread_images)
	{
		relion_cache::setLegacyScratchActive(true);
	}
	else if (relion_cache::isEnabled() && node->isLeader())
	{
		std::cout << " Local NVMe cache active (RELION_LOCAL_CACHE=" << relion_cache::getMode()
		          << "): dir=" << relion_cache::getCacheDir()
		          << " budget=" << relion_cache::getCacheBudgetGb()
		          << " GiB (MPI lazy copy-on-first-pass for remote mounts)." << std::endl;
	}

	// Now copy particle stacks to scratch if needed
	if (fn_scratch != "" && !do_preread_images)
	{
		mydata.setScratchDirectory(fn_scratch, do_reuse_scratch, verb);

		if (!do_reuse_scratch)
		{
			bool also_do_ctfimage = (mymodel.data_dim == 3 && do_ctf_correction);
			if (do_parallel_disc_io)
			{
				FileName fn_lock = mydata.initialiseScratchLock(fn_scratch, fn_out);
				// One rank after the other, all followers pass through mydata.prepareScratchDirectory()
				// This way, only the first rank on each hostname will actually copy the particle stacks
				// The rest will just update the filenames in exp_model
				bool need_to_copy = false;
				for (int inode = 0; inode < node->size; inode++)
				{
					if (inode == 0)
					{
						need_to_copy = false;
					}
					if (inode > 0 && inode == node->rank)
					{
						// The leader removes the lock if it existed
						need_to_copy = mydata.prepareScratchDirectory(fn_scratch, fn_lock);
					}
					MPI_Barrier(MPI_COMM_WORLD);
				}

				int myverb = (node->rank == 1) ? ori_verb : 0; // Only the first follower
				if (need_to_copy)
					mydata.copyParticlesToScratch(myverb, true, also_do_ctfimage, keep_free_scratch_Gb);

				MPI_Barrier(MPI_COMM_WORLD);
				if (!need_to_copy) // This initialises nr_parts_on_scratch on non-first ranks by pretending --reuse_scratch
				{
					mydata.setScratchDirectory(fn_scratch, true, verb);
					keep_scratch=true; // Setting keep_scratch for non-first ranks, to ensure that only first rank on each node deletes scratch during cleanup
				}
			}
			else
			{
				// Only the leader needs to copy the data, as only the leader will be reading in images
				if (node->isLeader())
				{
					mydata.prepareScratchDirectory(fn_scratch);
					mydata.copyParticlesToScratch(1, true, also_do_ctfimage, keep_free_scratch_Gb);
				}
				else
				{
					mydata.copyParticlesToScratch(0, false, also_do_ctfimage, keep_free_scratch_Gb);
				}
			}
		}
	}

	MPI_Barrier(MPI_COMM_WORLD);

	if(!do_split_random_halves)
	{
		if(!node->isLeader())
		{
			/* Set up a bool-array with reference responsibilities for each rank. That is;
			 * if(PPrefRank[i]==true)  //on this rank
			 * 		(set up reference vol and MPI_Bcast)
			 * else()
			 * 		(prepare to receive from MPI_Bcast)
			 */
			mymodel.PPrefRank.assign(mymodel.PPref.size(),true);

			for(int i=0; i<mymodel.PPref.size(); i++)
				mymodel.PPrefRank[i] = ((i)%(node->size-1) == node->rank-1);
		}
		MPI_Barrier(MPI_COMM_WORLD);
	}
#ifdef USE_MPI_COLLECTIVE
	else if (mymodel.nr_bodies > 1 && (node->size - 1) / 2 > 1 && mymodel.PPref.size() > 1)
	{
		if (!node->isLeader())
		{
			const int split_size = (node->size - 1) / 2;
			mymodel.PPrefRank.assign(mymodel.PPref.size(), false);
			for (size_t i = 0; i < mymodel.PPref.size(); i++)
				mymodel.PPrefRank[i] = ((int)(i % (size_t)split_size) == node->splitRank);
		}
		MPI_Barrier(MPI_COMM_WORLD);
	}
#endif
//#define DEBUG_WORKLOAD
#ifdef DEBUG_WORKLOAD
	std::cerr << " node->rank= " << node->rank << " my_first_particle_id= " << my_first_particle_id << " my_last_particle_id= " << my_last_particle_id << std::endl;
#endif
}

void MlOptimiserMpi::expectation()
{
#ifdef TIMING
	timer.tic(TIMING_EXP_1);
#endif
#ifdef DEBUG
	std::cerr << "MlOptimiserMpi::expectation: Entering " << std::endl;
#endif

	did_deep_joint_pps_this_iter = shouldUseDeepJointPPS();

	MultidimArray<long int> first_last_nr_images(7);
	int first_follower = 1;
	// Use maximum of 100 particles for 3D and 10 particles for 2D estimations
	int n_trials_acc = (mymodel.ref_dim==3 && (mymodel.data_dim != 3|| mydata.is_tomo) ) ? 100 : 10;
	n_trials_acc = XMIPP_MIN(n_trials_acc, mydata.numberOfParticles());
	MPI_Status status;

#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
	// Allow parallel FFTW execution
	FourierTransformer::setFftwPlanThreads(nr_threads);
#endif

	// Initialise some stuff
	// A. Update current size (may have been changed to ori_size in autoAdjustAngularSampling) and resolution pointers
	updateImageSizeAndResolutionPointers();

	// B. Set the PPref Fourier transforms, initialise wsum_model, etc.
	// The leader only holds metadata, it does not set up the wsum_model (to save memory)
#ifdef TIMING
	timer.tic(TIMING_EXP_1a);
#endif
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	bool direct_mb_bundles_precreated = false;
#endif
#if defined(_CUDA_ENABLED) && defined(RELION_CUDA_FLOAT2_TEX)
	struct DirectMbBundleCleanupGuard
	{
		std::vector<void*> &bundles;
		bool armed = false;
		explicit DirectMbBundleCleanupGuard(std::vector<void*> &b) : bundles(b) {}
		void disarm() { armed = false; }
		~DirectMbBundleCleanupGuard()
		{
			if (!armed) return;
			for (size_t i = 0; i < bundles.size(); i++)
			{
				MlDeviceBundle *b = (MlDeviceBundle*)bundles[i];
				if (b == NULL) continue;
				if (b->device_id >= 0)
					accGPUSetDevice(b->device_id);
				delete b;
			}
			bundles.clear();
		}
	} direct_mb_bundle_guard(accDataBundles);
#endif
	if (!node->isLeader())
	{
		bool handled_mb_direct_setup = false;
#if defined(_CUDA_ENABLED) && defined(RELION_CUDA_FLOAT2_TEX)
		// SPA-4: Under RELION_MULTIBODY_HOST_MEM >= 1, stream GPU-only (!host_read[e]) body
		// projectors directly from GPU cuFFT into MlDeviceBundle 3D cudaArray textures without
		// allocating/retaining redundant host PPref[e].data copies (preserves RELION_MULTIBODY_HOST_MEM=2 checks).
		if (multibodyMstepPipeMode() >= 1 &&
		    i102PprefRelease() &&
		    do_gpu &&
		    mymodel.nr_bodies > 1 &&
		    mymodel.ref_dim == 3 &&
		    !gpuDevices.empty() &&
		    accDataBundles.empty() &&
		    std::getenv("RELION_NO_GPU_DIRECT_PPREF") == NULL &&
		    i102LogLevel() < 2 &&
		    do_split_random_halves &&
		    ((node->size - 1) / 2) == 1 &&
		    mymodel.PPrefRank.size() <= 1)
		{
			const bool will_calc_acc =
				!((iter == 1 && do_firstiter_cc) || do_always_cc) &&
				!(do_skip_align && do_skip_rotate || do_only_sample_tilt) &&
				(do_auto_refine || !do_grad || iter % 10 == 0 || iter == nr_iter || iter <= 1);
			const bool needs_host_for_acc = (node->rank == first_follower) && will_calc_acc;

			if (!needs_host_for_acc)
			{
				const int n_ppref = (int)mymodel.PPref.size();
				const int n_uploaded = std::min(mymodel.nr_bodies, n_ppref);
				const std::vector<bool> host_read = computeMultibodyHostReadMask(mymodel);
				bool any_gpu_only = false;
				for (int e = 0; e < n_uploaded; e++)
				{
					if (!host_read[e])
					{
						any_gpu_only = true;
						break;
					}
				}
				if (any_gpu_only)
				{
					// Reset random perturbation identically to MlOptimiser::expectationSetup()
					RandomStream rng(random_seed, RANDOM_SAMPLING, iter);
					sampling.resetRandomlyPerturbedSampling(rng);

					MultidimArray<RFLOAT> *my_fourier_mask = (XSIZE(helical_fourier_mask) > 0) ? &helical_fourier_mask : NULL;
					const MultidimArray<RFLOAT> *my_focused_mask = do_focused_mask ? &focused_mask : NULL;
					const Matrix1D<RFLOAT> *my_focused_com = (do_focused_mask && do_focused_center_pivot) ? &focused_com : NULL;
					gpu_direct_ppref_uploaded.clear();
					gpu_direct_ppref_all_bundles = false;

					const size_t n_bundles = gpuDevices.size();
					const size_t owner_bidx = (node->rank > 0) ? ((size_t)(node->rank - 1) % n_bundles) : 0;
					mymodel.gpu_device_id = gpuDevices[owner_bidx];

					std::vector<std::vector<void*>> dst_tex_per_bundle(n_bundles);
					direct_mb_bundle_guard.armed = true;
					for (size_t bi = 0; bi < n_bundles; bi++)
					{
						MlDeviceBundle *b = new MlDeviceBundle(this);
						b->setDevice(gpuDevices[bi]);
						accDataBundles.push_back((void*)b);
						b->prepareProjectorTexturesForDirectUpload(mymodel.current_size, dst_tex_per_bundle[bi]);
					}

					std::vector<void*> dst_tex_owner((size_t)n_ppref, NULL);
					for (int e = 0; e < n_uploaded; e++)
					{
						if (!host_read[e] &&
						    e < (int)dst_tex_per_bundle[owner_bidx].size() &&
						    dst_tex_per_bundle[owner_bidx][e] != NULL)
						{
							dst_tex_owner[e] = dst_tex_per_bundle[owner_bidx][e];
						}
					}

					mymodel.setFourierTransformMaps(!fix_tau, nr_threads, strict_lowres_exp, my_fourier_mask,
					                                &dst_tex_owner, &gpu_direct_ppref_uploaded, NULL,
					                                my_focused_mask, my_focused_com);

					bool all_bcast_ok = true;
					if (n_bundles > 1)
					{
						for (int e = 0; e < n_uploaded; e++)
						{
							if (e >= (int)gpu_direct_ppref_uploaded.size() || !gpu_direct_ppref_uploaded[e])
								continue;
							std::vector<int> dst_devs;
							std::vector<void*> dst_arrs;
							for (size_t bi = 0; bi < n_bundles; bi++)
							{
								if (bi == owner_bidx) continue;
								if (e >= (int)dst_tex_per_bundle[bi].size() || dst_tex_per_bundle[bi][e] == NULL)
								{
									all_bcast_ok = false;
									break;
								}
								dst_devs.push_back(gpuDevices[bi]);
								dst_arrs.push_back(dst_tex_per_bundle[bi][e]);
							}
							if (!all_bcast_ok)
								break;
							if (!vdam_mstep::broadcast3DTextureArray(
									gpuDevices[owner_bidx], dst_tex_per_bundle[owner_bidx][e],
									dst_devs, dst_arrs,
									(int)mymodel.PPref[e].data.xdim,
									(int)mymodel.PPref[e].data.ydim,
									(int)mymodel.PPref[e].data.zdim))
							{
								all_bcast_ok = false;
								gpu_direct_ppref_uploaded[e] = false;
								break;
							}
						}
					}

					if (!all_bcast_ok)
					{
						// Clean fallback to host PPref so setupFixedSizedObjects uploads normally
						gpu_direct_ppref_uploaded.clear();
						gpu_direct_ppref_all_bundles = false;
						mymodel.setFourierTransformMaps(!fix_tau, nr_threads, strict_lowres_exp, my_fourier_mask,
						                                NULL, NULL, NULL, my_focused_mask, my_focused_com);
					}
					else
					{
						gpu_direct_ppref_all_bundles = true;
						// Live self-check under RELION_MULTIBODY_HOST_MEM=2 or RELION_MULTIBODY_MSTEP_PIPE=2
						static int mb_direct_verify_count = 0;
						if ((MlModel::multibodyHostMemMode() == 2 || multibodyMstepPipeMode() == 2) &&
						    mb_direct_verify_count < 2)
						{
							const int min_ires_chk = (strict_lowres_exp > 0)
								? ROUND(mymodel.pixel_size * mymodel.ori_size / strict_lowres_exp)
								: -1;
							for (int e = 0; e < n_uploaded; e++)
							{
								if (e >= (int)gpu_direct_ppref_uploaded.size() || !gpu_direct_ppref_uploaded[e])
									continue;
								const int xd = (int)mymodel.PPref[e].data.xdim;
								const int yd = (int)mymodel.PPref[e].data.ydim;
								const int zd = (int)mymodel.PPref[e].data.zdim;
								std::vector<float> rb_owner;
								if (!vdam_mstep::readback3DTextureArray(gpuDevices[owner_bidx],
								                                        dst_tex_per_bundle[owner_bidx][e],
								                                        xd, yd, zd, rb_owner))
									REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: direct PPref texture readback failed");

								for (size_t idx = 0; idx < rb_owner.size(); idx++)
								{
									if (!std::isfinite(rb_owner[idx]))
										REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: non-finite texel in direct PPref entry " + integerToString(e));
								}

								if (n_bundles > 1)
								{
									for (size_t bi = 0; bi < n_bundles; bi++)
									{
										if (bi == owner_bidx) continue;
										std::vector<float> rb_other;
										if (!vdam_mstep::readback3DTextureArray(gpuDevices[bi],
										                                        dst_tex_per_bundle[bi][e],
										                                        xd, yd, zd, rb_other) ||
										    rb_other.size() != rb_owner.size() ||
										    std::memcmp(rb_other.data(), rb_owner.data(), rb_owner.size() * sizeof(float)) != 0)
											REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: multi-GPU direct PPref P2P mismatch on entry " + integerToString(e));
									}
								}

								const int ibody = mymodel.pointer_body_overlap_inv[e];
								MultidimArray<RFLOAT> mask_scratch, ref_masked, ref_trans;
								const MultidimArray<RFLOAT> &mask_i = mymodel.bodyMaskFull(e, mask_scratch);
								ref_masked = mymodel.Iref[ibody] * mask_i;
								ref_trans.reshape(ref_masked);
								translate(ref_masked, ref_trans, -mymodel.com_bodies[ibody], DONT_WRAP);
								Projector ref_proj(mymodel.ori_size, mymodel.PPref[e].interpolator,
								                   mymodel.PPref[e].padding_factor, mymodel.PPref[e].r_min_nn,
								                   mymodel.data_dim);
								MultidimArray<RFLOAT> dummy_ps;
								ref_proj.computeFourierTransformMap(ref_trans, dummy_ps, mymodel.current_size,
								                                    nr_threads, true, true, min_ires_chk,
								                                    my_fourier_mask, false);
								const size_t n_el = (size_t)MULTIDIM_SIZE(ref_proj.data);
								if (rb_owner.size() != 2 * n_el)
									REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: direct PPref shape mismatch on entry " + integerToString(e));
								const Complex *rc = MULTIDIM_ARRAY(ref_proj.data);
								double num = 0.0, den = 0.0;
								for (size_t idx = 0; idx < n_el; idx++)
								{
									const double rr = (double)(float)rc[idx].real;
									const double ri = (double)(float)rc[idx].imag;
									const double dr = (double)rb_owner[2 * idx + 0] - rr;
									const double di = (double)rb_owner[2 * idx + 1] - ri;
									num += dr * dr + di * di;
									den += rr * rr + ri * ri;
								}
								const double rel_err = std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
								if (!std::isfinite(rel_err) || rel_err > 1e-5)
								{
									REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: direct PPref rel_err="
									             + std::to_string(rel_err) + " on entry " + integerToString(e));
								}
								std::cout << " [RELION_MULTIBODY_MSTEP_PIPE=2] DIRECT_PPREF PASS (rank=" << node->rank
								          << ", iter=" << iter << ", entry=" << e << ", rel_err=" << rel_err << ")" << std::endl;
							}
							mb_direct_verify_count++;
						}
					}

					// Remaining MlOptimiser::expectationSetup() steps (exact parity with src/ml_optimiser.cpp)
					static const bool d2_bpref_skip_zero = []() {
						const char *sp = std::getenv("RELION_STOCK_PARITY");
						if (sp && *sp && std::atoi(sp) != 0) return false;
						const char *e = std::getenv("RELION_BPREF_SKIP_ZERO");
						return !(e && *e && std::atoi(e) == 0);
					}();
					const bool skip_bpref_zero = d2_bpref_skip_zero && do_gpu &&
						!do_skip_align && !do_gpu_skip_align && !do_sycl && !do_cpu && !gpuDevices.empty();
					wsum_model.initZeros(skip_bpref_zero);
					bpref_needs_overwrite = skip_bpref_zero;

					if ((int)exp_thread_transformers.size() != nr_threads)
					{
						exp_thread_transformers.clear();
						exp_thread_transformers.resize(nr_threads);
					}

					const int n_og = mydata.numberOfOpticsGroups();
					cached_logsigma2_per_image.assign(n_og, 0.);
					cached_remapped_sigma_noise.resize(n_og);
					for (int og = 0; og < n_og; og++)
					{
						const int my_img_sz = mydata.getOpticsImageSize(og);
						const RFLOAT my_pix_sz = mydata.getOpticsPixelSize(og);
						const RFLOAT remap_fine = (mymodel.ori_size * mymodel.pixel_size) / (my_img_sz * my_pix_sz);
						RFLOAT ls2 = 0.;
						if (og < (int)Mresol_fine.size() && og < (int)mymodel.sigma2_noise.size())
						{
							const int sig_sz = XSIZE(mymodel.sigma2_noise[og]);
							FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mresol_fine[og])
							{
								const int ires = DIRECT_MULTIDIM_ELEM(Mresol_fine[og], n);
								const int ires_remapped = ROUND(remap_fine * ires);
								if (ires > 0 && ires_remapped < sig_sz)
									ls2 += log(2. * PI * DIRECT_A1D_ELEM(mymodel.sigma2_noise[og], ires_remapped));
							}
						}
						cached_logsigma2_per_image[og] = ls2;

						if (og < (int)mymodel.sigma2_noise.size())
						{
							const int half_sz = my_img_sz / 2 + 1;
							cached_remapped_sigma_noise[og].initZeros(half_sz);
							const RFLOAT remap_img = (my_img_sz * my_pix_sz) / (mymodel.ori_size * mymodel.pixel_size);
							FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(mymodel.sigma2_noise[og])
							{
								const int i_remap = ROUND(remap_img * i);
								if (i_remap >= 0 && i_remap < half_sz)
									DIRECT_A1D_ELEM(cached_remapped_sigma_noise[og], i_remap) = sqrt(sigma2_fudge * DIRECT_A1D_ELEM(mymodel.sigma2_noise[og], i));
							}
						}
					}

					direct_mb_bundles_precreated = true;
					handled_mb_direct_setup = true;
				}
			}
		}
#endif
		if (!handled_mb_direct_setup)
			MlOptimiser::expectationSetup();

		mydata.MDimg.clear();
	}

	MPI_Barrier(MPI_COMM_WORLD);
#ifdef TIMING
	timer.toc(TIMING_EXP_1a);
#endif

	if(!do_split_random_halves)
	{
		if (!node->isLeader())
		{
			const int n_followers = node->size - 1;
			const int K = (int)mymodel.PPref.size();
			bool can_pack_ppref = (mymodel.ref_dim == 2 && mymodel.nr_classes > 1 && mymodel.nr_bodies == 1 &&
			                       K == mymodel.nr_classes && n_followers > 1 &&
			                       sizeof(Complex) == 2 * sizeof(RFLOAT));
			size_t ppref_sz = 0, tau2_sz = 0;
			if (can_pack_ppref)
			{
				ppref_sz = (size_t)MULTIDIM_SIZE(mymodel.PPref[0].data);
				tau2_sz = (size_t)MULTIDIM_SIZE(mymodel.tau2_class[0]);
				for (int c = 1; c < K; c++)
				{
					if ((size_t)MULTIDIM_SIZE(mymodel.PPref[c].data) != ppref_sz ||
					    (size_t)MULTIDIM_SIZE(mymodel.tau2_class[c]) != tau2_sz)
					{
						can_pack_ppref = false;
						break;
					}
				}
			}

			if (can_pack_ppref)
			{
				const size_t per_class = 2 * ppref_sz + tau2_sz;
				const int n_senders = std::min(n_followers, K);
				const size_t max_owned = (size_t)((K + n_followers - 1) / n_followers);
				std::vector<RFLOAT> pack_buf;
				pack_buf.reserve(max_owned * per_class);

				for (int sender = 0; sender < n_senders; sender++)
				{
					std::vector<int> owned;
					for (int c = sender; c < K; c += n_followers)
						owned.push_back(c);

					pack_buf.resize(owned.size() * per_class);
					if (node->followerRank == sender)
					{
						for (size_t idx = 0; idx < owned.size(); idx++)
						{
							const int c = owned[idx];
							RFLOAT *dst = pack_buf.data() + idx * per_class;
							std::memcpy(dst, MULTIDIM_ARRAY(mymodel.PPref[c].data), 2 * ppref_sz * sizeof(RFLOAT));
							std::memcpy(dst + 2 * ppref_sz, MULTIDIM_ARRAY(mymodel.tau2_class[c]), tau2_sz * sizeof(RFLOAT));
						}
					}

					node->relion_MPI_Bcast(pack_buf.data(), (long int)pack_buf.size(), MY_MPI_DOUBLE, sender, node->followerC);

					if (node->followerRank != sender)
					{
						for (size_t idx = 0; idx < owned.size(); idx++)
						{
							const int c = owned[idx];
							const RFLOAT *src = pack_buf.data() + idx * per_class;
							std::memcpy(MULTIDIM_ARRAY(mymodel.PPref[c].data), src, 2 * ppref_sz * sizeof(RFLOAT));
							std::memcpy(MULTIDIM_ARRAY(mymodel.tau2_class[c]), src + 2 * ppref_sz, tau2_sz * sizeof(RFLOAT));
						}
					}
				}
			}
			else
			{
				MPI_Comm ppref_shm_comm = MPI_COMM_NULL;
				bool ppref_same_host = false;
				int ppref_my_crank = 0;
				if (neon_peer::peerMemoryMode() > 0 && (node->size - 1) > 1)
				{
					MPI_Comm_split_type(node->followerC, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &ppref_shm_comm);
					int comm_sz = 0, shm_sz = 0;
					MPI_Comm_size(node->followerC, &comm_sz);
					MPI_Comm_size(ppref_shm_comm, &shm_sz);
					MPI_Comm_rank(node->followerC, &ppref_my_crank);
					ppref_same_host = (shm_sz == comm_sz);
				}
				for(int i=0; i<mymodel.PPref.size(); i++)
				{
					int sender = (i)%(node->size - 1); // which rank did the heavy lifting? -> sender of information
					{
#ifdef MPI_DEBUG
						std::cout << "relion_MPI_Bcast debug: rank = " << node->rank << " i = " << i << " MULTIDIM_SIZE(mymodel.PPref[i].data) = " << MULTIDIM_SIZE(mymodel.PPref[i].data) << " sender = " << sender << " followerC = " << node->followerC << std::endl;
#endif
						bool used_peer = false;
						if (ppref_same_host && MULTIDIM_SIZE(mymodel.PPref[i].data) > 0)
						{
							long info[3] = { (long)getpid(), (long)(uintptr_t)MULTIDIM_ARRAY(mymodel.PPref[i].data), (long)MULTIDIM_SIZE(mymodel.PPref[i].data) };
							if (ppref_my_crank == sender) neon_peer::peerAllowAll(true);
							MPI_Bcast(info, 3, MPI_LONG, sender, node->followerC);
							int local_ok = 1;
							if (ppref_my_crank != sender)
							{
								local_ok = (info[2] == (long)MULTIDIM_SIZE(mymodel.PPref[i].data)) &&
									neon_peer::peerReadable(info[0], (const void *)(uintptr_t)info[1]);
							}
							int all_ok = 0;
							MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, node->followerC);
							if (all_ok)
							{
								int copy_ok = 1;
								if (ppref_my_crank != sender)
								{
									copy_ok = neon_peer::peerGet(info[0], MULTIDIM_ARRAY(mymodel.PPref[i].data),
										(const void *)(uintptr_t)info[1], (size_t)info[2] * sizeof(Complex), nr_threads) ? 1 : 0;
								}
								int all_copy_ok = 0;
								MPI_Allreduce(&copy_ok, &all_copy_ok, 1, MPI_INT, MPI_MIN, node->followerC);
								used_peer = (all_copy_ok != 0);
							}
							if (ppref_my_crank == sender) neon_peer::peerAllowAll(false);
						}
						if (!used_peer)
						{
							// Communicating over all followers means we don't have to allocate on the leader.
							node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.PPref[i].data),
							                       MULTIDIM_SIZE(mymodel.PPref[i].data), MY_MPI_COMPLEX, sender, node->followerC);
						}
						// For multibody refinement with overlapping bodies, there may be more PPrefs than bodies!
						if (i < mymodel.nr_classes * mymodel.nr_bodies)
							node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.tau2_class[i]),
							                       MULTIDIM_SIZE(mymodel.tau2_class[i]), MY_MPI_DOUBLE, sender, node->followerC);
					}
				}
				if (ppref_shm_comm != MPI_COMM_NULL)
					MPI_Comm_free(&ppref_shm_comm);
			}
		}
		MPI_Barrier(MPI_COMM_WORLD);
	}
#ifdef USE_MPI_COLLECTIVE
	else if (mymodel.nr_bodies > 1 && (node->size - 1) / 2 > 1 && mymodel.PPref.size() > 1)
	{
		if (!node->isLeader())
		{
			const int split_size = (node->size - 1) / 2;
			for (size_t i = 0; i < mymodel.PPref.size(); i++)
			{
				const int sender = (int)(i % (size_t)split_size);
				node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.PPref[i].data),
				                       MULTIDIM_SIZE(mymodel.PPref[i].data), MY_MPI_COMPLEX, sender, node->splitC);
				if (i < (size_t)(mymodel.nr_classes * mymodel.nr_bodies))
					node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.tau2_class[i]),
					                       MULTIDIM_SIZE(mymodel.tau2_class[i]), MY_MPI_DOUBLE, sender, node->splitC);
			}
		}
		MPI_Barrier(MPI_COMM_WORLD);
	}
#endif
#ifdef DEBUG
	if(node->rank==2)
	{
		for(int i=0; i<mymodel.PPref.size(); i++)
		{
			FileName fn_tmp;
			fn_tmp.compose("PPref_", i,"dat");
			std::ofstream f;
			f.open(fn_tmp.c_str());
			for (unsigned long j = 0; j < mymodel.PPref[i].data.nzyxdim; j++)
				f << mymodel.PPref[i].data.data[j].real << std::endl;
			f.close();
		}
	}
#endif

#ifdef TIMING
	timer.toc(TIMING_EXP_1);
	timer.tic(TIMING_EXP_2);
#endif
	// C. Calculate expected angular errors
	// Skip for maxCC
	// Skip if not doing alignment
	// During gradient refinement only do this every 10 iterations
	if (!((iter==1 && do_firstiter_cc) || do_always_cc) && !(do_skip_align && do_skip_rotate || do_only_sample_tilt) &&
       (do_auto_refine || !do_grad || iter % 10 == 0 || iter == nr_iter || iter <= 1))
		calculateExpectedAngularErrors(0, n_trials_acc - 1);

#ifdef TIMING
		timer.toc(TIMING_EXP_2);
		timer.tic(TIMING_EXP_3);
#endif
	// D. Update the angular sampling (all nodes except leader)
	if (!do_grad && !node->isLeader() && ( (do_auto_refine || do_auto_sampling) && iter > 1 || (mymodel.nr_classes > 1 && allow_coarser_samplings) ))
		updateAngularSampling(node->rank == 1);

	// D. Update the angular sampling (all nodes except leader) for gradient refinement, only once every 10 iters
	if (do_grad && ( (do_auto_refine || do_auto_sampling) && iter > 1 && iter % 10 == 0 ))
		updateAngularSamplingGrad(0, n_trials_acc - 1, node->rank == 1);

	// The leader needs to know about the updated parameters from updateAngularSampling
	node->relion_MPI_Bcast(&auto_subset_size_order, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&grad_suspended_finer_sampling_iter, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&grad_suspended_local_searches_iter, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&has_fine_enough_angular_sampling, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&nr_iter_wo_resol_gain, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&nr_iter_wo_large_hidden_variable_changes, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&smallest_changes_optimal_classes, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&smallest_changes_optimal_offsets, 1, MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&smallest_changes_optimal_orientations, 1, MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
	if (mymodel.nr_bodies > 1)
		for (int ibody=0; ibody < mymodel.nr_bodies; ibody++)
			node->relion_MPI_Bcast(&mymodel.keep_fixed_bodies[ibody], 1, MPI_INT, first_follower, MPI_COMM_WORLD);

	// Feb15,2016 - Shaoda - copy the following variables to the leader
	if ( (do_helical_refine) && (!(helical_sigma_distance < 0.)) )
	{
		node->relion_MPI_Bcast(&sampling.healpix_order, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
		node->relion_MPI_Bcast(&mymodel.sigma2_rot, 1, MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
		node->relion_MPI_Bcast(&mymodel.sigma2_tilt, 1, MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
		node->relion_MPI_Bcast(&mymodel.sigma2_psi, 1, MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
		node->relion_MPI_Bcast(&mymodel.sigma2_offset, 1, MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
		node->relion_MPI_Bcast(&mymodel.orientational_prior_mode, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	}

	// RELION-5 Neon Version E (E2): Point-to-point transfer of ONLY the 6 local-search metadata fields
	// from first_follower -> leader (NEVER touches Half 2 or mymodel.sigma2_offset -> 100% Gold-Standard pure!).
	// Save & RAII-restore mydata.sorted_idx at end of expectation() so calculateExpectedAngularErrors(0..99)
	// always sees the exact unbiased random order on subsequent iterations.
	struct E2SortedIdxRestoreGuard
	{
		std::vector<long int> &target;
		std::vector<long int> saved;
		bool active = false;
		explicit E2SortedIdxRestoreGuard(std::vector<long int> &t) : target(t) {}
		~E2SortedIdxRestoreGuard() { if (active) target.swap(saved); }
	} e2_sorted_idx_guard(mydata.sorted_idx);

	{
		E2HalfSortParams h1_meta{}, h2_meta{};
		bool have_h1 = false, have_h2 = false;
		const int h2_sender = (do_split_random_halves && node->size > 2) ? 2 : -1;

		if (node->rank == first_follower && first_follower != 0)
		{
			E2HalfSortParams meta{
				sampling.healpix_order,
				mymodel.orientational_prior_mode,
				sampling.isRelax ? 1 : 0,
				(double)mymodel.sigma2_rot,
				(double)mymodel.sigma2_tilt,
				(double)mymodel.sigma2_psi,
				getCoarsePixelsMin()
			};
			node->relion_MPI_Send(&meta, (int)sizeof(meta), MPI_BYTE, 0, MPITAG_PACK, MPI_COMM_WORLD);
		}
		else if (node->isLeader() && first_follower != 0)
		{
			MPI_Status st;
			node->relion_MPI_Recv(&h1_meta, (int)sizeof(h1_meta), MPI_BYTE, first_follower, MPITAG_PACK, MPI_COMM_WORLD, st);
			have_h1 = true;
		}

		if (h2_sender > 0 && h2_sender != first_follower)
		{
			if (node->rank == h2_sender)
			{
				E2HalfSortParams meta{
					sampling.healpix_order,
					mymodel.orientational_prior_mode,
					sampling.isRelax ? 1 : 0,
					(double)mymodel.sigma2_rot,
					(double)mymodel.sigma2_tilt,
					(double)mymodel.sigma2_psi,
					getCoarsePixelsMin()
				};
				node->relion_MPI_Send(&meta, (int)sizeof(meta), MPI_BYTE, 0, MPITAG_PACK, MPI_COMM_WORLD);
			}
			else if (node->isLeader())
			{
				MPI_Status st;
				node->relion_MPI_Recv(&h2_meta, (int)sizeof(h2_meta), MPI_BYTE, h2_sender, MPITAG_PACK, MPI_COMM_WORLD, st);
				have_h2 = true;
			}
		}

		int e2_did_sort = 0;
		if (node->isLeader())
		{
			e2_sorted_idx_guard.saved = mydata.sorted_idx;
			e2_did_sort = sortParticlesByPriorBucket(
					have_h1 ? &h1_meta : NULL,
					have_h2 ? &h2_meta : (have_h1 ? &h1_meta : NULL)) ? 1 : 0;
			if (e2_did_sort) e2_sorted_idx_guard.active = true;
			else e2_sorted_idx_guard.saved.clear();
		}
		node->relion_MPI_Bcast(&e2_did_sort, 1, MPI_INT, 0, MPI_COMM_WORLD);
		if (e2_did_sort != 0 && !mydata.sorted_idx.empty())
		{
			if (!node->isLeader())
			{
				e2_sorted_idx_guard.saved = mydata.sorted_idx;
				e2_sorted_idx_guard.active = true;
			}
			node->relion_MPI_Bcast(mydata.sorted_idx.data(), mydata.sorted_idx.size(), MPI_LONG, 0, MPI_COMM_WORLD);
		}
	}

	// For multi-body refinement: check if all bodies are fixed. If so, don't loop over all particles, but just return
	if (mymodel.nr_bodies > 1)
	{
		int all_fixed = 1;
		for (int ibody=0; ibody < mymodel.nr_bodies; ibody++)
			all_fixed *= mymodel.keep_fixed_bodies[ibody];
		if (all_fixed > 0)
		{
			if (!node->isLeader())
			{
				for (size_t iclass = 0; iclass < mymodel.PPref.size(); iclass++)
					mymodel.PPref[iclass].data.clear();
				if (bpref_needs_overwrite)
				{
					for (size_t iclass = 0; iclass < wsum_model.BPref.size(); iclass++)
					{
						wsum_model.BPref[iclass].data.initZeros();
						wsum_model.BPref[iclass].weight.initZeros();
					}
					bpref_needs_overwrite = false;
				}
			}
			return;
		}
	}

	// E. All nodes, except the leader, check memory and precalculate AB-matrices for on-the-fly shifts
	if (!node->isLeader())
	{
		// Check whether everything fits into memory
		int myverb = (node->rank == first_follower) ? 1 : 0;
		MlOptimiser::expectationSetupCheckMemory(myverb);

	}
	// Follower 1 sends has_converged to everyone else (in particular the leader needs it!)
	node->relion_MPI_Bcast(&has_converged, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&do_join_random_halves, 1, MPI_INT, first_follower, MPI_COMM_WORLD);
#ifdef TIMING
	timer.toc(TIMING_EXP_3);
	timer.tic(TIMING_EXP_4);
	timer.tic(TIMING_EXP_4a);
#endif

	// Wait until expected angular errors have been calculated
	MPI_Barrier(MPI_COMM_WORLD);
#ifdef TIMING
	timer.toc(TIMING_EXP_4a);
#endif
	// Now perform real expectation step in parallel, use an on-demand leader-follower system
#define JOB_FIRST (first_last_nr_images(0))
#define JOB_LAST  (first_last_nr_images(1))
#define JOB_NIMG  (first_last_nr_images(2))
#define JOB_LEN_FN_IMG  (first_last_nr_images(3))
#define JOB_LEN_FN_CTF  (first_last_nr_images(4))
#define JOB_LEN_FN_RECIMG  (first_last_nr_images(5))
#define JOB_WANT_NEXT  (first_last_nr_images(6))
#define JOB_NPAR  (JOB_LAST - JOB_FIRST + 1)

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	/************************************************************************/
	//GPU memory setup

	std::vector<size_t> allocationSizes;
	std::vector<unsigned> threadcountOnDevice;
	MPI_Barrier(MPI_COMM_WORLD);

	// Query co-located rank count once on this node for hardware-adaptive pinned RAM caps
	if (mpi_local_node_ranks <= 0)
	{
		mpi_local_node_ranks = 1;
		MPI_Comm shm_comm = MPI_COMM_NULL;
		if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, node->rank, MPI_INFO_NULL, &shm_comm) == MPI_SUCCESS &&
		    shm_comm != MPI_COMM_NULL)
		{
			int lsize = 1;
			MPI_Comm_size(shm_comm, &lsize);
			mpi_local_node_ranks = std::max(1, lsize);
			MPI_Comm_free(&shm_comm);
		}
	}

	if (do_gpu && ! node->isLeader())
	{
#if defined(_CUDA_ENABLED) && defined(RELION_CUDA_FLOAT2_TEX)
		direct_mb_bundle_guard.disarm();
		const bool use_mgpu_p2p_host_release =
			(!direct_mb_bundles_precreated &&
			 multibodyMstepPipeMode() >= 1 &&
			 i102PprefRelease() &&
			 mymodel.nr_bodies > 1 &&
			 mymodel.ref_dim == 3 &&
			 gpuDevices.size() > 1 &&
			 i102LogLevel() < 2);
		if (use_mgpu_p2p_host_release)
		{
			// SPA-4: On multi-GPU followers where host PPref[e].data was needed earlier (e.g. rank 1
			// accuracy estimation), upload GPU 0 first, then P2P-copy !host_read[e] directly to GPUs 1..N-1
			// and immediately free host PPref[e].data before setting up GPUs 1..N-1.
#ifdef TIMING
			timer.tic(TIMING_EXP_4b);
#endif
			MlDeviceBundle *b0 = new MlDeviceBundle(this);
			b0->setDevice(gpuDevices[0]);
			b0->setupFixedSizedObjects();
			accDataBundles.push_back((void*)b0);

			const int n_ppref = (int)mymodel.PPref.size();
			const int n_uploaded = std::min(mymodel.nr_bodies, n_ppref);
			const std::vector<bool> host_read = computeMultibodyHostReadMask(mymodel);
			std::vector<std::vector<void*>> dst_tex_others(gpuDevices.size());
			for (size_t i = 1; i < gpuDevices.size(); i++)
			{
				MlDeviceBundle *bi = new MlDeviceBundle(this);
				bi->setDevice(gpuDevices[i]);
				accDataBundles.push_back((void*)bi);
				bi->prepareProjectorTexturesForDirectUpload(mymodel.current_size, dst_tex_others[i]);
			}
			for (int e = 0; e < n_uploaded; e++)
			{
				if (host_read[e] || mymodel.PPref[e].data.data == NULL || e >= (int)b0->projectors.size())
					continue;
				void *src_arr = static_cast<void*>(b0->projectors[e].get3DTexArray());
				if (src_arr == NULL)
					continue;
				std::vector<int> dst_devs;
				std::vector<void*> dst_arrs;
				bool can_p2p = true;
				for (size_t i = 1; i < gpuDevices.size(); i++)
				{
					if (e >= (int)dst_tex_others[i].size() || dst_tex_others[i][e] == NULL)
					{
						can_p2p = false;
						break;
					}
					dst_devs.push_back(gpuDevices[i]);
					dst_arrs.push_back(dst_tex_others[i][e]);
				}
				const int xd = (int)mymodel.PPref[e].data.xdim;
				const int yd = (int)mymodel.PPref[e].data.ydim;
				const int zd = (int)mymodel.PPref[e].data.zdim;
				if (b0->projectors[e].getMdlX() != xd || b0->projectors[e].getMdlY() != yd || b0->projectors[e].getMdlZ() != zd)
					can_p2p = false;
				for (size_t i = 1; can_p2p && i < gpuDevices.size(); i++)
				{
					MlDeviceBundle *bi = (MlDeviceBundle*)accDataBundles[i];
					if (e >= (int)bi->projectors.size() ||
					    bi->projectors[e].getMdlX() != xd || bi->projectors[e].getMdlY() != yd || bi->projectors[e].getMdlZ() != zd)
						can_p2p = false;
				}
				if (can_p2p && vdam_mstep::broadcast3DTextureArray(b0->device_id, src_arr, dst_devs, dst_arrs, xd, yd, zd))
				{
					// Release redundant host payload immediately while keeping metadata shape for setupFixedSizedObjects
					mymodel.PPref[e].data.clear();
					mymodel.PPref[e].data.setDimensions(xd, yd, zd, 1);
					mymodel.PPref[e].data.setXmippOrigin();
					mymodel.PPref[e].data.xinit = 0;
				}
			}
			for (size_t i = 1; i < gpuDevices.size(); i++)
			{
				((MlDeviceBundle*)accDataBundles[i])->setupFixedSizedObjects();
			}
#ifdef TIMING
			timer.toc(TIMING_EXP_4b);
#endif
		}
		else
#endif
		for (int i = 0; i < gpuDevices.size(); i ++)
		{
#ifdef TIMING
		timer.tic(TIMING_EXP_4b);
#endif
			MlDeviceBundle *b = direct_mb_bundles_precreated
				? (MlDeviceBundle*)accDataBundles[i]
				: new MlDeviceBundle(this);
			if (!direct_mb_bundles_precreated)
			{
				b->setDevice(gpuDevices[i]);
				accDataBundles.push_back((void*)b);
			}
			// I103: followers sharing this GPU (sizes the VRAM check for the multi-body overlap projectors)
			b->rank_shared_count = (i < (int)gpuDeviceShares.size()) ? std::max(1, gpuDeviceShares[i]) : 1;
			b->setupFixedSizedObjects();
#ifdef TIMING
		timer.toc(TIMING_EXP_4b);
#endif
		}

		threadcountOnDevice.assign(accDataBundles.size(), 0);
		const bool cap_gpu_thr = shouldCapGpuScorerThreads();

		for (int i = 0; i < gpuOptimiserDeviceMap.size(); i ++)
		{
			const int bidx = gpuOptimiserDeviceMap[i];
			const int dev_id = gpuDevices[bidx];
			const int sharing = (bidx >= 0 && bidx < (int)gpuDeviceShares.size()) ? std::max(1, gpuDeviceShares[bidx]) : 1;
			const unsigned max_sc = (mymodel.ref_dim == 2)
				? (unsigned)getMaxGpuScorers2D(dev_id, sharing, (int)gpuDevices.size())
				: (unsigned)getMaxGpuScorers(dev_id, sharing);
			if (cap_gpu_thr && threadcountOnDevice[bidx] >= max_sc)
				continue;
			std::stringstream didSs;
			didSs << "RRr" << node->rank << "t" << gpuOptimisers.size();
			MlOptimiserAccGPU *b = new MlOptimiserAccGPU(this, (MlDeviceBundle*) accDataBundles[bidx], didSs.str().c_str());
			b->resetData();
			gpuOptimisers.push_back((void*)b);
			threadcountOnDevice[bidx] ++;
		}
		if (cap_gpu_thr && gpuOptimisers.size() < gpuOptimiserDeviceMap.size() && node->rank == 1)
		{
			static std::atomic<bool> logged_mpi_cap(false);
			if (!logged_mpi_cap.exchange(true, std::memory_order_acq_rel))
			{
				std::cout << " Note: capping concurrent GPU " << (mymodel.ref_dim == 2 ? "2D" : "3D")
				          << " E-step workers per rank to " << gpuOptimisers.size()
				          << " (hardware-adaptive per GPU; full --j " << nr_threads
				          << " retained for CPU/FFTW/M-step; override with RELION_MAX_GPU_SCORERS or "
				          << (mymodel.ref_dim == 2 ? "RELION_VDAM_MGPU_OPT=0" : "RELION_REFINE_THR_OPT=0") << ")."
				          << std::endl;
			}
		}

		int devCount;
		HANDLE_ERROR(accGPUGetDeviceCount(&devCount));
		for (int i = 0; i < accDataBundles.size(); i ++)
		{
			int did = ((MlDeviceBundle*)accDataBundles[i])->device_id;
			if (did >= devCount || did < 0)
				CRITICAL(ERR_GPUID);
			HANDLE_ERROR(accGPUSetDevice(did));
			HANDLE_ERROR(accGPUDeviceSynchronize());
		}

		i102MemLog(node->rank, iter, "exp_setup", mymodel, wsum_model);
		i102PprefHash(node->rank, iter, mymodel);
#ifdef _CUDA_ENABLED
		// I102: in multi-body runs every bundle now holds the body projectors (PPref[0..nr_bodies-1]) on the GPU.
		// The host copy of a body projector is only read again by the host other-body subtraction, which reads
		// PPref[pointer_body_overlap(ibody, obody)] for ibody != obody. Release the host copies nobody reads.
		if (i102PprefRelease() && mymodel.nr_bodies > 1 && !accDataBundles.empty())
		{
			const int n_ppref = (int)mymodel.PPref.size();
			const std::vector<bool> host_read = computeMultibodyHostReadMask(mymodel);
			const int n_uploaded = std::min(mymodel.nr_bodies, n_ppref);
			for (int e = 0; e < n_uploaded; e++)
				if (!host_read[e])
					mymodel.PPref[e].data.clear();
		}
#endif
	}
	i102MemLog(node->rank, iter, "exp_upload", mymodel, wsum_model);

	// Broadcast actual max follower GPU worker count to leader for accurate guided tail chunking
	{
		int local_gpu_thr = (do_gpu && !node->isLeader()) ? (int)gpuOptimisers.size() : 0;
		int global_max_gpu_thr = 0;
		MPI_Allreduce(&local_gpu_thr, &global_max_gpu_thr, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
		mpi_max_follower_gpu_thr = global_max_gpu_thr;
	}

	// Ensure all follower ranks have finished fixed-size projector/backprojector allocation
	// before sampling free VRAM on shared GPUs (collective across ALL ranks including leader).
	MPI_Barrier(MPI_COMM_WORLD);

#ifdef _CUDA_ENABLED
	// I103: compact device copies of the multi-body overlap projectors for the I72-G1 GPU other-body sum. Uploaded
	// once every follower's fixed-size objects exist, so a shared GPU is judged by its real free memory, and before
	// the pool is sized below (another barrier, as the pool sizing samples free memory on shared GPUs).
	if (do_gpu && mymodel.nr_bodies > 1)
	{
		if (!node->isLeader())
			for (int i = 0; i < accDataBundles.size(); i ++)
				((MlDeviceBundle*)accDataBundles[i])->i103UploadOverlap(
						(i < (int)threadcountOnDevice.size()) ? (int)threadcountOnDevice[i] : nr_threads);
		MPI_Barrier(MPI_COMM_WORLD);
	}
#endif

	if (do_gpu && ! node->isLeader())
	{
		for (int i = 0; i < accDataBundles.size(); i ++)
		{
			MlDeviceBundle *bundle = (MlDeviceBundle*)accDataBundles[i];
			HANDLE_ERROR(accGPUSetDevice(bundle->device_id));

			size_t free, total, allocationSize;
			HANDLE_ERROR(accGPUMemGetInfo( &free, &total ));

			const size_t shares = (size_t)std::max(1, gpuDeviceShares[i]);

#if defined(_CUDA_ENABLED) && !defined(CUDA_NO_CUSTOM_ALLOCATION)
			const bool use_dynamic_pool = !CudaCustomAllocator::useStaticAllocatorEnv();
			if (use_dynamic_pool)
			{
				const size_t thr_pad = std::max<size_t>((size_t)256 << 20, (size_t)threadcountOnDevice[i] * ((size_t)64 << 20));
				const size_t reserveBytes = requested_free_gpu_memory + thr_pad;
				const size_t usable = (free > reserveBytes) ? (free - reserveBytes) : (size_t)((double)free * 0.85);
				allocationSize = usable / shares;
				if (free < 200000000)
					printf("WARNING: The available space on the GPU after initialization (%zu MB) might be insufficient for the expectation step.\n", free/1000000);
				bundle->allocator->enableDynamicMode(bundle->device_id, allocationSize, reserveBytes, (int)shares, explicit_free_gpu_memory, requested_free_gpu_memory, (int)std::max<unsigned>(1u, threadcountOnDevice[i]));
			}
			else
#endif
			{
				free = free / shares;
				size_t required_free = requested_free_gpu_memory + GPU_THREAD_MEMORY_OVERHEAD_MB*1000*1000*threadcountOnDevice[i];

				if (free < required_free)
				{
					printf("WARNING: Ignoring required free GPU memory amount of %zu MB, due to space insufficiency.\n", required_free/1000000);
					allocationSize = (double)free * 0.7;
				}
				else
				{
					allocationSize = free - required_free;
				}

				if (allocationSize < 200000000)
					printf("WARNING: The available space on the GPU after initialization (%zu MB) might be insufficient for the expectation step.\n", allocationSize/1000000);
			}

#ifdef PRINT_GPU_MEM_INFO
			printf("INFO: Projector model size %dx%dx%d\n", (int)mymodel.PPref[0].data.xdim, (int)mymodel.PPref[0].data.ydim, (int)mymodel.PPref[0].data.zdim );
			printf("INFO: Free memory for Custom Allocator of device bundle %d of rank %d is %d MB\n", i, node->rank, (int) ( ((float)allocationSize)/1000000.0 ) );
#endif
			allocationSizes.push_back(allocationSize);
		}
	}

	MPI_Barrier(MPI_COMM_WORLD);

	if (do_gpu && ! node->isLeader())
	{
		for (int i = 0; i < accDataBundles.size(); i ++)
			((MlDeviceBundle*)accDataBundles[i])->setupTunableSizedObjects(allocationSizes[i]);
	}
#if defined(_CUDA_ENABLED) && !defined(CUDA_NO_CUSTOM_ALLOCATION)
	MPI_Barrier(MPI_COMM_WORLD);
	if (do_gpu && ! node->isLeader())
	{
		for (int i = 0; i < accDataBundles.size(); i ++)
		{
			MlDeviceBundle *bundle = (MlDeviceBundle*)accDataBundles[i];
			if (bundle->allocator != NULL && bundle->allocator->isDynamicMode())
				bundle->allocator->refreshFreeMemoryHint();
		}
	}
#endif
#endif // _CUDA_ENABLED or _HIP_ENABLED
#ifdef _SYCL_ENABLED
	if (do_sycl && ! node->isLeader())
	{
		char* pEnvStream = std::getenv("relionSyclUseStream");
		std::string strStream = (pEnvStream == nullptr) ? "0" : pEnvStream;
		std::transform(strStream.begin(), strStream.end(), strStream.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
		const bool isStream = (strStream == "1" || strStream == "on") ? true : false;

		for (int i = 0; i < gpuDevices.size(); i++)
		{
			accDataBundles.push_back((void*)(new MlSyclDataBundle(syclDeviceList[gpuDevices[i]])));
			((MlSyclDataBundle*)accDataBundles[i])->setup(this);
		}

		for (int i = 0; i < gpuOptimiserDeviceMap.size(); i++)
		{
			MlOptimiserSYCL *b = new MlOptimiserSYCL(this, (MlSyclDataBundle*)accDataBundles[gpuOptimiserDeviceMap[i]], isStream, "sycl_optimiser");
			b->resetData();
			b->threadID = i;
			gpuOptimisers.push_back((void*)b);
		}
	}
#endif
#ifdef ALTCPU
	/************************************************************************/
	//CPU memory setup
	if (do_cpu  && ! node->isLeader())
	{
		unsigned nr_classes = mymodel.PPref.size();
		// Allocate Array of complex arrays for this class
		if (posix_memalign((void **)&mdlClassComplex, MEM_ALIGN, nr_classes * sizeof (std::complex<XFLOAT> *)))
			CRITICAL(RAMERR);

		// Set up XFLOAT complex array shared by all threads for each class
		for (int iclass = 0; iclass < nr_classes; iclass++)
		{
			int mdlX = mymodel.PPref[iclass].data.xdim;
			int mdlY = mymodel.PPref[iclass].data.ydim;
			int mdlZ = mymodel.PPref[iclass].data.zdim;
			size_t mdlXYZ;
			if(mdlZ == 0)
				mdlXYZ = (size_t)mdlX*(size_t)mdlY;
			else
				mdlXYZ = (size_t)mdlX*(size_t)mdlY*(size_t)mdlZ;

			try
			{
				mdlClassComplex[iclass] = new std::complex<XFLOAT>[mdlXYZ];
			}
			catch (std::bad_alloc& ba)
			{
				CRITICAL(RAMERR);
			}

			std::complex<XFLOAT> *pData = mdlClassComplex[iclass];

			// Copy results into complex number array
			for (size_t i = 0; i < mdlXYZ; i ++)
			{
				std::complex<XFLOAT> arrayval(
					(XFLOAT) mymodel.PPref[iclass].data.data[i].real,
					(XFLOAT) mymodel.PPref[iclass].data.data[i].imag
				);
				pData[i] = arrayval;
			}
		}

		MlDataBundle *b = new MlDataBundle();
		b->setup(this);
		accDataBundles.push_back((void*)b);
	}  // do_cpu
#endif // ALTCPU
	/************************************************************************/

#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
	// Single-threaded FFTW execution for code inside parallel processing loop
	FourierTransformer::setFftwPlanThreads(1);
#endif

#ifdef TIMING
	timer.toc(TIMING_EXP_4);
#endif
	long int my_nr_particles = (subset_size > 0) ? subset_size : mydata.numberOfParticles();

	// Decide collectively whether to use depth-2 async pool prefetching on followers
	const bool tomo_io_opt = (relion_cache::tomoIoOptMode() > 0);
	int use_depth2_pipeline = 0;
	if (node->isLeader())
	{
		const long int nr_followers = node->size - 1;
		const long int depth2_factor = (MrcsFastReader::getIoNfsOptMode() > 0 || (mydata.is_tomo && tomo_io_opt)) ? 2L : 4L;
		bool spa_ram_ok = true;
		if (!mydata.is_tomo)
		{
			const size_t est_pool_bytes = (size_t)nr_pool * (size_t)mymodel.ori_size * (size_t)mymodel.ori_size * sizeof(RFLOAT);
			spa_ram_ok = (est_pool_bytes <= (1ULL << 30));
		}
		use_depth2_pipeline = (do_parallel_disc_io && !do_preread_images && mymodel.data_dim != 3
			&& (!mydata.is_tomo || tomo_io_opt)
			&& halt_all_followers_except_this <= 0
			&& std::getenv("RELION_NO_POOL_PREFETCH") == NULL
			&& nr_followers > 0
			&& my_nr_particles > depth2_factor * (long int)nr_pool * nr_followers
			&& spa_ram_ok) ? 1 : 0;
	}
	node->relion_MPI_Bcast(&use_depth2_pipeline, 1, MPI_INT, 0, MPI_COMM_WORLD);

	// For STA 2D tilt-series stacks, verify every follower node fits double-buffered pool RAM
	// within min(4 GiB/rank, 25% of node MemAvailable shared across co-located ranks).
	if (mydata.is_tomo && use_depth2_pipeline != 0)
	{
		int local_ram_ok = 1;
		if (!node->isLeader())
		{
			if (!tomo_io_opt)
			{
				local_ram_ok = 0;
			}
			else
			{
				double avg_nr_images = 1.0;
				const long int n_total_p = mydata.numberOfParticles();
				if (n_total_p > 0)
				{
					const long int n_sample = std::min<long int>(n_total_p, 1024L);
					const long int step = std::max<long int>(1L, n_total_p / n_sample);
					uint64_t sum_imgs = 0;
					uint64_t cnt_imgs = 0;
					for (long int p = 0; p < n_total_p && cnt_imgs < (uint64_t)n_sample; p += step)
					{
						sum_imgs += static_cast<uint64_t>(std::max<long int>(1L, mydata.numberOfImagesInParticle(p)));
						cnt_imgs++;
					}
					if (cnt_imgs > 0)
						avg_nr_images = static_cast<double>(sum_imgs) / static_cast<double>(cnt_imgs);
				}
				size_t max_box_sz = (size_t)std::max(1, mymodel.ori_size);
				for (size_t og = 0; og < image_full_size.size(); og++)
					max_box_sz = std::max(max_box_sz, (size_t)std::max(1, image_full_size[og]));
				const double est_double_buf_d = 2.0 * static_cast<double>(nr_pool) * avg_nr_images
					* static_cast<double>(max_box_sz) * static_cast<double>(max_box_sz) * static_cast<double>(sizeof(RFLOAT));
				const uint64_t avail_ram = PoolPrefetch::queryAvailableRamBytes();
				const uint64_t local_ranks = static_cast<uint64_t>(std::max(1, mpi_local_node_ranks));
				const uint64_t safe_cap = (avail_ram > 0)
					? std::min<uint64_t>(4ULL << 30, avail_ram / (4ULL * local_ranks))
					: (1ULL << 30);
				local_ram_ok = (est_double_buf_d > 0.0 && est_double_buf_d <= static_cast<double>(safe_cap)) ? 1 : 0;
			}
		}
		int all_ram_ok = 0;
		MPI_Allreduce(&local_ram_ok, &all_ram_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
		use_depth2_pipeline = all_ram_ok;
	}

	if (node->isLeader())
	{
#ifdef TIMING
		timer.tic(TIMING_EXP_5);
#endif
		try
		{
			long int progress_bar_step_size = XMIPP_MAX(1, my_nr_particles / 60);
			long int prev_barstep = 0;
			long int my_first_particle = 0.;
			long int my_last_particle = my_nr_particles - 1;
			long int my_first_particle_halfset1 = 0;
			long int my_last_particle_halfset1 = mydata.numberOfParticles(1) - 1;
			long int my_first_particle_halfset2 = mydata.numberOfParticles(1);
			long int my_last_particle_halfset2 = mydata.numberOfParticles() - 1;

			if (subset_size > 0)
			{
				my_last_particle_halfset1 = my_nr_particles;
				my_last_particle_halfset2 = mydata.numberOfParticles(1) + my_nr_particles;

			}

			if (verb > 0)
			{
				if (do_grad)
				{
					std::cout << " Gradient optimisation iteration " << iter;
					if (!do_auto_refine)
						std::cout << " of " << nr_iter;
					if (my_nr_particles < mydata.numberOfParticles())
						std::cout << " with " << my_nr_particles << " particles";
					std::cout << " (Step size " << (float) ( (int) (grad_current_stepsize * 100 + .5) ) / 100 << ")";
				}
				else
				{
					std::cout << " Expectation iteration " << iter;
					if (!do_auto_refine)
						std::cout << " of " << nr_iter;
					if (my_nr_particles < mydata.numberOfParticles())
						std::cout << " (with " << my_nr_particles << " particles)";
				}
				std::cout << std::endl;
				init_progress_bar(my_nr_particles);
			}

			// Leader distributes all packages of SomeParticles (supports both depth-1 and depth-2 pipelining)
			int nr_followers_done = 0;
			int random_halfset = 0;
			long int nr_particles_todo, nr_particles_done = 0;
			long int nr_particles_done_halfset1 = 0;
			long int nr_particles_done_halfset2 = 0;
			long int my_nr_particles_done = 0;
			long int nr_particles_completed = 0;

			std::vector<int> in_flight(node->size, 0);
			std::vector<bool> eof_sent(node->size, false);
			std::vector<bool> follower_done_counted(node->size, false);

			// SHWS10052021: reduce frequency of abort check 10-fold
			long int icheck= 0;
			// Wave 14A (D1, adapted from moritztng/tt-cryo relion5-pool-even):
			// Guided self-scheduling shrinks tail pool chunks smoothly so multi-GPU/multi-rank
			// followers finish together instead of straggling by a full nr_pool chunk.
			static const bool d1_pool_even = []() {
				const char *e = std::getenv("RELION_POOL_EVEN");
				return !(e && *e && std::atoi(e) == 0);
			}();
			static const long int d1_pool_div = []() {
				const char *e = std::getenv("RELION_POOL_DIV");
				long int v = (e && *e) ? std::atol(e) : 2L;
				return (v > 0) ? v : 2L;
			}();
			auto d1GuidedChunk = [&](long int remaining, long int half_followers) -> long int {
				if (!d1_pool_even || half_followers <= 1 || remaining <= 0)
					return nr_pool;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
				const bool leader_cap = do_gpu && !do_skip_align &&
				                        ((mymodel.ref_dim == 3 && getRefineThrOptMode() > 0) ||
				                         (mymodel.ref_dim == 2 && getVdamMgpuOptMode() > 0));
#else
				const bool leader_cap = false;
#endif
				const long int eff_floor_thr = (leader_cap && mpi_max_follower_gpu_thr > 0)
					? (long int)mpi_max_follower_gpu_thr
					: (leader_cap ? std::min<long int>((long int)nr_threads, (long int)(mymodel.ref_dim == 2 ? getMaxGpuScorers2D() : getMaxGpuScorers()))
					              : (long int)nr_threads);
				const long int min_floor = XMIPP_MIN((long int)nr_pool, XMIPP_MAX((long int)1, eff_floor_thr));
				const long int denom = d1_pool_div * half_followers;
				const long int guided = (remaining + denom - 1) / denom;
				return XMIPP_MAX(min_floor, XMIPP_MIN((long int)nr_pool, guided));
			};
			const long int d1_h1_followers = (long int)(node->size / 2);
			const long int d1_h2_followers = (long int)((node->size - 1) / 2);
			const long int d1_all_followers = (long int)(node->size - 1);
			while (nr_followers_done < node->size - 1)
			{

				if (icheck%10 == 0)
				{
					if (pipeline_control_check_abort_job()) MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
				}
				icheck++;

				// Receive a job request / completion report from a follower
				if (h11LeaderSleep())
					h11SleepyRecv(node, MULTIDIM_ARRAY(first_last_nr_images), (int)MULTIDIM_SIZE(first_last_nr_images), MPI_LONG, MPI_ANY_SOURCE, MPITAG_JOB_REQUEST, status);
				else
					node->relion_MPI_Recv(MULTIDIM_ARRAY(first_last_nr_images), MULTIDIM_SIZE(first_last_nr_images), MPI_LONG, MPI_ANY_SOURCE, MPITAG_JOB_REQUEST, MPI_COMM_WORLD, status);
				int this_follower = status.MPI_SOURCE;
				const long int want_next = JOB_WANT_NEXT;
				const long int completed_nimg = JOB_NIMG;
				const long int completed_npar = (completed_nimg > 0) ? JOB_NPAR : 0;

//#define DEBUG_MPIEXP2
#ifdef DEBUG_MPIEXP2
				std::cerr << " MASTER RECEIVING from follower= " << this_follower<< " JOB_FIRST= " << JOB_FIRST << " JOB_LAST= " << JOB_LAST
						<< " JOB_NIMG= "<<JOB_NIMG<< " JOB_NPAR= "<<JOB_NPAR<< " WANT_NEXT= " << want_next << std::endl;
#endif
				// Receive and handle updated metadata if this message carries a completed job
				if (completed_nimg > 0)
				{
					exp_metadata.resize(completed_nimg, METADATA_LINE_LENGTH_BEFORE_BODIES + (mymodel.nr_bodies) * METADATA_NR_BODY_PARAMS);
					node->relion_MPI_Recv(MULTIDIM_ARRAY(exp_metadata), MULTIDIM_SIZE(exp_metadata), MY_MPI_DOUBLE, this_follower, MPITAG_METADATA, MPI_COMM_WORLD, status);

					// The leader monitors the changes in the optimal orientations and classes
					monitorHiddenVariableChanges(JOB_FIRST, JOB_LAST);

					// The leader then updates the mydata.MDimg table
					MlOptimiser::setMetaDataSubset(JOB_FIRST, JOB_LAST);

					if (in_flight[this_follower] > 0)
						in_flight[this_follower]--;
					nr_particles_completed += completed_npar;

					if (verb > 0 && nr_particles_completed - prev_barstep > progress_bar_step_size)
					{
						prev_barstep = nr_particles_completed;
						if (subset_size > 0 && do_split_random_halves)
							progress_bar(nr_particles_completed / 2);
						else
							progress_bar(nr_particles_completed);
					}
				}

				if (want_next != 0)
				{
					// See which random_halfset this follower belongs to, and keep track of dispatched particles
					if (do_split_random_halves)
					{
						random_halfset = (this_follower % 2 == 1) ? 1 : 2;
						if (random_halfset == 1)
						{
							my_nr_particles_done = nr_particles_done_halfset1;
							nr_particles_todo = my_last_particle_halfset1 - my_first_particle_halfset1 + 1;
							JOB_FIRST = nr_particles_done_halfset1;
							const long int chunk = d1GuidedChunk(my_last_particle_halfset1 - JOB_FIRST + 1, d1_h1_followers);
							JOB_LAST  = XMIPP_MIN(my_last_particle_halfset1, JOB_FIRST + chunk - 1);
						}
						else
						{
							my_nr_particles_done = nr_particles_done_halfset2;
							nr_particles_todo = my_last_particle_halfset2 - my_first_particle_halfset2 + 1;
							JOB_FIRST = mydata.numberOfParticles(1) + nr_particles_done_halfset2;
							const long int chunk = d1GuidedChunk(my_last_particle_halfset2 - JOB_FIRST + 1, d1_h2_followers);
							JOB_LAST  = XMIPP_MIN(my_last_particle_halfset2, JOB_FIRST + chunk - 1);
						}
					}
					else
					{
						random_halfset = 0;
						my_nr_particles_done = nr_particles_done;
						nr_particles_todo =  my_last_particle - my_first_particle + 1;
						JOB_FIRST = nr_particles_done;
						const long int chunk = d1GuidedChunk(my_last_particle - JOB_FIRST + 1, d1_all_followers);
						JOB_LAST  = XMIPP_MIN(my_last_particle, JOB_FIRST + chunk - 1);
					}

					// Now send out a new job or EOF
					if (my_nr_particles_done < nr_particles_todo)
					{
						MlOptimiser::getMetaAndImageDataSubset(JOB_FIRST, JOB_LAST, !do_parallel_disc_io);
						JOB_NIMG = YSIZE(exp_metadata);
						JOB_LEN_FN_IMG = exp_fn_img.length() + 1; // +1 to include \0 at the end of the string
						JOB_LEN_FN_CTF = exp_fn_ctf.length() + 1;
						JOB_LEN_FN_RECIMG = exp_fn_recimg.length() + 1;
						JOB_WANT_NEXT = 0;
						in_flight[this_follower]++;
					}
					else
					{
						JOB_FIRST = -1;
						JOB_LAST = -1;
						JOB_NIMG = 0;
						JOB_LEN_FN_IMG = 0;
						JOB_LEN_FN_CTF = 0;
						JOB_LEN_FN_RECIMG = 0;
						JOB_WANT_NEXT = 0;
						exp_metadata.clear();
						exp_imagedata.clear();
						eof_sent[this_follower] = true;
					}

#ifdef DEBUG_MPIEXP2
					std::cerr << " MASTER SENDING to follower= " << this_follower<< " JOB_FIRST= " << JOB_FIRST << " JOB_LAST= " << JOB_LAST
									<< " JOB_NIMG= "<<JOB_NIMG<< " JOB_NPAR= "<<JOB_NPAR<< std::endl;
#endif
					node->relion_MPI_Send(MULTIDIM_ARRAY(first_last_nr_images), MULTIDIM_SIZE(first_last_nr_images), MPI_LONG, this_follower, MPITAG_JOB_REPLY, MPI_COMM_WORLD);

					if (JOB_NIMG > 0)
					{
						node->relion_MPI_Send(MULTIDIM_ARRAY(exp_metadata), MULTIDIM_SIZE(exp_metadata), MY_MPI_DOUBLE, this_follower, MPITAG_METADATA, MPI_COMM_WORLD);
						if (do_parallel_disc_io)
						{
							node->relion_MPI_Send((void*)exp_fn_img.c_str(), JOB_LEN_FN_IMG, MPI_CHAR, this_follower, MPITAG_METADATA, MPI_COMM_WORLD);
							if (JOB_LEN_FN_CTF > 1)
								node->relion_MPI_Send((void*)exp_fn_ctf.c_str(), JOB_LEN_FN_CTF, MPI_CHAR, this_follower, MPITAG_METADATA, MPI_COMM_WORLD);
							if (JOB_LEN_FN_RECIMG > 1)
								node->relion_MPI_Send((void*)exp_fn_recimg.c_str(), JOB_LEN_FN_RECIMG, MPI_CHAR, this_follower, MPITAG_METADATA, MPI_COMM_WORLD);
						}
						else
						{
							int my_image_size = mydata.getOpticsImageSize(mydata.getOpticsGroup(JOB_FIRST));
							node->relion_MPI_Send(&my_image_size, 1, MPI_INT, this_follower, MPITAG_IMAGE_SIZE, MPI_COMM_WORLD);
							node->relion_MPI_Send(MULTIDIM_ARRAY(exp_imagedata), MULTIDIM_SIZE(exp_imagedata), MY_MPI_DOUBLE, this_follower, MPITAG_IMAGE, MPI_COMM_WORLD);
						}

						// Advance dispatched particle counts ONLY when a real job was sent
						const long int dispatched_npar = JOB_NPAR;
						nr_particles_done += dispatched_npar;
						if (do_split_random_halves)
						{
							if (random_halfset == 1)
								nr_particles_done_halfset1 += dispatched_npar;
							else
								nr_particles_done_halfset2 += dispatched_npar;
						}
					}
				}

				if (eof_sent[this_follower] && in_flight[this_follower] == 0 && !follower_done_counted[this_follower])
				{
					follower_done_counted[this_follower] = true;
					nr_followers_done++;
				}
			}
		}
		catch (RelionError XE)
		{
			std::cerr << "leader encountered error: " << XE;
			MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_FAILURE);
		}
#ifdef TIMING
		timer.toc(TIMING_EXP_5);
#endif
	}
	else  // if not Leader
	{
#ifdef TIMING
		timer.tic(TIMING_EXP_6);
#endif
		try
		{
			if (halt_all_followers_except_this > 0)
			{
				// Let all followers except this one sleep forever
				if (node->rank != halt_all_followers_except_this)
					while (true)
						sleep(1000);
			}

			if (use_depth2_pipeline)
			{
				struct PoolJob
				{
					long int first = -1, last = -1, nimg = 0;
					MultidimArray<RFLOAT> metadata;
					std::string fn_img, fn_ctf, fn_recimg;
					void clear()
					{
						first = -1; last = -1; nimg = 0;
						metadata.clear();
						fn_img.clear(); fn_ctf.clear(); fn_recimg.clear();
					}
				};

				auto recvJob = [&](PoolJob &job)
				{
					job.clear();
#ifdef TIMING
					timer.tic(TIMING_MPISLAVEWAIT1);
#endif
					node->relion_MPI_Recv(MULTIDIM_ARRAY(first_last_nr_images), MULTIDIM_SIZE(first_last_nr_images), MPI_LONG, 0, MPITAG_JOB_REPLY, MPI_COMM_WORLD, status);
#ifdef TIMING
					timer.toc(TIMING_MPISLAVEWAIT1);
#endif
					if (JOB_NIMG <= 0)
						return;
#ifdef TIMING
					timer.tic(TIMING_MPISLAVEWAIT2);
#endif
					job.first = JOB_FIRST;
					job.last = JOB_LAST;
					job.nimg = JOB_NIMG;
					job.metadata.resize(JOB_NIMG, METADATA_LINE_LENGTH_BEFORE_BODIES + (mymodel.nr_bodies) * METADATA_NR_BODY_PARAMS);
					node->relion_MPI_Recv(MULTIDIM_ARRAY(job.metadata), MULTIDIM_SIZE(job.metadata), MY_MPI_DOUBLE, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);

					std::vector<char> rec_buf((size_t)JOB_LEN_FN_IMG);
					node->relion_MPI_Recv(rec_buf.data(), JOB_LEN_FN_IMG, MPI_CHAR, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
					job.fn_img = rec_buf.data();
					if (JOB_LEN_FN_CTF > 1)
					{
						rec_buf.resize((size_t)JOB_LEN_FN_CTF);
						node->relion_MPI_Recv(rec_buf.data(), JOB_LEN_FN_CTF, MPI_CHAR, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
						job.fn_ctf = rec_buf.data();
					}
					if (JOB_LEN_FN_RECIMG > 1)
					{
						rec_buf.resize((size_t)JOB_LEN_FN_RECIMG);
						node->relion_MPI_Recv(rec_buf.data(), JOB_LEN_FN_RECIMG, MPI_CHAR, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
						job.fn_recimg = rec_buf.data();
					}
#ifdef TIMING
					timer.toc(TIMING_MPISLAVEWAIT2);
#endif
				};

				auto resolveJobFns = [&](const PoolJob &job) -> std::vector<FileName>
				{
					std::vector<FileName> lines;
					lines.reserve((size_t)(job.last - job.first + 1));
					size_t pos = 0;
					const size_t len = job.fn_img.size();
					while (pos <= len)
					{
						size_t nl = job.fn_img.find('\n', pos);
						if (nl == std::string::npos)
						{
							if (pos < len)
								lines.emplace_back(job.fn_img.substr(pos));
							break;
						}
						lines.emplace_back(job.fn_img.substr(pos, nl - pos));
						pos = nl + 1;
					}
					std::vector<FileName> fns;
					fns.reserve((size_t)(job.last - job.first + 1));
					long int off = 0;
					for (long int ps = job.first; ps <= job.last; ps++, off++)
					{
						const long int pid = mydata.sorted_idx[ps];
						FileName fn;
						if (!mydata.getImageNameOnScratch(pid, fn))
						{
							if (off < (long int)lines.size())
								fn = lines[off];
							else
								fn = mydata.particles[pid].name;
						}
						fns.push_back(std::move(fn));
					}
					return fns;
				};

				auto sendInitialRequest = [&]()
				{
					JOB_FIRST = 0;
					JOB_LAST = -1;
					JOB_NIMG = 0;
					JOB_LEN_FN_IMG = 0;
					JOB_LEN_FN_CTF = 0;
					JOB_LEN_FN_RECIMG = 0;
					JOB_WANT_NEXT = 1;
					node->relion_MPI_Send(MULTIDIM_ARRAY(first_last_nr_images), MULTIDIM_SIZE(first_last_nr_images), MPI_LONG, 0, MPITAG_JOB_REQUEST, MPI_COMM_WORLD);
				};

				persistent_async_loader.setFdCache(&mrcs_fd_cache);
				PoolJob cur_job, next_job;

				// Pipeline prime: fetch job 0, submit async load, immediately fetch job 1
				sendInitialRequest();
				recvJob(cur_job);
				if (cur_job.nimg > 0)
				{
					persistent_async_loader.submit(resolveJobFns(cur_job));
					sendInitialRequest();
					recvJob(next_job);
				}

				while (cur_job.nimg > 0)
				{
					persistent_async_loader.waitAndTake(exp_imgs);
					exp_imgs_preloaded = true;
					if (next_job.nimg > 0)
						persistent_async_loader.submit(resolveJobFns(next_job));

					exp_metadata = std::move(cur_job.metadata);
					exp_fn_img = std::move(cur_job.fn_img);
					exp_fn_ctf = std::move(cur_job.fn_ctf);
					exp_fn_recimg = std::move(cur_job.fn_recimg);
					const long int cur_first = cur_job.first;
					const long int cur_last = cur_job.last;
					const long int cur_nimg = cur_job.nimg;

#ifdef TIMING
					timer.tic(TIMING_MPISLAVEWORK);
#endif
					expectationSomeParticles(cur_first, cur_last);
#ifdef TIMING
					timer.toc(TIMING_MPISLAVEWORK);
					timer.tic(TIMING_MPISLAVEWAIT3);
#endif
					const bool need_more = (next_job.nimg > 0);
					JOB_FIRST = cur_first;
					JOB_LAST = cur_last;
					JOB_NIMG = cur_nimg;
					JOB_LEN_FN_IMG = 0;
					JOB_LEN_FN_CTF = 0;
					JOB_LEN_FN_RECIMG = 0;
					JOB_WANT_NEXT = need_more ? 1 : 0;
					node->relion_MPI_Send(MULTIDIM_ARRAY(first_last_nr_images), MULTIDIM_SIZE(first_last_nr_images), MPI_LONG, 0, MPITAG_JOB_REQUEST, MPI_COMM_WORLD);
					node->relion_MPI_Send(MULTIDIM_ARRAY(exp_metadata), MULTIDIM_SIZE(exp_metadata), MY_MPI_DOUBLE, 0, MPITAG_METADATA, MPI_COMM_WORLD);
#ifdef TIMING
					timer.toc(TIMING_MPISLAVEWAIT3);
#endif
					cur_job = std::move(next_job);
					next_job.clear();
					if (need_more)
						recvJob(next_job);
				}

				exp_imagedata.clear();
				exp_metadata.clear();
				if (mydata.is_tomo && tomo_io_opt)
				{
					exp_imgs.clear();
					persistent_async_loader.clearRecycle();
				}
			}
			else
			{
				// Standard depth-1 follower loop
				JOB_FIRST = 0;
				JOB_LAST = -1; // So that initial nr_particles (=JOB_LAST-JOB_FIRST+1) is zero!
				JOB_NIMG = 0;
				JOB_LEN_FN_IMG = 0;
				JOB_LEN_FN_CTF = 0;
				JOB_LEN_FN_RECIMG = 0;
				JOB_WANT_NEXT = 1;
				node->relion_MPI_Send(MULTIDIM_ARRAY(first_last_nr_images), MULTIDIM_SIZE(first_last_nr_images), MPI_LONG, 0, MPITAG_JOB_REQUEST, MPI_COMM_WORLD);

				while (true)
				{
#ifdef TIMING
					timer.tic(TIMING_MPISLAVEWAIT1);
#endif
					//Receive a new bunch of particles
					node->relion_MPI_Recv(MULTIDIM_ARRAY(first_last_nr_images), MULTIDIM_SIZE(first_last_nr_images), MPI_LONG, 0, MPITAG_JOB_REPLY, MPI_COMM_WORLD, status);
#ifdef TIMING
					timer.toc(TIMING_MPISLAVEWAIT1);
#endif

					//Check whether I am done
					if (JOB_NIMG <= 0)
					{
#ifdef DEBUG
						std::cerr <<" follower "<< node->rank << " has finished expectation.."<<std::endl;
#endif
						exp_imagedata.clear();
						exp_metadata.clear();
						break;
					}
					else
					{
#ifdef TIMING
						timer.tic(TIMING_MPISLAVEWAIT2);
#endif
						// Also receive the imagedata and the metadata for these images from the leader
						exp_metadata.resize(JOB_NIMG, METADATA_LINE_LENGTH_BEFORE_BODIES + (mymodel.nr_bodies) * METADATA_NR_BODY_PARAMS);
						node->relion_MPI_Recv(MULTIDIM_ARRAY(exp_metadata), MULTIDIM_SIZE(exp_metadata), MY_MPI_DOUBLE, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);

						// Receive the image filenames or the exp_imagedata
						if (do_parallel_disc_io)
						{
							// Resize the exp_fn_img strings
							char* rec_buf;
							rec_buf = (char *) malloc(JOB_LEN_FN_IMG);
							node->relion_MPI_Recv(rec_buf, JOB_LEN_FN_IMG, MPI_CHAR, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
							exp_fn_img = rec_buf;
							free(rec_buf);
							if (JOB_LEN_FN_CTF > 1)
							{
								char* rec_buf2;
								rec_buf2 = (char *) malloc(JOB_LEN_FN_CTF);
								node->relion_MPI_Recv(rec_buf2, JOB_LEN_FN_CTF, MPI_CHAR, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
								exp_fn_ctf = rec_buf2;
								free(rec_buf2);
							}
							if (JOB_LEN_FN_RECIMG > 1)
							{
								char* rec_buf3;
								rec_buf3 = (char *) malloc(JOB_LEN_FN_RECIMG);
								node->relion_MPI_Recv(rec_buf3, JOB_LEN_FN_RECIMG, MPI_CHAR, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
								exp_fn_recimg = rec_buf3;
								free(rec_buf3);
							}
						}
						else
						{
							int mysize;
							node->relion_MPI_Recv(&mysize, 1, MPI_INT, 0, MPITAG_IMAGE_SIZE, MPI_COMM_WORLD, status);
							// resize the exp_imagedata array
							if (mymodel.data_dim == 3)
							{
								if (do_ctf_correction)
								{
									if (has_converged && do_use_reconstruct_images)
										exp_imagedata.resize(3*mysize, mysize, mysize);
									else
										exp_imagedata.resize(2*mysize, mysize, mysize);
								}
								else
								{
									if (has_converged && do_use_reconstruct_images)
										exp_imagedata.resize(2*mysize, mysize, mysize);
									else
										exp_imagedata.resize(mysize, mysize, mysize);
								}
							}
							else
							{
								if (has_converged && do_use_reconstruct_images)
									exp_imagedata.resize(2*JOB_NIMG, mysize, mysize);
								else
									exp_imagedata.resize(JOB_NIMG, mysize, mysize);
							}
							node->relion_MPI_Recv(MULTIDIM_ARRAY(exp_imagedata), MULTIDIM_SIZE(exp_imagedata), MY_MPI_DOUBLE, 0, MPITAG_IMAGE, MPI_COMM_WORLD, status);
						}

						// Now process these images
#ifdef DEBUG_MPIEXP
						std::cerr << " SLAVE EXECUTING node->rank= " << node->rank << " JOB_FIRST= " << JOB_FIRST << " JOB_LAST= " << JOB_LAST << std::endl;
#endif
#ifdef TIMING
						timer.toc(TIMING_MPISLAVEWAIT2);
						timer.tic(TIMING_MPISLAVEWORK);
#endif
						expectationSomeParticles(JOB_FIRST, JOB_LAST);
#ifdef TIMING
						timer.toc(TIMING_MPISLAVEWORK);
						timer.tic(TIMING_MPISLAVEWAIT3);
#endif

						// Report to the leader how many particles I have processed and request next job
						JOB_WANT_NEXT = 1;
						node->relion_MPI_Send(MULTIDIM_ARRAY(first_last_nr_images), MULTIDIM_SIZE(first_last_nr_images), MPI_LONG, 0, MPITAG_JOB_REQUEST, MPI_COMM_WORLD);
						// Also send the metadata belonging to those
						node->relion_MPI_Send(MULTIDIM_ARRAY(exp_metadata), MULTIDIM_SIZE(exp_metadata), MY_MPI_DOUBLE, 0, MPITAG_METADATA, MPI_COMM_WORLD);

#ifdef TIMING
						timer.toc(TIMING_MPISLAVEWAIT3);
#endif
					}
				}
			}
//		TODO: define MPI_COMM_SLAVES!!!!	MPI_Barrier(node->MPI_COMM_SLAVES);
			i85FinishNoiseGrids(node->rank);
			i102MemLog(node->rank, iter, "exp_loopend", mymodel, wsum_model);

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
			if (do_gpu)
			{
				// I102: the host projectors are not read after the particle loop (stock clears them at the end of
				// expectation). Release them before the device back-projectors are downloaded into BPref, so the
				// two never have to be resident at the same time.
				if (i102PprefRelease())
					for (size_t iclass = 0; iclass < mymodel.PPref.size(); iclass++)
						mymodel.PPref[iclass].data.clear();

				for (int i = 0; i < accDataBundles.size(); i ++)
				{
#ifdef TIMING
		timer.tic(TIMING_EXP_7);
#endif
					MlDeviceBundle* b = ((MlDeviceBundle*)accDataBundles[i]);
					if (b != NULL && b->device_id >= 0)
						HANDLE_ERROR(accGPUSetDevice(b->device_id));
					b->syncAllBackprojects();

					for (int j = 0; j < b->projectors.size(); j++)
						b->projectors[j].clear();

					struct PersistentBPrefStage
					{
						XFLOAT *reals = NULL, *imags = NULL, *weights = NULL;
						unsigned long cap = 0;
						bool pinned = false;
						void release()
						{
							if (pinned)
							{
#ifdef _CUDA_ENABLED
								if (reals)   cudaFreeHost(reals);
								if (imags)   cudaFreeHost(imags);
								if (weights) cudaFreeHost(weights);
#endif
							}
							else
							{
								delete [] reals;
								delete [] imags;
								delete [] weights;
							}
							reals = imags = weights = NULL;
							cap = 0;
							pinned = false;
						}
						void ensure(unsigned long s)
						{
							if (s <= cap) return;
							release();
#ifdef _CUDA_ENABLED
							if (cudaHostAlloc((void **)&reals,   s * sizeof(XFLOAT), cudaHostAllocPortable) == cudaSuccess &&
								cudaHostAlloc((void **)&imags,   s * sizeof(XFLOAT), cudaHostAllocPortable) == cudaSuccess &&
								cudaHostAlloc((void **)&weights, s * sizeof(XFLOAT), cudaHostAllocPortable) == cudaSuccess)
							{
								pinned = true;
							}
							else
							{
								cudaGetLastError();
								if (reals)   { cudaFreeHost(reals);   reals = NULL; }
								if (imags)   { cudaFreeHost(imags);   imags = NULL; }
								if (weights) { cudaFreeHost(weights); weights = NULL; }
							}
#endif
							if (!pinned)
							{
								reals   = new XFLOAT[s];
								imags   = new XFLOAT[s];
								weights = new XFLOAT[s];
							}
							cap = s;
						}
						~PersistentBPrefStage() { release(); }
					};
					// Immortal persistent pinned staging buffer when RELION_REFINE_THR_OPT > 0
					// (avoids re-pinning/unpinning hundreds of MB of host RAM every MPI iteration)
					static PersistentBPrefStage *g_persist_stage = new PersistentBPrefStage();
					PersistentBPrefStage local_stage;
					const int refine_thr_opt = getRefineThrOptMode();
					PersistentBPrefStage &stage = (refine_thr_opt > 0) ? *g_persist_stage : local_stage;

					const bool overwrite_bpref = (i == 0 && bpref_needs_overwrite);
					for (int j = 0; j < b->backprojectors.size(); j++)
					{
						unsigned long s = wsum_model.BPref[j].data.nzyxdim;
						unsigned long dl_elems = (unsigned long)b->backprojectors[j].deviceVoxelCount();
						if (refine_thr_opt == 2 && j == 0 && i == 0 && dl_elems > 0)
						{
							static std::atomic<bool> checked_bpref(false);
							if (!checked_bpref.exchange(true, std::memory_order_acq_rel))
							{
								stage.ensure(dl_elems);
								b->backprojectors[j].getDeviceMdlData(stage.reals, stage.imags, stage.weights);
								std::vector<XFLOAT> ref_r(dl_elems), ref_i(dl_elems), ref_w(dl_elems);
								b->backprojectors[j].getDeviceMdlData(ref_r.data(), ref_i.data(), ref_w.data());
								double max_d = 0.0;
								for (unsigned long k = 0; k < dl_elems; k++)
								{
									max_d = std::max(max_d, std::fabs((double)stage.reals[k] - (double)ref_r[k]));
									max_d = std::max(max_d, std::fabs((double)stage.imags[k] - (double)ref_i[k]));
									max_d = std::max(max_d, std::fabs((double)stage.weights[k] - (double)ref_w[k]));
								}
								if (max_d > 0.0 || !std::isfinite(max_d))
									REPORT_ERROR("RELION_REFINE_THR_OPT=2 self-check FAILED in persistent BPref D2H: max_diff=" + std::to_string(max_d));
								if (node->rank == 1)
									std::cout << " [RELION_REFINE_THR_OPT=2] PASS: verified persistent pinned BPref D2H (" << dl_elems
									          << " voxels, max_diff=0, eff_gpu_thr=" << gpuOptimisers.size() << "/" << nr_threads << ")" << std::endl;
							}
						}
						stage.ensure(dl_elems);

						b->backprojectors[j].getDeviceMdlData(stage.reals, stage.imags, stage.weights);

						Complex* dst_d = wsum_model.BPref[j].data.data;
						RFLOAT*  dst_w = wsum_model.BPref[j].weight.data;
						const XFLOAT *src_r = stage.reals, *src_i = stage.imags, *src_w = stage.weights;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
						if (b->backprojectors[j].isCompact())
						{
							if (bpCompactMode() == 2)
							{
								size_t bad_pad = 0;
								if (!bpcompact::checkCompactPaddingZero(src_r, src_i, src_w, b->backprojectors[j].compactHostPlanes, bad_pad))
									REPORT_ERROR("RELION_BP_COMPACT=2 Level B canary FAILED (MPI): non-zero compact padding voxels=" + std::to_string(bad_pad));
							}
							bpcompact::expandCompactToBPref(
									src_r, src_i, src_w, dst_d, dst_w,
									b->backprojectors[j].mdlX, b->backprojectors[j].mdlY, b->backprojectors[j].mdlZ,
									b->backprojectors[j].compactHostPlanes, overwrite_bpref, nr_threads);
							if (bpCompactMode() == 2)
							{
								size_t bad_out = 0;
								if (!bpcompact::checkOutsideSupportZero(
										dst_d, dst_w,
										b->backprojectors[j].mdlX, b->backprojectors[j].mdlY, b->backprojectors[j].mdlZ,
										b->backprojectors[j].compactHostPlanes, bad_out))
									REPORT_ERROR("RELION_BP_COMPACT=2 Level B canary FAILED (MPI): non-zero outside-support voxels=" + std::to_string(bad_out));
							}
						}
						else
#endif
						if (overwrite_bpref)
						{
							#pragma omp parallel for schedule(static) num_threads(nr_threads) if(s > 131072)
							for (unsigned long n = 0; n < s; n++)
							{
								dst_d[n].real = (RFLOAT) src_r[n];
								dst_d[n].imag = (RFLOAT) src_i[n];
								dst_w[n]      = (RFLOAT) src_w[n];
							}
						}
						else
						{
							#pragma omp parallel for schedule(static) num_threads(nr_threads) if(s > 131072)
							for (unsigned long n = 0; n < s; n++)
							{
								dst_d[n].real += (RFLOAT) src_r[n];
								dst_d[n].imag += (RFLOAT) src_i[n];
								dst_w[n]      += (RFLOAT) src_w[n];
							}
						}

						b->backprojectors[j].clear();
					}
					if (overwrite_bpref)
						bpref_needs_overwrite = false;
					// Dynamically bound persistent pinned staging to available host RAM / co-located ranks
					// (64 MiB..1 GiB/rank) so 8-GPU nodes & 16-32 GiB desktops never lock excessive RAM through M-step.
					size_t persist_cap = (512ULL << 20);
					{
						size_t avail_ram = 0;
						std::ifstream mi("/proc/meminfo");
						std::string mline;
						while (std::getline(mi, mline))
						{
							if (mline.compare(0, 13, "MemAvailable:") == 0)
							{
								std::istringstream iss(mline.substr(13));
								size_t mkb = 0;
								if (iss >> mkb)
									avail_ram = mkb * 1024ULL;
								break;
							}
						}
						if (avail_ram > 0)
						{
							const size_t per_rank_share = avail_ram / (static_cast<size_t>(std::max(1, mpi_local_node_ranks)) * 16ULL);
							persist_cap = std::max<size_t>(64ULL << 20, std::min<size_t>(1ULL << 30, per_rank_share));
						}
					}
					if (refine_thr_opt == 0 || (size_t)stage.cap * 3ULL * sizeof(XFLOAT) > persist_cap)
						stage.release();

					for (int j = 0; j < b->coarseProjectionPlans.size(); j++)
						b->coarseProjectionPlans[j].clear();
#ifdef TIMING
		timer.toc(TIMING_EXP_7);
#endif
				}
				if (bpref_needs_overwrite)
				{
					for (size_t j = 0; j < wsum_model.BPref.size(); j++)
					{
						wsum_model.BPref[j].data.initZeros();
						wsum_model.BPref[j].weight.initZeros();
					}
					bpref_needs_overwrite = false;
				}
#ifdef TIMING
		timer.tic(TIMING_EXP_8);
#endif
				for (int i = 0; i < gpuOptimisers.size(); i ++)
				{
					MlOptimiserAccGPU *opt = (MlOptimiserAccGPU*) gpuOptimisers[i];
					if (opt != NULL && opt->device_id >= 0)
						HANDLE_ERROR(accGPUSetDevice(opt->device_id));
					delete opt;
				}

				gpuOptimisers.clear();


				for (int i = 0; i < accDataBundles.size(); i ++)
				{
					MlDeviceBundle *b = (MlDeviceBundle*) accDataBundles[i];
					if (b == NULL)
						continue;
					if (b->device_id >= 0)
						HANDLE_ERROR(accGPUSetDevice(b->device_id));
#ifdef _CUDA_ENABLED
					b->clearSkipAlignCache();
					b->a2ReleaseCache();
#endif
					b->allocator->syncReadyEvents();
					b->allocator->freeReadyAllocs();
#ifdef _CUDA_ENABLED
					i103VramLog(node->rank, iter, b);
					b->i103NotePoolPeak();
#endif

#if defined DEBUG_CUDA || defined DEBUG_HIP
					if (b->allocator->getNumberOfAllocs() != 0)
					{
						printf("DEBUG_ERROR: Non-zero allocation count encountered in custom allocator between iterations.\n");
						b->allocator->printState();
						fflush(stdout);
						CRITICAL(ERR_CANZ);
					}
#endif
				}

				for (int i = 0; i < accDataBundles.size(); i ++)
				{
					MlDeviceBundle *b = (MlDeviceBundle*) accDataBundles[i];
					if (b == NULL)
						continue;
					if (b->device_id >= 0)
						HANDLE_ERROR(accGPUSetDevice(b->device_id));
					delete b;
				}

				accDataBundles.clear();
#ifdef TIMING
		timer.toc(TIMING_EXP_8);
#endif
			}
#endif // DEBUG_CUDA or DEBUG_HIP
#ifdef _SYCL_ENABLED
			/************************************************************************/
			if (do_sycl)
			{
				for (int i = 0; i < accDataBundles.size(); i++)
				{
					MlSyclDataBundle *b = (MlSyclDataBundle*)accDataBundles[i];
					b->syncAllBackprojects();

					for (int j = 0; j < b->projectors.size(); j++)
						b->projectors[j].clear();

					for (int j = 0; j < b->backprojectors.size(); j++)
					{
						unsigned long s = wsum_model.BPref[j].data.nzyxdim;
						deviceStream_t stream = b->backprojectors[j].stream;
						XFLOAT *reals = (XFLOAT*)(stream->syclMalloc(s * sizeof(XFLOAT), syclMallocType::host));
						XFLOAT *imags = (XFLOAT*)(stream->syclMalloc(s * sizeof(XFLOAT), syclMallocType::host));
						XFLOAT *weights = (XFLOAT*)(stream->syclMalloc(s * sizeof(XFLOAT), syclMallocType::host));

						b->backprojectors[j].getMdlData(reals, imags, weights);

						for (unsigned long n = 0; n < s; n++)
						{
							wsum_model.BPref[j].data.data[n].real += (RFLOAT) reals[n];
							wsum_model.BPref[j].data.data[n].imag += (RFLOAT) imags[n];
							wsum_model.BPref[j].weight.data[n] += (RFLOAT) weights[n];
						}

						stream->syclFree(reals);
						stream->syclFree(imags);
						stream->syclFree(weights);

						b->backprojectors[j].clear();
					}

					for (int j = 0; j < b->coarseProjectionPlans.size(); j++)
						b->coarseProjectionPlans[j].clear();
				}

				for (int i = 0; i < gpuOptimisers.size(); i++)
					delete (MlOptimiserSYCL*)gpuOptimisers[i];

				gpuOptimisers.clear();

				for (int i = 0; i < accDataBundles.size(); i++)
					delete (MlSyclDataBundle*)accDataBundles[i];

				accDataBundles.clear();
			}
#endif
#ifdef ALTCPU
			if (do_cpu)
			{
				MlDataBundle* b = (MlDataBundle*) accDataBundles[0];

#ifdef DEBUG
				std::cerr << "Faux thread id: " << b->thread_id << std::endl;
#endif

				for (int j = 0; j < b->projectors.size(); j++)
					b->projectors[j].clear();

				for (int j = 0; j < b->backprojectors.size(); j++)
				{
					unsigned long s = wsum_model.BPref[j].data.nzyxdim;
					XFLOAT *reals = NULL;
					XFLOAT *imags = NULL;
					XFLOAT *weights = NULL;

					b->backprojectors[j].getMdlDataPtrs(reals, imags, weights);

					for (unsigned long n = 0; n < s; n++)
					{
						wsum_model.BPref[j].data.data[n].real += (RFLOAT) reals[n];
						wsum_model.BPref[j].data.data[n].imag += (RFLOAT) imags[n];
						wsum_model.BPref[j].weight.data[n] += (RFLOAT) weights[n];
					}

					b->backprojectors[j].clear();
				}

				for (int j = 0; j < b->coarseProjectionPlans.size(); j++)
					b->coarseProjectionPlans[j].clear();

				delete b;
				accDataBundles.clear();

				// Now clean up
				unsigned nr_classes = mymodel.nr_classes;
				for (int iclass = 0; iclass < nr_classes; iclass++)
				{
					delete [] mdlClassComplex[iclass];
				}
				free(mdlClassComplex);

				tbbCpuOptimiser.clear();
			}
#endif  // ALTCPU
		}
		catch (RelionError XE)
		{
			std::cerr << "follower "<< node->rank << " encountered error: " << XE;
			MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_FAILURE);
		}
#ifdef TIMING
		timer.toc(TIMING_EXP_6);
#endif
	}  // Follower node

#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
	// Allow parallel FFTW execution to continue now that we are outside the parallel
	// portion of expectation
	FourierTransformer::setFftwPlanThreads(nr_threads);
#endif

	// Just make sure the temporary arrays are empty...
	exp_imagedata.clear();
	exp_metadata.clear();

	if (verb > 0)
	{
		progress_bar(my_nr_particles);
	}

#ifdef TIMING
	// Measure how long I have to wait for the rest
	timer.tic(TIMING_MPIWAIT);
	node->barrierWait();
	timer.toc(TIMING_MPIWAIT);
#endif

	// Wait until expected angular errors have been calculated
	MPI_Barrier(MPI_COMM_WORLD);

	// All followers clear all projectors (including body/overlap projectors) to save memory
	if (!node->isLeader())
	{
		for (size_t iclass = 0; iclass < mymodel.PPref.size(); iclass++)
			mymodel.PPref[iclass].data.clear();
	}
	i102MemLog(node->rank, iter, "exp_end", mymodel, wsum_model);


#ifdef DEBUG
	std::cerr << "MlOptimiserMpi::expectation: done" << std::endl;
#endif
}

void MlOptimiserMpi::combineAllWeightedSumsViaFile()
{

#ifdef TIMING
	timer.tic(TIMING_MPICOMBINEDISC);
#endif
	MultidimArray<RFLOAT> Mpack;
	FileName fn_pack;

	int nr_halfsets = (do_split_random_halves) ? 2 : 1;

	// Only need to combine if there are more than one followers per subset!
	if ((node->size - 1)/nr_halfsets > 1)
	{
		// A. First all followers pack up their wsum_model (this is done simultaneously)
		if (!node->isLeader())
		{
			wsum_model.pack(Mpack); // use negative piece and nr_pieces to only make a single Mpack, i.e. do not split into multiple pieces
		}

		// B. All followers write their Mpack to disc. Do this SEQUENTIALLY to prevent heavy load on disc I/O
		for (int this_follower = 1; this_follower < node->size; this_follower++ )
		{
			if (this_follower == node->rank)
			{
				fn_pack.compose(fn_out+"_rank", node->rank, "tmp");
				Mpack.writeBinary(fn_pack);
				//std::cerr << "Rank "<< node->rank <<" has written: "<<fn_pack << " sum= "<<Mpack.sum()<< std::endl;
			}
			if (!do_parallel_disc_io)
				MPI_Barrier(MPI_COMM_WORLD);
		}
		MPI_Barrier(MPI_COMM_WORLD);

		// C. First follower of each subset reads all other followers' Mpack; sum; and write sum to disc
		// Again, do this SEQUENTIALLY to prevent heavy load on disc I/O
		for (int first_follower = 1; first_follower <= nr_halfsets; first_follower++)
		{
			if (node->rank == first_follower)
			{
				for (int other_follower = first_follower + nr_halfsets; other_follower < node->size; other_follower+= nr_halfsets )
				{
					fn_pack.compose(fn_out+"_rank", other_follower, "tmp");
					Mpack.readBinaryAndSum(fn_pack);
					//std::cerr << "Follower "<<node->rank<<" has read "<<fn_pack<< " sum= "<<Mpack.sum() << std::endl;
				}
				// After adding all Mpacks together: write the sum to disc
				fn_pack.compose(fn_out+"_rank", node->rank, "tmp");
				Mpack.writeBinary(fn_pack);
				//std::cerr << "Follower "<<node->rank<<" is writing total SUM in "<<fn_pack << std::endl;
			}
			if (!do_parallel_disc_io)
				MPI_Barrier(MPI_COMM_WORLD);
		}
		MPI_Barrier(MPI_COMM_WORLD);

		// D. All other followers read the summed Mpack from their first_follower
		// Again, do this SEQUENTIALLY to prevent heavy load on disc I/O
		for (int this_follower = nr_halfsets + 1; this_follower < node->size; this_follower++ )
		{
			if (this_follower == node->rank)
			{
				// Find out who is the first follower in this subset
				int first_follower;
				if (!do_split_random_halves)
					first_follower = 1;
				else
					first_follower = (this_follower % 2 == 1) ? 1 : 2;

				// Read the corresponding Mpack (which now contains the sum of all Mpacks)
				fn_pack.compose(fn_out+"_rank", first_follower, "tmp");
				Mpack.readBinary(fn_pack);
				//std::cerr << "Rank "<< node->rank <<" has read: "<<fn_pack << " sum= "<<Mpack.sum()<< std::endl;
			}
			if (!do_parallel_disc_io)
				MPI_Barrier(MPI_COMM_WORLD);
		}
		MPI_Barrier(MPI_COMM_WORLD);

		// E. All followers delete their own temporary file
		// Again, do this SEQUENTIALLY to prevent heavy load on disc I/O
		for (int this_follower = 1; this_follower < node->size; this_follower++ )
		{
			if (this_follower == node->rank)
			{
				fn_pack.compose(fn_out+"_rank", node->rank, "tmp");
				remove((fn_pack).c_str());
				//std::cerr << "Rank "<< node->rank <<" has deleted: "<<fn_pack << std::endl;
			}
			if (!do_parallel_disc_io)
				MPI_Barrier(MPI_COMM_WORLD);
		}

		// F. Finally all followers unpack Msum into their wsum_model (do this simultaneously)
		if (!node->isLeader())
			wsum_model.unpack(Mpack);

	} // end if ((node->size - 1)/nr_halfsets > 1)
#ifdef TIMING
	timer.toc(TIMING_MPICOMBINEDISC);
#endif

}

void MlOptimiserMpi::combineAllWeightedSums()
{
#ifdef TIMING
	timer.tic(TIMING_MPICOMBINENETW);
#endif

	// Pack all weighted sums in Mpack
	MultidimArray<RFLOAT> Mpack, Msum;
	MPI_Status status;

	// First follower manually sums over all other followers of it's subset
	// And then sends results back to all those followers
	// When splitting the data into two random halves, perform two passes: one for each subset
	int nr_halfsets = (do_split_random_halves) ? 2 : 1;
#ifdef DEBUG
	std::cerr << " starting combineAllWeightedSums..." << std::endl;
#endif
	// Only combine weighted sums if there are more than one followers per subset!
	if ((node->size - 1)/nr_halfsets > 1)
	{
#ifdef USE_MPI_COLLECTIVE
		if (!node->isLeader())
		{
			if (bpref_needs_overwrite)
			{
				for (size_t iclass = 0; iclass < wsum_model.BPref.size(); iclass++)
				{
					wsum_model.BPref[iclass].data.initZeros();
					wsum_model.BPref[iclass].weight.initZeros();
				}
				bpref_needs_overwrite = false;
			}
			MPI_Comm rcomm = do_split_random_halves ? node->splitC : node->followerC;
			bool used_peer = false;
			const int peer_mode = neon_peer::peerMemoryMode();
			if (peer_mode > 0 && !wsum_model.BPref.empty())
			{
				MPI_Comm shm_comm = MPI_COMM_NULL;
				MPI_Comm_split_type(rcomm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm_comm);
				int comm_sz = 0, shm_sz = 0, my_crank = 0;
				MPI_Comm_size(rcomm, &comm_sz);
				MPI_Comm_size(shm_comm, &shm_sz);
				MPI_Comm_rank(rcomm, &my_crank);
				if (shm_sz == comm_sz && comm_sz > 1)
				{
					const size_t nbp = wsum_model.BPref.size();
					// Gather (pid, data_ptr, data_nzyx, weight_ptr, weight_nzyx) for each BPref to root (my_crank == 0)
					long my_pid = (long)getpid();
					std::vector<long> all_pids(comm_sz, 0);
					MPI_Allgather(&my_pid, 1, MPI_LONG, all_pids.data(), 1, MPI_LONG, rcomm);
					if (my_crank != 0)
						neon_peer::peerAllow(all_pids[0]);
					else
						neon_peer::peerAllowAll(true);

					std::vector<long> my_meta(nbp * 4, 0);
					for (size_t c = 0; c < nbp; c++)
					{
						my_meta[c * 4 + 0] = (long)(uintptr_t)MULTIDIM_ARRAY(wsum_model.BPref[c].data);
						my_meta[c * 4 + 1] = (long)MULTIDIM_SIZE(wsum_model.BPref[c].data);
						my_meta[c * 4 + 2] = (long)(uintptr_t)MULTIDIM_ARRAY(wsum_model.BPref[c].weight);
						my_meta[c * 4 + 3] = (long)MULTIDIM_SIZE(wsum_model.BPref[c].weight);
					}
					std::vector<long> all_meta((size_t)comm_sz * nbp * 4, 0);
					MPI_Allgather(my_meta.data(), (int)(nbp * 4), MPI_LONG, all_meta.data(), (int)(nbp * 4), MPI_LONG, rcomm);

					int probe_ok = 1;
					if (my_crank == 0)
					{
						for (int p = 1; p < comm_sz && probe_ok; p++)
						{
							for (size_t c = 0; c < nbp && probe_ok; c++)
							{
								const long dsz = all_meta[((size_t)p * nbp + c) * 4 + 1];
								const long wsz = all_meta[((size_t)p * nbp + c) * 4 + 3];
								if (dsz != my_meta[c * 4 + 1] || wsz != my_meta[c * 4 + 3])
									probe_ok = 0;
								else if (dsz > 0 && !neon_peer::peerReadable(all_pids[p], (const void *)(uintptr_t)all_meta[((size_t)p * nbp + c) * 4 + 0]))
									probe_ok = 0;
								else if (wsz > 0 && !neon_peer::peerReadable(all_pids[p], (const void *)(uintptr_t)all_meta[((size_t)p * nbp + c) * 4 + 2]))
									probe_ok = 0;
							}
						}
					}
					else
					{
						if (my_meta[1] > 0 && !neon_peer::peerReadable(all_pids[0], (const void *)(uintptr_t)all_meta[0]))
							probe_ok = 0;
					}
					int all_probe_ok = 0;
					MPI_Allreduce(&probe_ok, &all_probe_ok, 1, MPI_INT, MPI_MIN, rcomm);

					if (all_probe_ok)
					{
						// Optional self-check mode (RELION_PEER_MEMORY=2): keep reference MPI sum of BPref[0]
						std::vector<RFLOAT> ref_d0, ref_w0;
						if (peer_mode == 2 && nbp > 0)
						{
							const size_t dsz = MULTIDIM_SIZE(wsum_model.BPref[0].data);
							const size_t wsz = MULTIDIM_SIZE(wsum_model.BPref[0].weight);
							ref_d0.resize(dsz * 2);
							ref_w0.resize(wsz);
							if (dsz > 0) memcpy(ref_d0.data(), MULTIDIM_ARRAY(wsum_model.BPref[0].data), dsz * 2 * sizeof(RFLOAT));
							if (wsz > 0) memcpy(ref_w0.data(), MULTIDIM_ARRAY(wsum_model.BPref[0].weight), wsz * sizeof(RFLOAT));
							if (dsz > 0) node->relion_MPI_Allreduce(MPI_IN_PLACE, ref_d0.data(), (std::ptrdiff_t)(dsz * 2), MY_MPI_DOUBLE, MPI_SUM, rcomm);
							if (wsz > 0) node->relion_MPI_Allreduce(MPI_IN_PLACE, ref_w0.data(), (std::ptrdiff_t)wsz, MY_MPI_DOUBLE, MPI_SUM, rcomm);
						}

						// 1. Reduce small non-volume scalars/spectra/pdf_direction via MPI_Allreduce
						wsum_model.pack(Mpack, /*with_volumes=*/false);
						node->relion_MPI_Allreduce(MPI_IN_PLACE, MULTIDIM_ARRAY(Mpack), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, MPI_SUM, rcomm);
						wsum_model.unpack(Mpack, /*with_volumes=*/false);

						// 2. Fence before root reads peer BPref buffers directly in-place
						MPI_Barrier(rcomm);
						int reduce_ok = 1;
						if (my_crank == 0)
						{
							std::vector<long> peer_pids;
							peer_pids.reserve((size_t)(comm_sz - 1));
							for (int p = 1; p < comm_sz; p++)
								peer_pids.push_back(all_pids[p]);
							for (size_t c = 0; c < nbp && reduce_ok; c++)
							{
								const size_t dsz = MULTIDIM_SIZE(wsum_model.BPref[c].data);
								const size_t wsz = MULTIDIM_SIZE(wsum_model.BPref[c].weight);
								std::vector<const RFLOAT *> d_ptrs, w_ptrs;
								d_ptrs.reserve(peer_pids.size());
								w_ptrs.reserve(peer_pids.size());
								for (int p = 1; p < comm_sz; p++)
								{
									d_ptrs.push_back(reinterpret_cast<const RFLOAT *>((uintptr_t)all_meta[((size_t)p * nbp + c) * 4 + 0]));
									w_ptrs.push_back(reinterpret_cast<const RFLOAT *>((uintptr_t)all_meta[((size_t)p * nbp + c) * 4 + 2]));
								}
								if (dsz > 0 && !neon_peer::peerAddMulti(peer_pids, reinterpret_cast<RFLOAT *>(MULTIDIM_ARRAY(wsum_model.BPref[c].data)), d_ptrs, dsz * 2, nr_threads))
									reduce_ok = 0;
								if (wsz > 0 && !neon_peer::peerAddMulti(peer_pids, MULTIDIM_ARRAY(wsum_model.BPref[c].weight), w_ptrs, wsz, nr_threads))
									reduce_ok = 0;
							}
						}
						int step2_ok = 0;
						MPI_Allreduce(&reduce_ok, &step2_ok, 1, MPI_INT, MPI_MIN, rcomm);

						// 3. Copy reduced BPref back to non-root peers when required (multi-class, VDAM/SGD, MultiBody, pps_exp).
						//    For standard single-class Refine3D (!do_grad, !grad_pseudo_halfsets, !did_deep_joint_pps_this_iter),
						//    only half-set root (rank 1 / rank 2) reconstructs BPref[0].
						const bool skip_copyback = (peer_mode != 2) &&
							(mymodel.nr_classes * mymodel.nr_bodies == 1) &&
							!do_grad && !grad_pseudo_halfsets && !did_deep_joint_pps_this_iter &&
							(nbp == 1);
						if (!skip_copyback && step2_ok)
						{
							if (my_crank != 0)
							{
								for (size_t c = 0; c < nbp && reduce_ok; c++)
								{
									const size_t dsz = MULTIDIM_SIZE(wsum_model.BPref[c].data);
									const size_t wsz = MULTIDIM_SIZE(wsum_model.BPref[c].weight);
									if (dsz > 0 && !neon_peer::peerGet(all_pids[0], MULTIDIM_ARRAY(wsum_model.BPref[c].data),
											(const void *)(uintptr_t)all_meta[c * 4 + 0], dsz * sizeof(Complex), nr_threads))
										reduce_ok = 0;
									if (wsz > 0 && !neon_peer::peerGet(all_pids[0], MULTIDIM_ARRAY(wsum_model.BPref[c].weight),
											(const void *)(uintptr_t)all_meta[c * 4 + 2], wsz * sizeof(RFLOAT), nr_threads))
										reduce_ok = 0;
								}
							}
							MPI_Barrier(rcomm);
						}

						reduce_ok = (reduce_ok && step2_ok) ? 1 : 0;
						int all_reduce_ok = 0;
						MPI_Allreduce(&reduce_ok, &all_reduce_ok, 1, MPI_INT, MPI_MIN, rcomm);
						if (!all_reduce_ok)
							REPORT_ERROR("RELION_PEER_MEMORY: process_vm_readv failed mid-reduction");

						if (peer_mode == 2 && nbp > 0)
						{
							const size_t dsz = MULTIDIM_SIZE(wsum_model.BPref[0].data);
							const size_t wsz = MULTIDIM_SIZE(wsum_model.BPref[0].weight);
							const RFLOAT *got_d = reinterpret_cast<const RFLOAT *>(MULTIDIM_ARRAY(wsum_model.BPref[0].data));
							const RFLOAT *got_w = MULTIDIM_ARRAY(wsum_model.BPref[0].weight);
							double max_err = 0.0, max_mag = 1.0;
							for (size_t i = 0; i < dsz * 2; i++)
							{
								max_mag = std::max(max_mag, std::fabs((double)ref_d0[i]));
								max_err = std::max(max_err, std::fabs((double)got_d[i] - (double)ref_d0[i]));
							}
							for (size_t i = 0; i < wsz; i++)
							{
								max_mag = std::max(max_mag, std::fabs((double)ref_w0[i]));
								max_err = std::max(max_err, std::fabs((double)got_w[i] - (double)ref_w0[i]));
							}
							if (max_err > 1e-10 * max_mag)
								REPORT_ERROR("RELION_PEER_MEMORY=2 self-check mismatch vs MPI_Allreduce");
						}
						used_peer = true;
					}
					if (my_crank == 0)
						neon_peer::peerAllowAll(false);
					else
						neon_peer::peerAllow(0);
				}
				if (shm_comm != MPI_COMM_NULL)
					MPI_Comm_free(&shm_comm);
			}

			if (!used_peer)
			{
				// Pack wsum_model and perform in-place MPI_Allreduce (cuts peak RAM in half!)
				wsum_model.pack(Mpack);

				if (do_split_random_halves)
					node->relion_MPI_Allreduce(MPI_IN_PLACE, MULTIDIM_ARRAY(Mpack), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, MPI_SUM, node->splitC);
				else
					node->relion_MPI_Allreduce(MPI_IN_PLACE, MULTIDIM_ARRAY(Mpack), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, MPI_SUM, node->followerC);
 #ifdef DEBUG
				if (node->rank == 1) std::cerr << " MPI_Allreduce MULTIDIM_SIZE(Mpack)= "<< MULTIDIM_SIZE(Mpack) << std::endl;
 #endif

				wsum_model.unpack(Mpack);
			}
		}
#else
		// Loop over possibly multiple instances of Mpack of maximum size
		int piece = 0;
		int nr_pieces = 1;
		while (piece < nr_pieces)
		{
			// All nodes except those who will reset nr_pieces piece will pass while loop in next pass
			nr_pieces = 0;

			// First all followers pack up their wsum_model
			if (!node->isLeader())
			{
				wsum_model.pack(Mpack, piece, nr_pieces);
				// The first follower(s) set Msum equal to Mpack, the others initialise to zero
				if (node->rank <= nr_halfsets)
					Msum = Mpack;
				else
					Msum.initZeros(Mpack);
			}


			// Loop through all followers: each follower sends its Msum to the next follower for its subset.
			// Each next follower sums its own Mpack to the received Msum and sends it on to the next follower
			for (int this_follower = 1; this_follower < node->size; this_follower++ )
			{
				// Find out who is the first follower in this subset
				int first_follower;
				if (!do_split_random_halves)
					first_follower = 1;
				else
					first_follower = (this_follower % 2 == 1) ? 1 : 2;

				// Find out who is the next follower in this subset
				int other_follower = this_follower + nr_halfsets;

				if (other_follower < node->size)
				{
					if (node->rank == this_follower)
					{
#ifdef DEBUG
						std::cerr << " AA SEND node->rank= " << node->rank << " MULTIDIM_SIZE(Msum)= "<< MULTIDIM_SIZE(Msum)
								<< " this_follower= " << this_follower << " other_follower= "<<other_follower << std::endl;
#endif
						node->relion_MPI_Send(MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Msum), MY_MPI_DOUBLE, other_follower, MPITAG_PACK, MPI_COMM_WORLD);
					}
					else if (node->rank == other_follower)
					{
						node->relion_MPI_Recv(MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Msum), MY_MPI_DOUBLE, this_follower, MPITAG_PACK, MPI_COMM_WORLD, status);
#ifdef DEBUG
						std::cerr << " AA RECV node->rank= " << node->rank  << " MULTIDIM_SIZE(Msum)= "<< MULTIDIM_SIZE(Msum)
								<< " this_follower= " << this_follower << " other_follower= "<<other_follower << std::endl;
#endif
						// Add my own Mpack to send onwards in the next step
						Msum += Mpack;
					}
				}
				else
				{
					// Now this_follower has reached the last follower, which passes the final Msum to the first one (i.e. first_follower)
					if (node->rank == this_follower)
					{
#ifdef DEBUG
						std::cerr << " BB SEND node->rank= " << node->rank  << " MULTIDIM_SIZE(Msum)= "<< MULTIDIM_SIZE(Msum)
								<< " this_follower= " << this_follower << " first_follower= "<<first_follower << std::endl;
#endif
						node->relion_MPI_Send(MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Msum), MY_MPI_DOUBLE, first_follower, MPITAG_PACK, MPI_COMM_WORLD);
					}
					else if (node->rank == first_follower)
					{
						node->relion_MPI_Recv(MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Msum), MY_MPI_DOUBLE, this_follower, MPITAG_PACK, MPI_COMM_WORLD, status);
#ifdef DEBUG
						std::cerr << " BB RECV node->rank= " << node->rank  << " MULTIDIM_SIZE(Msum)= "<< MULTIDIM_SIZE(Msum)
								<< " this_follower= " << this_follower << " first_follower= "<<first_follower << std::endl;
#endif
					}
				}
			} // end for this_follower

			// Now loop through all followers again to pass around the Msum
			for (int this_follower = 1; this_follower < node->size; this_follower++ )
			{
				// Find out who is the next follower in this subset
				int other_follower = this_follower + nr_halfsets;

				// Do not send to the last follower, because it already had its Msum from the cycle above, therefore subtract nr_halfsets from node->size
				if (other_follower < node->size - nr_halfsets)
				{
					if (node->rank == this_follower)
					{
#ifdef DEBUG
						std::cerr << " CC SEND node->rank= " << node->rank << " MULTIDIM_SIZE(Msum)= "<< MULTIDIM_SIZE(Msum)
								<< " this_follower= " << this_follower << " other_follower= "<<other_follower << std::endl;
#endif
						node->relion_MPI_Send(MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Msum), MY_MPI_DOUBLE, other_follower, MPITAG_PACK, MPI_COMM_WORLD);
					}
					else if (node->rank == other_follower)
					{
						node->relion_MPI_Recv(MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Msum), MY_MPI_DOUBLE, this_follower, MPITAG_PACK, MPI_COMM_WORLD, status);
#ifdef DEBUG
						std::cerr << " CC RECV node->rank= " << node->rank << " MULTIDIM_SIZE(Msum)= "<< MULTIDIM_SIZE(Msum)
								<< " this_follower= " << this_follower << " other_follower= "<<other_follower << std::endl;
#endif
					}
				}
			} // end for this_follower


			// Finally all followers unpack Msum into their wsum_model
			if (!node->isLeader())
			{
				// Subtract 1 from piece because it was incremented already...
				wsum_model.unpack(Msum, piece - 1);
			}


		} // end for piece

		MPI_Barrier(MPI_COMM_WORLD);
#endif
	}

#ifdef TIMING
	timer.toc(TIMING_MPICOMBINENETW);
#endif
}

void MlOptimiserMpi::combineWeightedSumsTwoRandomHalvesViaFile()
{
	// Just sum the weighted halves from follower 1 and follower 2 and Bcast to everyone else
	if (!do_split_random_halves)
		REPORT_ERROR("MlOptimiserMpi::combineWeightedSumsTwoRandomHalvesViaFile BUG: you cannot combineWeightedSumsTwoRandomHalves if you have not split random halves");

	MultidimArray<RFLOAT> Mpack;
	FileName fn_pack = fn_out + ".tmp";

	// Everyone packs up his wsum_model (simultaneously)
	// The followers from 3 and onwards also need this in order to have the correct Mpack size to be able to read in the summed Mpack
	if (!node->isLeader())
		wsum_model.pack(Mpack);

	// Rank 2 writes it Mpack to file
	if (node->rank == 2)
	{
		Mpack.writeBinary(fn_pack);
		//std::cerr << "Rank "<< node->rank <<" has written: "<<fn_pack << " sum= "<<Mpack.sum()<< std::endl;
	}

	// Wait until rank2 is ready
	MPI_Barrier(MPI_COMM_WORLD);

	// Now rank1 reads the file of rank2 and adds it to its own Mpack and (over)write the sum to disc
	if (node->rank == 1)
	{
		Mpack.readBinaryAndSum(fn_pack);
		Mpack.writeBinary(fn_pack);
	}

	// Now all followers read the sum and unpack
	// Do this sequentially in order not to have very heavy disc I/O
	for (int this_follower = 2; this_follower < node->size; this_follower++)
	{
		if (node->rank == this_follower)
			Mpack.readBinary(fn_pack);
		if (!do_parallel_disc_io)
			MPI_Barrier(MPI_COMM_WORLD);
	}

	// in case we're doing do_parallel_disc_io
	MPI_Barrier(MPI_COMM_WORLD);

	// Remove temporary file
	if (node->rank == 1)
		remove(fn_pack.c_str());

	// Then everyone except the leader unpacks
	if (!node->isLeader())
		wsum_model.unpack(Mpack);
}

void MlOptimiserMpi::combineWeightedSumsTwoRandomHalves()
{
	// Just sum the weighted halves from follower 1 and follower 2 and Bcast to everyone else
	if (!do_split_random_halves)
		REPORT_ERROR("MlOptimiserMpi::combineWeightedSumsTwoRandomHalves BUG: you cannot combineWeightedSumsTwoRandomHalves if you have not split random halves");

	MultidimArray<RFLOAT> Mpack, Msum;
	MPI_Status status;

#ifdef USE_MPI_COLLECTIVE
	// The leader does not have a wsum_model!
	if (!node->isLeader())
	{
		if (node->rank == 1)
		{
			if (verb > 0) std::cout << " Combining two random halves ..."<< std::endl;
			wsum_model.pack(Mpack);
			Msum.resize(wsum_model.getPackSize());
			node->relion_MPI_Recv(MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Msum), MY_MPI_DOUBLE, 2, MPITAG_PACK, MPI_COMM_WORLD, status);
			Mpack += Msum;
			Msum.clear();
		}
		else if (node->rank == 2)
		{
			wsum_model.pack(Mpack);
			node->relion_MPI_Send(MULTIDIM_ARRAY(Mpack), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, 1, MPITAG_PACK, MPI_COMM_WORLD);
		}
		else
			Mpack.resize(wsum_model.getPackSize());

		// rank one sends Mpack to everyone else
		node->relion_MPI_Bcast(MULTIDIM_ARRAY(Mpack), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, 0, node->followerC);

		// Everyone unpacks the new Mpack
		wsum_model.unpack(Mpack);
	}
#else
	int piece = 0;
	int nr_pieces = 1;
	long int pack_size;
	while (piece < nr_pieces)
	{
		// All nodes except those who will reset nr_pieces will pass while next time
		nr_pieces = 0;

		if (node->rank == 2)
		{
			wsum_model.pack(Mpack, piece, nr_pieces, false); // do not clear the model!
			node->relion_MPI_Send(MULTIDIM_ARRAY(Mpack), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, 1, MPITAG_PACK, MPI_COMM_WORLD);
			Mpack.clear();
		}
		else if (node->rank == 1)
		{
			if (verb > 0) std::cout << " Combining two random halves ..."<< std::endl;
			wsum_model.pack(Mpack, piece, nr_pieces);
			Msum.initZeros(Mpack);
			node->relion_MPI_Recv(MULTIDIM_ARRAY(Msum), MULTIDIM_SIZE(Msum), MY_MPI_DOUBLE, 2, MPITAG_PACK, MPI_COMM_WORLD, status);
			Msum += Mpack;
			// Unpack the sum (subtract 1 from piece because it was incremented already...)
			wsum_model.unpack(Msum, piece - 1);
			Msum.clear();
			Mpack.clear();
		}
	}

	// Now follower 1 has the sum of the two halves
	MPI_Barrier(MPI_COMM_WORLD);

	// Bcast to everyone
	piece = 0;
	nr_pieces = 1;
	while (piece < nr_pieces)
	{

		// All nodes except those who will reset nr_pieces will pass while next time
		nr_pieces = 0;

		// The leader does not have a wsum_model!
		if (!node->isLeader())
		{
			// Let's have everyone repack their Mpack, so we know the size etc
			wsum_model.pack(Mpack, piece, nr_pieces);

			// rank one sends Mpack to everyone else
			if (node->rank == 1)
			{
				for (int other_follower = 2; other_follower < node->size; other_follower++)
					node->relion_MPI_Send(MULTIDIM_ARRAY(Mpack), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, other_follower, MPITAG_PACK, MPI_COMM_WORLD);
			}
			else
			{
				node->relion_MPI_Recv(MULTIDIM_ARRAY(Mpack), MULTIDIM_SIZE(Mpack), MY_MPI_DOUBLE, 1, MPITAG_PACK, MPI_COMM_WORLD, status);
			}

			// Everyone unpacks the new Mpack
			wsum_model.unpack(Mpack, piece - 1);
			Mpack.clear();
		}
	}
#endif
}

void MlOptimiserMpi::symmetriseReconstructions()
{
	if (node->isLeader())
		return;

	// Pre-parse any per-class/body symmetry files serially before any OpenMP region
	if (!fn_multi_sym.empty())
	{
		for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
		{
			if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
				continue;
			for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
			{
				int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;
				if (mymodel.pdf_class[iclass] <= 0.)
					continue;
				bool need_sym = do_grad;
				if (!need_sym)
				{
					if (do_split_random_halves)
					{
						int reconstruct_rank1 = 2 * (ith_recons % ((node->size - 1) / 2)) + 1;
						int reconstruct_rank2 = 2 * (ith_recons % ((node->size - 1) / 2)) + 2;
						need_sym = (node->rank == 1 || node->rank == 2 ||
						            node->rank == reconstruct_rank1 || node->rank == reconstruct_rank2);
					}
					else
					{
						int reconstruct_rank = ith_recons % (node->size - 1) + 1;
						need_sym = (node->rank == reconstruct_rank);
						if (do_keep_debug_reconstruct_files && node->rank == 1)
							need_sym = true;
#ifdef DEBUG_RECONSTRUCTION
						if (node->rank == 1)
							need_sym = true;
#endif
					}
				}
				if (need_sym && (int)fn_multi_sym.size() > ith_recons)
				{
					wsum_model.BPref[ith_recons].SL.read_sym_file(fn_multi_sym[ith_recons]);
					std::cerr << " Applying point symmetry " << fn_multi_sym[ith_recons] << " to body/class " << ith_recons << std::endl;
					if (grad_pseudo_halfsets)
						wsum_model.BPref[iclass + mymodel.nr_classes].SL.read_sym_file(fn_multi_sym[ith_recons]);
				}
			}
		}
	}

	if (canParalleliseClasses2D() && nr_threads > 1)
	{
		std::vector<int> owned_sym_classes;
		owned_sym_classes.reserve(mymodel.nr_classes);
		for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
		{
			if (mymodel.pdf_class[iclass] <= 0.)
				continue;
			bool need_sym = do_grad;
			if (!need_sym)
			{
				int reconstruct_rank = iclass % (node->size - 1) + 1;
				need_sym = (node->rank == reconstruct_rank);
				if (do_keep_debug_reconstruct_files && node->rank == 1)
					need_sym = true;
#ifdef DEBUG_RECONSTRUCTION
				if (node->rank == 1)
					need_sym = true;
#endif
			}
			if (need_sym)
				owned_sym_classes.push_back(iclass);
		}
		if (!owned_sym_classes.empty())
		{
			std::exception_ptr eptr = nullptr;
			const int n_omp = std::min<int>(nr_threads, (int)owned_sym_classes.size());
			#pragma omp parallel for schedule(dynamic, 1) num_threads(n_omp)
			for (size_t idx = 0; idx < owned_sym_classes.size(); idx++)
			{
				if (eptr)
					continue;
				const int iclass = owned_sym_classes[idx];
				try
				{
					wsum_model.BPref[iclass].enforceHermitianSymmetry(1);
					wsum_model.BPref[iclass].applyHelicalSymmetry(
						mymodel.helical_nr_asu,
						mymodel.helical_twist[iclass],
						mymodel.helical_rise[iclass] / mymodel.pixel_size, 1);
					wsum_model.BPref[iclass].applyPointGroupSymmetry(1);

					if (grad_pseudo_halfsets)
					{
						int iclass_half = iclass + mymodel.nr_classes;
						wsum_model.BPref[iclass_half].enforceHermitianSymmetry(1);
						wsum_model.BPref[iclass_half].applyHelicalSymmetry(
							mymodel.helical_nr_asu,
							mymodel.helical_twist[iclass],
							mymodel.helical_rise[iclass] / mymodel.pixel_size, 1);
						wsum_model.BPref[iclass_half].applyPointGroupSymmetry(1);
					}
				}
				catch (...)
				{
					#pragma omp critical(MlOptMpi_sym_exc)
					{
						if (!eptr)
							eptr = std::current_exception();
					}
				}
			}
			if (eptr)
				std::rethrow_exception(eptr);
		}
		return;
	}

	// CPU-SA4: Class-parallel 3D C1 symmetriseReconstructions on CPU
	if (!canParalleliseClasses2D() && cpu_sa::par3dMode() > 0 && !do_gpu &&
	    mymodel.ref_dim == 3 && mymodel.nr_classes > 1 && mymodel.nr_bodies == 1 &&
	    !do_helical_refine && nr_threads > 1)
	{
		bool all_c1 = true;
		std::vector<int> owned_sym_classes;
		owned_sym_classes.reserve(mymodel.nr_classes);
		for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
		{
			if (mymodel.pdf_class[iclass] <= 0.)
				continue;
			bool need_sym = do_grad;
			if (!need_sym)
			{
				if (do_split_random_halves)
				{
					int reconstruct_rank1 = 2 * (iclass % ((node->size - 1) / 2)) + 1;
					int reconstruct_rank2 = 2 * (iclass % ((node->size - 1) / 2)) + 2;
					need_sym = (node->rank == 1 || node->rank == 2 ||
					            node->rank == reconstruct_rank1 || node->rank == reconstruct_rank2);
				}
				else
				{
					int reconstruct_rank = iclass % (node->size - 1) + 1;
					need_sym = (node->rank == reconstruct_rank);
					if (do_keep_debug_reconstruct_files && node->rank == 1)
						need_sym = true;
#ifdef DEBUG_RECONSTRUCTION
					if (node->rank == 1)
						need_sym = true;
#endif
				}
			}
			if (!need_sym)
				continue;
			if (wsum_model.BPref[iclass].SL.SymsNo() != 0 ||
			    (grad_pseudo_halfsets && wsum_model.BPref[iclass + mymodel.nr_classes].SL.SymsNo() != 0))
			{
				all_c1 = false;
				break;
			}
			owned_sym_classes.push_back(iclass);
		}
		if (all_c1 && owned_sym_classes.size() > 1)
		{
			std::exception_ptr eptr = nullptr;
			const int n_omp = std::min<int>(nr_threads, (int)owned_sym_classes.size());
			#pragma omp parallel for schedule(dynamic, 1) num_threads(n_omp)
			for (size_t idx = 0; idx < owned_sym_classes.size(); idx++)
			{
				if (eptr)
					continue;
				const int iclass = owned_sym_classes[idx];
				try
				{
					wsum_model.BPref[iclass].enforceHermitianSymmetry(1);
					if (grad_pseudo_halfsets)
						wsum_model.BPref[iclass + mymodel.nr_classes].enforceHermitianSymmetry(1);
				}
				catch (...)
				{
					#pragma omp critical(MlOptMpi_sym3d_exc)
					{
						if (!eptr)
							eptr = std::current_exception();
					}
				}
			}
			if (eptr)
				std::rethrow_exception(eptr);
			return;
		}
	}

	const bool use_gpu_sym = (do_gpu && !gpuDevices.empty());
	for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
	{
		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
		{
			int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;
			if (mymodel.pdf_class[iclass] <= 0.)
				continue;

			// Determine if this rank will actually read wsum_model.BPref[ith_recons]
			bool need_sym = do_grad;
			if (!need_sym)
			{
				if (do_split_random_halves)
				{
					int reconstruct_rank1 = 2 * (ith_recons % ((node->size - 1) / 2)) + 1;
					int reconstruct_rank2 = 2 * (ith_recons % ((node->size - 1) / 2)) + 2;
					need_sym = (node->rank == 1 || node->rank == 2 ||
					            node->rank == reconstruct_rank1 || node->rank == reconstruct_rank2);
				}
				else
				{
					int reconstruct_rank = ith_recons % (node->size - 1) + 1;
					need_sym = (node->rank == reconstruct_rank);
					if (do_keep_debug_reconstruct_files && node->rank == 1)
						need_sym = true;
#ifdef DEBUG_RECONSTRUCTION
					if (node->rank == 1)
						need_sym = true;
#endif
				}
			}
			if (!need_sym)
				continue;

			const int sym_dev = use_gpu_sym ? gpuDevices[(size_t)ith_recons % gpuDevices.size()] : 0;
			wsum_model.BPref[ith_recons].enforceHermitianSymmetry(nr_threads);
			if (mymodel.nr_bodies == 1)
				wsum_model.BPref[ith_recons].applyHelicalSymmetry(
					mymodel.helical_nr_asu,
					mymodel.helical_twist[ith_recons],
					mymodel.helical_rise[ith_recons] / mymodel.pixel_size, nr_threads);
			wsum_model.BPref[ith_recons].applyPointGroupSymmetry(nr_threads, use_gpu_sym, sym_dev, requested_free_gpu_memory);

			if (grad_pseudo_halfsets)
			{
				int iclass_half = iclass + mymodel.nr_classes;
				wsum_model.BPref[iclass_half].enforceHermitianSymmetry(nr_threads);
				if (mymodel.nr_bodies == 1)
					wsum_model.BPref[iclass_half].applyHelicalSymmetry(
						mymodel.helical_nr_asu,
						mymodel.helical_twist[ith_recons],
						mymodel.helical_rise[ith_recons] / mymodel.pixel_size, nr_threads);
				wsum_model.BPref[iclass_half].applyPointGroupSymmetry(nr_threads, use_gpu_sym, sym_dev, requested_free_gpu_memory);
			}
		}
	}
}

void MlOptimiserMpi::maximization()
{
#ifdef DEBUG
	std::cerr << "MlOptimiserMpi::maximization: Entering " << std::endl;
#endif

#ifdef TIMING
	timer.tic(TIMING_RECONS);
#endif

	// For multi-body refinement: check if all bodies are fixed. If so, just return
	if (mymodel.nr_bodies > 1)
	{
		int all_fixed = 1;
		for (int ibody=0; ibody < mymodel.nr_bodies; ibody++)
			all_fixed *= mymodel.keep_fixed_bodies[ibody];
		if (all_fixed > 0)
		{
			if (!node->isLeader())
			{
				for (size_t iclass = 0; iclass < mymodel.PPref.size(); iclass++)
					mymodel.PPref[iclass].data.clear();
				if (bpref_needs_overwrite)
				{
					for (size_t iclass = 0; iclass < wsum_model.BPref.size(); iclass++)
					{
						wsum_model.BPref[iclass].data.initZeros();
						wsum_model.BPref[iclass].weight.initZeros();
					}
					bpref_needs_overwrite = false;
				}
			}
			return;
		}
	}

	if (verb > 0)
	{
        if (!do_grad && do_blush && skip_spectral_trailing)
            std::cout << " Maximization (using Blush regularization without spectral trailing)..." << std::endl;
        else if (!do_grad && do_blush)
            std::cout << " Maximization (with Blush regularization)..." << std::endl;
        else
            std::cout << " Maximization..." << std::endl;
		init_progress_bar(mymodel.nr_classes);
	}

	RFLOAT helical_twist_half1, helical_rise_half1, helical_twist_half2, helical_rise_half2;
	helical_twist_half1 = helical_twist_half2 = helical_twist_initial;
	helical_rise_half1 = helical_rise_half2 = helical_rise_initial;

	if (do_grad)
	{
		if (do_split_random_halves)
			maximizationGradientParametersRandomHalves();
		else
		{
			maximizationSyncGradientParameters();
			maximizationGradientParameters();
		}
	}

    // When doing ctf_premultiplied, correct the tau2 estimates for the average CTF^2
    // When doing ctf_premultiplied, correct the tau2 estimates for the average CTF^2
    MultidimArray<RFLOAT> avgctf2;
    bool do_correct_tau2_by_avgctf2 = setAverageCTF2(avgctf2);

	// First reconstruct all classes in parallel
	if (canParalleliseClasses2D() && nr_threads > 1)
	{
		RCTIC(timer, RCT_1);
		std::vector<int> owned_classes;
		owned_classes.reserve(mymodel.nr_classes);
		for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
		{
			if (wsum_model.pdf_class[iclass] > 0.)
			{
				int reconstruct_rank1 = iclass % (node->size - 1) + 1;
				if (node->rank == reconstruct_rank1)
					owned_classes.push_back(iclass);
			}
			else if (!do_grad)
			{
				mymodel.Iref[iclass].initZeros();
			}
		}

		if (!owned_classes.empty())
		{
			ScopedFftwPlanThreads fftw_guard(1);
			std::exception_ptr eptr = nullptr;
			const int n_omp = std::min<int>(nr_threads, (int)owned_classes.size());

			#pragma omp parallel num_threads(n_omp)
			{
				FourierTransformer ltransformer;
				#pragma omp for schedule(dynamic, 1)
				for (size_t idx = 0; idx < owned_classes.size(); idx++)
				{
					if (eptr)
						continue;
					const int iclass = owned_classes[idx];
					try
					{
						if ((wsum_model.BPref[iclass].weight).sum() > XMIPP_EQUAL_ACCURACY)
						{
							(wsum_model.BPref[iclass]).updateSSNRarrays(mymodel.tau2_fudge_factor,
									mymodel.tau2_class[iclass],
									mymodel.sigma2_class[iclass],
									mymodel.data_vs_prior_class[iclass],
									mymodel.fourier_coverage_class[iclass],
									mymodel.fsc_halves_class[0],
									avgctf2,
									false,
									(do_join_random_halves || do_always_join_random_halves),
									do_correct_tau2_by_avgctf2);

							if (do_grad)
							{
								(wsum_model.BPref[iclass]).reconstructGrad(
										mymodel.Iref[iclass],
										mymodel.fsc_halves_class[iclass],
										grad_current_stepsize,
										mymodel.tau2_fudge_factor,
										mymodel.getPixelFromResolution(1./grad_min_resol),
										false,
										false,
										1,
										false,
										0,
										0,
										&ltransformer);
							}
							else
							{
								(wsum_model.BPref[iclass]).reconstruct(
										mymodel.Iref[iclass],
										gradient_refine ? 0 : gridding_nr_iter,
										do_map,
										mymodel.tau2_class[iclass],
										mymodel.tau2_fudge_factor,
										wsum_model.pdf_class[iclass],
										minres_map,
										false,
										0,
										false,
										0,
										0,
										&ltransformer);
							}
						}
					}
					catch (...)
					{
						#pragma omp critical(MlOptMpi_max2d_exc)
						{
							if (!eptr)
								eptr = std::current_exception();
						}
					}
				}
			}
			if (eptr)
				std::rethrow_exception(eptr);
		}
		RCTOC(timer, RCT_1);
	}
	else if (getBlushMpiParallelMode() >= 1 &&
	         !do_split_random_halves &&
	         !do_sequential_halves_recons &&
	         !do_grad && do_blush && !do_external_reconstruct &&
	         BlushDaemonClient::instance().isActive() &&
	         mymodel.nr_bodies == 1 && mymodel.nr_classes > 1 &&
	         !do_helical_refine && fn_local_symmetry_masks.empty() &&
	         node->size > 1)
	{
		// Wave 5B: Parallelize each follower's owned Class3D Blush classes via OpenMP so the
		// shared multi-GPU Blush daemon stays saturated even under uneven class work or -np 2.
		// Preserves exact iclass % (node->size - 1) + 1 ownership and MPI broadcast order.
		RCTIC(timer, RCT_1);
		std::vector<int> owned_classes;
		owned_classes.reserve(mymodel.nr_classes);
		for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
		{
			if (wsum_model.pdf_class[iclass] > 0.)
			{
				const int reconstruct_rank1 = iclass % (node->size - 1) + 1;
				if (node->rank == reconstruct_rank1 &&
				    (wsum_model.BPref[iclass].weight).sum() > XMIPP_EQUAL_ACCURACY)
				{
					owned_classes.push_back(iclass);
				}
			}
			else
			{
				mymodel.Iref[iclass].initZeros();
			}
		}

		if (!node->isLeader() && !owned_classes.empty())
		{
			const int blush_mode = getBlushMpiParallelMode();
			const int daemon_workers = BlushDaemonClient::instance().isActive()
					? std::max(1, BlushDaemonClient::instance().numWorkers())
					: 1;
			// Scale concurrent Blush submissions to actual daemon GPU workers (honoring --j 1
			// and scaling up to 8+ GPUs on multi-GPU nodes without oversubscribing 1-GPU hosts).
			const int n_blush_thr = std::min<int>(
					(int)owned_classes.size(),
					std::max<int>(1, std::min<int>(nr_threads, daemon_workers)));
			std::atomic<bool> has_err(false);
			std::exception_ptr eptr = nullptr;
			#pragma omp parallel for schedule(dynamic, 1) num_threads(n_blush_thr) if(n_blush_thr > 1)
			for (size_t ci = 0; ci < owned_classes.size(); ci++)
			{
				if (has_err.load(std::memory_order_acquire))
					continue;
				const int iclass = owned_classes[ci];
				try
				{
					(wsum_model.BPref[iclass]).updateSSNRarrays(
							mymodel.tau2_fudge_factor,
							mymodel.tau2_class[iclass],
							mymodel.sigma2_class[iclass],
							mymodel.data_vs_prior_class[iclass],
							mymodel.fourier_coverage_class[iclass],
							mymodel.fsc_halves_class[0],
							avgctf2,
							false,
							(do_join_random_halves || do_always_join_random_halves),
							do_correct_tau2_by_avgctf2);

					FileName fn_ext_root;
					if (iter > -1) fn_ext_root.compose(fn_out+"_it", iter, "", 3);
					else fn_ext_root = fn_out;
					fn_ext_root.compose(fn_ext_root+"_class", iclass+1, "", 3);
					(wsum_model.BPref[iclass]).externalReconstruct(
							mymodel.Iref[iclass],
							fn_ext_root,
							mymodel.fsc_halves_class[iclass],
							mymodel.tau2_class[iclass],
							mymodel.sigma2_class[iclass],
							mymodel.data_vs_prior_class[iclass],
							mymodel.pixel_size,
							particle_diameter,
							(do_join_random_halves || do_always_join_random_halves),
							do_blush,
							blush_args,
							mymodel.tau2_fudge_factor,
							(node->rank == 1 && ci == 0) ? 1 : 0,
							std::string(""));

					if (do_focused_center_pivot && focusedComIsNonZero())
					{
						mymodel.Iref[iclass].setXmippOrigin();
						selfTranslate(mymodel.Iref[iclass], focused_com, DONT_WRAP);
					}
				}
				catch (...)
				{
					#pragma omp critical(MlOptMpi_blush_exc)
					{
						if (!eptr)
							eptr = std::current_exception();
						has_err.store(true, std::memory_order_release);
					}
				}
			}
			if (eptr)
				std::rethrow_exception(eptr);

			if (blush_mode == 2 && node->rank == 1)
			{
				static bool blush_mpi_checked = false;
				if (!blush_mpi_checked)
				{
					blush_mpi_checked = true;
					const int iclass = owned_classes[0];
					MultidimArray<RFLOAT> ref_vol;
					MultidimArray<RFLOAT> ref_fsc = mymodel.fsc_halves_class[iclass];
					MultidimArray<RFLOAT> ref_tau2 = mymodel.tau2_class[iclass];
					MultidimArray<RFLOAT> ref_sig2 = mymodel.sigma2_class[iclass];
					MultidimArray<RFLOAT> ref_dvp = mymodel.data_vs_prior_class[iclass];
					FileName fn_chk_root;
					if (iter > -1) fn_chk_root.compose(fn_out+"_it", iter, "", 3);
					else fn_chk_root = fn_out;
					fn_chk_root.compose(fn_chk_root+"_class", iclass+1, "", 3);
					fn_chk_root += "_chk";
					struct BlushChkCleanupGuard {
						std::string pfx;
						~BlushChkCleanupGuard() {
							std::remove((pfx + ".log").c_str());
							std::remove((pfx + ".star").c_str());
							std::remove((pfx + "_out.star").c_str());
							std::remove((pfx + ".mrc").c_str());
							std::remove((pfx + "_data_real.mrc").c_str());
							std::remove((pfx + "_data_imag.mrc").c_str());
							std::remove((pfx + "_weight.mrc").c_str());
						}
					} chk_cleanup{std::string(fn_chk_root) + "_external_reconstruct"};
					(wsum_model.BPref[iclass]).externalReconstruct(
							ref_vol,
							fn_chk_root,
							ref_fsc,
							ref_tau2,
							ref_sig2,
							ref_dvp,
							mymodel.pixel_size,
							particle_diameter,
							(do_join_random_halves || do_always_join_random_halves),
							do_blush,
							blush_args,
							mymodel.tau2_fudge_factor,
							0,
							std::string(""));
					if (do_focused_center_pivot && focusedComIsNonZero())
					{
						ref_vol.setXmippOrigin();
						selfTranslate(ref_vol, focused_com, DONT_WRAP);
					}
					const size_t nv = (size_t)MULTIDIM_SIZE(mymodel.Iref[iclass]);
					if ((size_t)MULTIDIM_SIZE(ref_vol) != nv || nv == 0)
						REPORT_ERROR("RELION_BLUSH_MPI_PARALLEL=2 self-check FAILED: output volume size mismatch");
					const RFLOAT *p_par = MULTIDIM_ARRAY(mymodel.Iref[iclass]);
					const RFLOAT *p_ref = MULTIDIM_ARRAY(ref_vol);
					double sum_p = 0.0, sum_r = 0.0;
					for (size_t i = 0; i < nv; i++)
					{
						if (!std::isfinite(p_par[i]) || !std::isfinite(p_ref[i]))
							REPORT_ERROR("RELION_BLUSH_MPI_PARALLEL=2 self-check FAILED: non-finite voxel");
						sum_p += p_par[i];
						sum_r += p_ref[i];
					}
					const double mp = sum_p / (double)nv, mr = sum_r / (double)nv;
					double num = 0.0, dp2 = 0.0, dr2 = 0.0, diff2 = 0.0, ref2 = 0.0;
					for (size_t i = 0; i < nv; i++)
					{
						const double vp = p_par[i], vr = p_ref[i];
						const double cp = vp - mp, cr = vr - mr;
						num += cp * cr; dp2 += cp * cp; dr2 += cr * cr;
						const double d = vp - vr;
						diff2 += d * d; ref2 += vr * vr;
					}
					const double pearson = (dp2 > 0.0 && dr2 > 0.0) ? (num / std::sqrt(dp2 * dr2)) : ((diff2 == 0.0) ? 1.0 : 0.0);
					const double rms_rel = std::sqrt(diff2 / std::max(1e-30, ref2));
					if (!std::isfinite(pearson) || pearson < 0.99999 || rms_rel > 1e-4)
					{
						REPORT_ERROR("RELION_BLUSH_MPI_PARALLEL=2 self-check FAILED: pearson_r="
								+ std::to_string(pearson) + " rms_rel=" + std::to_string(rms_rel));
					}
					std::cout << " [RELION_BLUSH_MPI_PARALLEL=2] PASS (rank=1, class=" << (iclass + 1)
					          << ", owned=" << owned_classes.size() << ", thr=" << n_blush_thr
					          << ", pearson_r=" << pearson << ", rms_rel=" << rms_rel << ")" << std::endl;
				}
			}
		}
		RCTOC(timer, RCT_1);
	}
	else if (multibodyMstepPipeMode() >= 1 &&
	         mymodel.nr_bodies > 1 && mymodel.nr_classes == 1 &&
	         !do_sequential_halves_recons &&
	         !do_grad && !do_external_reconstruct && !do_blush &&
	         fn_local_symmetry_masks.empty() &&
	         !(do_helical_refine && !ignore_helical_symmetry) &&
	         wsum_model.pdf_class[0] > 0. &&
	         node->size > 1)
	{
		// SPA-4: Overlapped Multi-Body maximization() pipeline across bodies owned by this rank.
		// Overlaps CPU post-processing (selfTranslate) of body b-1 and CPU pre-processing (updateSSNRarrays)
		// of body b+1 with GPU BackProjector::reconstruct of body b, and on converged iterations overlaps
		// temp file reads of b+1 and i49w async _unfil.mrc writing of b-1 with GPU unregularized reconstruction
		// of b. Strictly joins all worker threads and flushes i49w before returning / MPI_Barrier / unwind.
		RCTIC(timer, RCT_1);
		const int mstep_pipe = multibodyMstepPipeMode();
		std::vector<int> owned_bodies;
		owned_bodies.reserve((size_t)mymodel.nr_bodies);
		int my_ihalf = 0;
		for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
		{
			if (mymodel.keep_fixed_bodies[ibody] > 0)
				continue;
			const int reconstruct_rank1 = do_split_random_halves
				? (2 * (ibody % ((node->size - 1) / 2)) + 1)
				: (ibody % (node->size - 1) + 1);
			const int reconstruct_rank2 = do_split_random_halves
				? (2 * (ibody % ((node->size - 1) / 2)) + 2)
				: -1;
			if (node->rank == reconstruct_rank1)
			{
				owned_bodies.push_back(ibody);
				my_ihalf = 1;
			}
			else if (do_split_random_halves && node->rank == reconstruct_rank2)
			{
				owned_bodies.push_back(ibody);
				my_ihalf = 2;
			}
		}

		if (!owned_bodies.empty())
		{
			const size_t n_owned = owned_bodies.size();
			const bool use_gpu_recon = (do_gpu && !gpuDevices.empty());
			const int recon_dev = use_gpu_recon
				? ((node->rank > 0) ? gpuDevices[(size_t)(node->rank - 1) % gpuDevices.size()] : gpuDevices[0])
				: 0;
			const bool is_whole = (do_join_random_halves || do_always_join_random_halves);
			const bool do_focus = (do_focused_center_pivot && focusedComIsNonZero());

			std::vector<bool> do_reg_recon(n_owned, false);
			for (size_t k = 0; k < n_owned; k++)
			{
				const int b = owned_bodies[k];
				if (my_ihalf == 1)
					do_reg_recon[k] = ((wsum_model.BPref[b].weight).sum() > XMIPP_EQUAL_ACCURACY);
				else
					do_reg_recon[k] = !do_join_random_halves;
			}

			// RELION_MULTIBODY_MSTEP_PIPE=2: snapshot one owned body before in-place BPref::reconstruct()
			// so we can cross-check pipelined output against exact synchronous stock execution.
			int chk_k = -1;
			std::unique_ptr<BackProjector> bp_ref;
			MultidimArray<RFLOAT> tau2_ref, sig2_ref, dvp_ref, fc_ref;
			if (mstep_pipe == 2)
			{
				if (n_owned >= 2 && do_reg_recon[1])
					chk_k = 1;
				else
				{
					for (size_t k = 0; k < n_owned; k++)
					{
						if (do_reg_recon[k])
						{
							chk_k = (int)k;
							break;
						}
					}
				}
				if (chk_k >= 0)
				{
					const int b_chk = owned_bodies[(size_t)chk_k];
					bp_ref.reset(new BackProjector(wsum_model.BPref[b_chk]));
					tau2_ref = mymodel.tau2_class[b_chk];
					sig2_ref = mymodel.sigma2_class[b_chk];
					dvp_ref  = mymodel.data_vs_prior_class[b_chk];
					fc_ref   = mymodel.fourier_coverage_class[b_chk];
				}
			}

			auto runUpdateSSNR = [&](int b)
			{
				(wsum_model.BPref[b]).updateSSNRarrays(
					mymodel.tau2_fudge_factor,
					mymodel.tau2_class[b],
					mymodel.sigma2_class[b],
					mymodel.data_vs_prior_class[b],
					mymodel.fourier_coverage_class[b],
					mymodel.fsc_halves_class[b],
					avgctf2,
					do_split_random_halves,
					is_whole,
					do_correct_tau2_by_avgctf2);
			};

			auto runPostTranslate = [&](size_t k)
			{
				const int b = owned_bodies[k];
				if (my_ihalf == 1)
				{
					if (do_reg_recon[k] && do_focus)
					{
						mymodel.Iref[b].setXmippOrigin();
						selfTranslate(mymodel.Iref[b], focused_com, DONT_WRAP);
					}
					selfTranslate(mymodel.Iref[b], mymodel.com_bodies[b], DONT_WRAP);
				}
				else if (!do_join_random_halves)
				{
					if (do_focus)
					{
						mymodel.Iref[b].setXmippOrigin();
						selfTranslate(mymodel.Iref[b], focused_com, DONT_WRAP);
					}
					selfTranslate(mymodel.Iref[b], mymodel.com_bodies[b], DONT_WRAP);
				}
			};

			// Stage A: Regularized MAP reconstruction pipelined with CPU SSNR (next) + selfTranslate (prev)
			if (do_reg_recon[0])
				runUpdateSSNR(owned_bodies[0]);

			const bool overlap_cpu_gpu = (use_gpu_recon || mstep_pipe == 2);
			for (size_t k = 0; k < n_owned; k++)
			{
				const int b_cur = owned_bodies[k];
				const bool has_prev = (k > 0);
				const bool has_next_ssnr = (k + 1 < n_owned && do_reg_recon[k + 1]);
				std::thread cpu_th;
				std::exception_ptr cpu_exc = nullptr;
				struct ScopedThreadJoiner
				{
					std::thread &th;
					~ScopedThreadJoiner() { if (th.joinable()) th.join(); }
				} join_guard{cpu_th};

				if (overlap_cpu_gpu && do_reg_recon[k] && (has_prev || has_next_ssnr))
				{
					const size_t k_prev = k - 1;
					const int b_next = has_next_ssnr ? owned_bodies[k + 1] : -1;
					cpu_th = std::thread([&, has_prev, k_prev, has_next_ssnr, b_next]() {
						try
						{
							if (has_prev)
								runPostTranslate(k_prev);
							if (has_next_ssnr)
								runUpdateSSNR(b_next);
						}
						catch (...)
						{
							cpu_exc = std::current_exception();
						}
					});
				}
				else
				{
					if (has_prev)
						runPostTranslate(k - 1);
					if (has_next_ssnr)
						runUpdateSSNR(owned_bodies[k + 1]);
				}

				if (do_reg_recon[k])
				{
					(wsum_model.BPref[b_cur]).reconstruct(
						mymodel.Iref[b_cur],
						gradient_refine ? 0 : gridding_nr_iter,
						do_map,
						mymodel.tau2_class[b_cur],
						mymodel.tau2_fudge_factor,
						wsum_model.pdf_class[0],
						minres_map,
						false,
						0,
						use_gpu_recon,
						recon_dev,
						requested_free_gpu_memory);
				}

				if (cpu_th.joinable())
					cpu_th.join();
				if (cpu_exc)
					std::rethrow_exception(cpu_exc);
			}
			// Final body post-translation
			runPostTranslate(n_owned - 1);

			// Live =2 self-check for regularized Multi-Body maximization pipeline
			if (mstep_pipe == 2)
			{
				for (size_t k = 0; k < n_owned; k++)
				{
					if (!do_reg_recon[k]) continue;
					const int b = owned_bodies[k];
					const long int nv = (long int)MULTIDIM_SIZE(mymodel.Iref[b]);
					const RFLOAT *vp = MULTIDIM_ARRAY(mymodel.Iref[b]);
					for (long int n = 0; n < nv; n++)
					{
						if (!std::isfinite((double)vp[n]))
							REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: non-finite voxel in Iref body " + integerToString(b + 1));
					}
				}
				if (chk_k >= 0 && bp_ref)
				{
					const int b_chk = owned_bodies[(size_t)chk_k];
					bp_ref->updateSSNRarrays(
						mymodel.tau2_fudge_factor,
						tau2_ref, sig2_ref, dvp_ref, fc_ref,
						mymodel.fsc_halves_class[b_chk],
						avgctf2,
						do_split_random_halves,
						is_whole,
						do_correct_tau2_by_avgctf2);
					MultidimArray<RFLOAT> iref_ref;
					bp_ref->reconstruct(
						iref_ref,
						gradient_refine ? 0 : gridding_nr_iter,
						do_map,
						tau2_ref,
						mymodel.tau2_fudge_factor,
						wsum_model.pdf_class[0],
						minres_map,
						false,
						0,
						use_gpu_recon,
						recon_dev,
						requested_free_gpu_memory);
					if (do_focus)
					{
						iref_ref.setXmippOrigin();
						selfTranslate(iref_ref, focused_com, DONT_WRAP);
					}
					selfTranslate(iref_ref, mymodel.com_bodies[b_chk], DONT_WRAP);

					const long int nv = (long int)MULTIDIM_SIZE(mymodel.Iref[b_chk]);
					if ((long int)MULTIDIM_SIZE(iref_ref) != nv || nv == 0)
						REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: Iref shape mismatch on body " + integerToString(b_chk + 1));
					const RFLOAT *p_pipe = MULTIDIM_ARRAY(mymodel.Iref[b_chk]);
					const RFLOAT *p_sync = MULTIDIM_ARRAY(iref_ref);
					double max_abs_diff = 0.0, max_abs_ref = 0.0, diff2 = 0.0, ref2 = 0.0;
					for (long int n = 0; n < nv; n++)
					{
						const double vp = (double)p_pipe[n];
						const double vs = (double)p_sync[n];
						if (!std::isfinite(vp) || !std::isfinite(vs))
							REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: non-finite voxel in maximization check on body " + integerToString(b_chk + 1));
						const double d = std::fabs(vp - vs);
						if (d > max_abs_diff) max_abs_diff = d;
						if (std::fabs(vs) > max_abs_ref) max_abs_ref = std::fabs(vs);
						diff2 += d * d;
						ref2 += vs * vs;
					}
					const double l2_rel = std::sqrt(diff2) / std::max(1e-30, std::sqrt(ref2));
					const double linf_rel = max_abs_diff / std::max(1e-30, max_abs_ref);
					const double map_rel_err = std::max(l2_rel, linf_rel);

					auto vecRelErr = [&](const MultidimArray<RFLOAT> &a, const MultidimArray<RFLOAT> &b) -> double {
						if (!a.sameShape(b))
							REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: SSNR array shape mismatch");
						double md = 0.0, mr = 0.0;
						const long int ns = (long int)MULTIDIM_SIZE(a);
						for (long int i = 0; i < ns; i++)
						{
							const double va = (double)DIRECT_MULTIDIM_ELEM(a, i);
							const double vb = (double)DIRECT_MULTIDIM_ELEM(b, i);
							if (!std::isfinite(va) || !std::isfinite(vb))
								REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: non-finite SSNR entry");
							md = std::max(md, std::fabs(va - vb));
							mr = std::max(mr, std::fabs(vb));
						}
						return (mr > 0.0) ? (md / mr) : md;
					};
					double ssnr_rel_err = 0.0;
					ssnr_rel_err = std::max(ssnr_rel_err, vecRelErr(mymodel.tau2_class[b_chk], tau2_ref));
					ssnr_rel_err = std::max(ssnr_rel_err, vecRelErr(mymodel.sigma2_class[b_chk], sig2_ref));
					ssnr_rel_err = std::max(ssnr_rel_err, vecRelErr(mymodel.data_vs_prior_class[b_chk], dvp_ref));
					ssnr_rel_err = std::max(ssnr_rel_err, vecRelErr(mymodel.fourier_coverage_class[b_chk], fc_ref));

					if (!std::isfinite(map_rel_err) || map_rel_err > 1e-6 || !std::isfinite(ssnr_rel_err) || ssnr_rel_err > 1e-6)
					{
						REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: maximization body "
						             + integerToString(b_chk + 1) + " map_rel_err=" + std::to_string(map_rel_err)
						             + " ssnr_rel_err=" + std::to_string(ssnr_rel_err));
					}
					std::cout << " [RELION_MULTIBODY_MSTEP_PIPE=2] MAXIMIZATION PASS (rank=" << node->rank
					          << ", iter=" << iter << ", body=" << (b_chk + 1)
					          << ", map_rel_err=" << map_rel_err << ", ssnr_rel_err=" << ssnr_rel_err << ")" << std::endl;
				}
			}

			// Stage B (converged final iteration): overlap temp file reads (b+1) + selfTranslate & i49w async
			// _unfil.mrc writing (b-1) with GPU unregularized reconstruction (b), strictly flushing i49w before return!
			if (do_auto_refine && has_converged)
			{
				const bool use_async_unfil_write = i49w::enabled() && (i49w::async3dMode() > 0);
				struct ScopedI49FlushGuard
				{
					bool active;
					~ScopedI49FlushGuard()
					{
						if (active)
						{
							try { i49w::flush(); } catch (...) {}
						}
					}
				} i49_flush_guard{use_async_unfil_write};

				auto buildUnregOutRoot = [&](int b, int ihalf) -> FileName {
#ifdef DEBUG_RECONSTRUCTION
					FileName fn_out_root = fn_out + "_it" + integerToString(iter, 3) + "_half" + integerToString(node->rank);
#else
					FileName fn_out_root = fn_out + "_half" + integerToString(ihalf);
#endif
					fn_out_root.compose(fn_out_root + "_body", b + 1, "", 3);
					return fn_out_root;
				};

				auto loadTempBodyArrays = [&](int b, int ihalf)
				{
					FileName fn_out_root = buildUnregOutRoot(b, ihalf);
					FileName fn_temp_root = fn_out_root;
					if (ihalf == 1 && b < (int)temp_recon_root_half1.size() && !temp_recon_root_half1[b].empty())
						fn_temp_root = temp_recon_root_half1[b];
					else if (ihalf == 2 && b < (int)temp_recon_root_half2.size() && !temp_recon_root_half2[b].empty())
						fn_temp_root = temp_recon_root_half2[b];

					struct TempCleanupGuard
					{
						FileName root;
						bool active;
						~TempCleanupGuard()
						{
							if (active)
							{
								remove((root + "_data_real.mrc").c_str());
								remove((root + "_data_imag.mrc").c_str());
								remove((root + "_weight.mrc").c_str());
							}
						}
					};
#ifdef DEBUG_RECONSTRUCTION
					const bool do_cleanup = false;
#else
					const bool do_cleanup = !do_keep_debug_reconstruct_files;
#endif
					TempCleanupGuard cleanup_guard{fn_temp_root, do_cleanup};
					Image<RFLOAT> Itmp;

					Itmp.read(fn_temp_root + "_data_real.mrc");
					Itmp().setXmippOrigin();
					Itmp().xinit = 0;
					if (!Itmp().sameShape(wsum_model.BPref[b].data))
						REPORT_ERROR("Incompatible size of " + fn_temp_root + "_data_real.mrc");
					{
						const long int ntot = (long int)MULTIDIM_SIZE(Itmp());
						const RFLOAT *src = MULTIDIM_ARRAY(Itmp());
						Complex *dst = MULTIDIM_ARRAY(wsum_model.BPref[b].data);
						#pragma omp parallel for num_threads(nr_threads) schedule(static)
						for (long int n = 0; n < ntot; n++)
							dst[n].real = src[n];
					}

					Itmp.read(fn_temp_root + "_data_imag.mrc");
					Itmp().setXmippOrigin();
					Itmp().xinit = 0;
					if (!Itmp().sameShape(wsum_model.BPref[b].data))
						REPORT_ERROR("Incompatible size of " + fn_temp_root + "_data_imag.mrc");
					{
						const long int ntot = (long int)MULTIDIM_SIZE(Itmp());
						const RFLOAT *src = MULTIDIM_ARRAY(Itmp());
						Complex *dst = MULTIDIM_ARRAY(wsum_model.BPref[b].data);
						#pragma omp parallel for num_threads(nr_threads) schedule(static)
						for (long int n = 0; n < ntot; n++)
							dst[n].imag = src[n];
					}

					Itmp.read(fn_temp_root + "_weight.mrc");
					Itmp().setXmippOrigin();
					Itmp().xinit = 0;
					if (!Itmp().sameShape(wsum_model.BPref[b].weight))
						REPORT_ERROR("Incompatible size of " + fn_temp_root + "_weight.mrc");
					{
						const long int ntot = (long int)MULTIDIM_SIZE(Itmp());
						const RFLOAT *src = MULTIDIM_ARRAY(Itmp());
						RFLOAT *dst = MULTIDIM_ARRAY(wsum_model.BPref[b].weight);
						#pragma omp parallel for num_threads(nr_threads) schedule(static)
						for (long int n = 0; n < ntot; n++)
							dst[n] = src[n];
					}

					if (cleanup_guard.active)
					{
						remove((fn_temp_root + "_data_real.mrc").c_str());
						remove((fn_temp_root + "_data_imag.mrc").c_str());
						remove((fn_temp_root + "_weight.mrc").c_str());
						cleanup_guard.active = false;
					}
				};

				auto finishUnregBody = [&](int b, int ihalf, MultidimArray<RFLOAT> &vol_unreg)
				{
					selfTranslate(vol_unreg, mymodel.com_bodies[b], DONT_WRAP);
					const FileName fn_unfil = buildUnregOutRoot(b, ihalf) + "_unfil.mrc";
					if (use_async_unfil_write)
					{
						Image<RFLOAT> *pimg = i49w::writer().acquire();
						(*pimg)().moveFrom(vol_unreg);
						vol_unreg.clear(); // safe: moveFrom already cleared destroyData; nulls data/dims to prevent aliasing
						pimg->setSamplingRateInHeader(mymodel.pixel_size);
						i49w::writer().push(pimg, fn_unfil);
					}
					else
					{
						Image<RFLOAT> Iout;
						Iout().moveFrom(vol_unreg);
						vol_unreg.clear(); // safe: moveFrom already cleared destroyData; nulls data/dims to prevent aliasing
						Iout.setStatisticsInHeader();
						Iout.setSamplingRateInHeader(mymodel.pixel_size);
						Iout.write(fn_unfil);
					}
				};

				loadTempBodyArrays(owned_bodies[0], my_ihalf);
				MultidimArray<RFLOAT> unreg_buf[2];
				int cur_slot = 0;
				for (size_t k = 0; k < n_owned; k++)
				{
					const int b_cur = owned_bodies[k];
					const bool has_prev = (k > 0);
					const bool has_next = (k + 1 < n_owned);
					const int prev_slot = 1 - cur_slot;
					std::thread io_th;
					std::exception_ptr io_exc = nullptr;
					struct ScopedThreadJoiner
					{
						std::thread &th;
						~ScopedThreadJoiner() { if (th.joinable()) th.join(); }
					} io_join_guard{io_th};

					if (overlap_cpu_gpu && (has_prev || has_next))
					{
						const int b_prev = has_prev ? owned_bodies[k - 1] : -1;
						const int b_next = has_next ? owned_bodies[k + 1] : -1;
						io_th = std::thread([&, has_prev, b_prev, prev_slot, has_next, b_next]() {
							try
							{
								if (has_prev)
									finishUnregBody(b_prev, my_ihalf, unreg_buf[prev_slot]);
								if (has_next)
									loadTempBodyArrays(b_next, my_ihalf);
							}
							catch (...)
							{
								io_exc = std::current_exception();
							}
						});
					}
					else
					{
						if (has_prev)
							finishUnregBody(owned_bodies[k - 1], my_ihalf, unreg_buf[prev_slot]);
						if (has_next)
							loadTempBodyArrays(owned_bodies[k + 1], my_ihalf);
					}

					MultidimArray<RFLOAT> dummy;
					wsum_model.BPref[b_cur].reconstruct(
						unreg_buf[cur_slot], gridding_nr_iter, false, dummy, 1., 1., -1, false, 0,
						use_gpu_recon, recon_dev, requested_free_gpu_memory);

					if (io_th.joinable())
						io_th.join();
					if (io_exc)
						std::rethrow_exception(io_exc);

					cur_slot ^= 1;
				}
				finishUnregBody(owned_bodies[n_owned - 1], my_ihalf, unreg_buf[1 - cur_slot]);

				// Strictly flush all async _unfil.mrc writes BEFORE returning / MPI_Barrier
				if (use_async_unfil_write)
				{
					i49w::flush();
					i49_flush_guard.active = false;
				}
			}
		}
		RCTOC(timer, RCT_1);
	}
	else if (cpu_sa::par3dMode() > 0 && !do_gpu && mymodel.ref_dim == 3 &&
	         !do_blush && !do_external_reconstruct && mymodel.nr_bodies == 1 &&
	         mymodel.nr_classes > 1 && !do_split_random_halves &&
	         !do_sequential_halves_recons && !do_auto_refine &&
	         fn_local_symmetry_masks.empty() && !do_helical_refine &&
	         nr_threads > 1 && node->size > 1)
	{
		// CPU-SA4: RAM-aware multi-class 3D CPU maximization() per MPI follower
		RCTIC(timer, RCT_1);
		const int par3d_mode = cpu_sa::par3dMode();
		std::vector<int> owned_classes;
		owned_classes.reserve(mymodel.nr_classes);
		for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
		{
			if (wsum_model.pdf_class[iclass] > 0.)
			{
				const int reconstruct_rank1 = iclass % (node->size - 1) + 1;
				if (node->rank == reconstruct_rank1 &&
				    (wsum_model.BPref[iclass].weight).sum() > XMIPP_EQUAL_ACCURACY)
				{
					owned_classes.push_back(iclass);
				}
			}
			else if (!do_grad)
			{
				mymodel.Iref[iclass].initZeros();
			}
		}

		if (!node->isLeader() && !owned_classes.empty())
		{
			auto reconstructOwnedClass = [&](int iclass, int sub_threads, FourierTransformer *ltrans)
			{
				(wsum_model.BPref[iclass]).updateSSNRarrays(
					mymodel.tau2_fudge_factor,
					mymodel.tau2_class[iclass],
					mymodel.sigma2_class[iclass],
					mymodel.data_vs_prior_class[iclass],
					mymodel.fourier_coverage_class[iclass],
					mymodel.fsc_halves_class[0],
					avgctf2,
					false,
					(do_join_random_halves || do_always_join_random_halves),
					do_correct_tau2_by_avgctf2);

				if (do_grad)
				{
					(wsum_model.BPref[iclass]).reconstructGrad(
						mymodel.Iref[iclass],
						mymodel.fsc_halves_class[iclass],
						grad_current_stepsize,
						mymodel.tau2_fudge_factor,
						mymodel.getPixelFromResolution(1./grad_min_resol),
						false,
						false,
						sub_threads,
						false,
						0,
						0,
						ltrans);
				}
				else
				{
					(wsum_model.BPref[iclass]).reconstruct(
						mymodel.Iref[iclass],
						gradient_refine ? 0 : gridding_nr_iter,
						do_map,
						mymodel.tau2_class[iclass],
						mymodel.tau2_fudge_factor,
						wsum_model.pdf_class[iclass],
						minres_map,
						false,
						0,
						false,
						0,
						0,
						ltrans);
				}
				if (do_focused_center_pivot && focusedComIsNonZero())
				{
					mymodel.Iref[iclass].setXmippOrigin();
					selfTranslate(mymodel.Iref[iclass], focused_com, DONT_WRAP);
				}
			};

			int n_cls_par = 1;
			int sub_thr = nr_threads;
			if (owned_classes.size() > 1)
			{
				const uint64_t pad_sz = (uint64_t)std::max(1, wsum_model.BPref[owned_classes[0]].pad_size);
				const uint64_t ws_bytes = std::max<uint64_t>(1ULL << 20, 5ULL * pad_sz * pad_sz * pad_sz * (uint64_t)sizeof(RFLOAT));
				const uint64_t avail_ram = PoolPrefetch::queryAvailableRamBytes();
				const uint64_t rank_div = (uint64_t)std::max(1, node->size - 1);
				const int max_by_ram = (avail_ram > 0)
					? (int)std::max<uint64_t>(1ULL, (uint64_t)((double)avail_ram * 0.70) / (ws_bytes * rank_div))
					: 1;
				const int cand_par = std::min<int>((int)owned_classes.size(), std::min<int>(nr_threads, max_by_ram));
				if (par3d_mode == 2 || cand_par >= 6 || (cand_par >= 2 && cand_par == nr_threads))
				{
					n_cls_par = cand_par;
					sub_thr = std::max<int>(1, nr_threads / n_cls_par);
				}
			}

			if (n_cls_par > 1)
			{
				const bool do_self_check = (par3d_mode == 2 && !cpu_sa_par3d_max_checked);
				std::vector<MultidimArray<Complex> > snap_bp_data;
				std::vector<MultidimArray<RFLOAT> > snap_bp_weight, snap_tau2, snap_sig2, snap_dvp, snap_fc, snap_iref;
				if (do_self_check)
				{
					const size_t na = owned_classes.size();
					snap_bp_data.resize(na);
					snap_bp_weight.resize(na);
					snap_tau2.resize(na);
					snap_sig2.resize(na);
					snap_dvp.resize(na);
					snap_fc.resize(na);
					snap_iref.resize(na);
					for (size_t idx = 0; idx < na; idx++)
					{
						const int ic = owned_classes[idx];
						snap_bp_data[idx] = wsum_model.BPref[ic].data;
						snap_bp_weight[idx] = wsum_model.BPref[ic].weight;
						snap_tau2[idx] = mymodel.tau2_class[ic];
						snap_sig2[idx] = mymodel.sigma2_class[ic];
						snap_dvp[idx] = mymodel.data_vs_prior_class[ic];
						snap_fc[idx] = mymodel.fourier_coverage_class[ic];
						snap_iref[idx] = mymodel.Iref[ic];
					}
				}

				{
					ScopedFftwPlanThreads fftw_guard(sub_thr);
					std::exception_ptr eptr = nullptr;
					#pragma omp parallel num_threads(n_cls_par)
					{
						FourierTransformer ltransformer;
						#pragma omp for schedule(dynamic, 1)
						for (size_t idx = 0; idx < owned_classes.size(); idx++)
						{
							if (eptr)
								continue;
							try
							{
								reconstructOwnedClass(owned_classes[idx], sub_thr, &ltransformer);
							}
							catch (...)
							{
								#pragma omp critical(MlOptMpi_max3d_cpu_exc)
								{
									if (!eptr)
										eptr = std::current_exception();
								}
							}
						}
					}
					if (eptr)
						std::rethrow_exception(eptr);
				}

				if (do_self_check)
				{
					const size_t na = owned_classes.size();
					std::vector<MultidimArray<RFLOAT> > par_iref(na);
					for (size_t idx = 0; idx < na; idx++)
					{
						const int ic = owned_classes[idx];
						par_iref[idx] = mymodel.Iref[ic];
						wsum_model.BPref[ic].data = snap_bp_data[idx];
						wsum_model.BPref[ic].weight = snap_bp_weight[idx];
						mymodel.tau2_class[ic] = snap_tau2[idx];
						mymodel.sigma2_class[ic] = snap_sig2[idx];
						mymodel.data_vs_prior_class[ic] = snap_dvp[idx];
						mymodel.fourier_coverage_class[ic] = snap_fc[idx];
						mymodel.Iref[ic] = snap_iref[idx];
					}
					double max_rel = 0.0;
					for (size_t idx = 0; idx < na; idx++)
					{
						const int ic = owned_classes[idx];
						reconstructOwnedClass(ic, nr_threads, NULL);
						const long int nsz = (long int)MULTIDIM_SIZE(mymodel.Iref[ic]);
						if (nsz != (long int)MULTIDIM_SIZE(par_iref[idx]))
							REPORT_ERROR("RELION_CPU_3D_CLASS_PAR=2 MPI maximization shape mismatch");
						const RFLOAT *a = MULTIDIM_ARRAY(par_iref[idx]);
						const RFLOAT *b = MULTIDIM_ARRAY(mymodel.Iref[ic]);
						double num = 0.0, den = 0.0;
						for (long int n = 0; n < nsz; n++)
						{
							const double d = (double)a[n] - (double)b[n];
							if (!std::isfinite(d))
								REPORT_ERROR("RELION_CPU_3D_CLASS_PAR=2 MPI maximization non-finite voxel");
							num += d * d;
							den += (double)b[n] * (double)b[n];
						}
						const double rel = std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
						if (rel > max_rel) max_rel = rel;
						mymodel.Iref[ic] = par_iref[idx];
					}
#ifdef RELION_SINGLE_PRECISION
					const double tol = 1e-4;
#else
					const double tol = 1e-10;
#endif
					if (max_rel > tol)
						REPORT_ERROR("RELION_CPU_3D_CLASS_PAR=2 MPI maximization self-check FAILED: max_rel=" + std::to_string(max_rel));
					std::cout << " [RELION_CPU_3D_CLASS_PAR=2] MPI maximization PASS (rank=" << node->rank
					          << ", n_cls_par=" << n_cls_par << ", sub_thr=" << sub_thr
					          << ", max_rel=" << max_rel << ")" << std::endl;
					cpu_sa_par3d_max_checked = true;
				}
			}
			else
			{
				for (size_t idx = 0; idx < owned_classes.size(); idx++)
					reconstructOwnedClass(owned_classes[idx], nr_threads, NULL);
			}
		}
		RCTOC(timer, RCT_1);
	}
	else
	for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
	{

		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
		{
			RCTIC(timer,RCT_1);
			// either ibody or iclass can be larger than 0, never 2 at the same time!
			int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;

			if (wsum_model.pdf_class[iclass] > 0.)
			{
				// Parallelise: each MPI-node has a different reference
				int reconstruct_rank1;
				if (do_split_random_halves)
					reconstruct_rank1 = 2 * (ith_recons % ( (node->size - 1)/2 ) ) + 1;
				else
					reconstruct_rank1 = ith_recons % (node->size - 1) + 1;

				if (node->rank == reconstruct_rank1)
				{

					if ((wsum_model.BPref[ith_recons].weight).sum() > XMIPP_EQUAL_ACCURACY)
					{

						MultidimArray<RFLOAT> Iref_old;

						(wsum_model.BPref[ith_recons]).updateSSNRarrays(mymodel.tau2_fudge_factor,
								mymodel.tau2_class[ith_recons],
								mymodel.sigma2_class[ith_recons],
								mymodel.data_vs_prior_class[ith_recons],
								mymodel.fourier_coverage_class[ith_recons],
								mymodel.fsc_halves_class[ibody],
                                avgctf2,
								do_split_random_halves,
								(do_join_random_halves || do_always_join_random_halves),
                                do_correct_tau2_by_avgctf2);

						if (!do_grad && (do_external_reconstruct || do_blush))
						{
							FileName fn_ext_root;
							if (iter > -1) fn_ext_root.compose(fn_out+"_it", iter, "", 3);
							else fn_ext_root = fn_out;
							if (do_split_random_halves && !do_join_random_halves) fn_ext_root += "_half1";
							if (mymodel.nr_bodies > 1) fn_ext_root.compose(fn_ext_root+"_body", ibody+1, "", 3);
							else fn_ext_root.compose(fn_ext_root+"_class", iclass+1, "", 3);
							(wsum_model.BPref[ith_recons]).externalReconstruct(mymodel.Iref[ith_recons],
									fn_ext_root,
									mymodel.fsc_halves_class[ith_recons],
									mymodel.tau2_class[ith_recons],
									mymodel.sigma2_class[ith_recons],
									mymodel.data_vs_prior_class[ith_recons],
									mymodel.pixel_size,
									particle_diameter,
									(do_join_random_halves || do_always_join_random_halves),
									do_blush,
									blush_args,
									mymodel.tau2_fudge_factor,
									node->rank==1,
									do_blush ? std::string("") : formatExternalGpuSpec()); // only first followers is verbose
						}
						else
						{
							const bool use_gpu_recon = (do_gpu && !gpuDevices.empty());
							const int recon_dev = use_gpu_recon
									? ((node->rank > 0) ? gpuDevices[(size_t)(node->rank - 1) % gpuDevices.size()] : gpuDevices[0])
									: 0;
							if(do_grad)
							{
								(wsum_model.BPref[ith_recons]).reconstructGrad(
										mymodel.Iref[ith_recons],
										mymodel.fsc_halves_class[ith_recons],
										grad_current_stepsize,
										mymodel.tau2_fudge_factor,
										mymodel.getPixelFromResolution(1./grad_min_resol),
										do_split_random_halves,
										node->rank==1,
										nr_threads,
										use_gpu_recon,
										recon_dev,
										requested_free_gpu_memory);
							}
							else
							{
								(wsum_model.BPref[ith_recons]).reconstruct(
										mymodel.Iref[ith_recons],
										gradient_refine ? 0: gridding_nr_iter,
										do_map,
										mymodel.tau2_class[ith_recons],
										mymodel.tau2_fudge_factor,
										wsum_model.pdf_class[iclass],
										minres_map,
										false,
										0,
										use_gpu_recon,
										recon_dev,
										requested_free_gpu_memory);
							}
						}
						if (do_focused_center_pivot && focusedComIsNonZero())
						{
							mymodel.Iref[ith_recons].setXmippOrigin();
							selfTranslate(mymodel.Iref[ith_recons], focused_com, DONT_WRAP);
						}
					}

					// Apply the body mask
					if (mymodel.nr_bodies > 1)
					{
						// 19may2015 translate the reconstruction back to its C.O.M.
						selfTranslate(mymodel.Iref[ibody], mymodel.com_bodies[ibody], DONT_WRAP);

//#define DEBUG_BODIES_SPI
#ifdef DEBUG_BODIES_SPI
						// Also write out unmasked body reconstruction
						FileName fn_tmp;
						fn_tmp.compose(fn_out + "_unmasked_half1_body", ibody+1,"spi");
						Image<RFLOAT> Itmp;
						Itmp()=mymodel.Iref[ibody];
						Itmp.write(fn_tmp);
#endif

					}

					// Apply local symmetry according to a list of masks and their operators
					if ( (fn_local_symmetry_masks.size() != 0) && (fn_local_symmetry_operators.size() != 0) && (!has_converged) )
						applyLocalSymmetry(mymodel.Iref[ith_recons], fn_local_symmetry_masks, fn_local_symmetry_operators, local_symmetry_weights);

					// Shaoda Jul26,2015 - Helical symmetry local refinement
					if ( (iter > 1) && (do_helical_refine) && (!ignore_helical_symmetry) && (do_helical_symmetry_local_refinement) && mymodel.ref_dim != 2)
					{
						localSearchHelicalSymmetry(
								mymodel.Iref[ith_recons],
								mymodel.pixel_size,
								(particle_diameter / 2.),
								(helical_tube_inner_diameter / 2.),
								(helical_tube_outer_diameter / 2.),
								helical_z_percentage,
								mymodel.helical_rise_min,
								mymodel.helical_rise_max,
								mymodel.helical_rise_inistep,
								mymodel.helical_rise[ith_recons],
								mymodel.helical_twist_min,
								mymodel.helical_twist_max,
								mymodel.helical_twist_inistep,
								mymodel.helical_twist[ith_recons]);
					}
					// Sjors & Shaoda Apr 2015 - Apply real space helical symmetry and real space Z axis expansion.
					if ( (do_helical_refine) && (!ignore_helical_symmetry) && (!has_converged) && mymodel.ref_dim != 2)
					{
						imposeHelicalSymmetryInRealSpace(
								mymodel.Iref[ith_recons],
								mymodel.pixel_size,
								(particle_diameter / 2.),
								(helical_tube_inner_diameter / 2.),
								(helical_tube_outer_diameter / 2.),
								helical_z_percentage,
								mymodel.helical_rise[ith_recons],
								mymodel.helical_twist[ith_recons],
								width_mask_edge);
					}
					helical_rise_half1 = mymodel.helical_rise[ith_recons];
					helical_twist_half1 = mymodel.helical_twist[ith_recons];

					// Also perform the unregularized reconstruction
					if (do_auto_refine && has_converged)
						readTemporaryDataAndWeightArraysAndReconstruct(ith_recons, 1);

				}

				// In some cases there is not enough memory to reconstruct two random halves in parallel
				// Therefore the following option exists to perform them sequentially
				if (do_sequential_halves_recons)
					MPI_Barrier(MPI_COMM_WORLD);

				// When splitting the data into two random halves, perform two reconstructions in parallel: one for each subset
				if (do_split_random_halves)
				{
					int reconstruct_rank2 = 2 * (ith_recons % ( (node->size - 1)/2 ) ) + 2;

					if (node->rank == reconstruct_rank2)
					{
						// Rank 2 does not need to do the joined reconstruction
						if (!do_join_random_halves)
						{
							(wsum_model.BPref[ith_recons]).updateSSNRarrays(mymodel.tau2_fudge_factor,
									mymodel.tau2_class[ith_recons],
									mymodel.sigma2_class[ith_recons],
									mymodel.data_vs_prior_class[ith_recons],
									mymodel.fourier_coverage_class[ith_recons],
									mymodel.fsc_halves_class[ibody],
                                    avgctf2,
									do_split_random_halves,
									(do_join_random_halves || do_always_join_random_halves),
                                    do_correct_tau2_by_avgctf2);

							if (!do_grad && (do_external_reconstruct || do_blush))
							{
								FileName fn_ext_root;
								if (iter > -1) fn_ext_root.compose(fn_out+"_it", iter, "", 3);
								else fn_ext_root = fn_out;
								if (do_split_random_halves && !do_join_random_halves) fn_ext_root += "_half2";
								if (mymodel.nr_bodies > 1) fn_ext_root.compose(fn_ext_root+"_body", ibody+1, "", 3);
								else fn_ext_root.compose(fn_ext_root+"_class", iclass+1, "", 3);
								(wsum_model.BPref[ith_recons]).externalReconstruct(mymodel.Iref[ith_recons],
										fn_ext_root,
										mymodel.fsc_halves_class[ith_recons],
										mymodel.tau2_class[ith_recons],
										mymodel.sigma2_class[ith_recons],
										mymodel.data_vs_prior_class[ith_recons],
										mymodel.pixel_size,
										particle_diameter,
										(do_join_random_halves || do_always_join_random_halves),
										do_blush,
										blush_args,
										mymodel.tau2_fudge_factor,
										0,
										do_blush ? std::string("") : formatExternalGpuSpec());
							}
							else
							{
								const bool use_gpu_recon = (do_gpu && !gpuDevices.empty());
								const int recon_dev = use_gpu_recon
										? ((node->rank > 0) ? gpuDevices[(size_t)(node->rank - 1) % gpuDevices.size()] : gpuDevices[0])
										: 0;
								if(do_grad)
								{
									(wsum_model.BPref[ith_recons]).reconstructGrad(
											mymodel.Iref[ith_recons],
											mymodel.fsc_halves_class[ith_recons],
											grad_current_stepsize,
											mymodel.tau2_fudge_factor,
											mymodel.getPixelFromResolution(1./grad_min_resol),
											do_split_random_halves,
											false,
											nr_threads,
											use_gpu_recon,
											recon_dev,
											requested_free_gpu_memory);
								}
								else
								{
									(wsum_model.BPref[ith_recons]).reconstruct(mymodel.Iref[ith_recons],
                                            gradient_refine ? 0: gridding_nr_iter,
											do_map,
											mymodel.tau2_class[ith_recons],
											mymodel.tau2_fudge_factor,
											wsum_model.pdf_class[iclass],
											minres_map,
											false,
											0,
											use_gpu_recon,
											recon_dev,
											requested_free_gpu_memory);
								}
							}
							if (do_focused_center_pivot && focusedComIsNonZero())
							{
								mymodel.Iref[ith_recons].setXmippOrigin();
								selfTranslate(mymodel.Iref[ith_recons], focused_com, DONT_WRAP);
							}

							// Apply the body mask
							if (mymodel.nr_bodies > 1)
							{
								// 19may2015 translate the reconstruction back to its C.O.M.
								selfTranslate(mymodel.Iref[ibody], mymodel.com_bodies[ibody], DONT_WRAP);

#ifdef DEBUG_BODIES_SPI
								FileName fn_tmp;
								fn_tmp.compose(fn_out + "_unmasked_half2_body", ibody+1,"spi");
								Image<RFLOAT> Itmp;
								Itmp()=mymodel.Iref[ibody];
								Itmp.write(fn_tmp);
#endif
							}

							// Apply local symmetry according to a list of masks and their operators
							if ( (fn_local_symmetry_masks.size() != 0) && (fn_local_symmetry_operators.size() != 0) && (!has_converged) )
								applyLocalSymmetry(mymodel.Iref[ith_recons], fn_local_symmetry_masks, fn_local_symmetry_operators, local_symmetry_weights);

							// Shaoda Jul26,2015 - Helical symmetry local refinement
							if ( (iter > 1) && (do_helical_refine) && (!ignore_helical_symmetry) && (do_helical_symmetry_local_refinement) && mymodel.ref_dim != 2 )
							{
								localSearchHelicalSymmetry(
										mymodel.Iref[ith_recons],
										mymodel.pixel_size,
										(particle_diameter / 2.),
										(helical_tube_inner_diameter / 2.),
										(helical_tube_outer_diameter / 2.),
										helical_z_percentage,
										mymodel.helical_rise_min,
										mymodel.helical_rise_max,
										mymodel.helical_rise_inistep,
										mymodel.helical_rise[ith_recons],
										mymodel.helical_twist_min,
										mymodel.helical_twist_max,
										mymodel.helical_twist_inistep,
										mymodel.helical_twist[ith_recons]);
							}
							// Sjors & Shaoda Apr 2015 - Apply real space helical symmetry and real space Z axis expansion.
							if( (do_helical_refine) && (!ignore_helical_symmetry) && (!has_converged) && mymodel.ref_dim != 2 )
							{
								imposeHelicalSymmetryInRealSpace(
										mymodel.Iref[ith_recons],
										mymodel.pixel_size,
										(particle_diameter / 2.),
										(helical_tube_inner_diameter / 2.),
										(helical_tube_outer_diameter / 2.),
										helical_z_percentage,
										mymodel.helical_rise[ith_recons],
										mymodel.helical_twist[ith_recons],
										width_mask_edge);
							}
						} // end if !do_join_random_halves

                        // Rank 2 still updates the estimated twist and rise
                        helical_rise_half2 = mymodel.helical_rise[ith_recons];
                        helical_twist_half2 = mymodel.helical_twist[ith_recons];

						// But rank 2 always does the unfiltered reconstruction
						if (do_auto_refine && has_converged)
							readTemporaryDataAndWeightArraysAndReconstruct(ith_recons, 2);

					}
				}

			} // endif pdf_class[iclass] > 0.
			else
			{
				// When not doing SGD, initialise to zero, but when doing SGD just keep the previous reference
				if (!do_grad)
					mymodel.Iref[ith_recons].initZeros();
			}
			RCTOC(timer,RCT_1);
//#define DEBUG_RECONSTRUCT
#ifdef DEBUG_RECONSTRUCT
			MPI_Barrier( MPI_COMM_WORLD);
#endif
		} // end for iclass
	} // end for ibody

#ifdef DEBUG
	std::cerr << "rank= "<<node->rank<<" has reached barrier of reconstruction" << std::endl;
#endif
	MPI_Barrier(MPI_COMM_WORLD);

#ifdef DEBUG
	std::cerr << "All classes have been reconstructed" << std::endl;
#endif
	RCTIC(timer,RCT_2);
	// Once reconstructed, broadcast new models to all other nodes
	// [P2] Pack 6xK MPI_Bcast calls per sender follower when ref_dim == 2 && nr_classes > 1 && !do_split_random_halves
	bool did_packed_class2d_bcast = false;
	if (!do_split_random_halves && !do_grad && mymodel.ref_dim == 2 && mymodel.nr_classes > 1 && mymodel.nr_bodies == 1 &&
	    !(do_helical_refine && !ignore_helical_symmetry && do_helical_symmetry_local_refinement) &&
	    sizeof(Complex) == 2 * sizeof(RFLOAT))
	{
		const int K = mymodel.nr_classes;
		const int n_followers = node->size - 1;
		const size_t iref_sz = (size_t)MULTIDIM_SIZE(mymodel.Iref[0]);
		const size_t dvp_sz  = (size_t)MULTIDIM_SIZE(mymodel.data_vs_prior_class[0]);
		const size_t fc_sz   = (size_t)MULTIDIM_SIZE(mymodel.fourier_coverage_class[0]);
		const size_t sig_sz  = (size_t)MULTIDIM_SIZE(mymodel.sigma2_class[0]);
		const size_t ig1_sz  = do_grad ? (size_t)MULTIDIM_SIZE(mymodel.Igrad1[0]) : 0;
		const size_t ig2_sz  = do_grad ? (size_t)MULTIDIM_SIZE(mymodel.Igrad2[0]) : 0;
		const bool bcast_helical = (do_helical_refine && !ignore_helical_symmetry);

		bool uniform = (n_followers >= 1);
		for (int c = 1; c < K && uniform; c++)
		{
			if ((size_t)MULTIDIM_SIZE(mymodel.Iref[c]) != iref_sz ||
			    (size_t)MULTIDIM_SIZE(mymodel.data_vs_prior_class[c]) != dvp_sz ||
			    (size_t)MULTIDIM_SIZE(mymodel.fourier_coverage_class[c]) != fc_sz ||
			    (size_t)MULTIDIM_SIZE(mymodel.sigma2_class[c]) != sig_sz ||
			    (do_grad && ((size_t)MULTIDIM_SIZE(mymodel.Igrad1[c]) != ig1_sz ||
			                 (size_t)MULTIDIM_SIZE(mymodel.Igrad2[c]) != ig2_sz)))
			{
				uniform = false;
			}
		}

		const size_t per_class = iref_sz + dvp_sz + fc_sz + sig_sz
		                       + (do_grad ? (2 * ig1_sz + 2 * ig2_sz) : 0)
		                       + (bcast_helical ? 2 : 0);
		const size_t max_owned = (size_t)((K + n_followers - 1) / std::max(1, n_followers));
		if (uniform && max_owned * per_class < 500000000ULL)
		{
			const int n_senders = std::min(n_followers, K);
			std::vector<RFLOAT> pack_buf;
			pack_buf.reserve(max_owned * per_class);

			for (int f = 0; f < n_senders; f++)
			{
				const int sender_rank = f + 1;
				std::vector<int> owned;
				for (int c = f; c < K; c += n_followers)
					owned.push_back(c);

				pack_buf.resize(owned.size() * per_class);
				if (node->rank == sender_rank)
				{
					for (size_t idx = 0; idx < owned.size(); idx++)
					{
						const int c = owned[idx];
						RFLOAT *dst = pack_buf.data() + idx * per_class;
						size_t off = 0;
						std::memcpy(dst + off, MULTIDIM_ARRAY(mymodel.Iref[c]), iref_sz * sizeof(RFLOAT)); off += iref_sz;
						if (do_grad)
						{
							std::memcpy(dst + off, MULTIDIM_ARRAY(mymodel.Igrad1[c]), 2 * ig1_sz * sizeof(RFLOAT)); off += 2 * ig1_sz;
							std::memcpy(dst + off, MULTIDIM_ARRAY(mymodel.Igrad2[c]), 2 * ig2_sz * sizeof(RFLOAT)); off += 2 * ig2_sz;
						}
						std::memcpy(dst + off, MULTIDIM_ARRAY(mymodel.data_vs_prior_class[c]), dvp_sz * sizeof(RFLOAT)); off += dvp_sz;
						std::memcpy(dst + off, MULTIDIM_ARRAY(mymodel.fourier_coverage_class[c]), fc_sz * sizeof(RFLOAT)); off += fc_sz;
						std::memcpy(dst + off, MULTIDIM_ARRAY(mymodel.sigma2_class[c]), sig_sz * sizeof(RFLOAT)); off += sig_sz;
						if (bcast_helical)
						{
							dst[off++] = mymodel.helical_rise[c];
							dst[off++] = mymodel.helical_twist[c];
						}
					}
				}

				node->relion_MPI_Bcast(pack_buf.data(), (long int)pack_buf.size(), MY_MPI_DOUBLE, sender_rank, MPI_COMM_WORLD);

				if (node->rank != sender_rank)
				{
					for (size_t idx = 0; idx < owned.size(); idx++)
					{
						const int c = owned[idx];
						const RFLOAT *src = pack_buf.data() + idx * per_class;
						size_t off = 0;
						std::memcpy(MULTIDIM_ARRAY(mymodel.Iref[c]), src + off, iref_sz * sizeof(RFLOAT)); off += iref_sz;
						if (do_grad)
						{
							std::memcpy(MULTIDIM_ARRAY(mymodel.Igrad1[c]), src + off, 2 * ig1_sz * sizeof(RFLOAT)); off += 2 * ig1_sz;
							std::memcpy(MULTIDIM_ARRAY(mymodel.Igrad2[c]), src + off, 2 * ig2_sz * sizeof(RFLOAT)); off += 2 * ig2_sz;
						}
						std::memcpy(MULTIDIM_ARRAY(mymodel.data_vs_prior_class[c]), src + off, dvp_sz * sizeof(RFLOAT)); off += dvp_sz;
						std::memcpy(MULTIDIM_ARRAY(mymodel.fourier_coverage_class[c]), src + off, fc_sz * sizeof(RFLOAT)); off += fc_sz;
						std::memcpy(MULTIDIM_ARRAY(mymodel.sigma2_class[c]), src + off, sig_sz * sizeof(RFLOAT)); off += sig_sz;
						if (bcast_helical)
						{
							mymodel.helical_rise[c] = src[off++];
							mymodel.helical_twist[c] = src[off++];
						}
					}
				}
			}
			for (int c = 0; c < K; c++)
				mymodel.Iref[c].setXmippOrigin();
			did_packed_class2d_bcast = true;
		}
	}

	// This cannot be done in the reconstruction loop itself because then it will be executed sequentially
	if (!did_packed_class2d_bcast)
	for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
	{

		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
		{
			// either ibody or iclass can be larger than 0, never 2 at the same time!
			int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;

			if (do_split_random_halves)
			{
				if (!do_join_random_halves)
				{
#ifdef USE_MPI_COLLECTIVE
					if (!node->isLeader())
					{
						// first pass halfset1, second pass halfset2
						int reconstruct_rank = 2 * (ith_recons % ((node->size-1)/2)) + node->myRandomSubset();

						// This is MPI rank in splitC communicator(split random halves run)
						int split_rank = node->getSplitRank(reconstruct_rank);

						node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.Iref[ith_recons]), MULTIDIM_SIZE(mymodel.Iref[ith_recons]), MY_MPI_DOUBLE, split_rank, node->splitC);
						if (do_grad)
						{
							node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.Igrad1[ith_recons]), MULTIDIM_SIZE(mymodel.Igrad1[ith_recons]), MY_MPI_DOUBLE, split_rank, node->splitC);
							node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.Igrad2[ith_recons]), MULTIDIM_SIZE(mymodel.Igrad2[ith_recons]), MY_MPI_DOUBLE, split_rank, node->splitC);
						}
						node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.data_vs_prior_class[ith_recons]), MULTIDIM_SIZE(mymodel.data_vs_prior_class[ith_recons]), MY_MPI_DOUBLE, split_rank, node->splitC);
						node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.fourier_coverage_class[ith_recons]), MULTIDIM_SIZE(mymodel.fourier_coverage_class[ith_recons]), MY_MPI_DOUBLE, split_rank, node->splitC);
						node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.sigma2_class[ith_recons]), MULTIDIM_SIZE(mymodel.sigma2_class[ith_recons]), MY_MPI_DOUBLE, split_rank, node->splitC);
//						node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.fsc_halves_class[ibody]), MULTIDIM_SIZE(mymodel.fsc_halves_class[ibody]), MY_MPI_DOUBLE, split_rank, node->splitC);
					}
#else
					MPI_Status status;
					// Make sure I am sending from the rank where the reconstruction was done (see above) to all other followers of this subset
					// Loop twice through this, as each class was reconstructed by two different followers!!
					int nr_halfsets = 2;
					for (int ihalfset = 1; ihalfset <= nr_halfsets; ihalfset++)
					{
						if (node->myRandomSubset() == ihalfset)
						{
							int reconstruct_rank = 2 * (ith_recons % ( (node->size - 1)/2 ) ) + ihalfset; // first pass halfset1, second pass halfset2
							int my_first_recv = node->myRandomSubset();

							for (int recv_node = my_first_recv; recv_node < node->size; recv_node += nr_halfsets)
							{
								if (node->rank == reconstruct_rank && recv_node != node->rank)
								{
#ifdef DEBUG
									std::cerr << "ihalfset= "<<ihalfset<<" Sending iclass="<<iclass<<" Sending ibody="<<ibody<<" from node "<<reconstruct_rank<<" to node "<<recv_node << std::endl;
#endif
									node->relion_MPI_Send(MULTIDIM_ARRAY(mymodel.Iref[ith_recons]), MULTIDIM_SIZE(mymodel.Iref[ith_recons]), MY_MPI_DOUBLE, recv_node, MPITAG_IMAGE, MPI_COMM_WORLD);

									if (do_grad) {
										node->relion_MPI_Send(MULTIDIM_ARRAY(mymodel.Igrad1[ith_recons]),
										                      MULTIDIM_SIZE(mymodel.Igrad1[ith_recons]), MY_MPI_DOUBLE,
										                      recv_node, MPITAG_IMAGE, MPI_COMM_WORLD);
										node->relion_MPI_Send(MULTIDIM_ARRAY(mymodel.Igrad2[ith_recons]),
										                      MULTIDIM_SIZE(mymodel.Igrad2[ith_recons]), MY_MPI_DOUBLE,
										                      recv_node, MPITAG_IMAGE, MPI_COMM_WORLD);
									}

									node->relion_MPI_Send(MULTIDIM_ARRAY(mymodel.data_vs_prior_class[ith_recons]), MULTIDIM_SIZE(mymodel.data_vs_prior_class[ith_recons]), MY_MPI_DOUBLE, recv_node, MPITAG_METADATA, MPI_COMM_WORLD);
									node->relion_MPI_Send(MULTIDIM_ARRAY(mymodel.fourier_coverage_class[ith_recons]), MULTIDIM_SIZE(mymodel.fourier_coverage_class[ith_recons]), MY_MPI_DOUBLE, recv_node, MPITAG_METADATA, MPI_COMM_WORLD);
									node->relion_MPI_Send(MULTIDIM_ARRAY(mymodel.sigma2_class[ith_recons]), MULTIDIM_SIZE(mymodel.sigma2_class[ith_recons]), MY_MPI_DOUBLE, recv_node, MPITAG_RFLOAT, MPI_COMM_WORLD);
									//node->relion_MPI_Send(MULTIDIM_ARRAY(mymodel.fsc_halves_class[ibody]), MULTIDIM_SIZE(mymodel.fsc_halves_class[ibody]), MY_MPI_DOUBLE, recv_node, MPITAG_RANDOMSEED, MPI_COMM_WORLD);
								}
								else if (node->rank != reconstruct_rank && node->rank == recv_node)
								{
									node->relion_MPI_Recv(MULTIDIM_ARRAY(mymodel.Iref[ith_recons]), MULTIDIM_SIZE(mymodel.Iref[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank, MPITAG_IMAGE, MPI_COMM_WORLD, status);

									if (do_grad) {
										node->relion_MPI_Recv(MULTIDIM_ARRAY(mymodel.Igrad1[ith_recons]),
										                      MULTIDIM_SIZE(mymodel.Igrad1[ith_recons]), MY_MPI_DOUBLE,
										                      reconstruct_rank, MPITAG_IMAGE, MPI_COMM_WORLD, status);
										node->relion_MPI_Recv(MULTIDIM_ARRAY(mymodel.Igrad2[ith_recons]),
										                      MULTIDIM_SIZE(mymodel.Igrad2[ith_recons]), MY_MPI_DOUBLE,
										                      reconstruct_rank, MPITAG_IMAGE, MPI_COMM_WORLD, status);
									}

									node->relion_MPI_Recv(MULTIDIM_ARRAY(mymodel.data_vs_prior_class[ith_recons]), MULTIDIM_SIZE(mymodel.data_vs_prior_class[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank, MPITAG_METADATA, MPI_COMM_WORLD, status);
									node->relion_MPI_Recv(MULTIDIM_ARRAY(mymodel.fourier_coverage_class[ith_recons]), MULTIDIM_SIZE(mymodel.fourier_coverage_class[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank, MPITAG_METADATA, MPI_COMM_WORLD, status);
									node->relion_MPI_Recv(MULTIDIM_ARRAY(mymodel.sigma2_class[ith_recons]), MULTIDIM_SIZE(mymodel.sigma2_class[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank, MPITAG_RFLOAT, MPI_COMM_WORLD, status);
									//node->relion_MPI_Recv(MULTIDIM_ARRAY(mymodel.fsc_halves_class[ibody]), MULTIDIM_SIZE(mymodel.fsc_halves_class[ibody]), MY_MPI_DOUBLE, reconstruct_rank, MPITAG_RANDOMSEED, MPI_COMM_WORLD, status);
#ifdef DEBUG
									std::cerr << "ihalfset= "<<ihalfset<< " Received!!!="<<iclass<<" ibody="<<ibody<<" from node "<<reconstruct_rank<<" at node "<<node->rank<< std::endl;
#endif
								}
							}
						}
					}
#endif
					// No one should continue until we're all here
					MPI_Barrier(MPI_COMM_WORLD);

					// Now all followers have all relevant reconstructions to continue
				}
			}
			else
			{
				int reconstruct_rank = (ith_recons % (node->size - 1) ) + 1;
				// Broadcast the reconstructed references to all other MPI nodes
				node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.Iref[ith_recons]),
						MULTIDIM_SIZE(mymodel.Iref[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank, MPI_COMM_WORLD);
				if (do_grad) {
					node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.Igrad1[ith_recons]),
					                       MULTIDIM_SIZE(mymodel.Igrad1[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank,
					                       MPI_COMM_WORLD);
					node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.Igrad2[ith_recons]),
					                       MULTIDIM_SIZE(mymodel.Igrad2[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank,
					                       MPI_COMM_WORLD);
				}
				// Broadcast the data_vs_prior spectra to all other MPI nodes
				node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.data_vs_prior_class[ith_recons]),
						MULTIDIM_SIZE(mymodel.data_vs_prior_class[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank, MPI_COMM_WORLD);
				// Broadcast the fourier_coverage spectra to all other MPI nodes
				node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.fourier_coverage_class[ith_recons]),
						MULTIDIM_SIZE(mymodel.fourier_coverage_class[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank, MPI_COMM_WORLD);
				// Broadcast the sigma2_class spectra to all other MPI nodes
				node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.sigma2_class[ith_recons]),
						MULTIDIM_SIZE(mymodel.sigma2_class[ith_recons]), MY_MPI_DOUBLE, reconstruct_rank, MPI_COMM_WORLD);
				// Broadcast helical rise and twist of this 3D class
				if ( (do_helical_refine) && (!ignore_helical_symmetry) )
				{
					node->relion_MPI_Bcast(&mymodel.helical_rise[iclass], 1, MY_MPI_DOUBLE, reconstruct_rank, MPI_COMM_WORLD);
					node->relion_MPI_Bcast(&mymodel.helical_twist[iclass], 1, MY_MPI_DOUBLE, reconstruct_rank, MPI_COMM_WORLD);
				}
			}

			// Re-set the origin (this may be lost in some cases??)
			mymodel.Iref[ith_recons].setXmippOrigin();
			//if (do_grad)
			//	mymodel.Igrad[ith_recons].setXmippOrigin();

			// Aug05,2015 - Shaoda, helical symmetry refinement, broadcast refined helical parameters
			if ( (iter > 1) && (do_helical_refine) && (!ignore_helical_symmetry) && (do_helical_symmetry_local_refinement) )
			{
				int reconstruct_rank1;
				if (do_split_random_halves)
					reconstruct_rank1 = 2 * (ith_recons % ( (node->size - 1)/2 ) ) + 1;
				else
					reconstruct_rank1 = ith_recons % (node->size - 1) + 1;
				node->relion_MPI_Bcast(&helical_twist_half1, 1, MY_MPI_DOUBLE, reconstruct_rank1, MPI_COMM_WORLD);
				node->relion_MPI_Bcast(&helical_rise_half1, 1, MY_MPI_DOUBLE, reconstruct_rank1, MPI_COMM_WORLD);

				// When splitting the data into two random halves, perform two reconstructions in parallel: one for each subset
				if (do_split_random_halves)
				{
					int reconstruct_rank2 = 2 * (ith_recons % ( (node->size - 1)/2 ) ) + 2;
					node->relion_MPI_Bcast(&helical_twist_half2, 1, MY_MPI_DOUBLE, reconstruct_rank2, MPI_COMM_WORLD);
					node->relion_MPI_Bcast(&helical_rise_half2, 1, MY_MPI_DOUBLE, reconstruct_rank2, MPI_COMM_WORLD);
				}
			}
		}
	}
	RCTOC(timer,RCT_2);
#ifdef TIMING
		timer.toc(TIMING_RECONS);
#endif

	if (node->isLeader())
	{
		RCTIC(timer,RCT_4);
		// The leader also updates the changes in hidden variables
		updateOverallChangesInHiddenVariables();
		RCTOC(timer,RCT_4);
	}
	else
	{
		// Now do the maximisation of all other parameters (and calculate the tau2_class-spectra of the reconstructions
		// The lazy leader never does this: it only handles metadata and does not have the weighted sums
		RCTIC(timer,RCT_3);
		maximizationOtherParameters();
		RCTOC(timer,RCT_3);
	}

	// The leader broadcasts the changes in hidden variables to all other nodes
	node->relion_MPI_Bcast(&current_changes_optimal_classes, 1, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&current_changes_optimal_orientations, 1, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&current_changes_optimal_offsets, 1, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&nr_iter_wo_large_hidden_variable_changes, 1, MPI_INT, 0, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&smallest_changes_optimal_classes, 1, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&smallest_changes_optimal_offsets, 1, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&smallest_changes_optimal_orientations, 1, MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);

	if (verb > 0)
		progress_bar(mymodel.nr_classes);

	if ( (verb > 0) && (do_helical_refine) && (!ignore_helical_symmetry) && mymodel.ref_dim != 2 )
	{
		outputHelicalSymmetryStatus(
				iter,
				helical_rise_initial,
				mymodel.helical_rise_min,
				mymodel.helical_rise_max,
				helical_twist_initial,
				mymodel.helical_twist_min,
				mymodel.helical_twist_max,
				do_helical_symmetry_local_refinement,
				mymodel.helical_rise,
				mymodel.helical_twist,
				helical_rise_half1,
				helical_rise_half2,
				helical_twist_half1,
				helical_twist_half2,
				do_split_random_halves, // TODO: && !join_random_halves ???
				std::cout);
	}
	if ( (do_helical_refine) && (!ignore_helical_symmetry) && (do_split_random_halves))
	{
		mymodel.helical_rise[0] = (helical_rise_half1 + helical_rise_half2) / 2.;
		mymodel.helical_twist[0] = (helical_twist_half1 + helical_twist_half2) / 2.;
	}

#ifdef DEBUG
	std::cerr << "MlOptimiserMpi::maximization: done" << std::endl;
#endif
}

void MlOptimiserMpi::maximizationSyncGradientParameters()
{
	MPI_Status status;
	for (int ibody = 0; ibody < wsum_model.BPref.size(); ibody++ )
	{
		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		int reconstruct_rank1 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 1;
		int reconstruct_rank2 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 2;

		if (node->rank == reconstruct_rank1 || node->rank == reconstruct_rank2)
		{
			MultidimArray< Complex > data_other_half(wsum_model.BPref[ibody].data);
			MultidimArray< RFLOAT > weight_other_half(wsum_model.BPref[ibody].weight);

			// Fetch the back-projetcion from the other half
			if (node->rank == reconstruct_rank2)
			{
				node->relion_MPI_Send(
						MULTIDIM_ARRAY(wsum_model.BPref[ibody].data),
						2*MULTIDIM_SIZE(wsum_model.BPref[ibody].data),
						MY_MPI_DOUBLE,
						reconstruct_rank1,
						MPITAG_IMAGE,
						MPI_COMM_WORLD
				);
				node->relion_MPI_Recv(
						MULTIDIM_ARRAY(data_other_half),
						2*MULTIDIM_SIZE(data_other_half),
						MY_MPI_DOUBLE,
						reconstruct_rank1,
						MPITAG_IMAGE,
						MPI_COMM_WORLD,
						status
				);
				node->relion_MPI_Send(
						MULTIDIM_ARRAY(wsum_model.BPref[ibody].weight),
						MULTIDIM_SIZE(wsum_model.BPref[ibody].weight),
						MY_MPI_DOUBLE,
						reconstruct_rank1,
						MPITAG_IMAGE,
						MPI_COMM_WORLD
				);
				node->relion_MPI_Recv(
						MULTIDIM_ARRAY(weight_other_half),
						MULTIDIM_SIZE(weight_other_half),
						MY_MPI_DOUBLE,
						reconstruct_rank1,
						MPITAG_IMAGE,
						MPI_COMM_WORLD,
						status
				);
			}
			else if (node->rank == reconstruct_rank1)
			{
				node->relion_MPI_Recv(
						MULTIDIM_ARRAY(data_other_half),
						2*MULTIDIM_SIZE(data_other_half),
						MY_MPI_DOUBLE,
						reconstruct_rank2,
						MPITAG_IMAGE,
						MPI_COMM_WORLD,
						status
				);
				node->relion_MPI_Send(
						MULTIDIM_ARRAY(wsum_model.BPref[ibody].data),
						2*MULTIDIM_SIZE(wsum_model.BPref[ibody].data),
						MY_MPI_DOUBLE,
						reconstruct_rank2,
						MPITAG_IMAGE,
						MPI_COMM_WORLD
				);
				node->relion_MPI_Recv(
						MULTIDIM_ARRAY(weight_other_half),
						MULTIDIM_SIZE(weight_other_half),
						MY_MPI_DOUBLE,
						reconstruct_rank2,
						MPITAG_IMAGE,
						MPI_COMM_WORLD,
						status
				);
				node->relion_MPI_Send(
						MULTIDIM_ARRAY(wsum_model.BPref[ibody].weight),
						MULTIDIM_SIZE(wsum_model.BPref[ibody].weight),
						MY_MPI_DOUBLE,
						reconstruct_rank2,
						MPITAG_IMAGE,
						MPI_COMM_WORLD
				);
			}
			FOR_ALL_ELEMENTS_IN_ARRAY1D(data_other_half)
				DIRECT_A1D_ELEM(wsum_model.BPref[ibody].data, i) =
						DIRECT_A1D_ELEM(wsum_model.BPref[ibody].data, i) + DIRECT_A1D_ELEM(data_other_half, i);
			wsum_model.BPref[ibody].weight = wsum_model.BPref[ibody].weight + weight_other_half;
		}
	}
}

void MlOptimiserMpi::maximizationGradientParametersRandomHalves()
{
	MPI_Status status;
	for (int ibody = 0; ibody< mymodel.nr_bodies; ibody++ )
	{
		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		int reconstruct_rank1 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 1;
		int reconstruct_rank2 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 2;

		if (node->rank == reconstruct_rank1 || node->rank == reconstruct_rank2)
		{
			MultidimArray< Complex > other_half(wsum_model.BPref[ibody].data);

			wsum_model.BPref[ibody].reweightGrad(nr_threads);
			wsum_model.BPref[ibody].getFristMoment(
					mymodel.Igrad1[ibody], 0.9, nr_threads);

			// Fetch the back-projetcion from the other half
			if (node->rank == reconstruct_rank2)
			{
				node->relion_MPI_Send(
						MULTIDIM_ARRAY(wsum_model.BPref[ibody].data),
						2*MULTIDIM_SIZE(wsum_model.BPref[ibody].data),
						MY_MPI_DOUBLE,
						reconstruct_rank1,
						MPITAG_IMAGE,
						MPI_COMM_WORLD
				);
				node->relion_MPI_Recv(
						MULTIDIM_ARRAY(other_half),
						2*MULTIDIM_SIZE(other_half),
						MY_MPI_DOUBLE,
						reconstruct_rank1,
						MPITAG_IMAGE,
						MPI_COMM_WORLD,
						status
				);
			}
			else if (node->rank == reconstruct_rank1)
			{
				node->relion_MPI_Recv(
						MULTIDIM_ARRAY(other_half),
						2*MULTIDIM_SIZE(other_half),
						MY_MPI_DOUBLE,
						reconstruct_rank2,
						MPITAG_IMAGE,
						MPI_COMM_WORLD,
						status
				);
				node->relion_MPI_Send(
						MULTIDIM_ARRAY(wsum_model.BPref[ibody].data),
						2*MULTIDIM_SIZE(wsum_model.BPref[ibody].data),
						MY_MPI_DOUBLE,
						reconstruct_rank2,
						MPITAG_IMAGE,
						MPI_COMM_WORLD
				);
			}

			wsum_model.BPref[ibody].getSecondMoment(
					mymodel.Igrad2[ibody],
					other_half, 0.999, nr_threads);

			MultidimArray< Complex > dummy;
			wsum_model.BPref[ibody].applyMomenta(
					mymodel.Igrad1[ibody],
					dummy,
					mymodel.Igrad2[ibody], nr_threads);
		}
	}
}

void MlOptimiserMpi::joinTwoHalvesAtLowResolution()
{
#ifdef DEBUG
	std::cerr << "MlOptimiserMpi::joinTwoHalvesAtLowResolution: Entering " << std::endl;
#endif

	if (!do_split_random_halves)
		REPORT_ERROR("BUG: you should not be in MlOptimiserMpi::joinTwoHalvesAtLowResolution!");

	// Loop over all classes (this will be just one class for now...)
	RFLOAT myres = XMIPP_MAX(low_resol_join_halves, 1./mymodel.current_resolution);
	int lowres_r_max = CEIL(mymodel.ori_size * mymodel.pixel_size / myres);

	for (int ibody = 0; ibody< mymodel.nr_bodies; ibody++ )
	{
#ifdef DEBUG
		std::cerr << " ibody= " << ibody << " node->rank= " << node->rank << " mymodel.keep_fixed_bodies[ibody]= " << mymodel.keep_fixed_bodies[ibody] << std::endl;
#endif

		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		int reconstruct_rank1 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 1;
		int reconstruct_rank2 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 2;
#ifdef DEBUG
		std::cerr << " ibody= " << ibody << " node->rank= " << node->rank << " reconstruct_rank1= " << reconstruct_rank1 << " reconstruct_rank2= " << reconstruct_rank2 << std::endl;
#endif

		if (node->rank == reconstruct_rank1 || node->rank == reconstruct_rank2)
		{
			MultidimArray<Complex > lowres_data;
			MultidimArray<RFLOAT > lowres_weight;
			wsum_model.BPref[ibody].getLowResDataAndWeight(lowres_data, lowres_weight, lowres_r_max);

			if (node->rank == reconstruct_rank2)
			{
				MPI_Status status;

#ifdef DEBUG
				std::cerr << " RANK2A: node->rank= " << node->rank << std::endl;
				std::cerr << "AAArank=2 lowresdata: "; lowres_data.printShape();
#endif
				// The second follower sends its lowres_data and lowres_weight to the first follower
				node->relion_MPI_Send(MULTIDIM_ARRAY(lowres_data), 2*MULTIDIM_SIZE(lowres_data), MY_MPI_DOUBLE, reconstruct_rank1, MPITAG_IMAGE, MPI_COMM_WORLD);
				node->relion_MPI_Send(MULTIDIM_ARRAY(lowres_weight), MULTIDIM_SIZE(lowres_weight), MY_MPI_DOUBLE, reconstruct_rank1, MPITAG_RFLOAT, MPI_COMM_WORLD);

				// Now the first follower is calculating the average....
#ifdef DEBUG
				std::cerr << " RANK2B: node->rank= " << node->rank << std::endl;
				std::cerr << "BBBrank=2 lowresdata: "; lowres_data.printShape();
#endif

				// Then the second follower receives the average back from the first follower
				node->relion_MPI_Recv(MULTIDIM_ARRAY(lowres_data), 2*MULTIDIM_SIZE(lowres_data), MY_MPI_DOUBLE, reconstruct_rank1, MPITAG_IMAGE, MPI_COMM_WORLD, status);
				node->relion_MPI_Recv(MULTIDIM_ARRAY(lowres_weight), MULTIDIM_SIZE(lowres_weight), MY_MPI_DOUBLE, reconstruct_rank1, MPITAG_RFLOAT, MPI_COMM_WORLD, status);


			}
			else if (node->rank == reconstruct_rank1)
			{

#ifdef DEBUG
				std::cerr << " RANK1A: node->rank= " << node->rank << std::endl;
#endif
				std::cout << " Averaging half-reconstructions up to " << myres << " Angstrom resolution to prevent diverging orientations ..." << std::endl;
				std::cout << " Note that only for higher resolutions the FSC-values are according to the gold-standard!" << std::endl;
				MPI_Status status;
				MultidimArray<Complex > lowres_data_half2;
				MultidimArray<RFLOAT > lowres_weight_half2;
				lowres_data_half2.resize(lowres_data);
				lowres_weight_half2.resize(lowres_weight);
#ifdef DEBUG
				std::cerr << "AAArank=1 lowresdata: "; lowres_data.printShape();
				std::cerr << "AAArank=1 lowresdata_half2: "; lowres_data_half2.printShape();
				std::cerr << "RANK1B: node->rank= " << node->rank << std::endl;
#endif
				// The first follower receives the average from the second follower
				node->relion_MPI_Recv(MULTIDIM_ARRAY(lowres_data_half2), 2*MULTIDIM_SIZE(lowres_data_half2), MY_MPI_DOUBLE, reconstruct_rank2, MPITAG_IMAGE, MPI_COMM_WORLD, status);
				node->relion_MPI_Recv(MULTIDIM_ARRAY(lowres_weight_half2), MULTIDIM_SIZE(lowres_weight_half2), MY_MPI_DOUBLE, reconstruct_rank2, MPITAG_RFLOAT, MPI_COMM_WORLD, status);

				// The first follower calculates the average of the two lowres_data and lowres_weight arrays
#ifdef DEBUG
				std::cerr << "BBBrank=1 lowresdata: "; lowres_data.printShape();
				std::cerr << "BBBrank=1 lowresdata_half2: "; lowres_data_half2.printShape();
#endif
				FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(lowres_data)
				{
					DIRECT_MULTIDIM_ELEM(lowres_data, n)   += DIRECT_MULTIDIM_ELEM(lowres_data_half2, n) ;
					DIRECT_MULTIDIM_ELEM(lowres_data, n)   /= 2.;
					DIRECT_MULTIDIM_ELEM(lowres_weight, n) += DIRECT_MULTIDIM_ELEM(lowres_weight_half2, n) ;
					DIRECT_MULTIDIM_ELEM(lowres_weight, n) /= 2.;
				}

				// The first follower sends the average lowres_data and lowres_weight also back to the second follower
				node->relion_MPI_Send(MULTIDIM_ARRAY(lowres_data), 2*MULTIDIM_SIZE(lowres_data), MY_MPI_DOUBLE, reconstruct_rank2, MPITAG_IMAGE, MPI_COMM_WORLD);
				node->relion_MPI_Send(MULTIDIM_ARRAY(lowres_weight), MULTIDIM_SIZE(lowres_weight), MY_MPI_DOUBLE, reconstruct_rank2, MPITAG_RFLOAT, MPI_COMM_WORLD);

			}

			// Now that both followers have the average lowres arrays, set them back into the backprojector
			wsum_model.BPref[ibody].setLowResDataAndWeight(lowres_data, lowres_weight, lowres_r_max);
		}
	}

#ifdef DEBUG
	std::cerr << "MlOptimiserMpi::joinTwoHalvesAtLowResolution: done" << std::endl;
#endif
}

void MlOptimiserMpi::reconstructUnregularisedMapAndCalculateSolventCorrectedFSC()
{
	if (!do_grad && subset_size > 0)
		REPORT_ERROR("BUG! You cannot do solvent-corrected FSCs and subsets!");

	if (fn_mask == "")
		return;

	// Hoist leader FFTW transformer across bodies so 3D FFTW plans are reused for all bodies,
	// and pipeline follower GPU reconstructions with leader FSC calculations via non-blocking
	// MPI_Isend / MPI_Irecv + MPI_Waitall (SPA-4) instead of blocking per-body stalls.
	const int mstep_pipe = multibodyMstepPipeMode();
	const bool use_nb_mpi = (mstep_pipe >= 1);
	static constexpr size_t kNbFloatChunk = (512ULL * 1024ULL * 1024ULL) / sizeof(float);

	auto postChunkedIsendFloat = [&](const float *buf, size_t count, int dest, int tag, std::vector<MPI_Request> &reqs)
	{
		if (count == 0)
		{
			MPI_Request rq = MPI_REQUEST_NULL;
			int rc = MPI_Isend(const_cast<float*>(buf), 0, MPI_FLOAT, dest, tag, MPI_COMM_WORLD, &rq);
			if (rc != MPI_SUCCESS)
				node->report_MPI_ERROR(rc);
			reqs.push_back(rq);
			return;
		}
		size_t off = 0;
		while (off < count)
		{
			const int chunk = (int)std::min<size_t>(kNbFloatChunk, count - off);
			MPI_Request rq = MPI_REQUEST_NULL;
			int rc = MPI_Isend(const_cast<float*>(buf + off), chunk, MPI_FLOAT, dest, tag, MPI_COMM_WORLD, &rq);
			if (rc != MPI_SUCCESS)
				node->report_MPI_ERROR(rc);
			reqs.push_back(rq);
			off += (size_t)chunk;
		}
	};

	auto postChunkedIrecvFloat = [&](float *buf, size_t count, int src, int tag, std::vector<MPI_Request> &reqs)
	{
		if (count == 0)
		{
			MPI_Request rq = MPI_REQUEST_NULL;
			int rc = MPI_Irecv(buf, 0, MPI_FLOAT, src, tag, MPI_COMM_WORLD, &rq);
			if (rc != MPI_SUCCESS)
				node->report_MPI_ERROR(rc);
			reqs.push_back(rq);
			return;
		}
		size_t off = 0;
		while (off < count)
		{
			const int chunk = (int)std::min<size_t>(kNbFloatChunk, count - off);
			MPI_Request rq = MPI_REQUEST_NULL;
			int rc = MPI_Irecv(buf + off, chunk, MPI_FLOAT, src, tag, MPI_COMM_WORLD, &rq);
			if (rc != MPI_SUCCESS)
				node->report_MPI_ERROR(rc);
			reqs.push_back(rq);
			off += (size_t)chunk;
		}
	};

	// Keeps follower MPI_Isend buffers strictly alive (pointer-stable deque) until MPI_Waitall completes.
	struct PendingUnfilSend
	{
		int dims[4] = {0, 0, 0, 0};
		int ready_val = 1;
		std::vector<float> fbuf;
		std::vector<MPI_Request> reqs;
	};
	struct PendingUnfilSendList
	{
		MpiNode *mpi_node = nullptr;
		std::deque<PendingUnfilSend> items;

		void reapCompleted()
		{
			while (!items.empty())
			{
				auto &front = items.front();
				if (front.reqs.empty())
				{
					items.pop_front();
					continue;
				}
				int flag = 0;
				int rc = MPI_Testall((int)front.reqs.size(), front.reqs.data(), &flag, MPI_STATUSES_IGNORE);
				if (rc != MPI_SUCCESS)
					mpi_node->report_MPI_ERROR(rc);
				if (!flag)
					break;
				items.pop_front();
			}
		}

		void waitAll()
		{
			std::vector<MPI_Request> all_reqs;
			for (auto &it : items)
				all_reqs.insert(all_reqs.end(), it.reqs.begin(), it.reqs.end());
			if (!all_reqs.empty())
			{
				int rc = MPI_Waitall((int)all_reqs.size(), all_reqs.data(), MPI_STATUSES_IGNORE);
				if (rc != MPI_SUCCESS)
					mpi_node->report_MPI_ERROR(rc);
			}
			items.clear();
		}

		~PendingUnfilSendList()
		{
			if (!items.empty())
			{
				std::vector<MPI_Request> all_reqs;
				for (auto &it : items)
					all_reqs.insert(all_reqs.end(), it.reqs.begin(), it.reqs.end());
				if (!all_reqs.empty())
					MPI_Waitall((int)all_reqs.size(), all_reqs.data(), MPI_STATUSES_IGNORE);
				items.clear();
			}
		}
	} pending_sends{node};

	// Saved unmasked MPI-received half-maps on leader for RELION_MULTIBODY_MSTEP_PIPE=2 self-check (bounded RAM)
	struct FscPipeCheckSave
	{
		int ibody = -1;
		std::vector<float> fbuf1;
		std::vector<float> fbuf2;
	};
	std::vector<FscPipeCheckSave> pipe_chk_saves;
	size_t pipe_chk_saved_bytes = 0;
	static constexpr size_t kPipeChkMaxBytes = 1024ULL * 1024ULL * 1024ULL;

	FourierTransformer fsc_transformer;
	if (node->rank == 0)
	{
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
		FourierTransformer::setFftwPlanThreads(nr_threads);
#endif
	}

	const bool use_async_unfil_mpi = i49w::enabled() && (i49w::async3dMode() > 0) &&
	                                 (iter > -1) && !has_converged && do_split_random_halves &&
	                                 !do_external_reconstruct && !do_blush && (mymodel.ref_dim == 3);

	for (int ibody = 0; ibody< mymodel.nr_bodies; ibody++ )
	{

		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		int reconstruct_rank1 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 1;
		int reconstruct_rank2 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 2;
		if (mymodel.ref_dim == 3 && (node->rank == reconstruct_rank1 || (do_split_random_halves && node->rank == reconstruct_rank2) ) )
		{
			Image<RFLOAT> Iunreg;
			MultidimArray<RFLOAT> dummy;
			FileName fn_root;
			if (iter > -1)
				fn_root.compose(fn_out+"_it", iter, "", 3);
			else
				fn_root = fn_out;
			int random_halfset = (node->rank % 2 == 1) ? 1 : 2;
			fn_root += "_half" + integerToString(random_halfset);;
			if (mymodel.nr_bodies > 1)
				fn_root.compose(fn_root+"_body", ibody+1, "", 3);
			else
				fn_root.compose(fn_root+"_class", 1, "", 3);

			if (do_grad) {
				Iunreg() = mymodel.Iref[ibody];
			}
			else {
				BackProjector BPextra(wsum_model.BPref[ibody]);
				const bool use_gpu_recon = (do_gpu && !gpuDevices.empty());
				const int recon_dev = use_gpu_recon
						? ((node->rank > 0) ? gpuDevices[(size_t)(node->rank - 1) % gpuDevices.size()] : gpuDevices[0])
						: 0;
				BPextra.reconstruct(Iunreg(), gridding_nr_iter, false, dummy, 1., 1., -1, false, 0,
				                    use_gpu_recon, recon_dev, requested_free_gpu_memory);
			}

			if (mymodel.nr_bodies > 1)
			{
				// 19may2015 translate the reconstruction back to its C.O.M.
				selfTranslate(Iunreg(), mymodel.com_bodies[ibody], DONT_WRAP);
			}
			else if (do_focused_center_pivot && focusedComIsNonZero())
			{
				Iunreg().setXmippOrigin();
				selfTranslate(Iunreg(), focused_com, DONT_WRAP);
			}

			// Update header information
			Iunreg().setXmippOrigin();

			// Wave 2 (Item 3) + SPA-4: On intermediate iterations without external reconstruct/Blush,
			// offload _unfil.mrc write to background i49w thread AND transfer exact float32-quantized
			// half-map directly to rank 0 via non-blocking MPI_Isend (overlapping follower GPU recon of
			// body b+1 with leader FSC computation of body b!).
			if (use_async_unfil_mpi)
			{
				const int dim_tag = (node->rank == reconstruct_rank1) ? MPITAG_INT : MPITAG_WAIT;
				const int buf_tag = (node->rank == reconstruct_rank1) ? (MPITAG_INT + 71) : (MPITAG_WAIT + 72);
				const size_t nvox = static_cast<size_t>(ZSIZE(Iunreg())) * static_cast<size_t>(YSIZE(Iunreg())) * static_cast<size_t>(XSIZE(Iunreg()));

				if (use_nb_mpi)
				{
					pending_sends.reapCompleted();
					pending_sends.items.emplace_back();
					PendingUnfilSend &ps = pending_sends.items.back();
					ps.dims[0] = mymodel.current_size;
					ps.dims[1] = static_cast<int>(ZSIZE(Iunreg()));
					ps.dims[2] = static_cast<int>(YSIZE(Iunreg()));
					ps.dims[3] = static_cast<int>(XSIZE(Iunreg()));
					ps.fbuf.resize(nvox);
					const RFLOAT *src_p = MULTIDIM_ARRAY(Iunreg());
					float *dst_f = ps.fbuf.data();
					#pragma omp parallel for schedule(static) num_threads(nr_threads) if(nvox > 262144)
					for (size_t idx = 0; idx < nvox; idx++)
						dst_f[idx] = static_cast<float>(src_p[idx]);

					MPI_Request drq = MPI_REQUEST_NULL;
					int rc = MPI_Isend(ps.dims, 4, MPI_INT, 0, dim_tag, MPI_COMM_WORLD, &drq);
					if (rc != MPI_SUCCESS)
						node->report_MPI_ERROR(rc);
					ps.reqs.push_back(drq);
					postChunkedIsendFloat(ps.fbuf.data(), nvox, 0, buf_tag, ps.reqs);

					// Move volume into i49w background writer without an extra 3D copy; i49w computes exact header stats on writer thread
					Image<RFLOAT> *pimg = i49w::writer().acquire();
					(*pimg)().moveFrom(Iunreg());
					pimg->setSamplingRateInHeader(mymodel.pixel_size);
					i49w::writer().push(pimg, fn_root + "_unfil.mrc");
				}
				else
				{
					Iunreg.setStatisticsInHeader();
					Iunreg.setSamplingRateInHeader(mymodel.pixel_size);
					Image<RFLOAT> *pimg = i49w::writer().acquire();
					(*pimg)() = Iunreg();
					pimg->setSamplingRateInHeader(mymodel.pixel_size);
					i49w::writer().push(pimg, fn_root + "_unfil.mrc");

					const int dims[4] = {
						mymodel.current_size,
						static_cast<int>(ZSIZE(Iunreg())),
						static_cast<int>(YSIZE(Iunreg())),
						static_cast<int>(XSIZE(Iunreg()))
					};
					std::vector<float> fbuf(nvox);
					const RFLOAT *src_p = MULTIDIM_ARRAY(Iunreg());
					for (size_t idx = 0; idx < nvox; idx++)
						fbuf[idx] = static_cast<float>(src_p[idx]);
					node->relion_MPI_Send((void*)dims, 4, MPI_INT, 0, dim_tag, MPI_COMM_WORLD);
					node->relion_MPI_Send(fbuf.data(), static_cast<std::ptrdiff_t>(nvox), MPI_FLOAT, 0, buf_tag, MPI_COMM_WORLD);
				}
			}
			else
			{
				// Synchronous write (final iteration, external reconstruct, Blush, or RELION_ASYNC_3D_WRITE=0)
				Iunreg.setStatisticsInHeader();
				Iunreg.setSamplingRateInHeader(mymodel.pixel_size);
				Iunreg.write(fn_root+"_unfil.mrc");
			}
		}

		// Point-to-point ready notifications (or direct float32 MPI half-map receive on rank 0)
		MPI_Status status;
		Image<RFLOAT> Iunreg1_mpi, Iunreg2_mpi;
		if (!use_async_unfil_mpi)
		{
			if (use_nb_mpi)
			{
				if (node->rank == reconstruct_rank1)
				{
					pending_sends.reapCompleted();
					pending_sends.items.emplace_back();
					PendingUnfilSend &ps = pending_sends.items.back();
					ps.dims[0] = mymodel.current_size;
					MPI_Request rq = MPI_REQUEST_NULL;
					int rc = MPI_Isend(&ps.dims[0], 1, MPI_INT, 0, MPITAG_INT, MPI_COMM_WORLD, &rq);
					if (rc != MPI_SUCCESS)
						node->report_MPI_ERROR(rc);
					ps.reqs.push_back(rq);
				}
				if (do_split_random_halves && node->rank == reconstruct_rank2)
				{
					pending_sends.reapCompleted();
					pending_sends.items.emplace_back();
					PendingUnfilSend &ps = pending_sends.items.back();
					ps.ready_val = 1;
					MPI_Request rq = MPI_REQUEST_NULL;
					int rc = MPI_Isend(&ps.ready_val, 1, MPI_INT, 0, MPITAG_WAIT, MPI_COMM_WORLD, &rq);
					if (rc != MPI_SUCCESS)
						node->report_MPI_ERROR(rc);
					ps.reqs.push_back(rq);
				}
				if (node->rank == 0)
				{
					MPI_Request rreqs[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};
					int nreq = 0;
					int ready = 0;
					int rc = MPI_Irecv(&mymodel.current_size, 1, MPI_INT, reconstruct_rank1, MPITAG_INT, MPI_COMM_WORLD, &rreqs[nreq++]);
					if (rc != MPI_SUCCESS)
						node->report_MPI_ERROR(rc);
					if (do_split_random_halves)
					{
						rc = MPI_Irecv(&ready, 1, MPI_INT, reconstruct_rank2, MPITAG_WAIT, MPI_COMM_WORLD, &rreqs[nreq++]);
						if (rc != MPI_SUCCESS)
							node->report_MPI_ERROR(rc);
					}
					rc = MPI_Waitall(nreq, rreqs, MPI_STATUSES_IGNORE);
					if (rc != MPI_SUCCESS)
						node->report_MPI_ERROR(rc);
				}
			}
			else
			{
				if (node->rank == reconstruct_rank1)
					node->relion_MPI_Send(&mymodel.current_size, 1, MPI_INT, 0, MPITAG_INT, MPI_COMM_WORLD);
				if (do_split_random_halves && node->rank == reconstruct_rank2)
				{
					int ready = 1;
					node->relion_MPI_Send(&ready, 1, MPI_INT, 0, MPITAG_WAIT, MPI_COMM_WORLD);
				}
				if (node->rank == 0)
				{
					node->relion_MPI_Recv(&mymodel.current_size, 1, MPI_INT, reconstruct_rank1, MPITAG_INT, MPI_COMM_WORLD, status);
					if (do_split_random_halves)
					{
						int ready = 0;
						node->relion_MPI_Recv(&ready, 1, MPI_INT, reconstruct_rank2, MPITAG_WAIT, MPI_COMM_WORLD, status);
					}
				}
			}
		}
		else if (node->rank == 0)
		{
			int dims1[4] = {0, 0, 0, 0}, dims2[4] = {0, 0, 0, 0};
			if (use_nb_mpi)
			{
				// Post concurrent MPI_Irecv for both half-sets (preserves exact tags & Gold-Standard isolation)
				MPI_Request dreqs[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};
				int rc = MPI_Irecv(dims1, 4, MPI_INT, reconstruct_rank1, MPITAG_INT, MPI_COMM_WORLD, &dreqs[0]);
				if (rc != MPI_SUCCESS) node->report_MPI_ERROR(rc);
				rc = MPI_Irecv(dims2, 4, MPI_INT, reconstruct_rank2, MPITAG_WAIT, MPI_COMM_WORLD, &dreqs[1]);
				if (rc != MPI_SUCCESS) node->report_MPI_ERROR(rc);
				rc = MPI_Waitall(2, dreqs, MPI_STATUSES_IGNORE);
				if (rc != MPI_SUCCESS) node->report_MPI_ERROR(rc);

				mymodel.current_size = dims1[0];
				const size_t nvox1 = static_cast<size_t>(dims1[1]) * static_cast<size_t>(dims1[2]) * static_cast<size_t>(dims1[3]);
				const size_t nvox2 = static_cast<size_t>(dims2[1]) * static_cast<size_t>(dims2[2]) * static_cast<size_t>(dims2[3]);
				std::vector<float> fbuf1(nvox1), fbuf2(nvox2);
				std::vector<MPI_Request> breqs;
				postChunkedIrecvFloat(fbuf1.data(), nvox1, reconstruct_rank1, MPITAG_INT + 71, breqs);
				postChunkedIrecvFloat(fbuf2.data(), nvox2, reconstruct_rank2, MPITAG_WAIT + 72, breqs);
				rc = MPI_Waitall((int)breqs.size(), breqs.data(), MPI_STATUSES_IGNORE);
				if (rc != MPI_SUCCESS) node->report_MPI_ERROR(rc);

				Iunreg1_mpi().resize(dims1[1], dims1[2], dims1[3]);
				Iunreg2_mpi().resize(dims2[1], dims2[2], dims2[3]);
				RFLOAT *dst1 = MULTIDIM_ARRAY(Iunreg1_mpi());
				RFLOAT *dst2 = MULTIDIM_ARRAY(Iunreg2_mpi());
				const float *src1 = fbuf1.data();
				const float *src2 = fbuf2.data();
				#pragma omp parallel for schedule(static) num_threads(nr_threads) if(nvox1 > 262144)
				for (size_t idx = 0; idx < nvox1; idx++)
					dst1[idx] = static_cast<RFLOAT>(src1[idx]);
				#pragma omp parallel for schedule(static) num_threads(nr_threads) if(nvox2 > 262144)
				for (size_t idx = 0; idx < nvox2; idx++)
					dst2[idx] = static_cast<RFLOAT>(src2[idx]);

				if (mstep_pipe == 2)
				{
					const size_t need_bytes = (nvox1 + nvox2) * sizeof(float);
					if (pipe_chk_saves.empty() || pipe_chk_saved_bytes + need_bytes <= kPipeChkMaxBytes)
					{
						FscPipeCheckSave sv;
						sv.ibody = ibody;
						sv.fbuf1 = std::move(fbuf1);
						sv.fbuf2 = std::move(fbuf2);
						pipe_chk_saves.push_back(std::move(sv));
						pipe_chk_saved_bytes += need_bytes;
					}
				}
			}
			else
			{
				node->relion_MPI_Recv(dims1, 4, MPI_INT, reconstruct_rank1, MPITAG_INT, MPI_COMM_WORLD, status);
				mymodel.current_size = dims1[0];
				const size_t nvox1 = static_cast<size_t>(dims1[1]) * static_cast<size_t>(dims1[2]) * static_cast<size_t>(dims1[3]);
				std::vector<float> fbuf1(nvox1);
				node->relion_MPI_Recv(fbuf1.data(), static_cast<std::ptrdiff_t>(nvox1), MPI_FLOAT, reconstruct_rank1, MPITAG_INT + 71, MPI_COMM_WORLD, status);
				Iunreg1_mpi().resize(dims1[1], dims1[2], dims1[3]);
				RFLOAT *dst1 = MULTIDIM_ARRAY(Iunreg1_mpi());
				for (size_t idx = 0; idx < nvox1; idx++)
					dst1[idx] = static_cast<RFLOAT>(fbuf1[idx]);
				fbuf1.clear();
				fbuf1.shrink_to_fit();

				node->relion_MPI_Recv(dims2, 4, MPI_INT, reconstruct_rank2, MPITAG_WAIT, MPI_COMM_WORLD, status);
				const size_t nvox2 = static_cast<size_t>(dims2[1]) * static_cast<size_t>(dims2[2]) * static_cast<size_t>(dims2[3]);
				std::vector<float> fbuf2(nvox2);
				node->relion_MPI_Recv(fbuf2.data(), static_cast<std::ptrdiff_t>(nvox2), MPI_FLOAT, reconstruct_rank2, MPITAG_WAIT + 72, MPI_COMM_WORLD, status);
				Iunreg2_mpi().resize(dims2[1], dims2[2], dims2[3]);
				RFLOAT *dst2 = MULTIDIM_ARRAY(Iunreg2_mpi());
				for (size_t idx = 0; idx < nvox2; idx++)
					dst2[idx] = static_cast<RFLOAT>(fbuf2[idx]);
			}
		}

		if (node->rank == 0) // Let's do this on the leader (hopefully it has more memory)
		{
			if (mymodel.nr_bodies > 1)
				std::cout << " Calculating solvent-corrected gold-standard FSC for " << ibody+1 << "th body ..."<< std::endl;
			else
				std::cout << " Calculating solvent-corrected gold-standard FSC ..."<< std::endl;

			// Read in the half-reconstruction from rank2 and perform the postprocessing-like FSC correction
			Image<RFLOAT> Iunreg1, Iunreg2;
			if (use_async_unfil_mpi)
			{
				Iunreg1() = std::move(Iunreg1_mpi());
				Iunreg2() = std::move(Iunreg2_mpi());
			}
			else
			{
				FileName fn_root1, fn_root2;
				if (iter > -1)
					fn_root1.compose(fn_out+"_it", iter, "", 3);
				else
					fn_root1 = fn_out;
				if (mymodel.nr_bodies > 1)
				{
					fn_root2.compose(fn_root1+"_half2_body", ibody+1, "", 3);
					fn_root1.compose(fn_root1+"_half1_body", ibody+1, "", 3);
				}
				else
				{
					fn_root2.compose(fn_root1+"_half2_class", 1, "", 3);
					fn_root1.compose(fn_root1+"_half1_class", 1, "", 3);
				}
				fn_root1 += "_unfil.mrc";
				fn_root2 += "_unfil.mrc";
				Iunreg1.read(fn_root1);
				Iunreg2.read(fn_root2);
			}
			Iunreg1().setXmippOrigin();
			Iunreg2().setXmippOrigin();

			// Now do phase-randomisation FSC-correction for the solvent mask
			// Read each half map only ONCE, reuse the hoisted FourierTransformer, and cache fn_mask across iterations.
			MultidimArray<RFLOAT> fsc_unmasked, fsc_masked, fsc_random_masked, fsc_true;
			MultidimArray<Complex> FT1, FT2, FT_m1, FT_m2;

			// Calculate FSC of the unmasked maps and retain FT1/FT2 for phase randomization
			fsc_transformer.FourierTransform(Iunreg1(), FT1, true);
			fsc_transformer.FourierTransform(Iunreg2(), FT2, true);
			getFSC(FT1, FT2, fsc_unmasked);

			const MultidimArray<RFLOAT> *Imask_ptr = NULL;
			MultidimArray<RFLOAT> body_mask_view; // full-grid view of a compactly stored body mask (I102)
			if (mymodel.nr_bodies > 1)
			{
				Imask_ptr = &mymodel.bodyMaskFull(ibody, body_mask_view);
			}
			else
			{
				if (cached_fsc_mask_fn != fn_mask || MULTIDIM_SIZE(cached_fsc_mask) == 0)
				{
					Image<RFLOAT> Imask_tmp;
					Imask_tmp.read(fn_mask);
					Imask_tmp().setXmippOrigin();
					cached_fsc_mask.moveFrom(Imask_tmp());
					cached_fsc_mask_fn = fn_mask;
				}
				Imask_ptr = &cached_fsc_mask;
			}
			const MultidimArray<RFLOAT> &Imask_arr = *Imask_ptr;
			if (!Iunreg1().sameShape(Imask_arr) || !Iunreg2().sameShape(Imask_arr))
				REPORT_ERROR("MlOptimiserMpi::reconstructUnregularisedMapAndCalculateSolventCorrectedFSC: mask shape mismatch");

			{
				RFLOAT *u1_p = MULTIDIM_ARRAY(Iunreg1());
				RFLOAT *u2_p = MULTIDIM_ARRAY(Iunreg2());
				const RFLOAT *m_p = MULTIDIM_ARRAY(Imask_arr);
				const long int nsz = MULTIDIM_SIZE(Iunreg1());
				#pragma omp parallel for schedule(static) num_threads(nr_threads) if(nsz > 262144)
				for (long int n = 0; n < nsz; n++)
				{
					const RFLOAT mv = m_p[n];
					u1_p[n] *= mv;
					u2_p[n] *= mv;
				}
			}
			fsc_transformer.FourierTransform(Iunreg1(), FT_m1, true);
			fsc_transformer.FourierTransform(Iunreg2(), FT_m2, false);
			getFSC(FT_m1, FT_m2, fsc_masked);
			FT_m2.clear();
			FT_m1.clear();

			// Check at which resolution shell the FSC drops below 0.8
			int randomize_at = -1;
			FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fsc_unmasked)
			{
				if (i > 0 && DIRECT_A1D_ELEM(fsc_unmasked, i) < 0.8)
				{
					randomize_at = i;
					break;
				}
			}
			if (randomize_at > 0)
			{
				if (verb > 0)
				{
					std::cout.width(35); std::cout << std::left << "  + randomize phases beyond: "; std::cout << XSIZE(Iunreg1())* mymodel.pixel_size / randomize_at << " Angstroms" << std::endl;
				}
				RandomStream rng(random_seed, RANDOM_PHASES, iter);
				randomizePhasesBeyondFourier(FT1, randomize_at, &rng);
				randomizePhasesBeyondFourier(FT2, randomize_at, &rng);
				fsc_transformer.inverseFourierTransform(FT1, Iunreg1());
				FT1.clear();
				fsc_transformer.inverseFourierTransform(FT2, Iunreg2());
				FT2.clear();

				// Mask randomized phases maps and calculate fsc_random_masked
				{
					RFLOAT *u1_p = MULTIDIM_ARRAY(Iunreg1());
					RFLOAT *u2_p = MULTIDIM_ARRAY(Iunreg2());
					const RFLOAT *m_p = MULTIDIM_ARRAY(Imask_arr);
					const long int nsz = MULTIDIM_SIZE(Iunreg1());
					#pragma omp parallel for schedule(static) num_threads(nr_threads) if(nsz > 262144)
					for (long int n = 0; n < nsz; n++)
					{
						const RFLOAT mv = m_p[n];
						u1_p[n] *= mv;
						u2_p[n] *= mv;
					}
				}
				fsc_transformer.FourierTransform(Iunreg1(), FT_m1, true);
				fsc_transformer.FourierTransform(Iunreg2(), FT_m2, false);
				getFSC(FT_m1, FT_m2, fsc_random_masked);
				FT_m2.clear();
				FT_m1.clear();

				// Now that we have fsc_masked and fsc_random_masked, calculate fsc_true according to Richard's formula
				// FSC_true = FSC_t - FSC_n / ( )
				fsc_true.resize(fsc_masked);
				FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fsc_true)
				{
					// 29jan2015: let's move this 2 shells upwards, because of small artefacts near the resolution of randomisation!
					if (i < randomize_at + 2)
					{
						DIRECT_A1D_ELEM(fsc_true, i) = DIRECT_A1D_ELEM(fsc_masked, i);
					}
					else
					{
						RFLOAT fsct = DIRECT_A1D_ELEM(fsc_masked, i);
						RFLOAT fscn = DIRECT_A1D_ELEM(fsc_random_masked, i);
						if (fscn > fsct)
							DIRECT_A1D_ELEM(fsc_true, i) = 0.;
						else
							DIRECT_A1D_ELEM(fsc_true, i) = (fsct - fscn) / (1. - fscn);
					}
				}
				mymodel.fsc_halves_class[ibody] = fsc_true;
			}
			else
			{
				std::cerr << " WARNING: FSC curve between unmasked maps never drops below 0.8. Using unmasked FSC as FSC_true... "<<std::endl;
				std::cerr << " WARNING: This message should go away during the later stages of refinement!" << std::endl;

				mymodel.fsc_halves_class[ibody] = fsc_unmasked;
			}

			// Set fsc_halves_class explicitly to zero beyond the current_size
			for (int idx = mymodel.current_size / 2 + 1; idx < MULTIDIM_SIZE(mymodel.fsc_halves_class[ibody]); idx++)
				DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], idx) = 0.;

		}

	} // end loop over all bodies

	// Ensure all follower non-blocking MPI_Isend transfers complete before releasing buffers or broadcasting FSCs
	pending_sends.waitAll();

	// Live =2 self-check: flush async _unfil.mrc writes and cross-check pipelined half-maps & FSCs
	// against synchronous disk readback and fresh FSC computation on leader.
	if (mstep_pipe == 2 && do_split_random_halves && mymodel.ref_dim == 3)
	{
		if (use_async_unfil_mpi)
			i49w::flush();
		MPI_Barrier(MPI_COMM_WORLD);
		if (node->rank == 0)
		{
			for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
			{
				if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
					continue;
				FileName fn_root1, fn_root2;
				if (iter > -1)
					fn_root1.compose(fn_out + "_it", iter, "", 3);
				else
					fn_root1 = fn_out;
				if (mymodel.nr_bodies > 1)
				{
					fn_root2.compose(fn_root1 + "_half2_body", ibody + 1, "", 3);
					fn_root1.compose(fn_root1 + "_half1_body", ibody + 1, "", 3);
				}
				else
				{
					fn_root2.compose(fn_root1 + "_half2_class", 1, "", 3);
					fn_root1.compose(fn_root1 + "_half1_class", 1, "", 3);
				}
				Image<RFLOAT> Idisk1, Idisk2;
				Idisk1.read(fn_root1 + "_unfil.mrc");
				Idisk2.read(fn_root2 + "_unfil.mrc");
				Idisk1().setXmippOrigin();
				Idisk2().setXmippOrigin();

				double map_rel_err = 0.0;
				for (const auto &sv : pipe_chk_saves)
				{
					if (sv.ibody != ibody) continue;
					const size_t nv1 = (size_t)MULTIDIM_SIZE(Idisk1());
					const size_t nv2 = (size_t)MULTIDIM_SIZE(Idisk2());
					if (sv.fbuf1.size() != nv1 || sv.fbuf2.size() != nv2)
						REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: _unfil.mrc half-map size mismatch on body " + integerToString(ibody + 1));
					auto cmpMap = [&](const std::vector<float> &fb, const MultidimArray<RFLOAT> &dm) -> double {
						const RFLOAT *dp = MULTIDIM_ARRAY(dm);
						double max_d = 0.0, max_r = 0.0;
						for (size_t i = 0; i < fb.size(); i++)
						{
							const double vp = (double)fb[i];
							const double vd = (double)dp[i];
							if (!std::isfinite(vp) || !std::isfinite(vd))
								REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: non-finite voxel in half-map check on body " + integerToString(ibody + 1));
							max_d = std::max(max_d, std::fabs(vp - vd));
							max_r = std::max(max_r, std::fabs(vd));
						}
						return (max_r > 0.0) ? (max_d / max_r) : max_d;
					};
					map_rel_err = std::max(cmpMap(sv.fbuf1, Idisk1()), cmpMap(sv.fbuf2, Idisk2()));
				}
				if (!std::isfinite(map_rel_err) || map_rel_err > 1e-6)
					REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: half-map rel_err=" + std::to_string(map_rel_err) + " on body " + integerToString(ibody + 1));

				// Synchronous fresh FSC computation from disk half-maps
				FourierTransformer sync_tf;
				MultidimArray<RFLOAT> sf_unm, sf_msk, sf_rnd, sf_true, sf_ref;
				MultidimArray<Complex> sFT1, sFT2, sFTm1, sFTm2;
				sync_tf.FourierTransform(Idisk1(), sFT1, true);
				sync_tf.FourierTransform(Idisk2(), sFT2, true);
				getFSC(sFT1, sFT2, sf_unm);

				MultidimArray<RFLOAT> sync_mask_view;
				const MultidimArray<RFLOAT> &sMask = (mymodel.nr_bodies > 1)
					? mymodel.bodyMaskFull(ibody, sync_mask_view)
					: cached_fsc_mask;
				const long int nsz = MULTIDIM_SIZE(Idisk1());
				for (long int n = 0; n < nsz; n++)
				{
					const RFLOAT mv = DIRECT_MULTIDIM_ELEM(sMask, n);
					DIRECT_MULTIDIM_ELEM(Idisk1(), n) *= mv;
					DIRECT_MULTIDIM_ELEM(Idisk2(), n) *= mv;
				}
				sync_tf.FourierTransform(Idisk1(), sFTm1, true);
				sync_tf.FourierTransform(Idisk2(), sFTm2, false);
				getFSC(sFTm1, sFTm2, sf_msk);
				int s_rand_at = -1;
				FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(sf_unm)
				{
					if (i > 0 && DIRECT_A1D_ELEM(sf_unm, i) < 0.8) { s_rand_at = i; break; }
				}
				if (s_rand_at > 0)
				{
					RandomStream srng(random_seed, RANDOM_PHASES, iter);
					randomizePhasesBeyondFourier(sFT1, s_rand_at, &srng);
					randomizePhasesBeyondFourier(sFT2, s_rand_at, &srng);
					sync_tf.inverseFourierTransform(sFT1, Idisk1());
					sync_tf.inverseFourierTransform(sFT2, Idisk2());
					for (long int n = 0; n < nsz; n++)
					{
						const RFLOAT mv = DIRECT_MULTIDIM_ELEM(sMask, n);
						DIRECT_MULTIDIM_ELEM(Idisk1(), n) *= mv;
						DIRECT_MULTIDIM_ELEM(Idisk2(), n) *= mv;
					}
					sync_tf.FourierTransform(Idisk1(), sFTm1, true);
					sync_tf.FourierTransform(Idisk2(), sFTm2, false);
					getFSC(sFTm1, sFTm2, sf_rnd);
					sf_true.resize(sf_msk);
					FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(sf_true)
					{
						if (i < s_rand_at + 2)
							DIRECT_A1D_ELEM(sf_true, i) = DIRECT_A1D_ELEM(sf_msk, i);
						else
						{
							RFLOAT fsct = DIRECT_A1D_ELEM(sf_msk, i);
							RFLOAT fscn = DIRECT_A1D_ELEM(sf_rnd, i);
							DIRECT_A1D_ELEM(sf_true, i) = (fscn > fsct) ? (RFLOAT)0. : (fsct - fscn) / ((RFLOAT)1. - fscn);
						}
					}
					sf_ref = sf_true;
				}
				else
				{
					sf_ref = sf_unm;
				}
				for (int idx = mymodel.current_size / 2 + 1; idx < MULTIDIM_SIZE(sf_ref); idx++)
					DIRECT_A1D_ELEM(sf_ref, idx) = 0.;

				if (!sf_ref.sameShape(mymodel.fsc_halves_class[ibody]))
					REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: FSC shape mismatch on body " + integerToString(ibody + 1));
				double fsc_max_d = 0.0, fsc_max_r = 0.0;
				const long int nf = (long int)MULTIDIM_SIZE(sf_ref);
				for (long int i = 0; i < nf; i++)
				{
					const double vp = (double)DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], i);
					const double vs = (double)DIRECT_A1D_ELEM(sf_ref, i);
					if (!std::isfinite(vp) || !std::isfinite(vs))
						REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: non-finite FSC entry on body " + integerToString(ibody + 1));
					fsc_max_d = std::max(fsc_max_d, std::fabs(vp - vs));
					fsc_max_r = std::max(fsc_max_r, std::fabs(vs));
				}
				const double fsc_rel_err = (fsc_max_r > 0.0) ? (fsc_max_d / fsc_max_r) : fsc_max_d;
				if (!std::isfinite(fsc_rel_err) || fsc_rel_err > 1e-6)
					REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: FSC rel_err=" + std::to_string(fsc_rel_err) + " on body " + integerToString(ibody + 1));
				std::cout << " [RELION_MULTIBODY_MSTEP_PIPE=2] FSC PASS (iter=" << iter << ", body=" << (ibody + 1)
				          << ", map_rel_err=" << map_rel_err << ", fsc_rel_err=" << fsc_rel_err << ")" << std::endl;
			}
		}
	}

	// Now the leader sends all computed FSC curves to everyone else
	for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
	{
		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;
		node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.fsc_halves_class[ibody]), MULTIDIM_SIZE(mymodel.fsc_halves_class[ibody]), MY_MPI_DOUBLE, 0, MPI_COMM_WORLD);
	}
}

void MlOptimiserMpi::writeTemporaryDataAndWeightArrays()
{
	const int nr_recons = (mymodel.nr_bodies > 1) ? mymodel.nr_bodies : mymodel.nr_classes;
	temp_recon_root_half1.assign(nr_recons, "");
	temp_recon_root_half2.assign(nr_recons, "");

	// Determine per-(ith_recons, ihalf) whether temporary _data_real/_data_imag/_weight.mrc
	// can safely be staged on local fn_scratch instead of NAS fn_out.
	// Permanent _unfil.mrc is ALWAYS written to fn_out.
	FileName scratch_base = "";
	int leader_pid = 0;
	if (node->isLeader())
		leader_pid = (int)getpid();
	MPI_Bcast(&leader_pid, 1, MPI_INT, 0, MPI_COMM_WORLD);

	bool try_scratch = false;
#ifndef DEBUG_RECONSTRUCTION
	if (!do_keep_debug_reconstruct_files && fn_scratch != "")
	{
		try_scratch = true;
		scratch_base = fn_scratch;
		if (scratch_base[scratch_base.length() - 1] != '/')
			scratch_base += '/';
		if (mydata.fn_scratch != "" && exists(mydata.fn_scratch))
			scratch_base = mydata.fn_scratch;
	}
#endif

	std::vector<int> use_scratch_h1(nr_recons, 0), use_scratch_h2(nr_recons, 0);
	if (try_scratch)
	{
		// Discover host IDs across MPI_COMM_WORLD via MPI_COMM_TYPE_SHARED
		MPI_Comm shm_comm;
		MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, node->rank, MPI_INFO_NULL, &shm_comm);
		int shm_rank = 0;
		MPI_Comm_rank(shm_comm, &shm_rank);
		int my_host_id = (shm_rank == 0) ? node->rank : 0;
		MPI_Bcast(&my_host_id, 1, MPI_INT, 0, shm_comm);
		MPI_Comm_free(&shm_comm);

		std::vector<int> host_ids(node->size, -1);
		MPI_Allgather(&my_host_id, 1, MPI_INT, host_ids.data(), 1, MPI_INT, MPI_COMM_WORLD);

		// Compute per-reconstruction temp bytes on rank 1 (and broadcast)
		unsigned long long bytes_per_recon_half = 0;
		if (node->rank == 1 && !wsum_model.BPref.empty())
			bytes_per_recon_half = (unsigned long long)MULTIDIM_SIZE(wsum_model.BPref[0].data) * 3ULL * (unsigned long long)sizeof(float) + 4096ULL;
		MPI_Bcast(&bytes_per_recon_half, 1, MPI_UNSIGNED_LONG_LONG, 1, MPI_COMM_WORLD);

		// Count active recons and verify per-host free scratch space
		unsigned long long my_host_req_bytes = 0;
		for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
		{
			for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
			{
				if (mymodel.pdf_class[iclass] <= 0.)
					continue;
				const int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;
				const int reader1 = (do_split_random_halves)
					? (2 * (ith_recons % ((node->size - 1) / 2)) + 1)
					: (ith_recons % (node->size - 1) + 1);
				if (1 < node->size && reader1 < node->size && host_ids[1] == host_ids[reader1] && host_ids[1] == my_host_id)
					my_host_req_bytes += bytes_per_recon_half;
				if (do_split_random_halves && 2 < node->size)
				{
					const int reader2 = 2 * (ith_recons % ((node->size - 1) / 2)) + 2;
					if (reader2 < node->size && host_ids[2] == host_ids[reader2] && host_ids[2] == my_host_id)
						my_host_req_bytes += bytes_per_recon_half;
				}
			}
		}

		int my_scratch_ok = 0;
		if (::access(scratch_base.c_str(), W_OK | R_OK | X_OK) == 0)
		{
			struct statvfs vfs;
			if (statvfs(scratch_base.c_str(), &vfs) == 0)
			{
				const unsigned long long bsz = (vfs.f_frsize > 0) ? (unsigned long long)vfs.f_frsize : (unsigned long long)vfs.f_bsize;
				const unsigned long long avail = (unsigned long long)vfs.f_bavail * bsz;
				if (avail > my_host_req_bytes + (512ULL << 20))
					my_scratch_ok = 1;
			}
		}

		std::vector<int> rank_scratch_ok(node->size, 0);
		MPI_Allgather(&my_scratch_ok, 1, MPI_INT, rank_scratch_ok.data(), 1, MPI_INT, MPI_COMM_WORLD);

		for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
		{
			for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
			{
				if (mymodel.pdf_class[iclass] <= 0.)
					continue;
				const int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;
				const int reader1 = (do_split_random_halves)
					? (2 * (ith_recons % ((node->size - 1) / 2)) + 1)
					: (ith_recons % (node->size - 1) + 1);
				if (1 < node->size && reader1 < node->size
					&& host_ids[1] == host_ids[reader1]
					&& rank_scratch_ok[1] && rank_scratch_ok[reader1])
					use_scratch_h1[ith_recons] = 1;

				if (do_split_random_halves && 2 < node->size)
				{
					const int reader2 = 2 * (ith_recons % ((node->size - 1) / 2)) + 2;
					if (reader2 < node->size
						&& host_ids[2] == host_ids[reader2]
						&& rank_scratch_ok[2] && rank_scratch_ok[reader2])
						use_scratch_h2[ith_recons] = 1;
				}
			}
		}
	}

	// Build deterministic job-unique prefix on scratch for any eligible (ith_recons, ihalf)
	FileName fn_out_sanitized = fn_out;
	fn_out_sanitized.replaceAllSubstrings("/", "_");
	for (int ith_recons = 0; ith_recons < nr_recons; ith_recons++)
	{
		for (int ihalf = 1; ihalf <= 2; ihalf++)
		{
			const bool use_scr = (ihalf == 1) ? (use_scratch_h1[ith_recons] != 0) : (use_scratch_h2[ith_recons] != 0);
			FileName fn_root;
			if (use_scr)
			{
				fn_root = scratch_base + "relion_tmprecon_" + fn_out_sanitized + "_pid" + integerToString(leader_pid) + "_half" + integerToString(ihalf);
			}
			else
			{
#ifdef DEBUG_RECONSTRUCTION
				fn_root = fn_out + "_it" + integerToString(iter, 3) + "_half" + integerToString(ihalf);
#else
				fn_root = fn_out + "_half" + integerToString(ihalf);
#endif
			}
			FileName fn_full;
			if (mymodel.nr_bodies > 1)
				fn_full.compose(fn_root + "_body", ith_recons + 1, "", 3);
			else
				fn_full.compose(fn_root + "_class", ith_recons + 1, "", 3);
			if (ihalf == 1)
				temp_recon_root_half1[ith_recons] = fn_full;
			else
				temp_recon_root_half2[ith_recons] = fn_full;
		}
	}

	if ( (node->rank == 1 || (do_split_random_halves && node->rank == 2) ) )
	{
		Image<RFLOAT> It;
		const int ihalf = node->rank;

		// Write out temporary arrays for all classes
		for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
		{
			if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
				continue;
			for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
			{
				int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;
				const FileName &fn_tmp = (ihalf == 1) ? temp_recon_root_half1[ith_recons] : temp_recon_root_half2[ith_recons];

				if (mymodel.pdf_class[iclass] > 0.)
				{
					It().resize(wsum_model.BPref[ith_recons].data);
					const long int ntot = (long int)MULTIDIM_SIZE(It());
					RFLOAT *dst = MULTIDIM_ARRAY(It());
					const Complex *src = MULTIDIM_ARRAY(wsum_model.BPref[ith_recons].data);
					#pragma omp parallel for num_threads(nr_threads) schedule(static)
					for (long int n = 0; n < ntot; n++)
						dst[n] = src[n].real;
					It.write(fn_tmp + "_data_real.mrc");

					#pragma omp parallel for num_threads(nr_threads) schedule(static)
					for (long int n = 0; n < ntot; n++)
						dst[n] = src[n].imag;
					It.write(fn_tmp + "_data_imag.mrc");

					It() = wsum_model.BPref[ith_recons].weight;
					It.write(fn_tmp + "_weight.mrc");
				}
			}
		}
	}

	MPI_Barrier(MPI_COMM_WORLD);
}

void MlOptimiserMpi::readTemporaryDataAndWeightArraysAndReconstruct(int iclass, int ihalf)
{
	MultidimArray<RFLOAT> dummy;
	Image<RFLOAT> Iunreg, Itmp;

	// Permanent _unfil.mrc destination ALWAYS points to fn_out (project directory)
#ifdef DEBUG_RECONSTRUCTION
	FileName fn_out_root = fn_out + "_it" + integerToString(iter, 3) + "_half" + integerToString(node->rank);
#else
	FileName fn_out_root = fn_out + "_half" + integerToString(ihalf);
#endif
	if (mymodel.nr_bodies > 1)
		fn_out_root.compose(fn_out_root + "_body", iclass + 1, "", 3);
	else
		fn_out_root.compose(fn_out_root + "_class", iclass + 1, "", 3);

	// Temporary array source (local scratch when staged there, else fn_out_root)
	FileName fn_temp_root = fn_out_root;
	if (ihalf == 1 && iclass < (int)temp_recon_root_half1.size() && !temp_recon_root_half1[iclass].empty())
		fn_temp_root = temp_recon_root_half1[iclass];
	else if (ihalf == 2 && iclass < (int)temp_recon_root_half2.size() && !temp_recon_root_half2[iclass].empty())
		fn_temp_root = temp_recon_root_half2[iclass];

	struct TempCleanupGuard
	{
		FileName root;
		bool active;
		~TempCleanupGuard()
		{
			if (active)
			{
				remove((root + "_data_real.mrc").c_str());
				remove((root + "_data_imag.mrc").c_str());
				remove((root + "_weight.mrc").c_str());
			}
		}
	};
#ifdef DEBUG_RECONSTRUCTION
	const bool do_cleanup = false;
#else
	const bool do_cleanup = !do_keep_debug_reconstruct_files;
#endif
	TempCleanupGuard cleanup_guard{fn_temp_root, do_cleanup};

	// Read temporary arrays back in
	Itmp.read(fn_temp_root + "_data_real.mrc");
	Itmp().setXmippOrigin();
	Itmp().xinit = 0;
	if (!Itmp().sameShape(wsum_model.BPref[iclass].data))
	{
		wsum_model.BPref[iclass].data.printShape(std::cerr);
		Itmp().printShape(std::cerr);
		REPORT_ERROR("Incompatible size of " + fn_temp_root + "_data_real.mrc");
	}
	{
		const long int ntot = (long int)MULTIDIM_SIZE(Itmp());
		const RFLOAT *src = MULTIDIM_ARRAY(Itmp());
		Complex *dst = MULTIDIM_ARRAY(wsum_model.BPref[iclass].data);
		#pragma omp parallel for num_threads(nr_threads) schedule(static)
		for (long int n = 0; n < ntot; n++)
			dst[n].real = src[n];
	}

	Itmp.read(fn_temp_root + "_data_imag.mrc");
	Itmp().setXmippOrigin();
	Itmp().xinit = 0;
	if (!Itmp().sameShape(wsum_model.BPref[iclass].data))
	{
		wsum_model.BPref[iclass].data.printShape(std::cerr);
		Itmp().printShape(std::cerr);
		REPORT_ERROR("Incompatible size of " + fn_temp_root + "_data_imag.mrc");
	}
	{
		const long int ntot = (long int)MULTIDIM_SIZE(Itmp());
		const RFLOAT *src = MULTIDIM_ARRAY(Itmp());
		Complex *dst = MULTIDIM_ARRAY(wsum_model.BPref[iclass].data);
		#pragma omp parallel for num_threads(nr_threads) schedule(static)
		for (long int n = 0; n < ntot; n++)
			dst[n].imag = src[n];
	}

	Itmp.read(fn_temp_root + "_weight.mrc");
	Itmp().setXmippOrigin();
	Itmp().xinit = 0;
	if (!Itmp().sameShape(wsum_model.BPref[iclass].weight))
	{
		wsum_model.BPref[iclass].weight.printShape(std::cerr);
		Itmp().printShape(std::cerr);
		REPORT_ERROR("Incompatible size of " + fn_temp_root + "_weight.mrc");
	}
	{
		const long int ntot = (long int)MULTIDIM_SIZE(Itmp());
		const RFLOAT *src = MULTIDIM_ARRAY(Itmp());
		RFLOAT *dst = MULTIDIM_ARRAY(wsum_model.BPref[iclass].weight);
		#pragma omp parallel for num_threads(nr_threads) schedule(static)
		for (long int n = 0; n < ntot; n++)
			dst[n] = src[n];
	}

	// Remove temporary arrays immediately after loading into RAM to free scratch space early
	if (cleanup_guard.active)
	{
		remove((fn_temp_root + "_data_real.mrc").c_str());
		remove((fn_temp_root + "_data_imag.mrc").c_str());
		remove((fn_temp_root + "_weight.mrc").c_str());
		cleanup_guard.active = false;
	}

	// Now perform the unregularized reconstruction
	{
		const bool use_gpu_recon = (do_gpu && !gpuDevices.empty());
		const int recon_dev = use_gpu_recon
				? ((node->rank > 0) ? gpuDevices[(size_t)(node->rank - 1) % gpuDevices.size()] : gpuDevices[0])
				: 0;
		wsum_model.BPref[iclass].reconstruct(Iunreg(), gridding_nr_iter, false, dummy, 1., 1., -1, false, 0,
		                                     use_gpu_recon, recon_dev, requested_free_gpu_memory);
	}

	if (mymodel.nr_bodies > 1)
	{
		// 19may2015 translate the reconstruction back to its C.O.M.
		selfTranslate(Iunreg(), mymodel.com_bodies[iclass], DONT_WRAP);
	}
	else if (do_focused_center_pivot && focusedComIsNonZero())
	{
		Iunreg().setXmippOrigin();
		selfTranslate(Iunreg(), focused_com, DONT_WRAP);
	}

	// Update header information
	Iunreg.setStatisticsInHeader();
	Iunreg.setSamplingRateInHeader(mymodel.pixel_size);
	// And write the resulting permanent unfiltered model to project directory (fn_out_root)
	Iunreg.write(fn_out_root + "_unfil.mrc");
}

void MlOptimiserMpi::compareTwoHalves()
{
#ifdef DEBUG
	std::cerr << "MlOptimiserMpi::compareTwoHalves: Entering " << std::endl;
#endif

	if (!do_split_random_halves)
		REPORT_ERROR("ERROR: you should not be in MlOptimiserMpi::compareTwoHalves if !do_split_random_halves");

	if (mymodel.nr_classes > 1)
		REPORT_ERROR("ERROR: you should not be in MlOptimiserMpi::compareTwoHalves if mymodel.nr_classes > 1");

	// Only do gold-standard FSC comparisons for single-class refinements
	// TODO: Rank 0 and 1 do all bodies sequentially here... That parallelisation could be improved...
	for (int ibody = 0; ibody< mymodel.nr_bodies; ibody++ )
	{
		if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		// The first two followers calculate the sum of the downsampled average of all bodies
		if (node->rank == 1 || node->rank == 2)
		{
			MultidimArray<Complex > avg1;
			if (do_grad)
			{
				MultidimArray<RFLOAT> dummy;
				Projector PPref(mymodel.ori_size, mymodel.interpolator, 1, mymodel.r_min_nn, mymodel.data_dim);
				PPref.computeFourierTransformMap(mymodel.Iref[ibody], dummy, wsum_model.BPref[ibody].r_max*2, 1, false);
				avg1 = PPref.data;
			} else
				wsum_model.BPref[ibody].getDownsampledAverage(avg1);

//#define DEBUG_FSC
#ifdef DEBUG_FSC
			MultidimArray<Complex > avg;
			MultidimArray<RFLOAT> Mavg;
			if (mymodel.ref_dim == 2)
				Mavg.resize(mymodel.ori_size, mymodel.ori_size);
			else
				Mavg.resize(mymodel.ori_size, mymodel.ori_size, mymodel.ori_size);

			FourierTransformer transformer_debug;
			transformer_debug.setReal(Mavg);
			transformer_debug.getFourierAlias(avg);
			wsum_model.BPref[0].decenter(avg1, avg, wsum_model.BPref[0].r_max * wsum_model.BPref[0].r_max);
			transformer_debug.inverseFourierTransform();
			FileName fnt;
			fnt.compose("downsampled_avg_half",node->rank,"spi");
			Image<RFLOAT> It;
			CenterFFT(Mavg, true);
			It()=Mavg;
			It.write(fnt);
#endif

			if (node->rank == 2)
			{
				// The second follower sends its average to the first follower
				node->relion_MPI_Send(MULTIDIM_ARRAY(avg1), 2*MULTIDIM_SIZE(avg1), MY_MPI_DOUBLE, 1, MPITAG_IMAGE, MPI_COMM_WORLD);
			}
			else if (node->rank == 1)
			{

				if (mymodel.nr_bodies > 1)
					std::cout << " Calculating gold-standard FSC for " << ibody+1 << "th body ..."<< std::endl;
				else
					std::cout << " Calculating gold-standard FSC ..."<< std::endl;
				// The first follower receives the average from the second follower and calculates the FSC between them
				MPI_Status status;
				MultidimArray<Complex > avg2;
				avg2.resize(avg1);
				node->relion_MPI_Recv(MULTIDIM_ARRAY(avg2), 2*MULTIDIM_SIZE(avg2), MY_MPI_DOUBLE, 2, MPITAG_IMAGE, MPI_COMM_WORLD, status);
				wsum_model.BPref[ibody].calculateDownSampledFourierShellCorrelation(avg1, avg2, mymodel.fsc_halves_class[ibody]);
			}

		}

		// Now follower 1 sends the fsc curve to everyone else
		node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.fsc_halves_class[ibody]), MULTIDIM_SIZE(mymodel.fsc_halves_class[ibody]), MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);

	} // end loop over bodies

#ifdef DEBUG
	std::cerr << "MlOptimiserMpi::compareTwoHalves: done" << std::endl;
#endif
}

void MlOptimiserMpi::calculateExpectedAngularErrors(long int my_first_part_id, long int my_last_part_id)
{
	MPI_Status status;
	int first_follower = 1;
	int my_nr_images, length_fn_ctf;

	if (node->isLeader())
	{
		// Leader sends metadata (but not imagedata) for first 100 particles to first_follower (for calculateExpectedAngularErrors)
		MlOptimiser::getMetaAndImageDataSubset(my_first_part_id, my_last_part_id, false);
		my_nr_images = YSIZE(exp_metadata);
		node->relion_MPI_Send(&my_nr_images, 1, MPI_INT, first_follower, MPITAG_JOB_REQUEST, MPI_COMM_WORLD);
		node->relion_MPI_Send(MULTIDIM_ARRAY(exp_metadata), MULTIDIM_SIZE(exp_metadata), MY_MPI_DOUBLE, first_follower, MPITAG_METADATA, MPI_COMM_WORLD);
		// Also send exp_fn_ctfs if necessary
		length_fn_ctf = exp_fn_ctf.length() + 1; // +1 to include \0 at the end of the string
		node->relion_MPI_Send(&length_fn_ctf, 1, MPI_INT, first_follower, MPITAG_JOB_REQUEST, MPI_COMM_WORLD);
		if (length_fn_ctf > 1)
			node->relion_MPI_Send((void*)exp_fn_ctf.c_str(), length_fn_ctf, MPI_CHAR, first_follower, MPITAG_METADATA, MPI_COMM_WORLD);
	}
	else if (node->rank == first_follower)
	{
		// Follower has to receive all metadata from the leader!
		node->relion_MPI_Recv(&my_nr_images, 1, MPI_INT, 0, MPITAG_JOB_REQUEST, MPI_COMM_WORLD, status);
		exp_metadata.resize(my_nr_images, METADATA_LINE_LENGTH_BEFORE_BODIES + (mymodel.nr_bodies) * METADATA_NR_BODY_PARAMS);
		node->relion_MPI_Recv(MULTIDIM_ARRAY(exp_metadata), MULTIDIM_SIZE(exp_metadata), MY_MPI_DOUBLE, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
		node->relion_MPI_Recv(&length_fn_ctf, 1, MPI_INT, 0, MPITAG_JOB_REQUEST, MPI_COMM_WORLD, status);
		if (length_fn_ctf > 1)
		{
			char* rec_buf2;
			rec_buf2 = (char *) malloc(length_fn_ctf);
			node->relion_MPI_Recv(rec_buf2, length_fn_ctf, MPI_CHAR, 0, MPITAG_METADATA, MPI_COMM_WORLD, status);
			exp_fn_ctf = rec_buf2;
			free(rec_buf2);
		}
		MlOptimiser::calculateExpectedAngularErrors(my_first_part_id, my_last_part_id);
	}

	// The reconstructing follower Bcast acc_rottilt, acc_psi, acc_trans to all other nodes!
	node->relion_MPI_Bcast(&acc_rot, 1, MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&acc_trans, 1, MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
	// Also Bcast full per-body/class vectors, e.g. for synching body fixing logic during multibody refinement
	node->relion_MPI_Bcast(&mymodel.acc_rot[0], mymodel.acc_rot.size(), MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
	node->relion_MPI_Bcast(&mymodel.acc_trans[0], mymodel.acc_trans.size(), MY_MPI_DOUBLE, first_follower, MPI_COMM_WORLD);
}

void MlOptimiserMpi::updateAngularSamplingGrad(long int my_first_part_id, long int my_last_part_id, bool myverb)
{
	if (mymodel.ref_dim != 3)
		REPORT_ERROR("MlOptimiser::updateAngularSamplingGrad should only be called for 3D reconstruction");

	if (grad_suspended_finer_sampling_iter > 0)
		grad_suspended_finer_sampling_iter --;
	else
	{
		int current_healpix_order, new_healpix_order;
		current_healpix_order = new_healpix_order = sampling.healpix_order;

		RFLOAT current_offset_step, new_offset_step;
		current_offset_step = new_offset_step = sampling.offset_step;

		if (iter == 1)
		{
			new_healpix_order = sampling.healpix_order_ori;
			new_offset_step = sampling.offset_step_ori;
		}

		if (grad_suspended_local_searches_iter < 0) // If transition to local searches has not started
		{
			if (nr_iter_wo_resol_gain >= 2)
			{
				// DETERMINE ORIENTATIONAL SAMPLING -------------------------------------------------------------------

				calculateExpectedAngularErrors(my_first_part_id, my_last_part_id);

				RFLOAT min_angle_step = (iter == 1 && do_firstiter_cc) ?
				                        360. / CEIL(PI * particle_diameter * mymodel.current_resolution) : acc_rot;

				current_healpix_order = sampling.healpix_order;
				sampling.healpix_order++;
				if (sampling.getAngularSampling(adaptive_oversampling) < 0.9 * min_angle_step)
					sampling.healpix_order--;

				new_healpix_order = sampling.healpix_order;
				sampling.healpix_order = current_healpix_order;

				// DETERMINE TRANSLATIONAL SAMPLING -------------------------------------------------------------------

				// Stay a bit on the safe side: 90% of estimated accuracy
				RFLOAT min_offset_step = 0.9 * acc_trans * std::pow(2., adaptive_oversampling);
				// Don't go coarser than the 95% of the offset_range (so at least 5 samplings are done)
				min_offset_step = XMIPP_MIN(min_offset_step, 0.95 * sampling.offset_range);
				new_offset_step = XMIPP_MAX(current_offset_step * 0.75, min_offset_step);
			}

			if (mymodel.orientational_prior_mode == NOPRIOR &&  // If still doing global sampling
			    grad_suspended_local_searches_iter < 0 && // If no transition to global searches has started
			    new_healpix_order >= autosampling_hporder_local_searches) // If transition to local searches should start
			{
				if (myverb)
					std::cout << "Auto-refine: Switch to local searches suspended for two iteration. " << std::endl;

				new_healpix_order = current_healpix_order;
				grad_suspended_local_searches_iter = 2;
			}
		}
		else // If transition to local searches has started
		{
			grad_suspended_local_searches_iter--;

			if (grad_suspended_local_searches_iter == 0)
				new_healpix_order = autosampling_hporder_local_searches;

			nr_iter_wo_resol_gain = 0;
		}

		// UPDATE SAMPLING -------------------------------------------------------------------------------------------

		// Increase subset size with orientational sampling
		if (current_healpix_order != new_healpix_order)
			auto_subset_size_order ++;

		if (current_healpix_order != new_healpix_order ||
		    current_offset_step != new_offset_step)
		{
			has_fine_enough_angular_sampling = false;

			// Jun08,2015 Shaoda & Sjors, Helical refinement
			RFLOAT new_helical_offset_step = sampling.helical_offset_step;
			if (mymodel.ref_dim == 3)
			{
				if (new_offset_step < new_helical_offset_step)
					new_helical_offset_step /= 2.;
			}

			// B. Use twice as fine angular sampling
			if (mymodel.ref_dim == 3)
			{
				RFLOAT new_psi_step = 360. / (6 * ROUND(std::pow(2., new_healpix_order + adaptive_oversampling)));

				// Set the new sampling in the sampling-object
				sampling.setOrientations(new_healpix_order, new_psi_step * std::pow(2., adaptive_oversampling));

				// Resize the pdf_direction arrays to the correct size and fill with an even distribution
				mymodel.initialisePdfDirection(sampling.NrDirections());

				// Also reset the nr_directions in wsum_model
				wsum_model.nr_directions = mymodel.nr_directions;

				// Also resize and initialise wsum_model.pdf_direction for each class!
				for (int iclass = 0; iclass < mymodel.nr_classes * mymodel.nr_bodies; iclass++)
					wsum_model.pdf_direction[iclass].initZeros(mymodel.nr_directions);

			} else if (mymodel.ref_dim == 2)
			{
				sampling.psi_step /= 2.;
			} else
				REPORT_ERROR("MlOptimiser::autoAdjustAngularSampling BUG: ref_dim should be two or three");

			// Jun08,2015 Shaoda & Sjors, Helical refinement
			bool do_local_searches_helical = ((do_auto_refine || do_auto_sampling) && (do_helical_refine) &&
			                                  (sampling.healpix_order >= autosampling_hporder_local_searches));

			sampling.setTranslations(
					new_offset_step,
					sampling.offset_range,
					do_local_searches_helical,
					(do_helical_refine) && (!ignore_helical_symmetry),
					new_helical_offset_step,
					helical_rise_initial,
					helical_twist_initial
			);

			// Reset smallest changes hidden variables
			smallest_changes_optimal_classes = 9999999;
			smallest_changes_optimal_offsets = 999.;
			smallest_changes_optimal_orientations = 999.;

			// If the angular sampling is smaller than autosampling_hporder_local_searches, then use local searches of +/- 6 times the angular sampling
			if (mymodel.ref_dim == 3 && new_healpix_order >= autosampling_hporder_local_searches)
			{
				RFLOAT new_rottilt_step = 360. / (6 * ROUND(std::pow(2., new_healpix_order + adaptive_oversampling)));
				// Switch ON local angular searches
				mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
				mymodel.sigma2_rot = mymodel.sigma2_psi = 2. * 2. * new_rottilt_step * new_rottilt_step;
				if (!(do_helical_refine && helical_keep_tilt_prior_fixed))
					mymodel.sigma2_tilt = mymodel.sigma2_rot;

				// Aug20,2015 - Shaoda, Helical refinement
				if ((do_helical_refine) && (!ignore_helical_symmetry))
					mymodel.sigma2_rot = getHelicalSigma2Rot(helical_rise_initial, helical_twist_initial,
					                                         sampling.helical_offset_step, new_rottilt_step,
					                                         mymodel.sigma2_rot);
			}

			// Reset iteration counter
			nr_iter_wo_resol_gain = 0;

			// Suspend finer sampling for a few iterations if no transition to local searches has started
			if (grad_suspended_local_searches_iter < 0)
				grad_suspended_finer_sampling_iter = 5;
		}
	}

	// PRINT OUT ---------------------------------------------------------------------------------------------

	if (myverb)
	{
		std::cout << " Auto-refine: Angular step= " << sampling.getAngularSampling(adaptive_oversampling) << " degrees; local searches= ";
		if (mymodel.orientational_prior_mode == NOPRIOR)
			std:: cout << "false" << std::endl;
		else
			std:: cout << "true" << std::endl;
		// Jun08,2015 Shaoda & Sjors, Helical refine
		if ( (do_helical_refine) && (!ignore_helical_symmetry) )
		{
			std::cout << " Auto-refine: Helical refinement... Local translational searches along helical axis= ";
			if ( (mymodel.ref_dim == 3) && (do_auto_refine || do_auto_sampling) && (sampling.healpix_order >= autosampling_hporder_local_searches) )
				std:: cout << "true" << std::endl;
			else
				std:: cout << "false" << std::endl;
		}
		std::cout << " Auto-refine: Offset search range= " << sampling.offset_range << " Angstroms; offset step= " << sampling.getTranslationalSampling(adaptive_oversampling) << " Angstroms";
		if ( (do_helical_refine) && (!ignore_helical_symmetry) )
			std::cout << "; offset step along helical axis= " << sampling.getHelicalTranslationalSampling(adaptive_oversampling) << " pixels";
		std::cout << std::endl;
	}
}

void MlOptimiserMpi::iterate()
{
#ifdef TIMING
	// MPI-specific timing stuff goes here...
	TIMING_MPIWAIT= timer.setNew("mpiWaitEndOfExpectation");
	TIMING_MPICOMBINEDISC= timer.setNew("mpiCombineThroughDisc");
	TIMING_MPICOMBINENETW= timer.setNew("mpiCombineThroughNetwork");
	TIMING_MPISLAVEWORK= timer.setNew("mpiFollowerWorking");
	TIMING_MPISLAVEWAIT1= timer.setNew("mpiFollowerWaiting1");
	TIMING_MPISLAVEWAIT2= timer.setNew("mpiFollowerWaiting2");
	TIMING_MPISLAVEWAIT3= timer.setNew("mpiFollowerWaiting3");
#endif

	// Launch threads etc.
	MlOptimiser::iterateSetup();

	// Per-host persistent Blush daemon lifecycle (strict job-GPU isolation via MPI_COMM_TYPE_SHARED)
	struct MpiBlushDaemonGuard
	{
		MPI_Comm shm_comm = MPI_COMM_NULL;
		int shm_rank = -1;
		bool active_owner = false;

		void init(MlOptimiserMpi *self)
		{
			if (!self->do_blush || self->do_external_reconstruct || self->gradient_refine)
				return;
			MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm_comm);
			int shm_size = 1;
			MPI_Comm_rank(shm_comm, &shm_rank);
			MPI_Comm_size(shm_comm, &shm_size);

			// Skip starting a daemon on a dedicated leader-only node that has no follower ranks
			int has_follower = self->node->isLeader() ? 0 : 1;
			int host_followers = 0;
			MPI_Allreduce(&has_follower, &host_followers, 1, MPI_INT, MPI_SUM, shm_comm);
			if (host_followers == 0)
			{
				MPI_Comm_free(&shm_comm);
				shm_comm = MPI_COMM_NULL;
				return;
			}

			// Gather union of gpuDevices assigned to this RELION job on this host
			int my_ngpu = (int)self->gpuDevices.size();
			std::vector<int> counts(shm_size, 0);
			MPI_Allgather(&my_ngpu, 1, MPI_INT, counts.data(), 1, MPI_INT, shm_comm);
			std::vector<int> displs(shm_size, 0);
			int total_gpus = 0;
			for (int r = 0; r < shm_size; r++)
			{
				displs[r] = total_gpus;
				total_gpus += counts[r];
			}
			std::vector<int> all_gpus((size_t)std::max(1, total_gpus), 0);
			if (total_gpus > 0)
			{
				MPI_Allgatherv(
						my_ngpu > 0 ? self->gpuDevices.data() : NULL, my_ngpu, MPI_INT,
						all_gpus.data(), counts.data(), displs.data(), MPI_INT, shm_comm);
			}
			std::vector<int> host_gpus;
			if (total_gpus > 0)
			{
				all_gpus.resize((size_t)total_gpus);
				std::sort(all_gpus.begin(), all_gpus.end());
				all_gpus.erase(std::unique(all_gpus.begin(), all_gpus.end()), all_gpus.end());
				host_gpus = all_gpus;
			}

			char sock_buf[128];
			std::memset(sock_buf, 0, sizeof(sock_buf));
			if (shm_rank == 0)
			{
				std::string host_blush_args;
				if (self->blush_model != "")
					host_blush_args += " -m " + self->blush_model;
				if (self->skip_spectral_trailing)
					host_blush_args += " --skip-spectral-trailing";
				if (!host_gpus.empty())
				{
					host_blush_args += " --gpu ";
					for (size_t gi = 0; gi < host_gpus.size(); gi++)
						host_blush_args += integerToString(host_gpus[gi]) + ",";
				}
				else
				{
					host_blush_args += " --gpu -1";
				}
				if (char *env_ba = getenv("RELION_BLUSH_ARGS"))
					host_blush_args += " " + std::string(env_ba);

				if (BlushDaemonClient::instance().startLocal(host_blush_args, self->verb))
				{
					active_owner = true;
					std::strncpy(sock_buf, BlushDaemonClient::instance().socketPath().c_str(), sizeof(sock_buf) - 1);
				}
			}
			MPI_Bcast(sock_buf, (int)sizeof(sock_buf), MPI_CHAR, 0, shm_comm);
			if (shm_rank != 0 && sock_buf[0] != '\0')
				BlushDaemonClient::instance().attach(std::string(sock_buf));
			MPI_Barrier(shm_comm);
		}

		void closeCollective()
		{
			if (shm_comm != MPI_COMM_NULL)
			{
				MPI_Barrier(shm_comm);
				BlushDaemonClient::instance().shutdown();
				active_owner = false;
				MPI_Comm_free(&shm_comm);
				shm_comm = MPI_COMM_NULL;
			}
		}

		~MpiBlushDaemonGuard()
		{
			// Emergency/exception teardown without MPI collectives to avoid deadlocks
			if (active_owner)
			{
				BlushDaemonClient::instance().shutdown();
				active_owner = false;
			}
		}
	} mpi_blush_guard;
	mpi_blush_guard.init(this);

	// Initialize the current resolution
	updateCurrentResolution();

	// Read-only consensus per-particle scale initialisation before Class3D iter 1 (NEVER calls expectation()!)
	if (do_per_particle_scale && do_per_particle_scale_consensus_init && iter == 0)
	{
		validateConsensusScaleInit();
		long int n_img = mydata.MDimg.numberOfObjects();
		MPI_Bcast(&n_img, 1, MPI_LONG, 0, MPI_COMM_WORLD);
		if (node->isLeader() && verb > 0)
			std::cout << " + Running read-only MPI consensus per-particle scale initialisation on " << n_img
			          << " particles against initial 3D reference (will freeze scales before Class3D iter 1)..." << std::endl;

		if (node->size <= 1)
		{
			runConsensusScaleInit();
		}
		else
		{
			const int n_workers = node->size - 1;
			const long int base = n_img / n_workers;
			const long int rem = n_img % n_workers;

			long int my_first = 0, my_count = 0;
			if (!node->isLeader())
			{
				const int w = node->rank - 1;
				my_first = (long int)w * base + std::min<long int>(w, rem);
				my_count = base + (w < rem ? 1 : 0);
			}

			std::vector<double> local_scales;
			if (!node->isLeader())
				runConsensusScaleInitRange(my_first, my_first + my_count, local_scales);

			std::vector<int> recvcounts(node->size, 0);
			std::vector<int> displs(node->size, 0);
			for (int r = 1; r < node->size; r++)
			{
				const int w = r - 1;
				displs[r] = (int)((long int)w * base + std::min<long int>(w, rem));
				recvcounts[r] = (int)(base + (w < rem ? 1 : 0));
			}

			std::vector<double> all_scales;
			if (node->isLeader())
				all_scales.assign((size_t)std::max<long int>(1, n_img), 1.0);

			MPI_Gatherv(
				local_scales.empty() ? NULL : local_scales.data(), (int)my_count, MPI_DOUBLE,
				node->isLeader() ? all_scales.data() : NULL, recvcounts.data(), displs.data(), MPI_DOUBLE,
				0, MPI_COMM_WORLD);

			if (node->isLeader())
			{
				if (!mydata.MDimg.containsLabel(EMDL_CTF_SCALEFACTOR))
					mydata.MDimg.addLabel(EMDL_CTF_SCALEFACTOR);
				for (long int i = 0; i < n_img; i++)
					mydata.MDimg.setValue(EMDL_CTF_SCALEFACTOR, (RFLOAT)all_scales[(size_t)i], i);
				normalisePerParticleScales(true);
			}
			// Freeze on ALL ranks so rank 1 writes frozen per_particle_scale_freeze_after_iter=0 to optimiser.star
			per_particle_scale_freeze_after_iter = 0;
			MPI_Barrier(MPI_COMM_WORLD);
		}
	}

	class3d_early_stop_streak = 0;
	for (iter = iter + 1; iter <= nr_iter; iter++)
    {
#ifdef TIMING
		timer.tic(TIMING_EXP);
#endif

		// Nobody can start the next iteration until everyone has finished
		MPI_Barrier(MPI_COMM_WORLD);

		if (gradient_refine && iter < 10)
			nr_iter_wo_resol_gain = 0;

		// Only first follower checks for convergence and prints stats to the stdout
		if (do_auto_refine)
			checkConvergence(node->rank == 1);

		if (gradient_refine)
		{
			if (do_auto_refine)
			{
				if (grad_stepsize <= 0)
					grad_current_stepsize = 0.9;
				else
					grad_current_stepsize = grad_stepsize;
			}
			do_grad = !(has_converged || iter > nr_iter - grad_em_iters) &&
			          !(do_firstiter_cc && iter == 1) &&
			          !grad_has_converged;
			int iter_next = iter + 1;
			do_grad_next_iter = !(has_converged || iter_next > nr_iter - grad_em_iters) &&
			                    !(do_firstiter_cc && iter_next == 1) &&
			                    !grad_has_converged;
		}

		if (maximum_significants_arg != -1)
			maximum_significants = maximum_significants_arg;
		else if (do_grad)
		{
			if (mymodel.ref_dim == 2)
				maximum_significants = 5 * mymodel.nr_classes;
			else
				maximum_significants = 100 * mymodel.nr_classes;
		}

		// Update subset_size
		updateSubsetSize(node->isLeader());

		// Randomly take different subset of the particles each time we do a new "iteration" in SGD
		if (random_seed != 0)
		{
			mydata.randomiseParticlesOrder(random_seed+iter, do_split_random_halves,  subset_size);
		}
		else if (verb > 0)
		{
			std::cerr << " WARNING: skipping randomisation of particle order because random_seed equals zero..." << std::endl;
		}

		expectation();
		acc_ctf_cache::Job::end_expectation();
#ifdef DEBUG
		std::cerr << " finished expectation..." << std::endl;
#endif

		if (node->isLeader())
			normalisePerParticleScales();

		MPI_Barrier(MPI_COMM_WORLD);

		if (do_skip_maximization)
		{
			// Only write data.star file and break from the iteration loop
			if (node->isLeader())
			{
				// The leader only writes the data file (he's the only one who has and manages these data!)
				iter = -1; // write output file without iteration number
				MlOptimiser::write(DONT_WRITE_SAMPLING, DO_WRITE_DATA, DONT_WRITE_OPTIMISER, DONT_WRITE_MODEL, node->rank);
				if (verb > 0)
					std::cout << " Auto-refine: Skipping maximization step, so stopping now... " << std::endl;
			}
			break;
		}

		// Now combine all weighted sums
		// Leave the option to both for a while. Then, if there are no problems with the system via files keep that one and remove the MPI version from the code
#ifdef DEBUG
		std::cerr << " before combineAllWeightedSums..." << std::endl;
#endif
		if (combine_weights_thru_disc)
			combineAllWeightedSumsViaFile();
		else
			combineAllWeightedSums();
#ifdef DEBUG
		std::cerr << " after combineAllWeightedSums..." << std::endl;
#endif

		MPI_Barrier(MPI_COMM_WORLD);
		i102MemLog(node->rank, iter, "combine", mymodel, wsum_model);

		// Pre-reconstruction half-set gauge lock for experimental deep joint pose+scale:
		// Rescale each half-set's BPref strictly by its own independent half-set mean(alpha)
		// BEFORE symmetriseReconstructions(), writeTemporaryDataAndWeightArrays(),
		// joinTwoHalvesAtLowResolution(), compareTwoHalves(), combineWeightedSumsTwoRandomHalves(), and maximization().
		if (did_deep_joint_pps_this_iter)
		{
			MPI_Bcast(pps_gauge_scale, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
			if (!node->isLeader())
			{
				const double s_h = do_split_random_halves
					? ((node->rank % 2 == 1) ? pps_gauge_scale[1] : pps_gauge_scale[2])
					: pps_gauge_scale[0];
				applyDeepJointPpsGaugeLock(s_h);
			}
		}

		// Sjors & Shaoda Apr 2015
		// This function does enforceHermitianSymmetry, applyHelicalSymmetry and applyPointGroupSymmetry sequentially.
		// First it enforces Hermitian symmetry to the back-projected Fourier 3D matrix.
		// Then helical symmetry is applied in Fourier space. It does rise and twist for all asymmetrical units in Fourier space.
		// Finally it applies point group symmetry (such as Cn, ...).
		// DEBUG
		if ( (verb > 0) && (node->isLeader()) )
		{
			if ( (do_helical_refine) && (!ignore_helical_symmetry) && mymodel.ref_dim != 2 )
			{
				if (mymodel.helical_nr_asu > 1)
					std::cout << " Applying helical symmetry from the last iteration for all asymmetrical units in Fourier space..." << std::endl;
				if ( (iter > 1) && (do_helical_symmetry_local_refinement) )
				{
					std::cout << " Refining helical symmetry in real space..." << std::endl;
					std::cout << " Applying refined helical symmetry in real space..." << std::endl;
				}
				else
					std::cout << " Applying helical symmetry from the last iteration in real space..." << std::endl;
			}
		}
		symmetriseReconstructions();

		if ( (verb > 0) && (node->isLeader()) && (fn_local_symmetry_masks.size() != 0) && (fn_local_symmetry_operators.size() != 0) )
			std::cout << " Applying local symmetry in real space..." << std::endl;

		// Write out data and weight arrays to disc in order to also do an unregularized reconstruction
#ifndef DEBUG_RECONSTRUCTION
		if ((do_auto_refine && has_converged) || do_keep_debug_reconstruct_files)
#endif
			writeTemporaryDataAndWeightArrays();

		// Inside iterative refinement: do FSC-calculation BEFORE the solvent flattening, otherwise over-estimation of resolution
		// anyway, now that this is done inside BPref, there would be no other way...
		if (do_split_random_halves)
		{

			// For asymmetric molecules, join 2 half-reconstructions at the lowest resolutions to prevent them from diverging orientations
			if (low_resol_join_halves > 0.)
				joinTwoHalvesAtLowResolution();

#ifdef DEBUG
			std::cerr << " before compareHalves..." << std::endl;
#endif
			//If doing GD, do an exponenetial averaged FSC
			std::vector<MultidimArray<RFLOAT> > old_fscs(mymodel.nr_bodies);
			if (do_grad)
				for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
				{
					old_fscs[ibody] = mymodel.fsc_halves_class[ibody];
					if (iter == 1) {
						RFLOAT radius = mymodel.ori_size * mymodel.pixel_size / ini_high;
						radius -= WIDTH_FMASK_EDGE / 2.;
						RFLOAT radius_p = radius + WIDTH_FMASK_EDGE;

						FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(mymodel.fsc_halves_class[ibody]) {
							if (i > radius_p)
								DIRECT_A1D_ELEM(old_fscs[ibody], i) = 0;
							else
								DIRECT_A1D_ELEM(old_fscs[ibody], i) = 1;
						}
					}
				}


			// Sjors 27-oct-2015
			// Calculate gold-standard FSC curve
			if (do_phase_random_fsc && (fn_mask != "None" || mymodel.nr_bodies > 1) )
			{
				reconstructUnregularisedMapAndCalculateSolventCorrectedFSC();
				i102MemLog(node->rank, iter, "fsc", mymodel, wsum_model);
			}
			else
				compareTwoHalves();
#ifdef DEBUG
			std::cerr << " after compareHalves..." << std::endl;
#endif

			//If doing GD, do an exponenetial averaged FSC
			if (do_grad)
				for (int ibody = 0; ibody< mymodel.nr_bodies; ibody++)
					FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(mymodel.fsc_halves_class[ibody]) {
						DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], i) =
								DIRECT_A1D_ELEM(old_fscs[ibody], i) * mu +
								DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], i) * (1 - mu);
						DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], i) =
								XMIPP_MAX(XMIPP_MIN(DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], i), 1), 0);
					}

			// For automated sampling procedure
			if (!node->isLeader()) // the leader does not have the correct mymodel.current_size, it only handles metadata!
			{

				// Check that incr_size is at least the number of shells as between FSC=0.5 and FSC=0.143
				for (int ibody = 0; ibody< mymodel.nr_bodies; ibody++)
				{

					if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
						continue;

					int fsc05   = -1;
					int fsc0143 = -1;
					FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(mymodel.fsc_halves_class[ibody])
					{
						if (DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], i) < 0.5 && fsc05 < 0)
							fsc05 = i;
						if (DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], i) < 0.143 && fsc0143 < 0)
							fsc0143 = i;
					}

					// At least fsc05 - fsc0143 + 5 shells as incr_size
					incr_size = XMIPP_MAX(incr_size, fsc0143 - fsc05 + 5);
					if (!has_high_fsc_at_limit)
						has_high_fsc_at_limit = (DIRECT_A1D_ELEM(mymodel.fsc_halves_class[ibody], mymodel.current_size/2 - 1) > 0.2);
				}
			}

			// Upon convergence join the two random halves
			if (do_join_random_halves || do_always_join_random_halves)
			{
				if (combine_weights_thru_disc)
					combineWeightedSumsTwoRandomHalvesViaFile();
				else
					combineWeightedSumsTwoRandomHalves();

			}
		}

#ifdef TIMING
		timer.toc(TIMING_EXP);
		timer.tic(TIMING_MAX);
#endif

		maximization();
		i102MemLog(node->rank, iter, "maximization", mymodel, wsum_model);

		// Make sure all nodes have the same resolution, set the data_vs_prior array from half1 also for half2
		// Because there is an if-statement on ave_Pmax to set the image size, also make sure this one is the same for both halves
		if (do_split_random_halves)
		{
			node->relion_MPI_Bcast(&mymodel.ave_Pmax, 1, MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);
			if (mymodel.nr_bodies > 1)
			{
				// Multiple bodies may have been reconstructed on rank other than 1!
				for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
				{
					int reconstruct_rank1 = 2 * (ibody % ( (node->size - 1)/2 ) ) + 1;
					node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.data_vs_prior_class[ibody]), MULTIDIM_SIZE(mymodel.data_vs_prior_class[ibody]), MY_MPI_DOUBLE, reconstruct_rank1, MPI_COMM_WORLD);
				}

			}
			else
			{
				for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
					node->relion_MPI_Bcast(MULTIDIM_ARRAY(mymodel.data_vs_prior_class[iclass]), MULTIDIM_SIZE(mymodel.data_vs_prior_class[iclass]), MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);
			}
		}

#ifdef TIMING
		timer.toc(TIMING_MAX);
#endif

		MPI_Barrier(MPI_COMM_WORLD);

#ifdef TIMING
		timer.tic(TIMING_ITER_HELICALREFINE);
#endif
		if (node->isLeader())
		{
			if ( (do_helical_refine) && (!do_skip_align) && (!do_skip_rotate) && mymodel.ref_dim == 3)
			{
                // Only update rot priors in local averaging for 1-start filaments, otherwise centre around rot from previous iteration
                updatePriorsForHelicalReconstruction(
							mydata.MDimg,
							helical_sigma_distance * ((RFLOAT)(mymodel.ori_size)),
							mymodel.helical_rise,
							mymodel.helical_twist,
							helical_nstart,
							(mymodel.data_dim == 3),
							(do_auto_refine || do_auto_sampling),
							mymodel.sigma2_rot,
							mymodel.sigma2_tilt,
							mymodel.sigma2_psi,
							mymodel.sigma2_offset,
							helical_keep_tilt_prior_fixed,
							verb);
			}
		}
		MPI_Barrier(MPI_COMM_WORLD);

		// Skip center classes in the final stages of gradient refinement
		if (do_center_classes && (!do_grad_next_iter || iter < grad_ini_iter + grad_inbetween_iter))
			centerClasses();

		// Directly use fn_out, without "_it" specifier, so unmasked refs will be overwritten at every iteration
		if (do_write_unmasked_refs && node->rank == 1)
			mymodel.write(fn_out+"_unmasked", sampling, false, true);

		// Conservative Gold-Standard-pure, strictly causal dynamic auto-masking (Track B4a-1)
		if (do_dynamic_automask && !has_converged && !do_join_random_halves &&
		    do_auto_refine && do_split_random_halves &&
		    mymodel.nr_classes == 1 && mymodel.nr_bodies == 1 && mymodel.ref_dim == 3 &&
		    !do_helical_refine && fn_focused_mask.empty() && !user_supplied_solvent_mask &&
		    node->size >= 3 &&
		    mymodel.current_resolution > (RFLOAT)0. &&
		    ((RFLOAT)1.0 / mymodel.current_resolution) <= dynamic_automask_min_res &&
		    iter >= dynamic_automask_min_iter)
		{
			int accepted = 0;
			double dyn_stats[4] = {0.0, 0.0, 0.0, 0.0}; // {thresh, bin_frac, soft_frac, used_gpu}
			MultidimArray<RFLOAT> dyn_mask;
			long int mask_dims[3] = {0, 0, 0};

			// Step 1: Rank 1 and Rank 2 independently low-pass filter unmasked Iref[0] (zero high-res leakage!)
			if (node->rank == 2)
			{
				MultidimArray<RFLOAT> lp2 = mymodel.Iref[0];
				lp2.setXmippOrigin();
				lowPassFilterMap(lp2, dynamic_automask_lowpass, mymodel.pixel_size);
				node->relion_MPI_Send(MULTIDIM_ARRAY(lp2), MULTIDIM_SIZE(lp2), MY_MPI_DOUBLE, 1, MPITAG_RFLOAT, MPI_COMM_WORLD);
			}
			else if (node->rank == 1)
			{
				MultidimArray<RFLOAT> lp1 = mymodel.Iref[0];
				lp1.setXmippOrigin();
				lowPassFilterMap(lp1, dynamic_automask_lowpass, mymodel.pixel_size);

				MultidimArray<RFLOAT> lp2;
				lp2.reshape(lp1);
				lp2.setXmippOrigin();
				MPI_Status dyn_status;
				node->relion_MPI_Recv(MULTIDIM_ARRAY(lp2), MULTIDIM_SIZE(lp2), MY_MPI_DOUBLE, 2, MPITAG_RFLOAT, MPI_COMM_WORLD, dyn_status);

				// Step 2: Average LP halves, compute background stats (r > D/2) & v_999 (r <= D/2)
				const long int n_total = (long int)MULTIDIM_SIZE(lp1);
				const long int z0 = STARTINGZ(lp1), z1 = FINISHINGZ(lp1);
				const long int y0 = STARTINGY(lp1), y1 = FINISHINGY(lp1);
				const long int x0 = STARTINGX(lp1), x1 = FINISHINGX(lp1);
				const double r_part = (double)particle_diameter / (2.0 * (double)mymodel.pixel_size);
				const double r_part2 = r_part * r_part;

				MultidimArray<RFLOAT> avg_lp;
				avg_lp.reshape(lp1);
				avg_lp.setXmippOrigin();
				{
					const RFLOAT *p1 = MULTIDIM_ARRAY(lp1);
					const RFLOAT *p2 = MULTIDIM_ARRAY(lp2);
					RFLOAT *pa = MULTIDIM_ARRAY(avg_lp);
					#pragma omp parallel for schedule(static) num_threads(nr_threads) if(n_total > 65536)
					for (long int n = 0; n < n_total; n++)
						pa[n] = (RFLOAT)0.5 * (p1[n] + p2[n]);
				}
				lp1.clear();
				lp2.clear();

				// Optional loose 3D envelope mask (loaded once into RAM on Rank 1)
				if (!fn_dynamic_automask_envelope.empty() && MULTIDIM_SIZE(dynamic_automask_envelope_vol) == 0)
				{
					Image<RFLOAT> Ienv;
					Ienv.read(fn_dynamic_automask_envelope);
					dynamic_automask_envelope_vol.moveFrom(Ienv());
					dynamic_automask_envelope_vol.setXmippOrigin();
					if (!dynamic_automask_envelope_vol.sameShape(avg_lp))
					{
						REPORT_ERROR("ERROR: --dynamic_automask_envelope dimensions do not match reference volume.");
					}
					long int n_mid_env = 0;
					double env_max = 0.0;
					RFLOAT *ep = MULTIDIM_ARRAY(dynamic_automask_envelope_vol);
					for (long int n = 0; n < n_total; n++)
					{
						RFLOAT ev = ep[n];
						if (!std::isfinite((double)ev) || ev < (RFLOAT)0.) ev = (RFLOAT)0.;
						else if (ev > (RFLOAT)1.) ev = (RFLOAT)1.;
						ep[n] = ev;
						if ((double)ev > env_max) env_max = (double)ev;
						if (ev > (RFLOAT)0.05 && ev < (RFLOAT)0.95)
							n_mid_env++;
					}
					if (env_max <= 0.01)
					{
						REPORT_ERROR("ERROR: --dynamic_automask_envelope has no non-zero voxels (> 0.01).");
					}
					if (n_mid_env == 0)
					{
						std::cerr << " + WARNING: --dynamic_automask_envelope (" << fn_dynamic_automask_envelope
						          << ") appears hard-binary (no soft edge voxels in (0.05, 0.95)); a soft-edged envelope mask is strongly recommended."
						          << std::endl;
					}
				}
				const bool has_envelope = (!fn_dynamic_automask_envelope.empty() && MULTIDIM_SIZE(dynamic_automask_envelope_vol) == n_total);

				double bg_sum = 0.0;
				long int n_bg = 0;
				std::vector<double> inside_vals;
				inside_vals.reserve((size_t)(n_total / 2 + 1));

				for (long int k = z0; k <= z1; k++)
				{
					const double k2 = (double)(k * k);
					for (long int i = y0; i <= y1; i++)
					{
						const double ki2 = k2 + (double)(i * i);
						const RFLOAT *row = &A3D_ELEM(avg_lp, k, i, 0);
						const RFLOAT *env_row = has_envelope ? &A3D_ELEM(dynamic_automask_envelope_vol, k, i, 0) : NULL;
						for (long int j = x0; j <= x1; j++)
						{
							const double r2 = ki2 + (double)(j * j);
							const double v = (double)row[j];
							if (r2 > r_part2)
							{
								bg_sum += v;
								n_bg++;
							}
							else if (!has_envelope || env_row[j] > (RFLOAT)0.01)
							{
								inside_vals.push_back(v);
							}
						}
					}
				}

				const double mu_bg = (n_bg > 0) ? (bg_sum / (double)n_bg) : 0.0;
				double bg_var_sum = 0.0;
				if (n_bg > 1)
				{
					for (long int k = z0; k <= z1; k++)
					{
						const double k2 = (double)(k * k);
						for (long int i = y0; i <= y1; i++)
						{
							const double ki2 = k2 + (double)(i * i);
							const RFLOAT *row = &A3D_ELEM(avg_lp, k, i, 0);
							for (long int j = x0; j <= x1; j++)
							{
								if (ki2 + (double)(j * j) > r_part2)
								{
									const double d = (double)row[j] - mu_bg;
									bg_var_sum += d * d;
								}
							}
						}
					}
				}
				const double sigma_bg = (n_bg > 1) ? std::sqrt(bg_var_sum / (double)(n_bg - 1)) : 0.0;

				double v_999 = 0.0;
				if (!inside_vals.empty())
				{
					const size_t idx_999 = std::min<size_t>(
						inside_vals.size() - 1,
						(size_t)std::floor(0.999 * (double)(inside_vals.size() - 1)));
					std::nth_element(inside_vals.begin(), inside_vals.begin() + idx_999, inside_vals.end());
					v_999 = inside_vals[idx_999];
				}
				inside_vals.clear();
				inside_vals.shrink_to_fit();

				const double thresh = (dynamic_automask_thresh >= (RFLOAT)0.)
					? (double)dynamic_automask_thresh
					: std::max(mu_bg + 5.0 * sigma_bg, 0.15 * v_999);
				dyn_stats[0] = thresh;

				// Pre-SEDT binarization strictly restricted to r <= particle_diameter / (2 * pixel_size)
				MultidimArray<RFLOAT> bin_mask;
				bin_mask.reshape(avg_lp);
				bin_mask.setXmippOrigin();
				long int n_bin_ones = 0;
				#pragma omp parallel for schedule(static) num_threads(nr_threads) reduction(+:n_bin_ones) if(n_total > 65536)
				for (long int k = z0; k <= z1; k++)
				{
					const double k2 = (double)(k * k);
					for (long int i = y0; i <= y1; i++)
					{
						const double ki2 = k2 + (double)(i * i);
						const RFLOAT *src_row = &A3D_ELEM(avg_lp, k, i, 0);
						const RFLOAT *env_row = has_envelope ? &A3D_ELEM(dynamic_automask_envelope_vol, k, i, 0) : NULL;
						RFLOAT *dst_row = &A3D_ELEM(bin_mask, k, i, 0);
						for (long int j = x0; j <= x1; j++)
						{
							if (ki2 + (double)(j * j) <= r_part2 &&
							    (!has_envelope || env_row[j] > (RFLOAT)0.01) &&
							    (double)src_row[j] >= thresh)
							{
								dst_row[j] = (RFLOAT)1.0;
								n_bin_ones++;
							}
							else
							{
								dst_row[j] = (RFLOAT)0.0;
							}
						}
					}
				}
				avg_lp.clear();

				const double bin_frac = (n_total > 0) ? ((double)n_bin_ones / (double)n_total) : 0.0;
				dyn_stats[1] = bin_frac;

				const bool thresh_ok = std::isfinite(thresh) && (dynamic_automask_thresh >= (RFLOAT)0. || thresh > 0.0);
				if (thresh_ok && bin_frac >= 0.001 && bin_frac <= 0.40)
				{
					const double extend_pix = (double)dynamic_automask_extend / (double)mymodel.pixel_size;
					const double edge_pix = (double)dynamic_automask_edge / (double)mymodel.pixel_size;
					bool used_gpu_mask = false;
#ifdef _CUDA_ENABLED
					if (do_gpu && !gpuDevices.empty())
					{
						CudaMaskCreateConfig cfg;
						cfg.Z = (int)ZSIZE(bin_mask);
						cfg.Y = (int)YSIZE(bin_mask);
						cfg.X = (int)XSIZE(bin_mask);
						cfg.lowpass = -1.0;
						cfg.angpix = (double)mymodel.pixel_size;
						cfg.filter_edge_width = 2;
						cfg.bool_op = CUDA_MASK_BOOL_NONE;
						cfg.ini_threshold = 0.5;
						cfg.extend_ini_mask = extend_pix;
						cfg.width_soft_edge = edge_pix;
						cfg.do_helix = false;
						cfg.helical_z_percentage = 0.0;
						cfg.do_invert = false;
						cfg.gpu_dev_id = gpuDevices[(size_t)(node->rank - 1) % gpuDevices.size()];
						cfg.min_free_bytes = requested_free_gpu_memory;
						used_gpu_mask = cudaMaskCreateFromVolume3D(MULTIDIM_ARRAY(bin_mask), NULL, cfg);
					}
#endif
					if (used_gpu_mask)
					{
						dyn_mask.moveFrom(bin_mask);
						dyn_mask.setXmippOrigin();
					}
					else
					{
						autoMask(bin_mask, dyn_mask, (RFLOAT)0.5, (RFLOAT)extend_pix, (RFLOAT)edge_pix, false, nr_threads);
						dyn_mask.setXmippOrigin();
					}
					dyn_stats[3] = used_gpu_mask ? 1.0 : 0.0;

					double soft_sum = 0.0;
					RFLOAT *mp = MULTIDIM_ARRAY(dyn_mask);
					const RFLOAT *ep = has_envelope ? MULTIDIM_ARRAY(dynamic_automask_envelope_vol) : NULL;
					#pragma omp parallel for schedule(static) num_threads(nr_threads) reduction(+:soft_sum) if(n_total > 65536)
					for (long int n = 0; n < n_total; n++)
					{
						RFLOAT v = mp[n];
						if (!std::isfinite((double)v) || v < (RFLOAT)0.) v = (RFLOAT)0.;
						else if (v > (RFLOAT)1.) v = (RFLOAT)1.;
						if (has_envelope)
							v *= ep[n];
						mp[n] = v;
						soft_sum += (double)v;
					}
					const double soft_frac = (n_total > 0) ? (soft_sum / (double)n_total) : 0.0;
					dyn_stats[2] = soft_frac;

					if (std::isfinite(soft_frac) && soft_frac >= 0.005 && soft_frac <= 0.65)
					{
						accepted = 1;
						mask_dims[0] = ZSIZE(dyn_mask);
						mask_dims[1] = YSIZE(dyn_mask);
						mask_dims[2] = XSIZE(dyn_mask);
					}
				}
			}

			// Step 3: Broadcast acceptance, write unique per-iteration mask, and broadcast mask buffer to MPI_COMM_WORLD
			MPI_Bcast(&accepted, 1, MPI_INT, 1, MPI_COMM_WORLD);
			MPI_Bcast(dyn_stats, 4, MPI_DOUBLE, 1, MPI_COMM_WORLD);

			if (accepted == 1)
			{
				FileName fn_dyn_mask;
				fn_dyn_mask.compose(fn_out + "_it", iter, "", 3);
				fn_dyn_mask += "_dynamic_mask.mrc";

				if (node->rank == 1)
				{
					Image<RFLOAT> Imask_out;
					Imask_out() = dyn_mask;
					Imask_out().setXmippOrigin();
					Imask_out.setStatisticsInHeader();
					Imask_out.setSamplingRateInHeader(mymodel.pixel_size);
					Imask_out.write(fn_dyn_mask);

					// Also keep a stable final-mask path (<fn_out>_dynamic_mask.mrc) updated atomically
					// so downstream PostProcess/CtfRefine/Display can pick it directly.
					const FileName fn_final_dyn = fn_out + "_dynamic_mask.mrc";
					const FileName fn_tmp_dyn = fn_out + "_dynamic_mask_tmp.mrc";
					Imask_out.write(fn_tmp_dyn);
					if (std::rename(fn_tmp_dyn.c_str(), fn_final_dyn.c_str()) != 0)
					{
						Imask_out.write(fn_final_dyn);
						std::remove(fn_tmp_dyn.c_str());
					}
				}

				MPI_Bcast(mask_dims, 3, MPI_LONG, 1, MPI_COMM_WORLD);
				if (node->rank != 1)
				{
					dyn_mask.resize(mask_dims[0], mask_dims[1], mask_dims[2]);
					dyn_mask.setXmippOrigin();
				}
				node->relion_MPI_Bcast(MULTIDIM_ARRAY(dyn_mask), MULTIDIM_SIZE(dyn_mask), MY_MPI_DOUBLE, 1, MPI_COMM_WORLD);

				fn_mask = fn_dyn_mask;
				do_solvent = true;
				do_phase_random_fsc = (do_grad || subset_size <= 0);

				// Step 4: Populate follower solvent_mask_cache (all 14 key fields!) & Rank 0 cached_fsc_mask
				if (!node->isLeader())
				{
					if (fn_mask2 == "None" && fn_lowpass_mask == "None")
					{
						solvent_mask_cache.mask1.moveFrom(dyn_mask);
						solvent_mask_cache.mask1.setXmippOrigin();
						solvent_mask_cache.mask2.clear();
						solvent_mask_cache.lowpass_mask.clear();
						solvent_mask_cache.fn_mask = fn_mask;
						solvent_mask_cache.fn_mask2 = fn_mask2;
						solvent_mask_cache.fn_lowpass_mask = fn_lowpass_mask;
						solvent_mask_cache.particle_diameter = particle_diameter;
						solvent_mask_cache.width_mask_edge = width_mask_edge;
						solvent_mask_cache.pixel_size = mymodel.pixel_size;
						solvent_mask_cache.xdim = XSIZE(mymodel.Iref[0]);
						solvent_mask_cache.ydim = YSIZE(mymodel.Iref[0]);
						solvent_mask_cache.zdim = ZSIZE(mymodel.Iref[0]);
						solvent_mask_cache.ref_dim = mymodel.ref_dim;
						solvent_mask_cache.do_helical_refine = do_helical_refine;
						solvent_mask_cache.ignore_helical_symmetry = ignore_helical_symmetry;
						solvent_mask_cache.helical_tube_inner_diameter = helical_tube_inner_diameter;
						solvent_mask_cache.helical_tube_outer_diameter = helical_tube_outer_diameter;
						solvent_mask_cache.valid = true;
					}
					else
					{
						solvent_mask_cache.valid = false;
					}
				}
				else
				{
					cached_fsc_mask.moveFrom(dyn_mask);
					cached_fsc_mask.setXmippOrigin();
					cached_fsc_mask_fn = fn_mask;
					if (verb > 0)
					{
						std::cout << " Dynamic auto-mask (iter " << iter << "): accepted " << fn_mask
						          << " (thresh=" << dyn_stats[0]
						          << ", binary=" << (100.0 * dyn_stats[1]) << "%"
						          << ", soft=" << (100.0 * dyn_stats[2]) << "%"
						          << ", backend=" << (dyn_stats[3] > 0.5 ? "GPU" : "CPU")
						          << ", solvent_fsc=" << (do_phase_random_fsc ? "ON" : "OFF") << ")" << std::endl;
					}
				}
			}
			else if (node->isLeader() && verb > 0)
			{
				std::cout << " Dynamic auto-mask (iter " << iter << "): rejected candidate mask "
				          << "(thresh=" << dyn_stats[0]
				          << ", binary=" << (100.0 * dyn_stats[1]) << "% [0.1..40%]"
				          << ", soft=" << (100.0 * dyn_stats[2]) << "% [0.5..65%]); keeping previous mask." << std::endl;
			}
		}

		// Mask the reconstructions to get rid of noisy solvent areas
		// Skip masking upon convergence (for validation purposes)
#ifdef TIMING
        timer.toc(TIMING_ITER_HELICALREFINE);
        timer.tic(TIMING_SOLVFLAT);
#endif
        if (do_solvent && !has_converged && !node->isLeader())
        	solventFlatten();
#ifdef TIMING
        timer.toc(TIMING_SOLVFLAT);
        timer.tic(TIMING_UPDATERES);
#endif
        // Re-calculate the current resolution, do this before writing to get the correct values in the output files
        updateCurrentResolution();
#ifdef TIMING
        timer.toc(TIMING_UPDATERES);
        timer.tic(TIMING_ITER_WRITE);
#endif

		// If we are joining random halves, then do not write an optimiser file so that it cannot be restarted!
                // SHWS 11052020: from release-3.2 optimiser.star is an output node, so always write it out....
		//bool do_write_optimiser = !do_join_random_halves;
		// Write out final map without iteration number in the filename
		if (do_join_random_halves)
                {
			iter = -1;
                        do_split_random_halves = false;
                }

		if (node->rank == 1 || (do_split_random_halves && !do_join_random_halves && node->rank == 2))
		{
			//Only the first_follower of each subset writes model to disc (do not write the data.star file, only leader will do this)
			MlOptimiser::write(DO_WRITE_SAMPLING, DONT_WRITE_DATA, DO_WRITE_OPTIMISER, DO_WRITE_MODEL, node->rank);
		}
		else if (node->isLeader())
		{
			// The leader only writes the data file (he's the only one who has and manages these data!)
			MlOptimiser::write(DONT_WRITE_SAMPLING, DO_WRITE_DATA, DONT_WRITE_OPTIMISER, DONT_WRITE_MODEL, node->rank);
		}

#ifdef TIMING
		timer.toc(TIMING_ITER_WRITE);
#endif

		if (do_auto_refine && has_converged)
		{
			if (verb > 0)
			{
				std::cout << " Auto-refine: Refinement has converged, stopping now... " << std::endl;

				if (mymodel.nr_bodies == 1)
					std::cout << " Auto-refine: + Final reconstruction from all particles is saved as: " <<  fn_out << "_class001.mrc" << std::endl;
				else
					std::cout << " Auto-refine: + Final reconstructions of each body from all particles are saved as " <<  fn_out << "_bodyNNN.mrc, where NNN is the body number" << std::endl;

				std::cout << " Auto-refine: + Final model parameters are stored in: " << fn_out << "_model.star" << std::endl;
				std::cout << " Auto-refine: + Final data parameters are stored in: " << fn_out << "_data.star" << std::endl;
				if (do_dynamic_automask && exists(fn_out + "_dynamic_mask.mrc"))
					std::cout << " Auto-refine: + Final dynamic solvent mask is saved as: " << fn_out << "_dynamic_mask.mrc" << std::endl;

				if (mymodel.tau2_fudge_factor > 1.)
				{
					std::cout << " Auto-refine: + SEVERE WARNING: Because you used a tau2_fudge of " << mymodel.tau2_fudge_factor << " your resolution during this refinement will be inflated!" << std::endl;
					std::cout << " Auto-refine: + SEVERE WARNING: You have to run a postprocessing on the unfil.mrc maps to get a gold-standard resolution estimate!"  << std::endl;
				}
				else if (do_phase_random_fsc)
				{
					std::cout << " Auto-refine: + Final resolution (already with masking) is: " << 1./mymodel.current_resolution << std::endl;
				}
				else
				{
					std::cout << " Auto-refine: + Final resolution (without masking) is: " << 1./mymodel.current_resolution << std::endl;
					std::cout << " Auto-refine: + But you may want to run relion_postprocess to mask the unfil.mrc maps and calculate a higher resolution FSC" << std::endl;
				}

				if (acc_rot > 10.)
				{
					std::cout << " Auto-refine: + WARNING: The angular accuracy is worse than 10 degrees, so basically you cannot align your particles!" << std::endl;
					std::cout << " Auto-refine: + WARNING: This has been observed to lead to spurious FSC curves, so be VERY wary of inflated resolution estimates..." << std::endl;
					std::cout << " Auto-refine: + WARNING: You most probably do NOT want to publish these results!" << std::endl;
					std::cout << " Auto-refine: + WARNING: Sometimes it is better to tune resolution yourself by adjusting T in a 3D-classification with a single class." << std::endl;
				}

				if (do_use_reconstruct_images)
					std::cout << " Auto-refine: + Used rlnReconstructImageName images for final reconstruction. Ignore filtered map, and only assess the unfiltered half-reconstructions!" << std::endl;
			}
			break;
		}

#ifdef TIMING
		// Only first follower prints it timing information
		if (node->rank == 1)
			timer.printTimes(false);
#endif

		if (do_auto_refine && has_converged)
			break;

		if (1. / mymodel.current_resolution < abort_at_resolution)
		{
			if (node->isLeader())
				std::cout << "Current resolution " << 1. / mymodel.current_resolution << " exceeds --abort_at_resolution " << abort_at_resolution << std::endl;
			break;
		}

		// Opt-in Class3D early stopping (Track B4a-1, identical across all MPI ranks)
		if (!do_auto_refine && !do_split_random_halves && !do_grad && subset_size <= 0 &&
		    mymodel.nr_classes > 1 && class3d_early_stop_pct > (RFLOAT)0.0 &&
		    iter >= std::max(2, class3d_early_stop_min_iter))
		{
			const RFLOAT class_change_pct = (RFLOAT)100.0 * current_changes_optimal_classes;
			if (class_change_pct <= class3d_early_stop_pct)
				class3d_early_stop_streak++;
			else
				class3d_early_stop_streak = 0;

			const int req_patience = std::max(1, class3d_early_stop_patience);
			if (class3d_early_stop_streak >= req_patience)
			{
				if (node->isLeader())
				{
					std::cout << " Class3D early stopping at iteration " << iter
					          << ": optimal class changes " << class_change_pct
					          << "% <= " << class3d_early_stop_pct
					          << "% for " << class3d_early_stop_streak << " consecutive iteration(s)." << std::endl;
				}
				break;
			}
		}
		else
		{
			class3d_early_stop_streak = 0;
		}

    } // end loop iters

	i49w::flush();
	// Hopefully this barrier will prevent some bus errors
	MPI_Barrier(MPI_COMM_WORLD);

	// Register <fn_out>_dynamic_mask.mrc as a Mask3D pipeline output node when generated
	if (node->isLeader() && do_dynamic_automask && pipeline_control_outputname != "")
	{
		const FileName fn_final_dyn = fn_out + "_dynamic_mask.mrc";
		if (exists(fn_final_dyn))
		{
			const FileName fn_outnodes = pipeline_control_outputname + "RELION_OUTPUT_NODES.star";
			MetaDataTable MDnodes;
			bool already_present = false;
			if (exists(fn_outnodes))
			{
				MDnodes.read(fn_outnodes, "output_nodes");
				FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDnodes)
				{
					FileName existing_name;
					if (MDnodes.getValue(EMDL_PIPELINE_NODE_NAME, existing_name) && existing_name == fn_final_dyn)
					{
						already_present = true;
						break;
					}
				}
			}
			if (!already_present)
			{
				MDnodes.setName("output_nodes");
				MDnodes.addObject();
				MDnodes.setValue(EMDL_PIPELINE_NODE_NAME, fn_final_dyn);
				MDnodes.setValue(EMDL_PIPELINE_NODE_TYPE_LABEL, std::string("Mask3D.mrc.relion"));
				MDnodes.write(fn_outnodes);
			}
		}
	}

	// Cleanly shut down per-host persistent Blush daemon(s) before wrap-up
	mpi_blush_guard.closeCollective();

	// delete threads etc.
	MlOptimiser::iterateWrapUp();
	MPI_Barrier(MPI_COMM_WORLD);
}
