#ifndef RELION_TOMO_GPU_COMMON_H
#define RELION_TOMO_GPU_COMMON_H

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <src/error.h>
#include <src/jaz/tomography/tomo_neon_opt.h>

#ifdef _CUDA_ENABLED
#include <cuda_runtime.h>
#endif

namespace relion_tomo
{

// Parse RELION-style --gpu string (e.g. "", "0", "0:1", "0,1", "0:1:2:3")
// and select a deterministic device ID for (mpi_rank, mpi_size).
// Returns selected CUDA device index (>= 0), or -1 if CUDA is unavailable / no GPUs.
inline int selectTomoGpuDevice(
		const std::string& gpu_ids_str,
		int mpi_rank = 0,
		int mpi_size = 1,
		const char* prog_name = "relion_tomo",
		bool verbose = true)
{
#ifndef _CUDA_ENABLED
	(void)gpu_ids_str; (void)mpi_rank; (void)mpi_size; (void)prog_name; (void)verbose;
	return -1;
#else
	int dev_count = 0;
	cudaError_t err = cudaGetDeviceCount(&dev_count);
	if (err != cudaSuccess || dev_count <= 0)
	{
		cudaGetLastError();
		return -1;
	}

	std::vector<int> parsed_ids;
	std::string cur;
	for (size_t i = 0; i <= gpu_ids_str.size(); i++)
	{
		const char c = (i < gpu_ids_str.size()) ? gpu_ids_str[i] : ',';
		if (c == ':' || c == ',' || std::isspace(static_cast<unsigned char>(c)))
		{
			if (!cur.empty())
			{
				char* endp = nullptr;
				long val = std::strtol(cur.c_str(), &endp, 10);
				if (endp == cur.c_str() || *endp != '\0' || val < 0)
				{
					REPORT_ERROR_STR(prog_name << ": invalid GPU id token '" << cur
							<< "' in --gpu '" << gpu_ids_str << "'");
				}
				parsed_ids.push_back(static_cast<int>(val));
				cur.clear();
			}
		}
		else
		{
			cur.push_back(c);
		}
	}

	int chosen = 0;
	if (parsed_ids.empty())
	{
		chosen = (mpi_rank >= 0 ? mpi_rank : 0) % dev_count;
	}
	else
	{
		const int idx = (mpi_rank >= 0 ? mpi_rank : 0) % static_cast<int>(parsed_ids.size());
		chosen = parsed_ids[idx];
	}

	if (chosen < 0 || chosen >= dev_count)
	{
		REPORT_ERROR_STR(prog_name << ": requested GPU id " << chosen
				<< " is out of range (visible CUDA devices: " << dev_count << ")");
	}

	err = cudaSetDevice(chosen);
	if (err != cudaSuccess)
	{
		REPORT_ERROR_STR(prog_name << ": cudaSetDevice(" << chosen << ") failed: "
				<< cudaGetErrorString(err));
	}

	if (verbose && (mpi_rank == 0 || mpi_size <= 1))
	{
		cudaDeviceProp prop;
		size_t free_b = 0, total_b = 0;
		if (cudaGetDeviceProperties(&prop, chosen) == cudaSuccess)
		{
			cudaMemGetInfo(&free_b, &total_b);
			std::cout << " + " << prog_name << " GPU acceleration enabled on device " << chosen
			          << " (" << prop.name << ", sm_" << prop.major << prop.minor
			          << ", " << (free_b / (1024ULL * 1024ULL)) << " / "
			          << (total_b / (1024ULL * 1024ULL)) << " MiB VRAM free)" << std::endl;
		}
	}
	return chosen;
#endif
}

inline size_t queryFreeVramBytes()
{
#ifndef _CUDA_ENABLED
	return 0;
#else
	size_t free_b = 0, total_b = 0;
	if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
	{
		cudaGetLastError();
		return 0;
	}
	return free_b;
#endif
}

} // namespace relion_tomo

#endif // RELION_TOMO_GPU_COMMON_H
