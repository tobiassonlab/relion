#ifndef ACC_SETTINGS_H_
#define ACC_SETTINGS_H_

#include "src/macros.h"
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdlib>
#ifdef _CUDA_ENABLED
#include <cuda_runtime.h>
#endif

// Runtime toggle for VDAM / E-step host-pipeline optimizations:
//   0 = legacy behavior (per-particle syncs, per-iter cuFFT clear, single-shard CTF cache, per-iter scratch free)
//   1 = optimized (GPU-fused softmask bg, sync-free h7s10 FFT, pinned H2D ring, sharded/auto-bypass CTF cache, persistent cuFFT & VDAM scratch) [default]
//   2 = optimized + live end-to-end numerical self-check against reference host/CUB path
inline int getVdamPipeOptMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_VDAM_PIPE_OPT");
		if (env == NULL || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

// Runtime toggle for Refine3D thread-scaling & persistent MPI BPref staging:
//   0 = legacy behavior (all --j threads share 1 GPU, per-iter pinned BPref alloc/free)
//   1 = optimized (cap concurrent 3D GPU E-step workers per GPU to RELION_MAX_GPU_SCORERS=8 while
//       retaining full --j for CPU/FFTW/M-step/IO, plus persistent pinned BPref staging) [default]
//   2 = optimized + live self-check of persistent pinned BPref transfer & thread cap diagnostics
inline int getRefineThrOptMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_REFINE_THR_OPT");
		if (env == NULL || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

inline int getMaxGpuScorers(int dev_id = -1, int ranks_on_gpu = 1)
{
	static const int env_cap = []() -> int {
		const char *env = std::getenv("RELION_MAX_GPU_SCORERS");
		if (env == NULL || env[0] == '\0')
			return 0;
		int v = std::atoi(env);
		if (v < 1) return 1;
		if (v > 32) return 32;
		return v;
	}();
	if (env_cap > 0)
		return env_cap;

	int base = 8;
#ifdef _CUDA_ENABLED
	if (dev_id >= 0)
	{
		static std::atomic<int> cached_base[64];
		static std::atomic<int> cached_mem_mib[64];
		int cb = (dev_id < 64) ? cached_base[dev_id].load(std::memory_order_acquire) : 0;
		int mem_mib = (cb > 0 && dev_id < 64) ? cached_mem_mib[dev_id].load(std::memory_order_relaxed) : 0;
		if (cb <= 0)
		{
			cudaDeviceProp prop;
			if (cudaGetDeviceProperties(&prop, dev_id) == cudaSuccess)
			{
				const size_t mib = prop.totalGlobalMem >> 20;
				mem_mib = (mib > (size_t)INT_MAX) ? INT_MAX : (int)mib;
				// Empirically validated across Turing, Ampere, Ada, and Blackwell:
				// keeping 8 concurrent scorer threads/rank prevents GPU pipeline starvation
				// across mid-tier and shared 11-24 GB cards; flagship >= 108 SM, >= 22 GiB
				// GPUs (e.g. RTX 4090/5090, A100/H100/B200) scale up to 9-10; only small
				// <= 9 GiB GPUs (e.g. 8 GB consumer cards) reduce to 6 (4 when shared).
				if (mem_mib <= 9216)
					cb = 6;
				else if (prop.multiProcessorCount >= 108 && mem_mib >= 22528)
					cb = std::max(8, std::min(10, prop.multiProcessorCount / 14));
				else
					cb = 8;
				if (dev_id < 64)
				{
					cached_mem_mib[dev_id].store(mem_mib, std::memory_order_relaxed);
					cached_base[dev_id].store(cb, std::memory_order_release);
				}
			}
			else
			{
				cudaGetLastError();
				cb = 8;
				mem_mib = 16384;
			}
		}
		base = cb;
		if (ranks_on_gpu > 1 && mem_mib > 0 && mem_mib <= 9216)
			base = 4;
		else if (ranks_on_gpu >= 4 && mem_mib > 0 && mem_mib <= 16384)
			base = std::min(base, 6);
	}
#else
	(void)dev_id;
	(void)ranks_on_gpu;
#endif
	return base;
}

// Runtime toggle for v5.0.4 2-GPU Class2D VDAM acceleration (RELION_VDAM_MGPU_OPT):
//   0 = legacy v5.0.3 behavior (uncapped 2D GPU scorers, per-iter M-step scratch free,
//       3*K peer D2H backprojector transfers, 2x PCIe projector broadcast, non-recycling pool loader)
//   1 = hardware-adaptive 2D GPU scorer cap, persistent 2D M-step scratch, GPU-packed 1-transfer/P2P
//       BPref reduction, 1-transfer/P2P + D2D projector fan-out, and recycling AsyncPoolLoader [default]
//   2 = live self-check verifying packed BPref reduction, projector broadcast, and recycled pool slices bitwise
inline int getVdamMgpuOptMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_VDAM_MGPU_OPT");
		if (env == NULL || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

// Hardware-adaptive concurrent 2D E-step GPU scorer cap per GPU device (honors RELION_MAX_GPU_SCORERS override).
// Keeps 2D A2_2D GEMM batches large (B=13..16) and avoids cuBLAS/allocator contention when --j >= 12.
// On single-GPU jobs (nr_gpus <= 1, ranks_on_gpu <= 1), allows up to 8 scorers (6 on <= 9 GiB) so high-SM
// cards (e.g. 80-SM RTX 3080 Ti 12 GiB) remain saturated; on multi-GPU (nr_gpus >= 2), uses 4/GPU (3 on <= 9 GiB).
inline int getMaxGpuScorers2D(int dev_id = -1, int ranks_on_gpu = 1, int nr_gpus = 1)
{
	static const int env_cap = []() -> int {
		const char *env = std::getenv("RELION_MAX_GPU_SCORERS");
		if (env == NULL || env[0] == '\0')
			return 0;
		int v = std::atoi(env);
		if (v < 1) return 1;
		if (v > 32) return 32;
		return v;
	}();
	if (env_cap > 0)
		return env_cap;

	const bool single_gpu = (nr_gpus <= 1 && ranks_on_gpu <= 1);
	int base = single_gpu ? 8 : 4;
#ifdef _CUDA_ENABLED
	if (dev_id >= 0)
	{
		static std::atomic<int> cached_base2d[64];
		int cb = (dev_id < 64) ? cached_base2d[dev_id].load(std::memory_order_acquire) : 0;
		if (cb <= 0)
		{
			cudaDeviceProp prop;
			if (cudaGetDeviceProperties(&prop, dev_id) == cudaSuccess)
			{
				const size_t mib = prop.totalGlobalMem >> 20;
				cb = (mib <= 9216) ? 3 : 4;
				if (dev_id < 64)
					cached_base2d[dev_id].store(cb, std::memory_order_release);
			}
			else
			{
				cudaGetLastError();
				cb = 4;
			}
		}
		base = single_gpu ? (cb * 2) : cb;
	}
#else
	(void)dev_id;
#endif
	if (ranks_on_gpu >= 2)
		base = std::max(2, base / ranks_on_gpu);
	return base;
}

// Runtime toggle for large-box FP64 2D-XY + 1D-Z slab/pencil GPU M-step reconstruction:
//   0 = legacy single-call 3D cuFFT only (falls back to CPU FFTW when 3D workspace overflows VRAM)
//   1 = slab/pencil FP64 cuFFT + slab-streamed upload when 3D single-call exceeds VRAM [default]
//   2 = live self-check comparing slab/pencil FP64 output against reference 3D cuFFT (tol < 1e-11)
inline int getReconSlabGpuMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_RECON_SLAB_GPU");
		if (env == NULL || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

// Runtime toggle for v5.0.4 double-buffered 2-stream Z-pencil + pinned host-staged slab overlap
// (RELION_RECON_SLAB_2STREAM):
//   0 = legacy single-stream unpinned slab path (v5.0.3 behavior)
//   1 = double-buffered 2-stream Z-pencil, coalesced tiled Z-transpose, pinned double-buffered host staging & fused update/prepare [default]
//   2 = live self-check comparing 2-stream slab output against legacy 1-stream slab path on real runs
inline int getReconSlab2StreamMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_RECON_SLAB_2STREAM");
		if (env == NULL || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

// Runtime toggle for Wave 4A CtfRefine regularization & GPU L-BFGS acceleration
// (RELION_CTF_REG_FAST):
//   0 = off (legacy CPU diagnostics/basin-escape and fp64_ratio <= 4 GPU L-BFGS gate)
//   1 = on  (default: zero-redundancy Stage 3A, fused GPU diagnostics/1D-cost & L-BFGS)
//   2 = live self-check against stock CPU path (aborts on mismatch)
inline int getCtfRegFastMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_CTF_REG_FAST");
		if (env == nullptr || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

// Runtime toggle for Wave 4B Bayesian Polishing GPU async TIFF/ring H2D pipeline
// (RELION_POLISH_GPU_ASYNC):
//   0 = off (legacy synchronous patch upload/sync per batch)
//   1 = on  (default: hoisted buffers, persistent strip-parallel TIFF, 2-slot pinned ring + events)
//   2 = live self-check against synchronous FP64 path
inline int getPolishGpuAsyncMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_POLISH_GPU_ASYNC");
		if (env == nullptr || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

// Strictly opt-in FP32 precision mode for Bayesian Polishing GPU FFT/correlation
// (RELION_POLISH_GPU_FP32):
//   0 = off (default: exact IEEE-754 FP64 math matching Stock RELION 5.1.1)
//   1 = on  (opt-in FP32 cuFFT/correlation acceleration on consumer GPUs)
//   2 = live self-check comparing FP32 vs exact FP64 per micrograph
inline int getPolishGpuFp32Mode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_POLISH_GPU_FP32");
		if (env == nullptr || env[0] == '\0')
			return 0;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

// Runtime toggle for Wave 5A small-L2 (4-6 MB L2) 3D E-step texture locality
// (RELION_SMALL_L2_OPT):
//   0 = off (legacy CTA grid order and ksplit cap)
//   1 = on  (default: L2-aware shell-outer CTA swizzling & shell cap when l2Bytes < 32 MiB)
//   2 = live self-check comparing swizzled vs unswizzled diff2 output
inline int getSmallL2OptMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_SMALL_L2_OPT");
		if (env == nullptr || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

// Runtime toggle for Wave 5B MPI Class3D Blush multi-GPU work-stealing
// (RELION_BLUSH_MPI_PARALLEL):
//   0 = off (legacy serial per-follower class loop)
//   1 = on  (default: OpenMP parallel per-follower class submission to shared multi-GPU Blush daemon)
//   2 = live self-check verifying parallel vs serial Blush output parity on first owned class
inline int getBlushMpiParallelMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_BLUSH_MPI_PARALLEL");
		if (env == nullptr || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

// Runtime toggle for v5.0.4 Multi-Body GPU acceleration (RELION_MULTIBODY_GPU_OPT):
//   0 = off (legacy: only nr_bodies projectors on GPU, host/sync subtraction path, D10/I82 gated)
//   1 = on  (default: upload overlap projectors when VRAM allows, fused zero-sync GPU subtraction/mask/shift,
//            enable D10 sparse coarse->fine and I82 bitmap fine-job emission for multi-body)
//   2 = live self-check (compare fused GPU subtraction vs legacy reference path + D10 dense verification)
inline int getMultibodyGpuOptMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_MULTIBODY_GPU_OPT");
		if (env == nullptr || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

#ifdef ACC_DOUBLE_PRECISION
	#define XFLOAT double
	#if !defined(_CUDA_ENABLED) && !defined(_HIP_ENABLED)
		typedef struct{ XFLOAT x; XFLOAT y;} double2;
	#endif
	#define ACCCOMPLEX double2
#else
	#define XFLOAT float
	#if !defined(_CUDA_ENABLED) && !defined(_HIP_ENABLED)
		typedef struct{ XFLOAT x; XFLOAT y;} float2;
	#endif
	#define ACCCOMPLEX float2
#endif

#ifdef _CUDA_ENABLED
	#define accGPUGetDeviceCount cudaGetDeviceCount
	#define accGPUDeviceProp cudaDeviceProp
	#define accGPUGetDeviceProperties cudaGetDeviceProperties
	#define accGPUDeviceSynchronize cudaDeviceSynchronize
	#define accGPUSetDevice cudaSetDevice
	#define accGPUMemGetInfo cudaMemGetInfo
	#define MlOptimiserAccGPU MlOptimiserCuda
	#define AutoPickerAccGPU AutoPickerCuda
#elif _HIP_ENABLED
	#define accGPUGetDeviceCount hipGetDeviceCount
	#define accGPUDeviceProp hipDeviceProp_t
	#define accGPUGetDeviceProperties hipGetDeviceProperties
	#define accGPUDeviceSynchronize hipDeviceSynchronize
	#define accGPUSetDevice hipSetDevice
	#define accGPUMemGetInfo hipMemGetInfo
	#define MlOptimiserAccGPU MlOptimiserHip
	#define AutoPickerAccGPU AutoPickerHip
#elif _SYCL_ENABLED
	#define MlOptimiserAccGPU MlOptimiserSYCL
#endif

#endif /* ACC_SETTINGS_H_ */
