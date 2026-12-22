// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef RELION_CUDA_ARCHITECTURE_POLICY_H
#define RELION_CUDA_ARCHITECTURE_POLICY_H

#ifdef _CUDA_ENABLED
#include <cuda_runtime.h>
#include <atomic>
#include <thread>
#endif

// Host-side runtime architecture dispatch policy (adapted from genisvalentin/relion, GPLv2).
// Multi-GPU safe: caches compute capability per CUDA device index (0..63).
// Device instruction guards still use __CUDA_ARCH__ independently per fatbin image.
namespace relion_cuda {

#ifdef RELION_CUDA_PROFILE_MAJOR
constexpr int buildMajor = RELION_CUDA_PROFILE_MAJOR;
#else
constexpr int buildMajor = 0;
#endif

constexpr bool allows(int deviceMajor, int minimumMajor)
{
	return (buildMajor == 0 || buildMajor >= minimumMajor) && deviceMajor >= minimumMajor;
}

constexpr bool allowsBatchedScoring(int computeMajor)
{
#ifdef RELION_PASCAL_FP32_GEMM
	return allows(computeMajor, 6);
#else
	return allows(computeMajor, 7);
#endif
}

constexpr bool allowsVoltaPaths(int computeMajor)
{
	return allows(computeMajor, 7);
}

constexpr bool allowsTf32(int computeMajor)
{
	return allows(computeMajor, 8);
}

struct DeviceProfile
{
	int major = 0;
	int minor = 0;
	int smCount = 1;
	int l2Bytes = 0;
};

constexpr bool isLargeL2(const DeviceProfile &p)
{
	return p.l2Bytes >= (32 << 20);
}

// Mid-or-large L2 (>= 16 MiB: RTX 4060 / A30 24 MB, A100 40 MB, Ada/Hopper/Blackwell 48-96 MB)
// vs tiny-L2 (3-6 MB Turing / Ampere consumer).
constexpr bool isMidOrLargeL2(const DeviceProfile &p)
{
	return p.l2Bytes >= (16 << 20);
}

#ifdef _CUDA_ENABLED
inline DeviceProfile queryDeviceProfileDirect(int dev)
{
	DeviceProfile p;
	int v = 0;
	cudaError_t err = cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMajor, dev);
	if (err == cudaSuccess)
		p.major = v;
	else
		cudaGetLastError();
	err = cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMinor, dev);
	if (err == cudaSuccess)
		p.minor = v;
	else
		cudaGetLastError();
	err = cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
	if (err == cudaSuccess)
	{
		if (v > 0)
			p.smCount = v;
	}
	else
	{
		cudaGetLastError();
	}
	err = cudaDeviceGetAttribute(&v, cudaDevAttrL2CacheSize, dev);
	if (err == cudaSuccess)
	{
		if (v > 0)
			p.l2Bytes = v;
	}
	else
	{
		cudaGetLastError();
	}
	return p;
}

inline const DeviceProfile& getDeviceProfile(int dev = -1)
{
	static const DeviceProfile fallback{};
	if (dev < 0)
	{
		cudaError_t err = cudaGetDevice(&dev);
		if (err != cudaSuccess || dev < 0)
		{
			if (err != cudaSuccess)
				cudaGetLastError();
			return fallback;
		}
	}
	static constexpr int kMaxDevs = 64;
	if (dev >= kMaxDevs)
	{
		static thread_local DeviceProfile overflow_profile;
		overflow_profile = queryDeviceProfileDirect(dev);
		return overflow_profile;
	}
	static std::atomic<int> state[kMaxDevs];
	static DeviceProfile profiles[kMaxDevs];
	if (state[dev].load(std::memory_order_acquire) == 2)
		return profiles[dev];

	int expected = 0;
	if (state[dev].compare_exchange_strong(expected, 1, std::memory_order_acq_rel, std::memory_order_acquire))
	{
		profiles[dev] = queryDeviceProfileDirect(dev);
		state[dev].store(2, std::memory_order_release);
		return profiles[dev];
	}
	while (state[dev].load(std::memory_order_acquire) != 2)
	{
		std::this_thread::yield();
	}
	return profiles[dev];
}

inline int deviceComputeMajor(int dev = -1)
{
	if (dev < 0)
	{
		if (cudaGetDevice(&dev) != cudaSuccess || dev < 0)
			return 0;
	}
	static constexpr int kMaxDevs = 64;
	static std::atomic<int> cache[kMaxDevs];
	if (dev < kMaxDevs)
	{
		int cached = cache[dev].load(std::memory_order_relaxed);
		if (cached > 0)
			return cached;
	}
	int major = 0;
	if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
		return 0;
	if (dev < kMaxDevs && major > 0)
		cache[dev].store(major, std::memory_order_relaxed);
	return major;
}
#else
inline const DeviceProfile& getDeviceProfile(int = -1)
{
	static const DeviceProfile fallback{};
	return fallback;
}
#endif

} // namespace relion_cuda

#endif // RELION_CUDA_ARCHITECTURE_POLICY_H
