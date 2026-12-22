// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * GPU FP64 cuFFT acceleration for 3D BackProjector::reconstruct().
 *
 ***************************************************************************/
#include "src/acc/cuda/cuda_reconstruct.h"
#include "src/acc/settings.h"
#include "src/error.h"

#ifdef _CUDA_ENABLED

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <cufft.h>
#include <iostream>
#include <locale>
#include <memory>
#include <mutex>
#include <sstream>
#include <sys/ipc.h>
#include <sys/sem.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

// Hash physical PCI bus ID (matching GpuPressureShm) so CUDA_VISIBLE_DEVICES remapping
// never causes unrelated GPUs to serialize or shared physical GPUs to skip serialization.
static uint32_t cudaHashPhysicalGpuId(int dev_id, uint32_t magic)
{
	uint32_t h = magic ^ (static_cast<uint32_t>(::getuid()) * 2654435761u);
	char pci_buf[64];
	std::memset(pci_buf, 0, sizeof(pci_buf));
	if (cudaDeviceGetPCIBusId(pci_buf, sizeof(pci_buf), dev_id) == cudaSuccess && pci_buf[0] != '\0')
	{
		// FNV-1a mix over PCI bus ID string
		uint32_t fnv = 2166136261u;
		for (size_t i = 0; pci_buf[i] != '\0' && i < sizeof(pci_buf); i++)
		{
			fnv ^= static_cast<uint8_t>(pci_buf[i]);
			fnv *= 16777619u;
		}
		h ^= fnv;
	}
	else
	{
		cudaGetLastError();
		h += static_cast<uint32_t>(dev_id);
	}
	return h;
}

bool CudaDeviceSemGuard::lock(int dev_id, uint32_t magic)
{
	unlock();
	const uint32_t mixed = cudaHashPhysicalGpuId(dev_id, magic);
	key_t key = static_cast<key_t>(mixed & 0x7FFFFFFFu);
	if (key == IPC_PRIVATE) key = 1;
	semid_ = ::semget(key, 1, IPC_CREAT | 0600);
	if (semid_ < 0)
		return false;

	struct sembuf op_lock[2];
	op_lock[0].sem_num = 0; op_lock[0].sem_op = 0; op_lock[0].sem_flg = 0;
	op_lock[1].sem_num = 0; op_lock[1].sem_op = 1; op_lock[1].sem_flg = SEM_UNDO;
	while (::semop(semid_, op_lock, 2) < 0)
	{
		if (errno == EINTR)
			continue;
		return false;
	}
	locked_ = true;
	return true;
}

void CudaDeviceSemGuard::unlock()
{
	if (locked_ && semid_ >= 0)
	{
		struct sembuf op_unlock[1];
		op_unlock[0].sem_num = 0;
		op_unlock[0].sem_op = -1;
		op_unlock[0].sem_flg = IPC_NOWAIT | SEM_UNDO;
		while (::semop(semid_, op_unlock, 1) < 0)
		{
			if (errno == EINTR)
				continue;
			break;
		}
		locked_ = false;
	}
}

CudaDeviceSemGuard::~CudaDeviceSemGuard()
{
	unlock();
}

namespace
{

inline bool isGpuReconstructDisabled()
{
	const char *env = std::getenv("RELION_NO_GPU_RECONSTRUCT");
	if (env == NULL || env[0] == '\0')
		return false;
	return !(env[0] == '0' && env[1] == '\0');
}

using GpuReconSemGuard = CudaDeviceSemGuard;

// -------------------- SPA-U4: Chunked Double-Buffered Pinned Async Staging --------------------

static void parallelHostMemcpy(void *dst, const void *src, size_t nbytes, int req_threads = 0)
{
	if (nbytes == 0)
		return;
#ifdef _OPENMP
	if (nbytes >= (4ULL << 20) && !omp_in_parallel())
	{
		int nthr = (req_threads > 0) ? req_threads : omp_get_max_threads();
		nthr = std::max(1, std::min(nthr, 8));
		if (nthr > 1)
		{
			uint8_t *d = static_cast<uint8_t *>(dst);
			const uint8_t *s = static_cast<const uint8_t *>(src);
			const size_t raw_step = (nbytes + static_cast<size_t>(nthr) - 1) / static_cast<size_t>(nthr);
			const size_t step = (raw_step + 4095ULL) & ~4095ULL;
			#pragma omp parallel num_threads(nthr)
			{
				const int tid = omp_get_thread_num();
				const size_t off = static_cast<size_t>(tid) * step;
				if (off < nbytes)
				{
					const size_t len = std::min(step, nbytes - off);
					std::memcpy(d + off, s + off, len);
				}
			}
			return;
		}
	}
#else
	(void)req_threads;
#endif
	std::memcpy(dst, src, nbytes);
}

struct PinnedBounceState
{
	std::mutex mtx;
	int dev_id = -1;
	uint8_t *buf[2] = {NULL, NULL};
	size_t chunk_bytes = 0;
	cudaStream_t stream = NULL;
	cudaEvent_t ev[2] = {NULL, NULL};
	cudaEvent_t ev_dep = NULL;
	bool init_failed = false;

	void releaseUnlocked()
	{
		if (buf[0] || buf[1] || ev[0] || ev[1] || ev_dep || stream)
		{
			int prev_dev = -1;
			cudaError_t derr = cudaGetDevice(&prev_dev);
			if (derr != cudaErrorCudartUnloading)
			{
				if (dev_id >= 0 && dev_id != prev_dev)
					cudaSetDevice(dev_id);
				if (stream)
					cudaStreamSynchronize(stream);
				if (ev_dep) { cudaEventDestroy(ev_dep); ev_dep = NULL; }
				for (int s = 0; s < 2; s++)
				{
					if (ev[s]) { cudaEventDestroy(ev[s]); ev[s] = NULL; }
					if (buf[s]) { cudaFreeHost(buf[s]); buf[s] = NULL; }
				}
				if (stream) { cudaStreamDestroy(stream); stream = NULL; }
				cudaGetLastError();
				if (dev_id >= 0 && prev_dev >= 0 && dev_id != prev_dev)
					cudaSetDevice(prev_dev);
			}
			else
			{
				ev_dep = NULL;
				for (int s = 0; s < 2; s++) { ev[s] = NULL; buf[s] = NULL; }
				stream = NULL;
			}
		}
		chunk_bytes = 0;
		init_failed = false;
	}

	~PinnedBounceState()
	{
		releaseUnlocked();
	}

	bool ensureAllocatedUnlocked(int target_dev)
	{
		if (buf[0] && buf[1] && stream && ev[0] && ev[1] && ev_dep && dev_id == target_dev)
			return true;
		if (init_failed && dev_id == target_dev)
			return false;
		releaseUnlocked();
		dev_id = target_dev;

		if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
		    cudaEventCreateWithFlags(&ev_dep, cudaEventDisableTiming) != cudaSuccess ||
		    cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) != cudaSuccess ||
		    cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) != cudaSuccess)
		{
			cudaGetLastError();
			releaseUnlocked();
			init_failed = true;
			return false;
		}

		// 2x 64 MiB pinned bounce buffers, gracefully stepping down if RLIMIT_MEMLOCK is tight
		const size_t try_sizes[3] = { 64ULL << 20, 32ULL << 20, 16ULL << 20 };
		for (int t = 0; t < 3; t++)
		{
			const size_t sz = try_sizes[t];
			if (cudaHostAlloc(&buf[0], sz, cudaHostAllocDefault) == cudaSuccess &&
			    cudaHostAlloc(&buf[1], sz, cudaHostAllocDefault) == cudaSuccess)
			{
				chunk_bytes = sz;
				return true;
			}
			for (int s = 0; s < 2; s++)
			{
				if (buf[s]) { cudaFreeHost(buf[s]); buf[s] = NULL; }
			}
			cudaGetLastError();
		}
		releaseUnlocked();
		init_failed = true;
		return false;
	}
};

struct PinnedBouncePool
{
	std::mutex map_mtx;
	std::unordered_map<int, std::unique_ptr<PinnedBounceState>> by_dev;

	PinnedBounceState *get(int dev_id)
	{
		std::lock_guard<std::mutex> lk(map_mtx);
		auto &ptr = by_dev[dev_id];
		if (!ptr)
			ptr.reset(new PinnedBounceState());
		return ptr.get();
	}

	void tryReleaseDevice(int dev_id)
	{
		PinnedBounceState *st = NULL;
		{
			std::lock_guard<std::mutex> lk(map_mtx);
			auto it = by_dev.find(dev_id);
			if (it != by_dev.end())
				st = it->second.get();
		}
		if (st)
		{
			std::unique_lock<std::mutex> ulk(st->mtx, std::try_to_lock);
			if (ulk.owns_lock())
				st->releaseUnlocked();
		}
	}
};

static PinnedBouncePool &getPinnedBouncePool()
{
	static PinnedBouncePool pool;
	return pool;
}

static void tryReleaseSymmCacheForDevice(int dev_id);

static void releaseAuxGpuCachesForDevice(int dev_id)
{
	tryReleaseSymmCacheForDevice(dev_id);
	getPinnedBouncePool().tryReleaseDevice(dev_id);
}

// Reusable per-device double-buffered pinned async H2D/D2H staging overlapping OpenMP host memcpy
// of chunk k+/-1 with true async PCIe DMA of chunk k on a non-blocking stream.
// Caller must already have cudaSetDevice(dev_id) active.
// On return (true), all DMA + host copies are complete and visible to any stream.
static bool copyHostDevicePinnedAsync(
	int dev_id,
	void *dst,
	const void *src,
	size_t nbytes,
	cudaMemcpyKind kind,
	cudaStream_t dep_stream = 0,
	int req_threads = 0)
{
	if (nbytes == 0)
		return true;
	if (!dst || !src)
		return false;

	// Tiny transfers do not benefit from double-buffered bounce staging
	if (nbytes < (256ULL << 10))
	{
		if (cudaMemcpyAsync(dst, src, nbytes, kind, dep_stream) != cudaSuccess ||
		    cudaStreamSynchronize(dep_stream) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}
		return true;
	}

	PinnedBounceState *pb = getPinnedBouncePool().get(dev_id);
	std::lock_guard<std::mutex> lk(pb->mtx);

	if (!pb->ensureAllocatedUnlocked(dev_id))
	{
		// Clean fallback if pinned host memory is denied by OS limits
		if (cudaMemcpyAsync(dst, src, nbytes, kind, dep_stream) != cudaSuccess ||
		    cudaStreamSynchronize(dep_stream) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}
		return true;
	}

	const size_t chunk = pb->chunk_bytes;
	const size_t nchunks = (nbytes + chunk - 1) / chunk;

	// Order pb->stream strictly after pending work on dep_stream without blocking CPU
	if (cudaEventRecord(pb->ev_dep, dep_stream) != cudaSuccess ||
	    cudaStreamWaitEvent(pb->stream, pb->ev_dep, 0) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}

	if (kind == cudaMemcpyHostToDevice)
	{
		uint8_t *d_base = static_cast<uint8_t *>(dst);
		const uint8_t *h_base = static_cast<const uint8_t *>(src);

		for (size_t c = 0; c < nchunks; c++)
		{
			const int slot = static_cast<int>(c & 1ULL);
			if (c >= 2)
			{
				if (cudaEventSynchronize(pb->ev[slot]) != cudaSuccess)
				{
					cudaStreamSynchronize(pb->stream);
					cudaGetLastError();
					return false;
				}
			}
			const size_t off = c * chunk;
			const size_t len = std::min(chunk, nbytes - off);
			parallelHostMemcpy(pb->buf[slot], h_base + off, len, req_threads);
			if (cudaMemcpyAsync(d_base + off, pb->buf[slot], len, cudaMemcpyHostToDevice, pb->stream) != cudaSuccess ||
			    cudaEventRecord(pb->ev[slot], pb->stream) != cudaSuccess)
			{
				cudaStreamSynchronize(pb->stream);
				cudaGetLastError();
				return false;
			}
		}
		// FIFO stream: synchronizing the final chunk event ensures all prior chunks finished DMA
		const int last_slot = static_cast<int>((nchunks - 1) & 1ULL);
		if (cudaEventSynchronize(pb->ev[last_slot]) != cudaSuccess)
		{
			cudaStreamSynchronize(pb->stream);
			cudaGetLastError();
			return false;
		}
		return true;
	}
	else if (kind == cudaMemcpyDeviceToHost)
	{
		uint8_t *h_base = static_cast<uint8_t *>(dst);
		const uint8_t *d_base = static_cast<const uint8_t *>(src);

		const size_t len0 = std::min(chunk, nbytes);
		if (cudaMemcpyAsync(pb->buf[0], d_base, len0, cudaMemcpyDeviceToHost, pb->stream) != cudaSuccess ||
		    cudaEventRecord(pb->ev[0], pb->stream) != cudaSuccess)
		{
			cudaStreamSynchronize(pb->stream);
			cudaGetLastError();
			return false;
		}

		for (size_t c = 0; c < nchunks; c++)
		{
			const int slot = static_cast<int>(c & 1ULL);
			if (c + 1 < nchunks)
			{
				const int next_slot = slot ^ 1;
				const size_t next_off = (c + 1) * chunk;
				const size_t next_len = std::min(chunk, nbytes - next_off);
				if (cudaMemcpyAsync(pb->buf[next_slot], d_base + next_off, next_len, cudaMemcpyDeviceToHost, pb->stream) != cudaSuccess ||
				    cudaEventRecord(pb->ev[next_slot], pb->stream) != cudaSuccess)
				{
					cudaStreamSynchronize(pb->stream);
					cudaGetLastError();
					return false;
				}
			}
			if (cudaEventSynchronize(pb->ev[slot]) != cudaSuccess)
			{
				cudaStreamSynchronize(pb->stream);
				cudaGetLastError();
				return false;
			}
			const size_t off = c * chunk;
			const size_t len = std::min(chunk, nbytes - off);
			parallelHostMemcpy(h_base + off, pb->buf[slot], len, req_threads);
		}
		return true;
	}

	return false;
}

// -------------------- Phase A Kernels (Exact FP64) --------------------

__global__ void k_initFnewweightAndFconv(
	const double * __restrict__ d_Fweight,
	double * __restrict__ d_Fnewweight,
	cufftDoubleComplex * __restrict__ d_Fconv,
	int pad_size,
	int fxdim,
	int max_r2)
{
	const size_t total = static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size) * static_cast<size_t>(fxdim);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const size_t xy = static_cast<size_t>(pad_size) * static_cast<size_t>(fxdim);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int k = static_cast<int>(idx / xy);
		const size_t rem = idx - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(fxdim));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(fxdim));

		const int kp = (k < fxdim) ? k : (k - pad_size);
		const int ip = (i < fxdim) ? i : (i - pad_size);
		const long long r2 = static_cast<long long>(kp) * kp + static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;

		const double nw = (r2 < static_cast<long long>(max_r2)) ? 1.0 : 0.0;
		d_Fnewweight[idx] = nw;
		cufftDoubleComplex c;
		c.x = nw * d_Fweight[idx];
		c.y = 0.0;
		d_Fconv[idx] = c;
	}
}

__global__ void k_prepareFconv(
	const double * __restrict__ d_Fweight,
	const double * __restrict__ d_Fnewweight,
	cufftDoubleComplex * __restrict__ d_Fconv,
	size_t total)
{
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		cufftDoubleComplex c;
		c.x = d_Fnewweight[idx] * d_Fweight[idx];
		c.y = 0.0;
		d_Fconv[idx] = c;
	}
}

// In-place real array has row pitch = 2 * (pad_size/2 + 1) doubles, active columns j in [0, pad_size)
__global__ void k_convoluteBlobRealSpace3D(
	double * __restrict__ d_Mconv,
	const double * __restrict__ d_blob_lut_scaled,
	int pad_size,
	int real_pitch)
{
	const int padhdim = pad_size / 2;
	const size_t total = static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const size_t plane = static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int k = static_cast<int>(idx / plane);
		const size_t rem = idx - static_cast<size_t>(k) * plane;
		const int i = static_cast<int>(rem / static_cast<size_t>(pad_size));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(pad_size));

		// Matches BackProjector::convoluteBlobRealSpace: kp = (k < pad_size/2) ? k : k - pad_size
		const int kp = (k < padhdim) ? k : (k - pad_size);
		const int ip = (i < padhdim) ? i : (i - pad_size);
		const int jp = (j < padhdim) ? j : (j - pad_size);
		const size_t r2 = static_cast<size_t>(kp * kp + ip * ip + jp * jp);

		const size_t pitch_idx = (static_cast<size_t>(k) * static_cast<size_t>(pad_size) + static_cast<size_t>(i))
		                       * static_cast<size_t>(real_pitch) + static_cast<size_t>(j);
		d_Mconv[pitch_idx] *= d_blob_lut_scaled[r2];
	}
}

// 2D-grid variant avoiding 64-bit integer divisions: blockIdx.y = k in [0, pad_size), blockIdx.x tiles (i, j)
__global__ void k_convoluteBlobRealSpace3DFast(
	double * __restrict__ d_Mconv,
	const double * __restrict__ d_blob_lut_scaled,
	int pad_size,
	int real_pitch)
{
	const int k = static_cast<int>(blockIdx.y);
	const int padhdim = pad_size / 2;
	const int kp = (k < padhdim) ? k : (k - pad_size);
	const size_t kp2 = static_cast<size_t>(kp) * static_cast<size_t>(kp);
	const size_t plane = static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size);
	const size_t k_row_base = static_cast<size_t>(k) * static_cast<size_t>(pad_size);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t rem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; rem < plane; rem += stride)
	{
		const unsigned int rem32 = static_cast<unsigned int>(rem);
		const unsigned int p32 = static_cast<unsigned int>(pad_size);
		const int i = static_cast<int>(rem32 / p32);
		const int j = static_cast<int>(rem32 - static_cast<unsigned int>(i) * p32);

		const int ip = (i < padhdim) ? i : (i - pad_size);
		const int jp = (j < padhdim) ? j : (j - pad_size);
		const size_t r2 = kp2 + static_cast<size_t>(ip * ip + jp * jp);

		const size_t pitch_idx = (k_row_base + static_cast<size_t>(i)) * static_cast<size_t>(real_pitch) + static_cast<size_t>(j);
		d_Mconv[pitch_idx] *= d_blob_lut_scaled[r2];
	}
}

__global__ void k_updateFnewweight3D(
	const cufftDoubleComplex * __restrict__ d_Fconv,
	double * __restrict__ d_Fnewweight,
	int pad_size,
	int fxdim,
	int max_r2)
{
	const size_t total = static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size) * static_cast<size_t>(fxdim);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const size_t xy = static_cast<size_t>(pad_size) * static_cast<size_t>(fxdim);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int k = static_cast<int>(idx / xy);
		const size_t rem = idx - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(fxdim));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(fxdim));

		// Matches FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fconv): kp = (k < fxdim) ? k : k - pad_size
		const int kp = (k < fxdim) ? k : (k - pad_size);
		const int ip = (i < fxdim) ? i : (i - pad_size);
		const long long r2 = static_cast<long long>(kp) * kp + static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;
		if (r2 < static_cast<long long>(max_r2))
		{
			const cufftDoubleComplex c = d_Fconv[idx];
			const double w = fmax(1e-6, hypot(c.x, c.y));
			d_Fnewweight[idx] /= w;
		}
	}
}

// -------------------- Phase B Kernels (Exact FP64) --------------------

// Upsize windowFourierTransform (out_x > in_x) fused with CenterFFTbySign (d_out must be zero-initialized)
__global__ void k_windowFourierUpsizeAndCenterSign(
	const cufftDoubleComplex * __restrict__ d_in,
	cufftDoubleComplex * __restrict__ d_out,
	int in_dim,
	int in_x,
	int out_dim,
	int out_x)
{
	const long long max_r2 = static_cast<long long>(in_x - 1) * static_cast<long long>(in_x - 1);
	const size_t total = static_cast<size_t>(in_dim) * static_cast<size_t>(in_dim) * static_cast<size_t>(in_x);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const size_t in_xy = static_cast<size_t>(in_dim) * static_cast<size_t>(in_x);
	const size_t out_xy = static_cast<size_t>(out_dim) * static_cast<size_t>(out_x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int k = static_cast<int>(idx / in_xy);
		const size_t rem = idx - static_cast<size_t>(k) * in_xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(in_x));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(in_x));

		const int kp = (k < in_x) ? k : (k - in_dim);
		const int ip = (i < in_x) ? i : (i - in_dim);
		const long long r2 = static_cast<long long>(kp) * kp + static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;
		if (r2 <= max_r2)
		{
			const int ok = (kp < 0) ? (kp + out_dim) : kp;
			const int oi = (ip < 0) ? (ip + out_dim) : ip;
			const int oj = j;
			cufftDoubleComplex v = d_in[idx];
			if (((ok + oi + oj) & 1) != 0)
			{
				v.x = -v.x;
				v.y = -v.y;
			}
			const size_t oidx = static_cast<size_t>(ok) * out_xy + static_cast<size_t>(oi) * static_cast<size_t>(out_x) + static_cast<size_t>(oj);
			d_out[oidx] = v;
		}
	}
}

// Downsize or equal-size windowFourierTransform (out_x <= in_x) fused with CenterFFTbySign
__global__ void k_windowFourierDownsizeAndCenterSign(
	const cufftDoubleComplex * __restrict__ d_in,
	cufftDoubleComplex * __restrict__ d_out,
	int in_dim,
	int in_x,
	int out_dim,
	int out_x)
{
	const size_t total = static_cast<size_t>(out_dim) * static_cast<size_t>(out_dim) * static_cast<size_t>(out_x);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const size_t in_xy = static_cast<size_t>(in_dim) * static_cast<size_t>(in_x);
	const size_t out_xy = static_cast<size_t>(out_dim) * static_cast<size_t>(out_x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int k = static_cast<int>(idx / out_xy);
		const size_t rem = idx - static_cast<size_t>(k) * out_xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(out_x));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(out_x));

		const int kp = (k < out_x) ? k : (k - out_dim);
		const int ip = (i < out_x) ? i : (i - out_dim);
		const int ik = (kp < 0) ? (kp + in_dim) : kp;
		const int ii = (ip < 0) ? (ip + in_dim) : ip;

		const size_t iidx = static_cast<size_t>(ik) * in_xy + static_cast<size_t>(ii) * static_cast<size_t>(in_x) + static_cast<size_t>(j);
		cufftDoubleComplex v = d_in[iidx];
		if (((k + i + j) & 1) != 0)
		{
			v.x = -v.x;
			v.y = -v.y;
		}
		d_out[idx] = v;
	}
}

// -------------------- Exact FP64 Slab/Pencil 3D cuFFT Kernels --------------------

__global__ void k_gatherZPencils(
	const cufftDoubleComplex * __restrict__ d_buf,
	cufftDoubleComplex * __restrict__ d_pencil,
	int N,
	size_t xy_stride,
	size_t p0,
	int batch)
{
	const size_t total = static_cast<size_t>(batch) * static_cast<size_t>(N);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int b = static_cast<int>(idx / static_cast<size_t>(N));
		const int k = static_cast<int>(idx - static_cast<size_t>(b) * static_cast<size_t>(N));
		d_pencil[idx] = d_buf[static_cast<size_t>(k) * xy_stride + (p0 + static_cast<size_t>(b))];
	}
}

__global__ void k_scatterZPencils(
	const cufftDoubleComplex * __restrict__ d_pencil,
	cufftDoubleComplex * __restrict__ d_buf,
	int N,
	size_t xy_stride,
	size_t p0,
	int batch)
{
	const size_t total = static_cast<size_t>(batch) * static_cast<size_t>(N);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int b = static_cast<int>(idx / static_cast<size_t>(N));
		const int k = static_cast<int>(idx - static_cast<size_t>(b) * static_cast<size_t>(N));
		d_buf[static_cast<size_t>(k) * xy_stride + (p0 + static_cast<size_t>(b))] = d_pencil[idx];
	}
}

// Coalesced 16x16 shared-memory tiled Z-pencil gather/scatter (100% coalesced 256B loads/stores, 0 bank conflicts).
// Replaces ~9.4 MB strided per-warp accesses on 1083^3 volumes while remaining bit-identical to k_gatherZPencils/k_scatterZPencils.
__global__ void k_gatherZPencilsTiled(
	const cufftDoubleComplex * __restrict__ d_buf,
	cufftDoubleComplex * __restrict__ d_pencil,
	int N,
	size_t xy_stride,
	size_t p0,
	int batch)
{
	__shared__ cufftDoubleComplex tile[16][17];
	const int b0 = static_cast<int>(blockIdx.x) * 16;
	const int k0 = static_cast<int>(blockIdx.y) * 16;
	const int tx = static_cast<int>(threadIdx.x);
	const int ty = static_cast<int>(threadIdx.y);

	const int b_in = b0 + tx;
	const int k_in = k0 + ty;
	if (b_in < batch && k_in < N)
		tile[ty][tx] = d_buf[static_cast<size_t>(k_in) * xy_stride + (p0 + static_cast<size_t>(b_in))];
	__syncthreads();

	const int b_out = b0 + ty;
	const int k_out = k0 + tx;
	if (b_out < batch && k_out < N)
		d_pencil[static_cast<size_t>(b_out) * static_cast<size_t>(N) + static_cast<size_t>(k_out)] = tile[tx][ty];
}

__global__ void k_scatterZPencilsTiled(
	const cufftDoubleComplex * __restrict__ d_pencil,
	cufftDoubleComplex * __restrict__ d_buf,
	int N,
	size_t xy_stride,
	size_t p0,
	int batch)
{
	__shared__ cufftDoubleComplex tile[16][17];
	const int b0 = static_cast<int>(blockIdx.x) * 16;
	const int k0 = static_cast<int>(blockIdx.y) * 16;
	const int tx = static_cast<int>(threadIdx.x);
	const int ty = static_cast<int>(threadIdx.y);

	const int b_in = b0 + ty;
	const int k_in = k0 + tx;
	if (b_in < batch && k_in < N)
		tile[ty][tx] = d_pencil[static_cast<size_t>(b_in) * static_cast<size_t>(N) + static_cast<size_t>(k_in)];
	__syncthreads();

	const int b_out = b0 + tx;
	const int k_out = k0 + ty;
	if (b_out < batch && k_out < N)
		d_buf[static_cast<size_t>(k_out) * xy_stride + (p0 + static_cast<size_t>(b_out))] = tile[tx][ty];
}

// Iter-0 start slab kernel: initializes Fconv directly from Fweight without D2H-staging constant Fnewweight_0.
__global__ void k_initFconvOnlyIter0Slab(
	const double * __restrict__ d_fw_slab,
	cufftDoubleComplex * __restrict__ d_fconv_slab,
	int pad_size,
	int fxdim,
	int max_r2,
	int z0,
	int cur_z)
{
	const int kz = static_cast<int>(blockIdx.y);
	if (kz >= cur_z) return;
	const int k = z0 + kz;
	const int kp = (k < fxdim) ? k : (k - pad_size);
	const long long kp2 = static_cast<long long>(kp) * kp;
	const size_t xy = static_cast<size_t>(pad_size) * static_cast<size_t>(fxdim);
	const size_t z_off = static_cast<size_t>(kz) * xy;
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const long long max_r2_ll = static_cast<long long>(max_r2);

	for (size_t rem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; rem < xy; rem += stride)
	{
		const int i = static_cast<int>(rem / static_cast<size_t>(fxdim));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(fxdim));
		const int ip = (i < fxdim) ? i : (i - pad_size);
		const long long r2 = kp2 + static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;
		const double nw = (r2 < max_r2_ll) ? 1.0 : 0.0;
		const size_t idx = z_off + rem;
		cufftDoubleComplex c;
		c.x = nw * d_fw_slab[idx];
		c.y = 0.0;
		d_fconv_slab[idx] = c;
	}
}

// Fused end-of-iteration update + next-iteration prepare slab kernel (eliminates 1 full-volume H2D per iter).
__global__ void k_updateAndPrepareFconv3DSlab(
	cufftDoubleComplex * __restrict__ d_fconv_slab,
	double * __restrict__ d_fnw_slab,
	const double * __restrict__ d_fw_slab,
	int pad_size,
	int fxdim,
	int max_r2,
	int z0,
	int cur_z,
	bool fnw_is_init_unit,
	bool prepare_next)
{
	const int kz = static_cast<int>(blockIdx.y);
	if (kz >= cur_z) return;
	const int k = z0 + kz;
	const int kp = (k < fxdim) ? k : (k - pad_size);
	const long long kp2 = static_cast<long long>(kp) * kp;
	const size_t xy = static_cast<size_t>(pad_size) * static_cast<size_t>(fxdim);
	const size_t z_off = static_cast<size_t>(kz) * xy;
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const long long max_r2_ll = static_cast<long long>(max_r2);

	for (size_t rem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; rem < xy; rem += stride)
	{
		const int i = static_cast<int>(rem / static_cast<size_t>(fxdim));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(fxdim));
		const int ip = (i < fxdim) ? i : (i - pad_size);
		const long long r2 = kp2 + static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;
		const size_t idx = z_off + rem;
		const bool inside = (r2 < max_r2_ll);

		double fnw = fnw_is_init_unit ? (inside ? 1.0 : 0.0) : d_fnw_slab[idx];
		if (inside)
		{
			const cufftDoubleComplex c = d_fconv_slab[idx];
			const double w = fmax(1e-6, hypot(c.x, c.y));
			fnw /= w;
		}
		d_fnw_slab[idx] = fnw;
		if (prepare_next)
		{
			cufftDoubleComplex out_c;
			out_c.x = fnw * d_fw_slab[idx];
			out_c.y = 0.0;
			d_fconv_slab[idx] = out_c;
		}
	}
}

__global__ void k_initFnewweightAndFconvSlab(
	const double * __restrict__ d_fw_slab,
	double * __restrict__ d_fnw_slab,
	cufftDoubleComplex * __restrict__ d_fconv_slab,
	int pad_size,
	int fxdim,
	int max_r2,
	int z0,
	int cur_z)
{
	const size_t xy = static_cast<size_t>(pad_size) * static_cast<size_t>(fxdim);
	const size_t total = static_cast<size_t>(cur_z) * xy;
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int kz = static_cast<int>(idx / xy);
		const int k = z0 + kz;
		const size_t rem = idx - static_cast<size_t>(kz) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(fxdim));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(fxdim));

		const int kp = (k < fxdim) ? k : (k - pad_size);
		const int ip = (i < fxdim) ? i : (i - pad_size);
		const long long r2 = static_cast<long long>(kp) * kp + static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;

		const double nw = (r2 < static_cast<long long>(max_r2)) ? 1.0 : 0.0;
		d_fnw_slab[idx] = nw;
		cufftDoubleComplex c;
		c.x = nw * d_fw_slab[idx];
		c.y = 0.0;
		d_fconv_slab[idx] = c;
	}
}

__global__ void k_updateFnewweight3DSlab(
	const cufftDoubleComplex * __restrict__ d_fconv_slab,
	double * __restrict__ d_fnw_slab,
	int pad_size,
	int fxdim,
	int max_r2,
	int z0,
	int cur_z)
{
	const size_t xy = static_cast<size_t>(pad_size) * static_cast<size_t>(fxdim);
	const size_t total = static_cast<size_t>(cur_z) * xy;
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int kz = static_cast<int>(idx / xy);
		const int k = z0 + kz;
		const size_t rem = idx - static_cast<size_t>(kz) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(fxdim));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(fxdim));

		const int kp = (k < fxdim) ? k : (k - pad_size);
		const int ip = (i < fxdim) ? i : (i - pad_size);
		const long long r2 = static_cast<long long>(kp) * kp + static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;
		if (r2 < static_cast<long long>(max_r2))
		{
			const cufftDoubleComplex c = d_fconv_slab[idx];
			const double w = fmax(1e-6, hypot(c.x, c.y));
			d_fnw_slab[idx] /= w;
		}
	}
}

__global__ void k_windowFourierUpsizeAndCenterSignSlab(
	const cufftDoubleComplex * __restrict__ d_in_slab,
	cufftDoubleComplex * __restrict__ d_out,
	int in_dim,
	int in_x,
	int out_dim,
	int out_x,
	int z0,
	int cur_z)
{
	const long long max_r2 = static_cast<long long>(in_x - 1) * static_cast<long long>(in_x - 1);
	const size_t in_xy = static_cast<size_t>(in_dim) * static_cast<size_t>(in_x);
	const size_t out_xy = static_cast<size_t>(out_dim) * static_cast<size_t>(out_x);
	const size_t total = static_cast<size_t>(cur_z) * in_xy;
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int kz = static_cast<int>(idx / in_xy);
		const int k = z0 + kz;
		const size_t rem = idx - static_cast<size_t>(kz) * in_xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(in_x));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(in_x));

		const int kp = (k < in_x) ? k : (k - in_dim);
		const int ip = (i < in_x) ? i : (i - in_dim);
		const long long r2 = static_cast<long long>(kp) * kp + static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;
		if (r2 <= max_r2)
		{
			const int ok = (kp < 0) ? (kp + out_dim) : kp;
			const int oi = (ip < 0) ? (ip + out_dim) : ip;
			const int oj = j;
			cufftDoubleComplex v = d_in_slab[idx];
			if (((ok + oi + oj) & 1) != 0)
			{
				v.x = -v.x;
				v.y = -v.y;
			}
			const size_t oidx = static_cast<size_t>(ok) * out_xy + static_cast<size_t>(oi) * static_cast<size_t>(out_x) + static_cast<size_t>(oj);
			d_out[oidx] = v;
		}
	}
}

__global__ void k_windowFourierDownsizeAndCenterSignSlab(
	const cufftDoubleComplex * __restrict__ d_in_slab,
	cufftDoubleComplex * __restrict__ d_out,
	int in_dim,
	int in_x,
	int out_dim,
	int out_x,
	int out_z0,
	int cur_z)
{
	const size_t in_xy = static_cast<size_t>(in_dim) * static_cast<size_t>(in_x);
	const size_t out_xy = static_cast<size_t>(out_dim) * static_cast<size_t>(out_x);
	const size_t total = static_cast<size_t>(cur_z) * out_xy;
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int kz = static_cast<int>(idx / out_xy);
		const int k = out_z0 + kz;
		const size_t rem = idx - static_cast<size_t>(kz) * out_xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(out_x));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(out_x));

		const int ip = (i < out_x) ? i : (i - out_dim);
		const int ii = (ip < 0) ? (ip + in_dim) : ip;

		const size_t iidx = static_cast<size_t>(kz) * in_xy + static_cast<size_t>(ii) * static_cast<size_t>(in_x) + static_cast<size_t>(j);
		cufftDoubleComplex v = d_in_slab[iidx];
		if (((k + i + j) & 1) != 0)
		{
			v.x = -v.x;
			v.y = -v.y;
		}
		const size_t oidx = static_cast<size_t>(k) * out_xy + static_cast<size_t>(i) * static_cast<size_t>(out_x) + static_cast<size_t>(j);
		d_out[oidx] = v;
	}
}

// Reusable exact FP64 2D-XY + 1D-Z slab/pencil 3D cuFFT executor.
// Replaces multi-GB 3D Bluestein workspaces (17-34 GiB at 512^3) with ~100-300 MiB total workspace.
// v5.0.4: supports double-buffered 2-stream Z-pencil/2D-XY overlap + coalesced 16x16 tiled Z-transpose.
struct SlabFft3DExecutor
{
	int N = 0;
	int fxdim = 0;
	int real_pitch = 0;
	int slab_z = 0;
	int tail_z = 0;
	int pencil_batch = 0;
	int pencil_tail = 0;
	int num_streams = 1;
	bool need_d2z = false;
	bool use_tiled_transpose = false;

	cudaStream_t streams[2] = {0, 0};
	bool has_streams[2] = {false, false};

	cufftHandle p1d_full[2] = {0, 0}, p1d_tail[2] = {0, 0};
	cufftHandle p2d_z2d_full[2] = {0, 0}, p2d_z2d_tail[2] = {0, 0};
	cufftHandle p2d_d2z_full[2] = {0, 0}, p2d_d2z_tail[2] = {0, 0};
	bool has_p1d_full[2] = {false, false}, has_p1d_tail[2] = {false, false};
	bool has_p2d_z2d_full[2] = {false, false}, has_p2d_z2d_tail[2] = {false, false};
	bool has_p2d_d2z_full[2] = {false, false}, has_p2d_d2z_tail[2] = {false, false};

	cufftDoubleComplex *d_pencil[2] = {NULL, NULL};
	void *d_work[2] = {NULL, NULL};
	size_t ws_bytes = 0;
	size_t pencil_bytes = 0;

	void destroy()
	{
		if (has_p1d_full[0] || has_p2d_z2d_full[0] || has_streams[0] || has_streams[1])
			cudaDeviceSynchronize();
		for (int s = 0; s < 2; s++)
		{
			if (has_p1d_full[s])     { cufftDestroy(p1d_full[s]);     has_p1d_full[s] = false; }
			if (has_p1d_tail[s])     { cufftDestroy(p1d_tail[s]);     has_p1d_tail[s] = false; }
			if (has_p2d_z2d_full[s]) { cufftDestroy(p2d_z2d_full[s]); has_p2d_z2d_full[s] = false; }
			if (has_p2d_z2d_tail[s]) { cufftDestroy(p2d_z2d_tail[s]); has_p2d_z2d_tail[s] = false; }
			if (has_p2d_d2z_full[s]) { cufftDestroy(p2d_d2z_full[s]); has_p2d_d2z_full[s] = false; }
			if (has_p2d_d2z_tail[s]) { cufftDestroy(p2d_d2z_tail[s]); has_p2d_d2z_tail[s] = false; }
			if (d_work[s])   { cudaFree(d_work[s]);   d_work[s] = NULL; }
			if (d_pencil[s]) { cudaFree(d_pencil[s]); d_pencil[s] = NULL; }
			if (has_streams[s]) { cudaStreamDestroy(streams[s]); streams[s] = 0; has_streams[s] = false; }
		}
		num_streams = 1;
		ws_bytes = 0;
		pencil_bytes = 0;
	}

	~SlabFft3DExecutor() { destroy(); }

	bool createPlans(int n_dim, bool with_d2z, int req_slab_z, int req_pencil_batch,
	                 int req_streams = 1, bool tiled = false)
	{
		destroy();
		N = n_dim;
		fxdim = N / 2 + 1;
		real_pitch = 2 * fxdim;
		need_d2z = with_d2z;
		num_streams = (req_streams >= 2) ? 2 : 1;
		use_tiled_transpose = tiled;

		const size_t total_pencils = static_cast<size_t>(N) * static_cast<size_t>(fxdim);
		slab_z = std::max(1, std::min(req_slab_z, N));
		tail_z = N % slab_z;
		pencil_batch = static_cast<int>(std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(req_pencil_batch), total_pencils)));
		pencil_tail = static_cast<int>(total_pencils % static_cast<size_t>(pencil_batch));

		if (num_streams == 2)
		{
			for (int s = 0; s < 2; s++)
			{
				if (cudaStreamCreateWithFlags(&streams[s], cudaStreamNonBlocking) != cudaSuccess)
				{
					destroy();
					return false;
				}
				has_streams[s] = true;
			}
		}

		long long int n1[1] = {N};
		long long int n2[2] = {N, N};
		long long int c_embed2[2] = {N, fxdim};
		long long int r_embed2[2] = {N, real_pitch};
		const long long int cdist2 = static_cast<long long int>(N) * static_cast<long long int>(fxdim);
		const long long int rdist2 = static_cast<long long int>(N) * static_cast<long long int>(real_pitch);

		size_t ws = 0, ws_max = 0;
		auto make1d = [&](cufftHandle &h, bool &flag, int batch, cudaStream_t st) -> bool {
			if (cufftCreate(&h) != CUFFT_SUCCESS) return false;
			flag = true;
			if (cufftSetAutoAllocation(h, 0) != CUFFT_SUCCESS) return false;
			if (cufftMakePlanMany64(h, 1, n1, NULL, 1, N, NULL, 1, N, CUFFT_Z2Z, batch, &ws) != CUFFT_SUCCESS) return false;
			if (st != 0 && cufftSetStream(h, st) != CUFFT_SUCCESS) return false;
			ws_max = std::max(ws_max, ws);
			return true;
		};
		auto make2d = [&](cufftHandle &h, bool &flag, cufftType type, int batch, cudaStream_t st) -> bool {
			if (cufftCreate(&h) != CUFFT_SUCCESS) return false;
			flag = true;
			if (cufftSetAutoAllocation(h, 0) != CUFFT_SUCCESS) return false;
			const long long int *inembed = (type == CUFFT_Z2D) ? c_embed2 : r_embed2;
			const long long int *onembed = (type == CUFFT_Z2D) ? r_embed2 : c_embed2;
			const long long int idist = (type == CUFFT_Z2D) ? cdist2 : rdist2;
			const long long int odist = (type == CUFFT_Z2D) ? rdist2 : cdist2;
			if (cufftMakePlanMany64(h, 2, n2, const_cast<long long int*>(inembed), 1, idist,
			                       const_cast<long long int*>(onembed), 1, odist, type, batch, &ws) != CUFFT_SUCCESS)
				return false;
			if (st != 0 && cufftSetStream(h, st) != CUFFT_SUCCESS) return false;
			ws_max = std::max(ws_max, ws);
			return true;
		};

		for (int s = 0; s < num_streams; s++)
		{
			cudaStream_t st = has_streams[s] ? streams[s] : 0;
			if (!make1d(p1d_full[s], has_p1d_full[s], pencil_batch, st)) { destroy(); return false; }
			if (pencil_tail > 0 && !make1d(p1d_tail[s], has_p1d_tail[s], pencil_tail, st)) { destroy(); return false; }
			if (!make2d(p2d_z2d_full[s], has_p2d_z2d_full[s], CUFFT_Z2D, slab_z, st)) { destroy(); return false; }
			if (tail_z > 0 && !make2d(p2d_z2d_tail[s], has_p2d_z2d_tail[s], CUFFT_Z2D, tail_z, st)) { destroy(); return false; }
			if (need_d2z)
			{
				if (!make2d(p2d_d2z_full[s], has_p2d_d2z_full[s], CUFFT_D2Z, slab_z, st)) { destroy(); return false; }
				if (tail_z > 0 && !make2d(p2d_d2z_tail[s], has_p2d_d2z_tail[s], CUFFT_D2Z, tail_z, st)) { destroy(); return false; }
			}
		}

		ws_bytes = ws_max;
		pencil_bytes = static_cast<size_t>(pencil_batch) * static_cast<size_t>(N) * sizeof(cufftDoubleComplex);
		return true;
	}

	size_t auxBytes() const { return static_cast<size_t>(num_streams) * (ws_bytes + pencil_bytes); }

	bool allocAux()
	{
		for (int s = 0; s < num_streams; s++)
		{
			if (cudaMalloc(&d_pencil[s], pencil_bytes) != cudaSuccess)
				return false;
			if (ws_bytes > 0)
			{
				if (cudaMalloc(&d_work[s], ws_bytes) != cudaSuccess)
					return false;
				if (cufftSetWorkArea(p1d_full[s], d_work[s]) != CUFFT_SUCCESS) return false;
				if (has_p1d_tail[s] && cufftSetWorkArea(p1d_tail[s], d_work[s]) != CUFFT_SUCCESS) return false;
				if (cufftSetWorkArea(p2d_z2d_full[s], d_work[s]) != CUFFT_SUCCESS) return false;
				if (has_p2d_z2d_tail[s] && cufftSetWorkArea(p2d_z2d_tail[s], d_work[s]) != CUFFT_SUCCESS) return false;
				if (has_p2d_d2z_full[s] && cufftSetWorkArea(p2d_d2z_full[s], d_work[s]) != CUFFT_SUCCESS) return false;
				if (has_p2d_d2z_tail[s] && cufftSetWorkArea(p2d_d2z_tail[s], d_work[s]) != CUFFT_SUCCESS) return false;
			}
		}
		return true;
	}

	bool syncStreams()
	{
		if (num_streams == 2)
		{
			for (int s = 0; s < 2; s++)
			{
				if (has_streams[s] && cudaStreamSynchronize(streams[s]) != cudaSuccess)
					return false;
			}
		}
		return true;
	}

	bool execZ1D(cufftDoubleComplex *d_buf, int direction)
	{
		const size_t xy_stride = static_cast<size_t>(N) * static_cast<size_t>(fxdim);
		const int threads = 256;
		size_t chunk_idx = 0;
		for (size_t p0 = 0; p0 < xy_stride; p0 += static_cast<size_t>(pencil_batch), chunk_idx++)
		{
			const int s = (num_streams == 2) ? static_cast<int>(chunk_idx & 1ULL) : 0;
			cudaStream_t st = has_streams[s] ? streams[s] : 0;
			const int cur_b = static_cast<int>(std::min<size_t>(static_cast<size_t>(pencil_batch), xy_stride - p0));
			if (use_tiled_transpose && N <= 65535 && cur_b <= 65535)
			{
				const dim3 tblock(16, 16);
				const dim3 tgrid((cur_b + 15) / 16, (N + 15) / 16);
				k_gatherZPencilsTiled<<<tgrid, tblock, 0, st>>>(d_buf, d_pencil[s], N, xy_stride, p0, cur_b);
			}
			else
			{
				const size_t elems = static_cast<size_t>(cur_b) * static_cast<size_t>(N);
				const int blocks = static_cast<int>(std::min<size_t>((elems + threads - 1) / threads, 65535ULL));
				k_gatherZPencils<<<blocks, threads, 0, st>>>(d_buf, d_pencil[s], N, xy_stride, p0, cur_b);
			}
			if (cudaGetLastError() != cudaSuccess) return false;
			cufftHandle plan = (cur_b == pencil_batch) ? p1d_full[s] : p1d_tail[s];
			if (cufftExecZ2Z(plan, d_pencil[s], d_pencil[s], direction) != CUFFT_SUCCESS) return false;
			if (use_tiled_transpose && N <= 65535 && cur_b <= 65535)
			{
				const dim3 tblock(16, 16);
				const dim3 tgrid((cur_b + 15) / 16, (N + 15) / 16);
				k_scatterZPencilsTiled<<<tgrid, tblock, 0, st>>>(d_pencil[s], d_buf, N, xy_stride, p0, cur_b);
			}
			else
			{
				const size_t elems = static_cast<size_t>(cur_b) * static_cast<size_t>(N);
				const int blocks = static_cast<int>(std::min<size_t>((elems + threads - 1) / threads, 65535ULL));
				k_scatterZPencils<<<blocks, threads, 0, st>>>(d_pencil[s], d_buf, N, xy_stride, p0, cur_b);
			}
			if (cudaGetLastError() != cudaSuccess) return false;
		}
		return syncStreams();
	}

	bool execZ2D(cufftDoubleComplex *d_buf)
	{
		if (!execZ1D(d_buf, CUFFT_INVERSE))
			return false;
		const size_t slice_c = static_cast<size_t>(N) * static_cast<size_t>(fxdim);
		int slab_idx = 0;
		for (int z0 = 0; z0 < N; z0 += slab_z, slab_idx++)
		{
			const int s = (num_streams == 2) ? (slab_idx & 1) : 0;
			const int cur_z = std::min(slab_z, N - z0);
			cufftDoubleComplex *slab_ptr = d_buf + static_cast<size_t>(z0) * slice_c;
			cufftHandle plan = (cur_z == slab_z) ? p2d_z2d_full[s] : p2d_z2d_tail[s];
			if (cufftExecZ2D(plan, slab_ptr, reinterpret_cast<cufftDoubleReal *>(slab_ptr)) != CUFFT_SUCCESS)
				return false;
		}
		return syncStreams();
	}

	bool execD2Z(cufftDoubleComplex *d_buf)
	{
		const size_t slice_c = static_cast<size_t>(N) * static_cast<size_t>(fxdim);
		int slab_idx = 0;
		for (int z0 = 0; z0 < N; z0 += slab_z, slab_idx++)
		{
			const int s = (num_streams == 2) ? (slab_idx & 1) : 0;
			const int cur_z = std::min(slab_z, N - z0);
			cufftDoubleComplex *slab_ptr = d_buf + static_cast<size_t>(z0) * slice_c;
			cufftHandle plan = (cur_z == slab_z) ? p2d_d2z_full[s] : p2d_d2z_tail[s];
			if (cufftExecD2Z(plan, reinterpret_cast<cufftDoubleReal *>(slab_ptr), slab_ptr) != CUFFT_SUCCESS)
				return false;
		}
		if (!syncStreams())
			return false;
		return execZ1D(d_buf, CUFFT_FORWARD);
	}
};

// Slab/pencil FP64 Preweight3D core implementation (caller already holds GpuReconSemGuard & cudaSetDevice).
// Supports both device-resident Fweight/Fnewweight (fast) and host-staged Fweight/Fnewweight (tight VRAM).
// When use_2stream is true: uses 2-stream Z-pencil/2D-XY overlap, coalesced tiled Z-transpose,
// pinned double-buffered host-staged slab overlap, and fused update+prepare (-30% PCIe volume).
static bool cudaReconstructPreweight3DSlabImplCore(
	const RFLOAT *h_Fweight,
	int pad_size,
	int max_r2,
	int max_iter,
	const double *h_blob_lut,
	size_t blob_lut_size,
	double *h_Fnewweight,
	size_t min_free_bytes,
	bool force_host_staged,
	bool use_2stream)
{
	const int fxdim = pad_size / 2 + 1;
	const int real_pitch = 2 * fxdim;
	const size_t xy_elems = static_cast<size_t>(pad_size) * static_cast<size_t>(fxdim);
	const size_t f_elems = static_cast<size_t>(pad_size) * xy_elems;
	const size_t fw_bytes = f_elems * sizeof(double);
	const size_t fnw_bytes = f_elems * sizeof(double);
	const size_t buf_bytes = f_elems * sizeof(cufftDoubleComplex);
	const size_t lut_bytes = blob_lut_size * sizeof(double);
	const size_t base_margin = 512ULL << 20;

	size_t mem_free = 0, mem_tot = 0;
	if (cudaMemGetInfo(&mem_free, &mem_tot) != cudaSuccess || mem_free <= base_margin || (mem_free - base_margin) <= min_free_bytes)
	{
		cudaGetLastError();
		return false;
	}
	const size_t avail = mem_free - base_margin - min_free_bytes;

	// Hardware-adaptive slab & pencil sizing across 8 GB..192 GB / 24..170 SM GPUs:
	// start generously on high-SM / high-VRAM GPUs, and step down automatically on tight 8-11 GB VRAM.
	int cur_dev = 0;
	int sm_count = 32;
	if (cudaGetDevice(&cur_dev) == cudaSuccess)
	{
		int v = 0;
		if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, cur_dev) == cudaSuccess && v > 0)
			sm_count = v;
	}
	cudaGetLastError();

	int slab_z = std::max(16, std::min(64, std::min(pad_size, sm_count / 2)));
	int io_slab_z = std::min(pad_size, std::max(16, slab_z));
	const size_t pencil_bytes_target = std::max<size_t>(32ULL << 20, std::min<size_t>(256ULL << 20, avail / 16ULL));
	const size_t one_pencil_bytes = std::max<size_t>(1, static_cast<size_t>(pad_size) * sizeof(cufftDoubleComplex));
	int pencil_batch = static_cast<int>(std::max<size_t>(2048ULL, std::min<size_t>(32768ULL, pencil_bytes_target / one_pencil_bytes)));
	int fft_streams = use_2stream ? 2 : 1;
	int io_slots = use_2stream ? 2 : 1;

	SlabFft3DExecutor fft;
	bool host_staged = force_host_staged;
	size_t io_slab_bytes = 0;
	bool plan_fits = false;
	// Never evict a GPU that can fit the full device-resident volume (host_staged=false) into
	// host_staged=true just because 2-stream auxBytes exceeded remaining headroom (e.g. 1083^3 on 24 GiB).
	const size_t min_dev_res = buf_bytes + lut_bytes + fw_bytes + fnw_bytes + (64ULL << 20);
	const bool prefer_dev_res = (!force_host_staged && avail > min_dev_res);
	for (int attempt = 0; attempt < 11; attempt++)
	{
		if (!fft.createPlans(pad_size, /*with_d2z=*/true, slab_z, pencil_batch, fft_streams, use_2stream))
		{
			if (fft_streams > 1 && (prefer_dev_res || slab_z <= 8))
			{
				fft_streams = 1;
				continue;
			}
			slab_z = std::max(4, slab_z / 2);
			pencil_batch = std::max(512, pencil_batch / 2);
			io_slab_z = std::max(4, io_slab_z / 2);
			continue;
		}
		io_slab_bytes = static_cast<size_t>(std::min(io_slab_z, pad_size)) * xy_elems * sizeof(double);
		const size_t req_dev_res = buf_bytes + lut_bytes + fft.auxBytes() + fw_bytes + fnw_bytes;
		const size_t req_host_st = buf_bytes + lut_bytes + fft.auxBytes() + static_cast<size_t>(2 * io_slots) * io_slab_bytes;
		if (!force_host_staged && avail > req_dev_res)
		{
			host_staged = false;
			plan_fits = true;
			break;
		}
		if (prefer_dev_res && attempt < 7)
		{
			// Try shrinking aux footprint or dropping to 1 FFT stream first to stay 100% GPU-resident.
			const size_t cur_aux = fft.auxBytes();
			fft.destroy();
			if (fft_streams > 1 && avail > (req_dev_res - cur_aux / 2))
			{
				fft_streams = 1;
				continue;
			}
			if (slab_z > 4 || pencil_batch > 512)
			{
				slab_z = std::max(4, slab_z / 2);
				pencil_batch = std::max(512, pencil_batch / 2);
				continue;
			}
			if (fft_streams > 1)
			{
				fft_streams = 1;
				continue;
			}
			// Re-try once more below with host_staged fallback allowed
			if (!fft.createPlans(pad_size, /*with_d2z=*/true, slab_z, pencil_batch, fft_streams, use_2stream))
				continue;
		}
		if (avail > req_host_st)
		{
			host_staged = true;
			plan_fits = true;
			break;
		}
		fft.destroy();
		if (slab_z <= 4 && pencil_batch <= 512 && io_slab_z <= 4)
		{
			if (fft_streams > 1)
			{
				fft_streams = 1;
				continue;
			}
			if (io_slots > 1)
			{
				io_slots = 1;
				continue;
			}
			break;
		}
		slab_z = std::max(4, slab_z / 2);
		pencil_batch = std::max(512, pencil_batch / 2);
		io_slab_z = std::max(4, io_slab_z / 2);
	}
	if (!plan_fits)
		return false;

	cufftDoubleComplex *d_buf = NULL;
	double *d_blob_lut = NULL;
	double *d_Fweight = NULL;
	double *d_Fnewweight = NULL;
	double *d_slab_fw[2] = {NULL, NULL};
	double *d_slab_fnw[2] = {NULL, NULL};
	double *h_pin_fw[2] = {NULL, NULL};
	double *h_pin_fnw_in[2] = {NULL, NULL};
	double *h_pin_fnw_out[2] = {NULL, NULL};
	cudaStream_t io_streams[2] = {0, 0};
	bool has_io_streams[2] = {false, false};
	cudaEvent_t ev_d2h[2] = {0, 0};
	bool has_ev_d2h[2] = {false, false};
	bool use_pinned_io = false;

	auto cleanup = [&]() {
		if (has_io_streams[0] || has_io_streams[1])
			cudaDeviceSynchronize();
		fft.destroy();
		for (int s = 0; s < 2; s++)
		{
			if (has_ev_d2h[s])     { cudaEventDestroy(ev_d2h[s]);     has_ev_d2h[s] = false; }
			if (has_io_streams[s]) { cudaStreamDestroy(io_streams[s]); has_io_streams[s] = false; }
			if (h_pin_fnw_out[s])  { cudaFreeHost(h_pin_fnw_out[s]);  h_pin_fnw_out[s] = NULL; }
			if (h_pin_fnw_in[s])   { cudaFreeHost(h_pin_fnw_in[s]);   h_pin_fnw_in[s] = NULL; }
			if (h_pin_fw[s])       { cudaFreeHost(h_pin_fw[s]);       h_pin_fw[s] = NULL; }
			if (d_slab_fnw[s])     { cudaFree(d_slab_fnw[s]);         d_slab_fnw[s] = NULL; }
			if (d_slab_fw[s])      { cudaFree(d_slab_fw[s]);          d_slab_fw[s] = NULL; }
		}
		if (d_Fnewweight) { cudaFree(d_Fnewweight); d_Fnewweight = NULL; }
		if (d_Fweight)    { cudaFree(d_Fweight);    d_Fweight = NULL; }
		if (d_blob_lut)   { cudaFree(d_blob_lut);   d_blob_lut = NULL; }
		if (d_buf)        { cudaFree(d_buf);        d_buf = NULL; }
		cudaGetLastError();
	};

	if (cudaMalloc(&d_buf, buf_bytes) != cudaSuccess ||
		cudaMalloc(&d_blob_lut, lut_bytes) != cudaSuccess ||
		!fft.allocAux())
	{
		cleanup();
		return false;
	}
	if (!host_staged)
	{
		if (cudaMalloc(&d_Fweight, fw_bytes) != cudaSuccess ||
			cudaMalloc(&d_Fnewweight, fnw_bytes) != cudaSuccess)
		{
			cleanup();
			return false;
		}
	}
	else
	{
		for (int s = 0; s < io_slots; s++)
		{
			if (cudaMalloc(&d_slab_fw[s], io_slab_bytes) != cudaSuccess ||
				cudaMalloc(&d_slab_fnw[s], io_slab_bytes) != cudaSuccess)
			{
				cleanup();
				return false;
			}
		}
		if (use_2stream)
		{
			bool pin_ok = true;
			for (int s = 0; s < io_slots; s++)
			{
				if (cudaStreamCreateWithFlags(&io_streams[s], cudaStreamNonBlocking) != cudaSuccess)
				{
					pin_ok = false; break;
				}
				has_io_streams[s] = true;
				if (cudaEventCreateWithFlags(&ev_d2h[s], cudaEventDisableTiming) != cudaSuccess)
				{
					pin_ok = false; break;
				}
				has_ev_d2h[s] = true;
				if (cudaMallocHost(&h_pin_fw[s], io_slab_bytes) != cudaSuccess ||
					cudaMallocHost(&h_pin_fnw_in[s], io_slab_bytes) != cudaSuccess ||
					cudaMallocHost(&h_pin_fnw_out[s], io_slab_bytes) != cudaSuccess)
				{
					pin_ok = false; break;
				}
			}
			if (pin_ok)
			{
				use_pinned_io = true;
			}
			else
			{
				// Clean fallback to synchronous host staging if OS RLIMIT_MEMLOCK denies pinned RAM
				for (int s = 0; s < 2; s++)
				{
					if (has_ev_d2h[s])     { cudaEventDestroy(ev_d2h[s]);     has_ev_d2h[s] = false; }
					if (has_io_streams[s]) { cudaStreamDestroy(io_streams[s]); has_io_streams[s] = false; }
					if (h_pin_fnw_out[s])  { cudaFreeHost(h_pin_fnw_out[s]);  h_pin_fnw_out[s] = NULL; }
					if (h_pin_fnw_in[s])   { cudaFreeHost(h_pin_fnw_in[s]);   h_pin_fnw_in[s] = NULL; }
					if (h_pin_fw[s])       { cudaFreeHost(h_pin_fw[s]);       h_pin_fw[s] = NULL; }
				}
				if (d_slab_fnw[1]) { cudaFree(d_slab_fnw[1]); d_slab_fnw[1] = NULL; }
				if (d_slab_fw[1])  { cudaFree(d_slab_fw[1]);  d_slab_fw[1] = NULL; }
				io_slots = 1;
				cudaGetLastError();
				use_pinned_io = false;
			}
		}
	}

	const double inv_n3 = 1.0 / (static_cast<double>(pad_size) * static_cast<double>(pad_size) * static_cast<double>(pad_size));
	std::vector<double> scaled_lut(blob_lut_size);
	for (size_t i = 0; i < blob_lut_size; i++)
		scaled_lut[i] = h_blob_lut[i] * inv_n3;
	if (cudaMemcpy(d_blob_lut, scaled_lut.data(), lut_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
	{
		cleanup();
		return false;
	}

	std::vector<double> h_fw_f64;
	const double *h_fw_ptr = NULL;
	if (sizeof(RFLOAT) == sizeof(double))
	{
		h_fw_ptr = reinterpret_cast<const double *>(h_Fweight);
	}
	else
	{
		h_fw_f64.resize(f_elems);
		for (size_t i = 0; i < f_elems; i++)
			h_fw_f64[i] = static_cast<double>(h_Fweight[i]);
		h_fw_ptr = h_fw_f64.data();
	}

	if (!host_staged)
	{
		if (!copyHostDevicePinnedAsync(cur_dev, d_Fweight, h_fw_ptr, fw_bytes, cudaMemcpyHostToDevice, 0))
		{
			cleanup();
			return false;
		}
	}

	const int threads = 256;
	const int blocks_f = static_cast<int>(std::min<size_t>((f_elems + threads - 1) / threads, 65535ULL));
	const size_t real_elems = static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size);
	const int blocks_r = static_cast<int>(std::min<size_t>((real_elems + threads - 1) / threads, 65535ULL));
	const int blocks_xy_r = static_cast<int>(std::min<size_t>((static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size) + threads - 1) / threads, 65535ULL));
	const int blocks_xy_f = static_cast<int>(std::min<size_t>((xy_elems + threads - 1) / threads, 65535ULL));

	// Helper to launch convoluteBlobRealSpace3D (fast 2D-grid kernel when pad_size fits 32-bit plane)
	auto launchConvoluteBlob = [&]() -> bool {
		if (use_2stream && pad_size <= 46340)
		{
			const dim3 bgrid(blocks_xy_r, pad_size);
			k_convoluteBlobRealSpace3DFast<<<bgrid, threads>>>(reinterpret_cast<double *>(d_buf), d_blob_lut, pad_size, real_pitch);
		}
		else
		{
			k_convoluteBlobRealSpace3D<<<blocks_r, threads>>>(reinterpret_cast<double *>(d_buf), d_blob_lut, pad_size, real_pitch);
		}
		return (cudaGetLastError() == cudaSuccess);
	};

	// For host_staged + use_2stream: prime d_buf once before iter 0 (saves 4.74 GiB D2H on iter 0 start)
	if (host_staged && use_2stream)
	{
		if (use_pinned_io)
		{
			bool slot_busy[2] = {false, false};
			int slab_idx = 0;
			for (int z0 = 0; z0 < pad_size; z0 += io_slab_z, slab_idx++)
			{
				const int slot = (io_slots == 2) ? (slab_idx & 1) : 0;
				if (slot_busy[slot])
				{
					if (cudaEventSynchronize(ev_d2h[slot]) != cudaSuccess) { cleanup(); return false; }
					slot_busy[slot] = false;
				}
				const int cur_z = std::min(io_slab_z, pad_size - z0);
				const size_t off = static_cast<size_t>(z0) * xy_elems;
				const size_t elems = static_cast<size_t>(cur_z) * xy_elems;
				const size_t nbytes = elems * sizeof(double);
				std::memcpy(h_pin_fw[slot], h_fw_ptr + off, nbytes);
				if (cudaMemcpyAsync(d_slab_fw[slot], h_pin_fw[slot], nbytes, cudaMemcpyHostToDevice, io_streams[slot]) != cudaSuccess)
				{
					cleanup();
					return false;
				}
				const dim3 sgrid(blocks_xy_f, cur_z);
				k_initFconvOnlyIter0Slab<<<sgrid, threads, 0, io_streams[slot]>>>(
					d_slab_fw[slot], d_buf + off, pad_size, fxdim, max_r2, z0, cur_z);
				if (cudaGetLastError() != cudaSuccess ||
					cudaEventRecord(ev_d2h[slot], io_streams[slot]) != cudaSuccess)
				{
					cleanup();
					return false;
				}
				slot_busy[slot] = true;
			}
			for (int s = 0; s < io_slots; s++)
			{
				if (slot_busy[s] && cudaEventSynchronize(ev_d2h[s]) != cudaSuccess) { cleanup(); return false; }
			}
		}
		else
		{
			for (int z0 = 0; z0 < pad_size; z0 += io_slab_z)
			{
				const int cur_z = std::min(io_slab_z, pad_size - z0);
				const size_t off = static_cast<size_t>(z0) * xy_elems;
				const size_t elems = static_cast<size_t>(cur_z) * xy_elems;
				if (cudaMemcpy(d_slab_fw[0], h_fw_ptr + off, elems * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
				{
					cleanup();
					return false;
				}
				const dim3 sgrid(blocks_xy_f, cur_z);
				k_initFconvOnlyIter0Slab<<<sgrid, threads>>>(d_slab_fw[0], d_buf + off, pad_size, fxdim, max_r2, z0, cur_z);
				if (cudaGetLastError() != cudaSuccess) { cleanup(); return false; }
			}
		}
	}

	for (int it = 0; it < max_iter; it++)
	{
		if (!host_staged)
		{
			if (it == 0)
				k_initFnewweightAndFconv<<<blocks_f, threads>>>(d_Fweight, d_Fnewweight, d_buf, pad_size, fxdim, max_r2);
			else
				k_prepareFconv<<<blocks_f, threads>>>(d_Fweight, d_Fnewweight, d_buf, f_elems);
			if (cudaGetLastError() != cudaSuccess) { cleanup(); return false; }
		}
		else if (!use_2stream)
		{
			for (int z0 = 0; z0 < pad_size; z0 += io_slab_z)
			{
				const int cur_z = std::min(io_slab_z, pad_size - z0);
				const size_t off = static_cast<size_t>(z0) * xy_elems;
				const size_t elems = static_cast<size_t>(cur_z) * xy_elems;
				const int blks = static_cast<int>(std::min<size_t>((elems + threads - 1) / threads, 65535ULL));
				if (cudaMemcpy(d_slab_fw[0], h_fw_ptr + off, elems * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
				{
					cleanup();
					return false;
				}
				if (it == 0)
				{
					k_initFnewweightAndFconvSlab<<<blks, threads>>>(d_slab_fw[0], d_slab_fnw[0], d_buf + off, pad_size, fxdim, max_r2, z0, cur_z);
					if (cudaGetLastError() != cudaSuccess ||
						cudaMemcpy(h_Fnewweight + off, d_slab_fnw[0], elems * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess)
					{
						cleanup();
						return false;
					}
				}
				else
				{
					if (cudaMemcpy(d_slab_fnw[0], h_Fnewweight + off, elems * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
					{
						cleanup();
						return false;
					}
					k_prepareFconv<<<blks, threads>>>(d_slab_fw[0], d_slab_fnw[0], d_buf + off, elems);
					if (cudaGetLastError() != cudaSuccess) { cleanup(); return false; }
				}
			}
		}

		// Ensure stream 0 / io_streams writes to d_buf are visible to non-blocking fft.streams
		if (fft.num_streams == 2 && cudaDeviceSynchronize() != cudaSuccess) { cleanup(); return false; }

		if (!fft.execZ2D(d_buf)) { cleanup(); return false; }

		if (!launchConvoluteBlob()) { cleanup(); return false; }
		if (fft.num_streams == 2 && cudaDeviceSynchronize() != cudaSuccess) { cleanup(); return false; }

		if (!fft.execD2Z(d_buf)) { cleanup(); return false; }

		if (!host_staged)
		{
			k_updateFnewweight3D<<<blocks_f, threads>>>(d_buf, d_Fnewweight, pad_size, fxdim, max_r2);
			if (cudaGetLastError() != cudaSuccess) { cleanup(); return false; }
		}
		else if (!use_2stream)
		{
			for (int z0 = 0; z0 < pad_size; z0 += io_slab_z)
			{
				const int cur_z = std::min(io_slab_z, pad_size - z0);
				const size_t off = static_cast<size_t>(z0) * xy_elems;
				const size_t elems = static_cast<size_t>(cur_z) * xy_elems;
				const int blks = static_cast<int>(std::min<size_t>((elems + threads - 1) / threads, 65535ULL));
				if (cudaMemcpy(d_slab_fnw[0], h_Fnewweight + off, elems * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
				{
					cleanup();
					return false;
				}
				k_updateFnewweight3DSlab<<<blks, threads>>>(d_buf + off, d_slab_fnw[0], pad_size, fxdim, max_r2, z0, cur_z);
				if (cudaGetLastError() != cudaSuccess ||
					cudaMemcpy(h_Fnewweight + off, d_slab_fnw[0], elems * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess)
				{
					cleanup();
					return false;
				}
			}
		}
		else
		{
			// Fused end-of-iter update + next-iter prepare with double-buffered 2-stream pinned H2D/D2H overlap
			const bool fnw_is_init_unit = (it == 0);
			const bool prepare_next = (it + 1 < max_iter);
			if (use_pinned_io)
			{
				// If fft ran on stream 0 (fft.num_streams == 1), synchronize stream 0 before non-blocking io_streams access d_buf
				if (fft.num_streams == 1 && cudaStreamSynchronize(0) != cudaSuccess) { cleanup(); return false; }
				bool slot_busy[2] = {false, false};
				size_t slot_off[2] = {0, 0};
				size_t slot_bytes[2] = {0, 0};
				int slab_idx = 0;
				for (int z0 = 0; z0 < pad_size; z0 += io_slab_z, slab_idx++)
				{
					const int slot = (io_slots == 2) ? (slab_idx & 1) : 0;
					if (slot_busy[slot])
					{
						if (cudaEventSynchronize(ev_d2h[slot]) != cudaSuccess) { cleanup(); return false; }
						std::memcpy(h_Fnewweight + slot_off[slot], h_pin_fnw_out[slot], slot_bytes[slot]);
						slot_busy[slot] = false;
					}
					const int cur_z = std::min(io_slab_z, pad_size - z0);
					const size_t off = static_cast<size_t>(z0) * xy_elems;
					const size_t elems = static_cast<size_t>(cur_z) * xy_elems;
					const size_t nbytes = elems * sizeof(double);

					if (!fnw_is_init_unit)
					{
						std::memcpy(h_pin_fnw_in[slot], h_Fnewweight + off, nbytes);
						if (cudaMemcpyAsync(d_slab_fnw[slot], h_pin_fnw_in[slot], nbytes, cudaMemcpyHostToDevice, io_streams[slot]) != cudaSuccess)
						{
							cleanup();
							return false;
						}
					}
					if (prepare_next)
					{
						std::memcpy(h_pin_fw[slot], h_fw_ptr + off, nbytes);
						if (cudaMemcpyAsync(d_slab_fw[slot], h_pin_fw[slot], nbytes, cudaMemcpyHostToDevice, io_streams[slot]) != cudaSuccess)
						{
							cleanup();
							return false;
						}
					}

					const dim3 sgrid(blocks_xy_f, cur_z);
					k_updateAndPrepareFconv3DSlab<<<sgrid, threads, 0, io_streams[slot]>>>(
						d_buf + off, d_slab_fnw[slot], prepare_next ? d_slab_fw[slot] : NULL,
						pad_size, fxdim, max_r2, z0, cur_z, fnw_is_init_unit, prepare_next);
					if (cudaGetLastError() != cudaSuccess ||
						cudaMemcpyAsync(h_pin_fnw_out[slot], d_slab_fnw[slot], nbytes, cudaMemcpyDeviceToHost, io_streams[slot]) != cudaSuccess ||
						cudaEventRecord(ev_d2h[slot], io_streams[slot]) != cudaSuccess)
					{
						cleanup();
						return false;
					}
					slot_busy[slot] = true;
					slot_off[slot] = off;
					slot_bytes[slot] = nbytes;
				}
				for (int s = 0; s < io_slots; s++)
				{
					if (slot_busy[s])
					{
						if (cudaEventSynchronize(ev_d2h[s]) != cudaSuccess) { cleanup(); return false; }
						std::memcpy(h_Fnewweight + slot_off[s], h_pin_fnw_out[s], slot_bytes[s]);
					}
				}
			}
			else
			{
				for (int z0 = 0; z0 < pad_size; z0 += io_slab_z)
				{
					const int cur_z = std::min(io_slab_z, pad_size - z0);
					const size_t off = static_cast<size_t>(z0) * xy_elems;
					const size_t elems = static_cast<size_t>(cur_z) * xy_elems;
					const size_t nbytes = elems * sizeof(double);
					if (!fnw_is_init_unit &&
						cudaMemcpy(d_slab_fnw[0], h_Fnewweight + off, nbytes, cudaMemcpyHostToDevice) != cudaSuccess)
					{
						cleanup();
						return false;
					}
					if (prepare_next &&
						cudaMemcpy(d_slab_fw[0], h_fw_ptr + off, nbytes, cudaMemcpyHostToDevice) != cudaSuccess)
					{
						cleanup();
						return false;
					}
					const dim3 sgrid(blocks_xy_f, cur_z);
					k_updateAndPrepareFconv3DSlab<<<sgrid, threads>>>(
						d_buf + off, d_slab_fnw[0], prepare_next ? d_slab_fw[0] : NULL,
						pad_size, fxdim, max_r2, z0, cur_z, fnw_is_init_unit, prepare_next);
					if (cudaGetLastError() != cudaSuccess ||
						cudaMemcpy(h_Fnewweight + off, d_slab_fnw[0], nbytes, cudaMemcpyDeviceToHost) != cudaSuccess)
					{
						cleanup();
						return false;
					}
				}
			}
		}
	}

	if (!host_staged)
	{
		if (!copyHostDevicePinnedAsync(cur_dev, h_Fnewweight, d_Fnewweight, fnw_bytes, cudaMemcpyDeviceToHost, 0))
		{
			cleanup();
			return false;
		}
	}
	if (cudaDeviceSynchronize() != cudaSuccess)
	{
		cleanup();
		return false;
	}

	cleanup();
	return true;
}

static bool cudaReconstructPreweight3DSlabImpl(
	const RFLOAT *h_Fweight,
	int pad_size,
	int max_r2,
	int max_iter,
	const double *h_blob_lut,
	size_t blob_lut_size,
	double *h_Fnewweight,
	size_t min_free_bytes,
	bool force_host_staged)
{
	const int mode2s = getReconSlab2StreamMode();
	const bool use_2s = (mode2s > 0);
	if (!cudaReconstructPreweight3DSlabImplCore(
			h_Fweight, pad_size, max_r2, max_iter, h_blob_lut, blob_lut_size,
			h_Fnewweight, min_free_bytes, force_host_staged, use_2s))
		return false;

	if (mode2s == 2)
	{
		static std::atomic<int> chk2s_pre(0);
		if (chk2s_pre.fetch_add(1, std::memory_order_relaxed) < 2)
		{
			const int fxdim = pad_size / 2 + 1;
			const size_t f_elems = static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size) * static_cast<size_t>(fxdim);
			std::vector<double> ref_out(f_elems, 0.0);
			if (!cudaReconstructPreweight3DSlabImplCore(
					h_Fweight, pad_size, max_r2, max_iter, h_blob_lut, blob_lut_size,
					ref_out.data(), min_free_bytes, force_host_staged, /*use_2stream=*/false))
			{
				REPORT_ERROR("RELION_RECON_SLAB_2STREAM=2 self-check FAILED: legacy 1-stream Preweight3DSlab returned false");
			}
			double max_abs = 0.0, max_ref = 1.0;
			for (size_t i = 0; i < f_elems; i++)
			{
				const double rv = ref_out[i];
				const double gv = h_Fnewweight[i];
				const double ad = std::fabs(gv - rv);
				if (std::fabs(rv) > max_ref) max_ref = std::fabs(rv);
				if (ad > max_abs) max_abs = ad;
				if (!std::isfinite(ad))
					REPORT_ERROR("RELION_RECON_SLAB_2STREAM=2 self-check FAILED: non-finite value in Preweight3DSlab");
			}
			const double rel = max_abs / max_ref;
			if (rel > 1e-9)
			{
				std::ostringstream oss;
				oss.imbue(std::locale::classic());
				oss << std::scientific << rel;
				REPORT_ERROR("RELION_RECON_SLAB_2STREAM=2 self-check FAILED in Preweight3DSlab: max_rel_err=" + oss.str());
			}
			std::cout << " [RELION_RECON_SLAB_2STREAM=2] PASS Preweight3DSlab (pad_size=" << pad_size
			          << ", force_host_staged=" << (force_host_staged ? 1 : 0)
			          << ", max_rel_err=" << rel << ")" << std::endl;
		}
	}
	return true;
}

__device__ __forceinline__ double recon_atomic_add_double(double *addr, double val)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
	return atomicAdd(addr, val);
#else
	unsigned long long int *addr_ull = (unsigned long long int *)addr;
	unsigned long long int old = *addr_ull, assumed;
	do
	{
		assumed = old;
		old = atomicCAS(addr_ull, assumed,
		                __double_as_longlong(val + __longlong_as_double(assumed)));
	} while (assumed != old);
	return __longlong_as_double(old);
#endif
}

// Pass 1 of softMaskOutsideMap: exact FP64 background ring average over post-normfft windowed voxels
__global__ void k_softMaskBgReduce3D(
	const double * __restrict__ d_Mpad,
	int padoridim,
	int real_pitch,
	int ori_size,
	double inv_normfft,
	double * __restrict__ d_bg_accum) // [0]=sum, [1]=sum_bg
{
	const int ori_half = ori_size / 2;
	const int pad_half = padoridim / 2;
	const double radius = 0.5 * static_cast<double>(ori_size);
	const double cosine_width = 3.0;
	const double radius_p = radius + cosine_width;
	const double radius2 = radius * radius;
	const double radius_p2 = radius_p * radius_p;
	const double pi_over_cw = 3.14159265358979323846264338327950288 / cosine_width;

	const size_t total = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);
	const size_t plane = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	double l_sum = 0.0;
	double l_sum_bg = 0.0;

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int oz = static_cast<int>(idx / plane);
		const size_t rem = idx - static_cast<size_t>(oz) * plane;
		const int oy = static_cast<int>(rem / static_cast<size_t>(ori_size));
		const int ox = static_cast<int>(rem - static_cast<size_t>(oy) * static_cast<size_t>(ori_size));

		const int k = oz - ori_half;
		const int i = oy - ori_half;
		const int j = ox - ori_half;
		const double r2 = static_cast<double>(k * k + i * i + j * j);
		if (r2 < radius2)
			continue;

		const size_t pidx = (static_cast<size_t>(k + pad_half) * static_cast<size_t>(padoridim) + static_cast<size_t>(i + pad_half))
		                  * static_cast<size_t>(real_pitch) + static_cast<size_t>(j + pad_half);
		const double val = d_Mpad[pidx] * inv_normfft;
		if (r2 > radius_p2)
		{
			l_sum += 1.0;
			l_sum_bg += val;
		}
		else
		{
			const double r = sqrt(r2);
			const double raisedcos = 0.5 + 0.5 * cos(pi_over_cw * (radius_p - r));
			l_sum += raisedcos;
			l_sum_bg += raisedcos * val;
		}
	}

	__shared__ double s_sum[256];
	__shared__ double s_bg[256];
	const int tid = threadIdx.x;
	s_sum[tid] = l_sum;
	s_bg[tid] = l_sum_bg;
	__syncthreads();

	for (int s = 128; s > 0; s >>= 1)
	{
		if (tid < s)
		{
			s_sum[tid] += s_sum[tid + s];
			s_bg[tid] += s_bg[tid + s];
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		recon_atomic_add_double(&d_bg_accum[0], s_sum[0]);
		recon_atomic_add_double(&d_bg_accum[1], s_bg[0]);
	}
}

// Pass 2: Fused window + inv_normfft + exact softMaskOutsideMap + exact griddingCorrect
__global__ void k_windowSoftMaskAndGridCorrect3D(
	const double * __restrict__ d_Mpad,
	double * __restrict__ d_vol_out,
	int padoridim,
	int real_pitch,
	int ori_size,
	double inv_normfft,
	const double * __restrict__ d_bg_accum,
	double inv_norm_grid,
	bool is_nn_grid,
	bool do_gridding_correct)
{
	const int ori_half = ori_size / 2;
	const int pad_half = padoridim / 2;
	const double radius = 0.5 * static_cast<double>(ori_size);
	const double cosine_width = 3.0;
	const double radius_p = radius + cosine_width;
	const double radius2 = radius * radius;
	const double radius_p2 = radius_p * radius_p;
	const double pi_const = 3.14159265358979323846264338327950288;
	const double pi_over_cw = pi_const / cosine_width;
	const double sum_bg = (d_bg_accum[0] != 0.0) ? (d_bg_accum[1] / d_bg_accum[0]) : 0.0;

	const size_t total = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);
	const size_t plane = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int oz = static_cast<int>(idx / plane);
		const size_t rem = idx - static_cast<size_t>(oz) * plane;
		const int oy = static_cast<int>(rem / static_cast<size_t>(ori_size));
		const int ox = static_cast<int>(rem - static_cast<size_t>(oy) * static_cast<size_t>(ori_size));

		const int k = oz - ori_half;
		const int i = oy - ori_half;
		const int j = ox - ori_half;
		const double r2 = static_cast<double>(k * k + i * i + j * j);

		const size_t pidx = (static_cast<size_t>(k + pad_half) * static_cast<size_t>(padoridim) + static_cast<size_t>(i + pad_half))
		                  * static_cast<size_t>(real_pitch) + static_cast<size_t>(j + pad_half);
		double val = d_Mpad[pidx] * inv_normfft;

		if (r2 > radius_p2)
		{
			val = sum_bg;
		}
		else if (r2 >= radius2)
		{
			const double r = sqrt(r2);
			const double raisedcos = 0.5 + 0.5 * cos(pi_over_cw * (radius_p - r));
			val = (1.0 - raisedcos) * val + raisedcos * sum_bg;
		}

		if (do_gridding_correct && r2 > 0.0)
		{
			const double pi_rval = pi_const * sqrt(r2) * inv_norm_grid;
			const double sinc = sin(pi_rval) / pi_rval;
			if (is_nn_grid)
				val /= sinc;
			else
				val /= (sinc * sinc);
		}

		d_vol_out[idx] = val;
	}
}

} // anonymous namespace

bool cudaReconstructPreweight3D(
	const RFLOAT *h_Fweight,
	int pad_size,
	int max_r2,
	int max_iter,
	const double *h_blob_lut,
	size_t blob_lut_size,
	double *h_Fnewweight,
	int gpu_dev_id,
	size_t min_free_bytes)
{
	if (pad_size <= 0 || max_iter <= 0 || blob_lut_size == 0 || h_Fweight == NULL || h_blob_lut == NULL || h_Fnewweight == NULL)
		return false;
	const size_t max_coord = static_cast<size_t>(std::max(pad_size / 2, pad_size - pad_size / 2));
	if (blob_lut_size <= 3ULL * max_coord * max_coord)
		return false;
	if (isGpuReconstructDisabled())
		return false;

	GpuReconSemGuard sem_guard;
	if (!sem_guard.lock(gpu_dev_id))
		return false;

	int prev_dev = 0;
	bool has_prev_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
	if (cudaSetDevice(gpu_dev_id) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}

	cufftHandle plan_z2d = 0, plan_d2z = 0;
	bool has_z2d = false, has_d2z = false;
	double *d_Fweight = NULL;
	double *d_Fnewweight = NULL;
	cufftDoubleComplex *d_buf = NULL;
	double *d_blob_lut = NULL;
	void *d_work = NULL;

	auto cleanup = [&]()
	{
		if (has_z2d || has_d2z)
			cudaDeviceSynchronize();
		if (has_z2d) { cufftDestroy(plan_z2d); has_z2d = false; }
		if (has_d2z) { cufftDestroy(plan_d2z); has_d2z = false; }
		if (d_work) { cudaFree(d_work); d_work = NULL; }
		if (d_blob_lut) { cudaFree(d_blob_lut); d_blob_lut = NULL; }
		if (d_buf) { cudaFree(d_buf); d_buf = NULL; }
		if (d_Fnewweight) { cudaFree(d_Fnewweight); d_Fnewweight = NULL; }
		if (d_Fweight) { cudaFree(d_Fweight); d_Fweight = NULL; }
		cudaGetLastError();
		if (has_prev_dev && prev_dev != gpu_dev_id)
			cudaSetDevice(prev_dev);
	};

	const int fxdim = pad_size / 2 + 1;
	const int real_pitch = 2 * fxdim;
	const size_t f_elems = static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size) * static_cast<size_t>(fxdim);

	// Create in-place Z2D & D2Z plans with manual workspace allocation BEFORE checking memory
	// Note: cuFFT requires non-zero idist/odist whenever inembed/onembed are non-NULL; use 64-bit API to avoid overflow.
	long long int n[3] = {pad_size, pad_size, pad_size};
	long long int c_embed[3] = {pad_size, pad_size, fxdim};
	long long int r_embed[3] = {pad_size, pad_size, real_pitch};
	const long long int cdist = static_cast<long long int>(pad_size) * static_cast<long long int>(pad_size) * static_cast<long long int>(fxdim);
	const long long int rdist = static_cast<long long int>(pad_size) * static_cast<long long int>(pad_size) * static_cast<long long int>(real_pitch);
	size_t ws_z2d = 0, ws_d2z = 0;
	bool plan_3d_ok = false;

	if (cufftCreate(&plan_z2d) == CUFFT_SUCCESS)
	{
		has_z2d = true;
		if (cufftSetAutoAllocation(plan_z2d, 0) == CUFFT_SUCCESS &&
			cufftMakePlanMany64(plan_z2d, 3, n, c_embed, 1, cdist, r_embed, 1, rdist, CUFFT_Z2D, 1, &ws_z2d) == CUFFT_SUCCESS &&
			cufftCreate(&plan_d2z) == CUFFT_SUCCESS)
		{
			has_d2z = true;
			if (cufftSetAutoAllocation(plan_d2z, 0) == CUFFT_SUCCESS &&
				cufftMakePlanMany64(plan_d2z, 3, n, r_embed, 1, rdist, c_embed, 1, cdist, CUFFT_D2Z, 1, &ws_d2z) == CUFFT_SUCCESS)
			{
				plan_3d_ok = true;
			}
		}
	}

	const size_t ws_max = std::max(ws_z2d, ws_d2z);
	const size_t fw_bytes = f_elems * sizeof(double);
	const size_t fnw_bytes = f_elems * sizeof(double);
	const size_t buf_bytes = f_elems * sizeof(cufftDoubleComplex);
	const size_t lut_bytes = blob_lut_size * sizeof(double);
	const size_t total_req = fw_bytes + fnw_bytes + buf_bytes + lut_bytes + ws_max;
	const size_t base_margin = 512ULL << 20;

	const int slab_mode = getReconSlabGpuMode();
	size_t mem_free = 0, mem_tot = 0;
	bool vram_ok = plan_3d_ok
	            && (cudaMemGetInfo(&mem_free, &mem_tot) == cudaSuccess)
	            && (mem_free > base_margin)
	            && ((mem_free - base_margin) > min_free_bytes)
	            && ((mem_free - base_margin - min_free_bytes) > total_req);
	if (!vram_ok && plan_3d_ok)
	{
		releaseAuxGpuCachesForDevice(gpu_dev_id);
		vram_ok = (cudaMemGetInfo(&mem_free, &mem_tot) == cudaSuccess)
		       && (mem_free > base_margin)
		       && ((mem_free - base_margin) > min_free_bytes)
		       && ((mem_free - base_margin - min_free_bytes) > total_req);
	}
	auto fallbackToSlab = [&]() -> bool {
		if (has_z2d) { cufftDestroy(plan_z2d); has_z2d = false; }
		if (has_d2z) { cufftDestroy(plan_d2z); has_d2z = false; }
		if (d_work) { cudaFree(d_work); d_work = NULL; }
		if (d_blob_lut) { cudaFree(d_blob_lut); d_blob_lut = NULL; }
		if (d_buf) { cudaFree(d_buf); d_buf = NULL; }
		if (d_Fnewweight) { cudaFree(d_Fnewweight); d_Fnewweight = NULL; }
		if (d_Fweight) { cudaFree(d_Fweight); d_Fweight = NULL; }
		cudaGetLastError();
		if (slab_mode == 0)
			return false;
		const bool ok_slab = cudaReconstructPreweight3DSlabImpl(
			h_Fweight, pad_size, max_r2, max_iter, h_blob_lut, blob_lut_size, h_Fnewweight, min_free_bytes, /*force_host_staged=*/false);
		if (ok_slab && slab_mode == 2)
			std::cout << " [RELION_RECON_SLAB_GPU=2] INFO Preweight3D ran slab path directly (pad_size=" << pad_size << "; 3D single-call exceeded VRAM)" << std::endl;
		return ok_slab;
	};
	if (!vram_ok)
	{
		const bool ok_slab = fallbackToSlab();
		cleanup();
		return ok_slab;
	}

	if (cudaMalloc(&d_Fweight, fw_bytes) != cudaSuccess ||
		cudaMalloc(&d_Fnewweight, fnw_bytes) != cudaSuccess ||
		cudaMalloc(&d_buf, buf_bytes) != cudaSuccess ||
		cudaMalloc(&d_blob_lut, lut_bytes) != cudaSuccess ||
		(ws_max > 0 && cudaMalloc(&d_work, ws_max) != cudaSuccess))
	{
		const bool ok_slab = fallbackToSlab();
		cleanup();
		return ok_slab;
	}

	if (ws_max > 0)
	{
		if (cufftSetWorkArea(plan_z2d, d_work) != CUFFT_SUCCESS ||
			cufftSetWorkArea(plan_d2z, d_work) != CUFFT_SUCCESS)
		{
			cleanup();
			return false;
		}
	}

	// Fold 1/pad_size^3 forward FFT normalization into blob LUT
	const double inv_n3 = 1.0 / (static_cast<double>(pad_size) * static_cast<double>(pad_size) * static_cast<double>(pad_size));
	std::vector<double> scaled_lut(blob_lut_size);
	for (size_t i = 0; i < blob_lut_size; i++)
		scaled_lut[i] = h_blob_lut[i] * inv_n3;

	if (cudaMemcpy(d_blob_lut, scaled_lut.data(), lut_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
	{
		cleanup();
		return false;
	}

	// Upload Fweight (convert if compiled in single precision) via chunked pinned async staging
	if (sizeof(RFLOAT) == sizeof(double))
	{
		if (!copyHostDevicePinnedAsync(gpu_dev_id, d_Fweight, h_Fweight, fw_bytes, cudaMemcpyHostToDevice, 0))
		{
			cleanup();
			return false;
		}
	}
	else
	{
		std::vector<double> tmp_fw(f_elems);
		for (size_t i = 0; i < f_elems; i++)
			tmp_fw[i] = static_cast<double>(h_Fweight[i]);
		if (!copyHostDevicePinnedAsync(gpu_dev_id, d_Fweight, tmp_fw.data(), fw_bytes, cudaMemcpyHostToDevice, 0))
		{
			cleanup();
			return false;
		}
	}

	const int threads = 256;
	const int blocks_f = static_cast<int>(std::min<size_t>((f_elems + threads - 1) / threads, 65535ULL));
	const size_t real_elems = static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size);
	const int blocks_r = static_cast<int>(std::min<size_t>((real_elems + threads - 1) / threads, 65535ULL));

	for (int it = 0; it < max_iter; it++)
	{
		if (it == 0)
			k_initFnewweightAndFconv<<<blocks_f, threads>>>(d_Fweight, d_Fnewweight, d_buf, pad_size, fxdim, max_r2);
		else
			k_prepareFconv<<<blocks_f, threads>>>(d_Fweight, d_Fnewweight, d_buf, f_elems);
		if (cudaGetLastError() != cudaSuccess) { cleanup(); return false; }

		if (cufftExecZ2D(plan_z2d, d_buf, reinterpret_cast<cufftDoubleReal *>(d_buf)) != CUFFT_SUCCESS)
		{
			cleanup();
			return false;
		}

		k_convoluteBlobRealSpace3D<<<blocks_r, threads>>>(reinterpret_cast<double *>(d_buf), d_blob_lut, pad_size, real_pitch);
		if (cudaGetLastError() != cudaSuccess) { cleanup(); return false; }

		if (cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf), d_buf) != CUFFT_SUCCESS)
		{
			cleanup();
			return false;
		}

		k_updateFnewweight3D<<<blocks_f, threads>>>(d_buf, d_Fnewweight, pad_size, fxdim, max_r2);
		if (cudaGetLastError() != cudaSuccess) { cleanup(); return false; }
	}

	if (!copyHostDevicePinnedAsync(gpu_dev_id, h_Fnewweight, d_Fnewweight, fnw_bytes, cudaMemcpyDeviceToHost, 0) ||
		cudaDeviceSynchronize() != cudaSuccess)
	{
		cleanup();
		return false;
	}

	// Free 3D allocations before optional RELION_RECON_SLAB_GPU=2 live self-check
	if (has_z2d) { cufftDestroy(plan_z2d); has_z2d = false; }
	if (has_d2z) { cufftDestroy(plan_d2z); has_d2z = false; }
	if (d_work) { cudaFree(d_work); d_work = NULL; }
	if (d_blob_lut) { cudaFree(d_blob_lut); d_blob_lut = NULL; }
	if (d_buf) { cudaFree(d_buf); d_buf = NULL; }
	if (d_Fnewweight) { cudaFree(d_Fnewweight); d_Fnewweight = NULL; }
	if (d_Fweight) { cudaFree(d_Fweight); d_Fweight = NULL; }
	cudaGetLastError();

	if (slab_mode == 2 || (slab_mode > 0 && getReconSlab2StreamMode() == 2))
	{
		static std::atomic<int> preweight_checked(0);
		if (preweight_checked.fetch_add(1, std::memory_order_relaxed) < 2)
		{
			for (int staged_pass = 0; staged_pass < 2; staged_pass++)
			{
				std::vector<double> slab_out(f_elems, 0.0);
				if (!cudaReconstructPreweight3DSlabImpl(
						h_Fweight, pad_size, max_r2, max_iter, h_blob_lut, blob_lut_size, slab_out.data(),
						min_free_bytes, /*force_host_staged=*/(staged_pass == 1)))
				{
					cleanup();
					REPORT_ERROR("RELION_RECON_SLAB_GPU=2 self-check FAILED: Preweight3DSlab returned false");
				}
				if (slab_mode == 2)
				{
					double max_abs = 0.0, max_ref = 1.0;
					for (size_t i = 0; i < f_elems; i++)
					{
						const double rv = h_Fnewweight[i];
						const double gv = slab_out[i];
						const double ad = std::fabs(gv - rv);
						if (std::fabs(rv) > max_ref) max_ref = std::fabs(rv);
						if (ad > max_abs) max_abs = ad;
						if (!std::isfinite(ad))
						{
							cleanup();
							REPORT_ERROR("RELION_RECON_SLAB_GPU=2 self-check FAILED: non-finite value in Preweight3DSlab");
						}
					}
					const double rel = max_abs / max_ref;
					// 10 iterative gridding steps execute 20 consecutive 3D FP64 FFTs with
					// per-voxel division by max(1e-6, w), amplifying ~1e-16 cuFFT rounding up
					// to ~1e-11..1e-10 on ill-conditioned high-frequency shells; 1e-9 preserves
					// 9 digits of FP64 accuracy while preventing false-positive self-check aborts.
					if (rel > 1e-9)
					{
						cleanup();
						std::ostringstream oss;
						oss.imbue(std::locale::classic());
						oss << std::scientific << rel;
						REPORT_ERROR("RELION_RECON_SLAB_GPU=2 self-check FAILED in Preweight3DSlab (staged="
							+ std::to_string(staged_pass) + "): max_rel_err=" + oss.str());
					}
					std::cout << " [RELION_RECON_SLAB_GPU=2] PASS Preweight3D (pad_size=" << pad_size
					          << ", host_staged=" << staged_pass << ", max_rel_err=" << rel << ")" << std::endl;
				}
			}
		}
	}

	cleanup();
	return true;
}

bool cudaReconstructWindowToRealSpace3D(
	const Complex *h_Fconv,
	int pad_size,
	int padoridim,
	int ori_size,
	double padding_factor,
	double normfft,
	bool is_nn_grid,
	RFLOAT *h_vol_out,
	int gpu_dev_id,
	size_t min_free_bytes,
	bool do_gridding_correct)
{
	if (pad_size <= 0 || padoridim <= 0 || ori_size <= 0 || padoridim < ori_size || (padoridim & 1) != 0 || h_Fconv == NULL || h_vol_out == NULL)
		return false;
	if (isGpuReconstructDisabled())
		return false;

	GpuReconSemGuard sem_guard;
	if (!sem_guard.lock(gpu_dev_id))
		return false;

	int prev_dev = 0;
	bool has_prev_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
	if (cudaSetDevice(gpu_dev_id) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}

	cufftHandle plan_z2d = 0;
	bool has_z2d = false;

	auto cleanup = [&]()
	{
		if (has_z2d)
		{
			cudaDeviceSynchronize();
			cufftDestroy(plan_z2d);
			has_z2d = false;
		}
		cudaGetLastError();
		if (has_prev_dev && prev_dev != gpu_dev_id)
			cudaSetDevice(prev_dev);
	};

	const int in_x = pad_size / 2 + 1;
	const int out_x = padoridim / 2 + 1;
	const int real_pitch = 2 * out_x;

	// Probe in-place 3D Z2D plan for (padoridim, padoridim, padoridim); if 3D plan fails on tight VRAM, fall through to slab Z2D.
	long long int n[3] = {padoridim, padoridim, padoridim};
	long long int c_embed[3] = {padoridim, padoridim, out_x};
	long long int r_embed[3] = {padoridim, padoridim, real_pitch};
	const long long int cdist = static_cast<long long int>(padoridim) * static_cast<long long int>(padoridim) * static_cast<long long int>(out_x);
	const long long int rdist = static_cast<long long int>(padoridim) * static_cast<long long int>(padoridim) * static_cast<long long int>(real_pitch);
	size_t ws_z2d = 0;
	bool plan_3d_ok = false;

	if (cufftCreate(&plan_z2d) == CUFFT_SUCCESS)
	{
		has_z2d = true;
		if (cufftSetAutoAllocation(plan_z2d, 0) == CUFFT_SUCCESS &&
			cufftMakePlanMany64(plan_z2d, 3, n, c_embed, 1, cdist, r_embed, 1, rdist, CUFFT_Z2D, 1, &ws_z2d) == CUFFT_SUCCESS)
		{
			plan_3d_ok = true;
		}
		else
		{
			cufftDestroy(plan_z2d);
			has_z2d = false;
			cudaGetLastError();
		}
	}

	const size_t in_elems = static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size) * static_cast<size_t>(in_x);
	const size_t out_elems = static_cast<size_t>(padoridim) * static_cast<size_t>(padoridim) * static_cast<size_t>(out_x);
	const size_t vol_elems = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);

	const size_t in_bytes = in_elems * sizeof(cufftDoubleComplex);
	const size_t buf_bytes = out_elems * sizeof(cufftDoubleComplex);
	const size_t vol_bytes = vol_elems * sizeof(double);

	// Phased allocation peak: max(in + buf, buf + ws_z2d, buf + vol + 64)
	const int slab_mode = getReconSlabGpuMode();
	const int upload_slab_z = std::min(32, std::max(1, std::min(pad_size, padoridim)));
	const size_t in_slab_bytes = static_cast<size_t>(upload_slab_z) * static_cast<size_t>(pad_size) * static_cast<size_t>(in_x) * sizeof(cufftDoubleComplex);
	const size_t peak_full = std::max<size_t>(in_bytes + buf_bytes, std::max<size_t>(buf_bytes + ws_z2d, buf_bytes + vol_bytes + static_cast<size_t>(64)));
	const size_t base_margin = 512ULL << 20;

	size_t mem_free = 0, mem_tot = 0;
	if (cudaMemGetInfo(&mem_free, &mem_tot) != cudaSuccess || mem_free <= base_margin || (mem_free - base_margin) <= min_free_bytes)
	{
		releaseAuxGpuCachesForDevice(gpu_dev_id);
		if (cudaMemGetInfo(&mem_free, &mem_tot) != cudaSuccess || mem_free <= base_margin || (mem_free - base_margin) <= min_free_bytes)
		{
			cleanup();
			return false;
		}
	}
	size_t avail_bytes = mem_free - base_margin - min_free_bytes;
	if (plan_3d_ok && avail_bytes <= peak_full)
	{
		releaseAuxGpuCachesForDevice(gpu_dev_id);
		if (cudaMemGetInfo(&mem_free, &mem_tot) == cudaSuccess && mem_free > base_margin && (mem_free - base_margin) > min_free_bytes)
			avail_bytes = mem_free - base_margin - min_free_bytes;
	}
	const bool full_fits = plan_3d_ok && (avail_bytes > peak_full);

	bool use_slab_upload = (slab_mode > 0) && !full_fits;
	bool use_slab_fft = !plan_3d_ok;

	if (!full_fits)
	{
		if (slab_mode == 0)
		{
			cleanup();
			return false;
		}
		if (avail_bytes <= std::max<size_t>(buf_bytes + in_slab_bytes, buf_bytes + vol_bytes + 64ULL))
		{
			cleanup();
			return false;
		}
		if (!plan_3d_ok || avail_bytes <= buf_bytes + ws_z2d)
			use_slab_fft = true;
	}

	const int mode2s = getReconSlab2StreamMode();
	const bool default_2s = (mode2s > 0);
	auto runWindowToReal = [&](bool do_slab_up, bool do_slab_z2d, bool use_2stream, std::vector<double> *out_f64_opt) -> bool
	{
		cufftDoubleComplex *l_in[2] = {NULL, NULL};
		cufftDoubleComplex *h_pin_in[2] = {NULL, NULL};
		cudaStream_t up_streams[2] = {0, 0};
		bool has_up_streams[2] = {false, false};
		cudaEvent_t ev_up[2] = {0, 0};
		bool has_ev_up[2] = {false, false};
		cufftDoubleComplex *l_buf = NULL;
		void *l_work = NULL;
		double *l_bg = NULL;
		double *l_vol = NULL;
		SlabFft3DExecutor l_slab_fft;
		cufftHandle l_plan = 0;
		bool has_l_plan = false;

		auto l_clean = [&]() {
			if (has_up_streams[0] || has_up_streams[1])
				cudaDeviceSynchronize();
			l_slab_fft.destroy();
			if (has_l_plan) { cudaDeviceSynchronize(); cufftDestroy(l_plan); has_l_plan = false; }
			for (int s = 0; s < 2; s++)
			{
				if (has_ev_up[s])      { cudaEventDestroy(ev_up[s]);      has_ev_up[s] = false; }
				if (has_up_streams[s]) { cudaStreamDestroy(up_streams[s]); has_up_streams[s] = false; }
				if (h_pin_in[s])       { cudaFreeHost(h_pin_in[s]);       h_pin_in[s] = NULL; }
				if (l_in[s])           { cudaFree(l_in[s]);               l_in[s] = NULL; }
			}
			if (l_vol)  { cudaFree(l_vol);  l_vol = NULL; }
			if (l_bg)   { cudaFree(l_bg);   l_bg = NULL; }
			if (l_work) { cudaFree(l_work); l_work = NULL; }
			if (l_buf)  { cudaFree(l_buf);  l_buf = NULL; }
			cudaGetLastError();
		};

		if (cudaMalloc(&l_buf, buf_bytes) != cudaSuccess) { l_clean(); return false; }

		const int threads = 256;
		const size_t in_xy = static_cast<size_t>(pad_size) * static_cast<size_t>(in_x);
		if (!do_slab_up)
		{
			if (cudaMalloc(&l_in[0], in_bytes) != cudaSuccess) { l_clean(); return false; }
			if (sizeof(Complex) == sizeof(cufftDoubleComplex))
			{
				if (!copyHostDevicePinnedAsync(gpu_dev_id, l_in[0], h_Fconv, in_bytes, cudaMemcpyHostToDevice, 0)) { l_clean(); return false; }
			}
			else
			{
				std::vector<cufftDoubleComplex> tmp_in(in_elems);
				for (size_t i = 0; i < in_elems; i++) { tmp_in[i].x = (double)h_Fconv[i].real; tmp_in[i].y = (double)h_Fconv[i].imag; }
				if (!copyHostDevicePinnedAsync(gpu_dev_id, l_in[0], tmp_in.data(), in_bytes, cudaMemcpyHostToDevice, 0)) { l_clean(); return false; }
			}
			if (out_x > in_x)
			{
				if (cudaMemset(l_buf, 0, buf_bytes) != cudaSuccess) { l_clean(); return false; }
				const int blocks = static_cast<int>(std::min<size_t>((in_elems + threads - 1) / threads, 65535ULL));
				k_windowFourierUpsizeAndCenterSign<<<blocks, threads>>>(l_in[0], l_buf, pad_size, in_x, padoridim, out_x);
			}
			else
			{
				const int blocks = static_cast<int>(std::min<size_t>((out_elems + threads - 1) / threads, 65535ULL));
				k_windowFourierDownsizeAndCenterSign<<<blocks, threads>>>(l_in[0], l_buf, pad_size, in_x, padoridim, out_x);
			}
			if (cudaGetLastError() != cudaSuccess) { l_clean(); return false; }
			cudaFree(l_in[0]); l_in[0] = NULL;
		}
		else
		{
			int up_slots = 1;
			bool use_pinned_up = false;
			if (cudaMalloc(&l_in[0], in_slab_bytes) != cudaSuccess) { l_clean(); return false; }
			if (use_2stream)
			{
				if (cudaMalloc(&l_in[1], in_slab_bytes) == cudaSuccess)
				{
					up_slots = 2;
				}
				else
				{
					cudaGetLastError();
					up_slots = 1;
				}
				bool pin_ok = true;
				for (int s = 0; s < up_slots; s++)
				{
					if (cudaStreamCreateWithFlags(&up_streams[s], cudaStreamNonBlocking) != cudaSuccess) { pin_ok = false; break; }
					has_up_streams[s] = true;
					if (cudaEventCreateWithFlags(&ev_up[s], cudaEventDisableTiming) != cudaSuccess) { pin_ok = false; break; }
					has_ev_up[s] = true;
					if (cudaMallocHost(&h_pin_in[s], in_slab_bytes) != cudaSuccess) { pin_ok = false; break; }
				}
				if (pin_ok)
				{
					use_pinned_up = true;
				}
				else
				{
					for (int s = 0; s < 2; s++)
					{
						if (has_ev_up[s])      { cudaEventDestroy(ev_up[s]);      has_ev_up[s] = false; }
						if (has_up_streams[s]) { cudaStreamDestroy(up_streams[s]); has_up_streams[s] = false; }
						if (h_pin_in[s])       { cudaFreeHost(h_pin_in[s]);       h_pin_in[s] = NULL; }
					}
					if (l_in[1]) { cudaFree(l_in[1]); l_in[1] = NULL; }
					up_slots = 1;
					cudaGetLastError();
				}
			}

			std::vector<cufftDoubleComplex> tmp_slab;
			bool up_busy[2] = {false, false};
			int up_slab_idx = 0;

			auto enqueueSlabUploadAndKernel = [&](int in_z_start, int out_z_start, int cur_z, bool is_upsize) -> bool {
				const size_t n_in = static_cast<size_t>(cur_z) * in_xy;
				const size_t off = static_cast<size_t>(in_z_start) * in_xy;
				const int slot = (use_pinned_up && up_slots == 2) ? (up_slab_idx & 1) : 0;
				up_slab_idx++;

				if (use_pinned_up)
				{
					if (up_busy[slot])
					{
						if (cudaEventSynchronize(ev_up[slot]) != cudaSuccess) return false;
						up_busy[slot] = false;
					}
					if (sizeof(Complex) == sizeof(cufftDoubleComplex))
						std::memcpy(h_pin_in[slot], h_Fconv + off, n_in * sizeof(cufftDoubleComplex));
					else
					{
						for (size_t i = 0; i < n_in; i++)
						{
							h_pin_in[slot][i].x = static_cast<double>(h_Fconv[off + i].real);
							h_pin_in[slot][i].y = static_cast<double>(h_Fconv[off + i].imag);
						}
					}
					if (cudaMemcpyAsync(l_in[slot], h_pin_in[slot], n_in * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice, up_streams[slot]) != cudaSuccess)
						return false;
					if (is_upsize)
					{
						const int blocks = static_cast<int>(std::min<size_t>((n_in + threads - 1) / threads, 65535ULL));
						k_windowFourierUpsizeAndCenterSignSlab<<<blocks, threads, 0, up_streams[slot]>>>(
							l_in[slot], l_buf, pad_size, in_x, padoridim, out_x, out_z_start, cur_z);
					}
					else
					{
						const size_t n_out = static_cast<size_t>(cur_z) * static_cast<size_t>(padoridim) * static_cast<size_t>(out_x);
						const int blocks = static_cast<int>(std::min<size_t>((n_out + threads - 1) / threads, 65535ULL));
						k_windowFourierDownsizeAndCenterSignSlab<<<blocks, threads, 0, up_streams[slot]>>>(
							l_in[slot], l_buf, pad_size, in_x, padoridim, out_x, out_z_start, cur_z);
					}
					if (cudaGetLastError() != cudaSuccess ||
						cudaEventRecord(ev_up[slot], up_streams[slot]) != cudaSuccess)
						return false;
					up_busy[slot] = true;
					return true;
				}
				else
				{
					if (sizeof(Complex) == sizeof(cufftDoubleComplex))
					{
						if (cudaMemcpy(l_in[0], h_Fconv + off, n_in * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice) != cudaSuccess)
							return false;
					}
					else
					{
						tmp_slab.resize(n_in);
						for (size_t i = 0; i < n_in; i++)
						{
							tmp_slab[i].x = static_cast<double>(h_Fconv[off + i].real);
							tmp_slab[i].y = static_cast<double>(h_Fconv[off + i].imag);
						}
						if (cudaMemcpy(l_in[0], tmp_slab.data(), n_in * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice) != cudaSuccess)
							return false;
					}
					if (is_upsize)
					{
						const int blocks = static_cast<int>(std::min<size_t>((n_in + threads - 1) / threads, 65535ULL));
						k_windowFourierUpsizeAndCenterSignSlab<<<blocks, threads>>>(
							l_in[0], l_buf, pad_size, in_x, padoridim, out_x, out_z_start, cur_z);
					}
					else
					{
						const size_t n_out = static_cast<size_t>(cur_z) * static_cast<size_t>(padoridim) * static_cast<size_t>(out_x);
						const int blocks = static_cast<int>(std::min<size_t>((n_out + threads - 1) / threads, 65535ULL));
						k_windowFourierDownsizeAndCenterSignSlab<<<blocks, threads>>>(
							l_in[0], l_buf, pad_size, in_x, padoridim, out_x, out_z_start, cur_z);
					}
					return (cudaGetLastError() == cudaSuccess);
				}
			};

			if (out_x > in_x)
			{
				if (cudaMemset(l_buf, 0, buf_bytes) != cudaSuccess) { l_clean(); return false; }
				// Ensure stream-0 zero-fill completes before non-blocking upload streams write to l_buf
				if (use_pinned_up && cudaDeviceSynchronize() != cudaSuccess) { l_clean(); return false; }
				for (int z0 = 0; z0 < pad_size; z0 += upload_slab_z)
				{
					const int cur_z = std::min(upload_slab_z, pad_size - z0);
					if (!enqueueSlabUploadAndKernel(z0, z0, cur_z, /*is_upsize=*/true)) { l_clean(); return false; }
				}
			}
			else
			{
				// Contiguous positive-frequency range k in [0, out_x) -> ik = k
				for (int z0 = 0; z0 < out_x; z0 += upload_slab_z)
				{
					const int cur_z = std::min(upload_slab_z, out_x - z0);
					if (!enqueueSlabUploadAndKernel(z0, z0, cur_z, /*is_upsize=*/false)) { l_clean(); return false; }
				}
				// Contiguous negative-frequency range k in [out_x, padoridim) -> ik = k - padoridim + pad_size
				for (int z0 = out_x; z0 < padoridim; z0 += upload_slab_z)
				{
					const int cur_z = std::min(upload_slab_z, padoridim - z0);
					const int in_z0 = z0 - padoridim + pad_size;
					if (!enqueueSlabUploadAndKernel(in_z0, z0, cur_z, /*is_upsize=*/false)) { l_clean(); return false; }
				}
			}
			if (use_pinned_up)
			{
				for (int s = 0; s < up_slots; s++)
				{
					if (up_busy[s] && cudaEventSynchronize(ev_up[s]) != cudaSuccess) { l_clean(); return false; }
				}
			}
			for (int s = 0; s < 2; s++)
			{
				if (has_ev_up[s])      { cudaEventDestroy(ev_up[s]);      has_ev_up[s] = false; }
				if (has_up_streams[s]) { cudaStreamDestroy(up_streams[s]); has_up_streams[s] = false; }
				if (h_pin_in[s])       { cudaFreeHost(h_pin_in[s]);       h_pin_in[s] = NULL; }
				if (l_in[s])           { cudaFree(l_in[s]);               l_in[s] = NULL; }
			}
		}

		// Stage 2: in-place CUFFT_Z2D (reuse pre-built 3D plan when available, else 1D-Z + 2D-XY slab)
		bool ran_3d_z2d = false;
		if (!do_slab_z2d)
		{
			size_t l_ws = ws_z2d;
			cufftHandle use_plan = 0;
			bool has_use_plan = false;
			bool owns_l_plan = false;
			if (has_z2d)
			{
				use_plan = plan_z2d;
				has_use_plan = true;
			}
			else if (cufftCreate(&l_plan) == CUFFT_SUCCESS)
			{
				has_l_plan = true;
				owns_l_plan = true;
				if (cufftSetAutoAllocation(l_plan, 0) == CUFFT_SUCCESS &&
					cufftMakePlanMany64(l_plan, 3, n, c_embed, 1, cdist, r_embed, 1, rdist, CUFFT_Z2D, 1, &l_ws) == CUFFT_SUCCESS)
				{
					use_plan = l_plan;
					has_use_plan = true;
				}
			}
			bool ws_ok = has_use_plan;
			if (ws_ok && l_ws > 0)
			{
				ws_ok = (cudaMalloc(&l_work, l_ws) == cudaSuccess) && (cufftSetWorkArea(use_plan, l_work) == CUFFT_SUCCESS);
				if (!ws_ok) { if (l_work) { cudaFree(l_work); l_work = NULL; } cudaGetLastError(); }
			}
			bool exec_attempted = false;
			if (ws_ok)
			{
				exec_attempted = true;
				if (cufftExecZ2D(use_plan, l_buf, reinterpret_cast<cufftDoubleReal *>(l_buf)) == CUFFT_SUCCESS &&
					cudaDeviceSynchronize() == cudaSuccess)
				{
					ran_3d_z2d = true;
				}
			}
			if (owns_l_plan && has_l_plan) { cufftDestroy(l_plan); has_l_plan = false; }
			else if (has_z2d) { cufftDestroy(plan_z2d); has_z2d = false; }
			if (l_work) { cudaFree(l_work); l_work = NULL; }
			// If cufftExecZ2D was attempted and failed, l_buf may be partially overwritten; return false so outer retry re-uploads clean data.
			if (!ran_3d_z2d && (exec_attempted || slab_mode == 0)) { l_clean(); return false; }
		}
		if (!ran_3d_z2d)
		{
			if (has_z2d) { cufftDestroy(plan_z2d); has_z2d = false; }
			size_t mf2 = 0, mt2 = 0;
			if (cudaMemGetInfo(&mf2, &mt2) != cudaSuccess ||
				mf2 <= base_margin || (mf2 - base_margin) <= min_free_bytes)
			{
				l_clean();
				return false;
			}
			const size_t avail2 = mf2 - base_margin - min_free_bytes;
			int cur_dev = 0, sm_count = 32;
			if (cudaGetDevice(&cur_dev) == cudaSuccess)
			{
				int v = 0;
				if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, cur_dev) == cudaSuccess && v > 0)
					sm_count = v;
			}
			cudaGetLastError();
			int sz2 = std::max(16, std::min(64, std::min(padoridim, sm_count / 2)));
			const size_t pb_target = std::max<size_t>(32ULL << 20, std::min<size_t>(256ULL << 20, avail2 / 16ULL));
			const size_t one_p = std::max<size_t>(1, static_cast<size_t>(padoridim) * sizeof(cufftDoubleComplex));
			int pb2 = static_cast<int>(std::max<size_t>(2048ULL, std::min<size_t>(32768ULL, pb_target / one_p)));

			int fft_streams2 = use_2stream ? 2 : 1;
			bool z2d_plan_ok = false;
			for (int attempt = 0; attempt < 9; attempt++)
			{
				if (l_slab_fft.createPlans(padoridim, /*with_d2z=*/false, sz2, pb2, fft_streams2, use_2stream) &&
					avail2 > l_slab_fft.auxBytes())
				{
					z2d_plan_ok = true;
					break;
				}
				l_slab_fft.destroy();
				if (sz2 <= 4 && pb2 <= 512)
				{
					if (fft_streams2 > 1)
					{
						fft_streams2 = 1;
						continue;
					}
					break;
				}
				sz2 = std::max(4, sz2 / 2);
				pb2 = std::max(512, pb2 / 2);
			}
			if (fft_streams2 == 2 && cudaDeviceSynchronize() != cudaSuccess) { l_clean(); return false; }
			if (!z2d_plan_ok || !l_slab_fft.allocAux() || !l_slab_fft.execZ2D(l_buf) || cudaDeviceSynchronize() != cudaSuccess)
			{
				l_clean();
				return false;
			}
			l_slab_fft.destroy();
		}

		// Stage 3: exact FP64 softMaskOutsideMap Pass 1 + fused Pass 2
		if (cudaMalloc(&l_bg, 2 * sizeof(double)) != cudaSuccess ||
			cudaMemset(l_bg, 0, 2 * sizeof(double)) != cudaSuccess ||
			cudaMalloc(&l_vol, vol_bytes) != cudaSuccess)
		{
			l_clean();
			return false;
		}
		const double inv_normfft = 1.0 / normfft;
		const double inv_norm_grid = 1.0 / (static_cast<double>(ori_size) * padding_factor);
		int sm_red = 64;
		{
			int cd = 0, v = 0;
			if (cudaGetDevice(&cd) == cudaSuccess &&
				cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, cd) == cudaSuccess && v > 0)
				sm_red = v;
			cudaGetLastError();
		}
		const size_t red_cap = std::max<size_t>(256ULL, 4ULL * static_cast<size_t>(sm_red));
		const int blocks_reduce = static_cast<int>(std::min<size_t>((vol_elems + threads - 1) / threads, red_cap));
		const int blocks_vol = static_cast<int>(std::min<size_t>((vol_elems + threads - 1) / threads, 65535ULL));

		k_softMaskBgReduce3D<<<blocks_reduce, threads>>>(
			reinterpret_cast<const double *>(l_buf), padoridim, real_pitch, ori_size, inv_normfft, l_bg);
		if (cudaGetLastError() != cudaSuccess) { l_clean(); return false; }

		k_windowSoftMaskAndGridCorrect3D<<<blocks_vol, threads>>>(
			reinterpret_cast<const double *>(l_buf), l_vol, padoridim, real_pitch, ori_size,
			inv_normfft, l_bg, inv_norm_grid, is_nn_grid, do_gridding_correct);
		if (cudaGetLastError() != cudaSuccess) { l_clean(); return false; }

		if (out_f64_opt != NULL)
		{
			out_f64_opt->resize(vol_elems);
			if (!copyHostDevicePinnedAsync(gpu_dev_id, out_f64_opt->data(), l_vol, vol_bytes, cudaMemcpyDeviceToHost, 0) ||
				cudaDeviceSynchronize() != cudaSuccess)
			{
				l_clean();
				return false;
			}
		}
		else if (sizeof(RFLOAT) == sizeof(double))
		{
			if (!copyHostDevicePinnedAsync(gpu_dev_id, h_vol_out, l_vol, vol_bytes, cudaMemcpyDeviceToHost, 0) ||
				cudaDeviceSynchronize() != cudaSuccess)
			{
				l_clean();
				return false;
			}
		}
		else
		{
			std::vector<double> tmp_vol(vol_elems);
			if (!copyHostDevicePinnedAsync(gpu_dev_id, tmp_vol.data(), l_vol, vol_bytes, cudaMemcpyDeviceToHost, 0) ||
				cudaDeviceSynchronize() != cudaSuccess)
			{
				l_clean();
				return false;
			}
			for (size_t i = 0; i < vol_elems; i++)
				h_vol_out[i] = static_cast<RFLOAT>(tmp_vol[i]);
		}

		l_clean();
		return true;
	};

	if (use_slab_fft && has_z2d) { cufftDestroy(plan_z2d); has_z2d = false; }

	bool ran_slab_actual = (use_slab_upload && use_slab_fft);
	if (!runWindowToReal(use_slab_upload, use_slab_fft, default_2s, NULL))
	{
		// Fragmentation fallback: if full 3D path failed, retry once with slab upload + slab Z2D
		if (slab_mode > 0 && (!use_slab_upload || !use_slab_fft))
		{
			if (has_z2d) { cufftDestroy(plan_z2d); has_z2d = false; }
			ran_slab_actual = true;
			if (!runWindowToReal(/*do_slab_up=*/true, /*do_slab_z2d=*/true, default_2s, NULL))
			{
				cleanup();
				return false;
			}
		}
		else
		{
			cleanup();
			return false;
		}
	}

	// Live self-check (RELION_RECON_SLAB_2STREAM=2): compare 2-stream slab vs legacy 1-stream slab
	if (mode2s == 2 && slab_mode > 0)
	{
		static std::atomic<int> win_2s_checked(0);
		if (win_2s_checked.fetch_add(1, std::memory_order_relaxed) < 2)
		{
			std::vector<double> ref_vol, fast_vol;
			const double *fast_ptr = NULL;
			if (ran_slab_actual && sizeof(RFLOAT) == sizeof(double))
			{
				fast_ptr = reinterpret_cast<const double *>(h_vol_out);
			}
			else
			{
				if (!runWindowToReal(/*do_slab_up=*/true, /*do_slab_z2d=*/true, /*use_2stream=*/true, &fast_vol))
				{
					cleanup();
					REPORT_ERROR("RELION_RECON_SLAB_2STREAM=2 self-check FAILED: 2-stream WindowToRealSpace3D failed");
				}
				fast_ptr = fast_vol.data();
			}
			if (!runWindowToReal(/*do_slab_up=*/true, /*do_slab_z2d=*/true, /*use_2stream=*/false, &ref_vol))
			{
				cleanup();
				REPORT_ERROR("RELION_RECON_SLAB_2STREAM=2 self-check FAILED: legacy 1-stream WindowToRealSpace3D failed");
			}
			double max_abs = 0.0, max_ref = 1.0;
			for (size_t i = 0; i < vol_elems; i++)
			{
				const double rv = ref_vol[i];
				const double gv = fast_ptr[i];
				const double ad = std::fabs(gv - rv);
				if (std::fabs(rv) > max_ref) max_ref = std::fabs(rv);
				if (ad > max_abs) max_abs = ad;
				if (!std::isfinite(ad))
				{
					cleanup();
					REPORT_ERROR("RELION_RECON_SLAB_2STREAM=2 self-check FAILED: non-finite value in WindowToRealSpace3D");
				}
			}
			const double rel = max_abs / max_ref;
			if (rel > 1e-11)
			{
				cleanup();
				std::ostringstream oss;
				oss.imbue(std::locale::classic());
				oss << std::scientific << rel;
				REPORT_ERROR("RELION_RECON_SLAB_2STREAM=2 self-check FAILED in WindowToRealSpace3D: max_rel_err=" + oss.str());
			}
			std::cout << " [RELION_RECON_SLAB_2STREAM=2] PASS WindowToRealSpace3D (ori_size=" << ori_size
			          << ", padoridim=" << padoridim << ", max_rel_err=" << rel << ")" << std::endl;
		}
	}

	// Live self-check (RELION_RECON_SLAB_GPU=2): compare slab-upload + slab-Z2D vs h_vol_out from full 3D path
	if (slab_mode == 2)
	{
		if (full_fits)
		{
			static std::atomic<int> win_checked(0);
			if (win_checked.fetch_add(1, std::memory_order_relaxed) < 2)
			{
				std::vector<double> slab_vol;
				if (!runWindowToReal(/*do_slab_up=*/true, /*do_slab_z2d=*/true, default_2s, &slab_vol))
				{
					cleanup();
					REPORT_ERROR("RELION_RECON_SLAB_GPU=2 self-check FAILED: WindowToRealSpace3D slab execution failed");
				}
				double max_abs = 0.0, max_ref = 1.0;
				for (size_t i = 0; i < vol_elems; i++)
				{
					const double rv = static_cast<double>(h_vol_out[i]);
					const double gv = slab_vol[i];
					const double ad = std::fabs(gv - rv);
					if (std::fabs(rv) > max_ref) max_ref = std::fabs(rv);
					if (ad > max_abs) max_abs = ad;
					if (!std::isfinite(ad))
					{
						cleanup();
						REPORT_ERROR("RELION_RECON_SLAB_GPU=2 self-check FAILED: non-finite value in WindowToRealSpace3D");
					}
				}
				const double rel = max_abs / max_ref;
				const double tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-11 : 1e-6;
				if (rel > tol)
				{
					cleanup();
					std::ostringstream oss;
					oss.imbue(std::locale::classic());
					oss << std::scientific << rel;
					REPORT_ERROR("RELION_RECON_SLAB_GPU=2 self-check FAILED in WindowToRealSpace3D: max_rel_err=" + oss.str());
				}
				std::cout << " [RELION_RECON_SLAB_GPU=2] PASS WindowToRealSpace3D (ori_size=" << ori_size
				          << ", padoridim=" << padoridim << ", max_rel_err=" << rel << ")" << std::endl;
			}
		}
		else
		{
			std::cout << " [RELION_RECON_SLAB_GPU=2] INFO WindowToRealSpace3D ran slab path directly (ori_size=" << ori_size
			          << ", padoridim=" << padoridim << "; 3D single-call exceeded VRAM)" << std::endl;
		}
	}

	cleanup();
	return true;
}

// -------------------- GPU Device Resolution & RAII Guard --------------------

bool cudaResolveGpuDevices(const std::string &gpu_ids, std::vector<int> &devices_out)
{
	devices_out.clear();
	int dev_count = 0;
	if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0)
	{
		cudaGetLastError();
		return false;
	}

	// Empty, "default", or bare --gpu followed by next "--flag" -> all visible CUDA devices
	if (gpu_ids.empty() || gpu_ids == "default" || gpu_ids.rfind("--", 0) == 0)
	{
		devices_out.reserve(dev_count);
		for (int d = 0; d < dev_count; d++)
			devices_out.push_back(d);
		return true;
	}

	// Parse ':' or ',' or whitespace separated integer device indices
	size_t pos = 0;
	while (pos < gpu_ids.size())
	{
		while (pos < gpu_ids.size() && (gpu_ids[pos] == ':' || gpu_ids[pos] == ',' || gpu_ids[pos] == ' ' || gpu_ids[pos] == '\t'))
			pos++;
		if (pos >= gpu_ids.size())
			break;
		size_t end = pos;
		while (end < gpu_ids.size() && gpu_ids[end] != ':' && gpu_ids[end] != ',' && gpu_ids[end] != ' ' && gpu_ids[end] != '\t')
			end++;
		std::string tok = gpu_ids.substr(pos, end - pos);
		char *eptr = NULL;
		long val = std::strtol(tok.c_str(), &eptr, 10);
		if (eptr != tok.c_str() && *eptr == '\0' && val >= 0 && val < dev_count)
			devices_out.push_back(static_cast<int>(val));
		pos = end;
	}

	if (devices_out.empty())
		return false;
	return true;
}

ScopedCudaDeviceGuard::ScopedCudaDeviceGuard(bool enable, int dev_id)
	: enabled_(enable), has_prev_(false), prev_dev_(0), target_dev_(dev_id), ok_(true)
{
	if (!enabled_)
		return;
	has_prev_ = (cudaGetDevice(&prev_dev_) == cudaSuccess);
	if (!has_prev_)
		cudaGetLastError();
	if (cudaSetDevice(target_dev_) != cudaSuccess)
	{
		cudaGetLastError();
		ok_ = false;
	}
}

ScopedCudaDeviceGuard::~ScopedCudaDeviceGuard()
{
	if (enabled_ && ok_ && has_prev_ && prev_dev_ != target_dev_)
	{
		if (cudaSetDevice(prev_dev_) != cudaSuccess)
			cudaGetLastError();
	}
}

// -------------------- Exact-FP64 GPU 2D->3D Backprojection --------------------

namespace
{

static constexpr double RECON_BP_PI = 3.141592653589793238462643383279502884;

__device__ __forceinline__ int recon_round_away_from_zero(double x)
{
	return (x > 0.0) ? static_cast<int>(x + 0.5) : static_cast<int>(x - 0.5);
}

__device__ __forceinline__ void recon_atomic_add_complex(cufftDoubleComplex *dst, double re, double im)
{
	if (re != 0.0)
		recon_atomic_add_double(&dst->x, re);
	if (im != 0.0)
		recon_atomic_add_double(&dst->y, im);
}

__global__ void k_prepAndBackproject2Dto3D_FP64(
	const cufftDoubleComplex * __restrict__ d_fft,
	const CudaBp2DParticleParams * __restrict__ d_params,
	cufftDoubleComplex * __restrict__ d_data,
	double * __restrict__ d_weight,
	const double * const * __restrict__ d_gamma_ptrs,
	const cufftDoubleComplex * const * __restrict__ d_phase_ptrs,
	const double * const * __restrict__ d_mtf_ptrs,
	const double * __restrict__ d_avg_mtf,
	const int * __restrict__ d_og_has_mag,
	const double * __restrict__ d_og_mag,
	int num_optics,
	int n_particles,
	int box_size,
	int sh,
	int vol_xdim,
	int vol_ydim,
	int vol_zdim,
	int vol_start_y,
	int vol_start_z,
	int max_r2,
	int min_r2_nn,
	int is_trilinear,
	int do_ctf,
	int do_ignore_optics,
	int ctf_phase_flipped,
	int only_flip_phases,
	int intact_ctf_first_peak,
	int do_fom_weighting)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= n_particles)
		return;

	const int idx2d = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int n2d = box_size * sh;
	if (idx2d >= n2d)
		return;

	const int i = idx2d / sh;
	const int j = idx2d - i * sh;

	// Skip redundant x == 0 negative-y half-plane (exact match to BackProjector::backproject2Dto3D)
	if (i >= sh && j == 0)
		return;

	const int y = (i < sh) ? i : (i - box_size);
	const CudaBp2DParticleParams p = d_params[b];

	// Early-out 3D sphere check before trig/CTF/LUT loads
	double xp = p.a00 * static_cast<double>(j) + p.a01 * static_cast<double>(y);
	double yp = p.a10 * static_cast<double>(j) + p.a11 * static_cast<double>(y);
	double zp = p.a20 * static_cast<double>(j) + p.a21 * static_cast<double>(y);
	const double r2_3D = xp * xp + yp * yp + zp * zp;
	if (r2_3D > static_cast<double>(max_r2))
		return;

	// Load unnormalized cuFFT output and apply RELION FourierTransformer 1/(s*s) forward normalization
	cufftDoubleComplex val = d_fft[static_cast<size_t>(b) * static_cast<size_t>(n2d) + static_cast<size_t>(idx2d)];
	const double inv_n2 = 1.0 / (static_cast<double>(box_size) * static_cast<double>(box_size));
	val.x *= inv_n2;
	val.y *= inv_n2;

	// CenterFFTbySign (2D: negate when (i ^ j) & 1)
	if ((i ^ j) & 1)
	{
		val.x = -val.x;
		val.y = -val.y;
	}

	// shiftImageInFourierTransform
	if (p.has_shift)
	{
		const double dotp = p.twopi_xshift * static_cast<double>(j) + p.twopi_yshift * static_cast<double>(y);
		double sb, ca;
		sincos(dotp, &sb, &ca);
		const double nr = ca * val.x - sb * val.y;
		const double ni = ca * val.y + sb * val.x;
		val.x = nr;
		val.y = ni;
	}

	double weight_val = 1.0;
	if (do_ctf)
	{
		const int og = p.og_idx;
		const bool valid_og = (!do_ignore_optics && og >= 0 && og < num_optics);

		// obsModel.demodulatePhase and divideByMtf (run inside if(do_ctf), before F2D *= Fctf)
		if (valid_og)
		{
			if (d_phase_ptrs != NULL)
			{
				const cufftDoubleComplex *corr_arr = d_phase_ptrs[og];
				if (corr_arr != NULL)
				{
					// Already pre-conjugated on upload: val *= conj(corr)
					const cufftDoubleComplex c = corr_arr[idx2d];
					const double nr = val.x * c.x - val.y * c.y;
					const double ni = val.x * c.y + val.y * c.x;
					val.x = nr;
					val.y = ni;
				}
			}
			if (d_mtf_ptrs != NULL && d_avg_mtf != NULL)
			{
				const double *mtf_arr = d_mtf_ptrs[og];
				if (mtf_arr != NULL)
				{
					const double m = mtf_arr[idx2d];
					const double am = d_avg_mtf[idx2d];
					const double scale_mtf = (m > 0.0) ? (am / m) : 1.0;
					val.x *= scale_mtf;
					val.y *= scale_mtf;
				}
			}
		}

		// Exact FP64 CTF::getFftwImage(do_damping = true)
		double fx = static_cast<double>(j) * p.inv_s_angpix;
		double fy = static_cast<double>(y) * p.inv_s_angpix;
		if (valid_og && d_og_has_mag != NULL && d_og_has_mag[og])
		{
			const double *M = &d_og_mag[static_cast<size_t>(og) * 4];
			const double xd = M[0] * fx + M[1] * fy;
			const double yd = M[2] * fx + M[3] * fy;
			fx = xd;
			fy = yd;
		}
		const double u2 = fx * fx + fy * fy;
		double gamma = p.K1_Axx * fx * fx + p.K1_2Axy * fx * fy + p.K1_Ayy * fy * fy
		             + p.K2 * (u2 * u2) + p.gamma_const;
		if (valid_og && d_gamma_ptrs != NULL)
		{
			const double *g_arr = d_gamma_ptrs[og];
			if (g_arr != NULL)
				gamma += g_arr[idx2d];
		}

		double ctf_val;
		if (intact_ctf_first_peak && fabs(gamma) < (0.5 * RECON_BP_PI))
			ctf_val = 1.0;
		else
			ctf_val = -sin(gamma);

		if (p.dose >= 0.0)
		{
			if (u2 > 0.0)
			{
				const double d0 = 0.245 * pow(u2, -0.8325) + 2.81;
				ctf_val *= exp(-0.5 * p.dose / d0);
			}
		}
		else if (p.K4 != 0.0)
		{
			ctf_val *= exp(p.K4 * u2);
		}

		if (ctf_phase_flipped)
			ctf_val = fabs(ctf_val);
		else if (only_flip_phases)
			ctf_val = (ctf_val < 0.0) ? -1.0 : 1.0;

		ctf_val *= p.scale;
		// Exact match to RELION SGN(x) = ((x >= 0) ? 1 : -1) including -0.0 -> +1e-8
		if (fabs(ctf_val) < 1e-8)
			ctf_val = (ctf_val >= 0.0) ? 1e-8 : -1e-8;

		if (!p.ctf_premultiplied)
		{
			val.x *= ctf_val;
			val.y *= ctf_val;
		}
		weight_val = ctf_val * ctf_val;
	}

	if (do_fom_weighting)
	{
		val.x *= p.fom;
		val.y *= p.fom;
		weight_val *= p.fom;
	}

	// Reconstructor line 717: zero DC data ONLY (do NOT zero weight_val!)
	if (i == 0 && j == 0)
	{
		val.x = 0.0;
		val.y = 0.0;
	}

	if (weight_val <= 0.0)
		return;

	const size_t xdim_s = static_cast<size_t>(vol_xdim);
	const size_t ydim_s = static_cast<size_t>(vol_ydim);

	if (is_trilinear || r2_3D < static_cast<double>(min_r2_nn))
	{
		bool is_neg_x = false;
		if (xp < 0.0)
		{
			xp = -xp;
			yp = -yp;
			zp = -zp;
			is_neg_x = true;
		}

		const int x0 = static_cast<int>(floor(xp));
		const double fx = xp - static_cast<double>(x0);
		const int x1 = x0 + 1;

		const double y_fl = floor(yp);
		const double fy = yp - y_fl;
		const int y0 = static_cast<int>(y_fl) - vol_start_y;
		const int y1 = y0 + 1;

		const double z_fl = floor(zp);
		const double fz = zp - z_fl;
		const int z0 = static_cast<int>(z_fl) - vol_start_z;
		const int z1 = z0 + 1;

		if (x0 < 0 || x1 >= vol_xdim || y0 < 0 || y1 >= vol_ydim || z0 < 0 || z1 >= vol_zdim)
			return;

		if (is_neg_x)
			val.y = -val.y;

		const double mfx = 1.0 - fx;
		const double mfy = 1.0 - fy;
		const double mfz = 1.0 - fz;

		const double dd000 = mfz * mfy * mfx;
		const double dd001 = mfz * mfy *  fx;
		const double dd010 = mfz *  fy * mfx;
		const double dd011 = mfz *  fy *  fx;
		const double dd100 =  fz * mfy * mfx;
		const double dd101 =  fz * mfy *  fx;
		const double dd110 =  fz *  fy * mfx;
		const double dd111 =  fz *  fy *  fx;

		const size_t z0y0 = (static_cast<size_t>(z0) * ydim_s + static_cast<size_t>(y0)) * xdim_s;
		const size_t z0y1 = (static_cast<size_t>(z0) * ydim_s + static_cast<size_t>(y1)) * xdim_s;
		const size_t z1y0 = (static_cast<size_t>(z1) * ydim_s + static_cast<size_t>(y0)) * xdim_s;
		const size_t z1y1 = (static_cast<size_t>(z1) * ydim_s + static_cast<size_t>(y1)) * xdim_s;

		const size_t idx000 = z0y0 + static_cast<size_t>(x0);
		const size_t idx001 = z0y0 + static_cast<size_t>(x1);
		const size_t idx010 = z0y1 + static_cast<size_t>(x0);
		const size_t idx011 = z0y1 + static_cast<size_t>(x1);
		const size_t idx100 = z1y0 + static_cast<size_t>(x0);
		const size_t idx101 = z1y0 + static_cast<size_t>(x1);
		const size_t idx110 = z1y1 + static_cast<size_t>(x0);
		const size_t idx111 = z1y1 + static_cast<size_t>(x1);

		recon_atomic_add_complex(&d_data[idx000], dd000 * val.x, dd000 * val.y);
		recon_atomic_add_complex(&d_data[idx001], dd001 * val.x, dd001 * val.y);
		recon_atomic_add_complex(&d_data[idx010], dd010 * val.x, dd010 * val.y);
		recon_atomic_add_complex(&d_data[idx011], dd011 * val.x, dd011 * val.y);
		recon_atomic_add_complex(&d_data[idx100], dd100 * val.x, dd100 * val.y);
		recon_atomic_add_complex(&d_data[idx101], dd101 * val.x, dd101 * val.y);
		recon_atomic_add_complex(&d_data[idx110], dd110 * val.x, dd110 * val.y);
		recon_atomic_add_complex(&d_data[idx111], dd111 * val.x, dd111 * val.y);

		if (dd000 * weight_val != 0.0) recon_atomic_add_double(&d_weight[idx000], dd000 * weight_val);
		if (dd001 * weight_val != 0.0) recon_atomic_add_double(&d_weight[idx001], dd001 * weight_val);
		if (dd010 * weight_val != 0.0) recon_atomic_add_double(&d_weight[idx010], dd010 * weight_val);
		if (dd011 * weight_val != 0.0) recon_atomic_add_double(&d_weight[idx011], dd011 * weight_val);
		if (dd100 * weight_val != 0.0) recon_atomic_add_double(&d_weight[idx100], dd100 * weight_val);
		if (dd101 * weight_val != 0.0) recon_atomic_add_double(&d_weight[idx101], dd101 * weight_val);
		if (dd110 * weight_val != 0.0) recon_atomic_add_double(&d_weight[idx110], dd110 * weight_val);
		if (dd111 * weight_val != 0.0) recon_atomic_add_double(&d_weight[idx111], dd111 * weight_val);
	}
	else
	{
		int x0 = recon_round_away_from_zero(xp);
		int y0 = recon_round_away_from_zero(yp);
		int z0 = recon_round_away_from_zero(zp);
		bool is_neg_x = false;
		if (x0 < 0)
		{
			x0 = -x0;
			y0 = -y0;
			z0 = -z0;
			is_neg_x = true;
		}
		const int yr = y0 - vol_start_y;
		const int zr = z0 - vol_start_z;
		if (x0 < 0 || x0 >= vol_xdim || yr < 0 || yr >= vol_ydim || zr < 0 || zr >= vol_zdim)
			return;
		if (is_neg_x)
			val.y = -val.y;

		const size_t idx = (static_cast<size_t>(zr) * ydim_s + static_cast<size_t>(yr)) * xdim_s + static_cast<size_t>(x0);
		recon_atomic_add_complex(&d_data[idx], val.x, val.y);
		recon_atomic_add_double(&d_weight[idx], weight_val);
	}
}

// Z-slab partitioned exact-FP64 2D->3D backprojection kernel (SPA-U4).
// Computes (xp, yp, zp), Friedel flip, exact full-volume bounds check, and Z-slab overlap BEFORE
// FFT load / phase-shift sincos / CTF / optics LUTs. Scatters ONLY corners whose Z-index lies in
// [z_slab_start, z_slab_end) -> zero double-counting, zero missed voxels, zero halo at slab seams.
__global__ void k_prepAndBackproject2Dto3D_FP64_Slab(
	const cufftDoubleComplex * __restrict__ d_fft,
	const CudaBp2DParticleParams * __restrict__ d_params,
	cufftDoubleComplex * __restrict__ d_data,
	double * __restrict__ d_weight,
	const double * const * __restrict__ d_gamma_ptrs,
	const cufftDoubleComplex * const * __restrict__ d_phase_ptrs,
	const double * const * __restrict__ d_mtf_ptrs,
	const double * __restrict__ d_avg_mtf,
	const int * __restrict__ d_og_has_mag,
	const double * __restrict__ d_og_mag,
	int num_optics,
	int n_particles,
	int box_size,
	int sh,
	int vol_xdim,
	int vol_ydim,
	int vol_zdim,
	int vol_start_y,
	int vol_start_z,
	int max_r2,
	int min_r2_nn,
	int is_trilinear,
	int do_ctf,
	int do_ignore_optics,
	int ctf_phase_flipped,
	int only_flip_phases,
	int intact_ctf_first_peak,
	int do_fom_weighting,
	int z_slab_start,
	int z_slab_end)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= n_particles)
		return;

	const int idx2d = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	const int n2d = box_size * sh;
	if (idx2d >= n2d)
		return;

	const int i = idx2d / sh;
	const int j = idx2d - i * sh;

	// Skip redundant x == 0 negative-y half-plane (exact match to BackProjector::backproject2Dto3D)
	if (i >= sh && j == 0)
		return;

	const int y = (i < sh) ? i : (i - box_size);
	const CudaBp2DParticleParams p = d_params[b];

	// Compute (xp, yp, zp) and exact full-volume + Z-slab culling BEFORE shift/CTF/sincos/LUT loads
	double xp = p.a00 * static_cast<double>(j) + p.a01 * static_cast<double>(y);
	double yp = p.a10 * static_cast<double>(j) + p.a11 * static_cast<double>(y);
	double zp = p.a20 * static_cast<double>(j) + p.a21 * static_cast<double>(y);
	const double r2_3D = xp * xp + yp * yp + zp * zp;
	if (r2_3D > static_cast<double>(max_r2))
		return;

	const bool do_trilinear = (is_trilinear || r2_3D < static_cast<double>(min_r2_nn));
	bool is_neg_x = false;
	int x0 = 0, x1 = 0, y0 = 0, y1 = 0, z0 = 0, z1 = 0;
	double fx = 0.0, fy = 0.0, fz = 0.0;

	if (do_trilinear)
	{
		if (xp < 0.0)
		{
			xp = -xp;
			yp = -yp;
			zp = -zp;
			is_neg_x = true;
		}
		x0 = static_cast<int>(floor(xp));
		fx = xp - static_cast<double>(x0);
		x1 = x0 + 1;

		const double y_fl = floor(yp);
		fy = yp - y_fl;
		y0 = static_cast<int>(y_fl) - vol_start_y;
		y1 = y0 + 1;

		const double z_fl = floor(zp);
		fz = zp - z_fl;
		z0 = static_cast<int>(z_fl) - vol_start_z;
		z1 = z0 + 1;

		// Exact full-volume bounds check
		if (x0 < 0 || x1 >= vol_xdim || y0 < 0 || y1 >= vol_ydim || z0 < 0 || z1 >= vol_zdim)
			return;
		// Early-out if neither z0 nor z1 intersects [z_slab_start, z_slab_end)
		if (z1 < z_slab_start || z0 >= z_slab_end)
			return;
	}
	else
	{
		x0 = recon_round_away_from_zero(xp);
		int iy0 = recon_round_away_from_zero(yp);
		int iz0 = recon_round_away_from_zero(zp);
		if (x0 < 0)
		{
			x0 = -x0;
			iy0 = -iy0;
			iz0 = -iz0;
			is_neg_x = true;
		}
		y0 = iy0 - vol_start_y;
		z0 = iz0 - vol_start_z;
		// Exact full-volume bounds check
		if (x0 < 0 || x0 >= vol_xdim || y0 < 0 || y0 >= vol_ydim || z0 < 0 || z0 >= vol_zdim)
			return;
		// Early-out if zr is outside [z_slab_start, z_slab_end)
		if (z0 < z_slab_start || z0 >= z_slab_end)
			return;
	}

	// Load unnormalized cuFFT output and apply RELION FourierTransformer 1/(s*s) forward normalization
	cufftDoubleComplex val = d_fft[static_cast<size_t>(b) * static_cast<size_t>(n2d) + static_cast<size_t>(idx2d)];
	const double inv_n2 = 1.0 / (static_cast<double>(box_size) * static_cast<double>(box_size));
	val.x *= inv_n2;
	val.y *= inv_n2;

	// CenterFFTbySign (2D: negate when (i ^ j) & 1)
	if ((i ^ j) & 1)
	{
		val.x = -val.x;
		val.y = -val.y;
	}

	// shiftImageInFourierTransform
	if (p.has_shift)
	{
		const double dotp = p.twopi_xshift * static_cast<double>(j) + p.twopi_yshift * static_cast<double>(y);
		double sb, ca;
		sincos(dotp, &sb, &ca);
		const double nr = ca * val.x - sb * val.y;
		const double ni = ca * val.y + sb * val.x;
		val.x = nr;
		val.y = ni;
	}

	double weight_val = 1.0;
	if (do_ctf)
	{
		const int og = p.og_idx;
		const bool valid_og = (!do_ignore_optics && og >= 0 && og < num_optics);

		if (valid_og)
		{
			if (d_phase_ptrs != NULL)
			{
				const cufftDoubleComplex *corr_arr = d_phase_ptrs[og];
				if (corr_arr != NULL)
				{
					const cufftDoubleComplex c = corr_arr[idx2d];
					const double nr = val.x * c.x - val.y * c.y;
					const double ni = val.x * c.y + val.y * c.x;
					val.x = nr;
					val.y = ni;
				}
			}
			if (d_mtf_ptrs != NULL && d_avg_mtf != NULL)
			{
				const double *mtf_arr = d_mtf_ptrs[og];
				if (mtf_arr != NULL)
				{
					const double m = mtf_arr[idx2d];
					const double am = d_avg_mtf[idx2d];
					const double scale_mtf = (m > 0.0) ? (am / m) : 1.0;
					val.x *= scale_mtf;
					val.y *= scale_mtf;
				}
			}
		}

		double fx_u = static_cast<double>(j) * p.inv_s_angpix;
		double fy_u = static_cast<double>(y) * p.inv_s_angpix;
		if (valid_og && d_og_has_mag != NULL && d_og_has_mag[og])
		{
			const double *M = &d_og_mag[static_cast<size_t>(og) * 4];
			const double xd = M[0] * fx_u + M[1] * fy_u;
			const double yd = M[2] * fx_u + M[3] * fy_u;
			fx_u = xd;
			fy_u = yd;
		}
		const double u2 = fx_u * fx_u + fy_u * fy_u;
		double gamma = p.K1_Axx * fx_u * fx_u + p.K1_2Axy * fx_u * fy_u + p.K1_Ayy * fy_u * fy_u
		             + p.K2 * (u2 * u2) + p.gamma_const;
		if (valid_og && d_gamma_ptrs != NULL)
		{
			const double *g_arr = d_gamma_ptrs[og];
			if (g_arr != NULL)
				gamma += g_arr[idx2d];
		}

		double ctf_val;
		if (intact_ctf_first_peak && fabs(gamma) < (0.5 * RECON_BP_PI))
			ctf_val = 1.0;
		else
			ctf_val = -sin(gamma);

		if (p.dose >= 0.0)
		{
			if (u2 > 0.0)
			{
				const double d0 = 0.245 * pow(u2, -0.8325) + 2.81;
				ctf_val *= exp(-0.5 * p.dose / d0);
			}
		}
		else if (p.K4 != 0.0)
		{
			ctf_val *= exp(p.K4 * u2);
		}

		if (ctf_phase_flipped)
			ctf_val = fabs(ctf_val);
		else if (only_flip_phases)
			ctf_val = (ctf_val < 0.0) ? -1.0 : 1.0;

		ctf_val *= p.scale;
		if (fabs(ctf_val) < 1e-8)
			ctf_val = (ctf_val >= 0.0) ? 1e-8 : -1e-8;

		if (!p.ctf_premultiplied)
		{
			val.x *= ctf_val;
			val.y *= ctf_val;
		}
		weight_val = ctf_val * ctf_val;
	}

	if (do_fom_weighting)
	{
		val.x *= p.fom;
		val.y *= p.fom;
		weight_val *= p.fom;
	}

	if (i == 0 && j == 0)
	{
		val.x = 0.0;
		val.y = 0.0;
	}

	if (weight_val <= 0.0)
		return;

	if (is_neg_x)
		val.y = -val.y;

	const size_t xdim_s = static_cast<size_t>(vol_xdim);
	const size_t ydim_s = static_cast<size_t>(vol_ydim);

	if (do_trilinear)
	{
		const double mfx = 1.0 - fx;
		const double mfy = 1.0 - fy;
		const double mfz = 1.0 - fz;

		if (z0 >= z_slab_start && z0 < z_slab_end)
		{
			const double dd000 = mfz * mfy * mfx;
			const double dd001 = mfz * mfy *  fx;
			const double dd010 = mfz *  fy * mfx;
			const double dd011 = mfz *  fy *  fx;

			const size_t z0_loc = static_cast<size_t>(z0 - z_slab_start);
			const size_t z0y0 = (z0_loc * ydim_s + static_cast<size_t>(y0)) * xdim_s;
			const size_t z0y1 = (z0_loc * ydim_s + static_cast<size_t>(y1)) * xdim_s;

			const size_t idx000 = z0y0 + static_cast<size_t>(x0);
			const size_t idx001 = z0y0 + static_cast<size_t>(x1);
			const size_t idx010 = z0y1 + static_cast<size_t>(x0);
			const size_t idx011 = z0y1 + static_cast<size_t>(x1);

			recon_atomic_add_complex(&d_data[idx000], dd000 * val.x, dd000 * val.y);
			recon_atomic_add_complex(&d_data[idx001], dd001 * val.x, dd001 * val.y);
			recon_atomic_add_complex(&d_data[idx010], dd010 * val.x, dd010 * val.y);
			recon_atomic_add_complex(&d_data[idx011], dd011 * val.x, dd011 * val.y);

			if (dd000 * weight_val != 0.0) recon_atomic_add_double(&d_weight[idx000], dd000 * weight_val);
			if (dd001 * weight_val != 0.0) recon_atomic_add_double(&d_weight[idx001], dd001 * weight_val);
			if (dd010 * weight_val != 0.0) recon_atomic_add_double(&d_weight[idx010], dd010 * weight_val);
			if (dd011 * weight_val != 0.0) recon_atomic_add_double(&d_weight[idx011], dd011 * weight_val);
		}

		if (z1 >= z_slab_start && z1 < z_slab_end)
		{
			const double dd100 =  fz * mfy * mfx;
			const double dd101 =  fz * mfy *  fx;
			const double dd110 =  fz *  fy * mfx;
			const double dd111 =  fz *  fy *  fx;

			const size_t z1_loc = static_cast<size_t>(z1 - z_slab_start);
			const size_t z1y0 = (z1_loc * ydim_s + static_cast<size_t>(y0)) * xdim_s;
			const size_t z1y1 = (z1_loc * ydim_s + static_cast<size_t>(y1)) * xdim_s;

			const size_t idx100 = z1y0 + static_cast<size_t>(x0);
			const size_t idx101 = z1y0 + static_cast<size_t>(x1);
			const size_t idx110 = z1y1 + static_cast<size_t>(x0);
			const size_t idx111 = z1y1 + static_cast<size_t>(x1);

			recon_atomic_add_complex(&d_data[idx100], dd100 * val.x, dd100 * val.y);
			recon_atomic_add_complex(&d_data[idx101], dd101 * val.x, dd101 * val.y);
			recon_atomic_add_complex(&d_data[idx110], dd110 * val.x, dd110 * val.y);
			recon_atomic_add_complex(&d_data[idx111], dd111 * val.x, dd111 * val.y);

			if (dd100 * weight_val != 0.0) recon_atomic_add_double(&d_weight[idx100], dd100 * weight_val);
			if (dd101 * weight_val != 0.0) recon_atomic_add_double(&d_weight[idx101], dd101 * weight_val);
			if (dd110 * weight_val != 0.0) recon_atomic_add_double(&d_weight[idx110], dd110 * weight_val);
			if (dd111 * weight_val != 0.0) recon_atomic_add_double(&d_weight[idx111], dd111 * weight_val);
		}
	}
	else
	{
		const size_t zr_loc = static_cast<size_t>(z0 - z_slab_start);
		const size_t idx = (zr_loc * ydim_s + static_cast<size_t>(y0)) * xdim_s + static_cast<size_t>(x0);
		recon_atomic_add_complex(&d_data[idx], val.x, val.y);
		recon_atomic_add_double(&d_weight[idx], weight_val);
	}
}

} // anonymous namespace

struct CudaBackproject2DContext
{
	CudaBp2DConfig cfg;
	int sh;
	int batch_cap;
	int num_optics;
	size_t vol_elems;
	size_t slice_elems;
	int slab_z;
	int num_slabs;
	int cur_slab_start;
	int cur_slab_end;
	bool need_zero_slab;

	GpuReconSemGuard sem_guard;
	bool has_prev_dev;
	int prev_dev;

	cudaStream_t stream;
	bool has_stream;
	cudaEvent_t h2d_done[2];
	bool has_event[2];

	cufftHandle plan_2d;
	bool has_plan;
	void *d_work;

	cufftDoubleComplex *d_data;
	double *d_weight;
	double *d_real;
	cufftDoubleComplex *d_fft;
	CudaBp2DParticleParams *d_params;

	double *h_real[2];
	CudaBp2DParticleParams *h_params[2];

	// Optics LUT device arrays
	std::vector<double *> d_gamma_vec;
	std::vector<cufftDoubleComplex *> d_phase_vec;
	std::vector<double *> d_mtf_vec;
	double **d_gamma_ptrs;
	cufftDoubleComplex **d_phase_ptrs;
	double **d_mtf_ptrs;
	double *d_avg_mtf;
	int *d_og_has_mag;
	double *d_og_mag;

	CudaBackproject2DContext()
		: sh(0), batch_cap(0), num_optics(0), vol_elems(0), slice_elems(0),
		  slab_z(0), num_slabs(1), cur_slab_start(0), cur_slab_end(0), need_zero_slab(false),
		  has_prev_dev(false), prev_dev(0),
		  stream(NULL), has_stream(false),
		  plan_2d(0), has_plan(false), d_work(NULL),
		  d_data(NULL), d_weight(NULL), d_real(NULL), d_fft(NULL), d_params(NULL),
		  d_gamma_ptrs(NULL), d_phase_ptrs(NULL), d_mtf_ptrs(NULL),
		  d_avg_mtf(NULL), d_og_has_mag(NULL), d_og_mag(NULL)
	{
		h2d_done[0] = h2d_done[1] = NULL;
		has_event[0] = has_event[1] = false;
		h_real[0] = h_real[1] = NULL;
		h_params[0] = h_params[1] = NULL;
	}
};

void cudaBackproject2DDestroy(CudaBackproject2DContext *ctx)
{
	if (!ctx)
		return;
	// Ensure target device is active while freeing
	cudaSetDevice(ctx->cfg.gpu_dev_id);

	if (ctx->has_stream)
	{
		cudaStreamSynchronize(ctx->stream);
	}
	for (int s = 0; s < 2; s++)
	{
		if (ctx->has_event[s]) { cudaEventDestroy(ctx->h2d_done[s]); ctx->has_event[s] = false; }
		if (ctx->h_real[s]) { cudaFreeHost(ctx->h_real[s]); ctx->h_real[s] = NULL; }
		if (ctx->h_params[s]) { cudaFreeHost(ctx->h_params[s]); ctx->h_params[s] = NULL; }
	}
	if (ctx->has_plan) { cufftDestroy(ctx->plan_2d); ctx->has_plan = false; }
	if (ctx->d_work) { cudaFree(ctx->d_work); ctx->d_work = NULL; }
	if (ctx->d_params) { cudaFree(ctx->d_params); ctx->d_params = NULL; }
	if (ctx->d_fft) { cudaFree(ctx->d_fft); ctx->d_fft = NULL; }
	if (ctx->d_real) { cudaFree(ctx->d_real); ctx->d_real = NULL; }
	if (ctx->d_weight) { cudaFree(ctx->d_weight); ctx->d_weight = NULL; }
	if (ctx->d_data) { cudaFree(ctx->d_data); ctx->d_data = NULL; }

	for (double *p : ctx->d_gamma_vec) if (p) cudaFree(p);
	for (cufftDoubleComplex *p : ctx->d_phase_vec) if (p) cudaFree(p);
	for (double *p : ctx->d_mtf_vec) if (p) cudaFree(p);
	if (ctx->d_gamma_ptrs) cudaFree(ctx->d_gamma_ptrs);
	if (ctx->d_phase_ptrs) cudaFree(ctx->d_phase_ptrs);
	if (ctx->d_mtf_ptrs) cudaFree(ctx->d_mtf_ptrs);
	if (ctx->d_avg_mtf) cudaFree(ctx->d_avg_mtf);
	if (ctx->d_og_has_mag) cudaFree(ctx->d_og_has_mag);
	if (ctx->d_og_mag) cudaFree(ctx->d_og_mag);

	if (ctx->has_stream) { cudaStreamDestroy(ctx->stream); ctx->has_stream = false; }

	cudaGetLastError();
	if (ctx->has_prev_dev && ctx->prev_dev != ctx->cfg.gpu_dev_id)
	{
		if (cudaSetDevice(ctx->prev_dev) != cudaSuccess)
			cudaGetLastError();
	}

	delete ctx; // releases sem_guard
}

CudaBackproject2DContext *cudaBackproject2DCreate(
	const CudaBp2DConfig &cfg,
	const CudaBp2DOpticsHost *optics,
	int num_optics,
	int &out_batch_cap,
	std::string &fail_reason)
{
	out_batch_cap = 0;
	fail_reason.clear();

	if (isGpuReconstructDisabled())
	{
		fail_reason = "RELION_NO_GPU_RECONSTRUCT is set";
		return NULL;
	}
	if (cfg.box_size <= 0 || (cfg.box_size & 1) != 0 || cfg.vol_xdim <= 0 || cfg.vol_ydim <= 0 || cfg.vol_zdim <= 0)
	{
		fail_reason = "invalid box or volume dimensions";
		return NULL;
	}

	CudaBackproject2DContext *ctx = new CudaBackproject2DContext();
	ctx->cfg = cfg;
	ctx->sh = cfg.box_size / 2 + 1;
	ctx->num_optics = std::max(0, num_optics);
	ctx->slice_elems = static_cast<size_t>(cfg.vol_ydim) * static_cast<size_t>(cfg.vol_xdim);
	ctx->vol_elems = static_cast<size_t>(cfg.vol_zdim) * ctx->slice_elems;

	// Dynamic batch size (~32 MiB real buffer per batch): B=64 for <=256, 32 for 352, 16 for 512, 4 for 1024
	const size_t box_pix = static_cast<size_t>(cfg.box_size) * static_cast<size_t>(cfg.box_size);
	int batch_cap = static_cast<int>(4194304ULL / std::max<size_t>(1, box_pix));
	batch_cap = std::max(4, std::min(64, batch_cap));
	ctx->batch_cap = batch_cap;

	if (!ctx->sem_guard.lock(cfg.gpu_dev_id))
	{
		fail_reason = "failed to acquire per-GPU semaphore";
		delete ctx;
		return NULL;
	}

	ctx->has_prev_dev = (cudaGetDevice(&ctx->prev_dev) == cudaSuccess);
	if (!ctx->has_prev_dev)
		cudaGetLastError();
	if (cudaSetDevice(cfg.gpu_dev_id) != cudaSuccess)
	{
		fail_reason = "cudaSetDevice failed";
		cudaGetLastError();
		delete ctx;
		return NULL;
	}

	if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess)
	{
		fail_reason = "cudaStreamCreateWithFlags failed";
		cudaBackproject2DDestroy(ctx);
		return NULL;
	}
	ctx->has_stream = true;

	for (int s = 0; s < 2; s++)
	{
		if (cudaEventCreateWithFlags(&ctx->h2d_done[s], cudaEventDisableTiming) != cudaSuccess)
		{
			fail_reason = "cudaEventCreateWithFlags failed";
			cudaBackproject2DDestroy(ctx);
			return NULL;
		}
		ctx->has_event[s] = true;
	}

	// Build 2D batched D2Z cuFFT plan with manual work area so we budget VRAM accurately
	long long int n2d_dims[2] = {cfg.box_size, cfg.box_size};
	long long int r_embed[2] = {cfg.box_size, cfg.box_size};
	long long int c_embed[2] = {cfg.box_size, ctx->sh};
	const long long int rdist = static_cast<long long int>(box_pix);
	const long long int cdist = static_cast<long long int>(cfg.box_size) * static_cast<long long int>(ctx->sh);
	size_t ws_2d = 0;

	if (cufftCreate(&ctx->plan_2d) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftCreate failed";
		cudaBackproject2DDestroy(ctx);
		return NULL;
	}
	ctx->has_plan = true;
	if (cufftSetAutoAllocation(ctx->plan_2d, 0) != CUFFT_SUCCESS ||
		cufftMakePlanMany64(ctx->plan_2d, 2, n2d_dims, r_embed, 1, rdist, c_embed, 1, cdist, CUFFT_D2Z, batch_cap, &ws_2d) != CUFFT_SUCCESS ||
		cufftSetStream(ctx->plan_2d, ctx->stream) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftMakePlanMany64 (2D D2Z) failed";
		cudaBackproject2DDestroy(ctx);
		return NULL;
	}

	// Compute exact VRAM requirement including optics LUTs
	const size_t data_bytes = ctx->vol_elems * sizeof(cufftDoubleComplex);
	const size_t weight_bytes = ctx->vol_elems * sizeof(double);
	const size_t batch_real_bytes = static_cast<size_t>(batch_cap) * box_pix * sizeof(double);
	const size_t batch_fft_bytes = static_cast<size_t>(batch_cap) * static_cast<size_t>(cdist) * sizeof(cufftDoubleComplex);
	const size_t batch_param_bytes = static_cast<size_t>(batch_cap) * sizeof(CudaBp2DParticleParams);

	const size_t lut_elems = static_cast<size_t>(cfg.box_size) * static_cast<size_t>(ctx->sh);
	size_t lut_bytes = 0;
	bool any_gamma = false, any_phase = false, any_mtf = false;
	if (cfg.do_ctf && !cfg.do_ignore_optics && optics != NULL && ctx->num_optics > 0)
	{
		for (int og = 0; og < ctx->num_optics; og++)
		{
			if (optics[og].gamma_offset) { any_gamma = true; lut_bytes += lut_elems * sizeof(double); }
			if (optics[og].phase_corr)   { any_phase = true; lut_bytes += lut_elems * sizeof(cufftDoubleComplex); }
			if (optics[og].mtf_img)      { any_mtf = true;   lut_bytes += lut_elems * sizeof(double); }
		}
		if (any_mtf && cfg.avg_mtf)
			lut_bytes += lut_elems * sizeof(double);
		lut_bytes += static_cast<size_t>(ctx->num_optics) * (sizeof(int) + 4 * sizeof(double) + 3 * sizeof(void *));
	}

	const size_t fixed_overhead = batch_real_bytes + batch_fft_bytes + batch_param_bytes + ws_2d + lut_bytes;
	const size_t total_req = data_bytes + weight_bytes + fixed_overhead;
	const size_t base_margin = 512ULL << 20;

	size_t mem_free = 0, mem_tot = 0;
	if (cudaMemGetInfo(&mem_free, &mem_tot) != cudaSuccess)
	{
		fail_reason = "cudaMemGetInfo failed";
		cudaBackproject2DDestroy(ctx);
		return NULL;
	}

	auto computeAvailVram = [&](size_t mf) -> size_t {
		if (mf <= base_margin) return 0;
		const size_t after_base = mf - base_margin;
		if (after_base <= cfg.min_free_bytes) return 0;
		return after_base - cfg.min_free_bytes;
	};

	size_t avail_vram = computeAvailVram(mem_free);
	if (avail_vram <= total_req)
	{
		// Reclaim any cached symmetry slabs / pinned bounce buffers on VRAM pressure before slabbing or failing
		releaseAuxGpuCachesForDevice(cfg.gpu_dev_id);
		if (cudaMemGetInfo(&mem_free, &mem_tot) == cudaSuccess)
			avail_vram = computeAvailVram(mem_free);
	}

	const int bp_slab_mode = cudaReconBpSlabMode();
	const size_t slice_bytes = ctx->slice_elems * (sizeof(cufftDoubleComplex) + sizeof(double));
	int slab_z = cfg.vol_zdim;
	int num_slabs = 1;

	if (cfg.force_num_slabs >= 2)
	{
		const int req_n = std::min(cfg.force_num_slabs, cfg.vol_zdim);
		slab_z = std::max(1, (cfg.vol_zdim + req_n - 1) / req_n);
		num_slabs = (cfg.vol_zdim + slab_z - 1) / slab_z;
		const size_t slab_req = static_cast<size_t>(slab_z) * slice_bytes + fixed_overhead;
		if (avail_vram <= slab_req)
		{
			fail_reason = "insufficient GPU VRAM for forced " + std::to_string(num_slabs) + "-slab backprojection";
			cudaBackproject2DDestroy(ctx);
			return NULL;
		}
	}
	else if (avail_vram > total_req)
	{
		// Fits in 1 pass: keep fast single-pass path completely unchanged
		slab_z = cfg.vol_zdim;
		num_slabs = 1;
	}
	else if (bp_slab_mode >= 1 && avail_vram > fixed_overhead && slice_bytes > 0)
	{
		const size_t max_slab_z_sz = (avail_vram - fixed_overhead) / slice_bytes;
		const int max_slab_z = static_cast<int>(std::min<size_t>(max_slab_z_sz, static_cast<size_t>(cfg.vol_zdim)));
		if (max_slab_z < 32)
		{
			fail_reason = "insufficient GPU VRAM for Z-slab backprojection (slab_z=" + std::to_string(max_slab_z)
			            + " < 32, " + std::to_string(mem_free >> 20) + " MiB free)";
			cudaBackproject2DDestroy(ctx);
			return NULL;
		}
		num_slabs = (cfg.vol_zdim + max_slab_z - 1) / max_slab_z;
		if (num_slabs > 8)
		{
			fail_reason = "insufficient GPU VRAM for Z-slab backprojection (num_slabs=" + std::to_string(num_slabs)
			            + " > 8, " + std::to_string(mem_free >> 20) + " MiB free)";
			cudaBackproject2DDestroy(ctx);
			return NULL;
		}
		// Balance slab heights evenly across num_slabs (guaranteed <= max_slab_z)
		slab_z = (cfg.vol_zdim + num_slabs - 1) / num_slabs;
		num_slabs = (cfg.vol_zdim + slab_z - 1) / slab_z;
	}
	else
	{
		fail_reason = "insufficient GPU VRAM (~" + std::to_string((total_req >> 20) + (base_margin >> 20) + (cfg.min_free_bytes >> 20))
		            + " MiB required, " + std::to_string(mem_free >> 20) + " MiB free)";
		cudaBackproject2DDestroy(ctx);
		return NULL;
	}

	ctx->slab_z = slab_z;
	ctx->num_slabs = num_slabs;
	ctx->cur_slab_start = 0;
	ctx->cur_slab_end = std::min(slab_z, cfg.vol_zdim);
	ctx->need_zero_slab = false;

	const size_t alloc_elems = static_cast<size_t>(slab_z) * ctx->slice_elems;
	const size_t alloc_data_bytes = alloc_elems * sizeof(cufftDoubleComplex);
	const size_t alloc_weight_bytes = alloc_elems * sizeof(double);

	// Allocate device buffers
	if (cudaMalloc(&ctx->d_data, alloc_data_bytes) != cudaSuccess ||
		cudaMalloc(&ctx->d_weight, alloc_weight_bytes) != cudaSuccess ||
		cudaMalloc(&ctx->d_real, batch_real_bytes) != cudaSuccess ||
		cudaMalloc(&ctx->d_fft, batch_fft_bytes) != cudaSuccess ||
		cudaMalloc(&ctx->d_params, batch_param_bytes) != cudaSuccess)
	{
		fail_reason = "cudaMalloc failed";
		cudaBackproject2DDestroy(ctx);
		return NULL;
	}
	if (ws_2d > 0)
	{
		if (cudaMalloc(&ctx->d_work, ws_2d) != cudaSuccess ||
			cufftSetWorkArea(ctx->plan_2d, ctx->d_work) != CUFFT_SUCCESS)
		{
			fail_reason = "cuFFT 2D work area allocation failed";
			cudaBackproject2DDestroy(ctx);
			return NULL;
		}
	}

	if (cudaMemsetAsync(ctx->d_data, 0, alloc_data_bytes, ctx->stream) != cudaSuccess ||
		cudaMemsetAsync(ctx->d_weight, 0, alloc_weight_bytes, ctx->stream) != cudaSuccess ||
		cudaMemsetAsync(ctx->d_real, 0, batch_real_bytes, ctx->stream) != cudaSuccess)
	{
		fail_reason = "cudaMemsetAsync failed";
		cudaBackproject2DDestroy(ctx);
		return NULL;
	}

	// Allocate double-buffered pinned host staging buffers
	for (int s = 0; s < 2; s++)
	{
		if (cudaHostAlloc(&ctx->h_real[s], batch_real_bytes, cudaHostAllocDefault) != cudaSuccess ||
			cudaHostAlloc(&ctx->h_params[s], batch_param_bytes, cudaHostAllocDefault) != cudaSuccess)
		{
			fail_reason = "cudaHostAlloc failed";
			cudaBackproject2DDestroy(ctx);
			return NULL;
		}
	}

	// Upload compact optics-group LUTs if needed
	if (cfg.do_ctf && !cfg.do_ignore_optics && optics != NULL && ctx->num_optics > 0)
	{
		std::vector<int> h_has_mag(ctx->num_optics, 0);
		std::vector<double> h_mag(static_cast<size_t>(ctx->num_optics) * 4, 0.0);
		for (int og = 0; og < ctx->num_optics; og++)
		{
			h_has_mag[og] = optics[og].has_mag;
			h_mag[og * 4 + 0] = optics[og].m00;
			h_mag[og * 4 + 1] = optics[og].m01;
			h_mag[og * 4 + 2] = optics[og].m10;
			h_mag[og * 4 + 3] = optics[og].m11;
		}
		if (cudaMalloc(&ctx->d_og_has_mag, ctx->num_optics * sizeof(int)) != cudaSuccess ||
			cudaMalloc(&ctx->d_og_mag, h_mag.size() * sizeof(double)) != cudaSuccess ||
			cudaMemcpyAsync(ctx->d_og_has_mag, h_has_mag.data(), ctx->num_optics * sizeof(int), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
			cudaMemcpyAsync(ctx->d_og_mag, h_mag.data(), h_mag.size() * sizeof(double), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		{
			fail_reason = "optics mag matrix upload failed";
			cudaBackproject2DDestroy(ctx);
			return NULL;
		}

		auto uploadRealLut = [&](const RFLOAT *src, double **dst_ptr) -> bool {
			if (cudaMalloc(dst_ptr, lut_elems * sizeof(double)) != cudaSuccess)
				return false;
			if (sizeof(RFLOAT) == sizeof(double))
			{
				return cudaMemcpy(*dst_ptr, src, lut_elems * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess;
			}
			std::vector<double> tmp(lut_elems);
			for (size_t k = 0; k < lut_elems; k++)
				tmp[k] = static_cast<double>(src[k]);
			return cudaMemcpy(*dst_ptr, tmp.data(), lut_elems * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess;
		};

		if (any_gamma)
		{
			ctx->d_gamma_vec.assign(ctx->num_optics, NULL);
			for (int og = 0; og < ctx->num_optics; og++)
			{
				if (optics[og].gamma_offset && !uploadRealLut(optics[og].gamma_offset, &ctx->d_gamma_vec[og]))
				{
					fail_reason = "gammaOffset LUT upload failed";
					cudaBackproject2DDestroy(ctx);
					return NULL;
				}
			}
			if (cudaMalloc(&ctx->d_gamma_ptrs, ctx->num_optics * sizeof(double *)) != cudaSuccess ||
				cudaMemcpy(ctx->d_gamma_ptrs, ctx->d_gamma_vec.data(), ctx->num_optics * sizeof(double *), cudaMemcpyHostToDevice) != cudaSuccess)
			{
				fail_reason = "gammaOffset pointer table upload failed";
				cudaBackproject2DDestroy(ctx);
				return NULL;
			}
		}

		if (any_phase)
		{
			ctx->d_phase_vec.assign(ctx->num_optics, NULL);
			std::vector<cufftDoubleComplex> tmp_conj(lut_elems);
			for (int og = 0; og < ctx->num_optics; og++)
			{
				if (optics[og].phase_corr)
				{
					// Pre-conjugate on upload to match obsModel.demodulatePhase: val *= corr.conj()
					for (size_t k = 0; k < lut_elems; k++)
					{
						tmp_conj[k].x = static_cast<double>(optics[og].phase_corr[k].real);
						tmp_conj[k].y = -static_cast<double>(optics[og].phase_corr[k].imag);
					}
					if (cudaMalloc(&ctx->d_phase_vec[og], lut_elems * sizeof(cufftDoubleComplex)) != cudaSuccess ||
						cudaMemcpy(ctx->d_phase_vec[og], tmp_conj.data(), lut_elems * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice) != cudaSuccess)
					{
						fail_reason = "phaseCorr LUT upload failed";
						cudaBackproject2DDestroy(ctx);
						return NULL;
					}
				}
			}
			if (cudaMalloc(&ctx->d_phase_ptrs, ctx->num_optics * sizeof(cufftDoubleComplex *)) != cudaSuccess ||
				cudaMemcpy(ctx->d_phase_ptrs, ctx->d_phase_vec.data(), ctx->num_optics * sizeof(cufftDoubleComplex *), cudaMemcpyHostToDevice) != cudaSuccess)
			{
				fail_reason = "phaseCorr pointer table upload failed";
				cudaBackproject2DDestroy(ctx);
				return NULL;
			}
		}

		if (any_mtf && cfg.avg_mtf)
		{
			if (!uploadRealLut(cfg.avg_mtf, &ctx->d_avg_mtf))
			{
				fail_reason = "avgMtf LUT upload failed";
				cudaBackproject2DDestroy(ctx);
				return NULL;
			}
			ctx->d_mtf_vec.assign(ctx->num_optics, NULL);
			for (int og = 0; og < ctx->num_optics; og++)
			{
				if (optics[og].mtf_img && !uploadRealLut(optics[og].mtf_img, &ctx->d_mtf_vec[og]))
				{
					fail_reason = "mtf LUT upload failed";
					cudaBackproject2DDestroy(ctx);
					return NULL;
				}
			}
			if (cudaMalloc(&ctx->d_mtf_ptrs, ctx->num_optics * sizeof(double *)) != cudaSuccess ||
				cudaMemcpy(ctx->d_mtf_ptrs, ctx->d_mtf_vec.data(), ctx->num_optics * sizeof(double *), cudaMemcpyHostToDevice) != cudaSuccess)
			{
				fail_reason = "mtf pointer table upload failed";
				cudaBackproject2DDestroy(ctx);
				return NULL;
			}
		}

		// Ensure all default-stream LUT uploads AND ctx->stream async mag-matrix copies finish
		// before stack-local host vectors are destroyed and before non-blocking ctx->stream launches kernels.
		if (cudaStreamSynchronize(0) != cudaSuccess || cudaStreamSynchronize(ctx->stream) != cudaSuccess)
		{
			fail_reason = "optics LUT stream synchronization failed";
			cudaBackproject2DDestroy(ctx);
			return NULL;
		}
	}

	out_batch_cap = batch_cap;
	return ctx;
}

int cudaBackproject2DGetNumSlabs(const CudaBackproject2DContext *ctx)
{
	return ctx ? ctx->num_slabs : 0;
}

void cudaBackproject2DGetSlabRange(
	const CudaBackproject2DContext *ctx,
	int slab_idx,
	int &z_start,
	int &z_end)
{
	if (!ctx || slab_idx < 0 || slab_idx >= ctx->num_slabs)
	{
		z_start = 0;
		z_end = 0;
		return;
	}
	z_start = slab_idx * ctx->slab_z;
	z_end = std::min(z_start + ctx->slab_z, ctx->cfg.vol_zdim);
}

bool cudaBackproject2DBeginSlab(
	CudaBackproject2DContext *ctx,
	int slab_idx)
{
	if (!ctx || slab_idx < 0 || slab_idx >= ctx->num_slabs)
		return false;

	int z_start = 0, z_end = 0;
	cudaBackproject2DGetSlabRange(ctx, slab_idx, z_start, z_end);
	ctx->cur_slab_start = z_start;
	ctx->cur_slab_end = z_end;

	if (ctx->need_zero_slab)
	{
		const size_t cur_elems = static_cast<size_t>(z_end - z_start) * ctx->slice_elems;
		if (cudaMemsetAsync(ctx->d_data, 0, cur_elems * sizeof(cufftDoubleComplex), ctx->stream) != cudaSuccess ||
		    cudaMemsetAsync(ctx->d_weight, 0, cur_elems * sizeof(double), ctx->stream) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}
		ctx->need_zero_slab = false;
	}
	return true;
}

double *cudaBackproject2DAcquireSlot(
	CudaBackproject2DContext *ctx,
	int slot,
	CudaBp2DParticleParams **out_params)
{
	if (!ctx || slot < 0 || slot > 1)
		return NULL;
	if (cudaEventSynchronize(ctx->h2d_done[slot]) != cudaSuccess)
	{
		cudaGetLastError();
		return NULL;
	}
	if (out_params)
		*out_params = ctx->h_params[slot];
	return ctx->h_real[slot];
}

bool cudaBackproject2DSubmitSlot(
	CudaBackproject2DContext *ctx,
	int slot,
	int n_particles)
{
	if (!ctx || slot < 0 || slot > 1 || n_particles <= 0 || n_particles > ctx->batch_cap)
		return false;

	const size_t box_pix = static_cast<size_t>(ctx->cfg.box_size) * static_cast<size_t>(ctx->cfg.box_size);
	const size_t real_bytes = static_cast<size_t>(n_particles) * box_pix * sizeof(double);
	const size_t param_bytes = static_cast<size_t>(n_particles) * sizeof(CudaBp2DParticleParams);

	if (cudaMemcpyAsync(ctx->d_real, ctx->h_real[slot], real_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
		cudaMemcpyAsync(ctx->d_params, ctx->h_params[slot], param_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
		cudaEventRecord(ctx->h2d_done[slot], ctx->stream) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}

	if (cufftExecD2Z(ctx->plan_2d, ctx->d_real, ctx->d_fft) != CUFFT_SUCCESS)
	{
		cudaGetLastError();
		return false;
	}

	const int n2d = ctx->cfg.box_size * ctx->sh;
	const int threads = 256;
	dim3 grid(static_cast<unsigned int>((n2d + threads - 1) / threads), static_cast<unsigned int>(n_particles));

	if (ctx->num_slabs == 1)
	{
		k_prepAndBackproject2Dto3D_FP64<<<grid, threads, 0, ctx->stream>>>(
			ctx->d_fft,
			ctx->d_params,
			ctx->d_data,
			ctx->d_weight,
			ctx->d_gamma_ptrs,
			ctx->d_phase_ptrs,
			ctx->d_mtf_ptrs,
			ctx->d_avg_mtf,
			ctx->d_og_has_mag,
			ctx->d_og_mag,
			ctx->num_optics,
			n_particles,
			ctx->cfg.box_size,
			ctx->sh,
			ctx->cfg.vol_xdim,
			ctx->cfg.vol_ydim,
			ctx->cfg.vol_zdim,
			ctx->cfg.vol_start_y,
			ctx->cfg.vol_start_z,
			ctx->cfg.max_r2,
			ctx->cfg.min_r2_nn,
			ctx->cfg.is_trilinear,
			ctx->cfg.do_ctf,
			ctx->cfg.do_ignore_optics,
			ctx->cfg.ctf_phase_flipped,
			ctx->cfg.only_flip_phases,
			ctx->cfg.intact_ctf_first_peak,
			ctx->cfg.do_fom_weighting);
	}
	else
	{
		k_prepAndBackproject2Dto3D_FP64_Slab<<<grid, threads, 0, ctx->stream>>>(
			ctx->d_fft,
			ctx->d_params,
			ctx->d_data,
			ctx->d_weight,
			ctx->d_gamma_ptrs,
			ctx->d_phase_ptrs,
			ctx->d_mtf_ptrs,
			ctx->d_avg_mtf,
			ctx->d_og_has_mag,
			ctx->d_og_mag,
			ctx->num_optics,
			n_particles,
			ctx->cfg.box_size,
			ctx->sh,
			ctx->cfg.vol_xdim,
			ctx->cfg.vol_ydim,
			ctx->cfg.vol_zdim,
			ctx->cfg.vol_start_y,
			ctx->cfg.vol_start_z,
			ctx->cfg.max_r2,
			ctx->cfg.min_r2_nn,
			ctx->cfg.is_trilinear,
			ctx->cfg.do_ctf,
			ctx->cfg.do_ignore_optics,
			ctx->cfg.ctf_phase_flipped,
			ctx->cfg.only_flip_phases,
			ctx->cfg.intact_ctf_first_peak,
			ctx->cfg.do_fom_weighting,
			ctx->cur_slab_start,
			ctx->cur_slab_end);
	}

	if (cudaGetLastError() != cudaSuccess)
		return false;
	return true;
}

bool cudaBackproject2DFinishSlabAndCopy(
	CudaBackproject2DContext *ctx,
	int slab_idx,
	Complex *h_data,
	RFLOAT *h_weight,
	size_t vol_elems)
{
	if (!ctx || !h_data || !h_weight || vol_elems != ctx->vol_elems ||
	    slab_idx < 0 || slab_idx >= ctx->num_slabs)
		return false;

	int z_start = 0, z_end = 0;
	cudaBackproject2DGetSlabRange(ctx, slab_idx, z_start, z_end);
	const size_t elem_off = static_cast<size_t>(z_start) * ctx->slice_elems;
	const size_t cur_elems = static_cast<size_t>(z_end - z_start) * ctx->slice_elems;
	const size_t data_bytes = cur_elems * sizeof(cufftDoubleComplex);
	const size_t weight_bytes = cur_elems * sizeof(double);

	if (sizeof(Complex) == sizeof(cufftDoubleComplex) && sizeof(RFLOAT) == sizeof(double))
	{
		if (!copyHostDevicePinnedAsync(ctx->cfg.gpu_dev_id, reinterpret_cast<void *>(h_data + elem_off),
		                               ctx->d_data, data_bytes, cudaMemcpyDeviceToHost, ctx->stream) ||
		    !copyHostDevicePinnedAsync(ctx->cfg.gpu_dev_id, reinterpret_cast<void *>(h_weight + elem_off),
		                               ctx->d_weight, weight_bytes, cudaMemcpyDeviceToHost, ctx->stream))
		{
			cudaGetLastError();
			return false;
		}
	}
	else
	{
		std::vector<cufftDoubleComplex> tmp_d(cur_elems);
		std::vector<double> tmp_w(cur_elems);
		if (!copyHostDevicePinnedAsync(ctx->cfg.gpu_dev_id, tmp_d.data(),
		                               ctx->d_data, data_bytes, cudaMemcpyDeviceToHost, ctx->stream) ||
		    !copyHostDevicePinnedAsync(ctx->cfg.gpu_dev_id, tmp_w.data(),
		                               ctx->d_weight, weight_bytes, cudaMemcpyDeviceToHost, ctx->stream))
		{
			cudaGetLastError();
			return false;
		}
		for (size_t k = 0; k < cur_elems; k++)
		{
			h_data[elem_off + k].real = static_cast<RFLOAT>(tmp_d[k].x);
			h_data[elem_off + k].imag = static_cast<RFLOAT>(tmp_d[k].y);
			h_weight[elem_off + k] = static_cast<RFLOAT>(tmp_w[k]);
		}
	}

	ctx->need_zero_slab = true;
	return true;
}

bool cudaBackproject2DFinishAndCopy(
	CudaBackproject2DContext *ctx,
	Complex *h_data,
	RFLOAT *h_weight,
	size_t vol_elems)
{
	if (!ctx || ctx->num_slabs != 1)
		return false;
	return cudaBackproject2DFinishSlabAndCopy(ctx, 0, h_data, h_weight, vol_elems);
}

// -------------------- Exact FP64 GPU Gradient Reconstruction (3D) --------------------

namespace
{

struct GradPlanEntry
{
	int dev_id = -1;
	int padoridim = 0;
	cufftHandle plan_d2z = 0;
	cufftHandle plan_z2d = 0;
	size_t ws_d2z = 0;
	size_t ws_z2d = 0;
	uint64_t lru_stamp = 0;
};

struct GradPlanCache
{
	std::mutex mtx;
	std::unordered_map<int, std::vector<GradPlanEntry>> by_dev;
	uint64_t clock = 0;
};

static GradPlanCache &getGradPlanCache()
{
	// Heap-allocated to avoid cufftDestroy during static teardown after CUDA driver shutdown
	static GradPlanCache *cache = new GradPlanCache();
	return *cache;
}

static bool acquireCachedGradPlans(
	int dev_id,
	int padoridim,
	cufftHandle &out_d2z,
	cufftHandle &out_z2d,
	size_t &out_ws_d2z,
	size_t &out_ws_z2d)
{
	GradPlanCache &cache = getGradPlanCache();
	GradPlanEntry evicted;
	bool has_evicted = false;

	{
		std::lock_guard<std::mutex> lk(cache.mtx);
		std::vector<GradPlanEntry> &entries = cache.by_dev[dev_id];

		for (size_t i = 0; i < entries.size(); i++)
		{
			if (entries[i].padoridim == padoridim)
			{
				entries[i].lru_stamp = ++cache.clock;
				out_d2z = entries[i].plan_d2z;
				out_z2d = entries[i].plan_z2d;
				out_ws_d2z = entries[i].ws_d2z;
				out_ws_z2d = entries[i].ws_z2d;
				return true;
			}
		}

		const int out_x = padoridim / 2 + 1;
		const int real_pitch = 2 * out_x;
		long long int n[3] = {padoridim, padoridim, padoridim};
		long long int r_embed[3] = {padoridim, padoridim, real_pitch};
		long long int c_embed[3] = {padoridim, padoridim, out_x};
		const long long int rdist = static_cast<long long int>(padoridim) * static_cast<long long int>(padoridim) * static_cast<long long int>(real_pitch);
		const long long int cdist = static_cast<long long int>(padoridim) * static_cast<long long int>(padoridim) * static_cast<long long int>(out_x);

		GradPlanEntry entry;
		entry.dev_id = dev_id;
		entry.padoridim = padoridim;

		if (cufftCreate(&entry.plan_d2z) != CUFFT_SUCCESS)
			return false;
		if (cufftSetAutoAllocation(entry.plan_d2z, 0) != CUFFT_SUCCESS ||
			cufftMakePlanMany64(entry.plan_d2z, 3, n, r_embed, 1, rdist, c_embed, 1, cdist, CUFFT_D2Z, 1, &entry.ws_d2z) != CUFFT_SUCCESS)
		{
			cufftDestroy(entry.plan_d2z);
			return false;
		}

		if (cufftCreate(&entry.plan_z2d) != CUFFT_SUCCESS)
		{
			cufftDestroy(entry.plan_d2z);
			return false;
		}
		if (cufftSetAutoAllocation(entry.plan_z2d, 0) != CUFFT_SUCCESS ||
			cufftMakePlanMany64(entry.plan_z2d, 3, n, c_embed, 1, cdist, r_embed, 1, rdist, CUFFT_Z2D, 1, &entry.ws_z2d) != CUFFT_SUCCESS)
		{
			cufftDestroy(entry.plan_z2d);
			cufftDestroy(entry.plan_d2z);
			return false;
		}

		// Keep per-device cache bounded (<= 4 lightweight plan pairs per dev_id, never holding d_work).
		// Each dev_id is serialized by CudaDeviceSemGuard so eviction only affects this device.
		if (entries.size() >= 4)
		{
			size_t victim = 0;
			for (size_t i = 1; i < entries.size(); i++)
			{
				if (entries[i].lru_stamp < entries[victim].lru_stamp)
					victim = i;
			}
			evicted = entries[victim];
			entries.erase(entries.begin() + victim);
			has_evicted = true;
		}

		entry.lru_stamp = ++cache.clock;
		entries.push_back(entry);

		out_d2z = entry.plan_d2z;
		out_z2d = entry.plan_z2d;
		out_ws_d2z = entry.ws_d2z;
		out_ws_z2d = entry.ws_z2d;
	}

	if (has_evicted)
	{
		// Active device is already dev_id (under ScopedCudaDeviceGuard + CudaDeviceSemGuard)
		cudaDeviceSynchronize();
		cufftDestroy(evicted.plan_d2z);
		cufftDestroy(evicted.plan_z2d);
		cudaGetLastError();
	}

	return true;
}

// Centered real-space pad from (ori_size^3) into in-place cuFFT buffer (padoridim, padoridim, real_pitch).
// Exact match to Projector::computeFourierTransformMap XmippOrigin padding for both --pad 1 and --pad 2.
__global__ void k_padVolToPaddedReal3D(
	const double * __restrict__ d_vol,
	double * __restrict__ d_Mpad,
	int ori_size,
	int padoridim,
	int real_pitch)
{
	const int off = padoridim / 2 - ori_size / 2;
	const size_t total = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);
	const size_t plane = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int oz = static_cast<int>(idx / plane);
		const size_t rem = idx - static_cast<size_t>(oz) * plane;
		const int oy = static_cast<int>(rem / static_cast<size_t>(ori_size));
		const int ox = static_cast<int>(rem - static_cast<size_t>(oy) * static_cast<size_t>(ori_size));

		const int pz = oz + off;
		const int py = oy + off;
		const int px = ox + off;
		const size_t dst_idx = (static_cast<size_t>(pz) * static_cast<size_t>(padoridim) + static_cast<size_t>(py))
		                     * static_cast<size_t>(real_pitch) + static_cast<size_t>(px);
		d_Mpad[dst_idx] = d_vol[idx];
	}
}

// Fused CenterFFTbySign + scale (normfft / padoridim^3) + centered extract (r2 <= max_r2) into d_PPref.
// d_PPref must be zero-initialized before launch.
__global__ void k_gradExtractCentered3D(
	const cufftDoubleComplex * __restrict__ d_Faux,
	cufftDoubleComplex * __restrict__ d_PPref,
	int padoridim,
	int pad_size,
	int max_r2,
	double combined_scale)
{
	const int faux_x = padoridim / 2 + 1;
	const int ppref_x = pad_size / 2 + 1;
	const int pad_half = pad_size / 2;
	const size_t faux_xy = static_cast<size_t>(padoridim) * static_cast<size_t>(faux_x);
	const size_t ppref_xy = static_cast<size_t>(pad_size) * static_cast<size_t>(ppref_x);

	const int max_r = static_cast<int>(floor(sqrt(static_cast<double>(max_r2))));
	const int neg_lim = padoridim - faux_x;
	const int pos_lim = faux_x - 1;
	const int kp_min = -((max_r < neg_lim) ? max_r : neg_lim);
	const int kp_max =  ((max_r < pos_lim) ? max_r : pos_lim);
	const int ip_min = -((max_r < neg_lim) ? max_r : neg_lim);
	const int ip_max =  ((max_r < pos_lim) ? max_r : pos_lim);
	const int jp_max =  ((max_r < pos_lim) ? max_r : pos_lim);

	const int nk = kp_max - kp_min + 1;
	const int ni = ip_max - ip_min + 1;
	const int nj = jp_max + 1;
	if (nk <= 0 || ni <= 0 || nj <= 0)
		return;

	const size_t box_total = static_cast<size_t>(nk) * static_cast<size_t>(ni) * static_cast<size_t>(nj);
	const size_t plane_ij = static_cast<size_t>(ni) * static_cast<size_t>(nj);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t linear = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < box_total; linear += stride)
	{
		const int kk = static_cast<int>(linear / plane_ij);
		const size_t rem = linear - static_cast<size_t>(kk) * plane_ij;
		const int ii = static_cast<int>(rem / static_cast<size_t>(nj));
		const int jp = static_cast<int>(rem - static_cast<size_t>(ii) * static_cast<size_t>(nj));

		const int kp = kp_min + kk;
		const int ip = ip_min + ii;
		const long long r2 = static_cast<long long>(kp) * kp + static_cast<long long>(ip) * ip + static_cast<long long>(jp) * jp;
		if (r2 > static_cast<long long>(max_r2))
			continue;

		const int dz = kp + pad_half;
		const int dy = ip + pad_half;
		if (dz < 0 || dz >= pad_size || dy < 0 || dy >= pad_size || jp >= ppref_x)
			continue;

		const int idz = (kp < 0) ? (kp + padoridim) : kp;
		const int idy = (ip < 0) ? (ip + padoridim) : ip;
		const size_t src_idx = static_cast<size_t>(idz) * faux_xy + static_cast<size_t>(idy) * static_cast<size_t>(faux_x) + static_cast<size_t>(jp);

		cufftDoubleComplex val = d_Faux[src_idx];
		const double sign = (((jp + idy + idz) & 1) != 0) ? -1.0 : 1.0;
		const double mult = combined_scale * sign;
		val.x *= mult;
		val.y *= mult;

		const size_t dst_idx = static_cast<size_t>(dz) * ppref_xy + static_cast<size_t>(dy) * static_cast<size_t>(ppref_x) + static_cast<size_t>(jp);
		d_PPref[dst_idx] = val;
	}
}

// Exact FP64 prev_power histogram summing amplitude hypot(re, im) for r2 < max_r2 (strict <).
__global__ void k_gradPrevPower3D(
	const cufftDoubleComplex * __restrict__ d_PPref,
	double * __restrict__ d_prev_power,
	double * __restrict__ d_counter,
	int pad_size,
	int max_r2,
	double padding_factor,
	int spec_len,
	bool use_smem)
{
	extern __shared__ double smem_hist[];
	double *s_prev = smem_hist;
	double *s_cnt = smem_hist + spec_len;

	if (use_smem)
	{
		for (int s = threadIdx.x; s < spec_len; s += blockDim.x)
		{
			s_prev[s] = 0.0;
			s_cnt[s] = 0.0;
		}
		__syncthreads();
	}

	const int ppref_x = pad_size / 2 + 1;
	const int pad_half = pad_size / 2;
	const size_t ppref_xy = static_cast<size_t>(pad_size) * static_cast<size_t>(ppref_x);
	const size_t total = static_cast<size_t>(pad_size) * ppref_xy;
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int oz = static_cast<int>(idx / ppref_xy);
		const size_t rem = idx - static_cast<size_t>(oz) * ppref_xy;
		const int oy = static_cast<int>(rem / static_cast<size_t>(ppref_x));
		const int ox = static_cast<int>(rem - static_cast<size_t>(oy) * static_cast<size_t>(ppref_x));

		const int k = oz - pad_half;
		const int i = oy - pad_half;
		const int j = ox;
		const long long r2 = static_cast<long long>(k) * k + static_cast<long long>(i) * i + static_cast<long long>(j) * j;
		if (r2 < static_cast<long long>(max_r2))
		{
			const double sf = sqrt(static_cast<double>(r2)) / padding_factor;
			const int ires = (sf > 0.0) ? static_cast<int>(sf + 0.5) : 0;
			if (ires >= 0 && ires < spec_len)
			{
				const cufftDoubleComplex c = d_PPref[idx];
				const double amp = hypot(c.x, c.y);
				if (use_smem)
				{
					recon_atomic_add_double(&s_prev[ires], amp);
					recon_atomic_add_double(&s_cnt[ires], 1.0);
				}
				else
				{
					recon_atomic_add_double(&d_prev_power[ires], amp);
					recon_atomic_add_double(&d_counter[ires], 1.0);
				}
			}
		}
	}

	if (use_smem)
	{
		__syncthreads();
		for (int s = threadIdx.x; s < spec_len; s += blockDim.x)
		{
			if (s_prev[s] != 0.0)
				recon_atomic_add_double(&d_prev_power[s], s_prev[s]);
			if (s_cnt[s] != 0.0)
				recon_atomic_add_double(&d_counter[s], s_cnt[s]);
		}
	}
}

// Gradient update kernel for strict r2 < max_r2 (leaves r2 == max_r2 untouched).
__global__ void k_gradUpdate3D(
	cufftDoubleComplex * __restrict__ d_PPref,
	const cufftDoubleComplex * __restrict__ d_grad,
	const double * __restrict__ d_fsc_est,
	int fsc_est_len,
	int pad_size,
	int max_r2,
	double padding_factor,
	double grad_stepsize,
	double eff_tau2_fudge)
{
	const int ppref_x = pad_size / 2 + 1;
	const int pad_half = pad_size / 2;
	const size_t ppref_xy = static_cast<size_t>(pad_size) * static_cast<size_t>(ppref_x);
	const size_t total = static_cast<size_t>(pad_size) * ppref_xy;
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int oz = static_cast<int>(idx / ppref_xy);
		const size_t rem = idx - static_cast<size_t>(oz) * ppref_xy;
		const int oy = static_cast<int>(rem / static_cast<size_t>(ppref_x));
		const int ox = static_cast<int>(rem - static_cast<size_t>(oy) * static_cast<size_t>(ppref_x));

		const int k = oz - pad_half;
		const int i = oy - pad_half;
		const int j = ox;
		const long long r2 = static_cast<long long>(k) * k + static_cast<long long>(i) * i + static_cast<long long>(j) * j;
		if (r2 < static_cast<long long>(max_r2))
		{
			const double sf = sqrt(static_cast<double>(r2)) / padding_factor;
			const int ires = (sf > 0.0) ? static_cast<int>(sf + 0.5) : 0;
			const double fsc = (ires >= 0 && ires < fsc_est_len) ? d_fsc_est[ires] : 0.0;
			const double decay = (1.0 - fsc) / eff_tau2_fudge;
			const cufftDoubleComplex g = d_grad[idx];
			cufftDoubleComplex p = d_PPref[idx];
			const double fg_x = fsc * g.x - decay * p.x;
			const double fg_y = fsc * g.y - decay * p.y;
			p.x += grad_stepsize * fg_x;
			p.y += grad_stepsize * fg_y;
			d_PPref[idx] = p;
		}
	}
}

// Fused decenter (r2 <= max_r2) + windowFourierTransform upsize (out_x > in_x) + CenterFFTbySign.
// d_out must be zero-initialized before launch.
__global__ void k_decenterUpsizeAndCenterSign3D(
	const cufftDoubleComplex * __restrict__ d_PPref,
	cufftDoubleComplex * __restrict__ d_out,
	int pad_size,
	int in_x,
	int padoridim,
	int out_x,
	int max_r2)
{
	const int pad_half = pad_size / 2;
	const long long win_r2 = static_cast<long long>(in_x - 1) * static_cast<long long>(in_x - 1);
	const long long lim_r2 = (static_cast<long long>(max_r2) < win_r2) ? static_cast<long long>(max_r2) : win_r2;
	const size_t in_xy = static_cast<size_t>(pad_size) * static_cast<size_t>(in_x);
	const size_t total = static_cast<size_t>(pad_size) * in_xy;
	const size_t out_xy = static_cast<size_t>(padoridim) * static_cast<size_t>(out_x);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int k = static_cast<int>(idx / in_xy);
		const size_t rem = idx - static_cast<size_t>(k) * in_xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(in_x));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(in_x));

		const int kp = (k < in_x) ? k : (k - pad_size);
		const int ip = (i < in_x) ? i : (i - pad_size);
		const long long r2 = static_cast<long long>(kp) * kp + static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;
		if (r2 <= lim_r2)
		{
			const int sz = kp + pad_half;
			const int sy = ip + pad_half;
			const size_t src_idx = static_cast<size_t>(sz) * in_xy + static_cast<size_t>(sy) * static_cast<size_t>(in_x) + static_cast<size_t>(j);
			cufftDoubleComplex v = d_PPref[src_idx];

			const int ok = (kp < 0) ? (kp + padoridim) : kp;
			const int oi = (ip < 0) ? (ip + padoridim) : ip;
			if (((ok + oi + j) & 1) != 0)
			{
				v.x = -v.x;
				v.y = -v.y;
			}
			const size_t oidx = static_cast<size_t>(ok) * out_xy + static_cast<size_t>(oi) * static_cast<size_t>(out_x) + static_cast<size_t>(j);
			d_out[oidx] = v;
		}
	}
}

// Fused decenter (r2 <= max_r2) + windowFourierTransform downsize/equal (out_x <= in_x) + CenterFFTbySign.
__global__ void k_decenterDownsizeAndCenterSign3D(
	const cufftDoubleComplex * __restrict__ d_PPref,
	cufftDoubleComplex * __restrict__ d_out,
	int pad_size,
	int in_x,
	int padoridim,
	int out_x,
	int max_r2)
{
	const int pad_half = pad_size / 2;
	const int neg_lim = -(pad_size - in_x);
	const size_t in_xy = static_cast<size_t>(pad_size) * static_cast<size_t>(in_x);
	const size_t out_xy = static_cast<size_t>(padoridim) * static_cast<size_t>(out_x);
	const size_t total = static_cast<size_t>(padoridim) * out_xy;
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int k = static_cast<int>(idx / out_xy);
		const size_t rem = idx - static_cast<size_t>(k) * out_xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(out_x));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(out_x));

		const int kp = (k < out_x) ? k : (k - padoridim);
		const int ip = (i < out_x) ? i : (i - padoridim);
		const long long r2 = static_cast<long long>(kp) * kp + static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;

		cufftDoubleComplex v;
		v.x = 0.0;
		v.y = 0.0;
		if (r2 <= static_cast<long long>(max_r2) &&
			kp >= neg_lim && kp < in_x &&
			ip >= neg_lim && ip < in_x &&
			j < in_x)
		{
			const int sz = kp + pad_half;
			const int sy = ip + pad_half;
			const size_t src_idx = static_cast<size_t>(sz) * in_xy + static_cast<size_t>(sy) * static_cast<size_t>(in_x) + static_cast<size_t>(j);
			v = d_PPref[src_idx];
			if (((k + i + j) & 1) != 0)
			{
				v.x = -v.x;
				v.y = -v.y;
			}
		}
		d_out[idx] = v;
	}
}

__global__ void k_convertDouble2ToFloat2(
	const double2 * __restrict__ d_src,
	float2 * __restrict__ d_dst,
	size_t n)
{
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
	{
		const double2 c = d_src[idx];
		d_dst[idx] = make_float2(static_cast<float>(c.x), static_cast<float>(c.y));
	}
}

} // anonymous namespace

bool cudaReconstructGrad3D(
	const RFLOAT *h_vol_in,
	const Complex *h_grad_data,
	int ori_size,
	int pad_size,
	int padoridim,
	double padding_factor,
	double normfft,
	int max_r2,
	int r_max,
	double grad_stepsize,
	double tau2_fudge,
	bool use_fsc,
	const RFLOAT *h_fsc_spectrum,
	int fsc_len,
	const RFLOAT *h_mom1_noise_power,
	int mom1_noise_len,
	RFLOAT *h_vol_out,
	int gpu_dev_id,
	size_t min_free_bytes)
{
	(void)r_max;
	if (ori_size <= 0 || pad_size <= 0 || (pad_size & 1) == 0 || padoridim <= 0 || padoridim < ori_size || (padoridim & 1) != 0 ||
		max_r2 < 0 || padding_factor <= 0.0 || normfft == 0.0 ||
		h_vol_in == NULL || h_grad_data == NULL || h_vol_out == NULL)
		return false;
	if (use_fsc && (h_fsc_spectrum == NULL || fsc_len <= 0 || tau2_fudge == 0.0))
		return false;
	if (!use_fsc && mom1_noise_len > 0 && (h_mom1_noise_power == NULL || h_fsc_spectrum == NULL || fsc_len <= 0))
		return false;
	if (isGpuReconstructDisabled())
		return false;

	CudaDeviceSemGuard sem_guard;
	if (!sem_guard.lock(gpu_dev_id))
		return false;

	ScopedCudaDeviceGuard dev_guard(true, gpu_dev_id);
	if (!dev_guard.ok())
		return false;

	cufftHandle plan_d2z = 0, plan_z2d = 0;
	size_t ws_d2z = 0, ws_z2d = 0;
	if (!acquireCachedGradPlans(gpu_dev_id, padoridim, plan_d2z, plan_z2d, ws_d2z, ws_z2d))
	{
		cudaGetLastError();
		return false;
	}

	const int in_x = pad_size / 2 + 1;
	const int out_x = padoridim / 2 + 1;
	const int real_pitch = 2 * out_x;
	const int spec_len = ori_size / 2 + 1;

	const size_t vol_elems = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);
	const size_t pad_c_elems = static_cast<size_t>(padoridim) * static_cast<size_t>(padoridim) * static_cast<size_t>(out_x);
	const size_t ppref_elems = static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size) * static_cast<size_t>(in_x);

	const size_t vol_bytes = vol_elems * sizeof(double);
	const size_t buf_bytes = pad_c_elems * sizeof(cufftDoubleComplex);
	const size_t ppref_bytes = ppref_elems * sizeof(cufftDoubleComplex);
	const size_t spec_bytes = static_cast<size_t>(spec_len) * sizeof(double);

	// Phased peak VRAM calculation
	const size_t peak_s1 = std::max<size_t>(vol_bytes + buf_bytes, buf_bytes + ws_d2z);
	const size_t peak_s2 = buf_bytes + ppref_bytes;
	const size_t peak_s3 = ppref_bytes + ppref_bytes + spec_bytes;
	const size_t peak_s4 = std::max<size_t>(buf_bytes + ws_z2d, buf_bytes + vol_bytes + static_cast<size_t>(64));
	const size_t peak_req = std::max<size_t>(std::max<size_t>(peak_s1, peak_s2), std::max<size_t>(peak_s3, peak_s4));
	const size_t base_margin = 512ULL << 20;

	size_t mem_free = 0, mem_tot = 0;
	const bool vram_ok = (cudaMemGetInfo(&mem_free, &mem_tot) == cudaSuccess)
	                  && (mem_free > base_margin)
	                  && ((mem_free - base_margin) > min_free_bytes)
	                  && ((mem_free - base_margin - min_free_bytes) > peak_req);
	if (!vram_ok)
	{
		cudaGetLastError();
		return false;
	}

	double *d_vol = NULL;
	cufftDoubleComplex *d_buf = NULL;
	cufftDoubleComplex *d_PPref = NULL;
	cufftDoubleComplex *d_grad = NULL;
	void *d_work = NULL;
	double *d_prev_power = NULL;
	double *d_counter = NULL;
	double *d_fsc_est = NULL;
	double *d_bg_accum = NULL;
	double *d_vol_out = NULL;

	auto cleanup = [&]()
	{
		cudaDeviceSynchronize();
		if (d_vol_out) { cudaFree(d_vol_out); d_vol_out = NULL; }
		if (d_bg_accum) { cudaFree(d_bg_accum); d_bg_accum = NULL; }
		if (d_fsc_est) { cudaFree(d_fsc_est); d_fsc_est = NULL; }
		if (d_counter) { cudaFree(d_counter); d_counter = NULL; }
		if (d_prev_power) { cudaFree(d_prev_power); d_prev_power = NULL; }
		if (d_work) { cudaFree(d_work); d_work = NULL; }
		if (d_grad) { cudaFree(d_grad); d_grad = NULL; }
		if (d_PPref) { cudaFree(d_PPref); d_PPref = NULL; }
		if (d_buf) { cudaFree(d_buf); d_buf = NULL; }
		if (d_vol) { cudaFree(d_vol); d_vol = NULL; }
		cudaGetLastError();
	};

	const int threads = 256;

	// Stage 1: Upload h_vol_in -> centered pad into d_buf -> free d_vol -> in-place CUFFT_D2Z
	if (cudaMalloc(&d_vol, vol_bytes) != cudaSuccess ||
		cudaMalloc(&d_buf, buf_bytes) != cudaSuccess ||
		cudaMemset(d_buf, 0, buf_bytes) != cudaSuccess)
	{
		cleanup();
		return false;
	}

	if (sizeof(RFLOAT) == sizeof(double))
	{
		if (cudaMemcpy(d_vol, h_vol_in, vol_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
		{
			cleanup();
			return false;
		}
	}
	else
	{
		std::vector<double> tmp_vol(vol_elems);
		for (size_t i = 0; i < vol_elems; i++)
			tmp_vol[i] = static_cast<double>(h_vol_in[i]);
		if (cudaMemcpy(d_vol, tmp_vol.data(), vol_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
		{
			cleanup();
			return false;
		}
	}

	const int blocks_vol = static_cast<int>(std::min<size_t>((vol_elems + threads - 1) / threads, 65535ULL));
	k_padVolToPaddedReal3D<<<blocks_vol, threads>>>(d_vol, reinterpret_cast<double *>(d_buf), ori_size, padoridim, real_pitch);
	if (cudaGetLastError() != cudaSuccess) { cleanup(); return false; }

	cudaFree(d_vol);
	d_vol = NULL;

	if (ws_d2z > 0)
	{
		if (cudaMalloc(&d_work, ws_d2z) != cudaSuccess ||
			cufftSetWorkArea(plan_d2z, d_work) != CUFFT_SUCCESS)
		{
			cleanup();
			return false;
		}
	}
	if (cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf), d_buf) != CUFFT_SUCCESS ||
		cudaDeviceSynchronize() != cudaSuccess)
	{
		cleanup();
		return false;
	}
	if (d_work) { cudaFree(d_work); d_work = NULL; }

	// Stage 2: Fused CenterFFTbySign + scale(normfft / Mpad_size) + centered extract (r2 <= max_r2) into d_PPref
	if (cudaMalloc(&d_PPref, ppref_bytes) != cudaSuccess ||
		cudaMemset(d_PPref, 0, ppref_bytes) != cudaSuccess)
	{
		cleanup();
		return false;
	}

	const double mpad_size = static_cast<double>(padoridim) * static_cast<double>(padoridim) * static_cast<double>(padoridim);
	const double combined_scale = normfft / mpad_size;
	k_gradExtractCentered3D<<<512, threads>>>(d_buf, d_PPref, padoridim, pad_size, max_r2, combined_scale);
	if (cudaGetLastError() != cudaSuccess) { cleanup(); return false; }

	// Free d_buf during gradient update to minimize peak VRAM
	cudaFree(d_buf);
	d_buf = NULL;

	// Stage 3: Compute fsc_estimate (exact FP64 parity with BackProjector::reconstructGrad)
	std::vector<double> h_fsc_est;
	double eff_tau2_fudge = tau2_fudge;
	if (!use_fsc)
	{
		h_fsc_est.assign(static_cast<size_t>(spec_len), 0.0);
		if (mom1_noise_len > 0)
		{
			if (cudaMalloc(&d_prev_power, spec_bytes) != cudaSuccess ||
				cudaMalloc(&d_counter, spec_bytes) != cudaSuccess ||
				cudaMemset(d_prev_power, 0, spec_bytes) != cudaSuccess ||
				cudaMemset(d_counter, 0, spec_bytes) != cudaSuccess)
			{
				cleanup();
				return false;
			}

			const bool use_smem = (spec_len > 0 && spec_len <= 1024);
			const size_t smem_bytes = use_smem ? (2ULL * static_cast<size_t>(spec_len) * sizeof(double)) : 0ULL;
			k_gradPrevPower3D<<<512, threads, smem_bytes>>>(
				d_PPref, d_prev_power, d_counter, pad_size, max_r2, padding_factor, spec_len, use_smem);
			if (cudaGetLastError() != cudaSuccess) { cleanup(); return false; }

			std::vector<double> h_prev_power(static_cast<size_t>(spec_len), 0.0);
			std::vector<double> h_counter(static_cast<size_t>(spec_len), 0.0);
			if (cudaMemcpy(h_prev_power.data(), d_prev_power, spec_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
				cudaMemcpy(h_counter.data(), d_counter, spec_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
			{
				cleanup();
				return false;
			}
			cudaFree(d_prev_power); d_prev_power = NULL;
			cudaFree(d_counter);    d_counter = NULL;

			for (int i = 0; i < spec_len; i++)
			{
				if (h_counter[i] > 0.0)
				{
					const double prev = h_prev_power[i] / h_counter[i];
					double snr = 0.0;
					if (i < mom1_noise_len && static_cast<double>(h_mom1_noise_power[i]) > 0.0)
						snr = 2.0 * tau2_fudge * prev / static_cast<double>(h_mom1_noise_power[i]);
					const double f = snr / (1.0 + snr);
					const double fsc_spec_i = (i < fsc_len) ? static_cast<double>(h_fsc_spectrum[i]) : 0.0;
					const double f_max = (f > fsc_spec_i) ? f : fsc_spec_i;
					h_fsc_est[i] = (f_max < 1.0) ? f_max : 1.0;
				}
			}
		}
		else
		{
			h_fsc_est.assign(static_cast<size_t>(spec_len), 1.0);
		}
		eff_tau2_fudge = 1.0;
	}
	else
	{
		h_fsc_est.resize(static_cast<size_t>(fsc_len));
		for (int i = 0; i < fsc_len; i++)
			h_fsc_est[i] = static_cast<double>(h_fsc_spectrum[i]);
	}

	const int fsc_est_len = static_cast<int>(h_fsc_est.size());
	const size_t fsc_est_bytes = h_fsc_est.size() * sizeof(double);

	// Stage 4: Upload d_grad and d_fsc_est -> gradient update kernel for strict r2 < max_r2
	if (cudaMalloc(&d_grad, ppref_bytes) != cudaSuccess ||
		cudaMalloc(&d_fsc_est, fsc_est_bytes) != cudaSuccess ||
		cudaMemcpy(d_fsc_est, h_fsc_est.data(), fsc_est_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
	{
		cleanup();
		return false;
	}

	if (sizeof(Complex) == sizeof(cufftDoubleComplex))
	{
		if (cudaMemcpy(d_grad, h_grad_data, ppref_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
		{
			cleanup();
			return false;
		}
	}
	else
	{
		std::vector<cufftDoubleComplex> tmp_g(ppref_elems);
		for (size_t i = 0; i < ppref_elems; i++)
		{
			tmp_g[i].x = static_cast<double>(h_grad_data[i].real);
			tmp_g[i].y = static_cast<double>(h_grad_data[i].imag);
		}
		if (cudaMemcpy(d_grad, tmp_g.data(), ppref_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
		{
			cleanup();
			return false;
		}
	}

	const int blocks_ppref = static_cast<int>(std::min<size_t>((ppref_elems + threads - 1) / threads, 65535ULL));
	k_gradUpdate3D<<<blocks_ppref, threads>>>(
		d_PPref, d_grad, d_fsc_est, fsc_est_len, pad_size, max_r2, padding_factor, grad_stepsize, eff_tau2_fudge);
	if (cudaGetLastError() != cudaSuccess) { cleanup(); return false; }

	cudaFree(d_grad);    d_grad = NULL;
	cudaFree(d_fsc_est); d_fsc_est = NULL;

	// Stage 5: Decenter (r2 <= max_r2) + windowFourierTransform + CenterFFTbySign into d_buf -> free d_PPref
	if (cudaMalloc(&d_buf, buf_bytes) != cudaSuccess)
	{
		cleanup();
		return false;
	}
	if (out_x > in_x)
	{
		if (cudaMemset(d_buf, 0, buf_bytes) != cudaSuccess) { cleanup(); return false; }
		k_decenterUpsizeAndCenterSign3D<<<blocks_ppref, threads>>>(d_PPref, d_buf, pad_size, in_x, padoridim, out_x, max_r2);
	}
	else
	{
		const int blocks_out = static_cast<int>(std::min<size_t>((pad_c_elems + threads - 1) / threads, 65535ULL));
		k_decenterDownsizeAndCenterSign3D<<<blocks_out, threads>>>(d_PPref, d_buf, pad_size, in_x, padoridim, out_x, max_r2);
	}
	if (cudaGetLastError() != cudaSuccess) { cleanup(); return false; }

	cudaFree(d_PPref);
	d_PPref = NULL;

	// Stage 6: In-place CUFFT_Z2D -> free d_work
	if (ws_z2d > 0)
	{
		if (cudaMalloc(&d_work, ws_z2d) != cudaSuccess ||
			cufftSetWorkArea(plan_z2d, d_work) != CUFFT_SUCCESS)
		{
			cleanup();
			return false;
		}
	}
	if (cufftExecZ2D(plan_z2d, d_buf, reinterpret_cast<cufftDoubleReal *>(d_buf)) != CUFFT_SUCCESS ||
		cudaDeviceSynchronize() != cudaSuccess)
	{
		cleanup();
		return false;
	}
	if (d_work) { cudaFree(d_work); d_work = NULL; }

	// Stage 7: Reuse Phase B exact FP64 softMaskOutsideMap + window + 1/normfft with do_gridding_correct = false
	if (cudaMalloc(&d_bg_accum, 2 * sizeof(double)) != cudaSuccess ||
		cudaMemset(d_bg_accum, 0, 2 * sizeof(double)) != cudaSuccess ||
		cudaMalloc(&d_vol_out, vol_bytes) != cudaSuccess)
	{
		cleanup();
		return false;
	}

	const double inv_normfft = 1.0 / normfft;
	const double inv_norm_grid = 1.0 / (static_cast<double>(ori_size) * padding_factor);
	const int blocks_reduce = static_cast<int>(std::min<size_t>((vol_elems + threads - 1) / threads, 512ULL));

	k_softMaskBgReduce3D<<<blocks_reduce, threads>>>(
		reinterpret_cast<const double *>(d_buf), padoridim, real_pitch, ori_size, inv_normfft, d_bg_accum);
	if (cudaGetLastError() != cudaSuccess) { cleanup(); return false; }

	k_windowSoftMaskAndGridCorrect3D<<<blocks_vol, threads>>>(
		reinterpret_cast<const double *>(d_buf), d_vol_out, padoridim, real_pitch, ori_size,
		inv_normfft, d_bg_accum, inv_norm_grid, false, false);
	if (cudaGetLastError() != cudaSuccess) { cleanup(); return false; }

	// Stage 8: D2H into h_vol_out only after all GPU stages succeeded (preserving h_vol_out on fallback)
	if (sizeof(RFLOAT) == sizeof(double))
	{
		if (cudaMemcpy(h_vol_out, d_vol_out, vol_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
			cudaDeviceSynchronize() != cudaSuccess)
		{
			cleanup();
			return false;
		}
	}
	else
	{
		std::vector<double> tmp_out(vol_elems);
		if (cudaMemcpy(tmp_out.data(), d_vol_out, vol_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
			cudaDeviceSynchronize() != cudaSuccess)
		{
			cleanup();
			return false;
		}
		for (size_t i = 0; i < vol_elems; i++)
			h_vol_out[i] = static_cast<RFLOAT>(tmp_out[i]);
	}

	cleanup();
	return true;
}

bool cudaConvertComplexDoubleToFloat2AndCopy3DArray(
	const Complex *d_src,
	void *dst_cuda_array,
	int xdim,
	int ydim,
	int zdim)
{
	if (d_src == NULL || dst_cuda_array == NULL || xdim <= 0 || ydim <= 0 || zdim <= 0)
		return false;

	const size_t total = static_cast<size_t>(xdim) * static_cast<size_t>(ydim) * static_cast<size_t>(zdim);
	cudaMemcpy3DParms copyParams = {0};
	copyParams.extent   = make_cudaExtent(static_cast<size_t>(xdim), static_cast<size_t>(ydim), static_cast<size_t>(zdim));
	copyParams.kind     = cudaMemcpyDeviceToDevice;
	copyParams.dstArray = static_cast<cudaArray_t>(dst_cuda_array);

	if (sizeof(RFLOAT) == sizeof(float) && sizeof(Complex) == sizeof(float2))
	{
		copyParams.srcPtr = make_cudaPitchedPtr(
			const_cast<void *>(static_cast<const void *>(d_src)),
			static_cast<size_t>(xdim) * sizeof(float2),
			static_cast<size_t>(xdim),
			static_cast<size_t>(ydim));
		if (cudaMemcpy3D(&copyParams) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}
		return true;
	}

	float2 *d_f2 = NULL;
	const size_t f2_bytes = total * sizeof(float2);
	if (cudaMalloc(&d_f2, f2_bytes) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}

	const int threads = 256;
	const int blocks = static_cast<int>(std::min<size_t>((total + threads - 1) / threads, 65535ULL));
	k_convertDouble2ToFloat2<<<blocks, threads>>>(reinterpret_cast<const double2 *>(d_src), d_f2, total);
	bool ok = (cudaGetLastError() == cudaSuccess);
	if (ok)
	{
		copyParams.srcPtr = make_cudaPitchedPtr(
			d_f2,
			static_cast<size_t>(xdim) * sizeof(float2),
			static_cast<size_t>(xdim),
			static_cast<size_t>(ydim));
		ok = (cudaMemcpy3D(&copyParams) == cudaSuccess);
	}
	cudaFree(d_f2);
	if (!ok)
		cudaGetLastError();
	return ok;
}

// -------------------- I49-S3: Exact FP64 GPU Point-Group Symmetrisation --------------------
namespace
{

__device__ __forceinline__ double symm_lerp_rn(double a, double l, double h)
{
	return __dadd_rn(l, __dmul_rn(__dsub_rn(h, l), a));
}

__device__ __forceinline__ int symm_floor_relion(double x)
{
	return (x == (int)x) ? (int)x : ((x > 0) ? (int)x : (int)(x - 1));
}

__global__ void k_applyPointGroupSymmetry3DSlab(
	const double2 *__restrict__ data,
	const double *__restrict__ weight,
	double2 *__restrict__ sdata_slab,
	double *__restrict__ sweight_slab,
	int bz, int by, int bx,
	long long bz0, long long by0,
	int z_slab_start, int z_slab_count,
	int rmax2,
	const double *__restrict__ R,
	int nops,
	int *__restrict__ err)
{
	const size_t xy = static_cast<size_t>(by) * static_cast<size_t>(bx);
	const size_t slab_n = static_cast<size_t>(z_slab_count) * xy;
	const size_t z_off = static_cast<size_t>(z_slab_start) * xy;
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	for (size_t local_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	     local_idx < slab_n; local_idx += stride)
	{
		const size_t idx = z_off + local_idx;
		const int jx = static_cast<int>(local_idx % static_cast<size_t>(bx));
		const size_t t = local_idx / static_cast<size_t>(bx);
		const int iy = static_cast<int>(t % static_cast<size_t>(by));
		const int kz = z_slab_start + static_cast<int>(t / static_cast<size_t>(by));
		const double x = static_cast<double>(jx);
		const double y = static_cast<double>(iy + by0);
		const double z = static_cast<double>(kz + bz0);
		double2 sd = data[idx];
		double sw = weight[idx];
		const double r2 = __dadd_rn(__dadd_rn(__dmul_rn(x, x), __dmul_rn(y, y)), __dmul_rn(z, z));
		if (r2 <= static_cast<double>(rmax2))
		{
			for (int o = 0; o < nops; o++)
			{
				const double *M = R + 9 * o;
				double xp = __dadd_rn(__dadd_rn(__dmul_rn(x, M[0]), __dmul_rn(y, M[1])), __dmul_rn(z, M[2]));
				double yp = __dadd_rn(__dadd_rn(__dmul_rn(x, M[3]), __dmul_rn(y, M[4])), __dmul_rn(z, M[5]));
				double zp = __dadd_rn(__dadd_rn(__dmul_rn(x, M[6]), __dmul_rn(y, M[7])), __dmul_rn(z, M[8]));
				bool neg = false;
				if (xp < 0.0) { xp = -xp; yp = -yp; zp = -zp; neg = true; }
				const int x0 = symm_floor_relion(xp);
				const double fx = __dsub_rn(xp, static_cast<double>(x0));
				const int x1 = x0 + 1;
				int y0 = symm_floor_relion(yp);
				const double fy = __dsub_rn(yp, static_cast<double>(y0));
				y0 -= static_cast<int>(by0);
				const int y1 = y0 + 1;
				int z0 = symm_floor_relion(zp);
				const double fz = __dsub_rn(zp, static_cast<double>(z0));
				z0 -= static_cast<int>(bz0);
				const int z1 = z0 + 1;
				if (x0 < 0 || y0 < 0 || z0 < 0 || x1 >= bx || y1 >= by || z1 >= bz)
				{
					*err = 1;
					continue;
				}
				const size_t b000 = (static_cast<size_t>(z0) * static_cast<size_t>(by) + static_cast<size_t>(y0)) * static_cast<size_t>(bx) + static_cast<size_t>(x0);
				const size_t b001 = b000 + 1;
				const size_t b010 = (static_cast<size_t>(z0) * static_cast<size_t>(by) + static_cast<size_t>(y1)) * static_cast<size_t>(bx) + static_cast<size_t>(x0);
				const size_t b011 = b010 + 1;
				const size_t b100 = (static_cast<size_t>(z1) * static_cast<size_t>(by) + static_cast<size_t>(y0)) * static_cast<size_t>(bx) + static_cast<size_t>(x0);
				const size_t b101 = b100 + 1;
				const size_t b110 = (static_cast<size_t>(z1) * static_cast<size_t>(by) + static_cast<size_t>(y1)) * static_cast<size_t>(bx) + static_cast<size_t>(x0);
				const size_t b111 = b110 + 1;

				const double2 d000 = data[b000], d001 = data[b001], d010 = data[b010], d011 = data[b011];
				const double2 d100 = data[b100], d101 = data[b101], d110 = data[b110], d111 = data[b111];
				const double rx00 = symm_lerp_rn(fx, d000.x, d001.x), ix00 = symm_lerp_rn(fx, d000.y, d001.y);
				const double rx01 = symm_lerp_rn(fx, d100.x, d101.x), ix01 = symm_lerp_rn(fx, d100.y, d101.y);
				const double rx10 = symm_lerp_rn(fx, d010.x, d011.x), ix10 = symm_lerp_rn(fx, d010.y, d011.y);
				const double rx11 = symm_lerp_rn(fx, d110.x, d111.x), ix11 = symm_lerp_rn(fx, d110.y, d111.y);
				const double rxy0 = symm_lerp_rn(fy, rx00, rx10), ixy0 = symm_lerp_rn(fy, ix00, ix10);
				const double rxy1 = symm_lerp_rn(fy, rx01, rx11), ixy1 = symm_lerp_rn(fy, ix01, ix11);
				const double vr = symm_lerp_rn(fz, rxy0, rxy1);
				double vi = symm_lerp_rn(fz, ixy0, ixy1);
				if (neg) vi = -vi;
				sd.x = __dadd_rn(sd.x, vr);
				sd.y = __dadd_rn(sd.y, vi);

				const double w000 = weight[b000], w001 = weight[b001], w010 = weight[b010], w011 = weight[b011];
				const double w100 = weight[b100], w101 = weight[b101], w110 = weight[b110], w111 = weight[b111];
				const double wx00 = symm_lerp_rn(fx, w000, w001), wx01 = symm_lerp_rn(fx, w100, w101);
				const double wx10 = symm_lerp_rn(fx, w010, w011), wx11 = symm_lerp_rn(fx, w110, w111);
				const double wxy0 = symm_lerp_rn(fy, wx00, wx10), wxy1 = symm_lerp_rn(fy, wx01, wx11);
				sw = __dadd_rn(sw, symm_lerp_rn(fz, wxy0, wxy1));
			}
		}
		sdata_slab[local_idx] = sd;
		sweight_slab[local_idx] = sw;
	}
}

static std::mutex &symmDeviceMutex(int dev_id)
{
	static std::mutex map_mu;
	static std::unordered_map<int, std::mutex> dev_mus;
	std::lock_guard<std::mutex> g(map_mu);
	return dev_mus[dev_id];
}

// Persistent per-device symmetry cache (SPA-U4): avoids per-call cudaStreamCreate / cudaMalloc churn
// and double-buffers Z-slab outputs to cut symmetry VRAM from 2*(data+weight) to 1*(data+weight) + <=192 MiB.
struct SymmGpuCache
{
	int dev_id = -1;
	cudaStream_t compute_stream = NULL;
	cudaStream_t d2h_stream = NULL;
	cudaEvent_t ev_kern_done[2] = {NULL, NULL};
	cudaEvent_t ev_d2h_done[2] = {NULL, NULL};
	int *d_err = NULL;
	int *h_pin_err[2] = {NULL, NULL};
	double *d_R = NULL;
	size_t d_R_cap = 0;
	double2 *d_sdata_slab[2] = {NULL, NULL};
	double *d_sw_slab[2] = {NULL, NULL};
	double2 *h_pin_sdata[2] = {NULL, NULL};
	double *h_pin_sw[2] = {NULL, NULL};
	size_t slab_cap_elems[2] = {0, 0};

	void release()
	{
		if (compute_stream || d2h_stream || d_err || d_R ||
		    d_sdata_slab[0] || d_sdata_slab[1] || d_sw_slab[0] || d_sw_slab[1] ||
		    h_pin_sdata[0] || h_pin_sdata[1] || h_pin_sw[0] || h_pin_sw[1] ||
		    h_pin_err[0] || h_pin_err[1] || ev_kern_done[0] || ev_kern_done[1] ||
		    ev_d2h_done[0] || ev_d2h_done[1])
		{
			int prev_dev = -1;
			cudaError_t derr = cudaGetDevice(&prev_dev);
			if (derr != cudaErrorCudartUnloading)
			{
				if (dev_id >= 0 && dev_id != prev_dev)
					cudaSetDevice(dev_id);
				if (compute_stream) cudaStreamSynchronize(compute_stream);
				if (d2h_stream)     cudaStreamSynchronize(d2h_stream);
				for (int s = 0; s < 2; s++)
				{
					if (ev_kern_done[s]) { cudaEventDestroy(ev_kern_done[s]); ev_kern_done[s] = NULL; }
					if (ev_d2h_done[s])  { cudaEventDestroy(ev_d2h_done[s]);  ev_d2h_done[s] = NULL; }
					if (d_sdata_slab[s]) { cudaFree(d_sdata_slab[s]);         d_sdata_slab[s] = NULL; }
					if (d_sw_slab[s])    { cudaFree(d_sw_slab[s]);            d_sw_slab[s] = NULL; }
					if (h_pin_sdata[s])  { cudaFreeHost(h_pin_sdata[s]);      h_pin_sdata[s] = NULL; }
					if (h_pin_sw[s])     { cudaFreeHost(h_pin_sw[s]);         h_pin_sw[s] = NULL; }
					if (h_pin_err[s])    { cudaFreeHost(h_pin_err[s]);        h_pin_err[s] = NULL; }
					slab_cap_elems[s] = 0;
				}
				if (d_R)   { cudaFree(d_R);   d_R = NULL; }
				if (d_err) { cudaFree(d_err); d_err = NULL; }
				if (compute_stream) { cudaStreamDestroy(compute_stream); compute_stream = NULL; }
				if (d2h_stream)     { cudaStreamDestroy(d2h_stream);     d2h_stream = NULL; }
				cudaGetLastError();
				if (dev_id >= 0 && prev_dev >= 0 && dev_id != prev_dev)
					cudaSetDevice(prev_dev);
			}
			else
			{
				for (int s = 0; s < 2; s++)
				{
					ev_kern_done[s] = NULL; ev_d2h_done[s] = NULL;
					d_sdata_slab[s] = NULL; d_sw_slab[s] = NULL;
					h_pin_sdata[s] = NULL;  h_pin_sw[s] = NULL;
					h_pin_err[s] = NULL;    slab_cap_elems[s] = 0;
				}
				d_R = NULL; d_err = NULL;
				compute_stream = NULL; d2h_stream = NULL;
			}
		}
		d_R_cap = 0;
	}

	~SymmGpuCache() { release(); }

	size_t extraVramNeeded(size_t req_slab_elems, int req_slots, size_t req_R_bytes) const
	{
		size_t extra = 0;
		if (!d_err) extra += 256;
		if (d_R_cap < req_R_bytes) extra += req_R_bytes;
		for (int s = 0; s < req_slots; s++)
		{
			if (slab_cap_elems[s] < req_slab_elems)
				extra += req_slab_elems * (sizeof(double2) + sizeof(double));
		}
		return extra;
	}

	bool ensureAllocated(int target_dev, size_t req_slab_elems, int req_slots, size_t req_R_bytes)
	{
		if (dev_id != target_dev)
		{
			release();
			dev_id = target_dev;
		}
		if (!compute_stream && cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking) != cudaSuccess)
			return false;
		if (!d2h_stream && cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking) != cudaSuccess)
			return false;
		for (int s = 0; s < 2; s++)
		{
			if (!ev_kern_done[s] && cudaEventCreateWithFlags(&ev_kern_done[s], cudaEventDisableTiming) != cudaSuccess)
				return false;
			if (!ev_d2h_done[s] && cudaEventCreateWithFlags(&ev_d2h_done[s], cudaEventDisableTiming) != cudaSuccess)
				return false;
			if (!h_pin_err[s] && cudaHostAlloc(&h_pin_err[s], sizeof(int), cudaHostAllocDefault) != cudaSuccess)
				return false;
		}
		if (!d_err && cudaMalloc(&d_err, sizeof(int)) != cudaSuccess)
			return false;
		if (d_R_cap < req_R_bytes)
		{
			if (d_R) { cudaFree(d_R); d_R = NULL; d_R_cap = 0; }
			if (cudaMalloc(&d_R, req_R_bytes) != cudaSuccess)
				return false;
			d_R_cap = req_R_bytes;
		}
		for (int s = 0; s < req_slots; s++)
		{
			if (slab_cap_elems[s] < req_slab_elems)
			{
				if (d_sdata_slab[s]) { cudaFree(d_sdata_slab[s]); d_sdata_slab[s] = NULL; }
				if (d_sw_slab[s])    { cudaFree(d_sw_slab[s]);    d_sw_slab[s] = NULL; }
				if (h_pin_sdata[s])  { cudaFreeHost(h_pin_sdata[s]); h_pin_sdata[s] = NULL; }
				if (h_pin_sw[s])     { cudaFreeHost(h_pin_sw[s]);    h_pin_sw[s] = NULL; }
				slab_cap_elems[s] = 0;

				const size_t sd_b = req_slab_elems * sizeof(double2);
				const size_t sw_b = req_slab_elems * sizeof(double);
				if (cudaMalloc(&d_sdata_slab[s], sd_b) != cudaSuccess ||
				    cudaMalloc(&d_sw_slab[s], sw_b) != cudaSuccess ||
				    cudaHostAlloc(&h_pin_sdata[s], sd_b, cudaHostAllocDefault) != cudaSuccess ||
				    cudaHostAlloc(&h_pin_sw[s], sw_b, cudaHostAllocDefault) != cudaSuccess)
				{
					if (d_sdata_slab[s]) { cudaFree(d_sdata_slab[s]); d_sdata_slab[s] = NULL; }
					if (d_sw_slab[s])    { cudaFree(d_sw_slab[s]);    d_sw_slab[s] = NULL; }
					if (h_pin_sdata[s])  { cudaFreeHost(h_pin_sdata[s]); h_pin_sdata[s] = NULL; }
					if (h_pin_sw[s])     { cudaFreeHost(h_pin_sw[s]);    h_pin_sw[s] = NULL; }
					cudaGetLastError();
					return false;
				}
				slab_cap_elems[s] = req_slab_elems;
			}
		}
		return true;
	}
};

struct SymmGpuCachePool
{
	std::mutex map_mtx;
	std::unordered_map<int, std::unique_ptr<SymmGpuCache>> by_dev;

	SymmGpuCache *get(int dev_id)
	{
		std::lock_guard<std::mutex> lk(map_mtx);
		auto &ptr = by_dev[dev_id];
		if (!ptr)
			ptr.reset(new SymmGpuCache());
		return ptr.get();
	}

	SymmGpuCache *find(int dev_id)
	{
		std::lock_guard<std::mutex> lk(map_mtx);
		auto it = by_dev.find(dev_id);
		return (it != by_dev.end()) ? it->second.get() : NULL;
	}
};

static SymmGpuCachePool &getSymmGpuCachePool()
{
	static SymmGpuCachePool pool;
	return pool;
}

static void tryReleaseSymmCacheForDevice(int dev_id)
{
	std::unique_lock<std::mutex> ulk(symmDeviceMutex(dev_id), std::try_to_lock);
	if (!ulk.owns_lock())
		return;
	SymmGpuCache *c = getSymmGpuCachePool().find(dev_id);
	if (c)
		c->release();
}

} // anonymous namespace

bool cudaApplyPointGroupSymmetry3D(
	Complex *h_data,
	RFLOAT *h_weight,
	int xdim,
	int ydim,
	int zdim,
	long int start_y,
	long int start_z,
	int rmax2,
	const double *h_R_mats,
	int nops,
	int gpu_dev_id,
	size_t min_free_bytes,
	int nr_threads)
{
	if (sizeof(RFLOAT) != sizeof(double) || sizeof(Complex) != sizeof(double2))
		return false;
	if (isGpuReconstructDisabled())
		return false;
	if (h_data == NULL || h_weight == NULL || h_R_mats == NULL ||
	    xdim <= 0 || ydim <= 0 || zdim <= 0 || nops <= 0 || gpu_dev_id < 0)
		return false;

	const size_t slice_elems = static_cast<size_t>(ydim) * static_cast<size_t>(xdim);
	const size_t nb = static_cast<size_t>(zdim) * slice_elems;
	const size_t data_bytes = nb * sizeof(double2);
	const size_t weight_bytes = nb * sizeof(double);
	const size_t R_bytes = static_cast<size_t>(nops) * 9 * sizeof(double);
	const size_t slice_bytes = slice_elems * (sizeof(double2) + sizeof(double));
	const size_t reserve = std::max<size_t>(min_free_bytes, 256ULL << 20);

	std::lock_guard<std::mutex> thread_lock(symmDeviceMutex(gpu_dev_id));
	ScopedCudaDeviceGuard dev_guard(true, gpu_dev_id);
	if (!dev_guard.ok())
		return false;
	GpuReconSemGuard sem_guard;
	if (!sem_guard.lock(gpu_dev_id, 0x5245434Eu))
		return false;

	SymmGpuCache *cache = getSymmGpuCachePool().get(gpu_dev_id);

	// Choose Z-slab height targeting <= 96 MiB per slab slot (<= 192 MiB total VRAM for 2 slots),
	// stepping down gracefully on tight VRAM or RLIMIT_MEMLOCK.
	size_t mfree = 0, mtot = 0;
	if (cudaMemGetInfo(&mfree, &mtot) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}

	const size_t slot_budgets[4] = { 96ULL << 20, 48ULL << 20, 24ULL << 20, 16ULL << 20 };
	int slab_z = 0;
	int num_slabs = 0;
	int req_slots = 1;
	size_t slab_elems = 0;
	bool cache_ready = false;

	for (int bi = 0; bi < 4; bi++)
	{
		const size_t max_slot_bytes = slot_budgets[bi];
		const int cand_z = std::min(zdim, std::min(64, std::max(1, static_cast<int>(max_slot_bytes / std::max<size_t>(1, slice_bytes)))));
		const int cand_n = (zdim + cand_z - 1) / cand_z;
		const int cand_slots = (cand_n > 1) ? 2 : 1;
		const size_t cand_elems = static_cast<size_t>(cand_z) * slice_elems;
		const size_t extra = cache->extraVramNeeded(cand_elems, cand_slots, R_bytes);
		const size_t need = data_bytes + weight_bytes + extra + (32ULL << 20);
		if (mfree < need + reserve)
			continue;
		if (cache->ensureAllocated(gpu_dev_id, cand_elems, cand_slots, R_bytes))
		{
			slab_z = cand_z;
			num_slabs = cand_n;
			req_slots = cand_slots;
			slab_elems = cand_elems;
			cache_ready = true;
			break;
		}
		cudaGetLastError();
	}

	if (!cache_ready)
		return false;

	double2 *d_data = NULL;
	double *d_w = NULL;
	size_t committed_elems = 0;
	bool ok = false;

	auto restoreCommittedIfNeeded = [&]() {
		if (committed_elems > 0 && d_data && d_w)
		{
			cudaStreamSynchronize(cache->compute_stream);
			cudaStreamSynchronize(cache->d2h_stream);
			cudaGetLastError();
			(void)cudaMemcpy(reinterpret_cast<void *>(h_data), d_data,
			                 committed_elems * sizeof(double2), cudaMemcpyDeviceToHost);
			(void)cudaMemcpy(reinterpret_cast<void *>(h_weight), d_w,
			                 committed_elems * sizeof(double), cudaMemcpyDeviceToHost);
		}
	};

	auto cleanup = [&]() {
		if (!ok)
		{
			if (cache->compute_stream) cudaStreamSynchronize(cache->compute_stream);
			if (cache->d2h_stream)     cudaStreamSynchronize(cache->d2h_stream);
			restoreCommittedIfNeeded();
		}
		if (d_data) { cudaFree(d_data); d_data = NULL; }
		if (d_w)    { cudaFree(d_w);    d_w = NULL; }
		if (!ok)    cudaGetLastError();
	};

	if (cudaMalloc(&d_data, data_bytes) != cudaSuccess ||
	    cudaMalloc(&d_w, weight_bytes) != cudaSuccess)
	{
		// Release cached symmetry slabs on unexpected fragmentation/VRAM pressure, then fall back cleanly
		cache->release();
		cleanup();
		return false;
	}

	// Upload input volume via double-buffered pinned async staging (zero blocking pageable cudaMemcpy_ptds)
	if (!copyHostDevicePinnedAsync(gpu_dev_id, d_data, reinterpret_cast<const void *>(h_data),
	                               data_bytes, cudaMemcpyHostToDevice, cache->compute_stream, nr_threads) ||
	    !copyHostDevicePinnedAsync(gpu_dev_id, d_w, reinterpret_cast<const void *>(h_weight),
	                               weight_bytes, cudaMemcpyHostToDevice, cache->compute_stream, nr_threads))
	{
		cleanup();
		return false;
	}

	if (cudaMemsetAsync(cache->d_err, 0, sizeof(int), cache->compute_stream) != cudaSuccess ||
	    cudaMemcpyAsync(cache->d_R, h_R_mats, R_bytes, cudaMemcpyHostToDevice, cache->compute_stream) != cudaSuccess)
	{
		cleanup();
		return false;
	}

	uint8_t *h_data_bytes = reinterpret_cast<uint8_t *>(h_data);
	uint8_t *h_weight_bytes = reinterpret_cast<uint8_t *>(h_weight);

	auto commitSlot = [&](int slot, size_t off_elems, size_t cnt_elems) -> bool {
		if (cudaEventSynchronize(cache->ev_d2h_done[slot]) != cudaSuccess)
			return false;
		if (*(cache->h_pin_err[slot]) != 0)
			return false;
		parallelHostMemcpy(h_data_bytes + off_elems * sizeof(double2),
		                   cache->h_pin_sdata[slot], cnt_elems * sizeof(double2), nr_threads);
		parallelHostMemcpy(h_weight_bytes + off_elems * sizeof(double),
		                   cache->h_pin_sw[slot], cnt_elems * sizeof(double), nr_threads);
		committed_elems = off_elems + cnt_elems;
		return true;
	};

	const int threads = 256;
	size_t prev_off = 0;
	size_t prev_cnt = 0;

	for (int k = 0; k < num_slabs; k++)
	{
		const int slot = (req_slots == 2) ? (k & 1) : 0;
		const int z_start = k * slab_z;
		const int cur_z = std::min(slab_z, zdim - z_start);
		const size_t cur_off = static_cast<size_t>(z_start) * slice_elems;
		const size_t cur_cnt = static_cast<size_t>(cur_z) * slice_elems;
		const int blocks = static_cast<int>(std::min<size_t>((cur_cnt + threads - 1) / threads, 2048ULL));

		// Launch slab k kernel on compute_stream (overlaps with slab k-1 D2H on d2h_stream!)
		k_applyPointGroupSymmetry3DSlab<<<blocks, threads, 0, cache->compute_stream>>>(
			d_data, d_w, cache->d_sdata_slab[slot], cache->d_sw_slab[slot],
			zdim, ydim, xdim,
			static_cast<long long>(start_z), static_cast<long long>(start_y),
			z_start, cur_z, rmax2, cache->d_R, nops, cache->d_err);

		if (cudaGetLastError() != cudaSuccess ||
		    cudaEventRecord(cache->ev_kern_done[slot], cache->compute_stream) != cudaSuccess ||
		    cudaStreamWaitEvent(cache->d2h_stream, cache->ev_kern_done[slot], 0) != cudaSuccess ||
		    cudaMemcpyAsync(cache->h_pin_sdata[slot], cache->d_sdata_slab[slot],
		                    cur_cnt * sizeof(double2), cudaMemcpyDeviceToHost, cache->d2h_stream) != cudaSuccess ||
		    cudaMemcpyAsync(cache->h_pin_sw[slot], cache->d_sw_slab[slot],
		                    cur_cnt * sizeof(double), cudaMemcpyDeviceToHost, cache->d2h_stream) != cudaSuccess ||
		    cudaMemcpyAsync(cache->h_pin_err[slot], cache->d_err,
		                    sizeof(int), cudaMemcpyDeviceToHost, cache->d2h_stream) != cudaSuccess ||
		    cudaEventRecord(cache->ev_d2h_done[slot], cache->d2h_stream) != cudaSuccess)
		{
			cleanup();
			return false;
		}

		if (req_slots == 2)
		{
			// Commit slab k-1 (in slot^1) while GPU executes slab k kernel + D2H!
			if (k >= 1)
			{
				if (!commitSlot(slot ^ 1, prev_off, prev_cnt))
				{
					cleanup();
					return false;
				}
			}
			prev_off = cur_off;
			prev_cnt = cur_cnt;
		}
		else
		{
			// Single slab (or single-slot fallback): single sync + err check + commit
			if (!commitSlot(0, cur_off, cur_cnt))
			{
				cleanup();
				return false;
			}
		}
	}

	if (req_slots == 2 && num_slabs > 0)
	{
		const int last_slot = (num_slabs - 1) & 1;
		if (!commitSlot(last_slot, prev_off, prev_cnt))
		{
			cleanup();
			return false;
		}
	}

	(void)slab_elems;
	ok = true;
	cleanup();
	return true;
}

#endif // _CUDA_ENABLED
