//#include <signal.h>
//#ifdef _CUDA_ENABLED
//#include <cuda_runtime.h>
//#include "src/acc/cuda/cuda_kernels/cuda_device_utils.cuh"
//#elif _HIP_ENABLED
//#include <hip/hip_runtime.h>
//#include "src/acc/hip/hip_kernels/hip_device_utils.h"
//#endif
//#include "src/acc/settings.h"
//#include "src/acc/acc_backprojector.h"
#include "src/acc/acc_projector.h"
#ifdef _CUDA_ENABLED
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifndef ACC_DOUBLE_PRECISION
#include "src/acc/cuda/cuda_settings.h"
#include "src/acc/cuda/e3_bp8_inner.cuh"
#endif

namespace bpref_pipe_d2h {

// SPA-2 runtime toggle:
//   RELION_BPREF_PIPE_D2H = 0 : legacy synchronous direct D2H (forced under RELION_STOCK_PARITY=1)
//                         = 1 : pipelined 2-slot x 3-channel x 32 MiB pinned async D2H + OpenMP unpack (default)
//                         = 2 : pipelined D2H + live cross-check vs legacy direct D2H (max_abs == 0.0, finite)
inline int mode()
{
	static const int m = []() {
		const char *sp = std::getenv("RELION_STOCK_PARITY");
		if (sp != nullptr && sp[0] != '\0' && std::atoi(sp) != 0)
			return 0;
		const char *e = std::getenv("RELION_BPREF_PIPE_D2H");
		if (e == nullptr || e[0] == '\0')
			return 1;
		int v = std::atoi(e);
		if (v < 0) v = 0;
		if (v > 2) v = 2;
		return v;
	}();
	return m;
}

static constexpr int kSlots = 2;
static constexpr int kChannels = 3;
static constexpr int kMaxDevices = 64;

struct DeviceSlabRing
{
	std::mutex   mtx;
	int          dev_id = -1;
	bool         initialized = false;
	bool         alloc_failed = false;
	size_t       slab_bytes = 0;
	cudaStream_t d2h_stream = nullptr;
	cudaEvent_t  ev[kSlots] = { nullptr, nullptr };
	void        *slab[kSlots][kChannels] = { { nullptr, nullptr, nullptr }, { nullptr, nullptr, nullptr } };

	void destroyUnlocked()
	{
		int prev_dev = -1;
		cudaError_t derr = cudaGetDevice(&prev_dev);
		if (derr == cudaErrorCudartUnloading)
		{
			d2h_stream = nullptr;
			for (int s = 0; s < kSlots; ++s)
			{
				ev[s] = nullptr;
				for (int c = 0; c < kChannels; ++c)
					slab[s][c] = nullptr;
			}
			initialized = false;
			slab_bytes = 0;
			dev_id = -1;
			return;
		}
		if (derr != cudaSuccess)
		{
			cudaGetLastError();
			prev_dev = -1;
		}
		bool switched = false;
		if (dev_id >= 0 && dev_id != prev_dev)
		{
			if (cudaSetDevice(dev_id) == cudaSuccess)
				switched = true;
			else
				cudaGetLastError();
		}
		for (int s = 0; s < kSlots; ++s)
		{
			if (ev[s] != nullptr)
			{
				cudaEventDestroy(ev[s]);
				ev[s] = nullptr;
			}
			for (int c = 0; c < kChannels; ++c)
			{
				if (slab[s][c] != nullptr)
				{
					cudaFreeHost(slab[s][c]);
					slab[s][c] = nullptr;
				}
			}
		}
		if (d2h_stream != nullptr)
		{
			cudaStreamDestroy(d2h_stream);
			d2h_stream = nullptr;
		}
		if (switched && prev_dev >= 0)
			cudaSetDevice(prev_dev);
		cudaGetLastError();
		initialized = false;
		slab_bytes = 0;
		dev_id = -1;
	}

	bool ensureUnlocked(int cur_dev)
	{
		if (initialized && dev_id == cur_dev)
			return true;
		if (alloc_failed && dev_id == cur_dev)
			return false;
		if (initialized)
			destroyUnlocked();

		dev_id = cur_dev;
		alloc_failed = false;

		if (cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking) != cudaSuccess)
		{
			cudaGetLastError();
			d2h_stream = nullptr;
			alloc_failed = true;
			return false;
		}
		for (int s = 0; s < kSlots; ++s)
		{
			if (cudaEventCreateWithFlags(&ev[s], cudaEventDisableTiming) != cudaSuccess)
			{
				cudaGetLastError();
				destroyUnlocked();
				dev_id = cur_dev;
				alloc_failed = true;
				return false;
			}
		}

		// Step down gracefully from 32 MiB/channel/slot (192 MiB total) to 4 MiB (24 MiB total)
		static const size_t kTryBytes[] = {
			32ULL * 1024ULL * 1024ULL,
			16ULL * 1024ULL * 1024ULL,
			8ULL  * 1024ULL * 1024ULL,
			4ULL  * 1024ULL * 1024ULL
		};
		for (size_t try_bytes : kTryBytes)
		{
			bool ok = true;
			for (int s = 0; s < kSlots && ok; ++s)
			{
				for (int c = 0; c < kChannels && ok; ++c)
				{
					if (cudaHostAlloc(&slab[s][c], try_bytes, cudaHostAllocDefault) != cudaSuccess)
					{
						cudaGetLastError();
						slab[s][c] = nullptr;
						ok = false;
					}
				}
			}
			if (ok)
			{
				slab_bytes = try_bytes;
				initialized = true;
				return true;
			}
			for (int s = 0; s < kSlots; ++s)
			{
				for (int c = 0; c < kChannels; ++c)
				{
					if (slab[s][c] != nullptr)
					{
						cudaFreeHost(slab[s][c]);
						slab[s][c] = nullptr;
					}
				}
			}
			cudaGetLastError();
		}

		destroyUnlocked();
		dev_id = cur_dev;
		alloc_failed = true;
		return false;
	}

	~DeviceSlabRing()
	{
		destroyUnlocked();
	}
};

inline DeviceSlabRing &ringForDevice(int dev_id)
{
	static DeviceSlabRing rings[kMaxDevices];
	return rings[dev_id];
}

template <typename T>
inline bool pipelinedDownload(
	int dev_id,
	const T *d_real,
	const T *d_imag,
	const T *d_weight,
	T *h_real,
	T *h_imag,
	T *h_weight,
	size_t dev_voxels)
{
	if (dev_voxels == 0)
		return true;
	if (dev_id < 0 || dev_id >= kMaxDevices)
		return false;

	DeviceSlabRing &ring = ringForDevice(dev_id);
	std::lock_guard<std::mutex> lock(ring.mtx);
	if (!ring.ensureUnlocked(dev_id))
		return false;

	const size_t max_slab_elems = ring.slab_bytes / sizeof(T);
	if (max_slab_elems == 0)
		return false;

	// For medium volumes (2 MiB..32 MiB/channel), split into 2 slabs so DMA overlaps OpenMP unpack;
	// for large volumes (>32 MiB/channel), stream full max_slab_elems (32 MiB) slabs.
	const size_t min_split_elems = (2ULL * 1024ULL * 1024ULL) / sizeof(T);
	size_t slab_elems = max_slab_elems;
	if (dev_voxels > min_split_elems && dev_voxels <= max_slab_elems)
		slab_elems = (dev_voxels + 1ULL) / 2ULL;

	const size_t n_slabs = (dev_voxels + slab_elems - 1ULL) / slab_elems;

	auto issueSlab = [&](size_t k) -> cudaError_t {
		const int slot = (int)(k & 1ULL);
		const size_t off = k * slab_elems;
		const size_t cnt = std::min(slab_elems, dev_voxels - off);
		const size_t bytes = cnt * sizeof(T);
		cudaError_t ce = cudaMemcpyAsync(ring.slab[slot][0], d_real + off, bytes, cudaMemcpyDeviceToHost, ring.d2h_stream);
		if (ce == cudaSuccess)
			ce = cudaMemcpyAsync(ring.slab[slot][1], d_imag + off, bytes, cudaMemcpyDeviceToHost, ring.d2h_stream);
		if (ce == cudaSuccess)
			ce = cudaMemcpyAsync(ring.slab[slot][2], d_weight + off, bytes, cudaMemcpyDeviceToHost, ring.d2h_stream);
		if (ce == cudaSuccess)
			ce = cudaEventRecord(ring.ev[slot], ring.d2h_stream);
		return ce;
	};

	cudaError_t ce = issueSlab(0);
	if (ce != cudaSuccess)
	{
		cudaStreamSynchronize(ring.d2h_stream);
		cudaGetLastError();
		return false;
	}

	for (size_t k = 0; k < n_slabs; ++k)
	{
		if (k + 1 < n_slabs)
		{
			ce = issueSlab(k + 1);
			if (ce != cudaSuccess)
			{
				cudaStreamSynchronize(ring.d2h_stream);
				cudaGetLastError();
				return false;
			}
		}

		const int slot = (int)(k & 1ULL);
		ce = cudaEventSynchronize(ring.ev[slot]);
		if (ce != cudaSuccess)
		{
			cudaStreamSynchronize(ring.d2h_stream);
			cudaGetLastError();
			return false;
		}

		const size_t off = k * slab_elems;
		const size_t cnt = std::min(slab_elems, dev_voxels - off);
		const T * __restrict__ sr = reinterpret_cast<const T *>(ring.slab[slot][0]);
		const T * __restrict__ si = reinterpret_cast<const T *>(ring.slab[slot][1]);
		const T * __restrict__ sw = reinterpret_cast<const T *>(ring.slab[slot][2]);
		T * __restrict__ dr = h_real + off;
		T * __restrict__ di = h_imag + off;
		T * __restrict__ dw = h_weight + off;

#ifdef _OPENMP
		if (cnt >= 131072ULL && !omp_in_parallel())
		{
			const int nthr = std::min(8, omp_get_max_threads());
			#pragma omp parallel num_threads(nthr)
			{
				const int tid = omp_get_thread_num();
				const int nt  = omp_get_num_threads();
				const size_t chunk = (cnt + (size_t)nt - 1ULL) / (size_t)nt;
				const size_t beg = std::min(cnt, (size_t)tid * chunk);
				const size_t end = std::min(cnt, beg + chunk);
				if (end > beg)
				{
					const size_t cbytes = (end - beg) * sizeof(T);
					std::memcpy(dr + beg, sr + beg, cbytes);
					std::memcpy(di + beg, si + beg, cbytes);
					std::memcpy(dw + beg, sw + beg, cbytes);
				}
			}
		}
		else
#endif
		{
			const size_t cbytes = cnt * sizeof(T);
			std::memcpy(dr, sr, cbytes);
			std::memcpy(di, si, cbytes);
			std::memcpy(dw, sw, cbytes);
		}
	}

	return true;
}

} // namespace bpref_pipe_d2h
#endif

size_t AccBackprojector::setMdlDim(
#ifdef _SYCL_ENABLED
			deviceStream_t dev,
#endif
			int xdim, int ydim, int zdim,
			int inity, int initz,
			int max_r, XFLOAT paddingFactor)
{
	const int eff_zdim = (zdim < 1) ? 1 : zdim;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	bpcompact::BpCompactPlan compact_plan;
	bool want_compact = false;
	if (compactAllowed && bpCompactMode() >= 1)
	{
		compact_plan = bpcompact::buildBpCompactPlan(
				xdim, ydim, eff_zdim, inity, initz, max_r, (double)paddingFactor);
		want_compact = compact_plan.eligible;
	}
	const bool compact_mode_changed = (want_compact != isCompact());
#else
	const bool compact_mode_changed = false;
#endif
	if (xdim != mdlX ||
		ydim != mdlY ||
		eff_zdim != mdlZ ||
		inity != mdlInitY ||
		initz != mdlInitZ ||
		max_r != maxR ||
		paddingFactor != padding_factor ||
		compact_mode_changed)
	{
		clear();

		mdlX = xdim;
		mdlY = ydim;
		mdlZ = eff_zdim;
		mdlXYZ = (size_t)xdim*(size_t)ydim*(size_t)mdlZ;
		mdlInitY = inity;
		mdlInitZ = initz;
		maxR = max_r;
		maxR2 = max_r*max_r;
		padding_factor = paddingFactor;

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
		if (want_compact)
		{
			const size_t planes_bytes = compact_plan.dev_planes.size() * sizeof(bpcompact::BpCompactPlane);
			if (cudaMalloc((void**)&d_compactPlanes, planes_bytes) == cudaSuccess)
			{
				if (cudaMemcpy(d_compactPlanes, compact_plan.dev_planes.data(), planes_bytes, cudaMemcpyHostToDevice) == cudaSuccess)
				{
					compactXYZ = compact_plan.compact_xyz;
					compactHostPlanes = std::move(compact_plan.host_planes);
				}
				else
				{
					cudaGetLastError();
					cudaFree(d_compactPlanes);
					d_compactPlanes = NULL;
					compactXYZ = 0;
					compactHostPlanes.clear();
				}
			}
			else
			{
				cudaGetLastError();
				d_compactPlanes = NULL;
				compactXYZ = 0;
				compactHostPlanes.clear();
			}
		}
#endif

		const size_t dev_voxels = deviceVoxelCount();

		//Allocate space for model
#ifdef _CUDA_ENABLED
		HANDLE_ERROR(cudaMalloc( (void**) &d_mdlReal,   dev_voxels * sizeof(XFLOAT)));
		HANDLE_ERROR(cudaMalloc( (void**) &d_mdlImag,   dev_voxels * sizeof(XFLOAT)));
		HANDLE_ERROR(cudaMalloc( (void**) &d_mdlWeight, dev_voxels * sizeof(XFLOAT)));
#ifndef ACC_DOUBLE_PRECISION
		{
			int dev = 0;
			if (cudaGetDevice(&dev) != cudaSuccess)
				dev = 0;
			e3inner::computeInnerDims(mdlX, mdlInitY, mdlInitZ, mdlZ, innerNrBproj, dev, innerR, innerRep, innerXYZ, mdlY);
			if (innerR > 0 && innerXYZ > 0)
			{
				const size_t inner_bytes = (size_t)innerRep * innerXYZ * sizeof(float4);
				if (cudaMalloc((void**)&d_inner, inner_bytes) != cudaSuccess)
				{
					cudaGetLastError(); // graceful disable on OOM
					d_inner = NULL;
					innerR = 0;
					innerRep = 1;
					innerXYZ = 0;
				}
			}
		}
#endif
#elif _HIP_ENABLED
		HANDLE_ERROR(hipMalloc( (void**) &d_mdlReal,   mdlXYZ * sizeof(XFLOAT)));
		HANDLE_ERROR(hipMalloc( (void**) &d_mdlImag,   mdlXYZ * sizeof(XFLOAT)));
		HANDLE_ERROR(hipMalloc( (void**) &d_mdlWeight, mdlXYZ * sizeof(XFLOAT)));
#elif _SYCL_ENABLED
		stream = dev;
		d_mdlReal   = (XFLOAT*)(stream->syclMalloc(mdlXYZ * sizeof(XFLOAT), syclMallocType::device, "d_mdlReal"));
		d_mdlImag   = (XFLOAT*)(stream->syclMalloc(mdlXYZ * sizeof(XFLOAT), syclMallocType::device, "d_mdlImag"));
		d_mdlWeight = (XFLOAT*)(stream->syclMalloc(mdlXYZ * sizeof(XFLOAT), syclMallocType::device, "d_mdlWeight"));
#else
		if (posix_memalign((void **)&d_mdlReal,   MEM_ALIGN, mdlXYZ * sizeof(XFLOAT))) CRITICAL(RAMERR);
		if (posix_memalign((void **)&d_mdlImag,   MEM_ALIGN, mdlXYZ * sizeof(XFLOAT))) CRITICAL(RAMERR);
		if (posix_memalign((void **)&d_mdlWeight, MEM_ALIGN, mdlXYZ * sizeof(XFLOAT))) CRITICAL(RAMERR);

        mutexes = new tbb::spin_mutex[mdlZ*mdlY];
#endif

		allocaton_size = dev_voxels * sizeof(XFLOAT) * 3;
	}

	return allocaton_size;
}

void AccBackprojector::initMdl()
{
#if defined DEBUG_CUDA || defined DEBUG_HIP
	if (mdlXYZ == 0)
	{
        printf("Model dimensions must be set with setMdlDim before call to initMdl.");
        CRITICAL(ERR_MDLDIM);
	}
	if (voxelCount != 0)
	{
        printf("DEBUG_ERROR: Duplicated call to model setup");
        CRITICAL(ERR_MDLSET);
	}
#endif

	//Initiate model with zeros
#ifdef _CUDA_ENABLED
	const size_t dev_voxels = deviceVoxelCount();
	DEBUG_HANDLE_ERROR(cudaMemset( d_mdlReal,   0, dev_voxels * sizeof(XFLOAT)));
	DEBUG_HANDLE_ERROR(cudaMemset( d_mdlImag,   0, dev_voxels * sizeof(XFLOAT)));
	DEBUG_HANDLE_ERROR(cudaMemset( d_mdlWeight, 0, dev_voxels * sizeof(XFLOAT)));
#ifndef ACC_DOUBLE_PRECISION
	if (d_inner != NULL && innerXYZ > 0)
		DEBUG_HANDLE_ERROR(cudaMemset(d_inner, 0, (size_t)innerRep * innerXYZ * sizeof(float4)));
#endif
#elif _HIP_ENABLED
	DEBUG_HANDLE_ERROR(hipMemset( d_mdlReal,   0, mdlXYZ * sizeof(XFLOAT)));
	DEBUG_HANDLE_ERROR(hipMemset( d_mdlImag,   0, mdlXYZ * sizeof(XFLOAT)));
	DEBUG_HANDLE_ERROR(hipMemset( d_mdlWeight, 0, mdlXYZ * sizeof(XFLOAT)));
#elif _SYCL_ENABLED
	stream->syclMemset(d_mdlReal, 0, mdlXYZ * sizeof(XFLOAT));
	stream->syclMemset(d_mdlImag, 0, mdlXYZ * sizeof(XFLOAT));
	stream->syclMemset(d_mdlWeight, 0, mdlXYZ * sizeof(XFLOAT));
	stream->waitAll();
#else
	memset(d_mdlReal,     0, mdlXYZ * sizeof(XFLOAT));
	memset(d_mdlImag,     0, mdlXYZ * sizeof(XFLOAT));
	memset(d_mdlWeight,   0, mdlXYZ * sizeof(XFLOAT));
#endif

    voxelCount = mdlXYZ;
}

void AccBackprojector::resetMdl()
{
	if (mdlXYZ == 0 || d_mdlReal == NULL)
		return;
#ifdef _CUDA_ENABLED
	const size_t dev_voxels = deviceVoxelCount();
	DEBUG_HANDLE_ERROR(cudaMemsetAsync(d_mdlReal,   0, dev_voxels * sizeof(XFLOAT), stream));
	DEBUG_HANDLE_ERROR(cudaMemsetAsync(d_mdlImag,   0, dev_voxels * sizeof(XFLOAT), stream));
	DEBUG_HANDLE_ERROR(cudaMemsetAsync(d_mdlWeight, 0, dev_voxels * sizeof(XFLOAT), stream));
#ifndef ACC_DOUBLE_PRECISION
	if (d_inner != NULL && innerXYZ > 0)
		DEBUG_HANDLE_ERROR(cudaMemsetAsync(d_inner, 0, (size_t)innerRep * innerXYZ * sizeof(float4), stream));
#endif
#elif _HIP_ENABLED
	DEBUG_HANDLE_ERROR(hipMemsetAsync(d_mdlReal,   0, mdlXYZ * sizeof(XFLOAT), stream));
	DEBUG_HANDLE_ERROR(hipMemsetAsync(d_mdlImag,   0, mdlXYZ * sizeof(XFLOAT), stream));
	DEBUG_HANDLE_ERROR(hipMemsetAsync(d_mdlWeight, 0, mdlXYZ * sizeof(XFLOAT), stream));
#elif _SYCL_ENABLED
	stream->syclMemset(d_mdlReal, 0, mdlXYZ * sizeof(XFLOAT));
	stream->syclMemset(d_mdlImag, 0, mdlXYZ * sizeof(XFLOAT));
	stream->syclMemset(d_mdlWeight, 0, mdlXYZ * sizeof(XFLOAT));
	stream->waitAll();
#else
	memset(d_mdlReal,   0, mdlXYZ * sizeof(XFLOAT));
	memset(d_mdlImag,   0, mdlXYZ * sizeof(XFLOAT));
	memset(d_mdlWeight, 0, mdlXYZ * sizeof(XFLOAT));
#endif
	voxelCount = mdlXYZ;
}


void AccBackprojector::flushInnerToMdl()
{
#ifdef _CUDA_ENABLED
#ifndef ACC_DOUBLE_PRECISION
	if (d_inner != NULL && innerR > 0 && innerXYZ > 0)
	{
		DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream));
		DEBUG_HANDLE_ERROR(cudaDeviceSynchronize());
		DEBUG_HANDLE_ERROR(e3inner::launchFlushInnerToMdl(
				d_inner, innerR, innerRep, innerXYZ,
				d_mdlReal, d_mdlImag, d_mdlWeight,
				(size_t)mdlX, (size_t)mdlX * (size_t)mdlY,
				mdlInitY, mdlInitZ, stream, d_compactPlanes));
		DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream));
	}
#endif
#endif
}

void AccBackprojector::getDeviceMdlData(XFLOAT *r, XFLOAT *i, XFLOAT * w)
{
#ifdef _CUDA_ENABLED
	const int pipe_mode = bpref_pipe_d2h::mode();
	const size_t dev_voxels = deviceVoxelCount();

	if (pipe_mode == 0)
	{
		DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream)); //Make sure to wait for remaining kernel executions
#ifndef ACC_DOUBLE_PRECISION
		if (d_inner != NULL && innerR > 0 && innerXYZ > 0)
		{
			// Legacy stock-parity path: flush inner accumulator before direct D2H
			DEBUG_HANDLE_ERROR(cudaDeviceSynchronize());
			DEBUG_HANDLE_ERROR(e3inner::launchFlushInnerToMdl(
					d_inner, innerR, innerRep, innerXYZ,
					d_mdlReal, d_mdlImag, d_mdlWeight,
					(size_t)mdlX, (size_t)mdlX * (size_t)mdlY,
					mdlInitY, mdlInitZ, stream, d_compactPlanes));
		}
#endif
		if (dev_voxels == 0)
			return;
		DEBUG_HANDLE_ERROR(cudaMemcpyAsync( r, d_mdlReal,   dev_voxels * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream));
		DEBUG_HANDLE_ERROR(cudaMemcpyAsync( i, d_mdlImag,   dev_voxels * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream));
		DEBUG_HANDLE_ERROR(cudaMemcpyAsync( w, d_mdlWeight, dev_voxels * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream));

		DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream)); //Wait for copy
		return;
	}

	// SPA-2 pipelined path: synchronize only the relevant stream once (no redundant per-volume cudaDeviceSynchronize()).
	// Caller precondition: all concurrent backproject streams for this device must already be synchronized
	// (e.g. via bundle->syncAllBackprojects()) before calling getDeviceMdlData().
#ifndef ACC_DOUBLE_PRECISION
	if (d_inner != NULL && innerR > 0 && innerXYZ > 0)
	{
		DEBUG_HANDLE_ERROR(e3inner::launchFlushInnerToMdl(
				d_inner, innerR, innerRep, innerXYZ,
				d_mdlReal, d_mdlImag, d_mdlWeight,
				(size_t)mdlX, (size_t)mdlX * (size_t)mdlY,
				mdlInitY, mdlInitZ, stream, d_compactPlanes));
	}
#endif
	DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream));
	if (dev_voxels == 0)
		return;

	int cur_dev = 0;
	if (cudaGetDevice(&cur_dev) != cudaSuccess)
	{
		cudaGetLastError();
		cur_dev = -1;
	}

	const bool used_pipe = bpref_pipe_d2h::pipelinedDownload<XFLOAT>(
			cur_dev, d_mdlReal, d_mdlImag, d_mdlWeight, r, i, w, dev_voxels);
	if (!used_pipe)
	{
		// Graceful fallback to synchronous direct D2H if pinned slab ring allocation failed
		DEBUG_HANDLE_ERROR(cudaMemcpyAsync( r, d_mdlReal,   dev_voxels * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream));
		DEBUG_HANDLE_ERROR(cudaMemcpyAsync( i, d_mdlImag,   dev_voxels * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream));
		DEBUG_HANDLE_ERROR(cudaMemcpyAsync( w, d_mdlWeight, dev_voxels * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream));
		DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream));
	}

	if (pipe_mode == 2)
	{
		std::vector<XFLOAT> ref_r(dev_voxels), ref_i(dev_voxels), ref_w(dev_voxels);
		DEBUG_HANDLE_ERROR(cudaMemcpyAsync(ref_r.data(), d_mdlReal,   dev_voxels * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream));
		DEBUG_HANDLE_ERROR(cudaMemcpyAsync(ref_i.data(), d_mdlImag,   dev_voxels * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream));
		DEBUG_HANDLE_ERROR(cudaMemcpyAsync(ref_w.data(), d_mdlWeight, dev_voxels * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream));
		DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream));

		double max_abs = 0.0;
		size_t bad_finite = 0;
		size_t first_bad_idx = 0;
		bool found_bad = false;
		for (size_t idx = 0; idx < dev_voxels; ++idx)
		{
			const double pr = (double)r[idx], pi = (double)i[idx], pw = (double)w[idx];
			const double rr = (double)ref_r[idx], ri = (double)ref_i[idx], rw = (double)ref_w[idx];
			if (!std::isfinite(pr) || !std::isfinite(pi) || !std::isfinite(pw) ||
			    !std::isfinite(rr) || !std::isfinite(ri) || !std::isfinite(rw))
			{
				if (!found_bad) { first_bad_idx = idx; found_bad = true; }
				bad_finite++;
				continue;
			}
			const double dr = std::fabs(pr - rr);
			const double di = std::fabs(pi - ri);
			const double dw = std::fabs(pw - rw);
			const double dm = std::max(dr, std::max(di, dw));
			if (dm > max_abs)
			{
				max_abs = dm;
				if (!found_bad && dm > 0.0) { first_bad_idx = idx; found_bad = true; }
			}
		}
		if (bad_finite > 0 || max_abs > 0.0 || !std::isfinite(max_abs))
		{
			REPORT_ERROR("RELION_BPREF_PIPE_D2H=2 self-check FAILED: max_abs=" +
			             std::to_string(max_abs) + " bad_finite=" + std::to_string(bad_finite) +
			             " first_idx=" + std::to_string(first_bad_idx) +
			             " dev_voxels=" + std::to_string(dev_voxels));
		}
	}
#else
	getMdlData(r, i, w);
#endif
}

void AccBackprojector::getMdlData(XFLOAT *r, XFLOAT *i, XFLOAT * w)
{
#ifdef _CUDA_ENABLED
#ifndef ACC_DOUBLE_PRECISION
	if (isCompact())
	{
		std::vector<XFLOAT> cr(compactXYZ), ci(compactXYZ), cw(compactXYZ);
		getDeviceMdlData(cr.data(), ci.data(), cw.data());
		bpcompact::expandCompactToDense(
				cr.data(), ci.data(), cw.data(),
				r, i, w,
				mdlX, mdlY, mdlZ,
				compactHostPlanes);
		return;
	}
#endif
	getDeviceMdlData(r, i, w);
#elif _HIP_ENABLED
	DEBUG_HANDLE_ERROR(hipStreamSynchronize(stream)); //Make sure to wait for remaining kernel executions

	DEBUG_HANDLE_ERROR(hipMemcpyAsync( r, d_mdlReal,   mdlXYZ * sizeof(XFLOAT), hipMemcpyDeviceToHost, stream));
	DEBUG_HANDLE_ERROR(hipMemcpyAsync( i, d_mdlImag,   mdlXYZ * sizeof(XFLOAT), hipMemcpyDeviceToHost, stream));
	DEBUG_HANDLE_ERROR(hipMemcpyAsync( w, d_mdlWeight, mdlXYZ * sizeof(XFLOAT), hipMemcpyDeviceToHost, stream));

	DEBUG_HANDLE_ERROR(hipStreamSynchronize(stream)); //Wait for copy
#elif _SYCL_ENABLED
	stream->waitAll();
	stream->syclMemcpy(r, d_mdlReal, mdlXYZ * sizeof(XFLOAT));
	stream->syclMemcpy(i, d_mdlImag, mdlXYZ * sizeof(XFLOAT));
	stream->syclMemcpy(w, d_mdlWeight, mdlXYZ * sizeof(XFLOAT));
	stream->waitAll();
#else
	memcpy(r, d_mdlReal,   mdlXYZ * sizeof(XFLOAT));
	memcpy(i, d_mdlImag,   mdlXYZ * sizeof(XFLOAT));
	memcpy(w, d_mdlWeight, mdlXYZ * sizeof(XFLOAT));
#endif
}

void AccBackprojector::getMdlDataPtrs(XFLOAT *& r, XFLOAT *& i, XFLOAT *& w)
{
#ifdef ALTCPU
	r = d_mdlReal;
	i = d_mdlImag;
	w = d_mdlWeight;
#endif
}

void AccBackprojector::clear()
{
	mdlX = 0;
	mdlY = 0;
	mdlZ = 0;
	mdlXYZ = 0;
	mdlInitY = 0;
	mdlInitZ = 0;
	maxR = 0;
	maxR2 = 0;
	padding_factor = 0;
	allocaton_size = 0;
	voxelCount = 0;

	if (d_mdlReal != NULL)
	{
#ifdef _CUDA_ENABLED
		DEBUG_HANDLE_ERROR(cudaFree(d_mdlReal));
		DEBUG_HANDLE_ERROR(cudaFree(d_mdlImag));
		DEBUG_HANDLE_ERROR(cudaFree(d_mdlWeight));
#elif _HIP_ENABLED
		DEBUG_HANDLE_ERROR(hipFree(d_mdlReal));
		DEBUG_HANDLE_ERROR(hipFree(d_mdlImag));
		DEBUG_HANDLE_ERROR(hipFree(d_mdlWeight));
#elif _SYCL_ENABLED
		stream->waitAll();
		stream->syclFree(d_mdlReal);
		stream->syclFree(d_mdlImag);
		stream->syclFree(d_mdlWeight);
#else
		free(d_mdlReal);
		free(d_mdlImag);
		free(d_mdlWeight);
		delete [] mutexes;
		mutexes = NULL;
#endif

		d_mdlReal = d_mdlImag = d_mdlWeight = NULL;
	}
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	if (d_inner != NULL)
	{
		DEBUG_HANDLE_ERROR(cudaFree(d_inner));
		d_inner = NULL;
	}
	innerR = 0;
	innerRep = 1;
	innerXYZ = 0;
	if (d_compactPlanes != NULL)
	{
		DEBUG_HANDLE_ERROR(cudaFree(d_compactPlanes));
		d_compactPlanes = NULL;
	}
	compactXYZ = 0;
	compactHostPlanes.clear();
#endif
}

AccBackprojector::~AccBackprojector()
{
	clear();
}
