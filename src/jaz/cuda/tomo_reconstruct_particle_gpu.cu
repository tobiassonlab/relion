#include "tomo_reconstruct_particle_gpu.h"

#ifdef _CUDA_ENABLED

#include <cuda_runtime.h>
#include <cufft.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <type_traits>
#include <vector>

#include <src/ctf.h>
#include <src/error.h>
#include <src/jaz/cuda/tomo_gpu_common.h>
#include <src/jaz/gravis/t2Vector.h>
#include <src/jaz/gravis/t3Matrix.h>
#include <src/jaz/gravis/t3Vector.h>
#include <src/jaz/gravis/t4Matrix.h>
#include <src/jaz/optics/aberrations_cache.h>
#include <src/jaz/tomography/particle_set.h>
#include <src/jaz/tomography/tomogram.h>

static_assert(sizeof(dComplex) == sizeof(cuDoubleComplex), "dComplex must match cuDoubleComplex layout");
static_assert(sizeof(fComplex) == sizeof(cuComplex), "fComplex must match cuComplex layout");

namespace relion_tomo
{

namespace
{

constexpr double kPi = 3.14159265358979323846;

// Extract/crop 2D-grid + FP64 LUT optimization toggle:
// 0 = legacy 1D kernel (forced under RELION_STOCK_PARITY=1)
// 1 = optimized 2D-grid + FP64 LUT (default)
// 2 = run optimized and verify against legacy kernel on scratch buffer
inline int reconPartExtractOptMode()
{
	static const int mode = parseToggleEnv("RELION_TOMO_RECON_PART_EXTRACT_OPT", 1);
	return mode;
}

inline bool checkCudaOk(cudaError_t err, const char* what, bool verbose)
{
	if (err == cudaSuccess) return true;
	cudaGetLastError();
	if (verbose)
	{
		std::cerr << "WARNING: relion_tomo_reconstruct_particle GPU: " << what
		          << " failed (" << cudaGetErrorString(err) << "); falling back to CPU." << std::endl;
	}
	return false;
}

inline bool checkCufftOk(cufftResult res, const char* what, bool verbose)
{
	if (res == CUFFT_SUCCESS) return true;
	if (verbose)
	{
		std::cerr << "WARNING: relion_tomo_reconstruct_particle GPU: " << what
		          << " failed (cuFFT status " << static_cast<int>(res) << "); falling back to CPU." << std::endl;
	}
	return false;
}

template <typename T>
inline void safeCudaFree(T*& ptr)
{
	if (ptr != nullptr)
	{
		cudaFree(ptr);
		ptr = nullptr;
	}
}

__device__ inline double atomicAddDouble(double* addr, double val)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600)
	return atomicAdd(addr, val);
#else
	unsigned long long int* addr_ull = reinterpret_cast<unsigned long long int*>(addr);
	unsigned long long int old = *addr_ull;
	unsigned long long int assumed;
	do
	{
		assumed = old;
		const double updated = __longlong_as_double(assumed) + val;
		old = atomicCAS(addr_ull, assumed, __double_as_longlong(updated));
	} while (assumed != old);
	return __longlong_as_double(old);
#endif
}

// Per-slice metadata for extraction, shift, CTF, aberrations, and whitening
struct GpuSliceMeta
{
	int frame;
	int origin_x;
	int origin_y;
	int og;
	int hasMag;
	int pad0;

	double posInNew_x;
	double posInNew_y;

	double K1, K2, K3, K4, K5;
	double Axx, Axy, Ayy;
	double dose, scale;
	double m00, m01, m10, m11;
};

// Lightweight FP32 pre-filter for the gather backprojection loop (16 bytes)
struct GpuSlicePrefilter
{
	float fm20;
	float fm21;
	float fm22;
	float margin;
};

// Exact FP64 3x3 projInvTransp + maxFreq for hits passing the conservative FP32 pre-filter
struct GpuSliceBackproj
{
	double m00, m01, m02;
	double m10, m11, m12;
	double m20, m21, m22;
	int maxFreq;
	int pad0;
};

// Host-side combined slice descriptor (grouped strictly per half-set)
struct HostSliceEntry
{
	GpuSliceMeta meta;
	GpuSlicePrefilter pf;
	GpuSliceBackproj bp;
};

struct SymMatDevice
{
	double r00, r01, r02;
	double r10, r11, r12;
	double r20, r21, r22;
	double t0, t1, t2;
};

// -----------------------------------------------------------------------------
// Extraction + optional circle crop + center shift kernels
// -----------------------------------------------------------------------------

__global__ void extractAndCropCenterKernel(
		const float* __restrict__ d_tomo_stack,
		int w0, int h0,
		int s02D,
		bool do_circle_crop,
		const GpuSliceMeta* __restrict__ d_meta,
		float* __restrict__ d_rs_batch)
{
	const int k = blockIdx.x;
	const int tid = threadIdx.x;
	const GpuSliceMeta m = d_meta[k];

	const int half_s = s02D / 2;
	const double mx = static_cast<double>(half_s);
	const double my = static_cast<double>(half_s);
	const double crop_rad = mx;
	const double falloff = 5.0; // EDGE_FALLOFF

	const size_t frame_off = static_cast<size_t>(m.frame) * static_cast<size_t>(w0) * static_cast<size_t>(h0);
	const size_t out_off = static_cast<size_t>(k) * static_cast<size_t>(s02D) * static_cast<size_t>(s02D);
	const int n_pix = s02D * s02D;

	double local_sum = 0.0;
	int local_cnt = 0;

	for (int idx = tid; idx < n_pix; idx += blockDim.x)
	{
		const int y_out = idx / s02D;
		const int x_out = idx - y_out * s02D;
		const int x_in = (x_out + half_s) % s02D;
		const int y_in = (y_out + half_s) % s02D;

		int sx = x_in + m.origin_x;
		int sy = y_in + m.origin_y;
		if (sx < 0) sx = 0;
		else if (sx >= w0) sx = w0 - 1;
		if (sy < 0) sy = 0;
		else if (sy >= h0) sy = h0 - 1;

		const float val = d_tomo_stack[frame_off + static_cast<size_t>(sy) * static_cast<size_t>(w0) + static_cast<size_t>(sx)];
		d_rs_batch[out_off + static_cast<size_t>(idx)] = val;

		if (do_circle_crop)
		{
			const double dx = static_cast<double>(x_in) - mx;
			const double dy = static_cast<double>(y_in) - my;
			const double r = sqrt(dx * dx + dy * dy);
			if (r > crop_rad)
			{
				local_sum += static_cast<double>(val);
				local_cnt += 1;
			}
		}
	}

	if (!do_circle_crop) return;

	__shared__ double s_sum[256];
	__shared__ int s_cnt[256];
	s_sum[tid] = local_sum;
	s_cnt[tid] = local_cnt;
	__syncthreads();

	for (int stride = 128; stride > 0; stride >>= 1)
	{
		if (tid < stride)
		{
			s_sum[tid] += s_sum[tid + stride];
			s_cnt[tid] += s_cnt[tid + stride];
		}
		__syncthreads();
	}

	const double meanOutside = (s_cnt[0] > 0) ? (s_sum[0] / static_cast<double>(s_cnt[0])) : 0.0;

	for (int idx = tid; idx < n_pix; idx += blockDim.x)
	{
		const int y_out = idx / s02D;
		const int x_out = idx - y_out * s02D;
		const int x_in = (x_out + half_s) % s02D;
		const int y_in = (y_out + half_s) % s02D;

		const double dx = static_cast<double>(x_in) - mx;
		const double dy = static_cast<double>(y_in) - my;
		const double r = sqrt(dx * dx + dy * dy);

		double c;
		if (r < crop_rad - falloff) c = 1.0;
		else if (r < crop_rad) c = 0.5 - 0.5 * cos(kPi * (crop_rad - r) / falloff);
		else c = 0.0;

		const double val = static_cast<double>(d_rs_batch[out_off + static_cast<size_t>(idx)]);
		d_rs_batch[out_off + static_cast<size_t>(idx)] = static_cast<float>(c * (val - meanOutside));
	}
}

__global__ void cropCircleInplaceCenteredKernel(
		int s02D,
		float* __restrict__ d_rs_batch)
{
	const int k = blockIdx.x;
	const int tid = threadIdx.x;

	const int half_s = s02D / 2;
	const double mx = static_cast<double>(half_s);
	const double my = static_cast<double>(half_s);
	const double crop_rad = mx;
	const double falloff = 5.0;

	const size_t out_off = static_cast<size_t>(k) * static_cast<size_t>(s02D) * static_cast<size_t>(s02D);
	const int n_pix = s02D * s02D;

	double local_sum = 0.0;
	int local_cnt = 0;

	for (int idx = tid; idx < n_pix; idx += blockDim.x)
	{
		const int y_out = idx / s02D;
		const int x_out = idx - y_out * s02D;
		const int x_in = (x_out + half_s) % s02D;
		const int y_in = (y_out + half_s) % s02D;

		const double dx = static_cast<double>(x_in) - mx;
		const double dy = static_cast<double>(y_in) - my;
		const double r = sqrt(dx * dx + dy * dy);
		if (r > crop_rad)
		{
			local_sum += static_cast<double>(d_rs_batch[out_off + static_cast<size_t>(idx)]);
			local_cnt += 1;
		}
	}

	__shared__ double s_sum[256];
	__shared__ int s_cnt[256];
	s_sum[tid] = local_sum;
	s_cnt[tid] = local_cnt;
	__syncthreads();

	for (int stride = 128; stride > 0; stride >>= 1)
	{
		if (tid < stride)
		{
			s_sum[tid] += s_sum[tid + stride];
			s_cnt[tid] += s_cnt[tid + stride];
		}
		__syncthreads();
	}

	const double meanOutside = (s_cnt[0] > 0) ? (s_sum[0] / static_cast<double>(s_cnt[0])) : 0.0;

	for (int idx = tid; idx < n_pix; idx += blockDim.x)
	{
		const int y_out = idx / s02D;
		const int x_out = idx - y_out * s02D;
		const int x_in = (x_out + half_s) % s02D;
		const int y_in = (y_out + half_s) % s02D;

		const double dx = static_cast<double>(x_in) - mx;
		const double dy = static_cast<double>(y_in) - my;
		const double r = sqrt(dx * dx + dy * dy);

		double c;
		if (r < crop_rad - falloff) c = 1.0;
		else if (r < crop_rad) c = 0.5 - 0.5 * cos(kPi * (crop_rad - r) / falloff);
		else c = 0.0;

		const double val = static_cast<double>(d_rs_batch[out_off + static_cast<size_t>(idx)]);
		d_rs_batch[out_off + static_cast<size_t>(idx)] = static_cast<float>(c * (val - meanOutside));
	}
}

// Precompute exact FP64 circle-crop LUT once per s02D:
//   -1.0 for r > crop_rad (contributes to meanOutside, written as 0.0f in Pass 2)
//    0.0 for r == crop_rad (excluded from meanOutside, written as 0.0f in Pass 2)
//    1.0 for r < crop_rad - falloff
//    0.5 - 0.5 * cos(pi * (crop_rad - r) / falloff) in transition ring
__global__ void buildCropMaskKernel(
		int s02D,
		double* __restrict__ d_crop_mask)
{
	const int x_out = blockIdx.x * blockDim.x + threadIdx.x;
	const int y_out = blockIdx.y * blockDim.y + threadIdx.y;
	if (x_out >= s02D || y_out >= s02D) return;

	const int half_s = s02D / 2;
	const int x_sum = x_out + half_s;
	const int x_in = (x_sum < s02D) ? x_sum : (x_sum - s02D);
	const int y_sum = y_out + half_s;
	const int y_in = (y_sum < s02D) ? y_sum : (y_sum - s02D);

	const double mx = static_cast<double>(half_s);
	const double my = static_cast<double>(half_s);
	const double crop_rad = mx;
	const double falloff = 5.0; // EDGE_FALLOFF

	const double dx = static_cast<double>(x_in) - mx;
	const double dy = static_cast<double>(y_in) - my;
	const double r = sqrt(dx * dx + dy * dy);

	double mask_val;
	if (r > crop_rad)
	{
		mask_val = -1.0;
	}
	else if (r < crop_rad - falloff)
	{
		mask_val = 1.0;
	}
	else if (r < crop_rad)
	{
		mask_val = 0.5 - 0.5 * cos(kPi * (crop_rad - r) / falloff);
	}
	else
	{
		mask_val = 0.0;
	}

	d_crop_mask[static_cast<size_t>(y_out) * static_cast<size_t>(s02D) + static_cast<size_t>(x_out)] = mask_val;
}

// High-occupancy 2D-grid extraction without circle crop (__ldg read -> coalesced write, branchless shift)
__global__ void extractCenter2DKernel(
		const float* __restrict__ d_tomo_stack,
		int w0, int h0,
		int s02D,
		const GpuSliceMeta* __restrict__ d_meta,
		float* __restrict__ d_rs_batch)
{
	const int x_out = blockIdx.x * blockDim.x + threadIdx.x;
	const int y_out = blockIdx.y * blockDim.y + threadIdx.y;
	const int k = blockIdx.z;
	if (x_out >= s02D || y_out >= s02D) return;

	const GpuSliceMeta m = d_meta[k];
	const int half_s = s02D / 2;
	const int x_sum = x_out + half_s;
	const int x_in = (x_sum < s02D) ? x_sum : (x_sum - s02D);
	const int y_sum = y_out + half_s;
	const int y_in = (y_sum < s02D) ? y_sum : (y_sum - s02D);

	int sx = x_in + m.origin_x;
	int sy = y_in + m.origin_y;
	sx = (sx < 0) ? 0 : ((sx >= w0) ? (w0 - 1) : sx);
	sy = (sy < 0) ? 0 : ((sy >= h0) ? (h0 - 1) : sy);

	const size_t frame_off = static_cast<size_t>(m.frame) * static_cast<size_t>(w0) * static_cast<size_t>(h0);
	const float val = __ldg(&d_tomo_stack[frame_off + static_cast<size_t>(sy) * static_cast<size_t>(w0) + static_cast<size_t>(sx)]);

	const size_t pix_idx = static_cast<size_t>(y_out) * static_cast<size_t>(s02D) + static_cast<size_t>(x_out);
	const size_t out_off = static_cast<size_t>(k) * static_cast<size_t>(s02D) * static_cast<size_t>(s02D);
	d_rs_batch[out_off + pix_idx] = val;
}

// Pass 1 (circle crop, GPU-resident stack): extract to d_rs_batch while deterministically
// block-reducing corner pixels (mask < 0.0) into indexed per-block partials.
__global__ void extractAndReduceOutside2DKernel(
		const float* __restrict__ d_tomo_stack,
		int w0, int h0,
		int s02D,
		const GpuSliceMeta* __restrict__ d_meta,
		const double* __restrict__ d_crop_mask,
		float* __restrict__ d_rs_batch,
		double* __restrict__ d_block_sum,
		int* __restrict__ d_block_cnt)
{
	const int x_out = blockIdx.x * blockDim.x + threadIdx.x;
	const int y_out = blockIdx.y * blockDim.y + threadIdx.y;
	const int k = blockIdx.z;
	const int tid = threadIdx.y * blockDim.x + threadIdx.x;

	double local_sum = 0.0;
	int local_cnt = 0;

	if (x_out < s02D && y_out < s02D)
	{
		const GpuSliceMeta m = d_meta[k];
		const int half_s = s02D / 2;
		const int x_sum = x_out + half_s;
		const int x_in = (x_sum < s02D) ? x_sum : (x_sum - s02D);
		const int y_sum = y_out + half_s;
		const int y_in = (y_sum < s02D) ? y_sum : (y_sum - s02D);

		int sx = x_in + m.origin_x;
		int sy = y_in + m.origin_y;
		sx = (sx < 0) ? 0 : ((sx >= w0) ? (w0 - 1) : sx);
		sy = (sy < 0) ? 0 : ((sy >= h0) ? (h0 - 1) : sy);

		const size_t frame_off = static_cast<size_t>(m.frame) * static_cast<size_t>(w0) * static_cast<size_t>(h0);
		const float val = __ldg(&d_tomo_stack[frame_off + static_cast<size_t>(sy) * static_cast<size_t>(w0) + static_cast<size_t>(sx)]);

		const size_t pix_idx = static_cast<size_t>(y_out) * static_cast<size_t>(s02D) + static_cast<size_t>(x_out);
		const size_t out_off = static_cast<size_t>(k) * static_cast<size_t>(s02D) * static_cast<size_t>(s02D);
		d_rs_batch[out_off + pix_idx] = val;

		if (__ldg(&d_crop_mask[pix_idx]) < 0.0)
		{
			local_sum = static_cast<double>(val);
			local_cnt = 1;
		}
	}

	__shared__ double s_sum[256];
	__shared__ int s_cnt[256];
	s_sum[tid] = local_sum;
	s_cnt[tid] = local_cnt;
	__syncthreads();

	for (int stride = 128; stride > 0; stride >>= 1)
	{
		if (tid < stride)
		{
			s_sum[tid] += s_sum[tid + stride];
			s_cnt[tid] += s_cnt[tid + stride];
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		const int blocks_per_slice = gridDim.x * gridDim.y;
		const int blk_idx = blockIdx.y * gridDim.x + blockIdx.x;
		const size_t part_idx = static_cast<size_t>(k) * static_cast<size_t>(blocks_per_slice) + static_cast<size_t>(blk_idx);
		d_block_sum[part_idx] = s_sum[0];
		d_block_cnt[part_idx] = s_cnt[0];
	}
}

// Pass 1 (circle crop, host-streamed stack already in d_rs_batch): deterministic block reduction
__global__ void reduceOutsideInplace2DKernel(
		int s02D,
		const double* __restrict__ d_crop_mask,
		const float* __restrict__ d_rs_batch,
		double* __restrict__ d_block_sum,
		int* __restrict__ d_block_cnt)
{
	const int x_out = blockIdx.x * blockDim.x + threadIdx.x;
	const int y_out = blockIdx.y * blockDim.y + threadIdx.y;
	const int k = blockIdx.z;
	const int tid = threadIdx.y * blockDim.x + threadIdx.x;

	double local_sum = 0.0;
	int local_cnt = 0;

	if (x_out < s02D && y_out < s02D)
	{
		const size_t pix_idx = static_cast<size_t>(y_out) * static_cast<size_t>(s02D) + static_cast<size_t>(x_out);
		if (__ldg(&d_crop_mask[pix_idx]) < 0.0)
		{
			const size_t out_off = static_cast<size_t>(k) * static_cast<size_t>(s02D) * static_cast<size_t>(s02D);
			local_sum = static_cast<double>(d_rs_batch[out_off + pix_idx]);
			local_cnt = 1;
		}
	}

	__shared__ double s_sum[256];
	__shared__ int s_cnt[256];
	s_sum[tid] = local_sum;
	s_cnt[tid] = local_cnt;
	__syncthreads();

	for (int stride = 128; stride > 0; stride >>= 1)
	{
		if (tid < stride)
		{
			s_sum[tid] += s_sum[tid + stride];
			s_cnt[tid] += s_cnt[tid + stride];
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		const int blocks_per_slice = gridDim.x * gridDim.y;
		const int blk_idx = blockIdx.y * gridDim.x + blockIdx.x;
		const size_t part_idx = static_cast<size_t>(k) * static_cast<size_t>(blocks_per_slice) + static_cast<size_t>(blk_idx);
		d_block_sum[part_idx] = s_sum[0];
		d_block_cnt[part_idx] = s_cnt[0];
	}
}

// Finalize per-slice meanOutside deterministically from per-block partials
__global__ void finalizeMeanOutsideKernel(
		const double* __restrict__ d_block_sum,
		const int* __restrict__ d_block_cnt,
		int blocks_per_slice,
		double* __restrict__ d_mean_outside)
{
	const int k = blockIdx.x;
	const int tid = threadIdx.x;
	const size_t base = static_cast<size_t>(k) * static_cast<size_t>(blocks_per_slice);

	double local_sum = 0.0;
	int local_cnt = 0;
	for (int b = tid; b < blocks_per_slice; b += blockDim.x)
	{
		local_sum += d_block_sum[base + static_cast<size_t>(b)];
		local_cnt += d_block_cnt[base + static_cast<size_t>(b)];
	}

	__shared__ double s_sum[256];
	__shared__ int s_cnt[256];
	s_sum[tid] = local_sum;
	s_cnt[tid] = local_cnt;
	__syncthreads();

	for (int stride = 128; stride > 0; stride >>= 1)
	{
		if (tid < stride)
		{
			s_sum[tid] += s_sum[tid + stride];
			s_cnt[tid] += s_cnt[tid + stride];
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		d_mean_outside[k] = (s_cnt[0] > 0) ? (s_sum[0] / static_cast<double>(s_cnt[0])) : 0.0;
	}
}

// Pass 2 (circle crop): apply c * (val - meanOutside) from FP64 LUT without sqrt/cos;
// writes 0.0f directly where c <= 0.0 without re-reading d_rs_batch.
__global__ void applyCropMask2DKernel(
		int s02D,
		const double* __restrict__ d_crop_mask,
		const double* __restrict__ d_mean_outside,
		float* __restrict__ d_rs_batch)
{
	const int x_out = blockIdx.x * blockDim.x + threadIdx.x;
	const int y_out = blockIdx.y * blockDim.y + threadIdx.y;
	const int k = blockIdx.z;
	if (x_out >= s02D || y_out >= s02D) return;

	const size_t pix_idx = static_cast<size_t>(y_out) * static_cast<size_t>(s02D) + static_cast<size_t>(x_out);
	const double c = __ldg(&d_crop_mask[pix_idx]);
	const size_t out_idx = static_cast<size_t>(k) * static_cast<size_t>(s02D) * static_cast<size_t>(s02D) + pix_idx;

	if (c <= 0.0)
	{
		d_rs_batch[out_idx] = 0.0f;
	}
	else
	{
		const double val = static_cast<double>(d_rs_batch[out_idx]);
		const double meanOutside = d_mean_outside[k];
		d_rs_batch[out_idx] = static_cast<float>(c * (val - meanOutside));
	}
}

// Self-check helper for RELION_TOMO_RECON_PART_EXTRACT_OPT=2:
// Computes max |a - b| in FP64 and flags any non-finite elements.
template <typename T>
__global__ void verifyBuffersMaxAbsKernel(
		const T* __restrict__ d_a,
		const T* __restrict__ d_b,
		size_t n_elems,
		double* __restrict__ d_block_max,
		int* __restrict__ d_bad_flag)
{
	const int tid = threadIdx.x;
	const size_t grid_stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
	double local_max = 0.0;
	int local_bad = 0;

	for (size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(tid);
	     idx < n_elems;
	     idx += grid_stride)
	{
		const double va = static_cast<double>(d_a[idx]);
		const double vb = static_cast<double>(d_b[idx]);
		if (!isfinite(va) || !isfinite(vb))
		{
			local_bad = 1;
		}
		else
		{
			const double diff = fabs(va - vb);
			if (diff > local_max) local_max = diff;
		}
	}

	__shared__ double s_max[256];
	__shared__ int s_bad[256];
	s_max[tid] = local_max;
	s_bad[tid] = local_bad;
	__syncthreads();

	for (int stride = 128; stride > 0; stride >>= 1)
	{
		if (tid < stride)
		{
			if (s_max[tid + stride] > s_max[tid]) s_max[tid] = s_max[tid + stride];
			s_bad[tid] |= s_bad[tid + stride];
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		d_block_max[blockIdx.x] = s_max[0];
		if (s_bad[0]) atomicExch(d_bad_flag, 1);
	}
}

// -----------------------------------------------------------------------------
// Fused post-FFT kernel:
// Fourier crop (s02D -> s, /binning) + FFT::Both norm (/s02D) +
// exact FP64 shiftStack + exact 2D CTF + doseWeights + xRanges +
// antisymmetric aberrations + optional whitening
// -----------------------------------------------------------------------------

__global__ void postFftPrepSliceKernel(
		const cuComplex* __restrict__ d_fs_raw_batch,
		int s02D, int sh0,
		int s, int sh,
		double binning,
		double binnedPixelSize,
		bool do_ctf,
		bool flip_value,
		const GpuSliceMeta* __restrict__ d_meta,
		const float* __restrict__ d_doseWeights,
		const int* __restrict__ d_xRanges,
		const float* __restrict__ d_noiseWeights,
		const double* __restrict__ d_symmetrical,
		const cuComplex* __restrict__ d_phaseShift,
		cuComplex* __restrict__ d_fs_batch,
		float* __restrict__ d_wgh_batch)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	const int k = blockIdx.z;

	if (x >= sh || y >= s) return;

	const GpuSliceMeta m = d_meta[k];

	// 1. Fourier crop + FFT::Both normalization + binning division
	const int src_y = (binning != 1.0) ? ((y < s / 2) ? y : (y - s + s02D)) : y;
	const size_t src_idx = (static_cast<size_t>(k) * static_cast<size_t>(s02D) + static_cast<size_t>(src_y))
	                     * static_cast<size_t>(sh0) + static_cast<size_t>(x);
	cuComplex v = d_fs_raw_batch[src_idx];

	const float fft_scale = static_cast<float>(s02D);
	v.x /= fft_scale;
	v.y /= fft_scale;
	if (binning != 1.0)
	{
		const float bin_f = static_cast<float>(binning);
		v.x /= bin_f;
		v.y /= bin_f;
	}

	// 2. Exact FP64 Fourier phase shift (NewStackHelper::shiftStack, centered = true)
	const int w_shift = (sh - 1) * 2;
	const double tx = m.posInNew_x - static_cast<double>(w_shift / 2);
	const double ty = m.posInNew_y - static_cast<double>(s / 2);
	const double mx = 2.0 * kPi * tx / static_cast<double>(w_shift);
	const double my = 2.0 * kPi * ty / static_cast<double>(s);
	const double yy_s = (y < s / 2) ? static_cast<double>(y) : static_cast<double>(y - s);
	const double phi = mx * static_cast<double>(x) + my * yy_s;
	double sp, cp;
	sincos(phi, &sp, &cp);
	const float zr = static_cast<float>(cp);
	const float zi = static_cast<float>(sp);
	{
		const float vr = zr * v.x - zi * v.y;
		const float vi = zr * v.y + zi * v.x;
		v.x = vr;
		v.y = vi;
	}

	// 3. Depth-adjusted 2D CTF + doseWeights + xRanges + flip_value sign
	const float sign = flip_value ? -1.0f : 1.0f;
	float wgh = 1.0f;
	const size_t frame_pix_off = (static_cast<size_t>(m.frame) * static_cast<size_t>(s) + static_cast<size_t>(y))
	                           * static_cast<size_t>(sh) + static_cast<size_t>(x);

	if (do_ctf)
	{
		const int xrng = d_xRanges[static_cast<size_t>(m.frame) * static_cast<size_t>(s) + static_cast<size_t>(y)];
		if (x < xrng)
		{
			const double xs = static_cast<double>(s) * binnedPixelSize;
			double xx = static_cast<double>(x) / xs;
			double yy = yy_s / xs;
			if (m.hasMag)
			{
				const double xd = m.m00 * xx + m.m01 * yy;
				const double yd = m.m10 * xx + m.m11 * yy;
				xx = xd;
				yy = yd;
			}
			const double u2 = xx * xx + yy * yy;
			const double u4 = u2 * u2;
			double gamma_off = 0.0;
			if (d_symmetrical != nullptr)
			{
				const size_t og_off = (static_cast<size_t>(m.og) * static_cast<size_t>(s) + static_cast<size_t>(y))
				                    * static_cast<size_t>(sh) + static_cast<size_t>(x);
				gamma_off = d_symmetrical[og_off];
			}
			const double gamma = m.K1 * (m.Axx * xx * xx + 2.0 * m.Axy * xx * yy + m.Ayy * yy * yy)
			                   + m.K2 * u4 - m.K5 - m.K3 + gamma_off;
			double retval = -sin(gamma);
			if (m.dose >= 0.0)
			{
				if (u2 > 0.0)
				{
					const double d0 = 0.245 * pow(u2, -0.8325) + 2.81;
					retval *= exp(-0.5 * m.dose / d0);
				}
			}
			else if (m.K4 != 0.0)
			{
				retval *= exp(m.K4 * u2);
			}
			retval *= m.scale;
			if (fabs(retval) < 1e-8)
			{
				retval = ((retval >= 0.0) ? 1.0 : -1.0) * 1e-8;
			}

			const float dw = d_doseWeights[frame_pix_off];
			const float c = sign * static_cast<float>(retval) * dw;
			v.x *= c;
			v.y *= c;
			wgh = c * c;
		}
		else
		{
			v.x = 0.0f;
			v.y = 0.0f;
			wgh = 0.0f;
		}
	}
	else
	{
		v.x *= sign;
		v.y *= sign;
		wgh = 1.0f;
	}

	// 4. Antisymmetrical aberrations (AberrationsCache::correctObservations: multiply by conj(phaseShift))
	if (d_phaseShift != nullptr)
	{
		const size_t og_off = (static_cast<size_t>(m.og) * static_cast<size_t>(s) + static_cast<size_t>(y))
		                    * static_cast<size_t>(sh) + static_cast<size_t>(x);
		const cuComplex r = d_phaseShift[og_off];
		const float re = v.x * r.x + v.y * r.y;
		const float im = v.y * r.x - v.x * r.y;
		v.x = re;
		v.y = im;
	}

	// 5. Optional noise whitening
	if (d_noiseWeights != nullptr)
	{
		const float nw = d_noiseWeights[frame_pix_off];
		v.x *= nw;
		v.y *= nw;
		wgh *= nw;
	}

	const size_t dst_idx = (static_cast<size_t>(k) * static_cast<size_t>(s) + static_cast<size_t>(y))
	                     * static_cast<size_t>(sh) + static_cast<size_t>(x);
	d_fs_batch[dst_idx] = v;
	d_wgh_batch[dst_idx] = wgh;
}

// -----------------------------------------------------------------------------
// Deterministic Gather-Style FP64 3D Backprojection Kernel
// Zero atomics, 100% deterministic, Z-slab safe, conservative FP32 pre-filter
// with exact FP64 geometry & FP64 accumulation.
// -----------------------------------------------------------------------------

constexpr int kGatherTileK = 256;

__global__ void backprojectGatherFP64Kernel(
		const cuComplex* __restrict__ d_fs_batch,
		const float* __restrict__ d_wgh_batch,
		const GpuSlicePrefilter* __restrict__ d_pf_batch,
		const GpuSliceBackproj* __restrict__ d_bp_batch,
		int n_slices,
		int maxFreq_batch,
		int s, int sh,
		int z0, int z_len,
		cuDoubleComplex* __restrict__ d_data,
		double* __restrict__ d_ctf)
{
	const int z_local = blockIdx.z;
	if (z_local >= z_len) return;
	const int z_global = z0 + z_local;
	const int half_s = s / 2;
	const double dzz = (z_global >= half_s) ? static_cast<double>(z_global - s) : static_cast<double>(z_global);
	const double zz2 = dzz * dzz;
	const double maxFreq_batch2 = static_cast<double>(maxFreq_batch) * static_cast<double>(maxFreq_batch);

	// Uniform block-level sphere rejection (no divergence, safe before __syncthreads)
	if (zz2 > maxFreq_batch2) return;
	const int bx0 = blockIdx.x * blockDim.x;
	const int by0 = blockIdx.y * blockDim.y;
	if (bx0 >= sh || by0 >= s) return;
	const double min_x2 = static_cast<double>(bx0) * static_cast<double>(bx0);
	double min_yy2 = 1e30;
	const int by1 = min(by0 + static_cast<int>(blockDim.y) - 1, s - 1);
	for (int yb = by0; yb <= by1; yb++)
	{
		const double yyd = (yb >= half_s) ? static_cast<double>(yb - s) : static_cast<double>(yb);
		const double y2 = yyd * yyd;
		if (y2 < min_yy2) min_yy2 = y2;
	}
	if (min_x2 + min_yy2 + zz2 > maxFreq_batch2) return;

	const int x = bx0 + threadIdx.x;
	const int y = by0 + threadIdx.y;
	const double dx = static_cast<double>(x);
	const double dyy = (y >= half_s) ? static_cast<double>(y - s) : static_cast<double>(y);
	const double r3d2 = dx * dx + dyy * dyy + zz2;
	const bool active = (x < sh && y < s && r3d2 <= maxFreq_batch2);

	const float fx = static_cast<float>(x);
	const float fyy = static_cast<float>(dyy);
	const float fzz = static_cast<float>(dzz);
	const double h2_lim = static_cast<double>(half_s + 1);
	const double wh2_lim = static_cast<double>(sh);
	const size_t slice_stride = static_cast<size_t>(s) * static_cast<size_t>(sh);

	double acc_re = 0.0;
	double acc_im = 0.0;
	double acc_ctf = 0.0;
	bool touched = false;

	__shared__ GpuSlicePrefilter s_pf[kGatherTileK];
	const int tid = threadIdx.y * blockDim.x + threadIdx.x;

	for (int tile_base = 0; tile_base < n_slices; tile_base += kGatherTileK)
	{
		const int tile_n = min(kGatherTileK, n_slices - tile_base);
		if (tid < tile_n)
		{
			s_pf[tid] = d_pf_batch[tile_base + tid];
		}
		__syncthreads();

		if (active)
		{
			for (int j = 0; j < tile_n; j++)
			{
				const GpuSlicePrefilter pf = s_pf[j];
				const float piz_f = pf.fm20 * fx + pf.fm21 * fyy + pf.fm22 * fzz;
				if (fabsf(piz_f) < pf.margin)
				{
					const int k = tile_base + j;
					const GpuSliceBackproj bp = d_bp_batch[k];
					const double mf = static_cast<double>(bp.maxFreq);
					if (bp.maxFreq >= 0 && r3d2 <= mf * mf)
					{
						const double pi_z = bp.m20 * dx + bp.m21 * dyy + bp.m22 * dzz;
						if (pi_z > -1.0 && pi_z < 1.0)
						{
							const double pi_x = bp.m00 * dx + bp.m01 * dyy + bp.m02 * dzz;
							const double pi_y = bp.m10 * dx + bp.m11 * dyy + bp.m12 * dzz;
							if (fabs(pi_x) < wh2_lim && fabs(pi_y) < h2_lim)
							{
								double xd, yd;
								bool conj_flag;
								if (pi_x >= 0.0)
								{
									xd = pi_x;
									yd = pi_y;
									conj_flag = false;
								}
								else
								{
									xd = -pi_x;
									yd = -pi_y;
									conj_flag = true;
								}

								if (yd < 0.0) yd += static_cast<double>(s);

								int x0 = static_cast<int>(xd);
								int y0 = static_cast<int>(yd);
								const double xf = xd - static_cast<double>(x0);
								const double yf = yd - static_cast<double>(y0);

								if (x0 >= sh) x0 = sh - 1;
								int x1 = x0 + 1;
								if (x1 >= sh) x1 = (sh >= 2) ? (sh - 2) : 0;

								if (y0 < 0) y0 = 0;
								else if (y0 >= s) y0 = s - 1;
								const int y1 = (y0 + 1) % s;

								const size_t base = static_cast<size_t>(k) * slice_stride;
								const size_t r0 = base + static_cast<size_t>(y0) * static_cast<size_t>(sh);
								const size_t r1 = base + static_cast<size_t>(y1) * static_cast<size_t>(sh);

								const cuComplex c00 = __ldg(&d_fs_batch[r0 + x0]);
								const cuComplex c10 = __ldg(&d_fs_batch[r0 + x1]);
								const cuComplex c01 = __ldg(&d_fs_batch[r1 + x0]);
								const cuComplex c11 = __ldg(&d_fs_batch[r1 + x1]);

								const double omxf = 1.0 - xf;
								const double omyf = 1.0 - yf;

								const double re0 = omxf * static_cast<double>(c00.x) + xf * static_cast<double>(c10.x);
								const double im0 = omxf * static_cast<double>(c00.y) + xf * static_cast<double>(c10.y);
								const double re1 = omxf * static_cast<double>(c01.x) + xf * static_cast<double>(c11.x);
								const double im1 = omxf * static_cast<double>(c01.y) + xf * static_cast<double>(c11.y);

								const double z_re = omyf * re0 + yf * re1;
								const double z_im = omyf * im0 + yf * im1;

								const float w00 = __ldg(&d_wgh_batch[r0 + x0]);
								const float w10 = __ldg(&d_wgh_batch[r0 + x1]);
								const float w01 = __ldg(&d_wgh_batch[r1 + x0]);
								const float w11 = __ldg(&d_wgh_batch[r1 + x1]);

								const double wx0 = omxf * static_cast<double>(w00) + xf * static_cast<double>(w10);
								const double wx1 = omxf * static_cast<double>(w01) + xf * static_cast<double>(w11);
								const double wgh_val = omyf * wx0 + yf * wx1;

								const double c = 1.0 - fabs(pi_z);
								acc_re += c * z_re;
								acc_im += c * (conj_flag ? -z_im : z_im);
								acc_ctf += c * wgh_val;
								touched = true;
							}
						}
					}
				}
			}
		}
		__syncthreads();
	}

	if (touched)
	{
		const size_t out_idx = (static_cast<size_t>(z_local) * static_cast<size_t>(s) + static_cast<size_t>(y))
		                     * static_cast<size_t>(sh) + static_cast<size_t>(x);
		d_data[out_idx].x += acc_re;
		d_data[out_idx].y += acc_im;
		d_ctf[out_idx] += acc_ctf;
	}
}

// -----------------------------------------------------------------------------
// Exact Analytical Dominant-Axis Plane-Slab FP64 3D Backprojection Kernel
// O(b^2 * N_slices) complexity: evaluates the exact same (x, y, z) voxel set,
// projInvTransp geometry, bilinear pull interpolation, and linear |pi_z| weight
// as FourierBackprojection::backprojectSlice_backward, reducing inner-loop checks
// by ~160x at b = 512 while remaining Z-slab safe and strictly half-set isolated.
// -----------------------------------------------------------------------------

__device__ inline void evalAndDepositVoxelFP64(
		const cuComplex* __restrict__ d_fs_batch,
		const float* __restrict__ d_wgh_batch,
		const GpuSliceBackproj& bp,
		int k,
		int s, int sh,
		int z0, int z_len,
		int x, int y, int z,
		int yy, int zz,
		cuDoubleComplex* __restrict__ d_data,
		double* __restrict__ d_ctf)
{
	if (z < z0 || z >= z0 + z_len) return;
	const double dx = static_cast<double>(x);
	const double dyy = static_cast<double>(yy);
	const double dzz = static_cast<double>(zz);
	const double mf = static_cast<double>(bp.maxFreq);
	if (dx * dx + dyy * dyy + dzz * dzz > mf * mf) return;

	const double pi_z = bp.m20 * dx + bp.m21 * dyy + bp.m22 * dzz;
	if (!(pi_z > -1.0 && pi_z < 1.0)) return;

	const double pi_x = bp.m00 * dx + bp.m01 * dyy + bp.m02 * dzz;
	const double pi_y = bp.m10 * dx + bp.m11 * dyy + bp.m12 * dzz;
	const double wh2_lim = static_cast<double>(sh);
	const double h2_lim = static_cast<double>(s / 2 + 1);
	if (!(fabs(pi_x) < wh2_lim && fabs(pi_y) < h2_lim)) return;

	double xd, yd;
	bool conj_flag;
	if (pi_x >= 0.0)
	{
		xd = pi_x;
		yd = pi_y;
		conj_flag = false;
	}
	else
	{
		xd = -pi_x;
		yd = -pi_y;
		conj_flag = true;
	}

	if (yd < 0.0) yd += static_cast<double>(s);

	int x0 = static_cast<int>(xd);
	int y0 = static_cast<int>(yd);
	const double xf = xd - static_cast<double>(x0);
	const double yf = yd - static_cast<double>(y0);

	if (x0 >= sh) x0 = sh - 1;
	int x1 = x0 + 1;
	if (x1 >= sh) x1 = (sh >= 2) ? (sh - 2) : 0;

	if (y0 < 0) y0 = 0;
	else if (y0 >= s) y0 = s - 1;
	const int y1 = (y0 + 1) % s;

	const size_t slice_stride = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t base = static_cast<size_t>(k) * slice_stride;
	const size_t r0 = base + static_cast<size_t>(y0) * static_cast<size_t>(sh);
	const size_t r1 = base + static_cast<size_t>(y1) * static_cast<size_t>(sh);

	const cuComplex c00 = __ldg(&d_fs_batch[r0 + x0]);
	const cuComplex c10 = __ldg(&d_fs_batch[r0 + x1]);
	const cuComplex c01 = __ldg(&d_fs_batch[r1 + x0]);
	const cuComplex c11 = __ldg(&d_fs_batch[r1 + x1]);

	const double omxf = 1.0 - xf;
	const double omyf = 1.0 - yf;

	const double re0 = omxf * static_cast<double>(c00.x) + xf * static_cast<double>(c10.x);
	const double im0 = omxf * static_cast<double>(c00.y) + xf * static_cast<double>(c10.y);
	const double re1 = omxf * static_cast<double>(c01.x) + xf * static_cast<double>(c11.x);
	const double im1 = omxf * static_cast<double>(c01.y) + xf * static_cast<double>(c11.y);

	const double z_re = omyf * re0 + yf * re1;
	const double z_im = omyf * im0 + yf * im1;

	const float w00 = __ldg(&d_wgh_batch[r0 + x0]);
	const float w10 = __ldg(&d_wgh_batch[r0 + x1]);
	const float w01 = __ldg(&d_wgh_batch[r1 + x0]);
	const float w11 = __ldg(&d_wgh_batch[r1 + x1]);

	const double wx0 = omxf * static_cast<double>(w00) + xf * static_cast<double>(w10);
	const double wx1 = omxf * static_cast<double>(w01) + xf * static_cast<double>(w11);
	const double wgh_val = omyf * wx0 + yf * wx1;

	const double c = 1.0 - fabs(pi_z);
	const size_t out_idx = (static_cast<size_t>(z - z0) * static_cast<size_t>(s) + static_cast<size_t>(y))
	                     * static_cast<size_t>(sh) + static_cast<size_t>(x);
	atomicAddDouble(&d_data[out_idx].x, c * z_re);
	atomicAddDouble(&d_data[out_idx].y, c * (conj_flag ? -z_im : z_im));
	atomicAddDouble(&d_ctf[out_idx], c * wgh_val);
}

__global__ void backprojectExactPlaneFP64Kernel(
		const cuComplex* __restrict__ d_fs_batch,
		const float* __restrict__ d_wgh_batch,
		const GpuSliceBackproj* __restrict__ d_bp_batch,
		int s, int sh,
		int z0, int z_len,
		cuDoubleComplex* __restrict__ d_data,
		double* __restrict__ d_ctf)
{
	const int k = blockIdx.z;
	const GpuSliceBackproj bp = d_bp_batch[k];
	if (bp.maxFreq < 0) return;

	const int half_s = s / 2;
	const int coord_min = half_s - s;
	const int coord_max = half_s - 1;
	const int Rk = min(bp.maxFreq, s - half_s);
	const int Wk = 2 * Rk + 1;
	const double mf2 = static_cast<double>(bp.maxFreq) * static_cast<double>(bp.maxFreq);

	const int bx0 = blockIdx.x * blockDim.x;
	const int by0 = blockIdx.y * blockDim.y;
	if (by0 >= Wk) return;

	const double ax = fabs(bp.m20);
	const double ay = fabs(bp.m21);
	const double az = fabs(bp.m22);

	const int u = bx0 + threadIdx.x;
	const int v = by0 + threadIdx.y;

	if (ax >= ay && ax >= az)
	{
		if (bx0 >= Wk) return;
		const int u0 = bx0 - Rk;
		const int u1 = u0 + static_cast<int>(blockDim.x) - 1;
		const int min_ay = (u0 <= 0 && u1 >= 0) ? 0 : min(abs(u0), abs(u1));
		const int v0 = by0 - Rk;
		const int v1 = v0 + static_cast<int>(blockDim.y) - 1;
		const int min_az = (v0 <= 0 && v1 >= 0) ? 0 : min(abs(v0), abs(v1));
		if (static_cast<double>(min_ay) * min_ay + static_cast<double>(min_az) * min_az > mf2) return;

		if (u >= Wk || v >= Wk) return;
		const int yy = u - Rk;
		const int zz = v - Rk;
		if (yy < coord_min || yy > coord_max || zz < coord_min || zz > coord_max) return;
		const int z = (zz < 0) ? (zz + s) : zz;
		if (z < z0 || z >= z0 + z_len) return;
		if (static_cast<double>(yy) * yy + static_cast<double>(zz) * zz > mf2) return;

		const double base = bp.m21 * static_cast<double>(yy) + bp.m22 * static_cast<double>(zz);
		const double a0 = (-base - 1.0) / bp.m20;
		const double a1 = (-base + 1.0) / bp.m20;
		double lo_d = ((a0 < a1) ? a0 : a1) - 1e-9;
		double hi_d = ((a0 < a1) ? a1 : a0) + 1e-9;
		if (hi_d < -1.0 || lo_d > static_cast<double>(sh)) return;
		lo_d = fmax(lo_d, 0.0);
		hi_d = fmin(hi_d, static_cast<double>(sh - 1));
		const int x_lo = max(0, static_cast<int>(floor(lo_d)));
		const int x_hi = min(sh - 1, static_cast<int>(ceil(hi_d)));
		const int y = (yy < 0) ? (yy + s) : yy;
		for (int x = x_lo; x <= x_hi; x++)
		{
			evalAndDepositVoxelFP64(
					d_fs_batch, d_wgh_batch, bp, k, s, sh, z0, z_len,
					x, y, z, yy, zz, d_data, d_ctf);
		}
	}
	else if (ay >= az)
	{
		if (bx0 >= sh || bx0 > bp.maxFreq) return;
		const int v0 = by0 - Rk;
		const int v1 = v0 + static_cast<int>(blockDim.y) - 1;
		const int min_az = (v0 <= 0 && v1 >= 0) ? 0 : min(abs(v0), abs(v1));
		if (static_cast<double>(bx0) * bx0 + static_cast<double>(min_az) * min_az > mf2) return;

		const int x = u;
		if (x >= sh || x > bp.maxFreq || v >= Wk) return;
		const int zz = v - Rk;
		if (zz < coord_min || zz > coord_max) return;
		const int z = (zz < 0) ? (zz + s) : zz;
		if (z < z0 || z >= z0 + z_len) return;
		if (static_cast<double>(x) * x + static_cast<double>(zz) * zz > mf2) return;

		const double base = bp.m20 * static_cast<double>(x) + bp.m22 * static_cast<double>(zz);
		const double a0 = (-base - 1.0) / bp.m21;
		const double a1 = (-base + 1.0) / bp.m21;
		double lo_d = ((a0 < a1) ? a0 : a1) - 1e-9;
		double hi_d = ((a0 < a1) ? a1 : a0) + 1e-9;
		if (hi_d < static_cast<double>(coord_min) - 1.0 || lo_d > static_cast<double>(coord_max) + 1.0) return;
		lo_d = fmax(lo_d, static_cast<double>(coord_min));
		hi_d = fmin(hi_d, static_cast<double>(coord_max));
		const int yy_lo = max(coord_min, static_cast<int>(floor(lo_d)));
		const int yy_hi = min(coord_max, static_cast<int>(ceil(hi_d)));
		for (int yy = yy_lo; yy <= yy_hi; yy++)
		{
			const int y = (yy < 0) ? (yy + s) : yy;
			evalAndDepositVoxelFP64(
					d_fs_batch, d_wgh_batch, bp, k, s, sh, z0, z_len,
					x, y, z, yy, zz, d_data, d_ctf);
		}
	}
	else
	{
		if (bx0 >= sh || bx0 > bp.maxFreq) return;
		const int v0 = by0 - Rk;
		const int v1 = v0 + static_cast<int>(blockDim.y) - 1;
		const int min_ay = (v0 <= 0 && v1 >= 0) ? 0 : min(abs(v0), abs(v1));
		if (static_cast<double>(bx0) * bx0 + static_cast<double>(min_ay) * min_ay > mf2) return;

		const int x = u;
		if (x >= sh || x > bp.maxFreq || v >= Wk) return;
		const int yy = v - Rk;
		if (yy < coord_min || yy > coord_max) return;
		if (static_cast<double>(x) * x + static_cast<double>(yy) * yy > mf2) return;

		const double base = bp.m20 * static_cast<double>(x) + bp.m21 * static_cast<double>(yy);
		const double a0 = (-base - 1.0) / bp.m22;
		const double a1 = (-base + 1.0) / bp.m22;
		double lo_d = ((a0 < a1) ? a0 : a1) - 1e-9;
		double hi_d = ((a0 < a1) ? a1 : a0) + 1e-9;
		if (hi_d < static_cast<double>(coord_min) - 1.0 || lo_d > static_cast<double>(coord_max) + 1.0) return;
		lo_d = fmax(lo_d, static_cast<double>(coord_min));
		hi_d = fmin(hi_d, static_cast<double>(coord_max));
		const int zz_lo = max(coord_min, static_cast<int>(floor(lo_d)));
		const int zz_hi = min(coord_max, static_cast<int>(ceil(hi_d)));
		const int y = (yy < 0) ? (yy + s) : yy;
		for (int zz = zz_lo; zz <= zz_hi; zz++)
		{
			const int z = (zz < 0) ? (zz + s) : zz;
			if (z < z0 || z >= z0 + z_len) continue;
			evalAndDepositVoxelFP64(
					d_fs_batch, d_wgh_batch, bp, k, s, sh, z0, z_len,
					x, y, z, yy, zz, d_data, d_ctf);
		}
	}
}

// -----------------------------------------------------------------------------
// Rank-0 FP64 Finalise Kernels
// -----------------------------------------------------------------------------

__global__ void symmetriseFSComplexKernel(
		const cuDoubleComplex* __restrict__ d_in,
		cuDoubleComplex* __restrict__ d_out,
		const SymMatDevice* __restrict__ d_mats,
		int sc,
		int w, int wh, int h, int d)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	const int z = blockIdx.z;
	if (x >= wh || y >= h || z >= d) return;

	const double xx = static_cast<double>(x);
	const double yy = (y < h / 2) ? static_cast<double>(y) : static_cast<double>(y - h);
	const double zz = (z < d / 2) ? static_cast<double>(z) : static_cast<double>(z - d);

	const size_t self_idx = (static_cast<size_t>(z) * static_cast<size_t>(h) + static_cast<size_t>(y))
	                      * static_cast<size_t>(wh) + static_cast<size_t>(x);
	double acc_re = d_in[self_idx].x;
	double acc_im = d_in[self_idx].y;

	const double inv_w = 1.0 / static_cast<double>(w);
	const double inv_h = 1.0 / static_cast<double>(h);
	const double inv_d = 1.0 / static_cast<double>(d);

	for (int sym = 0; sym < sc; sym++)
	{
		const SymMatDevice M = d_mats[sym];
		const double px = M.r00 * xx + M.r01 * yy + M.r02 * zz;
		const double py = M.r10 * xx + M.r11 * yy + M.r12 * zz;
		const double pz = M.r20 * xx + M.r21 * yy + M.r22 * zz;

		double xd, yd, zd;
		bool conj_flag;
		if (px > 0.0)
		{
			xd = px; yd = py; zd = pz; conj_flag = false;
		}
		else
		{
			xd = -px; yd = -py; zd = -pz; conj_flag = true;
		}

		if (yd < 0.0) yd += static_cast<double>(h);
		if (zd < 0.0) zd += static_cast<double>(d);

		int x0 = static_cast<int>(xd);
		int y0 = static_cast<int>(yd);
		int z0 = static_cast<int>(zd);
		const double xf = xd - static_cast<double>(x0);
		const double yf = yd - static_cast<double>(y0);
		const double zf = zd - static_cast<double>(z0);

		if (x0 >= wh) x0 = wh - 1;
		int x1 = x0 + 1;
		if (x1 >= wh) x1 = (wh >= 2) ? (wh - 2) : 0;

		if (y0 < 0) y0 = 0;
		else if (y0 >= h) y0 = h - 1;
		const int y1 = (y0 + 1) % h;

		if (z0 < 0) z0 = 0;
		else if (z0 >= d) z0 = d - 1;
		const int z1 = (z0 + 1) % d;

		const size_t s00 = (static_cast<size_t>(z0) * static_cast<size_t>(h) + static_cast<size_t>(y0)) * static_cast<size_t>(wh);
		const size_t s10 = (static_cast<size_t>(z0) * static_cast<size_t>(h) + static_cast<size_t>(y1)) * static_cast<size_t>(wh);
		const size_t s01 = (static_cast<size_t>(z1) * static_cast<size_t>(h) + static_cast<size_t>(y0)) * static_cast<size_t>(wh);
		const size_t s11 = (static_cast<size_t>(z1) * static_cast<size_t>(h) + static_cast<size_t>(y1)) * static_cast<size_t>(wh);

		const cuDoubleComplex c000 = d_in[s00 + x0];
		const cuDoubleComplex c100 = d_in[s00 + x1];
		const cuDoubleComplex c010 = d_in[s10 + x0];
		const cuDoubleComplex c110 = d_in[s10 + x1];
		const cuDoubleComplex c001 = d_in[s01 + x0];
		const cuDoubleComplex c101 = d_in[s01 + x1];
		const cuDoubleComplex c011 = d_in[s11 + x0];
		const cuDoubleComplex c111 = d_in[s11 + x1];

		const double omx = 1.0 - xf;
		const double omy = 1.0 - yf;
		const double omz = 1.0 - zf;

		const double r00 = omx * c000.x + xf * c100.x;
		const double i00 = omx * c000.y + xf * c100.y;
		const double r10 = omx * c010.x + xf * c110.x;
		const double i10 = omx * c010.y + xf * c110.y;
		const double r01 = omx * c001.x + xf * c101.x;
		const double i01 = omx * c001.y + xf * c101.y;
		const double r11 = omx * c011.x + xf * c111.x;
		const double i11 = omx * c011.y + xf * c111.y;

		const double r_0 = omy * r00 + yf * r10;
		const double i_0 = omy * i00 + yf * i10;
		const double r_1 = omy * r01 + yf * r11;
		const double i_1 = omy * i01 + yf * i11;

		double vr = omz * r_0 + zf * r_1;
		double vi = omz * i_0 + zf * i_1;
		if (conj_flag) vi = -vi;

		const double dotp = 2.0 * kPi * ((xx * inv_w) * M.t0 + (yy * inv_h) * M.t1 + (zz * inv_d) * M.t2);
		double sp, cp;
		sincos(dotp, &sp, &cp);
		const double sr = vr * cp - vi * sp;
		const double si = vr * sp + vi * cp;
		acc_re += sr;
		acc_im += si;
	}

	const double inv_n = 1.0 / static_cast<double>(sc + 1);
	d_out[self_idx].x = acc_re * inv_n;
	d_out[self_idx].y = acc_im * inv_n;
}

__global__ void symmetriseFSRealKernel(
		const double* __restrict__ d_in,
		double* __restrict__ d_out,
		const SymMatDevice* __restrict__ d_mats,
		int sc,
		int wh, int h, int d)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	const int z = blockIdx.z;
	if (x >= wh || y >= h || z >= d) return;

	const double xx = static_cast<double>(x);
	const double yy = (y < h / 2) ? static_cast<double>(y) : static_cast<double>(y - h);
	const double zz = (z < d / 2) ? static_cast<double>(z) : static_cast<double>(z - d);

	const size_t self_idx = (static_cast<size_t>(z) * static_cast<size_t>(h) + static_cast<size_t>(y))
	                      * static_cast<size_t>(wh) + static_cast<size_t>(x);
	double acc = d_in[self_idx];

	for (int sym = 0; sym < sc; sym++)
	{
		const SymMatDevice M = d_mats[sym];
		const double px = M.r00 * xx + M.r01 * yy + M.r02 * zz;
		const double py = M.r10 * xx + M.r11 * yy + M.r12 * zz;
		const double pz = M.r20 * xx + M.r21 * yy + M.r22 * zz;

		double xd, yd, zd;
		if (px > 0.0)
		{
			xd = px; yd = py; zd = pz;
		}
		else
		{
			xd = -px; yd = -py; zd = -pz;
		}

		if (yd < 0.0) yd += static_cast<double>(h);
		if (zd < 0.0) zd += static_cast<double>(d);

		int x0 = static_cast<int>(xd);
		int y0 = static_cast<int>(yd);
		int z0 = static_cast<int>(zd);
		const double xf = xd - static_cast<double>(x0);
		const double yf = yd - static_cast<double>(y0);
		const double zf = zd - static_cast<double>(z0);

		if (x0 >= wh) x0 = wh - 1;
		int x1 = x0 + 1;
		if (x1 >= wh) x1 = (wh >= 2) ? (wh - 2) : 0;

		if (y0 < 0) y0 = 0;
		else if (y0 >= h) y0 = h - 1;
		const int y1 = (y0 + 1) % h;

		if (z0 < 0) z0 = 0;
		else if (z0 >= d) z0 = d - 1;
		const int z1 = (z0 + 1) % d;

		const size_t s00 = (static_cast<size_t>(z0) * static_cast<size_t>(h) + static_cast<size_t>(y0)) * static_cast<size_t>(wh);
		const size_t s10 = (static_cast<size_t>(z0) * static_cast<size_t>(h) + static_cast<size_t>(y1)) * static_cast<size_t>(wh);
		const size_t s01 = (static_cast<size_t>(z1) * static_cast<size_t>(h) + static_cast<size_t>(y0)) * static_cast<size_t>(wh);
		const size_t s11 = (static_cast<size_t>(z1) * static_cast<size_t>(h) + static_cast<size_t>(y1)) * static_cast<size_t>(wh);

		const double omx = 1.0 - xf;
		const double omy = 1.0 - yf;
		const double omz = 1.0 - zf;

		const double v00 = omx * d_in[s00 + x0] + xf * d_in[s00 + x1];
		const double v10 = omx * d_in[s10 + x0] + xf * d_in[s10 + x1];
		const double v01 = omx * d_in[s01 + x0] + xf * d_in[s01 + x1];
		const double v11 = omx * d_in[s11 + x0] + xf * d_in[s11 + x1];

		const double v_0 = omy * v00 + yf * v10;
		const double v_1 = omy * v01 + yf * v11;
		acc += omz * v_0 + zf * v_1;
	}

	d_out[self_idx] = acc / static_cast<double>(sc + 1);
}

__global__ void centerShift3DFsKernel(
		cuDoubleComplex* __restrict__ d_fs,
		int wh, int h, int d)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	const int z = blockIdx.z;
	if (x >= wh || y >= h || z >= d) return;

	if (((x ^ y ^ z) & 1) != 0)
	{
		const size_t idx = (static_cast<size_t>(z) * static_cast<size_t>(h) + static_cast<size_t>(y))
		                 * static_cast<size_t>(wh) + static_cast<size_t>(x);
		d_fs[idx].x = -d_fs[idx].x;
		d_fs[idx].y = -d_fs[idx].y;
	}
}

__global__ void griddingSinc2Kernel(
		double* __restrict__ d_rs,
		int w, int h, int d,
		double inv_sqrtN)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	const int z = blockIdx.z;
	if (x >= w || y >= h || z >= d) return;

	const size_t idx = (static_cast<size_t>(z) * static_cast<size_t>(h) + static_cast<size_t>(y))
	                 * static_cast<size_t>(w) + static_cast<size_t>(x);
	double val = d_rs[idx] * inv_sqrtN;

	const double xx = static_cast<double>(x - w / 2);
	const double yy = static_cast<double>(y - h / 2);
	const double zz = static_cast<double>(z - d / 2);

	if (!(xx == 0.0 && yy == 0.0 && zz == 0.0))
	{
		const double r = sqrt(xx * xx + yy * yy + zz * zz);
		const double dd = r / static_cast<double>(w);
		const double sinc = sin(kPi * dd) / (kPi * dd);
		const double sinc2 = sinc * sinc;
		const double eps = 1e-2;
		if (sinc2 < eps || dd > 1.0)
		{
			val /= eps;
		}
		else
		{
			val /= sinc2;
		}
	}

	d_rs[idx] = val;
}

__global__ void ctfWiener3DKernel(
		cuDoubleComplex* __restrict__ d_fs,
		const double* __restrict__ d_ctf,
		size_t n_elems,
		double wienerOffset,
		double inv_sqrtN)
{
	const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);
	if (idx >= n_elems) return;

	const double denom = d_ctf[idx] + wienerOffset;
	const double scale = inv_sqrtN / denom;
	d_fs[idx].x *= scale;
	d_fs[idx].y *= scale;
}

__global__ void radialAvg3DSliceKernel(
		const double* __restrict__ d_ctf,
		int wh, int h, int d,
		double* __restrict__ d_slice_avg,
		double* __restrict__ d_slice_wgh)
{
	const int z = blockIdx.x;
	const int tid = threadIdx.x;
	if (z >= d) return;

	const double zz = (z >= d / 2) ? static_cast<double>(z - d) : static_cast<double>(z);
	const double zz2 = zz * zz;
	const size_t slice_base = static_cast<size_t>(z) * static_cast<size_t>(h) * static_cast<size_t>(wh);
	const size_t row_off = static_cast<size_t>(z) * static_cast<size_t>(wh);
	const int slice_n = h * wh;

	for (int p = tid; p < slice_n; p += blockDim.x)
	{
		const int y = p / wh;
		const int x = p - y * wh;
		const double xx = static_cast<double>(x);
		const double yy = (y >= h / 2) ? static_cast<double>(y - h) : static_cast<double>(y);
		const double r = sqrt(xx * xx + yy * yy + zz2);
		const int r0 = static_cast<int>(r);
		const int r1 = r0 + 1;
		const double val = d_ctf[slice_base + static_cast<size_t>(p)];
		const double w1 = r - static_cast<double>(r0);
		const double w0 = 1.0 - w1;
		if (r0 < wh)
		{
			atomicAddDouble(&d_slice_avg[row_off + r0], w0 * val);
			atomicAddDouble(&d_slice_wgh[row_off + r0], w0);
		}
		if (r1 < wh)
		{
			atomicAddDouble(&d_slice_avg[row_off + r1], w1 * val);
			atomicAddDouble(&d_slice_wgh[row_off + r1], w1);
		}
	}
}

__global__ void radialAvg3DFinaliseKernel(
		const double* __restrict__ d_slice_avg,
		const double* __restrict__ d_slice_wgh,
		int wh, int d,
		double* __restrict__ d_rad_avg)
{
	const int r = blockIdx.x * blockDim.x + threadIdx.x;
	if (r >= wh) return;

	double sum_avg = 0.0;
	double sum_wgh = 0.0;
	for (int z = 0; z < d; z++)
	{
		const size_t idx = static_cast<size_t>(z) * static_cast<size_t>(wh) + static_cast<size_t>(r);
		sum_avg += d_slice_avg[idx];
		sum_wgh += d_slice_wgh[idx];
	}
	d_rad_avg[r] = (sum_wgh > 0.0) ? (sum_avg / sum_wgh) : 0.0;
}

__global__ void ctfHeuristic3DKernel(
		cuDoubleComplex* __restrict__ d_fs,
		const double* __restrict__ d_ctf,
		const double* __restrict__ d_rad_avg,
		int wh, int h, int d,
		double weightFraction,
		double inv_sqrtN)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	const int z = blockIdx.z;
	if (x >= wh || y >= h || z >= d) return;

	const size_t idx = (static_cast<size_t>(z) * static_cast<size_t>(h) + static_cast<size_t>(y))
	                 * static_cast<size_t>(wh) + static_cast<size_t>(x);

	const double xx = static_cast<double>(x);
	const double yy = (y >= h / 2) ? static_cast<double>(y - h) : static_cast<double>(y);
	const double zz = (z >= d / 2) ? static_cast<double>(z - d) : static_cast<double>(z);

	const double r = sqrt(xx * xx + yy * yy + zz * zz);
	const int r0 = static_cast<int>(r);
	const int r1 = r0 + 1;

	if (r1 >= wh)
	{
		d_fs[idx].x = 0.0;
		d_fs[idx].y = 0.0;
	}
	else
	{
		const double v1 = d_rad_avg[r1];
		const double v0 = d_rad_avg[r0];
		const double f = r - static_cast<double>(r0);
		const double avgWeight = f * v1 + (1.0 - f) * v0;
		const double threshold = avgWeight * weightFraction;
		double wg = d_ctf[idx];
		if (wg < threshold) wg = threshold;

		double scale = inv_sqrtN;
		if (wg > 0.0) scale /= wg;
		d_fs[idx].x *= scale;
		d_fs[idx].y *= scale;
	}
}

__global__ void scaleReal3DKernel(
		double* __restrict__ d_rs,
		size_t n_elems,
		double scale)
{
	const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);
	if (idx >= n_elems) return;
	d_rs[idx] *= scale;
}

__global__ void taperMeanSliceKernel(
		const double* __restrict__ d_img,
		int s,
		double dist,
		double* __restrict__ d_slice_avg,
		double* __restrict__ d_slice_wgh)
{
	const int z = blockIdx.x;
	const int tid = threadIdx.x;
	if (z >= s) return;

	const double m = static_cast<double>(s) / 2.0;
	const double m2 = m * m;
	const double dz = static_cast<double>(z) - m;
	const double dz2 = dz * dz;
	const size_t slice_off = static_cast<size_t>(z) * static_cast<size_t>(s) * static_cast<size_t>(s);
	const int slice_n = s * s;

	double local_avg = 0.0;
	double local_wgh = 0.0;

	for (int p = tid; p < slice_n; p += blockDim.x)
	{
		const int y = p / s;
		const int x = p - y * s;
		const double dx = static_cast<double>(x) - m;
		const double dy = static_cast<double>(y) - m;
		const double r2 = dx * dx + dy * dy + dz2;
		if (r2 < m2)
		{
			const double r = sqrt(r2);
			if (r < m)
			{
				const double c = (r < m - dist) ? 1.0 : (0.5 - 0.5 * cos(kPi * (m - r) / dist));
				local_avg += c * d_img[slice_off + static_cast<size_t>(p)];
				local_wgh += c;
			}
		}
	}

	__shared__ double s_avg[256];
	__shared__ double s_wgh[256];
	s_avg[tid] = local_avg;
	s_wgh[tid] = local_wgh;
	__syncthreads();

	for (int stride = 128; stride > 0; stride >>= 1)
	{
		if (tid < stride)
		{
			s_avg[tid] += s_avg[tid + stride];
			s_wgh[tid] += s_wgh[tid + stride];
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		d_slice_avg[z] = s_avg[0];
		d_slice_wgh[z] = s_wgh[0];
	}
}

__global__ void taperApplyKernel(
		double* __restrict__ d_img,
		int s,
		double dist,
		double innerAvg)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	const int z = blockIdx.z;
	if (x >= s || y >= s || z >= s) return;

	const double m = static_cast<double>(s) / 2.0;
	const double dx = static_cast<double>(x) - m;
	const double dy = static_cast<double>(y) - m;
	const double dz = static_cast<double>(z) - m;
	const double r2 = dx * dx + dy * dy + dz * dz;
	const size_t idx = (static_cast<size_t>(z) * static_cast<size_t>(s) + static_cast<size_t>(y))
	                 * static_cast<size_t>(s) + static_cast<size_t>(x);

	if (r2 < m * m)
	{
		const double r = sqrt(r2);
		if (r < m)
		{
			const double c = (r < m - dist) ? 1.0 : (0.5 - 0.5 * cos(kPi * (m - r) / dist));
			d_img[idx] = c * (d_img[idx] - innerAvg);
			return;
		}
	}
	d_img[idx] = 0.0;
}

} // anonymous namespace

// -----------------------------------------------------------------------------
// TomoReconPartGpuContext Implementation
// -----------------------------------------------------------------------------

struct TomoReconPartGpuContext::Impl
{
	bool initialized = false;
	bool fullVolumeResident = false;
	int s = 0;
	int sh = 0;
	int halfCount = 0;
	int allocHalves = 0;
	int zSlab = 0;

	// Strictly isolated per-half FP64 accumulators (index 0 = half1, index 1 = half2).
	// In Z-slab mode (fullVolumeResident == false), only slot 0 is allocated and reused
	// sequentially across halves (zeroed cleanly before every slab/half).
	cuDoubleComplex* d_data[2] = {nullptr, nullptr};
	double* d_ctf[2] = {nullptr, nullptr};

	// Cached FP64 circle-crop LUT (s02D * s02D), computed once per s02D.
	int crop_mask_s02D = 0;
	double* d_crop_mask = nullptr;
};

TomoReconPartGpuContext::TomoReconPartGpuContext()
: impl_(new Impl())
{}

TomoReconPartGpuContext::~TomoReconPartGpuContext()
{
	release();
	delete impl_;
	impl_ = nullptr;
}

bool TomoReconPartGpuContext::isInitialized() const
{
	return impl_->initialized;
}

bool TomoReconPartGpuContext::isFullVolumeResident() const
{
	return impl_->initialized && impl_->fullVolumeResident;
}

int TomoReconPartGpuContext::zSlabSize() const
{
	return impl_->zSlab;
}

void TomoReconPartGpuContext::release()
{
	for (int h = 0; h < 2; h++)
	{
		safeCudaFree(impl_->d_data[h]);
		safeCudaFree(impl_->d_ctf[h]);
	}
	safeCudaFree(impl_->d_crop_mask);
	impl_->crop_mask_s02D = 0;
	impl_->initialized = false;
	impl_->fullVolumeResident = false;
	impl_->s = 0;
	impl_->sh = 0;
	impl_->halfCount = 0;
	impl_->allocHalves = 0;
	impl_->zSlab = 0;
}

bool TomoReconPartGpuContext::init(int boxSize, int halfCount, bool verbose)
{
	release();

	if (boxSize < 2 || halfCount < 1 || halfCount > 2)
	{
		return false;
	}

	const int s = boxSize;
	const int sh = s / 2 + 1;
	const size_t free_vram = queryFreeVramBytes();
	if (free_vram < 128ULL * 1024ULL * 1024ULL)
	{
		if (verbose)
		{
			std::cerr << "WARNING: relion_tomo_reconstruct_particle GPU: insufficient free VRAM ("
			          << (free_vram / (1024ULL * 1024ULL)) << " MiB); falling back to CPU." << std::endl;
		}
		return false;
	}

	const size_t single_half_bytes_per_z = static_cast<size_t>(sh) * static_cast<size_t>(s)
	                                     * (sizeof(cuDoubleComplex) + sizeof(double));
	const size_t full_bytes = static_cast<size_t>(halfCount) * single_half_bytes_per_z * static_cast<size_t>(s);
	const size_t accum_budget = static_cast<size_t>(0.60 * static_cast<double>(free_vram));

	// Fast path: full-volume residency for all halfCount halves simultaneously
	bool full_alloc_failed = false;
	if (full_bytes <= accum_budget)
	{
		const size_t full_voxels = static_cast<size_t>(sh) * static_cast<size_t>(s) * static_cast<size_t>(s);
		bool ok = true;
		for (int h = 0; h < halfCount; h++)
		{
			if (cudaMalloc(&impl_->d_data[h], full_voxels * sizeof(cuDoubleComplex)) != cudaSuccess ||
			    cudaMalloc(&impl_->d_ctf[h], full_voxels * sizeof(double)) != cudaSuccess)
			{
				cudaGetLastError();
				ok = false;
				break;
			}
		}
		if (ok)
		{
			impl_->s = s;
			impl_->sh = sh;
			impl_->halfCount = halfCount;
			impl_->allocHalves = halfCount;
			impl_->zSlab = s;
			impl_->fullVolumeResident = true;
			impl_->initialized = true;
			if (!zeroAccumulators())
			{
				release();
				return false;
			}
			return true;
		}
		for (int h = 0; h < 2; h++)
		{
			safeCudaFree(impl_->d_data[h]);
			safeCudaFree(impl_->d_ctf[h]);
		}
		full_alloc_failed = true;
	}

	// Z-slab mode: allocate only 1 half's Z-slab at a time (doubling zSlab, halving passes).
	// Halves are processed strictly sequentially and zeroed cleanly between slabs/halves.
	int slab = static_cast<int>(accum_budget / std::max<size_t>(1, single_half_bytes_per_z));
	if (slab > s) slab = s;
	if (full_alloc_failed && halfCount == 1 && slab == s)
	{
		slab = std::max(8, s / 2);
	}
	if (slab < 8)
	{
		if (verbose)
		{
			std::cerr << "WARNING: relion_tomo_reconstruct_particle GPU: box size " << s
			          << " exceeds VRAM Z-slab budget (" << (free_vram / (1024ULL * 1024ULL))
			          << " MiB free); falling back to CPU." << std::endl;
		}
		return false;
	}

	// Attempt single-half slab allocation, halving Z-slab cleanly if fragmentation causes cudaMalloc failure
	while (slab >= 8)
	{
		const size_t slab_voxels = static_cast<size_t>(sh) * static_cast<size_t>(s) * static_cast<size_t>(slab);
		if (cudaMalloc(&impl_->d_data[0], slab_voxels * sizeof(cuDoubleComplex)) == cudaSuccess &&
		    cudaMalloc(&impl_->d_ctf[0], slab_voxels * sizeof(double)) == cudaSuccess)
		{
			impl_->s = s;
			impl_->sh = sh;
			impl_->halfCount = halfCount;
			impl_->allocHalves = 1;
			impl_->zSlab = slab;
			impl_->fullVolumeResident = false;
			impl_->initialized = true;
			if (!zeroAccumulators())
			{
				release();
				return false;
			}
			if (verbose)
			{
				std::cout << " + relion_tomo_reconstruct_particle GPU: using single-half Z-slab partitioning ("
				          << slab << " / " << s << " Z-slices per pass, 1 half resident at a time) "
				          << "to stay within VRAM headroom." << std::endl;
			}
			return true;
		}
		cudaGetLastError();
		safeCudaFree(impl_->d_data[0]);
		safeCudaFree(impl_->d_ctf[0]);
		if (slab == 8) break;
		slab = std::max(8, slab / 2);
	}

	if (verbose)
	{
		std::cerr << "WARNING: relion_tomo_reconstruct_particle GPU: failed to allocate FP64 accumulators; "
		          << "falling back to CPU." << std::endl;
	}
	return false;
}

bool TomoReconPartGpuContext::zeroAccumulators()
{
	if (!impl_->initialized) return false;
	const size_t slab_voxels = static_cast<size_t>(impl_->sh) * static_cast<size_t>(impl_->s) * static_cast<size_t>(impl_->zSlab);
	for (int h = 0; h < impl_->allocHalves; h++)
	{
		if (cudaMemset(impl_->d_data[h], 0, slab_voxels * sizeof(cuDoubleComplex)) != cudaSuccess ||
		    cudaMemset(impl_->d_ctf[h], 0, slab_voxels * sizeof(double)) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}
	}
	return true;
}

bool TomoReconPartGpuContext::uploadAccumulators(
		const std::vector<BufferedImage<dComplex>>& dataImgFS,
		const std::vector<BufferedImage<double>>& ctfImgFS)
{
	if (!isFullVolumeResident()) return false;
	const size_t voxels = static_cast<size_t>(impl_->sh) * static_cast<size_t>(impl_->s) * static_cast<size_t>(impl_->s);
	for (int h = 0; h < impl_->halfCount; h++)
	{
		if (cudaMemcpy(impl_->d_data[h], dataImgFS[h].data, voxels * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice) != cudaSuccess ||
		    cudaMemcpy(impl_->d_ctf[h], ctfImgFS[h].data, voxels * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}
	}
	return true;
}

bool TomoReconPartGpuContext::downloadAccumulators(
		std::vector<BufferedImage<dComplex>>& dataImgFS,
		std::vector<BufferedImage<double>>& ctfImgFS)
{
	if (!isFullVolumeResident()) return false;
	const size_t voxels = static_cast<size_t>(impl_->sh) * static_cast<size_t>(impl_->s) * static_cast<size_t>(impl_->s);
	for (int h = 0; h < impl_->halfCount; h++)
	{
		if (cudaMemcpy(dataImgFS[h].data, impl_->d_data[h], voxels * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost) != cudaSuccess ||
		    cudaMemcpy(ctfImgFS[h].data, impl_->d_ctf[h], voxels * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}
	}
	return true;
}

bool TomoReconPartGpuContext::processTomogram(
		const Tomogram& tomogram,
		const ParticleSet& particleSet,
		const std::vector<ParticleIndex>& tomoParticles,
		const AberrationsCache& aberrationsCache,
		const BufferedImage<float>& doseWeights,
		const BufferedImage<int>& xRanges,
		const BufferedImage<float>* noiseWeights,
		double binnedOutPixelSize,
		double binning,
		int s02D,
		bool do_ctf,
		bool flip_value,
		bool do_circle_crop,
		bool do_whiten,
		int cpu_threads,
		std::vector<BufferedImage<dComplex>>& hostDataImgFS,
		std::vector<BufferedImage<double>>& hostCtfImgFS,
		bool verbose)
{
	if (!impl_->initialized) return false;

	const int pc = static_cast<int>(tomoParticles.size());
	if (pc == 0) return true;

	const int s = impl_->s;
	const int sh = impl_->sh;
	const int sh0 = s02D / 2 + 1;
	const int fc = tomogram.frameCount;
	const int w0 = tomogram.stack.xdim;
	const int h0 = tomogram.stack.ydim;

	if (s02D < s || binning < 1.0 || fc <= 0 || w0 <= 0 || h0 <= 0)
	{
		return false;
	}

	if (binning != 1.0)
	{
		const int w0_even = (sh0 - 1) * 2;
		const int w1 = static_cast<int>(w0_even / binning + 0.5);
		const int h1 = static_cast<int>(s02D / binning + 0.5);
		if (w1 != s || h1 != s)
		{
			return false;
		}
	}

	const double binnedPixelSize = tomogram.optics.pixelSize * binning;
	const double scaleRatio = binnedOutPixelSize / binnedPixelSize;
	const bool hasHalfSets = particleSet.hasHalfSets();
	const int halfCount = impl_->halfCount;

	// Validate aberration cache dimensions match box size
	if (do_ctf && aberrationsCache.hasSymmetrical)
	{
		for (size_t g = 0; g < aberrationsCache.symmetrical.size(); g++)
		{
			if (aberrationsCache.symmetrical[g].ydim != s || aberrationsCache.symmetrical[g].xdim != sh)
			{
				REPORT_ERROR_STR("CTF::draw: wrong cached gamma-offset size. Box size: "
						<< s << ", cache size: " << aberrationsCache.symmetrical[g].ydim);
			}
		}
	}
	if (aberrationsCache.hasAntisymmetrical)
	{
		for (size_t g = 0; g < aberrationsCache.phaseShift.size(); g++)
		{
			if (aberrationsCache.phaseShift[g].ydim != s || aberrationsCache.phaseShift[g].xdim != sh)
			{
				REPORT_ERROR_STR("reconstruct_particle: wrong cached phase-shift size. Box size: "
						<< s << ", cache size: " << aberrationsCache.phaseShift[g].ydim);
			}
		}
	}

	// 1. Build deterministic per-particle visible slice descriptors (grouped strictly by half-set)
	std::vector<std::vector<HostSliceEntry>> perPartSlices(pc);
	std::vector<int> perPartHalf(pc, 0);

	const int prep_threads = std::max(1, std::min(cpu_threads, pc));
	#pragma omp parallel for num_threads(prep_threads) schedule(static)
	for (int p = 0; p < pc; p++)
	{
		const ParticleIndex part_id = tomoParticles[p];
		const gravis::d3Vector pos = particleSet.getPosition(part_id, tomogram.centre);
		const std::vector<gravis::d3Vector> traj = particleSet.getTrajectoryInPixels(
				part_id, fc, tomogram.centre, tomogram.optics.pixelSize);
		const std::vector<bool> isVisible = tomogram.determineVisiblity(traj, binning * s / 2.0);
		const gravis::d4Matrix particleToTomo = particleSet.getMatrix4x4(part_id, tomogram.centre, s, s, s);
		const int halfSet = hasHalfSets ? particleSet.getHalfSet(part_id) : 0;
		const int og = particleSet.getOpticsGroup(part_id);
		perPartHalf[p] = halfSet;

		std::vector<HostSliceEntry>& dst = perPartSlices[p];
		dst.reserve(fc);

		for (int f = 0; f < fc; f++)
		{
			if (!isVisible[f]) continue;

			const gravis::d2Vector center2D = tomogram.projectPoint(traj[f], f);
			const double ox_d = std::round(center2D.x) - static_cast<double>(s02D / 2);
			const double oy_d = std::round(center2D.y) - static_cast<double>(s02D / 2);

			gravis::d4Matrix projCut = tomogram.projectionMatrices[f];
			projCut(0, 3) += static_cast<double>(s / 2) - center2D.x;
			projCut(1, 3) += static_cast<double>(s / 2) - center2D.y;

			const gravis::d4Matrix projPart = scaleRatio * projCut * particleToTomo;
			gravis::d3Matrix A(
					projPart(0, 0), projPart(0, 1), projPart(0, 2),
					projPart(1, 0), projPart(1, 1), projPart(1, 2),
					projPart(2, 0), projPart(2, 1), projPart(2, 2));
			gravis::d3Matrix pit = A.invert().transpose();

			HostSliceEntry entry;
			std::memset(&entry, 0, sizeof(entry));

			entry.meta.frame = f;
			entry.meta.origin_x = static_cast<int>(ox_d);
			entry.meta.origin_y = static_cast<int>(oy_d);
			entry.meta.og = og;
			entry.meta.posInNew_x = (center2D.x - ox_d) / binning;
			entry.meta.posInNew_y = (center2D.y - oy_d) / binning;

			if (do_ctf)
			{
				CTF ctf = tomogram.getCtf(f, pos);
				entry.meta.K1 = ctf.getK1();
				entry.meta.K2 = ctf.getK2();
				entry.meta.K3 = ctf.getK3();
				entry.meta.K4 = ctf.getK4();
				entry.meta.K5 = ctf.getK5();
				entry.meta.Axx = ctf.getAxx();
				entry.meta.Axy = ctf.getAxy();
				entry.meta.Ayy = ctf.getAyy();
				entry.meta.dose = ctf.dose;
				entry.meta.scale = ctf.scale;
				bool hasMag = false;
				RFLOAT m00 = 1.0, m01 = 0.0, m10 = 0.0, m11 = 1.0;
				ctf.getMagMatrixCoeffs(hasMag, m00, m01, m10, m11);
				entry.meta.hasMag = hasMag ? 1 : 0;
				entry.meta.m00 = static_cast<double>(m00);
				entry.meta.m01 = static_cast<double>(m01);
				entry.meta.m10 = static_cast<double>(m10);
				entry.meta.m11 = static_cast<double>(m11);
			}

			entry.bp.m00 = pit(0, 0); entry.bp.m01 = pit(0, 1); entry.bp.m02 = pit(0, 2);
			entry.bp.m10 = pit(1, 0); entry.bp.m11 = pit(1, 1); entry.bp.m12 = pit(1, 2);
			entry.bp.m20 = pit(2, 0); entry.bp.m21 = pit(2, 1); entry.bp.m22 = pit(2, 2);
			entry.bp.maxFreq = xRanges(0, f);

			entry.pf.fm20 = static_cast<float>(entry.bp.m20);
			entry.pf.fm21 = static_cast<float>(entry.bp.m21);
			entry.pf.fm22 = static_cast<float>(entry.bp.m22);
			const double norm1 = (std::abs(entry.bp.m20) + std::abs(entry.bp.m21) + std::abs(entry.bp.m22))
			                   * static_cast<double>(s);
			entry.pf.margin = static_cast<float>(1.02 + 1e-5 * norm1);

			dst.push_back(entry);
		}
	}

	// Deterministically concatenate into strictly separate half-set lists
	std::vector<HostSliceEntry> slicesByHalf[2];
	size_t countByHalf[2] = {0, 0};
	for (int p = 0; p < pc; p++)
	{
		const int h = perPartHalf[p];
		if (h < 0 || h >= halfCount)
		{
			REPORT_ERROR_STR("relion_tomo_reconstruct_particle GPU: invalid halfSet index " << h);
		}
		countByHalf[h] += perPartSlices[p].size();
	}
	for (int h = 0; h < halfCount; h++)
	{
		slicesByHalf[h].reserve(countByHalf[h]);
	}
	for (int p = 0; p < pc; p++)
	{
		const int h = perPartHalf[p];
		slicesByHalf[h].insert(slicesByHalf[h].end(), perPartSlices[p].begin(), perPartSlices[p].end());
	}
	perPartSlices.clear();
	perPartSlices.shrink_to_fit();

	const size_t maxHalfSlices = std::max(slicesByHalf[0].size(),
			(halfCount > 1) ? slicesByHalf[1].size() : static_cast<size_t>(0));
	if (maxHalfSlices == 0)
	{
		return true;
	}

	// 2. Upload per-tomogram static tables
	const int extract_opt = reconPartExtractOptMode();
	const int crop_grid_x = (s02D + 31) / 32;
	const int crop_grid_y = (s02D + 7) / 8;
	const int crop_blocks_per_slice = crop_grid_x * crop_grid_y;
	static constexpr int kVerifyBlocks = 256;

	float* d_doseWeights = nullptr;
	int* d_xRanges = nullptr;
	float* d_noiseWeights = nullptr;
	double* d_symmetrical = nullptr;
	cuComplex* d_phaseShift = nullptr;
	float* d_tomo_stack = nullptr;

	float* d_rs_batch = nullptr;
	float* d_rs_ref = nullptr;
	double* d_block_sum = nullptr;
	int* d_block_cnt = nullptr;
	double* d_mean_outside = nullptr;
	double* d_verify_block_max = nullptr;
	int* d_verify_bad_flag = nullptr;
	cuComplex* d_fs_raw_batch = nullptr;
	cuComplex* d_fs_batch = nullptr;
	float* d_wgh_batch = nullptr;
	GpuSliceMeta* d_meta_batch = nullptr;
	GpuSlicePrefilter* d_pf_batch = nullptr;
	GpuSliceBackproj* d_bp_batch = nullptr;

	// Optional per-half Z-slab slice cache buffers
	cuComplex* d_fs_cache = nullptr;
	float* d_wgh_cache = nullptr;
	GpuSlicePrefilter* d_pf_cache = nullptr;
	GpuSliceBackproj* d_bp_cache = nullptr;

	cufftHandle plan_2d = 0;
	bool has_plan = false;

	auto freeHalfCache = [&]() {
		safeCudaFree(d_bp_cache);
		safeCudaFree(d_pf_cache);
		safeCudaFree(d_wgh_cache);
		safeCudaFree(d_fs_cache);
	};

	auto cleanup = [&]() {
		freeHalfCache();
		if (has_plan)
		{
			cufftDestroy(plan_2d);
			has_plan = false;
		}
		safeCudaFree(d_bp_batch);
		safeCudaFree(d_pf_batch);
		safeCudaFree(d_meta_batch);
		safeCudaFree(d_wgh_batch);
		safeCudaFree(d_fs_batch);
		safeCudaFree(d_fs_raw_batch);
		safeCudaFree(d_verify_bad_flag);
		safeCudaFree(d_verify_block_max);
		safeCudaFree(d_mean_outside);
		safeCudaFree(d_block_cnt);
		safeCudaFree(d_block_sum);
		safeCudaFree(d_rs_ref);
		safeCudaFree(d_rs_batch);
		safeCudaFree(d_tomo_stack);
		safeCudaFree(d_phaseShift);
		safeCudaFree(d_symmetrical);
		safeCudaFree(d_noiseWeights);
		safeCudaFree(d_xRanges);
		safeCudaFree(d_doseWeights);
	};

	// Precompute/reuse FP64 circle-crop LUT once per s02D when circle crop optimization is enabled
	if (do_circle_crop && extract_opt > 0)
	{
		if (impl_->d_crop_mask == nullptr || impl_->crop_mask_s02D != s02D)
		{
			safeCudaFree(impl_->d_crop_mask);
			impl_->crop_mask_s02D = 0;
			const size_t mask_bytes = static_cast<size_t>(s02D) * static_cast<size_t>(s02D) * sizeof(double);
			if (!checkCudaOk(cudaMalloc(&impl_->d_crop_mask, mask_bytes), "cudaMalloc(crop_mask)", verbose))
			{
				cleanup();
				return false;
			}
			const dim3 mask_block(32, 8, 1);
			const dim3 mask_grid(crop_grid_x, crop_grid_y, 1);
			buildCropMaskKernel<<<mask_grid, mask_block>>>(s02D, impl_->d_crop_mask);
			if (!checkCudaOk(cudaGetLastError(), "buildCropMaskKernel", verbose))
			{
				safeCudaFree(impl_->d_crop_mask);
				cleanup();
				return false;
			}
			impl_->crop_mask_s02D = s02D;
		}
	}

	const size_t dose_bytes = static_cast<size_t>(sh) * static_cast<size_t>(s) * static_cast<size_t>(fc) * sizeof(float);
	const size_t xrng_bytes = static_cast<size_t>(s) * static_cast<size_t>(fc) * sizeof(int);

	if (do_ctf)
	{
		if (!checkCudaOk(cudaMalloc(&d_doseWeights, dose_bytes), "cudaMalloc(doseWeights)", verbose) ||
		    !checkCudaOk(cudaMemcpy(d_doseWeights, doseWeights.data, dose_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(doseWeights)", verbose) ||
		    !checkCudaOk(cudaMalloc(&d_xRanges, xrng_bytes), "cudaMalloc(xRanges)", verbose) ||
		    !checkCudaOk(cudaMemcpy(d_xRanges, xRanges.data, xrng_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(xRanges)", verbose))
		{
			cleanup();
			return false;
		}
	}

	if (do_whiten && noiseWeights != nullptr)
	{
		if (!checkCudaOk(cudaMalloc(&d_noiseWeights, dose_bytes), "cudaMalloc(noiseWeights)", verbose) ||
		    !checkCudaOk(cudaMemcpy(d_noiseWeights, noiseWeights->data, dose_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(noiseWeights)", verbose))
		{
			cleanup();
			return false;
		}
	}

	if (do_ctf && aberrationsCache.hasSymmetrical && !aberrationsCache.symmetrical.empty())
	{
		const size_t gc = aberrationsCache.symmetrical.size();
		const size_t og_elems = static_cast<size_t>(sh) * static_cast<size_t>(s);
		if (!checkCudaOk(cudaMalloc(&d_symmetrical, gc * og_elems * sizeof(double)), "cudaMalloc(symmetrical)", verbose))
		{
			cleanup();
			return false;
		}
		for (size_t g = 0; g < gc; g++)
		{
			if (!checkCudaOk(cudaMemcpy(d_symmetrical + g * og_elems, aberrationsCache.symmetrical[g].data,
					og_elems * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy(symmetrical)", verbose))
			{
				cleanup();
				return false;
			}
		}
	}

	if (aberrationsCache.hasAntisymmetrical && !aberrationsCache.phaseShift.empty())
	{
		const size_t gc = aberrationsCache.phaseShift.size();
		const size_t og_elems = static_cast<size_t>(sh) * static_cast<size_t>(s);
		if (!checkCudaOk(cudaMalloc(&d_phaseShift, gc * og_elems * sizeof(cuComplex)), "cudaMalloc(phaseShift)", verbose))
		{
			cleanup();
			return false;
		}
		for (size_t g = 0; g < gc; g++)
		{
			if (!checkCudaOk(cudaMemcpy(d_phaseShift + g * og_elems, aberrationsCache.phaseShift[g].data,
					og_elems * sizeof(cuComplex), cudaMemcpyHostToDevice), "cudaMemcpy(phaseShift)", verbose))
			{
				cleanup();
				return false;
			}
		}
	}

	// 3. Decide whether tomogram.stack stays GPU-resident or streams extracted squares per batch
	size_t per_slice_bytes =
			static_cast<size_t>(s02D) * static_cast<size_t>(s02D) * sizeof(float)
		  + static_cast<size_t>(s02D) * static_cast<size_t>(sh0) * sizeof(cuComplex)
		  + static_cast<size_t>(s) * static_cast<size_t>(sh) * (sizeof(cuComplex) + sizeof(float))
		  + sizeof(GpuSliceMeta) + sizeof(GpuSlicePrefilter) + sizeof(GpuSliceBackproj);
	if (do_circle_crop && extract_opt > 0)
	{
		per_slice_bytes += static_cast<size_t>(crop_blocks_per_slice) * (sizeof(double) + sizeof(int))
		                 + sizeof(double);
	}
	if (extract_opt == 2)
	{
		per_slice_bytes += static_cast<size_t>(s02D) * static_cast<size_t>(s02D) * sizeof(float);
	}

	const size_t stack_bytes = static_cast<size_t>(w0) * static_cast<size_t>(h0) * static_cast<size_t>(fc) * sizeof(float);
	const size_t free_after_tables = queryFreeVramBytes();
	const size_t min_batch_reserve = std::max<size_t>(64ULL * 1024ULL * 1024ULL, 64ULL * per_slice_bytes * 2ULL);

	bool gpu_resident_stack = false;
	if (free_after_tables > stack_bytes + min_batch_reserve &&
	    stack_bytes <= static_cast<size_t>(0.65 * static_cast<double>(free_after_tables)))
	{
		if (cudaMalloc(&d_tomo_stack, stack_bytes) == cudaSuccess)
		{
			if (cudaMemcpy(d_tomo_stack, tomogram.stack.data, stack_bytes, cudaMemcpyHostToDevice) == cudaSuccess)
			{
				gpu_resident_stack = true;
			}
			else
			{
				cudaGetLastError();
				safeCudaFree(d_tomo_stack);
			}
		}
		else
		{
			cudaGetLastError();
			d_tomo_stack = nullptr;
		}
	}

	// 4. Size slice batch to live VRAM headroom: min(1024 MiB, 0.45 * free_vram), capped at 1024 slices
	const size_t free_for_batch = queryFreeVramBytes();
	const size_t batch_mem_budget = std::min<size_t>(
			1024ULL * 1024ULL * 1024ULL,
			static_cast<size_t>(0.45 * static_cast<double>(free_for_batch)));
	// Account for ~2x cuFFT internal workspace overhead
	int B_slices = static_cast<int>(batch_mem_budget / std::max<size_t>(1, per_slice_bytes * 2ULL));
	B_slices = std::min<int>(B_slices, 1024);
	B_slices = std::min<int>(B_slices, static_cast<int>(maxHalfSlices));
	if (B_slices < 1)
	{
		if (verbose)
		{
			std::cerr << "WARNING: relion_tomo_reconstruct_particle GPU: insufficient VRAM for slice batch; "
			          << "falling back to CPU." << std::endl;
		}
		cleanup();
		return false;
	}

	// Allocate batch buffers and batched 2D R2C cuFFT plan
	const size_t rs_batch_bytes = static_cast<size_t>(B_slices) * static_cast<size_t>(s02D) * static_cast<size_t>(s02D) * sizeof(float);
	const size_t fs_raw_bytes = static_cast<size_t>(B_slices) * static_cast<size_t>(s02D) * static_cast<size_t>(sh0) * sizeof(cuComplex);
	const size_t fs_batch_bytes = static_cast<size_t>(B_slices) * static_cast<size_t>(s) * static_cast<size_t>(sh) * sizeof(cuComplex);
	const size_t wgh_batch_bytes = static_cast<size_t>(B_slices) * static_cast<size_t>(s) * static_cast<size_t>(sh) * sizeof(float);

	if (!checkCudaOk(cudaMalloc(&d_rs_batch, rs_batch_bytes), "cudaMalloc(rs_batch)", verbose) ||
	    !checkCudaOk(cudaMalloc(&d_fs_raw_batch, fs_raw_bytes), "cudaMalloc(fs_raw_batch)", verbose) ||
	    !checkCudaOk(cudaMalloc(&d_fs_batch, fs_batch_bytes), "cudaMalloc(fs_batch)", verbose) ||
	    !checkCudaOk(cudaMalloc(&d_wgh_batch, wgh_batch_bytes), "cudaMalloc(wgh_batch)", verbose) ||
	    !checkCudaOk(cudaMalloc(&d_meta_batch, static_cast<size_t>(B_slices) * sizeof(GpuSliceMeta)), "cudaMalloc(meta_batch)", verbose) ||
	    !checkCudaOk(cudaMalloc(&d_pf_batch, static_cast<size_t>(B_slices) * sizeof(GpuSlicePrefilter)), "cudaMalloc(pf_batch)", verbose) ||
	    !checkCudaOk(cudaMalloc(&d_bp_batch, static_cast<size_t>(B_slices) * sizeof(GpuSliceBackproj)), "cudaMalloc(bp_batch)", verbose))
	{
		cleanup();
		return false;
	}

	if (do_circle_crop && extract_opt > 0)
	{
		const size_t part_count = static_cast<size_t>(B_slices) * static_cast<size_t>(crop_blocks_per_slice);
		if (!checkCudaOk(cudaMalloc(&d_block_sum, part_count * sizeof(double)), "cudaMalloc(crop_block_sum)", verbose) ||
		    !checkCudaOk(cudaMalloc(&d_block_cnt, part_count * sizeof(int)), "cudaMalloc(crop_block_cnt)", verbose) ||
		    !checkCudaOk(cudaMalloc(&d_mean_outside, static_cast<size_t>(B_slices) * sizeof(double)), "cudaMalloc(mean_outside)", verbose))
		{
			cleanup();
			return false;
		}
	}

	if (extract_opt == 2)
	{
		if (!checkCudaOk(cudaMalloc(&d_rs_ref, rs_batch_bytes), "cudaMalloc(rs_ref)", verbose) ||
		    !checkCudaOk(cudaMalloc(&d_verify_block_max, static_cast<size_t>(kVerifyBlocks) * sizeof(double)), "cudaMalloc(verify_block_max)", verbose) ||
		    !checkCudaOk(cudaMalloc(&d_verify_bad_flag, sizeof(int)), "cudaMalloc(verify_bad_flag)", verbose))
		{
			cleanup();
			return false;
		}
	}

	int n_dims[2] = {s02D, s02D};
	int inembed[2] = {s02D, s02D};
	int onembed[2] = {s02D, sh0};
	if (!checkCufftOk(cufftPlanMany(
			&plan_2d, 2, n_dims,
			inembed, 1, s02D * s02D,
			onembed, 1, s02D * sh0,
			CUFFT_R2C, B_slices), "cufftPlanMany(2D R2C)", verbose))
	{
		cleanup();
		return false;
	}
	has_plan = true;

	std::vector<GpuSliceMeta> h_meta(B_slices);
	std::vector<GpuSlicePrefilter> h_pf(B_slices);
	std::vector<GpuSliceBackproj> h_bp(B_slices);
	std::vector<float> h_rs_stream;
	if (!gpu_resident_stack)
	{
		h_rs_stream.resize(static_cast<size_t>(B_slices) * static_cast<size_t>(s02D) * static_cast<size_t>(s02D));
	}

	// Host staging buffers for Z-slab mode only
	std::vector<dComplex> h_slab_data;
	std::vector<double> h_slab_ctf;
	const bool full_res = isFullVolumeResident();
	if (!full_res)
	{
		const size_t slab_voxels = static_cast<size_t>(sh) * static_cast<size_t>(s) * static_cast<size_t>(impl_->zSlab);
		h_slab_data.resize(slab_voxels);
		h_slab_ctf.resize(slab_voxels);
	}

	bool logged_extract_self_check = false;

	auto verifyExtractBatch = [&](int n_batch, bool is_gpu_stack) {
		const size_t check_elems = static_cast<size_t>(n_batch) * static_cast<size_t>(s02D) * static_cast<size_t>(s02D);
		if (is_gpu_stack)
		{
			extractAndCropCenterKernel<<<n_batch, 256>>>(
					d_tomo_stack, w0, h0, s02D, do_circle_crop, d_meta_batch, d_rs_ref);
			if (!checkCudaOk(cudaGetLastError(), "extractAndCropCenterKernel(verify)", verbose))
			{
				cleanup();
				REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: legacy extractAndCropCenterKernel failed during self-check");
			}
		}
		else if (do_circle_crop)
		{
			if (!checkCudaOk(cudaMemcpy(d_rs_ref, h_rs_stream.data(), check_elems * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy(rs_ref_stream)", verbose))
			{
				cleanup();
				REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: H2D rs_ref copy failed during self-check");
			}
			cropCircleInplaceCenteredKernel<<<n_batch, 256>>>(s02D, d_rs_ref);
			if (!checkCudaOk(cudaGetLastError(), "cropCircleInplaceCenteredKernel(verify)", verbose))
			{
				cleanup();
				REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: legacy cropCircleInplaceCenteredKernel failed during self-check");
			}
		}
		else
		{
			return;
		}

		if (!checkCudaOk(cudaMemset(d_verify_bad_flag, 0, sizeof(int)), "cudaMemset(verify_bad_flag)", verbose))
		{
			cleanup();
			REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: cudaMemset(verify_bad_flag) failed");
		}
		verifyBuffersMaxAbsKernel<float><<<kVerifyBlocks, 256>>>(
				d_rs_batch, d_rs_ref, check_elems, d_verify_block_max, d_verify_bad_flag);
		if (!checkCudaOk(cudaGetLastError(), "verifyBuffersMaxAbsKernel", verbose))
		{
			cleanup();
			REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: verifyBuffersMaxAbsKernel failed");
		}

		double h_block_max[kVerifyBlocks];
		int h_bad = 0;
		if (!checkCudaOk(cudaMemcpy(h_block_max, d_verify_block_max, sizeof(h_block_max), cudaMemcpyDeviceToHost), "cudaMemcpy(verify_block_max)", verbose) ||
		    !checkCudaOk(cudaMemcpy(&h_bad, d_verify_bad_flag, sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy(verify_bad_flag)", verbose))
		{
			cleanup();
			REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: D2H copy failed during extract self-check");
		}

		double max_abs = 0.0;
		for (int b = 0; b < kVerifyBlocks; b++)
		{
			if (h_block_max[b] > max_abs) max_abs = h_block_max[b];
		}

		constexpr double kTol = std::is_same<float, double>::value ? 1e-12 : 1e-5;
		if (h_bad != 0 || !std::isfinite(max_abs) || !(max_abs <= kTol))
		{
			cleanup();
			REPORT_ERROR_STR("relion_tomo_reconstruct_particle GPU: extractAndCropCenter self-check FAILED (max_abs="
					<< max_abs << ", non_finite=" << h_bad << ", tol=" << kTol << ")");
		}
		if (verbose && !logged_extract_self_check)
		{
			std::cout << " + relion_tomo_reconstruct_particle GPU: extractAndCropCenter self-check PASSED (max_abs="
			          << max_abs << ", tol=" << kTol << ")" << std::endl;
			logged_extract_self_check = true;
		}
	};

	auto prepareBatchSlices = [&](
			const std::vector<HostSliceEntry>& hSlices,
			size_t offset,
			int n_batch,
			cuComplex* dst_fs,
			float* dst_wgh)
	{
		for (int i = 0; i < n_batch; i++)
		{
			h_meta[i] = hSlices[offset + static_cast<size_t>(i)].meta;
		}

		if (!checkCudaOk(cudaMemcpy(d_meta_batch, h_meta.data(), static_cast<size_t>(n_batch) * sizeof(GpuSliceMeta), cudaMemcpyHostToDevice), "cudaMemcpy(meta)", verbose))
		{
			cleanup();
			REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: H2D metadata copy failed during accumulation");
		}

		// Zero tail slots of d_rs_batch on partial last batch so cuFFT never sees uninitialized NaNs
		if (n_batch < B_slices)
		{
			const size_t used_elems = static_cast<size_t>(n_batch) * static_cast<size_t>(s02D) * static_cast<size_t>(s02D);
			const size_t tail_bytes = (static_cast<size_t>(B_slices - n_batch)) * static_cast<size_t>(s02D) * static_cast<size_t>(s02D) * sizeof(float);
			if (!checkCudaOk(cudaMemset(d_rs_batch + used_elems, 0, tail_bytes), "cudaMemset(rs_tail)", verbose))
			{
				cleanup();
				REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: cudaMemset(rs_tail) failed during accumulation");
			}
		}

		// Step A: Extract squares + center-shift + optional circle crop
		if (gpu_resident_stack)
		{
			if (extract_opt == 0)
			{
				extractAndCropCenterKernel<<<n_batch, 256>>>(
						d_tomo_stack, w0, h0, s02D, do_circle_crop, d_meta_batch, d_rs_batch);
				if (!checkCudaOk(cudaGetLastError(), "extractAndCropCenterKernel", verbose))
				{
					cleanup();
					REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: extractAndCropCenterKernel failed");
				}
			}
			else if (!do_circle_crop)
			{
				const dim3 block(32, 8, 1);
				const dim3 grid(crop_grid_x, crop_grid_y, n_batch);
				extractCenter2DKernel<<<grid, block>>>(
						d_tomo_stack, w0, h0, s02D, d_meta_batch, d_rs_batch);
				if (!checkCudaOk(cudaGetLastError(), "extractCenter2DKernel", verbose))
				{
					cleanup();
					REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: extractCenter2DKernel failed");
				}
			}
			else
			{
				const dim3 block(32, 8, 1);
				const dim3 grid(crop_grid_x, crop_grid_y, n_batch);
				extractAndReduceOutside2DKernel<<<grid, block>>>(
						d_tomo_stack, w0, h0, s02D, d_meta_batch, impl_->d_crop_mask,
						d_rs_batch, d_block_sum, d_block_cnt);
				if (!checkCudaOk(cudaGetLastError(), "extractAndReduceOutside2DKernel", verbose))
				{
					cleanup();
					REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: extractAndReduceOutside2DKernel failed");
				}
				finalizeMeanOutsideKernel<<<n_batch, 256>>>(
						d_block_sum, d_block_cnt, crop_blocks_per_slice, d_mean_outside);
				if (!checkCudaOk(cudaGetLastError(), "finalizeMeanOutsideKernel", verbose))
				{
					cleanup();
					REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: finalizeMeanOutsideKernel failed");
				}
				applyCropMask2DKernel<<<grid, block>>>(
						s02D, impl_->d_crop_mask, d_mean_outside, d_rs_batch);
				if (!checkCudaOk(cudaGetLastError(), "applyCropMask2DKernel", verbose))
				{
					cleanup();
					REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: applyCropMask2DKernel failed");
				}
			}

			if (extract_opt == 2)
			{
				verifyExtractBatch(n_batch, true);
			}
		}
		else
		{
			const int half_s02D = s02D / 2;
			const size_t frame_stride = static_cast<size_t>(w0) * static_cast<size_t>(h0);
			const size_t slice_elems = static_cast<size_t>(s02D) * static_cast<size_t>(s02D);
			const int ext_threads = std::max(1, std::min(cpu_threads, n_batch));
			#pragma omp parallel for num_threads(ext_threads) schedule(static)
			for (int i = 0; i < n_batch; i++)
			{
				const GpuSliceMeta& m = h_meta[i];
				const float* src = tomogram.stack.data + static_cast<size_t>(m.frame) * frame_stride;
				float* dst = h_rs_stream.data() + static_cast<size_t>(i) * slice_elems;
				for (int y_out = 0; y_out < s02D; y_out++)
				{
					const int y_sum = y_out + half_s02D;
					const int y_in = (y_sum < s02D) ? y_sum : (y_sum - s02D);
					int sy = y_in + m.origin_y;
					if (sy < 0) sy = 0;
					else if (sy >= h0) sy = h0 - 1;
					const float* src_row = src + static_cast<size_t>(sy) * static_cast<size_t>(w0);
					float* dst_row = dst + static_cast<size_t>(y_out) * static_cast<size_t>(s02D);
					for (int x_out = 0; x_out < s02D; x_out++)
					{
						const int x_sum = x_out + half_s02D;
						const int x_in = (x_sum < s02D) ? x_sum : (x_sum - s02D);
						int sx = x_in + m.origin_x;
						if (sx < 0) sx = 0;
						else if (sx >= w0) sx = w0 - 1;
						dst_row[x_out] = src_row[sx];
					}
				}
			}
			const size_t used_bytes = static_cast<size_t>(n_batch) * slice_elems * sizeof(float);
			if (!checkCudaOk(cudaMemcpy(d_rs_batch, h_rs_stream.data(), used_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(rs_stream)", verbose))
			{
				cleanup();
				REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: H2D rs_stream copy failed");
			}
			if (do_circle_crop)
			{
				if (extract_opt == 0)
				{
					cropCircleInplaceCenteredKernel<<<n_batch, 256>>>(s02D, d_rs_batch);
					if (!checkCudaOk(cudaGetLastError(), "cropCircleInplaceCenteredKernel", verbose))
					{
						cleanup();
						REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: cropCircleInplaceCenteredKernel failed");
					}
				}
				else
				{
					const dim3 block(32, 8, 1);
					const dim3 grid(crop_grid_x, crop_grid_y, n_batch);
					reduceOutsideInplace2DKernel<<<grid, block>>>(
							s02D, impl_->d_crop_mask, d_rs_batch, d_block_sum, d_block_cnt);
					if (!checkCudaOk(cudaGetLastError(), "reduceOutsideInplace2DKernel", verbose))
					{
						cleanup();
						REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: reduceOutsideInplace2DKernel failed");
					}
					finalizeMeanOutsideKernel<<<n_batch, 256>>>(
							d_block_sum, d_block_cnt, crop_blocks_per_slice, d_mean_outside);
					if (!checkCudaOk(cudaGetLastError(), "finalizeMeanOutsideKernel", verbose))
					{
						cleanup();
						REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: finalizeMeanOutsideKernel failed");
					}
					applyCropMask2DKernel<<<grid, block>>>(
							s02D, impl_->d_crop_mask, d_mean_outside, d_rs_batch);
					if (!checkCudaOk(cudaGetLastError(), "applyCropMask2DKernel", verbose))
					{
						cleanup();
						REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: applyCropMask2DKernel failed");
					}
					if (extract_opt == 2)
					{
						verifyExtractBatch(n_batch, false);
					}
				}
			}
		}

		// Step B: Batched 2D R2C FFT
		if (!checkCufftOk(cufftExecR2C(plan_2d, d_rs_batch, d_fs_raw_batch), "cufftExecR2C", verbose))
		{
			cleanup();
			REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: cufftExecR2C failed during accumulation");
		}

		// Step C: Fused Fourier crop + norm + phase shift + CTF + dose + xRanges + antisymm + whiten
		{
			const dim3 block(16, 16, 1);
			const dim3 grid((sh + 15) / 16, (s + 15) / 16, n_batch);
			postFftPrepSliceKernel<<<grid, block>>>(
					d_fs_raw_batch, s02D, sh0,
					s, sh, binning, binnedPixelSize,
					do_ctf, flip_value,
					d_meta_batch, d_doseWeights, d_xRanges,
					d_noiseWeights, d_symmetrical, d_phaseShift,
					dst_fs, dst_wgh);
			if (!checkCudaOk(cudaGetLastError(), "postFftPrepSliceKernel", verbose))
			{
				cleanup();
				REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: postFftPrepSliceKernel failed");
			}
		}
	};

	auto backprojectBatch = [&](
			const cuComplex* src_fs,
			const float* src_wgh,
			const GpuSlicePrefilter* src_pf,
			const GpuSliceBackproj* src_bp,
			int n_batch,
			int maxFreq_batch,
			bool plane_normals_ok,
			int z0,
			int z_len,
			cuDoubleComplex* dst_data,
			double* dst_ctf)
	{
		if (maxFreq_batch < 0) return;

		const int plane_mode = reconPartPlaneMode();
		const bool use_plane = plane_normals_ok && ((plane_mode == 2) || (plane_mode == 1 && s >= 128));
		if (use_plane)
		{
			const int half_s = s / 2;
			const int R_batch = std::min(maxFreq_batch, s - half_s);
			const int W_batch = 2 * R_batch + 1;
			const dim3 block(16, 16, 1);
			const dim3 grid((W_batch + 15) / 16, (W_batch + 15) / 16, n_batch);
			backprojectExactPlaneFP64Kernel<<<grid, block>>>(
					src_fs, src_wgh,
					src_bp,
					s, sh, z0, z_len,
					dst_data, dst_ctf);
			if (!checkCudaOk(cudaGetLastError(), "backprojectExactPlaneFP64Kernel", verbose))
			{
				cleanup();
				REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: backprojectExactPlaneFP64Kernel failed");
			}
		}
		else
		{
			const dim3 block(32, 8, 1);
			const dim3 grid((sh + 31) / 32, (s + 7) / 8, z_len);
			backprojectGatherFP64Kernel<<<grid, block>>>(
					src_fs, src_wgh,
					src_pf, src_bp,
					n_batch, maxFreq_batch,
					s, sh, z0, z_len,
					dst_data, dst_ctf);
			if (!checkCudaOk(cudaGetLastError(), "backprojectGatherFP64Kernel", verbose))
			{
				cleanup();
				REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: backprojectGatherFP64Kernel failed");
			}
		}
	};

	// 5. Execute per-half accumulation (strictly sequential across halves).
	// - In full-volume mode: half h accumulates directly into isolated d_data[h] / d_ctf[h].
	// - In Z-slab mode: only slot 0 (d_data[0] / d_ctf[0]) is allocated, cleanly zeroed
	//   before every Z-slab and between halves, and added into hostDataImgFS[h] / hostCtfImgFS[h].
	//   When multiple Z-slabs are required and all slices of half h fit in <= 50% of remaining
	//   free VRAM, precompute extraction + 2D FFT + postFftPrepSliceKernel ONCE per half and
	//   reuse (d_fs_cache, d_wgh_cache) across all Z-slabs.
	const int z_step = impl_->zSlab;
	const size_t slice_fs_elems = static_cast<size_t>(s) * static_cast<size_t>(sh);

	for (int h = 0; h < halfCount; h++)
	{
		const std::vector<HostSliceEntry>& hSlices = slicesByHalf[h];
		const size_t n_total = hSlices.size();
		if (n_total == 0) continue;

		cuDoubleComplex* const d_target_data = full_res ? impl_->d_data[h] : impl_->d_data[0];
		double* const d_target_ctf = full_res ? impl_->d_ctf[h] : impl_->d_ctf[0];

		bool use_slice_cache = false;
		if (!full_res && z_step < s)
		{
			const size_t cache_fs_bytes = n_total * slice_fs_elems * sizeof(cuComplex);
			const size_t cache_wgh_bytes = n_total * slice_fs_elems * sizeof(float);
			const size_t cache_pf_bytes = n_total * sizeof(GpuSlicePrefilter);
			const size_t cache_bp_bytes = n_total * sizeof(GpuSliceBackproj);
			const size_t cache_total_bytes = cache_fs_bytes + cache_wgh_bytes + cache_pf_bytes + cache_bp_bytes;
			const size_t free_now = queryFreeVramBytes();

			if (cache_total_bytes <= static_cast<size_t>(0.50 * static_cast<double>(free_now)))
			{
				if (cudaMalloc(&d_fs_cache, cache_fs_bytes) == cudaSuccess &&
				    cudaMalloc(&d_wgh_cache, cache_wgh_bytes) == cudaSuccess &&
				    cudaMalloc(&d_pf_cache, cache_pf_bytes) == cudaSuccess &&
				    cudaMalloc(&d_bp_cache, cache_bp_bytes) == cudaSuccess)
				{
					use_slice_cache = true;
				}
				else
				{
					cudaGetLastError();
					freeHalfCache();
				}
			}
		}

		if (use_slice_cache)
		{
			// Precompute all slices for half h ONCE into (d_fs_cache, d_wgh_cache)
			std::vector<GpuSlicePrefilter> h_pf_all(n_total);
			std::vector<GpuSliceBackproj> h_bp_all(n_total);
			const size_t num_batches = (n_total + static_cast<size_t>(B_slices) - 1) / static_cast<size_t>(B_slices);
			std::vector<int> batch_maxFreq(num_batches, -1);
			std::vector<bool> batch_normals_ok(num_batches, true);

			for (size_t b_idx = 0; b_idx < num_batches; b_idx++)
			{
				const size_t offset = b_idx * static_cast<size_t>(B_slices);
				const int n_batch = static_cast<int>(std::min<size_t>(static_cast<size_t>(B_slices), n_total - offset));
				int maxFreq_batch = -1;
				bool plane_normals_ok = true;
				for (int i = 0; i < n_batch; i++)
				{
					const HostSliceEntry& e = hSlices[offset + static_cast<size_t>(i)];
					h_pf_all[offset + static_cast<size_t>(i)] = e.pf;
					h_bp_all[offset + static_cast<size_t>(i)] = e.bp;
					if (e.bp.maxFreq > maxFreq_batch) maxFreq_batch = e.bp.maxFreq;
					const double max_n = std::max(std::abs(e.bp.m20),
							std::max(std::abs(e.bp.m21), std::abs(e.bp.m22)));
					if (!std::isfinite(e.bp.m20) || !std::isfinite(e.bp.m21) || !std::isfinite(e.bp.m22) ||
					    !(max_n >= 1e-6))
					{
						plane_normals_ok = false;
					}
				}
				batch_maxFreq[b_idx] = maxFreq_batch;
				batch_normals_ok[b_idx] = plane_normals_ok;

				prepareBatchSlices(
						hSlices, offset, n_batch,
						d_fs_cache + offset * slice_fs_elems,
						d_wgh_cache + offset * slice_fs_elems);
			}

			if (!checkCudaOk(cudaMemcpy(d_pf_cache, h_pf_all.data(), n_total * sizeof(GpuSlicePrefilter), cudaMemcpyHostToDevice), "cudaMemcpy(pf_cache)", verbose) ||
			    !checkCudaOk(cudaMemcpy(d_bp_cache, h_bp_all.data(), n_total * sizeof(GpuSliceBackproj), cudaMemcpyHostToDevice), "cudaMemcpy(bp_cache)", verbose))
			{
				cleanup();
				REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: H2D cache metadata copy failed");
			}

			for (int z0 = 0; z0 < s; z0 += z_step)
			{
				const int z_len = std::min(z_step, s - z0);
				const size_t slab_voxels = static_cast<size_t>(sh) * static_cast<size_t>(s) * static_cast<size_t>(z_len);

				if (!checkCudaOk(cudaMemset(d_target_data, 0, slab_voxels * sizeof(cuDoubleComplex)), "cudaMemset(slab_data)", verbose) ||
				    !checkCudaOk(cudaMemset(d_target_ctf, 0, slab_voxels * sizeof(double)), "cudaMemset(slab_ctf)", verbose))
				{
					cleanup();
					REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: cudaMemset failed during Z-slab accumulation");
				}

				for (size_t b_idx = 0; b_idx < num_batches; b_idx++)
				{
					const size_t offset = b_idx * static_cast<size_t>(B_slices);
					const int n_batch = static_cast<int>(std::min<size_t>(static_cast<size_t>(B_slices), n_total - offset));
					backprojectBatch(
							d_fs_cache + offset * slice_fs_elems,
							d_wgh_cache + offset * slice_fs_elems,
							d_pf_cache + offset,
							d_bp_cache + offset,
							n_batch, batch_maxFreq[b_idx], batch_normals_ok[b_idx],
							z0, z_len, d_target_data, d_target_ctf);
				}

				if (!checkCudaOk(cudaMemcpy(h_slab_data.data(), d_target_data, slab_voxels * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost), "cudaMemcpy(slab_data_d2h)", verbose) ||
				    !checkCudaOk(cudaMemcpy(h_slab_ctf.data(), d_target_ctf, slab_voxels * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy(slab_ctf_d2h)", verbose))
				{
					cleanup();
					REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: Z-slab D2H copy failed");
				}
				const size_t dst_off = static_cast<size_t>(z0) * static_cast<size_t>(s) * static_cast<size_t>(sh);
				for (size_t i = 0; i < slab_voxels; i++)
				{
					hostDataImgFS[h].data[dst_off + i] += h_slab_data[i];
					hostCtfImgFS[h].data[dst_off + i] += h_slab_ctf[i];
				}
			}

			freeHalfCache();
		}
		else
		{
			for (int z0 = 0; z0 < s; z0 += z_step)
			{
				const int z_len = std::min(z_step, s - z0);
				const size_t slab_voxels = static_cast<size_t>(sh) * static_cast<size_t>(s) * static_cast<size_t>(z_len);

				if (!full_res)
				{
					if (!checkCudaOk(cudaMemset(d_target_data, 0, slab_voxels * sizeof(cuDoubleComplex)), "cudaMemset(slab_data)", verbose) ||
					    !checkCudaOk(cudaMemset(d_target_ctf, 0, slab_voxels * sizeof(double)), "cudaMemset(slab_ctf)", verbose))
					{
						cleanup();
						REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: cudaMemset failed during Z-slab accumulation");
					}
				}

				for (size_t offset = 0; offset < n_total; offset += static_cast<size_t>(B_slices))
				{
					const int n_batch = static_cast<int>(std::min<size_t>(static_cast<size_t>(B_slices), n_total - offset));
					int maxFreq_batch = -1;
					bool plane_normals_ok = true;
					for (int i = 0; i < n_batch; i++)
					{
						const HostSliceEntry& e = hSlices[offset + static_cast<size_t>(i)];
						h_pf[i] = e.pf;
						h_bp[i] = e.bp;
						if (e.bp.maxFreq > maxFreq_batch) maxFreq_batch = e.bp.maxFreq;
						const double max_n = std::max(std::abs(e.bp.m20),
								std::max(std::abs(e.bp.m21), std::abs(e.bp.m22)));
						if (!std::isfinite(e.bp.m20) || !std::isfinite(e.bp.m21) || !std::isfinite(e.bp.m22) ||
						    !(max_n >= 1e-6))
						{
							plane_normals_ok = false;
						}
					}

					if (!checkCudaOk(cudaMemcpy(d_pf_batch, h_pf.data(), static_cast<size_t>(n_batch) * sizeof(GpuSlicePrefilter), cudaMemcpyHostToDevice), "cudaMemcpy(pf)", verbose) ||
					    !checkCudaOk(cudaMemcpy(d_bp_batch, h_bp.data(), static_cast<size_t>(n_batch) * sizeof(GpuSliceBackproj), cudaMemcpyHostToDevice), "cudaMemcpy(bp)", verbose))
					{
						cleanup();
						REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: H2D metadata copy failed during accumulation");
					}

					prepareBatchSlices(hSlices, offset, n_batch, d_fs_batch, d_wgh_batch);
					backprojectBatch(
							d_fs_batch, d_wgh_batch, d_pf_batch, d_bp_batch,
							n_batch, maxFreq_batch, plane_normals_ok,
							z0, z_len, d_target_data, d_target_ctf);
				}

				if (!full_res)
				{
					if (!checkCudaOk(cudaMemcpy(h_slab_data.data(), d_target_data, slab_voxels * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost), "cudaMemcpy(slab_data_d2h)", verbose) ||
					    !checkCudaOk(cudaMemcpy(h_slab_ctf.data(), d_target_ctf, slab_voxels * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy(slab_ctf_d2h)", verbose))
					{
						cleanup();
						REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: Z-slab D2H copy failed");
					}
					const size_t dst_off = static_cast<size_t>(z0) * static_cast<size_t>(s) * static_cast<size_t>(sh);
					for (size_t i = 0; i < slab_voxels; i++)
					{
						hostDataImgFS[h].data[dst_off + i] += h_slab_data[i];
						hostCtfImgFS[h].data[dst_off + i] += h_slab_ctf[i];
					}
				}
			}
		}
	} // halves

	if (!checkCudaOk(cudaDeviceSynchronize(), "cudaDeviceSynchronize(processTomogram)", verbose))
	{
		cleanup();
		REPORT_ERROR("relion_tomo_reconstruct_particle GPU fatal error: cudaDeviceSynchronize failed after accumulation");
	}

	cleanup();
	return true;
}

// -----------------------------------------------------------------------------
// Rank-0 FP64 GPU Finalise Functions
// -----------------------------------------------------------------------------

bool gpuSymmetriseFS(
		BufferedImage<dComplex>& dataImgFS,
		BufferedImage<double>& ctfImgFS,
		const std::vector<gravis::d4Matrix>& symmetryMatrices,
		bool verbose)
{
	const int sc = static_cast<int>(symmetryMatrices.size());
	if (sc <= 0) return true;

	const int wh = dataImgFS.xdim;
	const int w = 2 * (wh - 1);
	const int h = dataImgFS.ydim;
	const int d = dataImgFS.zdim;
	const size_t voxels = static_cast<size_t>(wh) * static_cast<size_t>(h) * static_cast<size_t>(d);

	const size_t peak_bytes = 2ULL * voxels * sizeof(cuDoubleComplex) + static_cast<size_t>(sc) * sizeof(SymMatDevice);
	const size_t free_vram = queryFreeVramBytes();
	if (peak_bytes > static_cast<size_t>(0.75 * static_cast<double>(free_vram)))
	{
		if (verbose)
		{
			std::cout << " + relion_tomo_reconstruct_particle GPU: symmetrise requires "
			          << (peak_bytes / (1024ULL * 1024ULL)) << " MiB (> 75% of "
			          << (free_vram / (1024ULL * 1024ULL)) << " MiB free); using CPU." << std::endl;
		}
		return false;
	}

	std::vector<SymMatDevice> h_mats(sc);
	for (int i = 0; i < sc; i++)
	{
		const gravis::d4Matrix& R = symmetryMatrices[i];
		h_mats[i].r00 = R(0, 0); h_mats[i].r01 = R(0, 1); h_mats[i].r02 = R(0, 2);
		h_mats[i].r10 = R(1, 0); h_mats[i].r11 = R(1, 1); h_mats[i].r12 = R(1, 2);
		h_mats[i].r20 = R(2, 0); h_mats[i].r21 = R(2, 1); h_mats[i].r22 = R(2, 2);
		h_mats[i].t0 = R(0, 3);  h_mats[i].t1 = R(1, 3);  h_mats[i].t2 = R(2, 3);
	}

	SymMatDevice* d_mats = nullptr;
	cuDoubleComplex* d_cin = nullptr;
	cuDoubleComplex* d_cout = nullptr;
	double* d_rin = nullptr;
	double* d_rout = nullptr;

	auto cleanup = [&]() {
		safeCudaFree(d_rout);
		safeCudaFree(d_rin);
		safeCudaFree(d_cout);
		safeCudaFree(d_cin);
		safeCudaFree(d_mats);
	};

	const dim3 block(16, 16, 1);
	const dim3 grid((wh + 15) / 16, (h + 15) / 16, d);

	if (!checkCudaOk(cudaMalloc(&d_mats, static_cast<size_t>(sc) * sizeof(SymMatDevice)), "cudaMalloc(sym_mats)", verbose) ||
	    !checkCudaOk(cudaMemcpy(d_mats, h_mats.data(), static_cast<size_t>(sc) * sizeof(SymMatDevice), cudaMemcpyHostToDevice), "cudaMemcpy(sym_mats)", verbose))
	{
		cleanup();
		return false;
	}

	// Complex data volume first (freed before real CTF volume to minimize peak VRAM)
	if (!checkCudaOk(cudaMalloc(&d_cin, voxels * sizeof(cuDoubleComplex)), "cudaMalloc(sym_cin)", verbose) ||
	    !checkCudaOk(cudaMalloc(&d_cout, voxels * sizeof(cuDoubleComplex)), "cudaMalloc(sym_cout)", verbose) ||
	    !checkCudaOk(cudaMemcpy(d_cin, dataImgFS.data, voxels * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice), "cudaMemcpy(sym_cin)", verbose))
	{
		cleanup();
		return false;
	}

	symmetriseFSComplexKernel<<<grid, block>>>(d_cin, d_cout, d_mats, sc, w, wh, h, d);
	if (!checkCudaOk(cudaGetLastError(), "symmetriseFSComplexKernel", verbose) ||
	    !checkCudaOk(cudaDeviceSynchronize(), "cudaDeviceSynchronize(sym_complex)", verbose))
	{
		cleanup();
		return false;
	}

	BufferedImage<dComplex> outData(wh, h, d);
	if (!checkCudaOk(cudaMemcpy(outData.data, d_cout, voxels * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost), "cudaMemcpy(sym_cout)", verbose))
	{
		cleanup();
		return false;
	}
	safeCudaFree(d_cout);
	safeCudaFree(d_cin);

	// Real CTF weight volume second
	if (!checkCudaOk(cudaMalloc(&d_rin, voxels * sizeof(double)), "cudaMalloc(sym_rin)", verbose) ||
	    !checkCudaOk(cudaMalloc(&d_rout, voxels * sizeof(double)), "cudaMalloc(sym_rout)", verbose) ||
	    !checkCudaOk(cudaMemcpy(d_rin, ctfImgFS.data, voxels * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy(sym_rin)", verbose))
	{
		cleanup();
		return false;
	}

	symmetriseFSRealKernel<<<grid, block>>>(d_rin, d_rout, d_mats, sc, wh, h, d);
	if (!checkCudaOk(cudaGetLastError(), "symmetriseFSRealKernel", verbose) ||
	    !checkCudaOk(cudaDeviceSynchronize(), "cudaDeviceSynchronize(sym_real)", verbose))
	{
		cleanup();
		return false;
	}

	BufferedImage<double> outCtf(wh, h, d);
	if (!checkCudaOk(cudaMemcpy(outCtf.data, d_rout, voxels * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy(sym_rout)", verbose))
	{
		cleanup();
		return false;
	}

	cleanup();
	dataImgFS = outData;
	ctfImgFS = outCtf;
	return true;
}

// -----------------------------------------------------------------------------
// TomoReconPartFinaliseGpuSession Implementation
// -----------------------------------------------------------------------------

struct TomoReconPartFinaliseGpuSession::Impl
{
	bool valid = false;
	bool has_heuristic = false;
	int w = 0;
	int wh = 0;
	int h = 0;
	int d = 0;

	cufftHandle plan_z2d = 0;
	cufftHandle plan_d2z = 0;
	bool has_z2d = false;
	bool has_d2z = false;

	cuDoubleComplex* d_fs = nullptr;
	double* d_ctf = nullptr;
	double* d_rs = nullptr;
	void* d_work = nullptr;
	double* d_slice_avg = nullptr;
	double* d_slice_wgh = nullptr;
	double* d_rad_avg = nullptr;
};

TomoReconPartFinaliseGpuSession::TomoReconPartFinaliseGpuSession()
: impl_(new Impl())
{}

TomoReconPartFinaliseGpuSession::~TomoReconPartFinaliseGpuSession()
{
	release();
	delete impl_;
	impl_ = nullptr;
}

void TomoReconPartFinaliseGpuSession::release()
{
	safeCudaFree(impl_->d_rad_avg);
	safeCudaFree(impl_->d_slice_wgh);
	safeCudaFree(impl_->d_slice_avg);
	safeCudaFree(impl_->d_work);
	safeCudaFree(impl_->d_rs);
	safeCudaFree(impl_->d_ctf);
	safeCudaFree(impl_->d_fs);
	if (impl_->has_d2z)
	{
		cufftDestroy(impl_->plan_d2z);
		impl_->has_d2z = false;
	}
	if (impl_->has_z2d)
	{
		cufftDestroy(impl_->plan_z2d);
		impl_->has_z2d = false;
	}
	impl_->valid = false;
	impl_->has_heuristic = false;
	impl_->w = 0;
	impl_->wh = 0;
	impl_->h = 0;
	impl_->d = 0;
}

bool TomoReconPartFinaliseGpuSession::isAllocatedFor(int w, int h, int d) const
{
	return impl_->valid && impl_->w == w && impl_->h == h && impl_->d == d;
}

bool TomoReconPartFinaliseGpuSession::ensureAllocated(int w, int h, int d, bool needHeuristic, bool verbose)
{
	if (w <= 0 || h <= 0 || d <= 0) return false;
	const int wh = w / 2 + 1;

	if (impl_->valid && impl_->w == w && impl_->h == h && impl_->d == d)
	{
		if (!needHeuristic || impl_->has_heuristic)
		{
			return true;
		}
		const size_t slice_rad_bytes = static_cast<size_t>(d) * static_cast<size_t>(wh) * sizeof(double);
		const size_t rad_bytes = 2ULL * slice_rad_bytes + static_cast<size_t>(wh) * sizeof(double);
		if (rad_bytes > static_cast<size_t>(0.75 * static_cast<double>(queryFreeVramBytes())))
		{
			return false;
		}
		if (!checkCudaOk(cudaMalloc(&impl_->d_slice_avg, slice_rad_bytes), "cudaMalloc(slice_avg)", verbose) ||
		    !checkCudaOk(cudaMalloc(&impl_->d_slice_wgh, slice_rad_bytes), "cudaMalloc(slice_wgh)", verbose) ||
		    !checkCudaOk(cudaMalloc(&impl_->d_rad_avg, static_cast<size_t>(wh) * sizeof(double)), "cudaMalloc(rad_avg)", verbose))
		{
			safeCudaFree(impl_->d_rad_avg);
			safeCudaFree(impl_->d_slice_wgh);
			safeCudaFree(impl_->d_slice_avg);
			return false;
		}
		impl_->has_heuristic = true;
		return true;
	}

	release();

	const size_t fs_elems = static_cast<size_t>(wh) * static_cast<size_t>(h) * static_cast<size_t>(d);
	const size_t rs_elems = static_cast<size_t>(w) * static_cast<size_t>(h) * static_cast<size_t>(d);

	// Create manual-workarea 3D FP64 plans so both share one workspace and exact VRAM is known upfront
	size_t ws_z2d = 0, ws_d2z = 0;
	if (!checkCufftOk(cufftCreate(&impl_->plan_z2d), "cufftCreate(Z2D)", verbose)) { release(); return false; }
	impl_->has_z2d = true;
	if (!checkCufftOk(cufftSetAutoAllocation(impl_->plan_z2d, 0), "cufftSetAutoAllocation(Z2D)", verbose) ||
	    !checkCufftOk(cufftMakePlan3d(impl_->plan_z2d, d, h, w, CUFFT_Z2D, &ws_z2d), "cufftMakePlan3d(Z2D)", verbose))
	{
		release();
		return false;
	}

	if (!checkCufftOk(cufftCreate(&impl_->plan_d2z), "cufftCreate(D2Z)", verbose)) { release(); return false; }
	impl_->has_d2z = true;
	if (!checkCufftOk(cufftSetAutoAllocation(impl_->plan_d2z, 0), "cufftSetAutoAllocation(D2Z)", verbose) ||
	    !checkCufftOk(cufftMakePlan3d(impl_->plan_d2z, d, h, w, CUFFT_D2Z, &ws_d2z), "cufftMakePlan3d(D2Z)", verbose))
	{
		release();
		return false;
	}

	const size_t ws_max = std::max(ws_z2d, ws_d2z);
	const size_t slice_rad_bytes = static_cast<size_t>(d) * static_cast<size_t>(wh) * sizeof(double);
	const size_t rad_bytes = needHeuristic
			? (2ULL * slice_rad_bytes + static_cast<size_t>(wh) * sizeof(double))
			: 0ULL;
	const size_t total_bytes =
			fs_elems * sizeof(cuDoubleComplex)
		  + fs_elems * sizeof(double)
		  + rs_elems * sizeof(double)
		  + ws_max
		  + rad_bytes;

	const size_t free_vram = queryFreeVramBytes();
	if (total_bytes > static_cast<size_t>(0.75 * static_cast<double>(free_vram)))
	{
		if (verbose)
		{
			std::cout << " + relion_tomo_reconstruct_particle GPU: 3D FP64 finalise requires "
			          << (total_bytes / (1024ULL * 1024ULL)) << " MiB (> 75% of "
			          << (free_vram / (1024ULL * 1024ULL)) << " MiB free); using CPU FFTW." << std::endl;
		}
		release();
		return false;
	}

	if (!checkCudaOk(cudaMalloc(&impl_->d_fs, fs_elems * sizeof(cuDoubleComplex)), "cudaMalloc(finalise_fs)", verbose) ||
	    !checkCudaOk(cudaMalloc(&impl_->d_ctf, fs_elems * sizeof(double)), "cudaMalloc(finalise_ctf)", verbose) ||
	    !checkCudaOk(cudaMalloc(&impl_->d_rs, rs_elems * sizeof(double)), "cudaMalloc(finalise_rs)", verbose))
	{
		release();
		return false;
	}

	if (ws_max > 0)
	{
		if (!checkCudaOk(cudaMalloc(&impl_->d_work, ws_max), "cudaMalloc(finalise_cufft_work)", verbose) ||
		    !checkCufftOk(cufftSetWorkArea(impl_->plan_z2d, impl_->d_work), "cufftSetWorkArea(Z2D)", verbose) ||
		    !checkCufftOk(cufftSetWorkArea(impl_->plan_d2z, impl_->d_work), "cufftSetWorkArea(D2Z)", verbose))
		{
			release();
			return false;
		}
	}

	if (needHeuristic)
	{
		if (!checkCudaOk(cudaMalloc(&impl_->d_slice_avg, slice_rad_bytes), "cudaMalloc(slice_avg)", verbose) ||
		    !checkCudaOk(cudaMalloc(&impl_->d_slice_wgh, slice_rad_bytes), "cudaMalloc(slice_wgh)", verbose) ||
		    !checkCudaOk(cudaMalloc(&impl_->d_rad_avg, static_cast<size_t>(wh) * sizeof(double)), "cudaMalloc(rad_avg)", verbose))
		{
			release();
			return false;
		}
		impl_->has_heuristic = true;
	}

	impl_->w = w;
	impl_->wh = wh;
	impl_->h = h;
	impl_->d = d;
	impl_->valid = true;
	return true;
}

bool gpuReconstruct3D(
		BufferedImage<double>& dataImgRS,
		BufferedImage<double>& dataImgDivRS,
		const BufferedImage<double>& ctfImgFS,
		const BufferedImage<dComplex>& dataImgFS,
		double SNR,
		bool verbose,
		TomoReconPartFinaliseGpuSession* session)
{
	const int wh = dataImgFS.xdim;
	const int w = 2 * (wh - 1);
	const int h = dataImgFS.ydim;
	const int d = dataImgFS.zdim;

	if (w <= 0 || h <= 0 || d <= 0) return false;
	if (dataImgRS.xdim != w || dataImgRS.ydim != h || dataImgRS.zdim != d ||
	    dataImgDivRS.xdim != w || dataImgDivRS.ydim != h || dataImgDivRS.zdim != d)
	{
		return false;
	}

	TomoReconPartFinaliseGpuSession localSession;
	TomoReconPartFinaliseGpuSession* activeSession = (session != nullptr) ? session : &localSession;
	const bool needHeuristic = (SNR <= 0.0);

	if (!activeSession->ensureAllocated(w, h, d, needHeuristic, verbose))
	{
		return false;
	}

	TomoReconPartFinaliseGpuSession::Impl* s = activeSession->impl();
	const size_t fs_elems = static_cast<size_t>(wh) * static_cast<size_t>(h) * static_cast<size_t>(d);
	const size_t rs_elems = static_cast<size_t>(w) * static_cast<size_t>(h) * static_cast<size_t>(d);
	const double inv_sqrtN = 1.0 / std::sqrt(static_cast<double>(rs_elems));

	auto failAndRelease = [&]() -> bool {
		activeSession->release();
		return false;
	};

	if (!checkCudaOk(cudaMemcpy(s->d_fs, dataImgFS.data, fs_elems * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice), "cudaMemcpy(finalise_fs)", verbose) ||
	    !checkCudaOk(cudaMemcpy(s->d_ctf, ctfImgFS.data, fs_elems * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy(finalise_ctf)", verbose))
	{
		return failAndRelease();
	}

	// Step 1: griddingCorrect3D_sinc2 (center shift -> Z2D -> inv_sqrtN / sinc^2)
	{
		const dim3 block(16, 16, 1);
		const dim3 grid_fs((wh + 15) / 16, (h + 15) / 16, d);
		centerShift3DFsKernel<<<grid_fs, block>>>(s->d_fs, wh, h, d);
		if (!checkCudaOk(cudaGetLastError(), "centerShift3DFsKernel", verbose)) return failAndRelease();

		if (!checkCufftOk(cufftExecZ2D(s->plan_z2d, s->d_fs, s->d_rs), "cufftExecZ2D(gridding)", verbose))
		{
			return failAndRelease();
		}

		const dim3 grid_rs((w + 15) / 16, (h + 15) / 16, d);
		griddingSinc2Kernel<<<grid_rs, block>>>(s->d_rs, w, h, d, inv_sqrtN);
		if (!checkCudaOk(cudaGetLastError(), "griddingSinc2Kernel", verbose)) return failAndRelease();

		if (!checkCudaOk(cudaMemcpy(dataImgRS.data, s->d_rs, rs_elems * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy(dataImgRS)", verbose))
		{
			return failAndRelease();
		}
	}

	// Step 2: ctfCorrect3D_Wiener (SNR > 0) or ctfCorrect3D_heuristic (SNR <= 0)
	if (!checkCufftOk(cufftExecD2Z(s->plan_d2z, s->d_rs, s->d_fs), "cufftExecD2Z(ctf_corr)", verbose))
	{
		return failAndRelease();
	}

	if (SNR > 0.0)
	{
		const int threads = 256;
		const int blocks = static_cast<int>((fs_elems + threads - 1) / threads);
		ctfWiener3DKernel<<<blocks, threads>>>(s->d_fs, s->d_ctf, fs_elems, 1.0 / SNR, inv_sqrtN);
		if (!checkCudaOk(cudaGetLastError(), "ctfWiener3DKernel", verbose)) return failAndRelease();
	}
	else
	{
		const size_t slice_rad_bytes = static_cast<size_t>(d) * static_cast<size_t>(wh) * sizeof(double);
		if (!checkCudaOk(cudaMemset(s->d_slice_avg, 0, slice_rad_bytes), "cudaMemset(slice_avg)", verbose) ||
		    !checkCudaOk(cudaMemset(s->d_slice_wgh, 0, slice_rad_bytes), "cudaMemset(slice_wgh)", verbose))
		{
			return failAndRelease();
		}

		radialAvg3DSliceKernel<<<d, 256>>>(s->d_ctf, wh, h, d, s->d_slice_avg, s->d_slice_wgh);
		if (!checkCudaOk(cudaGetLastError(), "radialAvg3DSliceKernel", verbose)) return failAndRelease();

		radialAvg3DFinaliseKernel<<<(wh + 255) / 256, 256>>>(s->d_slice_avg, s->d_slice_wgh, wh, d, s->d_rad_avg);
		if (!checkCudaOk(cudaGetLastError(), "radialAvg3DFinaliseKernel", verbose)) return failAndRelease();

		const dim3 block(16, 16, 1);
		const dim3 grid_fs((wh + 15) / 16, (h + 15) / 16, d);
		ctfHeuristic3DKernel<<<grid_fs, block>>>(s->d_fs, s->d_ctf, s->d_rad_avg, wh, h, d, 0.001, inv_sqrtN);
		if (!checkCudaOk(cudaGetLastError(), "ctfHeuristic3DKernel", verbose)) return failAndRelease();
	}

	if (!checkCufftOk(cufftExecZ2D(s->plan_z2d, s->d_fs, s->d_rs), "cufftExecZ2D(ctf_corr)", verbose))
	{
		return failAndRelease();
	}

	{
		const int threads = 256;
		const int blocks = static_cast<int>((rs_elems + threads - 1) / threads);
		scaleReal3DKernel<<<blocks, threads>>>(s->d_rs, rs_elems, inv_sqrtN);
		if (!checkCudaOk(cudaGetLastError(), "scaleReal3DKernel", verbose)) return failAndRelease();
	}

	if (!checkCudaOk(cudaDeviceSynchronize(), "cudaDeviceSynchronize(finalise_recon)", verbose) ||
	    !checkCudaOk(cudaMemcpy(dataImgDivRS.data, s->d_rs, rs_elems * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy(dataImgDivRS)", verbose))
	{
		return failAndRelease();
	}

	return true;
}

bool gpuTaper3D(
		BufferedImage<double>& img,
		double dist,
		bool do_subtract_mean,
		bool verbose)
{
	const int s = img.xdim;
	if (s <= 0 || img.ydim != s || img.zdim != s) return false;

	const size_t elems = static_cast<size_t>(s) * static_cast<size_t>(s) * static_cast<size_t>(s);
	const size_t needed = elems * sizeof(double) + 2ULL * static_cast<size_t>(s) * sizeof(double);
	const size_t free_vram = queryFreeVramBytes();
	if (needed > static_cast<size_t>(0.75 * static_cast<double>(free_vram)))
	{
		return false;
	}

	double* d_img = nullptr;
	double* d_slice_avg = nullptr;
	double* d_slice_wgh = nullptr;

	auto cleanup = [&]() {
		safeCudaFree(d_slice_wgh);
		safeCudaFree(d_slice_avg);
		safeCudaFree(d_img);
	};

	if (!checkCudaOk(cudaMalloc(&d_img, elems * sizeof(double)), "cudaMalloc(taper_img)", verbose) ||
	    !checkCudaOk(cudaMemcpy(d_img, img.data, elems * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy(taper_img)", verbose))
	{
		cleanup();
		return false;
	}

	double innerAvg = 0.0;
	if (do_subtract_mean)
	{
		if (!checkCudaOk(cudaMalloc(&d_slice_avg, static_cast<size_t>(s) * sizeof(double)), "cudaMalloc(taper_avg)", verbose) ||
		    !checkCudaOk(cudaMalloc(&d_slice_wgh, static_cast<size_t>(s) * sizeof(double)), "cudaMalloc(taper_wgh)", verbose))
		{
			cleanup();
			return false;
		}
		taperMeanSliceKernel<<<s, 256>>>(d_img, s, dist, d_slice_avg, d_slice_wgh);
		if (!checkCudaOk(cudaGetLastError(), "taperMeanSliceKernel", verbose))
		{
			cleanup();
			return false;
		}
		std::vector<double> h_avg(s), h_wgh(s);
		if (!checkCudaOk(cudaMemcpy(h_avg.data(), d_slice_avg, static_cast<size_t>(s) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy(taper_avg)", verbose) ||
		    !checkCudaOk(cudaMemcpy(h_wgh.data(), d_slice_wgh, static_cast<size_t>(s) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy(taper_wgh)", verbose))
		{
			cleanup();
			return false;
		}
		double totalAvg = 0.0, totalWgh = 0.0;
		for (int z = 0; z < s; z++)
		{
			totalAvg += h_avg[z];
			totalWgh += h_wgh[z];
		}
		if (totalWgh > 0.0) innerAvg = totalAvg / totalWgh;
	}

	const dim3 block(16, 16, 1);
	const dim3 grid((s + 15) / 16, (s + 15) / 16, s);
	taperApplyKernel<<<grid, block>>>(d_img, s, dist, innerAvg);
	if (!checkCudaOk(cudaGetLastError(), "taperApplyKernel", verbose) ||
	    !checkCudaOk(cudaDeviceSynchronize(), "cudaDeviceSynchronize(taper)", verbose) ||
	    !checkCudaOk(cudaMemcpy(img.data, d_img, elems * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy(taper_d2h)", verbose))
	{
		cleanup();
		return false;
	}

	cleanup();
	return true;
}

} // namespace relion_tomo

#endif // _CUDA_ENABLED
