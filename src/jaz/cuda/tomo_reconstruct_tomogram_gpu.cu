/***************************************************************************
 *
 * CUDA GPU acceleration for relion_tomo_reconstruct_tomogram[_mpi]:
 *  - Batched 2D cuFFT CTF modulation (applyCtf)
 *  - Z-slab-tiled real-space backprojection (backproject & backprojectPsf)
 *    with explicit software FP64 bilinear interpolation and FP64 accumulation
 *  - GPU 3D Wiener deconvolution (correct3D_RS) with automatic VRAM gating
 *
 ***************************************************************************/

#include "tomo_reconstruct_tomogram_gpu.h"
#include <src/error.h>

#ifdef _CUDA_ENABLED

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#define TOMO_RECON_PI 3.14159265358979323846
#define TOMO_RECON_PROJ_TILE 128

namespace relion_tomo
{
namespace
{

constexpr size_t kSafetyMarginBytes = 128ULL << 20;

inline void setFailReason(std::string* out, const std::string& msg)
{
	if (out != nullptr) *out = msg;
}

class ScopedDeviceGuard
{
public:
	explicit ScopedDeviceGuard(int dev_id) : prev_dev_(0), target_dev_(0), has_prev_(false), ok_(false)
	{
		has_prev_ = (cudaGetDevice(&prev_dev_) == cudaSuccess);
		if (cudaSetDevice(dev_id) == cudaSuccess)
		{
			target_dev_ = dev_id;
			ok_ = true;
		}
		else
		{
			cudaGetLastError();
		}
	}

	~ScopedDeviceGuard()
	{
		if (has_prev_ && (!ok_ || prev_dev_ != target_dev_))
		{
			cudaSetDevice(prev_dev_);
		}
	}

	bool ok() const { return ok_; }

private:
	int prev_dev_;
	int target_dev_;
	bool has_prev_;
	bool ok_;
};

inline size_t queryUsableVramBytes(size_t min_free_gpu_bytes)
{
	size_t free_b = 0, total_b = 0;
	if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
	{
		cudaGetLastError();
		return 0;
	}
	const size_t reserve = min_free_gpu_bytes + kSafetyMarginBytes;
	return (free_b > reserve) ? (free_b - reserve) : 0;
}

struct TomoReconPsfProj
{
	double r00, r01, r02, r03;
	double r10, r11, r12, r13;
	double ox, oy;
};

__device__ __forceinline__ double devGetTaperWeight2D(
	double x, double y, int w, int h, double falloff, double dist)
{
	double wx = 1.0;
	double wy = 1.0;

	if (x < dist)
	{
		return 0.0;
	}
	else if (x < dist + falloff)
	{
		wx *= (1.0 - cos(TOMO_RECON_PI * (x + 1.0 - dist) / falloff)) * 0.5;
	}

	const double wd = static_cast<double>(w);
	if (x >= wd - dist)
	{
		return 0.0;
	}
	if (x >= wd - dist - falloff)
	{
		wx *= (1.0 - cos(TOMO_RECON_PI * (wd - dist - x) / falloff)) * 0.5;
	}

	if (y < dist)
	{
		return 0.0;
	}
	else if (y < dist + falloff)
	{
		wy *= (1.0 - cos(TOMO_RECON_PI * (y + 1.0 - dist) / falloff)) * 0.5;
	}

	const double hd = static_cast<double>(h);
	if (y >= hd - dist)
	{
		return 0.0;
	}
	if (y >= hd - dist - falloff)
	{
		wy *= (1.0 - cos(TOMO_RECON_PI * (hd - dist - y) / falloff)) * 0.5;
	}

	return wx * wy;
}

__device__ __forceinline__ float devEvalCtfApply(
	const TomoReconCtfParams& p,
	int x,
	int y,
	int h,
	double inv_box_x,
	double inv_box_y)
{
	double xA = static_cast<double>(x) * inv_box_x;
	double yA = static_cast<double>(y < h / 2 ? y : y - h) * inv_box_y;

	if (p.has_mag)
	{
		const double Xd = p.m00 * xA + p.m01 * yA;
		const double Yd = p.m10 * xA + p.m11 * yA;
		xA = Xd;
		yA = Yd;
	}

	const double u2 = xA * xA + yA * yA;
	const double u4 = u2 * u2;
	const double gamma = p.K1 * (p.Axx * xA * xA + 2.0 * p.Axy * xA * yA + p.Ayy * yA * yA)
	                   + p.K2 * u4 - p.K5 - p.K3;

	double retval = (fabs(gamma) < (TOMO_RECON_PI * 0.5)) ? 1.0 : -sin(gamma);
	retval *= p.scale;

	if (fabs(retval) < 1e-8)
	{
		retval = ((retval >= 0.0) ? 1.0 : -1.0) * 1e-8;
	}

	return static_cast<float>(retval);
}

__global__ void k_applyCtf2DBatch(
	cufftComplex* __restrict__ d_frameFS,
	cufftComplex* __restrict__ d_psfFS,
	const TomoReconCtfParams* __restrict__ d_ctfs,
	int f0,
	int cur_batch,
	int wh,
	int h,
	double inv_box_x,
	double inv_box_y,
	double inv_sqrtN)
{
	const size_t plane = static_cast<size_t>(wh) * static_cast<size_t>(h);
	const size_t total = static_cast<size_t>(cur_batch) * plane;
	const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	     idx < total;
	     idx += stride)
	{
		const int f_local = static_cast<int>(idx / plane);
		const size_t rem = idx - static_cast<size_t>(f_local) * plane;
		const int y = static_cast<int>(rem / static_cast<size_t>(wh));
		const int x = static_cast<int>(rem - static_cast<size_t>(y) * static_cast<size_t>(wh));

		const TomoReconCtfParams p = d_ctfs[f0 + f_local];
		const float c = devEvalCtfApply(p, x, y, h, inv_box_x, inv_box_y);

		cufftComplex v = d_frameFS[idx];
		const float vr = static_cast<float>(static_cast<double>(v.x) * inv_sqrtN) * c;
		const float vi = static_cast<float>(static_cast<double>(v.y) * inv_sqrtN) * c;
		d_frameFS[idx].x = vr;
		d_frameFS[idx].y = vi;

		if (d_psfFS != nullptr)
		{
			d_psfFS[idx].x = c * c;
			d_psfFS[idx].y = 0.0f;
		}
	}
}

__global__ void k_scaleReal1D(
	float* __restrict__ d_buf,
	size_t n_elems,
	double scale)
{
	const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	     idx < n_elems;
	     idx += stride)
	{
		d_buf[idx] = static_cast<float>(static_cast<double>(d_buf[idx]) * scale);
	}
}

__device__ __forceinline__ double devAtomicAddDouble(double* address, double val)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
	return atomicAdd(address, val);
#else
	unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
	unsigned long long int old = *address_as_ull;
	unsigned long long int assumed;
	do
	{
		assumed = old;
		old = atomicCAS(
			address_as_ull,
			assumed,
			__double_as_longlong(val + __longlong_as_double(assumed)));
	} while (assumed != old);
	return __longlong_as_double(old);
#endif
}

__global__ void k_reduceFrameSumsFP64(
	const float* __restrict__ d_in,
	size_t frame_elems,
	int cur_batch,
	double* __restrict__ d_sums)
{
	__shared__ double s_sum[256];
	const int f_local = static_cast<int>(blockIdx.y);
	if (f_local >= cur_batch) return;

	const float* frame_ptr = d_in + static_cast<size_t>(f_local) * frame_elems;
	const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
	double local_sum = 0.0;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	     idx < frame_elems;
	     idx += stride)
	{
		local_sum += static_cast<double>(frame_ptr[idx]);
	}

	s_sum[threadIdx.x] = local_sum;
	__syncthreads();

	for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1)
	{
		if (threadIdx.x < s)
		{
			s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
		}
		__syncthreads();
	}

	if (threadIdx.x == 0)
	{
		devAtomicAddDouble(&d_sums[f_local], s_sum[0]);
	}
}

__global__ void k_sumsToMeansFP64(
	double* __restrict__ d_sums,
	int cur_batch,
	double inv_frame_elems)
{
	const int f = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
	if (f < cur_batch)
	{
		d_sums[f] *= inv_frame_elems;
	}
}

__global__ void k_subtractMeanInPlace2D(
	float* __restrict__ d_buf,
	size_t frame_elems,
	int cur_batch,
	const double* __restrict__ d_means)
{
	const size_t total = static_cast<size_t>(cur_batch) * frame_elems;
	const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	     idx < total;
	     idx += stride)
	{
		const int f_local = static_cast<int>(idx / frame_elems);
		const double mean = d_means[f_local];
		d_buf[idx] = static_cast<float>(static_cast<double>(d_buf[idx]) - mean);
	}
}

__global__ void k_clampPad2DBatch(
	const float* __restrict__ d_in,
	float* __restrict__ d_padded,
	int w,
	int h,
	int padding,
	int wp,
	int hp,
	int cur_batch,
	const double* __restrict__ d_means)
{
	const size_t in_plane = static_cast<size_t>(w) * static_cast<size_t>(h);
	const size_t pad_plane = static_cast<size_t>(wp) * static_cast<size_t>(hp);
	const size_t total = static_cast<size_t>(cur_batch) * pad_plane;
	const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	     idx < total;
	     idx += stride)
	{
		const int f_local = static_cast<int>(idx / pad_plane);
		const size_t rem = idx - static_cast<size_t>(f_local) * pad_plane;
		const int y = static_cast<int>(rem / static_cast<size_t>(wp));
		const int x = static_cast<int>(rem - static_cast<size_t>(y) * static_cast<size_t>(wp));

		int xx = x - padding;
		int yy = y - padding;
		if (xx < 0) xx = 0;
		else if (xx >= w) xx = w - 1;
		if (yy < 0) yy = 0;
		else if (yy >= h) yy = h - 1;

		float v = d_in[static_cast<size_t>(f_local) * in_plane
		               + static_cast<size_t>(yy) * static_cast<size_t>(w)
		               + static_cast<size_t>(xx)];
		if (d_means != nullptr)
		{
			v = static_cast<float>(static_cast<double>(v) - d_means[f_local]);
		}
		d_padded[idx] = v;
	}
}

__global__ void k_lowpass2DCosineBatch(
	cufftComplex* __restrict__ d_fs,
	int wp,
	int wph,
	int hp,
	int cur_batch,
	double f0,
	double a,
	double inv_norm)
{
	const size_t plane = static_cast<size_t>(wph) * static_cast<size_t>(hp);
	const size_t total = static_cast<size_t>(cur_batch) * plane;
	const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
	const int hp_half = hp / 2;
	const double inv_wp = 1.0 / static_cast<double>(wp);
	const double inv_hp = 1.0 / static_cast<double>(hp);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	     idx < total;
	     idx += stride)
	{
		const int f_local = static_cast<int>(idx / plane);
		const size_t rem = idx - static_cast<size_t>(f_local) * plane;
		const int y = static_cast<int>(rem / static_cast<size_t>(wph));
		const int x = static_cast<int>(rem - static_cast<size_t>(y) * static_cast<size_t>(wph));

		const double xx = static_cast<double>(x) * inv_wp;
		const double yy = static_cast<double>(((y + hp_half) % hp) - hp_half) * inv_hp;
		const double f = sqrt(xx * xx + yy * yy);
		const double df = a * (f - f0) + 0.5;

		if (df > 1.0)
		{
			d_fs[idx].x = 0.0f;
			d_fs[idx].y = 0.0f;
		}
		else
		{
			double w_scale = inv_norm;
			if (df > 0.0)
			{
				w_scale *= 0.5 * (cos(TOMO_RECON_PI * df) + 1.0);
			}
			const cufftComplex v = d_fs[idx];
			d_fs[idx].x = static_cast<float>(static_cast<double>(v.x) * w_scale);
			d_fs[idx].y = static_cast<float>(static_cast<double>(v.y) * w_scale);
		}
	}
}

__global__ void k_unpadSubsample2DBilinearBatch(
	const float* __restrict__ d_padded_out,
	float* __restrict__ d_out,
	int w,
	int h,
	int padding,
	int wp_out,
	int hp,
	int w_out,
	int h_out,
	int cur_batch,
	double factor)
{
	const size_t pad_plane = static_cast<size_t>(wp_out) * static_cast<size_t>(hp);
	const size_t out_plane = static_cast<size_t>(w_out) * static_cast<size_t>(h_out);
	const size_t total = static_cast<size_t>(cur_batch) * out_plane;
	const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	     idx < total;
	     idx += stride)
	{
		const int f_local = static_cast<int>(idx / out_plane);
		const size_t rem = idx - static_cast<size_t>(f_local) * out_plane;
		const int oy = static_cast<int>(rem / static_cast<size_t>(w_out));
		const int ox = static_cast<int>(rem - static_cast<size_t>(oy) * static_cast<size_t>(w_out));

		const double sx = factor * static_cast<double>(ox);
		const double sy = factor * static_cast<double>(oy);

		// Explicit software FP64 bilinear interpolation matching Interpolation::linearXY_clip
		int x0 = static_cast<int>(floor(sx));
		int y0 = static_cast<int>(floor(sy));
		int x1 = x0 + 1;
		int y1 = y0 + 1;

		const double xf = sx - static_cast<double>(x0);
		const double yf = sy - static_cast<double>(y0);

		if (x0 < 0) x0 = 0;
		if (x0 >= w) x0 = w - 1;
		if (x1 < 0) x1 = 0;
		if (x1 >= w) x1 = w - 1;
		if (y0 < 0) y0 = 0;
		if (y0 >= h) y0 = h - 1;
		if (y1 < 0) y1 = 0;
		if (y1 >= h) y1 = h - 1;

		const size_t base = static_cast<size_t>(f_local) * pad_plane;
		const size_t row0 = base + static_cast<size_t>(y0 + padding) * static_cast<size_t>(wp_out);
		const size_t row1 = base + static_cast<size_t>(y1 + padding) * static_cast<size_t>(wp_out);

		const double v00 = static_cast<double>(d_padded_out[row0 + static_cast<size_t>(x0 + padding)]);
		const double v10 = static_cast<double>(d_padded_out[row0 + static_cast<size_t>(x1 + padding)]);
		const double v01 = static_cast<double>(d_padded_out[row1 + static_cast<size_t>(x0 + padding)]);
		const double v11 = static_cast<double>(d_padded_out[row1 + static_cast<size_t>(x1 + padding)]);

		const double vx0 = (1.0 - xf) * v00 + xf * v10;
		const double vx1 = (1.0 - xf) * v01 + xf * v11;
		d_out[idx] = static_cast<float>((1.0 - yf) * vx0 + yf * vx1);
	}
}

__global__ void k_cropAndCenter2DBatch(
	const float* __restrict__ d_in,
	float* __restrict__ d_crop,
	int w,
	int h,
	int w_in,
	int h_in,
	int cur_batch,
	const double* __restrict__ d_means)
{
	const size_t in_plane = static_cast<size_t>(w) * static_cast<size_t>(h);
	const size_t crop_plane = static_cast<size_t>(w_in) * static_cast<size_t>(h_in);
	const size_t total = static_cast<size_t>(cur_batch) * crop_plane;
	const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
	const int w_in_half = w_in / 2;
	const int h_in_half = h_in / 2;

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	     idx < total;
	     idx += stride)
	{
		const int f_local = static_cast<int>(idx / crop_plane);
		const size_t rem = idx - static_cast<size_t>(f_local) * crop_plane;
		const int y = static_cast<int>(rem / static_cast<size_t>(w_in));
		const int x = static_cast<int>(rem - static_cast<size_t>(y) * static_cast<size_t>(w_in));

		const int sx = (x + w_in_half) % w_in;
		const int sy = (y + h_in_half) % h_in;

		float v = 0.0f;
		if (sx < w && sy < h)
		{
			v = d_in[static_cast<size_t>(f_local) * in_plane
			         + static_cast<size_t>(sy) * static_cast<size_t>(w)
			         + static_cast<size_t>(sx)];
			if (d_means != nullptr)
			{
				v = static_cast<float>(static_cast<double>(v) - d_means[f_local]);
			}
		}
		d_crop[idx] = v;
	}
}

__global__ void k_fourierCropDecenter2DBatch(
	const cufftComplex* __restrict__ d_fs_in,
	cufftComplex* __restrict__ d_fs_out,
	int wh_in,
	int h_in,
	int wh_out,
	int h_out,
	int cur_batch,
	double total_scale)
{
	const size_t in_plane = static_cast<size_t>(wh_in) * static_cast<size_t>(h_in);
	const size_t out_plane = static_cast<size_t>(wh_out) * static_cast<size_t>(h_out);
	const size_t total = static_cast<size_t>(cur_batch) * out_plane;
	const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
	const int h_out_half = h_out / 2;

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	     idx < total;
	     idx += stride)
	{
		const int f_local = static_cast<int>(idx / out_plane);
		const size_t rem = idx - static_cast<size_t>(f_local) * out_plane;
		const int y = static_cast<int>(rem / static_cast<size_t>(wh_out));
		const int x = static_cast<int>(rem - static_cast<size_t>(y) * static_cast<size_t>(wh_out));

		const int xx = x;
		const int yy = (y < h_out_half) ? y : (y - h_out + h_in);

		const cufftComplex v = d_fs_in[static_cast<size_t>(f_local) * in_plane
		                               + static_cast<size_t>(yy) * static_cast<size_t>(wh_in)
		                               + static_cast<size_t>(xx)];
		const double mod = (((x & 1) ? -1.0 : 1.0) * ((y & 1) ? -1.0 : 1.0)) * total_scale;
		d_fs_out[idx].x = static_cast<float>(static_cast<double>(v.x) * mod);
		d_fs_out[idx].y = static_cast<float>(static_cast<double>(v.y) * mod);
	}
}

template <bool DO_TAPER, bool ACCUMULATE>
__global__ void k_backprojectSlab(
	const float* __restrict__ d_stack,
	int sx,
	int sy,
	int fc,
	const TomoReconProj2x4* __restrict__ d_proj,
	float* __restrict__ d_slab,
	int nx,
	int ny,
	int z0,
	int cur_z,
	double origin_x,
	double origin_y,
	double origin_z,
	double spacing,
	double taperFalloff,
	double taperDist)
{
	__shared__ TomoReconProj2x4 s_proj[TOMO_RECON_PROJ_TILE];

	const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
	const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
	const int z_local = static_cast<int>(blockIdx.z);
	const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);

	const bool valid = (x < nx) && (y < ny) && (z_local < cur_z);

	const double wx = origin_x + static_cast<double>(x) * spacing;
	const double wy = origin_y + static_cast<double>(y) * spacing;
	const double wz = origin_z + static_cast<double>(z0 + z_local) * spacing;

	const double sxd = static_cast<double>(sx);
	const double syd = static_cast<double>(sy);
	const size_t frame_stride = static_cast<size_t>(sx) * static_cast<size_t>(sy);

	double sum = 0.0;
	double wgh = 0.0;
	double taperMax = 0.0;

	for (int f_base = 0; f_base < fc; f_base += TOMO_RECON_PROJ_TILE)
	{
		const int tile_len = (fc - f_base < TOMO_RECON_PROJ_TILE) ? (fc - f_base) : TOMO_RECON_PROJ_TILE;
		if (tid < tile_len)
		{
			s_proj[tid] = d_proj[f_base + tid];
		}
		__syncthreads();

		if (valid)
		{
			for (int j = 0; j < tile_len; j++)
			{
				const TomoReconProj2x4 P = s_proj[j];
				const double pi_x = P.r00 * wx + P.r01 * wy + P.r02 * wz + P.r03;
				const double pi_y = P.r10 * wx + P.r11 * wy + P.r12 * wz + P.r13;

				if (pi_x >= 0.0 && pi_x < sxd && pi_y >= 0.0 && pi_y < syd)
				{
					if (DO_TAPER)
					{
						const double t = devGetTaperWeight2D(
							pi_x, pi_y, sx, sy, taperFalloff, taperDist);
						if (t > taperMax) taperMax = t;
					}

					// Explicit software bilinear interpolation (NO hardware texture filtering)
					int x0 = static_cast<int>(floor(pi_x));
					int y0 = static_cast<int>(floor(pi_y));
					int x1 = x0 + 1;
					int y1 = y0 + 1;

					const double xf = pi_x - static_cast<double>(x0);
					const double yf = pi_y - static_cast<double>(y0);

					if (x0 < 0) x0 = 0;
					if (x0 >= sx) x0 = sx - 1;
					if (x1 < 0) x1 = 0;
					if (x1 >= sx) x1 = sx - 1;
					if (y0 < 0) y0 = 0;
					if (y0 >= sy) y0 = sy - 1;
					if (y1 < 0) y1 = 0;
					if (y1 >= sy) y1 = sy - 1;

					const size_t base = static_cast<size_t>(f_base + j) * frame_stride;
					const size_t row0 = base + static_cast<size_t>(y0) * static_cast<size_t>(sx);
					const size_t row1 = base + static_cast<size_t>(y1) * static_cast<size_t>(sx);

					const double v00 = static_cast<double>(__ldg(&d_stack[row0 + x0]));
					const double v10 = static_cast<double>(__ldg(&d_stack[row0 + x1]));
					const double v01 = static_cast<double>(__ldg(&d_stack[row1 + x0]));
					const double v11 = static_cast<double>(__ldg(&d_stack[row1 + x1]));

					const double vx0 = (1.0 - xf) * v00 + xf * v10;
					const double vx1 = (1.0 - xf) * v01 + xf * v11;
					sum += (1.0 - yf) * vx0 + yf * vx1;
					wgh += 1.0;
				}
			}
		}
		__syncthreads();
	}

	if (valid)
	{
		if (DO_TAPER) sum *= taperMax;
		const float delta = (wgh > 0.0) ? static_cast<float>(sum / wgh) : 0.0f;
		const size_t out_idx =
			(static_cast<size_t>(z_local) * static_cast<size_t>(ny) + static_cast<size_t>(y)) *
			static_cast<size_t>(nx) + static_cast<size_t>(x);
		if (ACCUMULATE)
		{
			d_slab[out_idx] += delta;
		}
		else
		{
			d_slab[out_idx] = delta;
		}
	}
}

template <bool ACCUMULATE>
__global__ void k_backprojectPsfSlab(
	const TomoReconPsfProj* __restrict__ d_proj,
	int fc,
	float* __restrict__ d_slab,
	int nx,
	int ny,
	int z0,
	int cur_z,
	double spacing)
{
	__shared__ TomoReconPsfProj s_proj[TOMO_RECON_PROJ_TILE];

	const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
	const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
	const int z_local = static_cast<int>(blockIdx.z);
	const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);

	const bool valid = (x < nx) && (y < ny) && (z_local < cur_z);

	const double wx = static_cast<double>(x);
	const double wy = static_cast<double>(y);
	const double wz = static_cast<double>(z0 + z_local);

	double sum = 0.0;

	for (int f_base = 0; f_base < fc; f_base += TOMO_RECON_PROJ_TILE)
	{
		const int tile_len = (fc - f_base < TOMO_RECON_PROJ_TILE) ? (fc - f_base) : TOMO_RECON_PROJ_TILE;
		if (tid < tile_len)
		{
			s_proj[tid] = d_proj[f_base + tid];
		}
		__syncthreads();

		if (valid)
		{
			for (int j = 0; j < tile_len; j++)
			{
				const TomoReconPsfProj P = s_proj[j];
				const double pi_x = P.r00 * wx + P.r01 * wy + P.r02 * wz + P.r03;
				const double pi_y = P.r10 * wx + P.r11 * wy + P.r12 * wz + P.r13;

				const double dx = (pi_x - P.ox) * spacing;
				const double dy = (pi_y - P.oy) * spacing;

				const double ax = 1.0 - fabs(dx);
				const double ay = 1.0 - fabs(dy);
				if (ax > 0.0 && ay > 0.0)
				{
					sum += ax * ay;
				}
			}
		}
		__syncthreads();
	}

	if (valid)
	{
		const float delta = static_cast<float>(sum);
		const size_t out_idx =
			(static_cast<size_t>(z_local) * static_cast<size_t>(ny) + static_cast<size_t>(y)) *
			static_cast<size_t>(nx) + static_cast<size_t>(x);
		if (ACCUMULATE)
		{
			d_slab[out_idx] += delta;
		}
		else
		{
			d_slab[out_idx] = delta;
		}
	}
}

__global__ void k_wienerDivide3D(
	cufftComplex* __restrict__ d_dataFS,
	const cufftComplex* __restrict__ d_psfFS,
	size_t n_cplx,
	double inv_sqrtN,
	double wiener_offset)
{
	const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	     idx < n_cplx;
	     idx += stride)
	{
		const cufftComplex p = d_psfFS[idx];
		const cufftComplex d = d_dataFS[idx];

		const double pr = static_cast<double>(p.x) * inv_sqrtN;
		const double pi = static_cast<double>(p.y) * inv_sqrtN;
		const double wa = hypot(pr, pi) + wiener_offset;

		double dr = static_cast<double>(d.x) * inv_sqrtN;
		double di = static_cast<double>(d.y) * inv_sqrtN;
		if (wa > 0.0)
		{
			dr /= wa;
			di /= wa;
		}

		d_dataFS[idx].x = static_cast<float>(dr);
		d_dataFS[idx].y = static_cast<float>(di);
	}
}

bool launchBackprojectIntoDevice(
	const float* d_stack,
	int sx,
	int sy,
	int fc,
	const TomoReconProj2x4* d_proj,
	float* d_out,
	int nx,
	int ny,
	int nz,
	double origin_x,
	double origin_y,
	double origin_z,
	double spacing,
	double taperFalloff,
	double taperDist)
{
	const bool doTaper = (taperFalloff != 0.0 || taperDist != 0.0);
	const dim3 block(32, 8, 1);
	const size_t slice_elems = static_cast<size_t>(nx) * static_cast<size_t>(ny);

	for (int z0 = 0; z0 < nz; z0 += 32768)
	{
		const int cur_z = std::min(32768, nz - z0);
		const dim3 grid(
			static_cast<unsigned int>((nx + block.x - 1) / block.x),
			static_cast<unsigned int>((ny + block.y - 1) / block.y),
			static_cast<unsigned int>(cur_z));
		float* d_slab = d_out + static_cast<size_t>(z0) * slice_elems;

		if (doTaper)
		{
			k_backprojectSlab<true, false><<<grid, block>>>(
				d_stack, sx, sy, fc, d_proj, d_slab,
				nx, ny, z0, cur_z,
				origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist);
		}
		else
		{
			k_backprojectSlab<false, false><<<grid, block>>>(
				d_stack, sx, sy, fc, d_proj, d_slab,
				nx, ny, z0, cur_z,
				origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist);
		}
		if (cudaGetLastError() != cudaSuccess)
		{
			return false;
		}
	}
	return true;
}

bool launchBackprojectPsfIntoDevice(
	const TomoReconPsfProj* d_psf_proj,
	int fc,
	float* d_out,
	int nx,
	int ny,
	int nz,
	double spacing)
{
	const dim3 block(32, 8, 1);
	const size_t slice_elems = static_cast<size_t>(nx) * static_cast<size_t>(ny);

	for (int z0 = 0; z0 < nz; z0 += 32768)
	{
		const int cur_z = std::min(32768, nz - z0);
		const dim3 grid(
			static_cast<unsigned int>((nx + block.x - 1) / block.x),
			static_cast<unsigned int>((ny + block.y - 1) / block.y),
			static_cast<unsigned int>(cur_z));
		float* d_slab = d_out + static_cast<size_t>(z0) * slice_elems;

		k_backprojectPsfSlab<false><<<grid, block>>>(
			d_psf_proj, fc, d_slab, nx, ny, z0, cur_z, spacing);
		if (cudaGetLastError() != cudaSuccess)
		{
			return false;
		}
	}
	return true;
}

bool runZSlabBackprojectFromDevice(
	const float* d_stack,
	int sx,
	int sy,
	int fc,
	const TomoReconProj2x4* d_proj,
	float* h_out,
	int nx,
	int ny,
	int nz,
	double origin_x,
	double origin_y,
	double origin_z,
	double spacing,
	double taperFalloff,
	double taperDist,
	size_t min_free_gpu_bytes,
	std::string* fail_reason)
{
	const size_t slice_elems = static_cast<size_t>(nx) * static_cast<size_t>(ny);
	const size_t slice_bytes = slice_elems * sizeof(float);
	const size_t usable = queryUsableVramBytes(min_free_gpu_bytes);
	const size_t slab_budget = usable / 2ULL;
	size_t slab_z = std::min<size_t>(
		static_cast<size_t>(nz),
		std::min<size_t>(256ULL, std::max<size_t>(1ULL, slab_budget / std::max<size_t>(1ULL, slice_bytes))));

	float* d_slab = nullptr;
	while (slab_z >= 1)
	{
		if (cudaMalloc(&d_slab, slab_z * slice_bytes) == cudaSuccess)
		{
			break;
		}
		cudaGetLastError();
		if (slab_z == 1)
		{
			setFailReason(fail_reason, "cudaMalloc failed for Z-slab in resident backproject");
			return false;
		}
		slab_z = std::max<size_t>(1ULL, slab_z / 2ULL);
	}

	const bool doTaper = (taperFalloff != 0.0 || taperDist != 0.0);
	const dim3 block(32, 8, 1);

	for (int z0 = 0; z0 < nz; z0 += static_cast<int>(slab_z))
	{
		const int cur_z = std::min(static_cast<int>(slab_z), nz - z0);
		const size_t slab_elems = static_cast<size_t>(cur_z) * slice_elems;
		const size_t host_off = static_cast<size_t>(z0) * slice_elems;
		const dim3 grid(
			static_cast<unsigned int>((nx + block.x - 1) / block.x),
			static_cast<unsigned int>((ny + block.y - 1) / block.y),
			static_cast<unsigned int>(cur_z));

		if (doTaper)
		{
			k_backprojectSlab<true, false><<<grid, block>>>(
				d_stack, sx, sy, fc, d_proj, d_slab,
				nx, ny, z0, cur_z,
				origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist);
		}
		else
		{
			k_backprojectSlab<false, false><<<grid, block>>>(
				d_stack, sx, sy, fc, d_proj, d_slab,
				nx, ny, z0, cur_z,
				origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist);
		}

		if (cudaGetLastError() != cudaSuccess ||
		    cudaMemcpy(h_out + host_off, d_slab, slab_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
		{
			cudaFree(d_slab);
			cudaGetLastError();
			setFailReason(fail_reason, "Z-slab kernel/D2H failed in resident backproject");
			return false;
		}
	}

	cudaFree(d_slab);
	return (cudaDeviceSynchronize() == cudaSuccess);
}

bool runZSlabBackprojectPsfToHost(
	const TomoReconPsfProj* d_psf_proj,
	int fc,
	float* h_psf,
	int nx,
	int ny,
	int nz,
	double spacing,
	size_t min_free_gpu_bytes,
	std::string* fail_reason)
{
	const size_t slice_elems = static_cast<size_t>(nx) * static_cast<size_t>(ny);
	const size_t slice_bytes = slice_elems * sizeof(float);
	const size_t usable = queryUsableVramBytes(min_free_gpu_bytes);
	const size_t slab_budget = usable / 2ULL;
	size_t slab_z = std::min<size_t>(
		static_cast<size_t>(nz),
		std::min<size_t>(256ULL, std::max<size_t>(1ULL, slab_budget / std::max<size_t>(1ULL, slice_bytes))));

	float* d_slab = nullptr;
	while (slab_z >= 1)
	{
		if (cudaMalloc(&d_slab, slab_z * slice_bytes) == cudaSuccess)
		{
			break;
		}
		cudaGetLastError();
		if (slab_z == 1)
		{
			setFailReason(fail_reason, "cudaMalloc failed for Z-slab in resident backprojectPsf");
			return false;
		}
		slab_z = std::max<size_t>(1ULL, slab_z / 2ULL);
	}

	const dim3 block(32, 8, 1);
	for (int z0 = 0; z0 < nz; z0 += static_cast<int>(slab_z))
	{
		const int cur_z = std::min(static_cast<int>(slab_z), nz - z0);
		const size_t slab_elems = static_cast<size_t>(cur_z) * slice_elems;
		const size_t host_off = static_cast<size_t>(z0) * slice_elems;
		const dim3 grid(
			static_cast<unsigned int>((nx + block.x - 1) / block.x),
			static_cast<unsigned int>((ny + block.y - 1) / block.y),
			static_cast<unsigned int>(cur_z));

		k_backprojectPsfSlab<false><<<grid, block>>>(
			d_psf_proj, fc, d_slab, nx, ny, z0, cur_z, spacing);
		if (cudaGetLastError() != cudaSuccess ||
		    cudaMemcpy(h_psf + host_off, d_slab, slab_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
		{
			cudaFree(d_slab);
			cudaGetLastError();
			setFailReason(fail_reason, "Z-slab kernel/D2H failed in resident backprojectPsf");
			return false;
		}
	}

	cudaFree(d_slab);
	return (cudaDeviceSynchronize() == cudaSuccess);
}

bool runZeroDcAndResample2DCore(
	const float* h_in,
	int w,
	int h,
	int fc,
	bool do_zero_dc,
	bool do_resample,
	bool fourier_crop,
	double factor,
	bool keep_size_even,
	float* dst_ptr,
	bool dst_is_device,
	int w_out,
	int h_out,
	size_t min_free_gpu_bytes,
	std::string* fail_reason)
{
	if (fc <= 0) return true;
	if (w <= 0 || h <= 0 || h_in == nullptr || dst_ptr == nullptr || w_out <= 0 || h_out <= 0)
	{
		setFailReason(fail_reason, "invalid arguments to runZeroDcAndResample2DCore");
		return false;
	}

	const size_t in_plane = static_cast<size_t>(w) * static_cast<size_t>(h);
	const size_t in_frame_bytes = in_plane * sizeof(float);
	const size_t out_plane = static_cast<size_t>(w_out) * static_cast<size_t>(h_out);
	const size_t out_frame_bytes = out_plane * sizeof(float);
	const int threads = 256;

	// Case 1: No resampling (factor ~ 1.0)
	if (!do_resample || factor == 1.0)
	{
		if (w_out != w || h_out != h)
		{
			setFailReason(fail_reason, "dimension mismatch for non-resampling path");
			return false;
		}

		if (dst_is_device)
		{
			const size_t total_bytes = static_cast<size_t>(fc) * in_frame_bytes;
			if (cudaMemcpy(dst_ptr, h_in, total_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
			{
				cudaGetLastError();
				setFailReason(fail_reason, "H2D copy failed in resident zeroDC path");
				return false;
			}
			if (do_zero_dc)
			{
				const int chunk_max = std::min(fc, 65535);
				double* d_sums = nullptr;
				if (cudaMalloc(&d_sums, static_cast<size_t>(chunk_max) * sizeof(double)) != cudaSuccess)
				{
					cudaGetLastError();
					setFailReason(fail_reason, "cudaMalloc failed for d_sums in resident zeroDC");
					return false;
				}
				const unsigned int blocks_x = static_cast<unsigned int>(
					std::min<size_t>(std::max<size_t>(1ULL, (in_plane + 2047ULL) / 2048ULL), 256ULL));
				const double inv_plane = 1.0 / static_cast<double>(in_plane);
				for (int f0 = 0; f0 < fc; f0 += chunk_max)
				{
					const int cur = std::min(chunk_max, fc - f0);
					float* d_chunk = dst_ptr + static_cast<size_t>(f0) * in_plane;
					if (cudaMemset(d_sums, 0, static_cast<size_t>(cur) * sizeof(double)) != cudaSuccess)
					{
						cudaFree(d_sums);
						cudaGetLastError();
						setFailReason(fail_reason, "cudaMemset failed in resident zeroDC");
						return false;
					}
					dim3 grid_sum(blocks_x, static_cast<unsigned int>(cur), 1);
					k_reduceFrameSumsFP64<<<grid_sum, threads>>>(d_chunk, in_plane, cur, d_sums);
					k_sumsToMeansFP64<<<(cur + threads - 1) / threads, threads>>>(d_sums, cur, inv_plane);
					const size_t cur_elems = static_cast<size_t>(cur) * in_plane;
					const int blocks_sub = static_cast<int>(std::min<size_t>((cur_elems + threads - 1) / threads, 65535ULL));
					k_subtractMeanInPlace2D<<<blocks_sub, threads>>>(d_chunk, in_plane, cur, d_sums);
					if (cudaGetLastError() != cudaSuccess)
					{
						cudaFree(d_sums);
						cudaGetLastError();
						setFailReason(fail_reason, "zeroDC kernel launch failed in resident path");
						return false;
					}
				}
				cudaFree(d_sums);
			}
			if (cudaDeviceSynchronize() != cudaSuccess)
			{
				cudaGetLastError();
				setFailReason(fail_reason, "cudaDeviceSynchronize failed in resident zeroDC");
				return false;
			}
			return true;
		}
		else
		{
			if (!do_zero_dc)
			{
				std::memcpy(dst_ptr, h_in, static_cast<size_t>(fc) * in_frame_bytes);
				return true;
			}

			const size_t usable = queryUsableVramBytes(min_free_gpu_bytes);
			if (usable == 0)
			{
				setFailReason(fail_reason, "insufficient free VRAM in zeroDC");
				return false;
			}
			const size_t budget_45 = static_cast<size_t>(usable * 0.45);
			const size_t per_frame = in_frame_bytes + sizeof(double);
			int batch_size = static_cast<int>(std::min<size_t>(
				static_cast<size_t>(std::min(fc, 65535)),
				std::max<size_t>(1ULL, budget_45 / std::max<size_t>(1ULL, per_frame))));
			if (static_cast<size_t>(batch_size) * per_frame > static_cast<size_t>(usable * 0.75))
			{
				setFailReason(fail_reason, "single frame exceeds VRAM budget in zeroDC");
				return false;
			}

			float* d_in = nullptr;
			double* d_sums = nullptr;
			auto cleanup = [&]()
			{
				if (d_sums) { cudaFree(d_sums); d_sums = nullptr; }
				if (d_in)   { cudaFree(d_in);   d_in = nullptr; }
				cudaGetLastError();
			};
			if (cudaMalloc(&d_in, static_cast<size_t>(batch_size) * in_frame_bytes) != cudaSuccess ||
			    cudaMalloc(&d_sums, static_cast<size_t>(batch_size) * sizeof(double)) != cudaSuccess)
			{
				cleanup();
				setFailReason(fail_reason, "cudaMalloc failed in host-staged zeroDC");
				return false;
			}

			const unsigned int blocks_x = static_cast<unsigned int>(
				std::min<size_t>(std::max<size_t>(1ULL, (in_plane + 2047ULL) / 2048ULL), 256ULL));
			const double inv_plane = 1.0 / static_cast<double>(in_plane);
			for (int f0 = 0; f0 < fc; f0 += batch_size)
			{
				const int cur = std::min(batch_size, fc - f0);
				const size_t cur_elems = static_cast<size_t>(cur) * in_plane;
				const size_t off = static_cast<size_t>(f0) * in_plane;
				if (cudaMemcpy(d_in, h_in + off, cur_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
				    cudaMemset(d_sums, 0, static_cast<size_t>(cur) * sizeof(double)) != cudaSuccess)
				{
					cleanup();
					setFailReason(fail_reason, "H2D/memset failed in host-staged zeroDC");
					return false;
				}
				dim3 grid_sum(blocks_x, static_cast<unsigned int>(cur), 1);
				k_reduceFrameSumsFP64<<<grid_sum, threads>>>(d_in, in_plane, cur, d_sums);
				k_sumsToMeansFP64<<<(cur + threads - 1) / threads, threads>>>(d_sums, cur, inv_plane);
				const int blocks_sub = static_cast<int>(std::min<size_t>((cur_elems + threads - 1) / threads, 65535ULL));
				k_subtractMeanInPlace2D<<<blocks_sub, threads>>>(d_in, in_plane, cur, d_sums);
				if (cudaGetLastError() != cudaSuccess ||
				    cudaMemcpy(dst_ptr + off, d_in, cur_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
				{
					cleanup();
					setFailReason(fail_reason, "kernel/D2H failed in host-staged zeroDC");
					return false;
				}
			}
			if (cudaDeviceSynchronize() != cudaSuccess)
			{
				cleanup();
				setFailReason(fail_reason, "cudaDeviceSynchronize failed in host-staged zeroDC");
				return false;
			}
			cleanup();
			return true;
		}
	}

	// Validate expected output dims
	int exp_w_out = 0, exp_h_out = 0;
	tomoResample2DOutputDims(w, h, true, factor, keep_size_even, exp_w_out, exp_h_out);
	if (exp_w_out != w_out || exp_h_out != h_out || factor <= 0.0)
	{
		setFailReason(fail_reason, "unexpected output dimensions or factor in runZeroDcAndResample2DCore");
		return false;
	}

	const size_t usable = queryUsableVramBytes(min_free_gpu_bytes);
	if (usable == 0)
	{
		setFailReason(fail_reason, "insufficient free VRAM in runZeroDcAndResample2DCore");
		return false;
	}
	const size_t budget_45 = static_cast<size_t>(usable * 0.45);
	const size_t budget_75 = static_cast<size_t>(usable * 0.75);

	// Case 2: Default lowpass + software FP64 bilinear subsample (downsampleFiltStack_2D_full)
	if (!fourier_crop)
	{
		const double wavelengthPx = 2.0 * factor;
		const int padding = static_cast<int>(wavelengthPx + 0.5);
		if (padding < 0)
		{
			setFailReason(fail_reason, "invalid padding in default 2D resample");
			return false;
		}
		const int wp = w + 2 * padding;
		const int hp = h + 2 * padding;
		const int wph = wp / 2 + 1;
		const int wp_out = 2 * (wph - 1);
		if (wp < 2 || hp < 1 || wp_out < 2 || (w - 1 + padding) >= wp_out)
		{
			setFailReason(fail_reason, "unsupported padded dimensions in default 2D resample");
			return false;
		}

		const size_t pad_plane = static_cast<size_t>(wp) * static_cast<size_t>(hp);
		const size_t pad_out_plane = static_cast<size_t>(wp_out) * static_cast<size_t>(hp);
		const size_t fs_plane = static_cast<size_t>(wph) * static_cast<size_t>(hp);
		const size_t pad_bytes = pad_plane * sizeof(float);
		const size_t fs_bytes = fs_plane * sizeof(cufftComplex);
		const size_t per_frame_bytes =
			in_frame_bytes + pad_bytes + fs_bytes +
			(dst_is_device ? 0ULL : out_frame_bytes) +
			(do_zero_dc ? sizeof(double) : 0ULL);

		int batch_size = static_cast<int>(std::min<size_t>(
			static_cast<size_t>(std::min(fc, 65535)),
			std::max<size_t>(1ULL, budget_45 / std::max<size_t>(1ULL, per_frame_bytes))));

		cufftHandle plan_r2c = 0;
		cufftHandle plan_c2r = 0;
		bool has_r2c = false;
		bool has_c2r = false;
		size_t ws_r2c = 0;
		size_t ws_c2r = 0;

		float* d_in = nullptr;
		float* d_padded = nullptr;
		cufftComplex* d_fs = nullptr;
		float* d_out_batch = nullptr;
		double* d_sums = nullptr;
		void* d_work = nullptr;

		auto cleanup = [&]()
		{
			if (has_r2c) { cufftDestroy(plan_r2c); has_r2c = false; }
			if (has_c2r) { cufftDestroy(plan_c2r); has_c2r = false; }
			if (d_work)      { cudaFree(d_work);      d_work = nullptr; }
			if (d_sums)      { cudaFree(d_sums);      d_sums = nullptr; }
			if (d_out_batch) { cudaFree(d_out_batch); d_out_batch = nullptr; }
			if (d_fs)        { cudaFree(d_fs);        d_fs = nullptr; }
			if (d_padded)    { cudaFree(d_padded);    d_padded = nullptr; }
			if (d_in)        { cudaFree(d_in);        d_in = nullptr; }
			cudaGetLastError();
		};

		bool plan_ok = false;
		while (batch_size >= 1)
		{
			long long int n_r2c[2] = { static_cast<long long int>(hp), static_cast<long long int>(wp) };
			long long int n_c2r[2] = { static_cast<long long int>(hp), static_cast<long long int>(wp_out) };
			long long int r_embed_in[2] = { static_cast<long long int>(hp), static_cast<long long int>(wp) };
			long long int r_embed_out[2] = { static_cast<long long int>(hp), static_cast<long long int>(wp_out) };
			long long int c_embed[2] = { static_cast<long long int>(hp), static_cast<long long int>(wph) };
			const long long int rdist_in = static_cast<long long int>(pad_plane);
			const long long int rdist_out = static_cast<long long int>(pad_out_plane);
			const long long int cdist = static_cast<long long int>(fs_plane);

			ws_r2c = 0;
			ws_c2r = 0;
			bool ok = true;
			if (cufftCreate(&plan_r2c) != CUFFT_SUCCESS) ok = false;
			else has_r2c = true;
			if (ok && cufftSetAutoAllocation(plan_r2c, 0) != CUFFT_SUCCESS) ok = false;
			if (ok && cufftMakePlanMany64(plan_r2c, 2, n_r2c,
					r_embed_in, 1, rdist_in, c_embed, 1, cdist,
					CUFFT_R2C, batch_size, &ws_r2c) != CUFFT_SUCCESS) ok = false;

			if (ok)
			{
				if (cufftCreate(&plan_c2r) != CUFFT_SUCCESS) ok = false;
				else has_c2r = true;
			}
			if (ok && cufftSetAutoAllocation(plan_c2r, 0) != CUFFT_SUCCESS) ok = false;
			if (ok && cufftMakePlanMany64(plan_c2r, 2, n_c2r,
					c_embed, 1, cdist, r_embed_out, 1, rdist_out,
					CUFFT_C2R, batch_size, &ws_c2r) != CUFFT_SUCCESS) ok = false;

			if (ok)
			{
				const size_t ws_max = std::max(ws_r2c, ws_c2r);
				const size_t needed = static_cast<size_t>(batch_size) * per_frame_bytes + ws_max;
				const size_t lim = (batch_size > 1) ? budget_45 : budget_75;
				if (needed <= lim)
				{
					plan_ok = true;
					break;
				}
			}

			if (has_r2c) { cufftDestroy(plan_r2c); has_r2c = false; }
			if (has_c2r) { cufftDestroy(plan_c2r); has_c2r = false; }
			cudaGetLastError();

			if (batch_size == 1) break;
			batch_size = std::max(1, batch_size / 2);
		}

		if (!plan_ok)
		{
			cleanup();
			setFailReason(fail_reason, "2D cuFFT plan or 45% VRAM budget exceeded in default 2D resample");
			return false;
		}

		const size_t ws_max = std::max(ws_r2c, ws_c2r);
		if (cudaMalloc(&d_in, static_cast<size_t>(batch_size) * in_frame_bytes) != cudaSuccess ||
		    cudaMalloc(&d_padded, static_cast<size_t>(batch_size) * pad_bytes) != cudaSuccess ||
		    cudaMalloc(&d_fs, static_cast<size_t>(batch_size) * fs_bytes) != cudaSuccess ||
		    (!dst_is_device && cudaMalloc(&d_out_batch, static_cast<size_t>(batch_size) * out_frame_bytes) != cudaSuccess) ||
		    (do_zero_dc && cudaMalloc(&d_sums, static_cast<size_t>(batch_size) * sizeof(double)) != cudaSuccess) ||
		    (ws_max > 0 && cudaMalloc(&d_work, ws_max) != cudaSuccess))
		{
			cleanup();
			setFailReason(fail_reason, "cudaMalloc failed in default 2D resample");
			return false;
		}

		if ((ws_r2c > 0 && cufftSetWorkArea(plan_r2c, d_work) != CUFFT_SUCCESS) ||
		    (ws_c2r > 0 && cufftSetWorkArea(plan_c2r, d_work) != CUFFT_SUCCESS))
		{
			cleanup();
			setFailReason(fail_reason, "cufftSetWorkArea failed in default 2D resample");
			return false;
		}

		const double f0_freq = 1.0 / wavelengthPx;
		const double a_slope = static_cast<double>(wp) / 10.0;
		const double inv_norm = 1.0 / (sqrt(static_cast<double>(pad_plane)) * sqrt(static_cast<double>(pad_out_plane)));
		const double inv_in_plane = 1.0 / static_cast<double>(in_plane);
		const unsigned int blocks_sum_x = static_cast<unsigned int>(
			std::min<size_t>(std::max<size_t>(1ULL, (in_plane + 2047ULL) / 2048ULL), 256ULL));

		for (int f0 = 0; f0 < fc; f0 += batch_size)
		{
			const int cur_batch = std::min(batch_size, fc - f0);
			const size_t cur_in_elems = static_cast<size_t>(cur_batch) * in_plane;
			const size_t cur_pad_elems = static_cast<size_t>(cur_batch) * pad_plane;
			const size_t cur_fs_elems = static_cast<size_t>(cur_batch) * fs_plane;
			const size_t cur_out_elems = static_cast<size_t>(cur_batch) * out_plane;

			if (cudaMemcpy(d_in, h_in + static_cast<size_t>(f0) * in_plane,
					cur_in_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
			{
				cleanup();
				setFailReason(fail_reason, "H2D copy failed in default 2D resample");
				return false;
			}

			if (do_zero_dc)
			{
				if (cudaMemset(d_sums, 0, static_cast<size_t>(cur_batch) * sizeof(double)) != cudaSuccess)
				{
					cleanup();
					setFailReason(fail_reason, "cudaMemset(d_sums) failed in default 2D resample");
					return false;
				}
				dim3 grid_sum(blocks_sum_x, static_cast<unsigned int>(cur_batch), 1);
				k_reduceFrameSumsFP64<<<grid_sum, threads>>>(d_in, in_plane, cur_batch, d_sums);
				k_sumsToMeansFP64<<<(cur_batch + threads - 1) / threads, threads>>>(d_sums, cur_batch, inv_in_plane);
				if (cudaGetLastError() != cudaSuccess)
				{
					cleanup();
					setFailReason(fail_reason, "zeroDC reduction launch failed in default 2D resample");
					return false;
				}
			}

			const int blocks_pad = static_cast<int>(std::min<size_t>((cur_pad_elems + threads - 1) / threads, 65535ULL));
			k_clampPad2DBatch<<<blocks_pad, threads>>>(
				d_in, d_padded, w, h, padding, wp, hp, cur_batch, do_zero_dc ? d_sums : nullptr);
			if (cudaGetLastError() != cudaSuccess ||
			    cufftExecR2C(plan_r2c, d_padded, d_fs) != CUFFT_SUCCESS)
			{
				cleanup();
				setFailReason(fail_reason, "clampPad or cufftExecR2C failed in default 2D resample");
				return false;
			}

			const int blocks_fs = static_cast<int>(std::min<size_t>((cur_fs_elems + threads - 1) / threads, 65535ULL));
			k_lowpass2DCosineBatch<<<blocks_fs, threads>>>(
				d_fs, wp, wph, hp, cur_batch, f0_freq, a_slope, inv_norm);
			if (cudaGetLastError() != cudaSuccess ||
			    cufftExecC2R(plan_c2r, d_fs, d_padded) != CUFFT_SUCCESS)
			{
				cleanup();
				setFailReason(fail_reason, "lowpass2D or cufftExecC2R failed in default 2D resample");
				return false;
			}

			float* d_batch_dst = dst_is_device ? (dst_ptr + static_cast<size_t>(f0) * out_plane) : d_out_batch;
			const int blocks_out = static_cast<int>(std::min<size_t>((cur_out_elems + threads - 1) / threads, 65535ULL));
			k_unpadSubsample2DBilinearBatch<<<blocks_out, threads>>>(
				d_padded, d_batch_dst, w, h, padding, wp_out, hp, w_out, h_out, cur_batch, factor);
			if (cudaGetLastError() != cudaSuccess)
			{
				cleanup();
				setFailReason(fail_reason, "k_unpadSubsample2DBilinearBatch launch failed");
				return false;
			}

			if (!dst_is_device)
			{
				if (cudaMemcpy(dst_ptr + static_cast<size_t>(f0) * out_plane, d_out_batch,
						cur_out_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
				{
					cleanup();
					setFailReason(fail_reason, "D2H copy failed in default 2D resample");
					return false;
				}
			}
		}

		if (cudaDeviceSynchronize() != cudaSuccess)
		{
			cleanup();
			setFailReason(fail_reason, "cudaDeviceSynchronize failed in default 2D resample");
			return false;
		}
		cleanup();
		return true;
	}

	// Case 3: --Fc FourierCrop_fullStack mode
	int w_in = w;
	int crop_h = h;
	if (static_cast<int>(factor * w_out) != w_in || static_cast<int>(factor * h_out) != crop_h)
	{
		w_in = static_cast<int>(w_out * factor);
		crop_h = static_cast<int>(h_out * factor);
	}
	if (w_out < 2 || (w_out % 2 != 0) || h_out < 1 || w_in < 2 || crop_h < 1)
	{
		setFailReason(fail_reason, "unsupported dimensions for GPU FourierCrop");
		return false;
	}
	const int wh_in = w_in / 2 + 1;
	const int wh_out = w_out / 2 + 1;
	if (wh_out > wh_in || h_out > crop_h)
	{
		setFailReason(fail_reason, "upsampling not supported in GPU FourierCrop");
		return false;
	}

	const size_t crop_plane = static_cast<size_t>(w_in) * static_cast<size_t>(crop_h);
	const size_t fs_in_plane = static_cast<size_t>(wh_in) * static_cast<size_t>(crop_h);
	const size_t fs_out_plane = static_cast<size_t>(wh_out) * static_cast<size_t>(h_out);
	const size_t crop_bytes = crop_plane * sizeof(float);
	const size_t fs_in_bytes = fs_in_plane * sizeof(cufftComplex);
	const size_t fs_out_bytes = fs_out_plane * sizeof(cufftComplex);
	const size_t per_frame_bytes =
		in_frame_bytes + crop_bytes + fs_in_bytes + fs_out_bytes + out_frame_bytes +
		(do_zero_dc ? sizeof(double) : 0ULL);

	int batch_size = static_cast<int>(std::min<size_t>(
		static_cast<size_t>(std::min(fc, 65535)),
		std::max<size_t>(1ULL, budget_45 / std::max<size_t>(1ULL, per_frame_bytes))));

	cufftHandle plan_r2c = 0;
	cufftHandle plan_c2r = 0;
	bool has_r2c = false;
	bool has_c2r = false;
	size_t ws_r2c = 0;
	size_t ws_c2r = 0;

	float* d_in = nullptr;
	float* d_crop = nullptr;
	cufftComplex* d_fs_in = nullptr;
	cufftComplex* d_fs_out = nullptr;
	float* d_out_batch = nullptr;
	double* d_sums = nullptr;
	void* d_work = nullptr;

	auto cleanup = [&]()
	{
		if (has_r2c) { cufftDestroy(plan_r2c); has_r2c = false; }
		if (has_c2r) { cufftDestroy(plan_c2r); has_c2r = false; }
		if (d_work)      { cudaFree(d_work);      d_work = nullptr; }
		if (d_sums)      { cudaFree(d_sums);      d_sums = nullptr; }
		if (d_out_batch) { cudaFree(d_out_batch); d_out_batch = nullptr; }
		if (d_fs_out)    { cudaFree(d_fs_out);    d_fs_out = nullptr; }
		if (d_fs_in)     { cudaFree(d_fs_in);     d_fs_in = nullptr; }
		if (d_crop)      { cudaFree(d_crop);      d_crop = nullptr; }
		if (d_in)        { cudaFree(d_in);        d_in = nullptr; }
		cudaGetLastError();
	};

	bool plan_ok = false;
	while (batch_size >= 1)
	{
		long long int n_r2c[2] = { static_cast<long long int>(crop_h), static_cast<long long int>(w_in) };
		long long int n_c2r[2] = { static_cast<long long int>(h_out), static_cast<long long int>(w_out) };
		long long int r_in_embed[2] = { static_cast<long long int>(crop_h), static_cast<long long int>(w_in) };
		long long int c_in_embed[2] = { static_cast<long long int>(crop_h), static_cast<long long int>(wh_in) };
		long long int c_out_embed[2] = { static_cast<long long int>(h_out), static_cast<long long int>(wh_out) };
		long long int r_out_embed[2] = { static_cast<long long int>(h_out), static_cast<long long int>(w_out) };
		const long long int rdist_in = static_cast<long long int>(crop_plane);
		const long long int cdist_in = static_cast<long long int>(fs_in_plane);
		const long long int cdist_out = static_cast<long long int>(fs_out_plane);
		const long long int rdist_out = static_cast<long long int>(out_plane);

		ws_r2c = 0;
		ws_c2r = 0;
		bool ok = true;
		if (cufftCreate(&plan_r2c) != CUFFT_SUCCESS) ok = false;
		else has_r2c = true;
		if (ok && cufftSetAutoAllocation(plan_r2c, 0) != CUFFT_SUCCESS) ok = false;
		if (ok && cufftMakePlanMany64(plan_r2c, 2, n_r2c,
				r_in_embed, 1, rdist_in, c_in_embed, 1, cdist_in,
				CUFFT_R2C, batch_size, &ws_r2c) != CUFFT_SUCCESS) ok = false;

		if (ok)
		{
			if (cufftCreate(&plan_c2r) != CUFFT_SUCCESS) ok = false;
			else has_c2r = true;
		}
		if (ok && cufftSetAutoAllocation(plan_c2r, 0) != CUFFT_SUCCESS) ok = false;
		if (ok && cufftMakePlanMany64(plan_c2r, 2, n_c2r,
				c_out_embed, 1, cdist_out, r_out_embed, 1, rdist_out,
				CUFFT_C2R, batch_size, &ws_c2r) != CUFFT_SUCCESS) ok = false;

		if (ok)
		{
			const size_t ws_max = std::max(ws_r2c, ws_c2r);
			const size_t needed = static_cast<size_t>(batch_size) * per_frame_bytes + ws_max;
			const size_t lim = (batch_size > 1) ? budget_45 : budget_75;
			if (needed <= lim)
			{
				plan_ok = true;
				break;
			}
		}

		if (has_r2c) { cufftDestroy(plan_r2c); has_r2c = false; }
		if (has_c2r) { cufftDestroy(plan_c2r); has_c2r = false; }
		cudaGetLastError();

		if (batch_size == 1) break;
		batch_size = std::max(1, batch_size / 2);
	}

	if (!plan_ok)
	{
		cleanup();
		setFailReason(fail_reason, "2D cuFFT plan or 45% VRAM budget exceeded in GPU FourierCrop");
		return false;
	}

	const size_t ws_max = std::max(ws_r2c, ws_c2r);
	if (cudaMalloc(&d_in, static_cast<size_t>(batch_size) * in_frame_bytes) != cudaSuccess ||
	    cudaMalloc(&d_crop, static_cast<size_t>(batch_size) * crop_bytes) != cudaSuccess ||
	    cudaMalloc(&d_fs_in, static_cast<size_t>(batch_size) * fs_in_bytes) != cudaSuccess ||
	    cudaMalloc(&d_fs_out, static_cast<size_t>(batch_size) * fs_out_bytes) != cudaSuccess ||
	    cudaMalloc(&d_out_batch, static_cast<size_t>(batch_size) * out_frame_bytes) != cudaSuccess ||
	    (do_zero_dc && cudaMalloc(&d_sums, static_cast<size_t>(batch_size) * sizeof(double)) != cudaSuccess) ||
	    (ws_max > 0 && cudaMalloc(&d_work, ws_max) != cudaSuccess))
	{
		cleanup();
		setFailReason(fail_reason, "cudaMalloc failed in GPU FourierCrop");
		return false;
	}

	if ((ws_r2c > 0 && cufftSetWorkArea(plan_r2c, d_work) != CUFFT_SUCCESS) ||
	    (ws_c2r > 0 && cufftSetWorkArea(plan_c2r, d_work) != CUFFT_SUCCESS))
	{
		cleanup();
		setFailReason(fail_reason, "cufftSetWorkArea failed in GPU FourierCrop");
		return false;
	}

	const double total_scale = 1.0 / (factor * sqrt(static_cast<double>(crop_plane)) * sqrt(static_cast<double>(out_plane)));
	const double inv_in_plane = 1.0 / static_cast<double>(in_plane);
	const unsigned int blocks_sum_x = static_cast<unsigned int>(
		std::min<size_t>(std::max<size_t>(1ULL, (in_plane + 2047ULL) / 2048ULL), 256ULL));

	for (int f0 = 0; f0 < fc; f0 += batch_size)
	{
		const int cur_batch = std::min(batch_size, fc - f0);
		const size_t cur_in_elems = static_cast<size_t>(cur_batch) * in_plane;
		const size_t cur_crop_elems = static_cast<size_t>(cur_batch) * crop_plane;
		const size_t cur_fs_out_elems = static_cast<size_t>(cur_batch) * fs_out_plane;
		const size_t cur_out_elems = static_cast<size_t>(cur_batch) * out_plane;

		if (cudaMemcpy(d_in, h_in + static_cast<size_t>(f0) * in_plane,
				cur_in_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
		{
			cleanup();
			setFailReason(fail_reason, "H2D copy failed in GPU FourierCrop");
			return false;
		}

		if (do_zero_dc)
		{
			if (cudaMemset(d_sums, 0, static_cast<size_t>(cur_batch) * sizeof(double)) != cudaSuccess)
			{
				cleanup();
				setFailReason(fail_reason, "cudaMemset(d_sums) failed in GPU FourierCrop");
				return false;
			}
			dim3 grid_sum(blocks_sum_x, static_cast<unsigned int>(cur_batch), 1);
			k_reduceFrameSumsFP64<<<grid_sum, threads>>>(d_in, in_plane, cur_batch, d_sums);
			k_sumsToMeansFP64<<<(cur_batch + threads - 1) / threads, threads>>>(d_sums, cur_batch, inv_in_plane);
			if (cudaGetLastError() != cudaSuccess)
			{
				cleanup();
				setFailReason(fail_reason, "zeroDC reduction launch failed in GPU FourierCrop");
				return false;
			}
		}

		const int blocks_crop = static_cast<int>(std::min<size_t>((cur_crop_elems + threads - 1) / threads, 65535ULL));
		k_cropAndCenter2DBatch<<<blocks_crop, threads>>>(
			d_in, d_crop, w, h, w_in, crop_h, cur_batch, do_zero_dc ? d_sums : nullptr);
		if (cudaGetLastError() != cudaSuccess ||
		    cufftExecR2C(plan_r2c, d_crop, d_fs_in) != CUFFT_SUCCESS)
		{
			cleanup();
			setFailReason(fail_reason, "cropAndCenter or cufftExecR2C failed in GPU FourierCrop");
			return false;
		}

		const int blocks_fc = static_cast<int>(std::min<size_t>((cur_fs_out_elems + threads - 1) / threads, 65535ULL));
		k_fourierCropDecenter2DBatch<<<blocks_fc, threads>>>(
			d_fs_in, d_fs_out, wh_in, crop_h, wh_out, h_out, cur_batch, total_scale);
		if (cudaGetLastError() != cudaSuccess ||
		    cufftExecC2R(plan_c2r, d_fs_out, d_out_batch) != CUFFT_SUCCESS)
		{
			cleanup();
			setFailReason(fail_reason, "fourierCropDecenter or cufftExecC2R failed in GPU FourierCrop");
			return false;
		}

		const cudaMemcpyKind copy_kind = dst_is_device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
		if (cudaMemcpy(dst_ptr + static_cast<size_t>(f0) * out_plane, d_out_batch,
				cur_out_elems * sizeof(float), copy_kind) != cudaSuccess)
		{
			cleanup();
			setFailReason(fail_reason, "output copy failed in GPU FourierCrop");
			return false;
		}
	}

	if (cudaDeviceSynchronize() != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "cudaDeviceSynchronize failed in GPU FourierCrop");
		return false;
	}

	cleanup();
	return true;
}

} // anonymous namespace

bool tomoGpuZeroDcAndResample2D(
	const float* h_in,
	int w,
	int h,
	int fc,
	bool do_zero_dc,
	bool do_resample,
	bool fourier_crop,
	double factor,
	bool keep_size_even,
	float* h_out_ptr,
	int w_out,
	int h_out,
	int gpu_dev_id,
	size_t min_free_gpu_bytes,
	std::string* fail_reason)
{
	if (fc <= 0) return true;
	ScopedDeviceGuard dev_guard(gpu_dev_id);
	if (!dev_guard.ok())
	{
		setFailReason(fail_reason, "cudaSetDevice failed in tomoGpuZeroDcAndResample2D");
		return false;
	}
	return runZeroDcAndResample2DCore(
		h_in, w, h, fc, do_zero_dc, do_resample, fourier_crop, factor, keep_size_even,
		h_out_ptr, false, w_out, h_out, min_free_gpu_bytes, fail_reason);
}

bool tomoGpuApplyCtf(
	float* h_stackAct,
	float* h_psfStack,
	int w,
	int h,
	int fc,
	double pixelSizeAct,
	const TomoReconCtfParams* h_ctfs,
	int gpu_dev_id,
	size_t min_free_gpu_bytes,
	std::string* fail_reason)
{
	if (fc <= 0) return true;
	if (w < 2 || h <= 0 || h_stackAct == nullptr || h_ctfs == nullptr || pixelSizeAct <= 0.0)
	{
		setFailReason(fail_reason, "invalid arguments to tomoGpuApplyCtf");
		return false;
	}

	ScopedDeviceGuard dev_guard(gpu_dev_id);
	if (!dev_guard.ok())
	{
		setFailReason(fail_reason, "cudaSetDevice failed in tomoGpuApplyCtf");
		return false;
	}

	const size_t usable = queryUsableVramBytes(min_free_gpu_bytes);
	if (usable == 0)
	{
		setFailReason(fail_reason, "insufficient free VRAM in tomoGpuApplyCtf");
		return false;
	}

	const int wh = w / 2 + 1;
	const bool do_psf = (h_psfStack != nullptr);
	const size_t frame_real_elems = static_cast<size_t>(w) * static_cast<size_t>(h);
	const size_t frame_cplx_elems = static_cast<size_t>(wh) * static_cast<size_t>(h);
	const size_t frame_real_bytes = frame_real_elems * sizeof(float);
	const size_t frame_cplx_bytes = frame_cplx_elems * sizeof(cufftComplex);
	const size_t per_frame_bytes = frame_real_bytes + (do_psf ? 2ULL : 1ULL) * frame_cplx_bytes;
	const size_t ctfs_bytes = static_cast<size_t>(fc) * sizeof(TomoReconCtfParams);

	if (ctfs_bytes >= usable)
	{
		setFailReason(fail_reason, "insufficient VRAM for CTF parameter buffer");
		return false;
	}

	const size_t budget_50 = (usable - ctfs_bytes) / 2ULL;
	const size_t budget_75 = static_cast<size_t>((usable - ctfs_bytes) * 0.75);

	int batch_size = static_cast<int>(std::min<size_t>(
		static_cast<size_t>(fc),
		std::max<size_t>(1ULL, budget_50 / std::max<size_t>(1ULL, per_frame_bytes))));

	cufftHandle plan_r2c = 0;
	cufftHandle plan_c2r = 0;
	bool has_r2c = false;
	bool has_c2r = false;
	size_t ws_r2c = 0;
	size_t ws_c2r = 0;

	float* d_real = nullptr;
	cufftComplex* d_frameFS = nullptr;
	cufftComplex* d_psfFS = nullptr;
	TomoReconCtfParams* d_ctfs = nullptr;
	void* d_work = nullptr;

	auto cleanup = [&]()
	{
		if (has_r2c) { cufftDestroy(plan_r2c); has_r2c = false; }
		if (has_c2r) { cufftDestroy(plan_c2r); has_c2r = false; }
		if (d_work)    { cudaFree(d_work);    d_work = nullptr; }
		if (d_ctfs)    { cudaFree(d_ctfs);    d_ctfs = nullptr; }
		if (d_psfFS)   { cudaFree(d_psfFS);   d_psfFS = nullptr; }
		if (d_frameFS) { cudaFree(d_frameFS); d_frameFS = nullptr; }
		if (d_real)    { cudaFree(d_real);    d_real = nullptr; }
		cudaGetLastError();
	};

	const int nx_out = 2 * (wh - 1);
	const size_t frame_out_elems = static_cast<size_t>(nx_out) * static_cast<size_t>(h);

	bool plan_ok = false;
	while (batch_size >= 1)
	{
		long long int n_r2c[2] = { static_cast<long long int>(h), static_cast<long long int>(w) };
		long long int n_c2r[2] = { static_cast<long long int>(h), static_cast<long long int>(nx_out) };
		long long int r_embed[2] = { static_cast<long long int>(h), static_cast<long long int>(w) };
		long long int c_embed[2] = { static_cast<long long int>(h), static_cast<long long int>(wh) };
		const long long int rdist = static_cast<long long int>(frame_real_elems);
		const long long int cdist = static_cast<long long int>(frame_cplx_elems);

		ws_r2c = 0;
		ws_c2r = 0;

		bool ok = true;
		if (cufftCreate(&plan_r2c) != CUFFT_SUCCESS) ok = false;
		else has_r2c = true;
		if (ok && cufftSetAutoAllocation(plan_r2c, 0) != CUFFT_SUCCESS) ok = false;
		if (ok && cufftMakePlanMany64(plan_r2c, 2, n_r2c,
				r_embed, 1, rdist, c_embed, 1, cdist,
				CUFFT_R2C, batch_size, &ws_r2c) != CUFFT_SUCCESS) ok = false;

		if (ok)
		{
			if (cufftCreate(&plan_c2r) != CUFFT_SUCCESS) ok = false;
			else has_c2r = true;
		}
		if (ok && cufftSetAutoAllocation(plan_c2r, 0) != CUFFT_SUCCESS) ok = false;
		if (ok && cufftMakePlanMany64(plan_c2r, 2, n_c2r,
				c_embed, 1, cdist, r_embed, 1, rdist,
				CUFFT_C2R, batch_size, &ws_c2r) != CUFFT_SUCCESS) ok = false;

		if (ok)
		{
			const size_t ws_max = std::max(ws_r2c, ws_c2r);
			const size_t needed = static_cast<size_t>(batch_size) * per_frame_bytes + ws_max;
			const size_t lim = (batch_size > 1) ? budget_50 : budget_75;
			if (needed <= lim)
			{
				plan_ok = true;
				break;
			}
		}

		if (has_r2c) { cufftDestroy(plan_r2c); has_r2c = false; }
		if (has_c2r) { cufftDestroy(plan_c2r); has_c2r = false; }
		cudaGetLastError();

		if (batch_size == 1) break;
		batch_size = std::max(1, batch_size / 2);
	}

	if (!plan_ok)
	{
		cleanup();
		setFailReason(fail_reason, "2D cuFFT plan or VRAM budget exceeded in tomoGpuApplyCtf");
		return false;
	}

	const size_t ws_max = std::max(ws_r2c, ws_c2r);
	if (cudaMalloc(&d_real, static_cast<size_t>(batch_size) * frame_real_bytes) != cudaSuccess ||
	    cudaMalloc(&d_frameFS, static_cast<size_t>(batch_size) * frame_cplx_bytes) != cudaSuccess ||
	    (do_psf && cudaMalloc(&d_psfFS, static_cast<size_t>(batch_size) * frame_cplx_bytes) != cudaSuccess) ||
	    cudaMalloc(&d_ctfs, ctfs_bytes) != cudaSuccess ||
	    (ws_max > 0 && cudaMalloc(&d_work, ws_max) != cudaSuccess))
	{
		cleanup();
		setFailReason(fail_reason, "cudaMalloc failed in tomoGpuApplyCtf");
		return false;
	}

	if ((ws_r2c > 0 && cufftSetWorkArea(plan_r2c, d_work) != CUFFT_SUCCESS) ||
	    (ws_c2r > 0 && cufftSetWorkArea(plan_c2r, d_work) != CUFFT_SUCCESS))
	{
		cleanup();
		setFailReason(fail_reason, "cufftSetWorkArea failed in tomoGpuApplyCtf");
		return false;
	}

	if (cudaMemcpy(d_ctfs, h_ctfs, ctfs_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "H2D copy of CTF params failed in tomoGpuApplyCtf");
		return false;
	}

	const double inv_box_x = 1.0 / (pixelSizeAct * static_cast<double>(w));
	const double inv_box_y = 1.0 / (pixelSizeAct * static_cast<double>(h));
	const double inv_sqrtN_in = 1.0 / sqrt(static_cast<double>(frame_real_elems));
	const double inv_sqrtN_out = 1.0 / sqrt(static_cast<double>(frame_out_elems));
	const int threads = 256;

	for (int f0 = 0; f0 < fc; f0 += batch_size)
	{
		const int cur_batch = std::min(batch_size, fc - f0);
		const size_t real_elems = static_cast<size_t>(cur_batch) * frame_real_elems;
		const size_t cplx_elems = static_cast<size_t>(cur_batch) * frame_cplx_elems;
		const size_t host_off = static_cast<size_t>(f0) * frame_real_elems;

		if (cudaMemcpy(d_real, h_stackAct + host_off,
				real_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
		{
			cleanup();
			REPORT_ERROR("tomoGpuApplyCtf fatal error: H2D copy of frame batch failed");
		}

		if (cufftExecR2C(plan_r2c, d_real, d_frameFS) != CUFFT_SUCCESS)
		{
			cleanup();
			REPORT_ERROR("tomoGpuApplyCtf fatal error: cufftExecR2C failed");
		}

		const int blocks_c = static_cast<int>(std::min<size_t>((cplx_elems + threads - 1) / threads, 65535ULL));
		k_applyCtf2DBatch<<<blocks_c, threads>>>(
			d_frameFS, d_psfFS, d_ctfs, f0, cur_batch,
			wh, h, inv_box_x, inv_box_y, inv_sqrtN_in);
		if (cudaGetLastError() != cudaSuccess)
		{
			cleanup();
			REPORT_ERROR("tomoGpuApplyCtf fatal error: k_applyCtf2DBatch launch failed");
		}

		if (nx_out < w)
		{
			if (cudaMemset(d_real, 0, real_elems * sizeof(float)) != cudaSuccess)
			{
				cleanup();
				REPORT_ERROR("tomoGpuApplyCtf fatal error: cudaMemset (frame) failed");
			}
		}

		if (cufftExecC2R(plan_c2r, d_frameFS, d_real) != CUFFT_SUCCESS)
		{
			cleanup();
			REPORT_ERROR("tomoGpuApplyCtf fatal error: cufftExecC2R (frame) failed");
		}

		const int blocks_r = static_cast<int>(std::min<size_t>((real_elems + threads - 1) / threads, 65535ULL));
		k_scaleReal1D<<<blocks_r, threads>>>(d_real, real_elems, inv_sqrtN_out);
		if (cudaGetLastError() != cudaSuccess)
		{
			cleanup();
			REPORT_ERROR("tomoGpuApplyCtf fatal error: k_scaleReal1D (frame) launch failed");
		}

		if (cudaMemcpy(h_stackAct + host_off, d_real,
				real_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
		{
			cleanup();
			REPORT_ERROR("tomoGpuApplyCtf fatal error: D2H copy of stackAct batch failed");
		}

		if (do_psf)
		{
			if (nx_out < w)
			{
				if (cudaMemset(d_real, 0, real_elems * sizeof(float)) != cudaSuccess)
				{
					cleanup();
					REPORT_ERROR("tomoGpuApplyCtf fatal error: cudaMemset (psf) failed");
				}
			}

			if (cufftExecC2R(plan_c2r, d_psfFS, d_real) != CUFFT_SUCCESS)
			{
				cleanup();
				REPORT_ERROR("tomoGpuApplyCtf fatal error: cufftExecC2R (psf) failed");
			}

			k_scaleReal1D<<<blocks_r, threads>>>(d_real, real_elems, inv_sqrtN_out);
			if (cudaGetLastError() != cudaSuccess)
			{
				cleanup();
				REPORT_ERROR("tomoGpuApplyCtf fatal error: k_scaleReal1D (psf) launch failed");
			}

			if (cudaMemcpy(h_psfStack + host_off, d_real,
					real_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
			{
				cleanup();
				REPORT_ERROR("tomoGpuApplyCtf fatal error: D2H copy of psfStack batch failed");
			}
		}
	}

	if (cudaDeviceSynchronize() != cudaSuccess)
	{
		cleanup();
		REPORT_ERROR("tomoGpuApplyCtf fatal error: cudaDeviceSynchronize failed");
	}

	cleanup();
	return true;
}

bool tomoGpuBackproject(
	const float* h_stack,
	int sx,
	int sy,
	int fc,
	const TomoReconProj2x4* h_proj,
	float* h_out,
	int nx,
	int ny,
	int nz,
	double origin_x,
	double origin_y,
	double origin_z,
	double spacing,
	double taperFalloff,
	double taperDist,
	bool accumulate,
	int gpu_dev_id,
	size_t min_free_gpu_bytes,
	std::string* fail_reason)
{
	if (nx <= 0 || ny <= 0 || nz <= 0 || fc <= 0) return true;
	if (sx <= 0 || sy <= 0 || h_stack == nullptr || h_proj == nullptr || h_out == nullptr)
	{
		setFailReason(fail_reason, "invalid arguments to tomoGpuBackproject");
		return false;
	}

	ScopedDeviceGuard dev_guard(gpu_dev_id);
	if (!dev_guard.ok())
	{
		setFailReason(fail_reason, "cudaSetDevice failed in tomoGpuBackproject");
		return false;
	}

	const size_t usable = queryUsableVramBytes(min_free_gpu_bytes);
	const size_t stack_bytes = static_cast<size_t>(sx) * static_cast<size_t>(sy) * static_cast<size_t>(fc) * sizeof(float);
	const size_t proj_bytes = static_cast<size_t>(fc) * sizeof(TomoReconProj2x4);
	const size_t slice_elems = static_cast<size_t>(nx) * static_cast<size_t>(ny);
	const size_t slice_bytes = slice_elems * sizeof(float);

	if (usable == 0 || (stack_bytes + proj_bytes + slice_bytes) > static_cast<size_t>(usable * 0.85))
	{
		setFailReason(fail_reason, "insufficient free VRAM for stack + Z-slab in tomoGpuBackproject");
		return false;
	}

	float* d_stack = nullptr;
	TomoReconProj2x4* d_proj = nullptr;
	float* d_slab = nullptr;

	auto cleanup = [&]()
	{
		if (d_slab)  { cudaFree(d_slab);  d_slab = nullptr; }
		if (d_proj)  { cudaFree(d_proj);  d_proj = nullptr; }
		if (d_stack) { cudaFree(d_stack); d_stack = nullptr; }
		cudaGetLastError();
	};

	if (cudaMalloc(&d_stack, stack_bytes) != cudaSuccess ||
	    cudaMalloc(&d_proj, proj_bytes) != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "cudaMalloc failed for stack/proj in tomoGpuBackproject");
		return false;
	}

	if (cudaMemcpy(d_stack, h_stack, stack_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
	    cudaMemcpy(d_proj, h_proj, proj_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "H2D copy failed for stack/proj in tomoGpuBackproject");
		return false;
	}

	// Dynamically size Z-slab to <= 50% of remaining free VRAM (capped at 256 slices).
	const size_t usable_after = queryUsableVramBytes(min_free_gpu_bytes);
	const size_t slab_budget = usable_after / 2ULL;
	size_t slab_z = std::min<size_t>(
		static_cast<size_t>(nz),
		std::min<size_t>(256ULL, std::max<size_t>(1ULL, slab_budget / std::max<size_t>(1ULL, slice_bytes))));

	while (slab_z >= 1)
	{
		if (cudaMalloc(&d_slab, slab_z * slice_bytes) == cudaSuccess)
		{
			break;
		}
		cudaGetLastError();
		if (slab_z == 1)
		{
			cleanup();
			setFailReason(fail_reason, "cudaMalloc failed for Z-slab in tomoGpuBackproject");
			return false;
		}
		slab_z = std::max<size_t>(1ULL, slab_z / 2ULL);
	}

	const bool doTaper = (taperFalloff != 0.0 || taperDist != 0.0);
	const dim3 block(32, 8, 1);

	for (int z0 = 0; z0 < nz; z0 += static_cast<int>(slab_z))
	{
		const int cur_z = std::min(static_cast<int>(slab_z), nz - z0);
		const size_t slab_elems = static_cast<size_t>(cur_z) * slice_elems;
		const size_t host_off = static_cast<size_t>(z0) * slice_elems;

		if (accumulate)
		{
			if (cudaMemcpy(d_slab, h_out + host_off,
					slab_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
			{
				cleanup();
				REPORT_ERROR("tomoGpuBackproject fatal error: H2D copy of slab failed");
			}
		}

		const dim3 grid(
			static_cast<unsigned int>((nx + block.x - 1) / block.x),
			static_cast<unsigned int>((ny + block.y - 1) / block.y),
			static_cast<unsigned int>(cur_z));

		if (doTaper)
		{
			if (accumulate)
			{
				k_backprojectSlab<true, true><<<grid, block>>>(
					d_stack, sx, sy, fc, d_proj, d_slab,
					nx, ny, z0, cur_z,
					origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist);
			}
			else
			{
				k_backprojectSlab<true, false><<<grid, block>>>(
					d_stack, sx, sy, fc, d_proj, d_slab,
					nx, ny, z0, cur_z,
					origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist);
			}
		}
		else
		{
			if (accumulate)
			{
				k_backprojectSlab<false, true><<<grid, block>>>(
					d_stack, sx, sy, fc, d_proj, d_slab,
					nx, ny, z0, cur_z,
					origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist);
			}
			else
			{
				k_backprojectSlab<false, false><<<grid, block>>>(
					d_stack, sx, sy, fc, d_proj, d_slab,
					nx, ny, z0, cur_z,
					origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist);
			}
		}

		if (cudaGetLastError() != cudaSuccess)
		{
			cleanup();
			REPORT_ERROR("tomoGpuBackproject fatal error: k_backprojectSlab launch failed");
		}

		if (cudaMemcpy(h_out + host_off, d_slab,
				slab_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
		{
			cleanup();
			REPORT_ERROR("tomoGpuBackproject fatal error: D2H copy of slab failed");
		}
	}

	if (cudaDeviceSynchronize() != cudaSuccess)
	{
		cleanup();
		REPORT_ERROR("tomoGpuBackproject fatal error: cudaDeviceSynchronize failed");
	}

	cleanup();
	return true;
}

bool tomoGpuBackprojectPsf(
	const TomoReconProj2x4* h_proj,
	int fc,
	float* h_psf,
	int nx,
	int ny,
	int nz,
	double spacing,
	bool accumulate,
	int gpu_dev_id,
	size_t min_free_gpu_bytes,
	std::string* fail_reason)
{
	if (nx <= 0 || ny <= 0 || nz <= 0 || fc <= 0) return true;
	if (h_proj == nullptr || h_psf == nullptr)
	{
		setFailReason(fail_reason, "invalid arguments to tomoGpuBackprojectPsf");
		return false;
	}

	ScopedDeviceGuard dev_guard(gpu_dev_id);
	if (!dev_guard.ok())
	{
		setFailReason(fail_reason, "cudaSetDevice failed in tomoGpuBackprojectPsf");
		return false;
	}

	// Match RealSpaceBackprojection::backprojectPsf integer division (dest.xdim/2, dest.ydim/2, dest.zdim/2).
	const double cx = static_cast<double>(nx / 2);
	const double cy = static_cast<double>(ny / 2);
	const double cz = static_cast<double>(nz / 2);

	std::vector<TomoReconPsfProj> h_psf_proj(static_cast<size_t>(fc));
	for (int f = 0; f < fc; f++)
	{
		const TomoReconProj2x4& P = h_proj[f];
		TomoReconPsfProj& Q = h_psf_proj[static_cast<size_t>(f)];
		Q.r00 = P.r00; Q.r01 = P.r01; Q.r02 = P.r02; Q.r03 = P.r03;
		Q.r10 = P.r10; Q.r11 = P.r11; Q.r12 = P.r12; Q.r13 = P.r13;
		Q.ox = P.r00 * cx + P.r01 * cy + P.r02 * cz + P.r03;
		Q.oy = P.r10 * cx + P.r11 * cy + P.r12 * cz + P.r13;
	}

	const size_t usable = queryUsableVramBytes(min_free_gpu_bytes);
	const size_t proj_bytes = static_cast<size_t>(fc) * sizeof(TomoReconPsfProj);
	const size_t slice_elems = static_cast<size_t>(nx) * static_cast<size_t>(ny);
	const size_t slice_bytes = slice_elems * sizeof(float);

	if (usable == 0 || (proj_bytes + slice_bytes) > static_cast<size_t>(usable * 0.85))
	{
		setFailReason(fail_reason, "insufficient free VRAM in tomoGpuBackprojectPsf");
		return false;
	}

	TomoReconPsfProj* d_proj = nullptr;
	float* d_slab = nullptr;

	auto cleanup = [&]()
	{
		if (d_slab) { cudaFree(d_slab); d_slab = nullptr; }
		if (d_proj) { cudaFree(d_proj); d_proj = nullptr; }
		cudaGetLastError();
	};

	if (cudaMalloc(&d_proj, proj_bytes) != cudaSuccess ||
	    cudaMemcpy(d_proj, h_psf_proj.data(), proj_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "proj allocation/upload failed in tomoGpuBackprojectPsf");
		return false;
	}

	const size_t usable_after = queryUsableVramBytes(min_free_gpu_bytes);
	const size_t slab_budget = usable_after / 2ULL;
	size_t slab_z = std::min<size_t>(
		static_cast<size_t>(nz),
		std::min<size_t>(256ULL, std::max<size_t>(1ULL, slab_budget / std::max<size_t>(1ULL, slice_bytes))));

	while (slab_z >= 1)
	{
		if (cudaMalloc(&d_slab, slab_z * slice_bytes) == cudaSuccess)
		{
			break;
		}
		cudaGetLastError();
		if (slab_z == 1)
		{
			cleanup();
			setFailReason(fail_reason, "cudaMalloc failed for Z-slab in tomoGpuBackprojectPsf");
			return false;
		}
		slab_z = std::max<size_t>(1ULL, slab_z / 2ULL);
	}

	const dim3 block(32, 8, 1);

	for (int z0 = 0; z0 < nz; z0 += static_cast<int>(slab_z))
	{
		const int cur_z = std::min(static_cast<int>(slab_z), nz - z0);
		const size_t slab_elems = static_cast<size_t>(cur_z) * slice_elems;
		const size_t host_off = static_cast<size_t>(z0) * slice_elems;

		if (accumulate)
		{
			if (cudaMemcpy(d_slab, h_psf + host_off,
					slab_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
			{
				cleanup();
				REPORT_ERROR("tomoGpuBackprojectPsf fatal error: H2D copy of slab failed");
			}
		}

		const dim3 grid(
			static_cast<unsigned int>((nx + block.x - 1) / block.x),
			static_cast<unsigned int>((ny + block.y - 1) / block.y),
			static_cast<unsigned int>(cur_z));

		if (accumulate)
		{
			k_backprojectPsfSlab<true><<<grid, block>>>(
				d_proj, fc, d_slab, nx, ny, z0, cur_z, spacing);
		}
		else
		{
			k_backprojectPsfSlab<false><<<grid, block>>>(
				d_proj, fc, d_slab, nx, ny, z0, cur_z, spacing);
		}

		if (cudaGetLastError() != cudaSuccess)
		{
			cleanup();
			REPORT_ERROR("tomoGpuBackprojectPsf fatal error: k_backprojectPsfSlab launch failed");
		}

		if (cudaMemcpy(h_psf + host_off, d_slab,
				slab_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
		{
			cleanup();
			REPORT_ERROR("tomoGpuBackprojectPsf fatal error: D2H copy of slab failed");
		}
	}

	if (cudaDeviceSynchronize() != cudaSuccess)
	{
		cleanup();
		REPORT_ERROR("tomoGpuBackprojectPsf fatal error: cudaDeviceSynchronize failed");
	}

	cleanup();
	return true;
}

bool tomoGpuCorrect3D_RS(
	const float* h_data,
	const float* h_psf,
	float* h_out,
	int nx,
	int ny,
	int nz,
	double wiener_offset,
	int gpu_dev_id,
	size_t min_free_gpu_bytes,
	std::string* fail_reason)
{
	if (nx < 2 || ny <= 0 || nz <= 0 || h_data == nullptr || h_psf == nullptr || h_out == nullptr)
	{
		setFailReason(fail_reason, "invalid arguments to tomoGpuCorrect3D_RS");
		return false;
	}

	ScopedDeviceGuard dev_guard(gpu_dev_id);
	if (!dev_guard.ok())
	{
		setFailReason(fail_reason, "cudaSetDevice failed in tomoGpuCorrect3D_RS");
		return false;
	}

	size_t free_b = 0, total_b = 0;
	if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
	{
		cudaGetLastError();
		setFailReason(fail_reason, "cudaMemGetInfo failed in tomoGpuCorrect3D_RS");
		return false;
	}
	if (free_b <= min_free_gpu_bytes + kSafetyMarginBytes)
	{
		setFailReason(fail_reason, "insufficient free VRAM in tomoGpuCorrect3D_RS");
		return false;
	}
	const size_t avail = free_b - min_free_gpu_bytes;
	const size_t budget = std::min(
		static_cast<size_t>(avail * 0.75),
		avail - kSafetyMarginBytes);

	const int wh = nx / 2 + 1;
	// Match FFT::inverseFourierTransform + FFT::resizeRealToMatch:
	// when nx is odd, the C2R inverse transform produces nx_out = 2 * (wh - 1) = nx - 1.
	const int nx_out = 2 * (wh - 1);
	const size_t n_real = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
	const size_t n_real_out = static_cast<size_t>(nx_out) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
	const size_t n_cplx = static_cast<size_t>(wh) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
	const size_t real_bytes = n_real * sizeof(float);
	const size_t real_out_bytes = n_real_out * sizeof(float);
	const size_t cplx_bytes = n_cplx * sizeof(cufftComplex);

	// Fast pre-check before cuFFT plan creation: need d_real + d_dataFS + d_psfFS (+ workspace).
	if (real_bytes + 2ULL * cplx_bytes > budget)
	{
		setFailReason(fail_reason, "3D volume exceeds 75% free VRAM budget in tomoGpuCorrect3D_RS");
		return false;
	}

	cufftHandle plan_r2c = 0;
	cufftHandle plan_c2r = 0;
	bool has_r2c = false;
	bool has_c2r = false;
	float* d_real = nullptr;
	cufftComplex* d_dataFS = nullptr;
	cufftComplex* d_psfFS = nullptr;
	void* d_work = nullptr;

	auto cleanup = [&]()
	{
		if (has_r2c) { cufftDestroy(plan_r2c); has_r2c = false; }
		if (has_c2r) { cufftDestroy(plan_c2r); has_c2r = false; }
		if (d_work)   { cudaFree(d_work);   d_work = nullptr; }
		if (d_psfFS)  { cudaFree(d_psfFS);  d_psfFS = nullptr; }
		if (d_dataFS) { cudaFree(d_dataFS); d_dataFS = nullptr; }
		if (d_real)   { cudaFree(d_real);   d_real = nullptr; }
		cudaGetLastError();
	};

	long long int n_fwd[3];
	long long int n_inv[3];
	long long int r_embed_fwd[3];
	long long int r_embed_inv[3];
	long long int c_embed[3];
	int rank = 0;
	if (nz > 1)
	{
		n_fwd[rank] = nz; n_inv[rank] = nz;
		r_embed_fwd[rank] = nz; r_embed_inv[rank] = nz;
		c_embed[rank] = nz;
		rank++;
	}
	if (ny > 1 || nz > 1)
	{
		n_fwd[rank] = ny; n_inv[rank] = ny;
		r_embed_fwd[rank] = ny; r_embed_inv[rank] = ny;
		c_embed[rank] = ny;
		rank++;
	}
	n_fwd[rank] = nx;     r_embed_fwd[rank] = nx;
	n_inv[rank] = nx_out; r_embed_inv[rank] = nx_out;
	c_embed[rank] = wh;
	rank++;

	const long long int rdist_fwd = static_cast<long long int>(n_real);
	const long long int rdist_inv = static_cast<long long int>(n_real_out);
	const long long int cdist = static_cast<long long int>(n_cplx);

	size_t ws_r2c = 0;
	size_t ws_c2r = 0;

	if (cufftCreate(&plan_r2c) != CUFFT_SUCCESS)
	{
		cleanup();
		setFailReason(fail_reason, "cufftCreate(r2c) failed in tomoGpuCorrect3D_RS");
		return false;
	}
	has_r2c = true;
	if (cufftSetAutoAllocation(plan_r2c, 0) != CUFFT_SUCCESS ||
	    cufftMakePlanMany64(plan_r2c, rank, n_fwd,
			r_embed_fwd, 1, rdist_fwd, c_embed, 1, cdist,
			CUFFT_R2C, 1, &ws_r2c) != CUFFT_SUCCESS)
	{
		cleanup();
		setFailReason(fail_reason, "cufftMakePlanMany64(r2c) failed in tomoGpuCorrect3D_RS");
		return false;
	}

	if (cufftCreate(&plan_c2r) != CUFFT_SUCCESS)
	{
		cleanup();
		setFailReason(fail_reason, "cufftCreate(c2r) failed in tomoGpuCorrect3D_RS");
		return false;
	}
	has_c2r = true;
	if (cufftSetAutoAllocation(plan_c2r, 0) != CUFFT_SUCCESS ||
	    cufftMakePlanMany64(plan_c2r, rank, n_inv,
			c_embed, 1, cdist, r_embed_inv, 1, rdist_inv,
			CUFFT_C2R, 1, &ws_c2r) != CUFFT_SUCCESS)
	{
		cleanup();
		setFailReason(fail_reason, "cufftMakePlanMany64(c2r) failed in tomoGpuCorrect3D_RS");
		return false;
	}

	const size_t ws_max = std::max(ws_r2c, ws_c2r);
	const size_t total_needed = real_bytes + 2ULL * cplx_bytes + ws_max;
	if (total_needed > budget)
	{
		cleanup();
		setFailReason(fail_reason, "3D cuFFT + buffers exceed 75% free VRAM budget");
		return false;
	}

	if (cudaMalloc(&d_real, real_bytes) != cudaSuccess ||
	    cudaMalloc(&d_dataFS, cplx_bytes) != cudaSuccess ||
	    cudaMalloc(&d_psfFS, cplx_bytes) != cudaSuccess ||
	    (ws_max > 0 && cudaMalloc(&d_work, ws_max) != cudaSuccess))
	{
		cleanup();
		setFailReason(fail_reason, "cudaMalloc failed in tomoGpuCorrect3D_RS");
		return false;
	}

	if ((ws_r2c > 0 && cufftSetWorkArea(plan_r2c, d_work) != CUFFT_SUCCESS) ||
	    (ws_c2r > 0 && cufftSetWorkArea(plan_c2r, d_work) != CUFFT_SUCCESS))
	{
		cleanup();
		setFailReason(fail_reason, "cufftSetWorkArea failed in tomoGpuCorrect3D_RS");
		return false;
	}

	// 1. Forward 3D R2C of data volume
	if (cudaMemcpy(d_real, h_data, real_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
	    cufftExecR2C(plan_r2c, d_real, d_dataFS) != CUFFT_SUCCESS)
	{
		cleanup();
		setFailReason(fail_reason, "H2D/R2C of data failed in tomoGpuCorrect3D_RS");
		return false;
	}

	// 2. Forward 3D R2C of PSF volume (reusing d_real)
	if (cudaMemcpy(d_real, h_psf, real_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
	    cufftExecR2C(plan_r2c, d_real, d_psfFS) != CUFFT_SUCCESS)
	{
		cleanup();
		setFailReason(fail_reason, "H2D/R2C of PSF failed in tomoGpuCorrect3D_RS");
		return false;
	}

	// 3. Wiener division in Fourier space with exact FFT::Both forward normalization
	const double inv_sqrtN_fwd = 1.0 / sqrt(static_cast<double>(n_real));
	const int threads = 256;
	const int blocks_c = static_cast<int>(std::min<size_t>((n_cplx + threads - 1) / threads, 65535ULL));
	k_wienerDivide3D<<<blocks_c, threads>>>(d_dataFS, d_psfFS, n_cplx, inv_sqrtN_fwd, wiener_offset);
	if (cudaGetLastError() != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "k_wienerDivide3D launch failed");
		return false;
	}

	// Release d_psfFS early before inverse transform
	cudaFree(d_psfFS);
	d_psfFS = nullptr;

	// 4. Inverse 3D C2R and final 1/sqrt(N_out) normalization
	if (cufftExecC2R(plan_c2r, d_dataFS, d_real) != CUFFT_SUCCESS)
	{
		cleanup();
		setFailReason(fail_reason, "cufftExecC2R failed in tomoGpuCorrect3D_RS");
		return false;
	}

	const double inv_sqrtN_inv = 1.0 / sqrt(static_cast<double>(n_real_out));
	const int blocks_r = static_cast<int>(std::min<size_t>((n_real_out + threads - 1) / threads, 65535ULL));
	k_scaleReal1D<<<blocks_r, threads>>>(d_real, n_real_out, inv_sqrtN_inv);
	if (cudaGetLastError() != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "k_scaleReal1D launch failed in tomoGpuCorrect3D_RS");
		return false;
	}

	if (cudaMemcpy(h_out, d_real, real_out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "D2H copy of output failed in tomoGpuCorrect3D_RS");
		return false;
	}

	if (cudaDeviceSynchronize() != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "cudaDeviceSynchronize failed in tomoGpuCorrect3D_RS");
		return false;
	}

	cleanup();
	return true;
}

TomoReconGpuSession::TomoReconGpuSession()
	: dev_id_(-1),
	  min_free_gpu_bytes_(0),
	  stack_w_(0),
	  stack_h_(0),
	  stack_fc_(0),
	  d_stackAct_(nullptr),
	  d_psfStack_(nullptr)
{
}

TomoReconGpuSession::~TomoReconGpuSession()
{
	release();
}

void TomoReconGpuSession::release()
{
	if (d_stackAct_ != nullptr || d_psfStack_ != nullptr)
	{
		if (dev_id_ >= 0)
		{
			ScopedDeviceGuard dev_guard(dev_id_);
			if (d_psfStack_ != nullptr) { cudaFree(d_psfStack_); d_psfStack_ = nullptr; }
			if (d_stackAct_ != nullptr) { cudaFree(d_stackAct_); d_stackAct_ = nullptr; }
			cudaGetLastError();
		}
		else
		{
			if (d_psfStack_ != nullptr) { cudaFree(d_psfStack_); d_psfStack_ = nullptr; }
			if (d_stackAct_ != nullptr) { cudaFree(d_stackAct_); d_stackAct_ = nullptr; }
			cudaGetLastError();
		}
	}
	dev_id_ = -1;
	min_free_gpu_bytes_ = 0;
	stack_w_ = 0;
	stack_h_ = 0;
	stack_fc_ = 0;
}

bool TomoReconGpuSession::runZeroDcAndResample2DResident(
	const float* h_in,
	int w,
	int h,
	int fc,
	bool do_zero_dc,
	bool do_resample,
	bool fourier_crop,
	double factor,
	bool keep_size_even,
	int w_out,
	int h_out,
	bool reserve_psf_stack,
	int gpu_dev_id,
	size_t min_free_gpu_bytes,
	std::string* fail_reason)
{
	release();

	if (fc <= 0 || w <= 0 || h <= 0 || w_out <= 0 || h_out <= 0 || h_in == nullptr)
	{
		setFailReason(fail_reason, "invalid arguments to runZeroDcAndResample2DResident");
		return false;
	}

	ScopedDeviceGuard dev_guard(gpu_dev_id);
	if (!dev_guard.ok())
	{
		setFailReason(fail_reason, "cudaSetDevice failed in runZeroDcAndResample2DResident");
		return false;
	}

	const size_t usable = queryUsableVramBytes(min_free_gpu_bytes);
	const size_t stack_bytes =
		static_cast<size_t>(w_out) * static_cast<size_t>(h_out) * static_cast<size_t>(fc) * sizeof(float);
	const size_t resident_need = stack_bytes * (reserve_psf_stack ? 2ULL : 1ULL);

	if (usable == 0 || resident_need > static_cast<size_t>(usable * 0.65))
	{
		setFailReason(fail_reason, "downsampled stack exceeds 65% free VRAM budget for GPU-resident chaining");
		return false;
	}

	float* d_stack = nullptr;
	if (cudaMalloc(&d_stack, stack_bytes) != cudaSuccess)
	{
		cudaGetLastError();
		setFailReason(fail_reason, "cudaMalloc failed for resident d_stackAct");
		return false;
	}

	if (!runZeroDcAndResample2DCore(
			h_in, w, h, fc, do_zero_dc, do_resample, fourier_crop, factor, keep_size_even,
			d_stack, true, w_out, h_out, min_free_gpu_bytes, fail_reason))
	{
		cudaFree(d_stack);
		cudaGetLastError();
		return false;
	}

	dev_id_ = gpu_dev_id;
	min_free_gpu_bytes_ = min_free_gpu_bytes;
	stack_w_ = w_out;
	stack_h_ = h_out;
	stack_fc_ = fc;
	d_stackAct_ = d_stack;
	return true;
}

bool TomoReconGpuSession::copyStackFrameToHost(int f, float* h_frame) const
{
	if (d_stackAct_ == nullptr || h_frame == nullptr || f < 0 || f >= stack_fc_) return false;
	ScopedDeviceGuard dev_guard(dev_id_);
	if (!dev_guard.ok()) return false;
	const size_t plane = static_cast<size_t>(stack_w_) * static_cast<size_t>(stack_h_);
	const cudaError_t err = cudaMemcpy(
		h_frame, d_stackAct_ + static_cast<size_t>(f) * plane,
		plane * sizeof(float), cudaMemcpyDeviceToHost);
	if (err != cudaSuccess) { cudaGetLastError(); return false; }
	return true;
}

bool TomoReconGpuSession::copyPsfFrameToHost(int f, float* h_frame) const
{
	if (d_psfStack_ == nullptr || h_frame == nullptr || f < 0 || f >= stack_fc_) return false;
	ScopedDeviceGuard dev_guard(dev_id_);
	if (!dev_guard.ok()) return false;
	const size_t plane = static_cast<size_t>(stack_w_) * static_cast<size_t>(stack_h_);
	const cudaError_t err = cudaMemcpy(
		h_frame, d_psfStack_ + static_cast<size_t>(f) * plane,
		plane * sizeof(float), cudaMemcpyDeviceToHost);
	if (err != cudaSuccess) { cudaGetLastError(); return false; }
	return true;
}

bool TomoReconGpuSession::copyStackToHost(float* h_dst) const
{
	if (d_stackAct_ == nullptr || h_dst == nullptr) return false;
	ScopedDeviceGuard dev_guard(dev_id_);
	if (!dev_guard.ok()) return false;
	const size_t bytes =
		static_cast<size_t>(stack_w_) * static_cast<size_t>(stack_h_) * static_cast<size_t>(stack_fc_) * sizeof(float);
	const cudaError_t err = cudaMemcpy(h_dst, d_stackAct_, bytes, cudaMemcpyDeviceToHost);
	if (err != cudaSuccess) { cudaGetLastError(); return false; }
	return true;
}

bool TomoReconGpuSession::copyPsfStackToHost(float* h_dst) const
{
	if (d_psfStack_ == nullptr || h_dst == nullptr) return false;
	ScopedDeviceGuard dev_guard(dev_id_);
	if (!dev_guard.ok()) return false;
	const size_t bytes =
		static_cast<size_t>(stack_w_) * static_cast<size_t>(stack_h_) * static_cast<size_t>(stack_fc_) * sizeof(float);
	const cudaError_t err = cudaMemcpy(h_dst, d_psfStack_, bytes, cudaMemcpyDeviceToHost);
	if (err != cudaSuccess) { cudaGetLastError(); return false; }
	return true;
}

bool TomoReconGpuSession::runApplyCtfResident(
	bool do_psf,
	double pixelSizeAct,
	const TomoReconCtfParams* h_ctfs,
	std::string* fail_reason)
{
	if (d_stackAct_ == nullptr || stack_w_ < 2 || stack_h_ <= 0 || stack_fc_ <= 0 ||
	    h_ctfs == nullptr || pixelSizeAct <= 0.0)
	{
		setFailReason(fail_reason, "invalid state/arguments in runApplyCtfResident");
		return false;
	}

	ScopedDeviceGuard dev_guard(dev_id_);
	if (!dev_guard.ok())
	{
		setFailReason(fail_reason, "cudaSetDevice failed in runApplyCtfResident");
		return false;
	}

	const int w = stack_w_;
	const int h = stack_h_;
	const int fc = stack_fc_;
	const int wh = w / 2 + 1;
	const int nx_out = 2 * (wh - 1);
	const size_t frame_real_elems = static_cast<size_t>(w) * static_cast<size_t>(h);
	const size_t frame_out_elems = static_cast<size_t>(nx_out) * static_cast<size_t>(h);
	const size_t frame_cplx_elems = static_cast<size_t>(wh) * static_cast<size_t>(h);
	const size_t frame_real_bytes = frame_real_elems * sizeof(float);
	const size_t frame_cplx_bytes = frame_cplx_elems * sizeof(cufftComplex);
	const size_t stack_bytes = static_cast<size_t>(fc) * frame_real_bytes;
	const size_t ctfs_bytes = static_cast<size_t>(fc) * sizeof(TomoReconCtfParams);

	const size_t usable = queryUsableVramBytes(min_free_gpu_bytes_);
	const size_t fixed_need = ctfs_bytes + (do_psf ? stack_bytes : 0ULL);
	if (usable == 0 || fixed_need > static_cast<size_t>(usable * 0.65))
	{
		setFailReason(fail_reason, "insufficient VRAM for resident applyCtf / d_psfStack");
		return false;
	}

	const size_t rem_usable = usable - fixed_need;
	const size_t budget_50 = rem_usable / 2ULL;
	const size_t budget_75 = static_cast<size_t>(rem_usable * 0.75);
	const size_t per_frame_bytes = frame_real_bytes + (do_psf ? 2ULL : 1ULL) * frame_cplx_bytes;

	int batch_size = static_cast<int>(std::min<size_t>(
		static_cast<size_t>(fc),
		std::max<size_t>(1ULL, budget_50 / std::max<size_t>(1ULL, per_frame_bytes))));

	cufftHandle plan_r2c = 0;
	cufftHandle plan_c2r = 0;
	bool has_r2c = false;
	bool has_c2r = false;
	size_t ws_r2c = 0;
	size_t ws_c2r = 0;

	float* d_psf_new = nullptr;
	float* d_real = nullptr;
	cufftComplex* d_frameFS = nullptr;
	cufftComplex* d_psfFS = nullptr;
	TomoReconCtfParams* d_ctfs = nullptr;
	void* d_work = nullptr;

	auto cleanup_temp = [&](bool free_psf_new)
	{
		if (has_r2c) { cufftDestroy(plan_r2c); has_r2c = false; }
		if (has_c2r) { cufftDestroy(plan_c2r); has_c2r = false; }
		if (d_work)    { cudaFree(d_work);    d_work = nullptr; }
		if (d_ctfs)    { cudaFree(d_ctfs);    d_ctfs = nullptr; }
		if (d_psfFS)   { cudaFree(d_psfFS);   d_psfFS = nullptr; }
		if (d_frameFS) { cudaFree(d_frameFS); d_frameFS = nullptr; }
		if (d_real)    { cudaFree(d_real);    d_real = nullptr; }
		if (free_psf_new && d_psf_new) { cudaFree(d_psf_new); d_psf_new = nullptr; }
		cudaGetLastError();
	};

	bool plan_ok = false;
	while (batch_size >= 1)
	{
		long long int n_r2c[2] = { static_cast<long long int>(h), static_cast<long long int>(w) };
		long long int n_c2r[2] = { static_cast<long long int>(h), static_cast<long long int>(nx_out) };
		long long int r_embed[2] = { static_cast<long long int>(h), static_cast<long long int>(w) };
		long long int c_embed[2] = { static_cast<long long int>(h), static_cast<long long int>(wh) };
		const long long int rdist = static_cast<long long int>(frame_real_elems);
		const long long int cdist = static_cast<long long int>(frame_cplx_elems);

		ws_r2c = 0;
		ws_c2r = 0;
		bool ok = true;
		if (cufftCreate(&plan_r2c) != CUFFT_SUCCESS) ok = false;
		else has_r2c = true;
		if (ok && cufftSetAutoAllocation(plan_r2c, 0) != CUFFT_SUCCESS) ok = false;
		if (ok && cufftMakePlanMany64(plan_r2c, 2, n_r2c,
				r_embed, 1, rdist, c_embed, 1, cdist,
				CUFFT_R2C, batch_size, &ws_r2c) != CUFFT_SUCCESS) ok = false;

		if (ok)
		{
			if (cufftCreate(&plan_c2r) != CUFFT_SUCCESS) ok = false;
			else has_c2r = true;
		}
		if (ok && cufftSetAutoAllocation(plan_c2r, 0) != CUFFT_SUCCESS) ok = false;
		if (ok && cufftMakePlanMany64(plan_c2r, 2, n_c2r,
				c_embed, 1, cdist, r_embed, 1, rdist,
				CUFFT_C2R, batch_size, &ws_c2r) != CUFFT_SUCCESS) ok = false;

		if (ok)
		{
			const size_t ws_max = std::max(ws_r2c, ws_c2r);
			const size_t needed = static_cast<size_t>(batch_size) * per_frame_bytes + ws_max;
			const size_t lim = (batch_size > 1) ? budget_50 : budget_75;
			if (needed <= lim)
			{
				plan_ok = true;
				break;
			}
		}

		if (has_r2c) { cufftDestroy(plan_r2c); has_r2c = false; }
		if (has_c2r) { cufftDestroy(plan_c2r); has_c2r = false; }
		cudaGetLastError();

		if (batch_size == 1) break;
		batch_size = std::max(1, batch_size / 2);
	}

	if (!plan_ok)
	{
		cleanup_temp(true);
		setFailReason(fail_reason, "2D cuFFT plan or VRAM budget exceeded in runApplyCtfResident");
		return false;
	}

	const size_t ws_max = std::max(ws_r2c, ws_c2r);
	if ((do_psf && cudaMalloc(&d_psf_new, stack_bytes) != cudaSuccess) ||
	    cudaMalloc(&d_real, static_cast<size_t>(batch_size) * frame_real_bytes) != cudaSuccess ||
	    cudaMalloc(&d_frameFS, static_cast<size_t>(batch_size) * frame_cplx_bytes) != cudaSuccess ||
	    (do_psf && cudaMalloc(&d_psfFS, static_cast<size_t>(batch_size) * frame_cplx_bytes) != cudaSuccess) ||
	    cudaMalloc(&d_ctfs, ctfs_bytes) != cudaSuccess ||
	    (ws_max > 0 && cudaMalloc(&d_work, ws_max) != cudaSuccess))
	{
		cleanup_temp(true);
		setFailReason(fail_reason, "cudaMalloc failed in runApplyCtfResident");
		return false;
	}

	if ((ws_r2c > 0 && cufftSetWorkArea(plan_r2c, d_work) != CUFFT_SUCCESS) ||
	    (ws_c2r > 0 && cufftSetWorkArea(plan_c2r, d_work) != CUFFT_SUCCESS) ||
	    cudaMemcpy(d_ctfs, h_ctfs, ctfs_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
	{
		cleanup_temp(true);
		setFailReason(fail_reason, "plan work area or CTF H2D failed in runApplyCtfResident");
		return false;
	}

	const double inv_box_x = 1.0 / (pixelSizeAct * static_cast<double>(w));
	const double inv_box_y = 1.0 / (pixelSizeAct * static_cast<double>(h));
	const double inv_sqrtN_in = 1.0 / sqrt(static_cast<double>(frame_real_elems));
	const double inv_sqrtN_out = 1.0 / sqrt(static_cast<double>(frame_out_elems));
	const int threads = 256;

	for (int f0 = 0; f0 < fc; f0 += batch_size)
	{
		const int cur_batch = std::min(batch_size, fc - f0);
		const size_t real_elems = static_cast<size_t>(cur_batch) * frame_real_elems;
		const size_t cplx_elems = static_cast<size_t>(cur_batch) * frame_cplx_elems;
		const size_t stack_off = static_cast<size_t>(f0) * frame_real_elems;

		if (cudaMemcpy(d_real, d_stackAct_ + stack_off,
				real_elems * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess)
		{
			cleanup_temp(true);
			REPORT_ERROR("runApplyCtfResident fatal error: D2D read of d_stackAct failed");
		}

		if (cufftExecR2C(plan_r2c, d_real, d_frameFS) != CUFFT_SUCCESS)
		{
			cleanup_temp(true);
			REPORT_ERROR("runApplyCtfResident fatal error: cufftExecR2C failed");
		}

		const int blocks_c = static_cast<int>(std::min<size_t>((cplx_elems + threads - 1) / threads, 65535ULL));
		k_applyCtf2DBatch<<<blocks_c, threads>>>(
			d_frameFS, d_psfFS, d_ctfs, f0, cur_batch,
			wh, h, inv_box_x, inv_box_y, inv_sqrtN_in);
		if (cudaGetLastError() != cudaSuccess)
		{
			cleanup_temp(true);
			REPORT_ERROR("runApplyCtfResident fatal error: k_applyCtf2DBatch launch failed");
		}

		if (nx_out < w)
		{
			if (cudaMemset(d_real, 0, real_elems * sizeof(float)) != cudaSuccess)
			{
				cleanup_temp(true);
				REPORT_ERROR("runApplyCtfResident fatal error: cudaMemset (frame) failed");
			}
		}

		if (cufftExecC2R(plan_c2r, d_frameFS, d_real) != CUFFT_SUCCESS)
		{
			cleanup_temp(true);
			REPORT_ERROR("runApplyCtfResident fatal error: cufftExecC2R (frame) failed");
		}

		const int blocks_r = static_cast<int>(std::min<size_t>((real_elems + threads - 1) / threads, 65535ULL));
		k_scaleReal1D<<<blocks_r, threads>>>(d_real, real_elems, inv_sqrtN_out);
		if (cudaGetLastError() != cudaSuccess ||
		    cudaMemcpy(d_stackAct_ + stack_off, d_real,
				real_elems * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess)
		{
			cleanup_temp(true);
			REPORT_ERROR("runApplyCtfResident fatal error: frame scale or D2D write failed");
		}

		if (do_psf)
		{
			if (nx_out < w)
			{
				if (cudaMemset(d_real, 0, real_elems * sizeof(float)) != cudaSuccess)
				{
					cleanup_temp(true);
					REPORT_ERROR("runApplyCtfResident fatal error: cudaMemset (psf) failed");
				}
			}

			if (cufftExecC2R(plan_c2r, d_psfFS, d_real) != CUFFT_SUCCESS)
			{
				cleanup_temp(true);
				REPORT_ERROR("runApplyCtfResident fatal error: cufftExecC2R (psf) failed");
			}

			k_scaleReal1D<<<blocks_r, threads>>>(d_real, real_elems, inv_sqrtN_out);
			if (cudaGetLastError() != cudaSuccess ||
			    cudaMemcpy(d_psf_new + stack_off, d_real,
					real_elems * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess)
			{
				cleanup_temp(true);
				REPORT_ERROR("runApplyCtfResident fatal error: psf scale or D2D write failed");
			}
		}
	}

	if (cudaDeviceSynchronize() != cudaSuccess)
	{
		cleanup_temp(true);
		REPORT_ERROR("runApplyCtfResident fatal error: cudaDeviceSynchronize failed");
	}

	cleanup_temp(false);
	if (d_psfStack_ != nullptr)
	{
		cudaFree(d_psfStack_);
		d_psfStack_ = nullptr;
	}
	d_psfStack_ = d_psf_new;
	return true;
}

bool TomoReconGpuSession::runBackprojectAndOptionalWienerResident(
	const TomoReconProj2x4* h_proj,
	float* h_out,
	std::vector<float>* h_psf_fallback_vec,
	int nx,
	int ny,
	int nz,
	double origin_x,
	double origin_y,
	double origin_z,
	double spacing,
	double taperFalloff,
	double taperDist,
	bool do_wiener,
	bool apply_ctf_psf,
	double wiener_offset,
	bool* out_wiener_done,
	std::vector<float>* h_out_pre_wiener_debug,
	std::vector<float>* h_psf_debug,
	std::string* fail_reason)
{
	if (out_wiener_done != nullptr) *out_wiener_done = false;
	if (nx <= 0 || ny <= 0 || nz <= 0 || stack_fc_ <= 0) return true;
	if (d_stackAct_ == nullptr || h_proj == nullptr || h_out == nullptr)
	{
		setFailReason(fail_reason, "invalid state/arguments in runBackprojectAndOptionalWienerResident");
		return false;
	}
	if (do_wiener && apply_ctf_psf && d_psfStack_ == nullptr)
	{
		setFailReason(fail_reason, "missing resident d_psfStack for applyCtf Wiener path");
		return false;
	}

	ScopedDeviceGuard dev_guard(dev_id_);
	if (!dev_guard.ok())
	{
		setFailReason(fail_reason, "cudaSetDevice failed in runBackprojectAndOptionalWienerResident");
		return false;
	}

	const int fc = stack_fc_;
	const size_t stack_bytes =
		static_cast<size_t>(stack_w_) * static_cast<size_t>(stack_h_) * static_cast<size_t>(fc) * sizeof(float);
	const size_t proj_bytes = static_cast<size_t>(fc) * sizeof(TomoReconProj2x4);
	const size_t n_real = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
	const size_t vol_bytes = n_real * sizeof(float);

	TomoReconProj2x4* d_proj = nullptr;
	if (cudaMalloc(&d_proj, proj_bytes) != cudaSuccess ||
	    cudaMemcpy(d_proj, h_proj, proj_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
	{
		if (d_proj) cudaFree(d_proj);
		cudaGetLastError();
		setFailReason(fail_reason, "d_proj allocation/upload failed in resident backproject");
		return false;
	}

	auto buildPsfProj = [&]() -> std::vector<TomoReconPsfProj>
	{
		const double cx = static_cast<double>(nx / 2);
		const double cy = static_cast<double>(ny / 2);
		const double cz = static_cast<double>(nz / 2);
		std::vector<TomoReconPsfProj> out_p(static_cast<size_t>(fc));
		for (int f = 0; f < fc; f++)
		{
			const TomoReconProj2x4& P = h_proj[f];
			TomoReconPsfProj& Q = out_p[static_cast<size_t>(f)];
			Q.r00 = P.r00; Q.r01 = P.r01; Q.r02 = P.r02; Q.r03 = P.r03;
			Q.r10 = P.r10; Q.r11 = P.r11; Q.r12 = P.r12; Q.r13 = P.r13;
			Q.ox = P.r00 * cx + P.r01 * cy + P.r02 * cz + P.r03;
			Q.oy = P.r10 * cx + P.r11 * cy + P.r12 * cz + P.r13;
		}
		return out_p;
	};

	const size_t usable_now = queryUsableVramBytes(min_free_gpu_bytes_);

	// Case A: No 3D Wiener deconvolution needed
	if (!do_wiener)
	{
		bool full_vol_ok = false;
		if (usable_now > 0 && vol_bytes <= static_cast<size_t>(usable_now * 0.65))
		{
			float* d_out = nullptr;
			if (cudaMalloc(&d_out, vol_bytes) == cudaSuccess)
			{
				if (launchBackprojectIntoDevice(
						d_stackAct_, stack_w_, stack_h_, fc, d_proj, d_out,
						nx, ny, nz, origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist) &&
				    cudaMemcpy(h_out, d_out, vol_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
				    cudaDeviceSynchronize() == cudaSuccess)
				{
					full_vol_ok = true;
				}
				cudaFree(d_out);
				cudaGetLastError();
			}
			else
			{
				cudaGetLastError();
			}
		}

		if (!full_vol_ok)
		{
			if (!runZSlabBackprojectFromDevice(
					d_stackAct_, stack_w_, stack_h_, fc, d_proj, h_out,
					nx, ny, nz, origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist,
					min_free_gpu_bytes_, fail_reason))
			{
				cudaFree(d_proj);
				cudaGetLastError();
				return false;
			}
		}

		cudaFree(d_proj);
		cudaFree(d_stackAct_);
		d_stackAct_ = nullptr;
		if (d_psfStack_ != nullptr)
		{
			cudaFree(d_psfStack_);
			d_psfStack_ = nullptr;
		}
		cudaGetLastError();
		return true;
	}

	// Case B: Backproject data + PSF + 3D Wiener deconvolution
	// Check if fully GPU-resident 3D Wiener fits in <= 65% live free VRAM (reusing d_out for d_psf and C2R output,
	// and freeing d_stackAct_ before allocating d_dataFS/d_psfFS/d_work).
	const int wh = nx / 2 + 1;
	const int nx_out = 2 * (wh - 1);
	const size_t n_real_out = static_cast<size_t>(nx_out) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
	const size_t n_cplx = static_cast<size_t>(wh) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
	const size_t real_out_bytes = n_real_out * sizeof(float);
	const size_t cplx_bytes = n_cplx * sizeof(cufftComplex);

	bool data_bp_on_host = false;
	bool try_resident_wiener =
		(nx >= 2 && usable_now > 0 &&
		 vol_bytes <= static_cast<size_t>(usable_now * 0.65) &&
		 (vol_bytes + 2ULL * cplx_bytes) <= static_cast<size_t>((usable_now + stack_bytes) * 0.65));

	if (try_resident_wiener)
	{
		cufftHandle plan_r2c = 0;
		cufftHandle plan_c2r = 0;
		bool has_r2c = false;
		bool has_c2r = false;
		size_t ws_r2c = 0;
		size_t ws_c2r = 0;

		float* d_out = nullptr;
		cufftComplex* d_dataFS = nullptr;
		cufftComplex* d_psfFS = nullptr;
		void* d_work = nullptr;
		TomoReconPsfProj* d_psf_proj = nullptr;

		auto cleanup_3d = [&]()
		{
			if (has_r2c) { cufftDestroy(plan_r2c); has_r2c = false; }
			if (has_c2r) { cufftDestroy(plan_c2r); has_c2r = false; }
			if (d_psf_proj) { cudaFree(d_psf_proj); d_psf_proj = nullptr; }
			if (d_work)     { cudaFree(d_work);     d_work = nullptr; }
			if (d_psfFS)    { cudaFree(d_psfFS);    d_psfFS = nullptr; }
			if (d_dataFS)   { cudaFree(d_dataFS);   d_dataFS = nullptr; }
			if (d_out)      { cudaFree(d_out);      d_out = nullptr; }
			cudaGetLastError();
		};

		long long int n_fwd[3];
		long long int n_inv[3];
		long long int r_embed_fwd[3];
		long long int r_embed_inv[3];
		long long int c_embed[3];
		int rank = 0;
		if (nz > 1)
		{
			n_fwd[rank] = nz; n_inv[rank] = nz;
			r_embed_fwd[rank] = nz; r_embed_inv[rank] = nz;
			c_embed[rank] = nz;
			rank++;
		}
		if (ny > 1 || nz > 1)
		{
			n_fwd[rank] = ny; n_inv[rank] = ny;
			r_embed_fwd[rank] = ny; r_embed_inv[rank] = ny;
			c_embed[rank] = ny;
			rank++;
		}
		n_fwd[rank] = nx;     r_embed_fwd[rank] = nx;
		n_inv[rank] = nx_out; r_embed_inv[rank] = nx_out;
		c_embed[rank] = wh;
		rank++;

		const long long int rdist_fwd = static_cast<long long int>(n_real);
		const long long int rdist_inv = static_cast<long long int>(n_real_out);
		const long long int cdist = static_cast<long long int>(n_cplx);

		bool plans_ok = true;
		if (cufftCreate(&plan_r2c) != CUFFT_SUCCESS) plans_ok = false;
		else has_r2c = true;
		if (plans_ok && (cufftSetAutoAllocation(plan_r2c, 0) != CUFFT_SUCCESS ||
			cufftMakePlanMany64(plan_r2c, rank, n_fwd,
				r_embed_fwd, 1, rdist_fwd, c_embed, 1, cdist,
				CUFFT_R2C, 1, &ws_r2c) != CUFFT_SUCCESS)) plans_ok = false;

		if (plans_ok)
		{
			if (cufftCreate(&plan_c2r) != CUFFT_SUCCESS) plans_ok = false;
			else has_c2r = true;
		}
		if (plans_ok && (cufftSetAutoAllocation(plan_c2r, 0) != CUFFT_SUCCESS ||
			cufftMakePlanMany64(plan_c2r, rank, n_inv,
				c_embed, 1, cdist, r_embed_inv, 1, rdist_inv,
				CUFFT_C2R, 1, &ws_c2r) != CUFFT_SUCCESS)) plans_ok = false;

		const size_t ws_max = std::max(ws_r2c, ws_c2r);
		const size_t peak_3d = vol_bytes + 2ULL * cplx_bytes + ws_max;
		if (plans_ok && peak_3d <= static_cast<size_t>((usable_now + stack_bytes) * 0.65))
		{
			if (cudaMalloc(&d_out, vol_bytes) == cudaSuccess)
			{
				// Step 3: Backproject d_stackAct_ -> d_out (GPU-resident)
				if (!launchBackprojectIntoDevice(
						d_stackAct_, stack_w_, stack_h_, fc, d_proj, d_out,
						nx, ny, nz, origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist))
				{
					cleanup_3d();
					cudaFree(d_proj);
					setFailReason(fail_reason, "resident backproject(data) kernel launch failed");
					return false;
				}

				if (h_out_pre_wiener_debug != nullptr)
				{
					h_out_pre_wiener_debug->resize(n_real);
					if (cudaMemcpy(h_out_pre_wiener_debug->data(), d_out, vol_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
					{
						cleanup_3d();
						cudaFree(d_proj);
						setFailReason(fail_reason, "D2H copy of pre-Wiener debug volume failed");
						return false;
					}
				}

				// Allocate 3D FFT buffers & workspace BEFORE freeing d_stackAct_ so tight-VRAM
				// allocation failure leaves d_stackAct_ intact for safe fallback.
				bool alloc_3d_ok =
					(cudaMalloc(&d_dataFS, cplx_bytes) == cudaSuccess) &&
					(cudaMalloc(&d_psfFS, cplx_bytes) == cudaSuccess) &&
					(ws_max == 0 || cudaMalloc(&d_work, ws_max) == cudaSuccess) &&
					(ws_r2c == 0 || cufftSetWorkArea(plan_r2c, d_work) == CUFFT_SUCCESS) &&
					(ws_c2r == 0 || cufftSetWorkArea(plan_c2r, d_work) == CUFFT_SUCCESS);

				if (alloc_3d_ok)
				{
					// Safe to release d_stackAct_ now that 3D Wiener resources are allocated.
					cudaFree(d_stackAct_);
					d_stackAct_ = nullptr;
					// Forward 3D R2C of data volume
					if (cufftExecR2C(plan_r2c, d_out, d_dataFS) != CUFFT_SUCCESS)
					{
						cleanup_3d();
						cudaFree(d_proj);
						REPORT_ERROR("runBackprojectAndOptionalWienerResident fatal error: 3D R2C(data) failed");
					}

					// Step 4: Backproject PSF directly into reused d_out!
					if (apply_ctf_psf)
					{
						if (!launchBackprojectIntoDevice(
								d_psfStack_, stack_w_, stack_h_, fc, d_proj, d_out,
								nx, ny, nz, origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist))
						{
							cleanup_3d();
							cudaFree(d_proj);
							REPORT_ERROR("runBackprojectAndOptionalWienerResident fatal error: resident backproject(psf) failed");
						}
						cudaFree(d_psfStack_);
						d_psfStack_ = nullptr;
					}
					else
					{
						const std::vector<TomoReconPsfProj> h_psf_proj = buildPsfProj();
						const size_t psf_proj_bytes = static_cast<size_t>(fc) * sizeof(TomoReconPsfProj);
						if (cudaMalloc(&d_psf_proj, psf_proj_bytes) != cudaSuccess ||
						    cudaMemcpy(d_psf_proj, h_psf_proj.data(), psf_proj_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
						    !launchBackprojectPsfIntoDevice(d_psf_proj, fc, d_out, nx, ny, nz, spacing))
						{
							cleanup_3d();
							cudaFree(d_proj);
							REPORT_ERROR("runBackprojectAndOptionalWienerResident fatal error: resident backprojectPsf failed");
						}
						cudaFree(d_psf_proj);
						d_psf_proj = nullptr;
					}

					if (h_psf_debug != nullptr)
					{
						h_psf_debug->resize(n_real);
						if (cudaMemcpy(h_psf_debug->data(), d_out, vol_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
						{
							cleanup_3d();
							cudaFree(d_proj);
							REPORT_ERROR("runBackprojectAndOptionalWienerResident fatal error: D2H copy of PSF debug volume failed");
						}
					}

					// Step 5: Forward 3D R2C of PSF -> Wiener divide -> Inverse 3D C2R -> D2H h_out
					if (cufftExecR2C(plan_r2c, d_out, d_psfFS) != CUFFT_SUCCESS)
					{
						cleanup_3d();
						cudaFree(d_proj);
						REPORT_ERROR("runBackprojectAndOptionalWienerResident fatal error: 3D R2C(psf) failed");
					}

					const double inv_sqrtN_fwd = 1.0 / sqrt(static_cast<double>(n_real));
					const int threads = 256;
					const int blocks_c = static_cast<int>(std::min<size_t>((n_cplx + threads - 1) / threads, 65535ULL));
					k_wienerDivide3D<<<blocks_c, threads>>>(d_dataFS, d_psfFS, n_cplx, inv_sqrtN_fwd, wiener_offset);
					if (cudaGetLastError() != cudaSuccess)
					{
						cleanup_3d();
						cudaFree(d_proj);
						REPORT_ERROR("runBackprojectAndOptionalWienerResident fatal error: k_wienerDivide3D launch failed");
					}

					// Release d_psfFS early before inverse C2R
					cudaFree(d_psfFS);
					d_psfFS = nullptr;

					if (cufftExecC2R(plan_c2r, d_dataFS, d_out) != CUFFT_SUCCESS)
					{
						cleanup_3d();
						cudaFree(d_proj);
						REPORT_ERROR("runBackprojectAndOptionalWienerResident fatal error: 3D C2R failed");
					}

					const double inv_sqrtN_inv = 1.0 / sqrt(static_cast<double>(n_real_out));
					const int blocks_r = static_cast<int>(std::min<size_t>((n_real_out + threads - 1) / threads, 65535ULL));
					k_scaleReal1D<<<blocks_r, threads>>>(d_out, n_real_out, inv_sqrtN_inv);
					if (cudaGetLastError() != cudaSuccess ||
					    cudaMemcpy(h_out, d_out, real_out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
					    cudaDeviceSynchronize() != cudaSuccess)
					{
						cleanup_3d();
						cudaFree(d_proj);
						REPORT_ERROR("runBackprojectAndOptionalWienerResident fatal error: scale/D2H/sync failed");
					}

					cleanup_3d();
					cudaFree(d_proj);
					if (out_wiener_done != nullptr) *out_wiener_done = true;
					return true;
				}
				else
				{
					// 3D FFT allocation failed (e.g. VRAM fragmentation): save already-computed d_out to h_out
					// and fall through cleanly to Z-slab PSF + host-staged Wiener fallback.
					cudaGetLastError();
					if (cudaMemcpy(h_out, d_out, vol_bytes, cudaMemcpyDeviceToHost) == cudaSuccess)
					{
						data_bp_on_host = true;
					}
				}
			}
		}
		cleanup_3d();
	}

	// Partial resident fallback (3D Wiener did not fit in 65% VRAM):
	// Still avoid H2D of d_stackAct_ / d_psfStack_ by backprojecting directly from device stacks in Z-slabs!
	if (!data_bp_on_host)
	{
		if (d_stackAct_ == nullptr)
		{
			cudaFree(d_proj);
			setFailReason(fail_reason, "d_stackAct unavailable during resident Z-slab fallback");
			return false;
		}
		if (!runZSlabBackprojectFromDevice(
				d_stackAct_, stack_w_, stack_h_, fc, d_proj, h_out,
				nx, ny, nz, origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist,
				min_free_gpu_bytes_, fail_reason))
		{
			cudaFree(d_proj);
			return false;
		}
	}

	if (h_psf_fallback_vec != nullptr)
	{
		h_psf_fallback_vec->resize(n_real);
		if (apply_ctf_psf)
		{
			if (!runZSlabBackprojectFromDevice(
					d_psfStack_, stack_w_, stack_h_, fc, d_proj, h_psf_fallback_vec->data(),
					nx, ny, nz, origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist,
					min_free_gpu_bytes_, fail_reason))
			{
				cudaFree(d_proj);
				return false;
			}
			cudaFree(d_psfStack_);
			d_psfStack_ = nullptr;
		}
		else
		{
			const std::vector<TomoReconPsfProj> h_psf_proj = buildPsfProj();
			const size_t psf_proj_bytes = static_cast<size_t>(fc) * sizeof(TomoReconPsfProj);
			TomoReconPsfProj* d_psf_proj = nullptr;
			if (cudaMalloc(&d_psf_proj, psf_proj_bytes) != cudaSuccess ||
			    cudaMemcpy(d_psf_proj, h_psf_proj.data(), psf_proj_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
			    !runZSlabBackprojectPsfToHost(
					d_psf_proj, fc, h_psf_fallback_vec->data(), nx, ny, nz, spacing,
					min_free_gpu_bytes_, fail_reason))
			{
				if (d_psf_proj) cudaFree(d_psf_proj);
				cudaFree(d_proj);
				cudaGetLastError();
				return false;
			}
			cudaFree(d_psf_proj);
		}
	}

	if (d_stackAct_ != nullptr)
	{
		cudaFree(d_stackAct_);
		d_stackAct_ = nullptr;
	}

	cudaFree(d_proj);
	cudaGetLastError();
	if (out_wiener_done != nullptr) *out_wiener_done = false;
	return true;
}

} // namespace relion_tomo

#endif // _CUDA_ENABLED
