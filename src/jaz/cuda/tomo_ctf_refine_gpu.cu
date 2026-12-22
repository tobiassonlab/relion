#include "tomo_ctf_refine_gpu.h"

#ifdef _CUDA_ENABLED

#include <cuda_runtime.h>
#include <cufft.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <sstream>
#include <vector>

#include <src/ctf.h>
#include <src/error.h>
#include <src/jaz/cuda/tomo_gpu_common.h>
#include <src/jaz/gravis/t2Vector.h>
#include <src/jaz/gravis/t3Vector.h>
#include <src/jaz/gravis/t4Matrix.h>
#include <src/jaz/optics/aberrations_cache.h>
#include <src/jaz/tomography/particle_set.h>
#include <src/jaz/tomography/tomogram.h>

static_assert(sizeof(fComplex) == sizeof(cuComplex), "fComplex must match cuComplex layout");

namespace relion_tomo
{

namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kCacheSelfCheckTol = 1e-11;

inline const char* cacheTierName(CtfRefineCacheTier tier)
{
	switch (tier)
	{
		case CtfRefineCacheTier::TierA: return "Tier A (zobs+prd)";
		case CtfRefineCacheTier::TierB: return "Tier B (zobs)";
		case CtfRefineCacheTier::TierC: return "Tier C (streaming)";
		default: return "None";
	}
}

inline bool checkCudaPreflight(cudaError_t err, const char* what, bool verbose)
{
	if (err == cudaSuccess) return true;
	cudaGetLastError();
	if (verbose)
	{
		std::cerr << "WARNING: relion_tomo_refine_ctf GPU pre-flight: " << what
		          << " failed (" << cudaGetErrorString(err) << "); falling back to CPU." << std::endl;
	}
	return false;
}

inline void checkCudaFatal(cudaError_t err, const char* what)
{
	if (err != cudaSuccess)
	{
		cudaGetLastError();
		REPORT_ERROR_STR("relion_tomo_refine_ctf GPU runtime error during " << what
				<< ": " << cudaGetErrorString(err));
	}
}

inline void checkCufftFatal(cufftResult res, const char* what)
{
	if (res != CUFFT_SUCCESS)
	{
		REPORT_ERROR_STR("relion_tomo_refine_ctf GPU runtime error during " << what
				<< ": cuFFT status " << static_cast<int>(res));
	}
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

template <typename T>
__device__ __forceinline__ T ldgVal(const T* ptr)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
	return __ldg(ptr);
#else
	return *ptr;
#endif
}

__device__ __forceinline__ double atomicAddDouble(double* addr, double val)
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

// Split geometry metadata (consumed before CTF evaluation; invariant across stages)
struct SliceGeomMeta
{
	int frame;
	int origin_x;
	int origin_y;
	int hs; // Strictly 0 or 1 (Gold-Standard OwnHalf)

	double posInNew_x;
	double posInNew_y;

	// Upper-left 3x2 of (proj * particleToTomo)^T (pi.z == 0.0)
	double p00, p01;
	double p10, p11;
	double p20, p21;
};

// Compact pre-packed CTF-only metadata (loaded via __ldg AFTER forward projection;
// refreshed between stages from updated tomogram.centralCTFs[f])
struct GpuCtfOnlyMeta
{
	int frame;
	int og;
	int hasMag;
	int pad;

	double K1_Axx;
	double K1_2Axy;
	double K1_Ayy;
	double K2;
	double gamma_const; // -K5 - K3
	double K4;
	double dose;
	double scale;
	double m00, m01, m10, m11;
};

using SliceCtfMeta = GpuCtfOnlyMeta;

// Host-side canonical visible slice descriptor (built ONCE per tomogram in (og, frame) order)
struct CanonicalSliceHost
{
	SliceGeomMeta geom;
	int og;
	gravis::d3Vector partPos;
};

inline void fillCtfOnlyMeta(
		const Tomogram& tomogram,
		int frame,
		int og,
		const gravis::d3Vector& partPos,
		GpuCtfOnlyMeta& out)
{
	const CTF ctf = tomogram.getCtf(frame, partPos);

	bool hasMag = false;
	RFLOAT m00 = 1.0, m01 = 0.0, m10 = 0.0, m11 = 1.0;
	ctf.getMagMatrixCoeffs(hasMag, m00, m01, m10, m11);

	const double K1 = static_cast<double>(ctf.getK1());
	out.frame = frame;
	out.og = og;
	out.hasMag = hasMag ? 1 : 0;
	out.pad = 0;

	out.K1_Axx = K1 * static_cast<double>(ctf.getAxx());
	out.K1_2Axy = 2.0 * K1 * static_cast<double>(ctf.getAxy());
	out.K1_Ayy = K1 * static_cast<double>(ctf.getAyy());
	out.K2 = static_cast<double>(ctf.getK2());
	out.gamma_const = -static_cast<double>(ctf.getK5()) - static_cast<double>(ctf.getK3());
	out.K4 = static_cast<double>(ctf.getK4());
	out.dose = static_cast<double>(ctf.dose);
	out.scale = static_cast<double>(ctf.scale);
	out.m00 = static_cast<double>(m00);
	out.m01 = static_cast<double>(m01);
	out.m10 = static_cast<double>(m10);
	out.m11 = static_cast<double>(m11);
}

// -----------------------------------------------------------------------------
// Precomputed FP64 circular crop mask LUT (computed once per run in init())
// -----------------------------------------------------------------------------

__global__ void initCropMaskLutKernel(
		int s,
		double* __restrict__ d_crop_mask,
		unsigned char* __restrict__ d_crop_outside)
{
	const int x_out = blockIdx.x * blockDim.x + threadIdx.x;
	const int y_out = blockIdx.y * blockDim.y + threadIdx.y;
	if (x_out >= s || y_out >= s) return;

	const int half_s = s / 2;
	const int x_in = (x_out + half_s) % s;
	const int y_in = (y_out + half_s) % s;

	const double mx = static_cast<double>(half_s);
	const double my = static_cast<double>(half_s);
	const double crop_rad = mx;
	const double falloff = 5.0; // EDGE_FALLOFF

	const double dx = static_cast<double>(x_in) - mx;
	const double dy = static_cast<double>(y_in) - my;
	const double r = sqrt(dx * dx + dy * dy);

	double c;
	if (r < crop_rad - falloff) c = 1.0;
	else if (r < crop_rad) c = 0.5 - 0.5 * cos(kPi * (crop_rad - r) / falloff);
	else c = 0.0;

	const size_t idx = static_cast<size_t>(y_out) * static_cast<size_t>(s) + static_cast<size_t>(x_out);
	d_crop_mask[idx] = c;
	d_crop_outside[idx] = (r > crop_rad) ? static_cast<unsigned char>(1) : static_cast<unsigned char>(0);
}

// -----------------------------------------------------------------------------
// Kernel 1: Exact extractSquares + cropCircle (5px cosine taper + outside mean
// subtraction via FP64 LUT) + center-shift ((x + s/2) % s) for FFT::Both
// Upgraded with 2D (32x8) thread block for coalesced warp loads/stores.
// -----------------------------------------------------------------------------

__global__ __launch_bounds__(256, 3)
void extractCropCenterKernel(
		const float* __restrict__ d_tomo_stack,
		int w0, int h0,
		int s,
		const SliceGeomMeta* __restrict__ d_geom,
		const double* __restrict__ d_crop_mask,
		const unsigned char* __restrict__ d_crop_outside,
		float* __restrict__ d_rs_batch)
{
	const int k = blockIdx.x;
	const int tx = threadIdx.x; // 0..31
	const int ty = threadIdx.y; // 0..7
	const int tid = ty * 32 + tx;

	const int frame = ldgVal(&d_geom[k].frame);
	const int origin_x = ldgVal(&d_geom[k].origin_x);
	const int origin_y = ldgVal(&d_geom[k].origin_y);
	const int half_s = s / 2;

	const size_t frame_off = static_cast<size_t>(frame) * static_cast<size_t>(w0) * static_cast<size_t>(h0);
	const size_t out_off = static_cast<size_t>(k) * static_cast<size_t>(s) * static_cast<size_t>(s);

	double local_sum = 0.0;
	int local_cnt = 0;

	for (int y_out = ty; y_out < s; y_out += 8)
	{
		const int y_in = (y_out + half_s) % s;
		int sy = y_in + origin_y;
		if (sy < 0) sy = 0;
		else if (sy >= h0) sy = h0 - 1;
		const size_t src_row = frame_off + static_cast<size_t>(sy) * static_cast<size_t>(w0);
		const size_t dst_row = static_cast<size_t>(y_out) * static_cast<size_t>(s);

		for (int x_out = tx; x_out < s; x_out += 32)
		{
			const int x_in = (x_out + half_s) % s;
			int sx = x_in + origin_x;
			if (sx < 0) sx = 0;
			else if (sx >= w0) sx = w0 - 1;

			const float val = d_tomo_stack[src_row + static_cast<size_t>(sx)];
			const size_t pix = dst_row + static_cast<size_t>(x_out);
			d_rs_batch[out_off + pix] = val;

			if (ldgVal(&d_crop_outside[pix]) != 0)
			{
				local_sum += static_cast<double>(val);
				local_cnt += 1;
			}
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

	for (int y_out = ty; y_out < s; y_out += 8)
	{
		const size_t dst_row = static_cast<size_t>(y_out) * static_cast<size_t>(s);
		for (int x_out = tx; x_out < s; x_out += 32)
		{
			const size_t pix = dst_row + static_cast<size_t>(x_out);
			const double c = ldgVal(&d_crop_mask[pix]);
			const double val = static_cast<double>(d_rs_batch[out_off + pix]);
			d_rs_batch[out_off + pix] = static_cast<float>(c * (val - meanOutside));
		}
	}
}

__global__ __launch_bounds__(256, 3)
void cropCircleInplaceCenteredKernel(
		int s,
		const double* __restrict__ d_crop_mask,
		const unsigned char* __restrict__ d_crop_outside,
		float* __restrict__ d_rs_batch)
{
	const int k = blockIdx.x;
	const int tx = threadIdx.x; // 0..31
	const int ty = threadIdx.y; // 0..7
	const int tid = ty * 32 + tx;

	const size_t out_off = static_cast<size_t>(k) * static_cast<size_t>(s) * static_cast<size_t>(s);

	double local_sum = 0.0;
	int local_cnt = 0;

	for (int y_out = ty; y_out < s; y_out += 8)
	{
		const size_t dst_row = static_cast<size_t>(y_out) * static_cast<size_t>(s);
		for (int x_out = tx; x_out < s; x_out += 32)
		{
			const size_t pix = dst_row + static_cast<size_t>(x_out);
			if (ldgVal(&d_crop_outside[pix]) != 0)
			{
				local_sum += static_cast<double>(d_rs_batch[out_off + pix]);
				local_cnt += 1;
			}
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

	for (int y_out = ty; y_out < s; y_out += 8)
	{
		const size_t dst_row = static_cast<size_t>(y_out) * static_cast<size_t>(s);
		for (int x_out = tx; x_out < s; x_out += 32)
		{
			const size_t pix = dst_row + static_cast<size_t>(x_out);
			const double c = ldgVal(&d_crop_mask[pix]);
			const double val = static_cast<double>(d_rs_batch[out_off + pix]);
			d_rs_batch[out_off + pix] = static_cast<float>(c * (val - meanOutside));
		}
	}
}

// -----------------------------------------------------------------------------
// Device math helpers matching CPU bit-accurately
// -----------------------------------------------------------------------------

// Exact FFT::Both (1/s) normalization + FP64 NewStackHelper::shiftStack (centered = true)
__device__ __forceinline__ cuComplex applyFftNormAndShift(
		cuComplex raw_val,
		int x, int y,
		int s, int sh,
		double posInNew_x, double posInNew_y)
{
	const float fft_scale = static_cast<float>(s);
	const float vx = raw_val.x / fft_scale;
	const float vy = raw_val.y / fft_scale;

	const int w_shift = (sh - 1) * 2;
	const double tx = posInNew_x - static_cast<double>(w_shift / 2);
	const double ty = posInNew_y - static_cast<double>(s / 2);
	const double mx = 2.0 * kPi * tx / static_cast<double>(w_shift);
	const double my = 2.0 * kPi * ty / static_cast<double>(s);
	const double yy_s = (y < s / 2) ? static_cast<double>(y) : static_cast<double>(y - s);
	const double phi = mx * static_cast<double>(x) + my * yy_s;

	double sp, cp;
	sincos(phi, &sp, &cp);
	const float zr = static_cast<float>(cp);
	const float zi = static_cast<float>(sp);

	return make_cuComplex(zr * vx - zi * vy, zr * vy + zi * vx);
}

// Exact Interpolation::linearXYZ_FftwHalf_complex (including x <= 0 Hermitian conjugate
// and exact index clamping / wrapping order). Evaluates z0 slab then z1 slab to halve
// peak live registers without changing FP64 arithmetic order.
__device__ __forceinline__ cuComplex sampleRefHalfFftwTrilinear(
		const cuComplex* __restrict__ ref_vol,
		int sh, int s,
		double xSgn, double ySgn, double zSgn)
{
	double xd, yd, zd;
	bool conj;

	if (xSgn > 0.0)
	{
		xd = xSgn;
		yd = ySgn;
		zd = zSgn;
		conj = false;
	}
	else
	{
		xd = -xSgn;
		yd = -ySgn;
		zd = -zSgn;
		conj = true;
	}

	if (yd < 0.0) yd += static_cast<double>(s);
	if (zd < 0.0) zd += static_cast<double>(s);

	int x0 = static_cast<int>(xd);
	int y0 = static_cast<int>(yd);
	int z0 = static_cast<int>(zd);

	const double xf = xd - static_cast<double>(x0);
	const double yf = yd - static_cast<double>(y0);
	const double zf = zd - static_cast<double>(z0);

	if (x0 < 0) x0 = 0;
	else if (x0 >= sh) x0 = sh - 1;

	int x1 = x0 + 1;
	if (x1 >= sh) x1 = (sh >= 2) ? (sh - 2) : 0;

	if (y0 < 0) y0 = 0;
	else if (y0 >= s) y0 = s - 1;
	const int y1 = (y0 + 1) % s;

	if (z0 < 0) z0 = 0;
	else if (z0 >= s) z0 = s - 1;
	const int z1 = (z0 + 1) % s;

	const size_t plane = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t off_z0 = static_cast<size_t>(z0) * plane;
	const size_t off_z1 = static_cast<size_t>(z1) * plane;
	const size_t row_y0 = static_cast<size_t>(y0) * static_cast<size_t>(sh);
	const size_t row_y1 = static_cast<size_t>(y1) * static_cast<size_t>(sh);

	const double ox = 1.0 - xf;
	const double oy = 1.0 - yf;
	const double oz = 1.0 - zf;

	double vxy0_r, vxy0_i;
	{
		const cuComplex c000 = ref_vol[off_z0 + row_y0 + static_cast<size_t>(x0)];
		const cuComplex c100 = ref_vol[off_z0 + row_y0 + static_cast<size_t>(x1)];
		const double vx00_r = ox * static_cast<double>(c000.x) + xf * static_cast<double>(c100.x);
		const double vx00_i = ox * static_cast<double>(c000.y) + xf * static_cast<double>(c100.y);

		const cuComplex c010 = ref_vol[off_z0 + row_y1 + static_cast<size_t>(x0)];
		const cuComplex c110 = ref_vol[off_z0 + row_y1 + static_cast<size_t>(x1)];
		const double vx10_r = ox * static_cast<double>(c010.x) + xf * static_cast<double>(c110.x);
		const double vx10_i = ox * static_cast<double>(c010.y) + xf * static_cast<double>(c110.y);

		vxy0_r = oy * vx00_r + yf * vx10_r;
		vxy0_i = oy * vx00_i + yf * vx10_i;
	}

	double vxy1_r, vxy1_i;
	{
		const cuComplex c001 = ref_vol[off_z1 + row_y0 + static_cast<size_t>(x0)];
		const cuComplex c101 = ref_vol[off_z1 + row_y0 + static_cast<size_t>(x1)];
		const double vx01_r = ox * static_cast<double>(c001.x) + xf * static_cast<double>(c101.x);
		const double vx01_i = ox * static_cast<double>(c001.y) + xf * static_cast<double>(c101.y);

		const cuComplex c011 = ref_vol[off_z1 + row_y1 + static_cast<size_t>(x0)];
		const cuComplex c111 = ref_vol[off_z1 + row_y1 + static_cast<size_t>(x1)];
		const double vx11_r = ox * static_cast<double>(c011.x) + xf * static_cast<double>(c111.x);
		const double vx11_i = ox * static_cast<double>(c011.y) + xf * static_cast<double>(c111.y);

		vxy1_r = oy * vx01_r + yf * vx11_r;
		vxy1_i = oy * vx01_i + yf * vx11_i;
	}

	const float re = static_cast<float>(oz * vxy0_r + zf * vxy1_r);
	const float im = static_cast<float>(oz * vxy0_i + zf * vxy1_i);

	return make_cuComplex(re, conj ? -im : im);
}

// Exact CTF::getLowOrderGamma using pre-packed GpuCtfOnlyMeta loaded via __ldg
__device__ __forceinline__ double computeLowOrderGammaLdg(
		const GpuCtfOnlyMeta* __restrict__ c,
		double x_ang, double y_ang)
{
	double xx = x_ang;
	double yy = y_ang;
	if (ldgVal(&c->hasMag) != 0)
	{
		const double xd = ldgVal(&c->m00) * xx + ldgVal(&c->m01) * yy;
		const double yd = ldgVal(&c->m10) * xx + ldgVal(&c->m11) * yy;
		xx = xd;
		yy = yd;
	}
	const double u2 = xx * xx + yy * yy;
	const double u4 = u2 * u2;
	return (ldgVal(&c->K1_Axx) * xx * xx
	      + ldgVal(&c->K1_2Axy) * xx * yy
	      + ldgVal(&c->K1_Ayy) * yy * yy)
	     + ldgVal(&c->K2) * u4 + ldgVal(&c->gamma_const);
}

// Exact CTF::draw with CtfUnscaled (scale = 1.0, do_damping = true) via __ldg
__device__ __forceinline__ float computeCtfUnscaledLdg(
		const GpuCtfOnlyMeta* __restrict__ c,
		double x_ang, double y_ang,
		double gamma_off)
{
	double xx = x_ang;
	double yy = y_ang;
	if (ldgVal(&c->hasMag) != 0)
	{
		const double xd = ldgVal(&c->m00) * xx + ldgVal(&c->m01) * yy;
		const double yd = ldgVal(&c->m10) * xx + ldgVal(&c->m11) * yy;
		xx = xd;
		yy = yd;
	}
	const double u2 = xx * xx + yy * yy;
	const double u4 = u2 * u2;
	const double gamma = (ldgVal(&c->K1_Axx) * xx * xx
	                    + ldgVal(&c->K1_2Axy) * xx * yy
	                    + ldgVal(&c->K1_Ayy) * yy * yy)
	                   + ldgVal(&c->K2) * u4 + ldgVal(&c->gamma_const) + gamma_off;
	double retval = -sin(gamma);
	const double dose = ldgVal(&c->dose);
	if (dose >= 0.0)
	{
		if (u2 > 0.0)
		{
			const double d0 = 0.245 * pow(u2, -0.8325) + 2.81;
			retval *= exp(-0.5 * dose / d0);
		}
	}
	else
	{
		const double K4 = ldgVal(&c->K4);
		if (K4 != 0.0)
		{
			retval *= exp(K4 * u2);
		}
	}
	if (fabs(retval) < 1e-8)
	{
		retval = ((retval >= 0.0) ? 1.0 : -1.0) * 1e-8;
	}
	return static_cast<float>(retval);
}

// -----------------------------------------------------------------------------
// Cache Precomputation Kernel (Tier A: d_zobs_cache + d_prd_cache; Tier B: d_zobs_cache)
// - d_zobs_cache: 1/s-normalized, FP64-phase-shifted observed Fourier slices
//   (DC intact, NO phaseShift so updateScale uses it directly).
// - d_prd_cache (Tier A): unmodulated, dose-weighted, strictly OwnHalf d_ref[g->hs]
//   3D trilinear forward projection (DC intact, NO xRanges zeroing).
// -----------------------------------------------------------------------------

template <bool CachePrd>
__global__ __launch_bounds__(256, 3)
void populateSliceCacheKernel(
		const cuComplex* __restrict__ d_fs_raw_batch,
		const cuComplex* __restrict__ d_ref0,
		const cuComplex* __restrict__ d_ref1,
		const SliceGeomMeta* __restrict__ d_geom_batch,
		const float* __restrict__ d_doseWeights,
		int s, int sh,
		int batch_offset,
		int batch_n,
		cuComplex* __restrict__ d_zobs_cache,
		cuComplex* __restrict__ d_prd_cache)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= sh || y >= s) return;

	const int local_k = blockIdx.z;
	if (local_k >= batch_n) return;

	const int canon_idx = batch_offset + local_k;
	const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t xy_off = static_cast<size_t>(y) * static_cast<size_t>(sh) + static_cast<size_t>(x);
	const size_t cache_idx = static_cast<size_t>(canon_idx) * plane_sz + xy_off;

	const SliceGeomMeta* g = &d_geom_batch[local_k];

	const cuComplex raw = d_fs_raw_batch[static_cast<size_t>(local_k) * plane_sz + xy_off];
	d_zobs_cache[cache_idx] = applyFftNormAndShift(
			raw, x, y, s, sh, ldgVal(&g->posInNew_x), ldgVal(&g->posInNew_y));

	if (CachePrd)
	{
		const double xd_in = static_cast<double>(x);
		const double yd_in = (y < s / 2) ? static_cast<double>(y) : static_cast<double>(y - s);
		// Gold-standard OwnHalf isolation: strictly read ONLY d_ref[g->hs]
		const int hs = ldgVal(&g->hs);
		const cuComplex* ref_vol = (hs == 0) ? d_ref0 : d_ref1;
		const double pwx = ldgVal(&g->p00) * xd_in + ldgVal(&g->p01) * yd_in;
		const double pwy = ldgVal(&g->p10) * xd_in + ldgVal(&g->p11) * yd_in;
		const double pwz = ldgVal(&g->p20) * xd_in + ldgVal(&g->p21) * yd_in;
		cuComplex prd = sampleRefHalfFftwTrilinear(ref_vol, sh, s, pwx, pwy, pwz);

		const int f = ldgVal(&g->frame);
		const float dw = d_doseWeights[static_cast<size_t>(f) * plane_sz + xy_off];
		prd.x *= dw;
		prd.y *= dw;
		d_prd_cache[cache_idx] = prd;
	}
}

// -----------------------------------------------------------------------------
// Tier A Cached Accumulation Kernels (<= 64 regs/thread, __launch_bounds__(256, 3))
// Zero applyFftNormAndShift, zero sampleRefHalfFftwTrilinear, zero d_ref0/d_ref1.
// -----------------------------------------------------------------------------

__global__ __launch_bounds__(256, 3)
void accumDefocusCachedKernel(
		const cuComplex* __restrict__ d_zobs_cache,
		const cuComplex* __restrict__ d_prd_cache,
		const GpuCtfOnlyMeta* __restrict__ d_ctf,
		const int* __restrict__ d_order_by_frame,
		const float* __restrict__ d_freqWeights,
		const int* __restrict__ d_xRanges,
		const double* __restrict__ d_symmetrical,
		const cuComplex* __restrict__ d_phaseShift,
		int s, int sh, int fc,
		int total_n,
		double pix2ang,
		double* __restrict__ d_even_soa)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= sh || y >= s) return;
	// DC (0,0) is explicitly zeroed for both observation and prediction in refineDefocus
	if (x == 0 && y == 0) return;

	const int z_chunks = gridDim.z;
	const int cz = blockIdx.z;
	const int k_begin = (total_n * cz) / z_chunks;
	const int k_end = (total_n * (cz + 1)) / z_chunks;
	if (k_begin >= k_end) return;

	const double x_ang = pix2ang * static_cast<double>(x);
	const double y_ang = pix2ang * ((y < s / 2) ? static_cast<double>(y) : static_cast<double>(y - s));

	const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t total_even_plane = static_cast<size_t>(fc) * plane_sz;
	const size_t xy_off = static_cast<size_t>(y) * static_cast<size_t>(sh) + static_cast<size_t>(x);

	int cur_f = -1;
	int cur_xMax = 0;
	double cur_wg = 0.0;

	double rAxx = 0.0, rAxy = 0.0, rAyy = 0.0, rbx = 0.0, rby = 0.0;
	bool has_accum = false;

	for (int k = k_begin; k < k_end; k++)
	{
		const int idx = ldgVal(&d_order_by_frame[k]);
		const GpuCtfOnlyMeta* c = &d_ctf[idx];
		const int f = ldgVal(&c->frame);
		if (f != cur_f)
		{
			if (has_accum && cur_f >= 0)
			{
				const size_t out_idx = static_cast<size_t>(cur_f) * plane_sz + xy_off;
				atomicAddDouble(&d_even_soa[out_idx], rAxx);
				atomicAddDouble(&d_even_soa[total_even_plane + out_idx], rAxy);
				atomicAddDouble(&d_even_soa[2 * total_even_plane + out_idx], rAyy);
				atomicAddDouble(&d_even_soa[3 * total_even_plane + out_idx], rbx);
				atomicAddDouble(&d_even_soa[4 * total_even_plane + out_idx], rby);
				rAxx = rAxy = rAyy = rbx = rby = 0.0;
				has_accum = false;
			}
			cur_f = f;
			cur_xMax = d_xRanges[static_cast<size_t>(f) * static_cast<size_t>(s) + static_cast<size_t>(y)];
			if (x < cur_xMax)
			{
				cur_wg = static_cast<double>(d_freqWeights[static_cast<size_t>(f) * plane_sz + xy_off]);
			}
		}

		if (x >= cur_xMax) continue;

		const size_t cache_idx = static_cast<size_t>(idx) * plane_sz + xy_off;
		cuComplex zobs = d_zobs_cache[cache_idx];
		const cuComplex prd = d_prd_cache[cache_idx];

		const float prdScale = static_cast<float>(-1.0 * ldgVal(&c->scale));
		const cuComplex zprd = make_cuComplex(prdScale * prd.x, prdScale * prd.y);

		double gamma = computeLowOrderGammaLdg(c, x_ang, y_ang);
		if (d_symmetrical != nullptr || d_phaseShift != nullptr)
		{
			const int og = ldgVal(&c->og);
			const size_t og_pix = static_cast<size_t>(og) * plane_sz + xy_off;
			if (d_symmetrical != nullptr)
			{
				gamma += d_symmetrical[og_pix];
			}
			if (d_phaseShift != nullptr)
			{
				const cuComplex r = d_phaseShift[og_pix];
				const float zr = zobs.x * r.x + zobs.y * r.y;
				const float zi = zobs.y * r.x - zobs.x * r.y;
				zobs.x = zr;
				zobs.y = zi;
			}
		}

		double sg, cg;
		sincos(gamma, &sg, &cg);

		const double zobs_r = static_cast<double>(zobs.x);
		const double zobs_i = static_cast<double>(zobs.y);
		const double zprd_r = static_cast<double>(zprd.x);
		const double zprd_i = static_cast<double>(zprd.y);

		const double zz = zobs_r * zprd_r + zobs_i * zprd_i;
		const double nr = zprd_r * zprd_r + zprd_i * zprd_i;

		rAxx += cur_wg * nr * sg * sg;
		rAxy += cur_wg * nr * cg * sg;
		rAyy += cur_wg * nr * cg * cg;
		rbx  -= cur_wg * zz * sg;
		rby  -= cur_wg * zz * cg;
		has_accum = true;
	}

	if (has_accum && cur_f >= 0)
	{
		const size_t out_idx = static_cast<size_t>(cur_f) * plane_sz + xy_off;
		atomicAddDouble(&d_even_soa[out_idx], rAxx);
		atomicAddDouble(&d_even_soa[total_even_plane + out_idx], rAxy);
		atomicAddDouble(&d_even_soa[2 * total_even_plane + out_idx], rAyy);
		atomicAddDouble(&d_even_soa[3 * total_even_plane + out_idx], rbx);
		atomicAddDouble(&d_even_soa[4 * total_even_plane + out_idx], rby);
	}
}

__global__ __launch_bounds__(256, 3)
void accumScaleCachedKernel(
		const cuComplex* __restrict__ d_zobs_cache,
		const cuComplex* __restrict__ d_prd_cache,
		const GpuCtfOnlyMeta* __restrict__ d_ctf,
		const int* __restrict__ d_order_by_frame,
		const float* __restrict__ d_freqWeights,
		const double* __restrict__ d_symmetrical,
		int s, int sh,
		double pix2ang,
		double* __restrict__ d_sum_prdObs,
		double* __restrict__ d_sum_prdSqr)
{
	const int j = blockIdx.x;
	const int idx = (d_order_by_frame != nullptr) ? ldgVal(&d_order_by_frame[j]) : j;
	const int blk_y = blockIdx.y;
	const int n_blk_y = gridDim.y;
	const int tid = threadIdx.x;

	const GpuCtfOnlyMeta* c = &d_ctf[idx];
	const int frame = ldgVal(&c->frame);
	const int og = ldgVal(&c->og);

	const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t slice_off = static_cast<size_t>(idx) * plane_sz;
	const size_t frame_off = static_cast<size_t>(frame) * plane_sz;
	const size_t og_off = static_cast<size_t>(og) * plane_sz;
	const int n_pix = s * sh;
	const int stride = n_blk_y * blockDim.x;

	double local_obs = 0.0;
	double local_sqr = 0.0;

	for (int pix = blk_y * blockDim.x + tid; pix < n_pix; pix += stride)
	{
		const int y = pix / sh;
		const int x = pix - y * sh;

		const double xx = static_cast<double>(x);
		const double yy_s = (y < s / 2) ? static_cast<double>(y) : static_cast<double>(y - s);
		const double r = sqrt(xx * xx + yy_s * yy_s);
		if (static_cast<int>(r) >= sh) continue;

		// DC (0,0) is kept intact; NO xRanges zeroing; NO phaseShift
		const cuComplex zobs = d_zobs_cache[slice_off + static_cast<size_t>(pix)];
		const cuComplex prd_dw = d_prd_cache[slice_off + static_cast<size_t>(pix)];

		const double obs_r = -static_cast<double>(zobs.x);
		const double obs_i = -static_cast<double>(zobs.y);

		const double gamma_off = (d_symmetrical != nullptr) ? d_symmetrical[og_off + static_cast<size_t>(pix)] : 0.0;
		const float ctf_val = computeCtfUnscaledLdg(c, xx * pix2ang, yy_s * pix2ang, gamma_off);

		const float prd_r_f = prd_dw.x * ctf_val;
		const float prd_i_f = prd_dw.y * ctf_val;
		const double prd_r = static_cast<double>(prd_r_f);
		const double prd_i = static_cast<double>(prd_i_f);

		const double fw = static_cast<double>(d_freqWeights[frame_off + static_cast<size_t>(pix)]);
		local_obs += fw * (prd_r * obs_r + prd_i * obs_i);
		local_sqr += fw * (prd_r * prd_r + prd_i * prd_i);
	}

	__shared__ double s_obs[256];
	__shared__ double s_sqr[256];
	s_obs[tid] = local_obs;
	s_sqr[tid] = local_sqr;
	__syncthreads();

	for (int st = 128; st > 0; st >>= 1)
	{
		if (tid < st)
		{
			s_obs[tid] += s_obs[tid + st];
			s_sqr[tid] += s_sqr[tid + st];
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		atomicAddDouble(&d_sum_prdObs[frame], s_obs[0]);
		atomicAddDouble(&d_sum_prdSqr[frame], s_sqr[0]);
	}
}

__global__ __launch_bounds__(256, 3)
void accumAberrationsCachedKernel(
		const cuComplex* __restrict__ d_zobs_cache,
		const cuComplex* __restrict__ d_prd_cache,
		const GpuCtfOnlyMeta* __restrict__ d_ctf,
		const float* __restrict__ d_freqWeights,
		const int* __restrict__ d_xRanges,
		const double* __restrict__ d_symmetrical,
		const cuComplex* __restrict__ d_phaseShift,
		int s, int sh, int gc,
		int total_n,
		double pix2ang,
		double* __restrict__ d_aberr_soa)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= sh || y >= s) return;
	// DC (0,0) is explicitly zeroed in AberrationFit::considerParticle
	if (x == 0 && y == 0) return;

	const int z_chunks = gridDim.z;
	const int cz = blockIdx.z;
	const int k_begin = (total_n * cz) / z_chunks;
	const int k_end = (total_n * (cz + 1)) / z_chunks;
	if (k_begin >= k_end) return;

	const double x_ang = pix2ang * static_cast<double>(x);
	const double y_ang = pix2ang * ((y < s / 2) ? static_cast<double>(y) : static_cast<double>(y - s));

	const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t total_g_plane = static_cast<size_t>(gc) * plane_sz;
	const size_t xy_off = static_cast<size_t>(y) * static_cast<size_t>(sh) + static_cast<size_t>(x);

	int cur_og = -1;
	double cur_sym = 0.0;
	cuComplex cur_phase = make_cuComplex(1.0f, 0.0f);

	int cur_f = -1;
	int cur_xMax = 0;
	double cur_wg = 0.0;

	double rAxx = 0.0, rAxy = 0.0, rAyy = 0.0, rbx = 0.0, rby = 0.0;
	double roa = 0.0, robr = 0.0, robi = 0.0;
	bool has_accum = false;

	// Canonical order is already sorted by (og, frame)
	for (int idx = k_begin; idx < k_end; idx++)
	{
		const GpuCtfOnlyMeta* c = &d_ctf[idx];
		const int og = ldgVal(&c->og);
		const int f = ldgVal(&c->frame);

		if (og != cur_og)
		{
			if (has_accum && cur_og >= 0)
			{
				const size_t out_idx = static_cast<size_t>(cur_og) * plane_sz + xy_off;
				atomicAddDouble(&d_aberr_soa[out_idx], rAxx);
				atomicAddDouble(&d_aberr_soa[total_g_plane + out_idx], rAxy);
				atomicAddDouble(&d_aberr_soa[2 * total_g_plane + out_idx], rAyy);
				atomicAddDouble(&d_aberr_soa[3 * total_g_plane + out_idx], rbx);
				atomicAddDouble(&d_aberr_soa[4 * total_g_plane + out_idx], rby);
				atomicAddDouble(&d_aberr_soa[5 * total_g_plane + out_idx], roa);
				atomicAddDouble(&d_aberr_soa[6 * total_g_plane + out_idx], robr);
				atomicAddDouble(&d_aberr_soa[7 * total_g_plane + out_idx], robi);
				rAxx = rAxy = rAyy = rbx = rby = 0.0;
				roa = robr = robi = 0.0;
				has_accum = false;
			}
			cur_og = og;
			if (d_symmetrical != nullptr)
			{
				cur_sym = d_symmetrical[static_cast<size_t>(og) * plane_sz + xy_off];
			}
			if (d_phaseShift != nullptr)
			{
				cur_phase = d_phaseShift[static_cast<size_t>(og) * plane_sz + xy_off];
			}
		}

		if (f != cur_f)
		{
			cur_f = f;
			cur_xMax = d_xRanges[static_cast<size_t>(f) * static_cast<size_t>(s) + static_cast<size_t>(y)];
			if (x < cur_xMax)
			{
				cur_wg = static_cast<double>(d_freqWeights[static_cast<size_t>(f) * plane_sz + xy_off]);
			}
		}

		if (x >= cur_xMax) continue;

		const size_t cache_idx = static_cast<size_t>(idx) * plane_sz + xy_off;
		cuComplex zobs = d_zobs_cache[cache_idx];
		const cuComplex prd = d_prd_cache[cache_idx];

		const float prdScale = static_cast<float>(-1.0 * ldgVal(&c->scale));
		const cuComplex zprd = make_cuComplex(prdScale * prd.x, prdScale * prd.y);

		double gamma = computeLowOrderGammaLdg(c, x_ang, y_ang);
		if (d_symmetrical != nullptr)
		{
			gamma += cur_sym;
		}

		double sg, cg;
		sincos(gamma, &sg, &cg);
		const double c_odd = -sg;

		if (d_phaseShift != nullptr)
		{
			const float zr = zobs.x * cur_phase.x + zobs.y * cur_phase.y;
			const float zi = zobs.y * cur_phase.x - zobs.x * cur_phase.y;
			zobs.x = zr;
			zobs.y = zi;
		}

		const double zobs_r = static_cast<double>(zobs.x);
		const double zobs_i = static_cast<double>(zobs.y);
		const double zprd_r = static_cast<double>(zprd.x);
		const double zprd_i = static_cast<double>(zprd.y);

		const double zz = zobs_r * zprd_r + zobs_i * zprd_i;
		const double zq = zobs_i * zprd_r - zobs_r * zprd_i;
		const double nr = zprd_r * zprd_r + zprd_i * zprd_i;

		rAxx += cur_wg * nr * sg * sg;
		rAxy += cur_wg * nr * cg * sg;
		rAyy += cur_wg * nr * cg * cg;
		rbx  -= cur_wg * zz * sg;
		rby  -= cur_wg * zz * cg;

		roa  += cur_wg * c_odd * c_odd * nr;
		robr += cur_wg * c_odd * zz;
		robi += cur_wg * c_odd * zq;
		has_accum = true;
	}

	if (has_accum && cur_og >= 0)
	{
		const size_t out_idx = static_cast<size_t>(cur_og) * plane_sz + xy_off;
		atomicAddDouble(&d_aberr_soa[out_idx], rAxx);
		atomicAddDouble(&d_aberr_soa[total_g_plane + out_idx], rAxy);
		atomicAddDouble(&d_aberr_soa[2 * total_g_plane + out_idx], rAyy);
		atomicAddDouble(&d_aberr_soa[3 * total_g_plane + out_idx], rbx);
		atomicAddDouble(&d_aberr_soa[4 * total_g_plane + out_idx], rby);
		atomicAddDouble(&d_aberr_soa[5 * total_g_plane + out_idx], roa);
		atomicAddDouble(&d_aberr_soa[6 * total_g_plane + out_idx], robr);
		atomicAddDouble(&d_aberr_soa[7 * total_g_plane + out_idx], robi);
	}
}

// -----------------------------------------------------------------------------
// Tier B (ZobsCached=true) & Tier C (ZobsCached=false) Kernels
// Register-reduced: SliceGeomMeta consumed BEFORE CTF; SliceCtfMeta loaded via
// __ldg AFTER sampleRefHalfFftwTrilinear finishes; __launch_bounds__(256, 3).
// -----------------------------------------------------------------------------

template <bool ZobsCached>
__global__ __launch_bounds__(256, 3)
void accumDefocusKernel(
		const cuComplex* __restrict__ d_fs_in,
		const cuComplex* __restrict__ d_ref0,
		const cuComplex* __restrict__ d_ref1,
		const SliceGeomMeta* __restrict__ d_geom,
		const SliceCtfMeta* __restrict__ d_ctf,
		const int* __restrict__ d_order,
		const float* __restrict__ d_doseWeights,
		const float* __restrict__ d_freqWeights,
		const int* __restrict__ d_xRanges,
		const double* __restrict__ d_symmetrical,
		const cuComplex* __restrict__ d_phaseShift,
		int s, int sh, int fc,
		int count_n,
		double pix2ang,
		double* __restrict__ d_even_soa)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= sh || y >= s) return;
	// DC (0,0) is explicitly zeroed for both observation and prediction in refineDefocus
	if (x == 0 && y == 0) return;

	const int z_chunks = gridDim.z;
	const int cz = blockIdx.z;
	const int k_begin = (count_n * cz) / z_chunks;
	const int k_end = (count_n * (cz + 1)) / z_chunks;
	if (k_begin >= k_end) return;

	const double xd_in = static_cast<double>(x);
	const double yd_in = (y < s / 2) ? static_cast<double>(y) : static_cast<double>(y - s);

	const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t total_even_plane = static_cast<size_t>(fc) * plane_sz;
	const size_t xy_off = static_cast<size_t>(y) * static_cast<size_t>(sh) + static_cast<size_t>(x);

	int cur_f = -1;
	int cur_xMax = 0;
	float cur_dose = 0.0f;
	double cur_wg = 0.0;

	double rAxx = 0.0, rAxy = 0.0, rAyy = 0.0, rbx = 0.0, rby = 0.0;
	bool has_accum = false;

	for (int k = k_begin; k < k_end; k++)
	{
		const int idx = (d_order != nullptr) ? ldgVal(&d_order[k]) : k;
		const int f = ldgVal(&d_geom[idx].frame);
		if (f != cur_f)
		{
			if (has_accum && cur_f >= 0)
			{
				const size_t out_idx = static_cast<size_t>(cur_f) * plane_sz + xy_off;
				atomicAddDouble(&d_even_soa[out_idx], rAxx);
				atomicAddDouble(&d_even_soa[total_even_plane + out_idx], rAxy);
				atomicAddDouble(&d_even_soa[2 * total_even_plane + out_idx], rAyy);
				atomicAddDouble(&d_even_soa[3 * total_even_plane + out_idx], rbx);
				atomicAddDouble(&d_even_soa[4 * total_even_plane + out_idx], rby);
				rAxx = rAxy = rAyy = rbx = rby = 0.0;
				has_accum = false;
			}
			cur_f = f;
			cur_xMax = d_xRanges[static_cast<size_t>(f) * static_cast<size_t>(s) + static_cast<size_t>(y)];
			if (x < cur_xMax)
			{
				const size_t pix_off = static_cast<size_t>(f) * plane_sz + xy_off;
				cur_dose = d_doseWeights[pix_off];
				cur_wg = static_cast<double>(d_freqWeights[pix_off]);
			}
		}

		if (x >= cur_xMax) continue;

		// Phase 1: Geometry + forward projection (SliceGeomMeta consumed before CTF)
		cuComplex zobs;
		cuComplex prd;
		{
			const SliceGeomMeta* g = &d_geom[idx];
			const size_t slice_pix = static_cast<size_t>(idx) * plane_sz + xy_off;
			if (ZobsCached)
			{
				zobs = d_fs_in[slice_pix];
			}
			else
			{
				const cuComplex raw = d_fs_in[slice_pix];
				zobs = applyFftNormAndShift(raw, x, y, s, sh, ldgVal(&g->posInNew_x), ldgVal(&g->posInNew_y));
			}

			// Gold-standard OwnHalf isolation: strictly read ONLY d_ref[g->hs]
			const int hs = ldgVal(&g->hs);
			const cuComplex* ref_vol = (hs == 0) ? d_ref0 : d_ref1;
			const double pwx = ldgVal(&g->p00) * xd_in + ldgVal(&g->p01) * yd_in;
			const double pwy = ldgVal(&g->p10) * xd_in + ldgVal(&g->p11) * yd_in;
			const double pwz = ldgVal(&g->p20) * xd_in + ldgVal(&g->p21) * yd_in;
			prd = sampleRefHalfFftwTrilinear(ref_vol, sh, s, pwx, pwy, pwz);
			prd.x *= cur_dose;
			prd.y *= cur_dose;
		}

		// Phase 2: Load SliceCtfMeta via __ldg AFTER sampleRefHalfFftwTrilinear finishes
		const SliceCtfMeta* c = &d_ctf[idx];
		const float prdScale = static_cast<float>(-1.0 * ldgVal(&c->scale));
		const cuComplex zprd = make_cuComplex(prdScale * prd.x, prdScale * prd.y);

		double gamma = computeLowOrderGammaLdg(c, pix2ang * xd_in, pix2ang * yd_in);
		if (d_symmetrical != nullptr || d_phaseShift != nullptr)
		{
			const int og = ldgVal(&c->og);
			const size_t og_pix = static_cast<size_t>(og) * plane_sz + xy_off;
			if (d_symmetrical != nullptr)
			{
				gamma += d_symmetrical[og_pix];
			}
			if (d_phaseShift != nullptr)
			{
				const cuComplex r = d_phaseShift[og_pix];
				const float zr = zobs.x * r.x + zobs.y * r.y;
				const float zi = zobs.y * r.x - zobs.x * r.y;
				zobs.x = zr;
				zobs.y = zi;
			}
		}

		double sg, cg;
		sincos(gamma, &sg, &cg);

		const double zobs_r = static_cast<double>(zobs.x);
		const double zobs_i = static_cast<double>(zobs.y);
		const double zprd_r = static_cast<double>(zprd.x);
		const double zprd_i = static_cast<double>(zprd.y);

		const double zz = zobs_r * zprd_r + zobs_i * zprd_i;
		const double nr = zprd_r * zprd_r + zprd_i * zprd_i;

		rAxx += cur_wg * nr * sg * sg;
		rAxy += cur_wg * nr * cg * sg;
		rAyy += cur_wg * nr * cg * cg;
		rbx  -= cur_wg * zz * sg;
		rby  -= cur_wg * zz * cg;
		has_accum = true;
	}

	if (has_accum && cur_f >= 0)
	{
		const size_t out_idx = static_cast<size_t>(cur_f) * plane_sz + xy_off;
		atomicAddDouble(&d_even_soa[out_idx], rAxx);
		atomicAddDouble(&d_even_soa[total_even_plane + out_idx], rAxy);
		atomicAddDouble(&d_even_soa[2 * total_even_plane + out_idx], rAyy);
		atomicAddDouble(&d_even_soa[3 * total_even_plane + out_idx], rbx);
		atomicAddDouble(&d_even_soa[4 * total_even_plane + out_idx], rby);
	}
}

template <bool ZobsCached>
__global__ __launch_bounds__(256, 3)
void accumScaleKernel(
		const cuComplex* __restrict__ d_fs_in,
		const cuComplex* __restrict__ d_ref0,
		const cuComplex* __restrict__ d_ref1,
		const SliceGeomMeta* __restrict__ d_geom,
		const SliceCtfMeta* __restrict__ d_ctf,
		const int* __restrict__ d_order,
		const float* __restrict__ d_doseWeights,
		const float* __restrict__ d_freqWeights,
		const double* __restrict__ d_symmetrical,
		int s, int sh,
		double pix2ang,
		double* __restrict__ d_sum_prdObs,
		double* __restrict__ d_sum_prdSqr)
{
	const int j = blockIdx.x;
	const int idx = (d_order != nullptr) ? ldgVal(&d_order[j]) : j;
	const int blk_y = blockIdx.y;
	const int n_blk_y = gridDim.y;
	const int tid = threadIdx.x;

	const SliceGeomMeta* g = &d_geom[idx];
	const SliceCtfMeta* c = &d_ctf[idx];
	const int frame = ldgVal(&g->frame);
	const int hs = ldgVal(&g->hs);
	const cuComplex* ref_vol = (hs == 0) ? d_ref0 : d_ref1;

	const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t slice_off = static_cast<size_t>(idx) * plane_sz;
	const size_t frame_off = static_cast<size_t>(frame) * plane_sz;
	const int n_pix = s * sh;
	const int stride = n_blk_y * blockDim.x;

	double local_obs = 0.0;
	double local_sqr = 0.0;

	for (int pix = blk_y * blockDim.x + tid; pix < n_pix; pix += stride)
	{
		const int y = pix / sh;
		const int x = pix - y * sh;

		const double xx = static_cast<double>(x);
		const double yy_s = (y < s / 2) ? static_cast<double>(y) : static_cast<double>(y - s);
		const double r = sqrt(xx * xx + yy_s * yy_s);
		if (static_cast<int>(r) >= sh) continue;

		// Phase 1: Geometry + forward projection + dose weight (matches d_prd_cache order)
		cuComplex zobs;
		cuComplex prd_dw;
		{
			if (ZobsCached)
			{
				zobs = d_fs_in[slice_off + static_cast<size_t>(pix)];
			}
			else
			{
				const cuComplex raw = d_fs_in[slice_off + static_cast<size_t>(pix)];
				zobs = applyFftNormAndShift(raw, x, y, s, sh, ldgVal(&g->posInNew_x), ldgVal(&g->posInNew_y));
			}

			const double pwx = ldgVal(&g->p00) * xx + ldgVal(&g->p01) * yy_s;
			const double pwy = ldgVal(&g->p10) * xx + ldgVal(&g->p11) * yy_s;
			const double pwz = ldgVal(&g->p20) * xx + ldgVal(&g->p21) * yy_s;
			prd_dw = sampleRefHalfFftwTrilinear(ref_vol, sh, s, pwx, pwy, pwz);

			const float dw = d_doseWeights[frame_off + static_cast<size_t>(pix)];
			prd_dw.x *= dw;
			prd_dw.y *= dw;
		}

		// Phase 2: Load SliceCtfMeta via __ldg AFTER sampleRefHalfFftwTrilinear finishes
		const double obs_r = -static_cast<double>(zobs.x);
		const double obs_i = -static_cast<double>(zobs.y);

		double gamma_off = 0.0;
		if (d_symmetrical != nullptr)
		{
			const int og = ldgVal(&c->og);
			gamma_off = d_symmetrical[static_cast<size_t>(og) * plane_sz + static_cast<size_t>(pix)];
		}
		const float ctf_val = computeCtfUnscaledLdg(c, xx * pix2ang, yy_s * pix2ang, gamma_off);

		const float prd_r_f = prd_dw.x * ctf_val;
		const float prd_i_f = prd_dw.y * ctf_val;
		const double prd_r = static_cast<double>(prd_r_f);
		const double prd_i = static_cast<double>(prd_i_f);

		const double fw = static_cast<double>(d_freqWeights[frame_off + static_cast<size_t>(pix)]);
		local_obs += fw * (prd_r * obs_r + prd_i * obs_i);
		local_sqr += fw * (prd_r * prd_r + prd_i * prd_i);
	}

	__shared__ double s_obs[256];
	__shared__ double s_sqr[256];
	s_obs[tid] = local_obs;
	s_sqr[tid] = local_sqr;
	__syncthreads();

	for (int st = 128; st > 0; st >>= 1)
	{
		if (tid < st)
		{
			s_obs[tid] += s_obs[tid + st];
			s_sqr[tid] += s_sqr[tid + st];
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		atomicAddDouble(&d_sum_prdObs[frame], s_obs[0]);
		atomicAddDouble(&d_sum_prdSqr[frame], s_sqr[0]);
	}
}

template <bool ZobsCached>
__global__ __launch_bounds__(256, 3)
void accumAberrationsKernel(
		const cuComplex* __restrict__ d_fs_in,
		const cuComplex* __restrict__ d_ref0,
		const cuComplex* __restrict__ d_ref1,
		const SliceGeomMeta* __restrict__ d_geom,
		const SliceCtfMeta* __restrict__ d_ctf,
		const float* __restrict__ d_doseWeights,
		const float* __restrict__ d_freqWeights,
		const int* __restrict__ d_xRanges,
		const double* __restrict__ d_symmetrical,
		const cuComplex* __restrict__ d_phaseShift,
		int s, int sh, int gc,
		int count_n,
		double pix2ang,
		double* __restrict__ d_aberr_soa)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= sh || y >= s) return;
	// DC (0,0) is explicitly zeroed in AberrationFit::considerParticle
	if (x == 0 && y == 0) return;

	const int z_chunks = gridDim.z;
	const int cz = blockIdx.z;
	const int k_begin = (count_n * cz) / z_chunks;
	const int k_end = (count_n * (cz + 1)) / z_chunks;
	if (k_begin >= k_end) return;

	const double xd_in = static_cast<double>(x);
	const double yd_in = (y < s / 2) ? static_cast<double>(y) : static_cast<double>(y - s);

	const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t total_g_plane = static_cast<size_t>(gc) * plane_sz;
	const size_t xy_off = static_cast<size_t>(y) * static_cast<size_t>(sh) + static_cast<size_t>(x);

	int cur_og = -1;
	double cur_sym = 0.0;
	cuComplex cur_phase = make_cuComplex(1.0f, 0.0f);

	int cur_f = -1;
	int cur_xMax = 0;
	float cur_dose = 0.0f;
	double cur_wg = 0.0;

	double rAxx = 0.0, rAxy = 0.0, rAyy = 0.0, rbx = 0.0, rby = 0.0;
	double roa = 0.0, robr = 0.0, robi = 0.0;
	bool has_accum = false;

	for (int idx = k_begin; idx < k_end; idx++)
	{
		const int og = ldgVal(&d_ctf[idx].og);
		const int f = ldgVal(&d_geom[idx].frame);

		if (og != cur_og)
		{
			if (has_accum && cur_og >= 0)
			{
				const size_t out_idx = static_cast<size_t>(cur_og) * plane_sz + xy_off;
				atomicAddDouble(&d_aberr_soa[out_idx], rAxx);
				atomicAddDouble(&d_aberr_soa[total_g_plane + out_idx], rAxy);
				atomicAddDouble(&d_aberr_soa[2 * total_g_plane + out_idx], rAyy);
				atomicAddDouble(&d_aberr_soa[3 * total_g_plane + out_idx], rbx);
				atomicAddDouble(&d_aberr_soa[4 * total_g_plane + out_idx], rby);
				atomicAddDouble(&d_aberr_soa[5 * total_g_plane + out_idx], roa);
				atomicAddDouble(&d_aberr_soa[6 * total_g_plane + out_idx], robr);
				atomicAddDouble(&d_aberr_soa[7 * total_g_plane + out_idx], robi);
				rAxx = rAxy = rAyy = rbx = rby = 0.0;
				roa = robr = robi = 0.0;
				has_accum = false;
			}
			cur_og = og;
			if (d_symmetrical != nullptr)
			{
				cur_sym = d_symmetrical[static_cast<size_t>(og) * plane_sz + xy_off];
			}
			if (d_phaseShift != nullptr)
			{
				cur_phase = d_phaseShift[static_cast<size_t>(og) * plane_sz + xy_off];
			}
		}

		if (f != cur_f)
		{
			cur_f = f;
			cur_xMax = d_xRanges[static_cast<size_t>(f) * static_cast<size_t>(s) + static_cast<size_t>(y)];
			if (x < cur_xMax)
			{
				const size_t pix_off = static_cast<size_t>(f) * plane_sz + xy_off;
				cur_dose = d_doseWeights[pix_off];
				cur_wg = static_cast<double>(d_freqWeights[pix_off]);
			}
		}

		if (x >= cur_xMax) continue;

		// Phase 1: Geometry + forward projection (SliceGeomMeta consumed before CTF)
		cuComplex zobs;
		cuComplex prd;
		{
			const SliceGeomMeta* g = &d_geom[idx];
			const size_t slice_pix = static_cast<size_t>(idx) * plane_sz + xy_off;
			if (ZobsCached)
			{
				zobs = d_fs_in[slice_pix];
			}
			else
			{
				const cuComplex raw = d_fs_in[slice_pix];
				zobs = applyFftNormAndShift(raw, x, y, s, sh, ldgVal(&g->posInNew_x), ldgVal(&g->posInNew_y));
			}

			// Gold-standard OwnHalf isolation: strictly read ONLY d_ref[g->hs]
			const int hs = ldgVal(&g->hs);
			const cuComplex* ref_vol = (hs == 0) ? d_ref0 : d_ref1;
			const double pwx = ldgVal(&g->p00) * xd_in + ldgVal(&g->p01) * yd_in;
			const double pwy = ldgVal(&g->p10) * xd_in + ldgVal(&g->p11) * yd_in;
			const double pwz = ldgVal(&g->p20) * xd_in + ldgVal(&g->p21) * yd_in;
			prd = sampleRefHalfFftwTrilinear(ref_vol, sh, s, pwx, pwy, pwz);
			prd.x *= cur_dose;
			prd.y *= cur_dose;
		}

		// Phase 2: Load SliceCtfMeta via __ldg AFTER sampleRefHalfFftwTrilinear finishes
		const SliceCtfMeta* c = &d_ctf[idx];
		const float prdScale = static_cast<float>(-1.0 * ldgVal(&c->scale));
		const cuComplex zprd = make_cuComplex(prdScale * prd.x, prdScale * prd.y);

		double gamma = computeLowOrderGammaLdg(c, pix2ang * xd_in, pix2ang * yd_in);
		if (d_symmetrical != nullptr)
		{
			gamma += cur_sym;
		}

		double sg, cg;
		sincos(gamma, &sg, &cg);
		const double c_odd = -sg;

		if (d_phaseShift != nullptr)
		{
			const float zr = zobs.x * cur_phase.x + zobs.y * cur_phase.y;
			const float zi = zobs.y * cur_phase.x - zobs.x * cur_phase.y;
			zobs.x = zr;
			zobs.y = zi;
		}

		const double zobs_r = static_cast<double>(zobs.x);
		const double zobs_i = static_cast<double>(zobs.y);
		const double zprd_r = static_cast<double>(zprd.x);
		const double zprd_i = static_cast<double>(zprd.y);

		const double zz = zobs_r * zprd_r + zobs_i * zprd_i;
		const double zq = zobs_i * zprd_r - zobs_r * zprd_i;
		const double nr = zprd_r * zprd_r + zprd_i * zprd_i;

		rAxx += cur_wg * nr * sg * sg;
		rAxy += cur_wg * nr * cg * sg;
		rAyy += cur_wg * nr * cg * cg;
		rbx  -= cur_wg * zz * sg;
		rby  -= cur_wg * zz * cg;

		roa  += cur_wg * c_odd * c_odd * nr;
		robr += cur_wg * c_odd * zz;
		robi += cur_wg * c_odd * zq;
		has_accum = true;
	}

	if (has_accum && cur_og >= 0)
	{
		const size_t out_idx = static_cast<size_t>(cur_og) * plane_sz + xy_off;
		atomicAddDouble(&d_aberr_soa[out_idx], rAxx);
		atomicAddDouble(&d_aberr_soa[total_g_plane + out_idx], rAxy);
		atomicAddDouble(&d_aberr_soa[2 * total_g_plane + out_idx], rAyy);
		atomicAddDouble(&d_aberr_soa[3 * total_g_plane + out_idx], rbx);
		atomicAddDouble(&d_aberr_soa[4 * total_g_plane + out_idx], rby);
		atomicAddDouble(&d_aberr_soa[5 * total_g_plane + out_idx], roa);
		atomicAddDouble(&d_aberr_soa[6 * total_g_plane + out_idx], robr);
		atomicAddDouble(&d_aberr_soa[7 * total_g_plane + out_idx], robi);
	}
}

// -----------------------------------------------------------------------------
// RAII GPU Buffer Guards
// -----------------------------------------------------------------------------

// Lightweight accumulator-only buffer for Tier A / Tier B stages
struct StageAccumBuffer
{
	double* d_accum = nullptr;

	~StageAccumBuffer()
	{
		release();
	}

	void release()
	{
		safeCudaFree(d_accum);
	}

	bool allocatePreflight(size_t accum_doubles, bool verbose)
	{
		release();
		if (accum_doubles == 0) return true;
		const size_t accum_bytes = accum_doubles * sizeof(double);
		if (!checkCudaPreflight(cudaMalloc(&d_accum, accum_bytes), "cudaMalloc(cached d_accum)", verbose) ||
		    !checkCudaPreflight(cudaMemset(d_accum, 0, accum_bytes), "cudaMemset(cached d_accum)", verbose))
		{
			release();
			return false;
		}
		return true;
	}
};

// Temporary batch buffers + cuFFT plan used ONLY during per-tomogram cache precomputation
struct CacheBuildBuffers
{
	SliceGeomMeta* d_geom_batch = nullptr;
	float* d_rs_batch = nullptr;
	cuComplex* d_fs_raw_batch = nullptr;
	cufftHandle fft_plan = 0;
	bool has_plan = false;
	int batch_cap = 0;

	~CacheBuildBuffers()
	{
		release();
	}

	void release()
	{
		if (has_plan)
		{
			cufftDestroy(fft_plan);
			has_plan = false;
		}
		safeCudaFree(d_fs_raw_batch);
		safeCudaFree(d_rs_batch);
		safeCudaFree(d_geom_batch);
		batch_cap = 0;
	}

	bool allocatePreflight(
			int s, int sh,
			int total_slices,
			bool need_geom_batch)
	{
		release();
		if (total_slices <= 0) return true;

		const size_t per_slice_bytes =
				static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float)
				+ static_cast<size_t>(s) * static_cast<size_t>(sh) * sizeof(cuComplex)
				+ (need_geom_batch ? sizeof(SliceGeomMeta) : 0);
		const size_t per_slice_with_fft = per_slice_bytes + 2 * static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float);

		const size_t free_vram = queryFreeVramBytes();
		const size_t budget_bytes = static_cast<size_t>(static_cast<double>(free_vram) * 0.60);
		if (free_vram == 0 || per_slice_with_fft > budget_bytes)
		{
			return false;
		}

		int B = static_cast<int>(budget_bytes / per_slice_with_fft);
		if (B > 512) B = 512;
		if (B > total_slices) B = total_slices;
		if (B < 1) B = 1;

		while (B >= 1)
		{
			const size_t geom_bytes = static_cast<size_t>(B) * sizeof(SliceGeomMeta);
			const size_t rs_bytes = static_cast<size_t>(B) * static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float);
			const size_t fs_bytes = static_cast<size_t>(B) * static_cast<size_t>(s) * static_cast<size_t>(sh) * sizeof(cuComplex);

			bool ok = (!need_geom_batch || cudaMalloc(&d_geom_batch, geom_bytes) == cudaSuccess)
			       && (cudaMalloc(&d_rs_batch, rs_bytes) == cudaSuccess)
			       && (cudaMalloc(&d_fs_raw_batch, fs_bytes) == cudaSuccess)
			       && (cudaMemset(d_rs_batch, 0, rs_bytes) == cudaSuccess);

			if (ok)
			{
				int n_dims[2] = {s, s};
				int inembed[2] = {s, s};
				int onembed[2] = {s, sh};
				if (cufftPlanMany(
						&fft_plan, 2, n_dims,
						inembed, 1, s * s,
						onembed, 1, s * sh,
						CUFFT_R2C, B) == CUFFT_SUCCESS)
				{
					has_plan = true;
					batch_cap = B;
					return true;
				}
			}

			cudaGetLastError();
			release();
			if (B == 1) break;
			B /= 2;
		}

		return false;
	}
};

// RAII guard for per-stage uncached (Tier C) device allocations and cuFFT plan
struct StageGpuBuffers
{
	SliceGeomMeta* d_geom_meta = nullptr;
	SliceCtfMeta* d_ctf_meta = nullptr;
	float* d_rs_batch = nullptr;
	cuComplex* d_fs_raw_batch = nullptr;
	double* d_accum = nullptr;
	cufftHandle fft_plan = 0;
	bool has_plan = false;
	int batch_cap = 0;

	~StageGpuBuffers()
	{
		release();
	}

	void release()
	{
		if (has_plan)
		{
			cufftDestroy(fft_plan);
			has_plan = false;
		}
		safeCudaFree(d_accum);
		safeCudaFree(d_fs_raw_batch);
		safeCudaFree(d_rs_batch);
		safeCudaFree(d_ctf_meta);
		safeCudaFree(d_geom_meta);
		batch_cap = 0;
	}

	// Pre-flight allocation + cuFFT plan creation BEFORE any accumulation begins.
	// Returns false cleanly on insufficient VRAM or allocation/plan failure.
	bool allocatePreflight(
			int s, int sh,
			int total_slices,
			size_t accum_doubles,
			bool verbose)
	{
		release();

		const size_t accum_bytes = accum_doubles * sizeof(double);
		const size_t per_slice_bytes =
				static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float)
				+ static_cast<size_t>(s) * static_cast<size_t>(sh) * sizeof(cuComplex)
				+ sizeof(SliceGeomMeta) + sizeof(SliceCtfMeta);
		// Conservative 2x factor for cuFFT workspace alongside RS+FS batch buffers
		const size_t per_slice_with_fft = per_slice_bytes + 2 * static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float);

		const size_t free_vram = queryFreeVramBytes();
		const size_t budget_bytes = static_cast<size_t>(static_cast<double>(free_vram) * 0.72);
		if (free_vram == 0 || accum_bytes + per_slice_with_fft > budget_bytes)
		{
			if (verbose)
			{
				std::cerr << "WARNING: relion_tomo_refine_ctf GPU pre-flight: insufficient free VRAM ("
				          << (free_vram / (1024ULL * 1024ULL)) << " MiB free); falling back to CPU." << std::endl;
			}
			return false;
		}

		const size_t batch_budget = budget_bytes - accum_bytes;
		int B = static_cast<int>(batch_budget / per_slice_with_fft);
		if (B > 1024) B = 1024;
		if (B > total_slices) B = total_slices;
		if (B < 1) B = 1;

		// Allocate and zero the stage accumulator first
		if (accum_bytes > 0)
		{
			if (!checkCudaPreflight(cudaMalloc(&d_accum, accum_bytes), "cudaMalloc(d_accum)", verbose) ||
			    !checkCudaPreflight(cudaMemset(d_accum, 0, accum_bytes), "cudaMemset(d_accum)", verbose))
			{
				release();
				return false;
			}
		}

		// Try allocating batch buffers and 2D R2C cuFFT plan, shrinking B if needed
		while (B >= 1)
		{
			const size_t geom_bytes = static_cast<size_t>(B) * sizeof(SliceGeomMeta);
			const size_t ctf_bytes = static_cast<size_t>(B) * sizeof(SliceCtfMeta);
			const size_t rs_bytes = static_cast<size_t>(B) * static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float);
			const size_t fs_bytes = static_cast<size_t>(B) * static_cast<size_t>(s) * static_cast<size_t>(sh) * sizeof(cuComplex);

			bool ok = (cudaMalloc(&d_geom_meta, geom_bytes) == cudaSuccess)
			       && (cudaMalloc(&d_ctf_meta, ctf_bytes) == cudaSuccess)
			       && (cudaMalloc(&d_rs_batch, rs_bytes) == cudaSuccess)
			       && (cudaMalloc(&d_fs_raw_batch, fs_bytes) == cudaSuccess)
			       && (cudaMemset(d_rs_batch, 0, rs_bytes) == cudaSuccess);

			if (ok)
			{
				int n_dims[2] = {s, s};
				int inembed[2] = {s, s};
				int onembed[2] = {s, sh};
				if (cufftPlanMany(
						&fft_plan, 2, n_dims,
						inembed, 1, s * s,
						onembed, 1, s * sh,
						CUFFT_R2C, B) == CUFFT_SUCCESS)
				{
					has_plan = true;
					batch_cap = B;
					return true;
				}
			}

			// Clean up batch buffers and halve B
			cudaGetLastError();
			if (has_plan) { cufftDestroy(fft_plan); has_plan = false; }
			safeCudaFree(d_fs_raw_batch);
			safeCudaFree(d_rs_batch);
			safeCudaFree(d_ctf_meta);
			safeCudaFree(d_geom_meta);

			if (B == 1) break;
			B /= 2;
		}

		if (verbose)
		{
			std::cerr << "WARNING: relion_tomo_refine_ctf GPU pre-flight: unable to allocate batch buffers / cuFFT plan; falling back to CPU." << std::endl;
		}
		release();
		return false;
	}
};

// -----------------------------------------------------------------------------
// Host Metadata Builders & Streaming Extraction
// -----------------------------------------------------------------------------

// Build canonical visible slice list ONCE per tomogram in (og, frame) order.
void buildCanonicalSlices(
		const Tomogram& tomogram,
		const ParticleSet& particleSet,
		const std::vector<ParticleIndex>& tomoParticles,
		int s,
		int gc,
		int f0, int f1,
		int cpu_threads,
		std::vector<CanonicalSliceHost>& out_canon)
{
	out_canon.clear();
	const int fc = tomogram.frameCount;
	const int pc = static_cast<int>(tomoParticles.size());
	const int f0_clamped = std::max(0, f0);
	const int f1_clamped = std::min(f1, fc - 1);
	if (pc <= 0 || fc <= 0 || f0_clamped > f1_clamped) return;
	f0 = f0_clamped;
	f1 = f1_clamped;

	std::vector<std::vector<CanonicalSliceHost>> per_part(pc);
	int bad_hs = -1;
	int bad_og = -1;

	const int use_threads = std::max(1, cpu_threads);

	#pragma omp parallel for num_threads(use_threads) schedule(static)
	for (int p = 0; p < pc; p++)
	{
		const ParticleIndex part_id = tomoParticles[p];
		const int og = particleSet.getOpticsGroup(part_id);
		const int hs = particleSet.getHalfSet(part_id);
		if (hs != 0 && hs != 1)
		{
			#pragma omp critical(tomo_ctf_gpu_err)
			{
				if (bad_hs == -1) bad_hs = hs;
			}
			continue;
		}
		if (og < 0 || og >= gc)
		{
			#pragma omp critical(tomo_ctf_gpu_err)
			{
				if (bad_og == -1) bad_og = og;
			}
			continue;
		}

		const std::vector<gravis::d3Vector> traj = particleSet.getTrajectoryInPixels(
				part_id, fc, tomogram.centre, tomogram.optics.pixelSize);
		const std::vector<bool> vis = tomogram.determineVisiblity(traj, s / 2.0);
		const gravis::d3Vector partPos = particleSet.getPosition(part_id, tomogram.centre, true);
		const gravis::d4Matrix particleToTomo = particleSet.getMatrix4x4(part_id, tomogram.centre, s, s, s);

		auto& vec = per_part[p];
		vec.reserve(static_cast<size_t>(f1 - f0 + 1));

		for (int f = f0; f <= f1; f++)
		{
			if (!vis[f]) continue;

			const gravis::d2Vector center2D = tomogram.projectPoint(traj[f], f);
			const int origin_x = static_cast<int>(std::round(center2D.x)) - s / 2;
			const int origin_y = static_cast<int>(std::round(center2D.y)) - s / 2;

			const gravis::d4Matrix projPart = tomogram.projectionMatrices[f] * particleToTomo;

			CanonicalSliceHost cs;
			cs.geom.frame = f;
			cs.geom.origin_x = origin_x;
			cs.geom.origin_y = origin_y;
			cs.geom.hs = hs;
			cs.geom.posInNew_x = center2D.x - static_cast<double>(origin_x);
			cs.geom.posInNew_y = center2D.y - static_cast<double>(origin_y);
			cs.geom.p00 = projPart(0, 0); cs.geom.p01 = projPart(1, 0);
			cs.geom.p10 = projPart(0, 1); cs.geom.p11 = projPart(1, 1);
			cs.geom.p20 = projPart(0, 2); cs.geom.p21 = projPart(1, 2);
			cs.og = og;
			cs.partPos = partPos;
			vec.push_back(cs);
		}
	}

	if (bad_hs != -1)
	{
		REPORT_ERROR_STR("relion_tomo_refine_ctf GPU: invalid particle half-set index " << bad_hs
				<< " (expected 0 or 1 for gold-standard OwnHalf isolation).");
	}
	if (bad_og != -1)
	{
		REPORT_ERROR_STR("relion_tomo_refine_ctf GPU: invalid optics group index " << bad_og
				<< " (expected 0.." << (gc - 1) << ").");
	}

	size_t total = 0;
	for (int p = 0; p < pc; p++) total += per_part[p].size();
	out_canon.reserve(total);
	for (int p = 0; p < pc; p++)
	{
		out_canon.insert(out_canon.end(), per_part[p].begin(), per_part[p].end());
	}

	std::stable_sort(out_canon.begin(), out_canon.end(),
			[](const CanonicalSliceHost& a, const CanonicalSliceHost& b) {
				if (a.og != b.og) return a.og < b.og;
				return a.geom.frame < b.geom.frame;
			});
}

// Build split host slice metadata arrays for Tier C uncached execution.
void buildHostSlicesSplit(
		const Tomogram& tomogram,
		const ParticleSet& particleSet,
		const std::vector<ParticleIndex>& tomoParticles,
		int s,
		int gc,
		int f0, int f1,
		int cpu_threads,
		bool sort_by_og_then_frame,
		std::vector<SliceGeomMeta>& out_geom,
		std::vector<SliceCtfMeta>& out_ctf)
{
	out_geom.clear();
	out_ctf.clear();

	std::vector<CanonicalSliceHost> canon;
	buildCanonicalSlices(tomogram, particleSet, tomoParticles, s, gc, f0, f1, cpu_threads, canon);
	const size_t n = canon.size();
	if (n == 0) return;

	std::vector<int> order(n);
	std::iota(order.begin(), order.end(), 0);
	if (!sort_by_og_then_frame)
	{
		std::stable_sort(order.begin(), order.end(),
				[&canon](int a, int b) {
					return canon[a].geom.frame < canon[b].geom.frame;
				});
	}

	out_geom.resize(n);
	out_ctf.resize(n);
	const int use_threads = std::max(1, cpu_threads);

	#pragma omp parallel for num_threads(use_threads) schedule(static)
	for (size_t i = 0; i < n; i++)
	{
		const CanonicalSliceHost& cs = canon[order[i]];
		out_geom[i] = cs.geom;
		fillCtfOnlyMeta(tomogram, cs.geom.frame, cs.og, cs.partPos, out_ctf[i]);
	}
}

// Host-side extraction of center-shifted squares for VRAM-constrained streaming mode
void extractBatchSquaresOnHost(
		const RawImage<float>& stack,
		int s,
		const SliceGeomMeta* batch_geom,
		int batch_n,
		int cpu_threads,
		std::vector<float>& h_rs_batch)
{
	const int w0 = stack.xdim;
	const int h0 = stack.ydim;
	const int half_s = s / 2;
	const size_t slice_elems = static_cast<size_t>(s) * static_cast<size_t>(s);
	const size_t needed = static_cast<size_t>(batch_n) * slice_elems;
	if (h_rs_batch.size() < needed) h_rs_batch.resize(needed);

	const float* stack_ptr = stack.getData();
	const int use_threads = std::max(1, cpu_threads);

	#pragma omp parallel for num_threads(use_threads) schedule(static)
	for (int k = 0; k < batch_n; k++)
	{
		const SliceGeomMeta& g = batch_geom[k];
		const float* frame_ptr = stack_ptr + static_cast<size_t>(g.frame) * static_cast<size_t>(w0) * static_cast<size_t>(h0);
		float* dst = h_rs_batch.data() + static_cast<size_t>(k) * slice_elems;

		for (int y_out = 0; y_out < s; y_out++)
		{
			const int y_in = (y_out + half_s) % s;
			int sy = y_in + g.origin_y;
			if (sy < 0) sy = 0;
			else if (sy >= h0) sy = h0 - 1;
			const float* src_row = frame_ptr + static_cast<size_t>(sy) * static_cast<size_t>(w0);
			float* dst_row = dst + static_cast<size_t>(y_out) * static_cast<size_t>(s);

			for (int x_out = 0; x_out < s; x_out++)
			{
				const int x_in = (x_out + half_s) % s;
				int sx = x_in + g.origin_x;
				if (sx < 0) sx = 0;
				else if (sx >= w0) sx = w0 - 1;
				dst_row[x_out] = src_row[sx];
			}
		}
	}
}

// -----------------------------------------------------------------------------
// Live Self-Check Verification Helpers for RELION_TOMO_CTF_CACHE=2 (<= 1e-11)
// -----------------------------------------------------------------------------

void verifyPlaneRangeParity(
		const double* cached,
		const double* uncached,
		size_t count,
		double tol,
		const char* label,
		double& out_max_rel)
{
	double max_diff = 0.0;
	double max_ref = 0.0;
	for (size_t i = 0; i < count; i++)
	{
		const double g = cached[i];
		const double r = uncached[i];
		if (!std::isfinite(g) || !std::isfinite(r))
		{
			REPORT_ERROR_STR(label << ": non-finite value detected in RELION_TOMO_CTF_CACHE=2 self-check at index " << i);
		}
		const double d = std::abs(g - r);
		const double a = std::abs(r);
		if (d > max_diff) max_diff = d;
		if (a > max_ref) max_ref = a;
	}
	const double rel = max_diff / std::max(1e-12, max_ref);
	out_max_rel = rel;
	if (!std::isfinite(rel) || !(rel <= tol))
	{
		REPORT_ERROR_STR(label << ": RELION_TOMO_CTF_CACHE=2 self-check FAILED (max_rel_err=" << rel
				<< ", max_diff=" << max_diff << ", max_ref=" << max_ref << ", tol=" << tol << ")");
	}
}

void verifyDefocusCacheParity(
		const std::vector<double>& cached,
		const std::vector<double>& uncached,
		size_t total_even_plane,
		double tol,
		double& out_max_rel)
{
	if (cached.size() != uncached.size() || cached.size() != 5 * total_even_plane)
	{
		REPORT_ERROR("relion_tomo_refine_ctf GPU cache self-check (defocus): buffer size mismatch.");
	}
	double rel_A = 0.0, rel_b = 0.0;
	verifyPlaneRangeParity(cached.data(), uncached.data(), 3 * total_even_plane, tol,
			"relion_tomo_refine_ctf GPU cache self-check (defocus EvenData.A)", rel_A);
	verifyPlaneRangeParity(cached.data() + 3 * total_even_plane, uncached.data() + 3 * total_even_plane,
			2 * total_even_plane, tol,
			"relion_tomo_refine_ctf GPU cache self-check (defocus EvenData.b)", rel_b);
	out_max_rel = std::max(rel_A, rel_b);
}

void verifyScaleCacheParity(
		const std::vector<double>& cached,
		const std::vector<double>& uncached,
		size_t fc,
		double tol,
		double& out_max_rel)
{
	if (cached.size() != uncached.size() || cached.size() != 2 * fc)
	{
		REPORT_ERROR("relion_tomo_refine_ctf GPU cache self-check (scale): buffer size mismatch.");
	}
	double rel_obs = 0.0, rel_sqr = 0.0;
	verifyPlaneRangeParity(cached.data(), uncached.data(), fc, tol,
			"relion_tomo_refine_ctf GPU cache self-check (scale sum_prdObs)", rel_obs);
	verifyPlaneRangeParity(cached.data() + fc, uncached.data() + fc, fc, tol,
			"relion_tomo_refine_ctf GPU cache self-check (scale sum_prdSqr)", rel_sqr);
	out_max_rel = std::max(rel_obs, rel_sqr);
}

void verifyAberrationsCacheParity(
		const std::vector<double>& cached,
		const std::vector<double>& uncached,
		size_t total_g_plane,
		double tol,
		double& out_max_rel)
{
	if (cached.size() != uncached.size() || cached.size() != 8 * total_g_plane)
	{
		REPORT_ERROR("relion_tomo_refine_ctf GPU cache self-check (aberrations): buffer size mismatch.");
	}
	double rel_A = 0.0, rel_b = 0.0, rel_oa = 0.0, rel_ob = 0.0;
	verifyPlaneRangeParity(cached.data(), uncached.data(), 3 * total_g_plane, tol,
			"relion_tomo_refine_ctf GPU cache self-check (aberrations EvenData.A)", rel_A);
	verifyPlaneRangeParity(cached.data() + 3 * total_g_plane, uncached.data() + 3 * total_g_plane,
			2 * total_g_plane, tol,
			"relion_tomo_refine_ctf GPU cache self-check (aberrations EvenData.b)", rel_b);
	verifyPlaneRangeParity(cached.data() + 5 * total_g_plane, uncached.data() + 5 * total_g_plane,
			total_g_plane, tol,
			"relion_tomo_refine_ctf GPU cache self-check (aberrations OddData.a)", rel_oa);
	verifyPlaneRangeParity(cached.data() + 6 * total_g_plane, uncached.data() + 6 * total_g_plane,
			2 * total_g_plane, tol,
			"relion_tomo_refine_ctf GPU cache self-check (aberrations OddData.b)", rel_ob);
	out_max_rel = std::max(std::max(rel_A, rel_b), std::max(rel_oa, rel_ob));
}

} // anonymous namespace

struct TomoCtfRefineGpuContext::Impl
{
	bool initialized = false;
	int s = 0;
	int sh = 0;
	int gc = 0;

	// Persistent run-level buffers (gold-standard OwnHalf references + aberration caches + crop LUT)
	cuComplex* d_ref0 = nullptr;
	cuComplex* d_ref1 = nullptr;
	double* d_symmetrical = nullptr;
	cuComplex* d_phaseShift = nullptr;
	double* d_crop_mask = nullptr;
	unsigned char* d_crop_outside = nullptr;

	// Per-tomogram buffers
	bool tomo_ready = false;
	bool stack_on_gpu = false;
	int tomo_w0 = 0;
	int tomo_h0 = 0;
	int tomo_fc = 0;
	float* d_tomo_stack = nullptr;
	float* d_doseWeights = nullptr;
	float* d_freqWeights = nullptr;
	int* d_xRanges = nullptr;

	// Per-tomogram VRAM-budgeted Fourier slice cache (Tier A / Tier B / Tier C)
	CtfRefineCacheTier cache_tier = CtfRefineCacheTier::None;
	int cache_f0 = 0;
	int cache_f1 = -1;
	int cache_n = 0;
	std::vector<CanonicalSliceHost> h_canon;
	std::vector<GpuCtfOnlyMeta> h_ctf_scratch;
	int* d_order_by_frame = nullptr;
	GpuCtfOnlyMeta* d_ctf_meta = nullptr;
	SliceGeomMeta* d_geom_meta = nullptr; // Retained only under Tier B
	cuComplex* d_zobs_cache = nullptr;    // Tier A & Tier B
	cuComplex* d_prd_cache = nullptr;     // Tier A only

	void releaseCache()
	{
		safeCudaFree(d_prd_cache);
		safeCudaFree(d_zobs_cache);
		safeCudaFree(d_geom_meta);
		safeCudaFree(d_ctf_meta);
		safeCudaFree(d_order_by_frame);
		h_ctf_scratch.clear();
		h_ctf_scratch.shrink_to_fit();
		h_canon.clear();
		h_canon.shrink_to_fit();
		cache_tier = CtfRefineCacheTier::None;
		cache_f0 = 0;
		cache_f1 = -1;
		cache_n = 0;
	}

	void releaseTomogram()
	{
		releaseCache();
		safeCudaFree(d_xRanges);
		safeCudaFree(d_freqWeights);
		safeCudaFree(d_doseWeights);
		safeCudaFree(d_tomo_stack);
		tomo_ready = false;
		stack_on_gpu = false;
		tomo_w0 = 0;
		tomo_h0 = 0;
		tomo_fc = 0;
	}

	void releaseAll()
	{
		releaseTomogram();
		safeCudaFree(d_crop_outside);
		safeCudaFree(d_crop_mask);
		safeCudaFree(d_phaseShift);
		safeCudaFree(d_symmetrical);
		safeCudaFree(d_ref1);
		safeCudaFree(d_ref0);
		initialized = false;
		s = 0;
		sh = 0;
		gc = 0;
	}

	void refreshCtfMetaOnGpu(const Tomogram& tomogram, int cpu_threads)
	{
		const int N = cache_n;
		if (N <= 0 || d_ctf_meta == nullptr) return;
		if (static_cast<int>(h_ctf_scratch.size()) < N)
		{
			h_ctf_scratch.resize(static_cast<size_t>(N));
		}
		const int use_threads = std::max(1, cpu_threads);
		#pragma omp parallel for num_threads(use_threads) schedule(static)
		for (int i = 0; i < N; i++)
		{
			const CanonicalSliceHost& cs = h_canon[i];
			fillCtfOnlyMeta(tomogram, cs.geom.frame, cs.og, cs.partPos, h_ctf_scratch[i]);
		}
		checkCudaFatal(
				cudaMemcpy(d_ctf_meta, h_ctf_scratch.data(),
				           static_cast<size_t>(N) * sizeof(GpuCtfOnlyMeta),
				           cudaMemcpyHostToDevice),
				"cudaMemcpy(refresh d_ctf_meta)");
	}

	bool runDefocusCached(
			const Tomogram& tomogram,
			int cpu_threads,
			std::vector<double>& h_even,
			bool verbose)
	{
		const int fc = tomo_fc;
		const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
		const size_t total_even_plane = static_cast<size_t>(fc) * plane_sz;
		const size_t accum_doubles = 5 * total_even_plane;

		if (cache_n <= 0)
		{
			h_even.assign(accum_doubles, 0.0);
			return true;
		}

		StageAccumBuffer accum;
		if (!accum.allocatePreflight(accum_doubles, verbose))
		{
			return false;
		}

		refreshCtfMetaOnGpu(tomogram, cpu_threads);

		const double pix2ang = 1.0 / (static_cast<double>(s) * tomogram.optics.pixelSize);
		const dim3 block2d(16, 16, 1);
		const int gx = (sh + 15) / 16;
		const int gy = (s + 15) / 16;
		int z_chunks = std::max(1, std::min(32, 256 / std::max(1, gx * gy)));
		if (z_chunks > cache_n) z_chunks = cache_n;
		if (z_chunks < 4 && cache_n >= 32) z_chunks = 4;
		const dim3 grid(gx, gy, z_chunks);

		if (cache_tier == CtfRefineCacheTier::TierA)
		{
			accumDefocusCachedKernel<<<grid, block2d>>>(
					d_zobs_cache, d_prd_cache,
					d_ctf_meta, d_order_by_frame,
					d_freqWeights, d_xRanges,
					d_symmetrical, d_phaseShift,
					s, sh, fc, cache_n, pix2ang,
					accum.d_accum);
			checkCudaFatal(cudaGetLastError(), "accumDefocusCachedKernel");
		}
		else
		{
			accumDefocusKernel<true><<<grid, block2d>>>(
					d_zobs_cache,
					d_ref0, d_ref1,
					d_geom_meta, d_ctf_meta, d_order_by_frame,
					d_doseWeights, d_freqWeights, d_xRanges,
					d_symmetrical, d_phaseShift,
					s, sh, fc, cache_n, pix2ang,
					accum.d_accum);
			checkCudaFatal(cudaGetLastError(), "accumDefocusKernel<TierB>");
		}

		checkCudaFatal(cudaDeviceSynchronize(), "cudaDeviceSynchronize(defocus cached)");
		h_even.resize(accum_doubles);
		checkCudaFatal(
				cudaMemcpy(h_even.data(), accum.d_accum, accum_doubles * sizeof(double), cudaMemcpyDeviceToHost),
				"cudaMemcpy(defocus cached D2H)");
		return true;
	}

	bool runDefocusUncached(
			const Tomogram& tomogram,
			const ParticleSet& particleSet,
			const std::vector<ParticleIndex>& tomoParticles,
			int f0, int f1,
			int cpu_threads,
			std::vector<double>& h_even,
			bool verbose)
	{
		const int fc = tomo_fc;
		const double pix2ang = 1.0 / (static_cast<double>(s) * tomogram.optics.pixelSize);
		const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
		const size_t total_even_plane = static_cast<size_t>(fc) * plane_sz;
		const size_t accum_doubles = 5 * total_even_plane;

		std::vector<SliceGeomMeta> h_geom;
		std::vector<SliceCtfMeta> h_ctf;
		buildHostSlicesSplit(tomogram, particleSet, tomoParticles, s, gc, f0, f1, cpu_threads, false, h_geom, h_ctf);

		if (h_geom.empty())
		{
			h_even.assign(accum_doubles, 0.0);
			return true;
		}

		const int total_slices = static_cast<int>(h_geom.size());
		StageGpuBuffers stage;
		if (!stage.allocatePreflight(s, sh, total_slices, accum_doubles, verbose))
		{
			return false;
		}

		const int B = stage.batch_cap;
		std::vector<float> h_rs_batch;

		const dim3 extract_block(32, 8, 1);
		const dim3 block2d(16, 16, 1);
		const int gx = (sh + 15) / 16;
		const int gy = (s + 15) / 16;

		for (int offset = 0; offset < total_slices; offset += B)
		{
			const int batch_n = std::min(B, total_slices - offset);
			const SliceGeomMeta* geom_ptr = h_geom.data() + offset;
			const SliceCtfMeta* ctf_ptr = h_ctf.data() + offset;

			checkCudaFatal(
					cudaMemcpy(stage.d_geom_meta, geom_ptr, static_cast<size_t>(batch_n) * sizeof(SliceGeomMeta), cudaMemcpyHostToDevice),
					"cudaMemcpy(defocus d_geom_meta)");
			checkCudaFatal(
					cudaMemcpy(stage.d_ctf_meta, ctf_ptr, static_cast<size_t>(batch_n) * sizeof(SliceCtfMeta), cudaMemcpyHostToDevice),
					"cudaMemcpy(defocus d_ctf_meta)");

			if (stack_on_gpu)
			{
				extractCropCenterKernel<<<batch_n, extract_block>>>(
						d_tomo_stack, tomo_w0, tomo_h0, s,
						stage.d_geom_meta, d_crop_mask, d_crop_outside, stage.d_rs_batch);
				checkCudaFatal(cudaGetLastError(), "extractCropCenterKernel");
			}
			else
			{
				extractBatchSquaresOnHost(tomogram.stack, s, geom_ptr, batch_n, cpu_threads, h_rs_batch);
				checkCudaFatal(
						cudaMemcpy(stage.d_rs_batch, h_rs_batch.data(),
						           static_cast<size_t>(batch_n) * static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float),
						           cudaMemcpyHostToDevice),
						"cudaMemcpy(defocus streaming d_rs_batch)");
				cropCircleInplaceCenteredKernel<<<batch_n, extract_block>>>(
						s, d_crop_mask, d_crop_outside, stage.d_rs_batch);
				checkCudaFatal(cudaGetLastError(), "cropCircleInplaceCenteredKernel");
			}

			if (batch_n < B)
			{
				const size_t slice_elems = static_cast<size_t>(s) * static_cast<size_t>(s);
				checkCudaFatal(
						cudaMemset(stage.d_rs_batch + static_cast<size_t>(batch_n) * slice_elems,
						           0, static_cast<size_t>(B - batch_n) * slice_elems * sizeof(float)),
						"cudaMemset(defocus rs tail)");
			}

			checkCufftFatal(
					cufftExecR2C(stage.fft_plan, stage.d_rs_batch, stage.d_fs_raw_batch),
					"cufftExecR2C(defocus)");

			int z_chunks = std::max(1, std::min(32, 256 / std::max(1, gx * gy)));
			if (z_chunks > batch_n) z_chunks = batch_n;
			if (z_chunks < 4 && batch_n >= 32) z_chunks = 4;

			const dim3 grid(gx, gy, z_chunks);
			accumDefocusKernel<false><<<grid, block2d>>>(
					stage.d_fs_raw_batch,
					d_ref0, d_ref1,
					stage.d_geom_meta, stage.d_ctf_meta, nullptr,
					d_doseWeights, d_freqWeights, d_xRanges,
					d_symmetrical, d_phaseShift,
					s, sh, fc, batch_n, pix2ang,
					stage.d_accum);
			checkCudaFatal(cudaGetLastError(), "accumDefocusKernel<TierC>");
		}

		checkCudaFatal(cudaDeviceSynchronize(), "cudaDeviceSynchronize(defocus)");
		h_even.resize(accum_doubles);
		checkCudaFatal(
				cudaMemcpy(h_even.data(), stage.d_accum, accum_doubles * sizeof(double), cudaMemcpyDeviceToHost),
				"cudaMemcpy(defocus D2H)");
		return true;
	}

	bool runScaleCached(
			const Tomogram& tomogram,
			int cpu_threads,
			std::vector<double>& h_sums,
			bool verbose)
	{
		const int fc = tomo_fc;
		const size_t accum_doubles = 2 * static_cast<size_t>(fc);

		if (cache_n <= 0)
		{
			h_sums.assign(accum_doubles, 0.0);
			return true;
		}

		StageAccumBuffer accum;
		if (!accum.allocatePreflight(accum_doubles, verbose))
		{
			return false;
		}

		refreshCtfMetaOnGpu(tomogram, cpu_threads);

		const double pix2ang = 1.0 / (static_cast<double>(s) * tomogram.optics.pixelSize);
		double* d_sum_prdObs = accum.d_accum;
		double* d_sum_prdSqr = accum.d_accum + fc;

		const int blocks_per_slice = std::max(1, std::min(16, (256 + cache_n - 1) / cache_n));
		const dim3 grid(cache_n, blocks_per_slice, 1);

		if (cache_tier == CtfRefineCacheTier::TierA)
		{
			accumScaleCachedKernel<<<grid, 256>>>(
					d_zobs_cache, d_prd_cache,
					d_ctf_meta, d_order_by_frame,
					d_freqWeights, d_symmetrical,
					s, sh, pix2ang,
					d_sum_prdObs, d_sum_prdSqr);
			checkCudaFatal(cudaGetLastError(), "accumScaleCachedKernel");
		}
		else
		{
			accumScaleKernel<true><<<grid, 256>>>(
					d_zobs_cache,
					d_ref0, d_ref1,
					d_geom_meta, d_ctf_meta, d_order_by_frame,
					d_doseWeights, d_freqWeights, d_symmetrical,
					s, sh, pix2ang,
					d_sum_prdObs, d_sum_prdSqr);
			checkCudaFatal(cudaGetLastError(), "accumScaleKernel<TierB>");
		}

		checkCudaFatal(cudaDeviceSynchronize(), "cudaDeviceSynchronize(scale cached)");
		h_sums.resize(accum_doubles);
		checkCudaFatal(
				cudaMemcpy(h_sums.data(), accum.d_accum, accum_doubles * sizeof(double), cudaMemcpyDeviceToHost),
				"cudaMemcpy(scale cached D2H)");
		return true;
	}

	bool runScaleUncached(
			const Tomogram& tomogram,
			const ParticleSet& particleSet,
			const std::vector<ParticleIndex>& tomoParticles,
			int f0, int f1,
			int cpu_threads,
			std::vector<double>& h_sums,
			bool verbose)
	{
		const int fc = tomo_fc;
		const double pix2ang = 1.0 / (static_cast<double>(s) * tomogram.optics.pixelSize);
		const size_t accum_doubles = 2 * static_cast<size_t>(fc);

		std::vector<SliceGeomMeta> h_geom;
		std::vector<SliceCtfMeta> h_ctf;
		buildHostSlicesSplit(tomogram, particleSet, tomoParticles, s, gc, f0, f1, cpu_threads, false, h_geom, h_ctf);

		if (h_geom.empty())
		{
			h_sums.assign(accum_doubles, 0.0);
			return true;
		}

		const int total_slices = static_cast<int>(h_geom.size());
		StageGpuBuffers stage;
		if (!stage.allocatePreflight(s, sh, total_slices, accum_doubles, verbose))
		{
			return false;
		}

		double* d_sum_prdObs = stage.d_accum;
		double* d_sum_prdSqr = stage.d_accum + fc;
		const int B = stage.batch_cap;
		std::vector<float> h_rs_batch;
		const dim3 extract_block(32, 8, 1);

		for (int offset = 0; offset < total_slices; offset += B)
		{
			const int batch_n = std::min(B, total_slices - offset);
			const SliceGeomMeta* geom_ptr = h_geom.data() + offset;
			const SliceCtfMeta* ctf_ptr = h_ctf.data() + offset;

			checkCudaFatal(
					cudaMemcpy(stage.d_geom_meta, geom_ptr, static_cast<size_t>(batch_n) * sizeof(SliceGeomMeta), cudaMemcpyHostToDevice),
					"cudaMemcpy(scale d_geom_meta)");
			checkCudaFatal(
					cudaMemcpy(stage.d_ctf_meta, ctf_ptr, static_cast<size_t>(batch_n) * sizeof(SliceCtfMeta), cudaMemcpyHostToDevice),
					"cudaMemcpy(scale d_ctf_meta)");

			if (stack_on_gpu)
			{
				extractCropCenterKernel<<<batch_n, extract_block>>>(
						d_tomo_stack, tomo_w0, tomo_h0, s,
						stage.d_geom_meta, d_crop_mask, d_crop_outside, stage.d_rs_batch);
				checkCudaFatal(cudaGetLastError(), "extractCropCenterKernel");
			}
			else
			{
				extractBatchSquaresOnHost(tomogram.stack, s, geom_ptr, batch_n, cpu_threads, h_rs_batch);
				checkCudaFatal(
						cudaMemcpy(stage.d_rs_batch, h_rs_batch.data(),
						           static_cast<size_t>(batch_n) * static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float),
						           cudaMemcpyHostToDevice),
						"cudaMemcpy(scale streaming d_rs_batch)");
				cropCircleInplaceCenteredKernel<<<batch_n, extract_block>>>(
						s, d_crop_mask, d_crop_outside, stage.d_rs_batch);
				checkCudaFatal(cudaGetLastError(), "cropCircleInplaceCenteredKernel");
			}

			if (batch_n < B)
			{
				const size_t slice_elems = static_cast<size_t>(s) * static_cast<size_t>(s);
				checkCudaFatal(
						cudaMemset(stage.d_rs_batch + static_cast<size_t>(batch_n) * slice_elems,
						           0, static_cast<size_t>(B - batch_n) * slice_elems * sizeof(float)),
						"cudaMemset(scale rs tail)");
			}

			checkCufftFatal(
					cufftExecR2C(stage.fft_plan, stage.d_rs_batch, stage.d_fs_raw_batch),
					"cufftExecR2C(scale)");

			const int blocks_per_slice = std::max(1, std::min(16, (256 + batch_n - 1) / batch_n));
			const dim3 grid(batch_n, blocks_per_slice, 1);
			accumScaleKernel<false><<<grid, 256>>>(
					stage.d_fs_raw_batch,
					d_ref0, d_ref1,
					stage.d_geom_meta, stage.d_ctf_meta, nullptr,
					d_doseWeights, d_freqWeights,
					d_symmetrical,
					s, sh, pix2ang,
					d_sum_prdObs, d_sum_prdSqr);
			checkCudaFatal(cudaGetLastError(), "accumScaleKernel<TierC>");
		}

		checkCudaFatal(cudaDeviceSynchronize(), "cudaDeviceSynchronize(scale)");
		h_sums.resize(accum_doubles);
		checkCudaFatal(
				cudaMemcpy(h_sums.data(), stage.d_accum, accum_doubles * sizeof(double), cudaMemcpyDeviceToHost),
				"cudaMemcpy(scale D2H)");
		return true;
	}

	bool runAberrationsCached(
			const Tomogram& tomogram,
			int cpu_threads,
			std::vector<double>& h_aberr,
			bool verbose)
	{
		const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
		const size_t total_g_plane = static_cast<size_t>(gc) * plane_sz;
		const size_t accum_doubles = 8 * total_g_plane;

		if (cache_n <= 0)
		{
			h_aberr.assign(accum_doubles, 0.0);
			return true;
		}

		StageAccumBuffer accum;
		if (!accum.allocatePreflight(accum_doubles, verbose))
		{
			return false;
		}

		refreshCtfMetaOnGpu(tomogram, cpu_threads);

		const double pix2ang = 1.0 / (static_cast<double>(s) * tomogram.optics.pixelSize);
		const dim3 block2d(16, 16, 1);
		const int gx = (sh + 15) / 16;
		const int gy = (s + 15) / 16;
		int z_chunks = std::max(1, std::min(32, 256 / std::max(1, gx * gy)));
		if (z_chunks > cache_n) z_chunks = cache_n;
		if (z_chunks < 4 && cache_n >= 32) z_chunks = 4;
		const dim3 grid(gx, gy, z_chunks);

		if (cache_tier == CtfRefineCacheTier::TierA)
		{
			accumAberrationsCachedKernel<<<grid, block2d>>>(
					d_zobs_cache, d_prd_cache,
					d_ctf_meta,
					d_freqWeights, d_xRanges,
					d_symmetrical, d_phaseShift,
					s, sh, gc, cache_n, pix2ang,
					accum.d_accum);
			checkCudaFatal(cudaGetLastError(), "accumAberrationsCachedKernel");
		}
		else
		{
			accumAberrationsKernel<true><<<grid, block2d>>>(
					d_zobs_cache,
					d_ref0, d_ref1,
					d_geom_meta, d_ctf_meta,
					d_doseWeights, d_freqWeights, d_xRanges,
					d_symmetrical, d_phaseShift,
					s, sh, gc, cache_n, pix2ang,
					accum.d_accum);
			checkCudaFatal(cudaGetLastError(), "accumAberrationsKernel<TierB>");
		}

		checkCudaFatal(cudaDeviceSynchronize(), "cudaDeviceSynchronize(aberrations cached)");
		h_aberr.resize(accum_doubles);
		checkCudaFatal(
				cudaMemcpy(h_aberr.data(), accum.d_accum, accum_doubles * sizeof(double), cudaMemcpyDeviceToHost),
				"cudaMemcpy(aberrations cached D2H)");
		return true;
	}

	bool runAberrationsUncached(
			const Tomogram& tomogram,
			const ParticleSet& particleSet,
			const std::vector<ParticleIndex>& tomoParticles,
			int f0, int f1,
			int cpu_threads,
			std::vector<double>& h_aberr,
			bool verbose)
	{
		const double pix2ang = 1.0 / (static_cast<double>(s) * tomogram.optics.pixelSize);
		const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
		const size_t total_g_plane = static_cast<size_t>(gc) * plane_sz;
		const size_t accum_doubles = 8 * total_g_plane;

		std::vector<SliceGeomMeta> h_geom;
		std::vector<SliceCtfMeta> h_ctf;
		buildHostSlicesSplit(tomogram, particleSet, tomoParticles, s, gc, f0, f1, cpu_threads, true, h_geom, h_ctf);

		if (h_geom.empty())
		{
			h_aberr.assign(accum_doubles, 0.0);
			return true;
		}

		const int total_slices = static_cast<int>(h_geom.size());
		StageGpuBuffers stage;
		if (!stage.allocatePreflight(s, sh, total_slices, accum_doubles, verbose))
		{
			return false;
		}

		const int B = stage.batch_cap;
		std::vector<float> h_rs_batch;

		const dim3 extract_block(32, 8, 1);
		const dim3 block2d(16, 16, 1);
		const int gx = (sh + 15) / 16;
		const int gy = (s + 15) / 16;

		for (int offset = 0; offset < total_slices; offset += B)
		{
			const int batch_n = std::min(B, total_slices - offset);
			const SliceGeomMeta* geom_ptr = h_geom.data() + offset;
			const SliceCtfMeta* ctf_ptr = h_ctf.data() + offset;

			checkCudaFatal(
					cudaMemcpy(stage.d_geom_meta, geom_ptr, static_cast<size_t>(batch_n) * sizeof(SliceGeomMeta), cudaMemcpyHostToDevice),
					"cudaMemcpy(aberrations d_geom_meta)");
			checkCudaFatal(
					cudaMemcpy(stage.d_ctf_meta, ctf_ptr, static_cast<size_t>(batch_n) * sizeof(SliceCtfMeta), cudaMemcpyHostToDevice),
					"cudaMemcpy(aberrations d_ctf_meta)");

			if (stack_on_gpu)
			{
				extractCropCenterKernel<<<batch_n, extract_block>>>(
						d_tomo_stack, tomo_w0, tomo_h0, s,
						stage.d_geom_meta, d_crop_mask, d_crop_outside, stage.d_rs_batch);
				checkCudaFatal(cudaGetLastError(), "extractCropCenterKernel");
			}
			else
			{
				extractBatchSquaresOnHost(tomogram.stack, s, geom_ptr, batch_n, cpu_threads, h_rs_batch);
				checkCudaFatal(
						cudaMemcpy(stage.d_rs_batch, h_rs_batch.data(),
						           static_cast<size_t>(batch_n) * static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float),
						           cudaMemcpyHostToDevice),
						"cudaMemcpy(aberrations streaming d_rs_batch)");
				cropCircleInplaceCenteredKernel<<<batch_n, extract_block>>>(
						s, d_crop_mask, d_crop_outside, stage.d_rs_batch);
				checkCudaFatal(cudaGetLastError(), "cropCircleInplaceCenteredKernel");
			}

			if (batch_n < B)
			{
				const size_t slice_elems = static_cast<size_t>(s) * static_cast<size_t>(s);
				checkCudaFatal(
						cudaMemset(stage.d_rs_batch + static_cast<size_t>(batch_n) * slice_elems,
						           0, static_cast<size_t>(B - batch_n) * slice_elems * sizeof(float)),
						"cudaMemset(aberrations rs tail)");
			}

			checkCufftFatal(
					cufftExecR2C(stage.fft_plan, stage.d_rs_batch, stage.d_fs_raw_batch),
					"cufftExecR2C(aberrations)");

			int z_chunks = std::max(1, std::min(32, 256 / std::max(1, gx * gy)));
			if (z_chunks > batch_n) z_chunks = batch_n;
			if (z_chunks < 4 && batch_n >= 32) z_chunks = 4;

			const dim3 grid(gx, gy, z_chunks);
			accumAberrationsKernel<false><<<grid, block2d>>>(
					stage.d_fs_raw_batch,
					d_ref0, d_ref1,
					stage.d_geom_meta, stage.d_ctf_meta,
					d_doseWeights, d_freqWeights, d_xRanges,
					d_symmetrical, d_phaseShift,
					s, sh, gc, batch_n, pix2ang,
					stage.d_accum);
			checkCudaFatal(cudaGetLastError(), "accumAberrationsKernel<TierC>");
		}

		checkCudaFatal(cudaDeviceSynchronize(), "cudaDeviceSynchronize(aberrations)");
		h_aberr.resize(accum_doubles);
		checkCudaFatal(
				cudaMemcpy(h_aberr.data(), stage.d_accum, accum_doubles * sizeof(double), cudaMemcpyDeviceToHost),
				"cudaMemcpy(aberrations D2H)");
		return true;
	}
};

TomoCtfRefineGpuContext::TomoCtfRefineGpuContext()
: impl_(new Impl())
{
}

TomoCtfRefineGpuContext::~TomoCtfRefineGpuContext()
{
	if (impl_ != nullptr)
	{
		impl_->releaseAll();
		delete impl_;
		impl_ = nullptr;
	}
}

void TomoCtfRefineGpuContext::release()
{
	if (impl_ != nullptr)
	{
		impl_->releaseAll();
	}
}

bool TomoCtfRefineGpuContext::isInitialized() const
{
	return impl_ != nullptr && impl_->initialized;
}

bool TomoCtfRefineGpuContext::isTomogramReady() const
{
	return impl_ != nullptr && impl_->initialized && impl_->tomo_ready;
}

bool TomoCtfRefineGpuContext::isStackOnGpu() const
{
	return impl_ != nullptr && impl_->tomo_ready && impl_->stack_on_gpu;
}

CtfRefineCacheTier TomoCtfRefineGpuContext::cacheTier() const
{
	return (impl_ != nullptr && impl_->tomo_ready) ? impl_->cache_tier : CtfRefineCacheTier::None;
}

bool TomoCtfRefineGpuContext::init(
		const std::vector<BufferedImage<fComplex>>& referenceFS,
		const AberrationsCache& aberrationsCache,
		int boxSize,
		int opticsGroupCount,
		bool verbose)
{
	impl_->releaseAll();

	const int s = boxSize;
	const int sh = s / 2 + 1;
	const int gc = opticsGroupCount;

	if (s <= 0 || gc <= 0 || referenceFS.size() < 2)
	{
		return false;
	}
	if (referenceFS[0].xdim != sh || referenceFS[0].ydim != s || referenceFS[0].zdim != s ||
	    referenceFS[1].xdim != sh || referenceFS[1].ydim != s || referenceFS[1].zdim != s)
	{
		if (verbose)
		{
			std::cerr << "WARNING: relion_tomo_refine_ctf GPU: referenceFS dimensions do not match boxSize=" << s
			          << "; falling back to CPU." << std::endl;
		}
		return false;
	}

	if (aberrationsCache.hasSymmetrical)
	{
		if (static_cast<int>(aberrationsCache.symmetrical.size()) < gc) return false;
		for (int g = 0; g < gc; g++)
		{
			if (aberrationsCache.symmetrical[g].xdim != sh || aberrationsCache.symmetrical[g].ydim != s)
			{
				return false;
			}
		}
	}
	if (aberrationsCache.hasAntisymmetrical)
	{
		if (static_cast<int>(aberrationsCache.phaseShift.size()) < gc) return false;
		for (int g = 0; g < gc; g++)
		{
			if (aberrationsCache.phaseShift[g].xdim != sh || aberrationsCache.phaseShift[g].ydim != s)
			{
				return false;
			}
		}
	}

	const size_t ref_elems = static_cast<size_t>(sh) * static_cast<size_t>(s) * static_cast<size_t>(s);
	const size_t ref_bytes = ref_elems * sizeof(cuComplex);
	const size_t plane_elems = static_cast<size_t>(sh) * static_cast<size_t>(s);
	const size_t sym_bytes = aberrationsCache.hasSymmetrical ? (static_cast<size_t>(gc) * plane_elems * sizeof(double)) : 0;
	const size_t anti_bytes = aberrationsCache.hasAntisymmetrical ? (static_cast<size_t>(gc) * plane_elems * sizeof(cuComplex)) : 0;
	const size_t crop_elems = static_cast<size_t>(s) * static_cast<size_t>(s);
	const size_t crop_lut_bytes = crop_elems * (sizeof(double) + sizeof(unsigned char));
	const size_t total_persist = 2 * ref_bytes + sym_bytes + anti_bytes + crop_lut_bytes;

	const size_t free_vram = queryFreeVramBytes();
	if (free_vram == 0 || total_persist > static_cast<size_t>(static_cast<double>(free_vram) * 0.70))
	{
		if (verbose)
		{
			std::cerr << "WARNING: relion_tomo_refine_ctf GPU pre-flight: reference half-maps + aberration caches ("
			          << (total_persist / (1024ULL * 1024ULL)) << " MiB) exceed 70% of free VRAM ("
			          << (free_vram / (1024ULL * 1024ULL)) << " MiB); falling back to CPU." << std::endl;
		}
		return false;
	}

	// Upload BOTH half-set reference volumes strictly separately (d_ref0, d_ref1)
	if (!checkCudaPreflight(cudaMalloc(&impl_->d_ref0, ref_bytes), "cudaMalloc(d_ref0)", verbose) ||
	    !checkCudaPreflight(cudaMalloc(&impl_->d_ref1, ref_bytes), "cudaMalloc(d_ref1)", verbose) ||
	    !checkCudaPreflight(cudaMemcpy(impl_->d_ref0, referenceFS[0].data, ref_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(d_ref0)", verbose) ||
	    !checkCudaPreflight(cudaMemcpy(impl_->d_ref1, referenceFS[1].data, ref_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(d_ref1)", verbose))
	{
		impl_->releaseAll();
		return false;
	}

	// Precompute FP64 circular crop mask LUT once per run
	if (!checkCudaPreflight(cudaMalloc(&impl_->d_crop_mask, crop_elems * sizeof(double)), "cudaMalloc(d_crop_mask)", verbose) ||
	    !checkCudaPreflight(cudaMalloc(&impl_->d_crop_outside, crop_elems * sizeof(unsigned char)), "cudaMalloc(d_crop_outside)", verbose))
	{
		impl_->releaseAll();
		return false;
	}
	{
		const dim3 lut_block(16, 16, 1);
		const dim3 lut_grid((s + 15) / 16, (s + 15) / 16, 1);
		initCropMaskLutKernel<<<lut_grid, lut_block>>>(s, impl_->d_crop_mask, impl_->d_crop_outside);
		if (!checkCudaPreflight(cudaGetLastError(), "initCropMaskLutKernel", verbose) ||
		    !checkCudaPreflight(cudaDeviceSynchronize(), "cudaDeviceSynchronize(initCropMaskLutKernel)", verbose))
		{
			impl_->releaseAll();
			return false;
		}
	}

	if (aberrationsCache.hasSymmetrical)
	{
		if (!checkCudaPreflight(cudaMalloc(&impl_->d_symmetrical, sym_bytes), "cudaMalloc(d_symmetrical)", verbose))
		{
			impl_->releaseAll();
			return false;
		}
		for (int g = 0; g < gc; g++)
		{
			if (!checkCudaPreflight(
					cudaMemcpy(impl_->d_symmetrical + static_cast<size_t>(g) * plane_elems,
					           aberrationsCache.symmetrical[g].data,
					           plane_elems * sizeof(double),
					           cudaMemcpyHostToDevice),
					"cudaMemcpy(d_symmetrical)", verbose))
			{
				impl_->releaseAll();
				return false;
			}
		}
	}

	if (aberrationsCache.hasAntisymmetrical)
	{
		if (!checkCudaPreflight(cudaMalloc(&impl_->d_phaseShift, anti_bytes), "cudaMalloc(d_phaseShift)", verbose))
		{
			impl_->releaseAll();
			return false;
		}
		for (int g = 0; g < gc; g++)
		{
			if (!checkCudaPreflight(
					cudaMemcpy(impl_->d_phaseShift + static_cast<size_t>(g) * plane_elems,
					           aberrationsCache.phaseShift[g].data,
					           plane_elems * sizeof(cuComplex),
					           cudaMemcpyHostToDevice),
					"cudaMemcpy(d_phaseShift)", verbose))
			{
				impl_->releaseAll();
				return false;
			}
		}
	}

	impl_->s = s;
	impl_->sh = sh;
	impl_->gc = gc;
	impl_->initialized = true;
	return true;
}

bool TomoCtfRefineGpuContext::beginTomogram(
		const Tomogram& tomogram,
		const ParticleSet& particleSet,
		const std::vector<ParticleIndex>& tomoParticles,
		const BufferedImage<float>& freqWeights,
		const BufferedImage<float>& doseWeights,
		const BufferedImage<int>& xRanges,
		int f0, int f1,
		int cpu_threads,
		bool need_defocus,
		bool need_scale,
		bool need_aberr,
		bool verbose)
{
	if (!impl_->initialized) return false;
	impl_->releaseTomogram();

	const int s = impl_->s;
	const int sh = impl_->sh;
	const int fc = tomogram.frameCount;
	const int w0 = tomogram.stack.xdim;
	const int h0 = tomogram.stack.ydim;

	if (fc <= 0 || w0 <= 0 || h0 <= 0 || tomogram.stack.zdim < fc) return false;
	if (freqWeights.xdim != sh || freqWeights.ydim != s || freqWeights.zdim < fc) return false;
	if (doseWeights.xdim != sh || doseWeights.ydim != s || doseWeights.zdim < fc) return false;
	if (xRanges.xdim != s || xRanges.ydim < fc) return false;

	const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t wf_bytes = static_cast<size_t>(fc) * plane_sz * sizeof(float);
	const size_t xr_bytes = static_cast<size_t>(fc) * static_cast<size_t>(s) * sizeof(int);
	const size_t aux_bytes = 2 * wf_bytes + xr_bytes;

	const size_t free_before = queryFreeVramBytes();
	if (free_before == 0 || aux_bytes > static_cast<size_t>(static_cast<double>(free_before) * 0.50))
	{
		if (verbose)
		{
			std::cerr << "WARNING: relion_tomo_refine_ctf GPU pre-flight: insufficient VRAM for tomogram weights ("
			          << (aux_bytes / (1024ULL * 1024ULL)) << " MiB); falling back to CPU." << std::endl;
		}
		return false;
	}

	if (!checkCudaPreflight(cudaMalloc(&impl_->d_doseWeights, wf_bytes), "cudaMalloc(d_doseWeights)", verbose) ||
	    !checkCudaPreflight(cudaMalloc(&impl_->d_freqWeights, wf_bytes), "cudaMalloc(d_freqWeights)", verbose) ||
	    !checkCudaPreflight(cudaMalloc(&impl_->d_xRanges, xr_bytes), "cudaMalloc(d_xRanges)", verbose) ||
	    !checkCudaPreflight(cudaMemcpy(impl_->d_doseWeights, doseWeights.data, wf_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(d_doseWeights)", verbose) ||
	    !checkCudaPreflight(cudaMemcpy(impl_->d_freqWeights, freqWeights.data, wf_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(d_freqWeights)", verbose) ||
	    !checkCudaPreflight(cudaMemcpy(impl_->d_xRanges, xRanges.data, xr_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(d_xRanges)", verbose))
	{
		impl_->releaseTomogram();
		return false;
	}

	impl_->tomo_w0 = w0;
	impl_->tomo_h0 = h0;
	impl_->tomo_fc = fc;
	impl_->tomo_ready = true;
	impl_->cache_tier = CtfRefineCacheTier::TierC;

	const int active_stages = (need_defocus ? 1 : 0) + (need_scale ? 1 : 0) + (need_aberr ? 1 : 0);
	const int cache_mode = ctfRefineCacheMode();
	const bool valid_frames = (f0 >= 0 && f0 < fc && f0 <= f1);
	const bool want_cache = valid_frames && !tomoParticles.empty()
	                     && ((cache_mode == 1 && active_stages >= 2) || (cache_mode == 2 && active_stages >= 1));

	size_t max_stage_accum_bytes = 0;
	if (need_defocus) max_stage_accum_bytes = std::max<size_t>(max_stage_accum_bytes, static_cast<size_t>(5) * static_cast<size_t>(fc) * plane_sz * sizeof(double));
	if (need_scale)   max_stage_accum_bytes = std::max<size_t>(max_stage_accum_bytes, static_cast<size_t>(2) * static_cast<size_t>(fc) * sizeof(double));
	if (need_aberr)   max_stage_accum_bytes = std::max<size_t>(max_stage_accum_bytes, static_cast<size_t>(8) * static_cast<size_t>(impl_->gc) * plane_sz * sizeof(double));
	if (max_stage_accum_bytes == 0)
	{
		max_stage_accum_bytes = std::max<size_t>(
				static_cast<size_t>(5) * static_cast<size_t>(fc) * plane_sz * sizeof(double),
				static_cast<size_t>(8) * static_cast<size_t>(impl_->gc) * plane_sz * sizeof(double));
	}

	// Build canonical visible slice list ONCE on host if caching is enabled
	CtfRefineCacheTier planned_tier = CtfRefineCacheTier::TierC;
	size_t planned_cache_bytes = 0;
	std::vector<int> h_order_by_frame;

	const size_t free_after_aux = queryFreeVramBytes();
	const size_t free_vram_after_accum = (free_after_aux > max_stage_accum_bytes)
			? (free_after_aux - max_stage_accum_bytes) : 0;

	if (want_cache)
	{
		buildCanonicalSlices(tomogram, particleSet, tomoParticles, s, impl_->gc, f0, f1, cpu_threads, impl_->h_canon);
		const int N = static_cast<int>(impl_->h_canon.size());
		impl_->cache_f0 = f0;
		impl_->cache_f1 = f1;
		impl_->cache_n = N;

		if (N > 0)
		{
			h_order_by_frame.resize(static_cast<size_t>(N));
			std::iota(h_order_by_frame.begin(), h_order_by_frame.end(), 0);
			std::stable_sort(h_order_by_frame.begin(), h_order_by_frame.end(),
					[this](int a, int b) {
						return impl_->h_canon[a].geom.frame < impl_->h_canon[b].geom.frame;
					});

			const size_t one_cache_bytes = static_cast<size_t>(N) * plane_sz * sizeof(cuComplex);
			const size_t half_budget = static_cast<size_t>(static_cast<double>(free_vram_after_accum) * 0.50);
			const size_t meta_a_bytes = static_cast<size_t>(N) * (sizeof(int) + sizeof(GpuCtfOnlyMeta));
			const size_t meta_b_bytes = meta_a_bytes + static_cast<size_t>(N) * sizeof(SliceGeomMeta);

			// Tier A: 2 * N * sh * s * sizeof(cuComplex) <= 0.50 * free_vram_after_accum
			if (one_cache_bytes <= half_budget / 2 &&
			    2 * one_cache_bytes + meta_a_bytes < static_cast<size_t>(static_cast<double>(free_vram_after_accum) * 0.85))
			{
				planned_tier = CtfRefineCacheTier::TierA;
				planned_cache_bytes = 2 * one_cache_bytes + meta_a_bytes;
			}
			// Tier B: N * sh * s * sizeof(cuComplex) <= 0.50 * free_vram_after_accum
			else if (one_cache_bytes <= half_budget &&
			         one_cache_bytes + meta_b_bytes < static_cast<size_t>(static_cast<double>(free_vram_after_accum) * 0.85))
			{
				planned_tier = CtfRefineCacheTier::TierB;
				planned_cache_bytes = one_cache_bytes + meta_b_bytes;
			}
			else
			{
				planned_tier = CtfRefineCacheTier::TierC;
				impl_->h_canon.clear();
				impl_->h_canon.shrink_to_fit();
				impl_->cache_n = 0;
			}
		}
	}

	// Upload tomogram.stack (FP32) if it fits within 60% of live free VRAM WITHOUT
	// squeezing out the planned Tier A/B slice cache or stage accumulators.
	const size_t stack_bytes = static_cast<size_t>(fc) * static_cast<size_t>(w0) * static_cast<size_t>(h0) * sizeof(float);
	const size_t est_min_batch = 32ULL * (static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float) * 3
			+ plane_sz * sizeof(cuComplex));
	const size_t reserve_headroom = max_stage_accum_bytes + planned_cache_bytes + est_min_batch + (128ULL * 1024ULL * 1024ULL);

	impl_->stack_on_gpu = false;
	if (stack_bytes <= static_cast<size_t>(static_cast<double>(free_after_aux) * 0.60) &&
	    free_after_aux > stack_bytes + reserve_headroom)
	{
		if (cudaMalloc(&impl_->d_tomo_stack, stack_bytes) == cudaSuccess)
		{
			if (cudaMemcpy(impl_->d_tomo_stack, tomogram.stack.data, stack_bytes, cudaMemcpyHostToDevice) == cudaSuccess)
			{
				impl_->stack_on_gpu = true;
			}
			else
			{
				cudaGetLastError();
				safeCudaFree(impl_->d_tomo_stack);
			}
		}
		else
		{
			cudaGetLastError();
		}
	}

	// Allocate and populate Tier A or Tier B per-tomogram Fourier slice cache
	if (planned_tier == CtfRefineCacheTier::TierA || planned_tier == CtfRefineCacheTier::TierB)
	{
		const int N = impl_->cache_n;
		const size_t one_cache_bytes = static_cast<size_t>(N) * plane_sz * sizeof(cuComplex);
		CtfRefineCacheTier target_tier = planned_tier;

		// Try Tier A, then downgrade cleanly to Tier B, then Tier C if any allocation fails
		while (target_tier == CtfRefineCacheTier::TierA || target_tier == CtfRefineCacheTier::TierB)
		{
			const bool is_tier_a = (target_tier == CtfRefineCacheTier::TierA);

			bool alloc_ok = (cudaMalloc(&impl_->d_order_by_frame, static_cast<size_t>(N) * sizeof(int)) == cudaSuccess)
			             && (cudaMalloc(&impl_->d_ctf_meta, static_cast<size_t>(N) * sizeof(GpuCtfOnlyMeta)) == cudaSuccess)
			             && (cudaMalloc(&impl_->d_zobs_cache, one_cache_bytes) == cudaSuccess);
			if (alloc_ok)
			{
				if (is_tier_a)
				{
					alloc_ok = (cudaMalloc(&impl_->d_prd_cache, one_cache_bytes) == cudaSuccess);
				}
				else
				{
					alloc_ok = (cudaMalloc(&impl_->d_geom_meta, static_cast<size_t>(N) * sizeof(SliceGeomMeta)) == cudaSuccess);
				}
			}

			CacheBuildBuffers build;
			if (alloc_ok)
			{
				alloc_ok = build.allocatePreflight(s, sh, N, is_tier_a);
			}

			if (!alloc_ok)
			{
				cudaGetLastError();
				build.release();
				safeCudaFree(impl_->d_prd_cache);
				safeCudaFree(impl_->d_zobs_cache);
				safeCudaFree(impl_->d_geom_meta);
				safeCudaFree(impl_->d_ctf_meta);
				safeCudaFree(impl_->d_order_by_frame);
				target_tier = is_tier_a ? CtfRefineCacheTier::TierB : CtfRefineCacheTier::TierC;
				continue;
			}

			// Upload d_order_by_frame and prepare host geometry array
			checkCudaFatal(
					cudaMemcpy(impl_->d_order_by_frame, h_order_by_frame.data(),
					           static_cast<size_t>(N) * sizeof(int), cudaMemcpyHostToDevice),
					"cudaMemcpy(d_order_by_frame)");

			std::vector<SliceGeomMeta> h_geom(static_cast<size_t>(N));
			for (int i = 0; i < N; i++)
			{
				h_geom[i] = impl_->h_canon[i].geom;
			}
			if (!is_tier_a)
			{
				checkCudaFatal(
						cudaMemcpy(impl_->d_geom_meta, h_geom.data(),
						           static_cast<size_t>(N) * sizeof(SliceGeomMeta), cudaMemcpyHostToDevice),
						"cudaMemcpy(TierB d_geom_meta)");
			}

			const int B = build.batch_cap;
			std::vector<float> h_rs_batch;
			const dim3 extract_block(32, 8, 1);
			const dim3 block2d(16, 16, 1);
			const int gx = (sh + 15) / 16;
			const int gy = (s + 15) / 16;

			for (int offset = 0; offset < N; offset += B)
			{
				const int batch_n = std::min(B, N - offset);
				const SliceGeomMeta* geom_host_ptr = h_geom.data() + offset;
				const SliceGeomMeta* geom_dev_ptr = nullptr;

				if (is_tier_a)
				{
					checkCudaFatal(
							cudaMemcpy(build.d_geom_batch, geom_host_ptr,
							           static_cast<size_t>(batch_n) * sizeof(SliceGeomMeta), cudaMemcpyHostToDevice),
							"cudaMemcpy(cache build d_geom_batch)");
					geom_dev_ptr = build.d_geom_batch;
				}
				else
				{
					geom_dev_ptr = impl_->d_geom_meta + offset;
				}

				if (impl_->stack_on_gpu)
				{
					extractCropCenterKernel<<<batch_n, extract_block>>>(
							impl_->d_tomo_stack, w0, h0, s,
							geom_dev_ptr, impl_->d_crop_mask, impl_->d_crop_outside, build.d_rs_batch);
					checkCudaFatal(cudaGetLastError(), "extractCropCenterKernel(cache build)");
				}
				else
				{
					extractBatchSquaresOnHost(tomogram.stack, s, geom_host_ptr, batch_n, cpu_threads, h_rs_batch);
					checkCudaFatal(
							cudaMemcpy(build.d_rs_batch, h_rs_batch.data(),
							           static_cast<size_t>(batch_n) * static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float),
							           cudaMemcpyHostToDevice),
							"cudaMemcpy(cache build streaming d_rs_batch)");
					cropCircleInplaceCenteredKernel<<<batch_n, extract_block>>>(
							s, impl_->d_crop_mask, impl_->d_crop_outside, build.d_rs_batch);
					checkCudaFatal(cudaGetLastError(), "cropCircleInplaceCenteredKernel(cache build)");
				}

				if (batch_n < B)
				{
					const size_t slice_elems = static_cast<size_t>(s) * static_cast<size_t>(s);
					checkCudaFatal(
							cudaMemset(build.d_rs_batch + static_cast<size_t>(batch_n) * slice_elems,
							           0, static_cast<size_t>(B - batch_n) * slice_elems * sizeof(float)),
							"cudaMemset(cache build rs tail)");
				}

				checkCufftFatal(
						cufftExecR2C(build.fft_plan, build.d_rs_batch, build.d_fs_raw_batch),
						"cufftExecR2C(cache build)");

				const dim3 pop_grid(gx, gy, batch_n);
				if (is_tier_a)
				{
					populateSliceCacheKernel<true><<<pop_grid, block2d>>>(
							build.d_fs_raw_batch,
							impl_->d_ref0, impl_->d_ref1,
							geom_dev_ptr, impl_->d_doseWeights,
							s, sh, offset, batch_n,
							impl_->d_zobs_cache, impl_->d_prd_cache);
					checkCudaFatal(cudaGetLastError(), "populateSliceCacheKernel<TierA>");
				}
				else
				{
					populateSliceCacheKernel<false><<<pop_grid, block2d>>>(
							build.d_fs_raw_batch,
							impl_->d_ref0, impl_->d_ref1,
							geom_dev_ptr, impl_->d_doseWeights,
							s, sh, offset, batch_n,
							impl_->d_zobs_cache, nullptr);
					checkCudaFatal(cudaGetLastError(), "populateSliceCacheKernel<TierB>");
				}
			}

			checkCudaFatal(cudaDeviceSynchronize(), "cudaDeviceSynchronize(cache build)");
			build.release();

			// Under Tier A/B (non-self-check mode), tomogram.stack is no longer needed on GPU;
			// releasing it returns VRAM headroom for stage accumulators.
			if (cache_mode != 2 && impl_->stack_on_gpu)
			{
				safeCudaFree(impl_->d_tomo_stack);
				impl_->stack_on_gpu = false;
			}

			impl_->cache_tier = target_tier;
			break;
		}

		if (impl_->cache_tier == CtfRefineCacheTier::TierC)
		{
			impl_->h_canon.clear();
			impl_->h_canon.shrink_to_fit();
			impl_->cache_n = 0;
		}
	}

	if (verbose && want_cache)
	{
		const size_t used_cache_bytes =
				(impl_->cache_tier == CtfRefineCacheTier::TierA)
						? (2ULL * static_cast<size_t>(impl_->cache_n) * plane_sz * sizeof(cuComplex))
				: (impl_->cache_tier == CtfRefineCacheTier::TierB)
						? (static_cast<size_t>(impl_->cache_n) * plane_sz * sizeof(cuComplex))
						: 0ULL;
		std::cout << " + relion_tomo_refine_ctf GPU slice cache: " << cacheTierName(impl_->cache_tier)
		          << " (N=" << impl_->cache_n
		          << ", " << (used_cache_bytes / (1024ULL * 1024ULL)) << " MiB)" << std::endl;
	}

	return true;
}

void TomoCtfRefineGpuContext::endTomogram()
{
	if (impl_ != nullptr)
	{
		impl_->releaseTomogram();
	}
}

bool TomoCtfRefineGpuContext::accumulateDefocus(
		const Tomogram& tomogram,
		const ParticleSet& particleSet,
		const std::vector<ParticleIndex>& tomoParticles,
		int f0, int f1,
		int cpu_threads,
		BufferedImage<aberration::EvenData>& evenData,
		bool verbose)
{
	if (!isTomogramReady()) return false;

	const int s = impl_->s;
	const int sh = impl_->sh;
	const int fc = impl_->tomo_fc;
	const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t total_even_plane = static_cast<size_t>(fc) * plane_sz;

	const bool use_cache = (impl_->cache_tier == CtfRefineCacheTier::TierA ||
	                        impl_->cache_tier == CtfRefineCacheTier::TierB)
	                    && (f0 == impl_->cache_f0 && f1 == impl_->cache_f1);

	std::vector<double> h_even;
	if (use_cache)
	{
		if (!impl_->runDefocusCached(tomogram, cpu_threads, h_even, verbose))
		{
			return false;
		}
		if (ctfRefineCacheMode() == 2)
		{
			std::vector<double> h_ref;
			if (!impl_->runDefocusUncached(tomogram, particleSet, tomoParticles, f0, f1, cpu_threads, h_ref, verbose))
			{
				REPORT_ERROR("relion_tomo_refine_ctf GPU cache self-check (defocus): uncached GPU accumulator failed pre-flight.");
			}
			double max_rel = 0.0;
			verifyDefocusCacheParity(h_even, h_ref, total_even_plane, kCacheSelfCheckTol, max_rel);
			if (verbose)
			{
				std::cout << " + relion_tomo_refine_ctf GPU cache self-check PASSED (defocus, "
				          << cacheTierName(impl_->cache_tier) << ", max_rel_err=" << max_rel << ")" << std::endl;
			}
		}
	}
	else
	{
		if (!impl_->runDefocusUncached(tomogram, particleSet, tomoParticles, f0, f1, cpu_threads, h_even, verbose))
		{
			return false;
		}
	}

	const double* pAxx = h_even.data();
	const double* pAxy = h_even.data() + total_even_plane;
	const double* pAyy = h_even.data() + 2 * total_even_plane;
	const double* pbx  = h_even.data() + 3 * total_even_plane;
	const double* pby  = h_even.data() + 4 * total_even_plane;

	for (int f = 0; f < fc; f++)
	{
		const size_t f_off = static_cast<size_t>(f) * plane_sz;
		for (int y = 0; y < s; y++)
		{
			const size_t row_off = f_off + static_cast<size_t>(y) * static_cast<size_t>(sh);
			for (int x = 0; x < sh; x++)
			{
				const size_t idx = row_off + static_cast<size_t>(x);
				aberration::EvenData& dst = evenData(x, y, f);
				dst.Axx += pAxx[idx];
				dst.Axy += pAxy[idx];
				dst.Ayy += pAyy[idx];
				dst.bx  += pbx[idx];
				dst.by  += pby[idx];
			}
		}
	}

	return true;
}

bool TomoCtfRefineGpuContext::accumulateScale(
		const Tomogram& tomogram,
		const ParticleSet& particleSet,
		const std::vector<ParticleIndex>& tomoParticles,
		int f0, int f1,
		int cpu_threads,
		std::vector<double>& sum_prdObs_f,
		std::vector<double>& sum_prdSqr_f,
		bool verbose)
{
	if (!isTomogramReady()) return false;

	const int fc = impl_->tomo_fc;
	const bool use_cache = (impl_->cache_tier == CtfRefineCacheTier::TierA ||
	                        impl_->cache_tier == CtfRefineCacheTier::TierB)
	                    && (f0 == impl_->cache_f0 && f1 == impl_->cache_f1);

	std::vector<double> h_sums;
	if (use_cache)
	{
		if (!impl_->runScaleCached(tomogram, cpu_threads, h_sums, verbose))
		{
			return false;
		}
		if (ctfRefineCacheMode() == 2)
		{
			std::vector<double> h_ref;
			if (!impl_->runScaleUncached(tomogram, particleSet, tomoParticles, f0, f1, cpu_threads, h_ref, verbose))
			{
				REPORT_ERROR("relion_tomo_refine_ctf GPU cache self-check (scale): uncached GPU accumulator failed pre-flight.");
			}
			double max_rel = 0.0;
			verifyScaleCacheParity(h_sums, h_ref, static_cast<size_t>(fc), kCacheSelfCheckTol, max_rel);
			if (verbose)
			{
				std::cout << " + relion_tomo_refine_ctf GPU cache self-check PASSED (scale, "
				          << cacheTierName(impl_->cache_tier) << ", max_rel_err=" << max_rel << ")" << std::endl;
			}
		}
	}
	else
	{
		if (!impl_->runScaleUncached(tomogram, particleSet, tomoParticles, f0, f1, cpu_threads, h_sums, verbose))
		{
			return false;
		}
	}

	for (int f = 0; f < fc; f++)
	{
		sum_prdObs_f[f] += h_sums[f];
		sum_prdSqr_f[f] += h_sums[fc + f];
	}

	return true;
}

bool TomoCtfRefineGpuContext::accumulateAberrations(
		const Tomogram& tomogram,
		const ParticleSet& particleSet,
		const std::vector<ParticleIndex>& tomoParticles,
		int f0, int f1,
		int cpu_threads,
		std::vector<BufferedImage<aberration::EvenData>>& evenData_perGroup,
		std::vector<BufferedImage<aberration::OddData>>& oddData_perGroup,
		bool verbose)
{
	if (!isTomogramReady()) return false;

	const int s = impl_->s;
	const int sh = impl_->sh;
	const int gc = impl_->gc;
	const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t total_g_plane = static_cast<size_t>(gc) * plane_sz;

	const bool use_cache = (impl_->cache_tier == CtfRefineCacheTier::TierA ||
	                        impl_->cache_tier == CtfRefineCacheTier::TierB)
	                    && (f0 == impl_->cache_f0 && f1 == impl_->cache_f1);

	std::vector<double> h_aberr;
	if (use_cache)
	{
		if (!impl_->runAberrationsCached(tomogram, cpu_threads, h_aberr, verbose))
		{
			return false;
		}
		if (ctfRefineCacheMode() == 2)
		{
			std::vector<double> h_ref;
			if (!impl_->runAberrationsUncached(tomogram, particleSet, tomoParticles, f0, f1, cpu_threads, h_ref, verbose))
			{
				REPORT_ERROR("relion_tomo_refine_ctf GPU cache self-check (aberrations): uncached GPU accumulator failed pre-flight.");
			}
			double max_rel = 0.0;
			verifyAberrationsCacheParity(h_aberr, h_ref, total_g_plane, kCacheSelfCheckTol, max_rel);
			if (verbose)
			{
				std::cout << " + relion_tomo_refine_ctf GPU cache self-check PASSED (aberrations, "
				          << cacheTierName(impl_->cache_tier) << ", max_rel_err=" << max_rel << ")" << std::endl;
			}
		}
	}
	else
	{
		if (!impl_->runAberrationsUncached(tomogram, particleSet, tomoParticles, f0, f1, cpu_threads, h_aberr, verbose))
		{
			return false;
		}
	}

	const double* pAxx = h_aberr.data();
	const double* pAxy = h_aberr.data() + total_g_plane;
	const double* pAyy = h_aberr.data() + 2 * total_g_plane;
	const double* pbx  = h_aberr.data() + 3 * total_g_plane;
	const double* pby  = h_aberr.data() + 4 * total_g_plane;
	const double* poa  = h_aberr.data() + 5 * total_g_plane;
	const double* pobr = h_aberr.data() + 6 * total_g_plane;
	const double* pobi = h_aberr.data() + 7 * total_g_plane;

	for (int g = 0; g < gc; g++)
	{
		const size_t g_off = static_cast<size_t>(g) * plane_sz;
		for (int y = 0; y < s; y++)
		{
			const size_t row_off = g_off + static_cast<size_t>(y) * static_cast<size_t>(sh);
			for (int x = 0; x < sh; x++)
			{
				const size_t idx = row_off + static_cast<size_t>(x);
				aberration::EvenData& ed = evenData_perGroup[g](x, y);
				ed.Axx += pAxx[idx];
				ed.Axy += pAxy[idx];
				ed.Ayy += pAyy[idx];
				ed.bx  += pbx[idx];
				ed.by  += pby[idx];

				aberration::OddData& od = oddData_perGroup[g](x, y);
				od.a      += poa[idx];
				od.b.real += pobr[idx];
				od.b.imag += pobi[idx];
			}
		}
	}

	return true;
}

} // namespace relion_tomo

#endif // _CUDA_ENABLED
