#include "tomo_align_gpu.h"

#ifdef _CUDA_ENABLED

#include <cuda_runtime.h>
#include <cufft.h>
#ifdef RELION_A2_BATCH_ENABLED
#include <cublas_v2.h>
#endif
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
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
#include <src/jaz/tomography/reference_map.h>
#include <src/jaz/tomography/tomogram.h>
#include <src/jaz/util/log.h>

static_assert(sizeof(fComplex) == sizeof(cuComplex), "fComplex must match cuComplex layout");

namespace relion_tomo
{

namespace
{

constexpr double kPi = 3.14159265358979323846;

inline bool checkCudaPreFlight(cudaError_t err, const char* what, bool verbose)
{
	if (err == cudaSuccess) return true;
	cudaGetLastError();
	if (verbose)
	{
		std::cerr << "WARNING: relion_tomo_align GPU: " << what
		          << " failed (" << cudaGetErrorString(err) << "); falling back to CPU." << std::endl;
	}
	return false;
}

inline void requireCudaRuntime(cudaError_t err, const char* what)
{
	if (err != cudaSuccess)
	{
		REPORT_ERROR_STR("relion_tomo_align GPU fatal error in " << what
				<< ": " << cudaGetErrorString(err));
	}
}

inline void requireCufftRuntime(cufftResult res, const char* what)
{
	if (res != CUFFT_SUCCESS)
	{
		REPORT_ERROR_STR("relion_tomo_align GPU fatal cuFFT error in " << what
				<< ": status " << static_cast<int>(res));
	}
}

#ifdef RELION_A2_BATCH_ENABLED
inline void requireCublasRuntime(cublasStatus_t st, const char* what)
{
	if (st != CUBLAS_STATUS_SUCCESS)
	{
		REPORT_ERROR_STR("relion_tomo_align GPU fatal cuBLAS error in " << what
				<< ": status " << static_cast<int>(st));
	}
}
#endif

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

__device__ inline double warpReduceSumDouble(double val)
{
	for (int offset = 16; offset > 0; offset >>= 1)
	{
		val += __shfl_down_sync(0xffffffffu, val, offset);
	}
	return val;
}

// =============================================================================
// Phase A: GPU computeCroppedCCs Data Structures & Kernels
// =============================================================================

struct AlignCcSliceMeta
{
	int p;
	int ft;
	int frame;
	int origin_x;
	int origin_y;
	int hs;
	int og;
	int hasMag;

	double posInNew_x;
	double posInNew_y;

	// Upper 3x2 of projTransp = (projCut * particleToTomo)^T (columns 0..1 map (xd, yd, 0) -> (pw.x, pw.y, pw.z))
	double pt00, pt01;
	double pt10, pt11;
	double pt20, pt21;

	// Analytical CTF::draw parameters
	double K1, K2, K3, K4, K5;
	double Axx, Axy, Ayy;
	double dose, scale;
	double m00, m01, m10, m11;
};

__global__ void alignExtractAndCropCenterKernel(
		const float* __restrict__ d_tomo_stack,
		int w0, int h0,
		int s,
		const AlignCcSliceMeta* __restrict__ d_meta,
		float* __restrict__ d_rs_batch)
{
	const int k = blockIdx.x;
	const int tid = threadIdx.x;
	const AlignCcSliceMeta m = d_meta[k];

	const int half_s = s / 2;
	const double mx = static_cast<double>(half_s);
	const double my = static_cast<double>(half_s);
	const double crop_rad = mx;
	const double falloff = 5.0; // EDGE_FALLOFF

	const size_t frame_off = static_cast<size_t>(m.frame) * static_cast<size_t>(w0) * static_cast<size_t>(h0);
	const size_t out_off = static_cast<size_t>(k) * static_cast<size_t>(s) * static_cast<size_t>(s);
	const int n_pix = s * s;

	double local_sum = 0.0;
	int local_cnt = 0;

	for (int idx = tid; idx < n_pix; idx += blockDim.x)
	{
		const int y_out = idx / s;
		const int x_out = idx - y_out * s;
		const int x_in = (x_out + half_s) % s;
		const int y_in = (y_out + half_s) % s;

		int sx = x_in + m.origin_x;
		int sy = y_in + m.origin_y;
		if (sx < 0) sx = 0;
		else if (sx >= w0) sx = w0 - 1;
		if (sy < 0) sy = 0;
		else if (sy >= h0) sy = h0 - 1;

		const float val = d_tomo_stack[frame_off + static_cast<size_t>(sy) * static_cast<size_t>(w0) + static_cast<size_t>(sx)];
		d_rs_batch[out_off + static_cast<size_t>(idx)] = val;

		const double dx = static_cast<double>(x_in) - mx;
		const double dy = static_cast<double>(y_in) - my;
		const double r = sqrt(dx * dx + dy * dy);
		if (r > crop_rad)
		{
			local_sum += static_cast<double>(val);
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
		const int y_out = idx / s;
		const int x_out = idx - y_out * s;
		const int x_in = (x_out + half_s) % s;
		const int y_in = (y_out + half_s) % s;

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

__global__ void alignCropCircleInplaceCenteredKernel(
		int s,
		float* __restrict__ d_rs_batch)
{
	const int k = blockIdx.x;
	const int tid = threadIdx.x;

	const int half_s = s / 2;
	const double mx = static_cast<double>(half_s);
	const double my = static_cast<double>(half_s);
	const double crop_rad = mx;
	const double falloff = 5.0; // EDGE_FALLOFF

	const size_t out_off = static_cast<size_t>(k) * static_cast<size_t>(s) * static_cast<size_t>(s);
	const int n_pix = s * s;

	double local_sum = 0.0;
	int local_cnt = 0;

	for (int idx = tid; idx < n_pix; idx += blockDim.x)
	{
		const int y_out = idx / s;
		const int x_out = idx - y_out * s;
		const int x_in = (x_out + half_s) % s;
		const int y_in = (y_out + half_s) % s;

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
		const int y_out = idx / s;
		const int x_out = idx - y_out * s;
		const int x_in = (x_out + half_s) % s;
		const int y_in = (y_out + half_s) % s;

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

__device__ inline cuComplex linearXYZFftwHalfComplex(
		const cuComplex* __restrict__ vol,
		int sh, int s,
		double xSgn, double ySgn, double zSgn)
{
	double xd, yd, zd;
	bool conj_flag;

	if (xSgn > 0.0)
	{
		xd = xSgn;
		yd = ySgn;
		zd = zSgn;
		conj_flag = false;
	}
	else
	{
		xd = -xSgn;
		yd = -ySgn;
		zd = -zSgn;
		conj_flag = true;
	}

	if (yd < 0.0) yd += static_cast<double>(s);
	if (zd < 0.0) zd += static_cast<double>(s);

	int x0 = static_cast<int>(xd);
	int y0 = static_cast<int>(yd);
	int z0 = static_cast<int>(zd);

	const double xf = xd - static_cast<double>(x0);
	const double yf = yd - static_cast<double>(y0);
	const double zf = zd - static_cast<double>(z0);

	if (x0 >= sh) x0 = sh - 1;
	int x1 = x0 + 1;
	if (x1 >= sh) x1 = (sh >= 2) ? (sh - 2) : 0;

	if (y0 < 0) y0 = 0;
	else if (y0 >= s) y0 = s - 1;
	const int y1 = (y0 + 1) % s;

	if (z0 < 0) z0 = 0;
	else if (z0 >= s) z0 = s - 1;
	const int z1 = (z0 + 1) % s;

	const size_t s00 = (static_cast<size_t>(z0) * static_cast<size_t>(s) + static_cast<size_t>(y0)) * static_cast<size_t>(sh);
	const size_t s10 = (static_cast<size_t>(z0) * static_cast<size_t>(s) + static_cast<size_t>(y1)) * static_cast<size_t>(sh);
	const size_t s01 = (static_cast<size_t>(z1) * static_cast<size_t>(s) + static_cast<size_t>(y0)) * static_cast<size_t>(sh);
	const size_t s11 = (static_cast<size_t>(z1) * static_cast<size_t>(s) + static_cast<size_t>(y1)) * static_cast<size_t>(sh);

	const cuComplex c000 = vol[s00 + x0];
	const cuComplex c100 = vol[s00 + x1];
	const cuComplex c010 = vol[s10 + x0];
	const cuComplex c110 = vol[s10 + x1];
	const cuComplex c001 = vol[s01 + x0];
	const cuComplex c101 = vol[s01 + x1];
	const cuComplex c011 = vol[s11 + x0];
	const cuComplex c111 = vol[s11 + x1];

	const double omx = 1.0 - xf;
	const double omy = 1.0 - yf;
	const double omz = 1.0 - zf;

	const double r00 = omx * static_cast<double>(c000.x) + xf * static_cast<double>(c100.x);
	const double i00 = omx * static_cast<double>(c000.y) + xf * static_cast<double>(c100.y);
	const double r10 = omx * static_cast<double>(c010.x) + xf * static_cast<double>(c110.x);
	const double i10 = omx * static_cast<double>(c010.y) + xf * static_cast<double>(c110.y);
	const double r01 = omx * static_cast<double>(c001.x) + xf * static_cast<double>(c101.x);
	const double i01 = omx * static_cast<double>(c001.y) + xf * static_cast<double>(c101.y);
	const double r11 = omx * static_cast<double>(c011.x) + xf * static_cast<double>(c111.x);
	const double i11 = omx * static_cast<double>(c011.y) + xf * static_cast<double>(c111.y);

	const double r_0 = omy * r00 + yf * r10;
	const double i_0 = omy * i00 + yf * i10;
	const double r_1 = omy * r01 + yf * r11;
	const double i_1 = omy * i01 + yf * i11;

	const double vr = omz * r_0 + zf * r_1;
	const double vi = omz * i_0 + zf * i_1;

	return make_cuComplex(
			static_cast<float>(vr),
			static_cast<float>(conj_flag ? -vi : vi));
}

// Fused Kernel 2:
// FFT::Both 1/s + FP64 Fourier phase shift + 3D trilinear forwardProjectWithinRange
// (strictly selecting d_ref0 or d_ref1) + analytical CTF::draw + antisymmetrical aberrations +
// doseWeights + freqWeights cross-correlation + exact Padding::padCorner2D_half.
__global__ void alignPostFftCcKernel(
		const cuComplex* __restrict__ d_fs_raw,
		const cuComplex* __restrict__ d_ref0,
		const cuComplex* __restrict__ d_ref1,
		const float* __restrict__ d_freqWeights,
		const float* __restrict__ d_doseWeights,
		const int* __restrict__ d_xRanges,
		const double* __restrict__ d_symmetrical,
		const cuComplex* __restrict__ d_phaseShift,
		const AlignCcSliceMeta* __restrict__ d_meta,
		int s, int sh,
		int s_act, int sh_act,
		double pixelSize,
		float ccScale,
		cuComplex* __restrict__ d_cc_fs_padded)
{
	const int x_out = blockIdx.x * blockDim.x + threadIdx.x;
	const int y_out = blockIdx.y * blockDim.y + threadIdx.y;
	const int k = blockIdx.z;

	if (x_out >= sh_act || y_out >= s_act) return;

	const size_t dst_idx = (static_cast<size_t>(k) * static_cast<size_t>(s_act) + static_cast<size_t>(y_out))
	                     * static_cast<size_t>(sh_act) + static_cast<size_t>(x_out);

	// Exact Padding::padCorner2D_half(ccFS, sh_act, s_act) domain check
	const int y1 = (y_out < s_act / 2) ? y_out : (y_out - s_act);
	if (x_out >= sh / 2 || y1 >= s / 2 || y1 < -s / 2)
	{
		d_cc_fs_padded[dst_idx] = make_cuComplex(0.0f, 0.0f);
		return;
	}

	const int x0 = x_out;
	const int y0 = (y1 < 0) ? (y1 + s) : y1;

	// DC component is explicitly zeroed in Prediction::computeCroppedCCs
	if (x0 == 0 && y0 == 0)
	{
		d_cc_fs_padded[dst_idx] = make_cuComplex(0.0f, 0.0f);
		return;
	}

	const AlignCcSliceMeta m = d_meta[k];
	const int xrng = d_xRanges[static_cast<size_t>(m.frame) * static_cast<size_t>(s) + static_cast<size_t>(y0)];
	if (x0 >= xrng)
	{
		d_cc_fs_padded[dst_idx] = make_cuComplex(0.0f, 0.0f);
		return;
	}

	// 1. Read raw R2C FFT output and apply FFT::Both normalization (1 / s)
	const size_t raw_idx = (static_cast<size_t>(k) * static_cast<size_t>(s) + static_cast<size_t>(y0))
	                     * static_cast<size_t>(sh) + static_cast<size_t>(x0);
	cuComplex obs = d_fs_raw[raw_idx];
	const float inv_s = 1.0f / static_cast<float>(s);
	obs.x *= inv_s;
	obs.y *= inv_s;

	// 2. Separable FP64 Fourier phase shift (NewStackHelper::shiftStack, centered = true)
	const int w_shift = (sh - 1) * 2;
	const double tx = m.posInNew_x - static_cast<double>(w_shift / 2);
	const double ty = m.posInNew_y - static_cast<double>(s / 2);
	const double mx = 2.0 * kPi * tx / static_cast<double>(w_shift);
	const double my = 2.0 * kPi * ty / static_cast<double>(s);
	const double yy_s = (y0 < s / 2) ? static_cast<double>(y0) : static_cast<double>(y0 - s);
	const double phi = mx * static_cast<double>(x0) + my * yy_s;
	double sp, cp;
	sincos(phi, &sp, &cp);
	{
		const float zr = static_cast<float>(cp);
		const float zi = static_cast<float>(sp);
		const float vr = zr * obs.x - zi * obs.y;
		const float vi = zr * obs.y + zi * obs.x;
		obs.x = vr;
		obs.y = vi;
	}

	// 3. 3D trilinear forward projection from strictly isolated gold-standard half-set reference
	const cuComplex* d_ref = (m.hs == 0) ? d_ref0 : d_ref1;
	const double xd = static_cast<double>(x0);
	const double yd = (y0 >= s / 2) ? static_cast<double>(y0 - s) : static_cast<double>(y0);
	const double pw_x = m.pt00 * xd + m.pt01 * yd;
	const double pw_y = m.pt10 * xd + m.pt11 * yd;
	const double pw_z = m.pt20 * xd + m.pt21 * yd;
	cuComplex pred = linearXYZFftwHalfComplex(d_ref, sh, s, pw_x, pw_y, pw_z);

	// 4. Exact analytical CTF::draw (CtfScaled)
	const double xs = static_cast<double>(s) * pixelSize;
	double xx = static_cast<double>(x0) / xs;
	double yy = yy_s / xs;
	if (m.hasMag)
	{
		const double xd_m = m.m00 * xx + m.m01 * yy;
		const double yd_m = m.m10 * xx + m.m11 * yy;
		xx = xd_m;
		yy = yd_m;
	}
	const double u2 = xx * xx + yy * yy;
	const double u4 = u2 * u2;
	double gamma_off = 0.0;
	if (d_symmetrical != nullptr)
	{
		const size_t og_off = (static_cast<size_t>(m.og) * static_cast<size_t>(s) + static_cast<size_t>(y0))
		                    * static_cast<size_t>(sh) + static_cast<size_t>(x0);
		gamma_off = d_symmetrical[og_off];
	}
	const double gamma = m.K1 * (m.Axx * xx * xx + 2.0 * m.Axy * xx * yy + m.Ayy * yy * yy)
	                   + m.K2 * u4 - m.K5 - m.K3 + gamma_off;
	double ctf_val = -sin(gamma);
	if (m.dose >= 0.0)
	{
		const double d0 = 0.245 * pow(u2, -0.8325) + 2.81;
		ctf_val *= exp(-0.5 * m.dose / d0);
	}
	else if (m.K4 != 0.0)
	{
		ctf_val *= exp(m.K4 * u2);
	}
	ctf_val *= m.scale;
	if (fabs(ctf_val) < 1e-8)
	{
		ctf_val = ((ctf_val >= 0.0) ? 1.0 : -1.0) * 1e-8;
	}
	const float ctf_f = static_cast<float>(ctf_val);
	pred.x *= ctf_f;
	pred.y *= ctf_f;

	// 5. Antisymmetrical aberrations (matches prediction *= phaseShift[og],
	//    algebraically identical to correctObservations on obs before obs * conj(pred))
	if (d_phaseShift != nullptr)
	{
		const size_t og_off = (static_cast<size_t>(m.og) * static_cast<size_t>(s) + static_cast<size_t>(y0))
		                    * static_cast<size_t>(sh) + static_cast<size_t>(x0);
		const cuComplex r = d_phaseShift[og_off];
		const float pr = pred.x * r.x - pred.y * r.y;
		const float pi = pred.x * r.y + pred.y * r.x;
		pred.x = pr;
		pred.y = pi;
	}

	// 6. Dose weight and frequency-weighted cross-correlation: scale * fw * obs * conj(pred)
	const size_t frame_pix_off = (static_cast<size_t>(m.frame) * static_cast<size_t>(s) + static_cast<size_t>(y0))
	                           * static_cast<size_t>(sh) + static_cast<size_t>(x0);
	const float dw = d_doseWeights[frame_pix_off];
	pred.x *= dw;
	pred.y *= dw;

	const float w = ccScale * d_freqWeights[frame_pix_off];
	const float cc_re = w * (obs.x * pred.x + obs.y * pred.y);
	const float cc_im = w * (obs.y * pred.x - obs.x * pred.y);
	d_cc_fs_padded[dst_idx] = make_cuComplex(cc_re, cc_im);
}

// Kernel 3: Crop + fftwFullToHumanFull shift into diam x diam FP64 slice with 3-pixel zero border
__global__ void alignCropAndShiftCcKernel(
		const float* __restrict__ d_cc_rs_padded,
		int s_act,
		int border,
		int diam,
		double* __restrict__ d_cc_out)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	const int k = blockIdx.z;

	if (x >= diam || y >= diam) return;

	const size_t dst_idx = (static_cast<size_t>(k) * static_cast<size_t>(diam) + static_cast<size_t>(y))
	                     * static_cast<size_t>(diam) + static_cast<size_t>(x);

	if (x < 3 || x >= diam - 3 || y < 3 || y >= diam - 3)
	{
		d_cc_out[dst_idx] = 0.0;
		return;
	}

	const int w0_u = s_act - 2 * border;
	const int cx = w0_u - w0_u / 2;
	const int ux = (x + cx) % w0_u;
	const int uy = (y + cx) % w0_u;
	const int sx = (ux < w0_u / 2) ? ux : (ux - w0_u + s_act);
	const int sy = (uy < w0_u / 2) ? uy : (uy - w0_u + s_act);

	const size_t src_idx = (static_cast<size_t>(k) * static_cast<size_t>(s_act) + static_cast<size_t>(sy))
	                     * static_cast<size_t>(s_act) + static_cast<size_t>(sx);
	d_cc_out[dst_idx] = static_cast<double>(d_cc_rs_padded[src_idx]);
}

// =============================================================================
// Phase B: GPU ModularAlignment::gradAndValue Data Structures & Kernels
// =============================================================================

// Rows 0 and 1 of P, P_phi, P_theta, P_psi for one frame (32 FP64 values)
struct AlignGpuFrameMats
{
	double p00, p01, p02, p03;
	double p10, p11, p12, p13;

	double phi00, phi01, phi02, phi03;
	double phi10, phi11, phi12, phi13;

	double th00, th01, th02, th03;
	double th10, th11, th12, th13;

	double psi00, psi01, psi02, psi03;
	double psi10, psi11, psi12, psi13;
};

__global__ void packMotionXKernel(
		const double* __restrict__ d_x_mot,
		int bc, int nm,
		double* __restrict__ d_x_packed)
{
	const int idx = blockIdx.x * blockDim.x + threadIdx.x;
	const int total = bc * nm;
	if (idx >= total) return;

	const int b = idx / nm;
	const int m = idx - b * nm;
	const int cols = 3 * nm;
	const size_t src_off = 3ULL * (static_cast<size_t>(m) * static_cast<size_t>(bc) + static_cast<size_t>(b));
	const size_t dst_off = static_cast<size_t>(b) * static_cast<size_t>(cols) + static_cast<size_t>(3 * m);

	d_x_packed[dst_off    ] = d_x_mot[src_off    ];
	d_x_packed[dst_off + 1] = d_x_mot[src_off + 1];
	d_x_packed[dst_off + 2] = d_x_mot[src_off + 2];
}

__global__ void unpackMotionGKernel(
		const double* __restrict__ d_g_packed,
		int bc, int nm,
		double* __restrict__ d_grad_mot)
{
	const int idx = blockIdx.x * blockDim.x + threadIdx.x;
	const int total = bc * nm;
	if (idx >= total) return;

	const int b = idx / nm;
	const int m = idx - b * nm;
	const int cols = 3 * nm;
	const size_t src_off = static_cast<size_t>(b) * static_cast<size_t>(cols) + static_cast<size_t>(3 * m);
	const size_t dst_off = 3ULL * (static_cast<size_t>(m) * static_cast<size_t>(bc) + static_cast<size_t>(b));

	d_grad_mot[dst_off    ] = d_g_packed[src_off    ];
	d_grad_mot[dst_off + 1] = d_g_packed[src_off + 1];
	d_grad_mot[dst_off + 2] = d_g_packed[src_off + 2];
}

#ifndef RELION_A2_BATCH_ENABLED
// Tiled FP64 fallback GEMMs when cuBLAS is not linked (e.g., A2_BATCH=OFF or DoublePrec_ACC=ON)
constexpr int kGemmTile = 16;

// Row-major C(M x N) = A(M x K) * B(K x N)
__global__ void dgemmNNKernel(
		int M, int N, int K,
		const double* __restrict__ A,
		const double* __restrict__ B,
		double* __restrict__ C)
{
	__shared__ double sA[kGemmTile][kGemmTile];
	__shared__ double sB[kGemmTile][kGemmTile];

	const int row = blockIdx.y * kGemmTile + threadIdx.y;
	const int col = blockIdx.x * kGemmTile + threadIdx.x;

	double acc = 0.0;
	for (int t = 0; t < K; t += kGemmTile)
	{
		const int a_col = t + threadIdx.x;
		const int b_row = t + threadIdx.y;
		sA[threadIdx.y][threadIdx.x] = (row < M && a_col < K)
				? A[static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(a_col)]
				: 0.0;
		sB[threadIdx.y][threadIdx.x] = (b_row < K && col < N)
				? B[static_cast<size_t>(b_row) * static_cast<size_t>(N) + static_cast<size_t>(col)]
				: 0.0;
		__syncthreads();

		#pragma unroll
		for (int k = 0; k < kGemmTile; k++)
		{
			acc += sA[threadIdx.y][k] * sB[k][threadIdx.x];
		}
		__syncthreads();
	}

	if (row < M && col < N)
	{
		C[static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(col)] = acc;
	}
}

// Row-major C(M x N) = A^T(M x K) * B(K x N), where A is stored as (K x M) row-major
__global__ void dgemmTNKernel(
		int M, int N, int K,
		const double* __restrict__ A,
		const double* __restrict__ B,
		double* __restrict__ C)
{
	__shared__ double sA[kGemmTile][kGemmTile];
	__shared__ double sB[kGemmTile][kGemmTile];

	const int row = blockIdx.y * kGemmTile + threadIdx.y;
	const int col = blockIdx.x * kGemmTile + threadIdx.x;

	double acc = 0.0;
	for (int t = 0; t < K; t += kGemmTile)
	{
		const int a_k = t + threadIdx.x;
		const int b_k = t + threadIdx.y;
		sA[threadIdx.y][threadIdx.x] = (row < M && a_k < K)
				? A[static_cast<size_t>(a_k) * static_cast<size_t>(M) + static_cast<size_t>(row)]
				: 0.0;
		sB[threadIdx.y][threadIdx.x] = (b_k < K && col < N)
				? B[static_cast<size_t>(b_k) * static_cast<size_t>(N) + static_cast<size_t>(col)]
				: 0.0;
		__syncthreads();

		#pragma unroll
		for (int k = 0; k < kGemmTile; k++)
		{
			acc += sA[threadIdx.y][k] * sB[k][threadIdx.x];
		}
		__syncthreads();
	}

	if (row < M && col < N)
	{
		C[static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(col)] = acc;
	}
}
#endif // !RELION_A2_BATCH_ENABLED

__device__ inline void cubicXYGradAndValueRawFP64(
		const double* __restrict__ cc_slice,
		int diam,
		double x, double y,
		double& out_gx, double& out_gy, double& out_val)
{
	const int xi = static_cast<int>(floor(x));
	const int yi = static_cast<int>(floor(y));
	const double xf = x - static_cast<double>(xi);
	const double yf = y - static_cast<double>(yi);

	const int x_n1 = xi - 1;
	const int x_p1 = xi + 1;
	const int x_p2 = xi + 2;

	const size_t row0 = static_cast<size_t>(yi - 1) * static_cast<size_t>(diam);
	const size_t row1 = static_cast<size_t>(yi    ) * static_cast<size_t>(diam);
	const size_t row2 = static_cast<size_t>(yi + 1) * static_cast<size_t>(diam);
	const size_t row3 = static_cast<size_t>(yi + 2) * static_cast<size_t>(diam);

	const double f00 = cc_slice[row0 + x_n1];
	const double f01 = cc_slice[row0 + xi  ];
	const double f02 = cc_slice[row0 + x_p1];
	const double f03 = cc_slice[row0 + x_p2];

	const double f10 = cc_slice[row1 + x_n1];
	const double f11 = cc_slice[row1 + xi  ];
	const double f12 = cc_slice[row1 + x_p1];
	const double f13 = cc_slice[row1 + x_p2];

	const double f20 = cc_slice[row2 + x_n1];
	const double f21 = cc_slice[row2 + xi  ];
	const double f22 = cc_slice[row2 + x_p1];
	const double f23 = cc_slice[row2 + x_p2];

	const double f30 = cc_slice[row3 + x_n1];
	const double f31 = cc_slice[row3 + xi  ];
	const double f32 = cc_slice[row3 + x_p1];
	const double f33 = cc_slice[row3 + x_p2];

	const double xf2 = xf * xf;
	const double xf3 = xf2 * xf;
	const double yf2 = yf * yf;
	const double yf3 = yf2 * yf;

	const double wx0  = -0.5 * xf3 + 1.0 * xf2 - 0.5 * xf;
	const double wx1  =  1.5 * xf3 - 2.5 * xf2 + 1.0;
	const double wx2  = -1.5 * xf3 + 2.0 * xf2 + 0.5 * xf;
	const double wx3  =  0.5 * xf3 - 0.5 * xf2;

	const double dwx0 = -1.5 * xf2 + 2.0 * xf - 0.5;
	const double dwx1 =  4.5 * xf2 - 5.0 * xf;
	const double dwx2 = -4.5 * xf2 + 4.0 * xf + 0.5;
	const double dwx3 =  1.5 * xf2 - 1.0 * xf;

	const double wy0  = -0.5 * yf3 + 1.0 * yf2 - 0.5 * yf;
	const double wy1  =  1.5 * yf3 - 2.5 * yf2 + 1.0;
	const double wy2  = -1.5 * yf3 + 2.0 * yf2 + 0.5 * yf;
	const double wy3  =  0.5 * yf3 - 0.5 * yf2;

	const double dwy0 = -1.5 * yf2 + 2.0 * yf - 0.5;
	const double dwy1 =  4.5 * yf2 - 5.0 * yf;
	const double dwy2 = -4.5 * yf2 + 4.0 * yf + 0.5;
	const double dwy3 =  1.5 * yf2 - 1.0 * yf;

	const double r0  = wx0 * f00 + wx1 * f01 + wx2 * f02 + wx3 * f03;
	const double r1  = wx0 * f10 + wx1 * f11 + wx2 * f12 + wx3 * f13;
	const double r2  = wx0 * f20 + wx1 * f21 + wx2 * f22 + wx3 * f23;
	const double r3  = wx0 * f30 + wx1 * f31 + wx2 * f32 + wx3 * f33;

	const double dr0 = dwx0 * f00 + dwx1 * f01 + dwx2 * f02 + dwx3 * f03;
	const double dr1 = dwx0 * f10 + dwx1 * f11 + dwx2 * f12 + dwx3 * f13;
	const double dr2 = dwx0 * f20 + dwx1 * f21 + dwx2 * f22 + dwx3 * f23;
	const double dr3 = dwx0 * f30 + dwx1 * f31 + dwx2 * f32 + dwx3 * f33;

	out_val = wy0 * r0  + wy1 * r1  + wy2 * r2  + wy3 * r3;
	out_gx  = wy0 * dr0 + wy1 * dr1 + wy2 * dr2 + wy3 * dr3;
	out_gy  = dwy0 * r0 + dwy1 * r1 + dwy2 * r2 + dwy3 * r3;
}

// Constant-cache Catmull-Rom polynomial coefficients for row-by-row FP64 cubic interpolation
__device__ __constant__ double kCubicC3[4] = {-0.5,  1.5, -1.5,  0.5};
__device__ __constant__ double kCubicC2[4] = { 1.0, -2.5,  2.0, -0.5};
__device__ __constant__ double kCubicC1[4] = {-0.5,  0.0,  0.5,  0.0};
__device__ __constant__ double kCubicC0[4] = { 0.0,  1.0,  0.0,  0.0};
__device__ __constant__ double kCubicD2[4] = {-1.5,  4.5, -4.5,  1.5};
__device__ __constant__ double kCubicD1[4] = { 2.0, -5.0,  4.0, -1.0};

// Row-by-row FP64 Catmull-Rom cubic interpolation: holds only 4 stencil values (8 regs)
// live at a time instead of 16 (32 regs), with exact per-row FP64 arithmetic.
__device__ __forceinline__ void cubicXYGradAndValueRawFP64Opt(
		const double* __restrict__ cc_slice,
		int diam,
		double x, double y,
		double& out_gx, double& out_gy, double& out_val)
{
	const int xi = static_cast<int>(floor(x));
	const int yi = static_cast<int>(floor(y));
	const double xf = x - static_cast<double>(xi);
	const double yf = y - static_cast<double>(yi);

	const double xf2 = xf * xf;
	const double xf3 = xf2 * xf;

	const double wx0  = -0.5 * xf3 + 1.0 * xf2 - 0.5 * xf;
	const double wx1  =  1.5 * xf3 - 2.5 * xf2 + 1.0;
	const double wx2  = -1.5 * xf3 + 2.0 * xf2 + 0.5 * xf;
	const double wx3  =  0.5 * xf3 - 0.5 * xf2;

	const double dwx0 = -1.5 * xf2 + 2.0 * xf - 0.5;
	const double dwx1 =  4.5 * xf2 - 5.0 * xf;
	const double dwx2 = -4.5 * xf2 + 4.0 * xf + 0.5;
	const double dwx3 =  1.5 * xf2 - 1.0 * xf;

	const double yf2 = yf * yf;
	const double yf3 = yf2 * yf;

	double acc_val = 0.0;
	double acc_gx  = 0.0;
	double acc_gy  = 0.0;

	const double* row_ptr = cc_slice +
			static_cast<size_t>(yi - 1) * static_cast<size_t>(diam) +
			static_cast<size_t>(xi - 1);

	#pragma unroll 1
	for (int row = 0; row < 4; row++)
	{
		const double f0 = __ldg(row_ptr + 0);
		const double f1 = __ldg(row_ptr + 1);
		const double f2 = __ldg(row_ptr + 2);
		const double f3 = __ldg(row_ptr + 3);
		row_ptr += diam;

		const double r_row  = wx0  * f0 + wx1  * f1 + wx2  * f2 + wx3  * f3;
		const double dr_row = dwx0 * f0 + dwx1 * f1 + dwx2 * f2 + dwx3 * f3;

		const double wy  = kCubicC3[row] * yf3 + kCubicC2[row] * yf2 + kCubicC1[row] * yf + kCubicC0[row];
		const double dwy = kCubicD2[row] * yf2 + kCubicD1[row] * yf  + kCubicC1[row];

		acc_val += wy  * r_row;
		acc_gx  += wy  * dr_row;
		acc_gy  += dwy * r_row;
	}

	out_val = acc_val;
	out_gx  = acc_gx;
	out_gy  = acc_gy;
}

__device__ __forceinline__ void mul3x3RowMajor(
		const double A[9], const double B[9], double C[9])
{
	#pragma unroll
	for (int r = 0; r < 3; r++)
	{
		#pragma unroll
		for (int c = 0; c < 3; c++)
		{
			C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c]
			             + A[r * 3 + 1] * B[1 * 3 + c]
			             + A[r * 3 + 2] * B[2 * 3 + c];
		}
	}
}

// Constructs per-frame rows 0..1 of P, P_phi, P_theta, P_psi directly on GPU
// from persistent centProj[f] = minusCentre * frameProj[f] and current x[0..fs*fc-1].
// Exact FP64 parity with TaitBryan::anglesToMatrixAndDerivatives + plusCentre * Q * centProj.
__global__ void buildFrameMatsKernel(
		const double* __restrict__ d_centProj,
		const double* __restrict__ d_x,
		int fc,
		int fs,
		int constAngles,
		int constShifts,
		int alignFirstFrame,
		double angleScale,
		double centreX,
		double centreY,
		AlignGpuFrameMats* __restrict__ d_frameMats)
{
	const int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= fc) return;

	double phi = 0.0, theta = 0.0, psi = 0.0;
	double dx = 0.0, dy = 0.0;

	if (alignFirstFrame || f > 0)
	{
		int offset = alignFirstFrame ? (f * fs) : ((f - 1) * fs);
		if (!constAngles)
		{
			phi   = angleScale * d_x[offset    ];
			theta = angleScale * d_x[offset + 1];
			psi   = angleScale * d_x[offset + 2];
			offset += 3;
		}
		if (!constShifts)
		{
			dx = d_x[offset    ];
			dy = d_x[offset + 1];
		}
	}

	double sp, cp, st, ct, sc, cc;
	sincos(phi,   &sp, &cp);
	sincos(theta, &st, &ct);
	sincos(psi,   &sc, &cc);

	const double Rx[9]  = { 1.0,  0.0,  0.0,
	                        0.0,   cp,  -sp,
	                        0.0,   sp,   cp };
	const double Ry[9]  = {  ct,  0.0,   st,
	                        0.0,  1.0,  0.0,
	                        -st,  0.0,   ct };
	const double Rz[9]  = {  cc,  -sc,  0.0,
	                         sc,   cc,  0.0,
	                        0.0,  0.0,  1.0 };

	const double dRx[9] = { 0.0,  0.0,  0.0,
	                        0.0,  -sp,  -cp,
	                        0.0,   cp,  -sp };
	const double dRy[9] = { -st,  0.0,   ct,
	                        0.0,  0.0,  0.0,
	                        -ct,  0.0,  -st };
	const double dRz[9] = { -sc,  -cc,  0.0,
	                         cc,  -sc,  0.0,
	                        0.0,  0.0,  0.0 };

	double RzRy[9], Q[9], Q_phi[9], RzDRy[9], Q_th[9], DRzRy[9], Q_psi[9];
	mul3x3RowMajor(Rz, Ry, RzRy);
	mul3x3RowMajor(RzRy, Rx, Q);
	mul3x3RowMajor(RzRy, dRx, Q_phi);
	mul3x3RowMajor(Rz, dRy, RzDRy);
	mul3x3RowMajor(RzDRy, Rx, Q_th);
	mul3x3RowMajor(dRz, Ry, DRzRy);
	mul3x3RowMajor(DRzRy, Rx, Q_psi);

	const double* C = d_centProj + static_cast<size_t>(f) * 16ULL;

	AlignGpuFrameMats fm;

	// P = (plusCentre * Q) * centProj + shift(dx, dy)
	fm.p00 = Q[0] * C[0] + Q[1] * C[4] + Q[2] * C[ 8] + centreX * C[12];
	fm.p01 = Q[0] * C[1] + Q[1] * C[5] + Q[2] * C[ 9] + centreX * C[13];
	fm.p02 = Q[0] * C[2] + Q[1] * C[6] + Q[2] * C[10] + centreX * C[14];
	fm.p03 = Q[0] * C[3] + Q[1] * C[7] + Q[2] * C[11] + centreX * C[15] + dx;

	fm.p10 = Q[3] * C[0] + Q[4] * C[4] + Q[5] * C[ 8] + centreY * C[12];
	fm.p11 = Q[3] * C[1] + Q[4] * C[5] + Q[5] * C[ 9] + centreY * C[13];
	fm.p12 = Q[3] * C[2] + Q[4] * C[6] + Q[5] * C[10] + centreY * C[14];
	fm.p13 = Q[3] * C[3] + Q[4] * C[7] + Q[5] * C[11] + centreY * C[15] + dy;

	// P_phi, P_theta, P_psi have Q_d(3,3) == 0 -> no centreX/Y * C[12..15] term
	fm.phi00 = Q_phi[0] * C[0] + Q_phi[1] * C[4] + Q_phi[2] * C[ 8];
	fm.phi01 = Q_phi[0] * C[1] + Q_phi[1] * C[5] + Q_phi[2] * C[ 9];
	fm.phi02 = Q_phi[0] * C[2] + Q_phi[1] * C[6] + Q_phi[2] * C[10];
	fm.phi03 = Q_phi[0] * C[3] + Q_phi[1] * C[7] + Q_phi[2] * C[11];

	fm.phi10 = Q_phi[3] * C[0] + Q_phi[4] * C[4] + Q_phi[5] * C[ 8];
	fm.phi11 = Q_phi[3] * C[1] + Q_phi[4] * C[5] + Q_phi[5] * C[ 9];
	fm.phi12 = Q_phi[3] * C[2] + Q_phi[4] * C[6] + Q_phi[5] * C[10];
	fm.phi13 = Q_phi[3] * C[3] + Q_phi[4] * C[7] + Q_phi[5] * C[11];

	fm.th00 = Q_th[0] * C[0] + Q_th[1] * C[4] + Q_th[2] * C[ 8];
	fm.th01 = Q_th[0] * C[1] + Q_th[1] * C[5] + Q_th[2] * C[ 9];
	fm.th02 = Q_th[0] * C[2] + Q_th[1] * C[6] + Q_th[2] * C[10];
	fm.th03 = Q_th[0] * C[3] + Q_th[1] * C[7] + Q_th[2] * C[11];

	fm.th10 = Q_th[3] * C[0] + Q_th[4] * C[4] + Q_th[5] * C[ 8];
	fm.th11 = Q_th[3] * C[1] + Q_th[4] * C[5] + Q_th[5] * C[ 9];
	fm.th12 = Q_th[3] * C[2] + Q_th[4] * C[6] + Q_th[5] * C[10];
	fm.th13 = Q_th[3] * C[3] + Q_th[4] * C[7] + Q_th[5] * C[11];

	fm.psi00 = Q_psi[0] * C[0] + Q_psi[1] * C[4] + Q_psi[2] * C[ 8];
	fm.psi01 = Q_psi[0] * C[1] + Q_psi[1] * C[5] + Q_psi[2] * C[ 9];
	fm.psi02 = Q_psi[0] * C[2] + Q_psi[1] * C[6] + Q_psi[2] * C[10];
	fm.psi03 = Q_psi[0] * C[3] + Q_psi[1] * C[7] + Q_psi[2] * C[11];

	fm.psi10 = Q_psi[3] * C[0] + Q_psi[4] * C[4] + Q_psi[5] * C[ 8];
	fm.psi11 = Q_psi[3] * C[1] + Q_psi[4] * C[5] + Q_psi[5] * C[ 9];
	fm.psi12 = Q_psi[3] * C[2] + Q_psi[4] * C[6] + Q_psi[5] * C[10];
	fm.psi13 = Q_psi[3] * C[3] + Q_psi[4] * C[7] + Q_psi[5] * C[11];

	d_frameMats[f] = fm;
}

// Stage 2 deterministic reduction: sums per-block partials in strict ascending block order b = 0..numBlocks-1
__global__ void reducePartialsKernel(
		const double* __restrict__ d_blockPartials,
		double* __restrict__ d_gradAndCost,
		int numBlocks,
		int nShared,
		int frameSharedCount,
		int xs,
		int fs,
		int defBlock,
		int dc,
		int firstFrame,
		int lastFrame,
		int alignFirstFrame,
		int perFrame2DDef)
{
	const int s = blockIdx.x * blockDim.x + threadIdx.x;
	if (s >= nShared) return;

	int dstIdx = -1;
	if (s == 0)
	{
		dstIdx = xs;
	}
	else if (s <= frameSharedCount)
	{
		const int idx = s - 1;
		const int f = alignFirstFrame ? (idx / fs) : (idx / fs + 1);
		if (f < firstFrame || f > lastFrame) return;
		dstIdx = idx;
	}
	else
	{
		const int defIdx = s - 1 - frameSharedCount;
		if (perFrame2DDef)
		{
			const int f = defIdx / dc;
			if (f < firstFrame || f > lastFrame) return;
		}
		dstIdx = defBlock + defIdx;
	}

	double acc = 0.0;
	for (int b = 0; b < numBlocks; b++)
	{
		acc += d_blockPartials[static_cast<size_t>(b) * static_cast<size_t>(nShared) + static_cast<size_t>(s)];
	}
	d_gradAndCost[dstIdx] = acc;
}

// Specialized STA-2 low-register FP64 data-term kernel (DEF_TYPE in {0,1,2} x HAS_MOTION in {false,true}).
// - Eliminates dead spline/linear/motion registers per instantiation
// - Two-phase __ldg loading of d_frameMats[f] (P for projection; phi/theta/psi sequentially after cubic)
// - Row-by-row cubicXYGradAndValueRawFP64Opt (8 stencil regs vs 32)
// - 2-stage deterministic block reduction via double-buffered 512B __shared__ into d_blockPartials
template <int DEF_TYPE, bool HAS_MOTION>
__global__ __launch_bounds__(128, 4) void alignLbfgsDataTermKernelOpt(
		const double* __restrict__ d_CCs,
		const double* __restrict__ d_initialPos,
		const double* __restrict__ d_original2DPos,
		const AlignGpuFrameMats* __restrict__ d_frameMats,
		const double* __restrict__ d_x,
		const double* __restrict__ d_deltaPos,
		double* __restrict__ d_suffixDC,
		double* __restrict__ d_gradAndCost,
		double* __restrict__ d_blockPartials,
		int nShared,
		int frameSharedCount,
		int pc, int fc, int diam,
		int firstFrame, int lastFrame,
		int fs, int xs,
		int posBlock, int defBlock, int dc,
		int constParticles,
		int constAngles,
		int constShifts,
		int perFrame2DDef,
		int alignFirstFrame,
		int maxRange,
		double paddingFactor,
		double rangeRegulariser,
		double angleScale,
		double imageCentreX,
		double imageCentreY,
		int gridWidth,
		int gridHeight,
		double gridSpacingX,
		double gridSpacingY)
{
	const int tid = threadIdx.x;
	const int warpId = tid >> 5;
	const int lane = tid & 31;
	const int p = blockIdx.x * blockDim.x + tid;
	const bool valid = (p < pc);

	// Double-buffered 4-warp x 8-slot reduction scratch (512 B total, zero occupancy impact)
	__shared__ double s_warp[2][8][4];
	int sBuf = 0;

	const size_t blockBase = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(nShared);

	double init_x = 0.0, init_y = 0.0, init_z = 0.0;
	double sh_x = 0.0, sh_y = 0.0, sh_z = 0.0;
	double pos_gx = 0.0, pos_gy = 0.0, pos_gz = 0.0;
	double local_val = 0.0;
	double acc_lin_g0 = 0.0, acc_lin_g1 = 0.0, acc_lin_g2 = 0.0;

	const int nm = HAS_MOTION ? ((fc > 1) ? (fc - 1) : 0) : 0;
	double* sRow = nullptr;
	const double* dRow = nullptr;

	if (valid)
	{
		init_x = __ldg(d_initialPos + 3 * p    );
		init_y = __ldg(d_initialPos + 3 * p + 1);
		init_z = __ldg(d_initialPos + 3 * p + 2);

		if (!constParticles)
		{
			if (HAS_MOTION)
			{
				sh_x = __ldg(d_x + posBlock + 3 * p    );
				sh_y = __ldg(d_x + posBlock + 3 * p + 1);
				sh_z = __ldg(d_x + posBlock + 3 * p + 2);

				const size_t row_off = static_cast<size_t>(p) * static_cast<size_t>(3 * nm);
				sRow = d_suffixDC + row_off;
				dRow = d_deltaPos + row_off;
				if (firstFrame > 1 || lastFrame < fc - 1)
				{
					for (int i = 0; i < 3 * nm; i++)
					{
						sRow[i] = 0.0;
					}
				}
			}
			else
			{
				// Constant position across all frames: fold shift into init_* to save 6 registers
				init_x += __ldg(d_x + posBlock + 3 * p    );
				init_y += __ldg(d_x + posBlock + 3 * p + 1);
				init_z += __ldg(d_x + posBlock + 3 * p + 2);
			}
		}
	}

	const size_t cc_slice_stride = static_cast<size_t>(diam) * static_cast<size_t>(diam);
	const size_t cc_part_off = valid
			? (static_cast<size_t>(p) * static_cast<size_t>(fc) * cc_slice_stride)
			: 0;

	const int shiftVarSlot = constAngles ? 0 : 3;

	for (int f = firstFrame; f <= lastFrame; f++)
	{
		double w_phi = 0.0, w_theta = 0.0, w_psi = 0.0;
		double w_dx = 0.0, w_dy = 0.0;
		double lin_g0 = 0.0, lin_g1 = 0.0, lin_g2 = 0.0;

		const int def_rel_f = (DEF_TYPE != 0 && perFrame2DDef) ? (f * dc) : 0;

		if (valid)
		{
			const AlignGpuFrameMats* fm = d_frameMats + f;

			const double px = HAS_MOTION ? (init_x + sh_x) : init_x;
			const double py = HAS_MOTION ? (init_y + sh_y) : init_y;
			const double pz = HAS_MOTION ? (init_z + sh_z) : init_z;

			// Phase 1: load ONLY P (8 FP64 via __ldg) for 2D projection
			const double plx = __ldg(&fm->p00) * px + __ldg(&fm->p01) * py + __ldg(&fm->p02) * pz + __ldg(&fm->p03);
			const double ply = __ldg(&fm->p10) * px + __ldg(&fm->p11) * py + __ldg(&fm->p12) * pz + __ldg(&fm->p13);

			double def_x_val = 0.0, def_y_val = 0.0;
			double rx = 0.0, ry = 0.0;
			double mx_x = 0.0, mx_y = 0.0, my_x = 0.0, my_y = 0.0;
			int cell_x = 0, cell_y = 0;
			double s_fx = 0.0, s_fy = 0.0;

			if (DEF_TYPE == 1)
			{
				const double* dp_params = d_x + defBlock + def_rel_f;
				const double axx = __ldg(dp_params + 0);
				const double axy = __ldg(dp_params + 1);
				const double ayy = __ldg(dp_params + 2);
				rx = plx - imageCentreX;
				ry = ply - imageCentreY;
				def_x_val = axx * rx;
				def_y_val = axy * rx + ayy * ry;
			}
			else if (DEF_TYPE == 2)
			{
				const double* dp_params = d_x + defBlock + def_rel_f;
				double pl_gx = plx / gridSpacingX;
				double pl_gy = ply / gridSpacingY;
				const double eps = 1e-10;
				const double max_gx = static_cast<double>(gridWidth - 1) - eps;
				const double max_gy = static_cast<double>(gridHeight - 1) - eps;
				if (pl_gx < 0.0) pl_gx = 0.0;
				else if (pl_gx > max_gx) pl_gx = max_gx;
				if (pl_gy < 0.0) pl_gy = 0.0;
				else if (pl_gy > max_gy) pl_gy = max_gy;

				cell_x = static_cast<int>(pl_gx);
				cell_y = static_cast<int>(pl_gy);

				s_fx = pl_gx - static_cast<double>(cell_x);
				s_fy = pl_gy - static_cast<double>(cell_y);
				const double fx2 = s_fx * s_fx;
				const double fx3 = fx2 * s_fx;
				const double fy2 = s_fy * s_fy;
				const double fy3 = fy2 * s_fy;

				const double vx0 = 1.0 - 3.0 * fx2 + 2.0 * fx3;
				const double vx1 =       3.0 * fx2 - 2.0 * fx3;
				const double vx2 =  s_fx - 2.0 * fx2 +     fx3;
				const double vx3 =             - fx2 +     fx3;

				const double vy0 = 1.0 - 3.0 * fy2 + 2.0 * fy3;
				const double vy1 =       3.0 * fy2 - 2.0 * fy3;
				const double vy2 =  s_fy - 2.0 * fy2 +     fy3;
				const double vy3 =             - fy2 +     fy3;

				const double dx0 = -6.0 * s_fx + 6.0 * fx2;
				const double dx1 =  6.0 * s_fx - 6.0 * fx2;
				const double dx2 = 1.0 - 4.0 * s_fx + 3.0 * fx2;
				const double dx3 =     - 2.0 * s_fx + 3.0 * fx2;

				const double dy0 = -6.0 * s_fy + 6.0 * fy2;
				const double dy1 =  6.0 * s_fy - 6.0 * fy2;
				const double dy2 = 1.0 - 4.0 * s_fy + 3.0 * fy2;
				const double dy3 =     - 2.0 * s_fy + 3.0 * fy2;

				const int gw = gridWidth;
				const int gh = gridHeight;

				#pragma unroll
				for (int dim = 0; dim < 2; dim++)
				{
					const int base_dim = dim * gh * gw;
					const double* d00 = dp_params + 4 * (base_dim + (cell_y    ) * gw + (cell_x    ));
					const double* d01 = dp_params + 4 * (base_dim + (cell_y + 1) * gw + (cell_x    ));
					const double* d10 = dp_params + 4 * (base_dim + (cell_y    ) * gw + (cell_x + 1));
					const double* d11 = dp_params + 4 * (base_dim + (cell_y + 1) * gw + (cell_x + 1));

					const double fvy0 = __ldg(d00 + 0) * vy0 + __ldg(d01 + 0) * vy1 + __ldg(d00 + 2) * vy2 + __ldg(d01 + 2) * vy3;
					const double fvy1 = __ldg(d10 + 0) * vy0 + __ldg(d11 + 0) * vy1 + __ldg(d10 + 2) * vy2 + __ldg(d11 + 2) * vy3;
					const double fvy2 = __ldg(d00 + 1) * vy0 + __ldg(d01 + 1) * vy1 + __ldg(d00 + 3) * vy2 + __ldg(d01 + 3) * vy3;
					const double fvy3 = __ldg(d10 + 1) * vy0 + __ldg(d11 + 1) * vy1 + __ldg(d10 + 3) * vy2 + __ldg(d11 + 3) * vy3;

					const double fdy0 = __ldg(d00 + 0) * dy0 + __ldg(d01 + 0) * dy1 + __ldg(d00 + 2) * dy2 + __ldg(d01 + 2) * dy3;
					const double fdy1 = __ldg(d10 + 0) * dy0 + __ldg(d11 + 0) * dy1 + __ldg(d10 + 2) * dy2 + __ldg(d11 + 2) * dy3;
					const double fdy2 = __ldg(d00 + 1) * dy0 + __ldg(d01 + 1) * dy1 + __ldg(d00 + 3) * dy2 + __ldg(d01 + 3) * dy3;
					const double fdy3 = __ldg(d10 + 1) * dy0 + __ldg(d11 + 1) * dy1 + __ldg(d10 + 3) * dy2 + __ldg(d11 + 3) * dy3;

					const double dv   = vx0 * fvy0 + vx1 * fvy1 + vx2 * fvy2 + vx3 * fvy3;
					const double gx_d = (dx0 * fvy0 + dx1 * fvy1 + dx2 * fvy2 + dx3 * fvy3) / gridSpacingX;
					const double gy_d = (vx0 * fdy0 + vx1 * fdy1 + vx2 * fdy2 + vx3 * fdy3) / gridSpacingY;

					if (dim == 0)
					{
						def_x_val = dv;
						mx_x = gx_d;
						my_x = gy_d;
					}
					else
					{
						def_y_val = dv;
						mx_y = gx_d;
						my_y = gy_d;
					}
				}
			}

			const size_t orig2d_idx = (static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f)) * 2ULL;
			const double dp_x = (plx + def_x_val) - __ldg(d_original2DPos + orig2d_idx    );
			const double dp_y = (ply + def_y_val) - __ldg(d_original2DPos + orig2d_idx + 1);

			const double dx_img = (dp_x + static_cast<double>(maxRange)) * paddingFactor + 3.0;
			const double dy_img = (dp_y + static_cast<double>(maxRange)) * paddingFactor + 3.0;

			double g0x = 0.0, g0y = 0.0, g0z = 0.0;

			if (dx_img > 1.0 && dx_img < static_cast<double>(diam - 2) &&
			    dy_img > 1.0 && dy_img < static_cast<double>(diam - 2))
			{
				double gv_x, gv_y, gv_z;
				cubicXYGradAndValueRawFP64Opt(
						d_CCs + cc_part_off + static_cast<size_t>(f) * cc_slice_stride,
						diam, dx_img, dy_img,
						gv_x, gv_y, gv_z);
				g0x -= paddingFactor * gv_x;
				g0y -= paddingFactor * gv_y;
				g0z -= gv_z;
			}

			const double dpl = sqrt(dp_x * dp_x + dp_y * dp_y);
			if (dpl > static_cast<double>(maxRange) && rangeRegulariser != 0.0)
			{
				const double d = dpl - static_cast<double>(maxRange);
				g0z += rangeRegulariser * d * d;
				g0x += 2.0 * rangeRegulariser * d * dp_x / dpl;
				g0y += 2.0 * rangeRegulariser * d * dp_y / dpl;
			}

			local_val += g0z;

			double gx = g0x;
			double gy = g0y;
			if (DEF_TYPE == 1)
			{
				const double* dp_params = d_x + defBlock + def_rel_f;
				const double axx = __ldg(dp_params + 0);
				const double axy = __ldg(dp_params + 1);
				const double ayy = __ldg(dp_params + 2);
				gx = (axx + 1.0) * g0x + axy * g0y;
				gy = (ayy + 1.0) * g0y;

				if (perFrame2DDef)
				{
					lin_g0 = rx * g0x;
					lin_g1 = rx * g0y;
					lin_g2 = ry * g0y;
				}
				else
				{
					acc_lin_g0 += rx * g0x;
					acc_lin_g1 += rx * g0y;
					acc_lin_g2 += ry * g0y;
				}
			}
			else if (DEF_TYPE == 2)
			{
				gx = (mx_x + 1.0) * g0x + mx_y * g0y;
				gy = my_x * g0x + (my_y + 1.0) * g0y;

				if (g0x != 0.0 || g0y != 0.0)
				{
					const double fx2 = s_fx * s_fx;
					const double fx3 = fx2 * s_fx;
					const double fy2 = s_fy * s_fy;
					const double fy3 = fy2 * s_fy;

					const double vx0 = 1.0 - 3.0 * fx2 + 2.0 * fx3;
					const double vx1 =       3.0 * fx2 - 2.0 * fx3;
					const double vx2 =  s_fx - 2.0 * fx2 +     fx3;
					const double vx3 =             - fx2 +     fx3;

					const double vy0 = 1.0 - 3.0 * fy2 + 2.0 * fy3;
					const double vy1 =       3.0 * fy2 - 2.0 * fy3;
					const double vy2 =  s_fy - 2.0 * fy2 +     fy3;
					const double vy3 =             - fy2 +     fy3;

					double* dst_def = d_gradAndCost + defBlock + def_rel_f;
					const int gw = gridWidth;
					const int gh = gridHeight;

					#pragma unroll
					for (int dim = 0; dim < 2; dim++)
					{
						const double g0d = (dim == 0) ? g0x : g0y;
						if (g0d == 0.0) continue;

						const int base_dim = dim * gh * gw;
						double* g00 = dst_def + 4 * (base_dim + (cell_y    ) * gw + (cell_x    ));
						double* g10 = dst_def + 4 * (base_dim + (cell_y    ) * gw + (cell_x + 1));
						double* g01 = dst_def + 4 * (base_dim + (cell_y + 1) * gw + (cell_x    ));
						double* g11 = dst_def + 4 * (base_dim + (cell_y + 1) * gw + (cell_x + 1));

						atomicAddDouble(g00 + 0, vx0 * vy0 * g0d);
						atomicAddDouble(g00 + 1, vx2 * vy0 * g0d);
						atomicAddDouble(g00 + 2, vx0 * vy2 * g0d);
						atomicAddDouble(g00 + 3, vx2 * vy2 * g0d);

						atomicAddDouble(g10 + 0, vx1 * vy0 * g0d);
						atomicAddDouble(g10 + 1, vx3 * vy0 * g0d);
						atomicAddDouble(g10 + 2, vx1 * vy2 * g0d);
						atomicAddDouble(g10 + 3, vx3 * vy2 * g0d);

						atomicAddDouble(g01 + 0, vx0 * vy1 * g0d);
						atomicAddDouble(g01 + 1, vx2 * vy1 * g0d);
						atomicAddDouble(g01 + 2, vx0 * vy3 * g0d);
						atomicAddDouble(g01 + 3, vx2 * vy3 * g0d);

						atomicAddDouble(g11 + 0, vx1 * vy1 * g0d);
						atomicAddDouble(g11 + 1, vx3 * vy1 * g0d);
						atomicAddDouble(g11 + 2, vx1 * vy3 * g0d);
						atomicAddDouble(g11 + 3, vx3 * vy3 * g0d);
					}
				}
			}

			// Phase 2: sequentially load phi, theta, psi rows via __ldg (cuts 48 regs -> <= 16 regs)
			if (alignFirstFrame || f > 0)
			{
				if (!constAngles)
				{
					{
						const double pl_phi_x = __ldg(&fm->phi00) * px + __ldg(&fm->phi01) * py + __ldg(&fm->phi02) * pz + __ldg(&fm->phi03);
						const double pl_phi_y = __ldg(&fm->phi10) * px + __ldg(&fm->phi11) * py + __ldg(&fm->phi12) * pz + __ldg(&fm->phi13);
						w_phi = angleScale * (pl_phi_x * gx + pl_phi_y * gy);
					}
					{
						const double pl_th_x = __ldg(&fm->th00) * px + __ldg(&fm->th01) * py + __ldg(&fm->th02) * pz + __ldg(&fm->th03);
						const double pl_th_y = __ldg(&fm->th10) * px + __ldg(&fm->th11) * py + __ldg(&fm->th12) * pz + __ldg(&fm->th13);
						w_theta = angleScale * (pl_th_x * gx + pl_th_y * gy);
					}
					{
						const double pl_psi_x = __ldg(&fm->psi00) * px + __ldg(&fm->psi01) * py + __ldg(&fm->psi02) * pz + __ldg(&fm->psi03);
						const double pl_psi_y = __ldg(&fm->psi10) * px + __ldg(&fm->psi11) * py + __ldg(&fm->psi12) * pz + __ldg(&fm->psi13);
						w_psi = angleScale * (pl_psi_x * gx + pl_psi_y * gy);
					}
				}
				if (!constShifts)
				{
					w_dx = gx;
					w_dy = gy;
				}
			}

			if (!constParticles)
			{
				const double dcx = __ldg(&fm->p00) * gx + __ldg(&fm->p10) * gy;
				const double dcy = __ldg(&fm->p01) * gx + __ldg(&fm->p11) * gy;
				const double dcz = __ldg(&fm->p02) * gx + __ldg(&fm->p12) * gy;

				pos_gx += dcx;
				pos_gy += dcy;
				pos_gz += dcz;

				if (HAS_MOTION)
				{
					if (f >= 1)
					{
						const int mIdx = 3 * (f - 1);
						sRow[mIdx    ] = dcx;
						sRow[mIdx + 1] = dcy;
						sRow[mIdx + 2] = dcz;
					}
					if (f < fc - 1)
					{
						sh_x += __ldg(dRow + 3 * f    );
						sh_y += __ldg(dRow + 3 * f + 1);
						sh_z += __ldg(dRow + 3 * f + 2);
					}
				}
			}
		}

		// Deterministic 128-thread block reduction for frame alignment + per-frame linear deformation
		const bool doFrameGrad = (alignFirstFrame || f > 0) && (fs > 0);
		const int nFrameVars = doFrameGrad ? fs : 0;
		const int nLinVars = (DEF_TYPE == 1 && perFrame2DDef) ? 3 : 0;
		const int nTotal = nFrameVars + nLinVars;

		if (nTotal > 0)
		{
			if (doFrameGrad)
			{
				if (!constAngles)
				{
					w_phi   = warpReduceSumDouble(w_phi);
					w_theta = warpReduceSumDouble(w_theta);
					w_psi   = warpReduceSumDouble(w_psi);
					if (lane == 0)
					{
						s_warp[sBuf][0][warpId] = w_phi;
						s_warp[sBuf][1][warpId] = w_theta;
						s_warp[sBuf][2][warpId] = w_psi;
					}
				}
				if (!constShifts)
				{
					w_dx = warpReduceSumDouble(w_dx);
					w_dy = warpReduceSumDouble(w_dy);
					if (lane == 0)
					{
						s_warp[sBuf][shiftVarSlot    ][warpId] = w_dx;
						s_warp[sBuf][shiftVarSlot + 1][warpId] = w_dy;
					}
				}
			}

			if (DEF_TYPE == 1 && perFrame2DDef)
			{
				lin_g0 = warpReduceSumDouble(lin_g0);
				lin_g1 = warpReduceSumDouble(lin_g1);
				lin_g2 = warpReduceSumDouble(lin_g2);
				if (lane == 0)
				{
					s_warp[sBuf][nFrameVars    ][warpId] = lin_g0;
					s_warp[sBuf][nFrameVars + 1][warpId] = lin_g1;
					s_warp[sBuf][nFrameVars + 2][warpId] = lin_g2;
				}
			}

			__syncthreads();

			if (tid < nTotal)
			{
				const double sum = (s_warp[sBuf][tid][0] + s_warp[sBuf][tid][1])
				                 + (s_warp[sBuf][tid][2] + s_warp[sBuf][tid][3]);
				if (tid < nFrameVars)
				{
					const int gradIdx = (alignFirstFrame ? (fs * f) : (fs * (f - 1))) + tid;
					if (d_blockPartials != nullptr)
					{
						d_blockPartials[blockBase + 1 + gradIdx] = sum;
					}
					else if (sum != 0.0)
					{
						atomicAddDouble(d_gradAndCost + gradIdx, sum);
					}
				}
				else if (DEF_TYPE == 1 && perFrame2DDef)
				{
					const int linIdx = f * 3 + (tid - nFrameVars);
					if (d_blockPartials != nullptr)
					{
						d_blockPartials[blockBase + 1 + frameSharedCount + linIdx] = sum;
					}
					else if (sum != 0.0)
					{
						atomicAddDouble(d_gradAndCost + defBlock + linIdx, sum);
					}
				}
			}
			sBuf ^= 1;
		}
	}

	// Deterministic 128-thread block reduction for total cost (+ global linear deformation if !perFrame2DDef)
	{
		local_val = warpReduceSumDouble(local_val);
		if (lane == 0)
		{
			s_warp[sBuf][0][warpId] = local_val;
		}

		const int nEnd = (DEF_TYPE == 1 && !perFrame2DDef) ? 4 : 1;
		if (DEF_TYPE == 1 && !perFrame2DDef)
		{
			acc_lin_g0 = warpReduceSumDouble(acc_lin_g0);
			acc_lin_g1 = warpReduceSumDouble(acc_lin_g1);
			acc_lin_g2 = warpReduceSumDouble(acc_lin_g2);
			if (lane == 0)
			{
				s_warp[sBuf][1][warpId] = acc_lin_g0;
				s_warp[sBuf][2][warpId] = acc_lin_g1;
				s_warp[sBuf][3][warpId] = acc_lin_g2;
			}
		}

		__syncthreads();

		if (tid < nEnd)
		{
			const double sum = (s_warp[sBuf][tid][0] + s_warp[sBuf][tid][1])
			                 + (s_warp[sBuf][tid][2] + s_warp[sBuf][tid][3]);
			if (tid == 0)
			{
				if (d_blockPartials != nullptr)
				{
					d_blockPartials[blockBase + 0] = sum;
				}
				else if (sum != 0.0)
				{
					atomicAddDouble(d_gradAndCost + xs, sum);
				}
			}
			else if (DEF_TYPE == 1 && !perFrame2DDef)
			{
				const int k = tid - 1;
				if (d_blockPartials != nullptr)
				{
					d_blockPartials[blockBase + 1 + frameSharedCount + k] = sum;
				}
				else if (sum != 0.0)
				{
					atomicAddDouble(d_gradAndCost + defBlock + k, sum);
				}
			}
		}
	}

	if (valid && !constParticles)
	{
		// Disjoint per-particle ownership: direct store with zero race
		d_gradAndCost[posBlock + 3 * p    ] = pos_gx;
		d_gradAndCost[posBlock + 3 * p + 1] = pos_gy;
		d_gradAndCost[posBlock + 3 * p + 2] = pos_gz;

		if (HAS_MOTION)
		{
			// In-place suffix sum: S[m] = sum_{f=m+1}^{fc-1} dC_dPos[f]
			for (int m = nm - 2; m >= 0; m--)
			{
				sRow[3 * m    ] += sRow[3 * (m + 1)    ];
				sRow[3 * m + 1] += sRow[3 * (m + 1) + 1];
				sRow[3 * m + 2] += sRow[3 * (m + 1) + 2];
			}
		}
	}
}

__global__ void alignLbfgsDataTermKernel(
		const double* __restrict__ d_CCs,
		const double* __restrict__ d_initialPos,
		const double* __restrict__ d_original2DPos,
		const AlignGpuFrameMats* __restrict__ d_frameMats,
		const double* __restrict__ d_x,
		const double* __restrict__ d_deltaPos,
		double* __restrict__ d_suffixDC,
		double* __restrict__ d_gradAndCost,
		int pc, int fc, int diam,
		int firstFrame, int lastFrame,
		int fs, int xs,
		int posBlock, int defBlock, int dc,
		int constParticles,
		int constAngles,
		int constShifts,
		int perFrame2DDef,
		int alignFirstFrame,
		int hasMotion,
		int defType,
		int maxRange,
		double paddingFactor,
		double rangeRegulariser,
		double angleScale,
		double imageCentreX,
		double imageCentreY,
		int gridWidth,
		int gridHeight,
		double gridSpacingX,
		double gridSpacingY)
{
	const int p = blockIdx.x * blockDim.x + threadIdx.x;
	const int lane = threadIdx.x & 31;
	const bool valid = (p < pc);

	double init_x = 0.0, init_y = 0.0, init_z = 0.0;
	double sh_x = 0.0, sh_y = 0.0, sh_z = 0.0;
	double pos_gx = 0.0, pos_gy = 0.0, pos_gz = 0.0;
	double local_val = 0.0;

	const int nm = (fc > 1) ? (fc - 1) : 0;
	double* sRow = nullptr;
	const double* dRow = nullptr;

	if (valid)
	{
		init_x = d_initialPos[3 * p    ];
		init_y = d_initialPos[3 * p + 1];
		init_z = d_initialPos[3 * p + 2];

		if (!constParticles)
		{
			sh_x = d_x[posBlock + 3 * p    ];
			sh_y = d_x[posBlock + 3 * p + 1];
			sh_z = d_x[posBlock + 3 * p + 2];

			if (hasMotion)
			{
				const size_t row_off = static_cast<size_t>(p) * static_cast<size_t>(3 * nm);
				sRow = d_suffixDC + row_off;
				dRow = d_deltaPos + row_off;
				for (int i = 0; i < 3 * nm; i++)
				{
					sRow[i] = 0.0;
				}
			}
		}
	}

	const size_t cc_slice_stride = static_cast<size_t>(diam) * static_cast<size_t>(diam);
	const size_t cc_part_off = valid
			? (static_cast<size_t>(p) * static_cast<size_t>(fc) * cc_slice_stride)
			: 0;

	for (int f = firstFrame; f <= lastFrame; f++)
	{
		double w_phi = 0.0, w_theta = 0.0, w_psi = 0.0;
		double w_dx = 0.0, w_dy = 0.0;
		double lin_g0 = 0.0, lin_g1 = 0.0, lin_g2 = 0.0;

		const int def_rel_f = perFrame2DDef ? (f * dc) : 0;

		if (valid)
		{
			const AlignGpuFrameMats fm = d_frameMats[f];

			const double px = init_x + sh_x;
			const double py = init_y + sh_y;
			const double pz = init_z + sh_z;

			const size_t orig2d_idx = (static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f)) * 2ULL;
			const double p0x = d_original2DPos[orig2d_idx    ];
			const double p0y = d_original2DPos[orig2d_idx + 1];

			const double plx = fm.p00 * px + fm.p01 * py + fm.p02 * pz + fm.p03;
			const double ply = fm.p10 * px + fm.p11 * py + fm.p12 * pz + fm.p13;

			double def_x_val = 0.0, def_y_val = 0.0;
			double mx_x = 0.0, mx_y = 0.0;
			double my_x = 0.0, my_y = 0.0;

			// Spline cached basis values for gradient update
			int cell_x = 0, cell_y = 0;
			double vx0 = 0.0, vx1 = 0.0, vx2 = 0.0, vx3 = 0.0;
			double vy0 = 0.0, vy1 = 0.0, vy2 = 0.0, vy3 = 0.0;
			double rx = 0.0, ry = 0.0;

			if (defType == 1)
			{
				const double* dp_params = d_x + defBlock + def_rel_f;
				const double axx = dp_params[0];
				const double axy = dp_params[1];
				const double ayy = dp_params[2];
				rx = plx - imageCentreX;
				ry = ply - imageCentreY;
				def_x_val = axx * rx;
				def_y_val = axy * rx + ayy * ry;
				mx_x = axx; mx_y = axy;
				my_x = 0.0; my_y = ayy;
			}
			else if (defType == 2)
			{
				const double* dp_params = d_x + defBlock + def_rel_f;
				double pl_gx = plx / gridSpacingX;
				double pl_gy = ply / gridSpacingY;
				const double eps = 1e-10;
				const double max_gx = static_cast<double>(gridWidth - 1) - eps;
				const double max_gy = static_cast<double>(gridHeight - 1) - eps;
				if (pl_gx < 0.0) pl_gx = 0.0;
				else if (pl_gx > max_gx) pl_gx = max_gx;
				if (pl_gy < 0.0) pl_gy = 0.0;
				else if (pl_gy > max_gy) pl_gy = max_gy;

				cell_x = static_cast<int>(pl_gx);
				cell_y = static_cast<int>(pl_gy);

				const double fx = pl_gx - static_cast<double>(cell_x);
				const double fx2 = fx * fx;
				const double fx3 = fx2 * fx;
				const double fy = pl_gy - static_cast<double>(cell_y);
				const double fy2 = fy * fy;
				const double fy3 = fy2 * fy;

				vx0 = 1.0 - 3.0 * fx2 + 2.0 * fx3;
				vx1 =       3.0 * fx2 - 2.0 * fx3;
				vx2 =  fx - 2.0 * fx2 +       fx3;
				vx3 =           - fx2 +       fx3;

				vy0 = 1.0 - 3.0 * fy2 + 2.0 * fy3;
				vy1 =       3.0 * fy2 - 2.0 * fy3;
				vy2 =  fy - 2.0 * fy2 +       fy3;
				vy3 =           - fy2 +       fy3;

				const double dx0 = -6.0 * fx + 6.0 * fx2;
				const double dx1 =  6.0 * fx - 6.0 * fx2;
				const double dx2 = 1.0 - 4.0 * fx + 3.0 * fx2;
				const double dx3 =     - 2.0 * fx + 3.0 * fx2;

				const double dy0 = -6.0 * fy + 6.0 * fy2;
				const double dy1 =  6.0 * fy - 6.0 * fy2;
				const double dy2 = 1.0 - 4.0 * fy + 3.0 * fy2;
				const double dy3 =     - 2.0 * fy + 3.0 * fy2;

				const int gw = gridWidth;
				const int gh = gridHeight;

				#pragma unroll
				for (int dim = 0; dim < 2; dim++)
				{
					const int base_dim = dim * gh * gw;
					const double* d00 = dp_params + 4 * (base_dim + (cell_y    ) * gw + (cell_x    ));
					const double* d01 = dp_params + 4 * (base_dim + (cell_y + 1) * gw + (cell_x    ));
					const double* d10 = dp_params + 4 * (base_dim + (cell_y    ) * gw + (cell_x + 1));
					const double* d11 = dp_params + 4 * (base_dim + (cell_y + 1) * gw + (cell_x + 1));

					// F * vy
					const double fvy0 = d00[0] * vy0 + d01[0] * vy1 + d00[2] * vy2 + d01[2] * vy3;
					const double fvy1 = d10[0] * vy0 + d11[0] * vy1 + d10[2] * vy2 + d11[2] * vy3;
					const double fvy2 = d00[1] * vy0 + d01[1] * vy1 + d00[3] * vy2 + d01[3] * vy3;
					const double fvy3 = d10[1] * vy0 + d11[1] * vy1 + d10[3] * vy2 + d11[3] * vy3;

					// F * dy
					const double fdy0 = d00[0] * dy0 + d01[0] * dy1 + d00[2] * dy2 + d01[2] * dy3;
					const double fdy1 = d10[0] * dy0 + d11[0] * dy1 + d10[2] * dy2 + d11[2] * dy3;
					const double fdy2 = d00[1] * dy0 + d01[1] * dy1 + d00[3] * dy2 + d01[3] * dy3;
					const double fdy3 = d10[1] * dy0 + d11[1] * dy1 + d10[3] * dy2 + d11[3] * dy3;

					const double dv = vx0 * fvy0 + vx1 * fvy1 + vx2 * fvy2 + vx3 * fvy3;
					const double gx_d = (dx0 * fvy0 + dx1 * fvy1 + dx2 * fvy2 + dx3 * fvy3) / gridSpacingX;
					const double gy_d = (vx0 * fdy0 + vx1 * fdy1 + vx2 * fdy2 + vx3 * fdy3) / gridSpacingY;

					if (dim == 0)
					{
						def_x_val = dv;
						mx_x = gx_d;
						my_x = gy_d;
					}
					else
					{
						def_y_val = dv;
						mx_y = gx_d;
						my_y = gy_d;
					}
				}
			}

			const double dp_x = (plx + def_x_val) - p0x;
			const double dp_y = (ply + def_y_val) - p0y;

			const double dx_img = (dp_x + static_cast<double>(maxRange)) * paddingFactor + 3.0;
			const double dy_img = (dp_y + static_cast<double>(maxRange)) * paddingFactor + 3.0;

			double g0x = 0.0, g0y = 0.0, g0z = 0.0;

			if (dx_img > 1.0 && dx_img < static_cast<double>(diam - 2) &&
			    dy_img > 1.0 && dy_img < static_cast<double>(diam - 2))
			{
				double gv_x, gv_y, gv_z;
				cubicXYGradAndValueRawFP64(
						d_CCs + cc_part_off + static_cast<size_t>(f) * cc_slice_stride,
						diam, dx_img, dy_img,
						gv_x, gv_y, gv_z);
				g0x -= paddingFactor * gv_x;
				g0y -= paddingFactor * gv_y;
				g0z -= gv_z;
			}

			const double dpl = sqrt(dp_x * dp_x + dp_y * dp_y);
			if (dpl > static_cast<double>(maxRange) && rangeRegulariser != 0.0)
			{
				const double d = dpl - static_cast<double>(maxRange);
				g0z += rangeRegulariser * d * d;
				g0x += 2.0 * rangeRegulariser * d * dp_x / dpl;
				g0y += 2.0 * rangeRegulariser * d * dp_y / dpl;
			}

			local_val += g0z;

			double gx = g0x;
			double gy = g0y;
			if (defType != 0)
			{
				gx = (mx_x + 1.0) * g0x + mx_y * g0y;
				gy = my_x * g0x + (my_y + 1.0) * g0y;
			}

			if (defType == 1)
			{
				lin_g0 = rx * g0x;
				lin_g1 = rx * g0y;
				lin_g2 = ry * g0y;
			}
			else if (defType == 2)
			{
				double* dst_def = d_gradAndCost + defBlock + def_rel_f;
				const int gw = gridWidth;
				const int gh = gridHeight;

				#pragma unroll
				for (int dim = 0; dim < 2; dim++)
				{
					const double g0d = (dim == 0) ? g0x : g0y;
					if (g0d == 0.0) continue;

					const int base_dim = dim * gh * gw;
					double* g00 = dst_def + 4 * (base_dim + (cell_y    ) * gw + (cell_x    ));
					double* g10 = dst_def + 4 * (base_dim + (cell_y    ) * gw + (cell_x + 1));
					double* g01 = dst_def + 4 * (base_dim + (cell_y + 1) * gw + (cell_x    ));
					double* g11 = dst_def + 4 * (base_dim + (cell_y + 1) * gw + (cell_x + 1));

					atomicAddDouble(g00 + 0, vx0 * vy0 * g0d);
					atomicAddDouble(g00 + 1, vx2 * vy0 * g0d);
					atomicAddDouble(g00 + 2, vx0 * vy2 * g0d);
					atomicAddDouble(g00 + 3, vx2 * vy2 * g0d);

					atomicAddDouble(g10 + 0, vx1 * vy0 * g0d);
					atomicAddDouble(g10 + 1, vx3 * vy0 * g0d);
					atomicAddDouble(g10 + 2, vx1 * vy2 * g0d);
					atomicAddDouble(g10 + 3, vx3 * vy2 * g0d);

					atomicAddDouble(g01 + 0, vx0 * vy1 * g0d);
					atomicAddDouble(g01 + 1, vx2 * vy1 * g0d);
					atomicAddDouble(g01 + 2, vx0 * vy3 * g0d);
					atomicAddDouble(g01 + 3, vx2 * vy3 * g0d);

					atomicAddDouble(g11 + 0, vx1 * vy1 * g0d);
					atomicAddDouble(g11 + 1, vx3 * vy1 * g0d);
					atomicAddDouble(g11 + 2, vx1 * vy3 * g0d);
					atomicAddDouble(g11 + 3, vx3 * vy3 * g0d);
				}
			}

			if (alignFirstFrame || f > 0)
			{
				if (!constAngles)
				{
					const double pl_phi_x   = fm.phi00 * px + fm.phi01 * py + fm.phi02 * pz + fm.phi03;
					const double pl_phi_y   = fm.phi10 * px + fm.phi11 * py + fm.phi12 * pz + fm.phi13;
					const double pl_theta_x = fm.th00  * px + fm.th01  * py + fm.th02  * pz + fm.th03;
					const double pl_theta_y = fm.th10  * px + fm.th11  * py + fm.th12  * pz + fm.th13;
					const double pl_psi_x   = fm.psi00 * px + fm.psi01 * py + fm.psi02 * pz + fm.psi03;
					const double pl_psi_y   = fm.psi10 * px + fm.psi11 * py + fm.psi12 * pz + fm.psi13;

					w_phi   = angleScale * (pl_phi_x   * gx + pl_phi_y   * gy);
					w_theta = angleScale * (pl_theta_x * gx + pl_theta_y * gy);
					w_psi   = angleScale * (pl_psi_x   * gx + pl_psi_y   * gy);
				}
				if (!constShifts)
				{
					w_dx = gx;
					w_dy = gy;
				}
			}

			if (!constParticles)
			{
				const double dcx = fm.p00 * gx + fm.p10 * gy;
				const double dcy = fm.p01 * gx + fm.p11 * gy;
				const double dcz = fm.p02 * gx + fm.p12 * gy;

				pos_gx += dcx;
				pos_gy += dcy;
				pos_gz += dcz;

				if (hasMotion)
				{
					if (f >= 1)
					{
						const int mIdx = 3 * (f - 1);
						sRow[mIdx    ] = dcx;
						sRow[mIdx + 1] = dcy;
						sRow[mIdx + 2] = dcz;
					}
					if (f < fc - 1)
					{
						sh_x += dRow[3 * f    ];
						sh_y += dRow[3 * f + 1];
						sh_z += dRow[3 * f + 2];
					}
				}
			}
		}

		// Warp-level reduction for shared per-frame gradients (32x less atomic traffic)
		if (alignFirstFrame || f > 0)
		{
			int offset = alignFirstFrame ? (fs * f) : (fs * (f - 1));
			if (!constAngles)
			{
				w_phi   = warpReduceSumDouble(w_phi);
				w_theta = warpReduceSumDouble(w_theta);
				w_psi   = warpReduceSumDouble(w_psi);
				if (lane == 0)
				{
					if (w_phi   != 0.0) atomicAddDouble(d_gradAndCost + offset    , w_phi);
					if (w_theta != 0.0) atomicAddDouble(d_gradAndCost + offset + 1, w_theta);
					if (w_psi   != 0.0) atomicAddDouble(d_gradAndCost + offset + 2, w_psi);
				}
				offset += 3;
			}
			if (!constShifts)
			{
				w_dx = warpReduceSumDouble(w_dx);
				w_dy = warpReduceSumDouble(w_dy);
				if (lane == 0)
				{
					if (w_dx != 0.0) atomicAddDouble(d_gradAndCost + offset    , w_dx);
					if (w_dy != 0.0) atomicAddDouble(d_gradAndCost + offset + 1, w_dy);
				}
			}
		}

		if (defType == 1)
		{
			lin_g0 = warpReduceSumDouble(lin_g0);
			lin_g1 = warpReduceSumDouble(lin_g1);
			lin_g2 = warpReduceSumDouble(lin_g2);
			if (lane == 0)
			{
				double* dst_def = d_gradAndCost + defBlock + def_rel_f;
				if (lin_g0 != 0.0) atomicAddDouble(dst_def + 0, lin_g0);
				if (lin_g1 != 0.0) atomicAddDouble(dst_def + 1, lin_g1);
				if (lin_g2 != 0.0) atomicAddDouble(dst_def + 2, lin_g2);
			}
		}
	}

	// Warp-reduce total cost into d_gradAndCost[xs]
	local_val = warpReduceSumDouble(local_val);
	if (lane == 0 && local_val != 0.0)
	{
		atomicAddDouble(d_gradAndCost + xs, local_val);
	}

	if (valid && !constParticles)
	{
		// Disjoint per-particle ownership: direct store with zero race
		d_gradAndCost[posBlock + 3 * p    ] = pos_gx;
		d_gradAndCost[posBlock + 3 * p + 1] = pos_gy;
		d_gradAndCost[posBlock + 3 * p + 2] = pos_gz;

		if (hasMotion)
		{
			// In-place suffix sum: S[m] = sum_{f=m+1}^{fc-1} dC_dPos[f]
			for (int m = nm - 2; m >= 0; m--)
			{
				sRow[3 * m    ] += sRow[3 * (m + 1)    ];
				sRow[3 * m + 1] += sRow[3 * (m + 1) + 1];
				sRow[3 * m + 2] += sRow[3 * (m + 1) + 2];
			}
		}
	}
}

} // anonymous namespace

// =============================================================================
// Phase A Entry Point: gpuComputeCroppedCCs
// =============================================================================

bool gpuComputeCroppedCCs(
		const ParticleSet& dataSet,
		const std::vector<ParticleIndex>& partIndices,
		const Tomogram& tomogram,
		const AberrationsCache& aberrationsCache,
		const TomoReferenceMap& referenceMap,
		const BufferedImage<float>& freqWeights,
		const BufferedImage<float>& doseWeights,
		const std::vector<int>& sequence,
		const BufferedImage<int>& xRanges,
		int maxRange,
		bool flip_value,
		int num_threads,
		double paddingFactor,
		Prediction::HalfSet halfSet,
		std::vector<BufferedImage<double>>& outCCs,
		bool verbose)
{
	const int s = referenceMap.getBoxSize();
	const int sh = s / 2 + 1;
	const int s_act = static_cast<int>(s * paddingFactor);
	const int sh_act = s_act / 2 + 1;
	const int pc = static_cast<int>(partIndices.size());
	const int fc = tomogram.frameCount;
	const int diam = static_cast<int>(2 * maxRange * paddingFactor) + 6;
	const int border = static_cast<int>(s * paddingFactor - diam) / 2;
	const int w0_u = s_act - 2 * border;

	const int w0 = tomogram.stack.xdim;
	const int h0 = tomogram.stack.ydim;

	if (s < 4 || s_act < 4 || (s_act & 1) != 0 || diam < 6 || border < 0 || w0_u < diam ||
	    fc <= 0 || w0 <= 0 || h0 <= 0 || tomogram.stack.data == nullptr ||
	    static_cast<int>(sequence.size()) < fc ||
	    referenceMap.image_FS.size() < 2)
	{
		return false;
	}

	for (int h = 0; h < 2; h++)
	{
		if (referenceMap.image_FS[h].xdim != sh ||
		    referenceMap.image_FS[h].ydim != s ||
		    referenceMap.image_FS[h].zdim != s)
		{
			return false;
		}
	}

	if (pc == 0)
	{
		outCCs.clear();
		return true;
	}

	// Validate aberration cache dimensions match box size
	const int gc_sym = aberrationsCache.hasSymmetrical ? static_cast<int>(aberrationsCache.symmetrical.size()) : 0;
	const int gc_anti = aberrationsCache.hasAntisymmetrical ? static_cast<int>(aberrationsCache.phaseShift.size()) : 0;

	if (aberrationsCache.hasSymmetrical)
	{
		for (int g = 0; g < gc_sym; g++)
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
		for (int g = 0; g < gc_anti; g++)
		{
			if (aberrationsCache.phaseShift[g].ydim != s || aberrationsCache.phaseShift[g].xdim != sh)
			{
				REPORT_ERROR_STR("Prediction::predictModulated: wrong cached phase-shift size. Box size: "
						<< s << ", cache size: " << aberrationsCache.phaseShift[g].ydim);
			}
		}
	}

	// 1. Build deterministic list of visible (p, ft) slice descriptors on host
	std::vector<std::vector<AlignCcSliceMeta>> perPartSlices(pc);
	const int prep_threads = std::max(1, std::min(num_threads, pc));

	#pragma omp parallel for num_threads(prep_threads) schedule(static)
	for (int p = 0; p < pc; p++)
	{
		const ParticleIndex part_id = partIndices[p];
		const std::vector<gravis::d3Vector> traj = dataSet.getTrajectoryInPixels(
				part_id, fc, tomogram.centre, tomogram.optics.pixelSize);
		const gravis::d3Vector staticPos = dataSet.getPosition(part_id, tomogram.centre, true);
		const gravis::d4Matrix particleToTomo = dataSet.getMatrix4x4(part_id, tomogram.centre, s, s, s);

		const int hs0 = dataSet.getHalfSet(part_id);
		const int hs = (halfSet == Prediction::OppositeHalf) ? (1 - hs0) : hs0;
		const int og = dataSet.getOpticsGroup(part_id);

		std::vector<AlignCcSliceMeta>& dst = perPartSlices[p];
		dst.reserve(fc);

		for (int ft = 0; ft < fc; ft++)
		{
			const int f = sequence[ft];
			if (!tomogram.isVisible(traj[f], f, s / 2.0))
			{
				continue;
			}

			const gravis::d2Vector center2D = tomogram.projectPoint(traj[f], f);
			const double ox_d = std::round(center2D.x) - static_cast<double>(s / 2);
			const double oy_d = std::round(center2D.y) - static_cast<double>(s / 2);

			gravis::d4Matrix projCut = tomogram.projectionMatrices[f];
			projCut(0, 3) += static_cast<double>(s / 2) - center2D.x;
			projCut(1, 3) += static_cast<double>(s / 2) - center2D.y;

			const gravis::d4Matrix projPart = projCut * particleToTomo;

			AlignCcSliceMeta m;
			std::memset(&m, 0, sizeof(m));
			m.p = p;
			m.ft = ft;
			m.frame = f;
			m.origin_x = static_cast<int>(ox_d);
			m.origin_y = static_cast<int>(oy_d);
			m.hs = hs;
			m.og = og;
			m.posInNew_x = center2D.x - ox_d;
			m.posInNew_y = center2D.y - oy_d;

			m.pt00 = projPart(0, 0); m.pt01 = projPart(1, 0);
			m.pt10 = projPart(0, 1); m.pt11 = projPart(1, 1);
			m.pt20 = projPart(0, 2); m.pt21 = projPart(1, 2);

			const CTF ctf = tomogram.getCtf(f, staticPos);
			m.K1 = ctf.getK1();
			m.K2 = ctf.getK2();
			m.K3 = ctf.getK3();
			m.K4 = ctf.getK4();
			m.K5 = ctf.getK5();
			m.Axx = ctf.getAxx();
			m.Axy = ctf.getAxy();
			m.Ayy = ctf.getAyy();
			m.dose = ctf.dose;
			m.scale = ctf.scale;
			bool hasMag = false;
			RFLOAT m00 = 1.0, m01 = 0.0, m10 = 0.0, m11 = 1.0;
			ctf.getMagMatrixCoeffs(hasMag, m00, m01, m10, m11);
			m.hasMag = hasMag ? 1 : 0;
			m.m00 = static_cast<double>(m00);
			m.m01 = static_cast<double>(m01);
			m.m10 = static_cast<double>(m10);
			m.m11 = static_cast<double>(m11);

			dst.push_back(m);
		}
	}

	size_t totalVisible = 0;
	for (int p = 0; p < pc; p++)
	{
		for (const auto& m : perPartSlices[p])
		{
			if (m.hs != 0 && m.hs != 1)
			{
				REPORT_ERROR_STR("relion_tomo_align GPU: invalid halfSet index " << m.hs);
			}
			if (aberrationsCache.hasSymmetrical && (m.og < 0 || m.og >= gc_sym))
			{
				return false;
			}
			if (aberrationsCache.hasAntisymmetrical && (m.og < 0 || m.og >= gc_anti))
			{
				return false;
			}
		}
		totalVisible += perPartSlices[p].size();
	}

	std::vector<AlignCcSliceMeta> visibleSlices;
	visibleSlices.reserve(totalVisible);
	for (int p = 0; p < pc; p++)
	{
		visibleSlices.insert(visibleSlices.end(), perPartSlices[p].begin(), perPartSlices[p].end());
	}
	perPartSlices.clear();
	perPartSlices.shrink_to_fit();

	if (totalVisible == 0)
	{
		outCCs.resize(pc);
		for (int p = 0; p < pc; p++)
		{
			outCCs[p] = BufferedImage<double>(diam, diam, fc);
			outCCs[p].fill(0.0);
		}
		return true;
	}

	// 2. Pre-flight VRAM check & static per-tomogram uploads (before touching outCCs)
	const size_t free_vram_init = queryFreeVramBytes();
	if (free_vram_init < 128ULL * 1024ULL * 1024ULL)
	{
		if (verbose)
		{
			std::cerr << "WARNING: relion_tomo_align GPU Phase A: insufficient free VRAM ("
			          << (free_vram_init / (1024ULL * 1024ULL)) << " MiB); falling back to CPU." << std::endl;
		}
		return false;
	}

	const size_t ref_half_bytes = static_cast<size_t>(sh) * static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(cuComplex);
	const size_t wf_bytes = static_cast<size_t>(sh) * static_cast<size_t>(s) * static_cast<size_t>(fc) * sizeof(float);
	const size_t xrng_bytes = static_cast<size_t>(s) * static_cast<size_t>(fc) * sizeof(int);
	const size_t sym_bytes = aberrationsCache.hasSymmetrical
			? (static_cast<size_t>(gc_sym) * static_cast<size_t>(sh) * static_cast<size_t>(s) * sizeof(double))
			: 0;
	const size_t anti_bytes = aberrationsCache.hasAntisymmetrical
			? (static_cast<size_t>(gc_anti) * static_cast<size_t>(sh) * static_cast<size_t>(s) * sizeof(cuComplex))
			: 0;
	const size_t stack_bytes = static_cast<size_t>(w0) * static_cast<size_t>(h0) * static_cast<size_t>(fc) * sizeof(float);

	const size_t static_bytes = 2 * ref_half_bytes + 2 * wf_bytes + xrng_bytes + sym_bytes + anti_bytes;
	const size_t per_slice_bytes =
			static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float) +
			static_cast<size_t>(sh) * static_cast<size_t>(s) * sizeof(cuComplex) +
			static_cast<size_t>(sh_act) * static_cast<size_t>(s_act) * sizeof(cuComplex) +
			static_cast<size_t>(s_act) * static_cast<size_t>(s_act) * sizeof(float) +
			static_cast<size_t>(diam) * static_cast<size_t>(diam) * sizeof(double) +
			sizeof(AlignCcSliceMeta);

	if (static_bytes + 4 * per_slice_bytes > static_cast<size_t>(0.80 * static_cast<double>(free_vram_init)))
	{
		if (verbose)
		{
			std::cerr << "WARNING: relion_tomo_align GPU Phase A: reference/tables exceed VRAM headroom; falling back to CPU." << std::endl;
		}
		return false;
	}

	cuComplex* d_ref0 = nullptr;
	cuComplex* d_ref1 = nullptr;
	float* d_freqWeights = nullptr;
	float* d_doseWeights = nullptr;
	int* d_xRanges = nullptr;
	double* d_symmetrical = nullptr;
	cuComplex* d_phaseShift = nullptr;
	float* d_tomo_stack = nullptr;

	float* d_rs_batch = nullptr;
	cuComplex* d_fs_raw = nullptr;
	cuComplex* d_cc_fs_padded = nullptr;
	float* d_cc_rs_padded = nullptr;
	double* d_cc_out = nullptr;
	AlignCcSliceMeta* d_meta = nullptr;

	cufftHandle plan_r2c = 0;
	cufftHandle plan_c2r = 0;
	bool has_plan_r2c = false;
	bool has_plan_c2r = false;

	auto cleanup = [&]() {
		if (has_plan_c2r) { cufftDestroy(plan_c2r); has_plan_c2r = false; }
		if (has_plan_r2c) { cufftDestroy(plan_r2c); has_plan_r2c = false; }
		safeCudaFree(d_meta);
		safeCudaFree(d_cc_out);
		safeCudaFree(d_cc_rs_padded);
		safeCudaFree(d_cc_fs_padded);
		safeCudaFree(d_fs_raw);
		safeCudaFree(d_rs_batch);
		safeCudaFree(d_tomo_stack);
		safeCudaFree(d_phaseShift);
		safeCudaFree(d_symmetrical);
		safeCudaFree(d_xRanges);
		safeCudaFree(d_doseWeights);
		safeCudaFree(d_freqWeights);
		safeCudaFree(d_ref1);
		safeCudaFree(d_ref0);
	};

	// Upload BOTH half-set references strictly separately
	if (!checkCudaPreFlight(cudaMalloc(&d_ref0, ref_half_bytes), "cudaMalloc(ref0)", verbose) ||
	    !checkCudaPreFlight(cudaMalloc(&d_ref1, ref_half_bytes), "cudaMalloc(ref1)", verbose) ||
	    !checkCudaPreFlight(cudaMemcpy(d_ref0, referenceMap.image_FS[0].data, ref_half_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(ref0)", verbose) ||
	    !checkCudaPreFlight(cudaMemcpy(d_ref1, referenceMap.image_FS[1].data, ref_half_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(ref1)", verbose) ||
	    !checkCudaPreFlight(cudaMalloc(&d_freqWeights, wf_bytes), "cudaMalloc(freqWeights)", verbose) ||
	    !checkCudaPreFlight(cudaMemcpy(d_freqWeights, freqWeights.data, wf_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(freqWeights)", verbose) ||
	    !checkCudaPreFlight(cudaMalloc(&d_doseWeights, wf_bytes), "cudaMalloc(doseWeights)", verbose) ||
	    !checkCudaPreFlight(cudaMemcpy(d_doseWeights, doseWeights.data, wf_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(doseWeights)", verbose) ||
	    !checkCudaPreFlight(cudaMalloc(&d_xRanges, xrng_bytes), "cudaMalloc(xRanges)", verbose) ||
	    !checkCudaPreFlight(cudaMemcpy(d_xRanges, xRanges.data, xrng_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(xRanges)", verbose))
	{
		cleanup();
		return false;
	}

	if (aberrationsCache.hasSymmetrical && sym_bytes > 0)
	{
		const size_t og_elems = static_cast<size_t>(sh) * static_cast<size_t>(s);
		std::vector<double> h_sym(static_cast<size_t>(gc_sym) * og_elems);
		for (int g = 0; g < gc_sym; g++)
		{
			std::memcpy(h_sym.data() + static_cast<size_t>(g) * og_elems,
			            aberrationsCache.symmetrical[g].data,
			            og_elems * sizeof(double));
		}
		if (!checkCudaPreFlight(cudaMalloc(&d_symmetrical, sym_bytes), "cudaMalloc(symmetrical)", verbose) ||
		    !checkCudaPreFlight(cudaMemcpy(d_symmetrical, h_sym.data(), sym_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(symmetrical)", verbose))
		{
			cleanup();
			return false;
		}
	}

	if (aberrationsCache.hasAntisymmetrical && anti_bytes > 0)
	{
		const size_t og_elems = static_cast<size_t>(sh) * static_cast<size_t>(s);
		std::vector<cuComplex> h_anti(static_cast<size_t>(gc_anti) * og_elems);
		for (int g = 0; g < gc_anti; g++)
		{
			std::memcpy(h_anti.data() + static_cast<size_t>(g) * og_elems,
			            aberrationsCache.phaseShift[g].data,
			            og_elems * sizeof(cuComplex));
		}
		if (!checkCudaPreFlight(cudaMalloc(&d_phaseShift, anti_bytes), "cudaMalloc(phaseShift)", verbose) ||
		    !checkCudaPreFlight(cudaMemcpy(d_phaseShift, h_anti.data(), anti_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(phaseShift)", verbose))
		{
			cleanup();
			return false;
		}
	}

	// Upload tomogram.stack once ONLY if it fits within 60% of live free VRAM; otherwise stream per batch
	bool tomo_resident = false;
	const size_t free_after_tables = queryFreeVramBytes();
	if (stack_bytes <= static_cast<size_t>(0.60 * static_cast<double>(free_after_tables)) &&
	    stack_bytes + 8 * per_slice_bytes <= static_cast<size_t>(0.80 * static_cast<double>(free_after_tables)))
	{
		if (cudaMalloc(&d_tomo_stack, stack_bytes) == cudaSuccess)
		{
			if (cudaMemcpy(d_tomo_stack, tomogram.stack.data, stack_bytes, cudaMemcpyHostToDevice) == cudaSuccess)
			{
				tomo_resident = true;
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
		}
	}

	// Dynamically size batch B from remaining live free VRAM (halving gracefully on fragmentation)
	const size_t free_for_batch = queryFreeVramBytes();
	const size_t batch_budget = static_cast<size_t>(0.50 * static_cast<double>(free_for_batch));
	// Conservative 2.5x multiplier to cover cuFFT internal workareas for both R2C and C2R plans
	size_t max_b_est = batch_budget / std::max<size_t>(1, per_slice_bytes * 5 / 2);
	int batch_cap = static_cast<int>(std::min<size_t>(totalVisible, std::min<size_t>(max_b_est, 512)));
	if (batch_cap < 1) batch_cap = 1;

	bool batch_ready = false;
	while (batch_cap >= 1)
	{
		const size_t rs_bytes = static_cast<size_t>(batch_cap) * static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float);
		const size_t fs_bytes = static_cast<size_t>(batch_cap) * static_cast<size_t>(sh) * static_cast<size_t>(s) * sizeof(cuComplex);
		const size_t cc_fs_bytes = static_cast<size_t>(batch_cap) * static_cast<size_t>(sh_act) * static_cast<size_t>(s_act) * sizeof(cuComplex);
		const size_t cc_rs_bytes = static_cast<size_t>(batch_cap) * static_cast<size_t>(s_act) * static_cast<size_t>(s_act) * sizeof(float);
		const size_t cc_out_bytes = static_cast<size_t>(batch_cap) * static_cast<size_t>(diam) * static_cast<size_t>(diam) * sizeof(double);
		const size_t meta_bytes = static_cast<size_t>(batch_cap) * sizeof(AlignCcSliceMeta);

		int n_r2c[2] = {s, s};
		int n_c2r[2] = {s_act, s_act};

		if (cudaMalloc(&d_rs_batch, rs_bytes) == cudaSuccess &&
		    cudaMalloc(&d_fs_raw, fs_bytes) == cudaSuccess &&
		    cudaMalloc(&d_cc_fs_padded, cc_fs_bytes) == cudaSuccess &&
		    cudaMalloc(&d_cc_rs_padded, cc_rs_bytes) == cudaSuccess &&
		    cudaMalloc(&d_cc_out, cc_out_bytes) == cudaSuccess &&
		    cudaMalloc(&d_meta, meta_bytes) == cudaSuccess &&
		    cudaMemset(d_rs_batch, 0, rs_bytes) == cudaSuccess &&
		    cudaMemset(d_cc_fs_padded, 0, cc_fs_bytes) == cudaSuccess &&
		    cufftPlanMany(&plan_r2c, 2, n_r2c, nullptr, 1, 0, nullptr, 1, 0, CUFFT_R2C, batch_cap) == CUFFT_SUCCESS)
		{
			has_plan_r2c = true;
			if (cufftPlanMany(&plan_c2r, 2, n_c2r, nullptr, 1, 0, nullptr, 1, 0, CUFFT_C2R, batch_cap) == CUFFT_SUCCESS)
			{
				has_plan_c2r = true;
				batch_ready = true;
				break;
			}
		}

		cudaGetLastError();
		if (has_plan_c2r) { cufftDestroy(plan_c2r); has_plan_c2r = false; }
		if (has_plan_r2c) { cufftDestroy(plan_r2c); has_plan_r2c = false; }
		safeCudaFree(d_meta);
		safeCudaFree(d_cc_out);
		safeCudaFree(d_cc_rs_padded);
		safeCudaFree(d_cc_fs_padded);
		safeCudaFree(d_fs_raw);
		safeCudaFree(d_rs_batch);

		if (batch_cap == 1) break;
		batch_cap = std::max(1, batch_cap / 2);
	}

	if (!batch_ready)
	{
		if (verbose)
		{
			std::cerr << "WARNING: relion_tomo_align GPU Phase A: failed to allocate batch buffers/cuFFT plans; falling back to CPU." << std::endl;
		}
		cleanup();
		return false;
	}

	// 3. Allocate & zero host output CCs (non-visible frames strictly remain 0.0 at slice ft)
	outCCs.resize(pc);
	for (int p = 0; p < pc; p++)
	{
		outCCs[p] = BufferedImage<double>(diam, diam, fc);
		outCCs[p].fill(0.0);
	}

	std::vector<double> h_cc_out(static_cast<size_t>(batch_cap) * static_cast<size_t>(diam) * static_cast<size_t>(diam));
	std::vector<float> h_rs_batch;
	if (!tomo_resident)
	{
		h_rs_batch.resize(static_cast<size_t>(batch_cap) * static_cast<size_t>(s) * static_cast<size_t>(s));
	}

	if (verbose)
	{
		Log::beginProgress("Computing cross correlations", static_cast<int>((totalVisible + batch_cap - 1) / batch_cap));
	}

	const float ccScale = flip_value ? -1.0f : 1.0f;
	const double pixelSize = tomogram.optics.pixelSize;
	const int half_s = s / 2;
	const size_t diam2 = static_cast<size_t>(diam) * static_cast<size_t>(diam);
	int batch_idx = 0;

	for (size_t offset = 0; offset < totalVisible; offset += static_cast<size_t>(batch_cap))
	{
		const int cur_n = static_cast<int>(std::min<size_t>(static_cast<size_t>(batch_cap), totalVisible - offset));
		const AlignCcSliceMeta* batch_meta = visibleSlices.data() + offset;

		if (verbose)
		{
			Log::updateProgress(batch_idx);
		}
		batch_idx++;

		requireCudaRuntime(
				cudaMemcpy(d_meta, batch_meta, static_cast<size_t>(cur_n) * sizeof(AlignCcSliceMeta), cudaMemcpyHostToDevice),
				"cudaMemcpy(d_meta)");

		// Kernel 1: Extract + 5px cosine cropCircle + center shift
		if (tomo_resident)
		{
			alignExtractAndCropCenterKernel<<<cur_n, 256>>>(
					d_tomo_stack, w0, h0, s, d_meta, d_rs_batch);
			requireCudaRuntime(cudaGetLastError(), "alignExtractAndCropCenterKernel");
		}
		else
		{
			const int ext_threads = std::max(1, std::min(num_threads, cur_n));
			#pragma omp parallel for num_threads(ext_threads) schedule(static)
			for (int k = 0; k < cur_n; k++)
			{
				const AlignCcSliceMeta& m = batch_meta[k];
				const float* frame_ptr = tomogram.stack.data +
						static_cast<size_t>(m.frame) * static_cast<size_t>(w0) * static_cast<size_t>(h0);
				float* dst = h_rs_batch.data() + static_cast<size_t>(k) * static_cast<size_t>(s) * static_cast<size_t>(s);
				for (int y_out = 0; y_out < s; y_out++)
				{
					const int y_in = (y_out + half_s) % s;
					int sy = y_in + m.origin_y;
					if (sy < 0) sy = 0;
					else if (sy >= h0) sy = h0 - 1;
					const float* src_row = frame_ptr + static_cast<size_t>(sy) * static_cast<size_t>(w0);
					float* dst_row = dst + static_cast<size_t>(y_out) * static_cast<size_t>(s);
					for (int x_out = 0; x_out < s; x_out++)
					{
						const int x_in = (x_out + half_s) % s;
						int sx = x_in + m.origin_x;
						if (sx < 0) sx = 0;
						else if (sx >= w0) sx = w0 - 1;
						dst_row[x_out] = src_row[sx];
					}
				}
			}

			requireCudaRuntime(
					cudaMemcpy(d_rs_batch, h_rs_batch.data(),
							static_cast<size_t>(cur_n) * static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float),
							cudaMemcpyHostToDevice),
					"cudaMemcpy(d_rs_batch)");

			alignCropCircleInplaceCenteredKernel<<<cur_n, 256>>>(s, d_rs_batch);
			requireCudaRuntime(cudaGetLastError(), "alignCropCircleInplaceCenteredKernel");
		}

		// Batched 2D R2C FFT (s x s)
		requireCufftRuntime(cufftExecR2C(plan_r2c, d_rs_batch, d_fs_raw), "cufftExecR2C");

		// Kernel 2: Fused shift + forward project (strict own half) + CTF + aberrations + dose/freq CC + padCorner2D_half
		{
			const dim3 block(16, 16, 1);
			const dim3 grid((sh_act + 15) / 16, (s_act + 15) / 16, cur_n);
			alignPostFftCcKernel<<<grid, block>>>(
					d_fs_raw, d_ref0, d_ref1,
					d_freqWeights, d_doseWeights, d_xRanges,
					d_symmetrical, d_phaseShift, d_meta,
					s, sh, s_act, sh_act, pixelSize, ccScale,
					d_cc_fs_padded);
			requireCudaRuntime(cudaGetLastError(), "alignPostFftCcKernel");
		}

		// Batched 2D C2R FFT (s_act x s_act, unnormalized matching FFT::FwdOnly)
		requireCufftRuntime(cufftExecC2R(plan_c2r, d_cc_fs_padded, d_cc_rs_padded), "cufftExecC2R");

		// Kernel 3: Crop + fftwFullToHumanFull shift + 3px zero border into FP64
		{
			const dim3 block(16, 16, 1);
			const dim3 grid((diam + 15) / 16, (diam + 15) / 16, cur_n);
			alignCropAndShiftCcKernel<<<grid, block>>>(
					d_cc_rs_padded, s_act, border, diam, d_cc_out);
			requireCudaRuntime(cudaGetLastError(), "alignCropAndShiftCcKernel");
		}

		requireCudaRuntime(
				cudaMemcpy(h_cc_out.data(), d_cc_out, static_cast<size_t>(cur_n) * diam2 * sizeof(double), cudaMemcpyDeviceToHost),
				"cudaMemcpy(d_cc_out)");

		for (int k = 0; k < cur_n; k++)
		{
			const AlignCcSliceMeta& m = batch_meta[k];
			double* dst_slice = outCCs[m.p].data + static_cast<size_t>(m.ft) * diam2;
			std::memcpy(dst_slice, h_cc_out.data() + static_cast<size_t>(k) * diam2, diam2 * sizeof(double));
		}
	}

	if (verbose)
	{
		Log::endProgress();
	}

	cleanup();
	return true;
}

// =============================================================================
// Phase B: TomoAlignLbfgsGpuContext Implementation
// =============================================================================

struct TomoAlignLbfgsGpuContext::Impl
{
	bool initialized = false;
	AlignGpuLbfgsConfig cfg;
	bool hasMotion = false;
	int nm = 0;
	int cols = 0;

	int numBlocks = 0;
	int nShared = 0;
	int frameSharedCount = 0;
	bool useBlockPartials = false;
	double centreX = 0.0;
	double centreY = 0.0;

	cudaStream_t stream = nullptr;
	mutable cudaGraphExec_t graphExec = nullptr;
	mutable bool graphCaptureFailed = false;
	mutable uint64_t fastEvalCount = 0;

#ifdef RELION_A2_BATCH_ENABLED
	cublasHandle_t cublas = nullptr;
	void* d_cublas_workspace = nullptr;
#endif

	double* d_CCs = nullptr;
	double* d_initialPos = nullptr;
	double* d_original2DPos = nullptr;
	double* d_basis = nullptr;
	double* d_centProj = nullptr;

	AlignGpuFrameMats* d_frameMats = nullptr;
	double* d_x = nullptr;
	double* d_gradAndCost = nullptr; // xs + 1 doubles: [0..xs-1] = gradDest, [xs] = cost
	double* d_blockPartials = nullptr;

	double* d_x_packed = nullptr;
	double* d_deltaPos = nullptr;
	double* d_suffixDC = nullptr;
	double* d_g_packed = nullptr;

	// Pinned host staging buffers for low-latency async transfers & CUDA Graph capture
	double* h_x_pinned = nullptr;
	double* h_gradAndCost_pinned = nullptr;

	mutable std::vector<AlignGpuFrameMats> h_frameMats;
	mutable std::vector<double> h_gradAndCost;

	template <int DT, bool HM>
	void launchSpecializedDataTerm(cudaStream_t targetStream, double* partialsPtr) const
	{
		constexpr int kThreads = 128;
		alignLbfgsDataTermKernelOpt<DT, HM><<<numBlocks, kThreads, 0, targetStream>>>(
				d_CCs,
				d_initialPos,
				d_original2DPos,
				d_frameMats,
				d_x,
				d_deltaPos,
				d_suffixDC,
				d_gradAndCost,
				partialsPtr,
				nShared,
				frameSharedCount,
				cfg.pc, cfg.fc, cfg.diam,
				cfg.firstFrame, cfg.lastFrame,
				cfg.fs, cfg.xs,
				cfg.posBlock, cfg.defBlock, cfg.dc,
				cfg.constParticles ? 1 : 0,
				cfg.constAngles ? 1 : 0,
				cfg.constShifts ? 1 : 0,
				cfg.perFrame2DDeformation ? 1 : 0,
				cfg.alignFirstFrame ? 1 : 0,
				cfg.maxRange,
				cfg.paddingFactor,
				cfg.rangeRegulariser,
				cfg.angleScale,
				cfg.deform.imageCentreX,
				cfg.deform.imageCentreY,
				cfg.deform.gridWidth,
				cfg.deform.gridHeight,
				cfg.deform.gridSpacingX,
				cfg.deform.gridSpacingY);
	}

	bool enqueueFastSequence(cudaStream_t targetStream, bool throwOnError) const
	{
		const int xs = cfg.xs;
		const int fc = cfg.fc;
		const int pc = cfg.pc;
		const size_t x_bytes = static_cast<size_t>(xs) * sizeof(double);
		const size_t grad_cost_bytes = static_cast<size_t>(xs + 1) * sizeof(double);

		auto checkCuda = [&](cudaError_t err, const char* what) -> bool {
			if (err == cudaSuccess) return true;
			if (throwOnError) requireCudaRuntime(err, what);
			return false;
		};

		if (!checkCuda(cudaMemcpyAsync(d_x, h_x_pinned, x_bytes, cudaMemcpyHostToDevice, targetStream),
				"cudaMemcpyAsync(d_x)"))
			return false;

		if (!checkCuda(cudaMemsetAsync(d_gradAndCost, 0, grad_cost_bytes, targetStream),
				"cudaMemsetAsync(d_gradAndCost)"))
			return false;

		// Build per-frame P, P_phi, P_theta, P_psi on GPU (1 block for typical fc <= 64)
		{
			constexpr int kFrameThreads = 64;
			const int frameBlocks = (fc + kFrameThreads - 1) / kFrameThreads;
			buildFrameMatsKernel<<<frameBlocks, kFrameThreads, 0, targetStream>>>(
					d_centProj,
					d_x,
					fc,
					cfg.fs,
					cfg.constAngles ? 1 : 0,
					cfg.constShifts ? 1 : 0,
					cfg.alignFirstFrame ? 1 : 0,
					cfg.angleScale,
					centreX,
					centreY,
					d_frameMats);
			if (!checkCuda(cudaGetLastError(), "buildFrameMatsKernel"))
				return false;
		}

		// Forward GP motion GEMM: D(pc x cols) = B(pc x bc) * X(bc x cols)
		if (hasMotion)
		{
			const int bc = cfg.motion.bc;
			const int total_bm = bc * nm;
			packMotionXKernel<<<(total_bm + 255) / 256, 256, 0, targetStream>>>(
					d_x + cfg.motBlock, bc, nm, d_x_packed);
			if (!checkCuda(cudaGetLastError(), "packMotionXKernel"))
				return false;

#ifdef RELION_A2_BATCH_ENABLED
			const double alpha = 1.0;
			const double beta = 0.0;
			const cublasStatus_t st = cublasDgemm(
					cublas,
					CUBLAS_OP_N, CUBLAS_OP_N,
					cols, pc, bc,
					&alpha,
					d_x_packed, cols,
					d_basis, bc,
					&beta,
					d_deltaPos, cols);
			if (st != CUBLAS_STATUS_SUCCESS)
			{
				if (throwOnError) requireCublasRuntime(st, "cublasDgemm(D = B * X)");
				return false;
			}
#else
			const dim3 block(kGemmTile, kGemmTile);
			const dim3 grid((cols + kGemmTile - 1) / kGemmTile, (pc + kGemmTile - 1) / kGemmTile);
			dgemmNNKernel<<<grid, block, 0, targetStream>>>(pc, cols, bc, d_basis, d_x_packed, d_deltaPos);
			if (!checkCuda(cudaGetLastError(), "dgemmNNKernel(D = B * X)"))
				return false;
#endif
		}

		// Specialized low-register per-particle FP64 data-term kernel
		{
			const int defTypeInt = static_cast<int>(cfg.deform.type);
			double* partialsPtr = useBlockPartials ? d_blockPartials : nullptr;

			if (hasMotion)
			{
				if (defTypeInt == 0)      launchSpecializedDataTerm<0, true>(targetStream, partialsPtr);
				else if (defTypeInt == 1) launchSpecializedDataTerm<1, true>(targetStream, partialsPtr);
				else                      launchSpecializedDataTerm<2, true>(targetStream, partialsPtr);
			}
			else
			{
				if (defTypeInt == 0)      launchSpecializedDataTerm<0, false>(targetStream, partialsPtr);
				else if (defTypeInt == 1) launchSpecializedDataTerm<1, false>(targetStream, partialsPtr);
				else                      launchSpecializedDataTerm<2, false>(targetStream, partialsPtr);
			}
			if (!checkCuda(cudaGetLastError(), "alignLbfgsDataTermKernelOpt"))
				return false;
		}

		// Stage 2 deterministic block-partials reduction
		if (useBlockPartials && nShared > 0)
		{
			constexpr int kRedThreads = 128;
			const int redBlocks = (nShared + kRedThreads - 1) / kRedThreads;
			reducePartialsKernel<<<redBlocks, kRedThreads, 0, targetStream>>>(
					d_blockPartials,
					d_gradAndCost,
					numBlocks,
					nShared,
					frameSharedCount,
					xs,
					cfg.fs,
					cfg.defBlock,
					cfg.dc,
					cfg.firstFrame,
					cfg.lastFrame,
					cfg.alignFirstFrame ? 1 : 0,
					cfg.perFrame2DDeformation ? 1 : 0);
			if (!checkCuda(cudaGetLastError(), "reducePartialsKernel"))
				return false;
		}

		// Backward GP motion GEMM: G(bc x cols) = B^T(bc x pc) * S(pc x cols)
		if (hasMotion)
		{
			const int bc = cfg.motion.bc;

#ifdef RELION_A2_BATCH_ENABLED
			const double alpha = 1.0;
			const double beta = 0.0;
			const cublasStatus_t st = cublasDgemm(
					cublas,
					CUBLAS_OP_N, CUBLAS_OP_T,
					cols, bc, pc,
					&alpha,
					d_suffixDC, cols,
					d_basis, bc,
					&beta,
					d_g_packed, cols);
			if (st != CUBLAS_STATUS_SUCCESS)
			{
				if (throwOnError) requireCublasRuntime(st, "cublasDgemm(G = B^T * S)");
				return false;
			}
#else
			const dim3 block(kGemmTile, kGemmTile);
			const dim3 grid((cols + kGemmTile - 1) / kGemmTile, (bc + kGemmTile - 1) / kGemmTile);
			dgemmTNKernel<<<grid, block, 0, targetStream>>>(bc, cols, pc, d_basis, d_suffixDC, d_g_packed);
			if (!checkCuda(cudaGetLastError(), "dgemmTNKernel(G = B^T * S)"))
				return false;
#endif

			const int total_bm = bc * nm;
			unpackMotionGKernel<<<(total_bm + 255) / 256, 256, 0, targetStream>>>(
					d_g_packed, bc, nm, d_gradAndCost + cfg.motBlock);
			if (!checkCuda(cudaGetLastError(), "unpackMotionGKernel"))
				return false;
		}

		if (!checkCuda(cudaMemcpyAsync(h_gradAndCost_pinned, d_gradAndCost, grad_cost_bytes,
				cudaMemcpyDeviceToHost, targetStream), "cudaMemcpyAsync(d_gradAndCost)"))
			return false;

		return true;
	}
};

TomoAlignLbfgsGpuContext::TomoAlignLbfgsGpuContext()
: impl_(new Impl())
{}

TomoAlignLbfgsGpuContext::~TomoAlignLbfgsGpuContext()
{
	release();
	delete impl_;
	impl_ = nullptr;
}

bool TomoAlignLbfgsGpuContext::isInitialized() const
{
	return impl_->initialized;
}

void TomoAlignLbfgsGpuContext::release()
{
	if (impl_->stream != nullptr)
	{
		cudaStreamSynchronize(impl_->stream);
	}
	if (impl_->graphExec != nullptr)
	{
		cudaGraphExecDestroy(impl_->graphExec);
		impl_->graphExec = nullptr;
	}
#ifdef RELION_A2_BATCH_ENABLED
	if (impl_->cublas != nullptr)
	{
		cublasDestroy(impl_->cublas);
		impl_->cublas = nullptr;
	}
	safeCudaFree(impl_->d_cublas_workspace);
#endif
	if (impl_->stream != nullptr)
	{
		cudaStreamDestroy(impl_->stream);
		impl_->stream = nullptr;
	}
	if (impl_->h_gradAndCost_pinned != nullptr)
	{
		cudaFreeHost(impl_->h_gradAndCost_pinned);
		impl_->h_gradAndCost_pinned = nullptr;
	}
	if (impl_->h_x_pinned != nullptr)
	{
		cudaFreeHost(impl_->h_x_pinned);
		impl_->h_x_pinned = nullptr;
	}
	safeCudaFree(impl_->d_g_packed);
	safeCudaFree(impl_->d_suffixDC);
	safeCudaFree(impl_->d_deltaPos);
	safeCudaFree(impl_->d_x_packed);
	safeCudaFree(impl_->d_blockPartials);
	safeCudaFree(impl_->d_gradAndCost);
	safeCudaFree(impl_->d_x);
	safeCudaFree(impl_->d_frameMats);
	safeCudaFree(impl_->d_centProj);
	safeCudaFree(impl_->d_basis);
	safeCudaFree(impl_->d_original2DPos);
	safeCudaFree(impl_->d_initialPos);
	safeCudaFree(impl_->d_CCs);

	impl_->h_frameMats.clear();
	impl_->h_gradAndCost.clear();
	impl_->initialized = false;
	impl_->hasMotion = false;
	impl_->nm = 0;
	impl_->cols = 0;
	impl_->numBlocks = 0;
	impl_->nShared = 0;
	impl_->frameSharedCount = 0;
	impl_->useBlockPartials = false;
	impl_->centreX = 0.0;
	impl_->centreY = 0.0;
	impl_->graphCaptureFailed = false;
	impl_->fastEvalCount = 0;
}

bool TomoAlignLbfgsGpuContext::init(
		const AlignGpuLbfgsConfig& cfg,
		const std::vector<BufferedImage<double>>& CCs,
		const std::vector<gravis::d3Vector>& initialPos,
		const std::vector<gravis::d2Vector>& original2DPos,
		const std::vector<gravis::d4Matrix>& frameProj,
		const gravis::d4Matrix& minusCentre,
		const gravis::d4Matrix& plusCentre,
		bool verbose)
{
	release();

	if (cfg.pc <= 0 || cfg.fc <= 0 || cfg.diam < 4 || cfg.xs <= 0)
	{
		return false;
	}
	if (static_cast<int>(CCs.size()) != cfg.pc ||
	    static_cast<int>(initialPos.size()) != cfg.pc ||
	    static_cast<int>(original2DPos.size()) != cfg.pc * cfg.fc ||
	    static_cast<int>(frameProj.size()) != cfg.fc)
	{
		return false;
	}

	// Validate deformation parameters
	if (cfg.deform.type == AlignGpuDeformType::Linear)
	{
		if (cfg.dc != 3) return false;
	}
	else if (cfg.deform.type == AlignGpuDeformType::Spline)
	{
		if (cfg.deform.gridWidth < 2 || cfg.deform.gridHeight < 2 ||
		    cfg.dc != 8 * cfg.deform.gridWidth * cfg.deform.gridHeight)
		{
			return false;
		}
	}
	else if (cfg.deform.type != AlignGpuDeformType::None)
	{
		return false;
	}

	// Validate all CC slices have matching dimensions
	for (int p = 0; p < cfg.pc; p++)
	{
		if (CCs[p].xdim != cfg.diam || CCs[p].ydim != cfg.diam || CCs[p].zdim != cfg.fc)
		{
			return false;
		}
	}

	const bool hasMotion = (!cfg.constParticles && cfg.motion.hasMotion && cfg.mpc > 0 && cfg.fc > 1);
	if (hasMotion)
	{
		if (cfg.motion.bc <= 0 || cfg.motion.basis == nullptr || cfg.mpc != 3 * cfg.motion.bc)
		{
			return false;
		}
	}

	const int nm = (cfg.fc > 1) ? (cfg.fc - 1) : 0;
	const int cols = 3 * nm;
	constexpr int kThreads = 128;
	const int numBlocks = (cfg.pc + kThreads - 1) / kThreads;
	const int frameSharedCount = cfg.posBlock;
	const int defSharedCount = (cfg.deform.type == AlignGpuDeformType::Linear)
			? (cfg.perFrame2DDeformation ? (cfg.dc * cfg.fc) : cfg.dc)
			: 0;
	const int nShared = 1 + frameSharedCount + defSharedCount;
	const size_t partials_bytes = static_cast<size_t>(numBlocks) * static_cast<size_t>(nShared) * sizeof(double);
	const bool useBlockPartials = (partials_bytes > 0 && partials_bytes <= 16ULL * 1024ULL * 1024ULL);

	// Pre-flight VRAM check: d_CCs must fit within 60% of live free VRAM, total within 75%
	const size_t free_vram = queryFreeVramBytes();
	if (free_vram < 64ULL * 1024ULL * 1024ULL)
	{
		return false;
	}

	const size_t part_cc_elems = static_cast<size_t>(cfg.fc) * static_cast<size_t>(cfg.diam) * static_cast<size_t>(cfg.diam);
	const size_t ccs_bytes = static_cast<size_t>(cfg.pc) * part_cc_elems * sizeof(double);
	const size_t init_pos_bytes = static_cast<size_t>(cfg.pc) * 3ULL * sizeof(double);
	const size_t orig_2d_bytes = static_cast<size_t>(cfg.pc) * static_cast<size_t>(cfg.fc) * 2ULL * sizeof(double);
	const size_t cent_proj_bytes = static_cast<size_t>(cfg.fc) * 16ULL * sizeof(double);
	const size_t frame_mats_bytes = static_cast<size_t>(cfg.fc) * sizeof(AlignGpuFrameMats);
	const size_t x_bytes = static_cast<size_t>(cfg.xs) * sizeof(double);
	const size_t grad_cost_bytes = static_cast<size_t>(cfg.xs + 1) * sizeof(double);

	constexpr size_t kCublasWsBytes = 4ULL * 1024ULL * 1024ULL;
	size_t motion_bytes = 0;
	if (hasMotion)
	{
		const size_t basis_bytes = static_cast<size_t>(cfg.pc) * static_cast<size_t>(cfg.motion.bc) * sizeof(double);
		const size_t pf_bytes = static_cast<size_t>(cfg.pc) * static_cast<size_t>(cols) * sizeof(double);
		const size_t bc_bytes = static_cast<size_t>(cfg.motion.bc) * static_cast<size_t>(cols) * sizeof(double);
		motion_bytes = basis_bytes + 2 * pf_bytes + 2 * bc_bytes;
#ifdef RELION_A2_BATCH_ENABLED
		motion_bytes += kCublasWsBytes;
#endif
	}

	const size_t total_bytes = ccs_bytes + init_pos_bytes + orig_2d_bytes + cent_proj_bytes +
	                           frame_mats_bytes + x_bytes + grad_cost_bytes +
	                           (useBlockPartials ? partials_bytes : 0ULL) + motion_bytes;

	if (ccs_bytes > static_cast<size_t>(0.60 * static_cast<double>(free_vram)) ||
	    total_bytes > static_cast<size_t>(0.75 * static_cast<double>(free_vram)))
	{
		if (verbose)
		{
			std::cout << " + relion_tomo_align GPU Phase B: CCs/buffers ("
			          << (total_bytes / (1024ULL * 1024ULL)) << " MiB) exceed VRAM headroom ("
			          << (free_vram / (1024ULL * 1024ULL)) << " MiB free); using CPU L-BFGS." << std::endl;
		}
		return false;
	}

	if (!checkCudaPreFlight(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags", verbose) ||
	    !checkCudaPreFlight(cudaHostAlloc(&impl_->h_x_pinned, x_bytes, cudaHostAllocDefault), "cudaHostAlloc(h_x_pinned)", verbose) ||
	    !checkCudaPreFlight(cudaHostAlloc(&impl_->h_gradAndCost_pinned, grad_cost_bytes, cudaHostAllocDefault), "cudaHostAlloc(h_gradAndCost_pinned)", verbose) ||
	    !checkCudaPreFlight(cudaMalloc(&impl_->d_CCs, ccs_bytes), "cudaMalloc(d_CCs)", verbose) ||
	    !checkCudaPreFlight(cudaMalloc(&impl_->d_initialPos, init_pos_bytes), "cudaMalloc(d_initialPos)", verbose) ||
	    !checkCudaPreFlight(cudaMalloc(&impl_->d_original2DPos, orig_2d_bytes), "cudaMalloc(d_original2DPos)", verbose) ||
	    !checkCudaPreFlight(cudaMalloc(&impl_->d_centProj, cent_proj_bytes), "cudaMalloc(d_centProj)", verbose) ||
	    !checkCudaPreFlight(cudaMalloc(&impl_->d_frameMats, frame_mats_bytes), "cudaMalloc(d_frameMats)", verbose) ||
	    !checkCudaPreFlight(cudaMalloc(&impl_->d_x, x_bytes), "cudaMalloc(d_x)", verbose) ||
	    !checkCudaPreFlight(cudaMalloc(&impl_->d_gradAndCost, grad_cost_bytes), "cudaMalloc(d_gradAndCost)", verbose))
	{
		release();
		return false;
	}

	if (useBlockPartials)
	{
		if (!checkCudaPreFlight(cudaMalloc(&impl_->d_blockPartials, partials_bytes), "cudaMalloc(d_blockPartials)", verbose))
		{
			release();
			return false;
		}
	}

	// Upload CCs particle-by-particle (zero extra host memory copy)
	for (int p = 0; p < cfg.pc; p++)
	{
		if (!checkCudaPreFlight(
				cudaMemcpy(impl_->d_CCs + static_cast<size_t>(p) * part_cc_elems,
				           CCs[p].data, part_cc_elems * sizeof(double), cudaMemcpyHostToDevice),
				"cudaMemcpy(d_CCs)", verbose))
		{
			release();
			return false;
		}
	}

	// Pack and upload initialPos, original2DPos, and persistent centProj = minusCentre * frameProj[f]
	{
		std::vector<double> h_init(static_cast<size_t>(cfg.pc) * 3ULL);
		for (int p = 0; p < cfg.pc; p++)
		{
			h_init[3 * p    ] = initialPos[p].x;
			h_init[3 * p + 1] = initialPos[p].y;
			h_init[3 * p + 2] = initialPos[p].z;
		}
		std::vector<double> h_orig2d(static_cast<size_t>(cfg.pc) * static_cast<size_t>(cfg.fc) * 2ULL);
		for (size_t i = 0; i < original2DPos.size(); i++)
		{
			h_orig2d[2 * i    ] = original2DPos[i].x;
			h_orig2d[2 * i + 1] = original2DPos[i].y;
		}
		std::vector<double> h_centProj(static_cast<size_t>(cfg.fc) * 16ULL);
		for (int f = 0; f < cfg.fc; f++)
		{
			const gravis::d4Matrix centProj = minusCentre * frameProj[f];
			for (int r = 0; r < 4; r++)
			{
				for (int c = 0; c < 4; c++)
				{
					h_centProj[static_cast<size_t>(f) * 16ULL + static_cast<size_t>(r * 4 + c)] = centProj(r, c);
				}
			}
		}
		if (!checkCudaPreFlight(cudaMemcpy(impl_->d_initialPos, h_init.data(), init_pos_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(d_initialPos)", verbose) ||
		    !checkCudaPreFlight(cudaMemcpy(impl_->d_original2DPos, h_orig2d.data(), orig_2d_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(d_original2DPos)", verbose) ||
		    !checkCudaPreFlight(cudaMemcpy(impl_->d_centProj, h_centProj.data(), cent_proj_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(d_centProj)", verbose))
		{
			release();
			return false;
		}
	}

	if (hasMotion)
	{
		const size_t basis_bytes = static_cast<size_t>(cfg.pc) * static_cast<size_t>(cfg.motion.bc) * sizeof(double);
		const size_t pf_bytes = static_cast<size_t>(cfg.pc) * static_cast<size_t>(cols) * sizeof(double);
		const size_t bc_bytes = static_cast<size_t>(cfg.motion.bc) * static_cast<size_t>(cols) * sizeof(double);

		if (!checkCudaPreFlight(cudaMalloc(&impl_->d_basis, basis_bytes), "cudaMalloc(d_basis)", verbose) ||
		    !checkCudaPreFlight(cudaMemcpy(impl_->d_basis, cfg.motion.basis, basis_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(d_basis)", verbose) ||
		    !checkCudaPreFlight(cudaMalloc(&impl_->d_x_packed, bc_bytes), "cudaMalloc(d_x_packed)", verbose) ||
		    !checkCudaPreFlight(cudaMalloc(&impl_->d_g_packed, bc_bytes), "cudaMalloc(d_g_packed)", verbose) ||
		    !checkCudaPreFlight(cudaMalloc(&impl_->d_deltaPos, pf_bytes), "cudaMalloc(d_deltaPos)", verbose) ||
		    !checkCudaPreFlight(cudaMalloc(&impl_->d_suffixDC, pf_bytes), "cudaMalloc(d_suffixDC)", verbose))
		{
			release();
			return false;
		}

#ifdef RELION_A2_BATCH_ENABLED
		if (cublasCreate(&impl_->cublas) != CUBLAS_STATUS_SUCCESS ||
		    cublasSetStream(impl_->cublas, impl_->stream) != CUBLAS_STATUS_SUCCESS)
		{
			if (verbose)
			{
				std::cerr << "WARNING: relion_tomo_align GPU Phase B: cublasCreate/SetStream failed; falling back to CPU L-BFGS." << std::endl;
			}
			release();
			return false;
		}
#if defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR >= 12 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 4))
		// Preallocate cuBLAS workspace so cublasDgemm works cleanly inside CUDA Graph capture
		if (cudaMalloc(&impl_->d_cublas_workspace, kCublasWsBytes) == cudaSuccess)
		{
			if (cublasSetWorkspace(impl_->cublas, impl_->d_cublas_workspace, kCublasWsBytes) != CUBLAS_STATUS_SUCCESS)
			{
				safeCudaFree(impl_->d_cublas_workspace);
			}
		}
		else
		{
			cudaGetLastError();
		}
#endif
#endif
	}

	impl_->cfg = cfg;
	impl_->hasMotion = hasMotion;
	impl_->nm = nm;
	impl_->cols = cols;
	impl_->numBlocks = numBlocks;
	impl_->nShared = nShared;
	impl_->frameSharedCount = frameSharedCount;
	impl_->useBlockPartials = useBlockPartials;
	impl_->centreX = plusCentre(0, 3);
	impl_->centreY = plusCentre(1, 3);
	impl_->h_frameMats.resize(cfg.fc);
	impl_->h_gradAndCost.resize(static_cast<size_t>(cfg.xs + 1));
	impl_->graphCaptureFailed = false;
	impl_->fastEvalCount = 0;
	impl_->initialized = true;
	return true;
}

double TomoAlignLbfgsGpuContext::evalDataTerm(
		const std::vector<double>& x,
		std::vector<double>& gradDest) const
{
	if (!impl_->initialized)
	{
		REPORT_ERROR("relion_tomo_align GPU Phase B: evalDataTerm called on uninitialized context");
	}

	const int xs = impl_->cfg.xs;
	if (static_cast<int>(gradDest.size()) != xs)
	{
		gradDest.resize(xs);
	}

	std::memcpy(impl_->h_x_pinned, x.data(), static_cast<size_t>(xs) * sizeof(double));

	// Eval 0 executes directly to warm up cuBLAS/driver heuristics; eval 1 lazily captures
	// the entire GPU sequence into a reusable CUDA Graph (graceful fallback on capture error).
	if (impl_->graphExec == nullptr && !impl_->graphCaptureFailed && impl_->fastEvalCount >= 1)
	{
		cudaGraph_t graph = nullptr;
		const cudaError_t capErr = cudaStreamBeginCapture(impl_->stream, cudaStreamCaptureModeThreadLocal);
		if (capErr == cudaSuccess)
		{
			const bool seqOk = impl_->enqueueFastSequence(impl_->stream, /*throwOnError=*/false);
			const cudaError_t endErr = cudaStreamEndCapture(impl_->stream, &graph);
			if (seqOk && endErr == cudaSuccess && graph != nullptr)
			{
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
				const cudaError_t instErr = cudaGraphInstantiate(&impl_->graphExec, graph, 0);
#else
				const cudaError_t instErr = cudaGraphInstantiate(&impl_->graphExec, graph, nullptr, nullptr, 0);
#endif
				cudaGraphDestroy(graph);
				graph = nullptr;
				if (instErr != cudaSuccess)
				{
					cudaGetLastError();
					impl_->graphExec = nullptr;
					impl_->graphCaptureFailed = true;
				}
			}
			else
			{
				if (graph != nullptr)
				{
					cudaGraphDestroy(graph);
					graph = nullptr;
				}
				cudaGetLastError();
				impl_->graphCaptureFailed = true;
			}
		}
		else
		{
			cudaGetLastError();
			impl_->graphCaptureFailed = true;
		}
	}

	if (impl_->graphExec != nullptr)
	{
		requireCudaRuntime(cudaGraphLaunch(impl_->graphExec, impl_->stream), "cudaGraphLaunch");
	}
	else
	{
		impl_->enqueueFastSequence(impl_->stream, /*throwOnError=*/true);
	}

	requireCudaRuntime(cudaStreamSynchronize(impl_->stream), "cudaStreamSynchronize(evalDataTerm)");
	impl_->fastEvalCount++;

	std::memcpy(gradDest.data(), impl_->h_gradAndCost_pinned, static_cast<size_t>(xs) * sizeof(double));
	return impl_->h_gradAndCost_pinned[xs];
}

double TomoAlignLbfgsGpuContext::evalDataTerm(
		const std::vector<double>& x,
		const std::vector<gravis::d4Matrix>& P,
		const std::vector<gravis::d4Matrix>& P_phi,
		const std::vector<gravis::d4Matrix>& P_theta,
		const std::vector<gravis::d4Matrix>& P_psi,
		std::vector<double>& gradDest) const
{
	if (!impl_->initialized)
	{
		REPORT_ERROR("relion_tomo_align GPU Phase B: evalDataTerm called on uninitialized context");
	}

	const AlignGpuLbfgsConfig& cfg = impl_->cfg;
	const int xs = cfg.xs;
	const int fc = cfg.fc;
	const int pc = cfg.pc;
	cudaStream_t s = impl_->stream;

	if (static_cast<int>(gradDest.size()) != xs)
	{
		gradDest.resize(xs);
	}

	// Pack rows 0..1 of P, P_phi, P_theta, P_psi
	for (int f = 0; f < fc; f++)
	{
		AlignGpuFrameMats& fm = impl_->h_frameMats[f];
		fm.p00 = P[f](0, 0); fm.p01 = P[f](0, 1); fm.p02 = P[f](0, 2); fm.p03 = P[f](0, 3);
		fm.p10 = P[f](1, 0); fm.p11 = P[f](1, 1); fm.p12 = P[f](1, 2); fm.p13 = P[f](1, 3);

		fm.phi00 = P_phi[f](0, 0); fm.phi01 = P_phi[f](0, 1); fm.phi02 = P_phi[f](0, 2); fm.phi03 = P_phi[f](0, 3);
		fm.phi10 = P_phi[f](1, 0); fm.phi11 = P_phi[f](1, 1); fm.phi12 = P_phi[f](1, 2); fm.phi13 = P_phi[f](1, 3);

		fm.th00 = P_theta[f](0, 0); fm.th01 = P_theta[f](0, 1); fm.th02 = P_theta[f](0, 2); fm.th03 = P_theta[f](0, 3);
		fm.th10 = P_theta[f](1, 0); fm.th11 = P_theta[f](1, 1); fm.th12 = P_theta[f](1, 2); fm.th13 = P_theta[f](1, 3);

		fm.psi00 = P_psi[f](0, 0); fm.psi01 = P_psi[f](0, 1); fm.psi02 = P_psi[f](0, 2); fm.psi03 = P_psi[f](0, 3);
		fm.psi10 = P_psi[f](1, 0); fm.psi11 = P_psi[f](1, 1); fm.psi12 = P_psi[f](1, 2); fm.psi13 = P_psi[f](1, 3);
	}

	requireCudaRuntime(
			cudaMemcpyAsync(impl_->d_frameMats, impl_->h_frameMats.data(),
					static_cast<size_t>(fc) * sizeof(AlignGpuFrameMats), cudaMemcpyHostToDevice, s),
			"cudaMemcpyAsync(d_frameMats)");
	requireCudaRuntime(
			cudaMemcpyAsync(impl_->d_x, x.data(), static_cast<size_t>(xs) * sizeof(double), cudaMemcpyHostToDevice, s),
			"cudaMemcpyAsync(d_x)");
	requireCudaRuntime(
			cudaMemsetAsync(impl_->d_gradAndCost, 0, static_cast<size_t>(xs + 1) * sizeof(double), s),
			"cudaMemsetAsync(d_gradAndCost)");

	// Forward GP motion GEMM: D(pc x cols) = B(pc x bc) * X(bc x cols)
	if (impl_->hasMotion)
	{
		const int bc = cfg.motion.bc;
		const int nm = impl_->nm;
		const int cols = impl_->cols;
		const int total_bm = bc * nm;
		packMotionXKernel<<<(total_bm + 255) / 256, 256, 0, s>>>(
				impl_->d_x + cfg.motBlock, bc, nm, impl_->d_x_packed);
		requireCudaRuntime(cudaGetLastError(), "packMotionXKernel");

#ifdef RELION_A2_BATCH_ENABLED
		const double alpha = 1.0;
		const double beta = 0.0;
		// Column-major view: D^T(cols x pc) = X^T(cols x bc) * B^T(bc x pc)
		requireCublasRuntime(
				cublasDgemm(
						impl_->cublas,
						CUBLAS_OP_N, CUBLAS_OP_N,
						cols, pc, bc,
						&alpha,
						impl_->d_x_packed, cols,
						impl_->d_basis, bc,
						&beta,
						impl_->d_deltaPos, cols),
				"cublasDgemm(D = B * X)");
#else
		const dim3 block(kGemmTile, kGemmTile);
		const dim3 grid((cols + kGemmTile - 1) / kGemmTile, (pc + kGemmTile - 1) / kGemmTile);
		dgemmNNKernel<<<grid, block, 0, s>>>(pc, cols, bc, impl_->d_basis, impl_->d_x_packed, impl_->d_deltaPos);
		requireCudaRuntime(cudaGetLastError(), "dgemmNNKernel(D = B * X)");
#endif
	}

	// Legacy unspecialized per-particle FP64 data-term cost & gradient kernel
	{
		constexpr int kThreads = 128;
		const int blocks = (pc + kThreads - 1) / kThreads;
		alignLbfgsDataTermKernel<<<blocks, kThreads, 0, s>>>(
				impl_->d_CCs,
				impl_->d_initialPos,
				impl_->d_original2DPos,
				impl_->d_frameMats,
				impl_->d_x,
				impl_->d_deltaPos,
				impl_->d_suffixDC,
				impl_->d_gradAndCost,
				pc, fc, cfg.diam,
				cfg.firstFrame, cfg.lastFrame,
				cfg.fs, xs,
				cfg.posBlock, cfg.defBlock, cfg.dc,
				cfg.constParticles ? 1 : 0,
				cfg.constAngles ? 1 : 0,
				cfg.constShifts ? 1 : 0,
				cfg.perFrame2DDeformation ? 1 : 0,
				cfg.alignFirstFrame ? 1 : 0,
				impl_->hasMotion ? 1 : 0,
				static_cast<int>(cfg.deform.type),
				cfg.maxRange,
				cfg.paddingFactor,
				cfg.rangeRegulariser,
				cfg.angleScale,
				cfg.deform.imageCentreX,
				cfg.deform.imageCentreY,
				cfg.deform.gridWidth,
				cfg.deform.gridHeight,
				cfg.deform.gridSpacingX,
				cfg.deform.gridSpacingY);
		requireCudaRuntime(cudaGetLastError(), "alignLbfgsDataTermKernel");
	}

	// Backward GP motion GEMM: G(bc x cols) = B^T(bc x pc) * S(pc x cols)
	if (impl_->hasMotion)
	{
		const int bc = cfg.motion.bc;
		const int nm = impl_->nm;
		const int cols = impl_->cols;

#ifdef RELION_A2_BATCH_ENABLED
		const double alpha = 1.0;
		const double beta = 0.0;
		// Column-major view: G^T(cols x bc) = S^T(cols x pc) * (B^T)^T(pc x bc)
		requireCublasRuntime(
				cublasDgemm(
						impl_->cublas,
						CUBLAS_OP_N, CUBLAS_OP_T,
						cols, bc, pc,
						&alpha,
						impl_->d_suffixDC, cols,
						impl_->d_basis, bc,
						&beta,
						impl_->d_g_packed, cols),
				"cublasDgemm(G = B^T * S)");
#else
		const dim3 block(kGemmTile, kGemmTile);
		const dim3 grid((cols + kGemmTile - 1) / kGemmTile, (bc + kGemmTile - 1) / kGemmTile);
		dgemmTNKernel<<<grid, block, 0, s>>>(bc, cols, pc, impl_->d_basis, impl_->d_suffixDC, impl_->d_g_packed);
		requireCudaRuntime(cudaGetLastError(), "dgemmTNKernel(G = B^T * S)");
#endif

		const int total_bm = bc * nm;
		unpackMotionGKernel<<<(total_bm + 255) / 256, 256, 0, s>>>(
				impl_->d_g_packed, bc, nm, impl_->d_gradAndCost + cfg.motBlock);
		requireCudaRuntime(cudaGetLastError(), "unpackMotionGKernel");
	}

	requireCudaRuntime(
			cudaMemcpyAsync(impl_->h_gradAndCost.data(), impl_->d_gradAndCost,
					static_cast<size_t>(xs + 1) * sizeof(double), cudaMemcpyDeviceToHost, s),
			"cudaMemcpyAsync(d_gradAndCost)");
	requireCudaRuntime(cudaStreamSynchronize(s), "cudaStreamSynchronize(evalDataTermLegacy)");

	std::memcpy(gradDest.data(), impl_->h_gradAndCost.data(), static_cast<size_t>(xs) * sizeof(double));
	return impl_->h_gradAndCost[xs];
}

} // namespace relion_tomo

#endif // _CUDA_ENABLED
