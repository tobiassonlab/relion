// SPDX-License-Identifier: GPL-2.0-or-later
#include <src/jaz/cuda/tomo_subtomo_gpu.h>
#include <src/jaz/cuda/tomo_gpu_common.h>
#include <src/error.h>

#ifdef _CUDA_ENABLED

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <vector>
#include <cuda_runtime.h>
#include <cufft.h>

namespace relion_tomo
{

namespace
{

constexpr double TOMO_PI = 3.14159265358979323846;

inline const char* cufftStatusStr(cufftResult res)
{
	switch (res)
	{
		case CUFFT_SUCCESS: return "CUFFT_SUCCESS";
		case CUFFT_INVALID_PLAN: return "CUFFT_INVALID_PLAN";
		case CUFFT_ALLOC_FAILED: return "CUFFT_ALLOC_FAILED";
		case CUFFT_INVALID_TYPE: return "CUFFT_INVALID_TYPE";
		case CUFFT_INVALID_VALUE: return "CUFFT_INVALID_VALUE";
		case CUFFT_INTERNAL_ERROR: return "CUFFT_INTERNAL_ERROR";
		case CUFFT_EXEC_FAILED: return "CUFFT_EXEC_FAILED";
		case CUFFT_SETUP_FAILED: return "CUFFT_SETUP_FAILED";
		case CUFFT_INVALID_SIZE: return "CUFFT_INVALID_SIZE";
		case CUFFT_UNALIGNED_DATA: return "CUFFT_UNALIGNED_DATA";
		case CUFFT_INVALID_DEVICE: return "CUFFT_INVALID_DEVICE";
		case CUFFT_NO_WORKSPACE: return "CUFFT_NO_WORKSPACE";
		default: return "CUFFT_ERROR";
	}
}

inline void checkCuda(cudaError_t err, const char* what)
{
	if (err != cudaSuccess)
	{
		REPORT_ERROR_STR("relion_tomo_subtomo GPU error in " << what
				<< ": " << cudaGetErrorString(err));
	}
}

inline void checkCufft(cufftResult res, const char* what)
{
	if (res != CUFFT_SUCCESS)
	{
		REPORT_ERROR_STR("relion_tomo_subtomo cuFFT error in " << what
				<< ": " << cufftStatusStr(res));
	}
}

struct PlanBucket
{
	int batch = 0;
	cufftHandle plan = 0;
};

inline std::vector<int> buildBucketSizes(int max_val, int min_bucket, int extra_size, bool use_buckets)
{
	std::vector<int> sizes;
	if (max_val <= 0) return sizes;
	if (!use_buckets)
	{
		sizes.push_back(max_val);
		return sizes;
	}
	int v = max_val;
	while (v >= min_bucket)
	{
		sizes.push_back(v);
		if (v == 1) break;
		int next_v = v / 2;
		if (next_v < min_bucket) break;
		v = next_v;
	}
	if (min_bucket > 0 && min_bucket < max_val)
	{
		sizes.push_back(min_bucket);
	}
	if (extra_size > 0 && extra_size < max_val)
	{
		sizes.push_back(extra_size);
	}
	std::sort(sizes.begin(), sizes.end());
	sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
	return sizes;
}

inline cufftHandle pickPlan(const std::vector<PlanBucket>& buckets, int needed)
{
	for (size_t i = 0; i < buckets.size(); i++)
	{
		if (buckets[i].batch >= needed) return buckets[i].plan;
	}
	return buckets.back().plan;
}

inline void destroyPlanBuckets(std::vector<PlanBucket>& buckets)
{
	for (size_t i = 0; i < buckets.size(); i++)
	{
		cufftDestroy(buckets[i].plan);
	}
	buckets.clear();
}

// Kernel 1A: Fused extractSquares + center-shift (no circle precrop)
__global__ void k_extract_center_shift(
	const float* __restrict__ tomo_stack,
	const SubtomoSliceParams* __restrict__ slices,
	float* __restrict__ out_rs,
	int w0,
	int h0,
	int s02D,
	int num_slices)
{
	const int s = blockIdx.x;
	if (s >= num_slices) return;

	const int n_pix = s02D * s02D;
	const SubtomoSliceParams sp = slices[s];
	const int half = s02D / 2;
	const size_t dst_base = static_cast<size_t>(s) * static_cast<size_t>(n_pix);
	const int stride = gridDim.y * blockDim.x;

	for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < n_pix; idx += stride)
	{
		const int y = idx / s02D;
		const int x = idx - y * s02D;

		const int sx = (x + half) % s02D;
		const int sy = (y + half) % s02D;

		int xx = sx + sp.origin_x;
		int yy = sy + sp.origin_y;
		if (xx < 0) xx = 0;
		else if (xx >= w0) xx = w0 - 1;
		if (yy < 0) yy = 0;
		else if (yy >= h0) yy = h0 - 1;

		const size_t src_idx =
			(static_cast<size_t>(sp.frame_idx) * static_cast<size_t>(h0) + static_cast<size_t>(yy))
			* static_cast<size_t>(w0) + static_cast<size_t>(xx);
		out_rs[dst_base + static_cast<size_t>(idx)] = tomo_stack[src_idx];
	}
}

// Kernel 1B (reference/opt=0): Fused extractSquares + circle_precrop + center-shift
__global__ void k_extract_precrop_center_shift(
	const float* __restrict__ tomo_stack,
	const SubtomoSliceParams* __restrict__ slices,
	float* __restrict__ out_rs,
	int w0,
	int h0,
	int s02D,
	int num_slices)
{
	const int s = blockIdx.x;
	if (s >= num_slices) return;

	const SubtomoSliceParams sp = slices[s];
	const int n_pix = s02D * s02D;
	const int half = s02D / 2;
	const double mx = static_cast<double>(half);
	const double my = static_cast<double>(half);
	const double crop_rad = mx;
	const double falloff = 5.0;

	double local_sum = 0.0;
	int local_cnt = 0;

	for (int idx = threadIdx.x; idx < n_pix; idx += blockDim.x)
	{
		const int sy = idx / s02D;
		const int sx = idx - sy * s02D;
		const double dx = static_cast<double>(sx) - mx;
		const double dy = static_cast<double>(sy) - my;
		const double r = sqrt(dx * dx + dy * dy);

		if (r > crop_rad)
		{
			int xx = sx + sp.origin_x;
			int yy = sy + sp.origin_y;
			if (xx < 0) xx = 0;
			else if (xx >= w0) xx = w0 - 1;
			if (yy < 0) yy = 0;
			else if (yy >= h0) yy = h0 - 1;

			const size_t src_idx =
				(static_cast<size_t>(sp.frame_idx) * static_cast<size_t>(h0) + static_cast<size_t>(yy))
				* static_cast<size_t>(w0) + static_cast<size_t>(xx);
			local_sum += static_cast<double>(tomo_stack[src_idx]);
			local_cnt += 1;
		}
	}

	__shared__ double s_sum[256];
	__shared__ int s_cnt[256];
	s_sum[threadIdx.x] = local_sum;
	s_cnt[threadIdx.x] = local_cnt;
	__syncthreads();

	for (int stride = 128; stride > 0; stride >>= 1)
	{
		if (threadIdx.x < stride)
		{
			s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
			s_cnt[threadIdx.x] += s_cnt[threadIdx.x + stride];
		}
		__syncthreads();
	}

	const double mean_outside = (s_cnt[0] > 0) ? (s_sum[0] / static_cast<double>(s_cnt[0])) : 0.0;
	float* dst = out_rs + static_cast<size_t>(s) * static_cast<size_t>(n_pix);

	for (int idx = threadIdx.x; idx < n_pix; idx += blockDim.x)
	{
		const int y = idx / s02D;
		const int x = idx - y * s02D;
		const int sx = (x + half) % s02D;
		const int sy = (y + half) % s02D;

		const double dx = static_cast<double>(sx) - mx;
		const double dy = static_cast<double>(sy) - my;
		const double r = sqrt(dx * dx + dy * dy);

		double c;
		if (r < crop_rad - falloff) c = 1.0;
		else if (r < crop_rad) c = 0.5 - 0.5 * cos(TOMO_PI * (crop_rad - r) / falloff);
		else c = 0.0;

		float val = 0.0f;
		if (c != 0.0)
		{
			int xx = sx + sp.origin_x;
			int yy = sy + sp.origin_y;
			if (xx < 0) xx = 0;
			else if (xx >= w0) xx = w0 - 1;
			if (yy < 0) yy = 0;
			else if (yy >= h0) yy = h0 - 1;

			const size_t src_idx =
				(static_cast<size_t>(sp.frame_idx) * static_cast<size_t>(h0) + static_cast<size_t>(yy))
				* static_cast<size_t>(w0) + static_cast<size_t>(xx);
			val = static_cast<float>(c * (static_cast<double>(tomo_stack[src_idx]) - mean_outside));
		}
		dst[idx] = val;
	}
}

// Kernel 1B (LUT fast path): Uses precomputed d_precrop_outside_idx and d_precrop_mask (zero sqrt/cos).
__global__ void k_extract_precrop_center_shift_lut(
	const float* __restrict__ tomo_stack,
	const SubtomoSliceParams* __restrict__ slices,
	const float* __restrict__ precrop_mask,
	const int* __restrict__ precrop_outside_idx,
	int precrop_outside_cnt,
	float* __restrict__ out_rs,
	int w0,
	int h0,
	int s02D,
	int num_slices)
{
	const int s = blockIdx.x;
	if (s >= num_slices) return;

	const SubtomoSliceParams sp = slices[s];
	const int n_pix = s02D * s02D;
	const int half = s02D / 2;

	double local_sum = 0.0;
	for (int i = threadIdx.x; i < precrop_outside_cnt; i += blockDim.x)
	{
		const int p_idx = precrop_outside_idx[i];
		const int sy = p_idx / s02D;
		const int sx = p_idx - sy * s02D;

		int xx = sx + sp.origin_x;
		int yy = sy + sp.origin_y;
		if (xx < 0) xx = 0;
		else if (xx >= w0) xx = w0 - 1;
		if (yy < 0) yy = 0;
		else if (yy >= h0) yy = h0 - 1;

		const size_t src_idx =
			(static_cast<size_t>(sp.frame_idx) * static_cast<size_t>(h0) + static_cast<size_t>(yy))
			* static_cast<size_t>(w0) + static_cast<size_t>(xx);
		local_sum += static_cast<double>(tomo_stack[src_idx]);
	}

	__shared__ double s_sum[256];
	s_sum[threadIdx.x] = local_sum;
	__syncthreads();

	for (int stride = 128; stride > 0; stride >>= 1)
	{
		if (threadIdx.x < stride)
		{
			s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
		}
		__syncthreads();
	}

	const double mean_outside =
		(precrop_outside_cnt > 0) ? (s_sum[0] / static_cast<double>(precrop_outside_cnt)) : 0.0;
	float* dst = out_rs + static_cast<size_t>(s) * static_cast<size_t>(n_pix);

	for (int idx = threadIdx.x; idx < n_pix; idx += blockDim.x)
	{
		const float c = precrop_mask[idx];
		float val = 0.0f;
		if (c != 0.0f)
		{
			const int y = idx / s02D;
			const int x = idx - y * s02D;
			const int sx = (x + half) % s02D;
			const int sy = (y + half) % s02D;

			int xx = sx + sp.origin_x;
			int yy = sy + sp.origin_y;
			if (xx < 0) xx = 0;
			else if (xx >= w0) xx = w0 - 1;
			if (yy < 0) yy = 0;
			else if (yy >= h0) yy = h0 - 1;

			const size_t src_idx =
				(static_cast<size_t>(sp.frame_idx) * static_cast<size_t>(h0) + static_cast<size_t>(yy))
				* static_cast<size_t>(w0) + static_cast<size_t>(xx);
			val = static_cast<float>(static_cast<double>(c)
				* (static_cast<double>(tomo_stack[src_idx]) - mean_outside));
		}
		dst[idx] = val;
	}
}

// Kernel 2A (opt >= 1): Precompute separable 1D FP64 phase factors e^{i*mx*x} and e^{i*my*y}
// per visible slice (s2D + sh2D trig ops per slice instead of s2D * sh2D).
__global__ void k_precompute_phase_1d(
	const SubtomoSliceParams* __restrict__ slices,
	double2* __restrict__ phase_x,
	double2* __restrict__ phase_y,
	int s2D,
	int sh2D,
	int num_slices)
{
	const int s = blockIdx.x;
	if (s >= num_slices) return;

	const SubtomoSliceParams sp = slices[s];
	double2* px_out = phase_x + static_cast<size_t>(s) * static_cast<size_t>(sh2D);
	double2* py_out = phase_y + static_cast<size_t>(s) * static_cast<size_t>(s2D);

	for (int x = threadIdx.x; x < sh2D; x += blockDim.x)
	{
		double si, co;
		sincos(sp.mx * static_cast<double>(x), &si, &co);
		px_out[x] = make_double2(co, si);
	}
	for (int y = threadIdx.x; y < s2D; y += blockDim.x)
	{
		const double yy_int = (y < s2D / 2) ? static_cast<double>(y) : static_cast<double>(y - s2D);
		double si, co;
		sincos(sp.my * yy_int, &si, &co);
		py_out[y] = make_double2(co, si);
	}
}

// Kernel 2B: Fused FFT::Both norm + Fourier crop + /binning + FP64 shiftStack (separable 1D when
// phase_x/phase_y provided) + analytical CTF + doseWeights + sign + antisym aberrations + whiten +
// stack2d /binning + optional C2R decenter modulation.
__global__ void k_fourier_process(
	const cufftComplex* __restrict__ src_fs,
	cufftComplex* __restrict__ dst_fs,
	float* __restrict__ dst_weight,
	const SubtomoSliceParams* __restrict__ slices,
	const double2* __restrict__ phase_x,
	const double2* __restrict__ phase_y,
	const float* __restrict__ dose_weights,
	const float* __restrict__ noise_weights,
	const double* __restrict__ sym_aberr,
	const float2* __restrict__ antisym_aberr,
	int s02D,
	int sh02D,
	int s2D,
	int sh2D,
	double binning,
	double binned_pixel_size,
	float r2c_scale,
	float sign,
	int binning_is_one,
	int do_stack2d,
	int do_ctf,
	int apply_decenter,
	int num_slices)
{
	const int s = blockIdx.x;
	if (s >= num_slices) return;

	const int n_pix = s2D * sh2D;
	const int pix = blockIdx.y * blockDim.x + threadIdx.x;
	if (pix >= n_pix) return;

	const int y = pix / sh2D;
	const int x = pix - y * sh2D;

	const SubtomoSliceParams sp = slices[s];

	const int src_y = (binning_is_one || y < s2D / 2) ? y : (y - s2D + s02D);
	const size_t src_idx =
		(static_cast<size_t>(s) * static_cast<size_t>(s02D) + static_cast<size_t>(src_y))
		* static_cast<size_t>(sh02D) + static_cast<size_t>(x);

	cufftComplex v = src_fs[src_idx];
	v.x *= r2c_scale;
	v.y *= r2c_scale;

	const double yy_int = (y < s2D / 2) ? static_cast<double>(y) : static_cast<double>(y - s2D);
	float zr, zi;
	if (phase_x != nullptr && phase_y != nullptr)
	{
		const double2 ex = phase_x[static_cast<size_t>(s) * static_cast<size_t>(sh2D) + static_cast<size_t>(x)];
		const double2 ey = phase_y[static_cast<size_t>(s) * static_cast<size_t>(s2D) + static_cast<size_t>(y)];
		zr = static_cast<float>(ex.x * ey.x - ex.y * ey.y);
		zi = static_cast<float>(ex.x * ey.y + ex.y * ey.x);
	}
	else
	{
		const double phi = sp.mx * static_cast<double>(x) + sp.my * yy_int;
		double si, co;
		sincos(phi, &si, &co);
		zr = static_cast<float>(co);
		zi = static_cast<float>(si);
	}
	const float vr = zr * v.x - zi * v.y;
	const float vi = zr * v.y + zi * v.x;
	v.x = vr;
	v.y = vi;

	const size_t f_off = static_cast<size_t>(sp.frame_idx) * static_cast<size_t>(n_pix);
	const size_t og_off = static_cast<size_t>(sp.og) * static_cast<size_t>(n_pix);

	float w_val = 1.0f;
	if (do_ctf)
	{
		const double xs = static_cast<double>(s2D) * binned_pixel_size;
		double xx = static_cast<double>(x) / xs;
		double yy = yy_int / xs;
		if (sp.has_mag)
		{
			const double xd = sp.m00 * xx + sp.m01 * yy;
			const double yd = sp.m10 * xx + sp.m11 * yy;
			xx = xd;
			yy = yd;
		}
		const double u2 = xx * xx + yy * yy;
		const double u4 = u2 * u2;
		const double gamma_off = (sym_aberr != nullptr) ? sym_aberr[og_off + static_cast<size_t>(pix)] : 0.0;
		const double gamma =
			sp.K1 * (sp.Axx * xx * xx + 2.0 * sp.Axy * xx * yy + sp.Ayy * yy * yy)
			+ sp.K2 * u4 - sp.K5 - sp.K3 + gamma_off;

		double retval = -sin(gamma);
		if (sp.dose >= 0.0)
		{
			if (u2 > 0.0)
			{
				const double d0 = 0.245 * pow(u2, -0.8325) + 2.81;
				retval *= exp(-0.5 * sp.dose / d0);
			}
		}
		else if (sp.K4 != 0.0)
		{
			retval *= exp(sp.K4 * u2);
		}
		retval *= sp.scale;
		if (fabs(retval) < 1e-8)
		{
			retval = (retval >= 0.0 ? 1.0 : -1.0) * 1e-8;
		}

		const float ctf_f = static_cast<float>(retval);
		const float dw = dose_weights[f_off + static_cast<size_t>(pix)];
		const double c = static_cast<double>(ctf_f * dw);
		const float sc = static_cast<float>(static_cast<double>(sign) * c);
		v.x *= sc;
		v.y *= sc;
		if (!do_stack2d)
		{
			w_val = static_cast<float>(c * c);
		}
	}
	else
	{
		v.x *= sign;
		v.y *= sign;
		w_val = 1.0f;
	}

	if (antisym_aberr != nullptr)
	{
		const float2 r = antisym_aberr[og_off + static_cast<size_t>(pix)];
		const float nr = v.x * r.x + v.y * r.y;
		const float ni = v.y * r.x - v.x * r.y;
		v.x = nr;
		v.y = ni;
	}

	if (noise_weights != nullptr)
	{
		const float nw = noise_weights[f_off + static_cast<size_t>(pix)];
		v.x *= nw;
		v.y *= nw;
		if (!do_stack2d)
		{
			w_val *= nw;
		}
	}

	if (do_stack2d && !binning_is_one)
	{
		const float inv_bin = 1.0f / static_cast<float>(binning);
		v.x *= inv_bin;
		v.y *= inv_bin;
	}

	if (apply_decenter)
	{
		const float mod = (((x + y) & 1) != 0) ? -1.0f : 1.0f;
		v.x *= mod;
		v.y *= mod;
	}

	const size_t dst_idx = static_cast<size_t>(s) * static_cast<size_t>(n_pix) + static_cast<size_t>(pix);
	dst_fs[dst_idx] = v;
	if (dst_weight != nullptr)
	{
		dst_weight[dst_idx] = w_val;
	}
}

// Kernel 3 (reference/opt=0): Fused C2R FFT::Both norm (/ s2D) + optional cropCircle +
// optional griddingPreCorrect + (unpadCenter2D_full for stack2d OR center-shift for 3D R2C).
__global__ void k_post_c2r_crop_grid(
	const float* __restrict__ src_rs,
	float* __restrict__ dst_out,
	int s2D,
	int boundary,
	int out2D,
	int do_stack2d,
	int do_circle_crop,
	double crop_boundary,
	int do_gridding_precorr,
	int num_slices)
{
	const int s = blockIdx.x;
	if (s >= num_slices) return;

	const int n_in = s2D * s2D;
	const int half = s2D / 2;
	const double mx = static_cast<double>(half);
	const double my = static_cast<double>(half);
	const double crop_rad = mx - crop_boundary;
	const double grid_crop_rad = mx - static_cast<double>(boundary);
	const double falloff = 5.0;
	const double inv_s2d = 1.0 / static_cast<double>(s2D);

	const float* src = src_rs + static_cast<size_t>(s) * static_cast<size_t>(n_in);

	double mean_outside = 0.0;
	if (do_circle_crop)
	{
		double local_sum = 0.0;
		int local_cnt = 0;

		for (int idx = threadIdx.x; idx < n_in; idx += blockDim.x)
		{
			const int y = idx / s2D;
			const int x = idx - y * s2D;
			const double dx = static_cast<double>(x) - mx;
			const double dy = static_cast<double>(y) - my;
			const double r = sqrt(dx * dx + dy * dy);
			if (r > crop_rad)
			{
				local_sum += static_cast<double>(src[idx]) * inv_s2d;
				local_cnt += 1;
			}
		}

		__shared__ double s_sum[256];
		__shared__ int s_cnt[256];
		s_sum[threadIdx.x] = local_sum;
		s_cnt[threadIdx.x] = local_cnt;
		__syncthreads();

		for (int stride = 128; stride > 0; stride >>= 1)
		{
			if (threadIdx.x < stride)
			{
				s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
				s_cnt[threadIdx.x] += s_cnt[threadIdx.x + stride];
			}
			__syncthreads();
		}

		mean_outside = (s_cnt[0] > 0) ? (s_sum[0] / static_cast<double>(s_cnt[0])) : 0.0;
	}

	if (do_stack2d)
	{
		const int n_out = out2D * out2D;
		float* dst = dst_out + static_cast<size_t>(s) * static_cast<size_t>(n_out);

		for (int idx = threadIdx.x; idx < n_out; idx += blockDim.x)
		{
			const int oy = idx / out2D;
			const int ox = idx - oy * out2D;
			const int x = ox + boundary;
			const int y = oy + boundary;

			double val = static_cast<double>(src[y * s2D + x]) * inv_s2d;
			if (do_circle_crop || do_gridding_precorr)
			{
				const double dx = static_cast<double>(x) - mx;
				const double dy = static_cast<double>(y) - my;
				const double r = sqrt(dx * dx + dy * dy);

				if (do_circle_crop)
				{
					double c;
					if (r < crop_rad - falloff) c = 1.0;
					else if (r < crop_rad) c = 0.5 - 0.5 * cos(TOMO_PI * (crop_rad - r) / falloff);
					else c = 0.0;
					val = c * (val - mean_outside);
				}

				if (do_gridding_precorr)
				{
					double g;
					if (r < 1.0) g = 1.0;
					else if (r < grid_crop_rad - 1.0) g = r / sin(TOMO_PI * r / grid_crop_rad);
					else g = 0.0;
					val *= g;
				}
			}
			dst[idx] = static_cast<float>(val);
		}
	}
	else
	{
		float* dst = dst_out + static_cast<size_t>(s) * static_cast<size_t>(n_in);

		for (int idx = threadIdx.x; idx < n_in; idx += blockDim.x)
		{
			const int y = idx / s2D;
			const int x = idx - y * s2D;
			const int sx = (x + half) % s2D;
			const int sy = (y + half) % s2D;

			double val = static_cast<double>(src[sy * s2D + sx]) * inv_s2d;
			if (do_circle_crop || do_gridding_precorr)
			{
				const double dx = static_cast<double>(sx) - mx;
				const double dy = static_cast<double>(sy) - my;
				const double r = sqrt(dx * dx + dy * dy);

				if (do_circle_crop)
				{
					double c;
					if (r < crop_rad - falloff) c = 1.0;
					else if (r < crop_rad) c = 0.5 - 0.5 * cos(TOMO_PI * (crop_rad - r) / falloff);
					else c = 0.0;
					val = c * (val - mean_outside);
				}

				if (do_gridding_precorr)
				{
					double g;
					if (r < 1.0) g = 1.0;
					else if (r < grid_crop_rad - 1.0) g = r / sin(TOMO_PI * r / grid_crop_rad);
					else g = 0.0;
					val *= g;
				}
			}
			dst[idx] = static_cast<float>(val);
		}
	}
}

// Kernel 3 (LUT fast path): Uses precomputed d_postcrop_outside_idx and d_postcrop_grid_mask
// (zero per-pixel sqrt/cos/sin).
__global__ void k_post_c2r_crop_grid_lut(
	const float* __restrict__ src_rs,
	const float* __restrict__ postcrop_grid_mask,
	const int* __restrict__ postcrop_outside_idx,
	int postcrop_outside_cnt,
	float* __restrict__ dst_out,
	int s2D,
	int boundary,
	int out2D,
	int do_stack2d,
	int do_circle_crop,
	int num_slices)
{
	const int s = blockIdx.x;
	if (s >= num_slices) return;

	const int n_in = s2D * s2D;
	const int half = s2D / 2;
	const double inv_s2d = 1.0 / static_cast<double>(s2D);
	const float* src = src_rs + static_cast<size_t>(s) * static_cast<size_t>(n_in);

	double mean_outside = 0.0;
	if (do_circle_crop && postcrop_outside_cnt > 0)
	{
		double local_sum = 0.0;
		for (int i = threadIdx.x; i < postcrop_outside_cnt; i += blockDim.x)
		{
			local_sum += static_cast<double>(src[postcrop_outside_idx[i]]) * inv_s2d;
		}

		__shared__ double s_sum[256];
		s_sum[threadIdx.x] = local_sum;
		__syncthreads();

		for (int stride = 128; stride > 0; stride >>= 1)
		{
			if (threadIdx.x < stride)
			{
				s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
			}
			__syncthreads();
		}

		mean_outside = s_sum[0] / static_cast<double>(postcrop_outside_cnt);
	}

	if (do_stack2d)
	{
		const int n_out = out2D * out2D;
		float* dst = dst_out + static_cast<size_t>(s) * static_cast<size_t>(n_out);

		for (int idx = threadIdx.x; idx < n_out; idx += blockDim.x)
		{
			const int oy = idx / out2D;
			const int ox = idx - oy * out2D;
			const int p_idx = (oy + boundary) * s2D + (ox + boundary);
			const float m = postcrop_grid_mask[p_idx];
			float out_v = 0.0f;
			if (m != 0.0f)
			{
				double val = static_cast<double>(src[p_idx]) * inv_s2d;
				if (do_circle_crop) val -= mean_outside;
				out_v = static_cast<float>(static_cast<double>(m) * val);
			}
			dst[idx] = out_v;
		}
	}
	else
	{
		float* dst = dst_out + static_cast<size_t>(s) * static_cast<size_t>(n_in);

		for (int idx = threadIdx.x; idx < n_in; idx += blockDim.x)
		{
			const int y = idx / s2D;
			const int x = idx - y * s2D;
			const int sx = (x + half) % s2D;
			const int sy = (y + half) % s2D;
			const int p_idx = sy * s2D + sx;
			const float m = postcrop_grid_mask[p_idx];
			float out_v = 0.0f;
			if (m != 0.0f)
			{
				double val = static_cast<double>(src[p_idx]) * inv_s2d;
				if (do_circle_crop) val -= mean_outside;
				out_v = static_cast<float>(static_cast<double>(m) * val);
			}
			dst[idx] = out_v;
		}
	}
}

// Kernel 4 (3D mode): Trilinear Fourier scatter matching
// FourierBackprojection::backprojectSlice_forward_with_multiplicity.
__global__ void k_backproject_slices_3d(
	const cufftComplex* __restrict__ slices_fs,
	const float* __restrict__ slices_weight,
	const SubtomoSliceParams* __restrict__ slices,
	const int* __restrict__ x_ranges,
	cufftComplex* __restrict__ vol_fs,
	float* __restrict__ vol_ctf,
	float* __restrict__ vol_mult,
	int s2D,
	int sh2D,
	int s3D,
	int sh3D,
	float data_fft_inv_scale,
	int num_slices)
{
	const int s = blockIdx.x;
	if (s >= num_slices) return;

	const int n_pix = s2D * sh2D;
	const int pix = blockIdx.y * blockDim.x + threadIdx.x;
	if (pix >= n_pix) return;

	const int y = pix / sh2D;
	const int x = pix - y * sh2D;

	const int x_start = (y < s2D / 2) ? 0 : 1;
	if (x < x_start) return;

	const SubtomoSliceParams sp = slices[s];
	const int x_end = x_ranges[sp.frame_idx * s2D + y];
	if (x >= x_end) return;

	const double xx = static_cast<double>(x);
	const double yy = (y < s2D / 2) ? static_cast<double>(y) : static_cast<double>(y - s2D);

	double px = xx * sp.ux + yy * sp.vx;
	double py = xx * sp.uy + yy * sp.vy;
	double pz = xx * sp.uz + yy * sp.vz;

	bool conj = false;
	if (px < 0.0)
	{
		px = -px;
		py = -py;
		pz = -pz;
		conj = true;
	}

	const size_t s_idx = static_cast<size_t>(s) * static_cast<size_t>(n_pix) + static_cast<size_t>(pix);
	cufftComplex val = slices_fs[s_idx];
	val.x *= data_fft_inv_scale;
	val.y *= data_fft_inv_scale;
	if (conj) val.y = -val.y;

	const float wgh = slices_weight[s_idx];

	const int x0 = static_cast<int>(floor(px));
	const int y0 = static_cast<int>(floor(py));
	const int z0 = static_cast<int>(floor(pz));

	const size_t vol_elems = static_cast<size_t>(sh3D) * static_cast<size_t>(s3D) * static_cast<size_t>(s3D);
	const size_t vol_off = static_cast<size_t>(sp.part_idx) * vol_elems;
	cufftComplex* dst_fs = vol_fs + vol_off;
	float* dst_ctf = vol_ctf + vol_off;
	float* dst_mult = vol_mult + vol_off;

	const int half3 = s3D / 2;

	for (int dz = 0; dz < 2; dz++)
	{
		const int zg = z0 + dz;
		if (zg < -half3 || zg >= half3) continue;
		const int zi = (zg >= 0) ? zg : (zg + s3D);
		const double fz = 1.0 - fabs(pz - static_cast<double>(zg));

		for (int dy = 0; dy < 2; dy++)
		{
			const int yg = y0 + dy;
			if (yg < -half3 || yg >= half3) continue;
			const int yi = (yg >= 0) ? yg : (yg + s3D);
			const double fy = 1.0 - fabs(py - static_cast<double>(yg));
			const double fyz = sp.proj_scale * fy * fz;

			for (int dx = 0; dx < 2; dx++)
			{
				const int xg = x0 + dx;
				if (xg < 0 || xg >= sh3D) continue;
				const int xi = xg;
				const double fx = 1.0 - fabs(px - static_cast<double>(xg));
				const double m = fyz * fx;

				const float mr = static_cast<float>(m * static_cast<double>(val.x));
				const float mi = static_cast<float>(m * static_cast<double>(val.y));
				const float mw = static_cast<float>(m * static_cast<double>(wgh));
				const float mf = static_cast<float>(m);

				const size_t idx3 =
					(static_cast<size_t>(zi) * static_cast<size_t>(s3D) + static_cast<size_t>(yi))
					* static_cast<size_t>(sh3D) + static_cast<size_t>(xi);

				atomicAdd(&dst_fs[idx3].x, mr);
				atomicAdd(&dst_fs[idx3].y, mi);
				atomicAdd(&dst_ctf[idx3], mw);
				atomicAdd(&dst_mult[idx3], mf);

				if (xi == 0)
				{
					const int yim = (s3D - yi) % s3D;
					const int zim = (s3D - zi) % s3D;
					const size_t idx3m =
						(static_cast<size_t>(zim) * static_cast<size_t>(s3D) + static_cast<size_t>(yim))
						* static_cast<size_t>(sh3D);

					atomicAdd(&dst_fs[idx3m].x, mr);
					atomicAdd(&dst_fs[idx3m].y, -mi);
					atomicAdd(&dst_ctf[idx3m], mw);
					atomicAdd(&dst_mult[idx3m], mf);
				}
			}
		}
	}
}

// Kernel 5 (3D mode): Fused Centering::shiftInSitu + normfft + 3D C2R FFT::Both scaling.
__global__ void k_shift_and_scale_3d(
	cufftComplex* __restrict__ vol_fs,
	int s3D,
	int sh3D,
	float scale_total,
	int batch_particles)
{
	const size_t vol_elems = static_cast<size_t>(sh3D) * static_cast<size_t>(s3D) * static_cast<size_t>(s3D);
	const size_t total = static_cast<size_t>(batch_particles) * vol_elems;
	const size_t gid = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);
	if (gid >= total) return;

	const size_t local = gid % vol_elems;
	const int x = static_cast<int>(local % static_cast<size_t>(sh3D));
	const size_t yz = local / static_cast<size_t>(sh3D);
	const int y = static_cast<int>(yz % static_cast<size_t>(s3D));
	const int z = static_cast<int>(yz / static_cast<size_t>(s3D));

	const float mod = (((x + y + z) & 1) != 0) ? -scale_total : scale_total;
	cufftComplex v = vol_fs[gid];
	v.x *= mod;
	v.y *= mod;
	vol_fs[gid] = v;
}

} // anonymous namespace

struct TomoSubtomoGpuRunner::Impl
{
	SubtomoGpuConfig cfg;
	int sh02D = 0;
	int sh2D = 0;
	int sh3D = 0;
	bool need_real_s2d = false;
	bool need_r2c_s2d = false;
	bool alias_fs_s2d = false;

	int max_batch_particles = 0;
	int max_batch_slices = 0;

	// Streams & events for 2-stream compute/transfer overlap
	cudaStream_t stream_compute = nullptr;
	cudaStream_t stream_xfer = nullptr;
	cudaEvent_t ev_compute_done[2] = {nullptr, nullptr};
	cudaEvent_t ev_d2h_done[2] = {nullptr, nullptr};
	bool has_prev_d2h = false;
	int prev_d2h_slot = 0;

	// Per-tomogram device buffers with capacity tracking for cross-tomogram reuse
	float* d_tomo_stack = nullptr;
	size_t d_tomo_stack_cap = 0;
	float* d_dose_weights = nullptr;
	size_t d_dose_cap = 0;
	float* d_noise_weights = nullptr;
	size_t d_noise_cap = 0;
	int* d_x_ranges = nullptr;
	size_t d_xranges_cap = 0;

	// Per-run aberrations buffers (constant across tomograms)
	double* d_sym_aberr = nullptr;
	float2* d_antisym_aberr = nullptr;
	bool aberr_valid = false;
	int aberr_s2D = 0;
	int aberr_nog = 0;
	bool aberr_has_sym = false;
	bool aberr_has_anti = false;

	// Precomputed radial mask LUTs (constant per box geometry)
	float* d_precrop_mask = nullptr;
	int* d_precrop_outside_idx = nullptr;
	int precrop_outside_cnt = 0;
	int precrop_lut_s02D = 0;

	float* d_postcrop_grid_mask = nullptr;
	int* d_postcrop_outside_idx = nullptr;
	int postcrop_outside_cnt = 0;
	int postcrop_lut_s2D = 0;
	int postcrop_lut_boundary = -1;
	bool postcrop_lut_cc = false;
	bool postcrop_lut_ncc = false;
	bool postcrop_lut_grid = false;

	// Persistent batch workspace geometry key
	bool batch_valid = false;
	bool batch_clamped_to_hint = false;
	size_t batch_vram_bytes = 0;
	int batch_s02D = 0;
	int batch_s2D = 0;
	int batch_s3D = 0;
	int batch_out2D = 0;
	bool batch_alias_fs_s2d = false;
	bool batch_do_stack2d = false;
	bool batch_need_real_s2d = false;
	bool batch_need_r2c_s2d = false;
	bool batch_need_ctf_vol = false;
	bool batch_need_mult_vol = false;
	bool batch_fast_opt = false;

	// Per-batch device workspace
	SubtomoSliceParams* d_slices[2] = {nullptr, nullptr};
	double2* d_phase_x = nullptr;
	double2* d_phase_y = nullptr;
	float* d_rs_s02d = nullptr;
	cufftComplex* d_fs_s02d = nullptr;
	cufftComplex* d_fs_s2d = nullptr;   // aliases d_fs_s02d when binning == 1.0
	float* d_rs_s2d = nullptr;
	float* d_out_crop = nullptr;        // stack2d only
	float* d_weight_s2d = nullptr;      // 3D mode only
	cufftComplex* d_vol_fs = nullptr;   // 3D mode only
	float* d_vol_ctf = nullptr;         // 3D mode only
	float* d_vol_mult = nullptr;        // 3D mode only
	float* d_vol_rs = nullptr;          // 3D mode only

	// Single shared cuFFT workarea + bucketed plan caches
	void* d_cufft_work = nullptr;
	size_t d_cufft_work_bytes = 0;
	std::vector<PlanBucket> plans_r2c_s02d;
	std::vector<PlanBucket> plans_c2r_s2d;
	std::vector<PlanBucket> plans_r2c_s2d;
	std::vector<PlanBucket> plans_c2r_3d;

	// Double-buffered pinned host staging buffers (slots 0 and 1)
	SubtomoSliceParams* h_slices_pinned[2] = {nullptr, nullptr};
	float* h_stack2d[2] = {nullptr, nullptr};
	float* h_vol_data[2] = {nullptr, nullptr};
	float* h_vol_ctf[2] = {nullptr, nullptr};
	float* h_vol_mult[2] = {nullptr, nullptr};

	void releaseBatchWorkspace()
	{
		destroyPlanBuckets(plans_r2c_s02d);
		destroyPlanBuckets(plans_c2r_s2d);
		destroyPlanBuckets(plans_r2c_s2d);
		destroyPlanBuckets(plans_c2r_3d);
		if (d_cufft_work) { cudaFree(d_cufft_work); d_cufft_work = nullptr; d_cufft_work_bytes = 0; }

		for (int i = 0; i < 2; i++)
		{
			if (d_slices[i]) { cudaFree(d_slices[i]); d_slices[i] = nullptr; }
			if (h_slices_pinned[i]) { cudaFreeHost(h_slices_pinned[i]); h_slices_pinned[i] = nullptr; }
			if (h_stack2d[i]) { cudaFreeHost(h_stack2d[i]); h_stack2d[i] = nullptr; }
			if (h_vol_data[i]) { cudaFreeHost(h_vol_data[i]); h_vol_data[i] = nullptr; }
			if (h_vol_ctf[i]) { cudaFreeHost(h_vol_ctf[i]); h_vol_ctf[i] = nullptr; }
			if (h_vol_mult[i]) { cudaFreeHost(h_vol_mult[i]); h_vol_mult[i] = nullptr; }
		}

		if (d_phase_x) { cudaFree(d_phase_x); d_phase_x = nullptr; }
		if (d_phase_y) { cudaFree(d_phase_y); d_phase_y = nullptr; }
		if (d_rs_s02d) { cudaFree(d_rs_s02d); d_rs_s02d = nullptr; }
		if (d_fs_s2d && !batch_alias_fs_s2d) { cudaFree(d_fs_s2d); }
		d_fs_s2d = nullptr;
		if (d_fs_s02d) { cudaFree(d_fs_s02d); d_fs_s02d = nullptr; }
		if (d_rs_s2d) { cudaFree(d_rs_s2d); d_rs_s2d = nullptr; }
		if (d_out_crop) { cudaFree(d_out_crop); d_out_crop = nullptr; }
		if (d_weight_s2d) { cudaFree(d_weight_s2d); d_weight_s2d = nullptr; }
		if (d_vol_fs) { cudaFree(d_vol_fs); d_vol_fs = nullptr; }
		if (d_vol_ctf) { cudaFree(d_vol_ctf); d_vol_ctf = nullptr; }
		if (d_vol_mult) { cudaFree(d_vol_mult); d_vol_mult = nullptr; }
		if (d_vol_rs) { cudaFree(d_vol_rs); d_vol_rs = nullptr; }

		batch_valid = false;
		batch_clamped_to_hint = false;
		batch_vram_bytes = 0;
		batch_alias_fs_s2d = false;
		max_batch_particles = 0;
		max_batch_slices = 0;
	}

	void releaseLuts()
	{
		if (d_precrop_mask) { cudaFree(d_precrop_mask); d_precrop_mask = nullptr; }
		if (d_precrop_outside_idx) { cudaFree(d_precrop_outside_idx); d_precrop_outside_idx = nullptr; }
		precrop_outside_cnt = 0;
		precrop_lut_s02D = 0;

		if (d_postcrop_grid_mask) { cudaFree(d_postcrop_grid_mask); d_postcrop_grid_mask = nullptr; }
		if (d_postcrop_outside_idx) { cudaFree(d_postcrop_outside_idx); d_postcrop_outside_idx = nullptr; }
		postcrop_outside_cnt = 0;
		postcrop_lut_s2D = 0;
		postcrop_lut_boundary = -1;
	}

	void releaseAberrations()
	{
		if (d_sym_aberr) { cudaFree(d_sym_aberr); d_sym_aberr = nullptr; }
		if (d_antisym_aberr) { cudaFree(d_antisym_aberr); d_antisym_aberr = nullptr; }
		aberr_valid = false;
		aberr_s2D = 0;
		aberr_nog = 0;
		aberr_has_sym = false;
		aberr_has_anti = false;
	}

	void releaseTomoBuffers()
	{
		if (d_tomo_stack) { cudaFree(d_tomo_stack); d_tomo_stack = nullptr; d_tomo_stack_cap = 0; }
		if (d_dose_weights) { cudaFree(d_dose_weights); d_dose_weights = nullptr; d_dose_cap = 0; }
		if (d_noise_weights) { cudaFree(d_noise_weights); d_noise_weights = nullptr; d_noise_cap = 0; }
		if (d_x_ranges) { cudaFree(d_x_ranges); d_x_ranges = nullptr; d_xranges_cap = 0; }
	}

	void release()
	{
		releaseBatchWorkspace();
		releaseLuts();
		releaseAberrations();
		releaseTomoBuffers();

		for (int i = 0; i < 2; i++)
		{
			if (ev_compute_done[i]) { cudaEventDestroy(ev_compute_done[i]); ev_compute_done[i] = nullptr; }
			if (ev_d2h_done[i]) { cudaEventDestroy(ev_d2h_done[i]); ev_d2h_done[i] = nullptr; }
		}
		if (stream_compute) { cudaStreamDestroy(stream_compute); stream_compute = nullptr; }
		if (stream_xfer) { cudaStreamDestroy(stream_xfer); stream_xfer = nullptr; }

		has_prev_d2h = false;
		prev_d2h_slot = 0;
		alias_fs_s2d = false;
		cudaGetLastError();
	}

	bool ensureStreamsAndEvents()
	{
		if (!stream_compute)
		{
			if (cudaStreamCreate(&stream_compute) != cudaSuccess) return false;
		}
		if (!stream_xfer)
		{
			if (cudaStreamCreate(&stream_xfer) != cudaSuccess) return false;
		}
		for (int i = 0; i < 2; i++)
		{
			if (!ev_compute_done[i])
			{
				if (cudaEventCreateWithFlags(&ev_compute_done[i], cudaEventDisableTiming) != cudaSuccess)
					return false;
			}
			if (!ev_d2h_done[i])
			{
				if (cudaEventCreateWithFlags(&ev_d2h_done[i], cudaEventDisableTiming) != cudaSuccess)
					return false;
			}
		}
		return true;
	}

	bool ensurePrecropLut(int s02D)
	{
		if (d_precrop_mask != nullptr && precrop_lut_s02D == s02D) return true;
		if (d_precrop_mask) { cudaFree(d_precrop_mask); d_precrop_mask = nullptr; }
		if (d_precrop_outside_idx) { cudaFree(d_precrop_outside_idx); d_precrop_outside_idx = nullptr; }
		precrop_outside_cnt = 0;
		precrop_lut_s02D = 0;

		const int n_pix = s02D * s02D;
		const int half = s02D / 2;
		const double mx = static_cast<double>(half);
		const double my = static_cast<double>(half);
		const double crop_rad = mx;
		const double falloff = 5.0;

		std::vector<float> h_mask(static_cast<size_t>(n_pix), 0.0f);
		std::vector<int> h_outside;
		h_outside.reserve(static_cast<size_t>(n_pix) / 4);

		for (int sy = 0; sy < s02D; sy++)
		{
			const double dy = static_cast<double>(sy) - my;
			const double dy2 = dy * dy;
			for (int sx = 0; sx < s02D; sx++)
			{
				const double dx = static_cast<double>(sx) - mx;
				const double r = sqrt(dx * dx + dy2);
				if (r > crop_rad)
				{
					h_outside.push_back(sy * s02D + sx);
				}
			}
		}

		// Store precrop_mask in destination (center-shifted) layout for coalesced reads in Pass 2
		for (int y = 0; y < s02D; y++)
		{
			const int sy = (y + half) % s02D;
			const double dy = static_cast<double>(sy) - my;
			const double dy2 = dy * dy;
			for (int x = 0; x < s02D; x++)
			{
				const int sx = (x + half) % s02D;
				const double dx = static_cast<double>(sx) - mx;
				const double r = sqrt(dx * dx + dy2);
				double c;
				if (r < crop_rad - falloff) c = 1.0;
				else if (r < crop_rad) c = 0.5 - 0.5 * cos(TOMO_PI * (crop_rad - r) / falloff);
				else c = 0.0;
				h_mask[static_cast<size_t>(y * s02D + x)] = static_cast<float>(c);
			}
		}

		if (cudaMalloc(&d_precrop_mask, static_cast<size_t>(n_pix) * sizeof(float)) != cudaSuccess ||
		    cudaMemcpyAsync(d_precrop_mask, h_mask.data(), static_cast<size_t>(n_pix) * sizeof(float),
		                    cudaMemcpyHostToDevice, stream_compute) != cudaSuccess)
		{
			return false;
		}

		precrop_outside_cnt = static_cast<int>(h_outside.size());
		if (precrop_outside_cnt > 0)
		{
			const size_t ob = static_cast<size_t>(precrop_outside_cnt) * sizeof(int);
			if (cudaMalloc(&d_precrop_outside_idx, ob) != cudaSuccess ||
			    cudaMemcpyAsync(d_precrop_outside_idx, h_outside.data(), ob,
			                    cudaMemcpyHostToDevice, stream_compute) != cudaSuccess)
			{
				return false;
			}
		}

		if (cudaStreamSynchronize(stream_compute) != cudaSuccess) return false;
		precrop_lut_s02D = s02D;
		return true;
	}

	bool ensurePostcropGridLut(
		int s2D,
		int boundary,
		bool do_circle_crop,
		bool do_narrow_circle_crop,
		bool do_gridding_precorr)
	{
		if (d_postcrop_grid_mask != nullptr &&
		    postcrop_lut_s2D == s2D &&
		    postcrop_lut_boundary == boundary &&
		    postcrop_lut_cc == do_circle_crop &&
		    postcrop_lut_ncc == do_narrow_circle_crop &&
		    postcrop_lut_grid == do_gridding_precorr)
		{
			return true;
		}

		if (d_postcrop_grid_mask) { cudaFree(d_postcrop_grid_mask); d_postcrop_grid_mask = nullptr; }
		if (d_postcrop_outside_idx) { cudaFree(d_postcrop_outside_idx); d_postcrop_outside_idx = nullptr; }
		postcrop_outside_cnt = 0;
		postcrop_lut_s2D = 0;
		postcrop_lut_boundary = -1;

		const int n_pix = s2D * s2D;
		const int half = s2D / 2;
		const double mx = static_cast<double>(half);
		const double my = static_cast<double>(half);
		const double crop_boundary = do_narrow_circle_crop ? static_cast<double>(boundary) : 0.0;
		const double crop_rad = mx - crop_boundary;
		const double grid_crop_rad = mx - static_cast<double>(boundary);
		const double falloff = 5.0;

		std::vector<float> h_mask(static_cast<size_t>(n_pix), 1.0f);
		std::vector<int> h_outside;
		if (do_circle_crop) h_outside.reserve(static_cast<size_t>(n_pix) / 4);

		for (int y = 0; y < s2D; y++)
		{
			const double dy = static_cast<double>(y) - my;
			const double dy2 = dy * dy;
			for (int x = 0; x < s2D; x++)
			{
				const double dx = static_cast<double>(x) - mx;
				const double r = sqrt(dx * dx + dy2);
				const int idx = y * s2D + x;

				if (do_circle_crop && r > crop_rad)
				{
					h_outside.push_back(idx);
				}

				double m = 1.0;
				if (do_circle_crop)
				{
					double c;
					if (r < crop_rad - falloff) c = 1.0;
					else if (r < crop_rad) c = 0.5 - 0.5 * cos(TOMO_PI * (crop_rad - r) / falloff);
					else c = 0.0;
					m *= c;
				}
				if (do_gridding_precorr)
				{
					double g;
					if (r < 1.0) g = 1.0;
					else if (r < grid_crop_rad - 1.0) g = r / sin(TOMO_PI * r / grid_crop_rad);
					else g = 0.0;
					m *= g;
				}
				h_mask[static_cast<size_t>(idx)] = static_cast<float>(m);
			}
		}

		if (cudaMalloc(&d_postcrop_grid_mask, static_cast<size_t>(n_pix) * sizeof(float)) != cudaSuccess ||
		    cudaMemcpyAsync(d_postcrop_grid_mask, h_mask.data(), static_cast<size_t>(n_pix) * sizeof(float),
		                    cudaMemcpyHostToDevice, stream_compute) != cudaSuccess)
		{
			return false;
		}

		postcrop_outside_cnt = static_cast<int>(h_outside.size());
		if (postcrop_outside_cnt > 0)
		{
			const size_t ob = static_cast<size_t>(postcrop_outside_cnt) * sizeof(int);
			if (cudaMalloc(&d_postcrop_outside_idx, ob) != cudaSuccess ||
			    cudaMemcpyAsync(d_postcrop_outside_idx, h_outside.data(), ob,
			                    cudaMemcpyHostToDevice, stream_compute) != cudaSuccess)
			{
				return false;
			}
		}

		if (cudaStreamSynchronize(stream_compute) != cudaSuccess) return false;
		postcrop_lut_s2D = s2D;
		postcrop_lut_boundary = boundary;
		postcrop_lut_cc = do_circle_crop;
		postcrop_lut_ncc = do_narrow_circle_crop;
		postcrop_lut_grid = do_gridding_precorr;
		return true;
	}
};

TomoSubtomoGpuRunner::TomoSubtomoGpuRunner()
: impl_(new Impl())
{
}

TomoSubtomoGpuRunner::~TomoSubtomoGpuRunner()
{
	if (impl_)
	{
		impl_->release();
		delete impl_;
		impl_ = nullptr;
	}
}

void TomoSubtomoGpuRunner::release()
{
	if (impl_) impl_->release();
}

int TomoSubtomoGpuRunner::maxBatchParticles() const
{
	return impl_ ? impl_->max_batch_particles : 0;
}

int TomoSubtomoGpuRunner::maxBatchSlices() const
{
	return impl_ ? impl_->max_batch_slices : 0;
}

SubtomoSliceParams* TomoSubtomoGpuRunner::hostSlicesPtr(int slot)
{
	return impl_->h_slices_pinned[slot & 1];
}

const float* TomoSubtomoGpuRunner::hostStack2dPtr(int slot) const
{
	return impl_->h_stack2d[slot & 1];
}

const float* TomoSubtomoGpuRunner::hostVolDataPtr(int slot) const
{
	return impl_->h_vol_data[slot & 1];
}

const float* TomoSubtomoGpuRunner::hostVolCtfPtr(int slot) const
{
	return impl_->h_vol_ctf[slot & 1];
}

const float* TomoSubtomoGpuRunner::hostVolMultPtr(int slot) const
{
	return impl_->h_vol_mult[slot & 1];
}

bool TomoSubtomoGpuRunner::initTomogram(
	const SubtomoGpuConfig& cfg,
	const float* h_tomo_stack,
	const float* h_dose_weights,
	const float* h_noise_weights,
	const int* h_x_ranges,
	const double* h_sym_aberr,
	const float* h_antisym_aberr_ri,
	int num_particles,
	std::string& fallback_reason)
{
	fallback_reason.clear();

	if (num_particles <= 0 || cfg.fc <= 0 || cfg.w0 <= 0 || cfg.h0 <= 0)
	{
		fallback_reason = "empty tomogram or particle set";
		return false;
	}

	const bool fast_opt = (cfg.opt_mode >= 1);
	if (!fast_opt)
	{
		impl_->release();
	}

	impl_->cfg = cfg;
	impl_->sh02D = cfg.s02D / 2 + 1;
	impl_->sh2D = cfg.s2D / 2 + 1;
	impl_->sh3D = cfg.s3D / 2 + 1;
	impl_->need_real_s2d = cfg.do_stack2d || cfg.do_circle_crop || cfg.do_gridding_precorrection;
	impl_->need_r2c_s2d = !cfg.do_stack2d && (cfg.do_circle_crop || cfg.do_gridding_precorrection);
	impl_->alias_fs_s2d = (cfg.binning == 1.0 && cfg.s02D == cfg.s2D);
	impl_->has_prev_d2h = false;
	impl_->prev_d2h_slot = 0;

	auto failCleanup = [&](const std::string& reason) -> bool {
		fallback_reason = reason;
		impl_->release();
		return false;
	};

	if (!impl_->ensureStreamsAndEvents())
	{
		return failCleanup("cudaStreamCreate / cudaEventCreate failed");
	}

	const size_t stack_bytes =
		static_cast<size_t>(cfg.w0) * static_cast<size_t>(cfg.h0)
		* static_cast<size_t>(cfg.fc) * sizeof(float);

	// Reclaim old tomogram stack if capacity is incompatible before checking free VRAM
	if (impl_->d_tomo_stack != nullptr &&
	    (stack_bytes > impl_->d_tomo_stack_cap || impl_->d_tomo_stack_cap > stack_bytes * 2ULL))
	{
		cudaFree(impl_->d_tomo_stack);
		impl_->d_tomo_stack = nullptr;
		impl_->d_tomo_stack_cap = 0;
	}

	const size_t free_vram_now = queryFreeVramBytes();
	const size_t effective_free_vram =
		free_vram_now + impl_->d_tomo_stack_cap + impl_->batch_vram_bytes;

	if (effective_free_vram == 0 ||
	    static_cast<double>(stack_bytes) > 0.60 * static_cast<double>(effective_free_vram))
	{
		std::ostringstream oss;
		oss << "tomogram.stack (" << (stack_bytes / (1024ULL * 1024ULL))
		    << " MiB) exceeds 60% of free VRAM (" << (effective_free_vram / (1024ULL * 1024ULL)) << " MiB)";
		return failCleanup(oss.str());
	}

	// If existing batch workspace leaves too little room to allocate a larger tomogram stack,
	// release batch workspace first so it can be re-sized cleanly.
	if (impl_->d_tomo_stack == nullptr && impl_->batch_valid &&
	    static_cast<double>(stack_bytes) > 0.80 * static_cast<double>(free_vram_now))
	{
		impl_->releaseBatchWorkspace();
	}

	auto ensureDevBuf = [&](void** ptr, size_t& cap, size_t needed) -> bool {
		if (needed == 0) return true;
		if (*ptr != nullptr && cap >= needed && cap <= needed * 2ULL)
		{
			return true;
		}
		if (*ptr != nullptr)
		{
			cudaFree(*ptr);
			*ptr = nullptr;
			cap = 0;
		}
		if (cudaMalloc(ptr, needed) != cudaSuccess)
		{
			*ptr = nullptr;
			cap = 0;
			cudaGetLastError();
			return false;
		}
		cap = needed;
		return true;
	};

	if (!ensureDevBuf(reinterpret_cast<void**>(&impl_->d_tomo_stack), impl_->d_tomo_stack_cap, stack_bytes))
	{
		if (impl_->batch_valid)
		{
			impl_->releaseBatchWorkspace();
			if (!ensureDevBuf(reinterpret_cast<void**>(&impl_->d_tomo_stack), impl_->d_tomo_stack_cap, stack_bytes))
			{
				return failCleanup("cudaMalloc failed for tomogram.stack");
			}
		}
		else
		{
			return failCleanup("cudaMalloc failed for tomogram.stack");
		}
	}

	if (cudaMemcpyAsync(impl_->d_tomo_stack, h_tomo_stack, stack_bytes,
	                    cudaMemcpyHostToDevice, impl_->stream_compute) != cudaSuccess)
	{
		return failCleanup("cudaMemcpyAsync failed for tomogram.stack");
	}

	const size_t slice2d_fs_elems = static_cast<size_t>(impl_->sh2D) * static_cast<size_t>(cfg.s2D);

	if (cfg.do_ctf && h_dose_weights != nullptr)
	{
		const size_t bytes = static_cast<size_t>(cfg.fc) * slice2d_fs_elems * sizeof(float);
		if (!ensureDevBuf(reinterpret_cast<void**>(&impl_->d_dose_weights), impl_->d_dose_cap, bytes) ||
		    cudaMemcpyAsync(impl_->d_dose_weights, h_dose_weights, bytes,
		                    cudaMemcpyHostToDevice, impl_->stream_compute) != cudaSuccess)
		{
			return failCleanup("failed to upload doseWeights");
		}
	}

	if (cfg.do_whiten && h_noise_weights != nullptr)
	{
		const size_t bytes = static_cast<size_t>(cfg.fc) * slice2d_fs_elems * sizeof(float);
		if (!ensureDevBuf(reinterpret_cast<void**>(&impl_->d_noise_weights), impl_->d_noise_cap, bytes) ||
		    cudaMemcpyAsync(impl_->d_noise_weights, h_noise_weights, bytes,
		                    cudaMemcpyHostToDevice, impl_->stream_compute) != cudaSuccess)
		{
			return failCleanup("failed to upload noiseWeights");
		}
	}

	if (!cfg.do_stack2d && h_x_ranges != nullptr)
	{
		const size_t bytes = static_cast<size_t>(cfg.fc) * static_cast<size_t>(cfg.s2D) * sizeof(int);
		if (!ensureDevBuf(reinterpret_cast<void**>(&impl_->d_x_ranges), impl_->d_xranges_cap, bytes) ||
		    cudaMemcpyAsync(impl_->d_x_ranges, h_x_ranges, bytes,
		                    cudaMemcpyHostToDevice, impl_->stream_compute) != cudaSuccess)
		{
			return failCleanup("failed to upload xRanges");
		}
	}

	// Upload aberrations ONCE per run when geometry & optics group count match
	const bool aberr_matches =
		impl_->aberr_valid &&
		impl_->aberr_s2D == cfg.s2D &&
		impl_->aberr_nog == cfg.num_optics_groups &&
		impl_->aberr_has_sym == cfg.has_sym_aberr &&
		impl_->aberr_has_anti == cfg.has_antisym_aberr;

	if (!aberr_matches)
	{
		impl_->releaseAberrations();
		if (cfg.has_sym_aberr && cfg.num_optics_groups > 0 && h_sym_aberr != nullptr)
		{
			const size_t bytes = static_cast<size_t>(cfg.num_optics_groups) * slice2d_fs_elems * sizeof(double);
			if (cudaMalloc(&impl_->d_sym_aberr, bytes) != cudaSuccess ||
			    cudaMemcpyAsync(impl_->d_sym_aberr, h_sym_aberr, bytes,
			                    cudaMemcpyHostToDevice, impl_->stream_compute) != cudaSuccess)
			{
				return failCleanup("failed to upload symmetrical aberrations");
			}
		}

		if (cfg.has_antisym_aberr && cfg.num_optics_groups > 0 && h_antisym_aberr_ri != nullptr)
		{
			const size_t bytes = static_cast<size_t>(cfg.num_optics_groups) * slice2d_fs_elems * sizeof(float2);
			if (cudaMalloc(&impl_->d_antisym_aberr, bytes) != cudaSuccess ||
			    cudaMemcpyAsync(impl_->d_antisym_aberr, h_antisym_aberr_ri, bytes,
			                    cudaMemcpyHostToDevice, impl_->stream_compute) != cudaSuccess)
			{
				return failCleanup("failed to upload antisymmetrical aberrations");
			}
		}
		impl_->aberr_valid = true;
		impl_->aberr_s2D = cfg.s2D;
		impl_->aberr_nog = cfg.num_optics_groups;
		impl_->aberr_has_sym = cfg.has_sym_aberr;
		impl_->aberr_has_anti = cfg.has_antisym_aberr;
	}

	// Precompute radial mask LUTs once per box geometry when fast_opt is enabled
	if (fast_opt)
	{
		if (cfg.do_circle_precrop)
		{
			if (!impl_->ensurePrecropLut(cfg.s02D))
			{
				return failCleanup("failed to initialize precrop radial mask LUT");
			}
		}
		if (impl_->need_real_s2d)
		{
			if (!impl_->ensurePostcropGridLut(
				cfg.s2D, cfg.boundary, cfg.do_circle_crop,
				cfg.do_narrow_circle_crop, cfg.do_gridding_precorrection))
			{
				return failCleanup("failed to initialize postcrop/gridding radial mask LUT");
			}
		}
	}

	// Check if existing persistent batch workspace & cuFFT plans can be reused directly
	const bool batch_matches =
		fast_opt &&
		impl_->batch_valid &&
		impl_->batch_s02D == cfg.s02D &&
		impl_->batch_s2D == cfg.s2D &&
		impl_->batch_s3D == cfg.s3D &&
		impl_->batch_out2D == cfg.out2D &&
		impl_->batch_alias_fs_s2d == impl_->alias_fs_s2d &&
		impl_->batch_do_stack2d == cfg.do_stack2d &&
		impl_->batch_need_real_s2d == impl_->need_real_s2d &&
		impl_->batch_need_r2c_s2d == impl_->need_r2c_s2d &&
		impl_->batch_need_ctf_vol == cfg.need_ctf_vol &&
		impl_->batch_need_mult_vol == cfg.need_mult_vol &&
		impl_->batch_fast_opt == fast_opt &&
		impl_->max_batch_particles >= 1 &&
		impl_->max_batch_slices >= cfg.fc &&
		!(num_particles > impl_->max_batch_particles && impl_->batch_clamped_to_hint);

	if (batch_matches)
	{
		if (cudaStreamSynchronize(impl_->stream_compute) != cudaSuccess)
		{
			return failCleanup("cudaStreamSynchronize failed after per-tomogram upload");
		}
		return true;
	}

	// Need to allocate (or re-allocate) batch workspace, pinned buffers, and cuFFT plans
	impl_->releaseBatchWorkspace();

	const size_t free_after_tomo = queryFreeVramBytes();
	const size_t vram_budget = std::min(
		static_cast<size_t>(0.55 * static_cast<double>(free_after_tomo)),
		static_cast<size_t>(2ULL * 1024ULL * 1024ULL * 1024ULL));

	const size_t bytes_per_slice_base =
		static_cast<size_t>(cfg.s02D) * static_cast<size_t>(cfg.s02D) * sizeof(float) +
		static_cast<size_t>(impl_->sh02D) * static_cast<size_t>(cfg.s02D) * sizeof(cufftComplex) +
		(impl_->alias_fs_s2d ? 0ULL : static_cast<size_t>(impl_->sh2D) * static_cast<size_t>(cfg.s2D) * sizeof(cufftComplex)) +
		(impl_->need_real_s2d ? static_cast<size_t>(cfg.s2D) * static_cast<size_t>(cfg.s2D) * sizeof(float) : 0ULL) +
		(cfg.do_stack2d ? static_cast<size_t>(cfg.out2D) * static_cast<size_t>(cfg.out2D) * sizeof(float) : 0ULL) +
		(!cfg.do_stack2d ? static_cast<size_t>(impl_->sh2D) * static_cast<size_t>(cfg.s2D) * sizeof(float) : 0ULL) +
		(fast_opt ? (static_cast<size_t>(impl_->sh2D + cfg.s2D) * sizeof(double2)) : 0ULL) +
		2ULL * sizeof(SubtomoSliceParams);

	const size_t vol_fs_elems = static_cast<size_t>(impl_->sh3D) * static_cast<size_t>(cfg.s3D) * static_cast<size_t>(cfg.s3D);
	const size_t vol_rs_elems = static_cast<size_t>(cfg.s3D) * static_cast<size_t>(cfg.s3D) * static_cast<size_t>(cfg.s3D);
	const size_t bytes_per_part_3d = cfg.do_stack2d ? 0ULL :
		(vol_fs_elems * (sizeof(cufftComplex) + 2 * sizeof(float)) + vol_rs_elems * sizeof(float));

	// Factor 1.35x accounts for single shared cuFFT workarea overhead
	const size_t bytes_per_particle =
		static_cast<size_t>(1.35 * static_cast<double>(static_cast<size_t>(cfg.fc) * bytes_per_slice_base + bytes_per_part_3d));

	if (bytes_per_particle == 0 || free_after_tomo < 64ULL * 1024ULL * 1024ULL)
	{
		return failCleanup("insufficient free VRAM after tomogram upload");
	}

	const int target_particles = std::max(num_particles, cfg.max_particles_hint);
	int B = static_cast<int>(vram_budget / std::max<size_t>(1, bytes_per_particle));
	if (B > 64) B = 64;
	bool clamped_to_hint = false;
	if (B > target_particles)
	{
		B = target_particles;
		clamped_to_hint = true;
	}
	if (B < 1) B = 1;

	// Cap double-buffered pinned host staging memory to <= 512 MiB
	const size_t host_bytes_per_particle = cfg.do_stack2d
		? (static_cast<size_t>(cfg.fc) * static_cast<size_t>(cfg.out2D) * static_cast<size_t>(cfg.out2D) * sizeof(float))
		: (vol_rs_elems * sizeof(float)
		   + (cfg.need_ctf_vol ? vol_fs_elems * sizeof(float) : 0ULL)
		   + (cfg.need_mult_vol ? vol_fs_elems * sizeof(float) : 0ULL));

	const size_t max_host_staging_bytes = 512ULL * 1024ULL * 1024ULL;
	if (host_bytes_per_particle > 0)
	{
		const int max_B_host = static_cast<int>(max_host_staging_bytes / (2ULL * host_bytes_per_particle));
		if (max_B_host >= 1 && B > max_B_host)
		{
			B = max_B_host;
			clamped_to_hint = false;
		}
	}

	if (cfg.fc > 0 && B * cfg.fc > 32768)
	{
		B = std::max(1, 32768 / cfg.fc);
		clamped_to_hint = false;
	}

	bool allocated = false;
	while (B >= 1)
	{
		const int S = B * cfg.fc;
		impl_->max_batch_particles = B;
		impl_->max_batch_slices = S;
		impl_->batch_alias_fs_s2d = impl_->alias_fs_s2d;

		bool ok = true;
		size_t vram_used = 0;

		auto tryDevAlloc = [&](void** ptr, size_t bytes) {
			if (!ok || bytes == 0) return;
			if (cudaMalloc(ptr, bytes) != cudaSuccess)
			{
				*ptr = nullptr;
				cudaGetLastError();
				ok = false;
			}
			else
			{
				vram_used += bytes;
			}
		};
		auto tryHostAlloc = [&](void** ptr, size_t bytes) {
			if (!ok || bytes == 0) return;
			if (cudaMallocHost(ptr, bytes) != cudaSuccess)
			{
				*ptr = nullptr;
				cudaGetLastError();
				ok = false;
			}
		};

		const size_t rs_s02d_bytes = static_cast<size_t>(S) * static_cast<size_t>(cfg.s02D) * static_cast<size_t>(cfg.s02D) * sizeof(float);
		const size_t fs_s02d_bytes = static_cast<size_t>(S) * static_cast<size_t>(impl_->sh02D) * static_cast<size_t>(cfg.s02D) * sizeof(cufftComplex);
		const size_t fs_s2d_bytes = static_cast<size_t>(S) * static_cast<size_t>(impl_->sh2D) * static_cast<size_t>(cfg.s2D) * sizeof(cufftComplex);
		const size_t rs_s2d_bytes = static_cast<size_t>(S) * static_cast<size_t>(cfg.s2D) * static_cast<size_t>(cfg.s2D) * sizeof(float);

		for (int slot = 0; slot < 2; slot++)
		{
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_slices[slot]), static_cast<size_t>(S) * sizeof(SubtomoSliceParams));
			tryHostAlloc(reinterpret_cast<void**>(&impl_->h_slices_pinned[slot]), static_cast<size_t>(S) * sizeof(SubtomoSliceParams));
		}

		if (fast_opt)
		{
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_phase_x),
			            static_cast<size_t>(S) * static_cast<size_t>(impl_->sh2D) * sizeof(double2));
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_phase_y),
			            static_cast<size_t>(S) * static_cast<size_t>(cfg.s2D) * sizeof(double2));
		}

		tryDevAlloc(reinterpret_cast<void**>(&impl_->d_rs_s02d), rs_s02d_bytes);
		tryDevAlloc(reinterpret_cast<void**>(&impl_->d_fs_s02d), fs_s02d_bytes);
		if (impl_->alias_fs_s2d)
		{
			impl_->d_fs_s2d = impl_->d_fs_s02d;
		}
		else
		{
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_fs_s2d), fs_s2d_bytes);
		}
		if (impl_->need_real_s2d)
		{
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_rs_s2d), rs_s2d_bytes);
		}

		if (cfg.do_stack2d)
		{
			const size_t out_bytes = static_cast<size_t>(S) * static_cast<size_t>(cfg.out2D) * static_cast<size_t>(cfg.out2D) * sizeof(float);
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_out_crop), out_bytes);
			tryHostAlloc(reinterpret_cast<void**>(&impl_->h_stack2d[0]), out_bytes);
			tryHostAlloc(reinterpret_cast<void**>(&impl_->h_stack2d[1]), out_bytes);
		}
		else
		{
			const size_t w_bytes = static_cast<size_t>(S) * static_cast<size_t>(impl_->sh2D) * static_cast<size_t>(cfg.s2D) * sizeof(float);
			const size_t vfs_bytes = static_cast<size_t>(B) * vol_fs_elems * sizeof(cufftComplex);
			const size_t vct_bytes = static_cast<size_t>(B) * vol_fs_elems * sizeof(float);
			const size_t vrs_bytes = static_cast<size_t>(B) * vol_rs_elems * sizeof(float);

			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_weight_s2d), w_bytes);
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_vol_fs), vfs_bytes);
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_vol_ctf), vct_bytes);
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_vol_mult), vct_bytes);
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_vol_rs), vrs_bytes);

			for (int slot = 0; slot < 2; slot++)
			{
				tryHostAlloc(reinterpret_cast<void**>(&impl_->h_vol_data[slot]), vrs_bytes);
				if (cfg.need_ctf_vol)
					tryHostAlloc(reinterpret_cast<void**>(&impl_->h_vol_ctf[slot]), vct_bytes);
				if (cfg.need_mult_vol)
					tryHostAlloc(reinterpret_cast<void**>(&impl_->h_vol_mult[slot]), vct_bytes);
			}
		}

		// Create bucketed cuFFT plans sharing ONE external d_cufft_work workspace
		size_t max_work_size = 0;
		auto createBuckets = [&](
			std::vector<PlanBucket>& out_buckets,
			int rank, int* n, int* inembed, int idist,
			int* onembed, int odist, cufftType type,
			const std::vector<int>& batch_sizes)
		{
			for (size_t i = 0; i < batch_sizes.size() && ok; i++)
			{
				cufftHandle plan = 0;
				size_t ws = 0;
				if (cufftCreate(&plan) != CUFFT_SUCCESS)
				{
					ok = false;
					break;
				}
				if (cufftSetAutoAllocation(plan, 0) != CUFFT_SUCCESS ||
				    cufftMakePlanMany(plan, rank, n, inembed, 1, idist,
				                      onembed, 1, odist, type, batch_sizes[i], &ws) != CUFFT_SUCCESS ||
				    cufftSetStream(plan, impl_->stream_compute) != CUFFT_SUCCESS)
				{
					cufftDestroy(plan);
					ok = false;
					break;
				}
				if (ws > max_work_size) max_work_size = ws;
				out_buckets.push_back(PlanBucket{batch_sizes[i], plan});
			}
		};

		const int min_slice_bucket = std::max(1, std::min(16, cfg.fc));
		const std::vector<int> slice_buckets = buildBucketSizes(S, min_slice_bucket, cfg.fc, fast_opt);
		const std::vector<int> vol_buckets = buildBucketSizes(B, 1, 0, fast_opt);

		if (ok)
		{
			int n0[2] = {cfg.s02D, cfg.s02D};
			int in0[2] = {cfg.s02D, cfg.s02D};
			int on0[2] = {cfg.s02D, impl_->sh02D};
			createBuckets(impl_->plans_r2c_s02d, 2, n0, in0, cfg.s02D * cfg.s02D,
			              on0, cfg.s02D * impl_->sh02D, CUFFT_R2C, slice_buckets);
		}

		if (ok && impl_->need_real_s2d)
		{
			int n2[2] = {cfg.s2D, cfg.s2D};
			int in2[2] = {cfg.s2D, impl_->sh2D};
			int on2[2] = {cfg.s2D, cfg.s2D};
			createBuckets(impl_->plans_c2r_s2d, 2, n2, in2, cfg.s2D * impl_->sh2D,
			              on2, cfg.s2D * cfg.s2D, CUFFT_C2R, slice_buckets);
		}

		if (ok && impl_->need_r2c_s2d)
		{
			int n2[2] = {cfg.s2D, cfg.s2D};
			int in2[2] = {cfg.s2D, cfg.s2D};
			int on2[2] = {cfg.s2D, impl_->sh2D};
			createBuckets(impl_->plans_r2c_s2d, 2, n2, in2, cfg.s2D * cfg.s2D,
			              on2, cfg.s2D * impl_->sh2D, CUFFT_R2C, slice_buckets);
		}

		if (ok && !cfg.do_stack2d)
		{
			int n3[3] = {cfg.s3D, cfg.s3D, cfg.s3D};
			int in3[3] = {cfg.s3D, cfg.s3D, impl_->sh3D};
			int on3[3] = {cfg.s3D, cfg.s3D, cfg.s3D};
			createBuckets(impl_->plans_c2r_3d, 3, n3, in3, static_cast<int>(vol_fs_elems),
			              on3, static_cast<int>(vol_rs_elems), CUFFT_C2R, vol_buckets);
		}

		if (ok && max_work_size > 0)
		{
			tryDevAlloc(&impl_->d_cufft_work, max_work_size);
			if (ok)
			{
				impl_->d_cufft_work_bytes = max_work_size;
				auto attachWork = [&](const std::vector<PlanBucket>& buckets) {
					for (size_t i = 0; i < buckets.size() && ok; i++)
					{
						if (cufftSetWorkArea(buckets[i].plan, impl_->d_cufft_work) != CUFFT_SUCCESS)
						{
							ok = false;
						}
					}
				};
				attachWork(impl_->plans_r2c_s02d);
				attachWork(impl_->plans_c2r_s2d);
				attachWork(impl_->plans_r2c_s2d);
				attachWork(impl_->plans_c2r_3d);
			}
		}

		if (ok)
		{
			// Zero FFT scratch buffers once so any unused tail slots in bucketed batches stay finite
			cudaMemsetAsync(impl_->d_rs_s02d, 0, rs_s02d_bytes, impl_->stream_compute);
			cudaMemsetAsync(impl_->d_fs_s02d, 0, fs_s02d_bytes, impl_->stream_compute);
			if (!impl_->alias_fs_s2d && impl_->d_fs_s2d)
				cudaMemsetAsync(impl_->d_fs_s2d, 0, fs_s2d_bytes, impl_->stream_compute);
			if (impl_->d_vol_fs)
				cudaMemsetAsync(impl_->d_vol_fs, 0, static_cast<size_t>(B) * vol_fs_elems * sizeof(cufftComplex), impl_->stream_compute);

			if (cudaStreamSynchronize(impl_->stream_compute) == cudaSuccess)
			{
				impl_->batch_valid = true;
				impl_->batch_clamped_to_hint = clamped_to_hint;
				impl_->batch_vram_bytes = vram_used;
				impl_->batch_s02D = cfg.s02D;
				impl_->batch_s2D = cfg.s2D;
				impl_->batch_s3D = cfg.s3D;
				impl_->batch_out2D = cfg.out2D;
				impl_->batch_alias_fs_s2d = impl_->alias_fs_s2d;
				impl_->batch_do_stack2d = cfg.do_stack2d;
				impl_->batch_need_real_s2d = impl_->need_real_s2d;
				impl_->batch_need_r2c_s2d = impl_->need_r2c_s2d;
				impl_->batch_need_ctf_vol = cfg.need_ctf_vol;
				impl_->batch_need_mult_vol = cfg.need_mult_vol;
				impl_->batch_fast_opt = fast_opt;
				allocated = true;
				break;
			}
		}

		impl_->releaseBatchWorkspace();
		cudaGetLastError();

		if (B == 1) break;
		B /= 2;
		clamped_to_hint = false;
	}

	if (!allocated)
	{
		return failCleanup("failed to allocate GPU batch workspace / cuFFT plans");
	}

	return true;
}

void TomoSubtomoGpuRunner::submitBatchAsync(
	int slot,
	int batch_particles,
	int num_slices)
{
	if (batch_particles <= 0 || num_slices <= 0) return;

	const SubtomoGpuConfig& cfg = impl_->cfg;
	const int s_slot = slot & 1;
	const bool fast_opt = (cfg.opt_mode >= 1);

	// H2D slice descriptors on stream_compute so small input copy never stalls behind prior D2H
	const size_t slices_bytes = static_cast<size_t>(num_slices) * sizeof(SubtomoSliceParams);
	checkCuda(cudaMemcpyAsync(
		impl_->d_slices[s_slot], impl_->h_slices_pinned[s_slot], slices_bytes,
		cudaMemcpyHostToDevice, impl_->stream_compute), "H2D slices");

	// Kernel 1: Extract squares + optional precrop + center shift
	if (cfg.do_circle_precrop)
	{
		if (fast_opt && impl_->d_precrop_mask != nullptr)
		{
			k_extract_precrop_center_shift_lut<<<num_slices, 256, 0, impl_->stream_compute>>>(
				impl_->d_tomo_stack, impl_->d_slices[s_slot],
				impl_->d_precrop_mask, impl_->d_precrop_outside_idx, impl_->precrop_outside_cnt,
				impl_->d_rs_s02d, cfg.w0, cfg.h0, cfg.s02D, num_slices);
		}
		else
		{
			k_extract_precrop_center_shift<<<num_slices, 256, 0, impl_->stream_compute>>>(
				impl_->d_tomo_stack, impl_->d_slices[s_slot], impl_->d_rs_s02d,
				cfg.w0, cfg.h0, cfg.s02D, num_slices);
		}
	}
	else
	{
		const int n_pix0 = cfg.s02D * cfg.s02D;
		const int gy = std::min((n_pix0 + 255) / 256, 65535);
		const dim3 grid(num_slices, gy);
		k_extract_center_shift<<<grid, 256, 0, impl_->stream_compute>>>(
			impl_->d_tomo_stack, impl_->d_slices[s_slot], impl_->d_rs_s02d,
			cfg.w0, cfg.h0, cfg.s02D, num_slices);
	}
	checkCuda(cudaGetLastError(), "k_extract");

	// Batched 2D R2C FFT (s02D x s02D) using smallest bucket >= num_slices
	checkCufft(cufftExecR2C(
		pickPlan(impl_->plans_r2c_s02d, num_slices),
		impl_->d_rs_s02d, impl_->d_fs_s02d), "cufftExecR2C s02D");

	// Optional separable 1D FP64 phase table precomputation
	if (fast_opt && impl_->d_phase_x != nullptr && impl_->d_phase_y != nullptr)
	{
		k_precompute_phase_1d<<<num_slices, 256, 0, impl_->stream_compute>>>(
			impl_->d_slices[s_slot], impl_->d_phase_x, impl_->d_phase_y,
			cfg.s2D, impl_->sh2D, num_slices);
		checkCuda(cudaGetLastError(), "k_precompute_phase_1d");
	}

	// Kernel 2: Fourier crop + norm + shiftStack + CTF + dose + aberrations + whiten + decenter
	const int binning_is_one = (cfg.binning == 1.0) ? 1 : 0;
	const float r2c_scale = binning_is_one
		? (1.0f / static_cast<float>(cfg.s02D))
		: (1.0f / (static_cast<float>(cfg.s02D) * static_cast<float>(cfg.binning)));
	const int apply_decenter = impl_->need_real_s2d ? 1 : 0;

	{
		const int n_pix2 = cfg.s2D * impl_->sh2D;
		const dim3 grid(num_slices, (n_pix2 + 255) / 256);
		k_fourier_process<<<grid, 256, 0, impl_->stream_compute>>>(
			impl_->d_fs_s02d,
			impl_->d_fs_s2d,
			cfg.do_stack2d ? nullptr : impl_->d_weight_s2d,
			impl_->d_slices[s_slot],
			fast_opt ? impl_->d_phase_x : nullptr,
			fast_opt ? impl_->d_phase_y : nullptr,
			impl_->d_dose_weights,
			impl_->d_noise_weights,
			impl_->d_sym_aberr,
			impl_->d_antisym_aberr,
			cfg.s02D,
			impl_->sh02D,
			cfg.s2D,
			impl_->sh2D,
			cfg.binning,
			cfg.binned_pixel_size,
			r2c_scale,
			cfg.sign,
			binning_is_one,
			cfg.do_stack2d ? 1 : 0,
			cfg.do_ctf ? 1 : 0,
			apply_decenter,
			num_slices);
		checkCuda(cudaGetLastError(), "k_fourier_process");
	}

	if (impl_->need_real_s2d)
	{
		// Batched 2D C2R FFT (s2D x s2D) using smallest bucket >= num_slices
		checkCufft(cufftExecC2R(
			pickPlan(impl_->plans_c2r_s2d, num_slices),
			impl_->d_fs_s2d, impl_->d_rs_s2d), "cufftExecC2R s2D");

		// In stack2d mode, d_out_crop is shared with prior D2H on stream_xfer; wait before overwriting it
		if (cfg.do_stack2d && impl_->has_prev_d2h)
		{
			checkCuda(cudaStreamWaitEvent(
				impl_->stream_compute, impl_->ev_d2h_done[impl_->prev_d2h_slot], 0),
				"wait prev d2h before d_out_crop");
		}

		float* k3_dst = cfg.do_stack2d ? impl_->d_out_crop : impl_->d_rs_s02d;
		if (fast_opt && impl_->d_postcrop_grid_mask != nullptr)
		{
			k_post_c2r_crop_grid_lut<<<num_slices, 256, 0, impl_->stream_compute>>>(
				impl_->d_rs_s2d,
				impl_->d_postcrop_grid_mask,
				impl_->d_postcrop_outside_idx,
				impl_->postcrop_outside_cnt,
				k3_dst,
				cfg.s2D,
				cfg.boundary,
				cfg.out2D,
				cfg.do_stack2d ? 1 : 0,
				cfg.do_circle_crop ? 1 : 0,
				num_slices);
		}
		else
		{
			const double crop_boundary = cfg.do_narrow_circle_crop ? static_cast<double>(cfg.boundary) : 0.0;
			k_post_c2r_crop_grid<<<num_slices, 256, 0, impl_->stream_compute>>>(
				impl_->d_rs_s2d,
				k3_dst,
				cfg.s2D,
				cfg.boundary,
				cfg.out2D,
				cfg.do_stack2d ? 1 : 0,
				cfg.do_circle_crop ? 1 : 0,
				crop_boundary,
				cfg.do_gridding_precorrection ? 1 : 0,
				num_slices);
		}
		checkCuda(cudaGetLastError(), "k_post_c2r_crop_grid");
	}

	if (cfg.do_stack2d)
	{
		checkCuda(cudaEventRecord(impl_->ev_compute_done[s_slot], impl_->stream_compute), "record compute_done");
		checkCuda(cudaStreamWaitEvent(impl_->stream_xfer, impl_->ev_compute_done[s_slot], 0), "xfer wait compute_done");

		const size_t out_bytes =
			static_cast<size_t>(num_slices) * static_cast<size_t>(cfg.out2D)
			* static_cast<size_t>(cfg.out2D) * sizeof(float);
		checkCuda(cudaMemcpyAsync(
			impl_->h_stack2d[s_slot], impl_->d_out_crop, out_bytes,
			cudaMemcpyDeviceToHost, impl_->stream_xfer), "D2H stack2d");
		checkCuda(cudaEventRecord(impl_->ev_d2h_done[s_slot], impl_->stream_xfer), "record d2h_done");
	}
	else
	{
		const bool did_real_roundtrip = impl_->need_r2c_s2d;
		if (did_real_roundtrip)
		{
			checkCufft(cufftExecR2C(
				pickPlan(impl_->plans_r2c_s2d, num_slices),
				impl_->d_rs_s02d, impl_->d_fs_s2d), "cufftExecR2C s2D");
		}

		// Ensure prior batch's D2H of d_vol_rs/ctf/mult has finished before overwriting 3D volumes
		if (impl_->has_prev_d2h)
		{
			checkCuda(cudaStreamWaitEvent(
				impl_->stream_compute, impl_->ev_d2h_done[impl_->prev_d2h_slot], 0),
				"wait prev d2h before 3D volumes");
		}

		const size_t vol_fs_elems =
			static_cast<size_t>(impl_->sh3D) * static_cast<size_t>(cfg.s3D) * static_cast<size_t>(cfg.s3D);
		const size_t vol_rs_elems =
			static_cast<size_t>(cfg.s3D) * static_cast<size_t>(cfg.s3D) * static_cast<size_t>(cfg.s3D);

		checkCuda(cudaMemsetAsync(
			impl_->d_vol_fs, 0, static_cast<size_t>(batch_particles) * vol_fs_elems * sizeof(cufftComplex),
			impl_->stream_compute), "memset d_vol_fs");
		checkCuda(cudaMemsetAsync(
			impl_->d_vol_ctf, 0, static_cast<size_t>(batch_particles) * vol_fs_elems * sizeof(float),
			impl_->stream_compute), "memset d_vol_ctf");
		checkCuda(cudaMemsetAsync(
			impl_->d_vol_mult, 0, static_cast<size_t>(batch_particles) * vol_fs_elems * sizeof(float),
			impl_->stream_compute), "memset d_vol_mult");

		// Kernel 4: 3D trilinear scatter
		{
			const int n_pix2 = cfg.s2D * impl_->sh2D;
			const dim3 grid(num_slices, (n_pix2 + 255) / 256);
			const float data_fft_inv_scale = did_real_roundtrip ? (1.0f / static_cast<float>(cfg.s2D)) : 1.0f;
			k_backproject_slices_3d<<<grid, 256, 0, impl_->stream_compute>>>(
				impl_->d_fs_s2d,
				impl_->d_weight_s2d,
				impl_->d_slices[s_slot],
				impl_->d_x_ranges,
				impl_->d_vol_fs,
				impl_->d_vol_ctf,
				impl_->d_vol_mult,
				cfg.s2D,
				impl_->sh2D,
				cfg.s3D,
				impl_->sh3D,
				data_fft_inv_scale,
				num_slices);
			checkCuda(cudaGetLastError(), "k_backproject_slices_3d");
		}

		// Kernel 5: Centering::shiftInSitu + normfft + 3D C2R FFT::Both norm
		{
			const float normfft =
				static_cast<float>(cfg.s2D) / (static_cast<float>(cfg.s3D) * sqrtf(static_cast<float>(cfg.binning)));
			const float eff_normfft = (fabs(static_cast<double>(normfft) - 1.0) > 0.0001) ? normfft : 1.0f;
			const float fft3d_inv = static_cast<float>(1.0 / sqrt(static_cast<double>(vol_rs_elems)));
			const float scale_total = eff_normfft * fft3d_inv;

			const size_t total_elems = static_cast<size_t>(batch_particles) * vol_fs_elems;
			const int blocks = static_cast<int>((total_elems + 255ULL) / 256ULL);
			k_shift_and_scale_3d<<<blocks, 256, 0, impl_->stream_compute>>>(
				impl_->d_vol_fs, cfg.s3D, impl_->sh3D, scale_total, batch_particles);
			checkCuda(cudaGetLastError(), "k_shift_and_scale_3d");
		}

		// Batched 3D C2R FFT using smallest bucket >= batch_particles
		checkCufft(cufftExecC2R(
			pickPlan(impl_->plans_c2r_3d, batch_particles),
			impl_->d_vol_fs, impl_->d_vol_rs), "cufftExecC2R 3D");

		checkCuda(cudaEventRecord(impl_->ev_compute_done[s_slot], impl_->stream_compute), "record compute_done 3D");
		checkCuda(cudaStreamWaitEvent(impl_->stream_xfer, impl_->ev_compute_done[s_slot], 0), "xfer wait compute_done 3D");

		// D2H results into pinned staging buffers on stream_xfer
		checkCuda(cudaMemcpyAsync(
			impl_->h_vol_data[s_slot], impl_->d_vol_rs,
			static_cast<size_t>(batch_particles) * vol_rs_elems * sizeof(float),
			cudaMemcpyDeviceToHost, impl_->stream_xfer), "D2H vol_rs");

		if (cfg.need_ctf_vol && impl_->h_vol_ctf[s_slot])
		{
			checkCuda(cudaMemcpyAsync(
				impl_->h_vol_ctf[s_slot], impl_->d_vol_ctf,
				static_cast<size_t>(batch_particles) * vol_fs_elems * sizeof(float),
				cudaMemcpyDeviceToHost, impl_->stream_xfer), "D2H vol_ctf");
		}

		if (cfg.need_mult_vol && impl_->h_vol_mult[s_slot])
		{
			checkCuda(cudaMemcpyAsync(
				impl_->h_vol_mult[s_slot], impl_->d_vol_mult,
				static_cast<size_t>(batch_particles) * vol_fs_elems * sizeof(float),
				cudaMemcpyDeviceToHost, impl_->stream_xfer), "D2H vol_mult");
		}

		checkCuda(cudaEventRecord(impl_->ev_d2h_done[s_slot], impl_->stream_xfer), "record d2h_done 3D");
	}

	impl_->has_prev_d2h = true;
	impl_->prev_d2h_slot = s_slot;
}

void TomoSubtomoGpuRunner::waitBatch(int slot)
{
	const int s_slot = slot & 1;
	if (impl_ && impl_->ev_d2h_done[s_slot])
	{
		checkCuda(cudaEventSynchronize(impl_->ev_d2h_done[s_slot]), "cudaEventSynchronize d2h");
	}
}

void TomoSubtomoGpuRunner::runBatch(
	int slot,
	int batch_particles,
	const SubtomoSliceParams* h_slices,
	int num_slices)
{
	if (batch_particles <= 0 || num_slices <= 0) return;

	const int s_slot = slot & 1;
	const size_t slices_bytes = static_cast<size_t>(num_slices) * sizeof(SubtomoSliceParams);
	std::memcpy(impl_->h_slices_pinned[s_slot], h_slices, slices_bytes);
	submitBatchAsync(s_slot, batch_particles, num_slices);
	waitBatch(s_slot);
}

} // namespace relion_tomo

#endif // _CUDA_ENABLED
