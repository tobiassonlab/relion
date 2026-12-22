#ifndef CUDA_BP_KERNELS_CUH_
#define CUDA_BP_KERNELS_CUH_

#include <cuda_runtime.h>
#include <vector>
#include <iostream>
#include <fstream>
#include "src/acc/acc_projector.h"
#include "src/acc/acc_backprojector.h"
#include "src/acc/cuda/cuda_settings.h"
#include "src/acc/cuda/cuda_kernels/cuda_device_utils.cuh"
#include "src/acc/cuda/bp_compact.h"
#ifndef ACC_DOUBLE_PRECISION
#include "src/acc/cuda/e3_bp8_inner.cuh"
#endif


/*
 *   	BP KERNELS
 */

#ifndef BP_COMPACT_MAX
#define BP_COMPACT_MAX 256
#endif

template < bool CTF_PREMULTIPLIED >
__global__ void cuda_kernel_backproject2D(
		XFLOAT *g_img_real,
		XFLOAT *g_img_imag,
		XFLOAT *g_trans_x,
		XFLOAT *g_trans_y,
		XFLOAT* g_weights,
		XFLOAT* g_Minvsigma2s,
		XFLOAT* g_ctfs,
		unsigned long translation_num,
		XFLOAT significant_weight,
		XFLOAT weight_norm,
		XFLOAT *g_eulers,
		XFLOAT *g_model_real,
		XFLOAT *g_model_imag,
		XFLOAT *g_model_weight,
		int max_r,
		int max_r2,
		XFLOAT padding_factor,
		unsigned img_x,
		unsigned img_y,
		unsigned img_xy,
		unsigned mdl_x,
		int mdl_inity)
{
	const unsigned tid = threadIdx.x;
	const unsigned img = blockIdx.x;

	const int img_y_half = (int)(img_y / 2);
	const int max_r2_out = max_r2 * padding_factor * padding_factor;
	const XFLOAT inv_weight_norm = (XFLOAT)1.0 / weight_norm;

	__shared__ XFLOAT s_eulers[4];
	__shared__ XFLOAT s_sig_w[BP_COMPACT_MAX];
	__shared__ XFLOAT s_sig_tx[BP_COMPACT_MAX];
	__shared__ XFLOAT s_sig_ty[BP_COMPACT_MAX];
	__shared__ int s_num_sig;
	__shared__ XFLOAT s_sum_w;

	if (tid == 0)
	{
		s_eulers[0] = g_eulers[img*9+0] * padding_factor;
		s_num_sig = 0;
		s_sum_w = (XFLOAT)0.0;
	}
	else if (tid == 1)
		s_eulers[1] = g_eulers[img*9+1] * padding_factor;
	else if (tid == 2)
		s_eulers[2] = g_eulers[img*9+3] * padding_factor;
	else if (tid == 3)
		s_eulers[3] = g_eulers[img*9+4] * padding_factor;

	__syncthreads();

	// Cooperative compaction of significant translations across all threads
	XFLOAT local_sum_w = (XFLOAT)0.0;
	for (unsigned long itrans = tid; itrans < translation_num; itrans += BP_2D_BLOCK_SIZE)
	{
		XFLOAT w = __ldg(&g_weights[img * translation_num + itrans]);
		if (w >= significant_weight)
		{
			XFLOAT wn = w * inv_weight_norm;
			local_sum_w += wn;
			int slot = atomicAdd(&s_num_sig, 1);
			if (slot < BP_COMPACT_MAX)
			{
				s_sig_w[slot]  = wn;
				s_sig_tx[slot] = __ldg(&g_trans_x[itrans]);
				s_sig_ty[slot] = __ldg(&g_trans_y[itrans]);
			}
		}
	}
	#pragma unroll
	for (int offset = 16; offset > 0; offset >>= 1)
		local_sum_w += __shfl_down_sync(0xffffffff, local_sum_w, offset);
	if ((tid & 31) == 0 && local_sum_w != (XFLOAT)0.0)
		cuda_atomic_add(&s_sum_w, local_sum_w);

	__syncthreads();

	const int num_sig = s_num_sig;
	if (num_sig == 0)
		return;
	const XFLOAT sum_w = s_sum_w;

	const unsigned pixel_pass_num = (unsigned)ceilfracf(img_xy, BP_2D_BLOCK_SIZE);
	unsigned p_idx = (pixel_pass_num > 0) ? (img % pixel_pass_num) : 0;

	for (unsigned pass = 0; pass < pixel_pass_num; pass++)
	{
		const unsigned pixel = (p_idx * BP_2D_BLOCK_SIZE) + tid;
		p_idx = (p_idx + 1 == pixel_pass_num) ? 0 : (p_idx + 1);

		if (pixel >= img_xy)
			continue;

		int y = (int)(pixel / img_x);
		int x = (int)(pixel - (unsigned)y * img_x);
		if (y > img_y_half)
			y -= (int)img_y;

		// Compute output coordinates and reject outside-circle pixels BEFORE loads and translatePixel
		XFLOAT xp = s_eulers[0] * x + s_eulers[1] * y;
		XFLOAT yp = s_eulers[2] * x + s_eulers[3] * y;
		if ((xp * xp + yp * yp) > max_r2_out)
			continue;

		const XFLOAT minvsigma2 = __ldg(&g_Minvsigma2s[pixel]);
		const XFLOAT ctf        = __ldg(&g_ctfs[pixel]);
		const XFLOAT scale_w    = CTF_PREMULTIPLIED ? minvsigma2 : (ctf * minvsigma2);
		const XFLOAT Fweight    = sum_w * scale_w * ctf;
		if (Fweight <= (XFLOAT)0.0)
			continue;

		const XFLOAT img_real = __ldg(&g_img_real[pixel]);
		const XFLOAT img_imag = __ldg(&g_img_imag[pixel]);
		XFLOAT real = (XFLOAT)0.0;
		XFLOAT imag = (XFLOAT)0.0;
		XFLOAT temp_real, temp_imag;

		if (num_sig <= BP_COMPACT_MAX)
		{
			for (int k = 0; k < num_sig; k++)
			{
				translatePixel(x, y, s_sig_tx[k], s_sig_ty[k], img_real, img_imag, temp_real, temp_imag);
				const XFLOAT wn = s_sig_w[k];
				real += temp_real * wn;
				imag += temp_imag * wn;
			}
		}
		else
		{
			for (unsigned long itrans = 0; itrans < translation_num; itrans++)
			{
				XFLOAT w = __ldg(&g_weights[img * translation_num + itrans]);
				if (w >= significant_weight)
				{
					translatePixel(x, y, __ldg(&g_trans_x[itrans]), __ldg(&g_trans_y[itrans]), img_real, img_imag, temp_real, temp_imag);
					const XFLOAT wn = w * inv_weight_norm;
					real += temp_real * wn;
					imag += temp_imag * wn;
				}
			}
		}
		real *= scale_w;
		imag *= scale_w;

		// Only asymmetric half is stored
		if (xp < (XFLOAT)0.0)
		{
			xp = -xp;
			yp = -yp;
			imag = -imag;
		}

		int x0 = (int)floor(xp);
		XFLOAT fx = xp - x0;
		int x1 = x0 + 1;

		int y0 = (int)floor(yp);
		XFLOAT fy = yp - y0;
		y0 -= mdl_inity;
		int y1 = y0 + 1;

		XFLOAT mfx = (XFLOAT)1.0 - fx;
		XFLOAT mfy = (XFLOAT)1.0 - fy;

		XFLOAT dd00 = mfy * mfx;
		XFLOAT dd01 = mfy *  fx;
		XFLOAT dd10 =  fy * mfx;
		XFLOAT dd11 =  fy *  fx;

		const size_t row0 = (size_t)y0 * mdl_x;
		const size_t row1 = (size_t)y1 * mdl_x;

		if (dd00 > (XFLOAT)0.0)
		{
			cuda_atomic_add(&g_model_real  [row0 + x0], dd00 * real);
			cuda_atomic_add(&g_model_imag  [row0 + x0], dd00 * imag);
			cuda_atomic_add(&g_model_weight[row0 + x0], dd00 * Fweight);
		}
		if (dd01 > (XFLOAT)0.0)
		{
			cuda_atomic_add(&g_model_real  [row0 + x1], dd01 * real);
			cuda_atomic_add(&g_model_imag  [row0 + x1], dd01 * imag);
			cuda_atomic_add(&g_model_weight[row0 + x1], dd01 * Fweight);
		}
		if (dd10 > (XFLOAT)0.0)
		{
			cuda_atomic_add(&g_model_real  [row1 + x0], dd10 * real);
			cuda_atomic_add(&g_model_imag  [row1 + x0], dd10 * imag);
			cuda_atomic_add(&g_model_weight[row1 + x0], dd10 * Fweight);
		}
		if (dd11 > (XFLOAT)0.0)
		{
			cuda_atomic_add(&g_model_real  [row1 + x1], dd11 * real);
			cuda_atomic_add(&g_model_imag  [row1 + x1], dd11 * imag);
			cuda_atomic_add(&g_model_weight[row1 + x1], dd11 * Fweight);
		}
	}
}

template < bool DATA3D, bool CTF_PREMULTIPLIED >
__global__ void cuda_kernel_backproject3D(
		XFLOAT *g_img_real,
		XFLOAT *g_img_imag,
		XFLOAT *g_trans_x,
		XFLOAT *g_trans_y,
		XFLOAT *g_trans_z,
		XFLOAT* g_weights,
		XFLOAT* g_Minvsigma2s,
		XFLOAT* g_ctfs,
		unsigned long translation_num,
		XFLOAT significant_weight,
		XFLOAT weight_norm,
		XFLOAT *g_eulers,
		XFLOAT *g_model_real,
		XFLOAT *g_model_imag,
		XFLOAT *g_model_weight,
		int max_r,
		int max_r2,
		XFLOAT padding_factor,
		unsigned img_x,
		unsigned img_y,
		unsigned img_z,
		unsigned img_xyz,
		unsigned mdl_x,
		unsigned mdl_y,
		int mdl_inity,
		int mdl_initz,
		const unsigned * __restrict__ g_active_idx = nullptr,
		unsigned active_num = 0u,
		const bpcompact::BpCompactPlane * __restrict__ d_planes = nullptr)
{
	const unsigned tid = threadIdx.x;
	const unsigned img = blockIdx.x;
	constexpr unsigned BLOCK_SZ = DATA3D ? BP_DATA3D_BLOCK_SIZE : BP_REF3D_BLOCK_SIZE;

	const int img_y_half = (int)(img_y / 2);
	const int img_z_half = (int)(img_z / 2);
	const int max_r2_vol = max_r2 * padding_factor * padding_factor;
	const XFLOAT inv_weight_norm = (XFLOAT)1.0 / weight_norm;

	__shared__ XFLOAT s_eulers[9];
	__shared__ XFLOAT s_sig_w[BP_COMPACT_MAX];
	__shared__ XFLOAT s_sig_tx[BP_COMPACT_MAX];
	__shared__ XFLOAT s_sig_ty[BP_COMPACT_MAX];
	__shared__ XFLOAT s_sig_tz[DATA3D ? BP_COMPACT_MAX : 1];
	__shared__ int s_num_sig;
	__shared__ XFLOAT s_sum_w;

	if (tid < 9)
		s_eulers[tid] = g_eulers[img*9+tid] * padding_factor;
	if (tid == 0)
	{
		s_num_sig = 0;
		s_sum_w = (XFLOAT)0.0;
	}
	__syncthreads();

	// Cooperative compaction of significant translations across all threads
	XFLOAT local_sum_w = (XFLOAT)0.0;
	for (unsigned long itrans = tid; itrans < translation_num; itrans += BLOCK_SZ)
	{
		XFLOAT w = __ldg(&g_weights[img * translation_num + itrans]);
		if (w >= significant_weight)
		{
			XFLOAT wn = w * inv_weight_norm;
			local_sum_w += wn;
			int slot = atomicAdd(&s_num_sig, 1);
			if (slot < BP_COMPACT_MAX)
			{
				s_sig_w[slot]  = wn;
				s_sig_tx[slot] = __ldg(&g_trans_x[itrans]);
				s_sig_ty[slot] = __ldg(&g_trans_y[itrans]);
				if (DATA3D)
					s_sig_tz[slot] = __ldg(&g_trans_z[itrans]);
			}
		}
	}
	#pragma unroll
	for (int offset = 16; offset > 0; offset >>= 1)
		local_sum_w += __shfl_down_sync(0xffffffff, local_sum_w, offset);
	if ((tid & 31) == 0 && local_sum_w != (XFLOAT)0.0)
		cuda_atomic_add(&s_sum_w, local_sum_w);

	__syncthreads();

	const int num_sig = s_num_sig;
	if (num_sig == 0)
		return;
	const XFLOAT sum_w = s_sum_w;

	const unsigned img_xy = img_x * img_y;
	const size_t mdl_xy = (size_t)mdl_x * (size_t)mdl_y;
	const unsigned n_pix = (DATA3D && g_active_idx != nullptr) ? active_num : img_xyz;
	const unsigned pixel_pass_num = (unsigned)ceilfracf(n_pix, BLOCK_SZ);
	unsigned p_idx = (pixel_pass_num > 0) ? (img % pixel_pass_num) : 0;

	for (unsigned pass = 0; pass < pixel_pass_num; pass++)
	{
		const unsigned slot = (p_idx * BLOCK_SZ) + tid;
		p_idx = (p_idx + 1 == pixel_pass_num) ? 0 : (p_idx + 1);

		if (slot >= n_pix)
			continue;
		const unsigned pixel = (DATA3D && g_active_idx != nullptr) ? __ldg(&g_active_idx[slot]) : slot;

		int x, y, z = 0;
		if (DATA3D)
		{
			z = (int)(pixel / img_xy);
			unsigned xy = pixel - (unsigned)z * img_xy;
			y = (int)(xy / img_x);
			x = (int)(xy - (unsigned)y * img_x);

			if (z > img_z_half)
			{
				z -= (int)img_z;
				if (x == 0)
					continue;
			}
		}
		else
		{
			y = (int)(pixel / img_x);
			x = (int)(pixel - (unsigned)y * img_x);
		}
		if (y > img_y_half)
			y -= (int)img_y;

		// Compute output 3D coordinates and reject outside-sphere pixels BEFORE loads and translatePixel
		XFLOAT xp, yp, zp;
		if (DATA3D)
		{
			xp = s_eulers[0] * x + s_eulers[1] * y + s_eulers[2] * z;
			yp = s_eulers[3] * x + s_eulers[4] * y + s_eulers[5] * z;
			zp = s_eulers[6] * x + s_eulers[7] * y + s_eulers[8] * z;
		}
		else
		{
			xp = s_eulers[0] * x + s_eulers[1] * y;
			yp = s_eulers[3] * x + s_eulers[4] * y;
			zp = s_eulers[6] * x + s_eulers[7] * y;
		}
		if ((xp * xp + yp * yp + zp * zp) > max_r2_vol)
			continue;

		const XFLOAT minvsigma2 = __ldg(&g_Minvsigma2s[pixel]);
		const XFLOAT ctf        = __ldg(&g_ctfs[pixel]);
		const XFLOAT scale_w    = CTF_PREMULTIPLIED ? minvsigma2 : (ctf * minvsigma2);
		const XFLOAT Fweight    = sum_w * scale_w * ctf;
		if (Fweight <= (XFLOAT)0.0)
			continue;

		const XFLOAT img_real = __ldg(&g_img_real[pixel]);
		const XFLOAT img_imag = __ldg(&g_img_imag[pixel]);
		XFLOAT real = (XFLOAT)0.0;
		XFLOAT imag = (XFLOAT)0.0;
		XFLOAT temp_real, temp_imag;

		if (num_sig <= BP_COMPACT_MAX)
		{
			for (int k = 0; k < num_sig; k++)
			{
				if (DATA3D)
					translatePixel(x, y, z, s_sig_tx[k], s_sig_ty[k], s_sig_tz[k], img_real, img_imag, temp_real, temp_imag);
				else
					translatePixel(x, y, s_sig_tx[k], s_sig_ty[k], img_real, img_imag, temp_real, temp_imag);
				const XFLOAT wn = s_sig_w[k];
				real += temp_real * wn;
				imag += temp_imag * wn;
			}
		}
		else
		{
			for (unsigned long itrans = 0; itrans < translation_num; itrans++)
			{
				XFLOAT w = __ldg(&g_weights[img * translation_num + itrans]);
				if (w >= significant_weight)
				{
					if (DATA3D)
						translatePixel(x, y, z, __ldg(&g_trans_x[itrans]), __ldg(&g_trans_y[itrans]), __ldg(&g_trans_z[itrans]), img_real, img_imag, temp_real, temp_imag);
					else
						translatePixel(x, y, __ldg(&g_trans_x[itrans]), __ldg(&g_trans_y[itrans]), img_real, img_imag, temp_real, temp_imag);
					const XFLOAT wn = w * inv_weight_norm;
					real += temp_real * wn;
					imag += temp_imag * wn;
				}
			}
		}
		real *= scale_w;
		imag *= scale_w;

		// Only asymmetric half is stored
		if (xp < (XFLOAT)0.0)
		{
			xp = -xp;
			yp = -yp;
			zp = -zp;
			imag = -imag;
		}

		int x0 = (int)floor(xp);
		XFLOAT fx = xp - x0;
		int x1 = x0 + 1;

		int y0 = (int)floor(yp);
		XFLOAT fy = yp - y0;
		y0 -= mdl_inity;
		int y1 = y0 + 1;

		int z0 = (int)floor(zp);
		XFLOAT fz = zp - z0;
		z0 -= mdl_initz;

		XFLOAT mfx = (XFLOAT)1.0 - fx;
		XFLOAT mfy = (XFLOAT)1.0 - fy;
		XFLOAT mfz = (XFLOAT)1.0 - fz;

		XFLOAT mfz_mfy = mfz * mfy;
		XFLOAT mfz_fy  = mfz * fy;
		XFLOAT fz_mfy  = fz  * mfy;
		XFLOAT fz_fy   = fz  * fy;

		const XFLOAT dd[8] = {
			mfz_mfy * mfx, mfz_mfy * fx,
			mfz_fy  * mfx, mfz_fy  * fx,
			fz_mfy  * mfx, fz_mfy  * fx,
			fz_fy   * mfx, fz_fy   * fx
		};

		size_t idx[8];
		if (d_planes != nullptr)
		{
			bpcompact::bpCompactCellIndices(x0, y0, z0, d_planes, idx);
		}
		else
		{
			const size_t idx_z0 = (size_t)z0 * mdl_xy;
			const size_t idx_z1 = idx_z0 + mdl_xy;
			const size_t idx_y0 = (size_t)y0 * mdl_x;
			const size_t idx_y1 = (size_t)y1 * mdl_x;
			idx[0] = idx_z0 + idx_y0 + (size_t)x0;
			idx[1] = idx_z0 + idx_y0 + (size_t)x1;
			idx[2] = idx_z0 + idx_y1 + (size_t)x0;
			idx[3] = idx_z0 + idx_y1 + (size_t)x1;
			idx[4] = idx_z1 + idx_y0 + (size_t)x0;
			idx[5] = idx_z1 + idx_y0 + (size_t)x1;
			idx[6] = idx_z1 + idx_y1 + (size_t)x0;
			idx[7] = idx_z1 + idx_y1 + (size_t)x1;
		}

#pragma unroll
		for (int k = 0; k < 8; k++)
		{
			if (dd[k] > (XFLOAT)0.0)
			{
				cuda_atomic_add(&g_model_real  [idx[k]], dd[k] * real);
				cuda_atomic_add(&g_model_imag  [idx[k]], dd[k] * imag);
				cuda_atomic_add(&g_model_weight[idx[k]], dd[k] * Fweight);
			}
		}
	}
}


template < bool DATA3D, bool CTF_PREMULTIPLIED >
__global__ void cuda_kernel_backproject3D_SGD(
		AccProjectorKernel projector,
		XFLOAT *g_img_real,
		XFLOAT *g_img_imag,
		XFLOAT *g_trans_x,
		XFLOAT *g_trans_y,
		XFLOAT *g_trans_z,
		XFLOAT* g_weights,
		XFLOAT* g_Minvsigma2s,
		XFLOAT* g_ctfs,
		unsigned long translation_num,
		XFLOAT significant_weight,
		XFLOAT weight_norm,
		XFLOAT *g_eulers,
		XFLOAT *g_model_real,
		XFLOAT *g_model_imag,
		XFLOAT *g_model_weight,
		int max_r,
		int max_r2,
		XFLOAT padding_factor,
		unsigned img_x,
		unsigned img_y,
		unsigned img_z,
		unsigned img_xyz,
		unsigned mdl_x,
		unsigned mdl_y,
		int mdl_inity,
		int mdl_initz,
		const unsigned * __restrict__ g_active_idx = nullptr,
		unsigned active_num = 0u,
		const bpcompact::BpCompactPlane * __restrict__ d_planes = nullptr)
{
	const unsigned tid = threadIdx.x;
	const unsigned img = blockIdx.x;
	constexpr unsigned BLOCK_SZ = DATA3D ? BP_DATA3D_BLOCK_SIZE : BP_REF3D_BLOCK_SIZE;

	const int img_y_half = (int)(img_y / 2);
	const int img_z_half = (int)(img_z / 2);
	const int max_r2_vol = max_r2 * padding_factor * padding_factor;
	const XFLOAT inv_weight_norm = (XFLOAT)1.0 / weight_norm;

	__shared__ XFLOAT s_eulers[9];
	__shared__ XFLOAT s_sig_w[BP_COMPACT_MAX];
	__shared__ XFLOAT s_sig_tx[BP_COMPACT_MAX];
	__shared__ XFLOAT s_sig_ty[BP_COMPACT_MAX];
	__shared__ XFLOAT s_sig_tz[DATA3D ? BP_COMPACT_MAX : 1];
	__shared__ int s_num_sig;
	__shared__ XFLOAT s_sum_w;

	if (tid < 9)
		s_eulers[tid] = g_eulers[img*9+tid] * padding_factor;
	if (tid == 0)
	{
		s_num_sig = 0;
		s_sum_w = (XFLOAT)0.0;
	}
	__syncthreads();

	XFLOAT local_sum_w = (XFLOAT)0.0;
	for (unsigned long itrans = tid; itrans < translation_num; itrans += BLOCK_SZ)
	{
		XFLOAT w = __ldg(&g_weights[img * translation_num + itrans]);
		if (w >= significant_weight)
		{
			XFLOAT wn = w * inv_weight_norm;
			local_sum_w += wn;
			int slot = atomicAdd(&s_num_sig, 1);
			if (slot < BP_COMPACT_MAX)
			{
				s_sig_w[slot]  = wn;
				s_sig_tx[slot] = __ldg(&g_trans_x[itrans]);
				s_sig_ty[slot] = __ldg(&g_trans_y[itrans]);
				if (DATA3D)
					s_sig_tz[slot] = __ldg(&g_trans_z[itrans]);
			}
		}
	}
	#pragma unroll
	for (int offset = 16; offset > 0; offset >>= 1)
		local_sum_w += __shfl_down_sync(0xffffffff, local_sum_w, offset);
	if ((tid & 31) == 0 && local_sum_w != (XFLOAT)0.0)
		cuda_atomic_add(&s_sum_w, local_sum_w);

	__syncthreads();

	const int num_sig = s_num_sig;
	if (num_sig == 0)
		return;
	const XFLOAT sum_w = s_sum_w;

	const unsigned img_xy = img_x * img_y;
	const size_t mdl_xy = (size_t)mdl_x * (size_t)mdl_y;
	const unsigned n_pix = (DATA3D && g_active_idx != nullptr) ? active_num : img_xyz;
	const unsigned pixel_pass_num = (unsigned)ceilfracf(n_pix, BLOCK_SZ);
	unsigned p_idx = (pixel_pass_num > 0) ? (img % pixel_pass_num) : 0;
	const bool same_pad = (projector.padding_factor == padding_factor);
	const XFLOAT pad_ratio = same_pad ? (XFLOAT)1.0 : (projector.padding_factor / padding_factor);

	for (unsigned pass = 0; pass < pixel_pass_num; pass++)
	{
		const unsigned slot = (p_idx * BLOCK_SZ) + tid;
		p_idx = (p_idx + 1 == pixel_pass_num) ? 0 : (p_idx + 1);

		if (slot >= n_pix)
			continue;
		const unsigned pixel = (DATA3D && g_active_idx != nullptr) ? __ldg(&g_active_idx[slot]) : slot;

		int x, y, z = 0;
		if (DATA3D)
		{
			z = (int)(pixel / img_xy);
			unsigned xy = pixel - (unsigned)z * img_xy;
			y = (int)(xy / img_x);
			x = (int)(xy - (unsigned)y * img_x);

			if (z > img_z_half)
			{
				z -= (int)img_z;
				if (x == 0)
					continue;
			}
		}
		else
		{
			y = (int)(pixel / img_x);
			x = (int)(pixel - (unsigned)y * img_x);
		}
		if (y > img_y_half)
			y -= (int)img_y;

		// Compute output coordinates first (premultiplied by BP padding_factor) and reject outside sphere
		XFLOAT xp, yp, zp;
		if (DATA3D)
		{
			xp = s_eulers[0] * x + s_eulers[1] * y + s_eulers[2] * z;
			yp = s_eulers[3] * x + s_eulers[4] * y + s_eulers[5] * z;
			zp = s_eulers[6] * x + s_eulers[7] * y + s_eulers[8] * z;
		}
		else
		{
			xp = s_eulers[0] * x + s_eulers[1] * y;
			yp = s_eulers[3] * x + s_eulers[4] * y;
			zp = s_eulers[6] * x + s_eulers[7] * y;
		}
		if ((xp * xp + yp * yp + zp * zp) > max_r2_vol)
			continue;

		const XFLOAT minvsigma2 = __ldg(&g_Minvsigma2s[pixel]);
		const XFLOAT ctf        = __ldg(&g_ctfs[pixel]);
		const XFLOAT scale_w    = CTF_PREMULTIPLIED ? minvsigma2 : (ctf * minvsigma2);
		const XFLOAT Fweight    = sum_w * scale_w * ctf;
		if (Fweight <= (XFLOAT)0.0)
			continue;

		// Sample reference directly at premultiplied coordinates (never double-multiply padding_factor)
		XFLOAT ref_real = (XFLOAT)0.0;
		XFLOAT ref_imag = (XFLOAT)0.0;
		if (same_pad)
			projector.sample3D(xp, yp, zp, ref_real, ref_imag);
		else
			projector.sample3D(xp * pad_ratio, yp * pad_ratio, zp * pad_ratio, ref_real, ref_imag);
		ref_real *= ctf;
		ref_imag *= ctf;

		const XFLOAT img_real = __ldg(&g_img_real[pixel]);
		const XFLOAT img_imag = __ldg(&g_img_imag[pixel]);
		XFLOAT real = (XFLOAT)0.0;
		XFLOAT imag = (XFLOAT)0.0;
		XFLOAT temp_real, temp_imag;

		if (num_sig <= BP_COMPACT_MAX)
		{
			for (int k = 0; k < num_sig; k++)
			{
				if (DATA3D)
					translatePixel(x, y, z, s_sig_tx[k], s_sig_ty[k], s_sig_tz[k], img_real, img_imag, temp_real, temp_imag);
				else
					translatePixel(x, y, s_sig_tx[k], s_sig_ty[k], img_real, img_imag, temp_real, temp_imag);
				const XFLOAT wn = s_sig_w[k];
				real += (temp_real - ref_real) * wn;
				imag += (temp_imag - ref_imag) * wn;
			}
		}
		else
		{
			for (unsigned long itrans = 0; itrans < translation_num; itrans++)
			{
				XFLOAT w = __ldg(&g_weights[img * translation_num + itrans]);
				if (w >= significant_weight)
				{
					if (DATA3D)
						translatePixel(x, y, z, __ldg(&g_trans_x[itrans]), __ldg(&g_trans_y[itrans]), __ldg(&g_trans_z[itrans]), img_real, img_imag, temp_real, temp_imag);
					else
						translatePixel(x, y, __ldg(&g_trans_x[itrans]), __ldg(&g_trans_y[itrans]), img_real, img_imag, temp_real, temp_imag);
					const XFLOAT wn = w * inv_weight_norm;
					real += (temp_real - ref_real) * wn;
					imag += (temp_imag - ref_imag) * wn;
				}
			}
		}
		real *= scale_w;
		imag *= scale_w;

		if (xp < (XFLOAT)0.0)
		{
			xp = -xp;
			yp = -yp;
			zp = -zp;
			imag = -imag;
		}

		int x0 = (int)floor(xp);
		XFLOAT fx = xp - x0;
		int x1 = x0 + 1;

		int y0 = (int)floor(yp);
		XFLOAT fy = yp - y0;
		y0 -= mdl_inity;
		int y1 = y0 + 1;

		int z0 = (int)floor(zp);
		XFLOAT fz = zp - z0;
		z0 -= mdl_initz;

		XFLOAT mfx = (XFLOAT)1.0 - fx;
		XFLOAT mfy = (XFLOAT)1.0 - fy;
		XFLOAT mfz = (XFLOAT)1.0 - fz;

		XFLOAT mfz_mfy = mfz * mfy;
		XFLOAT mfz_fy  = mfz * fy;
		XFLOAT fz_mfy  = fz  * mfy;
		XFLOAT fz_fy   = fz  * fy;

		const XFLOAT dd[8] = {
			mfz_mfy * mfx, mfz_mfy * fx,
			mfz_fy  * mfx, mfz_fy  * fx,
			fz_mfy  * mfx, fz_mfy  * fx,
			fz_fy   * mfx, fz_fy   * fx
		};

		size_t idx[8];
		if (d_planes != nullptr)
		{
			bpcompact::bpCompactCellIndices(x0, y0, z0, d_planes, idx);
		}
		else
		{
			const size_t idx_z0 = (size_t)z0 * mdl_xy;
			const size_t idx_z1 = idx_z0 + mdl_xy;
			const size_t idx_y0 = (size_t)y0 * mdl_x;
			const size_t idx_y1 = (size_t)y1 * mdl_x;
			idx[0] = idx_z0 + idx_y0 + (size_t)x0;
			idx[1] = idx_z0 + idx_y0 + (size_t)x1;
			idx[2] = idx_z0 + idx_y1 + (size_t)x0;
			idx[3] = idx_z0 + idx_y1 + (size_t)x1;
			idx[4] = idx_z1 + idx_y0 + (size_t)x0;
			idx[5] = idx_z1 + idx_y0 + (size_t)x1;
			idx[6] = idx_z1 + idx_y1 + (size_t)x0;
			idx[7] = idx_z1 + idx_y1 + (size_t)x1;
		}

#pragma unroll
		for (int k = 0; k < 8; k++)
		{
			if (dd[k] > (XFLOAT)0.0)
			{
				cuda_atomic_add(&g_model_real  [idx[k]], dd[k] * real);
				cuda_atomic_add(&g_model_imag  [idx[k]], dd[k] * imag);
				cuda_atomic_add(&g_model_weight[idx[k]], dd[k] * Fweight);
			}
		}
	}
}


template < bool CTF_PREMULTIPLIED >
__global__ void cuda_kernel_backproject2D_SGD(
		AccProjectorKernel projector,
		XFLOAT *g_img_real,
		XFLOAT *g_img_imag,
		XFLOAT *g_trans_x,
		XFLOAT *g_trans_y,
		XFLOAT* g_weights,
		XFLOAT* g_Minvsigma2s,
		XFLOAT* g_ctfs,
		unsigned long translation_num,
		XFLOAT significant_weight,
		XFLOAT weight_norm,
		XFLOAT *g_eulers,
		XFLOAT *g_model_real,
		XFLOAT *g_model_imag,
		XFLOAT *g_model_weight,
		int max_r,
		int max_r2,
		XFLOAT padding_factor,
		unsigned img_x,
		unsigned img_y,
		unsigned img_xy,
		unsigned mdl_x,
		int mdl_inity)
{
	const unsigned tid = threadIdx.x;
	const unsigned img = blockIdx.x;

	const int img_y_half = (int)(img_y / 2);
	const int max_r2_out = max_r2 * padding_factor * padding_factor;
	const XFLOAT inv_weight_norm = (XFLOAT)1.0 / weight_norm;

	__shared__ XFLOAT s_eulers[4];
	__shared__ XFLOAT s_sig_w[BP_COMPACT_MAX];
	__shared__ XFLOAT s_sig_tx[BP_COMPACT_MAX];
	__shared__ XFLOAT s_sig_ty[BP_COMPACT_MAX];
	__shared__ int s_num_sig;
	__shared__ XFLOAT s_sum_w;

	if (tid == 0)
	{
		s_eulers[0] = g_eulers[img*9+0] * padding_factor;
		s_num_sig = 0;
		s_sum_w = (XFLOAT)0.0;
	}
	else if (tid == 1)
		s_eulers[1] = g_eulers[img*9+1] * padding_factor;
	else if (tid == 2)
		s_eulers[2] = g_eulers[img*9+3] * padding_factor;
	else if (tid == 3)
		s_eulers[3] = g_eulers[img*9+4] * padding_factor;

	__syncthreads();

	XFLOAT local_sum_w = (XFLOAT)0.0;
	for (unsigned long itrans = tid; itrans < translation_num; itrans += BP_2D_BLOCK_SIZE)
	{
		XFLOAT w = __ldg(&g_weights[img * translation_num + itrans]);
		if (w >= significant_weight)
		{
			XFLOAT wn = w * inv_weight_norm;
			local_sum_w += wn;
			int slot = atomicAdd(&s_num_sig, 1);
			if (slot < BP_COMPACT_MAX)
			{
				s_sig_w[slot]  = wn;
				s_sig_tx[slot] = __ldg(&g_trans_x[itrans]);
				s_sig_ty[slot] = __ldg(&g_trans_y[itrans]);
			}
		}
	}
	#pragma unroll
	for (int offset = 16; offset > 0; offset >>= 1)
		local_sum_w += __shfl_down_sync(0xffffffff, local_sum_w, offset);
	if ((tid & 31) == 0 && local_sum_w != (XFLOAT)0.0)
		cuda_atomic_add(&s_sum_w, local_sum_w);

	__syncthreads();

	const int num_sig = s_num_sig;
	if (num_sig == 0)
		return;
	const XFLOAT sum_w = s_sum_w;

	const unsigned pixel_pass_num = (unsigned)ceilfracf(img_xy, BP_2D_BLOCK_SIZE);
	unsigned p_idx = (pixel_pass_num > 0) ? (img % pixel_pass_num) : 0;
	const bool same_pad = (projector.padding_factor == padding_factor);
	const XFLOAT pad_ratio = same_pad ? (XFLOAT)1.0 : (projector.padding_factor / padding_factor);

	for (unsigned pass = 0; pass < pixel_pass_num; pass++)
	{
		const unsigned pixel = (p_idx * BP_2D_BLOCK_SIZE) + tid;
		p_idx = (p_idx + 1 == pixel_pass_num) ? 0 : (p_idx + 1);

		if (pixel >= img_xy)
			continue;

		int y = (int)(pixel / img_x);
		int x = (int)(pixel - (unsigned)y * img_x);
		if (y > img_y_half)
			y -= (int)img_y;

		XFLOAT xp = s_eulers[0] * x + s_eulers[1] * y;
		XFLOAT yp = s_eulers[2] * x + s_eulers[3] * y;
		if ((xp * xp + yp * yp) > max_r2_out)
			continue;

		const XFLOAT minvsigma2 = __ldg(&g_Minvsigma2s[pixel]);
		const XFLOAT ctf        = __ldg(&g_ctfs[pixel]);
		const XFLOAT scale_w    = CTF_PREMULTIPLIED ? minvsigma2 : (ctf * minvsigma2);
		const XFLOAT Fweight    = sum_w * scale_w * ctf;
		if (Fweight <= (XFLOAT)0.0)
			continue;

		XFLOAT ref_real = (XFLOAT)0.0;
		XFLOAT ref_imag = (XFLOAT)0.0;
		if (same_pad)
			projector.sample2D(xp, yp, ref_real, ref_imag);
		else
			projector.sample2D(xp * pad_ratio, yp * pad_ratio, ref_real, ref_imag);
		ref_real *= ctf;
		ref_imag *= ctf;

		const XFLOAT img_real = __ldg(&g_img_real[pixel]);
		const XFLOAT img_imag = __ldg(&g_img_imag[pixel]);
		XFLOAT real = (XFLOAT)0.0;
		XFLOAT imag = (XFLOAT)0.0;
		XFLOAT temp_real, temp_imag;

		if (num_sig <= BP_COMPACT_MAX)
		{
			for (int k = 0; k < num_sig; k++)
			{
				translatePixel(x, y, s_sig_tx[k], s_sig_ty[k], img_real, img_imag, temp_real, temp_imag);
				const XFLOAT wn = s_sig_w[k];
				real += (temp_real - ref_real) * wn;
				imag += (temp_imag - ref_imag) * wn;
			}
		}
		else
		{
			for (unsigned long itrans = 0; itrans < translation_num; itrans++)
			{
				XFLOAT w = __ldg(&g_weights[img * translation_num + itrans]);
				if (w >= significant_weight)
				{
					translatePixel(x, y, __ldg(&g_trans_x[itrans]), __ldg(&g_trans_y[itrans]), img_real, img_imag, temp_real, temp_imag);
					const XFLOAT wn = w * inv_weight_norm;
					real += (temp_real - ref_real) * wn;
					imag += (temp_imag - ref_imag) * wn;
				}
			}
		}
		real *= scale_w;
		imag *= scale_w;

		if (xp < (XFLOAT)0.0)
		{
			xp = -xp;
			yp = -yp;
			imag = -imag;
		}

		int x0 = (int)floor(xp);
		XFLOAT fx = xp - x0;
		int x1 = x0 + 1;

		int y0 = (int)floor(yp);
		XFLOAT fy = yp - y0;
		y0 -= mdl_inity;
		int y1 = y0 + 1;

		XFLOAT mfx = (XFLOAT)1.0 - fx;
		XFLOAT mfy = (XFLOAT)1.0 - fy;

		XFLOAT dd00 = mfy * mfx;
		XFLOAT dd01 = mfy *  fx;
		XFLOAT dd10 =  fy * mfx;
		XFLOAT dd11 =  fy *  fx;

		const size_t row0 = (size_t)y0 * mdl_x;
		const size_t row1 = (size_t)y1 * mdl_x;

		if (dd00 > (XFLOAT)0.0)
		{
			cuda_atomic_add(&g_model_real  [row0 + x0], dd00 * real);
			cuda_atomic_add(&g_model_imag  [row0 + x0], dd00 * imag);
			cuda_atomic_add(&g_model_weight[row0 + x0], dd00 * Fweight);
		}
		if (dd01 > (XFLOAT)0.0)
		{
			cuda_atomic_add(&g_model_real  [row0 + x1], dd01 * real);
			cuda_atomic_add(&g_model_imag  [row0 + x1], dd01 * imag);
			cuda_atomic_add(&g_model_weight[row0 + x1], dd01 * Fweight);
		}
		if (dd10 > (XFLOAT)0.0)
		{
			cuda_atomic_add(&g_model_real  [row1 + x0], dd10 * real);
			cuda_atomic_add(&g_model_imag  [row1 + x0], dd10 * imag);
			cuda_atomic_add(&g_model_weight[row1 + x0], dd10 * Fweight);
		}
		if (dd11 > (XFLOAT)0.0)
		{
			cuda_atomic_add(&g_model_real  [row1 + x1], dd11 * real);
			cuda_atomic_add(&g_model_imag  [row1 + x1], dd11 * imag);
			cuda_atomic_add(&g_model_weight[row1 + x1], dd11 * Fweight);
		}
	}
}

#ifndef ACC_DOUBLE_PRECISION
/*
 * Pixel-tiled 3D backprojection with optional BB7 Volta+ warp-aggregated atomics
 * (adapted from genisvalentin/relion relion-opt-v16, GPLv2; hardened with 64-bit size_t
 * volume indexing for large boxes).
 * Dynamic shared memory: 3 * translation_num XFLOATs.
 */
template < bool CTF_PREMULTIPLIED, int block_sz, bool AGG = false >
__global__ void __launch_bounds__(block_sz) cuda_kernel_backproject3D_tiled(
		const XFLOAT * __restrict__ g_img_real,
		const XFLOAT * __restrict__ g_img_imag,
		const XFLOAT * __restrict__ g_trans_x,
		const XFLOAT * __restrict__ g_trans_y,
		const XFLOAT * __restrict__ g_weights,
		const XFLOAT * __restrict__ g_Minvsigma2s,
		const XFLOAT * __restrict__ g_ctfs,
		unsigned long translation_num,
		XFLOAT significant_weight,
		XFLOAT weight_norm,
		const XFLOAT * __restrict__ g_eulers,
		XFLOAT *g_model_real,
		XFLOAT *g_model_imag,
		XFLOAT *g_model_weight,
		int max_r2,
		XFLOAT padding_factor,
		unsigned img_x,
		unsigned img_y,
		unsigned img_xy,
		unsigned mdl_x,
		unsigned mdl_y,
		int mdl_inity,
		int mdl_initz,
		const bpcompact::BpCompactPlane * __restrict__ d_planes = nullptr)
{
	extern __shared__ XFLOAT bp_tiled_smem[];
	XFLOAT *s_w  = bp_tiled_smem;
	XFLOAT *s_tx = &bp_tiled_smem[translation_num];
	XFLOAT *s_ty = &bp_tiled_smem[2 * translation_num];
	__shared__ XFLOAT s_eulers[9];
	__shared__ int s_nsig;

	const unsigned tid = threadIdx.x;
	const unsigned img = blockIdx.y;

	if (tid >= 32 && tid < 41)
		s_eulers[tid - 32] = g_eulers[(size_t)img * 9 + tid - 32];

	if (tid < 32)
	{
		int base = 0;
		for (unsigned long t0 = 0; t0 < translation_num; t0 += 32)
		{
			unsigned long itrans = t0 + tid;
			XFLOAT w = (XFLOAT)0.0;
			bool sig = false;
			if (itrans < translation_num)
			{
				w = g_weights[(size_t)img * translation_num + itrans];
				sig = (w >= significant_weight);
			}
			unsigned mask = __ballot_sync(0xffffffffu, sig);
			if (sig)
			{
				int pos = base + __popc(mask & ((1u << tid) - 1u));
				s_w [pos] = w / weight_norm;
				s_tx[pos] = g_trans_x[itrans];
				s_ty[pos] = g_trans_y[itrans];
			}
			base += __popc(mask);
		}
		if (tid == 0)
			s_nsig = base;
	}
	__syncthreads();

	const int nsig = s_nsig;
	if (nsig == 0)
		return;

	const unsigned pixel = blockIdx.x * block_sz + tid;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
	constexpr bool aggregate = false;
#else
	constexpr bool aggregate = AGG;
#endif
	bool valid = pixel < img_xy;
	if (!aggregate && !valid)
		return;
	const unsigned px = valid ? pixel : 0u;

	int x = (int)(px % img_x);
	int y = (int)(px / img_x);
	if (y > (int)(img_y / 2))
		y = y - (int)img_y;

	XFLOAT xp = (s_eulers[0] * x + s_eulers[1] * y) * padding_factor;
	XFLOAT yp = (s_eulers[3] * x + s_eulers[4] * y) * padding_factor;
	XFLOAT zp = (s_eulers[6] * x + s_eulers[7] * y) * padding_factor;

	const int max_r2_vol = max_r2 * padding_factor * padding_factor;
	if ((xp * xp + yp * yp + zp * zp) > max_r2_vol)
	{
		if (!aggregate) return;
		valid = false;
	}

	XFLOAT Fweight = (XFLOAT)0.0;
	XFLOAT real = (XFLOAT)0.0;
	XFLOAT imag = (XFLOAT)0.0;
	if (valid)
	{
		const XFLOAT minvsigma2 = g_Minvsigma2s[px];
		const XFLOAT ctf = g_ctfs[px];
		const XFLOAT img_real = g_img_real[px];
		const XFLOAT img_imag = g_img_imag[px];
		for (int i = 0; i < nsig; i++)
		{
			XFLOAT weight;
			if (CTF_PREMULTIPLIED)
			{
				weight = s_w[i] * minvsigma2;
				Fweight += weight * ctf;
			}
			else
			{
				weight = s_w[i] * ctf * minvsigma2;
				Fweight += weight * ctf;
			}
			XFLOAT temp_real, temp_imag;
			translatePixel(x, y, s_tx[i], s_ty[i], img_real, img_imag, temp_real, temp_imag);
			real += temp_real * weight;
			imag += temp_imag * weight;
		}
	}
	valid = valid && (Fweight > (XFLOAT)0.0);
	if (!aggregate && !valid)
		return;

	if (xp < (XFLOAT)0.0)
	{
		xp = -xp;
		yp = -yp;
		zp = -zp;
		imag = -imag;
	}

	int x0 = floorf(xp);
	XFLOAT fx = xp - x0;
	int y0 = floorf(yp);
	XFLOAT fy = yp - y0;
	y0 -= mdl_inity;
	int z0 = floorf(zp);
	XFLOAT fz = zp - z0;
	z0 -= mdl_initz;

	XFLOAT mfx = (XFLOAT)1.0 - fx;
	XFLOAT mfy = (XFLOAT)1.0 - fy;
	XFLOAT mfz = (XFLOAT)1.0 - fz;

	size_t idx[8];
	if (d_planes != nullptr)
	{
		// CRITICAL: guard against out-of-sphere !valid lanes in AGG=true so they never OOB-read d_planes[z0]
		if (valid)
		{
			bpcompact::bpCompactCellIndices(x0, y0, z0, d_planes, idx);
		}
		else
		{
#pragma unroll
			for (int k = 0; k < 8; k++)
				idx[k] = 0;
		}
	}
	else
	{
		const size_t mdl_xy = (size_t)mdl_x * (size_t)mdl_y;
		const size_t i000 = (size_t)z0 * mdl_xy + (size_t)y0 * (size_t)mdl_x + (size_t)x0;
		const size_t i010 = i000 + (size_t)mdl_x;
		const size_t i100 = i000 + mdl_xy;
		const size_t i110 = i100 + (size_t)mdl_x;
		idx[0] = i000; idx[1] = i000 + 1;
		idx[2] = i010; idx[3] = i010 + 1;
		idx[4] = i100; idx[5] = i100 + 1;
		idx[6] = i110; idx[7] = i110 + 1;
	}

	if (!aggregate)
	{
		const XFLOAT dd[8] = { mfz * mfy * mfx, mfz * mfy * fx, mfz * fy * mfx, mfz * fy * fx,
		                        fz * mfy * mfx,  fz * mfy * fx,  fz * fy * mfx,  fz * fy * fx };
#pragma unroll
		for (int k = 0; k < 8; k++)
		{
			if (dd[k] > (XFLOAT)0.0)
			{
				cuda_atomic_add(&g_model_real  [idx[k]], dd[k] * real);
				cuda_atomic_add(&g_model_imag  [idx[k]], dd[k] * imag);
				cuda_atomic_add(&g_model_weight[idx[k]], dd[k] * Fweight);
			}
		}
		return;
	}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
	const unsigned lane = tid & 31u;
	const XFLOAT dd[8] = { mfz * mfy * mfx, mfz * mfy * fx, mfz * fy * mfx, mfz * fy * fx,
	                        fz * mfy * mfx,  fz * mfy * fx,  fz * fy * mfx,  fz * fy * fx };
#pragma unroll
	for (int k = 0; k < 8; k++)
	{
		const unsigned long long key = valid ? (unsigned long long)idx[k] : (0xffffffffffffffffull - lane);
		const XFLOAT vr = valid ? dd[k] * real : (XFLOAT)0.0;
		const XFLOAT vi = valid ? dd[k] * imag : (XFLOAT)0.0;
		const XFLOAT vw = valid ? dd[k] * Fweight : (XFLOAT)0.0;
		const unsigned m = __match_any_sync(0xffffffffu, key);
		if (!valid)
			continue;
		const int leader = __ffs(m) - 1;
		XFLOAT sr = (XFLOAT)0.0, si = (XFLOAT)0.0, sw = (XFLOAT)0.0;
		for (unsigned mm = m; mm; mm &= mm - 1)
		{
			const int l = __ffs(mm) - 1;
			sr += __shfl_sync(m, vr, l);
			si += __shfl_sync(m, vi, l);
			sw += __shfl_sync(m, vw, l);
		}
		if ((int)lane == leader && (sw != (XFLOAT)0.0 || sr != (XFLOAT)0.0 || si != (XFLOAT)0.0))
		{
			cuda_atomic_add(&g_model_real  [key], sr);
			cuda_atomic_add(&g_model_imag  [key], si);
			cuda_atomic_add(&g_model_weight[key], sw);
		}
	}
#endif
}

/*
 * BP8: orientation-looped 3D back-projection with 2-cell per-pixel register cache
 * and optional I86 translated-image table / per-thread shared-memory column
 * (adapted from genisvalentin/relion relion-opt-v16, GPLv2; hardened with 64-bit size_t
 * volume indexing and zero-corner scatter skip).
 */
#define BP8_THREADS 128
#define BP8_CAP_PAIRS 512
#define BP8_MAX_ROUND_ORI 128
#ifndef BP8_ONE_CELL
#define BP8_TWO_CELLS
#endif

__device__ __forceinline__ void bp8_scatter_cell(size_t i000, size_t mdl_x, size_t mdl_xy,
		const XFLOAT *acc_r, const XFLOAT *acc_i, const XFLOAT *acc_w, XFLOAT *g_r, XFLOAT *g_i, XFLOAT *g_w)
{
	const size_t i010 = i000 + mdl_x, i100 = i000 + mdl_xy, i110 = i100 + mdl_x;
	const size_t idx[8] = { i000, i000 + 1, i010, i010 + 1, i100, i100 + 1, i110, i110 + 1 };
#pragma unroll
	for (int k = 0; k < 8; k++)
	{
		if (acc_w[k] != (XFLOAT)0.0 || acc_r[k] != (XFLOAT)0.0 || acc_i[k] != (XFLOAT)0.0)
		{
			cuda_atomic_add(&g_r[idx[k]], acc_r[k]);
			cuda_atomic_add(&g_i[idx[k]], acc_i[k]);
			cuda_atomic_add(&g_w[idx[k]], acc_w[k]);
		}
	}
}

template < bool CTF_PREMULTIPLIED, int TAB = 0, bool PACK = false, bool DO_GRAD = false >
__global__ void __launch_bounds__(BP8_THREADS) cuda_kernel_backproject3D_bp8(
		const XFLOAT * __restrict__ g_img_real,
		const XFLOAT * __restrict__ g_img_imag,
		const XFLOAT * __restrict__ g_trans_x,
		const XFLOAT * __restrict__ g_trans_y,
		const XFLOAT * __restrict__ g_weights,
		const XFLOAT * __restrict__ g_Minvsigma2s,
		const XFLOAT * __restrict__ g_ctfs,
		unsigned translation_num,
		unsigned orientation_num,
		XFLOAT significant_weight,
		XFLOAT weight_norm,
		const XFLOAT * __restrict__ g_eulers,
		XFLOAT *g_model_real,
		XFLOAT *g_model_imag,
		XFLOAT *g_model_weight,
		int max_r2,
		XFLOAT padding_factor,
		unsigned img_x,
		unsigned img_y,
		unsigned img_xy,
		unsigned mdl_x,
		unsigned mdl_y,
		int mdl_inity,
		int mdl_initz,
		const float2 * __restrict__ g_tab = nullptr,
		unsigned long long *g_chk = nullptr,
		float4 *g_inner = nullptr,
		int in_r = 0,
		int in_rep = 1,
		size_t in_xyz = 0,
		AccProjectorKernel projector = AccProjectorKernel(),
		unsigned trans_stride = 0u,
		unsigned trans_offset = 0u,
		const bpcompact::BpCompactPlane * __restrict__ d_planes = nullptr)
{
	__shared__ __align__(8) XFLOAT s_pw[PACK ? 2 * BP8_CAP_PAIRS : BP8_CAP_PAIRS];
	__shared__ XFLOAT s_ptx[(TAB == 0 || TAB == 2) ? BP8_CAP_PAIRS : 1], s_pty[(TAB == 0 || TAB == 2) ? BP8_CAP_PAIRS : 1];
	__shared__ unsigned s_off[BP8_MAX_ROUND_ORI + 1];
	__shared__ unsigned s_pt[(TAB != 0 && !PACK) ? BP8_CAP_PAIRS : 1];
	float2 * const s_pwt = reinterpret_cast<float2 *>(s_pw);
	extern __shared__ float2 s_col[];
	__shared__ XFLOAT s_eul[BP8_MAX_ROUND_ORI * 6];
	__shared__ unsigned s_wc[BP8_THREADS / 32];
	__shared__ unsigned s_n;

	const unsigned tid = threadIdx.x;
	const unsigned lane = tid & 31u, warp = tid >> 5;
	const unsigned pixel = blockIdx.x * BP8_THREADS + tid;
	const bool in_img = pixel < img_xy;
	const unsigned px = in_img ? pixel : 0u;
	const int x = (int)(px % img_x);
	int y = (int)(px / img_x);
	if (y > (int)(img_y / 2))
		y = y - (int)img_y;

	const int max_r2_vol = max_r2 * padding_factor * padding_factor;
	// Account for anisotropic magnification / multi-optics scaling in g_eulers (MBL is shared across orientations)
	XFLOAT min_scale2 = (XFLOAT)1.0;
	if (orientation_num > 0)
	{
		const XFLOAT e0 = g_eulers[0], e1 = g_eulers[1], e3 = g_eulers[3], e4 = g_eulers[4], e6 = g_eulers[6], e7 = g_eulers[7];
		const XFLOAT ga = e0 * e0 + e3 * e3 + e6 * e6;
		const XFLOAT gd = e1 * e1 + e4 * e4 + e7 * e7;
		const XFLOAT gb = e0 * e1 + e3 * e4 + e6 * e7;
		const XFLOAT gdiff = ga - gd;
		const XFLOAT disc = sqrtf(fmaxf(0.0f, gdiff * gdiff + 4.0f * gb * gb));
		const XFLOAT lmin = fmaxf(0.0f, 0.5f * (ga + gd - disc));
		min_scale2 = fminf((XFLOAT)1.0, lmin);
	}
	const bool maybe_inside = in_img &&
			(XFLOAT)(x * x + y * y) * min_scale2 * padding_factor * padding_factor <= (XFLOAT)max_r2_vol * (XFLOAT)1.001 + (XFLOAT)2.0;
	if (!__syncthreads_or(maybe_inside))
		return;

	XFLOAT img_real = (XFLOAT)0.0, img_imag = (XFLOAT)0.0, minvsigma2 = (XFLOAT)0.0, ctf = (XFLOAT)0.0;
	if (in_img)
	{
		img_real = g_img_real[px];
		img_imag = g_img_imag[px];
		minvsigma2 = g_Minvsigma2s[px];
		ctf = g_ctfs[px];
	}
	const size_t mdl_x_sz = (size_t)mdl_x;
	const size_t mdl_xy = mdl_x_sz * (size_t)mdl_y;
	const int rep_idx = (g_inner != nullptr) ? e3inner::selectReplica(in_rep) : 0;
	unsigned long long nmis = 0, ncmp = 0;
	if (TAB == 3)
	{
		for (unsigned t = 0; t < translation_num; t++)
		{
			XFLOAT tr = (XFLOAT)0.0, ti = (XFLOAT)0.0;
			if (maybe_inside)
				translatePixel(x, y, g_trans_x[t], g_trans_y[t], img_real, img_imag, tr, ti);
			s_col[t * BP8_THREADS + tid] = make_float2(tr, ti);
			if (g_chk != nullptr && g_tab != nullptr && maybe_inside)
			{
				const float2 v = g_tab[(size_t)t * img_xy + px];
				nmis += (__float_as_uint(tr) != __float_as_uint(v.x)) || (__float_as_uint(ti) != __float_as_uint(v.y));
				ncmp++;
			}
		}
	}

	bool have = false;
	size_t cur = 0;
	XFLOAT acc_r[8], acc_i[8], acc_w[8];
#pragma unroll
	for (int k = 0; k < 8; k++) { acc_r[k] = 0.0f; acc_i[k] = 0.0f; acc_w[k] = 0.0f; }
#ifdef BP8_TWO_CELLS
	bool have2 = false;
	size_t cur2 = 0;
	XFLOAT acc2_r[8], acc2_i[8], acc2_w[8];
#pragma unroll
	for (int k = 0; k < 8; k++) { acc2_r[k] = 0.0f; acc2_i[k] = 0.0f; acc2_w[k] = 0.0f; }
#endif

	const unsigned ori_begin = (unsigned)(((unsigned long long)orientation_num * blockIdx.y) / gridDim.y);
	const unsigned ori_end   = (unsigned)(((unsigned long long)orientation_num * (blockIdx.y + 1)) / gridDim.y);
	unsigned round_ori = BP8_CAP_PAIRS / translation_num;
	if (round_ori < 1) round_ori = 1;
	if (round_ori > BP8_MAX_ROUND_ORI) round_ori = BP8_MAX_ROUND_ORI;
	for (unsigned o0 = ori_begin; o0 < ori_end; o0 += round_ori)
	{
		const unsigned o1 = min(ori_end, o0 + round_ori);
		const unsigned nflat = (o1 - o0) * translation_num;
		if (tid == 0) s_n = 0;
		for (unsigned e = tid; e < (o1 - o0) * 6; e += BP8_THREADS)
		{
			const unsigned oo = e / 6, c = e % 6;
			s_eul[e] = g_eulers[(size_t)(o0 + oo) * 9 + (c < 2 ? c : (c < 4 ? c + 1 : c + 2))];
		}
		__syncthreads();

		for (unsigned f0 = 0; f0 < nflat; f0 += BP8_THREADS)
		{
			const unsigned f = f0 + tid;
			XFLOAT w = 0.0f;
			bool sig = false;
			if (f < nflat)
			{
				const size_t w_idx = (trans_stride == 0u)
					? ((size_t)o0 * (size_t)translation_num + (size_t)f)
					: ((size_t)(o0 + f / translation_num) * (size_t)trans_stride + (size_t)trans_offset + (size_t)(f % translation_num));
				w = g_weights[w_idx];
				sig = (w >= significant_weight);
			}
			const unsigned mask = __ballot_sync(0xffffffffu, sig);
			if (lane == 0) s_wc[warp] = __popc(mask);
			__syncthreads();
			unsigned off = s_n;
			for (unsigned ww = 0; ww < warp; ww++) off += s_wc[ww];
			const unsigned pos = off + __popc(mask & ((1u << lane) - 1u));
			if (f < nflat && f % translation_num == 0)
				s_off[f / translation_num] = pos;
			if (sig)
			{
				const unsigned itrans = f % translation_num;
				if (PACK)
					s_pwt[pos] = make_float2(w / weight_norm, __uint_as_float(itrans));
				else
					s_pw [pos] = w / weight_norm;
				if (TAB == 0 || TAB == 2)
				{
					s_ptx[pos] = g_trans_x[itrans];
					s_pty[pos] = g_trans_y[itrans];
				}
				if (TAB != 0 && !PACK)
					s_pt[pos] = itrans;
			}
			__syncthreads();
			if (tid == 0)
			{
				unsigned t = 0;
				for (unsigned ww = 0; ww < BP8_THREADS / 32; ww++) t += s_wc[ww];
				s_n += t;
				s_off[o1 - o0] = s_n;
			}
			__syncthreads();
		}

		for (unsigned o = 0; o < o1 - o0; o++)
		{
			const unsigned i = s_off[o], i_end = s_off[o + 1];
			if (i == i_end)
				continue;

			bool contrib = false;
			size_t base = 0;
			XFLOAT d_r = 0.0f, d_i = 0.0f, d_w = 0.0f, fx = 0.0f, fy = 0.0f, fz = 0.0f;
			if (maybe_inside)
			{
				const XFLOAT e0 = s_eul[o * 6 + 0], e1 = s_eul[o * 6 + 1];
				const XFLOAT e3 = s_eul[o * 6 + 2], e4 = s_eul[o * 6 + 3];
				const XFLOAT e6 = s_eul[o * 6 + 4], e7 = s_eul[o * 6 + 5];
				XFLOAT xp = (e0 * x + e1 * y) * padding_factor;
				XFLOAT yp = (e3 * x + e4 * y) * padding_factor;
				XFLOAT zp = (e6 * x + e7 * y) * padding_factor;
				if ((xp * xp + yp * yp + zp * zp) <= max_r2_vol)
				{
					XFLOAT Fweight = 0.0f, real = 0.0f, imag = 0.0f;
					unsigned j = i;
					if (TAB != 0)
					{
						for (; j + 4 <= i_end; j += 4)
						{
							float2 v[4];
							XFLOAT pw[4];
#pragma unroll
							for (int u = 0; u < 4; u++)
							{
								unsigned it;
								if (PACK) { const float2 e = s_pwt[j + u]; pw[u] = e.x; it = __float_as_uint(e.y); }
								else      it = s_pt[j + u];
								v[u] = (TAB == 3) ? s_col[it * BP8_THREADS + tid] : g_tab[(size_t)it * img_xy + px];
							}
#pragma unroll
							for (int u = 0; u < 4; u++)
							{
								if (!PACK)
									pw[u] = s_pw[j + u];
								XFLOAT weight;
								if (CTF_PREMULTIPLIED)
								{
									weight = pw[u] * minvsigma2;
									Fweight += weight * ctf;
								}
								else
								{
									weight = pw[u] * ctf * minvsigma2;
									Fweight += weight * ctf;
								}
								if (TAB == 2)
								{
									XFLOAT cr, ci;
									translatePixel(x, y, s_ptx[j + u], s_pty[j + u], img_real, img_imag, cr, ci);
									nmis += (__float_as_uint(cr) != __float_as_uint(v[u].x)) || (__float_as_uint(ci) != __float_as_uint(v[u].y));
									ncmp++;
								}
								real += v[u].x * weight;
								imag += v[u].y * weight;
							}
						}
					}
					for (; j < i_end; j++)
					{
						XFLOAT pwj;
						unsigned itj = 0;
						if (PACK) { const float2 e = s_pwt[j]; pwj = e.x; itj = __float_as_uint(e.y); }
						else      pwj = s_pw[j];
						XFLOAT weight;
						if (CTF_PREMULTIPLIED)
						{
							weight = pwj * minvsigma2;
							Fweight += weight * ctf;
						}
						else
						{
							weight = pwj * ctf * minvsigma2;
							Fweight += weight * ctf;
						}
						XFLOAT temp_real, temp_imag;
						if (TAB == 0)
							translatePixel(x, y, s_ptx[j], s_pty[j], img_real, img_imag, temp_real, temp_imag);
						else
						{
							if (!PACK)
								itj = s_pt[j];
							const float2 v = (TAB == 3) ? s_col[itj * BP8_THREADS + tid] : g_tab[(size_t)itj * img_xy + px];
							temp_real = v.x;
							temp_imag = v.y;
							if (TAB == 2)
							{
								XFLOAT cr, ci;
								translatePixel(x, y, s_ptx[j], s_pty[j], img_real, img_imag, cr, ci);
								nmis += (__float_as_uint(cr) != __float_as_uint(v.x)) || (__float_as_uint(ci) != __float_as_uint(v.y));
								ncmp++;
							}
						}
						real += temp_real * weight;
						imag += temp_imag * weight;
					}
					if (Fweight > 0.0f)
					{
						if (DO_GRAD)
						{
							// Exact algebraic identity with cuda_kernel_backproject3D_SGD (hoisted out of translation loop):
							//   real = scale_w * sum_k (temp_k - ref_raw * ctf) * wn_k
							//        = (sum_k temp_k * wn_k * scale_w) - ref_raw * (sum_k wn_k * scale_w * ctf)
							//        = real_bp8 - ref_raw * Fweight   (for both CTF_PREMULTIPLIED = true and false).
							const bool same_pad = (projector.padding_factor == padding_factor);
							const XFLOAT pad_ratio = same_pad ? (XFLOAT)1.0 : (projector.padding_factor / padding_factor);
							XFLOAT ref_real = (XFLOAT)0.0;
							XFLOAT ref_imag = (XFLOAT)0.0;
							if (same_pad)
								projector.sample3D(xp, yp, zp, ref_real, ref_imag);
							else
								projector.sample3D(xp * pad_ratio, yp * pad_ratio, zp * pad_ratio, ref_real, ref_imag);
							real -= ref_real * Fweight;
							imag -= ref_imag * Fweight;
						}
						if (xp < 0.0f)
						{
							xp = -xp; yp = -yp; zp = -zp; imag = -imag;
						}
						int x0 = floorf(xp); fx = xp - x0;
						int y0_phys = floorf(yp); fy = yp - y0_phys;
						int z0_phys = floorf(zp); fz = zp - z0_phys;
						if (g_inner != nullptr && e3inner::isInnerCell(x0, y0_phys, z0_phys, in_r))
						{
							base = e3inner::encodeInnerBase(x0, y0_phys, z0_phys, in_r);
						}
						else
						{
							int y0 = y0_phys - mdl_inity;
							int z0 = z0_phys - mdl_initz;
							base = (d_planes != nullptr)
									? bpcompact::packCellKey(x0, y0, z0)
									: ((size_t)z0 * mdl_xy + (size_t)y0 * mdl_x_sz + (size_t)x0);
						}
						d_r = real; d_i = imag; d_w = Fweight;
						contrib = true;
					}
				}
			}
			if (contrib)
			{
				const XFLOAT mfx = 1.0f - fx, mfy = 1.0f - fy, mfz = 1.0f - fz;
				const XFLOAT dd[8] = { mfz * mfy * mfx, mfz * mfy * fx, mfz * fy * mfx, mfz * fy * fx,
				                        fz * mfy * mfx,  fz * mfy * fx,  fz * fy * mfx,  fz * fy * fx };
#ifdef BP8_TWO_CELLS
				if (have2 && base == cur2 && base != cur)
				{
#pragma unroll
					for (int k = 0; k < 8; k++) { acc2_r[k] += dd[k] * d_r; acc2_i[k] += dd[k] * d_i; acc2_w[k] += dd[k] * d_w; }
				}
				else
				{
					if (have && base != cur)
					{
						if (have2) e3inner::scatterCellRouted(cur2, mdl_x_sz, mdl_xy, acc2_r, acc2_i, acc2_w, g_model_real, g_model_imag, g_model_weight, g_inner, in_r, in_xyz, rep_idx, d_planes);
#pragma unroll
						for (int k = 0; k < 8; k++) { acc2_r[k] = acc_r[k]; acc2_i[k] = acc_i[k]; acc2_w[k] = acc_w[k]; acc_r[k] = 0.0f; acc_i[k] = 0.0f; acc_w[k] = 0.0f; }
						cur2 = cur; have2 = true;
					}
#pragma unroll
					for (int k = 0; k < 8; k++) { acc_r[k] += dd[k] * d_r; acc_i[k] += dd[k] * d_i; acc_w[k] += dd[k] * d_w; }
					cur = base; have = true;
				}
#else
				if (have && base != cur)
				{
					e3inner::scatterCellRouted(cur, mdl_x_sz, mdl_xy, acc_r, acc_i, acc_w, g_model_real, g_model_imag, g_model_weight, g_inner, in_r, in_xyz, rep_idx, d_planes);
#pragma unroll
					for (int k = 0; k < 8; k++) { acc_r[k] = 0.0f; acc_i[k] = 0.0f; acc_w[k] = 0.0f; }
				}
#pragma unroll
				for (int k = 0; k < 8; k++) { acc_r[k] += dd[k] * d_r; acc_i[k] += dd[k] * d_i; acc_w[k] += dd[k] * d_w; }
				cur = base; have = true;
#endif
			}
		}
		__syncthreads();
	}
	if (have) e3inner::scatterCellRouted(cur, mdl_x_sz, mdl_xy, acc_r, acc_i, acc_w, g_model_real, g_model_imag, g_model_weight, g_inner, in_r, in_xyz, rep_idx, d_planes);
#ifdef BP8_TWO_CELLS
	if (have2) e3inner::scatterCellRouted(cur2, mdl_x_sz, mdl_xy, acc2_r, acc2_i, acc2_w, g_model_real, g_model_imag, g_model_weight, g_inner, in_r, in_xyz, rep_idx, d_planes);
#endif
	if ((TAB == 2 || TAB == 3) && g_chk != nullptr && ncmp > 0)
	{
		atomicAdd(&g_chk[0], nmis);
		atomicAdd(&g_chk[1], ncmp);
	}
}
#endif /* !ACC_DOUBLE_PRECISION */

#endif /* CUDA_PB_KERNELS_CUH_ */
