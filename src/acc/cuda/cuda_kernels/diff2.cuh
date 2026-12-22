#ifndef CUDA_DIFF2_KERNELS_CUH_
#define CUDA_DIFF2_KERNELS_CUH_

#include <cuda_runtime.h>
#include <stdint.h>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <atomic>
#include <vector>
#include <iostream>
#include <fstream>
#include "src/acc/acc_projector.h"
#include "src/acc/acc_projectorkernel_impl.h"
#include "src/acc/cuda/cuda_settings.h"
#include "src/acc/cuda/architecture_policy.h"
#include "src/acc/cuda/cuda_kernels/cuda_device_utils.cuh"
#ifdef _CUDA_ENABLED
#include "src/acc/cuda/custom_allocator.cuh"
#endif


/*
 *   	DIFFERNECE-BASED KERNELS
 */

/*
 * Assuming block_sz % prefetch_fraction == 0 and prefetch_fraction < block_sz
 * Assuming block_sz % eulers_per_block == 0
 * Assuming eulers_per_block * 3 < block_sz
 */
template<bool REF3D, bool DATA3D, int block_sz, int eulers_per_block, int prefetch_fraction>
__global__ void cuda_kernel_diff2_coarse(
		XFLOAT *g_eulers,
		XFLOAT *trans_x,
		XFLOAT *trans_y,
		XFLOAT *trans_z,
		XFLOAT *g_real,
		XFLOAT *g_imag,
		AccProjectorKernel projector,
		XFLOAT *g_corr,
		XFLOAT *g_diff2s,
		int translation_num,
		int image_size,
		const unsigned * __restrict__ g_active_idx = nullptr,
		int active_num = 0
		)
{
	const int tid = threadIdx.x;
	constexpr int PREFETCH_PIXELS = block_sz / prefetch_fraction;
	// Pad ref shared stride to eliminate 16/32-way bank conflicts while keeping static shmem <= 48 KiB
	// across all FP32 and FP64 template instantiations.
	constexpr int REF_STRIDE =
		(eulers_per_block > 1 && (eulers_per_block % 2 == 0) && (sizeof(XFLOAT) == 4 || block_sz <= 256))
		? (eulers_per_block + 1) : eulers_per_block;

	// Prefetch euler matrices premultiplied by padding_factor
	__shared__ XFLOAT s_eulers[eulers_per_block * 9];
	const XFLOAT pad = projector.padding_factor;
	for (int i = tid; i < eulers_per_block * 9; i += block_sz)
		s_eulers[i] = g_eulers[blockIdx.x * eulers_per_block * 9 + i] * pad;

	// Setup shared buffers
	__shared__ XFLOAT s_ref_real[PREFETCH_PIXELS * REF_STRIDE];
	__shared__ XFLOAT s_ref_imag[PREFETCH_PIXELS * REF_STRIDE];

	__shared__ XFLOAT s_real[block_sz];
	__shared__ XFLOAT s_imag[block_sz];
	__shared__ XFLOAT s_corr[block_sz];

	__shared__ int16_t s_x[PREFETCH_PIXELS];
	__shared__ int16_t s_y[PREFETCH_PIXELS];
	__shared__ int16_t s_z[DATA3D ? PREFETCH_PIXELS : 1];

	XFLOAT diff2s[eulers_per_block];
	#pragma unroll
	for (int e = 0; e < eulers_per_block; e++)
		diff2s[e] = (XFLOAT)0.0;

	const int t_idx = tid % translation_num;
	const int group_id = tid / translation_num;
	const int num_groups = block_sz / translation_num;

	const XFLOAT tx = trans_x[t_idx];
	const XFLOAT ty = trans_y[t_idx];
	const XFLOAT tz = DATA3D ? trans_z[t_idx] : (XFLOAT)0.0;

	const int imgX = projector.imgX;
	const int imgY = projector.imgY;
	const int imgZ = projector.imgZ;
	const int imgXY = imgX * imgY;
	const int maxR = projector.maxR;

	const int p_local = tid / prefetch_fraction;
	const int p_lane  = tid % prefetch_fraction;
	const int n_pix = (DATA3D && g_active_idx != nullptr) ? active_num : image_size;

	// Step through data up to n_pix (skip trailing empty sub-passes)
	for (int init_pixel = 0; init_pixel < n_pix; init_pixel += PREFETCH_PIXELS)
	{
		__syncthreads();

		// Prefetch block-fraction-wise reference projections and cache (x, y[, z]) once
		const int slot = init_pixel + p_local;
		if (slot < n_pix)
		{
			const int pix = (DATA3D && g_active_idx != nullptr) ? (int)__ldg(&g_active_idx[slot]) : slot;
			int x, y, z = 0;
			if (DATA3D)
			{
				z = pix / imgXY;
				int xy = pix - z * imgXY;
				y = xy / imgX;
				x = xy - y * imgX;
				if (z > maxR)
					z -= imgZ;
			}
			else
			{
				y = pix / imgX;
				x = pix - y * imgX;
			}
			if (y > maxR)
				y -= imgY;

			if (p_lane == 0)
			{
				s_x[p_local] = (int16_t)x;
				s_y[p_local] = (int16_t)y;
				if (DATA3D)
					s_z[p_local] = (int16_t)z;
			}

			for (int i = p_lane; i < eulers_per_block; i += prefetch_fraction)
			{
				if (DATA3D) // if DATA3D, then REF3D as well.
					projector.project3Dmodel_premul(
						x, y, z,
						s_eulers[i*9  ],
						s_eulers[i*9+1],
						s_eulers[i*9+2],
						s_eulers[i*9+3],
						s_eulers[i*9+4],
						s_eulers[i*9+5],
						s_eulers[i*9+6],
						s_eulers[i*9+7],
						s_eulers[i*9+8],
						s_ref_real[REF_STRIDE * p_local + i],
						s_ref_imag[REF_STRIDE * p_local + i]);
				else if (REF3D)
					projector.project3Dmodel_premul(
						x, y,
						s_eulers[i*9  ],
						s_eulers[i*9+1],
						s_eulers[i*9+3],
						s_eulers[i*9+4],
						s_eulers[i*9+6],
						s_eulers[i*9+7],
						s_ref_real[REF_STRIDE * p_local + i],
						s_ref_imag[REF_STRIDE * p_local + i]);
				else
					projector.project2Dmodel_premul(
						x, y,
						s_eulers[i*9  ],
						s_eulers[i*9+1],
						s_eulers[i*9+3],
						s_eulers[i*9+4],
						s_ref_real[REF_STRIDE * p_local + i],
						s_ref_imag[REF_STRIDE * p_local + i]);
			}
		}

		// Prefetch block-wise particle data
		const int block_offset = init_pixel % block_sz;
		if (block_offset == 0 && init_pixel + tid < n_pix)
		{
			const int pix_d = (DATA3D && g_active_idx != nullptr) ? (int)__ldg(&g_active_idx[init_pixel + tid]) : (init_pixel + tid);
			s_real[tid] = g_real[pix_d];
			s_imag[tid] = g_imag[pix_d];
			s_corr[tid] = g_corr[pix_d] * (XFLOAT)0.5;
		}

		__syncthreads();

		if (group_id < num_groups)
		{
			for (int i = group_id; i < PREFETCH_PIXELS; i += num_groups)
			{
				if ((init_pixel + i) >= n_pix) break;

				const int x = (int)s_x[i];
				const int y = (int)s_y[i];
				const int s_idx = i + block_offset;
				const XFLOAT in_real = s_real[s_idx];
				const XFLOAT in_imag = s_imag[s_idx];
				const XFLOAT corr    = s_corr[s_idx];

				XFLOAT real, imag;
				if (DATA3D)
					translatePixel(x, y, (int)s_z[i], tx, ty, tz, in_real, in_imag, real, imag);
				else
					translatePixel(x, y, tx, ty, in_real, in_imag, real, imag);

				#pragma unroll
				for (int j = 0; j < eulers_per_block; j++)
				{
					XFLOAT diff_real = s_ref_real[REF_STRIDE * i + j] - real;
					XFLOAT diff_imag = s_ref_imag[REF_STRIDE * i + j] - imag;
					diff2s[j] += (diff_real * diff_real + diff_imag * diff_imag) * corr;
				}
			}
		}
	}

	// Intra-block reduction reusing s_real/s_imag/s_corr (zero global atomics, exact += write for tomo multi-image)
	if (num_groups == 1)
	{
		if (tid < translation_num)
		{
			#pragma unroll
			for (int e = 0; e < eulers_per_block; e++)
				g_diff2s[(blockIdx.x * eulers_per_block + e) * translation_num + tid] += diff2s[e];
		}
	}
	else
	{
		for (int e0 = 0; e0 < eulers_per_block; e0 += 3)
		{
			__syncthreads();
			s_real[tid] = diff2s[e0];
			if (e0 + 1 < eulers_per_block)
				s_imag[tid] = diff2s[e0 + 1];
			if (e0 + 2 < eulers_per_block)
				s_corr[tid] = diff2s[e0 + 2];
			__syncthreads();

			for (int rem = num_groups; rem > 1; )
			{
				int half = (rem + 1) >> 1;
				int stride = half * translation_num;
				if (tid + stride < rem * translation_num)
				{
					s_real[tid] += s_real[tid + stride];
					if (e0 + 1 < eulers_per_block)
						s_imag[tid] += s_imag[tid + stride];
					if (e0 + 2 < eulers_per_block)
						s_corr[tid] += s_corr[tid + stride];
				}
				rem = half;
				__syncthreads();
			}

			if (tid < translation_num)
			{
				g_diff2s[(blockIdx.x * eulers_per_block + e0) * translation_num + tid] += s_real[tid];
				if (e0 + 1 < eulers_per_block)
					g_diff2s[(blockIdx.x * eulers_per_block + e0 + 1) * translation_num + tid] += s_imag[tid];
				if (e0 + 2 < eulers_per_block)
					g_diff2s[(blockIdx.x * eulers_per_block + e0 + 2) * translation_num + tid] += s_corr[tid];
			}
		}
	}
}


template<bool REF3D, bool DATA3D, int block_sz, int chunk_sz>
__global__ void cuda_kernel_diff2_fine(
		XFLOAT *g_eulers,
		XFLOAT *g_imgs_real,
		XFLOAT *g_imgs_imag,
		XFLOAT *trans_x,
		XFLOAT *trans_y,
		XFLOAT *trans_z,
		AccProjectorKernel projector,
		XFLOAT *g_corr_img,
		XFLOAT *g_diff2s,
		unsigned image_size,
		XFLOAT sum_init,
		unsigned long orientation_num,
		unsigned long translation_num,
		unsigned long todo_blocks,
		unsigned long *d_rot_idx,
		unsigned long *d_trans_idx,
		unsigned long *d_job_idx,
		unsigned long *d_job_num,
		const unsigned * __restrict__ g_active_idx = nullptr,
		int active_num = 0
		)
{
	const int bid = blockIdx.x;
	const int tid = threadIdx.x;
	constexpr int NUM_WARPS = block_sz / 32;

	__shared__ XFLOAT s_eulers[9];
	__shared__ XFLOAT s_tx[chunk_sz];
	__shared__ XFLOAT s_ty[chunk_sz];
	__shared__ XFLOAT s_tz[DATA3D ? chunk_sz : 1];
	__shared__ XFLOAT s_warp[chunk_sz * NUM_WARPS];

	const unsigned trans_num = (unsigned)d_job_num[bid]; // how many transes we have for this rot
	const unsigned long job_idx = d_job_idx[bid];
	const unsigned long ix = d_rot_idx[job_idx];
	const unsigned long trans_base = d_trans_idx[job_idx];

	if (tid < 9)
		s_eulers[tid] = __ldg(&g_eulers[ix * 9 + tid]) * projector.padding_factor;
	if (tid < (int)trans_num)
	{
		s_tx[tid] = __ldg(&trans_x[trans_base + tid]);
		s_ty[tid] = __ldg(&trans_y[trans_base + tid]);
		if (DATA3D)
			s_tz[tid] = __ldg(&trans_z[trans_base + tid]);
	}
	__syncthreads();

	XFLOAT acc[chunk_sz];
	#pragma unroll
	for (int c = 0; c < chunk_sz; c++)
		acc[c] = (XFLOAT)0.0;

	const int imgX = projector.imgX;
	const int imgY = projector.imgY;
	const int imgZ = projector.imgZ;
	const int imgXY = imgX * imgY;
	const int maxR = projector.maxR;

	// Incremental (px, py) stepping for 2D data; kept strictly separate from clamped (x, y)
	int px = 0, py = 0, step_x = 0, step_y = 0;
	if (!DATA3D)
	{
		px = tid % imgX;
		py = tid / imgX;
		step_x = block_sz % imgX;
		step_y = block_sz / imgX;
	}

	const unsigned n_pix = (DATA3D && g_active_idx != nullptr) ? (unsigned)active_num : image_size;
	const unsigned pass_num = (unsigned)ceilfracf(n_pix, block_sz);
	for (unsigned pass = 0; pass < pass_num; pass++)
	{
		const unsigned slot = (pass * block_sz) + tid;

		if (slot < n_pix)
		{
			const unsigned pixel = (DATA3D && g_active_idx != nullptr) ? __ldg(&g_active_idx[slot]) : slot;
			int x, y, z = 0;
			if (DATA3D)
			{
				z = (int)(pixel / (unsigned)imgXY);
				int xy = (int)pixel - z * imgXY;
				y = xy / imgX;
				x = xy - y * imgX;
				if (z > maxR)
				{
					if (z >= imgZ - maxR)
						z = z - imgZ;
					else
						x = maxR;
				}
			}
			else
			{
				x = px;
				y = py;
			}
			if (y > maxR)
			{
				if (y >= imgY - maxR)
					y = y - imgY;
				else
					x = maxR;
			}

			XFLOAT ref_real, ref_imag;
			if (DATA3D)
				projector.project3Dmodel_premul(
					x, y, z,
					s_eulers[0], s_eulers[1], s_eulers[2],
					s_eulers[3], s_eulers[4], s_eulers[5],
					s_eulers[6], s_eulers[7], s_eulers[8],
					ref_real, ref_imag);
			else if (REF3D)
				projector.project3Dmodel_premul(
					x, y,
					s_eulers[0], s_eulers[1],
					s_eulers[3], s_eulers[4],
					s_eulers[6], s_eulers[7],
					ref_real, ref_imag);
			else
				projector.project2Dmodel_premul(
					x, y,
					s_eulers[0], s_eulers[1],
					s_eulers[3], s_eulers[4],
					ref_real, ref_imag);

			const XFLOAT in_real   = __ldg(&g_imgs_real[pixel]);
			const XFLOAT in_imag   = __ldg(&g_imgs_imag[pixel]);
			const XFLOAT half_corr = (XFLOAT)0.5 * __ldg(&g_corr_img[pixel]);

			for (unsigned itrans = 0; itrans < trans_num; itrans++)
			{
				XFLOAT shifted_real, shifted_imag;
				if (DATA3D)
					translatePixel(x, y, z, s_tx[itrans], s_ty[itrans], s_tz[itrans], in_real, in_imag, shifted_real, shifted_imag);
				else
					translatePixel(x, y, s_tx[itrans], s_ty[itrans], in_real, in_imag, shifted_real, shifted_imag);

				XFLOAT diff_real = ref_real - shifted_real;
				XFLOAT diff_imag = ref_imag - shifted_imag;
				acc[itrans] += (diff_real * diff_real + diff_imag * diff_imag) * half_corr;
			}
		}

		if (!DATA3D)
		{
			px += step_x;
			py += step_y;
			if (px >= imgX)
			{
				px -= imgX;
				py += 1;
			}
		}
	}

	const int lane = tid & 31;
	const int warp_id = tid >> 5;
	for (unsigned itrans = 0; itrans < trans_num; itrans++)
	{
		XFLOAT val = acc[itrans];
		#pragma unroll
		for (int offset = 16; offset > 0; offset >>= 1)
			val += __shfl_down_sync(0xffffffff, val, offset);
		if (lane == 0)
			s_warp[itrans * NUM_WARPS + warp_id] = val;
	}
	__syncthreads();

	if (tid < (int)trans_num)
	{
		XFLOAT sum = sum_init;
		#pragma unroll
		for (int w = 0; w < NUM_WARPS; w++)
			sum += s_warp[tid * NUM_WARPS + w];
		g_diff2s[job_idx + tid] += sum;
	}
}




/*
 *   	CROSS-CORRELATION-BASED KERNELS
 */

template<bool REF3D, bool DATA3D, int block_sz>
__global__ void cuda_kernel_diff2_CC_coarse(
		XFLOAT *g_eulers,
		XFLOAT *g_imgs_real,
		XFLOAT *g_imgs_imag,
		XFLOAT *g_trans_x,
		XFLOAT *g_trans_y,
		XFLOAT *g_trans_z,
		AccProjectorKernel projector,
		XFLOAT *g_corr_img,
		XFLOAT *g_diff2s,
		unsigned translation_num,
		int image_size,
		XFLOAT exp_local_sqrtXi2
		)
{
	const int iorient = blockIdx.x;
	const int itrans  = blockIdx.y;
	const int tid     = threadIdx.x;
	constexpr int NUM_WARPS = block_sz / 32;

	__shared__ XFLOAT s_weight[NUM_WARPS];
	__shared__ XFLOAT s_norm[NUM_WARPS];

	const XFLOAT pad = projector.padding_factor;
	const XFLOAT e0 = __ldg(&g_eulers[iorient*9  ]) * pad;
	const XFLOAT e1 = __ldg(&g_eulers[iorient*9+1]) * pad;
	const XFLOAT e2 = __ldg(&g_eulers[iorient*9+2]) * pad;
	const XFLOAT e3 = __ldg(&g_eulers[iorient*9+3]) * pad;
	const XFLOAT e4 = __ldg(&g_eulers[iorient*9+4]) * pad;
	const XFLOAT e5 = __ldg(&g_eulers[iorient*9+5]) * pad;
	const XFLOAT e6 = __ldg(&g_eulers[iorient*9+6]) * pad;
	const XFLOAT e7 = __ldg(&g_eulers[iorient*9+7]) * pad;
	const XFLOAT e8 = __ldg(&g_eulers[iorient*9+8]) * pad;

	const XFLOAT tx = __ldg(&g_trans_x[itrans]);
	const XFLOAT ty = __ldg(&g_trans_y[itrans]);
	const XFLOAT tz = DATA3D ? __ldg(&g_trans_z[itrans]) : (XFLOAT)0.0;

	XFLOAT weight_acc = (XFLOAT)0.0;
	XFLOAT norm_acc   = (XFLOAT)0.0;

	const int imgX = projector.imgX;
	const int imgY = projector.imgY;
	const int imgZ = projector.imgZ;
	const int imgXY = imgX * imgY;
	const int maxR = projector.maxR;

	const unsigned pixel_pass_num = (unsigned)ceilfracf(image_size, block_sz);
	for (unsigned pass = 0; pass < pixel_pass_num; pass++)
	{
		const unsigned pixel = (pass * block_sz) + tid;

		if (pixel < (unsigned)image_size)
		{
			int x, y, z = 0;
			if (DATA3D)
			{
				z = (int)(pixel / (unsigned)imgXY);
				int xy = (int)pixel - z * imgXY;
				y = xy / imgX;
				x = xy - y * imgX;
				if (z > maxR)
				{
					if (z >= imgZ - maxR)
						z = z - imgZ;
					else
						x = maxR;
				}
			}
			else
			{
				y = (int)(pixel / (unsigned)imgX);
				x = (int)pixel - y * imgX;
			}
			if (y > maxR)
			{
				if (y >= imgY - maxR)
					y = y - imgY;
				else
					x = maxR;
			}

			XFLOAT ref_real, ref_imag, real, imag;
			if (DATA3D)
				projector.project3Dmodel_premul(x, y, z, e0, e1, e2, e3, e4, e5, e6, e7, e8, ref_real, ref_imag);
			else if (REF3D)
				projector.project3Dmodel_premul(x, y, e0, e1, e3, e4, e6, e7, ref_real, ref_imag);
			else
				projector.project2Dmodel_premul(x, y, e0, e1, e3, e4, ref_real, ref_imag);

			const XFLOAT in_real = __ldg(&g_imgs_real[pixel]);
			const XFLOAT in_imag = __ldg(&g_imgs_imag[pixel]);
			const XFLOAT corr    = __ldg(&g_corr_img[pixel]);

			if (DATA3D)
				translatePixel(x, y, z, tx, ty, tz, in_real, in_imag, real, imag);
			else
				translatePixel(x, y, tx, ty, in_real, in_imag, real, imag);

			weight_acc += (ref_real * real     + ref_imag * imag)     * corr;
			norm_acc   += (ref_real * ref_real + ref_imag * ref_imag) * corr;
		}
	}

	const int lane = tid & 31;
	const int warp_id = tid >> 5;
	#pragma unroll
	for (int offset = 16; offset > 0; offset >>= 1)
	{
		weight_acc += __shfl_down_sync(0xffffffff, weight_acc, offset);
		norm_acc   += __shfl_down_sync(0xffffffff, norm_acc, offset);
	}
	if (lane == 0)
	{
		s_weight[warp_id] = weight_acc;
		s_norm[warp_id]   = norm_acc;
	}
	__syncthreads();

	if (tid == 0)
	{
		XFLOAT total_w = (XFLOAT)0.0;
		XFLOAT total_n = (XFLOAT)0.0;
		#pragma unroll
		for (int w = 0; w < NUM_WARPS; w++)
		{
			total_w += s_weight[w];
			total_n += s_norm[w];
		}
#ifdef ACC_DOUBLE_PRECISION
		g_diff2s[iorient * translation_num + itrans] += -(total_w / sqrt(total_n));
#else
		g_diff2s[iorient * translation_num + itrans] += -(total_w / sqrtf(total_n));
#endif
	}
}

template<bool REF3D, bool DATA3D, int block_sz,int chunk_sz>
__global__ void cuda_kernel_diff2_CC_fine(
		XFLOAT *g_eulers,
		XFLOAT *g_imgs_real,
		XFLOAT *g_imgs_imag,
		XFLOAT *g_trans_x,
		XFLOAT *g_trans_y,
		XFLOAT *g_trans_z,
		AccProjectorKernel projector,
		XFLOAT *g_corr_img,
		XFLOAT *g_diff2s,
		unsigned image_size,
		XFLOAT sum_init,
		XFLOAT exp_local_sqrtXi2,
		unsigned long orientation_num,
		unsigned long translation_num,
		unsigned long todo_blocks,
		unsigned long *d_rot_idx,
		unsigned long *d_trans_idx,
		unsigned long *d_job_idx,
		unsigned long *d_job_num
		)
{
	const int bid = blockIdx.y * gridDim.x + blockIdx.x;
	const int tid = threadIdx.x;
	constexpr int NUM_WARPS = block_sz / 32;

	__shared__ XFLOAT s_eulers[9];
	__shared__ XFLOAT s_tx[chunk_sz];
	__shared__ XFLOAT s_ty[chunk_sz];
	__shared__ XFLOAT s_tz[DATA3D ? chunk_sz : 1];
	__shared__ XFLOAT s_warp[chunk_sz * NUM_WARPS];
	__shared__ XFLOAT s_warp_cc[chunk_sz * NUM_WARPS];

	if (bid < (int)todo_blocks)
	{
		const unsigned trans_num = (unsigned)d_job_num[bid];
		const unsigned long job_idx = d_job_idx[bid];
		const unsigned long ix = d_rot_idx[job_idx];
		const unsigned long trans_base = d_trans_idx[job_idx];

		if (tid < 9)
			s_eulers[tid] = __ldg(&g_eulers[ix * 9 + tid]) * projector.padding_factor;
		if (tid < (int)trans_num)
		{
			s_tx[tid] = __ldg(&g_trans_x[trans_base + tid]);
			s_ty[tid] = __ldg(&g_trans_y[trans_base + tid]);
			if (DATA3D)
				s_tz[tid] = __ldg(&g_trans_z[trans_base + tid]);
		}
		__syncthreads();

		XFLOAT acc_s[chunk_sz];
		XFLOAT acc_cc[chunk_sz];
		#pragma unroll
		for (int c = 0; c < chunk_sz; c++)
		{
			acc_s[c]  = (XFLOAT)0.0;
			acc_cc[c] = (XFLOAT)0.0;
		}

		const int imgX = projector.imgX;
		const int imgY = projector.imgY;
		const int imgZ = projector.imgZ;
		const int imgXY = imgX * imgY;
		const int maxR = projector.maxR;

		const unsigned pass_num = (unsigned)ceilfracf(image_size, block_sz);
		for (unsigned pass = 0; pass < pass_num; pass++)
		{
			const unsigned pixel = (pass * block_sz) + tid;

			if (pixel < image_size)
			{
				int x, y, z = 0;
				if (DATA3D)
				{
					z = (int)(pixel / (unsigned)imgXY);
					int xy = (int)pixel - z * imgXY;
					y = xy / imgX;
					x = xy - y * imgX;
					if (z > maxR)
					{
						if (z >= imgZ - maxR)
							z = z - imgZ;
						else
							x = maxR;
					}
				}
				else
				{
					y = (int)(pixel / (unsigned)imgX);
					x = (int)pixel - y * imgX;
				}

				if (y > maxR)
				{
					if (y >= imgY - maxR)
						y = y - imgY;
					else
						x = maxR;
				}

				XFLOAT ref_real, ref_imag;
				if (DATA3D)
					projector.project3Dmodel_premul(
						x, y, z,
						s_eulers[0], s_eulers[1], s_eulers[2],
						s_eulers[3], s_eulers[4], s_eulers[5],
						s_eulers[6], s_eulers[7], s_eulers[8],
						ref_real, ref_imag);
				else if (REF3D)
					projector.project3Dmodel_premul(
						x, y,
						s_eulers[0], s_eulers[1],
						s_eulers[3], s_eulers[4],
						s_eulers[6], s_eulers[7],
						ref_real, ref_imag);
				else
					projector.project2Dmodel_premul(
						x, y,
						s_eulers[0], s_eulers[1],
						s_eulers[3], s_eulers[4],
						ref_real, ref_imag);

				const XFLOAT in_real = __ldg(&g_imgs_real[pixel]);
				const XFLOAT in_imag = __ldg(&g_imgs_imag[pixel]);
				const XFLOAT corr    = __ldg(&g_corr_img[pixel]);
				const XFLOAT ref2_corr = (ref_real * ref_real + ref_imag * ref_imag) * corr;

				for (unsigned itrans = 0; itrans < trans_num; itrans++)
				{
					XFLOAT shifted_real, shifted_imag;
					if (DATA3D)
						translatePixel(x, y, z, s_tx[itrans], s_ty[itrans], s_tz[itrans], in_real, in_imag, shifted_real, shifted_imag);
					else
						translatePixel(x, y, s_tx[itrans], s_ty[itrans], in_real, in_imag, shifted_real, shifted_imag);

					acc_s[itrans]  += (ref_real * shifted_real + ref_imag * shifted_imag) * corr;
					acc_cc[itrans] += ref2_corr;
				}
			}
		}

		const int lane = tid & 31;
		const int warp_id = tid >> 5;
		for (unsigned itrans = 0; itrans < trans_num; itrans++)
		{
			XFLOAT vs = acc_s[itrans];
			XFLOAT vc = acc_cc[itrans];
			#pragma unroll
			for (int offset = 16; offset > 0; offset >>= 1)
			{
				vs += __shfl_down_sync(0xffffffff, vs, offset);
				vc += __shfl_down_sync(0xffffffff, vc, offset);
			}
			if (lane == 0)
			{
				s_warp[itrans * NUM_WARPS + warp_id]    = vs;
				s_warp_cc[itrans * NUM_WARPS + warp_id] = vc;
			}
		}
		__syncthreads();

		if (tid < (int)trans_num)
		{
			XFLOAT sum_s = (XFLOAT)0.0;
			XFLOAT sum_c = (XFLOAT)0.0;
			#pragma unroll
			for (int w = 0; w < NUM_WARPS; w++)
			{
				sum_s += s_warp[tid * NUM_WARPS + w];
				sum_c += s_warp_cc[tid * NUM_WARPS + w];
			}
#ifdef ACC_DOUBLE_PRECISION
			g_diff2s[job_idx + tid] += -sum_s / sqrt(sum_c);
#else
			g_diff2s[job_idx + tid] += -sum_s / sqrtf(sum_c);
#endif
		}
	}
}

/*
 *   STANDALONE DEVICE REDUCTION & EXPONENTIATION KERNELS
 *   (Work identically under both default CUB and CUDA_FORCESTL=ON)
 */
template<typename T>
__device__ __forceinline__ T diff2_type_pos_max();

template<>
__device__ __forceinline__ float diff2_type_pos_max<float>() { return 3.402823466e+38f; }

template<>
__device__ __forceinline__ double diff2_type_pos_max<double>() { return 1.7976931348623157e+308; }

template<typename T>
__device__ __forceinline__ T diff2_type_neg_lowest();

template<>
__device__ __forceinline__ float diff2_type_neg_lowest<float>() { return -3.402823466e+38f; }

template<>
__device__ __forceinline__ double diff2_type_neg_lowest<double>() { return -1.7976931348623157e+308; }

template<typename T>
__global__ void cuda_kernel_reduce_min_1block(
		const T * __restrict__ d_in,
		T * __restrict__ d_out,
		int n)
{
	__shared__ T s_val[256];
	const int tid = threadIdx.x;
	T v = diff2_type_pos_max<T>();
	for (int i = tid; i < n; i += 256)
	{
		const T x = d_in[i];
		if (x < v)
			v = x;
	}
	s_val[tid] = v;
	__syncthreads();
	for (int s = 128; s > 0; s >>= 1)
	{
		if (tid < s)
		{
			const T o = s_val[tid + s];
			if (o < s_val[tid])
				s_val[tid] = o;
		}
		__syncthreads();
	}
	if (tid == 0)
		d_out[0] = (n > 0) ? s_val[0] : (T)0;
}

template<typename T>
__global__ void cuda_kernel_reduce_max_stage1(
		const T * __restrict__ d_in,
		T * __restrict__ d_block_max,
		size_t n)
{
	__shared__ T s_val[256];
	const int tid = threadIdx.x;
	const size_t stride = (size_t)gridDim.x * 256ULL;
	T v = diff2_type_neg_lowest<T>();
	for (size_t i = (size_t)blockIdx.x * 256ULL + (size_t)tid; i < n; i += stride)
	{
		const T x = d_in[i];
		if (x > v)
			v = x;
	}
	s_val[tid] = v;
	__syncthreads();
	for (int s = 128; s > 0; s >>= 1)
	{
		if (tid < s)
		{
			const T o = s_val[tid + s];
			if (o > s_val[tid])
				s_val[tid] = o;
		}
		__syncthreads();
	}
	if (tid == 0)
		d_block_max[blockIdx.x] = s_val[0];
}

template<typename T>
__global__ void cuda_kernel_reduce_max_1block(
		const T * __restrict__ d_in,
		T * __restrict__ d_out,
		size_t n)
{
	__shared__ T s_val[256];
	const int tid = threadIdx.x;
	T v = diff2_type_neg_lowest<T>();
	for (size_t i = (size_t)tid; i < n; i += 256ULL)
	{
		const T x = d_in[i];
		if (x > v)
			v = x;
	}
	s_val[tid] = v;
	__syncthreads();
	for (int s = 128; s > 0; s >>= 1)
	{
		if (tid < s)
		{
			const T o = s_val[tid + s];
			if (o > s_val[tid])
				s_val[tid] = o;
		}
		__syncthreads();
	}
	if (tid == 0)
		d_out[0] = s_val[0];
}

template<typename T>
__global__ void cuda_kernel_exponentiate_from_dmax(
		T * __restrict__ g_array,
		const T * __restrict__ d_max,
		T shift_const,
		size_t size)
{
	const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
	if (idx < size)
	{
		const T a = g_array[idx] + (shift_const - d_max[0]);
#ifdef ACC_DOUBLE_PRECISION
		if (a < (T)(-700.0))
			g_array[idx] = (T)0.0;
		else
			g_array[idx] = exp(a);
#else
		if (a < (T)(-88.0f))
			g_array[idx] = (T)0.0f;
		else
			g_array[idx] = expf(a);
#endif
	}
}

#ifdef RELION_CUDA_FLOAT2_TEX
/*
 * Multi-class layered 2D coarse squared-difference kernel.
 * Samples all active 2D classes from a single cudaTextureType2DLayered float2 texture,
 * overwrites g_Mweight[iorientclass * translation_num + itrans] = diff2 + half_highres_Xi2
 * (never += onto lowest()), and emits per-block minima to g_block_mins.
 * Grid: dim3((orientation_num + eulers_per_block - 1) / eulers_per_block, num_active_classes)
 * Block: block_sz (translation_num <= block_sz). Static shared memory <= 12 KiB (sm_75 safe).
 */
template<int block_sz, int eulers_per_block, int prefetch_fraction>
__global__ void cuda_kernel_diff2_coarse_2d_multiclass(
		const XFLOAT * __restrict__ g_eulers,
		const XFLOAT * __restrict__ trans_x,
		const XFLOAT * __restrict__ trans_y,
		const XFLOAT * __restrict__ g_real,
		const XFLOAT * __restrict__ g_imag,
		cudaTextureObject_t texLayered,
		int imgX,
		int imgY,
		int mdlInitY,
		int maxR,
		int maxR2_padded,
		XFLOAT padding_factor,
		const XFLOAT * __restrict__ g_corr,
		XFLOAT * __restrict__ g_Mweight,
		XFLOAT * __restrict__ g_block_mins,
		const int * __restrict__ d_active_classes,
		const unsigned long * __restrict__ d_base_iorientclasses,
		int base_class,
		unsigned long nr_coarse_orient,
		int orientation_num,
		int translation_num,
		int image_size,
		XFLOAT half_highres_Xi2)
{
	const int tid = threadIdx.x;
	const int iclass = d_active_classes[blockIdx.y];
	const int euler_base = blockIdx.x * eulers_per_block;
	const int valid_eulers = min(eulers_per_block, orientation_num - euler_base);

	constexpr int PREFETCH_PIXELS = block_sz / prefetch_fraction;
	constexpr int REF_STRIDE =
		(eulers_per_block > 1 && (eulers_per_block % 2 == 0))
		? (eulers_per_block + 1) : eulers_per_block;

	__shared__ XFLOAT s_eulers[eulers_per_block * 4];
	if (tid < eulers_per_block * 4)
	{
		const int e = tid >> 2;
		const int comp = tid & 3;
		if (e < valid_eulers)
		{
			const int src_comp = (comp < 2) ? comp : (comp + 1);
			s_eulers[tid] = g_eulers[(size_t)(euler_base + e) * 9ULL + (size_t)src_comp] * padding_factor;
		}
		else
		{
			s_eulers[tid] = (XFLOAT)0.0;
		}
	}

	__shared__ XFLOAT s_ref_real[PREFETCH_PIXELS * REF_STRIDE];
	__shared__ XFLOAT s_ref_imag[PREFETCH_PIXELS * REF_STRIDE];

	__shared__ XFLOAT s_real[block_sz];
	__shared__ XFLOAT s_imag[block_sz];
	__shared__ XFLOAT s_corr[block_sz];

	__shared__ int16_t s_x[PREFETCH_PIXELS];
	__shared__ int16_t s_y[PREFETCH_PIXELS];

	XFLOAT diff2s[eulers_per_block];
	#pragma unroll
	for (int e = 0; e < eulers_per_block; e++)
		diff2s[e] = (XFLOAT)0.0;

	const int t_idx = tid % translation_num;
	const int group_id = tid / translation_num;
	const int num_groups = block_sz / translation_num;

	const XFLOAT tx = trans_x[t_idx];
	const XFLOAT ty = trans_y[t_idx];

	const int p_local = tid / prefetch_fraction;
	const int p_lane  = tid % prefetch_fraction;
	const float mdlInitYf = (float)mdlInitY;

	for (int init_pixel = 0; init_pixel < image_size; init_pixel += PREFETCH_PIXELS)
	{
		__syncthreads();

		const int pix = init_pixel + p_local;
		if (pix < image_size)
		{
			int y = pix / imgX;
			int x = pix - y * imgX;
			if (y > maxR)
				y -= imgY;

			if (p_lane == 0)
			{
				s_x[p_local] = (int16_t)x;
				s_y[p_local] = (int16_t)y;
			}

			for (int i = p_lane; i < valid_eulers; i += prefetch_fraction)
			{
				XFLOAT xp = s_eulers[i * 4 + 0] * (XFLOAT)x + s_eulers[i * 4 + 1] * (XFLOAT)y;
				XFLOAT yp = s_eulers[i * 4 + 2] * (XFLOAT)x + s_eulers[i * 4 + 3] * (XFLOAT)y;
				int r2 = (int)(xp * xp + yp * yp);
				XFLOAT rr = (XFLOAT)0.0;
				XFLOAT ri = (XFLOAT)0.0;
				if (r2 <= maxR2_padded)
				{
					bool invers = (xp < (XFLOAT)0.0);
					if (invers)
					{
						xp = -xp;
						yp = -yp;
					}
					float2 v = ::tex2DLayered<float2>(texLayered, xp + 0.5f, yp - mdlInitYf + 0.5f, iclass);
					rr = v.x;
					ri = invers ? -v.y : v.y;
				}
				s_ref_real[REF_STRIDE * p_local + i] = rr;
				s_ref_imag[REF_STRIDE * p_local + i] = ri;
			}
		}

		const int block_offset = init_pixel % block_sz;
		if (block_offset == 0 && init_pixel + tid < image_size)
		{
			s_real[tid] = g_real[init_pixel + tid];
			s_imag[tid] = g_imag[init_pixel + tid];
			s_corr[tid] = g_corr[init_pixel + tid] * (XFLOAT)0.5;
		}

		__syncthreads();

		if (group_id < num_groups)
		{
			for (int i = group_id; i < PREFETCH_PIXELS; i += num_groups)
			{
				if ((init_pixel + i) >= image_size)
					break;

				const int x = (int)s_x[i];
				const int y = (int)s_y[i];
				const int s_idx = i + block_offset;
				const XFLOAT in_real = s_real[s_idx];
				const XFLOAT in_imag = s_imag[s_idx];
				const XFLOAT corr    = s_corr[s_idx];

				XFLOAT real, imag;
				translatePixel(x, y, tx, ty, in_real, in_imag, real, imag);

				#pragma unroll
				for (int j = 0; j < eulers_per_block; j++)
				{
					if (j < valid_eulers)
					{
						XFLOAT diff_real = s_ref_real[REF_STRIDE * i + j] - real;
						XFLOAT diff_imag = s_ref_imag[REF_STRIDE * i + j] - imag;
						diff2s[j] += (diff_real * diff_real + diff_imag * diff_imag) * corr;
					}
				}
			}
		}
	}

	const size_t class_orient_shift = (size_t)((long long)(iclass - base_class) * (long long)nr_coarse_orient);
	XFLOAT thread_min = diff2_type_pos_max<XFLOAT>();

	if (num_groups == 1)
	{
		if (tid < translation_num)
		{
			#pragma unroll
			for (int e = 0; e < eulers_per_block; e++)
			{
				if (e < valid_eulers)
				{
					const XFLOAT val = diff2s[e] + half_highres_Xi2;
					const size_t iorientclass = (size_t)d_base_iorientclasses[euler_base + e] + class_orient_shift;
					g_Mweight[iorientclass * (size_t)translation_num + (size_t)tid] = val;
					if (val < thread_min)
						thread_min = val;
				}
			}
		}
	}
	else
	{
		for (int e0 = 0; e0 < valid_eulers; e0 += 3)
		{
			__syncthreads();
			s_real[tid] = diff2s[e0];
			if (e0 + 1 < valid_eulers)
				s_imag[tid] = diff2s[e0 + 1];
			if (e0 + 2 < valid_eulers)
				s_corr[tid] = diff2s[e0 + 2];
			__syncthreads();

			for (int rem = num_groups; rem > 1; )
			{
				int half = (rem + 1) >> 1;
				int stride = half * translation_num;
				if (tid + stride < rem * translation_num)
				{
					s_real[tid] += s_real[tid + stride];
					if (e0 + 1 < valid_eulers)
						s_imag[tid] += s_imag[tid + stride];
					if (e0 + 2 < valid_eulers)
						s_corr[tid] += s_corr[tid + stride];
				}
				rem = half;
				__syncthreads();
			}

			if (tid < translation_num)
			{
				{
					const XFLOAT val = s_real[tid] + half_highres_Xi2;
					const size_t iorientclass = (size_t)d_base_iorientclasses[euler_base + e0] + class_orient_shift;
					g_Mweight[iorientclass * (size_t)translation_num + (size_t)tid] = val;
					if (val < thread_min)
						thread_min = val;
				}
				if (e0 + 1 < valid_eulers)
				{
					const XFLOAT val = s_imag[tid] + half_highres_Xi2;
					const size_t iorientclass = (size_t)d_base_iorientclasses[euler_base + e0 + 1] + class_orient_shift;
					g_Mweight[iorientclass * (size_t)translation_num + (size_t)tid] = val;
					if (val < thread_min)
						thread_min = val;
				}
				if (e0 + 2 < valid_eulers)
				{
					const XFLOAT val = s_corr[tid] + half_highres_Xi2;
					const size_t iorientclass = (size_t)d_base_iorientclasses[euler_base + e0 + 2] + class_orient_shift;
					g_Mweight[iorientclass * (size_t)translation_num + (size_t)tid] = val;
					if (val < thread_min)
						thread_min = val;
				}
			}
		}
	}

	// Block-wide min reduction reusing s_real[0..NUM_WARPS-1]
	__syncthreads();
	const int lane = tid & 31;
	const int warp_id = tid >> 5;
	constexpr int NUM_WARPS = block_sz / 32;
	#pragma unroll
	for (int offset = 16; offset > 0; offset >>= 1)
	{
		XFLOAT other = __shfl_down_sync(0xffffffffu, thread_min, offset);
		if (other < thread_min)
			thread_min = other;
	}
	if (lane == 0)
		s_real[warp_id] = thread_min;
	__syncthreads();
	if (warp_id == 0)
	{
		XFLOAT bmin = (lane < NUM_WARPS) ? s_real[lane] : diff2_type_pos_max<XFLOAT>();
		#pragma unroll
		for (int offset = 16; offset > 0; offset >>= 1)
		{
			XFLOAT other = __shfl_down_sync(0xffffffffu, bmin, offset);
			if (other < bmin)
				bmin = other;
		}
		if (lane == 0)
			g_block_mins[(size_t)blockIdx.y * (size_t)gridDim.x + (size_t)blockIdx.x] = bmin;
	}
}
#endif // RELION_CUDA_FLOAT2_TEX

/*
 * FD1 / H13-S4 / FD3 / H7 fine-pass shift precomputation & grouped fine diff2
 * (adapted from genisvalentin/relion relion-opt-v16, GPLv2).
 */
static __global__ void cuda_kernel_shift_images_2d(
		const XFLOAT * __restrict__ g_imgs_real,
		const XFLOAT * __restrict__ g_imgs_imag,
		const XFLOAT * __restrict__ trans_x,
		const XFLOAT * __restrict__ trans_y,
		XFLOAT *g_shifted,
		unsigned image_size,
		unsigned translation_num,
		int imgX, int imgY, int maxR)
{
	const unsigned pixel = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned itrans = blockIdx.y;
	if (pixel >= image_size || itrans >= translation_num)
		return;
	int x = (int)(pixel % imgX);
	int y = floorfracf(pixel, imgX);
	if (y > maxR)
	{
		if (y >= imgY - maxR)
			y = y - imgY;
		else
			x = maxR;
	}
	XFLOAT shifted_real, shifted_imag;
	const XFLOAT img_real = g_imgs_real[pixel], img_imag = g_imgs_imag[pixel];
	translatePixel(x, y, trans_x[itrans], trans_y[itrans], img_real, img_imag, shifted_real, shifted_imag);
	const size_t o = 2 * ((size_t)itrans * image_size + pixel);
	g_shifted[o] = shifted_real;
	g_shifted[o + 1] = shifted_imag;
}

#define H13_SHIFT_LIST_MAX 256
struct H13ShiftList { unsigned n; unsigned short t[H13_SHIFT_LIST_MAX]; };
static __global__ void cuda_kernel_shift_images_2d_list(
		const XFLOAT * __restrict__ g_imgs_real,
		const XFLOAT * __restrict__ g_imgs_imag,
		const XFLOAT * __restrict__ trans_x,
		const XFLOAT * __restrict__ trans_y,
		XFLOAT *g_shifted,
		unsigned image_size,
		const H13ShiftList list,
		int imgX, int imgY, int maxR)
{
	const unsigned pixel = blockIdx.x * blockDim.x + threadIdx.x;
	if (pixel >= image_size || blockIdx.y >= list.n)
		return;
	const unsigned itrans = list.t[blockIdx.y];
	int x = (int)(pixel % imgX);
	int y = floorfracf(pixel, imgX);
	if (y > maxR)
	{
		if (y >= imgY - maxR)
			y = y - imgY;
		else
			x = maxR;
	}
	XFLOAT shifted_real, shifted_imag;
	const XFLOAT img_real = g_imgs_real[pixel], img_imag = g_imgs_imag[pixel];
	translatePixel(x, y, trans_x[itrans], trans_y[itrans], img_real, img_imag, shifted_real, shifted_imag);
	const size_t o = 2 * ((size_t)itrans * image_size + pixel);
	g_shifted[o] = shifted_real;
	g_shifted[o + 1] = shifted_imag;
}

template<int block_sz, int chunk_sz, bool elidePassBarriers = false>
__global__ void cuda_kernel_diff2_fine_pre(
		XFLOAT *g_eulers,
		const XFLOAT * __restrict__ g_shifted,
		AccProjectorKernel projector,
		XFLOAT *g_corr_img,
		XFLOAT *g_diff2s,
		unsigned image_size,
		XFLOAT sum_init,
		unsigned long *d_rot_idx,
		unsigned long *d_trans_idx,
		unsigned long *d_job_idx,
		unsigned long *d_job_num)
{
	unsigned long bid = blockIdx.x;
	unsigned long tid = threadIdx.x;
	unsigned long pixel;
	XFLOAT ref_real, ref_imag, shifted_real, shifted_imag, diff_real, diff_imag;

	__shared__ XFLOAT s[block_sz * chunk_sz];
	__shared__ XFLOAT s_outs[chunk_sz];
	{
		unsigned trans_num = (unsigned)d_job_num[bid];
		for (unsigned itrans = 0; itrans < trans_num; itrans++)
			s[itrans * block_sz + tid] = (XFLOAT)0.0;
		unsigned long ix = d_rot_idx[d_job_idx[bid]];
		unsigned long iy;
		const unsigned long iy0 = d_trans_idx[d_job_idx[bid]];
		unsigned pass_num(ceilfracf(image_size, block_sz));

		for (unsigned pass = 0; pass < pass_num; pass++)
		{
			pixel = (pass * block_sz) + tid;
			if (pixel < image_size)
			{
				int x = (int)(pixel % projector.imgX);
				int y = floorfracf(pixel, projector.imgX);
				if (y > projector.maxR)
				{
					if (y >= projector.imgY - projector.maxR)
						y = y - projector.imgY;
					else
						x = projector.maxR;
				}
				projector.project3Dmodel(
					x, y,
					__ldg(&g_eulers[ix * 9]),     __ldg(&g_eulers[ix * 9 + 1]),
					__ldg(&g_eulers[ix * 9 + 3]), __ldg(&g_eulers[ix * 9 + 4]),
					__ldg(&g_eulers[ix * 9 + 6]), __ldg(&g_eulers[ix * 9 + 7]),
					ref_real, ref_imag);
				const XFLOAT corr_half = (XFLOAT)0.5 * __ldg(&g_corr_img[pixel]);
				for (unsigned itrans = 0; itrans < trans_num; itrans++)
				{
					iy = iy0 + itrans;
					const size_t o = 2 * ((size_t)iy * image_size + pixel);
					shifted_real = __ldg(&g_shifted[o]);
					shifted_imag = __ldg(&g_shifted[o + 1]);
					diff_real = ref_real - shifted_real;
					diff_imag = ref_imag - shifted_imag;
					s[itrans * block_sz + tid] += (diff_real * diff_real + diff_imag * diff_imag) * corr_half;
				}
			}
			if (!elidePassBarriers)
				__syncthreads();
		}
		if (elidePassBarriers)
			__syncthreads();
		for (int j = (block_sz / 2); j > 0; j /= 2)
		{
			if (tid < (unsigned long)j)
			{
				for (unsigned itrans = 0; itrans < trans_num; itrans++)
					s[itrans * block_sz + tid] += s[itrans * block_sz + tid + j];
			}
			__syncthreads();
		}
		if (tid < trans_num)
		{
			s_outs[tid] = s[tid * block_sz] + sum_init;
			iy = d_job_idx[bid] + tid;
			g_diff2s[iy] += s_outs[tid];
		}
	}
}

template<int block_sz, int chunk_sz, bool elidePassBarriers = false>
__global__ void __launch_bounds__(block_sz) cuda_kernel_diff2_fine_pre_g(
		const XFLOAT * __restrict__ g_eulers,
		const XFLOAT * __restrict__ g_shifted,
		AccProjectorKernel projector,
		const XFLOAT * __restrict__ g_corr_img,
		XFLOAT *g_diff2s,
		unsigned image_size,
		XFLOAT sum_init,
		const unsigned long * __restrict__ d_rot_idx,
		const unsigned long * __restrict__ d_trans_idx,
		const unsigned long * __restrict__ d_job_idx,
		const unsigned long * __restrict__ d_job_num)
{
	const unsigned bid = blockIdx.x;
	const unsigned tid = threadIdx.x;

	__shared__ XFLOAT s[block_sz * chunk_sz];
	__shared__ unsigned s_t[chunk_sz];

	const unsigned trans_num = (unsigned)d_job_num[bid];
	const unsigned long w0 = d_job_idx[bid];
	for (unsigned itrans = 0; itrans < trans_num; itrans++)
		s[itrans * block_sz + tid] = (XFLOAT)0.0;
	if (tid < trans_num)
		s_t[tid] = (unsigned)d_trans_idx[w0 + tid];
	const unsigned long ix = d_rot_idx[w0];
	__syncthreads();

	const unsigned pass_num = (image_size + block_sz - 1) / block_sz;
	for (unsigned pass = 0; pass < pass_num; pass++)
	{
		const unsigned pixel = pass * block_sz + tid;
		if (pixel < image_size)
		{
			int x = (int)(pixel % projector.imgX);
			int y = floorfracf(pixel, projector.imgX);
			if (y > projector.maxR)
			{
				if (y >= projector.imgY - projector.maxR)
					y = y - projector.imgY;
				else
					x = projector.maxR;
			}
			XFLOAT ref_real, ref_imag;
			projector.project3Dmodel(
				x, y,
				__ldg(&g_eulers[ix * 9]),     __ldg(&g_eulers[ix * 9 + 1]),
				__ldg(&g_eulers[ix * 9 + 3]), __ldg(&g_eulers[ix * 9 + 4]),
				__ldg(&g_eulers[ix * 9 + 6]), __ldg(&g_eulers[ix * 9 + 7]),
				ref_real, ref_imag);
			const XFLOAT corr_half = (XFLOAT)0.5 * __ldg(&g_corr_img[pixel]);
			for (unsigned itrans = 0; itrans < trans_num; itrans++)
			{
				const size_t o = 2 * ((size_t)s_t[itrans] * image_size + pixel);
				const XFLOAT shifted_real = __ldg(&g_shifted[o]);
				const XFLOAT shifted_imag = __ldg(&g_shifted[o + 1]);
				const XFLOAT diff_real = ref_real - shifted_real;
				const XFLOAT diff_imag = ref_imag - shifted_imag;
				s[itrans * block_sz + tid] += (diff_real * diff_real + diff_imag * diff_imag) * corr_half;
			}
		}
		if (!elidePassBarriers)
			__syncthreads();
	}
	if (elidePassBarriers)
		__syncthreads();
	for (int j = (block_sz / 2); j > 0; j /= 2)
	{
		if (tid < (unsigned)j)
			for (unsigned itrans = 0; itrans < trans_num; itrans++)
				s[itrans * block_sz + tid] += s[itrans * block_sz + tid + j];
		__syncthreads();
	}
	if (tid < trans_num)
		g_diff2s[w0 + tid] += s[tid * block_sz] + sum_init;
}

/*
 * ============================================================================
 * B2-2: High-throughput compact active-pixel shift & grouped fine diff2 v2
 * (Exact FP32 direct-form math, 100% compatible with diff2_fine_pre_g layout)
 * ============================================================================
 */
namespace fd2fine {

// Runtime mode: RELION_FD2_FINE
//   0 = legacy diff2_fine_pre_g
//   1 = B2-2 compact active-pixel shift + grouped fine diff2 v2 (default)
//   2 = live self-check vs legacy diff2_fine_pre_g
inline int mode()
{
#ifdef ACC_DOUBLE_PRECISION
	return 0;
#else
	static const int v = [] {
		const char *e = std::getenv("RELION_FD2_FINE");
		return (e != nullptr && *e != '\0') ? std::atoi(e) : 1;
	}();
	return v;
#endif
}

#ifndef ACC_DOUBLE_PRECISION

constexpr int kMaxGroupOrients = 8;
constexpr int kShiftTile = 4;

// Compact per-block task descriptor (72 bytes):
//   ng in [1..OG] orientations sharing the exact same nt in [1..TB] compact shifts.
struct FineGroupTask
{
	uint32_t rot_idx[kMaxGroupOrients];
	uint32_t out_base[kMaxGroupOrients];
	uint32_t shift_off;
	uint16_t ng;
	uint16_t nt;
};

struct LaunchStats
{
	size_t n_spans = 0;
	size_t n_groups = 0;
	size_t n_tasks = 0;
	int splitK = 1;
	int OG = 0;
	int TB = 0;
	unsigned act_n = 0;
};

// Reusable per-(device, stream) staging workspace for async H2D task metadata upload.
// Ring of kRing pinned host buffers + 1 device buffer per stream: race-free across
// concurrent classStreams and back-to-back async launches, with zero allocator leaks.
struct Workspace
{
	static constexpr int kRing = 4;

	struct StreamSlot
	{
		int dev = -1;
		cudaStream_t stream = nullptr;
		void *h_buf[kRing] = {};
		size_t h_cap[kRing] = {};
		cudaEvent_t ev[kRing] = {};
		bool ev_armed[kRing] = {};
		int ring_pos = 0;
		void *d_buf = nullptr;
		size_t d_cap = 0;
		CudaCustomAllocator::Alloc *d_alloc = nullptr;
	};

	CudaCustomAllocator *allocator = nullptr;
	std::vector<StreamSlot> slots;

	Workspace() = default;
	explicit Workspace(CudaCustomAllocator *alloc) : allocator(alloc) {}
	~Workspace() { release(); }
	Workspace(const Workspace &) = delete;
	Workspace &operator=(const Workspace &) = delete;

	void release()
	{
		int prev_dev = -1;
		cudaError_t err = cudaGetDevice(&prev_dev);
		if (err == cudaErrorCudartUnloading)
		{
			slots.clear();
			return;
		}
		if (err != cudaSuccess)
		{
			cudaGetLastError();
			prev_dev = -1;
		}
		for (auto &s : slots)
		{
			if (s.dev >= 0)
			{
				if (prev_dev != s.dev)
					cudaSetDevice(s.dev);
				for (int i = 0; i < kRing; i++)
				{
					if (s.ev_armed[i] && s.ev[i] != nullptr)
					{
						cudaEventSynchronize(s.ev[i]);
						s.ev_armed[i] = false;
					}
					if (s.ev[i])
					{
						cudaEventDestroy(s.ev[i]);
						s.ev[i] = nullptr;
					}
					if (s.h_buf[i])
					{
						cudaFreeHost(s.h_buf[i]);
						s.h_buf[i] = nullptr;
					}
					s.h_cap[i] = 0;
				}
				if (s.d_alloc != nullptr && allocator != nullptr)
				{
					if (s.stream != nullptr && s.stream != cudaStreamPerThread)
					{
						allocator->freeWhenReady(s.d_alloc, s.stream);
					}
					else
					{
						cudaDeviceSynchronize();
						allocator->free(s.d_alloc);
					}
					s.d_alloc = nullptr;
					s.d_buf = nullptr;
					s.d_cap = 0;
				}
				else if (s.d_buf)
				{
					cudaFree(s.d_buf);
					s.d_buf = nullptr;
					s.d_cap = 0;
				}
				if (prev_dev >= 0 && prev_dev != s.dev)
					cudaSetDevice(prev_dev);
			}
		}
		slots.clear();
		cudaGetLastError();
	}

	bool acquire(int dev, cudaStream_t stream, size_t need_bytes,
	             void *&h_out, void *&d_out, cudaEvent_t &ev_out, bool *&armed_out)
	{
		StreamSlot *found = nullptr;
		for (auto &s : slots)
		{
			if (s.dev == dev && s.stream == stream)
			{
				found = &s;
				break;
			}
		}
		if (found == nullptr)
		{
			if (slots.size() >= 32u)
			{
				StreamSlot &s = slots.front();
				if (s.dev >= 0)
				{
					int prev_dev = -1;
					const bool got_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
					if (!got_dev)
					{
						cudaGetLastError();
						prev_dev = -1;
					}
					if (prev_dev != s.dev)
						cudaSetDevice(s.dev);
					for (int i = 0; i < kRing; i++)
					{
						if (s.ev_armed[i] && s.ev[i] != nullptr)
						{
							cudaEventSynchronize(s.ev[i]);
							s.ev_armed[i] = false;
						}
						if (s.ev[i] != nullptr)
						{
							cudaEventDestroy(s.ev[i]);
							s.ev[i] = nullptr;
						}
						if (s.h_buf[i] != nullptr)
						{
							cudaFreeHost(s.h_buf[i]);
							s.h_buf[i] = nullptr;
						}
						s.h_cap[i] = 0;
					}
					if (s.d_alloc != nullptr && allocator != nullptr)
					{
						if (s.stream != nullptr && s.stream != cudaStreamPerThread)
						{
							allocator->freeWhenReady(s.d_alloc, s.stream);
						}
						else
						{
							cudaDeviceSynchronize();
							allocator->free(s.d_alloc);
						}
						s.d_alloc = nullptr;
						s.d_buf = nullptr;
						s.d_cap = 0;
					}
					else if (s.d_buf != nullptr)
					{
						cudaFree(s.d_buf);
						s.d_buf = nullptr;
						s.d_cap = 0;
					}
					if (prev_dev >= 0 && prev_dev != s.dev)
						cudaSetDevice(prev_dev);
					cudaGetLastError();
				}
				slots.erase(slots.begin());
			}
			slots.emplace_back();
			found = &slots.back();
			found->dev = dev;
			found->stream = stream;
		}
		StreamSlot &sb = *found;
		const int idx = sb.ring_pos & (kRing - 1);
		sb.ring_pos++;

		if (sb.ev_armed[idx] && sb.ev[idx] != nullptr)
		{
			if (cudaEventSynchronize(sb.ev[idx]) != cudaSuccess)
			{
				cudaGetLastError();
				return false;
			}
			sb.ev_armed[idx] = false;
		}
		if (sb.ev[idx] == nullptr)
		{
			if (cudaEventCreateWithFlags(&sb.ev[idx], cudaEventDisableTiming) != cudaSuccess)
			{
				cudaGetLastError();
				return false;
			}
		}
		const size_t alloc_bytes = (need_bytes + 4095u) & ~size_t(4095u);
		if (sb.h_cap[idx] < alloc_bytes)
		{
			const size_t h_grow = std::max<size_t>(alloc_bytes, std::max<size_t>((size_t)65536u, ((sb.h_cap[idx] * 3u) / 2u + 4095u) & ~size_t(4095u)));
			if (sb.h_buf[idx] != nullptr)
			{
				cudaFreeHost(sb.h_buf[idx]);
				sb.h_buf[idx] = nullptr;
				sb.h_cap[idx] = 0;
			}
			if (cudaHostAlloc(&sb.h_buf[idx], h_grow, cudaHostAllocDefault) == cudaSuccess)
			{
				sb.h_cap[idx] = h_grow;
			}
			else
			{
				cudaGetLastError();
				if (h_grow == alloc_bytes || cudaHostAlloc(&sb.h_buf[idx], alloc_bytes, cudaHostAllocDefault) != cudaSuccess)
				{
					cudaGetLastError();
					return false;
				}
				sb.h_cap[idx] = alloc_bytes;
			}
		}
		if (sb.d_cap < alloc_bytes)
		{
			// 1.5x geometric growth (min 64 KiB) eliminates repeated reallocations mid-iteration.
			const size_t d_grow = std::max<size_t>(alloc_bytes, std::max<size_t>((size_t)65536u, ((sb.d_cap * 3u) / 2u + 4095u) & ~size_t(4095u)));
			if (allocator != nullptr)
			{
				// Route through CudaCustomAllocator with stream-ordered freeWhenReady():
				// ZERO cudaStreamSynchronize() and ZERO raw cudaFree() mid-iteration!
				if (sb.d_alloc != nullptr)
				{
					allocator->freeWhenReady(sb.d_alloc, stream);
					sb.d_alloc = nullptr;
					sb.d_buf = nullptr;
					sb.d_cap = 0;
				}
				size_t granted = d_grow;
				CudaCustomAllocator::Alloc *new_a = allocator->tryAlloc(d_grow, 0);
				if (new_a == nullptr && d_grow > alloc_bytes)
				{
					granted = alloc_bytes;
					new_a = allocator->tryAlloc(alloc_bytes, 0);
				}
				if (new_a == nullptr)
				{
					granted = alloc_bytes;
					new_a = allocator->alloc(alloc_bytes, stream);
				}
				if (new_a == nullptr)
					return false;
				sb.d_alloc = new_a;
				sb.d_buf = new_a->getPtr();
				sb.d_cap = granted;
			}
			else
			{
				if (sb.d_buf != nullptr)
				{
					// Ensure any earlier kernel on this stream finished reading old d_buf before freeing.
					cudaStreamSynchronize(stream);
					cudaFree(sb.d_buf);
					sb.d_buf = nullptr;
					sb.d_cap = 0;
				}
				if (cudaMalloc(&sb.d_buf, d_grow) == cudaSuccess)
				{
					sb.d_cap = d_grow;
				}
				else
				{
					cudaGetLastError();
					if (d_grow == alloc_bytes || cudaMalloc(&sb.d_buf, alloc_bytes) != cudaSuccess)
					{
						cudaGetLastError();
						return false;
					}
					sb.d_cap = alloc_bytes;
				}
			}
		}
		h_out = sb.h_buf[idx];
		d_out = sb.d_buf;
		ev_out = sb.ev[idx];
		armed_out = &sb.ev_armed[idx];
		return true;
	}
};

inline Workspace &threadLocalWorkspace()
{
	thread_local Workspace ws;
	return ws;
}

inline int getSmCount(int dev)
{
	static std::atomic<int> cached[64] = {};
	if (dev >= 0 && dev < 64)
	{
		int v = cached[dev].load(std::memory_order_relaxed);
		if (v > 0)
			return v;
		int sm = 0;
		if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0)
		{
			cached[dev].store(sm, std::memory_order_relaxed);
			return sm;
		}
	}
	int sm = 0;
	if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0)
		return sm;
	return 64;
}

// Build compact active shift ID list + inverse map orig_to_compact[0..translation_num-1].
// Returns sl_n (number of distinct referenced translations).
inline unsigned buildCompactShiftMap(
	const unsigned long *h_trans_idx,
	size_t total_weights,
	size_t translation_num,
	std::vector<uint16_t> &h_shift_ids,
	std::vector<uint16_t> &h_orig_to_compact)
{
	if (translation_num >= 0xFFFEu)
	{
		h_shift_ids.clear();
		h_orig_to_compact.clear();
		return 0u;
	}
	h_orig_to_compact.assign(translation_num, (uint16_t)0xFFFFu);
	h_shift_ids.clear();
	for (size_t w = 0; w < total_weights; w++)
	{
		const size_t t = (size_t)h_trans_idx[w];
		if (t < translation_num)
			h_orig_to_compact[t] = 1u;
	}
	unsigned sl_n = 0;
	for (size_t t = 0; t < translation_num; t++)
	{
		if (h_orig_to_compact[t] == 1u)
		{
			h_orig_to_compact[t] = (uint16_t)sl_n;
			h_shift_ids.push_back((uint16_t)t);
			sl_n++;
		}
	}
	return sl_n;
}

// Premultiplied branch-free 3D trilinear projection matching AccProjectorKernel::project3Dmodel
// across PROJECTOR_NO_TEXTURES, RELION_CUDA_FLOAT2_TEX, and dual tex3D<float> builds.
__device__ __forceinline__ void project3D_premul_bf(
	const AccProjectorKernel &pk,
	float fx, float fy,
	float e0, float e1, float e3, float e4, float e6, float e7,
	float offY, float offZ,
	float &real, float &imag)
{
	float xp = __fmaf_rn(e0, fx, __fmul_rn(e1, fy));
	float yp = __fmaf_rn(e3, fx, __fmul_rn(e4, fy));
	float zp = __fmaf_rn(e6, fx, __fmul_rn(e7, fy));
#ifdef PROJECTOR_NO_TEXTURES
	pk.sample3D(xp, yp, zp, real, imag);
#else
	int r2 = (int)__fmaf_rn(zp, zp, __fmaf_rn(yp, yp, __fmul_rn(xp, xp)));
	if (r2 <= pk.maxR2_padded)
	{
		const float sgn = (xp < 0.0f) ? -1.0f : 1.0f;
		const float tx = __fmaf_rn(xp, sgn, 0.5f);
		const float ty = __fmaf_rn(yp, sgn, offY);
		const float tz = __fmaf_rn(zp, sgn, offZ);
#ifdef RELION_CUDA_FLOAT2_TEX
		const float2 v = tex3D<float2>(pk.mdlComplex, tx, ty, tz);
		real = v.x;
		imag = sgn * v.y;
#else
		real = tex3D<float>(pk.mdlReal, tx, ty, tz);
		imag = sgn * tex3D<float>(pk.mdlImag, tx, ty, tz);
#endif
	}
	else
	{
		real = 0.0f;
		imag = 0.0f;
	}
#endif
}

#endif // !ACC_DOUBLE_PRECISION
} // namespace fd2fine

#ifndef ACC_DOUBLE_PRECISION

// Compact active-pixel 2D Fourier shift kernel:
//   - Shifts ONLY sl_n active translation indices d_shift_ids[0..sl_n-1] (or 0..sl_n-1 if null)
//   - Processes ONLY act_n active pixels g_act[0..act_n-1] (or 0..image_size-1 if null)
//   - Writes coalesced packed float2 g_shifted[s * act_n + ap]
//   - Optionally precomputes g_pxy[ap] = (float(x), float(y)) and g_corr_half_act[ap] = 0.5*g_corr_img[p]
static __global__ void __launch_bounds__(128) cuda_kernel_shift_images_2d_compact_act(
	const float * __restrict__ g_imgs_real,
	const float * __restrict__ g_imgs_imag,
	const float * __restrict__ trans_x,
	const float * __restrict__ trans_y,
	const uint16_t * __restrict__ d_shift_ids,
	const unsigned * __restrict__ g_act,
	const float * __restrict__ g_corr_img,
	float2 * __restrict__ g_shifted,
	float2 * __restrict__ g_pxy,
	float * __restrict__ g_corr_half_act,
	unsigned act_n,
	unsigned sl_n,
	int imgX, int imgY, int maxR)
{
	constexpr unsigned S_TILE = fd2fine::kShiftTile;
	__shared__ float2 s_t[S_TILE];

	const unsigned s0 = blockIdx.y * S_TILE;
	const unsigned s_cnt = (s0 < sl_n) ? min(S_TILE, sl_n - s0) : 0u;
	if (threadIdx.x < s_cnt)
	{
		const unsigned itrans = (d_shift_ids != nullptr)
			? (unsigned)d_shift_ids[s0 + threadIdx.x]
			: (s0 + threadIdx.x);
		s_t[threadIdx.x] = make_float2(trans_x[itrans], trans_y[itrans]);
	}
	__syncthreads();

	const unsigned ap = blockIdx.x * blockDim.x + threadIdx.x;
	if (ap >= act_n || s_cnt == 0u)
		return;

	const unsigned p = (g_act != nullptr) ? g_act[ap] : ap;
	int x = (int)(p % (unsigned)imgX);
	int y = (int)(p / (unsigned)imgX);
	if (y > maxR)
	{
		if (y >= imgY - maxR)
			y -= imgY;
		else
			x = maxR;
	}

	if (blockIdx.y == 0u)
	{
		if (g_pxy != nullptr)
			g_pxy[ap] = make_float2((float)x, (float)y);
		if (g_corr_img != nullptr && g_corr_half_act != nullptr)
			g_corr_half_act[ap] = 0.5f * g_corr_img[p];
	}

	const float img_real = g_imgs_real[p];
	const float img_imag = g_imgs_imag[p];

	#pragma unroll
	for (unsigned k = 0; k < S_TILE; k++)
	{
		if (k < s_cnt)
		{
			float sh_real, sh_imag;
			translatePixel(x, y, s_t[k].x, s_t[k].y, img_real, img_imag, sh_real, sh_imag);
			g_shifted[(size_t)(s0 + k) * (size_t)act_n + (size_t)ap] = make_float2(sh_real, sh_imag);
		}
	}
}

// High-throughput fine diff2 v2 — pure register pixel-parallel kernel (TWARPS == 1, TB = TW in {4, 8}).
// ZERO shared memory RMW and ZERO __syncthreads() in the pixel loop!
template<int OG, int TW, int BLOCK_SZ = 128>
__global__ void __launch_bounds__(BLOCK_SZ) cuda_kernel_diff2_fine_v2(
	const float * __restrict__ g_eulers,
	const float2 * __restrict__ g_shifted,
	AccProjectorKernel projector,
	const float * __restrict__ g_corr_img,
	const unsigned * __restrict__ g_act,
	const float2 * __restrict__ g_pxy,
	const float * __restrict__ g_corr_half_act,
	float * __restrict__ g_diff2s,
	const fd2fine::FineGroupTask * __restrict__ d_tasks,
	const uint16_t * __restrict__ d_task_shifts,
	unsigned act_n,
	float sum_init,
	unsigned swizzle_w = 0u)
{
	static_assert(BLOCK_SZ % 32 == 0, "BLOCK_SZ must be a multiple of 32");
	constexpr int NWARPS = BLOCK_SZ / 32;

	__shared__ float s_e[OG][6];
	__shared__ uint32_t s_out_base[OG];
	__shared__ uint16_t s_shift[TW];
	__shared__ float s_red[NWARPS][OG * TW];

	const unsigned tid = threadIdx.x;
	unsigned task_id = blockIdx.x;
	unsigned k_slice = blockIdx.y;
	if (swizzle_w > 0u && gridDim.y > 1u && gridDim.x > swizzle_w)
	{
		const unsigned bid = blockIdx.y * gridDim.x + blockIdx.x;
		const unsigned tile_sz = swizzle_w * gridDim.y;
		const unsigned tile = bid / tile_sz;
		const unsigned t_base = tile * swizzle_w;
		const unsigned w_cur = min(swizzle_w, gridDim.x - t_base);
		const unsigned rem = bid - tile * tile_sz;
		k_slice = rem / w_cur;
		task_id = t_base + (rem - k_slice * w_cur);
	}
	const fd2fine::FineGroupTask &task = d_tasks[task_id];
	const int ng = (int)task.ng;
	const int nt = (int)task.nt;
	const uint32_t shift_off = task.shift_off;
	const float pad = projector.padding_factor;

	if ((int)tid < ng * 6)
	{
		const int o = (int)tid / 6;
		const int k = (int)tid % 6;
		const int kk = (k >> 1) * 3 + (k & 1); // e0,e1,e3,e4,e6,e7
		s_e[o][k] = g_eulers[(size_t)task.rot_idx[o] * 9u + (size_t)kk] * pad;
	}
	if ((int)tid < ng)
		s_out_base[tid] = task.out_base[tid];
	if ((int)tid < nt)
		s_shift[tid] = d_task_shifts[shift_off + tid];
	__syncthreads();

	const unsigned pix_per_split = (act_n + gridDim.y - 1u) / gridDim.y;
	const unsigned p_beg = k_slice * pix_per_split;
	const unsigned p_end = min(act_n, p_beg + pix_per_split);

	float acc[OG][TW];
	#pragma unroll
	for (int o = 0; o < OG; o++)
		#pragma unroll
		for (int t = 0; t < TW; t++)
			acc[o][t] = 0.0f;

	const float offY = 0.5f - (float)projector.mdlInitY;
	const float offZ = 0.5f - (float)projector.mdlInitZ;
	const int imgX = projector.imgX;
	const int imgY = projector.imgY;
	const int maxR = projector.maxR;

	for (unsigned ap = p_beg + tid; ap < p_end; ap += BLOCK_SZ)
	{
		float fx, fy, corr_half;
		unsigned p_cached = ap;
		bool p_loaded = false;
		if (g_pxy != nullptr)
		{
			const float2 xy = __ldg(&g_pxy[ap]);
			fx = xy.x;
			fy = xy.y;
		}
		else
		{
			p_cached = (g_act != nullptr) ? __ldg(&g_act[ap]) : ap;
			p_loaded = true;
			int x = (int)(p_cached % (unsigned)imgX);
			int y = (int)(p_cached / (unsigned)imgX);
			if (y > maxR)
			{
				if (y >= imgY - maxR)
					y -= imgY;
				else
					x = maxR;
			}
			fx = (float)x;
			fy = (float)y;
		}

		if (g_corr_half_act != nullptr)
		{
			corr_half = __ldg(&g_corr_half_act[ap]);
		}
		else
		{
			if (!p_loaded)
				p_cached = (g_act != nullptr) ? __ldg(&g_act[ap]) : ap;
			corr_half = 0.5f * __ldg(&g_corr_img[p_cached]);
		}
		const float sc = sqrtf(corr_half);

		if (TW < OG)
		{
			// Preload TW compact shifts (fewer regs than OG refs, e.g. OG=8, TW=4 -> 8 regs vs 16 regs)
			float2 sh_arr[TW];
			#pragma unroll
			for (int t = 0; t < TW; t++)
			{
				if (t < nt)
				{
					const size_t s = (size_t)s_shift[t];
					const float2 sh = __ldg(&g_shifted[s * (size_t)act_n + (size_t)ap]);
					sh_arr[t] = make_float2(sh.x * sc, sh.y * sc);
				}
			}
			#pragma unroll
			for (int o = 0; o < OG; o++)
			{
				if (o < ng)
				{
					float rr, ri;
					fd2fine::project3D_premul_bf(
						projector, fx, fy,
						s_e[o][0], s_e[o][1], s_e[o][2], s_e[o][3], s_e[o][4], s_e[o][5],
						offY, offZ, rr, ri);
					const float rrs = rr * sc;
					const float ris = ri * sc;
					#pragma unroll
					for (int t = 0; t < TW; t++)
					{
						if (t < nt)
						{
							const float dr = rrs - sh_arr[t].x;
							const float di = ris - sh_arr[t].y;
							acc[o][t] = fmaf(dr, dr, acc[o][t]);
							acc[o][t] = fmaf(di, di, acc[o][t]);
						}
					}
				}
			}
		}
		else
		{
			float2 ref[OG];
			#pragma unroll
			for (int o = 0; o < OG; o++)
			{
				if (o < ng)
				{
					float rr, ri;
					fd2fine::project3D_premul_bf(
						projector, fx, fy,
						s_e[o][0], s_e[o][1], s_e[o][2], s_e[o][3], s_e[o][4], s_e[o][5],
						offY, offZ, rr, ri);
					ref[o] = make_float2(rr * sc, ri * sc);
				}
			}

			#pragma unroll
			for (int t = 0; t < TW; t++)
			{
				if (t < nt)
				{
					const size_t s = (size_t)s_shift[t];
					const float2 sh = __ldg(&g_shifted[s * (size_t)act_n + (size_t)ap]);
					const float sr = sh.x * sc;
					const float si = sh.y * sc;
					#pragma unroll
					for (int o = 0; o < OG; o++)
					{
						if (o < ng)
						{
							const float dr = ref[o].x - sr;
							const float di = ref[o].y - si;
							acc[o][t] = fmaf(dr, dr, acc[o][t]);
							acc[o][t] = fmaf(di, di, acc[o][t]);
						}
					}
				}
			}
		}
	}

	const int lane = (int)(tid & 31u);
	const int warp = (int)(tid >> 5);
	#pragma unroll
	for (int o = 0; o < OG; o++)
	{
		if (o < ng)
		{
			#pragma unroll
			for (int t = 0; t < TW; t++)
			{
				if (t < nt)
				{
					float v = acc[o][t];
					#pragma unroll
					for (int off = 16; off > 0; off >>= 1)
						v += __shfl_down_sync(0xffffffffu, v, off);
					if (lane == 0)
						s_red[warp][o * TW + t] = v;
				}
			}
		}
	}
	__syncthreads();

	const int total_out = ng * nt;
	if ((int)tid < total_out)
	{
		const int o = (int)tid / nt;
		const int t = (int)tid % nt;
		float sum = 0.0f;
		#pragma unroll
		for (int w = 0; w < NWARPS; w++)
			sum += s_red[w][o * TW + t];
		const size_t out_idx = (size_t)s_out_base[o] + (size_t)t;
		if (gridDim.y == 1u)
		{
			g_diff2s[out_idx] += sum + sum_init;
		}
		else if (k_slice == 0u)
		{
			atomicAdd(&g_diff2s[out_idx], sum + sum_init);
		}
		else if (p_beg < p_end)
		{
			atomicAdd(&g_diff2s[out_idx], sum);
		}
	}
}

// High-throughput fine diff2 v2 — shared-ref warp-tiled kernel for wide shift chunks
// (TWARPS in {2, 4}, TB = TWARPS * TW in {16, 32}): projects each orientation ONCE per pixel
// across all TB shifts while accumulating acc[OG][TW] purely in registers!
template<int OG, int TW, int TWARPS, int BLOCK_SZ = 128>
__global__ void __launch_bounds__(BLOCK_SZ) cuda_kernel_diff2_fine_v2_tiled(
	const float * __restrict__ g_eulers,
	const float2 * __restrict__ g_shifted,
	AccProjectorKernel projector,
	const float * __restrict__ g_corr_img,
	const unsigned * __restrict__ g_act,
	const float2 * __restrict__ g_pxy,
	const float * __restrict__ g_corr_half_act,
	float * __restrict__ g_diff2s,
	const fd2fine::FineGroupTask * __restrict__ d_tasks,
	const uint16_t * __restrict__ d_task_shifts,
	unsigned act_n,
	float sum_init,
	unsigned swizzle_w = 0u)
{
	static_assert(BLOCK_SZ == 128, "tiled kernel requires BLOCK_SZ == 128");
	static_assert(TWARPS == 2 || TWARPS == 4, "TWARPS must be 2 or 4");
	constexpr int NWARPS = BLOCK_SZ / 32;       // 4
	constexpr int PWARPS = NWARPS / TWARPS;     // 2 or 1
	constexpr int TB = TWARPS * TW;             // 16 or 32
	constexpr int PC = 64;                      // pixels per tile (64 == BLOCK_SZ / 2)
	constexpr int REPS = PC / (PWARPS * 32);    // 1 (TWARPS=2) or 2 (TWARPS=4)
	constexpr int REF_STRIDE = OG + 1;          // 5 or 9 -> 0-conflict float2 LDS

	__shared__ float s_e[OG][6];
	__shared__ uint32_t s_out_base[OG];
	__shared__ uint16_t s_shift[TB];
	__shared__ float s_sc[PC];
	__shared__ float2 s_ref[PC * REF_STRIDE];   // aliased with s_red after main loop

	const unsigned tid = threadIdx.x;
	unsigned task_id = blockIdx.x;
	unsigned k_slice = blockIdx.y;
	if (swizzle_w > 0u && gridDim.y > 1u && gridDim.x > swizzle_w)
	{
		const unsigned bid = blockIdx.y * gridDim.x + blockIdx.x;
		const unsigned tile_sz = swizzle_w * gridDim.y;
		const unsigned tile = bid / tile_sz;
		const unsigned t_base = tile * swizzle_w;
		const unsigned w_cur = min(swizzle_w, gridDim.x - t_base);
		const unsigned rem = bid - tile * tile_sz;
		k_slice = rem / w_cur;
		task_id = t_base + (rem - k_slice * w_cur);
	}
	const fd2fine::FineGroupTask &task = d_tasks[task_id];
	const int ng = (int)task.ng;
	const int nt = (int)task.nt;
	const uint32_t shift_off = task.shift_off;
	const float pad = projector.padding_factor;

	if ((int)tid < ng * 6)
	{
		const int o = (int)tid / 6;
		const int k = (int)tid % 6;
		const int kk = (k >> 1) * 3 + (k & 1);
		s_e[o][k] = g_eulers[(size_t)task.rot_idx[o] * 9u + (size_t)kk] * pad;
	}
	if ((int)tid < ng)
		s_out_base[tid] = task.out_base[tid];
	if ((int)tid < nt)
		s_shift[tid] = d_task_shifts[shift_off + tid];
	__syncthreads();

	const unsigned pix_per_split = (act_n + gridDim.y - 1u) / gridDim.y;
	const unsigned p_beg = k_slice * pix_per_split;
	const unsigned p_end = min(act_n, p_beg + pix_per_split);

	const int lane = (int)(tid & 31u);
	const int warp = (int)(tid >> 5);
	const int tw_id = warp / PWARPS;
	const int pw_id = warp % PWARPS;
	const int t0 = tw_id * TW;
	const int nt_warp = max(0, min(TW, nt - t0));

	float acc[OG][TW];
	#pragma unroll
	for (int o = 0; o < OG; o++)
		#pragma unroll
		for (int t = 0; t < TW; t++)
			acc[o][t] = 0.0f;

	const float offY = 0.5f - (float)projector.mdlInitY;
	const float offZ = 0.5f - (float)projector.mdlInitZ;
	const int imgX = projector.imgX;
	const int imgY = projector.imgY;
	const int maxR = projector.maxR;

	const int pl_proj = (int)(tid & 63u);
	const int o_half = (int)(tid >> 6);

	for (unsigned pc = p_beg; pc < p_end; pc += PC)
	{
		// 1. Cooperative projection: 128 threads project PC=64 pixels x ng orientations
		const unsigned ap_proj = pc + (unsigned)pl_proj;
		if (ap_proj < p_end)
		{
			float fx, fy, corr_half;
			unsigned p_cached = ap_proj;
			bool p_loaded = false;
			if (g_pxy != nullptr)
			{
				const float2 xy = __ldg(&g_pxy[ap_proj]);
				fx = xy.x;
				fy = xy.y;
			}
			else
			{
				p_cached = (g_act != nullptr) ? __ldg(&g_act[ap_proj]) : ap_proj;
				p_loaded = true;
				int x = (int)(p_cached % (unsigned)imgX);
				int y = (int)(p_cached / (unsigned)imgX);
				if (y > maxR)
				{
					if (y >= imgY - maxR)
						y -= imgY;
					else
						x = maxR;
				}
				fx = (float)x;
				fy = (float)y;
			}
			if (g_corr_half_act != nullptr)
			{
				corr_half = __ldg(&g_corr_half_act[ap_proj]);
			}
			else
			{
				if (!p_loaded)
					p_cached = (g_act != nullptr) ? __ldg(&g_act[ap_proj]) : ap_proj;
				corr_half = 0.5f * __ldg(&g_corr_img[p_cached]);
			}
			const float sc = sqrtf(corr_half);
			if (o_half == 0)
				s_sc[pl_proj] = sc;

			#pragma unroll
			for (int o = o_half; o < OG; o += 2)
			{
				if (o < ng)
				{
					float rr, ri;
					fd2fine::project3D_premul_bf(
						projector, fx, fy,
						s_e[o][0], s_e[o][1], s_e[o][2], s_e[o][3], s_e[o][4], s_e[o][5],
						offY, offZ, rr, ri);
					s_ref[pl_proj * REF_STRIDE + o] = make_float2(rr * sc, ri * sc);
				}
			}
		}
		__syncthreads();

		// 2. Register-accumulated FMA phase: each warp handles TW shifts across PC/PWARPS pixels
		if (nt_warp > 0)
		{
			#pragma unroll
			for (int rep = 0; rep < REPS; rep++)
			{
				const int pl = (pw_id * REPS + rep) * 32 + lane;
				const unsigned ap = pc + (unsigned)pl;
				if (ap < p_end)
				{
					const float sc = s_sc[pl];
					if (OG < TW)
					{
						// OG=4 < TW=8: holding ref[4] uses 8 regs vs 16 regs for sh_arr[8] -> 64 regs (67% occ)
						float2 ref[OG];
						#pragma unroll
						for (int o = 0; o < OG; o++)
						{
							if (o < ng)
								ref[o] = s_ref[pl * REF_STRIDE + o];
						}
						#pragma unroll
						for (int t = 0; t < TW; t++)
						{
							if (t < nt_warp)
							{
								const size_t s = (size_t)s_shift[t0 + t];
								const float2 sh = __ldg(&g_shifted[s * (size_t)act_n + (size_t)ap]);
								const float sr = sh.x * sc;
								const float si = sh.y * sc;
								#pragma unroll
								for (int o = 0; o < OG; o++)
								{
									if (o < ng)
									{
										const float dr = ref[o].x - sr;
										const float di = ref[o].y - si;
										acc[o][t] = fmaf(dr, dr, acc[o][t]);
										acc[o][t] = fmaf(di, di, acc[o][t]);
									}
								}
							}
						}
					}
					else
					{
						// OG=8 == TW=8: pipeline all TW compact float2 shift loads back-to-back, then stream s_ref per o
						float2 sh_arr[TW];
						#pragma unroll
						for (int t = 0; t < TW; t++)
						{
							if (t < nt_warp)
							{
								const size_t s = (size_t)s_shift[t0 + t];
								const float2 sh = __ldg(&g_shifted[s * (size_t)act_n + (size_t)ap]);
								sh_arr[t] = make_float2(sh.x * sc, sh.y * sc);
							}
						}
						#pragma unroll
						for (int o = 0; o < OG; o++)
						{
							if (o < ng)
							{
								const float2 r = s_ref[pl * REF_STRIDE + o];
								#pragma unroll
								for (int t = 0; t < TW; t++)
								{
									if (t < nt_warp)
									{
										const float dr = r.x - sh_arr[t].x;
										const float di = r.y - sh_arr[t].y;
										acc[o][t] = fmaf(dr, dr, acc[o][t]);
										acc[o][t] = fmaf(di, di, acc[o][t]);
									}
								}
							}
						}
					}
				}
			}
		}
		__syncthreads();
	}

	// 3. Reduction & output write
	if (PWARPS == 1)
	{
		// Each warp owns a disjoint slice of shifts [t0 .. t0 + nt_warp - 1]: pure warp-shuffle!
		if (nt_warp > 0)
		{
			#pragma unroll
			for (int o = 0; o < OG; o++)
			{
				if (o < ng)
				{
					#pragma unroll
					for (int t = 0; t < TW; t++)
					{
						if (t < nt_warp)
						{
							float v = acc[o][t];
							#pragma unroll
							for (int off = 16; off > 0; off >>= 1)
								v += __shfl_down_sync(0xffffffffu, v, off);
							if (lane == 0)
							{
								const size_t out_idx = (size_t)s_out_base[o] + (size_t)(t0 + t);
								if (gridDim.y == 1u)
									g_diff2s[out_idx] += v + sum_init;
								else if (k_slice == 0u)
									atomicAdd(&g_diff2s[out_idx], v + sum_init);
								else if (p_beg < p_end)
									atomicAdd(&g_diff2s[out_idx], v);
							}
						}
					}
				}
			}
		}
	}
	else
	{
		// Alias s_ref (dead after main loop's trailing __syncthreads) as [PWARPS][TB * OG] reduction buffer.
		float *s_red = reinterpret_cast<float *>(s_ref);
		if (nt_warp > 0)
		{
			#pragma unroll
			for (int o = 0; o < OG; o++)
			{
				if (o < ng)
				{
					#pragma unroll
					for (int t = 0; t < TW; t++)
					{
						if (t < nt_warp)
						{
							float v = acc[o][t];
							#pragma unroll
							for (int off = 16; off > 0; off >>= 1)
								v += __shfl_down_sync(0xffffffffu, v, off);
							if (lane == 0)
								s_red[(pw_id * OG + o) * TB + (t0 + t)] = v;
						}
					}
				}
			}
		}
		__syncthreads();

		const int total_out = ng * nt;
		for (int idx = (int)tid; idx < total_out; idx += BLOCK_SZ)
		{
			const int o = idx / nt;
			const int t = idx % nt;
			float sum = 0.0f;
			#pragma unroll
			for (int pw = 0; pw < PWARPS; pw++)
				sum += s_red[(pw * OG + o) * TB + t];
			const size_t out_idx = (size_t)s_out_base[o] + (size_t)t;
			if (gridDim.y == 1u)
				g_diff2s[out_idx] += sum + sum_init;
			else if (k_slice == 0u)
				atomicAdd(&g_diff2s[out_idx], sum + sum_init);
			else if (p_beg < p_end)
				atomicAdd(&g_diff2s[out_idx], sum);
		}
	}
}

namespace fd2fine {

inline cudaError_t launchShiftImages2DCompactAct(
	const float *d_imgs_real,
	const float *d_imgs_imag,
	const float *d_trans_x,
	const float *d_trans_y,
	const uint16_t *d_shift_ids,
	const unsigned *d_act,
	const float *d_corr_img,
	float2 *d_shifted,
	float2 *d_pxy,
	float *d_corr_half_act,
	unsigned image_size,
	unsigned act_n,
	unsigned sl_n,
	int imgX, int imgY, int maxR,
	cudaStream_t stream)
{
	const unsigned n_pix = (d_act != nullptr) ? act_n : image_size;
	if (n_pix == 0u || sl_n == 0u)
		return cudaSuccess;
	const dim3 grid((n_pix + 127u) / 128u, (sl_n + (unsigned)kShiftTile - 1u) / (unsigned)kShiftTile);
	cuda_kernel_shift_images_2d_compact_act<<<grid, 128, 0, stream>>>(
		d_imgs_real, d_imgs_imag, d_trans_x, d_trans_y,
		d_shift_ids, d_act, d_corr_img,
		d_shifted, d_pxy, d_corr_half_act,
		n_pix, sl_n, imgX, imgY, maxR);
	return cudaGetLastError();
}

// Host launcher for B2-2 grouped fine diff2 v2 (ready for acc_helper_functions_impl.h).
// Returns true if executed on GPU via B2-2 v2; returns false if caller should fall back to legacy path
// (e.g. do_CC == true, 2D reference, null compact shifted buffer, or invalid indices).
inline bool launchDiff2FineV2(
	const AccProjectorKernel &projector,
	const float *d_eulers,
	const float2 *d_shifted_compact,
	const float *d_corr_img,
	const unsigned *d_act,
	const float2 *d_pxy,
	const float *d_corr_half_act,
	float *d_diff2s,
	unsigned image_size,
	unsigned act_n,
	float sum_init,
	const unsigned long *h_rot_idx,
	const unsigned long *h_trans_idx,
	const unsigned long *h_job_idx,
	const unsigned long *h_job_num,
	size_t job_num_count,
	const uint16_t *h_orig_to_compact,
	size_t translation_num,
	bool do_CC,
	cudaStream_t stream,
	Workspace *ws = nullptr,
	LaunchStats *stats_out = nullptr)
{
	if (do_CC || projector.mdlZ == 0 || d_shifted_compact == nullptr ||
	    d_eulers == nullptr || d_diff2s == nullptr ||
	    h_rot_idx == nullptr || h_trans_idx == nullptr ||
	    h_job_idx == nullptr || h_job_num == nullptr)
		return false;

	if (d_corr_half_act == nullptr && d_corr_img == nullptr)
		return false;

	const unsigned n_pix = (d_act != nullptr) ? act_n : image_size;
	if (job_num_count == 0)
	{
		if (stats_out) *stats_out = LaunchStats{};
		return true;
	}

	// Step 1: Merge consecutive jobs sharing the same rot_idx & contiguous output range.
	// If h_orig_to_compact marks out-of-chunk translations with 0xFFFEu (chunked T > 256 STA mode),
	// emit maximal contiguous sub-runs belonging to the current shift chunk.
	struct OrientSpan
	{
		uint32_t rot;
		uint32_t w_start;
		uint32_t w_len;
	};
	std::vector<OrientSpan> spans;
	spans.reserve(job_num_count);
	for (size_t j = 0; j < job_num_count; j++)
	{
		const unsigned long cnt = h_job_num[j];
		if (cnt == 0)
			continue;
		const unsigned long w0 = h_job_idx[j];
		const unsigned long rot = h_rot_idx[w0];
		if (w0 + cnt > (unsigned long)UINT32_MAX || rot > (unsigned long)UINT32_MAX)
			return false;
		if (h_orig_to_compact == nullptr)
		{
			if (!spans.empty() &&
			    spans.back().rot == (uint32_t)rot &&
			    (unsigned long)spans.back().w_start + (unsigned long)spans.back().w_len == w0)
			{
				spans.back().w_len += (uint32_t)cnt;
			}
			else
			{
				spans.push_back(OrientSpan{(uint32_t)rot, (uint32_t)w0, (uint32_t)cnt});
			}
		}
		else
		{
			unsigned long run_start = 0;
			unsigned long run_len = 0;
			for (unsigned long k = 0; k < cnt; k++)
			{
				const unsigned long orig_t = h_trans_idx[w0 + k];
				if (orig_t >= translation_num)
					return false;
				const uint16_t cs = h_orig_to_compact[orig_t];
				if (cs == (uint16_t)0xFFFFu)
					return false;
				if (cs == (uint16_t)0xFFFEu)
				{
					if (run_len > 0)
					{
						if (!spans.empty() &&
						    spans.back().rot == (uint32_t)rot &&
						    (unsigned long)spans.back().w_start + (unsigned long)spans.back().w_len == run_start)
							spans.back().w_len += (uint32_t)run_len;
						else
							spans.push_back(OrientSpan{(uint32_t)rot, (uint32_t)run_start, (uint32_t)run_len});
						run_len = 0;
					}
				}
				else
				{
					if (run_len == 0)
						run_start = w0 + k;
					run_len++;
				}
			}
			if (run_len > 0)
			{
				if (!spans.empty() &&
				    spans.back().rot == (uint32_t)rot &&
				    (unsigned long)spans.back().w_start + (unsigned long)spans.back().w_len == run_start)
					spans.back().w_len += (uint32_t)run_len;
				else
					spans.push_back(OrientSpan{(uint32_t)rot, (uint32_t)run_start, (uint32_t)run_len});
			}
		}
	}
	if (spans.empty())
	{
		if (stats_out) *stats_out = LaunchStats{};
		return true;
	}

	// Step 2: Determine TB first so we can cap orientation grouping to OG=4 whenever TB >= 8
	// (OG=4 uses 64-69 regs / 50-67% occ vs OG=8 109-119 regs / 33% occ; keep OG=8 only for TB=4, 62 regs / 67% occ).
	uint32_t max_nt = 0;
	for (const auto &sp : spans)
		if (sp.w_len > max_nt) max_nt = sp.w_len;

	int TB = 32;
	if (max_nt <= 4u)       TB = 4;
	else if (max_nt <= 8u)  TB = 8;
	else if (max_nt <= 16u) TB = 16;
	else                    TB = 32;

	const uint16_t max_group_cap = (TB == 4) ? (uint16_t)kMaxGroupOrients : (uint16_t)4u;

	struct OrientGroup
	{
		size_t first_span;
		uint16_t ng;
		uint32_t w_len;
	};
	std::vector<OrientGroup> groups;
	groups.reserve(spans.size());
	uint16_t max_ng = 1;

	size_t si = 0;
	while (si < spans.size())
	{
		const OrientSpan &lead = spans[si];
		uint16_t ng = 1;
		while (si + ng < spans.size() && ng < max_group_cap)
		{
			const OrientSpan &cand = spans[si + ng];
			if (cand.w_len != lead.w_len)
				break;
			if (std::memcmp(h_trans_idx + lead.w_start,
			                h_trans_idx + cand.w_start,
			                (size_t)lead.w_len * sizeof(unsigned long)) != 0)
				break;
			ng++;
		}
		groups.push_back(OrientGroup{si, ng, lead.w_len});
		if (ng > max_ng) max_ng = ng;
		si += ng;
	}

	const int OG = (TB == 4 && max_ng > 4) ? 8 : 4;

	// Step 3: Build FineGroupTask descriptors + flat compact shift ID table.
	std::vector<FineGroupTask> h_tasks;
	std::vector<uint16_t> h_task_shifts;
	h_tasks.reserve(groups.size() * 2);
	h_task_shifts.reserve(groups.size() * (size_t)std::min<uint32_t>(max_nt, 32u));

	for (const auto &g : groups)
	{
		const OrientSpan &lead = spans[g.first_span];
		for (uint32_t t_off = 0; t_off < g.w_len; t_off += (uint32_t)TB)
		{
			const uint32_t nt = std::min<uint32_t>((uint32_t)TB, g.w_len - t_off);
			if (h_task_shifts.size() > (size_t)UINT32_MAX)
				return false;
			FineGroupTask task{};
			task.shift_off = (uint32_t)h_task_shifts.size();
			task.ng = g.ng;
			task.nt = (uint16_t)nt;
			for (uint16_t o = 0; o < g.ng; o++)
			{
				const OrientSpan &sp = spans[g.first_span + o];
				task.rot_idx[o] = sp.rot;
				task.out_base[o] = sp.w_start + t_off;
			}
			for (uint32_t t = 0; t < nt; t++)
			{
				const unsigned long orig_t = h_trans_idx[lead.w_start + t_off + t];
				uint16_t compact_s;
				if (h_orig_to_compact != nullptr)
				{
					if (orig_t >= translation_num)
						return false;
					compact_s = h_orig_to_compact[orig_t];
					if (compact_s >= (uint16_t)0xFFFEu)
						return false;
				}
				else
				{
					if (orig_t > (unsigned long)UINT16_MAX)
						return false;
					compact_s = (uint16_t)orig_t;
				}
				h_task_shifts.push_back(compact_s);
			}
			h_tasks.push_back(task);
		}
	}

	const size_t n_tasks = h_tasks.size();
	if (n_tasks == 0)
		return true;

	// Step 4: Upload packed [FineGroupTask[n_tasks] | padding | uint16_t[n_shifts]] via Workspace.
	int dev = 0;
	if (cudaGetDevice(&dev) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}

	const size_t tasks_bytes = n_tasks * sizeof(FineGroupTask);
	const size_t shifts_off = (tasks_bytes + 15u) & ~size_t(15u);
	const size_t shifts_bytes = h_task_shifts.size() * sizeof(uint16_t);
	const size_t total_bytes = shifts_off + shifts_bytes;

	Workspace &use_ws = (ws != nullptr) ? *ws : threadLocalWorkspace();
	void *h_stage = nullptr;
	void *d_stage = nullptr;
	cudaEvent_t h2d_ev = nullptr;
	bool *ev_armed = nullptr;
	if (!use_ws.acquire(dev, stream, total_bytes, h_stage, d_stage, h2d_ev, ev_armed))
		return false;

	std::memcpy(h_stage, h_tasks.data(), tasks_bytes);
	if (shifts_bytes > 0)
		std::memcpy(static_cast<char *>(h_stage) + shifts_off, h_task_shifts.data(), shifts_bytes);

	if (cudaMemcpyAsync(d_stage, h_stage, total_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}
	if (cudaEventRecord(h2d_ev, stream) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}
	*ev_armed = true;

	const FineGroupTask *d_tasks = reinterpret_cast<const FineGroupTask *>(d_stage);
	const uint16_t *d_task_shifts = reinterpret_cast<const uint16_t *>(static_cast<const char *>(d_stage) + shifts_off);

	// Step 5: Compute split-K along active pixels when n_tasks < 2 * nSMs to saturate GPU,
	// OR on small-L2 GPUs (<= 16 MiB L2: Turing/Ampere 4-6 MiB L2) partition large n_pix into
	// L2-resident pixel-band waves (blockIdx.x = task varies fastest, blockIdx.y = pixel band slowest)
	// so all SMs reuse the same shifted-image band and 3D texture shell per wave without L2 thrashing.
	const int nSMs = getSmCount(dev);
	int splitK_base = 1;
	if (n_tasks < (size_t)(2 * nSMs) && n_pix >= 1024u)
	{
		const int target_blocks = 4 * nSMs;
		int want = (int)(((size_t)target_blocks + n_tasks - 1u) / n_tasks);
		int max_by_pix = (int)(n_pix / 512u);
		if (max_by_pix < 1) max_by_pix = 1;
		splitK_base = std::min(want, std::min(max_by_pix, 64));
		if (splitK_base < 1) splitK_base = 1;
	}

	int splitK = splitK_base;
	unsigned swizzle_w = 0u;
	const int l2_opt = getSmallL2OptMode();
	const relion_cuda::DeviceProfile &dev_prof = relion_cuda::getDeviceProfile(dev);
	const bool is_small_l2 = (dev_prof.l2Bytes > 0 && dev_prof.l2Bytes <= (16 << 20));
	bool l2_opt_applied = false;
	if (l2_opt >= 1 && (is_small_l2 || l2_opt == 2))
	{
		// Regime 1: large n_tasks (splitK == 1) on high-res boxes -> pixel-band waves
		if (splitK == 1 && n_pix >= 4096u && n_tasks >= 32u)
		{
			const size_t l2_bytes = (dev_prof.l2Bytes > 0 && is_small_l2) ? (size_t)dev_prof.l2Bytes : (size_t)(6 << 20);
			const size_t target_ws = std::max<size_t>(256ULL << 10, l2_bytes / 4u);
			const size_t shifted_ws = (size_t)TB * (size_t)n_pix * sizeof(float2);
			int want_l2 = (int)((shifted_ws + target_ws - 1u) / target_ws);
			int max_l2_by_pix = (int)(n_pix / 1024u);
			if (max_l2_by_pix < 1) max_l2_by_pix = 1;
			want_l2 = std::min(want_l2, std::min(max_l2_by_pix, 8));
			if (l2_opt == 2 && want_l2 < 2 && max_l2_by_pix >= 2)
				want_l2 = 2;
			if (want_l2 >= 2)
			{
				splitK = want_l2;
				l2_opt_applied = true;
			}
		}
		// Regime 2: splitK_base > 1 (local-search fine stage) -> 2D CTA tile swizzle tuned to small-L2 SM/L2 tier:
		// Turing (sm_75, 4-5.5 MiB L2, 48-68 SMs) uses tile width 4; Ampere (sm_86, 6 MiB L2, 80+ SMs) uses 8.
		// Large-L2 Ada/Blackwell (48-72 MiB L2) keep swizzle_w=0 in mode 1 (zero overhead / zero regression).
		// Note: strictly mutually exclusive with Regime 1 so Regime 1 preserves pure pixel-band waves (swizzle_w=0).
		else if (splitK_base > 1)
		{
			const unsigned want_sw = (dev_prof.major > 0 && dev_prof.major <= 7) ? 4u : 8u;
			if (n_tasks > (size_t)want_sw)
			{
				swizzle_w = want_sw;
				l2_opt_applied = true;
			}
		}
	}

	auto launchFineKernel = [&](float *dst_diff2s, int use_splitK, unsigned use_swizzle_w) -> cudaError_t {
		const dim3 grid((unsigned)n_tasks, (unsigned)use_splitK, 1u);
		if (OG == 4)
		{
			if (TB == 4)
				cuda_kernel_diff2_fine_v2<4, 4, 128><<<grid, 128, 0, stream>>>(
					d_eulers, d_shifted_compact, projector, d_corr_img, d_act, d_pxy, d_corr_half_act,
					dst_diff2s, d_tasks, d_task_shifts, n_pix, sum_init, use_swizzle_w);
			else if (TB == 8)
				cuda_kernel_diff2_fine_v2<4, 8, 128><<<grid, 128, 0, stream>>>(
					d_eulers, d_shifted_compact, projector, d_corr_img, d_act, d_pxy, d_corr_half_act,
					dst_diff2s, d_tasks, d_task_shifts, n_pix, sum_init, use_swizzle_w);
			else if (TB == 16)
				cuda_kernel_diff2_fine_v2_tiled<4, 8, 2, 128><<<grid, 128, 0, stream>>>(
					d_eulers, d_shifted_compact, projector, d_corr_img, d_act, d_pxy, d_corr_half_act,
					dst_diff2s, d_tasks, d_task_shifts, n_pix, sum_init, use_swizzle_w);
			else
				cuda_kernel_diff2_fine_v2_tiled<4, 8, 4, 128><<<grid, 128, 0, stream>>>(
					d_eulers, d_shifted_compact, projector, d_corr_img, d_act, d_pxy, d_corr_half_act,
					dst_diff2s, d_tasks, d_task_shifts, n_pix, sum_init, use_swizzle_w);
		}
		else
		{
			// OG == 8 is only selected for TB == 4 (62 regs, 67% occupancy)
			cuda_kernel_diff2_fine_v2<8, 4, 128><<<grid, 128, 0, stream>>>(
				d_eulers, d_shifted_compact, projector, d_corr_img, d_act, d_pxy, d_corr_half_act,
				dst_diff2s, d_tasks, d_task_shifts, n_pix, sum_init, use_swizzle_w);
		}
		return cudaGetLastError();
	};

	// Optional RELION_SMALL_L2_OPT=2 live self-check (first 8 qualifying calls per process):
	// compares small-L2 CTA swizzle + splitK directly against baseline (splitK_base, swizzle_w=0).
	bool do_l2_chk = false;
	size_t chk_n_out = 0;
	float *d_chk = nullptr;
	if (l2_opt == 2 && l2_opt_applied)
	{
		static std::atomic<int> fine_l2_chk_cnt(0);
		if (fine_l2_chk_cnt.fetch_add(1, std::memory_order_relaxed) < 8)
		{
			for (const auto &sp : spans)
			{
				const size_t end_i = (size_t)sp.w_start + (size_t)sp.w_len;
				if (end_i > chk_n_out) chk_n_out = end_i;
			}
			if (chk_n_out > 0 && cudaMalloc(&d_chk, chk_n_out * sizeof(float)) == cudaSuccess)
			{
				if (cudaMemcpyAsync(d_chk, d_diff2s, chk_n_out * sizeof(float), cudaMemcpyDeviceToDevice, stream) == cudaSuccess)
					do_l2_chk = true;
				else
				{
					cudaFree(d_chk);
					d_chk = nullptr;
					cudaGetLastError();
				}
			}
			else
			{
				if (d_chk) { cudaFree(d_chk); d_chk = nullptr; }
				cudaGetLastError();
			}
		}
	}

	if (launchFineKernel(d_diff2s, splitK, swizzle_w) != cudaSuccess)
	{
		if (d_chk) { cudaStreamSynchronize(stream); cudaFree(d_chk); }
		return false;
	}

	if (do_l2_chk)
	{
		const bool ref_ok = (launchFineKernel(d_chk, splitK_base, 0u) == cudaSuccess);
		std::vector<float> h_opt(chk_n_out), h_ref(chk_n_out);
		const bool cp_ok = ref_ok &&
			(cudaMemcpyAsync(h_opt.data(), d_diff2s, chk_n_out * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess) &&
			(cudaMemcpyAsync(h_ref.data(), d_chk, chk_n_out * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
		const bool sync_ok = (cudaStreamSynchronize(stream) == cudaSuccess);
		cudaFree(d_chk);
		d_chk = nullptr;
		if (!cp_ok || !sync_ok)
			REPORT_ERROR("RELION_SMALL_L2_OPT=2 self-check FAILED: CUDA launch/copy/sync error in diff2_fine");
		double max_ad = 0.0, max_ref = 0.0;
		for (const auto &sp : spans)
		{
			for (uint32_t k = 0; k < sp.w_len; k++)
			{
				const size_t idx = (size_t)sp.w_start + (size_t)k;
				const double vr = (double)h_ref[idx];
				const double vt = (double)h_opt[idx];
				if (!std::isfinite(vr) || !std::isfinite(vt))
					REPORT_ERROR("RELION_SMALL_L2_OPT=2 self-check FAILED: non-finite diff2_fine value");
				const double ad = std::fabs(vt - vr);
				if (ad > max_ad) max_ad = ad;
				if (std::fabs(vr) > max_ref) max_ref = std::fabs(vr);
			}
		}
		const double rel = max_ad / std::max(1e-30, max_ref);
		if (max_ad > 1e-6 + 5e-5 * max_ref)
			REPORT_ERROR("RELION_SMALL_L2_OPT=2 self-check FAILED in diff2_fine L2 swizzle: max_rel=" + std::to_string(rel));
		std::printf(" [RELION_SMALL_L2_OPT=2] PASS diff2_fine L2 swizzle (n_tasks=%zu, n_pix=%u, TB=%d, splitK=%d vs %d, sw=%u, max_rel=%.3e)\n",
		            n_tasks, n_pix, TB, splitK, splitK_base, swizzle_w, rel);
		std::fflush(stdout);
	}

	if (stats_out != nullptr)
	{
		stats_out->n_spans = spans.size();
		stats_out->n_groups = groups.size();
		stats_out->n_tasks = n_tasks;
		stats_out->splitK = splitK;
		stats_out->OG = OG;
		stats_out->TB = TB;
		stats_out->act_n = n_pix;
	}
	return true;
}

} // namespace fd2fine

/*
 * ============================================================================
 * STA-1b (Option B2): Mode A (--stack2d) Within-Particle Cross-Tilt Fusion
 * Batched s10 pass + batched translation/sqrt(corr/2) prep + register-tiled
 * multi-tilt coarse diff2 kernel accumulating across T_chunk tilts in registers
 * before writing once into g_diff2s.
 * ============================================================================
 */
namespace tomo_d2c_fused {

static __device__ __forceinline__ size_t tomoS10WinSrc(int n, int np, int nph, int cy, int cx, bool identity)
{
	if (identity)
		return (size_t)n;
	const int i = n / nph;
	const int j = n - i * nph;
	const int ip = (i < nph) ? i : i - np;
	const int r = (ip < 0) ? ip + cy : ip;
	return (size_t)r * (size_t)cx + (size_t)j;
}

// Batched equivalent of h7s10::cuda_kernel_s10_pass across grid.y = T_chunk tilts.
// Bit-for-bit identical (0-ULP) IEEE-754 double/float operation sequence.
static __global__ void cuda_kernel_tomo_s10_pass_batched(
		const float2 * __restrict__ fimg_all,
		const double * __restrict__ fctf_all,
		const float * __restrict__ minv,
		float * __restrict__ fimg_batch,
		float * __restrict__ corr_batch,
		size_t src_stride_nF,
		int T_chunk,
		int np, int nph, int cy, int cx, int identity,
		float scale_correction, int do_ctf, int refs_ctf_corrected, int do_scale, float myscale)
{
	const int n = blockIdx.x * blockDim.x + threadIdx.x;
	const int t = blockIdx.y;
	const int N = np * nph;
	if (n >= N || t >= T_chunk)
		return;
	const size_t s = (size_t)t * src_stride_nF + tomoS10WinSrc(n, np, nph, cy, cx, identity != 0);
	const float2 f = fimg_all[s];
	const double ctf = fctf_all[s];
	float pc = __double2float_rn(__ddiv_rn(1.0, (double)scale_correction));
	if (do_ctf && fabs(ctf) > 1e-8 && refs_ctf_corrected)
		pc = __double2float_rn(__ddiv_rn((double)pc, ctf));
	const size_t f_base = (size_t)t * (size_t)(2 * N);
	fimg_batch[f_base + (size_t)n] = __double2float_rn(__dmul_rn((double)f.x, (double)pc));
	fimg_batch[f_base + (size_t)N + (size_t)n] = __double2float_rn(__dmul_rn((double)f.y, (double)pc));
	float c = minv[n];
	if (do_ctf && refs_ctf_corrected)
		c = __double2float_rn(__dmul_rn((double)c, __dmul_rn(ctf, ctf)));
	if (do_scale)
		c = __fmul_rn(c, __fmul_rn(myscale, myscale));
	corr_batch[(size_t)t * (size_t)N + (size_t)n] = c;
}

// Batched coalesced direct-form prep across grid.y = T_chunk tilts:
//   img_t_batch[(t * P + p) * T + tr] = sqrt(0.5 * corr[t, ps]) * translate(Fimg[t, ps], trans[t, tr])
//   fp_batch[t * P + p]               = sqrt(0.5 * corr[t, ps])
//   pxy[p]                            = (float(x), float(y))  [written once by t == 0]
// Bitwise identical (0-ULP) to d2c_tiled::prep_kernel_coalesced / translatePixel().
static __global__ void __launch_bounds__(128) cuda_kernel_prep_tomo_multitilt(
		const float * __restrict__ trans_batch,
		const float * __restrict__ fimg_batch,
		const float * __restrict__ corr_batch,
		float2 * __restrict__ img_t_batch,
		float * __restrict__ fp_batch,
		float2 * __restrict__ pxy,
		int T,
		int P,
		int image_size,
		int T_chunk,
		int imgX,
		int imgY,
		int maxR,
		const unsigned * __restrict__ act)
{
	constexpr int BP = 32;
	constexpr int NT = 128;
	__shared__ int s_x[BP], s_y[BP];
	__shared__ float s_re[BP], s_im[BP], s_f[BP];
	__shared__ float s_tx[128], s_ty[128];

	const int tid = threadIdx.x;
	const int t_img = blockIdx.y;
	if (t_img >= T_chunk)
		return;
	const int p0 = blockIdx.x * BP;
	const int n_p = min(BP, P - p0);
	if (n_p <= 0)
		return;

	const float *g_real = fimg_batch + (size_t)t_img * (size_t)(2 * image_size);
	const float *g_imag = g_real + (size_t)image_size;
	const float *g_corr = corr_batch + (size_t)t_img * (size_t)image_size;
	const float *trans_x = trans_batch + (size_t)t_img * (size_t)(2 * T);
	const float *trans_y = trans_x + (size_t)T;
	float *fp = fp_batch + (size_t)t_img * (size_t)P;
	float2 *img_t = img_t_batch + (size_t)t_img * (size_t)P * (size_t)T;

	if (tid < n_p)
	{
		const int p = p0 + tid;
		const int ps = (act != nullptr) ? (int)act[p] : p;
		int x = ps % imgX;
		int y = ps / imgX;
		if (y > maxR)
			y -= imgY;
		const float re = g_real[ps];
		const float im = g_imag[ps];
		const float c2 = 0.5f * g_corr[ps];
		const float f = sqrtf(c2);
		fp[p] = f;
		if (t_img == 0)
			pxy[p] = make_float2((float)x, (float)y);
		s_x[tid] = x;
		s_y[tid] = y;
		s_re[tid] = re;
		s_im[tid] = im;
		s_f[tid] = f;
	}
	if (T <= 128 && tid < T)
	{
		s_tx[tid] = trans_x[tid];
		s_ty[tid] = trans_y[tid];
	}
	__syncthreads();

	const int n_out = n_p * T;
	if (tid >= n_out)
		return;

	const int dpl = NT / T;
	const int dt = NT - dpl * T;
	int pl = tid / T;
	int tr = tid - pl * T;
	const size_t base = (size_t)p0 * (size_t)T;
	for (int idx = tid; idx < n_out; idx += NT)
	{
		const float tx = (T <= 128) ? s_tx[tr] : __ldg(&trans_x[tr]);
		const float ty = (T <= 128) ? s_ty[tr] : __ldg(&trans_y[tr]);
		const float arg = __fmaf_rn((float)s_x[pl], tx, __fmul_rn((float)s_y[pl], ty));
		float s, c;
		sincosf(arg, &s, &c);
		const float re = s_re[pl];
		const float im = s_im[pl];
		const float f = s_f[pl];
		const float tr_re = __fmaf_rn(c, re, -__fmul_rn(s, im));
		const float tr_im = __fmaf_rn(c, im,  __fmul_rn(s, re));
		img_t[base + (size_t)idx] = make_float2(__fmul_rn(tr_re, f), __fmul_rn(tr_im, f));
		pl += dpl;
		tr += dt;
		if (tr >= T)
		{
			tr -= T;
			pl++;
		}
	}
}

// Register-tiled multi-tilt coarse squared-difference kernel (3D ref, 2D tilt images).
// Loops over t = 0..T_chunk-1 inside the kernel, accumulating diff2 across all tilts in
// registers acc[RO][RT], reducing across G pixel groups once, and writing ONCE to g_diff2s.
template<int RO, int RT, int TO, int TT, int PC, int G>
__global__ void __launch_bounds__(TO * TT * G, 3) cuda_kernel_diff2_coarse_tomo_multitilt(
		const uintptr_t * __restrict__ d_eulers_addrs,
		const float2 * __restrict__ img_t_batch,
		const float * __restrict__ fp_batch,
		const float2 * __restrict__ pxy,
		AccProjectorKernel projector,
		float * __restrict__ g_diff2s,
		int O,
		int T,
		int P,
		int T_chunk,
		int chunks_per_split)
{
	constexpr int NT = TO * TT * G;
	constexpr int OB = TO * RO;
	constexpr int TB = TT * RT;
	constexpr int SPC = PC * G;
	constexpr int REF_STRIDE = OB + 1;
	constexpr int IMG_STRIDE = TB + 1;
	static_assert(G * TO * TB <= SPC * REF_STRIDE * 2, "s_red must fit in s_ref");

	const int total_chunks = (P + SPC - 1) / SPC;
	const int c_beg = (int)blockIdx.y * chunks_per_split;
	const int c_end = min(total_chunks, c_beg + chunks_per_split);
	const int p_beg = c_beg * SPC;
	const int p_end = min(P, c_end * SPC);
	if (p_beg >= p_end || T_chunk <= 0)
		return;

	__shared__ float s_e[OB][6];
	__shared__ float2 s_ref[SPC * REF_STRIDE];
	__shared__ float2 s_img[SPC * IMG_STRIDE];

	const int tid = threadIdx.x;
	const int g_id = tid / (TO * TT);
	const int local_id = tid - g_id * (TO * TT);
	const int to_id = local_id / TT;
	const int tt_id = local_id - to_id * TT;

	const int o0 = (int)blockIdx.x * OB;
	const int tr0 = (int)blockIdx.z * TB;

	const float pad = projector.padding_factor;
	const float offY = 0.5f - (float)projector.mdlInitY;
	const float offZ = 0.5f - (float)projector.mdlInitZ;

	float acc[RO][RT];
	#pragma unroll
	for (int ro = 0; ro < RO; ro++)
		#pragma unroll
		for (int rt = 0; rt < RT; rt++)
			acc[ro][rt] = 0.0f;

	const size_t img_t_tilt_stride = (size_t)P * (size_t)T;
	const size_t fp_tilt_stride = (size_t)P;

	for (int t = 0; t < T_chunk; t++)
	{
		const float *g_eulers_t = reinterpret_cast<const float *>(d_eulers_addrs[t]);
		for (int idx = tid; idx < OB * 6; idx += NT)
		{
			const int o_loc = idx / 6;
			const int k = idx - o_loc * 6;
			const int kk = (k >> 1) * 3 + (k & 1); // e0, e1, e3, e4, e6, e7
			s_e[o_loc][k] = (o0 + o_loc < O)
				? (__ldg(&g_eulers_t[(size_t)(o0 + o_loc) * 9u + (size_t)kk]) * pad)
				: 0.0f;
		}
		__syncthreads();

		const float2 *img_t_tilt = img_t_batch + (size_t)t * img_t_tilt_stride;
		const float *fp_tilt = fp_batch + (size_t)t * fp_tilt_stride;

		for (int p0 = p_beg; p0 < p_end; p0 += SPC)
		{
			for (int idx = tid; idx < SPC * OB; idx += NT)
			{
				const int pl = idx / OB;
				const int o_loc = idx - pl * OB;
				const int p = p0 + pl;
				float2 val = make_float2(0.0f, 0.0f);
				if (p < p_end && o0 + o_loc < O)
				{
					const float2 xy = __ldg(&pxy[p]);
					const float f = __ldg(&fp_tilt[p]);
					float rr, ri;
					fd2fine::project3D_premul_bf(
						projector, xy.x, xy.y,
						s_e[o_loc][0], s_e[o_loc][1], s_e[o_loc][2],
						s_e[o_loc][3], s_e[o_loc][4], s_e[o_loc][5],
						offY, offZ, rr, ri);
					val = make_float2(rr * f, ri * f);
				}
				s_ref[pl * REF_STRIDE + o_loc] = val;
			}

			for (int idx = tid; idx < SPC * TB; idx += NT)
			{
				const int pl = idx / TB;
				const int tr_loc = idx - pl * TB;
				const int p = p0 + pl;
				const int tr = tr0 + tr_loc;
				float2 val = make_float2(0.0f, 0.0f);
				if (p < p_end && tr < T)
					val = __ldg(&img_t_tilt[(size_t)p * (size_t)T + (size_t)tr]);
				s_img[pl * IMG_STRIDE + tr_loc] = val;
			}

			__syncthreads();

			#pragma unroll
			for (int k = 0; k < PC; k++)
			{
				const int pl = g_id * PC + k;
				if (p0 + pl < p_end)
				{
					float2 r_ref[RO];
					float2 r_img[RT];
					#pragma unroll
					for (int ro = 0; ro < RO; ro++)
						r_ref[ro] = s_ref[pl * REF_STRIDE + to_id + ro * TO];
					#pragma unroll
					for (int rt = 0; rt < RT; rt++)
						r_img[rt] = s_img[pl * IMG_STRIDE + tt_id + rt * TT];
					#pragma unroll
					for (int ro = 0; ro < RO; ro++)
					{
						#pragma unroll
						for (int rt = 0; rt < RT; rt++)
						{
							const float dr = r_ref[ro].x - r_img[rt].x;
							const float di = r_ref[ro].y - r_img[rt].y;
							acc[ro][rt] = fmaf(dr, dr, acc[ro][rt]);
							acc[ro][rt] = fmaf(di, di, acc[ro][rt]);
						}
					}
				}
			}

			__syncthreads();
		}
	}

	float *s_red = reinterpret_cast<float *>(s_ref);
	constexpr int SLICE_OUT = TO * TB;
	#pragma unroll
	for (int ro = 0; ro < RO; ro++)
	{
		if (ro > 0)
			__syncthreads();
		#pragma unroll
		for (int rt = 0; rt < RT; rt++)
		{
			const int tr_loc = tt_id + rt * TT;
			s_red[(g_id * TO + to_id) * TB + tr_loc] = acc[ro][rt];
		}
		__syncthreads();
		for (int idx = tid; idx < SLICE_OUT; idx += NT)
		{
			const int to_out = idx / TB;
			const int tr_loc = idx - to_out * TB;
			const int o_out = o0 + to_out + ro * TO;
			const int tr_out = tr0 + tr_loc;
			if (o_out < O && tr_out < T)
			{
				float sum = 0.0f;
				#pragma unroll
				for (int g = 0; g < G; g++)
					sum += s_red[(g * TO + to_out) * TB + tr_loc];
				const size_t out_idx = (size_t)o_out * (size_t)T + (size_t)tr_out;
				if (gridDim.y == 1u)
					g_diff2s[out_idx] += sum;
				else
					atomicAdd(&g_diff2s[out_idx], sum);
			}
		}
	}
}

inline cudaError_t launchS10PassBatched(
		const float2 *fimg_all,
		const double *fctf_all,
		const float *minv,
		float *fimg_batch,
		float *corr_batch,
		size_t src_stride_nF,
		int T_chunk,
		int np, int nph, int cy, int cx, int identity,
		float scale_correction, int do_ctf, int refs_ctf_corrected, int do_scale, float myscale,
		cudaStream_t stream)
{
	const int N = np * nph;
	if (N <= 0 || T_chunk <= 0)
		return cudaSuccess;
	const dim3 grid((unsigned)((N + 255) / 256), (unsigned)T_chunk, 1u);
	cuda_kernel_tomo_s10_pass_batched<<<grid, 256, 0, stream>>>(
			fimg_all, fctf_all, minv, fimg_batch, corr_batch,
			src_stride_nF, T_chunk, np, nph, cy, cx, identity,
			scale_correction, do_ctf, refs_ctf_corrected, do_scale, myscale);
	return cudaGetLastError();
}

inline cudaError_t launchPrepMultitilt(
		const float *trans_batch,
		const float *fimg_batch,
		const float *corr_batch,
		float2 *img_t_batch,
		float *fp_batch,
		float2 *pxy,
		int T,
		int P,
		int image_size,
		int T_chunk,
		int imgX,
		int imgY,
		int maxR,
		const unsigned *act,
		cudaStream_t stream)
{
	if (T <= 0 || P <= 0 || T_chunk <= 0)
		return cudaSuccess;
	const dim3 grid((unsigned)((P + 31) / 32), (unsigned)T_chunk, 1u);
	cuda_kernel_prep_tomo_multitilt<<<grid, 128, 0, stream>>>(
			trans_batch, fimg_batch, corr_batch,
			img_t_batch, fp_batch, pxy,
			T, P, image_size, T_chunk, imgX, imgY, maxR, act);
	return cudaGetLastError();
}

template<int RO, int RT, int TO, int TT, int PC, int G>
inline cudaError_t launchDiff2CoarseMultitiltCfg(
		const AccProjectorKernel &projector,
		const uintptr_t *d_eulers_addrs,
		const float2 *img_t_batch,
		const float *fp_batch,
		const float2 *pxy,
		float *g_diff2s,
		int O,
		int T,
		int P,
		int T_chunk,
		cudaStream_t stream)
{
	constexpr int NT = TO * TT * G;
	constexpr int OB = TO * RO;
	constexpr int TB = TT * RT;
	constexpr int SPC = PC * G;

	const int gx = (O + OB - 1) / OB;
	const int gz = (T + TB - 1) / TB;
	const int total_chunks = (P + SPC - 1) / SPC;
	const int base_blocks = gx * gz;

	int dev = 0;
	if (cudaGetDevice(&dev) != cudaSuccess)
	{
		cudaGetLastError();
		dev = 0;
	}
	const int nSMs = fd2fine::getSmCount(dev);
	const int target_blocks = 4 * nSMs;
	int ksplit = (base_blocks < target_blocks) ? ((target_blocks + base_blocks - 1) / base_blocks) : 1;
	int max_split = std::min(32, std::max(1, total_chunks / 2));
	if (ksplit > max_split) ksplit = max_split;
	if (ksplit < 1) ksplit = 1;
	const int cps = (total_chunks + ksplit - 1) / ksplit;
	ksplit = (total_chunks + cps - 1) / cps;

	const dim3 grid((unsigned)gx, (unsigned)ksplit, (unsigned)gz);
	cuda_kernel_diff2_coarse_tomo_multitilt<RO, RT, TO, TT, PC, G><<<grid, NT, 0, stream>>>(
			d_eulers_addrs, img_t_batch, fp_batch, pxy, projector, g_diff2s,
			O, T, P, T_chunk, cps);
	return cudaGetLastError();
}

inline cudaError_t launchDiff2CoarseMultitilt(
		const AccProjectorKernel &projector,
		const uintptr_t *d_eulers_addrs,
		const float2 *img_t_batch,
		const float *fp_batch,
		const float2 *pxy,
		float *g_diff2s,
		int O,
		int T,
		int P,
		int T_chunk,
		cudaStream_t stream)
{
	if (O <= 0 || T <= 0 || P <= 0 || T_chunk <= 0)
		return cudaSuccess;
	if (T <= 8)
		return launchDiff2CoarseMultitiltCfg<4, 2, 16, 4, 4, 4>(
				projector, d_eulers_addrs, img_t_batch, fp_batch, pxy, g_diff2s, O, T, P, T_chunk, stream);
	if (T <= 16)
		return launchDiff2CoarseMultitiltCfg<4, 2, 8, 8, 4, 4>(
				projector, d_eulers_addrs, img_t_batch, fp_batch, pxy, g_diff2s, O, T, P, T_chunk, stream);
	return launchDiff2CoarseMultitiltCfg<4, 4, 8, 8, 4, 4>(
			projector, d_eulers_addrs, img_t_batch, fp_batch, pxy, g_diff2s, O, T, P, T_chunk, stream);
}

} // namespace tomo_d2c_fused
#endif // !ACC_DOUBLE_PRECISION

#endif /* CUDA_DIFF2_KERNELS_CUH_ */
