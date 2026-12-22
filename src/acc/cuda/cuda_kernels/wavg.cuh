#ifndef CUDA_WAVG_KERNEL_CUH_
#define CUDA_WAVG_KERNEL_CUH_

#include <cuda_runtime.h>
#include <vector>
#include <iostream>
#include <fstream>
#include "src/acc/acc_projector.h"
#include "src/acc/acc_projectorkernel_impl.h"
#include "src/acc/cuda/cuda_settings.h"
#include "src/acc/cuda/cuda_kernels/cuda_device_utils.cuh"
#include "src/acc/cuda/cuda_kernels/i86_shift_table.cuh"

#ifndef WAVG_COMPACT_MAX
#define WAVG_COMPACT_MAX 256
#endif

template<bool REFCTF, bool REF3D, bool DATA3D, int block_sz>
__global__ void cuda_kernel_wavg(
		XFLOAT *g_eulers,
		AccProjectorKernel projector,
		unsigned image_size,
		unsigned long orientation_num,
		XFLOAT *g_img_real,
		XFLOAT *g_img_imag,
		XFLOAT *g_trans_x,
		XFLOAT *g_trans_y,
		XFLOAT *g_trans_z,
		XFLOAT* g_weights,
		XFLOAT* g_ctfs,
		XFLOAT *g_wdiff2s_parts,
		XFLOAT *g_wdiff2s_AA,
		XFLOAT *g_wdiff2s_XA,
		unsigned long translation_num,
		XFLOAT weight_norm,
		XFLOAT significant_weight,
		XFLOAT part_scale,
		const unsigned * __restrict__ g_active_idx = nullptr,
		unsigned active_num = 0u)
{
	const int bid = blockIdx.x;
	const int tid = threadIdx.x;
	const XFLOAT inv_weight_norm = (XFLOAT)1.0 / weight_norm;

	__shared__ XFLOAT s_eulers[9];
	__shared__ XFLOAT s_sig_w[WAVG_COMPACT_MAX];
	__shared__ XFLOAT s_sig_tx[WAVG_COMPACT_MAX];
	__shared__ XFLOAT s_sig_ty[WAVG_COMPACT_MAX];
	__shared__ XFLOAT s_sig_tz[DATA3D ? WAVG_COMPACT_MAX : 1];
	__shared__ int s_num_sig;
	__shared__ XFLOAT s_sum_w;

	if (tid < 9)
		s_eulers[tid] = __ldg(&g_eulers[bid * 9 + tid]) * projector.padding_factor;
	if (tid == 0)
	{
		s_num_sig = 0;
		s_sum_w = (XFLOAT)0.0;
	}
	__syncthreads();

	// Cooperative compaction of significant translations across all threads
	XFLOAT local_sum_w = (XFLOAT)0.0;
	for (unsigned long itrans = tid; itrans < translation_num; itrans += block_sz)
	{
		XFLOAT w = __ldg(&g_weights[bid * translation_num + itrans]);
		if (w >= significant_weight)
		{
			XFLOAT wn = w * inv_weight_norm;
			local_sum_w += wn;
			int slot = atomicAdd(&s_num_sig, 1);
			if (slot < WAVG_COMPACT_MAX)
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
	const bool do_scale = (g_wdiff2s_AA != NULL);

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

	const unsigned n_pix = (DATA3D && g_active_idx != nullptr) ? active_num : image_size;
	const unsigned pass_num = (unsigned)ceilfracf(n_pix, block_sz);
	for (unsigned pass = 0; pass < pass_num; pass++)
	{
		const unsigned slot = pass * block_sz + tid;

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

			const XFLOAT ref_scale = REFCTF ? __ldg(&g_ctfs[pixel]) : part_scale;
			ref_real *= ref_scale;
			ref_imag *= ref_scale;

			const XFLOAT img_real = __ldg(&g_img_real[pixel]);
			const XFLOAT img_imag = __ldg(&g_img_imag[pixel]);

			XFLOAT wdiff2_acc = (XFLOAT)0.0;
			XFLOAT sumXA_acc  = (XFLOAT)0.0;
			XFLOAT trans_real, trans_imag;

			if (num_sig <= WAVG_COMPACT_MAX)
			{
				for (int k = 0; k < num_sig; k++)
				{
					if (DATA3D)
						translatePixel(x, y, z, s_sig_tx[k], s_sig_ty[k], s_sig_tz[k], img_real, img_imag, trans_real, trans_imag);
					else
						translatePixel(x, y, s_sig_tx[k], s_sig_ty[k], img_real, img_imag, trans_real, trans_imag);

					const XFLOAT wn = s_sig_w[k];
					const XFLOAT diff_real = ref_real - trans_real;
					const XFLOAT diff_imag = ref_imag - trans_imag;
					wdiff2_acc += wn * (diff_real * diff_real + diff_imag * diff_imag);
					if (do_scale)
						sumXA_acc += wn * (ref_real * trans_real + ref_imag * trans_imag);
				}
			}
			else
			{
				for (unsigned long itrans = 0; itrans < translation_num; itrans++)
				{
					XFLOAT w = __ldg(&g_weights[bid * translation_num + itrans]);
					if (w >= significant_weight)
					{
						if (DATA3D)
							translatePixel(x, y, z, __ldg(&g_trans_x[itrans]), __ldg(&g_trans_y[itrans]), __ldg(&g_trans_z[itrans]), img_real, img_imag, trans_real, trans_imag);
						else
							translatePixel(x, y, __ldg(&g_trans_x[itrans]), __ldg(&g_trans_y[itrans]), img_real, img_imag, trans_real, trans_imag);

						const XFLOAT wn = w * inv_weight_norm;
						const XFLOAT diff_real = ref_real - trans_real;
						const XFLOAT diff_imag = ref_imag - trans_imag;
						wdiff2_acc += wn * (diff_real * diff_real + diff_imag * diff_imag);
						if (do_scale)
							sumXA_acc += wn * (ref_real * trans_real + ref_imag * trans_imag);
					}
				}
			}

			cuda_atomic_add(&g_wdiff2s_parts[pixel], wdiff2_acc);
			if (do_scale)
			{
				cuda_atomic_add(&g_wdiff2s_XA[pixel], sumXA_acc);
				cuda_atomic_add(&g_wdiff2s_AA[pixel], sum_w * (ref_real * ref_real + ref_imag * ref_imag));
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
}

#ifndef ACC_DOUBLE_PRECISION
/*
 * Pixel-tiled and orientation-grouped weighted averaging kernels
 * (adapted from genisvalentin/relion relion-opt-v16 I86, GPLv2;
 *  extended for RELION-5 Neon NULL-safe !do_scale_correction skip).
 */
template<bool REFCTF, bool REF3D, int block_sz, int TAB = 0, bool PER_O = false>
__global__ void __launch_bounds__(block_sz) cuda_kernel_wavg_tiled(
		const XFLOAT * __restrict__ g_eulers,
		AccProjectorKernel projector,
		unsigned image_size,
		const XFLOAT * __restrict__ g_img_real,
		const XFLOAT * __restrict__ g_img_imag,
		const XFLOAT * __restrict__ g_trans_x,
		const XFLOAT * __restrict__ g_trans_y,
		const XFLOAT * __restrict__ g_weights,
		const XFLOAT * __restrict__ g_ctfs,
		XFLOAT *g_wdiff2s_parts,
		XFLOAT *g_wdiff2s_AA,
		XFLOAT *g_wdiff2s_XA,
		unsigned long translation_num,
		XFLOAT weight_norm,
		XFLOAT significant_weight,
		XFLOAT part_scale,
		const float2 * __restrict__ g_tab = nullptr,
		unsigned long long *g_chk = nullptr,
		const unsigned * __restrict__ g_act = nullptr,
		unsigned n_slots = 0)
{
	extern __shared__ XFLOAT wavg_tiled_smem[];
	XFLOAT *s_w  = wavg_tiled_smem;
	XFLOAT *s_tx = &wavg_tiled_smem[translation_num];
	XFLOAT *s_ty = &wavg_tiled_smem[2 * translation_num];
	unsigned *s_ti = (unsigned *)&wavg_tiled_smem[3 * translation_num];
	__shared__ XFLOAT s_eulers[9];
	__shared__ int s_nsig;

	const unsigned tid = threadIdx.x;
	const unsigned bid = blockIdx.y;

	if (tid >= 32 && tid < 41)
		s_eulers[tid - 32] = g_eulers[(size_t)bid * 9 + tid - 32];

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
				w = g_weights[(size_t)bid * translation_num + itrans];
				sig = (w >= significant_weight);
			}
			unsigned mask = __ballot_sync(0xffffffffu, sig);
			if (sig)
			{
				int pos = base + __popc(mask & ((1u << tid) - 1u));
				s_w [pos] = w / weight_norm;
				if (TAB != 1)
				{
					s_tx[pos] = g_trans_x[itrans];
					s_ty[pos] = g_trans_y[itrans];
				}
				if (TAB != 0)
					s_ti[pos] = (unsigned)itrans;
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

	const unsigned slot = blockIdx.x * block_sz + tid;
	if (slot >= (g_act != nullptr ? n_slots : image_size))
		return;
	const unsigned pixel = (g_act != nullptr) ? g_act[slot] : slot;

	int x = (int)(pixel % projector.imgX);
	int y = (int)(pixel / projector.imgX);
	if (y > projector.maxR)
	{
		if (y >= projector.imgY - projector.maxR)
			y = y - projector.imgY;
		else
			x = projector.maxR;
	}

	XFLOAT ref_real, ref_imag;
	if (REF3D)
		projector.project3Dmodel(
			x, y,
			s_eulers[0], s_eulers[1],
			s_eulers[3], s_eulers[4],
			s_eulers[6], s_eulers[7],
			ref_real, ref_imag);
	else
		projector.project2Dmodel(
			x, y,
			s_eulers[0], s_eulers[1],
			s_eulers[3], s_eulers[4],
			ref_real, ref_imag);

	if (REFCTF)
	{
		const XFLOAT c = __ldg(&g_ctfs[pixel]);
		ref_real *= c;
		ref_imag *= c;
	}
	else
	{
		ref_real *= part_scale;
		ref_imag *= part_scale;
	}

	const bool do_scale = (g_wdiff2s_AA != nullptr && g_wdiff2s_XA != nullptr);
	XFLOAT img_real = (TAB != 1) ? g_img_real[pixel] : (XFLOAT)0.0;
	XFLOAT img_imag = (TAB != 1) ? g_img_imag[pixel] : (XFLOAT)0.0;

	XFLOAT sum_parts = (XFLOAT)0.0, sum_XA = (XFLOAT)0.0, sum_A2 = (XFLOAT)0.0;
	unsigned long long nmis = 0;
	for (int i = 0; i < nsig; i++)
	{
		const XFLOAT weight = s_w[i];
		XFLOAT trans_real, trans_imag;
		if (TAB == 0)
			translatePixel(x, y, s_tx[i], s_ty[i], img_real, img_imag, trans_real, trans_imag);
		else
		{
			const float2 v = g_tab[(size_t)s_ti[i] * image_size + pixel];
			trans_real = v.x;
			trans_imag = v.y;
			if (TAB == 2)
			{
				XFLOAT cr, ci;
				translatePixel(x, y, s_tx[i], s_ty[i], img_real, img_imag, cr, ci);
				nmis += (__float_as_uint(cr) != __float_as_uint(v.x)) || (__float_as_uint(ci) != __float_as_uint(v.y));
			}
		}

		const XFLOAT diff_real = ref_real - trans_real;
		const XFLOAT diff_imag = ref_imag - trans_imag;

		sum_parts += weight * (diff_real * diff_real + diff_imag * diff_imag);
		if (do_scale)
		{
			sum_XA += weight * (ref_real * trans_real + ref_imag * trans_imag);
			sum_A2 += weight * (ref_real * ref_real + ref_imag * ref_imag);
		}
	}

	if (TAB == 2 && g_chk != nullptr)
	{
		atomicAdd(&g_chk[0], nmis);
		atomicAdd(&g_chk[1], (unsigned long long)nsig);
	}

	const size_t oidx = PER_O ? (size_t)bid * image_size + pixel : (size_t)pixel;
	cuda_atomic_add(&g_wdiff2s_parts[oidx], sum_parts);
	if (do_scale)
	{
		cuda_atomic_add(&g_wdiff2s_XA[oidx], sum_XA);
		cuda_atomic_add(&g_wdiff2s_AA[oidx], sum_A2);
	}
}

template<bool REFCTF, bool REF3D, int block_sz, int WG, int TAB, bool PER_O = false>
__global__ void __launch_bounds__(block_sz) cuda_kernel_wavg_tiled_grp(
		const XFLOAT * __restrict__ g_eulers,
		AccProjectorKernel projector,
		unsigned image_size,
		const XFLOAT * __restrict__ g_img_real,
		const XFLOAT * __restrict__ g_img_imag,
		const XFLOAT * __restrict__ g_trans_x,
		const XFLOAT * __restrict__ g_trans_y,
		const XFLOAT * __restrict__ g_weights,
		const XFLOAT * __restrict__ g_ctfs,
		XFLOAT *g_wdiff2s_parts,
		XFLOAT *g_wdiff2s_AA,
		XFLOAT *g_wdiff2s_XA,
		unsigned long translation_num,
		unsigned long orientation_num,
		XFLOAT weight_norm,
		XFLOAT significant_weight,
		XFLOAT part_scale,
		const float2 * __restrict__ g_tab,
		unsigned long long *g_chk = nullptr,
		const unsigned * __restrict__ g_act = nullptr,
		unsigned n_slots = 0)
{
	static_assert(WG >= 2 && WG <= 32 && (TAB == 1 || TAB == 2), "cuda_kernel_wavg_tiled_grp: 2 <= WG <= 32, TAB 1 or 2");
	extern __shared__ XFLOAT wavg_grp_smem[];
	XFLOAT *s_w = wavg_grp_smem;
	unsigned *s_t = (unsigned *)&wavg_grp_smem[WG * translation_num];
	unsigned *s_m = &s_t[translation_num];
	XFLOAT *s_tx = (XFLOAT *)&s_m[translation_num];
	XFLOAT *s_ty = &s_tx[translation_num];
	__shared__ XFLOAT s_eulers[WG * 9];
	__shared__ XFLOAT s_sum_w[WG];
	__shared__ int s_nu;
	__shared__ unsigned s_any;

	const unsigned tid = threadIdx.x;
	const unsigned long o0 = (unsigned long)blockIdx.y * WG;
	const unsigned long rem = orientation_num - o0;
	const unsigned ng = (unsigned)(rem < (unsigned long)WG ? rem : (unsigned long)WG);

	for (unsigned e = tid; e < ng * 9; e += block_sz)
		s_eulers[e] = g_eulers[o0 * 9 + e];

	if (tid < 32)
	{
		int base = 0;
		unsigned any = 0u;
		XFLOAT wsum[WG];
#pragma unroll
		for (int g = 0; g < WG; g++)
			wsum[g] = (XFLOAT)0.0;
		for (unsigned long t0 = 0; t0 < translation_num; t0 += 32)
		{
			const unsigned long itrans = t0 + tid;
			XFLOAT w[WG];
			unsigned m = 0u;
#pragma unroll
			for (int g = 0; g < WG; g++)
			{
				w[g] = (XFLOAT)0.0;
				if (itrans < translation_num && (unsigned)g < ng)
				{
					w[g] = g_weights[(o0 + g) * translation_num + itrans];
					if (w[g] >= significant_weight)
						m |= 1u << g;
				}
			}
			const unsigned mask = __ballot_sync(0xffffffffu, m != 0u);
			if (m != 0u)
			{
				const int pos = base + __popc(mask & ((1u << tid) - 1u));
				s_t[pos] = (unsigned)itrans;
				s_m[pos] = m;
#pragma unroll
				for (int g = 0; g < WG; g++)
					if (m & (1u << g))
					{
						const XFLOAT wn = w[g] / weight_norm;
						s_w[g * translation_num + pos] = wn;
						wsum[g] += wn;
					}
				if (TAB == 2)
				{
					s_tx[pos] = g_trans_x[itrans];
					s_ty[pos] = g_trans_y[itrans];
				}
			}
			base += __popc(mask);
			any |= m;
		}
		for (int off = 16; off > 0; off >>= 1)
			any |= __shfl_xor_sync(0xffffffffu, any, off);
#pragma unroll
		for (int g = 0; g < WG; g++)
		{
			XFLOAT ws = wsum[g];
			for (int off = 16; off > 0; off >>= 1)
				ws += __shfl_down_sync(0xffffffffu, ws, off);
			if (tid == 0)
				s_sum_w[g] = ws;
		}
		if (tid == 0)
		{
			s_nu = base;
			s_any = any;
		}
	}
	__syncthreads();

	const int nu = s_nu;
	if (nu == 0)
		return;
	const unsigned any = s_any;

	const unsigned slot = blockIdx.x * block_sz + tid;
	if (slot >= (g_act != nullptr ? n_slots : image_size))
		return;
	const unsigned pixel = (g_act != nullptr) ? g_act[slot] : slot;

	int x = (int)(pixel % projector.imgX);
	int y = (int)(pixel / projector.imgX);
	if (y > projector.maxR)
	{
		if (y >= projector.imgY - projector.maxR)
			y = y - projector.imgY;
		else
			x = projector.maxR;
	}

	const XFLOAT ctf_val = REFCTF ? __ldg(&g_ctfs[pixel]) : part_scale;
	XFLOAT ref_real[WG], ref_imag[WG];
#pragma unroll
	for (int g = 0; g < WG; g++)
	{
		ref_real[g] = (XFLOAT)0.0;
		ref_imag[g] = (XFLOAT)0.0;
		if (any & (1u << g))
		{
			if (REF3D)
				projector.project3Dmodel(
					x, y,
					s_eulers[g * 9 + 0], s_eulers[g * 9 + 1],
					s_eulers[g * 9 + 3], s_eulers[g * 9 + 4],
					s_eulers[g * 9 + 6], s_eulers[g * 9 + 7],
					ref_real[g], ref_imag[g]);
			else
				projector.project2Dmodel(
					x, y,
					s_eulers[g * 9 + 0], s_eulers[g * 9 + 1],
					s_eulers[g * 9 + 3], s_eulers[g * 9 + 4],
					ref_real[g], ref_imag[g]);
			ref_real[g] *= ctf_val;
			ref_imag[g] *= ctf_val;
		}
	}

	const bool do_scale = (g_wdiff2s_AA != nullptr && g_wdiff2s_XA != nullptr);
	XFLOAT img_real = (XFLOAT)0.0, img_imag = (XFLOAT)0.0;
	if (TAB == 2)
	{
		img_real = g_img_real[pixel];
		img_imag = g_img_imag[pixel];
	}

	unsigned long long nmis = 0;
	if constexpr (!PER_O)
	{
		// B2-3: Collapse per-orientation accumulators into 2 scalars in the u-loop (freeing 21+ regs/thread)
		// and hoist sum_A2 out of the u-loop via s_sum_w[g] * (ref_real[g]^2 + ref_imag[g]^2).
		XFLOAT t_parts = (XFLOAT)0.0, t_XA = (XFLOAT)0.0;
		for (int u = 0; u < nu; u++)
		{
			const unsigned m = s_m[u];
			const float2 v = g_tab[(size_t)s_t[u] * image_size + pixel];
			const XFLOAT trans_real = v.x;
			const XFLOAT trans_imag = v.y;
			if (TAB == 2)
			{
				XFLOAT cr, ci;
				translatePixel(x, y, s_tx[u], s_ty[u], img_real, img_imag, cr, ci);
				nmis += (__float_as_uint(cr) != __float_as_uint(v.x)) || (__float_as_uint(ci) != __float_as_uint(v.y));
			}
#pragma unroll
			for (int g = 0; g < WG; g++)
			{
				if (m & (1u << g))
				{
					const XFLOAT weight = s_w[g * translation_num + u];
					const XFLOAT diff_real = ref_real[g] - trans_real;
					const XFLOAT diff_imag = ref_imag[g] - trans_imag;
					t_parts = fmaf(weight, fmaf(diff_real, diff_real, diff_imag * diff_imag), t_parts);
					if (do_scale)
						t_XA = fmaf(weight, fmaf(ref_real[g], trans_real, ref_imag[g] * trans_imag), t_XA);
				}
			}
		}

		if (TAB == 2 && g_chk != nullptr)
		{
			atomicAdd(&g_chk[0], nmis);
			atomicAdd(&g_chk[1], (unsigned long long)nu);
		}

		cuda_atomic_add(&g_wdiff2s_parts[pixel], t_parts);
		if (do_scale)
		{
			XFLOAT t_A2 = (XFLOAT)0.0;
#pragma unroll
			for (int g = 0; g < WG; g++)
				if (any & (1u << g))
					t_A2 = fmaf(s_sum_w[g], fmaf(ref_real[g], ref_real[g], ref_imag[g] * ref_imag[g]), t_A2);
			cuda_atomic_add(&g_wdiff2s_XA[pixel], t_XA);
			cuda_atomic_add(&g_wdiff2s_AA[pixel], t_A2);
		}
		return;
	}
	else
	{
		XFLOAT sum_parts[WG], sum_XA[WG];
#pragma unroll
		for (int g = 0; g < WG; g++)
		{
			sum_parts[g] = (XFLOAT)0.0;
			sum_XA[g] = (XFLOAT)0.0;
		}
		for (int u = 0; u < nu; u++)
		{
			const unsigned m = s_m[u];
			const float2 v = g_tab[(size_t)s_t[u] * image_size + pixel];
			const XFLOAT trans_real = v.x;
			const XFLOAT trans_imag = v.y;
			if (TAB == 2)
			{
				XFLOAT cr, ci;
				translatePixel(x, y, s_tx[u], s_ty[u], img_real, img_imag, cr, ci);
				nmis += (__float_as_uint(cr) != __float_as_uint(v.x)) || (__float_as_uint(ci) != __float_as_uint(v.y));
			}
#pragma unroll
			for (int g = 0; g < WG; g++)
			{
				if (m & (1u << g))
				{
					const XFLOAT weight = s_w[g * translation_num + u];
					const XFLOAT diff_real = ref_real[g] - trans_real;
					const XFLOAT diff_imag = ref_imag[g] - trans_imag;
					sum_parts[g] = fmaf(weight, fmaf(diff_real, diff_real, diff_imag * diff_imag), sum_parts[g]);
					if (do_scale)
						sum_XA[g] = fmaf(weight, fmaf(ref_real[g], trans_real, ref_imag[g] * trans_imag), sum_XA[g]);
				}
			}
		}

		if (TAB == 2 && g_chk != nullptr)
		{
			atomicAdd(&g_chk[0], nmis);
			atomicAdd(&g_chk[1], (unsigned long long)nu);
		}

#pragma unroll
		for (int g = 0; g < WG; g++)
		{
			if (any & (1u << g))
			{
				const size_t i = (size_t)(o0 + g) * image_size + pixel;
				cuda_atomic_add(&g_wdiff2s_parts[i], sum_parts[g]);
				if (do_scale)
				{
					const XFLOAT sum_A2 = s_sum_w[g] * fmaf(ref_real[g], ref_real[g], ref_imag[g] * ref_imag[g]);
					cuda_atomic_add(&g_wdiff2s_XA[i], sum_XA[g]);
					cuda_atomic_add(&g_wdiff2s_AA[i], sum_A2);
				}
			}
		}
		return;
	}
}

namespace i86wg {

inline int groupSize()
{
	static const int g = [] {
		const char *e = std::getenv("RELION_I86_WGRP");
		const int v = (e && *e) ? std::atoi(e) : 8;
		return (v <= 1) ? 1 : (v >= 8 ? 8 : (v >= 4 ? 4 : 2));
	}();
	return g;
}

inline size_t smemBytes(int wg, unsigned long T, bool tabchk)
{
	return ((size_t)wg + 2 + (tabchk ? 2 : 0)) * T * sizeof(XFLOAT);
}

inline int fitGroup(int g, unsigned long T, bool tabchk)
{
	for (; g > 1; g /= 2)
		if (smemBytes(g, T, tabchk) <= i86tab::kMaxDynSmem)
			return g;
	return 1;
}

} // namespace i86wg
#endif /* !ACC_DOUBLE_PRECISION */

#endif /* CUDA_WAVG_KERNEL_CUH_ */
