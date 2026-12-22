#ifndef CUDA_HELPER_KERNELS_CUH_
#define CUDA_HELPER_KERNELS_CUH_

#include <cuda_runtime.h>
#include <curand.h>
#include <curand_kernel.h>
#include <vector>
#include <iostream>
#include <fstream>
#include <map>
#include <mutex>
#include <tuple>
#include <atomic>
#include <cmath>
#include "src/acc/cuda/cuda_settings.h"
#include "src/acc/cuda/cuda_kernels/cuda_device_utils.cuh"
#include "src/acc/acc_projector.h"
#include "src/acc/acc_projectorkernel_impl.h"

template<typename T>
__global__ void cuda_kernel_weights_exponent_coarse(
		T *g_pdf_orientation,
		bool *g_pdf_orientation_zeros,
		T *g_pdf_offset,
		bool *g_pdf_offset_zeros,
		T *g_weights,
		T g_min_diff2,
		int nr_coarse_orient,
		int nr_coarse_trans,
		size_t max_idx)
{
	const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if (idx < max_idx)
	{
		const int iorient = (int)(idx / (size_t)nr_coarse_trans);
		const int itrans  = (int)(idx - (size_t)iorient * (size_t)nr_coarse_trans);

		const T diff2 = g_weights[idx];
		if (diff2 < g_min_diff2 || g_pdf_orientation_zeros[iorient] || g_pdf_offset_zeros[itrans])
			g_weights[idx] = -99e99; // large negative number
		else
			g_weights[idx] = g_pdf_orientation[iorient] + g_pdf_offset[itrans] + g_min_diff2 - diff2;
	}
}

template<typename T>
__global__ void cuda_kernel_exponentiate(
		T *g_array,
		T add,
		size_t size)
{
	int idx = threadIdx.x + blockIdx.x*BLOCK_SIZE;
	if(idx < size)
	{
		T a = g_array[idx] + add;
#ifdef ACC_DOUBLE_PRECISION
		if (a < -700.)
			g_array[idx] = 0.f;
		else
			g_array[idx] = exp(a);
#else
		if (a < -88.f)
			g_array[idx] = 0.;
		else
			g_array[idx] = expf(a);
#endif
	}
}

template<bool DATA3D>
__global__ void cuda_kernel_collect2jobs(	XFLOAT *g_oo_otrans_x,          // otrans-size -> make const
											XFLOAT *g_oo_otrans_y,          // otrans-size -> make const
											XFLOAT *g_oo_otrans_z,          // otrans-size -> make const
											XFLOAT *g_myp_oo_otrans_x2y2z2, // otrans-size -> make const
											XFLOAT *g_i_weights,
											XFLOAT op_significant_weight,
											XFLOAT op_sum_weight,
											int   coarse_trans,
											int   oversamples_trans,
											int   oversamples_orient,
											int   oversamples,
											bool  do_ignore_pdf_direction,
											XFLOAT *g_o_weights,
											XFLOAT *g_thr_wsum_prior_offsetx_class,
											XFLOAT *g_thr_wsum_prior_offsety_class,
											XFLOAT *g_thr_wsum_prior_offsetz_class,
											XFLOAT *g_thr_wsum_sigma2_offset,
											unsigned long *d_rot_idx,
											unsigned long *d_trans_idx,
											unsigned long *d_job_idx,
											unsigned long *d_job_num
											)
{
	static_assert(SUMW_BLOCK_SIZE == 32, "cuda_kernel_collect2jobs expects 1 warp (32 threads) per block");
	const int bid = blockIdx.x;
	const int tid = threadIdx.x;
	const XFLOAT inv_sum_weight = (XFLOAT)1.0 / op_sum_weight;

	XFLOAT w_acc  = (XFLOAT)0.0;
	XFLOAT s2_acc = (XFLOAT)0.0;
	XFLOAT ox_acc = (XFLOAT)0.0;
	XFLOAT oy_acc = (XFLOAT)0.0;
	XFLOAT oz_acc = (XFLOAT)0.0;

	const long int base_pos = d_job_idx[bid];
	const int job_size = (int)d_job_num[bid];

	for (int i = tid; i < job_size; i += SUMW_BLOCK_SIZE)
	{
		const long int pos = base_pos + i;
		const XFLOAT weight_raw = __ldg(&g_i_weights[pos]);
		if (weight_raw >= op_significant_weight)
		{
			const XFLOAT weight = weight_raw * inv_sum_weight;
			const long int iy = d_trans_idx[pos];
			w_acc  += weight;
			s2_acc += weight * __ldg(&g_myp_oo_otrans_x2y2z2[iy]);
			ox_acc += weight * __ldg(&g_oo_otrans_x[iy]);
			oy_acc += weight * __ldg(&g_oo_otrans_y[iy]);
			if (DATA3D)
				oz_acc += weight * __ldg(&g_oo_otrans_z[iy]);
		}
	}

	// Single-warp shuffle reduction (zero shared memory, zero __syncthreads)
	#pragma unroll
	for (int offset = 16; offset > 0; offset >>= 1)
	{
		w_acc  += __shfl_down_sync(0xffffffff, w_acc,  offset);
		s2_acc += __shfl_down_sync(0xffffffff, s2_acc, offset);
		ox_acc += __shfl_down_sync(0xffffffff, ox_acc, offset);
		oy_acc += __shfl_down_sync(0xffffffff, oy_acc, offset);
		if (DATA3D)
			oz_acc += __shfl_down_sync(0xffffffff, oz_acc, offset);
	}

	if (tid == 0)
	{
		g_o_weights[bid]                    = w_acc;
		g_thr_wsum_sigma2_offset[bid]       = s2_acc;
		g_thr_wsum_prior_offsetx_class[bid] = ox_acc;
		g_thr_wsum_prior_offsety_class[bid] = oy_acc;
		if (DATA3D)
			g_thr_wsum_prior_offsetz_class[bid] = oz_acc;
	}
}

__global__ void cuda_kernel_exponentiate_weights_fine(
		XFLOAT *g_pdf_orientation,
		bool *g_pdf_orientation_zeros,
		XFLOAT *g_pdf_offset,
		bool *g_pdf_offset_zeros,
		XFLOAT *g_weights,
		XFLOAT min_diff2,
		int oversamples_orient,
		int oversamples_trans,
		unsigned long *d_rot_id,
		unsigned long *d_trans_idx,
		unsigned long *d_job_idx,
		unsigned long *d_job_num,
		long int job_num);

__global__ void cuda_kernel_initRND(unsigned long seed,
                                    curandState *States);

__global__ void cuda_kernel_RNDnormalDitributionComplexWithPowerModulation2D( ACCCOMPLEX *Image,
                                                                            curandState *States,
                                                                            long int xdim,
                                                                            XFLOAT * spectra);

__global__ void cuda_kernel_RNDnormalDitributionComplexWithPowerModulation3D( ACCCOMPLEX *Image,
                                                                            curandState *States,
                                                                            long int xdim,
                                                                            long int ydim,
                                                                            XFLOAT * spectra);

__global__ void cuda_kernel_softMaskOutsideMap(	XFLOAT *vol,
												long int vol_size,
												long int xdim,
												long int ydim,
												long int zdim,
												long int xinit,
												long int yinit,
												long int zinit,
												bool do_Mnoise,
												XFLOAT radius,
												XFLOAT radius_p,
												XFLOAT cosine_width	);

__global__ void cuda_kernel_softMaskBackgroundValue(	XFLOAT *vol,
														long int vol_size,
														long int xdim,
														long int ydim,
														long int zdim,
														long int xinit,
														long int yinit,
														long int zinit,
														XFLOAT radius,
														XFLOAT radius_p,
														XFLOAT cosine_width,
														XFLOAT *g_sum,
														XFLOAT *g_sum_bg);

__global__ void cuda_kernel_cosineFilter(	XFLOAT *vol,
											long int vol_size,
											long int xdim,
											long int ydim,
											long int zdim,
											long int xinit,
											long int yinit,
											long int zinit,
											bool do_snoise,
											XFLOAT *noise,
											XFLOAT radius,
											XFLOAT radius_p,
											XFLOAT cosine_width,
											XFLOAT sum_bg_total);

__global__ void cuda_kernel_cosineFilterFromSums(	XFLOAT *vol,
													long int vol_size,
													long int xdim,
													long int ydim,
													long int zdim,
													long int xinit,
													long int yinit,
													long int zinit,
													bool do_noise,
													XFLOAT *noise,
													XFLOAT radius,
													XFLOAT radius_p,
													XFLOAT cosine_width,
													const XFLOAT *g_sum,
													const XFLOAT *g_sum_bg,
													int n_sums);

__global__ void cuda_kernel_initOrientations(RFLOAT *pdfs, XFLOAT *pdf_orientation, bool *pdf_orientation_zeros, size_t sz);

//----------------------------------------------------------------------------
namespace CudaKernels
{

template <typename T>
__global__ void cuda_kernel_translate2D(	T * g_image_in,
											T * g_image_out,
											int image_size,
											int xdim,
											int ydim,
											int dx,
											int dy)
{
	int tid = threadIdx.x;
	int bid =  blockIdx.x;

	int x,y,xp,yp;
	int pixel=tid + bid*BLOCK_SIZE;
	int new_pixel;

	if(pixel<image_size)
	{
		x = pixel % xdim;
		y = (pixel-x) / (xdim);

		xp = x + dx;
		yp = y + dy;

		if( yp>=0 && xp>=0 && yp<ydim && xp<xdim)
		{
			new_pixel = yp*xdim + xp;
			if(new_pixel>=0 && new_pixel<image_size) // if displacement is negative, new_pixel could be less than 0
				g_image_out[new_pixel] = g_image_in[pixel];
		}
	}
}

template <typename T>
__global__ void cuda_kernel_translate3D(	T * g_image_in,
											T * g_image_out,
											int image_size,
											int xdim,
											int ydim,
											int zdim,
											int dx,
											int dy,
											int dz)
{
	int tid = threadIdx.x;
	int bid =  blockIdx.x;

	int x,y,z,xp,yp,zp,xy;
	int voxel=tid + bid*BLOCK_SIZE;
	int new_voxel;

	int xydim = xdim*ydim;

	if(voxel<image_size)
	{
		z =  voxel / xydim;
		zp = z + dz;

		xy = voxel % xydim;
		y =  xy / xdim;
		yp = y + dy;

		x =  xy % xdim;
		xp = x + dx;

		if( zp>=0 && yp>=0 && xp>=0 && zp<zdim && yp<ydim && xp<xdim)
		{
			new_voxel = zp*xydim +  yp*xdim + xp;
			if(new_voxel>=0 && new_voxel<image_size) // if displacement is negative, new_pixel could be less than 0
				g_image_out[new_voxel] = g_image_in[voxel];
		}
	}
}
} // namespace CudaKernels

//----------------------------------------------------------------------------
//__global__ void cuda_kernel_selfTranslate2D(	XFLOAT * g_image_in,
//												XFLOAT * g_image_out,
//												int image_size,
//												int xdim,
//												int ydim, //not used
//												int dx,
//												int dy);
//
//__global__ void cuda_kernel_selfTranslate3D(	XFLOAT * g_image_in,
//												XFLOAT * g_image_out,
//												int image_size,
//												int xdim,
//												int ydim,
//												int zdim, //not used
//												int dx,
//												int dy,
//												int dz);
//----------------------------------------------------------------------------
//__global__ void cuda_kernel_powerClass2D(	ACCCOMPLEX * g_image,
//											XFLOAT * g_spectrum,
//											int image_size,
//											int spectrum_size,
//											int xdim,
//											int ydim,
//											int res_limit,
//											XFLOAT * g_highres_Xi2);
//
//__global__ void cuda_kernel_powerClass3D(	ACCCOMPLEX * g_image,
//											XFLOAT * g_spectrum,
//											int image_size,
//											int spectrum_size,
//											int xdim,
//											int ydim,
//											int zdim,
//											int res_limit,
//											XFLOAT * g_highres_Xi2);

//----------------------------------------------------------------------------
__global__ void cuda_kernel_probRatio(  XFLOAT *d_Mccf,
										XFLOAT *d_Mpsi,
										XFLOAT *d_Maux,
										XFLOAT *d_Mmean,
										XFLOAT *d_Mstddev,
										int image_size,
										XFLOAT normfft,
										XFLOAT sum_ref_under_circ_mask,
										XFLOAT sum_ref2_under_circ_mask,
										XFLOAT expected_Pratio,
										int NpsiThisBatch,
										int startPsi,
										int totalPsis);

__global__ void cuda_kernel_rotateOnly(   ACCCOMPLEX *d_Faux,
						  	  	  	  	  XFLOAT psi,
						  	  			  AccProjectorKernel projector,
						  	  			  int startPsi);

__global__ void cuda_kernel_rotateAndCtf( ACCCOMPLEX *d_Faux,
						  	  	  	  	  XFLOAT *d_ctf,
						  	  	  	  	  XFLOAT psi,
						  	  			  AccProjectorKernel projector,
						  	  			  int startPsi = 0);

/*
 * Multiplies complex array A (in-place) by B, pixel-by-pixel, after conjugating A
 */
__global__ void cuda_kernel_convol_A(	 ACCCOMPLEX *d_A,
									 	 ACCCOMPLEX *d_B,
									 	 int image_size);

/*
 * Multiplies complex array A (in-place) by B, pixel-by-pixel, after conjugating A, writes to C
 */
__global__ void cuda_kernel_convol_A(	 ACCCOMPLEX *d_A,
									 	 ACCCOMPLEX *d_B,
									 	 ACCCOMPLEX *d_C,
									 	 int image_size);

/*
 * Multiplies many complex arrays A (in-place) by a single B, pixel-by-pixel, after conjugating A
 */
__global__ void cuda_kernel_batch_convol_A(	 ACCCOMPLEX *d_A,
									 	 	 ACCCOMPLEX *d_B,
									 	 	 int image_size);

/*
* Multiplies many complex arrays A (not in-place) by a single B, pixel-by-pixel, after conjugating A
*/
__global__ void cuda_kernel_batch_convol_A( ACCCOMPLEX *d_A,
								ACCCOMPLEX *d_B,
								ACCCOMPLEX *d_C,
								int image_size);

/*
 * Multiplies complex array A (in-place) by B, pixel-by-pixel, after conjugating B
 */
__global__ void cuda_kernel_convol_B(	 ACCCOMPLEX *d_A,
									 	 ACCCOMPLEX *d_B,
									 	 int image_size);

/*
 * Multiplies complex array A (in-place) by B, pixel-by-pixel, after conjugating B, writes to C
 */
__global__ void cuda_kernel_convol_B(	 ACCCOMPLEX *d_A,
									 	 ACCCOMPLEX *d_B,
									 	 ACCCOMPLEX *d_C,
									 	 int image_size);
/*
 * Multiplies many complex arrays A (in-place) by a single one B, pixel-by-pixel, after conjugating B
 */
__global__ void cuda_kernel_batch_convol_B(	 ACCCOMPLEX *d_A,
									 	 	 ACCCOMPLEX *d_B,
									 	 	 int image_size);

/*
 * Multiplies scalar array A by a scalar S
 *
 *  OUT[i] = A[i]*S
 */
template <typename T>
__global__ void cuda_kernel_multi( T *A,
								   T *OUT,
								   T S,
		  	  	  	  	  	  	   int image_size)
{
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	if(pixel<image_size)
		OUT[pixel] = A[pixel]*S;
}

namespace CudaKernels
{
/*
 * In place multiplies scalar array A by a scalar S
 *
 *  A[i] = A[i]*S
 */
template <typename T>
__global__ void cuda_kernel_multi(
		T *A,
		T S,
		int image_size)
{
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	if(pixel<image_size)
		A[pixel] = A[pixel]*S;
}

/*
 * In place add scalar S to scalar array A
 *
 *  A[i] = A[i]*S
 */
template <typename T>
__global__ void cuda_kernel_add(
		T *A,
		T S,
		int size)
{
	int pixel = threadIdx.x + blockIdx.x * blockDim.x;
	if (pixel < size)
		A[pixel] += S;
}
}

/*
 * Multiplies scalar array A by scalar array B and a scalar S, pixel-by-pixel
 *
 *  OUT[i] = A[i]*B[i]*S
 */
template <typename T>
__global__ void cuda_kernel_multi( T *A,
								   T *B,
								   T *OUT,
								   T S,
		  	  	  	  	  	  	   int image_size)
{
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	if(pixel<image_size)
		OUT[pixel] = A[pixel]*B[pixel]*S;
}

__global__ void cuda_kernel_finalizeMstddev( XFLOAT *Mstddev,
											 XFLOAT *aux,
											 XFLOAT S,
											 int image_size);

__global__ void cuda_kernel_invertMstddev( XFLOAT *Mstddev,
										   int image_size);

__global__ void cuda_kernel_cropCenter2D( const XFLOAT * __restrict__ src,
										  XFLOAT * __restrict__ dst,
										  int src_size,
										  int crop_size);

/*
 * In place squares array in place
 *
 *  A[i] = A[i]*A[i]
 */
__global__ void cuda_kernel_square(
		XFLOAT *A,
		int image_size);

/*
 * Casts on device so we can copy_to_host directly into a multidimarray.
 */
template <typename T1, typename T2 >
__global__ void cuda_kernel_cast(
		T1 *IN,
		T2 *OUT,
		int size)
{
	int pixel = threadIdx.x + blockIdx.x*BLOCK_SIZE;
	if(pixel<size)
		OUT[pixel] = IN[pixel];
}

template<bool do_highpass>
__global__ void cuda_kernel_frequencyPass(
										ACCCOMPLEX *A,
										long int ori_size,
										size_t Xdim,
										size_t Ydim,
										size_t Zdim,
										XFLOAT edge_low,
										XFLOAT edge_width,
										XFLOAT edge_high,
										XFLOAT angpix,
										int image_size)
{
	int texel = threadIdx.x + blockIdx.x*BLOCK_SIZE;

	int z = texel / (Xdim*Ydim);
	int xy = (texel - z*Xdim*Ydim);
	int y = xy / Xdim;

	int xp = xy - y*Xdim;

	int zp = ( z<Xdim ? z : z-Zdim );
	int yp = ( y<Xdim ? y : y-Ydim );

	int r2 = xp*xp + yp*yp + zp*zp;

	RFLOAT res;
	if(texel<image_size)
	{
		res = sqrt((RFLOAT)r2)/(RFLOAT)ori_size;

		if(do_highpass) //highpass
		{
			if (res < edge_low) //highpass => lows are dead
			{
				A[texel].x = 0.;
				A[texel].y = 0.;
			}
			else if (res < edge_high) //highpass => medium lows are almost dead
			{
				XFLOAT mul = 0.5 - 0.5 * cos( PI * (res-edge_low)/edge_width);
				A[texel].x *= mul;
				A[texel].y *= mul;
			}
		}
		else //lowpass
		{
			if (res > edge_high) //lowpass => highs are dead
			{
				A[texel].x = 0.;
				A[texel].y = 0.;
			}
			else if (res > edge_low) //lowpass => medium highs are almost dead
			{
				XFLOAT mul = 0.5 + 0.5 * cos( PI * (res-edge_low)/edge_width);
				A[texel].x *= mul;
				A[texel].y *= mul;
			}
		}
	}
}

template<bool DATA3D>
__global__ void cuda_kernel_powerClass(		ACCCOMPLEX * g_image,
											XFLOAT * g_spectrum,
											int image_size,
											int spectrum_size,
											int xdim,
											int ydim,
											int zdim,
											int res_limit,
											XFLOAT * g_highres_Xi2)
{
	const int tid = threadIdx.x;
	const int bid = blockIdx.x;
	constexpr int NUM_WARPS = POWERCLASS_BLOCK_SIZE / 32;

	__shared__ XFLOAT s_highres_Xi2[NUM_WARPS];
	XFLOAT xi2_val = (XFLOAT)0.0;

	const int xydim = xdim * ydim;
	const int voxel = tid + bid * POWERCLASS_BLOCK_SIZE;

	if (voxel < image_size)
	{
		int x, y, d;
		bool coords_in_range;
		if (DATA3D)
		{
			int z = voxel / xydim;
			int xy = voxel - z * xydim;
			y = xy / xdim;
			x = xy - y * xdim;

			y = (y < xdim) ? y : (y - ydim);
			z = (z < xdim) ? z : (z - zdim);

			d = x * x + y * y + z * z;
			coords_in_range = !(x == 0 && y < 0 && z < 0);
		}
		else
		{
			y = voxel / xdim;
			x = voxel - y * xdim;

			y = (y < xdim) ? y : (y - ydim);
			d = x * x + y * y;
			coords_in_range = !(x == 0 && y < 0);
		}

#if defined(ACC_DOUBLE_PRECISION)
		int ires = __double2int_rn(sqrt((XFLOAT)d));
#else
		int ires = __float2int_rn(sqrtf((XFLOAT)d));
#endif
		if (ires > 0 && ires < spectrum_size && coords_in_range)
		{
			const ACCCOMPLEX c = g_image[voxel];
			const XFLOAT normFaux = c.x * c.x + c.y * c.y;
			cuda_atomic_add(&g_spectrum[ires], normFaux);
			if (ires >= res_limit)
				xi2_val = normFaux;
		}
	}

	#pragma unroll
	for (int offset = 16; offset > 0; offset >>= 1)
		xi2_val += __shfl_down_sync(0xffffffff, xi2_val, offset);

	if ((tid & 31) == 0)
		s_highres_Xi2[tid >> 5] = xi2_val;
	__syncthreads();

	if (tid == 0)
	{
		XFLOAT total_xi2 = (XFLOAT)0.0;
		#pragma unroll
		for (int w = 0; w < NUM_WARPS; w++)
			total_xi2 += s_highres_Xi2[w];
		if (total_xi2 != (XFLOAT)0.0)
			cuda_atomic_add(&g_highres_Xi2[0], total_xi2);
	}
}

template<bool invert>
__global__ void cuda_kernel_make_eulers_2D(
		XFLOAT *alphas,
		XFLOAT *eulers,
		unsigned orientation_num)
{
	unsigned oid = blockIdx.x * blockDim.x + threadIdx.x; //Orientation id

	if (oid >= orientation_num)
		return;

	XFLOAT ca, sa;
	XFLOAT a = alphas[oid] * (XFLOAT)PI / (XFLOAT)180.0;

#ifdef ACC_DOUBLE_PRECISION
	sincos(a, &sa, &ca);
#else
	sincosf(a, &sa, &ca);
#endif

	if(!invert)
	{
		eulers[9 * oid + 0] = ca;//00
		eulers[9 * oid + 1] = sa;//01
		eulers[9 * oid + 2] = 0 ;//02
		eulers[9 * oid + 3] =-sa;//10
		eulers[9 * oid + 4] = ca;//11
		eulers[9 * oid + 5] = 0 ;//12
		eulers[9 * oid + 6] = 0 ;//20
		eulers[9 * oid + 7] = 0 ;//21
		eulers[9 * oid + 8] = 1 ;//22
	}
	else
	{
		eulers[9 * oid + 0] = ca;//00
		eulers[9 * oid + 1] =-sa;//10
		eulers[9 * oid + 2] = 0 ;//20
		eulers[9 * oid + 3] = sa;//01
		eulers[9 * oid + 4] = ca;//11
		eulers[9 * oid + 5] = 0 ;//21
		eulers[9 * oid + 6] = 0 ;//02
		eulers[9 * oid + 7] = 0 ;//12
		eulers[9 * oid + 8] = 1 ;//22
	}
}

template<bool invert, bool doL, bool doR>
__global__ void cuda_kernel_make_eulers_3D(
		XFLOAT *alphas,
		XFLOAT *betas,
		XFLOAT *gammas,
		XFLOAT *eulers,
		unsigned orientation_num,
		XFLOAT *L,
		XFLOAT *R)
{
	XFLOAT a(0.f),b(0.f),g(0.f), A[9],B[9];
	XFLOAT ca, sa, cb, sb, cg, sg, cc, cs, sc, ss;

	unsigned oid = blockIdx.x * blockDim.x + threadIdx.x; //Orientation id

	if (oid >= orientation_num)
		return;

	for (int i = 0; i < 9; i ++)
		B[i] = (XFLOAT) 0.f;

	a = alphas[oid] * (XFLOAT)PI / (XFLOAT)180.0;
	b = betas[oid]  * (XFLOAT)PI / (XFLOAT)180.0;
	g = gammas[oid] * (XFLOAT)PI / (XFLOAT)180.0;

#ifdef ACC_DOUBLE_PRECISION
	sincos(a, &sa, &ca);
	sincos(b,  &sb, &cb);
	sincos(g, &sg, &cg);
#else
	sincosf(a, &sa, &ca);
	sincosf(b,  &sb, &cb);
	sincosf(g, &sg, &cg);
#endif

	cc = cb * ca;
	cs = cb * sa;
	sc = sb * ca;
	ss = sb * sa;

	A[0] = ( cg * cc - sg * sa);//00
	A[1] = ( cg * cs + sg * ca);//01
	A[2] = (-cg * sb )         ;//02
	A[3] = (-sg * cc - cg * sa);//10
	A[4] = (-sg * cs + cg * ca);//11
	A[5] = ( sg * sb )         ;//12
	A[6] = ( sc )              ;//20
	A[7] = ( ss )              ;//21
	A[8] = ( cb )              ;//22

	if (doR)
	{
		for (int i = 0; i < 9; i++)
			B[i] = 0.f;

		for (int i = 0; i < 3; i++)
			for (int j = 0; j < 3; j++)
				for (int k = 0; k < 3; k++)
					B[i * 3 + j] += A[i * 3 + k] * R[k * 3 + j];
	}
	else
		for (int i = 0; i < 9; i++)
			B[i] = A[i];

	if (doL)
	{
		if (doR)
			for (int i = 0; i < 9; i++)
				A[i] = B[i];

		for (int i = 0; i < 9; i++)
			B[i] = 0.f;

		for (int i = 0; i < 3; i++)
			for (int j = 0; j < 3; j++)
				for (int k = 0; k < 3; k++)
					B[i * 3 + j] += L[i * 3 + k] * A[k * 3 + j];
	}

	if(invert)
	{

		if (doL) // this could have anisotropy, so inverse neq transpose!!!
		{
			XFLOAT det = B[0] * (B[4] * B[8] - B[7] * B[5])
			           - B[1] * (B[3] * B[8] - B[6] * B[5])
			           + B[2] * (B[3] * B[7] - B[6] * B[4]);
			XFLOAT inv_det = (XFLOAT)1.0 / det;

			eulers[9 * oid + 0] = (B[4] * B[8] - B[7] * B[5]) * inv_det;
			eulers[9 * oid + 1] = (B[7] * B[2] - B[1] * B[8]) * inv_det;
			eulers[9 * oid + 2] = (B[1] * B[5] - B[4] * B[2]) * inv_det;
			eulers[9 * oid + 3] = (B[5] * B[6] - B[8] * B[3]) * inv_det;
			eulers[9 * oid + 4] = (B[8] * B[0] - B[2] * B[6]) * inv_det;
			eulers[9 * oid + 5] = (B[2] * B[3] - B[5] * B[0]) * inv_det;
			eulers[9 * oid + 6] = (B[3] * B[7] - B[6] * B[4]) * inv_det;
			eulers[9 * oid + 7] = (B[6] * B[1] - B[0] * B[7]) * inv_det;
			eulers[9 * oid + 8] = (B[0] * B[4] - B[3] * B[1]) * inv_det;
		}
		else
		{

			eulers[9 * oid + 0] = B[0];//00
			eulers[9 * oid + 1] = B[3];//01
			eulers[9 * oid + 2] = B[6];//02
			eulers[9 * oid + 3] = B[1];//10
			eulers[9 * oid + 4] = B[4];//11
			eulers[9 * oid + 5] = B[7];//12
			eulers[9 * oid + 6] = B[2];//20
			eulers[9 * oid + 7] = B[5];//21
			eulers[9 * oid + 8] = B[8];//22
		}
	}
	else
	{
		eulers[9 * oid + 0] = B[0];//00
		eulers[9 * oid + 1] = B[1];//10
		eulers[9 * oid + 2] = B[2];//20
		eulers[9 * oid + 3] = B[3];//01
		eulers[9 * oid + 4] = B[4];//11
		eulers[9 * oid + 5] = B[5];//21
		eulers[9 * oid + 6] = B[6];//02
		eulers[9 * oid + 7] = B[7];//12
		eulers[9 * oid + 8] = B[8];//22
	}
}

#define INIT_VALUE_BLOCK_SIZE 512
template< typename T>
__global__ void cuda_kernel_init_complex_value(
		T *data,
		XFLOAT value,
		size_t size)
{
	size_t idx = blockIdx.x * INIT_VALUE_BLOCK_SIZE + threadIdx.x;
	if (idx < size)
	{
		data[idx].x = value;
		data[idx].y = value;
	}
}

template< typename T>
__global__ void cuda_kernel_init_value(
		T *data,
		T value,
		size_t size)
{
	size_t idx = blockIdx.x * INIT_VALUE_BLOCK_SIZE + threadIdx.x;
	if (idx < size)
		data[idx] = value;
}

#define WEIGHT_MAP_BLOCK_SIZE 512
__global__ void cuda_kernel_allweights_to_mweights(
		unsigned long * d_iorient,
		XFLOAT * d_allweights,
		XFLOAT * d_mweights,
		unsigned long orientation_num,
		unsigned long translation_num,
        int block_size
		);

#define OVER_THRESHOLD_BLOCK_SIZE 512
template< typename T>
__global__ void cuda_kernel_array_over_threshold(
		T *data,
		bool *passed,
		T threshold,
		size_t size)
{
	size_t idx = blockIdx.x * OVER_THRESHOLD_BLOCK_SIZE + threadIdx.x;
	if (idx < size)
	{
		if (data[idx] >= threshold)
			passed[idx] = true;
		else
			passed[idx] = false;
	}
}

#define FIND_IN_CUMULATIVE_BLOCK_SIZE 512
template< typename T>
__global__ void cuda_kernel_find_threshold_idx_in_cumulative(
		const T *data,
		T threshold,
		size_t size_m1, //data size minus 1
		size_t *idx)
{
	if (threadIdx.x != 0 || blockIdx.x != 0)
		return;
	if (!(size_m1 > 0 && data[0] <= threshold && threshold < data[size_m1]))
	{
		idx[0] = 0;
		return;
	}
	size_t lo = 0;
	size_t hi = size_m1;
	while (lo + 1 < hi)
	{
		size_t mid = lo + ((hi - lo) >> 1);
		if (data[mid] <= threshold)
			lo = mid;
		else
			hi = mid;
	}
	idx[0] = hi;
}

#define WINDOW_FT_BLOCK_SIZE 128
template<bool check_max_r2>
__global__ void cuda_kernel_window_fourier_transform(
		XFLOAT *g_in_real,
		XFLOAT *g_in_imag,
		XFLOAT *g_out_real,
		XFLOAT *g_out_imag,
		unsigned iX, unsigned iY, unsigned iZ, unsigned iYX, //Input dimensions
		unsigned oX, unsigned oY, unsigned oZ, unsigned oYX, //Output dimensions
		unsigned max_idx,
		unsigned max_r2 = 0
		)
{
	unsigned n = threadIdx.x + WINDOW_FT_BLOCK_SIZE * blockIdx.x;
	long int image_offset = oX*oY*oZ*blockIdx.y;
	if (n >= max_idx) return;

	int k, i, kp, ip, jp;

	if (check_max_r2)
	{
		k = n / (iX * iY);
		i = (n % (iX * iY)) / iX;

		kp = k < iX ? k : k - iZ;
		ip = i < iX ? i : i - iY;
		jp = n % iX;

		if (kp*kp + ip*ip + jp*jp > max_r2)
			return;
	}
	else
	{
		k = n / (oX * oY);
		i = (n % (oX * oY)) / oX;

		kp = k < oX ? k : k - oZ;
		ip = i < oX ? i : i - oY;
		jp = n % oX;
	}

	g_out_real[(kp < 0 ? kp + oZ : kp) * oYX + (ip < 0 ? ip + oY : ip)*oX + jp + image_offset] = g_in_real[(kp < 0 ? kp + iZ : kp)*iYX + (ip < 0 ? ip + iY : ip)*iX + jp + image_offset];
	g_out_imag[(kp < 0 ? kp + oZ : kp) * oYX + (ip < 0 ? ip + oY : ip)*oX + jp + image_offset] = g_in_imag[(kp < 0 ? kp + iZ : kp)*iYX + (ip < 0 ? ip + iY : ip)*iX + jp + image_offset];
}

#define WINDOW_FT_BLOCK_SIZE 128
template<bool check_max_r2>
__global__ void cuda_kernel_window_fourier_transform(
		ACCCOMPLEX *g_in,
		ACCCOMPLEX *g_out,
		size_t iX, size_t iY, size_t iZ, size_t iYX, //Input dimensions
		size_t oX, size_t oY, size_t oZ, size_t oYX, //Output dimensions
		size_t max_idx,
		size_t max_r2 = 0
		)
{
	size_t n = threadIdx.x + WINDOW_FT_BLOCK_SIZE * blockIdx.x;
	size_t oOFF = oX*oY*oZ*blockIdx.y;
	size_t iOFF = iX*iY*iZ*blockIdx.y;
	if (n >= max_idx) return;

	long int k, i, kp, ip, jp;

	if (check_max_r2)
	{
		k = n / (iX * iY);
		i = (n % (iX * iY)) / iX;

		kp = k < iX ? k : k - iZ;
		ip = i < iX ? i : i - iY;
		jp = n % iX;

		if (kp*kp + ip*ip + jp*jp > max_r2)
			return;
	}
	else
	{
		k = n / (oX * oY);
		i = (n % (oX * oY)) / oX;

		kp = k < oX ? k : k - oZ;
		ip = i < oX ? i : i - oY;
		jp = n % oX;
	}

	long int  in_idx = (kp < 0 ? kp + iZ : kp) * iYX + (ip < 0 ? ip + iY : ip)*iX + jp;
	long int out_idx = (kp < 0 ? kp + oZ : kp) * oYX + (ip < 0 ? ip + oY : ip)*oX + jp;
	g_out[out_idx + oOFF] =  g_in[in_idx + iOFF];
}

#define NEAREST_NEIGHBOUR 0
#define TRILINEAR 1
__global__ void cuda_kernel_griddingCorrect(RFLOAT *vol, int interpolator, RFLOAT rrval, RFLOAT r_min_nn,
											size_t iX, size_t iY, size_t iZ);

template <typename T>
__global__ void cuda_kernel_window_transform(
				T *d_in, T *d_out,
				int iszX, int iszY, int iszZ,  //Input dimensions
				int oftX, int oftY, int oftZ, int oszX, int oszY, int oszZ  //Output dimensions
				)
{
	int idx = blockIdx.x*blockDim.x + threadIdx.x;
	int idy = blockIdx.y*blockDim.y + threadIdx.y;
	int idz = blockIdx.z*blockDim.z + threadIdx.z;

	if(idx < oszX && idy < oszY && idz <oszZ){
		if( (idx>=oftX) && (idx<oftX+iszX) &&
			(idy>=oftY) && (idy<oftY+iszY) &&
			(idz>=oftZ) && (idz<oftZ+iszZ))
		{
			d_out[idz*oszX*oszY + idy*oszX + idx] = d_in[(idz - oftZ)*iszX*iszY+(idy - oftY)*iszX+(idx - oftX)];
		}
		else
		{
			d_out[idz*oszX*oszY + idy*oszX + idx] = 0.0;
		}
	}
}

template <typename T>
__global__ void cuda_kernel_centerFFT_2D(T *img_in,
										 int image_size,
										 int xdim,
										 int ydim,
										 int xshift,
										 int yshift)
{
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	long int image_offset = image_size*blockIdx.y;

	if(pixel<(image_size/2))
	{
		int y = pixel / xdim;
		int x = pixel - y * xdim;

		int xp = (x + xshift + xdim)%xdim;
		int yp = (y + yshift + ydim)%ydim;
		int n_pixel = yp*xdim + xp;

		T buffer                       = img_in[image_offset + n_pixel];
		img_in[image_offset + n_pixel] = img_in[image_offset + pixel];
		img_in[image_offset + pixel]   = buffer;
	}
}
template __global__ void cuda_kernel_centerFFT_2D<double>(double*, int, int, int, int, int);
template __global__ void cuda_kernel_centerFFT_2D<float>(float*, int, int, int, int, int);

template <typename T>
__global__ void cuda_kernel_centerFFT_3D(T *img_in,
										 int image_size,
										 int xdim,
										 int ydim,
										 int zdim,
										 int xshift,
										 int yshift,
									 	 int zshift)
{
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	long int image_offset = image_size*blockIdx.y;

	int xydim = xdim*ydim;
	if(pixel<(image_size/2))
	{
		int z = pixel / xydim;
		int xy = pixel - z * xydim;
		int y = xy / xdim;
		int x = xy - y * xdim;

		int xp = (x + xshift + xdim)%xdim;
		int yp = (y + yshift + ydim)%ydim;
		int zp = (z + zshift + zdim)%zdim;

		int n_pixel = zp*xydim + yp*xdim + xp;

		T buffer                       = img_in[image_offset + n_pixel];
		img_in[image_offset + n_pixel] = img_in[image_offset + pixel];
		img_in[image_offset + pixel]   = buffer;
	}
}

template __global__ void cuda_kernel_centerFFT_3D<double>(double*, int, int, int, int, int, int, int);
template __global__ void cuda_kernel_centerFFT_3D<float>(float*, int, int, int, int, int, int, int);

template <typename T>
__global__ void cuda_kernel_centerFFTbySign(T *img_in,
										 int xdim,
										 int ydim,
										 int zdim)
{
	int x = threadIdx.x + blockIdx.x*blockDim.x;
	int y = threadIdx.y + blockIdx.y*blockDim.y;
	int z = threadIdx.z + blockIdx.z*blockDim.z;

	int pixel = z*xdim*ydim + y*xdim + x;
	if(x<xdim && y<ydim && z<zdim)
	{
		if((x ^ y ^ z)&1) // i.e. (x + y + z) is an odd number
		{
			img_in[pixel].x *= -1;
			img_in[pixel].y *= -1;
		}
	}
}

template __global__ void cuda_kernel_centerFFTbySign<double2>(double2*, int, int, int);
template __global__ void cuda_kernel_centerFFTbySign<float2>(float2*, int, int, int);

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
#else
__device__ double atomicAdd(double* address, double val)
{
    unsigned long long int* address_as_ull = (unsigned long long int*)address;
    unsigned long long int old = *address_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed,
                __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
}
#endif

template <typename T>
__global__ void cuda_kernel_calcPowerSpectrum(T *dFaux, int padoridim, T *ddata, int data_sz, RFLOAT *dpower_spectrum, RFLOAT *dcounter,
											  int max_r2, int min_r2, RFLOAT normfft, RFLOAT padding_factor, RFLOAT weight,
											  RFLOAT *dfourier_mask, int fx, int fy, int fz, bool do_fourier_mask)
{
	int idx = blockIdx.x*blockDim.x + threadIdx.x;
	int idy = blockIdx.y*blockDim.y + threadIdx.y;
	int idz = blockIdx.z*blockDim.z + threadIdx.z;
	int XSIZE = padoridim/2+1;
	int dx, dxy;
	dx = (data_sz/2+1);
	dxy = (blockDim.z != 1)? data_sz*dx:0;

	if(idx<XSIZE && idy<padoridim && idz<padoridim)
	{
		int jp = idx;
		int ip = (idy<XSIZE)? idy:idy-padoridim;
		int kp = (idz<XSIZE)? idz:idz-padoridim;
		int r2 = kp*kp + ip*ip + jp*jp;
		// The Fourier Transforms are all "normalised" for 2D transforms of size = ori_size x ori_size
		if (r2 <= max_r2)
		{
			//if (do_fourier_mask) weight = FFTW_ELEM(*fourier_mask, ROUND(kp/padding_factor), ROUND(ip/padding_factor), ROUND(jp/padding_factor));
			if (do_fourier_mask)
			{
				int lkp = ROUND(kp/padding_factor);
				int lip = ROUND(ip/padding_factor);
				int ljp = ROUND(jp/padding_factor);
				lkp = (lkp < 0) ? (lkp + fz) : (lkp);
				lip = (lip < 0) ? (lip + fy) : (lip);
				weight = dfourier_mask[lkp*fy*fx + lip*fx + ljp];
			}
			// Set data array
			RFLOAT norm;
			T val;
			val = dFaux[idz*XSIZE*padoridim + idy*XSIZE + idx];
			val.x *= normfft; val.y *= normfft;
			val.x *= weight;  val.y *= weight;
			//A3D_ELEM(data, kp, ip, jp) = weight*DIRECT_A3D_ELEM(Faux, k, i, j) * normfft;
			ddata[(kp+data_sz/2)*dxy + (ip+data_sz/2)*dx+ (jp)] = val; 

			// Calculate power spectrum
			int ires = ROUND( sqrt((RFLOAT)r2) / padding_factor );
			// Factor two because of two-dimensionality of the complex plane
			norm = val.x*val.x + val.y*val.y;
			norm /= 2.;
			atomicAdd(dpower_spectrum+ires, norm);   //DIRECT_A1D_ELEM(power_spectrum, ires) += norm(A3D_ELEM(data, kp, ip, jp)) / 2.;
			atomicAdd(dcounter+ires,weight);  //DIRECT_A1D_ELEM(counter, ires) += weight;
			// Apply high pass filter of the reference only after calculating the power spectrum
			val.x = val.y = 0.;
			if (r2 <= min_r2)
				ddata[(kp+data_sz/2)*dxy + (ip+data_sz/2)*dx + (jp)] = val;  //A3D_ELEM(data, kp, ip, jp) = 0;
		}
	}
}

template __global__ void cuda_kernel_calcPowerSpectrum(double2*, int, double2*, int , RFLOAT*, RFLOAT*, int, int, RFLOAT, RFLOAT, RFLOAT,
											  RFLOAT*, int, int, int, bool);
template __global__ void cuda_kernel_calcPowerSpectrum(float2*, int, float2*, int , RFLOAT*, RFLOAT*, int, int, RFLOAT, RFLOAT, RFLOAT,
											  RFLOAT*, int, int, int, bool);

// Fused scale(1/N^d) + CenterFFTbySign + ddata window + block shared-memory radial power spectrum histogram
template <typename T>
__global__ void cuda_kernel_calcPowerSpectrumFused(
	const T * __restrict__ dFaux,
	int padoridim,
	T * __restrict__ ddata,
	int data_sz,
	RFLOAT * __restrict__ dpower_spectrum,
	RFLOAT * __restrict__ dcounter,
	int spec_sz,
	int max_r2,
	int min_r2,
	RFLOAT combined_scale, // normfft / (RFLOAT)(padoridim^ref_dim)
	RFLOAT padding_factor,
	const RFLOAT * __restrict__ dfourier_mask,
	int fx, int fy, int fz,
	bool do_fourier_mask,
	bool is3D,
	bool use_smem)
{
	extern __shared__ RFLOAT smem_hist[];
	RFLOAT *s_ps = smem_hist;
	RFLOAT *s_cnt = smem_hist + spec_sz;

	if (use_smem)
	{
		for (int s = threadIdx.x; s < spec_sz; s += blockDim.x)
		{
			s_ps[s] = (RFLOAT)0.0;
			s_cnt[s] = (RFLOAT)0.0;
		}
		__syncthreads();
	}

	const int XSIZE = padoridim / 2 + 1;
	const int dx = data_sz / 2 + 1;
	const size_t dxy = is3D ? (static_cast<size_t>(data_sz) * static_cast<size_t>(dx)) : 0ULL;
	const size_t faux_xy = static_cast<size_t>(padoridim) * static_cast<size_t>(XSIZE);

	const int max_r = (int)floor(sqrt((double)max_r2));
	const int neg_lim = padoridim - XSIZE;
	const int pos_lim = XSIZE - 1;
	const int kp_min = is3D ? -((max_r < neg_lim) ? max_r : neg_lim) : 0;
	const int kp_max = is3D ?  ((max_r < pos_lim) ? max_r : pos_lim) : 0;
	const int ip_min = -((max_r < neg_lim) ? max_r : neg_lim);
	const int ip_max =  ((max_r < pos_lim) ? max_r : pos_lim);
	const int jp_max =  ((max_r < pos_lim) ? max_r : pos_lim);

	const int nk = kp_max - kp_min + 1;
	const int ni = ip_max - ip_min + 1;
	const int nj = jp_max + 1;
	const size_t box_total = static_cast<size_t>(nk) * static_cast<size_t>(ni) * static_cast<size_t>(nj);
	const size_t plane_ij = static_cast<size_t>(ni) * static_cast<size_t>(nj);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const RFLOAT inv_pad = (RFLOAT)1.0 / padding_factor;

	for (size_t linear = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < box_total; linear += stride)
	{
		const int kk = static_cast<int>(linear / plane_ij);
		const size_t rem = linear - static_cast<size_t>(kk) * plane_ij;
		const int ii = static_cast<int>(rem / static_cast<size_t>(nj));
		const int jp = static_cast<int>(rem - static_cast<size_t>(ii) * static_cast<size_t>(nj));
		const int kp = kp_min + kk;
		const int ip = ip_min + ii;
		const int r2 = kp * kp + ip * ip + jp * jp;
		if (r2 > max_r2)
			continue;

		const int idz = (kp < 0) ? (kp + padoridim) : kp;
		const int idy = (ip < 0) ? (ip + padoridim) : ip;
		const int idx = jp;

		RFLOAT w = (RFLOAT)1.0;
		if (do_fourier_mask)
		{
			int lkp = ROUND(kp * inv_pad);
			int lip = ROUND(ip * inv_pad);
			int ljp = ROUND(jp * inv_pad);
			lkp = (lkp < 0) ? (lkp + fz) : lkp;
			lip = (lip < 0) ? (lip + fy) : lip;
			w = dfourier_mask[(static_cast<size_t>(lkp) * fy + lip) * fx + ljp];
		}

		T val = dFaux[static_cast<size_t>(idz) * faux_xy + static_cast<size_t>(idy) * XSIZE + idx];
		const RFLOAT sign = (((idx + idy + idz) & 1) != 0) ? (RFLOAT)(-1.0) : (RFLOAT)(1.0);
		const RFLOAT mult = combined_scale * sign * w;
		val.x *= mult;
		val.y *= mult;

		const size_t dst_idx = static_cast<size_t>(kp + data_sz / 2) * dxy
		                     + static_cast<size_t>(ip + data_sz / 2) * static_cast<size_t>(dx)
		                     + static_cast<size_t>(jp);
		if (r2 <= min_r2)
		{
			T z;
			z.x = (RFLOAT)0.0;
			z.y = (RFLOAT)0.0;
			ddata[dst_idx] = z;
		}
		else
		{
			ddata[dst_idx] = val;
		}

		const int ires = ROUND(sqrt((RFLOAT)r2) * inv_pad);
		if (ires >= 0 && ires < spec_sz)
		{
			const RFLOAT norm = (val.x * val.x + val.y * val.y) * (RFLOAT)0.5;
			if (use_smem)
			{
				atomicAdd(&s_ps[ires], norm);
				atomicAdd(&s_cnt[ires], w);
			}
			else
			{
				atomicAdd(dpower_spectrum + ires, norm);
				atomicAdd(dcounter + ires, w);
			}
		}
	}

	if (use_smem)
	{
		__syncthreads();
		for (int s = threadIdx.x; s < spec_sz; s += blockDim.x)
		{
			if (s_ps[s] != (RFLOAT)0.0)
				atomicAdd(dpower_spectrum + s, s_ps[s]);
			if (s_cnt[s] != (RFLOAT)0.0)
				atomicAdd(dcounter + s, s_cnt[s]);
		}
	}
}

template __global__ void cuda_kernel_calcPowerSpectrumFused(const double2*, int, double2*, int, RFLOAT*, RFLOAT*, int, int, int, RFLOAT, RFLOAT, const RFLOAT*, int, int, int, bool, bool, bool);
template __global__ void cuda_kernel_calcPowerSpectrumFused(const float2*, int, float2*, int, RFLOAT*, RFLOAT*, int, int, int, RFLOAT, RFLOAT, const RFLOAT*, int, int, int, bool, bool, bool);

__global__ void cuda_kernel_updatePowerSpectrum(RFLOAT *dcounter, RFLOAT *dpower_spectrum, int sz);

// ============================================================================
// Wave 2B (STA Mode A): Batched GPU 2D CTF evaluation matching CTF::getFftwImage
// ============================================================================
struct TomoCtf2DParams
{
	double K1_Axx;
	double K1_2Axy;
	double K1_Ayy;
	double K2;
	double K4;
	double gamma_const; // -K5 - K3
	double scale;
	double dose;
};

static __global__ void cuda_kernel_get_ctf_2d_tomo(
		const TomoCtf2DParams * __restrict__ g_params,
		double * __restrict__ g_out,
		int nr_images,
		int rxdim,
		int rydim,
		double inv_xs,
		double inv_ys,
		int has_mag,
		double M00, double M01, double M10, double M11,
		int do_abs,
		int do_only_flip_phases,
		int do_intact_until_first_peak,
		int ctf_premultiplied)
{
	const int nF = rxdim * rydim;
	const int idx = blockIdx.x * blockDim.x + threadIdx.x;
	const int tilt = blockIdx.y;
	if (idx >= nF || tilt >= nr_images)
		return;

	const int i = idx / rxdim;
	const int j = idx - i * rxdim;
	const int ip = (i < rxdim) ? i : (i - rydim);

	double x = (double)j * inv_xs;
	double y = (double)ip * inv_ys;
	if (has_mag)
	{
		const double xd = M00 * x + M01 * y;
		const double yd = M10 * x + M11 * y;
		x = xd;
		y = yd;
	}

	const TomoCtf2DParams p = g_params[tilt];
	const double u2 = x * x + y * y;
	const double gamma = p.K1_Axx * x * x + p.K1_2Axy * x * y + p.K1_Ayy * y * y
	                   + p.K2 * (u2 * u2) + p.gamma_const;

	double retval;
	if (do_intact_until_first_peak && fabs(gamma) < 1.57079632679489661923)
		retval = 1.0;
	else
		retval = -sin(gamma);

	if (p.dose >= 0.0)
	{
		if (u2 > 0.0)
		{
			const double d0 = 0.245 * pow(u2, -0.8325) + 2.81;
			retval *= exp(-0.5 * p.dose / d0);
		}
	}
	else if (p.K4 != 0.0)
	{
		retval *= exp(p.K4 * u2);
	}

	if (do_abs)
		retval = fabs(retval);
	else if (do_only_flip_phases)
		retval = (retval < 0.0) ? -1.0 : 1.0;

	retval *= p.scale;
	if (fabs(retval) < 1e-8)
		retval = (retval >= 0.0) ? 1e-8 : -1e-8;
	if (ctf_premultiplied)
		retval *= retval;

	g_out[(size_t)tilt * (size_t)nF + (size_t)idx] = retval;
}

static __device__ __forceinline__ double tomoAtomicAddDouble(double *address, double val)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600)
	return atomicAdd(address, val);
#else
	unsigned long long int *address_as_ull = (unsigned long long int *)address;
	unsigned long long int old = *address_as_ull, assumed;
	do
	{
		assumed = old;
		old = atomicCAS(address_as_ull, assumed,
		                __double_as_longlong(val + __longlong_as_double(assumed)));
	}
	while (assumed != old);
	return __longlong_as_double(old);
#endif
}

// ============================================================================
// STA-1a (Mode A --stack2d): FP64 GPU accumulation of thr_wsum_ctf2 for
// rlnCtfPremultiplied=1, matching the CPU Mresol_fine loop in storeWeightedSums.
// ============================================================================
static __global__ void cuda_kernel_tomo_sum_ctf2(
		const double * __restrict__ g_fctf,
		const int * __restrict__ g_mresol_fine,
		double * __restrict__ g_ctf2,
		int nr_images,
		int np,
		int nph,
		int cy,
		int cx,
		int identity,
		int do_ctf,
		int n_shells,
		int smem_shells,
		int imgs_per_block,
		double myscale)
{
	extern __shared__ double s_ctf2[];
	if (smem_shells > 0)
	{
		for (int s = threadIdx.x; s < smem_shells; s += blockDim.x)
			s_ctf2[s] = 0.0;
		__syncthreads();
	}

	const int n = blockIdx.x * blockDim.x + threadIdx.x;
	const int N = np * nph;
	const int img_begin = blockIdx.y * imgs_per_block;
	const int img_end = (img_begin + imgs_per_block < nr_images) ? (img_begin + imgs_per_block) : nr_images;

	if (n < N && img_begin < img_end)
	{
		const int ires = g_mresol_fine[n];
		if (ires > -1 && ires < n_shells)
		{
			double acc = 0.0;
			if (do_ctf)
			{
				size_t src_idx;
				if (identity)
				{
					src_idx = (size_t)n;
				}
				else
				{
					const int i = n / nph;
					const int j = n - i * nph;
					const int ip = (i < nph) ? i : (i - np);
					const int r = (ip < 0) ? (ip + cy) : ip;
					src_idx = (size_t)r * (size_t)cx + (size_t)j;
				}
				const size_t nF = (size_t)cy * (size_t)cx;
				for (int img_id = img_begin; img_id < img_end; img_id++)
					acc += myscale * g_fctf[(size_t)img_id * nF + src_idx];
			}
			else
			{
				acc = (double)(img_end - img_begin) * myscale;
			}

			if (smem_shells > 0 && ires < smem_shells)
				tomoAtomicAddDouble(&s_ctf2[ires], acc);
			else
				tomoAtomicAddDouble(&g_ctf2[ires], acc);
		}
	}

	if (smem_shells > 0)
	{
		__syncthreads();
		for (int s = threadIdx.x; s < smem_shells; s += blockDim.x)
		{
			const double v = s_ctf2[s];
			if (v != 0.0)
				tomoAtomicAddDouble(&g_ctf2[s], v);
		}
	}
}

// ============================================================================
// Wave 2B (STA Mode B): I93-P1-3D 3D active-voxel sphere compaction cache
// ============================================================================
namespace tomo3dact {

struct List
{
	const unsigned *d = nullptr;
	int n = 0;
};

struct Cache
{
	std::mutex mu;
	std::map<std::tuple<int, int, size_t, int, int, int, int, unsigned long long>, List> lists;
};

inline Cache &cache()
{
	static Cache c;
	return c;
}

template <typename R, typename Pred>
inline const List *buildFromArray(int kind, const R *arr, size_t P, int xdim, int ydim, int zdim, Pred pred)
{
	if (tomoRefineOptMode() <= 0 || arr == nullptr || P == 0)
		return nullptr;
	unsigned long long h = 1469598103934665603ULL;
	size_t n = 0;
	for (size_t i = 0; i < P; i++)
	{
		if (pred(i, arr[i]))
		{
			h = (h ^ (unsigned long long)i) * 1099511628211ULL;
			n++;
		}
	}
	if (n == 0 || n == P)
		return nullptr;

	int dev = 0;
	if (cudaGetDevice(&dev) != cudaSuccess)
	{
		cudaGetLastError();
		return nullptr;
	}
	const auto key = std::make_tuple(dev, kind, P, xdim, ydim, zdim, (int)n, h);
	Cache &c = cache();
	std::lock_guard<std::mutex> lk(c.mu);
	auto it = c.lists.find(key);
	if (it == c.lists.end())
	{
		if (c.lists.size() >= 64)
			return nullptr;
		std::vector<unsigned> v;
		v.reserve(n);
		for (size_t i = 0; i < P; i++)
		{
			if (pred(i, arr[i]))
				v.push_back((unsigned)i);
		}
		unsigned *d = nullptr;
		if (cudaMalloc(&d, n * sizeof(unsigned)) != cudaSuccess ||
		    cudaMemcpyAsync(d, v.data(), n * sizeof(unsigned), cudaMemcpyHostToDevice, cudaStreamPerThread) != cudaSuccess ||
		    cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
		{
			cudaGetLastError();
			if (d != nullptr) cudaFree(d);
			return nullptr;
		}
		List l;
		l.d = d;
		l.n = (int)n;
		it = c.lists.emplace(key, l).first;
	}
	return &it->second;
}

template <typename R>
inline const List *minvList(const R *minv, size_t P, int xdim, int ydim, int zdim)
{
	return buildFromArray(0, minv, P, xdim, ydim, zdim,
		[](size_t, R v) { return v != (R)0; });
}

inline const List *mresolList(const int *mresol, size_t P, int xdim, int ydim, int zdim)
{
	return buildFromArray(1, mresol, P, xdim, ydim, zdim,
		[](size_t, int v) { return v > -1; });
}

template <typename R>
inline const List *bpMinvList(const R *minv, size_t P, int xdim, int ydim, int zdim)
{
	const int img_xy = xdim * ydim;
	const int img_z_half = zdim / 2;
	return buildFromArray(2, minv, P, xdim, ydim, zdim,
		[xdim, img_xy, img_z_half](size_t idx, R v) {
			if (v <= (R)0) return false;
			const int z = (int)(idx / (size_t)img_xy);
			if (z > img_z_half)
			{
				const int xy = (int)(idx - (size_t)z * (size_t)img_xy);
				const int x = xy % xdim;
				if (x == 0) return false;
			}
			return true;
		});
}

inline const List *bpSphereList(size_t P, int xdim, int ydim, int zdim, int maxR2)
{
	if (tomoRefineOptMode() <= 0 || P == 0 || xdim <= 0 || ydim <= 0 || zdim <= 0 || maxR2 <= 0)
		return nullptr;
	int dev = 0;
	if (cudaGetDevice(&dev) != cudaSuccess)
	{
		cudaGetLastError();
		return nullptr;
	}
	const auto key = std::make_tuple(dev, 3, P, xdim, ydim, zdim, maxR2, (unsigned long long)maxR2);
	Cache &c = cache();
	std::lock_guard<std::mutex> lk(c.mu);
	auto it = c.lists.find(key);
	if (it == c.lists.end())
	{
		if (c.lists.size() >= 64)
			return nullptr;
		const int img_xy = xdim * ydim;
		const int img_y_half = ydim / 2;
		const int img_z_half = zdim / 2;
		std::vector<unsigned> v;
		v.reserve(P / 2 + 64);
		for (size_t idx = 0; idx < P; idx++)
		{
			int z = (int)(idx / (size_t)img_xy);
			const int xy = (int)(idx - (size_t)z * (size_t)img_xy);
			int y = xy / xdim;
			const int x = xy - y * xdim;
			if (z > img_z_half)
			{
				z -= zdim;
				if (x == 0) continue;
			}
			if (y > img_y_half)
				y -= ydim;
			if (x * x + y * y + z * z <= maxR2)
				v.push_back((unsigned)idx);
		}
		if (v.empty() || v.size() == P)
			return nullptr;
		unsigned *d = nullptr;
		if (cudaMalloc(&d, v.size() * sizeof(unsigned)) != cudaSuccess ||
		    cudaMemcpyAsync(d, v.data(), v.size() * sizeof(unsigned), cudaMemcpyHostToDevice, cudaStreamPerThread) != cudaSuccess ||
		    cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
		{
			cudaGetLastError();
			if (d != nullptr) cudaFree(d);
			return nullptr;
		}
		List l;
		l.d = d;
		l.n = (int)v.size();
		it = c.lists.emplace(key, l).first;
	}
	return &it->second;
}

struct BpActCtx
{
	const unsigned *d = nullptr;
	unsigned n = 0;
	int imgX = 0, imgY = 0, imgZ = 0;
};

inline BpActCtx &bpCtx()
{
	thread_local BpActCtx ctx;
	return ctx;
}

struct BpActGuard
{
	BpActCtx prev;
	BpActGuard(const unsigned *d, unsigned n, int ix, int iy, int iz) : prev(bpCtx())
	{
		BpActCtx &c = bpCtx();
		c.d = d; c.n = n; c.imgX = ix; c.imgY = iy; c.imgZ = iz;
	}
	~BpActGuard() { bpCtx() = prev; }
	BpActGuard(const BpActGuard &) = delete;
	BpActGuard &operator=(const BpActGuard &) = delete;
};

} // namespace tomo3dact

#endif /* CUDA_HELPER_KERNELS_CUH_ */
