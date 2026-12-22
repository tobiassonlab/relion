#include "src/acc/settings.h"
#include "src/acc/cuda/cuda_kernels/cuda_device_utils.cuh"
#include "src/acc/cuda/cuda_kernels/helper.cuh"
#include "src/acc/cuda/cuda_settings.h"

#include <curand.h>
#include <curand_kernel.h>

/// Needed explicit template instantiations
template __global__ void cuda_kernel_make_eulers_2D<true>(XFLOAT *,
	XFLOAT *, unsigned);
template __global__ void cuda_kernel_make_eulers_2D<false>(XFLOAT *,
	XFLOAT *, unsigned);

template __global__ void cuda_kernel_make_eulers_3D<true, true, true>(XFLOAT *,
		XFLOAT *, XFLOAT *, XFLOAT *, unsigned, XFLOAT *, XFLOAT *);
template __global__ void cuda_kernel_make_eulers_3D<true, true, false>(XFLOAT *,
		XFLOAT *, XFLOAT *, XFLOAT *, unsigned, XFLOAT *, XFLOAT *);
template __global__ void cuda_kernel_make_eulers_3D<true, false,true>(XFLOAT *,
		XFLOAT *, XFLOAT *, XFLOAT *, unsigned, XFLOAT *, XFLOAT *);
template __global__ void cuda_kernel_make_eulers_3D<true, false,false>(XFLOAT *,
		XFLOAT *, XFLOAT *, XFLOAT *, unsigned, XFLOAT *, XFLOAT *);
template __global__ void cuda_kernel_make_eulers_3D<false,true, true>(XFLOAT *,
		XFLOAT *, XFLOAT *, XFLOAT *, unsigned, XFLOAT *, XFLOAT *);
template __global__ void cuda_kernel_make_eulers_3D<false,true, false>(XFLOAT *,
		XFLOAT *, XFLOAT *, XFLOAT *, unsigned, XFLOAT *, XFLOAT *);
template __global__ void cuda_kernel_make_eulers_3D<false,false,true>(XFLOAT *,
		XFLOAT *, XFLOAT *, XFLOAT *, unsigned, XFLOAT *, XFLOAT *);
template __global__ void cuda_kernel_make_eulers_3D<false,false,false>(XFLOAT *,
		XFLOAT *, XFLOAT *, XFLOAT *, unsigned, XFLOAT *, XFLOAT *);

/*
 * This draft of a kernel assumes input that has jobs which have a single orientation and sequential translations within each job.
 *
 */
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
		long int job_num)
{
	const long int jobid = (long int)blockIdx.x * blockDim.x + threadIdx.x;

	if (jobid < job_num)
	{
		const long int pos = d_job_idx[jobid];
		const long int ix  = d_rot_id   [pos];
		const long int in  = d_job_num  [jobid];

		const bool orient_zero = g_pdf_orientation_zeros[ix];
		if (orient_zero)
		{
			for (int itrans = 0; itrans < in; itrans++)
				g_weights[pos + itrans] = -99e99;
			return;
		}
		const XFLOAT pdf_orient_plus_min = g_pdf_orientation[ix] + min_diff2;

		for (int itrans = 0; itrans < in; itrans++)
		{
			const long int iy = d_trans_idx[pos + itrans];
			const int c_itrans = (int)(iy / oversamples_trans);
			const XFLOAT w = g_weights[pos + itrans];
			if (w < min_diff2 || g_pdf_offset_zeros[c_itrans])
				g_weights[pos + itrans] = -99e99; // large negative number
			else
				g_weights[pos + itrans] = pdf_orient_plus_min + g_pdf_offset[c_itrans] - w;
		}
	}
}

__global__ void cuda_kernel_initRND(unsigned long seed, curandState *States)
{
       int tid = threadIdx.x;
       int bid = blockIdx.x;

       int id    = bid*RND_BLOCK_SIZE + tid;
       int pixel = bid*RND_BLOCK_SIZE + tid;

       curand_init(seed, pixel, 0, &States[id]);
}

__global__ void cuda_kernel_RNDnormalDitributionComplexWithPowerModulation2D( ACCCOMPLEX *Image,
																		    curandState *States,
																		    long int xdim,
																			XFLOAT * spectra)
{
       int tid = threadIdx.x;
       int bid = blockIdx.x;

       int id    = bid*RND_BLOCK_SIZE + tid;
       int pixel = id;
       curandState localState = States[id];

       int x,y;
       int size = xdim*((xdim-1)*2);   					//assuming square input images (particles)
       int passes = size/(RND_BLOCK_NUM*RND_BLOCK_SIZE) + 1;
       for(int i=0; i<passes; i++)
       {
               if(pixel<size)
               {
                       y = ( pixel / xdim );
                       x = pixel - y * xdim;

                       // fftshift in one of two dims;
                       if(y>=xdim)
                               y -= (xdim-1)*2;   		//assuming square input images (particles)

                       int ires = rintf(sqrtf(x*x + y*y));
#if defined(ACC_DOUBLE_PRECISION)
                       XFLOAT scale = 0.;
                       if(ires<xdim)
                               scale =  spectra[ires];

                       Image[pixel] = (curand_normal2_double(&localState))*scale;
#else
                       XFLOAT scale = 0.f;
                       if(ires<xdim)
                               scale =  spectra[ires];

                       Image[pixel] = (curand_normal2(&localState))*scale;
#endif
               }
               pixel += RND_BLOCK_NUM*RND_BLOCK_SIZE;
       }
       States[id] = localState;
}
__global__ void cuda_kernel_RNDnormalDitributionComplexWithPowerModulation3D( ACCCOMPLEX *Image,
																		    curandState *States,
																		    long int xdim,
                                                                            long int ydim,
																			XFLOAT * spectra)
{
       int tid = threadIdx.x;
       int bid = blockIdx.x;

       int id    = bid*RND_BLOCK_SIZE + tid;
       int pixel = id;
       curandState localState = States[id];

       int x,y,z,xydim(xdim*ydim);
       int size = xdim*((xdim-1)*2)*((xdim-1)*2);   		//assuming square input images (particles)
       int passes = size/(RND_BLOCK_NUM*RND_BLOCK_SIZE) + 1;
       for(int i=0; i<passes; i++)
       {
               if(pixel<size)
               {
            	   	   z = pixel / xydim;
                       y = ( pixel - (z*xydim) / xdim );
                       x = pixel % xdim;
                       // fftshift in two of three dims;
                       if(z>=xdim)
                    	   z -= (xdim-1)*2;					//assuming square input images (particles)
                       if(y>=xdim)
                           y -= (xdim-1)*2;					//assuming square input images (particles)


                       int ires = rintf(sqrtf(x*x + y*y + z*z));
#if defined(ACC_DOUBLE_PRECISION)
                       XFLOAT scale = 0.;
                       if(ires<xdim)
                               scale =  spectra[ires];

                       Image[pixel] = (curand_normal2_double(&localState))*scale;
#else
                       XFLOAT scale = 0.f;
                       if(ires<xdim)
                               scale =  spectra[ires];

                       Image[pixel] = (curand_normal2(&localState))*scale;
#endif
               }
               pixel += RND_BLOCK_NUM*RND_BLOCK_SIZE;
       }
       States[id] = localState;
}


//__global__ void cuda_kernel_exponentiate_weights_fine2(
//		XFLOAT *g_pdf_orientation,
//		XFLOAT *g_pdf_offset,
//		XFLOAT *g_weights,
//		XFLOAT avg_diff2,
//		int oversamples_orient,
//		int oversamples_trans,
//		unsigned long *d_rot_id,
//		unsigned long *d_trans_idx,
//		unsigned long *d_job_idx,
//		unsigned long *d_job_num,
//		long int job_num)
//{
//	// blockid
//	int bid  = blockIdx.x;
//	//threadid
//	int tid = threadIdx.x;
//
//	long int jobid = bid*SUMW_BLOCK_SIZE+tid;
//
//	if (jobid<job_num)
//	{
//		long int pos = d_job_idx[jobid];
//		// index of comparison
//		long int iy = d_trans_idx[ pos];
//		long int in =  d_job_num[jobid];
//
//		int c_itrans;
//		for (int itrans=0; itrans < in; itrans++, iy++)
//		{
//			XFLOAT a = g_weights[pos+itrans] + avg_diff2;
//
//#if defined(ACC_DOUBLE_PRECISION)
//			if (a < -700.)
//				g_weights[pos+itrans] = 0.;
//			else
//				g_weights[pos+itrans] = exp(a);
//#else
//			if (a < -88.)
//				g_weights[pos+itrans] = 0.f;
//			else
//				g_weights[pos+itrans] = expf(a);
//#endif
//		}
//	}
//}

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
												XFLOAT cosine_width	)
{

		int tid = threadIdx.x;

//		vol.setXmippOrigin(); // sets xinit=xdim , also for y z
		XFLOAT r, raisedcos;

		__shared__ XFLOAT     img_pixels[SOFTMASK_BLOCK_SIZE];
		__shared__ XFLOAT    partial_sum[SOFTMASK_BLOCK_SIZE];
		__shared__ XFLOAT partial_sum_bg[SOFTMASK_BLOCK_SIZE];

		XFLOAT sum_bg_total =  (XFLOAT)0.0;

		long int texel_pass_num = ceilfracf(vol_size,SOFTMASK_BLOCK_SIZE);
		int texel = tid;

		partial_sum[tid]=(XFLOAT)0.0;
		partial_sum_bg[tid]=(XFLOAT)0.0;
		if (do_Mnoise)
		{
			for (int pass = 0; pass < texel_pass_num; pass++, texel+=SOFTMASK_BLOCK_SIZE) // loop the available warps enough to complete all translations for this orientation
			{
				XFLOAT x,y,z;
				if(texel<vol_size)
				{
					img_pixels[tid]=__ldg(&vol[texel]);

					z = floor( (float) texel                   / (float)((xdim)*(ydim)));
					y = floor( (XFLOAT)(texel-z*(xdim)*(ydim)) / (XFLOAT) xdim );
					x = texel - z*(xdim)*(ydim) - y*xdim;

					z-=zinit;
					y-=yinit;
					x-=xinit;

					r = sqrt(x*x + y*y + z*z);

					if (r < radius)
						continue;
					else if (r > radius_p)
					{
						partial_sum[tid]    += (XFLOAT)1.0;
						partial_sum_bg[tid] += img_pixels[tid];
					}
					else
					{
#if defined(ACC_DOUBLE_PRECISION)
						raisedcos = 0.5 + 0.5  * cospi( (radius_p - r) / cosine_width );
#else
						raisedcos = 0.5f + 0.5f * cospif((radius_p - r) / cosine_width );
#endif
						partial_sum[tid] += raisedcos;
						partial_sum_bg[tid] += raisedcos * img_pixels[tid];
					}
				}
			}
		}

		__syncthreads();
		for(int j=(SOFTMASK_BLOCK_SIZE/2); j>0; j/=2)
		{
			if(tid<j)
			{
				partial_sum[tid] += partial_sum[tid+j];
				partial_sum_bg[tid] += partial_sum_bg[tid+j];
			}
			__syncthreads();
		}

		sum_bg_total  = partial_sum_bg[0] / partial_sum[0];


		texel = tid;
		for (int pass = 0; pass < texel_pass_num; pass++, texel+=SOFTMASK_BLOCK_SIZE) // loop the available warps enough to complete all translations for this orientation
		{
			XFLOAT x,y,z;
			if(texel<vol_size)
			{
				img_pixels[tid]=__ldg(&vol[texel]);

				z =  floor( (float) texel                  / (float)((xdim)*(ydim)));
				y = floor( (XFLOAT)(texel-z*(xdim)*(ydim)) / (XFLOAT)  xdim         );
				x = texel - z*(xdim)*(ydim) - y*xdim;

				z-=zinit;
				y-=yinit;
				x-=xinit;

				r = sqrt(x*x + y*y + z*z);

				if (r < radius)
					continue;
				else if (r > radius_p)
					img_pixels[tid]=sum_bg_total;
				else
				{
#if defined(ACC_DOUBLE_PRECISION)
					raisedcos = 0.5  + 0.5  * cospi( (radius_p - r) / cosine_width );
#else
					raisedcos = 0.5f + 0.5f * cospif((radius_p - r) / cosine_width );
#endif
					img_pixels[tid]= img_pixels[tid]*(1-raisedcos) + sum_bg_total*raisedcos;

				}
				vol[texel]=img_pixels[tid];
			}

		}
}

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
														XFLOAT *g_sum_bg)
{
	const int tid = threadIdx.x;
	const int bid = blockIdx.x;
	constexpr int NUM_WARPS = SOFTMASK_BLOCK_SIZE / 32;

	__shared__ XFLOAT s_sum[NUM_WARPS];
	__shared__ XFLOAT s_sum_bg[NUM_WARPS];

	const int xd = (int)xdim;
	const int xyd = (int)(xdim * ydim);
	const int xi = (int)xinit;
	const int yi = (int)yinit;
	const int zi = (int)zinit;

	const XFLOAT radius2   = (radius   >  (XFLOAT)0.0) ? (radius   * radius)   : (XFLOAT)-1.0;
	const XFLOAT radius_p2 = (radius_p >= (XFLOAT)0.0) ? (radius_p * radius_p) : (XFLOAT)-1.0;
	const XFLOAT inv_cosine_width = (cosine_width != (XFLOAT)0.0) ? ((XFLOAT)1.0 / cosine_width) : (XFLOAT)0.0;

	const long int texel_pass_num = ceilfracf(vol_size, SOFTMASK_BLOCK_SIZE * gridDim.x);
	long int texel = (long int)bid * SOFTMASK_BLOCK_SIZE * texel_pass_num + tid;

	XFLOAT sum_acc    = (XFLOAT)0.0;
	XFLOAT sum_bg_acc = (XFLOAT)0.0;

	for (long int pass = 0; pass < texel_pass_num; pass++, texel += SOFTMASK_BLOCK_SIZE)
	{
		if (texel < vol_size)
		{
			const int t32 = (int)texel;
			int z = t32 / xyd;
			int rem = t32 - z * xyd;
			int y = rem / xd;
			int x = rem - y * xd;

			z -= zi;
			y -= yi;
			x -= xi;

			const XFLOAT r2 = (XFLOAT)(x * x + y * y + z * z);
			if (r2 < radius2)
				continue;

			const XFLOAT v = __ldg(&vol[texel]);
			if (r2 > radius_p2)
			{
				sum_acc    += (XFLOAT)1.0;
				sum_bg_acc += v;
			}
			else
			{
#if defined(ACC_DOUBLE_PRECISION)
				const XFLOAT r = sqrt(r2);
				const XFLOAT raisedcos = 0.5 + 0.5 * cospi((radius_p - r) * inv_cosine_width);
#else
				const XFLOAT r = sqrtf(r2);
				const XFLOAT raisedcos = 0.5f + 0.5f * cospif((radius_p - r) * inv_cosine_width);
#endif
				sum_acc    += raisedcos;
				sum_bg_acc += raisedcos * v;
			}
		}
	}

	#pragma unroll
	for (int offset = 16; offset > 0; offset >>= 1)
	{
		sum_acc    += __shfl_down_sync(0xffffffff, sum_acc,    offset);
		sum_bg_acc += __shfl_down_sync(0xffffffff, sum_bg_acc, offset);
	}
	if ((tid & 31) == 0)
	{
		s_sum[tid >> 5]    = sum_acc;
		s_sum_bg[tid >> 5] = sum_bg_acc;
	}
	__syncthreads();

	if (tid == 0)
	{
		XFLOAT total_sum    = (XFLOAT)0.0;
		XFLOAT total_sum_bg = (XFLOAT)0.0;
		#pragma unroll
		for (int w = 0; w < NUM_WARPS; w++)
		{
			total_sum    += s_sum[w];
			total_sum_bg += s_sum_bg[w];
		}
		const int out_slot = bid % SOFTMASK_BLOCK_SIZE;
		cuda_atomic_add(&g_sum[out_slot],    total_sum);
		cuda_atomic_add(&g_sum_bg[out_slot], total_sum_bg);
	}
}


__global__ void cuda_kernel_cosineFilter(	XFLOAT *vol,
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
											XFLOAT bg_value)
{
	const int tid = threadIdx.x;
	const int bid = blockIdx.x;

	const int xd = (int)xdim;
	const int xyd = (int)(xdim * ydim);
	const int xi = (int)xinit;
	const int yi = (int)yinit;
	const int zi = (int)zinit;

	const XFLOAT radius2   = (radius   >  (XFLOAT)0.0) ? (radius   * radius)   : (XFLOAT)-1.0;
	const XFLOAT radius_p2 = (radius_p >= (XFLOAT)0.0) ? (radius_p * radius_p) : (XFLOAT)-1.0;
	const XFLOAT inv_cosine_width = (cosine_width != (XFLOAT)0.0) ? ((XFLOAT)1.0 / cosine_width) : (XFLOAT)0.0;

	const long int texel_pass_num = ceilfracf(vol_size, SOFTMASK_BLOCK_SIZE * gridDim.x);
	long int texel = (long int)bid * SOFTMASK_BLOCK_SIZE * texel_pass_num + tid;

	for (long int pass = 0; pass < texel_pass_num; pass++, texel += SOFTMASK_BLOCK_SIZE)
	{
		if (texel < vol_size)
		{
			const int t32 = (int)texel;
			int z = t32 / xyd;
			int rem = t32 - z * xyd;
			int y = rem / xd;
			int x = rem - y * xd;

			z -= zi;
			y -= yi;
			x -= xi;

			const XFLOAT r2 = (XFLOAT)(x * x + y * y + z * z);
			if (r2 < radius2)
				continue;

			const XFLOAT defVal = do_noise ? __ldg(&noise[texel]) : bg_value;
			if (r2 > radius_p2)
			{
				vol[texel] = defVal;
			}
			else
			{
#if defined(ACC_DOUBLE_PRECISION)
				const XFLOAT r = sqrt(r2);
				const XFLOAT raisedcos = 0.5 + 0.5 * cospi((radius_p - r) * inv_cosine_width);
#else
				const XFLOAT r = sqrtf(r2);
				const XFLOAT raisedcos = 0.5f + 0.5f * cospif((radius_p - r) * inv_cosine_width);
#endif
				const XFLOAT v = __ldg(&vol[texel]);
				vol[texel] = v * ((XFLOAT)1.0 - raisedcos) + defVal * raisedcos;
			}
		}
	}
}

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
													int n_sums)
{
	__shared__ XFLOAT s_bg_value;
	const int tid = threadIdx.x;
	if (!do_noise)
	{
		if (tid == 0)
		{
			double total_sum = 0.0;
			double total_sum_bg = 0.0;
			for (int i = 0; i < n_sums; i++)
			{
				total_sum    += (double)g_sum[i];
				total_sum_bg += (double)g_sum_bg[i];
			}
			s_bg_value = (total_sum > 0.0) ? (XFLOAT)(total_sum_bg / total_sum) : (XFLOAT)0.0;
		}
		__syncthreads();
	}
	const XFLOAT bg_value = do_noise ? (XFLOAT)0.0 : s_bg_value;

	const int bid = blockIdx.x;
	const int xd = (int)xdim;
	const int xyd = (int)(xdim * ydim);
	const int xi = (int)xinit;
	const int yi = (int)yinit;
	const int zi = (int)zinit;

	const XFLOAT radius2   = (radius   >  (XFLOAT)0.0) ? (radius   * radius)   : (XFLOAT)-1.0;
	const XFLOAT radius_p2 = (radius_p >= (XFLOAT)0.0) ? (radius_p * radius_p) : (XFLOAT)-1.0;
	const XFLOAT inv_cosine_width = (cosine_width != (XFLOAT)0.0) ? ((XFLOAT)1.0 / cosine_width) : (XFLOAT)0.0;

	const long int texel_pass_num = ceilfracf(vol_size, SOFTMASK_BLOCK_SIZE * gridDim.x);
	long int texel = (long int)bid * SOFTMASK_BLOCK_SIZE * texel_pass_num + tid;

	for (long int pass = 0; pass < texel_pass_num; pass++, texel += SOFTMASK_BLOCK_SIZE)
	{
		if (texel < vol_size)
		{
			const int t32 = (int)texel;
			int z = t32 / xyd;
			int rem = t32 - z * xyd;
			int y = rem / xd;
			int x = rem - y * xd;

			z -= zi;
			y -= yi;
			x -= xi;

			const XFLOAT r2 = (XFLOAT)(x * x + y * y + z * z);
			if (r2 < radius2)
				continue;

			const XFLOAT defVal = do_noise ? __ldg(&noise[texel]) : bg_value;
			if (r2 > radius_p2)
			{
				vol[texel] = defVal;
			}
			else
			{
#if defined(ACC_DOUBLE_PRECISION)
				const XFLOAT r = sqrt(r2);
				const XFLOAT raisedcos = 0.5 + 0.5 * cospi((radius_p - r) * inv_cosine_width);
#else
				const XFLOAT r = sqrtf(r2);
				const XFLOAT raisedcos = 0.5f + 0.5f * cospif((radius_p - r) * inv_cosine_width);
#endif
				const XFLOAT v = __ldg(&vol[texel]);
				vol[texel] = v * ((XFLOAT)1.0 - raisedcos) + defVal * raisedcos;
			}
		}
	}
}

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
										int totalPsis)
{
	/* PLAN TO:
	 *
	 * 1) Pre-filter
	 * 		d_Mstddev[i] = 1 / (2*d_Mstddev[i])   ( if d_Mstddev[pixel] > 1E-10 )
	 * 		d_Mstddev[i] = 1    				  ( else )
	 *
	 * 2) Set
	 * 		sum_ref2_under_circ_mask /= 2.
	 *
	 * 3) Total expression becomes
	 * 		diff2 = ( exp(k) - 1.f ) / (expected_Pratio - 1.f)
	 * 	  where
	 * 	  	k = (normfft * d_Maux[pixel] + d_Mmean[pixel] * sum_ref_under_circ_mask)*d_Mstddev[i] + sum_ref2_under_circ_mask
	 *
	 */

	int pixel = threadIdx.x + blockIdx.x*(int)PROBRATIO_BLOCK_SIZE;
	if(pixel<image_size)
	{
		XFLOAT Kccf = d_Mccf[pixel];
		XFLOAT Kpsi =(XFLOAT)-1.0;
		for(int psi = 0; psi < NpsiThisBatch; psi++ )
		{
			XFLOAT diff2 = normfft * d_Maux[pixel + image_size*psi];
			diff2 += d_Mmean[pixel] * sum_ref_under_circ_mask;

	//		if (d_Mstddev[pixel] > (XFLOAT)1E-10)
			diff2 *= d_Mstddev[pixel];
			diff2 += sum_ref2_under_circ_mask;

#if defined(ACC_DOUBLE_PRECISION)
			diff2 = exp(-diff2 / 2.); // exponentiate to reflect the Gaussian error model. sigma=1 after normalization, 0.4=1/sqrt(2pi)
#else
			diff2 = expf(-diff2 / 2.f);
#endif

			// Store fraction of (1 - probability-ratio) wrt  (1 - expected Pratio)
			diff2 = (diff2 - (XFLOAT)1.0) / (expected_Pratio - (XFLOAT)1.0);
			if (diff2 > Kccf)
			{
				Kccf = diff2;
				Kpsi = (startPsi + psi)*(360/totalPsis);
			}
		}
		d_Mccf[pixel] = Kccf;
		if (Kpsi >= 0.)
			d_Mpsi[pixel] = Kpsi;
	}
}

__global__ void cuda_kernel_rotateOnly(   ACCCOMPLEX *d_Faux,
						  	  	  	  	  XFLOAT psi,
						  	  			  AccProjectorKernel projector,
						  	  			  int startPsi
						  	  			  )
{
	int proj = blockIdx.y;
	int image_size=projector.imgX*projector.imgY;
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	if(pixel<image_size)
	{
		int y = floorfracf(pixel,projector.imgX);
		int x = pixel % projector.imgX;

		if (y > projector.maxR)
		{
			if (y >= projector.imgY - projector.maxR)
				y = y - projector.imgY;
			else
				x = projector.maxR;
		}

		XFLOAT sa, ca;
		sincos((proj+startPsi)*psi, &sa, &ca);
		ACCCOMPLEX val;

		projector.project2Dmodel(	 x,y,
									 ca,
									-sa,
									 sa,
									 ca,
									 val.x,val.y);

		long int out_pixel = proj*image_size + pixel;

		d_Faux[out_pixel].x =val.x;
		d_Faux[out_pixel].y =val.y;
	}
}

__global__ void cuda_kernel_rotateAndCtf( ACCCOMPLEX *d_Faux,
						  	  	  	  	  XFLOAT *d_ctf,
						  	  	  	  	  XFLOAT psi,
						  	  			  AccProjectorKernel projector,
						  	  			  int startPsi
						  	  			  )
{
	int proj = blockIdx.y;
	int image_size=projector.imgX*projector.imgY;
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	if(pixel<image_size)
	{
		int y = floorfracf(pixel,projector.imgX);
		int x = pixel % projector.imgX;

		if (y > projector.maxR)
		{
			if (y >= projector.imgY - projector.maxR)
				y = y - projector.imgY;
			else
				x = projector.maxR;
		}

		XFLOAT sa, ca;
		sincos((proj+startPsi)*psi, &sa, &ca);
		ACCCOMPLEX val;

		projector.project2Dmodel(	 x,y,
									 ca,
									-sa,
									 sa,
									 ca,
									 val.x,val.y);

		long int out_pixel = proj*image_size + pixel;

		d_Faux[out_pixel].x =val.x*d_ctf[pixel];
		d_Faux[out_pixel].y =val.y*d_ctf[pixel];

	}
}


__global__ void cuda_kernel_convol_A( ACCCOMPLEX *d_A,
									 ACCCOMPLEX *d_B,
									 int image_size)
{
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	if(pixel<image_size)
	{
		XFLOAT tr =   d_A[pixel].x;
		XFLOAT ti = - d_A[pixel].y;
		d_A[pixel].x =   tr*d_B[pixel].x - ti*d_B[pixel].y;
		d_A[pixel].y =   ti*d_B[pixel].x + tr*d_B[pixel].y;
	}
}

__global__ void cuda_kernel_convol_A( ACCCOMPLEX *d_A,
									 ACCCOMPLEX *d_B,
									 ACCCOMPLEX *d_C,
									 int image_size)
{
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	if(pixel<image_size)
	{
		XFLOAT tr =   d_A[pixel].x;
		XFLOAT ti = - d_A[pixel].y;
		d_C[pixel].x =   tr*d_B[pixel].x - ti*d_B[pixel].y;
		d_C[pixel].y =   ti*d_B[pixel].x + tr*d_B[pixel].y;
	}
}

__global__ void cuda_kernel_batch_convol_A( ACCCOMPLEX *d_A,
									 	 	ACCCOMPLEX *d_B,
									 	 	int image_size)
{
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	int A_off = blockIdx.y*image_size;
	if(pixel<image_size)
	{
		XFLOAT tr =   d_A[pixel + A_off].x;
		XFLOAT ti = - d_A[pixel + A_off].y;
		d_A[pixel + A_off].x =   tr*d_B[pixel].x - ti*d_B[pixel].y;
		d_A[pixel + A_off].y =   ti*d_B[pixel].x + tr*d_B[pixel].y;
	}
}

__global__ void cuda_kernel_batch_convol_A( ACCCOMPLEX *d_A,
									 	 	ACCCOMPLEX *d_B,
									 	 	ACCCOMPLEX *d_C,
									 	 	int image_size)
{
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	int A_off = blockIdx.y*image_size;
	if(pixel<image_size)
	{
		XFLOAT tr =   d_A[pixel + A_off].x;
		XFLOAT ti = - d_A[pixel + A_off].y;
		d_C[pixel + A_off].x =   tr*d_B[pixel].x - ti*d_B[pixel].y;
		d_C[pixel + A_off].y =   ti*d_B[pixel].x + tr*d_B[pixel].y;
	}
}

__global__ void cuda_kernel_convol_B(	 ACCCOMPLEX *d_A,
									 	 ACCCOMPLEX *d_B,
									 	 int image_size)
{
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	if(pixel<image_size)
	{
		XFLOAT tr = d_A[pixel].x;
		XFLOAT ti = d_A[pixel].y;
		d_A[pixel].x =   tr*d_B[pixel].x + ti*d_B[pixel].y;
		d_A[pixel].y =   ti*d_B[pixel].x - tr*d_B[pixel].y;
	}
}

__global__ void cuda_kernel_convol_B(	 ACCCOMPLEX *d_A,
									 	 ACCCOMPLEX *d_B,
									 	 ACCCOMPLEX *d_C,
									 	 int image_size)
{
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	if(pixel<image_size)
	{
		XFLOAT tr = d_A[pixel].x;
		XFLOAT ti = d_A[pixel].y;
		d_C[pixel].x =   tr*d_B[pixel].x + ti*d_B[pixel].y;
		d_C[pixel].y =   ti*d_B[pixel].x - tr*d_B[pixel].y;
	}
}

__global__ void cuda_kernel_batch_convol_B(	 ACCCOMPLEX *d_A,
									 	 	 ACCCOMPLEX *d_B,
									 	 	 int image_size)
{
	long int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	int A_off = blockIdx.y*image_size;
	if(pixel<image_size)
	{
		XFLOAT tr = d_A[pixel + A_off].x;
		XFLOAT ti = d_A[pixel + A_off].y;
		d_A[pixel + A_off].x =   tr*d_B[pixel].x + ti*d_B[pixel].y;
		d_A[pixel + A_off].y =   ti*d_B[pixel].x - tr*d_B[pixel].y;
	}
}

__global__ void cuda_kernel_batch_multi( XFLOAT *A,
								   XFLOAT *B,
								   XFLOAT *OUT,
								   XFLOAT S,
		  	  	  	  	  	  	   int image_size)
{
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	if(pixel<image_size)
		OUT[pixel + blockIdx.y*image_size] = A[pixel + blockIdx.y*image_size]*B[pixel + blockIdx.y*image_size]*S;
}

__global__ void cuda_kernel_finalizeMstddev( XFLOAT *Mstddev,
											 XFLOAT *aux,
											 XFLOAT S,
											 int image_size)
{
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	if(pixel<image_size)
	{
		XFLOAT temp = Mstddev[pixel] + S * aux[pixel];
		if(temp > 0)
			Mstddev[pixel] = sqrt(temp);
		else
			Mstddev[pixel] = 0;
	}
}

__global__ void cuda_kernel_invertMstddev( XFLOAT *Mstddev,
										   int image_size)
{
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	if(pixel<image_size)
	{
		XFLOAT val = Mstddev[pixel];
		if (val > (XFLOAT)1E-10)
			Mstddev[pixel] = (XFLOAT)1.0 / val;
		else
			Mstddev[pixel] = (XFLOAT)1.0;
	}
}

__global__ void cuda_kernel_cropCenter2D( const XFLOAT * __restrict__ src,
										  XFLOAT * __restrict__ dst,
										  int src_size,
										  int crop_size)
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	int total = crop_size * crop_size;
	if (idx < total)
	{
		int cy = idx / crop_size;
		int cx = idx - cy * crop_size;
		int sy = cy + (src_size / 2) - (crop_size / 2);
		int sx = cx + (src_size / 2) - (crop_size / 2);
		dst[idx] = src[sy * src_size + sx];
	}
}

__global__ void cuda_kernel_square(
		XFLOAT *A,
		int image_size)
{
	int pixel = threadIdx.x + blockIdx.x*blockDim.x;
	if(pixel<image_size)
		A[pixel] = A[pixel]*A[pixel];
}


__global__ void cuda_kernel_allweights_to_mweights(
		unsigned long * d_iorient,
		XFLOAT * d_allweights,
		XFLOAT * d_mweights,
		unsigned long orientation_num,
		unsigned long translation_num,
        int block_size
		)
{
	const size_t idx = (size_t)blockIdx.x * block_size + threadIdx.x;
	if (idx < (size_t)orientation_num * (size_t)translation_num)
	{
		const size_t iorient = idx / translation_num;
		const size_t itrans  = idx - iorient * translation_num;
		d_mweights[d_iorient[iorient] * translation_num + itrans] = d_allweights[idx];
	}
}

__global__ void cuda_kernel_initOrientations(RFLOAT *pdfs, XFLOAT *pdf_orientation, bool *pdf_orientation_zeros, size_t sz)
{
	int idx = blockIdx.x*blockDim.x + threadIdx.x;
	if(idx < sz){
		pdf_orientation_zeros[idx] = (pdfs[idx] == 0);
		if (pdfs[idx] == 0)
			pdf_orientation[idx] = 0.f;
		else
			pdf_orientation[idx] = log(pdfs[idx]);
	}
}

__global__ void cuda_kernel_griddingCorrect(RFLOAT *vol, int interpolator, RFLOAT rrval, RFLOAT r_min_nn,
											size_t iX, size_t iY, size_t iZ)
{
	int idx = blockIdx.x*blockDim.x + threadIdx.x;
	int idy = blockIdx.y*blockDim.y + threadIdx.y;
	int idz = blockIdx.z*blockDim.z + threadIdx.z;
	if(idx<iX && idy<iY && idz<iZ){
		int j = idx - iX/2;
		int i = idy - iY/2;
		int k = idz - iZ/2;
		RFLOAT r = sqrt((RFLOAT)(k*k+i*i+j*j));
		if (r > 0.)
		{
			RFLOAT rval = r / rrval;
			RFLOAT sinc = sin(PI * rval) / ( PI * rval);
			if (interpolator==NEAREST_NEIGHBOUR && r_min_nn == 0.)
				vol[idz*iX*iY + idy*iX + idx] /= sinc;
			else if (interpolator==TRILINEAR || (interpolator==NEAREST_NEIGHBOUR && r_min_nn > 0) )
				vol[idz*iX*iY + idy*iX + idx] /= sinc * sinc;
		}
	}
}

__global__ void cuda_kernel_updatePowerSpectrum(RFLOAT *dcounter, RFLOAT *dpower_spectrum, int sz)
{
	int idx = blockIdx.x*blockDim.x + threadIdx.x;
	if(idx<sz)
	{
		if (dcounter[idx] < 1.)
			dpower_spectrum[idx] = 0.;
		else
			dpower_spectrum[idx] /= dcounter[idx];
	}
}
