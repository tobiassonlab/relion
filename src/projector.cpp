/***************************************************************************
 *
 * Author: "Sjors H.W. Scheres"
 * MRC Laboratory of Molecular Biology
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/
#include "src/projector.h"
#include "src/cpu_skip_align_kernels.h"
#include <cmath>
#include <map>
#include <utility>
#include <src/jaz/gravis/t3Vector.h>
#include <src/time.h>
#include <src/jaz/image/buffered_image.h>
#ifdef _CUDA_ENABLED
	#include <cufft.h>
	#include "src/acc/cuda/cuda_reconstruct.h"
	#include "src/acc/cuda/vdam_gpu_mstep.h"
#elif _HIP_ENABLED
	#include <hipfft/hipfft.h>
#endif
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	#include <algorithm>
	#include <cerrno>
	#include <cstdint>
	#include <sys/types.h>
	#include <sys/ipc.h>
	#include <sys/sem.h>
	#include <unistd.h>
	#define SEMKEY 826976737978L /* key value for HIP semget() */
	#define PERMS 0666
#endif
//#define DEBUG

//#define PROJ_TIMING
#ifdef PROJ_TIMING
	Timer proj_timer;
	int TIMING_TOP = proj_timer.setNew("PROJECTOR - computeFourierTransformMap");
	int TIMING_GRID = proj_timer.setNew("PROJECTOR - gridCorr");
	int TIMING_PAD = proj_timer.setNew("PROJECTOR - padTransMap");
	int TIMING_CENTER = proj_timer.setNew("PROJECTOR - centerFFT");
	int TIMING_TRANS = proj_timer.setNew("PROJECTOR - transform");
	int TIMING_FAUX = proj_timer.setNew("PROJECTOR - Faux");
	int TIMING_POW = proj_timer.setNew("PROJECTOR - power_spectrum");
	int TIMING_INIT1 = proj_timer.setNew("PROJECTOR - init1");
	int TIMING_INIT2 = proj_timer.setNew("PROJECTOR - init2");
#define TIMING_TIC(id) proj_timer.tic(id)
#define TIMING_TOC(id) proj_timer.toc(id)
#else
#define TIMING_TIC(id)
#define TIMING_TOC(id)
#endif

using namespace gravis;

namespace
{
// Exact analytic 3x3 cofactor/determinant inverse (matching Matrix2D::inv() * scale)
// with zero heap allocation; falls back to Matrix2D::inv() for non-3x3 matrices.
inline void computeScaledAinv3x2(const Matrix2D<RFLOAT> &A, RFLOAT scale,
                                 RFLOAT &a00, RFLOAT &a01,
                                 RFLOAT &a10, RFLOAT &a11,
                                 RFLOAT &a20, RFLOAT &a21)
{
	if (MAT_XSIZE(A) == 3 && MAT_YSIZE(A) == 3)
	{
		const RFLOAT m00 = MAT_ELEM(A, 0, 0), m01 = MAT_ELEM(A, 0, 1), m02 = MAT_ELEM(A, 0, 2);
		const RFLOAT m10 = MAT_ELEM(A, 1, 0), m11 = MAT_ELEM(A, 1, 1), m12 = MAT_ELEM(A, 1, 2);
		const RFLOAT m20 = MAT_ELEM(A, 2, 0), m21 = MAT_ELEM(A, 2, 1), m22 = MAT_ELEM(A, 2, 2);

		const RFLOAT c00 =   m22 * m11 - m21 * m12;
		const RFLOAT c01 = -(m22 * m01 - m21 * m02);
		const RFLOAT c02 =   m12 * m01 - m11 * m02;
		const RFLOAT c10 = -(m22 * m10 - m20 * m12);
		const RFLOAT c11 =   m22 * m00 - m20 * m02;
		const RFLOAT c20 =   m21 * m10 - m20 * m11;
		const RFLOAT c21 = -(m21 * m00 - m20 * m01);

		const RFLOAT det = m00 * c00 + m10 * c01 + m20 * c02;
		a00 = (c00 / det) * scale;
		a01 = (c01 / det) * scale;
		a10 = (c10 / det) * scale;
		a11 = (c11 / det) * scale;
		a20 = (c20 / det) * scale;
		a21 = (c21 / det) * scale;
	}
	else
	{
		Matrix2D<RFLOAT> Ainv = A.inv();
		Ainv *= scale;
		a00 = Ainv(0, 0); a01 = Ainv(0, 1);
		a10 = Ainv(1, 0); a11 = Ainv(1, 1);
		a20 = Ainv(2, 0); a21 = Ainv(2, 1);
	}
}
} // anonymous namespace

void Projector::initialiseData(int current_size)
{
	// By default r_max is half ori_size
	if (current_size < 0)
		r_max = ori_size / 2;
	else
		r_max = current_size / 2;

	// Never allow r_max beyond Nyquist...
	r_max = XMIPP_MIN(r_max, ori_size / 2);

	// Set pad_size
	pad_size = 2 * (ROUND(padding_factor * r_max) + 1) + 1;

	// Short side of data array (resizeNoCp avoids copying old data before zeroing/overwrite)
	switch (ref_dim)
	{
	case 2:
		data.resizeNoCp(1, 1, pad_size, pad_size / 2 + 1);
		break;
	case 3:
		data.resizeNoCp(1, pad_size, pad_size, pad_size / 2 + 1);
		break;
	default:
		REPORT_ERROR("Projector::resizeData%%ERROR: Dimension of the data array should be 2 or 3");
	}

	// Set origin in the y.z-center, but on the left side for x.
	data.setXmippOrigin();
	data.xinit=0;

}
void Projector::initZeros(int current_size)
{
	initialiseData(current_size);
	data.initZeros();
}

long int Projector::getSize()
{
	// Short side of data array
	switch (ref_dim)
	{
		case 2:
			return (long int)pad_size * (long int)(pad_size / 2 + 1);
			break;
		case 3:
			return (long int)pad_size * (long int)pad_size * (long int)(pad_size / 2 + 1);
			break;
		default:
			REPORT_ERROR("Projector::resizeData%%ERROR: Dimension of the data array should be 2 or 3");
	}

}


// Fill data array with oversampled Fourier transform, and calculate its power spectrum
void Projector::computeFourierTransformMap(
		MultidimArray<RFLOAT> &vol_in, MultidimArray<RFLOAT> &power_spectrum,
		int current_size, int nr_threads, bool do_gridding, bool do_heavy, int min_ires,
		const MultidimArray<RFLOAT>* fourier_mask, bool do_gpu, size_t min_free_gpu_bytes,
		int gpu_device, FourierTransformer *ext_transformer,
		void *dst_tex_array_3d, bool *did_direct_upload)
{
	TIMING_TIC(TIMING_TOP);

	if (did_direct_upload != NULL)
		*did_direct_upload = false;

	TIMING_TIC(TIMING_INIT1);
	MultidimArray<RFLOAT> Mpad;
	MultidimArray<Complex > Faux;
	RFLOAT normfft;

	// Size of padded real-space volume
	int padoridim = ROUND(padding_factor * ori_size);
	// make sure padoridim is even
	padoridim += padoridim%2;
	// Re-calculate padding factor
	padding_factor = (float)padoridim/(float)ori_size;

	// Initialize data array of the oversampled transform
	ref_dim = vol_in.getDim();

	bool do_fourier_mask = (fourier_mask != NULL);

	// Compute Mpad dimensions & normfft without allocating giant host Mpad when GPU or !do_heavy
	size_t Mpad_size = 0;
	switch (ref_dim)
	{
	case 2:
		Mpad_size = (size_t)padoridim * (size_t)padoridim;
		if (data_dim == 2)
			normfft = (RFLOAT)(padding_factor * padding_factor);
		else
			normfft = (RFLOAT)(padding_factor * padding_factor * ori_size);
		break;
	case 3:
		Mpad_size = (size_t)padoridim * (size_t)padoridim * (size_t)padoridim;
		if (data_dim == 3)
			normfft = (RFLOAT)(padding_factor * padding_factor * padding_factor);
		else
			normfft = (RFLOAT)(padding_factor * padding_factor * padding_factor * ori_size);
		break;
	default:
		REPORT_ERROR("Projector::computeFourierTransformMap%%ERROR: Dimension of the data array should be 2 or 3");
	}

#if !defined(_CUDA_ENABLED) && !defined(_HIP_ENABLED)
	do_gpu = false;
	(void)min_free_gpu_bytes;
#endif
#ifndef _CUDA_ENABLED
	(void)gpu_device;
#endif
	// Avoid per-class GPU cuFFT plan + semaphore + cudaMalloc churn on tiny 2D references
	if (ref_dim != 3)
		do_gpu = false;

#if defined(_CUDA_ENABLED) && !defined(PROJECTOR_NO_TEXTURES) && !defined(ACC_DOUBLE_PRECISION)
	const bool want_direct_gpu_upload = (dst_tex_array_3d != NULL && ref_dim == 3 && do_heavy && do_gpu);
#else
	const bool want_direct_gpu_upload = false;
	(void)dst_tex_array_3d;
#endif

	// Wave 14A (D5, adapted from moritztng/tt-cryo relion5-setup-noheavy-fast):
	// When !do_heavy, this rank only receives data/power_spectrum via MPI_Bcast or peer_memory;
	// avoid zeroing hundreds of MBs of padded complex data that will be immediately overwritten.
	static const bool d5_noheavy_fast = []() {
		const char *e = std::getenv("RELION_NOHEAVY_FAST");
		return !(e && *e && std::atoi(e) == 0);
	}();
	if (!do_heavy && !want_direct_gpu_upload && d5_noheavy_fast)
	{
		initialiseData(current_size);
		power_spectrum.resizeNoCp(1, 1, 1, ori_size / 2 + 1);
		return;
	}

	// Allocate host output arrays OUTSIDE any GPU semaphore lock.
	// When performing direct GPU FP64->float2 3D texture upload, set metadata-only shape on data
	// without allocating host payload (coreAllocate); fallback allocates host data if GPU fails.
	if (want_direct_gpu_upload)
	{
		r_max = (current_size < 0) ? (ori_size / 2) : (current_size / 2);
		r_max = XMIPP_MIN(r_max, ori_size / 2);
		pad_size = 2 * (ROUND(padding_factor * r_max) + 1) + 1;
		data.clear();
		data.setDimensions(pad_size / 2 + 1, pad_size, pad_size, 1);
		data.setXmippOrigin();
		data.xinit = 0;
	}
	else
	{
		initZeros(current_size);
	}
	power_spectrum.initZeros(ori_size / 2 + 1);
	vol_in.setXmippOrigin();

	const int max_r2 = ROUND(r_max * padding_factor) * ROUND(r_max * padding_factor);
	int min_r2 = -1;
	if (min_ires > 0)
		min_r2 = ROUND(min_ires * padding_factor) * ROUND(min_ires * padding_factor);

	bool gpu_completed = false;

#ifdef _CUDA_ENABLED
	// Wave F-C: Fast persistent cuFFT plan + scratch path (eliminates per-iter cufftMakePlanMany64 & 8x cudaMalloc/cudaFree)
	if (do_heavy && do_gpu && ref_dim == 3 &&
	    (vdam_mstep::directPPrefMgpuMode() > 0 || vdam_mstep::vdamGpuMstepMode() > 0) &&
	    XSIZE(vol_in) == ori_size && YSIZE(vol_in) == ori_size && ZSIZE(vol_in) == ori_size &&
	    MULTIDIM_ARRAY(vol_in) != NULL &&
	    (want_direct_gpu_upload || MULTIDIM_ARRAY(data) != NULL))
	{
		int eff_dev = gpu_device;
		if (eff_dev < 0)
		{
			if (cudaGetDevice(&eff_dev) != cudaSuccess)
			{
				cudaGetLastError();
				eff_dev = -1;
			}
		}
		if (eff_dev >= 0)
		{
			const RFLOAT *fm_ptr = do_fourier_mask ? MULTIDIM_ARRAY(*fourier_mask) : NULL;
			const int fm_x = do_fourier_mask ? (int)XSIZE(*fourier_mask) : 0;
			const int fm_y = do_fourier_mask ? (int)YSIZE(*fourier_mask) : 0;
			const int fm_z = do_fourier_mask ? (int)ZSIZE(*fourier_mask) : 0;
			if (vdam_mstep::cudaProjectorComputeFT3DPersistent(
					MULTIDIM_ARRAY(vol_in),
					ori_size, padoridim, pad_size,
					(double)padding_factor, (double)normfft,
					max_r2, min_r2,
					do_gridding, interpolator, r_min_nn,
					fm_ptr, fm_x, fm_y, fm_z,
					MULTIDIM_ARRAY(power_spectrum),
					want_direct_gpu_upload ? NULL : MULTIDIM_ARRAY(data),
					want_direct_gpu_upload ? dst_tex_array_3d : NULL,
					eff_dev, min_free_gpu_bytes))
			{
				if (want_direct_gpu_upload && did_direct_upload != NULL)
					*did_direct_upload = true;
				TIMING_TOC(TIMING_TOP);
#ifdef PROJ_TIMING
				proj_timer.printTimes(false);
#endif
				return;
			}
		}
	}

	// Phased, fused CUDA path: honors min_free_gpu_bytes + 512 MiB, fixes cufftSetWorkArea order,
	// eliminates 1.5x CudaCustomAllocator over-alloc (peak ~7.8 GiB vs 12.2 GiB), and replaces
	// scale + CenterFFTbySign + 350M global FP64 atomics with a single fused shared-mem histogram kernel.
	if (do_heavy && do_gpu && ref_dim == 3)
	{
		struct ScopedCudaDev
		{
			int prev_dev = -1;
			bool switched = false;
			int active_dev = -1;
			bool init(int target_dev)
			{
				if (cudaGetDevice(&prev_dev) != cudaSuccess)
				{
					cudaGetLastError();
					return false;
				}
				if (target_dev >= 0 && target_dev != prev_dev)
				{
					if (cudaSetDevice(target_dev) != cudaSuccess)
					{
						cudaGetLastError();
						return false;
					}
					switched = true;
					active_dev = target_dev;
				}
				else
				{
					active_dev = prev_dev;
				}
				return true;
			}
			~ScopedCudaDev()
			{
				if (switched && prev_dev >= 0)
				{
					cudaSetDevice(prev_dev);
					cudaGetLastError();
				}
			}
		} dev_guard;

		CudaDeviceSemGuard sem_guard;

		if (dev_guard.init(gpu_device) && sem_guard.lock(dev_guard.active_dev, 0x50524F4Au))
		{
			struct ProjGpuAllocGuard
			{
				cufftHandle plan = 0;
				bool has_plan = false;
				RFLOAT *d_vol = NULL;
				RFLOAT *d_Mpad = NULL;
				Complex *d_Faux = NULL;
				void *d_fft_ws = NULL;
				Complex *d_data = NULL;
				RFLOAT *d_ps = NULL;
				RFLOAT *d_cnt = NULL;
				RFLOAT *d_fmask = NULL;
				~ProjGpuAllocGuard()
				{
					if (has_plan)
					{
						cudaDeviceSynchronize();
						cufftDestroy(plan);
						has_plan = false;
					}
					if (d_fmask) { cudaFree(d_fmask); d_fmask = NULL; }
					if (d_cnt) { cudaFree(d_cnt); d_cnt = NULL; }
					if (d_ps) { cudaFree(d_ps); d_ps = NULL; }
					if (d_data) { cudaFree(d_data); d_data = NULL; }
					if (d_fft_ws) { cudaFree(d_fft_ws); d_fft_ws = NULL; }
					if (d_Faux) { cudaFree(d_Faux); d_Faux = NULL; }
					if (d_Mpad) { cudaFree(d_Mpad); d_Mpad = NULL; }
					if (d_vol) { cudaFree(d_vol); d_vol = NULL; }
					cudaGetLastError();
				}
			} gpu;

			cufftHandle &plan = gpu.plan;
			bool &has_plan = gpu.has_plan;
			RFLOAT *&d_vol = gpu.d_vol;
			RFLOAT *&d_Mpad = gpu.d_Mpad;
			Complex *&d_Faux = gpu.d_Faux;
			void *&d_fft_ws = gpu.d_fft_ws;
			Complex *&d_data = gpu.d_data;
			RFLOAT *&d_ps = gpu.d_ps;
			RFLOAT *&d_cnt = gpu.d_cnt;
			RFLOAT *&d_fmask = gpu.d_fmask;

			const size_t Faux_sz = static_cast<size_t>(padoridim) * static_cast<size_t>(padoridim / 2 + 1)
			                     * ((ref_dim == 3) ? static_cast<size_t>(padoridim) : 1ULL);
			long long int n64[3] = {padoridim, padoridim, padoridim};
			cufftType cufft_type = (sizeof(RFLOAT) == sizeof(double)) ? CUFFT_D2Z : CUFFT_R2C;
			size_t ws_sz = 0;

			bool ok = (cufftCreate(&plan) == CUFFT_SUCCESS);
			if (ok)
			{
				has_plan = true;
				ok = (cufftSetAutoAllocation(plan, 0) == CUFFT_SUCCESS)
				  && (cufftMakePlanMany64(plan, ref_dim, n64, NULL, 0, 0, NULL, 0, 0, cufft_type, 1, &ws_sz) == CUFFT_SUCCESS);
			}

			const size_t vol_bytes = static_cast<size_t>(MULTIDIM_SIZE(vol_in)) * sizeof(RFLOAT);
			const size_t mpad_bytes = Mpad_size * sizeof(RFLOAT);
			const size_t faux_bytes = Faux_sz * sizeof(Complex);
			const size_t data_elems = static_cast<size_t>(MULTIDIM_SIZE(data));
			const size_t data_bytes = data_elems * sizeof(Complex);
			const int spec_sz = ori_size / 2 + 1;
			const size_t spec_bytes = static_cast<size_t>(spec_sz) * sizeof(RFLOAT);
			const size_t fmask_bytes = do_fourier_mask ? (static_cast<size_t>(MULTIDIM_SIZE(*fourier_mask)) * sizeof(RFLOAT)) : 0ULL;

			const size_t stage_a = vol_bytes + mpad_bytes;
			const size_t stage_b = mpad_bytes + faux_bytes + ws_sz;
			const size_t stage_c = faux_bytes + data_bytes + 2 * spec_bytes + fmask_bytes;
			size_t peak_req = std::max(stage_a, std::max(stage_b, stage_c));
			if (want_direct_gpu_upload)
			{
				const size_t stage_d = data_bytes + data_elems * (2 * sizeof(float)) + spec_bytes;
				peak_req = std::max(peak_req, stage_d);
			}
			const size_t safety_margin = min_free_gpu_bytes + (512ULL << 20);

			size_t mem_free = 0, mem_tot = 0;
			if (ok && cudaMemGetInfo(&mem_free, &mem_tot) == cudaSuccess && mem_free > peak_req + safety_margin)
			{
				// Stage A: H2D vol_in -> griddingCorrect -> padTranslatedMap -> free d_vol
				TIMING_TOC(TIMING_INIT1);
				TIMING_TIC(TIMING_GRID);
				if (cudaMalloc(&d_vol, vol_bytes) == cudaSuccess &&
					cudaMemcpy(d_vol, MULTIDIM_ARRAY(vol_in), vol_bytes, cudaMemcpyHostToDevice) == cudaSuccess)
				{
					if (do_gridding)
					{
						run_griddingCorrect(d_vol, interpolator, (RFLOAT)(ori_size * padding_factor), r_min_nn,
						                    XSIZE(vol_in), YSIZE(vol_in), ZSIZE(vol_in));
					}
					TIMING_TOC(TIMING_GRID);
					TIMING_TIC(TIMING_PAD);

					if (cudaMalloc(&d_Mpad, mpad_bytes) == cudaSuccess)
					{
						const int mpad_x0 = FIRST_XMIPP_INDEX(padoridim);
						const int mpad_x1 = LAST_XMIPP_INDEX(padoridim);
						const int mpad_y0 = FIRST_XMIPP_INDEX(padoridim);
						const int mpad_y1 = LAST_XMIPP_INDEX(padoridim);
						const int mpad_z0 = (ref_dim == 3) ? FIRST_XMIPP_INDEX(padoridim) : 0;
						const int mpad_z1 = (ref_dim == 3) ? LAST_XMIPP_INDEX(padoridim) : 0;
						run_padTranslatedMap(d_vol, d_Mpad,
							STARTINGX(vol_in), FINISHINGX(vol_in), STARTINGY(vol_in), FINISHINGY(vol_in), STARTINGZ(vol_in), FINISHINGZ(vol_in),
							mpad_x0, mpad_x1, mpad_y0, mpad_y1, mpad_z0, mpad_z1);
						cudaFree(d_vol);
						d_vol = NULL;
						TIMING_TOC(TIMING_PAD);

						// Stage B: cuFFT D2Z/R2C with cufftSetWorkArea AFTER cufftMakePlanMany -> free d_fft_ws & d_Mpad
						TIMING_TIC(TIMING_TRANS);
						if (cudaMalloc(&d_Faux, faux_bytes) == cudaSuccess &&
							(ws_sz == 0 || (cudaMalloc(&d_fft_ws, ws_sz) == cudaSuccess && cufftSetWorkArea(plan, d_fft_ws) == CUFFT_SUCCESS)))
						{
							cufftResult fft_err = (sizeof(RFLOAT) == sizeof(double))
								? cufftExecD2Z(plan, (cufftDoubleReal*)d_Mpad, (cufftDoubleComplex*)d_Faux)
								: cufftExecR2C(plan, (cufftReal*)d_Mpad, (cufftComplex*)d_Faux);
							cudaError_t sync_err = cudaDeviceSynchronize();
							cufftDestroy(plan);
							has_plan = false;
							if (d_fft_ws) { cudaFree(d_fft_ws); d_fft_ws = NULL; }
							cudaFree(d_Mpad);
							d_Mpad = NULL;
							TIMING_TOC(TIMING_TRANS);

							if (fft_err == CUFFT_SUCCESS && sync_err == cudaSuccess)
							{
								// Stage C: Fused scale + CenterFFTbySign + ddata window + shared-mem power spectrum
								TIMING_TIC(TIMING_FAUX);
								bool alloc_c = (cudaMalloc(&d_data, data_bytes) == cudaSuccess)
								            && (cudaMalloc(&d_ps, spec_bytes) == cudaSuccess)
								            && (cudaMalloc(&d_cnt, spec_bytes) == cudaSuccess)
								            && (cudaMemset(d_data, 0, data_bytes) == cudaSuccess)
								            && (cudaMemset(d_ps, 0, spec_bytes) == cudaSuccess)
								            && (cudaMemset(d_cnt, 0, spec_bytes) == cudaSuccess);
								int fmXsz = 0, fmYsz = 0, fmZsz = 0;
								if (alloc_c && do_fourier_mask)
								{
									alloc_c = (cudaMalloc(&d_fmask, fmask_bytes) == cudaSuccess)
									       && (cudaMemcpy(d_fmask, MULTIDIM_ARRAY(*fourier_mask), fmask_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
									fmXsz = XSIZE(*fourier_mask);
									fmYsz = YSIZE(*fourier_mask);
									fmZsz = ZSIZE(*fourier_mask);
								}
								if (alloc_c)
								{
									const RFLOAT combined_scale = normfft / static_cast<RFLOAT>(Mpad_size);
									run_calcPowerSpectrumFused(
										d_Faux, padoridim, d_data, YSIZE(data),
										d_ps, d_cnt, spec_sz,
										max_r2, min_r2, combined_scale, padding_factor,
										d_fmask, fmXsz, fmYsz, fmZsz,
										do_fourier_mask, ref_dim == 3);
									run_updatePowerSpectrum(d_cnt, spec_sz, d_ps);

									// Release no-longer-needed Stage C buffers before D2D float2 conversion or D2H transfer
									if (d_fmask) { cudaFree(d_fmask); d_fmask = NULL; }
									if (d_cnt) { cudaFree(d_cnt); d_cnt = NULL; }
									if (d_Faux) { cudaFree(d_Faux); d_Faux = NULL; }

#if !defined(PROJECTOR_NO_TEXTURES) && !defined(ACC_DOUBLE_PRECISION)
									if (want_direct_gpu_upload)
									{
										if (cudaConvertComplexDoubleToFloat2AndCopy3DArray(
												d_data, dst_tex_array_3d,
												(int)XSIZE(data), (int)YSIZE(data), (int)ZSIZE(data)) &&
											cudaMemcpy(MULTIDIM_ARRAY(power_spectrum), d_ps, spec_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
											cudaDeviceSynchronize() == cudaSuccess)
										{
											if (did_direct_upload != NULL)
												*did_direct_upload = true;
											gpu_completed = true;
										}
									}
									else
#endif
									{
										if (cudaMemcpy(MULTIDIM_ARRAY(data), d_data, data_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
											cudaMemcpy(MULTIDIM_ARRAY(power_spectrum), d_ps, spec_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
											cudaDeviceSynchronize() == cudaSuccess)
										{
											gpu_completed = true;
										}
									}
								}
								TIMING_TOC(TIMING_FAUX);
							}
						}
					}
				}
			}
		}
		else
		{
			cudaGetLastError();
		}

		if (gpu_completed)
		{
			TIMING_TOC(TIMING_TOP);
#ifdef PROJ_TIMING
			proj_timer.printTimes(false);
#endif
			return;
		}
		// Clean fallback to CPU path (allocate host data if bypassed for direct GPU upload, and reset output buffers)
		if (want_direct_gpu_upload)
		{
			initZeros(current_size);
		}
		else
		{
			data.initZeros();
		}
		power_spectrum.initZeros();
		do_gpu = false;
	}
#elif _HIP_ENABLED
	static int semid = -1;
	struct sembuf op_lock[2]=  { 0, 0, 0, /* wait for sem #0 to become 0 */
							 0, 1, SEM_UNDO /* then increment sem #0 by 1 */ };
	struct sembuf op_unlock[1]= { 0, -1, (IPC_NOWAIT | SEM_UNDO) /* decrement sem #0 by 1 (sets it to 0) */ };

	size_t mem_req, ws_sz;
	size_t Faux_sz = (size_t)padoridim * (size_t)(padoridim/2 + 1);
	int n[3] = {padoridim, padoridim, padoridim};
	hipfftType hipfft_type = HIPFFT_R2C;
	if(sizeof(RFLOAT) == sizeof(double))
		hipfft_type = HIPFFT_D2Z;

	if(ref_dim == 3)
		Faux_sz *= (size_t)padoridim;

	mem_req =  (size_t)1024;
	if(do_heavy && do_gpu)
	{
		hipfftEstimateMany(ref_dim, n, NULL, 0, 0, NULL, 0, 0, hipfft_type, 1, &ws_sz);

		mem_req = (size_t)sizeof(RFLOAT)*MULTIDIM_SIZE(vol_in) +
			  (size_t)sizeof(Complex)*Faux_sz +
			  (size_t)sizeof(RFLOAT)*Mpad_size +
			  ws_sz + 4096;
	}

	HipCustomAllocator *allocator = NULL;
	if(do_gpu && do_heavy)
	{
		int devid;
		size_t mem_free, mem_tot;
		if (semid <0)
		{
			HANDLE_ERROR(hipGetDevice(&devid));
			if ( ( semid=semget(SEMKEY+devid, 1, IPC_CREAT | PERMS )) < 0 )
				REPORT_ERROR("semget error");
		}
		if (semop(semid, &op_lock[0], 2) < 0)
			REPORT_ERROR("semop lock error");

		HANDLE_ERROR(hipMemGetInfo(&mem_free, &mem_tot));
		if(mem_free > mem_req + min_free_gpu_bytes)
			allocator = new HipCustomAllocator(mem_req, (size_t)16);
		else
		{
			do_gpu = false;
			if (semop(semid, &op_unlock[0], 1) < 0)
				REPORT_ERROR("semop unlock error");
		}
	}
	if (do_heavy && do_gpu)
	{
		AccPtrFactory ptrFactory(allocator);
		AccPtr<RFLOAT> dMpad = ptrFactory.make<RFLOAT>(Mpad_size);
		AccPtr<Complex> dFaux = ptrFactory.make<Complex>(Faux_sz);
		AccPtr<RFLOAT> dvol = ptrFactory.make<RFLOAT>(MULTIDIM_SIZE(vol_in));
		dvol.setHostPtr(MULTIDIM_ARRAY(vol_in));
		dvol.accAlloc();
		dvol.cpToDevice();
		if (do_gridding)
			run_griddingCorrect(~dvol, interpolator, (RFLOAT)(ori_size * padding_factor), r_min_nn, XSIZE(vol_in), YSIZE(vol_in), ZSIZE(vol_in));
		dMpad.accAlloc();
		const int mpad_x0 = FIRST_XMIPP_INDEX(padoridim), mpad_x1 = LAST_XMIPP_INDEX(padoridim);
		const int mpad_y0 = FIRST_XMIPP_INDEX(padoridim), mpad_y1 = LAST_XMIPP_INDEX(padoridim);
		const int mpad_z0 = (ref_dim == 3) ? FIRST_XMIPP_INDEX(padoridim) : 0;
		const int mpad_z1 = (ref_dim == 3) ? LAST_XMIPP_INDEX(padoridim) : 0;
		run_padTranslatedMap(~dvol, ~dMpad,
			STARTINGX(vol_in), FINISHINGX(vol_in), STARTINGY(vol_in), FINISHINGY(vol_in), STARTINGZ(vol_in), FINISHINGZ(vol_in),
			mpad_x0, mpad_x1, mpad_y0, mpad_y1, mpad_z0, mpad_z1);
		dvol.freeDevice();
		dFaux.accAlloc();
		hipfftHandle plan;
		if (hipfftCreate(&plan) != HIPFFT_SUCCESS) REPORT_ERROR("failed to create hipfft plan");
		hipfftSetAutoAllocation(plan, 0);
		if (hipfftMakePlanMany(plan, ref_dim, n, NULL, 0, 0, NULL, 0, 0, hipfft_type, 1, &ws_sz) != HIPFFT_SUCCESS)
			REPORT_ERROR("failed to create hipfft plan");
		if (sizeof(RFLOAT) == sizeof(double))
			{ if (hipfftExecD2Z(plan, (hipfftDoubleReal*)~dMpad, (hipfftDoubleComplex*)~dFaux) != HIPFFT_SUCCESS) REPORT_ERROR("failed to exec fft"); }
		else
			{ if (hipfftExecR2C(plan, (hipfftReal*)~dMpad, (hipfftComplex*)~dFaux) != HIPFFT_SUCCESS) REPORT_ERROR("failed to exec fft"); }
		hipfftDestroy(plan);
		scale((RFLOAT*)~dFaux, 2 * dFaux.getSize(), 1. / (RFLOAT)Mpad_size);
		run_CenterFFTbySign(~dFaux, padoridim / 2 + 1, padoridim, (ref_dim == 3) ? padoridim : 1);
		dMpad.freeIfSet();

		int fourier_mask_sz = do_fourier_mask ? MULTIDIM_SIZE(*fourier_mask) : 16;
		int fmXsz = 0, fmYsz = 0, fmZsz = 0;
		AccPtr<Complex> ddata = ptrFactory.make<Complex>(MULTIDIM_SIZE(data));
		AccPtr<RFLOAT> dfourier_mask = ptrFactory.make<RFLOAT>(fourier_mask_sz);
		AccPtr<RFLOAT> dpower_spectrum = ptrFactory.make<RFLOAT>(ori_size / 2 + 1);
		AccPtr<RFLOAT> dcounter = ptrFactory.make<RFLOAT>(ori_size / 2 + 1);
		ddata.accAlloc(); dpower_spectrum.accAlloc(); dcounter.accAlloc();
		ddata.deviceInit(0); dpower_spectrum.deviceInit(0); dcounter.deviceInit(0);
		dfourier_mask.accAlloc();
		if (do_fourier_mask)
		{
			dfourier_mask.setHostPtr(MULTIDIM_ARRAY(*fourier_mask));
			dfourier_mask.cpToDevice();
			fmXsz = XSIZE(*fourier_mask); fmYsz = YSIZE(*fourier_mask); fmZsz = ZSIZE(*fourier_mask);
		}
		run_calcPowerSpectrum(~dFaux, padoridim, ~ddata, YSIZE(data), ~dpower_spectrum, ~dcounter,
		                      max_r2, min_r2, normfft, padding_factor, (RFLOAT)1.0,
		                      ~dfourier_mask, fmXsz, fmYsz, fmZsz, do_fourier_mask, ref_dim == 3);
		ddata.setHostPtr(MULTIDIM_ARRAY(data));
		ddata.cpToHost();
		run_updatePowerSpectrum(~dcounter, dcounter.getSize(), ~dpower_spectrum);
		dpower_spectrum.setHostPtr(MULTIDIM_ARRAY(power_spectrum));
		dpower_spectrum.cpToHost();
		ddata.freeIfSet(); dpower_spectrum.freeIfSet(); dcounter.freeIfSet();
		dfourier_mask.freeIfSet(); dFaux.freeIfSet();
		delete allocator;
		if (semop(semid, &op_unlock[0], 1) < 0) REPORT_ERROR("semop unlock error");
		TIMING_TOC(TIMING_TOP);
		return;
	}
#endif

	// CPU path (treats vol_in as strictly read-only by fusing griddingCorrect into the Mpad copy!)
	if (!do_heavy)
	{
		TIMING_TOC(TIMING_TOP);
		return;
	}

	// Wave 14B (D6a, adapted from moritztng/tt-cryo relion5-ref-pruned):
	// Pruned separable 3D forward FFT for CPU fallback when padoridim > ori_size or pad_size < padoridim.
	// Avoids allocating and transforming full padoridim^3 zero-padded cubes (e.g. 720^3 / 1024^3).
#if !defined(MKLFFT)
	static const int d6_ref_pruned_mode = []() {
		const char *e = std::getenv("RELION_REF_PRUNED");
		return (e && *e) ? std::atoi(e) : 1;
	}();
	const bool can_pruned_ref = (d6_ref_pruned_mode > 0) &&
		(ref_dim == 3) && (ori_size > 0) && (ori_size % 2 == 0) &&
		(padoridim >= ori_size) && (padoridim % 2 == 0) &&
		(padoridim > ori_size || pad_size < padoridim) &&
		(XSIZE(vol_in) == (size_t)ori_size && YSIZE(vol_in) == (size_t)ori_size && ZSIZE(vol_in) == (size_t)ori_size);
	if (can_pruned_ref)
	{
#ifdef RELION_SINGLE_PRECISION
		typedef fftwf_complex d6_cplx;
		typedef fftwf_plan d6_plan;
#define D6_FFTW(fn) fftwf_##fn
#else
		typedef fftw_complex d6_cplx;
		typedef fftw_plan d6_plan;
#define D6_FFTW(fn) fftw_##fn
#endif
		const long int n = (long int)ori_size;
		const long int N = (long int)padoridim;
		const long int off = N / 2 - n / 2;
		const long int max_r = ROUND(r_max * padding_factor);
		const long int Kx = XMIPP_MIN(N / 2 + 1, max_r + 1);
		std::vector<int> idx, freq;
		idx.reserve((size_t)XMIPP_MIN(N, 2 * max_r + 1));
		freq.reserve((size_t)XMIPP_MIN(N, 2 * max_r + 1));
		for (int m = 0; m < (int)N; m++)
		{
			const int f = (m <= (int)(N / 2)) ? m : (m - (int)N);
			if ((long int)f * (long int)f <= (long int)max_r2)
			{
				idx.push_back(m);
				freq.push_back(f);
			}
		}
		const long int M = (long int)idx.size();
		const RFLOAT inv_N3 = (RFLOAT)1.0 / ((RFLOAT)N * (RFLOAT)N * (RFLOAT)N);
		const RFLOAT inv_pad = (RFLOAT)1.0 / (RFLOAT)padding_factor;
		const int spec_sz = ori_size / 2 + 1;

		const bool is_nn = (interpolator == NEAREST_NEIGHBOUR && r_min_nn == 0);
		const bool is_tri = (interpolator == TRILINEAR || (interpolator == NEAREST_NEIGHBOUR && r_min_nn > 0));
		if (do_gridding && !is_nn && !is_tri)
			REPORT_ERROR("BUG Projector::griddingCorrect: unrecognised interpolator scheme.");
		const RFLOAT inv_grid_norm = (RFLOAT)1.0 / (RFLOAT)(ori_size * padding_factor);

		// Cache 1D FFTW plans (px, pc) by padded size N (immortal, protected by FFTW plan mutex)
		struct D6PlanPair
		{
			d6_plan px;
			d6_plan pc;
		};
		static std::map<long int, D6PlanPair> *d6_plan_cache = new std::map<long int, D6PlanPair>();
		const bool cache_d6_plans = (cpu_sa::par3dMode() > 0);

		d6_plan px = NULL, pc = NULL;
		if (cache_d6_plans)
		{
			bool plan_oom = false;
			#pragma omp critical(FourierTransformer_fftw_plan)
			{
				auto it = d6_plan_cache->find(N);
				if (it != d6_plan_cache->end())
				{
					px = it->second.px;
					pc = it->second.pc;
				}
				else
				{
					RFLOAT *plan_r = (RFLOAT *)D6_FFTW(malloc)(sizeof(RFLOAT) * N);
					d6_cplx *plan_a = (d6_cplx *)D6_FFTW(malloc)(sizeof(d6_cplx) * N);
					d6_cplx *plan_b = (d6_cplx *)D6_FFTW(malloc)(sizeof(d6_cplx) * N);
					if (!plan_r || !plan_a || !plan_b)
					{
						if (plan_r) D6_FFTW(free)(plan_r);
						if (plan_a) D6_FFTW(free)(plan_a);
						if (plan_b) D6_FFTW(free)(plan_b);
						plan_oom = true;
					}
					else
					{
#if defined(HAVE_FFTW_THREADS)
						D6_FFTW(plan_with_nthreads)(1);
#endif
						px = D6_FFTW(plan_dft_r2c_1d)((int)N, plan_r, plan_b, FFTW_ESTIMATE);
						pc = D6_FFTW(plan_dft_1d)((int)N, plan_a, plan_b, FFTW_FORWARD, FFTW_ESTIMATE);
#if defined(HAVE_FFTW_THREADS)
						D6_FFTW(plan_with_nthreads)(FourierTransformer::getFftwPlanThreads());
#endif
						D6_FFTW(free)(plan_r); D6_FFTW(free)(plan_a); D6_FFTW(free)(plan_b);
						(*d6_plan_cache)[N] = D6PlanPair{px, pc};
					}
				}
			}
			if (plan_oom)
				REPORT_ERROR("Projector::computeFourierTransformMap(D6): out of memory for plan scratch");
		}
		else
		{
			RFLOAT *plan_r = (RFLOAT *)D6_FFTW(malloc)(sizeof(RFLOAT) * N);
			d6_cplx *plan_a = (d6_cplx *)D6_FFTW(malloc)(sizeof(d6_cplx) * N);
			d6_cplx *plan_b = (d6_cplx *)D6_FFTW(malloc)(sizeof(d6_cplx) * N);
			if (!plan_r || !plan_a || !plan_b)
				REPORT_ERROR("Projector::computeFourierTransformMap(D6): out of memory for plan scratch");
			#pragma omp critical(FourierTransformer_fftw_plan)
			{
#if defined(HAVE_FFTW_THREADS)
				D6_FFTW(plan_with_nthreads)(1);
#endif
				px = D6_FFTW(plan_dft_r2c_1d)((int)N, plan_r, plan_b, FFTW_ESTIMATE);
				pc = D6_FFTW(plan_dft_1d)((int)N, plan_a, plan_b, FFTW_FORWARD, FFTW_ESTIMATE);
#if defined(HAVE_FFTW_THREADS)
				D6_FFTW(plan_with_nthreads)(FourierTransformer::getFftwPlanThreads());
#endif
			}
			D6_FFTW(free)(plan_r); D6_FFTW(free)(plan_a); D6_FFTW(free)(plan_b);
		}

		std::vector<Complex> T1((size_t)n * (size_t)n * (size_t)Kx);
		std::vector<Complex> T2((size_t)n * (size_t)M * (size_t)Kx);

		const bool use_omp =
#ifdef _OPENMP
			!omp_in_parallel()
#else
			false
#endif
			;
		const int nthr = use_omp ? std::max(1, nr_threads) : 1;
		std::vector<std::vector<RFLOAT>> thr_ps(nthr, std::vector<RFLOAT>(spec_sz, 0.0));
		std::vector<std::vector<RFLOAT>> thr_cnt(nthr, std::vector<RFLOAT>(spec_sz, 0.0));
		const long int half_n = n / 2;

		#pragma omp parallel num_threads(nthr) if(use_omp)
		{
			const int tid =
#ifdef _OPENMP
				use_omp ? omp_get_thread_num() : 0;
#else
				0;
#endif
			RFLOAT *l_ps = thr_ps[tid].data();
			RFLOAT *l_cnt = thr_cnt[tid].data();
			RFLOAT *rin = (RFLOAT *)D6_FFTW(malloc)(sizeof(RFLOAT) * N);
			d6_cplx *a = (d6_cplx *)D6_FFTW(malloc)(sizeof(d6_cplx) * N);
			d6_cplx *b = (d6_cplx *)D6_FFTW(malloc)(sizeof(d6_cplx) * N);
			if (!rin || !a || !b)
				REPORT_ERROR("Projector D6 pruned 3D FFT: fftw_malloc failed");
			memset(rin, 0, sizeof(RFLOAT) * N);
			memset(a, 0, sizeof(d6_cplx) * N);

			// Pass 1: X forward 1D r2c FFTs with fused gridding correction
			#pragma omp for collapse(2) schedule(static)
			for (long int z = 0; z < n; z++)
			{
				for (long int y = 0; y < n; y++)
				{
					const RFLOAT *src = &DIRECT_A3D_ELEM(vol_in, z, y, 0);
					if (do_gridding)
					{
						const RFLOAT k = (RFLOAT)(z - half_n);
						const RFLOAT i = (RFLOAT)(y - half_n);
						const RFLOAT ki2 = k * k + i * i;
						for (long int x = 0; x < n; x++)
						{
							RFLOAT val = src[x];
							const RFLOAT j = (RFLOAT)(x - half_n);
							const RFLOAT r2 = ki2 + j * j;
							if (r2 > 0.)
							{
								const RFLOAT pi_rval = PI * sqrt(r2) * inv_grid_norm;
								const RFLOAT sinc = sin(pi_rval) / pi_rval;
								val /= is_nn ? sinc : (sinc * sinc);
							}
							rin[off + x] = val;
						}
					}
					else
					{
						memcpy(rin + off, src, sizeof(RFLOAT) * (size_t)n);
					}
					D6_FFTW(execute_dft_r2c)(px, rin, b);
					Complex *dst = &T1[((size_t)z * (size_t)n + (size_t)y) * (size_t)Kx];
					for (long int j = 0; j < Kx; j++)
						dst[j] = Complex(b[j][0], b[j][1]);
				}
			}

			// Pass 2: Y forward 1D c2c FFTs -> retain only M rows within max_r2
			#pragma omp for collapse(2) schedule(static)
			for (long int z = 0; z < n; z++)
			{
				for (long int j = 0; j < Kx; j++)
				{
					const Complex *src_z = &T1[(size_t)z * (size_t)n * (size_t)Kx + (size_t)j];
					for (long int y = 0; y < n; y++)
					{
						const Complex &v = src_z[(size_t)y * (size_t)Kx];
						a[off + y][0] = v.real;
						a[off + y][1] = v.imag;
					}
					D6_FFTW(execute_dft)(pc, a, b);
					Complex *dst_z = &T2[(size_t)z * (size_t)M * (size_t)Kx + (size_t)j];
					for (long int mi = 0; mi < M; mi++)
					{
						const d6_cplx &v = b[idx[mi]];
						dst_z[(size_t)mi * (size_t)Kx] = Complex(v[0], v[1]);
					}
				}
			}

			// Pass 3: Z forward 1D c2c FFTs -> sign flip, normfft, fourier_mask, power_spectrum, min_r2
			#pragma omp for collapse(2) schedule(dynamic, 32)
			for (long int mi = 0; mi < M; mi++)
			{
				for (long int j = 0; j < Kx; j++)
				{
					const long int ip = freq[mi];
					const long int ip2_j2 = ip * ip + j * j;
					if (ip2_j2 > (long int)max_r2)
						continue;
					for (long int z = 0; z < n; z++)
					{
						const Complex &v = T2[((size_t)z * (size_t)M + (size_t)mi) * (size_t)Kx + (size_t)j];
						a[off + z][0] = v.real;
						a[off + z][1] = v.imag;
					}
					D6_FFTW(execute_dft)(pc, a, b);
					for (long int mk = 0; mk < M; mk++)
					{
						const long int kp = freq[mk];
						const long int r2 = kp * kp + ip2_j2;
						if (r2 > (long int)max_r2)
							continue;
						const d6_cplx &vk = b[idx[mk]];
						Complex v(vk[0] * inv_N3, vk[1] * inv_N3);
						if (((kp ^ ip ^ j) & 1L) != 0L)
						{
							v.real = -v.real;
							v.imag = -v.imag;
						}
						RFLOAT w = 1.0;
						if (do_fourier_mask)
							w = FFTW_ELEM(*fourier_mask, ROUND(kp * inv_pad), ROUND(ip * inv_pad), ROUND(j * inv_pad));
						const Complex val = w * v * normfft;
						A3D_ELEM(data, kp, ip, j) = val;

						const int ires = ROUND(sqrt((RFLOAT)r2) * inv_pad);
						l_ps[ires] += norm(val) * (RFLOAT)0.5;
						l_cnt[ires] += w;

						if (r2 <= min_r2)
							A3D_ELEM(data, kp, ip, j) = 0;
					}
				}
			}

			D6_FFTW(free)(rin);
			D6_FFTW(free)(a);
			D6_FFTW(free)(b);
		}

		if (!cache_d6_plans)
		{
			#pragma omp critical(FourierTransformer_fftw_plan)
			{
				D6_FFTW(destroy_plan)(px);
				D6_FFTW(destroy_plan)(pc);
			}
		}
#undef D6_FFTW

		MultidimArray<RFLOAT> counter(power_spectrum);
		counter.initZeros();
		for (int t = 0; t < nthr; t++)
		{
			for (int s = 0; s < spec_sz; s++)
			{
				DIRECT_A1D_ELEM(power_spectrum, s) += thr_ps[t][s];
				DIRECT_A1D_ELEM(counter, s) += thr_cnt[t][s];
			}
		}
		FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(power_spectrum)
		{
			if (DIRECT_A1D_ELEM(counter, i) < 1.)
				DIRECT_A1D_ELEM(power_spectrum, i) = 0.;
			else
				DIRECT_A1D_ELEM(power_spectrum, i) /= DIRECT_A1D_ELEM(counter, i);
		}

		if (d6_ref_pruned_mode == 2)
		{
			MultidimArray<Complex> data_pruned = data;
			MultidimArray<RFLOAT> ps_pruned = power_spectrum;
			// Temporarily run stock path below into data/power_spectrum and compare
			data.initZeros();
			power_spectrum.initZeros();
			Mpad.initZeros(padoridim, padoridim, padoridim);
			Mpad.setXmippOrigin();
			FOR_ALL_ELEMENTS_IN_ARRAY3D(vol_in)
			{
				RFLOAT val = A3D_ELEM(vol_in, k, i, j);
				if (do_gridding)
				{
					const RFLOAT r2 = (RFLOAT)(k * k + i * i + j * j);
					if (r2 > 0.)
					{
						const RFLOAT pi_rval = PI * sqrt(r2) * inv_grid_norm;
						const RFLOAT sinc = sin(pi_rval) / pi_rval;
						val /= is_nn ? sinc : (sinc * sinc);
					}
				}
				A3D_ELEM(Mpad, k, i, j) = val;
			}
			FourierTransformer ref_tr;
			ref_tr.FourierTransform(Mpad, Faux, false);
			CenterFFTbySign(Faux);
			Mpad.clear();
			double max_err = 0.0, max_mag = 1.0;
			for (long int mi = 0; mi < M; mi++)
			{
				const long int ip = freq[mi];
				const long int ii = (ip < 0) ? (ip + N) : ip;
				for (long int mk = 0; mk < M; mk++)
				{
					const long int kp = freq[mk];
					const long int kk = (kp < 0) ? (kp + N) : kp;
					for (long int j = 0; j < Kx; j++)
					{
						const long int r2 = kp * kp + ip * ip + j * j;
						if (r2 > (long int)max_r2 || r2 <= min_r2) continue;
						RFLOAT w = 1.0;
						if (do_fourier_mask)
							w = FFTW_ELEM(*fourier_mask, ROUND(kp * inv_pad), ROUND(ip * inv_pad), ROUND(j * inv_pad));
						const Complex rv = w * DIRECT_A3D_ELEM(Faux, kk, ii, j) * normfft;
						const Complex gv = A3D_ELEM(data_pruned, kp, ip, j);
						max_mag = std::max(max_mag, std::max(std::fabs((double)rv.real), std::fabs((double)rv.imag)));
						max_err = std::max(max_err, std::max(std::fabs((double)gv.real - (double)rv.real), std::fabs((double)gv.imag - (double)rv.imag)));
					}
				}
			}
			data = data_pruned;
			power_spectrum = ps_pruned;
			if (max_err > 1e-10 * max_mag)
				REPORT_ERROR("RELION_REF_PRUNED=2 self-check mismatch against stock 3D FFT");
		}
		TIMING_TOC(TIMING_TOP);
		return;
	}
#endif

	if (ref_dim == 2)
		Mpad.initZeros(padoridim, padoridim);
	else
		Mpad.initZeros(padoridim, padoridim, padoridim);
	Mpad.setXmippOrigin();
	TIMING_TOC(TIMING_INIT1);

	TIMING_TIC(TIMING_PAD);
	{
		const long int vz0 = STARTINGZ(vol_in), vz1 = FINISHINGZ(vol_in);
		const long int vy0 = STARTINGY(vol_in), vy1 = FINISHINGY(vol_in);
		const long int vx0 = STARTINGX(vol_in), vx1 = FINISHINGX(vol_in);
		const bool use_omp = (ref_dim == 3 && NZYXSIZE(vol_in) > 65536)
#ifdef _OPENMP
			&& !omp_in_parallel()
#endif
			;

		if (do_gridding)
		{
			const bool is_nn = (interpolator == NEAREST_NEIGHBOUR && r_min_nn == 0);
			const bool is_tri = (interpolator == TRILINEAR || (interpolator == NEAREST_NEIGHBOUR && r_min_nn > 0));
			if (!is_nn && !is_tri)
				REPORT_ERROR("BUG Projector::griddingCorrect: unrecognised interpolator scheme.");
			const RFLOAT inv_norm = (RFLOAT)1.0 / (RFLOAT)(ori_size * padding_factor);

			#pragma omp parallel for schedule(static) if(use_omp)
			for (long int k = vz0; k <= vz1; k++)
			{
				const RFLOAT k2 = (RFLOAT)(k * k);
				for (long int i = vy0; i <= vy1; i++)
				{
					const RFLOAT ki2 = k2 + (RFLOAT)(i * i);
					const RFLOAT* src = &A3D_ELEM(vol_in, k, i, 0);
					RFLOAT* dst = &A3D_ELEM(Mpad, k, i, 0);
					for (long int j = vx0; j <= vx1; j++)
					{
						RFLOAT val = src[j];
						const RFLOAT r2 = ki2 + (RFLOAT)(j * j);
						if (r2 > 0.)
						{
							const RFLOAT pi_rval = PI * sqrt(r2) * inv_norm;
							const RFLOAT sinc = sin(pi_rval) / pi_rval;
							val /= is_nn ? sinc : (sinc * sinc);
						}
						dst[j] = val;
					}
				}
			}
		}
		else
		{
			#pragma omp parallel for schedule(static) if(use_omp)
			for (long int k = vz0; k <= vz1; k++)
				for (long int i = vy0; i <= vy1; i++)
				{
					const RFLOAT* src = &A3D_ELEM(vol_in, k, i, vx0);
					RFLOAT* dst = &A3D_ELEM(Mpad, k, i, vx0);
					std::copy(src, src + (vx1 - vx0 + 1), dst);
				}
		}
	}
	TIMING_TOC(TIMING_PAD);

	TIMING_TIC(TIMING_TRANS);
	FourierTransformer local_transformer;
	FourierTransformer &transformer = (ext_transformer != NULL) ? *ext_transformer : local_transformer;
	transformer.FourierTransform(Mpad, Faux, false);
	TIMING_TOC(TIMING_TRANS);

	TIMING_TIC(TIMING_CENTER);
	CenterFFTbySign(Faux);
	TIMING_TOC(TIMING_CENTER);

	TIMING_TIC(TIMING_INIT2);
	Mpad.clear();
	transformer.fReal = NULL;
	transformer.dataPtr = NULL;
	MultidimArray<RFLOAT> counter(power_spectrum);
	counter.initZeros();
	TIMING_TOC(TIMING_INIT2);

	TIMING_TIC(TIMING_FAUX);
	{
		// Exact Nyquist-safe tight loop bounds matching FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Faux)
		const long int fzdim = ZSIZE(Faux);
		const long int fydim = YSIZE(Faux);
		const long int fxdim = XSIZE(Faux);
		const long int max_r = ROUND(r_max * padding_factor);
		const long int kp_min = (ref_dim == 3) ? -XMIPP_MIN(max_r, fzdim - fxdim) : 0;
		const long int kp_max = (ref_dim == 3) ?  XMIPP_MIN(max_r, fxdim - 1) : 0;
		const long int ip_min = -XMIPP_MIN(max_r, fydim - fxdim);
		const long int ip_max =  XMIPP_MIN(max_r, fxdim - 1);
		const long int jp_max =  XMIPP_MIN(max_r, fxdim - 1);
		const RFLOAT inv_pad = (RFLOAT)1.0 / (RFLOAT)padding_factor;
		const int spec_sz = ori_size / 2 + 1;

		const bool use_omp = (ref_dim == 3 && (kp_max - kp_min + 1) >= 8)
#ifdef _OPENMP
			&& !omp_in_parallel()
#endif
			;
		const int nthr = use_omp ? std::max(1, nr_threads) : 1;
		std::vector<std::vector<RFLOAT>> thr_ps(nthr, std::vector<RFLOAT>(spec_sz, 0.0));
		std::vector<std::vector<RFLOAT>> thr_cnt(nthr, std::vector<RFLOAT>(spec_sz, 0.0));

		#pragma omp parallel num_threads(nthr) if(use_omp)
		{
			const int tid =
#ifdef _OPENMP
				use_omp ? omp_get_thread_num() : 0;
#else
				0;
#endif
			RFLOAT* l_ps = thr_ps[tid].data();
			RFLOAT* l_cnt = thr_cnt[tid].data();

			#pragma omp for schedule(dynamic, 2)
			for (long int kp = kp_min; kp <= kp_max; kp++)
			{
				const long int k = (kp < 0) ? (kp + fzdim) : kp;
				const long int kp2 = kp * kp;
				for (long int ip = ip_min; ip <= ip_max; ip++)
				{
					const long int rem = max_r2 - kp2 - ip * ip;
					if (rem < 0) continue;
					const long int i = (ip < 0) ? (ip + fydim) : ip;
					const Complex* faux_row = &DIRECT_A3D_ELEM(Faux, k, i, 0);
					Complex* data_row = &A3D_ELEM(data, kp, ip, 0);
					for (long int jp = 0; jp <= jp_max; jp++)
					{
						const long int r2 = kp2 + ip * ip + jp * jp;
						if (r2 > max_r2) break;
						RFLOAT w = 1.0;
						if (do_fourier_mask)
							w = FFTW_ELEM(*fourier_mask, ROUND(kp * inv_pad), ROUND(ip * inv_pad), ROUND(jp * inv_pad));
						const Complex val = w * faux_row[jp] * normfft;
						data_row[jp] = val;

						const int ires = ROUND(sqrt((RFLOAT)r2) * inv_pad);
						l_ps[ires] += norm(val) * (RFLOAT)0.5;
						l_cnt[ires] += w;

						if (r2 <= min_r2)
							data_row[jp] = 0;
					}
				}
			}
		}

		for (int t = 0; t < nthr; t++)
		{
			for (int s = 0; s < spec_sz; s++)
			{
				DIRECT_A1D_ELEM(power_spectrum, s) += thr_ps[t][s];
				DIRECT_A1D_ELEM(counter, s) += thr_cnt[t][s];
			}
		}
	}
	if (ext_transformer != NULL)
	{
		// Release large Fourier buffer while keeping FFTW plans cached in *ext_transformer
		Faux.clear();
		transformer.fFourier.clear();
	}
	TIMING_TOC(TIMING_FAUX);

	TIMING_TIC(TIMING_POW);
	FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(power_spectrum)
	{
		if (DIRECT_A1D_ELEM(counter, i) < 1.)
			DIRECT_A1D_ELEM(power_spectrum, i) = 0.;
		else
			DIRECT_A1D_ELEM(power_spectrum, i) /= DIRECT_A1D_ELEM(counter, i);
	}
	TIMING_TOC(TIMING_POW);

	TIMING_TOC(TIMING_TOP);
#ifdef PROJ_TIMING
	proj_timer.printTimes(false);
#endif
}

void Projector::griddingCorrect(MultidimArray<RFLOAT> &vol_in)
{
	// Correct real-space map by dividing it by the Fourier transform of the interpolator(s)
	vol_in.setXmippOrigin();
	const bool is_nn = (interpolator == NEAREST_NEIGHBOUR && r_min_nn == 0);
	const bool is_tri = (interpolator == TRILINEAR || (interpolator == NEAREST_NEIGHBOUR && r_min_nn > 0));
	if (!is_nn && !is_tri)
		REPORT_ERROR("BUG Projector::griddingCorrect: unrecognised interpolator scheme.");

	const RFLOAT inv_norm = (RFLOAT)1.0 / (RFLOAT)(ori_size * padding_factor);
	const long int z0 = STARTINGZ(vol_in), z1 = FINISHINGZ(vol_in);
	const long int y0 = STARTINGY(vol_in), y1 = FINISHINGY(vol_in);
	const long int x0 = STARTINGX(vol_in), x1 = FINISHINGX(vol_in);
	const bool use_omp = (ZSIZE(vol_in) > 1 && NZYXSIZE(vol_in) > 65536)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	#pragma omp parallel for schedule(static) if(use_omp)
	for (long int k = z0; k <= z1; k++)
	{
		const RFLOAT k2 = (RFLOAT)(k * k);
		for (long int i = y0; i <= y1; i++)
		{
			const RFLOAT ki2 = k2 + (RFLOAT)(i * i);
			RFLOAT* row = &A3D_ELEM(vol_in, k, i, 0);
			for (long int j = x0; j <= x1; j++)
			{
				const RFLOAT r2 = ki2 + (RFLOAT)(j * j);
				if (r2 > 0.)
				{
					const RFLOAT pi_rval = PI * sqrt(r2) * inv_norm;
					const RFLOAT sinc = sin(pi_rval) / pi_rval;
					if (is_nn)
						row[j] /= sinc;
					else
						row[j] /= (sinc * sinc);
				}
			}
		}
	}
}

void Projector::project(MultidimArray<Complex > &f2d, Matrix2D<RFLOAT> &A)
{
	// f2d should already be in the right size (ori_size,orihalfdim)
	// AND the points outside r_max should already be zero...
	// f2d.initZeros();

	// Analytic 3x3 inverse scaled by padding_factor (zero heap allocation)
	RFLOAT a00, a01, a10, a11, a20, a21;
	computeScaledAinv3x2(A, (RFLOAT)padding_factor, a00, a01, a10, a11, a20, a21);

	// The f2d image may be smaller than r_max, in that case also make sure not to fill the corners!
	const int ydim = (int)YSIZE(f2d);
	const int r_max_out = (int)XSIZE(f2d) - 1;
	const int r_max_out_2 = r_max_out * r_max_out;

	const int r_max_ref = r_max * padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	const int r_min_NN_ref_2 = r_min_nn * r_min_nn * padding_factor * padding_factor;

	const int start_x = STARTINGX(data);
	const int start_y = STARTINGY(data);
	const int start_z = STARTINGZ(data);
	const int dx_dim = (int)data.xdim;
	const int dy_dim = (int)data.ydim;
	const int dz_dim = (int)data.zdim;
	const int dx_lim = dx_dim - 1;
	const int dy_lim = dy_dim - 1;
	const int dz_lim = dz_dim - 1;
	const long int data_xdim = data.xdim;
	const long int data_yxdim = data.yxdim;
	const Complex * __restrict__ data_p = MULTIDIM_ARRAY(data);

//#define DEBUG
#ifdef DEBUG
	std::cerr << " XSIZE(f2d)= "<< XSIZE(f2d) << std::endl;
	std::cerr << " YSIZE(f2d)= "<< YSIZE(f2d) << std::endl;
	std::cerr << " XSIZE(data)= "<< XSIZE(data) << std::endl;
	std::cerr << " YSIZE(data)= "<< YSIZE(data) << std::endl;
	std::cerr << " STARTINGX(data)= "<< STARTINGX(data) << std::endl;
	std::cerr << " STARTINGY(data)= "<< STARTINGY(data) << std::endl;
	std::cerr << " STARTINGZ(data)= "<< STARTINGZ(data) << std::endl;
	std::cerr << " max_r= "<< r_max << std::endl;
#endif

	for (int i = 0; i < ydim; i++)
	{
		const int y = (i <= r_max_out) ? i : (i - ydim);
		const int y2 = y * y;
		if (y2 > r_max_out_2) continue;

		const int x_max = FLOOR(sqrt((RFLOAT)(r_max_out_2 - y2)));
		const RFLOAT xp_y = a01 * y;
		const RFLOAT yp_y = a11 * y;
		const RFLOAT zp_y = a21 * y;
		Complex * __restrict__ out_row = &DIRECT_A2D_ELEM(f2d, i, 0);

		for (int x = 0; x <= x_max; x++)
		{
			// sqrt(x*x + y*y) guaranteed to be <= r_max_out

			// Get logical coordinates in the 3D map
			RFLOAT xp = a00 * x + xp_y;
			RFLOAT yp = a10 * x + yp_y;
			RFLOAT zp = a20 * x + zp_y;

			const RFLOAT r_ref_2 = xp * xp + yp * yp + zp * zp;

			if (r_ref_2 > r_max_ref_2) continue;

			if (interpolator == TRILINEAR || r_ref_2 < r_min_NN_ref_2)
			{
				// Only asymmetric half is stored
				const bool is_neg_x = (xp < 0);

				if (is_neg_x)
				{
					// Get complex conjugated hermitian symmetry pair
					xp = -xp;
					yp = -yp;
					zp = -zp;
				}

				// Trilinear interpolation (with physical coords; STARTINGX=0)
				const int x0 = FLOOR(xp);
				const RFLOAT fx = xp - x0;

				int y0 = FLOOR(yp);
				const RFLOAT fy = yp - y0;
				y0 -= start_y;

				int z0 = FLOOR(zp);
				const RFLOAT fz = zp - z0;
				z0 -= start_z;

				// Avoid reading outside the box
				if (x0 < 0 || x0 >= dx_lim
				 || y0 < 0 || y0 >= dy_lim
				 || z0 < 0 || z0 >= dz_lim)
				{
					continue;
				}

				const long int base = (long int)z0 * data_yxdim + (long int)y0 * data_xdim + x0;
				const Complex *p00 = data_p + base;
				const Complex *p01 = p00 + data_xdim;
				const Complex *p10 = p00 + data_yxdim;
				const Complex *p11 = p10 + data_xdim;

				// Set the interpolated value in the 2D output array
				const Complex dx00 = LIN_INTERP(fx, p00[0], p00[1]);
				const Complex dx01 = LIN_INTERP(fx, p10[0], p10[1]);
				const Complex dx10 = LIN_INTERP(fx, p01[0], p01[1]);
				const Complex dx11 = LIN_INTERP(fx, p11[0], p11[1]);
				const Complex dxy0 = LIN_INTERP(fy, dx00, dx10);
				const Complex dxy1 = LIN_INTERP(fy, dx01, dx11);

				const Complex val = LIN_INTERP(fz, dxy0, dxy1);

				// Take complex conjugated for half with negative x
				out_row[x] = is_neg_x ? conj(val) : val;

			} // endif TRILINEAR
			else if (interpolator == NEAREST_NEIGHBOUR) // rarely used
			{
				int x0 = ROUND(xp);
				int y0 = ROUND(yp);
				int z0 = ROUND(zp);

				const bool is_neg_x = (x0 < 0);

				if (is_neg_x)
				{
					// Get complex conjugated hermitian symmetry pair
					x0 = -x0;
					y0 = -y0;
					z0 = -z0;
				}

				const int xr = x0 - start_x;
				const int yr = y0 - start_y;
				const int zr = z0 - start_z;

				if (xr < 0 || xr >= dx_dim
				 || yr < 0 || yr >= dy_dim
				 || zr < 0 || zr >= dz_dim)
				{
					continue;
				}

				const Complex val = data_p[(long int)zr * data_yxdim + (long int)yr * data_xdim + xr];
				out_row[x] = is_neg_x ? conj(val) : val;

			} // endif NEAREST_NEIGHBOUR
			else
			{
				REPORT_ERROR("Unrecognized interpolator in Projector::project");
			}

		} // endif x-loop
	} // endif y-loop

#ifdef DEBUG
    std::cerr << "done with project..." << std::endl;
#endif
}

void Projector::projectAndPhaseShiftAdd(MultidimArray<Complex > &fsum, const Matrix2D<RFLOAT> &A,
                                        RFLOAT oridim, RFLOAT xshift, RFLOAT yshift)
{
	RFLOAT a00, a01, a10, a11, a20, a21;
	computeScaledAinv3x2(A, (RFLOAT)padding_factor, a00, a01, a10, a11, a20, a21);

	const int xdim = (int)XSIZE(fsum);
	const int ydim = (int)YSIZE(fsum);
	const int r_max_out = xdim - 1;
	const int r_max_out_2 = r_max_out * r_max_out;
	const int r_max_ref = r_max * padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	const int start_y = STARTINGY(data);
	const int start_z = STARTINGZ(data);
	const int dx_lim = (int)data.xdim - 1;
	const int dy_lim = (int)data.ydim - 1;
	const int dz_lim = (int)data.zdim - 1;

	const RFLOAT xs = xshift / -oridim;
	const RFLOAT ys = yshift / -oridim;
	const bool do_shift = !(ABS(xs) < XMIPP_EQUAL_ACCURACY && ABS(ys) < XMIPP_EQUAL_ACCURACY);

	std::vector<RFLOAT> cx, sx;
	RFLOAT twopi_y = 0.;
	if (do_shift)
	{
		const RFLOAT twopi_x = 2.0 * PI * xs;
		twopi_y = 2.0 * PI * ys;
		cx.resize(xdim);
		sx.resize(xdim);
		for (int j = 0; j < xdim; j++)
		{
#ifdef RELION_SINGLE_PRECISION
			SINCOSF(twopi_x * j, &sx[j], &cx[j]);
#else
			SINCOS(twopi_x * j, &sx[j], &cx[j]);
#endif
		}
	}

	for (int i = 0; i < ydim; i++)
	{
		const int y = (i <= r_max_out) ? i : (i - ydim);
		const int y2 = y * y;
		if (y2 > r_max_out_2) continue;
		const int x_max = FLOOR(sqrt((RFLOAT)(r_max_out_2 - y2)));

		RFLOAT cy = 1., sy = 0.;
		if (do_shift)
		{
#ifdef RELION_SINGLE_PRECISION
			SINCOSF(twopi_y * (RFLOAT)y, &sy, &cy);
#else
			SINCOS(twopi_y * (RFLOAT)y, &sy, &cy);
#endif
		}

		Complex *out_row = &DIRECT_A2D_ELEM(fsum, i, 0);
		const RFLOAT xp_y = a01 * y;
		const RFLOAT yp_y = a11 * y;
		const RFLOAT zp_y = a21 * y;

		for (int x = 0; x <= x_max; x++)
		{
			RFLOAT xp = a00 * x + xp_y;
			RFLOAT yp = a10 * x + yp_y;
			RFLOAT zp = a20 * x + zp_y;

			const RFLOAT r_ref_2 = xp * xp + yp * yp + zp * zp;
			if (r_ref_2 > r_max_ref_2) continue;

			const bool is_neg_x = (xp < 0);
			if (is_neg_x)
			{
				xp = -xp;
				yp = -yp;
				zp = -zp;
			}

			const int x0 = FLOOR(xp);
			const RFLOAT fx = xp - x0;
			int y0 = FLOOR(yp);
			const RFLOAT fy = yp - y0;
			y0 -= start_y;
			int z0 = FLOOR(zp);
			const RFLOAT fz = zp - z0;
			z0 -= start_z;

			if (x0 < 0 || x0 >= dx_lim || y0 < 0 || y0 >= dy_lim || z0 < 0 || z0 >= dz_lim)
				continue;

			const int x1 = x0 + 1;
			const int y1 = y0 + 1;
			const int z1 = z0 + 1;

			const Complex d000 = DIRECT_A3D_ELEM(data, z0, y0, x0);
			const Complex d001 = DIRECT_A3D_ELEM(data, z0, y0, x1);
			const Complex d010 = DIRECT_A3D_ELEM(data, z0, y1, x0);
			const Complex d011 = DIRECT_A3D_ELEM(data, z0, y1, x1);
			const Complex d100 = DIRECT_A3D_ELEM(data, z1, y0, x0);
			const Complex d101 = DIRECT_A3D_ELEM(data, z1, y0, x1);
			const Complex d110 = DIRECT_A3D_ELEM(data, z1, y1, x0);
			const Complex d111 = DIRECT_A3D_ELEM(data, z1, y1, x1);

			const Complex dx00 = LIN_INTERP(fx, d000, d001);
			const Complex dx01 = LIN_INTERP(fx, d100, d101);
			const Complex dx10 = LIN_INTERP(fx, d010, d011);
			const Complex dx11 = LIN_INTERP(fx, d110, d111);
			const Complex dxy0 = LIN_INTERP(fy, dx00, dx10);
			const Complex dxy1 = LIN_INTERP(fy, dx01, dx11);

			Complex val = LIN_INTERP(fz, dxy0, dxy1);
			if (is_neg_x)
				val = conj(val);

			if (do_shift)
			{
				const RFLOAT a = cx[x] * cy - sx[x] * sy;
				const RFLOAT b = sx[x] * cy + cx[x] * sy;
				out_row[x].real += a * val.real - b * val.imag;
				out_row[x].imag += a * val.imag + b * val.real;
			}
			else
			{
				out_row[x].real += val.real;
				out_row[x].imag += val.imag;
			}
		}
	}
}

void Projector::phaseShiftAdd2D(const MultidimArray<Complex > &in, MultidimArray<Complex > &fsum,
                                RFLOAT oridim, RFLOAT xshift, RFLOAT yshift)
{
	const long int xdim = XSIZE(in);
	const long int ydim = YSIZE(in);
	const RFLOAT xs = xshift / -oridim;
	const RFLOAT ys = yshift / -oridim;
	if (ABS(xs) < XMIPP_EQUAL_ACCURACY && ABS(ys) < XMIPP_EQUAL_ACCURACY)
	{
		const long int nsz = NZYXSIZE(in);
		const Complex *in_p = MULTIDIM_ARRAY(in);
		Complex *out_p = MULTIDIM_ARRAY(fsum);
		for (long int n = 0; n < nsz; n++)
		{
			out_p[n].real += in_p[n].real;
			out_p[n].imag += in_p[n].imag;
		}
		return;
	}
	const RFLOAT twopi_x = 2.0 * PI * xs;
	const RFLOAT twopi_y = 2.0 * PI * ys;
	std::vector<RFLOAT> cx(xdim), sx(xdim);
	for (long int j = 0; j < xdim; j++)
	{
#ifdef RELION_SINGLE_PRECISION
		SINCOSF(twopi_x * j, &sx[j], &cx[j]);
#else
		SINCOS(twopi_x * j, &sx[j], &cx[j]);
#endif
	}
	for (long int i = 0; i < ydim; i++)
	{
		const RFLOAT y = (i < xdim) ? (RFLOAT)i : (RFLOAT)(i - ydim);
		RFLOAT sy, cy;
#ifdef RELION_SINGLE_PRECISION
		SINCOSF(twopi_y * y, &sy, &cy);
#else
		SINCOS(twopi_y * y, &sy, &cy);
#endif
		const Complex *in_row = &DIRECT_A2D_ELEM(in, i, 0);
		Complex *out_row = &DIRECT_A2D_ELEM(fsum, i, 0);
		for (long int j = 0; j < xdim; j++)
		{
			const RFLOAT a = cx[j] * cy - sx[j] * sy;
			const RFLOAT b = sx[j] * cy + cx[j] * sy;
			const RFLOAT c = in_row[j].real;
			const RFLOAT d = in_row[j].imag;
			out_row[j].real += a * c - b * d;
			out_row[j].imag += a * d + b * c;
		}
	}
}

void Projector::projectGradient(Volume<t2Vector<Complex>>& img_out, Matrix2D<RFLOAT>& At)
{
	const int s = img_out.dimy;
	const int sh = img_out.dimx;
	const long long sh2 = (long long)sh * (long long)sh;

	// Analytic 3x3 inverse scaled by padding_factor (zero heap allocation)
	RFLOAT a00, a01, a10, a11, a20, a21;
	computeScaledAinv3x2(At, (RFLOAT)padding_factor, a00, a01, a10, a11, a20, a21);
	const double da00 = (double)a00, da01 = (double)a01;
	const double da10 = (double)a10, da11 = (double)a11;
	const double da20 = (double)a20, da21 = (double)a21;

	const int start_y = STARTINGY(data);
	const int start_z = STARTINGZ(data);
	const int dx_lim = (int)data.xdim - 1;
	const int dy_lim = (int)data.ydim - 1;
	const int dz_lim = (int)data.zdim - 1;
	const long int data_xdim = data.xdim;
	const long int data_yxdim = data.yxdim;
	const Complex * __restrict__ data_p = MULTIDIM_ARRAY(data);

	for (int yy = 0; yy < s; yy++)
	{
		const int yi = (yy < sh) ? yy : (yy - s);
		const long long rem = sh2 - (long long)yi * (long long)yi;
		if (rem < 0) continue;

		// Exact tight x_max matching (x*x + y*y <= sh*sh && xx < sh)
		int x_max = (int)std::floor(std::sqrt((double)rem));
		while ((long long)(x_max + 1) * (long long)(x_max + 1) <= rem) x_max++;
		while (x_max >= 0 && (long long)x_max * (long long)x_max > rem) x_max--;
		if (x_max >= sh) x_max = sh - 1;

		const double y = (double)yi;
		const double xp_y = da01 * y;
		const double yp_y = da11 * y;
		const double zp_y = da21 * y;

		for (int xx = 0; xx <= x_max; xx++)
		{
			const double x = (double)xx;

			// Get logical coordinates in the 3D map
			double xp = da00 * x + xp_y;
			double yp = da10 * x + yp_y;
			double zp = da20 * x + zp_y;

			// Only asymmetric half is stored
			const bool is_neg_x = (xp < 0);
			if (is_neg_x)
			{
				// Get complex conjugated hermitian symmetry pair
				xp = -xp;
				yp = -yp;
				zp = -zp;
			}

			// Trilinear interpolation (with physical coords; STARTINGX=0)
			const int x0 = FLOOR(xp);
			const double fx = xp - x0;

			int y0 = FLOOR(yp);
			const double fy = yp - y0;
			y0 -= start_y;

			int z0 = FLOOR(zp);
			const double fz = zp - z0;
			z0 -= start_z;

			if (x0 < 0 || x0 >= dx_lim
			 || y0 < 0 || y0 >= dy_lim
			 || z0 < 0 || z0 >= dz_lim)
			{
				img_out(xx, yy, 0) = t2Vector<Complex>(Complex(0.0, 0.0), Complex(0.0, 0.0));
				continue;
			}

			const long int base = (long int)z0 * data_yxdim + (long int)y0 * data_xdim + x0;
			const Complex *p00 = data_p + base;
			const Complex *p01 = p00 + data_xdim;
			const Complex *p10 = p00 + data_yxdim;
			const Complex *p11 = p10 + data_xdim;

			const Complex v000 = p00[0];
			const Complex v001 = p00[1];
			const Complex v010 = p01[0];
			const Complex v011 = p01[1];
			const Complex v100 = p10[0];
			const Complex v101 = p10[1];
			const Complex v110 = p11[0];
			const Complex v111 = p11[1];

			const Complex v00 = LIN_INTERP(fx, v000, v001);
			const Complex v10 = LIN_INTERP(fx, v100, v101);
			const Complex v01 = LIN_INTERP(fx, v010, v011);
			const Complex v11 = LIN_INTERP(fx, v110, v111);

			const Complex v0 = LIN_INTERP(fy, v00, v01);
			const Complex v1 = LIN_INTERP(fy, v10, v11);

			const Complex v00_dx = v001 - v000;
			const Complex v10_dx = v101 - v100;
			const Complex v01_dx = v011 - v010;
			const Complex v11_dx = v111 - v110;
			const Complex v0_dx = LIN_INTERP(fy, v00_dx, v01_dx);
			const Complex v1_dx = LIN_INTERP(fy, v10_dx, v11_dx);
			Complex g_dx = LIN_INTERP(fz, v0_dx, v1_dx);

			const Complex v0_dy = v01 - v00;
			const Complex v1_dy = v11 - v10;
			Complex g_dy = LIN_INTERP(fz, v0_dy, v1_dy);

			Complex g_dz = v1 - v0;

			// Take complex conjugated for half with negative x
			if (is_neg_x)
			{
				g_dx = -(g_dx).conj();
				g_dy = -(g_dy).conj();
				g_dz = -(g_dz).conj();
			}

			img_out(xx, yy, 0).x = a00 * g_dx + a10 * g_dy + a20 * g_dz;
			img_out(xx, yy, 0).y = a01 * g_dx + a11 * g_dy + a21 * g_dz;
		} // endif x-loop
	} // endif y-loop
}

// Never actually used:
void Projector::project2Dto1D(MultidimArray<Complex > &f1d, Matrix2D<RFLOAT> &A)
{
	// f1d should already be in the right size (ori_size,orihalfdim)
	// AND the points outside r_max should already be zero...
	// f1d.initZeros();

	Matrix2D<RFLOAT> Ainv = A.inv();
	Ainv *= (RFLOAT)padding_factor;  // take scaling into account directly

	// The f2d image may be smaller than r_max, in that case also make sure not to fill the corners!
	const int r_max_out = XSIZE(f1d) - 1;

	const int r_max_ref = r_max * padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	const int r_min_NN_ref_2 = r_min_nn * r_min_nn * padding_factor * padding_factor;


	for (int x = 0; x <= r_max_out; x++)
	{
		// Get logical coordinates in the 2D map
		RFLOAT xp = Ainv(0,0) * x;
		RFLOAT yp = Ainv(1,0) * x;

		const RFLOAT r_ref_2 = xp*xp + yp*yp;

		if (r_ref_2 > r_max_ref_2) continue;

		if (interpolator == TRILINEAR || r_ref_2 < r_min_NN_ref_2)
		{
			// Only asymmetric half is stored
			const bool is_neg_x = xp < 0;

			if (is_neg_x)
			{
				// Get complex conjugated hermitian symmetry pair
				xp = -xp;
				yp = -yp;
			}

			// Trilinear interpolation (with physical coords)
			// Subtract STARTINGY to accelerate access to data (STARTINGX=0)
			// In that way use DIRECT_A3D_ELEM, rather than A3D_ELEM
			const int x0 = FLOOR(xp);
			const RFLOAT fx = xp - x0;
			const int x1 = x0 + 1;

			int y0 = FLOOR(yp);
			const RFLOAT fy = yp - y0;
			y0 -=  STARTINGY(data);
			const int y1 = y0 + 1;

			// Matrix access can be accelerated through pre-calculation of z0*xydim etc.
			const Complex d00 = DIRECT_A2D_ELEM(data, y0, x0);
			const Complex d01 = DIRECT_A2D_ELEM(data, y0, x1);
			const Complex d10 = DIRECT_A2D_ELEM(data, y1, x0);
			const Complex d11 = DIRECT_A2D_ELEM(data, y1, x1);

			// Set the interpolated value in the 2D output array
			const Complex dx0 = LIN_INTERP(fx, d00, d01);
			const Complex dx1 = LIN_INTERP(fx, d10, d11);

			DIRECT_A1D_ELEM(f1d, x) = LIN_INTERP(fy, dx0, dx1);

			// Take complex conjugated for half with negative x
			if (is_neg_x)
			{
				DIRECT_A1D_ELEM(f1d, x) = conj(DIRECT_A1D_ELEM(f1d, x));
			}

		} // endif TRILINEAR
		else if (interpolator == NEAREST_NEIGHBOUR )
		{
			const int x0 = ROUND(xp);
			const int y0 = ROUND(yp);

			if (x0 < 0)
			{
				DIRECT_A1D_ELEM(f1d, x) = conj(A2D_ELEM(data, -y0, -x0));
			}
			else
			{
				DIRECT_A1D_ELEM(f1d, x) = A2D_ELEM(data, y0, x0);
			}

		} // endif NEAREST_NEIGHBOUR
		else
		{
			REPORT_ERROR("Unrecognized interpolator in Projector::project2Dto1D");
		}
	} // endif x-loop
}

void Projector::rotate2D(MultidimArray<Complex > &f2d, Matrix2D<RFLOAT> &A)
{
	// f2d should already be in the right size (ori_size,orihalfdim)
	// AND the points outside max_r should already be zero...
	// f2d.initZeros();

	// Use the inverse matrix
	Matrix2D<RFLOAT> Ainv = A.inv();
	Ainv *= (RFLOAT)padding_factor;  // take scaling into account directly

	// The f2d image may be smaller than r_max, in that case also make sure not to fill the corners!
	const int r_max_out = XSIZE(f2d) - 1;
	const int r_max_out_2 = r_max_out * r_max_out;

	const int r_max_ref = r_max * padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	const int r_min_NN_ref_2 = r_min_nn * r_min_nn * padding_factor * padding_factor;

#ifdef DEBUG
	std::cerr << " XSIZE(f2d)= "<< XSIZE(f2d) << std::endl;
	std::cerr << " YSIZE(f2d)= "<< YSIZE(f2d) << std::endl;
	std::cerr << " XSIZE(data)= "<< XSIZE(data) << std::endl;
	std::cerr << " YSIZE(data)= "<< YSIZE(data) << std::endl;
	std::cerr << " STARTINGX(data)= "<< STARTINGX(data) << std::endl;
	std::cerr << " STARTINGY(data)= "<< STARTINGY(data) << std::endl;
	std::cerr << " STARTINGZ(data)= "<< STARTINGZ(data) << std::endl;
	std::cerr << " max_r= "<< r_max << std::endl;
	std::cerr << " Ainv= " << Ainv << std::endl;
#endif

	for (int i=0; i < YSIZE(f2d); i++)
	{
		const int y = (i <= r_max_out)? i : i - YSIZE(f2d);
		const int y2 = y * y;

		const int x_max = FLOOR(sqrt(r_max_out_2 - y2));

		for (int x = 0; x <= x_max; x++)
		{
			// sqrt(x*x + y*y) guaranteed to be < r_max_out

			RFLOAT xp = Ainv(0,0) * x + Ainv(0,1) * y;
			RFLOAT yp = Ainv(1,0) * x + Ainv(1,1) * y;

			const int r_ref_2 = xp*xp + yp*yp;

			if (r_ref_2 > r_max_ref_2) continue;

			if (interpolator == TRILINEAR || r_ref_2 < r_min_NN_ref_2)
			{
				const bool is_neg_x = xp < 0;

				// Only asymmetric half is stored
				if (is_neg_x)
				{
					// Get complex conjugated hermitian symmetry pair
					xp = -xp;
					yp = -yp;
				}

				// Trilinear interpolation (with physical coords)
				// Subtract STARTINGY to accelerate access to data (STARTINGX=0)
				// In that way use DIRECT_A3D_ELEM, rather than A3D_ELEM
    			const int x0 = FLOOR(xp);
				const RFLOAT fx = xp - x0;
				const int x1 = x0 + 1;

				int y0 = FLOOR(yp);
				const RFLOAT fy = yp - y0;
				y0 -=  STARTINGY(data);
				const int y1 = y0 + 1;

				// Matrix access can be accelerated through pre-calculation of z0*xydim etc.
				const Complex d00 = DIRECT_A2D_ELEM(data, y0, x0);
				const Complex d01 = DIRECT_A2D_ELEM(data, y0, x1);
				const Complex d10 = DIRECT_A2D_ELEM(data, y1, x0);
				const Complex d11 = DIRECT_A2D_ELEM(data, y1, x1);

				// Set the interpolated value in the 2D output array
				const Complex dx0 = LIN_INTERP(fx, d00, d01);
				const Complex dx1 = LIN_INTERP(fx, d10, d11);

				DIRECT_A2D_ELEM(f2d, i, x) = LIN_INTERP(fy, dx0, dx1);

				// Take complex conjugated for half with negative x
				if (is_neg_x)
				{
					DIRECT_A2D_ELEM(f2d, i, x) = conj(DIRECT_A2D_ELEM(f2d, i, x));
				}
			} // endif TRILINEAR
			else if (interpolator == NEAREST_NEIGHBOUR ) // never used
			{
				const int x0 = ROUND(xp);
				const int y0 = ROUND(yp);

				if (x0 < 0)
				{
					DIRECT_A2D_ELEM(f2d, i, x) = conj(A2D_ELEM(data, -y0, -x0));
				}
				else
				{
					DIRECT_A2D_ELEM(f2d, i, x) = A2D_ELEM(data, y0, x0);
				}
			} // endif NEAREST_NEIGHBOUR
			else
			{
				REPORT_ERROR("Unrecognized interpolator in Projector::project");
			}
		} // endif x-loop
	} // endif y-loop
}


void Projector::rotate3D(MultidimArray<Complex > &f3d, Matrix2D<RFLOAT> &A)
{
	// f3d should already be in the right size (ori_size,orihalfdim)
	// AND the points outside max_r should already be zero
	// f3d.initZeros();

	// Analytic 3x3 inverse scaled by padding_factor (zero heap allocation)
	RFLOAT ainv[9];
	cpu_sa::computeScaledAinv3x3(A, (RFLOAT)padding_factor, ainv);
	const RFLOAT a00 = ainv[0], a01 = ainv[1], a02 = ainv[2];
	const RFLOAT a10 = ainv[3], a11 = ainv[4], a12 = ainv[5];
	const RFLOAT a20 = ainv[6], a21 = ainv[7], a22 = ainv[8];

	const int r_max_out = XSIZE(f3d) - 1;
	const int r_max_out_2 = r_max_out * r_max_out;

	const int r_max_ref = r_max * padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	const int r_min_NN_ref_2 = r_min_nn * r_min_nn * padding_factor * padding_factor;

	const int start_y = STARTINGY(data);
	const int start_z = STARTINGZ(data);
	const long int data_xdim = data.xdim;
	const long int data_yxdim = data.yxdim;
	const Complex * __restrict__ data_p = MULTIDIM_ARRAY(data);

#ifdef DEBUG
	std::cerr << " XSIZE(f3d)= "<< XSIZE(f3d) << std::endl;
	std::cerr << " YSIZE(f3d)= "<< YSIZE(f3d) << std::endl;
	std::cerr << " XSIZE(data)= "<< XSIZE(data) << std::endl;
	std::cerr << " YSIZE(data)= "<< YSIZE(data) << std::endl;
	std::cerr << " STARTINGX(data)= "<< STARTINGX(data) << std::endl;
	std::cerr << " STARTINGY(data)= "<< STARTINGY(data) << std::endl;
	std::cerr << " STARTINGZ(data)= "<< STARTINGZ(data) << std::endl;
	std::cerr << " max_r= "<< r_max << std::endl;
#endif

	for (int k = 0; k < ZSIZE(f3d); k++)
	{
		const int z = (k <= r_max_out)? k : k - ZSIZE(f3d);
		const int z2 = z * z;
		const RFLOAT xp_z = a02 * z;
		const RFLOAT yp_z = a12 * z;
		const RFLOAT zp_z = a22 * z;

		for (int i = 0; i < YSIZE(f3d); i++)
		{
			const int y = (i <= r_max_out)? i : i - YSIZE(f3d);
			const int y2 = y * y;

			const RFLOAT yz2 = y2 + z2;

			// avoid negative square root
			if (yz2 > r_max_out_2) continue;

			const int x_max = FLOOR(sqrt(r_max_out_2 - yz2));
			const RFLOAT xp_yz = a01 * y + xp_z;
			const RFLOAT yp_yz = a11 * y + yp_z;
			const RFLOAT zp_yz = a21 * y + zp_z;
			Complex * __restrict__ out_row = &DIRECT_A3D_ELEM(f3d, k, i, 0);

			for (int x = 0; x <= x_max; x++)
			{
				// Get logical coordinates in the 3D map
				RFLOAT xp = a00 * x + xp_yz;
				RFLOAT yp = a10 * x + yp_yz;
				RFLOAT zp = a20 * x + zp_yz;

				const int r_ref_2 = xp*xp + yp*yp + zp*zp;

				if (r_ref_2 > r_max_ref_2) continue;

				if (interpolator == TRILINEAR || r_ref_2 < r_min_NN_ref_2)
				{
					// Only asymmetric half is stored
					const bool is_neg_x = (xp < 0);

					if (is_neg_x)
					{
						// Get complex conjugated hermitian symmetry pair
						xp = -xp;
						yp = -yp;
						zp = -zp;
					}

					// Trilinear interpolation (with physical coords; STARTINGX=0)
					const int x0 = FLOOR(xp);
					const RFLOAT fx = xp - x0;

					int y0 = FLOOR(yp);
					const RFLOAT fy = yp - y0;
					y0 -= start_y;

					int z0 = FLOOR(zp);
					const RFLOAT fz = zp - z0;
					z0 -= start_z;

					const long int base = (long int)z0 * data_yxdim + (long int)y0 * data_xdim + x0;
					const Complex *p00 = data_p + base;
					const Complex *p01 = p00 + data_xdim;
					const Complex *p10 = p00 + data_yxdim;
					const Complex *p11 = p10 + data_xdim;

					const Complex dx00 = LIN_INTERP(fx, p00[0], p00[1]);
					const Complex dx01 = LIN_INTERP(fx, p10[0], p10[1]);
					const Complex dx10 = LIN_INTERP(fx, p01[0], p01[1]);
					const Complex dx11 = LIN_INTERP(fx, p11[0], p11[1]);
					const Complex dxy0 = LIN_INTERP(fy, dx00, dx10);
					const Complex dxy1 = LIN_INTERP(fy, dx01, dx11);

					const Complex val = LIN_INTERP(fz, dxy0, dxy1);
					out_row[x] = is_neg_x ? conj(val) : val;

				} // endif TRILINEAR
				else if (interpolator == NEAREST_NEIGHBOUR )
				{
					const int x0 = ROUND(xp);
					const int y0 = ROUND(yp);
					const int z0 = ROUND(zp);

					if (x0 < 0)
					{
						DIRECT_A3D_ELEM(f3d, k, i, x) = conj(A3D_ELEM(data, -z0, -y0, -x0));
					}
					else
					{
						DIRECT_A3D_ELEM(f3d, k, i, x) = A3D_ELEM(data, z0, y0, x0);
					}

				} // endif NEAREST_NEIGHBOUR
				else
				{
					REPORT_ERROR("Unrecognized interpolator in Projector::project");
				}
			} // endif x-loop
		} // endif y-loop
	} // endif z-loop
}
