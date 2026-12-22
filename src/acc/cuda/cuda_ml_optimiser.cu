#undef ALTCPU
#include <sys/time.h>
#include <stdio.h>
#include <time.h>
#include <math.h>
#include <ctime>
#include <vector>
#include <memory>
#include <atomic>
#include <iostream>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include "src/ml_optimiser.h"
#include <cuda_runtime.h>
#include <curand.h>
#include <curand_kernel.h>

#include "src/acc/acc_ptr.h"
#include "src/acc/acc_projector.h"
#include "src/acc/acc_backprojector.h"
#include "src/acc/acc_projector_plan.h"
#include "src/acc/cuda/cuda_benchmark_utils.h"
#include "src/acc/cuda/cuda_kernels/helper.cuh"
#include "src/acc/cuda/cuda_kernels/diff2.cuh"
#ifdef RELION_PPS_EXP
#include "src/acc/cuda/cuda_kernels/diff2_pps_exp.cuh"
#endif
#include "src/acc/cuda/cuda_kernels/wavg.cuh"
#include "src/acc/cuda/cuda_kernels/skip_align.cuh"
#include <algorithm>
#include "src/acc/cuda/cuda_mem_utils.h"
#include "src/acc/cuda/cuda_fft.h"
#include "src/acc/data_types.h"
#include "src/complex.h"
#include "src/helix.h"
#include "src/error.h"
#include <fstream>
#include "src/parallel.h"
#include <signal.h>
#include <map>

#ifdef CUDA_FORCESTL
#include "src/acc/cuda/cuda_utils_stl.cuh"
#else
#include "src/acc/cuda/cuda_utils_cub.cuh"
#endif

#include "src/acc/utilities.h"
#include "src/acc/utilities_impl.h"

#include "src/acc/acc_ml_optimiser.h"
#include "src/acc/cuda/cuda_ml_optimiser.h"
#include "src/acc/acc_helper_functions.h"
#include "src/acc/acc_ml_optimiser_impl.h"
#include "src/acc/cuda/a2_batch_driver.cuh"
#include "src/acc/cuda/a2_2d_batch_driver.cuh"
#include "src/acc/cuda/vdam_gpu_mstep.h"

// -------------------------------  Some explicit template instantiations
template __global__ void CudaKernels::cuda_kernel_translate2D<XFLOAT>(XFLOAT *,
    XFLOAT*, int, int, int, int, int);

template __global__ void CudaKernels::cuda_kernel_translate3D<XFLOAT>(XFLOAT *,
    XFLOAT *, int, int, int, int, int, int, int);

template __global__ void cuda_kernel_multi<XFLOAT>( XFLOAT *,
	XFLOAT *, XFLOAT, int);

template __global__ void CudaKernels::cuda_kernel_multi<XFLOAT>( XFLOAT *,
	XFLOAT, int);

template __global__ void cuda_kernel_multi<XFLOAT>( XFLOAT *, XFLOAT *,
	XFLOAT *, XFLOAT, int);

// ----------------------------------------------------------------------

// High-level CUDA objects

size_t MlDeviceBundle::checkFixedSizedObjects(int shares)
{
	int devCount;
	size_t BoxLimit;
	HANDLE_ERROR(cudaGetDeviceCount(&devCount));
	if(device_id >= devCount)
		CRITICAL(ERR_GPUID);

	HANDLE_ERROR(cudaSetDevice(device_id));

	size_t free(0), total(0);
	DEBUG_HANDLE_ERROR(cudaMemGetInfo( &free, &total ));
	float margin(1.05);
	BoxLimit = pow(free/(margin*2.5*sizeof(XFLOAT)*((float)shares)),(1/3.0)) / ((float) baseMLO->mymodel.padding_factor);
	//size_t BytesNeeded = ((float)shares)*margin*2.5*sizeof(XFLOAT)*pow((baseMLO->mymodel.ori_size*baseMLO->mymodel.padding_factor),3);

	return(BoxLimit);
}

static unsigned computeDesiredProjectorCount(
		MlOptimiser *baseMLO,
		const std::vector<AccProjector> &projectors,
		const std::vector<AccBackprojector> *backprojectors,
		bool use_direct_size,
		int direct_current_size)
{
	const unsigned total_ppref = (unsigned)baseMLO->mymodel.PPref.size();
	if (baseMLO->mymodel.nr_bodies <= 1)
		return total_ppref;
	const unsigned base_bodies = std::min((unsigned)baseMLO->mymodel.nr_bodies, total_ppref);
#ifndef RELION_CUDA_FLOAT2_TEX
	(void)projectors;
	(void)backprojectors;
	(void)use_direct_size;
	(void)direct_current_size;
	return base_bodies;
#else
	if (total_ppref <= base_bodies || getMultibodyGpuOptMode() <= 0)
		return base_bodies;

	// Upload overlap-masked projectors too (enabling 100% GPU I72_GPU subtraction) when VRAM allows
	// >= 1 GiB headroom after ALL incremental projector (base + overlap) and backprojector growth.
	size_t extra_bytes = 0;
	for (unsigned imodel = 0; imodel < total_ppref; imodel++)
	{
		size_t need_vox = 0;
		if (use_direct_size)
		{
			const int ori_size = baseMLO->mymodel.PPref[imodel].ori_size;
			const float pf_in = baseMLO->mymodel.PPref[imodel].padding_factor;
			int padoridim = ROUND(pf_in * ori_size);
			padoridim += padoridim % 2;
			const float eff_pf = (float)padoridim / (float)ori_size;
			int r_max = (direct_current_size < 0) ? (ori_size / 2) : (direct_current_size / 2);
			r_max = XMIPP_MIN(r_max, ori_size / 2);
			const int pad_size = 2 * (ROUND(eff_pf * r_max) + 1) + 1;
			need_vox = (size_t)(pad_size / 2 + 1) * (size_t)pad_size * (size_t)pad_size;
		}
		else
		{
			need_vox = (size_t)baseMLO->mymodel.PPref[imodel].data.xdim *
			           (size_t)baseMLO->mymodel.PPref[imodel].data.ydim *
			           (size_t)baseMLO->mymodel.PPref[imodel].data.zdim;
		}
		const size_t cur_vox = (imodel < projectors.size()) ? projectors[imodel].getMdlXYZ() : 0;
		if (need_vox > cur_vox)
			extra_bytes += (need_vox - cur_vox) * sizeof(float2);
	}
	if (backprojectors != NULL)
	{
		const unsigned nr_bproj = (unsigned)baseMLO->wsum_model.BPref.size();
#ifndef ACC_DOUBLE_PRECISION
		const bool allow_compact = (bpCompactMode() >= 1 &&
		                            baseMLO->mymodel.data_dim != 3 &&
		                            baseMLO->mymodel.ref_dim == 3);
#endif
		for (unsigned ib = 0; ib < nr_bproj; ib++)
		{
			const auto &bpr = baseMLO->wsum_model.BPref[ib];
			const int bpr_z = std::max(1, (int)bpr.data.zdim);
			size_t need_bp = (size_t)bpr.data.xdim *
			                 (size_t)bpr.data.ydim *
			                 (size_t)bpr_z;
#ifndef ACC_DOUBLE_PRECISION
			if (allow_compact)
			{
				const bpcompact::BpCompactPlan plan = bpcompact::buildBpCompactPlan(
						(int)bpr.data.xdim, (int)bpr.data.ydim, bpr_z,
						(int)bpr.data.yinit, (int)bpr.data.zinit,
						(int)bpr.r_max, (double)bpr.padding_factor);
				if (plan.eligible)
					need_bp = plan.compact_xyz;
			}
#endif
			const size_t cur_bp = (ib < backprojectors->size() && (*backprojectors)[ib].d_mdlReal != NULL)
			                      ? (*backprojectors)[ib].deviceVoxelCount() : 0;
			if (need_bp > cur_bp)
				extra_bytes += (need_bp - cur_bp) * (size_t)(3 * sizeof(XFLOAT));
		}
	}
	size_t free_mem = 0, total_mem = 0;
	if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess)
	{
		const size_t reserve_bytes = (size_t)1024 * 1024 * 1024; // keep >= 1 GiB VRAM headroom
		if (free_mem > reserve_bytes && (free_mem - reserve_bytes) > extra_bytes)
			return total_ppref;
	}
	else
	{
		cudaGetLastError();
	}
	return base_bodies;
#endif
}
#ifdef RELION_CUDA_FLOAT2_TEX
void MlDeviceBundle::clearLayered2DProjector()
{
	if (layered2DTex != 0)
	{
		if (cudaDestroyTextureObject(layered2DTex) != cudaSuccess)
			cudaGetLastError();
		layered2DTex = 0;
	}
	if (layered2DArray != 0)
	{
		if (cudaFreeArray(layered2DArray) != cudaSuccess)
			cudaGetLastError();
		layered2DArray = 0;
	}
	layered2DX = 0;
	layered2DY = 0;
	layered2DLayers = 0;
	layered2DInitY = 0;
	layered2DMaxR = 0;
	layered2DPadFactor = (XFLOAT)0;
	layered2DValid = false;
	layered2DGen++;
}

void MlDeviceBundle::buildLayered2DProjector()
{
	layered2DValid = false;
	if (std::getenv("RELION_NO_LAYERED_2D") != NULL ||
	    baseMLO->mymodel.ref_dim != 2 ||
	    baseMLO->mymodel.nr_bodies != 1 ||
	    projectors.size() <= 1 ||
	    projectors.size() != (size_t)baseMLO->mymodel.nr_classes)
	{
		clearLayered2DProjector();
		return;
	}

	const int nr_layers = (int)projectors.size();
	const int x0 = projectors[0].getMdlX();
	const int y0 = projectors[0].getMdlY();
	const int z0 = projectors[0].getMdlZ();
	const int inity0 = projectors[0].getMdlInitY();
	const int maxr0 = projectors[0].getMdlMaxR();
	const XFLOAT pf0 = projectors[0].getPaddingFactor();

	if (z0 != 0 || x0 <= 0 || y0 <= 0)
	{
		clearLayered2DProjector();
		return;
	}

	cudaDeviceProp prop;
	if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess)
	{
		cudaGetLastError();
		clearLayered2DProjector();
		return;
	}
	const int maxW = prop.maxTexture2DLayered[0];
	const int maxH = prop.maxTexture2DLayered[1];
	const int maxLayers = prop.maxTexture2DLayered[2];
	if (x0 > maxW || y0 > maxH || nr_layers > maxLayers)
	{
		clearLayered2DProjector();
		return;
	}

	for (int c = 0; c < nr_layers; c++)
	{
		if (projectors[c].getMdlX() != x0 ||
		    projectors[c].getMdlY() != y0 ||
		    projectors[c].getMdlZ() != 0 ||
		    projectors[c].getMdlInitY() != inity0 ||
		    projectors[c].getMdlMaxR() != maxr0 ||
		    projectors[c].getPaddingFactor() != pf0 ||
		    projectors[c].get2DTexArray() == NULL ||
		    projectors[c].getPitch2D() == 0)
		{
			clearLayered2DProjector();
			return;
		}
	}

	if (layered2DArray == 0 || layered2DTex == 0 ||
	    layered2DX != x0 || layered2DY != y0 || layered2DLayers != nr_layers)
	{
		clearLayered2DProjector();
		cudaChannelFormatDesc desc = cudaCreateChannelDesc(32, 32, 0, 0, cudaChannelFormatKindFloat);
		cudaExtent ext = make_cudaExtent((size_t)x0, (size_t)y0, (size_t)nr_layers);
		if (cudaMalloc3DArray(&layered2DArray, &desc, ext, cudaArrayLayered) != cudaSuccess)
		{
			cudaGetLastError();
			clearLayered2DProjector();
			return;
		}
		cudaResourceDesc resDesc;
		cudaTextureDesc texDesc;
		memset(&resDesc, 0, sizeof(resDesc));
		memset(&texDesc, 0, sizeof(texDesc));
		resDesc.resType = cudaResourceTypeArray;
		resDesc.res.array.array = layered2DArray;
		texDesc.filterMode = cudaFilterModeLinear;
		texDesc.readMode = cudaReadModeElementType;
		texDesc.normalizedCoords = false;
		for (int n = 0; n < 3; n++)
			texDesc.addressMode[n] = cudaAddressModeClamp;
		if (cudaCreateTextureObject(&layered2DTex, &resDesc, &texDesc, NULL) != cudaSuccess)
		{
			cudaGetLastError();
			clearLayered2DProjector();
			return;
		}
		layered2DX = x0;
		layered2DY = y0;
		layered2DLayers = nr_layers;
	}

	for (int c = 0; c < nr_layers; c++)
	{
		cudaMemcpy3DParms cp = {0};
		cp.srcPtr = make_cudaPitchedPtr(projectors[c].get2DTexArray(), projectors[c].getPitch2D(), (size_t)x0, (size_t)y0);
		cp.dstArray = layered2DArray;
		cp.dstPos = make_cudaPos(0, 0, (size_t)c);
		cp.extent = make_cudaExtent((size_t)x0, (size_t)y0, 1);
		cp.kind = cudaMemcpyDeviceToDevice;
		if (cudaMemcpy3D(&cp) != cudaSuccess)
		{
			cudaGetLastError();
			clearLayered2DProjector();
			return;
		}
	}

	layered2DInitY = inity0;
	layered2DMaxR = maxr0;
	layered2DPadFactor = pf0;
	layered2DValid = true;
	layered2DGen++;
}

void MlDeviceBundle::prepareProjectorTexturesForDirectUpload(int current_size, std::vector<void*> &out_tex_arrays_3d)
{
	HANDLE_ERROR(cudaSetDevice(device_id));
	a2ReleaseCache();
	// I103 on (default): body projectors only; the overlap variants go to the device as I103 compact copies
	// (i103UploadOverlap). RELION_I103_OVERLAP_UPLOAD=0: Neon's choice (overlap textures too when VRAM allows).
	unsigned nr_proj = (i103Mode() != 0 && baseMLO->mymodel.nr_bodies > 1)
			? std::min((unsigned)baseMLO->mymodel.nr_bodies, (unsigned)baseMLO->mymodel.PPref.size())
			: computeDesiredProjectorCount(baseMLO, projectors, &backprojectors, true, current_size);

	if (projectors.size() != nr_proj)
		projectors.resize(nr_proj);

	out_tex_arrays_3d.assign(nr_proj, NULL);
	if (baseMLO->mymodel.ref_dim != 3)
		return;

	bool any_dim_change = false;
	for (unsigned imodel = 0; imodel < nr_proj; imodel++)
	{
		const int ori_size = baseMLO->mymodel.PPref[imodel].ori_size;
		const float pf_in = baseMLO->mymodel.PPref[imodel].padding_factor;
		int padoridim = ROUND(pf_in * ori_size);
		padoridim += padoridim % 2;
		const float eff_pf = (float)padoridim / (float)ori_size;
		int r_max = (current_size < 0) ? (ori_size / 2) : (current_size / 2);
		r_max = XMIPP_MIN(r_max, ori_size / 2);
		const int pad_size = 2 * (ROUND(eff_pf * r_max) + 1) + 1;
		const int xdim = pad_size / 2 + 1;
		const int ydim = pad_size;
		const int zdim = pad_size;
		const int yinit = -(pad_size / 2);
		const int zinit = -(pad_size / 2);
		if (projectors[imodel].getMdlX() != xdim ||
		    projectors[imodel].getMdlY() != ydim ||
		    projectors[imodel].getMdlZ() != zdim ||
		    projectors[imodel].getMdlInitY() != yinit ||
		    projectors[imodel].getMdlInitZ() != zinit ||
		    projectors[imodel].getMdlMaxR() != r_max ||
		    projectors[imodel].getPaddingFactor() != (XFLOAT)eff_pf)
		{
			any_dim_change = true;
			break;
		}
	}
	if (any_dim_change && allocator != NULL && allocator->isDynamicMode())
		allocator->trimIdleSlabs();

	for (unsigned imodel = 0; imodel < nr_proj; imodel++)
	{
		const int ori_size = baseMLO->mymodel.PPref[imodel].ori_size;
		const float pf_in = baseMLO->mymodel.PPref[imodel].padding_factor;
		int padoridim = ROUND(pf_in * ori_size);
		padoridim += padoridim % 2;
		const float eff_pf = (float)padoridim / (float)ori_size;
		int r_max = (current_size < 0) ? (ori_size / 2) : (current_size / 2);
		r_max = XMIPP_MIN(r_max, ori_size / 2);
		const int pad_size = 2 * (ROUND(eff_pf * r_max) + 1) + 1;
		const int xdim = pad_size / 2 + 1;
		const int ydim = pad_size;
		const int zdim = pad_size;
		const int yinit = -(pad_size / 2);
		const int zinit = -(pad_size / 2);

		projectors[imodel].setMdlDim(xdim, ydim, zdim, yinit, zinit, r_max, (XFLOAT)eff_pf);
		out_tex_arrays_3d[imodel] = static_cast<void*>(projectors[imodel].get3DTexArray());
	}
}

bool MlDeviceBundle::prepareProjectorTexturesForDirectUpload2D(
	int current_size,
	std::vector<void*> &out_tex2d_ptrs,
	std::vector<size_t> &out_tex2d_pitches,
	void *&out_layered_array,
	int &out_xdim, int &out_ydim)
{
	HANDLE_ERROR(cudaSetDevice(device_id));
	a2ReleaseCache();
	out_tex2d_ptrs.clear();
	out_tex2d_pitches.clear();
	out_layered_array = NULL;
	out_xdim = 0;
	out_ydim = 0;

	if (baseMLO->mymodel.ref_dim != 2 || baseMLO->mymodel.nr_bodies != 1)
		return false;

	const unsigned nr_proj = (unsigned)baseMLO->mymodel.PPref.size();
	if (nr_proj == 0 || nr_proj != (unsigned)baseMLO->mymodel.nr_classes)
		return false;

	if (projectors.size() != nr_proj)
		projectors.resize(nr_proj);

	const int ori_size = baseMLO->mymodel.PPref[0].ori_size;
	const float pf_in = baseMLO->mymodel.PPref[0].padding_factor;
	int padoridim = ROUND(pf_in * ori_size);
	padoridim += padoridim % 2;
	const float eff_pf = (float)padoridim / (float)ori_size;
	int r_max = (current_size < 0) ? (ori_size / 2) : (current_size / 2);
	r_max = XMIPP_MIN(r_max, ori_size / 2);
	const int pad_size = 2 * (ROUND(eff_pf * r_max) + 1) + 1;
	const int xdim = pad_size / 2 + 1;
	const int ydim = pad_size;
	const int yinit = -(pad_size / 2);

	bool any_dim_change = false;
	for (unsigned imodel = 0; imodel < nr_proj; imodel++)
	{
		if (projectors[imodel].getMdlX() != xdim ||
		    projectors[imodel].getMdlY() != ydim ||
		    projectors[imodel].getMdlZ() != 0 ||
		    projectors[imodel].getMdlInitY() != yinit ||
		    projectors[imodel].getMdlMaxR() != r_max ||
		    projectors[imodel].getPaddingFactor() != (XFLOAT)eff_pf)
		{
			any_dim_change = true;
			break;
		}
	}
	if (any_dim_change && allocator != NULL && allocator->isDynamicMode())
		allocator->trimIdleSlabs();

	out_tex2d_ptrs.resize(nr_proj, NULL);
	out_tex2d_pitches.resize(nr_proj, 0);
	for (unsigned imodel = 0; imodel < nr_proj; imodel++)
	{
		projectors[imodel].setMdlDim(xdim, ydim, 0, yinit, 0, r_max, (XFLOAT)eff_pf);
		out_tex2d_ptrs[imodel] = static_cast<void*>(projectors[imodel].get2DTexArray());
		out_tex2d_pitches[imodel] = projectors[imodel].getPitch2D();
		if (out_tex2d_ptrs[imodel] == NULL || out_tex2d_pitches[imodel] == 0)
			return false;
	}

	// Prepare or reuse layered2DArray/layered2DTex so GPU direct upload populates it directly
	layered2DValid = false;
	if (std::getenv("RELION_NO_LAYERED_2D") == NULL && nr_proj > 1)
	{
		cudaDeviceProp prop;
		if (cudaGetDeviceProperties(&prop, device_id) == cudaSuccess &&
		    xdim <= prop.maxTexture2DLayered[0] &&
		    ydim <= prop.maxTexture2DLayered[1] &&
		    (int)nr_proj <= prop.maxTexture2DLayered[2])
		{
			if (layered2DArray == 0 || layered2DTex == 0 ||
			    layered2DX != xdim || layered2DY != ydim || layered2DLayers != (int)nr_proj)
			{
				clearLayered2DProjector();
				cudaChannelFormatDesc desc = cudaCreateChannelDesc(32, 32, 0, 0, cudaChannelFormatKindFloat);
				cudaExtent ext = make_cudaExtent((size_t)xdim, (size_t)ydim, (size_t)nr_proj);
				if (cudaMalloc3DArray(&layered2DArray, &desc, ext, cudaArrayLayered) == cudaSuccess)
				{
					cudaResourceDesc resDesc;
					cudaTextureDesc texDesc;
					memset(&resDesc, 0, sizeof(resDesc));
					memset(&texDesc, 0, sizeof(texDesc));
					resDesc.resType = cudaResourceTypeArray;
					resDesc.res.array.array = layered2DArray;
					texDesc.filterMode = cudaFilterModeLinear;
					texDesc.readMode = cudaReadModeElementType;
					texDesc.normalizedCoords = false;
					for (int n = 0; n < 3; n++)
						texDesc.addressMode[n] = cudaAddressModeClamp;
					if (cudaCreateTextureObject(&layered2DTex, &resDesc, &texDesc, NULL) == cudaSuccess)
					{
						layered2DX = xdim;
						layered2DY = ydim;
						layered2DLayers = (int)nr_proj;
					}
					else
					{
						cudaGetLastError();
						clearLayered2DProjector();
					}
				}
				else
				{
					cudaGetLastError();
					clearLayered2DProjector();
				}
			}
			if (layered2DArray != 0 && layered2DTex != 0)
			{
				layered2DInitY = yinit;
				layered2DMaxR = r_max;
				layered2DPadFactor = (XFLOAT)eff_pf;
				layered2DValid = true;
				layered2DGen++;
				out_layered_array = static_cast<void*>(layered2DArray);
			}
		}
		else
		{
			cudaGetLastError();
			clearLayered2DProjector();
		}
	}
	else
	{
		clearLayered2DProjector();
	}

	out_xdim = xdim;
	out_ydim = ydim;
	return true;
}
#endif // RELION_CUDA_FLOAT2_TEX

// I103: in multi-body refinement with standard (not normalised) overlap, the other-body subtraction reads the
// overlap-variant projectors PPref[nr_bodies..]. Only the body projectors are needed for alignment, but I72-G1 can
// only sum the other bodies on the GPU when every projector it reads is on the device. By default the overlap
// variants go to the device as compact linear copies (i103UploadOverlap), which skip the all-zero corners of the
// Fourier box. RELION_I103_OVERLAP_UPLOAD=2 (or 3) uploads them as full textures here instead, when they fit next
// to this bundle's projectors and back-projectors, the other followers sharing the GPU and a reserve for the pool.
int MlDeviceBundle::i103Mode()
{
	static const int m = []() {
		const char *e = std::getenv("RELION_I103_OVERLAP_UPLOAD");
		if (e == NULL || *e == '\0')
			return 1;
		const int v = std::atoi(e);
		return (v >= 0 && v <= 3) ? v : 1;
	}();
	return m;
}

void MlDeviceBundle::i103CheckCount(bool equal)
{
	static std::atomic<long> n(0), bad(0);
	const long q = ++n;
	const long b = equal ? bad.load() : ++bad;
	if ((q & (q - 1)) == 0 || !equal)
		if ((q & (q - 1)) == 0 || (b & (b - 1)) == 0)
			std::fprintf(stderr, " I103_CHECK calls=%ld bit_mismatches=%ld\n", q, b);
}

// Pool peaks recorded per device in this process: {peak bytes, current size, full size}.
static std::mutex i103PeakMutex;
static std::map<int, std::vector<size_t> > i103Peaks;

int MlDeviceBundle::i103FullSize() const
{
	int full = baseMLO->mymodel.ori_size;
	for (size_t g = 0; g < baseMLO->image_full_size.size(); g++)
		full = std::max(full, baseMLO->image_full_size[g]);
	return full;
}

void MlDeviceBundle::i103NotePoolPeak() const
{
	if (allocator == NULL || baseMLO->mymodel.nr_bodies <= 1)
		return;
	const size_t peak = allocator->i103PeakPoolBytes();
	if (peak == 0)
		return;
	std::lock_guard<std::mutex> g(i103PeakMutex);
	i103Peaks[device_id] = {peak, (size_t)std::max(1, baseMLO->mymodel.current_size), (size_t)std::max(1, i103FullSize())};
}

size_t MlDeviceBundle::i103PoolReserve(int threads) const
{
	const double full = (double)std::max(1, i103FullSize());
	const double cur = (double)std::max(1, baseMLO->mymodel.current_size);
	double est = 128. * 1048576. + 1280. * (double)std::max(1, threads) * full * full;
	{
		std::lock_guard<std::mutex> g(i103PeakMutex);
		auto it = i103Peaks.find(device_id);
		if (it != i103Peaks.end() && it->second.size() == 3)
		{
			// Measured: scale with the current size (fine-search arrays) and keep 25% headroom.
			const double s = std::max(1., cur / (double)it->second[1]);
			est = 1.25 * (double)it->second[0] * s * s;
		}
	}
	return std::max<size_t>((size_t)1 << 30, (size_t)est);
}

// One stdout line per process whenever the placement of one kind (0 = textures, 1 = compact) changes.
static void i103Decision(int kind, int device_id, int where, unsigned n, size_t need, size_t free_b, size_t required,
                         size_t shares, int current_size)
{
	static std::atomic<int> last_tex(-1), last_compact(-1);
	std::atomic<int> &last = kind ? last_compact : last_tex;
	if (last.exchange(where) == where)
		return;
	static const char *what[2] = {"no (host other-body sum)", "yes"};
	std::cout << " I103: multi-body overlap projectors (" << (kind ? "compact" : "textures") << ") for GPU " << device_id
	          << ": " << what[where] << " (" << n << " entries, " << (need >> 20) << " MiB; free " << (free_b >> 20)
	          << " MiB, required " << (required >> 20) << " MiB for " << shares << " follower(s) on this GPU incl. the pool"
	          << " reserve; current size " << current_size << ")" << std::endl;
}

unsigned MlDeviceBundle::i103ProjectorCount()
{
	const unsigned n_all = (unsigned)baseMLO->mymodel.PPref.size();
	if (baseMLO->mymodel.nr_bodies <= 1)
		return n_all;
	const unsigned n_body = std::min((unsigned)baseMLO->mymodel.nr_bodies, n_all);
#if !defined(ACC_DOUBLE_PRECISION) && !defined(PROJECTOR_NO_TEXTURES) && defined(RELION_CUDA_FLOAT2_TEX)
	const int m = i103Mode();
	if ((m != 2 && m != 3) || n_all <= n_body || i72g::mode() == 0 || baseMLO->mydata.is_tomo || baseMLO->mymodel.ref_dim != 3)
		return n_body;
	const size_t tex_bytes = sizeof(float2); // one interleaved float2 cudaArray per projector
	size_t need = 0, own = 0;
	for (unsigned e = 0; e < n_all; e++)
	{
		const MultidimArray<Complex> &d = baseMLO->mymodel.PPref[e].data;
		if (e >= n_body && d.data == NULL)
			return n_body; // nothing to upload for this entry
		const size_t b = (size_t)XSIZE(d) * (size_t)YSIZE(d) * (size_t)std::max<long>(1, ZSIZE(d)) * tex_bytes;
		if (e < n_body) own += b; else need += b;
	}
	for (size_t i = 0; i < baseMLO->wsum_model.BPref.size(); i++)
	{
		const MultidimArray<Complex> &d = baseMLO->wsum_model.BPref[i].data;
		own += (size_t)XSIZE(d) * (size_t)YSIZE(d) * (size_t)std::max<long>(1, ZSIZE(d)) * (2 * sizeof(XFLOAT) + sizeof(XFLOAT));
	}
	size_t free_b = 0, total_b = 0;
	HANDLE_ERROR(cudaMemGetInfo(&free_b, &total_b));
	const size_t shares = (size_t)std::max(1, rank_shared_count);
	const size_t required = shares * (need + own) + shares * std::max<size_t>((size_t)1 << 30, total_b / 10);
	const bool fit = free_b > required;
	i103Decision(0, device_id, fit ? 1 : 0, n_all - n_body, need, free_b, required, shares, baseMLO->mymodel.current_size);
	return fit ? n_all : n_body;
#else
	return n_body;
#endif
}

void MlDeviceBundle::i103FreeOverlap()
{
	for (size_t e = 0; e < i103Pk.size(); e++)
	{
		I103Packed &P = i103Pk[e];
		void *p[3] = {(void *)P.d, (void *)P.off, (void *)P.len};
		for (int k = 0; k < 3; k++)
			if (p[k] != NULL && cudaFree(p[k]) != cudaSuccess)
				cudaGetLastError();
		P = I103Packed();
	}
	i103Pk.clear();
}

size_t MlDeviceBundle::i103OverlapBytes() const
{
	size_t b = 0;
	for (size_t e = 0; e < i103Pk.size(); e++)
		b += i103Pk[e].bytes;
	return b;
}

void MlDeviceBundle::i103UploadOverlap(int threads)
{
	i103FreeOverlap();
#if !defined(ACC_DOUBLE_PRECISION) && !defined(PROJECTOR_NO_TEXTURES) && defined(RELION_CUDA_FLOAT2_TEX)
	const int m = i103Mode();
	const int n_all = (int)baseMLO->mymodel.PPref.size();
	const int n_body = std::min(baseMLO->mymodel.nr_bodies, n_all);
	if ((m != 1 && m != 3) || baseMLO->mymodel.nr_bodies <= 1 || n_all <= n_body || i72g::mode() == 0 ||
	    baseMLO->mydata.is_tomo || baseMLO->mymodel.ref_dim != 3 || baseMLO->mymodel.data_dim != 2)
		return;
	HANDLE_ERROR(cudaSetDevice(device_id));

	// Row lengths from the bits of the double map: one past the last voxel that is not +0.0 (a -0.0 is kept).
	std::vector< std::vector<unsigned> > lens(n_all);
	std::vector<size_t> elems(n_all, 0);
	size_t need = 0;
	for (int e = n_body; e < n_all; e++)
	{
		const MultidimArray<Complex> &d = baseMLO->mymodel.PPref[e].data;
		if (d.data == NULL || ZSIZE(d) <= 1 || XSIZE(d) <= 0 || YSIZE(d) <= 0)
			return;
		const long X = XSIZE(d), rows = (long)YSIZE(d) * (long)ZSIZE(d);
		std::vector<unsigned> &L = lens[e];
		L.assign(rows, 0);
		const Complex *base = d.data;
#ifdef _OPENMP
		#pragma omp parallel for schedule(static) if(!omp_in_parallel())
#endif
		for (long r = 0; r < rows; r++)
		{
			const Complex *row = base + (size_t)r * (size_t)X;
			long l = X;
			while (l > 0)
			{
				unsigned long long a, b;
				std::memcpy(&a, &row[l - 1].real, sizeof(a));
				std::memcpy(&b, &row[l - 1].imag, sizeof(b));
				if ((a | b) != 0ULL)
					break;
				l--;
			}
			L[r] = (unsigned)l;
		}
		size_t n = 0;
		for (long r = 0; r < rows; r++)
			n += L[r];
		elems[e] = n;
		need += n * sizeof(float2) + (size_t)rows * (sizeof(unsigned long long) + sizeof(unsigned));
	}

	// Fit next to everything already on this GPU (idle pool slabs released first), for every follower sharing it.
	if (allocator != NULL && allocator->isDynamicMode())
		allocator->trimIdleSlabs();
	size_t free_b = 0, total_b = 0;
	HANDLE_ERROR(cudaMemGetInfo(&free_b, &total_b));
	const size_t shares = (size_t)std::max(1, rank_shared_count);
	const size_t required = shares * (need + i103PoolReserve(threads));
	if (!(free_b > required))
	{
		i103Decision(1, device_id, 0, (unsigned)(n_all - n_body), need, free_b, required, shares, baseMLO->mymodel.current_size);
		return;
	}

	const size_t cap = (size_t)8 << 20; // float2 elements per staging chunk (64 MiB)
	float2 *stage = NULL;
	bool pinned = false;
	if (cudaHostAlloc((void **)&stage, cap * sizeof(float2), cudaHostAllocDefault) == cudaSuccess && stage != NULL)
		pinned = true;
	else
	{
		cudaGetLastError();
		stage = (float2 *)std::malloc(cap * sizeof(float2));
		if (stage == NULL)
			return;
	}
	bool ok = true;
	i103Pk.resize(n_all);
	for (int e = n_body; ok && e < n_all; e++)
	{
		const MultidimArray<Complex> &d = baseMLO->mymodel.PPref[e].data;
		const long X = XSIZE(d), rows = (long)YSIZE(d) * (long)ZSIZE(d);
		const std::vector<unsigned> &L = lens[e];
		std::vector<unsigned long long> off(rows);
		unsigned long long acc = 0;
		for (long r = 0; r < rows; r++)
		{
			off[r] = acc;
			acc += L[r];
		}
		I103Packed &P = i103Pk[e];
		P.xdim = (int)X; P.ydim = (int)YSIZE(d); P.zdim = (int)ZSIZE(d);
		P.yinit = (int)STARTINGY(d); P.zinit = (int)STARTINGZ(d);
		P.bytes = elems[e] * sizeof(float2) + (size_t)rows * (sizeof(unsigned long long) + sizeof(unsigned));
		if (cudaMalloc((void **)&P.d, std::max<size_t>(1, elems[e]) * sizeof(float2)) != cudaSuccess ||
		    cudaMalloc((void **)&P.off, (size_t)rows * sizeof(unsigned long long)) != cudaSuccess ||
		    cudaMalloc((void **)&P.len, (size_t)rows * sizeof(unsigned)) != cudaSuccess)
		{
			cudaGetLastError();
			ok = false;
			break;
		}
		const Complex *base = d.data;
		HANDLE_ERROR(cudaMemcpy(P.off, off.data(), (size_t)rows * sizeof(unsigned long long), cudaMemcpyHostToDevice));
		HANDLE_ERROR(cudaMemcpy(P.len, L.data(), (size_t)rows * sizeof(unsigned), cudaMemcpyHostToDevice));
		// Same float conversion as AccProjector::initMdl, in chunks of whole rows.
		long r0 = 0;
		while (r0 < rows)
		{
			long r1 = r0;
			while (r1 < rows && (off[r1] + L[r1] - off[r0]) <= cap)
				r1++;
			if (r1 == r0)
				r1 = r0 + 1; // unreachable: a row holds at most XSIZE (< cap) voxels
			const unsigned long long o0 = off[r0];
#ifdef _OPENMP
			#pragma omp parallel for schedule(static) if((r1 - r0) > 1024 && !omp_in_parallel())
#endif
			for (long r = r0; r < r1; r++)
			{
				const Complex *row = base + (size_t)r * (size_t)X;
				float2 *dst = stage + (off[r] - o0);
				for (unsigned x = 0; x < L[r]; x++)
				{
					dst[x].x = (float)row[x].real;
					dst[x].y = (float)row[x].imag;
				}
			}
			const size_t n = (size_t)((r1 < rows ? off[r1] : acc) - o0);
			if (n > 0)
				HANDLE_ERROR(cudaMemcpy(P.d + o0, stage, n * sizeof(float2), cudaMemcpyHostToDevice));
			r0 = r1;
		}
	}
	if (pinned)
		cudaFreeHost(stage);
	else
		std::free(stage);
	if (!ok)
	{
		i103FreeOverlap();
		i103Decision(1, device_id, 0, (unsigned)(n_all - n_body), need, free_b, required, shares, baseMLO->mymodel.current_size);
		return;
	}
	i103Decision(1, device_id, 1, (unsigned)(n_all - n_body), need, free_b, required, shares, baseMLO->mymodel.current_size);
#endif
}

void MlDeviceBundle::uploadProjectors(const std::vector<bool> *skip_direct_uploaded)
{
	HANDLE_ERROR(cudaSetDevice(device_id));
	a2_2dReleaseCache();
	// One mechanism puts the multi-body overlap projectors on the device: I103 (RELION_I103_OVERLAP_UPLOAD=1, default:
	// compact copies after the post-setup barrier; 2/3: full textures sized by i103ProjectorCount) or, with
	// RELION_I103_OVERLAP_UPLOAD=0, Neon's full-texture upload when VRAM allows (computeDesiredProjectorCount).
	unsigned nr_proj = (i103Mode() != 0) ? i103ProjectorCount()
	                                     : computeDesiredProjectorCount(baseMLO, projectors, &backprojectors, false, -1);

	if (projectors.size() != nr_proj)
		projectors.resize(nr_proj);

#ifdef RELION_CUDA_FLOAT2_TEX
	size_t max_mdlXYZ = 0;
	for (unsigned imodel = 0; imodel < nr_proj; imodel++)
	{
		const bool skip = (skip_direct_uploaded != NULL && imodel < skip_direct_uploaded->size() && (*skip_direct_uploaded)[imodel]);
		projectors[imodel].setMdlDim(
				baseMLO->mymodel.PPref[imodel].data.xdim,
				baseMLO->mymodel.PPref[imodel].data.ydim,
				baseMLO->mymodel.PPref[imodel].data.zdim,
				baseMLO->mymodel.PPref[imodel].data.yinit,
				baseMLO->mymodel.PPref[imodel].data.zinit,
				baseMLO->mymodel.PPref[imodel].r_max,
				baseMLO->mymodel.PPref[imodel].padding_factor);
		if (!skip && projectors[imodel].getMdlXYZ() > max_mdlXYZ)
			max_mdlXYZ = projectors[imodel].getMdlXYZ();
	}

	float2 *stageBuf = NULL;
	size_t stageCap = 0;
	bool stagePinned = false;
	if (max_mdlXYZ > 0)
	{
		if (cudaHostAlloc((void**)&stageBuf, max_mdlXYZ * sizeof(float2), cudaHostAllocDefault) == cudaSuccess && stageBuf != NULL)
		{
			stagePinned = true;
			stageCap = max_mdlXYZ;
		}
		else
		{
			cudaGetLastError();
			stageBuf = NULL;
			void *raw = NULL;
			if (posix_memalign(&raw, 64, max_mdlXYZ * sizeof(float2)) == 0 && raw != NULL)
			{
				stageBuf = static_cast<float2*>(raw);
				stageCap = max_mdlXYZ;
			}
		}
	}

	bool all_skipped_2d = (baseMLO->mymodel.ref_dim == 2 && nr_proj > 0 && skip_direct_uploaded != NULL && skip_direct_uploaded->size() >= nr_proj);
	for (unsigned imodel = 0; imodel < nr_proj; imodel++)
	{
		const bool skip = (skip_direct_uploaded != NULL && imodel < skip_direct_uploaded->size() && (*skip_direct_uploaded)[imodel]);
		if (!skip)
			all_skipped_2d = false;
		if (!skip && baseMLO->mymodel.PPref[imodel].data.data != NULL)
			projectors[imodel].initMdl(baseMLO->mymodel.PPref[imodel].data.data, stageBuf, stageCap);
	}

	if (stageBuf != NULL)
	{
		if (stagePinned)
			cudaFreeHost(stageBuf);
		else
			free(stageBuf);
	}

	if (!(all_skipped_2d && layered2DValid && layered2DLayers == (int)nr_proj &&
	      layered2DX == projectors[0].getMdlX() && layered2DY == projectors[0].getMdlY()))
		buildLayered2DProjector();
#else
	(void)skip_direct_uploaded;
	for (unsigned imodel = 0; imodel < nr_proj; imodel++)
	{
		projectors[imodel].setMdlDim(
				baseMLO->mymodel.PPref[imodel].data.xdim,
				baseMLO->mymodel.PPref[imodel].data.ydim,
				baseMLO->mymodel.PPref[imodel].data.zdim,
				baseMLO->mymodel.PPref[imodel].data.yinit,
				baseMLO->mymodel.PPref[imodel].data.zinit,
				baseMLO->mymodel.PPref[imodel].r_max,
				baseMLO->mymodel.PPref[imodel].padding_factor);

		if (baseMLO->mymodel.PPref[imodel].data.data != NULL)
			projectors[imodel].initMdl(baseMLO->mymodel.PPref[imodel].data.data);
	}
#endif
}

void MlDeviceBundle::setupFixedSizedObjects()
{
	int devCount;
	HANDLE_ERROR(cudaGetDeviceCount(&devCount));
	if(device_id >= devCount)
	{
		//std::cerr << " using device_id=" << device_id << " (device no. " << device_id+1 << ") which is higher than the available number of devices=" << devCount << std::endl;
		CRITICAL(ERR_GPUID);
	}
	else
		HANDLE_ERROR(cudaSetDevice(device_id));
	HANDLE_ERROR(cudaDeviceGetAttribute(&compute_capability_major, cudaDevAttrComputeCapabilityMajor, device_id));

	//Can we pre-generate projector plan and corresponding euler matrices for all particles
	if (baseMLO->do_skip_align || baseMLO->do_skip_rotate || baseMLO->do_auto_refine || baseMLO->mymodel.orientational_prior_mode != NOPRIOR || baseMLO->mydata.is_tomo || baseMLO->mymodel.nr_bodies > 1)
		generateProjectionPlanOnTheFly = true;
	else
		generateProjectionPlanOnTheFly = false;

	unsigned nr_bproj = baseMLO->wsum_model.BPref.size();

	backprojectors.resize(nr_bproj);

	/*======================================================
	              PROJECTOR AND BACKPROJECTOR
	======================================================*/

	uploadProjectors(NULL);

	const bool allow_compact = (baseMLO->mymodel.data_dim != 3 &&
	                            baseMLO->mymodel.ref_dim == 3);
	for (unsigned imodel = 0; imodel < nr_bproj; imodel++)
	{
		backprojectors[imodel].setInnerBprojCountHint((int)nr_bproj);
		backprojectors[imodel].setCompactAllowed(allow_compact);
		backprojectors[imodel].setMdlDim(
				baseMLO->wsum_model.BPref[imodel].data.xdim,
				baseMLO->wsum_model.BPref[imodel].data.ydim,
				baseMLO->wsum_model.BPref[imodel].data.zdim,
				baseMLO->wsum_model.BPref[imodel].data.yinit,
				baseMLO->wsum_model.BPref[imodel].data.zinit,
				baseMLO->wsum_model.BPref[imodel].r_max,
				baseMLO->wsum_model.BPref[imodel].padding_factor);

		backprojectors[imodel].initMdl();
	}

	/*======================================================
	                    CUSTOM ALLOCATOR
	======================================================*/

	int memAlignmentSize;
	cudaDeviceGetAttribute ( &memAlignmentSize, cudaDevAttrTextureAlignment, device_id );
	allocator = new CudaCustomAllocator(0, memAlignmentSize, device_id);
}

void MlDeviceBundle::rebuildCoarseProjectionPlans()
{
	unsigned nr_models = baseMLO->mymodel.nr_classes;

	// Clear all existing plans first so empty classes (pdf_class == 0) never hold stale Euler/plan pointers
	for (size_t i = 0; i < coarseProjectionPlans.size(); i++)
		coarseProjectionPlans[i].clear();
	coarseProjectionPlans.clear();

	if (allocator != NULL)
	{
		allocator->syncReadyEvents();
		allocator->freeReadyAllocs();
	}

	coarseProjectionPlans.resize(nr_models, allocator);

	std::vector<int> built_classes;
	for (unsigned iclass = 0; iclass < nr_models; iclass++)
	{
		//If doing predefined projector plan at all and is this class significant
		if (!generateProjectionPlanOnTheFly && baseMLO->mymodel.pdf_class[iclass] > 0.)
		{
			std::vector<int> exp_pointer_dir_nonzeroprior;
			std::vector<int> exp_pointer_psi_nonzeroprior;
			std::vector<RFLOAT> exp_directions_prior;
			std::vector<RFLOAT> exp_psi_prior;

			long unsigned itrans_max = baseMLO->sampling.NrTranslationalSamplings() - 1;
			long unsigned nr_idir = baseMLO->sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior);
			long unsigned nr_ipsi = baseMLO->sampling.NrPsiSamplings(0, &exp_pointer_psi_nonzeroprior );

			// Check if an earlier class has identical nonzero pdf_direction mask -> share eulers on GPU!
			int match_class = -1;
			for (size_t b = 0; b < built_classes.size(); b++)
			{
				int rc = built_classes[b];
				const MultidimArray<RFLOAT> &pdA = baseMLO->mymodel.pdf_direction[rc];
				const MultidimArray<RFLOAT> &pdB = baseMLO->mymodel.pdf_direction[iclass];
				if (pdA.nzyxdim >= nr_idir && pdB.nzyxdim >= nr_idir)
				{
					bool same_mask = true;
					for (long unsigned idir = 0; idir < nr_idir; idir++)
					{
						if ((pdA.data[idir] > 0.) != (pdB.data[idir] > 0.))
						{
							same_mask = false;
							break;
						}
					}
					if (same_mask)
					{
						match_class = rc;
						break;
					}
				}
			}

			if (match_class >= 0)
			{
				coarseProjectionPlans[iclass].setupSharingEulers(
					coarseProjectionPlans[match_class],
					(unsigned long)((int)iclass - match_class) * nr_idir * nr_ipsi);
			}
			else
			{
				coarseProjectionPlans[iclass].setup(
						baseMLO->sampling,
						exp_directions_prior,
						exp_psi_prior,
						exp_pointer_dir_nonzeroprior,
						exp_pointer_psi_nonzeroprior,
						NULL, //Mcoarse_significant
						baseMLO->mymodel.pdf_class,
						baseMLO->mymodel.pdf_direction,
						nr_idir,
						nr_ipsi,
						0, //idir_min
						nr_idir - 1, //idir_max
						0, //ipsi_min
						nr_ipsi - 1, //ipsi_max
						0, //itrans_min
						itrans_max,
						0, //current_oversampling
						1, //nr_oversampled_rot
						iclass,
						true, //coarse
						!IS_NOT_INV,
						baseMLO->do_skip_align,
						baseMLO->do_skip_rotate,
						baseMLO->mymodel.orientational_prior_mode
						);
				built_classes.push_back((int)iclass);
			}
		}
	}
	// Ensure all coarse projection plan uploads and Euler kernels on cudaStreamPerThread
	// complete before worker threads access plans from non-blocking classStreams.
	DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
}

void MlDeviceBundle::setupTunableSizedObjects(size_t allocationSize)
{
	int devCount;
	HANDLE_ERROR(cudaGetDeviceCount(&devCount));
	if(device_id >= devCount)
	{
		CRITICAL(ERR_GPUID);
	}
	else
		HANDLE_ERROR(cudaSetDevice(device_id));

#ifdef DEBUG_CUDA
	printf("DEBUG: Total GPU allocation size set to %zu MB on device id %d.\n", allocationSize / (1000*1000), device_id);
#endif
#ifndef CUDA_NO_CUSTOM_ALLOCATION
	if (!allocator->isDynamicMode())
		allocator->resize(allocationSize);
#endif

	rebuildCoarseProjectionPlans();
}

void MlDeviceBundle::prepareForNextIteration(const std::vector<bool> *uploaded_gpu_direct)
{
	HANDLE_ERROR(cudaSetDevice(device_id));
	clearSkipAlignCache();
	a2ReleaseCache();
	a2_2dReleaseCache();

	if (baseMLO->do_skip_align || baseMLO->do_skip_rotate || baseMLO->do_auto_refine ||
	    baseMLO->mymodel.orientational_prior_mode != NOPRIOR || baseMLO->mydata.is_tomo ||
	    baseMLO->mymodel.nr_bodies > 1)
		generateProjectionPlanOnTheFly = true;
	else
		generateProjectionPlanOnTheFly = false;

	// Trim idle slabs BEFORE any projector/backprojector dimension growth
	// (Wave F-C: skip redundant trim on non-resize VDAM iterations when VRAM headroom > 30%)
	if (allocator != NULL && allocator->isDynamicMode())
	{
		allocator->syncReadyEvents();
		allocator->freeReadyAllocs();
		bool any_dim_changed = false;
		const unsigned nr_bproj_chk = (unsigned)baseMLO->wsum_model.BPref.size();
		if (backprojectors.size() != nr_bproj_chk)
		{
			any_dim_changed = true;
		}
		else
		{
			for (unsigned imodel = 0; imodel < nr_bproj_chk; imodel++)
			{
				if (backprojectors[imodel].mdlX != baseMLO->wsum_model.BPref[imodel].data.xdim ||
				    backprojectors[imodel].mdlY != baseMLO->wsum_model.BPref[imodel].data.ydim ||
				    backprojectors[imodel].mdlZ != std::max(1, (int)baseMLO->wsum_model.BPref[imodel].data.zdim) ||
				    backprojectors[imodel].maxR != baseMLO->wsum_model.BPref[imodel].r_max)
				{
					any_dim_changed = true;
					break;
				}
			}
		}
		if (!baseMLO->do_grad || vdam_mstep::shouldTrimSlabsForVdam(device_id, any_dim_changed))
			allocator->trimIdleSlabs();
	}

	uploadProjectors(uploaded_gpu_direct);

	unsigned nr_bproj = baseMLO->wsum_model.BPref.size();
	if (backprojectors.size() != nr_bproj)
		backprojectors.resize(nr_bproj);

	const bool allow_compact = (baseMLO->mymodel.data_dim != 3 &&
	                            baseMLO->mymodel.ref_dim == 3);
	for (unsigned imodel = 0; imodel < nr_bproj; imodel++)
	{
		const XFLOAT *prev_mdl_real = backprojectors[imodel].d_mdlReal;
		const size_t prev_xyz = backprojectors[imodel].mdlXYZ;
		const int prev_maxR = backprojectors[imodel].maxR;
#ifndef ACC_DOUBLE_PRECISION
		const size_t prev_compact_xyz = backprojectors[imodel].compactXYZ;
#endif
		backprojectors[imodel].setInnerBprojCountHint((int)nr_bproj);
		backprojectors[imodel].setCompactAllowed(allow_compact);
		backprojectors[imodel].setMdlDim(
				baseMLO->wsum_model.BPref[imodel].data.xdim,
				baseMLO->wsum_model.BPref[imodel].data.ydim,
				baseMLO->wsum_model.BPref[imodel].data.zdim,
				baseMLO->wsum_model.BPref[imodel].data.yinit,
				baseMLO->wsum_model.BPref[imodel].data.zinit,
				baseMLO->wsum_model.BPref[imodel].r_max,
				baseMLO->wsum_model.BPref[imodel].padding_factor);
		const bool dim_changed = (prev_mdl_real == NULL) ||
		                         (prev_mdl_real != backprojectors[imodel].d_mdlReal) ||
		                         (prev_xyz != backprojectors[imodel].mdlXYZ) ||
		                         (prev_maxR != backprojectors[imodel].maxR)
#ifndef ACC_DOUBLE_PRECISION
		                         || (prev_compact_xyz != backprojectors[imodel].compactXYZ)
#endif
		                         ;
		if (dim_changed || backprojectors[imodel].d_mdlReal == NULL)
			backprojectors[imodel].initMdl();
		else
			backprojectors[imodel].resetMdl();
	}

	rebuildCoarseProjectionPlans();
	// Ensure all async backprojector zeroing & texture uploads finish before non-blocking classStreams launch
	HANDLE_ERROR(cudaDeviceSynchronize());
	// Refresh per-iteration free-VRAM hint after fixed-size objects (projectors/backprojectors/plans) settle
	if (allocator != NULL && allocator->isDynamicMode())
		allocator->refreshFreeMemoryHint();
}

void MlOptimiserCuda::fd2ReleaseThread()
{
#ifndef ACC_DOUBLE_PRECISION
	if (fd2ws != NULL)
	{
		delete static_cast<fd2fine::Workspace *>(fd2ws);
		fd2ws = NULL;
	}
#endif
}

void MlOptimiserCuda::resetData()
{
	int devCount;
	HANDLE_ERROR(cudaGetDeviceCount(&devCount));
	if(device_id >= devCount)
	{
		CRITICAL(ERR_GPUID);
	}
	else
		HANDLE_ERROR(cudaSetDevice(device_id));

	fd2ReleaseThread();
#ifndef ACC_DOUBLE_PRECISION
	if (allocator != NULL)
		fd2ws = static_cast<void *>(new fd2fine::Workspace(allocator));
#endif

	unsigned nr_classes = baseMLO->mymodel.nr_classes;
	const unsigned n_class_streams = std::min<unsigned>(std::max<unsigned>(1u, nr_classes), 16u);

	for (size_t i = 0; i < classStreams.size(); i++)
		if (classStreams[i] != NULL)
			HANDLE_ERROR(cudaStreamDestroy(classStreams[i]));
	for (size_t i = 0; i < classEvents.size(); i++)
		if (classEvents[i] != 0)
			HANDLE_ERROR(cudaEventDestroy(classEvents[i]));

	classStreams.assign(n_class_streams, 0);
	classEvents.assign(n_class_streams, 0);
	for (unsigned i = 0; i < n_class_streams; i++)
	{
		HANDLE_ERROR(cudaStreamCreateWithFlags(&classStreams[i], cudaStreamNonBlocking));
		HANDLE_ERROR(cudaEventCreateWithFlags(&classEvents[i], cudaEventDisableTiming));
	}
	if (mainEvent == 0)
		HANDLE_ERROR(cudaEventCreateWithFlags(&mainEvent, cudaEventDisableTiming));

	transformer1.clear();
	transformer2.clear();
}

void MlOptimiserCuda::refreshForNextIteration()
{
	HANDLE_ERROR(cudaSetDevice(device_id));
#ifndef ACC_DOUBLE_PRECISION
	priorCache.release();
	fd2ReleaseThread();
	if (allocator != NULL)
		fd2ws = static_cast<void *>(new fd2fine::Workspace(allocator));
#endif
	s10minv.reset();
	h14shells.reset();
	generateProjectionPlanOnTheFly = bundle->generateProjectionPlanOnTheFly;
	refIs3D = (baseMLO->mymodel.ref_dim == 3);
	dataIs3D = (baseMLO->mymodel.data_dim == 3);
	shiftsIs3D = (baseMLO->mymodel.data_dim == 3 || baseMLO->mydata.is_tomo);
	const unsigned n_class_streams = std::min<unsigned>(std::max<unsigned>(1u, (unsigned)baseMLO->mymodel.nr_classes), 16u);
	if (classStreams.size() != n_class_streams || classEvents.size() != n_class_streams || mainEvent == 0)
	{
		resetData();
	}
	else if (getVdamPipeOptMode() == 0 || !baseMLO->persist_gpu_bundles)
	{
		transformer1.clear();
		transformer2.clear();
	}
}

void MlOptimiserCuda::doThreadExpectationSomeParticles(int thread_id)
{
#ifdef TIMING
	// Only time one thread
	if (thread_id == 0)
		baseMLO->timer.tic(baseMLO->TIMING_ESP_THR);
#endif
//	CTOC(cudaMLO->timer,"interParticle");

	int devCount;
	HANDLE_ERROR(cudaGetDeviceCount(&devCount));
	if(device_id >= devCount)
	{
		//std::cerr << " using device_id=" << device_id << " (device no. " << device_id+1 << ") which is higher than the available number of devices=" << devCount << std::endl;
		CRITICAL(ERR_GPUID);
	}
	else
		DEBUG_HANDLE_ERROR(cudaSetDevice(device_id));
#ifndef ACC_DOUBLE_PRECISION
	if (fd2ws == NULL && allocator != NULL)
		fd2ws = static_cast<void *>(new fd2fine::Workspace(allocator));
#endif
	//std::cerr << " calling on device " << device_id << std::endl;
	//put mweight allocation here
	size_t first_ipart = 0, last_ipart = 0;

#if A2_COMPILED
	if (!refIs3D && !dataIs3D && a2_2d::isBlockEligible2D(this))
	{
		const int tier = a2::effectiveVramTier(allocator);
		int targetB = a2_2d::batchSize();
		if (tier >= 2) targetB = 1;
		else if (tier == 1) targetB = std::min(targetB, 8);
		const size_t pool_n = (baseMLO->exp_my_last_part_id >= baseMLO->exp_my_first_part_id)
			? (size_t)(baseMLO->exp_my_last_part_id - baseMLO->exp_my_first_part_id + 1) : 1u;
		const size_t per_thr = (pool_n + (size_t)std::max(1, baseMLO->nr_threads) - 1u) / (size_t)std::max(1, baseMLO->nr_threads);
		const size_t pullB = std::max<size_t>(1u, std::min<size_t>((size_t)targetB, per_thr));
		if (pullB > 1u)
		{
			std::vector<size_t> batch_iparts;
			batch_iparts.reserve(pullB);
			while (true)
			{
				batch_iparts.clear();
				while (batch_iparts.size() < pullB && baseMLO->exp_ipart_ThreadTaskDistributor->getTasks(first_ipart, last_ipart))
				{
					for (size_t ip = first_ipart; ip <= last_ipart; ip++)
						batch_iparts.push_back(ip);
				}
				if (batch_iparts.empty())
					break;
				CTIC(timer,"oneTask");
				a2_2d::doBatch<MlOptimiserCuda>(this, batch_iparts, thread_id);
				CTOC(timer,"oneTask");
			}
			if (allocator != NULL)
				allocator->flushThreadCache();
#ifdef TIMING
			if (thread_id == 0)
				baseMLO->timer.toc(baseMLO->TIMING_ESP_THR);
#endif
			return;
		}
	}
#endif

	while (baseMLO->exp_ipart_ThreadTaskDistributor->getTasks(first_ipart, last_ipart))
	{
		CTIC(timer,"oneTask");
#if A2_COMPILED
		if ((a2::batchSize() > 1 || e2::mode() > 0 || e1::enabled()) && relion_cuda::allowsBatchedScoring(bundle->compute_capability_major) && last_ipart > first_ipart)
		{
			a2::doBlock<MlOptimiserCuda>(this, first_ipart, last_ipart, thread_id);
		}
		else
#endif
		for (long unsigned ipart = first_ipart; ipart <= last_ipart; ipart++)
		{
#ifdef TIMING
	// Only time one thread
	if (thread_id == 0)
		baseMLO->timer.tic(baseMLO->TIMING_ESP_DIFF2_A);
#endif

			AccPtrFactory ptrFactory(allocator, cudaStreamPerThread);
            accDoExpectationOneParticle<MlOptimiserCuda>(this, baseMLO->exp_my_first_part_id + ipart, thread_id, ptrFactory);

		}
		CTOC(timer,"oneTask");
	}
	if (allocator != NULL)
		allocator->flushThreadCache();

//	CTIC(cudaMLO->timer,"interParticle");
//	exit(0);

#ifdef TIMING
	// Only time one thread
	if (thread_id == 0)
		baseMLO->timer.toc(baseMLO->TIMING_ESP_THR);
#endif
}

namespace {

struct SkipAlignPreparedPart
{
	long int part_id;
	int metadata_offset;
	int optics_group;
	int group_id;
	int iclass_min;
	int iclass_max;
	RFLOAT my_pixel_size;
	RFLOAT rot, tilt, psi;
	RFLOAT xshift, yshift;
	RFLOAT old_offset_x, old_offset_y;
	RFLOAT prior_x, prior_y;
	RFLOAT highres_Xi2;
	RFLOAT raw_scale;
	RFLOAT clamped_scale;
	XFLOAT eulers_inv[6];
	SkipAlignPrepMeta prep_meta;
	MultidimArray<Complex> Fimg;
	MultidimArray<Complex> Fimg_nomask;
	MultidimArray<RFLOAT> Fctf;
	MultidimArray<RFLOAT> power_img;
};

struct SkipAlignOgCache
{
	int imgY = 0;
	int fullY = 0;
	int nr_classes = 0;
	bool do_scale = false;
	bool has_phase_corr = false;
	bool has_mtf_scale = false;
	bool has_gamma_offset = false;
	bool has_mag = false;
	double M00 = 1.0, M01 = 0.0, M10 = 0.0, M11 = 1.0;

	AccPtr<AccProjectorKernel> d_projs;
	AccPtr<SkipAlignBPParam> d_bps;
	AccPtr<XFLOAT> d_Minvsigma2;
	AccPtr<int> d_Mresol;
	AccPtr<char> d_active_class;
	AccPtr<char> d_dvp_gt3;
	AccPtr<XFLOAT> d_phase_corr_r;
	AccPtr<XFLOAT> d_phase_corr_i;
	AccPtr<XFLOAT> d_mtf_scale;
	AccPtr<double> d_gamma_offset;

	void clear()
	{
		d_projs.freeIfSet();
		d_bps.freeIfSet();
		d_Minvsigma2.freeIfSet();
		d_Mresol.freeIfSet();
		d_active_class.freeIfSet();
		d_dvp_gt3.freeIfSet();
		d_phase_corr_r.freeIfSet();
		d_phase_corr_i.freeIfSet();
		d_mtf_scale.freeIfSet();
		d_gamma_offset.freeIfSet();
		imgY = fullY = nr_classes = 0;
		do_scale = has_phase_corr = has_mtf_scale = has_gamma_offset = has_mag = false;
	}
};

struct SkipAlignChunkSlot
{
	AccPtr<XFLOAT> b_Fimg_r;
	AccPtr<XFLOAT> b_Fimg_i;
	AccPtr<XFLOAT> b_Fimg_nm_r;
	AccPtr<XFLOAT> b_Fimg_nm_i;
	AccPtr<XFLOAT> b_Fctf;
	AccPtr<XFLOAT> b_eulers;
	AccPtr<XFLOAT> b_shift_x;
	AccPtr<XFLOAT> b_shift_y;
	AccPtr<int> b_iclass_min;
	AccPtr<int> b_iclass_max;
	AccPtr<XFLOAT> b_scale_raw;
	AccPtr<XFLOAT> b_scale_clamped;
	AccPtr<double> b_diff2;
	AccPtr<XFLOAT> b_norm_weights;
	AccPtr<double> b_wsum_sigma2;
	AccPtr<double> b_norm_corr;
	AccPtr<double> b_XA;
	AccPtr<double> b_AA;

	// GPU 2D prep staging buffers
	AccPtr<XFLOAT> b_raw_in;
	AccPtr<XFLOAT> d_work_real;
	AccPtr<ACCCOMPLEX> d_work_fft;
	AccPtr<SkipAlignPrepMeta> b_prep_meta;
	AccPtr<double> b_highres_Xi2;
	AccPtr<double> b_highres_sigma2;
	AccPtr<double> b_wsum_ctf2;

	void allocate(
			CudaCustomAllocator *allocator,
			cudaStream_t stream,
			int B_max,
			int K,
			int imgSize,
			int nr_shells,
			int fullY,
			int imgY,
			size_t full_pix,
			size_t full_fft_sz,
			int full_shells,
			bool chunk_gpu_prep,
			bool do_ctf,
			bool do_scale,
			bool need_xa_aa,
			bool ctf_premultiplied)
	{
		AccPtrFactory pf(allocator, stream);
		b_Fimg_r = pf.make<XFLOAT>((size_t)B_max * (size_t)imgSize);
		b_Fimg_i = pf.make<XFLOAT>((size_t)B_max * (size_t)imgSize);
		b_Fimg_nm_r = pf.make<XFLOAT>((size_t)B_max * (size_t)imgSize);
		b_Fimg_nm_i = pf.make<XFLOAT>((size_t)B_max * (size_t)imgSize);
		b_Fctf = pf.make<XFLOAT>(do_ctf ? ((size_t)B_max * (size_t)imgSize) : (size_t)1);
		b_eulers = pf.make<XFLOAT>((size_t)B_max * 6ULL);
		b_shift_x = pf.make<XFLOAT>((size_t)B_max);
		b_shift_y = pf.make<XFLOAT>((size_t)B_max);
		b_iclass_min = pf.make<int>((size_t)B_max);
		b_iclass_max = pf.make<int>((size_t)B_max);
		b_scale_raw = pf.make<XFLOAT>(do_scale ? (size_t)B_max : (size_t)1);
		b_scale_clamped = pf.make<XFLOAT>(do_scale ? (size_t)B_max : (size_t)1);
		b_diff2 = pf.make<double>((size_t)B_max * (size_t)K);
		b_norm_weights = pf.make<XFLOAT>((size_t)B_max * (size_t)K);
		b_wsum_sigma2 = pf.make<double>((size_t)nr_shells);
		b_norm_corr = pf.make<double>((size_t)B_max);
		b_XA = pf.make<double>(need_xa_aa ? (size_t)B_max : (size_t)1);
		b_AA = pf.make<double>(need_xa_aa ? (size_t)B_max : (size_t)1);

		b_raw_in = pf.make<XFLOAT>(chunk_gpu_prep ? ((size_t)B_max * full_pix) : (size_t)1);
		d_work_real = pf.make<XFLOAT>(chunk_gpu_prep ? ((size_t)B_max * full_pix) : (size_t)1);
		d_work_fft = pf.make<ACCCOMPLEX>(chunk_gpu_prep ? ((size_t)B_max * full_fft_sz) : (size_t)1);
		b_prep_meta = pf.make<SkipAlignPrepMeta>(chunk_gpu_prep ? (size_t)B_max : (size_t)1);
		b_highres_Xi2 = pf.make<double>((chunk_gpu_prep && imgY < fullY) ? (size_t)B_max : (size_t)1);
		b_highres_sigma2 = pf.make<double>((chunk_gpu_prep && imgY < fullY) ? (size_t)full_shells : (size_t)1);
		b_wsum_ctf2 = pf.make<double>((chunk_gpu_prep && do_ctf && ctf_premultiplied) ? (size_t)nr_shells : (size_t)1);

		if (chunk_gpu_prep)
		{
			b_Fimg_r.deviceAlloc();
			b_Fimg_i.deviceAlloc();
			b_Fimg_nm_r.deviceAlloc();
			b_Fimg_nm_i.deviceAlloc();
			if (do_ctf) b_Fctf.deviceAlloc();
			b_raw_in.allAlloc();
			d_work_real.deviceAlloc();
			d_work_fft.deviceAlloc();
			b_prep_meta.allAlloc();
			DEBUG_HANDLE_ERROR(cudaMemsetAsync(d_work_real.getDevicePtr(), 0, (size_t)B_max * full_pix * sizeof(XFLOAT), stream));
			if (imgY < fullY)
			{
				b_highres_Xi2.allAlloc();
				b_highres_sigma2.allAlloc();
			}
			if (do_ctf && ctf_premultiplied)
				b_wsum_ctf2.allAlloc();
		}
		else
		{
			b_Fimg_r.allAlloc();
			b_Fimg_i.allAlloc();
			b_Fimg_nm_r.allAlloc();
			b_Fimg_nm_i.allAlloc();
			if (do_ctf) b_Fctf.allAlloc();
			b_shift_x.allAlloc();
			b_shift_y.allAlloc();
		}
		b_eulers.allAlloc();
		b_iclass_min.allAlloc();
		b_iclass_max.allAlloc();
		if (do_scale) { b_scale_raw.allAlloc(); b_scale_clamped.allAlloc(); }
		b_diff2.allAlloc();
		b_norm_weights.allAlloc();
		b_wsum_sigma2.allAlloc();
		b_norm_corr.allAlloc();
		if (need_xa_aa) { b_XA.allAlloc(); b_AA.allAlloc(); }
	}

	void clear()
	{
		b_Fimg_r.freeIfSet();
		b_Fimg_i.freeIfSet();
		b_Fimg_nm_r.freeIfSet();
		b_Fimg_nm_i.freeIfSet();
		b_Fctf.freeIfSet();
		b_eulers.freeIfSet();
		b_shift_x.freeIfSet();
		b_shift_y.freeIfSet();
		b_iclass_min.freeIfSet();
		b_iclass_max.freeIfSet();
		b_scale_raw.freeIfSet();
		b_scale_clamped.freeIfSet();
		b_diff2.freeIfSet();
		b_norm_weights.freeIfSet();
		b_wsum_sigma2.freeIfSet();
		b_norm_corr.freeIfSet();
		b_XA.freeIfSet();
		b_AA.freeIfSet();
		b_raw_in.freeIfSet();
		d_work_real.freeIfSet();
		d_work_fft.freeIfSet();
		b_prep_meta.freeIfSet();
		b_highres_Xi2.freeIfSet();
		b_highres_sigma2.freeIfSet();
		b_wsum_ctf2.freeIfSet();
	}
};

struct SkipAlignGpuCache
{
	static constexpr int kMaxSlots = 2;
	int device_id = -1;
	std::map<int, std::unique_ptr<SkipAlignOgCache> > og_caches;

	cudaStream_t streams[kMaxSlots] = {NULL, NULL};
	cudaEvent_t ev_diff2[kMaxSlots] = {NULL, NULL};
	cudaEvent_t ev_bp_done[kMaxSlots] = {NULL, NULL};
	cudaEvent_t ev_done[kMaxSlots] = {NULL, NULL};

	bool has_fft_plan[kMaxSlots] = {false, false};
	cufftHandle fft_plan[kMaxSlots] = {0, 0};
	int fft_fullY[kMaxSlots] = {0, 0};
	int fft_B[kMaxSlots] = {0, 0};
	cudaStream_t fft_stream[kMaxSlots] = {NULL, NULL};
	AccPtr<char> fft_work[kMaxSlots];

	bool ensureSlotSyncObjects(int s)
	{
		if (s < 0 || s >= kMaxSlots)
			return false;
		if (streams[s] == NULL)
		{
			if (cudaStreamCreateWithFlags(&streams[s], cudaStreamNonBlocking) != cudaSuccess)
			{
				cudaGetLastError();
				streams[s] = NULL;
				return false;
			}
		}
		if (ev_diff2[s] == NULL)
		{
			if (cudaEventCreateWithFlags(&ev_diff2[s], cudaEventDisableTiming) != cudaSuccess)
			{
				cudaGetLastError();
				ev_diff2[s] = NULL;
				return false;
			}
		}
		if (ev_bp_done[s] == NULL)
		{
			if (cudaEventCreateWithFlags(&ev_bp_done[s], cudaEventDisableTiming) != cudaSuccess)
			{
				cudaGetLastError();
				ev_bp_done[s] = NULL;
				return false;
			}
		}
		if (ev_done[s] == NULL)
		{
			if (cudaEventCreateWithFlags(&ev_done[s], cudaEventDisableTiming) != cudaSuccess)
			{
				cudaGetLastError();
				ev_done[s] = NULL;
				return false;
			}
		}
		return true;
	}

	void destroySlotSyncObjects(int s)
	{
		if (s < 0 || s >= kMaxSlots)
			return;
		if (streams[s] != NULL)
		{
			cudaStreamSynchronize(streams[s]);
			cudaStreamDestroy(streams[s]);
			streams[s] = NULL;
		}
		if (ev_diff2[s] != NULL) { cudaEventDestroy(ev_diff2[s]); ev_diff2[s] = NULL; }
		if (ev_bp_done[s] != NULL) { cudaEventDestroy(ev_bp_done[s]); ev_bp_done[s] = NULL; }
		if (ev_done[s] != NULL) { cudaEventDestroy(ev_done[s]); ev_done[s] = NULL; }
		cudaGetLastError();
	}

	void destroyFftPlan(int s)
	{
		if (s < 0 || s >= kMaxSlots)
			return;
		if (has_fft_plan[s])
		{
			if (fft_stream[s] != NULL && fft_stream[s] != cudaStreamPerThread && fft_stream[s] != cudaStreamLegacy)
				cudaStreamSynchronize(fft_stream[s]);
			else
				cudaDeviceSynchronize();
			cufftDestroy(fft_plan[s]);
			has_fft_plan[s] = false;
		}
		fft_work[s].freeIfSet();
		fft_fullY[s] = 0;
		fft_B[s] = 0;
		fft_stream[s] = NULL;
	}

	bool ensureFftPlan(
			int s,
			int fullY,
			int B_batch,
			CudaCustomAllocator *allocator,
			cudaStream_t stream,
			size_t max_ws_bytes = 0,
			size_t min_free_reserve = 0)
	{
		if (s < 0 || s >= kMaxSlots)
			return false;
		if (has_fft_plan[s] && fft_fullY[s] == fullY && fft_B[s] == B_batch)
		{
			cufftSetStream(fft_plan[s], stream);
			fft_stream[s] = stream;
			return true;
		}
		destroyFftPlan(s);

		int n[2] = {fullY, fullY};
		const int fullX = fullY / 2 + 1;
		int inembed[2] = {fullY, fullY};
		int onembed[2] = {fullY, fullX};
		size_t ws_sz = 0;
#ifdef ACC_DOUBLE_PRECISION
		const cufftType fft_type = CUFFT_D2Z;
#else
		const cufftType fft_type = CUFFT_R2C;
#endif
		if (cufftCreate(&fft_plan[s]) != CUFFT_SUCCESS)
			return false;
		has_fft_plan[s] = true;
		if (cufftSetAutoAllocation(fft_plan[s], 0) != CUFFT_SUCCESS ||
			cufftMakePlanMany(fft_plan[s], 2, n,
			                  inembed, 1, fullY * fullY,
			                  onembed, 1, fullY * fullX,
			                  fft_type, B_batch, &ws_sz) != CUFFT_SUCCESS)
		{
			destroyFftPlan(s);
			return false;
		}
		if (ws_sz > 0)
		{
			if (max_ws_bytes > 0 && ws_sz > max_ws_bytes)
			{
				destroyFftPlan(s);
				return false;
			}
			if (min_free_reserve > 0)
			{
				size_t free_b = 0, total_b = 0;
				if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < ws_sz + min_free_reserve)
				{
					cudaGetLastError();
					destroyFftPlan(s);
					return false;
				}
			}
			try
			{
				// Use cudaStreamPerThread so H8TCache never retains a SkipAlignGpuCache stream
				// handle past destroySlotSyncObjects(); destroyFftPlan() syncs fft_stream[s] first.
				AccPtrFactory pf(allocator, cudaStreamPerThread);
				fft_work[s] = pf.make<char>(ws_sz);
				fft_work[s].deviceAlloc();
			}
			catch (...)
			{
				cudaGetLastError();
				destroyFftPlan(s);
				return false;
			}
			if (cufftSetWorkArea(fft_plan[s], fft_work[s].getDevicePtr()) != CUFFT_SUCCESS)
			{
				destroyFftPlan(s);
				return false;
			}
		}
		cufftSetStream(fft_plan[s], stream);
		fft_stream[s] = stream;
		fft_fullY[s] = fullY;
		fft_B[s] = B_batch;
		return true;
	}

	~SkipAlignGpuCache()
	{
		if (device_id >= 0)
			cudaSetDevice(device_id);
		for (int s = 0; s < kMaxSlots; s++)
			destroyFftPlan(s);
		for (int s = 0; s < kMaxSlots; s++)
			destroySlotSyncObjects(s);
		og_caches.clear();
	}
};

} // anonymous namespace

void MlDeviceBundle::clearSkipAlignCache()
{
	if (skipAlignCache != NULL)
	{
		SkipAlignGpuCache *cache = static_cast<SkipAlignGpuCache *>(skipAlignCache);
		skipAlignCache = NULL;
		delete cache;
	}
}

void cudaExpectationSomeParticlesSkipAlign(MlOptimiser *baseMLO, long int my_first_part_id, long int my_last_part_id)
{
	const long int n_pool = my_last_part_id - my_first_part_id + 1;
	if (n_pool <= 0)
		return;

	const int K = baseMLO->mymodel.nr_classes;
	const bool ref_is_3d = (baseMLO->mymodel.ref_dim == 3);
	const bool do_ctf = baseMLO->do_ctf_correction;
	const bool apply_ctf_to_ref = do_ctf && baseMLO->refs_are_ctf_corrected;
	const bool do_scale = baseMLO->do_scale_correction;
	const bool do_pps = baseMLO->shouldUpdatePerParticleScale();
	const bool need_xa_aa = do_scale || do_pps;
	const bool do_norm = baseMLO->do_norm_correction;
	const int n_gpus = (int)baseMLO->accDataBundles.size();

	// Fast GPU batched 2D FFT + softMask + CTF prep path when zero-masked, non-padded CTF, and no rec_img
	const bool use_gpu_2d_prep = (baseMLO->do_zero_mask
	                           && !baseMLO->do_ctf_padding
	                           && !(baseMLO->has_converged && baseMLO->do_use_reconstruct_images)
	                           && !baseMLO->do_helical_refine
	                           && baseMLO->mymodel.nr_bodies == 1
	                           && !baseMLO->mydata.is_tomo
	                           && baseMLO->mymodel.data_dim == 2
	                           && !baseMLO->do_focused_subtract
	                           && !baseMLO->do_focused_center_pivot
	                           && std::getenv("RELION_NO_GPU_SKIP_ALIGN_PREP") == NULL);

	// 1. Prepare per-particle descriptors (fast metadata-only on GPU-prep path, or full CPU FFT/CTF fallback)
	std::vector<SkipAlignPreparedPart> prepared((size_t)n_pool);
	const int n_prep_threads = std::max(1, baseMLO->nr_threads);

	#pragma omp parallel for schedule(dynamic, 4) num_threads(n_prep_threads)
	for (long int p = 0; p < n_pool; p++)
	{
		if (baseMLO->threadException != NULL)
			continue;

		try
		{
			const long int part_id_sorted = my_first_part_id + p;
			const long int part_id = baseMLO->mydata.sorted_idx[part_id_sorted];
			const int og = baseMLO->mydata.getOpticsGroup(part_id);
			const int group_id = baseMLO->mydata.getGroupId(part_id);
			const RFLOAT my_pixel_size = baseMLO->mydata.getImagePixelSize(part_id);

			std::vector<int> dummy_dir, dummy_psi;
			std::vector<RFLOAT> dummy_dprior, dummy_pprior;

			int iclass_min = 0;
			int iclass_max = K - 1;
			if (baseMLO->do_generate_seeds)
			{
				if (baseMLO->do_firstiter_cc && baseMLO->iter == 1)
				{
					iclass_min = iclass_max = 0;
				}
				else if ((baseMLO->do_firstiter_cc && baseMLO->iter == 2) ||
				         (!baseMLO->do_firstiter_cc && baseMLO->iter == 1))
				{
					if ((size_t)p >= baseMLO->exp_random_class_some_particles.size())
						REPORT_ERROR("BUG: cudaExpectationSomeParticlesSkipAlign idx>=random_class_some_particles.size()");
					iclass_min = iclass_max = baseMLO->exp_random_class_some_particles[(size_t)p];
				}
			}

			std::vector<RFLOAT> oversampled_rot, oversampled_tilt, oversampled_psi;
			baseMLO->sampling.getOrientations(
					p, p, 0, oversampled_rot, oversampled_tilt, oversampled_psi,
					dummy_dir, dummy_dprior, dummy_psi, dummy_pprior);

			std::vector<RFLOAT> tx_vec, ty_vec, tz_vec;
			baseMLO->sampling.getTranslationsInPixel(
					p, 0, my_pixel_size, tx_vec, ty_vec, tz_vec, false);

			Matrix2D<RFLOAT> A;
			Euler_angles2matrix(oversampled_rot[0], oversampled_tilt[0], oversampled_psi[0], A, false);
			A = baseMLO->mydata.obsModel.applyAnisoMag(A, og);
			A = baseMLO->mydata.obsModel.applyScaleDifference(A, og, baseMLO->mymodel.ori_size, baseMLO->mymodel.pixel_size);
			Matrix2D<RFLOAT> Ainv = A.inv();

			SkipAlignPreparedPart &dst = prepared[(size_t)p];
			dst.part_id = part_id;
			dst.metadata_offset = (int)p;
			dst.optics_group = og;
			dst.group_id = group_id;
			dst.iclass_min = iclass_min;
			dst.iclass_max = iclass_max;
			dst.my_pixel_size = my_pixel_size;
			dst.rot = oversampled_rot[0];
			dst.tilt = oversampled_tilt[0];
			dst.psi = oversampled_psi[0];
			dst.xshift = tx_vec[0];
			dst.yshift = ty_vec[0];
			dst.raw_scale = 1.;
			dst.clamped_scale = 1.;
			dst.eulers_inv[0] = (XFLOAT)Ainv(0, 0);
			dst.eulers_inv[1] = (XFLOAT)Ainv(0, 1);
			dst.eulers_inv[2] = (XFLOAT)Ainv(1, 0);
			dst.eulers_inv[3] = (XFLOAT)Ainv(1, 1);
			dst.eulers_inv[4] = (XFLOAT)Ainv(2, 0);
			dst.eulers_inv[5] = (XFLOAT)Ainv(2, 1);

			if (use_gpu_2d_prep)
			{
				if (baseMLO->do_split_random_halves)
				{
					int halfset = (int)DIRECT_A2D_ELEM(baseMLO->exp_metadata, p, METADATA_NR_SIGN);
					if (halfset != baseMLO->my_halfset)
						REPORT_ERROR("BUG! Mixing gold-standard separation!!!!");
				}
				const RFLOAT raw_off_x = DIRECT_A2D_ELEM(baseMLO->exp_metadata, p, METADATA_XOFF);
				const RFLOAT raw_off_y = DIRECT_A2D_ELEM(baseMLO->exp_metadata, p, METADATA_YOFF);
				const int shift_dx = ROUND(raw_off_x);
				const int shift_dy = ROUND(raw_off_y);
				RFLOAT prior_x = DIRECT_A2D_ELEM(baseMLO->exp_metadata, p, METADATA_XOFF_PRIOR);
				RFLOAT prior_y = DIRECT_A2D_ELEM(baseMLO->exp_metadata, p, METADATA_YOFF_PRIOR);
				if (prior_x > 998.99 && prior_x < 999.01) prior_x = 0.;
				if (prior_y > 998.99 && prior_y < 999.01) prior_y = 0.;

				dst.old_offset_x = (RFLOAT)shift_dx;
				dst.old_offset_y = (RFLOAT)shift_dy;
				dst.prior_x = prior_x;
				dst.prior_y = prior_y;
				dst.highres_Xi2 = 0.;

				const RFLOAT normcorr = DIRECT_A2D_ELEM(baseMLO->exp_metadata, p, METADATA_NORM);
				SkipAlignPrepMeta &pm = dst.prep_meta;
				pm.shift_dx = shift_dx;
				pm.shift_dy = shift_dy;
				pm.norm_scale = do_norm ? (XFLOAT)(baseMLO->mymodel.avg_norm_correction / normcorr) : (XFLOAT)1.0;
				const double full_dim = (double)baseMLO->image_full_size[og];
				pm.frac_tx = (XFLOAT)(-dst.xshift / full_dim);
				pm.frac_ty = (XFLOAT)(-dst.yshift / full_dim);
				pm.ctf2_group_scale = (double)XMIPP_MAX(0.001, baseMLO->mymodel.scale_correction[group_id]);

				if (do_ctf)
				{
					CTF ctf;
					ctf.setValuesByGroup(
						&baseMLO->mydata.obsModel, og,
						DIRECT_A2D_ELEM(baseMLO->exp_metadata, p, METADATA_CTF_DEFOCUS_U),
						DIRECT_A2D_ELEM(baseMLO->exp_metadata, p, METADATA_CTF_DEFOCUS_V),
						DIRECT_A2D_ELEM(baseMLO->exp_metadata, p, METADATA_CTF_DEFOCUS_ANGLE),
						DIRECT_A2D_ELEM(baseMLO->exp_metadata, p, METADATA_CTF_BFACTOR),
						DIRECT_A2D_ELEM(baseMLO->exp_metadata, p, METADATA_CTF_KFACTOR),
						DIRECT_A2D_ELEM(baseMLO->exp_metadata, p, METADATA_CTF_PHASE_SHIFT),
						-1.);
					pm.K1_Axx = (double)ctf.getK1() * (double)ctf.getAxx();
					pm.K1_2Axy = (double)ctf.getK1() * 2.0 * (double)ctf.getAxy();
					pm.K1_Ayy = (double)ctf.getK1() * (double)ctf.getAyy();
					pm.K2 = (double)ctf.getK2();
					pm.gamma_const = -(double)ctf.getK5() - (double)ctf.getK3();
					pm.K4 = (double)ctf.getK4();
					pm.ctf_scale = (double)ctf.scale;
				}
				else
				{
					pm.K1_Axx = pm.K1_2Axy = pm.K1_Ayy = pm.K2 = pm.gamma_const = pm.K4 = 0.0;
					pm.ctf_scale = 1.0;
				}
			}
			else
			{
				std::vector<MultidimArray<Complex> > exp_Fimg(1), exp_Fimg_nomask(1);
				std::vector<MultidimArray<RFLOAT> > exp_Fctf(1), exp_power_imgs(1);
				std::vector<RFLOAT> exp_highres_Xi2_img(1, 0.);
				Matrix1D<RFLOAT> exp_old_offset, exp_prior;
				MultidimArray<RFLOAT> exp_STMulti;

				baseMLO->getFourierTransformsAndCtfs(
						part_id, 0, (int)p,
						exp_Fimg, exp_Fimg_nomask, exp_Fctf,
						exp_old_offset, exp_prior, exp_power_imgs, exp_highres_Xi2_img,
						dummy_dir, dummy_psi, dummy_dprior, dummy_pprior, exp_STMulti);

				dst.old_offset_x = XX(exp_old_offset);
				dst.old_offset_y = YY(exp_old_offset);
				dst.prior_x = XX(exp_prior);
				dst.prior_y = YY(exp_prior);
				dst.highres_Xi2 = exp_highres_Xi2_img[0];
				dst.Fimg = std::move(exp_Fimg[0]);
				dst.Fimg_nomask = std::move(exp_Fimg_nomask[0]);
				dst.Fctf = std::move(exp_Fctf[0]);
				dst.power_img = std::move(exp_power_imgs[0]);
			}
		}
		catch (RelionError XE)
		{
			#pragma omp critical(SkipAlign_global)
			{
				if (baseMLO->threadException == NULL)
				{
					RelionError *gE = new RelionError(XE.msg, XE.file, XE.line);
					gE->msg = XE.msg;
					baseMLO->threadException = gE;
				}
			}
		}
		catch (const std::exception &e)
		{
			#pragma omp critical(SkipAlign_global)
			{
				if (baseMLO->threadException == NULL)
				{
					RelionError *gE = new RelionError(std::string(e.what()), __FILE__, __LINE__);
					baseMLO->threadException = gE;
				}
			}
		}
	}

	if (baseMLO->threadException != NULL)
		return;

	// 2. Validate scale_correction clamping rules (exact CPU semantics) and partition pool by optics_group
	std::map<int, std::vector<int> > og_groups;
	std::vector<bool> warned_small_scale(baseMLO->mymodel.nr_groups, false);
	for (long int p = 0; p < n_pool; p++)
	{
		SkipAlignPreparedPart &part = prepared[(size_t)p];
		if (do_scale)
		{
			const RFLOAT sc = baseMLO->mymodel.scale_correction[part.group_id];
			part.raw_scale = sc;
			if (sc > 10000.)
			{
				std::cerr << " rlnMicrographScaleCorrection= " << sc << " group= " << part.group_id + 1 << std::endl;
				REPORT_ERROR("ERROR: rlnMicrographScaleCorrection is very high. Did you normalize your data?");
			}
			else if (sc < 0.001)
			{
				if (!warned_small_scale[part.group_id])
				{
					std::cout << " WARNING: ignoring group " << part.group_id + 1 << " with very small or negative scale (" << sc
					          << "); Use larger groups for more stable scale estimates." << std::endl;
					warned_small_scale[part.group_id] = true;
				}
				part.clamped_scale = 0.001;
			}
			else
			{
				part.clamped_scale = sc;
			}
		}
		og_groups[part.optics_group].push_back((int)p);
	}

	// Offset prior constants (exact match with convertAllSquaredDifferencesToWeights)
	RFLOAT my_sigma2_offset_x, my_sigma2_offset_y;
	if (baseMLO->offset_range_x > 0.)
	{
		my_sigma2_offset_x = (baseMLO->offset_range_x * baseMLO->offset_range_x) / 9.;
		my_sigma2_offset_y = (baseMLO->offset_range_y * baseMLO->offset_range_y) / 9.;
	}
	else
	{
		my_sigma2_offset_x = my_sigma2_offset_y = baseMLO->mymodel.sigma2_offset;
	}
	const RFLOAT my_offset_norm = 2. * PI * sqrt(my_sigma2_offset_x) * sqrt(my_sigma2_offset_y);

	// 3. Process each optics_group partition on GPU(s)
	for (auto &kv : og_groups)
	{
		const int og = kv.first;
		const std::vector<int> &indices = kv.second;
		const int og_n = (int)indices.size();
		if (og_n == 0)
			continue;

		const int imgY = baseMLO->image_current_size[og];
		const int imgX = imgY / 2 + 1;
		const int imgSize = imgX * imgY;
		const int nr_shells = imgX;
		const int fullY = baseMLO->image_full_size[og];
		const XFLOAT inv_neg_fullY = (XFLOAT)(-1.0 / (double)fullY);
		const int fullX = fullY / 2 + 1;
		const int full_shells = fullX;
		const int my_image_size = baseMLO->mydata.getOpticsImageSize(og);
		const RFLOAT my_pixel_size = baseMLO->mydata.getOpticsPixelSize(og);
		const RFLOAT remap_image_sizes = (baseMLO->mymodel.ori_size * baseMLO->mymodel.pixel_size) / (my_image_size * my_pixel_size);
		const bool ctf_premultiplied = baseMLO->mydata.obsModel.getCtfPremultiplied(og);
		const XFLOAT dc_invsigma2 = (XFLOAT)(1.0 / (baseMLO->sigma2_fudge * DIRECT_A1D_ELEM(baseMLO->mymodel.sigma2_noise[og], 0)));
		const double mask_radius = (double)baseMLO->particle_diameter / (2.0 * (double)my_pixel_size);
		const double mask_cosine_width = (double)baseMLO->width_mask_edge;
		const double inv_xs = 1.0 / ((double)fullY * (double)my_pixel_size);
		const double inv_ys = inv_xs;

		// Precompute logsigma2 for this optics group
		RFLOAT logsigma2_og = 0.;
		if (og < (int)baseMLO->cached_logsigma2_per_image.size())
		{
			logsigma2_og = baseMLO->cached_logsigma2_per_image[og];
		}
		else
		{
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(baseMLO->Mresol_fine[og])
			{
				const int ires = DIRECT_MULTIDIM_ELEM(baseMLO->Mresol_fine[og], n);
				const int ires_remapped = ROUND(remap_image_sizes * ires);
				if (ires > 0 && ires_remapped < XSIZE(baseMLO->mymodel.sigma2_noise[og]))
					logsigma2_og += log(2. * PI * DIRECT_A1D_ELEM(baseMLO->mymodel.sigma2_noise[og], ires_remapped));
			}
		}

		const int *mresol_src = baseMLO->Mresol_fine[og].data;
		std::vector<char> h_active_class((size_t)K, (char)0);
		for (int c = 0; c < K; c++)
			h_active_class[c] = (baseMLO->mymodel.pdf_class[c] > 0.) ? (char)1 : (char)0;

		// Ensure per-OG obsModel host tables are initialized outside parallel GPU threads (if needed)
		const bool og_has_phase = use_gpu_2d_prep && baseMLO->mydata.obsModel.hasOddZernikeForGroup(og);
		const bool og_has_mtf = use_gpu_2d_prep && baseMLO->mydata.obsModel.hasMtfForGroup(og);
		const bool og_has_gamma = use_gpu_2d_prep && do_ctf && baseMLO->mydata.obsModel.hasEvenZernike;
		const bool og_has_mag = use_gpu_2d_prep && do_ctf && baseMLO->mydata.obsModel.hasMagMatrices;

		const int active_gpus = std::min(n_gpus, og_n);

		#pragma omp parallel for num_threads(active_gpus) if(active_gpus > 1)
		for (int g = 0; g < active_gpus; g++)
		{
			if (baseMLO->threadException != NULL)
				continue;

			MlDeviceBundle *bundle = NULL;
			try
			{
				const int g_begin = (int)(((long int)og_n * g) / active_gpus);
				const int g_end = (int)(((long int)og_n * (g + 1)) / active_gpus);
				const int g_count = g_end - g_begin;
				if (g_count <= 0)
					continue;

				bundle = (MlDeviceBundle*)baseMLO->accDataBundles[g];
				HANDLE_ERROR(cudaSetDevice(bundle->device_id));
				cudaStream_t stream = cudaStreamPerThread;
				AccPtrFactory ptrFactory(bundle->allocator, stream);

				// Lazily create & populate per-iteration per-OG GPU cache on bundle
				if (bundle->skipAlignCache == NULL)
				{
					SkipAlignGpuCache *c = new SkipAlignGpuCache();
					c->device_id = bundle->device_id;
					bundle->skipAlignCache = static_cast<void *>(c);
				}
				SkipAlignGpuCache *gpu_cache = static_cast<SkipAlignGpuCache *>(bundle->skipAlignCache);
				auto &og_cache_ptr = gpu_cache->og_caches[og];
				if (!og_cache_ptr)
					og_cache_ptr.reset(new SkipAlignOgCache());
				SkipAlignOgCache &og_cache = *og_cache_ptr;

				if (og_cache.imgY != imgY || og_cache.fullY != fullY || og_cache.nr_classes != K || og_cache.do_scale != need_xa_aa)
				{
					og_cache.clear();
					og_cache.imgY = imgY;
					og_cache.fullY = fullY;
					og_cache.nr_classes = K;
					og_cache.do_scale = need_xa_aa;

					og_cache.d_projs = ptrFactory.make<AccProjectorKernel>((size_t)K);
					og_cache.d_bps = ptrFactory.make<SkipAlignBPParam>((size_t)K);
					og_cache.d_projs.allAlloc();
					og_cache.d_bps.allAlloc();
					for (int c = 0; c < K; c++)
					{
						og_cache.d_projs[c] = AccProjectorKernel::makeKernel(bundle->projectors[c], imgX, imgY, 1, baseMLO->mymodel.PPref[c].r_max);
						const AccBackprojector &bp = bundle->backprojectors[c];
						SkipAlignBPParam pbp;
						pbp.d_mdlReal = bp.d_mdlReal;
						pbp.d_mdlImag = bp.d_mdlImag;
						pbp.d_mdlWeight = bp.d_mdlWeight;
#ifndef ACC_DOUBLE_PRECISION
						pbp.d_compactPlanes = bp.d_compactPlanes;
#endif
						pbp.mdlX = bp.mdlX;
						pbp.mdlY = bp.mdlY;
						pbp.mdlZ = bp.mdlZ;
						pbp.mdlInitY = bp.mdlInitY;
						pbp.mdlInitZ = bp.mdlInitZ;
						const int bp_rmax = (int)ROUND((RFLOAT)bp.maxR * (RFLOAT)bp.padding_factor);
						pbp.maxR2_vol = bp_rmax * bp_rmax;
						const XFLOAT proj_pf = (og_cache.d_projs[c].padding_factor != (XFLOAT)0) ? og_cache.d_projs[c].padding_factor : (XFLOAT)1;
						pbp.pad_ratio = bp.padding_factor / proj_pf;
						og_cache.d_bps[c] = pbp;
					}
					og_cache.d_projs.cpToDevice();
					og_cache.d_bps.cpToDevice();

					og_cache.d_Minvsigma2 = ptrFactory.make<XFLOAT>((size_t)imgSize);
					og_cache.d_Mresol = ptrFactory.make<int>((size_t)imgSize);
					og_cache.d_active_class = ptrFactory.make<char>((size_t)K);
					og_cache.d_Minvsigma2.allAlloc();
					og_cache.d_Mresol.allAlloc();
					og_cache.d_active_class.allAlloc();
					const int sig_sz = XSIZE(baseMLO->mymodel.sigma2_noise[og]);
					for (int n = 0; n < imgSize; n++)
					{
						const int ires = mresol_src[n];
						og_cache.d_Mresol[n] = ires;
						const int ires_remapped = ROUND(remap_image_sizes * ires);
						if (ires > 0 && ires_remapped < sig_sz)
							og_cache.d_Minvsigma2[n] = (XFLOAT)(1.0 / (baseMLO->sigma2_fudge * DIRECT_A1D_ELEM(baseMLO->mymodel.sigma2_noise[og], ires_remapped)));
						else
							og_cache.d_Minvsigma2[n] = (XFLOAT)0;
					}
					for (int c = 0; c < K; c++)
						og_cache.d_active_class[c] = h_active_class[c];
					og_cache.d_Minvsigma2.cpToDevice();
					og_cache.d_Mresol.cpToDevice();
					og_cache.d_active_class.cpToDevice();

					if (need_xa_aa)
					{
						og_cache.d_dvp_gt3 = ptrFactory.make<char>((size_t)K * (size_t)nr_shells);
						og_cache.d_dvp_gt3.allAlloc();
						memset(og_cache.d_dvp_gt3.getHostPtr(), 0, (size_t)K * (size_t)nr_shells * sizeof(char));
						for (int c = 0; c < K; c++)
						{
							const int dvp_sz = XSIZE(baseMLO->mymodel.data_vs_prior_class[c]);
							for (int s = 0; s < nr_shells && s < dvp_sz; s++)
							{
								if (DIRECT_A1D_ELEM(baseMLO->mymodel.data_vs_prior_class[c], s) > 3.)
									og_cache.d_dvp_gt3[(size_t)c * (size_t)nr_shells + (size_t)s] = (char)1;
							}
						}
						og_cache.d_dvp_gt3.cpToDevice();
					}

					// Per-OG aberration / MTF / gammaOffset / magMatrix tables for GPU 2D prep
					og_cache.has_phase_corr = og_has_phase;
					if (og_has_phase)
					{
						const BufferedImage<Complex> &corr = baseMLO->mydata.obsModel.getPhaseCorrection(og, imgY);
						og_cache.d_phase_corr_r = ptrFactory.make<XFLOAT>((size_t)imgSize);
						og_cache.d_phase_corr_i = ptrFactory.make<XFLOAT>((size_t)imgSize);
						og_cache.d_phase_corr_r.allAlloc();
						og_cache.d_phase_corr_i.allAlloc();
						for (int y = 0; y < imgY; y++)
						for (int x = 0; x < imgX; x++)
						{
							const Complex cv = corr(x, y);
							og_cache.d_phase_corr_r[y * imgX + x] = (XFLOAT)cv.real;
							og_cache.d_phase_corr_i[y * imgX + x] = (XFLOAT)(-cv.imag); // conjugated for demodulatePhase
						}
						og_cache.d_phase_corr_r.cpToDevice();
						og_cache.d_phase_corr_i.cpToDevice();
					}

					og_cache.has_mtf_scale = og_has_mtf;
					if (og_has_mtf)
					{
						const BufferedImage<RFLOAT> &mtf = baseMLO->mydata.obsModel.getMtfImage(og, imgY);
						const BufferedImage<RFLOAT> &avgmtf = baseMLO->mydata.obsModel.getAverageMtfImage(imgY);
						og_cache.d_mtf_scale = ptrFactory.make<XFLOAT>((size_t)imgSize);
						og_cache.d_mtf_scale.allAlloc();
						for (int y = 0; y < imgY; y++)
						for (int x = 0; x < imgX; x++)
						{
							const RFLOAT m = mtf(x, y);
							og_cache.d_mtf_scale[y * imgX + x] = (m > 0.) ? (XFLOAT)(avgmtf(x, y) / m) : (XFLOAT)1.0;
						}
						og_cache.d_mtf_scale.cpToDevice();
					}

					og_cache.has_gamma_offset = og_has_gamma;
					if (og_has_gamma)
					{
						const BufferedImage<RFLOAT> &goff = baseMLO->mydata.obsModel.getGammaOffset(og, fullY);
						og_cache.d_gamma_offset = ptrFactory.make<double>((size_t)imgSize);
						og_cache.d_gamma_offset.allAlloc();
						const int half_y = imgY / 2;
						for (int y1 = 0; y1 < imgY; y1++)
						{
							const int y0 = (y1 <= half_y) ? y1 : ((int)goff.ydim + y1 - imgY);
							for (int x1 = 0; x1 < imgX; x1++)
								og_cache.d_gamma_offset[y1 * imgX + x1] = (double)goff(x1, y0);
						}
						og_cache.d_gamma_offset.cpToDevice();
					}

					og_cache.has_mag = og_has_mag;
					if (og_has_mag)
					{
						const Matrix2D<RFLOAT> &M = baseMLO->mydata.obsModel.getMagMatrix(og);
						og_cache.M00 = (double)M(0, 0); og_cache.M01 = (double)M(0, 1);
						og_cache.M10 = (double)M(1, 0); og_cache.M11 = (double)M(1, 1);
					}
					// Ensure all per-OG read-only tables finish H2D before non-blocking slot streams read them
					DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream));
				}

				// Choose sub-batch size capped at 64 particles and bounded GPU staging memory
				// (<= 128 MiB per slot when double-buffered; cleanly falls back to 1 slot if VRAM is tight)
				const int dbuf_mode = skipAlignDbufMode();
				static std::atomic<int> dbuf_verify_ctr(0);
				const size_t full_pix = (size_t)fullY * (size_t)fullY;
				const size_t full_fft_sz = (size_t)fullY * (size_t)fullX;
				const size_t bytes_per_part = (size_t)imgSize * sizeof(XFLOAT) * (do_ctf ? 5ULL : 4ULL)
				                            + (use_gpu_2d_prep ? (full_pix * sizeof(XFLOAT) * 2ULL + full_fft_sz * sizeof(ACCCOMPLEX)) : 0ULL)
				                            + (size_t)K * 16ULL + 512ULL;
				const size_t slot_cap_bytes = (dbuf_mode >= 1) ? (128ULL * 1024ULL * 1024ULL) : (256ULL * 1024ULL * 1024ULL);
				int B_max = std::min(g_count, std::min(64, std::max(1, (int)(slot_cap_bytes / std::max<size_t>(1, bytes_per_part)))));
				if (dbuf_mode == 2 && g_count >= 2 && B_max >= g_count &&
				    dbuf_verify_ctr.load(std::memory_order_relaxed) < 2)
				{
					B_max = std::max(1, g_count / 2);
				}

				const int num_chunks = (g_count + B_max - 1) / B_max;
				const bool chunk_gpu_prep = use_gpu_2d_prep;
				const size_t reserve_vram = std::max<size_t>(256ULL * 1024ULL * 1024ULL, baseMLO->requested_free_gpu_memory);
				const size_t est_slot_bytes = (size_t)B_max * bytes_per_part
				                            + (chunk_gpu_prep ? ((size_t)B_max * full_fft_sz * sizeof(ACCCOMPLEX)) : 0ULL);

				int num_slots = (dbuf_mode >= 1 && num_chunks >= 2) ? 2 : 1;
				if (num_slots == 2)
				{
					size_t free_mem = 0, total_mem = 0;
					if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess ||
					    free_mem < 2ULL * est_slot_bytes + reserve_vram)
					{
						cudaGetLastError();
						num_slots = 1;
					}
				}

				if (!gpu_cache->ensureSlotSyncObjects(0))
					REPORT_ERROR("ERROR: Failed to create CUDA stream/events for GPU --skip_align.");
				if (num_slots == 2 && !gpu_cache->ensureSlotSyncObjects(1))
					num_slots = 1;

				cudaStream_t slot_streams[2] = { gpu_cache->streams[0], (num_slots == 2) ? gpu_cache->streams[1] : NULL };

				// Ensure batched 2D cuFFT plan(s) when using GPU 2D prep
				if (chunk_gpu_prep)
				{
					if (!gpu_cache->ensureFftPlan(0, fullY, B_max, bundle->allocator, slot_streams[0]))
						REPORT_ERROR("ERROR: Failed to initialize cuFFT 2D plan for GPU --skip_align prep.");
					if (num_slots == 2)
					{
						if (!gpu_cache->ensureFftPlan(1, fullY, B_max, bundle->allocator, slot_streams[1],
						                              128ULL * 1024ULL * 1024ULL, reserve_vram))
						{
							num_slots = 1;
							slot_streams[1] = NULL;
						}
					}
				}

				// Per-GPU-thread host accumulators
				std::vector<RFLOAT> thr_wsum_sigma2_noise((size_t)full_shells, 0.);
				std::vector<RFLOAT> thr_wsum_ctf2((size_t)full_shells, 0.);
				std::vector<RFLOAT> thr_wsum_pdf_class((size_t)K, 0.);
				std::vector<RFLOAT> thr_wsum_prior_offsetx_class(ref_is_3d ? (size_t)0 : (size_t)K, 0.);
				std::vector<RFLOAT> thr_wsum_prior_offsety_class(ref_is_3d ? (size_t)0 : (size_t)K, 0.);
				std::map<int, RFLOAT> thr_group_XA, thr_group_AA;
				RFLOAT thr_sumw_group = 0.;
				RFLOAT thr_wsum_sigma2_offset = 0.;
				RFLOAT thr_avg_norm_correction = 0.;
				RFLOAT thr_sum_dLL = 0.;
				RFLOAT thr_sum_Pmax = 0.;

				// Flush H8TCache on this thread AFTER slots[0..1] destructors return their AccPtrs
				// so no cached allocator entry retains a SkipAlignGpuCache stream past stream destruction.
				struct AllocFlushGuard
				{
					CudaCustomAllocator *alloc;
					~AllocFlushGuard()
					{
						if (alloc != NULL) alloc->syncReadyEvents();
					}
				} alloc_flush_guard{ bundle->allocator };

				// Allocate 1 or 2 alternating chunk staging slots (with clean VRAM fallback to 1 slot)
				SkipAlignChunkSlot slots[2];
				slots[0].allocate(
						bundle->allocator, slot_streams[0],
						B_max, K, imgSize, nr_shells, fullY, imgY, full_pix, full_fft_sz, full_shells,
						chunk_gpu_prep, do_ctf, do_scale, need_xa_aa, ctf_premultiplied);
				if (num_slots == 2)
				{
					try
					{
						slots[1].allocate(
								bundle->allocator, slot_streams[1],
								B_max, K, imgSize, nr_shells, fullY, imgY, full_pix, full_fft_sz, full_shells,
								chunk_gpu_prep, do_ctf, do_scale, need_xa_aa, ctf_premultiplied);
					}
					catch (...)
					{
						cudaGetLastError();
						slots[1].clear();
						gpu_cache->destroyFftPlan(1);
						num_slots = 1;
						slot_streams[1] = NULL;
					}
				}

				// Guarantee streams synchronize before slot AccPtr destructors run on any normal/exception exit
				struct SlotStreamSyncGuard
				{
					cudaStream_t s0, s1;
					~SlotStreamSyncGuard()
					{
						if (s0 != NULL) cudaStreamSynchronize(s0);
						if (s1 != NULL) cudaStreamSynchronize(s1);
						cudaGetLastError();
					}
				} slot_sync_guard{ slot_streams[0], (num_slots == 2) ? slot_streams[1] : NULL };

				std::vector<double> weights_buf((size_t)K);
				std::vector<double> pdf_offset_buf(ref_is_3d ? (size_t)0 : (size_t)K, 0.);
				std::vector<double> sorted_weights;
				sorted_weights.reserve((size_t)K);

				const bool do_dbuf_verify = (dbuf_mode == 2 && num_slots == 2 && num_chunks >= 2 &&
				                             dbuf_verify_ctr.fetch_add(1, std::memory_order_relaxed) < 2);
				struct DbufChunkSnapshot
				{
					int B = 0;
					std::vector<double> diff2;
					std::vector<XFLOAT> norm_weights;
					std::vector<double> wsum_sigma2;
					std::vector<double> norm_corr;
					std::vector<double> XA;
					std::vector<double> AA;
					std::vector<double> highres_Xi2;
					std::vector<double> highres_sigma2;
					std::vector<double> wsum_ctf2;
					std::vector<XFLOAT> Fimg_nm_r;
					std::vector<XFLOAT> Fimg_nm_i;
				};
				DbufChunkSnapshot dbuf_snaps[2];

				auto launchPhaseA = [&](int chunk_idx, int s)
				{
					const int chunk_start = chunk_idx * B_max;
					const int B = std::min(B_max, g_count - chunk_start);
					const size_t chunk_pix = (size_t)B * (size_t)imgSize;
					SkipAlignChunkSlot &slot = slots[s];
					cudaStream_t st = slot_streams[s];

					const int pack_threads = (active_gpus == 1 && B >= 4 && baseMLO->nr_threads > 1)
							? std::min(baseMLO->nr_threads, B) : 1;

					if (chunk_gpu_prep)
					{
						// Pack raw 2D images + compact prep metadata into pinned buffers
						#pragma omp parallel for schedule(static) num_threads(pack_threads) if(pack_threads > 1)
						for (int b = 0; b < B; b++)
						{
							const SkipAlignPreparedPart &part = prepared[(size_t)indices[(size_t)(g_begin + chunk_start + b)]];
							XFLOAT *dst_img = slot.b_raw_in.getHostPtr() + (size_t)b * full_pix;
							if (baseMLO->do_parallel_disc_io)
							{
								if (baseMLO->do_preread_images)
								{
									const float *src_f = baseMLO->mydata.particles[part.part_id].img.data;
#ifndef ACC_DOUBLE_PRECISION
									memcpy(dst_img, src_f, full_pix * sizeof(float));
#else
									for (size_t px = 0; px < full_pix; px++)
										dst_img[px] = (XFLOAT)src_f[px];
#endif
								}
								else
								{
									const RFLOAT *src_r = baseMLO->exp_imgs[part.metadata_offset].data;
									for (size_t px = 0; px < full_pix; px++)
										dst_img[px] = (XFLOAT)src_r[px];
								}
							}
							else
							{
								const RFLOAT *src_r = &DIRECT_A3D_ELEM(baseMLO->exp_imagedata, part.metadata_offset, 0, 0);
								for (size_t px = 0; px < full_pix; px++)
									dst_img[px] = (XFLOAT)src_r[px];
							}

							slot.b_prep_meta[b] = part.prep_meta;
							XFLOAT *eu = slot.b_eulers.getHostPtr() + (size_t)b * 6ULL;
							for (int k = 0; k < 6; k++)
								eu[k] = part.eulers_inv[k];
							slot.b_iclass_min[b] = part.iclass_min;
							slot.b_iclass_max[b] = part.iclass_max;
							if (do_scale)
							{
								slot.b_scale_raw[b] = (XFLOAT)part.raw_scale;
								slot.b_scale_clamped[b] = (XFLOAT)part.clamped_scale;
							}
						}

						// Async H2D uploads on slot stream st
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_raw_in.getDevicePtr(), slot.b_raw_in.getHostPtr(), (size_t)B * full_pix * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_prep_meta.getDevicePtr(), slot.b_prep_meta.getHostPtr(), (size_t)B * sizeof(SkipAlignPrepMeta), cudaMemcpyHostToDevice, st));
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_eulers.getDevicePtr(), slot.b_eulers.getHostPtr(), (size_t)B * 6ULL * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_iclass_min.getDevicePtr(), slot.b_iclass_min.getHostPtr(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice, st));
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_iclass_max.getDevicePtr(), slot.b_iclass_max.getHostPtr(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice, st));
						if (do_scale)
						{
							DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_scale_raw.getDevicePtr(), slot.b_scale_raw.getHostPtr(), (size_t)B * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
							DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_scale_clamped.getDevicePtr(), slot.b_scale_clamped.getHostPtr(), (size_t)B * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
						}

						// Step 1: norm_correction + integer translation
						dim3 sn_grid((unsigned)((full_pix + 255ULL) / 256ULL), (unsigned)B);
						cuda_kernel_skip_align_shift_norm_2d<<<sn_grid, 256, 0, st>>>(
							slot.b_raw_in.getDevicePtr(), slot.d_work_real.getDevicePtr(), slot.b_prep_meta.getDevicePtr(), fullY);
						LAUNCH_HANDLE_ERROR(cudaGetLastError());

						// Step 2: Batched 2D R2C/D2Z FFT #1 (unmasked)
#ifdef ACC_DOUBLE_PRECISION
						if (cufftExecD2Z(gpu_cache->fft_plan[s], (cufftDoubleReal*)slot.d_work_real.getDevicePtr(), (cufftDoubleComplex*)slot.d_work_fft.getDevicePtr()) != CUFFT_SUCCESS)
							REPORT_ERROR("ERROR: cufftExecD2Z #1 failed in GPU --skip_align prep.");
#else
						if (cufftExecR2C(gpu_cache->fft_plan[s], (cufftReal*)slot.d_work_real.getDevicePtr(), (cufftComplex*)slot.d_work_fft.getDevicePtr()) != CUFFT_SUCCESS)
							REPORT_ERROR("ERROR: cufftExecR2C #1 failed in GPU --skip_align prep.");
#endif

						// Step 3: Window + CenterFFTbySign + aberration + MTF + fractional shift -> Fimg_nomask
						dim3 post_grid((unsigned)((imgSize + 255) / 256), (unsigned)B);
						cuda_kernel_skip_align_post_fft_window_shift_2d<<<post_grid, 256, 0, st>>>(
							slot.d_work_fft.getDevicePtr(),
							slot.b_Fimg_nm_r.getDevicePtr(), slot.b_Fimg_nm_i.getDevicePtr(),
							slot.b_prep_meta.getDevicePtr(),
							og_cache.has_phase_corr ? og_cache.d_phase_corr_r.getDevicePtr() : NULL,
							og_cache.has_phase_corr ? og_cache.d_phase_corr_i.getDevicePtr() : NULL,
							og_cache.has_mtf_scale ? og_cache.d_mtf_scale.getDevicePtr() : NULL,
							fullY, fullX, imgY, imgX, imgSize);
						LAUNCH_HANDLE_ERROR(cudaGetLastError());

						// Step 4: In-place exact FP64 2D softMaskOutsideMap
						cuda_kernel_skip_align_softmask_2d<<<(unsigned)B, 256, 0, st>>>(
							slot.d_work_real.getDevicePtr(), fullY, mask_radius, mask_cosine_width);
						LAUNCH_HANDLE_ERROR(cudaGetLastError());

						// Step 5: Batched 2D R2C/D2Z FFT #2 (masked)
#ifdef ACC_DOUBLE_PRECISION
						if (cufftExecD2Z(gpu_cache->fft_plan[s], (cufftDoubleReal*)slot.d_work_real.getDevicePtr(), (cufftDoubleComplex*)slot.d_work_fft.getDevicePtr()) != CUFFT_SUCCESS)
							REPORT_ERROR("ERROR: cufftExecD2Z #2 failed in GPU --skip_align prep.");
#else
						if (cufftExecR2C(gpu_cache->fft_plan[s], (cufftReal*)slot.d_work_real.getDevicePtr(), (cufftComplex*)slot.d_work_fft.getDevicePtr()) != CUFFT_SUCCESS)
							REPORT_ERROR("ERROR: cufftExecR2C #2 failed in GPU --skip_align prep.");
#endif

						// Step 6a: High-res power spectrum & highres_Xi2 when imgY < fullY
						if (imgY < fullY)
						{
							DEBUG_HANDLE_ERROR(cudaMemsetAsync(slot.b_highres_sigma2.getDevicePtr(), 0, (size_t)full_shells * sizeof(double), st));
							cuda_kernel_skip_align_highres_power_2d<<<(unsigned)B, 256, 0, st>>>(
								slot.d_work_fft.getDevicePtr(), slot.b_highres_Xi2.getDevicePtr(), slot.b_highres_sigma2.getDevicePtr(),
								fullY, fullX, nr_shells);
							LAUNCH_HANDLE_ERROR(cudaGetLastError());
						}

						// Step 6b: Window + CenterFFTbySign + aberration + MTF + fractional shift -> Fimg (masked)
						cuda_kernel_skip_align_post_fft_window_shift_2d<<<post_grid, 256, 0, st>>>(
							slot.d_work_fft.getDevicePtr(),
							slot.b_Fimg_r.getDevicePtr(), slot.b_Fimg_i.getDevicePtr(),
							slot.b_prep_meta.getDevicePtr(),
							og_cache.has_phase_corr ? og_cache.d_phase_corr_r.getDevicePtr() : NULL,
							og_cache.has_phase_corr ? og_cache.d_phase_corr_i.getDevicePtr() : NULL,
							og_cache.has_mtf_scale ? og_cache.d_mtf_scale.getDevicePtr() : NULL,
							fullY, fullX, imgY, imgX, imgSize);
						LAUNCH_HANDLE_ERROR(cudaGetLastError());

						// Step 7: Exact FP64-phase batched 2D CTF (+ GPU wsum_ctf2 if ctf_premultiplied)
						if (do_ctf)
						{
							if (ctf_premultiplied)
								DEBUG_HANDLE_ERROR(cudaMemsetAsync(slot.b_wsum_ctf2.getDevicePtr(), 0, (size_t)nr_shells * sizeof(double), st));
							cuda_kernel_skip_align_ctf_2d<<<post_grid, 256, 0, st>>>(
								slot.b_Fctf.getDevicePtr(),
								slot.b_prep_meta.getDevicePtr(),
								og_cache.has_gamma_offset ? og_cache.d_gamma_offset.getDevicePtr() : NULL,
								ctf_premultiplied ? og_cache.d_Mresol.getDevicePtr() : NULL,
								ctf_premultiplied ? slot.b_wsum_ctf2.getDevicePtr() : NULL,
								imgY, imgX, imgSize,
								inv_xs, inv_ys,
								og_cache.has_mag, og_cache.M00, og_cache.M01, og_cache.M10, og_cache.M11,
								baseMLO->ctf_phase_flipped, baseMLO->only_flip_phases,
								baseMLO->intact_ctf_first_peak, ctf_premultiplied);
							LAUNCH_HANDLE_ERROR(cudaGetLastError());
						}
					}
					else
					{
						// CPU-prepared fallback path: pack B particles into pinned host staging buffers
						#pragma omp parallel for schedule(static) num_threads(pack_threads) if(pack_threads > 1)
						for (int b = 0; b < B; b++)
						{
							const SkipAlignPreparedPart &part = prepared[(size_t)indices[(size_t)(g_begin + chunk_start + b)]];
							const size_t off = (size_t)b * (size_t)imgSize;

							XFLOAT *fr = slot.b_Fimg_r.getHostPtr() + off;
							XFLOAT *fi = slot.b_Fimg_i.getHostPtr() + off;
							const Complex *src_m = part.Fimg.data;
							for (int n = 0; n < imgSize; n++)
							{
								fr[n] = (XFLOAT)src_m[n].real;
								fi[n] = (XFLOAT)src_m[n].imag;
							}

							XFLOAT *nmr = slot.b_Fimg_nm_r.getHostPtr() + off;
							XFLOAT *nmi = slot.b_Fimg_nm_i.getHostPtr() + off;
							const Complex *src_nm = part.Fimg_nomask.data;
							for (int n = 0; n < imgSize; n++)
							{
								nmr[n] = (XFLOAT)src_nm[n].real;
								nmi[n] = (XFLOAT)src_nm[n].imag;
							}

							if (do_ctf)
							{
								XFLOAT *fc = slot.b_Fctf.getHostPtr() + off;
								const RFLOAT *src_c = part.Fctf.data;
								for (int n = 0; n < imgSize; n++)
									fc[n] = (XFLOAT)src_c[n];
							}

							XFLOAT *eu = slot.b_eulers.getHostPtr() + (size_t)b * 6ULL;
							for (int k = 0; k < 6; k++)
								eu[k] = part.eulers_inv[k];

							slot.b_shift_x[b] = (XFLOAT)part.xshift * inv_neg_fullY;
							slot.b_shift_y[b] = (XFLOAT)part.yshift * inv_neg_fullY;
							slot.b_iclass_min[b] = part.iclass_min;
							slot.b_iclass_max[b] = part.iclass_max;
							if (do_scale)
							{
								slot.b_scale_raw[b] = (XFLOAT)part.raw_scale;
								slot.b_scale_clamped[b] = (XFLOAT)part.clamped_scale;
							}
						}

						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_Fimg_r.getDevicePtr(), slot.b_Fimg_r.getHostPtr(), chunk_pix * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_Fimg_i.getDevicePtr(), slot.b_Fimg_i.getHostPtr(), chunk_pix * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_Fimg_nm_r.getDevicePtr(), slot.b_Fimg_nm_r.getHostPtr(), chunk_pix * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_Fimg_nm_i.getDevicePtr(), slot.b_Fimg_nm_i.getHostPtr(), chunk_pix * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
						if (do_ctf)
							DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_Fctf.getDevicePtr(), slot.b_Fctf.getHostPtr(), chunk_pix * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_eulers.getDevicePtr(), slot.b_eulers.getHostPtr(), (size_t)B * 6ULL * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_shift_x.getDevicePtr(), slot.b_shift_x.getHostPtr(), (size_t)B * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_shift_y.getDevicePtr(), slot.b_shift_y.getHostPtr(), (size_t)B * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_iclass_min.getDevicePtr(), slot.b_iclass_min.getHostPtr(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice, st));
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_iclass_max.getDevicePtr(), slot.b_iclass_max.getHostPtr(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice, st));
						if (do_scale)
						{
							DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_scale_raw.getDevicePtr(), slot.b_scale_raw.getHostPtr(), (size_t)B * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
							DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_scale_clamped.getDevicePtr(), slot.b_scale_clamped.getHostPtr(), (size_t)B * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
						}

						// Kernel 1: Batched in-place Fourier phase shift (masked & unmasked)
						dim3 shift_grid((unsigned)((imgSize + 255) / 256), (unsigned)B);
						cuda_kernel_skip_align_shift_images<<<shift_grid, 256, 0, st>>>(
								slot.b_Fimg_r.getDevicePtr(),
								slot.b_Fimg_i.getDevicePtr(),
								slot.b_Fimg_nm_r.getDevicePtr(),
								slot.b_Fimg_nm_i.getDevicePtr(),
								slot.b_shift_x.getDevicePtr(),
								slot.b_shift_y.getDevicePtr(),
								imgX, imgY, imgSize);
						LAUNCH_HANDLE_ERROR(cudaGetLastError());
					}

					// Kernel 2: Batched projection + weighted squared differences across (B x K)
					dim3 bk_grid((unsigned)B, (unsigned)K);
					if (ref_is_3d)
					{
						cuda_kernel_skip_align_diff2<<<bk_grid, SKIP_ALIGN_BLOCK_SIZE, 0, st>>>(
								og_cache.d_projs.getDevicePtr(),
								slot.b_eulers.getDevicePtr(),
								slot.b_Fimg_r.getDevicePtr(),
								slot.b_Fimg_i.getDevicePtr(),
								apply_ctf_to_ref ? slot.b_Fctf.getDevicePtr() : NULL,
								og_cache.d_Minvsigma2.getDevicePtr(),
								do_scale ? slot.b_scale_raw.getDevicePtr() : NULL,
								slot.b_iclass_min.getDevicePtr(),
								slot.b_iclass_max.getDevicePtr(),
								og_cache.d_active_class.getDevicePtr(),
								slot.b_diff2.getDevicePtr(),
								imgX, imgY, imgSize, K);
					}
					else
					{
						cuda_kernel_skip_align_diff2_2d<<<bk_grid, SKIP_ALIGN_BLOCK_SIZE, 0, st>>>(
								og_cache.d_projs.getDevicePtr(),
								slot.b_eulers.getDevicePtr(),
								slot.b_Fimg_r.getDevicePtr(),
								slot.b_Fimg_i.getDevicePtr(),
								apply_ctf_to_ref ? slot.b_Fctf.getDevicePtr() : NULL,
								og_cache.d_Minvsigma2.getDevicePtr(),
								do_scale ? slot.b_scale_raw.getDevicePtr() : NULL,
								slot.b_iclass_min.getDevicePtr(),
								slot.b_iclass_max.getDevicePtr(),
								og_cache.d_active_class.getDevicePtr(),
								slot.b_diff2.getDevicePtr(),
								imgX, imgY, imgSize, K);
					}
					LAUNCH_HANDLE_ERROR(cudaGetLastError());

					// Download B*K diff2 values (and B highres_Xi2 scalars if GPU-prepped with imgY < fullY)
					DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_diff2.getHostPtr(), slot.b_diff2.getDevicePtr(), (size_t)B * (size_t)K * sizeof(double), cudaMemcpyDeviceToHost, st));
					if (chunk_gpu_prep && imgY < fullY)
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_highres_Xi2.getHostPtr(), slot.b_highres_Xi2.getDevicePtr(), (size_t)B * sizeof(double), cudaMemcpyDeviceToHost, st));
					DEBUG_HANDLE_ERROR(cudaEventRecord(gpu_cache->ev_diff2[s], st));
				};

				auto computeWeightsAndLaunchPhaseB = [&](int chunk_idx, int s, bool wait_prev_bp, int prev_s, bool do_real_updates, const SkipAlignBPParam *d_bps_arg)
				{
					const int chunk_start = chunk_idx * B_max;
					const int B = std::min(B_max, g_count - chunk_start);
					SkipAlignChunkSlot &slot = slots[s];
					cudaStream_t st = slot_streams[s];

					DEBUG_HANDLE_ERROR(cudaEventSynchronize(gpu_cache->ev_diff2[s]));

					memset(slot.b_norm_weights.getHostPtr(), 0, (size_t)B * (size_t)K * sizeof(XFLOAT));

					for (int b = 0; b < B; b++)
					{
						const SkipAlignPreparedPart &part = prepared[(size_t)indices[(size_t)(g_begin + chunk_start + b)]];
						const double *diff2_row = slot.b_diff2.getHostPtr() + (size_t)b * (size_t)K;
						XFLOAT *nw_row = slot.b_norm_weights.getHostPtr() + (size_t)b * (size_t)K;
						const double part_highres = (chunk_gpu_prep && imgY < fullY) ? slot.b_highres_Xi2[b] : (double)part.highres_Xi2;
						const double half_highres = 0.5 * part_highres;

						// Find min_diff2 and pdf_orientation_mean (exact CPU formula)
						double min_diff2 = (double)LARGE_NUMBER;
						double pdf_orientation_mean = 0.;
						unsigned long pdf_orientation_count = 0;
						for (int c = part.iclass_min; c <= part.iclass_max; c++)
						{
							pdf_orientation_mean += (double)baseMLO->mymodel.pdf_class[c];
							pdf_orientation_count++;
							if (h_active_class[c])
							{
								const double d2 = diff2_row[c] + half_highres;
								if (d2 < min_diff2)
									min_diff2 = d2;
							}
						}
						if (pdf_orientation_count > 0)
							pdf_orientation_mean /= (double)pdf_orientation_count;

						// Offset prior (exact CPU formula: class-invariant for 3D, per-class prior_offset_class[c] for 2D)
						const double offset_x = (double)part.old_offset_x + (double)baseMLO->sampling.translations_x[part.metadata_offset];
						const double offset_y = (double)part.old_offset_y + (double)baseMLO->sampling.translations_y[part.metadata_offset];
						const double pix2 = (double)part.my_pixel_size * (double)part.my_pixel_size;
						double pdf_offset_3d = 1.0;
						if (ref_is_3d)
						{
							double tdiff2 = (offset_x - (double)part.prior_x) * (offset_x - (double)part.prior_x) / (-2. * (double)my_sigma2_offset_x)
							              + (offset_y - (double)part.prior_y) * (offset_y - (double)part.prior_y) / (-2. * (double)my_sigma2_offset_y);
							tdiff2 *= pix2;
							if (my_sigma2_offset_x < 0.0001)
								pdf_offset_3d = (tdiff2 > 0.) ? 0. : 1.;
							else
								pdf_offset_3d = exp(tdiff2) / (double)my_offset_norm;
							if (pdf_offset_3d > 0.)
								pdf_offset_3d = 1.0;
						}
						else
						{
							double pdf_offset_mean = 0.;
							unsigned long pdf_offset_count = 0;
							for (int c = part.iclass_min; c <= part.iclass_max; c++)
							{
								const double myprior_x = (double)XX(baseMLO->mymodel.prior_offset_class[c]);
								const double myprior_y = (double)YY(baseMLO->mymodel.prior_offset_class[c]);
								double tdiff2 = (offset_x - myprior_x) * (offset_x - myprior_x) / (-2. * (double)my_sigma2_offset_x)
								              + (offset_y - myprior_y) * (offset_y - myprior_y) / (-2. * (double)my_sigma2_offset_y);
								tdiff2 *= pix2;
								double po;
								if (my_sigma2_offset_x < 0.0001)
									po = (tdiff2 > 0.) ? 0. : 1.;
								else
									po = exp(tdiff2) / (double)my_offset_norm;
								pdf_offset_buf[c] = po;
								pdf_offset_mean += po;
								pdf_offset_count++;
							}
							if (pdf_offset_count > 0)
								pdf_offset_mean /= (double)pdf_offset_count;
							if (pdf_offset_mean != 0.)
							{
								for (int c = part.iclass_min; c <= part.iclass_max; c++)
									pdf_offset_buf[c] /= pdf_offset_mean;
							}
						}

						double sum_weight = 0.;
						sorted_weights.clear();
						for (int c = 0; c < K; c++)
							weights_buf[c] = 0.;

						for (int c = part.iclass_min; c <= part.iclass_max; c++)
						{
							if (!h_active_class[c])
								continue;
							double pdf_ori = (double)baseMLO->mymodel.pdf_class[c];
							if (pdf_orientation_mean != 0.)
								pdf_ori /= pdf_orientation_mean;

							const double d = (diff2_row[c] + half_highres) - min_diff2;
							double w = pdf_ori * (ref_is_3d ? pdf_offset_3d : pdf_offset_buf[c]);
#ifdef RELION_SINGLE_PRECISION
							if (d > 88.)
								w = 0.;
#else
							if (d > 700.)
								w = 0.;
#endif
							else
								w *= exp(-d);

							weights_buf[c] = w;
							sum_weight += w;
							if (w > 0.)
								sorted_weights.push_back(w);
						}

						if (sum_weight == 0. || std::isnan(sum_weight) || sorted_weights.empty())
						{
							std::cerr << " part_id= " << part.part_id
							          << " exp_thisimage_sumweight= " << sum_weight
							          << " exp_min_diff2= " << min_diff2 << std::endl;
							REPORT_ERROR("ERROR!!! zero sum of weights....");
						}

						std::sort(sorted_weights.begin(), sorted_weights.end());
						double frac_weight = 0.;
						double significant_weight = 0.;
						long int nr_sign = 0;
						for (long int i = (long int)sorted_weights.size() - 1; i >= 0; i--)
						{
							if (baseMLO->maximum_significants > 0)
							{
								if (nr_sign < baseMLO->maximum_significants)
								{
									nr_sign++;
									significant_weight = sorted_weights[(size_t)i];
								}
							}
							else
							{
								nr_sign++;
								significant_weight = sorted_weights[(size_t)i];
							}
							frac_weight += sorted_weights[(size_t)i];
							if (frac_weight > (double)baseMLO->adaptive_fraction * sum_weight)
								break;
						}

						double max_weight = -1.;
						int best_class = part.iclass_min;
						const double shifted_off_x = (double)part.old_offset_x + (double)part.xshift;
						const double shifted_off_y = (double)part.old_offset_y + (double)part.yshift;
						const double diffx_3d = (double)part.prior_x - shifted_off_x;
						const double diffy_3d = (double)part.prior_y - shifted_off_y;
						const double offset_sq_A2_3d = pix2 * (diffx_3d * diffx_3d + diffy_3d * diffy_3d);

						for (int c = part.iclass_min; c <= part.iclass_max; c++)
						{
							if (weights_buf[c] >= significant_weight)
							{
								const double nw = weights_buf[c] / sum_weight;
								nw_row[c] = (XFLOAT)nw;
								if (do_real_updates)
								{
									thr_sumw_group += nw;
									thr_wsum_pdf_class[c] += nw;
									if (ref_is_3d)
									{
										thr_wsum_sigma2_offset += nw * offset_sq_A2_3d;
									}
									else
									{
										const double diffx_c = (double)XX(baseMLO->mymodel.prior_offset_class[c]) - shifted_off_x;
										const double diffy_c = (double)YY(baseMLO->mymodel.prior_offset_class[c]) - shifted_off_y;
										thr_wsum_sigma2_offset += nw * pix2 * (diffx_c * diffx_c + diffy_c * diffy_c);
										thr_wsum_prior_offsetx_class[c] += nw * (double)part.my_pixel_size * shifted_off_x;
										thr_wsum_prior_offsety_class[c] += nw * (double)part.my_pixel_size * shifted_off_y;
									}
								}
								if (nw > max_weight)
								{
									max_weight = nw;
									best_class = c;
								}
							}
						}

						if (do_real_updates)
						{
							DIRECT_A2D_ELEM(baseMLO->exp_metadata, part.metadata_offset, METADATA_NR_SIGN) = (RFLOAT)nr_sign;
							DIRECT_A2D_ELEM(baseMLO->exp_metadata, part.metadata_offset, METADATA_ROT) = part.rot;
							DIRECT_A2D_ELEM(baseMLO->exp_metadata, part.metadata_offset, METADATA_TILT) = part.tilt;
							DIRECT_A2D_ELEM(baseMLO->exp_metadata, part.metadata_offset, METADATA_PSI) = part.psi;
							RFLOAT out_xoff = part.old_offset_x + part.xshift;
							RFLOAT out_yoff = part.old_offset_y + part.yshift;
							if (baseMLO->do_focused_center_pivot)
							{
								RFLOAT pcom_x = 0., pcom_y = 0.;
								baseMLO->computeFocusedComShift2D(part.rot, part.tilt, part.psi, part.my_pixel_size, pcom_x, pcom_y);
								out_xoff += pcom_x;
								out_yoff += pcom_y;
							}
							DIRECT_A2D_ELEM(baseMLO->exp_metadata, part.metadata_offset, METADATA_XOFF) = out_xoff;
							DIRECT_A2D_ELEM(baseMLO->exp_metadata, part.metadata_offset, METADATA_YOFF) = out_yoff;
							DIRECT_A2D_ELEM(baseMLO->exp_metadata, part.metadata_offset, METADATA_CLASS) = (RFLOAT)(best_class + 1);
							DIRECT_A2D_ELEM(baseMLO->exp_metadata, part.metadata_offset, METADATA_PMAX) = (RFLOAT)max_weight;

							const double dLL = log(sum_weight) - min_diff2 - (double)logsigma2_og;
							DIRECT_A2D_ELEM(baseMLO->exp_metadata, part.metadata_offset, METADATA_DLL) = (RFLOAT)dLL;
							thr_sum_dLL += dLL;
							thr_sum_Pmax += max_weight;
						}
					}

					// Upload normalized weights, zero reduction buffers, and launch fused wavg + backproject kernel
					DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_norm_weights.getDevicePtr(), slot.b_norm_weights.getHostPtr(), (size_t)B * (size_t)K * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
					DEBUG_HANDLE_ERROR(cudaMemsetAsync(slot.b_wsum_sigma2.getDevicePtr(), 0, (size_t)nr_shells * sizeof(double), st));
					DEBUG_HANDLE_ERROR(cudaMemsetAsync(slot.b_norm_corr.getDevicePtr(), 0, (size_t)B * sizeof(double), st));
					if (need_xa_aa)
					{
						DEBUG_HANDLE_ERROR(cudaMemsetAsync(slot.b_XA.getDevicePtr(), 0, (size_t)B * sizeof(double), st));
						DEBUG_HANDLE_ERROR(cudaMemsetAsync(slot.b_AA.getDevicePtr(), 0, (size_t)B * sizeof(double), st));
					}

					// Preserve exact deterministic per-class backprojection chunk ordering across alternating slots
					if (wait_prev_bp && d_bps_arg != NULL)
						DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(st, gpu_cache->ev_bp_done[prev_s], 0));

					dim3 bk_grid((unsigned)B, (unsigned)K);
					if (ref_is_3d)
					{
						cuda_kernel_skip_align_wavg_bp<<<bk_grid, SKIP_ALIGN_BLOCK_SIZE, 0, st>>>(
								og_cache.d_projs.getDevicePtr(),
								d_bps_arg,
								slot.b_eulers.getDevicePtr(),
								slot.b_Fimg_r.getDevicePtr(),
								slot.b_Fimg_i.getDevicePtr(),
								slot.b_Fimg_nm_r.getDevicePtr(),
								slot.b_Fimg_nm_i.getDevicePtr(),
								do_ctf ? slot.b_Fctf.getDevicePtr() : NULL,
								og_cache.d_Minvsigma2.getDevicePtr(),
								og_cache.d_Mresol.getDevicePtr(),
								do_scale ? slot.b_scale_clamped.getDevicePtr() : NULL,
								slot.b_norm_weights.getDevicePtr(),
								need_xa_aa ? og_cache.d_dvp_gt3.getDevicePtr() : NULL,
								slot.b_wsum_sigma2.getDevicePtr(),
								slot.b_norm_corr.getDevicePtr(),
								need_xa_aa ? slot.b_XA.getDevicePtr() : NULL,
								need_xa_aa ? slot.b_AA.getDevicePtr() : NULL,
								dc_invsigma2,
								imgX, imgY, imgSize, nr_shells, K,
								apply_ctf_to_ref, do_ctf, ctf_premultiplied, do_pps);
					}
					else
					{
						cuda_kernel_skip_align_wavg_bp_2d<<<bk_grid, SKIP_ALIGN_BLOCK_SIZE, 0, st>>>(
								og_cache.d_projs.getDevicePtr(),
								d_bps_arg,
								slot.b_eulers.getDevicePtr(),
								slot.b_Fimg_r.getDevicePtr(),
								slot.b_Fimg_i.getDevicePtr(),
								slot.b_Fimg_nm_r.getDevicePtr(),
								slot.b_Fimg_nm_i.getDevicePtr(),
								do_ctf ? slot.b_Fctf.getDevicePtr() : NULL,
								og_cache.d_Minvsigma2.getDevicePtr(),
								og_cache.d_Mresol.getDevicePtr(),
								do_scale ? slot.b_scale_clamped.getDevicePtr() : NULL,
								slot.b_norm_weights.getDevicePtr(),
								need_xa_aa ? og_cache.d_dvp_gt3.getDevicePtr() : NULL,
								slot.b_wsum_sigma2.getDevicePtr(),
								slot.b_norm_corr.getDevicePtr(),
								need_xa_aa ? slot.b_XA.getDevicePtr() : NULL,
								need_xa_aa ? slot.b_AA.getDevicePtr() : NULL,
								dc_invsigma2,
								imgX, imgY, imgSize, nr_shells, K,
								apply_ctf_to_ref, do_ctf, ctf_premultiplied, do_pps);
					}
					LAUNCH_HANDLE_ERROR(cudaGetLastError());
					DEBUG_HANDLE_ERROR(cudaEventRecord(gpu_cache->ev_bp_done[s], st));

#ifndef ACC_DOUBLE_PRECISION
					// RELION_BP_COMPACT=2 live self-check for 3D --skip_align backprojection vs dense reference
					if (do_real_updates && d_bps_arg != NULL && ref_is_3d && bpCompactMode() == 2)
					{
						static std::atomic<unsigned long long> skip_bp_compact_chk_ctr{0};
						const unsigned long long cidx = skip_bp_compact_chk_ctr.fetch_add(1, std::memory_order_relaxed);
						if (cidx < 4ULL || (cidx & 63ULL) == 0ULL)
						{
							int checked_classes = 0;
							for (int cc = 0; cc < K && checked_classes < 2; cc++)
							{
								const AccBackprojector &bp = bundle->backprojectors[cc];
								if (!bp.isCompact() || bp.mdlXYZ == 0 || bp.compactXYZ == 0)
									continue;
								bool has_w = false;
								for (int b = 0; b < B; b++)
								{
									if (slot.b_norm_weights[(size_t)b * (size_t)K + (size_t)cc] > (XFLOAT)0)
									{
										has_w = true;
										break;
									}
								}
								if (!has_w)
									continue;

								const size_t dense_b = bp.mdlXYZ * sizeof(XFLOAT);
								const size_t compact_b = bp.compactXYZ * sizeof(XFLOAT);
								const size_t need_b = 3ULL * dense_b + 3ULL * compact_b
								                    + (size_t)B * (size_t)K * sizeof(XFLOAT)
								                    + (size_t)K * sizeof(SkipAlignBPParam)
								                    + ((size_t)nr_shells + 3ULL * (size_t)B) * sizeof(double);
								size_t free_b = 0, total_b = 0;
								if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || need_b >= free_b / 2)
								{
									cudaGetLastError();
									break;
								}

								XFLOAT *cr = nullptr, *ci = nullptr, *cw = nullptr;
								XFLOAT *dr = nullptr, *di = nullptr, *dw = nullptr;
								XFLOAT *d_nw_one = nullptr;
								SkipAlignBPParam *d_bps_tmp = nullptr;
								double *d_sig_tmp = nullptr, *d_nc_tmp = nullptr, *d_xa_tmp = nullptr, *d_aa_tmp = nullptr;
								auto free_temps = [&]() {
									if (cr) { cudaFree(cr); cr = nullptr; }
									if (ci) { cudaFree(ci); ci = nullptr; }
									if (cw) { cudaFree(cw); cw = nullptr; }
									if (dr) { cudaFree(dr); dr = nullptr; }
									if (di) { cudaFree(di); di = nullptr; }
									if (dw) { cudaFree(dw); dw = nullptr; }
									if (d_nw_one) { cudaFree(d_nw_one); d_nw_one = nullptr; }
									if (d_bps_tmp) { cudaFree(d_bps_tmp); d_bps_tmp = nullptr; }
									if (d_sig_tmp) { cudaFree(d_sig_tmp); d_sig_tmp = nullptr; }
									if (d_nc_tmp) { cudaFree(d_nc_tmp); d_nc_tmp = nullptr; }
									if (d_xa_tmp) { cudaFree(d_xa_tmp); d_xa_tmp = nullptr; }
									if (d_aa_tmp) { cudaFree(d_aa_tmp); d_aa_tmp = nullptr; }
								};

								const bool alloc_ok =
									cudaMalloc(&cr, compact_b) == cudaSuccess &&
									cudaMalloc(&ci, compact_b) == cudaSuccess &&
									cudaMalloc(&cw, compact_b) == cudaSuccess &&
									cudaMalloc(&dr, dense_b) == cudaSuccess &&
									cudaMalloc(&di, dense_b) == cudaSuccess &&
									cudaMalloc(&dw, dense_b) == cudaSuccess &&
									cudaMalloc(&d_nw_one, (size_t)B * (size_t)K * sizeof(XFLOAT)) == cudaSuccess &&
									cudaMalloc(&d_bps_tmp, (size_t)K * sizeof(SkipAlignBPParam)) == cudaSuccess &&
									cudaMalloc(&d_sig_tmp, (size_t)nr_shells * sizeof(double)) == cudaSuccess &&
									cudaMalloc(&d_nc_tmp, (size_t)B * sizeof(double)) == cudaSuccess &&
									(!need_xa_aa || (cudaMalloc(&d_xa_tmp, (size_t)B * sizeof(double)) == cudaSuccess &&
									                 cudaMalloc(&d_aa_tmp, (size_t)B * sizeof(double)) == cudaSuccess));
								if (!alloc_ok)
								{
									cudaGetLastError();
									free_temps();
									break;
								}

								cudaError_t chk_err = cudaSuccess;
								auto acc_err = [&](cudaError_t e) { if (chk_err == cudaSuccess && e != cudaSuccess) chk_err = e; };
								acc_err(cudaMemsetAsync(cr, 0, compact_b, st));
								acc_err(cudaMemsetAsync(ci, 0, compact_b, st));
								acc_err(cudaMemsetAsync(cw, 0, compact_b, st));
								acc_err(cudaMemsetAsync(dr, 0, dense_b, st));
								acc_err(cudaMemsetAsync(di, 0, dense_b, st));
								acc_err(cudaMemsetAsync(dw, 0, dense_b, st));
								acc_err(cudaMemsetAsync(d_sig_tmp, 0, (size_t)nr_shells * sizeof(double), st));
								acc_err(cudaMemsetAsync(d_nc_tmp, 0, (size_t)B * sizeof(double), st));
								if (need_xa_aa)
								{
									acc_err(cudaMemsetAsync(d_xa_tmp, 0, (size_t)B * sizeof(double), st));
									acc_err(cudaMemsetAsync(d_aa_tmp, 0, (size_t)B * sizeof(double), st));
								}

								std::vector<XFLOAT> h_nw_one((size_t)B * (size_t)K, (XFLOAT)0);
								for (int b = 0; b < B; b++)
									h_nw_one[(size_t)b * (size_t)K + (size_t)cc] = slot.b_norm_weights[(size_t)b * (size_t)K + (size_t)cc];
								acc_err(cudaMemcpyAsync(d_nw_one, h_nw_one.data(), h_nw_one.size() * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));

								std::vector<SkipAlignBPParam> h_bps_tmp((size_t)K);
								for (int kc = 0; kc < K; kc++)
									h_bps_tmp[kc] = og_cache.d_bps[kc];

								// Compact run into (cr, ci, cw)
								h_bps_tmp[cc].d_mdlReal = cr;
								h_bps_tmp[cc].d_mdlImag = ci;
								h_bps_tmp[cc].d_mdlWeight = cw;
								h_bps_tmp[cc].d_compactPlanes = bp.d_compactPlanes;
								acc_err(cudaMemcpyAsync(d_bps_tmp, h_bps_tmp.data(), (size_t)K * sizeof(SkipAlignBPParam), cudaMemcpyHostToDevice, st));
								cuda_kernel_skip_align_wavg_bp<<<bk_grid, SKIP_ALIGN_BLOCK_SIZE, 0, st>>>(
										og_cache.d_projs.getDevicePtr(), d_bps_tmp,
										slot.b_eulers.getDevicePtr(),
										slot.b_Fimg_r.getDevicePtr(), slot.b_Fimg_i.getDevicePtr(),
										slot.b_Fimg_nm_r.getDevicePtr(), slot.b_Fimg_nm_i.getDevicePtr(),
										do_ctf ? slot.b_Fctf.getDevicePtr() : NULL,
										og_cache.d_Minvsigma2.getDevicePtr(), og_cache.d_Mresol.getDevicePtr(),
										do_scale ? slot.b_scale_clamped.getDevicePtr() : NULL,
										d_nw_one, need_xa_aa ? og_cache.d_dvp_gt3.getDevicePtr() : NULL,
										d_sig_tmp, d_nc_tmp, d_xa_tmp, d_aa_tmp,
										dc_invsigma2, imgX, imgY, imgSize, nr_shells, K,
										apply_ctf_to_ref, do_ctf, ctf_premultiplied, do_pps);
								acc_err(cudaGetLastError());

								// Dense reference run into (dr, di, dw)
								h_bps_tmp[cc].d_mdlReal = dr;
								h_bps_tmp[cc].d_mdlImag = di;
								h_bps_tmp[cc].d_mdlWeight = dw;
								h_bps_tmp[cc].d_compactPlanes = NULL;
								acc_err(cudaMemcpyAsync(d_bps_tmp, h_bps_tmp.data(), (size_t)K * sizeof(SkipAlignBPParam), cudaMemcpyHostToDevice, st));
								cuda_kernel_skip_align_wavg_bp<<<bk_grid, SKIP_ALIGN_BLOCK_SIZE, 0, st>>>(
										og_cache.d_projs.getDevicePtr(), d_bps_tmp,
										slot.b_eulers.getDevicePtr(),
										slot.b_Fimg_r.getDevicePtr(), slot.b_Fimg_i.getDevicePtr(),
										slot.b_Fimg_nm_r.getDevicePtr(), slot.b_Fimg_nm_i.getDevicePtr(),
										do_ctf ? slot.b_Fctf.getDevicePtr() : NULL,
										og_cache.d_Minvsigma2.getDevicePtr(), og_cache.d_Mresol.getDevicePtr(),
										do_scale ? slot.b_scale_clamped.getDevicePtr() : NULL,
										d_nw_one, need_xa_aa ? og_cache.d_dvp_gt3.getDevicePtr() : NULL,
										d_sig_tmp, d_nc_tmp, d_xa_tmp, d_aa_tmp,
										dc_invsigma2, imgX, imgY, imgSize, nr_shells, K,
										apply_ctf_to_ref, do_ctf, ctf_premultiplied, do_pps);
								acc_err(cudaGetLastError());

								std::vector<XFLOAT> hcr, hci, hcw, hdr, hdi, hdw;
								try
								{
									hcr.resize(bp.compactXYZ); hci.resize(bp.compactXYZ); hcw.resize(bp.compactXYZ);
									hdr.resize(bp.mdlXYZ); hdi.resize(bp.mdlXYZ); hdw.resize(bp.mdlXYZ);
								}
								catch (...)
								{
									free_temps();
									throw;
								}
								acc_err(cudaMemcpyAsync(hcr.data(), cr, compact_b, cudaMemcpyDeviceToHost, st));
								acc_err(cudaMemcpyAsync(hci.data(), ci, compact_b, cudaMemcpyDeviceToHost, st));
								acc_err(cudaMemcpyAsync(hcw.data(), cw, compact_b, cudaMemcpyDeviceToHost, st));
								acc_err(cudaMemcpyAsync(hdr.data(), dr, dense_b, cudaMemcpyDeviceToHost, st));
								acc_err(cudaMemcpyAsync(hdi.data(), di, dense_b, cudaMemcpyDeviceToHost, st));
								acc_err(cudaMemcpyAsync(hdw.data(), dw, dense_b, cudaMemcpyDeviceToHost, st));
								acc_err(cudaStreamSynchronize(st));
								free_temps();
								if (chk_err != cudaSuccess)
									REPORT_ERROR(std::string("RELION_BP_COMPACT=2 skip_align CUDA error: ") + cudaGetErrorString(chk_err));

								size_t pad_bad = 0;
								if (!bpcompact::checkCompactPaddingZero(hcr.data(), hci.data(), hcw.data(), bp.compactHostPlanes, pad_bad))
									REPORT_ERROR("RELION_BP_COMPACT=2 skip_align non-zero compact padding voxels: " + std::to_string(pad_bad));

								std::vector<XFLOAT> her(bp.mdlXYZ), hei(bp.mdlXYZ), hew(bp.mdlXYZ);
								bpcompact::expandCompactToDense(
										hcr.data(), hci.data(), hcw.data(),
										her.data(), hei.data(), hew.data(),
										bp.mdlX, bp.mdlY, bp.mdlZ, bp.compactHostPlanes);

								double er = 0.0, rr2 = 0.0, ei = 0.0, ri2 = 0.0, ew = 0.0, rw2 = 0.0;
								size_t out_nonzero = 0;
								const size_t mdl_xy = (size_t)bp.mdlX * (size_t)bp.mdlY;
								for (int z = 0; z < bp.mdlZ; ++z)
								{
									const bpcompact::BpCompactHostPlane &p = bp.compactHostPlanes[z];
									const bool has_plane = (p.x_count > 0 && p.y_max >= p.y_min);
									const size_t z_base = (size_t)z * mdl_xy;
									for (int y = 0; y < bp.mdlY; ++y)
									{
										const bool active_y = has_plane && (y >= p.y_min && y <= p.y_max);
										const size_t row = z_base + (size_t)y * (size_t)bp.mdlX;
										for (int x = 0; x < bp.mdlX; ++x)
										{
											const size_t idx = row + (size_t)x;
											const bool in_support = active_y && (x < p.x_count);
											const double crv = (double)her[idx], civ = (double)hei[idx], cwv = (double)hew[idx];
											const double drv = (double)hdr[idx], div = (double)hdi[idx], dwv = (double)hdw[idx];
											if (!std::isfinite(crv) || !std::isfinite(civ) || !std::isfinite(cwv) ||
											    !std::isfinite(drv) || !std::isfinite(div) || !std::isfinite(dwv))
												REPORT_ERROR("RELION_BP_COMPACT=2 skip_align non-finite value detected");
											if (!in_support)
											{
												if (hdr[idx] != 0.0f || hdi[idx] != 0.0f || hdw[idx] != 0.0f)
													++out_nonzero;
											}
											else
											{
												const double ddr = crv - drv; er += ddr * ddr; rr2 += drv * drv;
												const double ddi = civ - div; ei += ddi * ddi; ri2 += div * div;
												const double ddw = cwv - dwv; ew += ddw * ddw; rw2 += dwv * dwv;
											}
										}
									}
								}
								if (out_nonzero > 0)
									REPORT_ERROR("RELION_BP_COMPACT=2 skip_align dense reference wrote non-zero outside compact support: " + std::to_string(out_nonzero));
								const double rel_r = (rr2 > 0.0) ? std::sqrt(er / rr2) : std::sqrt(er);
								const double rel_i = (ri2 > 0.0) ? std::sqrt(ei / ri2) : std::sqrt(ei);
								const double rel_w = (rw2 > 0.0) ? std::sqrt(ew / rw2) : std::sqrt(ew);
								if (rel_r > 1e-5 || rel_i > 1e-5 || rel_w > 1e-5)
									REPORT_ERROR("RELION_BP_COMPACT=2 skip_align mismatch vs dense: rel_r=" +
											std::to_string(rel_r) + " rel_i=" + std::to_string(rel_i) + " rel_w=" + std::to_string(rel_w));
								checked_classes++;
							}
						}
					}
#endif

					// Download small reduction buffers asynchronously on slot stream st
					DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_wsum_sigma2.getHostPtr(), slot.b_wsum_sigma2.getDevicePtr(), (size_t)nr_shells * sizeof(double), cudaMemcpyDeviceToHost, st));
					DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_norm_corr.getHostPtr(), slot.b_norm_corr.getDevicePtr(), (size_t)B * sizeof(double), cudaMemcpyDeviceToHost, st));
					if (need_xa_aa)
					{
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_XA.getHostPtr(), slot.b_XA.getDevicePtr(), (size_t)B * sizeof(double), cudaMemcpyDeviceToHost, st));
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_AA.getHostPtr(), slot.b_AA.getDevicePtr(), (size_t)B * sizeof(double), cudaMemcpyDeviceToHost, st));
					}
					if (chunk_gpu_prep && imgY < fullY)
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_highres_sigma2.getHostPtr(), slot.b_highres_sigma2.getDevicePtr(), (size_t)full_shells * sizeof(double), cudaMemcpyDeviceToHost, st));
					if (chunk_gpu_prep && do_ctf && ctf_premultiplied)
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(slot.b_wsum_ctf2.getHostPtr(), slot.b_wsum_ctf2.getDevicePtr(), (size_t)nr_shells * sizeof(double), cudaMemcpyDeviceToHost, st));
					DEBUG_HANDLE_ERROR(cudaEventRecord(gpu_cache->ev_done[s], st));
				};

				auto captureSnapshot = [&](int chunk_idx, int s, DbufChunkSnapshot &snap)
				{
					const int chunk_start = chunk_idx * B_max;
					const int B = std::min(B_max, g_count - chunk_start);
					const size_t chunk_pix = (size_t)B * (size_t)imgSize;
					SkipAlignChunkSlot &slot = slots[s];
					cudaStream_t st = slot_streams[s];

					snap.B = B;
					snap.diff2.assign(slot.b_diff2.getHostPtr(), slot.b_diff2.getHostPtr() + (size_t)B * (size_t)K);
					snap.norm_weights.assign(slot.b_norm_weights.getHostPtr(), slot.b_norm_weights.getHostPtr() + (size_t)B * (size_t)K);
					snap.wsum_sigma2.assign(slot.b_wsum_sigma2.getHostPtr(), slot.b_wsum_sigma2.getHostPtr() + (size_t)nr_shells);
					snap.norm_corr.assign(slot.b_norm_corr.getHostPtr(), slot.b_norm_corr.getHostPtr() + (size_t)B);
					if (need_xa_aa)
					{
						snap.XA.assign(slot.b_XA.getHostPtr(), slot.b_XA.getHostPtr() + (size_t)B);
						snap.AA.assign(slot.b_AA.getHostPtr(), slot.b_AA.getHostPtr() + (size_t)B);
					}
					if (chunk_gpu_prep && imgY < fullY)
					{
						snap.highres_Xi2.assign(slot.b_highres_Xi2.getHostPtr(), slot.b_highres_Xi2.getHostPtr() + (size_t)B);
						snap.highres_sigma2.assign(slot.b_highres_sigma2.getHostPtr(), slot.b_highres_sigma2.getHostPtr() + (size_t)full_shells);
					}
					if (chunk_gpu_prep && do_ctf && ctf_premultiplied)
						snap.wsum_ctf2.assign(slot.b_wsum_ctf2.getHostPtr(), slot.b_wsum_ctf2.getHostPtr() + (size_t)nr_shells);
					snap.Fimg_nm_r.resize(chunk_pix);
					snap.Fimg_nm_i.resize(chunk_pix);
					DEBUG_HANDLE_ERROR(cudaMemcpyAsync(snap.Fimg_nm_r.data(), slot.b_Fimg_nm_r.getDevicePtr(), chunk_pix * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
					DEBUG_HANDLE_ERROR(cudaMemcpyAsync(snap.Fimg_nm_i.data(), slot.b_Fimg_nm_i.getDevicePtr(), chunk_pix * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
					DEBUG_HANDLE_ERROR(cudaStreamSynchronize(st));
				};

				auto finalizePhaseC = [&](int chunk_idx, int s)
				{
					const int chunk_start = chunk_idx * B_max;
					const int B = std::min(B_max, g_count - chunk_start);
					SkipAlignChunkSlot &slot = slots[s];

					DEBUG_HANDLE_ERROR(cudaEventSynchronize(gpu_cache->ev_done[s]));

					if (do_dbuf_verify && chunk_idx < 2)
						captureSnapshot(chunk_idx, s, dbuf_snaps[chunk_idx]);

					// Accumulate sigma2_noise, high-res extension, norm_correction, scale_correction, and ctf_premultiplied ctf2
					for (int sh = 0; sh < nr_shells; sh++)
						thr_wsum_sigma2_noise[sh] += slot.b_wsum_sigma2[sh];

					if (chunk_gpu_prep && imgY < fullY)
					{
						for (int ires = nr_shells; ires < full_shells; ires++)
							thr_wsum_sigma2_noise[ires] += slot.b_highres_sigma2[ires];
					}
					if (chunk_gpu_prep && do_ctf && ctf_premultiplied)
					{
						for (int sh = 0; sh < nr_shells; sh++)
							thr_wsum_ctf2[sh] += slot.b_wsum_ctf2[sh];
					}

					for (int b = 0; b < B; b++)
					{
						const SkipAlignPreparedPart &part = prepared[(size_t)indices[(size_t)(g_begin + chunk_start + b)]];
						double wsum_norm_b = slot.b_norm_corr[b];

						if (imgY < fullY)
						{
							if (chunk_gpu_prep)
							{
								wsum_norm_b += slot.b_highres_Xi2[b];
							}
							else
							{
								for (int ires = nr_shells; ires < full_shells; ires++)
								{
									const RFLOAT pval = DIRECT_A1D_ELEM(part.power_img, ires);
									thr_wsum_sigma2_noise[ires] += pval;
									wsum_norm_b += (double)pval;
								}
							}
						}

						if (do_norm)
						{
							RFLOAT old_norm = DIRECT_A2D_ELEM(baseMLO->exp_metadata, part.metadata_offset, METADATA_NORM);
							old_norm /= baseMLO->mymodel.avg_norm_correction;
							const RFLOAT normcorr = old_norm * sqrt(wsum_norm_b * 2.);
							thr_avg_norm_correction += normcorr;
							DIRECT_A2D_ELEM(baseMLO->exp_metadata, part.metadata_offset, METADATA_NORM) = normcorr;
							if (normcorr > 10.)
							{
								std::cout << " WARNING: norm_correction= " << normcorr
								          << " for particle " << part.part_id << " in group " << part.group_id + 1
								          << "; Are your groups large enough?  Or is the reference on the correct greyscale?" << std::endl;
							}
						}

						if (do_pps)
						{
							const RFLOAT old_kfac = DIRECT_A2D_ELEM(baseMLO->exp_metadata, part.metadata_offset, METADATA_CTF_KFACTOR);
							DIRECT_A2D_ELEM(baseMLO->exp_metadata, part.metadata_offset, METADATA_CTF_KFACTOR) =
								baseMLO->computeUpdatedPerParticleScale(old_kfac, slot.b_XA[b], slot.b_AA[b]);
						}
						else if (do_scale)
						{
							const double csc = (double)part.clamped_scale;
							thr_group_XA[part.group_id] += slot.b_XA[b] / csc;
							thr_group_AA[part.group_id] += slot.b_AA[b] / (csc * csc);
						}

						if (ctf_premultiplied && (!chunk_gpu_prep || !do_ctf))
						{
							const RFLOAT myscale = XMIPP_MAX(0.001, baseMLO->mymodel.scale_correction[part.group_id]);
							if (!chunk_gpu_prep)
							{
								const RFLOAT *fc_src = part.Fctf.data;
								for (int n = 0; n < imgSize; n++)
								{
									const int ires = mresol_src[n];
									if (ires > -1)
										thr_wsum_ctf2[ires] += myscale * fc_src[n];
								}
							}
							else
							{
								// GPU prep with !do_ctf: Fctf is identically 1.0
								for (int n = 0; n < imgSize; n++)
								{
									const int ires = mresol_src[n];
									if (ires > -1)
										thr_wsum_ctf2[ires] += myscale;
								}
							}
						}
					}
				};

				if (num_slots == 2 && num_chunks >= 2)
				{
					// Double-buffered 2-slot ping-pong pipeline:
					// Host pack + H2D + GPU prep/FFT/diff2 of chunk c+1 overlaps GPU wavg_bp of chunk c.
					// Exact deterministic chunk ordering is enforced for host updates and GPU backprojection.
					launchPhaseA(0, 0);
					for (int chunk_idx = 0; chunk_idx < num_chunks; chunk_idx++)
					{
						const int s = chunk_idx & 1;
						const int other = 1 - s;
						computeWeightsAndLaunchPhaseB(
								chunk_idx, s,
								/*wait_prev_bp=*/(chunk_idx > 0), other,
								/*do_real_updates=*/true,
								og_cache.d_bps.getDevicePtr());
						if (chunk_idx > 0)
							finalizePhaseC(chunk_idx - 1, other);
						if (chunk_idx + 1 < num_chunks)
							launchPhaseA(chunk_idx + 1, other);
					}
					finalizePhaseC(num_chunks - 1, (num_chunks - 1) & 1);
				}
				else
				{
					// Single-slot sequential path (RELION_SKIP_ALIGN_DBUF=0, 1 chunk, or tight-VRAM fallback)
					for (int chunk_idx = 0; chunk_idx < num_chunks; chunk_idx++)
					{
						launchPhaseA(chunk_idx, 0);
						computeWeightsAndLaunchPhaseB(
								chunk_idx, 0,
								/*wait_prev_bp=*/false, 0,
								/*do_real_updates=*/true,
								og_cache.d_bps.getDevicePtr());
						finalizePhaseC(chunk_idx, 0);
					}
				}

				// RELION_SKIP_ALIGN_DBUF=2 live self-check: replay chunks 0..1 single-buffered on slot 0
				// (without mutating backprojectors/metadata/accumulators) and compare vs double-buffered snapshots
				if (do_dbuf_verify)
				{
					auto checkVecDbl = [&](const char *label, int cidx, const std::vector<double> &a, const std::vector<double> &b)
					{
						if (a.size() != b.size())
							REPORT_ERROR(std::string("RELION_SKIP_ALIGN_DBUF=2 size mismatch in ") + label);
						double max_err = 0.0;
						for (size_t i = 0; i < a.size(); i++)
						{
							const double va = a[i];
							const double vb = b[i];
							if (!std::isfinite(va) || !std::isfinite(vb))
								REPORT_ERROR(std::string("RELION_SKIP_ALIGN_DBUF=2 non-finite value in ") + label +
										" chunk=" + std::to_string(cidx) + " idx=" + std::to_string(i));
							const double denom = std::max(1.0, std::abs(vb));
							const double err = std::abs(va - vb) / denom;
							if (err > max_err) max_err = err;
						}
						if (max_err > 1e-6)
							REPORT_ERROR(std::string("RELION_SKIP_ALIGN_DBUF=2 mismatch in ") + label +
									" chunk=" + std::to_string(cidx) + " max_err=" + std::to_string(max_err));
					};
					auto checkVecXf = [&](const char *label, int cidx, const std::vector<XFLOAT> &a, const std::vector<XFLOAT> &b)
					{
						if (a.size() != b.size())
							REPORT_ERROR(std::string("RELION_SKIP_ALIGN_DBUF=2 size mismatch in ") + label);
						double max_err = 0.0;
						for (size_t i = 0; i < a.size(); i++)
						{
							const double va = (double)a[i];
							const double vb = (double)b[i];
							if (!std::isfinite(va) || !std::isfinite(vb))
								REPORT_ERROR(std::string("RELION_SKIP_ALIGN_DBUF=2 non-finite value in ") + label +
										" chunk=" + std::to_string(cidx) + " idx=" + std::to_string(i));
							const double denom = std::max(1.0, std::abs(vb));
							const double err = std::abs(va - vb) / denom;
							if (err > max_err) max_err = err;
						}
						if (max_err > 1e-6)
							REPORT_ERROR(std::string("RELION_SKIP_ALIGN_DBUF=2 mismatch in ") + label +
									" chunk=" + std::to_string(cidx) + " max_err=" + std::to_string(max_err));
					};

					for (int cidx = 0; cidx < 2; cidx++)
					{
						launchPhaseA(cidx, 0);
						computeWeightsAndLaunchPhaseB(
								cidx, 0,
								/*wait_prev_bp=*/false, 0,
								/*do_real_updates=*/false,
								/*d_bps_arg=*/NULL);
						DEBUG_HANDLE_ERROR(cudaEventSynchronize(gpu_cache->ev_done[0]));
						DbufChunkSnapshot sbuf_snap;
						captureSnapshot(cidx, 0, sbuf_snap);

						checkVecDbl("diff2", cidx, dbuf_snaps[cidx].diff2, sbuf_snap.diff2);
						checkVecXf("norm_weights", cidx, dbuf_snaps[cidx].norm_weights, sbuf_snap.norm_weights);
						checkVecDbl("wsum_sigma2", cidx, dbuf_snaps[cidx].wsum_sigma2, sbuf_snap.wsum_sigma2);
						checkVecDbl("norm_corr", cidx, dbuf_snaps[cidx].norm_corr, sbuf_snap.norm_corr);
						if (need_xa_aa)
						{
							checkVecDbl("XA", cidx, dbuf_snaps[cidx].XA, sbuf_snap.XA);
							checkVecDbl("AA", cidx, dbuf_snaps[cidx].AA, sbuf_snap.AA);
						}
						if (chunk_gpu_prep && imgY < fullY)
						{
							checkVecDbl("highres_Xi2", cidx, dbuf_snaps[cidx].highres_Xi2, sbuf_snap.highres_Xi2);
							checkVecDbl("highres_sigma2", cidx, dbuf_snaps[cidx].highres_sigma2, sbuf_snap.highres_sigma2);
						}
						if (chunk_gpu_prep && do_ctf && ctf_premultiplied)
							checkVecDbl("wsum_ctf2", cidx, dbuf_snaps[cidx].wsum_ctf2, sbuf_snap.wsum_ctf2);
						checkVecXf("Fimg_nm_r", cidx, dbuf_snaps[cidx].Fimg_nm_r, sbuf_snap.Fimg_nm_r);
						checkVecXf("Fimg_nm_i", cidx, dbuf_snaps[cidx].Fimg_nm_i, sbuf_snap.Fimg_nm_i);
					}
					std::cout << " [RELION_SKIP_ALIGN_DBUF=2] PASS double-buffered vs single-buffered --skip_align (og="
					          << og << ", B_max=" << B_max << ", chunks_checked=2, tol<=1e-6)" << std::endl;
				}

				// Merge per-GPU-thread weighted sums into baseMLO->wsum_model
				#pragma omp critical(SkipAlign_global)
				{
					const int dst_sig_sz = XSIZE(baseMLO->wsum_model.sigma2_noise[og]);
					for (int i = 0; i < full_shells; i++)
					{
						const int i_resam = ROUND(i * remap_image_sizes);
						if (i_resam < dst_sig_sz)
						{
							DIRECT_A1D_ELEM(baseMLO->wsum_model.sigma2_noise[og], i_resam) += thr_wsum_sigma2_noise[i];
							DIRECT_A1D_ELEM(baseMLO->wsum_model.sumw_ctf2[og], i_resam) += thr_wsum_ctf2[i];
						}
					}
					baseMLO->wsum_model.sumw_group[og] += thr_sumw_group;
					if (do_scale)
					{
						for (const auto &gkv : thr_group_XA)
							baseMLO->wsum_model.wsum_signal_product[gkv.first] += gkv.second;
						for (const auto &gkv : thr_group_AA)
							baseMLO->wsum_model.wsum_reference_power[gkv.first] += gkv.second;
					}
					for (int c = 0; c < K; c++)
					{
						baseMLO->wsum_model.pdf_class[c] += thr_wsum_pdf_class[c];
						if (!ref_is_3d)
						{
							XX(baseMLO->wsum_model.prior_offset_class[c]) += thr_wsum_prior_offsetx_class[c];
							YY(baseMLO->wsum_model.prior_offset_class[c]) += thr_wsum_prior_offsety_class[c];
						}
					}
					baseMLO->wsum_model.sigma2_offset += thr_wsum_sigma2_offset;
					if (do_norm)
						baseMLO->wsum_model.avg_norm_correction += thr_avg_norm_correction;
					baseMLO->wsum_model.LL += thr_sum_dLL;
					baseMLO->wsum_model.ave_Pmax += thr_sum_Pmax;
				}
			}
			catch (RelionError XE)
			{
				#pragma omp critical(SkipAlign_global)
				{
					if (baseMLO->threadException == NULL)
					{
						RelionError *gE = new RelionError(XE.msg, XE.file, XE.line);
						gE->msg = XE.msg;
						baseMLO->threadException = gE;
					}
				}
			}
			catch (const std::exception &e)
			{
				#pragma omp critical(SkipAlign_global)
				{
					if (baseMLO->threadException == NULL)
					{
						RelionError *gE = new RelionError(std::string(e.what()), __FILE__, __LINE__);
						baseMLO->threadException = gE;
					}
				}
			}
			if (bundle != NULL && bundle->allocator != NULL)
				bundle->allocator->flushThreadCache();
		} // end active_gpus

		if (baseMLO->threadException != NULL)
			return;
	} // end og_groups
}

