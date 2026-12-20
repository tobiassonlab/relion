#ifndef CUDA_ML_OPTIMISER_H_
#define CUDA_ML_OPTIMISER_H_

#include "src/mpi.h"
#include "src/ml_optimiser.h"
#include "src/acc/cuda/cuda_mem_utils.h"
#include "src/acc/acc_projector_plan.h"
#include "src/acc/acc_projector.h"
#include "src/acc/acc_backprojector.h"
#include "src/acc/cuda/cuda_fft.h"
#include "src/acc/cuda/cuda_benchmark_utils.h"
#include <stack>
//#include <cufft.h>

#include "src/acc/acc_ml_optimiser.h"
#include "src/acc/acc_ptr.h"
#ifndef ACC_DOUBLE_PRECISION
#include "src/acc/cuda/a2_prior_cache.h"
#endif
#include <memory>

class MlDeviceBundle
{
public:

	//The CUDA accelerated projector set
	std::vector< AccProjector > projectors;

	//The CUDA accelerated back-projector set
	std::vector< AccBackprojector > backprojectors;

	//Used for precalculations of projection setup
	CudaCustomAllocator *allocator;

	//Used for precalculations of projection setup
	bool generateProjectionPlanOnTheFly;

	std::vector< AccProjectorPlan > coarseProjectionPlans;

	MlOptimiser *baseMLO;

	int device_id;
	int compute_capability_major;

	int rank_shared_count;

	// I103: device copies of the multi-body overlap projectors (PPref[nr_bodies..]) for the I72-G1 GPU other-body
	// sum, in a compact layout: row (z, y) keeps x = 0 .. len-1, where len is one past the last voxel whose double
	// value is not +0.0. Every voxel beyond is +0.0f in the full (texture) copy too, so fetches return identical values
	// while the zero corners of the Fourier box (about half of it) take no memory. Body entries stay empty: the body
	// projectors are the textures in `projectors`.
	struct I103Packed
	{
		float2 *d;
		unsigned long long *off;
		unsigned *len;
		int xdim, ydim, zdim, yinit, zinit;
		size_t bytes;
		I103Packed() : d(NULL), off(NULL), len(NULL), xdim(0), ydim(0), zdim(0), yinit(0), zinit(0), bytes(0) {}
	};
	std::vector<I103Packed> i103Pk;
	const I103Packed *i103Packed(int e) const
	{
		return (e >= 0 && e < (int)i103Pk.size() && i103Pk[e].d != NULL) ? &i103Pk[e] : NULL;
	}
	// RELION_I103_OVERLAP_UPLOAD: 0 = body projectors only (stock), 1 = compact overlap copies (default),
	// 2 = overlap variants as full textures, 3 = both, with a per-call bit comparison of the two GPU sums.
	static int i103Mode();
	static void i103CheckCount(bool equal);
	// Upload the compact overlap copies if they fit next to everything already allocated on this GPU, leaving room for
	// the E-step pool of `threads` worker threads on this device. Call once all fixed-size objects of every follower
	// sharing the GPU exist (MPI: after the post-setup barrier).
	void i103UploadOverlap(int threads);
	// Pool reserve for the E-step: the pool peak recorded for this device in an earlier iteration, scaled to the
	// current image size, else a model fitted on Ada (128 MiB + 1.25 KiB per thread and full-size pixel); >= 1 GiB.
	size_t i103PoolReserve(int threads) const;
	// Record this bundle's pool peak at the end of the E-step (feeds i103PoolReserve in later iterations).
	void i103NotePoolPeak() const;
	void i103FreeOverlap();
	size_t i103OverlapBytes() const;
	int i103FullSize() const;

	bool haveWarnedRefinementMem;

	// Opaque per-iteration GPU cache for --skip_align (cleared before allocator leak checks & in destructor)
	void *skipAlignCache;
	// Opaque per-iteration shared projection cache for A2 batched coarse scoring
	void *a2cache;
	// Opaque per-iteration shared multi-class 2D projection cache for A2-2D batched coarse scoring
	void *a2_2dcache;

#ifdef RELION_CUDA_FLOAT2_TEX
	// Packed 2D layered texture for multi-class Class2D coarse diff2 (single launch across all active classes)
	cudaArray_t layered2DArray;
	cudaTextureObject_t layered2DTex;
	int layered2DX;
	int layered2DY;
	int layered2DLayers;
	int layered2DInitY;
	int layered2DMaxR;
	XFLOAT layered2DPadFactor;
	bool layered2DValid;
	uint64_t layered2DGen;

	void buildLayered2DProjector();
	void clearLayered2DProjector();
#endif

	MlDeviceBundle(MlOptimiser *baseMLOptimiser):
			baseMLO(baseMLOptimiser),
			generateProjectionPlanOnTheFly(false),
			rank_shared_count(1),
			device_id(-1),
			compute_capability_major(0),
			haveWarnedRefinementMem(false),
			allocator(NULL),
			skipAlignCache(NULL),
			a2cache(NULL),
			a2_2dcache(NULL)
#ifdef RELION_CUDA_FLOAT2_TEX
			, layered2DArray(0),
			layered2DTex(0),
			layered2DX(0),
			layered2DY(0),
			layered2DLayers(0),
			layered2DInitY(0),
			layered2DMaxR(0),
			layered2DPadFactor((XFLOAT)0),
			layered2DValid(false),
			layered2DGen(0)
#endif
	{};

	void setDevice(int did)
	{
		device_id = did;
	}

	size_t checkFixedSizedObjects(int shares);
	void setupFixedSizedObjects();
	void setupTunableSizedObjects(size_t allocationSize);
	// I103: number of PPref entries to upload (multi-body: body projectors, plus the overlap variants when they fit)
	unsigned i103ProjectorCount();
	void uploadProjectors(const std::vector<bool> *skip_direct_uploaded = NULL);
	void rebuildCoarseProjectionPlans();
	void prepareForNextIteration(const std::vector<bool> *uploaded_gpu_direct = NULL);
#ifdef RELION_CUDA_FLOAT2_TEX
	void prepareProjectorTexturesForDirectUpload(int current_size, std::vector<void*> &out_tex_arrays_3d);
	bool prepareProjectorTexturesForDirectUpload2D(int current_size,
	                                               std::vector<void*> &out_tex2d_ptrs,
	                                               std::vector<size_t> &out_tex2d_pitches,
	                                               void *&out_layered_array,
	                                               int &out_xdim, int &out_ydim);
#endif

	void syncAllBackprojects()
	{
		DEBUG_HANDLE_ERROR(cudaDeviceSynchronize());
	}

	void clearSkipAlignCache();
	void a2ReleaseCache();
	void a2_2dReleaseCache();

	~MlDeviceBundle()
	{
		int prevDev = -1;
		bool switchedDev = false;
		if (device_id >= 0)
		{
			if (cudaGetDevice(&prevDev) == cudaSuccess)
			{
				if (prevDev != device_id)
				{
					if (cudaSetDevice(device_id) == cudaSuccess)
						switchedDev = true;
					else
						cudaGetLastError();
				}
			}
			else
			{
				cudaGetLastError();
				prevDev = -1;
			}
		}
		clearSkipAlignCache();
		a2ReleaseCache();
		a2_2dReleaseCache();
#ifdef RELION_CUDA_FLOAT2_TEX
		clearLayered2DProjector();
#endif
		i103FreeOverlap();
		projectors.clear();
		backprojectors.clear();
		coarseProjectionPlans.clear();
		//Delete this lastly
		delete allocator;
		if (switchedDev && prevDev >= 0)
		{
			if (cudaSetDevice(prevDev) != cudaSuccess)
				cudaGetLastError();
		}
	}

};
class MlOptimiserCuda
{
public:
	// transformer as holder for reuse of fftw_plans
	FourierTransformer transformer;

   //Class streams ( for concurrent scheduling of class-specific kernels)
	std::vector< cudaStream_t > classStreams;
	std::vector< cudaEvent_t > classEvents;
	cudaEvent_t mainEvent;
	cudaError_t errorStatus;

	CudaFFT transformer1;
	CudaFFT transformer2;

	MlOptimiser *baseMLO;

	bool refIs3D;
	bool dataIs3D;
    bool shiftsIs3D;

	int device_id;

	MlDeviceBundle *bundle;

	//Used for precalculations of projection setup
	CudaCustomAllocator *allocator;

	//Used for precalculations of projection setup
	bool generateProjectionPlanOnTheFly;

	// Per-worker A2 cuBLAS/cuBLASLt state, fd2fine workspace, orientation prior cache, and H7-S10/H14 caches
	void *a2thread;
	void *fd2ws;
#ifndef ACC_DOUBLE_PRECISION
	A2PriorCache priorCache;
#endif
	std::shared_ptr<void> s10minv;
	std::shared_ptr<void> h14shells;


#ifdef TIMING_FILES
	relion_timer timer;
#endif

	MlOptimiserCuda(MlOptimiser *baseMLOptimiser, MlDeviceBundle* bundle, const char * timing_fnm) :
			baseMLO(baseMLOptimiser),
			transformer1(cudaStreamPerThread, bundle->allocator, baseMLOptimiser->mymodel.data_dim),
			transformer2(cudaStreamPerThread, bundle->allocator, baseMLOptimiser->mymodel.data_dim),
			refIs3D(baseMLO->mymodel.ref_dim == 3),
			dataIs3D(baseMLO->mymodel.data_dim == 3),
            shiftsIs3D(baseMLO->mymodel.data_dim == 3 || baseMLO->mydata.is_tomo),
			bundle(bundle),
			device_id(bundle->device_id),
#ifdef TIMING_FILES
			timer(timing_fnm),
#endif
			errorStatus((cudaError_t)0),
			mainEvent(0),
			allocator(bundle->allocator),
			generateProjectionPlanOnTheFly(bundle->generateProjectionPlanOnTheFly),
			a2thread(NULL),
			fd2ws(NULL)
	{};

	void resetData();
	void refreshForNextIteration();
	void a2ReleaseThread();
	void fd2ReleaseThread();

	void releaseIterationCaches()
	{
		int prevDev = -1;
		bool switchedDev = false;
		if (device_id >= 0)
		{
			if (cudaGetDevice(&prevDev) == cudaSuccess)
			{
				if (prevDev != device_id)
				{
					if (cudaSetDevice(device_id) == cudaSuccess)
						switchedDev = true;
					else
						cudaGetLastError();
				}
			}
			else
			{
				cudaGetLastError();
				prevDev = -1;
			}
		}
		a2ReleaseThread();
		fd2ReleaseThread();
#ifndef ACC_DOUBLE_PRECISION
		priorCache.release();
#endif
		s10minv.reset();
		h14shells.reset();
		if (allocator != NULL)
			allocator->flushThreadCache();
		if (switchedDev && prevDev >= 0)
		{
			if (cudaSetDevice(prevDev) != cudaSuccess)
				cudaGetLastError();
		}
	}

	void doThreadExpectationSomeParticles(int thread_id);

	~MlOptimiserCuda()
	{
		releaseIterationCaches();
		int prevDev = -1;
		bool switchedDev = false;
		if (device_id >= 0)
		{
			if (cudaGetDevice(&prevDev) == cudaSuccess)
			{
				if (prevDev != device_id)
				{
					if (cudaSetDevice(device_id) == cudaSuccess)
						switchedDev = true;
					else
						cudaGetLastError();
				}
			}
			else
			{
				cudaGetLastError();
				prevDev = -1;
			}
		}
		for (size_t i = 0; i < classStreams.size(); i++)
			if (classStreams[i] != NULL)
				if (cudaStreamDestroy(classStreams[i]) != cudaSuccess)
					cudaGetLastError();
		for (size_t i = 0; i < classEvents.size(); i++)
			if (classEvents[i] != 0)
				if (cudaEventDestroy(classEvents[i]) != cudaSuccess)
					cudaGetLastError();
		if (mainEvent != 0)
			if (cudaEventDestroy(mainEvent) != cudaSuccess)
				cudaGetLastError();
		transformer1.clear();
		transformer2.clear();
		if (switchedDev && prevDev >= 0)
		{
			if (cudaSetDevice(prevDev) != cudaSuccess)
				cudaGetLastError();
		}
	}

	CudaCustomAllocator *getAllocator()	
	{
		return (bundle->allocator);
	};
	
};

void cudaExpectationSomeParticlesSkipAlign(MlOptimiser *baseMLO, long int my_first_part_id, long int my_last_part_id);

#endif
