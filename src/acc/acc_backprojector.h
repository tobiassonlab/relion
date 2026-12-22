#ifndef ACC_BACKPROJECTOR_H_
#define ACC_BACKPROJECTOR_H_

#ifdef _CUDA_ENABLED
#  include <cuda_runtime.h>
using deviceStream_t = cudaStream_t;
#elif _HIP_ENABLED
#  include <hip/hip_runtime.h>
using deviceStream_t = hipStream_t;
#elif _SYCL_ENABLED
#  include "src/acc/sycl/sycl_virtual_dev.h"
using deviceStream_t = virtualSYCL*;
#else
using deviceStream_t = float;
#endif
#include "src/complex.h"
#include "src/acc/settings.h"
#include "src/acc/acc_ptr.h"
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
#include <utility>
#include <vector>
#include "src/acc/cuda/bp_compact.h"
#endif

#ifdef ALTCPU
#  include <tbb/spin_mutex.h>
#endif

class AccBackprojector
{

public:
	int mdlX, mdlY, mdlZ,
	    mdlInitY, mdlInitZ,
	    maxR, maxR2;
	XFLOAT padding_factor;
	size_t mdlXYZ;

#ifdef ALTCPU
	tbb::spin_mutex *mutexes;
#endif

	size_t allocaton_size;
	size_t voxelCount;

	XFLOAT *d_mdlReal, *d_mdlImag, *d_mdlWeight;

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	float4 *d_inner;
	int innerR, innerRep, innerNrBproj;
	size_t innerXYZ;
	bpcompact::BpCompactPlane *d_compactPlanes;
	size_t compactXYZ;
	bool compactAllowed;
	std::vector<bpcompact::BpCompactHostPlane> compactHostPlanes;
#endif

	deviceStream_t stream;

public:

	AccBackprojector():
				mdlX(0), mdlY(0), mdlZ(0), mdlXYZ(0),
				mdlInitY(0), mdlInitZ(0),
				maxR(0), maxR2(0),
				padding_factor(0),
				allocaton_size(0), voxelCount(0),
				d_mdlReal(NULL), d_mdlImag(NULL), d_mdlWeight(NULL),
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
				d_inner(NULL), innerR(0), innerRep(1), innerNrBproj(1), innerXYZ(0),
				d_compactPlanes(NULL), compactXYZ(0), compactAllowed(false),
#endif
				stream(0)
#ifdef ALTCPU
				, mutexes(0)
#endif
	{}

	AccBackprojector(const AccBackprojector &) = delete;
	AccBackprojector &operator=(const AccBackprojector &) = delete;

	AccBackprojector(AccBackprojector &&other) noexcept:
				mdlX(other.mdlX), mdlY(other.mdlY), mdlZ(other.mdlZ),
				mdlInitY(other.mdlInitY), mdlInitZ(other.mdlInitZ),
				maxR(other.maxR), maxR2(other.maxR2),
				padding_factor(other.padding_factor),
				mdlXYZ(other.mdlXYZ),
#ifdef ALTCPU
				mutexes(other.mutexes),
#endif
				allocaton_size(other.allocaton_size), voxelCount(other.voxelCount),
				d_mdlReal(other.d_mdlReal), d_mdlImag(other.d_mdlImag), d_mdlWeight(other.d_mdlWeight),
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
				d_inner(other.d_inner), innerR(other.innerR), innerRep(other.innerRep),
				innerNrBproj(other.innerNrBproj), innerXYZ(other.innerXYZ),
				d_compactPlanes(other.d_compactPlanes), compactXYZ(other.compactXYZ),
				compactAllowed(other.compactAllowed),
				compactHostPlanes(std::move(other.compactHostPlanes)),
#endif
				stream(other.stream)
	{
		other.mdlX = other.mdlY = other.mdlZ = 0;
		other.mdlInitY = other.mdlInitZ = other.maxR = other.maxR2 = 0;
		other.padding_factor = 0;
		other.mdlXYZ = 0;
		other.allocaton_size = 0;
		other.voxelCount = 0;
		other.d_mdlReal = other.d_mdlImag = other.d_mdlWeight = NULL;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
		other.d_inner = NULL;
		other.innerR = 0;
		other.innerRep = 1;
		other.innerNrBproj = 1;
		other.innerXYZ = 0;
		other.d_compactPlanes = NULL;
		other.compactXYZ = 0;
		other.compactAllowed = false;
		other.compactHostPlanes.clear();
#endif
		other.stream = 0;
#ifdef ALTCPU
		other.mutexes = NULL;
#endif
	}

	AccBackprojector &operator=(AccBackprojector &&other) noexcept
	{
		if (this != &other)
		{
			clear();
			mdlX = other.mdlX;
			mdlY = other.mdlY;
			mdlZ = other.mdlZ;
			mdlInitY = other.mdlInitY;
			mdlInitZ = other.mdlInitZ;
			maxR = other.maxR;
			maxR2 = other.maxR2;
			padding_factor = other.padding_factor;
			mdlXYZ = other.mdlXYZ;
			allocaton_size = other.allocaton_size;
			voxelCount = other.voxelCount;
			d_mdlReal = other.d_mdlReal;
			d_mdlImag = other.d_mdlImag;
			d_mdlWeight = other.d_mdlWeight;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			d_inner = other.d_inner;
			innerR = other.innerR;
			innerRep = other.innerRep;
			innerNrBproj = other.innerNrBproj;
			innerXYZ = other.innerXYZ;
			d_compactPlanes = other.d_compactPlanes;
			compactXYZ = other.compactXYZ;
			compactAllowed = other.compactAllowed;
			compactHostPlanes = std::move(other.compactHostPlanes);
#endif
			stream = other.stream;
#ifdef ALTCPU
			mutexes = other.mutexes;
			other.mutexes = NULL;
#endif
			other.mdlX = other.mdlY = other.mdlZ = 0;
			other.mdlInitY = other.mdlInitZ = other.maxR = other.maxR2 = 0;
			other.padding_factor = 0;
			other.mdlXYZ = 0;
			other.allocaton_size = 0;
			other.voxelCount = 0;
			other.d_mdlReal = other.d_mdlImag = other.d_mdlWeight = NULL;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			other.d_inner = NULL;
			other.innerR = 0;
			other.innerRep = 1;
			other.innerNrBproj = 1;
			other.innerXYZ = 0;
			other.d_compactPlanes = NULL;
			other.compactXYZ = 0;
			other.compactAllowed = false;
			other.compactHostPlanes.clear();
#endif
			other.stream = 0;
		}
		return *this;
	}

	size_t setMdlDim(
#ifdef _SYCL_ENABLED
			deviceStream_t dev,
#endif
			int xdim, int ydim, int zdim,
			int inity, int initz,
			int max_r, XFLOAT paddingFactor);

	void initMdl();
	void resetMdl();

	void backproject(
			XFLOAT *d_imgs_nomask_real,
			XFLOAT *d_imgs_nomask_imag,
			XFLOAT *trans_x,
			XFLOAT *trans_y,
			XFLOAT *trans_z,
			XFLOAT* d_weights,
			XFLOAT* d_Minvsigma2s,
			XFLOAT* d_ctfs,
			unsigned long translation_num,
			XFLOAT significant_weight,
			XFLOAT weight_norm,
			XFLOAT *d_eulers,
			int imgX,
			int imgY,
			int imgZ,
			unsigned long imageCount,
			bool data_is_3D,
			deviceStream_t optStream);

	void getMdlData(XFLOAT *real, XFLOAT *imag, XFLOAT * weights);
	void getDeviceMdlData(XFLOAT *real, XFLOAT *imag, XFLOAT * weights);
	void flushInnerToMdl();
	void getMdlDataPtrs(XFLOAT *& real, XFLOAT *& imag, XFLOAT *& weights);

	bool isCompact() const
	{
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
		return (d_compactPlanes != NULL && compactXYZ > 0);
#else
		return false;
#endif
	}

	size_t deviceVoxelCount() const
	{
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
		return isCompact() ? compactXYZ : mdlXYZ;
#else
		return mdlXYZ;
#endif
	}

	void setCompactAllowed(bool v)
	{
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
		compactAllowed = v;
#else
		(void)v;
#endif
	}

	void setStream(deviceStream_t s) { stream = s; }
	deviceStream_t getStream() { return stream; }

	void setInnerBprojCountHint(int n)
	{
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
		innerNrBproj = (n > 0) ? n : 1;
#else
		(void)n;
#endif
	}

	void clear();

	~AccBackprojector();
};

#endif
