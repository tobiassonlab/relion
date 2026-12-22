// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * GPU FP64 cuFFT acceleration for 3D BackProjector::reconstruct()
 * (Phase A: iterative gridding preweighting; Phase B: Fourier windowing,
 *  CenterFFTbySign, inverse 3D FFT, real-space windowing, softMaskOutsideMap,
 *  and griddingCorrect).
 *
 * Strictly FP64 math matching CPU FFTW BackProjector::reconstruct().
 * Independently falls back to CPU on insufficient VRAM or any CUDA/cuFFT error.
 *
 ***************************************************************************/
#ifndef CUDA_RECONSTRUCT_H_
#define CUDA_RECONSTRUCT_H_

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>
#include "src/macros.h"
#include "src/complex.h"

#ifdef _CUDA_ENABLED

/**
 * Runtime toggle for Z-slab partitioned 2D->3D FP64 GPU backprojection (SPA-U4):
 *   0 = single-pass full-volume GPU backprojection only (CPU fallback if volume exceeds VRAM)
 *   1 = automatic Z-slab partitioned GPU backprojection when volume exceeds VRAM [default]
 *   2 = live self-check forcing num_slabs=2 on a fitting volume and comparing vs num_slabs=1 (tol <= 1e-12)
 * Forced to 0 when RELION_STOCK_PARITY=1.
 */
inline int cudaReconBpSlabMode()
{
	static const int mode = []() -> int {
		const char *sp = std::getenv("RELION_STOCK_PARITY");
		if (sp != NULL && sp[0] != '\0' && std::atoi(sp) != 0)
			return 0;
		const char *env = std::getenv("RELION_RECON_BP_SLAB");
		if (env == NULL || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

/**
 * Per-physical-GPU RAII System V semaphore serializing heavy cuFFT operations on the same
 * physical GPU across processes/MPI ranks belonging to the same UID.
 * Hashes cudaDeviceGetPCIBusId (never logical dev_id) so CUDA_VISIBLE_DEVICES remapping
 * never causes false serialization or missed contention.
 */
class CudaDeviceSemGuard
{
public:
	CudaDeviceSemGuard() : semid_(-1), locked_(false) {}
	~CudaDeviceSemGuard();
	CudaDeviceSemGuard(const CudaDeviceSemGuard &) = delete;
	CudaDeviceSemGuard &operator=(const CudaDeviceSemGuard &) = delete;

	bool lock(int dev_id, uint32_t magic = 0x5245434Eu);
	void unlock();
	bool locked() const { return locked_; }

private:
	int semid_;
	bool locked_;
};

/**
 * Resolve RELION-style --gpu device list string ("", "default", "--...", "0", "0:1", "0,1")
 * against visible CUDA devices. Only call when GPU execution is explicitly requested.
 * Returns true and populates devices_out on success.
 */
bool cudaResolveGpuDevices(const std::string &gpu_ids, std::vector<int> &devices_out);

/**
 * RAII helper to switch to a target CUDA device (when enable == true) and restore the
 * previous device on destruction. Strictly touches ZERO CUDA APIs when enable == false.
 */
class ScopedCudaDeviceGuard
{
public:
	ScopedCudaDeviceGuard(bool enable, int dev_id);
	~ScopedCudaDeviceGuard();
	bool ok() const { return ok_; }
private:
	bool enabled_;
	bool has_prev_;
	int prev_dev_;
	int target_dev_;
	bool ok_;
};

/**
 * Exact-FP64 GPU 2D->3D backprojection session for relion_reconstruct / relion_reconstruct_mpi.
 * Performs batched 2D CUFFT_D2Z, CenterFFTbySign, Fourier phase shift, optics-group
 * demodulatePhase / divideByMtf, exact CTF::getFftwImage, FOM weighting, and exact FP64
 * trilinear / nearest-neighbour 2D->3D Fourier scatter using double-buffered pinned host staging.
 */
struct CudaBp2DParticleParams
{
	double a00, a01;
	double a10, a11;
	double a20, a21;
	double twopi_xshift, twopi_yshift;
	int has_shift;
	int og_idx;
	int ctf_premultiplied;
	int _pad0;
	double K1_Axx, K1_2Axy, K1_Ayy, K2, gamma_const, K4, scale, dose;
	double inv_s_angpix;
	double fom;
};

struct CudaBp2DOpticsHost
{
	const RFLOAT *gamma_offset; // [s * sh] or NULL
	const Complex *phase_corr;  // [s * sh] (unconjugated as returned by getPhaseCorrection) or NULL
	const RFLOAT *mtf_img;      // [s * sh] or NULL
	int has_mag;
	double m00, m01, m10, m11;
};

struct CudaBp2DConfig
{
	int gpu_dev_id;
	size_t min_free_bytes;
	int box_size;          // even square 2D image dimension s
	int vol_xdim;          // backprojector.data.xdim
	int vol_ydim;          // backprojector.data.ydim
	int vol_zdim;          // backprojector.data.zdim
	int vol_start_y;       // STARTINGY(backprojector.data)
	int vol_start_z;       // STARTINGZ(backprojector.data)
	int max_r2;            // ROUND(r_max * padding_factor)^2
	int min_r2_nn;         // ROUND(r_min_nn * padding_factor)^2
	int is_trilinear;      // 1 = TRILINEAR, 0 = NEAREST_NEIGHBOUR
	int do_ctf;
	int do_ignore_optics;
	int ctf_phase_flipped;
	int only_flip_phases;
	int intact_ctf_first_peak;
	int do_fom_weighting;
	const RFLOAT *avg_mtf; // [s * sh] shared across optics groups (when any og has mtf_img), else NULL
	int force_num_slabs;   // 0 = auto, >= 2 = force at least N slabs (used by RELION_RECON_BP_SLAB=2 self-check)
};

struct CudaBackproject2DContext;

CudaBackproject2DContext *cudaBackproject2DCreate(
	const CudaBp2DConfig &cfg,
	const CudaBp2DOpticsHost *optics,
	int num_optics,
	int &out_batch_cap,
	std::string &fail_reason);

int cudaBackproject2DGetNumSlabs(const CudaBackproject2DContext *ctx);

void cudaBackproject2DGetSlabRange(
	const CudaBackproject2DContext *ctx,
	int slab_idx,
	int &z_start,
	int &z_end);

bool cudaBackproject2DBeginSlab(
	CudaBackproject2DContext *ctx,
	int slab_idx);

double *cudaBackproject2DAcquireSlot(
	CudaBackproject2DContext *ctx,
	int slot,
	CudaBp2DParticleParams **out_params);

bool cudaBackproject2DSubmitSlot(
	CudaBackproject2DContext *ctx,
	int slot,
	int n_particles);

bool cudaBackproject2DFinishSlabAndCopy(
	CudaBackproject2DContext *ctx,
	int slab_idx,
	Complex *h_data,
	RFLOAT *h_weight,
	size_t vol_elems);

bool cudaBackproject2DFinishAndCopy(
	CudaBackproject2DContext *ctx,
	Complex *h_data,
	RFLOAT *h_weight,
	size_t vol_elems);

void cudaBackproject2DDestroy(CudaBackproject2DContext *ctx);

/**
 * Phase A: Iterative gridding preweighting on GPU in exact FP64 using in-place
 * CUFFT_Z2D / CUFFT_D2Z plans.
 *
 * Inputs:
 *   h_Fweight       : (pad_size, pad_size, pad_size/2 + 1) real array (already divided by normalise)
 *   pad_size        : padded Fourier dimension (odd)
 *   max_r2          : ROUND(r_max * padding_factor)^2
 *   max_iter        : max_iter_preweight (> 0)
 *   h_blob_lut      : precomputed tab_ftblob(sqrt(r2)/(ori_size*pad)) / tab_ftblob(0)
 *   blob_lut_size   : number of entries in h_blob_lut
 *   gpu_dev_id      : CUDA device index
 *   min_free_bytes  : free GPU memory reserve to honor (e.g. requested_free_gpu_memory)
 *
 * Output:
 *   h_Fnewweight    : (pad_size, pad_size, pad_size/2 + 1) double array
 *
 * Returns true on success; returns false (with clean GPU state) if CPU fallback should be used.
 */
bool cudaReconstructPreweight3D(
	const RFLOAT *h_Fweight,
	int pad_size,
	int max_r2,
	int max_iter,
	const double *h_blob_lut,
	size_t blob_lut_size,
	double *h_Fnewweight,
	int gpu_dev_id,
	size_t min_free_bytes);

/**
 * Phase B: windowFourierTransform + CenterFFTbySign + CUFFT_Z2D + real-space
 * window + 1/normfft + exact FP64 softMaskOutsideMap + griddingCorrect on GPU.
 *
 * Inputs:
 *   h_Fconv         : (pad_size, pad_size, pad_size/2 + 1) complex array
 *   pad_size        : input Fourier dimension
 *   padoridim       : even target padded real-space dimension
 *   ori_size        : output real-space box size
 *   padding_factor  : padding factor (for griddingCorrect)
 *   normfft         : FFT normalization divisor (padding_factor^3 [* ori_size])
 *   is_nn_grid      : true if (interpolator == NEAREST_NEIGHBOUR && r_min_nn == 0), else trilinear sinc^2
 *   gpu_dev_id      : CUDA device index
 *   min_free_bytes  : free GPU memory reserve to honor
 *
 * Output:
 *   h_vol_out       : (ori_size, ori_size, ori_size) RFLOAT real-space volume
 *
 * Returns true on success; returns false (with clean GPU state) if CPU fallback should be used.
 */
bool cudaReconstructWindowToRealSpace3D(
	const Complex *h_Fconv,
	int pad_size,
	int padoridim,
	int ori_size,
	double padding_factor,
	double normfft,
	bool is_nn_grid,
	RFLOAT *h_vol_out,
	int gpu_dev_id,
	size_t min_free_bytes,
	bool do_gridding_correct = true);

/**
 * Exact FP64 GPU gradient reconstruction for 3D BackProjector::reconstructGrad().
 * Leaves h_vol_out untouched on any failure so CPU fallback is always exact.
 */
bool cudaReconstructGrad3D(
	const RFLOAT *h_vol_in,
	const Complex *h_grad_data,
	int ori_size,
	int pad_size,
	int padoridim,
	double padding_factor,
	double normfft,
	int max_r2,
	int r_max,
	double grad_stepsize,
	double tau2_fudge,
	bool use_fsc,
	const RFLOAT *h_fsc_spectrum,
	int fsc_len,
	const RFLOAT *h_mom1_noise_power,
	int mom1_noise_len,
	RFLOAT *h_vol_out,
	int gpu_dev_id,
	size_t min_free_bytes);

/**
 * Convert device Complex array (FP64 or FP32) to float2 on device and copy
 * directly into a pre-allocated 3D cudaArray_t (DeviceToDevice).
 */
bool cudaConvertComplexDoubleToFloat2AndCopy3DArray(
	const Complex *d_src,
	void *dst_cuda_array,
	int xdim,
	int ydim,
	int zdim);

/**
 * Exact FP64 GPU point-group symmetrisation for 3D BackProjector::applyPointGroupSymmetry()
 * (I49-S3, adapted from genisvalentin/relion). Multi-GPU and OpenMP thread-safe.
 * Leaves h_data / h_weight untouched on any failure so CPU fallback is always exact.
 */
bool cudaApplyPointGroupSymmetry3D(
	Complex *h_data,
	RFLOAT *h_weight,
	int xdim,
	int ydim,
	int zdim,
	long int start_y,
	long int start_z,
	int rmax2,
	const double *h_R_mats,
	int nops,
	int gpu_dev_id,
	size_t min_free_bytes,
	int nr_threads = 0);

#endif // _CUDA_ENABLED

#endif // CUDA_RECONSTRUCT_H_
