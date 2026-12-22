// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 * Wave F-C: GPU-Resident Multi-GPU VDAM M-Step, Multi-GPU Direct-PPref P2P
 * Broadcast, Persistent cuFFT/Scratch Caches, and VDAM Trim Gating.
 *
 * All runtime toggles support 0 (disabled), 1 (enabled, default), 2 (self-check):
 *   - RELION_DIRECT_PPREF_MGPU = 0|1|2 (default 1)
 *   - RELION_VDAM_GPU_MSTEP    = 0|1|2 (default 1)
 *   - RELION_VDAM_SKIP_TRIM    = 0|1   (default 1)
 *   - RELION_GPU_PART_PREP_2D  = 0|1|2 (default 1)
 ***************************************************************************/
#ifndef VDAM_GPU_MSTEP_H_
#define VDAM_GPU_MSTEP_H_

#include <cstddef>
#include <cstdint>
#include <vector>
#include "src/macros.h"
#include "src/complex.h"

#ifdef _CUDA_ENABLED

namespace vdam_mstep {

// ---------------------- Runtime Feature Toggles ----------------------

// Multi-GPU direct-PPref + P2P broadcast: 0=off, 1=on (default), 2=on+verify
int directPPrefMgpuMode();

// GPU-resident VDAM M-step & persistent cudaReconstructGrad3D scratch: 0=off, 1=on (default), 2=on+verify
int vdamGpuMstepMode();

// Skip redundant trimIdleSlabs() on non-resize VDAM iterations when >30% VRAM free: 0=off, 1=on (default)
int vdamSkipTrimMode();

// 2D GPU particle prep diagnostic/toggle: 0=off, 1=on (default), 2=on+log
int gpuPartPrep2dMode();

// Returns true if trimIdleSlabs() should run on this device (respects RELION_VDAM_SKIP_TRIM).
bool shouldTrimSlabsForVdam(int device_id, bool dim_changed);

// ---------------------- Multi-GPU Direct-PPref P2P Broadcast ----------------------

// Copy a 3D float2 cudaArray_t from src_dev to each (dst_devs[i], dst_arrays[i]).
// Uses peer-to-peer cudaMemcpy3DPeerAsync when available, falling back to cached pinned host staging.
bool broadcast3DTextureArray(
    int src_dev,
    void *src_cuda_array,
    const std::vector<int> &dst_devs,
    const std::vector<void*> &dst_cuda_arrays,
    int xdim,
    int ydim,
    int zdim);

// Read back a 3D float2 cudaArray_t from dev_id to host buffer (size = xdim*ydim*zdim*2 floats).
// Used by RELION_DIRECT_PPREF_MGPU=2 verification.
bool readback3DTextureArray(
    int dev_id,
    void *cuda_array,
    int xdim,
    int ydim,
    int zdim,
    std::vector<float> &out_xy_interleaved);

// Read back a 2D pitched float2 device texture from dev_id to host buffer (size = xdim*ydim*2 floats).
bool readback2DTexturePitched(
    int dev_id,
    void *tex2d_ptr,
    size_t pitch_bytes,
    int xdim,
    int ydim,
    std::vector<float> &out_xy_interleaved);

// ---------------------- Persistent 3D cuFFT Plan + Scratch Cache ----------------------
// Used by cudaReconstructGrad3D and Projector::computeFourierTransformMap to eliminate
// per-iteration cudaMalloc/cudaFree/cufftMakePlanMany64 churn.

struct PersistentGrad3DScratch {
    int dev_id = -1;
    void *stream = nullptr; // cudaStream_t
    double *d_vol = nullptr;
    size_t cap_vol_bytes = 0;
    void *d_buf = nullptr;
    size_t cap_buf_bytes = 0;
    void *d_work = nullptr;
    size_t cap_work_bytes = 0;
    void *d_ppref = nullptr;
    size_t cap_ppref_bytes = 0;
    void *d_grad = nullptr;
    size_t cap_grad_bytes = 0;
    double *d_small = nullptr; // [prev_power, counter, fsc_est, bg_accum]
    size_t cap_small_bytes = 0;
    void *d_f2 = nullptr; // float2 staging for direct 3D texture upload
    size_t cap_f2_bytes = 0;
};

// Persistent exact FP64 cudaReconstructGrad3D using cached plans + cached scratch + async stream.
bool cudaReconstructGrad3DPersistent(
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

// Persistent cached 3D Projector::computeFourierTransformMap (exact FP64 parity).
// If dst_tex_array_3d != nullptr, directly converts to float2 and copies into dst_tex_array_3d
// without D2H of h_data_out.
bool cudaProjectorComputeFT3DPersistent(
    const RFLOAT *h_vol_in,
    int ori_size,
    int padoridim,
    int pad_size,
    double padding_factor,
    double normfft,
    int max_r2,
    int min_r2,
    bool do_gridding,
    int interpolator,
    int r_min_nn,
    const RFLOAT *h_fourier_mask,
    int fm_x, int fm_y, int fm_z,
    RFLOAT *h_power_spectrum_out,
    Complex *h_data_out,        // NULL if direct texture upload
    void *dst_tex_array_3d,     // non-NULL for direct texture upload
    int gpu_dev_id,
    size_t min_free_bytes);

// Release all cached persistent plans/scratch across all devices (called from teardownGpuBundles).
void releasePersistentScratchCaches();

// ---------------------- GPU-Resident Multi-GPU VDAM M-Step State ----------------------

struct BackprojDeviceView {
    int device_id = -1;
    // Per backprojector j in [0 .. nr_bproj-1] on this device:
    std::vector<const float*> d_real;
    std::vector<const float*> d_imag;
    std::vector<const float*> d_weight;
    // Optional Z-plane compact metadata (empty or nullptr/0 entries => dense layout):
    std::vector<const void*> d_compact_planes;   // bpcompact::BpCompactPlane* on this device
    std::vector<size_t> compact_xyz;             // compactXYZ when compact, 0 when dense
    std::vector<const void*> h_compact_planes;   // bpcompact::BpCompactHostPlane* on host (len = bp_z)
    std::vector<size_t> h_compact_planes_count;  // length of h_compact_planes[j] (== bp_z when compact)

    template <typename BackprojT>
    void setCompactFrom(int j, const BackprojT &bp) {
#if !defined(ACC_DOUBLE_PRECISION)
        if (bp.isCompact()) {
            const size_t n = d_real.size();
            if (d_compact_planes.size() < n) d_compact_planes.assign(n, nullptr);
            if (compact_xyz.size() < n) compact_xyz.assign(n, 0);
            if (h_compact_planes.size() < n) h_compact_planes.assign(n, nullptr);
            if (h_compact_planes_count.size() < n) h_compact_planes_count.assign(n, 0);
            d_compact_planes[j] = bp.d_compactPlanes;
            compact_xyz[j] = bp.compactXYZ;
            h_compact_planes[j] = bp.compactHostPlanes.empty() ? nullptr : bp.compactHostPlanes.data();
            h_compact_planes_count[j] = bp.compactHostPlanes.size();
        }
#else
        (void)j; (void)bp;
#endif
    }
};

struct Projector2DDeviceView {
    int device_id = -1;
    // Per class c in [0 .. nr_classes-1]:
    std::vector<void*> tex2d_ptrs;     // float2* pitched device ptr
    std::vector<size_t> tex2d_pitches; // pitch in bytes
    void *layered_array = nullptr;     // cudaArray_t (cudaArrayLayered), optional
    int xdim = 0;
    int ydim = 0;
};

struct Projector3DDeviceView {
    int device_id = -1;
    // Per class c in [0 .. nr_classes-1]:
    std::vector<void*> tex3d_arrays; // cudaArray_t
    int xdim = 0;
    int ydim = 0;
    int zdim = 0;
};

struct VdamStepConfig {
    int ref_dim = 2;              // 2 or 3
    int data_dim = 2;             // 2
    int nr_classes = 0;
    bool pseudo_halfsets = true;  // nr_bproj = pseudo_halfsets ? 2*K : K
    int ori_size = 0;
    int current_size = 0;
    int pad_size = 0;             // BPref pad_size
    int padoridim = 0;            // even ROUND(padding_factor * ori_size)
    int r_max = 0;
    int max_r2 = 0;
    double padding_factor = 2.0;
    double pixel_size = 1.0;
    double tau2_fudge = 1.0;
    double grad_current_stepsize = 0.5;
    bool do_center_classes = false;
    bool do_solvent_flatten = false;
    double particle_diameter = 0.0;
    double width_mask_edge = 5.0;
    double offset_range_pix = 0.0;
    bool stock_parity_center = false;
    bool do_correct_tau2_by_avgctf2 = false;
    // Drop/expand window parameters:
    bool allow_drop_expand = false;
    double class_inactivity_threshold = 0.0;
    // Per-class host vectors (length K):
    const double *pdf_class = nullptr;         // mymodel.pdf_class[c]
    const double *wsum_pdf_class = nullptr;    // wsum_model.pdf_class[c]
    // Per-class tau2_class[c] flattened [K * spec_len] (spec_len = ori_size/2 + 1)
    const double *tau2_flat = nullptr;
    const double *fsc_flat = nullptr;          // mymodel.fsc_halves_class[c] flattened [K * spec_len]
    const double *avgctf2 = nullptr;           // length spec_len (NULL if !do_correct_tau2_by_avgctf2)
    // Optional external solvent mask (length ori_size^ref_dim, NULL when fn_mask == "None"):
    const double *h_ext_solvent_mask = nullptr;
    uint64_t ext_mask_hash = 0;
    // Reserved free GPU memory from --free_gpu_memory:
    size_t min_free_bytes = 0;
};

struct VdamStepHostOutputs {
    // Length K:
    std::vector<double> weight_sums;
    std::vector<float> avg_class_errors;
    std::vector<uint8_t> class_updated;
    int drop_class_idx = -1;
    int expand_class_idx = -1;
    int skip_class = -1;
    // Length K * spec_len (spec_len = ori_size/2 + 1):
    std::vector<double> sigma2_flat;
    std::vector<double> data_vs_prior_flat;
    std::vector<double> fourier_coverage_flat;
};

class VdamGpuState {
public:
    VdamGpuState();
    ~VdamGpuState();

    VdamGpuState(const VdamGpuState&) = delete;
    VdamGpuState& operator=(const VdamGpuState&) = delete;

    // True if GPU-resident Iref/Igrad1/Igrad2 are currently live & authoritative on GPU.
    bool isActive() const;
    bool isDirtyHost() const;
    int refDim() const;
    int nrClasses() const;
    int oriSize() const;

    // Attempt to initialize/sync GPU-resident state from host mymodel arrays.
    // Strictly enforces persistent VRAM <= 25% of free VRAM per device.
    // Returns true if GPU-resident state is ready; false => clean host fallback.
    bool ensureInitializedFromHost(
        int ref_dim,
        int nr_classes,
        bool pseudo_halfsets,
        int ori_size,
        int ig_z, int ig_y, int ig_x,
        const std::vector<int> &gpu_devices,
        const std::vector<const RFLOAT*> &h_Iref,
        const std::vector<const Complex*> &h_Igrad1,
        const std::vector<const Complex*> &h_Igrad2,
        size_t min_free_bytes);

    // Stage 1 (called at end of expectation() BEFORE backprojectors are cleared):
    // Reduces multi-GPU AccBackprojector buffers (FP32) into GPU-resident FP64 BPref scratch.
    bool ingestBackprojectorsFromGpu(
        const std::vector<BackprojDeviceView> &bundles,
        int pad_size,
        int bp_z, int bp_y, int bp_x,
        int bp_zinit, int bp_yinit);

    // Stage 2 (replaces symmetriseReconstructions + maximizationGradientParameters +
    //          updateSSNRarrays + reconstructGrad + centerClasses + solventFlatten):
    // Runs the entire VDAM M-step on GPU in exact FP64, updating GPU-resident Iref/Igrad1/Igrad2
    // and returning compact 1D SSNR/error outputs to host.
    // If out_gpu_mutated != nullptr, sets *out_gpu_mutated = true once in-place GPU Igrad/Iref mutation begins.
    bool runMstep(
        const VdamStepConfig &cfg,
        VdamStepHostOutputs &out,
        bool *out_gpu_mutated = nullptr);

    // Download ingested FP64 BPref scratch back to host wsum_model.BPref (for safe pre-mutation fallback).
    bool downloadIngestedBPrefToHost(
        const std::vector<Complex*> &h_bp_data,
        const std::vector<RFLOAT*> &h_bp_weight);

    // Stage 3 (called in expectationSetup() on the NEXT iteration when !needs_host_ppref_this_iter):
    // Computes setFourierTransformMaps directly from GPU-resident Iref -> projector textures on ALL GPUs!
    // Updates tau2_flat_out (length K * spec_len) if update_tau2_spectra is true.
    bool computeAndUploadProjectors2D(
        int current_size,
        int padoridim,
        int pad_size,
        double padding_factor,
        double normfft,
        int max_r2,
        int min_r2,
        int interpolator,
        int r_min_nn,
        bool update_tau2_spectra,
        const std::vector<Projector2DDeviceView> &dst_bundles,
        std::vector<double> &tau2_flat_out,
        size_t min_free_bytes = 0);

    bool computeAndUploadProjectors3D(
        int current_size,
        int padoridim,
        int pad_size,
        double padding_factor,
        double normfft,
        int max_r2,
        int min_r2,
        int interpolator,
        int r_min_nn,
        bool update_tau2_spectra,
        const std::vector<Projector3DDeviceView> &dst_bundles,
        std::vector<double> &tau2_flat_out,
        size_t min_free_bytes = 0);

    // Sync GPU-resident Iref (and optionally Igrad1/Igrad2) back to host mymodel arrays.
    bool syncToHost(
        const std::vector<RFLOAT*> &h_Iref,
        const std::vector<Complex*> *h_Igrad1 = nullptr,
        const std::vector<Complex*> *h_Igrad2 = nullptr);

    // Release all GPU allocations cleanly (does NOT sync to host; caller must syncToHost first if dirty!).
    void release();

private:
    struct Impl;
    Impl *impl_;
};

} // namespace vdam_mstep

#endif // _CUDA_ENABLED
#endif // VDAM_GPU_MSTEP_H_
