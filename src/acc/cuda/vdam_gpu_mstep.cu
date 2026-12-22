// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 * Wave F-C: GPU-Resident Multi-GPU VDAM M-Step, Multi-GPU Direct-PPref P2P
 * Broadcast, Persistent cuFFT/Scratch Caches, and VDAM Trim Gating.
 ***************************************************************************/
#include <unordered_map>
#include "src/acc/settings.h"
#include "src/acc/cuda/vdam_gpu_mstep.h"

#ifdef _CUDA_ENABLED

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <cufft.h>
#include <mutex>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "src/acc/cuda/cuda_reconstruct.h"
#include "src/acc/cuda/cuda_settings.h"
#ifndef ACC_DOUBLE_PRECISION
#include "src/acc/cuda/bp_compact.h"
#endif

namespace vdam_mstep {

// ---------------------- Runtime Toggles ----------------------

static int parseEnvToggle(const char *name, int def_val, int max_val)
{
    const char *e = std::getenv(name);
    if (!e || !*e)
        return def_val;
    int v = std::atoi(e);
    if (v < 0) v = 0;
    if (v > max_val) v = max_val;
    return v;
}

int directPPrefMgpuMode()
{
    static const int v = parseEnvToggle("RELION_DIRECT_PPREF_MGPU", 1, 2);
    return v;
}

int vdamGpuMstepMode()
{
    static const int v = parseEnvToggle("RELION_VDAM_GPU_MSTEP", 1, 2);
    return v;
}

int vdamSkipTrimMode()
{
    static const int v = parseEnvToggle("RELION_VDAM_SKIP_TRIM", 1, 1);
    return v;
}

int gpuPartPrep2dMode()
{
    static const int v = parseEnvToggle("RELION_GPU_PART_PREP_2D", 1, 2);
    return v;
}

static int cudaP2pMode()
{
    static const int v = parseEnvToggle("RELION_CUDA_P2P", 1, 1);
    return v;
}

namespace {

struct ScopedDevice {
    int prev = -1;
    bool switched = false;
    bool ok = false;

    explicit ScopedDevice(int target) {
        if (target < 0) return;
        if (cudaGetDevice(&prev) != cudaSuccess) {
            cudaGetLastError();
            prev = -1;
            return;
        }
        if (prev != target) {
            if (cudaSetDevice(target) != cudaSuccess) {
                cudaGetLastError();
                return;
            }
            switched = true;
        }
        ok = true;
    }
    ~ScopedDevice() {
        if (switched && prev >= 0) {
            if (cudaSetDevice(prev) != cudaSuccess)
                cudaGetLastError();
        }
    }
};

// Peer access cache (thread-safe, lazily enables and live-verifies peer access).
// On some PCIe workstations (e.g., AMD Threadripper/EPYC with IOMMU / PCIe ACS enabled),
// cudaDeviceCanAccessPeer() and cudaMemcpyPeerAsync() can report cudaSuccess while silently
// dropping peer DMA writes. A one-time 256-byte loopback integrity probe catches broken P2P
// deterministically and falls back to verified pinned-host staging.
static bool tryEnablePeerAccess(int dev_a, int dev_b)
{
    if (dev_a == dev_b || dev_a < 0 || dev_b < 0)
        return false;
    if (cudaP2pMode() == 0)
        return false;
    static std::mutex mu;
    static std::unordered_map<uint64_t, int> state; // 1 = verified enabled, 0 = unavailable/broken
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dev_a)) << 32) |
                         static_cast<uint32_t>(dev_b);
    std::lock_guard<std::mutex> lk(mu);
    auto it = state.find(key);
    if (it != state.end())
        return it->second == 1;

    int can = 0;
    bool enabled = false;
    bool peer_was_enabled = false;
    if (cudaDeviceCanAccessPeer(&can, dev_a, dev_b) == cudaSuccess && can != 0)
    {
        ScopedDevice g(dev_a);
        if (g.ok)
        {
            cudaError_t err = cudaDeviceEnablePeerAccess(dev_b, 0);
            if (err == cudaSuccess || err == cudaErrorPeerAccessAlreadyEnabled)
            {
                if (err == cudaErrorPeerAccessAlreadyEnabled)
                    cudaGetLastError();
                peer_was_enabled = true;
            }
            else
            {
                cudaGetLastError();
            }
        }
    }
    else
    {
        cudaGetLastError();
    }

    if (peer_was_enabled)
    {
        constexpr size_t kProbeWords = 64;
        constexpr size_t kProbeBytes = kProbeWords * sizeof(uint32_t);
        uint32_t h_src[kProbeWords];
        uint32_t h_init[kProbeWords];
        uint32_t h_out[kProbeWords];
        for (size_t i = 0; i < kProbeWords; i++)
        {
            h_src[i]  = 0xA55A1234u ^ (static_cast<uint32_t>(i) * 0x9E3779B9u);
            h_init[i] = ~h_src[i];
            h_out[i]  = 0u;
        }
        uint32_t *d_dst = nullptr;
        uint32_t *d_src = nullptr;
        bool alloc_ok = false;
        {
            ScopedDevice ga(dev_a);
            if (ga.ok && cudaMalloc(&d_dst, kProbeBytes) == cudaSuccess &&
                cudaMemcpy(d_dst, h_init, kProbeBytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                cudaDeviceSynchronize() == cudaSuccess)
            {
                ScopedDevice gb(dev_b);
                if (gb.ok && cudaMalloc(&d_src, kProbeBytes) == cudaSuccess &&
                    cudaMemcpy(d_src, h_src, kProbeBytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                    cudaDeviceSynchronize() == cudaSuccess)
                {
                    alloc_ok = true;
                }
            }
            if (!alloc_ok)
                cudaGetLastError();
        }
        if (alloc_ok)
        {
            ScopedDevice ga(dev_a);
            if (ga.ok &&
                cudaMemcpyPeer(d_dst, dev_a, d_src, dev_b, kProbeBytes) == cudaSuccess &&
                cudaDeviceSynchronize() == cudaSuccess &&
                cudaMemcpy(h_out, d_dst, kProbeBytes, cudaMemcpyDeviceToHost) == cudaSuccess)
            {
                if (std::memcmp(h_out, h_src, kProbeBytes) == 0)
                {
                    enabled = true;
                }
                else
                {
                    std::fprintf(stderr,
                        "[RELION-Neon] WARNING: CUDA P2P (%d <- %d) reported supported by driver "
                        "but failed 256-byte integrity probe (likely PCIe ACS / IOMMU); "
                        "disabling P2P and falling back to verified pinned-host staging.\n",
                        dev_a, dev_b);
                }
            }
            else
            {
                cudaGetLastError();
            }
        }
        if (d_dst != nullptr) { ScopedDevice ga(dev_a); cudaFree(d_dst); cudaGetLastError(); }
        if (d_src != nullptr) { ScopedDevice gb(dev_b); cudaFree(d_src); cudaGetLastError(); }
        if (!enabled)
        {
            ScopedDevice ga(dev_a);
            if (ga.ok)
            {
                cudaDeviceDisablePeerAccess(dev_b);
                cudaGetLastError();
            }
        }
    }

    state[key] = enabled ? 1 : 0;
    return enabled;
}

// Persistent pinned host staging buffer (for fallback peer copies when P2P is unavailable).
struct PinnedHostStage {
    std::mutex mu;
    void *ptr = nullptr;
    size_t cap = 0;
    bool pinned = false;

    void *ensure(size_t bytes) {
        if (bytes <= cap && ptr != nullptr)
            return ptr;
        releaseUnlocked();
        if (bytes == 0)
            return nullptr;
        if (cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable) == cudaSuccess && ptr != nullptr)
        {
            pinned = true;
            cap = bytes;
            return ptr;
        }
        cudaGetLastError();
        ptr = std::malloc(bytes);
        if (ptr != nullptr)
        {
            pinned = false;
            cap = bytes;
        }
        return ptr;
    }

    void releaseUnlocked() {
        if (ptr != nullptr)
        {
            if (pinned)
            {
                if (cudaFreeHost(ptr) != cudaSuccess)
                    cudaGetLastError();
            }
            else
            {
                std::free(ptr);
            }
            ptr = nullptr;
            cap = 0;
            pinned = false;
        }
    }

    void release() {
        std::lock_guard<std::mutex> lk(mu);
        releaseUnlocked();
    }
};

static PinnedHostStage &getPinnedStage()
{
    static PinnedHostStage *st = new PinnedHostStage();
    return *st;
}

// Helper: copy linear device buffer across devices (P2P if available, else pinned staging)
static bool copyLinearPeer(
    int dst_dev, void *dst_ptr,
    int src_dev, const void *src_ptr,
    size_t bytes,
    cudaStream_t dst_stream)
{
    if (bytes == 0) return true;
    if (dst_dev == src_dev)
    {
        ScopedDevice g(dst_dev);
        if (!g.ok) return false;
        if (cudaMemcpyAsync(dst_ptr, src_ptr, bytes, cudaMemcpyDeviceToDevice, dst_stream) != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
        return true;
    }

    if (tryEnablePeerAccess(dst_dev, src_dev) && tryEnablePeerAccess(src_dev, dst_dev))
    {
        ScopedDevice g(dst_dev);
        if (g.ok)
        {
            cudaError_t err = cudaMemcpyPeerAsync(dst_ptr, dst_dev, src_ptr, src_dev, bytes, dst_stream);
            if (err == cudaSuccess)
                return true;
            cudaGetLastError();
        }
    }

    // Fallback via pinned host buffer
    PinnedHostStage &stage = getPinnedStage();
    std::lock_guard<std::mutex> lk(stage.mu);
    void *hbuf = stage.ensure(bytes);
    if (!hbuf) return false;
    {
        ScopedDevice gs(src_dev);
        if (!gs.ok) return false;
        if (cudaMemcpy(hbuf, src_ptr, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
    }
    {
        ScopedDevice gd(dst_dev);
        if (!gd.ok) return false;
        if (cudaMemcpyAsync(dst_ptr, hbuf, bytes, cudaMemcpyHostToDevice, dst_stream) != cudaSuccess ||
            cudaStreamSynchronize(dst_stream) != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ int devRound(double x)
{
    return (x > 0.0) ? static_cast<int>(x + 0.5) : static_cast<int>(x - 0.5);
}

// ---------------------- Common Device Kernels (Exact FP64) ----------------------

__global__ void k_fp32ToFp64Copy(
    const float * __restrict__ src_r,
    const float * __restrict__ src_i,
    const float * __restrict__ src_w,
    double2 * __restrict__ dst_d,
    double * __restrict__ dst_w,
    size_t n)
{
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
    {
        dst_d[idx] = make_double2(static_cast<double>(src_r[idx]), static_cast<double>(src_i[idx]));
        dst_w[idx] = static_cast<double>(src_w[idx]);
    }
}

__global__ void k_fp32ToFp64Add(
    const float * __restrict__ src_r,
    const float * __restrict__ src_i,
    const float * __restrict__ src_w,
    double2 * __restrict__ dst_d,
    double * __restrict__ dst_w,
    size_t n)
{
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
    {
        double2 cur = dst_d[idx];
        cur.x += static_cast<double>(src_r[idx]);
        cur.y += static_cast<double>(src_i[idx]);
        dst_d[idx] = cur;
        dst_w[idx] += static_cast<double>(src_w[idx]);
    }
}

#ifndef ACC_DOUBLE_PRECISION
// Scatter Z-plane compact FP32 backprojector into dense FP64 [bp_z, bp_y, bp_x].
// When accumulate == false (first bundle), out-of-sphere voxels are zeroed in-place.
// When accumulate == true  (subsequent bundles), only in-sphere voxels are updated.
__global__ void k_compactToDenseFp32ToFp64(
    const float * __restrict__ src_r,
    const float * __restrict__ src_i,
    const float * __restrict__ src_w,
    const bpcompact::BpCompactHostPlane * __restrict__ d_planes,
    double2 * __restrict__ dst_d,
    double * __restrict__ dst_w,
    int bp_z,
    int bp_y,
    int bp_x,
    bool accumulate)
{
    const size_t xy_stride = static_cast<size_t>(bp_y) * static_cast<size_t>(bp_x);
    const size_t total = static_cast<size_t>(bp_z) * xy_stride;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
    {
        const int z = static_cast<int>(idx / xy_stride);
        const size_t rem = idx - static_cast<size_t>(z) * xy_stride;
        const int y = static_cast<int>(rem / static_cast<size_t>(bp_x));
        const int x = static_cast<int>(rem - static_cast<size_t>(y) * static_cast<size_t>(bp_x));
        const bpcompact::BpCompactHostPlane p = d_planes[z];
        if (x < p.x_count && y >= p.y_min && y <= p.y_max)
        {
            const size_t cidx = static_cast<size_t>(p.offset)
                              + static_cast<size_t>(y - p.y_min) * static_cast<size_t>(p.x_pitch)
                              + static_cast<size_t>(x);
            if (!accumulate)
            {
                dst_d[idx] = make_double2(static_cast<double>(src_r[cidx]), static_cast<double>(src_i[cidx]));
                dst_w[idx] = static_cast<double>(src_w[cidx]);
            }
            else
            {
                double2 cur = dst_d[idx];
                cur.x += static_cast<double>(src_r[cidx]);
                cur.y += static_cast<double>(src_i[cidx]);
                dst_d[idx] = cur;
                dst_w[idx] += static_cast<double>(src_w[cidx]);
            }
        }
        else if (!accumulate)
        {
            dst_d[idx] = make_double2(0.0, 0.0);
            dst_w[idx] = 0.0;
        }
    }
}

// Gather dense FP64 [bp_z, bp_y, bp_x] back into Z-plane compact FP32 layout, zeroing row-pitch padding.
__global__ void k_denseToCompactFp64ToFp32(
    const double2 * __restrict__ src_d,
    const double * __restrict__ src_w,
    const bpcompact::BpCompactHostPlane * __restrict__ d_planes,
    float * __restrict__ dst_r,
    float * __restrict__ dst_i,
    float * __restrict__ dst_w,
    int bp_z,
    int bp_y,
    int bp_x)
{
    const size_t xy_stride = static_cast<size_t>(bp_y) * static_cast<size_t>(bp_x);
    for (int z = static_cast<int>(blockIdx.y); z < bp_z; z += static_cast<int>(gridDim.y))
    {
        const bpcompact::BpCompactHostPlane p = d_planes[z];
        if (p.x_count <= 0 || p.y_max < p.y_min || p.x_pitch <= 0)
            continue;
        const size_t plane_elems = static_cast<size_t>(p.y_max - p.y_min + 1) * static_cast<size_t>(p.x_pitch);
        const size_t z_base = static_cast<size_t>(z) * xy_stride;
        const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
        for (size_t loc = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; loc < plane_elems; loc += stride)
        {
            const int y_rel = static_cast<int>(loc / static_cast<size_t>(p.x_pitch));
            const int x = static_cast<int>(loc - static_cast<size_t>(y_rel) * static_cast<size_t>(p.x_pitch));
            const size_t cidx = static_cast<size_t>(p.offset) + loc;
            if (x < p.x_count)
            {
                const int y = p.y_min + y_rel;
                const size_t didx = z_base + static_cast<size_t>(y) * static_cast<size_t>(bp_x) + static_cast<size_t>(x);
                const double2 v = src_d[didx];
                dst_r[cidx] = static_cast<float>(v.x);
                dst_i[cidx] = static_cast<float>(v.y);
                dst_w[cidx] = static_cast<float>(src_w[didx]);
            }
            else
            {
                dst_r[cidx] = 0.0f;
                dst_i[cidx] = 0.0f;
                dst_w[cidx] = 0.0f;
            }
        }
    }
}
#endif

// Batched FP32->FP64 accumulate from packed [n_bproj, 3, bp_elems] buffer
__global__ void k_fp32PackedToFp64AddAll(
    const float * __restrict__ packed, // [j * 3 * bp_elems + {0,1,2} * bp_elems + elem]
    double2 * __restrict__ dst_d,      // [n_bproj * bp_elems]
    double * __restrict__ dst_w,       // [n_bproj * bp_elems]
    int n_bproj,
    size_t bp_elems)
{
    const size_t total = static_cast<size_t>(n_bproj) * bp_elems;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
    {
        const size_t j = idx / bp_elems;
        const size_t elem = idx - j * bp_elems;
        const float *base = packed + j * 3ULL * bp_elems;
        double2 cur = dst_d[idx];
        cur.x += static_cast<double>(base[elem]);
        cur.y += static_cast<double>(base[bp_elems + elem]);
        dst_d[idx] = cur;
        dst_w[idx] += static_cast<double>(base[2ULL * bp_elems + elem]);
    }
}

// On-peer-GPU pack of 3*n_bproj separate FP32 backprojector arrays into contiguous [n_bproj, 3, bp_elems].
// Replaces 3*n_bproj (=300+) small PCIe D2H transfers with 1 contiguous transfer (or 1 P2P copy).
__global__ void k_packFp32BprojAll(
    const float * const * __restrict__ d_ptrs, // [3 * n_bproj]: (real, imag, weight) per j
    float * __restrict__ packed,               // [n_bproj * 3 * bp_elems]
    int n_bproj,
    size_t bp_elems)
{
    const size_t total = static_cast<size_t>(n_bproj) * bp_elems;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
    {
        const size_t j = idx / bp_elems;
        const size_t elem = idx - j * bp_elems;
        float *dst = packed + j * 3ULL * bp_elems;
        dst[elem]                   = d_ptrs[j * 3ULL + 0ULL][elem];
        dst[bp_elems + elem]        = d_ptrs[j * 3ULL + 1ULL][elem];
        dst[2ULL * bp_elems + elem] = d_ptrs[j * 3ULL + 2ULL][elem];
    }
}

__global__ void k_enforceHermitianSymmetry(
    double2 * __restrict__ data,
    double * __restrict__ weight,
    int zdim, int ydim, int xdim,
    int zinit, int yinit)
{
    const int z1 = zinit + zdim - 1;
    const int y1 = yinit + ydim - 1;
    const int nz = zdim;
    const int ny = y1 + 1; // iy in [0..y1]
    const size_t total = static_cast<size_t>(nz) * static_cast<size_t>(ny);
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    const size_t xy = static_cast<size_t>(ydim) * static_cast<size_t>(xdim);

    for (size_t linear = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < total; linear += stride)
    {
        const int iz = zinit + static_cast<int>(linear / static_cast<size_t>(ny));
        const int iy = static_cast<int>(linear % static_cast<size_t>(ny));
        const int starty = (iz < 0) ? 0 : 1;
        if (iz > z1 || iy < starty || iy > y1)
            continue;

        const size_t p1 = static_cast<size_t>(iz - zinit) * xy + static_cast<size_t>(iy - yinit) * static_cast<size_t>(xdim);
        const size_t p2 = static_cast<size_t>(-iz - zinit) * xy + static_cast<size_t>(-iy - yinit) * static_cast<size_t>(xdim);

        const double2 d1 = data[p1];
        const double2 d2 = data[p2];
        const double2 fsum = make_double2(d1.x + d2.x, d1.y - d2.y);
        data[p1] = fsum;
        data[p2] = make_double2(fsum.x, -fsum.y);

        const double wsum = weight[p1] + weight[p2];
        weight[p1] = wsum;
        weight[p2] = wsum;
    }
}

// Compute total weight sum AND exact updateSSNRarrays histograms in one pass over weight.
__global__ void k_weightSumAndSSNR(
    const double * __restrict__ weight,
    int zdim, int ydim, int xdim,
    int zinit, int yinit,
    int max_r2,
    double inv_pad,
    double oversampling_corr,
    int spec_sz,
    const double * __restrict__ invtau2_lut,
    const uint8_t * __restrict__ tau2_is_zero,
    double * __restrict__ out_weight_sum,
    double * __restrict__ out_sigma2,
    double * __restrict__ out_dvp,
    double * __restrict__ out_cov,
    double * __restrict__ out_cnt,
    bool use_smem)
{
    extern __shared__ double smem[];
    double *s_sig = smem;
    double *s_dvp = smem + spec_sz;
    double *s_cov = smem + 2 * spec_sz;
    double *s_cnt = smem + 3 * spec_sz;

    if (use_smem)
    {
        for (int s = threadIdx.x; s < spec_sz; s += blockDim.x)
        {
            s_sig[s] = 0.0;
            s_dvp[s] = 0.0;
            s_cov[s] = 0.0;
            s_cnt[s] = 0.0;
        }
        __syncthreads();
    }

    const size_t n = static_cast<size_t>(zdim) * static_cast<size_t>(ydim) * static_cast<size_t>(xdim);
    const size_t xy = static_cast<size_t>(ydim) * static_cast<size_t>(xdim);
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

    double local_wsum = 0.0;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
    {
        const double invw = weight[idx];
        local_wsum += invw;

        const int kz = static_cast<int>(idx / xy);
        const size_t rem = idx - static_cast<size_t>(kz) * xy;
        const int iy = static_cast<int>(rem / static_cast<size_t>(xdim));
        const int jx = static_cast<int>(rem - static_cast<size_t>(iy) * static_cast<size_t>(xdim));

        const long long k = static_cast<long long>(kz + zinit);
        const long long i = static_cast<long long>(iy + yinit);
        const long long j = static_cast<long long>(jx);
        const long long r2 = k * k + i * i + j * j;
        if (r2 < static_cast<long long>(max_r2))
        {
            const int ires = devRound(sqrt(static_cast<double>(r2)) * inv_pad);
            if (ires >= 0 && ires < spec_sz)
            {
                const double sig_add = oversampling_corr * invw;
                const double invtau2 = tau2_is_zero[ires] ? (1.0 / (0.001 * invw)) : invtau2_lut[ires];
                const double ratio = invw / invtau2;
                const double cov_add = (ratio >= 1.0) ? 1.0 : 0.0;
                if (use_smem)
                {
                    atomicAdd(&s_sig[ires], sig_add);
                    atomicAdd(&s_dvp[ires], ratio);
                    atomicAdd(&s_cov[ires], cov_add);
                    atomicAdd(&s_cnt[ires], 1.0);
                }
                else
                {
                    atomicAdd(&out_sigma2[ires], sig_add);
                    atomicAdd(&out_dvp[ires], ratio);
                    atomicAdd(&out_cov[ires], cov_add);
                    atomicAdd(&out_cnt[ires], 1.0);
                }
            }
        }
    }

    // Block reduce local_wsum
    __shared__ double s_wsum[256];
    s_wsum[threadIdx.x] = local_wsum;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1)
    {
        if (threadIdx.x < off)
            s_wsum[threadIdx.x] += s_wsum[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0 && s_wsum[0] != 0.0)
        atomicAdd(out_weight_sum, s_wsum[0]);

    if (use_smem)
    {
        for (int s = threadIdx.x; s < spec_sz; s += blockDim.x)
        {
            if (s_cnt[s] != 0.0)
            {
                atomicAdd(&out_sigma2[s], s_sig[s]);
                atomicAdd(&out_dvp[s], s_dvp[s]);
                atomicAdd(&out_cov[s], s_cov[s]);
                atomicAdd(&out_cnt[s], s_cnt[s]);
            }
        }
    }
}

// Compute sum(real) and sum(imag) of an Igrad1 array to match BackProjector::getFristMoment's zero check
__global__ void k_sumComplexArray(
    const double2 * __restrict__ arr,
    size_t n,
    double * __restrict__ out_sum2) // [sum_re, sum_im]
{
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    double sre = 0.0, sim = 0.0;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
    {
        const double2 v = arr[idx];
        sre += v.x;
        sim += v.y;
    }
    __shared__ double s_re[256], s_im[256];
    s_re[threadIdx.x] = sre;
    s_im[threadIdx.x] = sim;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1)
    {
        if (threadIdx.x < off)
        {
            s_re[threadIdx.x] += s_re[threadIdx.x + off];
            s_im[threadIdx.x] += s_im[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        if (s_re[0] != 0.0) atomicAdd(&out_sum2[0], s_re[0]);
        if (s_im[0] != 0.0) atomicAdd(&out_sum2[1], s_im[0]);
    }
}

// Fused reweightGrad + getFristMoment(h1,h2) + getSecondMoment + applyMomenta + mom1_noise_power + avg_grad
// Exact FP64 parity with BackProjector::{reweightGrad,getFristMoment,getSecondMoment,applyMomenta} + avg_grad.
__global__ void k_fusedVdamGradStep(
    double2 * __restrict__ bp_d1,
    const double * __restrict__ bp_w1,
    double2 * __restrict__ bp_d2,
    const double * __restrict__ bp_w2,
    double2 * __restrict__ igrad1_h1,
    double2 * __restrict__ igrad1_h2,
    double * __restrict__ igrad2_re,
    const double * __restrict__ sum_h1, // [2]
    const double * __restrict__ sum_h2, // [2]
    int bp_z, int bp_y, int bp_x,
    int bp_zinit, int bp_yinit,
    int ig_z, int ig_y, int ig_x,
    int ig_zinit, int ig_yinit,
    int max_r2,
    double inv_pad,
    int spec_sz,
    double * __restrict__ out_mom1_noise,
    double * __restrict__ out_mom1_cnt,
    double * __restrict__ out_avg_grad_sum,
    bool use_smem)
{
    extern __shared__ double smem[];
    double *s_noise = smem;
    double *s_cnt = smem + spec_sz;
    if (use_smem)
    {
        for (int s = threadIdx.x; s < spec_sz; s += blockDim.x)
        {
            s_noise[s] = 0.0;
            s_cnt[s] = 0.0;
        }
        __syncthreads();
    }

    const bool h1_zero = (sum_h1[0] == 0.0 && sum_h1[1] == 0.0);
    const bool h2_zero = (sum_h2[0] == 0.0 && sum_h2[1] == 0.0);

    const size_t n = static_cast<size_t>(bp_z) * static_cast<size_t>(bp_y) * static_cast<size_t>(bp_x);
    const size_t bp_xy = static_cast<size_t>(bp_y) * static_cast<size_t>(bp_x);
    const size_t ig_xy = static_cast<size_t>(ig_y) * static_cast<size_t>(ig_x);
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

    const double lam1 = 0.9, om_lam1 = 0.1;
    const double lam2 = 0.999, om_lam2 = 0.001;

    double local_grad_norm = 0.0;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
    {
        const int kz = static_cast<int>(idx / bp_xy);
        const size_t rem = idx - static_cast<size_t>(kz) * bp_xy;
        const int iy = static_cast<int>(rem / static_cast<size_t>(bp_x));
        const int jx = static_cast<int>(rem - static_cast<size_t>(iy) * static_cast<size_t>(bp_x));

        const long long k = static_cast<long long>(kz + bp_zinit);
        const long long i = static_cast<long long>(iy + bp_yinit);
        const long long j = static_cast<long long>(jx);
        const long long r2 = k * k + i * i + j * j;

        if (r2 < static_cast<long long>(max_r2))
        {
            // 1. reweightGrad
            const double w1 = fmax(1.0, bp_w1[idx]);
            const double w2 = fmax(1.0, bp_w2[idx]);
            double2 d1 = bp_d1[idx];
            double2 d2 = bp_d2[idx];
            d1.x /= w1; d1.y /= w1;
            d2.x /= w2; d2.y /= w2;

            // Index into full-size Igrad1 / Igrad2
            const size_t ig_idx = static_cast<size_t>(k - ig_zinit) * ig_xy
                                + static_cast<size_t>(i - ig_yinit) * static_cast<size_t>(ig_x)
                                + static_cast<size_t>(j);

            // 2. getFristMoment (half 1 & half 2)
            double2 m1;
            if (h1_zero)
            {
                m1 = d1;
            }
            else
            {
                const double2 prev1 = igrad1_h1[ig_idx];
                m1 = make_double2(lam1 * prev1.x + om_lam1 * d1.x, lam1 * prev1.y + om_lam1 * d1.y);
            }
            igrad1_h1[ig_idx] = m1;

            double2 m2;
            if (h2_zero)
            {
                m2 = d2;
            }
            else
            {
                const double2 prev2 = igrad1_h2[ig_idx];
                m2 = make_double2(lam1 * prev2.x + om_lam1 * d2.x, lam1 * prev2.y + om_lam1 * d2.y);
            }
            igrad1_h2[ig_idx] = m2;

            // 3. getSecondMoment
            const double nx = d2.x - d1.x;
            const double ny = d2.y - d1.y;
            const double sx = (d2.x + d1.x) * 0.5;
            const double sy = (d2.y + d1.y) * 0.5;
            const double norm_n = nx * nx + ny * ny;
            const double norm_s = sx * sx + sy * sy;
            const double mom2_new = lam2 * igrad2_re[ig_idx] + om_lam2 * (norm_n / (norm_s + 1e-12));
            igrad2_re[ig_idx] = mom2_new;

            // 4. applyMomenta
            const double inv_denom = 1.0 / (sqrt(mom2_new) + 1e-12);
            const double2 g = make_double2(((m1.x + m2.x) * 0.5) * inv_denom,
                                           ((m1.y + m2.y) * 0.5) * inv_denom);
            bp_d1[idx] = g;
            local_grad_norm += g.x * g.x + g.y * g.y;

            // 5. mom1_noise_power radial histogram
            const int ires = devRound(sqrt(static_cast<double>(r2)) * inv_pad);
            if (ires >= 0 && ires < spec_sz)
            {
                const double dx = m1.x - m2.x;
                const double dy = m1.y - m2.y;
                const double amp = sqrt(dx * dx + dy * dy);
                if (use_smem)
                {
                    atomicAdd(&s_noise[ires], amp);
                    atomicAdd(&s_cnt[ires], 1.0);
                }
                else
                {
                    atomicAdd(&out_mom1_noise[ires], amp);
                    atomicAdd(&out_mom1_cnt[ires], 1.0);
                }
            }
        }
        else
        {
            const double2 d1 = bp_d1[idx];
            local_grad_norm += d1.x * d1.x + d1.y * d1.y;
        }
    }

    __shared__ double s_gn[256];
    s_gn[threadIdx.x] = local_grad_norm;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1)
    {
        if (threadIdx.x < off)
            s_gn[threadIdx.x] += s_gn[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0 && s_gn[0] != 0.0)
        atomicAdd(out_avg_grad_sum, s_gn[0]);

    if (use_smem)
    {
        for (int s = threadIdx.x; s < spec_sz; s += blockDim.x)
        {
            if (s_cnt[s] != 0.0)
            {
                atomicAdd(&out_mom1_noise[s], s_noise[s]);
                atomicAdd(&out_mom1_cnt[s], s_cnt[s]);
            }
        }
    }
}

// Dampen Igrad1[drop_class] *= 0.9
__global__ void k_scaleComplex(double2 * __restrict__ dst, const double2 * __restrict__ src, double factor, size_t n)
{
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
    {
        const double2 v = src[idx];
        dst[idx] = make_double2(v.x * factor, v.y * factor);
    }
}

// ---------------------- 2D & 3D Grad Reconstruct / Projector Kernels ----------------------

// Batched 2D centered pad (with optional griddingCorrect) into in-place cuFFT buffer
__global__ void k_pad2DBatched(
    const double * __restrict__ d_refs, // [K, ori_size, ori_size]
    const int * __restrict__ d_class_ids, // [B]
    double * __restrict__ d_buf,        // [B, padoridim, real_pitch]
    int B, int ori_size, int padoridim, int real_pitch,
    bool do_gridding, bool is_nn_grid, double inv_norm_grid)
{
    const int off = padoridim / 2 - ori_size / 2;
    const int half_ori = ori_size / 2;
    const size_t img_elems = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);
    const size_t buf_img_stride = static_cast<size_t>(padoridim) * static_cast<size_t>(real_pitch);
    const size_t total = static_cast<size_t>(B) * img_elems;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    constexpr double kPi = 3.14159265358979323846;

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
    {
        const int b = static_cast<int>(idx / img_elems);
        const size_t rem = idx - static_cast<size_t>(b) * img_elems;
        const int i = static_cast<int>(rem / static_cast<size_t>(ori_size));
        const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(ori_size));

        const int cls = d_class_ids[b];
        double val = d_refs[static_cast<size_t>(cls) * img_elems + rem];
        if (do_gridding)
        {
            const double dy = static_cast<double>(i - half_ori);
            const double dx = static_cast<double>(j - half_ori);
            const double r2 = dx * dx + dy * dy;
            if (r2 > 0.0)
            {
                const double pi_rval = kPi * sqrt(r2) * inv_norm_grid;
                const double sinc = sin(pi_rval) / pi_rval;
                val /= (is_nn_grid ? sinc : (sinc * sinc));
            }
        }
        const size_t dst_idx = static_cast<size_t>(b) * buf_img_stride
                             + static_cast<size_t>(i + off) * static_cast<size_t>(real_pitch)
                             + static_cast<size_t>(j + off);
        d_buf[dst_idx] = val;
    }
}

// Batched 2D extract centered PPref (r2 <= max_r2) + CenterFFTbySign + scale + prev_power histogram
__global__ void k_gradExtract2DBatched(
    const cufftDoubleComplex * __restrict__ d_Faux, // [B, padoridim, out_x]
    cufftDoubleComplex * __restrict__ d_PPref,      // [B, pad_size, in_x]
    double * __restrict__ d_prev_power,             // [B, spec_len]
    double * __restrict__ d_counter,                // [B, spec_len]
    int B, int padoridim, int pad_size, int max_r2,
    double combined_scale, double inv_pad, int spec_len)
{
    const int out_x = padoridim / 2 + 1;
    const int in_x = pad_size / 2 + 1;
    const int pad_half = pad_size / 2;
    const size_t faux_stride = static_cast<size_t>(padoridim) * static_cast<size_t>(out_x);
    const size_t ppref_stride = static_cast<size_t>(pad_size) * static_cast<size_t>(in_x);

    const int b = blockIdx.y;
    if (b >= B) return;

    const cufftDoubleComplex *faux = d_Faux + static_cast<size_t>(b) * faux_stride;
    cufftDoubleComplex *ppref = d_PPref + static_cast<size_t>(b) * ppref_stride;
    double *prev_p = d_prev_power + static_cast<size_t>(b) * static_cast<size_t>(spec_len);
    double *cnt_p = d_counter + static_cast<size_t>(b) * static_cast<size_t>(spec_len);

    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < ppref_stride; idx += stride)
    {
        const int sy = static_cast<int>(idx / static_cast<size_t>(in_x));
        const int j = static_cast<int>(idx - static_cast<size_t>(sy) * static_cast<size_t>(in_x));
        const int ip = sy - pad_half;
        const long long r2 = static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;
        if (r2 <= static_cast<long long>(max_r2))
        {
            const int iy = (ip < 0) ? (ip + padoridim) : ip;
            cufftDoubleComplex v = faux[static_cast<size_t>(iy) * static_cast<size_t>(out_x) + static_cast<size_t>(j)];
            const double mult = (((iy + j) & 1) != 0) ? (-combined_scale) : combined_scale;
            v.x *= mult;
            v.y *= mult;
            ppref[idx] = v;

            if (r2 < static_cast<long long>(max_r2))
            {
                const int ires = devRound(sqrt(static_cast<double>(r2)) * inv_pad);
                if (ires >= 0 && ires < spec_len)
                {
                    atomicAdd(&prev_p[ires], sqrt(v.x * v.x + v.y * v.y));
                    atomicAdd(&cnt_p[ires], 1.0);
                }
            }
        }
        else
        {
            ppref[idx] = make_cuDoubleComplex(0.0, 0.0);
        }
    }
}

// Compute fsc_estimate on device for B classes in batch
__global__ void k_computeFscEstBatched(
    const double * __restrict__ d_prev_power, // [B, spec_len]
    const double * __restrict__ d_counter,    // [B, spec_len]
    const double * __restrict__ d_mom1_noise, // [B, spec_len]
    const double * __restrict__ d_fsc_spec,   // [B, spec_len]
    double * __restrict__ d_fsc_est,          // [B, spec_len]
    int B, int spec_len, double tau2_fudge)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * spec_len) return;
    const double cnt = d_counter[idx];
    double res = 0.0;
    if (cnt > 0.0)
    {
        const double prev = d_prev_power[idx] / cnt;
        const double mn = d_mom1_noise[idx];
        double snr = (mn > 0.0) ? (2.0 * tau2_fudge * prev / mn) : 0.0;
        const double f = snr / (1.0 + snr);
        const double fs = d_fsc_spec[idx];
        const double fm = (f > fs) ? f : fs;
        res = (fm < 1.0) ? fm : 1.0;
    }
    d_fsc_est[idx] = res;
}

// Batched 2D gradient update + decenter + windowFourierTransform + CenterFFTbySign into d_buf
// (d_buf must be zeroed beforehand if out_x > in_x)
__global__ void k_gradUpdateAndDecenter2DBatched(
    const cufftDoubleComplex * __restrict__ d_PPref, // [B, pad_size, in_x]
    const double2 * __restrict__ d_grad_all,         // [K, pad_size, in_x]
    const int * __restrict__ d_class_ids,            // [B]
    const double * __restrict__ d_stepsizes,         // [B]
    const double * __restrict__ d_fsc_est,           // [B, spec_len]
    cufftDoubleComplex * __restrict__ d_buf,         // [B, padoridim, out_x]
    int B, int pad_size, int padoridim, int max_r2,
    double inv_pad, int spec_len)
{
    const int in_x = pad_size / 2 + 1;
    const int out_x = padoridim / 2 + 1;
    const int pad_half = pad_size / 2;
    const size_t ppref_stride = static_cast<size_t>(pad_size) * static_cast<size_t>(in_x);
    const size_t buf_stride = static_cast<size_t>(padoridim) * static_cast<size_t>(out_x);

    const int b = blockIdx.y;
    if (b >= B) return;

    const int cls = d_class_ids[b];
    const double step = d_stepsizes[b];
    const cufftDoubleComplex *ppref = d_PPref + static_cast<size_t>(b) * ppref_stride;
    const double2 *grad = d_grad_all + static_cast<size_t>(cls) * ppref_stride;
    const double *fsc_est = d_fsc_est + static_cast<size_t>(b) * static_cast<size_t>(spec_len);
    cufftDoubleComplex *out_buf = d_buf + static_cast<size_t>(b) * buf_stride;

    if (out_x > in_x)
    {
        const long long win_max_r2 = static_cast<long long>(in_x - 1) * static_cast<long long>(in_x - 1);
        const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
        for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < ppref_stride; idx += stride)
        {
            const int sy = static_cast<int>(idx / static_cast<size_t>(in_x));
            const int j = static_cast<int>(idx - static_cast<size_t>(sy) * static_cast<size_t>(in_x));
            const int ip = sy - pad_half;
            const long long r2 = static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;
            if (r2 <= static_cast<long long>(max_r2) && r2 <= win_max_r2)
            {
                cufftDoubleComplex v = ppref[idx];
                if (r2 < static_cast<long long>(max_r2))
                {
                    const int ires = devRound(sqrt(static_cast<double>(r2)) * inv_pad);
                    const double fsc = (ires >= 0 && ires < spec_len) ? fsc_est[ires] : 0.0;
                    const double2 g = grad[idx];
                    const double fgx = fsc * g.x - (1.0 - fsc) * v.x;
                    const double fgy = fsc * g.y - (1.0 - fsc) * v.y;
                    v.x += step * fgx;
                    v.y += step * fgy;
                }
                const int oi = (ip < 0) ? (ip + padoridim) : ip;
                if (((oi + j) & 1) != 0)
                {
                    v.x = -v.x;
                    v.y = -v.y;
                }
                out_buf[static_cast<size_t>(oi) * static_cast<size_t>(out_x) + static_cast<size_t>(j)] = v;
            }
        }
    }
    else
    {
        const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
        for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < buf_stride; idx += stride)
        {
            const int i = static_cast<int>(idx / static_cast<size_t>(out_x));
            const int j = static_cast<int>(idx - static_cast<size_t>(i) * static_cast<size_t>(out_x));
            const int ip = (i < out_x) ? i : (i - padoridim);
            const long long r2 = static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;
            cufftDoubleComplex v = make_cuDoubleComplex(0.0, 0.0);
            if (r2 <= static_cast<long long>(max_r2) && ip >= -pad_half && ip <= pad_half && j < in_x)
            {
                const size_t pidx = static_cast<size_t>(ip + pad_half) * static_cast<size_t>(in_x) + static_cast<size_t>(j);
                v = ppref[pidx];
                if (r2 < static_cast<long long>(max_r2))
                {
                    const int ires = devRound(sqrt(static_cast<double>(r2)) * inv_pad);
                    const double fsc = (ires >= 0 && ires < spec_len) ? fsc_est[ires] : 0.0;
                    const double2 g = grad[pidx];
                    const double fgx = fsc * g.x - (1.0 - fsc) * v.x;
                    const double fgy = fsc * g.y - (1.0 - fsc) * v.y;
                    v.x += step * fgx;
                    v.y += step * fgy;
                }
                if (((i + j) & 1) != 0)
                {
                    v.x = -v.x;
                    v.y = -v.y;
                }
            }
            out_buf[idx] = v;
        }
    }
}

// Batched 2D softMaskOutsideMap bg reduction after Z2D iFFT
__global__ void k_softMaskBgReduce2D(
    const double * __restrict__ d_buf, // [B, padoridim, real_pitch]
    int B, int padoridim, int real_pitch, int ori_size,
    double inv_normfft, double cosine_width,
    double * __restrict__ d_bg_accum) // [B, 2]
{
    const int b = blockIdx.y;
    if (b >= B) return;

    const int off = padoridim / 2 - ori_size / 2;
    const int half = ori_size / 2;
    const double radius = static_cast<double>(ori_size) * 0.5;
    const double radius_p = radius + cosine_width;
    const double r2_min = radius * radius;
    const double r2_max = radius_p * radius_p;
    const double pi_over_cw = (cosine_width > 0.0) ? (3.14159265358979323846 / cosine_width) : 0.0;

    const size_t img_elems = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);
    const size_t buf_stride = static_cast<size_t>(padoridim) * static_cast<size_t>(real_pitch);
    const double *buf = d_buf + static_cast<size_t>(b) * buf_stride;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

    double l_sum = 0.0, l_bg = 0.0;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < img_elems; idx += stride)
    {
        const int i = static_cast<int>(idx / static_cast<size_t>(ori_size));
        const int j = static_cast<int>(idx - static_cast<size_t>(i) * static_cast<size_t>(ori_size));
        const double yi = static_cast<double>(i - half);
        const double xj = static_cast<double>(j - half);
        const double r2 = yi * yi + xj * xj;
        if (r2 < r2_min) continue;
        const double val = buf[static_cast<size_t>(i + off) * static_cast<size_t>(real_pitch) + static_cast<size_t>(j + off)] * inv_normfft;
        if (r2 > r2_max)
        {
            l_sum += 1.0;
            l_bg += val;
        }
        else
        {
            const double r = sqrt(r2);
            const double rc = 0.5 + 0.5 * cos(pi_over_cw * (radius_p - r));
            l_sum += rc;
            l_bg += rc * val;
        }
    }

    __shared__ double s_sum[256], s_bg[256];
    s_sum[threadIdx.x] = l_sum;
    s_bg[threadIdx.x] = l_bg;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
        {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
            s_bg[threadIdx.x] += s_bg[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        if (s_sum[0] != 0.0) atomicAdd(&d_bg_accum[2 * b + 0], s_sum[0]);
        if (s_bg[0] != 0.0)  atomicAdd(&d_bg_accum[2 * b + 1], s_bg[0]);
    }
}

__global__ void k_windowSoftMask2D(
    const double * __restrict__ d_buf,    // [B, padoridim, real_pitch]
    double * __restrict__ d_refs,         // [K, ori_size, ori_size]
    const int * __restrict__ d_class_ids, // [B]
    const double * __restrict__ d_bg_accum, // [B, 2]
    int B, int padoridim, int real_pitch, int ori_size,
    double inv_normfft, double cosine_width)
{
    const int b = blockIdx.y;
    if (b >= B) return;

    const int cls = d_class_ids[b];
    const int off = padoridim / 2 - ori_size / 2;
    const int half = ori_size / 2;
    const double radius = static_cast<double>(ori_size) * 0.5;
    const double radius_p = radius + cosine_width;
    const double r2_min = radius * radius;
    const double r2_max = radius_p * radius_p;
    const double pi_over_cw = (cosine_width > 0.0) ? (3.14159265358979323846 / cosine_width) : 0.0;

    const double sum = d_bg_accum[2 * b + 0];
    const double sum_bg = (sum != 0.0) ? (d_bg_accum[2 * b + 1] / sum) : 0.0;

    const size_t img_elems = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);
    const size_t buf_stride = static_cast<size_t>(padoridim) * static_cast<size_t>(real_pitch);
    const double *buf = d_buf + static_cast<size_t>(b) * buf_stride;
    double *dst = d_refs + static_cast<size_t>(cls) * img_elems;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < img_elems; idx += stride)
    {
        const int i = static_cast<int>(idx / static_cast<size_t>(ori_size));
        const int j = static_cast<int>(idx - static_cast<size_t>(i) * static_cast<size_t>(ori_size));
        const double yi = static_cast<double>(i - half);
        const double xj = static_cast<double>(j - half);
        const double r2 = yi * yi + xj * xj;
        double val = buf[static_cast<size_t>(i + off) * static_cast<size_t>(real_pitch) + static_cast<size_t>(j + off)] * inv_normfft;
        if (r2 >= r2_min)
        {
            if (r2 > r2_max)
            {
                val = sum_bg;
            }
            else
            {
                const double r = sqrt(r2);
                const double rc = 0.5 + 0.5 * cos(pi_over_cw * (radius_p - r));
                val = (1.0 - rc) * val + rc * sum_bg;
            }
        }
        dst[idx] = val;
    }
}

// Batched 2D projector extract directly to float2 pitched 2D textures + tau2 power spectrum
__global__ void k_projExtract2DBatchedToFloat2(
    const cufftDoubleComplex * __restrict__ d_Faux, // [B, padoridim, out_x]
    float2 * __restrict__ d_out_linear,             // [B, pad_size, in_x] contiguous float2
    double * __restrict__ d_ps,                     // [B, spec_sz]
    double * __restrict__ d_cnt,                    // [B, spec_sz]
    int B, int padoridim, int pad_size,
    int max_r2, int min_r2,
    double combined_scale, double inv_pad, int spec_sz,
    bool calc_ps)
{
    const int out_x = padoridim / 2 + 1;
    const int in_x = pad_size / 2 + 1;
    const int pad_half = pad_size / 2;
    const int neg_lim = padoridim - out_x;
    const size_t faux_stride = static_cast<size_t>(padoridim) * static_cast<size_t>(out_x);
    const size_t out_stride = static_cast<size_t>(pad_size) * static_cast<size_t>(in_x);

    const int b = blockIdx.y;
    if (b >= B) return;

    const cufftDoubleComplex *faux = d_Faux + static_cast<size_t>(b) * faux_stride;
    float2 *dst = d_out_linear + static_cast<size_t>(b) * out_stride;
    double *ps = d_ps + static_cast<size_t>(b) * static_cast<size_t>(spec_sz);
    double *cnt = d_cnt + static_cast<size_t>(b) * static_cast<size_t>(spec_sz);

    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < out_stride; idx += stride)
    {
        const int sy = static_cast<int>(idx / static_cast<size_t>(in_x));
        const int j = static_cast<int>(idx - static_cast<size_t>(sy) * static_cast<size_t>(in_x));
        const int ip = sy - pad_half;
        const long long r2 = static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;
        if (r2 <= static_cast<long long>(max_r2) &&
            ip >= -neg_lim && ip < out_x && j < out_x)
        {
            const int iy = (ip < 0) ? (ip + padoridim) : ip;
            cufftDoubleComplex v = faux[static_cast<size_t>(iy) * static_cast<size_t>(out_x) + static_cast<size_t>(j)];
            const double mult = (((iy + j) & 1) != 0) ? (-combined_scale) : combined_scale;
            v.x *= mult;
            v.y *= mult;

            if (r2 <= static_cast<long long>(min_r2))
                dst[idx] = make_float2(0.0f, 0.0f);
            else
                dst[idx] = make_float2(static_cast<float>(v.x), static_cast<float>(v.y));

            if (calc_ps)
            {
                const int ires = devRound(sqrt(static_cast<double>(r2)) * inv_pad);
                if (ires >= 0 && ires < spec_sz)
                {
                    atomicAdd(&ps[ires], (v.x * v.x + v.y * v.y) * 0.5);
                    atomicAdd(&cnt[ires], 1.0);
                }
            }
        }
        else
        {
            dst[idx] = make_float2(0.0f, 0.0f);
        }
    }
}

// ---------------------- CenterClasses & SolventFlatten Kernels (2D & 3D) ----------------------

__global__ void k_centerOfMass(
    const double * __restrict__ vol,
    int zdim, int ydim, int xdim,
    double * __restrict__ out_4) // [sum_x, sum_y, sum_z, mass]
{
    const int cz = zdim / 2;
    const int cy = ydim / 2;
    const int cx = xdim / 2;
    const size_t xy = static_cast<size_t>(ydim) * static_cast<size_t>(xdim);
    const size_t n = static_cast<size_t>(zdim) * xy;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

    double sx = 0.0, sy = 0.0, sz = 0.0, m = 0.0;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
    {
        const double v = vol[idx];
        if (v > 0.0)
        {
            const int kz = static_cast<int>(idx / xy);
            const size_t rem = idx - static_cast<size_t>(kz) * xy;
            const int iy = static_cast<int>(rem / static_cast<size_t>(xdim));
            const int jx = static_cast<int>(rem - static_cast<size_t>(iy) * static_cast<size_t>(xdim));
            const double x = static_cast<double>(jx - cx);
            const double y = static_cast<double>(iy - cy);
            const double z = (zdim > 1) ? static_cast<double>(kz - cz) : 0.0;
            sx += x * v;
            sy += y * v;
            sz += z * v;
            m += v;
        }
    }

    __shared__ double s_x[256], s_y[256], s_z[256], s_m[256];
    s_x[threadIdx.x] = sx; s_y[threadIdx.x] = sy; s_z[threadIdx.x] = sz; s_m[threadIdx.x] = m;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
        {
            s_x[threadIdx.x] += s_x[threadIdx.x + s];
            s_y[threadIdx.x] += s_y[threadIdx.x + s];
            s_z[threadIdx.x] += s_z[threadIdx.x + s];
            s_m[threadIdx.x] += s_m[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        if (s_x[0] != 0.0) atomicAdd(&out_4[0], s_x[0]);
        if (s_y[0] != 0.0) atomicAdd(&out_4[1], s_y[0]);
        if (s_z[0] != 0.0) atomicAdd(&out_4[2], s_z[0]);
        if (s_m[0] != 0.0) atomicAdd(&out_4[3], s_m[0]);
    }
}

__global__ void k_translateLinear(
    const double * __restrict__ src,
    double * __restrict__ dst,
    int zdim, int ydim, int xdim,
    double vx, double vy, double vz)
{
    const int cz = zdim / 2;
    const int cy = ydim / 2;
    const int cx = xdim / 2;
    const double minx = static_cast<double>(-cx), maxx = static_cast<double>(xdim - cx - 1);
    const double miny = static_cast<double>(-cy), maxy = static_cast<double>(ydim - cy - 1);
    const double minz = static_cast<double>(-cz), maxz = static_cast<double>(zdim - cz - 1);
    constexpr double kEps = 1e-6; // XMIPP_EQUAL_ACCURACY (double)

    const size_t xy = static_cast<size_t>(ydim) * static_cast<size_t>(xdim);
    const size_t n = static_cast<size_t>(zdim) * xy;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
    {
        const int kz = static_cast<int>(idx / xy);
        const size_t rem = idx - static_cast<size_t>(kz) * xy;
        const int iy = static_cast<int>(rem / static_cast<size_t>(xdim));
        const int jx = static_cast<int>(rem - static_cast<size_t>(iy) * static_cast<size_t>(xdim));

        const double xp = static_cast<double>(jx - cx) - vx;
        const double yp = static_cast<double>(iy - cy) - vy;

        if (zdim == 1)
        {
            if (xp < minx - kEps || xp > maxx + kEps || yp < miny - kEps || yp > maxy + kEps)
            {
                dst[idx] = 0.0;
                continue;
            }
            double wx = xp + cx;
            const int m1 = static_cast<int>(wx);
            wx -= m1;
            const int m2 = m1 + 1;

            double wy = yp + cy;
            const int n1 = static_cast<int>(wy);
            wy -= n1;
            const int n2 = n1 + 1;

            double tmp = (1.0 - wy) * (1.0 - wx) * src[static_cast<size_t>(n1) * xdim + m1];
            if (m2 < xdim)
                tmp += (1.0 - wy) * wx * src[static_cast<size_t>(n1) * xdim + m2];
            if (n2 < ydim)
            {
                tmp += wy * (1.0 - wx) * src[static_cast<size_t>(n2) * xdim + m1];
                if (m2 < xdim)
                    tmp += wy * wx * src[static_cast<size_t>(n2) * xdim + m2];
            }
            dst[idx] = tmp;
        }
        else
        {
            const double zp = static_cast<double>(kz - cz) - vz;
            if (xp < minx - kEps || xp > maxx + kEps ||
                yp < miny - kEps || yp > maxy + kEps ||
                zp < minz - kEps || zp > maxz + kEps)
            {
                dst[idx] = 0.0;
                continue;
            }
            double wx = xp + cx; const int m1 = static_cast<int>(wx); wx -= m1; const int m2 = m1 + 1;
            double wy = yp + cy; const int n1 = static_cast<int>(wy); wy -= n1; const int n2 = n1 + 1;
            double wz = zp + cz; const int o1 = static_cast<int>(wz); wz -= o1; const int o2 = o1 + 1;

            double tmp = (1.0 - wz) * (1.0 - wy) * (1.0 - wx) * src[static_cast<size_t>(o1) * xy + static_cast<size_t>(n1) * xdim + m1];
            if (m2 < xdim)
                tmp += (1.0 - wz) * (1.0 - wy) * wx * src[static_cast<size_t>(o1) * xy + static_cast<size_t>(n1) * xdim + m2];
            if (n2 < ydim)
            {
                tmp += (1.0 - wz) * wy * (1.0 - wx) * src[static_cast<size_t>(o1) * xy + static_cast<size_t>(n2) * xdim + m1];
                if (m2 < xdim)
                    tmp += (1.0 - wz) * wy * wx * src[static_cast<size_t>(o1) * xy + static_cast<size_t>(n2) * xdim + m2];
            }
            if (o2 < zdim)
            {
                tmp += wz * (1.0 - wy) * (1.0 - wx) * src[static_cast<size_t>(o2) * xy + static_cast<size_t>(n1) * xdim + m1];
                if (m2 < xdim)
                    tmp += wz * (1.0 - wy) * wx * src[static_cast<size_t>(o2) * xy + static_cast<size_t>(n1) * xdim + m2];
                if (n2 < ydim)
                {
                    tmp += wz * wy * (1.0 - wx) * src[static_cast<size_t>(o2) * xy + static_cast<size_t>(n2) * xdim + m1];
                    if (m2 < xdim)
                        tmp += wz * wy * wx * src[static_cast<size_t>(o2) * xy + static_cast<size_t>(n2) * xdim + m2];
                }
            }
            dst[idx] = tmp;
        }
    }
}

__global__ void k_shiftContinuousFT(
    double2 * __restrict__ data,
    int zdim, int ydim, int xdim,
    double xs, double ys, double zs)
{
    const int iniY = (ydim > 1) ? (ydim / 2) : 0;
    const int iniZ = (zdim > 1) ? (zdim / 2) : 0;
    const size_t xy = static_cast<size_t>(ydim) * static_cast<size_t>(xdim);
    const size_t n = static_cast<size_t>(zdim) * xy;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    constexpr double kTwoPi = 6.28318530717958647692;

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
    {
        const int kz = static_cast<int>(idx / xy);
        const size_t rem = idx - static_cast<size_t>(kz) * xy;
        const int iy = static_cast<int>(rem / static_cast<size_t>(xdim));
        const int jx = static_cast<int>(rem - static_cast<size_t>(iy) * static_cast<size_t>(xdim));

        const double z = static_cast<double>(kz - iniZ);
        const double y = static_cast<double>(iy - iniY);
        const double x = static_cast<double>(jx);
        const double dotp = kTwoPi * (x * xs + y * ys + z * zs);
        double b, a;
        sincos(dotp, &b, &a);
        const double2 v = data[idx];
        const double ac = a * v.x;
        const double bd = b * v.y;
        const double ab_cd = (a + b) * (v.x + v.y);
        data[idx] = make_double2(ac - bd, ab_cd - ac - bd);
    }
}

__global__ void k_solventFlattenSpherical(
    double * __restrict__ vol,
    int zdim, int ydim, int xdim,
    double radius, double width_mask_edge)
{
    const int cz = (zdim > 1) ? (zdim / 2) : 0;
    const int cy = ydim / 2;
    const int cx = xdim / 2;
    const double radius_p = radius + width_mask_edge;
    const double pi_over_w = (width_mask_edge > 0.0) ? (3.14159265358979323846 / width_mask_edge) : 0.0;

    const size_t xy = static_cast<size_t>(ydim) * static_cast<size_t>(xdim);
    const size_t n = static_cast<size_t>(zdim) * xy;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
    {
        const int kz = static_cast<int>(idx / xy);
        const size_t rem = idx - static_cast<size_t>(kz) * xy;
        const int iy = static_cast<int>(rem / static_cast<size_t>(xdim));
        const int jx = static_cast<int>(rem - static_cast<size_t>(iy) * static_cast<size_t>(xdim));

        const double z = (zdim > 1) ? static_cast<double>(kz - cz) : 0.0;
        const double y = static_cast<double>(iy - cy);
        const double x = static_cast<double>(jx - cx);
        const double r = sqrt(z * z + y * y + x * x);
        if (r < radius)
            continue;
        else if (r > radius_p)
            vol[idx] = 0.0;
        else
            vol[idx] *= (0.5 - 0.5 * cos(pi_over_w * (radius_p - r)));
    }
}

__global__ void k_solventFlattenMask(
    double * __restrict__ vol,
    const double * __restrict__ mask,
    size_t n)
{
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
        vol[idx] *= mask[idx];
}

// ---------------------- 3D Persistent Kernels (Exact FP64 Parity) ----------------------

__global__ void k_padVol3DWithOptionalGrid(
    const double * __restrict__ d_vol,
    double * __restrict__ d_Mpad,
    int ori_size, int padoridim, int real_pitch,
    bool do_gridding, bool is_nn_grid, double inv_norm_grid)
{
    const int off = padoridim / 2 - ori_size / 2;
    const int half = ori_size / 2;
    const size_t plane = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);
    const size_t total = static_cast<size_t>(ori_size) * plane;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    constexpr double kPi = 3.14159265358979323846;

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
    {
        const int k = static_cast<int>(idx / plane);
        const size_t rem = idx - static_cast<size_t>(k) * plane;
        const int i = static_cast<int>(rem / static_cast<size_t>(ori_size));
        const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(ori_size));

        double val = d_vol[idx];
        if (do_gridding)
        {
            const double dz = static_cast<double>(k - half);
            const double dy = static_cast<double>(i - half);
            const double dx = static_cast<double>(j - half);
            const double r2 = dz * dz + dy * dy + dx * dx;
            if (r2 > 0.0)
            {
                const double pi_rval = kPi * sqrt(r2) * inv_norm_grid;
                const double sinc = sin(pi_rval) / pi_rval;
                val /= (is_nn_grid ? sinc : (sinc * sinc));
            }
        }
        const size_t dst = (static_cast<size_t>(k + off) * static_cast<size_t>(padoridim) + static_cast<size_t>(i + off))
                         * static_cast<size_t>(real_pitch) + static_cast<size_t>(j + off);
        d_Mpad[dst] = val;
    }
}

__global__ void k_gradExtract3D(
    const cufftDoubleComplex * __restrict__ d_Faux,
    cufftDoubleComplex * __restrict__ d_PPref,
    double * __restrict__ d_prev_power,
    double * __restrict__ d_counter,
    int padoridim, int pad_size, int max_r2,
    double combined_scale, double inv_pad, int spec_len,
    bool calc_prev_power, bool use_smem)
{
    extern __shared__ double smem[];
    double *s_pp = smem;
    double *s_cn = smem + spec_len;
    if (calc_prev_power && use_smem)
    {
        for (int s = threadIdx.x; s < spec_len; s += blockDim.x)
        {
            s_pp[s] = 0.0;
            s_cn[s] = 0.0;
        }
        __syncthreads();
    }

    const int out_x = padoridim / 2 + 1;
    const int in_x = pad_size / 2 + 1;
    const int pad_half = pad_size / 2;
    const size_t faux_xy = static_cast<size_t>(padoridim) * static_cast<size_t>(out_x);
    const size_t ppref_xy = static_cast<size_t>(pad_size) * static_cast<size_t>(in_x);
    const size_t total = static_cast<size_t>(pad_size) * ppref_xy;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
    {
        const int sz = static_cast<int>(idx / ppref_xy);
        const size_t rem = idx - static_cast<size_t>(sz) * ppref_xy;
        const int sy = static_cast<int>(rem / static_cast<size_t>(in_x));
        const int j = static_cast<int>(rem - static_cast<size_t>(sy) * static_cast<size_t>(in_x));

        const int kp = sz - pad_half;
        const int ip = sy - pad_half;
        const long long r2 = static_cast<long long>(kp) * kp + static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;
        if (r2 <= static_cast<long long>(max_r2))
        {
            const int idz = (kp < 0) ? (kp + padoridim) : kp;
            const int idy = (ip < 0) ? (ip + padoridim) : ip;
            cufftDoubleComplex v = d_Faux[static_cast<size_t>(idz) * faux_xy + static_cast<size_t>(idy) * static_cast<size_t>(out_x) + static_cast<size_t>(j)];
            const double mult = (((idz + idy + j) & 1) != 0) ? (-combined_scale) : combined_scale;
            v.x *= mult;
            v.y *= mult;
            d_PPref[idx] = v;

            if (calc_prev_power && r2 < static_cast<long long>(max_r2))
            {
                const int ires = devRound(sqrt(static_cast<double>(r2)) * inv_pad);
                if (ires >= 0 && ires < spec_len)
                {
                    const double amp = sqrt(v.x * v.x + v.y * v.y);
                    if (use_smem)
                    {
                        atomicAdd(&s_pp[ires], amp);
                        atomicAdd(&s_cn[ires], 1.0);
                    }
                    else
                    {
                        atomicAdd(&d_prev_power[ires], amp);
                        atomicAdd(&d_counter[ires], 1.0);
                    }
                }
            }
        }
        else
        {
            d_PPref[idx] = make_cuDoubleComplex(0.0, 0.0);
        }
    }

    if (calc_prev_power && use_smem)
    {
        __syncthreads();
        for (int s = threadIdx.x; s < spec_len; s += blockDim.x)
        {
            if (s_cn[s] != 0.0)
            {
                atomicAdd(&d_prev_power[s], s_pp[s]);
                atomicAdd(&d_counter[s], s_cn[s]);
            }
        }
    }
}

__global__ void k_gradUpdate3DLocal(
    cufftDoubleComplex * __restrict__ d_PPref,
    const cufftDoubleComplex * __restrict__ d_grad,
    const double * __restrict__ d_fsc_est,
    int fsc_len, int pad_size, int max_r2,
    double inv_pad, double grad_stepsize, double eff_tau2_fudge)
{
    const int in_x = pad_size / 2 + 1;
    const int pad_half = pad_size / 2;
    const size_t xy = static_cast<size_t>(pad_size) * static_cast<size_t>(in_x);
    const size_t total = static_cast<size_t>(pad_size) * xy;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    const double inv_tau = 1.0 / eff_tau2_fudge;

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
    {
        const int sz = static_cast<int>(idx / xy);
        const size_t rem = idx - static_cast<size_t>(sz) * xy;
        const int sy = static_cast<int>(rem / static_cast<size_t>(in_x));
        const int j = static_cast<int>(rem - static_cast<size_t>(sy) * static_cast<size_t>(in_x));

        const int kp = sz - pad_half;
        const int ip = sy - pad_half;
        const long long r2 = static_cast<long long>(kp) * kp + static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;
        if (r2 < static_cast<long long>(max_r2))
        {
            const int ires = devRound(sqrt(static_cast<double>(r2)) * inv_pad);
            const double fsc = (ires >= 0 && ires < fsc_len) ? d_fsc_est[ires] : 0.0;
            const cufftDoubleComplex p = d_PPref[idx];
            const cufftDoubleComplex g = d_grad[idx];
            const double c = (1.0 - fsc) * inv_tau;
            d_PPref[idx] = make_cuDoubleComplex(
                p.x + grad_stepsize * (fsc * g.x - c * p.x),
                p.y + grad_stepsize * (fsc * g.y - c * p.y));
        }
    }
}

__global__ void k_decenterUpsizeSign3D(
    const cufftDoubleComplex * __restrict__ d_PPref,
    cufftDoubleComplex * __restrict__ d_out,
    int pad_size, int in_x, int padoridim, int out_x, int max_r2)
{
    const int pad_half = pad_size / 2;
    const long long win_max_r2 = static_cast<long long>(in_x - 1) * static_cast<long long>(in_x - 1);
    const size_t in_xy = static_cast<size_t>(pad_size) * static_cast<size_t>(in_x);
    const size_t out_xy = static_cast<size_t>(padoridim) * static_cast<size_t>(out_x);
    const size_t total = static_cast<size_t>(pad_size) * in_xy;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
    {
        const int sz = static_cast<int>(idx / in_xy);
        const size_t rem = idx - static_cast<size_t>(sz) * in_xy;
        const int sy = static_cast<int>(rem / static_cast<size_t>(in_x));
        const int j = static_cast<int>(rem - static_cast<size_t>(sy) * static_cast<size_t>(in_x));
        const int kp = sz - pad_half;
        const int ip = sy - pad_half;
        const long long r2 = static_cast<long long>(kp) * kp + static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;
        if (r2 <= static_cast<long long>(max_r2) && r2 <= win_max_r2)
        {
            const int ok = (kp < 0) ? (kp + padoridim) : kp;
            const int oi = (ip < 0) ? (ip + padoridim) : ip;
            cufftDoubleComplex v = d_PPref[idx];
            if (((ok + oi + j) & 1) != 0) { v.x = -v.x; v.y = -v.y; }
            d_out[static_cast<size_t>(ok) * out_xy + static_cast<size_t>(oi) * static_cast<size_t>(out_x) + static_cast<size_t>(j)] = v;
        }
    }
}

__global__ void k_decenterDownsizeSign3D(
    const cufftDoubleComplex * __restrict__ d_PPref,
    cufftDoubleComplex * __restrict__ d_out,
    int pad_size, int in_x, int padoridim, int out_x, int max_r2)
{
    const int pad_half = pad_size / 2;
    const size_t in_xy = static_cast<size_t>(pad_size) * static_cast<size_t>(in_x);
    const size_t out_xy = static_cast<size_t>(padoridim) * static_cast<size_t>(out_x);
    const size_t total = static_cast<size_t>(padoridim) * out_xy;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
    {
        const int k = static_cast<int>(idx / out_xy);
        const size_t rem = idx - static_cast<size_t>(k) * out_xy;
        const int i = static_cast<int>(rem / static_cast<size_t>(out_x));
        const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(out_x));
        const int kp = (k < out_x) ? k : (k - padoridim);
        const int ip = (i < out_x) ? i : (i - padoridim);
        const long long r2 = static_cast<long long>(kp) * kp + static_cast<long long>(ip) * ip + static_cast<long long>(j) * j;
        cufftDoubleComplex v = make_cuDoubleComplex(0.0, 0.0);
        if (r2 <= static_cast<long long>(max_r2) &&
            kp >= -pad_half && kp <= pad_half &&
            ip >= -pad_half && ip <= pad_half &&
            j < in_x)
        {
            const size_t sidx = static_cast<size_t>(kp + pad_half) * in_xy
                              + static_cast<size_t>(ip + pad_half) * static_cast<size_t>(in_x) + static_cast<size_t>(j);
            v = d_PPref[sidx];
            if (((k + i + j) & 1) != 0) { v.x = -v.x; v.y = -v.y; }
        }
        d_out[idx] = v;
    }
}

__global__ void k_softMaskBgReduce3DLocal(
    const double * __restrict__ d_buf,
    int padoridim, int real_pitch, int ori_size,
    double inv_normfft, double cosine_width,
    double * __restrict__ d_bg_accum)
{
    const int off = padoridim / 2 - ori_size / 2;
    const int half = ori_size / 2;
    const double radius = static_cast<double>(ori_size) * 0.5;
    const double radius_p = radius + cosine_width;
    const double r2_min = radius * radius;
    const double r2_max = radius_p * radius_p;
    const double pi_over_cw = (cosine_width > 0.0) ? (3.14159265358979323846 / cosine_width) : 0.0;

    const size_t plane = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);
    const size_t total = static_cast<size_t>(ori_size) * plane;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

    double l_sum = 0.0, l_bg = 0.0;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
    {
        const int k = static_cast<int>(idx / plane);
        const size_t rem = idx - static_cast<size_t>(k) * plane;
        const int i = static_cast<int>(rem / static_cast<size_t>(ori_size));
        const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(ori_size));
        const double zk = static_cast<double>(k - half);
        const double yi = static_cast<double>(i - half);
        const double xj = static_cast<double>(j - half);
        const double r2 = zk * zk + yi * yi + xj * xj;
        if (r2 < r2_min) continue;
        const size_t sidx = (static_cast<size_t>(k + off) * static_cast<size_t>(padoridim) + static_cast<size_t>(i + off))
                          * static_cast<size_t>(real_pitch) + static_cast<size_t>(j + off);
        const double val = d_buf[sidx] * inv_normfft;
        if (r2 > r2_max)
        {
            l_sum += 1.0;
            l_bg += val;
        }
        else
        {
            const double r = sqrt(r2);
            const double rc = 0.5 + 0.5 * cos(pi_over_cw * (radius_p - r));
            l_sum += rc;
            l_bg += rc * val;
        }
    }

    __shared__ double s_sum[256], s_bg[256];
    s_sum[threadIdx.x] = l_sum; s_bg[threadIdx.x] = l_bg;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
        {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
            s_bg[threadIdx.x] += s_bg[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        if (s_sum[0] != 0.0) atomicAdd(&d_bg_accum[0], s_sum[0]);
        if (s_bg[0] != 0.0)  atomicAdd(&d_bg_accum[1], s_bg[0]);
    }
}

__global__ void k_windowSoftMask3DLocal(
    const double * __restrict__ d_buf,
    double * __restrict__ d_vol_out,
    int padoridim, int real_pitch, int ori_size,
    double inv_normfft, double cosine_width,
    const double * __restrict__ d_bg_accum)
{
    const int off = padoridim / 2 - ori_size / 2;
    const int half = ori_size / 2;
    const double radius = static_cast<double>(ori_size) * 0.5;
    const double radius_p = radius + cosine_width;
    const double r2_min = radius * radius;
    const double r2_max = radius_p * radius_p;
    const double pi_over_cw = (cosine_width > 0.0) ? (3.14159265358979323846 / cosine_width) : 0.0;

    const double sum = d_bg_accum[0];
    const double sum_bg = (sum != 0.0) ? (d_bg_accum[1] / sum) : 0.0;

    const size_t plane = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);
    const size_t total = static_cast<size_t>(ori_size) * plane;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
    {
        const int k = static_cast<int>(idx / plane);
        const size_t rem = idx - static_cast<size_t>(k) * plane;
        const int i = static_cast<int>(rem / static_cast<size_t>(ori_size));
        const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(ori_size));
        const double zk = static_cast<double>(k - half);
        const double yi = static_cast<double>(i - half);
        const double xj = static_cast<double>(j - half);
        const double r2 = zk * zk + yi * yi + xj * xj;
        const size_t sidx = (static_cast<size_t>(k + off) * static_cast<size_t>(padoridim) + static_cast<size_t>(i + off))
                          * static_cast<size_t>(real_pitch) + static_cast<size_t>(j + off);
        double val = d_buf[sidx] * inv_normfft;
        if (r2 >= r2_min)
        {
            if (r2 > r2_max)
            {
                val = sum_bg;
            }
            else
            {
                const double r = sqrt(r2);
                const double rc = 0.5 + 0.5 * cos(pi_over_cw * (radius_p - r));
                val = (1.0 - rc) * val + rc * sum_bg;
            }
        }
        d_vol_out[idx] = val;
    }
}

// Fused 3D projector extract directly to float2 (or double2) + power spectrum
__global__ void k_projExtract3DFused(
    const cufftDoubleComplex * __restrict__ d_Faux,
    double2 * __restrict__ d_data_d2, // optional (NULL if direct float2)
    float2 * __restrict__ d_data_f2,  // optional (NULL if host double2)
    double * __restrict__ d_ps,
    double * __restrict__ d_cnt,
    int padoridim, int pad_size, int spec_sz,
    int max_r2, int min_r2,
    double combined_scale, double inv_pad,
    const double * __restrict__ d_fmask,
    int fx, int fy, int fz,
    bool do_fmask, bool use_smem)
{
    extern __shared__ double smem[];
    double *s_ps = smem;
    double *s_cnt = smem + spec_sz;
    if (use_smem)
    {
        for (int s = threadIdx.x; s < spec_sz; s += blockDim.x)
        {
            s_ps[s] = 0.0;
            s_cnt[s] = 0.0;
        }
        __syncthreads();
    }

    const int out_x = padoridim / 2 + 1;
    const int in_x = pad_size / 2 + 1;
    const int pad_half = pad_size / 2;
    const int neg_lim = padoridim - out_x;
    const size_t faux_xy = static_cast<size_t>(padoridim) * static_cast<size_t>(out_x);
    const size_t dst_xy = static_cast<size_t>(pad_size) * static_cast<size_t>(in_x);
    const size_t total = static_cast<size_t>(pad_size) * dst_xy;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
    {
        const int sz = static_cast<int>(idx / dst_xy);
        const size_t rem = idx - static_cast<size_t>(sz) * dst_xy;
        const int sy = static_cast<int>(rem / static_cast<size_t>(in_x));
        const int jp = static_cast<int>(rem - static_cast<size_t>(sy) * static_cast<size_t>(in_x));

        const int kp = sz - pad_half;
        const int ip = sy - pad_half;
        const long long r2 = static_cast<long long>(kp) * kp + static_cast<long long>(ip) * ip + static_cast<long long>(jp) * jp;
        if (r2 <= static_cast<long long>(max_r2) &&
            kp >= -neg_lim && kp < out_x &&
            ip >= -neg_lim && ip < out_x &&
            jp < out_x)
        {
            const int idz = (kp < 0) ? (kp + padoridim) : kp;
            const int idy = (ip < 0) ? (ip + padoridim) : ip;

            double w = 1.0;
            if (do_fmask)
            {
                int lkp = devRound(kp * inv_pad);
                int lip = devRound(ip * inv_pad);
                int ljp = devRound(jp * inv_pad);
                lkp = (lkp < 0) ? (lkp + fz) : lkp;
                lip = (lip < 0) ? (lip + fy) : lip;
                w = d_fmask[(static_cast<size_t>(lkp) * fy + lip) * fx + ljp];
            }

            cufftDoubleComplex v = d_Faux[static_cast<size_t>(idz) * faux_xy + static_cast<size_t>(idy) * static_cast<size_t>(out_x) + static_cast<size_t>(jp)];
            const double mult = combined_scale * ((((idz + idy + jp) & 1) != 0) ? -1.0 : 1.0) * w;
            v.x *= mult;
            v.y *= mult;

            const bool zeroed = (r2 <= static_cast<long long>(min_r2));
            if (d_data_d2)
                d_data_d2[idx] = zeroed ? make_double2(0.0, 0.0) : make_double2(v.x, v.y);
            if (d_data_f2)
                d_data_f2[idx] = zeroed ? make_float2(0.0f, 0.0f) : make_float2(static_cast<float>(v.x), static_cast<float>(v.y));

            const int ires = devRound(sqrt(static_cast<double>(r2)) * inv_pad);
            if (ires >= 0 && ires < spec_sz)
            {
                const double pval = (v.x * v.x + v.y * v.y) * 0.5;
                if (use_smem)
                {
                    atomicAdd(&s_ps[ires], pval);
                    atomicAdd(&s_cnt[ires], w);
                }
                else
                {
                    atomicAdd(&d_ps[ires], pval);
                    atomicAdd(&d_cnt[ires], w);
                }
            }
        }
        else
        {
            if (d_data_d2) d_data_d2[idx] = make_double2(0.0, 0.0);
            if (d_data_f2) d_data_f2[idx] = make_float2(0.0f, 0.0f);
        }
    }

    if (use_smem)
    {
        __syncthreads();
        for (int s = threadIdx.x; s < spec_sz; s += blockDim.x)
        {
            if (s_ps[s] != 0.0) atomicAdd(&d_ps[s], s_ps[s]);
            if (s_cnt[s] != 0.0) atomicAdd(&d_cnt[s], s_cnt[s]);
        }
    }
}

// ---------------------- Per-Device Persistent 3D Plan + Scratch Pool ----------------------

struct Dev3DCache {
    std::mutex mu;
    int dev_id = -1;
    cudaStream_t stream = nullptr;

    // Cached 3D in-place D2Z & Z2D plans keyed by padoridim (created lazily, auto-alloc disabled => ~0 VRAM)
    int plan_padoridim = 0;
    cufftHandle plan_d2z = 0;
    cufftHandle plan_z2d = 0;
    size_t ws_d2z = 0;
    size_t ws_z2d = 0;
    bool has_d2z = false;
    bool has_z2d = false;

    // Reusable device scratch buffers
    void *d_buf = nullptr;     size_t cap_buf = 0;
    void *d_work = nullptr;    size_t cap_work = 0;
    void *d_ppref = nullptr;   size_t cap_ppref = 0;
    void *d_grad = nullptr;    size_t cap_grad = 0;
    double *d_vol = nullptr;   size_t cap_vol = 0;
    double *d_small = nullptr; size_t cap_small = 0;
    float2 *d_f2 = nullptr;    size_t cap_f2 = 0;

    bool ensureStream() {
        if (stream != nullptr) return true;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            stream = nullptr;
            return false;
        }
        return true;
    }

    void resetPlansIfDimChanged(int padoridim) {
        if (plan_padoridim == padoridim)
            return;
        if (has_d2z || has_z2d) {
            if (stream) cudaStreamSynchronize(stream);
            if (has_d2z) { cufftDestroy(plan_d2z); plan_d2z = 0; ws_d2z = 0; has_d2z = false; }
            if (has_z2d) { cufftDestroy(plan_z2d); plan_z2d = 0; ws_z2d = 0; has_z2d = false; }
        }
        plan_padoridim = padoridim;
    }

    bool ensurePlanD2Z(int padoridim) {
        resetPlansIfDimChanged(padoridim);
        if (has_d2z) return true;
        if (!ensureStream()) return false;

        const int out_x = padoridim / 2 + 1;
        const int real_pitch = 2 * out_x;
        long long int n[3] = {padoridim, padoridim, padoridim};
        long long int r_embed[3] = {padoridim, padoridim, real_pitch};
        long long int c_embed[3] = {padoridim, padoridim, out_x};
        const long long int rdist = static_cast<long long int>(padoridim) * padoridim * real_pitch;
        const long long int cdist = static_cast<long long int>(padoridim) * padoridim * out_x;

        if (cufftCreate(&plan_d2z) != CUFFT_SUCCESS) return false;
        if (cufftSetAutoAllocation(plan_d2z, 0) != CUFFT_SUCCESS ||
            cufftSetStream(plan_d2z, stream) != CUFFT_SUCCESS ||
            cufftMakePlanMany64(plan_d2z, 3, n, r_embed, 1, rdist, c_embed, 1, cdist, CUFFT_D2Z, 1, &ws_d2z) != CUFFT_SUCCESS)
        {
            cufftDestroy(plan_d2z);
            plan_d2z = 0;
            ws_d2z = 0;
            return false;
        }
        has_d2z = true;
        return true;
    }

    bool ensurePlanZ2D(int padoridim) {
        resetPlansIfDimChanged(padoridim);
        if (has_z2d) return true;
        if (!ensureStream()) return false;

        const int out_x = padoridim / 2 + 1;
        const int real_pitch = 2 * out_x;
        long long int n[3] = {padoridim, padoridim, padoridim};
        long long int r_embed[3] = {padoridim, padoridim, real_pitch};
        long long int c_embed[3] = {padoridim, padoridim, out_x};
        const long long int rdist = static_cast<long long int>(padoridim) * padoridim * real_pitch;
        const long long int cdist = static_cast<long long int>(padoridim) * padoridim * out_x;

        if (cufftCreate(&plan_z2d) != CUFFT_SUCCESS) return false;
        if (cufftSetAutoAllocation(plan_z2d, 0) != CUFFT_SUCCESS ||
            cufftSetStream(plan_z2d, stream) != CUFFT_SUCCESS ||
            cufftMakePlanMany64(plan_z2d, 3, n, c_embed, 1, cdist, r_embed, 1, rdist, CUFFT_Z2D, 1, &ws_z2d) != CUFFT_SUCCESS)
        {
            cufftDestroy(plan_z2d);
            plan_z2d = 0;
            ws_z2d = 0;
            return false;
        }
        has_z2d = true;
        return true;
    }

    bool ensurePlans(int padoridim) {
        return ensurePlanD2Z(padoridim) && ensurePlanZ2D(padoridim);
    }

    template <typename T>
    static bool ensureBuf(T *&ptr, size_t &cap, size_t need, size_t reserve_bytes) {
        if (need <= cap && ptr != nullptr)
            return true;
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
        if (need == 0) return true;
        size_t mfree = 0, mtot = 0;
        if (cudaMemGetInfo(&mfree, &mtot) != cudaSuccess || mfree < need + reserve_bytes) {
            cudaGetLastError();
            return false;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&ptr), need) != cudaSuccess) {
            cudaGetLastError();
            ptr = nullptr;
            cap = 0;
            return false;
        }
        cap = need;
        return true;
    }

    void releaseScratchOnly() {
        if (stream) cudaStreamSynchronize(stream);
        if (d_f2)    { cudaFree(d_f2);    d_f2 = nullptr;    cap_f2 = 0; }
        if (d_small) { cudaFree(d_small); d_small = nullptr; cap_small = 0; }
        if (d_vol)   { cudaFree(d_vol);   d_vol = nullptr;   cap_vol = 0; }
        if (d_grad)  { cudaFree(d_grad);  d_grad = nullptr;  cap_grad = 0; }
        if (d_ppref) { cudaFree(d_ppref); d_ppref = nullptr; cap_ppref = 0; }
        if (d_work)  { cudaFree(d_work);  d_work = nullptr;  cap_work = 0; }
        if (d_buf)   { cudaFree(d_buf);   d_buf = nullptr;   cap_buf = 0; }
        cudaGetLastError();
    }

    void releaseAll() {
        releaseScratchOnly();
        if (has_d2z) { cufftDestroy(plan_d2z); plan_d2z = 0; ws_d2z = 0; has_d2z = false; }
        if (has_z2d) { cufftDestroy(plan_z2d); plan_z2d = 0; ws_z2d = 0; has_z2d = false; }
        plan_padoridim = 0;
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
        cudaGetLastError();
    }
};

struct Dev3DCacheRegistry {
    std::mutex mu;
    std::unordered_map<int, Dev3DCache*> map;

    Dev3DCache *get(int dev_id) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = map.find(dev_id);
        if (it != map.end()) return it->second;
        Dev3DCache *c = new Dev3DCache();
        c->dev_id = dev_id;
        map[dev_id] = c;
        return c;
    }

    void releaseAll() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto &kv : map) {
            Dev3DCache *c = kv.second;
            std::lock_guard<std::mutex> dlk(c->mu);
            ScopedDevice g(c->dev_id);
            if (g.ok)
                c->releaseAll();
        }
    }
};

static Dev3DCacheRegistry &getDev3DCacheRegistry()
{
    static Dev3DCacheRegistry *reg = new Dev3DCacheRegistry();
    return *reg;
}

} // anonymous namespace

// ---------------------- Public API: Trim Gating ----------------------

bool shouldTrimSlabsForVdam(int device_id, bool dim_changed)
{
    if (vdamSkipTrimMode() == 0)
        return true;
    if (dim_changed)
        return true;
    ScopedDevice g(device_id);
    if (!g.ok)
        return true;
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || tot_b == 0)
    {
        cudaGetLastError();
        return true;
    }
    // Trim only when free VRAM drops to <= min(30% of total VRAM, 4 GiB)
    // (avoids wasting 24-58 GiB threshold headroom on 80-192 GB A100/H100/B200 GPUs).
    const size_t trim_thresh = std::min<size_t>((tot_b * 30ULL) / 100ULL, 4ULL << 30);
    return free_b <= trim_thresh;
}

// ---------------------- Public API: Multi-GPU Direct-PPref Broadcast ----------------------

bool broadcast3DTextureArray(
    int src_dev,
    void *src_cuda_array,
    const std::vector<int> &dst_devs,
    const std::vector<void*> &dst_cuda_arrays,
    int xdim,
    int ydim,
    int zdim)
{
    if (src_dev < 0 || !src_cuda_array || xdim <= 0 || ydim <= 0 || zdim <= 0)
        return false;
    if (dst_devs.size() != dst_cuda_arrays.size())
        return false;
    if (dst_devs.empty())
        return true;

    const cudaExtent ext = make_cudaExtent(static_cast<size_t>(xdim), static_cast<size_t>(ydim), static_cast<size_t>(zdim));
    bool all_peer_ok = true;

    for (size_t i = 0; i < dst_devs.size(); i++)
    {
        const int ddev = dst_devs[i];
        void *darr = dst_cuda_arrays[i];
        if (!darr) return false;
        if (ddev == src_dev && darr == src_cuda_array)
            continue;

        if (!tryEnablePeerAccess(src_dev, ddev) || !tryEnablePeerAccess(ddev, src_dev))
        {
            all_peer_ok = false;
            break;
        }

        ScopedDevice g(ddev);
        if (!g.ok) { all_peer_ok = false; break; }

        cudaMemcpy3DPeerParms p = {0};
        p.srcArray = static_cast<cudaArray_t>(src_cuda_array);
        p.srcDevice = src_dev;
        p.dstArray = static_cast<cudaArray_t>(darr);
        p.dstDevice = ddev;
        p.extent = ext;

        cudaError_t err = cudaMemcpy3DPeer(&p);
        if (err != cudaSuccess)
        {
            cudaGetLastError();
            all_peer_ok = false;
            break;
        }
    }

    if (all_peer_ok)
        return true;

    // Guaranteed pinned host staging fallback
    const size_t bytes = static_cast<size_t>(xdim) * static_cast<size_t>(ydim) * static_cast<size_t>(zdim) * sizeof(float2);
    PinnedHostStage &stage = getPinnedStage();
    std::lock_guard<std::mutex> lk(stage.mu);
    void *hbuf = stage.ensure(bytes);
    if (!hbuf) return false;

    {
        ScopedDevice gs(src_dev);
        if (!gs.ok) return false;
        cudaMemcpy3DParms cp = {0};
        cp.srcArray = static_cast<cudaArray_t>(src_cuda_array);
        cp.dstPtr = make_cudaPitchedPtr(hbuf, static_cast<size_t>(xdim) * sizeof(float2), static_cast<size_t>(xdim), static_cast<size_t>(ydim));
        cp.extent = ext;
        cp.kind = cudaMemcpyDeviceToHost;
        if (cudaMemcpy3D(&cp) != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
    }

    for (size_t i = 0; i < dst_devs.size(); i++)
    {
        const int ddev = dst_devs[i];
        void *darr = dst_cuda_arrays[i];
        if (ddev == src_dev && darr == src_cuda_array)
            continue;
        ScopedDevice gd(ddev);
        if (!gd.ok) return false;
        cudaMemcpy3DParms cp = {0};
        cp.srcPtr = make_cudaPitchedPtr(hbuf, static_cast<size_t>(xdim) * sizeof(float2), static_cast<size_t>(xdim), static_cast<size_t>(ydim));
        cp.dstArray = static_cast<cudaArray_t>(darr);
        cp.extent = ext;
        cp.kind = cudaMemcpyHostToDevice;
        if (cudaMemcpy3D(&cp) != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
    }
    return true;
}

bool readback3DTextureArray(
    int dev_id,
    void *cuda_array,
    int xdim,
    int ydim,
    int zdim,
    std::vector<float> &out_xy_interleaved)
{
    if (dev_id < 0 || !cuda_array || xdim <= 0 || ydim <= 0 || zdim <= 0)
        return false;
    ScopedDevice g(dev_id);
    if (!g.ok) return false;

    const size_t total = static_cast<size_t>(xdim) * static_cast<size_t>(ydim) * static_cast<size_t>(zdim);
    out_xy_interleaved.resize(total * 2);

    cudaMemcpy3DParms cp = {0};
    cp.srcArray = static_cast<cudaArray_t>(cuda_array);
    cp.dstPtr = make_cudaPitchedPtr(out_xy_interleaved.data(), static_cast<size_t>(xdim) * sizeof(float2),
                                    static_cast<size_t>(xdim), static_cast<size_t>(ydim));
    cp.extent = make_cudaExtent(static_cast<size_t>(xdim), static_cast<size_t>(ydim), static_cast<size_t>(zdim));
    cp.kind = cudaMemcpyDeviceToHost;
    if (cudaMemcpy3D(&cp) != cudaSuccess)
    {
        cudaGetLastError();
        return false;
    }
    return true;
}

bool readback2DTexturePitched(
    int dev_id,
    void *tex2d_ptr,
    size_t pitch_bytes,
    int xdim,
    int ydim,
    std::vector<float> &out_xy_interleaved)
{
    if (dev_id < 0 || !tex2d_ptr || pitch_bytes == 0 || xdim <= 0 || ydim <= 0)
        return false;
    ScopedDevice g(dev_id);
    if (!g.ok) return false;

    const size_t total = static_cast<size_t>(xdim) * static_cast<size_t>(ydim);
    out_xy_interleaved.resize(total * 2);

    if (cudaMemcpy2D(out_xy_interleaved.data(), static_cast<size_t>(xdim) * sizeof(float2),
                     tex2d_ptr, pitch_bytes,
                     static_cast<size_t>(xdim) * sizeof(float2), static_cast<size_t>(ydim),
                     cudaMemcpyDeviceToHost) != cudaSuccess)
    {
        cudaGetLastError();
        return false;
    }
    return true;
}

// ---------------------- Public API: Persistent 3D Grad Reconstruct ----------------------

static bool runGrad3DCoreOnDevice(
    Dev3DCache &cache,
    const double *d_vol_in_ptr,
    const double2 *d_grad_in_ptr,
    double *d_vol_out_ptr,
    int ori_size,
    int pad_size,
    int padoridim,
    double padding_factor,
    double normfft,
    int max_r2,
    double grad_stepsize,
    double tau2_fudge,
    bool use_fsc,
    const double *h_fsc_spectrum,
    int fsc_len,
    const double *h_mom1_noise_power,
    int mom1_noise_len,
    size_t reserve_bytes)
{
    if (!cache.ensurePlans(padoridim))
        return false;

    const int in_x = pad_size / 2 + 1;
    const int out_x = padoridim / 2 + 1;
    const int real_pitch = 2 * out_x;
    const int spec_len = ori_size / 2 + 1;

    const size_t vol_elems = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);
    const size_t pad_c_elems = static_cast<size_t>(padoridim) * static_cast<size_t>(padoridim) * static_cast<size_t>(out_x);
    const size_t ppref_elems = static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size) * static_cast<size_t>(in_x);

    const size_t buf_bytes = pad_c_elems * sizeof(cufftDoubleComplex);
    const size_t ppref_bytes = ppref_elems * sizeof(cufftDoubleComplex);
    const size_t work_bytes = std::max(cache.ws_d2z, cache.ws_z2d);
    const int fsc_alloc_len = std::max(spec_len, fsc_len);
    const size_t small_bytes = static_cast<size_t>(3 * fsc_alloc_len + 4) * sizeof(double);

    if (!Dev3DCache::ensureBuf(cache.d_buf, cache.cap_buf, buf_bytes, reserve_bytes) ||
        !Dev3DCache::ensureBuf(cache.d_work, cache.cap_work, work_bytes, reserve_bytes) ||
        !Dev3DCache::ensureBuf(cache.d_ppref, cache.cap_ppref, ppref_bytes, reserve_bytes) ||
        !Dev3DCache::ensureBuf(cache.d_small, cache.cap_small, small_bytes, reserve_bytes))
    {
        cache.releaseScratchOnly();
        return false;
    }

    cudaStream_t st = cache.stream;
    cufftDoubleComplex *d_buf = static_cast<cufftDoubleComplex*>(cache.d_buf);
    cufftDoubleComplex *d_PPref = static_cast<cufftDoubleComplex*>(cache.d_ppref);
    double *d_prev_power = cache.d_small;
    double *d_counter = cache.d_small + fsc_alloc_len;
    double *d_fsc_est = cache.d_small + 2 * fsc_alloc_len;
    double *d_bg_accum = cache.d_small + 3 * fsc_alloc_len;

    const int threads = 256;
    const int blocks_vol = static_cast<int>(std::min<size_t>((vol_elems + threads - 1) / threads, 65535ULL));
    const int blocks_ppref = static_cast<int>(std::min<size_t>((ppref_elems + threads - 1) / threads, 65535ULL));

    // Stage 1: zero d_buf -> centered pad -> D2Z
    if (cudaMemsetAsync(d_buf, 0, buf_bytes, st) != cudaSuccess)
        return false;
    k_padVol3DWithOptionalGrid<<<blocks_vol, threads, 0, st>>>(
        d_vol_in_ptr, reinterpret_cast<double*>(d_buf), ori_size, padoridim, real_pitch, false, false, 0.0);
    if (work_bytes > 0 && cufftSetWorkArea(cache.plan_d2z, cache.d_work) != CUFFT_SUCCESS)
        return false;
    if (cufftExecD2Z(cache.plan_d2z, reinterpret_cast<cufftDoubleReal*>(d_buf), d_buf) != CUFFT_SUCCESS)
        return false;

    // Stage 2: Extract centered PPref + prev_power histogram
    const double mpad_size = static_cast<double>(padoridim) * padoridim * padoridim;
    const double combined_scale = normfft / mpad_size;
    const double inv_pad = 1.0 / padding_factor;
    const bool need_prev = (!use_fsc && mom1_noise_len > 0);
    if (need_prev)
    {
        if (cudaMemsetAsync(d_prev_power, 0, static_cast<size_t>(2 * fsc_alloc_len) * sizeof(double), st) != cudaSuccess)
            return false;
    }
    const bool use_smem = (need_prev && spec_len > 0 && spec_len <= 1024);
    const size_t smem_bytes = use_smem ? (2ULL * static_cast<size_t>(spec_len) * sizeof(double)) : 0ULL;
    k_gradExtract3D<<<512, threads, smem_bytes, st>>>(
        d_buf, d_PPref, d_prev_power, d_counter, padoridim, pad_size, max_r2,
        combined_scale, inv_pad, spec_len, need_prev, use_smem);

    // Stage 3: Compute fsc_estimate
    std::vector<double> h_fsc_est;
    double eff_tau2_fudge = tau2_fudge;
    if (!use_fsc)
    {
        h_fsc_est.assign(static_cast<size_t>(spec_len), 0.0);
        if (mom1_noise_len > 0)
        {
            std::vector<double> h_prev(static_cast<size_t>(spec_len), 0.0);
            std::vector<double> h_cnt(static_cast<size_t>(spec_len), 0.0);
            if (cudaMemcpyAsync(h_prev.data(), d_prev_power, static_cast<size_t>(spec_len) * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaMemcpyAsync(h_cnt.data(), d_counter, static_cast<size_t>(spec_len) * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess)
                return false;
            for (int i = 0; i < spec_len; i++)
            {
                if (h_cnt[i] > 0.0)
                {
                    const double prev = h_prev[i] / h_cnt[i];
                    double snr = 0.0;
                    if (i < mom1_noise_len && static_cast<double>(h_mom1_noise_power[i]) > 0.0)
                        snr = 2.0 * tau2_fudge * prev / static_cast<double>(h_mom1_noise_power[i]);
                    const double f = snr / (1.0 + snr);
                    const double fsc_spec_i = (i < fsc_len) ? static_cast<double>(h_fsc_spectrum[i]) : 0.0;
                    const double f_max = (f > fsc_spec_i) ? f : fsc_spec_i;
                    h_fsc_est[i] = (f_max < 1.0) ? f_max : 1.0;
                }
            }
        }
        else
        {
            h_fsc_est.assign(static_cast<size_t>(spec_len), 1.0);
        }
        eff_tau2_fudge = 1.0;
    }
    else
    {
        h_fsc_est.resize(static_cast<size_t>(fsc_len));
        for (int i = 0; i < fsc_len; i++)
            h_fsc_est[i] = static_cast<double>(h_fsc_spectrum[i]);
    }

    const int fsc_est_len = static_cast<int>(h_fsc_est.size());
    if (cudaMemcpyAsync(d_fsc_est, h_fsc_est.data(), static_cast<size_t>(fsc_est_len) * sizeof(double), cudaMemcpyHostToDevice, st) != cudaSuccess)
        return false;

    // Stage 4: Gradient update
    k_gradUpdate3DLocal<<<blocks_ppref, threads, 0, st>>>(
        d_PPref, reinterpret_cast<const cufftDoubleComplex*>(d_grad_in_ptr),
        d_fsc_est, fsc_est_len, pad_size, max_r2, inv_pad, grad_stepsize, eff_tau2_fudge);

    // Stage 5: Decenter + windowFourierTransform + CenterFFTbySign into d_buf
    if (out_x > in_x)
    {
        if (cudaMemsetAsync(d_buf, 0, buf_bytes, st) != cudaSuccess)
            return false;
        k_decenterUpsizeSign3D<<<blocks_ppref, threads, 0, st>>>(d_PPref, d_buf, pad_size, in_x, padoridim, out_x, max_r2);
    }
    else
    {
        const int blocks_out = static_cast<int>(std::min<size_t>((pad_c_elems + threads - 1) / threads, 65535ULL));
        k_decenterDownsizeSign3D<<<blocks_out, threads, 0, st>>>(d_PPref, d_buf, pad_size, in_x, padoridim, out_x, max_r2);
    }

    // Stage 6: In-place Z2D
    if (work_bytes > 0 && cufftSetWorkArea(cache.plan_z2d, cache.d_work) != CUFFT_SUCCESS)
        return false;
    if (cufftExecZ2D(cache.plan_z2d, d_buf, reinterpret_cast<cufftDoubleReal*>(d_buf)) != CUFFT_SUCCESS)
        return false;

    // Stage 7: softMaskOutsideMap(Mout) (default cosine_width = 3.0) + window + 1/normfft
    if (cudaMemsetAsync(d_bg_accum, 0, 2 * sizeof(double), st) != cudaSuccess)
        return false;
    const double inv_normfft = 1.0 / normfft;
    const int blocks_reduce = static_cast<int>(std::min<size_t>((vol_elems + threads - 1) / threads, 512ULL));
    k_softMaskBgReduce3DLocal<<<blocks_reduce, threads, 0, st>>>(
        reinterpret_cast<const double*>(d_buf), padoridim, real_pitch, ori_size, inv_normfft, 3.0, d_bg_accum);
    k_windowSoftMask3DLocal<<<blocks_vol, threads, 0, st>>>(
        reinterpret_cast<const double*>(d_buf), d_vol_out_ptr, padoridim, real_pitch, ori_size, inv_normfft, 3.0, d_bg_accum);

    return (cudaGetLastError() == cudaSuccess);
}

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
    size_t min_free_bytes)
{
    (void)r_max;
    if (sizeof(RFLOAT) != sizeof(double) || sizeof(Complex) != sizeof(double2))
        return false;
    if (ori_size <= 0 || pad_size <= 0 || (pad_size & 1) == 0 || padoridim <= 0 || padoridim < ori_size || (padoridim & 1) != 0 ||
        max_r2 < 0 || padding_factor <= 0.0 || normfft == 0.0 || !h_vol_in || !h_grad_data || !h_vol_out)
        return false;

    CudaDeviceSemGuard sem_guard;
    if (!sem_guard.lock(gpu_dev_id))
        return false;
    ScopedDevice dev_guard(gpu_dev_id);
    if (!dev_guard.ok)
        return false;

    Dev3DCache *cache = getDev3DCacheRegistry().get(gpu_dev_id);
    std::lock_guard<std::mutex> lk(cache->mu);

    const size_t vol_elems = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);
    const int in_x = pad_size / 2 + 1;
    const size_t ppref_elems = static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size) * static_cast<size_t>(in_x);
    const size_t vol_bytes = vol_elems * sizeof(double);
    const size_t grad_bytes = ppref_elems * sizeof(double2);
    const size_t reserve = min_free_bytes + (512ULL << 20);

    if (!cache->ensureStream() ||
        !Dev3DCache::ensureBuf(cache->d_vol, cache->cap_vol, vol_bytes, reserve) ||
        !Dev3DCache::ensureBuf(cache->d_grad, cache->cap_grad, grad_bytes, reserve))
    {
        cache->releaseScratchOnly();
        return false;
    }

    if (cudaMemcpyAsync(cache->d_vol, h_vol_in, vol_bytes, cudaMemcpyHostToDevice, cache->stream) != cudaSuccess ||
        cudaMemcpyAsync(cache->d_grad, h_grad_data, grad_bytes, cudaMemcpyHostToDevice, cache->stream) != cudaSuccess)
    {
        cache->releaseScratchOnly();
        return false;
    }

    bool ok = runGrad3DCoreOnDevice(
        *cache,
        cache->d_vol,
        static_cast<const double2*>(cache->d_grad),
        cache->d_vol, // safe in-place overwrite: stage 1 already read d_vol before stage 7 writes d_vol
        ori_size, pad_size, padoridim, padding_factor, normfft, max_r2,
        grad_stepsize, tau2_fudge, use_fsc,
        reinterpret_cast<const double*>(h_fsc_spectrum), fsc_len,
        reinterpret_cast<const double*>(h_mom1_noise_power), mom1_noise_len, reserve);

    if (!ok ||
        cudaMemcpyAsync(h_vol_out, cache->d_vol, vol_bytes, cudaMemcpyDeviceToHost, cache->stream) != cudaSuccess ||
        cudaStreamSynchronize(cache->stream) != cudaSuccess)
    {
        cache->releaseScratchOnly();
        return false;
    }
    // Keep lightweight zero-VRAM cuFFT plans cached, but release all device scratch before returning
    // so non-VDAM / MPI / E-step callers never have pinned scratch VRAM!
    cache->releaseScratchOnly();
    return true;
}

// ---------------------- Public API: Persistent 3D Projector ComputeFT ----------------------

static bool runProj3DCoreOnDevice(
    Dev3DCache &cache,
    const double *d_vol_ptr,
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
    const double *h_fourier_mask,
    int fm_x, int fm_y, int fm_z,
    double *h_power_spectrum_out,
    Complex *h_data_out,
    void *dst_tex_array_3d,
    size_t reserve_bytes)
{
    if (!cache.ensurePlanD2Z(padoridim))
        return false;

    const int in_x = pad_size / 2 + 1;
    const int out_x = padoridim / 2 + 1;
    const int real_pitch = 2 * out_x;
    const int spec_sz = ori_size / 2 + 1;

    const size_t vol_elems = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size);
    const size_t pad_c_elems = static_cast<size_t>(padoridim) * static_cast<size_t>(padoridim) * static_cast<size_t>(out_x);
    const size_t ppref_elems = static_cast<size_t>(pad_size) * static_cast<size_t>(pad_size) * static_cast<size_t>(in_x);

    const size_t buf_bytes = pad_c_elems * sizeof(cufftDoubleComplex);
    const size_t work_bytes = cache.ws_d2z;
    const size_t small_bytes = static_cast<size_t>(2 * spec_sz + 4) * sizeof(double);

    const bool direct_f2 = (dst_tex_array_3d != nullptr);
    const size_t out_f2_bytes = direct_f2 ? (ppref_elems * sizeof(float2)) : 0ULL;
    const size_t out_d2_bytes = (!direct_f2) ? (ppref_elems * sizeof(double2)) : 0ULL;

    if (!Dev3DCache::ensureBuf(cache.d_buf, cache.cap_buf, buf_bytes, reserve_bytes) ||
        !Dev3DCache::ensureBuf(cache.d_work, cache.cap_work, work_bytes, reserve_bytes) ||
        !Dev3DCache::ensureBuf(cache.d_small, cache.cap_small, small_bytes, reserve_bytes))
    {
        cache.releaseScratchOnly();
        return false;
    }
    if (direct_f2 && !Dev3DCache::ensureBuf(cache.d_f2, cache.cap_f2, out_f2_bytes, reserve_bytes))
    {
        cache.releaseScratchOnly();
        return false;
    }
    if (!direct_f2 && !Dev3DCache::ensureBuf(cache.d_ppref, cache.cap_ppref, out_d2_bytes, reserve_bytes))
    {
        cache.releaseScratchOnly();
        return false;
    }

    cudaStream_t st = cache.stream;
    double *d_fmask = nullptr;
    auto free_fmask_sync = [&]() {
        if (d_fmask) {
            cudaStreamSynchronize(st);
            cudaFree(d_fmask);
            d_fmask = nullptr;
        }
        cudaGetLastError();
    };

    const bool do_fmask = (h_fourier_mask != nullptr && fm_x > 0 && fm_y > 0 && fm_z > 0);
    if (do_fmask)
    {
        const size_t fm_bytes = static_cast<size_t>(fm_x) * fm_y * fm_z * sizeof(double);
        if (cudaMalloc(&d_fmask, fm_bytes) != cudaSuccess ||
            cudaMemcpyAsync(d_fmask, h_fourier_mask, fm_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess)
        {
            free_fmask_sync();
            return false;
        }
    }

    cufftDoubleComplex *d_buf = static_cast<cufftDoubleComplex*>(cache.d_buf);
    double *d_ps = cache.d_small;
    double *d_cnt = cache.d_small + spec_sz;

    const int threads = 256;
    const int blocks_vol = static_cast<int>(std::min<size_t>((vol_elems + threads - 1) / threads, 65535ULL));
    const bool is_nn_grid = (interpolator == 0 && r_min_nn == 0); // NEAREST_NEIGHBOUR == 0
    const double inv_norm_grid = 1.0 / (static_cast<double>(ori_size) * padding_factor);

    if (cudaMemsetAsync(d_buf, 0, buf_bytes, st) != cudaSuccess ||
        cudaMemsetAsync(d_ps, 0, static_cast<size_t>(2 * spec_sz) * sizeof(double), st) != cudaSuccess)
    {
        free_fmask_sync();
        return false;
    }

    k_padVol3DWithOptionalGrid<<<blocks_vol, threads, 0, st>>>(
        d_vol_ptr, reinterpret_cast<double*>(d_buf), ori_size, padoridim, real_pitch,
        do_gridding, is_nn_grid, inv_norm_grid);

    if (work_bytes > 0 && cufftSetWorkArea(cache.plan_d2z, cache.d_work) != CUFFT_SUCCESS)
    {
        free_fmask_sync();
        return false;
    }
    if (cufftExecD2Z(cache.plan_d2z, reinterpret_cast<cufftDoubleReal*>(d_buf), d_buf) != CUFFT_SUCCESS)
    {
        free_fmask_sync();
        return false;
    }

    const double mpad_size = static_cast<double>(padoridim) * padoridim * padoridim;
    const double combined_scale = normfft / mpad_size;
    const double inv_pad = 1.0 / padding_factor;
    const bool use_smem = (spec_sz > 0 && spec_sz <= 1024);
    const size_t smem_bytes = use_smem ? (2ULL * static_cast<size_t>(spec_sz) * sizeof(double)) : 0ULL;

    k_projExtract3DFused<<<512, threads, smem_bytes, st>>>(
        d_buf,
        direct_f2 ? nullptr : static_cast<double2*>(cache.d_ppref),
        direct_f2 ? cache.d_f2 : nullptr,
        d_ps, d_cnt,
        padoridim, pad_size, spec_sz, max_r2, min_r2,
        combined_scale, inv_pad,
        d_fmask, fm_x, fm_y, fm_z, do_fmask, use_smem);

    if (direct_f2)
    {
        cudaMemcpy3DParms cp = {0};
        cp.srcPtr = make_cudaPitchedPtr(cache.d_f2, static_cast<size_t>(in_x) * sizeof(float2),
                                        static_cast<size_t>(in_x), static_cast<size_t>(pad_size));
        cp.dstArray = static_cast<cudaArray_t>(dst_tex_array_3d);
        cp.extent = make_cudaExtent(static_cast<size_t>(in_x), static_cast<size_t>(pad_size), static_cast<size_t>(pad_size));
        cp.kind = cudaMemcpyDeviceToDevice;
        if (cudaMemcpy3DAsync(&cp, st) != cudaSuccess)
        {
            free_fmask_sync();
            return false;
        }
    }
    else if (h_data_out != nullptr)
    {
        if (cudaMemcpyAsync(h_data_out, cache.d_ppref, out_d2_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess)
        {
            free_fmask_sync();
            return false;
        }
    }

    std::vector<double> h_ps(static_cast<size_t>(spec_sz), 0.0);
    std::vector<double> h_cnt(static_cast<size_t>(spec_sz), 0.0);
    if (cudaMemcpyAsync(h_ps.data(), d_ps, static_cast<size_t>(spec_sz) * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(h_cnt.data(), d_cnt, static_cast<size_t>(spec_sz) * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
    {
        free_fmask_sync();
        return false;
    }

    if (d_fmask) cudaFree(d_fmask);

    if (h_power_spectrum_out != nullptr)
    {
        for (int s = 0; s < spec_sz; s++)
            h_power_spectrum_out[s] = (h_cnt[s] >= 1.0) ? (h_ps[s] / h_cnt[s]) : 0.0;
    }
    return true;
}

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
    Complex *h_data_out,
    void *dst_tex_array_3d,
    int gpu_dev_id,
    size_t min_free_bytes)
{
    if (sizeof(RFLOAT) != sizeof(double) || sizeof(Complex) != sizeof(double2))
        return false;
    if (!h_vol_in || ori_size <= 0 || padoridim <= 0 || (padoridim & 1) != 0 || pad_size <= 0 || (pad_size & 1) == 0)
        return false;
    if (!dst_tex_array_3d && !h_data_out)
        return false;

    CudaDeviceSemGuard sem_guard;
    if (!sem_guard.lock(gpu_dev_id, 0x50524F4Au))
        return false;
    ScopedDevice dev_guard(gpu_dev_id);
    if (!dev_guard.ok)
        return false;

    Dev3DCache *cache = getDev3DCacheRegistry().get(gpu_dev_id);
    std::lock_guard<std::mutex> lk(cache->mu);

    const size_t vol_bytes = static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size) * static_cast<size_t>(ori_size) * sizeof(double);
    const size_t reserve = min_free_bytes + (512ULL << 20);
    if (!cache->ensureStream() ||
        !Dev3DCache::ensureBuf(cache->d_vol, cache->cap_vol, vol_bytes, reserve))
    {
        cache->releaseScratchOnly();
        return false;
    }

    if (cudaMemcpyAsync(cache->d_vol, h_vol_in, vol_bytes, cudaMemcpyHostToDevice, cache->stream) != cudaSuccess)
    {
        cache->releaseScratchOnly();
        return false;
    }

    const bool ok = runProj3DCoreOnDevice(
        *cache, cache->d_vol, ori_size, padoridim, pad_size, padding_factor, normfft,
        max_r2, min_r2, do_gridding, interpolator, r_min_nn,
        reinterpret_cast<const double*>(h_fourier_mask), fm_x, fm_y, fm_z,
        reinterpret_cast<double*>(h_power_spectrum_out), h_data_out, dst_tex_array_3d, reserve);
    // Keep zero-VRAM plan_d2z cached, but always release device scratch before returning
    // so Refine3D / Class3D / MPI / E-step never see pinned scratch VRAM!
    cache->releaseScratchOnly();
    return ok;
}

void releasePersistentScratchCaches()
{
    getDev3DCacheRegistry().releaseAll();
    getPinnedStage().release();
}

// ---------------------- VdamGpuState::Impl (2D Batched + 3D Multi-GPU) ----------------------

struct VdamGpuState::Impl {
    bool active = false;
    bool dirty_host = false;
    int ref_dim = 0;
    int nr_classes = 0;
    bool pseudo_halfsets = true;
    int ori_size = 0;
    int ig_z = 0, ig_y = 0, ig_x = 0;
    int ig_zinit = 0, ig_yinit = 0;
    size_t min_free_bytes = 0;
    std::vector<int> gpu_devices; // devices[0..N-1]

    // Current ingested BPref metadata
    int bp_pad_size = 0;
    int bp_z = 0, bp_y = 0, bp_x = 0;
    int bp_zinit = 0, bp_yinit = 0;
    int max_r2_seen = 0;
    bool has_ingested_bp = false;

    // ---- 2D GPU-resident storage (all K classes on gpu_devices[0]) ----
    cudaStream_t st2d = nullptr;
    double *d2_Iref = nullptr;      // [K, ori_size, ori_size]
    double2 *d2_Igrad1 = nullptr;   // [n_bproj, ig_y, ig_x]
    double *d2_Igrad2_re = nullptr; // [K, ig_y, ig_x]
    double *d2_ext_mask = nullptr;  // optional [ori_size, ori_size]
    uint64_t d2_ext_mask_hash = 0;

    // 2D ingested FP64 BPref scratch on dev0 (grows lazily with pad_size)
    double2 *d2_bp_data = nullptr;  size_t cap2_bp_data = 0;
    double *d2_bp_weight = nullptr; size_t cap2_bp_weight = 0;
    float *d2_peer_stage = nullptr; size_t cap2_peer_stage = 0; // [3 * bp_elems] for peer FP32 copy

    // 2D batched cuFFT plans (cached by (padoridim, batch) with shared work area) & scratch
    struct Plan2DEntry {
        int padoridim = 0;
        int batch = 0;
        cufftHandle d2z = 0;
        cufftHandle z2d = 0;
        size_t ws_d2z = 0;
        size_t ws_z2d = 0;
    };
    std::vector<Plan2DEntry> plans2d;
    cufftHandle plan2d_d2z = 0;
    cufftHandle plan2d_z2d = 0;
    void *d2_fft_work = nullptr;                size_t cap2_fft_work = 0;
    cufftDoubleComplex *d2_fft_buf = nullptr;   size_t cap2_fft_buf = 0;
    cufftDoubleComplex *d2_ppref_buf = nullptr; size_t cap2_ppref_buf = 0;
    float2 *d2_proj_f2 = nullptr;               size_t cap2_proj_f2 = 0;
    double *d2_trans_tmp = nullptr;             size_t cap2_trans_tmp = 0;
    double *d2_misc = nullptr;                  size_t cap2_misc = 0;
    std::unordered_map<int, cudaStream_t> peer_streams2d;
    struct PeerBuf2D {
        float *d_bproj_pack = nullptr;  size_t cap_bproj_pack = 0;
        const float **d_ptr_table = nullptr; size_t cap_ptr_table = 0;
        float2 *d_proj_f2 = nullptr;    size_t cap_proj_f2 = 0;
    };
    std::unordered_map<int, PeerBuf2D> peer_bufs2d;
    std::unordered_map<uint64_t, bool> peer_p2p_ok;

    bool canPeer2D(int dev_a, int dev_b) {
        if (dev_a < 0 || dev_b < 0 || dev_a == dev_b) return false;
        const int lo = std::min(dev_a, dev_b);
        const int hi = std::max(dev_a, dev_b);
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(lo)) << 32) |
                             static_cast<uint64_t>(static_cast<uint32_t>(hi));
        auto it = peer_p2p_ok.find(key);
        if (it != peer_p2p_ok.end())
            return it->second;
        // Delegate to tryEnablePeerAccess() so RELION_CUDA_P2P=0 and the 256-byte PCIe ACS loopback
        // integrity probe are ALWAYS enforced before any peer DMA!
        const bool ok = tryEnablePeerAccess(lo, hi) && tryEnablePeerAccess(hi, lo);
        peer_p2p_ok[key] = ok;
        return ok;
    }

    void disablePeer2D(int dev_a, int dev_b) {
        const int lo = std::min(dev_a, dev_b);
        const int hi = std::max(dev_a, dev_b);
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(lo)) << 32) |
                             static_cast<uint64_t>(static_cast<uint32_t>(hi));
        peer_p2p_ok[key] = false;
    }

    bool shouldKeepScratch2D(int dev0_id, size_t reserve_b, bool require_mgpu_opt = false) const {
        if (require_mgpu_opt ? (getVdamMgpuOptMode() == 0) : (getVdamPipeOptMode() == 0 && getVdamMgpuOptMode() == 0))
            return false;
        if (shouldTrimSlabsForVdam(dev0_id, false))
            return false;
        ScopedDevice g(dev0_id);
        size_t mfree = 0, mtot = 0;
        bool keep = false;
        if (g.ok && cudaMemGetInfo(&mfree, &mtot) == cudaSuccess)
            keep = (mfree > reserve_b + (512ULL << 20));
        cudaGetLastError();
        return keep;
    }

    void trimTightPeerBufs2D(size_t reserve_b) {
        for (auto &kv : peer_bufs2d)
        {
            const int pdev = kv.first;
            bool keep_peer = !shouldTrimSlabsForVdam(pdev, false);
            if (keep_peer)
            {
                ScopedDevice gp(pdev);
                size_t mfree = 0, mtot = 0;
                keep_peer = (gp.ok && cudaMemGetInfo(&mfree, &mtot) == cudaSuccess &&
                             mfree > reserve_b + (512ULL << 20));
                cudaGetLastError();
            }
            if (!keep_peer)
            {
                ScopedDevice gp(pdev);
                if (!gp.ok) continue;
                auto sit = peer_streams2d.find(pdev);
                if (sit != peer_streams2d.end() && sit->second)
                    cudaStreamSynchronize(sit->second);
                if (kv.second.d_proj_f2)    { cudaFree(kv.second.d_proj_f2);    kv.second.d_proj_f2 = nullptr;    kv.second.cap_proj_f2 = 0; }
                if (kv.second.d_ptr_table)  { cudaFree(kv.second.d_ptr_table);  kv.second.d_ptr_table = nullptr;  kv.second.cap_ptr_table = 0; }
                if (kv.second.d_bproj_pack) { cudaFree(kv.second.d_bproj_pack); kv.second.d_bproj_pack = nullptr; kv.second.cap_bproj_pack = 0; }
                cudaGetLastError();
            }
        }
    }

    void releasePeerBufs2D() {
        for (auto &kv : peer_bufs2d)
        {
            ScopedDevice gp(kv.first);
            if (!gp.ok) continue;
            auto sit = peer_streams2d.find(kv.first);
            if (sit != peer_streams2d.end() && sit->second)
                cudaStreamSynchronize(sit->second);
            if (kv.second.d_proj_f2)    { cudaFree(kv.second.d_proj_f2);    kv.second.d_proj_f2 = nullptr;    kv.second.cap_proj_f2 = 0; }
            if (kv.second.d_ptr_table)  { cudaFree(kv.second.d_ptr_table);  kv.second.d_ptr_table = nullptr;  kv.second.cap_ptr_table = 0; }
            if (kv.second.d_bproj_pack) { cudaFree(kv.second.d_bproj_pack); kv.second.d_bproj_pack = nullptr; kv.second.cap_bproj_pack = 0; }
            cudaGetLastError();
        }
    }

    cudaStream_t getPeerStream2D(int dev_id) {
        auto it = peer_streams2d.find(dev_id);
        if (it != peer_streams2d.end())
            return it->second;
        ScopedDevice g(dev_id);
        if (!g.ok) return nullptr;
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        peer_streams2d[dev_id] = s;
        return s;
    }

    // ---- 3D GPU-resident storage (class c owned by owner = c % N on gpu_devices[owner]) ----
    struct Class3DRes {
        int owner_idx = 0;
        int dev_id = -1;
        double *d_Iref = nullptr;        // [ori_size^3]
        double2 *d_Igrad1_h1 = nullptr;  // [ig_z, ig_y, ig_x]
        double2 *d_Igrad1_h2 = nullptr;  // [ig_z, ig_y, ig_x]
        double *d_Igrad2_re = nullptr;   // [ig_z, ig_y, ig_x]
        // Per-class FP64 ingested BPref (allocated per iter size, reused)
        double2 *d_bp_d1 = nullptr;      size_t cap_bp_d1 = 0;
        double *d_bp_w1 = nullptr;       size_t cap_bp_w1 = 0;
        double2 *d_bp_d2 = nullptr;      size_t cap_bp_d2 = 0;
        double *d_bp_w2 = nullptr;       size_t cap_bp_w2 = 0;
    };
    std::vector<Class3DRes> cls3d;
    // Per-device 3D helpers (indexed by owner_idx in [0..N-1])
    struct Dev3DHelper {
        int dev_id = -1;
        cudaStream_t st = nullptr;
        float *d_peer_stage = nullptr; size_t cap_peer_stage = 0;
#ifndef ACC_DOUBLE_PRECISION
        bpcompact::BpCompactHostPlane *d_compact_planes = nullptr; size_t cap_compact_planes = 0;
#endif
        double *d_trans_tmp = nullptr; size_t cap_trans_tmp = 0;
        double *d_ext_mask = nullptr;  uint64_t ext_mask_hash = 0;
        double *d_misc = nullptr;      size_t cap_misc = 0;
    };
    std::vector<Dev3DHelper> dev3d;

    size_t scratchReserve(size_t extra_min_free = 0) const {
        return std::max(min_free_bytes, extra_min_free) + (512ULL << 20);
    }

    template <typename T>
    static bool growBuf(T *&ptr, size_t &cap, size_t need, size_t reserve_bytes = 0) {
        if (need <= cap && ptr != nullptr) return true;
        if (ptr != nullptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
        if (need == 0) return true;
        if (reserve_bytes > 0) {
            size_t mfree = 0, mtot = 0;
            if (cudaMemGetInfo(&mfree, &mtot) != cudaSuccess || mfree < need + reserve_bytes) {
                cudaGetLastError();
                return false;
            }
        }
        if (cudaMalloc(reinterpret_cast<void**>(&ptr), need) != cudaSuccess) {
            cudaGetLastError();
            ptr = nullptr; cap = 0;
            return false;
        }
        cap = need;
        return true;
    }

    bool ensurePlan2D(int padoridim, int batch, size_t reserve_bytes = 0) {
        for (const auto &e : plans2d)
        {
            if (e.padoridim == padoridim && e.batch == batch)
            {
                const size_t need_ws = std::max(e.ws_d2z, e.ws_z2d);
                if (need_ws > 0)
                {
                    if (!growBuf(d2_fft_work, cap2_fft_work, need_ws, reserve_bytes))
                        return false;
                    if (cufftSetWorkArea(e.d2z, d2_fft_work) != CUFFT_SUCCESS ||
                        cufftSetWorkArea(e.z2d, d2_fft_work) != CUFFT_SUCCESS)
                        return false;
                }
                plan2d_d2z = e.d2z;
                plan2d_z2d = e.z2d;
                return true;
            }
        }

        // Keep cache bounded to 8 entries
        if (plans2d.size() >= 8)
        {
            if (st2d) cudaStreamSynchronize(st2d);
            cufftDestroy(plans2d[0].d2z);
            cufftDestroy(plans2d[0].z2d);
            plans2d.erase(plans2d.begin());
        }

        const int out_x = padoridim / 2 + 1;
        const int real_pitch = 2 * out_x;
        int n[2] = {padoridim, padoridim};
        int r_embed[2] = {padoridim, real_pitch};
        int c_embed[2] = {padoridim, out_x};
        const int rdist = padoridim * real_pitch;
        const int cdist = padoridim * out_x;

        Plan2DEntry e;
        e.padoridim = padoridim;
        e.batch = batch;
        if (cufftCreate(&e.d2z) != CUFFT_SUCCESS) return false;
        if (cufftSetAutoAllocation(e.d2z, 0) != CUFFT_SUCCESS ||
            cufftSetStream(e.d2z, st2d) != CUFFT_SUCCESS ||
            cufftMakePlanMany(e.d2z, 2, n, r_embed, 1, rdist, c_embed, 1, cdist, CUFFT_D2Z, batch, &e.ws_d2z) != CUFFT_SUCCESS)
        {
            cufftDestroy(e.d2z);
            return false;
        }
        if (cufftCreate(&e.z2d) != CUFFT_SUCCESS) {
            cufftDestroy(e.d2z);
            return false;
        }
        if (cufftSetAutoAllocation(e.z2d, 0) != CUFFT_SUCCESS ||
            cufftSetStream(e.z2d, st2d) != CUFFT_SUCCESS ||
            cufftMakePlanMany(e.z2d, 2, n, c_embed, 1, cdist, r_embed, 1, rdist, CUFFT_Z2D, batch, &e.ws_z2d) != CUFFT_SUCCESS)
        {
            cufftDestroy(e.z2d);
            cufftDestroy(e.d2z);
            return false;
        }
        const size_t need_ws = std::max(e.ws_d2z, e.ws_z2d);
        if (need_ws > 0)
        {
            if (!growBuf(d2_fft_work, cap2_fft_work, need_ws, reserve_bytes) ||
                cufftSetWorkArea(e.d2z, d2_fft_work) != CUFFT_SUCCESS ||
                cufftSetWorkArea(e.z2d, d2_fft_work) != CUFFT_SUCCESS)
            {
                cufftDestroy(e.z2d);
                cufftDestroy(e.d2z);
                return false;
            }
        }
        plans2d.push_back(e);
        plan2d_d2z = e.d2z;
        plan2d_z2d = e.z2d;
        return true;
    }

    // Release transient M-step / projector scratch buffers while keeping persistent Iref/Igrad1/Igrad2 and
    // zero-VRAM cuFFT plan handles intact so E-step gets maximum free VRAM!
    void releaseTransientScratch(bool release_bp = true) {
        if (ref_dim == 2 && !gpu_devices.empty())
        {
            ScopedDevice g(gpu_devices[0]);
            if (g.ok)
            {
                if (st2d) cudaStreamSynchronize(st2d);
                if (d2_fft_work)  { cudaFree(d2_fft_work);  d2_fft_work = nullptr;  cap2_fft_work = 0; }
                if (d2_misc)      { cudaFree(d2_misc);      d2_misc = nullptr;      cap2_misc = 0; }
                if (d2_trans_tmp) { cudaFree(d2_trans_tmp); d2_trans_tmp = nullptr; cap2_trans_tmp = 0; }
                if (d2_proj_f2)   { cudaFree(d2_proj_f2);   d2_proj_f2 = nullptr;   cap2_proj_f2 = 0; }
                if (d2_ppref_buf) { cudaFree(d2_ppref_buf); d2_ppref_buf = nullptr; cap2_ppref_buf = 0; }
                if (d2_fft_buf)   { cudaFree(d2_fft_buf);   d2_fft_buf = nullptr;   cap2_fft_buf = 0; }
                if (d2_peer_stage){ cudaFree(d2_peer_stage);d2_peer_stage = nullptr;cap2_peer_stage = 0; }
                if (release_bp) {
                    if (d2_bp_weight) { cudaFree(d2_bp_weight); d2_bp_weight = nullptr; cap2_bp_weight = 0; }
                    if (d2_bp_data)   { cudaFree(d2_bp_data);   d2_bp_data = nullptr;   cap2_bp_data = 0; }
                }
                cudaGetLastError();
            }
            releasePeerBufs2D();
        }
        else if (ref_dim == 3)
        {
            for (auto &dh : dev3d)
            {
                if (dh.dev_id < 0) continue;
                ScopedDevice g(dh.dev_id);
                if (!g.ok) continue;
                if (dh.st) cudaStreamSynchronize(dh.st);
                if (dh.d_misc)       { cudaFree(dh.d_misc);       dh.d_misc = nullptr;       dh.cap_misc = 0; }
                if (dh.d_trans_tmp)  { cudaFree(dh.d_trans_tmp);  dh.d_trans_tmp = nullptr;  dh.cap_trans_tmp = 0; }
                if (dh.d_peer_stage) { cudaFree(dh.d_peer_stage); dh.d_peer_stage = nullptr; dh.cap_peer_stage = 0; }
#ifndef ACC_DOUBLE_PRECISION
                if (dh.d_compact_planes) { cudaFree(dh.d_compact_planes); dh.d_compact_planes = nullptr; dh.cap_compact_planes = 0; }
#endif
                Dev3DCache *cache = getDev3DCacheRegistry().get(dh.dev_id);
                std::lock_guard<std::mutex> clk(cache->mu);
                cache->releaseScratchOnly();
                cudaGetLastError();
            }
            if (release_bp)
            {
                for (auto &c : cls3d)
                {
                    if (c.dev_id < 0) continue;
                    ScopedDevice g(c.dev_id);
                    if (!g.ok) continue;
                    if (c.d_bp_w2) { cudaFree(c.d_bp_w2); c.d_bp_w2 = nullptr; c.cap_bp_w2 = 0; }
                    if (c.d_bp_d2) { cudaFree(c.d_bp_d2); c.d_bp_d2 = nullptr; c.cap_bp_d2 = 0; }
                    if (c.d_bp_w1) { cudaFree(c.d_bp_w1); c.d_bp_w1 = nullptr; c.cap_bp_w1 = 0; }
                    if (c.d_bp_d1) { cudaFree(c.d_bp_d1); c.d_bp_d1 = nullptr; c.cap_bp_d1 = 0; }
                    cudaGetLastError();
                }
            }
        }
    }

    void release() {
        if (ref_dim == 2 && !gpu_devices.empty())
        {
            ScopedDevice g(gpu_devices[0]);
            if (g.ok)
            {
                if (st2d) cudaStreamSynchronize(st2d);
                for (auto &e : plans2d) {
                    if (e.d2z) cufftDestroy(e.d2z);
                    if (e.z2d) cufftDestroy(e.z2d);
                }
                plans2d.clear();
                plan2d_d2z = 0; plan2d_z2d = 0;
                if (d2_fft_work)  { cudaFree(d2_fft_work);  d2_fft_work = nullptr;  cap2_fft_work = 0; }
                if (d2_misc)      { cudaFree(d2_misc);      d2_misc = nullptr;      cap2_misc = 0; }
                if (d2_trans_tmp) { cudaFree(d2_trans_tmp); d2_trans_tmp = nullptr; cap2_trans_tmp = 0; }
                if (d2_proj_f2)   { cudaFree(d2_proj_f2);   d2_proj_f2 = nullptr;   cap2_proj_f2 = 0; }
                if (d2_ppref_buf) { cudaFree(d2_ppref_buf); d2_ppref_buf = nullptr; cap2_ppref_buf = 0; }
                if (d2_fft_buf)   { cudaFree(d2_fft_buf);   d2_fft_buf = nullptr;   cap2_fft_buf = 0; }
                if (d2_peer_stage){ cudaFree(d2_peer_stage);d2_peer_stage = nullptr;cap2_peer_stage = 0; }
                if (d2_bp_weight) { cudaFree(d2_bp_weight); d2_bp_weight = nullptr; cap2_bp_weight = 0; }
                if (d2_bp_data)   { cudaFree(d2_bp_data);   d2_bp_data = nullptr;   cap2_bp_data = 0; }
                if (d2_ext_mask)  { cudaFree(d2_ext_mask);  d2_ext_mask = nullptr;  d2_ext_mask_hash = 0; }
                if (d2_Igrad2_re) { cudaFree(d2_Igrad2_re); d2_Igrad2_re = nullptr; }
                if (d2_Igrad1)    { cudaFree(d2_Igrad1);    d2_Igrad1 = nullptr; }
                if (d2_Iref)      { cudaFree(d2_Iref);      d2_Iref = nullptr; }
                if (st2d)         { cudaStreamDestroy(st2d); st2d = nullptr; }
                cudaGetLastError();
            }
            releasePeerBufs2D();
            peer_bufs2d.clear();
            peer_p2p_ok.clear();
            for (auto &kv : peer_streams2d) {
                if (kv.second) {
                    ScopedDevice gp(kv.first);
                    if (gp.ok) {
                        cudaStreamSynchronize(kv.second);
                        cudaStreamDestroy(kv.second);
                        cudaGetLastError();
                    }
                }
            }
            peer_streams2d.clear();
        }
        else if (ref_dim == 3)
        {
            // Synchronize all device streams BEFORE freeing any cls3d buffers!
            for (auto &dh : dev3d)
            {
                if (dh.dev_id < 0) continue;
                ScopedDevice g(dh.dev_id);
                if (!g.ok) continue;
                if (dh.st) cudaStreamSynchronize(dh.st);
                cudaGetLastError();
            }
            for (auto &c : cls3d)
            {
                if (c.dev_id < 0) continue;
                ScopedDevice g(c.dev_id);
                if (!g.ok) continue;
                if (c.d_bp_w2)     cudaFree(c.d_bp_w2);
                if (c.d_bp_d2)     cudaFree(c.d_bp_d2);
                if (c.d_bp_w1)     cudaFree(c.d_bp_w1);
                if (c.d_bp_d1)     cudaFree(c.d_bp_d1);
                if (c.d_Igrad2_re) cudaFree(c.d_Igrad2_re);
                if (c.d_Igrad1_h2) cudaFree(c.d_Igrad1_h2);
                if (c.d_Igrad1_h1) cudaFree(c.d_Igrad1_h1);
                if (c.d_Iref)      cudaFree(c.d_Iref);
                cudaGetLastError();
            }
            cls3d.clear();
            for (auto &dh : dev3d)
            {
                if (dh.dev_id < 0) continue;
                ScopedDevice g(dh.dev_id);
                if (!g.ok) continue;
                if (dh.d_misc)       cudaFree(dh.d_misc);
                if (dh.d_ext_mask)   cudaFree(dh.d_ext_mask);
                if (dh.d_trans_tmp)  cudaFree(dh.d_trans_tmp);
                if (dh.d_peer_stage) cudaFree(dh.d_peer_stage);
#ifndef ACC_DOUBLE_PRECISION
                if (dh.d_compact_planes) cudaFree(dh.d_compact_planes);
#endif
                if (dh.st)           cudaStreamDestroy(dh.st);
                cudaGetLastError();
            }
            dev3d.clear();
        }
        active = false;
        dirty_host = false;
        has_ingested_bp = false;
        ref_dim = 0;
        nr_classes = 0;
        ori_size = 0;
        min_free_bytes = 0;
        gpu_devices.clear();
    }
};

VdamGpuState::VdamGpuState() : impl_(new Impl()) {}
VdamGpuState::~VdamGpuState() {
    if (impl_) {
        impl_->release();
        delete impl_;
        impl_ = nullptr;
    }
}

bool VdamGpuState::isActive() const { return impl_ && impl_->active; }
bool VdamGpuState::isDirtyHost() const { return impl_ && impl_->dirty_host; }
int VdamGpuState::refDim() const { return impl_ ? impl_->ref_dim : 0; }
int VdamGpuState::nrClasses() const { return impl_ ? impl_->nr_classes : 0; }
int VdamGpuState::oriSize() const { return impl_ ? impl_->ori_size : 0; }

void VdamGpuState::release() { if (impl_) impl_->release(); }

bool VdamGpuState::ensureInitializedFromHost(
    int ref_dim,
    int nr_classes,
    bool pseudo_halfsets,
    int ori_size,
    int ig_z, int ig_y, int ig_x,
    const std::vector<int> &gpu_devices,
    const std::vector<const RFLOAT*> &h_Iref,
    const std::vector<const Complex*> &h_Igrad1,
    const std::vector<const Complex*> &h_Igrad2,
    size_t min_free_bytes)
{
    if (sizeof(RFLOAT) != sizeof(double) || sizeof(Complex) != sizeof(double2))
        return false;
    if ((ref_dim != 2 && ref_dim != 3) || nr_classes <= 0 || !pseudo_halfsets ||
        ori_size <= 0 || ig_z <= 0 || ig_y <= 0 || ig_x <= 0 || gpu_devices.empty())
        return false;
    const int n_bproj = 2 * nr_classes;
    if ((int)h_Iref.size() < nr_classes || (int)h_Igrad1.size() < n_bproj || (int)h_Igrad2.size() < nr_classes)
        return false;

    // Fast path: already initialized with matching shape & devices
    if (impl_->active &&
        impl_->ref_dim == ref_dim &&
        impl_->nr_classes == nr_classes &&
        impl_->pseudo_halfsets == pseudo_halfsets &&
        impl_->ori_size == ori_size &&
        impl_->ig_z == ig_z && impl_->ig_y == ig_y && impl_->ig_x == ig_x &&
        impl_->gpu_devices == gpu_devices)
    {
        impl_->min_free_bytes = min_free_bytes;
        return true;
    }

    impl_->release();

    const size_t ig_elems = static_cast<size_t>(ig_z) * static_cast<size_t>(ig_y) * static_cast<size_t>(ig_x);
    const size_t ref_elems = (ref_dim == 3)
        ? (static_cast<size_t>(ori_size) * ori_size * ori_size)
        : (static_cast<size_t>(ori_size) * ori_size);

    if (ref_dim == 2)
    {
        const int dev0 = gpu_devices[0];
        ScopedDevice g(dev0);
        if (!g.ok) return false;

        const size_t iref_bytes = static_cast<size_t>(nr_classes) * ref_elems * sizeof(double);
        const size_t ig1_bytes  = static_cast<size_t>(n_bproj) * ig_elems * sizeof(double2);
        const size_t ig2_bytes  = static_cast<size_t>(nr_classes) * ig_elems * sizeof(double);
        const size_t persist_bytes = iref_bytes + ig1_bytes + ig2_bytes;

        size_t mfree = 0, mtot = 0;
        if (cudaMemGetInfo(&mfree, &mtot) != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
        // Dynamic VRAM cap: up to 45% of free VRAM on 24 GiB+ GPUs, 25% on <=16 GiB GPUs
        const uint64_t pct_cap = (mtot >= (20ULL << 30)) ? 45ULL : 25ULL;
        if (mfree <= min_free_bytes + (512ULL << 20) || persist_bytes * 100ULL > mfree * pct_cap)
            return false;

        impl_->ref_dim = 2;
        impl_->nr_classes = nr_classes;
        impl_->pseudo_halfsets = pseudo_halfsets;
        impl_->ori_size = ori_size;
        impl_->ig_z = ig_z; impl_->ig_y = ig_y; impl_->ig_x = ig_x;
        impl_->ig_zinit = 0;
        impl_->ig_yinit = -(ig_y / 2);
        impl_->min_free_bytes = min_free_bytes;
        impl_->gpu_devices = gpu_devices;

        if (cudaStreamCreateWithFlags(&impl_->st2d, cudaStreamNonBlocking) != cudaSuccess ||
            cudaMalloc(&impl_->d2_Iref, iref_bytes) != cudaSuccess ||
            cudaMalloc(&impl_->d2_Igrad1, ig1_bytes) != cudaSuccess ||
            cudaMalloc(&impl_->d2_Igrad2_re, ig2_bytes) != cudaSuccess)
        {
            cudaGetLastError();
            impl_->release();
            return false;
        }

        // Upload initial host Iref, Igrad1, Igrad2.real
        std::vector<double> tmp_ig2(ig_elems);
        for (int c = 0; c < nr_classes; c++)
        {
            if (cudaMemcpyAsync(impl_->d2_Iref + static_cast<size_t>(c) * ref_elems,
                                h_Iref[c], ref_elems * sizeof(double), cudaMemcpyHostToDevice, impl_->st2d) != cudaSuccess)
            {
                cudaGetLastError(); impl_->release(); return false;
            }
            for (size_t n = 0; n < ig_elems; n++)
                tmp_ig2[n] = static_cast<double>(h_Igrad2[c][n].real);
            if (cudaMemcpy(impl_->d2_Igrad2_re + static_cast<size_t>(c) * ig_elems,
                           tmp_ig2.data(), ig_elems * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
            {
                cudaGetLastError(); impl_->release(); return false;
            }
        }
        for (int j = 0; j < n_bproj; j++)
        {
            if (cudaMemcpyAsync(impl_->d2_Igrad1 + static_cast<size_t>(j) * ig_elems,
                                h_Igrad1[j], ig_elems * sizeof(double2), cudaMemcpyHostToDevice, impl_->st2d) != cudaSuccess)
            {
                cudaGetLastError(); impl_->release(); return false;
            }
        }
        if (cudaStreamSynchronize(impl_->st2d) != cudaSuccess)
        {
            cudaGetLastError(); impl_->release(); return false;
        }

        impl_->active = true;
        impl_->dirty_host = false;
        return true;
    }
    else
    {
        // 3D: distribute classes round-robin across gpu_devices[0..N-1]
        const int n_devs = static_cast<int>(gpu_devices.size());
        const size_t per_cls_bytes = ref_elems * sizeof(double) + 2ULL * ig_elems * sizeof(double2) + ig_elems * sizeof(double);

        // Verify <= 25% of free VRAM on EVERY device BEFORE allocating anything
        for (int d = 0; d < n_devs; d++)
        {
            int cls_on_d = 0;
            for (int c = 0; c < nr_classes; c++)
                if (c % n_devs == d) cls_on_d++;
            if (cls_on_d == 0) continue;

            ScopedDevice g(gpu_devices[d]);
            if (!g.ok) return false;
            size_t mfree = 0, mtot = 0;
            if (cudaMemGetInfo(&mfree, &mtot) != cudaSuccess)
            {
                cudaGetLastError();
                return false;
            }
            const size_t need_d = static_cast<size_t>(cls_on_d) * per_cls_bytes;
            const uint64_t pct_cap = (mtot >= (20ULL << 30)) ? 45ULL : 25ULL;
            if (mfree <= min_free_bytes + (512ULL << 20) || need_d * 100ULL > mfree * pct_cap)
                return false;
        }

        impl_->ref_dim = 3;
        impl_->nr_classes = nr_classes;
        impl_->pseudo_halfsets = pseudo_halfsets;
        impl_->ori_size = ori_size;
        impl_->ig_z = ig_z; impl_->ig_y = ig_y; impl_->ig_x = ig_x;
        impl_->ig_zinit = -(ig_z / 2);
        impl_->ig_yinit = -(ig_y / 2);
        impl_->min_free_bytes = min_free_bytes;
        impl_->gpu_devices = gpu_devices;

        impl_->dev3d.resize(n_devs);
        for (int d = 0; d < n_devs; d++)
        {
            impl_->dev3d[d].dev_id = gpu_devices[d];
            ScopedDevice g(gpu_devices[d]);
            if (!g.ok || cudaStreamCreateWithFlags(&impl_->dev3d[d].st, cudaStreamNonBlocking) != cudaSuccess)
            {
                cudaGetLastError(); impl_->release(); return false;
            }
        }

        impl_->cls3d.resize(nr_classes);
        std::vector<double> tmp_ig2(ig_elems);
        for (int c = 0; c < nr_classes; c++)
        {
            const int d = c % n_devs;
            const int dev_id = gpu_devices[d];
            auto &cr = impl_->cls3d[c];
            cr.owner_idx = d;
            cr.dev_id = dev_id;

            ScopedDevice g(dev_id);
            if (!g.ok) { impl_->release(); return false; }

            if (cudaMalloc(&cr.d_Iref, ref_elems * sizeof(double)) != cudaSuccess ||
                cudaMalloc(&cr.d_Igrad1_h1, ig_elems * sizeof(double2)) != cudaSuccess ||
                cudaMalloc(&cr.d_Igrad1_h2, ig_elems * sizeof(double2)) != cudaSuccess ||
                cudaMalloc(&cr.d_Igrad2_re, ig_elems * sizeof(double)) != cudaSuccess)
            {
                cudaGetLastError(); impl_->release(); return false;
            }

            for (size_t n = 0; n < ig_elems; n++)
                tmp_ig2[n] = static_cast<double>(h_Igrad2[c][n].real);

            cudaStream_t st = impl_->dev3d[d].st;
            if (cudaMemcpyAsync(cr.d_Iref, h_Iref[c], ref_elems * sizeof(double), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(cr.d_Igrad1_h1, h_Igrad1[c], ig_elems * sizeof(double2), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(cr.d_Igrad1_h2, h_Igrad1[c + nr_classes], ig_elems * sizeof(double2), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpy(cr.d_Igrad2_re, tmp_ig2.data(), ig_elems * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
            {
                cudaGetLastError(); impl_->release(); return false;
            }
        }
        for (int d = 0; d < n_devs; d++)
        {
            ScopedDevice g(gpu_devices[d]);
            if (!g.ok || cudaStreamSynchronize(impl_->dev3d[d].st) != cudaSuccess)
            {
                cudaGetLastError(); impl_->release(); return false;
            }
        }

        impl_->active = true;
        impl_->dirty_host = false;
        return true;
    }
}

bool VdamGpuState::ingestBackprojectorsFromGpu(
    const std::vector<BackprojDeviceView> &bundles,
    int pad_size,
    int bp_z, int bp_y, int bp_x,
    int bp_zinit, int bp_yinit)
{
    if (!impl_->active || bundles.empty() || pad_size <= 0 || bp_z <= 0 || bp_y <= 0 || bp_x <= 0)
        return false;

    const int K = impl_->nr_classes;
    const int n_bproj = 2 * K;
    const size_t bp_elems = static_cast<size_t>(bp_z) * static_cast<size_t>(bp_y) * static_cast<size_t>(bp_x);
    const int threads = 256;
    const int blocks = static_cast<int>(std::min<size_t>((bp_elems + threads - 1) / threads, 4096ULL));

    for (const auto &b : bundles)
    {
        if ((int)b.d_real.size() != n_bproj || (int)b.d_imag.size() != n_bproj || (int)b.d_weight.size() != n_bproj)
            return false;
    }

    if (impl_->ref_dim == 2)
    {
        const int dev0 = impl_->gpu_devices[0];
        ScopedDevice g(dev0);
        if (!g.ok) return false;

        const size_t total_d_bytes = static_cast<size_t>(n_bproj) * bp_elems * sizeof(double2);
        const size_t total_w_bytes = static_cast<size_t>(n_bproj) * bp_elems * sizeof(double);
        const size_t packed_all_bytes = static_cast<size_t>(n_bproj) * 3ULL * bp_elems * sizeof(float);
        const size_t reserve = impl_->scratchReserve();

        if (!Impl::growBuf(impl_->d2_bp_data, impl_->cap2_bp_data, total_d_bytes, reserve) ||
            !Impl::growBuf(impl_->d2_bp_weight, impl_->cap2_bp_weight, total_w_bytes, reserve))
        {
            impl_->releaseTransientScratch(/*release_bp=*/true);
            return false;
        }

        // Pass 1: Local dev0 bundle directly FP32->FP64 on GPU 0 (zero peer copy!)
        bool initialized_bp = false;
        for (size_t bi = 0; bi < bundles.size(); bi++)
        {
            const auto &bv = bundles[bi];
            if (bv.device_id != dev0) continue;
            for (int j = 0; j < n_bproj; j++)
            {
                double2 *dst_d = impl_->d2_bp_data + static_cast<size_t>(j) * bp_elems;
                double *dst_w = impl_->d2_bp_weight + static_cast<size_t>(j) * bp_elems;
                if (!initialized_bp)
                    k_fp32ToFp64Copy<<<blocks, threads, 0, impl_->st2d>>>(bv.d_real[j], bv.d_imag[j], bv.d_weight[j], dst_d, dst_w, bp_elems);
                else
                    k_fp32ToFp64Add<<<blocks, threads, 0, impl_->st2d>>>(bv.d_real[j], bv.d_imag[j], bv.d_weight[j], dst_d, dst_w, bp_elems);
            }
            initialized_bp = true;
        }
        if (!initialized_bp)
        {
            if (cudaMemsetAsync(impl_->d2_bp_data, 0, total_d_bytes, impl_->st2d) != cudaSuccess ||
                cudaMemsetAsync(impl_->d2_bp_weight, 0, total_w_bytes, impl_->st2d) != cudaSuccess)
                return false;
        }

        // Pass 2: Bulk async transfer of peer bundles
        // v5.0.4 (RELION_VDAM_MGPU_OPT >= 1): pack all 3*n_bproj arrays on peer GPU via 1 kernel launch,
        // then transfer via 1 single cudaMemcpyPeerAsync (when P2P enabled) or 1 single contiguous D2H->H2D!
        const int mgpu_opt = getVdamMgpuOptMode();
        for (size_t bi = 0; bi < bundles.size(); bi++)
        {
            const auto &bv = bundles[bi];
            if (bv.device_id == dev0) continue;

            if (!Impl::growBuf(impl_->d2_peer_stage, impl_->cap2_peer_stage, packed_all_bytes, reserve))
            {
                impl_->releaseTransientScratch(/*release_bp=*/true);
                return false;
            }

            bool packed_transferred = false;
            if (mgpu_opt > 0)
            {
                std::vector<const float*> h_ptrs(static_cast<size_t>(n_bproj) * 3ULL);
                for (int j = 0; j < n_bproj; j++)
                {
                    h_ptrs[static_cast<size_t>(j) * 3ULL + 0ULL] = bv.d_real[j];
                    h_ptrs[static_cast<size_t>(j) * 3ULL + 1ULL] = bv.d_imag[j];
                    h_ptrs[static_cast<size_t>(j) * 3ULL + 2ULL] = bv.d_weight[j];
                }
                const size_t ptr_bytes = h_ptrs.size() * sizeof(const float*);
                auto &pb = impl_->peer_bufs2d[bv.device_id];
                bool peer_packed_ok = false;
                cudaStream_t pst = impl_->getPeerStream2D(bv.device_id);
                {
                    ScopedDevice gs(bv.device_id);
                    if (gs.ok &&
                        Impl::growBuf(pb.d_bproj_pack, pb.cap_bproj_pack, packed_all_bytes, reserve) &&
                        Impl::growBuf(pb.d_ptr_table, pb.cap_ptr_table, ptr_bytes, reserve))
                    {
                        const int blk_pack = static_cast<int>(std::min<size_t>((static_cast<size_t>(n_bproj) * bp_elems + threads - 1) / threads, 4096ULL));
                        if (cudaMemcpyAsync(pb.d_ptr_table, h_ptrs.data(), ptr_bytes, cudaMemcpyHostToDevice, pst) == cudaSuccess)
                        {
                            k_packFp32BprojAll<<<blk_pack, threads, 0, pst>>>(pb.d_ptr_table, pb.d_bproj_pack, n_bproj, bp_elems);
                            if (cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(pst) == cudaSuccess)
                                peer_packed_ok = true;
                        }
                        if (!peer_packed_ok) cudaGetLastError();
                    }
                }
                if (peer_packed_ok)
                {
                    // Option 2a: Direct GPU-to-GPU P2P transfer (1 DMA, 0 host copies)
                    if (impl_->canPeer2D(dev0, bv.device_id))
                    {
                        if (cudaMemcpyPeerAsync(impl_->d2_peer_stage, dev0, pb.d_bproj_pack, bv.device_id,
                                                packed_all_bytes, impl_->st2d) == cudaSuccess)
                        {
                            packed_transferred = true;
                        }
                        else
                        {
                            cudaGetLastError();
                            impl_->disablePeer2D(dev0, bv.device_id);
                        }
                    }
                    // Option 2b: Single contiguous D2H into pinned stage + single contiguous H2D (safe on PCIe ACS)
                    if (!packed_transferred)
                    {
                        PinnedHostStage &stage = getPinnedStage();
                        std::lock_guard<std::mutex> slk(stage.mu);
                        float *h_pack = static_cast<float*>(stage.ensure(packed_all_bytes));
                        if (h_pack)
                        {
                            bool d2h_ok = false;
                            {
                                ScopedDevice gs(bv.device_id);
                                if (gs.ok &&
                                    cudaMemcpyAsync(h_pack, pb.d_bproj_pack, packed_all_bytes, cudaMemcpyDeviceToHost, pst) == cudaSuccess &&
                                    cudaStreamSynchronize(pst) == cudaSuccess)
                                {
                                    d2h_ok = true;
                                }
                                else
                                {
                                    cudaGetLastError();
                                }
                            }
                            if (d2h_ok &&
                                cudaMemcpyAsync(impl_->d2_peer_stage, h_pack, packed_all_bytes, cudaMemcpyHostToDevice, impl_->st2d) == cudaSuccess &&
                                cudaStreamSynchronize(impl_->st2d) == cudaSuccess)
                            {
                                packed_transferred = true;
                            }
                            else
                            {
                                cudaGetLastError();
                            }
                        }
                    }
                }
            }

            if (!packed_transferred)
            {
                // Legacy path (RELION_VDAM_MGPU_OPT=0 or tight-VRAM fallback): 3*n_bproj D2H + 1 H2D
                PinnedHostStage &stage = getPinnedStage();
                std::lock_guard<std::mutex> slk(stage.mu);
                float *h_pack = static_cast<float*>(stage.ensure(packed_all_bytes));
                if (!h_pack) { impl_->releaseTransientScratch(/*release_bp=*/true); return false; }
                {
                    ScopedDevice gs(bv.device_id);
                    if (!gs.ok) { impl_->releaseTransientScratch(/*release_bp=*/true); return false; }
                    cudaStream_t pst = (getVdamPipeOptMode() > 0) ? impl_->getPeerStream2D(bv.device_id) : nullptr;
                    for (int j = 0; j < n_bproj; j++)
                    {
                        float *dst_h = h_pack + static_cast<size_t>(j) * 3ULL * bp_elems;
                        if (cudaMemcpyAsync(dst_h,                 bv.d_real[j],   bp_elems * sizeof(float), cudaMemcpyDeviceToHost, pst) != cudaSuccess ||
                            cudaMemcpyAsync(dst_h + bp_elems,      bv.d_imag[j],   bp_elems * sizeof(float), cudaMemcpyDeviceToHost, pst) != cudaSuccess ||
                            cudaMemcpyAsync(dst_h + 2 * bp_elems,  bv.d_weight[j], bp_elems * sizeof(float), cudaMemcpyDeviceToHost, pst) != cudaSuccess)
                        {
                            cudaGetLastError();
                            impl_->releaseTransientScratch(/*release_bp=*/true);
                            return false;
                        }
                    }
                    if (cudaStreamSynchronize(pst) != cudaSuccess)
                    {
                        cudaGetLastError();
                        impl_->releaseTransientScratch(/*release_bp=*/true);
                        return false;
                    }
                }
                // Synchronize st2d BEFORE unlocking stage.mu so h_pack DMA is guaranteed complete!
                if (cudaMemcpyAsync(impl_->d2_peer_stage, h_pack, packed_all_bytes, cudaMemcpyHostToDevice, impl_->st2d) != cudaSuccess ||
                    cudaStreamSynchronize(impl_->st2d) != cudaSuccess)
                {
                    cudaGetLastError();
                    impl_->releaseTransientScratch(/*release_bp=*/true);
                    return false;
                }
            }
            else if (mgpu_opt == 2)
            {
                // Live RELION_VDAM_MGPU_OPT=2 self-check: verify GPU-packed d2_peer_stage bitwise vs legacy 3*n_bproj D2H
                static std::atomic<int> bpref_chk(0);
                if (bpref_chk.fetch_add(1, std::memory_order_relaxed) < 2)
                {
                    if (cudaStreamSynchronize(impl_->st2d) != cudaSuccess) { impl_->releaseTransientScratch(/*release_bp=*/true); return false; }
                    std::vector<float> h_gpu(packed_all_bytes / sizeof(float));
                    std::vector<float> h_ref(packed_all_bytes / sizeof(float));
                    if (cudaMemcpy(h_gpu.data(), impl_->d2_peer_stage, packed_all_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
                    {
                        impl_->releaseTransientScratch(/*release_bp=*/true);
                        return false;
                    }
                    {
                        ScopedDevice gs(bv.device_id);
                        if (!gs.ok) { impl_->releaseTransientScratch(/*release_bp=*/true); return false; }
                        for (int j = 0; j < n_bproj; j++)
                        {
                            float *dst_r = h_ref.data() + static_cast<size_t>(j) * 3ULL * bp_elems;
                            if (cudaMemcpy(dst_r,                bv.d_real[j],   bp_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                                cudaMemcpy(dst_r + bp_elems,     bv.d_imag[j],   bp_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                                cudaMemcpy(dst_r + 2 * bp_elems, bv.d_weight[j], bp_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
                            {
                                impl_->releaseTransientScratch(/*release_bp=*/true);
                                return false;
                            }
                        }
                    }
                    if (std::memcmp(h_gpu.data(), h_ref.data(), packed_all_bytes) != 0)
                        REPORT_ERROR("RELION_VDAM_MGPU_OPT=2 self-check FAILED: GPU-packed 2D BPref differs from legacy D2H");
                    std::cout << " [RELION_VDAM_MGPU_OPT=2] PASS 2D BPref packed reduction (peer dev=" << bv.device_id
                              << ", n_bproj=" << n_bproj << ", bytes=" << packed_all_bytes << ", bitwise identical)" << std::endl;
                }
            }
            const int blk_all = static_cast<int>(std::min<size_t>((static_cast<size_t>(n_bproj) * bp_elems + threads - 1) / threads, 4096ULL));
            k_fp32PackedToFp64AddAll<<<blk_all, threads, 0, impl_->st2d>>>(
                impl_->d2_peer_stage, impl_->d2_bp_data, impl_->d2_bp_weight, n_bproj, bp_elems);
            if (cudaStreamSynchronize(impl_->st2d) != cudaSuccess)
            {
                cudaGetLastError();
                impl_->releaseTransientScratch(/*release_bp=*/true);
                return false;
            }
        }
        if (cudaStreamSynchronize(impl_->st2d) != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
    }
    else
    {
        // 3D: each class c (and c+K) reduced onto owner device gpu_devices[c % N]
        const int n_devs = static_cast<int>(impl_->gpu_devices.size());
        const size_t d_bytes = bp_elems * sizeof(double2);
        const size_t w_bytes = bp_elems * sizeof(double);
        const size_t reserve = impl_->scratchReserve();

#ifndef ACC_DOUBLE_PRECISION
        auto getCompactElems = [&](const BackprojDeviceView &bv, int j) -> size_t {
            if (j < static_cast<int>(bv.compact_xyz.size()) && bv.compact_xyz[j] > 0)
                return bv.compact_xyz[j];
            return 0;
        };

        auto resolveHostPlanes = [&](const BackprojDeviceView &bv, int j, size_t c_xyz,
                                     std::vector<bpcompact::BpCompactHostPlane> &derived_buf,
                                     const bpcompact::BpCompactHostPlane *&out_planes) -> bool {
            out_planes = nullptr;
            if (j < static_cast<int>(bv.h_compact_planes.size()) &&
                j < static_cast<int>(bv.h_compact_planes_count.size()) &&
                bv.h_compact_planes[j] != nullptr &&
                bv.h_compact_planes_count[j] == static_cast<size_t>(bp_z))
            {
                out_planes = static_cast<const bpcompact::BpCompactHostPlane*>(bv.h_compact_planes[j]);
                return true;
            }
            if (j < static_cast<int>(bv.d_compact_planes.size()) && bv.d_compact_planes[j] != nullptr)
            {
                std::vector<bpcompact::BpCompactPlane> dev_p(static_cast<size_t>(bp_z));
                {
                    ScopedDevice gs(bv.device_id);
                    if (!gs.ok || cudaMemcpy(dev_p.data(), bv.d_compact_planes[j],
                                             static_cast<size_t>(bp_z) * sizeof(bpcompact::BpCompactPlane),
                                             cudaMemcpyDeviceToHost) != cudaSuccess)
                    {
                        cudaGetLastError();
                        return false;
                    }
                }
                derived_buf.resize(static_cast<size_t>(bp_z));
                for (int z = 0; z < bp_z; ++z)
                {
                    const auto &dp = dev_p[static_cast<size_t>(z)];
                    if (dp.x_pitch <= 0)
                    {
                        derived_buf[static_cast<size_t>(z)] = { dp.offset, 0, -1, 0, 0 };
                        continue;
                    }
                    const uint64_t next_off = (z + 1 < bp_z)
                        ? dev_p[static_cast<size_t>(z + 1)].offset
                        : static_cast<uint64_t>(c_xyz);
                    const uint64_t plane_elems = (next_off > dp.offset) ? (next_off - dp.offset) : 0ULL;
                    const int y_cnt = static_cast<int>(plane_elems / static_cast<uint64_t>(dp.x_pitch));
                    if (y_cnt <= 0)
                    {
                        derived_buf[static_cast<size_t>(z)] = { dp.offset, 0, -1, 0, 0 };
                        continue;
                    }
                    const int x_cnt = std::min(bp_x, static_cast<int>(dp.x_pitch));
                    derived_buf[static_cast<size_t>(z)] = {
                        dp.offset, dp.y_min, dp.y_min + y_cnt - 1, x_cnt, dp.x_pitch
                    };
                }
                out_planes = derived_buf.data();
                return true;
            }
            return false;
        };
#endif

        for (int c = 0; c < K; c++)
        {
            auto &cr = impl_->cls3d[c];
            auto &dh = impl_->dev3d[cr.owner_idx];
            ScopedDevice g(cr.dev_id);
            if (!g.ok) { impl_->releaseTransientScratch(/*release_bp=*/true); return false; }

            size_t max_peer_elems = 0;
#ifndef ACC_DOUBLE_PRECISION
            bool any_compact = false;
#endif
            const int js[2] = {c, c + K};
            for (size_t bi = 0; bi < bundles.size(); bi++)
            {
                const auto &bv = bundles[bi];
                for (int h = 0; h < 2; h++)
                {
#ifndef ACC_DOUBLE_PRECISION
                    const size_t c_xyz = getCompactElems(bv, js[h]);
                    if (c_xyz > 0) any_compact = true;
                    const size_t elems = (c_xyz > 0) ? c_xyz : bp_elems;
#else
                    const size_t elems = bp_elems;
#endif
                    if (bv.device_id != cr.dev_id && elems > max_peer_elems)
                        max_peer_elems = elems;
                }
            }
            const size_t stage_bytes = 3ULL * max_peer_elems * sizeof(float);
#ifndef ACC_DOUBLE_PRECISION
            const size_t planes_bytes = any_compact ? (static_cast<size_t>(bp_z) * sizeof(bpcompact::BpCompactHostPlane)) : 0ULL;
#endif

            if (!Impl::growBuf(cr.d_bp_d1, cr.cap_bp_d1, d_bytes, reserve) ||
                !Impl::growBuf(cr.d_bp_w1, cr.cap_bp_w1, w_bytes, reserve) ||
                !Impl::growBuf(cr.d_bp_d2, cr.cap_bp_d2, d_bytes, reserve) ||
                !Impl::growBuf(cr.d_bp_w2, cr.cap_bp_w2, w_bytes, reserve) ||
                (stage_bytes > 0 && !Impl::growBuf(dh.d_peer_stage, dh.cap_peer_stage, stage_bytes, reserve))
#ifndef ACC_DOUBLE_PRECISION
                || (planes_bytes > 0 && !Impl::growBuf(dh.d_compact_planes, dh.cap_compact_planes, planes_bytes, reserve))
#endif
                )
            {
                impl_->releaseTransientScratch(/*release_bp=*/true);
                return false;
            }

            double2 *dst_ds[2] = {cr.d_bp_d1, cr.d_bp_d2};
            double *dst_ws[2] = {cr.d_bp_w1, cr.d_bp_w2};

            for (size_t bi = 0; bi < bundles.size(); bi++)
            {
                const auto &bv = bundles[bi];

                for (int h = 0; h < 2; h++)
                {
                    const int j = js[h];
                    const float *sr = bv.d_real[j];
                    const float *si = bv.d_imag[j];
                    const float *sw = bv.d_weight[j];
#ifndef ACC_DOUBLE_PRECISION
                    const size_t c_xyz = getCompactElems(bv, j);
                    const bool is_compact = (c_xyz > 0);
                    const size_t copy_elems = is_compact ? c_xyz : bp_elems;
                    std::vector<bpcompact::BpCompactHostPlane> derived_planes;
                    const bpcompact::BpCompactHostPlane *h_planes = nullptr;
                    if (is_compact)
                    {
                        if (!resolveHostPlanes(bv, j, c_xyz, derived_planes, h_planes) || h_planes == nullptr)
                        {
                            impl_->releaseTransientScratch(/*release_bp=*/true);
                            return false;
                        }
                        if (cudaMemcpyAsync(dh.d_compact_planes, h_planes, planes_bytes,
                                            cudaMemcpyHostToDevice, dh.st) != cudaSuccess)
                        {
                            cudaGetLastError();
                            impl_->releaseTransientScratch(/*release_bp=*/true);
                            return false;
                        }
                    }
#else
                    const bool is_compact = false;
                    const size_t copy_elems = bp_elems;
#endif
                    if (bv.device_id != cr.dev_id)
                    {
                        float *pr = dh.d_peer_stage;
                        float *pi = pr + copy_elems;
                        float *pw = pi + copy_elems;
                        if (!copyLinearPeer(cr.dev_id, pr, bv.device_id, sr, copy_elems * sizeof(float), dh.st) ||
                            !copyLinearPeer(cr.dev_id, pi, bv.device_id, si, copy_elems * sizeof(float), dh.st) ||
                            !copyLinearPeer(cr.dev_id, pw, bv.device_id, sw, copy_elems * sizeof(float), dh.st))
                        {
                            impl_->releaseTransientScratch(/*release_bp=*/true);
                            return false;
                        }
                        sr = pr; si = pi; sw = pw;
                    }

#ifndef ACC_DOUBLE_PRECISION
                    if (is_compact)
                    {
                        k_compactToDenseFp32ToFp64<<<blocks, threads, 0, dh.st>>>(
                            sr, si, sw, dh.d_compact_planes,
                            dst_ds[h], dst_ws[h], bp_z, bp_y, bp_x, /*accumulate=*/(bi > 0));
                        if (cudaGetLastError() != cudaSuccess)
                        {
                            impl_->releaseTransientScratch(/*release_bp=*/true);
                            return false;
                        }

                        if (bpCompactMode() == 2 && c == 0 && h == 0 && bi == 0)
                        {
                            static std::atomic<int> vdam_bp_compact_chk(0);
                            if (vdam_bp_compact_chk.fetch_add(1, std::memory_order_relaxed) < 2)
                            {
                                if (cudaStreamSynchronize(dh.st) != cudaSuccess)
                                {
                                    cudaGetLastError();
                                    impl_->releaseTransientScratch(/*release_bp=*/true);
                                    return false;
                                }
                                std::vector<bpcompact::BpCompactHostPlane> planes_vec(h_planes, h_planes + bp_z);
                                std::vector<float> hcr(c_xyz), hci(c_xyz), hcw(c_xyz);
                                std::vector<double2> h_dd(bp_elems);
                                std::vector<double> h_dw(bp_elems);
                                if (cudaMemcpy(hcr.data(), sr, c_xyz * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                                    cudaMemcpy(hci.data(), si, c_xyz * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                                    cudaMemcpy(hcw.data(), sw, c_xyz * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                                    cudaMemcpy(h_dd.data(), dst_ds[h], d_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
                                    cudaMemcpy(h_dw.data(), dst_ws[h], w_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
                                {
                                    cudaGetLastError();
                                    impl_->releaseTransientScratch(/*release_bp=*/true);
                                    return false;
                                }
                                size_t bad_pad = 0;
                                if (!bpcompact::checkCompactPaddingZero(hcr.data(), hci.data(), hcw.data(), planes_vec, bad_pad))
                                    REPORT_ERROR("RELION_BP_COMPACT=2 3D VDAM ingest FAILED: non-zero compact padding voxels=" + std::to_string(bad_pad));

                                std::vector<float> ref_r(bp_elems), ref_i(bp_elems), ref_w(bp_elems);
                                bpcompact::expandCompactToDense(
                                    hcr.data(), hci.data(), hcw.data(),
                                    ref_r.data(), ref_i.data(), ref_w.data(),
                                    bp_x, bp_y, bp_z, planes_vec);
                                for (size_t n = 0; n < bp_elems; ++n)
                                {
                                    const double er = static_cast<double>(ref_r[n]);
                                    const double ei = static_cast<double>(ref_i[n]);
                                    const double ew = static_cast<double>(ref_w[n]);
                                    if (!std::isfinite(h_dd[n].x) || !std::isfinite(h_dd[n].y) || !std::isfinite(h_dw[n]) ||
                                        h_dd[n].x != er || h_dd[n].y != ei || h_dw[n] != ew)
                                    {
                                        REPORT_ERROR("RELION_BP_COMPACT=2 3D VDAM compactToDenseKernel mismatch at voxel " + std::to_string(n));
                                    }
                                }

                                // Verify denseToCompactKernel round-trip on GPU if VRAM allows
                                size_t free_b = 0, total_b = 0;
                                const size_t rt_bytes = c_xyz * sizeof(float);
                                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > 3ULL * rt_bytes + reserve)
                                {
                                    float *d_rtr = nullptr, *d_rti = nullptr, *d_rtw = nullptr;
                                    auto free_rt = [&]() {
                                        if (d_rtr) { cudaFree(d_rtr); d_rtr = nullptr; }
                                        if (d_rti) { cudaFree(d_rti); d_rti = nullptr; }
                                        if (d_rtw) { cudaFree(d_rtw); d_rtw = nullptr; }
                                    };
                                    if (cudaMalloc(&d_rtr, rt_bytes) == cudaSuccess &&
                                        cudaMalloc(&d_rti, rt_bytes) == cudaSuccess &&
                                        cudaMalloc(&d_rtw, rt_bytes) == cudaSuccess)
                                    {
                                        dim3 rt_grid(16, static_cast<unsigned>(std::min(bp_z, 256)));
                                        k_denseToCompactFp64ToFp32<<<rt_grid, threads, 0, dh.st>>>(
                                            dst_ds[h], dst_ws[h], dh.d_compact_planes,
                                            d_rtr, d_rti, d_rtw, bp_z, bp_y, bp_x);
                                        std::vector<float> rtr(c_xyz), rti(c_xyz), rtw(c_xyz);
                                        const bool rt_ok =
                                            cudaMemcpyAsync(rtr.data(), d_rtr, rt_bytes, cudaMemcpyDeviceToHost, dh.st) == cudaSuccess &&
                                            cudaMemcpyAsync(rti.data(), d_rti, rt_bytes, cudaMemcpyDeviceToHost, dh.st) == cudaSuccess &&
                                            cudaMemcpyAsync(rtw.data(), d_rtw, rt_bytes, cudaMemcpyDeviceToHost, dh.st) == cudaSuccess &&
                                            cudaStreamSynchronize(dh.st) == cudaSuccess;
                                        free_rt();
                                        if (rt_ok)
                                        {
                                            size_t rt_pad = 0;
                                            if (!bpcompact::checkCompactPaddingZero(rtr.data(), rti.data(), rtw.data(), planes_vec, rt_pad))
                                                REPORT_ERROR("RELION_BP_COMPACT=2 3D VDAM denseToCompactKernel non-zero padding=" + std::to_string(rt_pad));
                                            for (size_t n = 0; n < c_xyz; ++n)
                                            {
                                                if (rtr[n] != hcr[n] || rti[n] != hci[n] || rtw[n] != hcw[n])
                                                    REPORT_ERROR("RELION_BP_COMPACT=2 3D VDAM denseToCompactKernel round-trip mismatch at idx " + std::to_string(n));
                                            }
                                        }
                                        else
                                        {
                                            cudaGetLastError();
                                        }
                                    }
                                    else
                                    {
                                        cudaGetLastError();
                                        free_rt();
                                    }
                                }
                                std::cout << " [RELION_BP_COMPACT=2] PASS 3D VDAM compactToDense/denseToCompact (compact_xyz="
                                          << c_xyz << ", dense_xyz=" << bp_elems << ", bitwise identical)" << std::endl;
                            }
                        }
                    }
                    else
#endif
                    {
                        if (bi == 0)
                            k_fp32ToFp64Copy<<<blocks, threads, 0, dh.st>>>(sr, si, sw, dst_ds[h], dst_ws[h], bp_elems);
                        else
                            k_fp32ToFp64Add<<<blocks, threads, 0, dh.st>>>(sr, si, sw, dst_ds[h], dst_ws[h], bp_elems);
                    }
                }
            }
        }
        for (int d = 0; d < n_devs; d++)
        {
            ScopedDevice g(impl_->dev3d[d].dev_id);
            if (!g.ok || cudaStreamSynchronize(impl_->dev3d[d].st) != cudaSuccess)
            {
                cudaGetLastError();
                return false;
            }
        }
    }

    impl_->bp_pad_size = pad_size;
    impl_->bp_z = bp_z; impl_->bp_y = bp_y; impl_->bp_x = bp_x;
    impl_->bp_zinit = bp_zinit; impl_->bp_yinit = bp_yinit;
    impl_->has_ingested_bp = true;
    return true;
}

bool VdamGpuState::downloadIngestedBPrefToHost(
    const std::vector<Complex*> &h_bp_data,
    const std::vector<RFLOAT*> &h_bp_weight)
{
    if (!impl_->active || !impl_->has_ingested_bp)
        return false;
    if (sizeof(RFLOAT) != sizeof(double) || sizeof(Complex) != sizeof(double2))
        return false;

    const int K = impl_->nr_classes;
    const int n_bproj = 2 * K;
    if ((int)h_bp_data.size() < n_bproj || (int)h_bp_weight.size() < n_bproj)
        return false;

    const size_t bp_elems = static_cast<size_t>(impl_->bp_z) * impl_->bp_y * impl_->bp_x;
    if (impl_->ref_dim == 2)
    {
        if (!impl_->d2_bp_data || !impl_->d2_bp_weight)
            return false;
        ScopedDevice g(impl_->gpu_devices[0]);
        if (!g.ok) return false;
        for (int j = 0; j < n_bproj; j++)
        {
            if (!h_bp_data[j] || !h_bp_weight[j]) return false;
            if (cudaMemcpyAsync(h_bp_data[j], impl_->d2_bp_data + static_cast<size_t>(j) * bp_elems,
                                bp_elems * sizeof(double2), cudaMemcpyDeviceToHost, impl_->st2d) != cudaSuccess ||
                cudaMemcpyAsync(h_bp_weight[j], impl_->d2_bp_weight + static_cast<size_t>(j) * bp_elems,
                                bp_elems * sizeof(double), cudaMemcpyDeviceToHost, impl_->st2d) != cudaSuccess)
            {
                cudaGetLastError();
                return false;
            }
        }
        if (cudaStreamSynchronize(impl_->st2d) != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
        return true;
    }
    else
    {
        for (int c = 0; c < K; c++)
        {
            const auto &cr = impl_->cls3d[c];
            const auto &dh = impl_->dev3d[cr.owner_idx];
            if (!cr.d_bp_d1 || !cr.d_bp_w1 || !cr.d_bp_d2 || !cr.d_bp_w2 ||
                !h_bp_data[c] || !h_bp_weight[c] || !h_bp_data[c + K] || !h_bp_weight[c + K])
                return false;
            ScopedDevice g(cr.dev_id);
            if (!g.ok) return false;
            if (cudaMemcpyAsync(h_bp_data[c],     cr.d_bp_d1, bp_elems * sizeof(double2), cudaMemcpyDeviceToHost, dh.st) != cudaSuccess ||
                cudaMemcpyAsync(h_bp_weight[c],   cr.d_bp_w1, bp_elems * sizeof(double),  cudaMemcpyDeviceToHost, dh.st) != cudaSuccess ||
                cudaMemcpyAsync(h_bp_data[c + K], cr.d_bp_d2, bp_elems * sizeof(double2), cudaMemcpyDeviceToHost, dh.st) != cudaSuccess ||
                cudaMemcpyAsync(h_bp_weight[c+K], cr.d_bp_w2, bp_elems * sizeof(double),  cudaMemcpyDeviceToHost, dh.st) != cudaSuccess)
            {
                cudaGetLastError();
                return false;
            }
        }
        for (const auto &dh : impl_->dev3d)
        {
            ScopedDevice g(dh.dev_id);
            if (!g.ok || cudaStreamSynchronize(dh.st) != cudaSuccess)
            {
                cudaGetLastError();
                return false;
            }
        }
        return true;
    }
}

bool VdamGpuState::runMstep(
    const VdamStepConfig &cfg,
    VdamStepHostOutputs &out,
    bool *out_gpu_mutated)
{
    if (out_gpu_mutated)
        *out_gpu_mutated = false;
    if (!impl_->active || !impl_->has_ingested_bp)
        return false;
    if (cfg.ref_dim != impl_->ref_dim || cfg.nr_classes != impl_->nr_classes || cfg.ori_size != impl_->ori_size)
        return false;
    if (!cfg.pdf_class || !cfg.wsum_pdf_class || !cfg.tau2_flat || !cfg.fsc_flat)
        return false;

    const int K = impl_->nr_classes;
    const int n_bproj = 2 * K;
    const int spec_sz = cfg.ori_size / 2 + 1;
    const size_t bp_elems = static_cast<size_t>(impl_->bp_z) * impl_->bp_y * impl_->bp_x;
    const size_t ig_elems = static_cast<size_t>(impl_->ig_z) * impl_->ig_y * impl_->ig_x;
    const size_t ref_elems = (cfg.ref_dim == 3)
        ? (static_cast<size_t>(cfg.ori_size) * cfg.ori_size * cfg.ori_size)
        : (static_cast<size_t>(cfg.ori_size) * cfg.ori_size);
    const double inv_pad = 1.0 / cfg.padding_factor;
    const double oversamp_corr = (cfg.ref_dim == 3)
        ? (cfg.padding_factor * cfg.padding_factor * cfg.padding_factor)
        : (cfg.padding_factor * cfg.padding_factor);

    out.weight_sums.assign(K, 0.0);
    out.avg_class_errors.assign(K, 0.0f);
    out.class_updated.assign(K, 0);
    out.drop_class_idx = -1;
    out.expand_class_idx = -1;
    out.skip_class = -1;
    out.sigma2_flat.assign(static_cast<size_t>(K) * spec_sz, 0.0);
    out.data_vs_prior_flat.assign(static_cast<size_t>(K) * spec_sz, 0.0);
    out.fourier_coverage_flat.assign(static_cast<size_t>(K) * spec_sz, 0.0);

    // Precompute invtau2_lut & tau2_is_zero on host for all K classes
    std::vector<double> h_invtau2(static_cast<size_t>(K) * spec_sz, 0.0);
    std::vector<uint8_t> h_tau2zero(static_cast<size_t>(K) * spec_sz, 0);
    const int max_ires_check = std::min(spec_sz - 1, cfg.r_max);
    for (int c = 0; c < K; c++)
    {
        if (cfg.pdf_class[c] <= 0.0) continue;
        for (int s = 0; s <= max_ires_check; s++)
        {
            const double tv = cfg.tau2_flat[static_cast<size_t>(c) * spec_sz + s];
            if (tv > 0.0)
            {
                double itv = 1.0 / (oversamp_corr * cfg.tau2_fudge * tv);
                if (cfg.do_correct_tau2_by_avgctf2 && cfg.avgctf2 && cfg.avgctf2[s] > 0.0)
                    itv *= 1.0 / cfg.avgctf2[s];
                h_invtau2[static_cast<size_t>(c) * spec_sz + s] = itv;
            }
            else if (tv == 0.0)
            {
                h_tau2zero[static_cast<size_t>(c) * spec_sz + s] = 1;
            }
            else
            {
                return false; // negative tau2 -> let host report error
            }
        }
    }

    const int threads = 256;

    // ---------------------- 2D BATCHED GPU-RESIDENT M-STEP ----------------------
    if (cfg.ref_dim == 2)
    {
        const int dev0 = impl_->gpu_devices[0];
        ScopedDevice g(dev0);
        if (!g.ok) return false;
        cudaStream_t st = impl_->st2d;
        const size_t reserve = impl_->scratchReserve(cfg.min_free_bytes);

        // Allocate misc scratch for per-class reductions & LUTs
        // Layout in d2_misc (all doubles):
        //   wsum[K], avg_grad[K], sum_ig1[2*n_bproj],
        //   ssnr_sig[K*S], ssnr_dvp[K*S], ssnr_cov[K*S], ssnr_cnt[K*S],
        //   invtau2[K*S], mom1_noise[K*S], mom1_cnt[K*S],
        //   com_accum[4*K], tau2zero_packed[K*S]
        const size_t KS = static_cast<size_t>(K) * static_cast<size_t>(spec_sz);
        const size_t misc_doubles = static_cast<size_t>(K) * 2 + static_cast<size_t>(n_bproj) * 2
                                  + KS * 8 + static_cast<size_t>(K) * 4 + 64;
        if (!Impl::growBuf(impl_->d2_misc, impl_->cap2_misc, misc_doubles * sizeof(double), reserve))
        {
            impl_->releaseTransientScratch(/*release_bp=*/false);
            return false;
        }

        double *d_wsum       = impl_->d2_misc;
        double *d_avg_grad   = d_wsum + K;
        double *d_sum_ig1    = d_avg_grad + K;
        double *d_ssnr_sig   = d_sum_ig1 + 2 * n_bproj;
        double *d_ssnr_dvp   = d_ssnr_sig + KS;
        double *d_ssnr_cov   = d_ssnr_dvp + KS;
        double *d_ssnr_cnt   = d_ssnr_cov + KS;
        double *d_invtau2    = d_ssnr_cnt + KS;
        double *d_mom1_noise = d_invtau2 + KS;
        double *d_mom1_cnt   = d_mom1_noise + KS;
        double *d_com_accum  = d_mom1_cnt + KS;
        uint8_t *d_tau2zero  = reinterpret_cast<uint8_t*>(d_com_accum + 4 * K);

        if (cudaMemsetAsync(d_wsum, 0, static_cast<size_t>(d_invtau2 - d_wsum) * sizeof(double), st) != cudaSuccess ||
            cudaMemsetAsync(d_mom1_noise, 0, (2 * KS + 4 * K) * sizeof(double), st) != cudaSuccess ||
            cudaMemcpyAsync(d_invtau2, h_invtau2.data(), KS * sizeof(double), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(d_tau2zero, h_tau2zero.data(), KS * sizeof(uint8_t), cudaMemcpyHostToDevice, st) != cudaSuccess)
        {
            cudaGetLastError();
            impl_->releaseTransientScratch(/*release_bp=*/false);
            return false;
        }

        // 0. Pre-allocate ALL downstream scratch & cuFFT plans BEFORE launching non-idempotent
        //    k_enforceHermitianSymmetry (so any OOM leaves d2_bp_* & Igrad/Iref 100% untouched for host fallback!)
        int n_pdf_pos = 0;
        for (int c = 0; c < K; c++)
            if (cfg.pdf_class[c] > 0.0) n_pdf_pos++;
        const int padoridim = cfg.padoridim;
        const int out_x = padoridim / 2 + 1;
        const int real_pitch = 2 * out_x;
        const size_t fft_img_bytes = static_cast<size_t>(padoridim) * static_cast<size_t>(out_x) * sizeof(cufftDoubleComplex);
        const int max_B = std::max(1, std::min(32, static_cast<int>((160ULL << 20) / std::max<size_t>(1, fft_img_bytes))));
        if (n_pdf_pos > 0)
        {
            const int init_B = std::min(max_B, n_pdf_pos);
            const size_t ppref_img_bytes = bp_elems * sizeof(cufftDoubleComplex);
            const size_t bmeta_bytes = (static_cast<size_t>(init_B) * (5 * spec_sz + 4) + 16) * sizeof(double);
            if (!Impl::growBuf(impl_->d2_fft_buf, impl_->cap2_fft_buf, static_cast<size_t>(init_B) * fft_img_bytes, reserve) ||
                !Impl::growBuf(impl_->d2_ppref_buf, impl_->cap2_ppref_buf, static_cast<size_t>(init_B) * ppref_img_bytes, reserve) ||
                !Impl::growBuf(impl_->d2_trans_tmp, impl_->cap2_trans_tmp, std::max(bmeta_bytes, ref_elems * sizeof(double)), reserve) ||
                !impl_->ensurePlan2D(padoridim, init_B, reserve))
            {
                impl_->releaseTransientScratch(/*release_bp=*/false);
                return false;
            }
            const int rem1 = n_pdf_pos % max_B;
            if (rem1 > 0 && rem1 != init_B && !impl_->ensurePlan2D(padoridim, rem1, reserve))
            {
                impl_->releaseTransientScratch(/*release_bp=*/false);
                return false;
            }
            if (n_pdf_pos > 1)
            {
                const int rem2 = (n_pdf_pos - 1) % max_B;
                if (rem2 > 0 && rem2 != init_B && rem2 != rem1 && !impl_->ensurePlan2D(padoridim, rem2, reserve))
                {
                    impl_->releaseTransientScratch(/*release_bp=*/false);
                    return false;
                }
            }
        }
        else if (cfg.do_center_classes)
        {
            if (!Impl::growBuf(impl_->d2_trans_tmp, impl_->cap2_trans_tmp, ref_elems * sizeof(double), reserve))
            {
                impl_->releaseTransientScratch(/*release_bp=*/false);
                return false;
            }
        }
        if (cfg.do_solvent_flatten && cfg.h_ext_solvent_mask != nullptr)
        {
            if (!impl_->d2_ext_mask || impl_->d2_ext_mask_hash != cfg.ext_mask_hash)
            {
                if (!impl_->d2_ext_mask)
                {
                    size_t mfree = 0, mtot = 0;
                    if (cudaMemGetInfo(&mfree, &mtot) != cudaSuccess || mfree < ref_elems * sizeof(double) + reserve ||
                        cudaMalloc(&impl_->d2_ext_mask, ref_elems * sizeof(double)) != cudaSuccess)
                    {
                        cudaGetLastError();
                        impl_->releaseTransientScratch(/*release_bp=*/false);
                        return false;
                    }
                }
                if (cudaMemcpyAsync(impl_->d2_ext_mask, cfg.h_ext_solvent_mask, ref_elems * sizeof(double), cudaMemcpyHostToDevice, st) != cudaSuccess)
                {
                    cudaGetLastError();
                    impl_->releaseTransientScratch(/*release_bp=*/false);
                    return false;
                }
                impl_->d2_ext_mask_hash = cfg.ext_mask_hash;
            }
        }

        // ---- Mutation point: non-idempotent enforceHermitianSymmetry & Igrad/Iref updates begin here ----
        if (out_gpu_mutated)
            *out_gpu_mutated = true;

        // 1. enforceHermitianSymmetry + weight_sum + SSNR + sum(Igrad1)
        const int blocks_herm = std::max(1, (impl_->bp_y / 2 + threads - 1) / threads);
        const int blocks_bp = static_cast<int>(std::min<size_t>((bp_elems + threads - 1) / threads, 512ULL));
        const int blocks_ig = static_cast<int>(std::min<size_t>((ig_elems + threads - 1) / threads, 256ULL));
        const bool use_smem_ssnr = (spec_sz <= 512);
        const size_t smem_ssnr = use_smem_ssnr ? (4ULL * spec_sz * sizeof(double)) : 0ULL;

        for (int c = 0; c < K; c++)
        {
            if (cfg.pdf_class[c] <= 0.0) continue;
            const int ch = c + K;
            k_enforceHermitianSymmetry<<<blocks_herm, threads, 0, st>>>(
                impl_->d2_bp_data + static_cast<size_t>(c) * bp_elems,
                impl_->d2_bp_weight + static_cast<size_t>(c) * bp_elems,
                impl_->bp_z, impl_->bp_y, impl_->bp_x, impl_->bp_zinit, impl_->bp_yinit);
            k_enforceHermitianSymmetry<<<blocks_herm, threads, 0, st>>>(
                impl_->d2_bp_data + static_cast<size_t>(ch) * bp_elems,
                impl_->d2_bp_weight + static_cast<size_t>(ch) * bp_elems,
                impl_->bp_z, impl_->bp_y, impl_->bp_x, impl_->bp_zinit, impl_->bp_yinit);

            k_weightSumAndSSNR<<<blocks_bp, threads, smem_ssnr, st>>>(
                impl_->d2_bp_weight + static_cast<size_t>(c) * bp_elems,
                impl_->bp_z, impl_->bp_y, impl_->bp_x, impl_->bp_zinit, impl_->bp_yinit,
                cfg.max_r2, inv_pad, oversamp_corr, spec_sz,
                d_invtau2 + static_cast<size_t>(c) * spec_sz,
                d_tau2zero + static_cast<size_t>(c) * spec_sz,
                d_wsum + c,
                d_ssnr_sig + static_cast<size_t>(c) * spec_sz,
                d_ssnr_dvp + static_cast<size_t>(c) * spec_sz,
                d_ssnr_cov + static_cast<size_t>(c) * spec_sz,
                d_ssnr_cnt + static_cast<size_t>(c) * spec_sz,
                use_smem_ssnr);

            k_sumComplexArray<<<blocks_ig, threads, 0, st>>>(
                impl_->d2_Igrad1 + static_cast<size_t>(c) * ig_elems, ig_elems, d_sum_ig1 + 2 * c);
            k_sumComplexArray<<<blocks_ig, threads, 0, st>>>(
                impl_->d2_Igrad1 + static_cast<size_t>(ch) * ig_elems, ig_elems, d_sum_ig1 + 2 * ch);
        }

        // Pull wsum and SSNR histograms to host
        std::vector<double> h_sig(KS), h_dvp(KS), h_cov(KS), h_cnt(KS);
        if (cudaMemcpyAsync(out.weight_sums.data(), d_wsum, K * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(h_sig.data(), d_ssnr_sig, KS * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(h_dvp.data(), d_ssnr_dvp, KS * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(h_cov.data(), d_ssnr_cov, KS * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(h_cnt.data(), d_ssnr_cnt, KS * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess)
        {
            cudaGetLastError();
            impl_->releaseTransientScratch(/*release_bp=*/true);
            return false;
        }

        // Finalize SSNR arrays for active classes
        std::vector<int> active_classes;
        active_classes.reserve(K);
        for (int c = 0; c < K; c++)
        {
            if (cfg.pdf_class[c] > 0.0 && out.weight_sums[c] > XMIPP_EQUAL_ACCURACY)
            {
                active_classes.push_back(c);
                const size_t off = static_cast<size_t>(c) * spec_sz;
                for (int s = 0; s < spec_sz; s++)
                {
                    const double sg = h_sig[off + s];
                    const double cn = h_cnt[off + s];
                    if (sg > 1e-20)
                        out.sigma2_flat[off + s] = cn / sg;
                    else if (sg == 0.0)
                        out.sigma2_flat[off + s] = 0.0;
                    else
                    {
                        impl_->releaseTransientScratch(/*release_bp=*/true);
                        return false;
                    }

                    if (s > cfg.r_max)
                        out.data_vs_prior_flat[off + s] = 0.0;
                    else if (cn < 0.001)
                        out.data_vs_prior_flat[off + s] = 999.0;
                    else
                        out.data_vs_prior_flat[off + s] = h_dvp[off + s] / cn;

                    out.fourier_coverage_flat[off + s] = (cn > 0.0) ? (h_cov[off + s] / cn) : 0.0;
                }
            }
        }

        // 2. Launch fused grad step for all active classes with weight_sum > XMIPP_EQUAL_ACCURACY
        const bool use_smem_grad = (spec_sz <= 1024);
        const size_t smem_grad = use_smem_grad ? (2ULL * spec_sz * sizeof(double)) : 0ULL;
        for (int c : active_classes)
        {
            const int ch = c + K;
            k_fusedVdamGradStep<<<blocks_bp, threads, smem_grad, st>>>(
                impl_->d2_bp_data + static_cast<size_t>(c) * bp_elems,
                impl_->d2_bp_weight + static_cast<size_t>(c) * bp_elems,
                impl_->d2_bp_data + static_cast<size_t>(ch) * bp_elems,
                impl_->d2_bp_weight + static_cast<size_t>(ch) * bp_elems,
                impl_->d2_Igrad1 + static_cast<size_t>(c) * ig_elems,
                impl_->d2_Igrad1 + static_cast<size_t>(ch) * ig_elems,
                impl_->d2_Igrad2_re + static_cast<size_t>(c) * ig_elems,
                d_sum_ig1 + 2 * c, d_sum_ig1 + 2 * ch,
                impl_->bp_z, impl_->bp_y, impl_->bp_x, impl_->bp_zinit, impl_->bp_yinit,
                impl_->ig_z, impl_->ig_y, impl_->ig_x, impl_->ig_zinit, impl_->ig_yinit,
                cfg.max_r2, inv_pad, spec_sz,
                d_mom1_noise + static_cast<size_t>(c) * spec_sz,
                d_mom1_cnt + static_cast<size_t>(c) * spec_sz,
                d_avg_grad + c, use_smem_grad);
        }

        // Pull avg_grad and mom1_noise_power to host
        std::vector<double> h_avg_grad(K, 0.0), h_m1_noise(KS, 0.0), h_m1_cnt(KS, 0.0);
        if (cudaMemcpyAsync(h_avg_grad.data(), d_avg_grad, K * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(h_m1_noise.data(), d_mom1_noise, KS * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(h_m1_cnt.data(), d_mom1_cnt, KS * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess)
        {
            cudaGetLastError();
            impl_->releaseTransientScratch(/*release_bp=*/true);
            return false;
        }

        int nr_active = 0;
        for (int c = 0; c < K; c++)
        {
            if (cfg.pdf_class[c] > 0.0) nr_active++;
            if (cfg.pdf_class[c] > 0.0 && out.weight_sums[c] > XMIPP_EQUAL_ACCURACY)
            {
                const double ag = h_avg_grad[c] / static_cast<double>(bp_elems);
                out.avg_class_errors[c] = static_cast<float>(ag * cfg.pdf_class[c]);
                for (int s = 0; s < spec_sz; s++)
                {
                    const size_t idx = static_cast<size_t>(c) * spec_sz + s;
                    if (h_m1_cnt[idx] > 0.0)
                        h_m1_noise[idx] /= h_m1_cnt[idx];
                }
            }
        }

        // 3. Drop/expand class check (exact match to ml_optimiser.cpp:7718-7743)
        if (cfg.allow_drop_expand && nr_active > 0)
        {
            int expand_idx = 0;
            for (int c = 1; c < K; c++)
                if (out.avg_class_errors[c] > out.avg_class_errors[expand_idx])
                    expand_idx = c;
            int drop_idx = -1;
            if (cfg.class_inactivity_threshold > 0.0)
            {
                int min_idx = 0;
                for (int c = 1; c < K; c++)
                    if (cfg.pdf_class[c] < cfg.pdf_class[min_idx])
                        min_idx = c;
                if (cfg.pdf_class[min_idx] < cfg.class_inactivity_threshold / static_cast<float>(nr_active))
                    drop_idx = min_idx;
            }
            if (drop_idx != -1 && expand_idx != -1)
            {
                out.drop_class_idx = drop_idx;
                out.expand_class_idx = expand_idx;
                out.skip_class = drop_idx;
                if (drop_idx != expand_idx)
                {
                    if (cudaMemcpyAsync(impl_->d2_Iref + static_cast<size_t>(drop_idx) * ref_elems,
                                        impl_->d2_Iref + static_cast<size_t>(expand_idx) * ref_elems,
                                        ref_elems * sizeof(double), cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                        cudaMemcpyAsync(impl_->d2_Igrad1 + static_cast<size_t>(drop_idx + K) * ig_elems,
                                        impl_->d2_Igrad1 + static_cast<size_t>(expand_idx + K) * ig_elems,
                                        ig_elems * sizeof(double2), cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                        cudaMemcpyAsync(impl_->d2_Igrad2_re + static_cast<size_t>(drop_idx) * ig_elems,
                                        impl_->d2_Igrad2_re + static_cast<size_t>(expand_idx) * ig_elems,
                                        ig_elems * sizeof(double), cudaMemcpyDeviceToDevice, st) != cudaSuccess)
                    {
                        cudaGetLastError();
                        impl_->releaseTransientScratch(/*release_bp=*/true);
                        return false;
                    }
                }
                k_scaleComplex<<<blocks_ig, threads, 0, st>>>(
                    impl_->d2_Igrad1 + static_cast<size_t>(drop_idx) * ig_elems,
                    impl_->d2_Igrad1 + static_cast<size_t>(expand_idx) * ig_elems,
                    0.9, ig_elems);
            }
        }

        // Filter out skip_class from active_classes for reconstructGrad
        std::vector<int> recon_classes;
        recon_classes.reserve(active_classes.size());
        for (int c : active_classes)
        {
            if (c != out.skip_class)
            {
                recon_classes.push_back(c);
                out.class_updated[c] = 1;
            }
        }

        // 4. Batched 2D reconstructGrad on GPU
        if (!recon_classes.empty())
        {
            const double normfft = (cfg.data_dim == 2)
                ? (cfg.padding_factor * cfg.padding_factor)
                : (cfg.padding_factor * cfg.padding_factor * cfg.ori_size);
            const double inv_normfft = 1.0 / normfft;
            const double combined_scale = normfft / (static_cast<double>(padoridim) * padoridim);

            for (size_t off = 0; off < recon_classes.size(); off += static_cast<size_t>(max_B))
            {
                const int B = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_B), recon_classes.size() - off));
                if (!impl_->ensurePlan2D(padoridim, B, reserve))
                {
                    impl_->releaseTransientScratch(/*release_bp=*/true);
                    return false;
                }

                double *base_m = impl_->d2_trans_tmp;
                double *d_steps = base_m;
                double *d_prev  = d_steps + B;
                double *d_cnt_b = d_prev + static_cast<size_t>(B) * spec_sz;
                double *d_m1n   = d_cnt_b + static_cast<size_t>(B) * spec_sz;
                double *d_fsc_s = d_m1n + static_cast<size_t>(B) * spec_sz;
                double *d_fsc_e = d_fsc_s + static_cast<size_t>(B) * spec_sz;
                double *d_bg    = d_fsc_e + static_cast<size_t>(B) * spec_sz;
                int *d_cids     = reinterpret_cast<int*>(d_bg + 2 * B);

                std::vector<int> h_cids(B);
                std::vector<double> h_steps(B);
                std::vector<double> h_m1n_b(static_cast<size_t>(B) * spec_sz);
                std::vector<double> h_fsc_b(static_cast<size_t>(B) * spec_sz);
                for (int b = 0; b < B; b++)
                {
                    const int c = recon_classes[off + b];
                    h_cids[b] = c;
                    h_steps[b] = cfg.grad_current_stepsize * (1.0 - std::exp(-(3.0 * K + 10.0) * cfg.pdf_class[c]));
                    std::memcpy(&h_m1n_b[static_cast<size_t>(b) * spec_sz], &h_m1_noise[static_cast<size_t>(c) * spec_sz], spec_sz * sizeof(double));
                    std::memcpy(&h_fsc_b[static_cast<size_t>(b) * spec_sz], &cfg.fsc_flat[static_cast<size_t>(c) * spec_sz], spec_sz * sizeof(double));
                }

                if (cudaMemcpyAsync(d_cids, h_cids.data(), B * sizeof(int), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                    cudaMemcpyAsync(d_steps, h_steps.data(), B * sizeof(double), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                    cudaMemcpyAsync(d_m1n, h_m1n_b.data(), static_cast<size_t>(B) * spec_sz * sizeof(double), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                    cudaMemcpyAsync(d_fsc_s, h_fsc_b.data(), static_cast<size_t>(B) * spec_sz * sizeof(double), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                    cudaMemsetAsync(d_prev, 0, static_cast<size_t>(2 * B) * spec_sz * sizeof(double), st) != cudaSuccess ||
                    cudaMemsetAsync(d_bg, 0, static_cast<size_t>(2 * B) * sizeof(double), st) != cudaSuccess ||
                    cudaMemsetAsync(impl_->d2_fft_buf, 0, static_cast<size_t>(B) * fft_img_bytes, st) != cudaSuccess)
                {
                    cudaGetLastError();
                    impl_->releaseTransientScratch(/*release_bp=*/true);
                    return false;
                }

                // Pad + D2Z
                const int blk_pad = static_cast<int>(std::min<size_t>((static_cast<size_t>(B) * ref_elems + threads - 1) / threads, 4096ULL));
                k_pad2DBatched<<<blk_pad, threads, 0, st>>>(
                    impl_->d2_Iref, d_cids, reinterpret_cast<double*>(impl_->d2_fft_buf),
                    B, cfg.ori_size, padoridim, real_pitch, false, false, 0.0);

                if (cufftExecD2Z(impl_->plan2d_d2z, reinterpret_cast<cufftDoubleReal*>(impl_->d2_fft_buf), impl_->d2_fft_buf) != CUFFT_SUCCESS)
                {
                    impl_->releaseTransientScratch(/*release_bp=*/true);
                    return false;
                }

                // Extract centered PPref + prev_power
                dim3 gr_ext(static_cast<unsigned>(std::min<size_t>((bp_elems + threads - 1) / threads, 256ULL)), static_cast<unsigned>(B));
                k_gradExtract2DBatched<<<gr_ext, threads, 0, st>>>(
                    impl_->d2_fft_buf, impl_->d2_ppref_buf, d_prev, d_cnt_b,
                    B, padoridim, impl_->bp_pad_size, cfg.max_r2, combined_scale, inv_pad, spec_sz);

                // Compute fsc_est on GPU
                const int blk_fsc = (B * spec_sz + threads - 1) / threads;
                k_computeFscEstBatched<<<blk_fsc, threads, 0, st>>>(d_prev, d_cnt_b, d_m1n, d_fsc_s, d_fsc_e, B, spec_sz, cfg.tau2_fudge);

                // Gradient update + decenter + window + CenterFFTbySign
                const int in_x = impl_->bp_pad_size / 2 + 1;
                if (out_x > in_x)
                {
                    if (cudaMemsetAsync(impl_->d2_fft_buf, 0, static_cast<size_t>(B) * fft_img_bytes, st) != cudaSuccess)
                    {
                        cudaGetLastError();
                        impl_->releaseTransientScratch(/*release_bp=*/true);
                        return false;
                    }
                }
                const size_t dec_elems = (out_x > in_x) ? bp_elems : (static_cast<size_t>(padoridim) * out_x);
                dim3 gr_dec(static_cast<unsigned>(std::min<size_t>((dec_elems + threads - 1) / threads, 256ULL)), static_cast<unsigned>(B));
                k_gradUpdateAndDecenter2DBatched<<<gr_dec, threads, 0, st>>>(
                    impl_->d2_ppref_buf, impl_->d2_bp_data, d_cids, d_steps, d_fsc_e, impl_->d2_fft_buf,
                    B, impl_->bp_pad_size, padoridim, cfg.max_r2, inv_pad, spec_sz);

                // Z2D
                if (cufftExecZ2D(impl_->plan2d_z2d, impl_->d2_fft_buf, reinterpret_cast<cufftDoubleReal*>(impl_->d2_fft_buf)) != CUFFT_SUCCESS)
                {
                    impl_->releaseTransientScratch(/*release_bp=*/true);
                    return false;
                }

                // softMaskOutsideMap (cosine_width = 3.0) + window + 1/normfft -> d2_Iref
                dim3 gr_win(static_cast<unsigned>(std::min<size_t>((ref_elems + threads - 1) / threads, 256ULL)), static_cast<unsigned>(B));
                k_softMaskBgReduce2D<<<gr_win, threads, 0, st>>>(
                    reinterpret_cast<const double*>(impl_->d2_fft_buf), B, padoridim, real_pitch, cfg.ori_size, inv_normfft, 3.0, d_bg);
                k_windowSoftMask2D<<<gr_win, threads, 0, st>>>(
                    reinterpret_cast<const double*>(impl_->d2_fft_buf), impl_->d2_Iref, d_cids, d_bg,
                    B, padoridim, real_pitch, cfg.ori_size, inv_normfft, 3.0);
            }
        }

        // 5. centerClasses on GPU
        if (cfg.do_center_classes)
        {
            if (cudaMemsetAsync(d_com_accum, 0, static_cast<size_t>(4 * K) * sizeof(double), st) != cudaSuccess)
            {
                cudaGetLastError();
                impl_->releaseTransientScratch(/*release_bp=*/true);
                return false;
            }
            const int blk_ref = static_cast<int>(std::min<size_t>((ref_elems + threads - 1) / threads, 256ULL));
            for (int c = 0; c < K; c++)
            {
                k_centerOfMass<<<blk_ref, threads, 0, st>>>(
                    impl_->d2_Iref + static_cast<size_t>(c) * ref_elems, 1, cfg.ori_size, cfg.ori_size, d_com_accum + 4 * c);
            }
            std::vector<double> h_com(4 * K, 0.0);
            if (cudaMemcpyAsync(h_com.data(), d_com_accum, static_cast<size_t>(4 * K) * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess)
            {
                cudaGetLastError();
                impl_->releaseTransientScratch(/*release_bp=*/true);
                return false;
            }

            const double min_shift = std::max(0.01 * cfg.particle_diameter / cfg.pixel_size, 2.0);
            const double oridim_shift = static_cast<double>(cfg.ori_size) * cfg.padding_factor;
            for (int c = 0; c < K; c++)
            {
                const double mass = h_com[4 * c + 3];
                double cx = (mass != 0.0) ? (h_com[4 * c + 0] / mass) : 0.0;
                double cy = (mass != 0.0) ? (h_com[4 * c + 1] / mass) : 0.0;
                const double mod = std::sqrt(cx * cx + cy * cy);
                if (mod > cfg.offset_range_pix && mod > 0.0)
                {
                    cx *= cfg.offset_range_pix / mod;
                    cy *= cfg.offset_range_pix / mod;
                }
                cx = -cx; cy = -cy;
                const double mod2 = std::sqrt(cx * cx + cy * cy);
                if (mod2 < min_shift) continue;

                double *ref_c = impl_->d2_Iref + static_cast<size_t>(c) * ref_elems;
                k_translateLinear<<<blk_ref, threads, 0, st>>>(ref_c, impl_->d2_trans_tmp, 1, cfg.ori_size, cfg.ori_size, cx, cy, 0.0);
                if (cudaMemcpyAsync(ref_c, impl_->d2_trans_tmp, ref_elems * sizeof(double), cudaMemcpyDeviceToDevice, st) != cudaSuccess)
                {
                    cudaGetLastError();
                    impl_->releaseTransientScratch(/*release_bp=*/true);
                    return false;
                }

                const double xs = cx / (-oridim_shift);
                const double ys = cy / (-oridim_shift);
                if (std::fabs(xs) >= XMIPP_EQUAL_ACCURACY || std::fabs(ys) >= XMIPP_EQUAL_ACCURACY)
                {
                    k_shiftContinuousFT<<<blocks_ig, threads, 0, st>>>(
                        impl_->d2_Igrad1 + static_cast<size_t>(c) * ig_elems, 1, impl_->ig_y, impl_->ig_x, xs, ys, 0.0);
                    if (cfg.stock_parity_center)
                    {
                        if (cudaMemcpyAsync(impl_->d2_Igrad1 + static_cast<size_t>(c + K) * ig_elems,
                                            impl_->d2_Igrad1 + static_cast<size_t>(c) * ig_elems,
                                            ig_elems * sizeof(double2), cudaMemcpyDeviceToDevice, st) != cudaSuccess)
                        {
                            cudaGetLastError();
                            impl_->releaseTransientScratch(/*release_bp=*/true);
                            return false;
                        }
                    }
                    else
                    {
                        k_shiftContinuousFT<<<blocks_ig, threads, 0, st>>>(
                            impl_->d2_Igrad1 + static_cast<size_t>(c + K) * ig_elems, 1, impl_->ig_y, impl_->ig_x, xs, ys, 0.0);
                    }
                }
            }
        }

        // 6. solventFlatten on GPU
        if (cfg.do_solvent_flatten)
        {
            const int blk_ref = static_cast<int>(std::min<size_t>((ref_elems + threads - 1) / threads, 256ULL));
            if (cfg.h_ext_solvent_mask != nullptr)
            {
                for (int c = 0; c < K; c++)
                    k_solventFlattenMask<<<blk_ref, threads, 0, st>>>(
                        impl_->d2_Iref + static_cast<size_t>(c) * ref_elems, impl_->d2_ext_mask, ref_elems);
            }
            else
            {
                const double radius = cfg.particle_diameter / (2.0 * cfg.pixel_size);
                for (int c = 0; c < K; c++)
                    k_solventFlattenSpherical<<<blk_ref, threads, 0, st>>>(
                        impl_->d2_Iref + static_cast<size_t>(c) * ref_elems, 1, cfg.ori_size, cfg.ori_size, radius, cfg.width_mask_edge);
            }
        }

        if (cudaStreamSynchronize(st) != cudaSuccess)
        {
            cudaGetLastError();
            impl_->releaseTransientScratch(/*release_bp=*/true);
            return false;
        }
        impl_->dirty_host = true;
        impl_->has_ingested_bp = false;
        if (cfg.max_r2 > impl_->max_r2_seen) impl_->max_r2_seen = cfg.max_r2;
        if (!impl_->shouldKeepScratch2D(dev0, reserve, /*require_mgpu_opt=*/true))
            impl_->releaseTransientScratch(/*release_bp=*/true);
        else
            impl_->trimTightPeerBufs2D(reserve);
        return true;
    }

    // ---------------------- 3D MULTI-GPU GPU-RESIDENT M-STEP ----------------------
    else
    {
        const int n_devs = static_cast<int>(impl_->gpu_devices.size());
        const size_t reserve = impl_->scratchReserve(cfg.min_free_bytes);
        std::vector<std::vector<double>> h_m1_noise_cls(K, std::vector<double>(spec_sz, 0.0));
        std::atomic<bool> any_err{false};

        const int out_x_3d = cfg.padoridim / 2 + 1;
        const size_t pad_c_elems_3d = static_cast<size_t>(cfg.padoridim) * static_cast<size_t>(cfg.padoridim) * static_cast<size_t>(out_x_3d);
        const size_t buf_bytes_3d = pad_c_elems_3d * sizeof(cufftDoubleComplex);
        const size_t ppref_bytes_3d = bp_elems * sizeof(cufftDoubleComplex);
        const size_t small_bytes_3d = static_cast<size_t>(3 * spec_sz + 4) * sizeof(double);

        // Phase A0 (alloc-only across all n_devs, 100% read-only on d_bp_*/Igrad/Iref):
        //   Pre-allocate ALL downstream scratch (d_misc, d_trans_tmp, d_ext_mask, Dev3DCache plans+buffers).
        //   If anything fails in Phase A0, *out_gpu_mutated remains false and cr.d_bp_* remain 100% untouched for host fallback!
        #pragma omp parallel for schedule(static, 1) num_threads(n_devs)
        for (int d = 0; d < n_devs; d++)
        {
            if (any_err.load()) continue;
            auto &dh = impl_->dev3d[d];
            ScopedDevice g(dh.dev_id);
            if (!g.ok) { any_err.store(true); continue; }
            cudaStream_t st = dh.st;

            // Misc buffer layout per device:
            //   d_wsum[1], d_avg_grad[1], d_sum_all[4*K],
            //   d_ssnr_sig[S], d_ssnr_dvp[S], d_ssnr_cov[S], d_ssnr_cnt[S],
            //   d_invtau2[S], d_mom1_noise[S], d_mom1_cnt[S], d_tau2zero[S bytes]
            const size_t misc_doubles = static_cast<size_t>(8 * spec_sz + 4 * K + 16);
            if (!Impl::growBuf(dh.d_misc, dh.cap_misc, misc_doubles * sizeof(double), reserve))
            { any_err.store(true); continue; }
            if (cfg.do_center_classes &&
                !Impl::growBuf(dh.d_trans_tmp, dh.cap_trans_tmp, ref_elems * sizeof(double), reserve))
            { any_err.store(true); continue; }
            if (cfg.do_solvent_flatten && cfg.h_ext_solvent_mask != nullptr)
            {
                if (!dh.d_ext_mask || dh.ext_mask_hash != cfg.ext_mask_hash)
                {
                    if (!dh.d_ext_mask)
                    {
                        size_t mfree = 0, mtot = 0;
                        if (cudaMemGetInfo(&mfree, &mtot) != cudaSuccess || mfree < ref_elems * sizeof(double) + reserve ||
                            cudaMalloc(&dh.d_ext_mask, ref_elems * sizeof(double)) != cudaSuccess)
                        { cudaGetLastError(); any_err.store(true); continue; }
                    }
                    if (cudaMemcpyAsync(dh.d_ext_mask, cfg.h_ext_solvent_mask, ref_elems * sizeof(double), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                        cudaStreamSynchronize(st) != cudaSuccess)
                    { cudaGetLastError(); any_err.store(true); continue; }
                    dh.ext_mask_hash = cfg.ext_mask_hash;
                }
            }

            // Pre-validate 3D cuFFT plans & scratch on this device BEFORE mutating d_bp_*/Igrad/Iref
            {
                Dev3DCache *cache = getDev3DCacheRegistry().get(dh.dev_id);
                std::lock_guard<std::mutex> clk(cache->mu);
                if (!cache->ensurePlans(cfg.padoridim))
                { any_err.store(true); continue; }
                const size_t work_bytes_3d = std::max(cache->ws_d2z, cache->ws_z2d);
                if (!Dev3DCache::ensureBuf(cache->d_buf, cache->cap_buf, buf_bytes_3d, reserve) ||
                    !Dev3DCache::ensureBuf(cache->d_work, cache->cap_work, work_bytes_3d, reserve) ||
                    !Dev3DCache::ensureBuf(cache->d_ppref, cache->cap_ppref, ppref_bytes_3d, reserve) ||
                    !Dev3DCache::ensureBuf(cache->d_small, cache->cap_small, small_bytes_3d, reserve))
                {
                    cache->releaseScratchOnly();
                    any_err.store(true);
                    continue;
                }
            }
        }
        if (any_err.load())
        {
            impl_->releaseTransientScratch(/*release_bp=*/false);
            return false;
        }

        // ---- Mutation point: non-idempotent enforceHermitianSymmetry & Igrad/Iref updates begin here ----
        if (out_gpu_mutated)
            *out_gpu_mutated = true;

        // Phase A1 (parallel across devices): enforceHermitianSymmetry + weightSumAndSSNR + sumComplexArray + SSNR
        #pragma omp parallel for schedule(static, 1) num_threads(n_devs)
        for (int d = 0; d < n_devs; d++)
        {
            if (any_err.load()) continue;
            auto &dh = impl_->dev3d[d];
            ScopedDevice g(dh.dev_id);
            if (!g.ok) { any_err.store(true); continue; }
            cudaStream_t st = dh.st;

            double *d_wsum       = dh.d_misc;
            double *d_avg_grad   = d_wsum + 1;
            double *d_sum_all    = d_avg_grad + 1;
            double *d_ssnr_sig   = d_sum_all + 4 * K;
            double *d_ssnr_dvp   = d_ssnr_sig + spec_sz;
            double *d_ssnr_cov   = d_ssnr_dvp + spec_sz;
            double *d_ssnr_cnt   = d_ssnr_cov + spec_sz;
            double *d_invtau2    = d_ssnr_cnt + spec_sz;
            double *d_mom1_noise = d_invtau2 + spec_sz;
            double *d_mom1_cnt   = d_mom1_noise + spec_sz;
            uint8_t *d_tau2zero  = reinterpret_cast<uint8_t*>(d_mom1_cnt + spec_sz);

            const int blocks_herm = static_cast<int>(std::min<size_t>((static_cast<size_t>(impl_->bp_z) * (impl_->bp_y / 2 + 1) + threads - 1) / threads, 512ULL));
            const int blocks_bp = static_cast<int>(std::min<size_t>((bp_elems + threads - 1) / threads, 512ULL));
            const int blocks_ig = static_cast<int>(std::min<size_t>((ig_elems + threads - 1) / threads, 512ULL));
            const bool use_smem_ssnr = (spec_sz <= 512);
            const size_t smem_ssnr = use_smem_ssnr ? (4ULL * spec_sz * sizeof(double)) : 0ULL;

            if (cudaMemsetAsync(d_sum_all, 0, static_cast<size_t>(4 * K) * sizeof(double), st) != cudaSuccess)
            { cudaGetLastError(); any_err.store(true); continue; }

            for (int c = d; c < K; c += n_devs)
            {
                if (any_err.load()) break;
                if (cfg.pdf_class[c] <= 0.0) continue;
                auto &cr = impl_->cls3d[c];

                if (cudaMemsetAsync(d_wsum, 0, 2 * sizeof(double), st) != cudaSuccess ||
                    cudaMemsetAsync(d_ssnr_sig, 0, static_cast<size_t>(4 * spec_sz) * sizeof(double), st) != cudaSuccess ||
                    cudaMemcpyAsync(d_invtau2, &h_invtau2[static_cast<size_t>(c) * spec_sz], spec_sz * sizeof(double), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                    cudaMemcpyAsync(d_tau2zero, &h_tau2zero[static_cast<size_t>(c) * spec_sz], spec_sz * sizeof(uint8_t), cudaMemcpyHostToDevice, st) != cudaSuccess)
                { cudaGetLastError(); any_err.store(true); break; }

                k_enforceHermitianSymmetry<<<blocks_herm, threads, 0, st>>>(
                    cr.d_bp_d1, cr.d_bp_w1, impl_->bp_z, impl_->bp_y, impl_->bp_x, impl_->bp_zinit, impl_->bp_yinit);
                k_enforceHermitianSymmetry<<<blocks_herm, threads, 0, st>>>(
                    cr.d_bp_d2, cr.d_bp_w2, impl_->bp_z, impl_->bp_y, impl_->bp_x, impl_->bp_zinit, impl_->bp_yinit);

                k_weightSumAndSSNR<<<blocks_bp, threads, smem_ssnr, st>>>(
                    cr.d_bp_w1, impl_->bp_z, impl_->bp_y, impl_->bp_x, impl_->bp_zinit, impl_->bp_yinit,
                    cfg.max_r2, inv_pad, oversamp_corr, spec_sz,
                    d_invtau2, d_tau2zero, d_wsum, d_ssnr_sig, d_ssnr_dvp, d_ssnr_cov, d_ssnr_cnt, use_smem_ssnr);

                k_sumComplexArray<<<blocks_ig, threads, 0, st>>>(cr.d_Igrad1_h1, ig_elems, d_sum_all + 4 * c);
                k_sumComplexArray<<<blocks_ig, threads, 0, st>>>(cr.d_Igrad1_h2, ig_elems, d_sum_all + 4 * c + 2);

                double h_ws = 0.0;
                std::vector<double> h_sig(spec_sz), h_dvp(spec_sz), h_cov(spec_sz), h_cnt(spec_sz);
                if (cudaMemcpyAsync(&h_ws, d_wsum, sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                    cudaMemcpyAsync(h_sig.data(), d_ssnr_sig, spec_sz * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                    cudaMemcpyAsync(h_dvp.data(), d_ssnr_dvp, spec_sz * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                    cudaMemcpyAsync(h_cov.data(), d_ssnr_cov, spec_sz * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                    cudaMemcpyAsync(h_cnt.data(), d_ssnr_cnt, spec_sz * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                    cudaStreamSynchronize(st) != cudaSuccess)
                { cudaGetLastError(); any_err.store(true); break; }

                out.weight_sums[c] = h_ws;
                if (h_ws <= XMIPP_EQUAL_ACCURACY) continue;

                const size_t off = static_cast<size_t>(c) * spec_sz;
                for (int s = 0; s < spec_sz; s++)
                {
                    if (h_sig[s] > 1e-20) out.sigma2_flat[off + s] = h_cnt[s] / h_sig[s];
                    else if (h_sig[s] == 0.0) out.sigma2_flat[off + s] = 0.0;
                    else { any_err.store(true); break; }
                    if (s > cfg.r_max) out.data_vs_prior_flat[off + s] = 0.0;
                    else if (h_cnt[s] < 0.001) out.data_vs_prior_flat[off + s] = 999.0;
                    else out.data_vs_prior_flat[off + s] = h_dvp[s] / h_cnt[s];
                    out.fourier_coverage_flat[off + s] = (h_cnt[s] > 0.0) ? (h_cov[s] / h_cnt[s]) : 0.0;
                }
            }
            if (!any_err.load() && cudaStreamSynchronize(st) != cudaSuccess)
            {
                cudaGetLastError();
                any_err.store(true);
            }
        }
        if (any_err.load())
        {
            impl_->releaseTransientScratch(/*release_bp=*/true);
            return false;
        }

        // Phase A2 (parallel across devices): fused grad step + avg_grad + mom1_noise
        #pragma omp parallel for schedule(static, 1) num_threads(n_devs)
        for (int d = 0; d < n_devs; d++)
        {
            if (any_err.load()) continue;
            auto &dh = impl_->dev3d[d];
            ScopedDevice g(dh.dev_id);
            if (!g.ok) { any_err.store(true); continue; }
            cudaStream_t st = dh.st;

            double *d_wsum       = dh.d_misc;
            double *d_avg_grad   = d_wsum + 1;
            double *d_sum_all    = d_avg_grad + 1;
            double *d_ssnr_sig   = d_sum_all + 4 * K;
            double *d_invtau2    = d_ssnr_sig + 4 * spec_sz;
            double *d_mom1_noise = d_invtau2 + spec_sz;
            double *d_mom1_cnt   = d_mom1_noise + spec_sz;

            const int blocks_bp = static_cast<int>(std::min<size_t>((bp_elems + threads - 1) / threads, 512ULL));
            const bool use_smem_grad = (spec_sz <= 1024);
            const size_t smem_grad = use_smem_grad ? (2ULL * spec_sz * sizeof(double)) : 0ULL;

            for (int c = d; c < K; c += n_devs)
            {
                if (any_err.load()) break;
                if (cfg.pdf_class[c] <= 0.0 || out.weight_sums[c] <= XMIPP_EQUAL_ACCURACY) continue;
                auto &cr = impl_->cls3d[c];

                if (cudaMemsetAsync(d_avg_grad, 0, sizeof(double), st) != cudaSuccess ||
                    cudaMemsetAsync(d_mom1_noise, 0, static_cast<size_t>(2 * spec_sz) * sizeof(double), st) != cudaSuccess)
                { cudaGetLastError(); any_err.store(true); break; }

                k_fusedVdamGradStep<<<blocks_bp, threads, smem_grad, st>>>(
                    cr.d_bp_d1, cr.d_bp_w1, cr.d_bp_d2, cr.d_bp_w2,
                    cr.d_Igrad1_h1, cr.d_Igrad1_h2, cr.d_Igrad2_re,
                    d_sum_all + 4 * c, d_sum_all + 4 * c + 2,
                    impl_->bp_z, impl_->bp_y, impl_->bp_x, impl_->bp_zinit, impl_->bp_yinit,
                    impl_->ig_z, impl_->ig_y, impl_->ig_x, impl_->ig_zinit, impl_->ig_yinit,
                    cfg.max_r2, inv_pad, spec_sz,
                    d_mom1_noise, d_mom1_cnt, d_avg_grad, use_smem_grad);

                double h_ag = 0.0;
                std::vector<double> h_mn(spec_sz), h_mc(spec_sz);
                if (cudaMemcpyAsync(&h_ag, d_avg_grad, sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                    cudaMemcpyAsync(h_mn.data(), d_mom1_noise, spec_sz * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                    cudaMemcpyAsync(h_mc.data(), d_mom1_cnt, spec_sz * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                    cudaStreamSynchronize(st) != cudaSuccess)
                { cudaGetLastError(); any_err.store(true); break; }

                out.avg_class_errors[c] = static_cast<float>((h_ag / static_cast<double>(bp_elems)) * cfg.pdf_class[c]);
                for (int s = 0; s < spec_sz; s++)
                    h_m1_noise_cls[c][s] = (h_mc[s] > 0.0) ? (h_mn[s] / h_mc[s]) : 0.0;
            }
        }
        if (any_err.load())
        {
            impl_->releaseTransientScratch(/*release_bp=*/true);
            return false;
        }

        // Drop/expand check across classes
        int nr_active = 0;
        for (int c = 0; c < K; c++) if (cfg.pdf_class[c] > 0.0) nr_active++;
        if (cfg.allow_drop_expand && nr_active > 0)
        {
            int expand_idx = 0;
            for (int c = 1; c < K; c++)
                if (out.avg_class_errors[c] > out.avg_class_errors[expand_idx])
                    expand_idx = c;
            int drop_idx = -1;
            if (cfg.class_inactivity_threshold > 0.0)
            {
                int min_idx = 0;
                for (int c = 1; c < K; c++)
                    if (cfg.pdf_class[c] < cfg.pdf_class[min_idx])
                        min_idx = c;
                if (cfg.pdf_class[min_idx] < cfg.class_inactivity_threshold / static_cast<float>(nr_active))
                    drop_idx = min_idx;
            }
            if (drop_idx != -1 && expand_idx != -1)
            {
                out.drop_class_idx = drop_idx;
                out.expand_class_idx = expand_idx;
                out.skip_class = drop_idx;
                auto &cd = impl_->cls3d[drop_idx];
                auto &ce = impl_->cls3d[expand_idx];
                auto &dhd = impl_->dev3d[cd.owner_idx];
                if (drop_idx != expand_idx)
                {
                    if (!copyLinearPeer(cd.dev_id, cd.d_Iref, ce.dev_id, ce.d_Iref, ref_elems * sizeof(double), dhd.st) ||
                        !copyLinearPeer(cd.dev_id, cd.d_Igrad1_h1, ce.dev_id, ce.d_Igrad1_h1, ig_elems * sizeof(double2), dhd.st) ||
                        !copyLinearPeer(cd.dev_id, cd.d_Igrad1_h2, ce.dev_id, ce.d_Igrad1_h2, ig_elems * sizeof(double2), dhd.st) ||
                        !copyLinearPeer(cd.dev_id, cd.d_Igrad2_re, ce.dev_id, ce.d_Igrad2_re, ig_elems * sizeof(double), dhd.st))
                    {
                        impl_->releaseTransientScratch(/*release_bp=*/true);
                        return false;
                    }
                }
                ScopedDevice g(cd.dev_id);
                if (!g.ok)
                {
                    impl_->releaseTransientScratch(/*release_bp=*/true);
                    return false;
                }
                const int blocks_ig = static_cast<int>(std::min<size_t>((ig_elems + threads - 1) / threads, 512ULL));
                k_scaleComplex<<<blocks_ig, threads, 0, dhd.st>>>(cd.d_Igrad1_h1, cd.d_Igrad1_h1, 0.9, ig_elems);
                if (cudaStreamSynchronize(dhd.st) != cudaSuccess)
                {
                    cudaGetLastError();
                    impl_->releaseTransientScratch(/*release_bp=*/true);
                    return false;
                }
            }
        }

        // Phase B (parallel across devices): 3D reconstructGrad + centerClasses + solventFlatten
        const double normfft = (cfg.data_dim == 3)
            ? (cfg.padding_factor * cfg.padding_factor * cfg.padding_factor)
            : (cfg.padding_factor * cfg.padding_factor * cfg.padding_factor * cfg.ori_size);
        const double min_shift = std::max(0.01 * cfg.particle_diameter / cfg.pixel_size, 2.0);
        const double oridim_shift = static_cast<double>(cfg.ori_size) * cfg.padding_factor;

        #pragma omp parallel for schedule(static, 1) num_threads(n_devs)
        for (int d = 0; d < n_devs; d++)
        {
            if (any_err.load()) continue;
            auto &dh = impl_->dev3d[d];
            ScopedDevice g(dh.dev_id);
            if (!g.ok) { any_err.store(true); continue; }

            Dev3DCache *cache = getDev3DCacheRegistry().get(dh.dev_id);
            std::lock_guard<std::mutex> clk(cache->mu);
            if (!cache->ensureStream()) { any_err.store(true); continue; }

            const int blk_vol = static_cast<int>(std::min<size_t>((ref_elems + threads - 1) / threads, 1024ULL));
            const int blk_ig  = static_cast<int>(std::min<size_t>((ig_elems + threads - 1) / threads, 1024ULL));

            for (int c = d; c < K; c += n_devs)
            {
                if (any_err.load()) break;
                auto &cr = impl_->cls3d[c];
                // 4. reconstructGrad
                if (c != out.skip_class && cfg.pdf_class[c] > 0.0 && out.weight_sums[c] > XMIPP_EQUAL_ACCURACY)
                {
                    const double step_c = cfg.grad_current_stepsize * (1.0 - std::exp(-(3.0 * K + 10.0) * cfg.pdf_class[c]));
                    if (!runGrad3DCoreOnDevice(
                            *cache, cr.d_Iref, cr.d_bp_d1, cr.d_Iref,
                            cfg.ori_size, impl_->bp_pad_size, cfg.padoridim,
                            cfg.padding_factor, normfft, cfg.max_r2,
                            step_c, cfg.tau2_fudge, false,
                            &cfg.fsc_flat[static_cast<size_t>(c) * spec_sz], spec_sz,
                            h_m1_noise_cls[c].data(), spec_sz, reserve))
                    {
                        cudaGetLastError();
                        any_err.store(true);
                        break;
                    }
                    out.class_updated[c] = 1;
                }

                // 5. centerClasses
                if (cfg.do_center_classes)
                {
                    double *d_com = dh.d_misc;
                    if (cudaMemsetAsync(d_com, 0, 4 * sizeof(double), cache->stream) != cudaSuccess)
                    { cudaGetLastError(); any_err.store(true); break; }
                    k_centerOfMass<<<blk_vol, threads, 0, cache->stream>>>(cr.d_Iref, cfg.ori_size, cfg.ori_size, cfg.ori_size, d_com);
                    double h_com[4] = {0, 0, 0, 0};
                    if (cudaMemcpyAsync(h_com, d_com, 4 * sizeof(double), cudaMemcpyDeviceToHost, cache->stream) != cudaSuccess ||
                        cudaStreamSynchronize(cache->stream) != cudaSuccess)
                    { cudaGetLastError(); any_err.store(true); break; }

                    const double mass = h_com[3];
                    double cx = (mass != 0.0) ? (h_com[0] / mass) : 0.0;
                    double cy = (mass != 0.0) ? (h_com[1] / mass) : 0.0;
                    double cz = (mass != 0.0) ? (h_com[2] / mass) : 0.0;
                    const double mod = std::sqrt(cx * cx + cy * cy + cz * cz);
                    if (mod > cfg.offset_range_pix && mod > 0.0)
                    {
                        cx *= cfg.offset_range_pix / mod;
                        cy *= cfg.offset_range_pix / mod;
                        cz *= cfg.offset_range_pix / mod;
                    }
                    cx = -cx; cy = -cy; cz = -cz;
                    const double mod2 = std::sqrt(cx * cx + cy * cy + cz * cz);
                    if (mod2 >= min_shift)
                    {
                        k_translateLinear<<<blk_vol, threads, 0, cache->stream>>>(
                            cr.d_Iref, dh.d_trans_tmp, cfg.ori_size, cfg.ori_size, cfg.ori_size, cx, cy, cz);
                        if (cudaMemcpyAsync(cr.d_Iref, dh.d_trans_tmp, ref_elems * sizeof(double), cudaMemcpyDeviceToDevice, cache->stream) != cudaSuccess)
                        { cudaGetLastError(); any_err.store(true); break; }

                        const double xs = cx / (-oridim_shift);
                        const double ys = cy / (-oridim_shift);
                        const double zs = cz / (-oridim_shift);
                        if (std::fabs(xs) >= XMIPP_EQUAL_ACCURACY || std::fabs(ys) >= XMIPP_EQUAL_ACCURACY || std::fabs(zs) >= XMIPP_EQUAL_ACCURACY)
                        {
                            k_shiftContinuousFT<<<blk_ig, threads, 0, cache->stream>>>(
                                cr.d_Igrad1_h1, impl_->ig_z, impl_->ig_y, impl_->ig_x, xs, ys, zs);
                            if (cfg.stock_parity_center)
                            {
                                if (cudaMemcpyAsync(cr.d_Igrad1_h2, cr.d_Igrad1_h1, ig_elems * sizeof(double2), cudaMemcpyDeviceToDevice, cache->stream) != cudaSuccess)
                                { cudaGetLastError(); any_err.store(true); break; }
                            }
                            else
                            {
                                k_shiftContinuousFT<<<blk_ig, threads, 0, cache->stream>>>(
                                    cr.d_Igrad1_h2, impl_->ig_z, impl_->ig_y, impl_->ig_x, xs, ys, zs);
                            }
                        }
                    }
                }

                // 6. solventFlatten
                if (cfg.do_solvent_flatten)
                {
                    if (cfg.h_ext_solvent_mask != nullptr)
                    {
                        k_solventFlattenMask<<<blk_vol, threads, 0, cache->stream>>>(cr.d_Iref, dh.d_ext_mask, ref_elems);
                    }
                    else
                    {
                        const double radius = cfg.particle_diameter / (2.0 * cfg.pixel_size);
                        k_solventFlattenSpherical<<<blk_vol, threads, 0, cache->stream>>>(
                            cr.d_Iref, cfg.ori_size, cfg.ori_size, cfg.ori_size, radius, cfg.width_mask_edge);
                    }
                }
            }

            if (!any_err.load() && cudaStreamSynchronize(cache->stream) != cudaSuccess)
            {
                cudaGetLastError();
                any_err.store(true);
            }
        }

        impl_->releaseTransientScratch(/*release_bp=*/true);
        if (any_err.load()) return false;
        impl_->dirty_host = true;
        impl_->has_ingested_bp = false;
        if (cfg.max_r2 > impl_->max_r2_seen) impl_->max_r2_seen = cfg.max_r2;
        return true;
    }
}

// ---------------------- Stage 3: GPU-Resident Projector Compute + Direct Upload ----------------------

bool VdamGpuState::computeAndUploadProjectors2D(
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
    size_t min_free_bytes)
{
    (void)current_size;
    if (!impl_->active || impl_->ref_dim != 2 || dst_bundles.empty())
        return false;

    const int K = impl_->nr_classes;
    const int dev0 = impl_->gpu_devices[0];
    const int in_x = pad_size / 2 + 1;
    const int out_x = padoridim / 2 + 1;
    const int real_pitch = 2 * out_x;
    const int spec_sz = impl_->ori_size / 2 + 1;
    const size_t ref_elems = static_cast<size_t>(impl_->ori_size) * impl_->ori_size;
    const size_t out_elems = static_cast<size_t>(pad_size) * in_x;

    for (const auto &db : dst_bundles)
    {
        if ((int)db.tex2d_ptrs.size() != K || (int)db.tex2d_pitches.size() != K ||
            db.xdim != in_x || db.ydim != pad_size)
            return false;
    }

    ScopedDevice g0(dev0);
    if (!g0.ok) return false;
    cudaStream_t st = impl_->st2d;
    const size_t reserve = impl_->scratchReserve(min_free_bytes);

    struct TransientScratchGuard {
        VdamGpuState::Impl *im;
        int dev0_id;
        size_t reserve_b;
        bool succeeded = false;
        ~TransientScratchGuard() {
            // Keep 2D transient scratch alive across VDAM iterations only when VRAM headroom is ample
            // on dev0 (and release peer buffers independently on tight-VRAM heterogeneous peers).
            if (succeeded && im->shouldKeepScratch2D(dev0_id, reserve_b, /*require_mgpu_opt=*/false))
                im->trimTightPeerBufs2D(reserve_b);
            else
                im->releaseTransientScratch(/*release_bp=*/true);
        }
    } scratch_guard{impl_, dev0, reserve, false};

    const size_t fft_img_bytes = static_cast<size_t>(padoridim) * out_x * sizeof(cufftDoubleComplex);
    const int max_B = std::max(1, std::min(32, static_cast<int>((160ULL << 20) / std::max<size_t>(1, fft_img_bytes))));
    const int init_B = std::min(max_B, K);
    const size_t f2_img_bytes = out_elems * sizeof(float2);

    if (!Impl::growBuf(impl_->d2_fft_buf, impl_->cap2_fft_buf, static_cast<size_t>(init_B) * fft_img_bytes, reserve) ||
        !Impl::growBuf(impl_->d2_proj_f2, impl_->cap2_proj_f2, static_cast<size_t>(init_B) * f2_img_bytes, reserve) ||
        !Impl::growBuf(impl_->d2_trans_tmp, impl_->cap2_trans_tmp, (static_cast<size_t>(2 * init_B) * spec_sz + init_B + 8) * sizeof(double), reserve))
        return false;

    if (update_tau2_spectra)
        tau2_flat_out.assign(static_cast<size_t>(K) * spec_sz, 0.0);

    const bool is_nn_grid = (interpolator == 0 && r_min_nn == 0);
    const double inv_norm_grid = 1.0 / (static_cast<double>(impl_->ori_size) * padding_factor);
    const double combined_scale = normfft / (static_cast<double>(padoridim) * padoridim);
    const double inv_pad = 1.0 / padding_factor;
    const int threads = 256;

    // Pinned host staging buffer for multi-GPU 2D broadcast fallback (only allocated if >1 GPU and P2P fails)
    std::vector<float2> h_batch_stage;

    for (int off = 0; off < K; off += max_B)
    {
        const int B = std::min(max_B, K - off);
        if (!impl_->ensurePlan2D(padoridim, B, reserve))
            return false;

        double *d_ps = impl_->d2_trans_tmp;
        double *d_cnt = d_ps + static_cast<size_t>(B) * spec_sz;
        int *d_cids = reinterpret_cast<int*>(d_cnt + static_cast<size_t>(B) * spec_sz);

        std::vector<int> h_cids(B);
        for (int b = 0; b < B; b++) h_cids[b] = off + b;

        if (cudaMemcpyAsync(d_cids, h_cids.data(), B * sizeof(int), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemsetAsync(impl_->d2_fft_buf, 0, static_cast<size_t>(B) * fft_img_bytes, st) != cudaSuccess)
            return false;
        if (update_tau2_spectra &&
            cudaMemsetAsync(d_ps, 0, static_cast<size_t>(2 * B) * spec_sz * sizeof(double), st) != cudaSuccess)
            return false;

        const int blk_pad = static_cast<int>(std::min<size_t>((static_cast<size_t>(B) * ref_elems + threads - 1) / threads, 4096ULL));
        k_pad2DBatched<<<blk_pad, threads, 0, st>>>(
            impl_->d2_Iref, d_cids, reinterpret_cast<double*>(impl_->d2_fft_buf),
            B, impl_->ori_size, padoridim, real_pitch, true, is_nn_grid, inv_norm_grid);

        if (cufftExecD2Z(impl_->plan2d_d2z, reinterpret_cast<cufftDoubleReal*>(impl_->d2_fft_buf), impl_->d2_fft_buf) != CUFFT_SUCCESS)
            return false;

        dim3 gr_ext(static_cast<unsigned>(std::min<size_t>((out_elems + threads - 1) / threads, 256ULL)), static_cast<unsigned>(B));
        k_projExtract2DBatchedToFloat2<<<gr_ext, threads, 0, st>>>(
            impl_->d2_fft_buf, impl_->d2_proj_f2, d_ps, d_cnt,
            B, padoridim, pad_size, max_r2, min_r2, combined_scale, inv_pad, spec_sz, update_tau2_spectra);

        // Copy directly to GPU 0's 2D pitched textures & layered2DArray
        for (const auto &db : dst_bundles)
        {
            if (db.device_id != dev0) continue;
            for (int b = 0; b < B; b++)
            {
                const int c = off + b;
                const float2 *src_f2 = impl_->d2_proj_f2 + static_cast<size_t>(b) * out_elems;
                if (cudaMemcpy2DAsync(db.tex2d_ptrs[c], db.tex2d_pitches[c],
                                      src_f2, static_cast<size_t>(in_x) * sizeof(float2),
                                      static_cast<size_t>(in_x) * sizeof(float2), pad_size,
                                      cudaMemcpyDeviceToDevice, st) != cudaSuccess)
                    return false;
            }
            if (db.layered_array != nullptr)
            {
                cudaMemcpy3DParms cp = {0};
                cp.srcPtr = make_cudaPitchedPtr(const_cast<float2*>(impl_->d2_proj_f2), static_cast<size_t>(in_x) * sizeof(float2),
                                                static_cast<size_t>(in_x), static_cast<size_t>(pad_size));
                cp.dstArray = static_cast<cudaArray_t>(db.layered_array);
                cp.dstPos = make_cudaPos(0, 0, static_cast<size_t>(off));
                cp.extent = make_cudaExtent(static_cast<size_t>(in_x), static_cast<size_t>(pad_size), static_cast<size_t>(B));
                cp.kind = cudaMemcpyDeviceToDevice;
                if (cudaMemcpy3DAsync(&cp, st) != cudaSuccess)
                    return false;
            }
        }

        if (update_tau2_spectra)
        {
            std::vector<double> h_ps(static_cast<size_t>(B) * spec_sz);
            std::vector<double> h_cnt(static_cast<size_t>(B) * spec_sz);
            if (cudaMemcpyAsync(h_ps.data(), d_ps, h_ps.size() * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaMemcpyAsync(h_cnt.data(), d_cnt, h_cnt.size() * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess)
                return false;
            if (cudaStreamSynchronize(st) != cudaSuccess) return false;
            for (int b = 0; b < B; b++)
            {
                const int c = off + b;
                for (int s = 0; s < spec_sz; s++)
                {
                    const size_t idx = static_cast<size_t>(b) * spec_sz + s;
                    tau2_flat_out[static_cast<size_t>(c) * spec_sz + s] = (h_cnt[idx] >= 1.0) ? (h_ps[idx] / h_cnt[idx]) : 0.0;
                }
            }
        }
        else
        {
            if (cudaStreamSynchronize(st) != cudaSuccess) return false;
        }

        // Broadcast this batch of B 2D textures to peer GPUs (dst_bundles with device_id != dev0)
        bool has_peers = false;
        for (const auto &db : dst_bundles)
            if (db.device_id != dev0) { has_peers = true; break; }

        if (has_peers)
        {
            const size_t batch_bytes = static_cast<size_t>(B) * f2_img_bytes;
            const int mgpu_opt = getVdamMgpuOptMode();

            // Determine whether any peer needs a pinned host bounce (non-P2P or legacy mode)
            bool need_host_bounce = (mgpu_opt == 0);
            if (!need_host_bounce)
            {
                for (const auto &db : dst_bundles)
                {
                    if (db.device_id != dev0 && !impl_->canPeer2D(db.device_id, dev0))
                    {
                        need_host_bounce = true;
                        break;
                    }
                }
            }

            PinnedHostStage &stage = getPinnedStage();
            std::unique_lock<std::mutex> slk(stage.mu, std::defer_lock);
            float2 *h_f2 = nullptr;
            auto ensureHostBounce = [&]() -> bool {
                if (h_f2 != nullptr) return true;
                if (!slk.owns_lock()) slk.lock();
                h_f2 = static_cast<float2*>(stage.ensure(batch_bytes));
                if (!h_f2) return false;
                if (getVdamPipeOptMode() > 0 || mgpu_opt > 0)
                {
                    if (cudaMemcpyAsync(h_f2, impl_->d2_proj_f2, batch_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                        cudaStreamSynchronize(st) != cudaSuccess)
                    {
                        cudaGetLastError();
                        return false;
                    }
                }
                else if (cudaMemcpy(h_f2, impl_->d2_proj_f2, batch_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
                {
                    cudaGetLastError();
                    return false;
                }
                return true;
            };
            if (need_host_bounce && !ensureHostBounce())
                return false;

            // RAII sync guard ensures in-flight DMA from h_f2 / d2_proj_f2 is ALWAYS synchronized before slk unlocks!
            struct PeerSyncGuard {
                std::vector<std::pair<int, cudaStream_t> > peers;
                bool synced = false;
                bool syncAll() {
                    if (synced) return true;
                    synced = true;
                    bool all_ok = true;
                    for (const auto &sp : peers)
                    {
                        ScopedDevice gd(sp.first);
                        if (!gd.ok || cudaStreamSynchronize(sp.second) != cudaSuccess)
                        {
                            cudaGetLastError();
                            all_ok = false;
                        }
                    }
                    return all_ok;
                }
                ~PeerSyncGuard() { syncAll(); }
            } peer_guard;
            peer_guard.peers.reserve(dst_bundles.size());

            for (const auto &db : dst_bundles)
            {
                if (db.device_id == dev0) continue;
                cudaStream_t pst = (getVdamPipeOptMode() > 0 || mgpu_opt > 0) ? impl_->getPeerStream2D(db.device_id) : nullptr;
                peer_guard.peers.emplace_back(db.device_id, pst);

                bool fast_fanout_ok = false;
                if (mgpu_opt > 0)
                {
                    auto &pb = impl_->peer_bufs2d[db.device_id];
                    ScopedDevice gd(db.device_id);
                    if (gd.ok && Impl::growBuf(pb.d_proj_f2, pb.cap_proj_f2, batch_bytes, reserve))
                    {
                        bool got_on_peer = false;
                        if (impl_->canPeer2D(db.device_id, dev0))
                        {
                            if (cudaMemcpyPeerAsync(pb.d_proj_f2, db.device_id, impl_->d2_proj_f2, dev0, batch_bytes, pst) == cudaSuccess)
                                got_on_peer = true;
                            else
                            {
                                cudaGetLastError();
                                impl_->disablePeer2D(db.device_id, dev0);
                            }
                        }
                        if (!got_on_peer)
                        {
                            ScopedDevice gback(dev0);
                            if (gback.ok && ensureHostBounce())
                            {
                                ScopedDevice gd2(db.device_id);
                                if (gd2.ok && cudaMemcpyAsync(pb.d_proj_f2, h_f2, batch_bytes, cudaMemcpyHostToDevice, pst) == cudaSuccess)
                                    got_on_peer = true;
                                else
                                    cudaGetLastError();
                            }
                        }
                        if (got_on_peer)
                        {
                            // Single PCIe/P2P transfer done; now fan out ON-DEVICE HBM-to-HBM to tex2d_ptrs & layered_array!
                            bool fan_ok = true;
                            for (int b = 0; b < B; b++)
                            {
                                const int c = off + b;
                                const float2 *src_d = pb.d_proj_f2 + static_cast<size_t>(b) * out_elems;
                                if (cudaMemcpy2DAsync(db.tex2d_ptrs[c], db.tex2d_pitches[c],
                                                      src_d, static_cast<size_t>(in_x) * sizeof(float2),
                                                      static_cast<size_t>(in_x) * sizeof(float2), pad_size,
                                                      cudaMemcpyDeviceToDevice, pst) != cudaSuccess)
                                {
                                    cudaGetLastError();
                                    fan_ok = false;
                                    break;
                                }
                            }
                            if (fan_ok && db.layered_array != nullptr)
                            {
                                cudaMemcpy3DParms cp = {0};
                                cp.srcPtr = make_cudaPitchedPtr(pb.d_proj_f2, static_cast<size_t>(in_x) * sizeof(float2),
                                                                static_cast<size_t>(in_x), static_cast<size_t>(pad_size));
                                cp.dstArray = static_cast<cudaArray_t>(db.layered_array);
                                cp.dstPos = make_cudaPos(0, 0, static_cast<size_t>(off));
                                cp.extent = make_cudaExtent(static_cast<size_t>(in_x), static_cast<size_t>(pad_size), static_cast<size_t>(B));
                                cp.kind = cudaMemcpyDeviceToDevice;
                                if (cudaMemcpy3DAsync(&cp, pst) != cudaSuccess)
                                {
                                    cudaGetLastError();
                                    fan_ok = false;
                                }
                            }
                            if (fan_ok)
                                fast_fanout_ok = true;
                        }
                    }
                }

                if (!fast_fanout_ok)
                {
                    if (!ensureHostBounce()) return false;
                    ScopedDevice gd(db.device_id);
                    if (!gd.ok) return false;
                    for (int b = 0; b < B; b++)
                    {
                        const int c = off + b;
                        const float2 *src_h = h_f2 + static_cast<size_t>(b) * out_elems;
                        if (cudaMemcpy2DAsync(db.tex2d_ptrs[c], db.tex2d_pitches[c],
                                              src_h, static_cast<size_t>(in_x) * sizeof(float2),
                                              static_cast<size_t>(in_x) * sizeof(float2), pad_size,
                                              cudaMemcpyHostToDevice, pst) != cudaSuccess)
                        {
                            cudaGetLastError();
                            return false;
                        }
                    }
                    if (db.layered_array != nullptr)
                    {
                        cudaMemcpy3DParms cp = {0};
                        cp.srcPtr = make_cudaPitchedPtr(h_f2, static_cast<size_t>(in_x) * sizeof(float2),
                                                        static_cast<size_t>(in_x), static_cast<size_t>(pad_size));
                        cp.dstArray = static_cast<cudaArray_t>(db.layered_array);
                        cp.dstPos = make_cudaPos(0, 0, static_cast<size_t>(off));
                        cp.extent = make_cudaExtent(static_cast<size_t>(in_x), static_cast<size_t>(pad_size), static_cast<size_t>(B));
                        cp.kind = cudaMemcpyHostToDevice;
                        if (cudaMemcpy3DAsync(&cp, pst) != cudaSuccess)
                        {
                            cudaGetLastError();
                            return false;
                        }
                    }
                }
            }
            // Pass 2: synchronize all peer streams after overlapping all PCIe/P2P links
            if (!peer_guard.syncAll())
                return false;

            if (mgpu_opt == 2 && off == 0)
            {
                static std::atomic<int> proj_chk(0);
                if (proj_chk.fetch_add(1, std::memory_order_relaxed) < 2)
                {
                    std::vector<float2> h_ref0(out_elems);
                    if (cudaMemcpy(h_ref0.data(), impl_->d2_proj_f2, f2_img_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
                        return false;
                    for (const auto &db : dst_bundles)
                    {
                        if (db.device_id == dev0) continue;
                        std::vector<float2> h_peer0(out_elems);
                        {
                            ScopedDevice gd(db.device_id);
                            if (!gd.ok ||
                                cudaMemcpy2D(h_peer0.data(), static_cast<size_t>(in_x) * sizeof(float2),
                                             db.tex2d_ptrs[0], db.tex2d_pitches[0],
                                             static_cast<size_t>(in_x) * sizeof(float2), pad_size,
                                             cudaMemcpyDeviceToHost) != cudaSuccess)
                                return false;
                        }
                        if (std::memcmp(h_ref0.data(), h_peer0.data(), f2_img_bytes) != 0)
                            REPORT_ERROR("RELION_VDAM_MGPU_OPT=2 self-check FAILED: peer 2D projector broadcast mismatch");
                        std::cout << " [RELION_VDAM_MGPU_OPT=2] PASS 2D projector broadcast (peer dev=" << db.device_id
                                  << ", B=" << B << ", bytes=" << f2_img_bytes << ", bitwise identical)" << std::endl;
                    }
                }
            }
        }
    }

    scratch_guard.succeeded = true;
    return true;
}

bool VdamGpuState::computeAndUploadProjectors3D(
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
    size_t min_free_bytes)
{
    (void)current_size;
    if (!impl_->active || impl_->ref_dim != 3 || dst_bundles.empty())
        return false;

    const int K = impl_->nr_classes;
    const int n_devs = static_cast<int>(impl_->gpu_devices.size());
    const int in_x = pad_size / 2 + 1;
    const int spec_sz = impl_->ori_size / 2 + 1;

    if ((int)dst_bundles.size() != n_devs)
        return false;
    for (int d = 0; d < n_devs; d++)
    {
        if (dst_bundles[d].device_id != impl_->gpu_devices[d] ||
            (int)dst_bundles[d].tex3d_arrays.size() != K ||
            dst_bundles[d].xdim != in_x || dst_bundles[d].ydim != pad_size || dst_bundles[d].zdim != pad_size)
            return false;
    }

    if (update_tau2_spectra)
        tau2_flat_out.assign(static_cast<size_t>(K) * spec_sz, 0.0);

    std::atomic<bool> any_err{false};
    const size_t reserve = impl_->scratchReserve(min_free_bytes);

    // Step 1: Compute each class c directly on its owner GPU into dst_bundles[owner].tex3d_arrays[c] in parallel
    #pragma omp parallel for schedule(static, 1) num_threads(n_devs)
    for (int d = 0; d < n_devs; d++)
    {
        if (any_err.load()) continue;
        const int dev_id = impl_->gpu_devices[d];
        ScopedDevice g(dev_id);
        if (!g.ok) { any_err.store(true); continue; }

        Dev3DCache *cache = getDev3DCacheRegistry().get(dev_id);
        std::lock_guard<std::mutex> clk(cache->mu);

        for (int c = d; c < K; c += n_devs)
        {
            if (any_err.load()) break;
            double *tau_out = update_tau2_spectra ? &tau2_flat_out[static_cast<size_t>(c) * spec_sz] : nullptr;
            if (!runProj3DCoreOnDevice(
                    *cache, impl_->cls3d[c].d_Iref,
                    impl_->ori_size, padoridim, pad_size, padding_factor, normfft,
                    max_r2, min_r2, true, interpolator, r_min_nn,
                    nullptr, 0, 0, 0,
                    tau_out, nullptr, dst_bundles[d].tex3d_arrays[c], reserve))
            {
                any_err.store(true);
                break;
            }
        }
        // Release 3D scratch immediately before E-step while keeping zero-VRAM plan_d2z cached!
        cache->releaseScratchOnly();
    }
    if (any_err.load()) return false;

    // Step 2: Broadcast each class c from owner bundle to all other bundles
    if (n_devs > 1)
    {
        for (int c = 0; c < K; c++)
        {
            const int owner = c % n_devs;
            std::vector<int> dst_devs;
            std::vector<void*> dst_arrs;
            for (int d = 0; d < n_devs; d++)
            {
                if (d == owner) continue;
                dst_devs.push_back(dst_bundles[d].device_id);
                dst_arrs.push_back(dst_bundles[d].tex3d_arrays[c]);
            }
            if (!broadcast3DTextureArray(dst_bundles[owner].device_id, dst_bundles[owner].tex3d_arrays[c],
                                         dst_devs, dst_arrs, in_x, pad_size, pad_size))
                return false;
        }
    }

    return true;
}

// ---------------------- Host Sync ----------------------

bool VdamGpuState::syncToHost(
    const std::vector<RFLOAT*> &h_Iref,
    const std::vector<Complex*> *h_Igrad1,
    const std::vector<Complex*> *h_Igrad2)
{
    if (!impl_->active) return true;
    const int K = impl_->nr_classes;
    const int n_bproj = 2 * K;
    const size_t ig_elems = static_cast<size_t>(impl_->ig_z) * impl_->ig_y * impl_->ig_x;
    const size_t ref_elems = (impl_->ref_dim == 3)
        ? (static_cast<size_t>(impl_->ori_size) * impl_->ori_size * impl_->ori_size)
        : (static_cast<size_t>(impl_->ori_size) * impl_->ori_size);

    if ((int)h_Iref.size() < K) return false;
    if (h_Igrad1 && (int)h_Igrad1->size() < n_bproj) return false;
    if (h_Igrad2 && (int)h_Igrad2->size() < K) return false;

    if (impl_->ref_dim == 2)
    {
        ScopedDevice g(impl_->gpu_devices[0]);
        if (!g.ok) return false;
        cudaStream_t st = impl_->st2d;

        std::vector<double> tmp_ig2;
        if (h_Igrad2) tmp_ig2.resize(ig_elems);

        for (int c = 0; c < K; c++)
        {
            if (cudaMemcpyAsync(h_Iref[c], impl_->d2_Iref + static_cast<size_t>(c) * ref_elems,
                                ref_elems * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess)
                return false;
            if (h_Igrad2)
            {
                if (cudaMemcpy(tmp_ig2.data(), impl_->d2_Igrad2_re + static_cast<size_t>(c) * ig_elems,
                               ig_elems * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess)
                    return false;
                Complex *dst = (*h_Igrad2)[c];
                const int mr2 = impl_->max_r2_seen;
                const int iy0 = impl_->ig_yinit;
                const int igy = impl_->ig_y, igx = impl_->ig_x;
                for (int iy = 0; iy < igy; iy++)
                {
                    const long long y = iy + iy0;
                    const long long y2 = y * y;
                    for (int jx = 0; jx < igx; jx++)
                    {
                        const size_t n = static_cast<size_t>(iy) * igx + jx;
                        dst[n].real = tmp_ig2[n];
                        if (y2 + static_cast<long long>(jx) * jx < static_cast<long long>(mr2))
                            dst[n].imag = 0.0;
                    }
                }
            }
        }
        if (h_Igrad1)
        {
            for (int j = 0; j < n_bproj; j++)
            {
                if (cudaMemcpyAsync((*h_Igrad1)[j], impl_->d2_Igrad1 + static_cast<size_t>(j) * ig_elems,
                                    ig_elems * sizeof(double2), cudaMemcpyDeviceToHost, st) != cudaSuccess)
                    return false;
            }
        }
        if (cudaStreamSynchronize(st) != cudaSuccess)
            return false;
    }
    else
    {
        std::vector<double> tmp_ig2;
        if (h_Igrad2) tmp_ig2.resize(ig_elems);

        for (int c = 0; c < K; c++)
        {
            auto &cr = impl_->cls3d[c];
            auto &dh = impl_->dev3d[cr.owner_idx];
            ScopedDevice g(cr.dev_id);
            if (!g.ok) return false;
            if (cudaMemcpyAsync(h_Iref[c], cr.d_Iref, ref_elems * sizeof(double), cudaMemcpyDeviceToHost, dh.st) != cudaSuccess)
                return false;
            if (h_Igrad1)
            {
                if (cudaMemcpyAsync((*h_Igrad1)[c], cr.d_Igrad1_h1, ig_elems * sizeof(double2), cudaMemcpyDeviceToHost, dh.st) != cudaSuccess ||
                    cudaMemcpyAsync((*h_Igrad1)[c + K], cr.d_Igrad1_h2, ig_elems * sizeof(double2), cudaMemcpyDeviceToHost, dh.st) != cudaSuccess)
                    return false;
            }
            if (h_Igrad2)
            {
                if (cudaMemcpy(tmp_ig2.data(), cr.d_Igrad2_re, ig_elems * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess)
                    return false;
                Complex *dst = (*h_Igrad2)[c];
                const int mr2 = impl_->max_r2_seen;
                const int iz0 = impl_->ig_zinit, iy0 = impl_->ig_yinit;
                const int igz = impl_->ig_z, igy = impl_->ig_y, igx = impl_->ig_x;
                const size_t xy = static_cast<size_t>(igy) * igx;
                for (int kz = 0; kz < igz; kz++)
                {
                    const long long z = kz + iz0;
                    const long long z2 = z * z;
                    for (int iy = 0; iy < igy; iy++)
                    {
                        const long long y = iy + iy0;
                        const long long zy2 = z2 + y * y;
                        for (int jx = 0; jx < igx; jx++)
                        {
                            const size_t n = static_cast<size_t>(kz) * xy + static_cast<size_t>(iy) * igx + jx;
                            dst[n].real = tmp_ig2[n];
                            if (zy2 + static_cast<long long>(jx) * jx < static_cast<long long>(mr2))
                                dst[n].imag = 0.0;
                        }
                    }
                }
            }
        }
        for (const auto &dh : impl_->dev3d)
        {
            ScopedDevice g(dh.dev_id);
            if (!g.ok || cudaStreamSynchronize(dh.st) != cudaSuccess)
                return false;
        }
    }

    if (h_Igrad1 && h_Igrad2)
        impl_->dirty_host = false;
    return true;
}

} // namespace vdam_mstep

#endif // _CUDA_ENABLED
