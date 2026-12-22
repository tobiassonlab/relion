/*
 * Copyright 14/08/2019 - Dr. Christopher H. S. Aylett (SideSplitter V1.2)
 * Copyright 2026 - RELION-5 Neon Contributors (CUDA cuFFT GPU backend)
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of version 3 of the GNU General Public License as
 * published by the Free Software Foundation.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * 11 GB-safe FP32 cuFFT + FP64 scalar-reduction backend for SideSplitter V1.2.
 * Supports all 3 modes (--rotfl, default, --spectrum) with exact CPU parity:
 *   - Single shared d_ko, single shared d_ori (--rotfl), single shared cuFFT
 *     workspace via cufftSetAutoAllocation(plan, 0) + cufftSetWorkArea.
 *   - Fused calc_fsc directly from (d_ki1, d_ki2) without allocating d_ko2.
 *   - Fused 1 / N^3 normalization inside Fourier weights BEFORE C2R FFT to
 *     prevent FP32 subnormal underflow on small-amplitude cryo-EM volumes.
 *   - Pre-allocation cudaMemGetInfo() VRAM check with clean CPU OpenMP fallback.
 */

#include "sidesplitter.h"

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int BLOCK_SIZE = 256;
constexpr int MAX_RED_BLOCKS = 1024;

__device__ __forceinline__ double pow8_dev(double x) {
    double t = x * x;
    t *= t;
    t *= t;
    return t;
}

__device__ __forceinline__ double butterworth_weight(
    int _k, int _j, int _i, int N, int nh, double inv_dim,
    double hires, double lores, int is_bandpass)
{
    const int k = (_k < nh) ? _k : (_k - N);
    const int j = (_j < nh) ? _j : (_j - N);
    const double kd = (double)k * inv_dim;
    const double jd = (double)j * inv_dim;
    const double id = (double)_i * inv_dim;
    const double norms = kd * kd + jd * jd + id * id;
    double w = sqrt(1.0 / (1.0 + pow8_dev(norms / hires)));
    if (is_bandpass) {
        w -= sqrt(1.0 / (1.0 + pow8_dev(norms / lores)));
    }
    return w;
}

// dst[i] = src[i] * mask[i]
__global__ void k_copy_and_mask(
    const float * __restrict__ src,
    const float * __restrict__ mask,
    float * __restrict__ dst,
    int64_t nvox)
{
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < nvox;
         idx += (int64_t)gridDim.x * blockDim.x)
    {
        dst[idx] = src[idx] * mask[idx];
    }
}

// dst[i] *= mask[i]
__global__ void k_apply_mask_inplace(
    float * __restrict__ dst,
    const float * __restrict__ mask,
    int64_t nvox)
{
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < nvox;
         idx += (int64_t)gridDim.x * blockDim.x)
    {
        dst[idx] *= mask[idx];
    }
}

// Shell-wise FP64 spectrum & FSC accumulation matching fouriers.c::get_spectrum / apply_spectrum
__global__ void k_get_spectrum_accumulate(
    const cufftComplex * __restrict__ ki1,
    const cufftComplex * __restrict__ ki2,
    double * __restrict__ d_out1,
    double * __restrict__ d_out2,
    double * __restrict__ d_nom,
    double * __restrict__ d_dn1,
    double * __restrict__ d_dn2,
    unsigned long long * __restrict__ d_cnt,
    int N,
    int do_fsc)
{
    const int nh = N / 2 + 1;
    const int64_t full_size = (int64_t)N * (int64_t)nh;
    const int64_t total_k = (int64_t)N * full_size;

    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_k;
         idx += (int64_t)gridDim.x * blockDim.x)
    {
        const int _k = (int)(idx / full_size);
        const int64_t rem = idx - (int64_t)_k * full_size;
        const int _j = (int)(rem / nh);
        const int _i = (int)(rem - (int64_t)_j * nh);
        const int k = (_k < nh) ? _k : (_k - N);
        const int j = (_j < nh) ? _j : (_j - N);
        const double r2 = (double)k * (double)k + (double)j * (double)j + (double)_i * (double)_i;
        const int norms = (int)llround(sqrt(r2) * 2.0);
        if (norms >= N) {
            continue;
        }

        const cufftComplex c1 = ki1[idx];
        const cufftComplex c2 = ki2[idx];
        const double r1 = (double)c1.x, i1 = (double)c1.y;
        const double r2c = (double)c2.x, i2c = (double)c2.y;
        const double p1 = r1 * r1 + i1 * i1;
        const double p2 = r2c * r2c + i2c * i2c;

        atomicAdd(&d_out1[norms], sqrt(p1));
        atomicAdd(&d_out2[norms], sqrt(p2));
        if (do_fsc) {
            atomicAdd(&d_nom[norms], r1 * r2c + i1 * i2c);
            atomicAdd(&d_dn1[norms], p1);
            atomicAdd(&d_dn2[norms], p2);
        }
        atomicAdd(&d_cnt[norms], 1ULL);
    }
}

// Fused Pass 1 filter (ki1 -> ko with fused 1/N^3) + FP64 calc_fsc(w*ki1, w*ki2) without allocating ko2
__global__ void k_filter_and_fsc(
    const cufftComplex * __restrict__ ki1,
    const cufftComplex * __restrict__ ki2,
    cufftComplex * __restrict__ ko,
    double * __restrict__ d_red,
    int N,
    double hires,
    double lores,
    int is_bandpass,
    double inv_N3)
{
    __shared__ double s_num[BLOCK_SIZE];
    __shared__ double s_dn1[BLOCK_SIZE];
    __shared__ double s_dn2[BLOCK_SIZE];

    const int nh = N / 2 + 1;
    const int64_t full_size = (int64_t)N * (int64_t)nh;
    const int64_t total_k = (int64_t)N * full_size;
    const double inv_dim = 1.0 / (double)N;

    double acc_num = 0.0;
    double acc_dn1 = 0.0;
    double acc_dn2 = 0.0;

    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_k;
         idx += (int64_t)gridDim.x * blockDim.x)
    {
        const int _k = (int)(idx / full_size);
        const int64_t rem = idx - (int64_t)_k * full_size;
        const int _j = (int)(rem / nh);
        const int _i = (int)(rem - (int64_t)_j * nh);

        const double w = butterworth_weight(_k, _j, _i, N, nh, inv_dim, hires, lores, is_bandpass);
        const cufftComplex c1 = ki1[idx];
        const cufftComplex c2 = ki2[idx];

        const double ws = w * inv_N3;
        ko[idx] = make_cuFloatComplex((float)((double)c1.x * ws), (float)((double)c1.y * ws));

        const double w2 = w * w;
        const double r1 = (double)c1.x, i1 = (double)c1.y;
        const double r2c = (double)c2.x, i2c = (double)c2.y;
        acc_num += w2 * (r1 * r2c + i1 * i2c);
        acc_dn1 += w2 * (r1 * r1 + i1 * i1);
        acc_dn2 += w2 * (r2c * r2c + i2c * i2c);
    }

    const int tid = threadIdx.x;
    s_num[tid] = acc_num;
    s_dn1[tid] = acc_dn1;
    s_dn2[tid] = acc_dn2;
    __syncthreads();

    for (int stride = BLOCK_SIZE >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_num[tid] += s_num[tid + stride];
            s_dn1[tid] += s_dn1[tid + stride];
            s_dn2[tid] += s_dn2[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&d_red[0], s_num[0]);
        atomicAdd(&d_red[1], s_dn1[0]);
        atomicAdd(&d_red[2], s_dn2[0]);
    }
}

// Butterworth lowpass/bandpass filter (in -> ko) with fused 1/N^3 normalization BEFORE C2R FFT
__global__ void k_filter_only(
    const cufftComplex * __restrict__ in,
    cufftComplex * __restrict__ ko,
    int N,
    double hires,
    double lores,
    int is_bandpass,
    double inv_N3)
{
    const int nh = N / 2 + 1;
    const int64_t full_size = (int64_t)N * (int64_t)nh;
    const int64_t total_k = (int64_t)N * full_size;
    const double inv_dim = 1.0 / (double)N;

    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_k;
         idx += (int64_t)gridDim.x * blockDim.x)
    {
        const int _k = (int)(idx / full_size);
        const int64_t rem = idx - (int64_t)_k * full_size;
        const int _j = (int)(rem / nh);
        const int _i = (int)(rem - (int64_t)_j * nh);

        const double w = butterworth_weight(_k, _j, _i, N, nh, inv_dim, hires, lores, is_bandpass);
        const double ws = w * inv_N3;
        const cufftComplex c = in[idx];
        ko[idx] = make_cuFloatComplex((float)((double)c.x * ws), (float)((double)c.y * ws));
    }
}

// Pass 1 FP64 reduction for normalise(): count, sum((ri1-ri2)^2), sum((ri1+ri2)^2) inside mask >= 0.99
__global__ void k_normalise_stats(
    const float * __restrict__ ri1,
    const float * __restrict__ ri2,
    const float * __restrict__ mask,
    double * __restrict__ d_red,
    int64_t nvox)
{
    __shared__ double s_cnt[BLOCK_SIZE];
    __shared__ double s_noi[BLOCK_SIZE];
    __shared__ double s_pwr[BLOCK_SIZE];

    double l_cnt = 0.0;
    double l_noi = 0.0;
    double l_pwr = 0.0;

    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < nvox;
         idx += (int64_t)gridDim.x * blockDim.x)
    {
        if ((double)mask[idx] < 0.99) {
            continue;
        }
        const double v1 = (double)ri1[idx];
        const double v2 = (double)ri2[idx];
        const double diff = v1 - v2;
        const double sum = v1 + v2;
        l_cnt += 1.0;
        l_noi += diff * diff;
        l_pwr += sum * sum;
    }

    const int tid = threadIdx.x;
    s_cnt[tid] = l_cnt;
    s_noi[tid] = l_noi;
    s_pwr[tid] = l_pwr;
    __syncthreads();

    for (int stride = BLOCK_SIZE >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_cnt[tid] += s_cnt[tid + stride];
            s_noi[tid] += s_noi[tid + stride];
            s_pwr[tid] += s_pwr[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&d_red[0], s_cnt[0]);
        atomicAdd(&d_red[1], s_noi[0]);
        atomicAdd(&d_red[2], s_pwr[0]);
    }
}

// Pass 1 / Pass 3 linear accumulation: ro1 += scale * ri1, ro2 += scale * ri2
__global__ void k_axpy_pair(
    const float * __restrict__ ri1,
    const float * __restrict__ ri2,
    float * __restrict__ ro1,
    float * __restrict__ ro2,
    double scale,
    int64_t nvox)
{
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < nvox;
         idx += (int64_t)gridDim.x * blockDim.x)
    {
        ro1[idx] = (float)((double)ro1[idx] + (double)ri1[idx] * scale);
        ro2[idx] = (float)((double)ro2[idx] + (double)ri2[idx] * scale);
    }
}

// Pass 2 FP64 reduction for max(0.25*(ri1-ri2)^2), sum(0.25*(ri1-ri2)^2), count inside mask >= 0.99
__global__ void k_max_noise_stats(
    const float * __restrict__ ri1,
    const float * __restrict__ ri2,
    const float * __restrict__ mask,
    double * __restrict__ d_red,
    double * __restrict__ d_block_max,
    int64_t nvox)
{
    __shared__ double s_cnt[BLOCK_SIZE];
    __shared__ double s_sig[BLOCK_SIZE];
    __shared__ double s_max[BLOCK_SIZE];

    double l_cnt = 0.0;
    double l_sig = 0.0;
    double l_max = 0.0;

    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < nvox;
         idx += (int64_t)gridDim.x * blockDim.x)
    {
        if ((double)mask[idx] < 0.99) {
            continue;
        }
        const double cur = 0.5 * ((double)ri1[idx] - (double)ri2[idx]);
        const double cor = cur * cur;
        l_cnt += 1.0;
        l_sig += cor;
        if (cor > l_max) {
            l_max = cor;
        }
    }

    const int tid = threadIdx.x;
    s_cnt[tid] = l_cnt;
    s_sig[tid] = l_sig;
    s_max[tid] = l_max;
    __syncthreads();

    for (int stride = BLOCK_SIZE >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_cnt[tid] += s_cnt[tid + stride];
            s_sig[tid] += s_sig[tid + stride];
            if (s_max[tid + stride] > s_max[tid]) {
                s_max[tid] = s_max[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&d_red[0], s_cnt[0]);
        atomicAdd(&d_red[1], s_sig[0]);
        d_block_max[blockIdx.x] = s_max[0];
    }
}

// Pass 2 non-rotfl: assign voxels from ri1/ri2 where ri^2 > noise
__global__ void k_truncate_voxels(
    const float * __restrict__ ri1,
    const float * __restrict__ ri2,
    float * __restrict__ ro1,
    float * __restrict__ ro2,
    double noise,
    double * __restrict__ d_rcv,
    int64_t nvox)
{
    __shared__ double s_rcv[BLOCK_SIZE];
    double l_rcv = 0.0;

    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < nvox;
         idx += (int64_t)gridDim.x * blockDim.x)
    {
        const float o1 = ro1[idx];
        if (fabs((double)o1) > 0.0) {
            l_rcv += 0.5;
        } else {
            const float r1f = ri1[idx];
            const double r1 = (double)r1f;
            if (r1 * r1 > noise) {
                ro1[idx] = r1f;
                l_rcv += 0.5;
            }
        }

        const float o2 = ro2[idx];
        if (fabs((double)o2) > 0.0) {
            l_rcv += 0.5;
        } else {
            const float r2f = ri2[idx];
            const double r2 = (double)r2f;
            if (r2 * r2 > noise) {
                ro2[idx] = r2f;
                l_rcv += 0.5;
            }
        }
    }

    const int tid = threadIdx.x;
    s_rcv[tid] = l_rcv;
    __syncthreads();

    for (int stride = BLOCK_SIZE >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_rcv[tid] += s_rcv[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(d_rcv, s_rcv[0]);
    }
}

// Pass 2 --rotfl: assign voxels for one half-map using shared d_ori buffer
__global__ void k_taper_one_half(
    const float * __restrict__ ri,
    float * __restrict__ ro,
    const float * __restrict__ ori,
    double noise,
    double * __restrict__ d_rcv,
    int64_t nvox)
{
    __shared__ double s_rcv[BLOCK_SIZE];
    double l_rcv = 0.0;

    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < nvox;
         idx += (int64_t)gridDim.x * blockDim.x)
    {
        const float o = ro[idx];
        if (fabs((double)o) > 0.0) {
            l_rcv += 0.5;
        } else {
            const double r = (double)ri[idx];
            if (r * r > noise) {
                ro[idx] = ori[idx];
                l_rcv += 0.5;
            }
        }
    }

    const int tid = threadIdx.x;
    s_rcv[tid] = l_rcv;
    __syncthreads();

    for (int stride = BLOCK_SIZE >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_rcv[tid] += s_rcv[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(d_rcv, s_rcv[0]);
    }
}

// Stage 4 default mode: apply per-shell spectrum scaling (with fused 1/N^3) and exact DC
__global__ void k_apply_spectrum(
    cufftComplex * __restrict__ ki1,
    cufftComplex * __restrict__ ki2,
    const double * __restrict__ d_scale1,
    const double * __restrict__ d_scale2,
    double dc1_scaled,
    double dc2_scaled,
    int N)
{
    const int nh = N / 2 + 1;
    const int64_t full_size = (int64_t)N * (int64_t)nh;
    const int64_t total_k = (int64_t)N * full_size;

    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_k;
         idx += (int64_t)gridDim.x * blockDim.x)
    {
        if (idx == 0) {
            ki1[0] = make_cuFloatComplex((float)dc1_scaled, 0.0f);
            ki2[0] = make_cuFloatComplex((float)dc2_scaled, 0.0f);
            continue;
        }
        const int _k = (int)(idx / full_size);
        const int64_t rem = idx - (int64_t)_k * full_size;
        const int _j = (int)(rem / nh);
        const int _i = (int)(rem - (int64_t)_j * nh);
        const int k = (_k < nh) ? _k : (_k - N);
        const int j = (_j < nh) ? _j : (_j - N);
        const double r2 = (double)k * (double)k + (double)j * (double)j + (double)_i * (double)_i;
        const int norms = (int)llround(sqrt(r2) * 2.0);
        if (norms >= N) {
            ki1[idx] = make_cuFloatComplex(0.0f, 0.0f);
            ki2[idx] = make_cuFloatComplex(0.0f, 0.0f);
            continue;
        }
        const double s1 = d_scale1[norms];
        const double s2 = d_scale2[norms];
        const cufftComplex c1 = ki1[idx];
        const cufftComplex c2 = ki2[idx];
        ki1[idx] = make_cuFloatComplex((float)((double)c1.x * s1), (float)((double)c1.y * s1));
        ki2[idx] = make_cuFloatComplex((float)((double)c2.x * s2), (float)((double)c2.y * s2));
    }
}

struct GpuResources {
    cufftHandle plan_r2c = 0;
    cufftHandle plan_c2r = 0;
    bool has_r2c = false;
    bool has_c2r = false;

    float *d_mask = nullptr;
    float *d_ri1 = nullptr;
    float *d_ri2 = nullptr;
    float *d_ro1 = nullptr;
    float *d_ro2 = nullptr;
    float *d_ori = nullptr;

    cufftComplex *d_ki1 = nullptr;
    cufftComplex *d_ki2 = nullptr;
    cufftComplex *d_ko = nullptr;
    cufftComplex *d_inpk1 = nullptr;
    cufftComplex *d_inpk2 = nullptr;

    void *d_work = nullptr;

    double *d_red = nullptr;
    double *d_block_max = nullptr;
    double *d_spec_out1 = nullptr;
    double *d_spec_out2 = nullptr;
    double *d_spec_nom = nullptr;
    double *d_spec_dn1 = nullptr;
    double *d_spec_dn2 = nullptr;
    unsigned long long *d_spec_cnt = nullptr;

    ~GpuResources() {
        if (has_r2c) cufftDestroy(plan_r2c);
        if (has_c2r) cufftDestroy(plan_c2r);
        if (d_work) cudaFree(d_work);
        if (d_mask) cudaFree(d_mask);
        if (d_ri1) cudaFree(d_ri1);
        if (d_ri2) cudaFree(d_ri2);
        if (d_ro1) cudaFree(d_ro1);
        if (d_ro2) cudaFree(d_ro2);
        if (d_ori) cudaFree(d_ori);
        if (d_ki1) cudaFree(d_ki1);
        if (d_ki2) cudaFree(d_ki2);
        if (d_ko) cudaFree(d_ko);
        if (d_inpk1) cudaFree(d_inpk1);
        if (d_inpk2) cudaFree(d_inpk2);
        if (d_red) cudaFree(d_red);
        if (d_block_max) cudaFree(d_block_max);
        if (d_spec_out1) cudaFree(d_spec_out1);
        if (d_spec_out2) cudaFree(d_spec_out2);
        if (d_spec_nom) cudaFree(d_spec_nom);
        if (d_spec_dn1) cudaFree(d_spec_dn1);
        if (d_spec_dn2) cudaFree(d_spec_dn2);
        if (d_spec_cnt) cudaFree(d_spec_cnt);
    }
};

static inline int calc_grid_elem(int64_t n) {
    int64_t g = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (g < 1) g = 1;
    if (g > 65535) g = 65535;
    return (int)g;
}

static inline int calc_grid_red(int64_t n) {
    int64_t g = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (g < 1) g = 1;
    if (g > MAX_RED_BLOCKS) g = MAX_RED_BLOCKS;
    return (int)g;
}

static bool compute_max_noise_gpu(
    GpuResources &res,
    int64_t nvox,
    double &count_out,
    double &noise_out,
    std::vector<double> &h_block_max)
{
    const int red_blocks = calc_grid_red(nvox);
    if (cudaMemset(res.d_red, 0, 2 * sizeof(double)) != cudaSuccess) return false;
    k_max_noise_stats<<<red_blocks, BLOCK_SIZE>>>(
        res.d_ri1, res.d_ri2, res.d_mask, res.d_red, res.d_block_max, nvox);
    if (cudaGetLastError() != cudaSuccess) return false;

    double h_red[2] = {0.0, 0.0};
    if (cudaMemcpy(h_red, res.d_red, 2 * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    if (cudaMemcpy(h_block_max.data(), res.d_block_max, (size_t)red_blocks * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) return false;

    double count = h_red[0];
    double sigma_sum = h_red[1];
    double noise = 0.0;
    for (int b = 0; b < red_blocks; b++) {
        if (h_block_max[b] > noise) noise = h_block_max[b];
    }

    count_out = count;
    if (count <= 0.0) {
        noise_out = 0.0;
        return true;
    }

    if (count > 1.0) {
        double sigma = sqrt(sigma_sum / count) * sqrt(2.0) * sqrt(log(count));
        sigma = sigma * sigma;
        if (noise < sigma) noise = sigma;
    }
    noise_out = noise;
    return true;
}

} // anonymous namespace

extern "C" int run_sidesplitter_gpu(
    r_mrc *vol1, r_mrc *vol2, r_mrc *mask,
    const char *name1, const char *name2,
    arguments *args, double apix)
{
    const int N = mask->n_crs[0];
    const int64_t nvox = (int64_t)N * (int64_t)N * (int64_t)N;
    const int nh = N / 2 + 1;
    const int64_t nk = (int64_t)N * (int64_t)N * (int64_t)nh;
    const size_t r_bytes = (size_t)nvox * sizeof(float);
    const size_t k_bytes = (size_t)nk * sizeof(cufftComplex);
    const double inv_N3 = 1.0 / (double)nvox;

    // 1. Validate CUDA device
    int dev_count = 0;
    cudaError_t ce = cudaGetDeviceCount(&dev_count);
    if (ce != cudaSuccess || dev_count <= 0) {
        cudaGetLastError();
        printf("\n\t [SideSplitter Neon GPU] No CUDA devices available (%s).\n", cudaGetErrorString(ce));
        fflush(stdout);
        return 1;
    }
    int gpu_id = args->gpu_id;
    if (gpu_id < 0 || gpu_id >= dev_count) {
        printf("\n\t [SideSplitter Neon GPU] Requested GPU %d out of range [0..%d).\n", gpu_id, dev_count);
        fflush(stdout);
        return 1;
    }
    ce = cudaSetDevice(gpu_id);
    if (ce != cudaSuccess) {
        cudaGetLastError();
        printf("\n\t [SideSplitter Neon GPU] cudaSetDevice(%d) failed: %s.\n", gpu_id, cudaGetErrorString(ce));
        fflush(stdout);
        return 1;
    }

    cudaDeviceProp prop;
    memset(&prop, 0, sizeof(prop));
    if (cudaGetDeviceProperties(&prop, gpu_id) != cudaSuccess) {
        cudaGetLastError();
    }

    GpuResources res;

    // 2. Create cuFFT plans with manual shared workspace allocation to know exact VRAM need
    cufftResult cr = cufftCreate(&res.plan_r2c);
    if (cr != CUFFT_SUCCESS) {
        printf("\n\t [SideSplitter Neon GPU] cufftCreate(R2C) failed (%d).\n", (int)cr);
        return 1;
    }
    res.has_r2c = true;
    cufftSetAutoAllocation(res.plan_r2c, 0);
    size_t work_r2c = 0;
    cr = cufftMakePlan3d(res.plan_r2c, N, N, N, CUFFT_R2C, &work_r2c);
    if (cr != CUFFT_SUCCESS) {
        printf("\n\t [SideSplitter Neon GPU] cufftMakePlan3d(R2C, %d) failed (%d).\n", N, (int)cr);
        return 1;
    }

    cr = cufftCreate(&res.plan_c2r);
    if (cr != CUFFT_SUCCESS) {
        printf("\n\t [SideSplitter Neon GPU] cufftCreate(C2R) failed (%d).\n", (int)cr);
        return 1;
    }
    res.has_c2r = true;
    cufftSetAutoAllocation(res.plan_c2r, 0);
    size_t work_c2r = 0;
    cr = cufftMakePlan3d(res.plan_c2r, N, N, N, CUFFT_C2R, &work_c2r);
    if (cr != CUFFT_SUCCESS) {
        printf("\n\t [SideSplitter Neon GPU] cufftMakePlan3d(C2R, %d) failed (%d).\n", N, (int)cr);
        return 1;
    }

    const size_t work_bytes = (work_r2c > work_c2r) ? work_r2c : work_c2r;
    const size_t misc_bytes = (size_t)N * (5 * sizeof(double) + sizeof(unsigned long long))
                            + (MAX_RED_BLOCKS + 8) * sizeof(double);
    const size_t safety_margin = 64ULL * 1024ULL * 1024ULL;
    size_t required_bytes = 5 * r_bytes + 3 * k_bytes + work_bytes + misc_bytes + safety_margin;
    if (args->rotf) {
        required_bytes += 2 * k_bytes + r_bytes;
    }

    size_t min_free_reserve = 0;
    const char *env_reserve = getenv("SIDESPLITTER_GPU_MIN_FREE_MB");
    if (env_reserve && env_reserve[0] != '\0') {
        long mb = strtol(env_reserve, nullptr, 10);
        if (mb > 0) min_free_reserve = (size_t)mb * 1024ULL * 1024ULL;
    }

    size_t free_bytes = 0, total_bytes = 0;
    ce = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (ce != cudaSuccess) {
        cudaGetLastError();
        printf("\n\t [SideSplitter Neon GPU] cudaMemGetInfo failed: %s.\n", cudaGetErrorString(ce));
        return 1;
    }

    const double gib = 1024.0 * 1024.0 * 1024.0;
    const char *mode_str = args->rotf ? "--rotfl" : (args->spec ? "--spectrum" : "default");
    if (required_bytes + min_free_reserve > free_bytes) {
        printf("\n\t [SideSplitter Neon GPU] Insufficient VRAM on GPU %d (%s) for %d^3 (%s): "
               "need %.2f GiB (+ %.2f GiB reserve), free %.2f GiB / %.2f GiB.\n",
               gpu_id, prop.name[0] ? prop.name : "CUDA", N, mode_str,
               (double)required_bytes / gib, (double)min_free_reserve / gib,
               (double)free_bytes / gib, (double)total_bytes / gib);
        fflush(stdout);
        return 1;
    }

    printf("\n\t [SideSplitter Neon GPU] Using GPU %d (%s), box=%d^3, mode=%s, "
           "est. VRAM=%.2f GiB (free=%.2f GiB, cuFFT work=%.2f GiB)\n",
           gpu_id, prop.name[0] ? prop.name : "CUDA", N, mode_str,
           (double)(required_bytes - safety_margin) / gib,
           (double)free_bytes / gib,
           (double)work_bytes / gib);
    fflush(stdout);

    // 3. Allocate minimized GPU buffers (any OOM triggers clean RAII cleanup + CPU fallback)
    auto gpu_alloc = [](void **ptr, size_t bytes, const char *label) -> bool {
        if (bytes == 0) {
            *ptr = nullptr;
            return true;
        }
        cudaError_t err = cudaMalloc(ptr, bytes);
        if (err != cudaSuccess) {
            cudaGetLastError();
            printf("\n\t [SideSplitter Neon GPU] cudaMalloc(%s, %.2f MiB) failed: %s.\n",
                   label, (double)bytes / (1024.0 * 1024.0), cudaGetErrorString(err));
            fflush(stdout);
            return false;
        }
        return true;
    };

    if (!gpu_alloc((void **)&res.d_mask, r_bytes, "d_mask") ||
        !gpu_alloc((void **)&res.d_ri1,  r_bytes, "d_ri1")  ||
        !gpu_alloc((void **)&res.d_ri2,  r_bytes, "d_ri2")  ||
        !gpu_alloc((void **)&res.d_ro1,  r_bytes, "d_ro1")  ||
        !gpu_alloc((void **)&res.d_ro2,  r_bytes, "d_ro2")  ||
        !gpu_alloc((void **)&res.d_ki1,  k_bytes, "d_ki1")  ||
        !gpu_alloc((void **)&res.d_ki2,  k_bytes, "d_ki2")  ||
        !gpu_alloc((void **)&res.d_ko,   k_bytes, "d_ko")   ||
        !gpu_alloc((void **)&res.d_work, work_bytes, "d_work") ||
        !gpu_alloc((void **)&res.d_red,  8 * sizeof(double), "d_red") ||
        !gpu_alloc((void **)&res.d_block_max, MAX_RED_BLOCKS * sizeof(double), "d_block_max") ||
        !gpu_alloc((void **)&res.d_spec_out1, (size_t)N * sizeof(double), "d_spec_out1") ||
        !gpu_alloc((void **)&res.d_spec_out2, (size_t)N * sizeof(double), "d_spec_out2") ||
        !gpu_alloc((void **)&res.d_spec_nom,  (size_t)N * sizeof(double), "d_spec_nom")  ||
        !gpu_alloc((void **)&res.d_spec_dn1,  (size_t)N * sizeof(double), "d_spec_dn1")  ||
        !gpu_alloc((void **)&res.d_spec_dn2,  (size_t)N * sizeof(double), "d_spec_dn2")  ||
        !gpu_alloc((void **)&res.d_spec_cnt,  (size_t)N * sizeof(unsigned long long), "d_spec_cnt"))
    {
        return 1;
    }

    if (args->rotf) {
        if (!gpu_alloc((void **)&res.d_inpk1, k_bytes, "d_inpk1") ||
            !gpu_alloc((void **)&res.d_inpk2, k_bytes, "d_inpk2") ||
            !gpu_alloc((void **)&res.d_ori,   r_bytes, "d_ori"))
        {
            return 1;
        }
    }

    if (work_bytes > 0) {
        if (cufftSetWorkArea(res.plan_r2c, res.d_work) != CUFFT_SUCCESS ||
            cufftSetWorkArea(res.plan_c2r, res.d_work) != CUFFT_SUCCESS)
        {
            printf("\n\t [SideSplitter Neon GPU] cufftSetWorkArea failed.\n");
            return 1;
        }
    }

    const int grid_r = calc_grid_elem(nvox);
    const int grid_k = calc_grid_elem(nk);
    const int red_r = calc_grid_red(nvox);
    const int red_k = calc_grid_red(nk);

    // Helper macros for runtime checks
    #define CHECK_CUDA_FALLBACK(expr) do { \
        cudaError_t _e = (expr); \
        if (_e != cudaSuccess) { \
            cudaGetLastError(); \
            printf("\n\t [SideSplitter Neon GPU] CUDA error at line %d: %s\n", __LINE__, cudaGetErrorString(_e)); \
            fflush(stdout); \
            return 1; \
        } \
    } while (0)

    #define CHECK_CUFFT_FALLBACK(expr) do { \
        cufftResult _r = (expr); \
        if (_r != CUFFT_SUCCESS) { \
            printf("\n\t [SideSplitter Neon GPU] cuFFT error at line %d: %d\n", __LINE__, (int)_r); \
            fflush(stdout); \
            return 1; \
        } \
    } while (0)

    // 4. Upload vol1, vol2, mask (reuse d_ri1/d_ri2 temporarily as raw unmasked vol1/vol2)
    CHECK_CUDA_FALLBACK(cudaMemcpy(res.d_mask, mask->data, r_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA_FALLBACK(cudaMemcpy(res.d_ri1,  vol1->data, r_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA_FALLBACK(cudaMemcpy(res.d_ri2,  vol2->data, r_bytes, cudaMemcpyHostToDevice));

    // Stage 0: Masked input FFT -> get_spectrum()
    k_copy_and_mask<<<grid_r, BLOCK_SIZE>>>(res.d_ri1, res.d_mask, res.d_ro1, nvox);
    k_copy_and_mask<<<grid_r, BLOCK_SIZE>>>(res.d_ri2, res.d_mask, res.d_ro2, nvox);
    CHECK_CUDA_FALLBACK(cudaGetLastError());

    CHECK_CUFFT_FALLBACK(cufftExecR2C(res.plan_r2c, res.d_ro1, res.d_ki1));
    CHECK_CUFFT_FALLBACK(cufftExecR2C(res.plan_r2c, res.d_ro2, res.d_ki2));

    CHECK_CUDA_FALLBACK(cudaMemset(res.d_spec_out1, 0, (size_t)N * sizeof(double)));
    CHECK_CUDA_FALLBACK(cudaMemset(res.d_spec_out2, 0, (size_t)N * sizeof(double)));
    CHECK_CUDA_FALLBACK(cudaMemset(res.d_spec_nom,  0, (size_t)N * sizeof(double)));
    CHECK_CUDA_FALLBACK(cudaMemset(res.d_spec_dn1,  0, (size_t)N * sizeof(double)));
    CHECK_CUDA_FALLBACK(cudaMemset(res.d_spec_dn2,  0, (size_t)N * sizeof(double)));
    CHECK_CUDA_FALLBACK(cudaMemset(res.d_spec_cnt,  0, (size_t)N * sizeof(unsigned long long)));

    k_get_spectrum_accumulate<<<grid_k, BLOCK_SIZE>>>(
        res.d_ki1, res.d_ki2,
        res.d_spec_out1, res.d_spec_out2,
        res.d_spec_nom, res.d_spec_dn1, res.d_spec_dn2, res.d_spec_cnt,
        N, 1);
    CHECK_CUDA_FALLBACK(cudaGetLastError());

    std::vector<double> spec1((size_t)N, 0.0);
    std::vector<double> spec2((size_t)N, 0.0);
    std::vector<double> h_nom((size_t)N, 0.0);
    std::vector<double> h_dn1((size_t)N, 0.0);
    std::vector<double> h_dn2((size_t)N, 0.0);
    std::vector<unsigned long long> h_cnt((size_t)N, 0ULL);

    CHECK_CUDA_FALLBACK(cudaMemcpy(spec1.data(), res.d_spec_out1, (size_t)N * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK_CUDA_FALLBACK(cudaMemcpy(spec2.data(), res.d_spec_out2, (size_t)N * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK_CUDA_FALLBACK(cudaMemcpy(h_nom.data(), res.d_spec_nom,  (size_t)N * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK_CUDA_FALLBACK(cudaMemcpy(h_dn1.data(), res.d_spec_dn1,  (size_t)N * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK_CUDA_FALLBACK(cudaMemcpy(h_dn2.data(), res.d_spec_dn2,  (size_t)N * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK_CUDA_FALLBACK(cudaMemcpy(h_cnt.data(), res.d_spec_cnt,  (size_t)N * sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    cufftComplex h_dc1 = {0.0f, 0.0f}, h_dc2 = {0.0f, 0.0f};
    CHECK_CUDA_FALLBACK(cudaMemcpy(&h_dc1, res.d_ki1, sizeof(cufftComplex), cudaMemcpyDeviceToHost));
    CHECK_CUDA_FALLBACK(cudaMemcpy(&h_dc2, res.d_ki2, sizeof(cufftComplex), cudaMemcpyDeviceToHost));

    double maxres = 0.0;
    for (int s = 0; s < N; s++) {
        if (h_cnt[s] == 0ULL) continue;
        double denom = sqrt(fabs(h_dn1[s]) * fabs(h_dn2[s]));
        double fsc = (denom > 0.0) ? fabs(fabs(h_nom[s]) / denom) : 0.0;
        double crf = sqrt((2.0 * fsc) / (1.0 + fsc));
        spec1[s] = crf * (spec1[s] / (double)h_cnt[s]);
        spec2[s] = crf * (spec2[s] / (double)h_cnt[s]);
        if ((maxres == 0.0) && (fsc < 0.1)) {
            maxres = (double)s / ((double)N * 2.0);
        }
    }
    spec1[0] = (double)h_dc1.x;
    spec2[0] = (double)h_dc2.x;
    if (maxres == 0.0) {
        maxres = 0.475;
    }

    printf("\n\t FSC cut-off within mask = %12.6f \n", apix / maxres);
    fflush(stdout);

    // Stage 1: Unmasked input forward FFT (d_ri1, d_ri2 still hold raw vol1, vol2)
    CHECK_CUFFT_FALLBACK(cufftExecR2C(res.plan_r2c, res.d_ri1, res.d_ki1));
    CHECK_CUFFT_FALLBACK(cufftExecR2C(res.plan_r2c, res.d_ri2, res.d_ki2));

    if (args->rotf) {
        CHECK_CUDA_FALLBACK(cudaMemcpy(res.d_inpk1, res.d_ki1, k_bytes, cudaMemcpyDeviceToDevice));
        CHECK_CUDA_FALLBACK(cudaMemcpy(res.d_inpk2, res.d_ki2, k_bytes, cudaMemcpyDeviceToDevice));
    }

    CHECK_CUDA_FALLBACK(cudaMemset(res.d_ro1, 0, r_bytes));
    CHECK_CUDA_FALLBACK(cudaMemset(res.d_ro2, 0, r_bytes));

    // Initialise resolution linked list with RAII guard so fallback returns never leak nodes
    list head;
    memset(&head, 0, sizeof(head));
    struct ListGuard {
        list *h;
        ~ListGuard() { free_list(h); }
    } head_guard{&head};
    head.res = 0.000L;
    head.stp = 0.025L;
    head.prv = nullptr;
    head.nxt = nullptr;
    head.crf = 0.00;
    head.fsc = 1.00;
    list *tail = &head;

    // Pass 1: Noise suppression loop
    printf("\n\t Normalising -- Pass 1 \n");
    printf("\n\t # Resolution is reported in Ångströms [Å] everywhere it is quoted ");
    printf("\n\t # MeanProb records the estimated probability voxels are not noise ");
    printf("\n\t # FSC indicates the Fourier Shell Correlation between half sets -\n\n");
    fflush(stdout);

    do {
        const int is_bp = (tail->res != 0.0L) ? 1 : 0;
        const double hires_r = (double)(tail->res + tail->stp);
        const double lores_r = (double)tail->res;
        const double hires = hires_r * hires_r;
        const double lores = lores_r * lores_r;

        // Fused filter(ki1 -> ko with 1/N^3) + FP64 calc_fsc(w*ki1, w*ki2)
        CHECK_CUDA_FALLBACK(cudaMemset(res.d_red, 0, 3 * sizeof(double)));
        k_filter_and_fsc<<<red_k, BLOCK_SIZE>>>(
            res.d_ki1, res.d_ki2, res.d_ko, res.d_red,
            N, hires, lores, is_bp, inv_N3);
        CHECK_CUDA_FALLBACK(cudaGetLastError());

        // C2R half1 (d_ko already carries 1/N^3)
        CHECK_CUFFT_FALLBACK(cufftExecC2R(res.plan_c2r, res.d_ko, res.d_ri1));

        // Filter half2 into shared d_ko + C2R half2
        k_filter_only<<<grid_k, BLOCK_SIZE>>>(
            res.d_ki2, res.d_ko, N, hires, lores, is_bp, inv_N3);
        CHECK_CUDA_FALLBACK(cudaGetLastError());
        CHECK_CUFFT_FALLBACK(cufftExecC2R(res.plan_c2r, res.d_ko, res.d_ri2));

        // Retrieve FP64 FSC sums
        double fsc_red[3] = {0.0, 0.0, 0.0};
        CHECK_CUDA_FALLBACK(cudaMemcpy(fsc_red, res.d_red, 3 * sizeof(double), cudaMemcpyDeviceToHost));
        double fsc_denom = sqrt(fabs(fsc_red[1] * fsc_red[2]));
        tail->fsc = (fsc_denom > 0.0) ? (fsc_red[0] / fsc_denom) : 0.0;
        tail->crf = (1.0 + tail->fsc > 0.0)
                        ? sqrt(fabs((2.0 * tail->fsc) / (1.0 + tail->fsc)))
                        : 0.0;

        // Normalise stats (d_ri1, d_ri2 are already normalized by 1/N^3)
        CHECK_CUDA_FALLBACK(cudaMemset(res.d_red, 0, 3 * sizeof(double)));
        k_normalise_stats<<<red_r, BLOCK_SIZE>>>(
            res.d_ri1, res.d_ri2, res.d_mask, res.d_red, nvox);
        CHECK_CUDA_FALLBACK(cudaGetLastError());

        double norm_red[3] = {0.0, 0.0, 0.0};
        CHECK_CUDA_FALLBACK(cudaMemcpy(norm_red, res.d_red, 3 * sizeof(double), cudaMemcpyDeviceToHost));

        double mean_p = 0.0;
        if (norm_red[0] > 0.0) {
            double noise = norm_red[1] / norm_red[0];
            double power = norm_red[2] / norm_red[0];
            mean_p = (power > 0.0) ? fabs(1.0 - noise / power) : 0.0;
            tail->pwr = (long double)sqrt(power);
            tail->max = mean_p;
            if (tail->pwr > 0.0L) {
                double res_stp_sd = (double)(tail->stp / tail->pwr);
                k_axpy_pair<<<grid_r, BLOCK_SIZE>>>(
                    res.d_ri1, res.d_ri2, res.d_ro1, res.d_ro2, res_stp_sd, nvox);
                CHECK_CUDA_FALLBACK(cudaGetLastError());
            }
        } else {
            tail->pwr = 0.0L;
            tail->max = 0.0;
        }

        if (tail->res + tail->stp >= (long double)maxres || mean_p <= 0.05) {
            maxres = (double)(tail->res + tail->stp);
            break;
        }

        printf("\t Resolution = %12.6Lf | MeanProb = %12.6f | FSC = %12.6f \n",
               (long double)apix / (tail->res + tail->stp), mean_p, tail->fsc);
        fflush(stdout);

        tail = extend_list(tail, mean_p);
    } while (1);

    // Stage 2: Back-transform Pass 1 noise-suppressed maps
    CHECK_CUFFT_FALLBACK(cufftExecR2C(res.plan_r2c, res.d_ro1, res.d_ki1));
    CHECK_CUFFT_FALLBACK(cufftExecR2C(res.plan_r2c, res.d_ro2, res.d_ki2));

    CHECK_CUDA_FALLBACK(cudaMemset(res.d_ro1, 0, r_bytes));
    CHECK_CUDA_FALLBACK(cudaMemset(res.d_ro2, 0, r_bytes));

    printf("\n\t De-noising volume -- Pass 2 \n");
    printf("\n\t # Recovery indicates the fraction of the mask recovered by the current resolution");
    printf("\n\t # This should reach at least 1.0 but will preferably end up considerably higher -\n\n");
    fflush(stdout);

    std::vector<double> h_block_max(MAX_RED_BLOCKS, 0.0);

    // Stage 3: Pass 2 (--rotfl tapering OR default/--spectrum truncation)
    if (args->rotf) {
        do {
            const double hires_r = (double)(tail->res + tail->stp);
            const double hires = hires_r * hires_r;

            k_filter_only<<<grid_k, BLOCK_SIZE>>>(res.d_ki1, res.d_ko, N, hires, 0.0, 0, inv_N3);
            CHECK_CUDA_FALLBACK(cudaGetLastError());
            CHECK_CUFFT_FALLBACK(cufftExecC2R(res.plan_c2r, res.d_ko, res.d_ri1));

            k_filter_only<<<grid_k, BLOCK_SIZE>>>(res.d_ki2, res.d_ko, N, hires, 0.0, 0, inv_N3);
            CHECK_CUDA_FALLBACK(cudaGetLastError());
            CHECK_CUFFT_FALLBACK(cufftExecC2R(res.plan_c2r, res.d_ko, res.d_ri2));

            double count = 0.0, noise = 0.0;
            if (!compute_max_noise_gpu(res, nvox, count, noise, h_block_max)) {
                return 1;
            }

            double recovery = 0.0;
            if (count > 0.0) {
                CHECK_CUDA_FALLBACK(cudaMemset(res.d_red, 0, sizeof(double)));

                // Half 1 using shared d_ko and shared d_ori (fused 1/N^3 -> already normalized!)
                k_filter_only<<<grid_k, BLOCK_SIZE>>>(res.d_inpk1, res.d_ko, N, hires, 0.0, 0, inv_N3);
                CHECK_CUDA_FALLBACK(cudaGetLastError());
                CHECK_CUFFT_FALLBACK(cufftExecC2R(res.plan_c2r, res.d_ko, res.d_ori));
                k_taper_one_half<<<red_r, BLOCK_SIZE>>>(
                    res.d_ri1, res.d_ro1, res.d_ori, noise, res.d_red, nvox);
                CHECK_CUDA_FALLBACK(cudaGetLastError());

                // Half 2 reusing shared d_ko and shared d_ori
                k_filter_only<<<grid_k, BLOCK_SIZE>>>(res.d_inpk2, res.d_ko, N, hires, 0.0, 0, inv_N3);
                CHECK_CUDA_FALLBACK(cudaGetLastError());
                CHECK_CUFFT_FALLBACK(cufftExecC2R(res.plan_c2r, res.d_ko, res.d_ori));
                k_taper_one_half<<<red_r, BLOCK_SIZE>>>(
                    res.d_ri2, res.d_ro2, res.d_ori, noise, res.d_red, nvox);
                CHECK_CUDA_FALLBACK(cudaGetLastError());

                double h_rcv = 0.0;
                CHECK_CUDA_FALLBACK(cudaMemcpy(&h_rcv, res.d_red, sizeof(double), cudaMemcpyDeviceToHost));
                recovery = h_rcv / count;
            }

            printf("\t Resolution = %12.6Lf | Recovery = %12.6f\n",
                   (long double)apix / (tail->res + tail->stp), recovery);
            fflush(stdout);

            if (tail->prv == nullptr) {
                break;
            }
            tail = tail->prv;
        } while (1);

        // d_ro1 and d_ro2 are already normalized by 1/N^3 via fused d_ori filter weights
        std::vector<float> h_out((size_t)nvox);
        CHECK_CUDA_FALLBACK(cudaMemcpy(h_out.data(), res.d_ro1, r_bytes, cudaMemcpyDeviceToHost));
        write_mrc_float(vol1, h_out.data(), name1, N);
        CHECK_CUDA_FALLBACK(cudaMemcpy(h_out.data(), res.d_ro2, r_bytes, cudaMemcpyDeviceToHost));
        write_mrc_float(vol2, h_out.data(), name2, N);

        return 0;
    }

    // Non-rotfl Pass 2: truncate_map
    do {
        const double hires_r = (double)(tail->res + tail->stp);
        const double hires = hires_r * hires_r;

        k_filter_only<<<grid_k, BLOCK_SIZE>>>(res.d_ki1, res.d_ko, N, hires, 0.0, 0, inv_N3);
        CHECK_CUDA_FALLBACK(cudaGetLastError());
        CHECK_CUFFT_FALLBACK(cufftExecC2R(res.plan_c2r, res.d_ko, res.d_ri1));

        k_filter_only<<<grid_k, BLOCK_SIZE>>>(res.d_ki2, res.d_ko, N, hires, 0.0, 0, inv_N3);
        CHECK_CUDA_FALLBACK(cudaGetLastError());
        CHECK_CUFFT_FALLBACK(cufftExecC2R(res.plan_c2r, res.d_ko, res.d_ri2));

        double count = 0.0, noise = 0.0;
        if (!compute_max_noise_gpu(res, nvox, count, noise, h_block_max)) {
            return 1;
        }

        double recovery = 0.0;
        if (count > 0.0) {
            CHECK_CUDA_FALLBACK(cudaMemset(res.d_red, 0, sizeof(double)));
            k_truncate_voxels<<<red_r, BLOCK_SIZE>>>(
                res.d_ri1, res.d_ri2, res.d_ro1, res.d_ro2, noise, res.d_red, nvox);
            CHECK_CUDA_FALLBACK(cudaGetLastError());

            double h_rcv = 0.0;
            CHECK_CUDA_FALLBACK(cudaMemcpy(&h_rcv, res.d_red, sizeof(double), cudaMemcpyDeviceToHost));
            recovery = h_rcv / count;
        }

        printf("\t Resolution = %12.6Lf | Recovery = %12.6f\n",
               (long double)apix / (tail->res + tail->stp), recovery);
        fflush(stdout);

        if (tail->prv == nullptr) {
            break;
        }
        tail = tail->prv;
    } while (1);

    // Stage 4: Pass 3 — Reapplying spectrum (reverse_norm)
    CHECK_CUFFT_FALLBACK(cufftExecR2C(res.plan_r2c, res.d_ro1, res.d_ki1));
    CHECK_CUFFT_FALLBACK(cufftExecR2C(res.plan_r2c, res.d_ro2, res.d_ki2));

    CHECK_CUDA_FALLBACK(cudaMemset(res.d_ro1, 0, r_bytes));
    CHECK_CUDA_FALLBACK(cudaMemset(res.d_ro2, 0, r_bytes));

    printf("\n\t Reapplying spectum \n");
    printf("\n\t # Spectrum indicates the spectral power reapplied at the current resolution\n\n");
    fflush(stdout);

    do {
        const int is_bp = (tail->res != 0.0L) ? 1 : 0;
        const double hires_r = (double)(tail->res + tail->stp);
        const double lores_r = (double)tail->res;
        const double hires = hires_r * hires_r;
        const double lores = lores_r * lores_r;

        // Fuse 1/N^3 before C2R so d_ri1/d_ri2 and accumulated d_ro1/d_ro2 stay at physical map scale
        k_filter_only<<<grid_k, BLOCK_SIZE>>>(res.d_ki1, res.d_ko, N, hires, lores, is_bp, inv_N3);
        CHECK_CUDA_FALLBACK(cudaGetLastError());
        CHECK_CUFFT_FALLBACK(cufftExecC2R(res.plan_c2r, res.d_ko, res.d_ri1));

        k_filter_only<<<grid_k, BLOCK_SIZE>>>(res.d_ki2, res.d_ko, N, hires, lores, is_bp, inv_N3);
        CHECK_CUDA_FALLBACK(cudaGetLastError());
        CHECK_CUFFT_FALLBACK(cufftExecC2R(res.plan_c2r, res.d_ko, res.d_ri2));

        if (tail->pwr > 0.0L && tail->stp > 0.0L) {
            double inv_res_stp_sd = (double)(tail->pwr / tail->stp);
            k_axpy_pair<<<grid_r, BLOCK_SIZE>>>(
                res.d_ri1, res.d_ri2, res.d_ro1, res.d_ro2, inv_res_stp_sd, nvox);
            CHECK_CUDA_FALLBACK(cudaGetLastError());
        }

        printf("\t Resolution = %12.6Lf | Spectrum = %12.6Lf \n",
               (long double)apix / (tail->res + tail->stp), tail->pwr);
        fflush(stdout);

        if (tail->nxt == nullptr) {
            break;
        }
        tail = tail->nxt;
    } while (1);

    // Apply masks in situ
    k_apply_mask_inplace<<<grid_r, BLOCK_SIZE>>>(res.d_ro1, res.d_mask, nvox);
    k_apply_mask_inplace<<<grid_r, BLOCK_SIZE>>>(res.d_ro2, res.d_mask, nvox);
    CHECK_CUDA_FALLBACK(cudaGetLastError());

    printf("\n\t Writing noise truncated MRC files\n");
    fflush(stdout);

    std::vector<float> h_out((size_t)nvox);

    if (!args->spec) {
        // Default mode: match input radial amplitude spectrum
        CHECK_CUFFT_FALLBACK(cufftExecR2C(res.plan_r2c, res.d_ro1, res.d_ki1));
        CHECK_CUFFT_FALLBACK(cufftExecR2C(res.plan_r2c, res.d_ro2, res.d_ki2));

        CHECK_CUDA_FALLBACK(cudaMemset(res.d_spec_out1, 0, (size_t)N * sizeof(double)));
        CHECK_CUDA_FALLBACK(cudaMemset(res.d_spec_out2, 0, (size_t)N * sizeof(double)));
        CHECK_CUDA_FALLBACK(cudaMemset(res.d_spec_cnt,  0, (size_t)N * sizeof(unsigned long long)));

        k_get_spectrum_accumulate<<<grid_k, BLOCK_SIZE>>>(
            res.d_ki1, res.d_ki2,
            res.d_spec_out1, res.d_spec_out2,
            nullptr, nullptr, nullptr, res.d_spec_cnt,
            N, 0);
        CHECK_CUDA_FALLBACK(cudaGetLastError());

        std::vector<double> h_cor1((size_t)N, 0.0);
        std::vector<double> h_cor2((size_t)N, 0.0);
        CHECK_CUDA_FALLBACK(cudaMemcpy(h_cor1.data(), res.d_spec_out1, (size_t)N * sizeof(double), cudaMemcpyDeviceToHost));
        CHECK_CUDA_FALLBACK(cudaMemcpy(h_cor2.data(), res.d_spec_out2, (size_t)N * sizeof(double), cudaMemcpyDeviceToHost));
        CHECK_CUDA_FALLBACK(cudaMemcpy(h_cnt.data(),  res.d_spec_cnt,  (size_t)N * sizeof(unsigned long long), cudaMemcpyDeviceToHost));

        const int cut = (int)(maxres * (double)N * 2.0);
        std::vector<double> h_scale1((size_t)N, 0.0);
        std::vector<double> h_scale2((size_t)N, 0.0);
        for (int s = 0; s < N; s++) {
            if (s < cut && h_cnt[s] > 0ULL) {
                double m1 = h_cor1[s] / (double)h_cnt[s];
                double m2 = h_cor2[s] / (double)h_cnt[s];
                h_scale1[s] = (m1 > 0.0) ? ((spec1[s] / m1) * inv_N3) : 0.0;
                h_scale2[s] = (m2 > 0.0) ? ((spec2[s] / m2) * inv_N3) : 0.0;
            }
        }

        CHECK_CUDA_FALLBACK(cudaMemcpy(res.d_spec_out1, h_scale1.data(), (size_t)N * sizeof(double), cudaMemcpyHostToDevice));
        CHECK_CUDA_FALLBACK(cudaMemcpy(res.d_spec_out2, h_scale2.data(), (size_t)N * sizeof(double), cudaMemcpyHostToDevice));

        k_apply_spectrum<<<grid_k, BLOCK_SIZE>>>(
            res.d_ki1, res.d_ki2,
            res.d_spec_out1, res.d_spec_out2,
            spec1[0] * inv_N3, spec2[0] * inv_N3, N);
        CHECK_CUDA_FALLBACK(cudaGetLastError());

        // Final C2R directly from d_ki1/d_ki2 (no longer needed afterward; already scaled by 1/N^3)
        CHECK_CUFFT_FALLBACK(cufftExecC2R(res.plan_c2r, res.d_ki1, res.d_ri1));
        CHECK_CUFFT_FALLBACK(cufftExecC2R(res.plan_c2r, res.d_ki2, res.d_ri2));

        CHECK_CUDA_FALLBACK(cudaMemcpy(h_out.data(), res.d_ri1, r_bytes, cudaMemcpyDeviceToHost));
        write_mrc_float(vol1, h_out.data(), name1, N);
        CHECK_CUDA_FALLBACK(cudaMemcpy(h_out.data(), res.d_ri2, r_bytes, cudaMemcpyDeviceToHost));
        write_mrc_float(vol2, h_out.data(), name2, N);
    } else {
        // --spectrum mode: d_ro1, d_ro2 are already normalized by 1/N^3
        CHECK_CUDA_FALLBACK(cudaMemcpy(h_out.data(), res.d_ro1, r_bytes, cudaMemcpyDeviceToHost));
        write_mrc_float(vol1, h_out.data(), name1, N);
        CHECK_CUDA_FALLBACK(cudaMemcpy(h_out.data(), res.d_ro2, r_bytes, cudaMemcpyDeviceToHost));
        write_mrc_float(vol2, h_out.data(), name2, N);
    }

    #undef CHECK_CUDA_FALLBACK
    #undef CHECK_CUFFT_FALLBACK

    return 0;
}
