// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from ideas in moritztng/tt-cryo (Moritz Thüning & contributors, GPL-2.0/MIT)
// Implemented and modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef D9_SUMS_Z_CUH_
#define D9_SUMS_Z_CUH_

/*
 * Wave 14C (D9): CUDA separable Z-phase factorization for wide-translation storeWeightedSums (wavg & BP).
 * Concept adapted from moritztng/tt-cryo (relion5-sums-z.patch, GPL-2.0) and engineered for NVIDIA CUDA:
 *
 *   Z(o, x, y) = sum_t w'[o, t] * exp(+i * (x * tx[t] + y * ty[t]))
 *              = sum_{uy} exp(+i * y * ty[uy]) * sum_{t in uy} w'[o, t] * exp(+i * x * tx[t])
 *
 * Reduces inner translation work from O(Tx * Ty) to O(Tx + Ty) and evaluates image, CTF, reference
 * projection, and 3D backprojection splat ONCE per orientation instead of per translation.
 * Uses FP64 for wavg's W*(|R|^2 + |I|^2) - 2*Re(R^* I Z) to prevent FP32 catastrophic cancellation,
 * separate y_wavg (preserving x=maxR clamp) vs y_bp 1D trig tables indexed by raw y_raw in [0..imgY-1],
 * and 256-entry tiled shared memory so there is zero smem overflow for arbitrarily wide T.
 *
 * Runtime controls:
 *   RELION_D9_SUMS_Z = 1 (default): enable for wide separable 2D Cartesian translations (T >= RELION_D9_MIN_T)
 *                    = 0          : disable
 *                    = 2          : enable + self-check against stock wavg/BP into isolated temp buffers
 *   RELION_D9_MIN_T  = auto (default: 192 on >=32 MiB L2 Ada/Blackwell, 256 on smaller L2):
 *                      minimum translation_num to engage D9 (narrow T stays on BP8 s_col / I86-WGRP)
 */

#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include "src/acc/acc_ptr.h"
#include "src/acc/acc_projectorkernel_impl.h"
#include "src/acc/cuda/architecture_policy.h"
#include "src/acc/cuda/cuda_settings.h"
#include "src/acc/cuda/cuda_kernels/cuda_device_utils.cuh"
#include "src/acc/cuda/bp_compact.h"

namespace d9z {

inline int mode()
{
	static const int m = []() {
		const char *e = std::getenv("RELION_D9_SUMS_Z");
		return (e && *e) ? std::atoi(e) : 1;
	}();
	return m;
}

inline int envMinTOverride()
{
	static const int env_override = []() -> int {
		const char *e = std::getenv("RELION_D9_MIN_T");
		if (e && *e)
		{
			char *end = nullptr;
			long parsed = std::strtol(e, &end, 10);
			if (end != e && parsed > 0 && parsed <= 1000000L)
				return (int)parsed;
		}
		return 0;
	}();
	return env_override;
}

inline bool hasExplicitMinT()
{
	return envMinTOverride() > 0;
}

constexpr unsigned long kFallbackMinT = 64ul;

inline int effectiveMinT(int dev = -1)
{
	const int ov = envMinTOverride();
	if (ov > 0)
		return ov;
	const relion_cuda::DeviceProfile &p = relion_cuda::getDeviceProfile(dev);
	return relion_cuda::isLargeL2(p) ? 192 : 256;
}

inline unsigned long minT()
{
	return (unsigned long)effectiveMinT(-1);
}

constexpr int kTileUx = 256;
constexpr int kBlockThreads = 128;

struct HostPlan
{
	bool valid = false;
	int Ux = 0;
	int Uy = 0;
	unsigned long T = 0;
	std::vector<float> ux_vals;
	std::vector<float> uy_vals;
	std::vector<int> uy_start;   // size Uy + 1
	std::vector<int> orig_t;     // size T
	std::vector<int> ux_of;      // size T
	std::vector<int> uy_of;      // size T (monotone non-decreasing in [0..Uy-1])
};

inline uint32_t canonFloatBits(float v)
{
	if (v == 0.0f) v = 0.0f; // canonicalize -0.0f -> +0.0f
	uint32_t u;
	std::memcpy(&u, &v, sizeof(float));
	return u;
}

struct KeyIdx
{
	uint32_t bits;
	int idx;
	bool operator<(const KeyIdx &o) const
	{
		return (bits < o.bits) || (bits == o.bits && idx < o.idx);
	}
};

inline HostPlan buildPlan(const float *h_tx, const float *h_ty, unsigned long T)
{
	HostPlan p;
	p.T = T;
	if (T == 0 || !h_tx || !h_ty)
		return p;

	constexpr unsigned long kStackCap = 1024ul;
	KeyIdx x_stack[kStackCap];
	KeyIdx y_stack[kStackCap];
	int tx_stack[kStackCap];
	std::vector<KeyIdx> x_heap, y_heap;
	std::vector<int> tx_heap;
	KeyIdx *x_keys = x_stack;
	KeyIdx *y_keys = y_stack;
	int *tx_id = tx_stack;
	if (T > kStackCap)
	{
		x_heap.resize(T);
		y_heap.resize(T);
		tx_heap.resize(T);
		x_keys = x_heap.data();
		y_keys = y_heap.data();
		tx_id = tx_heap.data();
	}

	for (unsigned long t = 0; t < T; t++)
	{
		x_keys[t].bits = canonFloatBits(h_tx[t]);
		x_keys[t].idx = (int)t;
		y_keys[t].bits = canonFloatBits(h_ty[t]);
		y_keys[t].idx = (int)t;
	}

	std::sort(y_keys, y_keys + T);
	int Uy = 0;
	for (unsigned long i = 0; i < T; i++)
	{
		if (i == 0 || y_keys[i].bits != y_keys[i - 1].bits)
			Uy++;
	}
	p.Uy = Uy;
	// Engage only when Cartesian separability gives a genuine >=3x reduction (rejects rotated helical/subtomo shifts)
	if (p.Uy <= 0 || (unsigned long)p.Uy * 3ul >= T)
		return p;

	std::sort(x_keys, x_keys + T);
	int Ux = 0;
	for (unsigned long i = 0; i < T; i++)
	{
		if (i == 0 || x_keys[i].bits != x_keys[i - 1].bits)
			Ux++;
	}
	p.Ux = Ux;
	if (p.Ux <= 0)
		return p;

	p.ux_vals.reserve((size_t)Ux);
	int cur_ux = -1;
	for (unsigned long i = 0; i < T; i++)
	{
		if (i == 0 || x_keys[i].bits != x_keys[i - 1].bits)
		{
			cur_ux++;
			float fx = h_tx[x_keys[i].idx];
			if (fx == 0.0f) fx = 0.0f;
			p.ux_vals.push_back(fx);
		}
		tx_id[x_keys[i].idx] = cur_ux;
	}

	p.uy_vals.reserve((size_t)Uy);
	p.uy_start.reserve((size_t)Uy + 1);
	p.orig_t.resize(T);
	p.ux_of.resize(T);
	p.uy_of.resize(T);
	int cur_uy = -1;
	for (unsigned long i = 0; i < T; i++)
	{
		if (i == 0 || y_keys[i].bits != y_keys[i - 1].bits)
		{
			cur_uy++;
			float fy = h_ty[y_keys[i].idx];
			if (fy == 0.0f) fy = 0.0f;
			p.uy_vals.push_back(fy);
			p.uy_start.push_back((int)i);
		}
		const int t = y_keys[i].idx;
		p.orig_t[i] = t;
		p.ux_of[i] = tx_id[t];
		p.uy_of[i] = cur_uy;
	}
	p.uy_start.push_back((int)T);
	p.valid = true;
	return p;
}

struct DevTables
{
	int Ux = 0;
	int Uy = 0;
	unsigned long T = 0;
	int imgX = 0;
	int imgY = 0;
	int maxR = 0;
	const int *d_uy_start = nullptr;
	const int *d_orig_t = nullptr;
	const int *d_ux_of = nullptr;
	const int *d_uy_of = nullptr;
	const float *d_cos_x = nullptr;
	const float *d_sin_x = nullptr;
	const float *d_cos_y_wavg = nullptr;
	const float *d_sin_y_wavg = nullptr;
	const float *d_cos_y_bp = nullptr;
	const float *d_sin_y_bp = nullptr;
};

struct Ctx
{
	bool active = false;
	DevTables dev;
};

inline Ctx &ctx()
{
	static thread_local Ctx c;
	return c;
}

struct CtxGuard
{
	CtxGuard() { ctx() = Ctx(); }
	~CtxGuard() { ctx() = Ctx(); }
	CtxGuard(const CtxGuard &) = delete;
	CtxGuard &operator=(const CtxGuard &) = delete;
};

static __global__ void d9_build_trig_x_kernel(
	const float * __restrict__ ux_vals, int Ux, int imgX,
	float * __restrict__ cos_x, float * __restrict__ sin_x)
{
	const int idx = blockIdx.x * blockDim.x + threadIdx.x;
	const int total = Ux * imgX;
	if (idx >= total) return;
	const int ux = idx / imgX;
	const int x = idx - ux * imgX;
	float s, c;
	__sincosf((float)x * ux_vals[ux], &s, &c);
	cos_x[idx] = c;
	sin_x[idx] = s;
}

static __global__ void d9_build_trig_y_kernel(
	const float * __restrict__ uy_vals, int Uy, int imgY, int maxR,
	float * __restrict__ cos_y_wavg, float * __restrict__ sin_y_wavg,
	float * __restrict__ cos_y_bp, float * __restrict__ sin_y_bp)
{
	const int idx = blockIdx.x * blockDim.x + threadIdx.x;
	const int total = Uy * imgY;
	if (idx >= total) return;
	const int uy = idx / imgY;
	const int y_raw = idx - uy * imgY;
	const float ty = uy_vals[uy];

	// wavg coordinate mapping (matches wavg.cuh:323-331)
	int y_w = y_raw;
	if (y_w > maxR && y_w >= imgY - maxR)
		y_w -= imgY;
	float sw, cw;
	__sincosf((float)y_w * ty, &sw, &cw);
	cos_y_wavg[idx] = cw;
	sin_y_wavg[idx] = sw;

	// BP coordinate mapping (matches BP.cuh:1322-1323)
	int y_b = y_raw;
	if (y_b > imgY / 2)
		y_b -= imgY;
	float sb, cb;
	__sincosf((float)y_b * ty, &sb, &cb);
	cos_y_bp[idx] = cb;
	sin_y_bp[idx] = sb;
}

struct D9HostScratch
{
	static constexpr int kRing = 4;
	unsigned char *h_buf[kRing]    = {nullptr, nullptr, nullptr, nullptr};
	size_t         cap[kRing]      = {0, 0, 0, 0};
	cudaEvent_t    ev[kRing]       = {nullptr, nullptr, nullptr, nullptr};
	bool           ev_armed[kRing] = {false, false, false, false};
	int            dev             = -1;
	unsigned       cursor          = 0;

	D9HostScratch() = default;
	~D9HostScratch() { release(); }
	D9HostScratch(const D9HostScratch &) = delete;
	D9HostScratch &operator=(const D9HostScratch &) = delete;

	void release()
	{
		int prev_dev = -1;
		cudaError_t err = cudaGetDevice(&prev_dev);
		if (err == cudaErrorCudartUnloading)
		{
			for (int i = 0; i < kRing; i++)
			{
				h_buf[i] = nullptr;
				cap[i] = 0;
				ev[i] = nullptr;
				ev_armed[i] = false;
			}
			dev = -1;
			return;
		}
		if (err != cudaSuccess)
		{
			cudaGetLastError();
			prev_dev = -1;
		}
		bool switched = false;
		if (dev >= 0 && prev_dev != dev)
		{
			if (cudaSetDevice(dev) == cudaSuccess)
				switched = true;
			else
				cudaGetLastError();
		}
		for (int i = 0; i < kRing; i++)
		{
			if (ev_armed[i] && ev[i] != nullptr)
			{
				cudaEventSynchronize(ev[i]);
				ev_armed[i] = false;
			}
			if (ev[i] != nullptr)
			{
				cudaEventDestroy(ev[i]);
				ev[i] = nullptr;
			}
			if (h_buf[i] != nullptr)
			{
				cudaFreeHost(h_buf[i]);
				h_buf[i] = nullptr;
			}
			cap[i] = 0;
		}
		if (switched && prev_dev >= 0)
			cudaSetDevice(prev_dev);
		cudaGetLastError();
		dev = -1;
	}

	unsigned char *acquire(int cur_dev, size_t need_bytes, int &slot_out)
	{
		slot_out = -1;
		if (dev != cur_dev)
		{
			release();
			dev = cur_dev;
		}
		const int s = (int)(cursor++ & (unsigned)(kRing - 1));
		if (ev_armed[s] && ev[s] != nullptr)
		{
			if (cudaEventSynchronize(ev[s]) != cudaSuccess)
			{
				cudaGetLastError();
				return nullptr;
			}
			ev_armed[s] = false;
		}
		if (ev[s] == nullptr)
		{
			if (cudaEventCreateWithFlags(&ev[s], cudaEventDisableTiming) != cudaSuccess)
			{
				cudaGetLastError();
				ev[s] = nullptr;
				return nullptr;
			}
		}
		if (cap[s] < need_bytes)
		{
			size_t new_cap = (cap[s] > 0) ? cap[s] : (size_t)4096;
			while (new_cap < need_bytes)
				new_cap = (new_cap < (size_t(1) << 30)) ? (new_cap * 2) : need_bytes;
			if (h_buf[s] != nullptr)
			{
				cudaFreeHost(h_buf[s]);
				h_buf[s] = nullptr;
				cap[s] = 0;
			}
			if (cudaHostAlloc((void **)&h_buf[s], new_cap, cudaHostAllocDefault) != cudaSuccess)
			{
				cudaGetLastError();
				h_buf[s] = nullptr;
				cap[s] = 0;
				return nullptr;
			}
			cap[s] = new_cap;
		}
		slot_out = s;
		return h_buf[s];
	}

	void markInFlight(int slot, cudaStream_t st)
	{
		if (slot >= 0 && slot < kRing && ev[slot] != nullptr)
		{
			if (cudaEventRecord(ev[slot], st) == cudaSuccess)
				ev_armed[slot] = true;
			else
			{
				cudaGetLastError();
				cudaStreamSynchronize(st);
				ev_armed[slot] = false;
			}
		}
	}
};

inline D9HostScratch &hostScratch()
{
	static thread_local D9HostScratch s;
	return s;
}

struct DeviceStorage
{
	AccPtr<int>   d_int_buf;
	AccPtr<float> d_flt_buf;
	DevTables     dev;

	bool build(const HostPlan &hp, int imgX, int imgY, int maxR, AccPtrFactory &ptrFactory)
	{
		if (!hp.valid || imgX <= 0 || imgY <= 0)
			return false;
		const size_t n_uy_start = (size_t)hp.Uy + 1;
		const size_t n_int = n_uy_start + 3 * (size_t)hp.T;
		const size_t n_x = (size_t)hp.Ux * (size_t)imgX;
		const size_t n_y = (size_t)hp.Uy * (size_t)imgY;
		const size_t n_vals = (size_t)hp.Ux + (size_t)hp.Uy;
		const size_t n_flt = n_vals + 2 * n_x + 4 * n_y;

		d_int_buf = ptrFactory.make<int>(n_int);
		d_int_buf.deviceAlloc();
		d_flt_buf = ptrFactory.make<float>(n_flt);
		d_flt_buf.deviceAlloc();

		cudaStream_t st_int = d_int_buf.getStream();
		cudaStream_t st = d_flt_buf.getStream();

		const size_t bytes_int = n_int * sizeof(int);
		const size_t off_flt = (bytes_int + 15u) & ~size_t(15u);
		const size_t bytes_flt = n_vals * sizeof(float);
		const size_t total_bytes = off_flt + bytes_flt;

		int cur_dev = -1;
		if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev < 0)
		{
			cudaGetLastError();
			cur_dev = 0;
		}
		int slot = -1;
		unsigned char *pinned = hostScratch().acquire(cur_dev, total_bytes, slot);
		if (pinned != nullptr)
		{
			int *h_int = reinterpret_cast<int *>(pinned);
			float *h_flt = reinterpret_cast<float *>(pinned + off_flt);
			std::memcpy(h_int, hp.uy_start.data(), n_uy_start * sizeof(int));
			std::memcpy(h_int + n_uy_start, hp.orig_t.data(), (size_t)hp.T * sizeof(int));
			std::memcpy(h_int + n_uy_start + hp.T, hp.ux_of.data(), (size_t)hp.T * sizeof(int));
			std::memcpy(h_int + n_uy_start + 2 * hp.T, hp.uy_of.data(), (size_t)hp.T * sizeof(int));
			std::memcpy(h_flt, hp.ux_vals.data(), (size_t)hp.Ux * sizeof(float));
			std::memcpy(h_flt + hp.Ux, hp.uy_vals.data(), (size_t)hp.Uy * sizeof(float));

			cudaMemcpyAsync(~d_int_buf, h_int, bytes_int, cudaMemcpyHostToDevice, st_int);
			cudaMemcpyAsync(~d_flt_buf, h_flt, bytes_flt, cudaMemcpyHostToDevice, st);
			if (st_int != st)
				cudaStreamSynchronize(st_int);
			hostScratch().markInFlight(slot, st);
		}
		else
		{
			std::vector<int> h_int(n_int);
			std::vector<float> h_flt(n_vals);
			std::memcpy(h_int.data(), hp.uy_start.data(), n_uy_start * sizeof(int));
			std::memcpy(h_int.data() + n_uy_start, hp.orig_t.data(), (size_t)hp.T * sizeof(int));
			std::memcpy(h_int.data() + n_uy_start + hp.T, hp.ux_of.data(), (size_t)hp.T * sizeof(int));
			std::memcpy(h_int.data() + n_uy_start + 2 * hp.T, hp.uy_of.data(), (size_t)hp.T * sizeof(int));
			std::memcpy(h_flt.data(), hp.ux_vals.data(), (size_t)hp.Ux * sizeof(float));
			std::memcpy(h_flt.data() + hp.Ux, hp.uy_vals.data(), (size_t)hp.Uy * sizeof(float));
			cudaMemcpyAsync(~d_int_buf, h_int.data(), bytes_int, cudaMemcpyHostToDevice, st_int);
			cudaMemcpyAsync(~d_flt_buf, h_flt.data(), bytes_flt, cudaMemcpyHostToDevice, st);
			cudaStreamSynchronize(st_int);
			if (st != st_int)
				cudaStreamSynchronize(st);
		}

		const float *d_ux_vals = ~d_flt_buf;
		const float *d_uy_vals = d_ux_vals + hp.Ux;
		float *d_cos_x = (~d_flt_buf) + n_vals;
		float *d_sin_x = d_cos_x + n_x;
		float *d_cos_yw = d_sin_x + n_x;
		float *d_sin_yw = d_cos_yw + n_y;
		float *d_cos_yb = d_sin_yw + n_y;
		float *d_sin_yb = d_cos_yb + n_y;

		d9_build_trig_x_kernel<<<(int)((n_x + 255) / 256), 256, 0, st>>>(d_ux_vals, hp.Ux, imgX, d_cos_x, d_sin_x);
		d9_build_trig_y_kernel<<<(int)((n_y + 255) / 256), 256, 0, st>>>(d_uy_vals, hp.Uy, imgY, maxR, d_cos_yw, d_sin_yw, d_cos_yb, d_sin_yb);

		dev.Ux = hp.Ux;
		dev.Uy = hp.Uy;
		dev.T = hp.T;
		dev.imgX = imgX;
		dev.imgY = imgY;
		dev.maxR = maxR;
		dev.d_uy_start = ~d_int_buf;
		dev.d_orig_t = dev.d_uy_start + n_uy_start;
		dev.d_ux_of = dev.d_orig_t + hp.T;
		dev.d_uy_of = dev.d_ux_of + hp.T;
		dev.d_cos_x = d_cos_x;
		dev.d_sin_x = d_sin_x;
		dev.d_cos_y_wavg = d_cos_yw;
		dev.d_sin_y_wavg = d_sin_yw;
		dev.d_cos_y_bp = d_cos_yb;
		dev.d_sin_y_bp = d_sin_yb;
		return true;
	}
};

template <bool REFCTF, bool DO_SCALE>
__global__ void __launch_bounds__(kBlockThreads)
cuda_kernel_wavg_ref3D_z(
	const XFLOAT * __restrict__ g_eulers,
	AccProjectorKernel projector,
	unsigned image_size,
	unsigned long orientation_num,
	const XFLOAT * __restrict__ g_img_real,
	const XFLOAT * __restrict__ g_img_imag,
	const XFLOAT * __restrict__ g_weights,
	const XFLOAT * __restrict__ g_ctfs,
	XFLOAT *g_wdiff2s_parts,
	XFLOAT *g_wdiff2s_AA,
	XFLOAT *g_wdiff2s_XA,
	XFLOAT weight_norm,
	XFLOAT significant_weight,
	XFLOAT part_scale,
	DevTables tab,
	const unsigned * __restrict__ g_act,
	unsigned n_slots)
{
	__shared__ XFLOAT s_eul[9];
	__shared__ int    s_ux[kBlockThreads];
	__shared__ int    s_uy[kBlockThreads];
	__shared__ float  s_w[kBlockThreads];
	__shared__ int    s_warp_cnt[kBlockThreads / 32];
	__shared__ int    s_total;

	const int tid = threadIdx.x;
	const int lane = tid & 31;
	const int warp = tid >> 5;
	const unsigned slot = blockIdx.x * kBlockThreads + tid;
	const bool in_img = (slot < (g_act != nullptr ? n_slots : image_size));
	const unsigned pixel = in_img ? (g_act != nullptr ? g_act[slot] : slot) : 0u;

	const int imgX = tab.imgX;
	const int imgY = tab.imgY;
	const int maxR = tab.maxR;
	const int x_raw = (int)(pixel % (unsigned)imgX);
	const int y_raw = (int)(pixel / (unsigned)imgX);
	int x_use = x_raw;
	int y_proj = y_raw;
	if (y_raw > maxR)
	{
		if (y_raw >= imgY - maxR)
			y_proj = y_raw - imgY;
		else
			x_use = maxR; // exact wavg.cuh:325-331 corner clamp
	}

	const float img_r = in_img ? (float)g_img_real[pixel] : 0.0f;
	const float img_i = in_img ? (float)g_img_imag[pixel] : 0.0f;
	const float ref_scale = in_img ? (REFCTF ? (float)__ldg(&g_ctfs[pixel]) : (float)part_scale) : 0.0f;
	const double img_mag2 = (double)img_r * (double)img_r + (double)img_i * (double)img_i;
	const float inv_wnorm = 1.0f / (float)weight_norm;

	const unsigned long ori_begin = (orientation_num * (unsigned long)blockIdx.y) / (unsigned long)gridDim.y;
	const unsigned long ori_end   = (orientation_num * (unsigned long)(blockIdx.y + 1)) / (unsigned long)gridDim.y;

	double acc_parts = 0.0, acc_XA = 0.0, acc_AA = 0.0;

	for (unsigned long o = ori_begin; o < ori_end; o++)
	{
		if (o > ori_begin)
			__syncthreads(); // prevent WAR hazard on s_eul against previous orientation's project3Dmodel()
		if (tid < 9)
			s_eul[tid] = g_eulers[o * 9ul + tid];
		__syncthreads();

		// Order-preserving warp-ballot compaction across 128-translation tiles (all FP32 FMAs; zero atomics)
		const float *w_row = g_weights + o * tab.T;
		float Zr = 0.0f, Zi = 0.0f, W = 0.0f;
		int cur_uy = -1;
		float Zx_r = 0.0f, Zx_i = 0.0f, Wy = 0.0f;

		for (unsigned long base = 0; base < tab.T; base += kBlockThreads)
		{
			const unsigned long p = base + (unsigned long)tid;
			float wv = 0.0f;
			int sig = 0;
			if (p < tab.T)
			{
				const float w = w_row[tab.d_orig_t[p]];
				if (w >= significant_weight)
				{
					sig = 1;
					wv = w * inv_wnorm;
				}
			}
			const unsigned mask = __ballot_sync(0xffffffffu, sig);
			const int wcnt = __popc(mask);
			const int woff = __popc(mask & ((1u << lane) - 1u));
			if (lane == 0) s_warp_cnt[warp] = wcnt;
			__syncthreads();
			int base_off = 0;
			for (int w = 0; w < warp; w++) base_off += s_warp_cnt[w];
			if (tid == 0)
			{
				int tot = 0;
				for (int w = 0; w < kBlockThreads / 32; w++) tot += s_warp_cnt[w];
				s_total = tot;
			}
			if (sig)
			{
				const int dst = base_off + woff;
				s_ux[dst] = tab.d_ux_of[p];
				s_uy[dst] = tab.d_uy_of[p];
				s_w[dst] = wv;
			}
			__syncthreads();
			const int nsig = s_total;
			if (in_img && nsig > 0)
			{
				for (int k = 0; k < nsig; k++)
				{
					const int uy = s_uy[k];
					if (uy != cur_uy)
					{
						if (cur_uy >= 0)
						{
							const int yidx = cur_uy * imgY + y_raw;
							const float cy = __ldg(&tab.d_cos_y_wavg[yidx]);
							const float sy = __ldg(&tab.d_sin_y_wavg[yidx]);
							Zr = fmaf(Zx_r, cy, fmaf(-Zx_i, sy, Zr));
							Zi = fmaf(Zx_r, sy, fmaf(Zx_i, cy, Zi));
							W += Wy;
						}
						cur_uy = uy;
						Zx_r = 0.0f;
						Zx_i = 0.0f;
						Wy = 0.0f;
					}
					const int ux = s_ux[k];
					const float wk = s_w[k];
					const int xidx = ux * imgX + x_use;
					Zx_r = fmaf(wk, __ldg(&tab.d_cos_x[xidx]), Zx_r);
					Zx_i = fmaf(wk, __ldg(&tab.d_sin_x[xidx]), Zx_i);
					Wy += wk;
				}
			}
			__syncthreads();
		}
		if (in_img && cur_uy >= 0)
		{
			const int yidx = cur_uy * imgY + y_raw;
			const float cy = __ldg(&tab.d_cos_y_wavg[yidx]);
			const float sy = __ldg(&tab.d_sin_y_wavg[yidx]);
			Zr = fmaf(Zx_r, cy, fmaf(-Zx_i, sy, Zr));
			Zi = fmaf(Zx_r, sy, fmaf(Zx_i, cy, Zi));
			W += Wy;
		}

		if (in_img && W > 0.0f)
		{
			XFLOAT rr_f, ri_f;
			projector.project3Dmodel(
				x_use, y_proj,
				s_eul[0], s_eul[1],
				s_eul[3], s_eul[4],
				s_eul[6], s_eul[7],
				rr_f, ri_f);
			const double rr = (double)rr_f * (double)ref_scale;
			const double ri = (double)ri_f * (double)ref_scale;
			const double iz_r = (double)img_r * (double)Zr - (double)img_i * (double)Zi;
			const double iz_i = (double)img_r * (double)Zi + (double)img_i * (double)Zr;
			const double ref_mag2 = rr * rr + ri * ri;
			const double xa = rr * iz_r + ri * iz_i;
			double d2 = (double)W * (ref_mag2 + img_mag2) - 2.0 * xa;
			if (d2 < 0.0) d2 = 0.0;
			acc_parts += d2;
			if (DO_SCALE)
			{
				acc_XA += xa;
				acc_AA += (double)W * ref_mag2;
			}
		}
	}

	if (in_img)
	{
		if (acc_parts != 0.0)
			atomicAdd(&g_wdiff2s_parts[pixel], (XFLOAT)acc_parts);
		if (DO_SCALE)
		{
			if (acc_XA != 0.0) atomicAdd(&g_wdiff2s_XA[pixel], (XFLOAT)acc_XA);
			if (acc_AA != 0.0) atomicAdd(&g_wdiff2s_AA[pixel], (XFLOAT)acc_AA);
		}
	}
}

template <bool CTF_PREMULTIPLIED>
__global__ void __launch_bounds__(kBlockThreads)
cuda_kernel_backproject3D_z(
	const XFLOAT * __restrict__ g_img_real,
	const XFLOAT * __restrict__ g_img_imag,
	const XFLOAT * __restrict__ g_weights,
	const XFLOAT * __restrict__ g_Minvsigma2s,
	const XFLOAT * __restrict__ g_ctfs,
	unsigned long orientation_num,
	XFLOAT significant_weight,
	XFLOAT weight_norm,
	const XFLOAT * __restrict__ g_eulers,
	XFLOAT *g_model_real,
	XFLOAT *g_model_imag,
	XFLOAT *g_model_weight,
	int max_r2,
	XFLOAT padding_factor,
	unsigned img_x,
	unsigned img_y,
	unsigned img_xy,
	unsigned mdl_x,
	unsigned mdl_y,
	int mdl_inity,
	int mdl_initz,
	DevTables tab,
	const bpcompact::BpCompactPlane * __restrict__ d_planes = nullptr)
{
	__shared__ XFLOAT s_eul[6];
	__shared__ int    s_ux[kBlockThreads];
	__shared__ int    s_uy[kBlockThreads];
	__shared__ float  s_w[kBlockThreads];
	__shared__ int    s_warp_cnt[kBlockThreads / 32];
	__shared__ int    s_total;

	const int tid = threadIdx.x;
	const int lane = tid & 31;
	const int warp = tid >> 5;
	const unsigned pixel = blockIdx.x * kBlockThreads + tid;
	const bool in_img = (pixel < img_xy);
	const unsigned px = in_img ? pixel : 0u;
	const int x = (int)(px % img_x);
	const int y_raw = (int)(px / img_x);
	const int y = (y_raw > (int)(img_y / 2)) ? (y_raw - (int)img_y) : y_raw;

	const XFLOAT max_r2_vol = (XFLOAT)max_r2 * padding_factor * padding_factor;
	// Anisotropic-mag-safe min_scale2 matching BP8 (BP.cuh:1327-1337)
	XFLOAT min_scale2 = (XFLOAT)1.0;
	if (orientation_num > 0)
	{
		const XFLOAT e0 = g_eulers[0], e1 = g_eulers[1], e3 = g_eulers[3], e4 = g_eulers[4], e6 = g_eulers[6], e7 = g_eulers[7];
		const XFLOAT ga = e0 * e0 + e3 * e3 + e6 * e6;
		const XFLOAT gd = e1 * e1 + e4 * e4 + e7 * e7;
		const XFLOAT gb = e0 * e1 + e3 * e4 + e6 * e7;
		const XFLOAT gdiff = ga - gd;
		const XFLOAT disc = sqrtf(fmaxf(0.0f, gdiff * gdiff + 4.0f * gb * gb));
		const XFLOAT lmin = fmaxf(0.0f, 0.5f * (ga + gd - disc));
		min_scale2 = fminf((XFLOAT)1.0, lmin);
	}
	const bool maybe_inside = in_img && (((XFLOAT)(x * x + y * y) * padding_factor * padding_factor * min_scale2) <= max_r2_vol * (XFLOAT)1.001 + (XFLOAT)2.0);
	// Outside-sphere block early exit (~21.5% corner blocks exit before orientation loop)
	if (!__syncthreads_or(maybe_inside))
		return;

	const XFLOAT minvsigma2 = maybe_inside ? g_Minvsigma2s[px] : (XFLOAT)0.0;
	const XFLOAT ctf = maybe_inside ? g_ctfs[px] : (XFLOAT)0.0;
	const XFLOAT img_r = maybe_inside ? g_img_real[px] : (XFLOAT)0.0;
	const XFLOAT img_i = maybe_inside ? g_img_imag[px] : (XFLOAT)0.0;
	const XFLOAT bp_scale = CTF_PREMULTIPLIED ? minvsigma2 : (ctf * minvsigma2);
	const float inv_wnorm = 1.0f / (float)weight_norm;
	const size_t mdl_xy = (size_t)mdl_x * (size_t)mdl_y;

	// Lean 1-cell register cache across orientations (72 regs, 0 spills)
	bool have = false;
	size_t cur_i000 = 0;
	XFLOAT acc_r[8], acc_i[8], acc_w[8];
#pragma unroll
	for (int k = 0; k < 8; k++) { acc_r[k] = 0.0f; acc_i[k] = 0.0f; acc_w[k] = 0.0f; }

	auto flushCell = [&]() {
		if (!have) return;
		size_t idx[8];
		if (d_planes != nullptr)
		{
			int fx0, fy0, fz0;
			bpcompact::unpackCellKey(cur_i000, fx0, fy0, fz0);
			bpcompact::bpCompactCellIndices(fx0, fy0, fz0, d_planes, idx);
		}
		else
		{
			const size_t i000 = cur_i000;
			const size_t i010 = i000 + (size_t)mdl_x;
			const size_t i100 = i000 + mdl_xy;
			const size_t i110 = i100 + (size_t)mdl_x;
			idx[0] = i000; idx[1] = i000 + 1;
			idx[2] = i010; idx[3] = i010 + 1;
			idx[4] = i100; idx[5] = i100 + 1;
			idx[6] = i110; idx[7] = i110 + 1;
		}
#pragma unroll
		for (int k = 0; k < 8; k++)
		{
			if (acc_w[k] != 0.0f)
			{
				atomicAdd(&g_model_real[idx[k]], acc_r[k]);
				atomicAdd(&g_model_imag[idx[k]], acc_i[k]);
				atomicAdd(&g_model_weight[idx[k]], acc_w[k]);
			}
			acc_r[k] = 0.0f; acc_i[k] = 0.0f; acc_w[k] = 0.0f;
		}
		have = false;
	};

	const unsigned long ori_begin = (orientation_num * (unsigned long)blockIdx.y) / (unsigned long)gridDim.y;
	const unsigned long ori_end   = (orientation_num * (unsigned long)(blockIdx.y + 1)) / (unsigned long)gridDim.y;

	for (unsigned long o = ori_begin; o < ori_end; o++)
	{
		if (tid < 6)
		{
			const int c = (tid < 2) ? tid : ((tid < 4) ? (tid + 1) : (tid + 2));
			s_eul[tid] = g_eulers[o * 9ul + (unsigned long)c];
		}
		__syncthreads();

		const float *w_row = g_weights + o * tab.T;
		XFLOAT xp = 0.0f, yp = 0.0f, zp = 0.0f;
		bool inside = false;
		if (maybe_inside)
		{
			xp = (s_eul[0] * x + s_eul[1] * y) * padding_factor;
			yp = (s_eul[2] * x + s_eul[3] * y) * padding_factor;
			zp = (s_eul[4] * x + s_eul[5] * y) * padding_factor;
			inside = ((xp * xp + yp * yp + zp * zp) <= max_r2_vol);
		}

		// Order-preserving warp-ballot compaction across 128-translation tiles (100% FP32 FMAs; zero atomics)
		float Zr = 0.0f, Zi = 0.0f, W = 0.0f;
		int cur_uy = -1;
		float Zx_r = 0.0f, Zx_i = 0.0f, Wy = 0.0f;

		for (unsigned long base = 0; base < tab.T; base += kBlockThreads)
		{
			const unsigned long p = base + (unsigned long)tid;
			float wv = 0.0f;
			int sig = 0;
			if (p < tab.T)
			{
				const float w = w_row[tab.d_orig_t[p]];
				if (w >= significant_weight)
				{
					sig = 1;
					wv = w * inv_wnorm;
				}
			}
			const unsigned mask = __ballot_sync(0xffffffffu, sig);
			const int wcnt = __popc(mask);
			const int woff = __popc(mask & ((1u << lane) - 1u));
			if (lane == 0) s_warp_cnt[warp] = wcnt;
			__syncthreads();
			int base_off = 0;
			for (int w = 0; w < warp; w++) base_off += s_warp_cnt[w];
			if (tid == 0)
			{
				int tot = 0;
				for (int w = 0; w < kBlockThreads / 32; w++) tot += s_warp_cnt[w];
				s_total = tot;
			}
			if (sig)
			{
				const int dst = base_off + woff;
				s_ux[dst] = tab.d_ux_of[p];
				s_uy[dst] = tab.d_uy_of[p];
				s_w[dst] = wv;
			}
			__syncthreads();
			const int nsig = s_total;
			if (inside && nsig > 0)
			{
				for (int k = 0; k < nsig; k++)
				{
					const int uy = s_uy[k];
					if (uy != cur_uy)
					{
						if (cur_uy >= 0)
						{
							const int yidx = cur_uy * (int)img_y + y_raw;
							const float cy = __ldg(&tab.d_cos_y_bp[yidx]);
							const float sy = __ldg(&tab.d_sin_y_bp[yidx]);
							Zr = fmaf(Zx_r, cy, fmaf(-Zx_i, sy, Zr));
							Zi = fmaf(Zx_r, sy, fmaf(Zx_i, cy, Zi));
							W += Wy;
						}
						cur_uy = uy;
						Zx_r = 0.0f;
						Zx_i = 0.0f;
						Wy = 0.0f;
					}
					const int ux = s_ux[k];
					const float wk = s_w[k];
					const int xidx = ux * (int)img_x + x;
					Zx_r = fmaf(wk, __ldg(&tab.d_cos_x[xidx]), Zx_r);
					Zx_i = fmaf(wk, __ldg(&tab.d_sin_x[xidx]), Zx_i);
					Wy += wk;
				}
			}
			__syncthreads();
		}
		if (inside && cur_uy >= 0)
		{
			const int yidx = cur_uy * (int)img_y + y_raw;
			const float cy = __ldg(&tab.d_cos_y_bp[yidx]);
			const float sy = __ldg(&tab.d_sin_y_bp[yidx]);
			Zr = fmaf(Zx_r, cy, fmaf(-Zx_i, sy, Zr));
			Zi = fmaf(Zx_r, sy, fmaf(Zx_i, cy, Zi));
			W += Wy;
		}

		if (inside && W > 0.0f)
		{
			const XFLOAT Fweight = W * bp_scale * ctf;
			if (Fweight > (XFLOAT)0.0)
			{
				XFLOAT real = (img_r * Zr - img_i * Zi) * bp_scale;
				XFLOAT imag = (img_r * Zi + img_i * Zr) * bp_scale;
				if (xp < (XFLOAT)0.0)
				{
					xp = -xp; yp = -yp; zp = -zp;
					imag = -imag;
				}
				const int x0 = (int)floorf(xp);
				const XFLOAT fx = xp - (XFLOAT)x0;
				int y0 = (int)floorf(yp);
				const XFLOAT fy = yp - (XFLOAT)y0;
				y0 -= mdl_inity;
				int z0 = (int)floorf(zp);
				const XFLOAT fz = zp - (XFLOAT)z0;
				z0 -= mdl_initz;

				const size_t i000 = (d_planes != nullptr)
						? bpcompact::packCellKey(x0, y0, z0)
						: ((size_t)z0 * mdl_xy + (size_t)y0 * (size_t)mdl_x + (size_t)x0);
				if (have && cur_i000 != i000)
					flushCell();
				cur_i000 = i000;
				have = true;

				const XFLOAT mfx = (XFLOAT)1.0 - fx;
				const XFLOAT mfy = (XFLOAT)1.0 - fy;
				const XFLOAT mfz = (XFLOAT)1.0 - fz;
				const XFLOAT dd[8] = {
					mfz * mfy * mfx, mfz * mfy * fx,
					mfz * fy  * mfx, mfz * fy  * fx,
					fz  * mfy * mfx, fz  * mfy * fx,
					fz  * fy  * mfx, fz  * fy  * fx
				};
#pragma unroll
				for (int k = 0; k < 8; k++)
				{
					acc_r[k] += dd[k] * real;
					acc_i[k] += dd[k] * imag;
					acc_w[k] += dd[k] * Fweight;
				}
			}
		}
	}
	flushCell();
}

// Occupancy- and L2-aware gridDim.y policy mirroring BP8 H13:
// eliminates cross-blockIdx.y atomic contention when npxb already saturates the GPU,
// and caps ny to 4 on small-L2 GPUs (16 on >=32 MiB L2 Ada/Blackwell) to preserve L2 locality.
inline unsigned computeOccNy(unsigned npxb, unsigned long orientation_num, int dev, int bps)
{
	if (orientation_num <= 1ul || npxb == 0u)
		return 1u;
	const relion_cuda::DeviceProfile &prof = relion_cuda::getDeviceProfile(dev);
	const unsigned resident = (unsigned)std::max(1, prof.smCount * std::max(1, bps));
	unsigned ny = 1u;
	if (npxb < resident)
	{
		const unsigned max_ny_cap = relion_cuda::isMidOrLargeL2(prof) ? 16u : 4u;
		const unsigned long occ_cap = (4ul * (unsigned long)resident + (unsigned long)npxb - 1ul) / (unsigned long)npxb;
		const unsigned long ori_cap = std::max<unsigned long>(1ul, orientation_num / 8ul);
		ny = (unsigned)std::min<unsigned long>((unsigned long)max_ny_cap, std::min(occ_cap, ori_cap));
	}
	if ((unsigned long)ny > orientation_num)
		ny = (unsigned)orientation_num;
	if (ny < 1u)
		ny = 1u;
	return ny;
}

template <bool REFCTF, bool DO_SCALE>
inline unsigned chooseNyWavg(unsigned npxb, unsigned long orientation_num)
{
	if (orientation_num <= 1ul || npxb == 0u)
		return 1u;
	int dev = -1;
	if (cudaGetDevice(&dev) != cudaSuccess || dev < 0)
	{
		cudaGetLastError();
		dev = 0;
	}
	static std::atomic<int> bps_cache[64];
	int bps = (dev >= 0 && dev < 64) ? bps_cache[dev].load(std::memory_order_relaxed) : 0;
	if (bps <= 0)
	{
		int q = 1;
		if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&q, cuda_kernel_wavg_ref3D_z<REFCTF, DO_SCALE>, kBlockThreads, 0) != cudaSuccess || q <= 0)
		{
			cudaGetLastError();
			q = 1;
		}
		bps = q;
		if (dev >= 0 && dev < 64)
			bps_cache[dev].store(bps, std::memory_order_relaxed);
	}
	return computeOccNy(npxb, orientation_num, dev, bps);
}

template <bool CTF_PREMULTIPLIED>
inline unsigned chooseNyBp(unsigned npxb, unsigned long orientation_num)
{
	if (orientation_num <= 1ul || npxb == 0u)
		return 1u;
	int dev = -1;
	if (cudaGetDevice(&dev) != cudaSuccess || dev < 0)
	{
		cudaGetLastError();
		dev = 0;
	}
	static std::atomic<int> bps_cache[64];
	int bps = (dev >= 0 && dev < 64) ? bps_cache[dev].load(std::memory_order_relaxed) : 0;
	if (bps <= 0)
	{
		int q = 1;
		if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&q, cuda_kernel_backproject3D_z<CTF_PREMULTIPLIED>, kBlockThreads, 0) != cudaSuccess || q <= 0)
		{
			cudaGetLastError();
			q = 1;
		}
		bps = q;
		if (dev >= 0 && dev < 64)
			bps_cache[dev].store(bps, std::memory_order_relaxed);
	}
	return computeOccNy(npxb, orientation_num, dev, bps);
}

} // namespace d9z

#endif // D9_SUMS_Z_CUH_
