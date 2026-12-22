// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#ifndef E3_BP8_INNER_CUH_
#define E3_BP8_INNER_CUH_
/*
 * E3: L2-Resident Inner-Sphere Accumulator for BP8 3D back-projection.
 *
 * Low-frequency Fourier cells (x0 in [0, inR), y0_phys in [-inR, inR), z0_phys in [-inR, inR))
 * receive the heaviest atomic scatter contention across orientations and concurrent streams.
 * Routing those cells into a compact AoS float4(real, imag, weight, 0) buffer sized to stay
 * within L2/4 eliminates scattered DRAM RMW atomics on three separate volumes and optionally
 * replicates the inner buffer (inRep in {1, 2, 4}) to further reduce per-address contention.
 *
 * At volume completion (after device/stream sync), e3_flush_inner_to_mdl_kernel folds all
 * replicas into d_mdlReal/Imag/Weight in a single bijective, atomic-free pass and zeroes
 * d_inner in place so repeated flushes are bitwise idempotent.
 *
 * Runtime controls:
 *   RELION_E3_BP8_INNER     : 0 = off, 1 = on (default), 2 = live self-check vs baseline BP8
 *   RELION_E3_BP8_INNER_R   : inner box half-radius R (default 16, clamped 0..32)
 *   RELION_E3_BP8_INNER_REP : replica count (default 1, allowed 1, 2, 4)
 */

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include "src/acc/cuda/bp_compact.h"

namespace e3inner {

static_assert(sizeof(size_t) == 8, "e3inner requires 64-bit size_t for MSB cell tagging");

static constexpr size_t kInnerBit = (size_t)1 << 63;

inline int mode()
{
	static const int m = []() {
		const char *e = std::getenv("RELION_E3_BP8_INNER");
		if (e == nullptr || *e == '\0')
			return 1;
		int v = std::atoi(e);
		if (v < 0) v = 0;
		if (v > 2) v = 2;
		return v;
	}();
	return m;
}

inline bool rExplicitlySet()
{
	static const bool set = []() {
		const char *e = std::getenv("RELION_E3_BP8_INNER_R");
		return (e != nullptr && *e != '\0');
	}();
	return set;
}

inline int requestedR()
{
	static const int r = []() {
		const char *e = std::getenv("RELION_E3_BP8_INNER_R");
		int v = (e != nullptr && *e != '\0') ? std::atoi(e) : 16;
		if (v < 0) v = 0;
		if (v > 32) v = 32;
		return v;
	}();
	return r;
}

inline int cachedL2Bytes(int device_id)
{
	static std::atomic<int> l2_cache[64];
	int dev = device_id;
	if (dev < 0)
	{
		if (cudaGetDevice(&dev) != cudaSuccess)
			dev = 0;
	}
	if (dev >= 0 && dev < 64)
	{
		int cached = l2_cache[dev].load(std::memory_order_relaxed);
		if (cached > 0)
			return cached;
	}
	int queried = 0;
	int l2_bytes = (cudaDeviceGetAttribute(&queried, cudaDevAttrL2CacheSize, dev) == cudaSuccess && queried > 0)
		? queried : (4 * 1024 * 1024);
	if (dev >= 0 && dev < 64)
		l2_cache[dev].store(l2_bytes, std::memory_order_relaxed);
	return l2_bytes;
}

inline bool repExplicitlySet()
{
	static const bool set = []() {
		const char *e = std::getenv("RELION_E3_BP8_INNER_REP");
		return (e != nullptr && *e != '\0');
	}();
	return set;
}

inline int requestedRep()
{
	static const int rep = []() {
		const char *e = std::getenv("RELION_E3_BP8_INNER_REP");
		int v = (e != nullptr && *e != '\0') ? std::atoi(e) : 1;
		if (v >= 4) return 4;
		if (v >= 2) return 2;
		return 1;
	}();
	return rep;
}

inline size_t innerVolumeSize(int R)
{
	if (R <= 0)
		return 0;
	const size_t nx = (size_t)(R + 1);
	const size_t ny = (size_t)(2 * R + 1);
	return nx * ny * ny;
}

inline void computeInnerDimsWithParams(
		int mdlX,
		int mdlInitY,
		int mdlInitZ,
		int mdlZ,
		int nr_bproj,
		int device_id,
		int reqR,
		int reqRep,
		bool repForced,
		int &outR,
		int &outRep,
		size_t &outXYZ,
		int l2BytesOverride = 0,
		int mdlY = 0)
{
	outR = 0;
	outRep = 1;
	outXYZ = 0;

	if (mdlZ <= 1 || nr_bproj <= 0 || reqR < 4)
		return;

	int clampedReqR = reqR;
	if (clampedReqR > 32)
		clampedReqR = 32;

	int max_r_geom = std::min(mdlX - 2, std::min(-mdlInitY - 1, -mdlInitZ - 1));
	max_r_geom = std::min(max_r_geom, mdlZ + mdlInitZ - 1);
	if (mdlY > 0)
		max_r_geom = std::min(max_r_geom, mdlY + mdlInitY - 1);
	int R = std::min(clampedReqR, max_r_geom);
	if (R < 4)
		return;

	int rep = (reqRep >= 4) ? 4 : ((reqRep >= 2) ? 2 : 1);
	if (rep > 1 && nr_bproj > 2 && !repForced)
		rep = 1;

	int l2_bytes = l2BytesOverride;
	if (l2_bytes <= 0)
		l2_bytes = cachedL2Bytes(device_id);

	const size_t budget = (size_t)l2_bytes / 4;
	const size_t nb = (size_t)nr_bproj;
	auto fits = [&](int r_val, int rep_val) -> bool {
		if (r_val <= 0)
			return true;
		const size_t xyz = innerVolumeSize(r_val);
		const size_t per_bproj = (size_t)rep_val * xyz * sizeof(float4);
		if (per_bproj > budget / nb)
			return false;
		return nb * per_bproj <= budget;
	};

	// First step rep down: 4 -> 2 -> 1
	while (rep > 1 && !fits(R, rep))
		rep = (rep >= 4) ? 2 : 1;

	// Then step R down: R -> min(R - 1, 16) -> 12 -> 8 -> 0
	if (!fits(R, rep))
	{
		const int cand1 = std::min(R - 1, 16);
		const int ladder[4] = { cand1, 12, 8, 0 };
		int chosen = 0;
		for (int i = 0; i < 4; ++i)
		{
			const int c = ladder[i];
			if (c >= R)
				continue;
			if (c > 0 && c < 4)
				continue;
			if (c == 0 || fits(c, rep))
			{
				chosen = c;
				break;
			}
		}
		R = chosen;
	}

	if (R < 4)
		return;

	outR = R;
	outRep = rep;
	outXYZ = innerVolumeSize(R);
}

inline void computeInnerDims(
		int mdlX,
		int mdlInitY,
		int mdlInitZ,
		int mdlZ,
		int nr_bproj,
		int device_id,
		int &outR,
		int &outRep,
		size_t &outXYZ,
		int mdlY = 0)
{
	if (mode() == 0)
	{
		outR = 0;
		outRep = 1;
		outXYZ = 0;
		return;
	}
	computeInnerDimsWithParams(
			mdlX, mdlInitY, mdlInitZ, mdlZ, nr_bproj, device_id,
			requestedR(), requestedRep(), repExplicitlySet(),
			outR, outRep, outXYZ, 0, mdlY);
}

#ifdef __CUDACC__

__device__ __forceinline__ bool isInnerCell(int x0, int y0_phys, int z0_phys, int inR)
{
	return (inR > 0) &&
	       ((unsigned)x0 < (unsigned)inR) &&
	       ((unsigned)(y0_phys + inR) < (unsigned)(2 * inR)) &&
	       ((unsigned)(z0_phys + inR) < (unsigned)(2 * inR));
}

__device__ __forceinline__ size_t encodeInnerBase(int x0, int y0_phys, int z0_phys, int inR)
{
	return (((size_t)(z0_phys + inR) * (size_t)(2 * inR + 1) + (size_t)(y0_phys + inR)) *
	        (size_t)(inR + 1) + (size_t)x0) | kInnerBit;
}

__device__ __forceinline__ int selectReplica(int inRep)
{
	if (inRep <= 1)
		return 0;
	// Spread across both orientation grid slices (blockIdx.y) and warps while keeping
	// threads within the same warp on the same replica for coalesced L2 writes.
	return (int)((blockIdx.y ^ (threadIdx.x >> 5)) & (unsigned)(inRep - 1));
}

__device__ __forceinline__ void scatterCellInner(
		size_t tagged_i000,
		const float *acc_r,
		const float *acc_i,
		const float *acc_w,
		float4 *g_inner,
		int inR,
		size_t inXYZ,
		int rep_idx)
{
	const size_t i000 = (tagged_i000 & ~kInnerBit) + (size_t)rep_idx * inXYZ;
	const size_t in_x = (size_t)(inR + 1);
	const size_t in_xy = in_x * (size_t)(2 * inR + 1);
	const size_t i010 = i000 + in_x;
	const size_t i100 = i000 + in_xy;
	const size_t i110 = i100 + in_x;
	const size_t idx[8] = { i000, i000 + 1, i010, i010 + 1, i100, i100 + 1, i110, i110 + 1 };
#pragma unroll
	for (int k = 0; k < 8; k++)
	{
		if (acc_w[k] != 0.0f || acc_r[k] != 0.0f || acc_i[k] != 0.0f)
		{
			atomicAdd(&g_inner[idx[k]].x, acc_r[k]);
			atomicAdd(&g_inner[idx[k]].y, acc_i[k]);
			atomicAdd(&g_inner[idx[k]].z, acc_w[k]);
		}
	}
}

__device__ __forceinline__ void scatterCellRouted(
		size_t base,
		size_t mdl_x,
		size_t mdl_xy,
		const float *acc_r,
		const float *acc_i,
		const float *acc_w,
		float *g_r,
		float *g_i,
		float *g_w,
		float4 *g_inner,
		int inR,
		size_t inXYZ,
		int rep_idx,
		const bpcompact::BpCompactPlane * __restrict__ d_planes = nullptr)
{
	if (g_inner != nullptr && (base & kInnerBit))
	{
		scatterCellInner(base, acc_r, acc_i, acc_w, g_inner, inR, inXYZ, rep_idx);
	}
	else
	{
		size_t idx[8];
		if (d_planes != nullptr)
		{
			int x0, y0, z0;
			bpcompact::unpackCellKey(base, x0, y0, z0);
			bpcompact::bpCompactCellIndices(x0, y0, z0, d_planes, idx);
		}
		else
		{
			const size_t i010 = base + mdl_x;
			const size_t i100 = base + mdl_xy;
			const size_t i110 = i100 + mdl_x;
			idx[0] = base;     idx[1] = base + 1;
			idx[2] = i010;     idx[3] = i010 + 1;
			idx[4] = i100;     idx[5] = i100 + 1;
			idx[6] = i110;     idx[7] = i110 + 1;
		}
#pragma unroll
		for (int k = 0; k < 8; k++)
		{
			if (acc_w[k] != 0.0f || acc_r[k] != 0.0f || acc_i[k] != 0.0f)
			{
				atomicAdd(&g_r[idx[k]], acc_r[k]);
				atomicAdd(&g_i[idx[k]], acc_i[k]);
				atomicAdd(&g_w[idx[k]], acc_w[k]);
			}
		}
	}
}

static __global__ void e3_flush_inner_to_mdl_kernel(
		float4 * __restrict__ d_inner,
		int inR,
		int inRep,
		size_t inXYZ,
		float * __restrict__ d_mdlReal,
		float * __restrict__ d_mdlImag,
		float * __restrict__ d_mdlWeight,
		size_t mdlX,
		size_t mdlXY,
		int mdlInitY,
		int mdlInitZ,
		const bpcompact::BpCompactPlane * __restrict__ d_planes = nullptr)
{
	const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= inXYZ)
		return;

	float sx = 0.0f, sy = 0.0f, sz = 0.0f;
	const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
	for (int rep = 0; rep < inRep; ++rep)
	{
		const size_t off = (size_t)rep * inXYZ + idx;
		const float4 v = d_inner[off];
		sx += v.x;
		sy += v.y;
		sz += v.z;
		d_inner[off] = zero4;
	}

	if (sx == 0.0f && sy == 0.0f && sz == 0.0f)
		return;

	const size_t inX = (size_t)(inR + 1);
	const size_t inY = (size_t)(2 * inR + 1);
	const size_t ix = idx % inX;
	const size_t tmp = idx / inX;
	const size_t iy = tmp % inY;
	const size_t iz = tmp / inY;

	const int y_mdl = (int)iy - inR - mdlInitY;
	const int z_mdl = (int)iz - inR - mdlInitZ;
	const size_t dst = (d_planes != nullptr)
			? bpcompact::bpCompactIndex((int)ix, y_mdl, z_mdl, d_planes)
			: ((size_t)z_mdl * mdlXY + (size_t)y_mdl * mdlX + ix);

	d_mdlReal[dst]   += sx;
	d_mdlImag[dst]   += sy;
	d_mdlWeight[dst] += sz;
}

inline cudaError_t launchFlushInnerToMdl(
		float4 *d_inner,
		int inR,
		int inRep,
		size_t inXYZ,
		float *d_mdlReal,
		float *d_mdlImag,
		float *d_mdlWeight,
		size_t mdlX,
		size_t mdlXY,
		int mdlInitY,
		int mdlInitZ,
		cudaStream_t stream = 0,
		const bpcompact::BpCompactPlane *d_planes = nullptr)
{
	if (d_inner == nullptr || inR <= 0 || inRep <= 0 || inXYZ == 0 ||
	    d_mdlReal == nullptr || d_mdlImag == nullptr || d_mdlWeight == nullptr)
		return cudaSuccess;

	constexpr int kBlock = 256;
	const unsigned grid = (unsigned)((inXYZ + (size_t)kBlock - 1) / (size_t)kBlock);
	e3_flush_inner_to_mdl_kernel<<<grid, kBlock, 0, stream>>>(
			d_inner, inR, inRep, inXYZ,
			d_mdlReal, d_mdlImag, d_mdlWeight,
			mdlX, mdlXY, mdlInitY, mdlInitZ, d_planes);
	return cudaGetLastError();
}

#endif /* __CUDACC__ */

} // namespace e3inner

#endif /* E3_BP8_INNER_CUH_ */
