// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#ifndef BP_COMPACT_H_
#define BP_COMPACT_H_

/*
 * Z-Plane Compact Device Back-Projector (RELION_BP_COMPACT=0|1|2).
 *
 * 3D Fourier back-projection only splats within a sphere of radius
 * R_vol = maxR * padding_factor (plus 1 voxel for trilinear floor+1 corners).
 * Dense 3D back-projector cubes waste ~47% of VRAM and D2H bandwidth on corner
 * voxels that are mathematically guaranteed to remain exact 0.0f.
 *
 * Each Z plane stores a tight 2D bounding rectangle x in [0, x_count),
 * y in [y_min, y_max] with row pitch x_pitch rounded up to a multiple of 8 floats
 * (32 bytes) and 64-bit offsets so even huge boxes (e.g. ori_size=1280, pf=2)
 * never overflow 32-bit offsets.
 *
 * Pure C++17 host structs/builder/expanders compile cleanly in both CUDA and
 * non-CUDA .cpp / Catch2 translation units; CUDA device indexing helpers are
 * enabled under __CUDACC__.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace bpcompact {

static_assert(sizeof(size_t) == 8, "bpcompact requires 64-bit size_t");

struct alignas(16) BpCompactPlane
{
	uint64_t offset;
	int32_t  y_min;
	int32_t  x_pitch;
};

static_assert(sizeof(BpCompactPlane) == 16, "BpCompactPlane must be 16 bytes");
static_assert(alignof(BpCompactPlane) == 16, "BpCompactPlane must be 16-byte aligned");
static_assert(offsetof(BpCompactPlane, offset) == 0, "BpCompactPlane::offset must be at offset 0");
static_assert(offsetof(BpCompactPlane, y_min) == 8, "BpCompactPlane::y_min must be at offset 8");
static_assert(offsetof(BpCompactPlane, x_pitch) == 12, "BpCompactPlane::x_pitch must be at offset 12");

struct BpCompactHostPlane
{
	uint64_t offset;
	int32_t  y_min;
	int32_t  y_max;
	int32_t  x_count;
	int32_t  x_pitch;
};

struct BpCompactPlan
{
	std::vector<BpCompactPlane>     dev_planes;
	std::vector<BpCompactHostPlane> host_planes;
	size_t compact_xyz = 0;
	bool   eligible    = false;
};

inline BpCompactPlan buildBpCompactPlan(
		int mdlX,
		int mdlY,
		int mdlZ,
		int mdlInitY,
		int mdlInitZ,
		int maxR,
		double padding_factor)
{
	BpCompactPlan plan;
	if (mdlX <= 0 || mdlY <= 0 || mdlZ <= 1 || maxR <= 0 || padding_factor <= 0.0)
		return plan;
	if (mdlX >= (1 << 20) || mdlY >= (1 << 20) || mdlZ >= (1 << 20))
		return plan;

	const double max_r2_vol = (double)maxR * (double)maxR * padding_factor * padding_factor;
	const double max_r_vol = std::sqrt(max_r2_vol);
	if (!std::isfinite(max_r_vol) || max_r_vol >= (double)(1 << 20))
		return plan;
	const int R = (int)std::ceil(max_r_vol) + 2;
	const double R2 = (double)R * (double)R;

	plan.dev_planes.resize((size_t)mdlZ);
	plan.host_planes.resize((size_t)mdlZ);

	uint64_t cur_off = 0;
	for (int z_idx = 0; z_idx < mdlZ; ++z_idx)
	{
		const int z_phys = z_idx + mdlInitZ;
		const int az = (z_phys < 0) ? -z_phys : z_phys;
		if (az >= R)
		{
			plan.dev_planes[z_idx]  = { cur_off, 0, 0 };
			plan.host_planes[z_idx] = { cur_off, 0, -1, 0, 0 };
			continue;
		}
		const double rem = R2 - (double)az * (double)az;
		const int r_xy = (rem > 0.0) ? (int)std::ceil(std::sqrt(rem)) : 0;
		const int x_max = std::min(mdlX - 1, r_xy);
		const int y_min_phys = std::max(mdlInitY, -r_xy);
		const int y_max_phys = std::min(mdlInitY + mdlY - 1, r_xy);
		if (x_max < 0 || y_min_phys > y_max_phys)
		{
			plan.dev_planes[z_idx]  = { cur_off, 0, 0 };
			plan.host_planes[z_idx] = { cur_off, 0, -1, 0, 0 };
			continue;
		}
		const int x_count = x_max + 1;
		const int x_pitch = (x_count + 7) & ~7;
		const int y_min = y_min_phys - mdlInitY;
		const int y_max = y_max_phys - mdlInitY;
		const uint64_t plane_elems = (uint64_t)(y_max - y_min + 1) * (uint64_t)x_pitch;
		plan.dev_planes[z_idx]  = { cur_off, (int32_t)y_min, (int32_t)x_pitch };
		plan.host_planes[z_idx] = { cur_off, (int32_t)y_min, (int32_t)y_max, (int32_t)x_count, (int32_t)x_pitch };
		cur_off += plane_elems;
	}

	plan.compact_xyz = (size_t)cur_off;
	const size_t dense_xyz = (size_t)mdlX * (size_t)mdlY * (size_t)mdlZ;
	plan.eligible = (plan.compact_xyz > 0 && plan.compact_xyz < dense_xyz);
	return plan;
}

// 64-bit cell key packing: 20 bits each for x0, y0, z0 (bit 63 always 0 -> disjoint from e3inner::kInnerBit).
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
size_t packCellKey(int x0, int y0, int z0)
{
	return ((size_t)(uint32_t)(z0 & 0xFFFFF) << 40) |
	       ((size_t)(uint32_t)(y0 & 0xFFFFF) << 20) |
	       ((size_t)(uint32_t)(x0 & 0xFFFFF));
}

#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
void unpackCellKey(size_t key, int &x0, int &y0, int &z0)
{
	x0 = (int)(key & (size_t)0xFFFFF);
	y0 = (int)((key >> 20) & (size_t)0xFFFFF);
	z0 = (int)((key >> 40) & (size_t)0xFFFFF);
}

inline void expandCompactToDense(
		const float *src_r,
		const float *src_i,
		const float *src_w,
		float *dst_r,
		float *dst_i,
		float *dst_w,
		int mdlX,
		int mdlY,
		int mdlZ,
		const std::vector<BpCompactHostPlane> &planes)
{
	const size_t mdl_xy = (size_t)mdlX * (size_t)mdlY;
	const size_t dense_xyz = mdl_xy * (size_t)mdlZ;
	std::fill(dst_r, dst_r + dense_xyz, 0.0f);
	std::fill(dst_i, dst_i + dense_xyz, 0.0f);
	std::fill(dst_w, dst_w + dense_xyz, 0.0f);

	for (int z = 0; z < mdlZ; ++z)
	{
		const BpCompactHostPlane &p = planes[z];
		if (p.x_count <= 0 || p.y_max < p.y_min)
			continue;
		const size_t dst_z_base = (size_t)z * mdl_xy;
		for (int y = p.y_min; y <= p.y_max; ++y)
		{
			const size_t src_row = (size_t)p.offset + (size_t)(y - p.y_min) * (size_t)p.x_pitch;
			const size_t dst_row = dst_z_base + (size_t)y * (size_t)mdlX;
			for (int x = 0; x < p.x_count; ++x)
			{
				dst_r[dst_row + (size_t)x] = src_r[src_row + (size_t)x];
				dst_i[dst_row + (size_t)x] = src_i[src_row + (size_t)x];
				dst_w[dst_row + (size_t)x] = src_w[src_row + (size_t)x];
			}
		}
	}
}

template <typename ComplexT, typename RealT>
inline void expandCompactToBPref(
		const float *src_r,
		const float *src_i,
		const float *src_w,
		ComplexT *dst_d,
		RealT *dst_w,
		int mdlX,
		int mdlY,
		int mdlZ,
		const std::vector<BpCompactHostPlane> &planes,
		bool overwrite_bpref,
		int nr_threads)
{
	const size_t mdl_xy = (size_t)mdlX * (size_t)mdlY;
	const size_t dense_xyz = mdl_xy * (size_t)mdlZ;
	const int nthr = (nr_threads > 0) ? nr_threads : 1;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(nthr) if(dense_xyz > 131072)
#endif
	for (int z = 0; z < mdlZ; ++z)
	{
		const BpCompactHostPlane &p = planes[z];
		const size_t dst_z_base = (size_t)z * mdl_xy;
		if (p.x_count <= 0 || p.y_max < p.y_min)
		{
			if (overwrite_bpref)
			{
				for (size_t n = 0; n < mdl_xy; ++n)
				{
					dst_d[dst_z_base + n].real = (RealT)0;
					dst_d[dst_z_base + n].imag = (RealT)0;
					dst_w[dst_z_base + n]      = (RealT)0;
				}
			}
			continue;
		}
		if (overwrite_bpref)
		{
			const size_t lead_elems = (size_t)p.y_min * (size_t)mdlX;
			for (size_t n = 0; n < lead_elems; ++n)
			{
				dst_d[dst_z_base + n].real = (RealT)0;
				dst_d[dst_z_base + n].imag = (RealT)0;
				dst_w[dst_z_base + n]      = (RealT)0;
			}
			for (int y = p.y_min; y <= p.y_max; ++y)
			{
				const size_t src_row = (size_t)p.offset + (size_t)(y - p.y_min) * (size_t)p.x_pitch;
				const size_t dst_row = dst_z_base + (size_t)y * (size_t)mdlX;
				for (int x = 0; x < p.x_count; ++x)
				{
					dst_d[dst_row + (size_t)x].real = (RealT)src_r[src_row + (size_t)x];
					dst_d[dst_row + (size_t)x].imag = (RealT)src_i[src_row + (size_t)x];
					dst_w[dst_row + (size_t)x]      = (RealT)src_w[src_row + (size_t)x];
				}
				for (int x = p.x_count; x < mdlX; ++x)
				{
					dst_d[dst_row + (size_t)x].real = (RealT)0;
					dst_d[dst_row + (size_t)x].imag = (RealT)0;
					dst_w[dst_row + (size_t)x]      = (RealT)0;
				}
			}
			const size_t trail_start = (size_t)(p.y_max + 1) * (size_t)mdlX;
			for (size_t n = trail_start; n < mdl_xy; ++n)
			{
				dst_d[dst_z_base + n].real = (RealT)0;
				dst_d[dst_z_base + n].imag = (RealT)0;
				dst_w[dst_z_base + n]      = (RealT)0;
			}
		}
		else
		{
			for (int y = p.y_min; y <= p.y_max; ++y)
			{
				const size_t src_row = (size_t)p.offset + (size_t)(y - p.y_min) * (size_t)p.x_pitch;
				const size_t dst_row = dst_z_base + (size_t)y * (size_t)mdlX;
				for (int x = 0; x < p.x_count; ++x)
				{
					dst_d[dst_row + (size_t)x].real += (RealT)src_r[src_row + (size_t)x];
					dst_d[dst_row + (size_t)x].imag += (RealT)src_i[src_row + (size_t)x];
					dst_w[dst_row + (size_t)x]      += (RealT)src_w[src_row + (size_t)x];
				}
			}
		}
	}
}

inline bool checkCompactPaddingZero(
		const float *src_r,
		const float *src_i,
		const float *src_w,
		const std::vector<BpCompactHostPlane> &planes,
		size_t &bad_count)
{
	bad_count = 0;
	for (size_t z = 0; z < planes.size(); ++z)
	{
		const BpCompactHostPlane &p = planes[z];
		if (p.x_count <= 0 || p.y_max < p.y_min || p.x_pitch <= p.x_count)
			continue;
		for (int y = p.y_min; y <= p.y_max; ++y)
		{
			const size_t row = (size_t)p.offset + (size_t)(y - p.y_min) * (size_t)p.x_pitch;
			for (int x = p.x_count; x < p.x_pitch; ++x)
			{
				const size_t idx = row + (size_t)x;
				if (src_r[idx] != 0.0f || src_i[idx] != 0.0f || src_w[idx] != 0.0f)
					++bad_count;
			}
		}
	}
	return (bad_count == 0);
}

template <typename ComplexT, typename RealT>
inline bool checkOutsideSupportZero(
		const ComplexT *dst_d,
		const RealT *dst_w,
		int mdlX,
		int mdlY,
		int mdlZ,
		const std::vector<BpCompactHostPlane> &planes,
		size_t &bad_count)
{
	bad_count = 0;
	const size_t mdl_xy = (size_t)mdlX * (size_t)mdlY;
	for (int z = 0; z < mdlZ; ++z)
	{
		const BpCompactHostPlane &p = planes[z];
		const size_t z_base = (size_t)z * mdl_xy;
		if (p.x_count <= 0 || p.y_max < p.y_min)
		{
			for (size_t n = 0; n < mdl_xy; ++n)
			{
				if (dst_d[z_base + n].real != (RealT)0 ||
				    dst_d[z_base + n].imag != (RealT)0 ||
				    dst_w[z_base + n] != (RealT)0)
					++bad_count;
			}
			continue;
		}
		const size_t lead_elems = (size_t)p.y_min * (size_t)mdlX;
		for (size_t n = 0; n < lead_elems; ++n)
		{
			if (dst_d[z_base + n].real != (RealT)0 ||
			    dst_d[z_base + n].imag != (RealT)0 ||
			    dst_w[z_base + n] != (RealT)0)
				++bad_count;
		}
		for (int y = p.y_min; y <= p.y_max; ++y)
		{
			const size_t row = z_base + (size_t)y * (size_t)mdlX;
			for (int x = p.x_count; x < mdlX; ++x)
			{
				const size_t idx = row + (size_t)x;
				if (dst_d[idx].real != (RealT)0 ||
				    dst_d[idx].imag != (RealT)0 ||
				    dst_w[idx] != (RealT)0)
					++bad_count;
			}
		}
		const size_t trail_start = (size_t)(p.y_max + 1) * (size_t)mdlX;
		for (size_t n = trail_start; n < mdl_xy; ++n)
		{
			if (dst_d[z_base + n].real != (RealT)0 ||
			    dst_d[z_base + n].imag != (RealT)0 ||
			    dst_w[z_base + n] != (RealT)0)
				++bad_count;
		}
	}
	return (bad_count == 0);
}

#ifdef __CUDACC__

__device__ __forceinline__ BpCompactPlane loadPlane(
		const BpCompactPlane * __restrict__ d_planes,
		int z_idx)
{
	const uint4 v = __ldg(reinterpret_cast<const uint4 *>(&d_planes[z_idx]));
	BpCompactPlane p;
	p.offset  = (uint64_t)v.x | ((uint64_t)v.y << 32);
	p.y_min   = static_cast<int32_t>(v.z);
	p.x_pitch = static_cast<int32_t>(v.w);
	return p;
}

__device__ __forceinline__ size_t bpCompactIndex(
		int x,
		int y_idx,
		int z_idx,
		const BpCompactPlane * __restrict__ d_planes)
{
	const BpCompactPlane p = loadPlane(d_planes, z_idx);
	return (size_t)p.offset + (size_t)(y_idx - p.y_min) * (size_t)p.x_pitch + (size_t)x;
}

__device__ __forceinline__ void bpCompactCellIndices(
		int x0,
		int y0,
		int z0,
		const BpCompactPlane * __restrict__ d_planes,
		size_t idx[8])
{
	const BpCompactPlane p0 = loadPlane(d_planes, z0);
	const BpCompactPlane p1 = loadPlane(d_planes, z0 + 1);
	const size_t i000 = (size_t)p0.offset + (size_t)(y0 - p0.y_min) * (size_t)p0.x_pitch + (size_t)x0;
	const size_t i010 = i000 + (size_t)p0.x_pitch;
	const size_t i100 = (size_t)p1.offset + (size_t)(y0 - p1.y_min) * (size_t)p1.x_pitch + (size_t)x0;
	const size_t i110 = i100 + (size_t)p1.x_pitch;
	idx[0] = i000;
	idx[1] = i000 + 1;
	idx[2] = i010;
	idx[3] = i010 + 1;
	idx[4] = i100;
	idx[5] = i100 + 1;
	idx[6] = i110;
	idx[7] = i110 + 1;
}

#endif /* __CUDACC__ */

} // namespace bpcompact

#endif /* BP_COMPACT_H_ */
