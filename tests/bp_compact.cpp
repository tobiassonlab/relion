// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Unit tests for Z-Plane Compact Device Back-Projector (RELION_BP_COMPACT).
#include <catch2/catch.hpp>

#include "src/acc/cuda/bp_compact.h"
#include "src/complex.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

inline int relionRound(double x)
{
	return (x >= 0.0) ? (int)(x + 0.5) : (int)(x - 0.5);
}

struct RelionBpGeom
{
	int mdlX;
	int mdlY;
	int mdlZ;
	int mdlInitY;
	int mdlInitZ;
	int maxR;
	double effPf;
};

inline RelionBpGeom makeRelionBpGeom(int ori_size, double pf_in, int max_r)
{
	int padoridim = relionRound(pf_in * (double)ori_size);
	padoridim += (padoridim % 2);
	const double eff_pf = (double)((float)padoridim / (float)ori_size);
	const int pad_size = 2 * (relionRound(eff_pf * (double)max_r) + 1) + 1;
	RelionBpGeom g;
	g.mdlX = pad_size / 2 + 1;
	g.mdlY = pad_size;
	g.mdlZ = pad_size;
	g.mdlInitY = -(pad_size / 2);
	g.mdlInitZ = -(pad_size / 2);
	g.maxR = max_r;
	g.effPf = eff_pf;
	return g;
}

inline void verifyPointContainment(
		const bpcompact::BpCompactPlan &plan,
		const RelionBpGeom &g,
		double xp,
		double yp,
		double zp)
{
	const double max_r2_vol = (double)g.maxR * (double)g.maxR * g.effPf * g.effPf;
	if (xp * xp + yp * yp + zp * zp > max_r2_vol)
		return;
	if (xp < 0.0)
	{
		xp = -xp;
		yp = -yp;
		zp = -zp;
	}
	const int x0 = (int)std::floor(xp);
	const int y0 = (int)std::floor(yp) - g.mdlInitY;
	const int z0 = (int)std::floor(zp) - g.mdlInitZ;

	REQUIRE(x0 >= 0);
	REQUIRE(x0 + 1 < g.mdlX);
	REQUIRE(y0 >= 0);
	REQUIRE(y0 + 1 < g.mdlY);
	REQUIRE(z0 >= 0);
	REQUIRE(z0 + 1 < g.mdlZ);

	for (int dz = 0; dz <= 1; ++dz)
	{
		const int zc = z0 + dz;
		const bpcompact::BpCompactHostPlane &hp = plan.host_planes[zc];
		const bpcompact::BpCompactPlane &dp = plan.dev_planes[zc];
		REQUIRE(hp.x_count > 0);
		REQUIRE(hp.y_min <= hp.y_max);
		REQUIRE(hp.x_pitch >= hp.x_count);
		REQUIRE((hp.x_pitch & 7) == 0);
		REQUIRE(dp.offset == hp.offset);
		REQUIRE(dp.y_min == hp.y_min);
		REQUIRE(dp.x_pitch == hp.x_pitch);
		for (int dy = 0; dy <= 1; ++dy)
		{
			const int yc = y0 + dy;
			REQUIRE(yc >= hp.y_min);
			REQUIRE(yc <= hp.y_max);
			for (int dx = 0; dx <= 1; ++dx)
			{
				const int xc = x0 + dx;
				REQUIRE(xc >= 0);
				REQUIRE(xc < hp.x_count);
				const size_t cidx = (size_t)dp.offset +
				                    (size_t)(yc - dp.y_min) * (size_t)dp.x_pitch +
				                    (size_t)xc;
				REQUIRE(cidx < plan.compact_xyz);
			}
		}
	}
}

} // namespace

TEST_CASE("BpCompact ABI layout and alignment", "[bp_compact]")
{
	REQUIRE(sizeof(bpcompact::BpCompactPlane) == 16);
	REQUIRE(alignof(bpcompact::BpCompactPlane) == 16);
	REQUIRE(offsetof(bpcompact::BpCompactPlane, offset) == 0);
	REQUIRE(offsetof(bpcompact::BpCompactPlane, y_min) == 8);
	REQUIRE(offsetof(bpcompact::BpCompactPlane, x_pitch) == 12);

	// Verify 128-bit word layout matches loadPlane() uint4 unpacking
	bpcompact::BpCompactPlane p{};
	p.offset = 0x0000000512345678ULL;
	p.y_min = 42;
	p.x_pitch = 128;
	uint32_t words[4] = {};
	std::memcpy(words, &p, sizeof(p));
	const uint64_t unpacked_off = (uint64_t)words[0] | ((uint64_t)words[1] << 32);
	const int32_t unpacked_ymin = static_cast<int32_t>(words[2]);
	const int32_t unpacked_xpitch = static_cast<int32_t>(words[3]);
	REQUIRE(unpacked_off == p.offset);
	REQUIRE(unpacked_ymin == p.y_min);
	REQUIRE(unpacked_xpitch == p.x_pitch);
}

TEST_CASE("BpCompact exhaustive support containment sweep", "[bp_compact]")
{
	const int ori_sizes[] = { 32, 33, 48, 64, 65, 96, 128, 129, 256 };
	const double pfs[] = { 1.0, 1.5, 2.0, 3.0 };

	for (int ori : ori_sizes)
	{
		for (double pf : pfs)
		{
			const int max_rs[] = { std::max(4, ori / 4), ori / 2 };
			for (int max_r : max_rs)
			{
				const RelionBpGeom g = makeRelionBpGeom(ori, pf, max_r);
				const bpcompact::BpCompactPlan plan = bpcompact::buildBpCompactPlan(
						g.mdlX, g.mdlY, g.mdlZ, g.mdlInitY, g.mdlInitZ, g.maxR, g.effPf);
				REQUIRE(plan.dev_planes.size() == (size_t)g.mdlZ);
				REQUIRE(plan.host_planes.size() == (size_t)g.mdlZ);

				const double r_vol = std::sqrt((double)g.maxR * (double)g.maxR * g.effPf * g.effPf);
				const double eps = 1e-6;

				// Adversarial poles
				verifyPointContainment(plan, g, 0.0, 0.0, r_vol);
				verifyPointContainment(plan, g, 0.0, 0.0, -r_vol);
				verifyPointContainment(plan, g, 0.0, 0.0, r_vol - eps);
				verifyPointContainment(plan, g, 0.0, 0.0, -r_vol + eps);
				verifyPointContainment(plan, g, 0.0, r_vol, 0.0);
				verifyPointContainment(plan, g, 0.0, -r_vol, 0.0);
				verifyPointContainment(plan, g, r_vol, 0.0, 0.0);
				verifyPointContainment(plan, g, -r_vol, 0.0, 0.0);

				// Face and space diagonals
				const double d2 = (r_vol - eps) / std::sqrt(2.0);
				const double d3 = (r_vol - eps) / std::sqrt(3.0);
				for (int sy : { -1, 1 })
				{
					for (int sz : { -1, 1 })
					{
						verifyPointContainment(plan, g, d2, sy * d2, 0.0);
						verifyPointContainment(plan, g, d2, 0.0, sz * d2);
						verifyPointContainment(plan, g, 0.0, sy * d2, sz * d2);
						verifyPointContainment(plan, g, d3, sy * d3, sz * d3);
						verifyPointContainment(plan, g, -d3, sy * d3, sz * d3);
					}
				}

				// Sweep spherical angles across multiple radii including exact boundary
				const double radii[] = { r_vol * 0.5, r_vol - 1.0, r_vol - eps, r_vol };
				for (double rad : radii)
				{
					if (rad <= 0.0)
						continue;
					for (int it = 0; it <= 32; ++it)
					{
						const double theta = 3.14159265358979323846 * (double)it / 32.0;
						const double st = std::sin(theta);
						const double ct = std::cos(theta);
						for (int ip = 0; ip < 16; ++ip)
						{
							const double phi = 2.0 * 3.14159265358979323846 * (double)ip / 16.0;
							const double xp = rad * st * std::cos(phi);
							const double yp = rad * st * std::sin(phi);
							const double zp = rad * ct;
							verifyPointContainment(plan, g, xp, yp, zp);
						}
					}
				}
			}
		}
	}
}

TEST_CASE("BpCompact 64-bit cell key packing is lossless and disjoint from kInnerBit", "[bp_compact]")
{
	constexpr size_t kInnerBit = (size_t)1 << 63;
	const int coords[][3] = {
		{ 0, 0, 0 },
		{ 1, 2, 3 },
		{ 127, 255, 255 },
		{ 1282, 2562, 2562 },
		{ 0xFFFFF, 0, 0 },
		{ 0, 0xFFFFF, 0 },
		{ 0, 0, 0xFFFFF },
		{ 0xFFFFF, 0xFFFFF, 0xFFFFF },
		{ 123456, 654321, 987654 }
	};
	for (const auto &c : coords)
	{
		const size_t key = bpcompact::packCellKey(c[0], c[1], c[2]);
		REQUIRE((key & kInnerBit) == 0);
		int ux = -1, uy = -1, uz = -1;
		bpcompact::unpackCellKey(key, ux, uy, uz);
		REQUIRE(ux == c[0]);
		REQUIRE(uy == c[1]);
		REQUIRE(uz == c[2]);
	}
}

TEST_CASE("BpCompact expandCompactToBPref overwrite, accumulate, padding poison, and 1T vs 4T", "[bp_compact]")
{
	// ori_size=64, pf=2, maxR=32 -> pad_size=131, dense_xyz=1,132,626 (> 131072 OpenMP threshold)
	const RelionBpGeom g = makeRelionBpGeom(64, 2.0, 32);
	const bpcompact::BpCompactPlan plan = bpcompact::buildBpCompactPlan(
			g.mdlX, g.mdlY, g.mdlZ, g.mdlInitY, g.mdlInitZ, g.maxR, g.effPf);
	REQUIRE(plan.eligible);
	const size_t dense_xyz = (size_t)g.mdlX * (size_t)g.mdlY * (size_t)g.mdlZ;
	REQUIRE(dense_xyz > 131072);
	REQUIRE(plan.compact_xyz < dense_xyz);

	// Populate compact active voxels deterministically; leave padding exact 0 first
	std::vector<float> cr(plan.compact_xyz, 0.0f);
	std::vector<float> ci(plan.compact_xyz, 0.0f);
	std::vector<float> cw(plan.compact_xyz, 0.0f);

	size_t expected_pad_voxels = 0;
	for (int z = 0; z < g.mdlZ; ++z)
	{
		const bpcompact::BpCompactHostPlane &p = plan.host_planes[z];
		if (p.x_count <= 0 || p.y_max < p.y_min)
			continue;
		for (int y = p.y_min; y <= p.y_max; ++y)
		{
			const size_t row = (size_t)p.offset + (size_t)(y - p.y_min) * (size_t)p.x_pitch;
			for (int x = 0; x < p.x_count; ++x)
			{
				const size_t idx = row + (size_t)x;
				cr[idx] = (float)(1 + ((x * 7 + y * 13 + z * 29) & 1023)) * 0.25f;
				ci[idx] = (float)(-((x * 11 + y * 5 + z * 19) & 1023)) * 0.125f;
				cw[idx] = (float)(1 + ((x * 3 + y * 17 + z * 23) & 511)) * 0.5f;
			}
			expected_pad_voxels += (size_t)(p.x_pitch - p.x_count);
		}
	}
	REQUIRE(expected_pad_voxels > 0);

	// Padding check passes before poison
	size_t bad_pad = 999;
	REQUIRE(bpcompact::checkCompactPaddingZero(cr.data(), ci.data(), cw.data(), plan.host_planes, bad_pad));
	REQUIRE(bad_pad == 0);

	// Poison all padding columns with NaN to ensure expanders never read them
	const float qnan_f = std::numeric_limits<float>::quiet_NaN();
	for (int z = 0; z < g.mdlZ; ++z)
	{
		const bpcompact::BpCompactHostPlane &p = plan.host_planes[z];
		if (p.x_count <= 0 || p.y_max < p.y_min)
			continue;
		for (int y = p.y_min; y <= p.y_max; ++y)
		{
			const size_t row = (size_t)p.offset + (size_t)(y - p.y_min) * (size_t)p.x_pitch;
			for (int x = p.x_count; x < p.x_pitch; ++x)
			{
				cr[row + (size_t)x] = qnan_f;
				ci[row + (size_t)x] = qnan_f;
				cw[row + (size_t)x] = qnan_f;
			}
		}
	}

	// Canary must detect every single poisoned padding voxel
	REQUIRE_FALSE(bpcompact::checkCompactPaddingZero(cr.data(), ci.data(), cw.data(), plan.host_planes, bad_pad));
	REQUIRE(bad_pad == expected_pad_voxels);

	// Reference dense expansion
	std::vector<float> ref_r(dense_xyz, qnan_f), ref_i(dense_xyz, qnan_f), ref_w(dense_xyz, qnan_f);
	bpcompact::expandCompactToDense(
			cr.data(), ci.data(), cw.data(),
			ref_r.data(), ref_i.data(), ref_w.data(),
			g.mdlX, g.mdlY, g.mdlZ, plan.host_planes);

	// overwrite_bpref = true on NaN-poisoned BPref (1T vs 4T)
	const RFLOAT qnan_r = std::numeric_limits<RFLOAT>::quiet_NaN();
	std::vector<Complex> d_1t(dense_xyz, Complex(qnan_r, qnan_r));
	std::vector<RFLOAT>  w_1t(dense_xyz, qnan_r);
	std::vector<Complex> d_4t(dense_xyz, Complex(qnan_r, qnan_r));
	std::vector<RFLOAT>  w_4t(dense_xyz, qnan_r);

	bpcompact::expandCompactToBPref(
			cr.data(), ci.data(), cw.data(),
			d_1t.data(), w_1t.data(),
			g.mdlX, g.mdlY, g.mdlZ, plan.host_planes, /*overwrite_bpref=*/true, /*nr_threads=*/1);
	bpcompact::expandCompactToBPref(
			cr.data(), ci.data(), cw.data(),
			d_4t.data(), w_4t.data(),
			g.mdlX, g.mdlY, g.mdlZ, plan.host_planes, /*overwrite_bpref=*/true, /*nr_threads=*/4);

	REQUIRE(std::memcmp(d_1t.data(), d_4t.data(), dense_xyz * sizeof(Complex)) == 0);
	REQUIRE(std::memcmp(w_1t.data(), w_4t.data(), dense_xyz * sizeof(RFLOAT)) == 0);

	// Exact match vs expandCompactToDense and zero NaNs
	for (size_t n = 0; n < dense_xyz; ++n)
	{
		REQUIRE(std::isfinite((double)d_1t[n].real));
		REQUIRE(std::isfinite((double)d_1t[n].imag));
		REQUIRE(std::isfinite((double)w_1t[n]));
		REQUIRE(d_1t[n].real == (RFLOAT)ref_r[n]);
		REQUIRE(d_1t[n].imag == (RFLOAT)ref_i[n]);
		REQUIRE(w_1t[n] == (RFLOAT)ref_w[n]);
	}

	// Outside-support zero canary passes after overwrite
	size_t bad_out = 999;
	REQUIRE(bpcompact::checkOutsideSupportZero(
			d_1t.data(), w_1t.data(), g.mdlX, g.mdlY, g.mdlZ, plan.host_planes, bad_out));
	REQUIRE(bad_out == 0);

	// overwrite_bpref = false accumulates += only over active voxels (1T vs 4T bit-exact)
	bpcompact::expandCompactToBPref(
			cr.data(), ci.data(), cw.data(),
			d_1t.data(), w_1t.data(),
			g.mdlX, g.mdlY, g.mdlZ, plan.host_planes, /*overwrite_bpref=*/false, /*nr_threads=*/1);
	bpcompact::expandCompactToBPref(
			cr.data(), ci.data(), cw.data(),
			d_4t.data(), w_4t.data(),
			g.mdlX, g.mdlY, g.mdlZ, plan.host_planes, /*overwrite_bpref=*/false, /*nr_threads=*/4);

	REQUIRE(std::memcmp(d_1t.data(), d_4t.data(), dense_xyz * sizeof(Complex)) == 0);
	REQUIRE(std::memcmp(w_1t.data(), w_4t.data(), dense_xyz * sizeof(RFLOAT)) == 0);
	for (size_t n = 0; n < dense_xyz; ++n)
	{
		REQUIRE(d_1t[n].real == (RFLOAT)2.0 * (RFLOAT)ref_r[n]);
		REQUIRE(d_1t[n].imag == (RFLOAT)2.0 * (RFLOAT)ref_i[n]);
		REQUIRE(w_1t[n] == (RFLOAT)2.0 * (RFLOAT)ref_w[n]);
	}

	// Inject one non-zero voxel outside support and verify canary detects it
	d_1t[0].real = (RFLOAT)1.0;
	REQUIRE_FALSE(bpcompact::checkOutsideSupportZero(
			d_1t.data(), w_1t.data(), g.mdlX, g.mdlY, g.mdlZ, plan.host_planes, bad_out));
	REQUIRE(bad_out == 1);
}

TEST_CASE("BpCompact small-box and invalid-dim fallback", "[bp_compact]")
{
	// 2D volume (mdlZ == 1) is never compact
	{
		const bpcompact::BpCompactPlan p = bpcompact::buildBpCompactPlan(65, 129, 1, -64, 0, 32, 2.0);
		REQUIRE_FALSE(p.eligible);
		REQUIRE(p.compact_xyz == 0);
	}
	// Tiny 3D box where 8-float x_pitch rounding makes compact_xyz >= dense_xyz
	{
		const bpcompact::BpCompactPlan p = bpcompact::buildBpCompactPlan(5, 9, 9, -4, -4, 4, 1.0);
		REQUIRE_FALSE(p.eligible);
	}
	// Zero/negative or oversized (> 2^20) dimensions
	{
		REQUIRE_FALSE(bpcompact::buildBpCompactPlan(0, 16, 16, -8, -8, 6, 2.0).eligible);
		REQUIRE_FALSE(bpcompact::buildBpCompactPlan(16, 16, 16, -8, -8, 0, 2.0).eligible);
		REQUIRE_FALSE(bpcompact::buildBpCompactPlan(16, 16, 16, -8, -8, 6, 0.0).eligible);
		REQUIRE_FALSE(bpcompact::buildBpCompactPlan(1 << 20, 16, 16, -8, -8, 6, 2.0).eligible);
	}
}

TEST_CASE("BpCompact huge-box 64-bit offset safety (ori_size=1280, pf=2)", "[bp_compact]")
{
	const RelionBpGeom g = makeRelionBpGeom(1280, 2.0, 640);
	const size_t dense_xyz = (size_t)g.mdlX * (size_t)g.mdlY * (size_t)g.mdlZ;
	REQUIRE(dense_xyz > (1ULL << 32));

	const bpcompact::BpCompactPlan plan = bpcompact::buildBpCompactPlan(
			g.mdlX, g.mdlY, g.mdlZ, g.mdlInitY, g.mdlInitZ, g.maxR, g.effPf);
	REQUIRE(plan.eligible);
	REQUIRE(plan.compact_xyz > (1ULL << 32));
	REQUIRE(plan.compact_xyz < dense_xyz);
	// Expect > 30% voxel reduction on large 3D Z-plane spheres (~66.7% of dense half-cube)
	REQUIRE((double)plan.compact_xyz < 0.70 * (double)dense_xyz);

	uint64_t prev_end = 0;
	for (int z = 0; z < g.mdlZ; ++z)
	{
		const bpcompact::BpCompactHostPlane &hp = plan.host_planes[z];
		const bpcompact::BpCompactPlane &dp = plan.dev_planes[z];
		REQUIRE(dp.offset == hp.offset);
		REQUIRE(hp.offset == prev_end);
		if (hp.x_count > 0 && hp.y_max >= hp.y_min)
		{
			const uint64_t elems = (uint64_t)(hp.y_max - hp.y_min + 1) * (uint64_t)hp.x_pitch;
			prev_end += elems;
		}
	}
	REQUIRE(prev_end == (uint64_t)plan.compact_xyz);
}
