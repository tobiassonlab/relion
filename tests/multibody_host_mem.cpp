// SPDX-License-Identifier: GPL-2.0-or-later
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
// Multi-body host-memory compact body-mask storage and iterative overlap recomputation unit tests.
#include <catch2/catch.hpp>

#include "src/image.h"
#include "src/metadata_table.h"
#include "src/ml_model.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{
	struct TempDirGuard
	{
		std::string path;
		explicit TempDirGuard(std::string p) : path(std::move(p))
		{
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
			std::filesystem::create_directories(path, ec);
		}
		~TempDirGuard()
		{
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
		}
	};

	struct CompactBodyMasksGuard
	{
		bool prev;
		explicit CompactBodyMasksGuard(bool value) : prev(MlModel::compact_body_masks)
		{
			MlModel::compact_body_masks = value;
		}
		~CompactBodyMasksGuard()
		{
			MlModel::compact_body_masks = prev;
		}
	};

	void requireBitExact(const MultidimArray<RFLOAT> &a, const MultidimArray<RFLOAT> &b)
	{
		REQUIRE(a.sameShape(b));
		REQUIRE(STARTINGZ(a) == STARTINGZ(b));
		REQUIRE(STARTINGY(a) == STARTINGY(b));
		REQUIRE(STARTINGX(a) == STARTINGX(b));
		REQUIRE(MULTIDIM_SIZE(a) == MULTIDIM_SIZE(b));
		if (MULTIDIM_SIZE(a) > 0)
		{
			REQUIRE(std::memcmp(MULTIDIM_ARRAY(a), MULTIDIM_ARRAY(b),
			                    MULTIDIM_SIZE(a) * sizeof(RFLOAT)) == 0);
		}
	}

	MultidimArray<RFLOAT> makeZeroGrid(long int zdim, long int ydim, long int xdim)
	{
		MultidimArray<RFLOAT> m;
		m.initZeros(zdim, ydim, xdim);
		m.setXmippOrigin();
		return m;
	}

	void initSingleMaskModel(MlModel &model, const MultidimArray<RFLOAT> &mask)
	{
		model.clear();
		model.nr_bodies = 1;
		model.masks_bodies.resize(1);
		model.masks_bodies[0] = mask;
		model.mask_kind.assign(1, 0);
		model.masks_bodies_f.resize(1);
		model.mask_recipe_i.assign(1, -1);
		model.mask_recipe_o.assign(1, -1);
		model.masks_bodies_ref.resize(1);
	}

	// Build a smooth spherical mask in [0, 1] with float-exact values (as read from float MRC files).
	MultidimArray<RFLOAT> makeSoftSphereMask(long int dim, double cz, double cy, double cx,
	                                         double r_inner, double r_outer)
	{
		MultidimArray<RFLOAT> m = makeZeroGrid(dim, dim, dim);
		FOR_ALL_ELEMENTS_IN_ARRAY3D(m)
		{
			const double dz = (double)k - cz;
			const double dy = (double)i - cy;
			const double dx = (double)j - cx;
			const double r = std::sqrt(dz * dz + dy * dy + dx * dx);
			float val = 0.0f;
			if (r <= r_inner)
				val = 1.0f;
			else if (r < r_outer)
			{
				const double t = (r - r_inner) / (r_outer - r_inner);
				val = static_cast<float>(0.5 * (1.0 + std::cos(3.14159265358979323846 * t)));
			}
			A3D_ELEM(m, k, i, j) = static_cast<RFLOAT>(val);
		}
		return m;
	}
}

TEST_CASE("Multibody host mem: compactBodyMask and floatBodyMask bit-exact roundtrips", "[multibody_host_mem]")
{
	const long int D = 16;

	SECTION("Clean sparse mask compacts to bounding box and promotes to float")
	{
		MultidimArray<RFLOAT> orig = makeZeroGrid(D, D, D);
		for (long int k = -2; k <= 3; k++)
			for (long int i = -1; i <= 2; i++)
				for (long int j = 0; j <= 4; j++)
					A3D_ELEM(orig, k, i, j) = static_cast<RFLOAT>(static_cast<float>(0.125 * (double)((k + 3) + (i + 2) + (j + 1))));

		MlModel model;
		initSingleMaskModel(model, orig);
		const double orig_bytes = model.bodyMaskBytes();

		model.compactBodyMask(model.masks_bodies[0]);
		REQUIRE(model.bodyMaskIsCompact(0));
		REQUIRE(ZSIZE(model.masks_bodies[0]) == 6);
		REQUIRE(YSIZE(model.masks_bodies[0]) == 4);
		REQUIRE(XSIZE(model.masks_bodies[0]) == 5);
		REQUIRE(STARTINGZ(model.masks_bodies[0]) == -2);
		REQUIRE(STARTINGY(model.masks_bodies[0]) == -1);
		REQUIRE(STARTINGX(model.masks_bodies[0]) == 0);

		MultidimArray<RFLOAT> scratch;
		requireBitExact(model.bodyMaskFull(0, scratch), orig);

		const bool promoted = model.floatBodyMask(0);
		if (sizeof(RFLOAT) > sizeof(float))
		{
			REQUIRE(promoted);
			REQUIRE(model.bodyMaskKind(0) == 1);
			REQUIRE(MULTIDIM_SIZE(model.masks_bodies[0]) == 0);
			REQUIRE(MULTIDIM_SIZE(model.masks_bodies_f[0]) == 6 * 4 * 5);
			REQUIRE(model.bodyMaskBytes() < orig_bytes / 10.0);
		}
		else
		{
			REQUIRE_FALSE(promoted);
			REQUIRE(model.bodyMaskKind(0) == 0);
		}
		requireBitExact(model.bodyMaskFull(0, scratch), orig);

		model.clear();
		REQUIRE(model.body_mask_full_zdim == 0);
		REQUIRE(model.body_mask_full_ydim == 0);
		REQUIRE(model.body_mask_full_xdim == 0);
		REQUIRE(model.body_mask_full_zinit == 0);
		REQUIRE(model.body_mask_full_yinit == 0);
		REQUIRE(model.body_mask_full_xinit == 0);
		REQUIRE(model.bodyMaskBytes() == 0.0);
	}

	SECTION("Full-grid resampled mask with tiny non-zero corner values promotes to float bit-exactly")
	{
		MultidimArray<RFLOAT> orig = makeZeroGrid(D, D, D);
		A3D_ELEM(orig, STARTINGZ(orig), STARTINGY(orig), STARTINGX(orig)) = static_cast<RFLOAT>(1e-6f);
		A3D_ELEM(orig, FINISHINGZ(orig), FINISHINGY(orig), FINISHINGX(orig)) = static_cast<RFLOAT>(2e-6f);
		A3D_ELEM(orig, 0, 0, 0) = static_cast<RFLOAT>(0.75f);

		MlModel model;
		initSingleMaskModel(model, orig);
		const double orig_bytes = model.bodyMaskBytes();

		model.compactBodyMask(model.masks_bodies[0]);
		// Bounding box spans the full grid, so kind 0 storage is still full grid before floatBodyMask().
		REQUIRE_FALSE(model.bodyMaskIsCompact(0));

		const bool promoted = model.floatBodyMask(0);
		if (sizeof(RFLOAT) > sizeof(float))
		{
			REQUIRE(promoted);
			REQUIRE(model.bodyMaskKind(0) == 1);
			REQUIRE(model.bodyMaskIsCompact(0));
			REQUIRE(model.bodyMaskBytes() == Approx(orig_bytes * 0.5));
		}
		else
		{
			REQUIRE_FALSE(promoted);
		}

		MultidimArray<RFLOAT> scratch;
		requireBitExact(model.bodyMaskFull(0, scratch), orig);
	}

	SECTION("All +0.0 mask compacts to single voxel and expands bit-exactly")
	{
		MultidimArray<RFLOAT> orig = makeZeroGrid(D, D, D);
		MlModel model;
		initSingleMaskModel(model, orig);

		model.compactBodyMask(model.masks_bodies[0]);
		REQUIRE(model.bodyMaskIsCompact(0));
		REQUIRE(ZSIZE(model.masks_bodies[0]) == 1);
		REQUIRE(YSIZE(model.masks_bodies[0]) == 1);
		REQUIRE(XSIZE(model.masks_bodies[0]) == 1);

		const bool promoted = model.floatBodyMask(0);
		if (sizeof(RFLOAT) > sizeof(float))
			REQUIRE(promoted);
		else
			REQUIRE_FALSE(promoted);

		MultidimArray<RFLOAT> scratch;
		requireBitExact(model.bodyMaskFull(0, scratch), orig);
	}

	SECTION("Mask containing -0.0 and NaN preserves exact bit patterns")
	{
		MultidimArray<RFLOAT> orig = makeZeroGrid(D, D, D);
		const RFLOAT neg_zero = std::copysign(static_cast<RFLOAT>(0.0), static_cast<RFLOAT>(-1.0));
		const RFLOAT qnan = std::numeric_limits<RFLOAT>::quiet_NaN();
		A3D_ELEM(orig, -4, -3, -2) = neg_zero;
		A3D_ELEM(orig, 2, 3, 4) = qnan;

		MlModel model;
		initSingleMaskModel(model, orig);

		model.compactBodyMask(model.masks_bodies[0]);
		REQUIRE(model.bodyMaskIsCompact(0));
		// Both -0.0 and NaN must stay inside the stored bounding box.
		REQUIRE(STARTINGZ(model.masks_bodies[0]) == -4);
		REQUIRE(FINISHINGZ(model.masks_bodies[0]) == 2);
		REQUIRE(STARTINGY(model.masks_bodies[0]) == -3);
		REQUIRE(FINISHINGY(model.masks_bodies[0]) == 3);
		REQUIRE(STARTINGX(model.masks_bodies[0]) == -2);
		REQUIRE(FINISHINGX(model.masks_bodies[0]) == 4);

		MultidimArray<RFLOAT> scratch;
		requireBitExact(model.bodyMaskFull(0, scratch), orig);

		// Whether or not floatBodyMask promotes (canonical NaN roundtrips in float, non-canonical does not),
		// expansion must remain strictly bit-exact.
		model.floatBodyMask(0);
		requireBitExact(model.bodyMaskFull(0, scratch), orig);
	}

	SECTION("Mask with non-float-exact double stays double and remains bit-exact")
	{
		MultidimArray<RFLOAT> orig = makeZeroGrid(D, D, D);
		// 1.0 / 3.0 is not representable exactly in IEEE-754 binary32 when RFLOAT is double.
		const RFLOAT non_float_val = static_cast<RFLOAT>(1.0) / static_cast<RFLOAT>(3.0);
		A3D_ELEM(orig, -1, 0, 1) = non_float_val;
		A3D_ELEM(orig, 1, 2, 3) = static_cast<RFLOAT>(0.1);

		MlModel model;
		initSingleMaskModel(model, orig);

		model.compactBodyMask(model.masks_bodies[0]);
		REQUIRE(model.bodyMaskIsCompact(0));

		const bool promoted = model.floatBodyMask(0);
		REQUIRE_FALSE(promoted);
		REQUIRE(model.bodyMaskKind(0) == 0);
		REQUIRE(MULTIDIM_SIZE(model.masks_bodies_f[0]) == 0);
		REQUIRE(MULTIDIM_SIZE(model.masks_bodies[0]) > 0);

		MultidimArray<RFLOAT> scratch;
		requireBitExact(model.bodyMaskFull(0, scratch), orig);
	}
}

TEST_CASE("Multibody host mem: 5 overlapping bodies bit-exact vs stock initialiseBodies", "[multibody_host_mem]")
{
	TempDirGuard tmp("/tmp/relion_test_multibody_host_mem_" + std::to_string(static_cast<long>(getpid())));
	const int B = 5;
	const long int D = 24;

	// 5 soft spherical masks with non-zero COMs arranged in a chain so adjacent/nearby pairs overlap
	// strongly while body 4 does not directly overlap body 0 (exercising both kind != 2 and kind == 2
	// branches inside recomputeOverlapMask's oldobody loop, plus transitive overlap for (0, 4)).
	const double centers[B][3] = {
		{-5.0, -3.0, -2.0},
		{-2.0, -1.0, -1.0},
		{ 0.0,  1.0,  0.0},
		{ 2.0,  2.0,  1.0},
		{ 5.0,  3.0,  2.0}
	};

	MetaDataTable MD;
	for (int b = 0; b < B; b++)
	{
		const std::string fn_mrc = tmp.path + "/body_" + std::to_string(b) + ".mrc";
		Image<RFLOAT> img;
		img() = makeSoftSphereMask(D, centers[b][0], centers[b][1], centers[b][2], 2.5, 5.5);
		img.write(FileName(fn_mrc));

		MD.addObject();
		MD.setValue(EMDL_BODY_MASK_NAME, FileName(fn_mrc));
		MD.setValue(EMDL_BODY_ROTATE_RELATIVE_TO, (b == 0) ? 2 : 1);
		MD.setValue(EMDL_BODY_SIGMA_ANG, 10.0);
		MD.setValue(EMDL_BODY_SIGMA_OFFSET_ANGSTROM, 2.0);
	}
	const std::string fn_star = tmp.path + "/bodies.star";
	MD.write(FileName(fn_star));

	SECTION("Standard overlap subtraction (norm_body_mask_overlap = false)")
	{
		MlModel stock;
		stock.pixel_size = 1.0;
		stock.norm_body_mask_overlap = false;
		stock.PPref.resize(B);
		{
			CompactBodyMasksGuard guard(false);
			stock.initialiseBodies(FileName(fn_star), FileName(tmp.path + "/stock"), /*also_initialise_rest=*/false, /*rank=*/1);
		}

		MlModel compact;
		compact.pixel_size = 1.0;
		compact.norm_body_mask_overlap = false;
		compact.PPref.resize(B);
		{
			CompactBodyMasksGuard guard(true);
			compact.initialiseBodies(FileName(fn_star), FileName(tmp.path + "/compact"), /*also_initialise_rest=*/false, /*rank=*/1);
		}

		REQUIRE(stock.nr_bodies == B);
		REQUIRE(compact.nr_bodies == B);
		REQUIRE(compact.masks_bodies.size() == stock.masks_bodies.size());
		// All pairs except (4, 0) overlap (directly or transitively), yielding 5 base + 19 overlap = 24 masks.
		REQUIRE(compact.masks_bodies.size() == static_cast<size_t>(B * B - 1));
		REQUIRE(DIRECT_A2D_ELEM(compact.pointer_body_overlap, 4, 0) == 0);
		REQUIRE(DIRECT_A2D_ELEM(compact.pointer_body_overlap, 4, 3) >= B);
		REQUIRE(DIRECT_A2D_ELEM(compact.pointer_body_overlap, 0, 4) >= B);
		REQUIRE(compact.pointer_body_overlap_inv == stock.pointer_body_overlap_inv);
		for (int ib = 0; ib < B; ib++)
			for (int ob = 0; ob < B; ob++)
				REQUIRE(DIRECT_A2D_ELEM(compact.pointer_body_overlap, ib, ob) ==
				        DIRECT_A2D_ELEM(stock.pointer_body_overlap, ib, ob));

		for (int b = 0; b < B; b++)
		{
			if (sizeof(RFLOAT) > sizeof(float))
				REQUIRE(compact.bodyMaskKind(b) == 1);
		}
		for (size_t e = B; e < compact.masks_bodies.size(); e++)
		{
			REQUIRE(compact.bodyMaskKind(static_cast<int>(e)) == 2);
			REQUIRE(MULTIDIM_SIZE(compact.masks_bodies[e]) == 0);
		}
		REQUIRE(compact.bodyMaskBytes() < stock.bodyMaskBytes() * 0.25);

		// Verify every base and overlap mask via bodyMaskFull() and direct recomputeOverlapMask().
		MultidimArray<RFLOAT> scratch;
		for (size_t e = 0; e < stock.masks_bodies.size(); e++)
		{
			const MultidimArray<RFLOAT> &view = compact.bodyMaskFull(static_cast<int>(e), scratch);
			requireBitExact(view, stock.masks_bodies[e]);
		}

		// Also exercise direct recomputeOverlapMask() with both fresh and reused output buffers.
		MultidimArray<RFLOAT> reused_out;
		for (size_t e = B; e < stock.masks_bodies.size(); e++)
		{
			MultidimArray<RFLOAT> fresh_out;
			compact.recomputeOverlapMask(static_cast<int>(e), fresh_out);
			requireBitExact(fresh_out, stock.masks_bodies[e]);

			compact.recomputeOverlapMask(static_cast<int>(e), reused_out);
			requireBitExact(reused_out, stock.masks_bodies[e]);
		}
	}

	SECTION("Normalized overlap masks (norm_body_mask_overlap = true)")
	{
		MlModel stock;
		stock.pixel_size = 1.0;
		stock.norm_body_mask_overlap = true;
		stock.PPref.resize(B);
		{
			CompactBodyMasksGuard guard(false);
			stock.initialiseBodies(FileName(fn_star), FileName(tmp.path + "/stock_norm"), /*also_initialise_rest=*/false, /*rank=*/1);
		}

		MlModel compact;
		compact.pixel_size = 1.0;
		compact.norm_body_mask_overlap = true;
		compact.PPref.resize(B);
		{
			CompactBodyMasksGuard guard(true);
			compact.initialiseBodies(FileName(fn_star), FileName(tmp.path + "/compact_norm"), /*also_initialise_rest=*/false, /*rank=*/1);
		}

		REQUIRE(stock.nr_bodies == B);
		REQUIRE(compact.nr_bodies == B);
		REQUIRE(compact.masks_bodies.size() == static_cast<size_t>(B));
		REQUIRE(stock.masks_bodies.size() == static_cast<size_t>(B));
		REQUIRE(compact.bodyMaskBytes() < stock.bodyMaskBytes());

		MultidimArray<RFLOAT> scratch;
		for (int b = 0; b < B; b++)
		{
			const MultidimArray<RFLOAT> &view = compact.bodyMaskFull(b, scratch);
			requireBitExact(view, stock.masks_bodies[b]);
		}
	}
}
