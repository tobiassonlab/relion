/***************************************************************************
 *
 * Author: "Sjors H.W. Scheres"
 * MRC Laboratory of Molecular Biology
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <omp.h>
#include "src/mask.h"

namespace
{
struct SoftMaskCosLut
{
	uint64_t radius_bits = 0;
	uint64_t cw_bits = 0;
	long int r2_lo = 0;
	long int r2_hi = -1;
	bool valid = false;
	std::vector<RFLOAT> vals;

	void ensure(RFLOAT radius, RFLOAT cosine_width)
	{
		uint64_t rb = 0, cb = 0;
		const double rd = (double)radius;
		const double cd = (double)cosine_width;
		std::memcpy(&rb, &rd, sizeof(uint64_t));
		std::memcpy(&cb, &cd, sizeof(uint64_t));
		if (valid && rb == radius_bits && cb == cw_bits)
			return;
		radius_bits = rb;
		cw_bits = cb;
		const RFLOAT radius_p = radius + cosine_width;
		const RFLOAT radius2 = radius * radius;
		const RFLOAT radius_p2 = radius_p * radius_p;
		const RFLOAT pi_over_cw = (cosine_width > (RFLOAT)0.) ? (PI / cosine_width) : (RFLOAT)0.;
		if (!std::isfinite((double)radius2) || !std::isfinite((double)radius_p2) ||
		    (double)radius2 > 1e15 || (double)radius_p2 > 1e15)
		{
			r2_lo = 1;
			r2_hi = 0;
			vals.clear();
			valid = false;
			return;
		}
		r2_lo = (long int)std::ceil((double)radius2);
		if (r2_lo < 0) r2_lo = 0;
		r2_hi = (long int)std::floor((double)radius_p2);
		if (r2_hi >= r2_lo && (r2_hi - r2_lo) < 2000000L)
		{
			const size_t n = (size_t)(r2_hi - r2_lo + 1);
			vals.resize(n);
			for (size_t idx = 0; idx < n; idx++)
			{
				const RFLOAT r2 = (RFLOAT)(r2_lo + (long int)idx);
				const RFLOAT r = sqrt(r2);
				vals[idx] = (RFLOAT)0.5 + (RFLOAT)0.5 * cos(pi_over_cw * (radius_p - r));
			}
			valid = true;
		}
		else
		{
			vals.clear();
			valid = false;
		}
	}
};

inline bool maskUseRadialLut()
{
	const char *sp = std::getenv("RELION_STOCK_PARITY");
	if (sp != nullptr && sp[0] != '\0' && std::atoi(sp) != 0)
		return false;
	const char *p = std::getenv("RELION_CPU_SKIP_ALIGN_PREP");
	if (p != nullptr && p[0] != '\0' && std::atoi(p) == 0)
		return false;
	return true;
}
} // anonymous namespace

// https://stackoverflow.com/questions/48273190/undefined-symbol-error-for-stdstringempty-c-standard-method-linking-error/48273604#48273604
#if defined(__APPLE__)
// explicit instantiation of std::string needed, otherwise we get a linker error on osx
// thats a bug in libc++, because of interaction with __attribute__ ((__visibility__("hidden"), __always_inline__)) in std::string
template class std::basic_string<char>;
#endif

// Workaround for compiler versions before 2018 update 2
#ifdef __INTEL_COMPILER
# if (__INTEL_COMPILER<1800)
#  pragma optimize ("", off)
# endif
# if (__INTEL_COMPILER==1800)
#  if (__INTEL_COMPILER_UPDATE<2)
#   pragma optimize ("", off)
#  endif
# endif
#endif
// Mask out corners outside sphere (replace by average value)
// Apply a soft mask (raised cosine with cosine_width pixels width)
void softMaskOutsideMap(MultidimArray<RFLOAT> &vol, RFLOAT radius, RFLOAT cosine_width, MultidimArray<RFLOAT> *Mnoise)
{
	vol.setXmippOrigin();
	if (radius < 0)
		radius = (RFLOAT)XSIZE(vol)/2.;
	const RFLOAT radius_p = radius + cosine_width;
	const RFLOAT radius2 = radius * radius;
	const RFLOAT radius_p2 = radius_p * radius_p;
	const RFLOAT pi_over_cw = (cosine_width > 0.) ? (PI / cosine_width) : 0.;

	const long int z0 = STARTINGZ(vol), z1 = FINISHINGZ(vol);
	const long int y0 = STARTINGY(vol), y1 = FINISHINGY(vol);
	const long int x0 = STARTINGX(vol), x1 = FINISHINGX(vol);
	const bool use_omp = (ZSIZE(vol) > 1 && NZYXSIZE(vol) > 65536)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	const bool use_lut = maskUseRadialLut();
	const RFLOAT *lut_p = nullptr;
	long int lut_lo = 0, lut_hi = -1;
	thread_local SoftMaskCosLut tl_lut;
	if (use_lut)
	{
		tl_lut.ensure(radius, cosine_width);
		if (tl_lut.valid)
		{
			lut_p = tl_lut.vals.data();
			lut_lo = tl_lut.r2_lo;
			lut_hi = tl_lut.r2_hi;
		}
	}

	RFLOAT sum_bg = 0., sum = 0.;
	if (Mnoise == NULL)
	{
		// Calculate average background value
		#pragma omp parallel for schedule(static) reduction(+:sum, sum_bg) if(use_omp)
		for (long int k = z0; k <= z1; k++)
		{
			const long int k2_i = k * k;
			for (long int i = y0; i <= y1; i++)
			{
				const long int ki2_i = k2_i + i * i;
				RFLOAT* row = &A3D_ELEM(vol, k, i, 0);
				if (lut_p != nullptr)
				{
					for (long int j = x0; j <= x1; j++)
					{
						const long int r2_i = ki2_i + j * j;
						if (r2_i < lut_lo)
							continue;
						else if (r2_i > lut_hi)
						{
							sum    += 1.;
							sum_bg += row[j];
						}
						else
						{
							const RFLOAT raisedcos = lut_p[r2_i - lut_lo];
							sum += raisedcos;
							sum_bg += raisedcos * row[j];
						}
					}
				}
				else
				{
					const RFLOAT ki2 = (RFLOAT)ki2_i;
					for (long int j = x0; j <= x1; j++)
					{
						const RFLOAT r2 = ki2 + (RFLOAT)(j * j);
						if (r2 < radius2)
							continue;
						else if (r2 > radius_p2)
						{
							sum    += 1.;
							sum_bg += row[j];
						}
						else
						{
							const RFLOAT r = sqrt(r2);
							const RFLOAT raisedcos = 0.5 + 0.5 * cos(pi_over_cw * (radius_p - r));
							sum += raisedcos;
							sum_bg += raisedcos * row[j];
						}
					}
				}
			}
		}
		sum_bg /= sum;
	}

	// Apply noisy or average background value
	#pragma omp parallel for schedule(static) if(use_omp)
	for (long int k = z0; k <= z1; k++)
	{
		const long int k2_i = k * k;
		for (long int i = y0; i <= y1; i++)
		{
			const long int ki2_i = k2_i + i * i;
			RFLOAT* row = &A3D_ELEM(vol, k, i, 0);
			const RFLOAT* nrow = (Mnoise == NULL) ? NULL : &A3D_ELEM(*Mnoise, k, i, 0);
			if (lut_p != nullptr)
			{
				for (long int j = x0; j <= x1; j++)
				{
					const long int r2_i = ki2_i + j * j;
					if (r2_i < lut_lo)
						continue;
					else if (r2_i > lut_hi)
					{
						row[j] = (nrow == NULL) ? sum_bg : nrow[j];
					}
					else
					{
						const RFLOAT raisedcos = lut_p[r2_i - lut_lo];
						const RFLOAT add = (nrow == NULL) ? sum_bg : nrow[j];
						row[j] = ((RFLOAT)1. - raisedcos) * row[j] + raisedcos * add;
					}
				}
			}
			else
			{
				const RFLOAT ki2 = (RFLOAT)ki2_i;
				for (long int j = x0; j <= x1; j++)
				{
					const RFLOAT r2 = ki2 + (RFLOAT)(j * j);
					if (r2 < radius2)
						continue;
					else if (r2 > radius_p2)
					{
						row[j] = (nrow == NULL) ? sum_bg : nrow[j];
					}
					else
					{
						const RFLOAT r = sqrt(r2);
						const RFLOAT raisedcos = 0.5 + 0.5 * cos(pi_over_cw * (radius_p - r));
						const RFLOAT add = (nrow == NULL) ? sum_bg : nrow[j];
						row[j] = (1. - raisedcos) * row[j] + raisedcos * add;
					}
				}
			}
		}
	}
}

// May27,2015 - Shaoda, Helical refinement
void softMaskOutsideMapForHelix(
		MultidimArray<RFLOAT> &vol,
		RFLOAT psi_deg,
		RFLOAT tilt_deg,
		RFLOAT mask_sphere_radius_pix,
		RFLOAT mask_cyl_radius_pix,
		RFLOAT cosine_width,
		MultidimArray<RFLOAT> *Mnoise)
{
	Matrix1D<RFLOAT> coords;
	Matrix2D<RFLOAT> A;
	RFLOAT sum_bg, sum, R1, R2, D1, D2, r, d, noise_w, noise_w1, noise_w2, noise_val;
	int dim = vol.getDim();
	int boxsize = -1;

	// Center the box
	vol.setXmippOrigin();
	// Dimension of a particle (box) should be 2 or 3
	if ( (dim != 2) && (dim != 3) )
	{
		REPORT_ERROR("mask.cpp::softMaskOutsideMapForHelix(): Dimension of particles should be 2 or 3!");
		return;
	}
	// Check the shape of Mnoise
	if ( (Mnoise != NULL) && ((*Mnoise).sameShape(vol) == false) )
	{
		REPORT_ERROR("mask.cpp::softMaskOutsideMapForHelix(): Input particle and Mnoise should have same shape!");
		return;
	}
	// Box size is the minimum value of the 2 or 3 dimensions
	boxsize = (XSIZE(vol) < YSIZE(vol)) ? XSIZE(vol) : YSIZE(vol);
	// If it is a 2D particle, tilt angle does not apply
	if (dim == 2)
		tilt_deg = 0.;
	else
		boxsize = (boxsize < ZSIZE(vol)) ? boxsize : ZSIZE(vol);
	boxsize = boxsize / 2 - ((boxsize + 1) % 2);

	// Diameter of the cylindrical mask around the helix should not exceed the box size, otherwise noise cannot be estimated
	if ( (cosine_width < 0.)
			|| (mask_sphere_radius_pix < 1.) || (mask_sphere_radius_pix > boxsize)
			|| (mask_cyl_radius_pix < 1.) || (mask_cyl_radius_pix > boxsize)
			|| (mask_sphere_radius_pix < mask_cyl_radius_pix) ) {
        std::cerr << " cosine_width= " << cosine_width << std::endl;
        std::cerr << " boxsize= " << boxsize << std::endl;
        std::cerr << " mask_sphere_radius_pix= " << mask_sphere_radius_pix << std::endl;
        std::cerr << " mask_cyl_radius_pix= " << mask_cyl_radius_pix << std::endl;
        REPORT_ERROR("mask.cpp::softMaskOutsideMapForHelix(): Invalid radii of spherical and cylindrical masks or soft cosine widths! Is boxsize > mask_sphere_radius > mask_cyl_radius?");
    }

	// Spherical mask: 0 < R1 < R2
	R1 = mask_sphere_radius_pix;
	R2 = R1 + cosine_width;
	// Cylindrical mask: 0 < D1 < D2
	D1 = mask_cyl_radius_pix;
	D2 = D1 + cosine_width;

	// Init coords
	coords.clear();
	coords.resize(3);
	coords.initZeros();

	// Init rotational matrix A
	A.clear();
	A.resize(3, 3);

	// Rotate the particle (helical axes are X and Z for 2D and 3D segments respectively)
	Euler_angles2matrix(0., tilt_deg, psi_deg, A, false);
	// Don't put negative signs before tilt and psi values, use 'transpose' instead
	A = A.transpose();

	// Calculate noise weights for all voxels
	sum_bg = sum = 0.;
	if (Mnoise == NULL)
	{
		FOR_ALL_ELEMENTS_IN_ARRAY3D(vol)
		{
			// X, Y, Z coordinates
			if (dim == 3)
				ZZ(coords) = ((RFLOAT)(k));
			else
				ZZ(coords) = 0.;
			YY(coords) = ((RFLOAT)(i));
			XX(coords) = ((RFLOAT)(j));
			// Rotate
			coords = A * coords;

			// Distance from the point to helical axis (perpendicular to X axis)
			if (dim == 3)
				d = sqrt(YY(coords) * YY(coords) + XX(coords) * XX(coords));
			else
				d = ABS(YY(coords));
			if (d > D2) // Noise areas (get values for noise estimations)
			{
				sum_bg += A3D_ELEM(vol, k, i, j);
				sum += 1.;
			}
			else if (d > D1) // Edges of noise areas (get values and weights for noise estimations)
			{
				noise_w = 0.5 + 0.5 * cos(PI * (D2 - d) / cosine_width );
				sum_bg += noise_w * A3D_ELEM(vol, k, i, j);
				sum += noise_w;
			}
		}
		// Test (this should not happen)
		if (sum < 0.00001)
			REPORT_ERROR("mask.cpp::softMaskOutsideMapForHelix(): No background (noise) areas found in this particle!");
		sum_bg /= sum;
	}

	// Apply noisy or average background value
	noise_val = sum_bg;
	FOR_ALL_ELEMENTS_IN_ARRAY3D(vol)
	{
		// X, Y, Z coordinates
		if (dim == 3)
			ZZ(coords) = ((RFLOAT)(k));
		else
			ZZ(coords) = 0.;
		YY(coords) = ((RFLOAT)(i));
		XX(coords) = ((RFLOAT)(j));

		// Rotate
		coords = A * coords;

		// Distance from the point to helical axis (perpendicular to X axis)
		if (dim == 3)
			d = sqrt(YY(coords) * YY(coords) + XX(coords) * XX(coords));
		else
			d = ABS(YY(coords));

		// Distance from the origin
		r = (RFLOAT)(i * i + j * j);
		if (dim == 3)
			r += (RFLOAT)(k * k);
		r = sqrt(r);

		// Info areas
		if ( (r < R1) && (d < D1) )
			continue;

		if (Mnoise != NULL)
			noise_val = A3D_ELEM(*Mnoise, k, i, j);

		if ( (r > R2) || (d > D2) )  // Noise areas, fill in background values
			A3D_ELEM(vol, k, i, j) = noise_val;
		else // Edges of info areas
		{
			noise_w1 = noise_w2 = 0.;
			if (r > R1)
				noise_w1 = 0.5 + 0.5 * cos(PI * (R2 - r) / cosine_width );
			if (d > D1)
				noise_w2 = 0.5 + 0.5 * cos(PI * (D2 - d) / cosine_width );
			noise_w = (noise_w1 > noise_w2) ? (noise_w1) : (noise_w2);
			A3D_ELEM(vol, k, i, j) = (1. - noise_w) * A3D_ELEM(vol, k, i, j) + noise_w * noise_val;
		}
	}
	return;
}

// Workaround for compiler versions before 2018 update 2
#ifdef __INTEL_COMPILER
# if (__INTEL_COMPILER<1800)
#  pragma optimize ("", on)
# endif
# if (__INTEL_COMPILER==1800)
#  if (__INTEL_COMPILER_UPDATE<2)
#   pragma optimize ("", on)
#  endif
# endif
#endif

void softMaskOutsideMap(MultidimArray<RFLOAT> &vol, MultidimArray<RFLOAT> &msk, bool invert_mask)
{

	if (msk.computeMax() > 1. || msk.computeMin() < 0.)
	{
		std::cerr << " msk.computeMax()= " << msk.computeMax() << " msk.computeMin()= " << msk.computeMin() << std::endl;
		REPORT_ERROR("ERROR: Values in the solvent mask should be between zero and one.");
	}
	if (!(msk.sameShape(vol)))
		REPORT_ERROR("ERROR: Solvent mask does not have the same size as the reference vol.");

	// Replace solvent by the average value in the solvent region
	RFLOAT sum = 0.;
	RFLOAT sum_bg = 0.;
	RFLOAT solv;
	FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY3D(msk)
	{
		solv = (invert_mask) ? DIRECT_A3D_ELEM(msk, k, i, j) : 1. - DIRECT_A3D_ELEM(msk, k, i, j);
		sum    += solv;
		sum_bg += solv * DIRECT_A3D_ELEM(vol, k, i, j);
	}
	sum_bg /= sum;

	FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY3D(msk)
	{
		solv = (invert_mask) ? DIRECT_A3D_ELEM(msk, k, i, j) : 1. - DIRECT_A3D_ELEM(msk, k, i, j);
		DIRECT_A3D_ELEM(vol, k, i, j) = ( 1. - solv) * DIRECT_A3D_ELEM(vol, k, i, j) + solv * sum_bg;
	}


}

namespace
{

inline int64_t sedtFloorDivI64(int64_t num, int64_t den)
{
	int64_t q = num / den;
	int64_t r = num % den;
	if (r < 0)
		q -= 1;
	return q;
}

// Exact 1D Meijster (2000) lower-envelope parabola scan for squared Euclidean distance transform.
// Computes out[u] = min_{0 <= i < n} (g[i] + (u - i)^2), clamped at inf_d2.
inline void sedtMeijster1D(
	int n,
	const int64_t * __restrict__ g,
	int64_t inf_d2,
	int * __restrict__ s,
	int * __restrict__ t,
	int64_t * __restrict__ out)
{
	int q = -1;
	for (int u = 0; u < n; u++)
	{
		const int64_t gu = g[u];
		if (gu >= inf_d2)
			continue;
		while (q >= 0)
		{
			const int64_t sq = s[q];
			const int64_t tq = t[q];
			const int64_t d1 = tq - sq;
			const int64_t d2 = tq - u;
			if (g[sq] + d1 * d1 > gu + d2 * d2)
				q--;
			else
				break;
		}
		if (q < 0)
		{
			q = 0;
			s[0] = u;
			t[0] = 0;
		}
		else
		{
			const int64_t sq = s[q];
			const int64_t num = (int64_t)u * u - sq * sq + gu - g[sq];
			const int64_t w = 1 + sedtFloorDivI64(num, 2LL * ((int64_t)u - sq));
			if (w < (int64_t)n)
			{
				q++;
				s[q] = u;
				t[q] = (int)w;
			}
		}
	}

	if (q < 0)
	{
		for (int u = 0; u < n; u++)
			out[u] = inf_d2;
		return;
	}

	for (int u = n - 1; u >= 0; u--)
	{
		const int64_t du = (int64_t)u - (int64_t)s[q];
		const int64_t d2 = g[s[q]] + du * du;
		out[u] = (d2 < inf_d2) ? d2 : inf_d2;
		if (u == t[q])
			q--;
	}
}

// Run exact 3D (or 2D/1D) separable squared Euclidean distance transform to feature voxels
// (mask > 0.999 if feature_is_one, else mask < 0.001) and apply writeVoxel(idx, d2) to non-feature voxels.
template <typename WriteVoxelFn>
void runExactSEDTStage(
	MultidimArray<RFLOAT> &msk,
	bool feature_is_one,
	RFLOAT radius_abs,
	int n_threads,
	WriteVoxelFn &&writeVoxel)
{
	const int Z = (int)ZSIZE(msk);
	const int Y = (int)YSIZE(msk);
	const int X = (int)XSIZE(msk);
	if (Z <= 0 || Y <= 0 || X <= 0)
		return;

	const size_t xy_size = (size_t)Y * (size_t)X;
	const size_t total = (size_t)Z * xy_size;
	const RFLOAT *msk_ptr = MULTIDIM_ARRAY(msk);

	const int64_t box_max_d2 = (int64_t)(Z - 1) * (Z - 1)
	                         + (int64_t)(Y - 1) * (Y - 1)
	                         + (int64_t)(X - 1) * (X - 1);
	const bool use_u16 = (radius_abs <= 255.0);
	const int64_t inf_d2 = use_u16
		? std::min<int64_t>(65535LL, box_max_d2 + 1LL)
		: (box_max_d2 + 1LL);

	// 2D / 1D fast path (Z == 1): no intermediate 3D volume needed at all!
	if (Z == 1)
	{
		std::vector<int64_t> d1(xy_size, inf_d2);
		const int inf_1d = X + 1;
		const bool use_omp = (n_threads > 1 && Y >= 32)
#ifdef _OPENMP
			&& !omp_in_parallel()
#endif
			;
		#pragma omp parallel for schedule(static) num_threads(n_threads) if(use_omp)
		for (int y = 0; y < Y; y++)
		{
			const RFLOAT *row_m = msk_ptr + (size_t)y * X;
			int64_t *row_d = d1.data() + (size_t)y * X;
			int dist = inf_1d;
			for (int x = 0; x < X; x++)
			{
				const bool is_feat = feature_is_one ? (row_m[x] > 0.999) : (row_m[x] < 0.001);
				if (is_feat) dist = 0;
				else if (dist < inf_1d) dist++;
				row_d[x] = dist;
			}
			dist = inf_1d;
			for (int x = X - 1; x >= 0; x--)
			{
				const bool is_feat = feature_is_one ? (row_m[x] > 0.999) : (row_m[x] < 0.001);
				if (is_feat) dist = 0;
				else if (dist < inf_1d) dist++;
				const int best = (dist < (int)row_d[x]) ? dist : (int)row_d[x];
				if (best >= inf_1d)
					row_d[x] = inf_d2;
				else
				{
					const int64_t d2 = (int64_t)best * best;
					row_d[x] = (d2 < inf_d2) ? d2 : inf_d2;
				}
			}
		}

		if (Y == 1)
		{
			for (int x = 0; x < X; x++)
			{
				const bool is_feat = feature_is_one ? (msk_ptr[x] > 0.999) : (msk_ptr[x] < 0.001);
				if (!is_feat && d1[x] < inf_d2)
					writeVoxel((size_t)x, d1[x]);
			}
			return;
		}

		const bool use_omp_x = (n_threads > 1 && X >= 32)
#ifdef _OPENMP
			&& !omp_in_parallel()
#endif
			;
		#pragma omp parallel num_threads(n_threads) if(use_omp_x)
		{
			std::vector<int64_t> col_g(Y), col_out(Y);
			std::vector<int> s(Y), t(Y);
			#pragma omp for schedule(static)
			for (int x = 0; x < X; x++)
			{
				for (int y = 0; y < Y; y++)
					col_g[y] = d1[(size_t)y * X + x];
				sedtMeijster1D(Y, col_g.data(), inf_d2, s.data(), t.data(), col_out.data());
				for (int y = 0; y < Y; y++)
				{
					const size_t idx = (size_t)y * X + x;
					const bool is_feat = feature_is_one ? (msk_ptr[idx] > 0.999) : (msk_ptr[idx] < 0.001);
					if (!is_feat && col_out[y] < inf_d2)
						writeVoxel(idx, col_out[y]);
				}
			}
		}
		return;
	}

	// 3D path (Z > 1): Fused Pass 1 (X) + Pass 2 (Y) per Z-slice -> compact D_vol (uint16_t or int64_t),
	// followed by tiled Pass 3 (Z) writing directly into msk_out.
	std::vector<uint16_t> d2_u16;
	std::vector<int32_t> d2_i32;
	std::vector<int64_t> d2_i64;
	const bool use_i32 = (!use_u16 && box_max_d2 < (int64_t)INT32_MAX);
	if (use_u16)
		d2_u16.resize(total);
	else if (use_i32)
		d2_i32.resize(total);
	else
		d2_i64.resize(total);

	const int inf_1d = X + 1;
	const bool use_omp_z = (n_threads > 1 && Z >= 2)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	constexpr int TILE_X = 64;

	// Pass 1 (X) + Pass 2 (Y) fused per Z-slice
	#pragma omp parallel num_threads(n_threads) if(use_omp_z)
	{
		std::vector<int64_t> slice_d1(xy_size);
		std::vector<int64_t> col_g(Y), col_out(Y);
		std::vector<int> s(Y), t(Y);

		#pragma omp for schedule(static)
		for (int z = 0; z < Z; z++)
		{
			const size_t z_off = (size_t)z * xy_size;
			const RFLOAT *z_msk = msk_ptr + z_off;

			// Pass 1: exact 1D X distance squared into thread-local L2 slice_d1
			bool slice_has_any = false;
			for (int y = 0; y < Y; y++)
			{
				const RFLOAT *row_m = z_msk + (size_t)y * X;
				int64_t *row_d = slice_d1.data() + (size_t)y * X;
				int dist = inf_1d;
				for (int x = 0; x < X; x++)
				{
					const bool is_feat = feature_is_one ? (row_m[x] > 0.999) : (row_m[x] < 0.001);
					if (is_feat)
					{
						dist = 0;
						slice_has_any = true;
					}
					else if (dist < inf_1d)
					{
						dist++;
					}
					row_d[x] = dist;
				}
				if (dist == inf_1d)
				{
					// Entire row had no features
					for (int x = 0; x < X; x++)
						row_d[x] = inf_d2;
					continue;
				}
				dist = inf_1d;
				for (int x = X - 1; x >= 0; x--)
				{
					const bool is_feat = feature_is_one ? (row_m[x] > 0.999) : (row_m[x] < 0.001);
					if (is_feat) dist = 0;
					else if (dist < inf_1d) dist++;
					const int best = (dist < (int)row_d[x]) ? dist : (int)row_d[x];
					const int64_t d2 = (int64_t)best * best;
					row_d[x] = (d2 < inf_d2) ? d2 : inf_d2;
				}
			}

			if (!slice_has_any)
			{
				if (use_u16)
					std::fill_n(d2_u16.data() + z_off, xy_size, (uint16_t)inf_d2);
				else if (use_i32)
					std::fill_n(d2_i32.data() + z_off, xy_size, (int32_t)inf_d2);
				else
					std::fill_n(d2_i64.data() + z_off, xy_size, inf_d2);
				continue;
			}

			// Pass 2: tiled 1D Y Meijster scan on slice_d1 -> write to d2 volume
			for (int x0 = 0; x0 < X; x0 += TILE_X)
			{
				const int x1 = std::min(x0 + TILE_X, X);
				for (int x = x0; x < x1; x++)
				{
					for (int y = 0; y < Y; y++)
						col_g[y] = slice_d1[(size_t)y * X + x];
					sedtMeijster1D(Y, col_g.data(), inf_d2, s.data(), t.data(), col_out.data());
					if (use_u16)
					{
						uint16_t *dst = d2_u16.data() + z_off + x;
						for (int y = 0; y < Y; y++)
							dst[(size_t)y * X] = (uint16_t)col_out[y];
					}
					else if (use_i32)
					{
						int32_t *dst = d2_i32.data() + z_off + x;
						for (int y = 0; y < Y; y++)
							dst[(size_t)y * X] = (int32_t)col_out[y];
					}
					else
					{
						int64_t *dst = d2_i64.data() + z_off + x;
						for (int y = 0; y < Y; y++)
							dst[(size_t)y * X] = col_out[y];
					}
				}
			}
		}
	}

	// Pass 3 (Z): tiled gather (Z x TILE_X) -> 1D Meijster along Z -> direct writeback into msk
	const bool use_omp_y = (n_threads > 1 && Y >= 2)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	#pragma omp parallel num_threads(n_threads) if(use_omp_y)
	{
		std::vector<int64_t> tile_g((size_t)TILE_X * (size_t)Z);
		std::vector<int64_t> col_out(Z);
		std::vector<int> s(Z), t(Z);

		#pragma omp for schedule(static)
		for (int y = 0; y < Y; y++)
		{
			const size_t y_off = (size_t)y * (size_t)X;
			for (int x0 = 0; x0 < X; x0 += TILE_X)
			{
				const int nx = std::min(TILE_X, X - x0);
				// Gather Z x nx into transposed [nx][Z] for contiguous Z-envelope scans
				if (use_u16)
				{
					for (int z = 0; z < Z; z++)
					{
						const uint16_t *src = d2_u16.data() + (size_t)z * xy_size + y_off + x0;
						for (int dx = 0; dx < nx; dx++)
							tile_g[(size_t)dx * Z + z] = (int64_t)src[dx];
					}
				}
				else if (use_i32)
				{
					for (int z = 0; z < Z; z++)
					{
						const int32_t *src = d2_i32.data() + (size_t)z * xy_size + y_off + x0;
						for (int dx = 0; dx < nx; dx++)
							tile_g[(size_t)dx * Z + z] = (int64_t)src[dx];
					}
				}
				else
				{
					for (int z = 0; z < Z; z++)
					{
						const int64_t *src = d2_i64.data() + (size_t)z * xy_size + y_off + x0;
						for (int dx = 0; dx < nx; dx++)
							tile_g[(size_t)dx * Z + z] = src[dx];
					}
				}

				for (int dx = 0; dx < nx; dx++)
				{
					const int64_t *g_col = tile_g.data() + (size_t)dx * Z;
					sedtMeijster1D(Z, g_col, inf_d2, s.data(), t.data(), col_out.data());
					const size_t x_idx = y_off + (size_t)(x0 + dx);
					for (int z = 0; z < Z; z++)
					{
						const int64_t d2 = col_out[z];
						if (d2 > 0 && d2 < inf_d2)
						{
							const size_t idx = (size_t)z * xy_size + x_idx;
							writeVoxel(idx, d2);
						}
					}
				}
			}
		}
	}
}

} // anonymous namespace

void autoMask(MultidimArray<RFLOAT> &img_in, MultidimArray<RFLOAT> &msk_out,
		RFLOAT ini_mask_density_threshold, RFLOAT extend_ini_mask, RFLOAT width_soft_mask_edge, bool verb, int n_threads)
{
	if (n_threads < 1)
		n_threads = 1;

	// Resize output mask safely (supports in-place &img_in == &msk_out without destroying input!)
	img_in.setXmippOrigin();
	if (&img_in != &msk_out)
	{
		msk_out.reshape(img_in);
		msk_out.setXmippOrigin();
	}

	const long int ntot = NZYXSIZE(img_in);
	if (ntot <= 0)
		return;

	const RFLOAT *in_ptr = MULTIDIM_ARRAY(img_in);
	RFLOAT *out_ptr = MULTIDIM_ARRAY(msk_out);

	// A. Calculate initial binary mask based on density threshold
	long int cnt_ones = 0;
	const bool use_omp_a = (n_threads > 1 && ntot >= 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	#pragma omp parallel for schedule(static) num_threads(n_threads) reduction(+:cnt_ones) if(use_omp_a)
	for (long int n = 0; n < ntot; n++)
	{
		if (in_ptr[n] >= ini_mask_density_threshold)
		{
			out_ptr[n] = 1.;
			cnt_ones++;
		}
		else
		{
			out_ptr[n] = 0.;
		}
	}

	// B. Exact extend/shrink initial binary mask via O(N^3) 3D Separable Euclidean Distance Transform
	if (extend_ini_mask > 0. || extend_ini_mask < 0.)
	{
		if (verb)
		{
			if (extend_ini_mask > 0.)
				std::cout << "== Extending initial binary mask ..." << std::endl;
			else
				std::cout << "== Shrinking initial binary mask ..." << std::endl;
			init_progress_bar(100);
		}

		const RFLOAT extend_abs = ABS(extend_ini_mask);
		const RFLOAT extend_ini_mask2 = extend_ini_mask * extend_ini_mask;

		// Strict inequality r2 < E^2 only flips non-feature voxels when E^2 > 1.0 and both 0s and 1s exist
		if (extend_ini_mask2 > 1.0 && cnt_ones > 0 && cnt_ones < ntot)
		{
			if (extend_ini_mask > 0.)
			{
				runExactSEDTStage(msk_out, /*feature_is_one=*/true, extend_abs, n_threads,
					[out_ptr, extend_ini_mask2](size_t idx, int64_t d2) {
						if ((RFLOAT)d2 < extend_ini_mask2)
							out_ptr[idx] = 1.;
					});
			}
			else
			{
				runExactSEDTStage(msk_out, /*feature_is_one=*/false, extend_abs, n_threads,
					[out_ptr, extend_ini_mask2](size_t idx, int64_t d2) {
						if ((RFLOAT)d2 < extend_ini_mask2)
							out_ptr[idx] = 0.;
					});
			}

			// Recompute cnt_ones cheaply only if Stage C will run
			if (width_soft_mask_edge > 0.)
			{
				cnt_ones = 0;
				#pragma omp parallel for schedule(static) num_threads(n_threads) reduction(+:cnt_ones) if(use_omp_a)
				for (long int n = 0; n < ntot; n++)
				{
					if (out_ptr[n] > 0.999)
						cnt_ones++;
				}
			}
		}

		if (verb)
			progress_bar(100);
	}

	// C. Exact raised-cosine soft edge via second O(N^3) 3D SEDT (never fused with Step B!)
	if (width_soft_mask_edge > 0.)
	{
		if (verb)
		{
			std::cout << "== Making a soft edge on the extended mask ..." << std::endl;
			init_progress_bar(100);
		}

		const RFLOAT width_soft_mask_edge2 = width_soft_mask_edge * width_soft_mask_edge;
		if (width_soft_mask_edge2 > 1.0 && cnt_ones > 0 && cnt_ones < ntot)
		{
			const int64_t Z = ZSIZE(msk_out), Y = YSIZE(msk_out), X = XSIZE(msk_out);
			const int64_t box_max_d2 = (Z - 1) * (Z - 1) + (Y - 1) * (Y - 1) + (X - 1) * (X - 1);
			const int64_t max_lut_d2 = std::min<int64_t>(
				(int64_t)std::ceil((double)width_soft_mask_edge2),
				std::min<int64_t>(box_max_d2 + 1LL, 1048576LL));
			std::vector<RFLOAT> cos_lut((size_t)std::max<int64_t>(1, max_lut_d2), 0.0);
			for (int64_t d2 = 1; d2 < max_lut_d2; d2++)
			{
				if ((RFLOAT)d2 < width_soft_mask_edge2)
					cos_lut[(size_t)d2] = 0.5 + 0.5 * cos(PI * sqrt((RFLOAT)d2) / width_soft_mask_edge);
			}
			const RFLOAT *lut_ptr = cos_lut.data();

			runExactSEDTStage(msk_out, /*feature_is_one=*/true, width_soft_mask_edge, n_threads,
				[out_ptr, lut_ptr, max_lut_d2, width_soft_mask_edge, width_soft_mask_edge2](size_t idx, int64_t d2) {
					if ((RFLOAT)d2 < width_soft_mask_edge2)
					{
						if (d2 < max_lut_d2)
							out_ptr[idx] = lut_ptr[(size_t)d2];
						else
							out_ptr[idx] = 0.5 + 0.5 * cos(PI * sqrt((RFLOAT)d2) / width_soft_mask_edge);
					}
				});
		}

		if (verb)
			progress_bar(100);
	}
}

void raisedCosineMask(MultidimArray<RFLOAT> &mask, RFLOAT radius, RFLOAT radius_p, int x, int y, int z)
{
	mask.setXmippOrigin();
	const long int z0 = STARTINGZ(mask), z1 = FINISHINGZ(mask);
	const long int y0 = STARTINGY(mask), y1 = FINISHINGY(mask);
	const long int x0 = STARTINGX(mask), x1 = FINISHINGX(mask);
#ifdef RELION_SINGLE_PRECISION
	constexpr double kRelMargin = 1e-5;
	constexpr double kAbsMargin = 1e-5;
#else
	constexpr double kRelMargin = 1e-12;
	constexpr double kAbsMargin = 1e-9;
#endif
	const double r_hi = std::max(0.0, (double)radius_p * (1.0 + kRelMargin) + kAbsMargin);
	const double r_lo = std::max(0.0, (double)radius * (1.0 - kRelMargin) - kAbsMargin);
	const double r2_hi = r_hi * r_hi;
	const double r2_lo = r_lo * r_lo;
	const bool use_omp = (ZSIZE(mask) > 1 && NZYXSIZE(mask) > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	#pragma omp parallel for schedule(static) if(use_omp)
	for (long int k = z0; k <= z1; k++)
	{
		const double dk2 = (double)(z - k) * (double)(z - k);
		for (long int i = y0; i <= y1; i++)
		{
			const double dki2 = dk2 + (double)(y - i) * (double)(y - i);
			RFLOAT *row = &A3D_ELEM(mask, k, i, x0);
			if (radius_p >= 0.0 && dki2 > r2_hi)
			{
				std::memset(row, 0, (size_t)(x1 - x0 + 1) * sizeof(RFLOAT));
				continue;
			}
			for (long int j = x0; j <= x1; j++)
			{
				const double r2 = dki2 + (double)(x - j) * (double)(x - j);
				if (radius_p >= 0.0 && r2 > r2_hi)
				{
					row[j - x0] = 0.;
				}
				else if (radius > 0.0 && r2 < r2_lo)
				{
					row[j - x0] = 1.;
				}
				else
				{
					const RFLOAT d = sqrt((RFLOAT)r2);
					if (d > radius_p)
						row[j - x0] = 0.;
					else if (d < radius)
						row[j - x0] = 1.;
					else
						row[j - x0] = 0.5 - 0.5 * cos(PI * (radius_p - d) / (radius_p - radius));
				}
			}
		}
	}
}

void raisedCrownMask(MultidimArray<RFLOAT> &mask, RFLOAT inner_radius, RFLOAT outer_radius, RFLOAT width, RFLOAT x, RFLOAT y, RFLOAT z)
{
	const RFLOAT inner_border = inner_radius - width;
	const RFLOAT outer_border = outer_radius + width;

	mask.setXmippOrigin();
	const long int z0 = STARTINGZ(mask), z1 = FINISHINGZ(mask);
	const long int y0 = STARTINGY(mask), y1 = FINISHINGY(mask);
	const long int x0 = STARTINGX(mask), x1 = FINISHINGX(mask);
#ifdef RELION_SINGLE_PRECISION
	constexpr double kRelMargin = 1e-5;
	constexpr double kAbsMargin = 1e-5;
#else
	constexpr double kRelMargin = 1e-12;
	constexpr double kAbsMargin = 1e-9;
#endif
	const double ob_hi = std::max(0.0, (double)outer_border * (1.0 + kRelMargin) + kAbsMargin);
	const double r2_ob_hi = ob_hi * ob_hi;
	const double ib_lo = (inner_border > 0.0) ? std::max(0.0, (double)inner_border * (1.0 - kRelMargin) - kAbsMargin) : -1.0;
	const double r2_ib_lo = (ib_lo > 0.0) ? (ib_lo * ib_lo) : -1.0;
	const double ir_hi = std::max(0.0, (double)inner_radius * (1.0 + kRelMargin) + kAbsMargin);
	const double or_lo = std::max(0.0, (double)outer_radius * (1.0 - kRelMargin) - kAbsMargin);
	const double r2_ir_hi = ir_hi * ir_hi;
	const double r2_or_lo = or_lo * or_lo;
	const bool use_omp = (ZSIZE(mask) > 1 && NZYXSIZE(mask) > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	#pragma omp parallel for schedule(static) if(use_omp)
	for (long int k = z0; k <= z1; k++)
	{
		const double dk2 = (double)(z - k) * (double)(z - k);
		for (long int i = y0; i <= y1; i++)
		{
			const double dki2 = dk2 + (double)(y - i) * (double)(y - i);
			RFLOAT *row = &A3D_ELEM(mask, k, i, x0);
			if (outer_border >= 0.0 && dki2 > r2_ob_hi)
			{
				std::memset(row, 0, (size_t)(x1 - x0 + 1) * sizeof(RFLOAT));
				continue;
			}
			for (long int j = x0; j <= x1; j++)
			{
				const double r2 = dki2 + (double)(x - j) * (double)(x - j);
				if (outer_border >= 0.0 && r2 > r2_ob_hi)
				{
					row[j - x0] = 0.;
				}
				else if (r2_ib_lo > 0.0 && r2 < r2_ib_lo)
				{
					row[j - x0] = 0.;
				}
				else if (inner_radius >= 0.0 && outer_radius > inner_radius && r2 > r2_ir_hi && r2 < r2_or_lo)
				{
					row[j - x0] = 1.;
				}
				else
				{
					const RFLOAT d = sqrt((RFLOAT)r2);
					if (d < inner_border)
						row[j - x0] = 0.;
					else if (d < inner_radius)
						row[j - x0] = 0.5 - 0.5 * cos(PI * (d - inner_border) / width);
					else if (d < outer_radius)
						row[j - x0] = 1.;
					else if (d < outer_border)
						row[j - x0] = 0.5 - 0.5 * cos(PI * (outer_border - d) / width);
					else
						row[j - x0] = 0.;
				}
			}
		}
	}
}


