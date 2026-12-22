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

#ifndef CPU_SKIP_ALIGN_KERNELS_H_
#define CPU_SKIP_ALIGN_KERNELS_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "src/complex.h"
#include "src/macros.h"
#include "src/matrix2d.h"
#include "src/multidim_array.h"
#include "src/projector.h"

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
#define RELION_CPU_SA_HAS_X86_DISPATCH 1
#include <immintrin.h>
#else
#define RELION_CPU_SA_HAS_X86_DISPATCH 0
#endif

namespace cpu_sa
{

static constexpr int TILE = 64;
static constexpr int BP_CORE_R = 12;
static constexpr int BP_Z_SLABS = 64;

inline bool isStockParityEnabled()
{
	const char *sp = std::getenv("RELION_STOCK_PARITY");
	return (sp != nullptr && sp[0] != '\0' && std::atoi(sp) != 0);
}

inline int readEnvMode(const char *name, int default_val = 1)
{
	if (isStockParityEnabled())
		return 0;
	const char *v = std::getenv(name);
	if (v == nullptr || v[0] == '\0')
		return default_val;
	const int m = std::atoi(v);
	return (m < 0) ? 0 : ((m > 2) ? 2 : m);
}

// Runtime controls (all forced to 0 when RELION_STOCK_PARITY=1)
inline int fusedMode() { return readEnvMode("RELION_CPU_SKIP_ALIGN_FUSED", 1); }
inline int bpMode()    { return readEnvMode("RELION_CPU_SKIP_ALIGN_BP", 1); }
inline int prepMode()  { return readEnvMode("RELION_CPU_SKIP_ALIGN_PREP", 1); }
inline int par3dMode() { return readEnvMode("RELION_CPU_3D_CLASS_PAR", 1); }

enum SimdTier
{
	SIMD_SCALAR = 0,
	SIMD_AVX2   = 1,
	SIMD_AVX512 = 2
};

inline bool cpuSupportsAvx2Fma()
{
#if RELION_CPU_SA_HAS_X86_DISPATCH
	static const bool supported = []() -> bool {
		__builtin_cpu_init();
		return (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("fma") != 0);
	}();
	return supported;
#else
	return false;
#endif
}

inline bool cpuSupportsAvx512()
{
#if RELION_CPU_SA_HAS_X86_DISPATCH
	static const bool supported = []() -> bool {
		__builtin_cpu_init();
		return (__builtin_cpu_supports("avx512f") != 0) &&
		       (__builtin_cpu_supports("avx512dq") != 0) &&
		       (__builtin_cpu_supports("avx512vl") != 0) &&
		       (__builtin_cpu_supports("fma") != 0);
	}();
	return supported;
#else
	return false;
#endif
}

inline SimdTier selectSimdTier()
{
	const bool has512 = cpuSupportsAvx512();
	const bool has2   = cpuSupportsAvx2Fma();
	const char *env = std::getenv("RELION_CPU_SIMD");
	if (env != nullptr && env[0] != '\0')
	{
		if (std::strcmp(env, "scalar") == 0)
			return SIMD_SCALAR;
		if (std::strcmp(env, "avx2") == 0)
			return has2 ? SIMD_AVX2 : SIMD_SCALAR;
		if (std::strcmp(env, "avx512") == 0)
			return has512 ? SIMD_AVX512 : (has2 ? SIMD_AVX2 : SIMD_SCALAR);
	}
	if (has512)
		return SIMD_AVX512;
	if (has2)
		return SIMD_AVX2;
	return SIMD_SCALAR;
}

// Exact analytic 3x3 cofactor/determinant inverse scaled by `scale` (zero heap allocation).
inline void computeScaledAinv3x3(const Matrix2D<RFLOAT> &A, RFLOAT scale, RFLOAT a[9])
{
	if (MAT_XSIZE(A) == 3 && MAT_YSIZE(A) == 3)
	{
		const RFLOAT m00 = MAT_ELEM(A, 0, 0), m01 = MAT_ELEM(A, 0, 1), m02 = MAT_ELEM(A, 0, 2);
		const RFLOAT m10 = MAT_ELEM(A, 1, 0), m11 = MAT_ELEM(A, 1, 1), m12 = MAT_ELEM(A, 1, 2);
		const RFLOAT m20 = MAT_ELEM(A, 2, 0), m21 = MAT_ELEM(A, 2, 1), m22 = MAT_ELEM(A, 2, 2);

		const RFLOAT c00 =   m22 * m11 - m21 * m12;
		const RFLOAT c01 = -(m22 * m01 - m21 * m02);
		const RFLOAT c02 =   m12 * m01 - m11 * m02;

		const RFLOAT c10 = -(m22 * m10 - m20 * m12);
		const RFLOAT c11 =   m22 * m00 - m20 * m02;
		const RFLOAT c12 = -(m12 * m00 - m10 * m02);

		const RFLOAT c20 =   m21 * m10 - m20 * m11;
		const RFLOAT c21 = -(m21 * m00 - m20 * m01);
		const RFLOAT c22 =   m11 * m00 - m10 * m01;

		const RFLOAT det = m00 * c00 + m10 * c01 + m20 * c02;
		if (std::fabs((double)det) > 1e-30)
		{
			a[0] = (c00 / det) * scale; a[1] = (c01 / det) * scale; a[2] = (c02 / det) * scale;
			a[3] = (c10 / det) * scale; a[4] = (c11 / det) * scale; a[5] = (c12 / det) * scale;
			a[6] = (c20 / det) * scale; a[7] = (c21 / det) * scale; a[8] = (c22 / det) * scale;
			return;
		}
	}
	Matrix2D<RFLOAT> Ainv = A.inv();
	Ainv *= scale;
	for (int r = 0; r < 3; r++)
		for (int c = 0; c < 3; c++)
			a[r * 3 + c] = Ainv(r, c);
}

// ============================================================================
// CPU-SA1: 3-tier SIMD tiled trilinear interpolation + diff2 kernels
// ============================================================================

struct alignas(64) Diff2Tile
{
	alignas(64) int64_t base[TILE];
	alignas(64) RFLOAT  fx[TILE];
	alignas(64) RFLOAT  fy[TILE];
	alignas(64) RFLOAT  fz[TILE];
	alignas(64) RFLOAT  fx2[2 * TILE]; // [fx, fx]
	alignas(64) RFLOAT  cs[2 * TILE];  // [cscale, is_neg_x ? -cscale : cscale]
	alignas(64) RFLOAT  fi[2 * TILE];  // [fimg_r, fimg_i]
	alignas(64) RFLOAT  hi[2 * TILE];  // [half_inv, half_inv]
};

inline double evalTileDiff2Scalar(
		const Diff2Tile &tile,
		int cnt,
		const Complex * __restrict__ data_p,
		int64_t xdim,
		int64_t yxdim)
{
	double acc = 0.0;
#if defined(_OPENMP) && !defined(__CUDACC__)
	#pragma omp simd reduction(+:acc)
#endif
	for (int t = 0; t < cnt; t++)
	{
		const Complex *p00 = data_p + tile.base[t];
		const Complex *p01 = p00 + xdim;
		const Complex *p10 = p00 + yxdim;
		const Complex *p11 = p10 + xdim;

		const RFLOAT fx = tile.fx[t];
		const RFLOAT fy = tile.fy[t];
		const RFLOAT fz = tile.fz[t];

		const RFLOAT r00 = p00[0].real + (p00[1].real - p00[0].real) * fx;
		const RFLOAT i00 = p00[0].imag + (p00[1].imag - p00[0].imag) * fx;
		const RFLOAT r10 = p01[0].real + (p01[1].real - p01[0].real) * fx;
		const RFLOAT i10 = p01[0].imag + (p01[1].imag - p01[0].imag) * fx;
		const RFLOAT r01 = p10[0].real + (p10[1].real - p10[0].real) * fx;
		const RFLOAT i01 = p10[0].imag + (p10[1].imag - p10[0].imag) * fx;
		const RFLOAT r11 = p11[0].real + (p11[1].real - p11[0].real) * fx;
		const RFLOAT i11 = p11[0].imag + (p11[1].imag - p11[0].imag) * fx;

		const RFLOAT ry0 = r00 + (r10 - r00) * fy;
		const RFLOAT iy0 = i00 + (i10 - i00) * fy;
		const RFLOAT ry1 = r01 + (r11 - r01) * fy;
		const RFLOAT iy1 = i01 + (i11 - i01) * fy;

		const RFLOAT vr = ry0 + (ry1 - ry0) * fz;
		const RFLOAT vi = iy0 + (iy1 - iy0) * fz;

		const double dr = (double)vr * (double)tile.cs[2 * t]     - (double)tile.fi[2 * t];
		const double di = (double)vi * (double)tile.cs[2 * t + 1] - (double)tile.fi[2 * t + 1];
		acc += (dr * dr + di * di) * (double)tile.hi[2 * t];
	}
	return acc;
}

#if RELION_CPU_SA_HAS_X86_DISPATCH

#ifndef RELION_SINGLE_PRECISION
static __attribute__((noinline, target("avx2,fma")))
double evalTileDiff2Avx2(
		const Diff2Tile &tile,
		int cnt,
		const Complex * __restrict__ data_p,
		int64_t xdim,
		int64_t yxdim)
{
	__m256d acc0 = _mm256_setzero_pd();
	__m256d acc1 = _mm256_setzero_pd();
	int t = 0;

	for (; t + 3 < cnt; t += 4)
	{
		// Pair (t, t+1)
		const Complex *p00_a = data_p + tile.base[t];
		const __m256d a00 = _mm256_loadu_pd(&p00_a[0].real);
		const __m256d a01 = _mm256_loadu_pd(&(p00_a + xdim)[0].real);
		const __m256d a10 = _mm256_loadu_pd(&(p00_a + yxdim)[0].real);
		const __m256d a11 = _mm256_loadu_pd(&(p00_a + yxdim + xdim)[0].real);
		const __m256d afy = _mm256_set1_pd(tile.fy[t]);
		const __m256d afz = _mm256_set1_pd(tile.fz[t]);
		const __m256d ay0 = _mm256_fmadd_pd(_mm256_sub_pd(a01, a00), afy, a00);
		const __m256d ay1 = _mm256_fmadd_pd(_mm256_sub_pd(a11, a10), afy, a10);
		const __m256d ayz = _mm256_fmadd_pd(_mm256_sub_pd(ay1, ay0), afz, ay0);

		const Complex *p00_b = data_p + tile.base[t + 1];
		const __m256d b00 = _mm256_loadu_pd(&p00_b[0].real);
		const __m256d b01 = _mm256_loadu_pd(&(p00_b + xdim)[0].real);
		const __m256d b10 = _mm256_loadu_pd(&(p00_b + yxdim)[0].real);
		const __m256d b11 = _mm256_loadu_pd(&(p00_b + yxdim + xdim)[0].real);
		const __m256d bfy = _mm256_set1_pd(tile.fy[t + 1]);
		const __m256d bfz = _mm256_set1_pd(tile.fz[t + 1]);
		const __m256d by0 = _mm256_fmadd_pd(_mm256_sub_pd(b01, b00), bfy, b00);
		const __m256d by1 = _mm256_fmadd_pd(_mm256_sub_pd(b11, b10), bfy, b10);
		const __m256d byz = _mm256_fmadd_pd(_mm256_sub_pd(by1, by0), bfz, by0);

		const __m256d lo01 = _mm256_permute2f128_pd(ayz, byz, 0x20);
		const __m256d hi01 = _mm256_permute2f128_pd(ayz, byz, 0x31);
		const __m256d val01 = _mm256_fmadd_pd(_mm256_sub_pd(hi01, lo01), _mm256_load_pd(tile.fx2 + 2 * t), lo01);
		const __m256d d01 = _mm256_fmsub_pd(val01, _mm256_load_pd(tile.cs + 2 * t), _mm256_load_pd(tile.fi + 2 * t));
		acc0 = _mm256_fmadd_pd(_mm256_mul_pd(d01, d01), _mm256_load_pd(tile.hi + 2 * t), acc0);

		// Pair (t+2, t+3)
		const Complex *p00_c = data_p + tile.base[t + 2];
		const __m256d c00 = _mm256_loadu_pd(&p00_c[0].real);
		const __m256d c01 = _mm256_loadu_pd(&(p00_c + xdim)[0].real);
		const __m256d c10 = _mm256_loadu_pd(&(p00_c + yxdim)[0].real);
		const __m256d c11 = _mm256_loadu_pd(&(p00_c + yxdim + xdim)[0].real);
		const __m256d cfy = _mm256_set1_pd(tile.fy[t + 2]);
		const __m256d cfz = _mm256_set1_pd(tile.fz[t + 2]);
		const __m256d cy0 = _mm256_fmadd_pd(_mm256_sub_pd(c01, c00), cfy, c00);
		const __m256d cy1 = _mm256_fmadd_pd(_mm256_sub_pd(c11, c10), cfy, c10);
		const __m256d cyz = _mm256_fmadd_pd(_mm256_sub_pd(cy1, cy0), cfz, cy0);

		const Complex *p00_d = data_p + tile.base[t + 3];
		const __m256d d00 = _mm256_loadu_pd(&p00_d[0].real);
		const __m256d d01v = _mm256_loadu_pd(&(p00_d + xdim)[0].real);
		const __m256d d10 = _mm256_loadu_pd(&(p00_d + yxdim)[0].real);
		const __m256d d11 = _mm256_loadu_pd(&(p00_d + yxdim + xdim)[0].real);
		const __m256d dfy = _mm256_set1_pd(tile.fy[t + 3]);
		const __m256d dfz = _mm256_set1_pd(tile.fz[t + 3]);
		const __m256d dy0 = _mm256_fmadd_pd(_mm256_sub_pd(d01v, d00), dfy, d00);
		const __m256d dy1 = _mm256_fmadd_pd(_mm256_sub_pd(d11, d10), dfy, d10);
		const __m256d dyz = _mm256_fmadd_pd(_mm256_sub_pd(dy1, dy0), dfz, dy0);

		const __m256d lo23 = _mm256_permute2f128_pd(cyz, dyz, 0x20);
		const __m256d hi23 = _mm256_permute2f128_pd(cyz, dyz, 0x31);
		const __m256d val23 = _mm256_fmadd_pd(_mm256_sub_pd(hi23, lo23), _mm256_load_pd(tile.fx2 + 2 * (t + 2)), lo23);
		const __m256d d23 = _mm256_fmsub_pd(val23, _mm256_load_pd(tile.cs + 2 * (t + 2)), _mm256_load_pd(tile.fi + 2 * (t + 2)));
		acc1 = _mm256_fmadd_pd(_mm256_mul_pd(d23, d23), _mm256_load_pd(tile.hi + 2 * (t + 2)), acc1);
	}

	__m256d sum4 = _mm256_add_pd(acc0, acc1);
	__m128d lo = _mm256_castpd256_pd128(sum4);
	__m128d hi = _mm256_extractf128_pd(sum4, 1);
	__m128d sum2 = _mm_add_pd(lo, hi);
	double total = _mm_cvtsd_f64(sum2) + _mm_cvtsd_f64(_mm_unpackhi_pd(sum2, sum2));

	for (; t < cnt; t++)
	{
		const Complex *p00 = data_p + tile.base[t];
		const __m256d v00 = _mm256_loadu_pd(&p00[0].real);
		const __m256d v01 = _mm256_loadu_pd(&(p00 + xdim)[0].real);
		const __m256d v10 = _mm256_loadu_pd(&(p00 + yxdim)[0].real);
		const __m256d v11 = _mm256_loadu_pd(&(p00 + yxdim + xdim)[0].real);
		const __m256d vfy = _mm256_set1_pd(tile.fy[t]);
		const __m256d vfz = _mm256_set1_pd(tile.fz[t]);
		const __m256d vy0 = _mm256_fmadd_pd(_mm256_sub_pd(v01, v00), vfy, v00);
		const __m256d vy1 = _mm256_fmadd_pd(_mm256_sub_pd(v11, v10), vfy, v10);
		const __m256d vyz = _mm256_fmadd_pd(_mm256_sub_pd(vy1, vy0), vfz, vy0);
		const __m128d vlo = _mm256_castpd256_pd128(vyz);
		const __m128d vhi = _mm256_extractf128_pd(vyz, 1);
		const __m128d val = _mm_fmadd_pd(_mm_sub_pd(vhi, vlo), _mm_set1_pd(tile.fx[t]), vlo);
		const __m128d df  = _mm_fmsub_pd(val, _mm_load_pd(tile.cs + 2 * t), _mm_load_pd(tile.fi + 2 * t));
		const __m128d sq  = _mm_mul_pd(df, df);
		total += (_mm_cvtsd_f64(sq) + _mm_cvtsd_f64(_mm_unpackhi_pd(sq, sq))) * tile.hi[2 * t];
	}
	return total;
}

static __attribute__((noinline, target("avx512f,avx512dq,avx512vl,fma")))
double evalTileDiff2Avx512(
		const Diff2Tile &tile,
		int cnt,
		const Complex * __restrict__ data_p,
		int64_t xdim,
		int64_t yxdim)
{
	__m512d acc = _mm512_setzero_pd();
	const __m512i idx_lo = _mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13);
	const __m512i idx_hi = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
	int t = 0;

	for (; t + 3 < cnt; t += 4)
	{
		// Pair (t, t+1) packed into 512-bit register
		const Complex *pa = data_p + tile.base[t];
		const Complex *pb = data_p + tile.base[t + 1];
		const __m512d ab00 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&pa[0].real)), _mm256_loadu_pd(&pb[0].real), 1);
		const __m512d ab01 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&(pa + xdim)[0].real)), _mm256_loadu_pd(&(pb + xdim)[0].real), 1);
		const __m512d ab10 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&(pa + yxdim)[0].real)), _mm256_loadu_pd(&(pb + yxdim)[0].real), 1);
		const __m512d ab11 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&(pa + yxdim + xdim)[0].real)), _mm256_loadu_pd(&(pb + yxdim + xdim)[0].real), 1);
		const __m512d ab_fy = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(tile.fy[t])), _mm256_set1_pd(tile.fy[t + 1]), 1);
		const __m512d ab_fz = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(tile.fz[t])), _mm256_set1_pd(tile.fz[t + 1]), 1);
		const __m512d ab_y0 = _mm512_fmadd_pd(_mm512_sub_pd(ab01, ab00), ab_fy, ab00);
		const __m512d ab_y1 = _mm512_fmadd_pd(_mm512_sub_pd(ab11, ab10), ab_fy, ab10);
		const __m512d ab_yz = _mm512_fmadd_pd(_mm512_sub_pd(ab_y1, ab_y0), ab_fz, ab_y0);

		// Pair (t+2, t+3) packed into 512-bit register
		const Complex *pc = data_p + tile.base[t + 2];
		const Complex *pd = data_p + tile.base[t + 3];
		const __m512d cd00 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&pc[0].real)), _mm256_loadu_pd(&pd[0].real), 1);
		const __m512d cd01 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&(pc + xdim)[0].real)), _mm256_loadu_pd(&(pd + xdim)[0].real), 1);
		const __m512d cd10 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&(pc + yxdim)[0].real)), _mm256_loadu_pd(&(pd + yxdim)[0].real), 1);
		const __m512d cd11 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&(pc + yxdim + xdim)[0].real)), _mm256_loadu_pd(&(pd + yxdim + xdim)[0].real), 1);
		const __m512d cd_fy = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(tile.fy[t + 2])), _mm256_set1_pd(tile.fy[t + 3]), 1);
		const __m512d cd_fz = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(tile.fz[t + 2])), _mm256_set1_pd(tile.fz[t + 3]), 1);
		const __m512d cd_y0 = _mm512_fmadd_pd(_mm512_sub_pd(cd01, cd00), cd_fy, cd00);
		const __m512d cd_y1 = _mm512_fmadd_pd(_mm512_sub_pd(cd11, cd10), cd_fy, cd10);
		const __m512d cd_yz = _mm512_fmadd_pd(_mm512_sub_pd(cd_y1, cd_y0), cd_fz, cd_y0);

		const __m512d lo4 = _mm512_permutex2var_pd(ab_yz, idx_lo, cd_yz);
		const __m512d hi4 = _mm512_permutex2var_pd(ab_yz, idx_hi, cd_yz);
		const __m512d val4 = _mm512_fmadd_pd(_mm512_sub_pd(hi4, lo4), _mm512_load_pd(tile.fx2 + 2 * t), lo4);
		const __m512d d4 = _mm512_fmsub_pd(val4, _mm512_load_pd(tile.cs + 2 * t), _mm512_load_pd(tile.fi + 2 * t));
		acc = _mm512_fmadd_pd(_mm512_mul_pd(d4, d4), _mm512_load_pd(tile.hi + 2 * t), acc);
	}

	const __m256d sum4 = _mm256_add_pd(_mm512_castpd512_pd256(acc), _mm512_extractf64x4_pd(acc, 1));
	const __m128d sum2 = _mm_add_pd(_mm256_castpd256_pd128(sum4), _mm256_extractf128_pd(sum4, 1));
	double total = _mm_cvtsd_f64(sum2) + _mm_cvtsd_f64(_mm_unpackhi_pd(sum2, sum2));

	for (; t < cnt; t++)
	{
		const Complex *p00 = data_p + tile.base[t];
		const __m256d v00 = _mm256_loadu_pd(&p00[0].real);
		const __m256d v01 = _mm256_loadu_pd(&(p00 + xdim)[0].real);
		const __m256d v10 = _mm256_loadu_pd(&(p00 + yxdim)[0].real);
		const __m256d v11 = _mm256_loadu_pd(&(p00 + yxdim + xdim)[0].real);
		const __m256d vfy = _mm256_set1_pd(tile.fy[t]);
		const __m256d vfz = _mm256_set1_pd(tile.fz[t]);
		const __m256d vy0 = _mm256_fmadd_pd(_mm256_sub_pd(v01, v00), vfy, v00);
		const __m256d vy1 = _mm256_fmadd_pd(_mm256_sub_pd(v11, v10), vfy, v10);
		const __m256d vyz = _mm256_fmadd_pd(_mm256_sub_pd(vy1, vy0), vfz, vy0);
		const __m128d vlo = _mm256_castpd256_pd128(vyz);
		const __m128d vhi = _mm256_extractf128_pd(vyz, 1);
		const __m128d val = _mm_fmadd_pd(_mm_sub_pd(vhi, vlo), _mm_set1_pd(tile.fx[t]), vlo);
		const __m128d df  = _mm_fmsub_pd(val, _mm_load_pd(tile.cs + 2 * t), _mm_load_pd(tile.fi + 2 * t));
		const __m128d sq  = _mm_mul_pd(df, df);
		total += (_mm_cvtsd_f64(sq) + _mm_cvtsd_f64(_mm_unpackhi_pd(sq, sq))) * tile.hi[2 * t];
	}
	return total;
}
#else
// Single-precision (float) AVX2+FMA (8-wide __m256) and AVX-512 (16-wide __m512),
// accumulating diff2 in double precision.
static __attribute__((noinline, target("avx2,fma")))
double evalTileDiff2Avx2(
		const Diff2Tile &tile,
		int cnt,
		const Complex * __restrict__ data_p,
		int64_t xdim,
		int64_t yxdim)
{
	__m256d acc0 = _mm256_setzero_pd();
	__m256d acc1 = _mm256_setzero_pd();
	int t = 0;

	for (; t + 3 < cnt; t += 4)
	{
		const Complex *p0 = data_p + tile.base[t];
		const Complex *p1 = data_p + tile.base[t + 1];
		const __m256 a00 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&p0[0].real)), _mm_loadu_ps(&p1[0].real), 1);
		const __m256 a01 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&(p0 + xdim)[0].real)), _mm_loadu_ps(&(p1 + xdim)[0].real), 1);
		const __m256 a10 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&(p0 + yxdim)[0].real)), _mm_loadu_ps(&(p1 + yxdim)[0].real), 1);
		const __m256 a11 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&(p0 + yxdim + xdim)[0].real)), _mm_loadu_ps(&(p1 + yxdim + xdim)[0].real), 1);
		const __m256 afy = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(tile.fy[t])), _mm_set1_ps(tile.fy[t + 1]), 1);
		const __m256 afz = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(tile.fz[t])), _mm_set1_ps(tile.fz[t + 1]), 1);
		const __m256 ay0 = _mm256_fmadd_ps(_mm256_sub_ps(a01, a00), afy, a00);
		const __m256 ay1 = _mm256_fmadd_ps(_mm256_sub_ps(a11, a10), afy, a10);
		const __m256 ayz = _mm256_fmadd_ps(_mm256_sub_ps(ay1, ay0), afz, ay0);

		const Complex *p2 = data_p + tile.base[t + 2];
		const Complex *p3 = data_p + tile.base[t + 3];
		const __m256 b00 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&p2[0].real)), _mm_loadu_ps(&p3[0].real), 1);
		const __m256 b01 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&(p2 + xdim)[0].real)), _mm_loadu_ps(&(p3 + xdim)[0].real), 1);
		const __m256 b10 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&(p2 + yxdim)[0].real)), _mm_loadu_ps(&(p3 + yxdim)[0].real), 1);
		const __m256 b11 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&(p2 + yxdim + xdim)[0].real)), _mm_loadu_ps(&(p3 + yxdim + xdim)[0].real), 1);
		const __m256 bfy = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(tile.fy[t + 2])), _mm_set1_ps(tile.fy[t + 3]), 1);
		const __m256 bfz = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(tile.fz[t + 2])), _mm_set1_ps(tile.fz[t + 3]), 1);
		const __m256 by0 = _mm256_fmadd_ps(_mm256_sub_ps(b01, b00), bfy, b00);
		const __m256 by1 = _mm256_fmadd_ps(_mm256_sub_ps(b11, b10), bfy, b10);
		const __m256 byz = _mm256_fmadd_ps(_mm256_sub_ps(by1, by0), bfz, by0);

		const __m256d lo_p = _mm256_permute4x64_pd(_mm256_unpacklo_pd(_mm256_castps_pd(ayz), _mm256_castps_pd(byz)), 0xD8);
		const __m256d hi_p = _mm256_permute4x64_pd(_mm256_unpackhi_pd(_mm256_castps_pd(ayz), _mm256_castps_pd(byz)), 0xD8);
		const __m256 lo4 = _mm256_castpd_ps(lo_p);
		const __m256 hi4 = _mm256_castpd_ps(hi_p);
		const __m256 val4 = _mm256_fmadd_ps(_mm256_sub_ps(hi4, lo4), _mm256_load_ps(tile.fx2 + 2 * t), lo4);
		const __m256 d4 = _mm256_fmsub_ps(val4, _mm256_load_ps(tile.cs + 2 * t), _mm256_load_ps(tile.fi + 2 * t));

		const __m256d d_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(d4));
		const __m256d d_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(d4, 1));
		acc0 = _mm256_fmadd_pd(_mm256_mul_pd(d_lo, d_lo), _mm256_cvtps_pd(_mm_load_ps(tile.hi + 2 * t)), acc0);
		acc1 = _mm256_fmadd_pd(_mm256_mul_pd(d_hi, d_hi), _mm256_cvtps_pd(_mm_load_ps(tile.hi + 2 * t + 4)), acc1);
	}

	const __m256d sum4 = _mm256_add_pd(acc0, acc1);
	const __m128d sum2 = _mm_add_pd(_mm256_castpd256_pd128(sum4), _mm256_extractf128_pd(sum4, 1));
	double total = _mm_cvtsd_f64(sum2) + _mm_cvtsd_f64(_mm_unpackhi_pd(sum2, sum2));

	for (; t < cnt; t++)
	{
		const Complex *p00 = data_p + tile.base[t];
		const __m128 v00 = _mm_loadu_ps(&p00[0].real);
		const __m128 v01 = _mm_loadu_ps(&(p00 + xdim)[0].real);
		const __m128 v10 = _mm_loadu_ps(&(p00 + yxdim)[0].real);
		const __m128 v11 = _mm_loadu_ps(&(p00 + yxdim + xdim)[0].real);
		const __m128 vfy = _mm_set1_ps(tile.fy[t]);
		const __m128 vfz = _mm_set1_ps(tile.fz[t]);
		const __m128 vy0 = _mm_fmadd_ps(_mm_sub_ps(v01, v00), vfy, v00);
		const __m128 vy1 = _mm_fmadd_ps(_mm_sub_ps(v11, v10), vfy, v10);
		const __m128 vyz = _mm_fmadd_ps(_mm_sub_ps(vy1, vy0), vfz, vy0);
		alignas(16) float tmp[4];
		_mm_store_ps(tmp, vyz);
		const float vr = tmp[0] + (tmp[2] - tmp[0]) * tile.fx[t];
		const float vi = tmp[1] + (tmp[3] - tmp[1]) * tile.fx[t];
		const double dr = (double)vr * (double)tile.cs[2 * t]     - (double)tile.fi[2 * t];
		const double di = (double)vi * (double)tile.cs[2 * t + 1] - (double)tile.fi[2 * t + 1];
		total += (dr * dr + di * di) * (double)tile.hi[2 * t];
	}
	return total;
}

static __attribute__((noinline, target("avx512f,avx512dq,avx512vl,fma")))
double evalTileDiff2Avx512(
		const Diff2Tile &tile,
		int cnt,
		const Complex * __restrict__ data_p,
		int64_t xdim,
		int64_t yxdim)
{
	__m512d acc0 = _mm512_setzero_pd();
	__m512d acc1 = _mm512_setzero_pd();
	const __m512i idx_lo = _mm512_setr_epi32(0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29);
	const __m512i idx_hi = _mm512_setr_epi32(2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31);
	int t = 0;

	for (; t + 7 < cnt; t += 8)
	{
		// Group A: points t..t+3 (16 floats in __m512)
		const Complex *p0 = data_p + tile.base[t];
		const Complex *p1 = data_p + tile.base[t + 1];
		const Complex *p2 = data_p + tile.base[t + 2];
		const Complex *p3 = data_p + tile.base[t + 3];
		__m512 a00 = _mm512_castps128_ps512(_mm_loadu_ps(&p0[0].real));
		a00 = _mm512_insertf32x4(a00, _mm_loadu_ps(&p1[0].real), 1);
		a00 = _mm512_insertf32x4(a00, _mm_loadu_ps(&p2[0].real), 2);
		a00 = _mm512_insertf32x4(a00, _mm_loadu_ps(&p3[0].real), 3);
		__m512 a01 = _mm512_castps128_ps512(_mm_loadu_ps(&(p0 + xdim)[0].real));
		a01 = _mm512_insertf32x4(a01, _mm_loadu_ps(&(p1 + xdim)[0].real), 1);
		a01 = _mm512_insertf32x4(a01, _mm_loadu_ps(&(p2 + xdim)[0].real), 2);
		a01 = _mm512_insertf32x4(a01, _mm_loadu_ps(&(p3 + xdim)[0].real), 3);
		__m512 a10 = _mm512_castps128_ps512(_mm_loadu_ps(&(p0 + yxdim)[0].real));
		a10 = _mm512_insertf32x4(a10, _mm_loadu_ps(&(p1 + yxdim)[0].real), 1);
		a10 = _mm512_insertf32x4(a10, _mm_loadu_ps(&(p2 + yxdim)[0].real), 2);
		a10 = _mm512_insertf32x4(a10, _mm_loadu_ps(&(p3 + yxdim)[0].real), 3);
		__m512 a11 = _mm512_castps128_ps512(_mm_loadu_ps(&(p0 + yxdim + xdim)[0].real));
		a11 = _mm512_insertf32x4(a11, _mm_loadu_ps(&(p1 + yxdim + xdim)[0].real), 1);
		a11 = _mm512_insertf32x4(a11, _mm_loadu_ps(&(p2 + yxdim + xdim)[0].real), 2);
		a11 = _mm512_insertf32x4(a11, _mm_loadu_ps(&(p3 + yxdim + xdim)[0].real), 3);
		__m512 afy = _mm512_castps128_ps512(_mm_set1_ps(tile.fy[t]));
		afy = _mm512_insertf32x4(afy, _mm_set1_ps(tile.fy[t + 1]), 1);
		afy = _mm512_insertf32x4(afy, _mm_set1_ps(tile.fy[t + 2]), 2);
		afy = _mm512_insertf32x4(afy, _mm_set1_ps(tile.fy[t + 3]), 3);
		__m512 afz = _mm512_castps128_ps512(_mm_set1_ps(tile.fz[t]));
		afz = _mm512_insertf32x4(afz, _mm_set1_ps(tile.fz[t + 1]), 1);
		afz = _mm512_insertf32x4(afz, _mm_set1_ps(tile.fz[t + 2]), 2);
		afz = _mm512_insertf32x4(afz, _mm_set1_ps(tile.fz[t + 3]), 3);
		const __m512 ay0 = _mm512_fmadd_ps(_mm512_sub_ps(a01, a00), afy, a00);
		const __m512 ay1 = _mm512_fmadd_ps(_mm512_sub_ps(a11, a10), afy, a10);
		const __m512 ayz = _mm512_fmadd_ps(_mm512_sub_ps(ay1, ay0), afz, ay0);

		// Group B: points t+4..t+7 (16 floats in __m512)
		const Complex *p4 = data_p + tile.base[t + 4];
		const Complex *p5 = data_p + tile.base[t + 5];
		const Complex *p6 = data_p + tile.base[t + 6];
		const Complex *p7 = data_p + tile.base[t + 7];
		__m512 b00 = _mm512_castps128_ps512(_mm_loadu_ps(&p4[0].real));
		b00 = _mm512_insertf32x4(b00, _mm_loadu_ps(&p5[0].real), 1);
		b00 = _mm512_insertf32x4(b00, _mm_loadu_ps(&p6[0].real), 2);
		b00 = _mm512_insertf32x4(b00, _mm_loadu_ps(&p7[0].real), 3);
		__m512 b01 = _mm512_castps128_ps512(_mm_loadu_ps(&(p4 + xdim)[0].real));
		b01 = _mm512_insertf32x4(b01, _mm_loadu_ps(&(p5 + xdim)[0].real), 1);
		b01 = _mm512_insertf32x4(b01, _mm_loadu_ps(&(p6 + xdim)[0].real), 2);
		b01 = _mm512_insertf32x4(b01, _mm_loadu_ps(&(p7 + xdim)[0].real), 3);
		__m512 b10 = _mm512_castps128_ps512(_mm_loadu_ps(&(p4 + yxdim)[0].real));
		b10 = _mm512_insertf32x4(b10, _mm_loadu_ps(&(p5 + yxdim)[0].real), 1);
		b10 = _mm512_insertf32x4(b10, _mm_loadu_ps(&(p6 + yxdim)[0].real), 2);
		b10 = _mm512_insertf32x4(b10, _mm_loadu_ps(&(p7 + yxdim)[0].real), 3);
		__m512 b11 = _mm512_castps128_ps512(_mm_loadu_ps(&(p4 + yxdim + xdim)[0].real));
		b11 = _mm512_insertf32x4(b11, _mm_loadu_ps(&(p5 + yxdim + xdim)[0].real), 1);
		b11 = _mm512_insertf32x4(b11, _mm_loadu_ps(&(p6 + yxdim + xdim)[0].real), 2);
		b11 = _mm512_insertf32x4(b11, _mm_loadu_ps(&(p7 + yxdim + xdim)[0].real), 3);
		__m512 bfy = _mm512_castps128_ps512(_mm_set1_ps(tile.fy[t + 4]));
		bfy = _mm512_insertf32x4(bfy, _mm_set1_ps(tile.fy[t + 5]), 1);
		bfy = _mm512_insertf32x4(bfy, _mm_set1_ps(tile.fy[t + 6]), 2);
		bfy = _mm512_insertf32x4(bfy, _mm_set1_ps(tile.fy[t + 7]), 3);
		__m512 bfz = _mm512_castps128_ps512(_mm_set1_ps(tile.fz[t + 4]));
		bfz = _mm512_insertf32x4(bfz, _mm_set1_ps(tile.fz[t + 5]), 1);
		bfz = _mm512_insertf32x4(bfz, _mm_set1_ps(tile.fz[t + 6]), 2);
		bfz = _mm512_insertf32x4(bfz, _mm_set1_ps(tile.fz[t + 7]), 3);
		const __m512 by0 = _mm512_fmadd_ps(_mm512_sub_ps(b01, b00), bfy, b00);
		const __m512 by1 = _mm512_fmadd_ps(_mm512_sub_ps(b11, b10), bfy, b10);
		const __m512 byz = _mm512_fmadd_ps(_mm512_sub_ps(by1, by0), bfz, by0);

		const __m512 lo8 = _mm512_permutex2var_ps(ayz, idx_lo, byz);
		const __m512 hi8 = _mm512_permutex2var_ps(ayz, idx_hi, byz);
		const __m512 val8 = _mm512_fmadd_ps(_mm512_sub_ps(hi8, lo8), _mm512_load_ps(tile.fx2 + 2 * t), lo8);
		const __m512 d8 = _mm512_fmsub_ps(val8, _mm512_load_ps(tile.cs + 2 * t), _mm512_load_ps(tile.fi + 2 * t));

		const __m512d d_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(d8));
		const __m512d d_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(d8, 1));
		acc0 = _mm512_fmadd_pd(_mm512_mul_pd(d_lo, d_lo), _mm512_cvtps_pd(_mm256_load_ps(tile.hi + 2 * t)), acc0);
		acc1 = _mm512_fmadd_pd(_mm512_mul_pd(d_hi, d_hi), _mm512_cvtps_pd(_mm256_load_ps(tile.hi + 2 * t + 8)), acc1);
	}

	const __m512d acc = _mm512_add_pd(acc0, acc1);
	const __m256d sum4 = _mm256_add_pd(_mm512_castpd512_pd256(acc), _mm512_extractf64x4_pd(acc, 1));
	const __m128d sum2 = _mm_add_pd(_mm256_castpd256_pd128(sum4), _mm256_extractf128_pd(sum4, 1));
	double total = _mm_cvtsd_f64(sum2) + _mm_cvtsd_f64(_mm_unpackhi_pd(sum2, sum2));

	for (; t < cnt; t++)
	{
		const Complex *p00 = data_p + tile.base[t];
		const __m128 v00 = _mm_loadu_ps(&p00[0].real);
		const __m128 v01 = _mm_loadu_ps(&(p00 + xdim)[0].real);
		const __m128 v10 = _mm_loadu_ps(&(p00 + yxdim)[0].real);
		const __m128 v11 = _mm_loadu_ps(&(p00 + yxdim + xdim)[0].real);
		const __m128 vfy = _mm_set1_ps(tile.fy[t]);
		const __m128 vfz = _mm_set1_ps(tile.fz[t]);
		const __m128 vy0 = _mm_fmadd_ps(_mm_sub_ps(v01, v00), vfy, v00);
		const __m128 vy1 = _mm_fmadd_ps(_mm_sub_ps(v11, v10), vfy, v10);
		const __m128 vyz = _mm_fmadd_ps(_mm_sub_ps(vy1, vy0), vfz, vy0);
		alignas(16) float tmp[4];
		_mm_store_ps(tmp, vyz);
		const float vr = tmp[0] + (tmp[2] - tmp[0]) * tile.fx[t];
		const float vi = tmp[1] + (tmp[3] - tmp[1]) * tile.fx[t];
		const double dr = (double)vr * (double)tile.cs[2 * t]     - (double)tile.fi[2 * t];
		const double di = (double)vi * (double)tile.cs[2 * t + 1] - (double)tile.fi[2 * t + 1];
		total += (dr * dr + di * di) * (double)tile.hi[2 * t];
	}
	return total;
}
#endif // RELION_SINGLE_PRECISION

#endif // RELION_CPU_SA_HAS_X86_DISPATCH

inline double evalTileDiff2(
		SimdTier tier,
		const Diff2Tile &tile,
		int cnt,
		const Complex * __restrict__ data_p,
		int64_t xdim,
		int64_t yxdim)
{
#if RELION_CPU_SA_HAS_X86_DISPATCH
	if (tier == SIMD_AVX512)
		return evalTileDiff2Avx512(tile, cnt, data_p, xdim, yxdim);
	if (tier == SIMD_AVX2)
		return evalTileDiff2Avx2(tile, cnt, data_p, xdim, yxdim);
#else
	(void)tier;
#endif
	return evalTileDiff2Scalar(tile, cnt, data_p, xdim, yxdim);
}

// 3-tier SIMD tiled trilinear interpolation producing scaled+conjugated Frefctf in L1
struct alignas(64) InterpTile
{
	alignas(64) int64_t base[TILE];
	alignas(64) int32_t ires[TILE];
	alignas(64) RFLOAT  fx[TILE];
	alignas(64) RFLOAT  fy[TILE];
	alignas(64) RFLOAT  fz[TILE];
	alignas(64) RFLOAT  fx2[2 * TILE];
	alignas(64) RFLOAT  cs[2 * TILE]; // [cscale, is_neg_x ? -cscale : cscale]
	alignas(64) RFLOAT  fi[2 * TILE]; // [fimg_r, fimg_i]
	alignas(64) RFLOAT  invs2[TILE];  // Minvsigma2 for do_pps
};

inline void evalTileInterpScaledScalar(
		const InterpTile &tile,
		int cnt,
		const Complex * __restrict__ data_p,
		int64_t xdim,
		int64_t yxdim,
		RFLOAT * __restrict__ out_frefctf)
{
#if defined(_OPENMP) && !defined(__CUDACC__)
	#pragma omp simd
#endif
	for (int t = 0; t < cnt; t++)
	{
		const Complex *p00 = data_p + tile.base[t];
		const Complex *p01 = p00 + xdim;
		const Complex *p10 = p00 + yxdim;
		const Complex *p11 = p10 + xdim;
		const RFLOAT fx = tile.fx[t], fy = tile.fy[t], fz = tile.fz[t];

		const RFLOAT r00 = p00[0].real + (p00[1].real - p00[0].real) * fx;
		const RFLOAT i00 = p00[0].imag + (p00[1].imag - p00[0].imag) * fx;
		const RFLOAT r10 = p01[0].real + (p01[1].real - p01[0].real) * fx;
		const RFLOAT i10 = p01[0].imag + (p01[1].imag - p01[0].imag) * fx;
		const RFLOAT r01 = p10[0].real + (p10[1].real - p10[0].real) * fx;
		const RFLOAT i01 = p10[0].imag + (p10[1].imag - p10[0].imag) * fx;
		const RFLOAT r11 = p11[0].real + (p11[1].real - p11[0].real) * fx;
		const RFLOAT i11 = p11[0].imag + (p11[1].imag - p11[0].imag) * fx;

		const RFLOAT ry0 = r00 + (r10 - r00) * fy;
		const RFLOAT iy0 = i00 + (i10 - i00) * fy;
		const RFLOAT ry1 = r01 + (r11 - r01) * fy;
		const RFLOAT iy1 = i01 + (i11 - i01) * fy;

		const RFLOAT vr = ry0 + (ry1 - ry0) * fz;
		const RFLOAT vi = iy0 + (iy1 - iy0) * fz;

		out_frefctf[2 * t]     = vr * tile.cs[2 * t];
		out_frefctf[2 * t + 1] = vi * tile.cs[2 * t + 1];
	}
}

#if RELION_CPU_SA_HAS_X86_DISPATCH

#ifndef RELION_SINGLE_PRECISION
static __attribute__((noinline, target("avx2,fma")))
void evalTileInterpScaledAvx2(
		const InterpTile &tile,
		int cnt,
		const Complex * __restrict__ data_p,
		int64_t xdim,
		int64_t yxdim,
		RFLOAT * __restrict__ out_frefctf)
{
	int t = 0;
	for (; t + 1 < cnt; t += 2)
	{
		const Complex *pa = data_p + tile.base[t];
		const __m256d a00 = _mm256_loadu_pd(&pa[0].real);
		const __m256d a01 = _mm256_loadu_pd(&(pa + xdim)[0].real);
		const __m256d a10 = _mm256_loadu_pd(&(pa + yxdim)[0].real);
		const __m256d a11 = _mm256_loadu_pd(&(pa + yxdim + xdim)[0].real);
		const __m256d afy = _mm256_set1_pd(tile.fy[t]);
		const __m256d afz = _mm256_set1_pd(tile.fz[t]);
		const __m256d ay0 = _mm256_fmadd_pd(_mm256_sub_pd(a01, a00), afy, a00);
		const __m256d ay1 = _mm256_fmadd_pd(_mm256_sub_pd(a11, a10), afy, a10);
		const __m256d ayz = _mm256_fmadd_pd(_mm256_sub_pd(ay1, ay0), afz, ay0);

		const Complex *pb = data_p + tile.base[t + 1];
		const __m256d b00 = _mm256_loadu_pd(&pb[0].real);
		const __m256d b01 = _mm256_loadu_pd(&(pb + xdim)[0].real);
		const __m256d b10 = _mm256_loadu_pd(&(pb + yxdim)[0].real);
		const __m256d b11 = _mm256_loadu_pd(&(pb + yxdim + xdim)[0].real);
		const __m256d bfy = _mm256_set1_pd(tile.fy[t + 1]);
		const __m256d bfz = _mm256_set1_pd(tile.fz[t + 1]);
		const __m256d by0 = _mm256_fmadd_pd(_mm256_sub_pd(b01, b00), bfy, b00);
		const __m256d by1 = _mm256_fmadd_pd(_mm256_sub_pd(b11, b10), bfy, b10);
		const __m256d byz = _mm256_fmadd_pd(_mm256_sub_pd(by1, by0), bfz, by0);

		const __m256d lo = _mm256_permute2f128_pd(ayz, byz, 0x20);
		const __m256d hi = _mm256_permute2f128_pd(ayz, byz, 0x31);
		const __m256d val = _mm256_fmadd_pd(_mm256_sub_pd(hi, lo), _mm256_load_pd(tile.fx2 + 2 * t), lo);
		_mm256_storeu_pd(out_frefctf + 2 * t, _mm256_mul_pd(val, _mm256_load_pd(tile.cs + 2 * t)));
	}
	for (; t < cnt; t++)
	{
		const Complex *pa = data_p + tile.base[t];
		const __m256d a00 = _mm256_loadu_pd(&pa[0].real);
		const __m256d a01 = _mm256_loadu_pd(&(pa + xdim)[0].real);
		const __m256d a10 = _mm256_loadu_pd(&(pa + yxdim)[0].real);
		const __m256d a11 = _mm256_loadu_pd(&(pa + yxdim + xdim)[0].real);
		const __m256d afy = _mm256_set1_pd(tile.fy[t]);
		const __m256d afz = _mm256_set1_pd(tile.fz[t]);
		const __m256d ay0 = _mm256_fmadd_pd(_mm256_sub_pd(a01, a00), afy, a00);
		const __m256d ay1 = _mm256_fmadd_pd(_mm256_sub_pd(a11, a10), afy, a10);
		const __m256d ayz = _mm256_fmadd_pd(_mm256_sub_pd(ay1, ay0), afz, ay0);
		const __m128d lo = _mm256_castpd256_pd128(ayz);
		const __m128d hi = _mm256_extractf128_pd(ayz, 1);
		const __m128d val = _mm_fmadd_pd(_mm_sub_pd(hi, lo), _mm_set1_pd(tile.fx[t]), lo);
		_mm_storeu_pd(out_frefctf + 2 * t, _mm_mul_pd(val, _mm_load_pd(tile.cs + 2 * t)));
	}
}

static __attribute__((noinline, target("avx512f,avx512dq,avx512vl,fma")))
void evalTileInterpScaledAvx512(
		const InterpTile &tile,
		int cnt,
		const Complex * __restrict__ data_p,
		int64_t xdim,
		int64_t yxdim,
		RFLOAT * __restrict__ out_frefctf)
{
	const __m512i idx_lo = _mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13);
	const __m512i idx_hi = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
	int t = 0;
	for (; t + 3 < cnt; t += 4)
	{
		const Complex *pa = data_p + tile.base[t];
		const Complex *pb = data_p + tile.base[t + 1];
		const __m512d ab00 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&pa[0].real)), _mm256_loadu_pd(&pb[0].real), 1);
		const __m512d ab01 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&(pa + xdim)[0].real)), _mm256_loadu_pd(&(pb + xdim)[0].real), 1);
		const __m512d ab10 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&(pa + yxdim)[0].real)), _mm256_loadu_pd(&(pb + yxdim)[0].real), 1);
		const __m512d ab11 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&(pa + yxdim + xdim)[0].real)), _mm256_loadu_pd(&(pb + yxdim + xdim)[0].real), 1);
		const __m512d ab_fy = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(tile.fy[t])), _mm256_set1_pd(tile.fy[t + 1]), 1);
		const __m512d ab_fz = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(tile.fz[t])), _mm256_set1_pd(tile.fz[t + 1]), 1);
		const __m512d ab_y0 = _mm512_fmadd_pd(_mm512_sub_pd(ab01, ab00), ab_fy, ab00);
		const __m512d ab_y1 = _mm512_fmadd_pd(_mm512_sub_pd(ab11, ab10), ab_fy, ab10);
		const __m512d ab_yz = _mm512_fmadd_pd(_mm512_sub_pd(ab_y1, ab_y0), ab_fz, ab_y0);

		const Complex *pc = data_p + tile.base[t + 2];
		const Complex *pd = data_p + tile.base[t + 3];
		const __m512d cd00 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&pc[0].real)), _mm256_loadu_pd(&pd[0].real), 1);
		const __m512d cd01 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&(pc + xdim)[0].real)), _mm256_loadu_pd(&(pd + xdim)[0].real), 1);
		const __m512d cd10 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&(pc + yxdim)[0].real)), _mm256_loadu_pd(&(pd + yxdim)[0].real), 1);
		const __m512d cd11 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&(pc + yxdim + xdim)[0].real)), _mm256_loadu_pd(&(pd + yxdim + xdim)[0].real), 1);
		const __m512d cd_fy = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(tile.fy[t + 2])), _mm256_set1_pd(tile.fy[t + 3]), 1);
		const __m512d cd_fz = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(tile.fz[t + 2])), _mm256_set1_pd(tile.fz[t + 3]), 1);
		const __m512d cd_y0 = _mm512_fmadd_pd(_mm512_sub_pd(cd01, cd00), cd_fy, cd00);
		const __m512d cd_y1 = _mm512_fmadd_pd(_mm512_sub_pd(cd11, cd10), cd_fy, cd10);
		const __m512d cd_yz = _mm512_fmadd_pd(_mm512_sub_pd(cd_y1, cd_y0), cd_fz, cd_y0);

		const __m512d lo4 = _mm512_permutex2var_pd(ab_yz, idx_lo, cd_yz);
		const __m512d hi4 = _mm512_permutex2var_pd(ab_yz, idx_hi, cd_yz);
		const __m512d val4 = _mm512_fmadd_pd(_mm512_sub_pd(hi4, lo4), _mm512_load_pd(tile.fx2 + 2 * t), lo4);
		_mm512_storeu_pd(out_frefctf + 2 * t, _mm512_mul_pd(val4, _mm512_load_pd(tile.cs + 2 * t)));
	}
	for (; t < cnt; t++)
	{
		const Complex *pa = data_p + tile.base[t];
		const __m256d a00 = _mm256_loadu_pd(&pa[0].real);
		const __m256d a01 = _mm256_loadu_pd(&(pa + xdim)[0].real);
		const __m256d a10 = _mm256_loadu_pd(&(pa + yxdim)[0].real);
		const __m256d a11 = _mm256_loadu_pd(&(pa + yxdim + xdim)[0].real);
		const __m256d afy = _mm256_set1_pd(tile.fy[t]);
		const __m256d afz = _mm256_set1_pd(tile.fz[t]);
		const __m256d ay0 = _mm256_fmadd_pd(_mm256_sub_pd(a01, a00), afy, a00);
		const __m256d ay1 = _mm256_fmadd_pd(_mm256_sub_pd(a11, a10), afy, a10);
		const __m256d ayz = _mm256_fmadd_pd(_mm256_sub_pd(ay1, ay0), afz, ay0);
		const __m128d lo = _mm256_castpd256_pd128(ayz);
		const __m128d hi = _mm256_extractf128_pd(ayz, 1);
		const __m128d val = _mm_fmadd_pd(_mm_sub_pd(hi, lo), _mm_set1_pd(tile.fx[t]), lo);
		_mm_storeu_pd(out_frefctf + 2 * t, _mm_mul_pd(val, _mm_load_pd(tile.cs + 2 * t)));
	}
}
#else
static __attribute__((noinline, target("avx2,fma")))
void evalTileInterpScaledAvx2(
		const InterpTile &tile,
		int cnt,
		const Complex * __restrict__ data_p,
		int64_t xdim,
		int64_t yxdim,
		RFLOAT * __restrict__ out_frefctf)
{
	int t = 0;
	for (; t + 3 < cnt; t += 4)
	{
		const Complex *p0 = data_p + tile.base[t];
		const Complex *p1 = data_p + tile.base[t + 1];
		const __m256 a00 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&p0[0].real)), _mm_loadu_ps(&p1[0].real), 1);
		const __m256 a01 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&(p0 + xdim)[0].real)), _mm_loadu_ps(&(p1 + xdim)[0].real), 1);
		const __m256 a10 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&(p0 + yxdim)[0].real)), _mm_loadu_ps(&(p1 + yxdim)[0].real), 1);
		const __m256 a11 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&(p0 + yxdim + xdim)[0].real)), _mm_loadu_ps(&(p1 + yxdim + xdim)[0].real), 1);
		const __m256 afy = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(tile.fy[t])), _mm_set1_ps(tile.fy[t + 1]), 1);
		const __m256 afz = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(tile.fz[t])), _mm_set1_ps(tile.fz[t + 1]), 1);
		const __m256 ay0 = _mm256_fmadd_ps(_mm256_sub_ps(a01, a00), afy, a00);
		const __m256 ay1 = _mm256_fmadd_ps(_mm256_sub_ps(a11, a10), afy, a10);
		const __m256 ayz = _mm256_fmadd_ps(_mm256_sub_ps(ay1, ay0), afz, ay0);

		const Complex *p2 = data_p + tile.base[t + 2];
		const Complex *p3 = data_p + tile.base[t + 3];
		const __m256 b00 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&p2[0].real)), _mm_loadu_ps(&p3[0].real), 1);
		const __m256 b01 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&(p2 + xdim)[0].real)), _mm_loadu_ps(&(p3 + xdim)[0].real), 1);
		const __m256 b10 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&(p2 + yxdim)[0].real)), _mm_loadu_ps(&(p3 + yxdim)[0].real), 1);
		const __m256 b11 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&(p2 + yxdim + xdim)[0].real)), _mm_loadu_ps(&(p3 + yxdim + xdim)[0].real), 1);
		const __m256 bfy = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(tile.fy[t + 2])), _mm_set1_ps(tile.fy[t + 3]), 1);
		const __m256 bfz = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(tile.fz[t + 2])), _mm_set1_ps(tile.fz[t + 3]), 1);
		const __m256 by0 = _mm256_fmadd_ps(_mm256_sub_ps(b01, b00), bfy, b00);
		const __m256 by1 = _mm256_fmadd_ps(_mm256_sub_ps(b11, b10), bfy, b10);
		const __m256 byz = _mm256_fmadd_ps(_mm256_sub_ps(by1, by0), bfz, by0);

		const __m256 lo4 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_unpacklo_pd(_mm256_castps_pd(ayz), _mm256_castps_pd(byz)), 0xD8));
		const __m256 hi4 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_unpackhi_pd(_mm256_castps_pd(ayz), _mm256_castps_pd(byz)), 0xD8));
		const __m256 val4 = _mm256_fmadd_ps(_mm256_sub_ps(hi4, lo4), _mm256_load_ps(tile.fx2 + 2 * t), lo4);
		_mm256_storeu_ps(out_frefctf + 2 * t, _mm256_mul_ps(val4, _mm256_load_ps(tile.cs + 2 * t)));
	}
	for (; t < cnt; t++)
	{
		const Complex *p00 = data_p + tile.base[t];
		const __m128 v00 = _mm_loadu_ps(&p00[0].real);
		const __m128 v01 = _mm_loadu_ps(&(p00 + xdim)[0].real);
		const __m128 v10 = _mm_loadu_ps(&(p00 + yxdim)[0].real);
		const __m128 v11 = _mm_loadu_ps(&(p00 + yxdim + xdim)[0].real);
		const __m128 vfy = _mm_set1_ps(tile.fy[t]);
		const __m128 vfz = _mm_set1_ps(tile.fz[t]);
		const __m128 vy0 = _mm_fmadd_ps(_mm_sub_ps(v01, v00), vfy, v00);
		const __m128 vy1 = _mm_fmadd_ps(_mm_sub_ps(v11, v10), vfy, v10);
		const __m128 vyz = _mm_fmadd_ps(_mm_sub_ps(vy1, vy0), vfz, vy0);
		alignas(16) float tmp[4];
		_mm_store_ps(tmp, vyz);
		out_frefctf[2 * t]     = (tmp[0] + (tmp[2] - tmp[0]) * tile.fx[t]) * tile.cs[2 * t];
		out_frefctf[2 * t + 1] = (tmp[1] + (tmp[3] - tmp[1]) * tile.fx[t]) * tile.cs[2 * t + 1];
	}
}

static __attribute__((noinline, target("avx512f,avx512dq,avx512vl,fma")))
void evalTileInterpScaledAvx512(
		const InterpTile &tile,
		int cnt,
		const Complex * __restrict__ data_p,
		int64_t xdim,
		int64_t yxdim,
		RFLOAT * __restrict__ out_frefctf)
{
	const __m512i idx_lo = _mm512_setr_epi32(0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29);
	const __m512i idx_hi = _mm512_setr_epi32(2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31);
	int t = 0;
	for (; t + 7 < cnt; t += 8)
	{
		const Complex *p0 = data_p + tile.base[t];
		const Complex *p1 = data_p + tile.base[t + 1];
		const Complex *p2 = data_p + tile.base[t + 2];
		const Complex *p3 = data_p + tile.base[t + 3];
		__m512 a00 = _mm512_castps128_ps512(_mm_loadu_ps(&p0[0].real));
		a00 = _mm512_insertf32x4(a00, _mm_loadu_ps(&p1[0].real), 1);
		a00 = _mm512_insertf32x4(a00, _mm_loadu_ps(&p2[0].real), 2);
		a00 = _mm512_insertf32x4(a00, _mm_loadu_ps(&p3[0].real), 3);
		__m512 a01 = _mm512_castps128_ps512(_mm_loadu_ps(&(p0 + xdim)[0].real));
		a01 = _mm512_insertf32x4(a01, _mm_loadu_ps(&(p1 + xdim)[0].real), 1);
		a01 = _mm512_insertf32x4(a01, _mm_loadu_ps(&(p2 + xdim)[0].real), 2);
		a01 = _mm512_insertf32x4(a01, _mm_loadu_ps(&(p3 + xdim)[0].real), 3);
		__m512 a10 = _mm512_castps128_ps512(_mm_loadu_ps(&(p0 + yxdim)[0].real));
		a10 = _mm512_insertf32x4(a10, _mm_loadu_ps(&(p1 + yxdim)[0].real), 1);
		a10 = _mm512_insertf32x4(a10, _mm_loadu_ps(&(p2 + yxdim)[0].real), 2);
		a10 = _mm512_insertf32x4(a10, _mm_loadu_ps(&(p3 + yxdim)[0].real), 3);
		__m512 a11 = _mm512_castps128_ps512(_mm_loadu_ps(&(p0 + yxdim + xdim)[0].real));
		a11 = _mm512_insertf32x4(a11, _mm_loadu_ps(&(p1 + yxdim + xdim)[0].real), 1);
		a11 = _mm512_insertf32x4(a11, _mm_loadu_ps(&(p2 + yxdim + xdim)[0].real), 2);
		a11 = _mm512_insertf32x4(a11, _mm_loadu_ps(&(p3 + yxdim + xdim)[0].real), 3);
		__m512 afy = _mm512_castps128_ps512(_mm_set1_ps(tile.fy[t]));
		afy = _mm512_insertf32x4(afy, _mm_set1_ps(tile.fy[t + 1]), 1);
		afy = _mm512_insertf32x4(afy, _mm_set1_ps(tile.fy[t + 2]), 2);
		afy = _mm512_insertf32x4(afy, _mm_set1_ps(tile.fy[t + 3]), 3);
		__m512 afz = _mm512_castps128_ps512(_mm_set1_ps(tile.fz[t]));
		afz = _mm512_insertf32x4(afz, _mm_set1_ps(tile.fz[t + 1]), 1);
		afz = _mm512_insertf32x4(afz, _mm_set1_ps(tile.fz[t + 2]), 2);
		afz = _mm512_insertf32x4(afz, _mm_set1_ps(tile.fz[t + 3]), 3);
		const __m512 ay0 = _mm512_fmadd_ps(_mm512_sub_ps(a01, a00), afy, a00);
		const __m512 ay1 = _mm512_fmadd_ps(_mm512_sub_ps(a11, a10), afy, a10);
		const __m512 ayz = _mm512_fmadd_ps(_mm512_sub_ps(ay1, ay0), afz, ay0);

		const Complex *p4 = data_p + tile.base[t + 4];
		const Complex *p5 = data_p + tile.base[t + 5];
		const Complex *p6 = data_p + tile.base[t + 6];
		const Complex *p7 = data_p + tile.base[t + 7];
		__m512 b00 = _mm512_castps128_ps512(_mm_loadu_ps(&p4[0].real));
		b00 = _mm512_insertf32x4(b00, _mm_loadu_ps(&p5[0].real), 1);
		b00 = _mm512_insertf32x4(b00, _mm_loadu_ps(&p6[0].real), 2);
		b00 = _mm512_insertf32x4(b00, _mm_loadu_ps(&p7[0].real), 3);
		__m512 b01 = _mm512_castps128_ps512(_mm_loadu_ps(&(p4 + xdim)[0].real));
		b01 = _mm512_insertf32x4(b01, _mm_loadu_ps(&(p5 + xdim)[0].real), 1);
		b01 = _mm512_insertf32x4(b01, _mm_loadu_ps(&(p6 + xdim)[0].real), 2);
		b01 = _mm512_insertf32x4(b01, _mm_loadu_ps(&(p7 + xdim)[0].real), 3);
		__m512 b10 = _mm512_castps128_ps512(_mm_loadu_ps(&(p4 + yxdim)[0].real));
		b10 = _mm512_insertf32x4(b10, _mm_loadu_ps(&(p5 + yxdim)[0].real), 1);
		b10 = _mm512_insertf32x4(b10, _mm_loadu_ps(&(p6 + yxdim)[0].real), 2);
		b10 = _mm512_insertf32x4(b10, _mm_loadu_ps(&(p7 + yxdim)[0].real), 3);
		__m512 b11 = _mm512_castps128_ps512(_mm_loadu_ps(&(p4 + yxdim + xdim)[0].real));
		b11 = _mm512_insertf32x4(b11, _mm_loadu_ps(&(p5 + yxdim + xdim)[0].real), 1);
		b11 = _mm512_insertf32x4(b11, _mm_loadu_ps(&(p6 + yxdim + xdim)[0].real), 2);
		b11 = _mm512_insertf32x4(b11, _mm_loadu_ps(&(p7 + yxdim + xdim)[0].real), 3);
		__m512 bfy = _mm512_castps128_ps512(_mm_set1_ps(tile.fy[t + 4]));
		bfy = _mm512_insertf32x4(bfy, _mm_set1_ps(tile.fy[t + 5]), 1);
		bfy = _mm512_insertf32x4(bfy, _mm_set1_ps(tile.fy[t + 6]), 2);
		bfy = _mm512_insertf32x4(bfy, _mm_set1_ps(tile.fy[t + 7]), 3);
		__m512 bfz = _mm512_castps128_ps512(_mm_set1_ps(tile.fz[t + 4]));
		bfz = _mm512_insertf32x4(bfz, _mm_set1_ps(tile.fz[t + 5]), 1);
		bfz = _mm512_insertf32x4(bfz, _mm_set1_ps(tile.fz[t + 6]), 2);
		bfz = _mm512_insertf32x4(bfz, _mm_set1_ps(tile.fz[t + 7]), 3);
		const __m512 by0 = _mm512_fmadd_ps(_mm512_sub_ps(b01, b00), bfy, b00);
		const __m512 by1 = _mm512_fmadd_ps(_mm512_sub_ps(b11, b10), bfy, b10);
		const __m512 byz = _mm512_fmadd_ps(_mm512_sub_ps(by1, by0), bfz, by0);

		const __m512 lo8 = _mm512_permutex2var_ps(ayz, idx_lo, byz);
		const __m512 hi8 = _mm512_permutex2var_ps(ayz, idx_hi, byz);
		const __m512 val8 = _mm512_fmadd_ps(_mm512_sub_ps(hi8, lo8), _mm512_load_ps(tile.fx2 + 2 * t), lo8);
		_mm512_storeu_ps(out_frefctf + 2 * t, _mm512_mul_ps(val8, _mm512_load_ps(tile.cs + 2 * t)));
	}
	for (; t < cnt; t++)
	{
		const Complex *p00 = data_p + tile.base[t];
		const __m128 v00 = _mm_loadu_ps(&p00[0].real);
		const __m128 v01 = _mm_loadu_ps(&(p00 + xdim)[0].real);
		const __m128 v10 = _mm_loadu_ps(&(p00 + yxdim)[0].real);
		const __m128 v11 = _mm_loadu_ps(&(p00 + yxdim + xdim)[0].real);
		const __m128 vfy = _mm_set1_ps(tile.fy[t]);
		const __m128 vfz = _mm_set1_ps(tile.fz[t]);
		const __m128 vy0 = _mm_fmadd_ps(_mm_sub_ps(v01, v00), vfy, v00);
		const __m128 vy1 = _mm_fmadd_ps(_mm_sub_ps(v11, v10), vfy, v10);
		const __m128 vyz = _mm_fmadd_ps(_mm_sub_ps(vy1, vy0), vfz, vy0);
		alignas(16) float tmp[4];
		_mm_store_ps(tmp, vyz);
		out_frefctf[2 * t]     = (tmp[0] + (tmp[2] - tmp[0]) * tile.fx[t]) * tile.cs[2 * t];
		out_frefctf[2 * t + 1] = (tmp[1] + (tmp[3] - tmp[1]) * tile.fx[t]) * tile.cs[2 * t + 1];
	}
}
#endif // RELION_SINGLE_PRECISION

#endif // RELION_CPU_SA_HAS_X86_DISPATCH

inline void evalTileInterpScaled(
		SimdTier tier,
		const InterpTile &tile,
		int cnt,
		const Complex * __restrict__ data_p,
		int64_t xdim,
		int64_t yxdim,
		RFLOAT * __restrict__ out_frefctf)
{
#if RELION_CPU_SA_HAS_X86_DISPATCH
	if (tier == SIMD_AVX512)
	{
		evalTileInterpScaledAvx512(tile, cnt, data_p, xdim, yxdim, out_frefctf);
		return;
	}
	if (tier == SIMD_AVX2)
	{
		evalTileInterpScaledAvx2(tile, cnt, data_p, xdim, yxdim, out_frefctf);
		return;
	}
#else
	(void)tier;
#endif
	evalTileInterpScaledScalar(tile, cnt, data_p, xdim, yxdim, out_frefctf);
}

// Verify all active Projector objects share identical 3D geometry and TRILINEAR interpolation
inline bool projectorsShareGeometry3D(
		const std::vector<Projector> &PPrefs,
		const std::vector<int> &active_classes)
{
	if (active_classes.empty())
		return false;
	const Projector &p0 = PPrefs[active_classes[0]];
	if (p0.ref_dim != 3 || p0.interpolator != TRILINEAR || p0.data.data == nullptr)
		return false;
	for (size_t i = 1; i < active_classes.size(); i++)
	{
		const Projector &pi = PPrefs[active_classes[i]];
		if (pi.ref_dim != 3 || pi.interpolator != TRILINEAR || pi.data.data == nullptr)
			return false;
		if (pi.r_max != p0.r_max || pi.padding_factor != p0.padding_factor ||
		    STARTINGX(pi.data) != STARTINGX(p0.data) ||
		    STARTINGY(pi.data) != STARTINGY(p0.data) ||
		    STARTINGZ(pi.data) != STARTINGZ(p0.data) ||
		    pi.data.xdim != p0.data.xdim || pi.data.ydim != p0.data.ydim || pi.data.zdim != p0.data.zdim)
			return false;
	}
	return true;
}

// Fused multi-class 2D->3D project + diff2 (SPA 3D & STA Mode A)
// Adds each class's diff2 (for one img_id, excluding highres_Xi2) into out_diff2[0..K_act-1].
inline void fusedProjectDiff2MultiClass(
		const std::vector<Projector> &PPrefs,
		const std::vector<int> &active_classes,
		const Matrix2D<RFLOAT> &A,
		int ydim,
		int xdim,
		const Complex * __restrict__ fimg_p,
		const RFLOAT * __restrict__ fctf_p, // nullptr if !apply_ctf
		RFLOAT myscale,
		const RFLOAT * __restrict__ invsig_p,
		double * __restrict__ out_diff2,
		SimdTier tier)
{
	const size_t n_act = active_classes.size();
	if (n_act == 0)
		return;

	const Projector &p0 = PPrefs[active_classes[0]];
	RFLOAT a[9];
	computeScaledAinv3x3(A, (RFLOAT)p0.padding_factor, a);
	const RFLOAT a00 = a[0], a01 = a[1];
	const RFLOAT a10 = a[3], a11 = a[4];
	const RFLOAT a20 = a[6], a21 = a[7];

	const int r_max_out = xdim - 1;
	const int r_max_out_2 = r_max_out * r_max_out;
	const int r_max_ref = (int)(p0.r_max * p0.padding_factor);
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	const int start_y = STARTINGY(p0.data);
	const int start_z = STARTINGZ(p0.data);
	const int dx_lim = (int)p0.data.xdim - 1;
	const int dy_lim = (int)p0.data.ydim - 1;
	const int dz_lim = (int)p0.data.zdim - 1;
	const int64_t data_xdim = (int64_t)p0.data.xdim;
	const int64_t data_yxdim = (int64_t)p0.data.yxdim;

	std::vector<const Complex *> class_ptrs(n_act);
	for (size_t ic = 0; ic < n_act; ic++)
		class_ptrs[ic] = MULTIDIM_ARRAY(PPrefs[active_classes[ic]].data);

	Diff2Tile tile;
	double out_of_sphere_diff2 = 0.0;

	for (int i = 0; i < ydim; i++)
	{
		const int y = (i <= r_max_out) ? i : (i - ydim);
		const int y2 = y * y;
		const int64_t row_off = (int64_t)i * (int64_t)xdim;

		if (y2 > r_max_out_2)
		{
			for (int x = 0; x < xdim; x++)
			{
				const int64_t idx = row_off + x;
				const double hinv = 0.5 * (double)invsig_p[idx];
				if (hinv != 0.0)
				{
					const double fr = (double)fimg_p[idx].real;
					const double fi = (double)fimg_p[idx].imag;
					out_of_sphere_diff2 += (fr * fr + fi * fi) * hinv;
				}
			}
			continue;
		}

		const int x_max = FLOOR(sqrt((RFLOAT)(r_max_out_2 - y2)));
		const RFLOAT xp_y = a01 * (RFLOAT)y;
		const RFLOAT yp_y = a11 * (RFLOAT)y;
		const RFLOAT zp_y = a21 * (RFLOAT)y;

		// Out-of-circle tail x > x_max
		for (int x = x_max + 1; x < xdim; x++)
		{
			const int64_t idx = row_off + x;
			const double hinv = 0.5 * (double)invsig_p[idx];
			if (hinv != 0.0)
			{
				const double fr = (double)fimg_p[idx].real;
				const double fi = (double)fimg_p[idx].imag;
				out_of_sphere_diff2 += (fr * fr + fi * fi) * hinv;
			}
		}

		// Sweep x in L1-resident TILE chunks
		for (int x_start = 0; x_start <= x_max; x_start += TILE)
		{
			const int x_end = std::min(x_max + 1, x_start + TILE);
			int cnt = 0;

			// Pass 1: shared geometry + image/CTF/invsig loads
			for (int x = x_start; x < x_end; x++)
			{
				const int64_t idx = row_off + x;
				const RFLOAT inv_s = invsig_p[idx];
				if (inv_s == (RFLOAT)0.0)
					continue;
				const RFLOAT hinv = (RFLOAT)0.5 * inv_s;
				const RFLOAT fr = fimg_p[idx].real;
				const RFLOAT fi = fimg_p[idx].imag;

				RFLOAT xp = a00 * (RFLOAT)x + xp_y;
				RFLOAT yp = a10 * (RFLOAT)x + yp_y;
				RFLOAT zp = a20 * (RFLOAT)x + zp_y;

				const RFLOAT r_ref_2 = xp * xp + yp * yp + zp * zp;
				if (r_ref_2 > (RFLOAT)r_max_ref_2)
				{
					out_of_sphere_diff2 += ((double)fr * (double)fr + (double)fi * (double)fi) * (double)hinv;
					continue;
				}

				const bool is_neg_x = (xp < (RFLOAT)0.0);
				if (is_neg_x)
				{
					xp = -xp;
					yp = -yp;
					zp = -zp;
				}

				const int x0 = FLOOR(xp);
				const RFLOAT fx = xp - (RFLOAT)x0;
				int y0 = FLOOR(yp);
				const RFLOAT fy = yp - (RFLOAT)y0;
				y0 -= start_y;
				int z0 = FLOOR(zp);
				const RFLOAT fz = zp - (RFLOAT)z0;
				z0 -= start_z;

				if (x0 < 0 || x0 >= dx_lim || y0 < 0 || y0 >= dy_lim || z0 < 0 || z0 >= dz_lim)
				{
					out_of_sphere_diff2 += ((double)fr * (double)fr + (double)fi * (double)fi) * (double)hinv;
					continue;
				}

				const RFLOAT cscale = (fctf_p != nullptr) ? (fctf_p[idx] * myscale) : myscale;
				tile.base[cnt] = (int64_t)z0 * data_yxdim + (int64_t)y0 * data_xdim + (int64_t)x0;
				tile.fx[cnt] = fx;
				tile.fy[cnt] = fy;
				tile.fz[cnt] = fz;
				tile.fx2[2 * cnt]     = fx;
				tile.fx2[2 * cnt + 1] = fx;
				tile.cs[2 * cnt]      = cscale;
				tile.cs[2 * cnt + 1]  = is_neg_x ? -cscale : cscale;
				tile.fi[2 * cnt]      = fr;
				tile.fi[2 * cnt + 1]  = fi;
				tile.hi[2 * cnt]      = hinv;
				tile.hi[2 * cnt + 1]  = hinv;
				cnt++;
			}

			if (cnt == 0)
				continue;

			// Pass 2: stream PPref[c].data per active class
			for (size_t ic = 0; ic < n_act; ic++)
			{
				out_diff2[ic] += evalTileDiff2(tier, tile, cnt, class_ptrs[ic], data_xdim, data_yxdim);
			}
		}
	}

	if (out_of_sphere_diff2 != 0.0)
	{
		for (size_t ic = 0; ic < n_act; ic++)
			out_diff2[ic] += out_of_sphere_diff2;
	}
}

// Fused multi-class 3D->3D rotate3D + diff2 (STA Mode B)
// Exact Stock RELION parity including `const int r_ref_2 = (int)(xp*xp + yp*yp + zp*zp)` truncation!
inline void fusedRotate3DDiff2MultiClass(
		const std::vector<Projector> &PPrefs,
		const std::vector<int> &active_classes,
		const Matrix2D<RFLOAT> &A,
		int zdim,
		int ydim,
		int xdim,
		const Complex * __restrict__ fimg_p,
		const RFLOAT * __restrict__ fctf_p, // nullptr if !apply_ctf
		RFLOAT myscale,
		const RFLOAT * __restrict__ invsig_p,
		double * __restrict__ out_diff2,
		SimdTier tier)
{
	const size_t n_act = active_classes.size();
	if (n_act == 0)
		return;

	const Projector &p0 = PPrefs[active_classes[0]];
	RFLOAT a[9];
	computeScaledAinv3x3(A, (RFLOAT)p0.padding_factor, a);
	const RFLOAT a00 = a[0], a01 = a[1], a02 = a[2];
	const RFLOAT a10 = a[3], a11 = a[4], a12 = a[5];
	const RFLOAT a20 = a[6], a21 = a[7], a22 = a[8];

	const int r_max_out = xdim - 1;
	const int r_max_out_2 = r_max_out * r_max_out;
	const int r_max_ref = (int)(p0.r_max * p0.padding_factor);
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	const int start_y = STARTINGY(p0.data);
	const int start_z = STARTINGZ(p0.data);
	const int dx_lim = (int)p0.data.xdim - 1;
	const int dy_lim = (int)p0.data.ydim - 1;
	const int dz_lim = (int)p0.data.zdim - 1;
	const int64_t data_xdim = (int64_t)p0.data.xdim;
	const int64_t data_yxdim = (int64_t)p0.data.yxdim;
	const int64_t f_yxdim = (int64_t)ydim * (int64_t)xdim;

	std::vector<const Complex *> class_ptrs(n_act);
	for (size_t ic = 0; ic < n_act; ic++)
		class_ptrs[ic] = MULTIDIM_ARRAY(PPrefs[active_classes[ic]].data);

	Diff2Tile tile;
	double out_of_sphere_diff2 = 0.0;

	for (int k = 0; k < zdim; k++)
	{
		const int z = (k <= r_max_out) ? k : (k - zdim);
		const int z2 = z * z;
		const RFLOAT xp_z = a02 * (RFLOAT)z;
		const RFLOAT yp_z = a12 * (RFLOAT)z;
		const RFLOAT zp_z = a22 * (RFLOAT)z;
		const int64_t z_off = (int64_t)k * f_yxdim;

		for (int i = 0; i < ydim; i++)
		{
			const int y = (i <= r_max_out) ? i : (i - ydim);
			const int y2 = y * y;
			const RFLOAT yz2 = (RFLOAT)(y2 + z2);
			const int64_t row_off = z_off + (int64_t)i * (int64_t)xdim;

			if (yz2 > (RFLOAT)r_max_out_2)
			{
				for (int x = 0; x < xdim; x++)
				{
					const int64_t idx = row_off + x;
					const double hinv = 0.5 * (double)invsig_p[idx];
					if (hinv != 0.0)
					{
						const double fr = (double)fimg_p[idx].real;
						const double fi = (double)fimg_p[idx].imag;
						out_of_sphere_diff2 += (fr * fr + fi * fi) * hinv;
					}
				}
				continue;
			}

			const int x_max = FLOOR(sqrt((RFLOAT)r_max_out_2 - yz2));
			const RFLOAT xp_yz = a01 * (RFLOAT)y + xp_z;
			const RFLOAT yp_yz = a11 * (RFLOAT)y + yp_z;
			const RFLOAT zp_yz = a21 * (RFLOAT)y + zp_z;

			for (int x = x_max + 1; x < xdim; x++)
			{
				const int64_t idx = row_off + x;
				const double hinv = 0.5 * (double)invsig_p[idx];
				if (hinv != 0.0)
				{
					const double fr = (double)fimg_p[idx].real;
					const double fi = (double)fimg_p[idx].imag;
					out_of_sphere_diff2 += (fr * fr + fi * fi) * hinv;
				}
			}

			for (int x_start = 0; x_start <= x_max; x_start += TILE)
			{
				const int x_end = std::min(x_max + 1, x_start + TILE);
				int cnt = 0;

				for (int x = x_start; x < x_end; x++)
				{
					const int64_t idx = row_off + x;
					const RFLOAT inv_s = invsig_p[idx];
					if (inv_s == (RFLOAT)0.0)
						continue;
					const RFLOAT hinv = (RFLOAT)0.5 * inv_s;
					const RFLOAT fr = fimg_p[idx].real;
					const RFLOAT fi = fimg_p[idx].imag;

					RFLOAT xp = a00 * (RFLOAT)x + xp_yz;
					RFLOAT yp = a10 * (RFLOAT)x + yp_yz;
					RFLOAT zp = a20 * (RFLOAT)x + zp_yz;

					// Stock Projector::rotate3D truncates r_ref_2 to int
					const int r_ref_2 = (int)(xp * xp + yp * yp + zp * zp);
					if (r_ref_2 > r_max_ref_2)
					{
						out_of_sphere_diff2 += ((double)fr * (double)fr + (double)fi * (double)fi) * (double)hinv;
						continue;
					}

					const bool is_neg_x = (xp < (RFLOAT)0.0);
					if (is_neg_x)
					{
						xp = -xp;
						yp = -yp;
						zp = -zp;
					}

					const int x0 = FLOOR(xp);
					const RFLOAT fx = xp - (RFLOAT)x0;
					int y0 = FLOOR(yp);
					const RFLOAT fy = yp - (RFLOAT)y0;
					y0 -= start_y;
					int z0 = FLOOR(zp);
					const RFLOAT fz = zp - (RFLOAT)z0;
					z0 -= start_z;

					if (x0 < 0 || x0 >= dx_lim || y0 < 0 || y0 >= dy_lim || z0 < 0 || z0 >= dz_lim)
					{
						out_of_sphere_diff2 += ((double)fr * (double)fr + (double)fi * (double)fi) * (double)hinv;
						continue;
					}

					const RFLOAT cscale = (fctf_p != nullptr) ? (fctf_p[idx] * myscale) : myscale;
					tile.base[cnt] = (int64_t)z0 * data_yxdim + (int64_t)y0 * data_xdim + (int64_t)x0;
					tile.fx[cnt] = fx;
					tile.fy[cnt] = fy;
					tile.fz[cnt] = fz;
					tile.fx2[2 * cnt]     = fx;
					tile.fx2[2 * cnt + 1] = fx;
					tile.cs[2 * cnt]      = cscale;
					tile.cs[2 * cnt + 1]  = is_neg_x ? -cscale : cscale;
					tile.fi[2 * cnt]      = fr;
					tile.fi[2 * cnt + 1]  = fi;
					tile.hi[2 * cnt]      = hinv;
					tile.hi[2 * cnt + 1]  = hinv;
					cnt++;
				}

				if (cnt == 0)
					continue;

				for (size_t ic = 0; ic < n_act; ic++)
				{
					out_diff2[ic] += evalTileDiff2(tier, tile, cnt, class_ptrs[ic], data_xdim, data_yxdim);
				}
			}
		}
	}

	if (out_of_sphere_diff2 != 0.0)
	{
		for (size_t ic = 0; ic < n_act; ic++)
			out_diff2[ic] += out_of_sphere_diff2;
	}
}

// ============================================================================
// CPU-SA1: Fused multi-class storeWeightedSums residual pass (2D & 3D)
// ============================================================================

inline void accumulateTileResiduals(
		const InterpTile &tile,
		int cnt,
		const RFLOAT * __restrict__ frefctf,
		RFLOAT weight,
		bool do_scale_correction,
		bool do_pps,
		const MultidimArray<RFLOAT> &dvp_arr,
		RFLOAT * __restrict__ thr_wsum_sigma2_noise,
		RFLOAT &exp_wsum_norm_correction,
		RFLOAT &exp_wsum_scale_XA,
		RFLOAT &exp_wsum_scale_AA,
		double &exp_wsum_pps_XA,
		double &exp_wsum_pps_AA)
{
	const int dvp_sz = (int)XSIZE(dvp_arr);
	const RFLOAT *dvp_p = dvp_arr.data;
	const bool check_scale_or_pps = (do_scale_correction || do_pps);

	RFLOAT norm_acc = (RFLOAT)0.0;
	RFLOAT xa_acc = (RFLOAT)0.0;
	RFLOAT aa_acc = (RFLOAT)0.0;
	double pps_xa_acc = 0.0;
	double pps_aa_acc = 0.0;

	for (int t = 0; t < cnt; t++)
	{
		const int ires = tile.ires[t];
		const RFLOAT ar = frefctf[2 * t];
		const RFLOAT ai = frefctf[2 * t + 1];
		const RFLOAT xr = tile.fi[2 * t];
		const RFLOAT xi = tile.fi[2 * t + 1];

		const RFLOAT dr = ar - xr;
		const RFLOAT di = ai - xi;
		const RFLOAT wdiff2 = weight * (dr * dr + di * di);
		thr_wsum_sigma2_noise[ires] += wdiff2;
		norm_acc += wdiff2;

		if (check_scale_or_pps && ires < dvp_sz && dvp_p[ires] > (RFLOAT)3.0)
		{
			const RFLOAT sumXA = ar * xr + ai * xi;
			const RFLOAT sumA2 = ar * ar + ai * ai;
			if (do_scale_correction)
			{
				xa_acc += weight * sumXA;
				aa_acc += weight * sumA2;
			}
			if (do_pps && ires > 0)
			{
				const double inv_s2 = (double)tile.invs2[t];
				if (inv_s2 > 0.0)
				{
					pps_xa_acc += (double)weight * inv_s2 * (double)sumXA;
					pps_aa_acc += (double)weight * inv_s2 * (double)sumA2;
				}
			}
		}
	}

	exp_wsum_norm_correction += norm_acc;
	exp_wsum_scale_XA += xa_acc;
	exp_wsum_scale_AA += aa_acc;
	exp_wsum_pps_XA += pps_xa_acc;
	exp_wsum_pps_AA += pps_aa_acc;
}

inline void fusedWsumResid2DMultiClass(
		const std::vector<Projector> &PPrefs,
		const std::vector<MultidimArray<RFLOAT> > &dvp_classes,
		const std::vector<int> &sig_classes,
		const std::vector<RFLOAT> &sig_weights,
		const Matrix2D<RFLOAT> &A,
		int ydim,
		int xdim,
		const int * __restrict__ mresol_p,
		const Complex * __restrict__ fimg_p,
		const RFLOAT * __restrict__ fctf_p, // nullptr if !(do_ctf_correction && refs_are_ctf_corrected)
		RFLOAT clamped_myscale,
		const RFLOAT * __restrict__ invsig_p, // nullptr if !do_map
		bool do_scale_correction,
		bool do_pps,
		RFLOAT * __restrict__ thr_wsum_sigma2_noise,
		RFLOAT &exp_wsum_norm_correction,
		RFLOAT &exp_wsum_scale_XA,
		RFLOAT &exp_wsum_scale_AA,
		double &exp_wsum_pps_XA,
		double &exp_wsum_pps_AA,
		SimdTier tier)
{
	const size_t n_sig = sig_classes.size();
	if (n_sig == 0)
		return;

	const Projector &p0 = PPrefs[sig_classes[0]];
	RFLOAT a[9];
	computeScaledAinv3x3(A, (RFLOAT)p0.padding_factor, a);
	const RFLOAT a00 = a[0], a01 = a[1];
	const RFLOAT a10 = a[3], a11 = a[4];
	const RFLOAT a20 = a[6], a21 = a[7];

	const int r_max_out = xdim - 1;
	const int r_max_out_2 = r_max_out * r_max_out;
	const int r_max_ref = (int)(p0.r_max * p0.padding_factor);
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	const int start_y = STARTINGY(p0.data);
	const int start_z = STARTINGZ(p0.data);
	const int dx_lim = (int)p0.data.xdim - 1;
	const int dy_lim = (int)p0.data.ydim - 1;
	const int dz_lim = (int)p0.data.zdim - 1;
	const int64_t data_xdim = (int64_t)p0.data.xdim;
	const int64_t data_yxdim = (int64_t)p0.data.yxdim;

	std::vector<const Complex *> class_ptrs(n_sig);
	RFLOAT sum_w_sig = (RFLOAT)0.0;
	for (size_t s = 0; s < n_sig; s++)
	{
		class_ptrs[s] = MULTIDIM_ARRAY(PPrefs[sig_classes[s]].data);
		sum_w_sig += sig_weights[s];
	}

	InterpTile tile;
	alignas(64) RFLOAT frefctf_buf[2 * TILE];

	for (int i = 0; i < ydim; i++)
	{
		const int y = (i <= r_max_out) ? i : (i - ydim);
		const int y2 = y * y;
		const int64_t row_off = (int64_t)i * (int64_t)xdim;

		if (y2 > r_max_out_2)
		{
			for (int x = 0; x < xdim; x++)
			{
				const int64_t idx = row_off + x;
				const int ires = mresol_p[idx];
				if (ires > -1)
				{
					const RFLOAT xr = fimg_p[idx].real;
					const RFLOAT xi = fimg_p[idx].imag;
					const RFLOAT wdiff2 = sum_w_sig * (xr * xr + xi * xi);
					thr_wsum_sigma2_noise[ires] += wdiff2;
					exp_wsum_norm_correction += wdiff2;
				}
			}
			continue;
		}

		const int x_max = FLOOR(sqrt((RFLOAT)(r_max_out_2 - y2)));
		const RFLOAT xp_y = a01 * (RFLOAT)y;
		const RFLOAT yp_y = a11 * (RFLOAT)y;
		const RFLOAT zp_y = a21 * (RFLOAT)y;

		for (int x = x_max + 1; x < xdim; x++)
		{
			const int64_t idx = row_off + x;
			const int ires = mresol_p[idx];
			if (ires > -1)
			{
				const RFLOAT xr = fimg_p[idx].real;
				const RFLOAT xi = fimg_p[idx].imag;
				const RFLOAT wdiff2 = sum_w_sig * (xr * xr + xi * xi);
				thr_wsum_sigma2_noise[ires] += wdiff2;
				exp_wsum_norm_correction += wdiff2;
			}
		}

		for (int x_start = 0; x_start <= x_max; x_start += TILE)
		{
			const int x_end = std::min(x_max + 1, x_start + TILE);
			int cnt = 0;

			for (int x = x_start; x < x_end; x++)
			{
				const int64_t idx = row_off + x;
				const int ires = mresol_p[idx];
				if (ires <= -1)
					continue;

				const RFLOAT xr = fimg_p[idx].real;
				const RFLOAT xi = fimg_p[idx].imag;

				RFLOAT xp = a00 * (RFLOAT)x + xp_y;
				RFLOAT yp = a10 * (RFLOAT)x + yp_y;
				RFLOAT zp = a20 * (RFLOAT)x + zp_y;

				const RFLOAT r_ref_2 = xp * xp + yp * yp + zp * zp;
				if (r_ref_2 > (RFLOAT)r_max_ref_2)
				{
					const RFLOAT wdiff2 = sum_w_sig * (xr * xr + xi * xi);
					thr_wsum_sigma2_noise[ires] += wdiff2;
					exp_wsum_norm_correction += wdiff2;
					continue;
				}

				const bool is_neg_x = (xp < (RFLOAT)0.0);
				if (is_neg_x)
				{
					xp = -xp;
					yp = -yp;
					zp = -zp;
				}

				const int x0 = FLOOR(xp);
				const RFLOAT fx = xp - (RFLOAT)x0;
				int y0 = FLOOR(yp);
				const RFLOAT fy = yp - (RFLOAT)y0;
				y0 -= start_y;
				int z0 = FLOOR(zp);
				const RFLOAT fz = zp - (RFLOAT)z0;
				z0 -= start_z;

				if (x0 < 0 || x0 >= dx_lim || y0 < 0 || y0 >= dy_lim || z0 < 0 || z0 >= dz_lim)
				{
					const RFLOAT wdiff2 = sum_w_sig * (xr * xr + xi * xi);
					thr_wsum_sigma2_noise[ires] += wdiff2;
					exp_wsum_norm_correction += wdiff2;
					continue;
				}

				const RFLOAT cscale = (fctf_p != nullptr) ? (fctf_p[idx] * clamped_myscale) : clamped_myscale;
				tile.base[cnt] = (int64_t)z0 * data_yxdim + (int64_t)y0 * data_xdim + (int64_t)x0;
				tile.ires[cnt] = ires;
				tile.fx[cnt] = fx;
				tile.fy[cnt] = fy;
				tile.fz[cnt] = fz;
				tile.fx2[2 * cnt]     = fx;
				tile.fx2[2 * cnt + 1] = fx;
				tile.cs[2 * cnt]      = cscale;
				tile.cs[2 * cnt + 1]  = is_neg_x ? -cscale : cscale;
				tile.fi[2 * cnt]      = xr;
				tile.fi[2 * cnt + 1]  = xi;
				tile.invs2[cnt]       = (invsig_p != nullptr) ? invsig_p[idx] : (RFLOAT)1.0;
				cnt++;
			}

			if (cnt == 0)
				continue;

			for (size_t s = 0; s < n_sig; s++)
			{
				evalTileInterpScaled(tier, tile, cnt, class_ptrs[s], data_xdim, data_yxdim, frefctf_buf);
				accumulateTileResiduals(
					tile, cnt, frefctf_buf, sig_weights[s],
					do_scale_correction, do_pps, dvp_classes[sig_classes[s]],
					thr_wsum_sigma2_noise, exp_wsum_norm_correction,
					exp_wsum_scale_XA, exp_wsum_scale_AA,
					exp_wsum_pps_XA, exp_wsum_pps_AA);
			}
		}
	}
}

inline void fusedWsumResid3DMultiClass(
		const std::vector<Projector> &PPrefs,
		const std::vector<MultidimArray<RFLOAT> > &dvp_classes,
		const std::vector<int> &sig_classes,
		const std::vector<RFLOAT> &sig_weights,
		const Matrix2D<RFLOAT> &A,
		int zdim,
		int ydim,
		int xdim,
		const int * __restrict__ mresol_p,
		const Complex * __restrict__ fimg_p,
		const RFLOAT * __restrict__ fctf_p,
		RFLOAT clamped_myscale,
		const RFLOAT * __restrict__ invsig_p,
		bool do_scale_correction,
		bool do_pps,
		RFLOAT * __restrict__ thr_wsum_sigma2_noise,
		RFLOAT &exp_wsum_norm_correction,
		RFLOAT &exp_wsum_scale_XA,
		RFLOAT &exp_wsum_scale_AA,
		double &exp_wsum_pps_XA,
		double &exp_wsum_pps_AA,
		SimdTier tier)
{
	const size_t n_sig = sig_classes.size();
	if (n_sig == 0)
		return;

	const Projector &p0 = PPrefs[sig_classes[0]];
	RFLOAT a[9];
	computeScaledAinv3x3(A, (RFLOAT)p0.padding_factor, a);
	const RFLOAT a00 = a[0], a01 = a[1], a02 = a[2];
	const RFLOAT a10 = a[3], a11 = a[4], a12 = a[5];
	const RFLOAT a20 = a[6], a21 = a[7], a22 = a[8];

	const int r_max_out = xdim - 1;
	const int r_max_out_2 = r_max_out * r_max_out;
	const int r_max_ref = (int)(p0.r_max * p0.padding_factor);
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	const int start_y = STARTINGY(p0.data);
	const int start_z = STARTINGZ(p0.data);
	const int dx_lim = (int)p0.data.xdim - 1;
	const int dy_lim = (int)p0.data.ydim - 1;
	const int dz_lim = (int)p0.data.zdim - 1;
	const int64_t data_xdim = (int64_t)p0.data.xdim;
	const int64_t data_yxdim = (int64_t)p0.data.yxdim;
	const int64_t f_yxdim = (int64_t)ydim * (int64_t)xdim;

	std::vector<const Complex *> class_ptrs(n_sig);
	RFLOAT sum_w_sig = (RFLOAT)0.0;
	for (size_t s = 0; s < n_sig; s++)
	{
		class_ptrs[s] = MULTIDIM_ARRAY(PPrefs[sig_classes[s]].data);
		sum_w_sig += sig_weights[s];
	}

	InterpTile tile;
	alignas(64) RFLOAT frefctf_buf[2 * TILE];

	for (int k = 0; k < zdim; k++)
	{
		const int z = (k <= r_max_out) ? k : (k - zdim);
		const int z2 = z * z;
		const RFLOAT xp_z = a02 * (RFLOAT)z;
		const RFLOAT yp_z = a12 * (RFLOAT)z;
		const RFLOAT zp_z = a22 * (RFLOAT)z;
		const int64_t z_off = (int64_t)k * f_yxdim;

		for (int i = 0; i < ydim; i++)
		{
			const int y = (i <= r_max_out) ? i : (i - ydim);
			const int y2 = y * y;
			const RFLOAT yz2 = (RFLOAT)(y2 + z2);
			const int64_t row_off = z_off + (int64_t)i * (int64_t)xdim;

			if (yz2 > (RFLOAT)r_max_out_2)
			{
				for (int x = 0; x < xdim; x++)
				{
					const int64_t idx = row_off + x;
					const int ires = mresol_p[idx];
					if (ires > -1)
					{
						const RFLOAT xr = fimg_p[idx].real;
						const RFLOAT xi = fimg_p[idx].imag;
						const RFLOAT wdiff2 = sum_w_sig * (xr * xr + xi * xi);
						thr_wsum_sigma2_noise[ires] += wdiff2;
						exp_wsum_norm_correction += wdiff2;
					}
				}
				continue;
			}

			const int x_max = FLOOR(sqrt((RFLOAT)r_max_out_2 - yz2));
			const RFLOAT xp_yz = a01 * (RFLOAT)y + xp_z;
			const RFLOAT yp_yz = a11 * (RFLOAT)y + yp_z;
			const RFLOAT zp_yz = a21 * (RFLOAT)y + zp_z;

			for (int x = x_max + 1; x < xdim; x++)
			{
				const int64_t idx = row_off + x;
				const int ires = mresol_p[idx];
				if (ires > -1)
				{
					const RFLOAT xr = fimg_p[idx].real;
					const RFLOAT xi = fimg_p[idx].imag;
					const RFLOAT wdiff2 = sum_w_sig * (xr * xr + xi * xi);
					thr_wsum_sigma2_noise[ires] += wdiff2;
					exp_wsum_norm_correction += wdiff2;
				}
			}

			for (int x_start = 0; x_start <= x_max; x_start += TILE)
			{
				const int x_end = std::min(x_max + 1, x_start + TILE);
				int cnt = 0;

				for (int x = x_start; x < x_end; x++)
				{
					const int64_t idx = row_off + x;
					const int ires = mresol_p[idx];
					if (ires <= -1)
						continue;

					const RFLOAT xr = fimg_p[idx].real;
					const RFLOAT xi = fimg_p[idx].imag;

					RFLOAT xp = a00 * (RFLOAT)x + xp_yz;
					RFLOAT yp = a10 * (RFLOAT)x + yp_yz;
					RFLOAT zp = a20 * (RFLOAT)x + zp_yz;

					// Stock Projector::rotate3D truncates r_ref_2 to int
					const int r_ref_2 = (int)(xp * xp + yp * yp + zp * zp);
					if (r_ref_2 > r_max_ref_2)
					{
						const RFLOAT wdiff2 = sum_w_sig * (xr * xr + xi * xi);
						thr_wsum_sigma2_noise[ires] += wdiff2;
						exp_wsum_norm_correction += wdiff2;
						continue;
					}

					const bool is_neg_x = (xp < (RFLOAT)0.0);
					if (is_neg_x)
					{
						xp = -xp;
						yp = -yp;
						zp = -zp;
					}

					const int x0 = FLOOR(xp);
					const RFLOAT fx = xp - (RFLOAT)x0;
					int y0 = FLOOR(yp);
					const RFLOAT fy = yp - (RFLOAT)y0;
					y0 -= start_y;
					int z0 = FLOOR(zp);
					const RFLOAT fz = zp - (RFLOAT)z0;
					z0 -= start_z;

					if (x0 < 0 || x0 >= dx_lim || y0 < 0 || y0 >= dy_lim || z0 < 0 || z0 >= dz_lim)
					{
						const RFLOAT wdiff2 = sum_w_sig * (xr * xr + xi * xi);
						thr_wsum_sigma2_noise[ires] += wdiff2;
						exp_wsum_norm_correction += wdiff2;
						continue;
					}

					const RFLOAT cscale = (fctf_p != nullptr) ? (fctf_p[idx] * clamped_myscale) : clamped_myscale;
					tile.base[cnt] = (int64_t)z0 * data_yxdim + (int64_t)y0 * data_xdim + (int64_t)x0;
					tile.ires[cnt] = ires;
					tile.fx[cnt] = fx;
					tile.fy[cnt] = fy;
					tile.fz[cnt] = fz;
					tile.fx2[2 * cnt]     = fx;
					tile.fx2[2 * cnt + 1] = fx;
					tile.cs[2 * cnt]      = cscale;
					tile.cs[2 * cnt + 1]  = is_neg_x ? -cscale : cscale;
					tile.fi[2 * cnt]      = xr;
					tile.fi[2 * cnt + 1]  = xi;
					tile.invs2[cnt]       = (invsig_p != nullptr) ? invsig_p[idx] : (RFLOAT)1.0;
					cnt++;
				}

				if (cnt == 0)
					continue;

				for (size_t s = 0; s < n_sig; s++)
				{
					evalTileInterpScaled(tier, tile, cnt, class_ptrs[s], data_xdim, data_yxdim, frefctf_buf);
					accumulateTileResiduals(
						tile, cnt, frefctf_buf, sig_weights[s],
						do_scale_correction, do_pps, dvp_classes[sig_classes[s]],
						thr_wsum_sigma2_noise, exp_wsum_norm_correction,
						exp_wsum_scale_XA, exp_wsum_scale_AA,
						exp_wsum_pps_XA, exp_wsum_pps_AA);
				}
			}
		}
	}
}

} // namespace cpu_sa

#endif // CPU_SKIP_ALIGN_KERNELS_H_
