// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Unit tests for CPU-only 3D classification --skip_align kernels (CPU-SA1 .. CPU-SA4).
#include <catch2/catch.hpp>

#include "src/cpu_skip_align_kernels.h"
#include "src/backprojector.h"
#include "src/ctf.h"
#include "src/euler.h"
#include "src/fftw.h"
#include "src/mask.h"
#include "src/projector.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace
{

struct ScopedEnvVar
{
	std::string name;
	bool had_old = false;
	std::string old_val;

	ScopedEnvVar(const char *n, const char *val) : name(n)
	{
		const char *cur = std::getenv(n);
		if (cur != nullptr)
		{
			had_old = true;
			old_val = cur;
		}
		if (val != nullptr)
			setenv(n, val, 1);
		else
			unsetenv(n);
	}

	~ScopedEnvVar()
	{
		if (had_old)
			setenv(name.c_str(), old_val.c_str(), 1);
		else
			unsetenv(name.c_str());
	}
};

Projector makeSyntheticProjector3D(int ori_size, int padding_factor, uint32_t seed)
{
	Projector P(ori_size, TRILINEAR, (float)padding_factor, 10, 2);
	P.ref_dim = 3;
	P.initialiseData(ori_size);
	std::mt19937 rng(seed);
	std::uniform_real_distribution<double> dist(-1.5, 1.5);
	const long int nsz = (long int)MULTIDIM_SIZE(P.data);
	Complex *dp = MULTIDIM_ARRAY(P.data);
	for (long int n = 0; n < nsz; n++)
		dp[n] = Complex((RFLOAT)dist(rng), (RFLOAT)dist(rng));
	return P;
}

Matrix2D<RFLOAT> makeEulerMatrix(RFLOAT rot, RFLOAT tilt, RFLOAT psi, RFLOAT scale = 1.0)
{
	Matrix2D<RFLOAT> A;
	Euler_angles2matrix(rot, tilt, psi, A, false);
	A *= scale;
	return A;
}

#ifdef RELION_SINGLE_PRECISION
constexpr double FP_REL_TOL = 5e-4;
#else
constexpr double FP_REL_TOL = 1e-11;
#endif

} // namespace

TEST_CASE("CPU-SA env controls honor RELION_STOCK_PARITY=1 and RELION_CPU_SIMD clamping", "[cpu_skip_align]")
{
	{
		ScopedEnvVar sp("RELION_STOCK_PARITY", "1");
		ScopedEnvVar e1("RELION_CPU_SKIP_ALIGN_FUSED", "2");
		ScopedEnvVar e2("RELION_CPU_SKIP_ALIGN_BP", "2");
		ScopedEnvVar e3("RELION_CPU_SKIP_ALIGN_PREP", "2");
		ScopedEnvVar e4("RELION_CPU_3D_CLASS_PAR", "2");

		REQUIRE(cpu_sa::isStockParityEnabled());
		REQUIRE(cpu_sa::fusedMode() == 0);
		REQUIRE(cpu_sa::bpMode() == 0);
		REQUIRE(cpu_sa::prepMode() == 0);
		REQUIRE(cpu_sa::par3dMode() == 0);
	}
	{
		ScopedEnvVar sp("RELION_STOCK_PARITY", nullptr);
		ScopedEnvVar e1("RELION_CPU_SKIP_ALIGN_FUSED", "2");
		ScopedEnvVar e2("RELION_CPU_SKIP_ALIGN_BP", "1");
		ScopedEnvVar e3("RELION_CPU_SKIP_ALIGN_PREP", "0");
		ScopedEnvVar e4("RELION_CPU_3D_CLASS_PAR", nullptr);

		REQUIRE_FALSE(cpu_sa::isStockParityEnabled());
		REQUIRE(cpu_sa::fusedMode() == 2);
		REQUIRE(cpu_sa::bpMode() == 1);
		REQUIRE(cpu_sa::prepMode() == 0);
		REQUIRE(cpu_sa::par3dMode() == 1);
	}
	{
		ScopedEnvVar simd_s("RELION_CPU_SIMD", "scalar");
		REQUIRE(cpu_sa::selectSimdTier() == cpu_sa::SIMD_SCALAR);
	}
	{
		ScopedEnvVar simd_2("RELION_CPU_SIMD", "avx2");
		if (cpu_sa::cpuSupportsAvx2Fma())
			REQUIRE(cpu_sa::selectSimdTier() == cpu_sa::SIMD_AVX2);
		else
			REQUIRE(cpu_sa::selectSimdTier() == cpu_sa::SIMD_SCALAR);
	}
	{
		ScopedEnvVar simd_512("RELION_CPU_SIMD", "avx512");
		if (cpu_sa::cpuSupportsAvx512())
			REQUIRE(cpu_sa::selectSimdTier() == cpu_sa::SIMD_AVX512);
		else if (cpu_sa::cpuSupportsAvx2Fma())
			REQUIRE(cpu_sa::selectSimdTier() == cpu_sa::SIMD_AVX2);
		else
			REQUIRE(cpu_sa::selectSimdTier() == cpu_sa::SIMD_SCALAR);
	}
}

TEST_CASE("CPU-SA1 fused project+diff2 3-tier SIMD parity vs stock (SPA 3D & STA Mode A)", "[cpu_skip_align]")
{
	const int ori_size = 32;
	const int pad_fac = 2;
	const int ydim = ori_size;
	const int xdim = ori_size / 2 + 1;
	const int K = 4;

	std::vector<Projector> PPrefs;
	std::vector<int> active_classes;
	for (int c = 0; c < K; c++)
	{
		PPrefs.push_back(makeSyntheticProjector3D(ori_size, pad_fac, 1000u + (uint32_t)c));
		active_classes.push_back(c);
	}

	std::mt19937 rng(42);
	std::uniform_real_distribution<double> udist(-2.0, 2.0);
	std::uniform_real_distribution<double> pdist(0.2, 3.0);

	MultidimArray<Complex> Fimg(ydim, xdim);
	MultidimArray<RFLOAT> Fctf(ydim, xdim);
	MultidimArray<RFLOAT> Minvsigma2(ydim, xdim);
	for (long int n = 0; n < (long int)MULTIDIM_SIZE(Fimg); n++)
	{
		Fimg.data[n] = Complex((RFLOAT)udist(rng), (RFLOAT)udist(rng));
		Fctf.data[n] = (RFLOAT)udist(rng);
		Minvsigma2.data[n] = (n == 0) ? (RFLOAT)0.0 : (RFLOAT)pdist(rng);
	}

	Matrix2D<RFLOAT> A = makeEulerMatrix(37.5, 64.2, -118.3, 1.02);
	const RFLOAT myscale = (RFLOAT)1.17;

	// Exact stock reference
	std::vector<double> stock_diff2(K, 0.0);
	for (int c = 0; c < K; c++)
	{
		MultidimArray<Complex> Fref;
		Fref.initZeros(ydim, xdim);
		PPrefs[c].project(Fref, A);
		double d2 = 0.0;
		for (long int n = 0; n < (long int)MULTIDIM_SIZE(Fref); n++)
		{
			const double dr = (double)Fref.data[n].real * (double)Fctf.data[n] * (double)myscale - (double)Fimg.data[n].real;
			const double di = (double)Fref.data[n].imag * (double)Fctf.data[n] * (double)myscale - (double)Fimg.data[n].imag;
			d2 += (dr * dr + di * di) * 0.5 * (double)Minvsigma2.data[n];
		}
		stock_diff2[c] = d2;
	}

	std::vector<cpu_sa::SimdTier> tiers = { cpu_sa::SIMD_SCALAR };
	if (cpu_sa::cpuSupportsAvx2Fma()) tiers.push_back(cpu_sa::SIMD_AVX2);
	if (cpu_sa::cpuSupportsAvx512()) tiers.push_back(cpu_sa::SIMD_AVX512);

	for (cpu_sa::SimdTier tier : tiers)
	{
		std::vector<double> fused_diff2(K, 0.0);
		cpu_sa::fusedProjectDiff2MultiClass(
			PPrefs, active_classes, A, ydim, xdim,
			Fimg.data, Fctf.data, myscale, Minvsigma2.data,
			fused_diff2.data(), tier);

		for (int c = 0; c < K; c++)
		{
			const double rel = std::fabs(fused_diff2[c] - stock_diff2[c]) / std::max(1.0, std::fabs(stock_diff2[c]));
			INFO("tier=" << (int)tier << " class=" << c << " fused=" << fused_diff2[c] << " stock=" << stock_diff2[c]);
			REQUIRE(std::isfinite(fused_diff2[c]));
			REQUIRE(rel < FP_REL_TOL);
		}
	}
}

TEST_CASE("CPU-SA1 fused rotate3D+diff2 3-tier SIMD parity vs stock (STA Mode B)", "[cpu_skip_align]")
{
	const int ori_size = 20;
	const int pad_fac = 2;
	const int zdim = ori_size, ydim = ori_size, xdim = ori_size / 2 + 1;
	const int K = 3;

	std::vector<Projector> PPrefs;
	std::vector<int> active_classes;
	for (int c = 0; c < K; c++)
	{
		PPrefs.push_back(makeSyntheticProjector3D(ori_size, pad_fac, 2000u + (uint32_t)c));
		active_classes.push_back(c);
	}

	std::mt19937 rng(99);
	std::uniform_real_distribution<double> udist(-1.5, 1.5);
	std::uniform_real_distribution<double> pdist(0.1, 2.0);

	MultidimArray<Complex> Fimg(zdim, ydim, xdim);
	MultidimArray<RFLOAT> Fctf(zdim, ydim, xdim);
	MultidimArray<RFLOAT> Minvsigma2(zdim, ydim, xdim);
	for (long int n = 0; n < (long int)MULTIDIM_SIZE(Fimg); n++)
	{
		Fimg.data[n] = Complex((RFLOAT)udist(rng), (RFLOAT)udist(rng));
		Fctf.data[n] = (RFLOAT)std::fabs(udist(rng));
		Minvsigma2.data[n] = (n == 0) ? (RFLOAT)0.0 : (RFLOAT)pdist(rng);
	}

	Matrix2D<RFLOAT> A = makeEulerMatrix(-21.0, 48.7, 131.4, 1.0);
	const RFLOAT myscale = (RFLOAT)0.93;

	std::vector<double> stock_diff2(K, 0.0);
	for (int c = 0; c < K; c++)
	{
		MultidimArray<Complex> Fref;
		Fref.initZeros(zdim, ydim, xdim);
		PPrefs[c].rotate3D(Fref, A);
		double d2 = 0.0;
		for (long int n = 0; n < (long int)MULTIDIM_SIZE(Fref); n++)
		{
			const double dr = (double)Fref.data[n].real * (double)Fctf.data[n] * (double)myscale - (double)Fimg.data[n].real;
			const double di = (double)Fref.data[n].imag * (double)Fctf.data[n] * (double)myscale - (double)Fimg.data[n].imag;
			d2 += (dr * dr + di * di) * 0.5 * (double)Minvsigma2.data[n];
		}
		stock_diff2[c] = d2;
	}

	std::vector<cpu_sa::SimdTier> tiers = { cpu_sa::SIMD_SCALAR };
	if (cpu_sa::cpuSupportsAvx2Fma()) tiers.push_back(cpu_sa::SIMD_AVX2);
	if (cpu_sa::cpuSupportsAvx512()) tiers.push_back(cpu_sa::SIMD_AVX512);

	for (cpu_sa::SimdTier tier : tiers)
	{
		std::vector<double> fused_diff2(K, 0.0);
		cpu_sa::fusedRotate3DDiff2MultiClass(
			PPrefs, active_classes, A, zdim, ydim, xdim,
			Fimg.data, Fctf.data, myscale, Minvsigma2.data,
			fused_diff2.data(), tier);

		for (int c = 0; c < K; c++)
		{
			const double rel = std::fabs(fused_diff2[c] - stock_diff2[c]) / std::max(1.0, std::fabs(stock_diff2[c]));
			INFO("tier=" << (int)tier << " class=" << c << " fused=" << fused_diff2[c] << " stock=" << stock_diff2[c]);
			REQUIRE(std::isfinite(fused_diff2[c]));
			REQUIRE(rel < FP_REL_TOL);
		}
	}
}

TEST_CASE("CPU-SA1 fused storeWeightedSums residual pass parity vs stock (2D & 3D)", "[cpu_skip_align]")
{
	const int ori_size = 24;
	const int ydim = ori_size, xdim = ori_size / 2 + 1;
	const int K = 3;

	std::vector<Projector> PPrefs;
	std::vector<MultidimArray<RFLOAT> > dvp_classes(K);
	std::vector<int> sig_classes = { 0, 2 };
	std::vector<RFLOAT> sig_weights = { (RFLOAT)0.65, (RFLOAT)0.35 };
	for (int c = 0; c < K; c++)
	{
		PPrefs.push_back(makeSyntheticProjector3D(ori_size, 2, 3000u + (uint32_t)c));
		dvp_classes[c].resize(xdim);
		for (int r = 0; r < xdim; r++)
			DIRECT_A1D_ELEM(dvp_classes[c], r) = (r % 2 == 0) ? (RFLOAT)5.0 : (RFLOAT)1.5;
	}

	std::mt19937 rng(77);
	std::uniform_real_distribution<double> udist(-1.0, 1.0);
	std::uniform_real_distribution<double> pdist(0.5, 2.5);

	MultidimArray<Complex> Fimg(ydim, xdim);
	MultidimArray<RFLOAT> Fctf(ydim, xdim), Minvsigma2(ydim, xdim);
	MultidimArray<int> Mresol(ydim, xdim);
	for (int i = 0; i < ydim; i++)
	{
		const int ip = (i < xdim) ? i : (i - ydim);
		for (int j = 0; j < xdim; j++)
		{
			const int ires = ROUND(sqrt((RFLOAT)(ip * ip + j * j)));
			// Intentionally include some corners with ires >= 0 outside sphere to verify Fref=0 handling
			DIRECT_A2D_ELEM(Mresol, i, j) = (ires < xdim) ? ires : ((i == ydim / 2 && j == xdim - 1) ? (xdim - 1) : -1);
			DIRECT_A2D_ELEM(Fimg, i, j) = Complex((RFLOAT)udist(rng), (RFLOAT)udist(rng));
			DIRECT_A2D_ELEM(Fctf, i, j) = (RFLOAT)udist(rng);
			DIRECT_A2D_ELEM(Minvsigma2, i, j) = (RFLOAT)pdist(rng);
		}
	}

	Matrix2D<RFLOAT> A = makeEulerMatrix(19.3, 73.1, -55.4, 1.0);
	const RFLOAT scale = (RFLOAT)1.12;

	// Stock reference
	MultidimArray<RFLOAT> ref_s2;
	ref_s2.initZeros(xdim);
	RFLOAT ref_norm = 0., ref_xa = 0., ref_aa = 0.;
	double ref_pxa = 0., ref_paa = 0.;
	for (size_t s = 0; s < sig_classes.size(); s++)
	{
		const int cls = sig_classes[s];
		const RFLOAT w = sig_weights[s];
		MultidimArray<Complex> Fref;
		Fref.initZeros(ydim, xdim);
		PPrefs[cls].project(Fref, A);
		for (long int n = 0; n < (long int)MULTIDIM_SIZE(Mresol); n++)
		{
			const int ires = Mresol.data[n];
			if (ires > -1)
			{
				const RFLOAT ar = Fref.data[n].real * Fctf.data[n] * scale;
				const RFLOAT ai = Fref.data[n].imag * Fctf.data[n] * scale;
				const RFLOAT dr = ar - Fimg.data[n].real;
				const RFLOAT di = ai - Fimg.data[n].imag;
				const RFLOAT wd2 = w * (dr * dr + di * di);
				ref_s2.data[ires] += wd2;
				ref_norm += wd2;
				if (ires < xdim && DIRECT_A1D_ELEM(dvp_classes[cls], ires) > 3.)
				{
					const RFLOAT sxa = ar * Fimg.data[n].real + ai * Fimg.data[n].imag;
					const RFLOAT sa2 = ar * ar + ai * ai;
					ref_xa += w * sxa;
					ref_aa += w * sa2;
					if (ires > 0)
					{
						ref_pxa += (double)w * (double)Minvsigma2.data[n] * (double)sxa;
						ref_paa += (double)w * (double)Minvsigma2.data[n] * (double)sa2;
					}
				}
			}
		}
	}

	std::vector<cpu_sa::SimdTier> tiers = { cpu_sa::SIMD_SCALAR };
	if (cpu_sa::cpuSupportsAvx2Fma()) tiers.push_back(cpu_sa::SIMD_AVX2);
	if (cpu_sa::cpuSupportsAvx512()) tiers.push_back(cpu_sa::SIMD_AVX512);

	for (cpu_sa::SimdTier tier : tiers)
	{
		MultidimArray<RFLOAT> f_s2;
		f_s2.initZeros(xdim);
		RFLOAT f_norm = 0., f_xa = 0., f_aa = 0.;
		double f_pxa = 0., f_paa = 0.;

		cpu_sa::fusedWsumResid2DMultiClass(
			PPrefs, dvp_classes, sig_classes, sig_weights, A,
			ydim, xdim, Mresol.data, Fimg.data, Fctf.data, scale, Minvsigma2.data,
			true, true, f_s2.data, f_norm, f_xa, f_aa, f_pxa, f_paa, tier);

		REQUIRE(std::fabs((double)f_norm - (double)ref_norm) / std::max(1.0, std::fabs((double)ref_norm)) < FP_REL_TOL);
		REQUIRE(std::fabs((double)f_xa - (double)ref_xa) / std::max(1.0, std::fabs((double)ref_xa)) < FP_REL_TOL);
		REQUIRE(std::fabs((double)f_aa - (double)ref_aa) / std::max(1.0, std::fabs((double)ref_aa)) < FP_REL_TOL);
		REQUIRE(std::fabs(f_pxa - ref_pxa) / std::max(1.0, std::fabs(ref_pxa)) < FP_REL_TOL);
		REQUIRE(std::fabs(f_paa - ref_paa) / std::max(1.0, std::fabs(ref_paa)) < FP_REL_TOL);
		for (int r = 0; r < xdim; r++)
		{
			const double rel = std::fabs((double)f_s2.data[r] - (double)ref_s2.data[r]) / std::max(1.0, std::fabs((double)ref_s2.data[r]));
			REQUIRE(rel < FP_REL_TOL);
		}
	}
}

TEST_CASE("CPU-SA2 hybrid backprojectMultiClass & backrotate3DMultiClass parity and multithreaded determinism", "[cpu_skip_align]")
{
	const int ori_size = 24;
	const int K = 4;
	const int n_parts = 16;

	std::mt19937 rng(1234);
	std::uniform_real_distribution<double> udist(-1.0, 1.0);
	std::uniform_real_distribution<double> ang_dist(0.0, 360.0);

	// 1) 2D -> 3D multi-class backprojection (tests both ctf_premultiplied=false and true)
	for (int premult = 0; premult <= 1; premult++)
	{
		const bool ctf_premult = (premult == 1);
		const int ydim = ori_size, xdim = ori_size / 2 + 1;

		std::vector<MultidimArray<Complex> > imgs(n_parts);
		std::vector<MultidimArray<RFLOAT> > ctfs(n_parts), invs(n_parts);
		std::vector<Matrix2D<RFLOAT> > As(n_parts);
		std::vector<std::vector<int> > cids(n_parts);
		std::vector<std::vector<RFLOAT> > cwts(n_parts);

		for (int p = 0; p < n_parts; p++)
		{
			imgs[p].resize(ydim, xdim);
			ctfs[p].resize(ydim, xdim);
			invs[p].resize(ydim, xdim);
			for (long int n = 0; n < (long int)MULTIDIM_SIZE(imgs[p]); n++)
			{
				imgs[p].data[n] = Complex((RFLOAT)udist(rng), (RFLOAT)udist(rng));
				ctfs[p].data[n] = ctf_premult ? (RFLOAT)(0.1 + std::fabs(udist(rng))) : (RFLOAT)udist(rng);
				invs[p].data[n] = (RFLOAT)(0.5 + std::fabs(udist(rng)));
			}
			As[p] = makeEulerMatrix((RFLOAT)ang_dist(rng), (RFLOAT)(ang_dist(rng) * 0.5), (RFLOAT)ang_dist(rng), 1.0);
			if (p % 3 == 0)
			{
				// Single significant class (S == 1)
				cids[p] = { p % K };
				cwts[p] = { (RFLOAT)1.0 };
			}
			else
			{
				// Multiple significant classes (S == 3)
				cids[p] = { p % K, (p + 1) % K, (p + 2) % K };
				cwts[p] = { (RFLOAT)0.5, (RFLOAT)0.3, (RFLOAT)0.2 };
			}
		}

		// Stock serial reference via set2DFourierTransform
		std::vector<BackProjector> bp_stock(K);
		for (int c = 0; c < K; c++)
		{
			bp_stock[c] = BackProjector(ori_size, 3, "C1", TRILINEAR, 2, 10, 0, 1.9, 15, 2, false);
			bp_stock[c].initZeros(ori_size);
		}
		for (int p = 0; p < n_parts; p++)
		{
			const RFLOAT myscale = (RFLOAT)1.07;
			for (size_t s = 0; s < cids[p].size(); s++)
			{
				MultidimArray<Complex> Fimg(ydim, xdim);
				MultidimArray<RFLOAT> Fweight(ydim, xdim);
				const RFLOAT w = cwts[p][s];
				for (long int n = 0; n < (long int)MULTIDIM_SIZE(Fimg); n++)
				{
					const RFLOAT myctf = ctfs[p].data[n] * myscale;
					if (ctf_premult)
					{
						const RFLOAT wx = w * invs[p].data[n];
						Fimg.data[n] = imgs[p].data[n] * wx;
						Fweight.data[n] = wx * myctf;
					}
					else
					{
						const RFLOAT wx = w * myctf * invs[p].data[n];
						Fimg.data[n] = imgs[p].data[n] * wx;
						Fweight.data[n] = wx * myctf;
					}
				}
				bp_stock[cids[p][s]].set2DFourierTransform(Fimg, As[p], &Fweight);
			}
		}

		// Hybrid multi-threaded CPU-SA2 backprojection
		const int n_thr = 4;
		std::vector<BackProjector> bp_hyb(K);
		for (int c = 0; c < K; c++)
		{
			bp_hyb[c] = BackProjector(ori_size, 3, "C1", TRILINEAR, 2, 10, 0, 1.9, 15, 2, false);
			bp_hyb[c].initZeros(ori_size);
		}
		BPrefHybridContext ctx;
		ctx.prepare(n_thr, K, bp_hyb);

		#pragma omp parallel for num_threads(n_thr) schedule(dynamic, 1)
		for (int p = 0; p < n_parts; p++)
		{
			const int tid =
#ifdef _OPENMP
				omp_get_thread_num();
#else
				0;
#endif
			BackProjector::backprojectMultiClass(
				bp_hyb, cids[p].data(), cwts[p].data(), (int)cids[p].size(),
				imgs[p], As[p], ctfs[p].data, (RFLOAT)1.07, invs[p].data,
				ctf_premult, &ctx, tid);
		}
		ctx.mergeAllCores(bp_hyb);

		for (int c = 0; c < K; c++)
		{
			const long int nsz = (long int)MULTIDIM_SIZE(bp_stock[c].data);
			double num_d = 0.0, den_d = 0.0, num_w = 0.0, den_w = 0.0;
			for (long int n = 0; n < nsz; n++)
			{
				const double dr = (double)bp_hyb[c].data.data[n].real - (double)bp_stock[c].data.data[n].real;
				const double di = (double)bp_hyb[c].data.data[n].imag - (double)bp_stock[c].data.data[n].imag;
				const double dw = (double)bp_hyb[c].weight.data[n] - (double)bp_stock[c].weight.data[n];
				num_d += dr * dr + di * di;
				den_d += (double)bp_stock[c].data.data[n].real * (double)bp_stock[c].data.data[n].real +
				         (double)bp_stock[c].data.data[n].imag * (double)bp_stock[c].data.data[n].imag;
				num_w += dw * dw;
				den_w += (double)bp_stock[c].weight.data[n] * (double)bp_stock[c].weight.data[n];
			}
			const double rd = std::sqrt(num_d) / std::max(std::sqrt(den_d), 1e-12);
			const double rw = std::sqrt(num_w) / std::max(std::sqrt(den_w), 1e-12);
			INFO("2D->3D premult=" << premult << " class=" << c << " rd=" << rd << " rw=" << rw);
			REQUIRE(rd < FP_REL_TOL);
			REQUIRE(rw < FP_REL_TOL);
		}
	}

	// 2) 3D -> 3D multi-class backrotation (STA Mode B)
	{
		const int sz3 = 16;
		const int xdim3 = sz3 / 2 + 1;
		const int n_p3 = 8;

		std::vector<MultidimArray<Complex> > vols(n_p3);
		std::vector<MultidimArray<RFLOAT> > ctfs(n_p3), invs(n_p3);
		std::vector<Matrix2D<RFLOAT> > As(n_p3);
		std::vector<std::vector<int> > cids(n_p3);
		std::vector<std::vector<RFLOAT> > cwts(n_p3);

		for (int p = 0; p < n_p3; p++)
		{
			vols[p].resize(sz3, sz3, xdim3);
			ctfs[p].resize(sz3, sz3, xdim3);
			invs[p].resize(sz3, sz3, xdim3);
			for (long int n = 0; n < (long int)MULTIDIM_SIZE(vols[p]); n++)
			{
				vols[p].data[n] = Complex((RFLOAT)udist(rng), (RFLOAT)udist(rng));
				ctfs[p].data[n] = (RFLOAT)(0.1 + std::fabs(udist(rng)));
				invs[p].data[n] = (RFLOAT)(0.5 + std::fabs(udist(rng)));
			}
			As[p] = makeEulerMatrix((RFLOAT)ang_dist(rng), (RFLOAT)(ang_dist(rng) * 0.5), (RFLOAT)ang_dist(rng), 1.0);
			cids[p] = { p % K, (p + 1) % K };
			cwts[p] = { (RFLOAT)0.7, (RFLOAT)0.3 };
		}

		std::vector<BackProjector> bp_stock(K), bp_hyb(K);
		for (int c = 0; c < K; c++)
		{
			bp_stock[c] = BackProjector(sz3, 3, "C1", TRILINEAR, 2, 10, 0, 1.9, 15, 3, false);
			bp_stock[c].initZeros(sz3);
			bp_hyb[c] = BackProjector(sz3, 3, "C1", TRILINEAR, 2, 10, 0, 1.9, 15, 3, false);
			bp_hyb[c].initZeros(sz3);
		}

		for (int p = 0; p < n_p3; p++)
		{
			for (size_t s = 0; s < cids[p].size(); s++)
			{
				MultidimArray<Complex> Fimg(sz3, sz3, xdim3);
				MultidimArray<RFLOAT> Fweight(sz3, sz3, xdim3);
				const RFLOAT w = cwts[p][s];
				for (long int n = 0; n < (long int)MULTIDIM_SIZE(Fimg); n++)
				{
					const RFLOAT wx = w * invs[p].data[n];
					Fimg.data[n] = vols[p].data[n] * wx;
					Fweight.data[n] = wx * ctfs[p].data[n];
				}
				bp_stock[cids[p][s]].set2DFourierTransform(Fimg, As[p], &Fweight);
			}
		}

		const int n_thr = 4;
		BPrefHybridContext ctx;
		ctx.prepare(n_thr, K, bp_hyb);

		#pragma omp parallel for num_threads(n_thr) schedule(dynamic, 1)
		for (int p = 0; p < n_p3; p++)
		{
			const int tid =
#ifdef _OPENMP
				omp_get_thread_num();
#else
				0;
#endif
			BackProjector::backrotate3DMultiClass(
				bp_hyb, cids[p].data(), cwts[p].data(), (int)cids[p].size(),
				vols[p], As[p], ctfs[p].data, (RFLOAT)1.0, invs[p].data,
				true, &ctx, tid);
		}
		ctx.mergeAllCores(bp_hyb);

		for (int c = 0; c < K; c++)
		{
			const long int nsz = (long int)MULTIDIM_SIZE(bp_stock[c].data);
			double num_d = 0.0, den_d = 0.0, num_w = 0.0, den_w = 0.0;
			for (long int n = 0; n < nsz; n++)
			{
				const double dr = (double)bp_hyb[c].data.data[n].real - (double)bp_stock[c].data.data[n].real;
				const double di = (double)bp_hyb[c].data.data[n].imag - (double)bp_stock[c].data.data[n].imag;
				const double dw = (double)bp_hyb[c].weight.data[n] - (double)bp_stock[c].weight.data[n];
				num_d += dr * dr + di * di;
				den_d += (double)bp_stock[c].data.data[n].real * (double)bp_stock[c].data.data[n].real +
				         (double)bp_stock[c].data.data[n].imag * (double)bp_stock[c].data.data[n].imag;
				num_w += dw * dw;
				den_w += (double)bp_stock[c].weight.data[n] * (double)bp_stock[c].weight.data[n];
			}
			const double rd = std::sqrt(num_d) / std::max(std::sqrt(den_d), 1e-12);
			const double rw = std::sqrt(num_w) / std::max(std::sqrt(den_w), 1e-12);
			INFO("3D->3D class=" << c << " rd=" << rd << " rw=" << rw);
			REQUIRE(rd < FP_REL_TOL);
			REQUIRE(rw < FP_REL_TOL);
		}
	}
}

TEST_CASE("CPU-SA3 CTF::getFftwImage dose-damp LUT parity and cache population", "[cpu_skip_align]")
{
	CTF ctf;
	ctf.setValues(15000., 14200., 35.0, 300.0, 2.7, 0.07, 0.0, 1.0, 0.0, 18.5);

	const int box = 64;
	const RFLOAT angpix = (RFLOAT)1.35;
	MultidimArray<RFLOAT> stock_ctf(box, box / 2 + 1);
	MultidimArray<RFLOAT> lut_ctf(box, box / 2 + 1);
	MultidimArray<RFLOAT> chk_ctf(box, box / 2 + 1);

	{
		ScopedEnvVar sp("RELION_STOCK_PARITY", nullptr);
		ScopedEnvVar prep0("RELION_CPU_SKIP_ALIGN_PREP", "0");
		ctf.getFftwImage(stock_ctf, box, box, angpix, false, false, false, true, false);
	}
	{
		ScopedEnvVar sp("RELION_STOCK_PARITY", nullptr);
		ScopedEnvVar prep1("RELION_CPU_SKIP_ALIGN_PREP", "1");
		ctf.getFftwImage(lut_ctf, box, box, angpix, false, false, false, true, false);
	}
	{
		ScopedEnvVar sp("RELION_STOCK_PARITY", nullptr);
		ScopedEnvVar prep2("RELION_CPU_SKIP_ALIGN_PREP", "2");
		ctf.getFftwImage(chk_ctf, box, box, angpix, false, false, false, true, false);
	}

	REQUIRE(CTF::getDoseDampLutCacheSize() >= 1);
	double max_abs = 0.0;
	for (long int n = 0; n < (long int)MULTIDIM_SIZE(stock_ctf); n++)
	{
		const double d1 = std::fabs((double)lut_ctf.data[n] - (double)stock_ctf.data[n]);
		const double d2 = std::fabs((double)chk_ctf.data[n] - (double)stock_ctf.data[n]);
		max_abs = std::max(max_abs, std::max(d1, d2));
	}
	REQUIRE(max_abs < FP_REL_TOL);
}

TEST_CASE("CPU-SA3 shiftImagePairInFourierTransform and softMaskOutsideMap LUT parity", "[cpu_skip_align]")
{
	std::mt19937 rng(555);
	std::uniform_real_distribution<double> udist(-2.0, 2.0);

	// 2D paired shift parity
	{
		const int sz = 48;
		MultidimArray<Complex> in1(sz, sz / 2 + 1), in2(sz, sz / 2 + 1);
		for (long int n = 0; n < (long int)MULTIDIM_SIZE(in1); n++)
		{
			in1.data[n] = Complex((RFLOAT)udist(rng), (RFLOAT)udist(rng));
			in2.data[n] = Complex((RFLOAT)udist(rng), (RFLOAT)udist(rng));
		}
		MultidimArray<Complex> ref1, ref2, pair1, pair2;
		shiftImageInFourierTransform(in1, ref1, (RFLOAT)sz, (RFLOAT)1.37, (RFLOAT)-2.41);
		shiftImageInFourierTransform(in2, ref2, (RFLOAT)sz, (RFLOAT)1.37, (RFLOAT)-2.41);
		shiftImagePairInFourierTransform(in1, pair1, in2, pair2, (RFLOAT)sz, (RFLOAT)1.37, (RFLOAT)-2.41);

		REQUIRE(std::memcmp(MULTIDIM_ARRAY(ref1), MULTIDIM_ARRAY(pair1), MULTIDIM_SIZE(ref1) * sizeof(Complex)) == 0);
		REQUIRE(std::memcmp(MULTIDIM_ARRAY(ref2), MULTIDIM_ARRAY(pair2), MULTIDIM_SIZE(ref2) * sizeof(Complex)) == 0);
	}

	// 3D paired shift parity
	{
		const int sz = 20;
		MultidimArray<Complex> in1(sz, sz, sz / 2 + 1), in2(sz, sz, sz / 2 + 1);
		for (long int n = 0; n < (long int)MULTIDIM_SIZE(in1); n++)
		{
			in1.data[n] = Complex((RFLOAT)udist(rng), (RFLOAT)udist(rng));
			in2.data[n] = Complex((RFLOAT)udist(rng), (RFLOAT)udist(rng));
		}
		MultidimArray<Complex> ref1, ref2, pair1, pair2;
		shiftImageInFourierTransform(in1, ref1, (RFLOAT)sz, (RFLOAT)0.73, (RFLOAT)-1.19, (RFLOAT)2.05);
		shiftImageInFourierTransform(in2, ref2, (RFLOAT)sz, (RFLOAT)0.73, (RFLOAT)-1.19, (RFLOAT)2.05);
		shiftImagePairInFourierTransform(in1, pair1, in2, pair2, (RFLOAT)sz, (RFLOAT)0.73, (RFLOAT)-1.19, (RFLOAT)2.05);

		REQUIRE(std::memcmp(MULTIDIM_ARRAY(ref1), MULTIDIM_ARRAY(pair1), MULTIDIM_SIZE(ref1) * sizeof(Complex)) == 0);
		REQUIRE(std::memcmp(MULTIDIM_ARRAY(ref2), MULTIDIM_ARRAY(pair2), MULTIDIM_SIZE(ref2) * sizeof(Complex)) == 0);
	}

	// softMaskOutsideMap LUT bit-exact parity (2D with Mnoise and 3D without Mnoise)
	{
		const int sz = 48;
		MultidimArray<RFLOAT> vol_stock(sz, sz), vol_lut(sz, sz), noise(sz, sz);
		for (long int n = 0; n < (long int)MULTIDIM_SIZE(vol_stock); n++)
		{
			vol_stock.data[n] = (RFLOAT)udist(rng);
			noise.data[n] = (RFLOAT)udist(rng);
		}
		vol_lut = vol_stock;
		noise.setXmippOrigin();

		{
			ScopedEnvVar sp("RELION_STOCK_PARITY", nullptr);
			ScopedEnvVar prep0("RELION_CPU_SKIP_ALIGN_PREP", "0");
			softMaskOutsideMap(vol_stock, (RFLOAT)16.0, (RFLOAT)5.0, &noise);
		}
		{
			ScopedEnvVar sp("RELION_STOCK_PARITY", nullptr);
			ScopedEnvVar prep1("RELION_CPU_SKIP_ALIGN_PREP", "1");
			softMaskOutsideMap(vol_lut, (RFLOAT)16.0, (RFLOAT)5.0, &noise);
		}
		REQUIRE(std::memcmp(MULTIDIM_ARRAY(vol_stock), MULTIDIM_ARRAY(vol_lut), MULTIDIM_SIZE(vol_stock) * sizeof(RFLOAT)) == 0);
	}
	{
		const int sz = 24;
		MultidimArray<RFLOAT> vol_stock(sz, sz, sz), vol_lut(sz, sz, sz);
		for (long int n = 0; n < (long int)MULTIDIM_SIZE(vol_stock); n++)
			vol_stock.data[n] = (RFLOAT)udist(rng);
		vol_lut = vol_stock;

		{
			ScopedEnvVar sp("RELION_STOCK_PARITY", nullptr);
			ScopedEnvVar prep0("RELION_CPU_SKIP_ALIGN_PREP", "0");
			softMaskOutsideMap(vol_stock, (RFLOAT)7.5, (RFLOAT)3.0, nullptr);
		}
		{
			ScopedEnvVar sp("RELION_STOCK_PARITY", nullptr);
			ScopedEnvVar prep1("RELION_CPU_SKIP_ALIGN_PREP", "1");
			softMaskOutsideMap(vol_lut, (RFLOAT)7.5, (RFLOAT)3.0, nullptr);
		}
		REQUIRE(std::memcmp(MULTIDIM_ARRAY(vol_stock), MULTIDIM_ARRAY(vol_lut), MULTIDIM_SIZE(vol_stock) * sizeof(RFLOAT)) == 0);
	}
}
