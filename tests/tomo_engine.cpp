// SPDX-License-Identifier: GPL-2.0-or-later
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
// STA / Cryo-ET unit tests: Jaz FFTW plan cache & 3D MT FFT, separable 1D shiftStack,
// separable Catmull-Rom cubicXYGradAndValue, cached cropCircle radial mask,
// GPMotionModel suffix-sum + Eigen GEMM, Spline2DDeformationModel twist-derivative fix,
// PowerSpectrum::fromFftwHalf UB fix, and RelionJob default job.star Stock 5.1.1 hygiene.
#include <catch2/catch.hpp>

#include "src/jaz/image/buffered_image.h"
#include "src/jaz/image/interpolation.h"
#include "src/jaz/image/power_spectrum.h"
#include "src/jaz/image/stack_helper.h"
#include "src/jaz/math/Gaussian_process.h"
#include "src/jaz/math/Zernike_helper.h"
#include "src/jaz/math/fft.h"
#include "src/jaz/optimization/lbfgs.h"
#include "src/jaz/cuda/tomo_align_gpu.h"
#include "src/jaz/tomography/extraction.h"
#include "src/jaz/tomography/motion/modular_alignment/GP_motion_model.h"
#include "src/jaz/tomography/motion/modular_alignment/spline_2D_deformation_model.h"
#include "src/jaz/tomography/particle_set.h"
#include "src/jaz/tomography/tomo_mpi_balance.h"
#include "src/jaz/tomography/tomogram.h"
#include "src/pipeline_jobs.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <random>
#include <set>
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

	template <typename T>
	double maxComplexAbsDiff(const BufferedImage<tComplex<T>>& a, const BufferedImage<tComplex<T>>& b)
	{
		REQUIRE(a.xdim == b.xdim);
		REQUIRE(a.ydim == b.ydim);
		REQUIRE(a.zdim == b.zdim);
		double maxDiff = 0.0;
		const size_t n = a.getSize();
		for (size_t i = 0; i < n; i++)
		{
			const double dr = std::abs(static_cast<double>(a[i].real) - static_cast<double>(b[i].real));
			const double di = std::abs(static_cast<double>(a[i].imag) - static_cast<double>(b[i].imag));
			maxDiff = std::max(maxDiff, std::max(dr, di));
		}
		return maxDiff;
	}

	template <typename T>
	double maxRealAbsDiff(const BufferedImage<T>& a, const BufferedImage<T>& b)
	{
		REQUIRE(a.xdim == b.xdim);
		REQUIRE(a.ydim == b.ydim);
		REQUIRE(a.zdim == b.zdim);
		double maxDiff = 0.0;
		const size_t n = a.getSize();
		for (size_t i = 0; i < n; i++)
		{
			const double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
			if (d > maxDiff) maxDiff = d;
		}
		return maxDiff;
	}

	bool isStockUseGpuJob(int job_type)
	{
		return job_type == PROC_AUTOPICK ||
		       job_type == PROC_2DCLASS ||
		       job_type == PROC_INIMODEL ||
		       job_type == PROC_3DCLASS ||
		       job_type == PROC_3DAUTO ||
		       job_type == PROC_MULTIBODY;
	}

	bool isStockGpuIdsJob(int job_type)
	{
		return job_type == PROC_MOTIONCORR ||
		       job_type == PROC_AUTOPICK ||
		       job_type == PROC_2DCLASS ||
		       job_type == PROC_INIMODEL ||
		       job_type == PROC_3DCLASS ||
		       job_type == PROC_3DAUTO ||
		       job_type == PROC_MULTIBODY ||
		       job_type == PROC_TOMO_ALIGN_TILTSERIES ||
		       job_type == PROC_TOMO_DENOISE_TOMOGRAM;
	}

	bool isNonStockThreadsJob(int job_type)
	{
		return job_type == PROC_CTFFIND ||
		       job_type == PROC_EXTRACT ||
		       job_type == PROC_SUBTRACT ||
		       job_type == PROC_POST ||
		       job_type == PROC_RESMAP;
	}

	bool isForbiddenDefaultJobStarKey(int job_type, const std::string& key)
	{
		if (key == "do_auto_scratch") return true;
		if (key.find("neon_") != std::string::npos) return true;
		if (key == "do_own_motioncor_gpu" || key == "own_motioncor_gpu_ids") return true;
		if (job_type == PROC_CTFFIND && (key == "do_tilt_search" || key == "do_thickness" || key.compare(0, 10, "thickness_") == 0)) return true;
		if (key == "use_gpu" && !isStockUseGpuJob(job_type)) return true;
		if (key == "gpu_ids" && !isStockGpuIdsJob(job_type)) return true;
		if (key == "nr_threads" && isNonStockThreadsJob(job_type)) return true;
		return false;
	}
}

TEST_CASE("STA Jaz FFTW plan cache & 3D multi-threaded FFT parity and round-trip", "[tomo][fft]")
{
	SECTION("2D double forward/inverse parity and round-trip")
	{
		const int w = 32, h = 24;
		BufferedImage<double> src(w, h);
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			src(x, y) = std::sin(0.31 * x + 0.19 * y) + 0.45 * std::cos(0.23 * y - 0.11 * x) + 0.02 * (x - y);
		}

		BufferedImage<dComplex> fsCached, fsCached2D, fsRef;
		BufferedImage<double> backCached, backCached2D, backRef;

		FFT::DoublePlan planRef(w, h);
		FFT::FourierTransform(src, fsRef, planRef, FFT::Both);
		FFT::inverseFourierTransform(fsRef, backRef, planRef, FFT::Both, true);

		FFT::FourierTransform(src, fsCached, FFT::Both, 1);
		BufferedImage<dComplex> fsSnapshot = fsCached;
		FFT::inverseFourierTransform(fsCached, backCached, FFT::Both, true, 1);

		FFT::FourierTransform2D_cached(src, fsCached2D, FFT::Both);
		FFT::inverseFourierTransform2D_cached(fsCached2D, backCached2D, FFT::Both, true);

		REQUIRE(maxComplexAbsDiff(fsCached, fsRef) < 1e-12);
		REQUIRE(maxComplexAbsDiff(fsCached2D, fsRef) < 1e-12);
		REQUIRE(maxComplexAbsDiff(fsCached, fsSnapshot) == 0.0); // preserveInput=true
		REQUIRE(maxRealAbsDiff(backCached, src) < 1e-12);
		REQUIRE(maxRealAbsDiff(backCached2D, src) < 1e-12);
		REQUIRE(maxRealAbsDiff(backCached, backRef) < 1e-12);
	}

	SECTION("2D float forward/inverse parity and round-trip")
	{
		const int w = 32, h = 24;
		BufferedImage<float> src(w, h);
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			src(x, y) = static_cast<float>(std::sin(0.29 * x - 0.17 * y) + 0.6 * std::cos(0.13 * x + 0.37 * y));
		}

		BufferedImage<fComplex> fsCached, fsCached2D, fsRef;
		BufferedImage<float> backCached, backCached2D, backRef;

		FFT::FloatPlan planRef(w, h);
		FFT::FourierTransform(src, fsRef, planRef, FFT::FwdOnly);
		FFT::inverseFourierTransform(fsRef, backRef, planRef, FFT::FwdOnly, true);

		FFT::FourierTransform(src, fsCached, FFT::FwdOnly, 1);
		FFT::inverseFourierTransform(fsCached, backCached, FFT::FwdOnly, true, 1);

		FFT::FourierTransform2D_cached(src, fsCached2D, FFT::FwdOnly);
		FFT::inverseFourierTransform2D_cached(fsCached2D, backCached2D, FFT::FwdOnly, true);

		REQUIRE(maxComplexAbsDiff(fsCached, fsRef) < 1e-5);
		REQUIRE(maxComplexAbsDiff(fsCached2D, fsRef) < 1e-5);
		REQUIRE(maxRealAbsDiff(backCached, src) < 1e-5);
		REQUIRE(maxRealAbsDiff(backCached2D, src) < 1e-5);
		REQUIRE(maxRealAbsDiff(backCached, backRef) < 1e-5);
	}

	SECTION("3D double multi-threaded FFT (num_threads=4) parity and round-trip")
	{
		const int w = 24, h = 20, d = 16;
		BufferedImage<double> src(w, h, d);
		for (int z = 0; z < d; z++)
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			src(x, y, z) = std::sin(0.27 * x + 0.19 * y - 0.33 * z) +
			               0.5 * std::cos(0.14 * x - 0.29 * y + 0.21 * z);
		}

		BufferedImage<dComplex> fsRef, fsMt1, fsMt2;
		BufferedImage<double> backRef, backMt;

		FFT::DoublePlan planRef(w, h, d);
		FFT::FourierTransform(src, fsRef, planRef, FFT::FwdOnly);
		FFT::inverseFourierTransform(fsRef, backRef, planRef, FFT::FwdOnly, true);

		// First call populates L1/L2 cache; second call exercises cached plan reuse
		FFT::FourierTransform(src, fsMt1, FFT::FwdOnly, 4);
		FFT::FourierTransform(src, fsMt2, FFT::FwdOnly, 4);
		BufferedImage<dComplex> fsSnapshot = fsMt1;
		FFT::inverseFourierTransform(fsMt1, backMt, FFT::FwdOnly, true, 4);

		REQUIRE(maxComplexAbsDiff(fsMt1, fsRef) < 1e-12);
		REQUIRE(maxComplexAbsDiff(fsMt2, fsRef) < 1e-12);
		REQUIRE(maxComplexAbsDiff(fsMt1, fsSnapshot) == 0.0);
		REQUIRE(maxRealAbsDiff(backMt, src) < 1e-12);
		REQUIRE(maxRealAbsDiff(backMt, backRef) < 1e-12);
	}

	SECTION("3D float multi-threaded FFT (num_threads=4) parity and round-trip")
	{
		const int w = 24, h = 20, d = 16;
		BufferedImage<float> src(w, h, d);
		for (int z = 0; z < d; z++)
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			src(x, y, z) = static_cast<float>(
				std::cos(0.31 * x - 0.22 * y + 0.17 * z) -
				0.4 * std::sin(0.15 * x + 0.25 * y + 0.35 * z));
		}

		BufferedImage<fComplex> fsRef, fsMt1, fsMt2;
		BufferedImage<float> backRef, backMt;

		FFT::FloatPlan planRef(w, h, d);
		FFT::FourierTransform(src, fsRef, planRef, FFT::Both);
		FFT::inverseFourierTransform(fsRef, backRef, planRef, FFT::Both, true);

		FFT::FourierTransform(src, fsMt1, FFT::Both, 4);
		FFT::FourierTransform(src, fsMt2, FFT::Both, 4);
		FFT::inverseFourierTransform(fsMt1, backMt, FFT::Both, true, 4);

		REQUIRE(maxComplexAbsDiff(fsMt1, fsRef) < 1e-5);
		REQUIRE(maxComplexAbsDiff(fsMt2, fsRef) < 1e-5);
		REQUIRE(maxRealAbsDiff(backMt, src) < 1e-5);
		REQUIRE(maxRealAbsDiff(backMt, backRef) < 1e-5);
	}
}

TEST_CASE("STA NewStackHelper::shiftStack separable 1D phase shift (out-of-place & in-place aliased)", "[tomo][shift]")
{
	const int w = 32;
	const int wh = w / 2 + 1;
	const int h = 28;
	const int fc = 5;

	std::vector<gravis::d2Vector> pos = {
		{ 14.37, 15.82 },
		{ 17.15, 11.44 },
		{ 12.01, 16.93 },
		{ 18.73, 13.26 },
		{ 15.50, 14.00 }
	};

	auto testShiftForPrecision = [&](bool centered)
	{
		// Float stack
		BufferedImage<fComplex> inF(wh, h, fc), outF(wh, h, fc), refF(wh, h, fc);
		// Double stack
		BufferedImage<dComplex> inD(wh, h, fc), outD(wh, h, fc), refD(wh, h, fc);

		for (int f = 0; f < fc; f++)
		{
			const double tx = centered ? pos[f].x - w / 2 : pos[f].x;
			const double ty = centered ? pos[f].y - h / 2 : pos[f].y;
			const double mx = 2.0 * PI * tx / static_cast<double>(w);
			const double my = 2.0 * PI * ty / static_cast<double>(h);

			for (int y = 0; y < h; y++)
			{
				const double yy = (y < h / 2) ? static_cast<double>(y) : static_cast<double>(y - h);
				for (int x = 0; x < wh; x++)
				{
					const double vr = std::sin(0.41 * x + 0.23 * y + 0.7 * f);
					const double vi = std::cos(0.19 * x - 0.37 * y + 0.5 * f);
					inF(x, y, f) = fComplex(static_cast<float>(vr), static_cast<float>(vi));
					inD(x, y, f) = dComplex(vr, vi);

					const double phi = mx * static_cast<double>(x) + my * yy;
					const dComplex zD(std::cos(phi), std::sin(phi));
					const fComplex zF(static_cast<float>(zD.real), static_cast<float>(zD.imag));
					refF(x, y, f) = zF * inF(x, y, f);
					refD(x, y, f) = zD * inD(x, y, f);
				}
			}
		}

		// Out-of-place
		NewStackHelper::shiftStack(inF, pos, outF, centered, 2);
		NewStackHelper::shiftStack(inD, pos, outD, centered, 2);
		REQUIRE(maxComplexAbsDiff(outF, refF) < 1e-5);
		REQUIRE(maxComplexAbsDiff(outD, refD) < 1e-12);

		// In-place aliased (stack == stackOut)
		BufferedImage<fComplex> inplaceF = inF;
		BufferedImage<dComplex> inplaceD = inD;
		NewStackHelper::shiftStack(inplaceF, pos, inplaceF, centered, 2);
		NewStackHelper::shiftStack(inplaceD, pos, inplaceD, centered, 2);
		REQUIRE(maxComplexAbsDiff(inplaceF, refF) < 1e-5);
		REQUIRE(maxComplexAbsDiff(inplaceD, refD) < 1e-12);
	};

	SECTION("centered = true") { testShiftForPrecision(true); }
	SECTION("centered = false") { testShiftForPrecision(false); }
}

TEST_CASE("STA Interpolation::cubicXYGradAndValue_raw & _clip exact polynomial and Catmull-Rom parity", "[tomo][interpolation]")
{
	SECTION("Exact reproduction of biquadratic polynomial values and partial derivatives to < 1e-12")
	{
		// Catmull-Rom uses central-difference tangents (f(i+1)-f(i-1))/2, which are exact for
		// every polynomial of degree <= 2 in each variable (biquadratic).
		auto polyVal = [](double x, double y) -> double {
			return 1.3 - 0.7 * x + 0.4 * y + 0.25 * x * x - 0.35 * x * y + 0.18 * y * y
			       + 0.04 * x * x * y - 0.03 * x * y * y + 0.01 * x * x * y * y;
		};
		auto polyDx = [](double x, double y) -> double {
			return -0.7 + 0.50 * x - 0.35 * y + 0.08 * x * y - 0.03 * y * y + 0.02 * x * y * y;
		};
		auto polyDy = [](double x, double y) -> double {
			return 0.4 - 0.35 * x + 0.36 * y + 0.04 * x * x - 0.06 * x * y + 0.02 * x * x * y;
		};

		const int w = 16, h = 16;
		BufferedImage<double> img(w, h);
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			img(x, y) = polyVal(static_cast<double>(x), static_cast<double>(y));
		}

		const std::vector<gravis::d2Vector> pts = {
			{ 4.27, 6.83 },
			{ 7.50, 5.10 },
			{ 10.91, 9.04 },
			{ 3.00, 11.42 },
			{ 8.63, 3.19 }
		};

		for (const auto& pt : pts)
		{
			const double expVal = polyVal(pt.x, pt.y);
			const double expDx = polyDx(pt.x, pt.y);
			const double expDy = polyDy(pt.x, pt.y);

			const gravis::t3Vector<double> raw = Interpolation::cubicXYGradAndValue_raw(img, pt.x, pt.y);
			const gravis::t3Vector<double> clip = Interpolation::cubicXYGradAndValue_clip(img, pt.x, pt.y);

			REQUIRE(std::abs(raw.z - expVal) < 1e-12);
			REQUIRE(std::abs(raw.x - expDx) < 1e-12);
			REQUIRE(std::abs(raw.y - expDy) < 1e-12);

			REQUIRE(std::abs(clip.z - expVal) < 1e-12);
			REQUIRE(std::abs(clip.x - expDx) < 1e-12);
			REQUIRE(std::abs(clip.y - expDy) < 1e-12);
		}
	}

	SECTION("Cubic + smooth non-polynomial exact parity against matrix Catmull-Rom & boundary clipping")
	{
		const int w = 16, h = 16;
		BufferedImage<double> img(w, h);
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			const double xd = static_cast<double>(x);
			const double yd = static_cast<double>(y);
			img(x, y) = 0.02 * xd * xd * xd - 0.015 * yd * yd * yd + 0.05 * xd * xd * yd
			            + std::sin(0.4 * xd + 0.3 * yd);
		}

		const std::vector<gravis::d2Vector> interiorPts = {
			{ 3.17, 4.82 },
			{ 6.41, 10.29 },
			{ 11.75, 7.63 }
		};
		for (const auto& pt : interiorPts)
		{
			const double refVal = Interpolation::cubicXY_clip(img, pt.x, pt.y);
			const gravis::t2Vector<double> refGrad = Interpolation::cubicXYGrad_clip(img, pt.x, pt.y);

			const gravis::t3Vector<double> raw = Interpolation::cubicXYGradAndValue_raw(img, pt.x, pt.y);
			const gravis::t3Vector<double> clip = Interpolation::cubicXYGradAndValue_clip(img, pt.x, pt.y);

			REQUIRE(std::abs(raw.z - refVal) < 1e-12);
			REQUIRE(std::abs(raw.x - refGrad.x) < 1e-12);
			REQUIRE(std::abs(raw.y - refGrad.y) < 1e-12);

			REQUIRE(std::abs(clip.z - refVal) < 1e-12);
			REQUIRE(std::abs(clip.x - refGrad.x) < 1e-12);
			REQUIRE(std::abs(clip.y - refGrad.y) < 1e-12);
		}

		// Boundary / out-of-bounds clamped coordinates for _clip
		const std::vector<gravis::d2Vector> edgePts = {
			{ -0.4, 0.2 },
			{ 0.35, 14.85 },
			{ 15.2, 14.9 }
		};
		for (const auto& pt : edgePts)
		{
			const double refVal = Interpolation::cubicXY_clip(img, pt.x, pt.y);
			const gravis::t2Vector<double> refGrad = Interpolation::cubicXYGrad_clip(img, pt.x, pt.y);
			const gravis::t3Vector<double> clip = Interpolation::cubicXYGradAndValue_clip(img, pt.x, pt.y);

			REQUIRE(std::abs(clip.z - refVal) < 1e-12);
			REQUIRE(std::abs(clip.x - refGrad.x) < 1e-12);
			REQUIRE(std::abs(clip.y - refGrad.y) < 1e-12);
		}
	}
}

TEST_CASE("STA TomoExtraction::cropCircle cached radial mask & 5px cosine falloff", "[tomo][extraction]")
{
	const int w = 48, h = 48, fc = 4;
	const double boundary = 2.0;
	const double falloff = static_cast<double>(EDGE_FALLOFF); // 5px
	const double mx = w / 2;
	const double my = h / 2;
	const double crop_rad = mx - boundary;

	BufferedImage<double> stackD(w, h, fc);
	BufferedImage<float> stackF(w, h, fc);
	for (int f = 0; f < fc; f++)
	for (int y = 0; y < h; y++)
	for (int x = 0; x < w; x++)
	{
		const double val = 10.0 * (f + 1) + std::sin(0.25 * x + 0.15 * y) + 0.3 * std::cos(0.2 * y - 0.1 * x);
		stackD(x, y, f) = val;
		stackF(x, y, f) = static_cast<float>(val);
	}

	// Reference outside-mean subtraction + 5px cosine falloff
	BufferedImage<double> refD(w, h, fc);
	BufferedImage<float> refF(w, h, fc);
	for (int f = 0; f < fc; f++)
	{
		double sumOutD = 0.0, sumOutF = 0.0, countOut = 0.0;
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			const double r = std::sqrt((x - mx) * (x - mx) + (y - my) * (y - my));
			if (r > crop_rad)
			{
				sumOutD += stackD(x, y, f);
				sumOutF += stackF(x, y, f);
				countOut += 1.0;
			}
		}
		const double meanOutD = sumOutD / countOut;
		const double meanOutF = sumOutF / countOut;

		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			const double r = std::sqrt((x - mx) * (x - mx) + (y - my) * (y - my));
			double c = 0.0;
			if (r < crop_rad - falloff) c = 1.0;
			else if (r < crop_rad) c = 0.5 - 0.5 * std::cos(PI * (crop_rad - r) / falloff);
			else c = 0.0;

			refD(x, y, f) = c * (stackD(x, y, f) - meanOutD);
			refF(x, y, f) = static_cast<float>(c * (stackF(x, y, f) - meanOutF));
		}
	}

	// Run twice to exercise both mask cache population and cache hit
	BufferedImage<double> stackD2 = stackD;
	TomoExtraction::cropCircle(stackD, boundary, falloff, 2);
	TomoExtraction::cropCircle(stackD2, boundary, falloff, 2);
	TomoExtraction::cropCircle(stackF, boundary, falloff, 2);

	REQUIRE(maxRealAbsDiff(stackD, refD) < 1e-12);
	REQUIRE(maxRealAbsDiff(stackD2, refD) < 1e-12);
	REQUIRE(maxRealAbsDiff(stackF, refF) < 1e-5);

	// Pixels strictly outside crop_rad must be exactly zero
	for (int f = 0; f < fc; f++)
	for (int y = 0; y < h; y++)
	for (int x = 0; x < w; x++)
	{
		const double r = std::sqrt((x - mx) * (x - mx) + (y - my) * (y - my));
		if (r >= crop_rad)
		{
			REQUIRE(stackD(x, y, f) == 0.0);
			REQUIRE(stackF(x, y, f) == 0.0f);
		}
	}

	// Constant-valued stack must zero out completely via outside-mean subtraction
	BufferedImage<double> constantStack(w, h, 2);
	constantStack.fill(42.5);
	TomoExtraction::cropCircle(constantStack, 0.0, falloff, 2);
	for (size_t i = 0; i < constantStack.getSize(); i++)
	{
		REQUIRE(std::abs(constantStack[i]) < 1e-12);
	}
}

TEST_CASE("STA GPMotionModel suffix-sum and Eigen GEMM parity against naive O(fc^2 * bc) reference", "[tomo][motion][gp]")
{
	const int pc = 12;
	const int bcTarget = 5;
	const int fc = 9;
	const int nm = fc - 1;
	const int cols = 3 * nm;

	// Build minimal in-memory ParticleSet and Tomogram (zero external files)
	ParticleSet pset;
	pset.optTable.addObject();
	pset.optTable.setValue(EMDL_TOMO_TILT_SERIES_PIXEL_SIZE, 2.0);

	std::vector<ParticleIndex> partIndices;
	partIndices.reserve(pc);
	for (int p = 0; p < pc; p++)
	{
		pset.partTable.addObject();
		pset.partTable.setValue(EMDL_IMAGE_OPTICS_GROUP, 1);
		// Well-separated 3D particle positions so covariance matrix has full rank >= 5
		const double px = (p % 4) * 120.0 - 180.0;
		const double py = ((p / 4) % 3) * 140.0 - 140.0;
		const double pz = (p % 3) * 90.0 - 90.0 + 17.0 * p;
		pset.partTable.setValue(EMDL_IMAGE_CENT_COORD_X_ANGST, px);
		pset.partTable.setValue(EMDL_IMAGE_CENT_COORD_Y_ANGST, py);
		pset.partTable.setValue(EMDL_IMAGE_CENT_COORD_Z_ANGST, pz);
		partIndices.emplace_back(p);
	}

	Tomogram tomo;
	tomo.optics.pixelSize = 2.0;
	tomo.fractionalDose = 3.0;
	tomo.centre = gravis::d3Vector(100.0, 100.0, 50.0);

	GPMotionModel::Parameters gpParams;
	gpParams.sig_vel = 1.0;
	gpParams.sig_div = 500.0;
	gpParams.params_scaled_by_dose = false;
	gpParams.sqExpKernel = false;
	gpParams.maxEDs = bcTarget;

	GPMotionModel model(pset, partIndices, tomo, gpParams, false);
	REQUIRE(model.pc == pc);
	REQUIRE(model.bc == bcTarget);

	const int bc = model.bc;
	const int totalParams = 3 * nm * bc;

	std::mt19937 rng(20260505);
	std::uniform_real_distribution<double> dist(-2.0, 2.0);

	// 1) Verify updateDataTermGradient and accumulateAllDataTermGradients vs naive O(fc^2 * bc)
	std::vector<std::vector<gravis::d3Vector>> dC_dPos(pc, std::vector<gravis::d3Vector>(fc));
	for (int p = 0; p < pc; p++)
	for (int f = 0; f < fc; f++)
	{
		dC_dPos[p][f] = gravis::d3Vector(dist(rng), dist(rng), dist(rng));
	}

	// Non-zero baseline to verify accumulation (+=) rather than overwrite
	std::vector<double> baseTarget(totalParams);
	for (int i = 0; i < totalParams; i++) baseTarget[i] = dist(rng);

	// Naive O(fc^2 * bc) reference
	std::vector<double> refGrad = baseTarget;
	for (int p = 0; p < pc; p++)
	{
		for (int m = 0; m < nm; m++)
		{
			for (int b = 0; b < bc; b++)
			{
				gravis::d3Vector acc(0.0, 0.0, 0.0);
				const double def = model.deformationBasis[p * bc + b];
				for (int f = m + 1; f < fc; f++)
				{
					acc += def * dC_dPos[p][f];
				}
				const int i0 = 3 * (m * bc + b);
				refGrad[i0    ] += acc.x;
				refGrad[i0 + 1] += acc.y;
				refGrad[i0 + 2] += acc.z;
			}
		}
	}

	// Per-particle suffix-sum updateDataTermGradient
	std::vector<double> gotSuffixGrad = baseTarget;
	for (int p = 0; p < pc; p++)
	{
		model.updateDataTermGradient(dC_dPos[p].data(), p, fc, gotSuffixGrad.data());
	}
	for (int i = 0; i < totalParams; i++)
	{
		REQUIRE(std::abs(gotSuffixGrad[i] - refGrad[i]) < 1e-11);
	}

	// Batched Eigen GEMM accumulateAllDataTermGradients (1 thread & 4 threads)
	std::vector<double> suffixAll(static_cast<size_t>(pc) * cols, 0.0);
	for (int p = 0; p < pc; p++)
	{
		gravis::d3Vector acc(0.0, 0.0, 0.0);
		for (int m = nm - 1; m >= 0; m--)
		{
			acc += dC_dPos[p][m + 1];
			double* dst = suffixAll.data() + static_cast<size_t>(p) * cols + 3 * m;
			dst[0] = acc.x;
			dst[1] = acc.y;
			dst[2] = acc.z;
		}
	}

	std::vector<double> gScratch;
	for (int nthr : {1, 4})
	{
		std::vector<double> gotGemmGrad = baseTarget;
		model.accumulateAllDataTermGradients(suffixAll.data(), fc, gotGemmGrad.data(), gScratch, nthr);
		for (int i = 0; i < totalParams; i++)
		{
			REQUIRE(std::abs(gotGemmGrad[i] - refGrad[i]) < 1e-11);
		}
	}

	// 2) Verify computeAllPositions (Eigen GEMM) vs scalar updatePosition reference
	std::vector<double> x_mot(totalParams);
	for (int i = 0; i < totalParams; i++) x_mot[i] = dist(rng);

	std::vector<double> refDelta(static_cast<size_t>(pc) * cols, 0.0);
	for (int p = 0; p < pc; p++)
	{
		for (int m = 0; m < nm; m++)
		{
			gravis::d3Vector pos(0.0, 0.0, 0.0);
			model.updatePosition(x_mot.data() + 3 * m * bc, p, pos);
			double* dst = refDelta.data() + static_cast<size_t>(p) * cols + 3 * m;
			dst[0] = pos.x;
			dst[1] = pos.y;
			dst[2] = pos.z;
		}
	}

	std::vector<double> xScratch;
	for (int nthr : {1, 4})
	{
		std::vector<double> gotDelta(static_cast<size_t>(pc) * cols, 0.0);
		model.computeAllPositions(x_mot.data(), fc, gotDelta.data(), xScratch, nthr);
		for (size_t i = 0; i < refDelta.size(); i++)
		{
			REQUIRE(std::abs(gotDelta[i] - refDelta[i]) < 1e-11);
		}
	}
}

TEST_CASE("STA Spline2DDeformationModel analytical gradient vs central finite differences (including all 4 corner twists)", "[tomo][spline][twist]")
{
	Deformation2D::Parameters defParams;
	defParams.grid_width = 4;
	defParams.grid_height = 4;

	const gravis::i2Vector imageSize(300, 240);
	Spline2DDeformationModel model(defParams, imageSize);
	const int nParams = model.getParameterCount();
	REQUIRE(nParams == 8 * 4 * 4);

	std::mt19937 rng(987654321);
	std::uniform_real_distribution<double> dist(-1.5, 1.5);
	std::vector<double> params(nParams);
	for (int i = 0; i < nParams; i++)
	{
		double v = dist(rng);
		if (std::abs(v) < 0.2) v = (v >= 0.0 ? 0.5 : -0.5);
		params[i] = v;
	}

	// Asymmetric interior points (x != y, not on cell edges or diagonals) so all 4
	// cell-corner twist weights (vx[2]*vy[2], vx[3]*vy[2], vx[2]*vy[3], vx[3]*vy[3])
	// are distinct and non-zero.
	const std::vector<gravis::d2Vector> testPoints = {
		{ 127.0, 136.8 }, // cell (1,1), frc=(0.27, 0.71)
		{ 31.0,  212.0 }, // cell (0,2), frc=(0.31, 0.65)
		{ 268.0, 19.2  }  // cell (2,0), frc=(0.68, 0.24)
	};
	const gravis::d2Vector g0(1.37, -0.89);
	const double h = 1e-6;

	for (const auto& pl : testPoints)
	{
		std::vector<double> grad(nParams, 0.0);
		model.updateDataTermGradient(pl, g0, params.data(), grad.data());

		std::vector<double> pWork = params;
		for (int k = 0; k < nParams; k++)
		{
			const double orig = pWork[k];
			pWork[k] = orig + h;
			const double fPlus = g0.dot(model.computeShift(pl, pWork.data()));
			pWork[k] = orig - h;
			const double fMinus = g0.dot(model.computeShift(pl, pWork.data()));
			pWork[k] = orig;

			const double fd = (fPlus - fMinus) / (2.0 * h);
			INFO("pl=(" << pl.x << "," << pl.y << ") k=" << k << " grad=" << grad[k] << " fd=" << fd);
			REQUIRE(std::abs(grad[k] - fd) < 1e-7);
		}

		// Explicitly confirm all 4 corners of the active cell have non-zero twist derivatives
		const int cx = static_cast<int>(pl.x / model.gridSpacing.x);
		const int cy = static_cast<int>(pl.y / model.gridSpacing.y);
		const RawImage<Spline2DDeformationModel::DataPoint> gradView(
			model.gridSize.x, model.gridSize.y, 2,
			reinterpret_cast<Spline2DDeformationModel::DataPoint*>(grad.data()));

		for (int dim = 0; dim < 2; dim++)
		{
			REQUIRE(std::abs(gradView(cx,     cy,     dim).twist) > 1e-3);
			REQUIRE(std::abs(gradView(cx + 1, cy,     dim).twist) > 1e-3);
			REQUIRE(std::abs(gradView(cx,     cy + 1, dim).twist) > 1e-3);
			REQUIRE(std::abs(gradView(cx + 1, cy + 1, dim).twist) > 1e-3);
		}

		// Also verify spatial derivatives from computeShiftAndGradient vs finite differences
		gravis::d2Vector def, def_x, def_y;
		model.computeShiftAndGradient(pl, params.data(), def, def_x, def_y);
		const gravis::d2Vector sXp = model.computeShift(gravis::d2Vector(pl.x + h, pl.y), params.data());
		const gravis::d2Vector sXm = model.computeShift(gravis::d2Vector(pl.x - h, pl.y), params.data());
		const gravis::d2Vector sYp = model.computeShift(gravis::d2Vector(pl.x, pl.y + h), params.data());
		const gravis::d2Vector sYm = model.computeShift(gravis::d2Vector(pl.x, pl.y - h), params.data());
		const gravis::d2Vector fdX = (sXp - sXm) / (2.0 * h);
		const gravis::d2Vector fdY = (sYp - sYm) / (2.0 * h);

		REQUIRE(std::abs(def_x.x - fdX.x) < 1e-7);
		REQUIRE(std::abs(def_x.y - fdX.y) < 1e-7);
		REQUIRE(std::abs(def_y.x - fdY.x) < 1e-7);
		REQUIRE(std::abs(def_y.y - fdY.y) < 1e-7);
	}
}

TEST_CASE("STA PowerSpectrum::fromFftwHalf valid dimensions and radial symmetry", "[tomo][powspec]")
{
	SECTION("Exact radial profile recovery on square and rectangular half-FFT grids")
	{
		for (auto dims : std::vector<std::pair<int, int>>{{32, 32}, {32, 24}})
		{
			const int w = dims.first;
			const int h = dims.second;
			const int wh = w / 2 + 1;

			BufferedImage<dComplex> halfD(wh, h);
			BufferedImage<fComplex> halfF(wh, h);
			std::vector<int> binCounts(wh, 0);

			for (int yi = 0; yi < h; yi++)
			for (int xi = 0; xi < wh; xi++)
			{
				const double xd = static_cast<double>(xi);
				const double yd = (yi < h / 2.0 ? yi : yi - h) * (w / static_cast<double>(h));
				const double rd = std::sqrt(xd * xd + yd * yd);
				const int r = static_cast<int>(rd + 0.5);
				const double power = 1.0 + 2.5 * r;
				const double amp = std::sqrt(power);
				const double phase = 0.37 * xi - 0.51 * yi;
				halfD(xi, yi) = dComplex(amp * std::cos(phase), amp * std::sin(phase));
				halfF(xi, yi) = fComplex(static_cast<float>(halfD(xi, yi).real),
				                         static_cast<float>(halfD(xi, yi).imag));
				if (r < wh) binCounts[r]++;
			}

			const std::vector<double> psD = PowerSpectrum::fromFftwHalf(halfD);
			const std::vector<double> psF = PowerSpectrum::fromFftwHalf(halfF);

			REQUIRE(psD.size() == static_cast<size_t>(wh));
			REQUIRE(psF.size() == static_cast<size_t>(wh));

			for (int r = 0; r < wh; r++)
			{
				REQUIRE(std::isfinite(psD[r]));
				REQUIRE(std::isfinite(psF[r]));
				REQUIRE(psD[r] >= 0.0);
				if (binCounts[r] > 0)
				{
					const double expected = 1.0 + 2.5 * r;
					REQUIRE(std::abs(psD[r] - expected) < 1e-10);
					REQUIRE(std::abs(psF[r] - expected) < 1e-4);
				}
			}
		}
	}

	SECTION("Radial symmetry invariance under 90-degree rotation of real 2D Gaussian")
	{
		const int n = 32;
		BufferedImage<double> imgA(n, n), imgB(n, n);
		for (int y = 0; y < n; y++)
		for (int x = 0; x < n; x++)
		{
			const double dx = x - n / 2.0;
			const double dy = y - n / 2.0;
			const double g = std::exp(-(dx * dx + dy * dy) / 24.0);
			imgA(x, y) = g;
			imgB(y, n - 1 - x) = g; // 90-degree rotated copy
		}

		BufferedImage<dComplex> fsA, fsB;
		FFT::FourierTransform(imgA, fsA, FFT::Both);
		FFT::FourierTransform(imgB, fsB, FFT::Both);

		const std::vector<double> psA = PowerSpectrum::fromFftwHalf(fsA);
		const std::vector<double> psB = PowerSpectrum::fromFftwHalf(fsB);

		REQUIRE(psA.size() == static_cast<size_t>(n / 2 + 1));
		REQUIRE(psA[0] > psA[2]);
		REQUIRE(psA[2] > psA[5]);
		for (size_t r = 0; r < psA.size(); r++)
		{
			REQUIRE(std::abs(psA[r] - psB[r]) < 1e-12);
		}
	}
}

TEST_CASE("RelionJob default job.star Stock RELION 5.1.1 hygiene across all Tomo & SPA job types", "[tomo][pipeline][jobstar]")
{
	struct JobConfig
	{
		int type;
		bool is_tomo;
		const char* name;
	};

	const std::vector<JobConfig> configs = {
		// 10 dedicated PROC_TOMO_* job types
		{ PROC_TOMO_IMPORT,               true,  "tomo_import" },
		{ PROC_TOMO_ALIGN_TILTSERIES,     true,  "tomo_align_tiltseries" },
		{ PROC_TOMO_SELECT_TILTSERIES,    true,  "tomo_select_tiltseries" },
		{ PROC_TOMO_RECONSTRUCT_TOMOGRAM, true,  "tomo_reconstruct_tomogram" },
		{ PROC_TOMO_DENOISE_TOMOGRAM,     true,  "tomo_denoise_tomogram" },
		{ PROC_TOMO_PICK_TOMOGRAM,        true,  "tomo_pick_tomogram" },
		{ PROC_TOMO_SUBTOMO,              true,  "tomo_subtomo" },
		{ PROC_TOMO_RECONSTRUCT,          true,  "tomo_reconstruct" },
		{ PROC_TOMO_CTFREFINE,            true,  "tomo_ctfrefine" },
		{ PROC_TOMO_ALIGN,                true,  "tomo_align" },

		// 6 shared Tomo-mode job types (is_tomo = true)
		{ PROC_MOTIONCORR,                true,  "tomo_motioncorr" },
		{ PROC_CTFFIND,                   true,  "tomo_ctffind" },
		{ PROC_INIMODEL,                  true,  "tomo_inimodel" },
		{ PROC_3DCLASS,                   true,  "tomo_3dclass" },
		{ PROC_3DAUTO,                    true,  "tomo_3dauto" },
		{ PROC_POST,                      true,  "tomo_post" },

		// All 22 SPA job types (is_tomo = false)
		{ PROC_IMPORT,                    false, "spa_import" },
		{ PROC_MOTIONCORR,                false, "spa_motioncorr" },
		{ PROC_CTFFIND,                   false, "spa_ctffind" },
		{ PROC_MANUALPICK,                false, "spa_manualpick" },
		{ PROC_AUTOPICK,                  false, "spa_autopick" },
		{ PROC_EXTRACT,                   false, "spa_extract" },
		{ PROC_CLASSSELECT,               false, "spa_select" },
		{ PROC_2DCLASS,                   false, "spa_class2d" },
		{ PROC_INIMODEL,                  false, "spa_inimodel" },
		{ PROC_3DCLASS,                   false, "spa_class3d" },
		{ PROC_3DAUTO,                    false, "spa_refine3d" },
		{ PROC_MULTIBODY,                 false, "spa_multibody" },
		{ PROC_MASKCREATE,                false, "spa_maskcreate" },
		{ PROC_JOINSTAR,                  false, "spa_joinstar" },
		{ PROC_SUBTRACT,                  false, "spa_subtract" },
		{ PROC_POST,                      false, "spa_postprocess" },
		{ PROC_RESMAP,                    false, "spa_localres" },
		{ PROC_MOTIONREFINE,              false, "spa_polish" },
		{ PROC_CTFREFINE,                 false, "spa_ctfrefine" },
		{ PROC_DYNAMIGHT,                 false, "spa_dynamight" },
		{ PROC_MODELANGELO,               false, "spa_modelangelo" },
		{ PROC_EXTERNAL,                  false, "spa_external" }
	};

	REQUIRE(configs.size() >= 34);

	TempDirGuard tmp("/tmp/relion_tomo_engine_jobstar_" + std::to_string(getpid()));

	for (size_t idx = 0; idx < configs.size(); idx++)
	{
		const auto& cfg = configs[idx];
		const std::string fn = tmp.path + "/" + std::to_string(idx) + "_" + cfg.name + "_job.star";

		RelionJob job;
		job.setTomo(cfg.is_tomo);
		job.initialise(cfg.type);
		job.label = get_proc_label(cfg.type);
		REQUIRE_FALSE(job.label.empty());

		job.write(fn);

		// Inspect raw STAR keys written into joboptions_values
		MetaDataTable MDvals;
		MDvals.read(fn, "joboptions_values");
		REQUIRE(MDvals.numberOfObjects() > 0);

		std::set<std::string> writtenKeys;
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDvals)
		{
			std::string key, val;
			MDvals.getValue(EMDL_JOBOPTION_VARIABLE, key);
			MDvals.getValue(EMDL_JOBOPTION_VALUE, val);
			INFO("job=" << cfg.name << " type=" << cfg.type << " is_tomo=" << cfg.is_tomo << " key=" << key << " val=" << val);
			REQUIRE_FALSE(isForbiddenDefaultJobStarKey(cfg.type, key));
			writtenKeys.insert(key);
		}

		// Round-trip read back into a fresh RelionJob
		RelionJob readBack;
		bool isContinue = true;
		REQUIRE(readBack.read(fn, isContinue, true));
		REQUIRE_FALSE(isContinue);
		REQUIRE(readBack.type == cfg.type);
		REQUIRE(readBack.is_tomo == cfg.is_tomo);

		for (const auto& k : writtenKeys)
		{
			INFO("job=" << cfg.name << " key=" << k);
			REQUIRE(readBack.joboptions.find(k) != readBack.joboptions.end());
		}

		for (const auto& kv : job.joboptions)
		{
			INFO("job=" << cfg.name << " key=" << kv.first);
			auto it = readBack.joboptions.find(kv.first);
			REQUIRE(it != readBack.joboptions.end());
			REQUIRE(it->second.value == kv.second.value);
		}
	}
}

TEST_CASE("STA GUI-to-CLI parity and GpKernel polymorphic delete", "[tomo][pipeline][gp]")
{
	// 1. Tomo CTF Refine per-tomogram scale flag must emit --per_tomogram_scale
	{
		RelionJob job;
		job.setTomo(true);
		job.initialise(PROC_TOMO_CTFREFINE);
		job.joboptions["in_optimisation"].value = "optimisation_set.star";
		job.joboptions["in_halfmaps"].value = "half1.mrc";
		job.joboptions["in_refmask"].value = "mask.mrc";
		job.joboptions["in_post"].value = "postprocess.star";
		job.joboptions["do_scale"].value = "Yes";
		job.joboptions["do_frame_scale"].value = "No";
		job.joboptions["do_tomo_scale"].value = "Yes";

		std::string outputname = "CtfRefine/job001/";
		std::vector<std::string> commands;
		std::string final_command;
		std::string err;
		REQUIRE(job.getCommands(outputname, commands, final_command, false, 1, err));
		REQUIRE_FALSE(commands.empty());
		REQUIRE(commands[0].find("--per_tomogram_scale") != std::string::npos);
		REQUIRE(commands[0].find("--per_tomo_scale") == std::string::npos);
	}

	// 2. Tomo Align sigma_vel slider minimum must not exceed its default value
	{
		RelionJob job;
		job.setTomo(true);
		job.initialise(PROC_TOMO_ALIGN);
		auto& opt = job.joboptions.at("sigma_vel");
		std::string errmsg;
		REQUIRE(opt.min_value <= opt.getNumber(errmsg));
		REQUIRE(errmsg.empty());
	}

	// 3. GpKernel base class must have a virtual destructor (ASan sized-delete safety)
	{
		GpKernel* k1 = new SquareExponentialKernel(0.2, 5000.0);
		GpKernel* k2 = new ExponentialKernel(0.2, 5000.0);
		REQUIRE(k1->covariance(gravis::d3Vector(0, 0, 0), gravis::d3Vector(0, 0, 0)) > 0.0);
		REQUIRE(k2->covariance(gravis::d3Vector(0, 0, 0), gravis::d3Vector(0, 0, 0)) > 0.0);
		delete k1;
		delete k2;
	}
}

TEST_CASE("STA v5.0.7 Wave 1 LPT partitioner and MultiAnisoBasisOptimisation parity", "[tomo][v507]")
{
	SECTION("Weighted LPT handles uneven weights, n_tomos < nr_ranks, and 0-particle filtering")
	{
		std::vector<relion_tomo::WeightedWorkItem> items = {
			{0, 100}, {1, 900}, {2, 500}, {3, 500}, {4, 100}
		};
		std::vector<uint64_t> bWeights;
		auto buckets = relion_tomo::partitionWeightedLpt(items, 2, &bWeights);
		REQUIRE(buckets.size() == 2);
		REQUIRE(bWeights[0] == 1100);
		REQUIRE(bWeights[1] == 1000);

		std::set<int> seen;
		for (const auto& b : buckets)
			for (int id : b)
				REQUIRE(seen.insert(id).second);
		REQUIRE(seen.size() == 5);

		// Fewer tomograms than ranks: idle ranks receive empty buckets cleanly
		auto sparseBuckets = relion_tomo::partitionWeightedLpt({{7, 42}, {3, 84}}, 5, &bWeights);
		REQUIRE(sparseBuckets.size() == 5);
		REQUIRE(sparseBuckets[0] == std::vector<int>{3});
		REQUIRE(sparseBuckets[1] == std::vector<int>{7});
		REQUIRE(sparseBuckets[2].empty());
		REQUIRE(sparseBuckets[3].empty());
		REQUIRE(sparseBuckets[4].empty());

		// Empty worklist
		auto emptyBuckets = relion_tomo::partitionWeightedLpt({}, 3, &bWeights);
		REQUIRE(emptyBuckets.size() == 3);
		for (const auto& b : emptyBuckets) REQUIRE(b.empty());
	}

	SECTION("MultiAnisoBasisOptimisation compacted OpenMP matches Stock mode=0 to machine precision")
	{
		const int w = 17, h = 32, fc = 6;
		BufferedImage<dComplex> xy(w, h, fc);
		BufferedImage<Tensor2x2<double>> A(w, h, fc);
		BufferedImage<double> basis(w, h, 3);
		xy.fill(dComplex(0.0, 0.0));
		A.fill(Tensor2x2<double>(0.0, 0.0, 0.0));

		std::mt19937 rng(42);
		std::uniform_real_distribution<double> udist(-1.0, 1.0);
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			basis(x, y, 0) = 0.01 * (x * x + y * y);
			basis(x, y, 1) = 0.01 * (x * x - y * y);
			basis(x, y, 2) = 0.02 * (x * y);
		}
		for (int f = 0; f < fc; f++)
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			// Leave ~75% pixels identically zero-weight (matching FSC resolution cutoff)
			if ((x * x + (y - h/2) * (y - h/2)) > 49) continue;
			xy(x, y, f) = dComplex(udist(rng), udist(rng));
			A(x, y, f) = Tensor2x2<double>(std::abs(udist(rng)) + 0.1, 0.2 * udist(rng), std::abs(udist(rng)) + 0.1);
		}

		std::vector<double> xvec(3 * fc + 3);
		for (size_t i = 0; i < xvec.size(); i++) xvec[i] = 0.1 * udist(rng);

		// Reference Stock mode=0
		setenv("RELION_TOMO_CTF_CACHE", "0", 1);
		ZernikeHelper::MultiAnisoBasisOptimisation refProb(xy, A, basis, 0.15, false, 1);
		std::vector<double> refGrad(xvec.size(), 0.0);
		const double refVal = refProb.gradAndValue(xvec, refGrad);

		// Compact OpenMP mode=2 (also triggers internal live self-check)
		setenv("RELION_TOMO_CTF_CACHE", "2", 1);
		ZernikeHelper::MultiAnisoBasisOptimisation fastProb(xy, A, basis, 0.15, false, 4);
		std::vector<double> fastGrad(xvec.size(), 0.0);
		const double fastVal = fastProb.gradAndValue(xvec, fastGrad);
		unsetenv("RELION_TOMO_CTF_CACHE");

		REQUIRE(std::isfinite(fastVal));
		REQUIRE(std::abs(fastVal - refVal) / std::max(1.0, std::abs(refVal)) < 1e-14);
		for (size_t i = 0; i < xvec.size(); i++)
		{
			REQUIRE(std::isfinite(fastGrad[i]));
			REQUIRE(std::abs(fastGrad[i] - refGrad[i]) / std::max(1.0, std::abs(refGrad[i])) < 1e-14);
		}
	}
}

TEST_CASE("STA v5.0.7 Wave 2 large-N LBFGS determinism and toggle parity", "[tomo][v507]")
{
	struct DiagQuadOpt : public FastDifferentiableOptimization
	{
		std::vector<double> target;
		std::vector<double> scale;
		explicit DiagQuadOpt(int n) : target(n), scale(n)
		{
			for (int i = 0; i < n; i++)
			{
				target[i] = std::sin(0.01 * i);
				scale[i] = 1.0 + 0.5 * ((i % 7) / 6.0);
			}
		}
		double gradAndValue(const std::vector<double>& x, std::vector<double>& g) const override
		{
			double sum = 0.0;
			const size_t n = x.size();
			for (size_t i = 0; i < n; i++)
			{
				const double d = x[i] - target[i];
				sum += 0.5 * scale[i] * d * d;
				g[i] = scale[i] * d;
			}
			return sum;
		}
	};

	const int N = 40000; // >= 32768 exercises OpenMP + 16-block deterministic vecdot in arithmetic_ansi.h
	DiagQuadOpt prob(N);
	std::vector<double> init(N, 0.0);
	std::vector<double> sol1 = LBFGS::optimize(init, prob, 0, 50, 1e-10, 1e-12);
	std::vector<double> sol2 = LBFGS::optimize(init, prob, 0, 50, 1e-10, 1e-12);
	REQUIRE(sol1.size() == static_cast<size_t>(N));
	double maxErr = 0.0;
	double maxDet = 0.0;
	for (int i = 0; i < N; i++)
	{
		REQUIRE(std::isfinite(sol1[i]));
		maxErr = std::max(maxErr, std::abs(sol1[i] - prob.target[i]));
		maxDet = std::max(maxDet, std::abs(sol1[i] - sol2[i]));
	}
	REQUIRE(maxErr < 1e-9);
	REQUIRE(maxDet == 0.0);

	// RELION_STOCK_PARITY=1 must force tomoAlignGpuOptMode() to 0
	setenv("RELION_STOCK_PARITY", "1", 1);
	REQUIRE(relion_tomo::tomoAlignGpuOptMode() == 0);
	unsetenv("RELION_STOCK_PARITY");
}
