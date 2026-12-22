/***************************************************************************
 *
 * Author: "Jasenko Zivanov"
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

#include "fft.h"

#include <src/fftw.h>
#include <src/macros.h>
#include <src/jaz/tomography/tomo_neon_opt.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <sstream>
#include <string.h>
#include <math.h>
#include <utility>
#include <vector>

namespace
{

struct FftPlanKey
{
	int dims;
	int nx;
	int ny;
	int nz;
	bool is_forward;
	int nthreads;

	bool operator==(const FftPlanKey& o) const
	{
		return dims == o.dims && nx == o.nx && ny == o.ny && nz == o.nz &&
		       is_forward == o.is_forward && nthreads == o.nthreads;
	}

	bool operator<(const FftPlanKey& o) const
	{
		if (dims != o.dims) return dims < o.dims;
		if (nx != o.nx) return nx < o.nx;
		if (ny != o.ny) return ny < o.ny;
		if (nz != o.nz) return nz < o.nz;
		if (is_forward != o.is_forward) return is_forward < o.is_forward;
		return nthreads < o.nthreads;
	}
};

void ensureJazFftwThreadsInitialized()
{
#if defined(HAVE_FFTW_THREADS) && !defined(MKLFFT)
	static std::once_flag init_once;
	static int ok_d = 1;
	static int ok_f = 1;
	std::call_once(init_once, []() {
		#pragma omp critical(FourierTransformer_fftw_plan)
		{
			ok_d = fftw_init_threads();
			ok_f = fftwf_init_threads();
		}
	});
	if (ok_d == 0 || ok_f == 0)
	{
		REPORT_ERROR("FFT: Multithreaded FFTW failed to initialize");
	}
#endif
}

inline int effectiveFftPlanThreads(int d, int num_threads)
{
#if defined(HAVE_FFTW_THREADS) || defined(MKLFFT)
	if (d > 1 && num_threads > 1 && !omp_in_parallel() && relion_tomo::cpuOptMode() > 0)
	{
		return num_threads;
	}
#else
	(void)d;
	(void)num_threads;
#endif
	return 1;
}

inline bool shouldRunFftSelfCheck(int d)
{
	if (d > 1) return true;
	static std::atomic<uint64_t> counter(0);
	const uint64_t c = counter.fetch_add(1, std::memory_order_relaxed);
	return (c < 8 || (c % 1024) == 0);
}

inline FftPlanKey makePlanKey(int w, int h, int d, bool is_forward, int nthreads)
{
	int dims = 1;
	if (h > 1) dims++;
	if (d > 1) dims++;
	return FftPlanKey{dims, w, h, d, is_forward, nthreads < 1 ? 1 : nthreads};
}

class GlobalDoublePlanPool
{
	public:
		static GlobalDoublePlanPool& instance()
		{
			static GlobalDoublePlanPool pool;
			return pool;
		}

		fftw_plan getOrCreate(
				const FftPlanKey& key,
				double* real_hint,
				fftw_complex* complex_hint)
		{
			{
				std::lock_guard<std::mutex> lk(mu_);
				auto it = plans_.find(key);
				if (it != plans_.end()) return it->second;
			}

			ensureJazFftwThreadsInitialized();

			std::vector<double> realDummy;
			std::vector<dComplex> complexDummy;
			double* rptr = real_hint;
			fftw_complex* cptr = complex_hint;

			if (rptr == nullptr || cptr == nullptr ||
			    static_cast<void*>(rptr) == static_cast<void*>(cptr))
			{
				const size_t nreal = static_cast<size_t>(key.nx) * static_cast<size_t>(key.ny) * static_cast<size_t>(key.nz);
				const size_t ncomp = static_cast<size_t>(key.nx / 2 + 1) * static_cast<size_t>(key.ny) * static_cast<size_t>(key.nz);
				realDummy.resize(nreal);
				complexDummy.resize(ncomp);
				rptr = realDummy.data();
				cptr = reinterpret_cast<fftw_complex*>(complexDummy.data());
			}

			int N[3];
			int ndim = 0;
			if (key.nz > 1) N[ndim++] = key.nz;
			if (key.ny > 1) N[ndim++] = key.ny;
			                N[ndim++] = key.nx;

			fftw_plan p = nullptr;
			#pragma omp critical(FourierTransformer_fftw_plan)
			{
				{
					std::lock_guard<std::mutex> lk(mu_);
					auto it = plans_.find(key);
					if (it != plans_.end()) p = it->second;
				}
				if (p == nullptr)
				{
#if defined(HAVE_FFTW_THREADS) || defined(MKLFFT)
					fftw_plan_with_nthreads(key.nthreads);
#endif
					if (key.is_forward)
					{
						p = fftw_plan_dft_r2c(
								ndim, N, rptr, cptr,
								FFTW_UNALIGNED | FFTW_ESTIMATE);
					}
					else
					{
						p = fftw_plan_dft_c2r(
								ndim, N, cptr, rptr,
								FFTW_UNALIGNED | FFTW_ESTIMATE);
					}
#if defined(HAVE_FFTW_THREADS) || defined(MKLFFT)
#ifdef RELION_SINGLE_PRECISION
					fftw_plan_with_nthreads(1);
#else
					fftw_plan_with_nthreads(FourierTransformer::getFftwPlanThreads());
#endif
#endif
					if (p != nullptr)
					{
						std::lock_guard<std::mutex> lk(mu_);
						plans_[key] = p;
					}
				}
			}
			if (p == nullptr)
			{
				REPORT_ERROR("FFT::DoublePlanCache: FFTW plan cannot be created");
			}
			return p;
		}

	private:
		// Intentionally leak plan handles at process exit to avoid static
		// destruction ordering hazards with OpenMP / FFTW teardown.
		~GlobalDoublePlanPool() {}

		std::mutex mu_;
		std::map<FftPlanKey, fftw_plan> plans_;
};

class GlobalFloatPlanPool
{
	public:
		static GlobalFloatPlanPool& instance()
		{
			static GlobalFloatPlanPool pool;
			return pool;
		}

		fftwf_plan getOrCreate(
				const FftPlanKey& key,
				float* real_hint,
				fftwf_complex* complex_hint)
		{
			{
				std::lock_guard<std::mutex> lk(mu_);
				auto it = plans_.find(key);
				if (it != plans_.end()) return it->second;
			}

			ensureJazFftwThreadsInitialized();

			std::vector<float> realDummy;
			std::vector<fComplex> complexDummy;
			float* rptr = real_hint;
			fftwf_complex* cptr = complex_hint;

			if (rptr == nullptr || cptr == nullptr ||
			    static_cast<void*>(rptr) == static_cast<void*>(cptr))
			{
				const size_t nreal = static_cast<size_t>(key.nx) * static_cast<size_t>(key.ny) * static_cast<size_t>(key.nz);
				const size_t ncomp = static_cast<size_t>(key.nx / 2 + 1) * static_cast<size_t>(key.ny) * static_cast<size_t>(key.nz);
				realDummy.resize(nreal);
				complexDummy.resize(ncomp);
				rptr = realDummy.data();
				cptr = reinterpret_cast<fftwf_complex*>(complexDummy.data());
			}

			int N[3];
			int ndim = 0;
			if (key.nz > 1) N[ndim++] = key.nz;
			if (key.ny > 1) N[ndim++] = key.ny;
			                N[ndim++] = key.nx;

			fftwf_plan p = nullptr;
			#pragma omp critical(FourierTransformer_fftw_plan)
			{
				{
					std::lock_guard<std::mutex> lk(mu_);
					auto it = plans_.find(key);
					if (it != plans_.end()) p = it->second;
				}
				if (p == nullptr)
				{
#if defined(HAVE_FFTW_THREADS) || defined(MKLFFT)
					fftwf_plan_with_nthreads(key.nthreads);
#endif
					if (key.is_forward)
					{
						p = fftwf_plan_dft_r2c(
								ndim, N, rptr, cptr,
								FFTW_UNALIGNED | FFTW_ESTIMATE);
					}
					else
					{
						p = fftwf_plan_dft_c2r(
								ndim, N, cptr, rptr,
								FFTW_UNALIGNED | FFTW_ESTIMATE);
					}
#if defined(HAVE_FFTW_THREADS) || defined(MKLFFT)
#ifdef RELION_SINGLE_PRECISION
					fftwf_plan_with_nthreads(FourierTransformer::getFftwPlanThreads());
#else
					fftwf_plan_with_nthreads(1);
#endif
#endif
					if (p != nullptr)
					{
						std::lock_guard<std::mutex> lk(mu_);
						plans_[key] = p;
					}
				}
			}
			if (p == nullptr)
			{
				REPORT_ERROR("FFT::FloatPlanCache: FFTW plan cannot be created");
			}
			return p;
		}

	private:
		// Intentionally leak plan handles at process exit to avoid static
		// destruction ordering hazards with OpenMP / FFTW teardown.
		~GlobalFloatPlanPool() {}

		std::mutex mu_;
		std::map<FftPlanKey, fftwf_plan> plans_;
};

// Lock-free thread-local L1 cache holding non-owning plan handles from the
// process-wide L2 pool. Safe on thread exit and process exit with zero locks.
struct ThreadLocalDoubleCache
{
	std::vector<std::pair<FftPlanKey, fftw_plan>> entries;
};

struct ThreadLocalFloatCache
{
	std::vector<std::pair<FftPlanKey, fftwf_plan>> entries;
};

inline void applyForwardNormDouble(
		BufferedImage<double>& src,
		BufferedImage<dComplex>& dest,
		FFT::Normalization normalization,
		int eff_threads)
{
	const long int n = dest.getSize();
	const bool use_omp = (eff_threads > 1 && n >= 65536 && !omp_in_parallel());
	if (normalization == FFT::FwdOnly)
	{
		const double scale = src.getSize();
		#pragma omp parallel for num_threads(eff_threads) schedule(static) if(use_omp)
		for (long int i = 0; i < n; i++)
		{
			dest.data[i] /= scale;
		}
	}
	else if (normalization == FFT::Both)
	{
		const double scale = sqrt(src.getSize());
		#pragma omp parallel for num_threads(eff_threads) schedule(static) if(use_omp)
		for (long int i = 0; i < n; i++)
		{
			dest.data[i] /= scale;
		}
	}
}

inline void applyInverseNormDouble(
		BufferedImage<double>& dest,
		FFT::Normalization normalization,
		int eff_threads)
{
	if (normalization == FFT::Both)
	{
		const long int n = dest.getSize();
		const double scale = sqrt(n);
		const bool use_omp = (eff_threads > 1 && n >= 65536 && !omp_in_parallel());
		#pragma omp parallel for num_threads(eff_threads) schedule(static) if(use_omp)
		for (long int i = 0; i < n; i++)
		{
			dest[i] /= scale;
		}
	}
}

inline void applyForwardNormFloat(
		BufferedImage<float>& src,
		BufferedImage<fComplex>& dest,
		FFT::Normalization normalization,
		int eff_threads)
{
	const long int n = dest.getSize();
	const bool use_omp = (eff_threads > 1 && n >= 65536 && !omp_in_parallel());
	if (normalization == FFT::FwdOnly)
	{
		const float scale = src.getSize();
		#pragma omp parallel for num_threads(eff_threads) schedule(static) if(use_omp)
		for (long int i = 0; i < n; i++)
		{
			dest.data[i] /= scale;
		}
	}
	else if (normalization == FFT::Both)
	{
		const float scale = sqrt(src.getSize());
		#pragma omp parallel for num_threads(eff_threads) schedule(static) if(use_omp)
		for (long int i = 0; i < n; i++)
		{
			dest.data[i] /= scale;
		}
	}
}

inline void applyInverseNormFloat(
		BufferedImage<float>& dest,
		FFT::Normalization normalization,
		int eff_threads)
{
	if (normalization == FFT::Both)
	{
		const long int n = dest.getSize();
		const float scale = sqrt(n);
		const bool use_omp = (eff_threads > 1 && n >= 65536 && !omp_in_parallel());
		#pragma omp parallel for num_threads(eff_threads) schedule(static) if(use_omp)
		for (long int i = 0; i < n; i++)
		{
			dest.data[i] /= scale;
		}
	}
}

template <typename T>
void verifyComplexMatch(
		const BufferedImage<tComplex<T>>& got,
		const BufferedImage<tComplex<T>>& ref,
		double tol,
		const char* label)
{
	const long int n = got.getSize();
	double max_diff = 0.0;
	double max_ref = 0.0;
	for (long int i = 0; i < n; i++)
	{
		const double dr = std::abs(static_cast<double>(got.data[i].real) - static_cast<double>(ref.data[i].real));
		const double di = std::abs(static_cast<double>(got.data[i].imag) - static_cast<double>(ref.data[i].imag));
		const double rr = std::abs(static_cast<double>(ref.data[i].real));
		const double ri = std::abs(static_cast<double>(ref.data[i].imag));
		if (dr > max_diff) max_diff = dr;
		if (di > max_diff) max_diff = di;
		if (rr > max_ref) max_ref = rr;
		if (ri > max_ref) max_ref = ri;
	}
	const double limit = tol * std::max(1.0, max_ref);
	if (!(max_diff <= limit))
	{
		std::ostringstream oss;
		oss << label << ": cached FFTW self-check failed (max_diff="
		    << max_diff << ", limit=" << limit << ", max_ref=" << max_ref << ")";
		relion_tomo::reportSelfCheckFailure(oss.str());
	}
}

template <typename T>
void verifyRealMatch(
		const BufferedImage<T>& got,
		const BufferedImage<T>& ref,
		double tol,
		const char* label)
{
	const long int n = got.getSize();
	double max_diff = 0.0;
	double max_ref = 0.0;
	for (long int i = 0; i < n; i++)
	{
		const double d = std::abs(static_cast<double>(got.data[i]) - static_cast<double>(ref.data[i]));
		const double r = std::abs(static_cast<double>(ref.data[i]));
		if (d > max_diff) max_diff = d;
		if (r > max_ref) max_ref = r;
	}
	const double limit = tol * std::max(1.0, max_ref);
	if (!(max_diff <= limit))
	{
		std::ostringstream oss;
		oss << label << ": cached FFTW self-check failed (max_diff="
		    << max_diff << ", limit=" << limit << ", max_ref=" << max_ref << ")";
		relion_tomo::reportSelfCheckFailure(oss.str());
	}
}

} // anonymous namespace

fftw_plan FFT::DoublePlanCache::getPlan(
		int w, int h, int d,
		bool is_forward,
		int nthreads,
		double* real_hint,
		fftw_complex* complex_hint)
{
	const FftPlanKey key = makePlanKey(w, h, d, is_forward, nthreads);
	thread_local ThreadLocalDoubleCache tl_cache;
	for (const auto& entry : tl_cache.entries)
	{
		if (entry.first == key) return entry.second;
	}
	fftw_plan p = GlobalDoublePlanPool::instance().getOrCreate(key, real_hint, complex_hint);
	tl_cache.entries.emplace_back(key, p);
	return p;
}

fftwf_plan FFT::FloatPlanCache::getPlan(
		int w, int h, int d,
		bool is_forward,
		int nthreads,
		float* real_hint,
		fftwf_complex* complex_hint)
{
	const FftPlanKey key = makePlanKey(w, h, d, is_forward, nthreads);
	thread_local ThreadLocalFloatCache tl_cache;
	for (const auto& entry : tl_cache.entries)
	{
		if (entry.first == key) return entry.second;
	}
	fftwf_plan p = GlobalFloatPlanPool::instance().getOrCreate(key, real_hint, complex_hint);
	tl_cache.entries.emplace_back(key, p);
	return p;
}

void FFT::FourierTransform(
		BufferedImage<double>& src,
		BufferedImage<dComplex>& dest,
		const FFT::DoublePlan& plan,
		Normalization normalization)
{
	if (!plan.isCompatible(src))
	{
		REPORT_ERROR("ERROR: plan incompatible with input array\n");
	}
	
	if (!plan.isCompatible(dest))
	{
		if (plan.isReusable())
		{
			dest.resize(src.xdim/2 + 1, src.ydim, src.zdim);
		}
		else
		{
			REPORT_ERROR("FFT::FourierTransform: plan incompatible with output array\n");
		}
	}
	
	_FourierTransform(src, dest, plan, normalization);
}

void FFT::inverseFourierTransform(
		BufferedImage<dComplex>& src,
		BufferedImage<double>& dest,
		const FFT::DoublePlan& plan,
		Normalization normalization,
		bool preserveInput)
{
	if (preserveInput && !plan.isReusable())
	{
		REPORT_ERROR("FFT::inverseFourierTransform: preserveInput is only supported for reusable plans\n");
	}
	
	if (!plan.isCompatible(src))
	{
		REPORT_ERROR("FFT::inverseFourierTransform: plan incompatible with input array\n");
	}
	
	if (!plan.isCompatible(dest))
	{
		if (plan.isReusable())
		{
			dest.resize(2*(src.xdim-1), src.ydim, src.zdim);
		}
		else
		{
			REPORT_ERROR("FFT::inverseFourierTransform: plan incompatible with output array\n");
		}
	}
	
	BufferedImage<dComplex> src2;
	
	if (preserveInput)
	{
		src2 = src;
		_inverseFourierTransform(src2, dest, plan, normalization);
	}
	else
	{
		_inverseFourierTransform(src, dest, plan, normalization);
	}
}

void FFT::FourierTransform(
		BufferedImage<float>& src,
		BufferedImage<fComplex>& dest,
		const FFT::FloatPlan& plan,
		Normalization normalization)
{
	if (!plan.isCompatible(src))
	{
		REPORT_ERROR("FFT::FourierTransform: plan incompatible with input array\n");
	}
	
	if (!plan.isCompatible(dest))
	{
		if (plan.isReusable())
		{
			dest.resize(src.xdim/2 + 1, src.ydim, src.zdim);
		}
		else
		{
			REPORT_ERROR("FFT::FourierTransform: plan incompatible with output array\n");
		}
	}
	
	_FourierTransform(src, dest, plan, normalization);
}

void FFT::inverseFourierTransform(
		BufferedImage<fComplex>& src,
		BufferedImage<float>& dest,
		const FFT::FloatPlan& plan,
		Normalization normalization,
		bool preserveInput)
{
	if (preserveInput && !plan.isReusable())
	{
		REPORT_ERROR("FFT::inverseFourierTransform: preserveInput is only supported for reusable plans\n");
	}
	
	if (!plan.isCompatible(src))
	{
		REPORT_ERROR("FFT::inverseFourierTransform: plan incompatible with input array\n");
	}
	
	if (!plan.isCompatible(dest))
	{
		if (plan.isReusable())
		{
			dest.resize(2*(src.xdim-1), src.ydim, src.zdim);
		}
		else
		{
			REPORT_ERROR("FFT::inverseFourierTransform: plan incompatible with output array\n");
		}
	}
	
	BufferedImage<fComplex> src2;
	
	if (preserveInput)
	{
		src2 = src;
		_inverseFourierTransform(src2, dest, plan, normalization);
	}
	else
	{
		_inverseFourierTransform(src, dest, plan, normalization);
	}
}



void FFT::FourierTransform(
		BufferedImage<double>& src,
		BufferedImage<dComplex>& dest,
		Normalization normalization,
		int num_threads)
{
	if (!areSizesCompatible(src, dest))
	{
		resizeComplexToMatch(src, dest);
	}

	const int opt_mode = relion_tomo::cpuOptMode();
	if (opt_mode > 0)
	{
		const int eff_threads = effectiveFftPlanThreads(src.zdim, num_threads);
		fftw_plan p = DoublePlanCache::getPlan(
				src.xdim, src.ydim, src.zdim, true, eff_threads,
				src.getData(), (fftw_complex*) dest.getData());

		fftw_execute_dft_r2c(p, src.getData(), (fftw_complex*) dest.getData());
		applyForwardNormDouble(src, dest, normalization, eff_threads);

		if (opt_mode == 2 && shouldRunFftSelfCheck(src.zdim))
		{
			BufferedImage<double> srcRef = src;
			BufferedImage<dComplex> destRef(dest.xdim, dest.ydim, dest.zdim);
			DoublePlan pRef(srcRef, destRef);
			_FourierTransform(srcRef, destRef, pRef, normalization);
			verifyComplexMatch(dest, destRef, 1e-12, "FFT::FourierTransform(double)");
		}
		return;
	}

	DoublePlan p(src, dest);
	_FourierTransform(src, dest, p, normalization);
}

void FFT::inverseFourierTransform(
		BufferedImage<dComplex>& src,
		BufferedImage<double>& dest,
		Normalization normalization,
		bool preserveInput,
		int num_threads)
{
	if (!areSizesCompatible(dest, src))
	{
		resizeRealToMatch(dest, src);
	}

	const int opt_mode = relion_tomo::cpuOptMode();
	if (opt_mode > 0)
	{
		const bool do_check = (opt_mode == 2 && shouldRunFftSelfCheck(dest.zdim));
		BufferedImage<dComplex> srcRefCopy;
		if (do_check)
		{
			srcRefCopy = src;
		}

		const int eff_threads = effectiveFftPlanThreads(dest.zdim, num_threads);
		if (preserveInput)
		{
			BufferedImage<dComplex> src2 = src;
			fftw_plan p = DoublePlanCache::getPlan(
					dest.xdim, dest.ydim, dest.zdim, false, eff_threads,
					dest.getData(), (fftw_complex*) src2.getData());
			fftw_execute_dft_c2r(p, (fftw_complex*) src2.getData(), dest.getData());
		}
		else
		{
			fftw_plan p = DoublePlanCache::getPlan(
					dest.xdim, dest.ydim, dest.zdim, false, eff_threads,
					dest.getData(), (fftw_complex*) src.getData());
			fftw_execute_dft_c2r(p, (fftw_complex*) src.getData(), dest.getData());
		}
		applyInverseNormDouble(dest, normalization, eff_threads);

		if (do_check)
		{
			BufferedImage<double> destRef(dest.xdim, dest.ydim, dest.zdim);
			DoublePlan pRef(destRef, srcRefCopy);
			_inverseFourierTransform(srcRefCopy, destRef, pRef, normalization);
			verifyRealMatch(dest, destRef, 1e-12, "FFT::inverseFourierTransform(double)");
		}
		return;
	}

	if (preserveInput)
	{
		BufferedImage<dComplex> src2 = src;
		DoublePlan p(dest, src2);
		_inverseFourierTransform(src2, dest, p, normalization);
	}
	else
	{
		DoublePlan p(dest, src);
		_inverseFourierTransform(src, dest, p, normalization);
	}
}

void FFT::FourierTransform(
		BufferedImage<float>& src,
		BufferedImage<fComplex>& dest,
		Normalization normalization,
		int num_threads)
{
	if (!areSizesCompatible(src, dest))
	{
		resizeComplexToMatch(src, dest);
	}

	const int opt_mode = relion_tomo::cpuOptMode();
	if (opt_mode > 0)
	{
		const int eff_threads = effectiveFftPlanThreads(src.zdim, num_threads);
		fftwf_plan p = FloatPlanCache::getPlan(
				src.xdim, src.ydim, src.zdim, true, eff_threads,
				src.getData(), (fftwf_complex*) dest.getData());

		fftwf_execute_dft_r2c(p, src.getData(), (fftwf_complex*) dest.getData());
		applyForwardNormFloat(src, dest, normalization, eff_threads);

		if (opt_mode == 2 && shouldRunFftSelfCheck(src.zdim))
		{
			BufferedImage<float> srcRef = src;
			BufferedImage<fComplex> destRef(dest.xdim, dest.ydim, dest.zdim);
			FloatPlan pRef(srcRef, destRef);
			_FourierTransform(srcRef, destRef, pRef, normalization);
			verifyComplexMatch(dest, destRef, 1e-5, "FFT::FourierTransform(float)");
		}
		return;
	}

	FloatPlan p(src, dest);
	_FourierTransform(src, dest, p, normalization);
}

void FFT::inverseFourierTransform(
		BufferedImage<fComplex>& src,
		BufferedImage<float>& dest,
		Normalization normalization,
		bool preserveInput,
		int num_threads)
{
	if (!areSizesCompatible(dest, src))
	{
		resizeRealToMatch(dest, src);
	}

	const int opt_mode = relion_tomo::cpuOptMode();
	if (opt_mode > 0)
	{
		const bool do_check = (opt_mode == 2 && shouldRunFftSelfCheck(dest.zdim));
		BufferedImage<fComplex> srcRefCopy;
		if (do_check)
		{
			srcRefCopy = src;
		}

		const int eff_threads = effectiveFftPlanThreads(dest.zdim, num_threads);
		if (preserveInput)
		{
			BufferedImage<fComplex> src2 = src;
			fftwf_plan p = FloatPlanCache::getPlan(
					dest.xdim, dest.ydim, dest.zdim, false, eff_threads,
					dest.getData(), (fftwf_complex*) src2.getData());
			fftwf_execute_dft_c2r(p, (fftwf_complex*) src2.getData(), dest.getData());
		}
		else
		{
			fftwf_plan p = FloatPlanCache::getPlan(
					dest.xdim, dest.ydim, dest.zdim, false, eff_threads,
					dest.getData(), (fftwf_complex*) src.getData());
			fftwf_execute_dft_c2r(p, (fftwf_complex*) src.getData(), dest.getData());
		}
		applyInverseNormFloat(dest, normalization, eff_threads);

		if (do_check)
		{
			BufferedImage<float> destRef(dest.xdim, dest.ydim, dest.zdim);
			FloatPlan pRef(destRef, srcRefCopy);
			_inverseFourierTransform(srcRefCopy, destRef, pRef, normalization);
			verifyRealMatch(dest, destRef, 1e-5, "FFT::inverseFourierTransform(float)");
		}
		return;
	}

	if (preserveInput)
	{
		BufferedImage<fComplex> src2 = src;
		FloatPlan p(dest, src2);
		_inverseFourierTransform(src2, dest, p, normalization);
	}
	else
	{
		FloatPlan p(dest, src);
		_inverseFourierTransform(src, dest, p, normalization);
	}
}

void FFT::FourierTransform2D_cached(
		BufferedImage<double>& src,
		BufferedImage<dComplex>& dest,
		Normalization normalization)
{
	FourierTransform(src, dest, normalization, 1);
}

void FFT::inverseFourierTransform2D_cached(
		BufferedImage<dComplex>& src,
		BufferedImage<double>& dest,
		Normalization normalization,
		bool preserveInput)
{
	inverseFourierTransform(src, dest, normalization, preserveInput, 1);
}

void FFT::FourierTransform2D_cached(
		BufferedImage<float>& src,
		BufferedImage<fComplex>& dest,
		Normalization normalization)
{
	FourierTransform(src, dest, normalization, 1);
}

void FFT::inverseFourierTransform2D_cached(
		BufferedImage<fComplex>& src,
		BufferedImage<float>& dest,
		Normalization normalization,
		bool preserveInput)
{
	inverseFourierTransform(src, dest, normalization, preserveInput, 1);
}

void FFT::FourierTransform(
        const RawImage<double>& src,
        BufferedImage<dComplex>& dest,
        Normalization normalization)
{
	BufferedImage<double> copy(src);
	FourierTransform(copy, dest, normalization);
}

void FFT::inverseFourierTransform(
        const RawImage<dComplex>& src,
        BufferedImage<double>& dest,
        Normalization normalization)
{
	BufferedImage<dComplex> copy(src);
	inverseFourierTransform(copy, dest, normalization, false);
}

void FFT::FourierTransform(
        const RawImage<float>& src,
        BufferedImage<fComplex>& dest,
        Normalization normalization)
{
	BufferedImage<float> copy(src);
	FourierTransform(copy, dest, normalization);
}

void FFT::inverseFourierTransform(
        const RawImage<fComplex>& src,
        BufferedImage<float>& dest,
        Normalization normalization)
{
	BufferedImage<fComplex> copy(src);
	inverseFourierTransform(copy, dest, normalization, false);
}

void FFT::_FourierTransform(
		BufferedImage<double>& src,
		BufferedImage<dComplex>& dest,
		const FFT::DoublePlan& plan,
		Normalization normalization)
{
	fftw_execute_dft_r2c(
		plan.getForward(),
		src.getData(), 
		(fftw_complex*) dest.getData());
	
	if (normalization == FwdOnly)
	{
		const double scale = src.getSize();
		
		for (long int i = 0; i < dest.getSize(); i++)
		{
			dest.data[i] /= scale;
		}
	}
	else if (normalization == Both)
	{
		const double scale = sqrt(src.getSize());
		
		for (long int i = 0; i < dest.getSize(); i++)
		{
			dest.data[i] /= scale;
		}
	}
}

void FFT::_inverseFourierTransform(
		BufferedImage<dComplex>& src,
		BufferedImage<double>& dest,
		const FFT::DoublePlan& plan,
		Normalization normalization)
{
	fftw_complex* in = (fftw_complex*) src.getData();	
	fftw_execute_dft_c2r(plan.getBackward(), in, dest.getData());
	
	if (normalization == Both)
	{
		const double scale = sqrt(dest.getSize());
		
		for (long int i = 0; i < dest.getSize(); i++)
		{
			dest[i] /= scale;
		}
	}
}

void FFT::_FourierTransform(
		BufferedImage<float>& src,
		BufferedImage<fComplex>& dest,
		const FFT::FloatPlan& plan,
		Normalization normalization)
{
	fftwf_execute_dft_r2c(
		plan.getForward(),
		src.getData(), 
		(fftwf_complex*) dest.getData());
	
	if (normalization == FwdOnly)
	{
		const float scale = src.getSize();
		
		for (long int i = 0; i < dest.getSize(); i++)
		{
			dest.data[i] /= scale;
		}
	}
	else if (normalization == Both)
	{
		const float scale = sqrt(src.getSize());
		
		for (long int i = 0; i < dest.getSize(); i++)
		{
			dest.data[i] /= scale;
		}
	}
}

void FFT::_inverseFourierTransform(
		BufferedImage<fComplex>& src,
		BufferedImage<float>& dest,
		const FFT::FloatPlan& plan,
		Normalization normalization)
{	
	fftwf_complex* in = (fftwf_complex*) src.getData();	
	fftwf_execute_dft_c2r(plan.getBackward(), in, dest.getData());
	
	if (normalization == Both)
	{
		const float scale = sqrt(dest.getSize());
		
		for (long int i = 0; i < dest.getSize(); i++)
		{
			dest.data[i] /= scale;
		}
	}
}


FFT::DoublePlan::DoublePlan(int w, int h, int d, unsigned int flags)
:   
	reusable(true), 
	w(w), h(h), d(d),
	realPtr(0), 
	complexPtr(0)
{
	BufferedImage<double> realDummy(w,h,d);
	BufferedImage<dComplex> complexDummy(w/2+1,h,d);
	
	std::vector<int> N(0);
	if (d > 1) N.push_back(d);
	if (h > 1) N.push_back(h);
	           N.push_back(w);
	
	const int ndim = N.size();

	ensureJazFftwThreadsInitialized();

	fftw_plan planForward, planBackward;	
	#pragma omp critical(FourierTransformer_fftw_plan)
	{
		planForward = fftw_plan_dft_r2c(
				ndim, &N[0],
				realDummy.getData(),
				(fftw_complex*) complexDummy.getData(),
				FFTW_UNALIGNED | flags);
		
		planBackward = fftw_plan_dft_c2r(
				ndim, &N[0],
				(fftw_complex*) complexDummy.getData(),
				realDummy.getData(),
				FFTW_UNALIGNED | flags);
	}
	
	if (planForward == NULL || planBackward == NULL)
	{
		REPORT_ERROR("FFTW plans cannot be created");
	}
	
	plan = std::shared_ptr<Plan>(new Plan(planForward, planBackward));
}

FFT::DoublePlan::DoublePlan(
		BufferedImage<double>& real,
		BufferedImage<dComplex>& complex,
		unsigned int flags)
:   
	reusable(flags & FFTW_UNALIGNED), 
	w(real.xdim), h(real.ydim), d(real.zdim),
	realPtr(real.getData()), 
	complexPtr((double*)complex.getData())
{
	std::vector<int> N(0);
	if (d > 1) N.push_back(d);
	if (h > 1) N.push_back(h);
	           N.push_back(w);
	
	const int ndim = N.size();

	ensureJazFftwThreadsInitialized();

	fftw_plan planForward, planBackward;	
	#pragma omp critical(FourierTransformer_fftw_plan)
	{	
		planForward = fftw_plan_dft_r2c(
				ndim, &N[0],
				real.getData(),
				(fftw_complex*) complex.getData(),
				flags);
		
		planBackward = fftw_plan_dft_c2r(
				ndim, &N[0],
				(fftw_complex*) complex.getData(),
				real.getData(),
				flags);
	}
	
	if (planForward == NULL || planBackward == NULL)
	{
		REPORT_ERROR("FFTW plans cannot be created");
	}
	
	plan = std::shared_ptr<Plan>(new Plan(planForward, planBackward));
}

FFT::FloatPlan::FloatPlan(int w, int h, int d, unsigned int flags)
:	reusable(true), 
	w(w), h(h), d(d),
	realPtr(0), 
	complexPtr(0)
{
	BufferedImage<float> realDummy(w,h,d);
	BufferedImage<fComplex> complexDummy(w/2+1,h,d);
	
	std::vector<int> N(0);
	if (d > 1) N.push_back(d);
	if (h > 1) N.push_back(h);
	           N.push_back(w);
	
	const int ndim = N.size();

	ensureJazFftwThreadsInitialized();

	fftwf_plan planForward, planBackward;	
	#pragma omp critical(FourierTransformer_fftw_plan)
	{	
		planForward = fftwf_plan_dft_r2c(
				ndim, &N[0],
				realDummy.getData(),
				(fftwf_complex*) complexDummy.getData(),
				FFTW_UNALIGNED | flags);
		
		planBackward = fftwf_plan_dft_c2r(
				ndim, &N[0],
				(fftwf_complex*) complexDummy.getData(),
				realDummy.getData(),
				FFTW_UNALIGNED | flags);
	}
	
	if (planForward == NULL || planBackward == NULL)
	{
		REPORT_ERROR("FFTW plans cannot be created");
	}
	
	plan = std::shared_ptr<Plan>(new Plan(planForward, planBackward));
}

FFT::FloatPlan::FloatPlan(
		BufferedImage<float>& real,
		BufferedImage<fComplex>& complex,
		unsigned int flags)
:
	reusable(flags & FFTW_UNALIGNED), 
	w(real.xdim), h(real.ydim), d(real.zdim),
	realPtr(real.getData()), 
	complexPtr((float*)complex.getData())
{
	std::vector<int> N(0);
	if (d > 1) N.push_back(d);
	if (h > 1) N.push_back(h);
	           N.push_back(w);
	
	const int ndim = N.size();

	ensureJazFftwThreadsInitialized();

	fftwf_plan planForward, planBackward;	
	#pragma omp critical(FourierTransformer_fftw_plan)
	{	
		planForward = fftwf_plan_dft_r2c(
				ndim, &N[0],
				real.getData(),
				(fftwf_complex*) complex.getData(),
				flags);
		
		planBackward = fftwf_plan_dft_c2r(
				ndim, &N[0],
				(fftwf_complex*) complex.getData(),
				real.getData(),
				flags);
	}	
	
	if (planForward == NULL || planBackward == NULL)
	{
		REPORT_ERROR("FFTW plans cannot be created");
	}
	
	plan = std::shared_ptr<Plan>(new Plan(planForward, planBackward));
}
