// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#ifndef RELION_FFTW_PLAN_CACHE_H_
#define RELION_FFTW_PLAN_CACHE_H_

#include <cstddef>
#include <cstring>
#include <fftw3.h>
#include <map>
#include <mutex>
#include <utility>

#include "src/error.h"
#include "src/fftw.h"

namespace relion_fftw {

namespace detail {

template <typename T>
struct FftwAlloc
{
	static void* alloc(size_t bytes) { return fftw_malloc(bytes); }
	static void dealloc(void* ptr) { fftw_free(ptr); }
};

template <>
struct FftwAlloc<float>
{
	static void* alloc(size_t bytes) { return fftwf_malloc(bytes); }
	static void dealloc(void* ptr) { fftwf_free(ptr); }
};

template <>
struct FftwAlloc<fftwf_complex>
{
	static void* alloc(size_t bytes) { return fftwf_malloc(bytes); }
	static void dealloc(void* ptr) { fftwf_free(ptr); }
};

} // namespace detail

// RAII wrapper for FFTW SIMD-aligned buffers (fftw_malloc/fftw_free for double/fftw_complex,
// fftwf_malloc/fftwf_free for float/fftwf_complex).
// Required for executing aligned 2D FFTW plans (without FFTW_UNALIGNED) safely
// across multiple OpenMP threads with zero per-particle heap churn.
template <typename T>
class AlignedBuffer
{
public:
	AlignedBuffer() : ptr_(NULL), cap_(0) {}
	explicit AlignedBuffer(size_t n) : ptr_(NULL), cap_(0) { ensure(n); }
	~AlignedBuffer() { release(); }

	AlignedBuffer(const AlignedBuffer&) = delete;
	AlignedBuffer& operator=(const AlignedBuffer&) = delete;

	AlignedBuffer(AlignedBuffer&& o) noexcept : ptr_(o.ptr_), cap_(o.cap_)
	{
		o.ptr_ = NULL;
		o.cap_ = 0;
	}

	AlignedBuffer& operator=(AlignedBuffer&& o) noexcept
	{
		if (this != &o)
		{
			release();
			ptr_ = o.ptr_;
			cap_ = o.cap_;
			o.ptr_ = NULL;
			o.cap_ = 0;
		}
		return *this;
	}

	void ensure(size_t n)
	{
		if (n <= cap_) return;
		release();
		if (n == 0) return;
		ptr_ = static_cast<T*>(detail::FftwAlloc<T>::alloc(n * sizeof(T)));
		if (ptr_ == NULL)
			REPORT_ERROR("relion_fftw::AlignedBuffer: fftw_malloc failed");
		cap_ = n;
	}

	void zero(size_t n)
	{
		ensure(n);
		if (n > 0) std::memset(ptr_, 0, n * sizeof(T));
	}

	void release()
	{
		if (ptr_ != NULL)
		{
			detail::FftwAlloc<T>::dealloc(ptr_);
			ptr_ = NULL;
			cap_ = 0;
		}
	}

	T* data() { return ptr_; }
	const T* data() const { return ptr_; }
	size_t capacity() const { return cap_; }

private:
	T* ptr_;
	size_t cap_;
};

// Thread-safe process-wide cache of 1-threaded SIMD-aligned 2D R2C/C2R plans.
// Callers MUST execute these plans on fftw_malloc-aligned buffers (e.g. AlignedBuffer).
// NOTE: C2R plans use FFTW_ESTIMATE (without FFTW_PRESERVE_INPUT), so execution
// clobbers the complex input buffer; callers with padded regions must zero-fill
// before each execute!
class AlignedPlanCache2D
{
public:
	static fftw_plan getR2C(int ny, int nx)
	{
		return instance().getOrCreate(true, ny, nx);
	}

	static fftw_plan getC2R(int ny, int nx)
	{
		return instance().getOrCreate(false, ny, nx);
	}

private:
	struct Key
	{
		bool is_r2c;
		int ny;
		int nx;
		bool operator<(const Key &o) const
		{
			if (is_r2c != o.is_r2c) return is_r2c < o.is_r2c;
			if (ny != o.ny) return ny < o.ny;
			return nx < o.nx;
		}
	};

	static AlignedPlanCache2D& instance()
	{
		static AlignedPlanCache2D cache;
		return cache;
	}

	fftw_plan getOrCreate(bool is_r2c, int ny, int nx)
	{
		const Key k{is_r2c, ny, nx};
		{
			std::lock_guard<std::mutex> lk(mu_);
			auto it = plans_.find(k);
			if (it != plans_.end())
				return it->second;
		}

		fftw_plan p = NULL;
		#pragma omp critical(FourierTransformer_fftw_plan)
		{
			std::lock_guard<std::mutex> lk(mu_);
			auto it = plans_.find(k);
			if (it != plans_.end())
			{
				p = it->second;
			}
			else
			{
				const int prev_fftw_threads = FourierTransformer::getFftwPlanThreads();
#if (defined(MKLFFT) || defined(HAVE_FFTW_THREADS)) && !defined(RELION_SINGLE_PRECISION)
				if (prev_fftw_threads != 1)
					fftw_plan_with_nthreads(1);
#elif defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
				fftw_plan_with_nthreads(1);
#endif
				struct RestoreFftwThreadsGuard
				{
					int prev;
					~RestoreFftwThreadsGuard()
					{
#if (defined(MKLFFT) || defined(HAVE_FFTW_THREADS)) && !defined(RELION_SINGLE_PRECISION)
						if (prev != 1)
							fftw_plan_with_nthreads(prev);
#else
						(void)prev;
#endif
					}
				} restore_guard{prev_fftw_threads};
				const size_t nreal = (size_t)ny * (size_t)nx;
				const size_t ncomp = (size_t)ny * (size_t)(nx / 2 + 1);
				double *rbuf = static_cast<double*>(fftw_malloc(nreal * sizeof(double)));
				fftw_complex *cbuf = static_cast<fftw_complex*>(fftw_malloc(ncomp * sizeof(fftw_complex)));
				if (rbuf == NULL || cbuf == NULL)
				{
					if (rbuf) fftw_free(rbuf);
					if (cbuf) fftw_free(cbuf);
					REPORT_ERROR("AlignedPlanCache2D: fftw_malloc failed during planning");
				}
				if (is_r2c)
					p = fftw_plan_dft_r2c_2d(ny, nx, rbuf, cbuf, FFTW_ESTIMATE);
				else
					p = fftw_plan_dft_c2r_2d(ny, nx, cbuf, rbuf, FFTW_ESTIMATE);
				fftw_free(rbuf);
				fftw_free(cbuf);
				if (p == NULL)
					REPORT_ERROR("AlignedPlanCache2D: fftw_plan_dft_2d failed");
				plans_[k] = p;
			}
		}
		return p;
	}

	~AlignedPlanCache2D()
	{
		// Intentionally leak plan handles at process exit to avoid static destruction
		// ordering hazards after fftw_cleanup_threads / OpenMP runtime teardown.
	}

	std::mutex mu_;
	std::map<Key, fftw_plan> plans_;
};

// Thread-safe process-wide cache of 1-threaded single-precision (float) 2D R2C/C2R plans.
// Exposes BOTH:
//  - getR2C / getC2R: 32-byte SIMD-aligned plans strictly for fftwf_malloc AlignedBuffer<float>/<fftwf_complex>.
//  - getUnalignedR2C / getUnalignedC2R: FFTW_UNALIGNED plans safe for MultidimArray<float>/<fComplex>
//    (glibc new[] is 16-byte aligned, preventing AVX2 SIGSEGV on unaligned buffers).
// NOTE: C2R plans use FFTW_ESTIMATE (without FFTW_PRESERVE_INPUT), so execution clobbers the complex input buffer.
class AlignedFloatPlanCache2D
{
public:
	static fftwf_plan getR2C(int ny, int nx)
	{
		return instance().getOrCreate(true, false, ny, nx);
	}

	static fftwf_plan getC2R(int ny, int nx)
	{
		return instance().getOrCreate(false, false, ny, nx);
	}

	static fftwf_plan getUnalignedR2C(int ny, int nx)
	{
		return instance().getOrCreate(true, true, ny, nx);
	}

	static fftwf_plan getUnalignedC2R(int ny, int nx)
	{
		return instance().getOrCreate(false, true, ny, nx);
	}

	// Exact NewFFT::FwdOnly scaling: divide every complex output by (float)(ny * nx).
	static void scaleFwdOnly(fftwf_complex *comp, int ny, int nx)
	{
		const float scale = static_cast<float>(static_cast<size_t>(ny) * static_cast<size_t>(nx));
		const size_t ncomp = static_cast<size_t>(ny) * static_cast<size_t>(nx / 2 + 1);
		for (size_t i = 0; i < ncomp; i++)
		{
			comp[i][0] /= scale;
			comp[i][1] /= scale;
		}
	}

	static void executeR2C(fftwf_plan plan, float *real_in, fftwf_complex *comp_out,
	                       int ny, int nx, bool normalize_fwd = true)
	{
		fftwf_execute_dft_r2c(plan, real_in, comp_out);
		if (normalize_fwd)
			scaleFwdOnly(comp_out, ny, nx);
	}

	static void executeC2R(fftwf_plan plan, fftwf_complex *comp_in, float *real_out)
	{
		fftwf_execute_dft_c2r(plan, comp_in, real_out);
	}

private:
	struct Key
	{
		bool is_r2c;
		bool unaligned;
		int ny;
		int nx;
		bool operator<(const Key &o) const
		{
			if (is_r2c != o.is_r2c) return is_r2c < o.is_r2c;
			if (unaligned != o.unaligned) return unaligned < o.unaligned;
			if (ny != o.ny) return ny < o.ny;
			return nx < o.nx;
		}
	};

	static AlignedFloatPlanCache2D& instance()
	{
		static AlignedFloatPlanCache2D cache;
		return cache;
	}

	fftwf_plan getOrCreate(bool is_r2c, bool unaligned, int ny, int nx)
	{
		const Key k{is_r2c, unaligned, ny, nx};
		{
			std::lock_guard<std::mutex> lk(mu_);
			auto it = plans_.find(k);
			if (it != plans_.end())
				return it->second;
		}

		fftwf_plan p = NULL;
		#pragma omp critical(FourierTransformer_fftw_plan)
		{
			std::lock_guard<std::mutex> lk(mu_);
			auto it = plans_.find(k);
			if (it != plans_.end())
			{
				p = it->second;
			}
			else
			{
				const int prev_fftw_threads = FourierTransformer::getFftwPlanThreads();
#if (defined(MKLFFT) || defined(HAVE_FFTW_THREADS)) && defined(RELION_SINGLE_PRECISION)
				if (prev_fftw_threads != 1)
					fftwf_plan_with_nthreads(1);
#elif defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
				fftwf_plan_with_nthreads(1);
#endif
				struct RestoreFftwfThreadsGuard
				{
					int prev;
					~RestoreFftwfThreadsGuard()
					{
#if (defined(MKLFFT) || defined(HAVE_FFTW_THREADS)) && defined(RELION_SINGLE_PRECISION)
						if (prev != 1)
							fftwf_plan_with_nthreads(prev);
#else
						(void)prev;
#endif
					}
				} restore_guard{prev_fftw_threads};

				const size_t nreal = static_cast<size_t>(ny) * static_cast<size_t>(nx);
				const size_t ncomp = static_cast<size_t>(ny) * static_cast<size_t>(nx / 2 + 1);
				float *rbuf = static_cast<float*>(fftwf_malloc(nreal * sizeof(float)));
				fftwf_complex *cbuf = static_cast<fftwf_complex*>(fftwf_malloc(ncomp * sizeof(fftwf_complex)));
				if (rbuf == NULL || cbuf == NULL)
				{
					if (rbuf) fftwf_free(rbuf);
					if (cbuf) fftwf_free(cbuf);
					REPORT_ERROR("AlignedFloatPlanCache2D: fftwf_malloc failed during planning");
				}
				const unsigned int flags = FFTW_ESTIMATE | (unaligned ? FFTW_UNALIGNED : 0u);
				if (is_r2c)
					p = fftwf_plan_dft_r2c_2d(ny, nx, rbuf, cbuf, flags);
				else
					p = fftwf_plan_dft_c2r_2d(ny, nx, cbuf, rbuf, flags);
				fftwf_free(rbuf);
				fftwf_free(cbuf);
				if (p == NULL)
					REPORT_ERROR("AlignedFloatPlanCache2D: fftwf_plan_dft_2d failed");
				plans_[k] = p;
			}
		}
		return p;
	}

	~AlignedFloatPlanCache2D()
	{
		// Intentionally leak plan handles at process exit to avoid static destruction
		// ordering hazards after fftwf_cleanup_threads / OpenMP runtime teardown.
	}

	std::mutex mu_;
	std::map<Key, fftwf_plan> plans_;
};

} // namespace relion_fftw

#endif // RELION_FFTW_PLAN_CACHE_H_
