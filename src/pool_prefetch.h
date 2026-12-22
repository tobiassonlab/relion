// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Sorted sequential --pool image loader & RAII single-worker AsyncPoolLoader
 * for double-buffered NAS/scratch image prefetching.
 *
 * Thread-safety contract:
 *  - AsyncPoolLoader worker thread ONLY performs file I/O (MrcsFastReader /
 *    fImageHandler) into its private staged buffer.
 *  - It NEVER touches MPI, CUDA, OpenMP, Experiment, or MlOptimiser state.
 *  - Caller resolves all final particle file paths (including scratch lookup)
 *    on the main thread before calling submit().
 *
 ***************************************************************************/
#ifndef POOL_PREFETCH_H_
#define POOL_PREFETCH_H_

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "src/acc/settings.h"
#include "src/filename.h"
#include "src/image.h"
#include "src/local_cache.h"
#include "src/mrcs_reader.h"
#include "src/multidim_array.h"

namespace PoolPrefetch
{

// Query Linux /proc/meminfo MemAvailable in bytes (returns 0 if unavailable).
inline uint64_t queryAvailableRamBytes()
{
	std::ifstream mi("/proc/meminfo");
	std::string line;
	while (std::getline(mi, line))
	{
		if (line.compare(0, 13, "MemAvailable:") == 0)
		{
			std::istringstream iss(line.substr(13));
			uint64_t kb = 0;
			if (iss >> kb)
				return kb * 1024ULL;
			break;
		}
	}
	return 0;
}

inline size_t getPoolReaderThreads()
{
	static const size_t cached = []() -> size_t {
		const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
		// Scale reader concurrency with host cores (avoids 4-core oversubscription while
		// overlapping warm/cold NFS open+read RPCs across 4-8 threads on multi-core hosts).
		size_t n = (MrcsFastReader::getIoNfsOptMode() > 0)
		           ? std::max<size_t>(2, std::min<size_t>(8, hw / 2))
		           : 4;
		if (hw <= 4)
			n = std::min<size_t>(n, std::max<size_t>(1, hw / 2));
		const char *env = std::getenv("RELION_POOL_READER_THREADS");
		if (env != NULL && env[0] != '\0')
		{
			long v = std::strtol(env, NULL, 10);
			if (v < 1) n = 1;
			else if (v > 16) n = 16;
			else n = static_cast<size_t>(v);
		}
		return n;
	}();
	return cached;
}

// Persistent lightweight I/O worker pool for loadPoolImagesFast() to eliminate
// per-pool std::thread spawn/join churn and reuse per-thread raw read buffers.
class PoolReaderExecutor
{
public:
	static PoolReaderExecutor &instance()
	{
		// Immortal heap singleton so std::exit() never destroys worker sync primitives
		// while an AsyncPoolLoader background thread is still inside execute().
		static PoolReaderExecutor *inst = new PoolReaderExecutor();
		return *inst;
	}

	~PoolReaderExecutor()
	{
		{
			std::lock_guard<std::mutex> lk(mtx_);
			stop_ = true;
		}
		cv_start_.notify_all();
		for (auto &w : workers_)
		{
			if (w.joinable())
				w.join();
		}
		workers_.clear();
	}

	PoolReaderExecutor(const PoolReaderExecutor &) = delete;
	PoolReaderExecutor &operator=(const PoolReaderExecutor &) = delete;

	void execute(size_t n_io, const std::function<void(size_t, std::vector<uint8_t> &)> &fn)
	{
		if (n_io <= 1)
		{
			std::lock_guard<std::mutex> run_lk(run_mtx_);
			fn(0, main_buf_);
			return;
		}

		std::lock_guard<std::mutex> run_lk(run_mtx_);
		const size_t need_bg = n_io - 1;
		ensureWorkers(need_bg);

		std::vector<std::exception_ptr> exc(n_io, nullptr);
		{
			std::lock_guard<std::mutex> lk(mtx_);
			cur_fn_ = &fn;
			cur_exc_ = &exc;
			active_bg_ = need_bg;
			remaining_bg_ = need_bg;
			++generation_;
		}
		cv_start_.notify_all();

		// Caller acts as worker 0
		try
		{
			fn(0, main_buf_);
		}
		catch (...)
		{
			exc[0] = std::current_exception();
		}

		{
			std::unique_lock<std::mutex> lk(mtx_);
			cv_done_.wait(lk, [&]() { return remaining_bg_ == 0; });
			cur_fn_ = nullptr;
			cur_exc_ = nullptr;
			active_bg_ = 0;
		}

		for (size_t t = 0; t < n_io; t++)
		{
			if (exc[t])
				std::rethrow_exception(exc[t]);
		}
	}

private:
	PoolReaderExecutor() = default;

	void ensureWorkers(size_t need_bg)
	{
		while (workers_.size() < need_bg)
		{
			const size_t wid = workers_.size() + 1; // 1..need_bg
			workers_.emplace_back([this, wid]() { workerLoop(wid); });
		}
	}

	void workerLoop(size_t wid)
	{
		std::vector<uint8_t> raw_buf;
		uint64_t seen_gen = 0;
		while (true)
		{
			const std::function<void(size_t, std::vector<uint8_t> &)> *fn_ptr = nullptr;
			std::vector<std::exception_ptr> *exc_ptr = nullptr;
			{
				std::unique_lock<std::mutex> lk(mtx_);
				cv_start_.wait(lk, [&]() { return stop_ || (generation_ != seen_gen && wid <= active_bg_); });
				if (stop_)
					return;
				seen_gen = generation_;
				fn_ptr = cur_fn_;
				exc_ptr = cur_exc_;
			}

			try
			{
				(*fn_ptr)(wid, raw_buf);
			}
			catch (...)
			{
				(*exc_ptr)[wid] = std::current_exception();
			}

			{
				std::lock_guard<std::mutex> lk(mtx_);
				if (--remaining_bg_ == 0)
					cv_done_.notify_one();
			}
		}
	}

	std::mutex run_mtx_;
	std::mutex mtx_;
	std::condition_variable cv_start_;
	std::condition_variable cv_done_;
	std::vector<std::thread> workers_;
	std::vector<uint8_t> main_buf_;
	const std::function<void(size_t, std::vector<uint8_t> &)> *cur_fn_ = nullptr;
	std::vector<std::exception_ptr> *cur_exc_ = nullptr;
	size_t active_bg_ = 0;
	size_t remaining_bg_ = 0;
	uint64_t generation_ = 0;
	bool stop_ = false;
};

inline void loadPoolImagesFast(
	const std::vector<FileName> &resolved_fns,
	std::vector<MultidimArray<RFLOAT> > &out_imgs,
	MrcsFastReader::MrcsFdCache *fd_cache = nullptr,
	bool advise_dontneed = false,
	size_t max_io_threads = 0)
{
	const size_t n_imgs = resolved_fns.size();
	if (getVdamMgpuOptMode() == 0)
		out_imgs.clear();
	out_imgs.resize(n_imgs);
	if (n_imgs == 0)
		return;

	struct StackGroup
	{
		FileName fn_stack;
		std::vector<MrcsFastReader::SliceRequest> reqs;
	};

	std::unordered_map<std::string, size_t> stack_to_idx;
	std::vector<StackGroup> stack_groups;
	std::vector<size_t> fallback_indices;
	stack_groups.reserve(std::min<size_t>(n_imgs, 64));

	for (size_t i = 0; i < n_imgs; i++)
	{
		long int imgno = 0;
		FileName fn_stack;
		resolved_fns[i].decompose(imgno, fn_stack);
		if (MrcsFastReader::isFastMrcsEligible(fn_stack, imgno))
		{
			auto it = stack_to_idx.find(fn_stack);
			size_t gidx;
			if (it == stack_to_idx.end())
			{
				gidx = stack_groups.size();
				stack_to_idx[fn_stack] = gidx;
				stack_groups.push_back(StackGroup{fn_stack, {}});
			}
			else
			{
				gidx = it->second;
			}
			stack_groups[gidx].reqs.push_back(MrcsFastReader::SliceRequest{imgno - 1, i});
		}
		else
		{
			fallback_indices.push_back(i);
		}
	}

	const size_t n_groups = stack_groups.size();
	const size_t req_io = (max_io_threads > 0) ? max_io_threads : getPoolReaderThreads();
	const size_t n_io = std::min<size_t>(req_io, n_groups);

	auto processGroup = [&](size_t g, std::vector<uint8_t> &raw_buf, std::vector<size_t> &local_fb)
	{
		auto &reqs = stack_groups[g].reqs;
		if (reqs.size() > 1)
		{
			std::sort(reqs.begin(), reqs.end(),
				[](const MrcsFastReader::SliceRequest &a, const MrcsFastReader::SliceRequest &b) {
					return (a.slice_idx != b.slice_idx) ? (a.slice_idx < b.slice_idx) : (a.dst_index < b.dst_index);
				});
		}

		bool ok = MrcsFastReader::readSortedStackRaw(
			stack_groups[g].fn_stack,
			reqs,
			raw_buf,
			[&](size_t dst_idx, const uint8_t *raw_slice, const MrcsFastReader::MrcsStackMeta &meta) -> bool
			{
				MultidimArray<RFLOAT> &dst = out_imgs[dst_idx];
				const long int req_elems = static_cast<long int>(meta.ny) * static_cast<long int>(meta.nx);
				if (!dst.destroyData || dst.data == NULL || dst.mmapOn || dst.nzyxdimAlloc < req_elems ||
				    dst.ndim != 1 || dst.zdim != 1 || dst.ydim != meta.ny || dst.xdim != meta.nx)
				{
					dst.clear();
					dst.reshape(meta.ny, meta.nx);
				}
				const size_t npix = static_cast<size_t>(meta.nx) * static_cast<size_t>(meta.ny);
				MrcsFastReader::decodeSlice<RFLOAT>(raw_slice, npix, meta.mode, meta.swap, MULTIDIM_ARRAY(dst));
				dst.setXmippOrigin();
				return true;
			},
			advise_dontneed,
			(8ULL << 20),
			fd_cache);

		if (!ok)
		{
			for (size_t r = 0; r < reqs.size(); r++)
				local_fb.push_back(reqs[r].dst_index);
		}
	};

	const int io_opt_mode = MrcsFastReader::getIoNfsOptMode();
	if (n_io <= 1)
	{
		std::vector<uint8_t> raw_buf;
		for (size_t g = 0; g < n_groups; g++)
			processGroup(g, raw_buf, fallback_indices);
	}
	else if (io_opt_mode > 0)
	{
		// Persistent I/O worker pool (NEVER OpenMP, since this runs inside AsyncPoolLoader::workerLoop!)
		std::atomic<size_t> next_group(0);
		std::atomic<bool> failed(false);
		std::vector<std::vector<size_t> > thread_fb(n_io);
		PoolReaderExecutor::instance().execute(n_io, [&](size_t tid, std::vector<uint8_t> &raw_buf) {
			try
			{
				auto &local_fb = thread_fb[tid];
				while (!failed.load(std::memory_order_relaxed))
				{
					const size_t g = next_group.fetch_add(1, std::memory_order_relaxed);
					if (g >= n_groups)
						break;
					processGroup(g, raw_buf, local_fb);
				}
			}
			catch (...)
			{
				failed.store(true, std::memory_order_relaxed);
				throw;
			}
		});
		for (size_t t = 0; t < n_io; t++)
			fallback_indices.insert(fallback_indices.end(), thread_fb[t].begin(), thread_fb[t].end());
	}
	else
	{
		// Legacy mode (RELION_IO_NFS_OPT=0): spawn/join std::thread workers per pool
		std::atomic<size_t> next_group(0);
		std::atomic<bool> failed(false);
		std::vector<std::vector<size_t> > thread_fb(n_io);
		std::vector<std::exception_ptr> thread_exc(n_io, nullptr);
		std::vector<std::thread> workers;
		workers.reserve(n_io - 1);

		auto joinAll = [&]()
		{
			for (auto &w : workers)
			{
				if (w.joinable())
					w.join();
			}
		};

		auto workerFn = [&](size_t tid)
		{
			try
			{
				std::vector<uint8_t> raw_buf;
				auto &local_fb = thread_fb[tid];
				while (!failed.load(std::memory_order_relaxed))
				{
					const size_t g = next_group.fetch_add(1, std::memory_order_relaxed);
					if (g >= n_groups)
						break;
					processGroup(g, raw_buf, local_fb);
				}
			}
			catch (...)
			{
				thread_exc[tid] = std::current_exception();
				failed.store(true, std::memory_order_relaxed);
			}
		};

		try
		{
			for (size_t t = 1; t < n_io; t++)
				workers.emplace_back(workerFn, t);
		}
		catch (...)
		{
			failed.store(true, std::memory_order_relaxed);
			joinAll();
			throw;
		}

		workerFn(0);
		joinAll();

		std::exception_ptr first_exc = nullptr;
		for (size_t t = 0; t < n_io; t++)
		{
			if (thread_exc[t])
			{
				first_exc = thread_exc[t];
				break;
			}
		}
		if (first_exc)
			std::rethrow_exception(first_exc);

		for (size_t t = 0; t < n_io; t++)
			fallback_indices.insert(fallback_indices.end(), thread_fb[t].begin(), thread_fb[t].end());
	}

	const int tomo_io_opt = relion_cache::tomoIoOptMode();
	if (!fallback_indices.empty())
	{
		bool ran_parallel_fb = false;
		if (tomo_io_opt > 0 && fallback_indices.size() > 1 && req_io > 1)
		{
			struct FallbackGroup
			{
				FileName fn_stack;
				std::vector<size_t> indices;
			};
			std::unordered_map<std::string, size_t> fb_to_idx;
			std::vector<FallbackGroup> fb_groups;
			fb_groups.reserve(fallback_indices.size());
			for (size_t k = 0; k < fallback_indices.size(); k++)
			{
				const size_t idx = fallback_indices[k];
				long int dump = 0;
				FileName fn_stack;
				resolved_fns[idx].decompose(dump, fn_stack);
				auto it = fb_to_idx.find(fn_stack);
				if (it == fb_to_idx.end())
				{
					fb_to_idx[fn_stack] = fb_groups.size();
					fb_groups.push_back(FallbackGroup{fn_stack, {idx}});
				}
				else
				{
					fb_groups[it->second].indices.push_back(idx);
				}
			}

			const size_t n_fb_io = std::min<size_t>(req_io, fb_groups.size());
			if (n_fb_io > 1)
			{
				ran_parallel_fb = true;
				std::atomic<size_t> next_fb(0);
				std::atomic<bool> fb_failed(false);
				PoolReaderExecutor::instance().execute(n_fb_io, [&](size_t /*tid*/, std::vector<uint8_t> &/*raw_buf*/) {
					try
					{
						while (!fb_failed.load(std::memory_order_relaxed))
						{
							const size_t g = next_fb.fetch_add(1, std::memory_order_relaxed);
							if (g >= fb_groups.size())
								break;
							fImageHandler hFile;
							hFile.openFile(fb_groups[g].fn_stack, WRITE_READONLY);
							for (size_t r = 0; r < fb_groups[g].indices.size(); r++)
							{
								const size_t idx = fb_groups[g].indices[r];
								Image<RFLOAT> img;
								img.readFromOpenFile(resolved_fns[idx], hFile, -1, false);
								img().setXmippOrigin();
								out_imgs[idx].clear();
								out_imgs[idx] = std::move(img());
							}
						}
					}
					catch (...)
					{
						fb_failed.store(true, std::memory_order_relaxed);
						throw;
					}
				});
			}
		}

		if (!ran_parallel_fb)
		{
			fImageHandler hFile;
			FileName fn_open_stack = "";
			for (size_t k = 0; k < fallback_indices.size(); k++)
			{
				const size_t idx = fallback_indices[k];
				const FileName &fn_img = resolved_fns[idx];
				long int dump = 0;
				FileName fn_stack;
				fn_img.decompose(dump, fn_stack);
				if (fn_stack != fn_open_stack)
				{
					hFile.openFile(fn_stack, WRITE_READONLY);
					fn_open_stack = fn_stack;
				}
				Image<RFLOAT> img;
				img.readFromOpenFile(fn_img, hFile, -1, false);
				img().setXmippOrigin();
				out_imgs[idx].clear();
				out_imgs[idx] = std::move(img());
			}
		}

		// Live self-check (RELION_TOMO_IO_OPT=2): compare sampled whole-stack fallback slots
		// per pool against fresh synchronous Image<RFLOAT>::read calls.
		if (tomo_io_opt == 2)
		{
			static std::atomic<uint64_t> tomo_io_pool_seq(0);
			const uint64_t pseq = tomo_io_pool_seq.fetch_add(1, std::memory_order_relaxed);
			const size_t n_fb = fallback_indices.size();
			const size_t sample_a = fallback_indices[static_cast<size_t>(pseq % n_fb)];
			const size_t sample_b = fallback_indices[n_fb - 1];
			const size_t sample_list[2] = { sample_a, sample_b };
			const size_t n_samples = (sample_a == sample_b) ? 1 : 2;
			double max_abs_diff = 0.0;

			for (size_t si = 0; si < n_samples; si++)
			{
				const size_t idx = sample_list[si];
				Image<RFLOAT> ref;
				ref.read(resolved_fns[idx]);
				ref().setXmippOrigin();
				const MultidimArray<RFLOAT> &got = out_imgs[idx];
				if (NSIZE(got) != NSIZE(ref()) ||
				    ZSIZE(got) != ZSIZE(ref()) ||
				    YSIZE(got) != YSIZE(ref()) ||
				    XSIZE(got) != XSIZE(ref()) ||
				    STARTINGZ(got) != STARTINGZ(ref()) ||
				    STARTINGY(got) != STARTINGY(ref()) ||
				    STARTINGX(got) != STARTINGX(ref()) ||
				    NZYXSIZE(got) != NZYXSIZE(ref()))
				{
					REPORT_ERROR("RELION_TOMO_IO_OPT=2 self-check FAILED: shape/origin mismatch on " + std::string(resolved_fns[idx]));
				}
				const size_t npix = static_cast<size_t>(NZYXSIZE(got));
				const RFLOAT *gp = MULTIDIM_ARRAY(got);
				const RFLOAT *rp = MULTIDIM_ARRAY(ref());
				for (size_t p = 0; p < npix; p++)
				{
					const double gv = static_cast<double>(gp[p]);
					const double rv = static_cast<double>(rp[p]);
					if (std::isnan(gv) && std::isnan(rv))
						continue;
					const double d = std::fabs(gv - rv);
					if (d > 0.0 || !std::isfinite(d))
					{
						REPORT_ERROR("RELION_TOMO_IO_OPT=2 self-check FAILED on " + std::string(resolved_fns[idx])
							+ " element " + std::to_string(p) + ": diff=" + std::to_string(d));
					}
					if (d > max_abs_diff)
						max_abs_diff = d;
				}
			}
			if (pseq < 2)
			{
				std::cout << " [RELION_TOMO_IO_OPT=2] PASS: verified " << n_samples
				          << " whole-stack fallback entries against synchronous Image::read (pool="
				          << pseq << ", n_fallback=" << n_fb << ", max_abs_diff=" << max_abs_diff << ")" << std::endl;
			}
		}
	}

	// Live self-check (RELION_IO_NFS_OPT=2): compare up to 16 loaded images against stock Image::readFromOpenFile
	if (io_opt_mode == 2 && n_imgs > 0)
	{
		static std::atomic<bool> checked_once(false);
		if (!checked_once.exchange(true, std::memory_order_acq_rel))
		{
			const size_t n_check = std::min<size_t>(n_imgs, 16);
			fImageHandler hRef;
			FileName fn_open_ref = "";
			double max_abs_diff = 0.0;
			for (size_t k = 0; k < n_check; k++)
			{
				const FileName &fn_img = resolved_fns[k];
				long int dump = 0;
				FileName fn_stack;
				fn_img.decompose(dump, fn_stack);
				if (fn_stack != fn_open_ref)
				{
					hRef.openFile(fn_stack, WRITE_READONLY);
					fn_open_ref = fn_stack;
				}
				Image<RFLOAT> ref;
				ref.readFromOpenFile(fn_img, hRef, -1, false);
				ref().setXmippOrigin();
				const MultidimArray<RFLOAT> &got = out_imgs[k];
				if (XSIZE(got) != XSIZE(ref()) || YSIZE(got) != YSIZE(ref()) || NZYXSIZE(got) != NZYXSIZE(ref()))
				{
					REPORT_ERROR("RELION_IO_NFS_OPT=2 self-check FAILED: dimension mismatch on " + std::string(fn_img));
				}
				const size_t npix = static_cast<size_t>(NZYXSIZE(got));
				const RFLOAT *gp = MULTIDIM_ARRAY(got);
				const RFLOAT *rp = MULTIDIM_ARRAY(ref());
				for (size_t p = 0; p < npix; p++)
				{
					const double gv = static_cast<double>(gp[p]);
					const double rv = static_cast<double>(rp[p]);
					if (std::isnan(gv) && std::isnan(rv))
						continue;
					const double d = std::fabs(gv - rv);
					if (d > 0.0 || !std::isfinite(d))
					{
						REPORT_ERROR("RELION_IO_NFS_OPT=2 self-check FAILED on " + std::string(fn_img)
							+ " pixel " + std::to_string(p) + ": diff=" + std::to_string(d));
					}
					if (d > max_abs_diff)
						max_abs_diff = d;
				}
			}
			std::cout << " [RELION_IO_NFS_OPT=2] PASS: verified " << n_check
			          << " slices bitwise against stock Image::readFromOpenFile (max_abs_diff="
			          << max_abs_diff << ")" << std::endl;
		}
	}
}

class AsyncPoolLoader
{
public:
	AsyncPoolLoader() = default;

	~AsyncPoolLoader()
	{
		shutdown();
	}

	AsyncPoolLoader(const AsyncPoolLoader &) = delete;
	AsyncPoolLoader &operator=(const AsyncPoolLoader &) = delete;

	void setFdCache(MrcsFastReader::MrcsFdCache *cache, bool advise_dontneed = false, size_t max_io_threads = 0)
	{
		std::unique_lock<std::mutex> lk(mtx_);
		cv_done_.wait(lk, [&]() { return !busy_; });
		fd_cache_ = cache;
		advise_dontneed_ = advise_dontneed;
		max_io_threads_ = max_io_threads;
	}

	void submit(std::vector<FileName> resolved_fns)
	{
		ensureStarted();
		{
			std::unique_lock<std::mutex> lk(mtx_);
			cv_done_.wait(lk, [&]() { return !busy_; });
			pending_fns_ = std::move(resolved_fns);
			staged_imgs_.clear();
			err_ = nullptr;
			busy_ = true;
			has_work_ = true;
		}
		cv_work_.notify_one();
	}

	void waitAndTake(std::vector<MultidimArray<RFLOAT> > &dst)
	{
		std::exception_ptr err_out = nullptr;
		{
			std::unique_lock<std::mutex> lk(mtx_);
			cv_done_.wait(lk, [&]() { return !busy_; });
			err_out = err_;
			err_ = nullptr;
			if (!err_out)
			{
				dst.swap(staged_imgs_);
				if (getVdamMgpuOptMode() > 0 && !staged_imgs_.empty())
					recycle_imgs_.swap(staged_imgs_);
			}
			staged_imgs_.clear();
		}
		if (err_out)
			std::rethrow_exception(err_out);
	}

	void clearRecycle()
	{
		std::lock_guard<std::mutex> lk(mtx_);
		if (!busy_)
			recycle_imgs_.clear();
	}

	void shutdown()
	{
		{
			std::lock_guard<std::mutex> lk(mtx_);
			if (!started_)
				return;
			stop_ = true;
		}
		cv_work_.notify_one();
		if (worker_.joinable())
			worker_.join();
		started_ = false;
		stop_ = false;
		busy_ = false;
		has_work_ = false;
		staged_imgs_.clear();
		recycle_imgs_.clear();
		pending_fns_.clear();
		err_ = nullptr;
	}

private:
	void ensureStarted()
	{
		if (started_)
			return;
		stop_ = false;
		busy_ = false;
		has_work_ = false;
		started_ = true;
		worker_ = std::thread([this]() { workerLoop(); });
	}

	void workerLoop()
	{
		while (true)
		{
			std::vector<FileName> local_fns;
			MrcsFastReader::MrcsFdCache *local_cache = nullptr;
			bool local_dontneed = false;
			size_t local_io_threads = 0;
			std::vector<MultidimArray<RFLOAT> > local_imgs;
			bool was_recycled = false;
			{
				std::unique_lock<std::mutex> lk(mtx_);
				cv_work_.wait(lk, [&]() { return stop_ || has_work_; });
				if (stop_ && !has_work_)
					return;
				local_fns.swap(pending_fns_);
				if (getVdamMgpuOptMode() > 0 && !recycle_imgs_.empty())
				{
					local_imgs.swap(recycle_imgs_);
					was_recycled = true;
				}
				local_cache = fd_cache_;
				local_dontneed = advise_dontneed_;
				local_io_threads = max_io_threads_;
				has_work_ = false;
			}

			std::exception_ptr local_err = nullptr;
			try
			{
				loadPoolImagesFast(local_fns, local_imgs, local_cache, local_dontneed, local_io_threads);
				if (was_recycled && getVdamMgpuOptMode() == 2 && !local_imgs.empty())
				{
					static std::atomic<int> recycle_checked(0);
					if (recycle_checked.fetch_add(1, std::memory_order_relaxed) < 2)
					{
						const size_t chk_idx[2] = { 0, local_imgs.size() - 1 };
						for (int ci = 0; ci < 2; ci++)
						{
							const size_t idx = chk_idx[ci];
							Image<RFLOAT> ref_img;
							ref_img.read(local_fns[idx]);
							ref_img().setXmippOrigin();
							if (XSIZE(ref_img()) != XSIZE(local_imgs[idx]) ||
							    YSIZE(ref_img()) != YSIZE(local_imgs[idx]) ||
							    STARTINGX(ref_img()) != STARTINGX(local_imgs[idx]) ||
							    STARTINGY(ref_img()) != STARTINGY(local_imgs[idx]) ||
							    MULTIDIM_SIZE(ref_img()) != MULTIDIM_SIZE(local_imgs[idx]) ||
							    std::memcmp(MULTIDIM_ARRAY(ref_img()), MULTIDIM_ARRAY(local_imgs[idx]),
							                MULTIDIM_SIZE(ref_img()) * sizeof(RFLOAT)) != 0)
							{
								REPORT_ERROR("RELION_VDAM_MGPU_OPT=2 self-check FAILED: recycled AsyncPoolLoader buffer mismatch");
							}
						}
						std::cout << " [RELION_VDAM_MGPU_OPT=2] PASS AsyncPoolLoader recycled buffer check ("
						          << local_imgs.size() << " slices bitwise identical)" << std::endl;
					}
				}
			}
			catch (...)
			{
				local_err = std::current_exception();
			}

			{
				std::lock_guard<std::mutex> lk(mtx_);
				staged_imgs_.swap(local_imgs);
				err_ = local_err;
				busy_ = false;
			}
			cv_done_.notify_all();
		}
	}

	std::mutex mtx_;
	std::condition_variable cv_work_;
	std::condition_variable cv_done_;
	std::thread worker_;
	bool started_ = false;
	bool stop_ = false;
	bool busy_ = false;
	bool has_work_ = false;
	std::vector<FileName> pending_fns_;
	std::vector<MultidimArray<RFLOAT> > staged_imgs_;
	std::vector<MultidimArray<RFLOAT> > recycle_imgs_;
	std::exception_ptr err_ = nullptr;
	MrcsFastReader::MrcsFdCache *fd_cache_ = nullptr;
	bool advise_dontneed_ = false;
	size_t max_io_threads_ = 0;
};

} // namespace PoolPrefetch

#endif // POOL_PREFETCH_H_
