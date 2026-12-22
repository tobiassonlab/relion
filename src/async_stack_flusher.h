// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Bounded multi-threaded async .mrcs + companion .star output flusher.
 *
 * Designed for Extract, Subtract, and Bayesian Polishing on slow NFS/NAS:
 *   - Overlaps per-micrograph .mrcs + .star NFS flushes behind GPU/CPU compute.
 *   - Uses 2-4 parallel writer threads on remote NFS/SMB mounts (1 on local NVMe).
 *   - Enforces strict --only_do_unfinished crash-safety invariant:
 *     .mrcs close(fd) == 0 & rename() ALWAYS complete BEFORE companion .star rename().
 *   - Bounded in-flight RAM budget with CV backpressure (never spikes RAM).
 *   - Thread-safe exception capture + guaranteed thread join on destruction/abort.
 *
 ***************************************************************************/
#ifndef RELION_ASYNC_STACK_FLUSHER_H_
#define RELION_ASYNC_STACK_FLUSHER_H_

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <mutex>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <string>
#include <thread>
#include <vector>

#include "src/mrcs_writer.h"

namespace relion_io {

class AsyncStackFlusher
{
public:
	struct Job
	{
		std::string fn_mrcs;
		int nx = 0;
		int ny = 0;
		int nz = 0;
		double angpix = 1.0;
		bool write_float16 = false;
		std::vector<unsigned char> payload;
		double amin = 0.0;
		double amax = 0.0;
		double amean = 0.0;
		double arms = 0.0;

		// Optional companion STAR written strictly AFTER .mrcs close+rename succeeds
		std::string fn_star;
		std::string star_bytes;
	};

	AsyncStackFlusher(int num_workers = 1, size_t max_queued_bytes = 0)
		: stop_(false), abort_(false), active_(0), queued_bytes_(0)
	{
		if (num_workers < 1) num_workers = 1;
		if (num_workers > 4) num_workers = 4;
		if (max_queued_bytes == 0)
		{
			const uint64_t avail = getAvailableRamBytes();
			max_queued_bytes = static_cast<size_t>(std::min<uint64_t>(2ULL << 30, std::max<uint64_t>(256ULL << 20, avail / 8ULL)));
		}
		max_queued_bytes_ = max_queued_bytes;
		workers_.reserve(static_cast<size_t>(num_workers));
		for (int i = 0; i < num_workers; i++)
			workers_.emplace_back(&AsyncStackFlusher::workerLoop, this);
	}

	~AsyncStackFlusher()
	{
		shutdownAndJoin();
	}

	AsyncStackFlusher(const AsyncStackFlusher &) = delete;
	AsyncStackFlusher &operator=(const AsyncStackFlusher &) = delete;

	void enqueue(Job &&job)
	{
		const size_t jbytes = job.payload.size() + job.star_bytes.size();
		std::exception_ptr pending_err;
		{
			std::unique_lock<std::mutex> lk(mu_);
			cv_space_.wait(lk, [&]() {
				return abort_ || err_ != nullptr ||
				       (queued_bytes_ + jbytes <= max_queued_bytes_) ||
				       (q_.empty() && active_ == 0);
			});
			if (err_)
			{
				// Keep err_ sticky so concurrent producers & final flush/finishAndJoin all observe it!
				pending_err = err_;
			}
			else if (!abort_ && !stop_)
			{
				queued_bytes_ += jbytes;
				q_.push_back(std::move(job));
			}
		}
		if (pending_err)
			std::rethrow_exception(pending_err);
		cv_work_.notify_one();
	}

	// Wait for all queued & active jobs to complete and rethrow first worker error if any.
	void flush()
	{
		std::exception_ptr pending_err;
		{
			std::unique_lock<std::mutex> lk(mu_);
			cv_done_.wait(lk, [&]() { return (q_.empty() || abort_) && active_ == 0; });
			pending_err = err_;
		}
		if (pending_err)
			std::rethrow_exception(pending_err);
	}

	// Cancel pending jobs cleanly and join all worker threads (safe to call multiple times).
	void shutdownAndJoin()
	{
		{
			std::lock_guard<std::mutex> lk(mu_);
			stop_ = true;
			abort_ = true;
			q_.clear();
			queued_bytes_ = 0;
		}
		cv_work_.notify_all();
		cv_space_.notify_all();
		cv_done_.notify_all();
		for (auto &t : workers_)
		{
			if (t.joinable())
				t.join();
		}
		workers_.clear();
	}

	// Drain all queued jobs and then stop & join workers.
	void finishAndJoin()
	{
		std::exception_ptr pending_err;
		{
			std::lock_guard<std::mutex> lk(mu_);
			stop_ = true;
		}
		cv_work_.notify_all();
		for (auto &t : workers_)
		{
			if (t.joinable())
				t.join();
		}
		workers_.clear();
		{
			std::lock_guard<std::mutex> lk(mu_);
			pending_err = err_;
		}
		if (pending_err)
			std::rethrow_exception(pending_err);
	}

private:
	void workerLoop()
	{
#ifdef _OPENMP
		omp_set_num_threads(1);
#endif
		for (;;)
		{
			Job job;
			size_t jbytes = 0;
			{
				std::unique_lock<std::mutex> lk(mu_);
				cv_work_.wait(lk, [&]() { return abort_ || stop_ || !q_.empty(); });
				if (abort_ || (stop_ && q_.empty()))
					return;
				job = std::move(q_.front());
				q_.pop_front();
				jbytes = job.payload.size() + job.star_bytes.size();
				active_++;
			}

			std::exception_ptr cur_err;
			try
			{
				// 1. Write complete contiguous .mrcs stack and strictly verify close(fd) == 0 & rename() FIRST
				MrcsBufferedStackWriter::writeFullStack(
					job.fn_mrcs,
					job.nx, job.ny, job.nz,
					job.angpix, job.write_float16,
					job.payload.data(), job.payload.size(),
					job.amin, job.amax, job.amean, job.arms);
				job.payload.clear();
				job.payload.shrink_to_fit();

				// 2. ONLY AFTER .mrcs succeeded, atomically write & rename companion .star!
				if (!job.fn_star.empty())
				{
					writeBytesAtomically(job.fn_star, job.star_bytes.data(), job.star_bytes.size());
					job.star_bytes.clear();
					job.star_bytes.shrink_to_fit();
				}
			}
			catch (...)
			{
				cur_err = std::current_exception();
			}

			{
				std::lock_guard<std::mutex> lk(mu_);
				active_--;
				queued_bytes_ = (queued_bytes_ >= jbytes) ? (queued_bytes_ - jbytes) : 0;
				if (cur_err && !err_)
				{
					err_ = cur_err;
					abort_ = true;
				}
			}
			cv_space_.notify_all();
			cv_done_.notify_all();
		}
	}

	std::mutex mu_;
	std::condition_variable cv_work_;
	std::condition_variable cv_space_;
	std::condition_variable cv_done_;
	std::deque<Job> q_;
	std::vector<std::thread> workers_;
	bool stop_;
	bool abort_;
	int active_;
	size_t queued_bytes_;
	size_t max_queued_bytes_;
	std::exception_ptr err_;
};

} // namespace relion_io

#endif // RELION_ASYNC_STACK_FLUSHER_H_
