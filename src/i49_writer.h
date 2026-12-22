// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef I49_WRITER_H_
#define I49_WRITER_H_
// Asynchronous background writer for per-iteration 2D/3D reference maps (_classNNN.mrc,
// _bodyNNN.mrc, _unfil.mrc) and serialized STAR checkpoints (_data.star, _optimiser.star,
// _model.star, _sampling.star).
//
// Runtime toggles:
//   RELION_I49_ASYNCWRITE=0  -> disable all async writes (fully synchronous)
//   RELION_ASYNC_3D_WRITE=0  -> v5.0.3 behavior (2D VDAM + Refine3D half-maps only)
//   RELION_ASYNC_3D_WRITE=1  -> v5.0.4 default (adds Class3D/MultiBody maps, _unfil.mrc, STAR checkpoints)
//   RELION_ASYNC_3D_WRITE=2  -> live self-check (verifies every async-written .mrc and .star byte-for-byte)
//   RELION_ASYNC_WRITE_MAX_MB -> bounded in-flight RAM budget (default 2048 MiB)
#include "src/image.h"
#include "src/mrcs_writer.h"
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <iterator>
#include <mutex>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace i49w {

inline bool poolOn()   // RELION_I49_WRITERPOOL=0: a new image per map
{
	static const bool on = [] { const char *e = std::getenv("RELION_I49_WRITERPOOL"); return !(e != NULL && e[0] == '0'); }();
	return on;
}

inline int async3dMode()
{
	static const int mode = []() -> int {
		const char *e = std::getenv("RELION_ASYNC_3D_WRITE");
		if (e == NULL || e[0] == '\0')
			return 1;
		int v = std::atoi(e);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

inline bool checkMode()
{
	static const bool on = [] {
		const char *e = std::getenv("RELION_I49_WRITERCHECK");
		return (e != NULL && e[0] == '1');
	}();
	return on || (async3dMode() == 2);
}

inline bool enabled()
{
	static const bool on = [] { const char *e = std::getenv("RELION_I49_ASYNCWRITE"); return !(e != NULL && e[0] == '0'); }();
	return on;
}

inline size_t maxQueuedBytes()
{
	static const size_t cap = []() -> size_t {
		size_t mb = 2048ULL;
		if (const char *e = std::getenv("RELION_ASYNC_WRITE_MAX_MB"))
		{
			long v = std::strtol(e, NULL, 10);
			if (v >= 64 && v <= 32768)
				mb = static_cast<size_t>(v);
		}
		return mb << 20;
	}();
	return cap;
}

struct Writer {
	enum class JobKind { IMAGE, BYTES };

	struct Job {
		JobKind kind = JobKind::IMAGE;
		Image<RFLOAT> *img = nullptr;
		std::string bytes;
		FileName fn;
		size_t mem_bytes = 0;
	};

	std::mutex mu;
	std::condition_variable cv, cv_done, cv_space;
	std::deque<Job> q;
	std::vector<Image<RFLOAT> *> pool;
	size_t queued_bytes = 0;
	bool stop = false;
	int busy = 0;
	std::exception_ptr err;
	std::thread th;

	Writer() { th = std::thread([this] { run(); }); }
	~Writer()
	{
		{ std::lock_guard<std::mutex> g(mu); stop = true; }
		cv.notify_all();
		cv_space.notify_all();
		if (th.joinable()) th.join();
		for (auto &j : q) delete j.img;
		q.clear();
		for (Image<RFLOAT> *p : pool) delete p;
	}

	void run()
	{
#ifdef _OPENMP
		// Prevent writeMRC stats reduction from spawning a full-node OpenMP team concurrently with next iter
		omp_set_num_threads(1);
#endif
		for (;;)
		{
			Job job;
			{
				std::unique_lock<std::mutex> l(mu);
				cv.wait(l, [this] { return stop || !q.empty(); });
				if (q.empty()) return;
				job = std::move(q.front());
				q.pop_front();
				busy++;
			}
			std::exception_ptr cur_err;
			try
			{
				if (job.kind == JobKind::IMAGE)
				{
					job.img->write(job.fn);
					if (checkMode())
					{
						Image<RFLOAT> fresh;
						fresh() = (*job.img)();
						fresh.setSamplingRateInHeader(job.img->samplingRateX());
						const FileName fn_chk = job.fn + ".i49chk.mrc";
						fresh.write(fn_chk);
						std::ifstream a(job.fn.c_str(), std::ios::binary), b(fn_chk.c_str(), std::ios::binary);
						std::string sa((std::istreambuf_iterator<char>(a)), std::istreambuf_iterator<char>());
						std::string sb((std::istreambuf_iterator<char>(b)), std::istreambuf_iterator<char>());
						bool same = (sa.size() == sb.size() && sa.size() >= 1024);
						if (same)
							same = (sa.compare(0, 224, sb, 0, 224) == 0) &&
							       (sa.compare(1024, std::string::npos, sb, 1024, std::string::npos) == 0);
						std::remove(fn_chk.c_str());
						std::fprintf(stderr, "I49_WRITER_CHECK %s bytes=%zu identical_except_label=%d\n",
						             job.fn.c_str(), sa.size(), (int)same);
						if (!same && async3dMode() == 2)
							REPORT_ERROR("RELION_ASYNC_3D_WRITE=2 image self-check FAILED on " + std::string(job.fn));
					}
				}
				else
				{
					relion_io::writeBytesAtomically(job.fn, job.bytes.data(), job.bytes.size());
					if (checkMode())
					{
						std::ifstream a(job.fn.c_str(), std::ios::binary);
						std::string sa((std::istreambuf_iterator<char>(a)), std::istreambuf_iterator<char>());
						const bool same = (sa.size() == job.bytes.size()) &&
						                  (sa.empty() || std::memcmp(sa.data(), job.bytes.data(), sa.size()) == 0);
						std::fprintf(stderr, "ASYNC3D_STAR_CHECK %s bytes=%zu identical=%d\n",
						             job.fn.c_str(), sa.size(), (int)same);
						if (!same && async3dMode() == 2)
							REPORT_ERROR("RELION_ASYNC_3D_WRITE=2 STAR self-check FAILED on " + std::string(job.fn));
					}
				}
			}
			catch (...)
			{
				cur_err = std::current_exception();
			}
			Image<RFLOAT> *to_delete = nullptr;
			{
				std::lock_guard<std::mutex> g(mu);
				if (cur_err && !err) err = cur_err;
				busy--;
				queued_bytes = (queued_bytes >= job.mem_bytes) ? (queued_bytes - job.mem_bytes) : 0;
				if (job.kind == JobKind::IMAGE && job.img != nullptr)
				{
					const size_t img_bytes = static_cast<size_t>(NZYXSIZE((*job.img)())) * sizeof(RFLOAT);
					if (!cur_err && poolOn() && pool.size() < 2 && img_bytes <= (128ULL << 20))
					{
						pool.push_back(job.img);
						job.img = nullptr;
					}
					else
					{
						to_delete = job.img;
						job.img = nullptr;
					}
				}
			}
			delete to_delete;
			cv_space.notify_all();
			cv_done.notify_all();
		}
	}

	Image<RFLOAT> *acquire()
	{
		std::lock_guard<std::mutex> g(mu);
		if (pool.empty()) return new Image<RFLOAT>();
		Image<RFLOAT> *p = pool.back();
		pool.pop_back();
		// Clear stale header metadata (e.g. EMDL_IMAGE_STATS_*) so recycled images
		// always recompute exact header statistics on the writer thread.
		p->MDMainHeader.clear();
		p->MDMainHeader.addObject();
		return p;
	}

	void push(Image<RFLOAT> *img, const FileName &fn)
	{
		const size_t mem_b = (img != nullptr) ? (static_cast<size_t>(NZYXSIZE((*img)())) * sizeof(RFLOAT)) : 0;
		const size_t cap = maxQueuedBytes();
		std::exception_ptr pending;
		{
			std::unique_lock<std::mutex> l(mu);
			cv_space.wait(l, [this, mem_b, cap] {
				return stop || err != nullptr || (queued_bytes + mem_b <= cap) || (q.empty() && busy == 0);
			});
			if (err)
			{
				pending = err;
				err = nullptr;
			}
			else
			{
				Job j;
				j.kind = JobKind::IMAGE;
				j.img = img;
				j.fn = fn;
				j.mem_bytes = mem_b;
				queued_bytes += mem_b;
				q.push_back(std::move(j));
			}
		}
		if (pending)
		{
			delete img;
			std::rethrow_exception(pending);
		}
		cv.notify_one();
	}

	void pushBytes(std::string &&data, const FileName &fn)
	{
		const size_t mem_b = data.size();
		const size_t cap = maxQueuedBytes();
		std::exception_ptr pending;
		{
			std::unique_lock<std::mutex> l(mu);
			cv_space.wait(l, [this, mem_b, cap] {
				return stop || err != nullptr || (queued_bytes + mem_b <= cap) || (q.empty() && busy == 0);
			});
			if (err)
			{
				pending = err;
				err = nullptr;
			}
			else
			{
				Job j;
				j.kind = JobKind::BYTES;
				j.bytes = std::move(data);
				j.fn = fn;
				j.mem_bytes = mem_b;
				queued_bytes += mem_b;
				q.push_back(std::move(j));
			}
		}
		if (pending)
			std::rethrow_exception(pending);
		cv.notify_one();
	}

	void flush()
	{
		std::exception_ptr pending;
		{
			std::unique_lock<std::mutex> l(mu);
			cv_done.wait(l, [this] { return q.empty() && busy == 0; });
			pending = err;
			err = nullptr;
		}
		if (pending)
			std::rethrow_exception(pending);
	}
};

inline std::atomic<bool> &writerStarted() { static std::atomic<bool> s(false); return s; }
inline Writer &writer() { writerStarted().store(true, std::memory_order_release); static Writer w; return w; }
inline bool &asyncScope() { static thread_local bool s = false; return s; }

struct AsyncScopeGuard {
	bool prev;
	explicit AsyncScopeGuard(bool active) : prev(asyncScope()) { asyncScope() = active; }
	~AsyncScopeGuard() { asyncScope() = prev; }
	AsyncScopeGuard(const AsyncScopeGuard &) = delete;
	AsyncScopeGuard &operator=(const AsyncScopeGuard &) = delete;
};

inline void flush() { if (writerStarted().load(std::memory_order_acquire)) writer().flush(); }

} // namespace i49w

#endif
