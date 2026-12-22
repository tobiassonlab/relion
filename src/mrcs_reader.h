// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Stateless, single-header-parse sequential MRC2014 stack reader.
 * Eliminates per-slice rewind() + 1024B header re-read + random HDD seeks
 * when staging to scratch, prereading images, or prefetching --pool batches.
 *
 ***************************************************************************/
#ifndef MRCS_READER_H_
#define MRCS_READER_H_

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "src/filename.h"
#include "src/float16.h"
#include "src/image.h"
#include "src/local_cache.h"

namespace MrcsFastReader
{

// Runtime toggle for Wave 1 cold-cache NFS & reader optimizations:
//   0 = legacy v5.0 reader behavior (96 FD cache, gap <= 2 slices, spawn/join threads)
//   1 = v5.1 optimized (512 FD cache, byte-budgeted sparse coalescing, persistent pool) [default]
//   2 = v5.1 optimized + live bitwise self-check against stock Image::readFromOpenFile
inline int getIoNfsOptMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_IO_NFS_OPT");
		if (env == NULL || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

inline size_t getMaxCoalesceGapBytes()
{
	static const size_t cached = []() -> size_t {
		size_t bytes = (1ULL << 20); // 1 MiB default gap tolerance for sparse subsets on NFS
		const char *env = std::getenv("RELION_MRCS_MAX_GAP_KB");
		if (env != NULL && env[0] != '\0')
		{
			long kb = std::strtol(env, NULL, 10);
			if (kb <= 0) bytes = 0;
			else if (kb > 4096) bytes = (4ULL << 20);
			else bytes = static_cast<size_t>(kb) << 10;
		}
		return bytes;
	}();
	return cached;
}

struct MrcsStackMeta
{
	int nx = 0;
	int ny = 0;
	int nz = 0;
	int mode = -1;
	uint64_t data_offset = 1024;
	size_t slice_bytes = 0;
	uint64_t file_size = 0;
	bool swap = false;
};

struct SliceRequest
{
	long int slice_idx; // 0-based
	size_t dst_index;   // caller-assigned target index/slot
};

inline bool isFastMrcsEligible(const FileName &fn_stack, long int imgno_1based)
{
	if (imgno_1based <= 0 || fn_stack.empty())
		return false;
	if (fn_stack.find('#') != std::string::npos || fn_stack.find('%') != std::string::npos)
		return false;
	FileName ext = fn_stack.getFileFormat();
	std::string ext_low = ext;
	for (char &c : ext_low)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return (ext_low == "mrcs" || ext_low == "mrc");
}

inline FileName stripFormatSuffix(const FileName &fn_stack)
{
	return fn_stack.removeFileFormat();
}

inline bool preadFull(int fd, void *buf, size_t count, off_t offset)
{
	uint8_t *p = static_cast<uint8_t *>(buf);
	size_t rem = count;
	off_t off = offset;
	while (rem > 0)
	{
		ssize_t n = ::pread(fd, p, rem, off);
		if (n < 0)
		{
			if (errno == EINTR)
				continue;
			return false;
		}
		if (n == 0)
			return false; // Unexpected EOF
		p += static_cast<size_t>(n);
		off += n;
		rem -= static_cast<size_t>(n);
	}
	return true;
}

inline bool pwriteFull(int fd, const void *buf, size_t count, off_t offset)
{
	const uint8_t *p = static_cast<const uint8_t *>(buf);
	size_t rem = count;
	off_t off = offset;
	while (rem > 0)
	{
		ssize_t n = ::pwrite(fd, p, rem, off);
		if (n < 0)
		{
			if (errno == EINTR)
				continue;
			return false;
		}
		if (n == 0)
			return false;
		p += static_cast<size_t>(n);
		off += n;
		rem -= static_cast<size_t>(n);
	}
	return true;
}

inline void swap32InPlace(void *ptr, size_t nwords)
{
	uint8_t *b = static_cast<uint8_t *>(ptr);
	for (size_t i = 0; i < nwords; i++, b += 4)
	{
		std::swap(b[0], b[3]);
		std::swap(b[1], b[2]);
	}
}

inline void swap16InPlace(void *ptr, size_t nwords)
{
	uint8_t *b = static_cast<uint8_t *>(ptr);
	for (size_t i = 0; i < nwords; i++, b += 2)
		std::swap(b[0], b[1]);
}

inline bool parseMrcHeader(int fd, MrcsStackMeta &meta)
{
	struct stat st;
	if (::fstat(fd, &st) != 0 || st.st_size < 1024)
		return false;

	uint8_t hdr[1024];
	if (!preadFull(fd, hdr, 1024, 0))
		return false;

	int32_t words[56]; // First 224 bytes (excluding 800-byte labels)
	std::memcpy(words, hdr, sizeof(words));

	const bool swap = (std::abs(static_cast<int64_t>(words[3])) > 65535 || std::abs(static_cast<int64_t>(words[0])) > 65535);
	if (swap)
		swap32InPlace(words, 56);

	const int32_t nx = words[0];
	const int32_t ny = words[1];
	const int32_t nz = words[2];
	const int32_t mode = words[3];
	const int32_t nsymbt = words[23];

	if (nx <= 0 || ny <= 0 || nz <= 0 || nsymbt < 0)
		return false;

	const size_t npix = static_cast<size_t>(nx) * static_cast<size_t>(ny);
	size_t slice_bytes = 0;
	switch (mode)
	{
		case 0:   slice_bytes = npix; break;
		case 1:   slice_bytes = npix * 2; break;
		case 2:   slice_bytes = npix * 4; break;
		case 6:   slice_bytes = npix * 2; break;
		case 12:  slice_bytes = npix * 2; break;
		case 101:
			if ((npix & 1u) != 0)
				return false;
			slice_bytes = npix / 2;
			break;
		default:
			return false;
	}

	meta.nx = nx;
	meta.ny = ny;
	meta.nz = nz;
	meta.mode = mode;
	meta.data_offset = 1024ULL + static_cast<uint64_t>(nsymbt);
	meta.slice_bytes = slice_bytes;
	meta.file_size = static_cast<uint64_t>(st.st_size);
	meta.swap = swap;
	return true;
}

template <typename DstT>
inline void decodeSlice(const uint8_t *raw, size_t npix, int mode, bool swap, DstT *dst)
{
	switch (mode)
	{
		case 0:
		{
			const int8_t *src = reinterpret_cast<const int8_t *>(raw);
			for (size_t i = 0; i < npix; i++)
				dst[i] = static_cast<DstT>(src[i]);
			break;
		}
		case 1:
		{
			if (!swap)
			{
				const int16_t *src = reinterpret_cast<const int16_t *>(raw);
				for (size_t i = 0; i < npix; i++)
					dst[i] = static_cast<DstT>(src[i]);
			}
			else
			{
				for (size_t i = 0; i < npix; i++)
				{
					uint16_t u = (static_cast<uint16_t>(raw[2 * i]) << 8) | static_cast<uint16_t>(raw[2 * i + 1]);
					int16_t s;
					std::memcpy(&s, &u, sizeof(s));
					dst[i] = static_cast<DstT>(s);
				}
			}
			break;
		}
		case 2:
		{
			if (!swap)
			{
				if (std::is_same<DstT, float>::value)
				{
					std::memcpy(dst, raw, npix * sizeof(float));
				}
				else
				{
					const float *src = reinterpret_cast<const float *>(raw);
					for (size_t i = 0; i < npix; i++)
						dst[i] = static_cast<DstT>(src[i]);
				}
			}
			else
			{
				for (size_t i = 0; i < npix; i++)
				{
					uint32_t u = (static_cast<uint32_t>(raw[4 * i]) << 24)
					           | (static_cast<uint32_t>(raw[4 * i + 1]) << 16)
					           | (static_cast<uint32_t>(raw[4 * i + 2]) << 8)
					           | static_cast<uint32_t>(raw[4 * i + 3]);
					float f;
					std::memcpy(&f, &u, sizeof(f));
					dst[i] = static_cast<DstT>(f);
				}
			}
			break;
		}
		case 6:
		{
			if (!swap)
			{
				const uint16_t *src = reinterpret_cast<const uint16_t *>(raw);
				for (size_t i = 0; i < npix; i++)
					dst[i] = static_cast<DstT>(src[i]);
			}
			else
			{
				for (size_t i = 0; i < npix; i++)
				{
					uint16_t u = (static_cast<uint16_t>(raw[2 * i]) << 8) | static_cast<uint16_t>(raw[2 * i + 1]);
					dst[i] = static_cast<DstT>(u);
				}
			}
			break;
		}
		case 12:
		{
			if (!swap)
			{
				const uint16_t *src = reinterpret_cast<const uint16_t *>(raw);
				for (size_t i = 0; i < npix; i++)
					dst[i] = static_cast<DstT>(half2float(src[i]));
			}
			else
			{
				for (size_t i = 0; i < npix; i++)
				{
					uint16_t u = (static_cast<uint16_t>(raw[2 * i]) << 8) | static_cast<uint16_t>(raw[2 * i + 1]);
					dst[i] = static_cast<DstT>(half2float(u));
				}
			}
			break;
		}
		case 101:
		{
			const size_t nbytes = npix / 2;
			for (size_t i = 0; i < nbytes; i++)
			{
				const uint8_t b = raw[i];
				dst[2 * i]     = static_cast<DstT>(b & 0x0Fu);
				dst[2 * i + 1] = static_cast<DstT>((b >> 4) & 0x0Fu);
			}
			break;
		}
		default:
			break;
	}
}

/**
 * Thread-safe, reference-counted bounded LRU cache of open read-only MRC/MRCS file
 * descriptors + parsed headers. Because acquire() returns a copied std::shared_ptr,
 * LRU eviction only drops the cache map's reference and never closes an FD while
 * another thread is executing pread(fd, ...), eliminating use-after-close / FD-reuse
 * silent data corruption. Destructor closes all cached FDs cleanly at scope exit.
 */
class MrcsFdCache
{
public:
	struct Entry
	{
		int fd = -1;
		MrcsStackMeta meta;
		bool from_local_cache = false;
		std::string source_path;
		Entry() = default;
		Entry(int f, const MrcsStackMeta &m, bool cached = false, std::string src = "")
			: fd(f), meta(m), from_local_cache(cached), source_path(std::move(src)) {}
		~Entry()
		{
			if (fd >= 0)
			{
				::close(fd);
				fd = -1;
			}
		}
		Entry(const Entry &) = delete;
		Entry &operator=(const Entry &) = delete;
	};

	explicit MrcsFdCache(size_t max_entries = 0)
	{
		const bool nfs_opt = (getIoNfsOptMode() > 0);
		struct rlimit rl;
		bool have_rl = (::getrlimit(RLIMIT_NOFILE, &rl) == 0);
		// On standard Linux desktops/servers, soft RLIMIT_NOFILE defaults to 1024 while
		// hard limit is 1048576. Raising soft limit (unprivileged, up to 16384) prevents
		// 0%-hit-rate LRU thrashing on multi-thousand-micrograph NFS datasets while
		// staying strictly bounded inside locked containers (where rlim_max == 1024).
		if (nfs_opt && max_entries == 0 && have_rl)
		{
			const rlim_t target = (rl.rlim_max == RLIM_INFINITY || rl.rlim_max > 16384)
			                      ? static_cast<rlim_t>(16384) : rl.rlim_max;
			if (rl.rlim_cur < target)
			{
				struct rlimit next_rl = rl;
				next_rl.rlim_cur = target;
				if (::setrlimit(RLIMIT_NOFILE, &next_rl) == 0)
					rl.rlim_cur = target;
			}
		}

		size_t cap = max_entries;
		bool explicit_env = false;
		if (cap == 0)
		{
			cap = nfs_opt ? 4096 : 96;
			const char *env = std::getenv("RELION_MRCS_FD_CACHE");
			if (env != NULL && env[0] != '\0')
			{
				explicit_env = true;
				long v = std::strtol(env, NULL, 10);
				if (v <= 0)
					cap = 0;
				else
					cap = static_cast<size_t>(v);
			}
		}
		if (cap > 0 && have_rl && rl.rlim_cur > 64)
		{
			const size_t safe_cap = static_cast<size_t>(explicit_env ? (rl.rlim_cur / 2) : (rl.rlim_cur / 4));
			if (cap > safe_cap)
				cap = safe_cap;
		}
		max_entries_ = cap;
	}

	~MrcsFdCache() { clear(); }

	MrcsFdCache(const MrcsFdCache &) = delete;
	MrcsFdCache &operator=(const MrcsFdCache &) = delete;

	void clear()
	{
		std::lock_guard<std::mutex> lk(mtx_);
		map_.clear();
		lru_.clear();
	}

	std::shared_ptr<const Entry> acquire(const std::string &clean_path)
	{
		if (max_entries_ > 0)
		{
			std::lock_guard<std::mutex> lk(mtx_);
			auto it = map_.find(clean_path);
			if (it != map_.end())
			{
				lru_.splice(lru_.begin(), lru_, it->second.lru_it);
				return it->second.entry;
			}
		}

		// Open & parse header outside mutex so concurrent NFS opens/copies overlap!
		int fd = -1;
		bool from_cache = false;
		std::string source_path;
		MrcsStackMeta meta;
		if (relion_cache::isEnabled())
		{
			relion_cache::OpenResult cres = relion_cache::openForRead(clean_path);
			if (cres.fd >= 0)
			{
				if (parseMrcHeader(cres.fd, meta))
				{
					if (cres.from_cache && relion_cache::getMode() == 2 && !cres.source_path.empty())
					{
						std::string hdr_err;
						if (!relion_cache::verifyFdAgainstSource(cres.fd, cres.source_path, static_cast<size_t>(meta.data_offset), hdr_err))
						{
							::close(cres.fd);
							REPORT_ERROR("RELION_LOCAL_CACHE=2 header self-check FAILED: " + hdr_err);
						}
					}
					fd = cres.fd;
					from_cache = cres.from_cache;
					source_path = std::move(cres.source_path);
				}
				else
				{
					::close(cres.fd);
				}
			}
		}
		if (fd < 0)
		{
			fd = ::open(clean_path.c_str(), O_RDONLY | O_CLOEXEC);
			if (fd < 0)
				return nullptr;
			if (!parseMrcHeader(fd, meta))
			{
				::close(fd);
				return nullptr;
			}
		}
		auto entry = std::make_shared<Entry>(fd, meta, from_cache, std::move(source_path));

		if (max_entries_ == 0)
			return entry;

		std::lock_guard<std::mutex> lk(mtx_);
		auto it = map_.find(clean_path);
		if (it != map_.end())
		{
			// Another thread raced and inserted first; keep existing cached entry.
			lru_.splice(lru_.begin(), lru_, it->second.lru_it);
			return it->second.entry;
		}
		while (map_.size() >= max_entries_ && !lru_.empty())
		{
			const std::string &victim = lru_.back();
			map_.erase(victim);
			lru_.pop_back();
		}
		lru_.push_front(clean_path);
		map_.emplace(clean_path, MapVal{entry, lru_.begin()});
		return entry;
	}

private:
	struct MapVal
	{
		std::shared_ptr<const Entry> entry;
		std::list<std::string>::iterator lru_it;
	};

	size_t max_entries_ = 96;
	std::mutex mtx_;
	std::list<std::string> lru_;
	std::unordered_map<std::string, MapVal> map_;
};

/**
 * Read a sorted-by-slice list of requests from a single MRC/MRCS stack in
 * coalesced sequential chunks (up to max_coalesce_bytes) and invoke:
 *   onSlice(dst_index, raw_slice_ptr, meta)
 * Returns true if the fast MRC path succeeded; false if the caller should
 * fall back to standard fImageHandler + Image::readFromOpenFile().
 */
template <typename Callback>
inline bool readSortedStackRaw(
	const FileName &fn_stack,
	const std::vector<SliceRequest> &sorted_reqs,
	std::vector<uint8_t> &scratch_buf,
	Callback &&onSlice,
	bool advise_dontneed = false,
	size_t max_coalesce_bytes = (8ULL << 20),
	MrcsFdCache *fd_cache = nullptr)
{
	if (sorted_reqs.empty())
		return true;

	const FileName clean_path = stripFormatSuffix(fn_stack);
	std::shared_ptr<const MrcsFdCache::Entry> cached_entry;
	int fd = -1;
	MrcsStackMeta meta;

	struct OwnedFdGuard {
		int fd = -1;
		bool dontneed = false;
		~OwnedFdGuard() {
			if (fd >= 0) {
#ifdef POSIX_FADV_DONTNEED
				if (dontneed)
					(void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
				::close(fd);
			}
		}
	} owned_guard;

	bool from_local_cache = false;
	std::string cache_source_path;
	if (fd_cache != nullptr)
	{
		cached_entry = fd_cache->acquire(clean_path);
		if (!cached_entry)
			return false;
		fd = cached_entry->fd;
		meta = cached_entry->meta;
		from_local_cache = cached_entry->from_local_cache;
		cache_source_path = cached_entry->source_path;
	}
	else
	{
		if (relion_cache::isEnabled())
		{
			relion_cache::OpenResult cres = relion_cache::openForRead(clean_path);
			if (cres.fd >= 0)
			{
				if (parseMrcHeader(cres.fd, meta))
				{
					if (cres.from_cache && relion_cache::getMode() == 2 && !cres.source_path.empty())
					{
						std::string hdr_err;
						if (!relion_cache::verifyFdAgainstSource(cres.fd, cres.source_path, static_cast<size_t>(meta.data_offset), hdr_err))
						{
							::close(cres.fd);
							REPORT_ERROR("RELION_LOCAL_CACHE=2 header self-check FAILED: " + hdr_err);
						}
					}
					fd = cres.fd;
					owned_guard.fd = fd;
					owned_guard.dontneed = advise_dontneed;
					from_local_cache = cres.from_cache;
					cache_source_path = std::move(cres.source_path);
				}
				else
				{
					::close(cres.fd);
				}
			}
		}
		if (fd < 0)
		{
			fd = ::open(clean_path.c_str(), O_RDONLY | O_CLOEXEC);
			if (fd < 0)
				return false;
			owned_guard.fd = fd;
			owned_guard.dontneed = advise_dontneed;
			if (!parseMrcHeader(fd, meta))
				return false;
		}
	}

	// Bounds check all slice indices and byte extents upfront (fail fast on truncated stacks!)
	const uint64_t avail_data_bytes = (meta.file_size >= meta.data_offset) ? (meta.file_size - meta.data_offset) : 0ULL;
	const uint64_t max_valid_slices = (meta.slice_bytes > 0) ? (avail_data_bytes / static_cast<uint64_t>(meta.slice_bytes)) : 0ULL;
	for (size_t i = 0; i < sorted_reqs.size(); i++)
	{
		const long int sidx = sorted_reqs[i].slice_idx;
		if (sidx < 0 || sidx >= meta.nz)
			return false;
		if (static_cast<uint64_t>(sidx + 1) > max_valid_slices)
		{
			const uint64_t req_end = meta.data_offset + static_cast<uint64_t>(sidx + 1) * static_cast<uint64_t>(meta.slice_bytes);
			REPORT_ERROR("MrcsFastReader: truncated MRC/MRCS file '" + std::string(clean_path)
				+ "' (requested slice " + std::to_string(sidx + 1) + "/" + std::to_string(meta.nz)
				+ " requires " + std::to_string(req_end) + " bytes, but file size is "
				+ std::to_string(meta.file_size) + " bytes). Verify that the stack is not corrupted or truncated.");
		}
	}

#ifdef POSIX_FADV_SEQUENTIAL
	if (!cached_entry && sorted_reqs.size() >= 4)
		(void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif

	const bool use_nfs_opt = (getIoNfsOptMode() > 0);
	const size_t max_gap_bytes = use_nfs_opt ? getMaxCoalesceGapBytes() : 0;
	const size_t sbytes = meta.slice_bytes;
	const size_t nreq = sorted_reqs.size();
	size_t i = 0;
	while (i < nreq)
	{
		// Coalesce ascending runs: legacy mode breaks at gap > 2 slices; v5.1 uses byte-budgeted gap tolerance
		const long int first_slice = sorted_reqs[i].slice_idx;
		long int last_slice = first_slice;
		size_t j = i + 1;
		while (j < nreq)
		{
			const long int next_slice = sorted_reqs[j].slice_idx;
			if (next_slice < last_slice)
				break;
			const long int gap = next_slice - last_slice;
			if (use_nfs_opt)
			{
				const size_t gap_bytes = (gap > 1) ? static_cast<size_t>(gap - 1) * sbytes : 0;
				if (gap > 2 && gap_bytes > max_gap_bytes)
					break;
			}
			else if (gap > 2)
			{
				break;
			}
			const size_t new_span = static_cast<size_t>(next_slice - first_slice + 1) * sbytes;
			if (new_span > max_coalesce_bytes)
				break;
			last_slice = next_slice;
			j++;
		}

		const size_t span_bytes = static_cast<size_t>(last_slice - first_slice + 1) * sbytes;
		if (scratch_buf.size() < span_bytes)
			scratch_buf.resize(span_bytes);

		const off_t file_off = static_cast<off_t>(meta.data_offset)
		                     + static_cast<off_t>(first_slice) * static_cast<off_t>(sbytes);
		if (!preadFull(fd, scratch_buf.data(), span_bytes, file_off))
		{
			REPORT_ERROR("MrcsFastReader: unexpected EOF or I/O error reading '" + std::string(clean_path)
				+ "' at offset " + std::to_string(static_cast<long long>(file_off))
				+ " (" + std::to_string(span_bytes) + " bytes, file_size=" + std::to_string(meta.file_size) + " bytes).");
		}

		if (from_local_cache && relion_cache::getMode() == 2 && !cache_source_path.empty())
		{
			std::string verify_err;
			if (!relion_cache::verifyReadAgainstSource(cache_source_path, file_off, scratch_buf.data(), span_bytes, verify_err))
			{
				REPORT_ERROR("RELION_LOCAL_CACHE=2 live self-check FAILED: " + verify_err);
			}
		}

#ifdef POSIX_FADV_DONTNEED
		// For cached FDs (shared across pools/threads), advise ONLY the read byte range, never (0,0)!
		if (cached_entry && advise_dontneed)
			(void)::posix_fadvise(fd, file_off, static_cast<off_t>(span_bytes), POSIX_FADV_DONTNEED);
#endif

		for (size_t k = i; k < j; k++)
		{
			const size_t rel_off = static_cast<size_t>(sorted_reqs[k].slice_idx - first_slice) * sbytes;
			if (!onSlice(sorted_reqs[k].dst_index, scratch_buf.data() + rel_off, meta))
				return false;
		}
		i = j;
	}

	return true;
}

} // namespace MrcsFastReader

#endif // MRCS_READER_H_
