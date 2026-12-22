// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).

#include "src/local_cache.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <iostream>
#include <locale>
#include <mutex>
#include <signal.h>
#include <sstream>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#ifdef __linux__
#include <sys/statfs.h>
#endif
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace relion_cache
{
namespace
{

// ---------------------------------------------------------------------------
// Minimal dependency-free FIPS 180-4 SHA-256 (for deterministic cache keys)
// ---------------------------------------------------------------------------
struct Sha256
{
	uint32_t h[8];
	uint8_t buf[64];
	size_t buf_len = 0;
	uint64_t total_bits = 0;

	Sha256()
	{
		h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u; h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
		h[4] = 0x510e527fu; h[5] = 0x9b05688cu; h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
	}

	static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

	void compress(const uint8_t block[64])
	{
		static const uint32_t K[64] = {
			0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
			0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
			0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
			0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
			0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
			0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
			0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
			0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
		};
		uint32_t w[64];
		for (int i = 0; i < 16; i++)
		{
			w[i] = (static_cast<uint32_t>(block[4 * i]) << 24)
			     | (static_cast<uint32_t>(block[4 * i + 1]) << 16)
			     | (static_cast<uint32_t>(block[4 * i + 2]) << 8)
			     | (static_cast<uint32_t>(block[4 * i + 3]));
		}
		for (int i = 16; i < 64; i++)
		{
			const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
			const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
			w[i] = w[i - 16] + s0 + w[i - 7] + s1;
		}
		uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
		for (int i = 0; i < 64; i++)
		{
			const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
			const uint32_t ch = (e & f) ^ ((~e) & g);
			const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
			const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
			const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
			const uint32_t t2 = S0 + maj;
			hh = g; g = f; f = e; e = d + t1;
			d = c; c = b; b = a; a = t1 + t2;
		}
		h[0] += a; h[1] += b; h[2] += c; h[3] += d;
		h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
	}

	void update(const void *data, size_t len)
	{
		const uint8_t *p = static_cast<const uint8_t *>(data);
		total_bits += static_cast<uint64_t>(len) * 8ULL;
		while (len > 0)
		{
			const size_t take = std::min(len, 64 - buf_len);
			std::memcpy(buf + buf_len, p, take);
			buf_len += take;
			p += take;
			len -= take;
			if (buf_len == 64)
			{
				compress(buf);
				buf_len = 0;
			}
		}
	}

	std::string hexDigest()
	{
		buf[buf_len++] = 0x80u;
		if (buf_len > 56)
		{
			std::memset(buf + buf_len, 0, 64 - buf_len);
			compress(buf);
			buf_len = 0;
		}
		std::memset(buf + buf_len, 0, 56 - buf_len);
		for (int i = 0; i < 8; i++)
			buf[56 + i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xffu);
		compress(buf);

		static const char HEX[] = "0123456789abcdef";
		std::string out(64, '0');
		for (int i = 0; i < 8; i++)
		{
			for (int j = 0; j < 8; j++)
				out[8 * i + j] = HEX[(h[i] >> (28 - 4 * j)) & 0xfu];
		}
		return out;
	}
};

std::string sha256Hex(const std::string &s)
{
	Sha256 ctx;
	ctx.update(s.data(), s.size());
	return ctx.hexDigest();
}

// ---------------------------------------------------------------------------
// Config, stats & global state
// ---------------------------------------------------------------------------
struct Config
{
	int mode = 1; // 0=off, 1=on, 2=self-check
	bool configured = false;
	bool force_local = false;
	std::string cache_dir;
	dev_t cache_dev = 0;
	uint64_t budget_bytes = 500ULL << 30;
	uint64_t min_free_bytes = 100ULL << 30;
	uint64_t max_file_bytes = 250ULL << 30;
	bool fsync_blobs = false;
};

std::mutex g_cfg_mtx;
Config g_cfg;
std::atomic<bool> g_cfg_loaded{false};
std::atomic<int> g_fast_mode{1};
std::atomic<bool> g_fast_active{false};
std::atomic<bool> g_fast_fsync_blobs{false};

const std::string &currentBootId();
std::atomic<bool> g_legacy_scratch_active{false};
thread_local int t_scoped_disable_depth = 0;

std::atomic<uint64_t> g_stat_hits{0};
std::atomic<uint64_t> g_stat_misses_populated{0};
std::atomic<uint64_t> g_stat_bytes_populated{0};
std::atomic<uint64_t> g_stat_evictions{0};
std::atomic<uint64_t> g_stat_bytes_evicted{0};
std::atomic<uint64_t> g_stat_fallbacks{0};
std::atomic<uint64_t> g_stat_verified_chunks{0};
std::atomic<uint64_t> g_stat_verified_bytes{0};
std::atomic<bool> g_warned_enospc{false};
std::atomic<bool> g_warned_remote_cache_dir{false};
std::atomic<uint64_t> g_tmp_seq{0};
std::atomic<uint64_t> g_bytes_since_evict_scan{0};
std::atomic<int64_t> g_last_evict_scan_ts{0};

std::mutex g_dev_mtx;
std::unordered_map<dev_t, std::pair<bool, std::string> > g_dev_fs_cache;

// Intra-process deduplication so multiple OpenMP threads don't simultaneously copy the same stack.
struct InFlightEntry
{
	std::condition_variable cv;
	bool done = false;
};
std::mutex g_inflight_mtx;
std::unordered_map<std::string, std::shared_ptr<InFlightEntry> > g_inflight_map;

// ---------------------------------------------------------------------------
// Low-level POSIX I/O & filesystem helpers
// ---------------------------------------------------------------------------
bool writeAll(int fd, const void *buf, size_t count)
{
	const uint8_t *p = static_cast<const uint8_t *>(buf);
	size_t rem = count;
	while (rem > 0)
	{
		ssize_t n = ::write(fd, p, rem);
		if (n < 0)
		{
			if (errno == EINTR)
				continue;
			return false;
		}
		if (n == 0)
			return false;
		p += static_cast<size_t>(n);
		rem -= static_cast<size_t>(n);
	}
	return true;
}

bool preadAll(int fd, void *buf, size_t count, off_t off)
{
	uint8_t *p = static_cast<uint8_t *>(buf);
	size_t rem = count;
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
			return false;
		p += static_cast<size_t>(n);
		off += n;
		rem -= static_cast<size_t>(n);
	}
	return true;
}

bool mkdirParents(const std::string &dir, mode_t mode = 0775)
{
	if (dir.empty())
		return false;
	struct stat st;
	if (::stat(dir.c_str(), &st) == 0)
		return S_ISDIR(st.st_mode);

	size_t pos = 1;
	while (pos <= dir.size())
	{
		size_t slash = dir.find('/', pos);
		std::string sub = (slash == std::string::npos) ? dir : dir.substr(0, slash);
		if (!sub.empty())
		{
			if (::mkdir(sub.c_str(), mode) == 0)
			{
				// Best-effort group-writable so multi-user shared caches allow sibling writes
				(void)::chmod(sub.c_str(), mode);
			}
			else if (errno != EEXIST)
			{
				if (::stat(sub.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
					return false;
			}
		}
		if (slash == std::string::npos)
			break;
		pos = slash + 1;
	}
	return (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
}

std::pair<bool, std::string> classifyPathFsUncached(const std::string &path)
{
#ifdef __linux__
	struct statfs sfs;
	if (::statfs(path.c_str(), &sfs) != 0)
		return {false, "Unknown"};
	const unsigned long ft = static_cast<unsigned long>(sfs.f_type);
	switch (ft)
	{
		case 0x6969UL:     return {true, "NFS"};
		case 0x517BUL:     return {true, "SMB"};
		case 0xFE534D42UL: return {true, "SMB2"};
		case 0xFF534D42UL: return {true, "CIFS"};
		case 0x65735546UL: return {true, "FUSE"};
		case 0x00C36400UL: return {true, "CephFS"};
		case 0x0BD00BD0UL: return {true, "Lustre"};
		case 0x47504653UL: return {true, "GPFS"};
		case 0x19830326UL: return {true, "BeeGFS"};
		case 0x01021997UL: return {true, "9P"};
		case 0x5346414FUL:
		case 0x6B414653UL: return {true, "AFS"};
		case 0x01021994UL: return {false, "tmpfs"};
		case 0x858458F6UL: return {false, "ramfs"};
		case 0xEF53UL:     return {false, "ext4"};
		case 0x58465342UL: return {false, "xfs"};
		case 0x9123683EUL: return {false, "btrfs"};
		case 0x2FC12FC1UL: return {false, "zfs"};
		default:           return {false, "Local"};
	}
#else
	(void)path;
	return {false, "Local"};
#endif
}

bool isRemoteDev(dev_t dev, const std::string &path)
{
	{
		std::lock_guard<std::mutex> lk(g_dev_mtx);
		auto it = g_dev_fs_cache.find(dev);
		if (it != g_dev_fs_cache.end())
			return it->second.first;
	}
	auto res = classifyPathFsUncached(path);
	{
		std::lock_guard<std::mutex> lk(g_dev_mtx);
		g_dev_fs_cache[dev] = res;
	}
	return res.first;
}

std::pair<bool, std::string> classifyPathFs(const std::string &path)
{
	struct stat st;
	if (::stat(path.c_str(), &st) != 0)
		return {false, "Unknown"};
	{
		std::lock_guard<std::mutex> lk(g_dev_mtx);
		auto it = g_dev_fs_cache.find(st.st_dev);
		if (it != g_dev_fs_cache.end())
			return it->second;
	}
	auto res = classifyPathFsUncached(path);
	{
		std::lock_guard<std::mutex> lk(g_dev_mtx);
		g_dev_fs_cache[st.st_dev] = res;
	}
	return res;
}

bool queryFsSpace(const std::string &path, uint64_t &total_bytes, uint64_t &avail_bytes)
{
	struct statvfs vfs;
	if (::statvfs(path.c_str(), &vfs) != 0)
		return false;
	const uint64_t blk = (vfs.f_frsize > 0) ? static_cast<uint64_t>(vfs.f_frsize) : static_cast<uint64_t>(vfs.f_bsize);
	total_bytes = static_cast<uint64_t>(vfs.f_blocks) * blk;
	avail_bytes = static_cast<uint64_t>(vfs.f_bavail) * blk;
	return true;
}

void loadConfigLocked()
{
	Config c;
	const char *mode_env = std::getenv("RELION_LOCAL_CACHE");
	if (mode_env != nullptr && mode_env[0] != '\0')
	{
		int v = std::atoi(mode_env);
		c.mode = (v < 0) ? 0 : ((v > 2) ? 2 : v);
	}
	else
	{
		c.mode = 1;
	}

	const char *force_env = std::getenv("RELION_LOCAL_CACHE_FORCE_LOCAL");
	c.force_local = (force_env != nullptr && std::atoi(force_env) != 0);

	const char *dir_env = std::getenv("RELION_LOCAL_CACHE_DIR");
	if (c.mode > 0 && dir_env != nullptr && dir_env[0] != '\0')
	{
		std::string dir(dir_env);
		while (dir.size() > 1 && dir.back() == '/')
			dir.pop_back();

		if (mkdirParents(dir) && ::access(dir.c_str(), R_OK | W_OK | X_OK) == 0)
		{
			char rp[PATH_MAX];
			if (::realpath(dir.c_str(), rp) != nullptr)
				dir = rp;

			auto fs_cls = classifyPathFs(dir);
			if (fs_cls.first && !c.force_local)
			{
				if (!g_warned_remote_cache_dir.exchange(true))
				{
					std::cerr << "WARNING: RELION_LOCAL_CACHE_DIR '" << dir << "' resides on a remote filesystem ("
					          << fs_cls.second << "); disabling local cache to avoid remote-to-remote copies." << std::endl;
				}
			}
			else
			{
				struct stat st;
				if (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode))
				{
					c.cache_dir = dir;
					c.cache_dev = st.st_dev;
					c.configured = true;

					uint64_t fs_total = 0, fs_avail = 0;
					const bool have_fs = queryFsSpace(dir, fs_total, fs_avail);

					auto parseDoubleC = [](const char *s, double &out_v) -> bool {
						if (s == nullptr || s[0] == '\0')
							return false;
						std::istringstream iss(s);
						iss.imbue(std::locale::classic());
						double v = 0.0;
						if (!(iss >> v) || !std::isfinite(v))
							return false;
						char trailing = '\0';
						if (iss >> trailing)
							return false;
						out_v = v;
						return true;
					};

					double budget_gb = 500.0;
					if (const char *gb_env = std::getenv("RELION_LOCAL_CACHE_GB"))
					{
						double v = 0.0;
						if (parseDoubleC(gb_env, v) && v > 0.0)
							budget_gb = v;
					}
					else if (have_fs && fs_total > 0)
					{
						const double half_gb = (static_cast<double>(fs_total) / (1024.0 * 1024.0 * 1024.0)) * 0.50;
						budget_gb = std::min(500.0, std::max(10.0, half_gb));
					}
					c.budget_bytes = static_cast<uint64_t>(std::min(budget_gb, 1e6) * 1024.0 * 1024.0 * 1024.0);
					if (have_fs && fs_total > 0)
					{
						const uint64_t max_safe = static_cast<uint64_t>(static_cast<double>(fs_total) * 0.85);
						if (c.budget_bytes > max_safe && max_safe > 0)
							c.budget_bytes = max_safe;
					}

					double min_free_gb = 100.0;
					if (const char *mf_env = std::getenv("RELION_LOCAL_CACHE_MIN_FREE_GB"))
					{
						double v = 0.0;
						if (parseDoubleC(mf_env, v) && v >= 0.0)
							min_free_gb = v;
					}
					else if (have_fs && fs_total < (300ULL << 30))
					{
						// On smaller drives (<300 GiB), keep 10% free instead of hard 100 GiB floor
						min_free_gb = std::max(1.0, (static_cast<double>(fs_total) / (1024.0 * 1024.0 * 1024.0)) * 0.10);
					}
					c.min_free_bytes = static_cast<uint64_t>(std::min(min_free_gb, 1e6) * 1024.0 * 1024.0 * 1024.0);

					double max_file_gb = 0.0;
					if (const char *mxf_env = std::getenv("RELION_LOCAL_CACHE_MAX_FILE_GB"))
					{
						double v = 0.0;
						if (parseDoubleC(mxf_env, v) && v > 0.0)
							max_file_gb = v;
					}
					if (max_file_gb > 0.0)
						c.max_file_bytes = static_cast<uint64_t>(std::min(max_file_gb, 1e6) * 1024.0 * 1024.0 * 1024.0);
					else
						c.max_file_bytes = c.budget_bytes;
				}
			}
		}
	}

	c.fsync_blobs = (tomoIoOptMode() == 0);
	if (!c.fsync_blobs)
	{
		const char *fs_env = std::getenv("RELION_LOCAL_CACHE_FSYNC");
		if (fs_env != nullptr && fs_env[0] != '\0' && std::atoi(fs_env) != 0)
			c.fsync_blobs = true;
		else if (currentBootId().empty())
			c.fsync_blobs = true; // Non-Linux fallback when boot_id is unavailable
	}

	g_cfg = c;
	g_fast_mode.store(c.mode, std::memory_order_relaxed);
	g_fast_active.store(c.configured && c.mode > 0, std::memory_order_release);
	g_fast_fsync_blobs.store(c.fsync_blobs, std::memory_order_release);
	g_cfg_loaded.store(true, std::memory_order_release);

	static std::atomic<bool> atexit_registered{false};
	if (c.configured && c.mode == 2 && !atexit_registered.exchange(true))
	{
		(void)std::atexit([]() { printStatsSummary("exit"); });
	}
}

inline void ensureConfigLoaded()
{
	if (!g_cfg_loaded.load(std::memory_order_acquire))
	{
		std::lock_guard<std::mutex> lk(g_cfg_mtx);
		if (!g_cfg_loaded.load(std::memory_order_relaxed))
			loadConfigLocked();
	}
}

Config snapshotConfig()
{
	ensureConfigLoaded();
	std::lock_guard<std::mutex> lk(g_cfg_mtx);
	return g_cfg;
}

// ---------------------------------------------------------------------------
// File locking (with inode verification for POSIX safety) & metadata helpers
// ---------------------------------------------------------------------------
class FileLockGuard
{
public:
	FileLockGuard() = default;
	~FileLockGuard() { unlock(); }

	FileLockGuard(const FileLockGuard &) = delete;
	FileLockGuard &operator=(const FileLockGuard &) = delete;

	bool lock(const std::string &lock_path, int operation)
	{
		unlock();
		for (int attempt = 0; attempt < 8; attempt++)
		{
			int fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
			if (fd < 0)
				return false;

			int rc = 0;
			do {
				rc = ::flock(fd, operation);
			} while (rc < 0 && errno == EINTR);
			if (rc < 0)
			{
				::close(fd);
				return false;
			}

			// Verify lock_path still points to the same inode we locked
			struct stat st_fd, st_path;
			if (::fstat(fd, &st_fd) == 0 && ::stat(lock_path.c_str(), &st_path) == 0 &&
			    st_fd.st_dev == st_path.st_dev && st_fd.st_ino == st_path.st_ino)
			{
				// Only fchmod when permissions actually differ (zero journal write on steady-state hits!)
				if ((st_fd.st_mode & 0777) != 0666)
					(void)::fchmod(fd, 0666);
				fd_ = fd;
				return true;
			}
			::close(fd);
		}
		return false;
	}

	void unlock()
	{
		if (fd_ >= 0)
		{
			(void)::flock(fd_, LOCK_UN);
			::close(fd_);
			fd_ = -1;
		}
	}

private:
	int fd_ = -1;
};

struct MetaRecord
{
	std::string path;
	uint64_t size = 0;
	int64_t mtime_sec = 0;
	int64_t mtime_nsec = 0;
	std::string boot_id; // non-empty for un-fsynced entries; must match currentBootId()
	bool valid = false;
};

const std::string& currentBootId()
{
	static const std::string id = []() -> std::string {
#ifdef __linux__
		int fd = ::open("/proc/sys/kernel/random/boot_id", O_RDONLY | O_CLOEXEC);
		if (fd >= 0)
		{
			char b[128];
			ssize_t n = ::read(fd, b, sizeof(b) - 1);
			::close(fd);
			if (n > 0)
			{
				b[n] = '\0';
				std::string s(b);
				while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' '))
					s.pop_back();
				if (!s.empty())
					return s;
			}
		}
#endif
		return std::string();
	}();
	return id;
}

MetaRecord readMetaFile(const std::string &meta_path)
{
	MetaRecord rec;
	int fd = ::open(meta_path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return rec;
	char buf[8192];
	ssize_t n = 0;
	size_t total = 0;
	while (total < sizeof(buf) - 1)
	{
		n = ::read(fd, buf + total, sizeof(buf) - 1 - total);
		if (n < 0)
		{
			if (errno == EINTR)
				continue;
			::close(fd);
			return rec;
		}
		if (n == 0)
			break;
		total += static_cast<size_t>(n);
	}
	::close(fd);
	if (total == 0 || total >= sizeof(buf) - 1)
		return rec;
	buf[total] = '\0';

	auto parseU64Strict = [](const std::string &v, uint64_t &out_v) -> bool {
		if (v.empty() || v[0] == '-' || v[0] == '+')
			return false;
		errno = 0;
		char *end = nullptr;
		unsigned long long parsed = std::strtoull(v.c_str(), &end, 10);
		if (errno != 0 || end == v.c_str() || *end != '\0')
			return false;
		out_v = static_cast<uint64_t>(parsed);
		return true;
	};
	auto parseI64Strict = [](const std::string &v, int64_t &out_v) -> bool {
		if (v.empty())
			return false;
		errno = 0;
		char *end = nullptr;
		long long parsed = std::strtoll(v.c_str(), &end, 10);
		if (errno != 0 || end == v.c_str() || *end != '\0')
			return false;
		out_v = static_cast<int64_t>(parsed);
		return true;
	};

	bool have_v = false, have_path = false, have_size = false, have_sec = false, have_nsec = false;
	std::istringstream iss(std::string(buf, total));
	std::string line;
	while (std::getline(iss, line))
	{
		size_t eq = line.find('=');
		if (eq == std::string::npos)
			continue;
		const std::string k = line.substr(0, eq);
		const std::string v = line.substr(eq + 1);
		if (k == "v" && v == "1")
			have_v = true;
		else if (k == "path" && !v.empty())
		{
			rec.path = v;
			have_path = true;
		}
		else if (k == "size")
		{
			if (parseU64Strict(v, rec.size))
				have_size = true;
		}
		else if (k == "mtime_sec")
		{
			if (parseI64Strict(v, rec.mtime_sec))
				have_sec = true;
		}
		else if (k == "mtime_nsec")
		{
			if (parseI64Strict(v, rec.mtime_nsec))
				have_nsec = true;
		}
		else if (k == "boot_id" && !v.empty())
		{
			rec.boot_id = v;
		}
	}
	rec.valid = (have_v && have_path && have_size && have_sec && have_nsec);
	return rec;
}

bool shouldFsyncCacheBlobs()
{
	return g_fast_fsync_blobs.load(std::memory_order_acquire);
}

bool writeMetaAtomic(const std::string &meta_path, const std::string &tmp_meta_path,
                     const std::string &canonical_path, const struct stat &src_st)
{
	const bool do_fsync = shouldFsyncCacheBlobs();
	std::ostringstream oss;
	oss.imbue(std::locale::classic());
	oss << "v=1\n"
	    << "path=" << canonical_path << "\n"
	    << "size=" << static_cast<uint64_t>(src_st.st_size) << "\n"
	    << "mtime_sec=" << static_cast<int64_t>(src_st.st_mtim.tv_sec) << "\n"
	    << "mtime_nsec=" << static_cast<int64_t>(src_st.st_mtim.tv_nsec) << "\n";
	if (!do_fsync && !currentBootId().empty())
		oss << "boot_id=" << currentBootId() << "\n";
	const std::string data = oss.str();

	int fd = ::open(tmp_meta_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0664);
	if (fd < 0)
		return false;
	(void)::fchmod(fd, 0664);
	bool ok = writeAll(fd, data.data(), data.size());
	if (ok && do_fsync && ::fdatasync(fd) != 0)
		ok = false;
	if (::close(fd) != 0)
		ok = false;
	if (!ok)
	{
		(void)::unlink(tmp_meta_path.c_str());
		return false;
	}
	if (::rename(tmp_meta_path.c_str(), meta_path.c_str()) != 0)
	{
		(void)::unlink(tmp_meta_path.c_str());
		return false;
	}
	return true;
}

bool metaMatchesSource(const MetaRecord &rec, const std::string &canonical_path, const struct stat &src_st)
{
	if (!rec.boot_id.empty() && rec.boot_id != currentBootId())
		return false;
	return rec.valid &&
	       rec.path == canonical_path &&
	       rec.size == static_cast<uint64_t>(src_st.st_size) &&
	       rec.mtime_sec == static_cast<int64_t>(src_st.st_mtim.tv_sec) &&
	       rec.mtime_nsec == static_cast<int64_t>(src_st.st_mtim.tv_nsec);
}

int tryOpenValidBlobLocked(const std::string &blob_path, const std::string &meta_path,
                           const std::string &canonical_path, const struct stat &src_st,
                           bool touch_lru)
{
	MetaRecord rec = readMetaFile(meta_path);
	if (!metaMatchesSource(rec, canonical_path, src_st))
		return -1;

	int fd = ::open(blob_path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return -1;
	struct stat bst;
	if (::fstat(fd, &bst) != 0 || !S_ISREG(bst.st_mode) || bst.st_size != src_st.st_size)
	{
		::close(fd);
		return -1;
	}
	if (touch_lru)
	{
		const time_t now = ::time(nullptr);
		if (now > bst.st_mtim.tv_sec + 60)
		{
			struct timespec ts[2];
			ts[0].tv_sec = 0; ts[0].tv_nsec = UTIME_NOW;
			ts[1].tv_sec = 0; ts[1].tv_nsec = UTIME_NOW;
			(void)::futimens(fd, ts);
		}
	}
	return fd;
}

// ---------------------------------------------------------------------------
// Deadlock-free non-blocking LRU eviction + dead-tmp reaper
// ---------------------------------------------------------------------------
bool isPidDead(pid_t pid)
{
	if (pid <= 0)
		return true;
	if (::kill(pid, 0) == 0)
		return false;
	return (errno == ESRCH);
}

struct VictimBlob
{
	time_t mtime = 0;
	uint64_t bytes = 0;
	std::string blob_path;
	std::string meta_path;
	std::string lock_path;
};

void maybeEvictLru(const Config &cfg, uint64_t incoming_bytes, bool force_scan = false)
{
	uint64_t fs_total_pre = 0, fs_avail_pre = 0;
	const bool have_fs_pre = queryFsSpace(cfg.cache_dir, fs_total_pre, fs_avail_pre);
	const uint64_t scan_headroom = std::min<uint64_t>(cfg.budget_bytes / 4ULL, (4ULL << 30));
	const bool low_free_pre = (have_fs_pre && fs_avail_pre < cfg.min_free_bytes + incoming_bytes + scan_headroom);

	// Throttle O(N) 3-level tree walk unless free space is tight, force_scan is set,
	// or enough bytes/time have accumulated since the last scan (avoids O(N^2) on cold fill!).
	if (!force_scan && !low_free_pre)
	{
		const uint64_t byte_thresh = std::min<uint64_t>(std::max<uint64_t>(cfg.budget_bytes / 8ULL, 256ULL << 10), (1ULL << 30));
		const uint64_t accum = g_bytes_since_evict_scan.fetch_add(incoming_bytes, std::memory_order_relaxed) + incoming_bytes;
		const int64_t now_s = static_cast<int64_t>(::time(nullptr));
		const int64_t last_s = g_last_evict_scan_ts.load(std::memory_order_relaxed);
		if (accum < byte_thresh && last_s > 0 && (now_s - last_s) < 30)
			return;
	}

	const std::string evict_lock_path = cfg.cache_dir + "/.evict.lock";
	FileLockGuard evict_lk;
	// Strictly non-blocking so eviction can NEVER deadlock or stall sibling ranks!
	if (!evict_lk.lock(evict_lock_path, LOCK_EX | LOCK_NB))
		return;

	g_bytes_since_evict_scan.store(0, std::memory_order_relaxed);
	g_last_evict_scan_ts.store(static_cast<int64_t>(::time(nullptr)), std::memory_order_relaxed);

	const std::string blobs_root = cfg.cache_dir + "/blobs";
	DIR *d0 = ::opendir(blobs_root.c_str());
	if (d0 == nullptr)
		return;

	const time_t now = ::time(nullptr);
	uint64_t total_bytes = 0;
	std::vector<VictimBlob> victims;

	struct dirent *e0 = nullptr;
	while ((e0 = ::readdir(d0)) != nullptr)
	{
		if (e0->d_name[0] == '.')
			continue;
		const std::string p1 = blobs_root + "/" + e0->d_name;
		DIR *d1 = ::opendir(p1.c_str());
		if (d1 == nullptr)
			continue;
		struct dirent *e1 = nullptr;
		while ((e1 = ::readdir(d1)) != nullptr)
		{
			if (e1->d_name[0] == '.')
				continue;
			const std::string p2 = p1 + "/" + e1->d_name;
			DIR *d2 = ::opendir(p2.c_str());
			if (d2 == nullptr)
				continue;
			struct dirent *e2 = nullptr;
			while ((e2 = ::readdir(d2)) != nullptr)
			{
				const std::string name(e2->d_name);
				if (name.empty() || name[0] == '.')
					continue;
				const std::string full = p2 + "/" + name;

				// Reap orphaned temp files from crashed processes (dead PID >=5s old, or any stale >=600s)
				const size_t tmp_pos = name.find(".tmp.");
				if (tmp_pos != std::string::npos)
				{
					struct stat tst;
					if (::lstat(full.c_str(), &tst) == 0 && S_ISREG(tst.st_mode))
					{
						const time_t age = now - tst.st_mtim.tv_sec;
						pid_t owner_pid = static_cast<pid_t>(std::strtol(name.c_str() + tmp_pos + 5, nullptr, 10));
						if ((age >= 5 && isPidDead(owner_pid)) || age >= 600)
							(void)::unlink(full.c_str());
					}
					continue;
				}

				if (name.size() > 5 && name.compare(name.size() - 5, 5, ".mrcs") == 0)
				{
					struct stat bst;
					if (::lstat(full.c_str(), &bst) == 0 && S_ISREG(bst.st_mode))
					{
						const uint64_t alloc_b = (bst.st_blocks > 0)
							? static_cast<uint64_t>(bst.st_blocks) * 512ULL
							: static_cast<uint64_t>(bst.st_size);
						total_bytes += alloc_b;
						const std::string stem = full.substr(0, full.size() - 5);
						victims.push_back(VictimBlob{
							bst.st_mtim.tv_sec,
							alloc_b,
							full,
							stem + ".meta",
							stem + ".lock"
						});
					}
				}
			}
			::closedir(d2);
		}
		::closedir(d1);
	}
	::closedir(d0);

	// Sweep orphaned dead-PID temp files in <cache_dir>/.stage_out/ (from aborted Subtract/Extract/Polish)
	const std::string stage_dir = cfg.cache_dir + "/.stage_out";
	if (DIR *ds = ::opendir(stage_dir.c_str()))
	{
		struct dirent *es = nullptr;
		while ((es = ::readdir(ds)) != nullptr)
		{
			const std::string name(es->d_name);
			if (name.size() > 5 && name.compare(0, 5, "mrcs_") == 0)
			{
				const std::string full = stage_dir + "/" + name;
				struct stat tst;
				if (::lstat(full.c_str(), &tst) == 0 && S_ISREG(tst.st_mode))
				{
					const time_t age = now - tst.st_mtim.tv_sec;
					pid_t owner_pid = static_cast<pid_t>(std::strtol(name.c_str() + 5, nullptr, 10));
					if (age >= 5 && isPidDead(owner_pid))
						(void)::unlink(full.c_str());
				}
			}
		}
		::closedir(ds);
	}

	uint64_t fs_total = 0, fs_avail = 0;
	const bool have_fs = queryFsSpace(cfg.cache_dir, fs_total, fs_avail);
	const uint64_t need_free = cfg.min_free_bytes + incoming_bytes;
	const bool over_budget = (total_bytes + incoming_bytes > cfg.budget_bytes);
	const bool under_free = (have_fs && fs_avail < need_free);
	if (!over_budget && !under_free)
		return;

	std::sort(victims.begin(), victims.end(),
		[](const VictimBlob &a, const VictimBlob &b) { return a.mtime < b.mtime; });

	const uint64_t initial_fs_avail = fs_avail;
	uint64_t freed_this_pass = 0;
	for (const VictimBlob &v : victims)
	{
		if (have_fs)
			(void)queryFsSpace(cfg.cache_dir, fs_total, fs_avail);
		const uint64_t effective_avail = std::max(fs_avail, initial_fs_avail + freed_this_pass);
		const bool still_over_budget = (total_bytes + incoming_bytes > cfg.budget_bytes);
		const bool still_under_free = (have_fs && effective_avail < need_free);
		if (!still_over_budget && !still_under_free)
			break;

		FileLockGuard vlk;
		// Non-blocking LOCK_EX: skips any entry currently being read-validated or populated
		if (!vlk.lock(v.lock_path, LOCK_EX | LOCK_NB))
			continue;

		// Unlink .meta BEFORE .mrcs so no reader ever observes .meta without its blob,
		// then unlink .lock under LOCK_EX so 0-byte lock dentries don't accumulate forever
		// (FileLockGuard verifies inode identity after flock, making .lock unlink safe!).
		(void)::unlink(v.meta_path.c_str());
		if (::unlink(v.blob_path.c_str()) == 0)
		{
			(void)::unlink(v.lock_path.c_str());
			total_bytes = (total_bytes >= v.bytes) ? (total_bytes - v.bytes) : 0;
			freed_this_pass += v.bytes;
			g_stat_evictions.fetch_add(1, std::memory_order_relaxed);
			g_stat_bytes_evicted.fetch_add(v.bytes, std::memory_order_relaxed);
		}
	}
}

bool copyFileSequential(const std::string &src_path, const std::string &dst_tmp_path, uint64_t expected_size)
{
	int sfd = ::open(src_path.c_str(), O_RDONLY | O_CLOEXEC);
	if (sfd < 0)
		return false;
#ifdef POSIX_FADV_SEQUENTIAL
	(void)::posix_fadvise(sfd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
	int dfd = ::open(dst_tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0664);
	if (dfd < 0)
	{
		::close(sfd);
		return false;
	}
	(void)::fchmod(dfd, 0664);

	const size_t chunk_sz = (4ULL << 20);
	std::vector<uint8_t> buf(std::min<size_t>(chunk_sz, static_cast<size_t>(std::max<uint64_t>(4096ULL, expected_size))));
	uint64_t copied = 0;
	bool ok = true;
	while (true)
	{
		ssize_t n = ::read(sfd, buf.data(), buf.size());
		if (n < 0)
		{
			if (errno == EINTR)
				continue;
			ok = false;
			break;
		}
		if (n == 0)
			break;
		if (!writeAll(dfd, buf.data(), static_cast<size_t>(n)))
		{
			if (errno == ENOSPC && !g_warned_enospc.exchange(true))
			{
				std::cerr << "WARNING: RELION_LOCAL_CACHE_DIR out of space (ENOSPC); "
				          << "falling back gracefully to direct reads." << std::endl;
			}
			ok = false;
			break;
		}
		copied += static_cast<uint64_t>(n);
	}

	::close(sfd);
	if (ok && shouldFsyncCacheBlobs() && ::fdatasync(dfd) != 0)
		ok = false;
	if (::close(dfd) != 0)
		ok = false;

	if (!ok || copied != expected_size)
	{
		(void)::unlink(dst_tmp_path.c_str());
		return false;
	}
	return true;
}

struct EntryPaths
{
	std::string shard_dir;
	std::string blob_path;
	std::string meta_path;
	std::string lock_path;
	std::string hash;
};

EntryPaths makeEntryPaths(const std::string &cache_dir, const std::string &canonical_path)
{
	EntryPaths ep;
	ep.hash = sha256Hex(canonical_path);
	ep.shard_dir = cache_dir + "/blobs/" + ep.hash.substr(0, 2) + "/" + ep.hash.substr(2, 2);
	const std::string base = ep.shard_dir + "/" + ep.hash;
	ep.blob_path = base + ".mrcs";
	ep.meta_path = base + ".meta";
	ep.lock_path = base + ".lock";
	return ep;
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
int getMode()
{
	ensureConfigLoaded();
	return g_fast_mode.load(std::memory_order_relaxed);
}

void reloadConfig()
{
	std::lock_guard<std::mutex> lk(g_cfg_mtx);
	loadConfigLocked();
}

std::string getCacheDir()
{
	return snapshotConfig().cache_dir;
}

double getCacheBudgetGb()
{
	return static_cast<double>(snapshotConfig().budget_bytes) / (1024.0 * 1024.0 * 1024.0);
}

bool isEnabled()
{
	ensureConfigLoaded();
	if (!g_fast_active.load(std::memory_order_acquire))
		return false;
	if (g_legacy_scratch_active.load(std::memory_order_acquire))
		return false;
	if (t_scoped_disable_depth > 0)
		return false;
	return true;
}

void setLegacyScratchActive(bool active)
{
	g_legacy_scratch_active.store(active, std::memory_order_release);
}

bool isLegacyScratchActive()
{
	return g_legacy_scratch_active.load(std::memory_order_acquire);
}

ScopedDisable::ScopedDisable() { t_scoped_disable_depth++; }
ScopedDisable::~ScopedDisable() { if (t_scoped_disable_depth > 0) t_scoped_disable_depth--; }

bool isRemotePath(const std::string &path, bool ignore_force)
{
	struct stat st;
	if (::stat(path.c_str(), &st) != 0)
		return false;
	if (!ignore_force)
	{
		Config cfg = snapshotConfig();
		if (cfg.force_local)
			return true;
	}
	return isRemoteDev(st.st_dev, path);
}

std::string describePathFilesystem(const std::string &path)
{
	return classifyPathFs(path).second;
}

OpenResult openForRead(const std::string &src_path)
{
	OpenResult out;
	if (src_path.empty() || !isEnabled())
		return out;

	struct stat src_st;
	if (::stat(src_path.c_str(), &src_st) != 0 || !S_ISREG(src_st.st_mode) || src_st.st_size <= 0)
		return out;

	const Config cfg = snapshotConfig();
	if (!cfg.configured || cfg.mode <= 0)
		return out;

	// Never cache a file already residing on the same filesystem as the cache (unless forced for tests)
	if (!cfg.force_local)
	{
		if (src_st.st_dev == cfg.cache_dev)
			return out;
		if (!isRemoteDev(src_st.st_dev, src_path))
			return out;
	}

	const uint64_t src_size = static_cast<uint64_t>(src_st.st_size);
	if (src_size > cfg.max_file_bytes || src_size > cfg.budget_bytes)
	{
		g_stat_fallbacks.fetch_add(1, std::memory_order_relaxed);
		return out;
	}

	char rp_buf[PATH_MAX];
	std::string canonical_path;
	if (::realpath(src_path.c_str(), rp_buf) != nullptr)
		canonical_path = rp_buf;
	else if (!src_path.empty() && src_path[0] == '/')
		canonical_path = src_path;
	else
		return out; // Never hash a CWD-dependent relative path on realpath() failure

	// Reject paths containing newlines (incompatible with line-oriented .meta sidecar)
	if (canonical_path.find('\n') != std::string::npos || canonical_path.find('\r') != std::string::npos)
		return out;

	// Guard against caching files already located inside cache_dir
	if (canonical_path.size() > cfg.cache_dir.size() &&
	    canonical_path.compare(0, cfg.cache_dir.size(), cfg.cache_dir) == 0 &&
	    canonical_path[cfg.cache_dir.size()] == '/')
		return out;

	const EntryPaths ep = makeEntryPaths(cfg.cache_dir, canonical_path);
	if (!mkdirParents(ep.shard_dir))
	{
		g_stat_fallbacks.fetch_add(1, std::memory_order_relaxed);
		return out;
	}

	// Fast hit path under LOCK_SH: validates .meta + opens blob FD atomically
	{
		FileLockGuard sh_lk;
		if (!sh_lk.lock(ep.lock_path, LOCK_SH))
		{
			g_stat_fallbacks.fetch_add(1, std::memory_order_relaxed);
			return out;
		}
		int bfd = tryOpenValidBlobLocked(ep.blob_path, ep.meta_path, canonical_path, src_st, /*touch_lru=*/true);
		if (bfd >= 0)
		{
			g_stat_hits.fetch_add(1, std::memory_order_relaxed);
			out.fd = bfd;
			out.from_cache = true;
			out.resolved_path = ep.blob_path;
			out.source_path = canonical_path;
			return out;
		}
	}

	// Miss path: deduplicate within the current process first
	std::shared_ptr<InFlightEntry> my_inflight;
	bool is_leader = false;
	{
		std::unique_lock<std::mutex> lk(g_inflight_mtx);
		auto it = g_inflight_map.find(ep.hash);
		if (it != g_inflight_map.end())
		{
			auto waiter = it->second;
			waiter->cv.wait(lk, [&]() { return waiter->done; });
		}
		else
		{
			my_inflight = std::make_shared<InFlightEntry>();
			g_inflight_map.emplace(ep.hash, my_inflight);
			is_leader = true;
		}
	}

	struct InFlightReleaseGuard
	{
		std::string key;
		std::shared_ptr<InFlightEntry> entry;
		~InFlightReleaseGuard()
		{
			if (entry)
			{
				std::lock_guard<std::mutex> lk(g_inflight_mtx);
				entry->done = true;
				g_inflight_map.erase(key);
				entry->cv.notify_all();
			}
		}
	} inflight_guard{ep.hash, my_inflight};

	if (!is_leader)
	{
		// Another thread in this process just finished populating this entry; re-try fast hit!
		FileLockGuard sh_lk;
		if (sh_lk.lock(ep.lock_path, LOCK_SH))
		{
			int bfd = tryOpenValidBlobLocked(ep.blob_path, ep.meta_path, canonical_path, src_st, /*touch_lru=*/true);
			if (bfd >= 0)
			{
				g_stat_hits.fetch_add(1, std::memory_order_relaxed);
				out.fd = bfd;
				out.from_cache = true;
				out.resolved_path = ep.blob_path;
				out.source_path = canonical_path;
				return out;
			}
		}
		// If leader failed/fell back, fall back cleanly to source without redundant NFS copy
		g_stat_fallbacks.fetch_add(1, std::memory_order_relaxed);
		return out;
	}

	// Evict before acquiring per-entry exclusive lock (deadlock-free lock ordering)
	maybeEvictLru(cfg, src_size);

	// Exclusive per-entry flock coordinates across MPI ranks and concurrent jobs on this node
	FileLockGuard ex_lk;
	if (!ex_lk.lock(ep.lock_path, LOCK_EX))
	{
		g_stat_fallbacks.fetch_add(1, std::memory_order_relaxed);
		return out;
	}

	// Double-check after acquiring LOCK_EX: another MPI rank may have populated while we waited!
	{
		int bfd = tryOpenValidBlobLocked(ep.blob_path, ep.meta_path, canonical_path, src_st, /*touch_lru=*/true);
		if (bfd >= 0)
		{
			g_stat_hits.fetch_add(1, std::memory_order_relaxed);
			out.fd = bfd;
			out.from_cache = true;
			out.resolved_path = ep.blob_path;
			out.source_path = canonical_path;
			return out;
		}
	}

	// Verify available space before writing to NVMe
	uint64_t fs_total = 0, fs_avail = 0;
	if (queryFsSpace(cfg.cache_dir, fs_total, fs_avail))
	{
		if (fs_avail < cfg.min_free_bytes + src_size)
		{
			maybeEvictLru(cfg, src_size, /*force_scan=*/true);
			(void)queryFsSpace(cfg.cache_dir, fs_total, fs_avail);
			if (fs_avail < cfg.min_free_bytes + src_size)
			{
				if (!g_warned_enospc.exchange(true))
				{
					std::cerr << "WARNING: RELION_LOCAL_CACHE_DIR '" << cfg.cache_dir
					          << "' free space (" << (static_cast<double>(fs_avail) / (1024.0 * 1024.0 * 1024.0))
					          << " GiB) below floor; falling back to direct source reads." << std::endl;
				}
				g_stat_fallbacks.fetch_add(1, std::memory_order_relaxed);
				return out;
			}
		}
	}

	const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
	const std::string suffix = ".tmp." + std::to_string(static_cast<long long>(::getpid())) + "." + std::to_string(seq);
	const std::string tmp_blob = ep.shard_dir + "/" + ep.hash + suffix + ".mrcs";
	const std::string tmp_meta = ep.shard_dir + "/" + ep.hash + suffix + ".meta";

	if (!copyFileSequential(canonical_path, tmp_blob, src_size))
	{
		g_stat_fallbacks.fetch_add(1, std::memory_order_relaxed);
		return out;
	}

	// Verify source file did not mutate or get replaced mid-copy!
	struct stat src_st_after;
	if (::stat(canonical_path.c_str(), &src_st_after) != 0 ||
	    src_st_after.st_dev != src_st.st_dev ||
	    src_st_after.st_ino != src_st.st_ino ||
	    src_st_after.st_size != src_st.st_size ||
	    src_st_after.st_mtim.tv_sec != src_st.st_mtim.tv_sec ||
	    src_st_after.st_mtim.tv_nsec != src_st.st_mtim.tv_nsec)
	{
		(void)::unlink(tmp_blob.c_str());
		g_stat_fallbacks.fetch_add(1, std::memory_order_relaxed);
		return out;
	}

	// Crash-safe atomic publish order:
	// 1. Invalidate any stale .meta FIRST (so a crash mid-replace can NEVER pair old .meta with new .mrcs!)
	// 2. Rename fdatasync'd .mrcs into place
	// 3. Rename fdatasync'd .meta into place
	(void)::unlink(ep.meta_path.c_str());
	if (::rename(tmp_blob.c_str(), ep.blob_path.c_str()) != 0)
	{
		(void)::unlink(tmp_blob.c_str());
		g_stat_fallbacks.fetch_add(1, std::memory_order_relaxed);
		return out;
	}
	if (!writeMetaAtomic(ep.meta_path, tmp_meta, canonical_path, src_st))
	{
		(void)::unlink(ep.blob_path.c_str());
		g_stat_fallbacks.fetch_add(1, std::memory_order_relaxed);
		return out;
	}

	int bfd = ::open(ep.blob_path.c_str(), O_RDONLY | O_CLOEXEC);
	if (bfd < 0)
	{
		g_stat_fallbacks.fetch_add(1, std::memory_order_relaxed);
		return out;
	}

	g_stat_misses_populated.fetch_add(1, std::memory_order_relaxed);
	g_stat_bytes_populated.fetch_add(src_size, std::memory_order_relaxed);
	out.fd = bfd;
	out.from_cache = true;
	out.resolved_path = ep.blob_path;
	out.source_path = canonical_path;
	return out;
}

bool verifyReadAgainstSource(
	const std::string &source_path,
	off_t offset,
	const void *cached_buf,
	size_t nbytes,
	std::string &err_out)
{
	if (nbytes == 0)
		return true;
	int sfd = ::open(source_path.c_str(), O_RDONLY | O_CLOEXEC);
	if (sfd < 0)
	{
		err_out = "cannot open source '" + source_path + "' for =2 verification (errno=" + std::to_string(errno) + ")";
		return false;
	}
	std::vector<uint8_t> ref(nbytes);
	const bool ok = preadAll(sfd, ref.data(), nbytes, offset);
	::close(sfd);
	if (!ok)
	{
		err_out = "pread failed on source '" + source_path + "' at offset " + std::to_string(static_cast<long long>(offset));
		return false;
	}
	if (std::memcmp(ref.data(), cached_buf, nbytes) != 0)
	{
		size_t first_diff = 0;
		const uint8_t *cb = static_cast<const uint8_t *>(cached_buf);
		while (first_diff < nbytes && ref[first_diff] == cb[first_diff])
			first_diff++;
		err_out = "bitwise mismatch on '" + source_path + "' at offset "
		        + std::to_string(static_cast<long long>(offset) + static_cast<long long>(first_diff))
		        + " (cached=" + std::to_string(static_cast<int>(cb[first_diff]))
		        + " vs source=" + std::to_string(static_cast<int>(ref[first_diff])) + ")";
		return false;
	}
	g_stat_verified_chunks.fetch_add(1, std::memory_order_relaxed);
	g_stat_verified_bytes.fetch_add(static_cast<uint64_t>(nbytes), std::memory_order_relaxed);
	return true;
}

bool verifyFdAgainstSource(
	int cached_fd,
	const std::string &source_path,
	size_t max_bytes,
	std::string &err_out)
{
	struct stat cst;
	if (::fstat(cached_fd, &cst) != 0 || cst.st_size < 0)
	{
		err_out = "fstat failed on cached_fd for '" + source_path + "'";
		return false;
	}
	const uint64_t total_len = static_cast<uint64_t>(cst.st_size);
	const uint64_t check_len = (max_bytes > 0 && max_bytes < total_len) ? static_cast<uint64_t>(max_bytes) : total_len;
	if (check_len == 0)
		return true;

	int sfd = ::open(source_path.c_str(), O_RDONLY | O_CLOEXEC);
	if (sfd < 0)
	{
		err_out = "cannot open source '" + source_path + "' for =2 verification";
		return false;
	}

	const size_t chunk_sz = static_cast<size_t>(std::min<uint64_t>(check_len, (1ULL << 20)));
	std::vector<uint8_t> cbuf(chunk_sz), sbuf(chunk_sz);
	uint64_t off = 0;
	while (off < check_len)
	{
		const size_t n = static_cast<size_t>(std::min<uint64_t>(chunk_sz, check_len - off));
		if (!preadAll(cached_fd, cbuf.data(), n, static_cast<off_t>(off)) ||
		    !preadAll(sfd, sbuf.data(), n, static_cast<off_t>(off)))
		{
			::close(sfd);
			err_out = "pread failed during =2 fd verification on '" + source_path + "' at offset " + std::to_string(off);
			return false;
		}
		if (std::memcmp(cbuf.data(), sbuf.data(), n) != 0)
		{
			::close(sfd);
			err_out = "bitwise mismatch during =2 fd verification on '" + source_path + "' near offset " + std::to_string(off);
			return false;
		}
		g_stat_verified_chunks.fetch_add(1, std::memory_order_relaxed);
		g_stat_verified_bytes.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
		off += n;
	}
	::close(sfd);
	return true;
}

bool ingestFromLocalFile(const std::string &nfs_dest_path, const std::string &local_staged_path, bool move_local)
{
	if (nfs_dest_path.empty() || local_staged_path.empty() || !isEnabled())
		return false;

	const Config cfg = snapshotConfig();
	if (!cfg.configured || cfg.mode <= 0)
		return false;

	struct stat dst_st, loc_st;
	if (::stat(nfs_dest_path.c_str(), &dst_st) != 0 || !S_ISREG(dst_st.st_mode) || dst_st.st_size <= 0)
		return false;
	if (::stat(local_staged_path.c_str(), &loc_st) != 0 || !S_ISREG(loc_st.st_mode) || loc_st.st_size != dst_st.st_size)
		return false;

	if (!cfg.force_local && !isRemoteDev(dst_st.st_dev, nfs_dest_path))
		return false;

	const uint64_t fsz = static_cast<uint64_t>(dst_st.st_size);
	if (fsz > cfg.max_file_bytes || fsz > cfg.budget_bytes)
		return false;

	char rp_buf[PATH_MAX];
	std::string canonical_dest;
	if (::realpath(nfs_dest_path.c_str(), rp_buf) != nullptr)
		canonical_dest = rp_buf;
	else if (!nfs_dest_path.empty() && nfs_dest_path[0] == '/')
		canonical_dest = nfs_dest_path;
	else
		return false; // Never hash a CWD-dependent relative path on realpath() failure
	if (canonical_dest.find('\n') != std::string::npos || canonical_dest.find('\r') != std::string::npos)
		return false;

	const EntryPaths ep = makeEntryPaths(cfg.cache_dir, canonical_dest);
	if (!mkdirParents(ep.shard_dir))
		return false;

	maybeEvictLru(cfg, fsz);

	FileLockGuard ex_lk;
	if (!ex_lk.lock(ep.lock_path, LOCK_EX | LOCK_NB))
		return false;

	const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
	const std::string suffix = ".tmp." + std::to_string(static_cast<long long>(::getpid())) + "." + std::to_string(seq);
	const std::string tmp_blob = ep.shard_dir + "/" + ep.hash + suffix + ".mrcs";
	const std::string tmp_meta = ep.shard_dir + "/" + ep.hash + suffix + ".meta";

	bool staged_ok = false;
	if (move_local && loc_st.st_dev == cfg.cache_dev)
	{
		// Atomic same-FS ownership transfer (zero copy & no shared-inode mutation risk!)
		if (::rename(local_staged_path.c_str(), tmp_blob.c_str()) == 0)
		{
			(void)::chmod(tmp_blob.c_str(), 0664);
			if (shouldFsyncCacheBlobs())
			{
				int dfd = ::open(tmp_blob.c_str(), O_RDWR | O_CLOEXEC);
				if (dfd < 0)
					dfd = ::open(tmp_blob.c_str(), O_RDONLY | O_CLOEXEC);
				if (dfd >= 0)
				{
					const bool sync_ok = (::fdatasync(dfd) == 0);
					const bool close_ok = (::close(dfd) == 0);
					if (sync_ok && close_ok)
						staged_ok = true;
					else
						(void)::unlink(tmp_blob.c_str());
				}
				else
				{
					(void)::unlink(tmp_blob.c_str());
				}
			}
			else
			{
				staged_ok = true;
			}
		}
	}
	if (!staged_ok)
	{
		uint64_t fs_total = 0, fs_avail = 0;
		if (queryFsSpace(cfg.cache_dir, fs_total, fs_avail) && fs_avail < cfg.min_free_bytes + fsz)
		{
			maybeEvictLru(cfg, fsz, /*force_scan=*/true);
			(void)queryFsSpace(cfg.cache_dir, fs_total, fs_avail);
			if (fs_avail < cfg.min_free_bytes + fsz)
				return false;
		}
		staged_ok = copyFileSequential(local_staged_path, tmp_blob, fsz);
	}
	if (!staged_ok)
		return false;

	// Re-check destination stability before publishing
	struct stat dst_st_after;
	if (::stat(canonical_dest.c_str(), &dst_st_after) != 0 ||
	    dst_st_after.st_size != dst_st.st_size ||
	    dst_st_after.st_mtim.tv_sec != dst_st.st_mtim.tv_sec ||
	    dst_st_after.st_mtim.tv_nsec != dst_st.st_mtim.tv_nsec)
	{
		(void)::unlink(tmp_blob.c_str());
		return false;
	}

	(void)::unlink(ep.meta_path.c_str());
	if (::rename(tmp_blob.c_str(), ep.blob_path.c_str()) != 0)
	{
		(void)::unlink(tmp_blob.c_str());
		return false;
	}
	if (!writeMetaAtomic(ep.meta_path, tmp_meta, canonical_dest, dst_st))
	{
		(void)::unlink(ep.blob_path.c_str());
		return false;
	}

	g_stat_misses_populated.fetch_add(1, std::memory_order_relaxed);
	g_stat_bytes_populated.fetch_add(fsz, std::memory_order_relaxed);
	return true;
}

CacheStats getStats()
{
	CacheStats s;
	s.hits = g_stat_hits.load(std::memory_order_relaxed);
	s.misses_populated = g_stat_misses_populated.load(std::memory_order_relaxed);
	s.bytes_populated = g_stat_bytes_populated.load(std::memory_order_relaxed);
	s.evictions = g_stat_evictions.load(std::memory_order_relaxed);
	s.bytes_evicted = g_stat_bytes_evicted.load(std::memory_order_relaxed);
	s.fallbacks = g_stat_fallbacks.load(std::memory_order_relaxed);
	s.verified_chunks = g_stat_verified_chunks.load(std::memory_order_relaxed);
	s.verified_bytes = g_stat_verified_bytes.load(std::memory_order_relaxed);
	return s;
}

void resetStats()
{
	g_stat_hits.store(0, std::memory_order_relaxed);
	g_stat_misses_populated.store(0, std::memory_order_relaxed);
	g_stat_bytes_populated.store(0, std::memory_order_relaxed);
	g_stat_evictions.store(0, std::memory_order_relaxed);
	g_stat_bytes_evicted.store(0, std::memory_order_relaxed);
	g_stat_fallbacks.store(0, std::memory_order_relaxed);
	g_stat_verified_chunks.store(0, std::memory_order_relaxed);
	g_stat_verified_bytes.store(0, std::memory_order_relaxed);
}

void printStatsSummary(const char *tag)
{
	const CacheStats s = getStats();
	if (s.hits == 0 && s.misses_populated == 0 && s.fallbacks == 0 && s.verified_chunks == 0)
		return;
	const double pop_gb = static_cast<double>(s.bytes_populated) / (1024.0 * 1024.0 * 1024.0);
	const double evict_gb = static_cast<double>(s.bytes_evicted) / (1024.0 * 1024.0 * 1024.0);
	std::ostringstream oss;
	oss << " [RELION_LOCAL_CACHE";
	if (tag != nullptr && tag[0] != '\0')
		oss << ":" << tag;
	oss << " pid=" << static_cast<long long>(::getpid())
	    << "] dir=" << getCacheDir()
	    << " hits=" << s.hits
	    << " populated=" << s.misses_populated << " (" << pop_gb << " GiB)"
	    << " evictions=" << s.evictions << " (" << evict_gb << " GiB)"
	    << " fallbacks=" << s.fallbacks;
	if (s.verified_chunks > 0)
	{
		const double ver_mb = static_cast<double>(s.verified_bytes) / (1024.0 * 1024.0);
		oss << " self_check_PASS=" << s.verified_chunks << " chunks (" << ver_mb << " MiB)";
	}
	oss << "\n";
	std::cout << oss.str() << std::flush;
}

} // namespace relion_cache
