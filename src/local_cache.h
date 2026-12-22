// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Source-mirrored persistent local NVMe cache for remote/slow storage (NFS/SMB).
 *
 * Design invariants:
 *   - Keyed by canonical source path (SHA-256 sharded) + validated against
 *     (realpath, st_size, st_mtim.tv_sec, st_mtim.tv_nsec) in a .meta sidecar.
 *   - Survives Select/Subset/Class2D/Class3D/Refine3D/MultiBody/CtfRefine/
 *     Subtract/Reconstruct automatically without monolithic stack repacking.
 *   - Multi-thread + multi-process/MPI-rank safe via intra-process in-flight
 *     dedup + per-entry flock + atomic temp-file write + rename() publish.
 *   - Deadlock-free LRU eviction (non-blocking LOCK_EX|LOCK_NB on both global
 *     eviction lock and victim locks) respecting RELION_LOCAL_CACHE_GB and
 *     emergency free-space floor (RELION_LOCAL_CACHE_MIN_FREE_GB).
 *   - Zero overhead on local NVMe/SSD/HDD via statfs() remote-FS auto-detection.
 *   - Fully preserves legacy --scratch_dir / --keep_scratch / --reuse_scratch /
 *     --preread_images / --auto_scratch via setLegacyScratchActive() & ScopedDisable.
 *   - Runtime toggle RELION_LOCAL_CACHE: 0=off/legacy, 1=on (default), 2=live self-check.
 *
 ***************************************************************************/
#ifndef RELION_LOCAL_CACHE_H_
#define RELION_LOCAL_CACHE_H_

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <sys/types.h>

namespace relion_cache
{

struct CacheStats
{
	uint64_t hits = 0;
	uint64_t misses_populated = 0;
	uint64_t bytes_populated = 0;
	uint64_t evictions = 0;
	uint64_t bytes_evicted = 0;
	uint64_t fallbacks = 0;
	uint64_t verified_chunks = 0;
	uint64_t verified_bytes = 0;
};

struct OpenResult
{
	int fd = -1;               // Open O_RDONLY file descriptor (caller owns and must close)
	bool from_cache = false;   // True if fd points to local NVMe cache blob
	std::string resolved_path; // Path actually opened (cache blob path or source path)
	std::string source_path;   // Canonical source path (for =2 live self-check)
};

// Runtime toggle: 0 = off/legacy, 1 = on (default), 2 = live self-check against source.
int getMode();

// Runtime toggle for Wave 2 STA Pool I/O and Local NVMe Cache optimizations:
//   0 = off (stock/legacy behavior), 1 = on (default), 2 = live self-check.
//   Respects RELION_STOCK_PARITY=1 -> 0.
inline int tomoIoOptMode()
{
	static const int mode = []() -> int {
		const char *sp = std::getenv("RELION_STOCK_PARITY");
		if (sp != nullptr && sp[0] != '\0' && std::atoi(sp) != 0)
			return 0;
		const char *env = std::getenv("RELION_TOMO_IO_OPT");
		if (env == nullptr || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

// Reload environment configuration (RELION_LOCAL_CACHE, RELION_LOCAL_CACHE_DIR,
// RELION_LOCAL_CACHE_GB, RELION_LOCAL_CACHE_MIN_FREE_GB, RELION_LOCAL_CACHE_FORCE_LOCAL).
// Useful for GUI sessions or unit tests that mutate env vars in-process.
void reloadConfig();

// Returns the configured local cache root directory (empty if unset or unusable).
std::string getCacheDir();

// Returns configured cache size limit in GiB.
double getCacheBudgetGb();

// Returns true when cache is configured (RELION_LOCAL_CACHE > 0, valid RELION_LOCAL_CACHE_DIR)
// and neither process-level legacy scratch nor thread-local ScopedDisable is active.
bool isEnabled();

// Mark legacy RELION scratch (--scratch_dir, --auto_scratch, --preread_images) active
// for the current process so RELION_LOCAL_CACHE never interferes or double-copies.
void setLegacyScratchActive(bool active);
bool isLegacyScratchActive();

// Thread-local RAII guard to temporarily bypass local cache (e.g., inside copyParticlesToScratch,
// prereadImages, or =2 reference reads).
class ScopedDisable
{
public:
	ScopedDisable();
	~ScopedDisable();
	ScopedDisable(const ScopedDisable &) = delete;
	ScopedDisable &operator=(const ScopedDisable &) = delete;
};

// Detect whether path resides on a remote/network filesystem (NFS, SMB/CIFS, FUSE,
// Lustre, GPFS, BeeGFS, CephFS, 9P, AFS) via statfs() cached per st_dev.
// Returns true for local paths ONLY if ignore_force == false and RELION_LOCAL_CACHE_FORCE_LOCAL=1.
bool isRemotePath(const std::string &path, bool ignore_force = false);

// Return human-readable filesystem class for UI/diagnostics (e.g., "NFS", "SMB/CIFS", "Local").
std::string describePathFilesystem(const std::string &path);

// Resolve src_path through the source-mirrored local NVMe cache and return an open O_RDONLY FD.
// - If cache is disabled, src_path is local (not remote), file exceeds budget, or cache I/O
//   fails/ENOSPC: returns OpenResult with fd = -1, from_cache = false (caller opens src_path).
// - On cache hit: validates (realpath, size, mtime) under LOCK_SH, opens blob FD, touches LRU
//   mtime (throttled), and returns OpenResult{fd, from_cache=true, ...}.
// - On cache miss: deduplicates intra-process and inter-process (flock LOCK_EX), evicts LRU if
//   needed, copies src_path sequentially to atomic temp file, verifies size & mtime stability,
//   publishes via rename(), and returns open blob FD.
OpenResult openForRead(const std::string &src_path);

// Live self-check helper for RELION_LOCAL_CACHE=2:
// Reads [offset, offset + nbytes) directly from canonical source_path and compares bit-for-bit
// against cached_buf. Returns true on exact match; sets err_out and returns false on mismatch.
bool verifyReadAgainstSource(
	const std::string &source_path,
	off_t offset,
	const void *cached_buf,
	size_t nbytes,
	std::string &err_out);

// Full-file live self-check helper for RELION_LOCAL_CACHE=2 (used by fImageHandler::openFile
// and 1024B MRC header verification): verifies [0, max_bytes) (or whole file if max_bytes == 0)
// of an open cached_fd against source_path without altering cached_fd's file offset (uses pread).
bool verifyFdAgainstSource(
	int cached_fd,
	const std::string &source_path,
	size_t max_bytes,
	std::string &err_out);

// Optional write-through ingestion (used by Wave 2 local-staged output flushers):
// After an output .mrcs has been atomically published to nfs_dest_path on remote storage,
// ingest an identical local NVMe copy (local_staged_path) into the cache.
// When move_local == true (caller will no longer access local_staged_path), moves atomically
// on same-FS via rename() (zero extra copy & no shared-inode mutation risk); otherwise copies.
bool ingestFromLocalFile(const std::string &nfs_dest_path, const std::string &local_staged_path, bool move_local = false);

// Snapshot current process cache statistics.
CacheStats getStats();

// Reset per-process statistics (mainly for tests).
void resetStats();

// Print a concise one-line telemetry summary to std::cout if any cache activity occurred.
void printStatsSummary(const char *tag = nullptr);

} // namespace relion_cache

#endif // RELION_LOCAL_CACHE_H_
