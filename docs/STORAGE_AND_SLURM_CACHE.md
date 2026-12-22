# Slow-Storage (NFS / NAS) Acceleration & Optimal SLURM Local-NVMe Cache Guide

Modern multi-GPU cryo-EM workstations process particles up to **10x-15x faster** under RELION-5 Neon than under Stock RELION 5.1.1, which frequently shifts the bottleneck from GPU compute to shared network storage (NFS, SMB/CIFS, Lustre, GPFS, BeeGFS, or NAS).

RELION-5 Neon `v5.0.4` introduces a complete, **math-preserving**, crash-safe local NVMe caching and async-I/O stack designed for both standalone workstations and SLURM clusters while keeping **100% backward compatibility** with all legacy Stock RELION scratch workflows (`--scratch_dir`, `--keep_scratch`, `--reuse_scratch`, `--preread_images`, and `--auto_scratch`).

---

## 1. Why Stock `--keep_scratch` / `--reuse_scratch` Breaks Down in Real SPA Workflows

Stock RELION's `--scratch_dir` + `--keep_scratch` + `--reuse_scratch` mechanism has three structural limitations:

1. **Subset invalidation after every `Select`, `Class2D`, or `Class3D` split**: Stock RELION repacks particles into monolithic `opticsgroupN_particles.mrcs` stacks indexed sequentially by row order. Selecting a subset of particles invalidates the sequential index and forces a full re-copy from NFS.
2. **Shared `relion_volatile/` directory collisions**: Concurrent jobs targeting the same `--scratch_dir` share `relion_volatile/`, where cleanup or overwrites from one job can corrupt or wipe another job's scratch files.
3. **Blocking upfront copy before Iteration 1 (MPI)**: Stock MPI jobs copy the entire particle stack to scratch before Iteration 1 begins (lazy copy was previously restricted to non-MPI jobs without `--keep_scratch`), stalling GPUs for minutes at job startup.

---

## 2. Source-Mirrored Persistent Local NVMe Cache (`RELION_LOCAL_CACHE`)

RELION-5 Neon `v5.0.4` solves all three limitations with a **source-mirrored persistent local NVMe cache** (`src/local_cache.{h,cpp}`):

- **Content-identity keying**: Original source `.mrcs` / `.mrc` files (including SPA particle stacks, STA 2D tilt-series stacks, and cryo-ET tilt-series / tomogram `.mrc` volumes in `v5.0.5` when `RELION_TOMO_IO_OPT=1`) are cached individually and keyed by a canonical hash of `(realpath, file_size, mtime)`.
- **Survives every `Select`, `Split`, `Class2D`, and `Class3D` subset**: Because cached entries mirror the original source `.mrcs` files rather than repacked monoliths, any downstream subset STAR file (`Class2D -> Select -> InitialModel -> Class3D -> Refine3D -> MultiBody -> CtfRefine -> Subtract -> Reconstruct`) immediately hits **100% warm local NVMe** with **0 NFS reads**.
- **Automatic remote-mount detection (`statfs()`)**: Only files residing on remote filesystems (NFS, SMB/CIFS, Lustre, GPFS, BeeGFS, FUSE/SSHFS, Ceph, Gluster) are cached. Files already on local NVMe/SSD/tmpfs bypass the cache completely with zero overhead (set `RELION_LOCAL_CACHE_FORCE_LOCAL=1` only for testing).
- **Multi-process and multi-rank safe**: Uses per-entry POSIX `flock()` locks, temporary staging files (`*.tmp.<pid>.<tid>`), and atomic `rename()` publication so concurrent MPI ranks or simultaneous multi-user jobs on the same workstation never race or observe partial files.
- **Automatic LRU eviction & free-space guard**: Enforces a hard cache size budget (`RELION_LOCAL_CACHE_GB`) and minimum free-space watermark (`RELION_LOCAL_CACHE_MIN_FREE_GB`) via LRU eviction based on sidecar access timestamps, gracefully falling back to direct source reads if a single stack exceeds the file cap or disk space runs low.
- **Crash-safe persistence (`RELION_LOCAL_CACHE_FSYNC`, Linux `boot_id` in `v5.0.6`)**: When `RELION_LOCAL_CACHE_FSYNC=0` (default with `RELION_TOMO_IO_OPT=1`), `.meta` sidecars stamp `/proc/sys/kernel/random/boot_id` so un-fsynced disposable cache blobs invalidate automatically after a node reboot or power loss; set `RELION_LOCAL_CACHE_FSYNC=1` to `fdatasync` cached blobs (including same-FS moved stage-out files) and persist entries across reboots.
- **Lazy copy-on-first-pass for BOTH non-MPI and MPI jobs**: Eliminates the blocking pre-Iteration-1 copy stall in `Refine3D`, `Class3D`, `MultiBody`, `Class2D`, and `InitialModel`. Each source `.mrcs` stack is copied once on its first access during Iteration 1 (streaming from NFS directly into local NVMe) and served at 100% local NVMe bandwidth from Iteration 2 onward and across all subsequent jobs.

### Cache Configuration Variables

| Environment Variable | Default | Purpose |
|---|---|---|
| `RELION_LOCAL_CACHE` | `1` (active when `RELION_LOCAL_CACHE_DIR` is set) | `0` = off (legacy behavior), `1` = on (default when cache dir configured), `2` = live byte-exact self-check comparing cached chunks against source NFS reads |
| `RELION_LOCAL_CACHE_DIR` | unset (inactive unless set) | Absolute path to persistent local NVMe cache directory (e.g., `/local/nvme/relion_cache`) |
| `RELION_LOCAL_CACHE_GB` | `50%` of filesystem up to `500 GiB` (min `10 GiB`, capped at `85%` of filesystem) | Maximum persistent cache size in GiB before LRU eviction |
| `RELION_LOCAL_CACHE_MIN_FREE_GB` | `100` GiB (`10%` of filesystem on drives `< 300 GiB`) | Minimum free space (GiB) preserved on the local NVMe volume |
| `RELION_LOCAL_CACHE_MAX_FILE_GB` | `0` (equal to `RELION_LOCAL_CACHE_GB` budget) | Skip caching any single file larger than this cap (graceful direct read) |
| `RELION_LOCAL_CACHE_FSYNC` | `0` (with `RELION_TOMO_IO_OPT=1`) | `0` = skip per-file `fdatasync` and stamp Linux `boot_id` into `.meta` (auto-invalidates after reboot); `1` = `fdatasync` blobs and persist across reboots |
| `RELION_LOCAL_CACHE_FORCE_LOCAL` | `0` | Set `1` only for synthetic local-disk testing (bypasses `statfs()` remote-mount check) |

---

## 3. Legacy Scratch Precedence Rules (100% Backward Compatible)

Users and pipelines relying on legacy Stock RELION scratch/caching flags continue to work **completely unchanged**. Precedence is evaluated cleanly in the following order:

1. **Explicit `--preread_images`**: Particles are pre-loaded into host RAM exactly as in Stock RELION (if `RELION_LOCAL_CACHE_DIR` is warm on NVMe, initial preread can still benefit from local speed unless `RELION_LOCAL_CACHE=0`).
2. **Explicit `--scratch_dir` / `--keep_scratch` / `--reuse_scratch`**: Legacy RELION scratch mode takes full precedence; `RELION_LOCAL_CACHE` yields cleanly so legacy `relion_volatile/` semantics, `--keep_scratch` retention, and `--reuse_scratch` reuse behave identically to Stock RELION 5.1.1.
3. **Explicit `--auto_scratch`**: Neon's opt-in per-job temporary NVMe staging mode runs as configured.
4. **No explicit legacy scratch flag + `RELION_LOCAL_CACHE_DIR` set (`RELION_LOCAL_CACHE != 0`)**: Source-mirrored persistent local NVMe cache activates automatically for any remote-mounted (NFS/NAS) input `.mrcs` stacks, with lazy copy-on-first-pass for both non-MPI and MPI jobs.
5. **No cache configured (or `RELION_LOCAL_CACHE=0`)**: Direct streaming via Neon's parallel `MrcsFastReader` (`RELION_IO_NFS_OPT=1`) with automatic soft `RLIMIT_NOFILE` lift.

---

## 4. Companion Slow-Storage Pipelines in `v5.0.4`

Every slow-storage optimization below is default-ON (`=1`), **math-preserving**, and supports `0=off / 1=on / 2=live self-check`:

- **Async 3D Checkpoints & Output Writes (`RELION_ASYNC_3D_WRITE={0,1,2}`, `RELION_ASYNC_WRITE_MAX_MB`)**: Offloads `Refine3D`, `Class3D`, and `MultiBody` iteration outputs (`run_itNNN_half1/2_class001_unfil.mrc`, `_data.star`, `_optimiser.star`) to a dedicated background writer thread with guaranteed join-before-next-write and join-before-exit barriers. On real NFS, overlaps checkpoint I/O with the next iteration's GPU compute (`60.0 s -> 51.5 s`, **`1.17x`** on a single `360^3` iteration).
- **1-Movie Look-Ahead NFS Prefetch (`RELION_MOVIE_PREFETCH={0,1,2}`, `RELION_MOVIE_PREFETCH_MAX_MB`)**: Pre-reads raw `.eer` / `.tif` / `.tiff` movie bytes from NFS into a bounded RAM ring buffer one movie ahead during `MotionCorr` (`--use_own`) and Bayesian Polishing (`relion_motion_refine`), hiding NFS read latency behind CPU/GPU frame decode and alignment (`26.2 s -> 24.6 s` on 8 Beta-Gal movies over real NFS; `=2` verifies byte-exact equality).
- **Local-Buffer / Parallel-Flush Output Writes (`RELION_LOCAL_STAGE_OUT={0,1,2}`)**: Buffers output particle stacks locally before flushing cleanly to remote NFS in `Extract` (`relion_preprocess`), `Subtract` (`relion_particle_subtract`), and Bayesian Polishing (`relion_motion_refine`), eliminating per-slice NFS metadata open/close/fsync storms (`8.56 s -> 7.78 s`, **`1.10x`** on real NFS Subtract; `=2` verified). (STA subtomogram extraction in `relion_tomo_subtomo` uses its dedicated multi-threaded `SubtomoAsyncWriter`.)
- **Global Soft `RLIMIT_NOFILE` Lift**: `relionInitCpuThreading()` lifts the process soft open-file-descriptor limit (up to `16384`, bounded by `rlim_max`) across all RELION-5 Neon binaries, eliminating `EMFILE` errors and FD-cache thrashing on multi-thousand-stack NFS datasets (both SPA and multi-tomogram STA).
- **FLTK GUI Integration**: The RELION-5 Neon FLTK GUI detects NFS/remote project directories, displays a non-intrusive slow-storage advisor when no local NVMe cache or scratch directory is configured, propagates `RELION_LOCAL_CACHE_DIR` / `RELION_LOCAL_CACHE_GB` cleanly to submitted jobs, preserves all legacy scratch GUI fields unchanged, and keeps **`38 / 38` (`22/22` SPA + `16/16` Tomo-mode)** default `job.star` files 100% zero-warning readable by Stock RELION 5.1.1.

---

## 5. Optimal Workstation & SLURM Cluster Scratch Architecture

### Recommended Local NVMe Layout

Dedicated local NVMe drives on GPU compute nodes (whether a single 2-4 TB NVMe SSD or a software RAID0 NVMe array) should be partitioned conceptually into **two sibling directories** on the same fast local filesystem:

```text
/local/nvme/
  relion_cache/      # Persistent, shared, LRU-managed source-mirrored cache (RELION_LOCAL_CACHE_DIR)
  slurm_jobs/        # Per-job ephemeral scratch ($SLURM_TMPDIR) for temporary files & legacy --scratch_dir
```

#### Why a Persistent Shared `relion_cache/` Beats Wiping Scratch in SLURM Epilog

In traditional SLURM setups, a `slurm-epilog` script creates `/local/nvme/slurm_jobs/$SLURM_JOB_ID` in prolog and deletes it unconditionally in epilog. While that is clean for temporary files, it **destroys warm particle caches between every consecutive SPA job** (`Class2D -> Select -> InitialModel -> Class3D -> Refine3D -> MultiBody -> CtfRefine -> Polish`), forcing every stage to re-read tens or hundreds of GiB over NFS!

Instead, configure nodes with:

1. **Persistent shared cache directory** (e.g., `/local/nvme/relion_cache`, owned by `root:cryoem`, mode `2775` / setgid + sticky bit `3775` so every lab user can read/populate shared entries without deleting another user's active locks):
   ```bash
   mkdir -p /local/nvme/relion_cache
   chgrp cryoem /local/nvme/relion_cache
   chmod 3775 /local/nvme/relion_cache
   ```
2. **Global environment module or `/etc/profile.d/relion-neon.sh`** (and SLURM `task_prolog` / wrapper):
   ```bash
   export RELION_LOCAL_CACHE=1
   export RELION_LOCAL_CACHE_DIR=/local/nvme/relion_cache
   # Example: 70-80% of local NVMe capacity, leaving 50-100 GiB headroom for ephemeral job scratch
   export RELION_LOCAL_CACHE_GB=2000
   export RELION_LOCAL_CACHE_MIN_FREE_GB=100
   unset LC_ALL
   export LC_NUMERIC=C
   export CUDA_DEVICE_ORDER=PCI_BUS_ID
   ```
3. **SLURM Prolog & Epilog Hygiene**:
   - **Prolog**: Create per-job ephemeral `$SLURM_TMPDIR=/local/nvme/slurm_jobs/$SLURM_JOB_ID` (for temporary scratch, `/tmp` spills, or users explicitly requesting legacy `--scratch_dir $SLURM_TMPDIR`). Verify `/local/nvme/relion_cache` exists and is writable.
   - **Epilog**: Remove **only** `/local/nvme/slurm_jobs/$SLURM_JOB_ID`. **Do NOT wipe `/local/nvme/relion_cache`**; RELION-5 Neon's built-in `flock`-synchronized LRU evictor automatically enforces `RELION_LOCAL_CACHE_GB` and `RELION_LOCAL_CACHE_MIN_FREE_GB` and cleans stale `.tmp.*` staging files from crashed jobs.
   - **Optional daily cron safety net**: Remove orphaned `*.tmp.*` files older than 24 hours inside `/local/nvme/relion_cache` in case of a sudden node power loss.

### Important SLURM GUI Tip: `RELION_QUEUE_USE=Yes`

When pre-configuring RELION's GUI environment for SLURM submission, always export:

```bash
export RELION_QUEUE_USE=Yes
```

rather than `RELION_QUEUE_USE=1`. Upstream RELION's `textToBool()` parser expects `"Yes"` / `"No"` (or `"true"` / `"false"`) and throws a warning or ignores numeric `"1"` in Stock RELION 5.1.1 compatibility paths. Using `"Yes"` keeps both RELION-5 Neon and Stock RELION 5.1.1 GUIs 100% happy.
