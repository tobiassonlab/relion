# Technical Overview: Differences from Stock RELION 5.1.1

This document describes all math-preserving architectural and performance optimizations in **RELION-5 Neon `v5.0.4`** relative to upstream **Stock RELION 5.1.1** (`3dem/relion` `ver5.1` @ `e7823d26`), organized by cryo-EM subsystem. For strictly opt-in algorithmic extensions (off by default), see [`OPT_IN_ALGORITHMS.md`](OPT_IN_ALGORITHMS.md). For slow-storage (NFS/NAS) local NVMe caching and SLURM scratch architecture, see [`STORAGE_AND_SLURM_CACHE.md`](STORAGE_AND_SLURM_CACHE.md).

---

## 1. Dynamic GPU VRAM Pool & Cross-Architecture Auto-Dispatch

### 3-Tier Dynamic VRAM Slab Allocator (`src/acc/cuda/cuda_mem_utils.h`, `src/acc/cuda/custom_allocator.cuh`)
Stock RELION pre-allocates nearly all free VRAM on startup (`~23.3 GiB` on a 24 GiB GPU, `~10.8 GiB` on a 12 GiB GPU), causing frequent OOMs during large-box M-steps, Blush calls, or multi-job GPU sharing unless users hand-tune `--free_gpu_memory`.

RELION-5 Neon replaces static pre-allocation with a **0-byte startup, 3-tier dynamic VRAM slab pool**:
- **Tier 1 (Lock-free per-thread stream-ordered cache, `H8-S2`)**: Zero-contention recycling of hot E-step scratch buffers per host thread/stream (`RELION_H8_TCACHE`).
- **Tier 2 (Dynamic slab pool)**: Grows on demand in right-sized slabs and trims idle slabs (`trimIdleSlabs()`) under pressure.
- **Tier 3 (Cross-process PCI-bus `GpuPressureShm`)**: Lightweight SysV shared memory keyed by GPU PCI bus ID lets concurrent RELION processes (or MPI ranks sharing a GPU) coordinate live VRAM budgets without crashing each other.

**Result**: Peak VRAM drops from `22-23 GiB` to `1.6-9.9 GiB` on `360^3` jobs, `512^3 + Blush` runs at `18.2-22.4 GiB` with 0 OOMs across `20-24 GiB` cards, and 11-12 GiB GPUs run full 2D/3D/InitialModel suites with **zero `--free_gpu_memory` flags**.

### Single-Binary Runtime Cross-Architecture Policy (`src/acc/cuda/architecture_policy.h`)
Different NVIDIA architectures have dramatically different L2 cache sizes (`72 MiB` on RTX 4090 `sm_89` vs `6 MiB` on RTX 3080 Ti `sm_86` and `5.5 MiB` on RTX 2080 Ti `sm_75`) and Tensor Core capabilities (no TF32 on `sm_75`). At runtime, RELION-5 Neon inspects each active GPU's compute capability, L2 cache size, and live free VRAM to automatically select:
- TF32+FP32 coarse/local GEMM vs exact FP32 paths (`sm_75` disables TF32 cleanly),
- Small-L2 vs large-L2 fine backprojection and `D9` Z-phase dispatch thresholds,
- Tight-VRAM (`<= 12 GiB`) allocator chunk caps to eliminate allocator sync storms.

---

## 2. 3D Auto-Refine & 3D Classification (`relion_refine[_mpi]`)

### Batched Coarse & Local E-Step Scoring
- **Global Coarse Batched GEMM (`A2` + `A0` + `A7`, `src/acc/cuda/a2_batch_driver.cuh`)**: Packs particle Fourier slices and reference projections into batched cuBLAS / cuBLASLt GEMMs using TF32 Tensor Cores with exact FP32 rescoring of top candidates (`W=30`) and multi-GPU autotuning (`A7`). Adapted from `genisvalentin/relion` and hardened for Neon's dynamic allocator and opt-in flags.
- **Local Prior-Bucketing 2-Band GEMM (`E2`, `src/acc/cuda/e2_local_batch.cuh`)**: Extends batched GEMM acceleration into local angular search iterations by grouping particles with overlapping orientation neighborhoods into shared projection caches, with a 5% rescore circuit breaker and AFIS optics-group `L_mat` batching.
- **Register-Tiled Coarse `diff2` (`K1`/`A3`) & Active-Pixel Lists (`I93-P1`)**: Eliminates redundant zero-frequency work and increases register reuse on non-GEMM paths.

### Sparse Candidate Selection, Batched Fine Scoring & Backprojection
- **GPU O(N) Histogram Thresholding (`D8`, `src/acc/cuda/d8_hist_thresh.cuh`)**: Replaces slow CUB RadixSort + Scan with a 3-pass IEEE-754 histogram threshold + fused ArgMax (adapted from `moritztng/tt-cryo`).
- **GPU Sparse Coarse-to-Fine Candidates (`D10`, `src/acc/cuda/d10_sparse_cand.cuh`)**: Extracts significant coarse orientations directly on GPU, eliminating dense `Mweight` scatter and D2H host syncs.
- **Batched Fine Pipeline (`E1`, `B2-2`, `FD1`/`FD3`/`I82`, `src/acc/cuda/e1_batched_fine.cuh`)**: Precomputes fine shift tables, compacts fine `diff2` jobs, and batches fine tiles (`fineTile <= 4`) across multiple particles simultaneously.
- **Register-Cached Inner-Sphere Backprojection & Grouped Weighted Average (`BP8` + `E3` + `BB7` + `I86-WGRP`, `src/acc/cuda/e3_bp8_inner.cuh`)**: Replicates hot low-frequency inner-sphere shells (`r <= R_inner`) to eliminate atomic contention, uses warp-aggregated column accumulation, and combines with separable Z-phase sums (`D9`, `src/acc/cuda/cuda_kernels/d9_sums_z.cuh`) for wide 2D Cartesian translation grids.
- **Full-GPU `Class3D --skip_align` (`src/acc/cuda/cuda_kernels/skip_align.cuh`)**: Moves the entire alignment-free 3D classification E-step onto GPU with device-resident transforms (`H7-S10`) and FP64 GPU shell reduction (`H14-S2`).

### Exact FP64 GPU M-Step, Symmetrization & Host/MPI Acceleration
- **Exact FP64 GPU `BackProjector::reconstruct()` & Double-Buffered 2-Stream Slab/Pencil M-Step (`src/acc/cuda/cuda_reconstruct.{h,cu}`, `RELION_RECON_SLAB_GPU`, `RELION_RECON_SLAB_2STREAM`)**: Performs gridding, iterative conjugate-gradient weighting, and 3D cuFFT on GPU in exact double precision (`FP64`) matching stock CPU FFTW to machine epsilon (`r = 1.000000000000`). When a single-call 3D FP64 cuFFT exceeds VRAM (`1083^3` `--pad 3`), decomposes into exact FP64 2D-XY slabs + 1D-Z pencils; in `v5.0.4`, double-buffered 2-stream Z-pencil and pinned host-staged slab streaming (`RELION_RECON_SLAB_2STREAM=1`) overlaps PCIe H2D/D2H with cuFFT on 11-16 GiB GPUs (`1.13x-1.21x` faster than `v5.0.3` with 0 OOMs) while keeping 24 GiB cards 100% GPU-resident.
- **Small-L2 `diff2_fine` CTA Locality Swizzling (`src/acc/cuda/cuda_kernels/diff2.cuh`, `RELION_SMALL_L2_OPT`)**: Automatically activates tile-swizzled CTA ordering (`swizzle_w = 4` on `sm_75` 4-5.5 MiB L2, `swizzle_w = 8` on `sm_86` 6 MiB L2, `0` on `>= 32 MiB` L2 Ada/Blackwell) to boost 3D fine-stage texture cache reuse on legacy/mid-tier GPUs without regressing large-L2 cards (`1.16x` on Quadro RTX 5000 4 MiB L2).
- **Phased GPU `Projector::computeFourierTransformMap()` & FP64 GPU Point-Group Symmetrization (`I49-S3`)**: Eliminates multi-minute CPU padding/FFT/symmetrization stalls on large boxes (`360^3`-`512^3`).
- **Same-Host Zero-Pack Peer Memory (`D2`, `src/peer_memory.h`)**: Uses Linux `process_vm_readv` for zero-copy same-host MPI `BPref`/`PPref` reduction plus `BPref` skip-zero overwrite.
- **Host Algorithmic Speedups (`D1`, `D3`, `D4`, `D5`, `D6`, `H11`, `BB6`, `I49`)**: Guided self-scheduling MPI pools, sparse `pdf_direction`, 64-direction AABB non-zero-prior pruning, factored `getOrientations`/`generateEulerMatrices`, pruned separable 3D CPU FFTs, sleepy MPI leader (`MPI_Irecv`), cgroup-aware MPI affinity widening, and asynchronous half-map writing.

---

## 3. 2D Classification (`Class2D` VDAM & EM) & `InitialModel` (3D VDAM)

### Batched Multi-Class 2D E-Step Engine (`src/acc/cuda/a2_2d_batch_driver.cuh`, `src/acc/cuda/cuda_kernels/diff2_fine_2d.cuh`, `src/acc/cuda/cuda_kernels/bp8_2d.cuh`)
Stock RELION executes 2D classification at batch size `B=1` with per-particle texture re-fetches and per-particle `cudaStreamSynchronize` stalls. RELION-5 Neon unlocks the full batched GPU pipeline for `refIs3D == false`:
- **`A2-2D`**: Multi-class batched 2D coarse cuBLAS GEMM sharing pre-projected 2D class stacks across particle batches.
- **`D10-2D` & `E1-2D`**: GPU sparse coarse-to-fine candidate extraction and batched 2D fine scoring, eliminating dense `Mweight` D2H syncs.
- **2D Grouped Weighted Average & `BP8-2D`**: Unlocks 2D `wavg_tiled_grp` and launches a single tiled multi-class 2D backprojection kernel instead of `K` tiny per-class launches.

### `InitialModel` (3D VDAM) E-Step & GPU-Resident Multi-GPU VDAM M-Step (`src/acc/cuda/vdam_gpu_mstep.{h,cu}`)
- **Resilient 3D Gradient Batching (`RELION_E2_GRAD_RESILIENT`, `RELION_E2_GRAD_BUCKET`)**: Replaces early-iteration tiny-mini-batch cache thrashing with resilient prior/global batching, lifting batched particle coverage on 80S `InitialModel K=3` from `1.38%` to **`99.9995%`**.
- **Gradient-Enabled `BP8<DO_GRAD>` + `E3` + `i86tab` + `D9`**: Unlocks all fast 3D backprojection and shift-table kernels for `do_grad == true` (hoisting `-ref * sum_w` out of inner loops and removing wasted unused `d_inner` allocations).
- **Cross-Iteration VDAM Look-Ahead Prefetch (`RELION_VDAM_PREFETCH`)**: Overlaps disk reads for iteration `t+1` with GPU compute on iteration `t` even when `subset_size <= nr_pool`.
- **GPU-Resident FP64 VDAM M-Step & 2-GPU Class2D VDAM Scaling (`RELION_VDAM_GPU_MSTEP`, `RELION_DIRECT_PPREF_MGPU`, `RELION_VDAM_MGPU_OPT`)**: Keeps `Igrad1`, `Igrad2`, and `Iref` persistent on GPU in FP64 across all 200 VDAM iterations, performs batched 2D/3D cuFFTs and multi-GPU peer-to-peer reductions directly on device, and eliminates redundant per-iteration `trimIdleSlabs()` and D2H/H2D round-trips (**28.8x-32.8x** faster 3D VDAM M-step, **6.8x-7.3x** faster 2D VDAM M-step). In `v5.0.4`, `RELION_VDAM_MGPU_OPT=1` adds hardware-adaptive 2D GPU scorer capping (`4/GPU` on multi-GPU, `8` on single-GPU), recycling `PoolPrefetcher` buffers, and packed/P2P multi-GPU transfers so **2-GPU Class2D VDAM is 17-34 s faster than 1-GPU across every 2-GPU workstation** (`108.0 s` on 2x RTX 4090, `1.47x` vs `v5.0.3` `158.3 s`).

---

## 4. Bayesian Polishing (`relion_motion_refine[_mpi]`)

RELION-5 Neon ships BOTH a hardened, default-on multi-core CPU polishing engine and an upgraded opt-in `--gpu` polishing engine:

### Hardened CPU Polishing Engine (`src/jaz/single_particle/motion/cpu_polish_{fit,recombine}.cpp`, `m11_*`)
Adapted from `genisvalentin/relion` (`feature/cpu-polishing`, PR #2) and hardened for real-world cryo-EM datasets:
- **Universal Native Movie Format Support**: Handles native `uint16` and `uint8` TIFF movies with `ADOBE_DEFLATE`, `DEFLATE`, `LZW`, or `NONE` compression, including `rowsPerStrip = 1` strips, with **zero offline movie conversion required**.
- **Unbinned & Arbitrary Scaling Parity**: Supports unbinned `outPs == moviePs` (e.g. `360/360`) as well as arbitrary `--window`/`--scale` cropping and `--first_frame`/`--last_frame` ranges (also fixing an upstream Pass-2 `firstFrame` bug).
- **Memory & Multi-Tenant Safety**: Dynamically caps concurrent micrograph workers using live `/proc/meminfo` `MemAvailable` (`capWorkersByRamBudget`), honors SLURM/cgroup CPU affinity (`sched_getaffinity`), supports low-RAM `--sbs` mode (`4.7 GiB` peak RSS), uses `AlignedPlanCache2D::getC2R` and `MrcsBufferedStackWriter`, and falls back cleanly on unsupported edge cases via pre-probing.
- **Verified Determinism**: Delivers **`14.61x`** CPU speedup (`225.6 s -> 15.4 s` at matched `--j 24`) with `0.0` max abs diff across repeat runs (deterministic) and mean particle CC `0.999994` vs Stock RELION 5.1.1, backed by `109` Catch2 unit assertions (`6` test cases) in `tests/cpu_polish_engine.cpp`.
- **Upgraded Opt-In `--gpu` Polishing (`src/acc/cuda/cuda_motion_refine.{h,cu}`, `src/jaz/single_particle/motion/motion_estimator.cpp`)**
- **Fused FP64 Cropped Cross-Correlation (`RELION_POLISH_GPU_CROP_CC`)**: Computes cropped FP64 cross-correlation maps directly on GPU with automatic out-of-bounds full-frame fallback.
- **Dual-Slot VRAM-Resident Ping-Pong Pipeline (`RELION_POLISH_GPU_PIPE`, `RELION_POLISH_GPU_ASYNC`)**: Overlaps strip-parallel multi-handle CPU TIFF decode with asynchronous pinned H2D ring transfers and GPU FFT/CC compute using a dynamic up-to-8 GiB VRAM movie cache + in-order FCC reorder buffer, achieving **`14.58x`** exact-FP64 speedup on 2-GPU MPI (`15.5 s` vs `225.6 s` Stock) and beating matched-core CPU on 4 of 5 hosts (including `52.8 s` vs `74.5 s` on 4C legacy workstations).

---

## 5. Preprocessing, Picking, Multi-Body, Utilities & Streaming I/O

- **Slow-Storage (NFS/NAS) Acceleration & Persistent Local NVMe Cache (`src/local_cache.{h,cpp}`, `src/i49_writer.h`, `src/jaz/single_particle/movie_loader.h`, `src/mrcs_writer.h`, `src/async_stack_flusher.h`)**:
  - **Source-Mirrored Persistent Local NVMe Cache (`RELION_LOCAL_CACHE`, `RELION_LOCAL_CACHE_DIR`, `RELION_LOCAL_CACHE_GB`)**: Caches original remote `.mrcs` stacks keyed by `(realpath, size, mtime)` with `statfs()` auto-detection, per-entry `flock`, atomic `.tmp` -> `rename()` publish, LRU eviction, and **MPI + non-MPI lazy copy-on-first-pass**, surviving every `Select`/`Class2D`/`Class3D` subset while preserving 100% legacy `--scratch_dir`/`--keep_scratch`/`--reuse_scratch`/`--preread_images`/`--auto_scratch` compatibility.
  - **Async 3D Checkpoints (`RELION_ASYNC_3D_WRITE`)**: Offloads `Refine3D`/`Class3D`/`MultiBody` half-map and STAR checkpoint writes to a background writer thread with join-before-next-write/exit guarantees (`1.17x` on real NFS).
  - **1-Movie Look-Ahead NFS Prefetch (`RELION_MOVIE_PREFETCH`)**: Pre-reads raw `.eer`/`.tif` movie bytes one movie ahead in `MotionCorr` and Bayesian Polishing.
  - **Local-Buffer Stage-Out & Global `RLIMIT_NOFILE` Lift (`RELION_LOCAL_STAGE_OUT`)**: Buffers output stacks locally before flushing to remote NFS in `Extract`, `Subtract`, and Polishing, plus lifts soft `RLIMIT_NOFILE` up to `16384` in `relionInitCpuThreading()` across all binaries.
  - **Fast Streaming I/O (`src/mrcs_reader.h`, `src/mrcs_writer.h`, `src/pool_prefetch.h`, `src/fftw_plan_cache.h`)**: Parallel `--scratch_dir` staging, asynchronous `--pool` prefetching with `MrcsFastReader`, atomic `MrcsBufferedStackWriter`, aligned FFTW plan caching, and multi-core strip-parallel TIFF/EER/MRC decoding.
- **Persistent Daemons & Startup-Microbenchmarked Blush Precision (`src/blush_daemon.{h,cpp}`, `neon_tools/blush/daemon.py`, `src/topaz_daemon.{h,cpp}`, `RELION_BLUSH_AUTO_BENCH`)**: Eliminates repeated Python/PyTorch cold-start overhead and network-storage temp-file storms via `/dev/shm` IPC (`Blush` FP32 default) and `AF_UNIX` sockets (`Topaz`). When users opt into `RELION_BLUSH_PRECISION=auto` (OFF by default), `v5.0.4` microbenchmarks real `FP32` vs `BF16` UNet inference at daemon startup and selects `bf16` only on GPUs where it beats `fp32` (e.g., `Blackwell sm_120` `1.27x-1.31x`, automatically staying on `fp32` on `Ada`/`Ampere`/`Turing`).
- **Opt-In GPU SPA Utilities**: Exact GPU acceleration for `MotionCorr` (`--use_own --gpu`, fused real-space interpolation fixing upstream `--no_early_binning --save_noDW` bug), `Extract` (`relion_preprocess`), `Particle Subtract` (**34.5x**, 8T CPU base), `Reconstruct` (**33.4x**, 1T CPU base), `CtfRefine` (**6.29x**, `5.19x-7.04x` across 6 GPUs), `PostProcess` (**4.6x-6.3x**), `LocalRes` (**65.4x**, 4-rank MPI base), `MaskCreate` (**69.0x**), and `AlignSymmetry`.
- **CTFFIND 5.0.2 Native Integration**: Automatic version probing (full 4.1.x compatibility), parsing of tilt angle/axis and ice thickness metadata, `posix_spawnp` + persistent `--batch-stdin` worker pool, `/dev/shm` staging, and dynamic MPI work-stealing.
- **Zero-Copy Multi-Body GPU Engine (`RELION_MULTIBODY_GPU_OPT`, `src/acc/cuda/i72_obody.cuh`)**: Uploads overlap-masked other-body projectors to GPU (eliminating 100% `I72_GPU` CPU fallbacks in `v5.0.3`), fuses GPU subtraction + soft-mask + exact FP64 shifts with zero-sync `cosineFilterFromSums`, enables `H7-S10` device residency plus `D10` and `I82` for `nr_bodies > 1`, and speeds up 2-body 80S Multi-Body by **`1.42x-2.04x`** over `v5.0.3` across all 5 workstations (`5.60x` vs Stock RELION 5.1.1 on 2x RTX 4090: `1698.98 s -> 303.21 s`; bit-exact Stock PostProcess parity and verified Gold-Standard Half-2 canary).
- **Core `MetaDataTable` & GUI**: $O(N)$ `compareMetaDataTable` / `removeDuplicatedParticles`, fast `readStarLoop`, and an integrated dark/HiDPI-scalable FLTK GUI with slow-storage NFS advisor, persistent cache integration, and `18/18` Stock RELION 5.1.1 zero-warning default `job.star` compatibility.

---

## 6. Runtime Toggle & Live Self-Check Reference (`RELION_*=0|1|2`)

Every major optimization can be toggled at runtime without recompiling. For toggles supporting `=2`, RELION-5 Neon runs both the optimized path and the reference path side by side and aborts with `REPORT_ERROR` if any numerical discrepancy exceeds tolerance.

| Environment Variable | Default | Subsystem | Description (`0` = off, `1` = on, `2` = live self-check) |
|---|---|---|---|
| `RELION_STATIC_GPU_ALLOC` | `0` | Memory | Set `1` to revert to Stock RELION's static pre-allocated GPU pool. |
| `RELION_H8_TCACHE` | `1` | Memory | Per-thread lock-free stream-ordered GPU allocator cache (`0`/`1`). |
| `RELION_A2_BATCH` | `8` (auto) | 3D E-Step | Global coarse batched GEMM batch size (`0` disables `A2`). |
| `RELION_E2_LOCAL_BATCH` | `1` (auto) | 3D E-Step | Local prior-bucketing 2-band GEMM (`0`/`1`/`2`). |
| `RELION_E1_BATCH_FINE` | `1` | 3D E-Step | Batched fine scoring pipeline (`0`/`1`/`2`). |
| `RELION_D8_HIST_THRESH` | `1` | 3D/2D E-Step | GPU O(N) 3-pass IEEE-754 histogram threshold + ArgMax (`0`/`1`). |
| `RELION_D9_SUMS_Z` | `1` (auto) | 3D E-Step | Separable Z-phase `wavg` / `backproject3D` for wide translations (`0`/`1`/`2`). |
| `RELION_D10_SPARSE_CAND` | `1` | 3D E-Step | GPU sparse coarse-to-fine candidate extraction (`0`/`1`/`2`). |
| `RELION_BP8` / `RELION_E3_BP8_INNER` | `1` | 3D M-Step | Register-cached `BP8` & replicated inner-sphere backprojection (`0`/`1`). |
| `RELION_A2_2D` | `1` | Class2D | Multi-class batched 2D coarse GEMM (`0`/`1`/`2`). |
| `RELION_D10_2D` | `1` | Class2D | GPU sparse 2D coarse-to-fine candidates (`0`/`1`/`2`). |
| `RELION_E1_2D` / `RELION_FINE_2D` | `1` | Class2D | Batched 2D fine scoring & grouped 2D `wavg` (`0`/`1`/`2`). |
| `RELION_BP8_2D` | `1` | Class2D | Tiled multi-class 2D backprojection (`0`/`1`/`2`). |
| `RELION_E2_GRAD_RESILIENT` | `1` | InitialModel | Resilient 3D VDAM global/prior batching (`0`/`1`/`2`). |
| `RELION_E2_GRAD_BUCKET` | `1` | InitialModel | Prior-bucketed VDAM particle ordering (`0`/`1`/`2`). |
| `RELION_BP8_GRAD` | `1` | InitialModel | Gradient-enabled `BP8<DO_GRAD>` + `E3` backprojection (`0`/`1`/`2`). |
| `RELION_VDAM_GPU_MSTEP` | `1` | VDAM M-Step | Persistent GPU-resident FP64 VDAM M-step (`0`/`1`/`2`). |
| `RELION_DIRECT_PPREF_MGPU` | `1` | VDAM M-Step | Multi-GPU peer-to-peer direct projector updates (`0`/`1`/`2`). |
| `RELION_CUDA_P2P` | `1` (auto-probed) | Multi-GPU | Live-verified CUDA P2P transfer enable; set `0` to force pinned-host staging. |
| `RELION_VDAM_PREFETCH` | `1` | VDAM I/O | Deterministic cross-iteration VDAM look-ahead prefetch (`0`/`1`/`2`). |
| `RELION_POLISH_CPU_ENGINE` | `1` | Polishing | Hardened CPU Bayesian Polishing fast-fit & fast-recombine (`0`/`1`/`2`). |
| `RELION_POLISH_GPU_CROP_CC` | `1` | Polishing | Fused FP64 GPU cropped cross-correlation (`0`/`1`/`2`). |
| `RELION_POLISH_GPU_PIPE` | `1` | Polishing | Dual-slot VRAM-resident GPU polishing pipeline (`0`/`1`/`2`). |
| `RELION_PEER_MEMORY` | `1` | MPI | Same-host `process_vm_readv` zero-pack `BPref`/`PPref` reduction (`0`/`1`/`2`). |
| `RELION_REF_PRUNED` / `RELION_WINDOW_PRUNED` | `1` | CPU FFT | Pruned separable 3D forward/inverse CPU FFTs (`0`/`1`/`2`). |
| `RELION_NZP_BBOX` | `1` | Host | 64-direction AABB non-zero-prior pruning (`0`/`1`/`2`). |
| `RELION_LOCAL_CACHE` | `1` (when dir set) | Storage I/O | Source-mirrored persistent local NVMe cache + MPI lazy copy-on-first-pass (`0`/`1`/`2`). |
| `RELION_LOCAL_CACHE_DIR` / `_GB` | unset / `500` | Storage I/O | Persistent local NVMe cache path and LRU capacity budget (GiB). |
| `RELION_ASYNC_3D_WRITE` | `1` | 3D Checkpoints | Background writer thread for 3D half-maps and STAR checkpoints (`0`/`1`/`2`). |
| `RELION_MOVIE_PREFETCH` | `1` | Movie I/O | 1-movie look-ahead NFS raw movie prefetcher for MotionCorr & Polishing (`0`/`1`/`2`). |
| `RELION_LOCAL_STAGE_OUT` | `1` | Output I/O | Local-buffer stage-out to remote NFS for Extract, Subtract, and Polishing (`0`/`1`/`2`). |
| `RELION_IO_NFS_OPT` | `1` | Storage I/O | Expanded 4096-FD cache, coalesced sparse reads, persistent reader pool (`0`/`1`/`2`). |
| `RELION_VDAM_MGPU_OPT` | `1` | Class2D VDAM | Adaptive 2D scorer cap, recycling pool loader, packed/P2P multi-GPU VDAM (`0`/`1`/`2`). |
| `RELION_RECON_SLAB_GPU` | `1` | 3D M-Step | Exact FP64 2D-XY slab + 1D-Z pencil GPU M-step for `>VRAM` boxes (`0`/`1`/`2`). |
| `RELION_RECON_SLAB_2STREAM` | `1` | 3D M-Step | Double-buffered 2-stream Z-pencil & pinned host-staged slab streaming (`0`/`1`/`2`). |
| `RELION_MULTIBODY_GPU_OPT` | `1` | Multi-Body | Overlap projector GPU residency, zero-copy `H7-S10`, fused GPU subtraction (`0`/`1`/`2`). |
| `RELION_SMALL_L2_OPT` | `1` | 3D E-Step | Small-L2 (`4-6 MiB`) `diff2_coarse` & `diff2_fine` CTA locality swizzling (`0`/`1`/`2`). |
| `RELION_REFINE_THR_OPT` | `1` | 3D E-Step | Hardware-adaptive 3D GPU scorer cap & persistent pinned `BPref` staging (`0`/`1`/`2`). |
| `RELION_MAX_GPU_SCORERS` | auto | 2D/3D E-Step | Manual override for concurrent GPU E-step scorer threads per GPU (`1..32`). |
| `RELION_CTF_REG_FAST` | `1` | CtfRefine | GPU FP64 accelerated regularized defocus (`--reg_defocus_sigma`, `0`/`1`/`2`). |
| `RELION_POLISH_GPU_ASYNC` | `1` | Polishing | Overlapped TIFF decode + 2-slot pinned H2D ring GPU polishing (`0`/`1`/`2`). |
| `RELION_POLISH_GPU_FP32` | `0` (opt-in) | Polishing | Strictly opt-in FP32 GPU polishing mode (`0`=exact FP64 default, `1`/`2`). |
| `RELION_BLUSH_PRECISION` | `fp32` | Blush | Precision (`fp32` default; opt-in `auto` uses startup microbenchmark). |
| `RELION_BLUSH_AUTO_BENCH` | `1` | Blush | Startup real-UNet `fp32` vs `bf16` microbenchmark for `RELION_BLUSH_PRECISION=auto` (`0`/`1`/`2`). |
| `RELION_BLUSH_MPI_PARALLEL` | `1` | Blush | OpenMP multi-GPU Blush work-stealing across MPI worker ranks (`0`/`1`/`2`). |
| `RELION_BLUSH_NO_DAEMON` | `0` | Blush | Set `1` to disable persistent `/dev/shm` Blush daemon. |
| `RELION_STOCK_PARITY` | `0` | Debug | Set `1` to disable Neon fast paths for stock-parity debugging. |
