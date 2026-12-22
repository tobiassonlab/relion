# Technical Overview: Differences from Stock RELION 5.1.1

This document describes the architectural and performance optimizations in **RELION-5 Neon `v5.0.8`** relative to upstream **Stock RELION 5.1.1** (`3dem/relion` `ver5.1` @ `e7823d26`), designed to reproduce matching results across cryo-EM single-particle analysis (SPA) and cryo-electron tomography / subtomogram averaging (STA) subsystems. For practical job-by-job CLI/GUI flags and recipes, see [`SPA_USER_GUIDE.md`](SPA_USER_GUIDE.md) and [`STA_USER_GUIDE.md`](STA_USER_GUIDE.md). For opt-in algorithmic extensions (off by default), see [`OPT_IN_ALGORITHMS.md`](OPT_IN_ALGORITHMS.md). For slow-storage (NFS/NAS) local NVMe caching and SLURM scratch architecture, see [`STORAGE_AND_SLURM_CACHE.md`](STORAGE_AND_SLURM_CACHE.md).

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
Different NVIDIA architectures have substantially different L2 cache sizes (`72 MiB` on RTX 4090 `sm_89` vs `6 MiB` on RTX 3080 Ti `sm_86` and `5.5 MiB` on RTX 2080 Ti `sm_75`) and Tensor Core capabilities (no TF32 on `sm_75`). At runtime, RELION-5 Neon inspects each active GPU's compute capability, L2 cache size, and live free VRAM to automatically select:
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
- **Register-Cached Inner-Sphere Backprojection, Z-Plane Compact 3D Back-Projectors & Grouped Weighted Average (`BP8` + `E3` + `BB7` + `I86-WGRP` + `RELION_BP_COMPACT`, `src/acc/cuda/e3_bp8_inner.cuh`, `src/acc/cuda/bp_compact.h`)**: Replicates hot low-frequency inner-sphere shells (`r <= R_inner`) to eliminate atomic contention, uses warp-aggregated column accumulation, and combines with separable Z-phase sums (`D9`, `src/acc/cuda/cuda_kernels/d9_sums_z.cuh`) for wide 2D Cartesian translation grids. In `v5.0.5`, **`RELION_BP_COMPACT=1`** replaces the full dense padded cube `mdlReal`/`mdlImag`/`mdlWeight` on GPU with Z-plane-compacted spherical slices (`r <= ceil(sqrt(max_r2_vol)) + 2`, 16-byte aligned `LDG.E.128` descriptor lookup, 20-bit `(z0, y0, x0)` cell key disjoint from `e3inner::kInnerBit`, zero register spills across `BP8`/`D9`/`I86`), cutting back-projector device memory by `~34%` (`-2.01 / -2.10 GiB` peak VRAM per GPU on 3-body `360^3 --pad 2` Multi-Body) while preserving exact `CC = 0.99999-1.0000000` parity (extended in `v5.0.7` to GPU `--skip_align` and 3D VDAM, with clean dense fallback for 3D pseudo-subtomograms).
- **Full-GPU `Class3D --skip_align` (`src/acc/cuda/cuda_kernels/skip_align.cuh`)**: Moves the entire alignment-free 3D classification E-step onto GPU with device-resident transforms (`H7-S10`) and FP64 GPU shell reduction (`H14-S2`).

### FP64 GPU M-Step, Symmetrization & Host/MPI Acceleration
- **FP64 GPU `BackProjector::reconstruct()` & Double-Buffered 2-Stream Slab/Pencil M-Step (`src/acc/cuda/cuda_reconstruct.{h,cu}`, `RELION_RECON_SLAB_GPU`, `RELION_RECON_SLAB_2STREAM`)**: Performs gridding, iterative conjugate-gradient weighting, and 3D cuFFT on GPU in double precision (`FP64`), matching stock CPU FFTW to `r = 1.000000000000`. When a single-call 3D FP64 cuFFT exceeds VRAM (`1083^3` `--pad 3`), decomposes into FP64 2D-XY slabs + 1D-Z pencils; in `v5.0.4`, double-buffered 2-stream Z-pencil and pinned host-staged slab streaming (`RELION_RECON_SLAB_2STREAM=1`) overlaps PCIe H2D/D2H with cuFFT on 11-16 GiB GPUs (`1.13x-1.21x` faster than `v5.0.3` with 0 OOMs) while keeping 24 GiB cards GPU-resident.
- **Small-L2 `diff2_fine` CTA Locality Swizzling (`src/acc/cuda/cuda_kernels/diff2.cuh`, `RELION_SMALL_L2_OPT`)**: Automatically activates tile-swizzled CTA ordering (`swizzle_w = 4` on `sm_75` 4-5.5 MiB L2, `swizzle_w = 8` on `sm_86` 6 MiB L2, `0` on `>= 32 MiB` L2 Ada/Blackwell) to boost 3D fine-stage texture cache reuse on legacy/mid-tier GPUs without regressing large-L2 cards (`1.16x` on Quadro RTX 5000 4 MiB L2).
- **Phased GPU `Projector::computeFourierTransformMap()` & FP64 GPU Point-Group Symmetrization (`I49-S3`)**: Eliminates multi-minute CPU padding/FFT/symmetrization stalls on large boxes (`360^3`-`512^3`).
- **Same-Host Zero-Pack Peer Memory (`D2`, `src/peer_memory.h`)**: Uses Linux `process_vm_readv` for zero-copy same-host MPI `BPref`/`PPref` reduction plus `BPref` skip-zero overwrite.
- **Host Algorithmic Speedups (`D1`, `D3`, `D4`, `D5`, `D6`, `H11`, `BB6`, `I49`)**: Guided self-scheduling MPI pools, sparse `pdf_direction`, 64-direction AABB non-zero-prior pruning, factored `getOrientations`/`generateEulerMatrices`, pruned separable 3D CPU FFTs, sleepy MPI leader (`MPI_Irecv`), cgroup-aware MPI affinity widening, and asynchronous half-map writing.

---

## 3. 2D Classification (`Class2D` VDAM & EM) & `InitialModel` (3D VDAM)

### Batched Multi-Class 2D E-Step Engine (`src/acc/cuda/a2_2d_batch_driver.cuh`, `src/acc/cuda/cuda_kernels/diff2_fine_2d.cuh`, `src/acc/cuda/cuda_kernels/bp8_2d.cuh`)
Stock RELION executes 2D classification at batch size `B=1` with per-particle texture re-fetches and per-particle `cudaStreamSynchronize` stalls. RELION-5 Neon enables the batched GPU pipeline for `refIs3D == false`:
- **`A2-2D`**: Multi-class batched 2D coarse cuBLAS GEMM sharing pre-projected 2D class stacks across particle batches.
- **`D10-2D` & `E1-2D`**: GPU sparse coarse-to-fine candidate extraction and batched 2D fine scoring, eliminating dense `Mweight` D2H syncs.
- **2D Grouped Weighted Average & `BP8-2D`**: Enables 2D `wavg_tiled_grp` and launches a single tiled multi-class 2D backprojection kernel instead of `K` tiny per-class launches.

### `InitialModel` (3D VDAM) E-Step & GPU-Resident Multi-GPU VDAM M-Step (`src/acc/cuda/vdam_gpu_mstep.{h,cu}`)
- **Resilient 3D Gradient Batching (`RELION_E2_GRAD_RESILIENT`, `RELION_E2_GRAD_BUCKET`)**: Replaces early-iteration tiny-mini-batch cache thrashing with resilient prior/global batching, lifting batched particle coverage on 80S `InitialModel K=3` from `1.38%` to **`99.9995%`**.
- **Gradient-Enabled `BP8<DO_GRAD>` + `E3` + `i86tab` + `D9`**: Enables all fast 3D backprojection and shift-table kernels for `do_grad == true` (hoisting `-ref * sum_w` out of inner loops and removing unused `d_inner` allocations).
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
- **Dual-Slot VRAM-Resident Ping-Pong Pipeline (`RELION_POLISH_GPU_PIPE`, `RELION_POLISH_GPU_ASYNC`)**: Overlaps strip-parallel multi-handle CPU TIFF decode with asynchronous pinned H2D ring transfers and GPU FFT/CC compute using a dynamic up-to-8 GiB VRAM movie cache + in-order FCC reorder buffer, achieving **`16.50x`** FP64 speedup on 2-GPU MPI (`13.67 s` vs `225.6 s` Stock in `v5.0.7`) and beating matched-core CPU across all 5 workstations (including `46.1 s` vs `74.5 s` on 4C legacy workstations).

---

## 5. Preprocessing, Picking, Multi-Body, Utilities & Streaming I/O

- **Slow-Storage (NFS/NAS) Acceleration & Persistent Local NVMe Cache (`src/local_cache.{h,cpp}`, `src/i49_writer.h`, `src/jaz/single_particle/movie_loader.h`, `src/mrcs_writer.h`, `src/async_stack_flusher.h`)**:
  - **Source-Mirrored Persistent Local NVMe Cache (`RELION_LOCAL_CACHE`, `RELION_LOCAL_CACHE_DIR`, `RELION_LOCAL_CACHE_GB`)**: Caches original remote `.mrcs` stacks keyed by `(realpath, size, mtime)` with `statfs()` auto-detection, per-entry `flock`, atomic `.tmp` -> `rename()` publish, LRU eviction, and **MPI + non-MPI lazy copy-on-first-pass**, surviving every `Select`/`Class2D`/`Class3D` subset while preserving compatibility with legacy `--scratch_dir`/`--keep_scratch`/`--reuse_scratch`/`--preread_images`/`--auto_scratch`.
  - **Async 3D Checkpoints (`RELION_ASYNC_3D_WRITE`)**: Offloads `Refine3D`/`Class3D`/`MultiBody` half-map and STAR checkpoint writes to a background writer thread with join-before-next-write/exit guarantees (`1.17x` on real NFS).
  - **1-Movie Look-Ahead NFS Prefetch (`RELION_MOVIE_PREFETCH`)**: Pre-reads raw `.eer`/`.tif` movie bytes one movie ahead in `MotionCorr` and Bayesian Polishing.
  - **Local-Buffer Stage-Out & Global `RLIMIT_NOFILE` Lift (`RELION_LOCAL_STAGE_OUT`)**: Buffers output stacks locally before flushing to remote NFS in `Extract`, `Subtract`, and Polishing, plus lifts soft `RLIMIT_NOFILE` up to `16384` in `relionInitCpuThreading()` across all binaries.
  - **Fast Streaming I/O (`src/mrcs_reader.h`, `src/mrcs_writer.h`, `src/pool_prefetch.h`, `src/fftw_plan_cache.h`)**: Parallel `--scratch_dir` staging, asynchronous `--pool` prefetching with `MrcsFastReader`, atomic `MrcsBufferedStackWriter`, aligned FFTW plan caching, and multi-core strip-parallel TIFF/EER/MRC decoding.
- **Persistent Daemons & Startup-Microbenchmarked Blush Precision (`src/blush_daemon.{h,cpp}`, `neon_tools/blush/daemon.py`, `src/topaz_daemon.{h,cpp}`, `RELION_BLUSH_AUTO_BENCH`)**: Eliminates repeated Python/PyTorch cold-start overhead and network-storage temp-file storms via `/dev/shm` IPC (`Blush` FP32 default) and `AF_UNIX` sockets (`Topaz`). When users opt into `RELION_BLUSH_PRECISION=auto` (OFF by default), `v5.0.4` microbenchmarks real `FP32` vs `BF16` UNet inference at daemon startup and selects `bf16` only on GPUs where it beats `fp32` (e.g., `Blackwell sm_120` `1.27x-1.31x`, automatically staying on `fp32` on `Ada`/`Ampere`/`Turing`).
- **Opt-In GPU SPA Utilities**: GPU acceleration for `MotionCorr` (`--use_own --gpu`, FP32-FFT / FP64-math with fused real-space interpolation fixing upstream `--no_early_binning --save_noDW` bug), and double-precision (FP64) GPU engines for `Extract` (`relion_preprocess`), `Particle Subtract` (**34.5x**, 8T CPU base), `Reconstruct` (**33.4x**, 1T CPU base), `CtfRefine` (**6.29x**, `5.19x-7.04x` across 6 GPUs), `PostProcess` (**4.6x-6.3x**), `LocalRes` (**65.4x**, 4-rank MPI base), `MaskCreate` (**69.0x**), and `relion_external_reconstruct` (plus OpenMP `--j` on `AlignSymmetry`).
- **CTFFIND 5.0.2 Native Integration**: Automatic version probing (full 4.1.x compatibility), parsing of tilt angle/axis and ice thickness metadata, `posix_spawnp` + persistent `--batch-stdin` worker pool, `/dev/shm` staging, and dynamic MPI work-stealing.
- **Zero-Copy Multi-Body GPU Engine & Compact Host Memory (`RELION_MULTIBODY_GPU_OPT`, `RELION_MULTIBODY_HOST_MEM`, `src/acc/cuda/i72_obody.cuh`, `src/ml_model.{h,cpp}`, `src/ml_optimiser_mpi.cpp`)**: Uploads overlap-masked other-body projectors to GPU (eliminating 100% `I72_GPU` CPU fallbacks in `v5.0.3`), fuses GPU subtraction + soft-mask + FP64 shifts with zero-sync `cosineFilterFromSums`, enables `H7-S10` device residency plus `D10` and `I82` for `nr_bodies > 1`, and speeds up 2-body 80S Multi-Body by **`1.42x-2.04x`** over `v5.0.3` across all 5 workstations (`5.60x` vs Stock RELION 5.1.1 on 2x RTX 4090: `1698.98 s -> 303.21 s`; matching Stock PostProcess resolution and verified Gold-Standard Half-2 canary). In `v5.0.5`, **`RELION_MULTIBODY_HOST_MEM=1`** (adapted from community PR #2 by Genis Valentin and hardened with an iterative `O(B)` 2-buffer overlap mask builder plus `RELION_STOCK_PARITY=1` override) stores body masks as compact float bounding boxes (`-97.5%` mask RAM: `3,204 -> 79 MiB` on 3-body `360^3`) and releases MPI worker host `PPref` buffers immediately after GPU upload (`-39.0%` / `-10.53 GiB` total peak host HWM across ranks, trading a `+14.7%` wall-time increase on 3-body `360^3` for large host RAM headroom).
- **Core `MetaDataTable` & GUI**: $O(N)$ `compareMetaDataTable` / `removeDuplicatedParticles`, fast `readStarLoop`, and an integrated dark/HiDPI-scalable FLTK GUI with slow-storage NFS advisor, persistent cache integration, full SPA + Cryo-ET Tomo GPU controls, and **`38/38` (`22/22` SPA + `16/16` Tomo-mode)** Stock RELION 5.1.1 zero-warning default `job.star` compatibility.

---

## 6. Cryo-ET & Subtomogram Averaging (STA) Pipeline Acceleration (`v5.0.5`)

RELION-5 Neon `v5.0.5` extends the full audit, correctness hardening, and GPU/CPU acceleration campaign across every major stage of the RELION-5 cryo-ET / STA pipeline (both default RELION-5 **Mode A** 2D tilt-series stacks and legacy **Mode B** 3D pseudo-subtomograms), validated end-to-end on public **EMPIAR-10164** (HIV-1 Gag VLPs, `C6`, `1.35 A/px`, `3.32 A` final reconstruction) and **EMPIAR-10045** (yeast 80S ribosomes, `C1`, 7 tilt-series) across all 5 workstations and 4 NVIDIA generations.

### 6.1 Upstream Stock RELION 5.1.1 Cryo-ET Bug Fixes & `RELION_TOMO_STOCK_BUG_COMPAT`
During the `v5.0.5` STA code audit, six upstream Stock RELION 5.1.1 Category B cryo-ET math bugs were identified and fixed **ON by default** (`RELION_TOMO_STOCK_BUG_COMPAT=0`), with an explicit runtime escape hatch (`RELION_TOMO_STOCK_BUG_COMPAT=1`, which restores bug-for-bug Stock CPU behavior in `ctf_refinement` and `align`):
- Fixed upstream Category B math bugs across `src/jaz/tomography/`: `prediction.cpp` (`ft` vs `f` frame index), `ctf_refinement.cpp` (`updateScale` bounds, `freqWeights` frame index, and `MultiLambertFit` gradient), `reference_map.cpp` (`presharpen` center voxel), `spline_2D_deformation_model.h` (twist derivatives), `modular_alignment.h` (`--pad` scaling), and `stack_helper.cpp` (`FFT::Both` normalization). Verified on **EMPIAR-10164** that untouched Stock RELION 5.1.1 `relion_postprocess` produces identical downstream resolution (`3.86866 A` after `CtfRefine`, `3.6507 A` after `Align/Polish`) under Stock CPU, `COMPAT=1`, and default `COMPAT=0`.
- Hardened Jaz tomography threading and numeric stability: fixed upstream data races/UB, enabled unconditional `fftw_init_threads()` / `fftwf_init_threads()` initialization before multi-threaded Jaz FFTW planning, and tightened FP64 precision in Neon's CPU/GPU verification paths (`double prdScale` in `ctf_refinement.cpp` and `O(|refCost|)` convergence floor in `modular_alignment.h`).
- Fixed odd-width (`xdim`) 3D Wiener deconvolution output matching in `relion_tomo_reconstruct_tomogram --gpu` (`2*(wh-1)` C2R width and `1/sqrt(N_out)` normalization, caught on non-square **EMPIAR-10045** `TS_05` `w1=833 -> 832`; restored exact `CC = 1.0000000000`).

### 6.2 STA `relion_refine[_mpi]` GPU & I/O Engine (`RELION_TOMO_REFINE_OPT`, `RELION_TOMO_IO_OPT`)
- **Mode A (2D Tilt-Series Stacks `--ios` / `--tomograms`)**: Fixes `T > 256` wide-shift OOMs/fallbacks via chunked `BP8` / `E3` / `BP8_GRAD` (`T > 512`), enables `D10` GPU sparse coarse-to-fine candidate extraction, extends `H7-S10` device residency to multi-image tilt stacks, adds GPU 2D CTF calculation for tilt-series particles, and accelerates `Refine3D`, `Class3D`, and `InitialModel --grad`.
- **Mode B (Legacy 3D Pseudo-Subtomograms)**: Adds `I93-P1-3D` active-voxel packing for 3D particle scoring while preserving clean dense fallback where required.
- **STA Pool & Storage I/O (`RELION_TOMO_IO_OPT`)**: Parallel `.mrcs` subtomogram stack prefetching, async depth-2 MPI pool pipeline, `.mrc` read-only cache interception in `RELION_LOCAL_CACHE`, and disposable cache-blob `fdatasync` elision with automatic Linux `boot_id` post-reboot invalidation (`RELION_LOCAL_CACHE_FSYNC=0`; set `1` to `fdatasync` blobs and persist across reboots).

### 6.3 Opt-In `--gpu` CUDA Engines for the 5 Jaz STA Utilities
All 5 Jaz tomography binaries preserve default Stock CPU execution when `--gpu` is omitted and activate CUDA engines (with automatic multi-GPU MPI rank sharding when launched via `mpirun --bind-to none ... --gpu 0:1`) when `--gpu` is explicitly passed:
- **`relion_tomo_reconstruct_tomogram[_mpi] --gpu` (`RELION_TOMO_RECON_TOMO_GPU`)**: CUDA WBP backprojection (including odd/even half-tomograms for CryoCARE denoising) and `--fourier` 3D Fourier reconstruction + Wiener deconvolution (`CC = 1.0000000`).
- **`relion_tomo_subtomo[_mpi] --gpu` (`RELION_TOMO_SUBTOMO_GPU`)**: GPU batched 2D tilt-series stack extraction (`--stack2d`) and legacy 3D pseudo-subtomogram extraction with multi-threaded asynchronous writing (`SubtomoAsyncWriter`, `13.2x-64.9x` 2-GPU MPI speedup across 5 workstations).
- **`relion_tomo_reconstruct_particle[_mpi] --gpu` (`RELION_TOMO_RECON_PART_GPU`, `RELION_TOMO_RECON_PART_PLANE`)**: Double-precision (FP64) GPU particle backprojection using an `O(b^2*N)` analytical dominant-axis plane-slab solver (`backprojectExactPlaneFP64Kernel`, `argmax(|m20|,|m21|,|m22|)`) with Z-slab VRAM partitioning for tight-VRAM 11-12 GiB GPUs, FP64 3D cuFFT, Gold-Standard half-set isolation (verified via Half-2 corruption canary `half1_max_diff = 2.33e-10`), and Stock `relion_postprocess` parity (`3.98769 A` `job025`, `3.32308 A` `job078`, `CC = 1.0000000`, `rel_l2 = 1.75e-7`).
- **`relion_tomo_refine_ctf[_mpi] --gpu` (`RELION_TOMO_CTF_GPU`)**: Double-precision (FP64) `OwnHalf` GPU defocus, scale, and high-order aberration refinement (`5.98x-15.11x` 2-GPU MPI across 5 workstations; matching `3.86866 A` downstream parity).
- **`relion_tomo_align[_mpi] --gpu` (`RELION_TOMO_ALIGN_GPU`)**: Double-precision (FP64) Phase A `OwnHalf` cross-correlation volume evaluation on GPU + Phase B GPU L-BFGS / cuBLAS FP64 `DGEMM` tilt-series and per-particle motion trajectory optimization (`28.6x-42.7x` 2-GPU MPI across 4 workstations, plus `546.7 s` 2-GPU on 4C Workstation D; matching `3.6507 A` downstream parity).
- **CryoCARE Multi-GPU Denoising & Preprocessing (`src/tomography_python_programs/denoise/cryoCARE/` & FLTK Tomo GUI)**: Parallel multi-GPU tomogram sharding for CryoCARE prediction (`33.7 -> 24.8 s`, `CC = 1.00000000`, `max_diff = 0.0`), tilt-series `MotionCorr --use_own --gpu` (`8.44x` on 41 super-res K2 movies with `--even_odd_split`), `CTFFIND4/5` batching (`12.69x` on 205 tilts), `PostProcess`/`MaskCreate`/`LocalRes --gpu` (`121.2x` `LocalRes`), and full FLTK Tomo GUI `--gpu` integration with `38/38` (`22/22` SPA + `16/16` Tomo-mode) Stock 5.1.1 default `job.star` compatibility.

> **Hybrid MPI + OpenMP Tip**: On Linux hosts with OpenMPI 4+, always pass `mpirun --bind-to none` for hybrid MPI+OpenMP STA and SPA jobs (`--j > 1`); OpenMPI's default `--bind-to core` pins every rank's OpenMP threads onto a single physical core.

---

## 7. Runtime Toggle & Live Self-Check Reference (`RELION_*=0|1|2`)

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
| `RELION_RECON_SLAB_GPU` | `1` | 3D M-Step | FP64 2D-XY slab + 1D-Z pencil GPU M-step for `>VRAM` boxes (`0`/`1`/`2`). |
| `RELION_RECON_SLAB_2STREAM` | `1` | 3D M-Step | Double-buffered 2-stream Z-pencil & pinned host-staged slab streaming (`0`/`1`/`2`). |
| `RELION_MULTIBODY_GPU_OPT` | `1` | Multi-Body | Overlap projector GPU residency, zero-copy `H7-S10`, fused GPU subtraction (`0`/`1`/`2`). |
| `RELION_SMALL_L2_OPT` | `1` | 3D E-Step | Small-L2 (`4-6 MiB`) `diff2_coarse` & `diff2_fine` CTA locality swizzling (`0`/`1`/`2`). |
| `RELION_REFINE_THR_OPT` | `1` | 3D E-Step | Hardware-adaptive 3D GPU scorer cap & persistent pinned `BPref` staging (`0`/`1`/`2`). |
| `RELION_MAX_GPU_SCORERS` | auto | 2D/3D E-Step | Manual override for concurrent GPU E-step scorer threads per GPU (`1..32`). |
| `RELION_CTF_REG_FAST` | `1` | CtfRefine | GPU FP64 accelerated regularized defocus (`--reg_defocus_sigma`, `0`/`1`/`2`). |
| `RELION_POLISH_GPU_ASYNC` | `1` | Polishing | Overlapped TIFF decode + 2-slot pinned H2D ring GPU polishing (`0`/`1`/`2`). |
| `RELION_POLISH_GPU_FP32` | `0` (opt-in) | Polishing | Opt-in FP32 GPU polishing mode (`0`=FP64 default, `1`/`2`). |
| `RELION_BLUSH_PRECISION` | `fp32` | Blush | Precision (`fp32` default; opt-in `auto` uses startup microbenchmark). |
| `RELION_BLUSH_AUTO_BENCH` | `1` | Blush | Startup real-UNet `fp32` vs `bf16` microbenchmark for `RELION_BLUSH_PRECISION=auto` (`0`/`1`/`2`). |
| `RELION_BLUSH_MPI_PARALLEL` | `1` | Blush | OpenMP multi-GPU Blush work-stealing across MPI worker ranks (`0`/`1`/`2`). |
| `RELION_BLUSH_NO_DAEMON` | `0` | Blush | Set `1` to disable persistent `/dev/shm` Blush daemon. |
| `RELION_MULTIBODY_HOST_MEM` | `1` | Multi-Body | Compact float/bbox body masks + early MPI host `PPref` release (`0`/`1`/`2`; overridden by `RELION_STOCK_PARITY=1`). |
| `RELION_BP_COMPACT` | `1` | 3D M-Step | Z-plane compact 3D device back-projectors (`~34%` back-projector VRAM reduction, `0`/`1`/`2`). |
| `RELION_TOMO_STOCK_BUG_COMPAT` | `0` | STA / Tomo | `0` = upstream Stock 5.1.1 cryo-ET math fixes ON (default); `1` = restore Stock bug-for-bug behavior. |
| `RELION_TOMO_CPU_OPT` | `1` | STA / Tomo | Jaz tomography CPU/FFTW/OpenMP/I/O optimizations (`0`/`1`/`2`). |
| `RELION_TOMO_REFINE_OPT` | `1` | STA Refine | Mode A (2D tilt-stack) & Mode B (3D subtomo) GPU scoring/backprojection (`0`/`1`/`2`). |
| `RELION_TOMO_IO_OPT` | `1` | STA I/O | Parallel STA `.mrcs` prefetch, async depth-2 MPI pool, `.mrc` read-only cache & `fdatasync` elision (`0`/`1`/`2`). |
| `RELION_TOMO_RECON_TOMO_GPU` | `1` (with `--gpu`) | STA Tomo | CUDA WBP & `--fourier` tomogram reconstruction (`0`/`1`/`2`). |
| `RELION_TOMO_SUBTOMO_GPU` | `1` (with `--gpu`) | STA Extract | CUDA `--stack2d` & 3D pseudo-subtomogram extraction (`0`/`1`/`2`). |
| `RELION_TOMO_RECON_PART_GPU` | `1` (with `--gpu`) | STA Reconstruct | FP64 CUDA particle reconstruction with Z-slab VRAM fallback (`0`/`1`/`2`). |
| `RELION_TOMO_RECON_PART_PLANE` | `1` | STA Reconstruct | `0` = gather kernel, `1` = auto plane-slab (`box >= 128`), `2` = always plane-slab (use `RELION_TOMO_RECON_PART_GPU=2` for live self-check). |
| `RELION_TOMO_CTF_GPU` | `1` (with `--gpu`) | STA CtfRefine | FP64 `OwnHalf` CUDA tomogram defocus/scale/aberration refinement (`0`/`1`/`2`). |
| `RELION_TOMO_ALIGN_GPU` | `1` (with `--gpu`) | STA Polish | FP64 CUDA Phase A CCs + Phase B cuBLAS/L-BFGS tilt/motion alignment (`0`/`1`/`2`). |
| `RELION_TOMO_RECON_PART_EXTRACT_OPT` | `1` | STA Reconstruct | Coalesced 2D-LUT extraction, single-half Z-slab, Rank-0 cuFFT plan reuse (`0`/`1`/`2`). |
| `RELION_TOMO_ASYNC_BACKUP` | `1` | STA Reconstruct | Asynchronous per-tomogram backup writes (`0`/`1` boolean toggle). |
| `RELION_TOMO_CTF_CACHE` | `1` | STA CtfRefine | Per-tomogram VRAM Fourier slice cache + reduced-reg kernels (`0`/`1`/`2`). |
| `RELION_TOMO_MPI_BALANCE` | `1` | STA MPI | LPT sorting + intra-node SHM dynamic MPI work-stealing across all 5 Jaz STA binaries (`0`/`1`/`2`). |
| `RELION_TOMO_ALIGN_GPU_OPT` | `1` | STA Polish | Zero-spill template-specialized Phase B kernel + deterministic OpenMP reduction (`0`/`1`/`2`). |
| `RELION_TOMO_RECON_TOMO_OPT` | `1` | STA Tomo | GPU 2D tilt resampling & persistent cuFFT sessions in `reconstruct_tomogram` (`0`/`1`/`2`). |
| `RELION_TOMO_ASYNC_IO` | `1` | STA Tomo / Extract | Overlapped asynchronous tomogram disk I/O in `reconstruct_tomogram` & `subtomo` (`0`/`1` boolean toggle). |
| `RELION_TOMO_SUBTOMO_OPT` | `1` | STA Extract | Persistent MPI GPU runner/writer, separable 1D FP64 phase-shift/mask LUTs, dynamic CPU extraction (`0`/`1`/`2`). |
| `RELION_LOCRES_GPU_FAST` | `1` | LocalRes | Fused local-box `scatterPad`, pruned Y-IFFT & `M=16` multi-grid batching (`0`/`1`/`2`). |
| `RELION_CTF_GPU_OPT` | `1` | CtfRefine | 56-reg folded FP64 kernel + zero-atomic Stage B accumulation (`0`/`1`/`2`). |
| `RELION_CTF_GPU_1D_SOLVER` | `0` (opt-in) | CtfRefine | Opt-in GPU 1D defocus solver (`0`/`1` boolean toggle, default off). |
| `RELION_MC_GPU_PIPE` | `1` | MotionCorr | Dual-stream pinned staging + depth-1 async movie decode/write overlap (`0`/`1`/`2`). |
| `RELION_RECON_BP_SLAB` | `1` | Reconstruct | Z-slab 2D->3D FP64 GPU backprojection + `PinnedBouncePool` + GPU symmetry (`0`/`1`/`2`). |
| `RELION_PREPROCESS_OPT` | `1` | SPA Extract | Compact 1-D2H dust transfer, dual-stream staging, bucketed cuFFT, CPU reader pool (`0`/`1`/`2`). |
| `RELION_PREPROCESS_MPI_BALANCE` | `1` | SPA Extract MPI | Intra-node MPI SHM work-stealing for `relion_preprocess_mpi` (`0`/`1`/`2`). |
| `RELION_SUBTRACT_OPT` | `1` | Subtract | 3-stream GPU pipeline, double-buffered I/O, tiled projector, CPU 2D/3D STA pipeline (`0`/`1`/`2`). |
| `RELION_SUBTRACT_MPI_BALANCE` | `1` | Subtract MPI | Stack-aligned MPI load balancing for `relion_particle_subtract_mpi` (`0`/`1`/`2`). |
| `RELION_SKIP_ALIGN_DBUF` | `1` | GPU SkipAlign | Double-buffered GPU `--skip_align` particle chunks (`0`/`1`/`2`). |
| `RELION_BPREF_PIPE_D2H` | `1` | 3D M-Step | Pipelined pinned async `getDeviceMdlData()` D2H transfers (`0`/`1`/`2`). |
| `RELION_BPREF_SKIP_ZERO` | `1` | 3D M-Step | Skip upfront host `BPref` zeroing when GPU bundle 0 overwrites on D2H (`0`/`1` boolean toggle). |
| `RELION_D10_CHAIN` | `1` | 3D E-Step | Shared-memory `D10`/`D8` chaining (gated to `N >= 32768`, `0`/`1`/`2`). |
| `RELION_E1_MAX_P_SCALE` / `RELION_E1_MAX_P` | `1.0` / auto | 3D E-Step | Float multiplier (`0.25..4.0`) or integer override for `e2::e1MaxStandaloneP()` batch cap. |
| `RELION_A2_2D_P2P` | `1` | Class2D VDAM | ACS-probed 256-byte P2P/pinned broadcast of projected 2D references (`0`/`1`/`2`). |
| `RELION_A2_2D_DESC_BATCH` | `1` | Class2D VDAM | Batched 2D descriptor staging (`0`/`1`/`2`). |
| `RELION_INIT_PAR` | `1` | Class2D VDAM | Deterministic parallel startup noise estimation (`0`/`1`/`2`). |
| `RELION_MULTIBODY_MSTEP_PIPE` | `1` | Multi-Body | 2-slot ping-pong CPU-GPU-MPI Multi-Body M-step & projector setup pipelining (`0`/`1`/`2`). |
| `RELION_CPU_SKIP_ALIGN_FUSED` | `1` | CPU SkipAlign | 3-tier SIMD (AVX-512/AVX2/scalar) fused multi-class `project+diff2` / `rotate3D+diff2` (`0`/`1`/`2`). |
| `RELION_CPU_SKIP_ALIGN_BP` | `1` | CPU SkipAlign | Thread-local core (`R_core=12`) + 64-slab striped lock-free CPU backprojection (`0`/`1`/`2`). |
| `RELION_CPU_SKIP_ALIGN_PREP` | `1` | CPU SkipAlign | Bit-exact STA Mode A `Mnoise` reuse, dose-CTF LUT, soft-mask LUT & paired shift (`0`/`1`/`2`). |
| `RELION_CPU_3D_CLASS_PAR` | `1` | CPU 3D M-Step | RAM-aware multi-class 3D M-step/setup parallelism (`cand_par >= 6 \|\| cand_par == nr_threads`, `0`/`1`/`2`). |
| `RELION_CPU_SIMD` | `auto` | CPU SkipAlign | Force CPU SIMD tier (`auto` = runtime AVX-512 -> AVX2+FMA -> scalar; or `avx512`, `avx2`, `scalar`). |
| `RELION_WARP_BIN` / `WARP_ENV_PREFIX` | auto | Warp (`v5.0.8`) | Override path to isolated GPL-3.0 WarpTools binary or `warp-neon` conda environment prefix. |
| `RELION_WARP_MODEL_DIR` / `WARP_MODELS` | auto | Warp (`v5.0.8`) | Directory containing BoxNet3 `.pt` weights and optional `boxnet2/` converted `.onnx` models. |
| `RELION_WARP_SCRATCH_DIR` | auto | Warp (`v5.0.8`) | Local NVMe scratch root for `WarpTools --task_dir` queues and bounded single-round movie staging. |
| `RELION_STOCK_PARITY` | `0` | Debug | Set `1` to disable Neon fast paths for stock-parity debugging. |

---

## 7. Out-of-Process Warp / WarpTools Integration Architecture (`v5.0.8`)

- **Strict GPL-2.0 / GPL-3.0 License Isolation (`neon_tools/warp/`)**: `warpem/warp` is GPL-3.0 while RELION-5 Neon core binaries are GPL-2.0-or-later. WarpTools (`main` @ `8fb08e9b`, built from source via `neon_tools/warp/install_warp_env.sh --from-source` to include upstream gain-reference, `WaitAsyncTasks()`, single-STAR, and `WarpWorker2` `StackResident` fixes) is installed into an isolated conda environment (`warp-neon`) and invoked strictly out-of-process through `bin/relion_warp`. Zero GPL-3.0 Warp code is copied into or linked with `relion_lib`.
- **RELION-5 STAR & Bayesian Polishing Bridge (`star_io.py`, `xml_bridge.py`, `import_polish.py`)**: Translates Warp XML motion/CTF grids into full RELION-5 `# version 50001` `data_optics` STARs (`corrected_micrographs.star`, `micrographs_ctf.star`, `autopick.star`, `particles.star`) and per-movie `Movies/<stem>.star` `data_global_shift` tables (verified empirically at `r = +0.9990` X / `+0.9995` Y, `0.19 px` RMSE against RELION `MotionCorr --use_own`), enabling direct `relion_motion_refine` Bayesian Polishing with zero forced re-extraction.
- **Single-Round Movie Processing & Resource Controls (`preprocess.py`, `perf_io.py`, `env_probe.py`)**: Uses local NVMe `--task_dir` queues, VRAM-aware `--perdevice` worker sizing, unconditional `CUDA_DEVICE_ORDER=PCI_BUS_ID` + `LC_NUMERIC=C` enforcement, atomic temp-file renames, and `verify_mrcs_integrity()` stack verification. Single-round `preprocess` keeps raw movies hot for Motion+CTF, simultaneous multi-setting BoxNet3/BoxNet2 sweeps, and optional movie-level extraction (`0.0000 A` defocus drift vs modular execution).
- **Soft-Feathered Contaminant-Masked CTF & Universal Mask Filtering (`boxnet_mask.py`, `boxnet2_runner.py`)**: Applies cosine-feathered (`40 A` default) background replacement on BoxNet contaminant masks (gold foil, carbon edges, crystalline ice) prior to either CTFFIND 5.0.2/4 or Warp `fs_ctf`, restoring untouched original micrograph paths via `ctf-restore` while preserving `.ctf` power spectra and `_ctffind4.log` files (`123x` defocus RMSE reduction in CTFFIND 5.0.2 and `50x` in Warp CTF on 38.3% gold/Bragg-contaminated EMPIAR-10204 micrographs). The same masks filter any coordinate or particle STAR file via Euclidean distance transform (`mask-filter`).
- **FLTK GUI, Automated Masking & Live Progression/Abort Hardening (`src/pipeline_jobs.{h,cpp}`, `src/gui_jobwindow.cpp`, `src/gui_mainwindow.{h,cpp}`, `src/pipeline_control.cpp`, `src/postprocessing.cpp`, `src/ml_optimiser_mpi.cpp`)**: Integrates Warp backends into `MotionCorr`, `CtfFind`, `AutoPick`, `Extract`, and `Select` `Neon` tabs plus a `Neon -> Warp Tools` menu; adds opt-in `PostProcess --auto_mask` (CPU + FP64 GPU `cudaMaskCreateFromVolume3D` saving `postprocess_automask.mrc` as a `Mask3D.mrc.relion` node) and persistent `Refine3D --dynamic_automask` `run_dynamic_mask.mrc` output-node registration; enables automatic `Gui_Timer_CB` job-completion transitions, `\r`/ANSI CSI stripping on both `run.out` and `run.err`, `PYTHONUNBUFFERED=1` wrappers, `RELION_ABORT_CHECK_DIR` multi-step abort propagation, and `os.killpg` process-group termination for child workers; and omits all untouched `neon_` keys from default `job.star` files (`38/38` SPA+Tomo Stock 5.1.1 zero-warning parity).
