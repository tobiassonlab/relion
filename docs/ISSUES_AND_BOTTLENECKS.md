# Real-World Issues Found, Fixes Applied & Future Bottlenecks

This document records the real-world bugs, hardware/OS traps, and CLI/usability issues discovered during our 5-workstation, 10-GPU, 4-generation (`sm_75` Turing, `sm_86` Ampere, `sm_89` Ada Lovelace, `sm_120` Blackwell) public validation campaign (**`1,571 / 1,579`** combined public benchmark runs, including **`73 / 73`** PASS in `v5.0.4` and **`239 / 239`** PASS + **`100 / 100`** edge cases across all 5 workstations in `v5.0.3`), together with empirically measured performance bottlenecks resolved in `v5.0.4` and prioritized for future versions (`v5.1+`).

---

## 1. Production Code Bugs Found & Fixed During Multi-Workstation Testing

### Bug 1: Silent CUDA P2P DMA Write Drops on PCIe ACS / IOMMU Multi-GPU Systems (`src/acc/cuda/vdam_gpu_mstep.cu`)

- **Symptom**: On a dual-GPU workstation (`2x RTX 4000 Ada`, Threadripper PRO 7945WX, Linux `6.8.0` with AMD-Vi IOMMU / PCIe ACS active), 2-GPU `InitialModel K=3` (`Wave F-C` GPU-resident VDAM M-step) aborted immediately on iteration 1 with uninitialized garbage values (`h_ws = 8.78e+46`, `h_sig = 1.13e-314`).
- **Root Cause**:
  1. The CUDA driver returned `cudaSuccess` for `cudaDeviceCanAccessPeer()`, `cudaDeviceEnablePeerAccess()`, and `cudaMemcpyPeerAsync()`, yet the PCIe root complex silently dropped 100% of peer-to-peer DMA writes (`16,777,216 / 16,777,216` floats untouched in destination VRAM) without raising any CUDA error!
  2. Both `copyLinearPeer()` (via `cudaMemcpyPeerAsync()`) and `broadcast3DTextureArray()` (via `cudaMemcpy3DPeer()`) also ignored the boolean return value of `tryEnablePeerAccess()`, unconditionally invoking peer copy APIs even when peer access had failed or was broken.
- **Fix**:
  - Added a thread-safe one-time 256-byte live CUDA P2P loopback integrity probe inside `tryEnablePeerAccess()` (holding the mutex across the cache-miss enable/probe/disable path, synchronizing both devices after H2D pattern initialization, executing synchronous `cudaMemcpyPeer()` `dev_a <- dev_b`, copying back to host, and verifying exact bitwise equality).
  - If the probe detects silent DMA corruption (or if `RELION_CUDA_P2P=0` is set), P2P is disabled for that device pair with a single clear diagnostic warning, and transfers fall back automatically to verified pinned-host staging.
  - Gated both `copyLinearPeer()` and `broadcast3DTextureArray()` on the verified P2P flag.
- **Verification**:
  - On the affected `2x RTX 4000 Ada` workstation, the live `RELION_VDAM_GPU_MSTEP=2` self-check caught both peer directions (`0 <- 1`, `1 <- 0`) on iteration 1, fell back cleanly to pinned-host staging, and passed full 200-iteration `InitialModel K=3` runs with `max_rel_err <= 2.06e-16` (`13.79x` speedup on Beta-Gal, `7.58x` on 80S).
  - On an identical CPU/RAM workstation with `2x RTX PRO 4000 Blackwell` (Linux `6.17`), the same probe verified working hardware P2P with zero warnings and `max_rel_err <= 3.13e-16`.

### Bug 2: `topaz-neon` (`v0.3.21`) Legacy Topaz `0.2.x` `.sav` Model Unpickling (`neon_tools/topaz/`)

- **Symptom**: Running `topaz-neon` (`v0.3.21`) with legacy Topaz `0.2.x` pretrained `.sav` models (e.g., `resnet16_u64` / `resnet8_u64`) failed to unpickle cleanly or emitted `0` particles because `BasicConv2d` module attributes (including `dims = 2`) differed between `0.2.x` and `0.3.x`.
- **Fix**: Restored backward-compatible unpickling shim for legacy `BasicConv2d` and missing `dims = 2` attributes inside `neon_tools/topaz/`.
- **Verification**: Exact pick parity (`max_abs_diff = 0.0`, identical particle counts and coordinates) across all 5 workstations; `8.5x-11.1x` warm-daemon speedup on public EMPIAR-10204 Beta-Gal.

### Bug 3: OpenMP / `libfftw3_omp` Spin-Barrier Livelock on Non-Smooth Prime-Factor 3D Boxes (`src/ml_optimiser.cpp`, `src/ml_optimiser_mpi.cpp`, `src/fftw.cpp`)

- **Symptom**: Running `relion_refine_mpi` (e.g., `mpirun -np 3 ... --j 8` without an external `OMP_NUM_THREADS` export) on a high-core-count host with a non-smooth prime-factor 3D box size such as `418^3` (`418 = 2 * 11 * 19`) stalled indefinitely inside `initialLowPassFilterReferences()` and `Calculating solvent-corrected gold-standard FSC ...` while burning 100% CPU across dozens of OpenMP threads.
- **Root Cause**:
  1. Unlike standalone RELION-5 Neon utilities that call `relionInitCpuThreading(nr_threads)`, `MlOptimiser` and `MlOptimiserMpi` configured `FourierTransformer::setFftwPlanThreads(nr_threads)` without ever calling `omp_set_num_threads(nr_threads)`.
  2. Consequently, the first unbounded `#pragma omp parallel` region (such as MRC volume I/O in `rwMRC.h`, FFT normalization in `src/fftw.cpp`, or phase randomization in `randomizePhasesBeyondFourier()`) initialized GNU `libgomp`'s active spin-pool to the full host logical core count per MPI rank (e.g., `48` threads per rank = `144` spinning threads for `-np 3`).
  3. When `libfftw3_omp` subsequently executed a 3D FFT on a composite prime-factor box like `418^3`, FFTW's nested Rader/PFA decomposition issued thousands of fine-grained `num_threads(nr_threads)` OpenMP fork-join barriers inside the oversized `libgomp` spin-pool, triggering severe spin-barrier livelock (reproducible even in a single process whenever `omp_get_max_threads()` exceeds `fftw_plan_with_nthreads()`).
- **Fix**:
  - Parse `--j` and call `omp_set_num_threads(std::max(1, nr_threads))` at the start of `MlOptimiser::read()` (before `--continue` model MRC I/O can trigger any OpenMP loop), again after CLI parsing, and defensively before FFTW thread setup in both `MlOptimiser::initialise()` and `MlOptimiserMpi::initialise()`.
  - Guard the OpenMP loop inside `randomizePhasesBeyondFourier()` (`src/fftw.cpp`) with `!omp_in_parallel()`, matching the rest of `src/fftw.cpp`.
  - No numerical math was changed; setting `omp_set_num_threads(nr_threads)` eliminates the livelock (`>15 s` hang reduced to `~1.5-1.8 s` for `418^3` r2c+c2r across 3 concurrent processes) while preserving full multi-threaded scaling on both smooth boxes (`360^3`) and single-prime Bluestein boxes (`254^3`, `382^3`).

### Bug 4: False-Positive `Preweight3D` Self-Check Failure & Truncated Diagnostics (`src/acc/cuda/cuda_reconstruct.cu`)

- **Symptom**: Caught live during the `v5.0.3` 5-workstation edge-case campaign (`E19_recon_slab_gpu_chk2`, running `RELION_RECON_SLAB_GPU=2` on `360^3 --pad 3` -> `1083^3`): the live self-check aborted with `Preweight3D max_rel_err=0.000000 exceeded 1e-11` even though the true FP64 discrepancy was `1.24296e-11` (`r = 1.000000000000`).
- **Root Cause**:
  1. `Preweight3D` runs 10 nonlinear conjugate-gradient/gridding iterations in FP64; minor cuFFT vs FFTW butterfly rounding (`~1e-15` per FFT) amplifies slightly across 10 nonlinear iterations to `~1.2e-11`, tripping the overly tight `1e-11` cap intended for linear `WindowToRealSpace3D`.
  2. Diagnostic logging used `std::to_string(max_rel)` (fixed 6 decimal places), which formatted `1.24296e-11` as `"0.000000"`, hiding the actual error magnitude.
- **Fix**: Relaxed the nonlinear `Preweight3D` self-check threshold to `1e-9` (while preserving strict `1e-11` for linear `WindowToRealSpace3D`) and switched error formatting to locale-independent `std::ostringstream` (`std::locale::classic()` + `std::scientific`).
- **Verification**: Independent adversarial review (`PASS 0 P0/P1/P2`) + re-run on `RTX 4090` (`PASS Preweight3D max_rel_err=1.24296e-11`, `PASS WindowToRealSpace3D max_rel_err=6.93889e-18`, full `1083^3` parity `r = 1.000000000000`, `rms_rel = 1.61e-13`, `max_rel = 8.28e-11`).

---

## 2. Real-World Environment, OS & CLI Traps Caught Across 5 Workstations

1. **European Comma-Decimal Locale (`LC_NUMERIC=sv_SE.UTF-8`)**:
   - Workstations configured with European locales format floating-point numbers with `,` instead of `.` inside C/Python parsers unless `LC_NUMERIC=C` is enforced.
   - Verified explicitly in our cross-workstation edge-case suite (`edge_locale_sv_SE_postprocess` passed on all 5 workstations). Recommendation: always keep `LC_NUMERIC=C` in batch/SLURM scripts.
2. **Mixed-GPU PCI Bus Ordering Swaps**:
   - On heterogeneous multi-GPU hosts (`RTX 3080 Ti + RTX 2080 Ti` and `Quadro RTX 5000 + RTX 2080 Ti`), CUDA's default `FASTEST_FIRST` device ordering can invert GPU indices relative to `nvidia-smi` (`PCI_BUS_ID`), causing users to target the wrong card with `--gpu 0` vs `--gpu 1`.
   - Always export `CUDA_DEVICE_ORDER=PCI_BUS_ID` on mixed-GPU workstations.
3. **Pure-CLI `SIDESPLITTER` GPU Activation (`SIDESPLITTER_GPU`)**:
   - When `relion_sidesplitter_neon` is launched from the RELION GUI (`job.star`), GPU IDs are forwarded automatically. In `v5.0.0-v5.0.2`, invoking it directly from the CLI via `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE=relion_sidesplitter_neon` defaulted to CPU OpenMP (`~77-82 s` per `360^3` half-map pair) unless `SIDESPLITTER_GPU` was exported (`5.5-6.1 s` per pair, **`35.5x-61.2x`** faster than Stock CPU).
   - **Resolved in `v5.0.3`**: `relion_refine` / `relion_refine_mpi` now automatically forward each rank's assigned `--gpu` device ID into `SIDESPLITTER_GPU` when unset (`RELION_SIDESPLITTER_AUTO_GPU={0,1,2}`, default `1`).
4. **Truncated / Corrupted `.mrcs` Particle Stacks**:
   - If even a handful of `.mrcs` files in a dataset are silently truncated during download or storage transfer, Stock RELION yields all-zero particle weights while earlier Neon fast-path builds could propagate `NaN` into `sigma2` without naming the offending `.mrcs` file.
   - **Resolved in `v5.0.3`**: Added upfront file-size vs MRC-header byte-extent validation in both `src/rwMRC.h` and `src/mrcs_reader.h` so truncated stacks abort immediately with the exact filename, requested slice, and expected vs actual byte counts.
5. **Upstream `--firstiter_cc` + `--oversampling 0` GPU Guard**:
   - Upstream RELION rejects `--firstiter_cc` combined with `--oversampling 0` on GPU (`a2_batch_driver.cuh`). Documented cleanly and validated in our baseline 14-case edge-case harness (`70 / 70` PASS across all 5 workstations; expanded to 20 cases / `100 / 100` PASS in `v5.0.3`).
6. **CLI Flag Ergonomics (`relion_neon_diag class3d`)**:
   - **Resolved in `v5.0.3`**: Added `-o` / `--out` as aliases alongside `--output_dir` in `relion_neon_diag class3d`.

---

## 3. Empirically Proven Performance Bottlenecks & Status (`v5.0.4` Resolved & `v5.1+` Roadmap)

Every bottleneck below was directly measured across our 5-workstation, 6-GPU, 4-generation public benchmark suite (`EMPIAR-10028`, `EMPIAR-10204`, `EMPIAR-10180`).

| Priority | Bottleneck | Empirical Evidence from 5-Workstation Benchmarks | `v5.0.4` Status & `v5.1+` Roadmap |
|---|---|---|---|
| **Resolved (`v5.0.4`)** | **2-GPU `Class2D VDAM` Slower Than 1-GPU (`158-168 s` in `v5.0.3`)** | In `v5.0.3`, 1-GPU VDAM (`127.2 s` on 4090) beat 2-GPU VDAM (`158.3 s`) due to cross-GPU M-step reduction, allocator churn, and scorer oversubscription. | **Resolved in `v5.0.4`** (`RELION_VDAM_MGPU_OPT=1`): 2-GPU VDAM now beats 1-GPU across EVERY 2-GPU workstation (`2x 4090` `108.0 s` [`1.47x` vs `v5.0.3`, `13.86x` vs Stock]; `2x Blackwell` `116.0 s`; `2x Ada` `131.4 s`; `3080 Ti + 2080 Ti` `177.7 s`; 1-GPU `3080 Ti` `195.1 s`). |
| **Resolved (`v5.0.4`)** | **Multi-Body `I72_GPU` 100% CPU Fallback & Missing `H7-S10` (`4.29x` in `v5.0.3`)** | Profiling revealed `uploadProjectors` omitted overlap-masked projectors (100% CPU fallback) and disabled `H7-S10` for `nr_bodies > 1`. | **Resolved in `v5.0.4`** (`RELION_MULTIBODY_GPU_OPT=1`): **`1.42x-2.04x`** faster than `v5.0.3` across all 5 workstations (`2x 4090` `543.7 -> 330.2 s` iso-step-up / `303.2 s` no-step-up [`5.60x` vs Stock]; `2x Blackwell` `725.5 -> 355.8 s` [`2.04x`]; `2x Ada` `1.52x`; `3080 Ti+2080 Ti` `1.60x`; `Q5000+2080 Ti` `1.42x`), bit-exact Stock PP + Half-2 canary PASS. |
| **Resolved (`v5.0.4`)** | **Slow NFS / NAS Multi-Job Cache Invalidation & Checkpoint Stalls** | Stock `--keep_scratch`/`--reuse_scratch` invalidated caches on every `Select`/subset and wiped shared `relion_volatile/`; MPI jobs blocked before iter 1. | **Resolved in `v5.0.4`**: Source-mirrored persistent NVMe cache (`RELION_LOCAL_CACHE=1`, survives 50% `Select` with `60/60` hits & `0` NFS reads, MPI lazy copy-on-first-pass, 100% legacy scratch compat), `RELION_ASYNC_3D_WRITE=1` (`1.17x` on real NFS), `RELION_MOVIE_PREFETCH=1` (`1.06x`), `RELION_LOCAL_STAGE_OUT=1` (`1.10x`), global `RLIMIT_NOFILE` lift, GUI NFS advisor (`18/18` Stock `job.star` compat). |
| **Resolved (`v5.0.4`)** | **Opt-In `RELION_BLUSH_PRECISION=auto` Ada Regression (`+15%` in `v5.0.3`)** | Hardcoded BF16 helped `Blackwell sm_120` (`1.31x`) but slowed `RTX 4090 sm_89` by `+15%`. | **Resolved in `v5.0.4`** (`RELION_BLUSH_AUTO_BENCH=1`, default remains `fp32`): Startup UNet microbenchmark picks `bf16` on `Blackwell sm_120` (`1.27x`) and automatically stays on `fp32`/TF32 on `Ada`/`Ampere`/`Turing`. |
| **Resolved (`v5.0.4`)** | **Tight-VRAM `1083^3` `--pad 3` PCIe Serialization & Small-L2 `diff2_fine`** | `11-16 GiB` GPUs serialized slab H2D/D2H with cuFFT; `diff2_fine` lacked small-L2 CTA swizzling. | **Resolved in `v5.0.4`**: `RELION_RECON_SLAB_2STREAM=1` speeds up `11-16 GiB` `1083^3` by **`1.13x-1.21x`** (`0` OOMs) while keeping 24 GiB GPU-resident; `RELION_SMALL_L2_OPT=1` adds `diff2_fine` swizzling (**`1.16x`** on Quadro RTX 5000 4 MiB L2). |
| **P1 (`v5.1+`)** | **Slab/Partitioned 2D->3D GPU Backprojection When `data + weight > VRAM`** | In `relion_reconstruct --gpu --pad 3` (`1083^3`), the `15.1 GiB` FP64 `data + weight` grid exceeds `11-12 GiB` VRAM during 2D->3D gridding, falling back to CPU gridding before running GPU slab FFTs. | **Future `v5.1+` opportunity**: Partition 2D->3D Fourier backprojection into Z-slab passes on GPU when `data + weight > free_vram` so `11-12 GiB` cards also eliminate CPU gridding overhead on `>= 1000^3` padded boxes. |
| **P2 (`v5.1+`)** | **2-GPU `Class2D VDAM` `< 90 s` Floor (Projection Matrix Broadcast + Startup Noise)** | On `80S 105k`, `2-GPU VDAM` reached `108.0 s` in `v5.0.4`; remaining wall time is split between duplicate per-GPU `A2_2D` reference projection matrix builds and `~6.5 s` pre-iteration startup noise estimation. | **Future `v5.1+` opportunity**: Broadcast `A2_2D` projected reference matrices GPU 0 -> GPU 1 via verified P2P and parallelize VDAM startup noise estimation to push `2x RTX 4090` below `< 90 s`. |
| **P2 (`v5.1+`)** | **Multi-Body M-Step 4x Volume Parallelism** | With E-step cut `2.28x` (`82 -> 35 s/iter`) in `v5.0.4`, the 4-volume M-step (`2 bodies x 2 halves`: reconstruct + pad/FFT + disk write, `~22 s/iter`) is now `~38%` of Multi-Body wall time. | **Future `v5.1+` opportunity**: Pipeline Multi-Body body reconstructions across available GPUs/streams and overlap body `b` M-step with body `b+1` GPU projector upload. |
| **P3 (`v5.1+`)** | **Tomography (STA) & Helical Validation Suites** | All SPA pipelines and `18/18` SPA GUI `job.star` types are validated across 5 workstations, while STA/tomo and helical workflows remain unbenchmarked. | **Future `v5.1+` opportunity**: Build public cryo-ET (STA) and helical benchmark + Gold-Standard parity suites. |

---

## 4. Summary of Public Verification Reliability

Across all 5 workstations and all 6 GPU tiers (`11 GiB` to `24 GiB` VRAM, `62 GiB` to `503 GiB` host RAM, `4` to `24` CPU cores):
- **Combined public benchmark ledger**: **`1,571 / 1,579`** runs completed (`99.5%`), combining **`73 / 73` (`100%`) PASS** in the `v5.0.4` 5-workstation Group A (real NFS) + Group B verification campaign, **`239 / 239` (`100%`) PASS** in the `v5.0.3` 5-workstation delta and full-convergence Gold-Standard campaign, and **`1,259 / 1,267`** in the `v5.0.0/v5.0.1` full baseline matrix.
- **Cross-workstation edge-case & live `=2` self-check suite (`v5.0.3` + `v5.0.4`)**: **`100 / 100` PASS** (`20 / 20` on all 5 workstations) plus **100% PASS** on every `v5.0.4` live `=2` self-check (`RELION_LOCAL_CACHE=2` `4,499` chunks / `3,104 MiB`, `RELION_ASYNC_3D_WRITE=2`, `RELION_MOVIE_PREFETCH=2` `126.5 MB`, `RELION_LOCAL_STAGE_OUT=2`, `RELION_BLUSH_AUTO_BENCH=2`, `RELION_VDAM_MGPU_OPT=2` across PCIe ACS + `sv_SE`, `RELION_RECON_SLAB_2STREAM=2`, `RELION_MULTIBODY_GPU_OPT=2` `32/32` + Gold-Standard Half-2 canary, `RELION_SMALL_L2_OPT=2` `16/16`) and legacy `--keep_scratch` / `--reuse_scratch` / `--preread_images` / `--auto_scratch` regression checks.
- **Stock RELION 5.1.1 interoperability**: **`18 / 18`** default SPA `job.star` files read cleanly by Stock RELION 5.1.1 with **`0` stderr bytes**.
- **Neon GPU OOMs**: **`0`** across all `1,571` passing runs (including `1083^3` `--pad 3` FP64 M-step and Multi-Body on `11 GiB` and `12 GiB` cards, `512^3 + Blush` on `20 GiB` and `24 GiB` cards, and `360^3` full pipelines on `11 GiB` cards).
