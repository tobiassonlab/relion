# Cryo-ET & Subtomogram Averaging (STA) User Guide

> **Navigation:** [README](../README.md) | [SPA User Guide](SPA_USER_GUIDE.md) | [Benchmarks](BENCHMARKS.md) | [Storage & SLURM Cache](STORAGE_AND_SLURM_CACHE.md) | [Technical Overview](TECHNICAL_OVERVIEW.md)

This guide is a practical, job-by-job reference for running **cryo-electron tomography / subtomogram averaging (Cryo-ET / STA)** with **RELION-5 Neon `v5.0.8`**. It covers every newly added `--gpu` flag, exact GPU syntax (CLI vs MPI vs CryoCARE vs GUI), user-facing changes compared to Stock RELION 5.1.1, and built-in validation toggles.

> **Maturity & Recommended Caution (`v5.0.5`)**:
> Cryo-ET / STA acceleration and bug fixes are **new in `v5.0.5`** and have been benchmarked across 5 workstations (4 NVIDIA generations: `sm_75`/`sm_86`/`sm_89`/`sm_120`) on two public datasets: **EMPIAR-10164** (`C6` HIV-1 Gag VLPs, `3.32 A`) and **EMPIAR-10045** (`C1` yeast 80S ribosomes). Because real-world tomography datasets vary widely in tilt geometry, odd/non-square tomogram dimensions, and external tools:
> - GPU acceleration on the **5 Jaz STA binaries** (`reconstruct_tomogram`, `subtomo`, `reconstruct_particle`, `refine_ctf`, `align`) is **explicitly opt-in via `--gpu`**. Omitting `--gpu` runs on CPU.
> - Every STA GPU and CPU engine exposes a **`RELION_TOMO_*=0|1|2`** runtime toggle (`0` = off, `1` = on, `2` = live GPU-vs-CPU / Neon-vs-Stock self-check). On a new dataset, validate a small subset or first tomogram with `=2` before launching a large production run.

---

## 1. Quick-Start Checklist & Environment Rules

Export these three environment rules before running STA MPI or GPU jobs on Linux workstations:

```bash
unset LC_ALL
export LC_NUMERIC=C                   # Prevents locale comma-decimal STAR corruption (e.g. sv_SE, de_DE)
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # Matches --gpu IDs to nvidia-smi ordering on mixed-GPU hosts
# Optional: persistent local NVMe cache for remote NFS/NAS projects (.mrcs and .mrc stacks)
export RELION_LOCAL_CACHE_DIR=/local_nvme/relion_cache
```

**Hybrid MPI + OpenMP rule (`--bind-to none`)**:
On OpenMPI 4+, always launch hybrid MPI+OpenMP STA jobs (`--j > 1`) with `mpirun --bind-to none`:

```bash
mpirun --bind-to none -np 2 relion_tomo_reconstruct_particle_mpi ... --j 12 --gpu 0:1
```

Without `--bind-to none`, OpenMPI's default `--bind-to core` pins all `--j` OpenMP threads onto a single physical core.

### GPU Flag Syntax by Program (Important Differences)

| Program Family | Single GPU | Multi-GPU (Non-MPI) | Multi-GPU (MPI) | Auto-Assign All Visible GPUs |
|---|---|---|---|---|
| **5 Jaz STA binaries** (`reconstruct_tomogram`, `subtomo`, `reconstruct_particle`, `refine_ctf`, `align`) | `--gpu 0` | N/A (1 GPU/process) | `--gpu 0:1` or `--gpu 0,1` (rank `r % N`) | `--gpu ""` (or bare `--gpu`) |
| **`relion_refine[_mpi]`** (`InitialModel`, `Class3D`, `Refine3D`) | `--gpu 0` | `--gpu 0,1` (comma) | `--gpu 0:1` (colon, 1 per worker rank) | `--gpu ""` |
| **Shared utilities** (`MotionCorr`, `MaskCreate`, `PostProcess`, `LocalRes`) | `--gpu 0` | `--gpu 0` (or `--gpu 0:1` / `--gpu 0,1` for non-MPI `LocalRes`) | `--gpu 0:1` (`MotionCorr`, `LocalRes`) | `--gpu ""` |
| **CryoCARE CLI** (`relion_python_tomo_denoise cryoCARE:predict`) | `--gpu 0` | **Repeated flags:** `--gpu 0 --gpu 1` | N/A (internal thread pool) | Omit `--gpu` (uses default) |
| **CryoCARE GUI** (`Denoise tomograms` `gpu_ids` box) | `0` | `0:1` or `0,1` (GUI converts to `--gpu 0 --gpu 1`) | N/A | Required (enter at least one GPU ID, e.g. `0`; empty is rejected) |

> **CLI Note on `--tomo`**: The `--tomo` flag is **only for launching the FLTK GUI** (`relion --tomo`). `relion_refine[_mpi]` does **not** accept `--tomo` on the command line; instead, pass `--ios optimisation_set.star` (or `--i particles.star --tomograms tomograms.star`) for Mode A 2D tilt-series stacks, or `--i particles.star` pointing to 3D `.mrc` volumes for Mode B pseudo-subtomograms.

---

## 2. Master At-a-Glance STA Pipeline Table

| Step | Job | Binary | GPU Opt-In / Default | Key User-Relevant Changes vs Stock RELION 5.1.1 | Self-Check / Control Env |
|---|---|---|---|---|---|
| 1 | **Import & Select Tilts** | `relion_python_tomo_import`, `relion_tiltseries_select` | CPU | Removed duplicate `--tilt-image-movie-pattern` GUI bug; restored legacy `ExcludeTiltImages` read compatibility. | None |
| 2 | **Motion Correction** | `relion_run_motioncorr[_mpi]` | **Opt-in:** `--use_own --gpu` | Dual-stream pinned GPU RELION-own motioncorr (`14.25x` on 41 super-res `TS_03` K2 movies, `1.69x` vs `v5.0.5`); fixed `--even_odd_split` + `--only_do_unfinished`; 1-movie NFS prefetch ON. | `RELION_MC_GPU_PIPE`, `RELION_MOVIE_PREFETCH=0\|1\|2` |
| 3 | **CTF Estimation** | `relion_run_ctffind[_mpi]` | CPU (fast batch) | Auto-detects CTFFIND 4 vs 5 (`12.7x` on 205 EMPIAR-10164 tilts with parallel CTFFIND4 24T; CTFFIND 5.0.2 `--batch-stdin` measured at `13.05x` on SPA); fixed `--localsearch_nominal_defocus` uninitialized vars & clamping; guards `--do_thickness` + `--use_given_ps`. | `RELION_CTFFIND_NO_BATCH=1` |
| 4 | **Align Tilt-Series** | `relion_align_tiltseries[_mpi]` | AreTomo2 `--gpu` | Dynamic intra-node MPI work-stealing; fixed IMOD patch-track thickness units (px vs A), `acos()` NaN clamp, AreTomo dark-frame `=` typo, `--do_at_most` output bug, and empty `--gpu` quoting. | `RELION_TOMO_CPU_OPT=0\|1\|2` |
| 5 | **Reconstruct Tomograms** | `relion_tomo_reconstruct_tomogram[_mpi]` | **Opt-in:** `--gpu` | CUDA GPU WBP + GPU 2D resampling + overlapped disk I/O (`20.4x` vs Stock / `5.45x` vs `v5.0.5` on 5 split tomos) and `--fourier` FP64 GPU M-step; LPT+SHM MPI balancing; odd-width (`xdim`) 3D Wiener fix (`CC=1.0`). | `RELION_TOMO_RECON_TOMO_GPU`, `RELION_TOMO_RECON_TOMO_OPT`, `RELION_TOMO_ASYNC_IO`, `RELION_TOMO_MPI_BALANCE` |
| 6 | **Denoise Tomograms** | `relion_python_tomo_denoise` (CryoCARE) | CLI `--gpu 0 --gpu 1` | Parallel multi-GPU tomogram sharding for `cryoCARE:predict`; automatic local-NVMe staging during `cryoCARE:train`; fixed empty `--cryocare-path` bug. | `RELION_LOCAL_STAGE_OUT=0\|1` |
| 7 | **Pick Tomograms** | `relion_python_tomo_pick`, `..._get_particle_poses` | CPU / napari | Stock-compatible interactive picking (`particles`, `spheres`, `surfaces`, `filaments`). | None |
| 8 | **Extract Subtomos** | `relion_tomo_subtomo[_mpi]` | **Opt-in:** `--gpu` | Persistent MPI GPU runner & async writer, separable 1D FP64 phase-shift/mask LUTs (`13.2x-64.9x` 2-GPU MPI) + `2.09x` faster dynamic CPU Mode B extraction (`--real_subtomo` stays CPU-only). | `RELION_TOMO_SUBTOMO_GPU`, `RELION_TOMO_SUBTOMO_OPT`, `RELION_TOMO_MPI_BALANCE` |
| 9 | **Reconstruct Particle** | `relion_tomo_reconstruct_particle[_mpi]` | **Opt-in:** `--gpu` | Double-precision (FP64) `O(b^2*N)` plane-slab + 2D-LUT extraction + persistent Rank-0 cuFFT + async backup + LPT/SHM MPI (`11.3x` vs Stock / `1.40x-1.43x` vs `v5.0.5`, `CC=1.0`, tight-VRAM Z-slab to 11 GiB). | `RELION_TOMO_RECON_PART_GPU`, `RELION_TOMO_RECON_PART_EXTRACT_OPT`, `RELION_TOMO_ASYNC_BACKUP`, `RELION_TOMO_MPI_BALANCE` |
| 10 | **InitialModel (3D VDAM)** | `relion_refine` | Standard `--gpu` | Default-ON STA GPU engine: chunked `BP8_GRAD` for `T > 512`, GPU 2D tilt CTF, `H7-S10` residency, parallel `.mrcs` pool prefetch (`14.5x` vs Stock). | `RELION_TOMO_REFINE_OPT=0\|1\|2`, `RELION_TOMO_IO_OPT=0\|1\|2` |
| 11 | **Class3D & Refine3D** | `relion_refine[_mpi]` | Standard `--gpu` or CPU-only AVX-512/AVX2 `--skip_align` | Default-ON STA GPU engine: FP64 GPU `tomo_sum_ctf2`, cross-tilt fused Mode A coarse diff2, `T > 256`/`512` fixes, `D10`/`BP8`/`E3`, `RELION_BP_COMPACT=1`, plus CPU-only AVX-512/AVX2 `--skip_align` (`2.19x` Mode A, `1.30x` Mode B, `CC=1.0`). | `RELION_TOMO_REFINE_OPT`, `RELION_TOMO_IO_OPT`, `RELION_CPU_SKIP_ALIGN_*` |
| 12 | **Tomo CTF Refinement** | `relion_tomo_refine_ctf[_mpi]` | **Opt-in:** `--gpu` | Double-precision (FP64) `OwnHalf` GPU engine with per-tomogram VRAM Fourier slice cache & LPT/SHM MPI (`25.3x` vs Stock / `3.14x` vs `v5.0.5` on `job027`); fixes upstream `updateScale` & Lambert bugs. | `RELION_TOMO_CTF_GPU`, `RELION_TOMO_CTF_CACHE`, `RELION_TOMO_MPI_BALANCE`, `RELION_TOMO_STOCK_BUG_COMPAT` |
| 13 | **Tomo Polish (`align`)** | `relion_tomo_align[_mpi]` | **Opt-in:** `--gpu` | Double-precision (FP64) Phase A CCs + zero-spill Phase B GPU L-BFGS / cuBLAS `DGEMM` + deterministic OpenMP reduction (`51.5x` vs Stock / `1.21x` vs `v5.0.5` on `job030`). | `RELION_TOMO_ALIGN_GPU`, `RELION_TOMO_ALIGN_GPU_OPT`, `RELION_TOMO_MPI_BALANCE`, `RELION_TOMO_STOCK_BUG_COMPAT` |
| 14 | **Mask / PostProcess / LocalRes** | `relion_mask_create`, `relion_postprocess[_mpi]` | **Opt-in:** `--gpu` | Double-precision (FP64) GPU engines on STA maps (`69x` MaskCreate, `4.6x` PostProcess, `121.2x` LocalRes `192px`, `CC=1.0000000`). | `Neon` tab (`MaskCreate`, `PostProcess`); `Relion` tab (`LocalRes`) |

---

## 3. Job-by-Job Reference

### Step 1: Import Tomo & Select / Exclude Tilt-Series

**What changed for you vs Stock 5.1.1:**
- **Import (`relion_python_tomo_import`)**: Fixed a Stock GUI bug that emitted a duplicate `--tilt-image-movie-pattern` flag when building SerialEM import commands.
- **Select / Exclude Tilt-Series (`relion_tiltseries_select`)**: Full read/GUI compatibility restored for legacy Stock `ExcludeTiltImages` (`relion.excludetilts` / `relion_python_tomo_exclude_tilt_images`) projects so existing RELION-5 tutorial and lab projects open without errors.

---

### Step 2: Tomo Motion Correction (`relion_run_motioncorr[_mpi]`)

**What changed for you vs Stock 5.1.1:**
- **Opt-in GPU acceleration for RELION's own motion correction (`--use_own --gpu`)**: Accelerates patch alignment, dose weighting, and frame summing on NVIDIA GPUs (`8.44x` measured on 41 super-resolution `7420x7676x8` K2 tilt movies from EMPIAR-10164 `TS_03`, `CC = 0.9996` vs CPU).
- **`--even_odd_split` hardening (for CryoCARE denoising)**:
  - Works on both CPU and Neon GPU `--use_own` (including with `--float16` and `--grouping_for_ps`).
  - Fixed `--only_do_unfinished` completion tracking for `_EVN.mrc` / `_ODD.mrc` and prevented dangling STAR references.
  - **CLI caveat**: If you pass `--dose_weighting` alongside `--even_odd_split --use_own` on the CLI, you **must** also pass `--save_noDW` so `_EVN.mrc` and `_ODD.mrc` are written (the Tomo GUI omits `--dose_weighting`, so GUI jobs always write them). Neon prints a clear warning if `--save_noDW` is missing.
- **1-Movie Look-Ahead Prefetch (`RELION_MOVIE_PREFETCH=1`, default ON)**: Pre-reads the next raw movie on NFS/NAS while the GPU/CPU aligns the current tilt movie.

**FLTK Tomo GUI (`relion --tomo` -> `Motion correction`):**
- Enable **`Accelerate own MotionCorr on GPU (Neon)?`** (`do_own_motioncor_gpu`) and optionally set **`GPU IDs`** (`own_motioncor_gpu_ids`, e.g., `0:1` for 2 MPI ranks, or leave empty for auto-assign). This stays completely separate from UCSF MotionCor2's `gpu_ids`.
- Enable **`Save images for denoising?`** (`do_even_odd_split`) if you plan to run CryoCARE.

**CLI Example (2-GPU MPI with even/odd split for CryoCARE):**
```bash
mpirun --bind-to none -np 2 relion_run_motioncorr_mpi \
  --i Import/job001/tilt_series.star --o MotionCorr/job002/ \
  --first_frame_sum 1 --last_frame_sum -1 \
  --use_own --gpu "0:1" --j 12 \
  --bin_factor 2 --bfactor 150 --patch_x 5 --patch_y 5 \
  --even_odd_split --float16 --grouping_for_ps 1
```
*(Note: `--float16` requires `--grouping_for_ps > 0` so power spectra `_PS.mrc` are saved for CTFFIND `--use_given_ps`. Disable GPU motioncorr via `RELION_NO_GPU_MOTIONCORR=1`; live prefetch self-check via `RELION_MOVIE_PREFETCH=2`.)*

---

### Step 3: Tomo CTF Estimation (`relion_run_ctffind[_mpi]`)

**What changed for you vs Stock 5.1.1:**
- **Automatic CTFFIND4 / CTFFIND5 detection & persistent `--batch-stdin` pool**: Automatically detects `ctffind5_neon` / `ctffind5` or CTFFIND 4.1.x, probes its exact version banner once, adapts stdin prompts automatically (preventing prompt-mismatch hangs), and uses persistent `--batch-stdin` workers on CTFFIND 5.0+ (`12.7x` measured on 205 EMPIAR-10164 tilts with parallel CTFFIND4 at 24T; CTFFIND 5.0.2 `--batch-stdin` measured at `13.05x` on EMPIAR-10204 SPA). Disable batch mode with `RELION_CTFFIND_NO_BATCH=1`.
- **Tomo defocus-search bug fixes**: Fixed uninitialized `exposure` / `nominal_defocus` variables with `--localsearch_nominal_defocus`, fixed clamping to `[min_defocus, max_defocus]`, and explicitly rejects invalid `--do_thickness` + `--use_given_ps` combinations.

**Key Tomo CLI Flags:**
- `--localsearch_nominal_defocus <A>` (default `10000.0`): restricts search to `nominal +/- range`.
- `--exp_factor_dose <e/A^2>` (default `100.0`): dose-dependent high-resolution cutoff fading.
- `--is_ctffind5`: force CTFFIND5 prompt layout if invoking a custom wrapper script.
- `--tilt_search` (CTFFIND `4.1.15+` / `5.0+`, incompatible with `--use_given_ps` and `--do_phaseshift`) and `--do_thickness` (CTFFIND `5.0+`, incompatible with `--use_given_ps`).

**CLI Example:**
```bash
# Single-process CTFFIND 5.0.2 with 12 persistent --batch-stdin workers (or use mpirun -np 12 relion_run_ctffind_mpi)
relion_run_ctffind \
  --i MotionCorr/job002/corrected_tilt_series.star --o CtfFind/job003/ \
  --Box 512 --ResMin 30 --ResMax 5 --dFMin 5000 --dFMax 50000 --FStep 500 \
  --localsearch_nominal_defocus 10000 --exp_factor_dose 100 \
  --ctffind_exe ctffind5_neon --j 12 --use_given_ps
```

---

### Step 4: Align Tilt-Series (`relion_align_tiltseries[_mpi]`)

**What changed for you vs Stock 5.1.1:**
- **Dynamic intra-node MPI work-stealing** (`RELION_TOMO_CPU_OPT=1`, default ON): Eliminates tail latency when tilt-series have different tilt counts or alignment times, and never deadlocks when `n_tomograms < nr_mpi`.
- **Four upstream Stock 5.1.1 wrapper bug fixes**:
  1. IMOD patch-tracking now passes `comparam.tilt.tilt.THICKNESS` in **pixels** instead of Angstroms.
  2. Clamped `A(0,0)` to `[-1, 1]` before `acos()` in `readIMODResults()` to prevent `NaN` tilt-axis rotations.
  3. Fixed assignment-in-condition typo (`fc = dark_frames.size()` -> `==`) in `readAreTomoResults()`.
  4. Fixed `--do_at_most` output filtering and GUI AreTomo2 empty `--gpu` quoting.

**CLI Example (AreTomo2 on 2 GPUs via MPI):**
```bash
mpirun --bind-to none -np 2 relion_align_tiltseries_mpi \
  --i CtfFind/job003/tilt_series_ctf.star --o AlignTiltSeries/job004/ \
  --tomogram_thickness 300 --aretomo2 --aretomo_exe /path/to/AreTomo2 \
  --gpu "0:1"
```

---

### Step 5: Reconstruct Tomograms (`relion_tomo_reconstruct_tomogram[_mpi]`)

**What changed for you vs Stock 5.1.1:**
- **Opt-in CUDA acceleration (`--gpu`) for BOTH reconstruction algorithms**:
  - **Real-space Weighted Backprojection (WBP, default when `--fourier` is omitted)**: GPU-accelerates 2D CTF/PSF prep, real-space backprojection, PSF backprojection, 3D Wiener deconvolution, and **`--generate_split_tomograms`** (odd/even half-tomograms for CryoCARE). Measured **`3.32x-4.17x`** faster across 5 workstations with `CC = 1.0000000`.
  - **Fourier inversion (`--fourier`, GUI default)**: GPU-accelerates 3D `BackProjector::reconstruct()` in double precision (FP64) via cuFFT.
- **Odd-width (`xdim`) 3D Wiener deconvolution fix**: When binned tomogram width `nx` is odd (e.g., `833` on EMPIAR-10045 `TS_05`), Neon's GPU C2R inverse FFT matches CPU `FFT::resizeRealToMatch` (`nx_out = 2*(wh-1)` and `1/sqrt(N_out)` scaling, restoring `CC = 1.0000000000`).
- **Note**: `--generate_split_tomograms` and `--fourier` are mutually exclusive.

**FLTK Tomo GUI (`relion --tomo` -> `Reconstruct tomograms`):**
- Open the **`Neon`** tab, set **`Use GPU acceleration (Neon)?`** (`use_gpu`) to `Yes`, and set **`Which GPUs to use`** (`gpu_ids`, e.g., `0:1` for 2 MPI ranks or blank for auto).

**CLI Example (2-GPU MPI WBP with CryoCARE split half-tomograms):**
```bash
mpirun --bind-to none -np 2 relion_tomo_reconstruct_tomogram_mpi \
  --t AlignTiltSeries/job004/aligned_tilt_series.star --o Tomograms/job005/ \
  --w 4000 --h 4000 --d 2000 --binned_angpix 10.0 \
  --generate_split_tomograms --j 12 --gpu "0:1"
```
*(Live GPU-vs-CPU self-check: prefix with `RELION_TOMO_RECON_TOMO_GPU=2`.)*

---

### Step 6: Denoise Tomograms (`relion_python_tomo_denoise` / CryoCARE)

**What changed for you vs Stock 5.1.1:**
- **Parallel multi-GPU tomogram sharding (`cryoCARE:predict`)**: Passing multiple GPUs spawns one `cryoCARE_predict.py` worker per GPU and shards tomograms round-robin across GPUs with identical output (`CC = 1.00000000`, `max_diff = 0.0`).
- **Automatic local-NVMe staging (`cryoCARE:train`)**: When `RELION_LOCAL_STAGE_OUT=1` (default) and `RELION_LOCAL_CACHE_DIR` or `TMPDIR` is on a separate local filesystem with `>= 20 GiB` free, training patches are extracted and trained locally before atomically copying `model.tar.gz` back to network storage. Set `RELION_LOCAL_STAGE_OUT=0` to disable.
- **Fixed empty `--cryocare-path` bug**: Leaving `--cryocare-path` blank no longer resolves to `"."` when CryoCARE binaries are already on `PATH`.

**CRITICAL GPU Syntax Difference (CLI vs GUI):**
- **On the CLI**: `cryoCARE:predict` uses Typer `List[int]`. Pass **repeated `--gpu` flags**: `--gpu 0 --gpu 1` (do **NOT** pass `--gpu 0:1` or `--gpu 0,1` on the CLI!). `cryoCARE:train` supports 1 GPU only (`--gpu 0`).
- **In the FLTK Tomo GUI (`Denoise tomograms`)**: Enter `0:1` or `0,1` in `gpu_ids` for prediction; RELION-5 Neon automatically translates it to `--gpu 0 --gpu 1`. For training, the GUI enforces a single GPU ID.
- **VRAM tip**: CLI `--n-tiles` defaults to `1 1 1` (GUI defaults to `2 2 2`). If CryoCARE hits GPU OOM on large tomograms, increase tiling (e.g., `--n-tiles 4 4 2`).

**CLI Examples:**
```bash
# Train on 1 GPU (local NVMe patch staging automatic when RELION_LOCAL_CACHE_DIR/TMPDIR is local)
relion_python_tomo_denoise cryoCARE:train \
  --tomogram-star-file Tomograms/job005/tomograms.star \
  --output-directory Denoise/job006/ \
  --training-tomograms TS_01:TS_03 \
  --number-training-subvolumes 1200 --subvolume-sidelength 72 \
  --gpu 0

# Predict across 2 GPUs in parallel (NOTE: repeated --gpu flags on CLI!)
relion_python_tomo_denoise cryoCARE:predict \
  --tomogram-star-file Tomograms/job005/tomograms.star \
  --output-directory Denoise/job007/ \
  --model-file Denoise/job006/model.tar.gz \
  --n-tiles 2 2 2 \
  --gpu 0 --gpu 1
```

---

### Step 7: Pick Tomograms (`relion_python_tomo_pick`)

Runs Stock-compatible interactive napari picking (`particles`, `spheres`, `surfaces`, `filaments`) followed by `relion_python_tomo_get_particle_poses` to emit `particles.star` and `optimisation_set.star`. No Neon CLI flags are required.

---

### Step 8: Extract Subtomograms / 2D Tilt-Series Stacks (`relion_tomo_subtomo[_mpi]`)

**What changed for you vs Stock 5.1.1:**
- **Opt-in GPU batched extraction (`--gpu`) + double-buffered `SubtomoAsyncWriter`**: Accelerates both default RELION-5 **Mode A (`--stack2d`, 2D tilt-series stacks)** and legacy **Mode B (3D pseudo-subtomograms, omit `--stack2d`)** while overlapping disk output writes across up to `min(--j, 8)` background writer threads. Measured **`13.2x-64.9x`** 2-GPU MPI speedup across 5 workstations (`45.2x` on 30.6k bin-6 particles and `20.3x` on 9.1k bin-1 particles on EMPIAR-10164).
- **Mode limitation**: Legacy RELION-3 real-space 3D cube extraction (`--real_subtomo`, GUI `"3D subtomos"`) remains **CPU-only** even if `--gpu` is passed.

**FLTK Tomo GUI (`relion --tomo` -> `Extract subtomos`):**
- Open the **`Neon`** tab, enable **`Use GPU acceleration (Neon)?`** (`use_gpu`), and specify **`Which GPUs to use`** (`gpu_ids`, e.g., `0:1`).

**CLI Example (Mode A `--stack2d`, 2-GPU MPI):**
```bash
mpirun --bind-to none -np 2 relion_tomo_subtomo_mpi \
  --i Picks/job008/optimisation_set.star --o Extract/job009/ \
  --b 192 --crop 96 --bin 2 --stack2d --float16 \
  --max_dose 50 --min_frames 1 --j 12 --gpu "0:1"
```
*(Live GPU-vs-CPU self-check on first 2 active particles per tomogram: `RELION_TOMO_SUBTOMO_GPU=2`.)*

---

### Step 9: Reconstruct Particle (`relion_tomo_reconstruct_particle[_mpi]`)

**What changed for you vs Stock 5.1.1:**
- **Opt-in double-precision (FP64) GPU backprojection (`--gpu`)**:
  - Uses an `O(b^2 * N)` analytical dominant-axis plane-slab FP64 kernel (`backprojectExactPlaneFP64Kernel`, active automatically for `box >= 128`) plus FP64 3D cuFFT (`6.6x-14.7x` 2-GPU MPI across 5 workstations; matching Stock `relion_postprocess` resolution: `3.98769 A` at `job025`, `3.32308 A` at `job078`, `CC = 1.0000000`).
  - **Gold-Standard half-set isolation**: Maintains completely separate `half1` and `half2` FP64 accumulators (verified via Half-2 corruption canary `half1_max_diff = 2.33e-10`).
  - **Automatic tight-VRAM Z-slabbing**: On `11-12 GiB` GPUs with large boxes (`b = 512`), automatically partitions the FP64 accumulator along Z (`0.60 * free_vram`) so jobs complete with `0` OOMs.
- **Runtime toggles**:
  - `RELION_TOMO_RECON_PART_GPU=0|1|2`: `0` = CPU fallback, `1` = GPU on when `--gpu` passed (default), **`2` = live FP64 GPU-vs-CPU self-check**.
  - `RELION_TOMO_RECON_PART_PLANE=0|1|2`: `0` = deterministic gather kernel, `1` = auto plane-slab for `box >= 128` (default), `2` = always plane-slab. *(Note: `=2` here forces plane-slab on small boxes; use `RELION_TOMO_RECON_PART_GPU=2` for live self-checks.)*

**FLTK Tomo GUI (`relion --tomo` -> `Reconstruct particle`):**
- Open the **`Neon`** tab, enable **`Use GPU acceleration (Neon)?`** (`use_gpu`), and set **`Which GPUs to use`** (`gpu_ids`, e.g., `0:1`).

**CLI Example (2-GPU MPI, `b=512`, `crop=256`, `C6`):**
```bash
mpirun --bind-to none -np 2 relion_tomo_reconstruct_particle_mpi \
  --i Refine3D/job012/optimisation_set.star --o Reconstruct/job013/ \
  --b 512 --crop 256 --bin 1 --sym C6 --taper 10 \
  --j_out 12 --j_in 1 --gpu "0:1"
```

---

### Step 10 & Step 11: STA `InitialModel`, `Class3D` & `Refine3D` (`relion_refine[_mpi]`)

**What changed for you vs Stock 5.1.1 (Default ON, no new CLI flags needed):**
- **Mode A (2D tilt-series stacks, `--ios` or `--i ... --tomograms ...`)**:
  - **Wide 3D translational grids (`T > 256` and `T > 512`)**: Fixes Stock `T > 256` VRAM OOMs via compact/chunked fine scoring (`fd2_v2` + `RELION_SMALL_L2_OPT`) and enables chunked `BP8` / `E3` / `BP8_GRAD` backprojection for `T > 512` (`13.8x` vs Stock / `3.67x` vs `v5.0.4` on `T=515`).
  - **GPU 2D tilt CTF & `D10` sparse candidates**: Computes tilt-series 2D CTF with Grigorieff dose damping on GPU, enables `D10` GPU sparse coarse-to-fine candidate extraction, and extends `H7-S10` device residency to multi-image tilt stacks (`5.0x-9.7x` `Refine3D`, `8.8x` `Class3D K=6`, `14.5x` `InitialModel --grad`, `7.5x` asymmetric `C1` EMPIAR-10045).
  - **Z-plane compact 3D device back-projectors (`RELION_BP_COMPACT=1`, default ON)**: Cuts 3D device back-projector VRAM by `~33%` in Mode A with `CC = 1.0000000` parity (extended in `v5.0.7` to GPU `--skip_align` and 3D VDAM; stays dense for Mode B 3D pseudo-subtomograms).
  - **Note on `InitialModel`**: Non-MPI GPU VDAM M-step is automatically disabled for Mode A (`mydata.is_tomo`), keeping the CPU M-step paired with Neon's accelerated STA GPU E-step.
- **Mode B (legacy 3D pseudo-subtomograms, `--i` pointing to 3D `.mrc` stacks)**:
  - Enables `I93-P1-3D` active-voxel sphere compaction (~47.6% fewer zero voxels in 3D scoring) and `D10` sparse candidates (`4.01x` vs Stock, `CC = 0.9999999`).
- **STA Pool & Persistent NVMe Cache (`RELION_TOMO_IO_OPT=1`, default ON)**:
  - Parallel `.mrcs` whole-stack prefetching + RAM-budgeted depth-2 async MPI pool pipeline.
  - When `RELION_LOCAL_CACHE_DIR` is set on NFS/NAS systems, Neon caches **both `.mrcs` (Mode A) and `.mrc` (Mode B)** read-only stacks on local NVMe and elides redundant per-file `fdatasync` on disposable cache blobs while stamping the Linux kernel `boot_id` into cache metadata so un-fsynced entries invalidate automatically after a reboot or power loss (set `RELION_LOCAL_CACHE_FSYNC=1` to fsync cache blobs and persist entries across reboots). Passing `--scratch_dir` or `--preread_images` automatically disables `RELION_LOCAL_CACHE_DIR` to avoid double-copying.
- **Blush Regularisation**: `--blush` (and `--blush_model v1.0|amy-v1.0`) works natively in STA `Class3D` and `Refine3D` via Neon's persistent `/dev/shm` Blush daemon (`FP32` default; opt-in `RELION_BLUSH_PRECISION=auto` uses `bf16` on Blackwell only).
- **SPA-only opt-in flags**: `--dynamic_automask`, `--focused_mask`, `--auto_scratch`, and Class3D PPS/early-stopping are SPA-only and are not shown in `relion --tomo`.

**CLI Examples (Mode A `InitialModel` 1-GPU & `Refine3D` 2-GPU MPI):**
```bash
# STA InitialModel (non-MPI; use comma for multi-GPU, e.g. --gpu "0,1")
relion_refine \
  --ios Extract/job009/optimisation_set.star --o InitialModel/job010/run \
  --grad --denovo_3dref --K 1 --sym C6 --iter 100 \
  --particle_diameter 230 --pad 1 --j 12 --pool 30 --gpu "0"

# STA Refine3D (MPI: 1 leader + 2 GPU workers; use colon for multi-GPU --gpu "0:1")
mpirun --bind-to none -np 3 relion_refine_mpi \
  --ios Extract/job009/optimisation_set.star --o Refine3D/job012/run \
  --auto_refine --split_random_halves --ref InitialModel/job010/initial_model.mrc \
  --ini_high 40 --sym C6 --particle_diameter 230 --pad 2 \
  --j 12 --pool 30 --gpu "0:1" --dont_combine_weights_via_disc
```
*(Live self-checks: `RELION_TOMO_REFINE_OPT=2`, `RELION_TOMO_IO_OPT=2`, `RELION_BP_COMPACT=2`.)*

---

### Step 12: Tomo CTF Refinement (`relion_tomo_refine_ctf[_mpi]`)

**What changed for you vs Stock 5.1.1:**
- **Opt-in double-precision (FP64) GPU engine (`--gpu`)**: Runs `Prediction::OwnHalf`-isolated GPU patch extraction, batched 2D cuFFT, FP64 phase shift, 3D projection, and FP64 defocus / scale / even & odd aberration accumulation (`5.98x-15.11x` 2-GPU MPI across 5 workstations; matching `3.86866 A` downstream Stock `relion_postprocess` resolution on EMPIAR-10164).
- **Upstream bug fixes (ON by default)**: Fixes Stock's swapped `x`/`y` loop bounds in `--do_scale` (`updateScale`) and `MultiLambertFit` ice-thickness gradient errors (Section 5).
- **CLI flag note**: Use `--per_tomogram_scale` on the CLI if refining one scale factor per tomogram (with `--do_scale`; omit both `--per_frame_scale` and `--per_tomogram_scale` for the default global Lambert ice-thickness fit). The Tomo GUI emits `--per_tomogram_scale`, and `relion_tomo_refine_ctf` also accepts `--per_tomo_scale` as a compatibility alias for legacy command strings.

**FLTK Tomo GUI (`relion --tomo` -> `CTF refinement`):**
- Open the **`Neon`** tab, enable **`Use GPU acceleration (Neon)?`** (`use_gpu`), and set **`Which GPUs to use`** (`gpu_ids`, e.g., `0:1`).

**CLI Example (2-GPU MPI: defocus + scale + even/odd aberrations):**
```bash
mpirun --bind-to none -np 2 relion_tomo_refine_ctf_mpi \
  --i Reconstruct/job013/optimisation_set.star --o CtfRefine/job014/ \
  --ref1 Reconstruct/job013/half1.mrc --ref2 Reconstruct/job013/half2.mrc \
  --mask MaskCreate/job011/mask.mrc --fsc PostProcess/job013/postprocess.star \
  --b 512 --do_defocus --d0 -3000 --d1 3000 --ds 100 --do_reg_defocus --lambda 0.1 \
  --do_scale --do_even_aberrations --ne 4 --do_odd_aberrations --no 3 \
  --j 12 --gpu "0:1"
```
*(Live GPU-vs-CPU self-check: `RELION_TOMO_CTF_GPU=2`. Reproduce Stock 5.1.1 bugs on CPU: `RELION_TOMO_STOCK_BUG_COMPAT=1`.)*

---

### Step 13: Tomo Bayesian Polishing / Frame & Tilt Alignment (`relion_tomo_align[_mpi]`)

**What changed for you vs Stock 5.1.1:**
- **Opt-in double-precision (FP64) GPU Phase A + Phase B engine (`--gpu`)**:
  - **Phase A**: `OwnHalf`-isolated GPU cropped cross-correlation volume computation (`computeCroppedCCs`).
  - **Phase B**: GPU-resident FP64 `ModularAlignment` L-BFGS objective & gradient evaluation (`No2D`, `Linear2D`, `Spline2D` deformation models) plus FP64 cuBLAS `DGEMM` Gaussian-process motion solver.
  - Measured **`28.6x-42.7x`** 2-GPU MPI speedup across 4 workstations (`157.7 min -> 3.7 min` on `2x RTX 4090`, plus `9.1 min` on a 4-core legacy workstation where CPU exceeds `10 h`), with matching `3.6507 A` downstream Stock `relion_postprocess` resolution on EMPIAR-10164.
- **Upstream bug fixes (ON by default)**: Fixes `--pad > 1` CC objective scaling, swapped `Spline2D` deformation twist derivatives, and wrong slice index when clearing invisible particles under partial frame ranges (Section 5).

**FLTK Tomo GUI (`relion --tomo` -> `Bayesian polishing`):**
- Open the **`Neon`** tab, enable **`Use GPU acceleration (Neon)?`** (`use_gpu`), and set **`Which GPUs to use`** (`gpu_ids`, e.g., `0:1`).

**CLI Example (2-GPU MPI tilt + per-particle 3D motion polishing):**
```bash
mpirun --bind-to none -np 2 relion_tomo_align_mpi \
  --i CtfRefine/job014/optimisation_set.star --o Polish/job015/ \
  --ref1 Reconstruct/job013/half1.mrc --ref2 Reconstruct/job013/half2.mrc \
  --mask MaskCreate/job011/mask.mrc --fsc PostProcess/job013/postprocess.star \
  --b 512 --r 5 --motion --s_vel 0.2 --s_div 5000 \
  --j 12 --gpu "0:1"
```
*(Live GPU-vs-CPU self-check: `RELION_TOMO_ALIGN_GPU=2`. Reproduce Stock 5.1.1 bugs on CPU: `RELION_TOMO_STOCK_BUG_COMPAT=1`.)*

---

### Step 14: STA Mask Creation, Post-Processing & Local Resolution (`--gpu`)

All three shared 3D map utilities work directly on STA maps/half-maps with **opt-in double-precision (FP64) GPU engines**. In `relion --tomo`, **Mask creation** and **Post-processing** expose GPU controls in a **`Neon`** tab, while **Local resolution** places its GPU checkbox directly inside the **`Relion`** tab:

```bash
# MaskCreate on GPU (FP64; 69x on 360^3)
relion_mask_create --i Reconstruct/job013/merged.mrc --o MaskCreate/job016/mask.mrc \
  --lowpass 15 --ini_threshold 0.005 --extend_inimask 3 --width_soft_edge 6 --gpu 0

# PostProcess on GPU (FP64; matches Stock relion_postprocess FSC on tested maps)
relion_postprocess --i Reconstruct/job013/half1.mrc --i2 Reconstruct/job013/half2.mrc \
  --mask MaskCreate/job016/mask.mrc --o PostProcess/job017/postprocess \
  --angpix 1.35 --auto_bfac --gpu 0

# LocalRes on 2-GPU MPI (FP64; 121.2x on EMPIAR-10164 192px, CC=1.0000000)
mpirun --bind-to none -np 2 relion_postprocess_mpi --locres \
  --i Reconstruct/job013/half1.mrc --i2 Reconstruct/job013/half2.mrc \
  --mask MaskCreate/job016/mask.mrc --o LocalRes/job018/relion \
  --angpix 1.35 --adhoc_bfac -60 --gpu "0:1"
```

---

## 4. FLTK Tomo GUI (`relion --tomo`) & Stock 5.1.1 `job.star` Compatibility

Launch the Tomo GUI with `relion --tomo` (`LC_NUMERIC=C` is enforced automatically by Neon's GUI startup).

- **New GPU controls in `relion --tomo`**: Dedicated **`Neon`** tabs on all 5 Jaz STA jobs (**Reconstruct tomograms**, **Extract subtomos**, **Reconstruct particle**, **CTF refinement**, **Bayesian polishing**) plus **Mask creation**, **Post-processing**, and **Motion correction** (`own MotionCorr GPU`); GPU checkbox in the **`Relion`** tab for **Local resolution**; and multi-GPU `0:1` / `0,1` support in **Denoise tomograms** for prediction.
- **Global Storage & Cache menu (`Neon -> Storage and Cache`)**: Configures and propagates `RELION_LOCAL_CACHE_DIR`, `RELION_MOVIE_PREFETCH`, and `RELION_LOCAL_STAGE_OUT` automatically into submitted Tomo and SPA jobs.
- **`38/38` Stock RELION 5.1.1 `job.star` compatibility**: Neon automatically omits Neon-only options from `job.star` whenever they remain at their Stock-equivalent default values (e.g., `use_gpu = No`). All `16/16` Tomo-mode (`10` dedicated `PROC_TOMO_*` + `6` shared `is_tomo=true`) and `22/22` SPA tested default `job.star` files open in untouched Stock RELION 5.1.1 with **0 warnings**.

---

## 5. Plain-Language Guide to the 6 Upstream Stock 5.1.1 Cryo-ET Math Bug Fixes

During the `v5.0.5` audit, 6 Category B mathematical/indexing bugs were found in upstream Stock RELION 5.1.1's `src/jaz/tomography/` code. All 6 are **fixed ON by default** (`RELION_TOMO_STOCK_BUG_COMPAT=0`).

Set `RELION_TOMO_STOCK_BUG_COMPAT=1` **only** if you want to reproduce untouched Stock RELION 5.1.1 outputs bug-for-bug for auditing. Note that `RELION_TOMO_STOCK_BUG_COMPAT=1` is independent of `RELION_STOCK_PARITY=1` and automatically forces CPU fallback in `relion_tomo_refine_ctf` and `relion_tomo_align`.

| # | Upstream File / Stage | What Was Wrong in Stock RELION 5.1.1 | Practical Impact of Neon's Fix |
|---|---|---|---|
| 1 | `ctf_refinement.cpp` (`relion_tomo_refine_ctf`) | Swapped `x`/`y` half-Fourier loop limits in `--do_scale` (`updateScale`), causing out-of-bounds reads and skipped rows; `MultiLambertFit` omitted `fractional_dose[t]` in `da`, used signed `cos_f` instead of `\|cos_f\|`, and kept accumulating `dkappa` at its lower clamp. | Accurate per-frame contrast scaling and numerically consistent ice-thickness / luminance fitting without OOM/OOB reads. |
| 2 | `modular_alignment.h` (`relion_tomo_align`) | Multiplied the entire `(dCC/dx, dCC/dy, CC)` vector by `--pad`, inflating the objective value `CC` by `pad` relative to regularization penalties whenever `--pad > 1`. | Correct objective-to-regularization balance at any `--pad` value. |
| 3 | `spline_2D_deformation_model.h` (`relion_tomo_align`) | Swapped `vx[2]` and `vx[3]` cubic Hermite twist derivatives on two of the four spline cell corners. | Analytical L-BFGS gradient matches finite differences to machine precision when fitting `--deformation --def_model spline`. |
| 4 | `prediction.cpp` (`relion_tomo_align`) | Zeroed raw tilt index `f` instead of active frame-sequence index `ft` when a particle fell outside a tilt image. | Safe partial frame-range alignment (`--min_frame`/`--max_frame`) without corrupting valid cross-correlation slices. |
| 5 | `reference_map.cpp` (Jaz reference maps) | `presharpen()` divided by `sinc(rval) + 0.02` for `0 < rval < 1` but skipped `rval == 0`, leaving a 2% discontinuity at the center voxel. | Smooth, continuous real-space pre-sharpening across the volume center. |
| 6 | `stack_helper.cpp` (Jaz stack helper) | `FourierTransformStack_fast()` ignored its `FFT::Normalization` parameter and hardcoded `FFT::Both`. | Callers receive the FFT normalization they requested. |

*(On EMPIAR-10164 `job027` CtfRefine and `job030` Align/Polish, untouched Stock RELION 5.1.1 `relion_postprocess` produced identical downstream resolution (`3.86866 A` and `3.6507 A`) across Stock CPU, `RELION_TOMO_STOCK_BUG_COMPAT=1`, and default `COMPAT=0`.)*

---

## 6. STA Runtime Toggles & Self-Check Summary

Setting **`RELION_STOCK_PARITY=1`** disables all Neon fast paths below (forcing `0`), except `RELION_TOMO_STOCK_BUG_COMPAT` which is controlled independently.

| Environment Variable | Default | Mode `0` / `1` / `2` |
|---|---|---|
| `RELION_TOMO_CPU_OPT` | `1` | Jaz CPU/FFTW/OpenMP/MPI work-stealing optimizations (`2` = live self-check). |
| `RELION_TOMO_REFINE_OPT` | `1` | STA `relion_refine[_mpi]` Mode A & Mode B GPU scoring/backprojection (`2` = live self-check). |
| `RELION_TOMO_IO_OPT` | `1` | Parallel `.mrcs` pool prefetch, depth-2 async MPI pool, `.mrc` NVMe cache & `fdatasync` elision (`2` = live self-check). |
| `RELION_BP_COMPACT` | `1` | Z-plane compact 3D device back-projectors for Mode A (`2` = dense-vs-compact + zero-padding self-check). |
| `RELION_TOMO_RECON_TOMO_GPU` | `1` (with `--gpu`) | `relion_tomo_reconstruct_tomogram --gpu` WBP & Fourier CUDA (`2` = live GPU-vs-CPU self-check). |
| `RELION_TOMO_SUBTOMO_GPU` | `1` (with `--gpu`) | `relion_tomo_subtomo --gpu` `--stack2d` & 3D pseudo-subtomo CUDA (`2` = live self-check). |
| `RELION_TOMO_RECON_PART_GPU` | `1` (with `--gpu`) | `relion_tomo_reconstruct_particle --gpu` FP64 CUDA (`2` = live GPU-vs-CPU self-check). |
| `RELION_TOMO_RECON_PART_PLANE` | `1` | `0` = gather kernel, `1` = auto plane-slab (`box >= 128`), `2` = always plane-slab (**not** self-check). |
| `RELION_TOMO_CTF_GPU` | `1` (with `--gpu`) | `relion_tomo_refine_ctf --gpu` FP64 `OwnHalf` CUDA (`2` = live GPU-vs-CPU self-check). |
| `RELION_TOMO_ALIGN_GPU` | `1` (with `--gpu`) | `relion_tomo_align --gpu` FP64 Phase A + Phase B CUDA (`2` = live GPU-vs-CPU self-check). |
| `RELION_TOMO_RECON_PART_EXTRACT_OPT` | `1` | Coalesced 2D-LUT extraction, single-half Z-slab & Rank-0 cuFFT reuse in `reconstruct_particle` (`2` = live self-check). |
| `RELION_TOMO_ASYNC_BACKUP` | `1` | Asynchronous per-tomogram backup writes in `reconstruct_particle` (`0`/`1` boolean toggle). |
| `RELION_TOMO_CTF_CACHE` | `1` | Per-tomogram VRAM Fourier slice cache in `refine_ctf --gpu` (`2` = live self-check). |
| `RELION_TOMO_MPI_BALANCE` | `1` | LPT sorting + intra-node SHM dynamic MPI work-stealing across all 5 Jaz STA binaries (`2` = live self-check). |
| `RELION_TOMO_ALIGN_GPU_OPT` | `1` | Zero-spill template-specialized Phase B kernel & deterministic OpenMP reduction (`2` = live self-check). |
| `RELION_TOMO_RECON_TOMO_OPT` | `1` | GPU 2D tilt resampling & persistent cuFFT sessions in `reconstruct_tomogram` (`2` = live self-check). |
| `RELION_TOMO_ASYNC_IO` | `1` | Overlapped asynchronous tomogram disk I/O in `reconstruct_tomogram` & `subtomo` (`0`/`1` boolean toggle). |
| `RELION_TOMO_SUBTOMO_OPT` | `1` | Persistent MPI GPU runner/writer, separable 1D LUTs & dynamic CPU extraction in `subtomo` (`2` = live self-check). |
| `RELION_CPU_SKIP_ALIGN_FUSED` / `_BP` / `_PREP` | `1` | Runtime **AVX-512 / AVX2+FMA / scalar** CPU-only `--skip_align` for Mode A & Mode B (`RELION_CPU_SIMD=auto\|avx512\|avx2\|scalar`). |
| `RELION_TOMO_STOCK_BUG_COMPAT` | `0` | `0` = 6 upstream Stock 5.1.1 cryo-ET bug fixes ON; `1` = reproduce Stock bugs (forces CPU in `refine_ctf`/`align`). |
| `RELION_LOCAL_CACHE_FSYNC` | `0` (with `TOMO_IO_OPT=1`) | Set `1` to force per-file `fdatasync` and persist cached blobs across reboots (when `0`, `boot_id` invalidation automatically discards un-fsynced entries after reboot). |
