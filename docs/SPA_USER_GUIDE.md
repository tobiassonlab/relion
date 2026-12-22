# Single-Particle Analysis (SPA) User Guide

> **Navigation:** [README](../README.md) | [Cryo-ET / STA User Guide](STA_USER_GUIDE.md) | [Opt-In Algorithms](OPT_IN_ALGORITHMS.md) | [Benchmarks](BENCHMARKS.md) | [Storage & SLURM Cache](STORAGE_AND_SLURM_CACHE.md) | [Technical Overview](TECHNICAL_OVERVIEW.md)

This guide is a practical, job-by-job reference for running **single-particle cryo-EM (SPA)** with **RELION-5 Neon `v5.0.8`**. It covers every newly added `--gpu` and `--j` flag, exact GPU syntax (non-MPI vs MPI), GUI tabs and controls, out-of-process Warp/WarpTools integration (`relion_warp`), user-relevant behavioral changes vs Stock RELION 5.1.1, opt-in algorithmic extensions, and `RELION_*=0|1|2` self-check toggles.

---

## 1. Quick-Start Rules & Key Differences from Stock RELION 5.1.1

### Recommended Shell Environment
```bash
unset LC_ALL
export LC_NUMERIC=C                   # Prevents locale comma-decimal STAR corruption (e.g. sv_SE, de_DE)
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # Matches --gpu IDs to nvidia-smi ordering on mixed-GPU hosts
# Optional: persistent local NVMe cache for remote NFS/NAS projects (survives Select/Class2D/Class3D)
export RELION_LOCAL_CACHE_DIR=/local_nvme/relion_cache
```

### Five Global Changes Every SPA User Should Know
1. **No manual `--free_gpu_memory` tuning needed**: RELION-5 Neon replaces Stock's greedy upfront VRAM pre-allocation with a 3-tier dynamic grow-on-demand VRAM slab pool plus cross-process PCI-bus memory coordination. Jobs run cleanly on `11-24 GiB` GPUs (up to `512^3 + Blush`) with zero `--free_gpu_memory` flags. (`--free_gpu_memory <MB>` is still accepted as an optional hard reserve; revert to Stock static pre-allocation via `RELION_STATIC_GPU_ALLOC=1`.)
2. **Opt-in `--gpu` on 10 newly GPU-accelerated SPA utilities**: Omitting `--gpu` on `MotionCorr (--use_own)`, `Extract`, `CtfRefine`, `Polish`, `Subtract`, `Reconstruct`, `ExternalReconstruct`, `MaskCreate`, `PostProcess`, or `LocalRes` executes **zero CUDA calls** (CPU jobs never touch GPUs).
3. **Hybrid MPI + OpenMP (`--bind-to none`)**: `relion_refine_mpi` automatically detects OpenMPI's default 1-core rank binding and widens CPU affinity to the cgroup cpuset (respecting `SLURM_CPUS_PER_TASK`; opt out with `RELION_BB6_AFFINITY=0`). For other MPI binaries (`MotionCorr`, `CtfFind`, `AutoPick`, `Extract`, `CtfRefine`, `Polish`, `Subtract`, `Reconstruct`, `LocalRes`), pass `mpirun --bind-to none`.
4. **Slow-storage (NFS / NAS) acceleration (ON by default)**: `RELION_LOCAL_CACHE_DIR` activates source-mirrored persistent NVMe caching across `Select`/`Class2D`/`Class3D`, while `RELION_ASYNC_3D_WRITE`, `RELION_LOCAL_STAGE_OUT`, `RELION_MOVIE_PREFETCH`, and `RELION_IO_NFS_OPT` accelerate checkpoints, output stacks, movies, and sparse NFS reads automatically. See [`docs/STORAGE_AND_SLURM_CACHE.md`](STORAGE_AND_SLURM_CACHE.md).
5. **Verified Stock RELION 5.1.1 default `job.star` compatibility**: Neon omits Neon-only options from `job.star` whenever they remain at their Stock-equivalent defaults (`38/38` tested job types, `22/22` SPA + `16/16` Tomo-mode, open with 0 warnings in Stock 5.1.1).

### GPU Flag Syntax Quick Reference

| Program Family | Single GPU | Multi-GPU (Non-MPI) | Multi-GPU (MPI) | Auto-Assign All GPUs |
|---|---|---|---|---|
| **`relion_refine[_mpi]`** (`Class2D`, `InitialModel`, `Class3D`, `Refine3D`, `MultiBody`) | `--gpu 0` | **Comma:** `--gpu 0,1` (e.g. 2-GPU `Class2D` VDAM) | **Colon:** `--gpu 0:1` (1 GPU per worker rank) | `--gpu ""` |
| **Newly GPU-enabled SPA utilities** (`MotionCorr --use_own`, `Extract`, `CtfRefine`, `Polish`, `Subtract`, `Reconstruct`, `ExternalReconstruct`, `MaskCreate`, `PostProcess`, `LocalRes`) | `--gpu 0` | `--gpu 0` (non-MPI `LocalRes` supports multi-GPU `--gpu 0:1` / `0,1`; non-MPI `Subtract` uses multi-GPU only for initial reference 3D FFTs) | `--gpu 0:1` or `--gpu 0,1` (rank `r % N`) | `--gpu ""` or bare `--gpu` |
| **AutoPick (`relion_autopick[_mpi]`)** | `--gpu 0` | Topaz extract: `--gpu 0,1` or `--gpu 0:1`; Template: `--gpu 0` (use `_mpi` for multi-GPU); **LoG is CPU-only** | `--gpu 0:1` | `--gpu ""` |

---

## 2. Master At-a-Glance SPA Pipeline Table

| Job | Binary | GPU Flag (New vs Stock) | New `--j` / Core Flags | Key User-Relevant Changes vs Stock RELION 5.1.1 | GUI Location |
|---|---|---|---|---|---|
| **MotionCorr** | `relion_run_motioncorr[_mpi]`, `relion_warp` | **New opt-in** `--use_own --gpu` (UCSF MotionCor2 unchanged); opt-in Warp GPU backend | `--free_gpu_memory`; `relion_warp motion-ctf\|preprocess` | Dual-stream pinned GPU RELION-own motioncorr (`15.3x` 2-GPU on Beta-Gal); `--even_odd_split` + `--float16` supported; opt-in Warp modular & Single-Pass preprocessing (`v5.0.8`). | `Neon` tab (`do_own_motioncor_gpu` / Warp) |
| **CtfFind** | `relion_run_ctffind[_mpi]`, `relion_warp` | CPU-only (CTFFIND5); GPU opt-in for Warp `fs_ctf` | **New `--j`**, `--is_ctffind5`, `--tilt_search`, `--do_thickness`; Warp reuse & `--mask_ctf` | Native CTFFIND 5.0.2 auto-discovery & persistent `--batch-stdin` pool (`9.2x-13.1x`); Warp CTF reuse & soft-feathered contaminant-masked CTF (`v5.0.8`). | `Running` (`--j`), `CTFFIND-5.0` & `Neon` tabs |
| **AutoPick** | `relion_autopick[_mpi]`, `relion_warp` | Template, Topaz & BoxNet `--gpu` (LoG CPU-only) | **New `--j`**, `--topaz_workers`, `--free_gpu_memory`; `relion_warp boxnet\|mask-filter` | Persistent AF_UNIX Topaz daemon (`8.5x-11.1x`, `5-8x` lower VRAM); OpenMP LoG (`3.8x-5.6x`); Dual BoxNet3/BoxNet2 sweeps & universal Warp contaminant mask filter (`v5.0.8`). | `Running` (`--j`), `Neon` tab |
| **Extract** | `relion_preprocess[_mpi]`, `relion_warp` | **New opt-in** `--gpu` (FP64 or Warp movie-level) | **New `--j`**, `--free_gpu_memory`; `relion_warp extract --source movie\|micrograph` | FP64 GPU extraction (`4.2x-4.8x`) for `--scale`/`--phase_flip`/`--premultiply_ctf`; opt-in Warp movie-level or micrograph extraction (`v5.0.8`). | `Running` (`--j`), `Neon` tab |
| **Select / JoinStar** | `relion_star_handler`, `relion_class_ranker`, `relion_warp` | CPU-only | `relion_class_ranker --j`; `relion_warp mask-filter` | OpenMP parallel MRCS stats & feature extraction; `RELION_LOCAL_CACHE` / `RELION_IO_NFS_OPT` aware; optional Warp contaminant mask filter (`v5.0.8`). | Standard & `Neon` tabs |
| **Class2D (VDAM & EM)** | `relion_refine[_mpi]` | Standard `--gpu` (`0,1` for 2-GPU VDAM; `0:1` for EM MPI) | `--auto_scratch` | Default-ON batched 2D GPU engine (`A2-2D`/`D10-2D`/`E1-2D`/`BP8-2D`) + GPU-resident VDAM M-step (`13.9x` VDAM, `5.8x` EM); 2-GPU VDAM beats 1-GPU across all hosts. | `Compute` (`do_auto_scratch`) |
| **InitialModel** | `relion_refine` + `relion_align_symmetry` | Standard `--gpu` (`align_symmetry` CPU) | `--auto_scratch`; `align_symmetry --j` | Resilient 3D VDAM batching + GPU M-step (`5.4x-16.3x`); fixes upstream `align_symmetry` psi-step bug. | `Compute` (`do_auto_scratch`); auto `--j` |
| **Class3D** | `relion_refine[_mpi]` | Standard `--gpu` (incl. full-GPU `--skip_align`) or CPU-only AVX-512/AVX2 `--skip_align` | `--auto_scratch`, `--per_particle_scale*`, `--focused_mask`, `--class3d_early_stop_*` | Default-ON batched 3D E/M engine + compact back-projectors (incl. `--skip_align` & 3D VDAM) + CPU-only AVX-512/AVX2 `--skip_align` (`1.41x`, `CC=1.0`) + parallel Blush daemon (`8.3x-13.8x`). | `Compute` + `Neon` tab |
| **Refine3D** | `relion_refine[_mpi]` (or `relion_refine_pps_exp[_mpi]`) | Standard `--gpu` (auto-inherits `SIDESPLITTER_GPU`) | `--auto_scratch`, `--per_particle_scale*`, `--dynamic_automask*`, `--focused_mask*` | Default-ON batched 3D E-step, FP64 GPU M-step + slab/pencil (`512^3`/`1083^3`), compact back-projectors, `/dev/shm` Blush daemon (`10.5x` Std, `14.6x` Blush FP32). | `Compute` + `Neon` tab |
| **MultiBody & flex_analyse** | `relion_refine[_mpi]`, `relion_flex_analyse` | Standard `--gpu` (`flex_analyse` CPU OpenMP) | `--auto_scratch` | Zero-copy GPU overlap projectors + pipelined M-step (`9.97x` vs Stock, `1.78x-2.36x` vs `v5.0.4`); compact body masks (`-97.5%` mask RAM / `-39%` total HWM) & compact back-projectors (`-2.0/-2.1 GiB/GPU`). | `Compute` (`do_auto_scratch`) |
| **CtfRefine** | `relion_ctf_refine[_mpi]` | **New opt-in** `--gpu` (FP64) | `--scratch_dir`, `--write_temp_files`, `--reg_defocus_sigma`, `--reg_defocus_plane`, `--reg_defocus_use_tilt_prior` | FP64 GPU CTF refinement (`6.0x-6.7x`); RAM-mode MPI reduction (avoids per-micrograph temp files); opt-in spatially regularized defocus (`3.8x-6.7x` GPU). | `Neon` tab |
| **Bayesian Polishing** | `relion_motion_refine[_mpi]` | **New opt-in** `--gpu` (FP64 default; opt-in FP32) | `--mg_workers`, `--mg_bind`, `--cc_crop_radius`, `--recomb_workers` | Multi-core CPU engine default (`14.6x` apply, `6.7x` train; native LZW/DEFLATE TIFF support); 2-GPU FP64 async pipeline (`14.6x`, beats CPU on 4/5 hosts). | `Neon` tab |
| **Subtract** | `relion_particle_subtract[_mpi]` | **New opt-in** `--gpu` (FP64, multi-GPU standalone & MPI) | **New `--j`**, `--free_gpu_memory` | 3-stream FP64 GPU projection/subtraction (`70.2x` 2-GPU vs 8T CPU); local-staged NFS flush; stack-aligned MPI balancing. | `Running` (`--j`), `Neon` tab |
| **Reconstruct (CLI)** | `relion_reconstruct[_mpi]`, `relion_external_reconstruct` | **New opt-in** `--gpu` (FP64) | **New `--j`**, `--free_gpu_memory` | FP64 GPU backprojection + 3D cuFFT (`33.4x` at `360^3`) + 100% GPU Z-slab 2D->3D backprojection (`1083^3 --pad 3` down to 11 GiB, `r=1.0`). | CLI only |
| **MaskCreate** | `relion_mask_create` | **New opt-in** `--gpu` (FP64) | `--free_gpu_memory` | FP64 GPU low-pass + 3D morphology/distance transform (`69.0x` on `360^3`). | `Neon` tab |
| **PostProcess** | `relion_postprocess` | **New opt-in** `--gpu` (FP64) | **New `--j`**, `--free_gpu_memory`, **`--auto_mask`** | FP64 GPU FSC/sharpening (`4.6x-6.3x`); opt-in automated solvent masking (`postprocess_automask.mrc`), post-hoc spIsoNet, and 3DFSC/SCF\* diagnostics. | `Running` (`--j`), `Neon` tab |
| **LocalRes** | `relion_postprocess[_mpi] --locres` | **New opt-in** `--gpu` (FP64; non-MPI supports multi-GPU) | **New `--j`**, `--free_gpu_memory` | Batched `M=16` FP64 pruned-pencil GPU local resolution (`115.3x` on `360^3`, `0` OOMs across 11-24 GiB GPUs). | `Running` (`--j`), `Relion` tab |

---

## 3. Job-by-Job Reference

### 3.1 Motion Correction (`relion_run_motioncorr[_mpi]` & `relion_warp`)

**What changed vs Stock 5.1.1:**
- **Opt-in GPU acceleration for RELION's own implementation (`--use_own --gpu`)**: Runs patch alignment, dose weighting, and summing on NVIDIA GPUs (`6.6x-8.2x` vs CPU on EMPIAR-10204 K2 movies), supporting `--even_odd_split` + `--float16` and fixing an upstream `--no_early_binning --save_noDW` bug. Omitting `--gpu` stays strictly on CPU (zero CUDA calls). UCSF MotionCor2 (`--use_motioncor2`) continues using its own `--gpu` option unchanged.
- **1-movie NFS prefetch (`RELION_MOVIE_PREFETCH=1`, default ON)**: Pre-reads the next `.eer`/`.tif` movie while processing the current one (`RELION_NO_MOVIE_PREFETCH=1` or `RELION_MOVIE_PREFETCH=0` disables; `=2` live self-checks).
- **Out-of-process Warp backend (`v5.0.8`, `Neon` tab -> `Use Warp backend (out-of-process)?`)**: Runs either modular **Motion and CTF** (`relion_warp motion-ctf`) or **Single-Pass Motion CTF Pick Extract** (`relion_warp preprocess`, loading each raw movie once for motion correction, CTF fitting, Dual BoxNet3/BoxNet2 picking with simultaneous multi-setting sweeps, and optional movie-level extraction). Emits full RELION-5 `data_optics` `corrected_micrographs.star`, per-movie `Movies/<stem>.star` global shift tables ready directly for RELION Bayesian Polishing, and `micrographs_ctf.star`, with internal Warp XML metadata isolated inside `warp_meta/`.

**GUI**: Open the **`Neon`** tab -> choose either **`Accelerate own MotionCorr on GPU (Neon)?`** (`do_own_motioncor_gpu`) or **`Use Warp backend (out-of-process)?`** (`do_neon_warp`).

**CLI Example (Single-round Warp preprocess with simultaneous 6-preset BoxNet3 sweep + movie extraction):**
```bash
relion_warp preprocess \
  --i Import/job001/movies.star --o MotionCorr/job002/ \
  --dose_per_frame 1.277 --gainref Movies/gain.mrc --m_grid 5x5x24 --c_grid 2x2 \
  --picker boxnet3 --diameter 180 --presets "t=0.3,0.5,0.7;d=180;m=0,20" \
  --do_extract --extract_source movie --box_size 256 --angpix_out 1.244531 --gpu "0,1"
```

**CLI Example (2-GPU MPI with RELION's own GPU engine):**
```bash
mpirun --bind-to none -np 2 relion_run_motioncorr_mpi \
  --i Import/job001/movies.star --o MotionCorr/job002/ \
  --use_own --gpu "0:1" --j 12 \
  --patch_x 5 --patch_y 5 --bfactor 150 --dose_weighting --dose_per_frame 1.277
```
*(Disable GPU motioncorr via `RELION_NO_GPU_MOTIONCORR=1`.)*

---

### 3.2 CTF Estimation (`relion_run_ctffind[_mpi]`)

**What changed vs Stock 5.1.1:**
- **Native CTFFIND 5.0.2 integration & `--j` parallel batch pool**: Automatically finds `ctffind5_neon` / `ctffind5`, probes version banners once (maintaining full CTFFIND 4.1.x compatibility), stages inputs in `/dev/shm`, and dispatches micrographs across a persistent `--batch-stdin` worker pool (`9.2x-13.1x` vs 1T Stock).
- **New CLI flags**: `--j <N>` (parallel workers), `--is_ctffind5`, `--tilt_search` (sample tilt estimation; incompatible with `--use_given_ps` and `--do_phaseshift`), and `--do_thickness` (ice thickness in Angstroms; incompatible with `--use_given_ps`) with sub-options `--thickness_1d 1`, `--thickness_2d 1`, `--thickness_res_min 30`, `--thickness_res_max 3`, `--thickness_rounded_square`, `--thickness_downweight`.

**GUI**: Set `Number of threads` in the **`Running`** tab (`--j`), optionally enable sample tilt / ice thickness in **`CTFFIND-5.0`**, or use the **`Neon`** tab (`v5.0.8`) to:
- **Reuse CTF from Warp MotionCorr (<1 s)** (`do_neon_warp_reuse`),
- **Run WarpTools `fs_ctf` on GPU** (`do_neon_warp_ctf`), or
- **Mask contaminants before CTF** (`do_neon_warp_mask_ctf`): generates or reuses Warp BoxNet contaminant masks (gold foil, carbon edges, crystalline ice), applies a soft cosine-feathered fill (`40 A` default) before fitting in either **CTFFIND 5.0.2/4** or **Warp CTF**, and automatically restores the untouched original micrograph paths in `micrographs_ctf.star` while preserving `.ctf` power spectra and `_ctffind4.log` files. For standalone masked micrographs (e.g., external CTF tools), use **`Neon -> Warp Tools -> Standalone Contaminant-Masked Micrographs...`** (`relion_warp mask-micrographs`).

**CLI Example (CTFFIND 5.0.2 with 12 batch workers + tilt & ice thickness):**
```bash
relion_run_ctffind \
  --i MotionCorr/job002/corrected_micrographs.star --o CtfFind/job003/ \
  --ctffind_exe ctffind5_neon --j 12 \
  --Box 512 --ResMin 30 --ResMax 5 --dFMin 5000 --dFMax 50000 --FStep 500 \
  --tilt_search --do_thickness
```
*(Env overrides: `RELION_CTFFIND_EXECUTABLE`, `RELION_CTFFIND_NO_BATCH=1`, `RELION_CTFFIND_NO_SHM=1`.)*

---

### 3.3 Auto-Picking (`relion_autopick[_mpi]`)

**What changed vs Stock 5.1.1:**
- **Persistent AF_UNIX Topaz v0.3.21 daemon (`--topaz_extract`)**: Eliminates Python/PyTorch cold starts (`8.5x-11.1x`), reduces VRAM by `5-8x` via `torch.inference_mode()`, supports single-rank multi-GPU sharding (`--gpu 0,1` or `0:1`), and runs strictly on CPU when `--gpu` is omitted. Opt out with `RELION_TOPAZ_NO_DAEMON=1`.
- **OpenMP `--j` threading**: Newly added `--j <N>` accelerates LoG picking (`3.8x-5.6x`), Topaz preprocessing, and logfile generation (also forwarded from the GUI `Running` tab). New `--topaz_workers <N>` tunes parallel Topaz training workers.
- **LoG note**: `--LoG` is strictly **CPU-only**; passing `--gpu` with `--LoG` exits with an error.
- **Warp Dual BoxNet3/BoxNet2 & Universal Contaminant Mask Filter (`v5.0.8`, `AutoPick` -> `Neon` tab & `Select` -> `Neon` tab)**: Pick directly with BoxNet3 (WarpTools), converted Windows Warp 1.0.9 BoxNet2 (ONNXRuntime-GPU), or **Both simultaneously** with multi-setting sweeps (`--presets "t=0.3,0.5,0.7;d=180;m=0,20"`) on either Warp or native RELION micrographs, emitting standard `autopick.star` plus reusable `warp_masks.star`. Any Topaz, LoG, Template, or particle STAR file can also be filtered against Warp contaminant masks via `AutoPick -> Neon -> Filter picks with Warp masks?` or `Select -> Neon -> OR: filter by Warp contaminant masks?` (`relion_warp mask-filter`).
- **Warp Movie-Level vs Micrograph Extraction & Direct Polishing (`v5.0.8`)**: In `Extract -> Neon`, choose `Movie (Warp local motion and DW)` (`relion_warp extract --source movie`) or `Micrograph (fast GPU from averages)` (`--source micrograph`). Leave `Pre-flip CTF phases in 2x box?` disabled (default `No`) for standard RELION `Refine3D`/`CtfRefine`/`Polish` workflows (`--flip_phases` applies `sign(CTF)` and requires `--ctf_phase_flipped` in `relion_refine`). Any Warp `MotionCorr` job feeds directly into RELION **Bayesian Polishing** (`relion_motion_refine`) with zero forced re-extraction; external Windows Warp 1.0.9 or standalone Linux WarpTools folders can be imported directly via **`Neon -> Warp Tools -> Import External Warp Folder for Polishing...`** (`relion_warp import-polish`).

**CLI Example (Topaz daemon on 2 GPUs in a single process):**
```bash
relion_autopick --i CtfFind/job003/micrographs_ctf.star --odir AutoPick/job004/ \
  --pickname autopick --topaz_extract --particle_diameter 180 \
  --j 12 --gpu "0,1"
```

---

### 3.4 Particle Extraction (`relion_preprocess[_mpi]`)

**What changed vs Stock 5.1.1:**
- **Opt-in double-precision (FP64) GPU extraction (`--gpu`) + `--j` OpenMP threading**: Accelerates 2D FFT-heavy extraction (`--scale`, `--phase_flip`, or `--premultiply_ctf`, `4.2x-4.8x`) while keeping full-resolution non-FFT extraction, helical, or 3D subtomograms on CPU `--j` with zero CUDA calls.
- **Local-staged NFS output (`RELION_LOCAL_STAGE_OUT=1`, default ON)**: Stages output `.mrcs` locally before flushing atomically to NFS and ingesting into `RELION_LOCAL_CACHE_DIR`.

**GUI**: Set `Number of threads` in **`Running`** (`--j`), and enable GPU in the **`Neon`** tab (`use_gpu`, `gpu_ids`).

**CLI Example (2-GPU MPI scaled extraction):**
```bash
mpirun --bind-to none -np 2 relion_preprocess_mpi \
  --i CtfFind/job003/micrographs_ctf.star --coord_list AutoPick/job004/autopick.star \
  --part_dir Extract/job005/ --extract --extract_size 360 --scale 128 \
  --norm --bg_radius 48 --invert_contrast --j 12 --gpu "0:1"
```
*(Disable GPU extract via `RELION_NO_GPU_PREPROCESS=1`.)*

---

### 3.5 Subset Selection (`Select`) & `JoinStar`

`relion_star_handler` parallelizes MRCS stats across up to 8 I/O threads and uses `RELION_LOCAL_CACHE`, and `relion_class_ranker` adds `--j <N>` (default auto `min(omp_max_threads, 16)`) for faster feature extraction. No workflow or CLI changes are required.

---

### 3.6 2D Classification (`Class2D`: VDAM & EM) & `InitialModel`

**What changed vs Stock 5.1.1 (Default ON):**
- **Full batched 2D GPU engine (`A2-2D`, `D10-2D`, `E1-2D`, `BP8-2D`) + persistent FP64 GPU VDAM M-step**: Delivers `13.9x` on `Class2D` VDAM (`K=100`, 105k 80S particles: `25.0 min -> 1.8 min`) and `5.8x` on `Class2D` EM (`K=50`).
- **2-GPU `Class2D` VDAM scaling (`RELION_VDAM_MGPU_OPT=1`, default ON)**: Single-process `relion_refine --grad --gpu "0,1"` uses adaptive GPU scorer capping (`4/GPU` multi-GPU, `8` single-GPU), packed/P2P transfers, and recycling pool prefetching so 2-GPU VDAM consistently beats 1-GPU across all 2-GPU workstations (even without PCIe P2P).
- **`InitialModel` (3D VDAM) + `relion_align_symmetry`**: Resilient 3D gradient batching + GPU VDAM M-step (`5.4x-16.3x` branch-matched). `relion_align_symmetry` gains `--j <N>` OpenMP threading (auto-forwarded from GUI) and fixes an upstream Stock psi-step bug (`psi + k * search_step` instead of `search_range`; set `RELION_STOCK_PARITY=1` to reproduce Stock).
- **New `--auto_scratch` flag** (GUI `Compute` tab: `Auto-stage particles to local scratch (Neon)?`): Automatically stages particle stacks to `$RELION_AUTO_SCRATCH_ROOT` / `$TMPDIR` / `/tmp` when enough free space exists and cleans up on exit (mutually exclusive with `--scratch_dir` / `--reuse_scratch`).

**CLI Examples (2-GPU non-MPI `Class2D` VDAM & 1-GPU `InitialModel`):**
```bash
# Class2D VDAM on 2 GPUs (NOTE: non-MPI uses COMMA --gpu "0,1")
relion_refine \
  --i Extract/job005/particles.star --o Class2D/job006/run \
  --K 100 --grad --class_inactivity_threshold 0.1 --grad_write_iter 10 \
  --iter 200 --tau2_fudge 2 --particle_diameter 200 --ctf --pad 2 \
  --pool 30 --j 12 --gpu "0,1"

# InitialModel 3D VDAM on 1 GPU
relion_refine \
  --i Select/job007/particles.star --o InitialModel/job008/run \
  --denovo_3dref --grad --K 3 --sym C1 --iter 200 \
  --particle_diameter 200 --ctf --pad 1 --pool 30 --j 12 --gpu "0"
```

---

### 3.7 3D Classification (`Class3D`) & 3D Auto-Refine (`Refine3D`)

**What changed vs Stock 5.1.1 (Default ON, targeting matching Stock results):**
- **Full batched 3D GPU E-step + FP64 GPU M-step**: Combines `A2` global coarse GEMM, `E2` local prior-bucketing GEMM, `D8`/`D10` sparse candidates, `E1` batched fine scoring, `BP8`/`E3` backprojection, full-GPU `Class3D --skip_align`, small-L2 CTA swizzling (`RELION_SMALL_L2_OPT=1` for `4-6 MiB` L2 GPUs), FP64 GPU M-step + 2-stream slab/pencil fallback for `>VRAM` boxes (`512^3`/`1083^3`), and async 3D checkpoints (`RELION_ASYNC_3D_WRITE=1`).
- **Z-plane compact 3D device back-projectors (`RELION_BP_COMPACT=1`, default ON)**: Cuts 3D device back-projector VRAM by `~33%` with no measured speed penalty and `CC = 0.99999-1.0000000` parity; in `v5.0.7` extended to GPU `--skip_align` (with double-buffered chunks via `RELION_SKIP_ALIGN_DBUF=1`) and 3D VDAM.
- **CPU-only `Class3D --skip_align` 3-tier SIMD acceleration (`v5.0.7`, default ON)**: When running `--skip_align` without `--gpu`, Neon automatically dispatches runtime **AVX-512 -> AVX2+FMA -> scalar** fused multi-class scoring, striped lock-free backprojection, and RAM-aware multi-class M-step parallelism (`1.41x` on 80S `360^3`, E-step `2.7x`, `CC = 1.000000000000` vs Stock; override tier with `RELION_CPU_SIMD=auto|avx512|avx2|scalar`).
- **Persistent `/dev/shm` Blush daemon (`--blush`)**: Keeps PyTorch/CUDA hot across iterations in `FP32` (default, matching Stock) and submits `Class3D` classes in parallel across MPI ranks (`RELION_BLUSH_MPI_PARALLEL=1`). Opt-in `RELION_BLUSH_PRECISION=auto` runs a startup UNet microbenchmark so `bf16` is selected only where faster (Blackwell `sm_120`).
- **Automatic `SIDESPLITTER_GPU` inheritance**: When `--external_reconstruct` is used with `--gpu`, `relion_refine[_mpi]` automatically forwards `SIDESPLITTER_GPU` matching your active `--gpu` assignment (disable with `RELION_SIDESPLITTER_AUTO_GPU=0`, or set `SIDESPLITTER_GPU=none`).

**Opt-In Algorithmic Flags (OFF by default; full details in [`docs/OPT_IN_ALGORITHMS.md`](OPT_IN_ALGORITHMS.md)):**
- **Per-Particle Intensity Scaling**: `--per_particle_scale` (or `--per_particle_scale_consensus_init` recommended for `Class3D`), `--per_particle_scale_prior 4.0`, `--per_particle_scale_start_iter 2`, `--per_particle_scale_freeze_after_iter -1`, `--per_particle_scale_min 0.1`, `--per_particle_scale_max 4.0`, `--reset_per_particle_scale`. Experimental Deep Joint Pose+Scale uses binary `relion_refine_pps_exp[_mpi]` with `--pps_exp_coarse` / `--pps_exp_laplace`.
- **Conservative Dynamic Auto-Masking (`Refine3D`)**: `--dynamic_automask` (optional `--dynamic_automask_envelope <mask.mrc>`, `--dynamic_automask_min_res 12.0`, `--dynamic_automask_min_iter 3`, `--dynamic_automask_lowpass 15.0`, `--dynamic_automask_extend 6.0`, `--dynamic_automask_edge 12.0`). Per-iteration masks are written as `run_itNNN_dynamic_mask.mrc` and the final accepted mask is atomically updated to `run_dynamic_mask.mrc` and registered as a `Mask3D.mrc.relion` output node for direct downstream use in `PostProcess`, `CtfRefine`, and `Display:`.
- **True Focused Local Refinement & Classification (0 GB disk subtraction + COM pivot)**: `--focused_mask <mask.mrc>`, plus `--focused_subtract_ref_half1 <h1.mrc> --focused_subtract_ref_half2 <h2.mrc>` (Gold-Standard-pure in `Refine3D`) or `--focused_subtract_ref <ref.mrc>` (`Class3D`), optional `--no_focused_center_pivot`.
- **Class3D Early-Stopping**: `--class3d_early_stop_pct 2.0 --class3d_early_stop_min_iter 10 --class3d_early_stop_patience 3`.
- **GUI**: All opt-in controls live in the dedicated **`Neon`** tab of `Class3D` and `Refine3D` (SPA mode), with mutual-exclusion guards; `--auto_scratch` lives in the **`Compute`** tab.

**CLI Example (2-GPU MPI `Refine3D` with Blush):**
```bash
mpirun --bind-to none -np 3 relion_refine_mpi \
  --i Select/job007/particles.star --o Refine3D/job009/run \
  --auto_refine --split_random_halves --ref InitialModel/job008/initial_model.mrc \
  --ini_high 40 --sym C1 --particle_diameter 200 --ctf --pad 2 \
  --blush --pool 30 --j 12 --gpu "0:1" --dont_combine_weights_via_disc
```

---

### 3.8 Multi-Body Refinement (`MultiBody`) & `relion_flex_analyse`

**What changed vs Stock 5.1.1 (Default ON):**
- **Zero-copy Multi-Body GPU engine (`RELION_MULTIBODY_GPU_OPT=1`, `5.60x` vs Stock)**: Uploads overlap-masked other-body projectors directly to GPU, fuses subtraction + soft-mask + FP64 shifts, and enables `H7-S10`/`D10`/`I82`.
- **Compact body masks & early host `PPref` release (`RELION_MULTIBODY_HOST_MEM=1`, new in `v5.0.5`)**: Cuts body mask RAM by `-97.5%` (`3,204 -> 79 MiB` on 3-body `360^3`) and total 3-rank peak host HWM by `-39.0%` (`-10.53 GiB`), trading a `+14.7%` wall-time increase on our 3-body `360^3` test (`156.6 -> 179.6 s`). On workstations with abundant host RAM (`>= 256 GiB`), set `RELION_MULTIBODY_HOST_MEM=0` if you prefer faster wall time over host RAM savings.
- **Z-plane compact 3D device back-projectors (`RELION_BP_COMPACT=1`, new in `v5.0.5`)**: Saves `-2.01 / -2.10 GiB` VRAM per GPU on 3-body `360^3 --pad 2` (dropping below `20 GiB` cards with no measured speed penalty).
- **`relion_flex_analyse`**: OpenMP-parallelized body-masking & PCA weight loops (`2.31x` on 327k 4-body spliceosome).

**CLI Example (2-GPU MPI Multi-Body):**
```bash
mpirun --bind-to none -np 3 relion_refine_mpi \
  --continue Refine3D/job009/run_it025_optimiser.star --o MultiBody/job010/run \
  --multibody_masks bodies.star --reconstruct_subtracted_bodies \
  --oversampling 1 --healpix_order 4 --auto_local_healpix_order 4 \
  --offset_range 3 --offset_step 1.5 --pad 2 --pool 30 --j 12 --gpu "0:1" \
  --dont_combine_weights_via_disc
```

---

### 3.9 CTF Refinement (`relion_ctf_refine[_mpi]`)

**What changed vs Stock 5.1.1:**
- **Opt-in double-precision (FP64) GPU engine (`--gpu`)**: Accelerates reference FFT/slicing, diagnostics, 1D cost, and L-BFGS (`6.0x-6.7x` on full aberration + defocus refinement; `3.8x-6.7x` on regularized defocus). MPI uses deterministic LPT load balancing by particle count.
- **RAM-mode MPI reduction (default)**: Avoids flooding disk/NFS with per-micrograph temporary `.mrc`/`.star` files (pass `--write_temp_files`, `--only_do_unfinished`, or `RELION_CTF_WRITE_TEMP=1` if checkpointing individual micrographs is needed). Also accepts `--scratch_dir <dir>` to mirror staged particle stacks.
- **Opt-in Spatially Regularized Per-Particle Defocus**:
  - `--reg_defocus_sigma <A>` (soft Huber-IRLS 2D tilted ice-plane prior; `0` = auto from CTFFIND-5 ice thickness when `--reg_defocus_use_tilt_prior` is also passed, else `300 A`; recommended `200-400 A`), OR `--reg_defocus_plane` (strict 2D tilt-plane fit; mutually exclusive).
  - `--reg_defocus_min_particles <N>` (CLI default `6`, GUI default `5`) and `--reg_defocus_use_tilt_prior` (uses CTFFIND-5 micrograph tilt angle/axis).

**GUI**: Open the **`Neon`** tab for GPU acceleration (`use_gpu`, `gpu_ids`) and spatially regularized defocus controls.

**CLI Example (2-GPU MPI full aberration + soft tilt-plane defocus):**
```bash
mpirun --bind-to none -np 2 relion_ctf_refine_mpi \
  --i Refine3D/job009/run_data.star --f PostProcess/job011/postprocess.star \
  --o CtfRefine/job012/ --fit_defocus --kmin_defocus 30 --fit_mode fpmff \
  --fit_beamtilt --kmin_tilt 30 --odd_aberr_max_n 3 --fit_aberr \
  --reg_defocus_sigma 300 --j 12 --gpu "0:1"
```

---

### 3.10 Bayesian Polishing (`relion_motion_refine[_mpi]`)

**What changed vs Stock 5.1.1:**
- **Multi-core CPU engine (default when `--gpu` is omitted)**: `14.61x` faster polishing apply (`225.6 s -> 15.4 s` at 24C) and `6.74x` faster `--params3` training (`15.3 min -> 2.3 min`), with native parallel strip-decoded 8-bit/16-bit TIFF support (`NONE`/`LZW`/`DEFLATE`/`ADOBE_DEFLATE`, no offline movie conversion needed), live `/proc/meminfo` worker capping, `--sbs` low-RAM support, and deterministic `CC = 0.999994` parity.
  - Optional CPU tuning flags: `--mg_workers <N>` (`0`=auto), `--mg_bind auto|cores|off`, `--cc_crop_radius <px>` (`-1`=auto `64`, `0`=full), `--recomb_workers <N>`.
- **Opt-in double-precision (FP64) GPU engine (`--gpu`)**: Dual-slot VRAM-resident async TIFF + pinned H2D ring pipeline (`RELION_POLISH_GPU_ASYNC=1`, `RELION_POLISH_GPU_PIPE=1`, `RELION_POLISH_GPU_CROP_CC=1`), achieving `16.50x` on 2-GPU MPI (`13.67 s` on 2x 4090) and beating matched-core CPU across all 5 workstations (`46.1 s` vs `74.5 s` on a 4C legacy workstation).
  - Opt-in fast FP32 GPU FFT mode: `RELION_POLISH_GPU_FP32=1` (GUI `Neon` tab: `Use fast FP32 GPU FFTs`, default `No`; keeps particle accumulation in FP64).

**GUI**: Open the **`Neon`** tab (`use_gpu`, `gpu_ids`, optional `do_neon_polish_fp32`).

**CLI Examples (2-GPU MPI FP64 Apply & CPU `--params3` Training):**
```bash
# Polishing Apply on 2 GPUs (FP64; requires >= 2 ranks for _mpi)
mpirun --bind-to none -np 2 relion_motion_refine_mpi \
  --i Refine3D/job009/run_data.star --f PostProcess/job011/postprocess.star \
  --corr_mic MotionCorr/job002/corrected_micrographs.star --o Polish/job013/ \
  --params_file Polish/job012/opt_params_all_groups.txt \
  --combine_frames --bfac_minfreq 20 --bfac_maxfreq -1 --j 12 --gpu "0:1"

# Polishing Training (multi-core CPU engine, default ON)
relion_motion_refine \
  --i Refine3D/job009/run_data.star --f PostProcess/job011/postprocess.star \
  --corr_mic MotionCorr/job002/corrected_micrographs.star --o Polish/job012/ \
  --params3 --min_p 3000 --j 24
```
*(Disable GPU polish via `RELION_NO_GPU_MOTION=1`; live self-checks via `RELION_POLISH_CPU_ENGINE=2` or `RELION_POLISH_GPU_ASYNC=2`.)*

---

### 3.11 Particle Subtraction, 3D Reconstruction, MaskCreate, PostProcess & LocalRes (`--gpu`)

All five utilities now accept opt-in **double-precision (FP64) `--gpu`** (plus newly exposed `--j` CPU threading on `Subtract`, `Reconstruct`, `PostProcess`, `LocalRes`, and `relion_external_reconstruct`):

```bash
# Particle Subtraction on 2 GPUs (70.2x vs 8T CPU; local-staged NFS flush automatic)
mpirun --bind-to none -np 2 relion_particle_subtract_mpi \
  --i Refine3D/job009/run_it025_optimiser.star --mask mask_keep.mrc \
  --o Subtract/job014/ --j 12 --gpu "0:1"

# Standalone 3D Reconstruction on GPU (FP64; auto 2-stream slab/pencil for 1083^3 --pad 3)
relion_reconstruct --i Refine3D/job009/run_data.star --o recon.mrc \
  --ctf --sym C1 --pad 2 --j 12 --gpu 0

# MaskCreate on GPU (FP64; 69.0x on 360^3)
relion_mask_create --i Refine3D/job009/run_class001.mrc --o MaskCreate/job015/mask.mrc \
  --lowpass 15 --ini_threshold 0.01 --extend_inimask 3 --width_soft_edge 6 --gpu 0

# PostProcess on GPU with automated solvent masking (FP64; saves postprocess_automask.mrc)
relion_postprocess --i Refine3D/job009/run_half1_class001_unfil.mrc \
  --auto_mask --automask_lowpass 15 --automask_extend 6 --automask_edge 12 \
  --o PostProcess/job016/postprocess --angpix 1.34 --auto_bfac --j 12 --gpu 0

# LocalRes on 2 GPUs (FP64; 65.4x-84.1x; non-MPI supports multi-GPU directly)
relion_postprocess --locres --i Refine3D/job009/run_half1_class001_unfil.mrc \
  --mask MaskCreate/job015/mask.mrc --o LocalRes/job017/relion \
  --angpix 1.34 --adhoc_bfac -60 --j 12 --gpu "0:1"
```

**GUI Notes**:
- **Subtract**, **MaskCreate**, and **PostProcess** each expose a **`Neon`** tab (`use_gpu`, `gpu_ids`). PostProcess's `Neon` tab also provides GUI controls for **automated solvent masking** (`--auto_mask`, writing `postprocess_automask.mrc` as a `Mask3D.mrc.relion` output node and forwarding it automatically when combined with post-hoc spIsoNet or 3DFSC), **post-hoc spIsoNet anisotropy restoration** (faster than in-loop execution; see [`OPT_IN_ALGORITHMS.md`](OPT_IN_ALGORITHMS.md)), and **3DFSC / Sphericity / SCF\* diagnostics** (`relion_neon_diag`).
- **LocalRes** exposes `Use GPU acceleration (Neon)?` directly inside its **`Relion`** tab (and `--j` in **`Running`**).
- Bonus CLI utilities newly parallelized with `--j <N>`: `relion_image_handler`, `relion_project`, `relion_stack_create`.

---

## 4. Companion Tools (`neon_tools/`) & Diagnostics (`relion_neon_diag`)

All companion tools are strictly out-of-process and configured into `bin/` by CMake (see [`docs/BUILD_AND_INSTALL.md`](BUILD_AND_INSTALL.md) for setup recipes):

| Tool | Command / Binary | When to Use |
|---|---|---|
| **Warp / WarpTools (`v5.0.8`)** | `relion_warp <motion-ctf\|preprocess\|ctf\|boxnet\|mask-filter\|mask-micrographs\|extract\|import-polish>` | Out-of-process isolated GPL-3.0 Warp/WarpTools preprocessing, Dual BoxNet3/BoxNet2 sweeps, universal contaminant masking for picking and CTF, movie-level extraction, and direct Bayesian Polishing handoff. |
| **Blush Daemon** | `relion_python_blush` (auto via `--blush`) | Automatic `/dev/shm` GPU daemon for `Refine3D`/`Class3D --blush` (`FP32` default; `RELION_BLUSH_PRECISION=auto` enables `bf16` on Blackwell). |
| **CTFFIND 5.0.2** | `ctffind5_neon` | Persistent `--batch-stdin` CTF estimation with sample tilt & ice thickness. |
| **Topaz v0.3.21** | `relion_python_topaz` | Fast persistent AF_UNIX daemon for `AutoPick --topaz_extract` (`5-8x` lower VRAM). |
| **SideSplitter v1.2 GPU** | `relion_sidesplitter_neon` | Local-SNR half-map regularization without neural networks (`38x-61x` GPU; auto-inherits `--gpu`). |
| **spIsoNet Fixed-AMP** | `relion_spisonet_neon` / `relion_python_spisonet` | Anisotropy restoration (prefer **post-hoc** via PostProcess `Neon` tab). |
| **RECOVAR** | `relion_recovar` | Continuous conformational heterogeneity in an isolated Python 3.11 / JAX CUDA 12 env with automatic VRAM guardrails. |
| **Accelerated pyem** | `relion_csparc2star` | Fast CryoSPARC `.cs` -> RELION `.star` conversion (CryoSPARC v4.5-5.1 compatible). |
| **Neon Diagnostics** | `relion_neon_diag <scale\|orient\|class3d\|ctf>` | Vectorized 3DFSC, Sphericity, cFAR, tFAR, clean-room SCF\*, ASU orientation rebalancing (`orient --rebalance`), Class3D convergence (`class3d`), scale curation (`scale`), and tilted-ice CTF plane diagnostics (`ctf`). |
| **Node Smoke Test** | `neon_tools/verify_relion_neon.sh` | Fast per-node GPU/MPI/Blush health check (`~150-350 MiB` VRAM, 1-2 s). |

---

## 5. SPA Runtime Self-Checks (`RELION_*=0|1|2`) & Troubleshooting

Every major SPA optimization supports `0` (off), `1` (on, default), and `2` (live numerical/bitwise self-check against the reference path; aborts on mismatch). Key toggles:
- **Storage & I/O**: `RELION_LOCAL_CACHE`, `RELION_IO_NFS_OPT`, `RELION_LOCAL_STAGE_OUT`, `RELION_MOVIE_PREFETCH`, `RELION_ASYNC_3D_WRITE`
- **2D / VDAM**: `RELION_VDAM_PIPE_OPT`, `RELION_VDAM_MGPU_OPT`, `RELION_VDAM_GPU_MSTEP`, `RELION_A2_2D`, `RELION_A2_2D_P2P`, `RELION_A2_2D_DESC_BATCH`, `RELION_INIT_PAR`
- **3D, Multi-Body & CPU `--skip_align`**: `RELION_REFINE_THR_OPT`, `RELION_BP_COMPACT`, `RELION_SKIP_ALIGN_DBUF`, `RELION_BPREF_PIPE_D2H`, `RELION_D10_CHAIN`, `RELION_RECON_SLAB_GPU`, `RELION_RECON_SLAB_2STREAM`, `RELION_RECON_BP_SLAB`, `RELION_SMALL_L2_OPT`, `RELION_MULTIBODY_GPU_OPT`, `RELION_MULTIBODY_HOST_MEM`, `RELION_MULTIBODY_MSTEP_PIPE`, `RELION_BLUSH_MPI_PARALLEL`, `RELION_PEER_MEMORY`, `RELION_CPU_SKIP_ALIGN_FUSED`, `RELION_CPU_SKIP_ALIGN_BP`, `RELION_CPU_SKIP_ALIGN_PREP`, `RELION_CPU_3D_CLASS_PAR`
- **Utilities, CtfRefine & Polish**: `RELION_MC_GPU_PIPE`, `RELION_PREPROCESS_OPT`, `RELION_PREPROCESS_MPI_BALANCE`, `RELION_SUBTRACT_OPT`, `RELION_SUBTRACT_MPI_BALANCE`, `RELION_LOCRES_GPU_FAST`, `RELION_CTF_GPU_OPT`, `RELION_CTF_REG_FAST`, `RELION_POLISH_CPU_ENGINE`, `RELION_POLISH_GPU_ASYNC`, `RELION_POLISH_GPU_PIPE`, `RELION_POLISH_GPU_CROP_CC`, `RELION_POLISH_GPU_FP32` (default `0`)
- **Other runtime controls (not `0|1|2`)**: `RELION_CPU_SIMD=auto|avx512|avx2|scalar` (CPU `--skip_align` SIMD tier), `RELION_E1_MAX_P_SCALE=<0.25..4.0>` / `RELION_E1_MAX_P=<N>` (standalone `E1` batch cap multiplier/override), `RELION_BPREF_SKIP_ZERO=0|1` (skip host `BPref` zeroing before GPU overwrite), `RELION_CTF_GPU_1D_SOLVER=0|1` (opt-in GPU 1D defocus solver, default `0`), `RELION_MAX_GPU_SCORERS=<1..32>` (integer override for concurrent GPU E-step scorer threads per GPU), `RELION_STOCK_PARITY=1` (disables key Neon fast paths for Stock comparison), `RELION_STATIC_GPU_ALLOC=1` (reverts to Stock static VRAM pre-allocation).

See [`docs/TECHNICAL_OVERVIEW.md`](TECHNICAL_OVERVIEW.md) for the complete environment-variable table and [`docs/PERFORMANCE_TUNING.md`](PERFORMANCE_TUNING.md) for recommended `--j`, `--pool`, and SLURM settings.
