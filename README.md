> **tobiassonlab/relion — `relion-glasgow`:** integration branch maintained to support users of the Scottish Centre for Macromolecular Imaging (SCMI) and local users. It is [RELION-5 Neon](https://github.com/LabBMH/relion-5-neon) plus locally merged, tested changes (each also proposed upstream to Neon). Branches: `neon` mirrors `LabBMH/relion-5-neon` `main`; `master` mirrors `3dem/relion` `master`; `relion-opt` archives the earlier relion-opt line (releases `relion-opt-v1`–`v20`, issues #1–#153). Not an upstream RELION or Neon release.

# RELION-5 Neon

**RELION-5 Neon** is a math-preserving, Gold-Standard-compliant, performance-optimized fork of **RELION 5.1.1** (`3dem/relion` `ver5.1` @ `e7823d26`) engineered for **single-particle analysis (SPA)** on modern and legacy NVIDIA cryo-EM workstations (`sm_75` Turing, `sm_86` Ampere, `sm_89` Ada Lovelace, `sm_120` Blackwell).

> **Scope & Caveats:** All optimizations, benchmarks, and verification gates target **single-particle analysis (SPA)** only; **cryo-electron tomography (STA/tomo)** and **helical reconstruction** have **not** been tested or benchmarked. The FLTK **GUI** (`Neon` tabs, `v5.0.4` slow-storage/NVMe cache UX, `LC_NUMERIC=C`, and `18/18` default `job.star` zero-warning compatibility with Stock RELION 5.1.1) was audited and verified for SPA.

> **Maintainer & Attribution:** Maintained by **Ole Unseld** (`ole.unseld@ki.se`, LabBMH) and implemented, optimized, audited, and verified using **Google Antigravity (`agy`) / Gemini Neon**. Built on upstream **[`3dem/relion`](https://github.com/3dem/relion)** (`ver5.1`, GPL-2.0) with major GPU/CPU optimizations adapted from **[`genisvalentin/relion`](https://github.com/genisvalentin/relion)** (`relion-opt-v16` & `feature/cpu-polishing`, GPL-2.0) and **[`moritztng/tt-cryo`](https://github.com/moritztng/tt-cryo)** (GPL-2.0).

![RELION-5 Neon Benchmark Summary](docs/benchmarks/fig1_headline_speedups.png)

---

## What Is Different from Stock RELION 5.1.1?

1. **Dynamic GPU Memory & Unified Multi-Arch Binary**: Replaces static GPU pre-allocation with a 0-byte 3-tier dynamic VRAM slab pool and cross-process GPU memory coordination (`1.6-9.9 GiB` on `360^3`, `0` OOMs across `11-24 GiB` GPUs up to `512^3 + Blush` with zero `--free_gpu_memory` tuning). Compiles into a single binary spanning Turing (`sm_75`), Ampere (`sm_86`), Ada (`sm_89`), and Blackwell (`sm_120`).
2. **Full-Pipeline GPU & CPU Acceleration (Math-Preserving, Default ON)**: Accelerates `Refine3D`, `Class3D`, `MultiBody`, `Class2D` (VDAM & EM), `InitialModel` (3D VDAM), and Bayesian Polishing (hardened multi-core CPU engine default + opt-in `--gpu`), plus opt-in `--gpu` utilities (`MotionCorr`, `Extract`, `Subtract`, `Reconstruct`, `CtfRefine`, `MaskCreate`, `PostProcess`, `LocalRes`) and persistent `/dev/shm` Blush & Topaz daemons.
3. **Strict Gold-Standard Parity & Built-In Self-Checks**: Preserves Stock 5.1.1 Gold-Standard half-set splits (`0 / 105,247` subset mismatches, Half-2 corruption canaries `0.0000` on both `Refine3D` and `Multi-Body`, Stock PostProcess `3.25946 A`, masked map CC `0.9974-0.999999`, `1083^3` FP64 slab `r = 1.000000000000`, and `6.03 A` across all `> 6.0 A` null-control runs, indicating no overfitting in this test), exposes `RELION_*=0|1|2` runtime self-checks, preserves 100% legacy scratch (`--scratch_dir`/`--keep_scratch`/`--reuse_scratch`/`--preread_images`), and remains bidirectionally compatible with Stock RELION 5.1.1 projects (`18/18` default `job.star` files read with `0` stderr warnings).
4. **Slow-Storage (NFS / NAS) Persistent NVMe Cache & Async I/O (`v5.0.4`)**: Source-mirrored persistent local NVMe cache (`RELION_LOCAL_CACHE_DIR`) keyed by `(realpath, size, mtime)` with `statfs()` remote auto-detection, MPI/non-MPI lazy copy-on-first-pass, multi-job `flock` safety, LRU eviction, and automatic survival across every `Select`/`Class2D`/`Class3D` subset, paired with async 3D checkpoint writes, 1-movie NFS prefetch, and local-buffer stage-out (see [`docs/STORAGE_AND_SLURM_CACHE.md`](docs/STORAGE_AND_SLURM_CACHE.md)).
5. **Strictly Opt-In Algorithmic Extensions & Companion Tools (OFF by Default)**: Optional modern SPA methods and out-of-process ecosystem recipes under `neon_tools/` (all disabled unless explicitly requested).

---

## Benchmarks & Validation Summary (100% Public EMPIAR Data)

Validated on **EMPIAR-10028** (`80S` `360^3`/`448^3`/`512^3` + `1083^3` `--pad 3`), **EMPIAR-10204** (`Beta-Gal`), and **EMPIAR-10180** (`Spliceosome`) across **5 workstations, 10 GPUs, 6 GPU tiers, and 4 NVIDIA generations** (**`1,571 / 1,579`** combined public runs PASS, including **`73 / 73`** `v5.0.4` and **`239 / 239`** `v5.0.3` campaigns PASS, **`100 / 100`** edge cases + all `v5.0.4` live `=2` self-checks PASS, **`18 / 18`** Stock 5.1.1 `job.star` compat PASS, **`0`** Neon GPU OOMs, Blush at stock-identical `FP32`).

- **Open Validation Archive (Zenodo)**: Final public maps, half-maps, masks, 2D class stacks, contact sheets, all 10 figures, `version_history.json`, and sanitized CSV/JSON tables -> **[`10.5281/zenodo.25421024`](https://doi.org/10.5281/zenodo.25421024)** *(Concept DOI; always resolves to the latest version)*
- **Full Report & 10 Unified Figures**: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | **Release History Ledger**: [`docs/benchmarks/version_history.json`](docs/benchmarks/version_history.json)
- **Slow-Storage (NFS / NAS) & SLURM Local-NVMe Cache Guide**: [`docs/STORAGE_AND_SLURM_CACHE.md`](docs/STORAGE_AND_SLURM_CACHE.md)
- **Real-World Bugs Fixed & Measured `v5.1+` Roadmap**: [`docs/ISSUES_AND_BOTTLENECKS.md`](docs/ISSUES_AND_BOTTLENECKS.md)

| Core SPA Job (`2x RTX 4090 + 24C CPU`) | Public Dataset | Stock 5.1.1 | Neon `v5.0.4` | Speedup | Key Parity / Memory Note |
|---|---|---:|---:|---:|---|
| **`Class2D VDAM` (`K=100`, 200 it)** | EMPIAR-10028 80S (105k) | `25.0` / `28.4 m` | **`1.8`** / **`2.1 m`** | **`13.86x`** / **`13.34x`** | 2-GPU `108.0 s` (`1.47x` vs `v5.0.3`), beats 1-GPU across all hosts |
| **`InitialModel K=3` (1-GPU, 200 it)** | EMPIAR-10028 80S (105k) | `59.3 min` | **`6.1 min`** | **`9.65x`**\* | Branch-matched: `8.25x` Ada, `6.02x` 3080 Ti; Beta-Gal `16.3x` |
| **`Refine3D` Std (full 29 it Neon / 31 it Stock, `3.26 A`)** | EMPIAR-10028 80S (105k) | `134.5 min` | **`12.8 min`** | **`10.50x`** | Stock PP `3.25946 A` (exact); `0 / 105,247` swaps |
| **`Refine3D` + Blush (FP32, full 35 it)** | EMPIAR-10028 80S (105k) | `329.3 min` | **`22.5 min`** | **`14.64x`** | Host RAM `256 -> 84 GiB` (`3.1x` less); `auto` picks `bf16` on Blackwell only |
| **`Multi-Body` 2-Body (`360^3`, 5 it)** | EMPIAR-10028 80S (105k) | `28.3 min` | **`5.1 min`** | **`5.60x`** | `1.42x-2.04x` vs `v5.0.3` across 5 hosts; bit-exact Stock PP + Half-2 canary |
| **`Refine3D` `512^3` + Blush (3 it, 30k)** | EMPIAR-10028 80S (`512^3`) | `17.8 min` | **`2.1 min`** | **`8.66x`** | Fits `20-24 GiB` (`0` OOMs), `-64%` RAM |
| **`Reconstruct --pad 3` (`1083^3` FP64)** | EMPIAR-10028 80S | `724.6 s` (`v5.0.2`) | **`45.1 s`** | **`16.05x`** vs `v5.0.2` | Exact FP64 slab/pencil (`r=1.0`); `v5.0.4` 2-stream `+1.13x-1.21x` on 11-16G |
| **`Polish Apply` (CPU / 2-GPU MPI)** | EMPIAR-10204 Beta-Gal | `225.6 s` | **`15.4`** / **`15.5 s`** | **`14.61x`** / **`14.58x`** | 2-GPU FP64 beats CPU on 4/5 hosts; CC `0.999994` |

*\*Note on `80S InitialModel K=3`: Stochastic 3D VDAM (`--K 3 --healpix_order 1`) exhibits an inherent bimodal bifurcation after iteration ~85 in both Stock and Neon (`~17.9 A` clean 3-class branch vs `~4.2 A` high-frequency runaway in a low-occupancy class). On 1-GPU RTX 4090 and Blackwell, Stock took the heavier `4.23 A` branch while Neon stayed on the clean `17.87 A` branch (while on Quadro RTX 5000 the exact opposite occurred: Stock `17.87 A` vs Neon `4.39 A`, still `3.37x` faster). On strictly branch-matched 80S runs where both reached `4.2-4.6 A`, Neon achieved **`8.25x`** (4000 Ada 1-GPU), **`7.58x`** (2x Ada), **`6.02x`** (3080 Ti), and **`5.40x`** (2080 Ti); on Beta-Gal (both cleanly `18.74 A`), Neon achieved **`16.3x`** (Blackwell), **`13.8x`** (Ada), and **`9.1x`** (Quadro RTX 5000). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).*

<details>
<summary><b>Click to expand: Full 23-Stage Public SPA Benchmark Table (Preprocessing, 2D/3D, Polishing & GPU Utilities)</b></summary>

> *Real-world speedups vary with dataset size, box size, GPU L2/VRAM tier, CPU core count, and storage backend (local NVMe vs shared NFS). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for all 6 GPU tiers and exact CLI provenance.*

| Pipeline Stage | Scope | Public Dataset | Hardware | Stock 5.1.1 | Neon `v5.0.4` | Speedup | Peak VRAM / Parity Notes |
|---|---|---|---|---:|---:|---:|---|
| **`MotionCorr --use_own`** | Full (24 movies) | EMPIAR-10204 Beta-Gal | RTX 4090 (`--gpu`) | `93.9 s` | **`14.3 s`** | **`6.55x`** | `5.89x` Blackwell, `8.20x` 3080 Ti |
| **`CTFFIND 5.0.2` (batch)** | Full (24 mics, `1T -> 12T`) | EMPIAR-10204 Beta-Gal | 24C CPU | `7.70 s` | **`0.59 s`** | **`13.05x`** | `11.88x` 12C Zen 4, `9.16x` 14C Skylake-X |
| **`AutoPick` Topaz daemon** | Full (24 mics) | EMPIAR-10204 Beta-Gal | RTX 4090 | `73.4 s` | **`6.61 s`** | **`11.11x`** | `8.51x` Blackwell, `9.32x` 3080 Ti; bit-exact |
| **`AutoPick` LoG (`--j`)** | Full (24 mics, `1T -> 12T`) | EMPIAR-10204 Beta-Gal | 24C CPU | `17.0 s` | **`4.44 s`** | **`3.83x`** | `4.37x` 12C Zen 4, `5.55x` 14C Skylake-X |
| **`Extract --gpu`** | Full (4,760 pts) | EMPIAR-10204 Beta-Gal | RTX 4090 | `9.33 s` | **`2.24 s`** | **`4.17x`** | `4.39x` Blackwell, `4.79x` 3080 Ti |
| **`Class2D VDAM` (`K=100`)** | Full (`200` iters) | EMPIAR-10028 80S (105k) | 2x / 1x RTX 4090 | `25.0` / `28.4 m` | **`1.8`** / **`2.1 m`** | **`13.86x`** / **`13.34x`** | 2-GPU `108.0 s` (`1.47x` vs `v5.0.3`), beats 1-GPU across all 2-GPU hosts |
| **`Class2D EM` (`K=50`)** | `25` it (10k) | EMPIAR-10028 80S | 2x RTX 4090 | `359.1 s` | **`61.7 s`** | **`5.82x`** | `22.0 -> 1.6 GiB`; Stack CC `0.999999` |
| **`InitialModel K=3`** | Full (`200` it, 1-GPU) | EMPIAR-10028 80S (105k) | RTX 4090 | `59.3 min` | **`6.1 min`** | **`9.65x`**\* | Branch-matched: `8.25x` Ada, `6.02x` 3080 Ti, `5.40x` 2080 Ti |
| **`Refine3D` Std (stream)** | Full (`29` it Neon / `31` it Stock, `3.26 A`) | EMPIAR-10028 80S (105k) | 2x RTX 4090 (NVMe) | `134.5 min` | **`12.8 min`** | **`10.50x`** | Stock PP `3.25946 A` (exact); `0 / 105,247` swaps |
| **`Refine3D` + Blush (FP32)** | Full (`35` it, `3.22 A`) | EMPIAR-10028 80S (105k) | 2x RTX 4090 (NVMe) | `329.3 min` | **`22.5 min`** | **`14.64x`** | `256 -> 84 GiB` Host RAM (`3.1x` less) |
| **`Refine3D` `512^3` + Blush** | Fixed (`3` it, 30k) | EMPIAR-10028 80S (`512^3`) | 2x 4090 / BlkW / Ada | `17.8` / `17.1` / `20.5 m` | **`2.1`** / **`2.7`** / **`4.6 m`** | **`8.66x`** / **`6.27x`** / **`4.49x`** | Fits `20-24 GiB`, `0` OOMs, `-64%` Host RAM |
| **`Class3D` Align + Blush** | Fixed (`5` it, 20k) | EMPIAR-10028 80S | 2x RTX 4090 | `560.1 s` | **`67.6 s`** | **`8.28x`** | `22.0 -> 8.5 GiB`; `10.61x` at `K=8` |
| **`Class3D --skip_align` + Blush** | Fixed (`10` it, `K=8`, `10k`) | EMPIAR-10028 80S | 2x RTX 4090 | `34.0 min` | **`2.7 min`** | **`12.77x`** | `13.79x` 3080 Ti, `7.47x` Blackwell, `5.31x` Ada |
| **`Multi-Body` / `flex_analyse`** | `5` it (2-body) / 4-body | 80S / EMPIAR-10180 | 2x 4090 / 24C CPU | `28.3 m` / `140.6 s` | **`5.1 m`** / **`60.8 s`** | **`5.60x`** / **`2.31x`** | `1.42x-2.04x` vs `v5.0.3` across 5 hosts; bit-exact Stock PP + Half-2 canary |
| **`CtfRefine` Full Aberr / Reg. Defocus** | `10k` 80S / `4.8k` Beta-Gal | 80S / EMPIAR-10204 | RTX 4090 (`--gpu`) | `312.6 s` / `20.15 s` (`v5.0.2`) | **`49.7 s`** / **`3.27 s`** | **`6.29x`** / **`6.16x`** | `3.80x-6.68x` on `--reg_defocus_sigma 300` across 5 hosts |
| **`Polish Training` (`--params3`)** | Full (`--min_p 3000`) | EMPIAR-10204 Beta-Gal | 24C CPU | `15.3 min` | **`2.3 min`** | **`6.74x`** | `6.78x` 12C Zen 4; exact `0.45 1290 2.655` |
| **`Polish Apply` (CPU / 2-GPU MPI)** | Full (24 mov, 4,760 pts) | EMPIAR-10204 Beta-Gal | 24C CPU / 2x 4090 | `225.6 s` | **`15.4`** / **`15.5 s`** | **`14.61x`** / **`14.58x`** | 2-GPU FP64 beats CPU on 4/5 hosts; CC `0.999994` |
| **`Particle Subtract --gpu`** | Full (105,247 pts, 8T CPU base) | EMPIAR-10028 80S | RTX 4090 (`--gpu`) | `7.5 min` | **`13.0 s`** | **`34.54x`** | `3.9 GiB` VRAM |
| **`Reconstruct 3D --gpu` (`--pad 2` / `3`)** | `360^3` / `1083^3` (`>30 GiB`) | EMPIAR-10028 80S | RTX 4090 (`--gpu`) | `12.4 m` / `724.6 s` (`v5.0.2`) | **`22.3 s`** / **`45.1 s`** | **`33.38x`** / **`16.05x`** vs `v5.0.2` | Exact FP64 GPU M-step + slab/pencil (`r = 1.000000000000`) |
| **`SIDESPLITTER --gpu`** | `360^3` / `256^3` default pairs | 80S / Beta-Gal | RTX 4090 (`--gpu`) | `232.8` / `136.5 s` | **`6.08`** / **`2.23 s`** | **`38.30x`** / **`61.19x`** | Pure-CLI `--gpu` auto-inherited in `v5.0.3` |
| **`MaskCreate --gpu`** | Full (`360^3`) | EMPIAR-10028 80S | RTX 4090 (`--gpu`) | `32.5 s` | **`0.47 s`** | **`69.04x`** | `1.5 GiB` VRAM |
| **`PostProcess --gpu`** | Full (`360^3` / `256^3`) | 80S / Beta-Gal | RTX 4090 (`--gpu`) | `9.72` / `6.08 s` | **`2.10`** / **`0.96 s`** | **`4.63x`** / **`6.33x`** | Exact Stock FSC parity |
| **`LocalRes --gpu`** | Full (`360^3` / `256^3`, 4-rank MPI base) | 80S / Beta-Gal | RTX 4090 (`--gpu`) | `54.0 m` / `594 s` | **`49.6`** / **`7.1 s`** | **`65.40x`** / **`84.05x`** | `0` OOMs across all 6 GPUs |

</details>

---

## New Opt-In Features & Companion Tools

All algorithmic extensions are **strictly opt-in (OFF by default)** so omitting them runs Stock RELION 5.1.1 algorithms identically. See [`docs/OPT_IN_ALGORITHMS.md`](docs/OPT_IN_ALGORITHMS.md) for mathematical details and public EMPIAR-10028 validation.

<details>
<summary><b>Click to expand: Native Opt-In Algorithmic Extensions (<code>relion_refine</code>, <code>relion_ctf_refine</code>)</b></summary>

- **Per-Particle Intensity Scaling (`--per_particle_scale`)**: Gold-Standard-pure Empirical-Bayes MAP per-particle contrast scaling stored in `_rlnCtfScalefactor`, with Lagged-EM (default), experimental Deep Joint profiled E-step (`relion_refine_pps_exp`), and Class3D Frozen Consensus Scale (`--per_particle_scale_consensus_init`) modes.
- **Spatially Regularized Per-Particle Defocus (`--reg_defocus_sigma` / `--reg_defocus_plane`)**: Robust Huber-IRLS 2D tilted ice-plane fitting per micrograph in `relion_ctf_refine`, with optional CTFFIND-5 sample tilt and ice-thickness priors (`--reg_defocus_use_tilt_prior`).
- **Conservative Dynamic Auto-Masking (`--dynamic_automask`)**: On-the-fly solvent mask generation in physical Angstroms once half-map resolution crosses `--dynamic_automask_min_res`, with optional outer envelope constraint (`--dynamic_automask_envelope`) and automatic phase-randomized solvent-corrected FSC.
- **True Focused Local Refinement & Classification (`--focused_mask`)**: Automatic center-of-mass (COM) pivoting combined with Gold-Standard-pure on-the-fly half-map signal subtraction in RAM (**0 GB subtracted `.mrcs` disk bloat**) and automatic `--solvent_correct_fsc`.
- **Class3D Early Stopping (`--class3d_early_stop_*`)**: Automatically terminates `Class3D` once class switching stays below a user threshold for a configurable patience window.
- **FLTK GUI Upgrades**: Dark/HiDPI-scalable theme (`RELION_GUI_SCALE`), dedicated `Neon` job tabs for opt-in GPU and algorithmic controls (including `v5.0.4` slow-storage NFS advisor, persistent local NVMe cache propagation, `--auto_scratch`, Blush precision, Polish FP32, GPU scorer cap, and NFS I/O options), `LC_NUMERIC=C` enforcement, `18/18` Stock RELION 5.1.1 default `job.star` compatibility, and a unified `relion_neon_gui_tool` dispatcher.

</details>

<details>
<summary><b>Click to expand: Out-of-Process Companion Integrations (<code>neon_tools/</code>)</b></summary>

- **Persistent `/dev/shm` Blush Daemon (`neon_tools/blush/`)**: Eliminates per-iteration Python/PyTorch cold starts and network-storage temp half-map writes (FP32 default, MIT).
- **Native CTFFIND 5.0.2 Integration (`neon_tools/ctffind5/`)**: Headless static-wxBase + FFTW3F build with persistent `--batch-stdin` worker pool, tilt/thickness metadata parsing, and full CTFFIND 4.1 compatibility (Janelia 1.2 / GPL-2.0-or-later).
- **Topaz v0.3.21 Daemon (`neon_tools/topaz/`)**: Persistent AF_UNIX `/dev/shm` daemon with `5-8x` lower VRAM (`torch.inference_mode()`), LMB `--filaments` support, legacy `0.2.x` `.sav` compatibility, and multi-GPU sharding (GPL-3.0).
- **Accelerated `pyem v0.69` (`neon_tools/pyem/`)**: Fast `relion_csparc2star` with lazy imports, Numba Euler conversion, buffered STAR I/O, and CryoSPARC v4.5-5.1 compatibility fixes (GPL-3.0).
- **SideSplitter v1.2 GPU (`neon_tools/sidesplitter/`)**: Local-SNR half-map regularization (zero neural network weights) with OpenMP + opt-in CUDA cuFFT GPU backend (`SIDESPLITTER_GPU=0:1`) and `/dev/shm` IPC (GPL-3.0).
- **spIsoNet Fixed-AMP Daemon (`neon_tools/spisonet/`)**: Self-supervised anisotropy restoration with fixed mixed precision, persistent `/dev/shm` daemon, and post-hoc `PostProcess` integration (MIT).
- **Isolated RECOVAR (`neon_tools/recovar/`)**: Continuous conformational heterogeneity inside an isolated Python 3.11 / JAX CUDA 12 conda environment with VRAM guardrails (MIT).
- **Neon Diagnostics & Curation CLI (`relion_neon_diag`, `neon_tools/neon_diag/`)**: Clean-room vectorized 3DFSC, Sphericity, cFAR, tFAR, $SCF^*$, quality-aware angular rebalancing (`orient --rebalance`), Class3D convergence audit (`class3d`), and per-particle scale audit (`scale`) (GPL-2.0-or-later).

</details>

---

## Quick Build & Verification

See [`docs/BUILD_AND_INSTALL.md`](docs/BUILD_AND_INSTALL.md) for full dependency lists, Blackwell (`sm_120`) flags, and `neon_tools/` setup recipes.

<details>
<summary><b>Click to expand: CMake Multi-Arch Build & Unit Test Commands</b></summary>

```bash
git clone https://github.com/LabBMH/relion-5-neon.git
cd relion-5-neon
mkdir build && cd build

# Unified multi-architecture CUDA build (add 120 for Blackwell with CUDA 12.8+)
cmake .. \
  -DCUDA=ON \
  -DCUDA_ARCH="75;86;89" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -march=native" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -march=native" \
  -DBUILD_TESTS=ON

make -j$(nproc)

# Run Catch2 unit test suite (109 assertions in 6 test cases)
./bin/tests "[polish][cpu]"

# Optional: run per-node GPU/MPI/Blush smoke test
../neon_tools/verify_relion_neon.sh
```

</details>

---

## Documentation Map & Branches

- [**Build & Installation Guide**](docs/BUILD_AND_INSTALL.md): Dependencies, multi-arch CUDA compilation, `neon_tools/` companion build recipes, and smoke tests.
- [**Technical Overview**](docs/TECHNICAL_OVERVIEW.md): Subsystem-by-subsystem breakdown of every optimization over Stock RELION 5.1.1, plus the `RELION_*=0|1|2` toggle reference.
- [**Opt-In Algorithmic Extensions**](docs/OPT_IN_ALGORITHMS.md): Formulations, CLI flags, GUI controls, and public EMPIAR-10028 validation.
- [**Benchmarks & Gold-Standard Verification**](docs/BENCHMARKS.md): Full 5-workstation / 6-GPU / 4-generation public benchmark suite (`10` unified figures + `version_history.json`), `v5.0.4` & `v5.0.3` release gains, large-box `448^3`/`512^3`/`1083^3` scaling, cold-cache NVMe vs NFS, parameter sweeps, Gold-Standard verification, and visual 2D class contact sheets.
- [**Slow-Storage (NFS / NAS) & SLURM Cache Guide**](docs/STORAGE_AND_SLURM_CACHE.md): Source-mirrored persistent local NVMe cache (`RELION_LOCAL_CACHE_DIR`), MPI lazy copy-on-first-pass, async 3D checkpoints, movie prefetch, legacy scratch precedence rules, and optimal SLURM prolog/epilog design.
- [**Real-World Issues, Fixes & Future Bottlenecks**](docs/ISSUES_AND_BOTTLENECKS.md): Production bugs caught and fixed across 5 workstations, CLI/environment traps, and empirically measured bottlenecks (`v5.0.4` resolved + `v5.1+` roadmap).
- [**Performance Tuning & HPC Guide**](docs/PERFORMANCE_TUNING.md): Recommended `--j`, `--pool`, `--scratch_dir`, multi-GPU MPI vs single-process VDAM threading, and SLURM cgroup/affinity best practices.
- [**Attribution, Provenance & Licensing**](ATTRIBUTION.md) | [**Changelog**](CHANGELOG.md) | [**Contributing**](CONTRIBUTING.md)

| Branch | Purpose |
|---|---|
| **`main`** | Default branch: latest fully validated runnable codebase (`v5.0.4`), documentation, and benchmark suite. |
| **`dev`** | Active development integration branch for new features and pull requests. |
| **`upstream-ver5.1`** | Untouched upstream `3dem/relion` `ver5.1` (`e7823d26`) reference baseline (`git diff upstream-ver5.1..main -- src/`). |

---

## Citations & Licensing

RELION-5 Neon core executables are distributed under **GNU General Public License v2.0 or later (`GPL-2.0-or-later`)** ([`LICENSE`](LICENSE) / [`COPYING`](COPYING)), matching upstream `3dem/relion` source headers and preserving all upstream author credits ([`AUTHORS`](AUTHORS)). Out-of-process companion recipes under `neon_tools/` retain their verbatim upstream licenses (MIT, GPL-3.0, Janelia 1.2; see [`neon_tools/README.md`](neon_tools/README.md)).

Without the foundational work of the upstream **RELION** developers, companion-tool authors, and open-source optimization contributors, none of this would be possible. If you use **RELION-5 Neon** in your research, please cite upstream **RELION** and every original tool or method used in your workflow (full DOIs in [`ATTRIBUTION.md`](ATTRIBUTION.md) and [`CITATION.cff`](CITATION.cff)).

<details>
<summary><b>Click to expand: Full Tool, Method & Dataset Citations (with DOIs)</b></summary>

- **RELION Core & Methods** (`3dem/relion`): [Scheres (2012, *J. Struct. Biol.*)](https://doi.org/10.1016/j.jsb.2012.09.006); [Chen et al. (2013, *Ultramicroscopy*, phase-randomized masked FSC)](https://doi.org/10.1016/j.ultramic.2013.06.004); [Bai et al. (2015, *eLife*, focused subtraction)](https://doi.org/10.7554/eLife.11182); [Kimanius et al. (2016, *eLife*)](https://doi.org/10.7554/eLife.18722); [Zivanov et al. (2018, *eLife*)](https://doi.org/10.7554/eLife.42166); [Nakane et al. (2018, *eLife*, Multi-Body)](https://doi.org/10.7554/eLife.36861); [Zivanov et al. (2019, *IUCrJ*, Bayesian Polishing)](https://doi.org/10.1107/S205225251801463X); [Zivanov et al. (2020, *IUCrJ*, CTF Refinement)](https://doi.org/10.1107/S2052252520000081); [Kimanius et al. (2021, *Biochem. J.*)](https://doi.org/10.1042/BCJ20210708); [Burt et al. (2024, *FEBS Open Bio*)](https://doi.org/10.1002/2211-5463.13873).
- **Blush Regularisation** (`3dem/relion-blush`): [Kimanius et al. (2024, *Nature Methods*)](https://doi.org/10.1038/s41592-024-02304-8).
- **CTFFIND5 & CTFFIND4** (`timothygrant80/cisTEM`): [Elferich et al. (2024, *eLife*)](https://doi.org/10.7554/eLife.97227); [Rohou & Grigorieff (2015, *J. Struct. Biol.*)](https://doi.org/10.1016/j.jsb.2015.08.008).
- **Topaz** (`tbepler/topaz`): [Bepler et al. (2019, *Nature Methods*)](https://doi.org/10.1038/s41592-019-0575-8); helical `--filaments` extension: [Lovestam & Scheres (2022, *Faraday Discuss.*)](https://doi.org/10.1039/d2fd00034b).
- **UCSF pyem** (`asarnow/pyem`): [Asarnow, Palovcak & Cheng (2019, *Zenodo*)](https://doi.org/10.5281/zenodo.3576630).
- **SIDESPLITTER** (`StructuralBiology-ICLMedicine/SideSplitter`): [Ramlaul et al. (2020, *J. Struct. Biol.*)](https://doi.org/10.1016/j.jsb.2020.107545).
- **spIsoNet** (`IsoNet-cryoET/spIsoNet`): [Liu et al. (2025, *Nature Methods*)](https://doi.org/10.1038/s41592-024-02505-1).
- **RECOVAR** (`ma-gilles/recovar`): [Gilles & Singer (2025, *PNAS*)](https://doi.org/10.1073/pnas.2419140122).
- **3DFSC, Sphericity, SCF\* & Orientation Diagnostics** (metrics implemented in `relion_neon_diag`): [Wadell (1935, *J. Geol.*)](https://doi.org/10.1086/624298); [Tan et al. (2017, *Nature Methods*)](https://doi.org/10.1038/nmeth.4347); [Baldwin & Lyumkis (2020, *Prog. Biophys. Mol. Biol.*)](https://doi.org/10.1016/j.pbiomolbio.2019.09.002); [Baldwin & Lyumkis (2021, *Prog. Biophys. Mol. Biol.*)](https://doi.org/10.1016/j.pbiomolbio.2020.06.003); [Peretroukhin, McLean & Punjani (2026, *bioRxiv*)](https://doi.org/10.64898/2026.08.11.744264).
- **Upstream Open-Source Optimization Projects**: Genis Valentin & contributors ([`genisvalentin/relion`](https://github.com/genisvalentin/relion), `relion-opt-v16` & `feature/cpu-polishing`); Moritz Thüning & contributors ([`moritztng/tt-cryo`](https://github.com/moritztng/tt-cryo)).
- **Public Benchmark Datasets**: **EMPIAR-10028** 80S Ribosome ([Wong et al., 2014, *eLife*](https://doi.org/10.7554/eLife.03080)), **EMPIAR-10204** Beta-Galactosidase / RELION 5.0 Tutorial ([Kato, Terahara & Namba, EMD-6840](https://doi.org/10.6019/EMPIAR-10204)), and **EMPIAR-10180** Pre-Catalytic Spliceosome ([Plaschka, Lin & Nagai, 2017, *Nature*](https://doi.org/10.1038/nature22799)).

</details>

<details>
<summary><b>Click to expand: Methodological Inspiration, Prior Art & Trademarks</b></summary>

Several strictly opt-in RELION-5 Neon extensions and clean-room `relion_neon_diag` diagnostics draw conceptual and workflow inspiration from the broader cryo-EM methodology literature and widely used software ecosystems, including **CryoSPARC** (Structura Biotechnology Inc.; [Punjani et al., 2017, *Nature Methods*](https://doi.org/10.1038/nmeth.4169); [Punjani, Zhang & Fleet, 2020, *Nature Methods*](https://doi.org/10.1038/s41592-020-00990-8)). In particular:

- **Per-particle intensity scaling (`--per_particle_scale`)** builds on RELION's Bayesian framework and native `_rlnCtfScalefactor` column ([Scheres, 2012](https://doi.org/10.1016/j.jsb.2012.09.006)) while drawing conceptual inspiration from CryoSPARC's per-particle scale factor optimization ([Punjani et al., 2017](https://doi.org/10.1038/nmeth.4169); [Punjani, Zhang & Fleet, 2020](https://doi.org/10.1038/s41592-020-00990-8)).
- **Dynamic auto-masking (`--dynamic_automask`)** builds directly on RELION's standard real-space solvent masking (`autoMask`: low-pass filter, thresholding, Euclidean dilation, raised-cosine soft edge) and phase-randomized solvent-corrected FSC ([Chen et al., 2013](https://doi.org/10.1016/j.ultramic.2013.06.004)), conceptually inspired by iterative dynamic masking workflows in cryo-EM refinement (it performs standard real-space solvent masking only and does not implement adaptive local cross-validation filtering / Non-Uniform Refinement).
- **Focused COM-pivoted RAM-subtracted refinement (`--focused_mask`)** builds on RELION signal subtraction ([Bai et al., 2015](https://doi.org/10.7554/eLife.11182)), localized reconstruction ([Ilca et al., 2015](https://doi.org/10.1038/ncomms9843)), and Multi-Body refinement ([Nakane et al., 2018](https://doi.org/10.7554/eLife.36861)), alongside workflow inspiration from mask-centered fulcrum pivoting and on-the-fly subtraction in local refinement ([Punjani, Zhang & Fleet, 2020](https://doi.org/10.1038/s41592-020-00990-8)).
- **Orientation diagnostics and rebalancing (`relion_neon_diag orient`)** provide independent clean-room implementations of 3DFSC and Wadell sphericity ([Tan et al., 2017](https://doi.org/10.1038/nmeth.4347); [Wadell, 1935](https://doi.org/10.1086/624298)), SCF / SCF\* ([Baldwin & Lyumkis, 2020](https://doi.org/10.1016/j.pbiomolbio.2019.09.002); [Baldwin & Lyumkis, 2021](https://doi.org/10.1016/j.pbiomolbio.2020.06.003)), volume-weighted conical and toroidal directional FSC metrics (`cFAR` and `Relative Signal` / `tFAR`, addressing preferred-orientation diagnostic concepts discussed in [Peretroukhin, McLean & Punjani, 2026, *bioRxiv*](https://doi.org/10.64898/2026.08.11.744264)), and Friedel-ASU Fibonacci angular rebalancing (`orient --rebalance`).
- **Spatially regularized per-particle defocus (`--reg_defocus_sigma` / `--reg_defocus_plane`)** extends RELION CtfRefine ([Zivanov et al., 2018](https://doi.org/10.7554/eLife.42166); [Zivanov et al., 2020](https://doi.org/10.1107/S2052252520000081)) using robust Huber-IRLS 2D plane fitting ([Huber, 1964](https://doi.org/10.1214/aoms/1177703732)) and optional CTFFIND5 tilt/thickness priors ([Elferich et al., 2024](https://doi.org/10.7554/eLife.97227)), conceptually related to spatially smooth micrograph defocus modeling in cryo-EM (e.g., [Tegunov & Cramer, 2019](https://doi.org/10.1038/s41592-019-0580-y)).

All such features in RELION-5 Neon are independent clean-room GPL-2.0-or-later implementations written from scratch for RELION's Bayesian architecture and contain no code copied from CryoSPARC or any proprietary software. *CryoSPARC* is a trademark of Structura Biotechnology Inc.; RELION-5 Neon is an independent open-source project and is not affiliated with, endorsed by, or sponsored by Structura Biotechnology Inc.

</details>
