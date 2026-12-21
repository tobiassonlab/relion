# Benchmarks & Gold-Standard Validation

All benchmarks in this document compare **RELION-5 Neon `v5.0.4`** against untouched **Stock RELION `5.1.1`** (`3dem/relion` `ver5.1` @ `e7823d26`) and prior release **`v5.0.3`** (`64810c64`) using **100% public EMPIAR datasets** across **5 workstations, 10 GPUs, 6 GPU tiers, and all 4 modern NVIDIA architectures (`sm_75` Turing, `sm_86` Ampere, `sm_89` Ada Lovelace, `sm_120` Blackwell)**.

- **Blush precision note**: Every Blush benchmark below runs at **stock-identical `FP32` precision** (`RELION_BLUSH_PRECISION` unset -> `precision="fp32"`, `use_amp=False`). Reduced precision (`bf16`/`fp16`/`auto`) is strictly opt-in and OFF by default; in `v5.0.4`, opt-in `RELION_BLUSH_PRECISION=auto` runs a startup UNet microbenchmark so `bf16` is selected only where faster (`Blackwell sm_120`, `1.27x-1.31x`) while staying on `fp32`/TF32 on `Ada`/`Ampere`/`Turing`.
- **Open validation archive**: All final output maps (`half1`/`half2`, masks, `Class3D`, `InitialModel K=3`, Multi-Body, Focused 40S, `1083^3` `--pad 3` FP64 slab parity volumes, and `> 6.0 A` null controls), 2D class stacks, contact sheets, and raw sanitized CSV/JSON summaries are archived openly on **Zenodo**: [https://doi.org/10.5281/zenodo.25421024](https://doi.org/10.5281/zenodo.25421024) *(Concept DOI; always resolves to the latest version)*.
- **Longitudinal version tracking**: Release-over-release canary timings (`Stock 5.1.1 -> v5.0.0 -> v5.0.3 -> v5.0.4`) are tracked in [`docs/benchmarks/version_history.json`](benchmarks/version_history.json).
- **Slow-storage architecture & SLURM cache runbook**: See [`docs/STORAGE_AND_SLURM_CACHE.md`](STORAGE_AND_SLURM_CACHE.md) for the `v5.0.4` source-mirrored persistent local NVMe cache, MPI lazy copy-on-first-pass, async 3D checkpoints, movie prefetch, and SLURM prolog/epilog design.
- **Bugs found & future bottlenecks**: See [`docs/ISSUES_AND_BOTTLENECKS.md`](ISSUES_AND_BOTTLENECKS.md) for every real bug caught and fixed during this campaign plus `v5.1+` roadmap items.
- **Provenance & reproducibility**: All 10 figures below are generated deterministically from [`docs/benchmarks/benchmark_data.json`](benchmarks/benchmark_data.json) by [`docs/benchmarks/generate_figures.py`](benchmarks/generate_figures.py). The combined public ledger spans **`1,579`** public runs (**`1,571 / 1,579`** PASS across the `v5.0.0/v5.0.1` baseline suite, **`239 / 239`** PASS in `v5.0.3`, and **`73 / 73`** PASS in the `v5.0.4` 5-workstation Group A + Group B verification campaign, including **`100 / 100`** edge-case checks + all `v5.0.4` live `=2` self-checks and **`18 / 18`** zero-warning Stock RELION 5.1.1 `job.star` compatibility tests, with **`0` Neon GPU OOMs**). All VRAM values are standardized to binary `GiB` (`MiB / 1024`).

---

## 1. Test Workstations & Public Datasets

### Hardware Matrix (5 Workstations, 6 GPU Tiers, 4 NVIDIA Generations)

| Workstation | GPUs (Architecture, VRAM, L2 Cache) | CPU (Cores / Threads) | System RAM | Storage / Locale Notes |
|---|---|---|---|---|
| **Workstation A** | `2x NVIDIA RTX 4090` (`sm_89` Ada, `24 GiB`, `72 MB` L2) | AMD Threadripper PRO 7965WX (`24C / 48T`) | `503 GiB` | Local NVMe + shared NFS |
| **Workstation E** | `2x NVIDIA RTX PRO 4000 Blackwell` (`sm_120` Blackwell, `24 GiB`, `48 MB` L2) | AMD Threadripper PRO 7945WX (`12C / 24T`) | `250 GiB` | Exact CPU/RAM twin of Workstation B |
| **Workstation B** | `2x NVIDIA RTX 4000 Ada` (`sm_89` Ada, `20 GiB`, `48 MB` L2) | AMD Threadripper PRO 7945WX (`12C / 24T`) | `250 GiB` | Exact CPU/RAM twin of Workstation E; `sv_SE` locale tested |
| **Workstation C** | `1x RTX 3080 Ti` (`sm_86` Ampere, `12 GiB`, `6 MB` L2) + `1x RTX 2080 Ti` (`sm_75` Turing, `11 GiB`, `5.5 MB` L2) | Intel Core i9-9940X (`14C / 28T`) | `125 GiB` | Heterogeneous 2-GPU PCIe host (`CUDA_DEVICE_ORDER=PCI_BUS_ID`) |
| **Workstation D** | `1x Quadro RTX 5000` (`sm_75` Turing, `16 GiB`, `4 MB` L2) + `1x RTX 2080 Ti` (`sm_75` Turing, `11 GiB`, `5.5 MB` L2) | Intel Core i7-7700K (`4C / 8T`) | `62 GiB` | Low-RAM legacy workstation stress test (`sv_SE` locale) |

### 100% Public Datasets

| Dataset | Accession | Particle / Movie Specs | Benchmarks Covered |
|---|---|---|---|
| ***P. falciparum* 80S Ribosome** | **EMPIAR-10028** | `105,247` particles, `360^3` (`1.34 A/px`, `C1`); plus `30,000`-particle upsampled `448^3` and `512^3` stacks | Full Refine3D (Std & Blush), iso-iteration `it000`/`it021`, Class2D VDAM & EM, InitialModel `K=3`, Class3D sweeps (`K=2..8`, `T=1..8`, align/skip, Std/Blush), 2-Body Multi-Body, Focused 40S RAM-subtraction, `> 6.0 A` phase-randomized null controls, CtfRefine, Subtract, Reconstruct, MaskCreate, PostProcess, LocalRes, SIDESPLITTER, cold-cache NVMe vs NFS |
| **Beta-Galactosidase Tutorial** | **EMPIAR-10204** | `24` K2 movies (`0.885 A/px`), `4,760` particles (`256^3`, `D2`) | MotionCorr (`--use_own` CPU/GPU), CTFFIND 5.0.2, AutoPick (LoG & Topaz daemon), Extract, Class2D VDAM, InitialModel `K=3`, Refine3D (Std & Blush), Class3D sweeps, CtfRefine, Bayesian Polishing (Training + Apply CPU/GPU + parameter invariance), LocalRes, MaskCreate, PostProcess, SIDESPLITTER |
| **Pre-Catalytic Spliceosome** | **EMPIAR-10180** | `327,490` particles, 4-body Multi-Body metadata | `relion_flex_analyse` 4-body PCA / movie generation |

Across all 5 workstations, **`1,571 / 1,579`** public benchmark jobs passed (`99.5%`, including **`73 / 73`** in `v5.0.4`, **`239 / 239`** in `v5.0.3`, **`100 / 100`** edge-case checks + all `v5.0.4` live `=2` self-checks, **`18 / 18`** Stock 5.1.1 `job.star` interop checks, and **`0` Neon GPU OOMs**).

---

## 2. Headline Public SPA Speedups & 6-GPU Dynamic VRAM

![Headline Public SPA Speedups and 6-GPU VRAM](benchmarks/fig1_headline_speedups.png)

*Figure 1: End-to-end public SPA pipeline speedups in workflow order on Workstation A (`2x RTX 4090 + 24C CPU`, left), opt-in GPU utility speedups on public `80S 360^3` (top right), and dynamic peak GPU VRAM vs Stock RELION 5.1.1 across all 6 GPU tiers with zero manual `--free_gpu_memory` tuning and zero OOMs (bottom right).*

| Pipeline Stage | Scope | Public Dataset | Hardware | Stock 5.1.1 | Neon `v5.0.4` | Speedup | Peak VRAM / Notes |
|---|---|---|---|---:|---:|---:|---|
| **`MotionCorr --use_own`** | Full (24 K2 mov) | EMPIAR-10204 | RTX 4090 (`--gpu`) | `93.9 s` | **`14.3 s`** | **`6.55x`** | `5.89x` Blackwell, `8.20x` 3080 Ti |
| **`CTFFIND 5.0.2` (batch)** | Full (24 mics, `1T -> 12T`) | EMPIAR-10204 | 24C CPU | `7.70 s` | **`0.59 s`** | **`13.05x`** | `11.88x` 12C Zen 4, `9.16x` 14C Skylake-X |
| **`AutoPick` Topaz daemon** | Full (24 mics) | EMPIAR-10204 | RTX 4090 | `73.4 s` | **`6.61 s`** | **`11.11x`** | `8.51x` Blackwell, `9.32x` 3080 Ti; bit-exact |
| **`AutoPick` LoG (`--j`)** | Full (24 mics, `1T -> 12T`) | EMPIAR-10204 | 24C CPU | `17.0 s` | **`4.44 s`** | **`3.83x`** | `4.37x` 12C Zen 4, `5.55x` 14C Skylake-X |
| **`Extract --gpu`** | Full (4,760 pts) | EMPIAR-10204 | RTX 4090 | `9.33 s` | **`2.24 s`** | **`4.17x`** | `4.39x` Blackwell, `4.79x` 3080 Ti |
| **`Class2D VDAM` (`K=100`)** | Full (200 it) | EMPIAR-10028 80S (105k) | 2x / 1x RTX 4090 | `25.0` / `28.4 m` | **`1.8`** / **`2.1 min`** | **`13.86x`** / **`13.34x`** | 2-GPU `108.0 s` (`1.47x` vs `v5.0.3`), beats 1-GPU across all hosts |
| **`Class2D EM` (`K=50`)** | 25 it (10k) | EMPIAR-10028 80S | 2x RTX 4090 | `359.1 s` | **`61.7 s`** | **`5.82x`** | `22.0 -> 1.6 GiB`; Stack CC `0.999999` |
| **`InitialModel K=3`** | Full (200 it, 1-GPU) | EMPIAR-10028 80S (105k) | RTX 4090 | `59.3 min` | **`6.1 min`** | **`9.65x`**\* | Branch-matched: `8.25x` Ada, `6.02x` 3080 Ti; Beta-Gal `16.3x` |
| **`Refine3D` Std (stream)** | Full (29 it Neon / 31 it Stock, `3.26 A`) | EMPIAR-10028 80S (105k) | 2x RTX 4090 | `134.5 min` | **`12.8 min`** | **`10.50x`** | Stock PP `3.25946 A` (exact); `0 / 105,247` subset swaps |
| **`Refine3D` + Blush (FP32)** | Full (35 it, `3.22 A`) | EMPIAR-10028 80S (105k) | 2x RTX 4090 | `329.3 min` | **`22.5 min`** | **`14.64x`** | `256 -> 84 GiB` Host RAM (`3.1x` less) |
| **`Class3D` Align + Blush** | Fixed (5 it, 20k) | EMPIAR-10028 80S | 2x RTX 4090 | `560.1 s` | **`67.6 s`** | **`8.28x`** | `22.0 -> 8.5 GiB`; `10.61x` at `K=8` |
| **`Class3D --skip_align` + Blush** | Fixed (10 it, `K=8`, `10k`) | EMPIAR-10028 80S | 2x RTX 4090 | `34.0 min` | **`2.7 min`** | **`12.77x`** | `13.79x` 3080 Ti, `7.47x` Blackwell (`9.81x` opt-in BF16) |
| **`Multi-Body` (2-Body)** | Fixed (5 it, 105k) | EMPIAR-10028 80S | 2x RTX 4090 | `28.3 min` | **`5.1 min`** | **`5.60x`** | `1.42x-2.04x` vs `v5.0.3` across 5 hosts; bit-exact Stock PP + Half-2 canary |
| **`flex_analyse` (4-Body)** | Full (327k pts) | EMPIAR-10180 Spliceosome | 24C CPU | `140.6 s` | **`60.8 s`** | **`2.31x`** | Identical PCA eigenvalues |
| **`CtfRefine` Full Aberr** | Full (`10k` pts) | EMPIAR-10028 80S | RTX 4090 (`--gpu`) | `312.6 s` | **`49.7 s`** | **`6.29x`** | `6.34x` Blackwell, `5.96x` Ada, `6.72x` 3080 Ti |
| **`CtfRefine --reg_defocus_sigma 300`** | Full (`4.8k` pts) | EMPIAR-10204 | RTX 4090 (`--gpu`) | `20.15 s` (`v5.0.2`) | **`3.27 s`** | **`6.16x`** vs `v5.0.2` | `3.80x-6.68x` across all 5 hosts; FP64 `max_rel <= 2.15e-13` |
| **`Polish Training` (`--params3`)** | Full (`--min_p 3000`) | EMPIAR-10204 | 24C CPU | `15.3 min` | **`2.3 min`** | **`6.74x`** | `6.78x` 12C Zen 4; exact `0.45 1290 2.655` |
| **`Polish Apply` (CPU / 2-GPU MPI)** | Full (24 mov, 4.8k) | EMPIAR-10204 | 24C CPU / 2x 4090 | `225.6 s` | **`15.4`** / **`15.5 s`** | **`14.61x`** / **`14.58x`** | 2-GPU FP64 now beats CPU on 4/5 hosts (`14.65 s` opt-in FP32) |
| **`Particle Subtract --gpu`** | Full (105k pts, 8T CPU base) | EMPIAR-10028 80S | RTX 4090 | `7.5 min` | **`13.0 s`** | **`34.54x`** | `3.9 GiB` VRAM |
| **`Reconstruct 3D --gpu`** | Full (105k pts, 1T CPU base) | EMPIAR-10028 80S | RTX 4090 | `12.4 min` | **`22.3 s`** | **`33.38x`** | Exact FP64 GPU M-step (`5.3 GiB`) |
| **`Reconstruct 3D --pad 3` (`1083^3`)** | Full (`>30 GiB` M-step) | EMPIAR-10028 80S | RTX 4090 (`--gpu`) | `724.6 s` (CPU M-step) | **`45.1 s`** | **`16.05x`** vs `v5.0.2` | Exact FP64 slab/pencil (`r=1.000000000000`, `0` OOMs down to 11G) |
| **`SIDESPLITTER --gpu`** | `360^3` default half-maps | EMPIAR-10028 80S | RTX 4090 | `232.8 s` | **`6.08 s`** | **`38.30x`** | `61.19x` on `256^3`; pure-CLI GPU auto-inherited in `v5.0.3` |
| **`MaskCreate --gpu`** | Full (`360^3`) | EMPIAR-10028 80S | RTX 4090 | `32.5 s` | **`0.47 s`** | **`69.04x`** | `1.5 GiB` VRAM |
| **`PostProcess --gpu`** | Full (`360^3`) | EMPIAR-10028 80S | RTX 4090 | `9.72 s` | **`2.10 s`** | **`4.63x`** | `6.33x` on Beta-Gal `256^3` |
| **`LocalRes --gpu`** | Full (`360^3`, 4-rank MPI base) | EMPIAR-10028 80S | RTX 4090 | `54.0 min` | **`49.6 s`** | **`65.40x`** | `84.05x` on Beta-Gal `256^3` (`7.1 s`) |

---

## 2A. RELION-5 Neon `v5.0.4` Release Gains Over `v5.0.3` (Group A Slow-Storage + Group B Compute)

![v5.0.4 Release Gains Over v5.0.3](benchmarks/fig10_v504_release_gains.png)

*Figure 10: Default-ON, math-preserving `v5.0.4` gains over `v5.0.3` across all 5 workstations and 4 NVIDIA generations: 2-GPU `Class2D VDAM` surpassing 1-GPU on every 2-GPU workstation including PCIe ACS and heterogeneous `3080 Ti + 2080 Ti` (Panel A), zero-copy `Multi-Body` GPU acceleration (`1.42x-2.04x` faster across all 5 workstations, 0 OOMs down to 11 GiB, Panel B), double-buffered 2-stream `1083^3` `--pad 3` slab streaming on `11-16 GiB` GPUs + small-L2 `diff2_fine` swizzling on `4 MiB` L2 Quadro RTX 5000 (Panel C), and real-NFS Group A acceleration (`Async 3D Checkpoints`, `MotionCorr Prefetch`, `Subtract Stage-Out`, and persistent `RELION_LOCAL_CACHE` surviving a 50% `Select` subset with `60/60` warm hits and `0` NFS reads, Panel D).*

### `v5.0.4` Real-NFS & Persistent NVMe Cache Verification Summary

| Group A Feature (`RELION_*=0/1/2`) | Workload (Real NFS) | `v5.0.3` / `mode=0` | `v5.0.4` (`mode=1`) | Live `=2` Self-Check / Verification |
|---|---|---:|---:|---|
| **`RELION_LOCAL_CACHE`** (MPI lazy + warm + 50% `Select`) | 60 `.mrcs` stacks (`5,366` pts) on NFS | `32.42 s` (NFS) | `32.33 s` (Pass 1 lazy) -> `31.09 s` (warm) -> **`30.38 s`** (post-`Select`) | `60/60` hits, `0` NFS reads after `Select`; `=2` PASS (`4,499` chunks / `3,104 MiB` byte-exact); `--keep_scratch`/`--reuse_scratch`/`--preread_images`/`--auto_scratch` ALL PASS |
| **`RELION_ASYNC_3D_WRITE`** | `Refine3D` `360^3` checkpoint write on NFS | `60.00 s` | **`51.50 s`** (**`1.17x`**) | `=2` PASS (`55.58 s`) |
| **`RELION_MOVIE_PREFETCH`** | `MotionCorr --use_own` (8 Beta-Gal movies on NFS) | `26.19 s` | **`24.62 s`** (**`1.06x`**) | `=2` PASS (`126,550,106` bytes byte-exact) |
| **`RELION_LOCAL_STAGE_OUT`** + `RLIMIT_NOFILE` | `Subtract --gpu` output flush to NFS | `8.56 s` | **`7.78 s`** (**`1.10x`**) | `=2` PASS (`9.31 s`), soft `RLIMIT_NOFILE` lift PASS |
| **FLTK GUI NFS Advisor + `job.star` Compat** | All 18 default SPA job types | `13/13` | **`18/18` PASS** | `0` Stock RELION 5.1.1 stderr warnings |

---

## 2B. RELION-5 Neon `v5.0.3` Release Gains Over `v5.0.0` / `v5.0.2`

![v5.0.3 Release Gains Over v5.0.0 and v5.0.2](benchmarks/fig9_v503_release_gains.png)

*Figure 9: Default-ON, math-preserving `v5.0.3` speedups over `v5.0.0`/`v5.0.2` across all 5 workstations and 4 NVIDIA generations: exact FP64 `1083^3` (`360^3 --pad 3`) slab/pencil GPU M-step (Panel A), `Refine3D` high-`--j` thread-scaling fix (Panel B), GPU-accelerated regularized `CtfRefine --reg_defocus_sigma 300` (Panel C), and 1-GPU `Class2D VDAM` host-pipeline speedup plus warm-cache NFS & GPU Polishing highlights (Panel D).*

---

## 3. Cross-Architecture Validation: 6 GPU Tiers Across 4 NVIDIA Generations

![Cross-Architecture 6-GPU Ladder](benchmarks/fig2_cross_architecture_gpus.png)

*Figure 2: Single-GPU Neon wall-time ladder on public EMPIAR-10028 80S (`it021`, `Class2D VDAM`, `InitialModel K=3`) across all 6 GPU tiers and 4 NVIDIA generations (Panel A), and same-workstation speedups over Stock RELION 5.1.1 across 6 matched `360^3` workloads with zero OOMs down to `11 GiB` VRAM and `62 GiB` host RAM (Panel B).*

### Single-GPU `80S 360^3` Performance Across All 6 GPU Tiers

| GPU Tier (Arch, VRAM, L2) | `80S it021` 1-GPU Neon (s) | `Class2D VDAM` 1-GPU Stock -> Neon | `InitialModel K=3` 1-GPU Stock -> Neon | `Class3D 360^3 Skip K=8 Blush` Speedup | `CtfRefine Full Aberr` GPU Speedup |
|---|---:|---:|---:|---:|---:|
| **RTX 4090** (`sm_89`, `24G`, `72M` L2) | **`51.8 s`** | `1,703 -> 128 s` (**`13.34x`**) | `3,561 -> 369 s` (**`9.65x`**\*) | **`12.77x`** | **`6.29x`** |
| **RTX PRO 4000 Blackwell** (`sm_120`, `24G`, `48M` L2) | **`69.3 s`** | `1,685 -> 136 s` (**`12.36x`**) | `3,790 -> 382 s` (**`9.93x`**\*) | **`7.47x`** | **`6.34x`** |
| **RTX 4000 Ada** (`sm_89`, `20G`, `48M` L2) | **`90.8 s`** | `1,362 -> 165 s` (**`8.23x`**) | `3,669 -> 445 s` (**`8.25x`**) | **`5.31x`** | **`5.96x`** |
| **RTX 3080 Ti** (`sm_86`, `12G`, `6M` L2) | **`99.0 s`** | `2,185 -> 195 s` (**`11.20x`**) | `5,328 -> 885 s` (**`6.02x`**) | **`13.79x`** | **`6.72x`** |
| **RTX 2080 Ti** (`sm_75`, `11G`, `5.5M` L2) | **`178.3 s`** | `2,176 -> 223 s` (**`9.75x`**) | `5,400 -> 1,001 s` (**`5.40x`**) | **`7.63x`** | **`7.04x`** |
| **Quadro RTX 5000** (`sm_75`, `16G`, `4M` L2, 4C/62G) | **`257.1 s`** | `2,307 -> 566 s` (**`4.07x`**) | `3,913 -> 1,162 s` (**`3.37x`**\*) | **`5.34x`** | **`5.19x`** |

> **\*Note on `80S InitialModel K=3` VDAM stochastic bifurcation**: Under identical CLI parameters (`--denovo_3dref --grad --K 3 --healpix_order 1 --random_seed 1`), 3D VDAM on this homogeneous 80S stack exhibits an inherent bimodal bifurcation after iteration ~85 in **both** Stock 5.1.1 and Neon: either all 3 classes stay cleanly low-pass filtered around `~17.9 A`, or a low-occupancy class triggers `updateCurrentResolution()` runaway to `~4.2 A` (filling `class002`/`class003` with high-frequency noise while `class001` retains the 80S structure; Stock vs Neon `class001` raw CC = `0.9691`, 20 A low-pass CC = `0.9850`). On 1-GPU RTX 4090 and Blackwell, Stock took the heavier `4.23 A` branch while Neon stayed on `17.87 A` (inflating raw wall-time ratio); on Quadro RTX 5000 the exact opposite occurred (Stock `17.87 A` vs Neon `4.39 A`, still `3.37x` faster). On strictly branch-matched 80S runs (`4.2-4.6 A` for both), Neon achieved **`8.25x`** (4000 Ada 1-GPU), **`7.58x`** (2x Ada), **`6.02x`** (3080 Ti), and **`5.40x`** (2080 Ti). On Beta-Gal `InitialModel K=3` (where both Stock and Neon converged cleanly to `18.74 A` on every workstation), Neon achieved **`16.3x`** (Blackwell), **`13.8x`** (4000 Ada), and **`9.1x`** (Quadro RTX 5000).

---

## 4. Silicon Scaling Unlock (Ada vs Blackwell vs 4090) & Cold-Cache NVMe vs NFS

![Hardware Scaling Unlock and Cold-Cache NVMe vs NFS](benchmarks/fig8_hardware_scaling_and_io.png)

*Figure 8: Relative 2-GPU throughput normalized to `2x RTX 4000 Ada` under Stock 5.1.1 vs Neon `v5.0.4` (Panel A) and strictly cold-cache (`drop_caches`) local NVMe vs shared NFS timings on `20k 360^3` 3-iteration `Refine3D` (Panel B).*

Two system-level findings stand out across our controlled workstation comparisons:

1. **Stock RELION 5.1.1 flattens faster GPUs; Neon unlocks the hardware**:
   - On `80S it021 (105k)`, Stock RELION actually ran `2x RTX 4090` (`315.5 s`, `0.93x`) **slower** than `2x RTX 4000 Ada` (`294.6 s`, `1.00x`), and left `2x RTX PRO 4000 Blackwell` (`299.9 s`, `0.98x`) completely flat despite identical `12C TR PRO 7945WX / 250 GiB RAM` host twins!
   - Under Neon `v5.0.4`, clean silicon scaling re-emerges: `2x RTX 4090` (`32.3 s`, **`1.56x`**) > `2x RTX PRO 4000 Blackwell` (`41.6 s`, **`1.22x`**) > `2x RTX 4000 Ada` (`50.6 s`, `1.00x`).
   - On the controlled **Blackwell vs Ada** twin comparison (`Workstation E` vs `Workstation B`, identical CPU/RAM), Blackwell leads by **`1.15x-1.22x`** on standard 3D refinement and jumps to **`1.38x-1.79x`** on Blush-regularized 3D workloads (`Refine3D+Blush 20k` `1.38x`, `Class3D+Blush 20k` `1.58x`, `512^3+Blush` `1.67x`, `360^3 Skip K=8 + Blush` `1.79x`), reflecting Blackwell's higher GDDR7 bandwidth and 5th-generation Tensor Core throughput.
2. **Cold- & Warm-Cache Shared NFS I/O (`RELION_IO_NFS_OPT=1`, `--auto_scratch`, and `v5.0.4` `RELION_LOCAL_CACHE_DIR`)**:
   - With Linux page caches explicitly evicted before every run (`20k 360^3`, 3-iter `Refine3D`), Neon streaming from local NVMe finishes in **`37.1 s`**, whereas streaming directly from shared NFS took **`423.0 s`** (**`11.4x` slower**), and even NFS `--preread_images` (`144.7 s`) remained **`4.1x` slower** than local NVMe (`35.3 s`).
   - In `v5.0.3`, `RELION_IO_NFS_OPT=1` sped up warm-cache multi-file NFS reads across `1,082` `.mrcs` stacks (`ulimit -Sn 1024`) by **`2.94x`** on first pass (`300.6 -> 102.3 ms`) and **`2.46x`** steady-state (`16.09 -> 6.55 ms/it`). On single-stack `20k` NFS (`ribo20k.mrcs`) controlled A/B tests (archived in `benchmark_data.json` / `nfs_ab_results.json`), `RELION_IO_NFS_OPT=1` reduced streaming time from `98.9 s -> 91.5 s`, while opt-in **`--auto_scratch`** staged to local NVMe and dropped runtime to **`55.2 s`** (matching `--preread_images` at `54.4 s`, with `42%` less host RAM as measured in `v503_b6_nfs`: `32.3 -> 18.8 GiB`). Starting in **`v5.0.4`**, pair Neon with the persistent source-mirrored **`RELION_LOCAL_CACHE_DIR`** (plus async 3D checkpoints, 1-movie prefetch, and local stage-out; see [`STORAGE_AND_SLURM_CACHE.md`](STORAGE_AND_SLURM_CACHE.md)) or legacy `--scratch_dir` / `--auto_scratch` whenever raw particle stacks live on network storage.

---

## 5. Bayesian Polishing CPU/GPU Crossover & Parameter Sensitivity

![Polishing Crossover and Parameter Sweeps](benchmarks/fig3_class2d_initmodel_polishing.png)

*Figure 3: Bayesian Polishing Apply across 4 CPU tiers showing the CPU vs 2-GPU MPI crossover where `v5.0.3` async GPU polishing beats matched-core CPU on 4 of 5 workstations and ties 24C Zen 4 (Panel A), `Class2D VDAM` sensitivity across `tau`, `maxres`, and `K` (Panel B), and Polishing parameter invariance across motion priors, B-factor windows, box rescaling, `float32` output, and frame subsets (Panel C).*

- **CPU/GPU crossover for Polishing Apply (`v5.0.3` async GPU pipelining flips the crossover on 4 of 5 hosts)**: With `v5.0.3` async TIFF decode + pinned H2D ring overlap (`RELION_POLISH_GPU_ASYNC=1`), exact-FP64 **2-GPU MPI GPU polishing** speeds up by **`1.24x-1.87x`** over `v5.0.0` and now **beats matched-core CPU polishing on 4 of 5 workstations**: `12C Blackwell` (`17.7 s` GPU vs `23.8 s` CPU / `18.7 s` HT), `12C Ada` (`20.8 s` GPU vs `24.7 s` CPU), `14C Skylake-X` (`27.2 s` GPU vs `34.3 s` CPU / `28.8 s` HT), and `4C Kaby Lake` (`52.8 s` GPU vs `74.5 s` CPU), while matching `24C Zen 4` (`15.5 s` 2-GPU FP64 vs `15.4 s` 24C CPU; opt-in `RELION_POLISH_GPU_FP32=1` reaches `14.65 s`). On single-GPU workstations with >= 12 CPU cores, hardened multi-core CPU polishing (`15.4-34.3 s`) remains fastest.
- **Parameter invariance**: Speedups remain uniformly high across `Class2D VDAM` (`tau = 1/2/4`, `maxres = 12/8 A`, `K = 50/200`: **`6.25x-7.70x`**) and across all 6 Bayesian Polishing parameter regimes (`1-GPU` `18.1-34.1 s` in `v5.0.3`, `CC >= 0.99999` vs Stock).

---

## 6. 100% Public Large-Box Scaling (`360^3`, `448^3`, `512^3`, 0 OOMs)

![Large-Box 3D Scaling on Public EMPIAR-10028](benchmarks/fig4_large_box_scaling.png)

*Figure 4: 100% public large-box scaling using `30,000` EMPIAR-10028 80S particles upsampled to `448^3` and `512^3` (`--pad 2`, 3 iterations) across `2x RTX 4090 (24 GiB)`, `2x RTX PRO 4000 Blackwell (24 GiB)`, and `2x RTX 4000 Ada (20 GiB)` with zero manual `--free_gpu_memory` flags and zero OOMs.*

| Box Size & Mode (`30k` Public 80S, `--pad 2`, 3 it) | Hardware | Stock 5.1.1 | Neon `v5.0.4` | Speedup | Neon Peak VRAM | Notes |
|---|---|---:|---:|---:|---:|---|
| **`360^3` Refine3D Std / Blush** | `2x RTX 4090 (24G)` | `172.7` / `401.7 s` | **`43.4`** / **`84.9 s`** | **`3.98x`** / **`4.73x`** | `7.3` / `9.4 GiB` | Clean headroom |
| **`448^3` Refine3D Std / Blush** | `2x RTX 4090 (24G)` | `324.7` / `834.8 s` | **`60.6`** / **`101.5 s`** | **`5.36x`** / **`8.23x`** | `12.8` / `15.8 GiB` | Zero tuning |
| **`512^3` Refine3D Std / Blush** | `2x RTX 4090 (24G)` | `567.2` / `1,068.3 s` | **`81.2`** / **`123.4 s`** | **`6.98x`** / **`8.66x`** | `18.4` / `22.4 GiB` | Fits `24 GiB` cleanly |
| **`448^3` Refine3D Blush** | `2x PRO 4000 BlkW (24G)` | `678.6 s` | **`143.7 s`** | **`4.72x`** | `15.7 GiB` | `0` OOMs |
| **`512^3` Refine3D Std / Blush** | `2x PRO 4000 BlkW (24G)` | `554.1` / `1,027.4 s` | **`102.1`** / **`163.8 s`** | **`5.43x`** / **`6.27x`** | `10.3` / `22.3 GiB` | Host RAM `152.6 -> 54.4 GiB` (`-64%`) |
| **`512^3` Refine3D Std / Blush** | `2x RTX 4000 Ada (20G)` | `656.2` / `1,231.0 s` | **`106.1`** / **`274.0 s`** | **`6.19x`** / **`4.49x`** | `17.9` / `18.2 GiB` | Fits **`20 GiB`** without OOM |

---

## 7. Complete Public SPA Pipeline & Class3D / Opt-In Feature Matrix

![Full Public SPA Pipeline Speedups](benchmarks/fig5_full_spa_pipeline.png)

*Figure 5: Complete 10-stage Beta-Galactosidase (`EMPIAR-10204`) speedups across 3 workstations (Panel A) and 16-stage 80S Ribosome (`EMPIAR-10028`) + Spliceosome (`EMPIAR-10180`) speedups on `2x RTX 4090` (Panel B, `[Log10 Scale]`).*

![Class3D Parameter Sweep and SIDESPLITTER GPU](benchmarks/fig7_class3d_and_features_matrix.png)

*Figure 7: `Class3D` parameter sweep across `K = 2, 4, 6, 8` (align and `--skip_align`, with FP32 Blush) across all 6 GPU tiers (Panel A), and `SIDESPLITTER v1.2` CPU vs GPU acceleration on `256^3` and `360^3` half-maps (`35.5x-61.2x` vs Stock CPU, Panel B).*

---

## 8. Thread/Pool Tuning, Gold-Standard Integrity & Visual 2D Parity

![Thread Tuning and Gold-Standard Verification](benchmarks/fig6_tuning_and_gold_standard.png)

*Figure 6: `-np / --j / --pool` scaling sweep across all three 2-GPU workstations (`4090`, `Blackwell`, `4000 Ada`) showing that `v5.0.3`'s adaptive GPU scorer cap eliminates the `--j 12..24` slowdown while preserving `-np 3 --j 8 --pool 64..128` as the peak sweet spot (Panel A), and Gold-Standard integrity & parity verification including `> 6.0 A` phase-randomized null controls indicating no overfitting in this test (Panel B).*

### Gold-Standard Isolation & Parity Checklist

| Verification Gate | Public Dataset | Result | Pass Criterion |
|---|---|---|---|
| **Official Stock 5.1.1 PostProcess** | EMPIAR-10028 80S (`105k`, `C1`) | **`3.25946 A`** (exact match to Stock `3.25946 A`, `v5.0.3` `768.7 s`) | Identical GS-FSC resolution |
| **Random-Subset Isolation** | EMPIAR-10028 80S (`105,247` pts) | **`0 / 105,247`** subset mismatches | Zero half-set swaps |
| **Half-2 Corruption Canary** | EMPIAR-10028 80S | Half-1 pose diff = **`0.0000`**, Half-1 map diff = **`0.0000`** | Zero cross-half leakage |
| **Same-Half vs Opposite-Half Cross-FSC (`3.5 A`)** | EMPIAR-10028 80S | Same-half `0.9580` vs Opposite-half `0.2714` | Preserved independent half-sets |
| **Flipped-Hand Negative Control** | EMPIAR-10028 80S | Z-flip CC = `0.2494` vs unflipped **`0.9974`** | Preserved exact handedness |
| **High-Res Phase-Randomized Masked FSC** | EMPIAR-10028 80S (`shells 140-178`) | Mean = **`0.0007`** (unmasked noise `0.0026`) | Zero high-frequency overfitting |
| **`> 6.0 A` Phase-Randomized Null Controls** | EMPIAR-10028 80S (`30k`) | Stock **`6.03 A`**, `--per_particle_scale` **`6.03 A`** (`5.18x`), `--dynamic_automask` **`6.03 A`** (`5.44x`) | Indicates no overfitting in this test (`delta = 0.00 A`) |
| **Beta-Galactosidase D2 Map CC (`v5.0.3`)** | EMPIAR-10204 (`256^3`) | Stock PP **`3.12429 A`** (exact); Masked CC = **`0.999999`** (`run_class001` `1.000000`) | Nearly identical in this tested case |
| **`1083^3` `--pad 3` FP64 Slab/Pencil M-Step** | EMPIAR-10028 (`360^3 --pad 3`) | **`r = 1.000000000000`**, `rms_rel = 1.61e-13`, `max_rel = 8.28e-11` | Exact IEEE-754 FP64 parity (`16.05x` faster) |
| **80S Class2D EM Stack CC** | EMPIAR-10028 (`K=100`, `105k`) | Stack CC = **`0.999999`** vs Stock | Visually and numerically nearly identical in this tested case |
| **Polishing Apply Mean Stack CC** | EMPIAR-10204 (`24` `.mrcs`) | Mean CC = **`0.999994`** vs Stock | Exact frame-trajectory parity |
| **Multi-Body 2-Body Parity & Half-2 Canary (`v5.0.4`)** | EMPIAR-10028 (`105k`, `360^3`) | Stock PP **`3.6000 A`** (body 1) & **`3.8592 A`** (body 2) exact (`r = 0.99993-0.999996`); Half-2 canary **`0 / 980`** Half-1 diffs | Bit-exact parity & zero cross-half leakage |
| **Stock RELION 5.1.1 `job.star` Interop** | All 18 default SPA job types | **`18 / 18` PASS**, `0` stderr bytes | Bidirectional project compatibility |
| **Cross-Workstation Edge-Case Matrix (`v5.0.3` + `v5.0.4`)** | EMPIAR-10028 + EMPIAR-10204 | **`100 / 100` PASS** + all `v5.0.4` `=2` self-checks & legacy scratch PASS | `0` OOMs, `0` locale/self-check failures |

### Side-by-Side Visual 2D Class Cross-Validation (`EMPIAR-10028`, `105,247` Particles)

![Side-by-Side 80S Class2D VDAM Stock vs Neon Contact Sheet](benchmarks/contact_sheet_80s_class2d_vdam.png)

*Side-by-side contact sheet of the top 25 most populated `Class2D VDAM` (`K = 100`, `105,247` particles, 200 iterations, `1x RTX 4090`) 2D class averages from Stock RELION 5.1.1 (`28.4 min`, `21.3 GiB` VRAM) vs RELION-5 Neon `v5.0.0` (`3.3 min`, **`8.62x` faster**, `3.0 GiB` VRAM), showing matching secondary-structure detail and class occupancy distributions.*

![80S Class2D EM Top 50 Contact Sheet](benchmarks/contact_sheet_80s_class2d_em25.png)

*Top 50 of 100 `Class2D EM` (`105,247` particles, `360^2`, 25 iterations) 2D class averages from RELION-5 Neon `v5.0.0` (`10.1 min` on `2x RTX 4090`, `2.1 GiB` VRAM).*
