# Opt-In Algorithmic Extensions & Ecosystem Tools

In addition to the default, math-preserving performance engine, **RELION-5 Neon** includes an **opt-in** suite of modern single-particle cryo-EM algorithmic extensions, anisotropy restoration tools, diagnostics, and FLTK GUI integrations.

> **Strict Opt-In & Compatibility Guarantee**
> - **100% Opt-In**: When none of the flags or GUI controls below are enabled, RELION-5 Neon executes stock RELION 5.1.1 algorithms identically.
> - **Bidirectional Project Compatibility**: Existing Stock RELION 5 projects open seamlessly in Neon; Neon-generated STAR files (reusing standard `_rlnCtfScalefactor`), half-maps, and masks remain fully readable in Stock RELION 5.1.
> - **Anti-Overfitting Verification**: All native algorithmic extensions passed hard phase-randomized (`> 6.0 A`) null controls (`mean unmasked FSC < 5 A <= 0.008`, zero false resolution breakthroughs) and Phase-Randomized Masked FSC tail gates (`PR_max < 0.05`).

---

## Quick Decision Guide

| Dataset / Challenge | Recommended RELION-5 Neon Workflow | GUI Location |
|---|---|---|
| **Standard well-behaved SPA complex** | **Dynamic Auto-Masking** + **Blush**; add **Per-Particle Scale** for mixed ice or tilted data | `3D auto-refine -> Neon` |
| **Tilted / thick-ice / mixed-contrast data** | **Spatially Regularized Defocus (`300 A` soft tilt-plane)** in `CtfRefine` + **Per-Particle Scale (Lagged-EM, `prior=4.0`)** + **Blush** | `CTF refinement -> Neon` + `3D auto-refine -> Neon` |
| **Membrane protein / micelle / crowded ice** | **Dynamic Auto-Masking** + **Dynamic Mask Envelope** + **SideSplitter GPU** or **Blush** | `3D auto-refine -> Neon` |
| **Zero-neural-network local regularization** | **SideSplitter v1.2 GPU** + **Dynamic Auto-Masking** | `3D auto-refine -> Neon` |
| **Preferred orientation / stretched map** | **Post-Hoc spIsoNet** in `PostProcess` (30-100x faster & sharper than in-loop), or zero-NN **Orientation Rebalance** (`orient --rebalance`) | `Post-processing -> Neon` or `Neon -> Tools` |
| **Small flexible domain / local refinement** | **True Focused Local Refinement** (COM-pivot + on-the-fly Gold-Standard half-map subtraction in RAM = **0 GB disk bloat**) + **PPS** | `3D auto-refine -> Neon` |
| **Focused 3D Classification (`--skip_align`)** | **True Focused Classification** + **Frozen Consensus Scale** (`--per_particle_scale_consensus_init`) + **Early-Stop (`2%`)** | `3D classification -> Neon` |
| **Continuous conformational heterogeneity** | **RECOVAR** (isolated Python 3.11 JAX/CUDA env, `zdim >= 4`) | `Neon -> Tools -> RECOVAR` |
| **Anisotropy & convergence QC** | **`relion_neon_diag`** (`orient`, `class3d`, `scale`) | `Post-processing -> Neon` or `Neon -> Tools` |

---

## 1. Per-Particle Intensity Scaling (`--per_particle_scale`)

### Motivation & Mathematical Formulation
Particles within the same optics group frequently show systematic contrast differences from ice-thickness gradients, stage tilt, or radiation damage. Stock RELION shares one group scale factor (`rlnGroupScaleCorrection`) across many particles, allowing brighter particles to dominate alignment and dimmer particles to be sorted into spurious low-occupancy classes during `Class3D`.

RELION-5 Neon implements **Empirical-Bayes per-particle intensity scaling** stored directly in RELION's standard `_rlnCtfScalefactor` column:

#### A. Lagged-EM Per-Particle Scale (Default, Recommended: `relion_refine[_mpi]`)
Given experimental Fourier image $X_i(k)$, CTF $C_i(k)$, projected model $V_{\phi,c}(k)$, noise variance $\sigma^2(k)$, and posterior weight $\gamma_{i,\phi,c}$, the MAP scale update under a conjugate Gaussian prior $\mathcal{N}(1, \tau_{\text{prior}}^{-1})$ is:

$$A_i = \sum_{\phi, c} \gamma_{i,\phi,c} \sum_{k} \frac{\operatorname{Re}\!\left(X_i^*(k)\, C_i(k)\, V_{\phi,c}(k)\right)}{\sigma^2(k)}, \qquad B_i = \sum_{\phi, c} \gamma_{i,\phi,c} \sum_{k} \frac{\left|C_i(k)\, V_{\phi,c}(k)\right|^2}{\sigma^2(k)}$$

$$\hat{s}_i^{\text{raw}} = \frac{A_i + \tau_{\text{prior}}}{B_i + \tau_{\text{prior}}}, \qquad s_i^{(t+1)} = \operatorname{clip}\!\left(\frac{\hat{s}_i^{\text{raw}}}{\bar{s}_{\text{half}}},\; s_{\min},\; s_{\max}\right)$$

- **Gold-Standard Half-Set Purity**: Mean normalization $\bar{s}_{\text{half}}$ is computed strictly independently per random half-set (`Half 1` and `Half 2` never share statistics).
- **Shrinkage Prior ($\tau_{\text{prior}} = 4.0$ default)**: High-SNR particles converge to data-driven ML scales ($A_i/B_i$), while noisy particles shrink smoothly toward `1.0`.

#### B. Deep Joint Profiled Scale (Experimental: `relion_refine_pps_exp[_mpi]`)
Compiled as a separate binary so standard `relion_refine` incurs zero register overhead. Inside the CUDA E-step kernel, the squared residual is profiled analytically over the pose-optimal scale $s^*(\phi)$ for every candidate pose $\phi$:

$$s^*(\phi) = \operatorname{clip}\!\left(\frac{a_{i,\phi} + \tau_{\text{prior}}}{b_{i,\phi} + \tau_{\text{prior}}},\; s_{\min},\; s_{\max}\right), \qquad \operatorname{diff2}_{\text{prof}}(\phi) = \|X_i\|^2 - 2\,s^*(\phi)\,a_{i,\phi} + (s^*(\phi))^2\,b_{i,\phi} + \tau_{\text{prior}}\,(s^*(\phi) - 1)^2$$

#### C. Class3D Frozen Consensus Scale (`--per_particle_scale_consensus_init`)
Performs a single fast pass against the initial consensus 3D reference before Iteration 1 to estimate each particle's contrast scale $s_i$, then **freezes** $s_i$ across all `Class3D` iterations so class assignments cannot confound scale with occupancy.

| CLI Flag | Default | Description |
|---|---|---|
| `--per_particle_scale` | `off` | Enable Lagged-EM per-particle intensity scaling (`_rlnCtfScalefactor`). |
| `--per_particle_scale_prior <float>` | `4.0` | Gaussian prior precision $\tau_{\text{prior}}$ (`0` = pure ML). |
| `--per_particle_scale_start_iter <int>` | `2` | First iteration to update per-particle scales. |
| `--per_particle_scale_freeze_after_iter <int>` | `-1` | Freeze scales after iteration $N$ (`-1` = never; `0` = immediately). |
| `--per_particle_scale_min` / `_max` | `0.1` / `4.0` | Lower and upper scale clamps. |
| `--per_particle_scale_consensus_init` | `off` | Class3D mode: estimate once on consensus reference, then freeze. |
| `--reset_per_particle_scale` / `--no_per_particle_scale` | `off` | Reset scales to `1.0` or disable on `--continue`. |

---

## 2. Spatially Regularized Per-Particle Defocus (`relion_ctf_refine[_mpi]`)

Independent per-particle defocus fits can overfit high-frequency noise on small complexes or sparse micrographs, even though particles on the same micrograph physically lie near a smooth tilted 2D ice plane.

For each micrograph $m$ with $N_m \ge N_{\min}$ particles, independent ML estimates $d_i^{\text{ML}}$, and Fisher curvature weights $w_i$:
1. **Robust 2D Tilt-Plane Fit (Huber-IRLS)**: Fits $p_m(x, y) = \beta_0 + \beta_x (x - \bar{x}) + \beta_y (y - \bar{y})$ minimizing $\sum_{i \in m} w_i \rho_\delta(d_i^{\text{ML}} - p_m(x_i, y_i))$, optionally regularized toward CTFFIND-5 stage tilt metadata (`--reg_defocus_use_tilt_prior`).
2. **Regularized Nonlinear CTF Re-Optimization (`libLBFGS`)**:
   - **Soft Tilt-Plane Prior (`--reg_defocus_sigma`, recommended `300 A`, `0` = auto from CTFFIND-5 ice thickness)**: Injects the quadratic Gaussian prior $\frac{1}{2}\alpha_i(d_i - p_m(x_i, y_i))^2$ directly into RELION's full nonlinear Fourier CTF `libLBFGS` objective (with a per-particle 1D basin-escape check against the tilt-plane initialization).
   - **Joint Strict Tilt-Plane Fit (`--reg_defocus_plane`)**: Linearly reparameterizes all micrograph particle defoci onto the 3-DOF plane $(a, b, c)$ (or 1-DOF fixed-tilt intercept) and optimizes jointly inside `libLBFGS` against the Fourier CTF likelihood.

| CLI Flag | Default | Description |
|---|---|---|
| `--reg_defocus_sigma <double>` | `-1` (off) | Soft tilt-plane Gaussian prior $\sigma_z$ in Angstroms (`0` = auto from CTFFIND-5 ice thickness). |
| `--reg_defocus_plane` | `off` | Joint 3-DOF 2D tilt-plane optimization per micrograph. |
| `--reg_defocus_min_particles <int>` | `6` | Minimum valid particles per micrograph required for plane fitting (with Kish $N_{\text{eff}} \ge 5$). |
| `--reg_defocus_use_tilt_prior` | `off` | Regularize plane slope using CTFFIND-5 tilt metadata. |

---

## 3. Conservative Dynamic Auto-Masking (`--dynamic_automask`)

Once 3D auto-refine passes `--dynamic_automask_min_res` (default `12.0 A`) and `--dynamic_automask_min_iter` (default `3`), Neon forms the symmetric half-map average, low-pass filters it (`--dynamic_automask_lowpass`, default `15.0 A`), thresholds positive density, dilates by `--dynamic_automask_extend` (`6.0 A`), and applies a raised-cosine soft edge (`--dynamic_automask_edge`, `12.0 A`) in physical Angstroms.

- **Optional Outer Envelope (`--dynamic_automask_envelope <mask.mrc>`)**: Element-wise product with a loose outer mask prevents mask expansion into micelles, nanodiscs, or neighboring particles.
- **Unbiased FSC & Persistent Mask Output (`v5.0.8`)**: Automatically enables phase-randomized solvent-corrected FSC (`--solvent_correct_fsc`), writes per-iteration `run_itNNN_dynamic_mask.mrc` files, atomically maintains `run_dynamic_mask.mrc`, and registers `run_dynamic_mask.mrc` as a `Mask3D.mrc.relion` output node for direct use in `PostProcess`, `CtfRefine`, and `Display:`.
- **Direct `PostProcess --auto_mask` (`v5.0.8`)**: `relion_postprocess` also exposes opt-in `--auto_mask` (`--automask_lowpass 15`, `--automask_extend 6`, `--automask_edge 12` A, optional `--automask_threshold`, available on both CPU and FP64 `--gpu` and on the `PostProcess` `Neon` tab), saving `postprocess_automask.mrc` as a `Mask3D.mrc.relion` output node and running standard Chen phase-randomized FSC.

---

## 4. True Focused Local Refinement & Classification (`--focused_mask`)

Performs focused refinement and classification **natively in RAM with 0 GB of subtracted `.mrcs` disk bloat**:
1. **Automatic Center-of-Mass (COM) Pivoting**: Shifts the reference and angular search pivot by $-\mathbf{c}_{\text{foc}}$ so local rotations pivot directly around the flexible domain, then shifts output maps back by $+\mathbf{c}_{\text{foc}}$ into the original consensus frame.
2. **Gold-Standard-Pure On-the-Fly Signal Subtraction**: Builds $V_h^{\text{sub}} = (1 - M_{\text{foc}}) \odot V_h^{\text{cons}}$ once in RAM from `--focused_subtract_ref_half1/2` (Half 1 subtracts only Half 1; Half 2 subtracts only Half 2), snapshots consensus poses (`run_focused_consensus_poses.bin`), and subtracts $s_i C_i \mathcal{P}(V_{h(i)}^{\text{sub}}; \mathbf{R}_i^{(0)}, \mathbf{t}_i^{(0)})$ on the fly during each E-step.
3. **Automatic Solvent-Corrected FSC**: Automatically enables `--solvent_correct_fsc` in gold-standard focused `Refine3D` so small focused domains are not diluted by full-box solvent noise.

| CLI Flag | Default | Description |
|---|---|---|
| `--focused_mask <mrc>` | `""` | Soft 3D mask enclosing the target domain. |
| `--focused_subtract_ref_half1` / `_half2` | `""` | Independent consensus half-maps for Gold-Standard-pure RAM subtraction. |
| `--focused_subtract_ref <mrc>` | `""` | Single consensus map for subtraction (for `Class3D`). |
| `--no_focused_center_pivot` | `off` | Disable automatic COM pivoting (keep pivot at box center). |

---

## 5. Class3D Early-Stopping (`--class3d_early_stop_*`)

Tracks `current_changes_optimal_classes` each iteration and cleanly triggers convergence when fewer than `--class3d_early_stop_pct` (recommended `2.0%`) of particles switch classes for `--class3d_early_stop_patience` (default `2`) consecutive iterations past `--class3d_early_stop_min_iter` (default `10`).

---

## 6. Out-of-Process Ecosystem Tools (`neon_tools/`)

- **SideSplitter v1.2 GPU (`relion_sidesplitter_neon`)**: Native OpenMP + CUDA cuFFT local-SNR half-map regularization (zero neural network weights, `35.5x-61.2x` faster than Stock CPU SideSplitter, `/dev/shm` IPC). Starting in `v5.0.3`, `relion_refine` / `relion_refine_mpi` automatically forward each rank's assigned `--gpu` device ID into `SIDESPLITTER_GPU` when unset (`RELION_SIDESPLITTER_AUTO_GPU=1` default); manually exporting `SIDESPLITTER_GPU=0:1` (or `0`) is only needed to override or for standalone CLI runs.
- **spIsoNet Fixed-AMP (`relion_spisonet_neon`)**: Self-supervised 3D CNN anisotropy restoration with persistent `/dev/shm` daemon and GPU 3DFSC hook. **Always prefer Post-Hoc over In-Loop**: post-hoc runs in 3-13 min (30-100x faster than in-loop) and produces sharper, more isotropic maps.
- **Diagnostics & Curation CLI (`relion_neon_diag`)**: Vectorized GPU/OpenMP 3DFSC, Sphericity, cFAR, tFAR, exact $SCF^*$, quality-aware angular rebalancing (`orient --rebalance`), Class3D convergence audit (`class3d`), and per-particle scale EM-GMM audit (`scale`).
- **RECOVAR (`relion_recovar`)**: Continuous conformational heterogeneity in an isolated Python 3.11 / JAX CUDA 12 conda environment (`recovar-neon`) with automatic `--zdim >= 4` and `--mask from_halfmaps` guardrails.
- **Unified GUI Integration**: All native extensions and companion tools are exposed in dedicated FLTK `Neon` job tabs and the top-bar `Neon` tools menu via `relion_neon_gui_tool`.

---

## 7. 100% Public Empirical Validation Summary (`EMPIAR-10028` 80S Ribosome)

> *Note: All validation metrics below come from 100% public **EMPIAR-10028** (`360^3`, `1.34 A/px`) and **EMPIAR-10204** (`256^3`, `0.885 A/px`) runs evaluated with standardized `relion_postprocess` and `relion_neon_diag`. Final maps and evaluation tables are archived openly on Zenodo ([`10.5281/zenodo.25421024`](https://doi.org/10.5281/zenodo.25421024)).*

### A. Phase-Randomized `> 6.0 A` Null Controls (`EMPIAR-10028`, `30,000` Particles, `360^3`)

To verify that opt-in extensions do not hallucinate high-frequency resolution beyond the true signal limit, particles were phase-randomized beyond `6.0 A` and refined from scratch with Stock RELION 5.1.1 vs Neon opt-in extensions (`2x RTX 4090`):

| Method (`> 6.0 A` Phase-Randomized Null Input) | Wall Time | Speedup | Peak VRAM | PostProcess Res (A) | Delta vs Stock (A) | Sphericity | cFAR | tFAR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock RELION 5.1.1 baseline | `1,672.8 s` | `1.00x` | `22.0 GiB` | **`6.03 A`** | `0.00 A` | `0.9359` | `0.6205` | `0.7595` |
| Neon `--per_particle_scale` (Lagged-EM, prior `4.0`) | **`323.1 s`** | **`5.18x`** | **`9.7 GiB`** | **`6.03 A`** | **`0.00 A`** | `0.9370` | `0.6661` | `0.7815` |
| Neon `--dynamic_automask` | **`307.3 s`** | **`5.44x`** | **`7.8 GiB`** | **`6.03 A`** | **`0.00 A`** | `0.9502` | `0.6265` | `0.7716` |

*All three runs converged to `6.03 A` (`delta = 0.00 A` vs Stock), indicating no overfitting in this null-control test.*

### B. Focused Local Refinement of the 40S Small Subunit (`EMPIAR-10028`, `105,247` Particles, `360^3`)

| Method (40S Focused Mask, COM-Pivoted RAM Subtraction) | Subtracted `.mrcs` Disk Bloat | Iterations | Wall Time | Peak VRAM | PostProcess Res (A) | B-factor (A^2) |
|---|---|---:|---:|---:|---:|---:|
| Focused RAM-Subtract + `--per_particle_scale` (zero NN) | **`0 GB` (RAM)** | `19` | `21.8 min` (`1,305 s`) | `9.6 GiB` | **`3.55 A`** | `-133.3` |
| Focused RAM-Subtract + Blush (FP32) | **`0 GB` (RAM)** | `25` | `36.5 min` (`2,190 s`) | `14.1 GiB` | **`3.40 A`** | `-131.1` |

> **Practical Limitation Note:** On small, flexible, or low-SNR subtracted peripheral domains where high-frequency angular lock-in is weak, aggressive local external regularizers (Blush and SIDESPLITTER) can oscillate or overfit across iterations, whereas pure Gold-Standard Bayesian COM-pivoted `--focused_mask` + `--per_particle_scale` (no neural network) provides a conservative baseline. Always verify opt-in reconstructions with Gold-Standard phase-randomized `PR_max` and 3DFSC checks.

### C. `Class3D --skip_align` & Early-Stopping (`EMPIAR-10028`, `K = 4`, `105,247` Particles, `360^3`)

| Mode (`K = 4`, up to `25` iters) | Subtracted Disk Bloat | Iterations Run | Wall Time | Speedup | Peak VRAM |
|---|---|---:|---:|---:|---:|
| Global Stock RELION 5.1.1 (`--skip_align`) | `0 GB` | `25 / 25` | `38.3 min` (`2,301 s`) | `1.00x` | `14.0 GiB` |
| Global Neon + Frozen Consensus Scale (`--per_particle_scale_consensus_init`) | `0 GB` | `25 / 25` | **`4.2 min`** (`250 s`) | **`9.20x`** | **`7.2 GiB`** |
| Focused 40S RAM-Subtract + Frozen Scale + Early-Stop (`2%`) | **`0 GB` (RAM)** | **`22 / 25`** (auto-stopped) | **`12.9 min`** (`776 s`) | **`2.96x`** vs global Stock | **`7.2 GiB`** |

### D. Runtime Overhead of Opt-In Extensions (`360^3` & `256^3`, `2x RTX 4090`)

| Extension / Tool | Public Benchmark Scope | Baseline | Neon Opt-In | Overhead / Speedup |
|---|---|---|---|---|
| **`--per_particle_scale`** (`prior = 4 / 1 / 0`) | `360^3` 3-iter Refine3D (`256^3` in parens) | `24.4 s` (`11.8 s`) | `24.3-24.9 s` (`11.6-11.7 s`) | **`~0%` runtime overhead** |
| **`--dynamic_automask`** (`tight` / `envelope` vs `default`) | `360^3` 4-iter Refine3D (`256^3` in parens) | `15.5 s` (`8.4 s`) default DynMask | `15.5 s` tight / `17.2 s` env (`8.3-8.4 s`) | **`+0-11%`** for envelope vs default |
| **`CtfRefine` Reg. Defocus** (`--reg_defocus_sigma 300`, `v5.0.3` GPU) | `256^3` `4.8k` Beta-Gal (`--gpu`) | `18.9-52.3 s` (`v5.0.2`) | **`3.27-7.82 s`** (`v5.0.3` GPU L-BFGS) | **`3.80x-6.68x` faster** across all 5 hosts (`max_rel <= 2.15e-13`) |
| **`CtfRefine` Reg. Defocus** (`plane` / `sigma 300`) | `360^3` `10k` 80S (`--gpu`) | `230.7 s` Stock CPU unreg | `61.7 s` (`plane`) / `108.6 s` (`v5.0.0` `sigma 300`) | **`2.1x-3.7x` faster** than Stock unreg |
| **`SIDESPLITTER v1.2` GPU** (`default` / `--rotfl`) | `360^3` (`256^3` in parens) half-map pair | `232.8 s` (`136.5 s`) Stock CPU | **`6.08 s`** (`2.23 s`) GPU | **`38.3x` (`61.2x`) faster** (auto-inherits `--gpu` in `v5.0.3`) |
| **`--auto_scratch`** (opt-in NVMe auto-staging) | `360^3` `20k` NFS 3-iter Refine3D | `91.5 s` NFS stream (`54.4 s` preread) | **`55.2 s`** (`-42%` RAM vs preread) | **`1.66x` faster** than NFS stream, auto-cleanup |
| **`RELION_POLISH_GPU_FP32=1`** (opt-in GPU Polish) | `256^3` `4.8k` Beta-Gal (`2-GPU MPI`) | `15.47 s` (`v5.0.3` FP64 2-GPU) | **`14.65 s`** (`pearson_r = 1.0`) | **`1.06x`** over FP64 (`1.17x` on 4000 Ada `20.8 -> 17.9 s`) |
| **`RELION_BLUSH_PRECISION=auto`** (opt-in BF16) | `360^3` `Class3D Skip K=8 + Blush` | `231.7 s` Blackwell FP32 | **`176.3 s`** Blackwell BF16 | **`1.31x` faster** on Blackwell (keep default FP32 on Ada) |
| **`relion_neon_diag`** (`orient`, `scale`, `ctf`, `class3d`) | `360^3` (`256^3` in parens) | - | `1.1-3.9 s` (`1.1-3.3 s`) | **Seconds per job** |

---

## 8. Methodological Attribution & Prior Art

All native extensions (`--per_particle_scale`, `--reg_defocus_sigma`/`--reg_defocus_plane`, `--dynamic_automask`, `--focused_mask`, `--class3d_early_stop_*`) and `relion_neon_diag` modules are independent, clean-room GPL-2.0-or-later implementations written specifically for RELION's Bayesian architecture. We gratefully acknowledge the published methods and software workflows that inspired them (full bibliographic details and DOIs are in [`ATTRIBUTION.md`](../ATTRIBUTION.md)):

- **Per-particle intensity scaling (`--per_particle_scale`)**: Built on RELION's Bayesian model and native `_rlnCtfScalefactor` ([Scheres, 2012](https://doi.org/10.1016/j.jsb.2012.09.006)), conceptually inspired by per-particle scale optimization in **CryoSPARC** ([Punjani et al., 2017](https://doi.org/10.1038/nmeth.4169); [Punjani, Zhang & Fleet, 2020](https://doi.org/10.1038/s41592-020-00990-8)).
- **Spatially regularized per-particle defocus (`--reg_defocus_*`)**: Extends RELION CtfRefine ([Zivanov et al., 2018](https://doi.org/10.7554/eLife.42166); [Zivanov et al., 2020](https://doi.org/10.1107/S2052252520000081)) via robust Huber-IRLS 2D tilt-plane fitting ([Huber, 1964](https://doi.org/10.1214/aoms/1177703732)) and optional CTFFIND5 tilt/thickness priors ([Elferich et al., 2024](https://doi.org/10.7554/eLife.97227)), conceptually related to spatially smooth micrograph defocus modeling (e.g., [Tegunov & Cramer, 2019](https://doi.org/10.1038/s41592-019-0580-y)).
- **Dynamic auto-masking (`--dynamic_automask`)**: Builds directly on RELION's standard real-space `autoMask` (low-pass filter, thresholding, Euclidean dilation, raised-cosine soft edge) paired with phase-randomized solvent-corrected FSC ([Chen et al., 2013](https://doi.org/10.1016/j.ultramic.2013.06.004)), conceptually inspired by iterative dynamic masking workflows (performs standard real-space solvent masking only; does not implement adaptive local cross-validation filtering / Non-Uniform Refinement).
- **True focused local refinement & classification (`--focused_mask`)**: Builds on RELION signal subtraction ([Bai et al., 2015](https://doi.org/10.7554/eLife.11182)), localized reconstruction ([Ilca et al., 2015](https://doi.org/10.1038/ncomms9843)), and Multi-Body refinement ([Nakane et al., 2018](https://doi.org/10.7554/eLife.36861)), alongside workflow inspiration from mask-centered fulcrum pivoting and on-the-fly subtraction in local refinement ([Punjani, Zhang & Fleet, 2020](https://doi.org/10.1038/s41592-020-00990-8)).
- **`relion_neon_diag` diagnostics**: Independent clean-room implementations of 3DFSC and Wadell sphericity ([Tan et al., 2017](https://doi.org/10.1038/nmeth.4347); [Wadell, 1935](https://doi.org/10.1086/624298)), SCF / SCF\* ([Baldwin & Lyumkis, 2020](https://doi.org/10.1016/j.pbiomolbio.2019.09.002); [Baldwin & Lyumkis, 2021](https://doi.org/10.1016/j.pbiomolbio.2020.06.003)), classical statistical metrics ([Huber, 1964](https://doi.org/10.1214/aoms/1177703732); Kish, 1965, *Survey Sampling*, Wiley; [Schwarz, 1978](https://doi.org/10.1214/aos/1176344136); [Ashman, Bird & Zepf, 1994](https://doi.org/10.1086/117248)), volume-weighted conical/toroidal directional FSC metrics (`cFAR`, `Relative Signal` / `tFAR`, addressing preferred-orientation diagnostic concepts discussed in [Peretroukhin, McLean & Punjani, 2026, *bioRxiv*](https://doi.org/10.64898/2026.08.11.744264)), and Friedel-ASU Fibonacci angular rebalancing (`orient --rebalance`).

*CryoSPARC* is a trademark of Structura Biotechnology Inc. RELION-5 Neon is an independent open-source project and is not affiliated with, endorsed by, or sponsored by Structura Biotechnology Inc.
