# Attribution, Upstream Provenance & Licensing

**RELION-5 Neon** is a performance-optimized, Gold-Standard-compliant fork of **RELION 5.1.1** (`3dem/relion`), maintained by **Ole Unseld** (`ole.unseld@ki.se`, LabBMH) and developed, optimized, audited, and verified using **Google Antigravity (`agy`) / Gemini Neon**.

All upstream copyright notices, original author headers, and licenses are preserved verbatim. The untouched upstream `3dem/relion` `ver5.1` history (`e7823d2650c1ee752f819f27ab173c1839a05b47`) is preserved on the `upstream-ver5.1` branch so every change in `main` can be audited cleanly via `git diff upstream-ver5.1..main`.

---

## License Architecture & GPL-2.0-or-later Compliance

- **Core RELION-5 Neon C++/CUDA binaries (`src/`, `scripts/`, `tests/`)**: Licensed under **GPL-2.0-or-later** (SPDX `GPL-2.0-or-later`, matching upstream `3dem/relion` source headers and `LICENSE` / `COPYING`), integrating GPL-2.0-compatible adaptations from `genisvalentin/relion` and `moritztng/tt-cryo`.
- **Out-of-process companion tools (`neon_tools/`)**: Companion recipes for external tools with different licenses (including **GPL-3.0** tools such as Warp/WarpTools, Topaz, pyem, and SIDESPLITTER; **MIT** tools such as RELION-Blush, spIsoNet, and RECOVAR; and **Janelia 1.2 / 3-clause BSD-like** CTFFIND 5.0.2) are strictly isolated as standalone build/patch/launcher recipes executed out-of-process. Each subdirectory includes its verbatim upstream `LICENSE` file (see [`neon_tools/README.md`](neon_tools/README.md)). None of these tools are linked into RELION core binaries.

---

## Component Provenance Matrix

| Component | Original Authors / Maintainers | Upstream Repository | Base Version / Commit | License | RELION-5 Neon Modifications |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RELION Core & SPA Pipeline** | Sjors H.W. Scheres & the RELION development team (MRC-LMB; see [`AUTHORS`](AUTHORS)) | `https://github.com/3dem/relion` | `ver5.1` (`5.1.1`) @ `e7823d26` | GPL-2.0 | Dynamic 3-tier GPU VRAM slab pool + SysV SHM cross-process pressure coordination; single-binary L2/VRAM cross-arch auto-dispatch (`sm_75`/`86`/`89`/`120`); exact FP64 GPU 3D `BackProjector::reconstruct()` & phased GPU `Projector::computeFourierTransformMap()`; full-GPU `Class3D --skip_align`; batched multi-class 2D E-step (`Class2D` VDAM & EM) and 3D VDAM (`InitialModel`) engines with GPU-resident FP64 VDAM M-step and multi-GPU P2P direct-PPref; Multi-Body GPU offload & memory leak fixes; opt-in GPU preprocessing/post-refinement (`MotionCorr`, `Extract`, `Subtract`, `Polish`, `CtfRefine`, `Reconstruct`, `PostProcess`, `LocRes`, `MaskCreate`, `AlignSymmetry`); parallel `--scratch_dir` staging, async `--pool` prefetch, `MrcsFastReader`/`MrcsBufferedStackWriter`; persistent Blush/Topaz C++ daemon clients; opt-in algorithmic extensions (PPS, spatially regularized defocus, dynamic auto-masking, focused COM-pivot RAM subtraction, Class3D early stopping); Neon FLTK GUI. |
| **3D E-Step / M-Step / Multi-Body Optimizations** | Genis Valentin & contributors | `https://github.com/genisvalentin/relion` | `relion-opt-v16` @ `8f018c20` + PR #2 | GPL-2.0 | Adapted and hardened for Neon's dynamic VRAM allocator, `GpuPressureShm`, multi-GPU `--gpu 0,1`, and opt-in algorithmic flags: `A2+A0` batched coarse cuBLAS/cuBLASLt TF32+FP32 GEMM + autotuner (`A7`), `K1/A3` tiled coarse `diff2`, `FD1`/`FD3`/`I82` fine shift grouping, `BP8`/`BB7`/`I86-WGRP` register-cached backprojection and grouped `wavg`, `I93` active-pixel lists, `H8-S2` lock-free per-thread allocator cache, `H7-S10` device-resident particle transforms/CTF, `H14-S2` FP64 GPU `wdiff2s`, `Q6` CTF cache, `I85` inverse-noise grid cache, `I49-S3` FP64 GPU point-group symmetrization, `I49` async writer, `I67` fused ref prep, `I72-G1` Multi-Body GPU offload, `BB6` cgroup-aware MPI affinity, `H11` sleepy MPI leader, and in `v5.0.5` compact float/bbox Multi-Body masks + early MPI host `PPref` release (`RELION_MULTIBODY_HOST_MEM`, adapted from PR #2 with iterative `O(B)` overlap builder and `RELION_STOCK_PARITY=1` override). |
| **CPU Bayesian Polishing Engine** | Genis Valentin & contributors | `https://github.com/genisvalentin/relion` | `feature/cpu-polishing` (PR #2) | GPL-2.0 | Integrated and hardened for native `uint16`/`uint8` TIFF movies (`ADOBE_DEFLATE`, `DEFLATE`, `LZW`, `NONE`), `rowsPerStrip = 1`, unbinned `outPs == moviePs`, pre-probe fallback delegation, dynamic `MemAvailable` worker capping, low-RAM `--sbs` mode, `AlignedPlanCache2D::getC2R`, `MrcsBufferedStackWriter`, and expanded Catch2 test suite (`tests/cpu_polish_engine.cpp`, 6 test cases / 109 assertions); complemented with GPU polishing upgrades (`RELION_POLISH_GPU_CROP_CC`, `RELION_POLISH_GPU_PIPE`, 8 GiB VRAM movie cache, strip-parallel TIFF decode). |
| **Host/MPI/FFT & CUDA Algorithmic Optimizations** | Moritz Thüning & contributors | `https://github.com/moritztng/tt-cryo` | `main` (2026) | GPL-2.0 | Ideas and host/MPI/CUDA algorithmic improvements adapted and re-engineered for CUDA and RELION-5 Neon: `D1` guided self-scheduling MPI pools, `D2` same-host `process_vm_readv` peer memory (`src/peer_memory.h`) & `BPref` skip-zero overwrite, `D3` sparse coalesced `pdf_direction`, `D4` 64-dir AABB non-zero-prior pruning + factored `getOrientations`/`generateEulerMatrices`, `D5` fast precalculation & `!do_heavy` skips, `D6` pruned separable 3D CPU FFTs, `D8` GPU O(N) 3-pass IEEE-754 histogram threshold + fused ArgMax, `D9` separable Z-phase `wavg`/`backproject3D`, and `D10` GPU sparse coarse-to-fine candidate extraction. |
| **RELION-Blush** *(out-of-process recipe)* | Dari Kimanius, Sjors H.W. Scheres & contributors (MRC-LMB) | `https://github.com/3dem/relion-blush` | `main` @ `ab48e63` | MIT | Persistent multi-GPU `/dev/shm` IPC daemon (`neon_tools/blush/daemon.py`) with FP32 default and `--gpu -1` CPU fallback fix. |
| **CTFFIND 5.0.2** *(out-of-process recipe)* | Johannes Elferich, Alexis Rohou, Timothy Grant, Nikolaus Grigorieff (HHMI Janelia / UMass Chan) | `https://github.com/timothygrant80/cisTEM` | `5.0.2` @ `455de9a1` | Janelia 1.2 (GPL-2.0+ FFTW3 derivative) | Native static headless `wxBase` + FFTW3F build recipe & audited math-preserving CPU patch (`neon_tools/ctffind5/`): extrema-bucketed `SpectrumBinLookup`, thickness JSON/uninitialized-field fix, `const` OpenMP `CTFTilt`, identity amplitude-spectrum FFT skip, and persistent `--batch-stdin` mode. |
| **Topaz** *(out-of-process recipe)* | Tristan Bepler, Bonnie Berger & contributors; helical `--filaments` by Sofia Lovestam & Sjors H.W. Scheres (MRC-LMB) | `https://github.com/tbepler/topaz` | `v0.3.21` @ `021faba2` | GPL-3.0 | Audited patch & persistent AF_UNIX daemon (`neon_tools/topaz/`): LMB `--filaments` port, `torch.inference_mode()` VRAM fix, pre-filtered Numba/NumPy NMS, shape-grouped batched `predict_in_patches` + VRAM auto-tiling, PyTorch 2.x `weights_only` guard, fast training sampler, and persistent daemon. |
| **pyem** *(out-of-process recipe)* | Daniel Asarnow & contributors | `https://github.com/asarnow/pyem` | `v0.69` @ `22f28768` | GPL-3.0 | Audited patch & wrapper (`neon_tools/pyem/`): PEP 562 lazy imports, guarded optional deps, Numba `expmap_to_euler_deg`, buffered STAR writer, CryoSPARC v4.5-5.1 compatibility fixes, and opt-in `--copy-alpha`/`--copy-anisomag`/`--auto-shift-psize`. |
| **SIDESPLITTER** *(out-of-process recipe)* | Kailash Ramlaul, Colin M. Palmer, Takanori Nakane, Christopher H.S. Aylett (Imperial College London) | `https://github.com/StructuralBiology-ICLMedicine/SideSplitter` | `v1.2` @ `4978ea3` | GPL-3.0 | Audited patch & build recipe (`neon_tools/sidesplitter/`): native OpenMP + opt-in CUDA cuFFT GPU local-SNR engine (`--gpu`) and `/dev/shm` IPC. |
| **spIsoNet** *(out-of-process recipe)* | Yun-Tao Liu, Hongcheng Fan, Jason J. Hu, Z. Hong Zhou (UCLA) | `https://github.com/IsoNet-cryoET/spIsoNet` | `v1.0` @ `fc01e76` | MIT | Audited patch & persistent `/dev/shm` daemon (`neon_tools/spisonet/`): fixed AMP mixed-precision training, stdlib `argparse` CLI, GPU 3DFSC hook via `neon_diag`, and focused COM-pivot frame-contract guard. |
| **RECOVAR** *(out-of-process recipe)* | Marc Aurele Gilles, Amit Singer (Princeton University) | `https://github.com/ma-gilles/recovar` | `v1.0.0b1` @ `fd4fe5f` | MIT | Isolated Python 3.11 / JAX CUDA 12 installer & VRAM-safe launcher (`neon_tools/recovar/`) with `zdim >= 4` and `--mask from_halfmaps` guardrails. |
| **Warp / WarpTools & BoxNet** *(out-of-process recipe)* | Dimitry Tegunov, Alister Burt, Patrick Cramer & contributors | `https://github.com/warpem/warp` & `https://github.com/cramerlab/boxnet` | `main` @ `8fb08e9b` (WarpTools 2.0) + Windows Warp 1.0.9 BoxNet2 schema | GPL-3.0 | Isolated conda/source installer (`neon_tools/warp/install_warp_env.sh`) and clean-room GPL-2.0-or-later CLI/GUI bridge (`relion_warp`): RELION-5 `data_optics` STAR emission, standard RELION job layout, single-round `preprocess` with multi-setting sweeps, Dual BoxNet3/BoxNet2 inference, soft-feathered contaminant-masked CTF (Warp CTF and CTFFIND), universal contaminant `mask-filter`, movie-level vs micrograph extraction, and direct Warp to Bayesian Polishing handoff. No GPL-3.0 Warp code is copied into or linked with RELION binaries. |
| **Neon Diagnostics (`relion_neon_diag`)** | Ole Unseld (LabBMH) + Google Antigravity (`agy`) / Gemini Neon | Original clean-room module (`neon_tools/neon_diag/`) | `v5.0.0` | GPL-2.0-or-later | Clean-room GPL-2.0-or-later implementation derived from the published mathematical formulations of 3DFSC & Wadell Sphericity (Tan et al., *Nat. Methods* 2017; Wadell, *J. Geol.* 1935) and $SCF^*$ (Baldwin & Lyumkis, *Prog. Biophys. Mol. Biol.* 2020, 2021), plus clean-room `cFAR`, toroidal-FSC `Relative Signal` (`tFAR`), and Friedel-ASU orientation rebalancing conceptually inspired by Peretroukhin, McLean & Punjani (*bioRxiv* 2026) and CryoSPARC Orientation Diagnostics / Rebalance Orientations, as well as Class3D convergence/ESS, Huber-IRLS CTF plane, and per-particle scale EM-GMM audits. |

---

## Third-Party Embedded Libraries Inherited from Upstream RELION

Upstream RELION embeds and credits code from XMIPP, BSOFT, HEALPix, libLBFGS, J. Kopp (3x3 eigensolver), Gravis, CPlot2D, cmake-modules, and V. Abrishami's symmetry relaxation patch. Refer to [`AUTHORS`](AUTHORS) for complete upstream credits.

---

## Citations & References

If you use **RELION-5 Neon** in a publication, please cite the original authors of **RELION**, every companion tool used in your workflow, and this repository (see [`CITATION.cff`](CITATION.cff)):

### Core RELION & Methods
- Scheres, S. H. W. (2012). RELION: Implementation of a Bayesian approach to cryo-EM structure determination. *J. Struct. Biol.* 180(3), 519-530. https://doi.org/10.1016/j.jsb.2012.09.006
- Chen, S., McMullan, G., Faruqi, A. R., Murshudov, G. N., Short, J. M., Scheres, S. H. W., & Henderson, R. (2013). High-resolution noise substitution to measure overfitting and validate resolution in 3D structure determination by single particle electron cryomicroscopy. *Ultramicroscopy* 135, 24-35. https://doi.org/10.1016/j.ultramic.2013.06.004
- Bai, X. C., Rajendra, E., Yang, G., Shi, Y., & Scheres, S. H. W. (2015). Sampling the conformational space of the catalytic subunit of human gamma-secretase. *eLife* 4, e11182. https://doi.org/10.7554/eLife.11182
- Kimanius, D., Forsberg, B. O., Scheres, S. H. W., & Lindahl, E. (2016). Accelerated cryo-EM structure determination with parallelisation using GPUs in RELION-2. *eLife* 5, e18722. https://doi.org/10.7554/eLife.18722
- Zivanov, J. et al. (2018). New tools for automated high-resolution cryo-EM structure determination in RELION-3. *eLife* 7, e42166. https://doi.org/10.7554/eLife.42166
- Nakane, T. et al. (2018). Characterisation of molecular motions in cryo-EM single-particle data by multi-body refinement in RELION. *eLife* 7, e36861. https://doi.org/10.7554/eLife.36861
- Zivanov, J., Nakane, T., & Scheres, S. H. W. (2019). A Bayesian approach to beam-induced motion correction in cryo-EM single-particle analysis. *IUCrJ* 6, 5-17. https://doi.org/10.1107/S205225251801463X
- Zivanov, J., Nakane, T., & Scheres, S. H. W. (2020). Estimation of high-order aberrations and anisotropic magnification from cryo-EM data sets in RELION-3.1. *IUCrJ* 7, 253-267. https://doi.org/10.1107/S2052252520000081
- Kimanius, D., Dong, L., Sharov, G., Nakane, T., & Scheres, S. H. W. (2021). New tools for automated cryo-EM single-particle analysis in RELION-4.0. *Biochem. J.* 478(24), 4169-4185. https://doi.org/10.1042/BCJ20210708
- Burt, A. et al. (2024). An image processing pipeline for electron cryo-tomography in RELION-5. *FEBS Open Bio* 14(11), 1788-1804. https://doi.org/10.1002/2211-5463.13873

### Companion & Regularization Tools
- **Blush Regularisation** (`3dem/relion-blush`, MIT): Kimanius, D., Jamali, K., Wilkinson, M. E., Lovestam, S., Velazhahan, V., Nakane, T., & Scheres, S. H. W. (2024). Data-driven regularization lowers the size barrier of cryo-EM structure determination. *Nature Methods* 21, 1216-1221. https://doi.org/10.1038/s41592-024-02304-8
- **CTFFIND 5.0.2 & CTFFIND4** (`timothygrant80/cisTEM`):
  - Elferich, J., Kong, L., Zottig, X., & Grigorieff, N. (2024). CTFFIND5 provides improved insight into quality, tilt, and thickness of TEM samples. *eLife* 13, RP97227. https://doi.org/10.7554/eLife.97227
  - Rohou, A., & Grigorieff, N. (2015). CTFFIND4: Fast and accurate defocus estimation from electron micrographs. *J. Struct. Biol.* 192(2), 216-221. https://doi.org/10.1016/j.jsb.2015.08.008
- **Topaz v0.3.21** (`tbepler/topaz`, GPL-3.0):
  - Bepler, T., Morin, A., Rapp, M., Brasch, J., Shapiro, L., Noble, A. J., & Berger, B. (2019). Positive-unlabeled convolutional neural networks for particle picking in cryo-electron micrographs. *Nature Methods* 16, 1153-1160. https://doi.org/10.1038/s41592-019-0575-8
  - Helical `--filaments` extension: Lovestam, S., & Scheres, S. H. W. (2022). High-throughput cryo-EM structure determination of amyloids. *Faraday Discuss.* 240, 243-260. https://doi.org/10.1039/d2fd00034b
- **pyem v0.69** (`asarnow/pyem`, GPL-3.0): Asarnow, D., Palovcak, E., & Cheng, Y. (2019). UCSF pyem v0.5. *Zenodo*. https://doi.org/10.5281/zenodo.3576630
- **SIDESPLITTER v1.2** (`StructuralBiology-ICLMedicine/SideSplitter`, GPL-3.0): Ramlaul, K., Palmer, C. M., Nakane, T., & Aylett, C. H. S. (2020). Mitigating local over-fitting during single particle reconstruction with SIDESPLITTER. *J. Struct. Biol.* 211(2), 107545. https://doi.org/10.1016/j.jsb.2020.107545
- **spIsoNet v1.0** (`IsoNet-cryoET/spIsoNet`, MIT): Liu, Y.-T., Fan, H., Hu, J. J., & Zhou, Z. H. (2025). Overcoming the preferred-orientation problem in cryo-EM with self-supervised deep learning. *Nature Methods* 22, 113-123. https://doi.org/10.1038/s41592-024-02505-1
- **RECOVAR v1.0.0b1** (`ma-gilles/recovar`, MIT): Gilles, M. A., & Singer, A. (2025). Cryo-EM heterogeneity analysis using regularized covariance estimation and kernel regression (RECOVAR). *Proc. Natl. Acad. Sci. U.S.A.* 122, e2419140122. https://doi.org/10.1073/pnas.2419140122
- **Warp / WarpTools & BoxNet** (`warpem/warp`, `cramerlab/boxnet`, GPL-3.0):
  - Tegunov, D., & Cramer, P. (2019). Real-time cryo-electron microscopy data preprocessing with Warp. *Nature Methods* 16, 1146-1152. https://doi.org/10.1038/s41592-019-0580-y
  - Burt, A., Toader, B., Warshamanage, R., von Kugelgen, A., Pyle, E., Zivanov, J., Kimanius, D., Bharat, T. A. M., Scheres, S. H. W., & Tegunov, D. (2024). An image processing pipeline for electron cryo-tomography in RELION-5. *FEBS Open Bio* 14(11), 1788-1804. https://doi.org/10.1002/2211-5463.13873
- **3DFSC, Wadell Sphericity & Sampling Compensation Factor ($SCF^*$)**:
  - Wadell, H. (1935). Volume, shape, and roundness of quartz particles. *J. Geol.* 43(3), 250-280. https://doi.org/10.1086/624298
  - Tan, Y. Z., Baldwin, P. R., Davis, J. H., Williamson, J. R., Potter, C. S., Carragher, B., & Lyumkis, D. (2017). Addressing preferred specimen orientation in single-particle cryo-EM through tilting. *Nature Methods* 14, 793-796. https://doi.org/10.1038/nmeth.4347
  - Baldwin, P. R., & Lyumkis, D. (2020). Non-uniformity of projection distributions attenuates resolution in Cryo-EM. *Prog. Biophys. Mol. Biol.* 150, 160-183. https://doi.org/10.1016/j.pbiomolbio.2019.09.002
  - Baldwin, P. R., & Lyumkis, D. (2021). Tools for visualizing and analyzing Fourier space sampling in Cryo-EM. *Prog. Biophys. Mol. Biol.* 160, 53-65. https://doi.org/10.1016/j.pbiomolbio.2020.06.003

### Methodological Inspiration & Related Cryo-EM Prior Art

Several opt-in algorithmic extensions (`--per_particle_scale`, `--dynamic_automask`, `--focused_mask`, `--reg_defocus_sigma`/`--reg_defocus_plane`) and clean-room `relion_neon_diag` diagnostics (`cFAR`, toroidal-FSC `Relative Signal` / `tFAR`, `orient --rebalance`, EM-GMM bimodality, Huber-IRLS planes, and ESS convergence tracking) are independent clean-room GPL-2.0-or-later implementations inspired by published cryo-EM and statistical literature as well as workflows popularized in external software such as **CryoSPARC** (Structura Biotechnology Inc.). No proprietary source code is copied or derived.

- **CryoSPARC, Non-Uniform Refinement & Orientation Diagnostics (`cFAR` / `Relative Signal`)** (conceptual inspiration for per-particle scale optimization, dynamic solvent masking, mask-centered fulcrum pivoting / on-the-fly local subtraction workflows, and Orientation Diagnostics `cFAR` / toroidal-FSC `Relative Signal` / `Rebalance Orientations`):
  - Punjani, A., Rubinstein, J. L., Fleet, D. J., & Brubaker, M. A. (2017). cryoSPARC: algorithms for rapid unsupervised cryo-EM structure determination. *Nature Methods* 14, 290-296. https://doi.org/10.1038/nmeth.4169
  - Punjani, A., Zhang, H., & Fleet, D. J. (2020). Non-uniform refinement: adaptive regularization improves single-particle cryo-EM reconstruction. *Nature Methods* 17, 1214-1221. https://doi.org/10.1038/s41592-020-00990-8
  - Peretroukhin, V., McLean, M., & Punjani, A. (2026). cFAR and Relative Signal: Diagnosing Preferred Orientation in Single-Particle Cryo-EM. *bioRxiv*. https://doi.org/10.64898/2026.08.11.744264
- **Localized Reconstruction & Spatially Smooth Defocus Modeling**:
  - Ilca, S. L., Kotecha, A., Sun, X., Poranen, M. M., Stuart, D. I., & Huiskonen, J. T. (2015). Localized reconstruction of subunits from electron cryomicroscopy images of macromolecular complexes. *Nature Communications* 6, 8843. https://doi.org/10.1038/ncomms9843
  - Tegunov, D., & Cramer, P. (2019). Real-time cryo-electron microscopy data preprocessing with Warp. *Nature Methods* 16, 1146-1152. https://doi.org/10.1038/s41592-019-0580-y
- **Classical Statistical Formulations Used in `relion_ctf_refine` and `relion_neon_diag`**:
  - Huber, P. J. (1964). Robust estimation of a location parameter. *Ann. Math. Stat.* 35(1), 73-101. https://doi.org/10.1214/aoms/1177703732
  - Kish, L. (1965). *Survey Sampling*. John Wiley & Sons, New York.
  - Schwarz, G. (1978). Estimating the dimension of a model. *Ann. Stat.* 6(2), 461-464. https://doi.org/10.1214/aos/1176344136
  - Ashman, K. M., Bird, C. M., & Zepf, S. E. (1994). Detecting bimodality in astronomical datasets. *Astron. J.* 108, 2348-2361. https://doi.org/10.1086/117248

### Public Benchmark Datasets
- **EMPIAR-10028** (*Plasmodium falciparum* 80S Ribosome, `360px`, 105,247 particles): Wong, W., Bai, X. C., Brown, A., Fernandez, I. S., Hanssen, E., Condron, M., Tan, Y. H., Baum, J., & Scheres, S. H. W. (2014). Cryo-EM structure of the *Plasmodium falciparum* 80S ribosome bound to the anti-protozoan drug emetine. *eLife* 3, e03080. https://doi.org/10.7554/eLife.03080 (EMPIAR accession `10028`).
- **EMPIAR-10204** (Beta-Galactosidase / RELION 5.0 Single-Particle Tutorial subset, `256px`, 24 JEOL CRYO ARM 200 K2 movies, `0.885 A/px`, 4,760 particles): Kato, T., Terahara, N., & Namba, K. (2018). The first reconstruction of beta-galactosidase solved by cryoARM200. EMPIAR accession `10204`, https://doi.org/10.6019/EMPIAR-10204 (EMDB `EMD-6840`).
- **EMPIAR-10180** (Pre-catalytic spliceosome B complex, 327,490 particles, 4-body Multi-Body `flex_analyse` benchmark): Plaschka, C., Lin, P.-C., & Nagai, K. (2017). Structure of a pre-catalytic spliceosome. *Nature* 546, 617-621. https://doi.org/10.1038/nature22799 (EMPIAR accession `10180`).
- **EMPIAR-10164** (Immature HIV-1 Gag VLPs / RELION-5 Subtomogram Averaging Tutorial subset, 5 tilt-series `TS_01`, `TS_03`, `TS_43`, `TS_45`, `TS_54`, `1.35 A/px`, `C6`): Schur, F. K. M., Obr, M., Hagen, W. J. H., Wan, W., Jakobi, A. J., Kirkpatrick, J. M., Sachse, C., Krausslich, H.-G., & Briggs, J. A. G. (2016). An atomic model of HIV-1 capsid-SP1 reveals structures regulating assembly and maturation. *Science* 353(6298), 506-508. https://doi.org/10.1126/science.aaf9620 (EMPIAR accession `10164`; RELION-5 tutorial precalculated reference Zenodo `10.5281/zenodo.11068319`).
- **EMPIAR-10045** (Purified *S. cerevisiae* 80S ribosomes cryo-ET dataset, 7 tilt-series, `3,120` particles, `C1`): Bharat, T. A. M., & Scheres, S. H. W. (2016). Resolving macromolecular structures from electron cryo-tomography data using subtomogram averaging in RELION. *Nature Protocols* 11, 2054-2065. https://doi.org/10.1038/nprot.2016.124 (EMPIAR accession `10045`).

### Open-Source Optimization & AI Development Credits
- **`genisvalentin/relion`** (GPL-2.0): Genis Valentin & contributors (`relion-opt-v16` @ `8f018c20` and `feature/cpu-polishing` PR #2). https://github.com/genisvalentin/relion
- **`moritztng/tt-cryo`** (GPL-2.0): Moritz Thüning & contributors. https://github.com/moritztng/tt-cryo

### Development & AI Attribution
- **Maintainer & AI-Assisted Engineering**: Maintained by **Ole Unseld** (`ole.unseld@ki.se`, LabBMH); implemented, optimized, audited, and verified with **Google Antigravity (`agy`) / Gemini Neon**.

---

## Trademarks & Non-Affiliation

*RELION* is developed by the MRC Laboratory of Molecular Biology (`3dem/relion`). *CryoSPARC* is a trademark of Structura Biotechnology Inc. *NVIDIA*, *CUDA*, *cuBLAS*, and *cuFFT* are trademarks of NVIDIA Corporation. All other product and project names mentioned in documentation or file-format interoperability utilities are the property of their respective owners. **RELION-5 Neon** is an independent open-source project and is not affiliated with, endorsed by, or sponsored by any of those organizations.
