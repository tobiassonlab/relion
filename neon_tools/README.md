# Out-of-Process Companion Tool Recipes (`neon_tools/`)

This directory contains self-contained build recipes, audited patches, persistent daemons, and standalone utilities that complement **RELION-5 Neon** (`GPL-2.0-or-later`).

## License Isolation Policy

Every companion tool under `neon_tools/` executes **strictly out-of-process** (separate binary, separate Python process, or Unix-socket / `/dev/shm` IPC) and is **never** linked into core RELION C++/CUDA libraries (`relion_lib`). Each subdirectory includes the verbatim upstream `LICENSE` file:

| Directory | Upstream Project | License | Role |
|---|---|---|---|
| `blush/` | `3dem/relion-blush` (`ab48e63`) | MIT (`blush/LICENSE`) | Persistent multi-GPU `/dev/shm` Blush daemon & CPU fallback patch |
| `ctffind5/` | `timothygrant80/cisTEM` (`455de9a1`) | Janelia 1.2 (`ctffind5/LICENSE`; binaries linked with FFTW3 are GPL-2.0-or-later) | Native static-wxBase + FFTW3F CTFFIND 5.0.2 build & batch patch |
| `topaz/` | `tbepler/topaz` (`v0.3.21`) + MRC-LMB `--filaments` | GPL-3.0 (`topaz/LICENSE`) | Topaz v0.3.21 patch & persistent AF_UNIX daemon |
| `pyem/` | `asarnow/pyem` (`v0.69`) | GPL-3.0 (`pyem/LICENSE`) | Accelerated `csparc2star` patch & wrapper |
| `sidesplitter/` | `StructuralBiology-ICLMedicine/SideSplitter` (`v1.2`) | GPL-3.0 (`sidesplitter/LICENSE`) | Standalone OpenMP + CUDA cuFFT SideSplitter v1.2 build |
| `spisonet/` | `IsoNet-cryoET/spIsoNet` (`v1.0`) | MIT (`spisonet/LICENSE`; optional `neon_diag` hook is GPL-2.0-or-later) | Fixed-AMP spIsoNet patch & persistent `/dev/shm` daemon |
| `recovar/` | `ma-gilles/recovar` (`v1.0.0b1`) | MIT (`recovar/LICENSE`) | Isolated Python 3.11 / JAX CUDA 12 installer & VRAM-safe launcher |
| `warp/` | `warpem/warp` (`main` @ `8fb08e9b`) + `cramerlab/boxnet` | GPL-3.0 (`warp/LICENSE`) | Out-of-process WarpTools Motion+CTF, Single-Pass preprocessing, Dual BoxNet3/BoxNet2 picking, universal contaminant masking (picking & CTF), movie-level extraction & direct Bayesian Polishing handoff |
| `neon_diag/` | Original RELION-5 Neon module | GPL-2.0-or-later (root `LICENSE`) | Clean-room 3DFSC, Sphericity, cFAR, tFAR, SCF*, Class3D & scale CLI |
| `verify_relion_neon.sh` | RELION-5 Neon | GPL-2.0-or-later | Featherweight per-node GPU/MPI/Blush smoke test |
