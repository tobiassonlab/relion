# Build, Installation & Validation Guide

> **Navigation:** [README](../README.md) | [SPA User Guide](SPA_USER_GUIDE.md) | [Cryo-ET / STA User Guide](STA_USER_GUIDE.md) | [Storage & SLURM Cache](STORAGE_AND_SLURM_CACHE.md) | [Benchmarks](BENCHMARKS.md)

This guide covers installing Linux prerequisites, building **RELION-5 Neon (`v5.0.8`)** from source across Turing (`sm_75`), Ampere (`sm_86`), Ada Lovelace (`sm_89`), and Blackwell (`sm_120`) GPUs, optionally building all out-of-process companion tools (`neon_tools/`, including the isolated GPL-3.0 Warp/WarpTools environment), and validating your installation.

---

## 1. Install Linux Prerequisites (Run Once)

`scripts/install_relion_neon.sh` checks for all required compilers, MPI, and headers upfront and exits immediately with the exact install command if anything is missing (it does not invoke `sudo` automatically, so it stays HPC-safe).

### Ubuntu / Debian (Tested on Ubuntu 24.04 LTS)
```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build git curl bzip2 patch pkg-config \
  openmpi-bin libopenmpi-dev libfftw3-dev libtiff-dev libpng-dev zlib1g-dev \
  libfltk1.3-dev libx11-dev libxft-dev libxext-dev
```

### Rocky Linux / AlmaLinux / RHEL / Fedora
```bash
sudo dnf install -y \
  gcc gcc-c++ make cmake ninja-build git curl bzip2 patch pkgconf-pkg-config \
  openmpi-devel fftw-devel libtiff-devel libpng-devel zlib-devel \
  fltk-devel libX11-devel libXft-devel libXext-devel

# On Rocky / AlmaLinux / RHEL, load OpenMPI into PATH before building:
module load mpi/openmpi-x86_64
```
*(On Rocky / AlmaLinux 8/9, `fltk-devel` requires enabling the `CRB` / `PowerTools` + `EPEL` repositories; on headless HPC nodes without GUI, pass `--no-gui` to skip FLTK.)*

### Additional Requirements
- **Compiler**: GCC 11+ recommended (`GCC >= 8` required for `<charconv>` in `src/metadata_table.cpp`). On older HPC clusters where the default MPI wrapper targets GCC 7, export `OMPI_CXX` and `OMPI_CC` pointing to GCC 8+ before running the installer.
- **CUDA Toolkit**: CUDA 12.4+ (`12.6`-`12.9` tested; `sm_120` Blackwell requires CUDA 12.8+). For CPU-only builds, pass `--cpu-only`.
- **Optional Python / Conda Environment** (for Blush, Topaz, pyem, spIsoNet, `relion_neon_diag`, and RELION-5 Cryo-ET Python tools): Standard RELION 5 conda environment (`relion-5.1` or `relion-5.0`, or pass `--python /path/to/python`) with PyTorch + CUDA, NumPy, SciPy, and Numba.

---

## 2. One-Command Install

`scripts/install_relion_neon.sh` auto-detects your GPUs (`nvidia-smi` + `nvcc`), enables full optimization flags (`-O3 -march=native`, `Ninja` when available, all CPU cores), builds the Catch2 test suite, and runs post-build validation automatically.

### Option 1: Core RELION-5 Neon Only (Without Companion Tools)
Installs full SPA and Cryo-ET / STA GPU/CPU acceleration plus `relion_neon_diag`:

```bash
git clone https://github.com/LabBMH/relion-5-neon.git && cd relion-5-neon && ./scripts/install_relion_neon.sh
```

### Option 2: Core RELION-5 Neon + All Companion Tools
Also fetches pinned upstream releases into `./build-tools/` (gitignored, strictly out-of-process) and builds/stages all companion tools (**Blush** `/dev/shm` daemon, **CTFFIND 5.0.2**, **Topaz v0.3.21** daemon, **pyem v0.69**, **SideSplitter v1.2** GPU, **spIsoNet** daemon, and the isolated **RECOVAR** Python 3.11 / JAX CUDA 12 conda env when `conda` is available) before configuring RELION so every wrapper is wired automatically:

```bash
git clone https://github.com/LabBMH/relion-5-neon.git && cd relion-5-neon && ./scripts/install_relion_neon.sh --with-tools
```

### Useful Installer Flags

| Flag | Default | Purpose |
|---|---|---|
| `--with-tools` | off | Fetch, patch, and build all companion tools before configuring RELION-5 Neon. |
| `--tools CSV` | all 8 | Install a specific subset, e.g. `--tools blush,ctffind5,topaz,sidesplitter,warp`. |
| `--skip-recovar` | off | With `--with-tools`, skip creating the isolated `recovar-neon` conda environment. |
| `--skip-warp` | off | With `--with-tools`, skip creating the isolated `warp-neon` conda environment. |
| `--cuda-arch ARCHS` | `auto` | Override auto-detected GPU architectures (e.g. `--cuda-arch "75;86;89"` or `"75;86;89;120"` for shared multi-node builds). |
| `--cpu-only` | off | Compile without CUDA (`-DCUDA=OFF`). |
| `--no-gui` | off | Compile without FLTK GUI (`-DGUI=OFF`, useful on headless HPC clusters). |
| `--prefix DIR` | none | Also install binaries and wrappers into `DIR/bin` (`cmake --install`). |
| `--python PATH` | auto | Explicit Python executable for RELION conda wrappers (e.g. `.../envs/relion-5.0/bin/python`). |
| `--with-pps-exp` | off | Also build experimental `relion_refine_pps_exp[_mpi]` (Deep Joint Pose+Scale PPS). |
| `--jobs N` | `nproc` | Limit parallel compilation jobs. |
| `--dry-run` | off | Print resolved configuration and commands without modifying anything. |

---

## 3. Manual CMake Build (HPC / Custom Module Environments)

A single compiled binary supports multiple GPU architectures simultaneously and selects the dispatch policy per GPU at runtime (based on compute capability, L2 cache size, and live free VRAM):

```bash
git clone https://github.com/LabBMH/relion-5-neon.git
cd relion-5-neon && mkdir build && cd build

# Multi-architecture build (add 120 for Blackwell with CUDA 12.8+)
cmake .. \
  -DCUDA=ON \
  -DCUDA_ARCH="75;86;89" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -march=native" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -march=native" \
  -DBUILD_TESTS=ON

make -j$(nproc)
# Optional: make install (with -DCMAKE_INSTALL_PREFIX=/your/install/prefix)
```

| CMake Option | Default | Description |
|---|---|---|
| `-DCUDA=ON` | `ON` | Enable CUDA GPU acceleration (`OFF` for CPU-only). |
| `-DCUDA_ARCH="75;86;89"` | `50` / `75` fallback | Semicolon-separated SM architectures (`75` Turing, `86` Ampere, `89` Ada, `120` Blackwell). Always set explicitly for your target GPUs. |
| `-DPYTHON_EXE_PATH=<path>` | auto (`relion-5.1`) | Path to Python executable in your RELION conda environment (or set `-DCONDA_ENV_NAME=relion-5.0`). |
| `-DBUILD_TESTS=ON` | `OFF` | Build the Catch2 unit test binary (`build/bin/tests`). |
| `-DBUILD_PPS_EXP=ON` | `OFF` | Build experimental `relion_refine_pps_exp[_mpi]`. |
| `-DGUI=ON` | `ON` | Build the FLTK GUI (`relion` / `relion --tomo`). |
| `-DCMAKE_INSTALL_PREFIX=...` | `/usr/local` | Optional install prefix for `make install`. |

---

## 4. Validating Your Installation

`scripts/install_relion_neon.sh` runs Steps 1 and 2 automatically unless `--skip-verify` is passed. You can also run all three validation steps manually at any time:

### Step 1: Full Catch2 Unit Test Suite (SPA + Cryo-ET / STA)
```bash
./build/bin/tests
```
Expected result on CUDA builds: **`All tests passed (~17.93M assertions in 41 test cases)`** (covers SPA CPU polishing, CPU-only `--skip_align` AVX-512/AVX2 kernels, `RELION_BP_COMPACT`, `RELION_MULTIBODY_HOST_MEM`, STA `tomo_engine` math/GPU checks, cache hygiene, Warp/PostProcess auto-mask pipelines, progress/abort guards, and `38/38` Stock RELION 5.1.1 default `job.star` compatibility).

### Step 2: Featherweight GPU / MPI / SPA + STA Smoke Test
```bash
NEON_BIN="$(pwd)/build/bin" ./neon_tools/verify_relion_neon.sh
```
This lightweight script (`--j 1`, ~150-350 MiB VRAM for 1-2 s; pass `--no-gpu` on CPU-only nodes) verifies:
- Shared-library linkage (`FLTK`, `CUDA`, `FFTW`, `TIFF`, `MPI`) across core SPA and all 5 Jaz STA binaries (`relion_tomo_*`),
- Embedded CUDA architectures vs installed GPUs (`cuobjdump` vs `nvidia-smi`),
- OpenMPI launch (`mpirun -np 2 relion_refine_mpi --version`),
- Optional Blush daemon & PyTorch readiness (warns gracefully on core-only installs),
- Live 1-iteration GPU `relion_refine` + `relion_reconstruct --gpu` smoke test,
- All 5 STA binaries advertising `--gpu` and companion tool presence.

### Step 3: Recommended First-Run Live Self-Check (`=2`) on Real Data
When running RELION-5 Neon on a new SPA or Cryo-ET / STA project for the first time, you can run a quick subset with a `=2` live self-check (compares the Neon path directly against the reference path and aborts on discrepancy):
- **SPA example:** `RELION_BP_COMPACT=2` or `RELION_POLISH_CPU_ENGINE=2` (see [`SPA_USER_GUIDE.md`](SPA_USER_GUIDE.md))
- **Cryo-ET / STA example:** `RELION_TOMO_RECON_PART_GPU=2`, `RELION_TOMO_CTF_GPU=2`, or `RELION_TOMO_ALIGN_GPU=2` (see [`STA_USER_GUIDE.md`](STA_USER_GUIDE.md))

---

## 5. Individual Companion Tool Recipes (`neon_tools/`)

If you prefer to build individual companion tools manually instead of using `./scripts/install_relion_neon.sh --with-tools`, all companion tools remain strictly out-of-process (preserving GPL-2.0 isolation for core RELION libraries):

| Recipe Directory | Tool & Upstream License | Manual Setup Script |
|---|---|---|
| `neon_tools/blush/` | **RELION-Blush** persistent `/dev/shm` multi-GPU daemon (MIT) | `neon_tools/blush/apply_blush_neon.sh` |
| `neon_tools/ctffind5/` | **CTFFIND 5.0.2** native static-wxBase + FFTW3F build (Janelia/FFTW) | `neon_tools/ctffind5/build_ctffind5.sh` |
| `neon_tools/topaz/` | **Topaz v0.3.21** patched runtime + AF_UNIX daemon (GPL-3.0) | `neon_tools/topaz/apply_topaz_neon.sh` |
| `neon_tools/pyem/` | **pyem v0.69** accelerated `csparc2star` patch (GPL-3.0) | `neon_tools/pyem/apply_pyem_neon.sh` |
| `neon_tools/sidesplitter/` | **SIDESPLITTER v1.2** OpenMP + CUDA GPU build (GPL-3.0) | `neon_tools/sidesplitter/build_sidesplitter.sh` |
| `neon_tools/spisonet/` | **spIsoNet v1.0** fixed-AMP patch + `/dev/shm` daemon (MIT) | `neon_tools/spisonet/apply_spisonet_neon.sh` |
| `neon_tools/recovar/` | **RECOVAR v1.0.0b1** isolated Python 3.11 / JAX CUDA 12 env (MIT) | `neon_tools/recovar/install_recovar_env.sh` |
| `neon_tools/warp/` | **Warp / WarpTools** (`main` @ `8fb08e9b`, GPL-3.0) + ONNXRuntime-GPU BoxNet2 runtime | `neon_tools/warp/install_warp_env.sh --from-source` |
| `neon_tools/neon_diag/` | **Neon Diagnostics CLI** (`relion_neon_diag`, GPL-2.0) | Configured automatically by CMake |

### Optional Warp / WarpTools Model Provisioning
Set `RELION_WARP_MODEL_DIR` (or `WARP_MODELS`) to the directory containing your BoxNet3 `.pt` weights (and optional `boxnet2/` subfolder for converted Windows Warp 1.0.9 BoxNet2 `.onnx` models). Verify your isolated Warp environment at any time with:
```bash
relion_warp probe --allow-missing
```
To import and convert local Windows Warp 1.0.9 BoxNet2 models (`BoxNet2Mask_20180918`), use either `Neon -> Warp Tools -> Import Windows Warp 1.0.9 BoxNet2 Model...` in the GUI or:
```bash
relion_warp boxnet2-import --import-dir /path/to/boxnet2models
```

---

## 6. Recommended Shell Environment

Add the following to `~/.bashrc` (or your cluster modulefile):

```bash
export PATH="/path/to/relion-5-neon/build/bin:$PATH"
unset LC_ALL
export LC_NUMERIC=C                   # Prevents locale comma-decimal STAR parsing bugs
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # Matches --gpu IDs to nvidia-smi on mixed-GPU hosts
# Optional: persistent local NVMe cache when project files live on remote NFS/NAS
# export RELION_LOCAL_CACHE_DIR=/local_nvme/relion_cache
```

- **No `--free_gpu_memory` needed**: RELION-5 Neon manages VRAM dynamically across concurrent processes on the same GPU.
- **Hybrid MPI + OpenMP**: On OpenMPI 4+, pass `mpirun --bind-to none` for MPI jobs with `--j > 1` (see [`PERFORMANCE_TUNING.md`](PERFORMANCE_TUNING.md)).
- **Persistent Blush daemon**: Automatically used when `--blush` is passed (disable via `RELION_BLUSH_NO_DAEMON=1`).
