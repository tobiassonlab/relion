# Build & Installation Guide

This guide covers building **RELION-5 Neon** (`v5.0.4`) from source across Turing (`sm_75`), Ampere (`sm_86`), Ada Lovelace (`sm_89`), and Blackwell (`sm_120`) GPUs, running the built-in test suites, and optionally installing the out-of-process companion tools under `neon_tools/`.

---

## 1. Prerequisites

- **OS**: Linux x86_64 (tested on Ubuntu 24.04 LTS)
- **Compiler**: GCC 11+ recommended (`GCC >= 8` required for `<charconv>` in `src/metadata_table.cpp`; tested with GCC 13.3.0). On older HPC clusters where the default MPI wrapper targets GCC 7, export `OMPI_CXX` and `OMPI_CC` pointing to GCC 8+ before running `cmake`.
- **CUDA Toolkit**: CUDA 12.4+ (`12.6`-`12.9` tested; `sm_120` Blackwell requires CUDA 12.8+)
- **MPI**: Open MPI 4.1+ (or MPICH)
- **Core Libraries**: FFTW3 (double + single precision, OpenMP/threads), libtiff, libpng, libz, FLTK 1.3+ (for GUI), CMake 3.21+
- **Optional Python Environment** (for Blush, Topaz, pyem, spIsoNet, `relion_neon_diag`): Standard RELION 5 conda environment (`relion-5.1` default via `CONDA_ENV_NAME`, or pass `-DPYTHON_EXE_PATH=/path/to/python` for `relion-5.0`) with PyTorch + CUDA, NumPy, SciPy, Numba.

---

## 2. Building Core RELION-5 Neon

A single compiled binary supports multiple GPU architectures simultaneously and automatically selects the best kernel dispatch policy per GPU at runtime (based on L2 cache size and live free VRAM):

```bash
git clone https://github.com/LabBMH/relion-5-neon.git
cd relion-5-neon
mkdir build && cd build

# Example 1: Unified multi-architecture build (Turing + Ampere + Ada)
cmake .. \
  -DCUDA=ON \
  -DCUDA_ARCH="75;86;89" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -march=native" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -march=native" \
  -DBUILD_TESTS=ON

# Example 2: Single-host Ada or Blackwell workstation (CUDA 12.8+ for sm_120)
# cmake .. -DCUDA=ON -DCUDA_ARCH="89" ...
# cmake .. -DCUDA=ON -DCUDA_ARCH="120" ...

make -j$(nproc)
```

### Important CMake Options

| Option | Default | Description |
|---|---|---|
| `-DCUDA=ON` | `ON` | Enable CUDA GPU acceleration. |
| `-DCUDA_ARCH="75;86;89"` | `50` / `75` fallback | Semicolon-separated SM architectures (`75` Turing, `86` Ampere, `89` Ada, `120` Blackwell). Always set explicitly for your target GPU(s). |
| `-DPYTHON_EXE_PATH=<path>` | auto (`relion-5.1`) | Path to Python executable in your RELION conda environment (or set `-DCONDA_ENV_NAME=relion-5.0`). |
| `-DBUILD_TESTS=ON` | `OFF` | Build the Catch2 unit test binary (`build/bin/tests`). |
| `-DGUI=ON` | `ON` | Build the FLTK GUI (`relion`) with Neon dark/scaled theme and `Neon` job tabs. |
| `-DCMAKE_INSTALL_PREFIX=...` | `/usr/local` | Optional install prefix (`make install`). |

---

## 3. Verifying Your Build

### Unit Tests (Catch2)
```bash
cd build
./bin/tests "[polish][cpu]"
```
Expected result: `All tests passed (109 assertions in 6 test cases)`.

### End-to-End GPU / MPI / Blush Smoke Test
```bash
./neon_tools/verify_relion_neon.sh
```
This lightweight verification script checks core binaries, CUDA device detection, MPI launch, dynamic VRAM allocation, and optional Blush daemon readiness.

---

## 4. Optional Companion Tools (`neon_tools/`)

All external companion tools are strictly out-of-process recipes preserving GPL-2.0 isolation for core RELION binaries. Each build/patch script accepts an explicit upstream source directory argument or environment variable override (run with `--help` for exact flags):

| Recipe Directory | Tool & Upstream License | Setup Command |
|---|---|---|
| `neon_tools/blush/` | **RELION-Blush** persistent `/dev/shm` multi-GPU daemon (MIT) | `neon_tools/blush/apply_blush_neon.sh` |
| `neon_tools/ctffind5/` | **CTFFIND 5.0.2** native static-wxBase + FFTW3F build (Janelia/FFTW) | `neon_tools/ctffind5/build_ctffind5.sh` |
| `neon_tools/topaz/` | **Topaz v0.3.21** patched runtime + AF_UNIX daemon (GPL-3.0) | `neon_tools/topaz/apply_topaz_neon.sh` |
| `neon_tools/pyem/` | **pyem v0.69** accelerated `csparc2star` patch (GPL-3.0) | `neon_tools/pyem/apply_pyem_neon.sh` |
| `neon_tools/sidesplitter/` | **SIDESPLITTER v1.2** OpenMP + CUDA GPU build (GPL-3.0) | `neon_tools/sidesplitter/build_sidesplitter.sh` |
| `neon_tools/spisonet/` | **spIsoNet v1.0** fixed-AMP patch + `/dev/shm` daemon (MIT) | `neon_tools/spisonet/apply_spisonet_neon.sh` |
| `neon_tools/recovar/` | **RECOVAR v1.0.0b1** isolated Python 3.11 / JAX CUDA 12 env (MIT) | `neon_tools/recovar/install_recovar_env.sh` |
| `neon_tools/neon_diag/` | **Neon Diagnostics CLI** (`relion_neon_diag`, GPL-2.0) | Configured automatically by CMake |

---

## 5. Runtime Environment Notes

- **Zero `--free_gpu_memory` needed**: Do not pass manual `--free_gpu_memory` overrides unless debugging; RELION-5 Neon manages VRAM dynamically across concurrent processes on the same GPU.
- **Locale safety**: On workstations with non-English locales (e.g. `sv_SE`, `de_DE`, `fr_FR`), keep `LC_NUMERIC=C` so STAR floating-point parsing always uses `.` as the decimal separator.
- **Persistent Blush daemon**: Automatically invoked when `--blush` is passed to `relion_refine[_mpi]`; set `RELION_BLUSH_NO_DAEMON=1` to fall back to one-shot subprocess invocations.
