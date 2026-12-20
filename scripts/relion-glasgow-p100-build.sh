#!/bin/bash
# Build and install relion-glasgow for the SCMI / Glasgow P100 cluster.
# Toolchain: GCC 8.3, CUDA 11.1.1, Open MPI 4.0.0, FFTW 3.3.4, FLTK 1.3.5; target Pascal (sm_60) GPUs and
# Haswell (Xeon E5 v3) hosts. Run from the top of the source tree:  bash scripts/relion-glasgow-p100-build.sh
#
# Overrides (environment): CMAKE (cmake >= 3.21), PREFIX (install dir), BUILD_DIR, JOBS, SKIP_MODULES=1
# (use the current environment instead of the module lines below), EXTRA_CMAKE (more -D options).
# Run jobs with the same modules loaded: binaries need GCC 8.3's libstdc++ and CUDA 11.1 at run time.
set -euo pipefail

VERSION=relion-glasgow-v1.3-I102-I103-test2
CMAKE=${CMAKE:-/users/gv44x/cmake/cmake-3.31.12-linux-x86_64/bin/cmake}
PREFIX=${PREFIX:-$HOME/opt/${VERSION}}
BUILD_DIR=${BUILD_DIR:-build-${VERSION}}
JOBS=${JOBS:-12}

if [ "${SKIP_MODULES:-0}" != 1 ]; then
  if ! type module >/dev/null 2>&1; then
    for f in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/Modules/init/bash; do
      [ -r "$f" ] && { set +eu; . "$f"; set -eu; break; }
    done
  fi
  type module >/dev/null 2>&1 || { echo "ERROR: 'module' command not available; run from a login shell or set SKIP_MODULES=1 after loading modules." >&2; exit 1; }
  # Site module scripts (e.g. Clusterware cw_* variables) are not safe under 'set -eu'.
  set +eu
  module load compilers/gcc/8.3.0
  module load libs/nvidia-cuda/11.1.1/bin
  module load libs/fftw3_double/3.3.4/gcc-4.8.5+openmpi-4.0.0
  module load libs/fftw3_float/3.3.4/gcc-4.8.5+openmpi-4.0.0
  module load libs/fltk/1.3.5/gcc-4.8.5
  module load mpi/openmpi/4.0.0/gcc-7.4.0
  module load compilers/gcc/8.3.0   # re-assert GCC 8.3 after the MPI module
  set -eu
fi
for tool in gcc g++ nvcc mpicc; do
  command -v "$tool" >/dev/null || { echo "ERROR: $tool not found after loading modules." >&2; exit 1; }
done

# --- FFTW from the modules: CMake does not search LD_LIBRARY_PATH/LIBRARY_PATH/CPATH, so derive install
# prefixes from them. Without this, RELION downloads and builds its own FFTW (no threads, generic SIMD).
fftw_prefixes=""
IFS=: read -r -a _libdirs <<< "${LD_LIBRARY_PATH:-}:${LIBRARY_PATH:-}"
for lib in libfftw3.so libfftw3f.so; do
  for d in "${_libdirs[@]}"; do
    if [ -n "$d" ] && [ -e "$d/$lib" ]; then
      p=$(cd "$d/.." && pwd)
      case ";$fftw_prefixes;" in *";$p;"*) ;; *) fftw_prefixes="${fftw_prefixes:+$fftw_prefixes;}$p" ;; esac
      break
    fi
  done
done
fftw_inc=""
IFS=: read -r -a _incdirs <<< "${CPATH:-}:${C_INCLUDE_PATH:-}:${CPLUS_INCLUDE_PATH:-}"
for d in "${_incdirs[@]}" $(echo "$fftw_prefixes" | tr ';' ' ' | sed 's#\([^ ]*\)#\1/include#g'); do
  if [ -n "$d" ] && [ -e "$d/fftw3.h" ]; then fftw_inc=$d; break; fi
done
if [ -n "$fftw_prefixes" ] && [ -n "$fftw_inc" ]; then
  echo "FFTW (modules): prefixes $fftw_prefixes; header $fftw_inc"
  export FFTW_INCLUDE=$fftw_inc
  FFTW_CMAKE=(-DCMAKE_PREFIX_PATH="$fftw_prefixes${CMAKE_PREFIX_PATH:+;${CMAKE_PREFIX_PATH//:/;}}")
else
  echo "WARNING: no FFTW (libfftw3.so, libfftw3f.so, fftw3.h) found via LD_LIBRARY_PATH/LIBRARY_PATH/CPATH;" >&2
  echo "         RELION will download and build its own FFTW (single-threaded)." >&2
  FFTW_CMAKE=()
fi

# --- preflight: the compiler must be GCC >= 8 (<charconv>), nvcc must support sm_60 (CUDA < 13) ---
CC_BIN=$(command -v gcc); CXX_BIN=$(command -v g++)
GCC_MAJOR=$("$CXX_BIN" -dumpversion | cut -d. -f1)
# RELION's CMake compiles with the MPI wrappers (CMAKE_CXX_COMPILER = mpicxx). Open MPI wrappers call the compiler
# Open MPI was built with (gcc 7.4 for the cluster module) unless OMPI_CC/OMPI_CXX say otherwise.
export OMPI_CC="$CC_BIN" OMPI_CXX="$CXX_BIN" MPICH_CC="$CC_BIN" MPICH_CXX="$CXX_BIN"
MPICXX_MAJOR=$(mpicxx -dumpversion | cut -d. -f1)
echo "mpicxx: $(command -v mpicxx) -> $(mpicxx --showme:command 2>/dev/null || echo '?') ($(mpicxx -dumpversion))"
echo "g++:  $CXX_BIN ($("$CXX_BIN" -dumpversion))"
echo "nvcc: $(command -v nvcc) ($(nvcc --version | grep -o 'release [0-9.]*'))"
echo "cmake: $CMAKE ($("$CMAKE" --version | head -1))"
[ "$GCC_MAJOR" -ge 8 ] || { echo "ERROR: g++ $GCC_MAJOR found; GCC >= 8 is required (load compilers/gcc/8.3.0 last)." >&2; exit 1; }
[ "$MPICXX_MAJOR" -ge 8 ] || { echo "ERROR: mpicxx uses GCC $MPICXX_MAJOR; GCC >= 8 is required (OMPI_CXX not honoured?)." >&2; exit 1; }
NVCC_MAJOR=$(nvcc --version | grep -o 'release [0-9]*' | grep -o '[0-9]*')
[ "$NVCC_MAJOR" -lt 13 ] || { echo "ERROR: CUDA >= 13 cannot build sm_60 (P100)." >&2; exit 1; }

# A fresh build directory: CMake otherwise keeps the compiler cached by an earlier configure.
rm -rf "$BUILD_DIR"
ARCH="-march=haswell -ffp-contract=off"
"$CMAKE" -S . -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$CC_BIN" -DCMAKE_CXX_COMPILER="$CXX_BIN" \
  -DCMAKE_CUDA_HOST_COMPILER="$CXX_BIN" \
  -DCMAKE_C_FLAGS="$ARCH" -DCMAKE_CXX_FLAGS="$ARCH" \
  -DCMAKE_CUDA_FLAGS="-Xcompiler=-march=haswell,-ffp-contract=off" \
  -DDoublePrec_CPU=ON -DCUDA=ON -DCUDA_ARCH=60 \
  -DFETCH_WEIGHTS=OFF -DPASCAL_FP32_GEMM=ON \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" ${FFTW_CMAKE[@]+"${FFTW_CMAKE[@]}"} ${EXTRA_CMAKE:-} | tee "$BUILD_DIR.configure.log"
grep -E 'FFTW_(PATH|LIBRARIES)|building own FFTW|Multi-threaded FFTW' "$BUILD_DIR.configure.log" || true
grep -q 'Multi-threaded FFTW enabled' "$BUILD_DIR.configure.log" \
  || echo "WARNING: FFTW threads libraries not found; FFTs will be single-threaded." >&2

"$CMAKE" --build "$BUILD_DIR" --parallel "$JOBS"
"$CMAKE" --install "$BUILD_DIR"

echo "--- installed: $PREFIX"
"$PREFIX/bin/relion_refine" --version | head -2
if ldd "$PREFIX/bin/relion_refine_mpi" | grep -q 'not found'; then
  ldd "$PREFIX/bin/relion_refine_mpi" | grep 'not found' >&2; echo "ERROR: unresolved libraries" >&2; exit 1
fi
echo "OK: $VERSION built and installed."
