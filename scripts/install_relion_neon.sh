#!/usr/bin/env bash
# Unified build, companion-tool staging, and validation script for RELION-5 Neon.
#
# Usage:
#   # Core RELION-5 Neon only (SPA + Cryo-ET/STA + relion_neon_diag):
#   ./scripts/install_relion_neon.sh
#
#   # Core RELION-5 Neon + all out-of-process companion tools:
#   ./scripts/install_relion_neon.sh --with-tools
#
# All companion tools are staged strictly out-of-process inside ./build-tools/
# (gitignored, preserving GPL-2.0 isolation for core RELION libraries) before
# RELION CMake runs, and passed explicitly to CMake so wrapper scripts under
# build/bin/ discover every companion tool automatically.
set -euo pipefail

unset LC_ALL
export LC_NUMERIC=C
export CUDA_DEVICE_ORDER=PCI_BUS_ID

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

WITH_TOOLS=0
TOOLS_LIST="blush,ctffind5,topaz,pyem,sidesplitter,spisonet,recovar,warp"
SKIP_RECOVAR=0
SKIP_WARP=0
CUDA_ARCH="auto"
CPU_ONLY=0
BUILD_DIR="${REPO_DIR}/build"
TOOLS_DIR="${REPO_DIR}/build-tools"
INSTALL_PREFIX=""
PYTHON_EXE=""
JOBS="$(nproc)"
BUILD_TESTS=1
BUILD_GUI=1
BUILD_PPS_EXP=0
SKIP_VERIFY=0
CLEAN_BUILD=0
DRY_RUN=0

usage() {
    cat <<EOF
Usage: $0 [options]

Build and validate RELION-5 Neon (SPA + Cryo-ET/STA) with full CPU/GPU
optimization flags, and optionally stage/build all out-of-process companion
tools (Blush daemon, CTFFIND 5.0.2, Topaz v0.3.21 daemon, pyem v0.69,
SideSplitter v1.2 GPU, spIsoNet daemon, and isolated RECOVAR env).

Core options:
  --with-tools             Also fetch, patch, and build all companion tools
                           (requires git, curl, patch, and conda for RECOVAR)
  --tools CSV              Comma-separated subset of companion tools to install
                           (implies --with-tools). Available:
                           blush,ctffind5,topaz,pyem,sidesplitter,spisonet,recovar,warp
  --skip-recovar           With --with-tools, skip creating the recovar-neon conda env
  --skip-warp              With --with-tools, skip creating the warp-neon conda env
  --cuda-arch ARCHS        CUDA SM list, e.g. "75;86;89" or "75;86;89;120", or "auto"
                           (default: auto-detect visible GPUs via nvidia-smi)
  --cpu-only               Build without CUDA (-DCUDA=OFF)
  --build-dir DIR          Out-of-source CMake build directory (default: ./build)
  --tools-dir DIR          Out-of-process companion staging directory (default: ./build-tools)
  --prefix DIR             Optional install prefix (runs cmake --install)
  --python PATH            Explicit Python executable for RELION conda wrappers
  -j, --jobs N             Parallel build jobs (default: nproc=${JOBS})
  --with-pps-exp           Also compile experimental relion_refine_pps_exp[_mpi]
  --no-gui                 Build without FLTK GUI (-DGUI=OFF, for headless nodes)
  --no-tests               Skip building and running the Catch2 test binary
  --skip-verify            Skip post-build Catch2 and verify_relion_neon.sh checks
  --clean-build            Remove existing build directory before configuring
  --dry-run                Print resolved configuration and commands without executing
  -h, --help               Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-tools)      WITH_TOOLS=1; shift ;;
        --tools)           WITH_TOOLS=1; TOOLS_LIST="$2"; shift 2 ;;
        --skip-recovar)    SKIP_RECOVAR=1; shift ;;
        --skip-warp)       SKIP_WARP=1; shift ;;
        --cuda-arch)       CUDA_ARCH="$2"; shift 2 ;;
        --cpu-only)        CPU_ONLY=1; shift ;;
        --build-dir)       BUILD_DIR="$2"; shift 2 ;;
        --tools-dir)       TOOLS_DIR="$2"; shift 2 ;;
        --prefix)          INSTALL_PREFIX="$2"; shift 2 ;;
        --python)          PYTHON_EXE="$2"; shift 2 ;;
        -j|--jobs)         JOBS="$2"; shift 2 ;;
        --with-pps-exp)    BUILD_PPS_EXP=1; shift ;;
        --no-gui)          BUILD_GUI=0; shift ;;
        --no-tests)        BUILD_TESTS=0; shift ;;
        --skip-verify)     SKIP_VERIFY=1; shift ;;
        --clean-build)     CLEAN_BUILD=1; shift ;;
        --dry-run)         DRY_RUN=1; shift ;;
        -h|--help)         usage; exit 0 ;;
        *)
            echo "ERROR: Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

UPSTREAM_CACHE="${TOOLS_DIR}/.upstream_cache"

run_cmd() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

tool_enabled() {
    local name="$1"
    [[ "${WITH_TOOLS}" -eq 1 ]] || return 1
    if [[ "${name}" == "recovar" && "${SKIP_RECOVAR}" -eq 1 ]]; then
        return 1
    fi
    if [[ "${name}" == "warp" && "${SKIP_WARP}" -eq 1 ]]; then
        return 1
    fi
    case ",${TOOLS_LIST}," in
        *",${name},"*) return 0 ;;
        *) return 1 ;;
    esac
}

detect_conda_bin() {
    if [[ -n "${CONDA_EXE:-}" && -x "${CONDA_EXE}" ]]; then
        echo "${CONDA_EXE}"
        return 0
    fi
    if command -v conda >/dev/null 2>&1; then
        command -v conda
        return 0
    fi
    for cand in \
        "${HOME}/miniconda3/bin/conda" \
        "${HOME}/miniforge3/bin/conda" \
        "${HOME}/mambaforge/bin/conda" \
        "${HOME}/anaconda3/bin/conda"; do
        if [[ -x "${cand}" ]]; then
            echo "${cand}"
            return 0
        fi
    done
    return 1
}

# ---------------------------------------------------------------------------
# 1. Preflight check for required host tools, compilers, and C/C++ libraries
# ---------------------------------------------------------------------------
echo "================================================================"
echo " RELION-5 Neon Installer"
echo " Repo: ${REPO_DIR}"
echo "================================================================"

MISSING_DEPS=()
for req in cmake git mpicxx mpirun; do
    if ! command -v "${req}" >/dev/null 2>&1; then
        MISSING_DEPS+=("${req}")
    fi
done

CXX_BIN="${CXX:-g++}"
if ! command -v "${CXX_BIN}" >/dev/null 2>&1; then
    MISSING_DEPS+=("${CXX_BIN}")
fi

check_header() {
    local hdr="$1"
    local label="$2"
    if [[ -f "/usr/include/${hdr}" || -f "/usr/local/include/${hdr}" ]]; then
        return 0
    fi
    if command -v "${CXX_BIN}" >/dev/null 2>&1; then
        if printf '#include <%s>\n' "${hdr}" | "${CXX_BIN}" -E -x c++ - >/dev/null 2>&1; then
            return 0
        fi
    fi
    MISSING_DEPS+=("${label}")
}

check_header "fftw3.h" "fftw3 headers (libfftw3-dev / fftw-devel)"
check_header "tiff.h"  "libtiff headers (libtiff-dev / libtiff-devel)"
check_header "png.h"   "libpng headers (libpng-dev / libpng-devel)"
check_header "zlib.h"  "zlib headers (zlib1g-dev / zlib-devel)"
if [[ "${BUILD_GUI}" -eq 1 ]]; then
    check_header "FL/Fl.H" "FLTK headers (libfltk1.3-dev / fltk-devel; or pass --no-gui)"
fi

if [[ "${WITH_TOOLS}" -eq 1 ]]; then
    for req in patch tar; do
        if ! command -v "${req}" >/dev/null 2>&1; then
            MISSING_DEPS+=("${req}")
        fi
    done
    if tool_enabled ctffind5; then
        for req in curl bzip2; do
            if ! command -v "${req}" >/dev/null 2>&1; then
                MISSING_DEPS+=("${req}")
            fi
        done
    fi
fi

if [[ "${#MISSING_DEPS[@]}" -gt 0 ]]; then
    echo "ERROR: Missing required system prerequisites:" >&2
    for dep in "${MISSING_DEPS[@]}"; do
        echo "  - ${dep}" >&2
    done
    echo "" >&2
    if command -v apt-get >/dev/null 2>&1; then
        echo "Install prerequisites on Ubuntu / Debian:" >&2
        echo "  sudo apt-get update && sudo apt-get install -y \\" >&2
        echo "    build-essential cmake ninja-build git curl bzip2 patch pkg-config \\" >&2
        echo "    openmpi-bin libopenmpi-dev libfftw3-dev libtiff-dev libpng-dev zlib1g-dev \\" >&2
        echo "    libfltk1.3-dev libx11-dev libxft-dev libxext-dev" >&2
    elif command -v dnf >/dev/null 2>&1; then
        echo "Install prerequisites on Rocky / AlmaLinux / RHEL / Fedora:" >&2
        echo "  sudo dnf install -y \\" >&2
        echo "    gcc gcc-c++ make cmake ninja-build git curl bzip2 patch pkgconf-pkg-config \\" >&2
        echo "    openmpi-devel fftw-devel libtiff-devel libpng-devel zlib-devel \\" >&2
        echo "    fltk-devel libX11-devel libXft-devel libXext-devel" >&2
        echo "  # On RHEL/Rocky/AlmaLinux, also load OpenMPI into PATH:" >&2
        echo "  # module load mpi/openmpi-x86_64" >&2
    else
        echo "See docs/BUILD_AND_INSTALL.md for the full prerequisite list." >&2
    fi
    exit 1
fi

# Warn if GCC < 8 (required for <charconv> in metadata_table.cpp)
if command -v "${CXX_BIN}" >/dev/null 2>&1; then
    GCC_MAJOR="$("${CXX_BIN}" -dumpversion 2>/dev/null | cut -d. -f1 || echo 0)"
    if [[ "${GCC_MAJOR}" =~ ^[0-9]+$ && "${GCC_MAJOR}" -gt 0 && "${GCC_MAJOR}" -lt 8 ]]; then
        echo "WARNING: ${CXX_BIN} major version is ${GCC_MAJOR}; RELION-5 Neon requires GCC >= 8." >&2
        echo "         Export CC/CXX/OMPI_CC/OMPI_CXX pointing to GCC 8+ if configuration fails." >&2
    fi
fi

# Detect Ninja for faster parallel compilation
CMAKE_GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
    CMAKE_GEN_ARGS=(-G Ninja)
    echo "[config] Build generator : Ninja (-j ${JOBS})"
else
    echo "[config] Build generator : Unix Makefiles (-j ${JOBS})"
fi

# ---------------------------------------------------------------------------
# 2. Detect CUDA toolkit & target GPU architecture(s)
# ---------------------------------------------------------------------------
NVCC_BIN=""
CUDA_VER_MAJOR=0
CUDA_VER_MINOR=0
if [[ "${CPU_ONLY}" -eq 0 ]]; then
    if command -v nvcc >/dev/null 2>&1; then
        NVCC_BIN="$(command -v nvcc)"
    elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
        NVCC_BIN="/usr/local/cuda/bin/nvcc"
    fi

    if [[ -n "${NVCC_BIN}" ]]; then
        NVCC_VER="$("${NVCC_BIN}" --version | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}' | head -n 1 || true)"
        CUDA_VER_MAJOR="${NVCC_VER%%.*}"
        CUDA_VER_MINOR="${NVCC_VER#*.}"
        CUDA_VER_MAJOR="${CUDA_VER_MAJOR:-0}"
        CUDA_VER_MINOR="${CUDA_VER_MINOR:-0}"
        echo "[config] CUDA compiler   : ${NVCC_BIN} (CUDA ${CUDA_VER_MAJOR}.${CUDA_VER_MINOR})"
    else
        echo "WARNING: nvcc not found; falling back to --cpu-only (-DCUDA=OFF)." >&2
        CPU_ONLY=1
    fi
fi

RESOLVED_CUDA_ARCH=""
if [[ "${CPU_ONLY}" -eq 0 ]]; then
    if [[ "${CUDA_ARCH}" == "auto" ]]; then
        if command -v nvidia-smi >/dev/null 2>&1; then
            RAW_CAPS="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' .' | sort -u || true)"
            FILTERED_ARCHS=()
            for cap in ${RAW_CAPS}; do
                if [[ "${cap}" -ge 120 ]]; then
                    if [[ "${CUDA_VER_MAJOR}" -gt 12 || ( "${CUDA_VER_MAJOR}" -eq 12 && "${CUDA_VER_MINOR}" -ge 8 ) ]]; then
                        FILTERED_ARCHS+=("${cap}")
                    else
                        echo "WARNING: Detected sm_${cap} GPU, which requires CUDA 12.8+ (found ${CUDA_VER_MAJOR}.${CUDA_VER_MINOR}); targeting sm_89 fallback." >&2
                        FILTERED_ARCHS+=("89")
                    fi
                elif [[ "${cap}" =~ ^[0-9]+$ && "${cap}" -gt 0 ]]; then
                    FILTERED_ARCHS+=("${cap}")
                fi
            done
            if [[ "${#FILTERED_ARCHS[@]}" -gt 0 ]]; then
                RESOLVED_CUDA_ARCH="$(printf '%s\n' "${FILTERED_ARCHS[@]}" | sort -nu | paste -sd ';' -)"
            fi
        fi
        if [[ -z "${RESOLVED_CUDA_ARCH}" ]]; then
            RESOLVED_CUDA_ARCH="75;86;89"
            echo "[config] No visible GPU detected by nvidia-smi; defaulting to multi-arch CUDA_ARCH=${RESOLVED_CUDA_ARCH}"
        fi
    else
        RESOLVED_CUDA_ARCH="${CUDA_ARCH}"
    fi
    echo "[config] CUDA_ARCH       : ${RESOLVED_CUDA_ARCH}"
else
    echo "[config] CUDA            : OFF (--cpu-only)"
fi

# Detect RELION Python / Conda interpreter (avoid accidentally selecting conda 'base')
CONDA_BIN="$(detect_conda_bin || true)"
CONDA_BASE_DIR=""
if [[ -n "${CONDA_BIN}" ]]; then
    CONDA_BASE_DIR="$("${CONDA_BIN}" info --base 2>/dev/null || true)"
    if [[ -z "${CONDA_BASE_DIR}" ]]; then
        CONDA_BASE_DIR="$(cd "$(dirname "${CONDA_BIN}")/.." && pwd)"
    fi
fi

if [[ -z "${PYTHON_EXE}" ]]; then
    if [[ -n "${CONDA_PREFIX:-}" && "${CONDA_DEFAULT_ENV:-base}" != "base" && -x "${CONDA_PREFIX}/bin/python" ]]; then
        PYTHON_EXE="${CONDA_PREFIX}/bin/python"
    elif [[ -n "${CONDA_BASE_DIR}" ]]; then
        for env_name in relion-5.1 relion-5.0; do
            if [[ -x "${CONDA_BASE_DIR}/envs/${env_name}/bin/python" ]]; then
                PYTHON_EXE="${CONDA_BASE_DIR}/envs/${env_name}/bin/python"
                break
            fi
        done
    fi
fi

if [[ -n "${PYTHON_EXE}" ]]; then
    echo "[config] Python          : ${PYTHON_EXE}"
else
    echo "[config] Python          : CMake auto-detect (relion-5.1 conda env)"
fi
echo "[config] Build dir       : ${BUILD_DIR}"
echo "[config] Install prefix  : ${INSTALL_PREFIX:-<none (use build/bin)>}"
if [[ "${WITH_TOOLS}" -eq 1 ]]; then
    echo "[config] Companion tools : YES (${TOOLS_LIST}) -> ${TOOLS_DIR}"
else
    echo "[config] Companion tools : NO (core + relion_neon_diag)"
fi

# ---------------------------------------------------------------------------
# 3. Helper: fetch pinned upstream companion repo cleanly into read-only cache
# ---------------------------------------------------------------------------
fetch_pinned_repo() {
    local name="$1"
    local url="$2"
    local sha="$3"
    local dest="${UPSTREAM_CACHE}/${name}"

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[dry-run] fetch ${name} (${url} @ ${sha}) -> ${dest}"
        return 0
    fi

    if [[ -d "${dest}/.git" ]]; then
        local cur_sha
        cur_sha="$(git -C "${dest}" rev-parse HEAD 2>/dev/null || true)"
        if [[ "${cur_sha}" == "${sha}" ]]; then
            echo "[tools] Reusing cached upstream ${name} @ ${sha:0:8}"
            return 0
        fi
        echo "[tools] Updating cached upstream ${name} -> ${sha:0:8} ..."
        git -C "${dest}" fetch --depth 1 origin "${sha}" 2>/dev/null || git -C "${dest}" fetch origin
        git -C "${dest}" -c advice.detachedHead=false checkout --force "${sha}"
        return 0
    fi

    echo "[tools] Fetching upstream ${name} (${url} @ ${sha:0:8}) ..."
    mkdir -p "${dest}"
    git -C "${dest}" init -q
    git -C "${dest}" remote add origin "${url}"
    if ! git -C "${dest}" fetch --depth 1 origin "${sha}" 2>/dev/null; then
        echo "[tools] Shallow commit fetch unsupported by server; cloning ${name} ..."
        rm -rf "${dest}"
        git clone "${url}" "${dest}"
    fi
    git -C "${dest}" -c advice.detachedHead=false checkout --force "${sha}"
}

# ---------------------------------------------------------------------------
# 4. Stage & build out-of-process companion tools BEFORE core RELION CMake
#    so every path is wired cleanly into build/bin wrappers
# ---------------------------------------------------------------------------
COMPANION_CMAKE_ARGS=()
CTFFIND5_BUILT=0
SIDESPLITTER_BUILT=0

if [[ "${WITH_TOOLS}" -eq 1 ]]; then
    echo ""
    echo "=== Step 1/3: Installing Out-of-Process Companion Tools ==="
    run_cmd mkdir -p "${UPSTREAM_CACHE}"

    if tool_enabled blush; then
        fetch_pinned_repo "relion-blush" \
            "https://github.com/3dem/relion-blush.git" \
            "ab48e6380e66b9aaf52362e86e060e9b9d8a40fd"
        run_cmd "${REPO_DIR}/neon_tools/blush/apply_blush_neon.sh" \
            "${UPSTREAM_CACHE}/relion-blush" \
            "${TOOLS_DIR}/relion-blush"
        COMPANION_CMAKE_ARGS+=("-DBLUSH_SOURCE_DIR=${TOOLS_DIR}/relion-blush")
    fi

    if tool_enabled topaz; then
        fetch_pinned_repo "topaz" \
            "https://github.com/tbepler/topaz.git" \
            "021faba2b70834decf3e1c77bd2092b46e751cc5"
        run_cmd "${REPO_DIR}/neon_tools/topaz/apply_topaz_neon.sh" \
            "${UPSTREAM_CACHE}/topaz" \
            "${TOOLS_DIR}/topaz-neon"
        COMPANION_CMAKE_ARGS+=("-DTOPAZ_SOURCE_DIR=${TOOLS_DIR}/topaz-neon")
    fi

    if tool_enabled pyem; then
        fetch_pinned_repo "pyem" \
            "https://github.com/asarnow/pyem.git" \
            "22f28768d1129c41293143b70c588358aed3f64a"
        run_cmd "${REPO_DIR}/neon_tools/pyem/apply_pyem_neon.sh" \
            "${UPSTREAM_CACHE}/pyem" \
            "${TOOLS_DIR}/pyem-neon"
        COMPANION_CMAKE_ARGS+=("-DPYEM_SOURCE_DIR=${TOOLS_DIR}/pyem-neon")
    fi

    if tool_enabled spisonet; then
        fetch_pinned_repo "spIsoNet" \
            "https://github.com/IsoNet-cryoET/spIsoNet.git" \
            "fc01e76eaa1ebc26f7f6e248a4c29e6fd8a498f3"
        run_cmd "${REPO_DIR}/neon_tools/spisonet/apply_spisonet_neon.sh" \
            "${UPSTREAM_CACHE}/spIsoNet" \
            "${TOOLS_DIR}/spisonet-neon"
        COMPANION_CMAKE_ARGS+=("-DSPISONET_SOURCE_DIR=${TOOLS_DIR}/spisonet-neon")
    fi

    if tool_enabled ctffind5; then
        fetch_pinned_repo "cisTEM" \
            "https://github.com/timothygrant80/cisTEM.git" \
            "455de9a1e84bf96fc572ca94d9657aed25cd7a5d"
        run_cmd "${REPO_DIR}/neon_tools/ctffind5/build_ctffind5.sh" \
            --cistem-src "${UPSTREAM_CACHE}/cisTEM" \
            --build-root "${TOOLS_DIR}/ctffind5-neon" \
            --jobs "${JOBS}"
        CTFFIND5_BUILT=1
    fi

    if tool_enabled sidesplitter; then
        fetch_pinned_repo "SideSplitter" \
            "https://github.com/StructuralBiology-ICLMedicine/SideSplitter.git" \
            "4978ea3a9c35a072eba1335298417138fa55028b"
        SS_ARGS=(
            --sidesplitter-src "${UPSTREAM_CACHE}/SideSplitter"
            --build-root "${TOOLS_DIR}/sidesplitter-neon"
            --jobs "${JOBS}"
            --neon-only
        )
        if [[ "${CPU_ONLY}" -eq 1 ]]; then
            SS_ARGS+=(--no-cuda)
        fi
        run_cmd "${REPO_DIR}/neon_tools/sidesplitter/build_sidesplitter.sh" "${SS_ARGS[@]}"
        COMPANION_CMAKE_ARGS+=("-DSIDESPLITTER_BIN_DIR=${TOOLS_DIR}/sidesplitter-neon/bin")
        SIDESPLITTER_BUILT=1
    fi

    if tool_enabled recovar; then
        if [[ "${CPU_ONLY}" -eq 1 ]]; then
            echo "[tools] Skipping RECOVAR (--cpu-only requested; RECOVAR requires CUDA 12)."
        elif [[ -n "${CONDA_BIN}" && -n "${CONDA_BASE_DIR}" ]]; then
            fetch_pinned_repo "recovar" \
                "https://github.com/ma-gilles/recovar.git" \
                "fd4fe5f70ec181cebdeacd56208508e5a85bed83"
            RECOVAR_ARGS=(--recovar-src "${UPSTREAM_CACHE}/recovar")
            if [[ -n "${NVCC_BIN}" ]]; then
                RECOVAR_ARGS+=(--nvcc "${NVCC_BIN}")
            fi
            run_cmd "${REPO_DIR}/neon_tools/recovar/install_recovar_env.sh" "${RECOVAR_ARGS[@]}"
            COMPANION_CMAKE_ARGS+=("-DRECOVAR_PYTHON_PATH=${CONDA_BASE_DIR}/envs/recovar-neon/bin/python")
        else
            echo "[tools] WARNING: conda not found; skipping isolated recovar-neon environment."
            echo "        Install conda/miniforge and run neon_tools/recovar/install_recovar_env.sh later if needed."
        fi
    fi

    if tool_enabled warp; then
        if [[ "${CPU_ONLY}" -eq 1 ]]; then
            echo "[tools] Skipping Warp (--cpu-only requested; WarpTools requires CUDA)."
        elif [[ -n "${CONDA_BIN}" && -n "${CONDA_BASE_DIR}" ]]; then
            WARP_ARGS=(
                --from-source
                --env-prefix "${CONDA_BASE_DIR}/envs/warp-neon"
                --source-cache "${UPSTREAM_CACHE}/warp"
                --jobs "${JOBS}"
            )
            run_cmd "${REPO_DIR}/neon_tools/warp/install_warp_env.sh" "${WARP_ARGS[@]}"
            COMPANION_CMAKE_ARGS+=("-DWARP_ENV_PREFIX=${CONDA_BASE_DIR}/envs/warp-neon")
        else
            echo "[tools] WARNING: conda not found; skipping isolated warp-neon environment."
            echo "        Install conda/miniforge and run neon_tools/warp/install_warp_env.sh later if needed."
        fi
    fi
fi

# ---------------------------------------------------------------------------
# 5. Configure & build Core RELION-5 Neon
# ---------------------------------------------------------------------------
echo ""
echo "=== Step $([[ "${WITH_TOOLS}" -eq 1 ]] && echo "2/3" || echo "1/2"): Building Core RELION-5 Neon ==="

if [[ "${CLEAN_BUILD}" -eq 1 && -d "${BUILD_DIR}" ]]; then
    run_cmd rm -rf "${BUILD_DIR}"
fi
run_cmd mkdir -p "${BUILD_DIR}"

CMAKE_ARGS=(
    -S "${REPO_DIR}"
    -B "${BUILD_DIR}"
    "${CMAKE_GEN_ARGS[@]}"
    -DCMAKE_BUILD_TYPE=Release
    "-DCMAKE_C_FLAGS_RELEASE=-O3 -march=native"
    "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -march=native"
    "-DGUI=$([[ "${BUILD_GUI}" -eq 1 ]] && echo ON || echo OFF)"
)

if [[ "${CPU_ONLY}" -eq 0 ]]; then
    CMAKE_ARGS+=(-DCUDA=ON "-DCUDA_ARCH=${RESOLVED_CUDA_ARCH}")
else
    CMAKE_ARGS+=(-DCUDA=OFF)
fi

if [[ "${BUILD_TESTS}" -eq 1 ]]; then
    CMAKE_ARGS+=(-DBUILD_TESTS=ON)
else
    CMAKE_ARGS+=(-DBUILD_TESTS=OFF)
fi

if [[ "${BUILD_PPS_EXP}" -eq 1 ]]; then
    CMAKE_ARGS+=(-DBUILD_PPS_EXP=ON)
fi

if [[ -n "${PYTHON_EXE}" ]]; then
    CMAKE_ARGS+=("-DPYTHON_EXE_PATH=${PYTHON_EXE}")
fi

if [[ "${#COMPANION_CMAKE_ARGS[@]}" -gt 0 ]]; then
    CMAKE_ARGS+=("${COMPANION_CMAKE_ARGS[@]}")
fi

if [[ -n "${INSTALL_PREFIX}" ]]; then
    CMAKE_ARGS+=("-DCMAKE_INSTALL_PREFIX=${INSTALL_PREFIX}")
fi

run_cmd cmake "${CMAKE_ARGS[@]}"
run_cmd cmake --build "${BUILD_DIR}" -j "${JOBS}"

# Install standalone companion binaries alongside RELION binaries
TARGET_BIN_DIRS=("${BUILD_DIR}/bin")
if [[ -n "${INSTALL_PREFIX}" ]]; then
    run_cmd cmake --install "${BUILD_DIR}"
    TARGET_BIN_DIRS+=("${INSTALL_PREFIX}/bin")
fi

if [[ "${CTFFIND5_BUILT}" -eq 1 && -x "${TOOLS_DIR}/ctffind5-neon/bin/ctffind5_neon" ]]; then
    for bdir in "${TARGET_BIN_DIRS[@]}"; do
        run_cmd install -m 0755 "${TOOLS_DIR}/ctffind5-neon/bin/ctffind5_neon" "${bdir}/ctffind5_neon"
        run_cmd ln -sf ctffind5_neon "${bdir}/ctffind5"
    done
fi

if [[ "${SIDESPLITTER_BUILT}" -eq 1 && -x "${TOOLS_DIR}/sidesplitter-neon/bin/sidesplitter_neon" ]]; then
    for bdir in "${TARGET_BIN_DIRS[@]}"; do
        run_cmd install -m 0755 "${TOOLS_DIR}/sidesplitter-neon/bin/sidesplitter_neon" "${bdir}/sidesplitter_neon"
    done
fi

# ---------------------------------------------------------------------------
# 6. Post-build validation (Catch2 unit tests + SPA/STA smoke test)
# ---------------------------------------------------------------------------
FINAL_BIN="${INSTALL_PREFIX:+${INSTALL_PREFIX}/bin}"
FINAL_BIN="${FINAL_BIN:-${BUILD_DIR}/bin}"

if [[ "${SKIP_VERIFY}" -eq 0 ]]; then
    echo ""
    echo "=== Step $([[ "${WITH_TOOLS}" -eq 1 ]] && echo "3/3" || echo "2/2"): Validating Installation ==="
    if [[ "${BUILD_TESTS}" -eq 1 ]]; then
        run_cmd "${BUILD_DIR}/bin/tests"
    fi
    VERIFY_ARGS=()
    if [[ "${CPU_ONLY}" -eq 1 ]]; then
        VERIFY_ARGS+=(--no-gpu)
    fi
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[dry-run] NEON_BIN=${FINAL_BIN} ${REPO_DIR}/neon_tools/verify_relion_neon.sh ${VERIFY_ARGS[*]}"
    else
        NEON_BIN="${FINAL_BIN}" "${REPO_DIR}/neon_tools/verify_relion_neon.sh" "${VERIFY_ARGS[@]}"
    fi
fi

echo ""
echo "================================================================"
echo " RELION-5 Neon installation complete!"
echo " Binaries: ${FINAL_BIN}"
echo "================================================================"
echo "Add to your shell profile (~/.bashrc):"
echo "  export PATH=\"${FINAL_BIN}:\$PATH\""
echo "  unset LC_ALL && export LC_NUMERIC=C"
echo "  export CUDA_DEVICE_ORDER=PCI_BUS_ID"
echo "  # Optional: persistent local NVMe cache if your project lives on NFS/NAS:"
echo "  # export RELION_LOCAL_CACHE_DIR=/local_nvme/relion_cache"
echo ""
echo "Guides:"
echo "  SPA:        ${REPO_DIR}/docs/SPA_USER_GUIDE.md"
echo "  Cryo-ET/STA: ${REPO_DIR}/docs/STA_USER_GUIDE.md"
