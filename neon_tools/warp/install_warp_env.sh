#!/usr/bin/env bash
# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
#
# Provision an isolated Warp / WarpTools environment (GPL-3.0-only) strictly
# out-of-process from RELION-5 Neon (GPL-2.0-or-later).
#
# Supports two installation modes:
#   --from-source (default): builds pinned upstream warpem/warp main (includes
#       fixed LoadGainRef + WaitAsyncTasks + streamed fs_export_particles +
#       WarpWorker2 StackResident single-pass reuse + MoviePrefetch).
#   --from-conda: installs prebuilt warp package from the warpem conda channel.
#
# NEVER modifies the core relion-5.0 or relion-5.1 conda environments.

set -euo pipefail

unset LC_ALL
export LC_NUMERIC=C
export CUDA_DEVICE_ORDER=PCI_BUS_ID

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

WARP_UPSTREAM_URL="${WARP_UPSTREAM_URL:-https://github.com/warpem/warp.git}"
WARP_UPSTREAM_SHA="${WARP_UPSTREAM_SHA:-8fb08e9b0753f091ab8e868a99f89841ea4e0cb7}"
WARP_CONDA_SPEC="${WARP_CONDA_SPEC:-warp}"

ENV_NAME="warp-neon"
ENV_PREFIX=""
INSTALL_MODE="source"
BUILD_JOBS="$(nproc 2>/dev/null || echo 8)"
WITH_BOXNET2_RUNTIME=1
DRY_RUN=0
FORCE=0
SOURCE_CACHE=""

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Install Warp / WarpTools (GPL-3.0-only) into an isolated conda/micromamba
environment for out-of-process execution by RELION-5 Neon.

Options:
  --from-source           Build pinned upstream warpem/warp main (default;
                          includes fixed gain-corrected streamed extraction and
                          WarpWorker2 StackResident single-pass movie reuse)
  --from-conda            Install prebuilt warp package from warpem conda channel
  --sha COMMIT            Upstream warpem/warp git commit SHA (default: ${WARP_UPSTREAM_SHA:0:12})
  --warp-spec SPEC        Conda package spec for --from-conda (default: ${WARP_CONDA_SPEC})
  --env-name NAME         Dedicated conda env name (default: ${ENV_NAME})
  --env-prefix DIR        Explicit environment directory (overrides --env-name)
  --source-cache DIR      Reuse/cache upstream git clone in DIR
  --no-boxnet2-runtime    Skip installing onnxruntime-gpu/scipy/tifffile for BoxNet2
  -j, --jobs N            Parallel native build jobs (default: ${BUILD_JOBS})
  --force                 Rebuild/reinstall even if WarpTools is already present
  --dry-run               Print planned commands without modifying disk
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --from-source) INSTALL_MODE="source"; shift ;;
        --from-conda) INSTALL_MODE="conda"; shift ;;
        --sha) WARP_UPSTREAM_SHA="$2"; shift 2 ;;
        --warp-spec) WARP_CONDA_SPEC="$2"; shift 2 ;;
        --env-name) ENV_NAME="$2"; shift 2 ;;
        --env-prefix) ENV_PREFIX="$2"; shift 2 ;;
        --source-cache) SOURCE_CACHE="$2"; shift 2 ;;
        --no-boxnet2-runtime) WITH_BOXNET2_RUNTIME=0; shift ;;
        -j|--jobs) BUILD_JOBS="$2"; shift 2 ;;
        --force) FORCE=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[warp-install] ERROR: Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

# Guard against mutating core RELION environments
case "$ENV_NAME" in
    relion-5.0|relion-5.1|base)
        echo "[warp-install] ERROR: Refusing to install Warp into protected env '${ENV_NAME}'." >&2
        exit 1
        ;;
esac

detect_solver() {
    if [[ -n "${MAMBA_EXE:-}" && -x "${MAMBA_EXE}" ]]; then
        echo "${MAMBA_EXE}"; return 0
    fi
    for cand in micromamba mamba conda; do
        if command -v "$cand" >/dev/null 2>&1; then
            command -v "$cand"; return 0
        fi
    done
    for base in "${CONDA_BASE:-}" "$HOME/miniconda3" "$HOME/miniforge3" "$HOME/mambaforge" "$HOME/anaconda3"; do
        [[ -n "$base" ]] || continue
        for sub in bin/mamba bin/conda condabin/conda; do
            if [[ -x "${base}/${sub}" ]]; then
                echo "${base}/${sub}"; return 0
            fi
        done
    done
    return 1
}

detect_conda_base() {
    if [[ -n "${CONDA_BASE:-}" && -d "${CONDA_BASE}" ]]; then
        echo "${CONDA_BASE}"; return 0
    fi
    if command -v conda >/dev/null 2>&1; then
        conda info --base 2>/dev/null && return 0
    fi
    for base in "$HOME/miniconda3" "$HOME/miniforge3" "$HOME/mambaforge" "$HOME/anaconda3"; do
        if [[ -d "$base" ]]; then
            echo "$base"; return 0
        fi
    done
    return 1
}

SOLVER="$(detect_solver || true)"
if [[ -z "$SOLVER" ]]; then
    echo "[warp-install] ERROR: Could not locate micromamba, mamba, or conda." >&2
    exit 1
fi

if [[ -z "$ENV_PREFIX" ]]; then
    CONDA_BASE_DIR="$(detect_conda_base || true)"
    if [[ -z "$CONDA_BASE_DIR" ]]; then
        echo "[warp-install] ERROR: Could not resolve conda base dir; pass --env-prefix DIR." >&2
        exit 1
    fi
    ENV_PREFIX="${CONDA_BASE_DIR}/envs/${ENV_NAME}"
fi

# Double-check prefix never targets relion-5.0 / relion-5.1
BASE_CHECK="$(basename "$ENV_PREFIX")"
if [[ "$BASE_CHECK" == "relion-5.0" || "$BASE_CHECK" == "relion-5.1" ]]; then
    echo "[warp-install] ERROR: Refusing to modify protected RELION environment at ${ENV_PREFIX}." >&2
    exit 1
fi

echo "[warp-install] Solver      : ${SOLVER}"
echo "[warp-install] Mode        : ${INSTALL_MODE}"
echo "[warp-install] Env prefix  : ${ENV_PREFIX}"
if [[ "$INSTALL_MODE" == "source" ]]; then
    echo "[warp-install] Upstream SHA: ${WARP_UPSTREAM_SHA}"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[warp-install] DRY-RUN: would provision ${ENV_PREFIX} (${INSTALL_MODE}) and verify WarpTools + WarpWorker2."
    exit 0
fi

STAMP_FILE="${ENV_PREFIX}/.relion_neon_warp_meta.json"
if [[ "$FORCE" -eq 0 && -x "${ENV_PREFIX}/bin/WarpTools" && -f "${STAMP_FILE}" ]]; then
    if [[ "$INSTALL_MODE" == "conda" ]] || grep -q "\"git_sha\": \"${WARP_UPSTREAM_SHA}\"" "${STAMP_FILE}" 2>/dev/null; then
        echo "[warp-install] Existing verified Warp env found at ${ENV_PREFIX} (use --force to rebuild)."
        exit 0
    fi
fi

SOLVER_NAME="$(basename "$SOLVER")"
run_env_create() {
    local prefix="$1"; shift
    if [[ "$SOLVER_NAME" == "micromamba" ]]; then
        "$SOLVER" create -y -p "$prefix" "$@"
    else
        "$SOLVER" create -y -p "$prefix" "$@"
    fi
}

run_env_install() {
    local prefix="$1"; shift
    "$SOLVER" install -y -p "$prefix" "$@"
}

if [[ "$INSTALL_MODE" == "conda" ]]; then
    if [[ ! -d "$ENV_PREFIX" ]]; then
        run_env_create "$ENV_PREFIX" \
            -c warpem -c nvidia/label/cuda-12.9.0 -c conda-forge \
            "${WARP_CONDA_SPEC}" python=3.11.9 scipy tifffile imagecodecs mrcfile pillow numpy matplotlib-base
    else
        run_env_install "$ENV_PREFIX" \
            -c warpem -c nvidia/label/cuda-12.9.0 -c conda-forge \
            "${WARP_CONDA_SPEC}" scipy tifffile imagecodecs mrcfile pillow numpy matplotlib-base
    fi
    if [[ "$WITH_BOXNET2_RUNTIME" -eq 1 ]]; then
        "${ENV_PREFIX}/bin/python" -m pip install --no-cache-dir onnxruntime-gpu || \
            "${ENV_PREFIX}/bin/python" -m pip install --no-cache-dir onnxruntime || true
    fi
    cat > "${STAMP_FILE}" <<EOF
{
  "install_mode": "conda",
  "warp_spec": "${WARP_CONDA_SPEC}",
  "installed_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
else
    # Source build of upstream warpem/warp main in isolated env
    BUILD_DEPS=(
        python=3.11.9
        pip
        libtiff
        fontconfig
        "pytorch=*=cuda129*"
        fftw
        "cxx-compiler>=1.7"
        "dotnet=10.0"
        "cuda-version=12.9"
        "cuda-nvcc=12.9"
        cuda-cudart-dev
        cuda-cudart-static
        libcufft-dev
        libcublas-dev
        libcurand-dev
        cuda-nvrtc-dev
        "cmake<4"
        ninja
        git
        scipy
        tifffile
        imagecodecs
        mrcfile
        pillow
        numpy
        matplotlib-base
    )
    if [[ ! -d "$ENV_PREFIX" ]]; then
        run_env_create "$ENV_PREFIX" \
            -c nvidia/label/cuda-12.9.0 -c conda-forge \
            "${BUILD_DEPS[@]}"
    else
        run_env_install "$ENV_PREFIX" \
            -c nvidia/label/cuda-12.9.0 -c conda-forge \
            "${BUILD_DEPS[@]}"
    fi

    if [[ "$WITH_BOXNET2_RUNTIME" -eq 1 ]]; then
        "${ENV_PREFIX}/bin/python" -m pip install --no-cache-dir onnxruntime-gpu || \
            "${ENV_PREFIX}/bin/python" -m pip install --no-cache-dir onnxruntime || true
    fi

    WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/warp_neon_build.XXXXXX")"
    trap 'rm -rf "${WORK_TMP}"' EXIT

    if [[ -n "$SOURCE_CACHE" ]]; then
        mkdir -p "$(dirname "$SOURCE_CACHE")"
        if [[ ! -d "${SOURCE_CACHE}/.git" ]]; then
            git clone --filter=blob:none "$WARP_UPSTREAM_URL" "$SOURCE_CACHE"
        fi
        git -C "$SOURCE_CACHE" fetch --all --tags
        git clone "$SOURCE_CACHE" "${WORK_TMP}/warp"
    else
        git clone --filter=blob:none "$WARP_UPSTREAM_URL" "${WORK_TMP}/warp"
    fi
    git -C "${WORK_TMP}/warp" checkout --detach "${WARP_UPSTREAM_SHA}"

    echo "[warp-install] Building NativeAcceleration, LibTorchSharp, and .NET 10 Warp binaries (jobs=${BUILD_JOBS})..."
    (
        export CONDA_PREFIX="${ENV_PREFIX}"
        export PREFIX="${ENV_PREFIX}"
        export DOTNET_ROOT="${ENV_PREFIX}/lib/dotnet"
        export DOTNET_TOOLS="${DOTNET_ROOT}/tools"
        export DOTNET_CLI_TELEMETRY_OPTOUT=1
        export DOTNET_LTTNG=0
        export DOTNET_MULTILEVEL_LOOKUP=0
        export DOTNET_NOLOGO=1
        export PATH="${DOTNET_ROOT}:${DOTNET_TOOLS}:${ENV_PREFIX}/bin:${PATH}"
        CONDA_CC="$(ls "${ENV_PREFIX}"/bin/*-conda-linux-gnu-gcc 2>/dev/null | head -n 1 || true)"
        CONDA_CXX="$(ls "${ENV_PREFIX}"/bin/*-conda-linux-gnu-g++ 2>/dev/null | head -n 1 || true)"
        if [[ -n "${CONDA_CC}" && -n "${CONDA_CXX}" ]]; then
            export CC="${CONDA_CC}"
            export CXX="${CONDA_CXX}"
        fi
        export CPATH="${ENV_PREFIX}/include${CPATH:+:${CPATH}}"
        export LIBRARY_PATH="${ENV_PREFIX}/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}"
        export CPPFLAGS="-I${ENV_PREFIX}/include ${CPPFLAGS:-}"
        export LDFLAGS="-L${ENV_PREFIX}/lib -Wl,-rpath,${ENV_PREFIX}/lib ${LDFLAGS:-}"
        CMAKE_BASE=(
            "-DCMAKE_PREFIX_PATH=${ENV_PREFIX}"
            "-DCMAKE_INSTALL_PREFIX=${ENV_PREFIX}"
            "-DCMAKE_CUDA_COMPILER=${ENV_PREFIX}/bin/nvcc"
            "-DCUDAToolkit_ROOT=${ENV_PREFIX}"
            "-DCMAKE_CXX_FLAGS=-I${ENV_PREFIX}/include"
            "-DCMAKE_C_FLAGS=-I${ENV_PREFIX}/include"
        )
        if [[ -n "${CONDA_CC}" && -n "${CONDA_CXX}" ]]; then
            CMAKE_BASE+=(
                "-DCMAKE_C_COMPILER=${CONDA_CC}"
                "-DCMAKE_CXX_COMPILER=${CONDA_CXX}"
                "-DCMAKE_CUDA_HOST_COMPILER=${CONDA_CXX}"
            )
        fi
        cd "${WORK_TMP}/warp"
        source scripts/linux-target.sh
        rm -rf NativeAcceleration/build LibTorchSharp/build
        cmake "${CMAKE_BASE[@]}" -S NativeAcceleration -B NativeAcceleration/build
        cmake --build NativeAcceleration/build --parallel "${BUILD_JOBS}"
        TORCH_CMAKE_PREFIX_PATH="$("${ENV_PREFIX}/bin/python" -c 'import torch; print(torch.utils.cmake_prefix_path)')"
        # PyTorch >= 2.13 headers require C++20 and replaced deprecated Tensor::cholesky with at::linalg_cholesky
        sed -i 's/cmake_minimum_required (VERSION 3.0)/cmake_minimum_required (VERSION 3.16)/; s/set(CMAKE_CXX_STANDARD 11)/set(CMAKE_CXX_STANDARD 20)/' LibTorchSharp/CMakeLists.txt
        sed -i 's/target_link_libraries(LibTorchSharp/target_compile_features(LibTorchSharp PRIVATE cxx_std_20)\ntarget_link_libraries(LibTorchSharp/' LibTorchSharp/LibTorchSharp/CMakeLists.txt
        sed -i 's/tensor->cholesky(upper)/at::linalg_cholesky(*tensor, upper)/' LibTorchSharp/LibTorchSharp/THSTensor.cpp
        cmake "${CMAKE_BASE[@]}" -DCMAKE_CXX_STANDARD=20 -DCMAKE_CXX_STANDARD_REQUIRED=ON -DCMAKE_PREFIX_PATH="${TORCH_CMAKE_PREFIX_PATH};${ENV_PREFIX}" -S LibTorchSharp -B LibTorchSharp/build
        cmake --build LibTorchSharp/build --parallel "${BUILD_JOBS}"
        PUBLISH_DIR="${WORK_TMP}/warp/Release/${WARP_RUNTIME_ID}/publish"
        mkdir -p "${PUBLISH_DIR}"
        cp NativeAcceleration/build/lib/libNativeAcceleration.so "${PUBLISH_DIR}/"
        cp LibTorchSharp/build/LibTorchSharp/libLibTorchSharp.so "${PUBLISH_DIR}/"
        ./scripts/publish-unix.sh
        mkdir -p "${ENV_PREFIX}/bin" "${ENV_PREFIX}/lib"
        for exe in EstimateWeights Frankenmap MCore MTools MrcConverter Noise2Half Noise2Map Noise2Mic Noise2Tomo WarpTools WarpWorker WarpWorker2; do
            if [[ -f "${PUBLISH_DIR}/${exe}" ]]; then
                install -m 0755 "${PUBLISH_DIR}/${exe}" "${ENV_PREFIX}/bin/${exe}"
            fi
        done
        cp -f "${PUBLISH_DIR}"/*.pdb "${ENV_PREFIX}/bin/" 2>/dev/null || true
        cp -f "${PUBLISH_DIR}"/*.config "${ENV_PREFIX}/bin/" 2>/dev/null || true
        for lib in "${PUBLISH_DIR}"/*.so*; do
            if [[ -f "${lib}" ]]; then
                install -m 0755 "${lib}" "${ENV_PREFIX}/lib/$(basename "${lib}")"
            fi
        done
    )

    cat > "${STAMP_FILE}" <<EOF
{
  "install_mode": "source",
  "git_sha": "${WARP_UPSTREAM_SHA}",
  "has_gain_fix": true,
  "has_wait_async": true,
  "has_stack_resident": true,
  "installed_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
fi

# CPU-safe verification probe
echo "[warp-install] Verifying WarpTools and WarpWorker2 (CPU-safe probe)..."
DOTNET_ROOT="${ENV_PREFIX}/lib/dotnet" DOTNET_LTTNG=0 DOTNET_MULTILEVEL_LOOKUP=0 \
    LD_LIBRARY_PATH="${ENV_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    CUDA_VISIBLE_DEVICES="" "${ENV_PREFIX}/bin/WarpTools" --help >/dev/null
if [[ -x "${ENV_PREFIX}/bin/WarpWorker2" ]]; then
    CUDA_VISIBLE_DEVICES="" "${ENV_PREFIX}/bin/WarpWorker2" --help >/dev/null
fi
echo "[warp-install] SUCCESS: Warp environment ready at ${ENV_PREFIX}"
