#!/usr/bin/env bash
# Featherweight end-to-end validation test for RELION-5 Neon.
# Designed to be safe on busy workstations:
#   - Uses 1 CPU thread (--j 1)
#   - Uses ~150-350 MiB GPU VRAM for ~1-2 seconds (thanks to dynamic VRAM pool)
#   - Automatically picks the GPU with the most free VRAM and SKIPS the GPU test
#     if no GPU has >= MIN_FREE_MIB (default 1500 MiB) free, so running jobs are never disturbed.
#   - Pass --no-gpu for a 0-VRAM / 0-GPU check.
set -euo pipefail

unset LC_ALL
export LC_NUMERIC=C
export CUDA_DEVICE_ORDER=PCI_BUS_ID

NO_GPU=0
MIN_FREE_MIB=1500
FORCED_GPU=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-gpu) NO_GPU=1; shift ;;
        --gpu) FORCED_GPU="$2"; shift 2 ;;
        --min-free-mib) MIN_FREE_MIB="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--no-gpu] [--gpu ID] [--min-free-mib N]"
            exit 0 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NEON_BIN="${NEON_BIN:-${SCRIPT_DIR}/../build/bin}"
if [[ ! -x "${NEON_BIN}/relion_refine" && -x "${SCRIPT_DIR}/relion/build/bin/relion_refine" ]]; then
    NEON_BIN="${SCRIPT_DIR}/relion/build/bin"
fi
if [[ ! -x "${NEON_BIN}/relion_refine" ]]; then
    echo "[FAIL] RELION-5 Neon binaries not found at ${NEON_BIN} (set NEON_BIN=/path/to/build/bin)" >&2
    exit 1
fi

PASS=0
FAIL=0
ok()   { echo "  [PASS] $*"; PASS=$((PASS + 1)); }
warn() { echo "  [WARN] $*"; }
fail() { echo "  [FAIL] $*"; FAIL=$((FAIL + 1)); }

echo "================================================================"
echo " RELION-5 Neon Featherweight Validation ($(hostname))"
echo " Install: ${SCRIPT_DIR}"
echo "================================================================"

# 1. PATH default check (interactive shell)
echo "[1/8] Interactive shell PATH check"
TERM_RELION="$(bash -lic 'command -v relion 2>/dev/null || true' 2>/dev/null | tail -n 1)"
if [[ "${TERM_RELION}" == "${NEON_BIN}/relion" ]] || [[ "$(readlink -f "${TERM_RELION}" 2>/dev/null || true)" == "$(readlink -f "${NEON_BIN}/relion")" ]]; then
    ok "Default terminal 'relion' -> ${TERM_RELION}"
else
    warn "Default terminal 'relion' is '${TERM_RELION:-<not found>}' (expected ${NEON_BIN}/relion)"
fi

# 2. Binary versions & shared library check (0 GPU, 0 load)
echo "[2/8] Binary versions & shared library resolution"
VER="$(DISPLAY="" "${NEON_BIN}/relion" --version 2>&1 | grep -m1 'RELION version' || true)"
if [[ -n "${VER}" ]]; then
    ok "GUI binary: ${VER}"
else
    fail "Could not run ${NEON_BIN}/relion --version"
fi

MISSING_LIBS=""
for bin in relion relion_refine relion_refine_mpi relion_reconstruct relion_reconstruct_mpi relion_flex_analyse relion_image_handler; do
    miss="$(ldd "${NEON_BIN}/${bin}" 2>&1 | grep 'not found' || true)"
    if [[ -n "${miss}" ]]; then
        MISSING_LIBS="${MISSING_LIBS}${bin}: ${miss}\n"
    fi
done
if [[ -z "${MISSING_LIBS}" ]]; then
    ok "Zero missing shared libraries (FLTK, CUDA, TIFF, PNG, FFTW, MPI)"
else
    fail "Missing shared libraries:\n${MISSING_LIBS}"
fi

# 3. Native GPU architecture cubin check
echo "[3/8] Compiled CUDA architectures vs installed GPUs"
CUOBJ="$(command -v cuobjdump || ls /usr/local/cuda*/bin/cuobjdump 2>/dev/null | head -n 1 || true)"
if [[ -n "${CUOBJ}" ]]; then
    BUILT_ARCHS="$("${CUOBJ}" --list-elf "${NEON_BIN}/relion_refine" 2>/dev/null | grep -oE 'sm_[0-9]+' | sort -u | tr '\n' ' ' | sed 's/ $//')"
    GPU_CAPS="$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null | tr '\n' ';' | sed 's/;$//' || echo 'none')"
    if [[ -n "${BUILT_ARCHS}" ]]; then
        ok "Compiled cubins: [${BUILT_ARCHS}] | Node GPUs: ${GPU_CAPS}"
    else
        fail "No CUDA cubins found in relion_refine"
    fi
else
    warn "cuobjdump not found in PATH"
fi

# 4. Tiny OpenMPI launch check (0 GPU, <0.2s)
echo "[4/8] OpenMPI launch sanity check"
MPI_OUT="$(mpirun -np 2 "${NEON_BIN}/relion_refine_mpi" --version 2>&1 | grep -c 'RELION version' || true)"
if [[ "${MPI_OUT}" -ge 2 ]]; then
    ok "mpirun -np 2 relion_refine_mpi --version returned ${MPI_OUT} ranks cleanly"
else
    fail "mpirun -np 2 relion_refine_mpi --version failed (ranks=${MPI_OUT})"
fi

# 5. Blush daemon Python + PyTorch + weights check (0 GPU VRAM allocated)
echo "[5/8] Blush persistent daemon & PyTorch environment"
PY_EXE="$(grep -m1 '^python_executable=' "${NEON_BIN}/relion_python_blush" 2>/dev/null | cut -d'"' -f2 || true)"
BLUSH_DIR="$(grep -m1 '^blush_source_dir=' "${NEON_BIN}/relion_python_blush" 2>/dev/null | cut -d'"' -f2 || true)"
TORCH_HOME_CFG="$(grep -m1 '^torch_home=' "${NEON_BIN}/relion_python_blush" 2>/dev/null | cut -d'"' -f2 || true)"
if [[ -n "${PY_EXE}" && -x "${PY_EXE}" && -n "${BLUSH_DIR}" && -d "${BLUSH_DIR}" ]]; then
    BLUSH_CHECK="$(PYTHONPATH="${BLUSH_DIR}" TORCH_HOME="${TORCH_HOME_CFG}" "${PY_EXE}" -c "
import os, torch, relion_blush.daemon, relion_blush.command_line
has_cuda = torch.cuda.is_available()
n_dev = torch.cuda.device_count() if has_cuda else 0
assert relion_blush.daemon._resolve_devices('-1') == ['cpu'], 'blush --gpu -1 must map to cpu'
print(f'torch={torch.__version__} cuda={has_cuda} gpus={n_dev} daemon_mod={os.path.basename(relion_blush.daemon.__file__)}')
" 2>&1 || true)"
    if [[ "${BLUSH_CHECK}" == torch=* ]]; then
        ok "Blush import OK (${BLUSH_CHECK})"
    else
        fail "Blush import failed: ${BLUSH_CHECK}"
    fi
    CKPT_COUNT="$(find "${TORCH_HOME_CFG}" -maxdepth 3 -name '*blush*' 2>/dev/null | wc -l || echo 0)"
    if [[ "${CKPT_COUNT}" -gt 0 ]]; then
        ok "Blush weights cached in ${TORCH_HOME_CFG}"
    else
        warn "No cached Blush weights found yet in ${TORCH_HOME_CFG} (will download on first --blush run)"
    fi
elif [[ -z "${BLUSH_DIR}" ]]; then
    warn "Optional Blush Neon daemon not configured (core-only build; install with ./scripts/install_relion_neon.sh --with-tools to enable)"
else
    fail "Blush python (${PY_EXE}) or source dir (${BLUSH_DIR}) missing"
fi

# 6. Featherweight end-to-end 3D GPU refinement smoke test (1 CPU thread, ~200 MiB VRAM, ~1-2s)
echo "[6/8] Featherweight 3D GPU refinement smoke test (8x 32px synthetic particles, --j 1)"
if [[ "${NO_GPU}" -eq 1 ]]; then
    warn "Skipped GPU test (--no-gpu requested)"
else
    # Pick requested GPU or GPU with maximum free VRAM
    if [[ -n "${FORCED_GPU}" ]]; then
        FREE_MIB="$(nvidia-smi -i "${FORCED_GPU}" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | head -n 1 || true)"
        BEST_GPU="${FORCED_GPU}"
    else
        BEST_GPU_LINE="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | awk -F',' '{gsub(/ /,""); print $2, $1}' | sort -nr | head -n 1 || true)"
        FREE_MIB="$(echo "${BEST_GPU_LINE}" | awk '{print $1}')"
        BEST_GPU="$(echo "${BEST_GPU_LINE}" | awk '{print $2}')"
    fi

    if [[ -z "${FREE_MIB}" || ! "${FREE_MIB}" =~ ^[0-9]+$ || "${FREE_MIB}" -lt "${MIN_FREE_MIB}" ]]; then
        warn "Skipped GPU test: max free VRAM is ${FREE_MIB:-0} MiB (< ${MIN_FREE_MIB} MiB safety threshold)"
    else
        SMOKE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/relion_neon_smoke.XXXXXX")"
        trap 'rm -rf "${SMOKE_DIR}"' EXIT

        # Generate tiny 32x32x32 reference + 8 synthetic 32x32 particles + STAR file (~200 KB)
        GEN_PY="${PY_EXE}"
        if [[ -z "${GEN_PY}" || ! -x "${GEN_PY}" ]]; then
            GEN_PY="$(command -v python3 || true)"
        fi
        if [[ -z "${GEN_PY}" ]]; then
            fail "No python3 interpreter found to generate synthetic smoke-test MRC files"
        fi
        "${GEN_PY}" - "${SMOKE_DIR}" << 'PYGEN'
import os, sys, struct, math

out_dir = sys.argv[1]
N = 32
N_PART = 8

def write_mrc(path, nx, ny, nz, data_floats, angpix=2.0):
    # Minimal valid MRC2014 float32 header (1024 bytes)
    hdr = bytearray(1024)
    struct.pack_into('<10i', hdr, 0, nx, ny, nz, 2, 0, 0, 0, nx, ny, nz)
    struct.pack_into('<6f', hdr, 40, nx*angpix, ny*angpix, nz*angpix, 90.0, 90.0, 90.0)
    struct.pack_into('<3i', hdr, 64, 1, 2, 3)
    dmin, dmax = min(data_floats), max(data_floats)
    dmean = sum(data_floats) / len(data_floats)
    struct.pack_into('<3f', hdr, 76, dmin, dmax, dmean)
    hdr[208:212] = b'MAP '
    hdr[212:216] = b'\x44\x41\x00\x00'  # little-endian IEEE
    rms = math.sqrt(sum((v - dmean)**2 for v in data_floats) / len(data_floats))
    struct.pack_into('<f', hdr, 216, rms)
    with open(path, 'wb') as f:
        f.write(hdr)
        f.write(struct.pack(f'<{len(data_floats)}f', *data_floats))

# Asymmetric Gaussian blob 32x32x32
ref = []
cx, cy, cz = N/2.0, N/2.0, N/2.0
for z in range(N):
    for y in range(N):
        for x in range(N):
            r1 = ((x-cx+3)**2 + (y-cy)**2 + (z-cz)**2) / 18.0
            r2 = ((x-cx-4)**2 + (y-cy-2)**2 + (z-cz+2)**2) / 10.0
            ref.append(math.exp(-r1) + 0.7*math.exp(-r2))
write_mrc(os.path.join(out_dir, 'ref.mrc'), N, N, N, ref)

# 8 2D projections (simple z-sum with tiny deterministic noise)
proj = [0.0] * (N * N)
for z in range(N):
    off = z * N * N
    for i in range(N * N):
        proj[i] += ref[off + i]
stack = []
for p in range(N_PART):
    for i in range(N * N):
        noise = 0.05 * math.sin((p + 1) * 13.7 + i * 0.31)
        stack.append(proj[i] + noise)
write_mrc(os.path.join(out_dir, 'parts.mrcs'), N, N, N_PART, stack)

star = f"""data_optics

loop_
_rlnOpticsGroupName #1
_rlnOpticsGroup #2
_rlnVoltage #3
_rlnSphericalAberration #4
_rlnAmplitudeContrast #5
_rlnImagePixelSize #6
_rlnImageSize #7
_rlnImageDimensionality #8
opticsGroup1 1 300.0 2.7 0.1 2.0 {N} 2

data_particles

loop_
_rlnImageName #1
_rlnOpticsGroup #2
_rlnAngleRot #3
_rlnAngleTilt #4
_rlnAnglePsi #5
_rlnOriginXAngst #6
_rlnOriginYAngst #7
"""
for p in range(1, N_PART + 1):
    star += f"{p:06d}@{os.path.join(out_dir, 'parts.mrcs')} 1 0.0 0.0 0.0 0.0 0.0\n"
with open(os.path.join(out_dir, 'parts.star'), 'w') as f:
    f.write(star)
PYGEN

        T0=$(LC_ALL=C date +%s.%N)
        # Run 1-iter single-process GPU refinement (0 --free_gpu_memory, --j 1, dynamic VRAM!)
        CUDA_VISIBLE_DEVICES="${BEST_GPU}" "${NEON_BIN}/relion_refine" \
            --i "${SMOKE_DIR}/parts.star" \
            --ref "${SMOKE_DIR}/ref.mrc" \
            --o "${SMOKE_DIR}/run" \
            --iter 1 --K 1 --pad 1 \
            --particle_diameter 48 \
            --healpix_order 1 --offset_range 2 --offset_step 2 \
            --sym C1 --j 1 --gpu 0 --pool 8 \
            --dont_combine_weights_via_disc \
            --random_seed 42 \
            > "${SMOKE_DIR}/run.out" 2>&1 &
        RPID=$!

        PEAK_MIB=0
        while kill -0 "${RPID}" 2>/dev/null; do
            MEM="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F',' -v p="${RPID}" '{gsub(/ /,""); if($1==p && $2 ~ /^[0-9]+$/) print $2}' | sort -rn | head -n 1 || true)"
            if [[ -n "${MEM}" && "${MEM}" =~ ^[0-9]+$ && "${MEM}" -gt "${PEAK_MIB}" ]]; then
                PEAK_MIB="${MEM}"
            fi
            sleep 0.1
        done
        set +e
        wait "${RPID}"
        RC=$?
        set -e
        T1=$(LC_ALL=C date +%s.%N)
        ELAPSED="$(LC_ALL=C awk -v a="${T0}" -v b="${T1}" 'BEGIN{printf "%.2f", b-a}')"

        if [[ "${RC}" -eq 0 && -s "${SMOKE_DIR}/run_it001_class001.mrc" && -s "${SMOKE_DIR}/run_it001_data.star" ]]; then
            ok "GPU ${BEST_GPU} 1-iter 3D refine passed in ${ELAPSED}s (peak process VRAM: ~${PEAK_MIB} MiB, free before: ${FREE_MIB} MiB)"
        else
            fail "GPU ${BEST_GPU} smoke test failed (rc=${RC}, ${ELAPSED}s). Tail:"
            tail -n 15 "${SMOKE_DIR}/run.out" || true
        fi

        # 7. Featherweight standalone relion_reconstruct --gpu check (~0.2s, ~150 MiB VRAM)
        echo "[7/8] Featherweight standalone relion_reconstruct --gpu check"
        T0_R=$(LC_ALL=C date +%s.%N)
        set +e
        CUDA_VISIBLE_DEVICES="${BEST_GPU}" "${NEON_BIN}/relion_reconstruct" \
            --i "${SMOKE_DIR}/parts.star" \
            --o "${SMOKE_DIR}/recon.mrc" \
            --sym C1 --j 1 --gpu 0 \
            > "${SMOKE_DIR}/recon.out" 2>&1
        RC_R=$?
        set -e
        T1_R=$(LC_ALL=C date +%s.%N)
        ELAPSED_R="$(LC_ALL=C awk -v a="${T0_R}" -v b="${T1_R}" 'BEGIN{printf "%.2f", b-a}')"
        if [[ "${RC_R}" -eq 0 && -s "${SMOKE_DIR}/recon.mrc" ]]; then
            ok "GPU ${BEST_GPU} relion_reconstruct --gpu passed in ${ELAPSED_R}s"
        else
            fail "GPU ${BEST_GPU} relion_reconstruct --gpu failed (rc=${RC_R}, ${ELAPSED_R}s). Tail:"
            tail -n 15 "${SMOKE_DIR}/recon.out" || true
        fi
    fi
fi

# 8. STA / Cryo-ET GPU CLI smoke check (0 GPU VRAM, works with --no-gpu)
echo "[8/8] STA / Cryo-ET GPU CLI smoke check"
STA_BINS=(
    relion_tomo_reconstruct_tomogram
    relion_tomo_subtomo
    relion_tomo_reconstruct_particle
    relion_tomo_refine_ctf
    relion_tomo_align
)
STA_MISSING_BINS=""
STA_MISSING_LIBS=""
STA_MISSING_GPU_FLAG=""
STA_OFF_PATH=0
for bin in "${STA_BINS[@]}"; do
    BIN_PATH="${NEON_BIN}/${bin}"
    if [[ ! -x "${BIN_PATH}" ]]; then
        STA_MISSING_BINS="${STA_MISSING_BINS} ${bin}"
        continue
    fi
    if ! command -v "${bin}" >/dev/null 2>&1; then
        STA_OFF_PATH=$((STA_OFF_PATH + 1))
    fi
    miss="$(ldd "${BIN_PATH}" 2>&1 | grep 'not found' || true)"
    if [[ -n "${miss}" ]]; then
        STA_MISSING_LIBS="${STA_MISSING_LIBS}${bin}: ${miss}\n"
    fi
    help_out="$("${BIN_PATH}" --help 2>&1 || true)"
    if ! grep -qE '(^|[[:space:]])--gpu([[:space:]]|$)' <<< "${help_out}"; then
        STA_MISSING_GPU_FLAG="${STA_MISSING_GPU_FLAG} ${bin}"
    fi
done

if [[ -n "${STA_MISSING_BINS}" ]]; then
    fail "Missing STA GPU binaries in ${NEON_BIN}:${STA_MISSING_BINS}"
elif [[ -n "${STA_MISSING_LIBS}" ]]; then
    fail "Missing shared libraries in STA GPU binaries:\n${STA_MISSING_LIBS}"
elif [[ -n "${STA_MISSING_GPU_FLAG}" ]]; then
    fail "STA binaries missing --gpu in --help:${STA_MISSING_GPU_FLAG}"
else
    ok "All 5 STA GPU binaries exist, link cleanly, and advertise --gpu in --help"
    if [[ "${STA_OFF_PATH}" -gt 0 ]]; then
        warn "${STA_OFF_PATH}/5 STA binaries not on current shell PATH (found in ${NEON_BIN})"
    else
        ok "All 5 STA GPU binaries resolved on PATH"
    fi
fi

# Companion tools summary (informational; optional tools never fail core-only builds)
FOUND_COMPANIONS=()
for tool in ctffind5_neon sidesplitter_neon relion_neon_diag relion_csparc2star relion_spisonet_neon relion_recovar relion_warp; do
    if [[ -x "${NEON_BIN}/${tool}" ]]; then
        FOUND_COMPANIONS+=("${tool}")
    fi
done
if [[ "${#FOUND_COMPANIONS[@]}" -gt 0 ]]; then
    ok "Companion tools present in ${NEON_BIN}: ${FOUND_COMPANIONS[*]}"
fi

echo "================================================================"
echo " Summary: ${PASS} passed, ${FAIL} failed"
echo "================================================================"
exit "${FAIL}"
