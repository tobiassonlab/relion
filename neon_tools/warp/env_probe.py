# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Environment discovery, WarpTools capability probing, model resolution, and GPU VRAM sizing."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class GpuDeviceInfo:
    """Per-GPU identity and memory info in CUDA_DEVICE_ORDER=PCI_BUS_ID order."""

    logical_index: int
    pci_index: int
    name: str
    total_mib: int
    free_mib: int
    uuid: str = ""


@dataclass
class WarpCapabilities:
    """Detected WarpTools / WarpWorker2 runtime capabilities and safety flags."""

    warp_tools: str | None = None
    warp_worker2: str | None = None
    env_prefix: str | None = None
    version_tag: str = "unknown"
    git_sha: str | None = None
    install_mode: str = "unknown"
    has_task_dir: bool = False
    has_gain_fix: bool = False
    has_wait_async: bool = False
    has_stack_resident: bool = False
    has_boxnet2_onnxruntime: bool = False
    has_boxnet2_cuda_ep: bool = False
    boxnet3_model: str | None = None
    boxnet2_model: str | None = None
    gpus: list[GpuDeviceInfo] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sanitized_env(warp_bin: str | Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("LC_ALL", None)
    env["LC_NUMERIC"] = "C"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("DOTNET_LTTNG", "0")
    env.setdefault("DOTNET_MULTILEVEL_LOOKUP", "0")
    env.setdefault("DOTNET_CLI_TELEMETRY_OPTOUT", "1")
    # Locate the isolated Warp conda env root to expose DOTNET_ROOT and shared native libs
    env_root: Path | None = None
    if warp_bin:
        wp = Path(warp_bin).expanduser()
        if wp.parent.name == "bin":
            env_root = wp.parent.parent
    if env_root is None and env.get("WARP_ENV_PREFIX"):
        cand = Path(env["WARP_ENV_PREFIX"]).expanduser()
        if cand.is_dir():
            env_root = cand
    if env_root is None:
        py_root = Path(os.path.realpath(os.sys.executable)).parent.parent
        if (py_root / "lib" / "dotnet").is_dir() or (py_root / "bin" / "WarpTools").is_file():
            env_root = py_root
    if env_root is not None:
        dotnet_dir = env_root / "lib" / "dotnet"
        if dotnet_dir.is_dir():
            env["DOTNET_ROOT"] = str(dotnet_dir)
        lib_dir = env_root / "lib"
        if lib_dir.is_dir():
            cur_ld = env.get("LD_LIBRARY_PATH", "")
            parts = [p for p in cur_ld.split(":") if p]
            if str(lib_dir) not in parts:
                env["LD_LIBRARY_PATH"] = f"{lib_dir}:{cur_ld}" if cur_ld else str(lib_dir)
    return env


def _candidate_warp_dirs() -> list[Path]:
    cands: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path | str | None) -> None:
        if not p:
            return
        path = Path(p).expanduser()
        key = str(path)
        if key not in seen:
            seen.add(key)
            cands.append(path)

    explicit_bin = os.environ.get("RELION_WARP_BIN")
    if explicit_bin:
        p = Path(explicit_bin).expanduser()
        _add(p.parent if p.is_file() else p)

    env_prefix = os.environ.get("WARP_ENV_PREFIX")
    if env_prefix:
        _add(Path(env_prefix) / "bin")

    # Sibling conda environments next to current Python interpreter
    py_exe = Path(os.path.realpath(os.sys.executable))
    if py_exe.parent.name == "bin":
        env_root = py_exe.parent.parent
        _add(env_root / "bin")
        if env_root.parent.name == "envs":
            for name in ("warp-neon", "warp"):
                _add(env_root.parent / name / "bin")

    # Standard conda roots
    conda_base = os.environ.get("CONDA_BASE")
    roots = [Path(conda_base)] if conda_base else []
    roots.extend(
        [
            Path.home() / "miniconda3",
            Path.home() / "miniforge3",
            Path.home() / "mambaforge",
            Path.home() / "anaconda3",
        ]
    )
    for root in roots:
        for name in ("warp-neon", "warp"):
            _add(root / "envs" / name / "bin")

    # Standard PATH
    which_wt = shutil.which("WarpTools")
    if which_wt:
        _add(Path(which_wt).parent)

    return cands


def find_warp_binaries(explicit_bin: str | None = None) -> tuple[Path | None, Path | None, Path | None]:
    """Locate (WarpTools, WarpWorker2, env_prefix)."""
    if explicit_bin:
        p = Path(explicit_bin).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            bin_dir = p.parent
            w2 = bin_dir / "WarpWorker2"
            env_prefix = bin_dir.parent if bin_dir.name == "bin" else bin_dir
            return p, (w2 if w2.is_file() and os.access(w2, os.X_OK) else None), env_prefix
        if p.is_dir():
            wt = p / "WarpTools"
            if wt.is_file() and os.access(wt, os.X_OK):
                w2 = p / "WarpWorker2"
                env_prefix = p.parent if p.name == "bin" else p
                return wt, (w2 if w2.is_file() and os.access(w2, os.X_OK) else None), env_prefix
        return None, None, None

    for bin_dir in _candidate_warp_dirs():
        wt = bin_dir / "WarpTools"
        if wt.is_file() and os.access(wt, os.X_OK):
            w2 = bin_dir / "WarpWorker2"
            env_prefix = bin_dir.parent if bin_dir.name == "bin" else bin_dir
            return wt, (w2 if w2.is_file() and os.access(w2, os.X_OK) else None), env_prefix
    return None, None, None


def _parse_dev_number(version_tag: str) -> int | None:
    m = re.search(r"dev(\d+)", version_tag, re.IGNORECASE)
    return int(m.group(1)) if m else None


def resolve_boxnet3_model(explicit: str | None = None, env_prefix: Path | None = None) -> Path | None:
    """Resolve BoxNet3 .pt model path without baking any private lab paths."""
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return p.resolve()
        return None

    search_dirs: list[Path] = []
    for var in ("RELION_WARP_MODEL_DIR", "WARP_MODELS", "WARP_BOXNET3_DIR"):
        val = os.environ.get(var)
        if val:
            base = Path(val).expanduser()
            search_dirs.extend([base, base / "boxnet3"])

    if env_prefix is not None:
        search_dirs.extend(
            [
                env_prefix / "models" / "boxnet3",
                env_prefix / "models",
                env_prefix.parent / "models" / "boxnet3",
                env_prefix.parent / "models",
            ]
        )

    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "relion_neon" / "warp_models"
    search_dirs.extend([cache_root / "boxnet3", cache_root])

    seen: set[str] = set()
    for d in search_dirs:
        key = str(d)
        if key in seen or not d.is_dir():
            continue
        seen.add(key)
        # Prefer BoxNet_*.pt first, then any .pt
        for pattern in ("BoxNet_*.pt", "*boxnet*.pt", "*.pt"):
            matches = sorted(d.glob(pattern))
            for m in matches:
                if m.is_file() and "junknet" not in m.name.lower():
                    return m.resolve()
    return None


def resolve_boxnet2_model(explicit: str | None = None, env_prefix: Path | None = None) -> Path | None:
    """Resolve Windows Warp 1.0.9 BoxNet2 (.onnx / .pt / SavedModel) path."""
    if explicit:
        p = Path(explicit).expanduser()
        if p.exists():
            return p.resolve()
        return None

    search_dirs: list[Path] = []
    for var in ("RELION_WARP_MODEL_DIR", "WARP_MODELS", "WARP_BOXNET2_DIR"):
        val = os.environ.get(var)
        if val:
            base = Path(val).expanduser()
            search_dirs.extend([base / "boxnet2", base])

    if env_prefix is not None:
        search_dirs.extend(
            [
                env_prefix / "models" / "boxnet2",
                env_prefix.parent / "models" / "boxnet2",
            ]
        )

    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "relion_neon" / "warp_models"
    search_dirs.extend([cache_root / "boxnet2", cache_root])

    seen: set[str] = set()
    for d in search_dirs:
        key = str(d)
        if key in seen or not d.is_dir():
            continue
        seen.add(key)
        # Prefer BoxNet2Mask_*.onnx, then any .onnx, then BoxNet2*.pt, then SavedModel dir
        for pattern in ("BoxNet2Mask*.onnx", "BoxNet2*.onnx", "*.onnx", "BoxNet2Mask*.pt", "BoxNet2*.pt"):
            matches = sorted(d.glob(pattern))
            for m in matches:
                if m.is_file():
                    return m.resolve()
        for sub in sorted(d.glob("BoxNet2*")):
            if sub.is_dir() and (sub / "saved_model.pb").is_file():
                return sub.resolve()
    return None


def query_gpus(gpu_ids_arg: str | None = None) -> list[GpuDeviceInfo]:
    """Query available NVIDIA GPUs respecting CUDA_VISIBLE_DEVICES and PCI_BUS_ID order."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip().lower() in ("", "nodevfiles", "-1", "none"):
        return []

    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return []

    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=index,name,memory.total,memory.free,uuid",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            env=_sanitized_env(),
            check=False,
        )
    except Exception:
        return []

    if proc.returncode != 0:
        return []

    all_gpus: list[GpuDeviceInfo] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            pci_idx = int(parts[0])
            name = parts[1]
            total_mib = int(float(parts[2]))
            free_mib = int(float(parts[3]))
            uuid = parts[4] if len(parts) >= 5 else ""
        except ValueError:
            continue
        all_gpus.append(
            GpuDeviceInfo(
                logical_index=pci_idx,
                pci_index=pci_idx,
                name=name,
                total_mib=total_mib,
                free_mib=free_mib,
                uuid=uuid,
            )
        )

    # Filter by CUDA_VISIBLE_DEVICES (supports integer indices OR GPU UUIDs)
    visible: list[GpuDeviceInfo]
    if cvd is not None and cvd.strip():
        tokens = [t.strip() for t in cvd.split(",") if t.strip()]
        visible = []
        for logical, tok in enumerate(tokens):
            match = None
            if tok.isdigit():
                idx = int(tok)
                match = next((g for g in all_gpus if g.pci_index == idx), None)
            else:
                match = next((g for g in all_gpus if g.uuid == tok or tok in g.uuid), None)
            if match is not None:
                visible.append(
                    GpuDeviceInfo(
                        logical_index=logical,
                        pci_index=match.pci_index,
                        name=match.name,
                        total_mib=match.total_mib,
                        free_mib=match.free_mib,
                        uuid=match.uuid,
                    )
                )
    else:
        visible = [
            GpuDeviceInfo(
                logical_index=i,
                pci_index=g.pci_index,
                name=g.name,
                total_mib=g.total_mib,
                free_mib=g.free_mib,
                uuid=g.uuid,
            )
            for i, g in enumerate(all_gpus)
        ]

    # Filter by RELION --gpu_ids string (e.g. "0,1" or "0:1" or "0")
    if gpu_ids_arg and gpu_ids_arg.strip():
        req_tokens = [t.strip() for t in re.split(r"[,:\s]+", gpu_ids_arg.strip()) if t.strip()]
        req_indices: list[int] = []
        for tok in req_tokens:
            if tok.isdigit():
                val = int(tok)
                if val not in req_indices:
                    req_indices.append(val)
        if req_indices:
            selected = [g for g in visible if g.logical_index in req_indices]
            if selected:
                return selected
    return visible


def choose_safe_perdevice(
    gpus: list[GpuDeviceInfo],
    n_items: int,
    stage: str,
    requested: int | None = None,
) -> int:
    """Auto-size WarpTools --perdevice conservatively from minimum free VRAM across selected GPUs.

    Ensures heterogeneous GPUs (e.g. 11 GiB + 12 GiB) never OOM while 20-24 GiB GPUs
    get full throughput when processing multiple items.
    """
    if requested is not None and requested > 0:
        return requested
    if not gpus or n_items <= len(gpus):
        return 1

    min_free_mib = min(g.free_mib for g in gpus)
    min_total_mib = min(g.total_mib for g in gpus)
    budget_mib = min(min_free_mib, min_total_mib)

    # Conservative VRAM footprints per WarpWorker2 instance
    per_worker_mib = {
        "boxnet": 3200,
        "motion_ctf": 7500,
        "preprocess": 9500,
        "extract": 6500,
        "ctf": 4500,
    }.get(stage, 8000)

    max_by_vram = max(1, int((budget_mib * 0.80) // per_worker_mib))
    max_by_work = max(1, (n_items + len(gpus) - 1) // len(gpus))
    # Cap at 2 workers/GPU by default to avoid PCIe/TIFF decode thrashing and VRAM fragmentation
    return max(1, min(2, max_by_vram, max_by_work))


def probe_warp_environment(
    explicit_bin: str | None = None,
    boxnet3_model: str | None = None,
    boxnet2_model: str | None = None,
    gpu_ids: str | None = None,
) -> WarpCapabilities:
    """Probe WarpTools/WarpWorker2 installation, version flags, BoxNet models, and GPUs."""
    caps = WarpCapabilities()
    wt, w2, env_prefix = find_warp_binaries(explicit_bin=explicit_bin)
    caps.warp_tools = str(wt) if wt else None
    caps.warp_worker2 = str(w2) if w2 else None
    caps.env_prefix = str(env_prefix) if env_prefix else None
    caps.gpus = query_gpus(gpu_ids)

    # Check ONNXRuntime availability for BoxNet2
    try:
        import onnxruntime as ort  # type: ignore

        caps.has_boxnet2_onnxruntime = True
        providers = ort.get_available_providers()
        caps.has_boxnet2_cuda_ep = "CUDAExecutionProvider" in providers
    except Exception:
        caps.has_boxnet2_onnxruntime = False
        caps.has_boxnet2_cuda_ep = False

    bn3 = resolve_boxnet3_model(boxnet3_model, env_prefix)
    bn2 = resolve_boxnet2_model(boxnet2_model, env_prefix)
    caps.boxnet3_model = str(bn3) if bn3 else None
    caps.boxnet2_model = str(bn2) if bn2 else None

    if not wt:
        caps.warnings.append(
            "WarpTools binary not found. Run ./neon_tools/warp/install_warp_env.sh or set RELION_WARP_BIN / WARP_ENV_PREFIX."
        )
        return caps

    # 1. Check RELION-5 Neon source-build stamp file
    if env_prefix is not None:
        stamp = env_prefix / ".relion_neon_warp_meta.json"
        if stamp.is_file():
            try:
                meta = json.loads(stamp.read_text(encoding="utf-8"))
                caps.install_mode = str(meta.get("install_mode", "source"))
                caps.git_sha = meta.get("git_sha")
                if meta.get("has_gain_fix"):
                    caps.has_gain_fix = True
                if meta.get("has_wait_async"):
                    caps.has_wait_async = True
                if meta.get("has_stack_resident"):
                    caps.has_stack_resident = True
                if caps.git_sha:
                    caps.version_tag = f"main@{caps.git_sha[:8]}"
            except Exception:
                pass

        # 2. Check conda-meta/warp-*.json for version tag
        conda_meta = env_prefix / "conda-meta"
        if conda_meta.is_dir() and caps.version_tag == "unknown":
            for jf in sorted(conda_meta.glob("warp-*.json")):
                try:
                    data = json.loads(jf.read_text(encoding="utf-8"))
                    ver = str(data.get("version", ""))
                    if ver:
                        caps.version_tag = ver
                        caps.install_mode = "conda"
                        dev_n = _parse_dev_number(ver)
                        if dev_n is not None and dev_n >= 42:
                            caps.has_gain_fix = True
                            caps.has_wait_async = True
                            caps.has_stack_resident = True
                        break
                except Exception:
                    continue

    # 3. Probe WarpTools fs_motion_and_ctf --help (CPU-safe) for --task_dir & --c_fit_thickness
    try:
        env = _sanitized_env()
        env["CUDA_VISIBLE_DEVICES"] = ""
        p = subprocess.run(
            [str(wt), "fs_motion_and_ctf", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
            check=False,
        )
        help_txt = (p.stdout or "") + "\n" + (p.stderr or "")
        caps.has_task_dir = "--task_dir" in help_txt
        # --c_fit_thickness was introduced after v2.0.0dev41 on main
        if "--c_fit_thickness" in help_txt and caps.warp_worker2:
            caps.has_gain_fix = True
            caps.has_wait_async = True
            caps.has_stack_resident = True
    except Exception:
        pass

    if not caps.has_gain_fix:
        caps.warnings.append(
            f"Detected WarpTools {caps.version_tag} without upstream eb946d20 gain/async fix. "
            "Movie extraction with a gain reference will use gain-safe staging or require upgrading via "
            "./neon_tools/warp/install_warp_env.sh --from-source."
        )

    return caps
