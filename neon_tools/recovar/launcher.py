#!/usr/bin/env python3
"""MIT License — RELION-5 Neon VRAM- and persistence-safe RECOVAR CLI launcher.

Wraps the ``recovar`` CLI inside the isolated ``recovar-neon`` Python 3.11
environment with:

1. **JAX allocator hygiene**: defaults ``XLA_PYTHON_CLIENT_PREALLOCATE=false``
   (keeping JAX's fast on-demand BFC allocator); only enables the slower
   ``XLA_PYTHON_CLIENT_ALLOCATOR=platform`` when ``RECOVAR_PLATFORM_ALLOCATOR=1``
   is explicitly requested.
2. **Prebuilt CUDA XLA FFI library**: exports ``RECOVAR_CUDA_LIB`` pointing to
   ``<env_prefix>/lib/recovar/libcuda_backproject.so`` when present and not
   overridden by the user.
3. **Headless plotting**: defaults ``MPLBACKEND=Agg``.
4. **Subcommand-aware, ``--help``-safe, ``CUDA_VISIBLE_DEVICES``-respecting VRAM
   guards**:
   - Passes ``-h`` / ``--help`` and empty invocations through untouched.
   - Queries free VRAM of the *first visible GPU* honoring
     ``CUDA_VISIBLE_DEVICES`` via ``nvidia-smi`` (never blindly GPU 0).
   - On ``pipeline`` only: injects ``--downsample 128`` (free VRAM <= 16 GiB) or
     ``--downsample 192`` (16 < free VRAM <= 24.5 GiB) when neither
     ``--downsample`` nor ``--no-downsample`` was supplied.
   - On the 9 verified heavy-GPU subcommands only: injects ``--gpu-budget-gb``
     (~80% of visible free VRAM, floored at 4.0 GiB) when absent, and
     ``--low-memory-option`` when free VRAM <= 12 GiB and neither
     ``--low-memory-option`` nor ``--very-low-memory-option`` was supplied.
5. **Persistence-safe NVMe scratch staging for ``pipeline``**:
   - Stages ``<outdir>/downsampled`` on local NVMe
     (``/tmp/recovar_scratch_<uid>_<pid>/downsampled``) via symlink during
     ``pipeline`` so heavy random downsampling I/O stays off network HDD NAS.
   - On exit (in ``finally``), copies downsampled outputs back into
     ``<outdir>/downsampled.tmp_<pid>``, unlinks the symlink, and atomically
     renames into ``<outdir>/downsampled`` (unless ``--ephemeral-scratch`` is
     set or downsampling produced no outputs), then unconditionally removes
     ``/tmp/recovar_scratch_<uid>_<pid>``.
"""

from __future__ import annotations

import dataclasses
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

# The 9 verified heavy-GPU RECOVAR subcommands that accept
# recovar.utils.parser_args.add_memory_planning_args() (--gpu-budget-gb,
# --low-memory-option, --very-low-memory-option).
HEAVY_GPU_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "pipeline",
        "pipeline_with_outliers",
        "analyze",
        "compute_state",
        "compute_trajectory",
        "reconstruct_from_external_embedding",
        "junk_particle_detection",
        "outlier_detection",
        "run_test_dataset",
    }
)

# Launcher-only flags consumed and stripped before invoking recovar.
LAUNCHER_FLAGS: frozenset[str] = frozenset(
    {
        "--neon-dry-run",
        "--no-nvme-scratch",
        "--ephemeral-scratch",
    }
)

_TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_CPU_SENTINEL_DEVICES: frozenset[str] = frozenset({"", "nodevfiles", "-1"})

VRAM_DOWNSAMPLE_128_MAX_GIB = 16.0
VRAM_DOWNSAMPLE_192_MAX_GIB = 24.5
VRAM_LOW_MEMORY_MAX_GIB = 12.0
GPU_BUDGET_FRACTION = 0.80
GPU_BUDGET_FLOOR_GIB = 4.0


@dataclasses.dataclass(frozen=True)
class GpuVramInfo:
    """Memory telemetry for the first visible CUDA GPU."""

    index: int
    uuid: str
    free_mib: float
    total_mib: float

    @property
    def free_gib(self) -> float:
        return self.free_mib / 1024.0

    @property
    def total_gib(self) -> float:
        return self.total_mib / 1024.0


@dataclasses.dataclass(frozen=True)
class ScratchPlan:
    """Planned NVMe scratch staging configuration for ``pipeline``."""

    enabled: bool
    reason: str
    outdir: Path | None = None
    target_downsampled: Path | None = None
    scratch_root: Path | None = None
    scratch_downsampled: Path | None = None
    ephemeral: bool = False


@dataclasses.dataclass(frozen=True)
class ExecutionPlan:
    """Fully resolved launcher environment, command, and staging plan."""

    subcommand: str | None
    is_help_or_empty: bool
    dry_run: bool
    gpu_info: GpuVramInfo | None
    env: dict[str, str]
    injected_flags: list[str]
    final_recovar_args: list[str]
    command: list[str]
    scratch: ScratchPlan


def _is_truthy(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in _TRUTHY_VALUES


def strip_launcher_flags(argv: Sequence[str]) -> tuple[list[str], bool, bool, bool]:
    """Strip Neon launcher flags before ``--``, returning remaining recovar args."""
    dry_run = False
    no_nvme_scratch = False
    ephemeral_scratch = False
    remaining: list[str] = []
    after_double_dash = False

    for arg in argv:
        if not after_double_dash and arg == "--":
            after_double_dash = True
            remaining.append(arg)
            continue
        if not after_double_dash and arg == "--neon-dry-run":
            dry_run = True
            continue
        if not after_double_dash and arg == "--no-nvme-scratch":
            no_nvme_scratch = True
            continue
        if not after_double_dash and arg == "--ephemeral-scratch":
            ephemeral_scratch = True
            continue
        remaining.append(arg)

    return remaining, dry_run, no_nvme_scratch, ephemeral_scratch


def _has_help_flag(args: Sequence[str]) -> bool:
    for arg in args:
        if arg == "--":
            break
        if arg in ("-h", "--help"):
            return True
    return False


def _has_option(args: Sequence[str], *names: str) -> bool:
    """Check whether any of *names* appears as ``--flag`` or ``--flag=...`` before ``--``."""
    prefixes = tuple(f"{name}=" for name in names)
    for arg in args:
        if arg == "--":
            break
        if arg in names or arg.startswith(prefixes):
            return True
    return False


def parse_outdir_arg(args: Sequence[str]) -> Path | None:
    """Extract the last ``-o`` / ``--outdir`` argument before ``--``, if present."""
    outdir_value: str | None = None
    idx = 0
    n = len(args)
    while idx < n:
        arg = args[idx]
        if arg == "--":
            break
        if arg in ("-o", "--outdir"):
            if idx + 1 < n:
                outdir_value = args[idx + 1]
                idx += 2
                continue
        elif arg.startswith("--outdir="):
            outdir_value = arg.split("=", 1)[1]
        elif arg.startswith("-o") and len(arg) > 2:
            outdir_value = arg[2:]
        idx += 1

    if not outdir_value:
        return None
    return Path(os.path.abspath(outdir_value))


def parse_nvidia_smi_csv(csv_text: str) -> list[GpuVramInfo]:
    """Parse ``nvidia-smi --query-gpu=index,uuid,memory.free,memory.total`` CSV."""
    gpus: list[GpuVramInfo] = []
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
            uuid = parts[1]
            free_mib = float(parts[2])
            total_mib = float(parts[3])
        except ValueError:
            continue
        if not (math.isfinite(free_mib) and math.isfinite(total_mib) and free_mib >= 0 and total_mib > 0):
            continue
        gpus.append(GpuVramInfo(index=idx, uuid=uuid, free_mib=free_mib, total_mib=total_mib))
    gpus.sort(key=lambda g: g.index)
    return gpus


def select_first_visible_gpu(
    gpus: Sequence[GpuVramInfo],
    env: Mapping[str, str],
) -> GpuVramInfo | None:
    """Select the first visible GPU honoring ``CUDA_VISIBLE_DEVICES`` and ``JAX_PLATFORMS``."""
    jax_platforms = (env.get("JAX_PLATFORMS") or env.get("JAX_PLATFORM_NAME") or "").strip().lower()
    if jax_platforms == "cpu":
        return None

    if not gpus:
        return None

    if "CUDA_VISIBLE_DEVICES" not in env:
        return gpus[0]

    raw_cvd = env["CUDA_VISIBLE_DEVICES"].strip()
    if raw_cvd.lower() in _CPU_SENTINEL_DEVICES:
        return None

    first_token = raw_cvd.split(",", 1)[0].strip()
    if not first_token or first_token.lower() in _CPU_SENTINEL_DEVICES or first_token.startswith("-"):
        return None

    # Integer device index
    if first_token.isdigit():
        target_index = int(first_token)
        for gpu in gpus:
            if gpu.index == target_index:
                return gpu
        return None

    # GPU UUID (exact or prefix match)
    for gpu in gpus:
        if gpu.uuid == first_token:
            return gpu
    for gpu in gpus:
        if gpu.uuid.startswith(first_token):
            return gpu

    return None


def query_visible_gpu_vram(env: Mapping[str, str]) -> GpuVramInfo | None:
    """Query free VRAM of the first visible GPU via ``nvidia-smi`` (graceful fallback)."""
    # Short-circuit if CPU-only mode is explicitly requested.
    jax_platforms = (env.get("JAX_PLATFORMS") or env.get("JAX_PLATFORM_NAME") or "").strip().lower()
    if jax_platforms == "cpu":
        return None
    if "CUDA_VISIBLE_DEVICES" in env:
        raw_cvd = env["CUDA_VISIBLE_DEVICES"].strip()
        if raw_cvd.lower() in _CPU_SENTINEL_DEVICES:
            return None
        first_token = raw_cvd.split(",", 1)[0].strip()
        if not first_token or first_token.lower() in _CPU_SENTINEL_DEVICES or first_token.startswith("-"):
            return None

    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None

    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=index,uuid,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    gpus = parse_nvidia_smi_csv(proc.stdout)
    return select_first_visible_gpu(gpus, env)


def build_environment(
    base_env: Mapping[str, str] | None = None,
    env_prefix: Path | None = None,
) -> dict[str, str]:
    """Build sanitized RECOVAR runtime environment."""
    env = dict(os.environ if base_env is None else base_env)

    # 1. Allocator hygiene: keep fast on-demand BFC allocator; platform allocator strictly opt-in.
    if not env.get("XLA_PYTHON_CLIENT_PREALLOCATE"):
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    if _is_truthy(env.get("RECOVAR_PLATFORM_ALLOCATOR")) and not env.get("XLA_PYTHON_CLIENT_ALLOCATOR"):
        env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

    # 2. Prebuilt custom CUDA XLA FFI library inside recovar-neon env prefix.
    prefix = Path(sys.prefix) if env_prefix is None else env_prefix
    default_cuda_lib = prefix / "lib" / "recovar" / "libcuda_backproject.so"
    if not env.get("RECOVAR_CUDA_LIB") and default_cuda_lib.is_file():
        env["RECOVAR_CUDA_LIB"] = str(default_cuda_lib)

    # 3. Headless plotting safety on clusters/workstations.
    if not env.get("MPLBACKEND"):
        env["MPLBACKEND"] = "Agg"

    return env


def compute_gpu_budget_gb(free_gib: float) -> float:
    """Compute conservative ~80% free-VRAM budget (floored to 0.1 GiB, min 4.0 GiB)."""
    scaled = math.floor(free_gib * GPU_BUDGET_FRACTION * 10.0) / 10.0
    return max(GPU_BUDGET_FLOOR_GIB, scaled)


def compute_injected_flags(
    subcommand: str | None,
    subcmd_args: Sequence[str],
    gpu_info: GpuVramInfo | None,
) -> list[str]:
    """Compute subcommand-aware VRAM safety flags to inject."""
    if not subcommand or gpu_info is None:
        return []

    injected: list[str] = []
    free_gib = gpu_info.free_gib

    # 1. Auto --downsample ONLY on `pipeline` / `pipeline_with_outliers` when neither --downsample nor --no-downsample was passed.
    if subcommand in ("pipeline", "pipeline_with_outliers") and not _has_option(subcmd_args, "--downsample", "--no-downsample"):
        if free_gib <= VRAM_DOWNSAMPLE_128_MAX_GIB:
            injected.extend(["--downsample", "128"])
        elif free_gib <= VRAM_DOWNSAMPLE_192_MAX_GIB:
            injected.extend(["--downsample", "192"])

    # 2. Memory-planning flags ONLY on the 9 verified heavy-GPU subcommands.
    if subcommand in HEAVY_GPU_SUBCOMMANDS:
        if not _has_option(subcmd_args, "--gpu-budget-gb"):
            budget_gb = compute_gpu_budget_gb(free_gib)
            injected.extend(["--gpu-budget-gb", f"{budget_gb:.1f}"])

        if free_gib <= VRAM_LOW_MEMORY_MAX_GIB and not _has_option(
            subcmd_args, "--low-memory-option", "--very-low-memory-option"
        ):
            injected.append("--low-memory-option")

    return injected


def resolve_recovar_command(recovar_args: Sequence[str], python_exe: str | None = None) -> list[str]:
    """Build the argv list to invoke the RECOVAR CLI inside the current env."""
    py = python_exe or sys.executable
    recovar_script = Path(py).resolve().parent / "recovar"
    if recovar_script.is_file() and os.access(recovar_script, os.X_OK):
        return [str(recovar_script), *recovar_args]
    return [py, "-m", "recovar.command_line", *recovar_args]


def plan_nvme_scratch(
    subcommand: str | None,
    subcmd_args: Sequence[str],
    *,
    no_nvme_scratch: bool,
    ephemeral_scratch: bool,
    scratch_base: str | Path | None = None,
    uid: int | None = None,
    pid: int | None = None,
) -> ScratchPlan:
    """Decide whether to stage ``<outdir>/downsampled`` on local NVMe ``/tmp``."""
    if subcommand not in ("pipeline", "pipeline_with_outliers"):
        return ScratchPlan(enabled=False, reason="non-pipeline subcommand")
    if no_nvme_scratch:
        return ScratchPlan(enabled=False, reason="disabled via --no-nvme-scratch")
    if _has_option(subcmd_args, "--no-downsample"):
        return ScratchPlan(enabled=False, reason="skipped (--no-downsample set)")

    outdir = parse_outdir_arg(subcmd_args)
    if outdir is None:
        return ScratchPlan(enabled=False, reason="no -o/--outdir specified")

    target_downsampled = outdir / "downsampled"
    if os.path.lexists(target_downsampled) and not (target_downsampled.is_symlink() and not target_downsampled.exists()):
        return ScratchPlan(
            enabled=False,
            reason=f"skipped ({target_downsampled} already exists)",
            outdir=outdir,
            target_downsampled=target_downsampled,
        )

    if scratch_base is not None:
        base = Path(scratch_base)
    else:
        base = Path(
            os.environ.get("RECOVAR_SCRATCH_BASE")
            or os.environ.get("SLURM_TMPDIR")
            or os.environ.get("TMPDIR")
            or "/tmp"
        )
    try:
        free_bytes = shutil.disk_usage(str(base)).free
        if free_bytes < 1024 * 1024 * 1024:
            return ScratchPlan(
                enabled=False,
                reason=f"skipped (<1 GiB free on {base})",
                outdir=outdir,
                target_downsampled=target_downsampled,
            )
    except OSError:
        pass
    eff_uid = os.getuid() if uid is None else uid
    eff_pid = os.getpid() if pid is None else pid
    scratch_root = base / f"recovar_scratch_{eff_uid}_{eff_pid}"
    scratch_downsampled = scratch_root / "downsampled"

    mode_desc = "ephemeral, no persist" if ephemeral_scratch else "persist-on-exit"
    return ScratchPlan(
        enabled=True,
        reason=f"enabled ({mode_desc})",
        outdir=outdir,
        target_downsampled=target_downsampled,
        scratch_root=scratch_root,
        scratch_downsampled=scratch_downsampled,
        ephemeral=ephemeral_scratch,
    )


def build_execution_plan(
    raw_argv: Sequence[str],
    *,
    base_env: Mapping[str, str] | None = None,
    env_prefix: Path | None = None,
    gpu_info_override: GpuVramInfo | None | object = ...,
    python_exe: str | None = None,
    scratch_base: str | Path | None = None,
) -> ExecutionPlan:
    """Compute the complete execution plan without mutating disk or spawning processes."""
    recovar_args, dry_run, no_nvme_scratch, ephemeral_scratch = strip_launcher_flags(raw_argv)
    env = build_environment(base_env=base_env, env_prefix=env_prefix)

    is_empty = len(recovar_args) == 0
    has_help = _has_help_flag(recovar_args)
    subcommand = None if is_empty or recovar_args[0].startswith("-") else recovar_args[0]

    if is_empty or has_help or subcommand is None:
        return ExecutionPlan(
            subcommand=subcommand,
            is_help_or_empty=True,
            dry_run=dry_run,
            gpu_info=None,
            env=env,
            injected_flags=[],
            final_recovar_args=list(recovar_args),
            command=resolve_recovar_command(recovar_args, python_exe=python_exe),
            scratch=ScratchPlan(enabled=False, reason="help/passthrough invocation"),
        )

    subcmd_args = recovar_args[1:]
    if gpu_info_override is ...:
        gpu_info = query_visible_gpu_vram(env)
    else:
        gpu_info = gpu_info_override  # type: ignore[assignment]

    injected = compute_injected_flags(subcommand, subcmd_args, gpu_info)
    final_recovar_args = [subcommand, *injected, *subcmd_args]
    command = resolve_recovar_command(final_recovar_args, python_exe=python_exe)
    scratch = plan_nvme_scratch(
        subcommand,
        subcmd_args,
        no_nvme_scratch=no_nvme_scratch,
        ephemeral_scratch=ephemeral_scratch,
        scratch_base=scratch_base,
    )

    return ExecutionPlan(
        subcommand=subcommand,
        is_help_or_empty=False,
        dry_run=dry_run,
        gpu_info=gpu_info,
        env=env,
        injected_flags=injected,
        final_recovar_args=final_recovar_args,
        command=command,
        scratch=scratch,
    )


def format_dry_run_report(plan: ExecutionPlan) -> str:
    """Format a clear human- and test-readable dry-run report."""
    lines = ["[relion_recovar --neon-dry-run]"]
    lines.append(f"  subcommand                  : {plan.subcommand or '<none>'}")
    lines.append(f"  passthrough_help_or_empty   : {plan.is_help_or_empty}")

    cvd = plan.env.get("CUDA_VISIBLE_DEVICES", "<unset>")
    lines.append(f"  CUDA_VISIBLE_DEVICES        : {cvd!r}")
    if plan.is_help_or_empty:
        lines.append("  visible_gpu                 : skipped (help/passthrough)")
    elif plan.gpu_info is not None:
        lines.append(
            f"  visible_gpu                 : index={plan.gpu_info.index} uuid={plan.gpu_info.uuid} "
            f"free={plan.gpu_info.free_gib:.2f} GiB total={plan.gpu_info.total_gib:.2f} GiB"
        )
    else:
        lines.append("  visible_gpu                 : none (CPU-only or nvidia-smi unavailable)")

    lines.append(f"  XLA_PYTHON_CLIENT_PREALLOCATE: {plan.env.get('XLA_PYTHON_CLIENT_PREALLOCATE', '<unset>')}")
    lines.append(f"  XLA_PYTHON_CLIENT_ALLOCATOR : {plan.env.get('XLA_PYTHON_CLIENT_ALLOCATOR', '<unset>')}")
    lines.append(f"  RECOVAR_CUDA_LIB            : {plan.env.get('RECOVAR_CUDA_LIB', '<unset>')}")
    lines.append(f"  MPLBACKEND                  : {plan.env.get('MPLBACKEND', '<unset>')}")
    lines.append(f"  injected_flags              : {shlex.join(plan.injected_flags) if plan.injected_flags else '<none>'}")

    if plan.scratch.enabled:
        lines.append(
            f"  nvme_scratch                : {plan.scratch.reason} "
            f"({plan.scratch.target_downsampled} -> {plan.scratch.scratch_downsampled})"
        )
    else:
        lines.append(f"  nvme_scratch                : {plan.scratch.reason}")

    lines.append(f"  command                     : {shlex.join(plan.command)}")
    return "\n".join(lines)


def _persist_and_cleanup_scratch(
    scratch: ScratchPlan,
    *,
    returncode: int,
    staging_created: bool,
) -> bool:
    """Persist NVMe-staged ``downsampled/`` back to ``<outdir>/downsampled`` and delete scratch.

    Returns True if persistence succeeded (or was not needed), False if an error
    occurred while persisting files back to ``outdir``.
    """
    persist_ok = True
    target_ds = scratch.target_downsampled
    scratch_root = scratch.scratch_root
    scratch_ds = scratch.scratch_downsampled
    outdir = scratch.outdir

    try:
        if staging_created and target_ds is not None and scratch_ds is not None and outdir is not None:
            is_our_symlink = target_ds.is_symlink() and os.readlink(target_ds) == str(scratch_ds)
            output_entries = (
                [p for p in scratch_ds.iterdir() if p.name != ".lock"] if scratch_ds.is_dir() else []
            )
            has_outputs = len(output_entries) > 0
            complete_downsample = (
                scratch_ds.is_dir()
                and any(scratch_ds.glob("*.star"))
                and any(scratch_ds.glob("*.mrcs"))
            )
            should_persist = (
                not scratch.ephemeral
                and is_our_symlink
                and has_outputs
                and (returncode == 0 or complete_downsample)
            )

            if should_persist:
                tmp_persist = outdir / f"downsampled.tmp_{os.getpid()}"
                try:
                    if tmp_persist.exists():
                        shutil.rmtree(tmp_persist)
                    shutil.copytree(
                        scratch_ds,
                        tmp_persist,
                        ignore=shutil.ignore_patterns(".lock"),
                    )
                    os.unlink(target_ds)
                    os.rename(tmp_persist, target_ds)
                except OSError as exc:
                    persist_ok = False
                    print(
                        f"[relion_recovar] ERROR: Failed to persist downsampled/ from {scratch_ds} "
                        f"to {target_ds}: {exc}",
                        file=sys.stderr,
                    )
                    if tmp_persist.exists():
                        shutil.rmtree(tmp_persist, ignore_errors=True)
                    if target_ds.is_symlink() and os.readlink(target_ds) == str(scratch_ds):
                        try:
                            os.unlink(target_ds)
                        except OSError:
                            pass
            elif is_our_symlink:
                try:
                    os.unlink(target_ds)
                except OSError:
                    pass
    finally:
        if staging_created and scratch_root is not None and scratch_root.exists():
            shutil.rmtree(scratch_root, ignore_errors=True)

    return persist_ok


def execute_plan(plan: ExecutionPlan) -> int:
    """Execute the resolved RECOVAR plan with optional NVMe scratch staging."""
    if plan.dry_run:
        print(format_dry_run_report(plan))
        return 0

    if not plan.scratch.enabled:
        os.execvpe(plan.command[0], plan.command, plan.env)
        return 127  # pragma: no cover

    scratch = plan.scratch
    assert scratch.outdir is not None
    assert scratch.target_downsampled is not None
    assert scratch.scratch_root is not None
    assert scratch.scratch_downsampled is not None

    staging_created = False
    created_scratch_root: Path | None = None
    returncode = 1
    proc: subprocess.Popen[bytes] | None = None

    def _forward_signal(signum: int, _frame: object) -> None:
        if proc is not None and proc.poll() is None:
            try:
                proc.send_signal(signum)
            except OSError:
                pass

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)

    try:
        try:
            scratch.outdir.mkdir(parents=True, exist_ok=True)
            if scratch.target_downsampled.is_symlink() and not scratch.target_downsampled.exists():
                print(
                    f"[relion_recovar] WARNING: Removing stale dangling symlink {scratch.target_downsampled} "
                    f"from an interrupted previous run.",
                    file=sys.stderr,
                )
                os.unlink(scratch.target_downsampled)
            if not os.path.lexists(scratch.target_downsampled):
                scratch_parent = scratch.scratch_root.parent
                scratch_parent.mkdir(parents=True, exist_ok=True)
                unique_root = Path(
                    tempfile.mkdtemp(
                        prefix=f"recovar_scratch_{os.getuid()}_{os.getpid()}_",
                        dir=str(scratch_parent),
                    )
                )
                created_scratch_root = unique_root
                scratch = ScratchPlan(
                    enabled=scratch.enabled,
                    reason=scratch.reason,
                    outdir=scratch.outdir,
                    target_downsampled=scratch.target_downsampled,
                    scratch_root=unique_root,
                    scratch_downsampled=unique_root / "downsampled",
                    ephemeral=scratch.ephemeral,
                )
                scratch.scratch_downsampled.mkdir(mode=0o700, parents=True, exist_ok=True)
                os.symlink(str(scratch.scratch_downsampled), str(scratch.target_downsampled))
                staging_created = True
        except OSError as exc:
            print(
                f"[relion_recovar] WARNING: Could not initialize NVMe scratch staging at "
                f"{scratch.scratch_root} ({exc}); continuing directly in {scratch.outdir}.",
                file=sys.stderr,
            )
            if created_scratch_root is not None and created_scratch_root.exists():
                shutil.rmtree(created_scratch_root, ignore_errors=True)

        signal.signal(signal.SIGTERM, _forward_signal)
        signal.signal(signal.SIGINT, _forward_signal)

        proc = subprocess.Popen(plan.command, env=plan.env)
        while True:
            try:
                raw_rc = proc.wait()
                break
            except KeyboardInterrupt:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
        returncode = (128 + (-raw_rc)) if raw_rc < 0 else raw_rc
    finally:
        # Keep SIGTERM/SIGINT deferred until scratch copyback & cleanup completes
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            persist_ok = _persist_and_cleanup_scratch(
                scratch,
                returncode=returncode,
                staging_created=staging_created,
            )
            if not persist_ok and returncode == 0:
                returncode = 1
        finally:
            signal.signal(signal.SIGTERM, prev_sigterm)
            signal.signal(signal.SIGINT, prev_sigint)

    return returncode


def main(argv: Sequence[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    plan = build_execution_plan(args)
    return execute_plan(plan)


if __name__ == "__main__":
    sys.exit(main())
