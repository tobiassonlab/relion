# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Clean-room RELION-5 (# version 50001) STAR reader/writer and Bayesian Polishing metadata writer."""

from __future__ import annotations

import os
import shlex
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

STAR_VERSION_HEADER = "# version 50001"


@dataclass
class StarBlock:
    """Represents either a key-value list block or a loop_ table block in a RELION-5 STAR file."""

    name: str
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, str]] = field(default_factory=list)
    is_list: bool = False
    kv: dict[str, str] = field(default_factory=dict)

    def has_column(self, col: str) -> bool:
        c = normalize_label(col)
        return c in self.columns or c in self.kv

    def ensure_column(self, col: str, default: str = "0") -> None:
        c = normalize_label(col)
        if c not in self.columns:
            self.columns.append(c)
            for row in self.rows:
                row.setdefault(c, default)


def normalize_label(label: str) -> str:
    """Ensure RELION STAR column labels have a single leading underscore."""
    s = label.strip()
    return s if s.startswith("_") else f"_{s}"


def format_star_value(val: Any) -> str:
    """Format a scalar value cleanly for RELION STAR (C-locale, quoting spaces/empty strings)."""
    if val is None:
        return '""'
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, float):
        return f"{val:.6f}"
    s = str(val)
    if s == "":
        return '""'
    if any(ch.isspace() for ch in s) and not (
        (s.startswith('"') and s.endswith('"'))
        or (s.startswith("'") and s.endswith("'"))
        or (s.startswith("[") and s.endswith("]"))
    ):
        return f'"{s}"'
    return s


def _tokenize_star_line(line: str) -> list[str]:
    """Tokenize a STAR data line preserving quoted strings and bracketed arrays (e.g. Zernike)."""
    tokens: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n:
            break
        ch = line[i]
        if ch in ('"', "'"):
            quote = ch
            j = i + 1
            while j < n and line[j] != quote:
                j += 1
            tokens.append(line[i + 1 : j])
            i = j + 1 if j < n else n
        elif ch == "[":
            j = i + 1
            while j < n and line[j] != "]":
                j += 1
            tokens.append(line[i : min(j + 1, n)])
            i = j + 1 if j < n else n
        else:
            j = i
            while j < n and not line[j].isspace():
                j += 1
            tokens.append(line[i:j])
            i = j
    return tokens


def read_star_blocks(path: str | Path) -> dict[str, StarBlock]:
    """Read all data_ blocks from a RELION-3/4/5 STAR file (both list blocks and loop_ tables)."""
    blocks: dict[str, StarBlock] = {}
    current: StarBlock | None = None
    in_loop = False
    reading_cols = False

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith(";"):
                continue

            if line.startswith("data_"):
                name = line[5:]
                current = StarBlock(name=name)
                blocks[name] = current
                in_loop = False
                reading_cols = False
                continue

            if current is None:
                continue

            if line == "loop_":
                in_loop = True
                reading_cols = True
                current.is_list = False
                continue

            if line.startswith("_"):
                parts = _tokenize_star_line(line)
                col = normalize_label(parts[0])
                if in_loop and reading_cols:
                    current.columns.append(col)
                else:
                    # Key-value list block (e.g. data_general or data_job)
                    in_loop = False
                    reading_cols = False
                    current.is_list = True
                    val = parts[1] if len(parts) > 1 else ""
                    if col not in current.columns:
                        current.columns.append(col)
                    current.kv[col] = val
                continue

            if in_loop:
                reading_cols = False
                vals = _tokenize_star_line(line)
                if not current.columns:
                    continue
                row: dict[str, str] = {}
                for idx, col in enumerate(current.columns):
                    row[col] = vals[idx] if idx < len(vals) else ""
                current.rows.append(row)

    return blocks


def write_star_blocks(path: str | Path, blocks: Sequence[StarBlock], header: str = STAR_VERSION_HEADER) -> Path:
    """Atomically write a RELION-5 multi-block STAR file in C-locale formatting."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}")

    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n")
            for idx, blk in enumerate(blocks):
                if idx > 0:
                    fh.write("\n")
                fh.write(f"{header}\n\n")
                fh.write(f"data_{blk.name}\n\n")
                if blk.is_list:
                    cols = blk.columns if blk.columns else list(blk.kv.keys())
                    for c in cols:
                        col = normalize_label(c)
                        fh.write(f"{col:<36s} {format_star_value(blk.kv.get(col, ''))}\n")
                    fh.write("\n")
                else:
                    fh.write("loop_\n")
                    cols = [normalize_label(c) for c in blk.columns]
                    for i, col in enumerate(cols, start=1):
                        fh.write(f"{col} #{i}\n")
                    for row in blk.rows:
                        line_vals = [format_star_value(row.get(col, row.get(col.lstrip("_"), ""))) for col in cols]
                        fh.write(" ".join(line_vals) + "\n")
                    fh.write("\n")
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return dst


def get_primary_table(blocks: dict[str, StarBlock], preferred: Sequence[str]) -> StarBlock | None:
    """Return the first matching non-list block by preferred name, or the last non-optics block."""
    for name in preferred:
        if name in blocks and not blocks[name].is_list:
            return blocks[name]
    for name, blk in blocks.items():
        if name != "optics" and not blk.is_list:
            return blk
    return None


def make_default_optics_block(
    *,
    pixel_size: float,
    original_pixel_size: float | None = None,
    voltage: float = 300.0,
    cs: float = 2.7,
    amplitude_contrast: float = 0.1,
    optics_group: int = 1,
    optics_group_name: str = "opticsGroup1",
    image_size: int | None = None,
    micrograph_pixel_size: float | None = None,
    is_particles: bool = False,
    mtf_file: str | None = None,
) -> StarBlock:
    """Construct a compliant RELION-5 data_optics block."""
    orig_px = original_pixel_size if original_pixel_size is not None else pixel_size
    cols = [
        "_rlnOpticsGroupName",
        "_rlnOpticsGroup",
        "_rlnMicrographOriginalPixelSize",
        "_rlnVoltage",
        "_rlnSphericalAberration",
        "_rlnAmplitudeContrast",
    ]
    row: dict[str, str] = {
        "_rlnOpticsGroupName": optics_group_name,
        "_rlnOpticsGroup": str(optics_group),
        "_rlnMicrographOriginalPixelSize": f"{orig_px:.6f}",
        "_rlnVoltage": f"{voltage:.6f}",
        "_rlnSphericalAberration": f"{cs:.6f}",
        "_rlnAmplitudeContrast": f"{amplitude_contrast:.6f}",
    }
    if mtf_file:
        cols.append("_rlnMtfFileName")
        row["_rlnMtfFileName"] = mtf_file

    if is_particles:
        cols.extend(
            [
                "_rlnMicrographPixelSize",
                "_rlnImagePixelSize",
                "_rlnImageSize",
                "_rlnImageDimensionality",
                "_rlnCtfDataAreCtfPremultiplied",
            ]
        )
        row["_rlnMicrographPixelSize"] = f"{(micrograph_pixel_size if micrograph_pixel_size is not None else pixel_size):.6f}"
        row["_rlnImagePixelSize"] = f"{pixel_size:.6f}"
        row["_rlnImageSize"] = str(int(image_size or 0))
        row["_rlnImageDimensionality"] = "2"
        # Warp --flip_phases applies sign(CTF) only, NEVER full CTF premultiplication -> always 0
        row["_rlnCtfDataAreCtfPremultiplied"] = "0"
    else:
        cols.append("_rlnMicrographPixelSize")
        row["_rlnMicrographPixelSize"] = f"{(micrograph_pixel_size if micrograph_pixel_size is not None else pixel_size):.6f}"

    return StarBlock(name="optics", columns=cols, rows=[row], is_list=False)


def write_polishing_micrograph_star(
    dst_star: str | Path,
    *,
    width: int,
    height: int,
    n_frames: int,
    movie_name: str,
    gain_name: str = "",
    defect_name: str = "",
    binning: float = 1.0,
    original_pixel_size: float = 1.0,
    dose_rate: float = 1.0,
    pre_exposure: float = 0.0,
    voltage: float = 300.0,
    start_frame: int = 1,
    global_shifts_px: Sequence[tuple[float, float]] = (),
    eer_upsampling: int = 0,
    eer_grouping: int = 0,
) -> Path:
    """Write a per-micrograph metadata STAR matching src/micrograph_model.cpp::Micrograph::write().

    This guarantees 100% direct handoff into RELION Bayesian Polishing (relion_motion_refine)
    with zero manual editing.
    """
    gen_cols = [
        "_rlnImageSizeX",
        "_rlnImageSizeY",
        "_rlnImageSizeZ",
        "_rlnMicrographMovieName",
    ]
    gen_kv: dict[str, str] = {
        "_rlnImageSizeX": str(int(width)),
        "_rlnImageSizeY": str(int(height)),
        "_rlnImageSizeZ": str(int(n_frames)),
        "_rlnMicrographMovieName": movie_name,
    }
    if gain_name:
        gen_cols.append("_rlnMicrographGainName")
        gen_kv["_rlnMicrographGainName"] = gain_name
    if defect_name:
        gen_cols.append("_rlnMicrographDefectFile")
        gen_kv["_rlnMicrographDefectFile"] = defect_name

    gen_cols.extend(
        [
            "_rlnMicrographBinning",
            "_rlnMicrographOriginalPixelSize",
            "_rlnMicrographDoseRate",
            "_rlnMicrographPreExposure",
            "_rlnVoltage",
            "_rlnMicrographStartFrame",
        ]
    )
    gen_kv.update(
        {
            "_rlnMicrographBinning": f"{binning:.6f}",
            "_rlnMicrographOriginalPixelSize": f"{original_pixel_size:.6f}",
            "_rlnMicrographDoseRate": f"{dose_rate:.6f}",
            "_rlnMicrographPreExposure": f"{pre_exposure:.6f}",
            "_rlnVoltage": f"{voltage:.6f}",
            "_rlnMicrographStartFrame": str(int(start_frame)),
        }
    )

    if movie_name.lower().endswith(".eer"):
        if eer_upsampling > 0:
            gen_cols.append("_rlnMicrographEERUpsampling")
            gen_kv["_rlnMicrographEERUpsampling"] = str(int(eer_upsampling))
        if eer_grouping > 0:
            gen_cols.append("_rlnMicrographEERGrouping")
            gen_kv["_rlnMicrographEERGrouping"] = str(int(eer_grouping))

    # MOTION_MODEL_NULL = 0 (Polishing fits its own smooth trajectory starting from global_shift)
    gen_cols.append("_rlnMicrographMotionModelVersion")
    gen_kv["_rlnMicrographMotionModelVersion"] = "0"

    general_blk = StarBlock(name="general", columns=gen_cols, is_list=True, kv=gen_kv)

    # Frame shifts: 1-indexed, frame 1 (start_frame) zeroed in unbinned pixels
    shifts: list[tuple[float, float]] = list(global_shifts_px)
    if len(shifts) < n_frames:
        shifts.extend([(0.0, 0.0)] * (n_frames - len(shifts)))
    shifts = shifts[:n_frames]
    if shifts:
        ref_idx = max(0, min(n_frames - 1, start_frame - 1))
        rx, ry = shifts[ref_idx]
        shifts = [(sx - rx, sy - ry) for sx, sy in shifts]

    shift_rows = [
        {
            "_rlnMicrographFrameNumber": str(i + 1),
            "_rlnMicrographShiftX": f"{sx:.6f}",
            "_rlnMicrographShiftY": f"{sy:.6f}",
        }
        for i, (sx, sy) in enumerate(shifts)
    ]
    shift_blk = StarBlock(
        name="global_shift",
        columns=["_rlnMicrographFrameNumber", "_rlnMicrographShiftX", "_rlnMicrographShiftY"],
        rows=shift_rows,
        is_list=False,
    )
    hot_blk = StarBlock(
        name="hot_pixels",
        columns=["_rlnCoordinateX", "_rlnCoordinateY"],
        rows=[],
        is_list=False,
    )
    return write_star_blocks(dst_star, [general_blk, shift_blk, hot_blk])


def write_output_nodes_star(out_dir: str | Path, nodes: Sequence[tuple[str, str]]) -> Path:
    """Write RELION_OUTPUT_NODES.star inside a RELION job directory."""
    rows = [{"_rlnPipeLineNodeName": name, "_rlnPipeLineNodeTypeLabel": label} for name, label in nodes]
    blk = StarBlock(
        name="output_nodes",
        columns=["_rlnPipeLineNodeName", "_rlnPipeLineNodeTypeLabel"],
        rows=rows,
        is_list=False,
    )
    return write_star_blocks(Path(out_dir) / "RELION_OUTPUT_NODES.star", [blk])


def write_job_exit_marker(
    pipeline_control_dir: str | Path | None,
    success: bool,
    *,
    aborted: bool = False,
) -> None:
    """Write RELION_JOB_EXIT_{SUCCESS,FAILURE,ABORTED} into --pipeline_control dir."""
    if not pipeline_control_dir:
        return
    d = Path(pipeline_control_dir)
    d.mkdir(parents=True, exist_ok=True)
    ok_file = d / "RELION_JOB_EXIT_SUCCESS"
    fail_file = d / "RELION_JOB_EXIT_FAILURE"
    abort_file = d / "RELION_JOB_EXIT_ABORTED"
    for f in (ok_file, fail_file, abort_file):
        if f.exists():
            try:
                f.unlink()
            except OSError:
                pass
    if aborted:
        abort_file.touch()
    elif success:
        ok_file.touch()
    else:
        fail_file.touch()


def relion_project_relpath(target: str | Path, project_root: str | Path | None = None) -> str:
    """Return a clean POSIX path relative to the RELION project root (cwd by default)."""
    base = Path(project_root).resolve() if project_root else Path.cwd().resolve()
    t = Path(target)
    if not t.is_absolute():
        return t.as_posix()
    try:
        return t.resolve().relative_to(base).as_posix()
    except ValueError:
        return os.path.relpath(str(t), str(base)).replace(os.sep, "/")


def strip_job_prefix(mic_name: str) -> str:
    """Match RELION's decomposePipelineFileName() suffix convention (strips JobType/jobXXX/)."""
    p = mic_name.replace("\\", "/")
    parts = p.split("/")
    if len(parts) >= 3 and parts[1].startswith("job"):
        return "/".join(parts[2:])
    return p


def movie_stem(path_str: str) -> str:
    """Canonical movie/micrograph stem (strips directory and extension)."""
    return Path(path_str).stem
