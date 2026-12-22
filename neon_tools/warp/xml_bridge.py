# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Warp v2 .settings / <stem>.xml bridge and WarpWorker2 JSON TaskItem serializer."""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass
class CubicGridData:
    """Warp CubicGrid parsed from XML (Dimensions X, Y, Z + flat node values)."""

    nx: int = 1
    ny: int = 1
    nz: int = 1
    values: list[float] = field(default_factory=lambda: [0.0])

    def evaluate(self, u: float, v: float, w: float = 0.5) -> float:
        """Trilinear interpolation over normalized coordinates (u, v, w) in [0, 1]."""
        if not self.values:
            return 0.0
        if len(self.values) == 1 or (self.nx <= 1 and self.ny <= 1 and self.nz <= 1):
            return float(self.values[0])

        u = min(1.0, max(0.0, float(u)))
        v = min(1.0, max(0.0, float(v)))
        w = min(1.0, max(0.0, float(w)))

        fx = u * max(0, self.nx - 1)
        fy = v * max(0, self.ny - 1)
        fz = w * max(0, self.nz - 1)

        x0 = int(math.floor(fx))
        y0 = int(math.floor(fy))
        z0 = int(math.floor(fz))
        x1 = min(self.nx - 1, x0 + 1)
        y1 = min(self.ny - 1, y0 + 1)
        z1 = min(self.nz - 1, z0 + 1)

        tx = fx - x0
        ty = fy - y0
        tz = fz - z0

        def _at(ix: int, iy: int, iz: int) -> float:
            idx = (iz * self.ny + iy) * self.nx + ix
            if 0 <= idx < len(self.values):
                return float(self.values[idx])
            return float(self.values[0])

        c000 = _at(x0, y0, z0)
        c100 = _at(x1, y0, z0)
        c010 = _at(x0, y1, z0)
        c110 = _at(x1, y1, z0)
        c001 = _at(x0, y0, z1)
        c101 = _at(x1, y0, z1)
        c011 = _at(x0, y1, z1)
        c111 = _at(x1, y1, z1)

        c00 = c000 * (1.0 - tx) + c100 * tx
        c10 = c010 * (1.0 - tx) + c110 * tx
        c01 = c001 * (1.0 - tx) + c101 * tx
        c11 = c011 * (1.0 - tx) + c111 * tx

        c0 = c00 * (1.0 - ty) + c10 * ty
        c1 = c01 * (1.0 - ty) + c11 * ty
        return c0 * (1.0 - tz) + c1 * tz


@dataclass
class WarpMovieMeta:
    """Parsed metadata from a Warp per-movie <stem>.xml file."""

    xml_path: Path
    stem: str
    data_path: str = ""
    defocus_um: float = 0.0
    defocus_delta_um: float = 0.0
    defocus_angle_deg: float = 0.0
    phase_shift_pi: float = 0.0
    voltage_kv: float = 300.0
    cs_mm: float = 2.7
    amplitude_contrast: float = 0.07
    pixel_size_angst: float = 1.0
    ctf_resolution_angst: float = 999.0
    ctf_fom: float = 0.0
    mean_frame_movement_angst: float = 0.0
    mask_percentage: float = -1.0
    masked_ctf_applied: bool = False
    unselect_manual: bool = False
    grid_ctf_defocus: CubicGridData = field(default_factory=CubicGridData)
    grid_ctf_phase: CubicGridData = field(default_factory=CubicGridData)
    grid_movement_x: CubicGridData = field(default_factory=CubicGridData)
    grid_movement_y: CubicGridData = field(default_factory=CubicGridData)
    pyramid_shift_x: list[CubicGridData] = field(default_factory=list)
    pyramid_shift_y: list[CubicGridData] = field(default_factory=list)

    @property
    def defocus_u_angst(self) -> float:
        return (self.defocus_um + 0.5 * self.defocus_delta_um) * 1e4

    @property
    def defocus_v_angst(self) -> float:
        return (self.defocus_um - 0.5 * self.defocus_delta_um) * 1e4

    def local_defocus_uv_angst(self, u: float, v: float) -> tuple[float, float]:
        """Evaluate spatially varying local (DefocusU, DefocusV) in Angstrom at normalized (u, v)."""
        if len(self.grid_ctf_defocus.values) > 1 or self.grid_ctf_defocus.values[0] != 0.0:
            local_z = self.grid_ctf_defocus.evaluate(u, v, 0.5)
        else:
            local_z = self.defocus_um
        half_delta = 0.5 * self.defocus_delta_um
        return (local_z + half_delta) * 1e4, (local_z - half_delta) * 1e4

    def global_shifts_unbinned_px(
        self,
        n_frames: int,
        original_pixel_size: float,
        start_frame: int = 1,
    ) -> list[tuple[float, float]]:
        """Extract per-frame global (X, Y) shifts in unbinned pixels for RELION Bayesian Polishing.

        Warp stores physical Angstrom shifts across normalized frame coordinate w in [0, 1].
        RELION global_shift uses unbinned pixels zeroed at start_frame (1-indexed).
        """
        if n_frames <= 0 or original_pixel_size <= 0:
            return []

        gx_list = self.pyramid_shift_x if self.pyramid_shift_x else [self.grid_movement_x]
        gy_list = self.pyramid_shift_y if self.pyramid_shift_y else [self.grid_movement_y]

        shifts: list[tuple[float, float]] = []
        denom = float(max(1, n_frames - 1))
        for z in range(n_frames):
            w = z / denom
            sx_a = sum(g.evaluate(0.5, 0.5, w) for g in gx_list)
            sy_a = sum(g.evaluate(0.5, 0.5, w) for g in gy_list)
            shifts.append((sx_a / original_pixel_size, sy_a / original_pixel_size))

        ref_idx = max(0, min(n_frames - 1, start_frame - 1))
        rx, ry = shifts[ref_idx]
        return [(sx - rx, sy - ry) for sx, sy in shifts]

    def motion_summary_angst(self, n_frames: int = 40) -> tuple[float, float, float]:
        """Return (total_motion_A, early_motion_A, late_motion_A) from movement grid."""
        gx_list = self.pyramid_shift_x if self.pyramid_shift_x else [self.grid_movement_x]
        gy_list = self.pyramid_shift_y if self.pyramid_shift_y else [self.grid_movement_y]
        if n_frames < 2:
            return (0.0, 0.0, 0.0)
        pts = []
        denom = float(max(1, n_frames - 1))
        for z in range(n_frames):
            w = z / denom
            pts.append(
                (
                    sum(g.evaluate(0.5, 0.5, w) for g in gx_list),
                    sum(g.evaluate(0.5, 0.5, w) for g in gy_list),
                )
            )
        total = 0.0
        early = 0.0
        late = 0.0
        early_cut = max(1, min(4, n_frames // 4))
        for i in range(1, n_frames):
            d = math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
            total += d
            if i <= early_cut:
                early += d
            else:
                late += d
        if total == 0.0 and self.mean_frame_movement_angst > 0.0:
            total = self.mean_frame_movement_angst * max(1, n_frames - 1)
            early = total * 0.35
            late = total - early
        return (total, early, late)


def _float_attr(elem: ET.Element, name: str, default: float = 0.0) -> float:
    raw = elem.attrib.get(name)
    if raw is None or raw == "":
        return default
    try:
        v = float(raw.replace(",", "."))
        return v if math.isfinite(v) else default
    except ValueError:
        return default


def _parse_cubic_grid(elem: ET.Element | None) -> CubicGridData:
    if elem is None:
        return CubicGridData()
    nx = int(elem.attrib.get("Width", elem.attrib.get("X", "1")) or 1)
    ny = int(elem.attrib.get("Height", elem.attrib.get("Y", "1")) or 1)
    nz = int(elem.attrib.get("Depth", elem.attrib.get("Z", "1")) or 1)
    nodes: list[tuple[int, int, int, float]] = []
    flat: list[float] = []
    for child in elem.findall("Node"):
        val = _float_attr(child, "Value", 0.0)
        if "X" in child.attrib and "Y" in child.attrib and "Z" in child.attrib:
            nodes.append((int(child.attrib["X"]), int(child.attrib["Y"]), int(child.attrib["Z"]), val))
        else:
            flat.append(val)
    if nodes:
        arr = [0.0] * max(1, nx * ny * nz)
        for ix, iy, iz, val in nodes:
            idx = (iz * ny + iy) * nx + ix
            if 0 <= idx < len(arr):
                arr[idx] = val
        return CubicGridData(nx=nx, ny=ny, nz=nz, values=arr)
    if flat:
        return CubicGridData(nx=nx, ny=ny, nz=nz, values=flat)
    return CubicGridData(nx=1, ny=1, nz=1, values=[0.0])


def read_warp_movie_xml(xml_path: str | Path) -> WarpMovieMeta:
    """Parse a Warp v2 <stem>.xml metadata file."""
    path = Path(xml_path)
    tree = ET.parse(path)
    root = tree.getroot()

    meta = WarpMovieMeta(
        xml_path=path,
        stem=path.stem,
        data_path=root.attrib.get("DataPath", ""),
        ctf_resolution_angst=_float_attr(root, "CTFResolutionEstimate", 999.0),
        mean_frame_movement_angst=_float_attr(root, "MeanFrameMovement", 0.0),
        mask_percentage=_float_attr(root, "MaskPercentage", -1.0),
        masked_ctf_applied=root.attrib.get("MaskedCTFApplied", "").lower() == "true",
        unselect_manual=root.attrib.get("UnselectManual", "").lower() == "true",
    )

    ctf_elem = root.find("CTF")
    if ctf_elem is not None:
        params = {p.attrib.get("Name", ""): p.attrib.get("Value", "") for p in ctf_elem.findall("Param")}
        meta.pixel_size_angst = _float_attr_str(params.get("PixelSize"), 1.0)
        meta.cs_mm = _float_attr_str(params.get("Cs"), 2.7)
        meta.voltage_kv = _float_attr_str(params.get("Voltage"), 300.0)
        meta.amplitude_contrast = _float_attr_str(params.get("Amplitude"), 0.07)
        meta.defocus_um = _float_attr_str(params.get("Defocus"), 0.0)
        meta.defocus_delta_um = _float_attr_str(params.get("DefocusDelta"), 0.0)
        meta.defocus_angle_deg = _float_attr_str(params.get("DefocusAngle"), 0.0)
        meta.phase_shift_pi = _float_attr_str(params.get("PhaseShift"), 0.0)

    # CTF correlation / FOM (Warp stores CTFSignal or PS1D correlation)
    ctf_sig = _float_attr(root, "CTFSignal", float("nan"))
    if math.isfinite(ctf_sig):
        meta.ctf_fom = ctf_sig
    elif meta.ctf_resolution_angst > 0 and meta.ctf_resolution_angst < 900:
        meta.ctf_fom = max(0.0, min(1.0, 1.0 / max(1.0, meta.ctf_resolution_angst / 3.0)))

    meta.grid_ctf_defocus = _parse_cubic_grid(root.find("GridCTF"))
    meta.grid_ctf_phase = _parse_cubic_grid(root.find("GridCTFPhase"))
    meta.grid_movement_x = _parse_cubic_grid(root.find("GridMovementX"))
    meta.grid_movement_y = _parse_cubic_grid(root.find("GridMovementY"))

    for px_elem in root.findall("PyramidShiftX"):
        meta.pyramid_shift_x.append(_parse_cubic_grid(px_elem))
    for py_elem in root.findall("PyramidShiftY"):
        meta.pyramid_shift_y.append(_parse_cubic_grid(py_elem))

    return meta


def _float_attr_str(raw: str | None, default: float) -> float:
    if raw is None or raw == "":
        return default
    try:
        v = float(raw.replace(",", "."))
        return v if math.isfinite(v) else default
    except ValueError:
        return default


def write_minimal_warp_movie_xml(
    xml_path: str | Path,
    *,
    pixel_size: float,
    voltage_kv: float = 300.0,
    cs_mm: float = 2.7,
    amplitude_contrast: float = 0.07,
    defocus_um: float = 1.5,
    defocus_delta_um: float = 0.0,
    defocus_angle_deg: float = 0.0,
    ctf_resolution_angst: float = 5.0,
    mask_percentage: float = -1.0,
) -> Path:
    """Create a minimal valid Warp <stem>.xml so BoxNet3 --input_norawdata runs on RELION micrographs."""
    path = Path(xml_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element(
        "Movie",
        {
            "CTFResolutionEstimate": f"{ctf_resolution_angst:.4f}",
            "MeanFrameMovement": "0",
            "MaskPercentage": f"{mask_percentage:.2f}",
        },
    )
    ctf = ET.SubElement(root, "CTF")
    for name, val in (
        ("PixelSize", f"{pixel_size:.6f}"),
        ("Cs", f"{cs_mm:.4f}"),
        ("Cc", "2.7"),
        ("Voltage", f"{voltage_kv:.1f}"),
        ("Amplitude", f"{amplitude_contrast:.4f}"),
        ("Defocus", f"{defocus_um:.6f}"),
        ("DefocusDelta", f"{defocus_delta_um:.6f}"),
        ("DefocusAngle", f"{defocus_angle_deg:.4f}"),
        ("PhaseShift", "0"),
        ("Bfactor", "0"),
        ("Scale", "1"),
    ):
        ET.SubElement(ctf, "Param", {"Name": name, "Value": val})

    grid = ET.SubElement(root, "GridCTF", {"Width": "1", "Height": "1", "Depth": "1"})
    ET.SubElement(grid, "Node", {"X": "0", "Y": "0", "Z": "0", "Value": f"{defocus_um:.6f}"})

    tree = ET.ElementTree(root)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tree.write(tmp, encoding="utf-8", xml_declaration=True)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


def update_warp_xml_ctf(
    xml_path: str | Path,
    *,
    defocus_u_angst: float,
    defocus_v_angst: float,
    defocus_angle_deg: float,
    ctf_resolution_angst: float,
    phase_shift_deg: float = 0.0,
    masked_ctf_applied: bool = True,
) -> None:
    """Update CTF parameters inside an existing Warp <stem>.xml (e.g. after masked CTF estimation)."""
    path = Path(xml_path)
    tree = ET.parse(path)
    root = tree.getroot()

    defocus_um = 0.5 * (defocus_u_angst + defocus_v_angst) * 1e-4
    delta_um = (defocus_u_angst - defocus_v_angst) * 1e-4

    root.attrib["CTFResolutionEstimate"] = f"{ctf_resolution_angst:.4f}"
    root.attrib["MaskedCTFApplied"] = "True" if masked_ctf_applied else "False"

    ctf_elem = root.find("CTF")
    if ctf_elem is None:
        ctf_elem = ET.SubElement(root, "CTF")
    param_map = {p.attrib.get("Name", ""): p for p in ctf_elem.findall("Param")}
    updates = {
        "Defocus": f"{defocus_um:.6f}",
        "DefocusDelta": f"{delta_um:.6f}",
        "DefocusAngle": f"{defocus_angle_deg:.4f}",
        "PhaseShift": f"{phase_shift_deg / 180.0:.6f}",
    }
    for k, v in updates.items():
        if k in param_map:
            param_map[k].attrib["Value"] = v
        else:
            ET.SubElement(ctf_elem, "Param", {"Name": k, "Value": v})

    # Shift spatial GridCTFDefocus mean to match the masked defocus while preserving tilt gradient
    grid_elem = root.find("GridCTF")
    if grid_elem is not None:
        nodes = grid_elem.findall("Node")
        if nodes:
            old_vals = [_float_attr(n, "Value", defocus_um) for n in nodes]
            old_mean = float(np.mean(old_vals))
            shift = defocus_um - old_mean
            for n, ov in zip(nodes, old_vals):
                n.attrib["Value"] = f"{ov + shift:.6f}"
    else:
        grid = ET.SubElement(root, "GridCTF", {"Width": "1", "Height": "1", "Depth": "1"})
        ET.SubElement(grid, "Node", {"X": "0", "Y": "0", "Z": "0", "Value": f"{defocus_um:.6f}"})

    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tree.write(tmp, encoding="utf-8", xml_declaration=True)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def write_warp_settings_xml(
    settings_path: str | Path,
    *,
    data_folder: str,
    processing_folder: str,
    extension: str,
    pixel_size: float,
    bin_times: float = 0.0,
    exposure_per_frame: float = 1.0,
    gain_path: str = "",
    defects_path: str = "",
    gain_flip_x: bool = False,
    gain_flip_y: bool = False,
    gain_transpose: bool = False,
    eer_ngroups: int = 40,
) -> Path:
    """Write a Warp v2 .settings XML cleanly without requiring a subprocess call when desired."""
    path = Path(settings_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element("Settings")
    imp = ET.SubElement(root, "Import")
    for name, val in (
        ("DataFolder", data_folder),
        ("ProcessingFolder", processing_folder),
        ("Extension", extension),
        ("PixelSize", f"{pixel_size:.6f}"),
        ("BinTimes", f"{bin_times:.6f}"),
        ("DosePerAngstromFrame", f"{exposure_per_frame:.6f}"),
        ("GainPath", gain_path),
        ("CorrectGain", "True" if gain_path else "False"),
        ("GainFlipX", "True" if gain_flip_x else "False"),
        ("GainFlipY", "True" if gain_flip_y else "False"),
        ("GainTranspose", "True" if gain_transpose else "False"),
        ("DefectsPath", defects_path),
        ("CorrectDefects", "True" if defects_path else "False"),
        ("EERGroupFrames", str(-abs(int(eer_ngroups)))),
    ):
        ET.SubElement(imp, "Param", {"Name": name, "Value": val})
    tree = ET.ElementTree(root)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        tree.write(tmp, encoding="utf-8", xml_declaration=True)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


# ---------------------------------------------------------------------------
# WarpWorker2 JSON TaskItem builder (matches WarpLib/Workers/Queue/TaskItem.cs
# and WarpLib/Tools/NamedSerializableObject.cs interleaved type/value arrays)
# ---------------------------------------------------------------------------

_TYPE_STR = "System.String, System.Private.CoreLib"
_TYPE_INT = "System.Int32, System.Private.CoreLib"
_TYPE_BOOL = "System.Boolean, System.Private.CoreLib"
_TYPE_FLOAT = "System.Single, System.Private.CoreLib"
_TYPE_DOUBLE = "System.Double, System.Private.CoreLib"
_TYPE_DECIMAL = "System.Decimal, System.Private.CoreLib"


def make_named_command(name: str, typed_args: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    """Serialize a NamedSerializableObject matching Warp's NamedSerializableObjectConverter."""
    content: list[Any] = []
    for type_name, val in typed_args:
        content.append(type_name)
        content.append(val)
    return {"Name": name, "Content": content}


def build_worker2_task_item(
    *,
    task_id: str,
    stage: str = "preprocess",
    init_commands: Sequence[dict[str, Any]] = (),
    main_commands: Sequence[dict[str, Any]] = (),
    requires_gpu: bool = True,
) -> dict[str, Any]:
    """Build a WarpWorker2 Queue TaskItem JSON dict with SHA-256 InitFingerprint."""
    init_list = list(init_commands)
    init_json = json.dumps(init_list, indent=2)
    fingerprint = hashlib.sha256(init_json.encode("utf-8")).hexdigest().upper()
    return {
        "TaskId": task_id,
        "Stage": stage,
        "RequiresGpu": requires_gpu,
        "Init": init_list,
        "Main": list(main_commands),
        "InitFingerprint": fingerprint,
        "MaxRuntimeSeconds": 0,
        "RetryCount": 0,
        "CreatedAt": "",
        "Priority": False,
        "Exclusive": False,
        "CompletedCommands": 0,
    }


def worker_cmd_load_gain_ref(
    gain_path: str,
    flip_x: bool = False,
    flip_y: bool = False,
    transpose: bool = False,
    defects_path: str = "",
) -> dict[str, Any]:
    return make_named_command(
        "LoadGainRef",
        [
            (_TYPE_STR, gain_path or ""),
            (_TYPE_BOOL, bool(flip_x)),
            (_TYPE_BOOL, bool(flip_y)),
            (_TYPE_BOOL, bool(transpose)),
            (_TYPE_STR, defects_path or ""),
        ],
    )


def worker_cmd_load_stack(data_path: str, scale_factor: float, eer_group_frames: int) -> dict[str, Any]:
    return make_named_command(
        "LoadStack",
        [
            (_TYPE_STR, data_path),
            (_TYPE_DECIMAL, round(float(scale_factor), 8)),
            (_TYPE_INT, int(eer_group_frames)),
        ],
    )


def worker_cmd_load_boxnet(model_path: str, patch_size: int = 512, batch_size: int = 1) -> dict[str, Any]:
    return make_named_command(
        "LoadBoxNet",
        [
            (_TYPE_STR, model_path),
            (_TYPE_INT, int(patch_size)),
            (_TYPE_INT, int(batch_size)),
        ],
    )


def worker_cmd_wait_async() -> dict[str, Any]:
    return make_named_command("WaitAsyncTasks", [])


def worker_cmd_gc_collect() -> dict[str, Any]:
    return make_named_command("GcCollect", [])
