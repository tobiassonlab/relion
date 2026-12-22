# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Dual BoxNet3 + BoxNet2 picking, multi-setting sweeps, universal contaminant mask filtering,
and soft-feathered micrograph contaminant masking for Warp CTF & CTFFIND."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .boxnet2_runner import (
    BOXNET2_TARGET_ANGPIX,
    BoxNet2Session,
    PickPreset,
    infer_micrograph_boxnet2,
)
from .env_probe import _sanitized_env, choose_safe_perdevice, probe_warp_environment
from .perf_io import ProgressReporter, TelemetryTracker, check_job_aborted, local_task_dir, run_subprocess_checked
from .reporting import write_picking_sweep_pdf
from .star_io import (
    StarBlock,
    get_primary_table,
    make_default_optics_block,
    movie_stem,
    read_star_blocks,
    relion_project_relpath,
    strip_job_prefix,
    write_output_nodes_star,
    write_star_blocks,
)
from .xml_bridge import read_warp_movie_xml, write_minimal_warp_movie_xml, write_warp_settings_xml

MASK_PIXEL_SIZE_ANGST = 8.0


def parse_pick_presets(
    *,
    engine: str,
    threshold: float,
    diameter: float,
    mask_distance: float,
    presets_spec: str = "",
) -> list[PickPreset]:
    """Parse a multi-setting sweep spec into concrete PickPreset entries.

    Supports compact Cartesian specs like:
      't=0.3,0.5,0.7;d=150;m=0,20'
    or explicit semicolon-separated tuples:
      't=0.5,d=150,m=20;t=0.7,d=180,m=40'
    Always places the user's primary (threshold, diameter, mask_distance) first.
    """
    engines = ["boxnet3", "boxnet2"] if engine == "both" else [engine]

    tuples: list[tuple[float, float, float]] = [(float(threshold), float(diameter), float(mask_distance))]
    spec = (presets_spec or "").strip()
    if spec:
        # Check if Cartesian style (e.g. "t=0.3,0.5;d=150;m=0,20")
        parts = [p.strip() for p in spec.split(";") if p.strip()]
        kv_only = all("=" in p and "," not in p.split("=")[0] and len(p.split("=")) == 2 for p in parts)
        if kv_only and len(parts) >= 1 and all(p.split("=")[0].strip().lower() in ("t", "thr", "threshold", "d", "diam", "diameter", "m", "mask", "dist", "distance") for p in parts):
            ts = [float(threshold)]
            ds = [float(diameter)]
            ms = [float(mask_distance)]
            for p in parts:
                k, v = p.split("=", 1)
                kl = k.strip().lower()
                vals = [float(x.strip()) for x in v.split(",") if x.strip()]
                if not vals:
                    continue
                if kl in ("t", "thr", "threshold"):
                    ts = vals
                elif kl in ("d", "diam", "diameter"):
                    ds = vals
                elif kl in ("m", "mask", "dist", "distance"):
                    ms = vals
            for t in ts:
                for d in ds:
                    for m in ms:
                        tup = (t, d, m)
                        if tup not in tuples:
                            tuples.append(tup)
        else:
            for p in parts:
                cur_t, cur_d, cur_m = float(threshold), float(diameter), float(mask_distance)
                for item in p.split(","):
                    if "=" not in item:
                        continue
                    k, v = item.split("=", 1)
                    kl = k.strip().lower()
                    fv = float(v.strip())
                    if kl in ("t", "thr", "threshold"):
                        cur_t = fv
                    elif kl in ("d", "diam", "diameter"):
                        cur_d = fv
                    elif kl in ("m", "mask", "dist", "distance"):
                        cur_m = fv
                tup = (cur_t, cur_d, cur_m)
                if tup not in tuples:
                    tuples.append(tup)

    out: list[PickPreset] = []
    for eng in engines:
        for t, d, m in tuples:
            pid = f"{eng}_t{t:.2f}_d{int(round(d))}_m{int(round(m))}"
            out.append(PickPreset(preset_id=pid, engine=eng, threshold=t, diameter_angst=d, mask_distance_angst=m))
    return out


def load_mask_tif(mask_path: Path) -> np.ndarray:
    """Load an 8 A/px binary Warp mask TIFF (or MRC) as float32 (H, W) with >=0.5 = contaminant."""
    ext = mask_path.suffix.lower()
    if ext in (".mrc", ".mrcs"):
        import mrcfile  # type: ignore

        with mrcfile.open(mask_path, permissive=True) as fh:
            arr = np.asarray(fh.data, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[0]
            return arr
    try:
        import tifffile  # type: ignore

        arr = np.asarray(tifffile.imread(str(mask_path)), dtype=np.float32)
    except Exception:
        from PIL import Image

        with Image.open(mask_path) as im:
            arr = np.asarray(im, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    return arr


def combine_masks(mask_a: np.ndarray | None, mask_b: np.ndarray | None, mode: str = "union") -> np.ndarray | None:
    """Combine two binary contaminant masks via union or intersection."""
    if mask_a is None:
        return mask_b
    if mask_b is None:
        return mask_a
    a = mask_a >= 0.5
    b = mask_b >= 0.5
    if a.shape != b.shape:
        from PIL import Image

        pil_b = Image.fromarray(b.astype(np.float32), mode="F").resize((a.shape[1], a.shape[0]), Image.Resampling.NEAREST)
        b = np.asarray(pil_b, dtype=np.float32) >= 0.5
    comb = (a | b) if mode == "union" else (a & b)
    return comb.astype(np.float32)


def filter_coords_against_mask(
    coords_xy: Sequence[tuple[float, float]],
    mask_8a: np.ndarray,
    *,
    mic_width: int,
    mic_height: int,
    mic_angpix: float,
    diameter_angst: float,
    min_mask_distance_angst: float,
) -> list[bool]:
    """Exact Warp Euclidean distance-transform culling rule (matches WarpLib/Movie/MovieJunk.cs::ClearOfJunk).

    Keeps coordinates whose distance to the nearest masked pixel is >= (diameter / 2 + min_mask_distance).
    """
    n = len(coords_xy)
    if n == 0:
        return []
    is_junk = mask_8a >= 0.5
    if not np.any(is_junk):
        return [True] * n

    mh, mw = is_junk.shape
    # Distance in mask pixels -> convert to micrograph pixels -> Angstrom
    dist_mask_px = ndimage.distance_transform_edt(~is_junk)
    sx = mw / float(max(1, mic_width))
    sy = mh / float(max(1, mic_height))
    mic_px_per_mask_px = 0.5 * ((1.0 / sx) + (1.0 / sy))
    min_clear_mic_px = (0.5 * float(diameter_angst) + float(min_mask_distance_angst)) / max(1e-6, float(mic_angpix))

    keep: list[bool] = []
    for x, y in coords_xy:
        mx = min(mw - 1, max(0, int(math.floor(x * sx))))
        my = min(mh - 1, max(0, int(math.floor(y * sy))))
        keep.append(bool(dist_mask_px[my, mx] * mic_px_per_mask_px >= min_clear_mic_px))
    return keep


def apply_soft_contaminant_mask(
    image: np.ndarray,
    mask_8a: np.ndarray,
    *,
    mic_angpix: float,
    feather_angst: float = 40.0,
    fill_mode: str = "mean",
    max_mask_pct: float = 95.0,
    rng_seed: int = 0,
) -> tuple[np.ndarray, float, bool]:
    """Softly mask gold/carbon/ice contaminants in a micrograph for CTF estimation without FFT edge ringing.

    Uses a smooth cosine-tapered feather (width = feather_angst) built from the exact EDT of the upsampled
    contaminant mask and replaces masked regions with clean-ice mean (or matched Gaussian noise).
    Returns (masked_float32, mask_pct, was_applied).
    """
    arr = np.asarray(image, dtype=np.float32)
    h, w = arr.shape
    is_junk_small = mask_8a >= 0.5
    mask_pct = float(is_junk_small.mean() * 100.0)
    if not np.any(is_junk_small) or mask_pct >= max_mask_pct:
        return arr.copy(), mask_pct, False

    # Compute smooth distance field on the compact 8 A/px grid (~500x500 -> <2 ms!) then bilinear upsample
    mh, mw = is_junk_small.shape
    sx = mw / float(w)
    sy = mh / float(h)
    angst_per_mask_px = 0.5 * ((1.0 / sx) + (1.0 / sy)) * float(mic_angpix)
    dist_angst_small = ndimage.distance_transform_edt(~is_junk_small).astype(np.float32) * angst_per_mask_px

    feather = max(float(mic_angpix) * 2.0, float(feather_angst))
    t_small = np.clip(dist_angst_small / feather, 0.0, 1.0)
    # Cosine taper: 0 inside contaminant, smoothly rising to 1 in clean vitreous ice
    weight_small = (0.5 - 0.5 * np.cos(np.pi * t_small)).astype(np.float32)

    from PIL import Image

    w_pil = Image.fromarray(weight_small, mode="F").resize((w, h), Image.Resampling.BILINEAR)
    weight = np.clip(np.asarray(w_pil, dtype=np.float32), 0.0, 1.0)

    clean_sel = weight > 0.95
    if not np.any(clean_sel):
        clean_sel = weight > 0.5
    if not np.any(clean_sel):
        return arr.copy(), mask_pct, False

    clean_vals = arr[clean_sel]
    mu_clean = float(np.median(clean_vals))
    mad = float(np.median(np.abs(clean_vals - mu_clean)))
    sigma_clean = max(1e-6, 1.4826 * mad)

    if fill_mode == "noise":
        rng = np.random.default_rng(rng_seed)
        bg = rng.normal(mu_clean, sigma_clean, size=(h, w)).astype(np.float32)
        out = weight * arr + (1.0 - weight) * bg
    else:
        # Feathered clean-ice mean: eliminates contaminant Bragg rings & low-freq power without adding noise floor
        out = weight * arr + (1.0 - weight) * mu_clean

    return np.ascontiguousarray(out, dtype=np.float32), mask_pct, True


def _probe_mrc_dims_angpix(mrc_path: Path, fallback_angpix: float) -> tuple[int, int, float]:
    with open(mrc_path, "rb") as fh:
        hdr = np.frombuffer(fh.read(1024), dtype=np.int32)
        hdr_f = np.frombuffer(hdr.tobytes(), dtype=np.float32)
    nx, ny = int(hdr[0]), int(hdr[1])
    cell_x = float(hdr_f[10])
    angpix = (cell_x / nx) if (nx > 0 and cell_x > 0) else fallback_angpix
    if not math.isfinite(angpix) or angpix <= 0:
        angpix = fallback_angpix
    return nx, ny, angpix


def _read_mrc_2d(mrc_path: Path) -> tuple[np.ndarray, float]:
    import mrcfile  # type: ignore

    with mrcfile.open(mrc_path, permissive=True) as fh:
        arr = np.asarray(fh.data, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        apix = float(fh.voxel_size.x) if fh.voxel_size and fh.voxel_size.x > 0 else 1.0
        return np.ascontiguousarray(arr, dtype=np.float32), apix


def _write_mrc_2d(mrc_path: Path, data: np.ndarray, angpix: float) -> None:
    import mrcfile  # type: ignore

    mrc_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = mrc_path.with_name(f".{mrc_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        with mrcfile.new(str(tmp), overwrite=True) as fh:
            fh.set_data(np.asarray(data, dtype=np.float32))
            fh.voxel_size = (angpix, angpix, angpix)
            fh.update_header_stats()
        os.replace(tmp, mrc_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _resolve_micrographs_from_star(in_mics_star: Path) -> tuple[list[dict[str, str]], dict[str, dict[str, str]], StarBlock | None]:
    blocks = read_star_blocks(in_mics_star)
    opt_blk = blocks.get("optics")
    opt_by_id: dict[str, dict[str, str]] = {}
    if opt_blk:
        for row in opt_blk.rows:
            og = row.get("_rlnOpticsGroup", "1")
            opt_by_id[og] = row
    mic_blk = get_primary_table(blocks, ("micrographs", "movies", ""))
    if mic_blk is None:
        raise ValueError(f"No micrographs table found in {in_mics_star}")
    return mic_blk.rows, opt_by_id, opt_blk


def _angpix_for_mic_row(row: dict[str, str], opt_by_id: dict[str, dict[str, str]]) -> float:
    og = row.get("_rlnOpticsGroup", "1")
    opt = opt_by_id.get(og) or (next(iter(opt_by_id.values())) if opt_by_id else {})
    for key in ("_rlnMicrographPixelSize", "_rlnMicrographOriginalPixelSize", "_rlnImagePixelSize"):
        val = opt.get(key) or row.get(key)
        if val:
            try:
                f = float(val)
                if f > 0:
                    return f
            except ValueError:
                pass
    return 1.0


def _write_autopick_outputs(
    out_dir: Path,
    mic_rows: Sequence[dict[str, str]],
    coords_by_stem: dict[str, list[tuple[float, float, float]]],
    *,
    coords_subdir: str = "coords",
    autopick_star_name: str = "autopick.star",
    project_root: Path | None = None,
    create_manual_links: bool = False,
) -> tuple[Path, list[int]]:
    """Write standard RELION-5 autopick.star + per-micrograph *_autopick.star files."""
    coords_dir = out_dir / coords_subdir
    coords_dir.mkdir(parents=True, exist_ok=True)
    pair_rows: list[dict[str, str]] = []
    counts: list[int] = []
    for row in mic_rows:
        mic_name = row.get("_rlnMicrographName", "")
        stem = movie_stem(mic_name)
        pts = coords_by_stem.get(stem, [])
        counts.append(len(pts))
        coord_file = coords_dir / f"{stem}_autopick.star"
        c_rows = [
            {
                "_rlnCoordinateX": f"{x:.3f}",
                "_rlnCoordinateY": f"{y:.3f}",
                "_rlnAutopickFigureOfMerit": f"{score:.4f}",
            }
            for x, y, score in pts
        ]
        c_blk = StarBlock(
            name="coordinates",
            columns=["_rlnCoordinateX", "_rlnCoordinateY", "_rlnAutopickFigureOfMerit"],
            rows=c_rows,
        )
        write_star_blocks(coord_file, [c_blk])
        # Also create stock AutoPicker/relion_manualpick path symlink (<out_dir>/<strip_job_prefix(mic)>_autopick.star)
        # so "Continue! -> Continue manually" in the RELION GUI loads Warp picks cleanly.
        if create_manual_links and mic_name:
            rel_no_job = strip_job_prefix(mic_name)
            if not Path(rel_no_job).is_absolute():
                rel_root = str(Path(rel_no_job).with_suffix("")).lstrip("/")
                manual_link = out_dir / f"{rel_root}_autopick.star"
                if manual_link.resolve() != coord_file.resolve():
                    manual_link.parent.mkdir(parents=True, exist_ok=True)
                    if manual_link.is_symlink() or manual_link.exists():
                        try:
                            manual_link.unlink()
                        except OSError:
                            pass
                    try:
                        os.symlink(os.path.relpath(coord_file, manual_link.parent), manual_link)
                    except OSError:
                        pass
        pair_rows.append(
            {
                "_rlnMicrographName": mic_name,
                "_rlnMicrographCoordinates": relion_project_relpath(coord_file, project_root),
            }
        )

    ap_blk = StarBlock(
        name="coordinate_files",
        columns=["_rlnMicrographName", "_rlnMicrographCoordinates"],
        rows=pair_rows,
    )
    ap_path = out_dir / autopick_star_name
    write_star_blocks(ap_path, [ap_blk])
    return ap_path, counts


def _write_warp_masks_star(
    out_path: Path,
    mic_rows: Sequence[dict[str, str]],
    mask_paths_by_stem: dict[str, Path],
    mask_pct_by_stem: dict[str, float],
    project_root: Path | None = None,
) -> Path:
    rows: list[dict[str, str]] = []
    for row in mic_rows:
        mic_name = row.get("_rlnMicrographName", "")
        stem = movie_stem(mic_name)
        mpath = mask_paths_by_stem.get(stem)
        if mpath and mpath.is_file():
            rows.append(
                {
                    "_rlnMicrographName": mic_name,
                    "_rlnWarpMaskName": relion_project_relpath(mpath, project_root),
                    "_rlnWarpMaskPercentage": f"{mask_pct_by_stem.get(stem, 0.0):.2f}",
                }
            )
    blk = StarBlock(
        name="warp_masks",
        columns=["_rlnMicrographName", "_rlnWarpMaskName", "_rlnWarpMaskPercentage"],
        rows=rows,
    )
    return write_star_blocks(out_path, [blk])


def _run_boxnet3_on_micrographs(
    *,
    mic_rows: Sequence[dict[str, str]],
    opt_by_id: dict[str, dict[str, str]],
    warp_meta_dir: Path,
    warp_tools: Path,
    model_path: Path,
    presets: Sequence[PickPreset],
    gpu_ids: list[int],
    perdevice: int,
    negative: bool,
    patchsize: int,
    scratch_dir: str | None,
    has_task_dir: bool,
) -> tuple[dict[str, dict[str, list[tuple[float, float, float]]]], dict[str, Path], dict[str, float]]:
    """Run WarpTools fs_boxnet_infer on Warp or native RELION micrographs (--input_norawdata).

    Optimizes multi-preset sweeps: groups presets sharing identical (threshold, diameter) so
    BoxNet3 inference runs ONCE per unique (threshold, diameter), and additional mask_distance
    values are computed in milliseconds via exact Euclidean distance-transform filtering!
    """
    avg_dir = warp_meta_dir / "average"
    avg_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = warp_meta_dir / "raw_stub"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Ensure every micrograph has average/<stem>.mrc symlink and <stem>.xml
    mic_dims: dict[str, tuple[int, int, float]] = {}
    first_angpix = 1.0
    for idx, row in enumerate(mic_rows):
        mic_rel = row.get("_rlnMicrographName", "")
        mic_path = Path(mic_rel).resolve()
        if not mic_path.is_file():
            raise FileNotFoundError(f"Micrograph not found: {mic_rel}")
        stem = movie_stem(mic_rel)
        apix = _angpix_for_mic_row(row, opt_by_id)
        nx, ny, mrc_apix = _probe_mrc_dims_angpix(mic_path, apix)
        if idx == 0:
            first_angpix = apix
        mic_dims[stem] = (nx, ny, apix)

        link_avg = avg_dir / f"{stem}.mrc"
        if not link_avg.exists():
            os.symlink(mic_path, link_avg)

        xml_path = warp_meta_dir / f"{stem}.xml"
        if not xml_path.is_file():
            og = row.get("_rlnOpticsGroup", "1")
            opt = opt_by_id.get(og, {})
            du = float(row.get("_rlnDefocusU", "15000") or 15000) * 1e-4
            dv = float(row.get("_rlnDefocusV", str(du * 1e4)) or du * 1e4) * 1e-4
            write_minimal_warp_movie_xml(
                xml_path,
                pixel_size=apix,
                voltage_kv=float(opt.get("_rlnVoltage", "300") or 300),
                cs_mm=float(opt.get("_rlnSphericalAberration", "2.7") or 2.7),
                amplitude_contrast=float(opt.get("_rlnAmplitudeContrast", "0.07") or 0.07),
                defocus_um=0.5 * (du + dv),
                defocus_delta_um=du - dv,
                defocus_angle_deg=float(row.get("_rlnDefocusAngle", "0") or 0),
                ctf_resolution_angst=float(row.get("_rlnCtfMaxResolution", "5.0") or 5.0),
            )

    settings_path = warp_meta_dir / "boxnet_noraw.settings"
    write_warp_settings_xml(
        settings_path,
        data_folder=str(raw_dir.resolve()),
        processing_folder=str(warp_meta_dir.resolve()),
        extension="*.mrc",
        pixel_size=first_angpix,
        bin_times=0.0,
    )

    # Group presets by unique (threshold, diameter) -> run fs_boxnet_infer with min(mask_distance) once per group!
    td_groups: dict[tuple[float, float], list[PickPreset]] = {}
    for p in presets:
        key = (round(p.threshold, 4), round(p.diameter_angst, 2))
        td_groups.setdefault(key, []).append(p)

    all_coords: dict[str, dict[str, list[tuple[float, float, float]]]] = {p.preset_id: {} for p in presets}

    with local_task_dir(scratch_dir, prefix="warp_bn3_q_") as qdir:
        n_groups = len(td_groups)
        for g_idx, ((thr, diam), grp) in enumerate(td_groups.items(), start=1):
            check_job_aborted()
            min_md = min(p.mask_distance_angst for p in grp)
            suffix = f"bn3_t{thr:.2f}_d{int(round(diam))}_m{int(round(min_md))}"
            print(
                f"[relion_warp boxnet3] Preset group {g_idx}/{n_groups}: "
                f"thr={thr:.2f}, diam={diam:.0f} A, min_mask_dist={min_md:.0f} A ({len(mic_rows)} mic(s))...",
                flush=True,
            )
            cmd = [
                str(warp_tools),
                "fs_boxnet_infer",
                "--settings",
                str(settings_path),
                "--input_norawdata",
                "--model",
                str(model_path),
                "--diameter",
                f"{diam:.2f}",
                "--threshold",
                f"{thr:.4f}",
                "--distance",
                f"{min_md:.2f}",
                "--patchsize",
                str(int(patchsize)),
                "--suffix_star",
                suffix,
                "--perdevice",
                str(int(perdevice)),
            ]
            if negative:
                cmd.append("--negative")
            if gpu_ids:
                cmd.append("--device_list")
                cmd.extend(str(g) for g in gpu_ids)
            if has_task_dir:
                sub_q = qdir / suffix
                sub_q.mkdir(parents=True, exist_ok=True)
                cmd.extend(["--task_dir", str(sub_q)])

            proc = run_subprocess_checked(cmd, env=_sanitized_env())
            if proc.returncode != 0 and perdevice > 1:
                print(f"[relion_warp boxnet3] Retrying {suffix} with --perdevice 1...", flush=True)
                idx_pd = cmd.index("--perdevice") + 1
                cmd[idx_pd] = "1"
                proc = run_subprocess_checked(cmd, env=_sanitized_env())
            if proc.returncode != 0:
                raise RuntimeError(f"WarpTools fs_boxnet_infer failed (rc={proc.returncode}) for preset {suffix}")

            # Read Warp matching/<stem>_<suffix>.star
            matching_dir = warp_meta_dir / "matching"
            base_by_stem: dict[str, list[tuple[float, float, float]]] = {}
            for row in mic_rows:
                stem = movie_stem(row.get("_rlnMicrographName", ""))
                st_path = matching_dir / f"{stem}_{suffix}.star"
                pts: list[tuple[float, float, float]] = []
                if st_path.is_file():
                    blks = read_star_blocks(st_path)
                    tbl = get_primary_table(blks, ("", "coordinates", "particles"))
                    if tbl:
                        for crow in tbl.rows:
                            x = float(crow.get("_rlnCoordinateX", "0"))
                            y = float(crow.get("_rlnCoordinateY", "0"))
                            fom = float(crow.get("_rlnAutopickFigureOfMerit", str(thr)))
                            pts.append((x, y, fom))
                base_by_stem[stem] = pts

            # Distribute to every preset in this (thr, diam) group (instant EDT filter for stricter mask_distance!)
            for p in grp:
                if math.isclose(p.mask_distance_angst, min_md, abs_tol=1e-3):
                    all_coords[p.preset_id] = base_by_stem
                else:
                    filtered: dict[str, list[tuple[float, float, float]]] = {}
                    for stem, pts in base_by_stem.items():
                        mpath = warp_meta_dir / "mask" / f"{stem}.tif"
                        if mpath.is_file() and pts:
                            mask_arr = load_mask_tif(mpath)
                            nx, ny, apix = mic_dims[stem]
                            keep = filter_coords_against_mask(
                                [(x, y) for x, y, _ in pts],
                                mask_arr,
                                mic_width=nx,
                                mic_height=ny,
                                mic_angpix=apix,
                                diameter_angst=p.diameter_angst,
                                min_mask_distance_angst=p.mask_distance_angst,
                            )
                            filtered[stem] = [pt for pt, k in zip(pts, keep) if k]
                        else:
                            filtered[stem] = list(pts)
                    all_coords[p.preset_id] = filtered

    mask_paths: dict[str, Path] = {}
    mask_pcts: dict[str, float] = {}
    for row in mic_rows:
        stem = movie_stem(row.get("_rlnMicrographName", ""))
        mpath = warp_meta_dir / "mask" / f"{stem}.tif"
        if mpath.is_file():
            mask_paths[stem] = mpath
            xml_p = warp_meta_dir / f"{stem}.xml"
            if xml_p.is_file():
                meta = read_warp_movie_xml(xml_p)
                if meta.mask_percentage >= 0:
                    mask_pcts[stem] = meta.mask_percentage
                    continue
            mask_pcts[stem] = float((load_mask_tif(mpath) >= 0.5).mean() * 100.0)
    return all_coords, mask_paths, mask_pcts


def _run_boxnet2_on_micrographs(
    *,
    mic_rows: Sequence[dict[str, str]],
    opt_by_id: dict[str, dict[str, str]],
    warp_meta_dir: Path,
    model_path: Path,
    presets: Sequence[PickPreset],
    gpu_id: int | None,
    negative: bool,
) -> tuple[dict[str, dict[str, list[tuple[float, float, float]]]], dict[str, Path], dict[str, float]]:
    """Run Windows Warp 1.0.9 BoxNet2 ONCE per micrograph and sweep all presets on CPU in ms."""
    mask_dir = warp_meta_dir / "mask_boxnet2"
    mask_dir.mkdir(parents=True, exist_ok=True)

    all_coords: dict[str, dict[str, list[tuple[float, float, float]]]] = {p.preset_id: {} for p in presets}
    mask_paths: dict[str, Path] = {}
    mask_pcts: dict[str, float] = {}

    sess = BoxNet2Session(model_path, gpu_id=gpu_id)
    prog = ProgressReporter("boxnet2", len(mic_rows))
    try:
        for idx_m, row in enumerate(mic_rows, start=1):
            mic_rel = row.get("_rlnMicrographName", "")
            mic_path = Path(mic_rel).resolve()
            stem = movie_stem(mic_rel)
            img, mrc_apix = _read_mrc_2d(mic_path)
            apix = _angpix_for_mic_row(row, opt_by_id) or mrc_apix
            mpath = mask_dir / f"{stem}.tif"
            picks_map, _, mpct = infer_micrograph_boxnet2(
                img,
                apix,
                sess,
                presets=presets,
                invert_contrast=negative,
                mask_out_tif=mpath,
            )
            mask_paths[stem] = mpath
            mask_pcts[stem] = mpct
            for pid, pts in picks_map.items():
                all_coords[pid][stem] = pts
            prog.update(idx_m, stem)
    finally:
        sess.close()

    return all_coords, mask_paths, mask_pcts


def compute_consensus_picks(
    coords_a: dict[str, list[tuple[float, float, float]]],
    coords_b: dict[str, list[tuple[float, float, float]]],
    *,
    match_radius_px: float,
) -> tuple[dict[str, list[tuple[float, float, float]]], float]:
    """Compute consensus (intersection within match_radius_px) between BoxNet3 and BoxNet2 picks + Jaccard."""
    consensus: dict[str, list[tuple[float, float, float]]] = {}
    inter_total = 0
    union_total = 0
    for stem in sorted(set(coords_a.keys()) | set(coords_b.keys())):
        pa = coords_a.get(stem, [])
        pb = coords_b.get(stem, [])
        if not pa or not pb:
            consensus[stem] = []
            union_total += len(pa) + len(pb)
            continue
        arr_a = np.asarray([(x, y) for x, y, _ in pa], dtype=np.float64)
        arr_b = np.asarray([(x, y) for x, y, _ in pb], dtype=np.float64)
        tree_b = cKDTree(arr_b)
        dists, idxs = tree_b.query(arr_a, k=1)
        matched_b: set[int] = set()
        pts_out: list[tuple[float, float, float]] = []
        for ia, (dist, ib) in enumerate(zip(dists, idxs)):
            if dist <= match_radius_px and int(ib) not in matched_b:
                matched_b.add(int(ib))
                xa, ya, sa = pa[ia]
                xb, yb, sb = pb[int(ib)]
                pts_out.append((0.5 * (xa + xb), 0.5 * (ya + yb), 0.5 * (sa + sb)))
        consensus[stem] = pts_out
        inter_total += len(pts_out)
        union_total += len(pa) + len(pb) - len(pts_out)
    jaccard = (inter_total / float(union_total)) if union_total > 0 else 0.0
    return consensus, jaccard


def run_boxnet(args: argparse.Namespace) -> int:
    """Execute Dual BoxNet3 / BoxNet2 picking + simultaneous multi-setting sweep."""
    in_mics = Path(args.in_mics)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    warp_meta = out_dir / "warp_meta"
    warp_meta.mkdir(parents=True, exist_ok=True)

    caps = probe_warp_environment(
        explicit_bin=args.warp_bin,
        boxnet3_model=args.boxnet3_model,
        boxnet2_model=args.boxnet2_model,
        gpu_ids=args.gpu,
    )
    presets = parse_pick_presets(
        engine=args.engine,
        threshold=args.threshold,
        diameter=args.diameter,
        mask_distance=args.mask_distance,
        presets_spec=args.presets,
    )

    if args.neon_dry_run:
        print(
            json.dumps(
                {
                    "subcommand": "boxnet",
                    "engine": args.engine,
                    "in_mics": str(in_mics),
                    "out_dir": str(out_dir),
                    "presets": [p.__dict__ for p in presets],
                    "boxnet3_model": caps.boxnet3_model,
                    "boxnet2_model": caps.boxnet2_model,
                },
                indent=2,
            )
        )
        return 0

    mic_rows, opt_by_id, _ = _resolve_micrographs_from_star(in_mics)
    gpu_ids = [g.logical_index for g in caps.gpus]
    perdevice = choose_safe_perdevice(caps.gpus, len(mic_rows), "boxnet", args.perdevice)

    bn3_presets = [p for p in presets if p.engine == "boxnet3"]
    bn2_presets = [p for p in presets if p.engine == "boxnet2"]

    all_coords: dict[str, dict[str, list[tuple[float, float, float]]]] = {}
    bn3_masks: dict[str, Path] = {}
    bn3_pcts: dict[str, float] = {}
    bn2_masks: dict[str, Path] = {}
    bn2_pcts: dict[str, float] = {}

    with TelemetryTracker("boxnet", task_dir_local=True) as tel:
        if bn3_presets:
            if not caps.warp_tools:
                raise RuntimeError("WarpTools binary not found for BoxNet3 inference.")
            if not caps.boxnet3_model:
                raise RuntimeError("BoxNet3 model (.pt) not found. Set RELION_WARP_MODEL_DIR or pass --boxnet3-model.")
            c3, bn3_masks, bn3_pcts = _run_boxnet3_on_micrographs(
                mic_rows=mic_rows,
                opt_by_id=opt_by_id,
                warp_meta_dir=warp_meta,
                warp_tools=Path(caps.warp_tools),
                model_path=Path(caps.boxnet3_model),
                presets=bn3_presets,
                gpu_ids=gpu_ids,
                perdevice=perdevice,
                negative=args.negative,
                patchsize=args.patchsize,
                scratch_dir=args.scratch_dir,
                has_task_dir=caps.has_task_dir,
            )
            all_coords.update(c3)

        if bn2_presets:
            if not caps.boxnet2_model:
                raise RuntimeError(
                    "BoxNet2 model (.onnx/.pt) not found. Run `relion_warp boxnet2-import` or set --boxnet2-model."
                )
            c2, bn2_masks, bn2_pcts = _run_boxnet2_on_micrographs(
                mic_rows=mic_rows,
                opt_by_id=opt_by_id,
                warp_meta_dir=warp_meta,
                model_path=Path(caps.boxnet2_model),
                presets=bn2_presets,
                gpu_id=(gpu_ids[0] if gpu_ids else None),
                negative=args.negative,
            )
            all_coords.update(c2)

    # If both engines ran, also build consensus preset + union masks automatically
    preset_summary: list[dict[str, Any]] = []
    for p in presets:
        cmap = all_coords.get(p.preset_id, {})
        tot = sum(len(v) for v in cmap.values())
        preset_summary.append(
            {
                "preset_id": p.preset_id,
                "engine": p.engine,
                "threshold": p.threshold,
                "diameter_angst": p.diameter_angst,
                "mask_distance_angst": p.mask_distance_angst,
                "total_picks": tot,
                "mean_per_mic": round(tot / max(1, len(mic_rows)), 2),
            }
        )

    if bn3_presets and bn2_presets:
        p3_id = bn3_presets[0].preset_id
        p2_id = bn2_presets[0].preset_id
        first_apix = _angpix_for_mic_row(mic_rows[0], opt_by_id) if mic_rows else 1.0
        rad_px = max(2.0, (0.35 * args.diameter) / max(1e-6, first_apix))
        cons_map, jaccard = compute_consensus_picks(all_coords[p3_id], all_coords[p2_id], match_radius_px=rad_px)
        cons_id = "consensus_bn2_bn3"
        all_coords[cons_id] = cons_map
        tot_c = sum(len(v) for v in cons_map.values())
        preset_summary.append(
            {
                "preset_id": cons_id,
                "engine": "consensus",
                "threshold": args.threshold,
                "diameter_angst": args.diameter,
                "mask_distance_angst": args.mask_distance,
                "total_picks": tot_c,
                "mean_per_mic": round(tot_c / max(1, len(mic_rows)), 2),
                "jaccard_bn2_bn3": round(jaccard, 4),
            }
        )

    # Write primary preset to standard RELION autopick.star + coords/ (plus manual-continue symlinks)
    primary_id = presets[0].preset_id
    ap_path, primary_counts = _write_autopick_outputs(
        out_dir,
        mic_rows,
        all_coords[primary_id],
        coords_subdir="coords",
        autopick_star_name="autopick.star",
        create_manual_links=True,
    )

    # Write every tested preset cleanly under pick_presets/<preset_id>/
    if len(all_coords) > 1:
        for pid, cmap in all_coords.items():
            pdir = out_dir / "pick_presets" / pid
            _write_autopick_outputs(pdir, mic_rows, cmap, coords_subdir="coords", autopick_star_name="autopick.star")

    # Write warp_masks.star (prefer BoxNet3 masks; if BoxNet2-only use BoxNet2 masks)
    primary_masks = bn3_masks if bn3_masks else bn2_masks
    primary_pcts = bn3_pcts if bn3_pcts else bn2_pcts
    masks_star = _write_warp_masks_star(out_dir / "warp_masks.star", mic_rows, primary_masks, primary_pcts)
    if bn3_masks and bn2_masks:
        _write_warp_masks_star(out_dir / "warp_masks_boxnet2.star", mic_rows, bn2_masks, bn2_pcts)

    # Save sweep summary TSV + JSON
    summary_json = out_dir / "pick_sweep_summary.json"
    summary_json.write_text(json.dumps({"presets": preset_summary, "telemetry": tel.to_dict()}, indent=2), encoding="utf-8")
    tsv_lines = ["preset_id\tengine\tthreshold\tdiameter_A\tmask_dist_A\ttotal_picks\tmean_per_mic"]
    for item in preset_summary:
        tsv_lines.append(
            f"{item['preset_id']}\t{item['engine']}\t{item['threshold']}\t{item['diameter_angst']}\t"
            f"{item['mask_distance_angst']}\t{item['total_picks']}\t{item['mean_per_mic']}"
        )
    (out_dir / "pick_sweep_summary.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    # Build up to 2 sample visual overlays at 8 A/px for logfile.pdf
    overlays: list[dict[str, Any]] = []
    for row in mic_rows[:2]:
        mic_rel = row.get("_rlnMicrographName", "")
        stem = movie_stem(mic_rel)
        try:
            img, mrc_apix = _read_mrc_2d(Path(mic_rel))
            apix = _angpix_for_mic_row(row, opt_by_id) or mrc_apix
            from .boxnet2_runner import resample_to_8_angpix

            img8, sx, sy = resample_to_8_angpix(img, apix, MASK_PIXEL_SIZE_ANGST)
            mpath = primary_masks.get(stem)
            mask8 = load_mask_tif(mpath) if (mpath and mpath.is_file()) else None
            if mask8 is not None and mask8.shape != img8.shape:
                from PIL import Image

                mask8 = np.asarray(
                    Image.fromarray(mask8, mode="F").resize((img8.shape[1], img8.shape[0]), Image.Resampling.NEAREST),
                    dtype=np.float32,
                )
            pts_scaled = [(x * sx, y * sy) for x, y, _ in all_coords[primary_id].get(stem, [])]
            overlays.append({"label": f"{stem} ({primary_id})", "image": img8, "mask": mask8, "coords_xy": pts_scaled})
        except Exception:
            continue

    pdf_path = write_picking_sweep_pdf(
        out_dir / "logfile.pdf",
        title=f"RELION-5 Neon Warp Picking ({args.engine}, primary={primary_id})",
        primary_counts=primary_counts,
        mask_pcts=[primary_pcts.get(movie_stem(r.get("_rlnMicrographName", "")), -1.0) for r in mic_rows],
        preset_summary=(preset_summary if len(preset_summary) > 1 else None),
        sample_overlays=(overlays if overlays else None),
    )

    write_output_nodes_star(
        out_dir,
        [
            (relion_project_relpath(ap_path), "MicrographCoordsGroup.star.relion.autopick"),
            (relion_project_relpath(pdf_path), "LogFile.pdf.relion.autopick"),
        ],
    )
    if args.telemetry_json:
        Path(args.telemetry_json).write_text(json.dumps(tel.to_dict(), indent=2), encoding="utf-8")
    print(f"[relion_warp boxnet] Wrote {ap_path} ({sum(primary_counts)} primary picks across {len(mic_rows)} mics) and {masks_star}")
    return 0


def _load_mask_map(masks_star: str | None, mask_dir: str | None) -> tuple[dict[str, Path], dict[str, float]]:
    """Build {stem: mask_tif_path} and {stem: mask_pct} from warp_masks.star and/or a mask directory."""
    mask_map: dict[str, Path] = {}
    pct_map: dict[str, float] = {}
    if masks_star and Path(masks_star).is_file():
        blks = read_star_blocks(masks_star)
        tbl = get_primary_table(blks, ("warp_masks", "micrographs", ""))
        if tbl:
            for row in tbl.rows:
                mic = row.get("_rlnMicrographName", "")
                mfn = row.get("_rlnWarpMaskName", "")
                if mic and mfn:
                    stem = movie_stem(mic)
                    mp = Path(mfn)
                    if mp.is_file():
                        mask_map[stem] = mp
                    if "_rlnWarpMaskPercentage" in row and row["_rlnWarpMaskPercentage"]:
                        try:
                            pct_map[stem] = float(row["_rlnWarpMaskPercentage"])
                        except ValueError:
                            pass
    if mask_dir and Path(mask_dir).is_dir():
        mdir = Path(mask_dir)
        for cand in list(mdir.glob("*.tif")) + list(mdir.glob("*.tiff")) + list(mdir.glob("*.mrc")):
            mask_map.setdefault(cand.stem, cand)
    return mask_map, pct_map


def run_mask_filter(args: argparse.Namespace) -> int:
    """Filter ANY RELION autopick.star (Topaz/LoG/Template/BoxNet), particles.star, or micrographs.star using Warp masks."""
    in_star = Path(args.in_star)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.neon_dry_run:
        print(
            json.dumps(
                {
                    "subcommand": "mask-filter",
                    "in_star": str(in_star),
                    "out_dir": str(out_dir),
                    "masks_star": args.masks_star,
                    "mask_dir": args.mask_dir,
                    "diameter": args.diameter,
                    "mask_distance": args.mask_distance,
                    "max_mask_pct": args.max_mask_pct,
                },
                indent=2,
            )
        )
        return 0

    mask_map, pct_map = _load_mask_map(args.masks_star, args.mask_dir)
    mask_map_2, _ = _load_mask_map(None, args.mask_dir_secondary) if args.mask_dir_secondary else ({}, {})

    # Optional on-the-fly mask generation if missing and --in-mics provided
    if not mask_map and args.generate_if_missing and args.in_mics:
        gen_dir = out_dir / "warp_masks_gen"
        bn_args = argparse.Namespace(
            in_mics=args.in_mics,
            out_dir=str(gen_dir),
            engine="boxnet3",
            boxnet3_model=args.boxnet3_model,
            boxnet2_model=args.boxnet2_model,
            diameter=args.diameter,
            threshold=0.9,
            mask_distance=0.0,
            presets="",
            negative=False,
            patchsize=512,
            warp_bin=args.warp_bin,
            gpu=args.gpu,
            perdevice=args.perdevice,
            scratch_dir=args.scratch_dir,
            pipeline_control=None,
            neon_dry_run=False,
            telemetry_json=None,
        )
        rc = run_boxnet(bn_args)
        if rc != 0:
            return rc
        mask_map, pct_map = _load_mask_map(str(gen_dir / "warp_masks.star"), str(gen_dir / "warp_meta" / "mask"))

    if not mask_map:
        raise RuntimeError("No Warp masks found. Supply --masks-star, --mask-dir, or --generate-if-missing with --in-mics.")

    blocks = read_star_blocks(in_star)

    # Build micrograph angpix & dims lookup from --in-mics or STAR optics
    mic_angpix_map: dict[str, float] = {}
    mic_dims_map: dict[str, tuple[int, int]] = {}
    default_angpix = 1.0
    if args.in_mics and Path(args.in_mics).is_file():
        mrows, opt_id, _ = _resolve_micrographs_from_star(Path(args.in_mics))
        for r in mrows:
            mn = r.get("_rlnMicrographName", "")
            st = movie_stem(mn)
            ap = _angpix_for_mic_row(r, opt_id)
            mic_angpix_map[st] = ap
            default_angpix = ap
            if Path(mn).is_file():
                nx, ny, _ = _probe_mrc_dims_angpix(Path(mn), ap)
                mic_dims_map[st] = (nx, ny)
    if "optics" in blocks and blocks["optics"].rows:
        o0 = blocks["optics"].rows[0]
        for k in ("_rlnMicrographPixelSize", "_rlnMicrographOriginalPixelSize", "_rlnImagePixelSize"):
            if o0.get(k):
                default_angpix = float(o0[k])
                break

    def _get_combined_mask(stem: str) -> tuple[np.ndarray | None, float]:
        m1 = load_mask_tif(mask_map[stem]) if stem in mask_map else None
        m2 = load_mask_tif(mask_map_2[stem]) if stem in mask_map_2 else None
        comb = combine_masks(m1, m2, mode=args.combine)
        if comb is None:
            return None, 0.0
        pct = pct_map.get(stem, float((comb >= 0.5).mean() * 100.0))
        return comb, pct

    with TelemetryTracker("mask_filter", task_dir_local=True) as tel:
        # Case A: AutoPick coordinate_files STAR (e.g. Topaz / LoG / Template / BoxNet autopick.star)
        if "coordinate_files" in blocks:
            cf_blk = blocks["coordinate_files"]
            out_coords_dir = out_dir / ("coords_filtered" if not args.in_place else "coords_mask_filtered")
            out_coords_dir.mkdir(parents=True, exist_ok=True)
            total_in = 0
            total_kept = 0
            per_mic_counts: list[int] = []
            new_cf_rows: list[dict[str, str]] = []

            def _filter_one_cf(row: dict[str, str]) -> tuple[dict[str, str], int, int]:
                mic_name = row.get("_rlnMicrographName", "")
                coord_file = Path(row.get("_rlnMicrographCoordinates", ""))
                stem = movie_stem(mic_name)
                if not coord_file.is_file():
                    return row, 0, 0
                cblks = read_star_blocks(coord_file)
                ctbl = get_primary_table(cblks, ("coordinates", ""))
                if ctbl is None or not ctbl.rows:
                    dst_c = out_coords_dir / coord_file.name
                    shutil.copy2(coord_file, dst_c)
                    return {"_rlnMicrographName": mic_name, "_rlnMicrographCoordinates": relion_project_relpath(dst_c)}, 0, 0

                n_in = len(ctbl.rows)
                mask_arr, mpct = _get_combined_mask(stem)
                if mask_arr is None:
                    kept_rows = list(ctbl.rows)
                elif mpct > args.max_mask_pct:
                    kept_rows = []
                else:
                    apix = mic_angpix_map.get(stem, default_angpix)
                    if stem in mic_dims_map:
                        nx, ny = mic_dims_map[stem]
                    elif Path(mic_name).is_file():
                        nx, ny, _ = _probe_mrc_dims_angpix(Path(mic_name), apix)
                    else:
                        mh, mw = mask_arr.shape
                        nx = int(round(mw * MASK_PIXEL_SIZE_ANGST / apix))
                        ny = int(round(mh * MASK_PIXEL_SIZE_ANGST / apix))
                    xy = [(float(r["_rlnCoordinateX"]), float(r["_rlnCoordinateY"])) for r in ctbl.rows]
                    keep = filter_coords_against_mask(
                        xy,
                        mask_arr,
                        mic_width=nx,
                        mic_height=ny,
                        mic_angpix=apix,
                        diameter_angst=args.diameter,
                        min_mask_distance_angst=args.mask_distance,
                    )
                    kept_rows = [r for r, k in zip(ctbl.rows, keep) if k]

                dst_c = coord_file if args.in_place else (out_coords_dir / coord_file.name)
                write_star_blocks(dst_c, [StarBlock(name=ctbl.name or "coordinates", columns=ctbl.columns, rows=kept_rows)])
                return (
                    {"_rlnMicrographName": mic_name, "_rlnMicrographCoordinates": relion_project_relpath(dst_c)},
                    n_in,
                    len(kept_rows),
                )

            max_w = max(1, min(8, int(args.workers), len(cf_blk.rows)))
            prog_cf = ProgressReporter("mask-filter", len(cf_blk.rows))
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as ex:
                for idx_cf, (new_row, n_in, n_kept) in enumerate(ex.map(_filter_one_cf, cf_blk.rows), start=1):
                    new_cf_rows.append(new_row)
                    total_in += n_in
                    total_kept += n_kept
                    per_mic_counts.append(n_kept)
                    prog_cf.update(idx_cf)

            out_star = in_star if args.in_place else (out_dir / "autopick.star")
            write_star_blocks(out_star, [StarBlock(name="coordinate_files", columns=cf_blk.columns, rows=new_cf_rows)])
            pdf_path = write_picking_sweep_pdf(
                out_dir / "logfile.pdf",
                title=f"Warp Contaminant Mask Filter ({total_kept}/{total_in} kept, dist={args.mask_distance:.0f} A)",
                primary_counts=per_mic_counts,
                mask_pcts=[pct_map.get(movie_stem(r.get("_rlnMicrographName", "")), -1.0) for r in cf_blk.rows],
            )
            if not args.in_place:
                write_output_nodes_star(
                    out_dir,
                    [
                        (relion_project_relpath(out_star), "MicrographCoordsGroup.star.relion.autopick"),
                        (relion_project_relpath(pdf_path), "LogFile.pdf.relion.autopick"),
                    ],
                )
            print(f"[relion_warp mask-filter] Filtered coordinates: {total_kept}/{total_in} kept ({total_in - total_kept} rejected)")
            if args.telemetry_json:
                Path(args.telemetry_json).write_text(json.dumps(tel.to_dict(), indent=2), encoding="utf-8")
            return 0

        # Case B: particles.star (Select job filtering particles cleanly, preserving optics & random subsets)
        if "particles" in blocks:
            p_blk = blocks["particles"]
            opt_blk = blocks.get("optics")
            opt_by_id = {r.get("_rlnOpticsGroup", "1"): r for r in (opt_blk.rows if opt_blk else [])}

            # Group particle indices by micrograph stem for fast single-load EDT per micrograph
            by_stem: dict[str, list[int]] = {}
            for idx, row in enumerate(p_blk.rows):
                st = movie_stem(row.get("_rlnMicrographName", ""))
                by_stem.setdefault(st, []).append(idx)

            keep_flags = [True] * len(p_blk.rows)
            prog_p = ProgressReporter("mask-filter/particles", len(by_stem))
            for idx_st, (st, idxs) in enumerate(by_stem.items(), start=1):
                prog_p.update(idx_st)
                mask_arr, mpct = _get_combined_mask(st)
                if mask_arr is None:
                    continue
                if mpct > args.max_mask_pct:
                    for idx in idxs:
                        keep_flags[idx] = False
                    continue
                r0 = p_blk.rows[idxs[0]]
                og = r0.get("_rlnOpticsGroup", "1")
                opt = opt_by_id.get(og, {})
                apix = float(
                    opt.get("_rlnMicrographPixelSize")
                    or opt.get("_rlnMicrographOriginalPixelSize")
                    or mic_angpix_map.get(st, default_angpix)
                )
                mic_name = r0.get("_rlnMicrographName", "")
                if st in mic_dims_map:
                    nx, ny = mic_dims_map[st]
                elif Path(mic_name).is_file():
                    nx, ny, _ = _probe_mrc_dims_angpix(Path(mic_name), apix)
                else:
                    mh, mw = mask_arr.shape
                    nx = int(round(mw * MASK_PIXEL_SIZE_ANGST / apix))
                    ny = int(round(mh * MASK_PIXEL_SIZE_ANGST / apix))
                xy = [(float(p_blk.rows[i]["_rlnCoordinateX"]), float(p_blk.rows[i]["_rlnCoordinateY"])) for i in idxs]
                ks = filter_coords_against_mask(
                    xy,
                    mask_arr,
                    mic_width=nx,
                    mic_height=ny,
                    mic_angpix=apix,
                    diameter_angst=args.diameter,
                    min_mask_distance_angst=args.mask_distance,
                )
                for idx, k in zip(idxs, ks):
                    if not k:
                        keep_flags[idx] = False

            # Also enforce optional --max-ctf-res if column exists
            if args.max_ctf_res < 900 and "_rlnCtfMaxResolution" in p_blk.columns:
                for idx, row in enumerate(p_blk.rows):
                    try:
                        if float(row.get("_rlnCtfMaxResolution", "0")) > args.max_ctf_res:
                            keep_flags[idx] = False
                    except ValueError:
                        pass

            kept_rows = [r for r, k in zip(p_blk.rows, keep_flags) if k]
            out_blocks = ([opt_blk] if opt_blk else []) + [StarBlock(name="particles", columns=p_blk.columns, rows=kept_rows)]
            out_star = out_dir / "particles.star"
            write_star_blocks(out_star, out_blocks)
            write_output_nodes_star(out_dir, [(relion_project_relpath(out_star), "ParticleGroupMetadata.star.relion")])
            print(f"[relion_warp mask-filter] Filtered particles: {len(kept_rows)}/{len(p_blk.rows)} kept -> {out_star}")
            return 0

        # Case C: micrographs.star (Select job filtering micrographs by mask % and CTF resolution)
        m_blk = get_primary_table(blocks, ("micrographs", ""))
        if m_blk is None:
            raise ValueError(f"Unsupported STAR file for mask-filter: {in_star}")
        opt_blk = blocks.get("optics")
        kept_mics: list[dict[str, str]] = []
        for row in m_blk.rows:
            st = movie_stem(row.get("_rlnMicrographName", ""))
            _, mpct = _get_combined_mask(st)
            if mpct > args.max_mask_pct:
                continue
            if args.max_ctf_res < 900 and "_rlnCtfMaxResolution" in row and row["_rlnCtfMaxResolution"]:
                try:
                    if float(row["_rlnCtfMaxResolution"]) > args.max_ctf_res:
                        continue
                except ValueError:
                    pass
            kept_mics.append(row)
        out_blocks = ([opt_blk] if opt_blk else []) + [StarBlock(name=m_blk.name, columns=m_blk.columns, rows=kept_mics)]
        out_star = out_dir / "micrographs.star"
        write_star_blocks(out_star, out_blocks)
        write_output_nodes_star(out_dir, [(relion_project_relpath(out_star), "MicrographGroupMetadata.star.relion")])
        print(f"[relion_warp mask-filter] Filtered micrographs: {len(kept_mics)}/{len(m_blk.rows)} kept -> {out_star}")
        return 0


def run_mask_micrographs(args: argparse.Namespace) -> int:
    """Create softly contaminant-masked micrographs for CTFFIND 5.0.2 / CTFFIND4 / Warp CTF.

    Always writes mask_map.json so ctf-restore swaps _rlnMicrographName back to untouched original micrographs!
    """
    in_mics = Path(args.in_mics)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    masked_dir = out_dir / "masked_mics"
    masked_dir.mkdir(parents=True, exist_ok=True)

    if args.neon_dry_run:
        print(
            json.dumps(
                {
                    "subcommand": "mask-micrographs",
                    "in_mics": str(in_mics),
                    "out_dir": str(out_dir),
                    "feather_angst": args.feather_angst,
                    "fill_mode": args.fill_mode,
                },
                indent=2,
            )
        )
        return 0

    mask_map, _ = _load_mask_map(args.masks_star, args.mask_dir)
    if not mask_map and args.generate_if_missing:
        gen_dir = out_dir / "warp_masks_gen"
        bn_args = argparse.Namespace(
            in_mics=str(in_mics),
            out_dir=str(gen_dir),
            engine=args.mask_engine,
            boxnet3_model=args.boxnet3_model,
            boxnet2_model=args.boxnet2_model,
            diameter=150.0,
            threshold=0.9,
            mask_distance=0.0,
            presets="",
            negative=False,
            patchsize=512,
            warp_bin=args.warp_bin,
            gpu=args.gpu,
            perdevice=args.perdevice,
            scratch_dir=args.scratch_dir,
            pipeline_control=None,
            neon_dry_run=False,
            telemetry_json=None,
        )
        rc = run_boxnet(bn_args)
        if rc != 0:
            return rc
        mask_map, _ = _load_mask_map(str(gen_dir / "warp_masks.star"), str(gen_dir / "warp_meta" / "mask"))

    mic_rows, opt_by_id, opt_blk = _resolve_micrographs_from_star(in_mics)
    in_blocks = read_star_blocks(in_mics)
    in_tbl = get_primary_table(in_blocks, ("micrographs", ""))
    assert in_tbl is not None

    # Guard against duplicate stems across multi-directory inputs
    seen_stems: dict[str, str] = {}
    for row in mic_rows:
        orig_rel = row.get("_rlnMicrographName", "")
        st = movie_stem(orig_rel)
        if st in seen_stems and seen_stems[st] != orig_rel:
            raise ValueError(f"Duplicate micrograph stem '{st}' detected ({seen_stems[st]} vs {orig_rel}).")
        seen_stems[st] = orig_rel

    restore_map: dict[str, str] = {}
    mask_pct_by_stem: dict[str, float] = {}
    out_rows: list[dict[str, str]] = []
    mask_pcts: list[float] = []
    n_masked = 0

    with TelemetryTracker("mask_micrographs", task_dir_local=True) as tel:
        def _replace_symlink(link_path: Path, target: Path) -> None:
            if link_path.is_symlink() or link_path.exists():
                link_path.unlink()
            os.symlink(target, link_path)

        def _mask_one(idx_row: tuple[int, dict[str, str]]) -> tuple[dict[str, str], str, str, float, bool]:
            idx, row = idx_row
            orig_rel = row.get("_rlnMicrographName", "")
            stem = movie_stem(orig_rel)
            mpath = mask_map.get(stem)
            dst_mrc = masked_dir / f"{stem}.mrc"
            if mpath and mpath.is_file():
                img, mrc_apix = _read_mrc_2d(Path(orig_rel))
                apix = _angpix_for_mic_row(row, opt_by_id) or mrc_apix
                mask_arr = load_mask_tif(mpath)
                masked_img, mpct, applied = apply_soft_contaminant_mask(
                    img,
                    mask_arr,
                    mic_angpix=apix,
                    feather_angst=args.feather_angst,
                    fill_mode=args.fill_mode,
                    max_mask_pct=args.max_mask_pct,
                    rng_seed=idx,
                )
                if applied:
                    _write_mrc_2d(dst_mrc, masked_img, apix)
                    new_row = dict(row)
                    new_rel = relion_project_relpath(dst_mrc)
                    new_row["_rlnMicrographName"] = new_rel
                    return new_row, new_rel, orig_rel, mpct, True
                _replace_symlink(dst_mrc, Path(orig_rel).resolve())
                new_row = dict(row)
                new_rel = relion_project_relpath(dst_mrc)
                new_row["_rlnMicrographName"] = new_rel
                return new_row, new_rel, orig_rel, mpct, False
            _replace_symlink(dst_mrc, Path(orig_rel).resolve())
            new_row = dict(row)
            new_rel = relion_project_relpath(dst_mrc)
            new_row["_rlnMicrographName"] = new_rel
            return new_row, new_rel, orig_rel, 0.0, False

        max_w = max(1, min(8, int(args.workers), len(mic_rows)))
        prog_mm = ProgressReporter("mask-micrographs", len(mic_rows))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as ex:
            for idx_mm, (new_row, new_rel, orig_rel, mpct, applied) in enumerate(
                ex.map(_mask_one, enumerate(mic_rows)), start=1
            ):
                out_rows.append(new_row)
                restore_map[new_rel] = orig_rel
                restore_map[movie_stem(new_rel)] = orig_rel
                mask_pct_by_stem[movie_stem(new_rel)] = round(mpct, 2)
                mask_pcts.append(mpct)
                if applied:
                    n_masked += 1
                prog_mm.update(idx_mm)

    out_star = out_dir / "masked_micrographs.star"
    out_blocks = ([opt_blk] if opt_blk else []) + [StarBlock(name="micrographs", columns=in_tbl.columns, rows=out_rows)]
    write_star_blocks(out_star, out_blocks)
    map_path = out_dir / "mask_map.json"
    map_path.write_text(
        json.dumps(
            {"restore_map": restore_map, "mask_pct_by_stem": mask_pct_by_stem, "masked_dir": str(masked_dir), "n_masked": n_masked},
            indent=2,
        ),
        encoding="utf-8",
    )
    write_output_nodes_star(out_dir, [(relion_project_relpath(out_star), "MicrographGroupMetadata.star.relion")])
    if args.telemetry_json:
        Path(args.telemetry_json).write_text(json.dumps(tel.to_dict(), indent=2), encoding="utf-8")
    print(f"[relion_warp mask-micrographs] Masked {n_masked}/{len(mic_rows)} micrographs -> {out_star} (restore map: {map_path})")
    return 0


def run_ctf_restore(args: argparse.Namespace) -> int:
    """Restore untouched original _rlnMicrographName paths in micrographs_ctf.star after masked CTFFIND."""
    ctf_star = Path(args.ctf_star)
    map_data = json.loads(Path(args.mask_map).read_text(encoding="utf-8"))
    restore_map: dict[str, str] = map_data.get("restore_map", {})

    blocks = read_star_blocks(ctf_star)
    mic_blk = get_primary_table(blocks, ("micrographs", ""))
    if mic_blk is None:
        raise ValueError(f"No micrographs table found in {ctf_star}")

    restored = 0
    unmatched: list[str] = []
    for row in mic_blk.rows:
        cur = row.get("_rlnMicrographName", "")
        orig = restore_map.get(cur) or restore_map.get(movie_stem(cur))
        if orig:
            row["_rlnMicrographName"] = orig
            restored += 1
        else:
            unmatched.append(cur)

    if unmatched:
        raise RuntimeError(
            f"ctf-restore refused to delete masked micrographs because {len(unmatched)}/{len(mic_blk.rows)} "
            f"entries could not be mapped back to originals (first: {unmatched[0]})."
        )

    out_star = Path(args.out_star) if args.out_star else ctf_star
    out_blocks = ([blocks["optics"]] if "optics" in blocks else []) + [mic_blk]
    write_star_blocks(out_star, out_blocks)

    if args.cleanup_masked:
        # Remove ONLY temporary masked .mrc micrographs (never rmtree masked_dir!) so that
        # CTFFIND outputs (.ctf power spectra, _ctffind4.log, _avrot.txt) remain intact for
        # Display and Continue! jobs.
        mdir_str = map_data.get("masked_dir")
        mdir = Path(mdir_str).resolve() if mdir_str else None
        for k in restore_map.keys():
            if not k.lower().endswith((".mrc", ".mrcs")):
                continue
            raw_cand = Path(k)
            if not raw_cand.is_absolute():
                raw_cand = Path.cwd() / raw_cand
            # Resolve parent dir only so symlinks inside masked_dir are unlinked without dereferencing target
            cand = raw_cand.parent.resolve() / raw_cand.name
            if mdir is not None:
                try:
                    cand.relative_to(mdir)
                except ValueError:
                    continue
            if cand.is_symlink() or cand.is_file():
                try:
                    cand.unlink()
                except OSError:
                    pass

    print(f"[relion_warp ctf-restore] Restored {restored}/{len(mic_blk.rows)} original micrograph paths in {out_star}")
    return 0
