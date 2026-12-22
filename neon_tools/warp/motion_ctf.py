# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Warp Motion+CTF and CTF (zero-cost reuse, standalone fs_ctf, and contaminant-masked CTF)."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .env_probe import _sanitized_env, choose_safe_perdevice, probe_warp_environment
from .perf_io import ProgressReporter, TelemetryTracker, check_job_aborted, local_task_dir, run_subprocess_checked
from .reporting import write_motion_ctf_pdf
from .star_io import (
    StarBlock,
    get_primary_table,
    make_default_optics_block,
    movie_stem,
    read_star_blocks,
    relion_project_relpath,
    write_output_nodes_star,
    write_polishing_micrograph_star,
    write_star_blocks,
)
from .xml_bridge import read_warp_movie_xml, update_warp_xml_ctf, write_warp_settings_xml


def _probe_movie_dims(movie_path: Path, eer_grouping: int = 40) -> tuple[int, int, int]:
    """Read (width, height, n_frames) from a TIFF, MRC, or EER movie without loading pixel payloads."""
    ext = movie_path.suffix.lower()
    if ext == ".eer":
        import tifffile  # type: ignore

        with tifffile.TiffFile(str(movie_path)) as tf:
            p0 = tf.pages[0]
            ny, nx = p0.shape[-2], p0.shape[-1]
            raw_frames = len(tf.pages)
            grp = max(1, abs(int(eer_grouping)))
            return int(nx), int(ny), max(1, raw_frames // grp)
    if ext in (".tif", ".tiff"):
        import tifffile  # type: ignore

        with tifffile.TiffFile(str(movie_path)) as tf:
            n_frames = len(tf.pages)
            p0 = tf.pages[0]
            ny, nx = p0.shape[-2], p0.shape[-1]
            return int(nx), int(ny), int(n_frames)
    if ext in (".mrc", ".mrcs"):
        with open(movie_path, "rb") as fh:
            hdr = np.frombuffer(fh.read(1024), dtype=np.int32)
        return int(hdr[0]), int(hdr[1]), max(1, int(hdr[2]))
    import tifffile  # type: ignore

    with tifffile.TiffFile(str(movie_path)) as tf:
        p0 = tf.pages[0]
        ny, nx = p0.shape[-2], p0.shape[-1]
        return int(nx), int(ny), len(tf.pages)


def _relion_gain_flags_to_warp(gain_rot: int, gain_flip: int) -> tuple[bool, bool, bool]:
    """Translate RELION --gain_rot (0..3) / --gain_flip (0=none, 1=upside-down/Y, 2=left-right/X)
    into Warp (gain_flip_x, gain_flip_y, gain_transpose).

    Matches src/jaz/single_particle/img_proc/image_op.h:
      rotate90  (gain_rot=1): dest[x, H-1-y] = src[y, x] -> transpose + flip_x
      rotate180 (gain_rot=2): flip_x + flip_y
      rotate270 (gain_rot=3): dest[W-1-x, y] = src[y, x] -> transpose + flip_y
    """
    rot = int(gain_rot) % 4
    flip_x = gain_flip == 2
    flip_y = gain_flip == 1
    transpose = False
    if rot == 1:
        transpose = True
        flip_x = not flip_x
    elif rot == 2:
        flip_x = not flip_x
        flip_y = not flip_y
    elif rot == 3:
        transpose = True
        flip_y = not flip_y
    return flip_x, flip_y, transpose


def _prepare_polishing_gain(gain_path: str, gain_rot: int, gain_flip: int, out_dir: Path) -> str:
    """If gain_rot or gain_flip is non-zero, write a pre-oriented gain_relion.mrc for Bayesian Polishing
    (matching src/motioncorr_runner.cpp:1735-1767, since RELION's Micrograph STAR has no gain-rot columns).
    """
    if not gain_path:
        return ""
    if int(gain_rot) % 4 == 0 and int(gain_flip) == 0:
        return gain_path
    import mrcfile  # type: ignore

    gsrc = Path(gain_path).resolve()
    if gsrc.suffix.lower() in (".mrc", ".mrcs", ".gain"):
        with mrcfile.open(gsrc, permissive=True) as fh:
            arr = np.asarray(fh.data, dtype=np.float32)
    else:
        import tifffile  # type: ignore

        arr = np.asarray(tifffile.imread(str(gsrc)), dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if int(gain_rot) % 4:
        arr = np.rot90(arr, k=-(int(gain_rot) % 4))
    if int(gain_flip) == 1:
        arr = np.flipud(arr)
    elif int(gain_flip) == 2:
        arr = np.fliplr(arr)
    dst = out_dir / "gain_relion.mrc"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(str(dst), overwrite=True) as out:
        out.set_data(np.ascontiguousarray(arr, dtype=np.float32))
    return relion_project_relpath(dst)


def _prepare_warp_movie_links(
    movie_rows: Sequence[dict[str, str]],
    raw_links_dir: Path,
    gain_path: str,
    defect_path: str,
) -> tuple[str, str, str, dict[str, Path]]:
    """Symlink all raw movies (+ optional gain/defect) into raw_links_dir with zero data copying.

    Returns (extension_pattern, gain_rel_name, defect_rel_name, stem_to_orig_movie_path).
    """
    raw_links_dir.mkdir(parents=True, exist_ok=True)
    exts: set[str] = set()
    stem_to_orig: dict[str, Path] = {}
    prog = ProgressReporter("motion-ctf/link", len(movie_rows))
    for idx_m, row in enumerate(movie_rows, start=1):
        prog.update(idx_m)
        mrel = row.get("_rlnMicrographMovieName", "")
        if not mrel:
            continue
        src = Path(mrel).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Raw movie not found: {mrel}")
        if src.stem in stem_to_orig and stem_to_orig[src.stem].resolve() != src:
            raise ValueError(
                f"Duplicate movie stem '{src.stem}' detected ({stem_to_orig[src.stem]} vs {mrel}). "
                "Warp requires unique movie basenames across a processing folder."
            )
        exts.add(src.suffix)
        stem_to_orig[src.stem] = Path(mrel)
        dst = raw_links_dir / src.name
        if not dst.exists():
            os.symlink(src, dst)

    # Place gain/defect symlinks inside warp_meta (folder_processing) and pass resolved absolute paths
    # so both WarpTools create_settings and WarpWorker2 resolve them unambiguously from any CWD.
    meta_dir = raw_links_dir.parent
    gain_rel = ""
    if gain_path:
        gsrc = Path(gain_path).resolve()
        if not gsrc.is_file():
            raise FileNotFoundError(f"Gain reference not found: {gain_path}")
        gdst = meta_dir / f"__warp_gain{gsrc.suffix}"
        if gdst.is_symlink() or gdst.exists():
            gdst.unlink()
        os.symlink(gsrc, gdst)
        gain_rel = str(gsrc)

    defect_rel = ""
    if defect_path:
        dsrc = Path(defect_path).resolve()
        if not dsrc.is_file():
            raise FileNotFoundError(f"Defect file not found: {defect_path}")
        ddst = meta_dir / f"__warp_defects{dsrc.suffix}"
        if ddst.is_symlink() or ddst.exists():
            ddst.unlink()
        os.symlink(dsrc, ddst)
        defect_rel = str(dsrc)

    ext = next(iter(exts)) if len(exts) == 1 else ".*"
    return f"*{ext}", gain_rel, defect_rel, stem_to_orig


def emit_relion_motion_and_ctf_stars(
    *,
    movie_rows: Sequence[dict[str, str]],
    in_optics: StarBlock | None,
    warp_meta_dir: Path,
    out_dir: Path,
    bin_factor: float,
    dose_per_frame: float,
    pre_exposure: float,
    gain_path: str,
    gain_rot: int = 0,
    gain_flip: int = 0,
    defect_path: str,
    eer_grouping: int,
    start_frame: int = 1,
    write_ctf_star: bool = True,
) -> tuple[Path, Path | None, Path, dict[str, Any]]:
    """Translate Warp XMLs + average/*.mrc into standard RELION-5 MotionCorr + Polishing + CTF STARs."""
    movies_out_dir = out_dir / "Movies"
    movies_out_dir.mkdir(parents=True, exist_ok=True)
    polishing_gain_path = _prepare_polishing_gain(gain_path, gain_rot, gain_flip, out_dir)

    opt_by_id = {r.get("_rlnOpticsGroup", "1"): r for r in (in_optics.rows if in_optics else [])}

    # Build output optics block with _rlnMicrographPixelSize = orig_px * bin_factor
    out_opt_rows: list[dict[str, str]] = []
    if in_optics and in_optics.rows:
        out_opt_cols = list(in_optics.columns)
        if "_rlnMicrographPixelSize" not in out_opt_cols:
            out_opt_cols.append("_rlnMicrographPixelSize")
        for r in in_optics.rows:
            nr = dict(r)
            orig_px = float(nr.get("_rlnMicrographOriginalPixelSize", "1.0") or 1.0)
            nr["_rlnMicrographPixelSize"] = f"{orig_px * bin_factor:.6f}"
            out_opt_rows.append(nr)
        out_opt_blk = StarBlock(name="optics", columns=out_opt_cols, rows=out_opt_rows)
    else:
        out_opt_blk = make_default_optics_block(pixel_size=1.0 * bin_factor, original_pixel_size=1.0)

    corr_rows: list[dict[str, str]] = []
    ctf_rows: list[dict[str, str]] = []
    tot_motions: list[float] = []
    early_motions: list[float] = []
    defocus_ums: list[float] = []
    astigs: list[float] = []
    ctf_res: list[float] = []
    mask_pcts: list[float] = []

    prog = ProgressReporter("motion-ctf/star", len(movie_rows))
    for idx_m, row in enumerate(movie_rows, start=1):
        prog.update(idx_m)
        mrel = row.get("_rlnMicrographMovieName", "")
        stem = movie_stem(mrel)
        og = row.get("_rlnOpticsGroup", "1")
        opt = opt_by_id.get(og, {})
        orig_px = float(opt.get("_rlnMicrographOriginalPixelSize", "1.0") or 1.0)
        voltage = float(opt.get("_rlnVoltage", "300.0") or 300.0)

        avg_src = warp_meta_dir / "average" / f"{stem}.mrc"
        xml_src = warp_meta_dir / f"{stem}.xml"
        if not avg_src.is_file() or not xml_src.is_file():
            continue

        # Standard RELION micrograph path Movies/<stem>.mrc (symlink to warp_meta/average/<stem>.mrc)
        mic_link = movies_out_dir / f"{stem}.mrc"
        if not mic_link.exists():
            os.symlink(os.path.relpath(avg_src, movies_out_dir), mic_link)
        mic_rel_str = relion_project_relpath(mic_link)

        meta = read_warp_movie_xml(xml_src)
        nx, ny, n_frames = _probe_movie_dims(Path(mrel), eer_grouping=eer_grouping)
        shifts_px = meta.global_shifts_unbinned_px(n_frames=n_frames, original_pixel_size=orig_px, start_frame=start_frame)
        tot_m, early_m, late_m = meta.motion_summary_angst(n_frames=n_frames)

        # Write exact RELION Bayesian Polishing per-micrograph metadata STAR
        pol_star = movies_out_dir / f"{stem}.star"
        write_polishing_micrograph_star(
            pol_star,
            width=nx,
            height=ny,
            n_frames=n_frames,
            movie_name=mrel,
            gain_name=polishing_gain_path,
            defect_name=defect_path,
            binning=bin_factor,
            original_pixel_size=orig_px,
            dose_rate=dose_per_frame,
            pre_exposure=pre_exposure,
            voltage=voltage,
            start_frame=start_frame,
            global_shifts_px=shifts_px,
            eer_upsampling=1 if mrel.lower().endswith(".eer") else 0,
            eer_grouping=eer_grouping if mrel.lower().endswith(".eer") else 0,
        )
        pol_rel = relion_project_relpath(pol_star)

        corr_rows.append(
            {
                "_rlnMicrographName": mic_rel_str,
                "_rlnMicrographMetadata": pol_rel,
                "_rlnOpticsGroup": og,
                "_rlnAccumMotionTotal": f"{tot_m:.4f}",
                "_rlnAccumMotionEarly": f"{early_m:.4f}",
                "_rlnAccumMotionLate": f"{late_m:.4f}",
            }
        )

        du = meta.defocus_u_angst
        dv = meta.defocus_v_angst
        ctf_rows.append(
            {
                "_rlnMicrographName": mic_rel_str,
                "_rlnOpticsGroup": og,
                "_rlnDefocusU": f"{du:.2f}",
                "_rlnDefocusV": f"{dv:.2f}",
                "_rlnDefocusAngle": f"{meta.defocus_angle_deg:.2f}",
                "_rlnPhaseShift": f"{meta.phase_shift_pi * 180.0:.2f}",
                "_rlnCtfFigureOfMerit": f"{meta.ctf_fom:.4f}",
                "_rlnCtfMaxResolution": f"{meta.ctf_resolution_angst:.2f}",
            }
        )

        tot_motions.append(tot_m)
        early_motions.append(early_m)
        defocus_ums.append(meta.defocus_um)
        astigs.append(abs(du - dv))
        ctf_res.append(meta.ctf_resolution_angst)
        mask_pcts.append(meta.mask_percentage)

    corr_blk = StarBlock(
        name="micrographs",
        columns=[
            "_rlnMicrographName",
            "_rlnMicrographMetadata",
            "_rlnOpticsGroup",
            "_rlnAccumMotionTotal",
            "_rlnAccumMotionEarly",
            "_rlnAccumMotionLate",
        ],
        rows=corr_rows,
    )
    corr_star = out_dir / "corrected_micrographs.star"
    write_star_blocks(corr_star, [out_opt_blk, corr_blk])

    ctf_star: Path | None = None
    if write_ctf_star:
        ctf_blk = StarBlock(
            name="micrographs",
            columns=[
                "_rlnMicrographName",
                "_rlnOpticsGroup",
                "_rlnDefocusU",
                "_rlnDefocusV",
                "_rlnDefocusAngle",
                "_rlnPhaseShift",
                "_rlnCtfFigureOfMerit",
                "_rlnCtfMaxResolution",
            ],
            rows=ctf_rows,
        )
        ctf_star = out_dir / "micrographs_ctf.star"
        write_star_blocks(ctf_star, [out_opt_blk, ctf_blk])

    # Save sidecar manifest for zero-config downstream discovery by CtfFind / Extract / Polish
    manifest = {
        "warp_meta_dir": relion_project_relpath(warp_meta_dir),
        "n_micrographs": len(corr_rows),
        "bin_factor": bin_factor,
        "dose_per_frame": dose_per_frame,
        "gain_path": gain_path,
        "gain_rot": int(gain_rot),
        "gain_flip": int(gain_flip),
        "defect_path": defect_path,
    }
    (warp_meta_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    pdf_path = write_motion_ctf_pdf(
        out_dir / "logfile.pdf",
        title=f"RELION-5 Neon Warp Motion + CTF ({len(corr_rows)} micrographs)",
        total_motion=tot_motions,
        early_motion=early_motions,
        defocus_um=defocus_ums,
        astig_angst=astigs,
        ctf_res_angst=ctf_res,
        mask_pct=mask_pcts,
    )
    return corr_star, ctf_star, pdf_path, manifest


def discover_warp_meta_dir(in_star: Path, explicit: str | None = None) -> Path | None:
    """Auto-discover warp_meta/ from an explicit path or from an input micrographs STAR file."""
    if explicit:
        p = Path(explicit)
        if p.is_dir():
            return p
        if p.is_file():
            return p.parent
    # 1. Sibling warp_meta next to STAR file
    sib = in_star.parent / "warp_meta"
    if sib.is_dir():
        return sib
    # 2. Trace first micrograph symlink back into MotionCorr/jobXXX/warp_meta
    try:
        blks = read_star_blocks(in_star)
        tbl = get_primary_table(blks, ("micrographs", "movies", ""))
        if tbl and tbl.rows:
            first_mic = Path(tbl.rows[0].get("_rlnMicrographName", ""))
            # Check parent job dir of micrograph
            for anc in [first_mic.parent, first_mic.parent.parent]:
                if (anc / "warp_meta").is_dir():
                    return anc / "warp_meta"
            # Follow symlink
            if first_mic.is_symlink():
                real = first_mic.resolve()
                if real.parent.name == "average" and real.parent.parent.is_dir():
                    return real.parent.parent
    except Exception:
        pass
    return None


def run_motion_ctf(args: argparse.Namespace) -> int:
    """Run WarpTools fs_motion_and_ctf inside a standard RELION MotionCorr/jobXXX/ folder."""
    in_movies = Path(args.in_movies)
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
    if args.neon_dry_run:
        print(
            json.dumps(
                {
                    "subcommand": "motion-ctf",
                    "in_movies": str(in_movies),
                    "out_dir": str(out_dir),
                    "warp_tools": caps.warp_tools,
                    "dose_per_frame": args.dose_per_frame,
                    "mask_ctf": args.mask_ctf,
                },
                indent=2,
            )
        )
        return 0

    if not caps.warp_tools:
        raise RuntimeError("WarpTools binary not found. Run ./neon_tools/warp/install_warp_env.sh first.")

    blocks = read_star_blocks(in_movies)
    opt_blk = blocks.get("optics")
    mov_blk = get_primary_table(blocks, ("movies", "micrographs", ""))
    if mov_blk is None or not mov_blk.rows:
        raise ValueError(f"No movies found in {in_movies}")

    o0 = opt_blk.rows[0] if (opt_blk and opt_blk.rows) else {}
    orig_px = float(o0.get("_rlnMicrographOriginalPixelSize", "1.0") or 1.0)
    voltage = float(o0.get("_rlnVoltage", "300.0") or 300.0)
    cs = float(o0.get("_rlnSphericalAberration", "2.7") or 2.7)
    amp = float(o0.get("_rlnAmplitudeContrast", "0.07") or 0.07)

    raw_links = warp_meta / "raw_links"
    ext_pat, gain_rel, defect_rel, _ = _prepare_warp_movie_links(mov_blk.rows, raw_links, args.gainref, args.defect_file)
    flip_x, flip_y, transpose = _relion_gain_flags_to_warp(args.gain_rot, args.gain_flip)
    bin_times = math.log2(max(1.0, float(args.bin_factor)))

    settings_path = warp_meta / "warp_frameseries.settings"
    # NOTE: In Warp CreateSettings, negative --exposure specifies per-frame exposure (e-/A^2/frame),
    # which CreateSettings stores as positive DosePerAngstromFrame. That works identically regardless
    # of frame count!
    cs_cmd = [
        caps.warp_tools,
        "create_settings",
        "--output",
        str(settings_path),
        "--folder_data",
        str(raw_links.resolve()),
        "--folder_processing",
        str(warp_meta.resolve()),
        "--extension",
        ext_pat,
        "--angpix",
        f"{orig_px:.6f}",
        "--exposure",
        f"{-abs(float(args.dose_per_frame)):.6f}",
    ]
    if bin_times > 1e-6:
        cs_cmd.extend(["--bin", f"{bin_times:.6f}"])
    if gain_rel:
        cs_cmd.extend(["--gain_path", gain_rel])
        if flip_x:
            cs_cmd.append("--gain_flip_x")
        if flip_y:
            cs_cmd.append("--gain_flip_y")
        if transpose:
            cs_cmd.append("--gain_transpose")
    if defect_rel:
        cs_cmd.extend(["--defects_path", defect_rel])
    if ext_pat.lower().endswith(".eer"):
        # RELION eer_grouping = raw EER frames per fraction -> negative --eer_ngroups in WarpTools
        cs_cmd.extend(["--eer_ngroups", str(-abs(int(args.eer_grouping)))])

    gpu_ids = [g.logical_index for g in caps.gpus]
    perdevice = choose_safe_perdevice(caps.gpus, len(mov_blk.rows), "motion_ctf", args.perdevice)

    with TelemetryTracker("motion_ctf", task_dir_local=caps.has_task_dir) as tel:
        print(f"[relion_warp motion-ctf] [Stage 1/3] Writing Warp settings for {len(mov_blk.rows)} movie(s)...", flush=True)
        p_cs = run_subprocess_checked(cs_cmd, env=_sanitized_env())
        if p_cs.returncode != 0:
            raise RuntimeError(f"WarpTools create_settings failed (rc={p_cs.returncode})")

        with local_task_dir(args.scratch_dir, prefix="warp_mc_q_") as qdir:
            mc_cmd = [
                caps.warp_tools,
                "fs_motion_and_ctf",
                "--settings",
                str(settings_path),
                "--m_grid",
                args.m_grid,
                "--c_window",
                str(int(args.c_window)),
                "--c_range_min",
                f"{args.c_range_min:.3f}",
                "--c_range_max",
                f"{args.c_range_max:.3f}",
                "--c_defocus_min",
                f"{args.c_defocus_min:.3f}",
                "--c_defocus_max",
                f"{args.c_defocus_max:.3f}",
                "--c_voltage",
                f"{int(round(voltage))}",
                "--c_cs",
                f"{cs:.4f}",
                "--c_amplitude",
                f"{amp:.4f}",
                "--out_averages",
                "--out_skip_first",
                str(int(args.skip_first)),
                "--out_skip_last",
                str(int(args.skip_last)),
                "--perdevice",
                str(int(perdevice)),
            ]
            if args.c_grid:
                # Warp main uses XxY; older dev41 accepts XxYx1 or XxY
                cg = args.c_grid.strip()
                if not caps.has_stack_resident and cg.count("x") == 1:
                    cg = f"{cg}x1"
                mc_cmd.extend(["--c_grid", cg])
            if args.c_fit_phase:
                mc_cmd.append("--c_fit_phase")
            if args.out_halves:
                mc_cmd.append("--out_average_halves")
            if gpu_ids:
                mc_cmd.append("--device_list")
                mc_cmd.extend(str(g) for g in gpu_ids)
            if caps.has_task_dir:
                mc_cmd.extend(["--task_dir", str(qdir)])

            print(
                f"[relion_warp motion-ctf] [Stage 2/3] Running WarpTools fs_motion_and_ctf "
                f"({len(mov_blk.rows)} movie(s), perdevice={perdevice})...",
                flush=True,
            )
            p_mc = run_subprocess_checked(mc_cmd, env=_sanitized_env())
            if p_mc.returncode != 0 and perdevice > 1:
                # Safe OOM fallback to --perdevice 1
                print("[relion_warp motion-ctf] Retrying fs_motion_and_ctf with --perdevice 1...", flush=True)
                idx_pd = mc_cmd.index("--perdevice") + 1
                mc_cmd[idx_pd] = "1"
                p_mc = run_subprocess_checked(mc_cmd, env=_sanitized_env())
            if p_mc.returncode != 0:
                raise RuntimeError(f"WarpTools fs_motion_and_ctf failed (rc={p_mc.returncode})")

        print(f"[relion_warp motion-ctf] [Stage 3/3] Translating Warp XMLs to RELION-5 STARs & Polishing metadata...", flush=True)
        corr_star, ctf_star, pdf_path, _ = emit_relion_motion_and_ctf_stars(
            movie_rows=mov_blk.rows,
            in_optics=opt_blk,
            warp_meta_dir=warp_meta,
            out_dir=out_dir,
            bin_factor=float(args.bin_factor),
            dose_per_frame=float(args.dose_per_frame),
            pre_exposure=float(args.pre_exposure),
            gain_path=args.gainref,
            gain_rot=int(args.gain_rot),
            gain_flip=int(args.gain_flip),
            defect_path=args.defect_file,
            eer_grouping=int(args.eer_grouping),
            start_frame=int(args.skip_first) + 1,
            write_ctf_star=True,
        )

        # Optional contaminant-masked CTF re-estimation immediately after Motion+CTF!
        if args.mask_ctf:
            ctf_args = argparse.Namespace(
                in_mics=str(corr_star),
                out_dir=str(out_dir / "masked_ctf_pass"),
                reuse_from_warp=False,
                warp_meta_dir=str(warp_meta),
                mask_ctf=True,
                masks_star=None,
                mask_dir=None,
                mask_engine="boxnet3",
                boxnet3_model=args.boxnet3_model,
                boxnet2_model=args.boxnet2_model,
                feather_angst=40.0,
                fill_mode="mean",
                c_grid=args.c_grid,
                c_range_min=args.c_range_min,
                c_range_max=args.c_range_max,
                c_defocus_min=args.c_defocus_min,
                c_defocus_max=args.c_defocus_max,
                c_window=args.c_window,
                c_fit_phase=args.c_fit_phase,
                ctffind_exe=None,
                nr_threads=4,
                warp_bin=args.warp_bin,
                gpu=args.gpu,
                perdevice=args.perdevice,
                scratch_dir=args.scratch_dir,
                pipeline_control=None,
                neon_dry_run=False,
                telemetry_json=None,
            )
            rc_m = run_ctf(ctf_args)
            if rc_m == 0:
                # Re-emit micrographs_ctf.star & logfile.pdf from the updated masked-CTF XMLs
                corr_star, ctf_star, pdf_path, _ = emit_relion_motion_and_ctf_stars(
                    movie_rows=mov_blk.rows,
                    in_optics=opt_blk,
                    warp_meta_dir=warp_meta,
                    out_dir=out_dir,
                    bin_factor=float(args.bin_factor),
                    dose_per_frame=float(args.dose_per_frame),
                    pre_exposure=float(args.pre_exposure),
                    gain_path=args.gainref,
                    gain_rot=int(args.gain_rot),
                    gain_flip=int(args.gain_flip),
                    defect_path=args.defect_file,
                    eer_grouping=int(args.eer_grouping),
                    start_frame=int(args.skip_first) + 1,
                    write_ctf_star=True,
                )

    mc_nodes = [
        (relion_project_relpath(corr_star), "MicrographGroupMetadata.star.relion.motioncorr"),
        (relion_project_relpath(pdf_path), "LogFile.pdf.relion.motioncorr"),
    ]
    if ctf_star and ctf_star.is_file():
        mc_nodes.insert(1, (relion_project_relpath(ctf_star), "MicrographGroupMetadata.star.relion.ctf"))
    write_output_nodes_star(out_dir, mc_nodes)
    if args.telemetry_json:
        Path(args.telemetry_json).write_text(json.dumps(tel.to_dict(), indent=2), encoding="utf-8")
    print(f"[relion_warp motion-ctf] Done: {corr_star} + {ctf_star} ({tel.wall_seconds:.1f}s)")
    return 0


def run_ctf(args: argparse.Namespace) -> int:
    """Warp CTF job: (1) zero-cost reuse from Warp MotionCorr, (2) standalone fs_ctf, or (3) masked CTF."""
    in_mics = Path(args.in_mics)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.neon_dry_run:
        print(
            json.dumps(
                {
                    "subcommand": "ctf",
                    "in_mics": str(in_mics),
                    "out_dir": str(out_dir),
                    "reuse_from_warp": args.reuse_from_warp,
                    "mask_ctf": args.mask_ctf,
                    "ctffind_exe": args.ctffind_exe,
                },
                indent=2,
            )
        )
        return 0

    blocks = read_star_blocks(in_mics)
    opt_blk = blocks.get("optics")
    mic_blk = get_primary_table(blocks, ("micrographs", "movies", ""))
    if mic_blk is None or not mic_blk.rows:
        raise ValueError(f"No micrographs found in {in_mics}")

    warp_meta = discover_warp_meta_dir(in_mics, args.warp_meta_dir)

    # Mode 1: Zero-recompute (<0.2 s) reuse from existing Warp Motion+CTF XMLs!
    if args.reuse_from_warp and not args.mask_ctf:
        if warp_meta is None:
            raise RuntimeError(
                f"Could not locate warp_meta/ from {in_mics}. Pass --warp-meta-dir or disable --reuse-from-warp."
            )
        with TelemetryTracker("ctf_reuse", task_dir_local=True) as tel:
            ctf_rows: list[dict[str, str]] = []
            defocus_ums: list[float] = []
            astigs: list[float] = []
            ctf_res: list[float] = []
            mask_pcts: list[float] = []
            for row in mic_blk.rows:
                mname = row.get("_rlnMicrographName", "")
                stem = movie_stem(mname)
                xml_p = warp_meta / f"{stem}.xml"
                if not xml_p.is_file():
                    continue
                meta = read_warp_movie_xml(xml_p)
                du, dv = meta.defocus_u_angst, meta.defocus_v_angst
                out_row = dict(row)
                out_row.update(
                    {
                        "_rlnDefocusU": f"{du:.2f}",
                        "_rlnDefocusV": f"{dv:.2f}",
                        "_rlnDefocusAngle": f"{meta.defocus_angle_deg:.2f}",
                        "_rlnPhaseShift": f"{meta.phase_shift_pi * 180.0:.2f}",
                        "_rlnCtfFigureOfMerit": f"{meta.ctf_fom:.4f}",
                        "_rlnCtfMaxResolution": f"{meta.ctf_resolution_angst:.2f}",
                    }
                )
                ctf_rows.append(out_row)
                defocus_ums.append(meta.defocus_um)
                astigs.append(abs(du - dv))
                ctf_res.append(meta.ctf_resolution_angst)
                mask_pcts.append(meta.mask_percentage)

            cols = list(mic_blk.columns)
            for c in ("_rlnDefocusU", "_rlnDefocusV", "_rlnDefocusAngle", "_rlnPhaseShift", "_rlnCtfFigureOfMerit", "_rlnCtfMaxResolution"):
                if c not in cols:
                    cols.append(c)
            ctf_star = out_dir / "micrographs_ctf.star"
            out_blks = ([opt_blk] if opt_blk else []) + [StarBlock(name="micrographs", columns=cols, rows=ctf_rows)]
            write_star_blocks(ctf_star, out_blks)
            pdf_path = write_motion_ctf_pdf(
                out_dir / "logfile.pdf",
                title=f"RELION-5 Neon Warp CTF Reuse ({len(ctf_rows)} micrographs)",
                total_motion=[],
                early_motion=[],
                defocus_um=defocus_ums,
                astig_angst=astigs,
                ctf_res_angst=ctf_res,
                mask_pct=mask_pcts,
            )
            write_output_nodes_star(
                out_dir,
                [
                    (relion_project_relpath(ctf_star), "MicrographGroupMetadata.star.relion.ctf"),
                    (relion_project_relpath(pdf_path), "LogFile.pdf.relion.ctffind"),
                ],
            )
        if args.telemetry_json:
            Path(args.telemetry_json).write_text(json.dumps(tel.to_dict(), indent=2), encoding="utf-8")
        print(f"[relion_warp ctf] Reused Warp CTF for {len(ctf_rows)} micrographs in {tel.wall_seconds:.2f}s -> {ctf_star}")
        return 0

    # Mode 2: Contaminant-Masked CTF (for CTFFIND 5.0.2/4 OR Warp fs_ctf!)
    if args.mask_ctf:
        from .boxnet_mask import run_ctf_restore, run_mask_micrographs

        mask_stage_dir = out_dir / "warp_masked_mics"
        mm_args = argparse.Namespace(
            in_mics=str(in_mics),
            out_dir=str(mask_stage_dir),
            masks_star=args.masks_star,
            mask_dir=args.mask_dir or (str(warp_meta / "mask") if warp_meta and (warp_meta / "mask").is_dir() else None),
            generate_if_missing=True,
            mask_engine=args.mask_engine,
            boxnet3_model=args.boxnet3_model,
            boxnet2_model=args.boxnet2_model,
            feather_angst=args.feather_angst,
            fill_mode=args.fill_mode,
            max_mask_pct=95.0,
            workers=args.nr_threads,
            warp_bin=args.warp_bin,
            gpu=args.gpu,
            perdevice=args.perdevice,
            scratch_dir=args.scratch_dir,
            pipeline_control=None,
            neon_dry_run=False,
            telemetry_json=None,
        )
        rc = run_mask_micrographs(mm_args)
        if rc != 0:
            return rc

        masked_star = mask_stage_dir / "masked_micrographs.star"
        mask_map_json = mask_stage_dir / "mask_map.json"

        # 2a. If CTFFIND executable requested, run RELION relion_run_ctffind on masked micrographs then restore paths!
        if args.ctffind_exe:
            relion_bin_dir = Path(os.environ.get("RELION_NEON_BIN_DIR", ""))
            run_ctffind_bin = (relion_bin_dir / "relion_run_ctffind") if (relion_bin_dir / "relion_run_ctffind").is_file() else Path(shutil.which("relion_run_ctffind") or "relion_run_ctffind")
            cmd = [
                str(run_ctffind_bin),
                "--i",
                str(masked_star),
                "--o",
                str(out_dir) + "/",
                "--Box",
                str(int(args.c_window)),
                "--ResMin",
                f"{args.c_range_min:.2f}",
                "--ResMax",
                f"{args.c_range_max:.2f}",
                "--dFMin",
                f"{args.c_defocus_min * 1e4:.1f}",
                "--dFMax",
                f"{args.c_defocus_max * 1e4:.1f}",
                "--FStep",
                "500",
                "--dAst",
                "100",
                "--ctffind_exe",
                str(args.ctffind_exe),
                "--ctfWin",
                "-1",
                "--is_ctffind4",
                "--fast_search",
                "--j",
                str(int(args.nr_threads)),
            ]
            if args.c_fit_phase:
                cmd.append("--do_phaseshift")
            print(f"[relion_warp ctf] Running relion_run_ctffind on contaminant-masked micrographs...", flush=True)
            p = run_subprocess_checked(cmd, env=_sanitized_env())
            if p.returncode != 0:
                shutil.rmtree(mask_stage_dir / "masked_mics", ignore_errors=True)
                raise RuntimeError(f"relion_run_ctffind on masked micrographs failed (rc={p.returncode})")
            rest_args = argparse.Namespace(
                ctf_star=str(out_dir / "micrographs_ctf.star"),
                mask_map=str(mask_map_json),
                out_star=None,
                cleanup_masked=True,
                pipeline_control=None,
            )
            run_ctf_restore(rest_args)
            write_output_nodes_star(
                out_dir,
                [
                    (relion_project_relpath(out_dir / "micrographs_ctf.star"), "MicrographGroupMetadata.star.relion.ctf"),
                    (relion_project_relpath(out_dir / "logfile.pdf"), "LogFile.pdf.relion.ctffind"),
                ],
            )
            return 0

        # 2b. Warp fs_ctf on softly masked 2D micrographs -> update warp_meta XMLs + emit micrographs_ctf.star!
        caps = probe_warp_environment(explicit_bin=args.warp_bin, gpu_ids=args.gpu)
        if not caps.warp_tools:
            raise RuntimeError("WarpTools not found for Warp masked CTF estimation.")
        m_warp = out_dir / "warp_masked_ctf_meta"
        m_warp.mkdir(parents=True, exist_ok=True)
        o0 = opt_blk.rows[0] if (opt_blk and opt_blk.rows) else {}
        apix = float(o0.get("_rlnMicrographPixelSize") or o0.get("_rlnMicrographOriginalPixelSize") or 1.0)
        voltage = float(o0.get("_rlnVoltage", "300.0") or 300.0)
        cs = float(o0.get("_rlnSphericalAberration", "2.7") or 2.7)
        amp = float(o0.get("_rlnAmplitudeContrast", "0.07") or 0.07)

        settings_m = m_warp / "masked_ctf.settings"
        write_warp_settings_xml(
            settings_m,
            data_folder=str((mask_stage_dir / "masked_mics").resolve()),
            processing_folder=str(m_warp.resolve()),
            extension="*.mrc",
            pixel_size=apix,
            bin_times=0.0,
        )
        gpu_ids = [g.logical_index for g in caps.gpus]
        perdevice = choose_safe_perdevice(caps.gpus, len(mic_blk.rows), "ctf", args.perdevice)
        try:
            with local_task_dir(args.scratch_dir, prefix="warp_mctf_q_") as qdir:
                cmd = [
                    caps.warp_tools,
                    "fs_ctf",
                    "--settings",
                    str(settings_m),
                    "--window",
                    str(int(args.c_window)),
                    "--range_min",
                    f"{args.c_range_min:.3f}",
                    "--range_max",
                    f"{args.c_range_max:.3f}",
                    "--defocus_min",
                    f"{args.c_defocus_min:.3f}",
                    "--defocus_max",
                    f"{args.c_defocus_max:.3f}",
                    "--voltage",
                    f"{int(round(voltage))}",
                    "--cs",
                    f"{cs:.4f}",
                    "--amplitude",
                    f"{amp:.4f}",
                    "--perdevice",
                    str(int(perdevice)),
                ]
                if args.c_grid:
                    cg = args.c_grid.strip()
                    if not caps.has_stack_resident and cg.count("x") == 1:
                        cg = f"{cg}x1"
                    cmd.extend(["--grid", cg])
                if args.c_fit_phase:
                    cmd.append("--fit_phase")
                if gpu_ids:
                    cmd.append("--device_list")
                    cmd.extend(str(g) for g in gpu_ids)
                if caps.has_task_dir:
                    cmd.extend(["--task_dir", str(qdir)])
                print(
                    f"[relion_warp ctf] Running WarpTools fs_ctf on {len(mic_blk.rows)} contaminant-masked micrograph(s)...",
                    flush=True,
                )
                p = run_subprocess_checked(cmd, env=_sanitized_env())
                if p.returncode != 0:
                    raise RuntimeError(f"WarpTools fs_ctf (masked) failed (rc={p.returncode})")
        finally:
            shutil.rmtree(mask_stage_dir / "masked_mics", ignore_errors=True)

        # Read masked CTF fits; only update warp_meta XMLs when warp_meta lives inside THIS job dir
        # (never mutate an upstream MotionCorr/jobXXX directory in-place!)
        can_update_xml = bool(warp_meta and str(warp_meta.resolve()).startswith(str(out_dir.parent.resolve())))
        mask_map_info = json.loads(mask_map_json.read_text(encoding="utf-8")) if mask_map_json.is_file() else {}
        pct_by_stem = mask_map_info.get("mask_pct_by_stem", {})
        ctf_rows = []
        defocus_ums, astigs, ctf_res, mask_pcts = [], [], [], []
        for row in mic_blk.rows:
            orig_mic = row.get("_rlnMicrographName", "")
            stem = movie_stem(orig_mic)
            mxml = m_warp / f"{stem}.xml"
            if not mxml.is_file():
                continue
            meta = read_warp_movie_xml(mxml)
            du, dv = meta.defocus_u_angst, meta.defocus_v_angst
            if can_update_xml and warp_meta and (warp_meta / f"{stem}.xml").is_file():
                update_warp_xml_ctf(
                    warp_meta / f"{stem}.xml",
                    defocus_u_angst=du,
                    defocus_v_angst=dv,
                    defocus_angle_deg=meta.defocus_angle_deg,
                    ctf_resolution_angst=meta.ctf_resolution_angst,
                    phase_shift_deg=meta.phase_shift_pi * 180.0,
                    masked_ctf_applied=True,
                )
            out_row = dict(row)
            out_row.update(
                {
                    "_rlnMicrographName": orig_mic,
                    "_rlnDefocusU": f"{du:.2f}",
                    "_rlnDefocusV": f"{dv:.2f}",
                    "_rlnDefocusAngle": f"{meta.defocus_angle_deg:.2f}",
                    "_rlnPhaseShift": f"{meta.phase_shift_pi * 180.0:.2f}",
                    "_rlnCtfFigureOfMerit": f"{meta.ctf_fom:.4f}",
                    "_rlnCtfMaxResolution": f"{meta.ctf_resolution_angst:.2f}",
                }
            )
            ctf_rows.append(out_row)
            defocus_ums.append(meta.defocus_um)
            astigs.append(abs(du - dv))
            ctf_res.append(meta.ctf_resolution_angst)
            mask_pcts.append(float(pct_by_stem.get(stem, meta.mask_percentage)))

        cols = list(mic_blk.columns)
        for c in ("_rlnDefocusU", "_rlnDefocusV", "_rlnDefocusAngle", "_rlnPhaseShift", "_rlnCtfFigureOfMerit", "_rlnCtfMaxResolution"):
            if c not in cols:
                cols.append(c)
        ctf_star = out_dir / "micrographs_ctf.star"
        write_star_blocks(ctf_star, ([opt_blk] if opt_blk else []) + [StarBlock(name="micrographs", columns=cols, rows=ctf_rows)])
        pdf_path = write_motion_ctf_pdf(
            out_dir / "logfile.pdf",
            title=f"RELION-5 Neon Warp Contaminant-Masked CTF ({len(ctf_rows)} micrographs)",
            total_motion=[],
            early_motion=[],
            defocus_um=defocus_ums,
            astig_angst=astigs,
            ctf_res_angst=ctf_res,
            mask_pct=mask_pcts,
        )
        write_output_nodes_star(
            out_dir,
            [
                (relion_project_relpath(ctf_star), "MicrographGroupMetadata.star.relion.ctf"),
                (relion_project_relpath(pdf_path), "LogFile.pdf.relion.ctffind"),
            ],
        )
        print(f"[relion_warp ctf] Contaminant-masked Warp CTF finished for {len(ctf_rows)} micrographs -> {ctf_star}")
        return 0

    # Mode 3: Standalone unmasked Warp fs_ctf on micrographs/movies
    caps = probe_warp_environment(explicit_bin=args.warp_bin, gpu_ids=args.gpu)
    if not caps.warp_tools:
        raise RuntimeError("WarpTools binary not found.")
    wmeta = out_dir / "warp_meta"
    wmeta.mkdir(parents=True, exist_ok=True)
    raw_links = wmeta / "mic_links"
    raw_links.mkdir(parents=True, exist_ok=True)
    for row in mic_blk.rows:
        mn = row.get("_rlnMicrographName", "")
        src = Path(mn).resolve()
        if src.is_file() and not (raw_links / src.name).exists():
            os.symlink(src, raw_links / src.name)
    o0 = opt_blk.rows[0] if (opt_blk and opt_blk.rows) else {}
    apix = float(o0.get("_rlnMicrographPixelSize") or o0.get("_rlnMicrographOriginalPixelSize") or 1.0)
    voltage = float(o0.get("_rlnVoltage", "300.0") or 300.0)
    cs = float(o0.get("_rlnSphericalAberration", "2.7") or 2.7)
    amp = float(o0.get("_rlnAmplitudeContrast", "0.07") or 0.07)

    settings_p = wmeta / "warp_ctf.settings"
    write_warp_settings_xml(
        settings_p,
        data_folder=str(raw_links.resolve()),
        processing_folder=str(wmeta.resolve()),
        extension="*.mrc",
        pixel_size=apix,
        bin_times=0.0,
    )
    gpu_ids = [g.logical_index for g in caps.gpus]
    perdevice = choose_safe_perdevice(caps.gpus, len(mic_blk.rows), "ctf", args.perdevice)
    with local_task_dir(args.scratch_dir, prefix="warp_ctf_q_") as qdir:
        cmd = [
            caps.warp_tools,
            "fs_ctf",
            "--settings",
            str(settings_p),
            "--window",
            str(int(args.c_window)),
            "--range_min",
            f"{args.c_range_min:.3f}",
            "--range_max",
            f"{args.c_range_max:.3f}",
            "--defocus_min",
            f"{args.c_defocus_min:.3f}",
            "--defocus_max",
            f"{args.c_defocus_max:.3f}",
            "--voltage",
            f"{int(round(voltage))}",
            "--cs",
            f"{cs:.4f}",
            "--amplitude",
            f"{amp:.4f}",
            "--perdevice",
            str(int(perdevice)),
        ]
        if args.c_grid:
            cg = args.c_grid.strip()
            if not caps.has_stack_resident and cg.count("x") == 1:
                cg = f"{cg}x1"
            cmd.extend(["--grid", cg])
        if args.c_fit_phase:
            cmd.append("--fit_phase")
        if gpu_ids:
            cmd.append("--device_list")
            cmd.extend(str(g) for g in gpu_ids)
        if caps.has_task_dir:
            cmd.extend(["--task_dir", str(qdir)])
        print(f"[relion_warp ctf] Running WarpTools fs_ctf on {len(mic_blk.rows)} micrograph(s)...", flush=True)
        p = run_subprocess_checked(cmd, env=_sanitized_env())
        if p.returncode != 0:
            raise RuntimeError(f"WarpTools fs_ctf failed (rc={p.returncode})")

    # Reuse the freshly written XMLs
    reuse_args = argparse.Namespace(**vars(args))
    reuse_args.reuse_from_warp = True
    reuse_args.mask_ctf = False
    reuse_args.warp_meta_dir = str(wmeta)
    return run_ctf(reuse_args)
