# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Flexible Warp particle extraction (--source movie|micrograph) emitting RELION-5 particles.star
ready for Class2D, Refine3D, CtfRefine, and direct Bayesian Polishing."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .env_probe import _sanitized_env, choose_safe_perdevice, probe_warp_environment
from .motion_ctf import discover_warp_meta_dir
from .perf_io import (
    ProgressReporter,
    TelemetryTracker,
    atomic_copy_file,
    check_job_aborted,
    local_task_dir,
    run_subprocess_checked,
    stage_gain_corrected_movie_streaming,
    wait_for_mrcs_ready,
)
from .star_io import (
    StarBlock,
    get_primary_table,
    make_default_optics_block,
    movie_stem,
    read_star_blocks,
    relion_project_relpath,
    write_output_nodes_star,
    write_star_blocks,
)
from .xml_bridge import read_warp_movie_xml, write_warp_settings_xml


def _find_relion_preprocess() -> Path:
    bin_dir = os.environ.get("RELION_NEON_BIN_DIR")
    if bin_dir:
        cand = Path(bin_dir) / "relion_preprocess"
        if cand.is_file():
            return cand
    found = shutil.which("relion_preprocess")
    if found:
        return Path(found)
    raise RuntimeError("Could not locate relion_preprocess binary for micrograph extraction.")


def _stage_per_micrograph_coord_stars(
    *,
    in_coords: str | None,
    in_particles: str | None,
    stage_dir: Path,
    mic_by_stem: dict[str, dict[str, str]],
) -> tuple[dict[str, list[dict[str, str]]], dict[str, str], StarBlock | None]:
    """Normalize RELION autopick.star, coords dir, or particles.star into clean per-micrograph STARs.

    Returns (rows_by_stem, original_mic_name_by_stem, input_optics_block).
    Using exact <stem>_warpcoords.star files avoids Warp <= dev41 single-STAR and _1/_10 matching bugs.
    """
    stage_dir.mkdir(parents=True, exist_ok=True)
    rows_by_stem: dict[str, list[dict[str, str]]] = {}
    in_optics: StarBlock | None = None

    if in_particles:
        blks = read_star_blocks(in_particles)
        in_optics = blks.get("optics")
        ptbl = get_primary_table(blks, ("particles", ""))
        if ptbl is None or not ptbl.rows:
            raise ValueError(f"No particles found in {in_particles}")
        for r in ptbl.rows:
            st = movie_stem(r.get("_rlnMicrographName", ""))
            if st in mic_by_stem:
                rows_by_stem.setdefault(st, []).append(dict(r))
    elif in_coords:
        cp = Path(in_coords)
        if cp.is_file():
            blks = read_star_blocks(cp)
            if "coordinate_files" in blks:
                for row in blks["coordinate_files"].rows:
                    mname = row.get("_rlnMicrographName", "")
                    cfile = Path(row.get("_rlnMicrographCoordinates", ""))
                    st = movie_stem(mname)
                    if st not in mic_by_stem or not cfile.is_file():
                        continue
                    cblks = read_star_blocks(cfile)
                    ctbl = get_primary_table(cblks, ("coordinates", ""))
                    if ctbl and ctbl.rows:
                        rows_by_stem[st] = [dict(r) for r in ctbl.rows]
            else:
                in_optics = blks.get("optics")
                ptbl = get_primary_table(blks, ("particles", "coordinates", ""))
                if ptbl:
                    for r in ptbl.rows:
                        st = movie_stem(r.get("_rlnMicrographName", ""))
                        if st in mic_by_stem:
                            rows_by_stem.setdefault(st, []).append(dict(r))
        elif cp.is_dir():
            for sf in sorted(cp.glob("*.star")):
                # Match longest stem prefix
                fname = sf.stem
                matched = None
                for st in sorted(mic_by_stem.keys(), key=len, reverse=True):
                    if fname == st or fname.startswith(st + "_"):
                        matched = st
                        break
                if matched is None:
                    continue
                cblks = read_star_blocks(sf)
                ctbl = get_primary_table(cblks, ("coordinates", "particles", ""))
                if ctbl and ctbl.rows:
                    rows_by_stem[matched] = [dict(r) for r in ctbl.rows]
        else:
            raise FileNotFoundError(f"Coordinate input not found: {in_coords}")
    else:
        raise ValueError("Specify either --coords (autopick.star) or --reextract (particles.star).")

    # Write clean per-movie STAR files with exact _rlnMicrographName = <stem>.mrc
    for st, rows in rows_by_stem.items():
        if not rows:
            continue
        cols: list[str] = []
        for r in rows:
            for k in r.keys():
                if k not in cols:
                    cols.append(k)
        if "_rlnMicrographName" not in cols:
            cols.append("_rlnMicrographName")
        clean_rows = []
        for r in rows:
            nr = dict(r)
            nr["_rlnMicrographName"] = f"{st}.mrc"
            clean_rows.append(nr)
        write_star_blocks(stage_dir / f"{st}_coords.star", [StarBlock(name="", columns=cols, rows=clean_rows)])

    orig_mic_by_stem = {st: r.get("_rlnMicrographName", f"{st}.mrc") for st, r in mic_by_stem.items()}
    return rows_by_stem, orig_mic_by_stem, in_optics


def run_extract(args: argparse.Namespace) -> int:
    """Extract particles via Warp movie-level extraction (--source movie) or fast RELION GPU (--source micrograph)."""
    in_mics = Path(args.in_mics)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    caps = probe_warp_environment(explicit_bin=args.warp_bin, gpu_ids=args.gpu)

    if args.neon_dry_run:
        print(
            json.dumps(
                {
                    "subcommand": "extract",
                    "source": args.source,
                    "in_mics": str(in_mics),
                    "in_coords": args.in_coords,
                    "in_particles": args.in_particles,
                    "out_dir": str(out_dir),
                    "box_size": args.box_size,
                    "angpix_out": args.angpix_out,
                    "flip_phases": args.flip_phases,
                    "has_gain_fix": caps.has_gain_fix,
                },
                indent=2,
            )
        )
        return 0

    mic_blks = read_star_blocks(in_mics)
    mic_opt = mic_blks.get("optics")
    mic_tbl = get_primary_table(mic_blks, ("micrographs", "movies", ""))
    if mic_tbl is None or not mic_tbl.rows:
        raise ValueError(f"No micrographs found in {in_mics}")

    mic_by_stem: dict[str, dict[str, str]] = {}
    for r in mic_tbl.rows:
        mn = r.get("_rlnMicrographName", "")
        st = movie_stem(mn)
        if st in mic_by_stem and mic_by_stem[st].get("_rlnMicrographName") != mn:
            raise ValueError(f"Duplicate micrograph stem '{st}' in {in_mics}")
        mic_by_stem[st] = r
    opt_by_id = {r.get("_rlnOpticsGroup", "1"): r for r in (mic_opt.rows if mic_opt else [])}
    first_opt = mic_opt.rows[0] if (mic_opt and mic_opt.rows) else {}
    orig_px = float(first_opt.get("_rlnMicrographOriginalPixelSize") or first_opt.get("_rlnMicrographPixelSize") or 1.0)
    mic_px = float(first_opt.get("_rlnMicrographPixelSize") or orig_px)

    # Compute target box size & output pixel size cleanly
    box_extract = int(args.box_size)
    if args.rescale and int(args.rescale) > 0 and int(args.rescale) != box_extract:
        box_out = int(args.rescale)
        angpix_out = mic_px * (box_extract / float(box_out))
    elif args.angpix_out and float(args.angpix_out) > 0:
        angpix_out = float(args.angpix_out)
        box_out = box_extract
    else:
        angpix_out = mic_px
        box_out = box_extract

    # =========================================================================
    # Mode A: Micrograph-level fast GPU extraction via RELION-5 Neon
    # =========================================================================
    if args.source == "micrograph":
        relion_pre = _find_relion_preprocess()
        cmd = [
            str(relion_pre),
            "--i",
            str(in_mics),
            "--part_dir",
            str(out_dir) + "/",
            "--part_star",
            str(out_dir / "particles.star"),
            "--extract",
            "--extract_size",
            str(box_extract),
            "--bg_radius",
            str(max(4, int(round((args.diameter / 2.0) / max(1e-6, angpix_out))))),
            "--white_dust",
            "-1",
            "--black_dust",
            "-1",
            "--j",
            str(int(args.nr_threads)),
        ]
        if args.in_particles:
            cmd.extend(["--reextract_data_star", str(args.in_particles)])
            if not args.dont_center:
                cmd.append("--recenter")
        elif args.in_coords:
            cmd.extend(["--coord_list", str(args.in_coords)])
        if not args.dont_invert:
            cmd.append("--invert_contrast")
        if not args.dont_normalize:
            cmd.append("--norm")
        if box_out != box_extract:
            cmd.extend(["--scale", str(box_out)])
        elif args.angpix_out and float(args.angpix_out) > mic_px * 1.001:
            scaled_box = max(4, int(round(box_extract * mic_px / float(args.angpix_out) / 2.0)) * 2)
            cmd.extend(["--scale", str(scaled_box)])
        if caps.gpus:
            cmd.append("--gpu")
            if args.gpu:
                cmd.append(args.gpu)

        with TelemetryTracker("extract_micrograph", task_dir_local=True) as tel:
            print(f"[relion_warp extract] Extracting particles from aligned micrographs via relion_preprocess...", flush=True)
            p = run_subprocess_checked(cmd, env=_sanitized_env())
            if p.returncode != 0:
                raise RuntimeError(f"relion_preprocess micrograph extraction failed (rc={p.returncode})")

        pstar = out_dir / "particles.star"
        write_output_nodes_star(out_dir, [(relion_project_relpath(pstar), "ParticleGroupMetadata.star.relion")])
        if args.telemetry_json:
            Path(args.telemetry_json).write_text(json.dumps(tel.to_dict(), indent=2), encoding="utf-8")
        print(f"[relion_warp extract] Micrograph extraction complete ({tel.wall_seconds:.1f}s) -> {pstar}")
        return 0

    # =========================================================================
    # Mode B: True Movie-Level Local-Motion + Dose-Weighted Extraction (WarpTools)
    # =========================================================================
    if not caps.warp_tools:
        raise RuntimeError("WarpTools binary not found for movie-level extraction.")

    warp_meta = discover_warp_meta_dir(in_mics, args.warp_meta_dir)
    if warp_meta is None:
        raise RuntimeError(
            f"Could not locate warp_meta/ from {in_mics}. Movie-level extraction requires Warp motion XMLs "
            "(run Warp Motion+CTF first, or pass --warp-meta-dir, or use --source micrograph)."
        )

    settings_candidates = [
        warp_meta / "warp_frameseries.settings",
        warp_meta / "align_and_ctf_frameseries.settings",
        warp_meta / "previous.settings",
    ]
    settings_path = next((p for p in settings_candidates if p.is_file()), None)
    if settings_path is None:
        raise FileNotFoundError(f"No Warp .settings file found in {warp_meta}")

    manifest_path = warp_meta / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    has_gain_ref = bool(manifest.get("gain_path"))

    # Stage clean per-micrograph STARs
    coord_stage = out_dir / "warp_extract_coords"
    rows_by_stem, orig_mic_by_stem, in_part_optics = _stage_per_micrograph_coord_stars(
        in_coords=args.in_coords,
        in_particles=args.in_particles,
        stage_dir=coord_stage,
        mic_by_stem=mic_by_stem,
    )
    n_total_coords = sum(len(v) for v in rows_by_stem.values())
    if n_total_coords == 0:
        raise RuntimeError("Zero matching particle coordinates found for input micrographs.")

    # Check whether <= dev41 gain-safe staging is needed
    need_gain_stage = False
    if has_gain_ref and not caps.has_gain_fix:
        if args.gain_safe_stage == "off":
            print(
                "[relion_warp extract] WARNING: --gain-safe-stage=off on WarpTools <= dev41 with gain reference! "
                "Particles will NOT be gain-corrected.",
                flush=True,
            )
        else:
            need_gain_stage = True
    elif args.gain_safe_stage == "force" and has_gain_ref:
        need_gain_stage = True

    particles_out_dir = out_dir / "Particles"
    particles_out_dir.mkdir(parents=True, exist_ok=True)
    raw_warp_star = out_dir / "warp_raw_particles.star"

    gpu_ids = [g.logical_index for g in caps.gpus]
    perdevice = choose_safe_perdevice(caps.gpus, len(rows_by_stem), "extract", args.perdevice)

    with TelemetryTracker("extract_movie", task_dir_local=caps.has_task_dir) as tel:
        with local_task_dir(args.scratch_dir, prefix="warp_ext_q_") as qdir:
            active_settings = settings_path
            active_proc_dir = warp_meta
            gain_stage_dir: Path | None = None

            if need_gain_stage:
                # Bounded micro-batch gain pre-application on local NVMe so <= dev41 never extracts raw un-gained frames!
                print(
                    "[relion_warp extract] WarpTools <= dev41 detected with gain reference; "
                    "staging gain-corrected movies in local NVMe scratch for exact movie-level extraction.",
                    flush=True,
                )
                gain_stage_dir = qdir / "gain_staged"
                raw_gdir = gain_stage_dir / "movies"
                proc_gdir = gain_stage_dir / "proc"
                raw_gdir.mkdir(parents=True, exist_ok=True)
                proc_gdir.mkdir(parents=True, exist_ok=True)

                gain_p = Path(manifest["gain_path"]).resolve()
                gain_rot = int(manifest.get("gain_rot", 0))
                gain_flip = int(manifest.get("gain_flip", 0))
                dose_pf = float(manifest.get("dose_per_frame", 1.0))
                bin_f = float(manifest.get("bin_factor", 1.0))

                gain_prog = ProgressReporter("extract/gain-stage", len(rows_by_stem))
                for idx_g, st in enumerate(rows_by_stem.keys(), start=1):
                    gain_prog.update(idx_g, st)
                    xml_src = warp_meta / f"{st}.xml"
                    if not xml_src.is_file():
                        continue
                    # Locate raw movie via raw_links or Polishing metadata
                    raw_cands = list((warp_meta / "raw_links").glob(f"{st}.*"))
                    if not raw_cands:
                        continue
                    raw_src = raw_cands[0].resolve()
                    dst_m = raw_gdir / f"{st}.mrc"
                    stage_gain_corrected_movie_streaming(
                        raw_src,
                        gain_p,
                        dst_m,
                        gain_flip_x=(gain_flip == 2),
                        gain_flip_y=(gain_flip == 1),
                        gain_rot_90=gain_rot,
                        pixel_size=orig_px,
                    )
                    shutil.copy2(xml_src, proc_gdir / f"{st}.xml")

                active_settings = proc_gdir / "gain_safe.settings"
                write_warp_settings_xml(
                    active_settings,
                    data_folder=str(raw_gdir.resolve()),
                    processing_folder=str(proc_gdir.resolve()),
                    extension="*.mrc",
                    pixel_size=orig_px,
                    bin_times=math.log2(max(1.0, bin_f)),
                    exposure_per_frame=dose_pf,
                    gain_path="",
                )
                active_proc_dir = proc_gdir

            cmd = [
                caps.warp_tools,
                "fs_export_particles",
                "--settings",
                str(active_settings),
                "--input",
                str(coord_stage),
                "--patterns",
                "*_coords.star",
                "--output",
                str(raw_warp_star),
                "--box",
                str(box_out),
                "--diameter",
                str(int(round(args.diameter))),
                "--averages",
                "--angpix_coords",
                f"{mic_px:.6f}",
                "--angpix_out",
                f"{angpix_out:.6f}",
                "--skip_first_frames",
                str(int(args.skip_first)),
                "--skip_last_frames",
                str(int(args.skip_last)),
                "--perdevice",
                str(int(perdevice)),
            ]
            if args.flip_phases:
                print(
                    "[relion_warp extract] WARNING: --flip_phases pre-flips particle phases by sign(CTF). "
                    "Standard RELION Refine3D/CtfRefine/Polish expect un-flipped particles (downstream "
                    "relion_refine requires --ctf_phase_flipped when --flip_phases is used).",
                    file=sys.stderr,
                )
                cmd.append("--flip_phases")
            if args.dont_invert:
                cmd.append("--dont_invert")
            if args.dont_normalize:
                cmd.append("--dont_normalize")
            if args.dont_center:
                cmd.append("--dont_center")
            if args.keep_ctf:
                cmd.append("--keep_ctf")
            if gpu_ids:
                cmd.append("--device_list")
                cmd.extend(str(g) for g in gpu_ids)
            if caps.has_task_dir:
                sub_q = qdir / "queue"
                sub_q.mkdir(parents=True, exist_ok=True)
                cmd.extend(["--task_dir", str(sub_q)])

            print(
                f"[relion_warp extract] Running WarpTools fs_export_particles "
                f"({n_total_coords} particles across {len(rows_by_stem)} movie(s), box={box_out})...",
                flush=True,
            )
            p = run_subprocess_checked(cmd, env=_sanitized_env())
            if p.returncode != 0 and perdevice > 1:
                print("[relion_warp extract] Retrying fs_export_particles with --perdevice 1...", flush=True)
                idx_pd = cmd.index("--perdevice") + 1
                cmd[idx_pd] = "1"
                p = run_subprocess_checked(cmd, env=_sanitized_env())
            if p.returncode != 0:
                raise RuntimeError(f"WarpTools fs_export_particles failed (rc={p.returncode})")

            # Verify every .mrcs stack is completely flushed and move cleanly into Extract/jobXXX/Particles/
            src_parts_dir = active_proc_dir / "particles"
            mrcs_prog = ProgressReporter("extract/verify-mrcs", len(rows_by_stem))
            for idx_r, (st, rows) in enumerate(rows_by_stem.items(), start=1):
                mrcs_prog.update(idx_r, st)
                if not rows:
                    continue
                src_mrcs = src_parts_dir / f"{st}.mrcs"
                ok, reason = wait_for_mrcs_ready(src_mrcs, expected_particles=len(rows), expected_box=box_out, timeout_s=30.0)
                if not ok:
                    raise RuntimeError(f"Particle stack integrity check failed for {st}: {reason}")
                dst_mrcs = particles_out_dir / f"{st}.mrcs"
                if src_mrcs.resolve() != dst_mrcs.resolve():
                    atomic_copy_file(src_mrcs, dst_mrcs)
                    try:
                        src_mrcs.unlink()
                    except OSError:
                        pass

    # Post-process Warp output STAR into strict RELION-5 (# version 50001) particles.star
    # Preserving multi-optics, exact micrograph names (for direct Polishing!), subset & pose columns,
    # and setting rlnCtfDataAreCtfPremultiplied = 0 (Warp --flip_phases is sign(CTF) only!).
    w_blks = read_star_blocks(raw_warp_star)
    w_ptbl = get_primary_table(w_blks, ("particles", ""))
    if w_ptbl is None or not w_ptbl.rows:
        raise RuntimeError(f"Warp fs_export_particles produced an empty STAR file: {raw_warp_star}")

    # Build strict RELION-5 data_optics block (preserving multi-optics from input particles or micrographs)
    src_opt = in_part_optics if (in_part_optics and in_part_optics.rows) else mic_opt
    if src_opt and src_opt.rows:
        opt_cols = list(src_opt.columns)
        for req in (
            "_rlnOpticsGroupName",
            "_rlnOpticsGroup",
            "_rlnMicrographOriginalPixelSize",
            "_rlnMicrographPixelSize",
            "_rlnVoltage",
            "_rlnSphericalAberration",
            "_rlnAmplitudeContrast",
            "_rlnImagePixelSize",
            "_rlnImageSize",
            "_rlnImageDimensionality",
            "_rlnCtfDataAreCtfPremultiplied",
        ):
            if req not in opt_cols:
                opt_cols.append(req)
        out_opt_rows = []
        for idx_o, r in enumerate(src_opt.rows, start=1):
            nr = dict(r)
            og_id = nr.get("_rlnOpticsGroup", str(idx_o))
            nr["_rlnOpticsGroup"] = og_id
            nr.setdefault("_rlnOpticsGroupName", f"opticsGroup{og_id}")
            nr["_rlnMicrographOriginalPixelSize"] = f"{float(nr.get('_rlnMicrographOriginalPixelSize', orig_px)):.6f}"
            nr["_rlnMicrographPixelSize"] = f"{float(nr.get('_rlnMicrographPixelSize', mic_px)):.6f}"
            nr["_rlnImagePixelSize"] = f"{angpix_out:.6f}"
            nr["_rlnImageSize"] = str(box_out)
            nr["_rlnImageDimensionality"] = "2"
            nr["_rlnCtfDataAreCtfPremultiplied"] = "0"
            out_opt_rows.append(nr)
        out_opt_blk = StarBlock(name="optics", columns=opt_cols, rows=out_opt_rows)
    else:
        out_opt_blk = make_default_optics_block(
            pixel_size=angpix_out,
            original_pixel_size=orig_px,
            micrograph_pixel_size=mic_px,
            image_size=box_out,
            is_particles=True,
        )

    # Rewrite particle paths -> Extract/jobXXX/Particles/<stem>.mrcs and exact _rlnMicrographName for direct Polishing.
    # Strip legacy RELION-2/3 optics columns that belong exclusively in data_optics.
    legacy_drop = {"_rlnVoltage", "_rlnSphericalAberration", "_rlnAmplitudeContrast", "_rlnDetectorPixelSize", "_rlnMagnification"}
    p_cols = [c for c in w_ptbl.columns if c not in legacy_drop]
    for req_col in ("_rlnCoordinateX", "_rlnCoordinateY", "_rlnImageName", "_rlnMicrographName", "_rlnOpticsGroup", "_rlnDefocusU", "_rlnDefocusV", "_rlnDefocusAngle", "_rlnCtfMaxResolution", "_rlnCtfFigureOfMerit"):
        if req_col not in p_cols:
            p_cols.append(req_col)

    # Load FOM & optics group per micrograph
    fom_by_stem: dict[str, str] = {}
    og_by_stem: dict[str, str] = {}
    for st, mrow in mic_by_stem.items():
        og_by_stem[st] = mrow.get("_rlnOpticsGroup", "1")
        if mrow.get("_rlnCtfFigureOfMerit"):
            fom_by_stem[st] = mrow["_rlnCtfFigureOfMerit"]
        else:
            xml_p = warp_meta / f"{st}.xml"
            if xml_p.is_file():
                fom_by_stem[st] = f"{read_warp_movie_xml(xml_p).ctf_fom:.4f}"

    final_rows: list[dict[str, str]] = []
    for row in w_ptbl.rows:
        nr = {k: v for k, v in row.items() if k not in legacy_drop}
        img_name = nr.get("_rlnImageName", "")
        if "@" in img_name:
            idx_str, stack_str = img_name.split("@", 1)
            st = movie_stem(stack_str)
            dst_mrcs = particles_out_dir / f"{st}.mrcs"
            nr["_rlnImageName"] = f"{idx_str}@{relion_project_relpath(dst_mrcs)}"
        else:
            st = movie_stem(nr.get("_rlnMicrographName", ""))

        if st in orig_mic_by_stem:
            nr["_rlnMicrographName"] = orig_mic_by_stem[st]
        if not nr.get("_rlnOpticsGroup"):
            nr["_rlnOpticsGroup"] = og_by_stem.get(st, "1")
        if not nr.get("_rlnCtfFigureOfMerit"):
            nr["_rlnCtfFigureOfMerit"] = fom_by_stem.get(st, "0.0")
        final_rows.append(nr)

    out_star = out_dir / "particles.star"
    write_star_blocks(out_star, [out_opt_blk, StarBlock(name="particles", columns=p_cols, rows=final_rows)])
    # Clean staging files
    shutil.rmtree(coord_stage, ignore_errors=True)
    try:
        raw_warp_star.unlink()
    except OSError:
        pass

    write_output_nodes_star(out_dir, [(relion_project_relpath(out_star), "ParticleGroupMetadata.star.relion")])
    if args.telemetry_json:
        Path(args.telemetry_json).write_text(json.dumps(tel.to_dict(), indent=2), encoding="utf-8")
    print(f"[relion_warp extract] Movie-level extraction complete: {len(final_rows)} particles ({tel.wall_seconds:.1f}s) -> {out_star}")
    return 0
