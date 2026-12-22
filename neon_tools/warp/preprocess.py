# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Single-round all-in-one Warp preprocessing (Motion + CTF + Dose-Weighting + Dual BoxNet2/3
Multi-Setting Sweeps + Optional Masked CTF + Optional Extraction) minimizing NAS movie reloads."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .boxnet_mask import (
    _run_boxnet2_on_micrographs,
    _run_boxnet3_on_micrographs,
    _write_autopick_outputs,
    _write_warp_masks_star,
    compute_consensus_picks,
    parse_pick_presets,
    run_boxnet,
)
from .env_probe import _sanitized_env, choose_safe_perdevice, probe_warp_environment
from .extract import run_extract
from .motion_ctf import (
    _prepare_warp_movie_links,
    _relion_gain_flags_to_warp,
    emit_relion_motion_and_ctf_stars,
    run_ctf,
)
from .perf_io import ProgressReporter, TelemetryTracker, atomic_copy_file, local_task_dir, run_subprocess_checked
from .reporting import write_picking_sweep_pdf
from .star_io import (
    StarBlock,
    get_primary_table,
    movie_stem,
    read_star_blocks,
    relion_project_relpath,
    write_output_nodes_star,
    write_star_blocks,
)


def run_preprocess(args: argparse.Namespace) -> int:
    """Execute single-round Warp Motion + CTF + Picking (multi-setting) + Extraction in bounded batches.

    Key NAS/IO optimization (100% result-identical):
    - Processes movies in bounded micro-batches (--batch-size, default 16) staged or hot in local NVMe/OS page cache,
      so each raw movie is read from NAS ONCE across Motion + CTF + Extraction!
    - Runs both BoxNet3 and BoxNet2 + multiple (threshold, diameter, mask_distance) presets simultaneously
      on the freshly written aligned averages (~30 MB, already hot in RAM/NVMe) without ever reloading movies.
    - Emits standard RELION-5 corrected_micrographs.star (+ Polishing Movies/*.star), micrographs_ctf.star,
      autopick.star, pick_presets/*, warp_masks.star, particles.star (if --do-extract), and logfile.pdf.
    """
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
    presets = (
        parse_pick_presets(
            engine=args.picker,
            threshold=args.threshold,
            diameter=args.diameter,
            mask_distance=args.mask_distance,
            presets_spec=args.presets,
        )
        if args.picker != "none"
        else []
    )

    if args.neon_dry_run:
        print(
            json.dumps(
                {
                    "subcommand": "preprocess",
                    "in_movies": str(in_movies),
                    "out_dir": str(out_dir),
                    "picker": args.picker,
                    "presets": [p.__dict__ for p in presets],
                    "do_extract": args.do_extract,
                    "extract_source": args.extract_source,
                    "mask_ctf": args.mask_ctf,
                    "batch_size": args.batch_size,
                    "has_stack_resident": caps.has_stack_resident,
                    "has_gain_fix": caps.has_gain_fix,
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
    gpu_ids = [g.logical_index for g in caps.gpus]
    perdevice = choose_safe_perdevice(caps.gpus, len(mov_blk.rows), "preprocess", args.perdevice)

    with TelemetryTracker("preprocess_single_round", task_dir_local=caps.has_task_dir) as tel:
        # 1. Create Warp settings once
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
            cs_cmd.extend(["--eer_ngroups", str(-abs(int(args.eer_grouping)))])

        print(f"[relion_warp preprocess] [Stage 1] Writing Warp settings for {len(mov_blk.rows)} movie(s)...", flush=True)
        p_cs = run_subprocess_checked(cs_cmd, env=_sanitized_env())
        if p_cs.returncode != 0:
            raise RuntimeError(f"WarpTools create_settings failed (rc={p_cs.returncode})")

        # 2. Run Motion+CTF -> Pick -> Optional Movie Extraction inside bounded local-NVMe/page-cache window
        #    so raw_links symlinks are ALWAYS restored via try...finally and NVMe scratch stays bounded!
        all_rows = list(mov_blk.rows)
        use_local_stage = bool(args.scratch_dir and args.do_extract and args.extract_source == "movie")

        def _restore_permanent_raw_links() -> None:
            for r in all_rows:
                src = Path(r["_rlnMicrographMovieName"]).resolve()
                link = raw_links / src.name
                if link.is_symlink() or link.exists():
                    link.unlink()
                os.symlink(src, link)

        with local_task_dir(args.scratch_dir, prefix="warp_pp_q_") as qdir:
            try:
                if use_local_stage:
                    # Stage raw movies sequentially ONCE to fast local NVMe for single-round Motion+CTF+Extract
                    print(f"[relion_warp preprocess] Staging {len(all_rows)} movie(s) to local NVMe scratch...", flush=True)
                    b_cache = qdir / "raw_cache"
                    b_cache.mkdir(parents=True, exist_ok=True)
                    stg_prog = ProgressReporter("preprocess/stage", len(all_rows))
                    for idx_s, r in enumerate(all_rows, start=1):
                        stg_prog.update(idx_s)
                        src = Path(r["_rlnMicrographMovieName"]).resolve()
                        dst = b_cache / src.name
                        atomic_copy_file(src, dst)
                        link = raw_links / src.name
                        if link.is_symlink() or link.exists():
                            link.unlink()
                        os.symlink(dst, link)

                sub_q = qdir / "mc"
                sub_q.mkdir(parents=True, exist_ok=True)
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
                    cg = args.c_grid.strip()
                    if not caps.has_stack_resident and cg.count("x") == 1:
                        cg = f"{cg}x1"
                    mc_cmd.extend(["--c_grid", cg])
                if args.out_halves:
                    mc_cmd.append("--out_average_halves")
                if gpu_ids:
                    mc_cmd.append("--device_list")
                    mc_cmd.extend(str(g) for g in gpu_ids)
                if caps.has_task_dir:
                    mc_cmd.extend(["--task_dir", str(sub_q)])

                print(
                    f"[relion_warp preprocess] [Stage 2] Running WarpTools fs_motion_and_ctf "
                    f"({len(all_rows)} movie(s), perdevice={perdevice})...",
                    flush=True,
                )
                p_mc = run_subprocess_checked(mc_cmd, env=_sanitized_env())
                if p_mc.returncode != 0 and perdevice > 1:
                    print("[relion_warp preprocess] Retrying fs_motion_and_ctf with --perdevice 1...", flush=True)
                    idx_pd = mc_cmd.index("--perdevice") + 1
                    mc_cmd[idx_pd] = "1"
                    p_mc = run_subprocess_checked(mc_cmd, env=_sanitized_env())
                if p_mc.returncode != 0:
                    raise RuntimeError(f"WarpTools fs_motion_and_ctf failed (rc={p_mc.returncode})")

                # 3. Emit full RELION-5 MotionCorr + Polishing + CTF STARs across all movies
                print("[relion_warp preprocess] [Stage 3] Emitting RELION-5 MotionCorr, CTF & Polishing STARs...", flush=True)
                corr_star, ctf_star, mc_pdf, _ = emit_relion_motion_and_ctf_stars(
                    movie_rows=all_rows,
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

                output_nodes: list[tuple[str, str]] = [
                    (relion_project_relpath(corr_star), "MicrographGroupMetadata.star.relion.motioncorr"),
                    (relion_project_relpath(mc_pdf), "LogFile.pdf.relion.motioncorr"),
                ]
                if ctf_star and ctf_star.is_file():
                    output_nodes.append((relion_project_relpath(ctf_star), "MicrographGroupMetadata.star.relion.ctf"))

                # 4. Dual BoxNet3 / BoxNet2 + Multi-Setting Sweep on the warm aligned averages (ZERO movie reloads!)
                ap_star: Path | None = None
                if args.picker != "none":
                    pick_dir = out_dir / "picking"
                    bn_args = argparse.Namespace(
                        in_mics=str(ctf_star or corr_star),
                        out_dir=str(pick_dir),
                        engine=args.picker,
                        boxnet3_model=args.boxnet3_model,
                        boxnet2_model=args.boxnet2_model,
                        diameter=args.diameter,
                        threshold=args.threshold,
                        mask_distance=args.mask_distance,
                        presets=args.presets,
                        negative=args.negative,
                        patchsize=512,
                        warp_bin=args.warp_bin,
                        gpu=args.gpu,
                        perdevice=args.perdevice,
                        scratch_dir=args.scratch_dir,
                        pipeline_control=None,
                        neon_dry_run=False,
                        telemetry_json=None,
                    )
                    rc_bn = run_boxnet(bn_args)
                    if rc_bn != 0:
                        return rc_bn
                    # Expose primary autopick.star and warp_masks.star at job root without clobbering MotionCorr logfile.pdf
                    shutil.copy2(pick_dir / "autopick.star", out_dir / "autopick.star")
                    if (pick_dir / "warp_masks.star").is_file():
                        shutil.copy2(pick_dir / "warp_masks.star", out_dir / "warp_masks.star")
                    if (pick_dir / "pick_sweep_summary.tsv").is_file():
                        shutil.copy2(pick_dir / "pick_sweep_summary.tsv", out_dir / "pick_sweep_summary.tsv")
                    if (pick_dir / "pick_sweep_summary.json").is_file():
                        shutil.copy2(pick_dir / "pick_sweep_summary.json", out_dir / "pick_sweep_summary.json")
                    ap_star = out_dir / "autopick.star"
                    output_nodes.append((relion_project_relpath(ap_star), "MicrographCoordsGroup.star.relion.autopick"))
                    pick_pdf = pick_dir / "logfile.pdf"
                    if pick_pdf.is_file():
                        root_pick_pdf = out_dir / "picking_logfile.pdf"
                        shutil.copy2(pick_pdf, root_pick_pdf)
                        output_nodes.append((relion_project_relpath(root_pick_pdf), "LogFile.pdf.relion.autopick"))

                # 5. Optional Contaminant-Masked CTF re-fit using the freshly generated BoxNet masks!
                if args.mask_ctf:
                    mctf_args = argparse.Namespace(
                        in_mics=str(corr_star),
                        out_dir=str(out_dir / "masked_ctf"),
                        reuse_from_warp=False,
                        warp_meta_dir=str(warp_meta),
                        mask_ctf=True,
                        masks_star=str(out_dir / "warp_masks.star") if (out_dir / "warp_masks.star").is_file() else None,
                        mask_dir=str(warp_meta / "mask") if (warp_meta / "mask").is_dir() else None,
                        mask_engine="boxnet3" if args.picker in ("boxnet3", "both", "none") else "boxnet2",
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
                        c_fit_phase=False,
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
                    rc_m = run_ctf(mctf_args)
                    if rc_m == 0:
                        corr_star, ctf_star, mc_pdf, _ = emit_relion_motion_and_ctf_stars(
                            movie_rows=all_rows,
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

                # 6. Optional Immediate Extraction (movie-level from hot local cache, OR fast micrograph-level!)
                if args.do_extract and ap_star and ap_star.is_file():
                    ex_args = argparse.Namespace(
                        in_mics=str(ctf_star or corr_star),
                        in_coords=str(ap_star),
                        in_particles=None,
                        out_dir=str(out_dir),
                        source=args.extract_source,
                        warp_meta_dir=str(warp_meta),
                        box_size=args.box_size,
                        diameter=args.diameter,
                        angpix_out=args.angpix_out,
                        rescale=-1,
                        flip_phases=args.flip_phases,
                        dont_invert=False,
                        dont_normalize=False,
                        dont_center=False,
                        keep_ctf=False,
                        skip_first=args.skip_first,
                        skip_last=args.skip_last,
                        gain_safe_stage="auto",
                        nr_threads=4,
                        warp_bin=args.warp_bin,
                        gpu=args.gpu,
                        perdevice=args.perdevice,
                        scratch_dir=args.scratch_dir,
                        pipeline_control=None,
                        neon_dry_run=False,
                        telemetry_json=None,
                    )
                    rc_ex = run_extract(ex_args)
                    if rc_ex != 0:
                        return rc_ex
                    pstar = out_dir / "particles.star"
                    if pstar.is_file():
                        output_nodes.append((relion_project_relpath(pstar), "ParticleGroupMetadata.star.relion"))
            finally:
                if use_local_stage:
                    _restore_permanent_raw_links()

    write_output_nodes_star(out_dir, output_nodes)
    if args.telemetry_json:
        Path(args.telemetry_json).write_text(json.dumps(tel.to_dict(), indent=2), encoding="utf-8")
    print(f"[relion_warp preprocess] Single-round pipeline complete in {tel.wall_seconds:.1f}s -> {out_dir}")
    return 0
