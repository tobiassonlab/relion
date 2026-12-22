# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Direct import of external Windows Warp 1.0.9 or standalone Linux WarpTools folders into RELION-5
for immediate Refine3D, CtfRefine, and Bayesian Polishing with zero forced re-extraction."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .motion_ctf import _probe_movie_dims
from .perf_io import ProgressReporter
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
from .xml_bridge import read_warp_movie_xml


def run_import_polish(args: argparse.Namespace) -> int:
    """Import an external Warp folder (*.xml + average/*.mrc) + raw movies directly into RELION-5 Polishing."""
    warp_dir = Path(args.warp_dir).resolve()
    movies_dir = Path(args.movies_dir).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    movies_out = out_dir / "Movies"
    movies_out.mkdir(parents=True, exist_ok=True)

    if args.neon_dry_run:
        print(
            json.dumps(
                {
                    "subcommand": "import-polish",
                    "warp_dir": str(warp_dir),
                    "movies_dir": str(movies_dir),
                    "out_dir": str(out_dir),
                    "in_particles": args.in_particles,
                },
                indent=2,
            )
        )
        return 0

    xml_files = sorted(warp_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No Warp per-movie .xml files found in {warp_dir}")

    # Index raw movies by stem
    movie_by_stem: dict[str, Path] = {}
    for ext in ("*.tif", "*.tiff", "*.mrc", "*.mrcs", "*.eer"):
        for mf in movies_dir.glob(ext):
            movie_by_stem.setdefault(mf.stem, mf)

    orig_px = float(args.angpix)
    bin_f = float(args.bin_factor)
    mic_px = orig_px * bin_f
    opt_blk = make_default_optics_block(
        pixel_size=mic_px,
        original_pixel_size=orig_px,
        voltage=float(args.voltage),
        cs=float(args.cs),
        amplitude_contrast=float(args.amplitude_contrast),
        micrograph_pixel_size=mic_px,
        is_particles=False,
    )

    corr_rows = []
    ctf_rows = []
    mic_rel_by_stem: dict[str, str] = {}
    tot_motions, early_motions, defocus_ums, astigs, ctf_res, mask_pcts = [], [], [], [], [], []

    prog_ip = ProgressReporter("import-polish", len(xml_files))
    for idx_x, xml_p in enumerate(xml_files, start=1):
        prog_ip.update(idx_x, xml_p.stem)
        stem = xml_p.stem
        raw_movie = movie_by_stem.get(stem)
        if raw_movie is None:
            continue
        avg_src = warp_dir / "average" / f"{stem}.mrc"
        if not avg_src.is_file():
            continue

        mic_link = movies_out / f"{stem}.mrc"
        if not mic_link.exists():
            os.symlink(avg_src, mic_link)
        mic_rel = relion_project_relpath(mic_link)
        mic_rel_by_stem[stem] = mic_rel

        meta = read_warp_movie_xml(xml_p)
        nx, ny, n_frames = _probe_movie_dims(raw_movie)
        if args.n_frames and args.n_frames > 0:
            n_frames = int(args.n_frames)
        shifts_px = meta.global_shifts_unbinned_px(n_frames=n_frames, original_pixel_size=orig_px, start_frame=1)
        tot_m, early_m, late_m = meta.motion_summary_angst(n_frames=n_frames)

        pol_star = movies_out / f"{stem}.star"
        write_polishing_micrograph_star(
            pol_star,
            width=nx,
            height=ny,
            n_frames=n_frames,
            movie_name=relion_project_relpath(raw_movie),
            gain_name=relion_project_relpath(args.gainref) if args.gainref else "",
            defect_name=relion_project_relpath(args.defect_file) if args.defect_file else "",
            binning=bin_f,
            original_pixel_size=orig_px,
            dose_rate=float(args.dose_per_frame),
            pre_exposure=float(args.pre_exposure),
            voltage=float(args.voltage),
            start_frame=1,
            global_shifts_px=shifts_px,
        )
        corr_rows.append(
            {
                "_rlnMicrographName": mic_rel,
                "_rlnMicrographMetadata": relion_project_relpath(pol_star),
                "_rlnOpticsGroup": "1",
                "_rlnAccumMotionTotal": f"{tot_m:.4f}",
                "_rlnAccumMotionEarly": f"{early_m:.4f}",
                "_rlnAccumMotionLate": f"{late_m:.4f}",
            }
        )
        du, dv = meta.defocus_u_angst, meta.defocus_v_angst
        ctf_rows.append(
            {
                "_rlnMicrographName": mic_rel,
                "_rlnOpticsGroup": "1",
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

    if not corr_rows:
        raise RuntimeError(f"No matching XML + average/*.mrc + raw movies found between {warp_dir} and {movies_dir}")

    corr_star = out_dir / "corrected_micrographs.star"
    write_star_blocks(
        corr_star,
        [
            opt_blk,
            StarBlock(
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
            ),
        ],
    )
    ctf_star = out_dir / "micrographs_ctf.star"
    write_star_blocks(
        ctf_star,
        [
            opt_blk,
            StarBlock(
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
            ),
        ],
    )
    pdf_path = write_motion_ctf_pdf(
        out_dir / "logfile.pdf",
        title=f"RELION-5 Neon Warp Import for Polishing ({len(corr_rows)} micrographs)",
        total_motion=tot_motions,
        early_motion=early_motions,
        defocus_um=defocus_ums,
        astig_angst=astigs,
        ctf_res_angst=ctf_res,
        mask_pct=mask_pcts,
    )

    nodes = [
        (relion_project_relpath(corr_star), "MicrographGroupMetadata.star.relion.motioncorr"),
        (relion_project_relpath(ctf_star), "MicrographGroupMetadata.star.relion.ctf"),
        (relion_project_relpath(pdf_path), "LogFile.pdf.relion.motioncorr"),
    ]

    # Optionally upgrade an external legacy or v2 Warp particles.star to full RELION-5 matched to corrected_micrographs.star
    if args.in_particles:
        p_in = Path(args.in_particles)
        p_blks = read_star_blocks(p_in)
        p_opt = p_blks.get("optics")
        p_tbl = get_primary_table(p_blks, ("particles", ""))
        if p_tbl is None or not p_tbl.rows:
            raise ValueError(f"No particles found in {p_in}")

        # Determine image pixel size & box size from optics or first .mrcs header
        img_px = mic_px
        img_sz = 0
        if p_opt and p_opt.rows:
            img_px = float(p_opt.rows[0].get("_rlnImagePixelSize", img_px) or img_px)
            img_sz = int(float(p_opt.rows[0].get("_rlnImageSize", "0") or 0))
        elif p_tbl.rows[0].get("_rlnDetectorPixelSize") and p_tbl.rows[0].get("_rlnMagnification"):
            dp = float(p_tbl.rows[0]["_rlnDetectorPixelSize"])
            mag = float(p_tbl.rows[0]["_rlnMagnification"])
            if mag > 0:
                img_px = dp * 1e4 / mag

        if img_sz <= 0:
            first_img = p_tbl.rows[0].get("_rlnImageName", "")
            if "@" in first_img:
                mrcs_rel = first_img.split("@", 1)[1]
                for cand in (p_in.parent / mrcs_rel, Path(mrcs_rel)):
                    if cand.is_file():
                        import numpy as np

                        with open(cand, "rb") as fh:
                            hdr = np.frombuffer(fh.read(1024), dtype=np.int32)
                        img_sz = int(hdr[0])
                        break

        # Preserve multi-optics data_optics if present; otherwise synthesize single RELION-5 optics group
        if p_opt and p_opt.rows:
            opt_cols = list(p_opt.columns)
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
            for idx_o, orow in enumerate(p_opt.rows, start=1):
                nr = dict(orow)
                og_id = nr.get("_rlnOpticsGroup", str(idx_o))
                nr["_rlnOpticsGroup"] = og_id
                nr.setdefault("_rlnOpticsGroupName", f"opticsGroup{og_id}")
                nr["_rlnMicrographOriginalPixelSize"] = f"{float(nr.get('_rlnMicrographOriginalPixelSize', orig_px)):.6f}"
                nr["_rlnMicrographPixelSize"] = f"{float(nr.get('_rlnMicrographPixelSize', mic_px)):.6f}"
                nr.setdefault("_rlnVoltage", f"{float(args.voltage):.6f}")
                nr.setdefault("_rlnSphericalAberration", f"{float(args.cs):.6f}")
                nr.setdefault("_rlnAmplitudeContrast", f"{float(args.amplitude_contrast):.6f}")
                nr["_rlnImagePixelSize"] = f"{float(nr.get('_rlnImagePixelSize', img_px)):.6f}"
                nr["_rlnImageSize"] = str(int(float(nr.get("_rlnImageSize", img_sz) or img_sz)))
                nr["_rlnImageDimensionality"] = "2"
                nr["_rlnCtfDataAreCtfPremultiplied"] = "0"
                out_opt_rows.append(nr)
            out_p_opt = StarBlock(name="optics", columns=opt_cols, rows=out_opt_rows)
        else:
            out_p_opt = make_default_optics_block(
                pixel_size=img_px,
                original_pixel_size=orig_px,
                micrograph_pixel_size=mic_px,
                voltage=float(args.voltage),
                cs=float(args.cs),
                amplitude_contrast=float(args.amplitude_contrast),
                image_size=img_sz,
                is_particles=True,
            )

        # Symlink external .mrcs stacks into out_dir/Particles/ so relative _rlnImageName paths always resolve!
        parts_link_dir = out_dir / "Particles"
        parts_link_dir.mkdir(parents=True, exist_ok=True)
        linked_stacks: dict[str, str] = {}

        # Strip legacy optics columns from particles table, convert rlnOriginX/Y -> Angst, align _rlnMicrographName
        legacy_drop = {"_rlnVoltage", "_rlnSphericalAberration", "_rlnAmplitudeContrast", "_rlnDetectorPixelSize", "_rlnMagnification"}
        new_cols = [c for c in p_tbl.columns if c not in legacy_drop]
        convert_origin = "_rlnOriginX" in new_cols and "_rlnOriginXAngst" not in new_cols
        if convert_origin:
            new_cols = [c for c in new_cols if c not in ("_rlnOriginX", "_rlnOriginY")]
            new_cols.extend(["_rlnOriginXAngst", "_rlnOriginYAngst"])
        if "_rlnOpticsGroup" not in new_cols:
            new_cols.append("_rlnOpticsGroup")

        upgraded_rows = []
        for r in p_tbl.rows:
            nr = {k: v for k, v in r.items() if k not in legacy_drop}
            st = movie_stem(nr.get("_rlnMicrographName", ""))
            if st in mic_rel_by_stem:
                nr["_rlnMicrographName"] = mic_rel_by_stem[st]
            img_val = nr.get("_rlnImageName", "")
            if "@" in img_val:
                idx_s, stack_s = img_val.split("@", 1)
                if stack_s not in linked_stacks:
                    src_stack = None
                    for cand in (p_in.parent / stack_s, warp_dir / stack_s, Path(stack_s)):
                        if cand.is_file():
                            src_stack = cand.resolve()
                            break
                    if src_stack is not None:
                        dst_link = parts_link_dir / src_stack.name
                        if not dst_link.exists():
                            os.symlink(src_stack, dst_link)
                        linked_stacks[stack_s] = relion_project_relpath(dst_link)
                    else:
                        linked_stacks[stack_s] = stack_s
                nr["_rlnImageName"] = f"{idx_s}@{linked_stacks[stack_s]}"
            nr.setdefault("_rlnOpticsGroup", "1")
            if convert_origin:
                ox = float(r.get("_rlnOriginX", "0") or 0) * img_px
                oy = float(r.get("_rlnOriginY", "0") or 0) * img_px
                nr.pop("_rlnOriginX", None)
                nr.pop("_rlnOriginY", None)
                nr["_rlnOriginXAngst"] = f"{ox:.4f}"
                nr["_rlnOriginYAngst"] = f"{oy:.4f}"
            upgraded_rows.append(nr)

        p_out = out_dir / "particles.star"
        write_star_blocks(p_out, [out_p_opt, StarBlock(name="particles", columns=new_cols, rows=upgraded_rows)])
        nodes.append((relion_project_relpath(p_out), "ParticleGroupMetadata.star.relion"))

    write_output_nodes_star(out_dir, nodes)
    print(f"[relion_warp import-polish] Imported {len(corr_rows)} micrographs ready for Bayesian Polishing -> {corr_star}")
    return 0
