# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Lazy-dispatch CLI for RELION-5 Neon out-of-process Warp/WarpTools integration."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Sequence

from . import __version__
from .star_io import write_job_exit_marker


def _enforce_runtime_env() -> None:
    os.environ.pop("LC_ALL", None)
    os.environ["LC_NUMERIC"] = "C"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ.setdefault("MPLBACKEND", "Agg")


def _extract_pipeline_control(argv: Sequence[str]) -> str | None:
    for i, tok in enumerate(argv):
        if tok in ("--pipeline_control", "--pipeline-control") and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith("--pipeline_control="):
            return tok.split("=", 1)[1]
        if tok.startswith("--pipeline-control="):
            return tok.split("=", 1)[1]
    return None


def _cmd_probe(args: argparse.Namespace) -> int:
    from .env_probe import probe_warp_environment

    caps = probe_warp_environment(
        explicit_bin=args.warp_bin,
        boxnet3_model=args.boxnet3_model,
        boxnet2_model=args.boxnet2_model,
        gpu_ids=args.gpu,
    )
    payload = caps.to_dict()
    if args.json:
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(f"RELION-5 Neon Warp Bridge v{__version__}")
        print(f"  WarpTools       : {caps.warp_tools or 'NOT FOUND'}")
        print(f"  WarpWorker2     : {caps.warp_worker2 or 'NOT FOUND'}")
        print(f"  Version / Mode  : {caps.version_tag} ({caps.install_mode})")
        print(
            f"  Capabilities    : task_dir={caps.has_task_dir} gain_fix={caps.has_gain_fix} "
            f"wait_async={caps.has_wait_async} stack_resident={caps.has_stack_resident}"
        )
        print(f"  BoxNet3 model   : {caps.boxnet3_model or 'NOT CONFIGURED'}")
        print(f"  BoxNet2 model   : {caps.boxnet2_model or 'NOT CONFIGURED'}")
        print(f"  BoxNet2 ORT     : available={caps.has_boxnet2_onnxruntime} cuda={caps.has_boxnet2_cuda_ep}")
        print(f"  Visible GPUs    : {len(caps.gpus)}")
        for g in caps.gpus:
            print(f"    [{g.logical_index}] (PCI {g.pci_index}) {g.name}: {g.free_mib}/{g.total_mib} MiB free")
        for w in caps.warnings:
            print(f"  WARNING: {w}", file=sys.stderr)
    return 0 if caps.warp_tools or args.allow_missing else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="relion_warp",
        description="RELION-5 Neon out-of-process Warp / WarpTools bridge (GPL-2.0-or-later).",
    )
    parser.add_argument("--version", action="version", version=f"relion_warp {__version__}")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # 1. probe
    p_probe = sub.add_parser("probe", help="Inspect WarpTools/WarpWorker2, BoxNet models, and GPUs")
    p_probe.add_argument("--warp-bin", default=None, help="Explicit WarpTools binary or directory")
    p_probe.add_argument("--boxnet3-model", default=None)
    p_probe.add_argument("--boxnet2-model", default=None)
    p_probe.add_argument("--gpu", default=None, help="GPU IDs (e.g. 0,1)")
    p_probe.add_argument("--json", action="store_true", help="Emit strict JSON output")
    p_probe.add_argument("--allow-missing", action="store_true", help="Exit 0 even if WarpTools is absent")

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--warp-bin", default=None, help="Explicit WarpTools binary or directory")
        p.add_argument("--gpu", "--gpu_ids", dest="gpu", default="", help="GPU IDs (e.g. 0,1)")
        p.add_argument("--perdevice", type=int, default=None, help="Override Warp workers per GPU")
        p.add_argument("--scratch-dir", "--scratch_dir", dest="scratch_dir", default=None, help="Fast local NVMe scratch")
        p.add_argument("--pipeline_control", "--pipeline-control", dest="pipeline_control", default=None)
        p.add_argument("--neon-dry-run", action="store_true", help="Validate & print planned actions without executing")
        p.add_argument("--telemetry-json", default=None, help="Write wall/RSS/VRAM/IO telemetry JSON")

    # 2. motion-ctf
    p_mc = sub.add_parser("motion-ctf", help="Warp Motion + CTF emitting RELION-5 micrographs & Polishing metadata")
    p_mc.add_argument("--i", "--in_movies", dest="in_movies", required=True, help="Input RELION movies.star")
    p_mc.add_argument("--o", "--out_dir", dest="out_dir", required=True, help="RELION MotionCorr/jobXXX/ output dir")
    p_mc.add_argument("--dose-per-frame", "--dose_per_frame", dest="dose_per_frame", type=float, default=1.0)
    p_mc.add_argument("--pre-exposure", "--pre_exposure", dest="pre_exposure", type=float, default=0.0)
    p_mc.add_argument("--bin-factor", "--bin_factor", dest="bin_factor", type=float, default=1.0)
    p_mc.add_argument("--gainref", default="")
    p_mc.add_argument("--gain-rot", "--gain_rot", dest="gain_rot", type=int, default=0)
    p_mc.add_argument("--gain-flip", "--gain_flip", dest="gain_flip", type=int, default=0)
    p_mc.add_argument("--defect-file", "--defect_file", dest="defect_file", default="")
    p_mc.add_argument("--eer-grouping", "--eer_grouping", dest="eer_grouping", type=int, default=40)
    p_mc.add_argument("--m-grid", "--m_grid", dest="m_grid", default="5x5x40")
    p_mc.add_argument("--c-grid", "--c_grid", dest="c_grid", default="2x2")
    p_mc.add_argument("--c-range-min", "--c_range_min", dest="c_range_min", type=float, default=30.0)
    p_mc.add_argument("--c-range-max", "--c_range_max", dest="c_range_max", type=float, default=4.0)
    p_mc.add_argument("--c-defocus-min", "--c_defocus_min", dest="c_defocus_min", type=float, default=0.5)
    p_mc.add_argument("--c-defocus-max", "--c_defocus_max", dest="c_defocus_max", type=float, default=5.0)
    p_mc.add_argument("--c-window", "--c_window", dest="c_window", type=int, default=512)
    p_mc.add_argument("--c-fit-phase", "--c_fit_phase", dest="c_fit_phase", action="store_true")
    p_mc.add_argument("--out-halves", "--out_halves", dest="out_halves", action="store_true")
    p_mc.add_argument("--skip-first", "--skip_first", dest="skip_first", type=int, default=0)
    p_mc.add_argument("--skip-last", "--skip_last", dest="skip_last", type=int, default=0)
    p_mc.add_argument("--mask-ctf", "--mask_ctf", dest="mask_ctf", action="store_true", help="Run BoxNet mask + contaminant-masked CTF")
    p_mc.add_argument("--boxnet3-model", "--boxnet_model", dest="boxnet3_model", default=None)
    p_mc.add_argument("--boxnet2-model", dest="boxnet2_model", default=None)
    _add_common(p_mc)

    # 3. preprocess (Single-round all-in-one: Motion + CTF + Dual BoxNet2/3 Multi-Setting Sweep + Extract)
    p_pp = sub.add_parser("preprocess", help="Single-round Motion+CTF+Picking(multi-setting)+Extraction (1 movie load)")
    p_pp.add_argument("--i", "--in_movies", dest="in_movies", required=True)
    p_pp.add_argument("--o", "--out_dir", dest="out_dir", required=True)
    p_pp.add_argument("--dose-per-frame", "--dose_per_frame", dest="dose_per_frame", type=float, default=1.0)
    p_pp.add_argument("--pre-exposure", "--pre_exposure", dest="pre_exposure", type=float, default=0.0)
    p_pp.add_argument("--bin-factor", "--bin_factor", dest="bin_factor", type=float, default=1.0)
    p_pp.add_argument("--gainref", default="")
    p_pp.add_argument("--gain-rot", "--gain_rot", dest="gain_rot", type=int, default=0)
    p_pp.add_argument("--gain-flip", "--gain_flip", dest="gain_flip", type=int, default=0)
    p_pp.add_argument("--defect-file", "--defect_file", dest="defect_file", default="")
    p_pp.add_argument("--eer-grouping", "--eer_grouping", dest="eer_grouping", type=int, default=40)
    p_pp.add_argument("--m-grid", "--m_grid", dest="m_grid", default="5x5x40")
    p_pp.add_argument("--c-grid", "--c_grid", dest="c_grid", default="2x2")
    p_pp.add_argument("--c-range-min", "--c_range_min", dest="c_range_min", type=float, default=30.0)
    p_pp.add_argument("--c-range-max", "--c_range_max", dest="c_range_max", type=float, default=4.0)
    p_pp.add_argument("--c-defocus-min", "--c_defocus_min", dest="c_defocus_min", type=float, default=0.5)
    p_pp.add_argument("--c-defocus-max", "--c_defocus_max", dest="c_defocus_max", type=float, default=5.0)
    p_pp.add_argument("--c-window", "--c_window", dest="c_window", type=int, default=512)
    p_pp.add_argument("--out-halves", "--out_halves", dest="out_halves", action="store_true")
    p_pp.add_argument("--skip-first", "--skip_first", dest="skip_first", type=int, default=0)
    p_pp.add_argument("--skip-last", "--skip_last", dest="skip_last", type=int, default=0)
    p_pp.add_argument("--mask-ctf", "--mask_ctf", dest="mask_ctf", action="store_true")
    p_pp.add_argument("--picker", choices=["boxnet3", "boxnet2", "both", "none"], default="boxnet3")
    p_pp.add_argument("--boxnet3-model", "--boxnet_model", dest="boxnet3_model", default=None)
    p_pp.add_argument("--boxnet2-model", dest="boxnet2_model", default=None)
    p_pp.add_argument("--diameter", type=float, default=150.0)
    p_pp.add_argument("--threshold", type=float, default=0.5)
    p_pp.add_argument("--mask-distance", "--mask_distance", dest="mask_distance", type=float, default=20.0)
    p_pp.add_argument("--presets", default="", help="Multi-setting sweep spec, e.g. 't=0.3,0.5,0.7;d=150;m=0,20'")
    p_pp.add_argument("--negative", action="store_true")
    p_pp.add_argument("--do-extract", "--do_extract", dest="do_extract", action="store_true")
    p_pp.add_argument("--extract-source", "--extract_source", dest="extract_source", choices=["movie", "micrograph"], default="movie")
    p_pp.add_argument("--box-size", "--box_size", dest="box_size", type=int, default=256)
    p_pp.add_argument("--angpix-out", "--angpix_out", dest="angpix_out", type=float, default=None)
    p_pp.add_argument("--flip-phases", "--flip_phases", dest="flip_phases", action="store_true")
    p_pp.add_argument("--batch-size", type=int, default=16, help="Bounded micro-batch size for local cache reuse")
    _add_common(p_pp)

    # 4. ctf
    p_ctf = sub.add_parser("ctf", help="Warp CTF reuse (<0.2s), standalone fs_ctf, or contaminant-masked CTF")
    p_ctf.add_argument("--i", "--in_mics", dest="in_mics", required=True)
    p_ctf.add_argument("--o", "--out_dir", dest="out_dir", required=True)
    p_ctf.add_argument("--reuse-from-warp", "--reuse_from_warp", dest="reuse_from_warp", action="store_true")
    p_ctf.add_argument("--warp-meta-dir", "--warp_meta_dir", dest="warp_meta_dir", default=None)
    p_ctf.add_argument("--mask-ctf", "--mask_ctf", dest="mask_ctf", action="store_true")
    p_ctf.add_argument("--masks-star", "--masks_star", dest="masks_star", default=None)
    p_ctf.add_argument("--mask-dir", "--mask_dir", dest="mask_dir", default=None)
    p_ctf.add_argument("--mask-engine", choices=["boxnet3", "boxnet2", "both"], default="boxnet3")
    p_ctf.add_argument("--boxnet3-model", "--boxnet_model", dest="boxnet3_model", default=None)
    p_ctf.add_argument("--boxnet2-model", dest="boxnet2_model", default=None)
    p_ctf.add_argument("--feather-angst", "--feather_angst", dest="feather_angst", type=float, default=40.0)
    p_ctf.add_argument("--fill-mode", "--fill_mode", dest="fill_mode", choices=["mean", "noise"], default="mean")
    p_ctf.add_argument("--c-grid", "--c_grid", dest="c_grid", default="2x2")
    p_ctf.add_argument("--c-range-min", "--c_range_min", dest="c_range_min", type=float, default=30.0)
    p_ctf.add_argument("--c-range-max", "--c_range_max", dest="c_range_max", type=float, default=4.0)
    p_ctf.add_argument("--c-defocus-min", "--c_defocus_min", dest="c_defocus_min", type=float, default=0.5)
    p_ctf.add_argument("--c-defocus-max", "--c_defocus_max", dest="c_defocus_max", type=float, default=5.0)
    p_ctf.add_argument("--c-window", "--c_window", dest="c_window", type=int, default=512)
    p_ctf.add_argument("--c-fit-phase", "--c_fit_phase", dest="c_fit_phase", action="store_true")
    p_ctf.add_argument("--ctffind-exe", "--ctffind_exe", dest="ctffind_exe", default=None, help="Run CTFFIND on masked mics")
    p_ctf.add_argument("--nr-threads", "--nr_threads", dest="nr_threads", type=int, default=4)
    _add_common(p_ctf)

    # 5. boxnet
    p_bn = sub.add_parser("boxnet", help="Dual BoxNet3 / BoxNet2 picking + simultaneous multi-setting sweeps")
    p_bn.add_argument("--i", "--in_mics", dest="in_mics", required=True)
    p_bn.add_argument("--o", "--out_dir", dest="out_dir", required=True)
    p_bn.add_argument("--engine", choices=["boxnet3", "boxnet2", "both"], default="boxnet3")
    p_bn.add_argument("--boxnet3-model", "--boxnet_model", dest="boxnet3_model", default=None)
    p_bn.add_argument("--boxnet2-model", dest="boxnet2_model", default=None)
    p_bn.add_argument("--diameter", type=float, default=150.0)
    p_bn.add_argument("--threshold", type=float, default=0.5)
    p_bn.add_argument("--mask-distance", "--mask_distance", dest="mask_distance", type=float, default=20.0)
    p_bn.add_argument("--presets", default="", help="Multi-setting sweep spec, e.g. 't=0.3,0.5,0.7;d=150;m=0,20'")
    p_bn.add_argument("--negative", action="store_true")
    p_bn.add_argument("--patchsize", type=int, default=512)
    _add_common(p_bn)

    # 6. boxnet2-import
    p_b2i = sub.add_parser("boxnet2-import", help="Import/convert Windows Warp 1.0.9 BoxNet2 models")
    p_b2i.add_argument("--import-dir", default=None, help="Existing Windows Warp boxnet2models/ folder")
    p_b2i.add_argument("--msi", default=None, help="Path to Warp_1.0.9.msi archive")
    p_b2i.add_argument("--url", default=None, help="Direct archive or ONNX URL to download")
    p_b2i.add_argument("--target-dir", default=None, help="Destination model dir")
    p_b2i.add_argument("--model-name", default="BoxNet2Mask_20180918")
    p_b2i.add_argument("--overwrite", action="store_true")
    p_b2i.add_argument("--neon-dry-run", action="store_true")

    # 7. mask-filter
    p_mf = sub.add_parser("mask-filter", help="Universal Warp contaminant mask filter for coords, particles, or mics")
    p_mf.add_argument("--i", "--in_star", dest="in_star", required=True, help="autopick.star, particles.star, or micrographs.star")
    p_mf.add_argument("--o", "--out_dir", dest="out_dir", required=True)
    p_mf.add_argument("--masks-star", "--masks_star", dest="masks_star", default=None)
    p_mf.add_argument("--mask-dir", "--mask_dir", dest="mask_dir", default=None)
    p_mf.add_argument("--mask-dir-secondary", default=None, help="Optional 2nd mask dir for union/intersection")
    p_mf.add_argument("--combine", choices=["union", "intersection"], default="union")
    p_mf.add_argument("--in-mics", "--in_mics", dest="in_mics", default=None, help="Optional micrographs.star for angpix/mask gen")
    p_mf.add_argument("--generate-if-missing", action="store_true")
    p_mf.add_argument("--boxnet3-model", "--boxnet_model", dest="boxnet3_model", default=None)
    p_mf.add_argument("--boxnet2-model", dest="boxnet2_model", default=None)
    p_mf.add_argument("--diameter", type=float, default=150.0)
    p_mf.add_argument("--mask-distance", "--mask_distance", dest="mask_distance", type=float, default=20.0)
    p_mf.add_argument("--max-mask-pct", "--max_mask_pct", dest="max_mask_pct", type=float, default=100.0)
    p_mf.add_argument("--max-ctf-res", "--max_ctf_res", dest="max_ctf_res", type=float, default=999.0)
    p_mf.add_argument("--in-place", action="store_true", help="Filter autopick.star in-place inside an AutoPick job")
    p_mf.add_argument("--workers", type=int, default=4)
    _add_common(p_mf)

    # 8. mask-micrographs (Standalone contaminant masking for CTFFIND / external tools)
    p_mm = sub.add_parser("mask-micrographs", help="Soft-feathered contaminant masking of micrographs for CTFFIND / CTF")
    p_mm.add_argument("--i", "--in_mics", dest="in_mics", required=True)
    p_mm.add_argument("--o", "--out_dir", dest="out_dir", required=True)
    p_mm.add_argument("--masks-star", "--masks_star", dest="masks_star", default=None)
    p_mm.add_argument("--mask-dir", "--mask_dir", dest="mask_dir", default=None)
    p_mm.add_argument("--generate-if-missing", action="store_true")
    p_mm.add_argument("--mask-engine", choices=["boxnet3", "boxnet2", "both"], default="boxnet3")
    p_mm.add_argument("--boxnet3-model", "--boxnet_model", dest="boxnet3_model", default=None)
    p_mm.add_argument("--boxnet2-model", dest="boxnet2_model", default=None)
    p_mm.add_argument("--feather-angst", "--feather_angst", dest="feather_angst", type=float, default=40.0)
    p_mm.add_argument("--fill-mode", "--fill_mode", dest="fill_mode", choices=["mean", "noise"], default="mean")
    p_mm.add_argument("--max-mask-pct", "--max_mask_pct", dest="max_mask_pct", type=float, default=95.0)
    p_mm.add_argument("--workers", type=int, default=4)
    _add_common(p_mm)

    # 9. ctf-restore (Restore untouched original micrograph paths in micrographs_ctf.star after masked CTFFIND)
    p_cr = sub.add_parser("ctf-restore", help="Restore original unmasked micrograph paths in micrographs_ctf.star")
    p_cr.add_argument("--ctf-star", required=True)
    p_cr.add_argument("--mask-map", required=True)
    p_cr.add_argument("--out-star", default=None)
    p_cr.add_argument("--cleanup-masked", action="store_true")
    p_cr.add_argument("--pipeline_control", "--pipeline-control", dest="pipeline_control", default=None)

    # 10. extract
    p_ex = sub.add_parser("extract", help="Flexible Warp particle extraction (--source movie|micrograph)")
    p_ex.add_argument("--i", "--in_mics", dest="in_mics", required=True)
    p_ex.add_argument("--coords", "--in_coords", dest="in_coords", default=None, help="autopick.star or coords dir")
    p_ex.add_argument("--reextract", "--in_particles", dest="in_particles", default=None, help="particles.star to re-extract")
    p_ex.add_argument("--o", "--out_dir", dest="out_dir", required=True)
    p_ex.add_argument("--source", choices=["movie", "micrograph"], default="movie")
    p_ex.add_argument("--warp-meta-dir", "--warp_meta_dir", dest="warp_meta_dir", default=None)
    p_ex.add_argument("--box-size", "--box_size", dest="box_size", type=int, required=True)
    p_ex.add_argument("--diameter", type=float, default=150.0)
    p_ex.add_argument("--angpix-out", "--angpix_out", dest="angpix_out", type=float, default=None)
    p_ex.add_argument("--rescale", type=int, default=-1, help="RELION-style rescaled box size (-1 = no rescaling)")
    p_ex.add_argument("--flip-phases", "--flip_phases", dest="flip_phases", action="store_true")
    p_ex.add_argument("--dont-invert", "--dont_invert", dest="dont_invert", action="store_true")
    p_ex.add_argument("--dont-normalize", "--dont_normalize", dest="dont_normalize", action="store_true")
    p_ex.add_argument("--dont-center", "--dont_center", dest="dont_center", action="store_true")
    p_ex.add_argument("--keep-ctf", "--keep_ctf", dest="keep_ctf", action="store_true")
    p_ex.add_argument("--skip-first", "--skip_first", dest="skip_first", type=int, default=0)
    p_ex.add_argument("--skip-last", "--skip_last", dest="skip_last", type=int, default=0)
    p_ex.add_argument("--gain-safe-stage", choices=["auto", "force", "off"], default="auto")
    p_ex.add_argument("--nr-threads", "--nr_threads", dest="nr_threads", type=int, default=4)
    _add_common(p_ex)

    # 11. import-polish (Direct external Warp folder -> RELION-5 Bayesian Polishing)
    p_ip = sub.add_parser("import-polish", help="Import external Windows/Linux Warp folder directly for Bayesian Polishing")
    p_ip.add_argument("--warp-dir", required=True, help="External Warp processing directory containing *.xml & average/")
    p_ip.add_argument("--movies-dir", required=True, help="Raw movie directory")
    p_ip.add_argument("--o", "--out_dir", dest="out_dir", required=True)
    p_ip.add_argument("--in-particles", default=None, help="Optional Warp particles.star to upgrade to RELION-5")
    p_ip.add_argument("--gainref", default="")
    p_ip.add_argument("--defect-file", default="")
    p_ip.add_argument("--angpix", type=float, required=True, help="Unbinned raw movie pixel size (A/px)")
    p_ip.add_argument("--bin-factor", type=float, default=1.0)
    p_ip.add_argument("--dose-per-frame", type=float, required=True)
    p_ip.add_argument("--pre-exposure", type=float, default=0.0)
    p_ip.add_argument("--voltage", type=float, default=300.0)
    p_ip.add_argument("--cs", type=float, default=2.7)
    p_ip.add_argument("--amplitude-contrast", type=float, default=0.07)
    p_ip.add_argument("--n-frames", type=int, default=0, help="Override frame count if movie header cannot be probed")
    p_ip.add_argument("--pipeline_control", "--pipeline-control", dest="pipeline_control", default=None)
    p_ip.add_argument("--neon-dry-run", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _enforce_runtime_env()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(line_buffering=True)
            except Exception:
                pass
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    pipeline_ctrl = _extract_pipeline_control(raw_argv)

    from .perf_io import set_abort_check_dir

    set_abort_check_dir(pipeline_ctrl or os.environ.get("RELION_ABORT_CHECK_DIR"))

    parser = build_parser()
    try:
        args = parser.parse_args(raw_argv)
    except SystemExit as exc:
        code = int(exc.code) if isinstance(exc.code, int) else 1
        if code != 0 and pipeline_ctrl:
            write_job_exit_marker(pipeline_ctrl, False)
        return code

    cmd = args.subcommand
    rc = 2
    completed_cleanly = False
    aborted = False
    try:
        if cmd == "probe":
            rc = _cmd_probe(args)
        elif cmd == "motion-ctf":
            from .motion_ctf import run_motion_ctf

            rc = run_motion_ctf(args)
        elif cmd == "preprocess":
            from .preprocess import run_preprocess

            rc = run_preprocess(args)
        elif cmd == "ctf":
            from .motion_ctf import run_ctf

            rc = run_ctf(args)
        elif cmd == "boxnet":
            from .boxnet_mask import run_boxnet

            rc = run_boxnet(args)
        elif cmd == "boxnet2-import":
            from .boxnet2_runner import run_boxnet2_import

            rc = run_boxnet2_import(args)
        elif cmd == "mask-filter":
            from .boxnet_mask import run_mask_filter

            rc = run_mask_filter(args)
        elif cmd == "mask-micrographs":
            from .boxnet_mask import run_mask_micrographs

            rc = run_mask_micrographs(args)
        elif cmd == "ctf-restore":
            from .boxnet_mask import run_ctf_restore

            rc = run_ctf_restore(args)
        elif cmd == "extract":
            from .extract import run_extract

            rc = run_extract(args)
        elif cmd == "import-polish":
            from .import_polish import run_import_polish

            rc = run_import_polish(args)
        else:
            print(f"[relion_warp] Unknown subcommand: {cmd}", file=sys.stderr, flush=True)
            rc = 2
        completed_cleanly = True
    except BaseException as exc:
        from .perf_io import JobAbortedError

        if isinstance(exc, JobAbortedError):
            print(f"[relion_warp] '{cmd}' aborted by user: {exc}", flush=True)
            aborted = True
            rc = 2
        elif isinstance(exc, SystemExit):
            rc = int(exc.code) if isinstance(exc.code, int) else 1
            if rc == 0:
                completed_cleanly = True
        else:
            print(f"[relion_warp] ERROR in '{cmd}': {exc}", file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
            rc = 2
    finally:
        if aborted:
            abort_target = pipeline_ctrl or os.environ.get("RELION_ABORT_CHECK_DIR")
            if abort_target:
                write_job_exit_marker(abort_target, False, aborted=True)
        elif pipeline_ctrl:
            write_job_exit_marker(pipeline_ctrl, completed_cleanly and rc == 0)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
