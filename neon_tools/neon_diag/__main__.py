# -*- coding: utf-8 -*-
"""Fast lazy-dispatch CLI entrypoint for ``relion_neon_diag`` (< 150 ms cold start).

No heavy libraries (numpy, scipy, torch, matplotlib, mrcfile, skimage) are
imported until the chosen subcommand actually executes.

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from . import __version__


def _add_global_flags(parser: argparse.ArgumentParser, suppress_defaults: bool = False) -> None:
    """Attach global compute/output flags to top-level or subcommand parsers."""
    d_dev = argparse.SUPPRESS if suppress_defaults else "auto"
    d_gpu = argparse.SUPPRESS if suppress_defaults else 0
    d_thr = argparse.SUPPRESS if suppress_defaults else 0
    d_jsn = argparse.SUPPRESS if suppress_defaults else None

    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default=d_dev,
        help="Compute backend: auto (CUDA if available else CPU), cuda, or cpu (default: auto).",
    )
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=d_gpu,
        help="CUDA device index when using GPU (default: 0).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=d_thr,
        help="CPU thread count for PyTorch kernels (0 = system default).",
    )
    parser.add_argument(
        "--json",
        metavar="PATH",
        default=d_jsn,
        help="Write structured diagnostic summary report to JSON PATH.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="relion_neon_diag",
        description=(
            "RELION-5 Neon Diagnostics & Curation CLI (clean-room GPL-2.0): "
            "per-particle scale GMM, 3DFSC/cFAR/tFAR/SCF*/rebalancing, "
            "Class3D trajectory/ESS, and CTF tilted-plane diagnostics."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"relion_neon_diag {__version__}",
    )
    _add_global_flags(parser, suppress_defaults=False)

    sub = parser.add_subparsers(dest="subcommand", metavar="{scale,orient,class3d,ctf}")

    # ---------------- scale ----------------
    p_scale = sub.add_parser(
        "scale",
        help="Per-particle scale statistics, 1D EM-GMM curation & cross-run correlation.",
    )
    _add_global_flags(p_scale, suppress_defaults=True)
    p_scale.add_argument("input_pos", nargs="?", default=None, help="Input .star or .cs path.")
    p_scale.add_argument("-i", "--input", dest="input_opt", default=None, help="Input .star or .cs path.")
    p_scale.add_argument("--column", default=None, help="Scale column (default: _rlnCtfScalefactor or alignments3D/alpha).")
    p_scale.add_argument("--passthrough", default=None, help="Optional CryoSPARC passthrough .cs path.")
    p_scale.add_argument("--log-scale", action="store_true", help="Fit 1D EM-GMM in log(x) space (validates x > 0).")
    p_scale.add_argument("--min-delta-bic", type=float, default=10.0, help="Bimodality ΔBIC threshold (default: 10.0).")
    p_scale.add_argument("--min-ashman-d", type=float, default=2.0, help="Bimodality Ashman's D threshold (default: 2.0).")
    p_scale.add_argument("--min-weight", type=float, default=0.01, help="Minimum GMM component weight (default: 0.01).")
    p_scale.add_argument("--per-optics-group", action="store_true", help="Fit/filter GMM independently per optics group.")
    p_scale.add_argument("--compare", default=None, help="Optional second .star or .cs file for Pearson/Spearman correlation.")
    p_scale.add_argument("--compare-column", default=None, help="Scale column in --compare file.")
    p_scale.add_argument("--compare-passthrough", default=None, help="Optional passthrough .cs for --compare.")
    p_scale.add_argument("-o", "--out", "--filter-out", dest="filter_out", default=None, help="Write lossless curated subset (.star or .cs).")
    p_scale.add_argument("--passthrough-out", default=None, help="Output path for filtered CryoSPARC passthrough .cs.")
    p_scale.add_argument("--min-scale", type=float, default=None, help="Manual minimum scale threshold (overrides GMM).")
    p_scale.add_argument("--max-scale", type=float, default=None, help="Manual maximum scale threshold.")
    p_scale.add_argument("--force", action="store_true", help="Override GMM unimodality refusal guard when filtering.")
    p_scale.add_argument("--plot", metavar="PATH", default=None, help="Save matplotlib diagnostic report figure.")

    # ---------------- orient ----------------
    p_orient = sub.add_parser(
        "orient",
        help="3DFSC, cFAR, tFAR / Relative Signal, Sphericity, clean-room SCF*, tilt sim & rebalancing.",
    )
    _add_global_flags(p_orient, suppress_defaults=True)
    p_orient.add_argument("--half1", default=None, help="Half-map 1 MRC path.")
    p_orient.add_argument("--half2", default=None, help="Half-map 2 MRC path.")
    p_orient.add_argument("--mask", default=None, help="Optional solvent mask MRC path.")
    p_orient.add_argument("--apix", type=float, default=None, help="Pixel size in Angstrom (default: read from MRC header).")
    p_orient.add_argument("--cone-angle", type=float, default=20.0, help="Conical FSC half-angle in degrees (default: 20.0).")
    p_orient.add_argument("--num-dirs", type=int, default=1536, help="Fibonacci hemisphere cone directions K (default: 1536).")
    p_orient.add_argument("--fsc-cutoff", type=float, default=0.143, help="FSC resolution threshold (default: 0.143).")
    p_orient.add_argument("--sphericity-threshold", type=float, default=0.5, help="FSC threshold for Wadell sphericity isosurface (default: 0.5).")
    p_orient.add_argument("--highpass-angst", type=float, default=0.0, help="Optional low-res high-pass shell protection (Angstrom).")
    p_orient.add_argument("--grid-ntheta", type=int, default=48, help="Uniform-in-theta pre-binning polar bins (default: 48).")
    p_orient.add_argument("--grid-nphi", type=int, default=96, help="Uniform-in-theta pre-binning azimuth bins (default: 96).")
    p_orient.add_argument("--chunk-z", type=int, default=32, help="Z-slice streaming chunk size (default: 32).")
    p_orient.add_argument("--no-sphericity", action="store_true", help="Skip 3D Wadell sphericity calculation.")
    p_orient.add_argument("--write-3dfsc-mrc", metavar="PATH", default=None, help="Optional output path for centered 3DFSC MRC volume.")
    p_orient.add_argument("--particles", "-i", default=None, help="Particle .star or .cs path for SCF* / rebalancing.")
    p_orient.add_argument("--passthrough", default=None, help="Optional CryoSPARC passthrough .cs path.")
    p_orient.add_argument("--sym", default="C1", help="RELION point-group symmetry (C<n>, D<n>, T, O, I/I1..I4; default: C1).")
    p_orient.add_argument("--scf-n", type=int, default=10000, help="Particle subsample for SCF* (0 = all; default: 10000).")
    p_orient.add_argument("--scf-radius", type=float, default=23.0, help="SCF Fourier shell radius R (default: 23.0).")
    p_orient.add_argument("--scf-eval-dirs", type=int, default=0, help="SCF hemisphere evaluation points M (0 = auto).")
    p_orient.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    p_orient.add_argument("--tilt-sim", default=None, help="Simulate stage tilts (e.g., '0,15,30,40,45' or 'auto').")
    p_orient.add_argument("--rebalance", action="store_true", help="Perform Friedel-reduced ASU Fibonacci rebalancing.")
    p_orient.add_argument("-o", "--out", default=None, help="Output path for rebalanced .star or .cs subset.")
    p_orient.add_argument("--passthrough-out", default=None, help="Output path for rebalanced passthrough .cs.")
    p_orient.add_argument("--rebalance-bins", type=int, default=200, help="Target Fibonacci bins in Friedel-reduced ASU (default: 200).")
    p_orient.add_argument("--max-per-bin", type=int, default=0, help="Explicit max particles per ASU bin (0 = auto cap).")
    p_orient.add_argument("--cap-multiplier", type=float, default=2.0, help="Auto bin cap multiplier over median occupancy (default: 2.0).")
    p_orient.add_argument("--target-n", type=int, default=0, help="Water-filling target particle count (overrides --max-per-bin).")
    p_orient.add_argument(
        "--rank-by",
        choices=("auto", "scale", "pmax", "ll", "random"),
        default="auto",
        help="Within-bin particle priority ranking (default: auto).",
    )
    p_orient.add_argument("--plot", metavar="PATH", default=None, help="Save matplotlib diagnostic report figure.")

    # ---------------- class3d ----------------
    p_c3d = sub.add_parser(
        "class3d",
        help="Class3D convergence, trajectory/population ESS, transition matrix & --skip_align ESS bounds.",
    )
    _add_global_flags(p_c3d, suppress_defaults=True)
    p_c3d.add_argument("input_pos", nargs="?", default=None, help="Optional single *_data.star file or Class3D job directory.")
    p_c3d.add_argument("--dir", "-d", default=None, help="Class3D job directory containing run_it*_data.star files.")
    p_c3d.add_argument("--data-stars", nargs="+", default=None, help="Explicit ordered list or glob of *_data.star files.")
    p_c3d.add_argument("-i", "--input", dest="input_opt", default=None, help="Single *_data.star file.")
    p_c3d.add_argument("--model-star", default=None, help="Optional *_model.star path (auto-discovered if omitted).")
    p_c3d.add_argument("--optimiser-star", default=None, help="Optional *_optimiser.star path (auto-discovered if omitted).")
    p_c3d.add_argument("--window", type=int, default=5, help="Trailing iterations for trajectory ESS & transitions (default: 5).")
    p_c3d.add_argument("--force-skip-align-ess", action="store_true", help="Override aligned-Class3D guard for P_max ESS bounds.")
    p_c3d.add_argument("--select-classes", type=int, nargs="+", default=None, help="1-based class IDs to export losslessly.")
    p_c3d.add_argument("-o", "--out", default=None, help="Output .star path for --select-classes.")
    p_c3d.add_argument("--min-stability", type=float, default=None, help="Minimum modal trajectory stability in [0, 1].")
    p_c3d.add_argument("--min-pmax", type=float, default=None, help="Minimum _rlnMaxValueProbDistribution.")
    p_c3d.add_argument("--plot", metavar="PATH", default=None, help="Save matplotlib diagnostic report figure.")

    # ---------------- ctf ----------------
    p_ctf = sub.add_parser(
        "ctf",
        help="Defocus, astigmatism, optics-group & robust Huber 2D tilted-ice plane diagnostics.",
    )
    _add_global_flags(p_ctf, suppress_defaults=True)
    p_ctf.add_argument("input_pos", nargs="?", default=None, help="Input .star or .cs path.")
    p_ctf.add_argument("-i", "--input", dest="input_opt", default=None, help="Input .star or .cs path.")
    p_ctf.add_argument("--passthrough", default=None, help="Optional CryoSPARC passthrough .cs (for micrograph coords).")
    p_ctf.add_argument("--apix", type=float, default=None, help="Pixel size in Angstrom (fallback for coordinates).")
    p_ctf.add_argument("--coord-apix", type=float, default=None, help="Explicit coordinate pixel size in Angstrom.")
    p_ctf.add_argument("--fit-planes", action="store_true", help="Fit per-micrograph robust Huber 2D defocus planes.")
    p_ctf.add_argument("--min-particles-per-mic", type=int, default=15, help="Minimum particles per micrograph for plane fit (default: 15).")
    p_ctf.add_argument("--huber-delta", type=float, default=0.0, help="Huber delta in Angstrom (0 = auto 1.345 * MAD sigma).")
    p_ctf.add_argument("-o", "--out", "--filter-out", dest="filter_out", default=None, help="Write lossless curated subset (.star or .cs).")
    p_ctf.add_argument("--passthrough-out", default=None, help="Output path for filtered CryoSPARC passthrough .cs.")
    p_ctf.add_argument("--min-defocus", type=float, default=None, help="Minimum mean defocus (Angstrom).")
    p_ctf.add_argument("--max-defocus", type=float, default=None, help="Maximum mean defocus (Angstrom).")
    p_ctf.add_argument("--max-astigmatism", type=float, default=None, help="Maximum astigmatism |U - V| (Angstrom).")
    p_ctf.add_argument("--max-plane-residual", type=float, default=None, help="Maximum |defocus - plane| residual (Angstrom).")
    p_ctf.add_argument("--max-ctf-res", type=float, default=None, help="Maximum _rlnCtfMaxResolution (Angstrom).")
    p_ctf.add_argument("--plot", metavar="PATH", default=None, help="Save matplotlib diagnostic report figure.")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.subcommand:
        parser.print_help(sys.stderr)
        return 2

    # Normalize positional vs -i/--input cleanly
    if hasattr(args, "input_opt") or hasattr(args, "input_pos"):
        pos_val = getattr(args, "input_pos", None)
        opt_val = getattr(args, "input_opt", None)
        if args.subcommand == "class3d" and pos_val and not getattr(args, "dir", None):
            import os

            if os.path.isdir(pos_val):
                args.dir = pos_val
                pos_val = None
        args.input = opt_val or pos_val

    from ._device import resolve_device

    ctx = resolve_device(
        requested=args.device,
        gpu_id=args.gpu_id,
        threads=args.threads,
    )

    if args.subcommand == "scale":
        from .cmd_scale import run_scale_command

        return run_scale_command(args, ctx)
    if args.subcommand == "orient":
        from .cmd_orient import run_orient_command

        return run_orient_command(args, ctx)
    if args.subcommand == "class3d":
        from .cmd_class3d import run_class3d_command

        return run_class3d_command(args, ctx)
    if args.subcommand == "ctf":
        from .cmd_ctf import run_ctf_command

        return run_ctf_command(args, ctx)

    parser.error(f"Unknown subcommand: {args.subcommand}")
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("[neon_diag] Interrupted.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"[neon_diag] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
