# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Headless Okabe-Ito diagnostic logfile.pdf generators for RELION-5 Neon Warp jobs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Immutable Okabe-Ito colorblind-safe palette matching docs/benchmarks/generate_figures.py
C_NEON = "#009E73"
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_ORANGE = "#E69F00"
C_VERMILION = "#D55E00"
C_PURPLE = "#CC79A7"
C_GRAY = "#6E7781"
C_TEXT = "#1F2328"
C_GRID = "#E6EAEF"


def _init_pyplot():
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#D0D7DE",
            "axes.labelcolor": C_TEXT,
            "xtick.color": C_TEXT,
            "ytick.color": C_TEXT,
            "text.color": C_TEXT,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": C_GRID,
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        }
    )
    return plt, PdfPages


def _plot_hist(ax: Any, values: Sequence[float], title: str, xlabel: str, color: str) -> None:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        ax.text(0.5, 0.5, "No finite values", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        return
    bins = min(30, max(5, int(np.sqrt(arr.size)) + 2))
    ax.hist(arr, bins=bins, color=color, alpha=0.85, edgecolor="#FFFFFF", linewidth=0.6)
    med = float(np.median(arr))
    mean = float(np.mean(arr))
    ax.axvline(med, color=C_TEXT, linestyle="--", linewidth=1.2, label=f"Median: {med:.2f}")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Micrographs")
    ax.legend(frameon=False, fontsize=8.5, title=f"Mean: {mean:.2f} (n={arr.size})", title_fontsize=8.0)


def write_motion_ctf_pdf(
    pdf_path: str | Path,
    *,
    title: str,
    total_motion: Sequence[float],
    early_motion: Sequence[float],
    defocus_um: Sequence[float],
    astig_angst: Sequence[float],
    ctf_res_angst: Sequence[float],
    mask_pct: Sequence[float] | None = None,
) -> Path:
    """Write a clean Okabe-Ito diagnostic logfile.pdf for Warp Motion+CTF or CtfFind jobs."""
    plt, PdfPages = _init_pyplot()
    out = Path(pdf_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2), dpi=150)
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.98)
        _plot_hist(axes[0, 0], total_motion, "Total Motion", "Accumulated Motion (A)", C_NEON)
        _plot_hist(axes[0, 1], early_motion, "Early Motion", "Early Motion (A)", C_SKY)
        _plot_hist(axes[0, 2], defocus_um, "Mean Defocus", "Defocus (um)", C_BLUE)
        _plot_hist(axes[1, 0], astig_angst, "Astigmatism", "|DefocusU - DefocusV| (A)", C_ORANGE)
        _plot_hist(axes[1, 1], ctf_res_angst, "CTF Fit Resolution", "Max Resolution (A)", C_PURPLE)
        if mask_pct is not None and any(v >= 0 for v in mask_pct):
            _plot_hist(axes[1, 2], [v for v in mask_pct if v >= 0], "Contaminant Mask Area", "Masked Area (%)", C_VERMILION)
        else:
            axes[1, 2].axis("off")
            axes[1, 2].text(
                0.5,
                0.5,
                f"Micrographs: {len(defocus_um)}\nRELION-5 Neon Warp Bridge",
                ha="center",
                va="center",
                fontsize=10,
                color=C_GRAY,
            )
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
        pdf.savefig(fig)
        plt.close(fig)
    return out


def write_picking_sweep_pdf(
    pdf_path: str | Path,
    *,
    title: str,
    primary_counts: Sequence[int],
    mask_pcts: Sequence[float],
    preset_summary: Sequence[dict[str, Any]] | None = None,
    sample_overlays: Sequence[dict[str, Any]] | None = None,
) -> Path:
    """Write an Okabe-Ito AutoPick/Multi-Setting Sweep logfile.pdf (with optional overlays)."""
    plt, PdfPages = _init_pyplot()
    out = Path(pdf_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        fig, axes = plt.subplots(1, 3 if preset_summary else 2, figsize=(12.5, 4.6), dpi=150)
        if not hasattr(axes, "__len__"):
            axes = [axes]
        fig.suptitle(title, fontsize=12.0, fontweight="bold", y=0.98)
        _plot_hist(axes[0], [float(x) for x in primary_counts], "Primary Preset Picks / Mic", "Particle Count", C_NEON)
        _plot_hist(axes[1], [float(x) for x in mask_pcts if x >= 0], "Contaminant Mask Coverage", "Masked Area (%)", C_VERMILION)

        if preset_summary and len(axes) >= 3:
            ax = axes[2]
            labels = [str(p["preset_id"]) for p in preset_summary]
            totals = [int(p["total_picks"]) for p in preset_summary]
            colors = [C_BLUE if "boxnet2" in l.lower() else (C_ORANGE if "consensus" in l.lower() else C_NEON) for l in labels]
            y_pos = np.arange(len(labels))
            ax.barh(y_pos, totals, color=colors, alpha=0.88)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels, fontsize=8.0)
            ax.invert_yaxis()
            ax.set_xlabel("Total Picks Across Dataset")
            ax.set_title("Multi-Setting Preset Comparison")
            for yi, val in zip(y_pos, totals):
                ax.text(val, yi, f" {val}", va="center", fontsize=8.0)

        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
        pdf.savefig(fig)
        plt.close(fig)

        # Optional sample micrograph pick+mask overlays (page 2)
        if sample_overlays:
            n_ov = min(4, len(sample_overlays))
            ncols = 2 if n_ov > 1 else 1
            nrows = (n_ov + ncols - 1) // ncols
            fig2, ax2 = plt.subplots(nrows, ncols, figsize=(11.5, 4.8 * nrows), dpi=140)
            ax_list = list(np.atleast_1d(ax2).ravel())
            fig2.suptitle("Sample Micrograph Pick & Contaminant Mask Overlays", fontsize=11.5, fontweight="bold", y=0.99)
            for idx in range(n_ov):
                ov = sample_overlays[idx]
                ax = ax_list[idx]
                img = ov["image"]
                lo, hi = np.percentile(img, [2, 98])
                ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="lower")
                mask = ov.get("mask")
                if mask is not None and mask.shape == img.shape:
                    rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
                    rgba[mask > 0.5] = [0.835, 0.369, 0.0, 0.38]  # Okabe-Ito vermilion overlay
                    ax.imshow(rgba, origin="lower")
                pts = ov.get("coords_xy")
                if pts is not None and len(pts) > 0:
                    arr_pts = np.asarray(pts, dtype=np.float64)
                    ax.scatter(
                        arr_pts[:, 0],
                        arr_pts[:, 1],
                        s=18,
                        facecolors="none",
                        edgecolors=C_NEON,
                        linewidths=0.9,
                    )
                ax.set_title(f"{ov.get('label', 'micrograph')} (n={len(pts) if pts is not None else 0})", fontsize=9.5)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
            for idx in range(n_ov, len(ax_list)):
                ax_list[idx].axis("off")
            fig2.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
            pdf.savefig(fig2)
            plt.close(fig2)
    return out
