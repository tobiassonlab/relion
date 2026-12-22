#!/usr/bin/env python3
"""
Generate all 13 unified, publication-grade benchmark figures for RELION-5 Neon.
Reads canonical 100% public measurements from benchmark_data.json in the same directory.

Design rules:
- Single immutable colorblind-safe palette (Okabe-Ito derived) across every figure.
- Strictly linear axes for wall-time, speedup (<20x), and VRAM panels.
- Explicit [Log10 Scale] badge for full-pipeline multi-order-of-magnitude plots only.
- Generic hardware specifications (no internal hostnames or unpublished datasets).
- Zero em-dashes or en-dashes anywhere in labels, titles, or annotations.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "benchmark_data.json"

# Immutable Global Colorblind-Safe Palette (Okabe-Ito derived, 6 GPU tiers)
C_STOCK   = "#6E7781"  # Slate Gray:   Stock RELION 5.1.1 baseline
C_NEON    = "#009E73"  # Neon Teal:    RTX 4090 (24 GiB, sm_89)
C_NEON_D  = "#00664B"
C_BLKW    = "#0072B2"  # Cobalt Blue:  RTX PRO 4000 Blackwell (24 GiB, sm_120)
C_BLKW_D  = "#004C7A"
C_ADA4K   = "#56B4E9"  # Sky Blue:     RTX 4000 Ada (20 GiB, sm_89)
C_ADA4K_D = "#1E78B4"
C_3080    = "#E69F00"  # Amber:        RTX 3080 Ti (12 GiB, sm_86)
C_3080_D  = "#996600"
C_2080    = "#7B5EA7"  # Violet:       RTX 2080 Ti (11 GiB, sm_75)
C_2080_D  = "#4F3873"
C_Q5000   = "#CC79A7"  # Rose:         Quadro RTX 5000 (16 GiB, sm_75)
C_Q5000_D = "#8C3D6B"
C_ALT     = "#E69F00"
C_ALT_D   = "#996600"
C_WARN    = "#D55E00"  # Vermilion:    VRAM ceiling / warning
C_TEXT    = "#1F2328"
C_MUTED   = "#57606A"

TIER_COL = {
    "4090": (C_NEON, C_NEON_D),
    "blackwell": (C_BLKW, C_BLKW_D),
    "ada4k": (C_ADA4K, C_ADA4K_D),
    "3080ti": (C_3080, C_3080_D),
    "2080ti": (C_2080, C_2080_D),
    "q5000": (C_Q5000, C_Q5000_D),
}

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#D0D7DE",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#E6EAEF",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#D0D7DE",
    "legend.fontsize": 8.4,
})


def load_data():
    with open(DATA_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def annotate_vbars(ax, bars, fmt="{:.0f}s", fontsize=7.6, color=C_TEXT, dx=0, dy=3, extra=None):
    for i, b in enumerate(bars):
        h = b.get_height()
        if h <= 0:
            continue
        txt = fmt.format(h)
        if extra and extra[i]:
            txt += f"\n{extra[i]}"
        ax.annotate(
            txt,
            xy=(b.get_x() + b.get_width() / 2.0, h),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=fontsize, color=color, fontweight="bold",
        )


# ==============================================================================
# FIGURE 1: All Major SPA Pipeline Jobs (Workflow Order) & 6-GPU Dynamic VRAM
# ==============================================================================
def make_fig1(data):
    fig = plt.figure(figsize=(18.4, 8.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[0.85, 1.15], hspace=0.44, wspace=0.44)
    ax1 = fig.add_subplot(gs[:, 0])
    ax_u = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 1])

    wls = data["fig1_headline"]["workloads"]
    labels = [w["label"] for w in wls]
    speedups = [w["stock_s"] / w["neon_s"] for w in wls]
    times = [w["time_txt"] for w in wls]
    y = np.arange(len(labels))

    ver = data["metadata"].get("version", "v5.0.3")
    ax1.barh(y, speedups, 0.66, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label=f"RELION-5 Neon {ver}")
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2, label="Stock RELION 5.1.1 (1.0x)")

    for yi, (sp, tstr) in enumerate(zip(speedups, times)):
        ax1.text(sp + 0.22, yi, f"{sp:.1f}x  ({tstr})", va="center", ha="left",
                 fontsize=8.0, fontweight="bold", color=C_NEON_D)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 23.5)
    ax1.set_xlabel("Speedup vs Stock RELION 5.1.1 (linear scale, higher is faster)")
    ax1.set_title("A. End-to-End Public SPA Jobs in Workflow Order (2x RTX 4090 + 24C CPU)")
    ax1.grid(axis="x", alpha=0.7)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.76), fontsize=8.4)

    utils = data["fig1_headline"]["gpu_utilities"]
    ulabs = [u["label"] for u in utils]
    usp = [u["stock_s"] / u["neon_s"] for u in utils]
    utxt = [u["time_txt"] for u in utils]
    yu = np.arange(len(ulabs))

    ax_u.barh(yu, usp, 0.60, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85)
    ax_u.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)
    for yi, (sp, tstr) in enumerate(zip(usp, utxt)):
        ax_u.text(sp + 1.5, yi, f"{sp:.1f}x  ({tstr})", va="center", ha="left",
                  fontsize=8.0, fontweight="bold", color=C_NEON_D)

    ax_u.set_yticks(yu)
    ax_u.set_yticklabels(ulabs, fontsize=8.2)
    ax_u.invert_yaxis()
    ax_u.set_xlim(0, 168)
    ax_u.set_xlabel("Speedup vs Stock CPU Utility (linear scale)")
    ax_u.set_title("B. Opt-In GPU SPA Utilities (Public 80S 360^3)")
    ax_u.grid(axis="x", alpha=0.7)

    vram = data["fig1_headline"]["vram"]
    vlabels = [v["label"] for v in vram]
    v_stock = [v["stock_gib"] for v in vram]
    v_neon = [v["neon_gib"] for v in vram]
    v_caps = [v["cap_gib"] for v in vram]
    v_cols = [TIER_COL[v["tier"]][0] for v in vram]
    v_edgs = [TIER_COL[v["tier"]][1] for v in vram]

    xv = np.arange(len(vlabels))
    w = 0.36
    b_st = ax2.bar(xv - w/2, v_stock, w, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="Stock RELION 5.1.1")
    b_ne = ax2.bar(xv + w/2, v_neon, w, color=v_cols, edgecolor=v_edgs, linewidth=0.9)

    annotate_vbars(ax2, b_st, "{:.1f}G", fontsize=7.2, color=C_MUTED, dy=2)
    for b, ec in zip(b_ne, v_edgs):
        h = b.get_height()
        ax2.annotate(f"{h:.1f}G", xy=(b.get_x() + b.get_width()/2.0, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7.4, color=ec, fontweight="bold")

    for i, cap in enumerate(v_caps):
        ax2.hlines(cap, i - 0.44, i + 0.44, colors=C_WARN, linestyles=":", linewidth=1.3)
        ax2.text(i, cap + 0.4, f"{cap:.0f}G", ha="center", va="bottom", fontsize=7.0, color=C_WARN, fontweight="bold")

    ax2.set_ylim(0, 30.5)
    ax2.set_ylabel("Peak GPU VRAM (GiB, linear)")
    ax2.set_title("C. Dynamic Peak VRAM Across All 6 GPU Tiers (360^3, 0 OOMs)")
    ax2.set_xticks(xv)
    ax2.set_xticklabels(vlabels, fontsize=7.8)
    ax2.grid(axis="y", alpha=0.7)
    vram_handles = [
        mpatches.Patch(facecolor=C_STOCK, edgecolor="#424A53", label="Stock RELION 5.1.1"),
        mpatches.Patch(facecolor=C_NEON, edgecolor=C_NEON_D, label="RELION-5 Neon (by GPU tier)"),
        plt.Line2D([0], [0], color=C_WARN, linestyle=":", linewidth=1.4, label="Physical GPU VRAM limit"),
    ]
    ax2.legend(handles=vram_handles, loc="upper right", fontsize=7.6)

    fig.suptitle(f"RELION-5 Neon {ver} vs Stock RELION 5.1.1: 100% Public Benchmarks Across All Major SPA Jobs",
                 fontsize=13.4, fontweight="bold", y=0.975)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.90, bottom=0.09)
    out = HERE / "fig1_headline_speedups.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 2: 6-GPU / 4-Generation Ladder (Turing, Ampere, Ada, Blackwell)
# ==============================================================================
def make_fig2(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.0, 6.4), gridspec_kw={"width_ratios": [1.05, 1.25]})
    d2 = data["fig2_six_gpu_ladder"]
    gpus = d2["gpus"]
    g_ids = [g["id"] for g in gpus]
    g_labs = [g["label"] for g in gpus]
    cols = [TIER_COL[gid][0] for gid in g_ids]
    edgs = [TIER_COL[gid][1] for gid in g_ids]

    # Left: 1-GPU 80S it021 & InitialModel K=3 wall-time ladder (minutes / seconds)
    x = np.arange(len(gpus))
    w = 0.27
    it21 = d2["one_gpu_80s"]["it021_neon_s"]
    vdam = d2["one_gpu_80s"]["vdam_neon_s"]
    init = [s / 60.0 for s in d2["one_gpu_80s"]["init3d_neon_s"]]

    b1 = ax1.bar(x - w, it21, w, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label="80S it021 (105k, s)")
    b2 = ax1.bar(x, vdam, w, color=C_BLKW, edgecolor=C_BLKW_D, linewidth=0.8, label="80S Class2D VDAM (200it, s)")
    b3 = ax1.bar(x + w, [m * 60.0 for m in init], w, color=C_3080, edgecolor=C_3080_D, linewidth=0.8, label="80S InitialModel K=3 (200it, s)")

    annotate_vbars(ax1, b1, "{:.0f}s", fontsize=6.7, color=C_NEON_D, dy=2)
    annotate_vbars(ax1, b2, "{:.0f}s", fontsize=6.7, color=C_BLKW_D, dy=2)
    annotate_vbars(ax1, b3, "{:.0f}s", fontsize=6.7, color=C_3080_D, dy=2)

    ax1.set_ylim(0, 1360)
    ax1.set_ylabel("Single-GPU Neon Wall Time (seconds, lower is faster)")
    ax1.set_title("A. 1-GPU 80S Throughput Ladder Across 4 NVIDIA Generations")
    ax1.set_xticks(x)
    ax1.set_xticklabels(g_labs, fontsize=7.9)
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(loc="upper left", fontsize=8.2)

    # Right: Grouped speedups vs Stock 5.1.1 across all 6 GPU tiers on 6 matched 360^3 workloads
    rows = d2["c3d_360_speedups"]
    ylabs = [r["label"] for r in rows]
    y = np.arange(len(rows))
    h = 0.13
    offsets = np.linspace(-2.5 * h, 2.5 * h, 6)
    short_names = ["RTX 4090 (24G, 2x/1x)", "PRO 4000 BlkW (24G, 2x/1x)", "RTX 4000 Ada (20G, 2x/1x)", "RTX 3080 Ti (12G, 1x)", "RTX 2080 Ti (11G, 1x)", "Quadro RTX 5000 (16G, 1x)"]

    for gi in range(6):
        vals = [r["vals"][gi] for r in rows]
        ax2.barh(y + offsets[gi], vals, h * 0.92, color=cols[gi], edgecolor=edgs[gi], linewidth=0.6, label=short_names[gi])
        for yi, val in enumerate(vals):
            ax2.text(val + 0.15, yi + offsets[gi], f"{val:.1f}x", va="center", ha="left", fontsize=6.6, color=edgs[gi], fontweight="bold")

    ax2.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)
    ax2.set_yticks(y)
    ax2.set_yticklabels(ylabs, fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 18.2)
    ax2.set_xlabel("Speedup vs Stock RELION 5.1.1 on Same Workstation (linear scale)")
    ax2.set_title("B. Speedup vs Stock 5.1.1 Across All 6 GPU Tiers (0 OOMs)")
    ax2.grid(axis="x", alpha=0.7)
    ax2.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02), ncol=1, fontsize=7.6)

    fig.suptitle("Cross-Architecture Validation: 6 GPU Tiers Across Turing (sm_75), Ampere (sm_86), Ada (sm_89), and Blackwell (sm_120)",
                 fontsize=12.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = HERE / "fig2_cross_architecture_gpus.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 3: Bayesian Polishing (4 CPU Tiers) & Parameter Sensitivity Sweeps
# ==============================================================================
def make_fig3(data):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.6, 5.7), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})

    pm = data["fig3_deep_dive"]["polishing_modes"]
    plabs = [m["label"] for m in pm]
    pst = [m["stock_s"] for m in pm]
    pcpu = [m["neon_cpu_s"] for m in pm]
    pgpu = [m["neon_gpu_s"] for m in pm]
    x1 = np.arange(len(plabs))
    w1 = 0.27

    b_st = ax1.bar(x1 - w1, pst, w1, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="Stock 5.1.1 CPU (matched --j)")
    b_cp = ax1.bar(x1, pcpu, w1, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label="Neon CPU (matched --j)")
    b_gp = ax1.bar(x1 + w1, pgpu, w1, color=C_ALT, edgecolor=C_ALT_D, linewidth=0.8, label="Neon GPU (--gpu / 2-GPU MPI)")

    annotate_vbars(ax1, b_st, "{:.0f}s", fontsize=7.0, color=C_MUTED)
    annotate_vbars(ax1, b_cp, "{:.1f}s", fontsize=6.5, color=C_NEON_D, dx=-4, dy=3,
                   extra=[f"{s/c:.1f}x" for s, c in zip(pst, pcpu)])
    annotate_vbars(ax1, b_gp, "{:.1f}s", fontsize=6.5, color=C_ALT_D, dx=5, dy=3,
                   extra=[f"{s/g:.1f}x" for s, g in zip(pst, pgpu)])

    ax1.set_ylim(0, 620)
    ax1.set_ylabel("Wall Time (seconds, linear scale)")
    ax1.set_title("A. Bayesian Polishing Across 4 CPU Tiers (Beta-Gal)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(plabs, fontsize=7.7)
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(loc="upper left", fontsize=7.8)

    cs = data["fig3_deep_dive"]["class2d_sweeps"]
    clabs = [c["label"] for c in cs]
    cst = [c["stock_s"] for c in cs]
    cne = [c["neon_s"] for c in cs]
    x2 = np.arange(len(clabs))
    w2 = 0.36

    ver = data["metadata"].get("version", "v5.0.3")
    c1 = ax2.bar(x2 - w2/2, cst, w2, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="Stock 5.1.1")
    c2 = ax2.bar(x2 + w2/2, cne, w2, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label=f"Neon {ver}")
    annotate_vbars(ax2, c1, "{:.0f}s", fontsize=7.2, color=C_MUTED)
    annotate_vbars(ax2, c2, "{:.0f}s", fontsize=7.4, color=C_NEON_D,
                   extra=[f"{s/n:.1f}x" for s, n in zip(cst, cne)])

    ax2.set_ylim(0, 560)
    ax2.set_ylabel("Wall Time (seconds, linear scale)")
    ax2.set_title("B. Class2D VDAM Sensitivity (80S 20k, 2x 4090)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(clabs, fontsize=8.0)
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(loc="upper left", fontsize=8.0)

    ps = data["fig3_deep_dive"]["polish_sweeps"]
    slabs = [p["label"] for p in ps]
    sst = [p["stock_s"] for p in ps]
    sgpu = [p["neon_gpu_s"] for p in ps]
    scpu = [p["neon_cpu_s"] for p in ps]
    x3 = np.arange(len(slabs))
    w3 = 0.27

    ax3.bar(x3 - w3, sst, w3, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="Stock CPU (--j 24)")
    ax3.bar(x3, sgpu, w3, color=C_ALT, edgecolor=C_ALT_D, linewidth=0.8, label="Neon GPU (--gpu 0 -j 8)")
    p3 = ax3.bar(x3 + w3, scpu, w3, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label="Neon CPU (--j 24)")

    annotate_vbars(ax3, p3, "{:.1f}s", fontsize=6.9, color=C_NEON_D, dx=3, dy=3,
                   extra=[f"{s/c:.1f}x" for s, c in zip(sst, scpu)])

    ax3.set_ylim(0, 285)
    ax3.set_ylabel("Wall Time (seconds, linear scale)")
    ax3.set_title("C. Polishing Parameter Invariance (CC >= 0.99999)")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(slabs, fontsize=7.9)
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(loc="upper right", fontsize=7.9)

    fig.suptitle(f"RELION-5 Neon {ver} Deep Dive: Bayesian Polishing CPU/GPU Crossover & Parameter Sensitivity",
                 fontsize=13.2, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = HERE / "fig3_class2d_initmodel_polishing.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 4: 100% Public EMPIAR-10028 Large-Box Scaling (360^3 / 448^3 / 512^3)
# ==============================================================================
def make_fig4(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 6.0), gridspec_kw={"width_ratios": [1.15, 1.15]})
    jobs = data["fig4_large_box"]["public_80s_30k"]
    labels = [j["label"] for j in jobs]
    sp = [j["stock_s"] / j["neon_s"] for j in jobs]
    vram = [j["vram_gib"] for j in jobs]
    neons = [j["neon_s"] for j in jobs]
    cols = [TIER_COL[j["tier"]][0] for j in jobs]
    edgs = [TIER_COL[j["tier"]][1] for j in jobs]

    # Left: Speedup vs Stock 5.1.1 (linear) across 360/448/512^3 and 3 2-GPU tiers
    y = np.arange(len(labels))
    ax1.barh(y, sp, 0.64, color=cols, edgecolor=edgs, linewidth=0.85)
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)
    for yi, (val, j, ec) in enumerate(zip(sp, jobs, edgs)):
        ax1.text(val + 0.14, yi, f"{val:.2f}x  ({j['stock_s']:.0f}s -> {j['neon_s']:.0f}s)",
                 va="center", ha="left", fontsize=7.9, fontweight="bold", color=ec)

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl.replace("\n", " ") for lbl in labels], fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 11.8)
    ax1.set_xlabel("Speedup vs Stock RELION 5.1.1 (linear scale, higher is faster)")
    ax1.set_title("A. Large-Box 3D Speedups (Public EMPIAR-10028 30k Upsampled)")
    ax1.grid(axis="x", alpha=0.7)

    # Right: Peak GPU VRAM & Wall Time across 360^3 / 448^3 / 512^3 (0 OOMs on 20-24 GiB!)
    x = np.arange(len(labels))
    bv = ax2.bar(x, vram, 0.62, color=cols, edgecolor=edgs, linewidth=0.85)
    ax2.axhline(24.0, color=C_WARN, linestyle="--", linewidth=1.3, label="24 GiB Limit (4090 / PRO 4000 BlkW)")
    ax2.axhline(20.0, color=C_ADA4K_D, linestyle=":", linewidth=1.4, label="20 GiB Limit (RTX 4000 Ada)")

    for b, sec, ec in zip(bv, neons, edgs):
        hval = b.get_height()
        if hval >= 17.5:
            ax2.annotate(f"{hval:.1f}G\n({sec:.0f}s)", xy=(b.get_x() + b.get_width()/2.0, hval - 0.5),
                         xytext=(0, 0), textcoords="offset points",
                         ha="center", va="top", fontsize=6.8, color="#FFFFFF", fontweight="bold")
        else:
            ax2.annotate(f"{hval:.1f}G\n({sec:.0f}s)", xy=(b.get_x() + b.get_width()/2.0, hval),
                         xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=6.8, color=ec, fontweight="bold")

    ax2.set_ylim(0, 30.5)
    ax2.set_ylabel("Peak GPU VRAM (GiB, linear scale)")
    ax2.set_title("B. Peak GPU VRAM & Wall Time (0 OOMs up to 512^3 + Blush)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.4, rotation=22, ha="right")
    ax2.grid(axis="y", alpha=0.7)

    ram_info = data["fig4_large_box"]["ram_512_blush_gib"]
    handles = [
        mpatches.Patch(facecolor=C_NEON, edgecolor=C_NEON_D, label="2x RTX 4090 (24 GiB)"),
        mpatches.Patch(facecolor=C_BLKW, edgecolor=C_BLKW_D, label="2x RTX PRO 4000 Blackwell (24 GiB)"),
        mpatches.Patch(facecolor=C_ADA4K, edgecolor=C_ADA4K_D, label="2x RTX 4000 Ada (20 GiB)"),
        plt.Line2D([0], [0], color=C_WARN, linestyle="--", linewidth=1.3, label="24 GiB VRAM Limit"),
        plt.Line2D([0], [0], color=C_ADA4K_D, linestyle=":", linewidth=1.4, label="20 GiB VRAM Limit"),
    ]
    ax2.legend(handles=handles, loc="upper left", fontsize=7.4)
    ax2.text(0.98, 0.96,
             f"512^3 + Blush Host RAM (2x Blackwell):\n"
             f"Stock: {ram_info['stock']:.1f} GiB -> Neon: {ram_info['neon']:.1f} GiB (-64%)\n"
             f"Zero --free_gpu_memory tuning on 20-24 GiB",
             transform=ax2.transAxes, ha="right", va="top", fontsize=7.7,
             bbox=dict(boxstyle="round,pad=0.32", facecolor="#E6F7F2", edgecolor=C_NEON))

    fig.suptitle("100% Public Large-Box 3D Scaling (EMPIAR-10028 80S Upsampled to 448^3 & 512^3, --pad 2, 0 OOMs)",
                 fontsize=12.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = HERE / "fig4_large_box_scaling.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 5: Full End-to-End SPA Pipeline Speedups [Log10 Scale]
# ==============================================================================
def make_fig5(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 7.6), gridspec_kw={"width_ratios": [1.08, 1.0]})

    bg = data["fig5_pipeline"]["betagal"]
    bg_stages = [r["stage"] for r in bg]
    bg_4090 = [r["sp_4090"] for r in bg]
    bg_blkw = [r["sp_blkw"] for r in bg]
    bg_3080 = [r["sp_3080"] for r in bg]
    y1 = np.arange(len(bg_stages))
    h1 = 0.26

    ax1.barh(y1 - h1, bg_4090, h1, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.7, label="Workstation A: 2x RTX 4090 / 24C")
    ax1.barh(y1,      bg_blkw, h1, color=C_BLKW, edgecolor=C_BLKW_D, linewidth=0.7, label="Workstation E: 2x PRO 4000 BlkW / 12C")
    ax1.barh(y1 + h1, bg_3080, h1, color=C_3080, edgecolor=C_3080_D, linewidth=0.7, label="Workstation C: 1x RTX 3080 Ti / 14C")
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)

    for yi, (v4, vb, v3) in enumerate(zip(bg_4090, bg_blkw, bg_3080)):
        ax1.text(v4 * 1.06, yi - h1, f"{v4:.1f}x", va="center", ha="left", fontsize=7.3, fontweight="bold", color=C_NEON_D)
        ax1.text(vb * 1.06, yi,      f"{vb:.1f}x", va="center", ha="left", fontsize=7.3, fontweight="bold", color=C_BLKW_D)
        ax1.text(v3 * 1.06, yi + h1, f"{v3:.1f}x", va="center", ha="left", fontsize=7.3, fontweight="bold", color=C_3080_D)

    ax1.set_xscale("log")
    ax1.set_xlim(1, 32)
    ax1.set_xticks([1, 2, 5, 10, 20])
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.set_xticklabels(["1x", "2x", "5x", "10x", "20x"])
    ax1.set_yticks(y1)
    ax1.set_yticklabels(bg_stages, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlabel("Speedup vs Stock RELION 5.1.1 [Log10 Scale]")
    ax1.set_title("A. EMPIAR-10204 Beta-Galactosidase (256^3) [Log10 Scale]")
    ax1.grid(axis="x", which="both", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.0)

    r80 = data["fig5_pipeline"]["ribosome_80s"]
    r_stages = [r["stage"] for r in r80]
    r_sp = [r["sp"] for r in r80]
    r_txt = [r["time_txt"] for r in r80]
    y2 = np.arange(len(r_stages))

    ax2.barh(y2, r_sp, 0.62, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label="Workstation A: 2x RTX 4090 (sm_89)")
    ax2.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)

    for yi, (val, tstr) in enumerate(zip(r_sp, r_txt)):
        ax2.text(val * 1.07, yi, f"{val:.1f}x  ({tstr})", va="center", ha="left",
                 fontsize=7.9, fontweight="bold", color=C_NEON_D)

    ax2.set_xscale("log")
    ax2.set_xlim(1, 750)
    ax2.set_xticks([1, 2, 5, 10, 20, 50, 100, 200])
    ax2.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax2.set_xticklabels(["1x", "2x", "5x", "10x", "20x", "50x", "100x", "200x"])
    ax2.set_yticks(y2)
    ax2.set_yticklabels(r_stages, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Speedup vs Stock RELION 5.1.1 [Log10 Scale]")
    ax2.set_title("B. EMPIAR-10028 80S (360-512^3) & EMPIAR-10180 [Log10 Scale]")
    ax2.grid(axis="x", which="both", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.2)

    ver = data["metadata"].get("version", "v5.0.3")
    fig.suptitle(f"End-to-End Single-Particle Pipeline Speedups: RELION-5 Neon {ver} vs Stock RELION 5.1.1 [Log10 Scale]",
                 fontsize=13.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig5_full_spa_pipeline.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 6: 3-Host Saturation Tuning & Gold-Standard Compliance Audit
# ==============================================================================
def make_fig6(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 6.0), gridspec_kw={"width_ratios": [1.22, 1.0]})

    sw = data["fig6_tuning_gold"]["sweep_3host_it021"]
    labels = sw["labels"]
    x = np.arange(len(labels))
    w = 0.27

    b1 = ax1.bar(x - w, sw["ws_a_4090_s"], w, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.7, label="2x RTX 4090 (24C)")
    b2 = ax1.bar(x,     sw["ws_e_blkw_s"], w, color=C_BLKW, edgecolor=C_BLKW_D, linewidth=0.7, label="2x PRO 4000 BlkW (12C)")
    b3 = ax1.bar(x + w, sw["ws_b_ada_s"],  w, color=C_ADA4K, edgecolor=C_ADA4K_D, linewidth=0.7, label="2x RTX 4000 Ada (12C)")

    annotate_vbars(ax1, b1, "{:.0f}s", fontsize=6.6, color=C_NEON_D, dy=2)
    annotate_vbars(ax1, b2, "{:.0f}s", fontsize=6.6, color=C_BLKW_D, dy=2)
    annotate_vbars(ax1, b3, "{:.0f}s", fontsize=6.6, color=C_ADA4K_D, dy=2)

    ax1.set_ylim(0, 108)
    ax1.set_ylabel("80S it021 Local Iteration Wall Time (seconds, lower is faster)")
    ax1.set_title("A. Multi-Host Saturation Sweep (-np / -j / --pool, 105k 360^3)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(loc="upper left", fontsize=8.0)
    ver = data["metadata"].get("version", "v5.0.3")
    ax1.text(0.98, 0.96,
             "* v5.0.3+ adaptive GPU scorer cap eliminates -j 12..24 slowdown:\n"
             "  4090: 32.3s (-j 8) vs 33.6s (-j 12) vs 33.7s (-j 24)\n"
             "  1->2 GPU: 1.60-1.79x | -np 3 -j 8 --pool 64..128 optimal",
             transform=ax1.transAxes, ha="right", va="top", fontsize=7.6,
             bbox=dict(boxstyle="round,pad=0.30", facecolor="#E6F7F2", edgecolor=C_NEON))

    gs = data["fig6_tuning_gold"]["gold_standard"]
    mlabs = [g["metric"] for g in gs]
    mvals = [g["val"] for g in gs]
    role_col = {"pass": C_NEON, "info": C_BLKW, "alt": C_ALT}
    mcols = [role_col[g["role"]] for g in gs]
    y2 = np.arange(len(mlabs))

    ax2.barh(y2, mvals, 0.60, color=mcols, edgecolor="#24292F", linewidth=0.7)
    for yi, v in enumerate(mvals):
        lbl = f"{v:.6f}" if v > 0.99 else f"{v:.4f}"
        ax2.text(min(v + 0.025, 1.03), yi, lbl, va="center", ha="left", fontsize=8.2, fontweight="bold", color=C_TEXT)

    ax2.set_yticks(y2)
    ax2.set_yticklabels(mlabs, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.28)
    ax2.set_xlabel("Correlation / FSC Value (linear scale)")
    ax2.set_title("B. Gold-Standard Cryo-EM Compliance Audit (100% PASS)")
    ax2.grid(axis="x", alpha=0.7)
    nc = data["fig6_tuning_gold"]["null_6A_controls"]
    js_str = data["metadata"].get("stock51_jobstar_compat", "18/18").split()[0]
    ax2.text(0.98, 0.03,
             f"_rlnRandomSubset mismatches: 0 / 105,247\n"
             f">6 A Null: Stock {nc['stock_res_A']:.2f} A | PPS {nc['pps_res_A']:.2f} A |\n"
             f"  DynMask {nc['dynmask_res_A']:.2f} A (no overfit in test)\n"
             f"Half-2 Canary: 0.0000 | Edge: 100/100 + v5.0.4-v5.0.7 =2\n"
             f"Stock 5.1.1 default job.star: {js_str} (0 warnings)",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.0,
             bbox=dict(boxstyle="round,pad=0.30", facecolor="#E6F7F2", edgecolor=C_NEON))

    fig.suptitle(f"RELION-5 Neon {ver}: Multi-Workstation Saturation Tuning & Gold-Standard Verification",
                 fontsize=13.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = HERE / "fig6_tuning_and_gold_standard.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 7 (NEW): Class3D K/T/Blush/Skip Sweep & SIDESPLITTER CPU vs GPU Matrix
# ==============================================================================
def make_fig7(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 6.0), gridspec_kw={"width_ratios": [1.32, 1.0]})
    d7 = data["fig7_c3d_and_features"]
    sw = d7["c3d_k_sweep_360_blush"]
    ks = sw["ks"]
    x = np.arange(len(ks))
    series = [
        ("2x RTX 4090 (24G)", sw["4090_x2"], "4090"),
        ("2x PRO 4000 BlkW (24G)", sw["blkw_x2"], "blackwell"),
        ("2x RTX 4000 Ada (20G)", sw["ada4k_x2"], "ada4k"),
        ("1x RTX 3080 Ti (12G)", sw["3080ti"], "3080ti"),
        ("1x RTX 2080 Ti (11G)", sw["2080ti"], "2080ti"),
        ("1x Quadro RTX 5000 (16G)", sw["q5000"], "q5000"),
    ]
    w = 0.13
    offs = np.linspace(-2.5 * w, 2.5 * w, 6)
    for idx, (lbl, vals, tier) in enumerate(series):
        c, ec = TIER_COL[tier]
        bars = ax1.bar(x + offs[idx], vals, w * 0.92, color=c, edgecolor=ec, linewidth=0.65, label=lbl)
        if idx in (0, 1, 3):
            annotate_vbars(ax1, bars, "{:.1f}x", fontsize=6.4, color=ec, dy=2)

    ax1.axhline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)
    ax1.set_ylim(0, 15.6)
    ax1.set_ylabel("Speedup vs Stock RELION 5.1.1 (linear scale)")
    ax1.set_title("A. 360^3 Class3D + Blush Parameter Sweep (K=2..8, Align vs Skip)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ks, fontsize=8.4)
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.6)

    ss = d7["sidesplitter_modes_ws_a"]
    slabs = [s["label"] for s in ss]
    st_cpu = [s["stock_cpu_s"] for s in ss]
    ne_cpu = [s["neon_cpu_s"] for s in ss]
    ne_gpu = [s["neon_gpu_s"] for s in ss]
    xs = np.arange(len(slabs))
    ws = 0.27

    b_s = ax2.bar(xs - ws, st_cpu, ws, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="Stock SIDESPLITTER CPU")
    b_c = ax2.bar(xs,      ne_cpu, ws, color=C_BLKW, edgecolor=C_BLKW_D, linewidth=0.8, label="Neon SIDESPLITTER CPU")
    b_g = ax2.bar(xs + ws, ne_gpu, ws, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label="Neon SIDESPLITTER GPU (--gpu)")

    annotate_vbars(ax2, b_s, "{:.0f}s", fontsize=7.3, color=C_MUTED, dy=2)
    annotate_vbars(ax2, b_c, "{:.0f}s", fontsize=7.2, color=C_BLKW_D, dy=2,
                   extra=[f"{s/c:.1f}x" for s, c in zip(st_cpu, ne_cpu)])
    annotate_vbars(ax2, b_g, "{:.1f}s", fontsize=7.3, color=C_NEON_D, dy=2,
                   extra=[f"{s/g:.0f}x" for s, g in zip(st_cpu, ne_gpu)])

    ax2.set_ylim(0, 275)
    ax2.set_ylabel("Wall Time per Half-Map Pair (seconds, linear scale)")
    ax2.set_title("B. SIDESPLITTER v1.2 Acceleration (256^3 & 360^3, 24C + RTX 4090)")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(slabs, fontsize=8.4)
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.suptitle("Class3D Parameter Sweep (6 GPU Tiers) & Opt-In SIDESPLITTER GPU Acceleration (35-61x)",
                 fontsize=13.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = HERE / "fig7_class3d_and_features_matrix.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 8 (NEW): Silicon Scaling Unlock (Stock vs Neon) & Cold-Cache NVMe vs NFS
# ==============================================================================
def make_fig8(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 6.0), gridspec_kw={"width_ratios": [1.30, 1.0]})
    d8 = data["fig8_hardware_and_io"]

    su = d8["silicon_unlock_vs_ada"]
    slabs = [r["label"] for r in su]
    x = np.arange(len(slabs))
    w = 0.20

    ver = data["metadata"].get("version", "v5.0.3")
    b1 = ax1.bar(x - 1.5*w, [r["stock_blkw_vs_ada"] for r in su], w, color="#A0AAB4", edgecolor="#424A53", linewidth=0.7, label="Stock 5.1.1: Blackwell / Ada (same 12C CPU)")
    b2 = ax1.bar(x - 0.5*w, [r["neon_blkw_vs_ada"]  for r in su], w, color=C_BLKW, edgecolor=C_BLKW_D, linewidth=0.8, label=f"Neon {ver}: Blackwell / Ada (same 12C CPU)")
    b3 = ax1.bar(x + 0.5*w, [r["stock_4090_vs_ada"] for r in su], w, color=C_STOCK, edgecolor="#24292F", linewidth=0.7, label="Stock 5.1.1: 2x 4090 (24C) / Ada (12C)")
    b4 = ax1.bar(x + 1.5*w, [r["neon_4090_vs_ada"]  for r in su], w, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label=f"Neon {ver}: 2x 4090 (24C) / Ada (12C)")

    for bars, col, dx in [(b1, C_MUTED, -2), (b2, C_BLKW_D, -1), (b3, "#24292F", 1), (b4, C_NEON_D, 2)]:
        for b in bars:
            h = b.get_height()
            if h < 1.06:
                ax1.annotate(f"{h:.2f}x", xy=(b.get_x() + b.get_width()/2.0, h - 0.05),
                             xytext=(0, 0), textcoords="offset points",
                             ha="center", va="top", fontsize=5.8, color="#FFFFFF", fontweight="bold")
            else:
                ax1.annotate(f"{h:.2f}x", xy=(b.get_x() + b.get_width()/2.0, h),
                             xytext=(dx, 2), textcoords="offset points",
                             ha="center", va="bottom", fontsize=6.2, color=col, fontweight="bold")

    ax1.axhline(1.0, color=C_WARN, linestyle="--", linewidth=1.2, label="1.00x (2x RTX 4000 Ada baseline)")
    ax1.set_ylim(0, 2.95)
    ax1.set_ylabel("Relative Throughput vs 2x RTX 4000 Ada (higher is faster)")
    ax1.set_title("A. Stock Flattens Fast GPUs; Neon Unlocks Hardware Scaling")
    ax1.set_xticks(x)
    ax1.set_xticklabels(slabs, fontsize=8.0)
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(loc="upper left", fontsize=7.6)

    io = d8["cold_cache_nvme_vs_nfs"]
    ilabs = [r["label"] for r in io]
    nvme = [r["nvme_s"] for r in io]
    nfs = [r["nfs_s"] for r in io]
    xi = np.arange(len(ilabs))
    wi = 0.36

    bn = ax2.bar(xi - wi/2, nvme, wi, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label="Local NVMe (cold page cache)")
    bf = ax2.bar(xi + wi/2, nfs,  wi, color=C_WARN, edgecolor="#8A3B00", linewidth=0.8, label="Shared NFS (cold page cache)")

    annotate_vbars(ax2, bn, "{:.0f}s", fontsize=7.5, color=C_NEON_D, dy=2)
    annotate_vbars(ax2, bf, "{:.0f}s", fontsize=7.5, color="#8A3B00", dy=2,
                   extra=[f"{f/n:.1f}x slow" for n, f in zip(nvme, nfs)])

    ax2.set_ylim(0, 710)
    ax2.set_ylabel("Wall Time (seconds, 20k 360^3 3-iter Refine3D)")
    ax2.set_title("B. Cold-Cache NVMe vs Shared NFS (Page Cache Evicted)")
    ax2.set_xticks(xi)
    ax2.set_xticklabels(ilabs, fontsize=8.2)
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.suptitle("Systems Architecture Insights: GPU Silicon Scaling Unlock (Ada vs Blackwell vs 4090) & Storage I/O Impact",
                 fontsize=12.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = HERE / "fig8_hardware_scaling_and_io.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 9 (NEW): RELION-5 Neon v5.0.3 Release Gains vs v5.0.0 / v5.0.2
# ==============================================================================
def make_fig9(data):
    d9 = data["fig9_v503_gains"]
    fig, axes = plt.subplots(2, 2, figsize=(17.2, 10.6))
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: 1083^3 (360^3 --pad 3, >30 GiB) Exact FP64 Slab/Pencil GPU M-step
    sl = d9["slab1083_pad3"]
    sl_labs = [s["label"] for s in sl]
    sl_cpu = [s["cpu_s"] for s in sl]
    sl_gpu = [s["gpu_s"] for s in sl]
    sl_cols = [TIER_COL[s["tier"]][0] for s in sl]
    sl_edgs = [TIER_COL[s["tier"]][1] for s in sl]
    xa = np.arange(len(sl_labs))
    wa = 0.36

    b_c = ax1.bar(xa - wa/2, sl_cpu, wa, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="v5.0.2 CPU FFTW Fallback (RELION_RECON_SLAB_GPU=0)")
    b_g = ax1.bar(xa + wa/2, sl_gpu, wa, color=sl_cols, edgecolor=sl_edgs, linewidth=0.85, label="v5.0.3 Exact FP64 GPU Slab/Pencil (0 OOMs)")
    annotate_vbars(ax1, b_c, "{:.0f}s", fontsize=7.3, color=C_MUTED, dy=2)
    for b, cpu_s, gpu_s, ec in zip(b_g, sl_cpu, sl_gpu, sl_edgs):
        ax1.annotate(f"{gpu_s:.0f}s\n{cpu_s/gpu_s:.1f}x", xy=(b.get_x() + b.get_width()/2.0, gpu_s),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.3, color=ec, fontweight="bold")
    ax1.set_ylim(0, 1180)
    ax1.set_ylabel("Wall Time (seconds, lower is faster)")
    ax1.set_title("A. Large-Box 1083^3 (--pad 3, >30 GiB) Exact FP64 GPU M-Step")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(sl_labs, fontsize=8.0)
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(loc="upper left", fontsize=7.8)
    sp = d9["slab1083_parity"]
    ax1.text(0.98, 0.96, f"FP64 Parity (4090): r = {sp['pearson_r']:.12f}\nrms_rel = {sp['rms_rel']:.2e} | 0 OOMs down to 11 GiB",
             transform=ax1.transAxes, ha="right", va="top", fontsize=7.6,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#E6F7F2", edgecolor=C_NEON))

    # Panel B: Refine3D High---j Scaling Fix (v5.0.0 vs v5.0.3)
    ts = d9["thread_scaling_fix"]
    xb = np.arange(len(ts["labels"]))
    wb = 0.36
    b0 = ax2.bar(xb - wb/2, ts["v500_s"], wb, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="Neon v5.0.0 / v5.0.2 (uncapped GPU scorers)")
    b3 = ax2.bar(xb + wb/2, ts["v503_s"], wb, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label="Neon v5.0.3 (adaptive GPU scorer cap)")
    annotate_vbars(ax2, b0, "{:.1f}s", fontsize=7.4, color=C_MUTED, dy=2)
    annotate_vbars(ax2, b3, "{:.1f}s", fontsize=7.4, color=C_NEON_D, dy=2,
                   extra=[f"{o/n:.2f}x" if o/n >= 1.04 else "" for o, n in zip(ts["v500_s"], ts["v503_s"])])
    ax2.set_ylim(0, 66)
    ax2.set_ylabel("80S it021 Iteration Wall Time (seconds)")
    ax2.set_title("B. Refine3D High --j Thread-Scaling Fix (105k 360^3)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(ts["labels"], fontsize=8.0)
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(loc="upper left", fontsize=8.0)

    # Panel C: CtfRefine --reg_defocus_sigma 300 (v5.0.2 vs v5.0.3 across all 5 workstations)
    cf = d9["ctf_reg_sig300"]
    xc = np.arange(len(cf))
    wc = 0.36
    c_old = [r["v502_s"] for r in cf]
    c_new = [r["v503_s"] for r in cf]
    c_cols = [TIER_COL[r["tier"]][0] for r in cf]
    c_edgs = [TIER_COL[r["tier"]][1] for r in cf]
    bc0 = ax3.bar(xc - wc/2, c_old, wc, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="Neon v5.0.2")
    bc1 = ax3.bar(xc + wc/2, c_new, wc, color=c_cols, edgecolor=c_edgs, linewidth=0.85, label="Neon v5.0.3 (GPU FP64 L-BFGS)")
    annotate_vbars(ax3, bc0, "{:.1f}s", fontsize=7.4, color=C_MUTED, dy=2)
    for b, o, n, ec in zip(bc1, c_old, c_new, c_edgs):
        ax3.annotate(f"{n:.1f}s\n{o/n:.1f}x", xy=(b.get_x() + b.get_width()/2.0, n),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.4, color=ec, fontweight="bold")
    ax3.set_ylim(0, 64)
    ax3.set_ylabel("Wall Time (seconds, Beta-Gal --reg_defocus_sigma 300)")
    ax3.set_title("C. Regularized CtfRefine GPU Acceleration (3.8x-6.7x Faster)")
    ax3.set_xticks(xc)
    ax3.set_xticklabels([r["label"] for r in cf], fontsize=8.2)
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(loc="upper left", fontsize=8.0)

    # Panel D: 1-GPU Class2D VDAM (v5.0.0 vs v5.0.3 across all 6 GPU tiers) + NFS note
    vd = d9["vdam_1gpu_and_polish"]["vdam_1gpu"]
    xd = np.arange(len(vd))
    wd = 0.36
    v_old = [r["v500_s"] for r in vd]
    v_new = [r["v503_s"] for r in vd]
    v_cols = [TIER_COL[r["tier"]][0] for r in vd]
    v_edgs = [TIER_COL[r["tier"]][1] for r in vd]
    bd0 = ax4.bar(xd - wd/2, v_old, wd, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="Neon v5.0.0")
    bd1 = ax4.bar(xd + wd/2, v_new, wd, color=v_cols, edgecolor=v_edgs, linewidth=0.85, label="Neon v5.0.3 (VDAM Host-Pipeline Opt)")
    annotate_vbars(ax4, bd0, "{:.0f}s", fontsize=7.2, color=C_MUTED, dy=2)
    for b, o, n, ec in zip(bd1, v_old, v_new, v_edgs):
        ax4.annotate(f"{n:.0f}s\n{o/n:.2f}x", xy=(b.get_x() + b.get_width()/2.0, n),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.2, color=ec, fontweight="bold")
    ax4.set_ylim(0, 720)
    ax4.set_ylabel("Wall Time (seconds, 80S 105k K=100 200it 1-GPU)")
    ax4.set_title("D. 1-GPU Class2D VDAM Speedup Across All 6 GPU Tiers")
    ax4.set_xticks(xd)
    ax4.set_xticklabels([r["label"] for r in vd], fontsize=8.0)
    ax4.grid(axis="y", alpha=0.7)
    ax4.legend(loc="upper left", fontsize=8.0)
    nf = d9["vdam_1gpu_and_polish"]["nfs_warm_1082_ms"]
    ax4.text(0.02, 0.72,
             f"Also in v5.0.3 (1,082 NFS .mrcs stacks):\n"
             f"  Warm-cache NFS: {nf['opt0_iter0']:.0f} -> {nf['opt1_iter0']:.0f} ms ({nf['opt0_iter0']/nf['opt1_iter0']:.2f}x)\n"
             f"  Steady-state: {nf['opt0_steady']:.1f} -> {nf['opt1_steady']:.1f} ms/it ({nf['opt0_steady']/nf['opt1_steady']:.2f}x)\n"
             f"  GPU Polish 2-GPU MPI: 1.24x-1.87x faster (exact FP64)",
             transform=ax4.transAxes, ha="left", va="top", fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF8E6", edgecolor=C_ALT))

    fig.suptitle("RELION-5 Neon v5.0.3 Release Gains Over v5.0.0 / v5.0.2 (All Default-ON, Math-Preserving)",
                 fontsize=13.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig9_v503_release_gains.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 10 (NEW): RELION-5 Neon v5.0.4 Release Gains Over v5.0.3 (Group A + B)
# ==============================================================================
def make_fig10(data):
    d10 = data["fig10_v504_gains"]
    fig, axes = plt.subplots(2, 2, figsize=(17.4, 10.8))
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: 2-GPU Class2D VDAM vs 1-GPU across all 4 2-GPU workstations
    vd = d10["vdam_2gpu_vs_1gpu"]
    xa = np.arange(len(vd))
    wa = 0.26
    v_old2 = [r["v503_2gpu_s"] for r in vd]
    v_new1 = [r["v504_1gpu_s"] for r in vd]
    v_new2 = [r["v504_2gpu_s"] for r in vd]
    cols_a = [TIER_COL[r["tier"]][0] for r in vd]
    edgs_a = [TIER_COL[r["tier"]][1] for r in vd]

    ba0 = ax1.bar(xa - wa, v_old2, wa, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="v5.0.3 2-GPU VDAM")
    ba1 = ax1.bar(xa,      v_new1, wa, color="#B6C2CF", edgecolor="#424A53", linewidth=0.75, label="v5.0.4 1-GPU VDAM")
    ba2 = ax1.bar(xa + wa, v_new2, wa, color=cols_a, edgecolor=edgs_a, linewidth=0.9, label="v5.0.4 2-GPU VDAM (fastest)")
    annotate_vbars(ax1, ba0, "{:.0f}s", fontsize=7.0, color=C_MUTED, dy=2)
    annotate_vbars(ax1, ba1, "{:.0f}s", fontsize=7.0, color="#424A53", dy=2)
    for b, o, n, ec in zip(ba2, v_old2, v_new2, edgs_a):
        ax1.annotate(f"{n:.0f}s\n{o/n:.2f}x", xy=(b.get_x() + b.get_width()/2.0, n),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.2, color=ec, fontweight="bold")
    ax1.set_ylim(0, 265)
    ax1.set_ylabel("Wall Time (seconds, 80S 105k K=100 200 it)")
    ax1.set_title("A. 2-GPU Class2D VDAM Beats 1-GPU on Every 2-GPU Host")
    ax1.set_xticks(xa)
    ax1.set_xticklabels([r["label"] for r in vd], fontsize=8.0)
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(loc="upper left", fontsize=7.8)

    # Panel B: Multi-Body 2-Body Zero-Copy GPU Acceleration Across All 5 Workstations
    mb = d10["multibody_5ws"]
    xb = np.arange(len(mb))
    wb = 0.36
    mb_old = [r["v503_s"] for r in mb]
    mb_new = [r["v504_s"] for r in mb]
    cols_b = [TIER_COL[r["tier"]][0] for r in mb]
    edgs_b = [TIER_COL[r["tier"]][1] for r in mb]

    bb0 = ax2.bar(xb - wb/2, mb_old, wb, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="v5.0.3 (RELION_MULTIBODY_GPU_OPT=0)")
    bb1 = ax2.bar(xb + wb/2, mb_new, wb, color=cols_b, edgecolor=edgs_b, linewidth=0.85, label="v5.0.4 Zero-Copy Multi-Body GPU (0 OOMs)")
    annotate_vbars(ax2, bb0, "{:.0f}s", fontsize=7.2, color=C_MUTED, dy=2)
    for b, o, n, ec in zip(bb1, mb_old, mb_new, edgs_b):
        ax2.annotate(f"{n:.0f}s\n{o/n:.2f}x", xy=(b.get_x() + b.get_width()/2.0, n),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.3, color=ec, fontweight="bold")
    ax2.set_ylim(0, 960)
    ax2.set_ylabel("Wall Time (seconds, lower is faster)")
    ax2.set_title("B. Multi-Body 2-Body GPU Acceleration Across All 5 Workstations")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([r["label"] for r in mb], fontsize=7.9)
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(loc="upper right", fontsize=7.7)
    ax2.text(0.98, 0.78,
             "Stock PP Parity: exact 3.6000 A (60S) & 3.8592 A (40S)\n"
             "Half-2 Canary: 0/980 H1 diffs | =2 check: 32/32 PASS",
             transform=ax2.transAxes, ha="right", va="top", fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#E6F7F2", edgecolor=C_NEON))

    # Panel C: Tight-VRAM 2-Stream 1083^3 Slab & Small-L2 diff2_fine Swizzling
    tl = d10["tight_vram_slab_and_l2"]
    xc = np.arange(len(tl))
    wc = 0.36
    tl_old = [r["v503_s"] for r in tl]
    tl_new = [r["v504_s"] for r in tl]
    cols_c = [TIER_COL[r["tier"]][0] for r in tl]
    edgs_c = [TIER_COL[r["tier"]][1] for r in tl]

    bc0 = ax3.bar(xc - wc/2, tl_old, wc, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="v5.0.3 (single-stream / unswizzled fine)")
    bc1 = ax3.bar(xc + wc/2, tl_new, wc, color=cols_c, edgecolor=edgs_c, linewidth=0.85, label="v5.0.4 (2-stream slab / small-L2 fine)")
    annotate_vbars(ax3, bc0, "{:.1f}s", fontsize=7.2, color=C_MUTED, dy=2)
    for b, o, n, ec in zip(bc1, tl_old, tl_new, edgs_c):
        ax3.annotate(f"{n:.1f}s\n{o/n:.2f}x", xy=(b.get_x() + b.get_width()/2.0, n),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.3, color=ec, fontweight="bold")
    ax3.set_ylim(0, 175)
    ax3.set_ylabel("Wall Time (seconds, lower is faster)")
    ax3.set_title("C. Tight-VRAM 1083^3 2-Stream Slab (11-16G) & Small-L2 Fine")
    ax3.set_xticks(xc)
    ax3.set_xticklabels([r["label"] for r in tl], fontsize=7.9)
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(loc="upper left", fontsize=7.7)
    ba = d10["blush_auto_bench"]
    ax3.text(0.02, 0.78,
             f"24G cards stay 100% GPU-resident (0 regression)\n"
             f"Blush opt-in auto-bench (default fp32):\n"
             f"  Blackwell: {ba['blackwell_fp32_ms']:.2f} -> {ba['blackwell_bf16_ms']:.2f} ms ({ba['blackwell_choice']})\n"
             f"  Ada/Ampere/Turing: {ba['ada_4090_choice']}",
             transform=ax3.transAxes, ha="left", va="top", fontsize=7.2,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#EEF6FC", edgecolor=C_BLKW))

    # Panel D: Real-NFS Group A Slow-Storage Acceleration
    ga = d10["group_a_real_nfs"]
    xd = np.arange(len(ga))
    wd = 0.36
    ga_old = [r["v503_s"] for r in ga]
    ga_new = [r["v504_s"] for r in ga]

    bd0 = ax4.bar(xd - wd/2, ga_old, wd, color=C_WARN, edgecolor="#8A3B00", linewidth=0.7, label="v5.0.3 / Legacy NFS (mode=0)")
    bd1 = ax4.bar(xd + wd/2, ga_new, wd, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label="v5.0.4 Slow-Storage & NVMe Cache (mode=1)")
    annotate_vbars(ax4, bd0, "{:.1f}s", fontsize=7.3, color="#8A3B00", dy=2)
    for b, n, r in zip(bd1, ga_new, ga):
        ax4.annotate(f"{n:.1f}s\n{r['note']}", xy=(b.get_x() + b.get_width()/2.0, n),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.2, color=C_NEON_D, fontweight="bold")
    ax4.set_ylim(0, 82)
    ax4.set_ylabel("Wall Time on Real Shared NFS (seconds)")
    ax4.set_title("D. Real-NFS Slow-Storage Pipeline & Persistent NVMe Cache")
    ax4.set_xticks(xd)
    ax4.set_xticklabels([r["label"] for r in ga], fontsize=8.0)
    ax4.grid(axis="y", alpha=0.7)
    ax4.legend(loc="upper right", fontsize=7.8)
    ax4.text(0.98, 0.77,
             "Persistent NVMe Cache (MPI lazy copy-on-first-pass):\n"
             "  Survives 50% Select subset (60/60 hits, 0 NFS reads)\n"
             "  =2 self-check: 4,499 chunks / 3,104 MiB byte-exact\n"
             "  Legacy scratch: 100% PASS | Stock job.star: 18/18",
             transform=ax4.transAxes, ha="right", va="top", fontsize=7.3,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF8E6", edgecolor=C_ALT))

    fig.suptitle("RELION-5 Neon v5.0.4 Release Gains Over v5.0.3 (All 11 Group A + Group B Items, Math-Preserving)",
                 fontsize=13.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig10_v504_release_gains.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 11: v5.0.5 Cryo-ET / STA Full Pipeline Across 5 Workstations & C1
# ==============================================================================
def make_fig11(data):
    d11 = data["fig11_v505_sta"]
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18.6, 11.4))

    # Panel A: Full EMPIAR-10164 STA Pipeline in Workflow Order [Log10 Scale]
    pl = d11["pipeline_order"]
    y = np.arange(len(pl))
    sp = [r["stock_s"] / r["neon_s"] for r in pl]
    ax1.barh(y, sp, 0.68, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label="RELION-5 Neon v5.0.5")
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2, label="Stock RELION 5.1.1 (1.0x)")
    ax1.set_xscale("log")
    ax1.set_xlim(0.8, 1400)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r["label"] for r in pl], fontsize=8.0)
    ax1.invert_yaxis()
    for yi, (v, r) in enumerate(zip(sp, pl)):
        ax1.text(v * 1.12, yi, f"{v:.1f}x ({r['time_txt']})", va="center", ha="left",
                 fontsize=7.6, fontweight="bold", color=C_NEON_D)
    ax1.set_xlabel("Speedup vs Stock RELION 5.1.1 (Log10 scale, higher is faster)")
    ax1.set_title("A. Full EMPIAR-10164 STA Pipeline (2x RTX 4090; MotionCorr 2x BlkW) [Log10 Scale]")
    ax1.grid(axis="x", which="both", alpha=0.65)
    ax1.legend(loc="upper right", fontsize=8.0)

    # Panel B: 5-Workstation Cross-Architecture 2-GPU MPI STA Speedups [Log10 Scale]
    cw = d11["cross_workstation_2gpu"]
    stages = cw["stages"]
    series = cw["series"]
    xb = np.arange(len(stages))
    n_s = len(series)
    wb = 0.80 / n_s
    for idx, s in enumerate(series):
        col, edg = TIER_COL[s["tier"]]
        offs = (idx - (n_s - 1) / 2.0) * wb
        vals = [v if v is not None else 0.0 for v in s["speedups"]]
        bars = ax2.bar(xb + offs, vals, wb * 0.92, color=col, edgecolor=edg, linewidth=0.7, label=s["label"])
        for b, v in zip(bars, s["speedups"]):
            if v is not None and v > 0:
                ax2.annotate(f"{v:.1f}x", xy=(b.get_x() + b.get_width() / 2.0, v),
                             xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                             fontsize=6.1, color=edg, fontweight="bold", rotation=90)
    ax2.set_yscale("log")
    ax2.set_ylim(1.0, 220)
    ax2.axhline(1.0, color=C_STOCK, linestyle="--", linewidth=1.0)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(stages, fontsize=8.1)
    ax2.set_ylabel("2-GPU MPI Speedup vs Stock 5.1.1 (Log10 scale)")
    ax2.set_title("B. 5-Workstation / 4-Gen STA Scaling (EMPIAR-10164) [Log10 Scale]")
    ax2.grid(axis="y", which="both", alpha=0.65)
    ax2.legend(loc="upper right", fontsize=7.3, ncol=2)
    ax2.text(0.02, 0.97, "Note: Q5000+2080Ti Align 2-GPU = 546.7s\n(4C Stock CPU baseline >10h omitted)",
             transform=ax2.transAxes, ha="left", va="top", fontsize=7.1,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#F6F8FA", edgecolor="#D0D7DE"))

    # Panel C: STA relion_refine_mpi Stock vs v5.0.4 vs v5.0.5 (2x RTX 4090)
    rf = d11["refine_sta_v504_vs_v505_4090"]
    xc = np.arange(len(rf))
    wc = 0.27
    s_sp_04 = [r["stock_s"] / r["v504_s"] for r in rf]
    s_sp_05 = [r["stock_s"] / r["v505_s"] for r in rf]
    ax3.bar(xc - wc, [1.0] * len(rf), wc, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="Stock RELION 5.1.1 (1.0x)")
    b04 = ax3.bar(xc, s_sp_04, wc, color=C_ADA4K, edgecolor=C_ADA4K_D, linewidth=0.75, label="Neon v5.0.4 (SPA-only baseline)")
    b05 = ax3.bar(xc + wc, s_sp_05, wc, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label="Neon v5.0.5 (Wave 2 STA engine)")
    for b, v in zip(b04, s_sp_04):
        ax3.annotate(f"{v:.1f}x", xy=(b.get_x() + b.get_width() / 2.0, v),
                     xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.0, color=C_ADA4K_D, fontweight="bold")
    for b, v, r in zip(b05, s_sp_05, rf):
        gain = r["v504_s"] / r["v505_s"]
        ax3.annotate(f"{v:.1f}x\n({gain:.2f}x\nvs 5.0.4)", xy=(b.get_x() + b.get_width() / 2.0, v),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=6.9, color=C_NEON_D, fontweight="bold")
    ax3.set_ylim(0, 19.5)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([r["label"] for r in rf], fontsize=8.0)
    ax3.set_ylabel("Speedup vs Stock RELION 5.1.1 (linear scale)")
    ax3.set_title("C. STA relion_refine_mpi: Stock vs v5.0.4 vs v5.0.5 (2x RTX 4090)")
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(loc="upper right", fontsize=7.9)

    # Panel D: Asymmetric C1 Generalization on EMPIAR-10045 (Yeast 80S Ribosomes, 2x Blackwell)
    c1 = d11["empiar_10045_c1_blackwell"]
    xd = np.arange(len(c1))
    wd = 0.36
    c1_st = [r["stock_s"] for r in c1]
    c1_ne = [r["neon_s"] for r in c1]
    bd0 = ax4.bar(xd - wd / 2, c1_st, wd, color=C_STOCK, edgecolor="#424A53", linewidth=0.75, label="Stock RELION 5.1.1")
    bd1 = ax4.bar(xd + wd / 2, c1_ne, wd, color=C_BLKW, edgecolor=C_BLKW_D, linewidth=0.85, label="RELION-5 Neon v5.0.5 (2-GPU)")
    annotate_vbars(ax4, bd0, "{:.1f}s", fontsize=7.6, color=C_MUTED, dy=2)
    for b, s, n, r in zip(bd1, c1_st, c1_ne, c1):
        ax4.annotate(f"{n:.1f}s\n{s/n:.2f}x\n{r['cc']}", xy=(b.get_x() + b.get_width() / 2.0, n),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.3, color=C_BLKW_D, fontweight="bold")
    ax4.set_ylim(0, 660)
    ax4.set_xticks(xd)
    ax4.set_xticklabels([r["label"] for r in c1], fontsize=8.4)
    ax4.set_ylabel("Wall Time (seconds, lower is faster)")
    ax4.set_title("D. Asymmetric C1 Generalization: EMPIAR-10045 Yeast 80S (2x Blackwell)")
    ax4.grid(axis="y", alpha=0.7)
    ax4.legend(loc="upper left", fontsize=8.0)
    ax4.text(0.02, 0.77,
             "7 tilt-series, 3,120 C1 particles\n"
             "Caught & fixed odd-xdim (w1=833 -> 832)\n"
             "GPU 3D Wiener deconvolution bug\n"
             "Restored exact CC = 1.0000000 on TS_05",
             transform=ax4.transAxes, ha="left", va="top", fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.30", facecolor="#EEF6FC", edgecolor=C_BLKW))

    fig.suptitle("RELION-5 Neon v5.0.5 Full Cryo-ET / STA Pipeline Speedups (100% Public EMPIAR-10164 & EMPIAR-10045)",
                 fontsize=13.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig11_v505_sta_pipeline.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 12: Wave 6B FP64 Plane-Slab, PR #2 Host RAM, Issue #3 BP_COMPACT & Parity
# ==============================================================================
def make_fig12(data):
    d12 = data["fig12_v505_memory_parity"]
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18.6, 11.2))

    # Panel A: Wave 6B O(b^2*N) Plane-Slab FP64 reconstruct_particle across all 5 workstations
    w6 = d12["wave6b_recon_particle"]
    xa = np.arange(len(w6))
    wa = 0.27
    st_a = [r["stock_s"] for r in w6]
    p6_a = [r["pre6b_2gpu_s"] for r in w6]
    w6_a = [r["w6b_2gpu_s"] for r in w6]
    cols_a = [TIER_COL[r["tier"]][0] for r in w6]
    edgs_a = [TIER_COL[r["tier"]][1] for r in w6]
    b0 = ax1.bar(xa - wa, st_a, wa, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="Stock 5.1.1 CPU")
    b1 = ax1.bar(xa, p6_a, wa, color=C_ALT, edgecolor=C_ALT_D, linewidth=0.75, label="v5.0.5 Wave 3 (2-GPU MPI)")
    b2 = ax1.bar(xa + wa, w6_a, wa, color=cols_a, edgecolor=edgs_a, linewidth=0.85, label="v5.0.5 Wave 6B O(b^2*N) (2-GPU MPI)")
    annotate_vbars(ax1, b0, "{:.0f}s", fontsize=6.9, color=C_MUTED, dy=2)
    annotate_vbars(ax1, b1, "{:.0f}s", fontsize=6.9, color=C_ALT_D, dy=2)
    for b, s, w, ec in zip(b2, st_a, w6_a, edgs_a):
        ax1.annotate(f"{w:.0f}s\n{s/w:.1f}x", xy=(b.get_x() + b.get_width() / 2.0, w),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.2, color=ec, fontweight="bold")
    ax1.set_ylim(0, 2280)
    ax1.set_xticks(xa)
    ax1.set_xticklabels([r["label"] for r in w6], fontsize=8.0)
    ax1.set_ylabel("Wall Time (seconds, lower is faster)")
    ax1.set_title("A. Wave 6B Exact FP64 Plane-Slab reconstruct_particle (b=512 C6)")
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(loc="upper left", fontsize=7.8)
    ax1.text(0.02, 0.74,
             "All 5 hosts (11-24 GiB, 0 OOMs):\n"
             "  Exact Stock PP = 3.98769 A\n"
             "  Half-1 CC = 1.0000000 (max < 1e-6)\n"
             "  job078 final 3.32308 A: 433s -> 55.2s (7.86x)",
             transform=ax1.transAxes, ha="left", va="top", fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#E8F7F2", edgecolor=C_NEON))

    # Panel B: PR #2 RELION_MULTIBODY_HOST_MEM Host RAM Reduction (EMPIAR-10028 3-Body 360^3)
    pr2 = d12["pr2_multibody_host_ram"]
    xb = np.arange(len(pr2))
    wb = 0.36
    m0_b = [r["mode0_gib"] for r in pr2]
    m1_b = [r["mode1_gib"] for r in pr2]
    bb0 = ax2.bar(xb - wb / 2, m0_b, wb, color=C_STOCK, edgecolor="#424A53", linewidth=0.75, label="v5.0.4 (RELION_MULTIBODY_HOST_MEM=0)")
    bb1 = ax2.bar(xb + wb / 2, m1_b, wb, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label="v5.0.5 (RELION_MULTIBODY_HOST_MEM=1)")
    annotate_vbars(ax2, bb0, "{:.2f} GiB", fontsize=7.6, color=C_MUTED, dy=2)
    for b, v, r in zip(bb1, m1_b, pr2):
        ax2.annotate(f"{v:.2f} GiB\n({r['pct']})", xy=(b.get_x() + b.get_width() / 2.0, v),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.6, color=C_NEON_D, fontweight="bold")
    ax2.set_ylim(0, 33.5)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([r["label"] for r in pr2], fontsize=8.4)
    ax2.set_ylabel("Host RAM Usage (GiB, lower is better)")
    ax2.set_title("B. PR #2 Multi-Body Host RAM Savings (EMPIAR-10028 3-Body 360^3)")
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(loc="upper left", fontsize=7.8)
    ax2.text(0.02, 0.77,
             "Hardened PR #2 (iterative O(B) overlap):\n"
             "  Total 3-rank HWM saved: -10.5 GiB (-39.0%)\n"
             "  7/7 subtests PASS (incl. =2, --continue,\n"
             "  overlap norm, RELION_STOCK_PARITY=1)\n"
             "  Half-map CC = 0.999991 - 0.9999998",
             transform=ax2.transAxes, ha="left", va="top", fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#E8F7F2", edgecolor=C_NEON))

    # Panel C: Issue #3 RELION_BP_COMPACT Peak VRAM Savings + Wall-Time Parity
    bp = d12["bp_compact_vram_and_wall"]
    # Plot peak GPU VRAM for 3-body Multi-Body (GPU 0 & GPU 1) + normalized wall-time ratio across 5 workloads
    xc_v = np.array([0, 1])
    wv = 0.34
    v0 = [bp["mb3_gpu0_m0_gib"], bp["mb3_gpu1_m0_gib"]]
    v1 = [bp["mb3_gpu0_m1_gib"], bp["mb3_gpu1_m1_gib"]]
    bc0 = ax3.bar(xc_v - wv / 2, v0, wv, color=C_STOCK, edgecolor="#424A53", linewidth=0.75, label="Dense 3D Back-Projector (mode=0)")
    bc1 = ax3.bar(xc_v + wv / 2, v1, wv, color=C_BLKW, edgecolor=C_BLKW_D, linewidth=0.85, label="Z-Plane Compact (RELION_BP_COMPACT=1)")
    annotate_vbars(ax3, bc0, "{:.2f} GiB", fontsize=7.8, color=C_MUTED, dy=2)
    for b, o, n in zip(bc1, v0, v1):
        ax3.annotate(f"{n:.2f} GiB\n(-{o-n:.2f} GiB)", xy=(b.get_x() + b.get_width() / 2.0, n),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.8, color=C_BLKW_D, fontweight="bold")
    ax3.axhline(20.0, color=C_WARN, linestyle=":", linewidth=1.3, label="20 GiB GPU VRAM boundary")
    ax3.set_ylim(0, 27.5)
    ax3.set_xlim(-0.6, 2.55)
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(["3-Body 360^3 --pad 2\nGPU 0 Peak VRAM", "3-Body 360^3 --pad 2\nGPU 1 Peak VRAM"], fontsize=8.4)
    ax3.set_ylabel("Peak GPU VRAM (GiB, lower is better)")
    ax3.set_title("C. Issue #3 Z-Plane Compact Back-Projectors (RELION_BP_COMPACT=1)")
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(loc="upper left", fontsize=7.6)
    wlines = ["Wall-Time & Parity (mode=0 -> mode=1):"]
    for r in bp["wall_checks"]:
        lbl = r["label"].replace("\n", " ")
        wlines.append(f"  {lbl}: {r['m0_s']:.1f}s -> {r['m1_s']:.1f}s (CC={r['cc']})")
    wlines.append("0 register spills | sm_75/86/89/120 =2 PASS")
    ax3.text(0.98, 0.77, "\n".join(wlines), transform=ax3.transAxes, ha="right", va="top", fontsize=7.1,
             bbox=dict(boxstyle="round,pad=0.30", facecolor="#EEF6FC", edgecolor=C_BLKW))

    # Panel D: Untouched Stock 5.1.1 PostProcess Resolution Parity & Zero SPA Regression
    pp = d12["stock_pp_parity_stages"]
    xd = np.arange(len(pp))
    wd = 0.27
    ax4.bar(xd - wd, [r["stock_A"] for r in pp], wd, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="Untouched Stock 5.1.1 CPU")
    ax4.bar(xd, [r["compat1_A"] for r in pp], wd, color=C_ADA4K, edgecolor=C_ADA4K_D, linewidth=0.7, label="v5.0.5 COMPAT=1 (Stock bug compat)")
    bd2 = ax4.bar(xd + wd, [r["default_A"] for r in pp], wd, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label="v5.0.5 Default (all fixes + BP_COMPACT=1)")
    for b, r in zip(bd2, pp):
        ax4.annotate(f"{r['default_A']:.3f} A\n(exact)", xy=(b.get_x() + b.get_width() / 2.0, r["default_A"]),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.1, color=C_NEON_D, fontweight="bold")
    ax4.set_ylim(0, 5.8)
    ax4.set_xticks(xd)
    ax4.set_xticklabels([r["label"] for r in pp], fontsize=7.9)
    ax4.set_ylabel("Untouched Stock 5.1.1 PostProcess Resolution (A)")
    ax4.set_title("D. Gold-Standard Resolution Parity & Zero SPA Regression")
    ax4.grid(axis="y", alpha=0.7)
    ax4.legend(loc="upper right", fontsize=7.5)
    ax4.text(0.02, 0.96,
             "Gold-Standard Half-2 Corruption Canary:\n"
             "  Wave 6B Half-1 unperturbed (max_diff = 2.33e-10;\n"
             "  corrupted Half-2 delta = 2.58)\n"
             "Zero SPA Regression on HEAD (PR #2 + BP_COMPACT=1):\n"
             "  80S it021 (BlkW): 39.4s vs v5.0.3 42.8s | 3.25946 A\n"
             "  Beta-Gal Polish 2-GPU: 13.5s vs v5.0.3 17.7s\n"
             "  Stock 5.1.1 job.star: 38/38 (22 SPA + 16 Tomo) 0 warn",
             transform=ax4.transAxes, ha="left", va="top", fontsize=7.0,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF8E6", edgecolor=C_ALT))

    fig.suptitle("RELION-5 Neon v5.0.5 Wave 6B Exact FP64, Memory Reductions (PR #2 & Issue #3) & Gold-Standard Parity",
                 fontsize=13.3, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig12_v505_memory_and_parity.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 13: RELION-5 Neon v5.0.7 Multi-Workstation Gains, CPU SIMD & Parity
# ==============================================================================
def make_fig13(data):
    d13 = data["fig13_v507_perf_parity"]
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18.8, 11.4))

    # Panel A: STA Pipeline Gains over v5.0.5/v5.0.6 (EMPIAR-10164)
    sta = d13["sta_gains"]
    ya = np.arange(len(sta))
    spa = [r["prev_s"] / r["v507_s"] for r in sta]
    ax1.barh(ya, spa, 0.64, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85,
             label="v5.0.7 speedup vs previous Neon")
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2,
                label="Previous Neon baseline (1.0x)")
    for yi, (sp, r) in enumerate(zip(spa, sta)):
        vs_st = r["stock_s"] / r["v507_s"]
        st_note = f" | {vs_st:.1f}x vs Stock" if vs_st > sp * 1.05 else ""
        ax1.text(sp + 0.10, yi,
                 f"{sp:.2f}x  ({r['prev_s']:.1f}s -> {r['v507_s']:.1f}s{st_note})",
                 va="center", ha="left", fontsize=7.6, fontweight="bold", color=C_NEON_D)
    ax1.set_yticks(ya)
    ax1.set_yticklabels([r["label"] for r in sta], fontsize=8.1)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 8.9)
    ax1.set_xlabel("Speedup vs Previous Neon Release (linear scale, higher is faster)")
    ax1.set_title("A. Cryo-ET / STA Gains in v5.0.7 (EMPIAR-10164, Waves 1-2 & 5)")
    ax1.grid(axis="x", alpha=0.7)
    ax1.legend(loc="lower right", fontsize=8.0)

    # Panel B: SPA Multi-Workstation Gains over v5.0.4/v5.0.6 (5 Workstations)
    spab = d13["spa_multiws_gains"]
    yb = np.arange(len(spab))
    spb = [r["prev_s"] / r["v507_s"] for r in spab]
    cols_b = [TIER_COL[r["tier"]][0] for r in spab]
    edgs_b = [TIER_COL[r["tier"]][1] for r in spab]
    ax2.barh(yb, spb, 0.66, color=cols_b, edgecolor=edgs_b, linewidth=0.85)
    ax2.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2)
    for yi, (sp, r, ec) in enumerate(zip(spb, spab, edgs_b)):
        ax2.text(sp + 0.08, yi,
                 f"{sp:.2f}x  ({r['prev_s']:.1f}s -> {r['v507_s']:.1f}s)",
                 va="center", ha="left", fontsize=7.5, fontweight="bold", color=ec)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([r["label"].replace("\n", " ") for r in spab], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 6.25)
    ax2.set_xlabel("Speedup vs Previous Neon Release (linear scale, higher is faster)")
    ax2.set_title("B. SPA Multi-Workstation Gains: 1083^3 Z-Slab, Multi-Body & Utilities")
    ax2.grid(axis="x", alpha=0.7)
    tier_handles = [
        mpatches.Patch(facecolor=C_NEON, edgecolor=C_NEON_D, label="2x RTX 4090 (24G)"),
        mpatches.Patch(facecolor=C_BLKW, edgecolor=C_BLKW_D, label="2x PRO 4000 BlkW (24G)"),
        mpatches.Patch(facecolor=C_ADA4K, edgecolor=C_ADA4K_D, label="2x RTX 4000 Ada (20G)"),
        mpatches.Patch(facecolor=C_3080, edgecolor=C_3080_D, label="RTX 3080 Ti (12G)"),
        mpatches.Patch(facecolor=C_Q5000, edgecolor=C_Q5000_D, label="Quadro RTX 5000 (16G)"),
        mpatches.Patch(facecolor=C_2080, edgecolor=C_2080_D, label="RTX 2080 Ti (11G)"),
    ]
    ax2.legend(handles=tier_handles, loc="lower right", fontsize=7.2, ncol=2)

    # Panel C: CPU-Only 3D Classification --skip_align (3-Tier AVX-512 / AVX2 Dispatch)
    csa = d13["cpu_skip_align"]
    xc = np.arange(len(csa))
    wc = 0.26
    sp_st = [1.0] * len(csa)
    sp_a2 = [r["stock_s"] / r["avx2_s"] for r in csa]
    sp_512 = [r["stock_s"] / r["avx512_s"] if r["avx512_s"] is not None else 0.0 for r in csa]

    ax3.bar(xc - wc, sp_st, wc, color=C_STOCK, edgecolor="#424A53", linewidth=0.75,
            label="Stock RELION 5.1.1 CPU (1.00x)")
    ba2 = ax3.bar(xc, sp_a2, wc, color=C_BLKW, edgecolor=C_BLKW_D, linewidth=0.85,
                  label="Neon v5.0.7 CPU (AVX2+FMA)")
    b512 = ax3.bar(xc + wc, sp_512, wc, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85,
                   label="Neon v5.0.7 CPU (AVX-512)")

    for b, sp, r in zip(ba2, sp_a2, csa):
        ax3.annotate(f"{sp:.2f}x\n{r['avx2_s']:.1f}s",
                     xy=(b.get_x() + b.get_width() / 2.0, sp),
                     xytext=(-2, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=6.9, color=C_BLKW_D, fontweight="bold")
    for i, (b, sp, r) in enumerate(zip(b512, sp_512, csa)):
        if r["avx512_s"] is not None:
            ax3.annotate(f"{sp:.2f}x\n{r['avx512_s']:.1f}s",
                         xy=(b.get_x() + b.get_width() / 2.0, sp),
                         xytext=(3, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=6.9, color=C_NEON_D, fontweight="bold")
        else:
            ax3.text(b.get_x() + b.get_width() / 2.0, 0.12, "N/A\n(AVX2\nonly)",
                     ha="center", va="bottom", fontsize=6.6, color=C_MUTED, fontweight="bold")

    ax3.axhline(1.0, color=C_STOCK, linestyle="--", linewidth=1.0)
    ax3.set_ylim(0, 2.85)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([r["label"] for r in csa], fontsize=8.0)
    ax3.set_ylabel("Speedup vs Stock RELION 5.1.1 CPU (linear scale)")
    ax3.set_title("C. CPU-Only 3D Classification --skip_align (SPA + STA, AVX-512 / AVX2)")
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(loc="upper right", fontsize=7.8)
    ax3.text(0.98, 0.72,
             "All 5 workloads: min voxel CC = 1.000000000000\n"
             "80S 360^3 E-step: 2.7x faster (total 1.41x)\n"
             "Runtime dispatch: AVX-512 -> AVX2+FMA -> Scalar\n"
             "Verified on AVX2-only i7-7700K (0 illegal instrs)",
             transform=ax3.transAxes, ha="right", va="top", fontsize=7.3,
             bbox=dict(boxstyle="round,pad=0.30", facecolor="#E6F7F2", edgecolor=C_NEON))

    # Panel D: Untouched Stock RELION 5.1.1 PostProcess Parity & Zero-Regression Audit
    sp_par = d13["stock_parity"]
    xd = np.arange(len(sp_par))
    wd = 0.34
    ax4.bar(xd - wd / 2, [r["stock_A"] for r in sp_par], wd,
            color=C_STOCK, edgecolor="#424A53", linewidth=0.75,
            label="Untouched Stock RELION 5.1.1")
    bd = ax4.bar(xd + wd / 2, [r["v507_A"] for r in sp_par], wd,
                 color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85,
                 label="RELION-5 Neon v5.0.7 (all 5 waves ON)")
    for b, r in zip(bd, sp_par):
        ax4.annotate(f"{r['v507_A']:.3f} A\nCC={r['cc']}",
                     xy=(b.get_x() + b.get_width() / 2.0, r["v507_A"]),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7.1, color=C_NEON_D, fontweight="bold")
    ax4.set_ylim(0, 6.2)
    ax4.set_xticks(xd)
    ax4.set_xticklabels([r["label"] for r in sp_par], fontsize=7.9)
    ax4.set_ylabel("Untouched Stock 5.1.1 PostProcess Resolution (A)")
    ax4.set_title("D. Stock RELION 5.1.1 Resolution Parity & Quality Audit (Zero Regressions)")
    ax4.grid(axis="y", alpha=0.7)
    ax4.legend(loc="upper right", fontsize=7.8)
    ax4.text(0.02, 0.96,
             "Gold-Standard & Sanitizer Verification:\n"
             "  80S 105k subset swaps: 0 / 105,247 | Half-2 canary: 0 / 180\n"
             "  Beta-Gal CtfRefine: 0.000000 A | Refine3D: 3.06215 A\n"
             "  36/36 Catch2 (17.93M asserts) across 4 GPU archs + AVX2\n"
             "  Host ASan/UBSan + CUDA compute-sanitizer: 0 Neon errors\n"
             "  PCIe ACS P2P integrity probe verified on live ACS host",
             transform=ax4.transAxes, ha="left", va="top", fontsize=7.2,
             bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF8E6", edgecolor=C_ALT))

    fig.suptitle("RELION-5 Neon v5.0.7 Release Gains Across 5 Workstations, CPU-Only SIMD & Stock 5.1.1 Parity",
                 fontsize=13.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig13_v507_perf_and_parity.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main():
    data = load_data()
    outs = [
        make_fig1(data),
        make_fig2(data),
        make_fig3(data),
        make_fig4(data),
        make_fig5(data),
        make_fig6(data),
        make_fig7(data),
        make_fig8(data),
    ]
    if "fig9_v503_gains" in data:
        outs.append(make_fig9(data))
    if "fig10_v504_gains" in data:
        outs.append(make_fig10(data))
    if "fig11_v505_sta" in data:
        outs.append(make_fig11(data))
    if "fig12_v505_memory_parity" in data:
        outs.append(make_fig12(data))
    if "fig13_v507_perf_parity" in data:
        outs.append(make_fig13(data))
    for p in outs:
        print(f"Generated {p.name} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
