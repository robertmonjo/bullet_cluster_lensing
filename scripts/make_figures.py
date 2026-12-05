#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Manuscript figures.

  fig1_ratios.pdf       R = gbar_obs / gbar_theory per aperture, three theories,
                        three cores, two baryonic budgets.  Small multiples; the
                        unit line is the reference, so the eye reads distance
                        from it rather than absolute height.
  fig2_convergence.pdf  Projected total (baryonic + phantom) surface density of
                        the QUMOND calculation, with the aperture circles drawn,
                        which is where the northern/southern overlap becomes
                        visible rather than merely stated.

Categorical palette validated for colour-vision deficiency (blue, orange,
purple; fixed order GR, MOND, HMG, never cycled).  The map uses a single-hue
sequential ramp, light to dark.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # headless: never plt.show()
import matplotlib.pyplot as plt             # noqa: E402
import numpy as np                          # noqa: E402
from parameters import par                 # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from run_phantom_3d import (BARYONS, CENTRES, NGRID, HALF, CELL,   # noqa: E402
                            nu_mond, total_surface_density)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FIG = ROOT / "figures"

CAT = {"GR": "#2C6FBB", "MOND": "#D4700A", "HMG": "#8A4FBF"}
INK = "#1a1a1a"
INK_MUTED = "#6b6b6b"
GRID = "#e3e3e0"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f7f9fc", "#7ea8d8", "#2C6FBB", "#12304f"])

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK_MUTED, "axes.linewidth": 0.6,
    "xtick.color": INK_MUTED, "ytick.color": INK_MUTED,
    "text.color": INK, "axes.labelcolor": INK,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def fig_ratios():
    rows = list(csv.DictReader(open(OUT / "three_way_comparison.csv", encoding="utf-8")))
    budgets = ["canonical IMF", "IGIMF enriched Z"]
    cores = ["south", "north", "sub"]
    labels = {"south": "southern core", "north": "northern core", "sub": "subclump"}

    fig, axes = plt.subplots(2, 3, figsize=(6.8, 4.0), sharex=True, sharey=True)
    for i, bud in enumerate(budgets):
        for j, core in enumerate(cores):
            ax = axes[i, j]
            sel = sorted((r for r in rows if r["baryons"] == bud and r["core"] == core),
                         key=lambda r: float(r["r_p_kpc"]))
            rp = [float(r["r_p_kpc"]) for r in sel]
            ax.axhline(1.0, color=INK_MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
            ax.axhspan(0.8, 1.25, color=GRID, alpha=0.55, lw=0, zorder=0)
            for tag, key in (("GR", "ratio_GR"), ("MOND", "ratio_MOND"),
                             ("HMG", "ratio_HMG_w1")):
                y = [float(r[key]) for r in sel]
                ax.plot(rp, y, color=CAT[tag], lw=1.6, marker="o", ms=3.6,
                        mec="white", mew=0.7, zorder=3, label=tag if (i, j) == (0, 2) else None)
            ax.set_yscale("log")
            ax.set_xscale("log")
            ax.set_xticks(rp)
            ax.set_xticklabels([f"{int(v)}" for v in rp])
            ax.set_yticks([0.5, 1, 2, 4, 8])
            ax.set_yticklabels(["0.5", "1", "2", "4", "8"])
            ax.minorticks_off()
            ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == 0:
                ax.set_title(labels[core], pad=4)
            if j == 0:
                ax.set_ylabel(f"{bud}\n" + r"$\mathcal{R}=\bar{g}_{\rm obs}/\bar{g}_{\rm th}$")
            if i == 1:
                ax.set_xlabel(r"$r_{\rm p}$ (kpc)")

    # direct labels on the first panel, so identity is never colour-alone
    ax = axes[0, 0]
    for tag, key, dy in (("GR", "ratio_GR", 1.22), ("MOND", "ratio_MOND", 0.76),
                         ("HMG", "ratio_HMG_w1", 1.30)):
        sel = sorted((r for r in rows if r["baryons"] == budgets[0] and r["core"] == "south"),
                     key=lambda r: float(r["r_p_kpc"]))
        ax.annotate(tag, (float(sel[0]["r_p_kpc"]), float(sel[0][key]) * dy),
                    color=CAT[tag], fontsize=7, fontweight="bold", ha="left", va="center")
    axes[0, 2].legend(frameon=False, loc="lower left", handlelength=1.4,
                      labelcolor="linecolor", borderaxespad=0.2)
    fig.text(0.5, -0.03, "shaded band: within 25 per cent of the observed deflection",
             ha="center", color=INK_MUTED, fontsize=7)
    FIG.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig1_ratios.{ext}")
    plt.close(fig)
    print(f"written: {FIG / 'fig1_ratios.pdf'}")


def fig_convergence():
    sigma, ax_grid = total_surface_density(list(BARYONS), nu_mond)
    # crop to the region of interest
    keep = np.abs(ax_grid) <= 1100.0
    x_all = ax_grid[keep]
    sig = sigma[np.ix_(keep, keep)]
    # x is the first axis of the grid; transpose so the map reads x right, y up
    sig = sig.T

    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    lo = np.percentile(sig[sig > 0], 5)
    im = ax.pcolormesh(x_all, x_all, np.maximum(sig, lo), cmap=SEQ,
                       norm=matplotlib.colors.LogNorm(vmin=lo, vmax=sig.max()),
                       shading="auto", rasterized=True)
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(r"$\Sigma_{\rm tot}$  ($M_\odot\,\mathrm{kpc}^{-2}$)")
    cb.outline.set_visible(False)

    label_at = {"south": (-290, -150, "right"), "north": (-290, 350, "right"),
                "sub": (720, -190, "center")}
    for name, (cx, cy, _) in CENTRES.items():
        outer, inner = par("bullet.apertures")[-1], par("bullet.apertures")[1]
        for R, ls in ((outer, "-"), (inner, (0, (3, 2)))):
            ax.add_patch(plt.Circle((cx, cy), R, fill=False, lw=0.9, ls=ls,
                                    ec="white", zorder=4))
        ax.plot(cx, cy, marker="+", ms=7, mew=1.4, color="white", zorder=5)
        lx, ly, ha = label_at[name]
        ax.annotate(name, (lx, ly), color=INK, fontsize=7, ha=ha, va="center",
                    zorder=6, bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.2))
    ax.set_xlabel("x (kpc)")
    ax.set_ylabel("y (kpc)")
    ax.set_aspect("equal")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig2_convergence.{ext}")
    plt.close(fig)
    print(f"written: {FIG / 'fig2_convergence.pdf'}")


if __name__ == "__main__":
    fig_ratios()
    fig_convergence()
