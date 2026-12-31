#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Figure 1 of the manuscript.

  fig2_convergence.pdf  Total surface density of the three cores at their
                        measured separations, projected along the line of sight
                        in QUMOND for the enriched IGIMF budget, with the 250 and
                        100 kpc apertures drawn.

The map uses a single-hue sequential ramp, light to dark.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # renders without a display
import matplotlib.pyplot as plt             # noqa: E402
import numpy as np                          # noqa: E402
from parameters import par                 # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from run_phantom_3d import (BARYONS, CENTRES, nu_mond,   # noqa: E402
                            total_surface_density)

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"

INK = "#1a1a1a"
INK_MUTED = "#6b6b6b"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f7f9fc", "#7ea8d8", "#2C6FBB", "#12304f"])

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK_MUTED, "axes.linewidth": 0.6,
    "xtick.color": INK_MUTED, "ytick.color": INK_MUTED,
    "text.color": INK, "axes.labelcolor": INK,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def fig_convergence():
    sigma, ax_grid = total_surface_density(list(BARYONS), nu_mond)
    # crop to the region of interest
    keep = np.abs(ax_grid) <= 1100.0
    x_all = ax_grid[keep]
    sig = sigma[np.ix_(keep, keep)]
    # x is the first axis of the grid; transpose so that x increases to the right and y upwards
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
    fig_convergence()
