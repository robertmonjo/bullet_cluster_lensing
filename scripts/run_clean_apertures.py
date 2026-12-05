#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Robustness: redo the neighbourhood measurement using only the apertures that are
free of the overlap identified in the discussion.

At the measured $200$ kpc separation of the two main-clump peaks, apertures of
radius 80 and 100 kpc around them are disjoint (tangent at 100), those at 150 kpc
share 21.9 per cent of their area and those at 250 kpc share 50.5 per cent.  The
subclump, 720 kpc away, is clean at every radius, and the three-dimensional
calculation puts the external-field contribution to its aperture mass at 1 per
cent.

The question is whether the central result -- that the enriched IGIMF budget
places the neighbourhood amplitude inside the range fitted to SPARC rotation
curves, and a canonical initial mass function does not -- survives when only the
clean apertures are used.  Three subsets are compared:

    all          the twelve apertures used in the main text
    clean        80 and 100 kpc for the two main-clump cores, all four for the
                 subclump (eight apertures)
    disjoint     80 and 100 kpc only, for all three cores (six apertures)

Outputs
  outputs/clean_apertures.csv
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from parameters import par
from mond_lensing import A0, g_bar, g_bar_obs, g_mond
from hmg_lensing import C_OVER_T0, q_projective
from run_hmg_w import fit_baryon_plummer, g_newton_plummer, make_q_field, read_csv

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"

CORES = ("south", "north", "sub")
APERTURES = tuple(par("bullet.apertures"))
DISJOINT = tuple(par("bullet.apertures_disjoint"))

SUBSETS = {
    "all": {c: APERTURES for c in CORES},
    "clean": {"south": DISJOINT, "north": DISJOINT, "sub": APERTURES},
    "disjoint": {c: DISJOINT for c in CORES},
}

SPARC_S = par("hmg.s_sparc")            # s >= 1 branch
SPARC_LO = par("hmg.s_sparc_low")
SPARC_HI = par("hmg.s_sparc_high")


def a0_eff(s):
    xi2 = 1.0 / s**3
    return 2.0 * C_OVER_T0 * q_projective(abs(1.0 / xi2 - 1.0) / (1.0 / xi2 + 1.0)) / A0


def g_hmg(s):
    ex = make_q_field(s, np.inf)
    return lambda r, M, a: g_newton_plummer(r, M, a) + ex(r, M, a)


def main():
    print(__doc__)
    gr = read_csv(RAW / "gr_lensing_masses_cha2025.csv",
                  ("M_GR_1e14Msun", "sigma_1e14Msun"))
    bary = read_csv(RAW / "baryonic_budget_zhang2026.csv",
                    ("M_gas", "sigma_gas", "M_bar_IMF", "sigma_bar_IMF",
                     "M_bar_IG_lo", "M_bar_IG_hi"))
    models = {"canonical IMF": 2, "IGIMF constant Z": 4, "IGIMF enriched Z": 5}

    print(f"SPARC reference: s = {SPARC_S} [{SPARC_LO}, {SPARC_HI}]  ->  "
          f"1/s in [{1 / SPARC_HI:.3f}, {1 / SPARC_LO:.3f}], "
          f"a0_eff = {a0_eff(1 / SPARC_S):.2f} a0\n")
    print(f"{'baryons':<18}{'subset':<10}{'core':<7}{'n':>3}{'s':>8}{'1/s':>8}"
          f"{'a0_eff':>9}{'in SPARC?':>11}")
    rows = []
    for mname, col in models.items():
        for sname, sub in SUBSETS.items():
            for core in CORES:
                aps = sub[core]
                prof = {r: bary[(core, r)][col] * 1e14 for r in APERTURES}
                Mb, ab, _ = fit_baryon_plummer(prof)

                def resid(s):
                    return sum(np.log(g_bar(b, Mb, ab, g_hmg(s))
                                      / g_bar_obs(gr[(core, b)][0] * 1e14, b)) for b in aps)

                try:
                    s_best = brentq(resid, 0.05, 1.0, xtol=1e-7)   # q peaks at s=1: bracket below
                except ValueError:
                    print(f"{mname:<18}{sname:<10}{core:<7}{len(aps):>3}"
                          f"{'no solution below s=1':>36}")
                    continue
                inv = 1.0 / s_best
                inside = SPARC_LO <= inv <= SPARC_HI
                print(f"{mname:<18}{sname:<10}{core:<7}{len(aps):>3}{s_best:>8.3f}"
                      f"{inv:>8.2f}{a0_eff(s_best):>9.2f}{'yes' if inside else 'no':>11}")
                rows.append({"baryons": mname, "subset": sname, "core": core,
                             "n_apertures": len(aps), "s": s_best, "inv_s": inv,
                             "a0_eff_over_a0": a0_eff(s_best), "inside_sparc": inside})
            print()

    OUT.mkdir(exist_ok=True)
    with open(OUT / "clean_apertures.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("=" * 70)
    print("Does the enriched IGIMF still place all three cores inside SPARC?")
    for sname in SUBSETS:
        sel = [r for r in rows if r["subset"] == sname and r["baryons"] == "IGIMF enriched Z"]
        inv = [r["inv_s"] for r in sel]
        ok = all(r["inside_sparc"] for r in sel)
        print(f"  {sname:<10} 1/s = {', '.join(f'{v:.2f}' for v in inv)}"
              f"   -> {'ALL INSIDE' if ok else 'NOT ALL INSIDE'}")
    print("\nAnd does a canonical IMF still fail to?")
    for sname in SUBSETS:
        sel = [r for r in rows if r["subset"] == sname and r["baryons"] == "canonical IMF"]
        inv = [r["inv_s"] for r in sel]
        any_in = any(r["inside_sparc"] for r in sel)
        print(f"  {sname:<10} 1/s = {', '.join(f'{v:.2f}' for v in inv)}"
              f"   -> {'some inside' if any_in else 'ALL OUTSIDE'}")
    print(f"\nwritten: {OUT / 'clean_apertures.csv'}")


if __name__ == "__main__":
    main()
