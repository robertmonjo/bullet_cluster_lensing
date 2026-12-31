#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
General relativity, Milgromian dynamics and HMG on the same footing.

The three theories are compared the only way that does not privilege one of them:
each receives the SAME measured baryons, and the deflection it predicts is
compared with the SAME observed deflection.  No mass is fitted.

    ratio(b) = gbar_obs(b) / gbar_theory(b)

    ratio > 1  the theory under-predicts and needs unseen mass
    ratio = 1  the observed baryons suffice
    ratio < 1  the theory over-predicts

gbar_obs comes from the general-relativistic lensing masses of Zhang et al.
(2026), Table I; gbar_theory integrates the theory's field over the line of sight
through a Plummer sphere fitted to the measured projected baryonic profile.

Fields, all evaluated with the same M(<r):
    GR      g_N
    MOND    g_N/2 + sqrt((g_N/2)^2 + g_N a_0)            simple interpolating function
    HMG     sqrt(g_N^2 + 2 g_N (c/t_0) q)                w = 1, i.e. gamma_PPN = 1
                                                          on the observable field

Outputs
  outputs/three_way_comparison.csv
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from parameters import par
from mond_lensing import G, g_bar, g_bar_obs, g_mond, plummer_M3d
from run_hmg_w import fit_baryon_plummer, g_newton_plummer, make_q_field, read_csv

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"

CORES = ("south", "north", "sub")
APERTURES = tuple(par("bullet.apertures"))
S_SPARC = 1.0 / par("hmg.s_sparc")   # reciprocal branch of the SPARC amplitude


def g_hmg_w1(s, r_vic):
    """HMG field at w = 1: Newtonian part plus the full excess."""
    excess = make_q_field(s, r_vic)
    return lambda r, M, a: g_newton_plummer(r, M, a) + excess(r, M, a)


def main():
    gr = read_csv(RAW / "gr_lensing_masses_cha2025.csv",
                  ("M_GR_1e14Msun", "sigma_1e14Msun"))
    bary = read_csv(RAW / "baryonic_budget_zhang2026.csv",
                    ("M_gas", "sigma_gas", "M_bar_IMF", "sigma_bar_IMF",
                     "M_bar_IG_lo", "M_bar_IG_hi"))

    models = {
        "canonical IMF": 2,
        "IGIMF constant Z": 4,
        "IGIMF enriched Z": 5,
    }
    rows = []

    print(__doc__)
    for mname, col in models.items():
        print(f"\n{'=' * 84}\nBARYONS: {mname}\n{'=' * 84}")
        print(f"{'core':<7}{'r_p':>6}{'M_bar':>9}{'M_GR':>9}"
              f"{'GR':>21}{'MOND':>13}{'HMG (w=1)':>13}")
        print(f"{'':<7}{'kpc':>6}{'1e14':>9}{'1e14':>9}"
              f"{'ratio  (M_DM/M_tot)':>21}{'ratio':>13}{'ratio':>13}")
        for core in CORES:
            prof = {r: bary[(core, r)][col] * 1e14 for r in APERTURES}
            Mb, ab, _ = fit_baryon_plummer(prof)
            for b in APERTURES:
                gobs = g_bar_obs(gr[(core, b)][0] * 1e14, b)
                gN = g_bar(b, Mb, ab, g_newton_plummer)
                gM = g_bar(b, Mb, ab, g_mond)
                gH = g_bar(b, Mb, ab, g_hmg_w1(S_SPARC, np.inf))
                mbar, mgr = bary[(core, b)][col], gr[(core, b)][0]
                fdm = 1.0 - mbar / mgr
                print(f"{core:<7}{b:>6.0f}{mbar:>9.3f}{mgr:>9.3f}"
                      f"{gobs / gN:>10.2f}  ({100 * fdm:>4.0f}%)   "
                      f"{gobs / gM:>11.2f}{gobs / gH:>13.2f}")
                rows.append({"baryons": mname, "core": core, "r_p_kpc": b,
                             "M_bar_1e14": mbar, "M_GR_1e14": mgr,
                             "f_DM_GR": fdm, "ratio_GR": gobs / gN,
                             "ratio_MOND": gobs / gM, "ratio_HMG_w1": gobs / gH,
                             "M_bar_plummer_1e14": Mb / 1e14, "a_bar_kpc": ab})
            print()

    OUT.mkdir(exist_ok=True)
    with open(OUT / "three_way_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'=' * 84}\nSUMMARY: how far each theory is from the observed deflection"
          f"\n{'=' * 84}")
    print(f"{'baryons':<20}{'theory':<12}{'inner (80-150 kpc)':>26}{'outer (250 kpc)':>22}")
    for mname in models:
        for tag, key in (("GR", "ratio_GR"), ("MOND", "ratio_MOND"), ("HMG", "ratio_HMG_w1")):
            inner = [r[key] for r in rows if r["baryons"] == mname and r["r_p_kpc"] < 250]
            outer = [r[key] for r in rows if r["baryons"] == mname and r["r_p_kpc"] == 250]
            print(f"{mname:<20}{tag:<12}"
                  f"{f'{np.mean(inner):.2f}  [{min(inner):.2f}, {max(inner):.2f}]':>26}"
                  f"{f'{np.mean(outer):.2f}  [{min(outer):.2f}, {max(outer):.2f}]':>22}")
        print()
    print(f"written: {OUT / 'three_way_comparison.csv'}")


if __name__ == "__main__":
    main()
