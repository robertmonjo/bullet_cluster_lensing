#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Reproduce Tables II, III and IV (row M_lens,MOND) of Zhang et al. (2026),
arXiv:2606.19454, from the GR strong lensing masses of their Table I.

Aperture pairing follows the paper: each inner aperture (80, 100, 150 kpc) is
solved jointly with the 250 kpc outer aperture, and the adopted 250 kpc mass is
the outer value of the 150-vs-250 kpc pair.

Writes outputs/mond_reproduction.csv and prints a comparison table.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from parameters import par
from mond_lensing import A0, G, mond_lensing_masses, g_bar_obs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"

CORES = ("south", "north", "sub")
INNER = tuple(par("bullet.apertures")[:-1])
OUTER = par("bullet.apertures")[-1]


def read_masses(path, mass_col, sig_col):
    table = {}
    with open(path, newline="", encoding="utf-8") as fh:
        rows = csv.DictReader(r for r in fh if not r.startswith("#"))
        for row in rows:
            table[(row["core"], float(row["r_p_kpc"]))] = (
                float(row[mass_col]),
                float(row[sig_col]),
            )
    return table


def main():
    gr = read_masses(RAW / "gr_lensing_masses_cha2025.csv",
                     "M_GR_1e14Msun", "sigma_1e14Msun")
    ref = read_masses(RAW / "mond_lensing_masses_zhang2026.csv",
                      "M_MOND_1e14Msun", "sigma_1e14Msun")

    records = []
    for core in CORES:
        for b_in in INNER:
            M_in, s_in = gr[(core, b_in)]
            M_out, s_out = gr[(core, OUTER)]
            res = mond_lensing_masses(b_in, M_in * 1e14, s_in * 1e14,
                                      OUTER, M_out * 1e14, s_out * 1e14)
            Mp = res["Mp"] / 1e14
            sig = res["sigma"] / 1e14
            records.append({
                "core": core,
                "pair": f"{b_in:.0f}-{OUTER:.0f}",
                "M_plummer_1e14": res["M_plummer"] / 1e14,
                "a_plummer_kpc": res["a_plummer"],
                "gbar_in_a0": res["gbar_obs"][0] / A0,
                "gbar_out_a0": res["gbar_obs"][1] / A0,
                "Mp_in": Mp[0], "sig_in": sig[0],
                "Mp_out": Mp[1], "sig_out": sig[1],
                "corr": res["corr"],
            })

    OUT.mkdir(exist_ok=True)
    with open(OUT / "mond_reproduction.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

    # ---- adopted values, following the paper's convention -----------------
    adopted = {}
    for rec in records:
        core, b_in = rec["core"], float(rec["pair"].split("-")[0])
        adopted[(core, b_in)] = (rec["Mp_in"], rec["sig_in"])
        if b_in == 150.0:
            adopted[(core, OUTER)] = (rec["Mp_out"], rec["sig_out"])

    print(f"a0 = {A0:.2f} (km/s)^2/kpc ; G = {G:.6e}\n")
    print("Plummer solutions (M, a) per aperture pair")
    print(f"{'core':<6}{'pair':<10}{'M [1e14]':>10}{'a [kpc]':>10}"
          f"{'gbar_in/a0':>12}{'gbar_out/a0':>13}{'corr':>8}")
    for rec in records:
        print(f"{rec['core']:<6}{rec['pair']:<10}{rec['M_plummer_1e14']:>10.4f}"
              f"{rec['a_plummer_kpc']:>10.2f}{rec['gbar_in_a0']:>12.3f}"
              f"{rec['gbar_out_a0']:>13.3f}{rec['corr']:>8.3f}")

    print("\nMOND strong lensing masses [1e14 Msun] -- this work vs Zhang et al. (2026)")
    print(f"{'core':<7}{'r_p':>6}{'this work':>20}{'published':>20}{'diff':>9}{'diff/sig':>10}")
    worst = 0.0
    for core in CORES:
        for rp in (*INNER, OUTER):
            mine, smine = adopted[(core, rp)]
            pub, spub = ref[(core, rp)]
            d = mine - pub
            worst = max(worst, abs(d) / spub)
            print(f"{core:<7}{rp:>6.0f}"
                  f"{mine:>13.4f} +- {smine:<5.4f}"
                  f"{pub:>13.4f} +- {spub:<5.4f}"
                  f"{d:>+9.4f}{d / spub:>+10.3f}")
        print()
    print(f"largest deviation from the published values: {worst:.3f} sigma")
    print(f"\nwritten: {OUT / 'mond_reproduction.csv'}")


if __name__ == "__main__":
    main()
