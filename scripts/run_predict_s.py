#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Is s a fitted parameter or a predicted one?

The vicinity amplitude is not meant to be free.  Monjo (2025, ApJ 982, 70)
ties it to the observed density: for a system radius r_sys inside a vicinity
radius r_vic,

    1/6 <= eps_H^2(r_sys) <= 1/6 + rho_enc(r_vic)/rho_vac ,

while the model writes eps^2 = 1/6 + rho_enc(r_sys)/(s^3 rho_vac).  Matching the
two gives

    s^3 = rho_enc(r_sys) / rho_enc(r_vic) ,

so s follows from the baryonic profile once r_vic is fixed.  The natural choice
is the radius at which the system's own gravity balances the Hubble flow,
v_N = v_H, that is

    r_eq = (G M t_0^2)^{1/3} .

With that, s carries no freedom at all: it is read off the measured baryons.
This script computes it and compares with the values the lensing and the
collision velocity require.

Outputs
  outputs/predict_s.csv
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from parameters import G, par
from mond_lensing import A0, plummer_M3d
from hmg_lensing import C_OVER_T0, GAMMA_MIN, T0, eps_H2_0, q_projective
from run_hmg_w import fit_baryon_plummer, read_csv

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"

CORES = ("south", "north", "sub")
APERTURES = tuple(par("bullet.apertures"))
R_SYS = APERTURES[-1]               # the outer aperture as the system radius


def rho_enc(r, M, a):
    return plummer_M3d(r, M, a) / (4.0 * np.pi * r**3 / 3.0)


def r_eq(M):
    """Radius where v_N = v_H, i.e. GM/r = r^2/t_0^2."""
    return (G * M * T0**2) ** (1.0 / 3.0)


def a0_eff_of_s(s, r, M, a):
    """The HMG acceleration scale a system with amplitude s shows at radius r."""
    vN2 = G * plummer_M3d(r, M, a) / r
    vH2 = (r / T0) ** 2
    xi2 = 1.0 / s**3 + eps_H2_0() * vH2 / (2.0 * vN2)
    delta = abs(xi2 - 1.0) / (xi2 + 1.0)
    return 2.0 * C_OVER_T0 * q_projective(delta) / A0


def s_from_a0(a0e, gmin=GAMMA_MIN):
    """Inverse: the s that yields a given a_0^eff, at h = 0."""
    lim = 2 * C_OVER_T0 * (np.cos(gmin) / gmin) / A0
    if a0e > lim:
        return None
    q = a0e * A0 / (2 * C_OVER_T0)
    gs = brentq(lambda g: np.cos(g) / g - q, 1e-4, np.pi / 2 - 1e-6)
    sm2 = np.sin(gmin) ** 2
    d = (np.sin(gs) ** 2 - sm2) / (1 - sm2)
    if not 0 < d < 1:
        return None
    return ((1 - d) / (1 + d)) ** (1.0 / 3.0)


def main():
    print(__doc__)
    bary = read_csv(RAW / "baryonic_budget_zhang2026.csv",
                    ("M_bar_IMF", "M_bar_IG_lo", "M_bar_IG_hi"))
    models = {"canonical IMF": 0, "IGIMF constant Z": 1, "IGIMF enriched Z": 2}

    # what the data require, as measured by run_a0eff.py
    with open(OUT / "a0eff.csv", encoding="utf-8") as fh:
        required = {(r["baryons"], r["core"]): float(r["a0_eff_over_a0"])
                    for r in csv.DictReader(fh)}

    rows = []
    print(f"{'baryons':<19}{'core':<7}{'r_eq/Mpc':>10}{'s pred':>9}{'1/s pred':>10}"
          f"{'a0_eff pred':>13}{'a0_eff req':>12}{'ratio':>8}")
    for mname, col in models.items():
        for core in CORES:
            prof = {r: bary[(core, r)][col] * 1e14 for r in APERTURES}
            M, a, _ = fit_baryon_plummer(prof)
            Req = r_eq(M)
            s_pred = (rho_enc(R_SYS, M, a) / rho_enc(Req, M, a)) ** (1.0 / 3.0)
            a0_pred = a0_eff_of_s(s_pred, R_SYS, M, a)
            a0_req = required[(mname, core)]
            print(f"{mname:<19}{core:<7}{Req/1000:>10.2f}{s_pred:>9.3f}"
                  f"{1/s_pred:>10.2f}{a0_pred:>13.2f}{a0_req:>12.2f}"
                  f"{a0_pred/a0_req:>8.2f}")
            inv_s_req = s_from_a0(a0_req)
            if inv_s_req is None:
                s_req, r_vic = float("nan"), float("nan")
            else:
                s_req = 1.0 / inv_s_req
                target = rho_enc(R_SYS, M, a) / s_req**3
                r_vic = brentq(lambda r: rho_enc(r, M, a) - target, R_SYS, 1.0e5)
            rows.append({"baryons": mname, "core": core, "r_eq_Mpc": Req / 1000,
                         "s_predicted": s_pred, "inv_s_predicted": 1 / s_pred,
                         "a0_eff_predicted": a0_pred, "a0_eff_required": a0_req,
                         "ratio_pred_over_req": a0_pred / a0_req,
                         "s_required": s_req, "r_vic_kpc": r_vic,
                         "has_solution": int(inv_s_req is not None)})
        print()

    OUT.mkdir(exist_ok=True)
    with open(OUT / "predict_s.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"written: {OUT / 'predict_s.csv'}")

    # the same relation run the other way: the vicinity radius each measured
    # acceleration scale implies
    print()
    print(f"{'baryons':<19}{'core':<7}{'s required':>12}{'r_vic/kpc':>12}")
    radii = []
    for mname, col in models.items():
        for core in CORES:
            prof = {r: bary[(core, r)][col] * 1e14 for r in APERTURES}
            M, a, _ = fit_baryon_plummer(prof)
            inv_s = s_from_a0(required[(mname, core)])
            if inv_s is None:
                print(f"{mname:<19}{core:<7}{'no solution at gamma_min = gamma_U':>44}")
                continue
            s = 1.0 / inv_s
            target = rho_enc(R_SYS, M, a) / s**3
            r_vic = brentq(lambda r: rho_enc(r, M, a) - target, R_SYS, 1.0e5)
            radii.append(r_vic)
            print(f"{mname:<19}{core:<7}{s:>12.3f}{r_vic:>12.1f}")
    print()
    print(f"r_vic spans {min(radii):.0f} to {max(radii):.0f} kpc over the "
          f"{len(radii)} of {len(required)} combinations that admit a solution.")
    print("\nA ratio near unity means the density relation predicts what the "
          "lensing needs,")
    print("and s stops being a fitted parameter.  Far from unity means it does not.")


if __name__ == "__main__":
    main()
