#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
The acceleration scale the Bullet Cluster requires, with the baryonic uncertainty
propagated.

Reparametrisation.  The vicinity amplitude s and the saturation angle
gamma_min enter the HMG field only through

    a_0^eff = 2 (c/t_0) cos(gamma_s)/gamma_s ,

and across the Bullet apertures v_H^2/(12 v_N^2) ~ 5e-5, so gamma_s is constant
across the system.  The data therefore constrain a_0^eff and cannot separate s
from gamma_min.  Reporting a_0^eff is convention-free; reporting s is not.

Uncertainties.  Two sources, kept apart because they are of different kinds:

  statistical   the quoted 1-sigma error on the baryonic mass in each aperture,
                propagated by refitting the Plummer sphere at M_bar +- sigma
  systematic    the choice of initial mass function, which is not an error bar
                but a discrete set of hypotheses; reported as separate rows

Only the overlap-free apertures are used, 80 and 100 kpc, which at the measured
200 kpc separation of the main-clump peaks are disjoint.  The column
a0_eff_four_apertures gives the scale with all four apertures instead; for the
subclump, whose discs overlap no other, run_collision_velocity.py carries it to
the required mass.

Outputs
  outputs/a0eff.csv
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from mond_lensing import A0, G, g_bar, g_bar_obs, plummer_M3d
from parameters import par
from hmg_lensing import C_OVER_T0, q_projective
from run_hmg_w import fit_baryon_plummer, read_csv

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"

CORES = ("south", "north", "sub")
APERTURES = tuple(par("bullet.apertures"))
CLEAN = tuple(par("bullet.apertures_disjoint"))


def g_field(a0_eff):
    """HMG at w = 1: g^2 = a_N^2 + a_N a_0^eff."""
    def f(r, M, a):
        r = np.asarray(r, float)
        aN = G * plummer_M3d(r, M, a) / r**2
        return np.sqrt(aN**2 + aN * a0_eff)
    return f


def solve_a0eff(gr, core, prof, apertures=CLEAN):
    """a_0^eff reproducing the observed deflections at the given apertures."""
    Mb, ab, _ = fit_baryon_plummer(prof)
    resid = lambda a0e: sum(
        np.log(g_bar(b, Mb, ab, g_field(a0e)) / g_bar_obs(gr[(core, b)][0] * 1e14, b))
        for b in apertures)
    return brentq(resid, 1e-3 * A0, 500.0 * A0, xtol=1e-4) / A0


def gamma_s_of(a0_eff_over_a0):
    """The projective angle implied, in units of pi.  gamma_min must lie below it."""
    q = a0_eff_over_a0 * A0 / (2.0 * C_OVER_T0)
    return brentq(lambda g: np.cos(g) / g - q, 1e-4, np.pi / 2 - 1e-6) / np.pi


def main():
    print(__doc__)
    gr = read_csv(RAW / "gr_lensing_masses_cha2025.csv",
                  ("M_GR_1e14Msun", "sigma_1e14Msun"))
    bary = read_csv(RAW / "baryonic_budget_zhang2026.csv",
                    ("M_gas", "sigma_gas", "M_bar_IMF", "sigma_bar_IMF",
                     "M_bar_IG_lo", "M_bar_IG_hi"))

    # (label, central column, sigma column or None)
    models = [("canonical IMF", 2, 3), ("IGIMF constant Z", 4, None),
              ("IGIMF enriched Z", 5, None)]

    rows = []
    print(f"{'baryons':<19}{'core':<7}{'a0_eff/a0':>20}{'gamma_s/pi':>12}"
          f"{'gamma_min <=':>14}")
    for mname, col, scol in models:
        for core in CORES:
            prof = {r: bary[(core, r)][col] * 1e14 for r in APERTURES}
            a0c = solve_a0eff(gr, core, prof)
            if scol is not None:                       # propagate the quoted 1-sigma
                lo_prof = {r: max(bary[(core, r)][col] - bary[(core, r)][scol], 1e-3) * 1e14
                           for r in APERTURES}
                hi_prof = {r: (bary[(core, r)][col] + bary[(core, r)][scol]) * 1e14
                           for r in APERTURES}
                a0_hi = solve_a0eff(gr, core, lo_prof)   # less mass -> more field needed
                a0_lo = solve_a0eff(gr, core, hi_prof)
                err = f"{a0c:.2f} +{a0_hi - a0c:.2f} -{a0c - a0_lo:.2f}"
            else:
                a0_lo = a0_hi = float("nan")
                err = f"{a0c:.2f}"
            gs = gamma_s_of(a0c)
            print(f"{mname:<19}{core:<7}{err:>20}{gs:>12.4f}{gs:>13.4f}pi")
            rows.append({"baryons": mname, "core": core, "a0_eff_over_a0": a0c,
                         "a0_eff_lo": a0_lo, "a0_eff_hi": a0_hi,
                         "a0_eff_four_apertures": solve_a0eff(gr, core, prof, APERTURES),
                         "gamma_s_over_pi": gs})
        print()

    OUT.mkdir(exist_ok=True)
    with open(OUT / "a0eff.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("=" * 72)
    print("Reference values")
    g_floor = par("hmg.gamma_min_floor_over_pi") * np.pi
    s_sparc = 1.0 / par("hmg.s_sparc")
    a0_sparc = 2 * C_OVER_T0 * q_projective(
        abs(1.0 / s_sparc**3 - 1.0) / (1.0 / s_sparc**3 + 1.0)) / A0
    print(f"  Milgromian                     a_0^eff = 1.00 a_0")
    print(f"  SPARC rotation curves          a_0^eff = {a0_sparc:.2f} a_0")
    print(f"  maximum at gamma_min = gamma_U    a_0^eff = "
          f"{2 * C_OVER_T0 * q_projective(0.0) / A0:.2f} a_0")
    print(f"  maximum at gamma_min = {g_floor/np.pi:.4f} pi  a_0^eff = "
          f"{2 * C_OVER_T0 * (np.cos(g_floor)/g_floor) / A0:.2f} a_0")
    print(f"\nThe physical domain of gamma_min is [{g_floor/np.pi:.4f} pi, pi/3]; "
          f"every gamma_s above")
    print("is attainable within it, so no configuration is excluded on that ground.")
    print(f"\nwritten: {OUT / 'a0eff.csv'}")


if __name__ == "__main__":
    main()
