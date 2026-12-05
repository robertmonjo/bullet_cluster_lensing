#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
The collision orbit with resolved masses, so that the present separation means
something.

The timing argument is quoted at 2.5 Mpc because the two clumps are point-like
at that distance.  At the present separation of 720 kpc they are not: the
baryonic profiles fitted to the lensing apertures have Plummer scale radii of
150 to 620 kpc, comparable to the separation itself, and a point mass overstates
the attraction there.  That is why the point-mass orbit returns 4200 to 4800
km/s at 720 kpc, far above the 2600 km/s that a hydrodynamical reconstruction of
the same merger carries, and why the shock cannot score the theories without a
resolved mass model.  This script supplies one.

Each clump is a Plummer sphere.  The main clump is the southern and northern
cores combined, mass-weighted; the subclump is the third.  The mutual force of
two Plummer spheres is taken as that of a point pair softened in quadrature,
eps^2 = a_main^2 + a_sub^2, which is the usual softening composition and is
exact in the limit where either sphere is small:

    g_N(r) = G M_tot r / (r^2 + eps^2)^{3/2} ,

and this g_N feeds the Milgromian and hyperconical fields unchanged.  The total
mass stays free and is solved for exactly as before, by requiring 2900 km/s at
2.5 Mpc, so nothing upstream moves: at that separation the softening is a per
cent effect and the required masses are those already tabulated.  What changes is
the speed at 720 kpc, which is now a prediction that can be set beside the shock.

The scale radii are fitted inside 250 kpc and used beyond it, so the softening is
an extrapolation.  The run therefore repeats itself with eps halved and doubled
and reports all three, rather than quoting one number from a radius the data do
not reach.

Outputs
  outputs/extended_mass_orbit.csv
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from parameters import G, par
from mond_lensing import A0
from run_hmg_w import fit_baryon_plummer, read_csv
from run_collision_velocity import (
    BUDGET_COL, CORES, M_LCDM, R_NOW, R_V, T_POST, V_REQ, Z_OBS,
    age_gyr, read_a0eff, solve_rmax, speed,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
APERTURES = list(par("bullet.apertures"))
BUDGET_FILE = ROOT / "data" / "raw" / "baryonic_budget_zhang2026.csv"
COLS = ("M_gas", "sigma_gas", "M_bar_IMF", "sigma_bar_IMF",
        "M_bar_IG_lo", "M_bar_IG_hi")


def softening_and_split():
    """Per budget: the quadrature softening, and the subclump mass fraction.

    Both come from the measured profiles.  The Plummer scale of each core is the
    one fitted to its aperture masses; the main clump combines the two cores
    weighted by their mass inside 250 kpc, which is measured rather than fitted.
    """
    rows = read_csv(BUDGET_FILE, COLS)
    out = {}
    for label, col in BUDGET_COL.items():
        scale, seen = {}, {}
        for core in CORES:
            prof = {r: rows[(core, r)][col] * 1e14 for r in APERTURES}
            _, a, _ = fit_baryon_plummer(prof)
            scale[core] = a
            seen[core] = rows[(core, 250.0)][col] * 1e14
        w_s, w_n = seen["south"], seen["north"]
        a_main = (w_s * scale["south"] + w_n * scale["north"]) / (w_s + w_n)
        eps = float(np.hypot(a_main, scale["sub"]))
        f_sub = seen["sub"] / (w_s + w_n + seen["sub"])
        out[label] = (eps, a_main, scale["sub"], f_sub)
    return out


def g_soft(r, M, eps):
    return G * M * r / (r * r + eps * eps) ** 1.5


def mond_of(gN):
    return gN / 2.0 + np.sqrt((gN / 2.0) ** 2 + gN * A0)


def hmg_of(gN, a0_eff):
    return np.sqrt(gN**2 + gN * a0_eff)


def solve_Mtot(make_g, t_budget, v_target=V_REQ):
    def miss(M):
        r_max = solve_rmax(make_g(M), t_budget)
        return float(speed(R_V, r_max, make_g(M))) - v_target

    grid = np.geomspace(5e13, 5e15, 40)
    vals = []
    for M in grid:
        try:
            vals.append((M, miss(M)))
        except ValueError:
            continue
    for (Ma, fa), (Mb, fb) in zip(vals, vals[1:]):
        if fa * fb <= 0:
            return brentq(miss, Ma, Mb, xtol=1e11)
    raise RuntimeError("no total mass reaches the required velocity")


def main():
    print(__doc__)
    t_budget = age_gyr(Z_OBS) - T_POST
    soft = softening_and_split()
    a0eff = read_a0eff()

    print("Softening implied by the measured profiles")
    print(f"{'budget':<22}{'a_main':>9}{'a_sub':>8}{'eps':>8}{'f_sub':>8}")
    for label, (eps, a_main, a_sub, f_sub) in soft.items():
        print(f"{label:<22}{a_main:>9.0f}{a_sub:>8.0f}{eps:>8.0f}{f_sub:>8.3f}")
    print("  Radii in kpc. eps is the quadrature sum; f_sub is the subclump's share")
    print("  of the baryons inside 250 kpc, reported for context.\n")

    rows = []
    print(f"Orbit with resolved masses: total mass still set by {V_REQ:.0f} km/s "
          f"at 2.5 Mpc,")
    print(f"and the speed at the present {R_NOW:.0f} kpc read off as a prediction")
    print(f"{'theory, budget':<34}{'eps':>7}{'M_tot':>9}{'v(2.5Mpc)':>11}{'v(now)':>9}")

    def record(theory, label, eps_use, scale_tag, make_g):
        M = solve_Mtot(make_g, t_budget)
        gf = make_g(M)
        r_max = solve_rmax(gf, t_budget)
        v_q = float(speed(R_V, r_max, gf))
        v_n = float(speed(R_NOW, r_max, gf))
        print(f"{theory + ', ' + label:<34}{eps_use:>7.0f}{M/1e14:>9.2f}"
              f"{v_q:>11.0f}{v_n:>9.0f}")
        rows.append({"theory": theory, "budget": label, "softening_scale": scale_tag,
                     "eps_kpc": eps_use, "M_tot_1e14": M / 1e14,
                     "v_2500_kms": v_q, "v_now_kms": v_n})

    for label in BUDGET_COL:
        eps0 = soft[label][0]
        ae = float(np.mean(a0eff[label]))
        for tag, fac in (("half", 0.5), ("fitted", 1.0), ("double", 2.0)):
            eps = eps0 * fac
            record("HMG", label, eps, tag,
                   lambda M, e=eps, g=ae: (lambda r: hmg_of(g_soft(r, M, e), g * A0)))
        record("MOND", label, eps0, "fitted",
               lambda M, e=eps0: (lambda r: mond_of(g_soft(r, M, e))))

    # LCDM keeps its own total mass; the softening is the same geometric one.
    eps_l = soft["IGIMF constant Z"][0]
    for tag, fac in (("half", 0.5), ("fitted", 1.0), ("double", 2.0)):
        eps = eps_l * fac
        gf = lambda r, e=eps: g_soft(r, M_LCDM, e)
        r_max = solve_rmax(gf, t_budget)
        v_q, v_n = float(speed(R_V, r_max, gf)), float(speed(R_NOW, r_max, gf))
        print(f"{'LCDM, its own total mass':<34}{eps:>7.0f}{M_LCDM/1e14:>9.2f}"
              f"{v_q:>11.0f}{v_n:>9.0f}")
        rows.append({"theory": "LCDM", "budget": "with dark matter",
                     "softening_scale": tag, "eps_kpc": eps,
                     "M_tot_1e14": M_LCDM / 1e14,
                     "v_2500_kms": v_q, "v_now_kms": v_n})

    OUT.mkdir(exist_ok=True)
    with open(OUT / "extended_mass_orbit.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten: {OUT / 'extended_mass_orbit.csv'}")


if __name__ == "__main__":
    main()
