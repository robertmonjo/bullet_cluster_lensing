#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
What holding the acceleration scale fixed along the orbit costs.

run_collision_velocity.py integrates g^2 = g_N^2 + g_N a_0^eff with a_0^eff at the
value the deflections measure.  In the vicinity construction a_0^eff is a function
of radius: eps_s is frozen outside [r_grav, r_vic] but v_N and v_H stay local, so

    eps_s^2 = 1/6 + 2 G M t_0^2 / (s^3 r_c^3) ,   r_c = clip(r, r_grav, r_vic)
    x^2     = 2 G M t_0^2 / (eps_s^2 r^3)
    a_0^eff = 2 (c/t_0) cos(gamma_s)/gamma_s ,  sin^2 gamma_s = sin^2 gamma_U
                                                + (1 - sin^2 gamma_U) |x^2-1|/(x^2+1)

and the ratio v_H^2/v_N^2 grows as r^3.  The justification run_a0eff.py gives for a
constant scale, that the ratio is 5e-5 across the lensing apertures, therefore holds
at 250 kpc and not at the several Mpc the orbit reaches.

The amplitude s is recovered from the measured scale rather than assumed: where
2 G M t_0^2 / r^3 >> 1/6, which holds at every Bullet radius, x^2 -> s^3, so one
value of a_0^eff fixes s^3 whatever the mass and radius it was measured at.

Holding the scale fixed is the case r_vic -> inf, a vicinity larger than the orbit.
This runs the same orbit with the scale left radial, over vicinity radii from inside
the present separation to beyond turnaround, and reports the speed each returns.

Outputs
  outputs/vicinity_sensitivity.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from mond_lensing import A0
from parameters import C_KMS, G, par
from run_collision_velocity import (OUT, R_V, T_POST, V_REQ, Z_OBS, age_gyr,
                                    read_a0eff, v_at)

T0 = par("hmg.t0")
R_GRAV = par("hmg.r_grav")
SIN2_GU = np.sin(np.pi / 3.0) ** 2
TWO_C_OVER_T0 = 2.0 * C_KMS / T0

# the aperture the scale is measured at, and a core mass to measure it with;
# s^3 is insensitive to both, which the script checks
R_FIT, M_FIT = 100.0, 0.731e14
R_VICS = (2000.0, 4000.0, 8000.0, 16000.0, np.inf)
BUDGETS = ("canonical IMF", "IGIMF constant Z")


def a0_eff(r, M, s3, r_vic):
    """The HMG acceleration scale at radius r, with eps_s frozen outside r_vic."""
    rc = np.clip(r, R_GRAV, r_vic)
    eps_s2 = 1.0 / 6.0 + 2.0 * G * M * T0 ** 2 / (s3 * rc ** 3)
    x2 = 2.0 * G * M * T0 ** 2 / (eps_s2 * r ** 3)
    delta = np.abs(x2 - 1.0) / (x2 + 1.0)
    gamma_s = np.arcsin(np.sqrt(np.clip(SIN2_GU + (1.0 - SIN2_GU) * delta, 0.0, 1.0)))
    return TWO_C_OVER_T0 * np.cos(gamma_s) / gamma_s


def s3_from(target_over_a0, M, r_fit):
    """s^3 reproducing a measured a_0^eff, on the branch x^2 > 1 selected by the fit."""
    A = 2.0 * G * M * T0 ** 2 / r_fit ** 3
    peak = A / (A - 1.0 / 6.0)          # x^2 = 1, where a_0^eff is largest
    f = lambda s3: a0_eff(r_fit, M, s3, np.inf) / A0 - target_over_a0
    return brentq(f, peak * (1.0 + 1e-12), 1e12)


def required_masses():
    """Baryonic mass each budget needs at the constant scale, run_collision_velocity.py."""
    with open(OUT / "collision_velocity.csv", encoding="utf-8") as fh:
        need = {r["budget"]: float(r["M_req_1e14"]) * 1e14
                for r in csv.DictReader(fh) if r["theory"] == "HMG"}
    return [(label, need[label]) for label in BUDGETS]


def main():
    print(__doc__)
    t_budget = age_gyr(Z_OBS) - T_POST
    scales = read_a0eff()
    rows = []

    for label, M in required_masses():
        mean = float(np.mean(scales[label]))
        s3 = s3_from(mean, M_FIT, R_FIT)
        alt = s3_from(mean, M, R_V)
        print(f"{label}: M = {M/1e14:.2f}e14 Msun, mean a0_eff = {mean:.3f} a0, "
              f"s^3 = {s3:.4f} (from {M_FIT/1e14:.3f}e14 at {R_FIT:.0f} kpc; "
              f"{alt:.4f} from the orbital mass at {R_V:.0f} kpc)")

        gN = lambda r: G * M / r ** 2
        v_const, rmax_const = v_at(lambda r: np.sqrt(gN(r) ** 2 + gN(r) * mean * A0),
                                   t_budget)
        print(f"  {'constant scale':<30}{v_const:>8.0f} km/s"
              f"   r_max {rmax_const/1000:.2f} Mpc")
        rows.append({"budget": label, "M_1e14": M / 1e14, "s3": s3,
                     "r_vic_kpc": "", "v_2500_kms": v_const,
                     "r_max_kpc": rmax_const, "over_constant": 1.0})

        for r_vic in R_VICS:
            def gfunc(r, s3=s3, r_vic=r_vic):
                g = G * M / r ** 2
                return np.sqrt(g ** 2 + g * a0_eff(r, M, s3, r_vic))
            v, rmax = v_at(gfunc, t_budget)
            tag = "inf" if np.isinf(r_vic) else f"{r_vic/1000:.0f} Mpc"
            print(f"  radial, r_vic = {tag:<15}{v:>8.0f} km/s   r_max {rmax/1000:.2f} Mpc"
                  f"   {v/v_const - 1:+.1%} on the constant scale")
            rows.append({"budget": label, "M_1e14": M / 1e14, "s3": s3,
                         "r_vic_kpc": "inf" if np.isinf(r_vic) else r_vic,
                         "v_2500_kms": v, "r_max_kpc": rmax,
                         "over_constant": v / v_const})
        print()

    beyond = [r for r in rows if r["r_vic_kpc"] != ""
              and float(r["r_vic_kpc"]) > r["r_max_kpc"]]
    lo = min(r["over_constant"] for r in beyond) - 1.0
    hi = max(r["over_constant"] for r in beyond) - 1.0
    print(f"with a vicinity larger than the orbit the radial scale returns speeds "
          f"{lo:+.1%} to {hi:+.1%} on the constant one, so the masses the constant "
          f"scale requires are upper bounds")
    print(f"(the target is {V_REQ:.0f} km/s at {R_V:.0f} kpc)")

    OUT.mkdir(exist_ok=True)
    with open(OUT / "vicinity_sensitivity.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten: {OUT / 'vicinity_sensitivity.csv'}")


if __name__ == "__main__":
    main()
