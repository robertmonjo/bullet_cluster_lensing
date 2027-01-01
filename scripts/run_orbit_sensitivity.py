#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
What the assumptions of the timing orbit are worth, on the MICE pairs and at the Bullet.

The orbit of timing_orbit.py leaves the Hubble flow at a chosen redshift and keeps the
masses constant, and the orbit of the Bullet ends at its present separation.  This
script changes each in turn:

    start    the redshift at which the orbit leaves the Hubble flow;
    end      the return leg of the Bullet is followed to the pericentre found by
             run_collision_velocity.py, with the same time available;
    growth   M(z) = M(z_obs) exp[-alpha (z - z_obs)], the mean assembly history of
             Wechsler et al. (2002, ApJ 568, 52) that Angus & McGaugh (2008, MNRAS
             383, 417) applied to the Bullet Cluster, with their floor of a fiftieth
             of the final mass.

Each variant predicts the speeds of the pairs of the wider query in the lower half in
tau, in three ranges of equal occupancy, and the speed at 2.5 Mpc that the mass each
theory requires under constant masses would return at the Bullet.  The simulated pairs
are left blank in the variant that changes only the orbit of the Bullet.

Inputs
  outputs/timing_calibration_wide_pairs.csv, outputs/collision_velocity.csv,
  outputs/impact_parameter.csv

Output
  outputs/orbit_sensitivity.csv
"""

from __future__ import annotations

import csv

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from mond_lensing import A0
from parameters import G, KPC_PER_MPC, par
from run_collision_velocity import (BACKGROUND, OUT, R_NOW, R_V, T_POST, Z_OBS, age_gyr,
                                    g_hmg, g_lcdm, g_mond)
from run_timing_calibration import BACKGROUND as MICE
from timing_orbit import solve

STARTS = tuple(par("timing.start_redshifts_tested"))
ALPHAS = tuple(par("timing.growth_rates_tested"))
FLOOR = par("timing.growth_floor")
N_RANGES = 3


def assembled(a, z_obs, alpha):
    """Fraction of the final mass in place when the scale factor is a."""
    return np.clip(np.exp(-alpha * (1.0 / a - 1.0 - z_obs)), FLOOR, 1.0)


def main():
    print(__doc__)
    pairs = pd.read_csv(OUT / "timing_calibration_wide_pairs.csv")
    pairs = pairs[pairs.tau < pairs.tau.median()].sort_values("tau").reset_index(drop=True)
    m = pairs.M_total_Msun.to_numpy()[:, None]
    z = pairs.z_mean.to_numpy()
    r = pairs.sep_proper_Mpc.to_numpy() * KPC_PER_MPC
    ranges = np.array_split(np.arange(len(pairs)), N_RANGES)

    with open(OUT / "collision_velocity.csv", encoding="utf-8") as fh:
        required = list(csv.DictReader(fh))
    # the LCDM and MOND requirements are the same in every budget
    first = next(row["budget"] for row in required if row["theory"] == "HMG")
    systems = [(f"{row['theory']}, {row['budget']}" if row["theory"] == "HMG" else row["theory"],
                row["theory"], float(row["M_total_req_1e14"]) * 1e14,
                (float(row["a0_eff_over_a0"]) * A0,) if row["theory"] == "HMG" else ())
               for row in required if row["theory"] == "HMG" or row["budget"] == first]
    t_b = age_gyr(Z_OBS) - T_POST
    with open(OUT / "impact_parameter.csv", encoding="utf-8") as fh:
        r_peri = next(float(row["value"]) for row in csv.DictReader(fh)
                      if row["quantity"] == "pericentre_kpc")

    # name, options of the orbit, growth rate, separation at which the Bullet orbit ends
    variants = [("constant mass", {}, 0.0, R_NOW)]
    variants += [(f"start at z = {s:g}", {"z_start": s}, 0.0, R_NOW) for s in STARTS]
    variants += [("end at pericentre", {}, 0.0, r_peri)]
    variants += [(f"growth, alpha = {al:g}", {}, al, R_NOW) for al in ALPHAS]

    print(f"{len(pairs)} pairs, tau = {pairs.tau.min():.2f} to {pairs.tau.max():.2f}")
    print(f"{'variant':<22}{'no orbit':>9}" + "".join(f"{f'range {k + 1}':>9}" for k in range(N_RANGES))
          + f"{'rho':>7}{'p':>9}   speed at the Bullet / km/s")
    rows = []
    for name, kw, al, r_end in variants:
        def g_pair(x, a):
            grown = assembled(a, z[:, None], al) if al else 1.0
            return G * m * grown / x**2

        def g_bullet(x, a):
            grown = np.broadcast_to(assembled(a, Z_OBS, al) if al else 1.0, x.shape)
            field = {"LCDM": g_lcdm, "MOND": g_mond, "HMG": g_hmg}
            return np.array([field[theory](x[k], mass * grown[k], *scale)
                             for k, (_, theory, mass, scale) in enumerate(systems)])

        if r_end == R_NOW:
            ratio = pairs.v_measured_kms.to_numpy() / solve(g_pair, MICE, MICE.age(z), r, **kw)[0]
        else:
            ratio = np.full(len(pairs), np.nan)
        ok = np.isfinite(ratio)
        # a range is left blank when fewer than half of its pairs have an orbit
        medians = [float(np.nanmedian(ratio[k])) if 2 * ok[k].sum() >= len(k) else np.nan
                   for k in ranges]
        rho, p = spearmanr(pairs.tau[ok], ratio[ok]) if ok.any() else (np.nan, np.nan)
        lost = int((~ok).sum()) if ok.any() else np.nan
        v = solve(g_bullet, BACKGROUND, np.full(len(systems), t_b), np.full(len(systems), r_end),
                  r_at=R_V, **kw)[0]
        print(f"{name:<22}{lost:>9}" + "".join(f"{x:>9.2f}" for x in medians)
              + f"{rho:>7.2f}{p:>9.1e}   " + ", ".join(f"{x:.0f}" for x in v), flush=True)
        row = {"variant": name, "alpha": al, "pairs": len(pairs),
               "pairs_without_orbit": lost}
        row |= {f"range_{k + 1}_median": x for k, x in enumerate(medians)}
        row |= {"spearman_tau": rho, "p_tau": p}
        row |= {f"v_bullet_kms [{label}]": x for (label, *_), x in zip(systems, v)}
        rows.append(row)

    with open(OUT / "orbit_sensitivity.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten: {OUT / 'orbit_sensitivity.csv'}")


if __name__ == "__main__":
    main()
