#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
What the assumptions of the timing orbit are worth, on the MICE pairs and at the Bullet.

The orbit of timing_orbit.py leaves the Hubble flow at a chosen redshift and keeps the
masses constant.  This script changes each in turn:

    start    the redshift at which the orbit leaves the Hubble flow;
    growth   M(z) = M(z_obs) exp[-alpha (z - z_obs)], the mean assembly history of
             Wechsler et al. (2002, ApJ 568, 52) that Angus & McGaugh (2008, MNRAS
             383, 417) applied to the Bullet Cluster, with their floor of a fiftieth
             of the final mass.

Each variant predicts the speeds of the pairs of the wider query in the lower half in
tau, in three ranges of equal occupancy, and the speed at 2.5 Mpc that the baryonic
mass required under constant masses would return at the Bullet.

Inputs
  outputs/timing_calibration_wide_pairs.csv, outputs/collision_velocity.csv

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
                                    g_hmg)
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
        hmg = [(row["budget"], float(row["M_req_1e14"]) * 1e14,
                float(row["a0_eff_over_a0"]) * A0)
               for row in csv.DictReader(fh) if row["theory"] == "HMG"]
    m_b = np.array([row[1] for row in hmg])[:, None]
    a0 = np.array([row[2] for row in hmg])[:, None]
    t_b = age_gyr(Z_OBS) - T_POST

    variants = [("constant mass", {}, 0.0)]
    variants += [(f"start at z = {s:g}", {"z_start": s}, 0.0) for s in STARTS]
    variants += [(f"growth, alpha = {al:g}", {}, al) for al in ALPHAS]

    print(f"{len(pairs)} pairs, tau = {pairs.tau.min():.2f} to {pairs.tau.max():.2f}")
    print(f"{'variant':<22}{'no orbit':>9}" + "".join(f"{f'range {k + 1}':>9}" for k in range(N_RANGES))
          + f"{'rho':>7}{'p':>9}   speed at the Bullet / km/s")
    rows = []
    for name, kw, al in variants:
        def g_pair(x, a):
            grown = assembled(a, z[:, None], al) if al else 1.0
            return G * m * grown / x**2

        def g_bullet(x, a):
            return g_hmg(x, m_b * (assembled(a, Z_OBS, al) if al else 1.0), a0)

        ratio = pairs.v_measured_kms.to_numpy() / solve(g_pair, MICE, MICE.age(z), r, **kw)[0]
        ok = np.isfinite(ratio)
        # a range is left blank when fewer than half of its pairs have an orbit
        medians = [float(np.nanmedian(ratio[k])) if 2 * ok[k].sum() >= len(k) else np.nan
                   for k in ranges]
        rho, p = spearmanr(pairs.tau[ok], ratio[ok])
        v = solve(g_bullet, BACKGROUND, np.full(len(hmg), t_b), np.full(len(hmg), R_NOW),
                  r_at=R_V, **kw)[0]
        print(f"{name:<22}{int((~ok).sum()):>9}" + "".join(f"{x:>9.2f}" for x in medians)
              + f"{rho:>7.2f}{p:>9.1e}   " + ", ".join(f"{x:.0f}" for x in v), flush=True)
        row = {"variant": name, "alpha": al, "pairs": len(pairs),
               "pairs_without_orbit": int((~ok).sum())}
        row |= {f"range_{k + 1}_median": x for k, x in enumerate(medians)}
        row |= {"spearman_tau": rho, "p_tau": p}
        row |= {f"v_bullet_kms [{b}]": x for (b, _, _), x in zip(hmg, v)}
        rows.append(row)

    with open(OUT / "orbit_sensitivity.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten: {OUT / 'orbit_sensitivity.csv'}")


if __name__ == "__main__":
    main()
