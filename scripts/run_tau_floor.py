#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""Where the Bullet lies in tau, and why a halo catalogue cannot reach it.

tau is the free-fall crossing time of Kroeker & Carlberg (1991) at a pair's separation
and total mass, (pi/2) sqrt(r^3 / 2GM), divided by the age of the universe at its
redshift, the scale on which run_timing_calibration.py bins the ratio of measured to
predicted speed.

The exclusion limit follows.  A friends-of-friends catalogue cannot hold a pair
closer than R200m(1) + R200m(2); since R200m scales as M^(1/3), r^3 is
proportional to M, the mass cancels out of the crossing time, and the limit is
a function of redshift alone.  No choice of masses lets such a catalogue sample
a pair at the Bullet's tau.

The binned ratio of the wider query, outputs/timing_calibration_wide_bins.csv,
is written by run_timing_calibration.py --sample wide, which runs first.  No pair of
the catalogue comes near the Bullet in tau, so the ratio there is not measured.  To
show what a trend hidden in the scatter could do, a straight line through the lower
half in tau is extended to the Bullet, fitted four ways in each of two subsets that
share no pair, the sub-volume and the pairs of the wider query outside it.

Outputs
  outputs/tau_floor.csv
  outputs/tau_extrapolation.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from parameters import KPC_PER_MPC, par
from run_pair_abundance import r200m
from timing_orbit import Background, crossing_time

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

OM_MICE = par("cosmology.Omega_m_mice")
H_MICE = par("cosmology.h_mice")
MICE = Background(100.0 * H_MICE, OM_MICE)
ADOPTED = Background(par("cosmology.H0"), par("cosmology.Omega_m"))

Z_BULLET = par("bullet.redshift")
R_BULLET = par("bullet.separation_now")                                  # kpc
M_BULLET = par("bullet.mass_primary_lcdm") + par("bullet.mass_secondary_lcdm")

Z_MIN, Z_MAX = par("pair_selection.z_min"), par("pair_selection.z_max")
RATIO_MIN = par("pair_selection.mass_ratio_min")


def tau(r_kpc, m_msun, z, background):
    return float(crossing_time(r_kpc, m_msun) / background.age(z))


def floor_separation_kpc(m_total, ratio, z):
    """Halo exclusion limit R200m(1) + R200m(2), in proper kpc."""
    m1 = m_total * ratio / (1.0 + ratio)
    m2 = m_total / (1.0 + ratio)
    return (r200m(m1, z, OM_MICE, H_MICE)
            + r200m(m2, z, OM_MICE, H_MICE)) * KPC_PER_MPC


def main():
    print(__doc__)

    rows = []

    # ---------------------------------------------------------------- the Bullet
    t_ff = float(crossing_time(R_BULLET, M_BULLET))
    age_b = float(ADOPTED.age(Z_BULLET))
    tau_b = tau(R_BULLET, M_BULLET, Z_BULLET, ADOPTED)
    print(f"The Bullet: M_tot = {M_BULLET:.3e} Msun, r = {R_BULLET:.0f} kpc, "
          f"z = {Z_BULLET}")
    print(f"  free-fall crossing time    {t_ff:.3f} Gyr")
    print(f"  age of the universe there  {age_b:.3f} Gyr")
    print(f"  tau                        {tau_b:.3f}\n")
    rows.append({"case": "Bullet Cluster", "z": Z_BULLET,
                 "separation_kpc": R_BULLET, "M_total_Msun": M_BULLET, "mass_ratio": "",
                 "t_crossing_Gyr": t_ff, "age_Gyr": age_b, "tau": tau_b})

    # ------------------------------------------------------- the exclusion limit
    print("The exclusion limit of a friends-of-friends catalogue")
    print(f"{'z':>6}{'r_limit/Mpc':>14}{'tau':>10}   "
          f"(total mass 1e15, mass ratio {RATIO_MIN:g})")
    floors = []
    for z in np.linspace(Z_MIN, Z_MAX, 5):
        r_f = floor_separation_kpc(1.0e15, RATIO_MIN, z)
        t_f = tau(r_f, 1.0e15, z, MICE)
        floors.append(t_f)
        print(f"{z:>6.2f}{r_f / KPC_PER_MPC:>14.2f}{t_f:>10.3f}")
        rows.append({"case": "exclusion limit", "z": z,
                     "separation_kpc": r_f, "M_total_Msun": 1.0e15, "mass_ratio": RATIO_MIN,
                     "t_crossing_Gyr": float(crossing_time(r_f, 1.0e15)),
                     "age_Gyr": float(MICE.age(z)), "tau": t_f})

    print(f"\nthe limit spans tau = {min(floors):.2f} to {max(floors):.2f} over "
          f"z = {Z_MIN} to {Z_MAX}")

    # the whole grid: total masses 1e14 to 1e16, mass ratios 1 to 10, the sampled z
    grid = []
    for m in (1.0e14, 1.0e15, 1.0e16):
        for q in (1.0, 3.0, 10.0):
            for z in np.linspace(Z_MIN, Z_MAX, 5):
                r_f = floor_separation_kpc(m, q, z)
                t_f = tau(r_f, m, z, MICE)
                grid.append(t_f)
                rows.append({"case": "exclusion grid", "z": z, "separation_kpc": r_f,
                             "M_total_Msun": m, "mass_ratio": q,
                             "t_crossing_Gyr": float(crossing_time(r_f, m)),
                             "age_Gyr": float(MICE.age(z)), "tau": t_f})
    print(f"over total masses 1e14 to 1e16, mass ratios 1 to 10 and z = {Z_MIN} to "
          f"{Z_MAX} it lies between {min(grid):.2f} and {max(grid):.2f}")
    print(f"the Bullet lies a factor {min(grid) / tau_b:.0f} below the lowest limit, so "
          f"no catalogue of this kind samples it")

    # ---------------------------------------- the lowest bin of the wider query
    path = OUT / "timing_calibration_wide_bins.csv"
    with open(path, encoding="utf-8") as fh:
        bins = list(csv.DictReader(fh))
    n_pairs = sum(int(b["pairs"]) for b in bins)
    lowest = bins[0]
    lo, hi = float(lowest["pct16"]), float(lowest["pct84"])
    print(f"\nThe binned ratio of the wider query, over {n_pairs} pairs in {len(bins)} "
          f"bins of equal occupancy, from tau = {float(lowest['tau_from']):.2f} to "
          f"{float(bins[-1]['tau_to']):.2f}")
    print("  medians: " + ", ".join(f"{float(b['median']):.2f}" for b in bins))
    print(f"  lowest bin, 16 to 84 per cent: {lo:.2f} to {hi:.2f}")
    z0, z1 = par("pair_selection.calibration_subvolume_z")
    print(f"  set beside the sub-volume of run_timing_calibration.py, which covers "
          f"z = {z0:g} to {z1:g} and not the redshift of the Bullet")
    rows.append({"case": "wider query, lowest bin", "z": float(lowest["mean_z"]),
                 "separation_kpc": "", "M_total_Msun": "", "mass_ratio": "",
                 "t_crossing_Gyr": "", "age_Gyr": "",
                 "tau": f"{lo:.2f} to {hi:.2f}"})

    # ------------------------------ the lower-half trend, extended to the Bullet
    # Not a measurement: no catalogued pair comes within a factor of ten of the
    # Bullet in tau.  The lines show how far a trend compatible with the pairs could
    # take the ratio there, and how much that depends on the way the line is drawn.
    print(f"\nA straight line through the lower half in tau, extended to tau = {tau_b:.3f}")
    print(f"{'sample':<12}{'fit':<34}{'slope':>8}{'ratio there':>13}")
    extrap = []
    for sample, tag in (("sub-volume", ""), ("outside it", "_outside")):
        pr = pd.read_csv(OUT / f"timing_calibration{tag}_pairs.csv")
        bn = pd.read_csv(OUT / f"timing_calibration{tag}_bins.csv")
        half = pr[pr.tau < pr.tau.median()]
        low3 = bn.iloc[: len(bn) // 2]
        centres = [pr.tau[(pr.tau >= b.tau_from) & (pr.tau < b.tau_to)].median()
                   for b in low3.itertuples()]
        fits = {
            "least squares, pairs": tuple(np.polyfit(half.tau, half.ratio, 1)),
            "Theil-Sen, pairs": tuple(theilslopes(half.ratio, half.tau)[:2]),
            "bin medians at bin midpoints": tuple(np.polyfit(
                (low3.tau_from + low3.tau_to) / 2.0, low3["median"], 1)),
            "bin medians at their median tau": tuple(np.polyfit(
                centres, low3["median"], 1)),
        }
        for fit, (slope, icpt) in fits.items():
            at_b = icpt + slope * tau_b
            print(f"{sample:<12}{fit:<34}{slope:>8.3f}{at_b:>13.2f}")
            extrap.append({"sample": sample, "fit": fit, "pairs": len(half),
                           "tau_to": pr.tau.median(), "slope": slope,
                           "intercept": icpt, "ratio_at_bullet": at_b})
    r_at = [e["ratio_at_bullet"] for e in extrap]
    print(f"over both subsets and the four fits: {min(r_at):.2f} to {max(r_at):.2f}, "
          f"mean {np.mean(r_at):.2f}")

    OUT.mkdir(exist_ok=True)
    with open(OUT / "tau_floor.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten: {OUT / 'tau_floor.csv'}")
    with open(OUT / "tau_extrapolation.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(extrap[0]))
        w.writeheader()
        w.writerows(extrap)
    print(f"written: {OUT / 'tau_extrapolation.csv'}")


if __name__ == "__main__":
    main()
