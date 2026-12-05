#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
The bow shock as a second, independent anchor on the collision velocity.

The velocity used elsewhere in this work, 2900 km/s at a separation of 2.5 Mpc,
is the infall velocity of a constrained reconstruction of the merger, so each
theory is being asked to reproduce the initial condition of a fit rather than a
measurement.  The one quantity this system does measure is the Mach number of
its bow shock, and this script carries that measurement through to a halo speed
at the present separation, where every theory can be asked for a prediction.

Two steps, each with its own systematic.

  1.  Mach number to front speed.  v_front = M c_s with the preshock sound speed
      fixed by the Chandra pair (M = 3.0, v_front = 4700 km/s), so every other
      Mach number scales from the same preshock temperature.

  2.  Front speed to halo speed.  The front outruns the mass it traces because
      gas is drawn inward ahead of it.  The ratio is taken from the fitted
      hydrodynamical merger of Springel & Farrar (2007), 2600 / 4500.  It is a
      gas-dynamical quantity measured inside a LCDM simulation and is treated
      here as a systematic common to all three theories, not as a measurement
      independent of the gravity law.  No hydrodynamical code exists for either
      modified theory, so this step cannot be redone within them.

The prediction side changes nothing upstream.  Each theory keeps the baryonic
mass that run_collision_velocity.py already found for it, and the same orbit is
simply evaluated at the present separation instead of at 2.5 Mpc.

All three theories land between 4200 and 4800 km/s at the present separation,
inside the one-sigma band of the measured front speed and outside the band that
same measurement implies for the halo.  The two verdicts differ only by the
front-to-halo ratio, a factor of 1.7, while the theories differ among themselves
by 14 per cent, so that single systematic decides the outcome for all of them at
once and the observable cannot discriminate until it is pinned down.  Resolving
the two mass distributions does not change this: run_extended_mass_orbit.py
repeats the orbit with Plummer spheres and softening up to 1.5 Mpc and moves the
predictions by at most ten per cent.

Outputs
  outputs/shock_anchor.csv
"""

from __future__ import annotations

import csv
from pathlib import Path

from parameters import par
from mond_lensing import A0
from run_collision_velocity import (
    R_NOW, R_V, T_POST, Z_OBS,
    age_gyr, g_hmg, g_lcdm, g_mond, solve_rmax, speed,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

CS = par("shock.front_speed_chandra") / par("shock.mach_chandra")
RATIO = (par("shock.subcluster_speed_simulated")
         / par("shock.front_speed_simulated"))

MACH = [
    ("Chandra, density and temperature jump",
     par("shock.mach_chandra"),
     par("shock.mach_chandra_sigma"), par("shock.mach_chandra_sigma")),
    ("SZ, adiabatic electron heating",
     par("shock.mach_sz_adiabatic"),
     par("shock.mach_sz_adiabatic_sigma_hi"), par("shock.mach_sz_adiabatic_sigma_lo")),
    ("SZ, instantaneous equilibration",
     par("shock.mach_sz_equilibration"),
     par("shock.mach_sz_equilibration_sigma"), par("shock.mach_sz_equilibration_sigma")),
    ("reprocessed X-ray",
     par("shock.mach_xray_reprocessed"),
     par("shock.mach_xray_reprocessed_sigma"), par("shock.mach_xray_reprocessed_sigma")),
]


def field_for(row):
    """The acceleration field of one row of collision_velocity.csv."""
    M = float(row["M_req_1e14"]) * 1e14
    if row["theory"] == "LCDM":
        return (lambda r: g_lcdm(r, M)), M
    if row["theory"] == "MOND":
        return (lambda r: g_mond(r, M)), M
    ae = float(row["a0_eff_over_a0"])
    return (lambda r: g_hmg(r, M, ae * A0)), M


def main():
    print(__doc__)
    print(f"preshock sound speed implied by the Chandra pair: {CS:.1f} km/s")
    print(f"front-to-halo ratio: {RATIO:.3f}\n")

    rows = []
    print("What the shock measures, carried through to a halo speed")
    print(f"{'measurement':<40}{'M':>14}{'front (km/s)':>22}{'halo (km/s)':>22}")
    lo_all, hi_all = [], []
    for name, m, up, dn in MACH:
        v_f, v_h = m * CS, m * CS * RATIO
        print(f"{name:<40}{m:>7.2f} +{up:.2f} -{dn:.2f}"
              f"{v_f:>12.0f} +{up*CS:.0f} -{dn*CS:.0f}"
              f"{v_h:>12.0f} +{up*CS*RATIO:.0f} -{dn*CS*RATIO:.0f}")
        lo_all.append((m - dn) * CS * RATIO)
        hi_all.append((m + up) * CS * RATIO)
        rows.append({"kind": "measurement", "label": name, "theory": "",
                     "budget": "", "mach": m,
                     "v_front_kms": v_f, "v_front_lo_kms": (m - dn) * CS,
                     "v_front_hi_kms": (m + up) * CS,
                     "v_halo_kms": v_h, "v_halo_lo_kms": (m - dn) * CS * RATIO,
                     "v_halo_hi_kms": (m + up) * CS * RATIO,
                     "v_now_kms": "", "inside_front_band": "", "inside_band": ""})

    band_lo, band_hi = min(lo_all), max(hi_all)
    front_lo = min(r["v_front_lo_kms"] for r in rows)
    front_hi = max(r["v_front_hi_kms"] for r in rows)
    print(f"\none-sigma band spanned by all four, front: {front_lo:.0f} to "
          f"{front_hi:.0f} km/s")
    print(f"one-sigma band spanned by all four, halo:  {band_lo:.0f} to "
          f"{band_hi:.0f} km/s")

    t_budget = age_gyr(Z_OBS) - T_POST
    with open(OUT / "collision_velocity.csv", encoding="utf-8") as fh:
        cv = list(csv.DictReader(fh))

    print(f"\nWhat each theory predicts at the present separation of {R_NOW:.0f} kpc,")
    print("at the baryonic mass it already needs to reach 2900 km/s at 2.5 Mpc")
    print(f"{'theory, budget':<40}{'M (1e14)':>10}{'v(2.5 Mpc)':>12}"
          f"{'v(now)':>10}{'in front':>10}{'in halo':>9}")
    seen = set()
    for row in cv:
        key = (row["theory"], row["budget"])
        if key in seen:
            continue
        seen.add(key)
        gfunc, M = field_for(row)
        r_max = solve_rmax(gfunc, t_budget)
        v_now = float(speed(R_NOW, r_max, gfunc))
        v_quote = float(speed(R_V, r_max, gfunc))
        in_front = front_lo <= v_now <= front_hi
        in_halo = band_lo <= v_now <= band_hi
        label = f"{row['theory']}, {row['budget']}"
        print(f"{label:<40}{M/1e14:>10.2f}{v_quote:>12.0f}{v_now:>10.0f}"
              f"{('yes' if in_front else 'no'):>10}"
              f"{('yes' if in_halo else 'no'):>9}")
        rows.append({"kind": "prediction", "label": label,
                     "theory": row["theory"], "budget": row["budget"], "mach": "",
                     "v_front_kms": "", "v_front_lo_kms": front_lo,
                     "v_front_hi_kms": front_hi,
                     "v_halo_kms": "", "v_halo_lo_kms": band_lo,
                     "v_halo_hi_kms": band_hi,
                     "v_now_kms": v_now, "inside_front_band": int(in_front),
                     "inside_band": int(in_halo)})

    OUT.mkdir(exist_ok=True)
    with open(OUT / "shock_anchor.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten: {OUT / 'shock_anchor.csv'}")


if __name__ == "__main__":
    main()
