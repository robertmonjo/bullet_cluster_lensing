#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Which field carries the pairs, and what choosing the wrong one is worth.

run_pair_abundance.py extrapolates every selected halo pair from its own separation
inward to the radius at which the collision speed of the Bullet Cluster is quoted, under
Newtonian gravity.  This script repeats that extrapolation under the Milgromian and the
hyperconical field and reports what each one returns.

For a radial two-body orbit of constant total mass, energy conservation gives

    v^2(r_in) = v^2(r_out) + 2 \int_{r_in}^{r_out} g(r) dr ,

with g the relative acceleration of the pair.  Under Newtonian gravity the
integral is closed, 2 G M_tot (1/r_in - 1/r_out), and the Newtonian row below is
computed both ways, so the quadrature used for the other rows is checked against
an exact result on the same pairs.  The three point-mass laws are those of
run_collision_velocity.py:

    g_N    = G M / r^2
    g_MOND = g_N/2 + sqrt( (g_N/2)^2 + g_N a_0 )
    g_HMG  = sqrt( g_N^2 + g_N a_0_eff )

The acceleration scale of the hyperconical field is not universal: it is the one
the lensing analysis measures.  The extrapolation is therefore repeated at both ends of
the range that a0eff.csv spans over the two baryonic budgets the paper retains,
the canonical initial mass function and the constant-metallicity IGIMF.

The positions and velocities of these pairs are those of a LCDM lightcone, whose
haloes assembled under Newtonian gravity.  Extrapolating them under either modified
field applies the acceleration of one theory to the kinematics of another, so the
rows below measure the size of that inconsistency and are not bounds on anything.
This is why the abundance bound is carried Newtonian and is stated as a result
internal to LCDM.

Inputs
------
    outputs/pair_abundance_pairs.csv   written by run_pair_abundance.py
    outputs/a0eff.csv                  written by run_a0eff.py

Outputs
-------
    outputs/carry_field.csv            one row per field
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from mond_lensing import A0
from parameters import G, KPC_PER_MPC, par
from run_collision_velocity import g_hmg, g_lcdm, g_mond

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

R_QUOTE = par("bullet.separation_quote")      # kpc, where the speed is quoted
V_QUOTE = par("bullet.velocity_required")     # km/s, the speed being matched

# The two budgets the paper retains; the enriched IGIMF is excluded by the
# baryon requirement it implies and its acceleration scale is not carried here.
BUDGETS_RETAINED = ("canonical IMF", "IGIMF constant Z")

PERCENTILES = (16, 84)


def read_pairs():
    """Separation in kpc, total mass in Msun and approach speed in km/s."""
    with open(OUT / "pair_abundance_pairs.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    sep = np.array([float(r["sep_proper_Mpc"]) for r in rows]) * KPC_PER_MPC
    m_tot = np.array([float(r["M1_Msun"]) + float(r["M2_Msun"]) for r in rows])
    v_out = np.array([float(r["v_approach_kms"]) for r in rows])
    return sep, m_tot, v_out


def a0eff_span():
    """Lowest and highest a0_eff/a0 measured over the retained budgets."""
    with open(OUT / "a0eff.csv", encoding="utf-8") as fh:
        ratios = [float(r["a0_eff_over_a0"]) for r in csv.DictReader(fh)
                  if r["baryons"] in BUDGETS_RETAINED]
    return min(ratios), max(ratios)


def carry(v_out, m_tot, r_out, gfunc):
    """Extrapolate each speed inward to R_QUOTE under gfunc by quadrature."""
    out = np.empty_like(v_out)
    for i, (v0, m, r0) in enumerate(zip(v_out, m_tot, r_out)):
        work, _ = quad(gfunc, R_QUOTE, r0, args=(m,), limit=200)
        out[i] = np.sqrt(v0**2 + 2.0 * work)
    return out


def carry_newtonian_closed(v_out, m_tot, r_out):
    """The same extrapolation under Newtonian gravity, in closed form."""
    return np.sqrt(v_out**2 + 2.0 * G * m_tot * (1.0 / R_QUOTE - 1.0 / r_out))


def summarise(name, ratio, v):
    lo, hi = np.percentile(v, PERCENTILES)
    return {"field": name,
            "a0_eff_over_a0": "" if ratio is None else f"{ratio:.6g}",
            "pairs": len(v),
            "median_kms": float(np.median(v)),
            "p16_kms": float(lo),
            "p84_kms": float(hi),
            "max_kms": float(v.max()),
            "at_or_above_quote": int((v >= V_QUOTE).sum())}


def main() -> None:
    sep, m_tot, v_out = read_pairs()
    lo, hi = a0eff_span()

    fields = [("Newtonian", None, g_lcdm),
              ("Milgromian", None, g_mond),
              ("hyperconical", lo, lambda r, m: g_hmg(r, m, lo * A0)),
              ("hyperconical", hi, lambda r, m: g_hmg(r, m, hi * A0))]

    rows = []
    for name, ratio, gfunc in fields:
        v = carry(v_out, m_tot, sep, gfunc)
        if name == "Newtonian":
            exact = carry_newtonian_closed(v_out, m_tot, sep)
            residual = np.abs(v / exact - 1.0).max()
            print(f"quadrature against the closed form: "
                  f"largest relative difference {residual:.1e}")
        rows.append(summarise(name, ratio, v))

    OUT.mkdir(exist_ok=True)
    with open(OUT / "carry_field.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\ncarried from each pair's own separation in to {R_QUOTE:g} kpc, "
          f"against a quoted {V_QUOTE:g} km/s\n")
    print(f"{'field':<14}{'a0_eff/a0':>10}{'median':>9}{'max':>8}"
          f"{'>= quoted':>11}")
    for r in rows:
        print(f"{r['field']:<14}{r['a0_eff_over_a0']:>10}"
              f"{r['median_kms']:>9.0f}{r['max_kms']:>8.0f}"
              f"{r['at_or_above_quote']:>8} /{r['pairs']:>2}")


if __name__ == "__main__":
    main()
