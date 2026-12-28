#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
The measured baryons of the three core regions, counted once.

Zhang et al. (2026) tabulate, for each of the three cores, the two-dimensional
projected mass within a radius of that core's brightest cluster galaxy, with the
gas taken from a single surface-density model normalised once for the whole
system.  The three entries are therefore integrals of one distribution over
three discs, not the masses of three components.  The two main-clump discs are
separated by the measured distance between the two brightest cluster galaxies,
which is smaller than their radius at the outer aperture, so each disc contains
the other's centre and they share half their area.  Adding the three entries
counts the shared region twice.

Three references are tabulated instead.

    sum        the plain sum of the three outer apertures, as published
    disjoint   the larger main-clump aperture plus the subclump, whose discs do
               not overlap; a mass contained in one region, hence a
               model-independent lower bound on the total
    union      the mass of the union of the three discs, which needs a model of
               how the main clump is distributed between its two centres

For the union the main clump is written as two identical axisymmetric components,
one on each brightest cluster galaxy, whose summed surface density reproduces the
measured aperture profile.  Each component is a projected Plummer sphere, for
which the mass inside a radius of its own centre and the mass it places inside a
disc at the measured separation are both elementary.  The fraction of the summed
pair that remains in the union is then applied to the measured sum.  The subclump
disc overlaps neither of the other two and enters all three references unchanged.

Outputs
  outputs/baryon_reference.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares

from parameters import par

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"

APERTURES = tuple(par("bullet.apertures"))
R_OUT = APERTURES[-1]
SEP = par("bullet.separation_bcg")
MAIN = ("south", "north")
BUDGET_COL = {"canonical IMF": "M_bar_IMF",
              "IGIMF constant Z": "M_bar_IG_lo",
              "IGIMF enriched Z": "M_bar_IG_hi",
              "X-ray gas only": "M_gas"}


def read_budget():
    out = {}
    with open(RAW / "baryonic_budget_zhang2026.csv", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(r for r in fh if not r.startswith("#")):
            out[(row["core"], float(row["r_p_kpc"]))] = row
    return out


def sigma(rho, M, a):
    """Surface density of a projected Plummer sphere."""
    return M * a ** 2 / (np.pi * (rho ** 2 + a ** 2) ** 2)


def own(R, M, a):
    """Mass of the component inside a radius R of its own centre."""
    return M * R ** 2 / (R ** 2 + a ** 2)


def cross(R, M, a, d=SEP):
    """Mass the component places inside a disc of radius R at distance d."""
    def integrand(rho):
        if rho <= R - d:
            w = 2.0 * np.pi
        elif rho >= R + d:
            w = 0.0
        else:
            u = np.clip((R ** 2 - d ** 2 - rho ** 2) / (2.0 * d * rho), -1.0, 1.0)
            w = 2.0 * (np.pi - np.arccos(u))
        return sigma(rho, M, a) * rho * w
    return quad(integrand, 0.0, 50.0 * a, limit=400,
                points=[max(R - d, 0.0), R + d])[0]


def lens(R, M, a, d=SEP):
    """Mass the component places inside the area its disc shares with the other."""
    def integrand(rho):
        if rho <= 0.0:
            return 0.0
        c = np.clip((rho ** 2 + d ** 2 - R ** 2) / (2.0 * rho * d), -1.0, 1.0)
        return sigma(rho, M, a) * rho * 2.0 * np.arccos(c)
    return quad(integrand, 0.0, R, limit=400)[0]


def union_fraction(profile):
    """Fraction of the summed main-clump apertures that the union retains.

    `profile` maps aperture radius to the mean of the two measured masses.
    """
    radii = np.array(APERTURES)
    obs = np.array([profile[r] for r in APERTURES])

    def residual(p):
        M, a = np.exp(p)
        return np.array([own(r, M, a) + cross(r, M, a) for r in radii]) - obs

    M, a = np.exp(least_squares(residual, np.log([obs[-1] * 4.0, 2.0 * R_OUT])).x)
    aperture = own(R_OUT, M, a) + cross(R_OUT, M, a)
    shared = 2.0 * lens(R_OUT, M, a)
    return (2.0 * aperture - shared) / (2.0 * aperture), a


def main():
    print(__doc__)
    bary = read_budget()
    area = 2.0 * np.arccos(SEP / (2.0 * R_OUT)) - np.sin(2.0 * np.arccos(SEP / (2.0 * R_OUT)))
    print(f"the two main-clump discs of radius {R_OUT:.0f} kpc at a separation of "
          f"{SEP:.0f} kpc share {area / np.pi:.1%} of their area\n")

    rows = []
    print(f"{'budget':<18}{'sum':>9}{'disjoint':>10}{'union':>9}"
          f"{'sum/union':>11}{'a_fit kpc':>11}")
    for label, col in BUDGET_COL.items():
        main_ap = {c: float(bary[(c, R_OUT)][col]) for c in MAIN}
        sub_ap = float(bary[("sub", R_OUT)][col])
        mean_prof = {r: np.mean([float(bary[(c, r)][col]) for c in MAIN])
                     for r in APERTURES}
        frac, a_fit = union_fraction(mean_prof)
        m_sum = sum(main_ap.values()) + sub_ap
        m_disjoint = max(main_ap.values()) + sub_ap
        m_union = sum(main_ap.values()) * frac + sub_ap
        print(f"{label:<18}{m_sum:>9.3f}{m_disjoint:>10.3f}{m_union:>9.3f}"
              f"{m_sum / m_union:>11.2f}{a_fit:>11.0f}")
        rows.append({"budget": label,
                     "M_sum_1e14": m_sum,
                     "M_disjoint_1e14": m_disjoint,
                     "M_union_1e14": m_union,
                     "union_fraction_main": frac,
                     "a_main_component_kpc": a_fit,
                     "disjoint_cores": f"{max(main_ap, key=main_ap.get)}+sub"})

    OUT.mkdir(exist_ok=True)
    with open(OUT / "baryon_reference.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten: {OUT / 'baryon_reference.csv'}")


if __name__ == "__main__":
    main()
