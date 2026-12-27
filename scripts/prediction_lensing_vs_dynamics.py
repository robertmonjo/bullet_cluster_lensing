#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
The space-like part of the HMG acceleration and the effective acceleration,
against the KiDS-1000 galaxy-galaxy lensing signal.

The acceleration of a body on a circular orbit in Monjo (2023) has two parts:

    space-like   a_add = a_N + (c/t_0) q     the gradient of the projected hhat_tt,
                                             their Eq. (Pioneer0)
    time-like    (c/t_0) q                   the time-like contribution to the
                                             centrifugal acceleration

and the effective centripetal acceleration combines them with the Lorentzian
signature, so that the squares of the projective term cancel:

    g_dyn^2 = (a_N + (c/t_0) q)^2 - ((c/t_0) q)^2 = a_N^2 + 2 a_N (c/t_0) q .

The space-like part equals g_dyn only where a_N >> (c/t_0) q.  At the KiDS-1000
radii the projective term is hundreds to tens of thousands of times a_N
(column proj_over_aN), the space-like part overshoots the measured signal by more
than an order of magnitude, and g_dyn matches the same points to tens of percent.

The KiDS measurement is a lensing measurement: an excess surface density is
converted to an acceleration through the general-relativistic relation, so the
quantity tabulated as g_obs is what light does, not what orbits do.

The baryonic masses and the measured profiles are those of Brouwer et al. (2021);
the vicinity amplitudes are the HMG fits of Monjo & Ullah (2026, A&A 716, A64) to
the same sample.
"""
from __future__ import annotations

import csv
from collections import OrderedDict
from pathlib import Path

import numpy as np

from parameters import par
from mond_lensing import A0, G
from hmg_lensing import C_OVER_T0, T0, eps_H2_0, q_projective

ROOT = Path(__file__).resolve().parent.parent
KIDS = ROOT / "data" / "raw" / "kids_isolated_brouwer2021.csv"
OUT = ROOT / "outputs"


def read_kids():
    """Baryonic mass and measured profile of each stellar-mass bin."""
    bins = OrderedDict()
    with open(KIDS, encoding="utf-8") as fh:
        for r in csv.DictReader(ln for ln in fh if not ln.startswith("#")):
            key = int(r["bin"])
            if key not in bins:
                bins[key] = (float(r["M_bar_Msun"]), [])
            bins[key][1].append((float(r["R_Mpc"]), float(r["g_obs"])))
    return list(bins.values())

S_PER_BIN = tuple(par("hmg.s_kids_bins"))
R_COMPARED = np.array(par("hmg.radii_kids_compared"))


def q_of_r(r_kpc, mbar, s):
    """The projective factor at radius r for a point mass of baryonic mass mbar."""
    r = np.asarray(r_kpc, float)
    vN2 = G * mbar / r
    vH2 = (r / T0) ** 2
    xi2 = 1.0 / s**3 + eps_H2_0() * vH2 / (2.0 * vN2)
    return q_projective(np.abs(1.0 / xi2 - 1.0) / (1.0 / xi2 + 1.0))


def fields(r_kpc, mbar, s):
    """a_N, q, g_dyn, a_add, the full projective gradient and the Milgromian field.

    All accelerations in units of a_0.  ``a_full`` is the gradient of the whole
    projective potential, (c/t_0) d(rq)/dr, rather than (c/t_0) q alone: q itself
    falls with radius, so the full gradient is the weaker of the two and is the
    fairer test of the space-like part.
    """
    r = np.asarray(r_kpc, float)
    aN = G * mbar / r**2
    q = q_of_r(r, mbar, s)
    h = 1e-5 * r
    d_rq = ((r + h) * q_of_r(r + h, mbar, s)
            - (r - h) * q_of_r(r - h, mbar, s)) / (2.0 * h)
    g_dyn = np.sqrt(aN**2 + 2.0 * aN * C_OVER_T0 * q)
    a_add = aN + C_OVER_T0 * q
    a_full = aN + C_OVER_T0 * d_rq
    g_mond = aN / 2.0 + np.sqrt((aN / 2.0) ** 2 + aN * A0)
    return (aN / A0, q, g_dyn / A0, a_add / A0, a_full / A0, g_mond / A0)


def compared_rows(data):
    """The measured points at the declared comparison radii, nearest match."""
    picked = []
    for target in R_COMPARED:
        rmpc, g = min(data, key=lambda row: abs(row[0] - target))
        if abs(rmpc - target) > 0.02 * target:
            raise ValueError(f"no measured point within 2% of {target} Mpc")
        picked.append((rmpc, g))
    return picked


def main():
    print(__doc__)
    print(f"(c/t_0) q_max = {C_OVER_T0 * q_projective(0.0) / A0:.2f} a_0, so the "
          f"projective term alone is of order a_0 wherever q is not small.\n")

    print("The effective acceleration g_dyn and the space-like part a_add against the "
          "measured KiDS-1000 signal")
    print(f"{'bin':>4}{'M_bar':>11}{'s':>7}{'r/Mpc':>7}{'g_obs':>9}"
          f"{'g_dyn':>9}{'dyn/obs':>9}{'a_add':>9}{'add/obs':>9}"
          f"{'a_full':>9}{'full/obs':>10}")
    worst_dyn, worst_add, worst_full = 0.0, 0.0, 0.0
    ratios = []
    rows_out = []
    kids = read_kids()
    for i, ((mbar, data), s_bin) in enumerate(zip(kids, S_PER_BIN), start=1):
        for rmpc, g in compared_rows(data):
            gobs = g / par("mond.a0")
            aN, q, gd, ga, gf, _ = fields(rmpc * 1000.0, mbar, s_bin)
            # projective term over the Newtonian one, both in units of a_0
            ratio = float(C_OVER_T0 * q / A0 / aN)
            ratios.append(ratio)
            worst_dyn = max(worst_dyn, abs(gd / gobs - 1.0))
            worst_add = max(worst_add, ga / gobs)
            worst_full = max(worst_full, gf / gobs)
            print(f"{i:>4}{mbar:>11.2e}{s_bin:>7.3f}{rmpc:>7.2f}{gobs:>9.4f}"
                  f"{gd:>9.4f}{gd / gobs:>9.2f}{ga:>9.3f}{ga / gobs:>9.0f}"
                  f"{gf:>9.3f}{gf / gobs:>10.0f}")
            rows_out.append({
                "bin": i, "M_bar_Msun": f"{mbar:.6e}", "s": s_bin,
                "R_Mpc": f"{rmpc:.6f}", "g_obs_over_a0": f"{gobs:.8f}",
                "g_dyn_over_a0": f"{gd:.8f}", "dyn_over_obs": f"{gd / gobs:.6f}",
                "a_add_over_a0": f"{ga:.8f}", "add_over_obs": f"{ga / gobs:.6f}",
                "a_full_over_a0": f"{gf:.8f}", "full_over_obs": f"{gf / gobs:.6f}",
                "aN_over_a0": f"{float(aN):.8e}", "proj_over_aN": f"{ratio:.6e}",
            })
        print()

    OUT.mkdir(exist_ok=True)
    with open(OUT / "kids_fields.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"g_dyn departs from the measurement by at most {100 * worst_dyn:.0f}%.")
    print(f"The space-like part exceeds it by up to {worst_add:.0f} times, and with "
          f"the full gradient (c/t_0) d(rq)/dr by up to {worst_full:.0f} times.")
    print(f"At these radii the projective term is {min(ratios):.0f} to "
          f"{max(ratios):.0f} times a_N.\n")
    print("""Light follows the effective acceleration.  What remains to be measured is how
strongly it responds to the excess of g_dyn over the Newtonian part,

    g_lens = a_N + w ( g_dyn - a_N ) ,

with w = 1 for gamma_PPN = 1 on the effective acceleration.  That is what the KiDS
fits assume, and run_hmg_w.py measures it on the Bullet Cluster.""")


if __name__ == "__main__":
    main()
