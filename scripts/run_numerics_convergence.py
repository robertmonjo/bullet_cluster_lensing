#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""How accurate the line-of-sight integral is at the node count used.

The deflection integral in its radial form, Eq. (6) of Zhang et al. (2026), is
evaluated by Simpson's rule on a uniform grid in the hyperbolic angle.  Simpson's error falls as N^-4 for a smooth
integrand, so the value at four times the nodes is an estimate of the truth good
enough to measure the error of the production setting against it.

The two fields are not equally smooth.  The Milgromian interpolating function is
analytic in g_N, whereas the HMG field carries the vicinity construction,
whose clip at [r_grav, r_vic] makes the integrand non-differentiable there; that is why the two
converge at different rates.

The HMG field is therefore exercised at the vicinity parameters the fits
return, read from outputs/predict_s.csv, and not at the s = 1,
r_vic = infinity defaults, which have no clip and so understate the error by
eight orders of magnitude.  The accuracy the paper quotes is the worst case over
those configurations.

Outputs
  outputs/numerics_convergence.csv
"""
from __future__ import annotations

import csv
from pathlib import Path



import mond_lensing as ML
from mond_lensing import g_bar, g_mond
from hmg_lensing import g_hmg_plummer
from parameters import par

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

NODES = par("numerics.deflection_nodes")
REFERENCE = 4 * NODES
APERTURES = par("bullet.apertures")

# a representative lens: the southern core's Plummer representation
M_TEST, A_TEST = 1.0e14, 100.0


def mean_field(b, gfunc, nodes):
    """The aperture-averaged field at impact parameter b, at a given node count."""
    kept = ML.N_THETA
    try:
        ML.N_THETA = nodes
        return g_bar(b, M_TEST, A_TEST, gfunc)
    finally:
        ML.N_THETA = kept


def production_vicinities():
    """The (s, r_vic) pairs the deflection fits return, from predict_s.csv."""
    path = ROOT / "outputs" / "predict_s.csv"
    out = []
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["has_solution"] != "1":
                continue
            out.append((f"{row['baryons']}, {row['core']}",
                        float(row["s_required"]), float(row["r_vic_kpc"])))
    if not out:
        raise SystemExit(f"no solved vicinity in {path}; run run_predict_s.py")
    return out


def main():
    print(__doc__)
    fields = [("Milgromian, Eq. (1)", "analytic", g_mond)]
    for label, s, r_vic in production_vicinities():
        fields.append((
            "HMG, Eq. (4)", label,
            lambda r, M, a, s=s, r_vic=r_vic: g_hmg_plummer(r, M, a, s, r_vic)))

    rows = []
    print(f"{'field':<22}{'configuration':<28}{'aperture/kpc':>14}"
          f"{'relative error':>18}")
    worst_by_field = {}
    for name, config, gfunc in fields:
        for b in APERTURES:
            coarse = mean_field(b, gfunc, NODES)
            fine = mean_field(b, gfunc, REFERENCE)
            err = abs(coarse - fine) / abs(fine)
            worst_by_field[name] = max(worst_by_field.get(name, 0.0), err)
            print(f"{name:<22}{config:<28}{b:>14.0f}{err:>18.2e}")
            rows.append({"field": name, "configuration": config,
                         "aperture_kpc": b, "nodes": NODES,
                         "reference_nodes": REFERENCE, "relative_error": err})
    print()
    for name, worst in worst_by_field.items():
        print(f"worst over all configurations: {name:<22}{worst:>12.2e}")

    OUT.mkdir(exist_ok=True)
    with open(OUT / "numerics_convergence.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"written: {OUT / 'numerics_convergence.csv'}")


if __name__ == "__main__":
    main()
