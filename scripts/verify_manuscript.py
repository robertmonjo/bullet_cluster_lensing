#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""Check the numbers written in main.tex against the tables the scripts produce.

verify_results.py answers a different question: it reruns the pipeline and checks
that the CSVs come back identical.  That proves the computation is reproducible.
It cannot see the manuscript at all, so a figure quoted in the prose that no
script ever printed, or one transcribed from the wrong column, passes it
untouched.  Three such errors reached a draft with that check green.

This script closes that gap from the other side.  Each claim below names a
sentence of the manuscript, the file and field that back it, and a tolerance.
A claim whose value is not in any output file has no entry here and cannot get
one: that is the point.  If a number belongs in the prose, a script has to print
it first.

Usage
  python verify_manuscript.py            # check every claim
  python verify_manuscript.py --list     # show the claims and their sources
Exit status is 1 if any claim fails, so this is usable as a release gate.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEX = ROOT / "main.tex"
OUT = ROOT / "outputs"
RAW = ROOT / "data" / "raw"


# --------------------------------------------------------------- readers
def rows(path):
    with open(path, encoding="utf-8") as fh:
        lines = [ln for ln in fh if not ln.startswith("#")]
    return list(csv.DictReader(lines))


def keyed(path, key="quantity", val="value"):
    out = {}
    for r in rows(path):
        try:
            out[r[key]] = float(r[val])
        except ValueError:
            continue          # a descriptive row, not a number
    return out


def cell(path, field, **where):
    """The one row matching every `where` condition, as a float of `field`."""
    hits = [r for r in rows(path)
            if all(r[k] == v for k, v in where.items())]
    if len(hits) != 1:
        raise LookupError(f"{path.name}: {len(hits)} rows match {where}")
    return float(hits[0][field])


def worst(path, col, **where):
    hits = [float(r[col]) for r in rows(path)
            if all(r[k] == v for k, v in where.items())]
    if not hits:
        raise LookupError(f"{path.name}: no row matches {where}")
    return max(hits)


# --------------------------------------------------------------- claims
# (label, the literal as it appears in main.tex, the value from the outputs,
#  relative tolerance)
def build_claims():
    cv = rows(OUT / "collision_velocity.csv")
    imp = keyed(OUT / "impact_parameter.csv")
    tau = keyed(OUT / "tau_floor.csv", key="case", val="tau")

    def velo(theory, budget, field):
        return cell(OUT / "collision_velocity.csv", field,
                    theory=theory, budget=budget)

    c = []
    a = c.append

    # --- Section 2, the quadrature
    a(("quadrature, Milgromian", "10^{-15}",
       worst(OUT / "numerics_convergence.csv", "relative_error",
             field="Milgromian, Eq. (1)"), None, "below"))
    a(("quadrature, HMG", "2\\times10^{-7}",
       worst(OUT / "numerics_convergence.csv", "relative_error",
             field="HMG, Eq. (4)"), None, "below"))

    # --- Table 1, the acceleration scale
    for core, lit in (("south", 4.22), ("north", 4.12), ("sub", 6.49)):
        a((f"Table 1, canonical {core}", f"{lit}",
           cell(OUT / "a0eff.csv", "a0_eff_over_a0",
                baryons="canonical IMF", core=core), lit, "equal"))
    for core, lit in (("south", 2.70), ("north", 3.03), ("sub", 4.06)):
        a((f"Table 1, constant-Z {core}", f"{lit}",
           cell(OUT / "a0eff.csv", "a0_eff_over_a0",
                baryons="IGIMF constant Z", core=core), lit, "equal"))
    for core, lit in (("south", 0.61), ("north", 1.53), ("sub", 1.61)):
        a((f"Table 1, enriched {core}", f"{lit}",
           cell(OUT / "a0eff.csv", "a0_eff_over_a0",
                baryons="IGIMF enriched Z", core=core), lit, "equal"))

    # --- Section 6, the vicinity radius each measured scale implies
    solved = [float(r["r_vic_kpc"]) for r in rows(OUT / "predict_s.csv")
              if r["has_solution"] == "1"]
    a(("vicinity radius, low", "362", min(solved), 362.0, "equal"))
    a(("vicinity radius, high", "1316", max(solved), 1316.0, "equal"))
    a(("combinations with a solution", "eight", float(len(solved)), 8.0, "equal"))

    # --- Table 2, the required mass
    for theory, budget, m, meas, cosm in (
            ("MOND", "IGIMF constant Z", 6.66, 2.89, 1.96),
            ("MOND", "canonical IMF", 6.66, 3.50, 1.96),
            ("MOND", "IGIMF enriched Z", 6.66, 2.09, 1.96),
            ("HMG", "canonical IMF", 1.63, 0.86, 0.48),
            ("HMG", "IGIMF constant Z", 2.47, 1.07, 0.72),
            ("HMG", "IGIMF enriched Z", 6.27, 1.97, 1.84)):
        tag = f"Table 2, {theory} {budget}"
        a((tag + " mass", f"{m}", velo(theory, budget, "M_req_1e14"), m, "equal"))
        a((tag + " /measured", f"{meas}",
           velo(theory, budget, "over_measured"), meas, "equal"))
        a((tag + " /cosmic", f"{cosm}",
           velo(theory, budget, "over_cosmic"), cosm, "equal"))

    # --- the systematic carried through, Section 4
    for budget, lo_m, hi_m, lo_c, hi_c in (
            ("canonical IMF", 0.53, 1.88, 0.30, 1.05),
            ("IGIMF constant Z", 0.66, 2.34, 0.45, 1.59)):
        for field, lit in (("over_measured_lo", lo_m), ("over_measured_hi", hi_m),
                           ("over_cosmic_lo", lo_c), ("over_cosmic_hi", hi_c)):
            a((f"systematic, {budget}, {field}", f"{lit}",
               cell(OUT / "systematic_spans.csv", field,
                    theory="HMG", budget=budget), lit, "equal"))

    # --- the impact parameter, Section 4
    a(("impact parameter, tangential speed", "537",
       imp["v_tangential_at_quote_kms"], 537.0, "equal"))
    a(("impact parameter, kinetic fraction", "3.4\\%",
       100 * imp["kinetic_energy_fraction_tangential"], 3.4, "equal"))
    a(("impact parameter, radial change", "2.0\\%",
       -100 * imp["resolved_orbit_change_radial"], 2.0, "equal"))
    a(("impact parameter, total change", "0.3\\%",
       -100 * imp["resolved_orbit_change"], 0.3, "equal"))
    a(("angular momentum", "1.34\\times10^{6}",
       imp["angular_momentum_kpc_kms"] / 1e6, 1.34, "equal"))

    # --- tau, Section 4
    a(("Bullet tau", "0.022", tau["Bullet Cluster"], 0.022, "equal"))
    floors = [float(r["tau"]) for r in rows(OUT / "tau_floor.csv")
              if r["case"] == "exclusion floor"]
    a(("exclusion floor, low", "0.36", min(floors), 0.36, "equal"))
    a(("exclusion floor, high", "0.40", max(floors), 0.40, "equal"))
    a(("Bullet below the floor by", "seventeen",
       min(floors) / tau["Bullet Cluster"], 17.0, "round"))

    # --- the sub-sample calibration, Section 4
    import numpy as np
    from scipy.stats import spearmanr
    pr = rows(OUT / "timing_calibration_pairs.csv")
    ratio = np.array([float(r["ratio"]) for r in pr])
    tt = np.array([float(r["tau"]) for r in pr])
    a(("sub-sample pairs with an orbit", "306", float(len(pr)), 306, "equal"))
    a(("sub-sample median", "1.13", float(np.median(ratio)), 1.13, "equal"))
    a(("sub-sample tau min", "0.37", float(tt.min()), 0.37, "equal"))
    a(("sub-sample tau max", "0.83", float(tt.max()), 0.83, "equal"))
    rho, _ = spearmanr(tt, ratio)
    a(("sub-sample Spearman", "0.34", float(rho), 0.34, "equal"))
    bins = rows(OUT / "timing_calibration_bins.csv")
    a(("sub-sample lowest bin", "1.04", float(bins[0]["median"]), 1.04, "equal"))
    a(("sub-sample highest bin", "1.51", float(bins[-1]["median"]), 1.51, "equal"))
    m = tt < 0.73
    a(("sub-sample below 0.73, median", "1.07",
       float(np.median(ratio[m])), 1.07, "equal"))
    rho, p = spearmanr(tt[m], ratio[m])
    a(("sub-sample below 0.73, Spearman", "0.13", float(rho), 0.13, "equal"))
    a(("sub-sample below 0.73, p", "0.07", float(p), 0.07, "equal"))

    # --- the wide query, Section 4
    wb = rows(RAW / "mice_ratio_by_tau.csv")
    for i, lit in enumerate((1.00, 1.06, 0.98, 1.07)):
        a((f"wide query, bin {i+1} median", f"{lit}",
           float(wb[i]["median"]), lit, "equal"))
    a(("wide query, systematic low", "0.76", float(wb[0]["pct16"]), 0.76, "equal"))
    a(("wide query, systematic high", "1.19", float(wb[0]["pct84"]), 1.19, "equal"))

    # --- the KiDS comparison, Sections 3 and 6
    kf = rows(OUT / "kids_fields.csv")
    b1 = [r for r in kf if r["bin"] == "1" and r["R_Mpc"] != "0.303540"]
    a(("KiDS bin 1, additive excess low", "62",
       min(float(r["add_over_obs"]) for r in b1), 62.0, "equal"))
    a(("KiDS bin 1, additive excess high", "202",
       max(float(r["add_over_obs"]) for r in b1), 202.0, "equal"))
    others = [r for r in kf if r["bin"] != "1" and r["R_Mpc"] != "0.303540"]
    n_above = sum(1 for b in ("2", "3", "4")
                  if max(float(r["add_over_obs"]) for r in others
                         if r["bin"] == b)
                  > max(float(r["add_over_obs"]) for r in b1))
    a(("KiDS bins exceeding bin 1", "one", float(n_above), 1.0, "equal"))
    a(("KiDS, all four bins at those radii", "214",
       max(float(r["add_over_obs"]) for r in kf if r["R_Mpc"] != "0.303540"),
       214.0, "equal"))
    a(("KiDS, g_dyn within", "23\\%",
       100 * (max(float(r["dyn_over_obs"]) for r in b1) - 1), 23.0, "equal"))
    a(("KiDS, g_dyn whole sample within", "40\\%",
       100 * (max(float(r["dyn_over_obs"]) for r in kf
                  if r["R_Mpc"] != "0.303540") - 1), 40.0, "equal"))
    return c


# --------------------------------------------------------------- checking
def check(claims, tex):
    bad = 0
    width = max(len(c[0]) for c in claims)
    for label, literal, got, want, mode in claims:
        if mode == "below":
            ok = got < float(literal.replace("\\times10^{", "e")
                             .replace("}", "").replace("^{", "e"))
            note = f"{got:.2e} < {literal}"
        elif mode == "round":
            ok = round(got) == round(want)
            note = f"{got:.3g} rounds to {round(got)}"
        else:
            # the manuscript quotes a rounded value; it must round to the same
            m = re.match(r"^\d+\.(\d+)", literal)
            decimals = len(m.group(1)) if m else 0
            ok = abs(round(got, decimals) - want) < 10 ** (-decimals) / 2 + 1e-12
            note = f"{got:.6g} -> {round(got, decimals)} vs {want}"
        # and it must actually appear in the manuscript
        present = literal in tex or literal.rstrip("0").rstrip(".") in tex
        if not present:
            ok, note = False, note + "  [NOT FOUND IN main.tex]"
        print(f"  {'ok ' if ok else 'FAIL'}  {label:<{width}}  {note}")
        bad += not ok
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true",
                    help="show each claim and the file backing it")
    args = ap.parse_args()

    tex = TEX.read_text(encoding="utf-8")
    # compare against the manuscript as a reader sees it: accepted changes,
    # deletions gone, so a stale number inside \del{} cannot satisfy a claim
    tex = re.sub(r"\\del\{(?:[^{}]|\{[^{}]*\})*\}", "", tex)
    tex = re.sub(r"\\add\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", tex)

    claims = build_claims()
    if args.list:
        for label, literal, _, _, _ in claims:
            print(f"  {label:<48} {literal}")
        return 0

    print(f"{len(claims)} claims in main.tex, each against the file that produces it\n")
    bad = check(claims, tex)
    print()
    if bad:
        print(f"{bad} of {len(claims)} FAILED")
        return 1
    print(f"all {len(claims)} claims match the outputs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
