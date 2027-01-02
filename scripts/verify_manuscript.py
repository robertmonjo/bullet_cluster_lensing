#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""Check the numbers written in main.tex against the tables the scripts produce.

verify_results.py answers a different question: it reruns the pipeline and checks
that the CSVs come back identical.  That proves the computation is reproducible.
It cannot see the manuscript at all, so a figure quoted in the prose that no
script ever printed, or one transcribed from the wrong column, passes it
untouched.

This script closes that gap from the other side.  Each claim below names a
sentence of the manuscript, the file and field that back it, and a tolerance.
A claim whose value is not in any output file has no entry here and cannot get
one: if a number belongs in the prose, a script has to print it first.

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

import numpy as np

from parameters import par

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

    # --- Section 3, the quadrature
    a(("quadrature, Milgromian", "10^{-15}",
       worst(OUT / "numerics_convergence.csv", "relative_error",
             field="Milgromian, Eq. (1)"), None, "below"))
    a(("quadrature, HMG", "2\\times10^{-7}",
       worst(OUT / "numerics_convergence.csv", "relative_error",
             field="HMG, Eq. (4)"), None, "below"))

    # --- Table 2, the acceleration scale
    for core, lit in (("south", 4.22), ("north", 4.12), ("sub", 6.49)):
        a((f"Table 2, canonical {core}", f"{lit}",
           cell(OUT / "a0eff.csv", "a0_eff_over_a0",
                baryons="canonical IMF", core=core), lit, "equal"))
    for core, lit in (("south", 2.70), ("north", 3.03), ("sub", 4.06)):
        a((f"Table 2, constant-Z {core}", f"{lit}",
           cell(OUT / "a0eff.csv", "a0_eff_over_a0",
                baryons="IGIMF constant Z", core=core), lit, "equal"))
    for core, lit in (("south", 0.61), ("north", 1.53), ("sub", 1.61)):
        a((f"Table 2, enriched {core}", f"{lit}",
           cell(OUT / "a0eff.csv", "a0_eff_over_a0",
                baryons="IGIMF enriched Z", core=core), lit, "equal"))

    # --- the same with all four apertures, Section 5
    four = {(r["baryons"], r["core"]): float(r["a0_eff_four_apertures"])
            for r in rows(OUT / "a0eff.csv")}
    for budget, lits in (("canonical IMF", ("3.0", "2.8", "3.1")),
                         ("IGIMF enriched Z", ("0.67", "1.01", "0.92"))):
        for core, lit in zip(("south", "north", "sub"), lits):
            a((f"four apertures, {budget}, {core}", lit, four[(budget, core)],
               float(lit), "equal"))
    spread = [v for (budget, _), v in four.items() if budget == "IGIMF enriched Z"]
    a(("four apertures, spread of the enriched budget", "0.34",
       max(spread) - min(spread), 0.34, "equal"))

    # --- Sections 6 and 7, the vicinity radius each measured scale implies
    solved = [float(r["r_vic_kpc"]) for r in rows(OUT / "predict_s.csv")
              if r["has_solution"] == "1"]
    a(("vicinity radius, low", "362", min(solved), 362.0, "equal"))
    a(("vicinity radius, high", "1316", max(solved), 1316.0, "equal"))
    a(("combinations with a solution", "eight", float(len(solved)), 8.0, "equal"))

    # --- Table 3, the required mass
    # `quoted` is the rounding the prose uses, or None where the prose gives a
    # range instead of this entry; the entry is then only in Table 3.
    for theory, budget, m, disj, quoted, cosm in (
            ("MOND", "IGIMF constant Z", "6.04", "4.19", "4.19", "1.77"),
            ("MOND", "canonical IMF", "6.04", "5.15", "5.1", "1.77"),
            ("MOND", "IGIMF enriched Z", "6.04", "3.00", "3.0", "1.77"),
            ("HMG", "canonical IMF", "1.45", "1.24", "1.24", "0.43"),
            ("HMG", "IGIMF constant Z", "2.20", "1.53", "1.53", "0.65"),
            ("HMG", "IGIMF enriched Z", "5.62", "2.79", "2.79", "1.65")):
        tag = f"Table 3, {theory} {budget}"
        a((tag + " mass", m, velo(theory, budget, "M_req_1e14"), float(m), "equal"))
        if quoted is not None:
            a((tag + " /disjoint", quoted,
               velo(theory, budget, "over_disjoint"), float(quoted), "equal"))
        a((tag + " /cosmic", cosm,
           velo(theory, budget, "over_cosmic"), float(cosm), "equal"))
    # Table 3 gives the MOND ratio for every budget, at two decimals
    for budget, lit in (("canonical IMF", "5.15"), ("IGIMF enriched Z", "3.00")):
        a((f"Table 3, MOND {budget} /disjoint, as tabulated", lit,
           velo("MOND", budget, "over_disjoint"), float(lit), "equal"))
    # the abstract quotes the two required masses at one decimal
    for budget, lit in (("canonical IMF", "$1.5$ and $2.2"), ("IGIMF constant Z", "2.2\\times10^{14}")):
        want = float(re.search(r"\d+\.\d+", lit).group())
        a((f"abstract, HMG {budget} mass", lit,
           round(velo("HMG", budget, "M_req_1e14"), 1), want, "near"))
    # LCDM in Table 3: the baryonic share f_b of the total mass the timing
    # argument requires, the same under every budget
    for budget, disj in (("canonical IMF", "4.87"), ("IGIMF constant Z", "3.97"),
                         ("IGIMF enriched Z", "2.84")):
        tag = f"Table 3, LCDM {budget}"
        a((tag + " mass", "5.71", velo("LCDM", budget, "M_req_1e14"), 5.71, "equal"))
        a((tag + " /disjoint", disj, velo("LCDM", budget, "over_disjoint"),
           float(disj), "equal"))
        a((tag + " /cosmic", "1.68", velo("LCDM", budget, "over_cosmic"), 1.68, "equal"))
    a(("LCDM total mass required", "3.64\\times10^{15}",
       velo("LCDM", "canonical IMF", "M_total_req_1e14") / 10, 3.64, "equal"))
    a(("LCDM, speed its own mass returns", "2135",
       velo("LCDM", "with dark matter", "v_2500_kms"), 2135.0, "equal"))
    for field, lit in (("over_cosmic_lo", "1.40"), ("over_cosmic_hi", "3.48")):
        a((f"LCDM systematic, {field}", lit,
           cell(OUT / "systematic_spans.csv", field, theory="LCDM",
                budget="canonical IMF"), float(lit), "equal"))
    # the measured baryons heading each block of Table 3
    a(("Table 3 block, enriched measured baryons", "2.01\\times10^{14}",
       cell(OUT / "baryon_reference.csv", "M_disjoint_1e14", budget="IGIMF enriched Z"),
       2.01, "equal"))

    # --- the canonical subclump above the bound, Section 5
    sv = OUT / "subclump_variants.csv"
    a(("a0_eff bound at gamma_U", "5.48",
       cell(sv, "a0_eff_bound_over_a0", variant="held to the bound"), 5.48, "equal"))
    for variant, ae, m, d, cz in (("held to the bound", 4.61, 1.56, 1.33, 0.46),
                                  ("subclump left out", 4.17, 1.72, 1.47, 0.51)):
        for field, lit in (("a0_eff_over_a0", ae), ("M_req_1e14", m),
                           ("over_disjoint", d), ("over_cosmic", cz)):
            a((f"subclump {variant}, {field}", f"{lit}",
               cell(sv, field, variant=variant), lit, "equal"))
    for budget, m, cz in (("canonical IMF", 1.88, 0.55), ("IGIMF constant Z", 2.71, 0.80),
                          ("IGIMF enriched Z", 6.80, 2.00)):
        for field, lit in (("M_req_1e14", m), ("over_cosmic", cz)):
            a((f"four subclump apertures, {budget}, {field}", f"{lit:.2f}",
               cell(sv, field, variant="four apertures for the subclump", budget=budget),
               lit, "equal"))

    # --- the systematic carried through, Section 6
    for budget, lo_d, hi_d, lo_c, hi_c in (
            ("canonical IMF", "0.92", "4.20", "0.32", "1.45"),
            ("IGIMF constant Z", "1.13", "5.16", "0.48", "2.18")):
        for field, lit in (("over_disjoint_lo", lo_d), ("over_disjoint_hi", hi_d),
                           ("over_cosmic_lo", lo_c), ("over_cosmic_hi", hi_c)):
            a((f"systematic, {budget}, {field}", lit,
               cell(OUT / "systematic_spans.csv", field,
                    theory="HMG", budget=budget), float(lit), "equal"))

    for field, lit in (("over_cosmic_lo", "1.33"), ("over_cosmic_hi", "5.46")):
        a((f"MOND systematic, {field}", lit,
           cell(OUT / "systematic_spans.csv", field, theory="MOND",
                budget="canonical IMF"), float(lit), "equal"))

    # --- the other cores in the aperture of each core, Section 5
    ph = rows(OUT / "phantom_3d_budgets.csv")
    def change(field, budget, case):
        return 100 * cell(OUT / "phantom_3d_budgets.csv", field, baryons=budget, case=case)
    a(("subclump with the other cores, enriched", "$1\\%$",
       change("change_sub", "IGIMF enriched Z", "Milgromian scale"), 1.0, "round"))
    a(("subclump with the other cores, canonical", "$10\\%$",
       change("change_sub", "canonical IMF", "measured scale"), 10.0, "round"))
    a(("subclump in the uniform field of the main clump", "$31\\%$",
       -change("change_sub_uniform_field", "IGIMF enriched Z", "Milgromian scale"), 31.0, "round"))
    main_clump = [100 * float(r[f"change_{c}"]) for r in ph for c in ("south", "north")]
    a(("main-clump apertures, smallest change", "$31$ to $60\\%$", min(main_clump), 31.0, "round"))
    a(("main-clump apertures, largest change", "$31$ to $60\\%$", max(main_clump), 60.0, "round"))

    # --- the response of light under the canonical IMF at the disjoint apertures, Section 4
    w1 = [float(r["w"]) for r in rows(OUT / "hmg_w_measurement.csv")
          if r["baryons"] == "canonical IMF"
          and float(r["r_p_kpc"]) in par("bullet.apertures_disjoint")]
    a(("response at single apertures, lowest", "0.81", min(w1), 0.81, "equal"))
    a(("response at single apertures, highest", "1.60", max(w1), 1.60, "equal"))
    ae = next(r for r in rows(OUT / "a0eff.csv")
              if r["baryons"] == "canonical IMF" and r["core"] == "sub")
    a(("canonical subclump, lower 1 sigma limit", "4.91",
       float(ae["a0_eff_lo"]), 4.91, "equal"))

    # --- the impact parameter, Section 6
    a(("initial impact parameter", "$256\\ \\kpc$", imp["impact_parameter_kpc"], 256.0, "round"))
    a(("initial separation", "$2800\\ \\kpc$", par("bullet.separation_initial"), 2800.0, "round"))
    a(("impact parameter, pericentre", "pericentre of $118\\ \\kpc$",
       imp["pericentre_kpc"], 118.0, "round"))
    a(("impact parameter, tangential speed", "283",
       imp["v_tangential_at_quote_kms"], 283.0, "equal"))
    a(("impact parameter, kinetic fraction", "1.0\\%",
       100 * imp["kinetic_energy_fraction_tangential"], 1.0, "equal"))
    a(("impact parameter, radial change", "0.5\\%",
       -100 * imp["resolved_orbit_change_radial"], 0.5, "equal"))
    a(("impact parameter, margin of the total change", "less than $0.1\\%$",
       0.1 - 100 * abs(imp["resolved_orbit_change"]), 0.0, "above"))
    a(("angular momentum", "7.1\\times10^{5}",
       imp["angular_momentum_kpc_kms"] / 1e5, 7.1, "equal"))

    # --- tau, Section 6 and Appendix A
    a(("Bullet tau", "0.022", tau["Bullet Cluster"], 0.022, "equal"))
    # the floor over the whole grid of total mass, mass ratio and redshift
    grid = [r for r in rows(OUT / "tau_floor.csv") if r["case"] == "exclusion grid"]
    floors = [float(r["tau"]) for r in grid]
    masses = [float(r["M_total_Msun"]) for r in grid]
    ratios = [float(r["mass_ratio"]) for r in grid]
    a(("exclusion limit, low", "0.30", min(floors), 0.30, "equal"))
    a(("exclusion limit, high", "0.40", max(floors), 0.40, "equal"))
    a(("exclusion grid, lightest total mass", "10^{14}", np.log10(min(masses)), 14, "equal"))
    a(("exclusion grid, heaviest total mass", "10^{16}", np.log10(max(masses)), 16, "equal"))
    a(("exclusion grid, lowest mass ratio", "mass ratios of $1$ to $10$", min(ratios), 1, "round"))
    a(("exclusion grid, highest mass ratio", "mass ratios of $1$ to $10$", max(ratios), 10, "round"))
    a(("Bullet below the exclusion limit by", "fourteen",
       min(floors) / tau["Bullet Cluster"], 14.0, "round"))

    # --- the calibration over the sub-volume, the wider query and the pairs of the
    # wider query outside the sub-volume, Table 1, Sections 6 and 7 and Appendix A
    ss, ws, os_ = (keyed(OUT / f"timing_calibration{t}_summary.csv")
                   for t in ("", "_wide", "_outside"))
    bins, wb, ob = (rows(OUT / f"timing_calibration{t}_bins.csv")
                    for t in ("", "_wide", "_outside"))
    for name, table, quoted in (
            ("sub-volume", ss,
             (("pairs_approaching", "632"), ("pairs_with_orbit", "504"),
              ("median", "1.04"), ("lower_half_tau_to", "0.78"),
              ("lower_half_median", "0.92"), ("lower_half_spearman_tau", "0.08"),
              ("lower_half_p_tau", "0.23"), ("spearman_mass", "0.09"),
              ("p_mass", "0.05"))),
            ("wider query", ws,
             (("pairs_approaching", "2025"), ("pairs_with_orbit", "1569"),
              ("pairs_without_orbit", "456"), ("median", "1.04"),
              ("tau_min", "0.36"), ("tau_max", "1.25"),
              ("lower_half_tau_to", "0.80"), ("lower_half_spearman_tau", "0.08"),
              ("lower_half_p_tau", "0.03"), ("low_z_z_from", "0.2"),
              ("low_z_z_to", "0.58"), ("low_z_third_1_median", "0.92"),
              ("low_z_third_2_median", "1.03"), ("low_z_third_3_median", "1.55"),
              ("high_z_third_1_median", "0.93"), ("high_z_third_2_median", "0.98"),
              ("high_z_third_3_median", "1.75"))),
            ("outside the sub-volume", os_,
             (("pairs_approaching", "1393"), ("pairs_with_orbit", "1065"),
              ("median", "1.04"), ("lower_half_tau_to", "0.80"),
              ("lower_half_median", "0.94"), ("lower_half_spearman_tau", "0.04"),
              ("lower_half_p_tau", "0.36"), ("spearman_mass", "0.00"),
              ("p_mass", "0.87")))):
        for q, lit in quoted:
            a((f"{name}, {q}", lit, table[q], float(lit), "equal"))
    a(("wider query, lowest range against redshift, margin of the change",
       "two halves agree to within $1\\%$",
       1.0 - 100 * abs(ws["high_z_third_1_median"] / ws["low_z_third_1_median"] - 1),
       0.0, "above"))
    a(("wider query, no orbit only beyond", "\\tau>1.1",
       ws["pairs_without_orbit_tau_min"], 1.1, "above"))
    for i, lit in enumerate(("0.91", "0.97", "0.98", "1.02", "1.26", "3.03")):
        a((f"wider query, bin {i + 1} median", lit,
           float(wb[i]["median"]), float(lit), "equal"))
    for name, b, low, high in (("sub-volume", bins, "0.92", "3.21"),
                               ("outside the sub-volume", ob, "0.90", "2.96")):
        a((f"{name}, lowest bin", low, float(b[0]["median"]), float(low), "equal"))
        a((f"{name}, highest bin", high, float(b[-1]["median"]), float(high), "equal"))
    # the lowest bin of the sub-volume, carried as the systematic, and that of the others
    for name, b, lo, hi in (("sub-volume", bins, "0.66", "1.11"),
                            ("outside the sub-volume", ob, "0.72", "1.11")):
        a((f"{name}, lowest bin 16%", lo, float(b[0]["pct16"]), float(lo), "equal"))
        a((f"{name}, lowest bin 84%", hi, float(b[0]["pct84"]), float(hi), "equal"))
    a(("sub-volume, centre of the lowest bin within", "$4\\%$ ($1\\sigma$)",
       100 * ss["lowest_bin_centre"], 4.0, "round"))
    offsets = [100 * (1 - float(b[0]["median"])) for b in (bins, ob)]
    a(("measured below predicted at the lowest tau, least", "$8$ to $10\\%$",
       min(offsets), 8.0, "round"))
    a(("measured below predicted at the lowest tau, most", "$8$ to $10\\%$",
       max(offsets), 10.0, "round"))
    a(("trend toward short orbits, smaller p of the two subsets", "not significant",
       min(ss["lower_half_p_tau"], os_["lower_half_p_tau"]), 0.05, "above"))
    for q in ("pairs_approaching", "pairs_with_orbit"):
        a((f"the two subsets add up to the wider query, {q}", "pairs outside it",
           ss[q] + os_[q] - ws[q], 0, "round"))
    a(("z of the Bullet inside the range of the other pairs", "inside the range of the other pairs",
       par("bullet.redshift") - min(float(r["z_mean"]) for r in rows(
           OUT / "timing_calibration_outside_pairs.csv")), 0.0, "above"))

    # --- the orbit: starting redshift and growing masses, Section 6 and Appendix A
    osn = {r["variant"]: r for r in rows(OUT / "orbit_sensitivity.csv")}
    base = osn["constant mass"]
    speeds = [k for k in base if k.startswith("v_bullet_kms")]

    def moved(variant):
        return [100 * (float(osn[variant][k]) / float(base[k]) - 1) for k in speeds]

    a(("starting redshift, margin of the change", "less than $0.2\\%$",
       0.2 - max(abs(x) for v in osn if v.startswith("start") for x in moved(v)),
       0.0, "above"))
    a(("end at pericentre, margin of the change", "less than $0.5\\%$",
       0.5 - max(abs(x) for x in moved("end at pericentre")), 0.0, "above"))
    a(("present separation", "$720\\ \\kpc$", par("bullet.separation_now"), 720.0, "round"))
    a(("constant mass, lowest sixth", "0.91", float(base["range_1_median"]), 0.91, "equal"))
    for alpha, lit in (("0.5", "1.38"), ("1.5", "2.75")):
        a((f"growing mass, alpha = {alpha}, lowest sixth", lit,
           float(osn[f"growth, alpha = {alpha}"]["range_1_median"]), float(lit), "equal"))
    a(("constant mass, lower-half trend", "0.08", float(base["spearman_tau"]), 0.08, "equal"))
    a(("growing mass, lower-half trend", "0.59",
       float(osn["growth, alpha = 0.5"]["spearman_tau"]), 0.59, "equal"))
    for alpha, pick, lit in (("0.5", max, 10), ("1.5", min, 24)):
        a((f"growing mass, alpha = {alpha}, speed at the Bullet", "$10$ to $24\\%$",
           -pick(moved(f"growth, alpha = {alpha}")), lit, "round"))
    a(("Bullet below the fourth category of Kroeker and Carlberg", "$\\tau=1/8$",
       1 / 8 - tau["Bullet Cluster"], 0.0, "above"))
    a(("enriched IGIMF above the cosmic baryonic mass", "exceeds it over the whole range",
       cell(OUT / "systematic_spans.csv", "over_cosmic_lo", theory="HMG",
            budget="IGIMF enriched Z"), 1.0, "above"))

    # --- the requirements at the ratios the calibration leaves open, Section 6
    ex = [float(r["ratio_at_bullet"]) for r in rows(OUT / "tau_extrapolation.csv")]
    a(("straight line at the Bullet, lowest", "0.70", min(ex), 0.70, "equal"))
    a(("straight line at the Bullet, highest", "0.85", max(ex), 0.85, "equal"))
    a(("straight lines inside the propagated range", "within the propagated range",
       min(min(ex) - float(bins[0]["pct16"]), float(bins[0]["pct84"]) - max(ex)),
       0.0, "above"))
    a(("ways of fitting each subset", "in four ways", len(ex) / 2, 4, "round"))
    br = OUT / "requirement_by_ratio.csv"
    for budget, lit in (("canonical IMF", "0.54"), ("IGIMF constant Z", "0.82")):
        a((f"requirement at the median of the lowest bin, {budget}", lit,
           cell(br, "over_cosmic", case="lowest bin, median", theory="HMG", budget=budget),
           float(lit), "equal"))
    ct = OUT / "cosmic_threshold.csv"
    a(("cosmic budget reached, canonical", "0.75",
       cell(ct, "ratio_at_cosmic", budget="canonical IMF"), 0.75, "equal"))
    a(("cosmic budget reached, constant Z", "0.86",
       cell(ct, "ratio_at_cosmic", budget="IGIMF constant Z"), 0.86, "equal"))

    # --- the Bullet-like pairs, Table 1 and Appendix B
    pab = keyed(OUT / "pair_abundance_summary.csv")
    for q, lit in (("z_from", "0.07"), ("z_to", "1.40"), ("volume_Gpch3", "14.65"),
                   ("pairs_approaching", "22"), ("sep_min_Mpc", "5.0"),
                   ("sep_max_Mpc", "7.7"), ("v_own_max_kms", "855"),
                   ("v_carried_median_kms", "1839"), ("v_carried_max_kms", "2235"),
                   ("v_carried_total_max_kms", "2237"),
                   ("v_carried_peculiar_median_kms", "2046"),
                   ("v_carried_peculiar_max_kms", "2446"),
                   ("volume_per_system_95_Gpch3", "4.9")):
        a((f"Bullet-like pairs, {q}", lit, pab[q], float(lit), "equal"))
    a(("Bullet-like pairs reaching the reference", "None attains",
       pab["pairs_reaching_quote"], 0.0, "equal"))

    # --- the baryons counted once, Section 6
    for budget, disj, uni in (("canonical IMF", 1.17, 1.48),
                              ("IGIMF constant Z", 1.44, 1.75)):
        for field, lit in (("M_disjoint_1e14", disj), ("M_union_1e14", uni)):
            a((f"baryon reference, {budget}, {field}", f"{lit}",
               cell(OUT / "baryon_reference.csv", field, budget=budget), lit, "equal"))

    # --- holding the acceleration scale fixed along the orbit, Section 6
    vic = [r for r in rows(OUT / "vicinity_sensitivity.csv")
           if r["r_vic_kpc"] and float(r["r_vic_kpc"]) > float(r["r_max_kpc"])]
    gains = [100 * (float(r["over_constant"]) - 1) for r in vic]
    a(("radial scale, lowest gain", "1.5", min(gains), 1.5, "equal"))
    a(("radial scale, highest gain", "5.2", max(gains), 5.2, "equal"))
    near = [100 * (float(r["over_constant"]) - 1) for r in rows(OUT / "vicinity_sensitivity.csv")
            if r["r_vic_kpc"] in ("4000.0", "8000.0")]
    a(("vicinity of 4 to 8 Mpc, lowest change", "$-8$ to $+6\\%$", min(near), -8.0, "round"))
    a(("vicinity of 4 to 8 Mpc, highest change", "$-8$ to $+6\\%$", max(near), 6.0, "round"))

    # --- the KiDS comparison, Section 4 and the abstract
    kf = rows(OUT / "kids_fields.csv")
    b1 = [r for r in kf if r["bin"] == "1"]
    b1.sort(key=lambda r: float(r["R_Mpc"]))
    # Section 4, point by point at 0.30, 0.56, 1.04 and 1.92 Mpc
    for r, add, obs, exc, dyn in zip(b1, (0.38, 0.38, 0.36, 0.30),
                                     (0.013, 0.009, 0.004, 0.002),
                                     (29, 43, 83, 166), (10, 13, 7, 11)):
        R = float(r["R_Mpc"])
        a((f"KiDS bin 1 at {R:.2f} Mpc, additive", f"{add:.2f}",
           float(r["a_add_over_a0"]), add, "equal"))
        a((f"KiDS bin 1 at {R:.2f} Mpc, measured", f"{obs:.3f}",
           float(r["g_obs_over_a0"]), obs, "equal"))
        a((f"KiDS bin 1 at {R:.2f} Mpc, excess", f"{exc}",
           float(r["add_over_obs"]), float(exc), "equal"))
        a((f"KiDS bin 1 at {R:.2f} Mpc, g_dyn off by", f"{dyn}",
           100 * abs(float(r["dyn_over_obs"]) - 1), float(dyn), "equal"))
    # the full gradient d(rq)/dr at 0.3, 1.0 and 1.9 Mpc
    for r, full in zip((b1[0], b1[2], b1[3]), (0.38, 0.31, 0.12)):
        a((f"KiDS bin 1 at {float(r['R_Mpc']):.2f} Mpc, full gradient", f"{full:.2f}",
           float(r["a_full_over_a0"]), full, "equal"))
    for r, half in zip((b1[0], b1[2], b1[3]), (0.19, 0.18, 0.15)):
        a((f"KiDS bin 1 at {float(r['R_Mpc']):.2f} Mpc, half the projective term", f"{half:.2f}",
           float(r["a_half_over_a0"]), half, "equal"))
    a(("KiDS bin 1, additive excess low", "29",
       min(float(r["add_over_obs"]) for r in b1), 29.0, "equal"))
    a(("KiDS bin 1, additive excess high", "166",
       max(float(r["add_over_obs"]) for r in b1), 166.0, "equal"))
    # the space-like part exceeds the signal at every radius of every bin
    a(("KiDS, space-like part over the signal, every point",
       "more than an order of magnitude",
       min(float(r["add_over_obs"]) for r in kf), 10.0, "above"))
    # the projective term over the Newtonian one, all four bins at those radii
    a(("KiDS, projective over Newtonian, lowest", "6\\times10^2",
       min(float(r["proj_over_aN"]) for r in kf), 6e2, "sig1"))
    a(("KiDS, projective over Newtonian, highest", "4\\times10^4",
       max(float(r["proj_over_aN"]) for r in kf), 4e4, "sig1"))
    # "within" is the largest departure either way, not the largest excess
    a(("KiDS, g_dyn within", "13\\%",
       100 * max(abs(float(r["dyn_over_obs"]) - 1) for r in b1), 13.0, "equal"))
    a(("KiDS, g_dyn whole sample within", "36\\%",
       100 * max(abs(float(r["dyn_over_obs"]) - 1) for r in kf), 36.0, "equal"))
    return c


# --------------------------------------------------------------- checking
def resolve_tracked(tex, macro, keep):
    r"""Remove the tracked-change macro, matching braces so nesting is handled.

    A regex cannot: the arguments carry \ref, \citep and mathematics, which nest
    deeper than a fixed pattern allows, and a stale number left inside an
    unresolved \del would then satisfy a claim it should fail.
    """
    needle = "\\" + macro + "{"
    out, i = [], 0
    while True:
        j = tex.find(needle, i)
        if j < 0:
            out.append(tex[i:])
            return "".join(out)
        out.append(tex[i:j])
        k, depth = j + len(needle), 1
        while k < len(tex) and depth:
            depth += (tex[k] == "{") - (tex[k] == "}")
            k += 1
        if keep:
            out.append(resolve_tracked(tex[j + len(needle):k - 1], macro, keep))
        i = k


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
        elif mode == "sig1":
            # quoted to one significant figure, as m\times10^k
            ok = float(f"{got:.0e}") == want
            note = f"{got:.4g} -> {float(f'{got:.0e}'):g} vs {want:g}"
        elif mode == "near":
            ok = abs(got - want) < 1e-9
            note = f"{got:g} vs {want:g}"
        elif mode == "above":
            # a qualitative bound: the smallest value must clear it
            ok = got > want
            note = f"{got:.4g} > {want:g}"
        else:
            # the manuscript quotes a rounded value; it must round to the same
            m = re.match(r"^\d+\.(\d+)", literal)
            decimals = len(m.group(1)) if m else 0
            ok = abs(round(got, decimals) - want) < 10 ** (-decimals) / 2 + 1e-12
            note = f"{got:.6g} -> {round(got, decimals)} vs {want}"
        # and it must appear in the manuscript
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
    tex = resolve_tracked(tex, "del", keep=False)
    tex = resolve_tracked(tex, "add", keep=True)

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
