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
            ("MOND", "IGIMF constant Z", 6.66, 4.62, 4.62, 1.96),
            ("MOND", "canonical IMF", 6.66, 5.68, 5.7, 1.96),
            ("MOND", "IGIMF enriched Z", 6.66, 3.31, 3.3, 1.96),
            ("HMG", "canonical IMF", 1.63, 1.39, 1.39, 0.48),
            ("HMG", "IGIMF constant Z", 2.47, 1.71, 1.71, 0.72),
            ("HMG", "IGIMF enriched Z", 6.27, 3.11, 3.11, 1.84)):
        tag = f"Table 3, {theory} {budget}"
        a((tag + " mass", f"{m}", velo(theory, budget, "M_req_1e14"), m, "equal"))
        if quoted is not None:
            a((tag + " /disjoint", f"{quoted}",
               velo(theory, budget, "over_disjoint"), quoted, "equal"))
        a((tag + " /cosmic", f"{cosm}",
           velo(theory, budget, "over_cosmic"), cosm, "equal"))
    # Table 3 gives the MOND ratio for every budget, at two decimals
    for budget, lit in (("canonical IMF", 5.68), ("IGIMF enriched Z", 3.31)):
        a((f"Table 3, MOND {budget} /disjoint, as tabulated", f"{lit}",
           velo("MOND", budget, "over_disjoint"), lit, "equal"))
    # LCDM in Table 3: the baryonic share f_b of the total mass the timing
    # argument requires, the same under every budget
    for budget, disj in (("canonical IMF", "5.00"), ("IGIMF constant Z", "4.07"),
                         ("IGIMF enriched Z", "2.91")):
        tag = f"Table 3, LCDM {budget}"
        a((tag + " mass", "5.86", velo("LCDM", budget, "M_req_1e14"), 5.86, "equal"))
        a((tag + " /disjoint", disj, velo("LCDM", budget, "over_disjoint"),
           float(disj), "equal"))
        a((tag + " /cosmic", "1.72", velo("LCDM", budget, "over_cosmic"), 1.72, "equal"))
    a(("LCDM total mass required", "3.73\\times10^{15}",
       velo("LCDM", "canonical IMF", "M_total_req_1e14") / 10, 3.73, "equal"))
    for field, lit in (("over_cosmic_lo", "1.26"), ("over_cosmic_hi", "2.96")):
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
    for variant, ae, m, d, cz in (("held to the bound", 4.61, 1.75, 1.49, 0.51),
                                  ("subclump left out", 4.17, 1.93, 1.65, 0.57)):
        for field, lit in (("a0_eff_over_a0", ae), ("M_req_1e14", m),
                           ("over_disjoint", d), ("over_cosmic", cz)):
            a((f"subclump {variant}, {field}", f"{lit}",
               cell(sv, field, variant=variant), lit, "equal"))

    # --- the systematic carried through, Section 6
    for budget, lo_d, hi_d, lo_c, hi_c in (
            ("canonical IMF", 0.83, 3.42, 0.29, 1.18),
            ("IGIMF constant Z", 1.03, 4.20, 0.43, 1.78)):
        for field, lit in (("over_disjoint_lo", lo_d), ("over_disjoint_hi", hi_d),
                           ("over_cosmic_lo", lo_c), ("over_cosmic_hi", hi_c)):
            a((f"systematic, {budget}, {field}", f"{lit}",
               cell(OUT / "systematic_spans.csv", field,
                    theory="HMG", budget=budget), lit, "equal"))

    # --- the impact parameter, Section 6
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

    # --- tau, Section 6 and Appendix A
    a(("Bullet tau", "0.022", tau["Bullet Cluster"], 0.022, "equal"))
    # the floor over the whole grid of total mass, mass ratio and redshift
    grid = [r for r in rows(OUT / "tau_floor.csv") if r["case"] == "exclusion grid"]
    floors = [float(r["tau"]) for r in grid]
    masses = [float(r["M_total_Msun"]) for r in grid]
    ratios = [float(r["mass_ratio"]) for r in grid]
    a(("exclusion limit, low", "0.32", min(floors), 0.32, "equal"))
    a(("exclusion limit, high", "0.42", max(floors), 0.42, "equal"))
    a(("exclusion grid, lightest total mass", "10^{14}", np.log10(min(masses)), 14, "equal"))
    a(("exclusion grid, heaviest total mass", "10^{16}", np.log10(max(masses)), 16, "equal"))
    a(("exclusion grid, lowest mass ratio", "mass ratios of $1$ to $10$", min(ratios), 1, "round"))
    a(("exclusion grid, highest mass ratio", "mass ratios of $1$ to $10$", max(ratios), 10, "round"))
    a(("Bullet below the exclusion limit by", "fifteen",
       min(floors) / tau["Bullet Cluster"], 15.0, "round"))

    # --- the sub-volume calibration, Appendix A
    ss = keyed(OUT / "timing_calibration_summary.csv")
    bins = rows(OUT / "timing_calibration_bins.csv")
    for q, lit in (("pairs_approaching", "632"), ("pairs_with_orbit", "444"),
                   ("median", "1.25"), ("tau_min", "0.37"),
                   ("spearman_tau", "0.53"), ("lower_half_tau_to", "0.74"),
                   ("lower_half_median", "1.07"), ("lower_half_spearman_tau", "0.17"),
                   ("lower_half_p_tau", "0.01"), ("spearman_mass", "0.12"),
                   ("p_mass", "0.01")):
        a((f"sub-volume, {q}", lit, ss[q], float(lit), "equal"))
    # "to the limit": the longest orbit found is within 0.001 of tau = 1
    a(("sub-volume, tau_max", "the limit", ss["tau_max"], 0.999, "above"))
    a(("sub-volume, lowest bin", "1.03", float(bins[0]["median"]), 1.03, "equal"))
    a(("sub-volume, highest bin", "3.96", float(bins[-1]["median"]), 3.96, "equal"))
    # the spread of its lowest bin about its own median, carried as the systematic
    a(("sub-volume, lowest bin 16% over median", "0.73",
       ss["lowest_bin_lo_over_median"], 0.73, "equal"))
    a(("sub-volume, lowest bin 84% over median", "1.20",
       ss["lowest_bin_hi_over_median"], 1.20, "equal"))
    a(("sub-volume, centre of the lowest bin within", "5\\%",
       100 * ss["lowest_bin_centre"], 5.0, "equal"))

    # --- the wider query, Table 1, Section 6 and Appendix A
    ws = keyed(OUT / "timing_calibration_wide_summary.csv")
    wb = rows(OUT / "timing_calibration_wide_bins.csv")
    for q, lit in (("pairs_approaching", "2025"), ("pairs_with_orbit", "1304"),
                   ("pairs_without_orbit", "721"), ("median", "1.30"),
                   ("tau_min", "0.36"), ("tau_max", "1.00"),
                   ("lower_half_tau_to", "0.74"), ("lower_half_spearman_tau", "0.19"),
                   ("low_z_z_from", "0.2"), ("low_z_z_to", "0.55"),
                   ("low_z_third_1_median", "1.04"), ("low_z_third_2_median", "1.20"),
                   ("low_z_third_3_median", "2.03"), ("high_z_third_1_median", "1.08"),
                   ("high_z_third_2_median", "1.37"), ("high_z_third_3_median", "2.86"),
                   ("turnaround_vs_freefall_median_pct", "1.4"),
                   ("turnaround_vs_freefall_max_pct", "4.4")):
        a((f"wider query, {q}", lit, ws[q], float(lit), "equal"))
    # the pairs without a single-turnaround orbit all lie beyond tau = 1
    a(("wider query, no orbit only beyond", "\\tau>1",
       ws["pairs_without_orbit_tau_min"], 1.0, "above"))
    a(("wider query, lower-half p", "6\\times10^{-7}",
       ws["lower_half_p_tau"], 6e-7, "sig1"))
    for i, lit in enumerate(("1.04", "1.13", "1.18", "1.42", "1.79", "4.25")):
        a((f"wider query, bin {i + 1} median", lit,
           float(wb[i]["median"]), float(lit), "equal"))
    for k, lit in ((1, "4\\%"), (2, "14\\%"), (3, "41\\%")):
        a((f"wider query, range {k} across redshift", lit,
           100 * (ws[f"high_z_third_{k}_median"] / ws[f"low_z_third_{k}_median"] - 1),
           float(lit.split("\\")[0]), "equal"))

    # --- the pairs of the wider query outside the sub-volume, Section 7 and Appendix A
    os_ = keyed(OUT / "timing_calibration_outside_summary.csv")
    ob = rows(OUT / "timing_calibration_outside_bins.csv")
    for q, lit in (("pairs_approaching", "1393"), ("pairs_with_orbit", "860"),
                   ("median", "1.31"), ("spearman_tau", "0.56"),
                   ("lower_half_tau_to", "0.74"), ("lower_half_median", "1.10"),
                   ("lower_half_spearman_tau", "0.21"),
                   ("spearman_mass", "0.01"), ("p_mass", "0.67"),
                   ("lowest_bin_lo_over_median", "0.81"),
                   ("lowest_bin_hi_over_median", "1.23")):
        a((f"outside the sub-volume, {q}", lit, os_[q], float(lit), "equal"))
    a(("outside the sub-volume, lower-half p", "p=10^{-5}",
       os_["lower_half_p_tau"], 1e-5, "sig1"))
    a(("outside the sub-volume, lowest bin", "1.04", float(ob[0]["median"]), 1.04, "equal"))
    a(("outside the sub-volume, highest bin", "4.28", float(ob[-1]["median"]), 4.28, "equal"))
    for q in ("pairs_approaching", "pairs_with_orbit"):
        a((f"the two subsets add up to the wider query, {q}", "pairs outside it",
           ss[q] + os_[q] - ws[q], 0, "round"))
    # the margin left below the stated 5 per cent
    a(("unbiased at the lowest tau to within", "within $5\\%$ in both subsets",
       5.0 - 100 * max(abs(float(b[0]["median"]) - 1) for b in (bins, ob)), 0.0, "above"))
    a(("z of the Bullet inside the range of the other pairs", "inside the range of the other pairs",
       par("bullet.redshift") - min(float(r["z_mean"]) for r in rows(
           OUT / "timing_calibration_outside_pairs.csv")), 0.0, "above"))

    # --- the lower-half trend carried to the Bullet, Section 7
    ex = [float(r["ratio_at_bullet"]) for r in rows(OUT / "tau_extrapolation.csv")]
    a(("straight line at the Bullet, lowest", "0.48", min(ex), 0.48, "equal"))
    a(("straight line at the Bullet, highest", "0.88", max(ex), 0.88, "equal"))
    a(("straight lines fitted", "eight lines", len(ex), 8, "round"))
    # the systematic ends above the canonical threshold only "near" it: 0.73 against 0.77
    ct = OUT / "cosmic_threshold.csv"
    a(("cosmic budget reached, canonical", "0.77",
       cell(ct, "ratio_at_cosmic", budget="canonical IMF"), 0.77, "equal"))
    a(("cosmic budget reached, constant Z", "0.89",
       cell(ct, "ratio_at_cosmic", budget="IGIMF constant Z"), 0.89, "equal"))
    th_can = cell(ct, "ratio_at_cosmic", budget="canonical IMF")
    th_z = cell(ct, "ratio_at_cosmic", budget="IGIMF constant Z")
    a(("lines below the canonical threshold", "six of the eight",
       sum(x < th_can for x in ex), 6, "round"))
    a(("lines below the constant-Z threshold", "all eight",
       sum(x < th_z for x in ex), 8, "round"))
    # --- the Bullet-like pairs, Table 1 and Appendix B
    pab = keyed(OUT / "pair_abundance_summary.csv")
    for q, lit in (("z_from", "0.07"), ("z_to", "1.40"), ("volume_Gpch3", "14.65"),
                   ("pairs_approaching", "22"), ("sep_min_Mpc", "5.0"),
                   ("sep_max_Mpc", "7.7"), ("v_own_max_kms", "855"),
                   ("v_carried_median_kms", "1839"), ("v_carried_max_kms", "2235"),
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
           if r["r_vic_kpc"] in ("inf", "8000.0", "16000.0")]
    gains = [100 * (float(r["over_constant"]) - 1) for r in vic]
    a(("radial scale, lowest gain", "2", min(gains), 2.0, "equal"))
    a(("radial scale, highest gain", "4", max(gains), 4.0, "equal"))

    sp = OUT / "systematic_spans.csv"
    a(("systematic carried, low", "0.73",
       cell(sp, "ratio_lo", theory="HMG", budget="canonical IMF"), 0.73, "equal"))
    a(("systematic carried, high", "1.20",
       cell(sp, "ratio_hi", theory="HMG", budget="canonical IMF"), 1.20, "equal"))
    a(("systematic, canonical above the cosmic mass by", "18\\%",
       100 * (cell(sp, "over_cosmic_hi", theory="HMG", budget="canonical IMF") - 1),
       18.0, "equal"))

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
    a(("KiDS bin 1, additive excess low", "29",
       min(float(r["add_over_obs"]) for r in b1), 29.0, "equal"))
    a(("KiDS bin 1, additive excess high", "166",
       max(float(r["add_over_obs"]) for r in b1), 166.0, "equal"))
    others = [r for r in kf if r["bin"] != "1"]
    n_above = sum(1 for b in ("2", "3", "4")
                  if max(float(r["add_over_obs"]) for r in others
                         if r["bin"] == b)
                  > max(float(r["add_over_obs"]) for r in b1))
    a(("KiDS bins exceeding bin 1", "one", float(n_above), 1.0, "equal"))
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
