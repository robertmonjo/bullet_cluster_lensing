#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
The collision velocity, and the baryonic mass each theory needs to reach it.

The lensing apertures reach 250 kpc while the timing argument needs the mass of
the whole clump, so the data do not supply it.  Extrapolating the fitted Plummer
spheres to infinity does not supply it either: the gas profile rises as r_p^1.5,
the fitted scale radius lies beyond 500 kpc, and the asymptotic mass exceeds the
250 kpc aperture mass by factors of three to six, implying baryon fractions of
0.29 to 0.53 against a cosmic 0.157.  That is an artefact of extrapolating a
profile past its data, and it is reported here rather than used.

We therefore invert the question.  For each modified theory we compute the total
baryonic mass required to reach the observed 2900 km/s, with its acceleration
scale fixed by the lensing analysis and nothing else free, and compare it with the
cosmic baryonic mass of a system of this size; no baryon fraction is assumed.  In
LCDM the collision is driven by the dark halo, so the same timing argument under
Newtonian gravity gives the total mass required, and its baryonic share is taken
as the cosmic fraction f_b of that total.  Each requirement is then tabulated
against the baryons measured under each of the three budgets.

Timing argument (Kahn & Woltjer 1959).  A bound pair separates from zero at t = 0,
decouples from the Hubble flow, turns around at r_max and falls back:

    d^2 r / dt^2 = -g(r) + (adotdot/a) r ,
    adotdot/a = -H_0^2 [ Omega_m / (2 a^3) - Omega_Lambda ] .

Requiring t_out(0 -> r_max) + t_in(r_max -> r_now) to equal the age of the
universe at z = 0.296 fixes r_max, and the speed follows.  This is a prediction,
not a bound: the bound is what one gets by dropping the outward leg, which nearly
doubles the time available and inflates every entry.

Angular momentum.  The collision is not head-on.  With L = b v_peri for the
measured impact parameter, the radial equation gains L^2/r^3 and the speed at the
quoted separation gains a tangential part.  Both are evaluated rather than assumed
negligible; see the final block of output.

The canonical subclump.  With the saturation angle at gamma_U the scale cannot
exceed 2 (c/t_0) cos(gamma_U)/gamma_U, and the canonical subclump value lies above
that bound.  Two readings are tabulated besides the mean: every core held to the
bound, and the subclump left out.

Outputs
  outputs/collision_velocity.csv
  outputs/subclump_variants.csv
  outputs/systematic_spans.csv     the requirements at both ends of the calibration
                                   systematic
  outputs/cosmic_threshold.csv     the ratio of measured to predicted speed below
                                   which HMG needs more than the cosmic baryonic mass
  outputs/impact_parameter.csv
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from parameters import G, KPC_OVER_KMS_TO_GYR, KPC_PER_MPC, par
from mond_lensing import A0
from hmg_lensing import C_OVER_T0, q_projective
from run_hmg_w import fit_baryon_plummer, read_csv

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

# ---------------------------------------------------------------- cosmology
H0_KMS_MPC = par("cosmology.H0")
OMEGA_M, OMEGA_L = par("cosmology.Omega_m"), par("cosmology.Omega_Lambda")
H0 = H0_KMS_MPC / KPC_PER_MPC
Z_OBS = par("bullet.redshift")

R_NOW = par("bullet.separation_now")               # kpc
R_V = par("bullet.separation_quote")               # kpc
T_POST = par("bullet.time_since_pericentre")       # Gyr since pericentre
V_REQ = par("bullet.velocity_required")            # km/s
B_IMPACT = par("bullet.impact_parameter")          # kpc at pericentre

M_LCDM = par("bullet.mass_primary_lcdm") + par("bullet.mass_secondary_lcdm")   # Msun
F_B_COSMIC = par("cosmology.f_baryon_cosmic")

APERTURES = list(par("bullet.apertures"))
BUDGET_COL = {"canonical IMF": 2, "IGIMF constant Z": 4, "IGIMF enriched Z": 5}
CORES = ("south", "north", "sub")


def read_systematic():
    """Spread of the lowest tau bin of the timing calibration, about its own median.

    The calibration runs on the halo pairs redistributed with this package, so
    the systematic carried to the Bullet is recomputed from what is shipped
    rather than read from a summary of a query that is not.  The bin median is
    divided out because what the Bullet inherits is the pair-to-pair spread, not
    the offset of the sub-volume the bin is drawn from.
    """
    with open(OUT / "timing_calibration_bins.csv", encoding="utf-8") as fh:
        bins = list(csv.DictReader(fh))
    low = min(bins, key=lambda b: float(b["tau_from"]))
    median = float(low["median"])
    return float(low["pct16"]) / median, float(low["pct84"]) / median


def read_baryon_reference():
    """The measured baryons of the three cores, counted three ways.

    run_baryon_reference.py explains why the plain sum of the three published
    apertures is not a mass: the two main-clump discs share half their area.
    """
    with open(OUT / "baryon_reference.csv", encoding="utf-8") as fh:
        by_budget = {r["budget"]: r for r in csv.DictReader(fh)}
    return {key: {lab: float(by_budget[lab][key]) * 1e14 for lab in BUDGET_COL}
            for key in ("M_sum_1e14", "M_disjoint_1e14", "M_union_1e14")}


def read_a0eff():
    """a0_eff/a0 per budget and core, as measured by run_a0eff.py."""
    with open(OUT / "a0eff.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_core = {(r["baryons"], r["core"]): float(r["a0_eff_over_a0"]) for r in rows}
    budgets = dict.fromkeys(r["baryons"] for r in rows)
    return {b: tuple(by_core[(b, c)] for c in CORES) for b in budgets}


def hubble(z):
    return H0 * np.sqrt(OMEGA_M * (1 + z) ** 3 + OMEGA_L)


def age_gyr(z):
    val, _ = quad(lambda zz: 1.0 / ((1 + zz) * hubble(zz)), z, np.inf, limit=200)
    return val * KPC_OVER_KMS_TO_GYR


def a_cosmo(r_kpc, a=par("cosmology.a_background")):
    """(adotdot/a) r in (km/s)^2/kpc; positive is outward.

    The background term is evaluated at a fixed scale factor rather than along the
    orbit: it grows with r, so it is largest near turnaround, which falls near that
    epoch.  Integrating it at the pair's own redshift instead moves the required
    masses by at most ten per cent.
    """
    return -(H0**2) * (OMEGA_M / (2 * a**3) - OMEGA_L) * r_kpc


# ------------------------------------------------------------------ fields
def g_lcdm(r, M):
    return G * M / r**2


def g_mond(r, M):
    gN = G * M / r**2
    return gN / 2.0 + np.sqrt((gN / 2.0) ** 2 + gN * A0)


def g_hmg(r, M, a0_eff):
    gN = G * M / r**2
    return np.sqrt(gN**2 + gN * a0_eff)


# --------------------------------------------------------------- the orbit
def speed(r, r_max, gfunc, L=0.0, background=None):
    bg = a_cosmo if background is None else background
    r = np.atleast_1d(np.asarray(r, float))
    out = np.empty_like(r)
    for i, rr in enumerate(r):
        if rr >= r_max:
            out[i] = 0.0
            continue
        val, _ = quad(lambda x: gfunc(x) - bg(x), rr, r_max, limit=200)
        v2 = 2.0 * val + L**2 * (1.0 / r_max**2 - 1.0 / rr**2)
        out[i] = np.sqrt(max(v2, 0.0))
    return out if out.size > 1 else float(out[0])


def travel_time(r_max, r_a, r_b, gfunc, L=0.0, background=None):
    """Time between r_a and r_b on one branch, in Gyr."""
    def integrand(u):
        r = r_max * (1.0 - u * u)
        v = speed(r, r_max, gfunc, L, background)
        return 0.0 if v <= 0 else (2.0 * r_max * u) / v

    ua = np.sqrt(max(1.0 - r_a / r_max, 0.0))
    ub = np.sqrt(max(1.0 - r_b / r_max, 0.0))
    val, _ = quad(integrand, min(ua, ub), max(ua, ub), limit=200)
    return val * KPC_OVER_KMS_TO_GYR


def solve_rmax(gfunc, t_budget, L=0.0, r_floor=1.0):
    def elapsed(r_max):
        return (travel_time(r_max, r_floor, r_max, gfunc, L)
                + travel_time(r_max, R_NOW, r_max, gfunc, L))

    return brentq(lambda R: elapsed(R) - t_budget, 1.2 * R_V, 60.0 * KPC_PER_MPC, xtol=1.0)


def v_at(gfunc, t_budget, L=0.0, r_floor=1.0):
    r_max = solve_rmax(gfunc, t_budget, L, r_floor)
    return speed(R_V, r_max, gfunc, L), r_max


# ------------------------------------------------------------- the baryons
def plummer_asymptotes():
    """Asymptotic Plummer mass per core per budget. Reported as a case with no solution."""
    rows = read_csv(ROOT / "data" / "raw" / "baryonic_budget_zhang2026.csv",
                    ("M_gas", "sigma_gas", "M_bar_IMF", "sigma_bar_IMF",
                     "M_bar_IG_lo", "M_bar_IG_hi"))
    out = {}
    for label, col in BUDGET_COL.items():
        per_core = {}
        for core in ("south", "north", "sub"):
            prof = {r: rows[(core, r)][col] * 1e14 for r in APERTURES}
            M, a, _ = fit_baryon_plummer(prof)
            per_core[core] = (M, a)
        out[label] = per_core
    return out


def main():
    print(__doc__)
    t_age = age_gyr(Z_OBS)
    t_budget = t_age - T_POST
    M_COSMIC = F_B_COSMIC * M_LCDM
    print(f"age at z = {Z_OBS}: {t_age:.2f} Gyr; time available for the orbit {t_budget:.2f} Gyr")
    print(f"cosmic baryonic mass of a system of this size: "
          f"{M_COSMIC/1e14:.2f}e14 Msun (f_b = {F_B_COSMIC})\n")

    print("Why the Plummer asymptote cannot supply the total mass")
    print(f"{'budget':<20}{'M_p(250) sum':>14}{'asymptote':>11}{'ratio':>8}{'implied f_b':>13}")
    for label, per_core in plummer_asymptotes().items():
        tot = sum(per_core[c][0] for c in ("south", "north", "sub"))
        a_max = max(per_core[c][1] for c in ("south", "north", "sub"))
        rows_ = read_csv(ROOT / "data" / "raw" / "baryonic_budget_zhang2026.csv",
                         ("M_gas", "sigma_gas", "M_bar_IMF", "sigma_bar_IMF",
                          "M_bar_IG_lo", "M_bar_IG_hi"))
        ap = sum(rows_[(c, 250.0)][BUDGET_COL[label]] for c in ("south", "north", "sub"))
        print(f"{label:<20}{ap:>14.2f}{tot/1e14:>11.2f}{tot/1e14/ap:>8.1f}"
              f"{tot/M_LCDM:>13.3f}   (a up to {a_max:.0f} kpc)")
    print("  Masses in 1e14 Msun. The fitted scale radius lies beyond the data, so the")
    print("  asymptote is an extrapolation artefact, not a measurement. Hence the inversion.\n")

    def solve_Mbar(make_g, v_target=V_REQ, m_lo=5e13, m_hi=5e15):
        """Total mass for which v(2.5 Mpc) equals the observed value.

        Below some mass the pair cannot have fallen from rest to 720 kpc within
        the age of the universe at all, and no turnaround radius exists; the grid
        scan locates the bracket rather than assuming one.  The mass is baryonic
        for the modified theories and total (dark halo included) for LCDM, which
        needs the wider grid.
        """
        def miss(M):
            return v_at(make_g(M), t_budget)[0] - v_target

        grid = np.geomspace(m_lo, m_hi, 40)
        vals = []
        for M in grid:
            try:
                vals.append((M, miss(M)))
            except ValueError:
                continue
        for (Ma, fa), (Mb_, fb_) in zip(vals, vals[1:]):
            if fa * fb_ <= 0:
                return brentq(miss, Ma, Mb_, xtol=1e11)
        raise RuntimeError("no baryonic mass reaches the required velocity")

    rows = []
    print(f"Baryonic mass required for {V_REQ:.0f} km/s at 2.5 Mpc")
    ref = read_baryon_reference()
    M_SEEN, M_DISJ, M_UNION = (ref["M_sum_1e14"], ref["M_disjoint_1e14"],
                               ref["M_union_1e14"])
    print(f"{'theory / budget':<34}{'a0_eff':>9}{'M_req':>9}{'/sum':>8}"
          f"{'/disj':>7}{'/union':>8}{'f_b':>8}{'/cosmic':>9}")
    v_lcdm, rmax = v_at(lambda r: g_lcdm(r, M_LCDM), t_budget)
    print(f"{'LCDM, its own total mass':<34}{'-':>9}{M_LCDM/1e14:>9.2f}{'-':>8}"
          f"{'':>6}gives {v_lcdm:.0f} km/s ({v_lcdm/V_REQ-1:+.0%})")
    rows.append({"theory": "LCDM", "budget": "with dark matter", "a0_eff_over_a0": "",
                 "M_req_1e14": M_LCDM / 1e14, "M_total_req_1e14": M_LCDM / 1e14,
                 "f_b_req": "", "v_2500_kms": v_lcdm,
                 "over_measured": "", "over_disjoint": "", "over_union": "",
                 "over_cosmic": ""})

    # LCDM under the same timing argument: the total mass the collision needs,
    # whose baryonic share is the cosmic fraction.  Like the Milgromian one, the
    # requirement is the same under every budget; only the measured baryons it is
    # compared against change.
    M_tot = solve_Mbar(lambda M: (lambda r: g_lcdm(r, M)), m_lo=5e14, m_hi=5e16)
    Mreq = F_B_COSMIC * M_tot
    fb = Mreq / M_LCDM
    key = "IGIMF constant Z"
    print(f"{'LCDM, total mass required':<34}{'-':>9}{M_tot/1e14:>9.2f}"
          f"{'':>23}{'':>8}{M_tot/M_LCDM:>8.2f}x its own mass")
    print(f"{'LCDM, baryonic share f_b M_tot':<34}{'-':>9}{Mreq/1e14:>9.2f}"
          f"{Mreq/M_SEEN[key]:>8.2f}{Mreq/M_DISJ[key]:>7.2f}{Mreq/M_UNION[key]:>8.2f}"
          f"{fb:>8.3f}{fb/F_B_COSMIC:>8.2f}x")
    for label in BUDGET_COL:
        rows.append({"theory": "LCDM", "budget": label, "a0_eff_over_a0": "",
                     "M_req_1e14": Mreq / 1e14, "M_total_req_1e14": M_tot / 1e14,
                     "f_b_req": fb, "v_2500_kms": V_REQ,
                     "over_measured": Mreq / M_SEEN[label],
                     "over_disjoint": Mreq / M_DISJ[label],
                     "over_union": Mreq / M_UNION[label],
                     "over_cosmic": fb / F_B_COSMIC})

    # a_0 is universal, so Milgromian dynamics needs the same mass under every
    # budget; what differs is the measured baryons it is compared against, so
    # the ratio is tabulated once per budget as the manuscript quotes it.
    Mreq = solve_Mbar(lambda M: (lambda r: g_mond(r, M)))
    fb = Mreq / M_LCDM
    print(f"{'MOND (a_0 universal)':<34}{1.00:>9.2f}{Mreq/1e14:>9.2f}"
          f"{Mreq/M_SEEN[key]:>8.2f}{Mreq/M_DISJ[key]:>7.2f}{Mreq/M_UNION[key]:>8.2f}"
          f"{fb:>8.3f}{fb/F_B_COSMIC:>8.2f}x")
    for label in BUDGET_COL:
        rows.append({"theory": "MOND", "budget": label, "a0_eff_over_a0": 1.0,
                     "M_req_1e14": Mreq / 1e14, "M_total_req_1e14": Mreq / 1e14,
                     "f_b_req": fb,
                     "v_2500_kms": V_REQ,
                     "over_measured": Mreq / M_SEEN[label],
                     "over_disjoint": Mreq / M_DISJ[label],
                     "over_union": Mreq / M_UNION[label],
                     "over_cosmic": fb / F_B_COSMIC})

    a0eff = read_a0eff()
    for label in BUDGET_COL:
        ae = float(np.mean(a0eff[label]))
        Mreq = solve_Mbar(lambda M, e=ae: (lambda r: g_hmg(r, M, e * A0)))
        fb = Mreq / M_LCDM
        print(f"{'HMG, ' + label:<34}{ae:>9.2f}{Mreq/1e14:>9.2f}"
              f"{Mreq/M_SEEN[label]:>8.2f}{Mreq/M_DISJ[label]:>7.2f}"
              f"{Mreq/M_UNION[label]:>8.2f}{fb:>8.3f}{fb/F_B_COSMIC:>8.2f}x")
        rows.append({"theory": "HMG", "budget": label, "a0_eff_over_a0": ae,
                     "M_req_1e14": Mreq / 1e14, "M_total_req_1e14": Mreq / 1e14,
                     "f_b_req": fb,
                     "v_2500_kms": V_REQ,
                     "over_measured": Mreq / M_SEEN[label],
                     "over_disjoint": Mreq / M_DISJ[label],
                     "over_union": Mreq / M_UNION[label],
                     "over_cosmic": fb / F_B_COSMIC})

    # ------------------------------ the canonical subclump above the bound
    bound = 2.0 * C_OVER_T0 * float(q_projective(0.0)) / A0
    label = "canonical IMF"
    south, north, sub = a0eff[label]
    print(f"\nThe canonical subclump against the bound a0_eff <= {bound:.2f} a0")
    print(f"{'reading':<22}{'a0_eff':>8}{'M_req':>8}{'/disj':>7}{'/cosmic':>9}")
    variants = []
    for name, cores in (("held to the bound", (south, north, min(sub, bound))),
                        ("subclump left out", (south, north))):
        ae = float(np.mean(cores))
        Mreq = solve_Mbar(lambda M, e=ae: (lambda r: g_hmg(r, M, e * A0)))
        variants.append({"variant": name, "a0_eff_bound_over_a0": bound,
                         "a0_eff_over_a0": ae, "M_req_1e14": Mreq / 1e14,
                         "over_disjoint": Mreq / M_DISJ[label],
                         "over_cosmic": Mreq / M_LCDM / F_B_COSMIC})
        print(f"{name:<22}{ae:>8.2f}{Mreq / 1e14:>8.2f}{Mreq / M_DISJ[label]:>7.2f}"
              f"{Mreq / M_LCDM / F_B_COSMIC:>9.2f}")
    OUT.mkdir(exist_ok=True)
    with open(OUT / "subclump_variants.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(variants[0]))
        w.writeheader()
        w.writerows(variants)
    print(f"written: {OUT / 'subclump_variants.csv'}")

    # ---------------------------------- the systematic the calibration implies
    lo, hi = read_systematic()
    print(f"\nCarrying the calibration systematic through, "
          f"{lo - 1:+.0%} to {hi - 1:+.0%} on each speed")
    print(f"{'theory, budget':<30}{'M_req/1e14':>20}{'/M_meas':>16}{'/M_cosmic':>16}")
    spans = []
    # LCDM: total mass at each end of the systematic, its baryonic share f_b of it
    ends = [F_B_COSMIC * solve_Mbar(lambda M: (lambda r: g_lcdm(r, M)),
                                    v_target=V_REQ / f, m_lo=5e14, m_hi=5e16)
            for f in (hi, lo)]
    m_lo, m_hi = min(ends), max(ends)
    for label in BUDGET_COL:
        print(f"{'LCDM, ' + label:<30}{m_lo / 1e14:>10.2f}{m_hi / 1e14:>10.2f}"
              f"{m_lo / M_SEEN[label]:>8.2f}{m_hi / M_SEEN[label]:>8.2f}"
              f"{m_lo / M_LCDM / F_B_COSMIC:>8.2f}{m_hi / M_LCDM / F_B_COSMIC:>8.2f}")
        spans.append({"theory": "LCDM", "budget": label, "ratio_lo": lo, "ratio_hi": hi,
                      "M_req_lo_1e14": m_lo / 1e14, "M_req_hi_1e14": m_hi / 1e14,
                      "over_measured_lo": m_lo / M_SEEN[label],
                      "over_measured_hi": m_hi / M_SEEN[label],
                      "over_disjoint_lo": m_lo / M_DISJ[label],
                      "over_disjoint_hi": m_hi / M_DISJ[label],
                      "over_union_lo": m_lo / M_UNION[label],
                      "over_union_hi": m_hi / M_UNION[label],
                      "over_cosmic_lo": m_lo / M_LCDM / F_B_COSMIC,
                      "over_cosmic_hi": m_hi / M_LCDM / F_B_COSMIC})
    for label in BUDGET_COL:
        ae = float(np.mean(a0eff[label]))
        ends = [solve_Mbar(lambda M, e=ae: (lambda r: g_hmg(r, M, e * A0)),
                           v_target=V_REQ / f) for f in (hi, lo)]
        m_lo, m_hi = min(ends), max(ends)
        print(f"{'HMG, ' + label:<30}{m_lo / 1e14:>10.2f}{m_hi / 1e14:>10.2f}"
              f"{m_lo / M_SEEN[label]:>8.2f}{m_hi / M_SEEN[label]:>8.2f}"
              f"{m_lo / M_LCDM / F_B_COSMIC:>8.2f}{m_hi / M_LCDM / F_B_COSMIC:>8.2f}")
        spans.append({"theory": "HMG", "budget": label, "ratio_lo": lo, "ratio_hi": hi,
                      "M_req_lo_1e14": m_lo / 1e14, "M_req_hi_1e14": m_hi / 1e14,
                      "over_measured_lo": m_lo / M_SEEN[label],
                      "over_measured_hi": m_hi / M_SEEN[label],
                      "over_disjoint_lo": m_lo / M_DISJ[label],
                      "over_disjoint_hi": m_hi / M_DISJ[label],
                      "over_union_lo": m_lo / M_UNION[label],
                      "over_union_hi": m_hi / M_UNION[label],
                      "over_cosmic_lo": m_lo / M_LCDM / F_B_COSMIC,
                      "over_cosmic_hi": m_hi / M_LCDM / F_B_COSMIC})

    OUT.mkdir(exist_ok=True)
    with open(OUT / "systematic_spans.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(spans[0]))
        w.writeheader()
        w.writerows(spans)
    print(f"written: {OUT / 'systematic_spans.csv'}")

    # ------------------- the ratio at which the requirement reaches the cosmic budget
    # The speed the isolated orbit must reach is V_REQ / ratio, so a ratio below one
    # at the Bullet raises every requirement.  This is the ratio below which the
    # hyperconical requirement exceeds the cosmic baryonic mass of the system.
    print("\nRatio of measured to predicted speed at which HMG needs the cosmic "
          "baryonic mass")
    thresholds = []
    for label in ("canonical IMF", "IGIMF constant Z"):
        ae = float(np.mean(a0eff[label]))

        def excess(f, e=ae):
            m = solve_Mbar(lambda M: (lambda r: g_hmg(r, M, e * A0)),
                           v_target=V_REQ / f)
            return m / M_COSMIC - 1.0

        f_c = brentq(excess, 0.6, 1.2, xtol=1e-4)
        print(f"  {label:<20} {f_c:.3f}")
        thresholds.append({"theory": "HMG", "budget": label, "ratio_at_cosmic": f_c})
    with open(OUT / "cosmic_threshold.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(thresholds[0]))
        w.writeheader()
        w.writerows(thresholds)
    print(f"written: {OUT / 'cosmic_threshold.csv'}")

    # ------------------------------------------------ the impact parameter
    print("\nEffect of the impact parameter")
    ae = float(np.mean(a0eff["IGIMF constant Z"]))
    Mb = solve_Mbar(lambda M, e=ae: (lambda r: g_hmg(r, M, e * A0)))
    gf = lambda r: g_hmg(r, Mb, ae * A0)
    v0, rmax0 = v_at(gf, t_budget)
    L = B_IMPACT * speed(B_IMPACT, rmax0, gf)
    v1, _ = v_at(gf, t_budget, L=L, r_floor=B_IMPACT)
    v_tan = L / R_V
    print(f"  b = {B_IMPACT:.0f} kpc gives L = {L:.3g} kpc km/s, hence a tangential "
          f"{v_tan:.0f} km/s")
    print(f"  at 2.5 Mpc against a total {v0:.0f} km/s: {(v_tan/v0)**2:.1%} of the "
          f"kinetic energy.")
    v_rad = np.sqrt(V_REQ**2 - v_tan**2)
    print(f"  The radial speed the timing argument must supply is therefore "
          f"{v_rad:.0f} km/s ({v_rad/V_REQ-1:+.1%}).")
    # speed() integrates the radial equation, so v1 is the radial component
    # alone; the quantity to compare against the head-on v0 is the total speed.
    v1_tot = float(np.hypot(v1, v_tan))
    print(f"  Re-solving the orbit at fixed mass and available time with that angular "
          f"momentum gives a radial {v1:.0f} km/s, and with the tangential part a "
          f"total {v1_tot:.0f} km/s against {v0:.0f} ({v1_tot/v0-1:+.1%}).")
    print("  Smaller than the spread between baryonic budgets, and neglected below.")

    OUT.mkdir(exist_ok=True)
    with open(OUT / "collision_velocity.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten: {OUT / 'collision_velocity.csv'}")

    impact = [{"quantity": "impact_parameter_kpc", "value": B_IMPACT},
              {"quantity": "v_pericentre_kms", "value": L / B_IMPACT},
              {"quantity": "angular_momentum_kpc_kms", "value": L},
              {"quantity": "v_tangential_at_quote_kms", "value": v_tan},
              {"quantity": "v_radial_resolved_kms", "value": v1},
              {"quantity": "v_total_resolved_kms", "value": v1_tot},
              {"quantity": "kinetic_energy_fraction_tangential", "value": (v_tan / v0) ** 2},
              {"quantity": "radial_requirement_change", "value": v_rad / V_REQ - 1.0},
              {"quantity": "resolved_orbit_change_radial", "value": v1 / v0 - 1.0},
              {"quantity": "resolved_orbit_change", "value": v1_tot / v0 - 1.0}]
    with open(OUT / "impact_parameter.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["quantity", "value"])
        w.writeheader()
        w.writerows(impact)
    print(f"written: {OUT / 'impact_parameter.csv'}")


if __name__ == "__main__":
    main()
