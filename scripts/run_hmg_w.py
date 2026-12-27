#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Measure the HMG lensing response w from the Bullet Cluster.

The acceleration of a body on a circular orbit in HMG has a space-like part,
a_N + (c/t_0) q, the gradient of the projected hhat_tt, and a time-like part,
(c/t_0) q.  The effective centripetal acceleration combines them with the
Lorentzian signature (Monjo 2023),

    g_dyn = sqrt( a_N^2 + 2 a_N (c/t_0) q ) ,

and it is the field that both rotation curves and weak lensing follow: the
space-like part alone overshoots the KiDS-1000 galaxy-galaxy lensing signal by
more than an order of magnitude (prediction_lensing_vs_dynamics.py).  The open
question is how strongly light responds to the excess of g_dyn over the
Newtonian part.  Writing

    g_lens = a_N + w ( g_dyn - a_N ) ,

w = 1 is gamma_PPN = 1 on the observable field, which is what the ESD -> g
conversion of a weak-lensing analysis assumes, and w = 0 is general-relativistic
lensing from the baryons alone.

Because the averaged deflection is LINEAR in w,

    gbar(b) = gbar_N(b) + w [ gbar_dyn(b) - gbar_N(b) ] ,

and because the baryons of the three core regions are measured, each aperture
determines w outright.  The baryons are taken from the IGIMF budget of Zhang et
al. (2026), whose two metallicity models bracket the answer, and from the
canonical IMF.  A Plummer sphere is fitted to each measured projected profile, so
the three-dimensional distribution needed by the nonlinear field is inherited
from the data rather than from the fit to the lensing.

Outputs
  outputs/hmg_w_measurement.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from parameters import par
from mond_lensing import G, A0, g_bar, g_bar_obs, plummer_Mp, plummer_M3d
from hmg_lensing import C_OVER_T0, R_GRAV, T0, eps_H2_0, q_projective

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"

CORES = ("south", "north", "sub")
APERTURES = tuple(par("bullet.apertures"))
W_LABELS = {0.0: "GR lensing from baryons", 1.0: "gamma_PPN = 1 on the observable field"}


def read_csv(path, cols):
    out = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(r for r in fh if not r.startswith("#")):
            out[(row["core"], float(row["r_p_kpc"]))] = tuple(float(row[c]) for c in cols)
    return out


def fit_baryon_plummer(Mp_of_rp):
    """Plummer (M, a) reproducing a measured projected mass profile."""
    rp = np.array(APERTURES)
    target = np.array([Mp_of_rp[r] for r in rp])

    def resid(p):
        M, a = np.exp(p)
        return np.log(plummer_Mp(rp, M, a) / target)

    sol = least_squares(resid, [np.log(target[-1] * 1.5), np.log(150.0)],
                        method="lm", xtol=1e-13, ftol=1e-13)
    M, a = np.exp(sol.x)
    return M, a, float(np.sqrt(np.mean(sol.fun**2)))


def g_newton_plummer(r, M, a):
    r = np.asarray(r, float)
    return G * plummer_M3d(r, M, a) / r**2


def make_q_field(s, r_vic):
    """g_dyn(r) - a_N(r), the HMG excess, as a gfunc(r, M, a)."""
    def gq(r, M, a):
        r = np.asarray(r, float)
        Menc = plummer_M3d(r, M, a)
        vN2 = G * Menc / r
        vH2 = (r / T0) ** 2
        aN = G * Menc / r**2
        rc = np.clip(r, R_GRAV, r_vic)
        vN2c = G * plummer_M3d(rc, M, a) / rc
        vH2c = (rc / T0) ** 2
        eps_s2 = eps_H2_0() + 2.0 * vN2c / (s**3 * vH2c)
        x2 = 2.0 * vN2 / (eps_s2 * vH2)
        q = q_projective(np.abs(x2 - 1.0) / (x2 + 1.0))
        return np.sqrt(aN**2 + 2.0 * aN * C_OVER_T0 * q) - aN
    return gq


def main():
    gr = read_csv(RAW / "gr_lensing_masses_cha2025.csv",
                  ("M_GR_1e14Msun", "sigma_1e14Msun"))
    bary = read_csv(RAW / "baryonic_budget_zhang2026.csv",
                    ("M_gas", "sigma_gas", "M_bar_IMF", "sigma_bar_IMF",
                     "M_bar_IG_lo", "M_bar_IG_hi"))

    models = {
        "IGIMF enriched (upper)": lambda c, r: bary[(c, r)][5],
        "IGIMF constant (lower)": lambda c, r: bary[(c, r)][4],
        "canonical IMF": lambda c, r: bary[(c, r)][2],
        "X-ray gas only": lambda c, r: bary[(c, r)][0],
    }
    s_alt = par("hmg.s_bullet_alternative")
    r_wide, r_narrow = par("hmg.r_vic_wide"), par("hmg.r_vic_narrow")
    cases = [(1.0, np.inf, "s=1, no clip"),
             (s_alt, np.inf, f"s={s_alt:g}, no clip"),
             (1.0, r_wide, f"s=1, r_vic={r_wide:g} kpc"),
             (1.0, r_narrow, f"s=1, r_vic={r_narrow:g} kpc")]

    rows = []
    for core in CORES:
        print(f"\n{'=' * 78}\n{core.upper()} core\n{'=' * 78}")
        gobs = {b: g_bar_obs(gr[(core, b)][0] * 1e14, b) for b in APERTURES}
        sig = {b: g_bar_obs(gr[(core, b)][1] * 1e14, b) for b in APERTURES}

        for mname, getter in models.items():
            prof = {r: getter(core, r) * 1e14 for r in APERTURES}
            Mb, ab, rms = fit_baryon_plummer(prof)
            gN = {b: g_bar(b, Mb, ab, g_newton_plummer) for b in APERTURES}
            print(f"\n  {mname}:  Plummer M = {Mb / 1e14:.3f}e14, a = {ab:.1f} kpc"
                  f"  (profile fit rms {100 * rms:.1f}%)")
            print(f"      {'r_p':>5}{'gbar_obs/a0':>13}{'gbar_N/a0':>11}"
                  + "".join(f"{lab.split(',')[0] + lab.split(',')[1]:>22}" for _, _, lab in cases))
            for b in APERTURES:
                cells = []
                for s, rn, lab in cases:
                    gq = g_bar(b, Mb, ab, make_q_field(s, rn))
                    w = (gobs[b] - gN[b]) / gq
                    dw = sig[b] / gq
                    cells.append(f"{w:>13.3f} +-{dw:.3f}")
                    rows.append({"core": core, "baryons": mname, "case": lab,
                                 "r_p_kpc": b, "w": w, "sigma_w": dw,
                                 "gbar_obs_a0": gobs[b] / A0, "gbar_N_a0": gN[b] / A0,
                                 "gbar_excess_a0": gq / A0,
                                 "M_bar_plummer_1e14": Mb / 1e14, "a_bar_kpc": ab})
                print(f"      {b:>5.0f}{gobs[b] / A0:>13.3f}{gN[b] / A0:>11.3f}"
                      + "".join(f"{c:>22}" for c in cells))

    OUT.mkdir(exist_ok=True)
    with open(OUT / "hmg_w_measurement.csv", "w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wtr.writeheader()
        wtr.writerows(rows)

    # ---- global picture -----------------------------------------------------
    n_points = len(CORES) * len(APERTURES)
    print(f"\n{'=' * 78}\nREQUIRED w, ALL {n_points} APERTURES\n{'=' * 78}")
    print(f"{'baryons':<24}{'case':<22}{'w range':>20}{'weighted mean':>18}")
    for mname in models:
        for _, _, lab in cases:
            sel = [r for r in rows if r["baryons"] == mname and r["case"] == lab]
            w = np.array([r["w"] for r in sel])
            sw = np.array([r["sigma_w"] for r in sel])
            wbar = np.sum(w / sw**2) / np.sum(1 / sw**2)
            chi2 = np.sum(((w - wbar) / sw) ** 2)
            print(f"{mname:<24}{lab:<22}{f'[{w.min():.2f}, {w.max():.2f}]':>20}"
                  f"{f'{wbar:.3f}  (chi2/dof {chi2 / (len(w) - 1):.1f})':>18}")
    print(f"\nreference values: " + ", ".join(f"w = {k} ({v})" for k, v in W_LABELS.items()))
    print(f"\nwritten: {OUT / 'hmg_w_measurement.csv'}")

    # ---- joint fit: w universal, (s, r_vic) per core -----------------------
    print(f"\n{'=' * 78}\nJOINT FIT: w shared by the three cores, (s, r_vic) free per core"
          f"\n{'=' * 78}")
    for mname, getter in models.items():
        if mname == "X-ray gas only":
            continue                     # no usable Plummer representation, see below
        prof = {c: {r: getter(c, r) * 1e14 for r in APERTURES} for c in CORES}
        bar = {c: fit_baryon_plummer(prof[c])[:2] for c in CORES}
        gN = {(c, b): g_bar(b, *bar[c], g_newton_plummer) for c in CORES for b in APERTURES}
        gobs = {(c, b): g_bar_obs(gr[(c, b)][0] * 1e14, b) for c in CORES for b in APERTURES}
        sg = {(c, b): g_bar_obs(gr[(c, b)][1] * 1e14, b) for c in CORES for b in APERTURES}

        def resid(p):
            w = p[0]
            out = []
            for i, c in enumerate(CORES):
                s, rn = np.exp(p[1 + 2 * i]), np.exp(p[2 + 2 * i])
                gq = make_q_field(s, rn)
                for b in APERTURES:
                    pred = gN[(c, b)] + w * g_bar(b, *bar[c], gq)
                    out.append((pred - gobs[(c, b)]) / sg[(c, b)])
            out = np.array(out)
            return np.where(np.isfinite(out), out, 1e6)

        p0 = [0.5] + [np.log(1.0), np.log(800.0)] * 3
        sol = least_squares(resid, p0, method="trf",
                            bounds=([0.0] + [np.log(0.1), np.log(100.0)] * 3,
                                    [3.0] + [np.log(20.0), np.log(2e4)] * 3),
                            xtol=1e-10, ftol=1e-10)
        chi2 = float(np.sum(sol.fun**2))
        pars = " ".join(f"{c}: s={np.exp(sol.x[1 + 2 * i]):.2f} "
                        f"r_vic={np.exp(sol.x[2 + 2 * i]):.0f}kpc"
                        for i, c in enumerate(CORES))
        n_free = 1 + 2 * len(CORES)      # the response, plus (M, a) per core
        print(f"  {mname:<24} w = {sol.x[0]:.3f}   "
              f"chi2/dof = {chi2 / (n_points - n_free):.2f}")
        print(f"  {'':<24} {pars}")

    print("""
  A Plummer sphere cannot represent the rising gas-only profile except in its
  a -> inf limit, where the projected mass goes as r^2 and the implied three-
  dimensional density stays flat to absurd radii.  The gas-only rows are
  therefore indicative of the floor, not of a physical model.""")


if __name__ == "__main__":
    main()
