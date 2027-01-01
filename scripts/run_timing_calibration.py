#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""Calibrate the timing argument against a cold dark matter halo catalogue.

A simulation supplies both the inputs of Eq. (8) and its answer, so the equation
can be tested directly.  For each catalogued pair the same calculation used for
the Bullet returns an approach speed, and the catalogue also reports one; the
ratio of the two measures the bias of the argument.

Both speeds are evaluated in the same way.  The argument predicts the rate of change
of the proper separation, which carries the Hubble term as well as the peculiar
motion, and it is evaluated at each pair's own separation rather than at a fixed
radius.  Pairs closer than the halo exclusion limit R200m(1) + R200m(2) cannot
appear in a friends-of-friends catalogue and are absent by construction, not by
choice.

tau, one definition used everywhere
-----------------------------------
tau is the shortest single-turnaround orbit the pair's mass and separation
allow, divided by the age of the universe at its redshift.  Placing turnaround
at the observed separation gives that shortest orbit, since a pair observed
there cannot have turned around earlier.  The same quantity is computed for the
Bullet in run_tau_floor.py and for the exclusion limit, so the Bullet, the
limit and the bins below all lie on one scale.

Samples
-------
subvolume  z = 0.35 to 0.55, the selection redistributed as
           data/raw/mice_timing_pairs.csv; its lowest bin sets the systematic.
wide       z = 0.2 to 1.0, the wider query, redistributed as
           data/raw/mice_timing_pairs_wide.csv; it covers the redshift of the
           Bullet, which the sub-volume does not.
Both use the same cuts, so the wider query contains the sub-volume.  One CosmoHub
catalogue of the whole lightcone rebuilds both, since --catalogue keeps only the
haloes inside the sample's redshift range and above the cluster mass cut.
outside    the pairs of the wider query that are not in the sub-volume.  The two
           subsets share no pair, so this is the sample to compare it with.

Outputs
  outputs/timing_calibration_pairs.csv, outputs/timing_calibration_bins.csv,
  outputs/timing_calibration_summary.csv
  outputs/timing_calibration_wide_pairs.csv, outputs/timing_calibration_wide_bins.csv,
  outputs/timing_calibration_wide_summary.csv
  outputs/timing_calibration_outside_pairs.csv,
  outputs/timing_calibration_outside_bins.csv,
  outputs/timing_calibration_outside_summary.csv
  The summary holds the counts, the trend with tau over all pairs and over the
  lower half, the correlation with mass, and the split at the median redshift.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

import run_collision_velocity as CV
from parameters import G, KPC_OVER_KMS_TO_GYR, KPC_PER_MPC, par
from run_pair_abundance import r200m

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
RAW = ROOT / "data" / "raw"

H_MICE = par("cosmology.h_mice")
OM = par("cosmology.Omega_m_mice")
OL = 1.0 - OM
H0 = par("cosmology.H0") / KPC_PER_MPC            # (km/s)/kpc
A_BG = par("cosmology.a_background")

SEP_MAX = max(par("pair_selection.separation_bins"))      # proper Mpc
N_BINS = par("pair_selection.calibration_bins")

SAMPLES = {
    "subvolume": dict(z=tuple(par("pair_selection.calibration_subvolume_z")),
                      pairs=RAW / "mice_timing_pairs.csv", tag=""),
    "wide": dict(z=(par("pair_selection.z_min"), par("pair_selection.z_max")),
                 pairs=RAW / "mice_timing_pairs_wide.csv", tag="_wide"),
    "outside": dict(z=(par("pair_selection.z_min"), par("pair_selection.z_max")),
                    pairs=RAW / "mice_timing_pairs_wide.csv",
                    without=RAW / "mice_timing_pairs.csv", tag="_outside"),
}
PAIR_KEY = ["M1_Msun", "M2_Msun", "sep_proper_Mpc", "z_mean"]

SELECTION_HEADER = """\
# Halo pairs used to calibrate the timing argument, Eq. (8).
# Selected from the MICE Grand Challenge lightcone (Fosalba et al. 2015, MNRAS 448, 2987;
# Crocce et al. 2015, MNRAS 453, 1513), cluster haloes above 1e14 Msun/h between
# z = {z0:g} and z = {z1:g}, obtained through CosmoHub (Tallada et al. 2020; Carretero et al. 2017).
# Every approaching pair whose proper separation exceeds the halo exclusion limit
# R200m(1) + R200m(2) and is below the outermost separation bin of parameters.json.
# This is the selection, not the catalogue: MICE catalogues are distributed through
# CosmoHub only, and run_timing_calibration.py --catalogue rebuilds this file from one.
# Masses in Msun, separations in proper Mpc, speeds in km/s.
"""


def background(r_kpc):
    """The background term of Eq. (8) in the simulation's own cosmology."""
    return -(H0**2) * (OM / (2.0 * A_BG**3) - OL) * r_kpc


def hubble(z):
    return H0 * np.sqrt(OM * (1 + z) ** 3 + OL)


def age_gyr(z):
    val, _ = quad(lambda zz: 1.0 / ((1 + zz) * hubble(zz)), z, np.inf, limit=200)
    return val * KPC_OVER_KMS_TO_GYR


def tau(r_kpc, m_total, z):
    """Shortest single-turnaround orbit reaching r, over the age there."""
    g = lambda x: G * m_total / x**2                        # noqa: E731
    return CV.travel_time(r_kpc, 1.0, r_kpc, g, 0.0, background) / age_gyr(z)


def predicted_speed(r_kpc, m_total, z):
    """Speed Eq. (8) predicts at separation r, or None if no orbit fits the age."""
    g = lambda x: G * m_total / x**2                        # noqa: E731

    def elapsed(r_max):
        return (CV.travel_time(r_max, 1.0, r_max, g, 0.0, background)
                + CV.travel_time(r_max, r_kpc, r_max, g, 0.0, background))

    budget = age_gyr(z)
    # turnaround at r itself empties the return leg, so elapsed(lo) = tau * age
    lo, hi = r_kpc, 60.0 * KPC_PER_MPC
    if elapsed(lo) > budget:
        return None                     # tau > 1: too slow even turning around at r
    if elapsed(hi) < budget:
        return None
    # near tau = 1 turnaround lies within a kpc of r, so the tolerance must be far
    # finer than that or the root returns r itself and a zero speed
    r_max = brentq(lambda R: elapsed(R) - budget, lo, hi, xtol=1e-6)
    return float(CV.speed(r_kpc, r_max, g, 0.0, background))


def select_pairs(df):
    """Every approaching pair above the exclusion limit, in proper separation."""
    pos = df[["xhalo", "yhalo", "zhalo"]].to_numpy() / H_MICE     # comoving Mpc
    vel = df[["vxhalo", "vyhalo", "vzhalo"]].to_numpy()
    z = df["z_cgal"].to_numpy()
    M = 10.0 ** df["lmhalo"].to_numpy() / H_MICE                  # Msun

    tree = cKDTree(pos)
    rows = []
    for i, p in enumerate(pos):
        for j in tree.query_ball_point(p, SEP_MAX * (1.0 + z.max())):
            if j <= i:
                continue
            d_com = float(np.linalg.norm(pos[i] - pos[j]))
            if d_com == 0.0:
                continue
            zp = 0.5 * (z[i] + z[j])
            d = d_com / (1.0 + zp)                                # proper Mpc
            if d > SEP_MAX:
                continue
            a, b = (i, j) if M[i] >= M[j] else (j, i)
            floor = r200m(M[a], zp, OM, H_MICE) + r200m(M[b], zp, OM, H_MICE)
            if d < floor:
                continue
            dv = vel[j] - vel[i]
            v_rad_pec = float(np.dot(dv, (pos[j] - pos[i]) / d_com))
            v_app = -(v_rad_pec + hubble(zp) * d * KPC_PER_MPC)
            if v_app <= 0.0:
                continue
            rows.append(dict(M1_Msun=M[a], M2_Msun=M[b],
                             sep_proper_Mpc=d, z_mean=zp, floor_Mpc=floor,
                             v_measured_kms=v_app))
    return pd.DataFrame(rows)


def drop_pairs(pairs, others):
    """The pairs that are not in `others`, which must all be among them."""
    merged = pairs.merge(others[PAIR_KEY], on=PAIR_KEY, how="left", indicator=True)
    rest = merged[merged["_merge"] == "left_only"].drop(columns="_merge")
    if len(rest) != len(pairs) - len(others):
        raise SystemExit("the second selection is not contained in the first")
    return rest.reset_index(drop=True)


def median_interval(values, draws=20000, seed=20261226):
    """68 per cent interval on the median of a bin, by resampling its pairs.

    The 16th and 84th percentiles of a bin measure how far its pairs scatter;
    this measures how well the bin fixes its own centre, which is a different
    quantity and the one that says whether the calibration is biased.
    """
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    medians = np.median(np.asarray(values)[idx], axis=1)
    return tuple(np.percentile(medians, [16.0, 84.0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", choices=sorted(SAMPLES), default="subvolume",
                    help="which pairs to calibrate on (default: subvolume)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--pairs", type=Path,
                     help="the selected pairs (default: the sample's file, as shipped)")
    src.add_argument("--catalogue", type=Path,
                     help="a halo catalogue from CosmoHub, to reselect from scratch")
    ap.add_argument("--save-selection", action="store_true",
                    help="with --catalogue, also rewrite the sample's file in data/raw/")
    args = ap.parse_args()
    sample = SAMPLES[args.sample]
    if args.catalogue is not None and "without" in sample:
        ap.error("rebuild the subvolume and wide selections; this sample follows from them")
    z0, z1 = sample["z"]

    print(__doc__)
    print(f"sample: {args.sample}, z = {z0:g} to {z1:g}")
    if args.catalogue is not None:
        df = (pd.read_parquet(args.catalogue) if args.catalogue.suffix == ".parquet"
              else pd.read_csv(args.catalogue, comment="#"))
        if "unique_halo_id" in df.columns:
            # CosmoHub serves the rows in no fixed order; this makes the output independent of it
            df = df.sort_values("unique_halo_id", kind="stable").reset_index(drop=True)
        z = df["z_cgal"].to_numpy()
        print(f"{len(df):,} haloes in the catalogue, z = {z.min():.2f} to {z.max():.2f}")
        lm_min = par("pair_selection.halo_log_mass_min")
        df = df[(df["z_cgal"] >= z0) & (df["z_cgal"] <= z1)
                & (df["lmhalo"] > lm_min)].reset_index(drop=True)
        print(f"{len(df):,} haloes inside the sample's range, above 10^{lm_min:g} Msun/h")
        pairs = select_pairs(df)
        if args.save_selection:
            with open(sample["pairs"], "w", newline="", encoding="utf-8") as fh:
                fh.write(SELECTION_HEADER.format(z0=z0, z1=z1))
                pairs.to_csv(fh, index=False, lineterminator="\n")
            print(f"written: {sample['pairs']}")
    else:
        path = args.pairs or sample["pairs"]
        pairs = pd.read_csv(path, comment="#")
        print(f"pairs read from {path.name}")
        if "without" in sample:
            pairs = drop_pairs(pairs, pd.read_csv(sample["without"], comment="#"))
            print(f"pairs of {sample['without'].name} left out")

    print(f"approaching pairs above the exclusion limit: {len(pairs):,}")
    print(f"  separations {pairs.sep_proper_Mpc.min():.2f} to "
          f"{pairs.sep_proper_Mpc.max():.2f} proper Mpc")
    print(f"  mean redshifts {pairs.z_mean.min():.2f} to {pairs.z_mean.max():.2f}")

    rows, no_orbit, tau_no_orbit = [], 0, []
    for rec in pairs.itertuples():
        m_tot = rec.M1_Msun + rec.M2_Msun
        r_kpc = rec.sep_proper_Mpc * KPC_PER_MPC
        v_pred = predicted_speed(r_kpc, m_tot, rec.z_mean)
        if v_pred is None or v_pred <= 0.0:
            no_orbit += 1
            tau_no_orbit.append(tau(r_kpc, m_tot, rec.z_mean))
            continue
        rows.append({"M_total_Msun": m_tot, "mass_ratio": rec.M1_Msun / rec.M2_Msun,
                     "sep_proper_Mpc": rec.sep_proper_Mpc, "z_mean": rec.z_mean,
                     "floor_Mpc": rec.floor_Mpc,
                     "v_measured_kms": rec.v_measured_kms,
                     "v_predicted_kms": v_pred,
                     "ratio": rec.v_measured_kms / v_pred,
                     "tau": tau(r_kpc, m_tot, rec.z_mean)})

    out = pd.DataFrame(rows)
    print(f"  admitting a single-turnaround orbit within the age: {len(out):,}")
    print(f"  without one: {no_orbit}"
          + (f", all with tau above {min(tau_no_orbit):.4f}" if tau_no_orbit else ""))
    print(f"\nratio of measured to predicted, over all {len(out):,}: "
          f"median {out.ratio.median():.2f}, "
          f"16-84% {out.ratio.quantile(0.16):.2f} to {out.ratio.quantile(0.84):.2f}")
    print(f"tau spans {out.tau.min():.2f} to {out.tau.max():.2f}")

    rho, p_value = spearmanr(out.tau, out.ratio)
    print(f"Spearman coefficient of ratio against tau: {rho:.2f} at p = {p_value:.3f}")

    # ---------------------------------------------------------- equal-occupancy bins
    edges = np.quantile(out.tau, np.linspace(0.0, 1.0, N_BINS + 1))
    print(f"\n{'tau from':>10}{'tau to':>9}{'pairs':>7}{'median':>9}"
          f"{'16%':>7}{'84%':>7}{'mean z':>9}")
    bins = []
    for k in range(N_BINS):
        lo, hi = edges[k], edges[k + 1]
        sel = out[(out.tau >= lo) & (out.tau <= hi if k == N_BINS - 1 else out.tau < hi)]
        med_lo, med_hi = median_interval(sel.ratio.to_numpy())
        bins.append({"tau_from": lo, "tau_to": hi, "pairs": len(sel),
                     "median": sel.ratio.median(),
                     "median_lo": med_lo, "median_hi": med_hi,
                     "pct16": sel.ratio.quantile(0.16),
                     "pct84": sel.ratio.quantile(0.84),
                     "mean_z": sel.z_mean.mean()})
        print(f"{lo:>10.3f}{hi:>9.3f}{len(sel):>7}{sel.ratio.median():>9.2f}"
              f"{sel.ratio.quantile(0.16):>7.2f}{sel.ratio.quantile(0.84):>7.2f}"
              f"{sel.z_mean.mean():>9.3f}")

    low = bins[0]
    print(f"\nlowest bin: median {low['median']:.2f}, 16-84% {low['pct16']:.2f} to "
          f"{low['pct84']:.2f}, a systematic of {low['pct16'] / low['median'] - 1:+.0%} "
          f"and {low['pct84'] / low['median'] - 1:+.0%} about that median")
    centre = max(abs(low["median_lo"] / low["median"] - 1),
                 abs(low["median_hi"] / low["median"] - 1))
    print(f"            its median itself lies between {low['median_lo']:.3f} and "
          f"{low['median_hi']:.3f}, fixing the centre to {centre:.1%}")

    # ------------------------------------- the lower half, the mass and the redshift
    # The lower half in tau is the end nearer the Bullet; a trend there is what an
    # extrapolation to the Bullet would carry (run_tau_floor.py extends it).
    tau_half = out.tau.median()
    half = out[out.tau < tau_half]
    rho_h, p_h = spearmanr(half.tau, half.ratio)
    rho_m, p_m = spearmanr(out.M_total_Msun, out.ratio)
    print(f"\nbelow the median tau, {tau_half:.2f}: {len(half)} pairs, median "
          f"{half.ratio.median():.2f}, Spearman coefficient {rho_h:.2f} at p = {p_h:.2g}")
    print(f"Spearman coefficient of ratio against total mass: {rho_m:.2f} at p = {p_m:.2g}")
    summary = [("pairs_approaching", len(pairs)), ("pairs_with_orbit", len(out)),
               ("pairs_without_orbit", no_orbit),
               ("pairs_without_orbit_tau_min", min(tau_no_orbit) if tau_no_orbit else ""),
               ("median", out.ratio.median()),
               ("tau_min", out.tau.min()), ("tau_max", out.tau.max()),
               ("spearman_tau", rho), ("p_tau", p_value),
               ("lower_half_tau_to", tau_half), ("lower_half_pairs", len(half)),
               ("lower_half_median", half.ratio.median()),
               ("lower_half_spearman_tau", rho_h), ("lower_half_p_tau", p_h),
               ("spearman_mass", rho_m), ("p_mass", p_m),
               ("lowest_bin_lo_over_median", low["pct16"] / low["median"]),
               ("lowest_bin_hi_over_median", low["pct84"] / low["median"]),
               ("lowest_bin_centre", centre)]
    # how far the background term moves the orbit from the Keplerian crossing time
    # (pi/2) sqrt(r^3 / 2GM) of Kroeker & Carlberg (1991), over these pairs
    r_kpc_all = out.sep_proper_Mpc.to_numpy() * KPC_PER_MPC
    t_ff = ((np.pi / 2.0) * np.sqrt(r_kpc_all**3 / (2.0 * G * out.M_total_Msun.to_numpy()))
            * KPC_OVER_KMS_TO_GYR)
    t_turn = out.tau.to_numpy() * np.array([age_gyr(z) for z in out.z_mean])
    dev = 100.0 * np.abs(t_turn / t_ff - 1.0)
    print(f"orbit of Eq. (8) against the Keplerian crossing time: {np.median(dev):.1f}% "
          f"at the median, {dev.max():.1f}% at most")
    summary += [("turnaround_vs_freefall_median_pct", float(np.median(dev))),
                ("turnaround_vs_freefall_max_pct", float(dev.max()))]
    z_split = out.z_mean.median()
    print(f"split at the median redshift, {z_split:.3f}, each half in three ranges of "
          f"tau of equal occupancy:")
    for name, part in (("low_z", out[out.z_mean < z_split]),
                       ("high_z", out[out.z_mean >= z_split])):
        e = np.quantile(part.tau, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
        meds = [part.ratio[(part.tau >= e[k])
                           & ((part.tau <= e[k + 1]) if k == 2 else (part.tau < e[k + 1]))
                           ].median() for k in range(3)]
        print(f"  z = {part.z_mean.min():.2f} to {part.z_mean.max():.2f}: "
              + ", ".join(f"{m:.2f}" for m in meds))
        summary += [(f"{name}_z_from", part.z_mean.min()),
                    (f"{name}_z_to", part.z_mean.max())]
        summary += [(f"{name}_third_{k + 1}_median", m) for k, m in enumerate(meds)]
    summary.append(("z_split", z_split))

    OUT.mkdir(exist_ok=True)
    tag = sample["tag"]
    f_pairs = OUT / f"timing_calibration{tag}_pairs.csv"
    f_bins = OUT / f"timing_calibration{tag}_bins.csv"
    f_summary = OUT / f"timing_calibration{tag}_summary.csv"
    out.to_csv(f_pairs, index=False)
    with open(f_bins, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(bins[0]))
        w.writeheader()
        w.writerows(bins)
    with open(f_summary, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["quantity", "value"])
        w.writerows(summary)
    print(f"\nwritten: {f_pairs}")
    print(f"written: {f_bins}")
    print(f"written: {f_summary}")


if __name__ == "__main__":
    main()
