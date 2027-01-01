#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
How often does a LCDM halo catalogue assemble a pair approaching as fast as the
Bullet Cluster?

Selects Bullet-like pairs from a lightcone halo catalogue, measures the physical
approach speed at each pair's own separation, and carries that speed in to the
radius at which the bow-shock speed is quoted.  Reports the abundance bound that
follows when no pair reaches it.

The carrying is Newtonian energy conservation,

    v^2(r_in) = v^2(r_out) + 2 G M_tot (1/r_in - 1/r_out) ,

following Lee & Komatsu (2010).  No turnaround, no age of the universe and no
timing argument enter it.  Newtonian gravity is the self-consistent choice here
because the positions and velocities come from a LCDM simulation; carrying the
same pairs with a Milgromian field would mix the kinematics of one theory with
the field of another.

Pairs closer than R200m(1) + R200m(2) cannot appear in a friends-of-friends
catalogue as two haloes, which is why the selection returns nothing at the
quoting radius and why the speeds have to be carried there.

Usage
-----
    python run_pair_abundance.py --catalogue CATALOGUE.parquet [--save-selection]
    python run_pair_abundance.py --pairs ../data/raw/mice_bullet_like_pairs.csv

CATALOGUE is a .parquet or .csv with
    xhalo, yhalo, zhalo      comoving Mpc/h
    vxhalo, vyhalo, vzhalo   peculiar velocity, km/s
    lmhalo                   log10( M / (Msun/h) )
    z_cgal                   redshift

--pairs reads an already selected pair table with the columns this script
writes, and recomputes every derived quantity from it.  --save-selection, with
--catalogue, rewrites data/raw/mice_bullet_like_pairs.csv, the selection that is
redistributed.

The volume of the bound is the comoving volume of the lightcone over the
redshift range of the catalogue, one octant of the sky in MICE.

Outputs
-------
    outputs/pair_abundance_pairs.csv     every selected pair, with the carried speeds
    outputs/pair_abundance_bins.csv      the speed distribution per separation bin
    outputs/pair_abundance_summary.csv   the volume, the counts and the speeds quoted

--out-prefix replaces the directory and the stem of both.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from parameters import C_KMS, G, KPC_PER_MPC, RHO_CRIT0, par

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
SELECTION = ROOT / "data" / "raw" / "mice_bullet_like_pairs.csv"

DEFAULT_STEM = "pair_abundance"
PAIRS_FILE = "pair_abundance_pairs.csv"
BINS_FILE = "pair_abundance_bins.csv"
SUMMARY_FILE = "pair_abundance_summary.csv"
SELECTION_COLUMNS = ["M1_Msun", "M2_Msun", "mass_ratio", "sep_proper_Mpc", "z_mean",
                     "floor_Mpc", "v_rel_3d_kms", "v_rad_pec_kms", "v_approach_kms"]

SELECTION_HEADER = """\
# Bullet-like halo pairs drawn from the MICE Grand Challenge lightcone.
# Source: Fosalba et al. 2015, MNRAS 448, 2987 and Crocce et al. 2015, MNRAS 453, 1513,
# friends-of-friends haloes between z = {z0:.2f} and z = {z1:.2f} over {volume:.2f} (Gpc/h)^3,
# obtained through CosmoHub (Tallada et al. 2020; Carretero et al. 2017).
# Selection: both masses within {tol:g} dex of the Bullet Cluster components and a mass
# ratio above {ratio:g}, following pair_selection in parameters.json; every pair approaching.
# Masses in Msun; separations in proper Mpc; velocities in km/s, negative radial
# velocity meaning approach.  floor_Mpc is the halo exclusion limit, R200m(1)+R200m(2).
# Produced by run_pair_abundance.py --catalogue --save-selection over the MICECAT halo catalogue.
"""


def named(prefix, default_name):
    """`default_name` under the directory of `prefix`, with its stem in place of the default one."""
    return prefix.with_name(default_name.replace(DEFAULT_STEM, prefix.name))

H0_KMS_MPC = par("cosmology.H0")
POISSON_95 = par("pair_selection.poisson_upper_95")


def hubble(z, om):
    return H0_KMS_MPC * np.sqrt(om * (1 + z) ** 3 + (1 - om))


def lightcone_volume(z0, z1, om, sky_fraction):
    """Comoving volume of a flat lightcone between z0 and z1, (Gpc/h)^3."""
    from scipy.integrate import quad

    def distance(z):                                           # Gpc/h
        return (C_KMS / 100.0) * quad(
            lambda x: 1.0 / np.sqrt(om * (1 + x) ** 3 + 1 - om), 0.0, z)[0] / 1.0e3

    return sky_fraction * 4.0 * np.pi / 3.0 * (distance(z1) ** 3 - distance(z0) ** 3)


def r200m(M, z, om, h):
    """Radius enclosing 200 times the mean matter density, proper Mpc."""
    rho_m0 = om * RHO_CRIT0 * h ** 2
    return (3 * M / (4 * np.pi * 200 * rho_m0 * (1 + z) ** 3)) ** (1 / 3.0)


def carry(v_out, M_tot, r_out_mpc, r_in_mpc):
    """Approach speed carried from r_out to r_in by energy conservation."""
    r_out, r_in = r_out_mpc * KPC_PER_MPC, r_in_mpc * KPC_PER_MPC
    return np.sqrt(v_out ** 2 + 2.0 * G * M_tot * (1.0 / r_in - 1.0 / r_out))


def select_pairs(df, args):
    from scipy.spatial import cKDTree

    h, om = args.h, args.omega_m
    pos = df[["xhalo", "yhalo", "zhalo"]].to_numpy() / h      # comoving Mpc
    vel = df[["vxhalo", "vyhalo", "vzhalo"]].to_numpy()
    z = df["z_cgal"].to_numpy()
    M = 10.0 ** df["lmhalo"].to_numpy() / h                   # Msun

    lgm = df["lmhalo"].to_numpy()
    prim = np.where(np.abs(lgm - np.log10(args.m1 * h)) <= args.tol_dex)[0]
    sec = np.where(np.abs(lgm - np.log10(args.m2 * h)) <= args.tol_dex)[0]
    edges = [float(x) for x in args.sep_bins.split(",")]

    print(f"loaded {len(df):,} haloes, z {z.min():.2f}-{z.max():.2f}")
    print(f"primary window {len(prim)}, secondary window {len(sec)}")

    tree = cKDTree(pos[sec])
    r_query = max(edges) * (1.0 + float(z.max()))
    rows = []
    for i in prim:
        for jl in tree.query_ball_point(pos[i], r_query):
            j = sec[jl]
            if i == j:
                continue
            d_com = float(np.linalg.norm(pos[i] - pos[j]))
            if d_com == 0.0 or M[i] / M[j] < args.ratio_min:
                continue
            zp = 0.5 * (z[i] + z[j])
            d = d_com / (1.0 + zp)                             # proper Mpc
            if not (edges[0] <= d <= edges[-1]):
                continue
            dv = vel[j] - vel[i]
            v_rad_pec = float(np.dot(dv, (pos[j] - pos[i]) / d_com))
            rows.append(dict(
                M1_Msun=M[i], M2_Msun=M[j], mass_ratio=M[i] / M[j],
                sep_proper_Mpc=d, z_mean=zp,
                floor_Mpc=r200m(M[i], zp, om, h) + r200m(M[j], zp, om, h),
                v_rel_3d_kms=float(np.linalg.norm(dv)),
                v_rad_pec_kms=v_rad_pec,
                v_approach_kms=-(v_rad_pec + hubble(zp, om) * d)))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--catalogue", type=Path)
    src.add_argument("--pairs", type=Path, help="an already selected pair table")
    ap.add_argument("--out-prefix", type=Path, default=OUT / DEFAULT_STEM)
    ap.add_argument("--m1", type=float, default=par("bullet.mass_primary_lcdm"), help="primary mass, Msun")
    ap.add_argument("--m2", type=float, default=par("bullet.mass_secondary_lcdm"), help="secondary mass, Msun")
    ap.add_argument("--tol-dex", type=float, default=par("pair_selection.mass_tolerance_dex"))
    ap.add_argument("--ratio-min", type=float, default=par("pair_selection.mass_ratio_min"))
    ap.add_argument("--sep-bins", type=str, default=",".join(f"{e:g}" for e in par("pair_selection.separation_bins")),
                    help="proper Mpc bin edges")
    ap.add_argument("--r-quote", type=float,
                    default=par("bullet.separation_quote") / KPC_PER_MPC,
                    help="proper Mpc at which the observed speed is quoted")
    ap.add_argument("--v-quote", type=float, default=par("bullet.velocity_required"), help="km/s")
    ap.add_argument("--bullet-mtot", type=float,
                    default=par("bullet.mass_primary_lcdm") + par("bullet.mass_secondary_lcdm"),
                    help="total mass the pairs are rescaled to, Msun")
    ap.add_argument("--save-selection", action="store_true",
                    help="with --catalogue, also rewrite data/raw/mice_bullet_like_pairs.csv")
    ap.add_argument("--h", type=float, default=par("cosmology.h_mice"))
    ap.add_argument("--omega-m", type=float, default=par("cosmology.Omega_m_mice"),
                    help="the value of the simulation the pairs come from")
    args = ap.parse_args()

    if args.catalogue is not None:
        df = (pd.read_parquet(args.catalogue)
              if args.catalogue.suffix.lower() == ".parquet"
              else pd.read_csv(args.catalogue, comment="#"))
        need = ["xhalo", "yhalo", "zhalo", "vxhalo", "vyhalo", "vzhalo",
                "lmhalo", "z_cgal"]
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise SystemExit(f"catalogue is missing columns: {missing}")
        if "unique_halo_id" in df.columns:
            # CosmoHub serves the rows in no fixed order; this makes the output independent of it
            df = df.sort_values("unique_halo_id", kind="stable").reset_index(drop=True)
        z0, z1 = par("pair_selection.catalogue_z")
        zc = df["z_cgal"]
        print(f"{len(df):,} haloes in the catalogue, z = {zc.min():.3f} to {zc.max():.3f}")
        if zc.min() > z0 + 0.01 or zc.max() < z1 - 0.01:
            print(f"the catalogue does not cover z = {z0:g} to {z1:g}, the range of "
                  f"parameters.json on which the volume is computed")
        df = df[(zc >= z0) & (zc <= z1)].reset_index(drop=True)
        print(f"{len(df):,} haloes between z = {z0:g} and {z1:g}")
        pairs = select_pairs(df, args)
    else:
        if args.save_selection:
            raise SystemExit("--save-selection needs --catalogue")
        pairs = pd.read_csv(args.pairs, comment="#")
        need = ["M1_Msun", "M2_Msun", "sep_proper_Mpc", "z_mean", "v_rel_3d_kms",
                "v_rad_pec_kms", "v_approach_kms", "floor_Mpc"]
        missing = [c for c in need if c not in pairs.columns]
        if missing:
            raise SystemExit(f"pair table is missing columns: {missing}")

    z0, z1 = par("pair_selection.catalogue_z")
    volume = lightcone_volume(z0, z1, args.omega_m, par("cosmology.sky_fraction_mice"))
    print(f"lightcone volume between z = {z0:g} and {z1:g}: {volume:.2f} (Gpc/h)^3")

    n_all = len(pairs)
    pairs = pairs[pairs.v_approach_kms > 0].reset_index(drop=True)
    if pairs.empty:
        raise SystemExit("no approaching pairs in the selection")
    print(f"\npairs in range: {n_all}, approaching: {len(pairs)}")

    if args.save_selection:
        with open(SELECTION, "w", newline="", encoding="utf-8") as fh:
            fh.write(SELECTION_HEADER.format(z0=z0, z1=z1, volume=volume,
                                             tol=args.tol_dex, ratio=args.ratio_min))
            pairs[SELECTION_COLUMNS].to_csv(fh, index=False, lineterminator="\n")
        print(f"written: {SELECTION}")

    m_tot = pairs.M1_Msun + pairs.M2_Msun
    sep = pairs.sep_proper_Mpc
    v_own = pairs.v_approach_kms

    # the peculiar radial speed alone, which is the quantity Lee & Komatsu use
    v_pec = v_own + sep * hubble(pairs.z_mean, args.omega_m)

    pairs["v_carried"] = carry(v_own, m_tot, sep, args.r_quote)
    pairs["v_carried_peculiar"] = carry(v_pec, m_tot, sep, args.r_quote)
    pairs["v_carried_at_bullet_mass"] = carry(v_own, args.bullet_mtot, sep,
                                              args.r_quote)
    # the total speed, with the tangential velocity of the pair at its own separation
    v_tan2 = pairs.v_rel_3d_kms ** 2 - pairs.v_rad_pec_kms ** 2
    pairs["v_carried_total"] = np.sqrt(pairs.v_carried ** 2 + v_tan2)

    print(f"separations     : {sep.min():.2f} to {sep.max():.2f} proper Mpc")
    print(f"exclusion limits: {pairs.floor_Mpc.min():.2f} to "
          f"{pairs.floor_Mpc.max():.2f} proper Mpc")
    print(f"total mass      : median {np.median(m_tot):.2e}, "
          f"range {m_tot.min():.2e} to {m_tot.max():.2e} Msun\n")

    print(f"{'speed at':<46}{'median':>8}{'max':>8}{'>= quote':>10}")
    for lab, v in (("their own separation", v_own),
                   (f"{args.r_quote:g} Mpc, carried", pairs.v_carried),
                   (f"{args.r_quote:g} Mpc, carried, no Hubble term",
                    pairs.v_carried_peculiar),
                   (f"{args.r_quote:g} Mpc, carried, at the Bullet's mass",
                    pairs.v_carried_at_bullet_mass),
                   (f"{args.r_quote:g} Mpc, carried, tangential part included",
                    pairs.v_carried_total)):
        print(f"{lab:<46}{np.median(v):>8.0f}{v.max():>8.0f}"
              f"{int((v >= args.v_quote).sum()):>10}")

    fastest = pairs.v_carried.max()
    print(f"\nfastest analogue reaches {fastest / args.v_quote:.0%} of "
          f"{args.v_quote:.0f} km/s")
    reaching = int((pairs.v_carried >= args.v_quote).sum())
    if reaching == 0:
        print(f"none reaches it in {volume:.2f} (Gpc/h)^3: fewer than one per "
              f"{volume / POISSON_95:.1f} (Gpc/h)^3 at 95% confidence")

    edges = [float(x) for x in args.sep_bins.split(",")]
    recs = []
    print(f"\n{'bin (Mpc)':<12}{'pairs':>7}{'median':>9}{'16-84%':>16}{'max':>8}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = pairs[(sep >= lo) & (sep < hi)]
        if b.empty:
            print(f"{f'{lo:g}-{hi:g}':<12}{0:>7}")
            recs.append(dict(sep_lo=lo, sep_hi=hi, pairs=0))
            continue
        v = b.v_approach_kms
        print(f"{f'{lo:g}-{hi:g}':<12}{len(b):>7}{v.median():>9.0f}"
              f"{f'{v.quantile(.16):.0f}-{v.quantile(.84):.0f}':>16}{v.max():>8.0f}")
        recs.append(dict(sep_lo=lo, sep_hi=hi, pairs=len(b), median=v.median(),
                         p16=v.quantile(.16), p84=v.quantile(.84), vmax=v.max()))

    summary = [("volume_Gpch3", volume), ("z_from", z0), ("z_to", z1),
               ("pairs_in_range", n_all), ("pairs_approaching", len(pairs)),
               ("sep_min_Mpc", sep.min()), ("sep_max_Mpc", sep.max()),
               ("v_own_max_kms", v_own.max()),
               ("v_carried_median_kms", np.median(pairs.v_carried)),
               ("v_carried_max_kms", pairs.v_carried.max()),
               ("v_carried_peculiar_median_kms", np.median(pairs.v_carried_peculiar)),
               ("v_carried_peculiar_max_kms", pairs.v_carried_peculiar.max()),
               ("v_carried_total_median_kms", np.median(pairs.v_carried_total)),
               ("v_carried_total_max_kms", pairs.v_carried_total.max()),
               ("pairs_reaching_quote", reaching),
               ("volume_per_system_95_Gpch3", volume / POISSON_95)]

    out_p = named(args.out_prefix, PAIRS_FILE)
    out_b = named(args.out_prefix, BINS_FILE)
    out_s = named(args.out_prefix, SUMMARY_FILE)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out_p, index=False)
    pd.DataFrame(recs).to_csv(out_b, index=False)
    pd.DataFrame(summary, columns=["quantity", "value"]).to_csv(out_s, index=False)
    print(f"\nwritten: {out_p}\nwritten: {out_b}\nwritten: {out_s}")


if __name__ == "__main__":
    main()
