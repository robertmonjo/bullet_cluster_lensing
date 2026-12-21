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
    python run_pair_abundance.py --catalogue CATALOGUE.parquet
    python run_pair_abundance.py --pairs ../data/raw/mice_bullet_like_pairs.csv

CATALOGUE is a .parquet or .csv with
    xhalo, yhalo, zhalo      comoving Mpc/h
    vxhalo, vyhalo, vzhalo   peculiar velocity, km/s
    lmhalo                   log10( M / (Msun/h) )
    z_cgal                   redshift

--pairs reads an already selected pair table with the columns this script
writes, and recomputes every derived quantity from it.

Outputs
-------
    outputs/pair_abundance_pairs.csv   every selected pair, with the carried speeds
    outputs/pair_abundance_bins.csv    the speed distribution per separation bin

--out-prefix replaces the directory and the stem of both.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from parameters import G, KPC_PER_MPC, RHO_CRIT0, par

OUT = Path(__file__).resolve().parent.parent / "outputs"

DEFAULT_STEM = "pair_abundance"
PAIRS_FILE = "pair_abundance_pairs.csv"
BINS_FILE = "pair_abundance_bins.csv"


def named(prefix, default_name):
    """`default_name` under the directory of `prefix`, with its stem in place of the default one."""
    return prefix.with_name(default_name.replace(DEFAULT_STEM, prefix.name))

H0_KMS_MPC = par("cosmology.H0")
POISSON_95 = par("pair_selection.poisson_upper_95")


def hubble(z, om):
    return H0_KMS_MPC * np.sqrt(om * (1 + z) ** 3 + (1 - om))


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
    ap.add_argument("--volume", type=float, default=par("pair_selection.catalogue_volume"),
                    help="catalogue volume, (Gpc/h)^3")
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
        pairs = select_pairs(df, args)
    else:
        pairs = pd.read_csv(args.pairs, comment="#")
        need = ["M1_Msun", "M2_Msun", "sep_proper_Mpc", "z_mean",
                "v_approach_kms", "floor_Mpc"]
        missing = [c for c in need if c not in pairs.columns]
        if missing:
            raise SystemExit(f"pair table is missing columns: {missing}")

    n_all = len(pairs)
    pairs = pairs[pairs.v_approach_kms > 0].reset_index(drop=True)
    if pairs.empty:
        raise SystemExit("no approaching pairs in the selection")
    print(f"\npairs in range: {n_all}, approaching: {len(pairs)}")

    m_tot = pairs.M1_Msun + pairs.M2_Msun
    sep = pairs.sep_proper_Mpc
    v_own = pairs.v_approach_kms

    # the peculiar radial speed alone, which is the quantity Lee & Komatsu use
    v_pec = v_own + sep * hubble(pairs.z_mean, args.omega_m)

    pairs["v_carried"] = carry(v_own, m_tot, sep, args.r_quote)
    pairs["v_carried_peculiar"] = carry(v_pec, m_tot, sep, args.r_quote)
    pairs["v_carried_at_bullet_mass"] = carry(v_own, args.bullet_mtot, sep,
                                              args.r_quote)

    print(f"separations     : {sep.min():.2f} to {sep.max():.2f} proper Mpc")
    print(f"exclusion floors: {pairs.floor_Mpc.min():.2f} to "
          f"{pairs.floor_Mpc.max():.2f} proper Mpc")
    print(f"total mass      : median {np.median(m_tot):.2e}, "
          f"range {m_tot.min():.2e} to {m_tot.max():.2e} Msun\n")

    print(f"{'speed at':<46}{'median':>8}{'max':>8}{'>= quote':>10}")
    for lab, v in (("their own separation", v_own),
                   (f"{args.r_quote:g} Mpc, carried", pairs.v_carried),
                   (f"{args.r_quote:g} Mpc, carried, no Hubble term",
                    pairs.v_carried_peculiar),
                   (f"{args.r_quote:g} Mpc, carried, at the Bullet's mass",
                    pairs.v_carried_at_bullet_mass)):
        print(f"{lab:<46}{np.median(v):>8.0f}{v.max():>8.0f}"
              f"{int((v >= args.v_quote).sum()):>10}")

    fastest = pairs.v_carried.max()
    print(f"\nfastest analogue reaches {fastest / args.v_quote:.0%} of "
          f"{args.v_quote:.0f} km/s")
    if (pairs.v_carried >= args.v_quote).sum() == 0:
        print(f"none reaches it in {args.volume:g} (Gpc/h)^3: fewer than one per "
              f"{args.volume / POISSON_95:.1f} (Gpc/h)^3 at 95% confidence")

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

    out_p = named(args.out_prefix, PAIRS_FILE)
    out_b = named(args.out_prefix, BINS_FILE)
    pairs.to_csv(out_p, index=False)
    pd.DataFrame(recs).to_csv(out_b, index=False)
    print(f"\nwritten: {out_p}\nwritten: {out_b}")


if __name__ == "__main__":
    main()
