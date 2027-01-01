#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Drop the isolated-sphere approximation: a three-dimensional phantom-density
calculation for the Bullet Cluster.

In QUMOND the mass a general-relativistic observer infers from lensing is the
divergence of the modified field,

    rho_tot = -(1 / 4 pi G) div [ nu(|g_N|/a_0) g_N ] ,

with g_N the Newtonian field of the baryons alone, directed inwards.  The phantom part,
rho_ph = rho_tot - rho_bar, is what plays the role of dark matter.  Projecting
rho_tot along the line of sight and integrating in circular apertures gives
exactly the quantity the strong-lensing analyses report, so it is directly
comparable with M_GR_lens.

Nothing here is spherically symmetric and nothing is isolated: the three cores
lie at their measured separations and their fields add before nu is applied,
which the spherical treatment of the deflection integral (Section 3) cannot do.
No Poisson solve is needed, because g_N of a sum of Plummer spheres is analytic.

Geometry (projected separations):
    southern and northern BCGs of the main clump   200 kpc   [Cha et al. 2025]
    main clump to subclump                         720 kpc   [Clowe et al. 2006]

Interpolating functions, both evaluated with the same g_N:
    MOND   nu = 1/2 + sqrt(1/4 + a_0/g_N)                 simple
    HMG    nu = sqrt(1 + a_0^eff/g_N),  a_0^eff = 2(c/t_0) q(s),  s = 1/s_SPARC

Budgets.  The same comparison is then made under the three baryonic budgets, at the
Milgromian scale and at the mean scale each budget measures (run_a0eff.py).  The field of
the other cores enters nu as well as the sum, so it also lowers the phantom mass of a core;
the subclump is therefore computed once more alone in a uniform field equal to the one the
main clump exerts at its centre, which separates that effect from the projected mass.

Outputs
  outputs/phantom_3d.csv
  outputs/phantom_3d_budgets.csv
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from parameters import G, par
from mond_lensing import A0
from hmg_lensing import C_OVER_T0, q_projective

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

# ---------------------------------------------------------------- geometry
SEP_NS = par("bullet.separation_bcg")        # southern to northern BCG, kpc
SEP_MAIN_SUB = par("bullet.separation_now")  # main clump to subclump, kpc
BUDGET = "IGIMF enriched Z"


APERTURE = par("bullet.apertures")[-1]       # the outer lensing aperture, kpc


def read_baryons(budget=BUDGET):
    """Plummer representations of the measured baryonic profiles, from run_three_way.py."""
    with open(OUT / "three_way_comparison.csv", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["baryons"] == budget]
    return {r["core"]: (float(r["M_bar_plummer_1e14"]) * 1e14, float(r["a_bar_kpc"]))
            for r in rows}


def read_scales():
    """Mean acceleration scale of each budget over the three cores, in units of a_0."""
    with open(OUT / "a0eff.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {b: float(np.mean([float(r["a0_eff_over_a0"]) for r in rows if r["baryons"] == b]))
            for b in dict.fromkeys(r["baryons"] for r in rows)}


def read_gr_masses():
    """Measured general-relativistic lensing mass of each core at the outer aperture."""
    path = ROOT / "data" / "raw" / "gr_lensing_masses_cha2025.csv"
    with open(path, encoding="utf-8") as fh:
        rows = csv.DictReader(ln for ln in fh if not ln.startswith("#"))
        return {r["core"]: float(r["M_GR_1e14Msun"]) for r in rows
                if abs(float(r["r_p_kpc"]) - APERTURE) < 1e-9}


BARYONS = read_baryons()
CENTRES = {                      # x, y, z in kpc; z is the line of sight
    "south": (0.0, 0.0, 0.0),
    "north": (0.0, SEP_NS, 0.0),
    "sub": (SEP_MAIN_SUB, 0.5 * SEP_NS, 0.0),
}

S_SPARC = 1.0 / par("hmg.s_sparc")
A0_HMG = 2.0 * C_OVER_T0 * q_projective(
    abs(1.0 / (1.0 / S_SPARC**3) - 1.0) / (1.0 / (1.0 / S_SPARC**3) + 1.0))

# ---------------------------------------------------------------- grid
NGRID = par("numerics.grid_cells")
HALF = par("numerics.grid_half_size")   # kpc
CELL = 2.0 * HALF / NGRID


def nu_mond(gN):
    return 0.5 + np.sqrt(0.25 + A0 / np.maximum(gN, 1e-30))


def nu_hmg(gN):
    return np.sqrt(1.0 + A0_HMG / np.maximum(gN, 1e-30))


def newtonian_field(components, baryons=BARYONS, uniform=(0.0, 0.0, 0.0)):
    """Analytic g_N of a set of Plummer spheres plus a uniform field, on the grid."""
    ax = (np.arange(NGRID, dtype=np.float32) + 0.5) * CELL - HALF
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    gx, gy, gz = (np.full_like(X, u) for u in uniform)
    for name in components:
        M, a = baryons[name]
        cx, cy, cz = CENTRES[name]
        dx, dy, dz = X - cx, Y - cy, Z - cz
        r2 = dx * dx + dy * dy + dz * dz
        # g = G M r / (r^2 + a^2)^{3/2}, directed inward
        w = (-G * M / (r2 + a * a) ** 1.5).astype(np.float32)
        gx += w * dx
        gy += w * dy
        gz += w * dz
    return gx, gy, gz, ax


def field_at(point, components, baryons):
    """g_N of the given cores at one point, kpc."""
    total = np.zeros(3)
    for name in components:
        M, a = baryons[name]
        d = np.subtract(point, CENTRES[name])
        total -= G * M * d / (d @ d + a * a) ** 1.5
    return total


def total_surface_density(components, nu, baryons=BARYONS, uniform=(0.0, 0.0, 0.0)):
    """Sigma_tot(x, y) in Msun/kpc^2 from div[nu g_N], projected along z."""
    gx, gy, gz, ax = newtonian_field(components, baryons, uniform)
    gmag = np.sqrt(gx * gx + gy * gy + gz * gz)
    f = nu(gmag).astype(np.float32)
    del gmag
    # rho_tot = -div(nu g_N) / (4 pi G)   (g_N points inward, so the sign gives rho > 0)
    div = np.gradient(f * gx, CELL, axis=0)
    div += np.gradient(f * gy, CELL, axis=1)
    div += np.gradient(f * gz, CELL, axis=2)
    del gx, gy, gz, f
    rho = -div / (4.0 * np.pi * G)
    del div
    return rho.sum(axis=2) * CELL, ax        # integrate along z


def aperture_mass(sigma, ax, centre, radius):
    X, Y = np.meshgrid(ax, ax, indexing="ij")
    m = (X - centre[0]) ** 2 + (Y - centre[1]) ** 2 <= radius * radius
    return float(sigma[m].sum()) * CELL * CELL


def by_budget():
    """Change of each aperture mass when the other cores are present, under every budget."""
    print(f"change of the aperture mass within {APERTURE:.0f} kpc on adding the other cores")
    print(f"{'budget':<18}{'scale/a_0':>10}{'south':>9}{'north':>9}{'sub':>9}"
          f"{'sub, uniform field only':>26}")
    rows = []
    for budget, measured in read_scales().items():
        baryons = read_baryons(budget)
        main_clump = [c for c in baryons if c != "sub"]
        pull = field_at(CENTRES["sub"], main_clump, baryons)
        for case, scale, nu in (
                ("Milgromian scale", 1.0, nu_mond),
                ("measured scale", measured,
                 lambda g, s=measured: np.sqrt(1.0 + s * A0 / np.maximum(g, 1e-30)))):
            full, ax = total_surface_density(list(baryons), nu, baryons)
            change = {}
            for core in baryons:
                alone = aperture_mass(total_surface_density([core], nu, baryons)[0], ax,
                                      CENTRES[core], APERTURE)
                change[core] = aperture_mass(full, ax, CENTRES[core], APERTURE) / alone - 1.0
            # the loop ends on the subclump, so `alone` is its isolated aperture mass
            held = total_surface_density(["sub"], nu, baryons, tuple(pull))[0]
            held = aperture_mass(held, ax, CENTRES["sub"], APERTURE) / alone - 1.0
            print(f"{budget:<18}{scale:>10.2f}" + "".join(f"{change[c]:>+9.1%}" for c in change)
                  + f"{held:>+26.1%}", flush=True)
            rows.append({"baryons": budget, "case": case, "scale_over_a0": scale}
                        | {f"change_{c}": x for c, x in change.items()}
                        | {"uniform_field_over_a0": float(np.linalg.norm(pull)) / A0,
                           "change_sub_uniform_field": held})
    with open(OUT / "phantom_3d_budgets.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"written: {OUT / 'phantom_3d_budgets.csv'}")


def main():
    print(__doc__)
    print(f"grid {NGRID}^3, cell {CELL:.1f} kpc, box +-{HALF:.0f} kpc")
    print(f"a_0^eff(HMG, s={S_SPARC}) = {A0_HMG / A0:.3f} a_0\n")

    theories = {"MOND": nu_mond, "HMG": nu_hmg}
    rows = []
    for tname, nu in theories.items():
        # isolated: each core alone.  full: all three present, fields added before nu
        sig_full, ax = total_surface_density(list(BARYONS), nu)
        print(f"{tname}: aperture mass within {APERTURE:.0f} kpc, in 1e14 Msun")
        print(f"{'core':<7}{'isolated':>11}{'all three':>11}{'ratio':>9}"
              f"{'M_GR obs':>11}{'iso/obs':>10}{'full/obs':>10}")
        for core, obs in read_gr_masses().items():
            sig_iso, _ = total_surface_density([core], nu)
            m_iso = aperture_mass(sig_iso, ax, CENTRES[core], APERTURE) / 1e14
            m_full = aperture_mass(sig_full, ax, CENTRES[core], APERTURE) / 1e14
            print(f"{core:<7}{m_iso:>11.3f}{m_full:>11.3f}{m_full / m_iso:>9.2f}"
                  f"{obs:>11.3f}{obs / m_iso:>10.2f}{obs / m_full:>10.2f}")
            rows.append({"theory": tname, "core": core, "M_isolated_1e14": m_iso,
                         "M_all_three_1e14": m_full, "ratio": m_full / m_iso,
                         "M_GR_obs_1e14": obs, "R_isolated": obs / m_iso,
                         "R_all_three": obs / m_full})
        print()

    OUT.mkdir(exist_ok=True)
    with open(OUT / "phantom_3d.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"written: {OUT / 'phantom_3d.csv'}\n")
    by_budget()


if __name__ == "__main__":
    main()
