#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
HMG (Hyperconical Modified Gravity) acceleration for a Plummer sphere, in the
form needed by the Bullet Cluster strong-lensing pipeline.

Model (Monjo 2023, CQG 40, 235002; Monjo 2025, ApJ 982, 70), with the
vicinity radius of Monjo et al. (2025, ApJ 981, 195):

    v_N^2   = G M(<r) / r                 g_N = G M(<r) / r^2
    v_H^2   = (r / t_0)^2                 t_0 = 14.11 kpc/(km/s)
    eps_s^2 = 1/6 + 2 v_N^2 / (s^3 v_H^2)        [ = 1/6 + rho_enc/(s^3 rho_vac) ]
    x^2     = 2 v_N^2 / (eps_s^2 v_H^2)   ( = 1 / xi_s^2 )
    delta   = |x^2 - 1| / (x^2 + 1)
    sin^2 gamma_s = sin^2(pi/3) + (1 - sin^2(pi/3)) delta
    g_HMG   = sqrt( g_N^2 + 2 g_N (c/t_0) cos(gamma_s)/gamma_s )

`s` is the vicinity amplitude and `r_vic` the vicinity radius: eps_s is
frozen outside [r_grav, r_vic], i.e. evaluated at clip(r, r_grav, r_vic), while
v_N, v_H and g_N stay local, so what the clip freezes is eps_s and not xi_s.
eps_s decreases monotonically with r for a bounded
mass, so clipping the radius is equivalent to the max/min clipping used in the
X-COP code, but is grid-independent.  r_vic -> inf recovers the pure `s` model.

CAVEAT ON THE LENSING LAW.  Using this g in Eq. (1) of Zhang et al. (2026),
Delta n = int 2 g / c^2 dl, assumes PPN gamma = 1 for the *whole* HMG field.
`hmg_deflection_derivation.py` shows that the published metric does not settle
that.  Solar-System timing fixes gamma = 1 in the mass sector, while the
projective response gamma_e stays open, and the deflection carries it as
w = (1 + gamma_e)/2: gamma_e = -1 gives w = 0, light following the baryons
alone; gamma_e = 0 gives w = 1/2, which is what the Gauss-Bonnet curvature of
the optical metric returns; gamma_e = +1 gives w = 1.  That gradient is the
space-like part of the acceleration alone.  The field used here is the
effective acceleration g_dyn, which adds the time-like part, and its response
is measured rather than assumed (run_hmg_w.py).  `deflection` selects which reading is applied.
"""

from __future__ import annotations

import numpy as np

from parameters import C_KMS, G, par
from mond_lensing import A0, plummer_M3d

T0 = par("hmg.t0")                      # kpc / (km/s)   ( = 13.797 Gyr )
SIN2_GU = np.sin(np.pi / 3) ** 2        # cosmological domain angle, = 3/4
SIN2_GCEN = 1.0                         # central limit, gamma = pi/2
GAMMA_MIN = par("hmg.gamma_min_over_pi") * np.pi   # saturation angle of the interpolation


def eps_H2_0(gamma_min=GAMMA_MIN):
    """The additive coefficient of xi_s^2: sin^2(gamma_min)/sin^2(gamma_U) - 5/6."""
    return np.sin(gamma_min) ** 2 / SIN2_GU - 5.0 / 6.0
R_GRAV = par("hmg.r_grav")  # inner clip of the vicinity, kpc
C_OVER_T0 = C_KMS / T0      # (km/s)^2 / kpc


def q_projective(delta, gamma_min=GAMMA_MIN):
    """cos(gamma_s)/gamma_s, the projective factor of the HMG extra term."""
    sin2_min = np.sin(gamma_min) ** 2
    s2 = sin2_min + (SIN2_GCEN - sin2_min) * np.clip(delta, 0.0, 1.0)
    gam = np.arcsin(np.sqrt(np.clip(s2, 0.0, 1.0)))
    return np.cos(gam) / np.maximum(gam, 1e-12)


def g_hmg_plummer(r, M, a, s=1.0, r_vic=np.inf, r_grav=R_GRAV):
    """HMG acceleration at radius r for a Plummer sphere of mass M, scale a."""
    r = np.asarray(r, dtype=float)

    # local quantities
    Menc = plummer_M3d(r, M, a)
    vN2 = G * Menc / r
    vH2 = (r / T0) ** 2
    gN = G * Menc / r**2

    # vicinity: eps_s frozen outside [r_grav, r_vic]
    rc = np.clip(r, r_grav, r_vic)
    vN2_c = G * plummer_M3d(rc, M, a) / rc
    vH2_c = (rc / T0) ** 2
    eps_s2 = eps_H2_0() + 2.0 * vN2_c / (s**3 * vH2_c)

    x2 = 2.0 * vN2 / (eps_s2 * vH2)
    delta = np.abs(x2 - 1.0) / (x2 + 1.0)
    return np.sqrt(gN**2 + 2.0 * gN * C_OVER_T0 * q_projective(delta))


def make_gfunc(s=1.0, r_vic=np.inf, deflection="assume_ppn1"):
    """Return a gfunc(r, M, a) for `g_bar`, for the chosen deflection law.

    deflection:
      "assume_ppn1"  -- feed the full HMG field to Eq. (1); the assumption made
                        implicitly in the HMG weak-lensing literature.
      "metric"       -- the gamma_e = -1 reading, in which the projective
                        sector does not deflect light and only the Newtonian
                        field of the baryons does; one of the three cases
                        hmg_deflection_derivation.py enumerates, and not the
                        one the manuscript adopts.
    """
    if deflection == "assume_ppn1":
        return lambda r, M, a: g_hmg_plummer(r, M, a, s, r_vic)
    if deflection == "metric":
        return lambda r, M, a: G * plummer_M3d(np.asarray(r, float), M, a) / np.asarray(r, float) ** 2
    raise ValueError(f"unknown deflection law: {deflection!r}")
