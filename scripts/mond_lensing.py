#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MOND strong-lensing masses of the Bullet Cluster core regions.

Reproduces the method of Section II of Zhang et al. (2026), arXiv:2606.19454:
a Plummer sphere is fitted so that the line-of-sight-averaged MONDian gravity
matches the observed averaged gravity at two impact parameters simultaneously,
and the projected mass of that sphere is the MOND strong-lensing mass.

Units: masses in Msun, lengths in kpc, accelerations in (km/s)^2/kpc.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

# ---------------------------------------------------------------- constants

from parameters import G, KPC_M, par

A0_SI = par("mond.a0")      # m/s^2
A0 = A0_SI * KPC_M / 1.0e6  # (km/s)^2 / kpc  -> 3702.8...

R_TAIL = par("numerics.deflection_tail")    # outer integration limit, in units of b
N_THETA = par("numerics.deflection_nodes")  # nodes of the theta grid


# ----------------------------------------------------------- Plummer sphere

def plummer_M3d(r, M, a):
    """Mass within 3D radius r, Eq. (4) of Zhang et al. (2026)."""
    return M * r**3 / (r**2 + a**2) ** 1.5


def plummer_Mp(rp, M, a):
    """Mass within projected radius rp, Eq. (5) of Zhang et al. (2026)."""
    return M * rp**2 / (rp**2 + a**2)


def g_newton(r, M, a):
    """Newtonian gravity of the Plummer sphere: G M(<r) / r^2."""
    return G * M * r / (r**2 + a**2) ** 1.5


# --------------------------------------------------- interpolating function

def g_mond(r, M, a):
    gN = g_newton(r, M, a)
    return 0.5 * gN + np.sqrt((0.5 * gN) ** 2 + gN * A0)


# ------------------------------------------------------ averaged deflection

def g_bar(b, M, a, gfunc=g_mond):
    r"""Line-of-sight average of the gravity entering the deflection angle,

        gbar = \int_b^\infty g(r) dr / sqrt(r^2 - b^2).

    With r = b cosh(theta) the measure collapses to d(theta), which removes the
    integrable singularity at r = b.  The integral is evaluated on a linear
    theta grid up to r = 1e4 b (Simpson), and the remainder is added
    analytically assuming a local power law g ~ r^alpha beyond that radius.
    """
    theta_max = np.arccosh(R_TAIL)
    theta = np.linspace(0.0, theta_max, N_THETA + 1)   # N_THETA even
    r = b * np.cosh(theta)
    gvals = gfunc(r, M, a)

    # Simpson's rule on the uniform theta grid
    h = theta[1] - theta[0]
    integral = (h / 3.0) * (
        gvals[0]
        + gvals[-1]
        + 4.0 * gvals[1:-1:2].sum()
        + 2.0 * gvals[2:-2:2].sum()
    )

    # Analytic tail from r >= R = 1e4 b, with 1/sqrt(r^2-b^2) ~ (1 + b^2/2r^2)/r
    R = b * R_TAIL
    eps = 1.0e-4
    alpha = (np.log(gfunc(R * (1 + eps), M, a)) - np.log(gfunc(R * (1 - eps), M, a))) / (
        np.log(1 + eps) - np.log(1 - eps)
    )
    gR = gfunc(R, M, a)
    tail = gR * (-1.0 / alpha - b**2 / (2.0 * R**2 * (alpha - 2.0)))

    return integral + tail


def g_bar_obs(M_gr, b):
    """Observed averaged gravity implied by a GR (Newtonian) lensing mass."""
    return G * M_gr / b**2


# ------------------------------------------------------------- the solver

def solve_M_given_a(b, gbar_target, a, gfunc=g_mond):
    """Total Plummer mass reproducing gbar_target at impact parameter b, for fixed a.

    gbar is strictly increasing in M at fixed a, so a bracket plus Brent's
    method is unconditionally reliable here.
    """
    def f(logM):
        return np.log(g_bar(b, np.exp(logM), a, gfunc) / gbar_target)

    logM = np.log(gbar_target * b**2 / G)      # Newtonian point-mass value
    lo, hi = logM, logM
    while f(lo) > 0.0:
        lo -= 1.0
        if logM - lo > 40.0:
            raise RuntimeError("cannot bracket M from below")
    while f(hi) < 0.0:
        hi += 1.0
        if hi - logM > 40.0:
            raise RuntimeError("cannot bracket M from above")
    return np.exp(brentq(f, lo, hi, xtol=1e-14, rtol=1e-15))


def solve_plummer(b_in, gbar_in, b_out, gbar_out, guess=None, gfunc=g_mond):
    """Solve for the Plummer (M, a) reproducing both observed gbar values.

    The paper uses a two-dimensional Newton-Raphson iteration.  That iteration
    becomes ill-conditioned when the solution is close to a point mass, because
    gbar then stops responding to `a`.  Two nested one-dimensional root
    searches replace it: the inner aperture fixes M(a) exactly, and the outer
    aperture is then a single monotonic equation for `a`.  The solution is identical, and the
    bracketing makes it unconditionally convergent.
    """
    def outer(loga):
        a = np.exp(loga)
        M = solve_M_given_a(b_in, gbar_in, a, gfunc)
        return np.log(g_bar(b_out, M, a, gfunc) / gbar_out)

    lo, hi = np.log(1e-3 * b_in), np.log(1e3 * b_out)
    f_lo, f_hi = outer(lo), outer(hi)
    if f_lo * f_hi > 0.0:
        raise RuntimeError(
            f"no Plummer solution brackets the data "
            f"(residual {f_lo:+.3e} at a={np.exp(lo):.3g} kpc, "
            f"{f_hi:+.3e} at a={np.exp(hi):.3g} kpc)"
        )
    loga = brentq(outer, lo, hi, xtol=1e-13, rtol=1e-15)
    a = np.exp(loga)
    return solve_M_given_a(b_in, gbar_in, a, gfunc), a


def mond_lensing_masses(b_in, M_gr_in, sig_in, b_out, M_gr_out, sig_out):
    """MOND projected masses at both apertures, with propagated uncertainties.

    Returns a dict with the Plummer parameters, the projected masses, their
    1-sigma uncertainties, and the full covariance / cost matrices.
    """
    gin, gout = g_bar_obs(M_gr_in, b_in), g_bar_obs(M_gr_out, b_out)
    M, a = solve_plummer(b_in, gin, b_out, gout)
    Mp = np.array([plummer_Mp(b_in, M, a), plummer_Mp(b_out, M, a)])

    # Jacobian dMp / dM_gr by finite differences on the two observables.
    # The paper steps each observable by its 1-sigma uncertainty.  Near the
    # edge of the Plummer family a step in one direction can leave the family
    # entirely, so the step is shrunk until both sides solve, and the scheme
    # falls back to a one-sided difference if only one side ever does.
    def Mp_at(o):
        Mk, ak = solve_plummer(b_in, g_bar_obs(o[0], b_in),
                               b_out, g_bar_obs(o[1], b_out))
        return np.array([plummer_Mp(b_in, Mk, ak), plummer_Mp(b_out, Mk, ak)])

    J = np.zeros((2, 2))
    notes = []
    for k, (Mgr, sig) in enumerate(((M_gr_in, sig_in), (M_gr_out, sig_out))):
        base = [M_gr_in, M_gr_out]
        for frac in (0.5, 0.25, 0.1, 0.05, 0.02):
            step = frac * sig
            sides = {}
            for sgn in (+1, -1):
                o = list(base)
                o[k] = Mgr + sgn * step
                try:
                    sides[sgn] = Mp_at(o)
                except RuntimeError:
                    pass
            if len(sides) == 2:
                J[:, k] = (sides[+1] - sides[-1]) / (2.0 * step)
                if frac != 0.5:
                    notes.append(f"obs{k}: central difference at {frac:g} sigma")
                break
            if sides and frac == 0.02:
                sgn, val = next(iter(sides.items()))
                J[:, k] = sgn * (val - Mp) / step
                notes.append(
                    f"obs{k}: one-sided ({'+' if sgn > 0 else '-'}) difference "
                    f"at {frac:g} sigma; the model has no solution on the other side"
                )
        else:
            if not sides:
                raise RuntimeError(f"observable {k} admits no perturbed solution")

    Sigma_obs = np.diag([sig_in**2, sig_out**2])
    Sigma_p = J @ Sigma_obs @ J.T                       # covariance of Mp
    C_p = np.linalg.inv(Sigma_p)                        # cost matrix, Eq. (13)
    C_p = 0.5 * (C_p + C_p.T)

    sigma = np.sqrt(np.diag(Sigma_p))
    corr = Sigma_p[0, 1] / (sigma[0] * sigma[1])

    return {
        "M_plummer": M,
        "a_plummer": a,
        "Mp": Mp,
        "sigma": sigma,
        "corr": corr,
        "notes": notes,
        "J": J,
        "Sigma_p": Sigma_p,
        "C_p": C_p,
        "gbar_obs": np.array([gin, gout]),
    }
