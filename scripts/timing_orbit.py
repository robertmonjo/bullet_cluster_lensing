#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
The orbit of the timing argument, Eq. (8), along an expanding background.

A bound pair leaves the Hubble flow, turns around once and falls back,

    d^2 r / dt^2 = -g(r) + (adotdot/a) r ,
    adotdot/a    = -H_0^2 [ Omega_m / (2 a^3) - Omega_Lambda ] ,

with the scale factor a(t) of a flat LCDM universe.  The background term depends on
time, so energy is not conserved along the orbit and the speed does not follow from
a quadrature: the equation is integrated from the Hubble flow at `timing.start_redshift`
of parameters.json, where the peculiar velocity vanishes, to the age at which the
pair is observed.  One quantity is free, the initial separation, and it is fixed by
requiring the pair to be at the observed separation on its return.  The initial
separations are bracketed on a grid of orbits integrated together, refined until the
bracket is narrower than the tolerance.

Kahn & Woltjer (1959) introduced the argument; Angus & McGaugh (2008, MNRAS 383, 417)
applied this equation of motion to the Bullet Cluster.

tau, the orbital time-scale used to sort pairs, is the free-fall crossing time of
Kroeker & Carlberg (1991), (pi/2) sqrt(r^3 / 2GM), over the age of the universe.
"""

from __future__ import annotations

import numpy as np

from parameters import G, KPC_OVER_KMS_TO_GYR, KPC_PER_MPC, par

GYR = KPC_OVER_KMS_TO_GYR                 # 1 kpc/(km/s) in Gyr
Z_START = par("timing.start_redshift")
STEP = par("timing.step_fraction")        # step over the time-scale r/|v|
STEP_MAX = par("timing.step_max")         # Gyr
GRID = par("timing.grid_orbits")          # orbits per bracket refinement
ROUNDS = par("timing.grid_rounds")
X_MAX = 1000.0 * KPC_PER_MPC              # comoving kpc, beyond any bound pair
R_MIN = 1.0                               # kpc, where a falling pair has collided


class Background:
    """Flat LCDM with matter and Lambda; times in Gyr, H_0 in km/s/Mpc."""

    def __init__(self, h0_kms_mpc, omega_m):
        self.h0 = h0_kms_mpc / KPC_PER_MPC            # (km/s)/kpc
        self.om, self.ol = omega_m, 1.0 - omega_m
        self._rate = 1.5 * np.sqrt(self.ol) * self.h0 / GYR

    def age(self, z):
        """Age of the universe at redshift z, in Gyr."""
        x = np.sqrt(self.ol / self.om) * (1.0 + np.asarray(z, float)) ** -1.5
        return np.arcsinh(x) / self._rate

    def scale_factor(self, t):
        return (self.om / self.ol) ** (1.0 / 3.0) * np.sinh(self._rate * t) ** (2.0 / 3.0)

    def hubble(self, z):
        """H(z) in (km/s)/kpc."""
        return self.h0 * np.sqrt(self.om * (1.0 + z) ** 3 + self.ol)

    def acceleration(self, a):
        """adotdot/a in (km/s)^2/kpc^2; positive is outward."""
        return self.h0**2 * (self.ol - self.om / (2.0 * a**3))


def crossing_time(r_kpc, m_msun):
    """Free-fall crossing time of Kroeker & Carlberg (1991), in Gyr."""
    return (np.pi / 2.0) * np.sqrt(np.asarray(r_kpc, float)**3 / (2.0 * G * m_msun)) * GYR


def integrate(gfunc, bg, x, t_end, r_at=None, L=0.0, step=STEP, step_max=STEP_MAX,
              z_start=Z_START):
    """Orbits leaving the Hubble flow at comoving separation x, followed to t_end.

    gfunc(r, a) is the relative acceleration at separation r when the scale factor is
    a; x and t_end are arrays of one shape, which it accepts.  Returns the separation
    and its rate of change at t_end, with zero separation where the pair has already
    collided; the largest separation reached; and the infall speed at r_at on the
    return leg.  L is the angular momentum per unit mass carried on the return leg.
    """
    a0 = 1.0 / (1.0 + z_start)
    t = np.full(x.shape, float(bg.age(z_start)))
    r = a0 * x
    v = bg.hubble(z_start) * r
    r_max, v_at = r.copy(), np.full(x.shape, np.nan)
    live = np.ones(x.shape, bool)

    def acc(t, r, falling):
        r = np.maximum(r, 1e-3)
        a = bg.scale_factor(t)
        out = -gfunc(r, a) + bg.acceleration(a) * r
        return out + falling * L**2 / r**3 if L else out

    def advance(t, r, v, h, falling):
        # h in Gyr; h/GYR in kpc/(km/s), so that separations stay in kpc
        d = h / GYR
        k1 = acc(t, r, falling)
        r2, v2 = r + 0.5 * d * v, v + 0.5 * d * k1
        k2 = acc(t + 0.5 * h, r2, falling)
        r3, v3 = r + 0.5 * d * v2, v + 0.5 * d * k2
        k3 = acc(t + 0.5 * h, r3, falling)
        r4, v4 = r + d * v3, v + d * k3
        k4 = acc(t + h, r4, falling)
        return (r + d * (v + 2.0 * v2 + 2.0 * v3 + v4) / 6.0,
                v + d * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0)

    while live.any():
        falling = v < 0.0
        h = np.minimum(step * r / np.maximum(np.abs(v), 1e-6) * GYR, step_max)
        h = np.where(live, np.minimum(h, t_end - t), 0.0)
        rn, vn = advance(t, r, v, h, falling)
        if r_at is not None:
            cross = live & (r > r_at) & (rn <= r_at) & (vn < 0.0)
            if cross.any():
                lo, hi = np.zeros(x.shape), h.copy()
                for _ in range(40):                      # bisection on the step
                    mid = 0.5 * (lo + hi)
                    rm, vm = advance(t, r, v, mid, falling)
                    lo, hi = np.where(rm > r_at, mid, lo), np.where(rm > r_at, hi, mid)
                v_at = np.where(cross, -vm, v_at)
        r, v, t = np.where(live, rn, r), np.where(live, vn, v), t + h
        r_max = np.maximum(r_max, r)
        # a pair that reaches the centre, or its pericentre when it carries angular
        # momentum, has already collided
        collapsed = live & falling & ((r < R_MIN) | (v >= 0.0))
        r = np.where(collapsed, 0.0, r)
        live &= ~collapsed & (t < t_end * (1.0 - 1e-12))
    return r, v, r_max, v_at


def solve(gfunc, bg, t_end, r_end, r_at=None, L=0.0, rounds=ROUNDS, grid=GRID, **kw):
    """The orbit at r_end on its return at t_end, for N pairs at once.

    gfunc(r, a) takes separations of shape (N, K) and returns g in (km/s)^2/kpc.  Returns
    the infall speed in km/s, at r_end or at r_at if given, and the turnaround
    separation in kpc; both are nan for a pair that no such orbit brings there.
    """
    t_end, r_end = np.broadcast_arrays(np.atleast_1d(np.asarray(t_end, float)),
                                       np.atleast_1d(np.asarray(r_end, float)))
    n = len(r_end)
    lo, hi = np.log(r_end), np.full(n, np.log(X_MAX))
    u = np.linspace(0.0, 1.0, grid)
    for _ in range(rounds):
        x = lo[:, None] + (hi - lo)[:, None] * u
        r, *_ = integrate(gfunc, bg, np.exp(x), np.repeat(t_end[:, None], grid, 1),
                          L=L, **kw)
        inside = np.cumprod(r < r_end[:, None], axis=1).sum(axis=1)
        k = np.clip(inside - 1, 0, grid - 2)
        lo, hi = x[np.arange(n), k], x[np.arange(n), k + 1]
    r, v, r_max, v_at = integrate(gfunc, bg, np.exp(hi)[:, None], t_end[:, None],
                                  r_at=r_at, L=L, **kw)
    speed = (-v if r_at is None else v_at)[:, 0]
    good = v[:, 0] < 0.0
    return np.where(good, speed, np.nan), np.where(good, r_max[:, 0], np.nan)
