#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Light deflection in hyperconical modified gravity: what is determined, and what
is not.

Eq. (1) of Zhang et al. (2026),  Delta n = \int 2 g / c^2 dl,  is the statement
that the two weak-field potentials of

    ds^2 = (1 + 2 Phi/c^2) c^2 dt^2 - (1 - 2 Psi/c^2) delta_ij dx^i dx^j

are equal, since  Delta theta = -\int grad_perp (Phi + Psi) dl / c^2.

Monjo (2023, CQG 40, 235002) determines the time component of the projected
metric,

    hhat_tt = -mu (1 - alpha eps) + 2 eps + 2 t rdot'/(gamma_0 t_0 c) ,
    eps = r'/(gamma_0 t_0 c) ,   mu = 2GM/(c^2 r') ,

but never writes the spatial components.  Four steps below:

  (1) Phi is fixed by hhat_tt, and its gradient is the space-like part of the
      acceleration, a_N + (c/t_0) q (Monjo 2023).  The effective
      acceleration g_dyn also carries the time-like part.
  (2) The rdot' term, which the paper drops for orbits, is O(1) for a photon.
      At t = t_0 its transverse gradient is odd along the line of sight and
      integrates to zero.  The next order, from t = t_0 + l/c, is even, opposite
      to the gradient of the projective term and equal to it for |l| >> b.
  (3) Read as a coordinate change, the projection gives gamma_PPN = -1 for the
      projective sector, which then cancels out of the deflection.  But the
      paper states the projection to be non-isometric, so this does not bind.
  (4) Result: HMG light bending is governed by exactly one free number.

Units: c = 1.
"""

import sympy as sp

eps, mu, alpha, gam_e = sp.symbols("epsilon mu alpha gamma_e", real=True)
b, l, t0, g0 = sp.symbols("b l t_0 gamma_0", positive=True)
O = sp.Symbol("O")


def lin(expr):
    """Truncate to first order in (eps, mu) jointly."""
    e, m = sp.symbols("e_ m_", positive=True)
    ser = sp.series(sp.expand(expr.subs({eps: e * O, mu: m * O})), O, 0, 2).removeO()
    return sp.expand(ser.subs({e: eps, m: mu, O: 1}))


print(__doc__)
print("=" * 78)

# ================================================================== step (1)
print(r"""
(1) WHAT hhat_tt DETERMINES

    g_tt = 1 + 2 Phi/c^2  with  hhat_tt = 2 eps - mu  gives  Phi/c^2 = eps - mu/2,
    whose gradient is the space-like acceleration of Monjo (2023),

        -grad Phi = -( GM/r^2 + c/(gamma_0 t_0) ) rhat = a_N + (c/t_0) q ,

    since gamma_0 = gamma_s/cos gamma_s, i.e. 1/gamma_0 = q = cos gamma_s/gamma_s.
    This is the space-like part of the acceleration alone.  The centrifugal
    acceleration of a circular orbit also has a time-like part, (c/t_0) q, and
    the effective centripetal acceleration combines the two with the Lorentzian
    signature,
        g_dyn^2 = (a_N + (c/t_0) q)^2 - ((c/t_0) q)^2 = a_N^2 + 2 a_N (c/t_0) q ,
    which equals the space-like part only where a_N >> (c/t_0) q.  The
    weak-field deflection below is built from Phi and Psi and so carries the
    space-like part alone; at the KiDS-1000 radii that part exceeds the
    measured lensing signal and g_dyn does not (prediction_lensing_vs_dynamics.py).
""")

# ================================================================== step (2)
# Along the unperturbed ray r = sqrt(b^2 + l^2), a photon has rdot' = c l / r.
r_ray = sp.sqrt(b**2 + l**2)
s = sp.symbols("s", real=True)                     # l of either sign, for the parity below
h_rdot = 2 * (l / r_ray) / g0                      # the 2 t rdot'/(gamma_0 t_0 c) term at t = t_0
kernel_rdot = sp.simplify(sp.diff(h_rdot, b))      # transverse gradient
integral_rdot = sp.integrate(kernel_rdot, (l, -sp.oo, sp.oo))

print("(2) THE rdot' TERM\n")
print(f"    along the ray, the term is      {h_rdot}")
print(f"    its transverse gradient is      {kernel_rdot}")
print(f"    integrated over the sightline   {integral_rdot}")
print(f"    parity check: kernel(-l) + kernel(l) = "
      f"{sp.simplify(kernel_rdot.subs(l, -l) + kernel_rdot)}")
print("""
    At t = t_0 the term is odd in l and its line-of-sight integral vanishes.
""")

ray = sp.sqrt(b**2 + s**2)
h_eps = 2 * ray / (g0 * t0)                        # 2 eps, c = 1
h_full = 2 * (1 + s / t0) * (s / ray) / g0         # the rdot' term with t = t_0 + l
k_eps = sp.simplify(sp.diff(h_eps, b))
k_full = sp.diff(h_full, b)
k_even = sp.simplify((k_full + k_full.subs(s, -s)) / 2)
total = sp.simplify(h_eps + h_full - sp.diff(2 * (t0 + s) * ray / (g0 * t0), s))
print(f"    gradient of 2 eps               {k_eps}")
print(f"    even part, with t = t_0 + l     {k_even}")
print(f"    ratio of the two                {sp.simplify(k_even / k_eps)}")
print(f"    2 eps + rdot' term - d/dl[2 t r'/(gamma_0 t_0)] = {total}")
assert total == 0 and sp.simplify(k_even / k_eps + s**2 / (b**2 + s**2)) == 0
print("""
    The ratio tends to -1 for |l| >> b: the two terms together are a total
    derivative along the ray, so the metric route leaves only the ends of the
    path.  The derivation of g_dyn is stated for orbits, and the response of
    light to it is compared with data (prediction_lensing_vs_dynamics.py for
    KiDS-1000, run_hmg_w.py for the cluster).
""")

# ================================================================== step (3)
lam = 1 + eps
K = lin(lam**alpha * (1 + alpha * eps / lam))      # d(rhat')/dr'
mu_hat = lin(mu * lam ** (-alpha))                 # 2GM/rhat'
g_tt = lin((1 - mu_hat) * lam**2)
g_rr = lin(lam**2 * (1 + mu_hat) * K**2)
g_SS = lin(lam**2 * lam ** (2 * alpha))

A_ = lin((g_rr - g_SS) / 2)                        # areal radius -> isotropic
f_ = lin(A_.coeff(eps) * eps - A_.coeff(mu) * mu)  # eps ~ r', mu ~ 1/r'
Phi = sp.expand(lin((g_tt - 1) / 2))
Psi = sp.expand(lin(-(g_SS * (1 - 2 * f_) - 1) / 2))

print("(3) READ AS A COORDINATE CHANGE (which the paper says it is not)\n")
print(f"    hhat_tt = {sp.expand(g_tt - 1)}      reproduces the published value")
print(f"    g_r'r'  = {g_rr}")
print(f"    g_SigSig= {g_SS}")
print(f"    Phi     = {Phi}")
print(f"    Psi     = {Psi}")
for lbl, sym in (("mass      ", mu), ("projective", eps)):
    P, S = Phi.coeff(sym) * sym, Psi.coeff(sym) * sym
    print(f"    {lbl}: gamma_PPN = {sp.simplify(S / P)}")
print(f"    kernel Phi + Psi = {sp.simplify(Phi + Psi)}    -> mass only")
print("""
    Two independent reasons for the cancellation.  First, lambda^2 multiplies
    every component (g_tt from dthat^2 = lambda^2 dt^2, the spatial part from the
    that^2/t0^2 prefactor), and a common factor is conformal, invisible to null
    geodesics; what remains, rhat' = lambda^alpha r', is a radial relabelling of a
    flat spatial metric.  Second, and more simply, a diffeomorphism cannot change
    an asymptotic bending angle at all, so no choice of alpha, gamma_0 or rdot'
    treatment could give anything else.

    This is exactly why the projection MUST be non-isometric for HMG to bend
    light: Monjo (2023), Sec. 2, "a non-isometric transformation is required to
    find the intrinsic perspective of the observer (actually, of the light
    observed)".  The projected spatial sector is thus not the pullback, and is
    not written anywhere.
""")

# ================================================================== step (4)
Phi_M, Phi_e = -mu / 2, eps
Psi_M, Psi_e = -mu / 2, gam_e * eps          # gamma_PPN = 1 in the mass sector (Cassini)
kernel = sp.expand(Phi_M + Psi_M + Phi_e + Psi_e)
print(f"""(4) RESULT

    Solar-System timing forces gamma_PPN = 1 in the mass sector.  Write gamma_e
    for the projective one, Psi_e = gamma_e Phi_e.  Then

        Phi + Psi = {kernel}

        Delta theta = int [ 2 a_N + (1 + gamma_e) (c/t_0) q ] dl / c^2
                    = int 2 [ a_N + w (c/t_0) q ] dl / c^2 ,   w = (1 + gamma_e)/2 .

    One number decides HMG lensing:

        gamma_e = -1  ->  w = 0     isometric reading; GR lensing from baryons.
        gamma_e =  0  ->  w = 1/2   hhat_tt only, flat spatial sector; the
                                    equivalence-principle value of a uniformly
                                    accelerated frame.
        gamma_e = +1  ->  w = 1     gamma_PPN = 1 on the total field, as assumed
                                    wherever HMG has been fitted to lensing.

    w is not predicted by the published theory, but it is measurable: with the
    baryons observed, the Bullet Cluster deflections fix it (run_hmg_w.py).
""")
