"""Isothermal vapour-liquid flash with Peng-Robinson (docs/SPEC.md § 3.3). SI units (§ 1)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from eoflow.newton import newton
from eoflow.thermo import R, pr_ab, pr_distinct_roots, pr_h, pr_lnphi

_sg = lax.stop_gradient
TM_TOL = 1e-9  # tangent-plane distance below -TM_TOL means unstable


class FlashResult(NamedTuple):
    beta: jax.Array  # vapour mole fraction
    x: jax.Array  # liquid mole fractions
    y: jax.Array  # vapour mole fractions
    two_phase: jax.Array  # bool
    converged: jax.Array  # bool


def wilson_K(T, P, comps):
    """Wilson's K-value estimate."""
    return comps.Pc / P * jnp.exp(5.373 * (1.0 + comps.omega) * (1.0 - comps.Tc / T))


def rachford_rice(z, K, tol=1e-15, max_iter=200):
    """beta with sum z_i (K_i - 1) / (1 + beta (K_i - 1)) = 0 on the negative-flash interval.

    Newton safeguarded by bisection. Components with z_i = 0 do not enter the bounds. Needs
    max K > 1 > min K; otherwise the bound on the open side is +-1e6 and the result is beta > 1
    (all K > 1) or beta < 0 (all K < 1), i.e. one phase (§ 3.3).
    """
    km1 = K - 1.0
    pos = z > 0
    kmax, kmin = jnp.max(jnp.where(pos, K, -jnp.inf)), jnp.min(jnp.where(pos, K, jnp.inf))
    lo = jnp.where(kmax > 1.0, 1.0 / (1.0 - kmax), -1e6)
    hi = jnp.where(kmin < 1.0, 1.0 / (1.0 - kmin), 1e6)

    def g(b):
        den = 1.0 + b * km1
        return jnp.sum(z * km1 / den), -jnp.sum(z * km1**2 / den**2)

    def cond(s):
        _, lo, hi, step, k = s
        return (jnp.abs(step) > tol * (1.0 + jnp.abs(s[0]))) & (k < max_iter) & (hi - lo > 0)

    def body(s):
        b, lo, hi, _, k = s
        gb, dg = g(b)
        lo, hi = jnp.where(gb > 0, b, lo), jnp.where(gb > 0, hi, b)  # g decreases in beta
        bn = b - gb / dg
        bn = jnp.where((bn > lo) & (bn < hi), bn, 0.5 * (lo + hi))
        return bn, lo, hi, bn - b, k + 1

    b0 = jnp.where((lo < 0.5) & (hi > 0.5), 0.5, 0.5 * (lo + hi))
    return lax.while_loop(cond, body, (b0, lo, hi, jnp.inf, 0))[0]


def _trial(T, P, z, d, W0, comps, kij, max_iter=1000):
    """Michelsen tangent-plane trial by successive substitution: (tm, w, trivial)."""

    def lnphi(w):
        return pr_lnphi(T, P, w, comps, kij, phase="stable")[0]

    pos = z > 0  # absent components stay absent: ln W = -inf, W = 0

    def body(s):
        lnW, _, k = s
        new = jnp.where(pos, d - lnphi(jnp.exp(lnW) / jnp.sum(jnp.exp(lnW))), -jnp.inf)
        return new, jnp.max(jnp.where(pos, jnp.abs(new - lnW), 0.0)), k + 1

    def cond(s):
        lnW, change, k = s
        w = jnp.exp(lnW) / jnp.sum(jnp.exp(lnW))
        trivial = jnp.max(jnp.abs(w - z)) < 1e-6
        return (change > 1e-12) & (k < max_iter) & ~trivial

    lnW0 = jnp.where(pos, jnp.log(jnp.where(pos, W0, 1.0)), -jnp.inf)
    lnW, _, _ = lax.while_loop(cond, body, (lnW0, jnp.inf, 0))
    W = jnp.exp(lnW)
    w = W / jnp.sum(W)
    tm = 1.0 + jnp.sum(jnp.where(pos, W * (lnW + lnphi(w) - d - 1.0), 0.0))
    return tm, w, jnp.max(jnp.abs(w - z)) < 1e-6


def _split(u, z):
    K, beta = jnp.exp(u[:-1]), u[-1]
    x = z / (1.0 + beta * (K - 1.0))
    return x, K * x, beta


def _residual(u, T, P, z, comps, kij):
    """[ln K + ln phi_V(y) - ln phi_L(x), sum(y - x)] (§ 3.3)."""
    x, y, _ = _split(u, z)
    lv = pr_lnphi(T, P, y / jnp.sum(y), comps, kij, phase="vapor")[0]
    ll = pr_lnphi(T, P, x / jnp.sum(x), comps, kij, phase="liquid")[0]
    return jnp.concatenate([u[:-1] + lv - ll, jnp.sum(y - x)[None]])


def _solve(F, u0, args):
    """eoflow.newton, then one implicit-function step from the frozen solution, so the value is
    the root and the tangent is -J^-1 dF/dtheta (§ 3.3)."""
    u, info = newton(F, _sg(u0), _sg(args), rtol=1e-13, atol=1e-13)
    u = _sg(u)
    J = _sg(jax.jacfwd(F)(u, *args))
    return u - jnp.linalg.solve(J, F(u, *args)), info


def _two_phase(T, P, z, K0, comps, kij):
    def ss_body(s):
        lnK, _, k = s
        x, y, _ = _split(jnp.concatenate([lnK, rachford_rice(z, jnp.exp(lnK))[None]]), z)
        ll = pr_lnphi(T, P, x / jnp.sum(x), comps, kij, phase="liquid")[0]
        lv = pr_lnphi(T, P, y / jnp.sum(y), comps, kij, phase="vapor")[0]
        new = ll - lv
        return new, jnp.max(jnp.abs(new - lnK)), k + 1

    # Long SS before Newton: near the critical point SS is slow but robust, Newton from a
    # rough K is not (at 85 bar 0.05-3 K inside the dew curve: 17/20 -> 4/20 failures vs 1e-4/20).
    lnK, _, _ = lax.while_loop(
        lambda s: (s[1] > 1e-8) & (s[2] < 500), ss_body, (jnp.log(K0), jnp.inf, 0)
    )
    u0 = jnp.concatenate([lnK, rachford_rice(z, jnp.exp(lnK))[None]])
    u, info = _solve(_residual, u0, (T, P, z, comps, kij))
    x, y, beta = _split(u, z)
    ok = info.converged & (beta > 0.0) & (beta < 1.0) & jnp.all(jnp.isfinite(u))
    return beta, x, y, ok, info.converged


def _pip(T, P, z, comps, kij):
    """Phase identification parameter of Venkatarathnam & Oellrich (2011) at the stable root:
    v (P_Tv / P_T - P_vv / P_v); > 1 liquid-like, <= 1 vapour-like (§ 3.3)."""
    Zs = pr_lnphi(T, P, z, comps, kij, phase="stable")[1]
    b = z @ pr_ab(T, comps, kij)[1]

    def Pr(T, v):
        a = z @ pr_ab(T, comps, kij)[0] @ z
        return R * T / (v - b) - a / (v**2 + 2.0 * b * v - b**2)

    v = _sg(Zs * R * T / P)
    P_T = jax.grad(Pr, 0)(T, v)
    P_v = jax.grad(Pr, 1)(T, v)
    P_Tv = jax.grad(jax.grad(Pr, 0), 1)(T, v)
    P_vv = jax.grad(jax.grad(Pr, 1), 1)(T, v)
    return _sg(v * (P_Tv / P_T - P_vv / P_v))


@jax.jit
def flash_pt(T, P, z, comps, kij=None):
    """Isothermal flash of feed z (z_i >= 0, sum 1) at T [K], P [Pa]. Returns FlashResult.

    Components with z_i = 0 stay absent from both phases.
    """
    pos = z > 0
    zs = jnp.where(pos, z, 1.0)  # safe divisor and log argument
    lnphi_z, _ = pr_lnphi(T, P, z, comps, kij, phase="stable")
    d = jnp.where(pos, jnp.log(zs) + lnphi_z, -jnp.inf)
    K = wilson_K(T, P, comps)
    tm_v, w_v, triv_v = _trial(T, P, z, d, z * K, comps, kij)
    tm_l, w_l, triv_l = _trial(T, P, z, d, z / K, comps, kij)
    tm_v = jnp.where(triv_v, 0.0, tm_v)
    tm_l = jnp.where(triv_l, 0.0, tm_l)
    finite = jnp.isfinite(tm_v) & jnp.isfinite(tm_l)
    unstable = jnp.minimum(tm_v, tm_l) < -TM_TOL
    K0 = jnp.where(pos, jnp.where(tm_v < tm_l, w_v / zs, zs / jnp.where(pos, w_l, 1.0)), 1.0)

    beta2, x2, y2, two, _ = lax.cond(
        unstable,
        lambda: _two_phase(T, P, z, K0, comps, kij),
        lambda: (jnp.asarray(0.0), z, z, jnp.array(False), jnp.array(True)),
    )
    # One phase: vapour if the cubic has distinct roots and the vapour root has the lower
    # residual Gibbs energy; with one real root, vapour if the phase identification parameter
    # is <= 1 (§ 3.3).
    gl = z @ pr_lnphi(T, P, z, comps, kij, phase="liquid")[0]
    gv = z @ pr_lnphi(T, P, z, comps, kij, phase="vapor")[0]
    distinct = pr_distinct_roots(T, P, z, comps, kij)
    vap = jnp.where(distinct, gv <= gl, _pip(T, P, z, comps, kij) <= 1.0)
    beta1 = jnp.where(vap, 1.0, 0.0)
    return FlashResult(
        jnp.where(two, beta2, beta1),
        jnp.where(two, x2, z),
        jnp.where(two, y2, z),
        two,
        # Unstable without an accepted split (inner Newton failed or beta outside (0, 1)): the
        # one-phase values above are a fallback, not a solution (§ 3.3).
        jnp.where(unstable, two, finite),
    )


# --- Saturation points and PH flash (§ 3.5) ---------------------------------------------------


class Saturation(NamedTuple):
    value: jax.Array  # T [K] or P [Pa]
    w: jax.Array  # incipient-phase mole fractions (vapour at a bubble point, liquid at a dew point)
    converged: jax.Array


def _sat_residual(kind, unknown):
    """Residual in u = (ln K, ln s) for kind in {bubble, dew}, s = the unknown T or P."""

    def F(u, fixed, z, comps, kij):
        K, s = jnp.exp(u[:-1]), jnp.exp(u[-1])
        T, P = (s, fixed) if unknown == "T" else (fixed, s)
        if kind == "bubble":
            y = z * K
            lv = pr_lnphi(T, P, y / jnp.sum(y), comps, kij, phase="vapor")[0]
            ll = pr_lnphi(T, P, z, comps, kij, phase="liquid")[0]
            closure = jnp.sum(y) - 1.0
        else:
            x = z / K
            lv = pr_lnphi(T, P, z, comps, kij, phase="vapor")[0]
            ll = pr_lnphi(T, P, x / jnp.sum(x), comps, kij, phase="liquid")[0]
            closure = jnp.sum(x) - 1.0
        return jnp.concatenate([u[:-1] + lv - ll, closure[None]])

    return F


# Built once so eoflow.newton (static F) compiles once per kind.
_SAT = {(k, s): _sat_residual(k, s) for k in ("bubble", "dew") for s in ("T", "P")}


def _wilson_start(kind, unknown, fixed, z, comps):
    """Wilson K and s with sum z K = 1 (bubble) or sum z / K = 1 (dew)."""
    if unknown == "P":  # Wilson K is proportional to 1/P: closed form
        Kp = wilson_K(fixed, 1.0, comps)  # K at P = 1 Pa
        P = jnp.sum(z * Kp) if kind == "bubble" else 1.0 / jnp.sum(z / Kp)
        return wilson_K(fixed, P, comps), P

    def excess(lnT):  # increases with T for both kinds
        K = wilson_K(jnp.exp(lnT), fixed, comps)
        return jnp.log(jnp.sum(z * K)) if kind == "bubble" else -jnp.log(jnp.sum(z / K))

    def body(_, b):
        lo, hi = b
        mid = 0.5 * (lo + hi)
        up = excess(mid) > 0
        return jnp.where(up, lo, mid), jnp.where(up, mid, hi)

    lo, hi = jax.lax.fori_loop(0, 80, body, (jnp.log(20.0), jnp.log(3000.0)))
    T = jnp.exp(0.5 * (lo + hi))
    return wilson_K(T, fixed, comps), T


def _saturation(kind, unknown, fixed, z, comps, kij, guess):
    if guess is None:
        K0, s0 = _wilson_start(kind, unknown, fixed, z, comps)
    else:  # continuation from a nearby saturation point
        K0 = guess.w / z if kind == "bubble" else z / guess.w
        s0 = guess.value
    F = _SAT[(kind, unknown)]
    u, info = _solve(F, jnp.concatenate([jnp.log(K0), jnp.log(s0)[None]]), (fixed, z, comps, kij))
    K = jnp.exp(u[:-1])
    w = z * K if kind == "bubble" else z / K
    trivial = jnp.max(jnp.abs(u[:-1])) < 1e-4
    return Saturation(jnp.exp(u[-1]), w, info.converged & ~trivial)


@jax.jit
def bubble_T(P, z, comps, kij=None, guess=None):
    """Bubble temperature at P [Pa] (§ 3.5). `guess`: a nearby Saturation result to start from."""
    return _saturation("bubble", "T", P, z, comps, kij, guess)


@jax.jit
def dew_T(P, z, comps, kij=None, guess=None):
    """Dew temperature at P [Pa] (§ 3.5). `guess`: a nearby Saturation result to start from."""
    return _saturation("dew", "T", P, z, comps, kij, guess)


@jax.jit
def bubble_P(T, z, comps, kij=None, guess=None):
    """Bubble pressure at T [K] (§ 3.5). `guess`: a nearby Saturation result to start from."""
    return _saturation("bubble", "P", T, z, comps, kij, guess)


@jax.jit
def dew_P(T, z, comps, kij=None, guess=None):
    """Dew pressure at T [K] (§ 3.5). `guess`: a nearby Saturation result to start from."""
    return _saturation("dew", "P", T, z, comps, kij, guess)


def flash_h(T, P, z, r, comps, kij=None):
    """Molar enthalpy [J/mol] of feed z at a flash result r (§ 3.5)."""
    hv = pr_h(T, P, r.y, comps, kij, phase="vapor")
    hl = pr_h(T, P, r.x, comps, kij, phase="liquid")
    h1 = pr_h(T, P, z, comps, kij, phase="stable")
    return jnp.where(r.two_phase, r.beta * hv + (1.0 - r.beta) * hl, h1)


@jax.jit
def flash_ph(P, H, z, comps, kij=None, T_lo=150.0, T_hi=1000.0):
    """Flash at P [Pa] and molar enthalpy H [J/mol]: returns (T, FlashResult, converged).

    Newton on T with dH/dT from forward-mode autodiff through flash_pt, safeguarded by bisection
    in [T_lo, T_hi]; H is increasing in T (§ 3.5).
    """

    def h(T):
        return flash_h(T, P, z, flash_pt(T, P, z, comps, kij), comps, kij)

    def body(s):
        T, lo, hi, _, k = s
        f, df = jax.jvp(h, (T,), (jnp.ones_like(T),))
        f = f - H
        lo, hi = jnp.where(f < 0, T, lo), jnp.where(f < 0, hi, T)
        Tn = T - f / df
        Tn = jnp.where((Tn > lo) & (Tn < hi) & jnp.isfinite(Tn), Tn, 0.5 * (lo + hi))
        return Tn, lo, hi, Tn - T, k + 1

    def cond(s):
        return (jnp.abs(s[3]) > 1e-11 * s[0]) & (s[4] < 100)

    T_lo, T_hi = jnp.asarray(T_lo, jnp.float64), jnp.asarray(T_hi, jnp.float64)
    s0 = (0.5 * (T_lo + T_hi), T_lo, T_hi, jnp.inf, 0)
    T = _sg(jax.lax.while_loop(cond, body, _sg(s0))[0])
    f, df = jax.jvp(h, (T,), (jnp.ones_like(T),))
    found = jnp.abs(f - H) <= 1e-9 * (jnp.abs(H) + 1e3)
    # Implicit-function step (tangent -(dh/dtheta)/(dh/dT)); skipped when H is out of range, so a
    # failed call returns the bracket end it stopped at rather than an extrapolated T.
    T = jnp.where(found, T - (h(T) - H) / _sg(df), T)
    r = flash_pt(T, P, z, comps, kij)
    return T, r, r.converged & found
