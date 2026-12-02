"""Isothermal vapour-liquid flash with Peng-Robinson (docs/SPEC.md § 3.3). SI units (§ 1)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from eoflow.newton import newton
from eoflow.thermo import pr_lnphi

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

    Newton safeguarded by bisection. Needs max K > 1 > min K; otherwise the bound on the open
    side is +-1e6 and the result is a large |beta| (one phase).
    """
    km1 = K - 1.0
    kmax, kmin = jnp.max(K), jnp.min(K)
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

    def body(s):
        lnW, _, k = s
        new = d - lnphi(jnp.exp(lnW) / jnp.sum(jnp.exp(lnW)))
        return new, jnp.max(jnp.abs(new - lnW)), k + 1

    def cond(s):
        lnW, change, k = s
        w = jnp.exp(lnW) / jnp.sum(jnp.exp(lnW))
        trivial = jnp.max(jnp.abs(w - z)) < 1e-6
        return (change > 1e-12) & (k < max_iter) & ~trivial

    lnW, _, _ = lax.while_loop(cond, body, (jnp.log(W0), jnp.inf, 0))
    W = jnp.exp(lnW)
    w = W / jnp.sum(W)
    tm = 1.0 + jnp.sum(W * (lnW + lnphi(w) - d - 1.0))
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


def _two_phase(T, P, z, K0, comps, kij):
    def ss_body(s):
        lnK, _, k = s
        x, y, _ = _split(jnp.concatenate([lnK, rachford_rice(z, jnp.exp(lnK))[None]]), z)
        ll = pr_lnphi(T, P, x / jnp.sum(x), comps, kij, phase="liquid")[0]
        lv = pr_lnphi(T, P, y / jnp.sum(y), comps, kij, phase="vapor")[0]
        new = ll - lv
        return new, jnp.max(jnp.abs(new - lnK)), k + 1

    lnK, _, _ = lax.while_loop(
        lambda s: (s[1] > 1e-4) & (s[2] < 20), ss_body, (jnp.log(K0), jnp.inf, 0)
    )
    u0 = jnp.concatenate([lnK, rachford_rice(z, jnp.exp(lnK))[None]])
    args = (T, P, z, comps, kij)
    u, info = newton(_residual, _sg(u0), _sg(args), rtol=1e-13, atol=1e-13)
    # Implicit-function step: value u, tangent -J^-1 dF/dtheta (§ 3.3).
    u = _sg(u)
    J = _sg(jax.jacfwd(_residual)(u, *args))
    u = u - jnp.linalg.solve(J, _residual(u, *args))
    x, y, beta = _split(u, z)
    ok = info.converged & (beta > 0.0) & (beta < 1.0) & jnp.all(jnp.isfinite(u))
    return beta, x, y, ok, info.converged


@jax.jit
def flash_pt(T, P, z, comps, kij=None):
    """Isothermal flash of feed z (all z_i > 0) at T [K], P [Pa]. Returns FlashResult."""
    lnphi_z, Zs = pr_lnphi(T, P, z, comps, kij, phase="stable")
    d = jnp.log(z) + lnphi_z
    K = wilson_K(T, P, comps)
    tm_v, w_v, triv_v = _trial(T, P, z, d, z * K, comps, kij)
    tm_l, w_l, triv_l = _trial(T, P, z, d, z / K, comps, kij)
    tm_v = jnp.where(triv_v, 0.0, tm_v)
    tm_l = jnp.where(triv_l, 0.0, tm_l)
    unstable = jnp.minimum(tm_v, tm_l) < -TM_TOL
    K0 = jnp.where(tm_v < tm_l, w_v / z, z / w_l)

    beta2, x2, y2, two, conv2 = lax.cond(
        unstable,
        lambda: _two_phase(T, P, z, K0, comps, kij),
        lambda: (jnp.asarray(0.0), z, z, jnp.array(False), jnp.array(True)),
    )
    # One phase: vapour if the stable root is the vapour root of three, else by T > sum z Tc.
    _, Zl = pr_lnphi(T, P, z, comps, kij, phase="liquid")
    _, Zv = pr_lnphi(T, P, z, comps, kij, phase="vapor")
    vap = jnp.where(Zv > Zl, Zs == Zv, T > z @ comps.Tc)
    beta1 = jnp.where(vap, 1.0, 0.0)
    return FlashResult(
        jnp.where(two, beta2, beta1),
        jnp.where(two, x2, z),
        jnp.where(two, y2, z),
        two,
        jnp.where(unstable, conv2, True),
    )
