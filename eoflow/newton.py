"""Damped Newton with Jacobian/LU reuse and consistent DAE initialization (docs/SPEC.md § 2.2)."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import lu_factor, lu_solve


class NewtonInfo(NamedTuple):
    converged: jax.Array  # bool
    n_iter: jax.Array  # Newton steps taken
    n_jac: jax.Array  # Jacobian evaluations, each followed by one LU factorization
    res_norm: jax.Array  # ‖F(u)‖₂ at return


def wnorm(v, u, rtol, atol):
    """Weighted RMS norm of SPEC § 2.2, shared with the integrator."""
    return jnp.sqrt(jnp.mean((v / (atol + rtol * jnp.abs(u))) ** 2))


_STATIC = ("F", "rtol", "atol", "max_iter", "reuse_jac", "theta_max", "lam_min")


@partial(jax.jit, static_argnames=_STATIC)
def newton(
    F,
    u0,
    args=(),
    *,
    rtol=1e-10,
    atol=1e-12,
    max_iter=50,
    reuse_jac=True,
    theta_max=0.1,  # 0.5 measured 3-4x more iterations (sqrt test: 32 vs 10)
    lam_min=1e-4,
):
    """Solve F(u, *args) = 0 from u0. Returns (u, NewtonInfo); never raises."""
    u0 = jnp.asarray(u0, dtype=jnp.float64)
    n = u0.size

    def res(u):
        return F(u, *args)

    def decreases(u_new, fn, lam):
        f_new = res(u_new)
        fn_new = jnp.linalg.norm(f_new)
        return jnp.all(jnp.isfinite(f_new)) & (fn_new <= (1.0 - 1e-4 * lam) * fn)

    def fresh_step(u, f, fn):
        # Refresh J, refactor, take the full step if converged, else backtrack (§ 2.2).
        lu = lu_factor(jax.jacfwd(res)(u))
        d = lu_solve(lu, -f)
        dn = wnorm(d, u, rtol, atol)
        conv = jnp.isfinite(dn) & (dn <= 1.0)

        def ls_cond(c):
            lam, ok = c
            return ~ok & (lam >= lam_min)

        def ls_body(c):
            lam = c[0] * 0.5
            return lam, (lam >= lam_min) & decreases(u + lam * d, fn, lam)

        lam, ok = lax.while_loop(ls_cond, ls_body, (1.0, conv | decreases(u + d, fn, 1.0)))
        ok = ok & jnp.isfinite(dn)
        u_new = jnp.where(ok, u + lam * d, u)
        # Norm of the step actually taken (damped), used as the contraction reference.
        return u_new, lu, lam * dn, conv, ~ok

    def body(s):
        u, lu, has_lu, dprev, k, nj, _, _ = s
        f = res(u)
        fn = jnp.linalg.norm(f)

        def fresh(_):
            u_new, lu_new, dn, conv, fail = fresh_step(u, f, fn)
            return u_new, lu_new, dn, conv, fail, nj + 1

        if not reuse_jac:
            u_new, lu_new, dn, conv, fail, nj_new = fresh(None)
        else:
            d_s = lu_solve(lu, -f)
            dn_s = wnorm(d_s, u, rtol, atol)
            conv_s = jnp.isfinite(dn_s) & (dn_s <= 1.0)
            # A stale step is used only if it contracts (§ 2.2): then the remaining error
            # theta / (1 - theta) * dn_s is bounded and conv_s means the tolerance is met.
            contracts = dn_s <= theta_max * dprev
            use_stale = (
                has_lu & jnp.isfinite(dn_s) & contracts & (conv_s | decreases(u + d_s, fn, 1.0))
            )

            def stale(_):
                return u + d_s, lu, dn_s, conv_s, jnp.array(False), nj

            u_new, lu_new, dn, conv, fail, nj_new = lax.cond(use_stale, stale, fresh, None)
        return u_new, lu_new, jnp.array(True), dn, k + 1, nj_new, conv, fail

    def cond(s):
        k, conv, fail = s[4], s[6], s[7]
        return ~conv & ~fail & (k < max_iter)

    lu0 = (jnp.eye(n), jnp.arange(n, dtype=jnp.int32))
    s0 = (u0, lu0, jnp.array(False), jnp.inf, 0, 0, jnp.array(False), jnp.array(False))
    u, _, _, _, k, nj, conv, _ = lax.while_loop(cond, body, s0)
    # A final step within tolerance is taken without a residual check; converged also needs a
    # finite residual at the returned point (§ 2.2), e.g. not on a failed flash.
    f = res(u)
    conv = conv & jnp.all(jnp.isfinite(f))
    return u, NewtonInfo(conv, jnp.asarray(k), jnp.asarray(nj), jnp.linalg.norm(f))


def consistent_init(rhs, t0, y0, p, n_diff, **newton_kw):
    """Solve g(t0, x0, z, p) = 0 for z with x0 = y0[:n_diff] fixed (§ 1 DAE form, § 2.1)."""
    y0 = jnp.asarray(y0, dtype=jnp.float64)
    if n_diff == y0.size:
        zero = jnp.asarray(0)
        return y0, NewtonInfo(jnp.array(True), zero, zero, jnp.asarray(0.0))
    x0 = y0[:n_diff]
    # A fresh partial recompiles `newton` on every call; acceptable for one-off initialization.
    g = partial(_algebraic_residual, rhs=rhs, n_diff=n_diff)
    z, info = newton(g, y0[n_diff:], (t0, x0, p), **newton_kw)
    return jnp.concatenate([x0, z]), info


def _algebraic_residual(z, t0, x0, p, *, rhs, n_diff):
    return rhs(t0, jnp.concatenate([x0, z]), p)[n_diff:]
