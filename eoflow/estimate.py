"""Steady-state sensitivities (docs/SPEC.md § 5.1); least squares and Fisher intervals (§ 5.2)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.linalg import lu_factor, lu_solve


def implicit_jacobian(residual, u, args):
    """du*/dargs = -J_u^{-1} J_p at a converged root of residual(u, args) = 0 (§ 5.1).

    `args` is any pytree; the result has its structure, each leaf of shape
    (u.size, *leaf.shape). One LU of J_u serves every parameter.
    """
    lu = lu_factor(jax.jacfwd(residual)(u, args))
    Jp = jax.jacfwd(residual, argnums=1)(u, args)

    def solve(J):
        return -lu_solve(lu, J.reshape(J.shape[0], -1)).reshape(J.shape)

    return jax.tree.map(solve, Jp)


def steady_grad(objective, residual, u, args):
    """(f, df/dargs) for f = objective(u, args) along the root u*(args) of the residual (§ 5.1).

    Forward form: df/dp = f_p + f_u du*/dp (n_p linear solves, `implicit_jacobian`).
    Adjoint form, used here: df/dp = f_p - lambda^T J_p with J_u^T lambda = f_u^T (one solve).
    """
    f, (fu, fp) = jax.value_and_grad(objective, argnums=(0, 1))(u, args)
    lam = lu_solve(lu_factor(jax.jacfwd(residual)(u, args)), fu, trans=1)
    (rp,) = jax.vjp(lambda a: residual(u, a), args)[1](lam)
    return f, jax.tree.map(lambda a, b: a - b, fp, rp)


class LMInfo(NamedTuple):
    converged: bool
    n_iter: int  # Jacobian evaluations after the first
    cost: float  # 0.5 ||r||^2 at return
    jac: jax.Array  # J at the returned theta


def levenberg_marquardt(resid, theta0, *, jac=None, tol=1e-10, max_iter=100):
    """Minimize 0.5 ||resid(theta)||^2 by Levenberg-Marquardt with Marquardt scaling (§ 5.2).

    Step: (J^T J + mu diag(J^T J)) delta = -J^T r; mu shrinks 3x on an accepted step and grows
    10x on a rejected one. Converged when the proposed step is small,
    ||delta|| <= tol (||theta|| + tol), or r is orthogonal to the columns of J,
    max_j |J_j . r| / (||J_j|| ||r||) <= tol. A Python loop: `resid` and `jac` (default
    jacfwd) should be jitted by the caller. Never raises.
    """
    jac = jac or jax.jacfwd(resid)
    th = jnp.asarray(theta0, jnp.float64)
    r, J = resid(th), jac(th)
    cost, mu = 0.5 * float(r @ r), 1e-3
    for it in range(max_iter):
        g, A = J.T @ r, J.T @ J
        cos = jnp.max(jnp.abs(g) / (jnp.linalg.norm(J, axis=0) * jnp.linalg.norm(r) + 1e-300))
        if not jnp.isfinite(cost) or cos <= tol:
            return th, LMInfo(bool(jnp.isfinite(cost)), it, cost, J)
        delta = jnp.linalg.solve(A + mu * jnp.diag(jnp.diag(A)), -g)
        r_new = resid(th + delta)
        cost_new = 0.5 * float(r_new @ r_new)
        small = float(jnp.linalg.norm(delta)) <= tol * (float(jnp.linalg.norm(th)) + tol)
        if cost_new < cost:
            th, r, cost, mu = th + delta, r_new, cost_new, mu / 3
            J = jac(th)
        else:
            mu *= 10
        if small:
            return th, LMInfo(True, it + 1, cost, J)
    return th, LMInfo(False, max_iter, cost, J)


Z975 = 1.959963984540054  # standard normal 0.975 quantile (scipy.stats.norm.ppf(0.975))


def fisher_ci(J, sigma, z=Z975):
    """(cov, half_width) of the Fisher approximation with known noise sigma (§ 5.2).

    I = J^T J / sigma^2, cov = I^{-1} (by SVD of J / sigma), half-width z sqrt(diag cov);
    the default z gives two-sided 95 % intervals.
    """
    _, s, Vt = jnp.linalg.svd(J / sigma, full_matrices=False)
    cov = (Vt.T / s**2) @ Vt
    return cov, z * jnp.sqrt(jnp.diag(cov))
