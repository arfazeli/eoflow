"""Steady-state sensitivities by the implicit function theorem (docs/SPEC.md § 5.1)."""

import jax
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
