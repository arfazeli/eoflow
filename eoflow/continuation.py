"""Pseudo-arclength continuation of F(u, lam) = 0 and linear stability (docs/SPEC.md § 2.6)."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from eoflow.newton import newton


class Branch(NamedTuple):
    u: jax.Array  # (m, n) solutions in the order traced
    lam: jax.Array  # (m,)
    dlam: jax.Array  # (m,) lam component of the unit tangent; its sign changes at a fold
    fold_u: jax.Array  # (k, n) turning points
    fold_lam: jax.Array  # (k,)
    success: bool  # the branch was followed until lam left the interval


def continuation(F, u0, lam0, lam_end, *, u_scale=1.0, lam_scale=1.0, ds=0.05, ds_min=1e-7,
                 ds_max=0.5, max_steps=1000, cos_min=0.9, **newton_kw):  # fmt: skip
    """Follow the solutions of F(u, lam) = 0 from the guess u0 at lam0, first towards lam_end.

    Stops when lam leaves the interval between lam0 and lam_end, with the last point on its end.
    Steps `ds` are in the norm sqrt(mean((du / u_scale)^2) + (dlam / lam_scale)^2). A step is
    halved if Newton fails or the tangent turns by more than acos(cos_min), which also guards
    against jumping to another branch. Below ds_min, or after max_steps, `success` is False. A
    Python loop around compiled steps; F is compiled once per call.
    """
    u0 = jnp.asarray(u0, jnp.float64)
    n = u0.size
    scale = jnp.append(jnp.broadcast_to(jnp.asarray(u_scale, jnp.float64), n), lam_scale)
    metric = jnp.append(jnp.full(n, 1.0 / n), 1.0)
    dot = lambda a, b: jnp.sum(metric * a * b)
    f = lambda w: F(w[:n] * scale[:n], w[n] * scale[n])

    def extended(w, row, c, w_ref, s):  # F = 0 on the plane <c, w - w_ref> = s
        return jnp.append(row * f(w), dot(c, w - w_ref) - s)

    @jax.jit
    def linearize(w, c):
        """Unit tangent with <c, t> > 0, and the row scaling of § 4.3 at w."""
        J = jax.jacfwd(f)(w)
        row = 1.0 / jnp.maximum(jnp.max(jnp.abs(J), axis=1), 1e-300)
        A = jnp.concatenate([row[:, None] * J, (metric * c)[None]])
        t = jnp.linalg.solve(A, jnp.zeros(n + 1).at[n].set(1.0))
        return t / jnp.sqrt(dot(t, t)), row

    def correct(w, t, row, s):
        return newton(extended, w + s * t, (row, t, w, s), **newton_kw)

    def fold(w, t, row, s, t_end):
        """Zero of the tangent's lam component on (0, s), by regula falsi (Illinois)."""
        a, fa, b, fb = 0.0, float(t[n]), s, float(t_end[n])
        for _ in range(40):
            x = (a * fb - b * fa) / (fb - fa)
            v, info = correct(w, t, row, x)
            fx = float(linearize(v, t)[0][n])
            if not info.converged or abs(fx) < 1e-7:  # the error in lam is of order fx^2
                break
            if fx * fb < 0:
                a, fa = b, fb
            else:
                fa *= 0.5
            b, fb = x, fx
        return v, bool(info.converged)

    lo, hi = sorted((lam0 / lam_scale, lam_end / lam_scale))
    e = jnp.zeros(n + 1).at[n].set(1.0)  # the plane lam = constant
    w = jnp.append(u0, lam0) / scale
    _, row = linearize(w, e)
    w, info = newton(extended, w, (row, e, w, 0.0), **newton_kw)
    t, row = linearize(w, e if lam_end > lam0 else -e)
    points, slopes, folds, success = [w], [t[n]], [], False
    ok = bool(info.converged)
    for _ in range(max_steps if ok else 0):
        new, info = correct(w, t, row, ds)
        accept = bool(info.converged)
        if accept:
            t_new, row_new = linearize(new, t)
            turn = float(dot(t, t_new))
            accept = turn > cos_min
        if not accept:
            ds *= 0.5
            if ds < ds_min:
                break
            continue
        if t[n] * t_new[n] < 0:
            at, found = fold(w, t, row, ds, t_new)
            if not found:
                break
            folds.append(at)
        if not lo <= new[n] <= hi:
            # End on the bound; a fold beyond it does not belong to the branch.
            folds = [v for v in folds if lo <= v[n] <= hi]
            end = jnp.clip(new[n], lo, hi)
            start = w + (end - w[n]) / (new[n] - w[n]) * (new - w)
            new, info = newton(extended, start, (row, e, start.at[n].set(end), 0.0), **newton_kw)
            success = bool(info.converged)
            if success:
                points.append(new)
                slopes.append(linearize(new, t)[0][n])
            break
        w, t, row = new, t_new, row_new
        points.append(w)
        slopes.append(t[n])
        if turn > 1.0 - 0.2 * (1.0 - cos_min):
            ds = min(1.5 * ds, ds_max)
    points = jnp.stack(points) * scale
    folds = jnp.reshape(jnp.array(folds), (-1, n + 1)) * scale
    return Branch(
        points[:, :n], points[:, n], jnp.stack(slopes), folds[:, :n], folds[:, n], success
    )


@partial(jax.jit, static_argnames=("F", "n_diff"))
def growth_rate(F, u, lam, n_diff=None):
    """Largest real part of the eigenvalues of dF/du at a solution: negative if it is stable.

    For a DAE (§ 1) the first `n_diff` rows of F are du/dt and the others algebraic, which are
    eliminated. F must not be scaled. The eigenvalues are only available on the CPU.
    """
    J = jax.jacfwd(F)(u, lam)
    d = u.size if n_diff is None else n_diff
    A = J[:d, :d] - J[:d, d:] @ jnp.linalg.solve(J[d:, d:], J[d:, :d])
    return jnp.max(jnp.linalg.eigvals(A).real)
