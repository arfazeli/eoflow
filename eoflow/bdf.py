"""Variable-step, variable-order BDF (orders 1-5) for stiff ODEs and semi-explicit index-1 DAEs.

ODEs: docs/SPEC.md § 2.3. DAEs `M y' = rhs`, `M = diag(1 x n_diff, 0 x rest)`: § 2.1, § 2.4.

Quasi-constant step-size backward-difference form of Shampine & Reichelt (1997), following the
structure of SciPy's `_ivp/bdf.py`, rewritten with fixed shapes for `lax.while_loop`.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import lu_factor, lu_solve

MAX_ORDER = 5
NEWTON_MAXITER = 4
MIN_FACTOR = 0.2
MAX_FACTOR = 10.0
# Pure BDF (kappa = 0). The NDF variant would use KAPPA = [0, -0.1850, -1/9, -0.0823, -0.0415, 0].
KAPPA = jnp.zeros(MAX_ORDER + 1)
GAMMA = jnp.concatenate([jnp.zeros(1), jnp.cumsum(1.0 / jnp.arange(1, MAX_ORDER + 1))])
ALPHA = (1.0 - KAPPA) * GAMMA
ERR_CONST = KAPPA * GAMMA + 1.0 / jnp.arange(1, MAX_ORDER + 2)
_ROWS = jnp.arange(MAX_ORDER + 3)  # D has MAX_ORDER + 3 rows


class BDFResult(NamedTuple):
    t: jax.Array
    y: jax.Array
    success: jax.Array
    n_steps: jax.Array
    n_rejected: jax.Array
    n_f: jax.Array  # rhs evaluations in setup and corrector, not those inside jacfwd
    n_jac: jax.Array
    n_lu: jax.Array


def _rms(x):
    return jnp.sqrt(jnp.mean(x**2))


def _R(order, factor):
    """SciPy compute_R as a 6x6 matrix masked to the leading (order+1) block."""
    i = jnp.arange(1, MAX_ORDER + 1)[:, None]
    j = jnp.arange(1, MAX_ORDER + 1)[None, :]
    M = jnp.zeros((MAX_ORDER + 1, MAX_ORDER + 1)).at[1:, 1:].set((i - 1 - factor * j) / i)
    R = jnp.cumprod(M.at[0].set(1.0), axis=0)
    k = jnp.arange(MAX_ORDER + 1)
    return jnp.where((k[:, None] <= order) & (k[None, :] <= order), R, 0.0)


def _change_D(D, order, factor):
    """Rescale the differences array for a step-size change by `factor` (§ 2.3)."""
    RU = _R(order, factor) @ _R(order, 1.0)
    new = jnp.concatenate([RU.T @ D[: MAX_ORDER + 1], D[MAX_ORDER + 1 :]])
    return jnp.where((_ROWS <= order)[:, None], new, D)


def _initial_step(rhs, t0, y0, f0, tf, p, rtol, atol):
    """Hairer's starting step for order 1 (as SciPy select_initial_step)."""
    scale = atol + rtol * jnp.abs(y0)
    d0, d1 = _rms(y0 / scale), _rms(f0 / scale)
    small = (d0 < 1e-5) | (d1 < 1e-5)
    h0 = jnp.minimum(jnp.where(small, 1e-6, 0.01 * d0 / jnp.where(small, 1.0, d1)), tf - t0)
    f1 = rhs(t0 + h0, y0 + h0 * f0, p)
    d2 = _rms((f1 - f0) / scale) / h0
    dmax = jnp.maximum(d1, d2)
    h1 = jnp.where(
        dmax <= 1e-15, jnp.maximum(1e-6, h0 * 1e-3), jnp.sqrt(0.01 / jnp.maximum(dmax, 1e-300))
    )
    return jnp.minimum(jnp.minimum(100 * h0, h1), tf - t0)


def initial_derivative(rhs, t0, y0, p, n_diff):
    """y'(t0) of a consistent semi-explicit index-1 DAE (§ 2.4).

    x' = f(t0, y0); z' = -g_z^{-1} (g_t + g_x x') from one jvp of g along (1, [x'; 0]).
    """
    f0 = rhs(t0, y0, p)
    if n_diff == y0.size:
        return f0
    xp = f0[:n_diff]

    def g(t, y):
        return rhs(t, y, p)[n_diff:]

    tan_y = jnp.concatenate([xp, jnp.zeros(y0.size - n_diff)])
    _, gdot = jax.jvp(g, (t0, y0), (jnp.ones_like(t0), tan_y))
    g_z = jax.jacfwd(g, argnums=1)(t0, y0)[:, n_diff:]
    return jnp.concatenate([xp, -jnp.linalg.solve(g_z, gdot)])


def _corrector(rhs, t_new, y_pred, c, psi, lu, scale, tol, p, alg=None):
    """Simplified Newton for the BDF system, at most NEWTON_MAXITER iterations (§ 2.3, § 2.4).

    `alg` (None for ODEs) masks the algebraic rows, which are scaled by 1/c: J_g dy = -g.
    """

    def cond(s):
        return (s[0] < NEWTON_MAXITER) & ~s[4] & ~s[5]

    def body(s):
        k, y, d, dn_old, _, _ = s
        f = rhs(t_new, y, p)
        r = c * f - psi - d
        dy = lu_solve(lu, r if alg is None else jnp.where(alg, f, r))
        dn = lax.stop_gradient(_rms(dy / scale))  # decisions only (§ 2.5)
        has_old = k > 0
        rate = dn / jnp.where(has_old, dn_old, 1.0)
        bad = ~jnp.all(jnp.isfinite(f)) | ~jnp.isfinite(dn)
        bad |= has_old & ((rate >= 1) | (rate ** (NEWTON_MAXITER - k) / (1 - rate) * dn > tol))
        y = jnp.where(bad, y, y + dy)
        d = jnp.where(bad, d, d + dy)
        conv = ~bad & ((dn == 0) | (has_old & (rate / (1 - rate) * dn < tol)))
        return k + 1, y, d, dn, conv, bad

    s0 = (0, y_pred, jnp.zeros_like(y_pred), jnp.inf, jnp.array(False), jnp.array(False))
    k, y, d, _, conv, _ = lax.while_loop(cond, body, s0)
    return conv, k, y, d


@partial(jax.jit, static_argnames=("rhs", "n_diff", "max_steps"))
def bdf(
    rhs,
    t0,
    y0,
    tf,
    p,
    *,
    n_diff=None,
    rtol=1e-6,
    atol=1e-8,
    h0=None,
    max_order=5,
    max_steps=100_000,
):
    """Integrate M y' = rhs(t, y, p) from t0 to tf (tf > t0). Returns BDFResult; never raises.

    `n_diff` (static) is the number of differential states (§ 2.1); None means an ODE. For a DAE,
    `y0` must be consistent (g(t0, y0) = 0): call `newton.consistent_init` first (§ 2.4).
    """
    y0 = jnp.asarray(y0, dtype=jnp.float64)
    t0, tf = jnp.asarray(t0, dtype=jnp.float64), jnp.asarray(tf, dtype=jnp.float64)
    n = y0.size
    rtol = jnp.asarray(rtol, dtype=jnp.float64)
    atol = jnp.broadcast_to(jnp.asarray(atol, dtype=jnp.float64), (n,))
    max_order = jnp.clip(jnp.asarray(max_order), 1, MAX_ORDER)
    newton_tol = jnp.maximum(10 * jnp.finfo(jnp.float64).eps / rtol, jnp.minimum(0.03, rtol**0.5))
    # § 2.5: J, h, error norms and step factors carry no tangents (frozen step sequence).
    sg = lax.stop_gradient
    _jac = jax.jacfwd(rhs, argnums=1)
    jac = lambda t, y, p: sg(_jac(t, y, p))
    eye = jnp.eye(n)
    dae = n_diff is not None and n_diff < n
    alg = (jnp.arange(n) >= n_diff) if dae else None  # algebraic rows, § 2.4

    def iter_matrix(c, J):  # M - cJ, algebraic rows scaled by 1/c (§ 2.4)
        return jnp.where(alg[:, None], -J, eye - c * J) if dae else eye - c * J

    if dae:
        yprime = lambda t, y, p: initial_derivative(rhs, t, y, p, n_diff)
        f0 = yprime(t0, y0, p)
    else:
        yprime = rhs
        f0 = rhs(t0, y0, p)
    h = _initial_step(yprime, t0, y0, f0, tf, p, rtol, atol) if h0 is None else jnp.asarray(h0)
    h = sg(h)
    D = jnp.zeros((MAX_ORDER + 3, n)).at[0].set(y0).at[1].set(f0 * h)
    zero = jnp.asarray(0)
    s0 = {
        "t": t0, "D": D, "order": jnp.asarray(1), "h": h, "n_equal": zero, "J": jac(t0, y0, p),
        "lu": (eye, jnp.arange(n, dtype=jnp.int32)), "lu_ok": jnp.array(False),
        "jac_fresh": jnp.array(True), "n_steps": zero, "n_rej": zero, "n_f": jnp.asarray(2),
        "n_jac": jnp.asarray(1), "n_lu": zero, "attempts": zero, "status": zero,
    }  # fmt: skip

    def body(s):
        t, D, order, h = s["t"], s["D"], s["order"], s["h"]
        new = dict(s, attempts=s["attempts"] + 1)
        # Written as ~(h >= ...) so a NaN h (e.g. from _initial_step) also fails at once.
        too_small = ~(h >= 10 * jnp.abs(jnp.nextafter(t, jnp.inf) - t))

        # Clip the last step onto tf.
        over = t + h >= tf
        h_c = jnp.where(over, tf - t, h)
        D = jnp.where(over, _change_D(D, order, h_c / h), D)
        n_equal = jnp.where(over, 0, s["n_equal"])
        lu_ok = s["lu_ok"] & ~over
        h, t_new = h_c, jnp.where(over, tf, t + h_c)

        below = (_ROWS <= order)[:, None]
        y_pred = jnp.sum(jnp.where(below, D, 0.0), axis=0)
        scale = atol + rtol * jnp.abs(y_pred)
        g = jnp.concatenate([GAMMA, jnp.zeros(2)])
        g = jnp.where((_ROWS >= 1) & (_ROWS <= order), g, 0.0)
        psi = g @ D / ALPHA[order]
        c = h / ALPHA[order]
        lu = lax.cond(lu_ok, lambda: s["lu"], lambda: lu_factor(iter_matrix(c, s["J"])))
        n_lu = s["n_lu"] + (~lu_ok).astype(int)

        conv, n_iter, y_new, d = _corrector(
            rhs, t_new, y_pred, c, psi, lu, scale, newton_tol, p, alg
        )
        new.update(n_f=s["n_f"] + n_iter, lu=lu, n_lu=n_lu)

        # Outcome 1: corrector failed with a stale J -> refresh J, retry the same h.
        refresh = ~conv & ~s["jac_fresh"]
        J = lax.cond(refresh, lambda: jac(t_new, y_pred, p), lambda: s["J"])
        # Outcome 2: corrector failed with a fresh J -> halve h.
        halve = ~conv & s["jac_fresh"]
        # Outcome 3/4: converged -> error test.
        safety = 0.9 * (2 * NEWTON_MAXITER + 1) / (2 * NEWTON_MAXITER + n_iter)
        scale_new = atol + rtol * jnp.abs(y_new)
        err = sg(_rms(ERR_CONST[order] * d / scale_new))
        reject = conv & (err > 1)
        accept = conv & (err <= 1)
        # err = 0 gives inf here; the value is never selected and carries no tangent.
        f_rej = jnp.maximum(MIN_FACTOR, safety * err ** (-1.0 / (order + 1)))
        shrink = jnp.where(halve, 0.5, f_rej)

        # Accepted step: update differences (SciPy D update), then maybe change order and h.
        Da = D.at[order + 2].set(d - D[order + 1]).at[order + 1].set(d)
        upto = (_ROWS <= order + 1)[:, None]
        csum = jnp.flip(jnp.cumsum(jnp.flip(jnp.where(upto, Da, 0.0), 0), 0), 0)
        Da = jnp.where(below, csum, Da)
        n_eq_a = n_equal + 1
        err_m = jnp.where(order > 1, _rms(ERR_CONST[order - 1] * Da[order] / scale_new), jnp.inf)
        err_p = jnp.where(
            order < max_order, _rms(ERR_CONST[order + 1] * Da[order + 2] / scale_new), jnp.inf
        )
        norms = sg(jnp.stack([err_m, err, err_p]))
        factors = norms ** (-1.0 / (order + jnp.arange(3)))
        select = n_eq_a >= order + 1
        order_a = jnp.where(select, order + jnp.argmax(factors) - 1, order)
        f_acc = jnp.minimum(MAX_FACTOR, safety * jnp.max(factors))
        Da = jnp.where(select, _change_D(Da, order_a, f_acc), Da)

        changed_h = halve | reject | (accept & select)
        new.update(
            t=jnp.where(accept, t_new, t),
            D=jnp.where(accept, Da, jnp.where(halve | reject, _change_D(D, order, shrink), D)),
            order=jnp.where(accept, order_a, order),
            h=jnp.where(accept & select, h * f_acc, jnp.where(halve | reject, h * shrink, h)),
            n_equal=jnp.where(changed_h, 0, jnp.where(accept, n_eq_a, n_equal)),
            J=J,
            lu_ok=lu_ok & ~changed_h & ~refresh,
            # A non-finite J stays non-fresh after halving, so the next failure re-evaluates
            # it at the new (smaller-step) prediction instead of reusing it until h underflows.
            jac_fresh=jnp.where(
                accept,
                False,
                jnp.where(halve, jnp.all(jnp.isfinite(s["J"])), s["jac_fresh"] | refresh),
            ),
            n_steps=s["n_steps"] + accept.astype(int),
            n_rej=s["n_rej"] + (halve | reject).astype(int),
            n_jac=s["n_jac"] + refresh.astype(int),
        )
        new["status"] = jnp.where(accept & (t_new >= tf), 1, 0)
        out_of_steps = (new["attempts"] >= max_steps) & (new["status"] != 1)
        new["status"] = jnp.where(too_small | out_of_steps, -1, new["status"])
        # A too-small step leaves the state untouched apart from the failure flag.
        return jax.tree.map(lambda a, b: jnp.where(too_small, a, b), dict(s, status=-1), new)

    s = lax.while_loop(lambda s: s["status"] == 0, body, s0)
    return BDFResult(
        s["t"],
        s["D"][0],
        s["status"] == 1,
        s["n_steps"],
        s["n_rej"],
        s["n_f"],
        s["n_jac"],
        s["n_lu"],
    )
