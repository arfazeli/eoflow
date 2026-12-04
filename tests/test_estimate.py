"""Steady-state sensitivities (docs/SPEC.md § 5.1) vs a closed form, central differences of an
independent SciPy model, and the degree-zero homogeneity of the Williams-Otto ROI."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_flowsheet import P0, S_PURGE, VK, XI, S, h_cp, recycle
from test_williams_otto import reference

from benchmarks import williams_otto as wo
from eoflow.estimate import implicit_jacobian, steady_grad
from eoflow.flowsheet import assemble
from eoflow.newton import newton

X_INT = (0.06, 6.3, 0.2, 20.0, 40.0)  # interior point of S52


def test_recycle_derivatives_vs_closed_form():
    """d(recycle flows)/d(feed flow, purge fraction) vs the derivative of the closed form."""
    residual, u0, unpack, feeds = assemble(*recycle(), h_cp)

    def res(u, a):
        F0, s = a
        f = {**feeds, "feed": S(300.0, P0, jnp.stack([F0, 0.0]))}
        return residual(u, f, {"SPL": {"s": s}})

    a = (jnp.float64(1.0), jnp.float64(S_PURGE))
    u, info = newton(res, u0, (a,))
    assert bool(info.converged)

    def flows(u):
        S_ = unpack(u)[0]
        return jnp.stack([S_["mix"].n[0], S_["rx"].n[0], S_["rx"].n[1]])

    def closed(F0, s):  # tests/test_flowsheet.py::closed_form with F0 and s as arguments
        k = 1.0 / (1.0 + VK)
        A_in = F0 / (1 - (1 - s) * XI[0] * k)
        return jnp.stack([A_in, k * A_in, (1 - k) * A_in / (1 - (1 - s) * XI[1])])

    du = implicit_jacobian(res, u, a)
    dflows = jax.jacfwd(flows)(u)
    got = np.stack([dflows @ du[0], dflows @ du[1]], axis=1)
    ref = np.stack(jax.jacfwd(closed, argnums=(0, 1))(*a), axis=1)
    err = float(np.max(np.abs(got - ref) / np.abs(ref)))
    print(f"recycle: d(flows)/d(F0, s) vs closed form {err:.1e}")
    assert err < 1e-10


# Williams-Otto ------------------------------------------------------------------------------


def roi_ref(x):
    """ROI (S46) from the independent fsolve effluent; product, purge, waste by hand (S49-S51)."""
    V, _, eta, FA, FB = x
    A, B, C, E, P, G = F = reference(x)
    FP, Fpurge, m = P - 0.1 * E, eta * (A + B + C + 1.1 * E), V * 50.0
    num = 2207 * FP + 50 * Fpurge - 168 * FA - 252 * FB - 2.22 * F.sum() - 84 * G - 60 * m
    return num / (600 * m) * 100


def ref_outputs(x):
    return np.concatenate([reference(x), [roi_ref(x)]])


def central(g, x, rel):
    x = np.asarray(x, float)
    cols = []
    for j in range(x.size):
        h = rel * abs(x[j])
        e = np.zeros_like(x)
        e[j] = h
        cols.append((g(x + e) - g(x - e)) / (2 * h))
    return np.stack(cols, axis=1)


def col_err(got, ref):
    """Max over columns of ||got_j - ref_j||_inf / ||ref_j||_inf, separately for flows and ROI."""
    d = np.abs(got - ref)
    flows = np.max(np.max(d[:6], 0) / np.max(np.abs(ref[:6]), 0))
    roi = np.max(d[6] / np.abs(ref[6]))
    return float(flows), float(roi)


@pytest.fixture(scope="module")
def wo_problem():
    residual, u0, unpack = wo.decision_problem(X_INT)
    # ponytail: the uniform guess has cond(J) ~ 1e17 (every stream at the feed T); a feed-T
    # change then blows up the first step. Start every solve from the converged base point
    # instead (cond(J) ~ 1e3 there); each perturbed side still converges on its own.
    kw = {"rtol": 1e-13, "atol": 1e-14}
    u_base, info = newton(residual, u0, (jnp.asarray(X_INT, jnp.float64),), **kw)
    assert bool(info.converged)

    def solve(x):
        u, info = newton(residual, u_base, (jnp.asarray(x, jnp.float64),), **kw)
        assert bool(info.converged)
        return u

    def outputs(u, x):
        return jnp.concatenate([unpack(u, x)["eff"].n, wo.roi_x(unpack, u, x)[None]])

    return residual, unpack, solve, outputs


def total_derivative(wo_problem, x):
    residual, _, solve, outputs = wo_problem
    x = jnp.asarray(x, jnp.float64)
    u = solve(x)
    du = implicit_jacobian(residual, u, x)
    gu, gx = jax.jacfwd(outputs, argnums=(0, 1))(u, x)
    return u, np.asarray(gu @ du + gx), np.asarray(gx)


@pytest.mark.slow  # compiles the Williams-Otto Jacobian
def test_williams_otto_derivatives_vs_independent_fd(wo_problem):
    _, _, solve, outputs = wo_problem
    _, got, _ = total_derivative(wo_problem, X_INT)

    ref = central(ref_outputs, X_INT, 1e-4)
    fl, r = col_err(got, ref)
    print(f"d(effluent, ROI)/dx vs FD of fsolve model: flows {fl:.1e}, ROI {r:.1e}")
    assert fl < 1e-6 and r < 1e-6

    def eo(x):  # each side converged separately from the base solution
        return np.asarray(outputs(solve(x), jnp.asarray(x)))

    fl, r = col_err(got, central(eo, X_INT, 1e-4))
    print(f"d(effluent, ROI)/dx vs FD of separate eoflow solves: flows {fl:.1e}, ROI {r:.1e}")
    assert fl < 1e-6 and r < 1e-6


@pytest.mark.slow
@pytest.mark.parametrize("x", [X_INT, wo.X_OPT])
def test_adjoint_equals_forward_and_scale_direction_is_flat(wo_problem, x):
    residual, unpack, _, _ = wo_problem
    u, fwd, explicit = total_derivative(wo_problem, x)
    x = jnp.asarray(x, jnp.float64)
    f, adj = steady_grad(lambda u, x: wo.roi_x(unpack, u, x), residual, u, x)
    # Relative to the explicit partial: at X_OPT the total gradient itself is ~0 (optimum).
    rel = float(jnp.max(jnp.abs(adj - fwd[6])) / np.max(np.abs(explicit[6])))
    d = x * jnp.array([1.0, 0.0, 0.0, 1.0, 1.0])
    flat = float(jnp.abs(adj @ d) / (jnp.linalg.norm(adj) * jnp.linalg.norm(d)))
    print(f"x={tuple(map(float, x))}: ROI {float(f):.5f}, |grad| {float(jnp.linalg.norm(adj)):.1e}, "
          f"adjoint vs forward {rel:.1e}, common-scale cosine {flat:.1e}")  # fmt: skip
    assert rel < 1e-12
    assert flat < 1e-8
