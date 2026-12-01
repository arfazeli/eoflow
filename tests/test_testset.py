import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from benchmarks.testset import PROBLEMS

NAMES = list(PROBLEMS)


@pytest.mark.parametrize("name", NAMES)
def test_shapes_and_jit(name):
    pb = PROBLEMS[name]
    f = jax.jit(pb.rhs)(pb.t0, pb.y0, pb.p)
    assert f.shape == pb.y0.shape and f.dtype == jnp.float64
    assert pb.y_ref.shape == pb.y0.shape


@pytest.mark.parametrize("name", NAMES)
def test_consistent_initial_values(name):
    pb = PROBLEMS[name]
    g0 = pb.rhs(pb.t0, pb.y0, pb.p)[pb.n_diff :]
    assert np.all(np.abs(g0) <= 1e-14)
    g_ref = pb.rhs(pb.tf, pb.y_ref, pb.p)[pb.n_diff :]
    assert np.all(np.abs(g_ref) <= 1e-10 * np.max(np.abs(pb.y_ref)))


@pytest.mark.parametrize("name", NAMES)
def test_jacobian_vs_fd(name):
    pb = PROBLEMS[name]
    jac = jax.jacfwd(pb.rhs, argnums=1)
    for y in (pb.y0, pb.y_ref):
        y = np.asarray(y)
        j_ad = np.asarray(jac(pb.t0, y, pb.p))
        j_fd = np.empty_like(j_ad)
        for j in range(y.size):
            h = 1e-6 * max(abs(y[j]), 1e-3)
            e = np.zeros_like(y)
            e[j] = h
            fp = np.asarray(pb.rhs(pb.t0, y + e, pb.p))
            fm = np.asarray(pb.rhs(pb.t0, y - e, pb.p))
            j_fd[:, j] = (fp - fm) / (2 * h)
        assert np.max(np.abs(j_ad - j_fd)) <= 1e-6 * max(1.0, np.max(np.abs(j_ad)))


# Closed-form elimination of algebraic states, written here independently of testset.py.
ELIMINATE = {
    "rober_dae": lambda x, p: jnp.array([1.0 - x[0] - x[1]]),
    "akzo": lambda x, p: jnp.array([p[6] * x[0] * x[3]]),
}


@pytest.mark.parametrize("name", NAMES)
def test_reference_vs_scipy_radau(name):
    pb = PROBLEMS[name]
    nd = pb.n_diff
    elim = ELIMINATE.get(name, lambda x, p: jnp.zeros(0))

    def ode(t, x):
        return pb.rhs(t, jnp.concatenate([x, elim(x, pb.p)]), pb.p)[:nd]

    f = jax.jit(ode)
    jac = jax.jit(jax.jacfwd(ode, argnums=1))
    atol = 1e-14 if name.startswith("rober") else 1e-12
    sol = solve_ivp(
        lambda t, x: np.asarray(f(t, x)),
        (pb.t0, pb.tf),
        np.asarray(pb.y0[:nd]),
        method="Radau",
        rtol=1e-10,
        atol=atol,
        jac=lambda t, x: np.asarray(jac(t, x)),
    )
    assert sol.success
    x = jnp.asarray(sol.y[:, -1])
    y = np.asarray(jnp.concatenate([x, elim(x, pb.p)]))
    ref = np.asarray(pb.y_ref)
    err = np.max(np.abs(y - ref) / np.abs(ref))
    print(f"{name}: max rel err {err:.2e}")
    assert np.all(np.abs(y - ref) <= 1e-6 * np.abs(ref))
