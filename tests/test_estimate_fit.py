"""Least squares through the integrator, Fisher intervals and coverage (docs/SPEC.md § 5.2), vs
SciPy Radau (data, Jacobian) and scipy.optimize.least_squares (fitter)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.stats import binom, chi2

from benchmarks import wo_batch as wb
from eoflow.estimate import fisher_ci, levenberg_marquardt

THETA = np.asarray(wb.THETA_TRUE)
THETA0 = THETA + np.r_[0.5, 0.5, 0.5, 0.1 * THETA[3:]]
NU = np.asarray(wb.NU)


def predict_ref(theta):
    """The batch model written in NumPy, solved by SciPy Radau (no eoflow)."""
    out = []
    for T, ts in zip(wb.T_RUNS, wb.T_OBS):
        k = np.exp(theta[:3] - theta[3:] * (1 / T - 1 / wb.T_REF))

        def f(t, x, k=k):
            xA, xB, xC, _, xP, _ = x
            return NU.T @ (k * np.array([xA * xB, xB * xC, xP * xC]))

        sol = solve_ivp(f, (0.0, ts[-1]), wb.X0, method="Radau", t_eval=ts, rtol=1e-12,
                        atol=1e-14)  # fmt: skip
        assert sol.success
        out.append(sol.y.T.ravel())
    return np.concatenate(out)


@pytest.fixture(scope="module")
def model():
    P = jax.jit(wb.predict)
    J = jax.jit(jax.jacfwd(wb.predict))
    res = jax.jit(lambda t, y: (P(t) - y) / wb.SIGMA)  # data as an argument: one compile
    jac = jax.jit(lambda t: J(t) / wb.SIGMA)
    return res, jac, predict_ref(THETA)


def fit(model, y):
    res, jac, _ = model
    return levenberg_marquardt(lambda t: res(t, y), THETA0, jac=jac)


def test_lm_equals_scipy_least_squares():
    t = np.linspace(0.0, 4.0, 30)
    y = 2.0 * np.exp(-0.7 * t) + 0.01 * np.random.default_rng(1).standard_normal(t.size)

    def r(p):
        return p[0] * jnp.exp(-p[1] * t) - y

    th, info = levenberg_marquardt(jax.jit(r), np.array([1.0, 0.2]))
    ref = least_squares(lambda p: np.asarray(r(p)), [1.0, 0.2], method="lm", xtol=1e-15,
                        ftol=1e-15, gtol=1e-15).x  # fmt: skip
    assert info.converged
    assert float(np.max(np.abs(np.asarray(th) - ref) / np.abs(ref))) < 1e-8


@pytest.mark.slow  # compiles jacfwd through bdf
def test_design_rank_and_jacobian_vs_scipy_fd():
    Jt = np.asarray(jax.jacfwd(lambda t: wb.predict(t, rtol=1e-10, atol=1e-12))(THETA))
    s = np.linalg.svd(Jt / wb.SIGMA, compute_uv=False)
    print(f"design: singular values {np.array2string(s, precision=3)}, cond {s[0] / s[-1]:.1f}")
    assert np.linalg.matrix_rank(Jt / wb.SIGMA) == 6 and s[0] / s[-1] <= 1e8

    h = 1e-6 * np.maximum(np.abs(THETA), 1.0)
    fd = np.stack([(predict_ref(THETA + h[j] * e) - predict_ref(THETA - h[j] * e)) / (2 * h[j])
                   for j, e in enumerate(np.eye(6))], 1)  # fmt: skip
    err = np.max(np.abs(Jt - fd), 0) / np.max(np.abs(fd), 0)
    print(
        f"jacfwd through bdf vs FD of SciPy Radau, per column: {np.array2string(err, precision=1)}"
    )
    assert np.max(err) <= 1e-5


@pytest.mark.slow
def test_noiseless_recovery_and_scipy_fitter(model):
    res, jac, y = model
    th, info = fit(model, y)
    assert info.converged
    _, w = fisher_ci(info.jac * wb.SIGMA, wb.SIGMA)
    bias = np.abs(np.asarray(th) - THETA) / np.asarray(w)
    print(f"noiseless: {info.n_iter} it, |bias| / half-width max {bias.max():.1e}")
    assert bias.max() <= 0.01

    y1 = y + wb.SIGMA * np.random.default_rng(7).standard_normal(y.size)
    th1, info1 = fit(model, y1)
    ref = least_squares(lambda t: np.asarray(res(t, y1)), THETA0, jac=lambda t: np.asarray(jac(t)),
                        method="lm", xtol=1e-12, ftol=1e-12, gtol=1e-12).x  # fmt: skip
    rel = float(np.max(np.abs(np.asarray(th1) - ref) / np.abs(ref)))
    print(f"noisy dataset: eoflow LM {info1.n_iter} it vs scipy least_squares {rel:.1e}")
    assert info1.converged and rel <= 1e-6


@pytest.mark.slow
def test_coverage_over_repeated_datasets(model):
    res, _, y = model
    n, seed = 200, 20261205
    rng = np.random.default_rng(seed)
    chi2_95 = chi2.ppf(0.95, 6)
    hits, joint, failed = np.zeros(6, int), 0, []
    fit(model, y)
    n_compiled = res._cache_size()
    for i in range(n):
        th, info = fit(model, y + wb.SIGMA * rng.standard_normal(y.size))
        if not (info.converged and np.all(np.isfinite(th))):
            failed.append(i)  # counted as a miss, never dropped
            continue
        cov, w = fisher_ci(info.jac * wb.SIGMA, wb.SIGMA)
        d = np.asarray(th) - THETA
        hits += np.abs(d) <= np.asarray(w)
        joint += d @ np.linalg.solve(np.asarray(cov), d) <= chi2_95
    assert res._cache_size() == n_compiled  # 200 datasets, no recompilation
    lo, hi = binom.ppf([0.005, 0.995], n, 0.95)
    print(f"coverage, seed {seed}: per parameter {hits.tolist()}, joint {joint} of {n}; "
          f"99 % band [{lo:.0f}, {hi:.0f}]; failed fits {len(failed)} {failed}")  # fmt: skip
    assert np.all((hits >= lo) & (hits <= hi)) and lo <= joint <= hi
