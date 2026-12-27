"""Deactivation and rate parameters of the packed bed from synthetic runs (docs/SPEC.md § 6.11)."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import binom, chi2

ca = pytest.importorskip("casadi")

from benchmarks import sabatier_estimation as se
from benchmarks.sabatier_idas import bed_dae
from eoflow import bed_streams, bed_unit, bed_widths
from eoflow.estimate import fisher_ci

FREE = list(se.FREE)


def test_fitted_model_equals_casadi_model_at_other_parameters():
    n, rng, run = 12, np.random.default_rng(2), se.RUNS[0]
    theta = se.THETA.copy()
    theta[[*range(4), *range(8, 12)]] += rng.uniform(-0.5, 0.5, 8)
    gas, salt = bed_streams(**run)
    unit = bed_unit("bed", (), (), n, gas, deactivation=True, widths=se.grid(n))
    x = {
        "C": jnp.asarray(rng.uniform(5.0, 40.0, (n, 5))),
        "T": jnp.asarray(rng.uniform(700.0, 1000.0, n)),
        "Tc": jnp.asarray(rng.uniform(420.0, 650.0, n)),
        "a": jnp.asarray(rng.uniform(0.0, 1.0, n)),
    }
    P = np.linspace(9.9e5, 7e5, n)
    p = {**unit.p, "P": jnp.asarray(P), "theta": jnp.asarray(theta)}
    dx, _ = se.fitted_bed((gas, salt), (gas, salt), p, None, x)
    ours = np.concatenate([dx["C"].T.ravel(), dx["T"], dx["Tc"], dx["a"]]).reshape(8, n)

    factors = lambda T: se.rate_factors(theta, T)
    dae, _ = bed_dae(se.grid(n), **run, factors=factors)
    f = ca.Function("f", [dae["x"], dae["z"]], [dae["ode"]])
    ref = np.asarray(f(np.concatenate([x["C"].T.ravel(), x["T"], x["Tc"], x["a"]]), P))
    scale = np.abs(ours).max(axis=1, keepdims=True)
    np.testing.assert_allclose(ref.reshape(8, n) / scale, ours / scale, atol=1e-11)


@pytest.mark.slow
def test_sensitivities_vs_central_differences_of_idas():
    h, w = 5e-3, se.grid(se.N_CELLS)
    cases = [(se.THETA + s * h * np.eye(16)[j], w) for j in FREE for s in (1, -1)]
    y = se.reference(cases, runs=(0,), rtol=1e-9)
    fd = (y[::2] - y[1::2]).T / (2 * h)
    m = len(fd)
    J = se.model()(se.THETA[FREE])[1][:m]
    err = np.abs((J - fd) / se.SIGMA[:m, None]).max(0) / np.abs(fd / se.SIGMA[:m, None]).max(0)
    print("largest relative difference per parameter", err)
    assert err.max() < 1e-2


@pytest.mark.slow
def test_design_identifies_the_free_parameters_and_the_grid_does_not_bias_them():
    y, J = se.model(se.RATES)(se.THETA[list(se.RATES)])
    J = J / se.SIGMA[:, None]
    w = np.asarray(fisher_ci(J, 1.0)[1])
    assert w[se.RATES.index(10)] > 0.3 * se.THETA[10]  # e_II, hence fixed

    J = J[:, [se.RATES.index(i) for i in FREE]]
    s = np.linalg.svd(J, compute_uv=False)
    w = np.asarray(fisher_ci(J, 1.0)[1])
    print("condition", s[0] / s[-1], "half-widths", w)
    assert np.linalg.matrix_rank(J) == len(FREE) and s[0] / s[-1] < 1e3
    for i, v in zip(FREE, w):
        assert v < (0.2 if i < 8 else 0.1 * se.THETA[i])

    default = np.asarray(bed_widths(se.N_CELLS))
    fine, coarse = se.reference([(se.THETA, se.grid(se.N_FINE)), (se.THETA, default)])
    shift = lambda y: np.abs(np.linalg.lstsq(J, (y - fine) / se.SIGMA, rcond=None)[0] / w).max()
    print("shift of the estimates over half-width", shift(y), "default grid", shift(coarse))
    assert np.abs((y - fine) / se.SIGMA).max() < 0.15 and shift(y) < 0.1
    assert shift(coarse) > 1.0  # the default grid with as many cells is not usable


@pytest.mark.slow
def test_estimates_from_noisy_fine_grid_data():
    # The first 6 of the 100 datasets of § 6.11; the first is fitted from a rough guess.
    assert se.CHI2_95 == pytest.approx(chi2.ppf(0.95, len(FREE)), rel=1e-12)
    m = 6
    clean = se.reference([(se.THETA, se.grid(se.N_FINE))])[0]
    hits, joint, failed, z = se.coverage(clean, m)
    print("hits", hits, "joint", joint, "failed", failed, "deviation / half-width\n", z)
    low = binom.ppf(0.005, m, 0.95)
    assert not failed and hits.min() >= low and joint >= low
