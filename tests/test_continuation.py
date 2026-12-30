"""Continuation and stability (docs/SPEC.md § 2.6), and the reactor branches of § 6.10."""

import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks import sabatier_branch as sb
from eoflow import continuation, growth_rate

# Non-isothermal stirred tank with exp(theta) kinetics: conversion x and temperature theta.
# Steady states: ln Da = ln(x / (1 - x)) - B x / (1 + beta), folds at x (1 - x) = (1 + beta) / B.


def tank(B, beta):
    def F(u, ln_Da):
        r = jnp.exp(ln_Da + u[1]) * (1.0 - u[0])
        return jnp.array([r - u[0], B * r - (1.0 + beta) * u[1]])

    def ln_Da(x):
        return np.log(x / (1.0 - x)) - B * x / (1.0 + beta)

    return F, ln_Da


def test_s_curve_vs_closed_form():
    B = 8.0
    F, ln_Da = tank(B, 0.0)
    x_fold = 0.5 + np.array([-0.5, 0.5]) * np.sqrt(1.0 - 4.0 / B)
    br = continuation(F, jnp.zeros(2), -8.0, 0.0)
    assert br.success and br.lam[0] == -8.0 and br.lam[-1] == 0.0
    x = np.asarray(br.u[:, 0])
    assert np.all(np.diff(x) > 0)  # one pass over all three parts of the curve
    np.testing.assert_allclose(br.lam, ln_Da(x), atol=1e-8)
    # Ignition first, then extinction.
    np.testing.assert_allclose(br.fold_lam, ln_Da(x_fold), atol=1e-10)
    np.testing.assert_allclose(br.fold_u[:, 0], x_fold, atol=1e-6)
    # Adiabatic tank: the eigenvalues are -1 and B x - 1 / (1 - x), positive between the folds.
    rate = np.array([growth_rate(F, u, v) for u, v in zip(br.u, br.lam)])
    np.testing.assert_allclose(rate, np.maximum(-1.0, B * x - 1.0 / (1.0 - x)), atol=1e-8)
    between = (x > x_fold[0]) & (x < x_fold[1])
    assert between.sum() > 5
    np.testing.assert_array_equal(rate > 0, between)
    np.testing.assert_array_equal(np.asarray(br.dlam) < 0, between)


def test_oscillatory_instability_and_algebraic_unknowns():
    # With cooling the tank also loses stability without a fold, where the trace changes sign.
    B, beta = 14.0, 3.0
    F, _ = tank(B, beta)

    def dae(y, ln_Da):  # the rate as an algebraic unknown
        x, theta, r = y
        return jnp.array([r - x, B * r - (1.0 + beta) * theta,
                          jnp.exp(ln_Da + theta) * (1.0 - x) - r])  # fmt: skip

    br = continuation(F, jnp.zeros(2), -5.0, 3.0)
    assert br.success and br.fold_lam.size == 0 and np.all(br.dlam > 0)  # B < 4 (1 + beta)
    x = np.asarray(br.u[:, 0])
    trace = -1.0 / (1.0 - x) + B * x - (1.0 + beta)
    det = (1.0 + beta) / (1.0 - x) - B * x
    exact = 0.5 * (trace + np.sqrt(trace**2 - 4.0 * det + 0j)).real
    rate = np.array([growth_rate(F, u, v) for u, v in zip(br.u, br.lam)])
    np.testing.assert_allclose(rate, exact, atol=1e-6)
    assert rate[0] < 0 and rate.max() > 0.1 and rate[-1] < 0
    y = jnp.append(br.u[len(x) // 2], x[len(x) // 2])
    np.testing.assert_allclose(growth_rate(dae, y, br.lam[len(x) // 2], 2), rate[len(x) // 2], atol=1e-8)  # fmt: skip


def test_branch_that_returns_and_failures():
    # u^2 = -lam turns at 0 and leaves the interval on the side where it started.
    br = continuation(lambda u, lam: u**2 + lam, jnp.array([1.0]), -1.0, 1.0)
    assert br.success and br.lam[-1] == -1.0
    np.testing.assert_allclose(br.u[-1], -1.0, atol=1e-9)
    np.testing.assert_allclose(br.fold_lam, 0.0, atol=1e-10)
    # A branch that ends inside the interval, and a start without a solution.
    br = continuation(lambda u, lam: u - jnp.sqrt(1.0 - lam), jnp.array([1.0]), 0.0, 2.0, ds_min=1e-3)  # fmt: skip
    assert not br.success and 0.9 < br.lam[-1] <= 1.0
    br = continuation(lambda u, lam: u**2 + 1.0, jnp.array([1.0]), 0.0, 1.0)
    assert not br.success and br.lam.size == 1


@pytest.mark.slow
def test_reactor_branch_has_no_turning_point():
    b = sb.bed(sb.fine_inlet(100))
    lams = np.log(sb.GHSV)
    br = sb.branch(b, lams[0], lams[-1])
    assert br.success and br.fold_lam.size == 0 and np.all(br.dlam > 0)
    assert max(float(growth_rate(b.F, u, v, b.n_diff)) for u, v in zip(br.u, br.lam)) < -0.02
    ys = sb.states_at(b, br, lams)
    reports = [b.report(y, v) for y, v in zip(ys, lams)]
    # Grid-converged values (400 and 800 cells).
    X, T_out = ([float(r[k]) for r in reports] for k in ("X_CO2", "T_out"))
    np.testing.assert_allclose(X, [0.7766, 0.7525, 0.7258, 0.7100, 0.6944], atol=3e-4)
    np.testing.assert_allclose(T_out, [819.9, 844.7, 878.5, 906.7, 915.8], atol=0.3)
    assert all(r["laminar"] for r in reports)


@pytest.mark.slow
def test_reactor_branch_vs_long_transients():
    # From the coldest feed temperature and from a bed hotter than any steady state.
    assert sb.transient(40, (1000.0, 25_000.0)) < 1e-6


@pytest.mark.slow
def test_cold_feed_has_a_fold():
    # With a 500 K feed the method does find the extinction of the inlet front.
    b, br = sb.fold_500(200, 25)
    np.testing.assert_allclose(np.exp(br.fold_lam[0]), 4026.0, rtol=2e-3)
    i = int(np.flatnonzero(br.dlam < 0)[0])
    rate = [float(growth_rate(b.F, br.u[k], br.lam[k], b.n_diff)) for k in (i - 1, i)]
    assert rate[0] < 0 < rate[1]
    z = []
    for factor in (0.99, 1.01):  # below the fold the front stays, above it leaves the inlet
        lam = float(br.fold_lam[0]) + np.log(factor)
        z.append(float(b.report(sb.run(b, br.u[i - 3], lam, 20_000.0, 1e-4), lam)["z_max"]))
    assert z[0] < 0.013 and z[1] > 0.03


@pytest.mark.slow
def test_coolant_flow_study():
    b = sb.bed(sb.fine_inlet(100), "coolant_ratio")
    br = sb.branch(b, sb.RATIO[0], sb.RATIO[-1], "coolant_ratio")
    assert br.success and br.fold_lam.size == 0
    r = [b.report(u, v) for u, v in zip(br.u, br.lam)]
    X, S = (np.array([float(v[k]) for v in r]) for k in ("X_CO2", "S_CH4"))
    assert np.all(np.diff(S) > 0) and np.all(np.diff(X * S) > 0) and all(v["laminar"] for v in r)
    # The equilibrium conversion is lowest near 934 K, the outlet temperature at a ratio of 0.09.
    assert np.all(np.diff(X[np.asarray(br.lam) > 0.1]) > 0) and X.min() > 0.7083
    np.testing.assert_allclose([X[0], X[-1]], [0.7085, 0.7501], atol=3e-4)
