import itertools
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from benchmarks.testset import PROBLEMS
from eoflow.bdf import bdf


def metric(y, ref, rtol, atol):
    y, ref = np.asarray(y), np.asarray(ref)
    return np.max(np.abs(y - ref) / (atol + rtol * np.abs(ref)))


_Q = np.linalg.qr(np.random.default_rng(0).standard_normal((3, 3)))[0]
A = _Q @ np.diag([-1.0, -1e3, -1e6]) @ _Q.T
Y0 = np.ones(3)
Y_EXACT = expm(A) @ Y0


def linear(t, y, p):
    return p @ y


@pytest.mark.parametrize("rtol", [1e-6, 1e-9])
def test_linear_stiff_vs_expm(rtol):
    r = bdf(linear, 0.0, Y0, 1.0, jnp.asarray(A), rtol=rtol, atol=rtol)
    assert r.success
    assert metric(r.y, Y_EXACT, rtol, rtol) <= 10


def test_max_order():
    # Error-per-step control gives global error ~ rtol^(k/(k+1)) for order k. The slope is clean
    # for k = 1, 2; for k >= 3 the order selector mixes in lower orders and the slope is noisy
    # (measured 0.69-0.83), so those orders are checked by step counts and by the other tests.
    size0 = bdf._cache_size()
    rtols = 10.0 ** -np.arange(5, 10)
    steps_tight = []
    for k in range(1, 6):
        errs = []
        for rtol in rtols:
            r = bdf(linear, 0.0, Y0, 1.0, jnp.asarray(A), rtol=rtol, atol=rtol, max_order=k)
            assert r.success
            errs.append(np.max(np.abs(np.asarray(r.y) - Y_EXACT) / np.abs(Y_EXACT)))
        steps_tight.append(int(r.n_steps))
        slope = np.polyfit(np.log(rtols), np.log(errs), 1)[0]
        print(f"max_order={k}: error slope {slope:.3f} (theory {k / (k + 1):.3f})")
        if k <= 2:
            assert abs(slope - k / (k + 1)) <= 0.05
    print(f"steps at rtol=1e-9 by max_order: {steps_tight}")
    assert all(a > b for a, b in itertools.pairwise(steps_tight))
    assert bdf._cache_size() - size0 <= 1


def scipy_bdf(pb, rtol, atol):
    f = jax.jit(lambda t, y: pb.rhs(t, y, pb.p))
    j = jax.jit(jax.jacfwd(lambda t, y: pb.rhs(t, y, pb.p), argnums=1))
    return solve_ivp(
        lambda t, y: np.asarray(f(t, y)),
        (pb.t0, pb.tf),
        np.asarray(pb.y0),
        method="BDF",
        rtol=rtol,
        atol=atol,
        jac=lambda t, y: np.asarray(j(t, y)),
    )


@pytest.mark.parametrize("name", ["rober", "vdpol", "hires"])
def test_testset_references(name):
    pb = PROBLEMS[name]
    for rtol in (1e-6, 1e-8):
        atol = rtol * (1e-4 if name == "rober" else 1.0)  # Bari work-precision settings
        r = bdf(pb.rhs, pb.t0, pb.y0, pb.tf, pb.p, rtol=rtol, atol=atol)
        s = scipy_bdf(pb, rtol, atol)
        E, Es = metric(r.y, pb.y_ref, rtol, atol), metric(s.y[:, -1], pb.y_ref, rtol, atol)
        print(f"{name} rtol={rtol:.0e} E={E:.2f} E_scipy={Es:.2f} steps={int(r.n_steps)} "
              f"scipy_steps={s.t.size - 1}")  # fmt: skip
        assert r.success and E <= max(10.0, 10.0 * Es)
        assert r.n_steps <= 3 * (s.t.size - 1)


def test_tolerance_proportionality():
    pb = PROBLEMS["hires"]
    rtols = 10.0 ** -np.arange(4, 11)
    ref = np.asarray(pb.y_ref)
    errs = []
    for rtol in rtols:
        r = bdf(pb.rhs, pb.t0, pb.y0, pb.tf, pb.p, rtol=rtol, atol=rtol)
        errs.append(np.max(np.abs(np.asarray(r.y) - ref) / np.abs(ref)))
    slope = np.polyfit(np.log(rtols), np.log(errs), 1)[0]
    print(f"errors {[f'{e:.1e}' for e in errs]} slope {slope:.2f}")
    assert 0.7 <= slope <= 1.3


def sqrt_decay(t, y, p):
    return -2.0 * jnp.sqrt(y)


def test_sqrt_closed_form():
    r = bdf(sqrt_decay, 0.0, jnp.array([1.0]), 0.9, jnp.zeros(0), rtol=1e-8, atol=1e-10)
    assert r.success and abs(r.y[0] - 0.01) <= 1e-4 * 0.01


def test_parameter_is_traced():
    pb = PROBLEMS["vdpol"]
    bdf(pb.rhs, 0.0, pb.y0, 1.0, pb.p, rtol=1e-8, atol=1e-8)  # make sure vdpol is compiled
    size0 = bdf._cache_size()
    for mu in (10.0, 100.0):
        p = jnp.array([mu])
        r = bdf(pb.rhs, 0.0, pb.y0, 50.0, p, rtol=1e-8, atol=1e-8)

        def f(t, y, mu=mu):  # NumPy Van der Pol, independent of testset.py
            return [y[1], mu * (1 - y[0] ** 2) * y[1] - y[0]]

        y0 = np.asarray(pb.y0)
        ref = solve_ivp(f, (0.0, 50.0), y0, method="Radau", rtol=1e-12, atol=1e-12).y[:, -1]
        s = solve_ivp(f, (0.0, 50.0), y0, method="BDF", rtol=1e-8, atol=1e-8).y[:, -1]
        E, Es = metric(r.y, ref, 1e-8, 1e-8), metric(s, ref, 1e-8, 1e-8)
        print(f"vdpol mu={mu:g}: E={E:.1f} E_scipy={Es:.1f}")
        assert r.success and E <= max(10.0, 10.0 * Es)
    assert bdf._cache_size() == size0


def test_failure_reported():
    pb = PROBLEMS["rober"]
    r = bdf(pb.rhs, pb.t0, pb.y0, pb.tf, pb.p, rtol=1e-6, atol=1e-10, max_steps=20)
    assert not r.success and r.t < pb.tf


def test_compile_vs_run_time():
    pb = PROBLEMS["rober"]

    def run():
        t = time.perf_counter()
        bdf(
            pb.rhs, pb.t0, pb.y0, pb.tf, pb.p, rtol=1e-6, atol=1e-10, max_steps=99_999
        ).y.block_until_ready()
        return time.perf_counter() - t

    first, second = run(), run()
    print(f"rober: first call (compile + run) {first:.2f} s, second call {second * 1e3:.1f} ms")


def test_nan_jacobian_recovers():
    # y' = -2 sqrt(y), y(0) = 1: closed form (1 - t)^2, so y(1) = 0. Steps near t = 1 predict
    # y < 0, where f and J are NaN; J must be re-evaluated after the halving, not reused.
    r = bdf(sqrt_decay, 0.0, jnp.ones(1), 1.0, jnp.zeros(0), rtol=1e-6)
    assert r.success and r.n_rejected > 0 and abs(float(r.y[0])) <= 1e-6


def test_success_on_last_allowed_attempt():
    def f(t, y, p):
        return -y

    r = bdf(f, 0.0, jnp.ones(1), 1.0, jnp.zeros(0))
    n = int(r.n_steps + r.n_rejected)
    assert bdf(f, 0.0, jnp.ones(1), 1.0, jnp.zeros(0), max_steps=n).success
    assert not bdf(f, 0.0, jnp.ones(1), 1.0, jnp.zeros(0), max_steps=n - 1).success
