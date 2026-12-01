"""BDF on semi-explicit index-1 DAEs (docs/SPEC.md § 2.4) against Bari references and IDAS."""

import time

import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.testset import PROBLEMS
from eoflow.bdf import bdf, initial_derivative
from eoflow.newton import consistent_init


def metric(y, ref, rtol, atol):
    y, ref = np.asarray(y), np.asarray(ref)
    return np.max(np.abs(y - ref) / (atol + rtol * np.abs(ref)))


def tols(name, rtol):
    return rtol, rtol * (1e-4 if name.startswith("rober") else 1.0)


def run(name, rtol, y0=None):
    pb = PROBLEMS[name]
    rtol, atol = tols(name, rtol)
    y0 = pb.y0 if y0 is None else y0
    return bdf(pb.rhs, pb.t0, y0, pb.tf, pb.p, n_diff=pb.n_diff, rtol=rtol, atol=atol)


# CasADi transcriptions of the Bari problem reports, written independently of testset.py.
def casadi_rober_dae(ca, x, z):
    k1, k2, k3 = 0.04, 3e7, 1e4
    y1, y2, y3 = x[0], x[1], z[0]
    ode = ca.vertcat(-k1 * y1 + k3 * y2 * y3, k1 * y1 - k3 * y2 * y3 - k2 * y2**2)
    return ode, y1 + y2 + y3 - 1.0


def casadi_akzo(ca, x, z):
    k1, k2, k3, k4, K, klA, Ks, pCO2, H = 18.7, 0.58, 0.09, 0.42, 34.4, 3.3, 115.83, 0.9, 737.0
    y1, y2, y3, y4, y5, y6 = x[0], x[1], x[2], x[3], x[4], z[0]
    r1 = k1 * y1**4 * ca.sqrt(y2)
    r2 = k2 * y3 * y4
    r3 = k2 / K * y1 * y5
    r4 = k3 * y1 * y4**2
    r5 = k4 * y6**2 * ca.sqrt(y2)
    fin = klA * (pCO2 / H - y2)
    ode = ca.vertcat(
        -2 * r1 + r2 - r3 - r4,
        -0.5 * r1 - r4 - 0.5 * r5 + fin,
        r1 - r2 + r3,
        -r2 + r3 - 2 * r4,
        r2 - r3 + r5,
    )
    return ode, Ks * y1 * y4 - y6


CASADI = {"rober_dae": casadi_rober_dae, "akzo": casadi_akzo}


def idas(name, rtol):
    """IDAS via CasADi. Consistent x'0 is passed in (init_xdot): IDACalcIC fails on rober_dae."""
    ca = pytest.importorskip("casadi")
    pb = PROBLEMS[name]
    rtol, atol = tols(name, rtol)
    nd, n = pb.n_diff, pb.y0.size
    x, z = ca.SX.sym("x", nd), ca.SX.sym("z", n - nd)
    ode, alg = CASADI[name](ca, x, z)
    y0 = np.asarray(pb.y0)
    xdot0 = np.asarray(ca.Function("f", [x, z], [ode])(y0[:nd], y0[nd:])).ravel()
    opts = {"reltol": rtol, "abstol": atol, "max_num_steps": 100_000, "calc_ic": False}
    opts["init_xdot"] = list(xdot0)
    F = ca.integrator("F", "idas", {"x": x, "z": z, "ode": ode, "alg": alg}, pb.t0, pb.tf, opts)
    t = time.perf_counter()
    r = F(x0=y0[:nd], z0=y0[nd:])
    wall = time.perf_counter() - t
    y = np.concatenate([np.asarray(r["xf"]).ravel(), np.asarray(r["zf"]).ravel()])
    return y, int(F.stats()["nsteps"]), wall


@pytest.mark.parametrize("name", ["rober_dae", "akzo"])
@pytest.mark.parametrize("rtol", [1e-6, 1e-8])
def test_dae_vs_bari_and_idas(name, rtol):
    pb = PROBLEMS[name]
    r = run(name, rtol)
    E = metric(r.y, pb.y_ref, *tols(name, rtol))
    print(f"{name} rtol={rtol:.0e} E={E:.2f} steps={int(r.n_steps)}")
    assert r.success and E <= 10.0
    y_i, steps_i, _ = idas(name, rtol)
    E_i = metric(y_i, pb.y_ref, *tols(name, rtol))
    print(f"{name} rtol={rtol:.0e} E={E:.2f} E_idas={E_i:.2f} steps={int(r.n_steps)} "
          f"idas_steps={steps_i}")  # fmt: skip
    assert E <= max(10.0, 10.0 * E_i)
    assert r.n_steps <= 3 * steps_i


def test_rober_dae_matches_ode():
    rtol, atol = tols("rober", 1e-8)
    ref = PROBLEMS["rober"].y_ref
    pb = PROBLEMS["rober"]
    r_ode = bdf(pb.rhs, pb.t0, pb.y0, pb.tf, pb.p, rtol=rtol, atol=atol)
    r_dae = run("rober_dae", 1e-8)
    assert r_ode.success and r_dae.success
    assert metric(r_ode.y, ref, rtol, atol) <= 10.0
    assert metric(r_dae.y, ref, rtol, atol) <= 10.0
    assert abs(float(jnp.sum(r_dae.y)) - 1.0) <= 1e-12


def test_constraint_at_tf():
    pb = PROBLEMS["akzo"]
    r = run("akzo", 1e-8)
    p = np.asarray(pb.p)
    y = np.asarray(r.y)
    g = p[6] * y[0] * y[3] - y[5]  # Ks y1 y4 - y6, from the problem report
    print(f"akzo |g(tf)| = {abs(g):.2e}")
    assert r.success and abs(g) <= 1e-8 * np.max(np.abs(y))


def test_inconsistent_start():
    pb = PROBLEMS["akzo"]
    y0 = pb.y0.at[5].set(0.0)
    y0c, info = consistent_init(pb.rhs, pb.t0, y0, pb.p, pb.n_diff)
    assert info.converged
    assert abs(float(y0c[5]) - 115.83 * 0.444 * 0.007) <= 1e-10
    r = run("akzo", 1e-6, y0=y0c)
    E = metric(r.y, pb.y_ref, *tols("akzo", 1e-6))
    try:
        E_i = metric(idas("akzo", 1e-6)[0], pb.y_ref, *tols("akzo", 1e-6))
    except pytest.skip.Exception:  # no CasADi: plain bound
        E_i = 0.0
    print(f"akzo from y6 = 0: y6 = {float(y0c[5]):.6e}, E = {E:.2f}, E_idas = {E_i:.2f}")
    assert r.success and E <= max(10.0, 10.0 * E_i)


def test_starting_derivative():
    pb = PROBLEMS["akzo"]
    nd = pb.n_diff
    yp = np.asarray(initial_derivative(pb.rhs, pb.t0, pb.y0, pb.p, nd))
    xp = yp[:nd]
    Ks = 115.83
    x0 = np.asarray(pb.y0[:nd])

    def h(x):
        return Ks * x[0] * x[3]

    eps = 1e-6
    fd = (h(x0 + eps * xp) - h(x0 - eps * xp)) / (2 * eps)
    print(f"z'0 = {yp[nd]:.10e}, FD = {fd:.10e}")
    assert abs(yp[nd] - fd) <= 1e-6 * abs(fd)


@pytest.mark.slow
def test_work_precision():
    from benchmarks import work_precision

    slopes = work_precision.main()
    for name, s in slopes.items():
        assert s >= 0.6, (name, s)
