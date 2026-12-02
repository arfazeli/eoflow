"""Forward-mode sensitivities through bdf (docs/SPEC.md § 2.5) vs closed form, FD and IDAS."""

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.testset import PROBLEMS
from eoflow.bdf import bdf


def E_S(S, ref, rtol):
    """max |S - S_ref| / (atol_S + rtol |S_ref|), atol_S = rtol max |S_ref|."""
    S, ref = np.asarray(S), np.asarray(ref)
    return np.max(np.abs(S - ref) / (rtol * np.max(np.abs(ref)) + rtol * np.abs(ref)))


# CasADi transcriptions of the Bari problem reports with symbolic parameters, written
# independently of testset.py. Each returns (ode, alg or None).
def ca_rober(ca, x, z, p):
    k1, k2, k3 = p[0], p[1], p[2]
    y1, y2, y3 = x[0], x[1], x[2]
    return ca.vertcat(
        -k1 * y1 + k3 * y2 * y3, k1 * y1 - k3 * y2 * y3 - k2 * y2**2, k2 * y2**2
    ), None


def ca_vdpol(ca, x, z, p):
    return ca.vertcat(x[1], p[0] * (1 - x[0] ** 2) * x[1] - x[0]), None


def ca_akzo(ca, x, z, p):
    k1, k2, k3, k4, K, klA, Ks, pCO2, H = (p[i] for i in range(9))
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


def idas_sens(build, x0, p0, tf, rtol, atol, z0_of_p=None):
    """y(tf) and dy(tf)/dp from casadi.jacobian of an IDAS integrator (forward sensitivities).

    For a DAE, z0 = z0_of_p(P) is consistent for every p, and consistent x'0 and sensitivity
    derivatives are passed in (calc_ic off, as in test_bdf_dae.py).
    """
    ca = pytest.importorskip("casadi")
    nx, npar = len(x0), len(p0)
    nz = 0 if z0_of_p is None else 1
    x, z, p = ca.SX.sym("x", nx), ca.SX.sym("z", nz), ca.SX.sym("p", npar)
    ode, alg = build(ca, x, z, p)
    dae = {"x": x, "p": p, "ode": ode}
    opts = {"reltol": rtol, "abstol": atol, "max_num_steps": 100_000}
    P = ca.MX.sym("P", npar)
    if alg is None:
        z0 = []
    else:
        dae.update(z=z, alg=alg)
        z0 = z0_of_p(P)
        z0n = np.asarray(ca.Function("z0", [P], [z0])(p0)).ravel()
        gz = ca.jacobian(alg, z)
        Sz = -ca.solve(gz, ca.jacobian(alg, p))
        Sxd = ca.jacobian(ode, p) + ca.mtimes(ca.jacobian(ode, z), Sz)
        args = (x0, z0n, p0)
        xd = np.asarray(ca.Function("f", [x, z, p], [ode])(*args)).ravel()
        sxd = np.asarray(ca.Function("s", [x, z, p], [Sxd])(*args))
        opts.update(calc_ic=False, init_xdot=list(xd))
        opts["augmented_options"] = {"init_xdot": list(xd) + list(sxd.T.ravel())}
    F = ca.integrator("F", "idas", dae, 0.0, tf, opts)
    r = F(x0=x0, z0=z0, p=P)
    out = r["xf"] if alg is None else ca.vertcat(r["xf"], r["zf"])
    y, S = ca.Function("J", [P], [out, ca.jacobian(out, P)])(p0)
    return np.asarray(y).ravel(), np.asarray(S)


def test_linear_closed_form():
    # atol = 1e-12 so that the relative tolerance controls y(tf) = e^-6 (with atol = rtol the
    # absolute part dominates and y itself is only accurate to 7e-6 relative).
    f = lambda t, y, p: -p[0] * y
    p0, tf, rtol, atol = jnp.array([3.0]), 2.0, 1e-8, 1e-12
    Sp = jax.jacfwd(lambda p: bdf(f, 0.0, jnp.ones(1), tf, p, rtol=rtol, atol=atol).y)(p0)
    Sy = jax.jacfwd(lambda y0: bdf(f, 0.0, y0, tf, p0, rtol=rtol, atol=atol).y)(jnp.ones(1))
    ep, ey = float(Sp[0, 0] / (-tf * np.exp(-3 * tf)) - 1), float(Sy[0, 0] / np.exp(-3 * tf) - 1)
    print(f"linear: rel err dy/dp = {ep:.2e}, dy/dy0 = {ey:.2e}")
    assert abs(ep) <= 1e-6 and abs(ey) <= 1e-6


def test_rober_vs_fd_and_idas():
    pb = PROBLEMS["rober"]
    tf, rtol, atol = 40.0, 1e-8, 1e-12

    def y(p, rtol, atol):
        r = bdf(pb.rhs, 0.0, pb.y0, tf, p, rtol=rtol, atol=atol)
        assert r.success
        return np.asarray(r.y)

    S = np.asarray(
        jax.jacfwd(lambda p: bdf(pb.rhs, 0.0, pb.y0, tf, p, rtol=rtol, atol=atol).y)(pb.p)
    )
    p0 = np.asarray(pb.p)
    cols = []
    for i in range(3):
        dp = np.zeros(3)
        dp[i] = 1e-4 * p0[i]
        cols.append((y(p0 + dp, 1e-12, 1e-16) - y(p0 - dp, 1e-12, 1e-16)) / (2 * dp[i]))
    S_fd = np.stack(cols, 1)
    E_fd = E_S(S, S_fd, rtol)
    _, S_i = idas_sens(ca_rober, np.asarray(pb.y0), p0, tf, 1e-10, 1e-14)
    E_i = E_S(S, S_i, rtol)
    print(f"rober: E_S vs FD = {E_fd:.2f}, vs IDAS = {E_i:.2f}")
    assert np.all(np.isfinite(S)) and E_fd <= 10 and E_i <= 10


def test_akzo_dae_sensitivities():
    pb = PROBLEMS["akzo"]
    tf, rtol = 180.0, 1e-8
    x0 = np.asarray(pb.y0[:5])

    def y0_of(p):  # consistent y6(0) = Ks y1 y4 for every p
        return pb.y0.at[5].set(p[6] * pb.y0[0] * pb.y0[3])

    def fn(p):
        return bdf(pb.rhs, 0.0, y0_of(p), tf, p, n_diff=pb.n_diff, rtol=rtol, atol=rtol)

    r = fn(pb.p)
    S = np.asarray(jax.jacfwd(lambda p: fn(p).y)(pb.p))
    _, S_i = idas_sens(
        ca_akzo, x0, np.asarray(pb.p), tf, 1e-10, 1e-10, lambda P: P[6] * x0[0] * x0[3]
    )
    E_i = E_S(S, S_i, rtol)
    # Differentiated constraint: dy6/dp = Ks (S1 y4 + y1 S4) + e_Ks y1 y4.
    y, Ks = np.asarray(r.y), float(pb.p[6])
    dg = Ks * (S[0] * y[3] + y[0] * S[3])
    dg[6] += y[0] * y[3]
    e_g = np.max(np.abs(S[5] - dg)) / np.max(np.abs(S[5]))
    print(f"akzo: E_S vs IDAS = {E_i:.2f}, constraint tangent rel err = {e_g:.2e}")
    assert r.success and np.all(np.isfinite(S)) and E_i <= 100 and e_g <= 1e-8


def test_vdpol_mu():
    pb = PROBLEMS["vdpol"]
    tf, rtol, mu = 5.0, 1e-8, jnp.array([10.0])
    S = jax.jacfwd(lambda p: bdf(pb.rhs, 0.0, pb.y0, tf, p, rtol=rtol, atol=rtol).y)(mu)
    _, S_i = idas_sens(ca_vdpol, np.asarray(pb.y0), np.asarray(mu), tf, 1e-10, 1e-10)
    E_i = E_S(S, S_i, rtol)
    print(f"vdpol mu=10: E_S vs IDAS = {E_i:.2f}")
    assert np.all(np.isfinite(S)) and E_i <= 100


def test_no_nan_and_compile_once():
    pb = PROBLEMS["hires"]
    kw = {"rtol": 1e-6, "atol": 1e-6}
    primal = jax.jit(lambda y0: bdf(pb.rhs, pb.t0, y0, pb.tf, pb.p, **kw).y)
    sens = jax.jit(jax.jacfwd(primal))
    y0b = pb.y0.at[0].set(0.9)
    S = sens(pb.y0).block_until_ready()
    assert np.all(np.isfinite(np.asarray(S)))
    primal(pb.y0).block_until_ready()

    def wall(f, x):
        t = time.perf_counter()
        f(x).block_until_ready()
        return time.perf_counter() - t

    t_s, t_p = wall(sens, y0b), wall(primal, y0b)
    assert sens._cache_size() == 1
    assert np.all(np.isfinite(np.asarray(sens(y0b))))
    print(f"hires: jacfwd {t_s * 1e3:.1f} ms, primal {t_p * 1e3:.1f} ms, ratio {t_s / t_p:.1f}")


def test_hires_y0_sensitivity_vs_fd():
    pb = PROBLEMS["hires"]
    rtol = 1e-8

    def y(y0, rtol):
        return bdf(pb.rhs, pb.t0, y0, pb.tf, pb.p, rtol=rtol, atol=rtol * 1e-2).y

    S = np.asarray(jax.jacfwd(lambda y0: y(y0, rtol))(pb.y0))
    # Central-difference error falls like eps^2 here (strong curvature near y0): 3e-6 relative at
    # eps = 1e-6, 3e-8 at 1e-7, measured against jacfwd at rtol 1e-12.
    eps = 1e-7
    S_fd = np.stack(
        [
            (y(pb.y0.at[i].add(eps), 1e-13) - y(pb.y0.at[i].add(-eps), 1e-13)) / (2 * eps)
            for i in range(8)
        ],
        1,
    )
    E = E_S(S, S_fd, rtol)
    print(f"hires: E_S of dy/dy0 vs FD = {E:.2f}")
    assert E <= 100


def test_primal_unchanged_under_jvp():
    pb = PROBLEMS["rober"]
    f = lambda p: bdf(pb.rhs, pb.t0, pb.y0, 40.0, p, rtol=1e-6, atol=1e-10).y
    y_jvp, _ = jax.jvp(f, (pb.p,), (jnp.ones_like(pb.p),))
    assert np.array_equal(np.asarray(f(pb.p)), np.asarray(y_jvp))
