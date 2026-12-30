"""Packed bed with catalyst deactivation over 100 h (docs/SPEC.md § 6.9) against SUNDIALS IDAS."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eoflow import bdf, bed_streams, bed_unit, bed_widths, packed_bed

ca = pytest.importorskip("casadi")

from benchmarks.sabatier_deactivation import (
    BASE,
    INS,
    blow_off,
    dynamic_bed,
    profiles,
    run_eoflow,
    run_idas,
)
from benchmarks.sabatier_idas import bed_dae, solve


def test_deactivation_grid():
    for n in (10, 200):
        w = np.asarray(bed_widths(n))
        assert w.shape == (n,) and np.all(np.diff(w) > 0) and abs(w.sum() - 1.0) < 1e-14
    fine, coarse = np.asarray(bed_widths(400)), np.asarray(bed_widths(200))
    np.testing.assert_allclose(fine[::2] + fine[1::2], coarse, rtol=1e-6)  # nested refinement


def test_casadi_model_has_the_same_right_hand_side():
    n, rng = 20, np.random.default_rng(1)
    gas, salt = bed_streams(**BASE)
    w = bed_widths(n)
    unit = bed_unit("bed", (), (), n, gas, deactivation=True, widths=w)
    assert "a" not in unit.p and np.all(unit.states["a"] == 1.0)
    x = {
        "C": jnp.asarray(rng.uniform(5.0, 40.0, (n, 5))),
        "T": jnp.asarray(rng.uniform(560.0, 980.0, n)),
        "Tc": jnp.asarray(rng.uniform(420.0, 650.0, n)),
        "a": jnp.asarray(rng.uniform(0.0, 1.0, n)),
    }
    P = np.linspace(4.99e5, 4.9e5, n)
    dx, g = packed_bed((gas, salt), (gas, salt), {**unit.p, "P": jnp.asarray(P)}, None, x)
    dae, _ = bed_dae(w, **BASE)
    f = ca.Function("f", [dae["x"], dae["z"]], [dae["ode"], dae["alg"]])
    ode, alg = (np.asarray(v).ravel() for v in f(np.concatenate([x["C"].T.ravel(), x["T"], x["Tc"], x["a"]]), P))  # fmt: skip
    ours = np.concatenate([dx["C"].T.ravel(), dx["T"], dx["Tc"], dx["a"]]).reshape(8, n)
    scale = np.abs(ours).max(axis=1, keepdims=True)
    np.testing.assert_allclose(ode.reshape(8, n) / scale, ours / scale, atol=1e-12)
    np.testing.assert_allclose(alg, g[:n], atol=1e-8)  # Pa


@pytest.mark.slow
def test_100_h_run_vs_idas():
    hours = (1.0, 5.0, 10.0, 14.0, 20.0, 50.0, 100.0)
    w = bed_widths(60)
    ours, counts = run_eoflow(w, hours, 1e-5)
    ref, _ = run_idas(w, hours, 1e-7)
    a = np.array([np.ones(60)] + [r["a"] for r in ours])
    assert np.all(a >= 0.0) and np.all(a <= 1.0) and np.all(np.diff(a, axis=0) <= 1e-9)
    dX = max(abs(o["X"] - r["X"]) for o, r in zip(ours, ref))
    dT = max(np.abs(o["T"] - r["T"]).max() for o, r in zip(ours, ref))
    da = max(np.abs(o["a"] - r["a"]).max() for o, r in zip(ours, ref))
    print("steps, LUs", counts, "X", [float(r["X"]) for r in ours], "dX dT da", dX, dT, da)
    # Between 20 and 50 h the reaction front leaves this coarse bed; the runs agree across it.
    assert ours[4]["X"] > 0.7 and ours[5]["X"] < 0.1
    assert dX < 1e-4 and dT < 0.2 and da < 1e-3


@pytest.mark.slow
def test_late_time_grid_study():
    # At 10 h the hottest cell has moved from 10 to 45 mm; blow-off is at about 14.9 h.
    hours = np.unique(np.concatenate([[1.0, 10.0], np.arange(13.5, 19.0, 0.01), [100.0]]))
    rows, last = [], []
    for n in (200, 400, 800):
        runs, _ = run_idas(bed_widths(n), hours, 1e-5)
        late = runs[1]
        rows.append([late["X"], late["T_out"], blow_off(hours, runs)])
        last.append(runs[-1]["X"])
        print(n, rows[-1], "X at 100 h", last[-1])
    steps = np.abs(np.diff(rows, axis=0))
    print("observed order", np.log2(steps[0] / steps[1]))
    assert np.all(steps[1] < 0.5 * steps[0])
    assert np.all(steps[1] < [5e-5, 0.06, 0.06])
    assert 0.215 < last[-1] < 0.23  # 0.222 on 3200 cells


@pytest.mark.slow
def test_sensitivity_to_feed_temperature_vs_central_differences():
    n, hours = 40, (10.0, 100.0)
    w = bed_widths(n)
    rhs, y0, n_diff, unpack, p0 = dynamic_bed(w)

    def feeds(T_f):  # the packed inputs of the assembled model: replace T_f in both streams
        gas, salt = bed_streams(**BASE | {"T_f": T_f})
        return dict(zip(INS, (gas, salt)))

    pack = lambda T_f: jax.flatten_util.ravel_pytree(feeds(T_f))[0]
    np.testing.assert_array_equal(pack(BASE["T_f"]), p0)

    def conversion(T_f):
        p = pack(T_f)
        # g is linear in the algebraic unknowns: one solve gives a consistent start (§ 2.5)
        g = lambda z: rhs(0.0, jnp.concatenate([y0[:n_diff], z]), p)[n_diff:]
        z = y0[n_diff:] - jnp.linalg.solve(jax.jacfwd(g)(y0[n_diff:]), g(y0[n_diff:]))
        t, y, X = 0.0, jnp.concatenate([y0[:n_diff], z]), []
        for h in hours:
            y = bdf(rhs, t, y, 3600.0 * h, p, n_diff=n_diff, rtol=1e-6, atol=1e-6).y
            t = 3600.0 * h
            X.append(profiles(unpack, y, p)["X"])
        return jnp.stack(X)

    X, dX = jax.jvp(conversion, (BASE["T_f"],), (1.0,))

    s = profiles(unpack, y0, p0)
    x0 = np.concatenate([np.asarray(s["C"]).T.ravel(), s["T"], s["Tc"], s["a"]])

    def idas(T_f):
        dae, outlet = bed_dae(w, **BASE | {"T_f": T_f})
        # the initial pressures follow from the initial state
        G = ca.Function("g", [dae["x"], dae["z"]], [dae["alg"], ca.jacobian(dae["alg"], dae["z"])])
        P = np.asarray(s["P"])
        for _ in range(3):
            g, J = G(x0, P)
            P = P - np.linalg.solve(np.asarray(J), np.asarray(g).ravel())
        x, z, _ = solve(dae, x0, P, 3600.0 * np.array([0.0, *hours]), 1e-9, 1e-9)
        return np.array([float(outlet(a, b)[0]) for a, b in zip(x, z)])

    d = 0.1
    central = (idas(BASE["T_f"] + d) - idas(BASE["T_f"] - d)) / (2 * d)
    print("X", X, "dX/dT_f jvp", dX, "central (IDAS)", central, "relative", dX / central - 1.0)
    assert np.all(np.abs(dX / central - 1.0) < [1e-4, 5e-3])  # before and after blow-off
