"""Units with internal differential and algebraic states (docs/SPEC.md § 4.8)."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.special import gammainc

from eoflow import (
    Flowsheet,
    Spec,
    Stream,
    Unit,
    assemble,
    assemble_dynamic,
    bdf,
    consistent_init,
    diagnose,
    implicit_jacobian,
    mixer,
    prepare_steady,
    solve_sequential,
    solve_steady,
    splitter,
)
from examples.cooled_tube import CP, PARAMETERS, enthalpy_model, problem, tube

N = 6
F, HOLDUP, T_FEED = 2.0, PARAMETERS["N_cell"], 400.0
UA = 1.0 / (1.0 / PARAMETERS["UA_gas"] + 1.0 / PARAMETERS["UA_cool"])  # wall eliminated, W/K


def simulate(plant, start, t, rtol=1e-9, **inputs):
    """Outlet, free variables and states at time t, from initial states `start`."""
    streams, units, specs, h = plant
    rhs, y0, n_diff, unpack, pack = assemble_dynamic(streams, units, specs, h, {"tube": start})
    p = pack({"feed": inputs.get("feed", streams["feed"])})
    y0, info = consistent_init(rhs, 0.0, y0, p, n_diff)
    assert info.converged
    r = bdf(rhs, 0.0, y0, t, p, n_diff=n_diff, rtol=rtol, atol=1e-3 * rtol)
    assert r.success
    return unpack(r.y, p)


def fresh(n=N):
    return {"y": np.tile([1.0, 0.0], (n, 1)), "T": np.full(n, T_FEED)}


def tanks(loss, t, n=N):
    """Closed form for n equal tanks in series with first-order loss [1/s], empty at t = 0 and
    fed 1 from then on: the outlet is a^n P(n, (s + loss) t), P the regularized gamma function."""
    s = n * F / HOLDUP
    return (s / (s + loss)) ** n * gammainc(n, (s + loss) * t)


@pytest.mark.parametrize("t", [4.0, 10.0, 25.0])
def test_transient_matches_tanks_in_series(t):
    # Constant rate, no heat of reaction. From T_cool, T - T_cool obeys the same balance as y_A.
    plant = problem(N, E=0.0, dh=0.0)
    T_cool = PARAMETERS["T_cool"]
    start = {"y": np.tile([0.0, 1.0], (N, 1)), "T": np.full(N, T_cool)}
    S, own, x = simulate(plant, start, t)
    np.testing.assert_allclose(S["out"].z[0], tanks(PARAMETERS["k"], t), rtol=0, atol=1e-7)
    excess = (T_FEED - T_cool) * tanks(UA / (HOLDUP * CP), t)
    np.testing.assert_allclose(S["out"].T - T_cool, excess, rtol=0, atol=1e-6)
    wall = (PARAMETERS["UA_gas"] * x["tube"]["T"] + PARAMETERS["UA_cool"] * T_cool) / (
        PARAMETERS["UA_gas"] + PARAMETERS["UA_cool"]
    )
    np.testing.assert_allclose(own["tube"]["T_wall"], wall, rtol=1e-10)


def test_steady_matches_closed_form_and_plug_flow_order():
    k, T_cool = PARAMETERS["k"], PARAMETERS["T_cool"]
    ntu = np.array([k * HOLDUP / F, UA / (F * CP)])
    errors = []
    for n in (20, 40, 80):
        S, _, info = solve_steady(*problem(n, E=0.0, dh=0.0))
        assert info.converged
        got = np.array([S["out"].z[0], (S["out"].T - T_cool) / (T_FEED - T_cool)])
        np.testing.assert_allclose(got, (1.0 + ntu / n) ** -n, rtol=1e-10)
        errors.append(got - np.exp(-ntu))  # plug flow, the limit n -> inf
    order = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    print("observed order", order)
    assert np.all(np.abs(order[-1] - 1.0) < 0.02)


def scipy_tube(t, y0):
    """The nonlinear tube written as a NumPy ODE in (y_A, T) with the wall eliminated."""
    q, s = PARAMETERS, N * F / HOLDUP

    def f(_, y):
        a, T = y[:N], y[N:]
        r = q["k"] * np.exp(-q["E"] / 8.314462618 * (1 / T - 1 / q["T_k"])) * a
        loss = UA / (HOLDUP * CP) * (T - q["T_cool"])
        da = s * (np.append(1.0, a[:-1]) - a) - r
        return np.append(da, s * (np.append(T_FEED, T[:-1]) - T) - q["dh"] / CP * r - loss)

    return solve_ivp(f, (0.0, t), y0, method="Radau", rtol=1e-11, atol=1e-12).y[:, -1]


@pytest.mark.parametrize("t", [5.0, 12.0])
def test_nonlinear_transient_matches_scipy(t):
    _, _, x = simulate(problem(N), fresh(), t)
    ref = scipy_tube(t, np.append(np.ones(N), np.full(N, T_FEED)))
    np.testing.assert_allclose(x["tube"]["y"][:, 0], ref[:N], rtol=0, atol=1e-7)
    np.testing.assert_allclose(x["tube"]["T"], ref[N:], rtol=0, atol=1e-5)


def test_steady_limit_and_energy_balance():
    plant = problem(N)
    S, own, info = solve_steady(*plant)
    assert info.converged
    late, late_own, x = simulate(plant, fresh(), 400.0)
    np.testing.assert_allclose(late["out"].n, S["out"].n, rtol=1e-8)
    np.testing.assert_allclose(x["tube"]["T"], own["tube"]["T"], rtol=1e-8)
    np.testing.assert_allclose(late_own["tube"]["T_wall"], own["tube"]["T_wall"], rtol=1e-8)
    # Heat of reaction is in h, so the coolant takes up the whole enthalpy change.
    h = plant[3]
    duty = PARAMETERS["UA_cool"] / N * jnp.sum(own["tube"]["T_wall"] - PARAMETERS["T_cool"])
    np.testing.assert_allclose(h(S["feed"]) - h(S["out"]), duty, rtol=1e-10)
    np.testing.assert_allclose(S["out"].F, F, rtol=1e-12)


def recycle_plant():
    p = PARAMETERS | {"dP": 0.0}  # no compressor in the loop to make up a pressure drop
    streams = {
        "feed": Stream(400.0, 2e5, jnp.array([2.0, 0.0])),
        "mix": Stream(400.0, 2e5, jnp.array([2.5, 0.5])),
        "out": Stream(400.0, 2e5, jnp.array([1.5, 1.5])),
        "recycle": Stream(400.0, 2e5, jnp.array([0.5, 0.5])),
        "product": Stream(400.0, 2e5, jnp.array([1.0, 1.0])),
    }
    units = [
        Unit("mixer", mixer, ("feed", "recycle"), ("mix",)),
        tube("tube", "mix", "out", N, p, 400.0),
        Unit("split", splitter, ("out",), ("recycle", "product"), {"s": jnp.array([0.3])}),
    ]
    return streams, units, [], enthalpy_model(p["dh"])


def test_recycle_steady_prepared_and_sequential_agree():
    streams, units, specs, h = recycle_plant()
    S, own, info = solve_steady(streams, units, specs, h)
    assert info.converged
    np.testing.assert_allclose(S["product"].F, S["feed"].F, rtol=1e-12)
    prepared, prepared_own, info = prepare_steady(Flowsheet(streams, units, specs, h))()
    assert info.converged
    seq, seq_own, info = solve_sequential(streams, units, specs, h, ("recycle",))
    assert info["converged"]
    for other, other_own in [(prepared, prepared_own), (seq, seq_own)]:
        np.testing.assert_allclose(other["product"].n, S["product"].n, rtol=1e-8)
        for k in ("y", "T", "T_wall"):
            np.testing.assert_allclose(other_own["tube"][k], own["tube"][k], rtol=1e-8)


def test_spec_frees_coolant_temperature():
    streams, (unit,), _, h = problem(N)
    base, _, info = solve_steady(streams, [unit], [], h)
    assert info.converged
    unit = replace(unit, p={**unit.p, "T_cool": 380.0}, free=("T_wall", "T_cool"))
    _, own, info = solve_steady(streams, [unit], [Spec("out", "T", base["out"].T)], h)
    assert info.converged
    np.testing.assert_allclose(own["tube"]["T_cool"], PARAMETERS["T_cool"], rtol=1e-10)


def test_sensitivities_match_closed_form_and_differences():
    # Steady: d(T_out)/d(T_cool) = 1 - a^N in the linear case.
    streams, units, specs, h = problem(N, E=0.0, dh=0.0)
    S, own, _ = solve_steady(streams, units, specs, h)
    solved = replace(
        units[0],
        p={**units[0].p, "T_wall": own["tube"]["T_wall"]},
        states={k: own["tube"][k] for k in ("y", "T")},
    )
    residual, u, unpack, feeds = assemble(S, [solved], specs, h)
    J = implicit_jacobian(lambda u, q: residual(u, feeds, {"tube": {"T_cool": q}}), u, 390.0)
    dS, _ = unpack(J)
    a = 1.0 / (1.0 + UA / (F * CP) / N)
    np.testing.assert_allclose(dS["out"].T, 1.0 - a**N, rtol=1e-10)

    # Transient: forward sensitivity of the nonlinear tube against central differences.
    streams, units, specs, h = problem(N)
    rhs, y0, n_diff, _, pack = assemble_dynamic(
        streams, units, specs, h, {"tube": fresh()}, p={"tube": {"T_cool": 390.0}}
    )

    def temperatures(T_cool):
        p = pack({"feed": streams["feed"]}, {"tube": {"T_cool": T_cool}})
        z0, init = consistent_init(rhs, 0.0, y0, p, n_diff)
        r = bdf(rhs, 0.0, z0, 8.0, p, n_diff=n_diff, rtol=1e-10, atol=1e-12)
        return r.y[:N], (init.converged, r.success)  # state "T" precedes "y"

    grad, ok = jax.jacfwd(temperatures, has_aux=True)(390.0)
    (up, ok_up), (down, ok_down) = temperatures(390.1), temperatures(389.9)
    assert all((*ok, *ok_up, *ok_down))  # a failed solve returns y0, and both sides vanish
    central = (up - down) / 0.2
    assert np.all(np.abs(central) > 1e-3)
    np.testing.assert_allclose(grad, central, rtol=1e-5)


def test_spec_on_a_state_is_reported_as_higher_index():
    streams, (unit,), _, h = problem(N)
    unit = replace(unit, free=("T_wall", "T_cool"))
    specs = [Spec("out", "T", 400.0)]
    rhs, y0, n_diff, _, pack = assemble_dynamic(streams, [unit], specs, h, {"tube": fresh()})
    _, info = consistent_init(rhs, 0.0, y0, pack({"feed": streams["feed"]}), n_diff)
    assert not info.converged


def test_diagnose_uses_returned_states():
    streams, units, specs, h = problem(N)
    S, own, _ = solve_steady(streams, units, specs, h)
    d = diagnose(S, units, specs, h, free=own)
    assert d.rows == {"tube": (0, 4 * N + 4)} and d.largest[0][1] < 1e-9
    # Rows follow the sorted state names, so "T" fills the first N rows. Cell 3 also feeds cell 4.
    off = {"tube": {**own["tube"], "T": own["tube"]["T"].at[2].add(1.0)}}
    assert "tube[2]" in [k for k, _ in diagnose(S, units, specs, h, free=off).largest[:3]]


def test_dynamic_start_defaults_to_unit_states():
    streams, units, specs, h = problem(N)
    unit = replace(units[0], states={"y": fresh()["y"], "T": np.full(N, 395.0)})
    _, y0, n_diff, unpack, pack = assemble_dynamic(streams, [unit], specs, h, {})
    p = pack({"feed": streams["feed"]})
    assert n_diff == 3 * N
    x = unpack(y0, p)[2]["tube"]
    np.testing.assert_array_equal(x["T"], 395.0)
    _, y0, *_ = assemble_dynamic(streams, [unit], specs, h, {"tube": {"T": np.full(N, 410.0)}})
    x = unpack(y0, p)[2]["tube"]
    np.testing.assert_array_equal(x["T"], 410.0)
    np.testing.assert_array_equal(x["y"], fresh()["y"])


def test_errors_name_the_unit_and_state():
    streams, (unit,), specs, h = problem(N)

    def build(**kw):
        return assemble(streams, [replace(unit, **kw)], specs, h)

    for states, error in [({**unit.states, "T": "hot"}, ValueError), ([1.0], TypeError)]:
        with pytest.raises(error, match="unit 'tube'"):
            assemble_dynamic(streams, [replace(unit, states=states)], specs, h, {})
    with pytest.raises(ValueError, match=r"'tube': \['T'\] are states"):
        solve_steady(streams, [unit], specs, h, p={"tube": {"T": np.zeros(N)}})
    with pytest.raises(ValueError, match="'tube': g must be a one-dimensional"):
        build(fn=lambda *a: (unit.fn(*a)[0], unit.fn(*a)[1][None]))
    with pytest.raises(ValueError, match="'tube'.*either states or dyn"):
        build(dyn=lambda *a: a)
    with pytest.raises(ValueError, match="'tube'.*'k'.*both states and parameters"):
        build(states={**unit.states, "k": 1.0})
    with pytest.raises(ValueError, match="'tube'.*state 'T' must be a real"):
        build(states={**unit.states, "T": "hot"})
    with pytest.raises(TypeError, match="states of unit 'tube' must be a mapping"):
        build(states=[1.0])

    def wrong(change):
        def fn(*args):
            dx, g = unit.fn(*args)
            return change(dx), g

        return fn

    bad = replace(unit, fn=wrong(lambda dx: {"T": dx["T"]}))
    with pytest.raises(ValueError, match="'tube'.*mapping over the states"):
        solve_sequential(streams, [bad], specs, h, ())
    with pytest.raises(ValueError, match="'tube'.*mapping over the states"):
        build(fn=wrong(lambda dx: {"T": dx["T"]}))
    with pytest.raises(ValueError, match=r"'tube'.*dT/dt has shape \(1,\)"):
        build(fn=wrong(lambda dx: {**dx, "T": dx["T"][:1]}))
    with pytest.raises(ValueError, match=r"degrees of freedom 6 .*internal states \['tube.y'"):
        build(free=("T_wall",), fn=lambda *a: (unit.fn(*a)[0], unit.fn(*a)[1][6:]))
    with pytest.raises(ValueError, match="'tube'.*unknown states \\['c'\\]"):
        assemble_dynamic(streams, [unit], specs, h, {"tube": {"c": 1.0}})
    with pytest.raises(ValueError, match="initial state tube.T must be real numeric with shape"):
        assemble_dynamic(streams, [unit], specs, h, {"tube": {"T": 400.0}})
