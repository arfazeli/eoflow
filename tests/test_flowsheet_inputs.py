"""Shared feeds and unit parameters in steady and dynamic flowsheets (§ 4, § 5.1)."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from eoflow import (
    Flowsheet,
    Spec,
    Stream,
    Unit,
    assemble,
    assemble_dynamic,
    bdf,
    consistent_init,
    heater,
    implicit_jacobian,
    newton,
    prepare_steady,
    solve_sequential,
    solve_steady,
)


def enthalpy(stream):
    return 30.0 * stream.F * stream.T


def configured_heater(ins, outs, p, h):
    return p["model"](ins, outs, p, h)


def tank_residual(ins, outs, p, h):
    (i,), (o,) = ins, outs
    return jnp.concatenate([o.n - i.n, jnp.stack([o.T - i.T, o.P - i.P + p["dP"]])])


def tank_holdup(ins, outs, p, h, m):
    (i,), (o,) = ins, outs
    g = tank_residual(ins, outs, p, h).at[: o.n.size].set(o.n - m / p["tau"])
    return i.n - o.n, g


@pytest.fixture
def plant():
    streams = {
        "feed": Stream(300.0, 2e5, jnp.array([2.0])),
        "hot": Stream(350.0, 1.9e5, jnp.array([2.0])),
        "out": Stream(350.0, 1.85e5, jnp.array([2.0])),
    }
    units = (
        Unit(
            "heater",
            configured_heater,
            ("feed",),
            ("hot",),
            {"Q": 3000.0, "dP": 6500.0, "model": heater},
            free=("Q",),
        ),
        Unit(
            "tank",
            tank_residual,
            ("hot",),
            ("out",),
            {"tau": 3.0, "dP": 9000.0},
            dyn=tank_holdup,
        ),
    )
    return streams, units, (Spec("hot", "T", 350.0),), enthalpy


def inputs(step):
    feeds = {"feed": Stream(300.0 + 10.0 * step, 2e5, jnp.stack([2.0 + step]))}
    return feeds, {
        "heater": {"dP": 10000.0 + 2000.0 * step},
        "tank": {"dP": 5000.0 + 1000.0 * step, "tau": 2.0 + step},
    }


@pytest.mark.slow  # steady, sequential, BDF and implicit sensitivity kernels
def test_shared_inputs_steady_limit_transient_and_sensitivity(plant):
    streams, units, specs, h = plant
    feeds0, p0 = inputs(0.0)
    feeds1, p1 = inputs(1.0)
    steady = prepare_steady(Flowsheet(*plant))
    sequential, free_seq, seq_info = solve_sequential(
        {**streams, **feeds1}, units, specs, h, (), p=p1
    )
    prepared, free_prepared, steady_info = steady(feeds1, p=p1)
    assert seq_info["converged"] and steady_info.converged
    for solved, free in ((sequential, free_seq), (prepared, free_prepared)):
        hot, out = solved["hot"], solved["out"]
        np.testing.assert_allclose(hot.n, [3.0], atol=1e-10)
        np.testing.assert_allclose(out.n, [3.0], atol=1e-10)
        np.testing.assert_allclose(
            [hot.T, hot.P, out.T, out.P, free["heater"]["Q"]],
            [350.0, 188000.0, 350.0, 182000.0, 3600.0],
            rtol=1e-12,
        )

    rhs, y0, n_diff, unpack, pack = assemble_dynamic(*plant, {"tank": [4.0]}, p=p0)
    np.testing.assert_allclose(rhs(0.0, y0, pack(feeds0)), 0.0, atol=1e-10)
    packed = pack(feeds1, p1)
    start, init = consistent_init(rhs, 0.0, y0, packed, n_diff)
    assert init.converged

    # Inert tank with initial holdup 4 mol and a step to 3 mol/s and tau = 3 s.
    for t in (1.0, 90.0):
        result = bdf(rhs, 0.0, start, t, packed, n_diff=n_diff, rtol=1e-9, atol=1e-11)
        assert result.success
        solved, free, holdups = unpack(result.y, packed)
        expected_m = 9.0 - 5.0 * np.exp(-t / 3.0)
        np.testing.assert_allclose(holdups["tank"], [expected_m], rtol=1e-7)
        np.testing.assert_allclose(solved["out"].n, [expected_m / 3.0], rtol=1e-7)
        np.testing.assert_allclose(rhs(t, result.y, packed)[n_diff:], 0.0, atol=1e-8)
    for name in ("hot", "out"):
        np.testing.assert_allclose(solved[name].n, prepared[name].n, rtol=1e-7)
        np.testing.assert_allclose(
            [solved[name].T, solved[name].P], [prepared[name].T, prepared[name].P], rtol=1e-12
        )
    np.testing.assert_allclose(free["heater"]["Q"], free_prepared["heater"]["Q"], rtol=1e-12)
    np.testing.assert_allclose(rhs(t, result.y, packed), 0.0, atol=5e-7)

    def residual(y, step):
        feeds, params = inputs(step)
        return rhs(0.0, y, pack(feeds, params))

    def root(step):
        y, info = newton(residual, result.y, (step,))
        assert info.converged
        return y

    step, eps = 1.0, 1e-4
    derivative = implicit_jacobian(residual, root(step), step)
    finite_diff = (root(step + eps) - root(step - eps)) / (2.0 * eps)
    np.testing.assert_allclose(derivative, finite_diff, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(derivative[0], 6.0, rtol=1e-12)


def test_dynamic_packing_layout_and_defaults(plant):
    streams, (heat, tank), *_ = plant
    feeds, defaults = inputs(0.0)
    _, varied = inputs(1.0)
    initial = {"tank": [4.0]}
    old_rhs, y0, _, unpack, old_pack = assemble_dynamic(*plant, initial)
    old_vector = old_pack(feeds)
    np.testing.assert_array_equal(old_vector, ravel_pytree(feeds)[0])
    solved, _, _ = unpack(y0, old_vector)
    np.testing.assert_array_equal(solved["feed"].n, streams["feed"].n)
    with pytest.raises(ValueError):
        old_pack(feeds, varied)

    rhs, y0, _, _, pack = assemble_dynamic(*plant, initial, p=defaults)
    unit_defaults = {
        "heater": {"dP": heat.p["dP"]},
        "tank": {"dP": tank.p["dP"], "tau": tank.p["tau"]},
    }
    np.testing.assert_array_equal(
        old_rhs(0.0, y0, old_vector), rhs(0.0, y0, pack(feeds, unit_defaults))
    )
    baseline = pack(feeds)
    partial = jax.jit(lambda tau: pack(feeds, {"tank": {"tau": tau}}))(3.0)
    np.testing.assert_array_equal(
        partial, pack(feeds, {**defaults, "tank": {**defaults["tank"], "tau": 3.0}})
    )
    np.testing.assert_allclose(np.linalg.norm(rhs(0.0, y0, partial)), 2.0 / 3.0, atol=1e-12)
    np.testing.assert_array_equal(pack(feeds), baseline)
    np.testing.assert_allclose(rhs(0.0, y0, baseline), 0.0, atol=1e-10)


@pytest.mark.parametrize(
    "bad_p",
    [
        [],
        {"heater": []},
        {"missing": {}},
        {"heater": {"missing": 1.0}},
        {"heater": {"Q": 1.0}},
        {"heater": {"model": 1.0}},
        {"heater": {"dP": [10000.0]}},
        {"heater": {"dP": "10000"}},
    ],
)
def test_new_entry_points_reject_bad_parameters(plant, bad_p):
    initial = {"tank": [4.0]}
    feeds, defaults = inputs(0.0)
    with pytest.raises((TypeError, ValueError)):
        solve_sequential(*plant, (), p=bad_p)
    with pytest.raises((TypeError, ValueError)):
        assemble_dynamic(*plant, initial, p=bad_p)
    *_, pack = assemble_dynamic(*plant, initial, p=defaults)
    with pytest.raises((TypeError, ValueError)):
        pack(feeds, bad_p)


def test_dynamic_pack_rejects_bad_feeds_and_undeclared_parameter(plant):
    feeds, defaults = inputs(0.0)
    feed = feeds["feed"]
    *_, pack = assemble_dynamic(*plant, {"tank": [4.0]}, p={"tank": defaults["tank"]})
    for bad_feeds in (
        {},
        {**feeds, "out": feed},
        {"feed": None},
        {"feed": replace(feed, n=jnp.ones(2))},
    ):
        with pytest.raises((TypeError, ValueError)):
            pack(bad_feeds)
    with pytest.raises(ValueError):
        pack(feeds, {"heater": {"dP": 1.0}})


def test_duplicate_unit_and_free_names(plant):
    streams, (heat, tank), specs, h = plant
    for units in (
        (heat, replace(tank, name=heat.name)),
        (replace(heat, free=("Q", "Q")), tank),
    ):
        with pytest.raises(ValueError):
            prepare_steady(Flowsheet(streams, units, specs, h))
        with pytest.raises(ValueError):
            solve_sequential(streams, units, specs, h, ())
        with pytest.raises(ValueError):
            assemble_dynamic(streams, units, specs, h, {units[1].name: [4.0]})


def test_low_level_and_one_shot_keep_free_parameter_precedence(plant):
    residual, u0, _, feeds = assemble(*plant)
    overrides = {"heater": {"Q": -1e6}}
    np.testing.assert_array_equal(residual(u0, feeds, overrides), residual(u0, feeds))
    _, free, info = solve_steady(*plant, overrides)
    assert info.converged
    np.testing.assert_allclose(free["heater"]["Q"], 3000.0, rtol=1e-12)
