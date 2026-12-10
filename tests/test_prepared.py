"""Prepared steady-state solves (§ 4.3) vs closed form and independent SciPy."""

import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks import williams_otto as wo
from eoflow import Flowsheet, Spec, Stream, Unit, heater, mixer, prepare_steady
from eoflow import flowsheet as fs
from tests.test_williams_otto import reference


def enthalpy(s):
    return 30.0 * s.F * s.T


def test_prepared_mixer_reuses_assembly_and_kernel(monkeypatch):
    assemblies, traces = [], []

    def assemble(*args):
        assemblies.append(None)
        return original_assemble(*args)

    def traced_mixer(*args):
        traces.append(None)
        return mixer(*args)

    original_assemble = fs.assemble
    monkeypatch.setattr(fs, "assemble", assemble)
    cold = Stream(300.0, 2e5, jnp.array([2.0]))
    hot = Stream(360.0, 1e5, jnp.array([1.0]))
    streams = {"hot": hot, "out": cold, "cold": cold}
    units = [Unit("mixer", traced_mixer, ("cold", "hot"), ("out",))]
    solve = prepare_steady(Flowsheet(streams, units, [], enthalpy))
    baseline, free, info = solve()
    assert info.converged
    assert list(baseline) == ["hot", "cold", "out"]
    assert free == {"mixer": {}}
    n_traces = len(traces)

    warmer = Stream(390.0, 1.5e5, np.array([1], dtype=np.float32))
    warm, _, warm_info = solve({"hot": warmer}, guess=baseline)
    restored, _, restored_info = solve()

    for result, temperature, pressure in (
        (baseline, 320.0, 1e5),
        (warm, 330.0, 1.5e5),
        (restored, 320.0, 1e5),
    ):
        out = result["out"]
        np.testing.assert_allclose(out.n, [3.0], atol=1e-12)
        np.testing.assert_allclose([out.T, out.P], [temperature, pressure], rtol=1e-12)
    assert warm_info.converged and restored_info.converged
    assert len(assemblies) == 1
    assert len(traces) == n_traces


def indexed_heater(ins, outs, p, h):
    return p["model"](ins, outs, {**p, "dP": p["drops"][p["index"]]}, h)


def test_prepared_definition_snapshots_inputs_and_preserves_static_values():
    feed_n, drops, spec_temperature = np.array([2.0]), np.array([20000.0]), np.array(350.0)
    streams = {"feed": Stream(300.0, 2e5, feed_n), "out": Stream(330.0, 1e5, np.array([1.0]))}
    ins, outs, free_keys = ["feed"], ["out"], ["Q"]
    params = {"Q": 0.0, "drops": drops, "index": 0, "model": heater, "meta": {"tags": ["h"]}}
    units = [Unit("heater", indexed_heater, ins, outs, params, free=free_keys)]
    specs = [Spec("out", "T", spec_temperature)]
    plant = Flowsheet(streams, units, specs, enthalpy)

    # Mutate the original containers and numeric buffers before assembly.
    feed_n[:] = drops[:] = spec_temperature[...] = 0.0
    params["meta"]["tags"].clear()
    params.clear()
    for items in (ins, outs, free_keys, units, specs, streams):
        items.clear()
    with pytest.raises(TypeError):
        plant.streams["out"] = plant.streams["feed"]
    with pytest.raises(TypeError):
        plant.units[0].p["Q"] = 123.0
    with pytest.raises(TypeError):
        plant.units[0].p["meta"]["tags"] = ()
    assert plant.units[0].p["meta"]["tags"] == ("h",)
    assert plant.units[0].p["model"] is heater

    solve = prepare_steady(plant)
    for p, pressure in (
        (None, 180000.0),
        ({"heater": {"drops": [10000.0]}}, 190000.0),
        (None, 180000.0),
    ):
        solved, free, info = solve(p=p)
        assert info.converged
        np.testing.assert_allclose(solved["out"].n, [2.0], rtol=1e-12)
        np.testing.assert_allclose(
            [solved["out"].T, solved["out"].P], [350.0, pressure], rtol=1e-12
        )
        np.testing.assert_allclose(free["heater"]["Q"], 3000.0, rtol=1e-12)


def test_prepared_rejects_invalid_inputs_and_returns_failed_start():
    default = Stream(300.0, 2e5, jnp.array([2.0]))
    start = Stream(330.0, 1e5, jnp.array([1.0]))
    streams = {"feed": default, "out": start}
    params = {"Q": 42.0, "drops": jnp.array([20000.0]), "index": 0, "model": heater}
    units = [Unit("heater", indexed_heater, ("feed",), ("out",), params, free=("Q",))]
    solve = prepare_steady(
        Flowsheet(streams, units, [Spec("out", "T", 350.0)], enthalpy), max_iter=0
    )
    invalid = Stream(350.0, 2e5, jnp.array([1.0, 2.0]))
    for overrides, message in (
        ({"feeds": {"out": default}}, "unknown feed stream 'out'"),
        ({"feeds": {"feed": invalid}}, r"feed feed\.n must be real numeric with shape"),
        ({"guess": {"typo": default}}, "unknown guess stream 'typo'"),
        ({"guess": {"out": invalid}}, r"guess out\.n must be real numeric with shape"),
        ({"p": {"other": {}}}, "unknown unit 'other'"),
        ({"p": {"heater": {"typo": 0.0}}}, r"unknown parameter heater\.typo"),
        ({"p": {"heater": {"model": heater}}}, r"cannot override static parameter heater\.model"),
        ({"p": {"heater": {"Q": 0.0}}}, r"cannot override free parameter heater\.Q"),
        ({"p": {"heater": {"drops": 10000.0}}}, r"parameter heater\.drops must be real numeric"),
    ):
        with pytest.raises(ValueError, match=message):
            solve(**overrides)

    for guess, expected in (({"feed": invalid, "out": default}, default), (None, start)):
        solved, free, info = solve(guess=guess)
        assert not info.converged
        assert info.n_iter == info.n_jac == 0
        assert free["heater"]["Q"] == 42.0
        np.testing.assert_array_equal(solved["feed"].n, [2.0])
        np.testing.assert_array_equal(solved["out"].n, expected.n)
        assert solved["out"].T == expected.T


@pytest.mark.slow  # Williams-Otto steady kernel compile
def test_prepared_williams_otto_matches_independent_solution():
    x = wo.X_OPT
    solve = prepare_steady(Flowsheet(*wo.flowsheet(*x), wo.h_unit))
    guess = None
    for point in (x, (x[0], x[1], 0.11, x[3], 1.1 * x[4])):
        feeds = {"FB": wo.feeds_x(jnp.asarray(point))["FB"]}
        guess, _, info = solve(feeds, p={"splitter": {"s": point[2]}}, guess=guess)
        assert info.converged
        expected = reference(point)
        err = np.max(np.abs(guess["eff"].n - expected)) / np.max(np.abs(expected))
        assert err < 1e-10
