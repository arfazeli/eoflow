"""Exercise the public custom unit example against its closed form."""

import jax.numpy as jnp
import numpy as np

from eoflow import Stream, assemble, solve_steady
from examples.custom_unit import problem


def test_custom_unit_closed_form_and_warm_start():
    streams, units, specs, h = problem()
    residual, u0, unpack, feeds = assemble(streams, units, specs, h)
    assert set(feeds) == {"feed"}
    assert u0.shape == (8,)
    assert u0.dtype == jnp.float64
    guessed, _ = unpack(u0, feeds)
    assert float(guessed["cooled"].T) == 340.0
    # Residual blocks follow the example's cooled and bypass ports, in that order.
    expected = [-0.25, 0.25, -20_000.0, -2400.0, -0.15, 0.15, -10_000.0, -30.0]
    np.testing.assert_allclose(residual(u0, feeds), expected, rtol=0, atol=1e-12)

    solved, _, info = solve_steady(streams, units, specs, h)
    assert info.converged
    new_feed = Stream(410.0, 2.4e5, jnp.array([2.0, 4.0], dtype=jnp.float64))
    warm, _, info = solve_steady({**solved, "feed": new_feed}, units, specs, h)
    assert info.converged

    for result, feed in [(solved, feeds["feed"]), (warm, new_feed)]:
        cooled, bypass = result["cooled"], result["bypass"]
        # Equating sensible heat lost on the cooled branch to wall heat gain gives
        # T_cooled - T_wall = (T_feed - T_wall) / (1 + UA / C_cooled).
        cooled_capacity = 30.0 * 0.75 * float(feed.F)
        cooled_temperature = 300.0 + (float(feed.T) - 300.0) / (1.0 + 30.0 / cooled_capacity)
        for outlet, temperature, fraction in [
            (cooled, cooled_temperature, 0.75),
            (bypass, feed.T, 0.25),
        ]:
            assert outlet.T.dtype == outlet.P.dtype == outlet.n.dtype == jnp.float64
            np.testing.assert_allclose(outlet.T, temperature, rtol=0, atol=1e-10)
            np.testing.assert_allclose(outlet.P, feed.P, rtol=0, atol=1e-9)
            np.testing.assert_allclose(outlet.n, fraction * feed.n, rtol=0, atol=1e-12)
