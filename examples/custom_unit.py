"""Run with `python -m examples.custom_unit` from the repository root."""

import jax.numpy as jnp

from eoflow import Stream, Unit, solve_steady

CP = 30.0  # J/(mol K), shared by both components (docs/SPEC.md § 1).


def enthalpy_flow(stream):
    return CP * stream.F * (stream.T - 298.15)  # W


def cooler_with_bypass(ins, outs, p, h):
    """Split the feed and solve h(cooled) - (1 - fraction) * h(feed) + UA * (T_cooled - T_wall) = 0."""
    (feed,) = ins
    cooled, bypass = outs
    fraction = p["bypass_fraction"]
    heat_loss = p["UA"] * (cooled.T - p["wall_temperature"])
    return jnp.concatenate(
        [
            cooled.n - (1.0 - fraction) * feed.n,
            jnp.stack([cooled.P - feed.P, h(cooled) - (1.0 - fraction) * h(feed) + heat_loss]),
            bypass.n - fraction * feed.n,
            jnp.stack([bypass.P - feed.P, bypass.T - feed.T]),
        ]
    )


def problem():
    # Only the feed is fixed. The other streams provide guesses for T, P and n.
    streams = {
        "feed": Stream(380.0, 2e5, jnp.array([3.0, 1.0], dtype=jnp.float64)),
        "bypass": Stream(350.0, 1.9e5, jnp.array([0.6, 0.4], dtype=jnp.float64)),
        "cooled": Stream(340.0, 1.8e5, jnp.array([2.0, 1.0], dtype=jnp.float64)),
    }
    cooler = Unit(
        "cooler",
        cooler_with_bypass,
        ("feed",),
        ("cooled", "bypass"),  # This tuple sets the positions seen by the residual function.
        {"bypass_fraction": 0.25, "UA": 30.0, "wall_temperature": 300.0},  # UA [W/K], wall [K]
    )
    return streams, [cooler], [], enthalpy_flow


if __name__ == "__main__":
    solved, _, info = solve_steady(*problem())
    if not info.converged:
        raise RuntimeError("Cooler solve did not converge")
    print(f"Cooled outlet: {float(solved['cooled'].T):.1f} K (expected 360.0 K)")
    print(f"Bypass outlet: {float(solved['bypass'].T):.1f} K (expected 380.0 K)")
