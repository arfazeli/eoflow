"""A unit with internal states. Run with `python -m examples.cooled_tube` from the repository root.

Gas flows through N well-mixed cells in series. A reacts to B in every cell and a thin wall
passes the heat to a coolant. The mole fractions and temperatures of the cells are differential
states. The wall has no heat capacity, so its temperatures are algebraic states.
"""

import jax.numpy as jnp

from eoflow import Stream, Unit, assemble_dynamic, bdf, consistent_init, solve_steady

CP = 30.0  # J/(mol K), shared by both components (docs/SPEC.md § 1)
T_REF = 298.15  # K
R = 8.314462618  # J/(mol K)


def enthalpy_model(dh):
    """Enthalpy flow [W] of an A-B stream whose reaction A -> B has heat dh [J/mol]."""
    return lambda s: CP * s.F * (s.T - T_REF) + dh * s.n[1]


def cooled_tube(ins, outs, p, h, x):
    """Return (dx/dt, g) for cell states x = {"y": (N, 2) mole fractions, "T": (N,) K}.

    p: holdup N_cell [mol], rate constant k [1/s] at T_k [K], activation energy E [J/mol], heat
    of reaction dh [J/mol], conductances UA_gas and UA_cool [W/K] per cell, coolant T_cool [K],
    pressure drop dP [Pa], and the algebraic wall temperatures T_wall (N,) [K], listed in `free`.
    """
    (feed,), (out,) = ins, outs
    y, T, T_wall = x["y"], x["T"], p["T_wall"]
    y_up = jnp.concatenate([feed.z[None], y[:-1]])
    T_up = jnp.append(feed.T, T[:-1])
    rate = p["k"] * jnp.exp(-p["E"] / R * (1.0 / T - 1.0 / p["T_k"])) * y[:, 0]  # 1/s per mole
    sweep = feed.F / p["N_cell"]  # 1/s
    to_wall = p["UA_gas"] * (T - T_wall)  # W
    dx = {
        "y": sweep * (y_up - y) + rate[:, None] * jnp.array([-1.0, 1.0]),
        "T": sweep * (T_up - T) - (p["dh"] * rate + to_wall / p["N_cell"]) / CP,
    }
    g = jnp.concatenate([
        to_wall - p["UA_cool"] * (T_wall - p["T_cool"]),
        out.n - feed.F * y[-1],
        jnp.stack([out.T - T[-1], out.P - feed.P + p["dP"]]),
    ])  # fmt: skip
    return dx, g


def tube(name, feed, out, n_cells, p, T_guess):
    """A tube of `n_cells` cells whose totals `N_cell`, `UA_gas` and `UA_cool` are split evenly."""
    split = {k: p[k] / n_cells for k in ("N_cell", "UA_gas", "UA_cool")}
    return Unit(
        name,
        cooled_tube,
        (feed,),
        (out,),
        {**p, **split, "T_wall": jnp.full(n_cells, T_guess)},
        free=("T_wall",),
        states={"y": jnp.full((n_cells, 2), 0.5), "T": jnp.full(n_cells, T_guess)},
    )


# Totals for the whole tube.
PARAMETERS = {
    "N_cell": 20.0, "k": 0.05, "T_k": 400.0, "E": 20e3, "dh": -6e3,
    "UA_gas": 80.0, "UA_cool": 160.0, "T_cool": 390.0, "dP": 1e4,
}  # fmt: skip


def problem(n_cells=20, **changes):
    p = PARAMETERS | changes
    streams = {
        "feed": Stream(400.0, 2e5, jnp.array([2.0, 0.0])),
        "out": Stream(400.0, 2e5, jnp.array([1.0, 1.0])),
    }
    return streams, [tube("tube", "feed", "out", n_cells, p, 400.0)], [], enthalpy_model(p["dh"])


if __name__ == "__main__":
    streams, units, specs, h = problem()
    steady, own, info = solve_steady(streams, units, specs, h)
    if not info.converged:
        raise RuntimeError("Steady solve did not converge")
    print(f"Steady outlet: {float(steady['out'].T):.2f} K, y_B = {float(steady['out'].z[1]):.4f}")
    print(f"Hottest cell: {float(own['tube']['T'].max()):.2f} K")

    # Start with unreacted gas at the feed temperature and use the same unit function.
    start = {"y": jnp.tile(jnp.array([1.0, 0.0]), (20, 1)), "T": jnp.full(20, 400.0)}
    rhs, y0, n_diff, unpack, pack = assemble_dynamic(streams, units, specs, h, {"tube": start})
    inputs = pack({"feed": streams["feed"]})
    y0, init = consistent_init(rhs, 0.0, y0, inputs, n_diff)
    if not init.converged:
        raise RuntimeError("Initialization did not converge")
    for t in (5.0, 10.0, 100.0):
        r = bdf(rhs, 0.0, y0, t, inputs, n_diff=n_diff, rtol=1e-7, atol=1e-9)
        if not r.success:
            raise RuntimeError(f"Integration to {t} s failed")
        out = unpack(r.y, inputs)[0]["out"]
        print(f"t = {t:5.1f} s: {float(out.T):.2f} K, y_B = {float(out.z[1]):.4f}")
