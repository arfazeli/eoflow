"""Cooled packed-bed Sabatier reactor. Run with `python -m examples.sabatier_reactor` from the
repository root.

Base case of docs/SPEC.md § 6.8: 5 bar, GHSV 5000 1/h, 40 % of the reference coolant flow. The bed
starts hot (550 K) and full of feed gas. The end of the transient is the guess for Newton's method,
which solves the same unit for the steady state. A last run lets the catalyst deactivate for 10 h.
"""

from dataclasses import replace

import jax.numpy as jnp

from eoflow import (
    assemble_dynamic,
    bdf,
    bed_report,
    bed_streams,
    bed_unit,
    bed_widths,
    consistent_init,
    solve_steady,
)


def problem(n_cells=50, GHSV=5000.0 / 3600.0, T_f=650.0, P_f=5e5, T_cf=415.0, coolant_ratio=0.4,
            **bed):  # fmt: skip
    """Streams and unit at the given operating conditions; GHSV in 1/s, `bed` as in `bed_unit`."""
    gas, coolant = bed_streams(GHSV=GHSV, T_f=T_f, P_f=P_f, T_cf=T_cf, coolant_ratio=coolant_ratio)
    streams = {"feed": gas, "coolant": coolant, "product": gas, "coolant_out": coolant}
    unit = bed_unit("bed", ("feed", "coolant"), ("product", "coolant_out"), n_cells, gas, **bed)
    return streams, unit


if __name__ == "__main__":
    streams, unit = problem()
    # The bed has its own energy balances, so the flowsheet needs no enthalpy model.
    rhs, y, n_diff, unpack, pack = assemble_dynamic(streams, [unit], [], None, {})
    inputs = pack({k: streams[k] for k in unit.ins})
    y, init = consistent_init(rhs, 0.0, y, inputs, n_diff)
    if not init.converged:
        raise RuntimeError("Initialization did not converge")

    # The grid is made for the steady front at the inlet. The outlet temperature while the thermal
    # wave leaves the bed, around 300 s, needs more cells or a smaller `stretch` (§ 6.7).
    t = 0.0
    for t_next in (10.0, 100.0, 1000.0, 3000.0):
        r = bdf(rhs, t, y, t_next, inputs, n_diff=n_diff, rtol=1e-5, atol=1e-5)
        if not r.success:
            raise RuntimeError(f"Integration to {t_next} s failed")
        t, y = t_next, r.y
        S, free, x = unpack(y, inputs)
        T, T_out = x["bed"]["T"], S["product"].T
        print(f"t = {t:6.0f} s: hottest cell {float(T.max()):.1f} K, outlet {float(T_out):.1f} K")

    guess = replace(unit, p={**unit.p, "P": free["bed"]["P"]}, states=x["bed"])
    S, own, info = solve_steady(S, [guess], [], None)
    if not info.converged:
        raise RuntimeError("Steady solve did not converge")
    own = own["bed"]
    ins, outs = (tuple(S[k] for k in names) for names in (unit.ins, unit.outs))
    report = bed_report(ins, outs, {**unit.p, "P": own["P"]}, own)

    print(f"\nSteady state: X_CO2 = {float(report['X_CO2']):.4f}, "
          f"S_CH4 = {float(report['S_CH4']):.4f}, dP = {float(report['dP']) / 1e5:.3f} bar")  # fmt: skip
    print(f"Hot spot {float(report['T_max']):.1f} K at {1e3 * float(report['z_max']):.1f} mm, "
          f"coolant outlet {float(S['coolant_out'].T):.1f} K")  # fmt: skip
    print(f"C_t R T / P - 1 between {float(report['gas_law'].min()):.2f} and "
          f"{float(report['gas_law'].max()):.2f} (velocity closure, § 6.7)")  # fmt: skip
    if not report["laminar"]:
        print("Warning: the coolant leaves the laminar range, where its correlation jumps (§ 6.6)")

    z = jnp.cumsum(unit.p["widths"]) - 0.5 * unit.p["widths"]
    y_CH4 = own["C"][:, 4] / own["C"].sum(axis=1)
    print("\n  z [mm]   T [K]  T_c [K]  y_CH4")
    for i in range(0, z.size, 7):
        print(f"{1e3 * float(z[i]):8.1f} {float(own['T'][i]):7.1f} {float(own['Tc'][i]):8.1f} "
              f"{float(y_CH4[i]):6.3f}")  # fmt: skip

    # With the activity as a state the hot spot moves downstream as the inlet deactivates. At about
    # 14.9 h the front leaves the bed. 50 cells give X_CO2 within 0.003 up to 10 h, but not that event
    # nor the place of the flat hot spot at 10 h, 45 mm on fine grids (§ 6.9).
    streams, unit = problem(deactivation=True, widths=bed_widths(50))
    rhs, y, n_diff, unpack, pack = assemble_dynamic(streams, [unit], [], None, {})
    inputs = pack({k: streams[k] for k in unit.ins})
    y, init = consistent_init(rhs, 0.0, y, inputs, n_diff)
    z = jnp.cumsum(unit.p["widths"]) - 0.5 * unit.p["widths"]
    t = 0.0
    print()
    for hours in (1.0, 5.0, 10.0):
        r = bdf(rhs, t, y, 3600.0 * hours, inputs, n_diff=n_diff, rtol=1e-5, atol=1e-5)
        if not (init.converged and r.success):
            raise RuntimeError(f"Integration to {hours} h failed")
        t, y = 3600.0 * hours, r.y
        S, free, x = unpack(y, inputs)
        x = x["bed"]
        ins, outs = (tuple(S[k] for k in names) for names in (unit.ins, unit.outs))
        report = bed_report(ins, outs, {**unit.p, "P": free["bed"]["P"]}, x)
        print(f"{hours:4.0f} h: X_CO2 = {float(report['X_CO2']):.4f}, hot spot "
              f"{float(report['T_max']):.1f} K at {1e3 * float(report['z_max']):.0f} mm, activity "
              f"{float(x['a'].min()):.3f} to {float(x['a'].max()):.3f}")  # fmt: skip
