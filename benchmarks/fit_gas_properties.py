"""Cubic fits of pure-gas Cp, viscosity and thermal conductivity for the Sabatier species
(docs/SPEC.md § 6.5). Reference: `thermo` low-pressure correlations (HEOS and REFPROP fits),
400-1100 K. Prints the coefficient table pasted into `eoflow/sabatier.py` and the fit errors.

    uv run python benchmarks/fit_gas_properties.py
"""

import numpy as np
from thermo import HeatCapacityGas, ThermalConductivityGas, ViscosityGas

CAS = {"CO2": "124-38-9", "H2": "1333-74-0", "CO": "630-08-0", "H2O": "7732-18-5",
       "CH4": "74-82-8"}  # fmt: skip
T = np.linspace(400.0, 1100.0, 141)
t = T / 1000.0


def fit(cls, cas):
    obj = cls(CASRN=cas)
    y = np.array([obj.T_dependent_property(x) for x in T])
    c = np.polyfit(t, y, 3)[::-1]  # c0 + c1 t + c2 t^2 + c3 t^3, t = T / 1000 K
    err = np.max(np.abs(np.polyval(c[::-1], t) / y - 1.0))
    return c, err, obj.method


if __name__ == "__main__":
    for name, cls in (("CP", HeatCapacityGas), ("MU", ViscosityGas),
                      ("K", ThermalConductivityGas)):  # fmt: skip
        print(f"_{name} = jnp.array([")
        for s, cas in CAS.items():
            c, err, method = fit(cls, cas)
            print(f"    [{', '.join(f'{x:.10e}' for x in c)}],  # {s}: {method}, max {err:.1e}")
        print("])")
