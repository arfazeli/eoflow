"""Pure-component constants (docs/SPEC.md § 3.1). SI units (§ 1)."""

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

# name: (M [kg/mol], Tc [K], Pc [Pa], omega, Hf [J/mol], Cp/R coefficients a0..a4, atoms C H O N)
# M: IUPAC atomic weights. Tc, Pc, omega: reference equation of state of each fluid (CoolProp
# tables). Hf: ideal gas at 298.15 K, Active Thermochemical Tables. Cp/R = sum a_k T^k:
# Poling, Prausnitz & O'Connell, 5th ed., App. A § C, valid 50-1000 K (nC4H10: 200-1000 K).
_DATA = {
    "H2": (2.01588e-3, 33.145, 1296400.0, -0.219, 0.0,
           (2.883, 3.681e-3, -7.72e-6, 6.92e-9, -2.13e-12), (0, 2, 0, 0)),
    "CO2": (44.0095e-3, 304.1282, 7377300.0, 0.22394, -393474.0,
            (3.259, 1.356e-3, 1.502e-5, -2.374e-8, 1.056e-11), (1, 0, 2, 0)),
    "CO": (28.0101e-3, 132.86, 3494000.0, 0.0497, -110525.0,
           (3.912, -3.913e-3, 1.182e-5, -1.3e-8, 5.15e-12), (1, 0, 1, 0)),
    "CH4": (16.04246e-3, 190.564, 4599200.0, 0.01142, -74534.0,
            (4.568, -8.975e-3, 3.631e-5, -3.407e-8, 1.091e-11), (1, 4, 0, 0)),
    "H2O": (18.01528e-3, 647.096, 22064000.0, 0.3443, -241822.0,
            (4.395, -4.186e-3, 1.405e-5, -1.564e-8, 6.32e-12), (0, 2, 1, 0)),
    "N2": (28.0134e-3, 126.192, 3395800.0, 0.0372, 0.0,
           (3.539, -2.61e-4, 7e-8, 1.57e-9, -9.9e-13), (0, 0, 0, 2)),
    "C2H6": (30.06904e-3, 305.322, 4872200.0, 0.0995, -83780.0,
             (4.178, -4.427e-3, 5.66e-5, -6.651e-8, 2.487e-11), (2, 6, 0, 0)),
    "C3H8": (44.09562e-3, 369.89, 4251200.0, 0.1521, -104390.0,
             (3.847, 5.131e-3, 6.011e-5, -7.893e-8, 3.079e-11), (3, 8, 0, 0)),
    "nC4H10": (58.1222e-3, 425.125, 3796000.0, 0.201, -125850.0,
               (5.547, 5.536e-3, 8.057e-5, -1.0571e-7, 4.134e-11), (4, 10, 0, 0)),
}  # fmt: skip

NAMES = tuple(_DATA)
ELEMENTS = ("C", "H", "O", "N")


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["M", "Tc", "Pc", "omega", "Hf", "cp", "atoms"],
    meta_fields=["names"],
)
@dataclass(frozen=True)
class Components:
    """Constants of an ordered component set; arrays have leading dimension len(names)."""

    names: tuple[str, ...]
    M: jax.Array
    Tc: jax.Array
    Pc: jax.Array
    omega: jax.Array
    Hf: jax.Array
    cp: jax.Array  # (n, 5), Cp/R polynomial coefficients a0..a4
    atoms: jax.Array  # (n, 4), counts of ELEMENTS


def components(*names):
    """Components for `names`, in that order. Unknown names raise KeyError."""
    rows = [_DATA[n] for n in names]
    cols = [jnp.array([r[i] for r in rows], dtype=jnp.float64) for i in range(7)]
    return Components(tuple(names), *cols)
