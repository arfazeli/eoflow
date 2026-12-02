"""Component data (docs/SPEC.md § 3.1): transcription against the cited tables, then agreement
with independent compilations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eoflow.components import ELEMENTS, NAMES, components

chemicals = pytest.importorskip("chemicals")
thermo = pytest.importorskip("thermo")
from chemicals import acentric, critical, heat_capacity, reaction

CAS = {
    "H2": "1333-74-0", "CO2": "124-38-9", "CO": "630-08-0", "CH4": "74-82-8",
    "H2O": "7732-18-5", "N2": "7727-37-9", "C2H6": "74-84-0", "C3H8": "74-98-6",
    "nC4H10": "106-97-8",
}  # fmt: skip
R = 8.314462618  # § 1
C = components(*NAMES)


def ref(fn, method):
    return np.array([fn(CAS[n], method=method) for n in NAMES], dtype=float)


def test_transcription():
    """Values equal the tables they cite (catches typos, not source errors)."""
    heat_capacity._load_Cp_data()
    np.testing.assert_allclose(C.Tc, ref(critical.Tc, "HEOS"), rtol=1e-12)
    np.testing.assert_allclose(C.Pc, ref(critical.Pc, "HEOS"), rtol=1e-12)
    np.testing.assert_allclose(C.omega, ref(acentric.omega, "HEOS"), rtol=1e-12)
    np.testing.assert_allclose(C.Hf, ref(reaction.Hfg, "ATCT_G"), rtol=1e-12)
    np.testing.assert_allclose(C.M, [chemicals.MW(CAS[n]) / 1e3 for n in NAMES], rtol=1e-12)
    poling = heat_capacity.Cp_data_Poling.loc[[CAS[n] for n in NAMES]]
    np.testing.assert_allclose(C.cp, poling[[f"a{i}" for i in range(5)]].to_numpy(), rtol=1e-12)
    for n, row in zip(NAMES, np.asarray(C.atoms)):
        f = chemicals.simple_formula_parser(chemicals.search_chemical(CAS[n]).formula)
        assert tuple(row) == tuple(f.get(e, 0) for e in ELEMENTS), n


def test_independent_compilations():
    """Agreement with sources other than the cited ones, within their known spread."""
    psrk = lambda fn: ref(fn, "PSRK")
    tc, pc, om = (
        np.abs(C.Tc / psrk(critical.Tc) - 1),
        np.abs(C.Pc / psrk(critical.Pc) - 1),
        np.abs(C.omega - psrk(acentric.omega)),
    )
    print(f"vs PSRK: Tc {tc.max():.2e}, Pc {pc.max():.2e} rel; omega {om.max():.4f} abs")
    assert tc.max() <= 2e-3 and pc.max() <= 6e-3 and om.max() <= 0.01

    hf = [(n, float(C.Hf[i])) for i, n in enumerate(NAMES) if n not in ("H2", "N2")]
    d_hf = max(abs(h - reaction.Hfg(CAS[n], method="WEBBOOK")) for n, h in hf)
    print(f"Hf vs NIST WebBook: max {d_hf:.0f} J/mol")
    assert d_hf <= 500.0
    assert C.Hf[NAMES.index("H2")] == 0.0 and C.Hf[NAMES.index("N2")] == 0.0

    T = np.linspace(298.15, 1000.0, 50)
    worst = 0.0
    for i, n in enumerate(NAMES):
        cp = R * np.polyval(np.asarray(C.cp[i])[::-1], T)
        trc = thermo.HeatCapacityGas(CASRN=CAS[n], method="TRCIG")
        worst = max(worst, np.max(np.abs(cp / np.array([trc(t) for t in T]) - 1)))
    print(f"Cp vs TRC ideal gas, 298-1000 K: max {worst:.2%}")
    assert worst <= 0.02


def test_pytree_and_selection():
    c = components("CO2", "H2")
    assert c.names == ("CO2", "H2") and float(c.Tc[0]) == 304.1282
    leaves, treedef = jax.tree.flatten(c)
    assert len(leaves) == 7 and jax.tree.unflatten(treedef, leaves).names == c.names
    tr = jax.jit(lambda c, T: T / c.Tc)(c, 300.0)
    np.testing.assert_allclose(tr, 300.0 / jnp.array([304.1282, 33.145]), rtol=1e-15)
    with pytest.raises(KeyError):
        components("Ar")
