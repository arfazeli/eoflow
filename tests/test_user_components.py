"""User component records and property models (docs/SPEC.md § 3.1, § 4.1-4.3): data path,
an off-table component against thermo, a user flash against a closed form, and the checks that
run before tracing."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eoflow.components import Component, components
from eoflow.flash import FlashResult, flash_pt, rachford_rice
from eoflow.flowsheet import Spec, Unit, assemble, solve_steady
from eoflow.thermo import h_ig, pr_h
from eoflow.units import PropertyModel, flash_drum, heater, ideal_gas_model, pr_model
from tests.test_flash import check_equilibrium, compare, thermo_flasher
from tests.test_flowsheet import S

R = 8.31446261815324  # § 3.1
# Argon, not in the built-in table: M (IUPAC), Tc, Pc, omega (CoolProp reference EOS), monatomic
# ideal gas Cp = 5/2 R, element in its standard state (Hf = 0), no C, H, O or N atoms.
AR = Component("Ar", 39.948e-3, 150.687, 4.863e6, -0.00219, 0.0, (2.5, 0, 0, 0, 0))


def test_record_equals_built_in_row():
    """A record with the built-in CH4 values gives the same Components and the same PR results."""
    ch4 = components("CH4")
    rec = Component("methane", *(float(getattr(ch4, f)[0]) for f in ("M", "Tc", "Pc", "omega",
                                                                       "Hf")),
                    tuple(map(float, ch4.cp[0])), tuple(int(a) for a in ch4.atoms[0]))  # fmt: skip
    a, b = components("CH4", "C2H6"), components(rec, "C2H6")
    assert b.names == ("methane", "C2H6")
    for f in ("M", "Tc", "Pc", "omega", "Hf", "cp", "atoms"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
    z = jnp.array([0.7, 0.3])
    assert float(pr_h(250.0, 3e6, z, a)) == float(pr_h(250.0, 3e6, z, b))


def test_off_table_component_ideal_gas_closed_form():
    """Argon's ideal-gas enthalpy is 5/2 R (T − 298.15) exactly (§ 3.4)."""
    c = components(AR, "N2")
    np.testing.assert_allclose(h_ig(500.0, c)[0], 2.5 * R * (500.0 - 298.15), rtol=1e-14)


@pytest.mark.parametrize("T", [140.0, 145.0, 150.0, 160.0])
def test_off_table_component_flash_vs_thermo(T):
    """CH4-argon PT flash with a user record equals thermo's PR flash with the same constants."""
    c = components("CH4", AR)
    z = jnp.array([0.5, 0.5])
    dev, two = compare(thermo_flasher(c), c, z, T, 2e6)
    print(f"CH4-Ar {T} K, 20 bar: two-phase {two}, max |dev| vs thermo {dev:.1e}")
    assert dev < 1e-6
    assert two == (T in (145.0, 150.0))  # two-phase band at 20 bar, one phase on either side
    if two:
        check_equilibrium(flash_pt(T, 2e6, z, c), T, 2e6, z, c)


K_CONST = jnp.array([4.0, 0.25])
CP = jnp.array([30.0, 40.0])
TWO = components(Component("light", 0.02, 200.0, 4e6, 0.0, 0.0, (3.6, 0, 0, 0, 0)),
                 Component("heavy", 0.08, 500.0, 3e6, 0.3, 0.0, (4.8, 0, 0, 0, 0)))  # fmt: skip


def constant_k_flash(T, P, z):
    """User flash: constant K values (ideal solution, no T or P dependence)."""
    beta = rachford_rice(z, K_CONST)
    x = z / (1.0 + beta * (K_CONST - 1.0))
    t = jnp.bool_(True)
    return FlashResult(beta, x, K_CONST * x, t, t)


def h_cp(s):
    return jnp.dot(s.n, CP * (s.T - 298.15))


def test_user_flash_and_enthalpy_drum_vs_closed_form():
    """A drum driven by the model's own flash: binary Rachford-Rice has the closed form
    β = −(z1 a + z2 b)/(ab), a = K1 − 1, b = K2 − 1; isothermal with one cp model, Q = 0."""
    model = PropertyModel(TWO, h_cp, constant_k_flash)
    feed = S(320.0, 1e5, [0.4, 0.6])
    streams = {"feed": feed, "vap": S(320.0, 1e5, [0.3, 0.1]), "liq": S(320.0, 1e5, [0.1, 0.5])}
    units = [Unit("D", flash_drum, ("feed",), ("vap", "liq"), {"Q": 1.0}, ("Q",))]
    S_, fr, info = solve_steady(streams, units, [Spec("vap", "T", 320.0)], model)
    assert bool(info.converged)
    a, b = K_CONST - 1.0
    beta = -(0.4 * a + 0.6 * b) / (a * b)
    x = feed.n / (1.0 + beta * (K_CONST - 1.0))
    np.testing.assert_allclose(S_["vap"].n, beta * K_CONST * x, rtol=1e-12)
    np.testing.assert_allclose(S_["liq"].n, (1.0 - beta) * x, rtol=1e-12)
    assert abs(float(fr["D"]["Q"])) < 1e-9


def test_property_models_keep_enthalpy_and_expose_flash():
    c = components("CH4", "C2H6")
    s = S(300.0, 1e6, [0.6, 0.4])
    np.testing.assert_allclose(ideal_gas_model(c)(s), jnp.dot(s.n, h_ig(300.0, c)), rtol=1e-15)
    pr = pr_model(c)
    assert ideal_gas_model(c).flash is None and pr.comps is c
    r = pr.flash(250.0, 3e6, s.z)
    np.testing.assert_array_equal(r.beta, flash_pt(250.0, 3e6, s.z, c).beta)


def heater_plant(n, model):
    streams = {"in": S(300.0, 1e5, n), "out": S(310.0, 1e5, n)}
    return streams, [Unit("H", heater, ("in",), ("out",), {"Q": 10.0})], [], model


def test_errors_before_tracing():
    with pytest.raises(ValueError, match="duplicate component names"):
        components("CH4", Component("CH4", 0.016, 190.0, 4.6e6, 0.01, 0.0, (4.5, 0, 0, 0, 0)))
    for bad, msg in [
        ({"Tc": -1.0}, "positive"),
        ({"cp": (1.0, 2.0)}, "5 coefficients"),
        ({"Pc": float("nan")}, "finite"),
        ({"atoms": (1, 0, 0)}, "atoms"),
        ({"atoms": (1.5, 0, 0, 0)}, "atoms"),
        ({"cp": None}, "finite"),
        ({"atoms": None}, "finite"),
    ]:
        rec = {**AR.__dict__, **bad}
        with pytest.raises(ValueError, match=msg):
            components(Component(**rec))
    c2, c3 = components("CH4", "C2H6"), components("CH4", "C2H6", "C3H8")
    with pytest.raises(ValueError, match="stream 'in' has 2 component flows"):
        assemble(*heater_plant([1.0, 1.0], ideal_gas_model(c3)))
    drum = {"feed": S(250.0, 3e6, [0.6, 0.4]), "vap": S(250.0, 3e6, [0.5, 0.1]),
            "liq": S(250.0, 3e6, [0.1, 0.3])}  # fmt: skip
    spec = [Spec("vap", "T", 250.0)]

    def drum_unit(**p):
        return [Unit("D", flash_drum, ("feed",), ("vap", "liq"), {"Q": 0.0, **p}, ("Q",))]

    swapped = components("C2H6", "CH4")
    with pytest.raises(ValueError, match="unit 'D': components .* do not match"):
        assemble(drum, drum_unit(comps=swapped), spec, pr_model(c2))
    with pytest.raises(ValueError, match="unit 'D': flash_drum needs a flash"):
        assemble(drum, drum_unit(), spec, ideal_gas_model(c2))
    with pytest.raises(ValueError, match="unit 'D': flash_drum needs a flash"):
        assemble(drum, drum_unit(), spec, h_cp)
    kij = jnp.array([[0.0, 0.01], [0.01, 0.0]])
    with pytest.raises(ValueError, match="kij differs"):
        assemble(drum, drum_unit(comps=c2, kij=kij), spec, pr_model(c2))
    # consistent setups assemble: drum flash from the model, or its own comps with any h
    assemble(drum, drum_unit(), spec, pr_model(c2, kij))
    assemble(drum, drum_unit(comps=c2, kij=kij), spec, pr_model(c2, kij))
    assemble(drum, drum_unit(comps=c2), spec, ideal_gas_model(c2))
    assemble(drum, drum_unit(comps=c2, kij=kij), spec, PropertyModel(c2, h_cp, constant_k_flash))

    def traced(k):
        return assemble(drum, drum_unit(comps=c2, kij=k), spec, pr_model(c2))[1]

    with pytest.raises(ValueError, match="kij is traced"):
        jax.jit(traced)(kij)
