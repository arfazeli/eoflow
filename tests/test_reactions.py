"""Reaction sets shared between reactors (docs/SPEC.md § 3.6)."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import root

from eoflow import (
    Component,
    Flowsheet,
    Spec,
    Stream,
    Unit,
    assemble,
    assemble_dynamic,
    bdf,
    components,
    consistent_init,
    ideal_gas_model,
    prepare_steady,
    reactions,
    sabatier,
    solve_steady,
)
from eoflow.units import cstr, cstr_holdup

R = 8.314462618
T, P, F, V = 500.0, 2e5, 2.0, 0.05
K = np.array([0.9, 0.4])  # 1/s
DA = V * K * P / (R * T) / F  # Damkohler numbers of the two steps


def first_order(s, k):
    return k * s.P / (R * s.T) * s.z[:2]  # mol/(m3 s)


# A -> B -> C, all isomers, so the molar flow is constant and both reactors have closed forms.
CHAIN = reactions(("A", "B", "C"), [{"A": -1, "B": 1}, {"B": -1, "C": 1}], first_order, K)
FEED = Stream(T, P, jnp.array([F, 0.0, 0.0]))


def cp_enthalpy(s):
    return 30.0 * s.F * (s.T - 298.15)


def cstr_flowsheet(**p):
    unit = Unit("R", cstr, ("feed",), ("out",), {"V": V, "Q": 0.0, "reactions": CHAIN, **p})
    return {"feed": FEED, "out": Stream(T, P, jnp.array([1.0, 0.5, 0.5]))}, [unit], [], cp_enthalpy


def cstr_exact(da):
    a = 1.0 / (1.0 + da[0])
    b = da[0] * a / (1.0 + da[1])
    return F * np.array([a, b, 1.0 - a - b])


def test_one_set_in_three_reactors_matches_closed_forms():
    streams, units, specs, h = cstr_flowsheet()
    S, _, info = solve_steady(streams, units, specs, h)
    assert info.converged
    np.testing.assert_allclose(S["out"].n, cstr_exact(DA), rtol=1e-10)

    # Plug flow: dn/dV = source.
    r = bdf(lambda v, n, p: CHAIN.source(Stream(T, P, n)), 0.0, FEED.n, V, None, rtol=1e-9, atol=1e-11)  # fmt: skip
    assert r.success
    a = np.exp(-DA[0])
    b = DA[0] / (DA[1] - DA[0]) * (np.exp(-DA[0]) - np.exp(-DA[1]))
    np.testing.assert_allclose(r.y, F * np.array([a, b, 1.0 - a - b]), rtol=1e-7)

    # The holdup form settles at the steady CSTR.
    units = [replace(units[0], dyn=cstr_holdup)]
    M0 = {"R": P * V / (R * T) * jnp.array([1.0, 0.0, 0.0])}
    rhs, y0, n_diff, unpack, pack = assemble_dynamic(streams, units, specs, h, M0)
    inputs = pack({"feed": FEED})
    y0, init = consistent_init(rhs, 0.0, y0, inputs, n_diff)
    assert init.converged
    r = bdf(rhs, 0.0, y0, 200.0, inputs, n_diff=n_diff, rtol=1e-8, atol=1e-10)
    assert r.success
    np.testing.assert_allclose(unpack(r.y, inputs)[0]["out"].n, S["out"].n, rtol=1e-6)


def test_kinetic_parameters_override_free_and_differentiate():
    solve = prepare_steady(Flowsheet(*cstr_flowsheet(k=K)))
    k = np.array([1.5, 0.2])
    S, _, info = solve(p={"R": {"k": k}})
    assert info.converged
    exact = cstr_exact(DA * k / K)
    np.testing.assert_allclose(S["out"].n, exact, rtol=1e-10)

    # Recover both constants from the outlet composition.
    specs = [Spec("out", 0, exact[0]), Spec("out", 1, exact[1])]
    streams, _, _, h = cstr_flowsheet()
    unit = Unit("R", cstr, ("feed",), ("out",), {"V": V, "Q": 0.0, "reactions": CHAIN, "k": K},
                free=("k",))  # fmt: skip
    _, own, info = solve_steady(streams, [unit], specs, h)
    assert info.converged
    np.testing.assert_allclose(own["R"]["k"], k, rtol=1e-8)

    jac = jax.jacfwd(lambda k: CHAIN.source(Stream(T, P, jnp.array([1.0, 0.6, 0.4])), k))(K)
    c = P / (R * T) * np.array([0.5, 0.3])
    np.testing.assert_allclose(jac, [[-c[0], 0.0], [c[0], -c[1]], [0.0, c[1]]], rtol=1e-12)


def xf89(T, p):
    """Xu & Froment (1989) rates in NumPy, mol/(kg s) of fresh catalyst; p in bar (§ 6.2)."""
    co2, h2, co, h2o, ch4 = p
    RT = 8.314462618 * T
    f = 2.246 / 3.6
    k1, k2, k3 = (
        a * f * np.exp(-e / RT)
        for a, e in [(4.225e15, 240.1e3), (1.955e6, 67.13e3), (1.020e15, 243.9e3)]
    )
    K1, K2 = 1.198e13 * np.exp(-26830 / T), 1.767e-2 * np.exp(4400 / T)
    den = 1 + 8.23e-5 * np.exp(70.65e3 / RT) * co + 6.12e-9 * np.exp(82.9e3 / RT) * h2
    den += 6.65e-4 * np.exp(38.28e3 / RT) * ch4 + 1.77e5 * np.exp(-88.68e3 / RT) * h2o / h2
    r1 = k1 / h2**2.5 * (ch4 * h2o - h2**3 * co / K1)
    r2 = k2 / h2 * (co * h2o - h2 * co2 / K2)
    r3 = k3 / h2**3.5 * (ch4 * h2o**2 - h2**4 * co2 / (K1 * K2))
    return np.array([r1, r2, r3]) / den**2


def xf89_source(T, P, n):
    r1, r2, r3 = xf89(T, P / 1e5 * n / n.sum())
    return np.array([r2 + r3, 3 * r1 + r2 + 4 * r3, r1 - r2, -r1 - r2 - 2 * r3, -r1 - r3])


SAB_T, SAB_P, SAB_W = 620.0, 5e5, 0.1  # K, Pa, kg
SAB_N = np.array([1.0, 4.0, 0.01, 0.1, 0.1]) * 0.01  # mol/s


def sabatier_cstr(**p):
    comps = components(*sabatier.SPECIES)
    feed = Stream(SAB_T, SAB_P, jnp.asarray(SAB_N))
    unit = Unit("R", cstr, ("feed",), ("out",),
                {"W": SAB_W, "Q": -500.0, "reactions": sabatier.REACTIONS, **p}, free=("Q",))  # fmt: skip
    streams = {"feed": feed, "out": Stream(SAB_T, SAB_P, jnp.array([8.0, 32, 0.2, 5, 3]) * 1e-3)}
    return streams, [unit], [Spec("out", "T", SAB_T)], ideal_gas_model(comps)


def test_sabatier_set_in_cstr_and_plug_flow_matches_scipy():
    S, own, info = solve_steady(*sabatier_cstr())
    assert info.converged
    ref = root(lambda x: (x * SAB_N[0] - SAB_N - SAB_W * xf89_source(SAB_T, SAB_P, x * SAB_N[0]))
               / SAB_N[0], np.array([0.8, 3.2, 0.02, 0.5, 0.3]), tol=1e-13)  # fmt: skip
    assert ref.success
    n = np.asarray(S["out"].n)
    np.testing.assert_allclose(n, ref.x * SAB_N[0], rtol=1e-8)
    atoms = np.asarray(components(*sabatier.SPECIES).atoms)
    np.testing.assert_allclose((n @ atoms)[:3], (SAB_N @ atoms)[:3], rtol=1e-12)
    assert 0.1 < 1.0 - n[0] / SAB_N[0] < 0.9  # the comparison is away from both limits
    assert own["R"]["Q"] < 0.0  # methanation releases heat

    def rhs(w, n, p):
        return sabatier.REACTIONS.source(Stream(SAB_T, SAB_P, n))

    r = bdf(rhs, 0.0, SAB_N, SAB_W, None, rtol=1e-9, atol=1e-13)
    assert r.success
    ref = solve_ivp(lambda w, n: xf89_source(SAB_T, SAB_P, n), (0.0, SAB_W), SAB_N,
                    method="Radau", rtol=1e-11, atol=1e-14)  # fmt: skip
    np.testing.assert_allclose(r.y, ref.y[:, -1], rtol=1e-6)


def test_sabatier_parameters_differentiate():
    s = Stream(SAB_T, SAB_P, jnp.array([0.8, 3.2, 0.02, 0.5, 0.3]))
    k = sabatier.KINETICS
    grad = jax.jacfwd(lambda k: sabatier.REACTIONS.source(s, k))(k)
    for name, value in k.items():
        for i in range(value.size):
            d = 1e-5 * value[i]
            up, down = (
                sabatier.REACTIONS.source(s, k | {name: value.at[i].add(x)}) for x in (d, -d)
            )
            np.testing.assert_allclose(grad[name][:, i], (up - down) / (2 * d), rtol=1e-5,
                                       atol=1e-9 * abs(float(grad[name][0, i])))  # fmt: skip


def test_mapping_parameters_work_in_prepared_and_custom_units():
    # The unit integrates the set along the catalyst, passing it to bdf as a pytree argument.
    def plug_flow(ins, outs, p, h):
        (i,), (o,) = ins, outs
        r = bdf(lambda w, n, rx: rx.source(Stream(i.T, i.P, n)), 0.0, i.n, p["W"], p["reactions"],
                rtol=1e-8, atol=1e-12)  # fmt: skip
        return jnp.concatenate([o.n - r.y, jnp.stack([o.T - i.T, o.P - i.P])])

    streams, (unit,), _, h = sabatier_cstr()
    ref = solve_ivp(lambda w, n: xf89_source(SAB_T, SAB_P, n), (0.0, SAB_W), SAB_N,
                    method="Radau", rtol=1e-11, atol=1e-14).y[:, -1]  # fmt: skip
    pfr = Unit("R", plug_flow, ("feed",), ("out",),
               {"W": SAB_W, "reactions": sabatier.REACTIONS})  # fmt: skip
    S, _, info = prepare_steady(Flowsheet(streams, [pfr], [], h))()
    assert info.converged
    np.testing.assert_allclose(S["out"].n, ref, rtol=1e-5)

    # A mapping given as `k` of a prepared cstr: twice the rates equal twice the catalyst.
    double = sabatier.KINETICS | {"A": 2.0 * sabatier.KINETICS["A"]}
    specs = [Spec("out", "T", SAB_T)]
    twice, _, info = solve_steady(streams, [replace(unit, p={**unit.p, "W": 2 * SAB_W})], specs, h)
    assert info.converged
    S, _, info = prepare_steady(
        Flowsheet(streams, [replace(unit, p={**unit.p, "k": double})], specs, h)
    )()
    assert info.converged
    np.testing.assert_allclose(S["out"].n, twice["out"].n, rtol=1e-8)


@pytest.mark.parametrize("k", [0.9, [0.9], np.ones((2, 1)), {"a": K}])
def test_replaced_parameters_keep_their_shape(k):
    with pytest.raises(ValueError, match="kinetic parameters have shapes"):
        CHAIN.source(FEED, k)
    with pytest.raises(ValueError, match="unit 'R': kinetic parameters have shapes"):
        assemble(*cstr_flowsheet(k=k))
    if not isinstance(k, dict):
        with pytest.raises(ValueError, match="have shape"):
            solve_steady(*cstr_flowsheet(k=K), p={"R": {"k": k}})


def test_side_stream_with_other_components():
    def jacketed(ins, outs, p, h):
        (i, coolant), (o, coolant_out) = ins, outs
        same = [coolant_out.n - coolant.n, jnp.stack([coolant_out.T - coolant.T, coolant_out.P - coolant.P])]  # fmt: skip
        return jnp.concatenate([cstr((i,), (o,), p, h), *same])

    streams, (unit,), _, h = cstr_flowsheet()
    streams |= {k: Stream(300.0, 1e5, jnp.array([5.0])) for k in ("water", "water_out")}
    unit = replace(unit, fn=jacketed, ins=("feed", "water"), outs=("out", "water_out"))
    S, _, info = solve_steady(streams, [unit], [], h)
    assert info.converged
    np.testing.assert_allclose(S["out"].n, cstr_exact(DA), rtol=1e-10)


def test_nu_and_rate_ignore_other_keys():
    streams, (unit,), _, h = cstr_flowsheet()
    p = {"V": V, "Q": 0.0, "nu": CHAIN.nu, "rate": CHAIN.rates, "k": 7.0, "W": 1.0}
    S, _, info = solve_steady(streams, [replace(unit, p=p)], [], h)
    assert info.converged
    np.testing.assert_allclose(S["out"].n, cstr_exact(DA), rtol=1e-10)


def one(s, k):
    return k * s.z[:1]


def record(name, M, atoms=(0, 0, 0, 0)):
    return Component(name, M, 150.0, 5e6, 0.0, 0.0, (3.5, 0.0, 0.0, 0.0, 0.0), atoms)


def test_conservation_is_checked_when_the_data_permit():
    comps = components("CO2", "H2", "CH4", "H2O")
    good = {"CO2": -1, "H2": -4, "CH4": 1, "H2O": 2}
    rx = reactions(comps, [good], one, [1.0])
    np.testing.assert_array_equal(rx.nu, [[-1.0, -4.0, 1.0, 2.0]])
    with pytest.raises(ValueError, match=r"reaction 1 .*elements: net atoms {'H': 2.0}"):
        reactions(comps, [good, good | {"H2": -3}], lambda s, k: k, [1.0, 1.0])
    with pytest.raises(ValueError, match="'O': -1.0"):
        reactions(comps, [good | {"H2O": 1}], one, [1.0])
    # Fractional coefficients: H2 + 1/4 CO2 -> 1/4 CH4 + 1/2 H2O.
    third = {s: c / 4 for s, c in good.items()}
    reactions(comps, [third], one, [1.0])

    # Without atom counts the molar masses still give a mass balance.
    pair = components(record("X", 0.0400), record("X2", 0.0800))
    reactions(pair, [{"X": -2, "X2": 1}], one, [1.0])
    with pytest.raises(ValueError, match=r"reaction 0 does not conserve mass: net 0.04 kg/mol"):
        reactions(pair, [{"X": -1, "X2": 1}], one, [1.0])
    # Names alone carry no data to check.
    reactions(("X", "X2"), [{"X": -1, "X2": 1}], one, [1.0])


def test_construction_errors():
    names, eq = ("A", "B"), {"A": -1, "B": 1}
    with pytest.raises(ValueError, match=r"reaction 0: unknown species \['D'\]"):
        reactions(names, [{"A": -1, "D": 1}], one, [1.0])
    with pytest.raises(ValueError, match=r"returns shape \(1,\), expected \(2,\)"):
        reactions(names, [eq, eq], one, [1.0])
    with pytest.raises(ValueError, match=r"returns shape \(\), expected \(1,\)"):
        reactions(names, [eq], lambda s, k: k * s.z[0], 1.0)
    with pytest.raises(ValueError, match="per must be one of"):
        reactions(names, [eq], one, [1.0], per="mol")
    with pytest.raises(ValueError, match="duplicate species"):
        reactions(("A", "A"), [{"A": 1}], one, [1.0])
    with pytest.raises(ValueError, match="not all zero"):
        reactions(names, [{}], one, [1.0])
    with pytest.raises(ValueError, match="at least one"):
        reactions(names, [], one, [1.0])
    with pytest.raises(TypeError, match="reaction 0: must be a mapping"):
        reactions(names, [[-1, 1]], one, [1.0])
    with pytest.raises(TypeError, match="sequence of names"):
        reactions("AB", [eq], one, [1.0])


def test_flowsheet_checks_basis_species_and_stream_size():
    streams, (unit,), specs, h = sabatier_cstr()

    def build(p, h=h, fn=cstr):
        return assemble(streams, [replace(unit, p=p, fn=fn)], specs, h)

    p = dict(unit.p)
    with pytest.raises(ValueError, match="unit 'R': .*per kg, so cstr needs the catalyst mass 'W'"):
        build({"V": 1e-3, "Q": 0.0, "reactions": sabatier.REACTIONS})
    with pytest.raises(ValueError, match="either 'reactions' or 'nu' and 'rate'"):
        build(p | {"nu": sabatier.NU.T})
    with pytest.raises(ValueError, match="needs the catalyst mass 'W' .* only"):
        build(p | {"V": 1e-3})
    # The species checks cover any unit that carries a set, not only cstr.
    swapped = ideal_gas_model(components("H2", "CO2", "CO", "H2O", "CH4"))
    for fn in (cstr, lambda *a: cstr(*a)):
        with pytest.raises(ValueError, match="unit 'R': reaction species .* do not match"):
            build(p, h=swapped, fn=fn)
        with pytest.raises(ValueError, match=r"component flows per stream {'feed': 5}"):
            build({"V": V, "Q": 0.0, "reactions": CHAIN}, h=cp_enthalpy, fn=fn)


def test_flowsheet_snapshot_of_mapping_parameters_is_read_only():
    streams, (unit,), specs, h = sabatier_cstr()
    plant = Flowsheet(streams, [unit], specs, h)
    rx = plant.units[0].p["reactions"]
    with pytest.raises(TypeError):
        rx.k["A"] = 2.0 * rx.k["A"]

    # Still a pytree with the set's structure: overrides and rebuilt copies work.
    doubled = jax.tree.map(lambda x: 2.0 * x, rx)
    np.testing.assert_allclose(doubled.k["A"], 2.0 * sabatier.KINETICS["A"])
    s = streams["feed"]
    np.testing.assert_allclose(
        rx.source(s, rx.k | {"A": 2.0 * rx.k["A"]}), 2.0 * sabatier.REACTIONS.source(s), rtol=1e-12
    )
    np.testing.assert_allclose(rx.source(s, rx.k), sabatier.REACTIONS.source(s), rtol=1e-12)


def test_assembly_checks_conservation_against_the_property_model():
    comps = components(record("X", 0.0400), record("X2", 0.0800))
    rx = reactions(comps, [{"X": -2, "X2": 1}], one, [1.0])
    other = components(record("X", 0.0400), record("X2", 0.1200))  # same names, other data
    s = Stream(T, P, jnp.array([1.0, 1.0]))
    unit = Unit("R", cstr, ("feed",), ("out",), {"V": V, "Q": 0.0, "reactions": rx})
    streams = {"feed": s, "out": s}
    assemble(streams, [unit], [], ideal_gas_model(comps))
    with pytest.raises(ValueError, match="unit 'R': reaction 0 does not conserve mass"):
        assemble(streams, [unit], [], ideal_gas_model(other))
