"""EO flowsheet assembly and steady state (docs/SPEC.md § 4.3) vs closed forms and thermo."""

import jax.numpy as jnp
import numpy as np
import pytest

from eoflow.bdf import bdf
from eoflow.components import components
from eoflow.flowsheet import (
    Spec,
    Unit,
    assemble,
    assemble_dynamic,
    solve_sequential,
    solve_steady,
    to_mermaid,
)
from eoflow.newton import consistent_init
from eoflow.units import (
    Stream,
    cstr,
    cstr_holdup,
    flash_drum,
    heater,
    mixer,
    pr_model,
    separator,
    splitter,
)

CP, HF = jnp.array([30.0, 50.0]), jnp.array([-1e4, -3e4])
F0, VK, XI, S_PURGE, P0 = 1.0, 2.0, jnp.array([0.9, 0.05]), 0.1, 2e5


def S(T, P, n):
    return Stream(jnp.float64(T), jnp.float64(P), jnp.asarray(n, jnp.float64))


def h_cp(s):  # constant-cp model, elements reference through HF
    return jnp.dot(s.n, HF + CP * (s.T - 298.15))


def rate(s):  # first order in A per unit volume; V k = VK
    return jnp.array([VK * s.n[0]])


def recycle(purge_free=False):
    """feed -> mixer -> CSTR (A -> B, outlet T specified) -> separator -> purge splitter."""
    g = S(330.0, P0, [0.5, 0.5])
    names = ("mix", "rx", "top", "bot", "purge", "rec")
    streams = {"feed": S(300.0, P0, [F0, 0.0]), **{k: g for k in names}}
    split = {"s": 0.3 if purge_free else S_PURGE}
    units = [
        Unit("M", mixer, ("feed", "rec"), ("mix",)),
        Unit("R", cstr, ("mix",), ("rx",),
             {"V": 1.0, "Q": 0.0, "nu": jnp.array([[-1.0, 1.0]]), "rate": rate}, free=("Q",)),
        Unit("SEP", separator, ("rx",), ("top", "bot"), {"xi": XI}),
        Unit("SPL", splitter, ("top",), ("purge", "rec"), split,
             free=("s",) if purge_free else ()),
    ]  # fmt: skip
    specs = [Spec("rx", "T", 350.0)]
    return streams, units, specs


def closed_form():
    a = 1.0 / (1.0 + VK)
    g = (1 - S_PURGE) * XI[0] * a
    A_in = F0 / (1 - g)
    B_out = (1 - a) * A_in / (1 - (1 - S_PURGE) * XI[1])
    return A_in, a * A_in, B_out


def test_recycle_vs_closed_form_and_balances():
    streams, units, specs = recycle()
    S_, fr, info = solve_steady(streams, units, specs, h_cp)
    assert bool(info.converged)
    A_in, A_out, B_out = closed_form()
    np.testing.assert_allclose(S_["mix"].n[0], A_in, rtol=1e-10)
    np.testing.assert_allclose(S_["rx"].n, [A_out, B_out], rtol=1e-10)
    np.testing.assert_allclose(S_["purge"].n, S_PURGE * XI * S_["rx"].n, rtol=1e-10)
    assert abs(float(S_["rx"].T) - 350.0) < 1e-10

    prod = S_["purge"].n + S_["bot"].n
    gen = 1.0 * jnp.array([[-1.0, 1.0]]).T @ rate(S_["rx"])
    assert float(jnp.max(jnp.abs(prod - S_["feed"].n - gen))) < 1e-12
    dH = h_cp(S_["purge"]) + h_cp(S_["bot"]) - h_cp(S_["feed"])
    Q = fr["R"]["Q"]
    print(f"recycle: Newton {int(info.n_iter)} it, energy closure {abs(dH / Q - 1):.1e}")
    assert abs(float(dH / Q) - 1) < 1e-9


def test_dof_swap_returns_purge_fraction():
    streams, units, specs = recycle()
    base, _, _ = solve_steady(streams, units, specs, h_cp)
    streams, units, specs = recycle(purge_free=True)
    specs = specs + [Spec("purge", "F", float(base["purge"].F))]
    _, fr, info = solve_steady(streams, units, specs, h_cp)
    assert bool(info.converged)
    assert abs(float(fr["SPL"]["s"]) - S_PURGE) < 1e-10


def test_to_mermaid_edges():
    streams, units, specs = recycle()
    S_, _, _ = solve_steady(streams, units, specs, h_cp)
    m = to_mermaid(units, S_, labels={"feed": "F<sub>0</sub>"}, unit="mol/s")
    lines = m.splitlines()
    assert lines[0] == "flowchart LR"
    assert sum("-->" in x for x in lines) == 7  # one edge per stream
    assert '  in_feed -->|"F<sub>0</sub> = 1 mol/s"| M' in lines
    assert any(x.startswith('  SPL -->|"rec = ') and x.endswith("| M") for x in lines)  # recycle
    assert sum(x.startswith("  out_") for x in lines) == 2  # products: bot, purge


@pytest.mark.parametrize(
    "case, msg",
    [
        ("dof", "degrees of freedom 1"),
        ("spec_feed", "feed stream 'feed'"),
        ("two_producers", "'rec' is outlet SPL.out[1] and outlet H.out[0]"),
        ("two_consumers", "'bot' is inlet H.in[0] and inlet H2.in[0]"),
        ("repeated_inlet", "'bot' is inlet H.in[0] and inlet H.in[1]"),
        ("spec_index", "component index in 0..1"),
        ("spec_var", "var must be"),
        ("unknown", "unknown stream 'nope'"),
        ("free_key", "free keys ['Qx']"),
    ],
)
def test_structural_errors(case, msg):
    streams, units, specs = recycle()
    if case == "dof":
        specs = []
    elif case == "spec_feed":
        specs = [Spec("feed", "T", 300.0)]
    elif case == "two_producers":
        units = units + [Unit("H", heater, ("bot",), ("rec",), {"Q": 0.0})]
    elif case == "two_consumers":  # one feed counted twice would create material
        streams = {**streams, "x1": streams["mix"], "x2": streams["mix"]}
        units = units + [Unit("H", heater, ("bot",), ("x1",), {"Q": 0.0}),
                         Unit("H2", heater, ("bot",), ("x2",), {"Q": 0.0})]  # fmt: skip
    elif case == "repeated_inlet":
        streams = {**streams, "x1": streams["mix"]}
        units = units + [Unit("H", mixer, ("bot", "bot"), ("x1",))]
    elif case == "spec_index":  # JAX would clamp index 5 to the last component
        specs = specs + [Spec("purge", 5, 0.1)]
    elif case == "spec_var":
        specs = specs + [Spec("purge", "n", 0.1)]
    elif case == "unknown":
        units = units + [Unit("H", heater, ("nope",), ("x",), {"Q": 0.0})]
    elif case == "free_key":
        units = units[:1] + [Unit("R2", heater, ("mix",), ("rx",), {"Q": 0.0}, ("Qx",))]
    with pytest.raises(ValueError) as e:
        assemble(streams, units, specs, h_cp)
    assert msg in str(e.value)
    if case == "dof":
        assert "R.Q" in str(e.value)


def pr_recycle():
    """PR cooler, drum and vapour recycle: (streams, free, info, h, feed, thermo beta)."""
    from tests.test_flash import thermo_flasher

    hc = components("CH4", "C2H6", "C3H8", "nC4H10")
    h = pr_model(hc)
    P, T = 2e6, 250.0
    f = S(300.0, P, [0.4, 0.2, 0.2, 0.2])
    streams = {
        "feed": f, "mix": S(T, P, 1.3 * f.n), "cold": S(T, P, 1.3 * f.n),
        "vap": S(T, P, [0.4, 0.05, 0.02, 0.01]), "liq": S(T, P, [0.1, 0.2, 0.25, 0.25]),
        "purge": S(T, P, [0.2, 0.02, 0.01, 0.0]), "rec": S(T, P, [0.2, 0.02, 0.01, 0.0]),
    }  # fmt: skip
    units = [
        Unit("M", mixer, ("feed", "rec"), ("mix",)),
        Unit("C", heater, ("mix",), ("cold",), {"Q": -1e5}, free=("Q",)),
        Unit("D", flash_drum, ("cold",), ("vap", "liq"), {"Q": 0.0, "comps": hc}),
        Unit("SPL", splitter, ("vap",), ("purge", "rec"), {"s": 0.5}),
    ]
    S_, fr, info = solve_steady(streams, units, [Spec("cold", "T", T)], h)
    ref = thermo_flasher(hc).flash(T=T, P=P, zs=list(map(float, S_["cold"].z)))
    return S_, fr, info, h, f, ref.VF


def test_sequential_without_tears_equals_eo():
    feed = S(300.0, P0, [1.0, 0.5])
    streams = {"feed": feed, "out": S(320.0, P0, [1.0, 0.5])}
    units = [Unit("H", heater, ("feed",), ("out",), {"Q": 2e3})]
    S_sm, _, info = solve_sequential(streams, units, [], h_cp, [])
    S_eo, _, _ = solve_steady(streams, units, [], h_cp)
    assert info["converged"] and info["passes"] == 1
    assert abs(float(S_sm["out"].T - S_eo["out"].T)) < 1e-9


@pytest.mark.slow  # compiles the BDF integrator on the flowsheet DAE
def test_holdup_tank_step_response_vs_analytic():
    """Inert, perfectly mixed tank (holdup M, flow F): outlet 1 - exp(-t F/M) after a step."""
    M, F = 2.0, 0.5
    streams = {"feed": S(300.0, P0, [0.0, F]), "out": S(300.0, P0, [F, 0.0])}
    p = {"V": 1.0, "Q": 0.0, "nu": jnp.zeros((1, 2)), "rate": lambda s: jnp.zeros(1)}
    units = [Unit("tank", cstr, ("feed",), ("out",), p, dyn=cstr_holdup)]
    rhs, y0, n_diff, unpack, pack = assemble_dynamic(
        streams, units, [], h_cp, {"tank": jnp.array([M, 0.0])}
    )
    pf = pack({"feed": streams["feed"]})
    y0, ci = consistent_init(rhs, 0.0, y0, pf, n_diff)
    assert bool(ci.converged)
    for k in (1.0, 2.0):  # t = tau, 2 tau
        r = bdf(rhs, 0.0, y0, k * M / F, pf, n_diff=n_diff, rtol=1e-10, atol=1e-12)
        x_B = float(unpack(r.y, pf)[0]["out"].z[1])
        print(f"tank t = {k:g} tau: x_B {x_B:.10f} vs {1 - np.exp(-k):.10f}")
        assert bool(r.success) and abs(x_B - (1 - np.exp(-k))) < 1e-7


@pytest.mark.slow  # compiles Newton through the PR flash
def test_pr_vapour_recycle_vs_thermo():
    S_, fr, info, h, f, ref_beta = pr_recycle()
    assert bool(info.converged)
    prod = S_["purge"].n + S_["liq"].n
    assert float(jnp.max(jnp.abs(prod - f.n))) < 1e-12
    dH = h(S_["purge"]) + h(S_["liq"]) - h(f)
    assert abs(float(dH / fr["C"]["Q"]) - 1) < 1e-8
    beta = float(S_["vap"].F / S_["cold"].F)
    print(f"PR recycle: Newton {int(info.n_iter)} it, beta {beta:.8f} vs thermo {ref_beta:.8f}")
    assert abs(float(S_["vap"].T) - 250.0) < 1e-6 and abs(beta - ref_beta) < 1e-6
