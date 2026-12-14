"""Stream and unit-operation residuals (docs/SPEC.md § 4) vs closed forms, SciPy and thermo."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree
from scipy.optimize import brentq

from eoflow.components import components
from eoflow.flowsheet import Spec, Unit, solve_steady
from eoflow.newton import newton
from eoflow.units import (
    Stream,
    cstr,
    flash_drum,
    heater,
    ideal_gas_model,
    mixer,
    pr_model,
    separator,
    splitter,
)
from tests.test_flash import forced_two_phase, inner_newton_fails, split_outside_unit_interval

HC = components("CH4", "C2H6", "C3H8", "nC4H10")
PR = pr_model(HC)


def solve(unit, ins, guess, p, h, fixed=lambda u: u):
    """Solve unit(ins, outs, p, h) = 0 for `guess` = (outs, free p entries); returns the solution."""
    u0, unravel = ravel_pytree(guess)

    def F(u):
        outs, free = fixed(unravel(u))
        return unit(ins, outs, {**p, **free}, h)

    u, info = newton(F, u0)
    assert bool(info.converged)
    assert float(jnp.max(jnp.abs(F(u)))) < 1e-6
    return unravel(u)


def S(T, P, n):
    return Stream(jnp.float64(T), jnp.float64(P), jnp.asarray(n, jnp.float64))


def test_zero_flow_stream_is_finite():
    s = S(300.0, 1e5, [0.0, 0.0, 0.0, 0.0])
    assert float(PR(s)) == 0.0
    g = jax.grad(lambda n: PR(Stream(s.T, s.P, n)))(s.n)
    assert bool(jnp.all(jnp.isfinite(g)))


def test_mixer_constant_cp_closed_form():
    cp, Hf = jnp.array([30.0, 50.0]), jnp.array([-1e4, 2e4])

    def h(s):  # constant-cp model: closed-form mixing temperature
        return jnp.dot(s.n, Hf + cp * (s.T - 298.15))

    ins = (S(300.0, 2e5, [1.0, 0.5]), S(450.0, 1.5e5, [0.2, 2.0]), S(350.0, 3e5, [0.7, 0.0]))
    (o,), _ = solve(mixer, ins, ((S(400.0, 1e5, [1.0, 1.0]),), {}), {}, h)
    C = [float(jnp.dot(s.n, cp)) for s in ins]
    T_ref = sum(c * float(s.T) for c, s in zip(C, ins)) / sum(C)
    assert abs(float(o.T) - T_ref) < 1e-10 * T_ref
    assert abs(float(o.P) - 1.5e5) < 1e-9
    np.testing.assert_allclose(o.n, [1.9, 2.5], rtol=1e-14)


@pytest.mark.slow  # ~10 s each: compiles Newton through the PR flash
def test_mixer_pr_vs_thermo():
    from tests.test_flash import thermo_flasher

    fl = thermo_flasher(HC)
    P = 2e6
    ins = (S(220.0, P, [0.7, 0.1, 0.1, 0.1]), S(360.0, P, [0.2, 0.4, 0.6, 0.8]))
    (o,), _ = solve(mixer, ins, ((S(300.0, P, [0.9, 0.5, 0.7, 0.9]),), {}), {}, PR)
    H = sum(float(s.F) * fl.flash(T=float(s.T), P=P, zs=list(map(float, s.z))).H() for s in ins)
    want = fl.flash(P=P, H=H / float(o.F), zs=list(map(float, o.z))).T
    print(f"PR mixer vs thermo: |T - T_thermo| {abs(float(o.T) - want):.1e} K")
    assert abs(float(o.T) - want) < 1e-5  # thermo-limited, as in test_flash_ph


@pytest.mark.slow  # ~10 s each: compiles Newton through the PR flash
def test_heater_duty_pr_vs_thermo():
    from tests.test_flash import thermo_flasher

    fl = thermo_flasher(HC)
    i = S(250.0, 2e6, [0.4, 0.2, 0.2, 0.2])  # two-phase inlet
    T2, dP = 380.0, 5e4

    def fix(g):  # outlet T specified; outlet n, P and duty Q are unknown
        return (Stream(jnp.float64(T2), g["P"], g["n"]),), {"Q": g["Q"]}

    g = solve(heater, (i,), {"P": i.P, "n": i.n, "Q": 0.0}, {"dP": dP}, PR, fix)
    (o,), free = fix(g)
    zs = list(map(float, i.z))
    Q_ref = float(i.F) * (
        fl.flash(T=T2, P=2e6 - dP, zs=zs).H() - fl.flash(T=250.0, P=2e6, zs=zs).H()
    )
    print(f"PR heater duty vs thermo: rel {abs(float(free['Q']) / Q_ref - 1):.1e}")
    assert abs(float(free["Q"]) / Q_ref - 1) < 1e-6
    assert abs(float(o.P) - (2e6 - dP)) < 1e-9


@pytest.mark.slow
@pytest.mark.parametrize("T_in", [300.0, 500.0])  # two-phase drum; one-phase (all vapour)
def test_adiabatic_flash_drum_vs_thermo(T_in):
    from tests.test_flash import thermo_flasher

    fl = thermo_flasher(HC)
    i = S(T_in, 5e6, [0.4, 0.2, 0.2, 0.2])
    P2 = 1e6
    p = {"Q": 0.0, "dP": 5e6 - P2, "comps": HC}
    g = ((S(T_in - 20, P2, 0.5 * i.n), S(T_in - 20, P2, 0.5 * i.n)), {})
    (v, liq), _ = solve(flash_drum, (i,), g, p, PR)
    zs = list(map(float, i.z))
    ref = fl.flash(P=P2, H=fl.flash(T=T_in, P=5e6, zs=zs).H(), zs=zs)
    beta = float(v.F / i.F)
    print(f"drum T_in={T_in}: T {float(v.T):.4f} vs {ref.T:.4f}, beta {beta:.6f} vs {ref.VF}")
    assert abs(float(v.T) - ref.T) < 1e-5 and abs(beta - ref.VF) < 1e-6
    np.testing.assert_allclose(v.n + liq.n, i.n, rtol=0, atol=1e-14)
    if ref.VF == 1:
        assert float(liq.F) == 0.0


def test_splitter_and_separator_closed_form():
    i = S(320.0, 3e5, [1.0, 2.0, 3.0, 4.0])
    g = (S(300.0, 1e5, jnp.ones(4)),) * 3
    outs, _ = solve(splitter, (i,), (g, {}), {"s": jnp.array([0.2, 0.5])}, None)
    for o, f in zip(outs, (0.2, 0.5, 0.3)):
        np.testing.assert_allclose(o.n, f * i.n, rtol=1e-13)
        assert abs(float(o.T) - 320.0) < 1e-11 and abs(float(o.P) - 3e5) < 1e-8
    xi = jnp.array([1.0, 0.9, 0.1, 0.0])
    (a, b), _ = solve(separator, (i,), (g[:2], {}), {"xi": xi}, None)
    np.testing.assert_allclose(a.n, xi * i.n, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(b.n, (1 - xi) * i.n, rtol=1e-14, atol=1e-14)


def test_adiabatic_cstr_vs_brentq():
    """A -> B, first order, Arrhenius, constant cp: T from the scalar energy balance (brentq)."""
    cp, dH, k0, Ea, R = 75.0, -6e4, 4e6, 5e4, 8.314
    Hf = jnp.array([0.0, dH])  # heat of reaction through the enthalpy reference (§ 4.2)
    F0, T0, V, c0 = 1.0, 300.0, 0.5, 1e3  # c0 total concentration [mol/m³], constant density

    def h(s):
        return jnp.dot(s.n, Hf + cp * (s.T - 298.15))

    def rate(s):  # mol/(m³ s), liquid at constant total concentration
        return jnp.array([k0 * jnp.exp(-Ea / (R * s.T)) * c0 * s.z[0]])

    p = {"V": V, "Q": 0.0, "nu": jnp.array([[-1.0, 1.0]]), "rate": rate}
    i = S(T0, 1e5, [F0, 0.0])
    tau = V * c0 / F0

    def X(T):
        kt = k0 * np.exp(-Ea / (R * T)) * tau
        return kt / (1 + kt)

    T_ref = brentq(lambda T: T - T0 - (-dH) * X(T) / cp, T0, T0 + (-dH) / cp, xtol=1e-14)
    (o,), _ = solve(cstr, (i,), ((S(T_ref + 30, 1e5, [0.5, 0.5]),), {}), p, h)
    assert abs(float(o.T) - T_ref) < 1e-10 * T_ref
    assert abs(float(o.n[1]) - F0 * X(T_ref)) < 1e-10


def test_cstr_conserves_elements():
    c = components("CO2", "H2", "CH4", "H2O")
    nu = jnp.array([[-1.0, -4.0, 1.0, 2.0]])  # Sabatier
    p = {"V": 1e-3, "Q": -5e3, "nu": nu, "rate": lambda s: jnp.array([1e2 * s.z[0] * s.z[1]])}
    i = S(600.0, 1e6, [0.2, 0.8, 0.0, 0.0])
    (o,), _ = solve(cstr, (i,), ((i,), {}), p, ideal_gas_model(c))
    assert float(jnp.max(jnp.abs(c.atoms.T @ (o.n - i.n)))) < 1e-14


def test_flash_drum_jacobian_vs_fd():
    i = S(300.0, 5e6, [0.4, 0.2, 0.2, 0.2])
    p = {"Q": 1e3, "dP": 4e6, "comps": HC}
    outs = (S(280.0, 1e6, [0.3, 0.1, 0.05, 0.02]), S(280.0, 1e6, [0.1, 0.1, 0.15, 0.18]))
    u0, unravel = ravel_pytree((i, outs))

    def F(u):
        i, outs = unravel(u)
        return flash_drum((i,), outs, p, PR)

    J = jax.jacfwd(F)(u0)
    eps = 1e-6 * jnp.maximum(jnp.abs(u0), 1e-2)
    E = jnp.diag(eps)
    J_fd = jnp.stack([(F(u0 + E[k]) - F(u0 - E[k])) / (2 * eps[k]) for k in range(u0.size)], 1)
    err = float(jnp.max(jnp.abs(J - J_fd) / (jnp.abs(J_fd) + 1.0)))
    print(f"drum Jacobian vs central FD: {err:.1e}")
    assert err < 1e-6


FAKES = [split_outside_unit_interval, inner_newton_fails]


def drum_residual(T, P):
    """flash_drum residual, feed and both outlets at T, P. Ideal-gas enthalpy, so only the drum's
    own use of the flash is under test (§ 4.2)."""
    i = S(T, P, [0.4, 0.2, 0.2, 0.2])
    outs = (S(T, P, [0.3, 0.1, 0.05, 0.02]), S(T, P, [0.1, 0.1, 0.15, 0.18]))
    return flash_drum((i,), outs, {"Q": 0.0, "comps": HC}, ideal_gas_model(HC))


@pytest.mark.parametrize("fake", FAKES)
def test_failed_flash_propagates_to_drum_and_enthalpy(fake):
    """A failed flash gives a non-finite drum residual and enthalpy, which Newton's finite check
    rejects (§ 2.2, § 4.2); stable feeds and zero-flow streams are unaffected."""
    two = S(300.0, 2e6, [0.4, 0.2, 0.2, 0.2])  # unstable at 300 K, 20 bar
    assert bool(jnp.isfinite(PR(two))) and bool(jnp.all(jnp.isfinite(drum_residual(300.0, 2e6))))
    with forced_two_phase(fake):
        assert not bool(jnp.isfinite(PR(two)))
        r = drum_residual(300.0, 2e6)
        assert bool(jnp.all(jnp.isnan(r[:8]))) and bool(jnp.all(jnp.isfinite(r[8:])))
        for T, P in ((400.0, 1e5), (150.0, 5e6)):  # stable vapour, stable liquid
            assert bool(jnp.isfinite(PR(S(T, P, [0.4, 0.2, 0.2, 0.2]))))
            assert bool(jnp.all(jnp.isfinite(drum_residual(T, P))))
        # zero flow: placeholder composition (unstable here) is not flashed into the result
        assert float(PR(S(300.0, 2e6, [0.0, 0.0, 0.0, 0.0]))) == 0.0


@pytest.mark.slow  # compiles Newton through the PR flash, twice
@pytest.mark.parametrize("fake", FAKES)
def test_solve_steady_rejects_failed_flash(fake):
    """A drum cooled to 250 K at 20 bar converges; with a persistent flash failure it must not."""
    f = S(300.0, 2e6, [0.4, 0.2, 0.2, 0.2])
    streams = {
        "feed": f,
        "vap": S(250.0, 2e6, [0.35, 0.1, 0.05, 0.02]),
        "liq": S(250.0, 2e6, [0.05, 0.1, 0.15, 0.18]),
    }
    units = [Unit("D", flash_drum, ("feed",), ("vap", "liq"), {"Q": -1e5, "comps": HC}, ("Q",))]
    specs = [Spec("vap", "T", 250.0)]
    S_, _, info = solve_steady(streams, units, specs, PR)
    assert bool(info.converged) and 0.0 < float(S_["vap"].F / f.F) < 1.0
    with forced_two_phase(fake):
        S_, _, info = solve_steady(streams, units, specs, PR)
    print(f"{fake.__name__}: converged {bool(info.converged)}, {int(info.n_iter)} it")
    assert not bool(info.converged)
