"""Bubble and dew points and PH flash (docs/SPEC.md § 3.5) vs thermo and energy balances."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eoflow.components import components
from eoflow.flash import bubble_P, bubble_T, dew_P, dew_T, flash_h, flash_ph, flash_pt
from eoflow.thermo import pr_lnphi
from tests.test_flash import thermo_flasher

thermo = pytest.importorskip("thermo")

HC = components("CH4", "C2H6", "C3H8", "nC4H10")
Z = jnp.array([0.4, 0.2, 0.2, 0.2])
ZS = list(map(float, Z))


@pytest.fixture(scope="module")
def fl():
    return thermo_flasher(HC)


def incipient_fugacity(kind, T, P, w):
    x, y = (Z, w) if kind == "bubble" else (w, Z)
    ll = pr_lnphi(T, P, x, HC, phase="liquid")[0]
    lv = pr_lnphi(T, P, y, HC, phase="vapor")[0]
    return float(jnp.max(jnp.abs(jnp.log(x) + ll - jnp.log(y) - lv)))


def n_phases(T, P):
    return 2 if bool(flash_pt(T, P, Z, HC).two_phase) else 1


def test_saturation_vs_thermo(fl):
    worst = 0.0
    for P in (5e5, 2e6):
        for kind, fn, vf in (("bubble", bubble_T, 0.0), ("dew", dew_T, 1.0)):
            s = fn(P, Z, HC)
            T = float(s.value)
            assert bool(s.converged)
            worst = max(worst, abs(T / fl.flash(P=P, VF=vf, zs=ZS).T - 1))
            assert incipient_fugacity(kind, T, P, s.w) <= 1e-10
            below, above = (1, 2) if kind == "bubble" else (2, 1)
            assert (n_phases(T - 0.01, P), n_phases(T + 0.01, P)) == (below, above), (kind, P)
    for T in (250.0, 300.0):
        for kind, fn, vf in (("bubble", bubble_P, 0.0), ("dew", dew_P, 1.0)):
            s = fn(T, Z, HC)
            P = float(s.value)
            assert bool(s.converged)
            worst = max(worst, abs(P / fl.flash(T=T, VF=vf, zs=ZS).P - 1))
            assert incipient_fugacity(kind, T, P, s.w) <= 1e-10
            below, above = (2, 1) if kind == "bubble" else (1, 2)
            assert (n_phases(T, P - 10.0), n_phases(T, P + 10.0)) == (below, above), (kind, T)
    print(f"saturation T, P vs thermo: max rel {worst:.1e}")
    assert worst <= 1e-6


def test_ph_round_trip():
    P = 2e6
    Tb, Td = float(bubble_T(P, Z, HC).value), float(dew_T(P, Z, HC).value)
    worst = 0.0
    for T0 in (170.0, Tb - 0.05, Tb + 0.05, 250.0, 300.0, Td - 0.05, Td + 0.05, 400.0):
        H = flash_h(T0, P, Z, flash_pt(T0, P, Z, HC), HC)
        T, _, ok = flash_ph(P, H, Z, HC)
        assert bool(ok)
        worst = max(worst, abs(float(T) - T0))
    print(f"PH round trip: max |T - T0| {worst:.1e} K")
    assert worst <= 1e-8


def test_ph_vs_thermo(fl):
    """thermo's H_reactive at a PT flash gives back thermo's T through eoflow's PH flash."""
    P, worst = 2e6, 0.0
    for T0 in (180.0, 250.0, 300.0, 350.0):
        res = fl.flash(T=T0, P=P, zs=ZS)
        H = res.H() + float(Z @ HC.Hf)  # thermo's H excludes formation enthalpies
        T, _, ok = flash_ph(P, H, Z, HC)
        assert bool(ok)
        worst = max(worst, abs(float(T) - T0))
    print(f"PH vs thermo: max |T - T_thermo| {worst:.1e} K")
    assert worst <= 1e-5  # thermo's flash compositions carry ~1e-8 error (see test_flash.py)


def test_adiabatic_mixing_closes_energy():
    P = 2e6
    z1, z2 = jnp.array([0.7, 0.1, 0.1, 0.1]), jnp.array([0.1, 0.2, 0.3, 0.4])
    F1, F2, T1, T2 = 1.0, 2.0, 220.0, 360.0
    h1 = flash_h(T1, P, z1, flash_pt(T1, P, z1, HC), HC)
    h2 = flash_h(T2, P, z2, flash_pt(T2, P, z2, HC), HC)
    F, z = F1 + F2, (F1 * z1 + F2 * z2) / (F1 + F2)
    T, r, ok = flash_ph(P, (F1 * h1 + F2 * h2) / F, z, HC)
    out = F * flash_h(T, P, z, r, HC)
    closure = abs(float(out - (F1 * h1 + F2 * h2))) / abs(float(F1 * h1 + F2 * h2))
    print(f"mixing: T = {float(T):.3f} K, beta = {float(r.beta):.4f}, energy closure {closure:.1e}")
    assert bool(ok) and closure <= 1e-8
    np.testing.assert_allclose(
        F * (r.beta * r.y + (1 - r.beta) * r.x), F1 * z1 + F2 * z2, rtol=1e-13
    )


def test_derivatives_vs_fd():
    P, hP, hz = 2e6, 1e2, 1e-6
    e = jnp.eye(4)
    f = lambda P, z: bubble_T(P, z, HC).value
    gP, gz = jax.grad(f, argnums=(0, 1))(P, Z)
    np.testing.assert_allclose(gP, (f(P + hP, Z) - f(P - hP, Z)) / (2 * hP), rtol=1e-6)
    fdz = jnp.array([(f(P, Z + hz * e[j]) - f(P, Z - hz * e[j])) / (2 * hz) for j in range(4)])
    np.testing.assert_allclose(gz, fdz, rtol=1e-5, atol=1e-6)

    H = flash_h(250.0, P, Z, flash_pt(250.0, P, Z, HC), HC)
    g = lambda P, H, z: flash_ph(P, H, z, HC)[0]
    jP, jH, jz = jax.jacfwd(g, argnums=(0, 1, 2))(P, H, Z)
    hH = 1.0
    np.testing.assert_allclose(jP, (g(P + hP, H, Z) - g(P - hP, H, Z)) / (2 * hP), rtol=1e-6)
    np.testing.assert_allclose(jH, (g(P, H + hH, Z) - g(P, H - hH, Z)) / (2 * hH), rtol=1e-6)
    fdz = jnp.array(
        [(g(P, H, Z + hz * e[j]) - g(P, H, Z - hz * e[j])) / (2 * hz) for j in range(4)]
    )
    np.testing.assert_allclose(jz, fdz, rtol=1e-5, atol=1e-6)


def test_continuation_near_critical(fl):
    """From a Wilson start bubble_T fails at 80 bar; stepping from the previous point reaches it."""
    assert not bool(bubble_T(8e6, Z, HC).converged)
    g = None
    for P in np.arange(1e6, 8.01e6, 1e6):
        g = bubble_T(P, Z, HC, guess=g)
        assert bool(g.converged), P
    want = fl.flash(P=8e6, VF=0.0, zs=ZS).T
    print(f"bubble T at 80 bar by continuation: {float(g.value):.6f} K, thermo {want:.6f} K")
    assert abs(float(g.value) / want - 1) <= 1e-6


def test_other_saturation_derivatives():
    hP, hT = 1e2, 1e-3
    for f, x0, h in (
        (lambda P: dew_T(P, Z, HC).value, 2e6, hP),
        (lambda T: bubble_P(T, Z, HC).value, 250.0, hT),
        (lambda T: dew_P(T, Z, HC).value, 250.0, hT),
    ):
        np.testing.assert_allclose(jax.grad(f)(x0), (f(x0 + h) - f(x0 - h)) / (2 * h), rtol=1e-6)


@pytest.mark.slow
def test_ph_reverse_mode():
    """jax.grad through flash_ph (compiles for ~8 s, hence slow) vs central FD."""
    P = 2e6
    H = flash_h(250.0, P, Z, flash_pt(250.0, P, Z, HC), HC)
    g = lambda H: flash_ph(P, H, Z, HC)[0]
    np.testing.assert_allclose(jax.grad(g)(H), (g(H + 1.0) - g(H - 1.0)) / 2.0, rtol=1e-6)


def test_ph_out_of_range():
    T, _, ok = flash_ph(2e6, -5e5, Z, HC)  # below h(T_lo)
    assert not bool(ok) and 150.0 <= float(T) <= 1000.0
