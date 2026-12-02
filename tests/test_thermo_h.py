"""Ideal-gas and Peng-Robinson enthalpy (docs/SPEC.md § 3.4) vs thermo and thermodynamic identities."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eoflow.components import components
from eoflow.thermo import T0, R, cp_ig, h_ig, pr_h, pr_lnphi

thermo = pytest.importorskip("thermo")
quad = pytest.importorskip("scipy.integrate").quad

HC = components("CH4", "C2H6", "C3H8", "nC4H10")
X_HC = jnp.array([0.4, 0.2, 0.2, 0.2])
SAB = components("H2", "CO2", "CO", "CH4", "H2O")
X_SAB = jnp.array([0.5, 0.12, 0.03, 0.2, 0.15])


def kij_random(n, seed):
    k = np.random.default_rng(seed).uniform(-0.05, 0.15, (n, n))
    k = (k + k.T) / 2
    np.fill_diagonal(k, 0.0)
    return jnp.asarray(k)


def cp_objs(c):
    return [
        thermo.HeatCapacityGas(poly_fit=(50.0, 1000.0, list(R * np.asarray(c.cp[i])[::-1])))
        for i in range(len(c.names))
    ]


def test_ideal_gas():
    cps = cp_objs(SAB)
    for T in (150.0, 298.15, 500.0, 1000.0):
        np.testing.assert_allclose(cp_ig(T, SAB), [cp(T) for cp in cps], rtol=1e-12)
        dh = [cp.T_dependent_property_integral(T0, T) for cp in cps]
        np.testing.assert_allclose(h_ig(T, SAB) - SAB.Hf, dh, rtol=1e-12, atol=1e-9)
        q = [quad(lambda t, i=i: float(cp_ig(t, SAB)[i]), T0, T, epsabs=1e-12)[0] for i in range(5)]
        np.testing.assert_allclose(h_ig(T, SAB) - SAB.Hf, q, rtol=1e-10, atol=1e-8)
    np.testing.assert_array_equal(h_ig(T0, SAB), SAB.Hf)


@pytest.mark.parametrize(
    "c,x,Ts,Ps",
    [
        (HC, X_HC, [220.0, 250.0, 300.0, 400.0], [1e5, 1e6, 3e6]),
        (SAB, X_SAB, [300.0, 600.0, 900.0], [1e5, 2e6, 5e6]),
    ],
    ids=["hydrocarbons", "sabatier"],
)
def test_vs_thermo(c, x, Ts, Ps):
    n = len(c.names)
    kij = kij_random(n, 4)
    kw = {
        "Tcs": list(map(float, c.Tc)), "Pcs": list(map(float, c.Pc)),
        "omegas": list(map(float, c.omega)), "kijs": np.asarray(kij).tolist(),
    }  # fmt: skip
    cps, Hfs, zs = cp_objs(c), list(map(float, c.Hf)), list(map(float, x))
    worst = 0.0
    for T, P in itertools.product(Ts, Ps):
        e = thermo.eos_mix.PRMIX(T=T, P=P, zs=zs, **kw)
        for ph, name, cls in (("l", "liquid", thermo.CEOSLiquid), ("g", "vapor", thermo.CEOSGas)):
            if not hasattr(e, f"H_dep_{ph}"):
                continue
            h = float(pr_h(T, P, x, c, kij, phase=name))
            hig = float(x @ h_ig(T, c))
            ref_phase = cls(thermo.PRMIX, kw, HeatCapacityGases=cps, Hfs=Hfs, T=T, P=P, zs=zs)
            for got, want in ((h - hig, getattr(e, f"H_dep_{ph}")), (h, ref_phase.H_reactive())):
                worst = max(worst, abs(got - want) / (abs(want) + 1e2))
    print(f"{c.names}: max rel error {worst:.1e}")
    assert worst <= 1e-8


@pytest.mark.parametrize("phase", ["liquid", "vapor"])
def test_departure_from_gres(phase):
    """H_dep = -R T^2 d(g_res)/dT at constant P, x, with g_res = sum x ln phi (independent)."""
    T, P, kij = 250.0, 1e6, kij_random(4, 5)
    gres = lambda T: X_HC @ pr_lnphi(T, P, X_HC, HC, kij, phase=phase)[0]
    want = -R * T**2 * jax.grad(gres)(T)
    got = pr_h(T, P, X_HC, HC, kij, phase=phase) - X_HC @ h_ig(T, HC)
    np.testing.assert_allclose(got, want, rtol=1e-9)


def test_derivatives_vs_fd():
    T, P = 250.0, 1e6
    for phase in ("liquid", "vapor"):
        f = lambda T, P, x, phase=phase: pr_h(T, P, x, HC, phase=phase)
        gT, gP, gx = jax.grad(f, argnums=(0, 1, 2))(T, P, X_HC)
        hT, hP, hx = 1e-4 * T, 1e-5 * P, 1e-6
        e = jnp.eye(4)
        fd = [
            (f(T + hT, P, X_HC) - f(T - hT, P, X_HC)) / (2 * hT),
            (f(T, P + hP, X_HC) - f(T, P - hP, X_HC)) / (2 * hP),
            jnp.array(
                [
                    (f(T, P, X_HC + hx * e[j]) - f(T, P, X_HC - hx * e[j])) / (2 * hx)
                    for j in range(4)
                ]
            ),
        ]
        for got, want in zip((gT, gP, gx), fd):
            np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
