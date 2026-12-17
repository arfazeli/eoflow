"""Sabatier kinetics (docs/SPEC.md § 6): element balances, equilibrium constants vs thermo Gibbs
energies, rates at equilibrium, effectiveness factor vs a BVP solve, autodiff vs central FD."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_bvp

from eoflow import sabatier as sb
from eoflow.components import components

chemicals = pytest.importorskip("chemicals")
thermo = pytest.importorskip("thermo")
from chemicals.reaction import Hfg, S0g

CAS = {"CO2": "124-38-9", "H2": "1333-74-0", "CO": "630-08-0", "H2O": "7732-18-5",
       "CH4": "74-82-8"}  # fmt: skip
P_BASE = np.array([0.9, 3.6, 0.05, 0.3, 0.15]) * 1e5  # Pa, a methanation state at 5 bar


def test_stoichiometry_conserves_elements():
    atoms = np.asarray(components(*sb.SPECIES).atoms)
    assert np.all(atoms.T @ np.asarray(sb.NU) == 0.0)


def _dg_rxn(T):
    """Standard Gibbs energy of reactions I-III at 1 bar from thermo Cp and chemicals Hf, S0."""
    g = []
    for s in sb.SPECIES:
        cp = thermo.HeatCapacityGas(CASRN=CAS[s])
        h = Hfg(CAS[s]) + cp.T_dependent_property_integral(298.15, T)
        s0 = S0g(CAS[s]) + cp.T_dependent_property_integral_over_T(298.15, T)
        g.append(h - T * s0)
    return np.array(g) @ np.asarray(sb.NU)


def test_equilibrium_constants_vs_gibbs():
    """The Xu-Froment fits are within 5 % above 700 K (hot spot); they drift to ~60 % at 500 K,
    where methanation is far from equilibrium and the reverse terms do not matter."""
    for T in (700.0, 800.0, 900.0):
        ref = np.exp(-_dg_rxn(T) / (sb.R * T))
        np.testing.assert_allclose(sb.equilibrium_constants(T), ref, rtol=0.05)


def test_reaction_enthalpies_vs_hf():
    dh = np.array([Hfg(CAS[s]) for s in sb.SPECIES]) @ np.asarray(sb.NU)
    np.testing.assert_allclose(sb.DH_RXN, dh, atol=300.0)


def test_rates_vanish_at_equilibrium():
    T = 750.0
    k1, k2, _ = np.asarray(sb.equilibrium_constants(T))
    co2, h2, co, h2o, ch4 = P_BASE / 1e5
    ch4 = h2**3 * co / (k1 * h2o)  # K_I = p_CO p_H2^3 / (p_CH4 p_H2O)
    co2 = k2 * co * h2o / h2  # K_II = p_CO2 p_H2 / (p_CO p_H2O)
    r = sb.rates(T, jnp.array([co2, h2, co, h2o, ch4]) * 1e5)
    off = sb.rates(T, jnp.array([co2 / 2, h2, co, h2o, 2 * ch4]) * 1e5)  # off equilibrium
    assert np.all(np.abs(r) < 1e-12 * np.abs(off))


def test_rates_hand_value():
    """Xu & Froment in their own units (kmol, h, bar), reference activity x 2.246."""
    T = 600.0
    co2, h2, co, h2o, ch4 = P_BASE / 1e5
    k = (
        2.246
        * np.array([4.225e15, 1.955e6, 1.020e15])
        * np.exp(-np.array([240.1, 67.13, 243.9]) * 1e3 / (8.314462618 * T))
    )
    K = np.array([8.23e-5, 6.12e-9, 6.65e-4, 1.77e5]) * np.exp(
        -np.array([-70.65, -82.90, -38.28, 88.68]) * 1e3 / (8.314462618 * T)
    )
    k1 = 1.198e13 * np.exp(-26830 / T)  # bar^2
    k2 = 1.767e-2 * np.exp(4400 / T)
    den = 1 + K[0] * co + K[1] * h2 + K[2] * ch4 + K[3] * h2o / h2
    r = np.array([
        k[0] / h2**2.5 * (ch4 * h2o - h2**3 * co / k1),
        k[1] / h2 * (co * h2o - h2 * co2 / k2),
        k[2] / h2**3.5 * (ch4 * h2o**2 - h2**4 * co2 / (k1 * k2)),
    ]) / den**2 / 3.6  # kmol/(kg h) -> mol/(kg s)  # fmt: skip
    np.testing.assert_allclose(sb.rates(T, P_BASE), r, rtol=1e-12)
    assert sb.rates(T, P_BASE)[2] < 0.0  # methanation direction


def test_rates_jacobian_vs_fd():
    T, p = 700.0, jnp.asarray(P_BASE)
    f = lambda x: sb.rates(x[0], x[1:])
    x = jnp.concatenate([jnp.array([T]), p])
    J = jax.jacfwd(f)(x)
    h = 1e-6 * x
    fd = jnp.stack([(f(x.at[i].add(h[i])) - f(x.at[i].add(-h[i]))) / (2 * h[i])
                    for i in range(6)], axis=1)  # fmt: skip
    np.testing.assert_allclose(J, fd, rtol=1e-6, atol=1e-9 * jnp.max(jnp.abs(J)))


def _eta_bvp(phi):
    """Sphere, c'' + (2/x) c' = phi^2 c, c'(0) = 0, c(1) = 1; eta = 3 c'(1) / phi^2."""
    x = np.linspace(0.0, 1.0, 400)
    sol = solve_bvp(
        lambda x, y: np.vstack([y[1], phi**2 * y[0]]),
        lambda a, b: np.array([a[1], b[0] - 1.0]),
        x, np.vstack([np.ones_like(x), np.zeros_like(x)]), tol=1e-10, max_nodes=100000,
        S=np.array([[0.0, 0.0], [0.0, -2.0]]),  # the singular (2/x) c' term
    )  # fmt: skip
    assert sol.success
    return 3.0 * sol.sol(1.0)[1] / phi**2


@pytest.mark.parametrize("phi", [0.3, 2.0, 10.0])
def test_effectiveness_vs_bvp(phi):
    np.testing.assert_allclose(sb.effectiveness(phi), _eta_bvp(phi), rtol=1e-6)


def test_effectiveness_series_branch():
    a, b = 0.1 * (1 - 1e-12), 0.1 * (1 + 1e-12)
    np.testing.assert_allclose(sb.effectiveness(a), sb.effectiveness(b), rtol=1e-13)
    np.testing.assert_allclose(sb.effectiveness(0.05), _eta_bvp(0.05), rtol=1e-6)
    d = jax.grad(sb.effectiveness)
    assert d(0.0) == 0.0
    for phi in (0.05, 0.5, 3.0):
        h = 1e-6 * max(phi, 1e-2)
        fd = (sb.effectiveness(phi + h) - sb.effectiveness(phi - h)) / (2 * h)
        np.testing.assert_allclose(d(phi), fd, rtol=1e-6)


def test_thiele_and_deactivation_hand_values():
    T, P, eps, rho_s, d_p, D_m = 700.0, 5e5, 0.4, 3850.0, 3e-3, 1e-5
    k = np.asarray(sb.rate_constants(T))
    khat = k * rho_s * 0.6 / (P / (8.314462618 * T) * eps) * np.array([5**-0.5, 5, 5**-0.5])
    np.testing.assert_allclose(sb.thiele(T, P, P, D_m, eps, rho_s, d_p),
                               np.sqrt(khat) * d_p / 2 / np.sqrt(D_m), rtol=1e-12)  # fmt: skip
    rd = 2.35e8 * np.exp(-178e3 / (8.314462618 * T)) * 0.15 / 3.6 / 60.0
    np.testing.assert_allclose(sb.deactivation_rate(T, P_BASE), rd, rtol=1e-12)
