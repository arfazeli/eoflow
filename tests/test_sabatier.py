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


# --- Properties and transport (§ 6.5-6.6) ----------------------------------------------------


@pytest.mark.parametrize(
    "cls, tol",
    [("HeatCapacityGas", 3e-3), ("ViscosityGas", 5e-3), ("ThermalConductivityGas", 1.5e-2)],
)
def test_pure_gas_fits_vs_thermo(cls, tol):
    """Off the fit grid; the fit errors are stated in § 6.5."""
    fn = {"HeatCapacityGas": sb.gas_cp, "ViscosityGas": sb.gas_viscosity,
          "ThermalConductivityGas": sb.gas_conductivity}[cls]  # fmt: skip
    T = np.linspace(403.7, 1096.3, 37)
    for i, s in enumerate(sb.SPECIES):
        obj = getattr(thermo, cls)(CASRN=CAS[s])
        ref = np.array([obj.T_dependent_property(x) for x in T])
        np.testing.assert_allclose(jax.vmap(fn)(T)[:, i], ref, rtol=tol, err_msg=s)


Y_MIX = [
    np.array([0.2, 0.8, 0.0, 0.0, 0.0]),  # feed
    np.array([0.1, 0.5, 0.02, 0.18, 0.2]),  # mid-bed
    np.array([0.02, 0.1, 0.01, 0.45, 0.42]),  # near full conversion
]


def test_mixture_viscosity_vs_chemicals_wilke():
    from chemicals.viscosity import Wilke

    for y in Y_MIX:
        for T in (500.0, 800.0):
            mu = np.asarray(sb.gas_viscosity(T))
            ref = Wilke(list(y), list(mu), list(np.asarray(sb.M) * 1e3))
            np.testing.assert_allclose(sb.mixture_viscosity(T, y), ref, rtol=1e-12)


def test_mixture_conductivity_vs_lindsay_bromley():
    """A different mixing rule on the same pure values: agreement within 8 % (measured 7.2 %,
    H2-rich feed at 900 K)."""
    from chemicals import Tb
    from chemicals.thermal_conductivity import Lindsay_Bromley

    tbs = [Tb(CAS[s]) for s in sb.SPECIES]
    for y in Y_MIX:
        for T in (500.0, 700.0, 900.0):
            mu, k = np.asarray(sb.gas_viscosity(T)), np.asarray(sb.gas_conductivity(T))
            ref = Lindsay_Bromley(T, list(y), list(k), list(mu), tbs, list(np.asarray(sb.M) * 1e3))
            np.testing.assert_allclose(sb.mixture_conductivity(T, y), ref, rtol=0.08)


def test_mixture_properties_grad_vs_fd():
    for fn in (sb.mixture_viscosity, sb.mixture_conductivity):
        f = lambda x, fn=fn: fn(x[0], x[1:])
        x = jnp.concatenate([jnp.array([700.0]), jnp.asarray(Y_MIX[1])])
        g = jax.grad(f)(x)
        h = 1e-6 * jnp.maximum(jnp.abs(x), 1e-2)
        fd = jnp.array([(f(x.at[i].add(h[i])) - f(x.at[i].add(-h[i]))) / (2 * h[i])
                        for i in range(6)])  # fmt: skip
        np.testing.assert_allclose(g, fd, rtol=1e-6, atol=1e-9 * jnp.max(jnp.abs(g)))


def test_diffusivity_vs_chapman_enskog():
    """Fuller vs Chapman-Enskog (Poling Eq. 11-3.2) with Lennard-Jones constants of Poling
    App. B (CO2 3.941 A, 195.2 K; H2 2.827 A, 59.7 K) and the Neufeld collision integral: two
    estimates, each good to about 5-10 %; measured 7-11 % at 300-900 K."""
    from chemicals import collision_integral_Neufeld_Janzen_Aziz as omega

    sig, ek = (3.941 + 2.827) / 2, np.sqrt(195.2 * 59.7)
    m_ab = 2.0 / (1.0 / 44.0095 + 1.0 / 2.01588)
    for T in (300.0, 500.0, 700.0, 900.0):
        P = 5e5
        ref = 2.66e-7 * T**1.5 / (P / 1e5 * np.sqrt(m_ab) * sig**2 * omega(T / ek, 1, 1))
        np.testing.assert_allclose(sb.diffusivity(T, P), ref, rtol=0.12)
    np.testing.assert_allclose(sb.diffusivity(700.0, 1e5) / sb.diffusivity(700.0, 5e5), 5.0)


def test_alumina_cp_vs_crc():
    """Sun 2016 fit vs the CRC standard-state value of corundum at 298.15 K (0.9 %)."""
    ref = thermo.HeatCapacitySolid(CASRN="1344-28-1")(298.15) / 101.9613e-3
    np.testing.assert_allclose(sb.solid_cp(298.15), ref, rtol=0.02)


def test_salt_fits_vs_datasheet():
    """Fit errors against the Dynalene MS-2 table they were fitted to (§ 6.5)."""
    T = np.asarray(sb._MS2_T)
    for fn, data, sl, tol in [
        (sb.salt_density, sb._MS2_RHO, slice(None), 3e-3),
        (sb.salt_cp, sb._MS2_CP, slice(None), 3e-3),
        (sb.salt_conductivity, sb._MS2_K, slice(2, None), 1e-12),
        (sb.salt_viscosity, sb._MS2_MU, slice(None), 3.5e-2),  # table has 2 significant figures
    ]:
        np.testing.assert_allclose(fn(T[sl]), data, rtol=tol)
    # Data-sheet headline values at 300 C: 0.50 W/(m K), 1.59 kJ/(kg K), 1890 kg/m^3, 4.0 mPa s.
    np.testing.assert_allclose(
        [sb.salt_conductivity(573.15), sb.salt_cp(573.15), sb.salt_density(573.15),
         sb.salt_viscosity(573.15)], [0.50, 1590.0, 1890.0, 4.0e-3], rtol=0.035)  # fmt: skip


def test_areas_reproduce_sun17_table1():
    A_r, A_c, a_rhe, a_che, a_rhl = sb.areas(0.2, 0.02, 0.002, 13)
    np.testing.assert_allclose([A_r * 1.0, A_c * 1.0], [0.0255, 0.0041], atol=5e-5)  # L = 1 m
    # Wall areas per length from the circumferences directly: both sides use the outer tube surface.
    np.testing.assert_allclose([a_rhe * A_r, a_che * A_c], 13 * np.pi * 0.024)
    np.testing.assert_allclose(a_rhl * A_r, np.pi * 0.2)


def test_coolant_nusselt_branches():
    """Laminar branch vs Hausen's constant 0.0668 (Incropera Eq. 8.57) within 3 %; turbulent
    branch vs Gnielinski within 20 %. The base case (5 bar, GHSV 5000 1/h, G_c/G_c0 = 0.4)
    has Re_c = 18; GHSV 25,000 1/h at 20 bar with 700 K salt reaches Re_c ~ 9000."""
    k, D, L = 0.5, 0.02, 1.0
    for re, pr in [(50.0, 30.0), (1500.0, 10.0)]:
        gz = re * pr * D / L
        hausen = 3.66 + 0.0668 * gz / (1 + 0.04 * gz ** (2 / 3))
        np.testing.assert_allclose(sb.h_coolant_wall(k, re, pr, D, L) * D / k, hausen, rtol=0.03)
    re, pr = 2e4, 8.0
    f = (0.790 * np.log(re) - 1.64) ** -2
    gn = (f / 8) * (re - 1000) * pr / (1 + 12.7 * np.sqrt(f / 8) * (pr ** (2 / 3) - 1))
    np.testing.assert_allclose(sb.h_coolant_wall(k, re, pr, D, L) * D / k, gn, rtol=0.2)
    # Transition branch is used between 2030 and 4000 (hand value).
    nu = 0.012 * (3000.0**0.87 - 280.0) * 10.0**0.4 * (1 + 0.02 ** (2 / 3))
    np.testing.assert_allclose(sb.h_coolant_wall(k, 3000.0, 10.0, D, L) * D / k, nu)


def test_bed_closures_hand_values():
    D_m, v, eps, d_p, k_g, re = 6e-5, 0.5, 0.4, 3e-3, 0.2, 40.0
    np.testing.assert_allclose(
        sb.axial_dispersion(D_m, v, eps, d_p), eps * (D_m / eps**-0.5 + 0.5 * d_p * v)
    )
    np.testing.assert_allclose(sb.bed_conductivity(k_g, re), k_g * (8 + 0.05 * 40**1.09))
    h_wr = sb.h_bed_wall(k_g, re, d_p)
    np.testing.assert_allclose(h_wr * d_p / k_g, 24 + 0.34 * 40**0.77)
    u = sb.u_exchange(h_wr, 500.0, 0.002)
    np.testing.assert_allclose(1 / u, 1 / h_wr + 0.002 / 16 + 1 / 500)
