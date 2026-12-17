"""Sabatier reactor kinetics (docs/SPEC.md § 6). SI units (§ 1) except partial pressures in bar
inside the rate expressions (§ 6.2)."""

import jax.numpy as jnp

SPECIES = ("CO2", "H2", "CO", "H2O", "CH4")  # § 6.1
R = 8.314462618  # J/(mol K), § 1

# Rows SPECIES, columns reactions I, II, III in the Xu-Froment (reforming) direction (§ 6.1).
NU = jnp.array([
    [0.0, 1.0, 1.0],
    [3.0, 1.0, 4.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, -2.0],
    [-1.0, 0.0, -1.0],
])  # fmt: skip
DH_RXN = jnp.array([206.1e3, -41.2e3, 164.9e3])  # J/mol at 298 K, constant (§ 6.1)

# Xu & Froment (1989) Tables 5-6 (§ 6.2). A in kmol/(kg h) units, x 2.246 to fresh catalyst,
# x 1000/3600 to mol/(kg s).
_A = jnp.array([4.225e15, 1.955e6, 1.020e15]) * 2.246 * 1000.0 / 3600.0
_E = jnp.array([240.1e3, 67.13e3, 243.9e3])
# Adsorption, order CO, H2, CH4, H2O: B in 1/bar (H2O dimensionless), dH in J/mol.
_B = jnp.array([8.23e-5, 6.12e-9, 6.65e-4, 1.77e5])
_DH_ADS = jnp.array([-70.65e3, -82.90e3, -38.28e3, 88.68e3])
_KD0 = 2.35e8 / 60.0  # 1/s (§ 6.3: the paper's 2.35e-8 1/min is taken as a sign typo)
_ED = 178e3


def rate_constants(T):
    """k_I, k_III in mol bar^0.5/(kg s), k_II in mol/(kg s bar)."""
    return _A * jnp.exp(-_E / (R * T))


def adsorption_constants(T):
    """K_CO, K_H2, K_CH4 in 1/bar and K_H2O (dimensionless)."""
    return _B * jnp.exp(-_DH_ADS / (R * T))


def equilibrium_constants(T):
    """K_I, K_III in bar^2 and K_II (dimensionless), Xu & Froment (1989)."""
    k1 = 1.198e13 * jnp.exp(-26830.0 / T)
    k2 = 1.767e-2 * jnp.exp(4400.0 / T)
    return jnp.stack([k1, k2, k1 * k2])


def rates(T, p):
    """Rates R_I..R_III of fresh catalyst in mol/(kg s), positive in the reforming direction.

    `p`: partial pressures in Pa, order SPECIES. p_H2 -> 0 gives NaN, not a clamp (§ 6.2).
    """
    co2, h2, co, h2o, ch4 = p / 1e5
    k = rate_constants(T)
    kco, kh2, kch4, kh2o = adsorption_constants(T)
    keq = equilibrium_constants(T)
    den = 1.0 + kco * co + kh2 * h2 + kch4 * ch4 + kh2o * h2o / h2
    return jnp.stack([
        k[0] / h2**2.5 * (ch4 * h2o - h2**3 * co / keq[0]),
        k[1] / h2 * (co * h2o - h2 * co2 / keq[1]),
        k[2] / h2**3.5 * (ch4 * h2o**2 - h2**4 * co2 / keq[2]),
    ]) / den**2  # fmt: skip


def effectiveness(phi):
    """Isothermal first-order sphere, eta = (3/phi)(1/tanh(phi) - 1/phi) (§ 6.4)."""
    # Below 0.1 the closed form cancels (error ~ 3e-16/phi^2); the Taylor series to phi^8
    # (coth x - 1/x, Bernoulli numbers) is then exact to < 1e-15.
    small = phi < 0.1
    s = jnp.where(small, 1.0, phi)  # keeps the unused branch finite under grad
    p2 = phi**2
    return jnp.where(
        small,
        1.0 - p2 / 15.0 + 2.0 * p2**2 / 315.0 - p2**3 / 1575.0 + 2.0 * p2**4 / 31185.0,
        3.0 / s * (1.0 / jnp.tanh(s) - 1.0 / s),
    )


def thiele(T, P, P_f, D_m, eps, rho_s, d_p):
    """Thiele moduli of reactions I-III (Sun et al. 2017 Eq. 16, § 6.4).

    P, P_f in Pa; D_m in m^2/s; rho_s in kg/m^3; d_p in m.
    """
    k = rate_constants(T)
    pf = P_f / 1e5
    rho_g = P / (R * T)
    scale = rho_s * (1.0 - eps) / (rho_g * eps)
    khat = k * scale * jnp.array([pf**-0.5, pf, pf**-0.5])
    return jnp.sqrt(khat * d_p**2 / (4.0 * D_m))


def deactivation_rate(T, p):
    """r_d in 1/s with da/dt = -r_d a; `p` in Pa, order SPECIES (§ 6.3)."""
    return _KD0 * jnp.exp(-_ED / (R * T)) * p[4] / p[1]
