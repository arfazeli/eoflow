"""Sabatier reactor kinetics, properties and transport closures (docs/SPEC.md § 6). SI units (§ 1) except partial pressures in bar
inside the rate expressions (§ 6.2)."""

import jax.numpy as jnp

from eoflow.components import components
from eoflow.reactions import reactions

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
# Parameters of `rates`, in the units above. To change some, pass a copy: KINETICS | {...}.
KINETICS = {"A": _A, "E": _E, "B": _B, "dH_ads": _DH_ADS}
_KD0 = 2.35e8 / 60.0  # 1/s (§ 6.3: the paper's 2.35e-8 1/min is taken as a sign typo)
_ED = 178e3


def rate_constants(T, k=KINETICS):
    """k_I, k_III in mol bar^0.5/(kg s), k_II in mol/(kg s bar)."""
    return k["A"] * jnp.exp(-k["E"] / (R * T))


def adsorption_constants(T, k=KINETICS):
    """K_CO, K_H2, K_CH4 in 1/bar and K_H2O (dimensionless)."""
    return k["B"] * jnp.exp(-k["dH_ads"] / (R * T))


def equilibrium_constants(T):
    """K_I, K_III in bar^2 and K_II (dimensionless), Xu & Froment (1989)."""
    k1 = 1.198e13 * jnp.exp(-26830.0 / T)
    k2 = 1.767e-2 * jnp.exp(4400.0 / T)
    return jnp.stack([k1, k2, k1 * k2])


def rates(T, p, kinetics=KINETICS):
    """Rates R_I..R_III of fresh catalyst in mol/(kg s), positive in the reforming direction.

    `p`: partial pressures in Pa, order SPECIES. p_H2 -> 0 gives NaN, not a clamp (§ 6.2).
    `kinetics` has the entries of `KINETICS`.
    """
    co2, h2, co, h2o, ch4 = p / 1e5
    k = rate_constants(T, kinetics)
    kco, kh2, kch4, kh2o = adsorption_constants(T, kinetics)
    keq = equilibrium_constants(T)
    den = 1.0 + kco * co + kh2 * h2 + kch4 * ch4 + kh2o * h2o / h2
    return jnp.stack([
        k[0] / h2**2.5 * (ch4 * h2o - h2**3 * co / keq[0]),
        k[1] / h2 * (co * h2o - h2 * co2 / keq[1]),
        k[2] / h2**3.5 * (ch4 * h2o**2 - h2**4 * co2 / keq[2]),
    ]) / den**2  # fmt: skip


# Reactions I-III with these rates as a set any reactor can use (§ 3.6), per kg of fresh catalyst.
REACTIONS = reactions(
    components(*SPECIES),
    [dict(zip(SPECIES, column)) for column in NU.T.tolist()],
    lambda s, k: rates(s.T, s.P * s.z, k),
    KINETICS,
    per="kg",
)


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


def thiele(T, P, P_f, D_m, eps, rho_s, d_p, kinetics=KINETICS):
    """Thiele moduli of reactions I-III (Sun et al. 2017 Eq. 16, § 6.4).

    P, P_f in Pa; D_m in m^2/s; rho_s in kg/m^3; d_p in m. `kinetics` as in `rates`.
    """
    k = rate_constants(T, kinetics)
    pf = P_f / 1e5
    rho_g = P / (R * T)
    scale = rho_s * (1.0 - eps) / (rho_g * eps)
    khat = k * scale * jnp.array([pf**-0.5, pf, pf**-0.5])
    return jnp.sqrt(khat * d_p**2 / (4.0 * D_m))


def deactivation_rate(T, p):
    """r_d in 1/s with da/dt = -r_d a; `p` in Pa, order SPECIES (§ 6.3)."""
    return _KD0 * jnp.exp(-_ED / (R * T)) * p[4] / p[1]


# --- Properties (§ 6.5) ---------------------------------------------------------------------

M = jnp.array([44.0095e-3, 2.01588e-3, 28.0101e-3, 18.01528e-3, 16.04246e-3])  # kg/mol, § 3.1

# Cubic fits c0 + c1 t + c2 t^2 + c3 t^3, t = T / 1000 K, rows SPECIES, to `thermo` at low
# pressure over 400-1100 K (benchmarks/fit_gas_properties.py; errors in tests).
_CP = jnp.array([  # J/(mol K)
    [2.1662602066e+01, 6.5139769673e+01, -4.4433741756e+01, 1.1934120109e+01],  # CO2: HEOS_FIT
    [3.0080583503e+01, -4.2396525866e+00, 5.8849847964e+00, -1.5407550768e+00],  # H2: HEOS_FIT
    [2.7659457983e+01, 2.8940880695e+00, 3.5361919828e+00, -1.4485579060e+00],  # CO: HEOS_FIT
    [3.1787987869e+01, 2.4153816315e+00, 1.0827641977e+01, -3.7642912230e+00],  # H2O: HEOS_FIT
    [1.4979280710e+01, 6.7641121295e+01, -1.1182541875e+01, 4.2539141206e+00],  # CH4: HEOS_FIT
])  # fmt: skip
_MU = jnp.array([  # Pa s
    [-1.6042019140e-06, 6.2675359080e-05, -2.6602982994e-05, 6.7105617726e-06],  # CO2: REFPROP_FIT
    [2.3449404187e-06, 2.4426189271e-05, -8.5264712892e-06, 2.4882424568e-06],  # H2: REFPROP_FIT
    [6.4733857489e-06, 4.2296961110e-05, -8.6516676452e-06, 3.5337332918e-06],  # CO: REFPROP_FIT
    [-1.8892858923e-06, 3.4342120362e-05, 1.1073661987e-05, -5.9017024931e-06],  # H2O: REFPROP_FIT
    [2.0779928146e-06, 3.4838732213e-05, -1.3187612451e-05, 5.3429899791e-06],  # CH4: REFPROP_FIT
])  # fmt: skip
_K = jnp.array([  # W/(m K)
    [-9.5094890090e-03, 8.6785023105e-02, -1.3700027751e-03, -5.1099611904e-03],  # CO2: REFPROP_FIT
    [5.9825185538e-02, 4.7303946152e-01, -1.3167894194e-01, 5.8778884228e-02],  # H2: REFPROP_FIT
    [6.5327769211e-03, 6.8599065798e-02, -1.5306326320e-02, 6.2481394782e-03],  # CO: REFPROP_FIT
    [4.0953906243e-03, 2.2742265404e-02, 9.5666827708e-02, -2.6606522536e-02],  # H2O: REFPROP_FIT
    [-1.7985245462e-02, 1.3890110384e-01, 8.6361610930e-02, -3.5600758502e-02],  # CH4: REFPROP_FIT
])  # fmt: skip


RHO_S = 3850.0  # kg/m^3, alumina (Sun 2016 App. A.3)
K_WALL = 16.0  # W/(m K), stainless steel [A]
U_LOSS = 0.01  # W/(m^2 K), heat loss to the surroundings (Sun et al. 2017 § 2.3)

# Dynalene MS-2 data sheet, SI table: T [C], mu [mPa s], k [W/(m K)] (250-500 C), cp [kJ/(kg K)],
# rho [kg/m^3]. Fitted once at import (§ 6.5).
_MS2_T = jnp.array([150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0, 500.0]) + 273.15
_MS2_MU = jnp.array([20.0, 10.0, 5.9, 4.0, 2.8, 2.1, 1.7, 1.5]) * 1e-3
_MS2_K = jnp.array([0.49, 0.50, 0.51, 0.52, 0.53, 0.54])
_MS2_CP = jnp.array([1.58, 1.58, 1.59, 1.59, 1.59, 1.59, 1.60, 1.60]) * 1e3
_MS2_RHO = jnp.array([2000.0, 1960.0, 1930.0, 1890.0, 1860.0, 1820.0, 1790.0, 1760.0])
_SALT_RHO = jnp.polyfit(_MS2_T, _MS2_RHO, 1)
_SALT_CP = jnp.polyfit(_MS2_T, _MS2_CP, 1)
_SALT_K = jnp.polyfit(_MS2_T[2:], _MS2_K, 1)
# ln mu quadratic in 1/T: linear (Arrhenius) misses the table by 9 %, quadratic by 3 %, the
# table's own rounding (two significant figures).
_SALT_LNMU = jnp.polyfit(1.0 / _MS2_T, jnp.log(_MS2_MU), 2)


def _cubic(c, T):
    t = T / 1000.0
    return c[..., 0] + t * (c[..., 1] + t * (c[..., 2] + t * c[..., 3]))


def gas_cp(T):
    """Pure-gas ideal heat capacities, J/(mol K), order SPECIES."""
    return _cubic(_CP, T)


def gas_viscosity(T):
    """Pure-gas viscosities at low pressure, Pa s."""
    return _cubic(_MU, T)


def gas_conductivity(T):
    """Pure-gas thermal conductivities at low pressure, W/(m K)."""
    return _cubic(_K, T)


def _wilke_phi(mu):
    r = mu[:, None] / mu[None, :]
    m = M[:, None] / M[None, :]
    return (1.0 + jnp.sqrt(r) * m**-0.25) ** 2 / jnp.sqrt(8.0 * (1.0 + m))


def mixture_viscosity(T, y):
    """Wilke (Poling et al. 5th ed. Eq. 9-5.13), Pa s."""
    mu = gas_viscosity(T)
    return jnp.sum(y * mu / (_wilke_phi(mu) @ y))


def mixture_conductivity(T, y):
    """Wassiljewa with Mason-Saxena A_ij (epsilon = 1, viscosity ratios; Poling Eq. 10-6.1)."""
    return jnp.sum(y * gas_conductivity(T) / (_wilke_phi(gas_viscosity(T)) @ y))


def diffusivity(T, P):
    """Binary CO2-H2 diffusivity by Fuller (Poling Eq. 11-4.4), m^2/s; P in Pa [A: the pair]."""
    m_ab = 2.0 / (1.0 / 44.0095 + 1.0 / 2.01588)  # g/mol
    return 1.43e-7 * T**1.75 / (P / 1e5 * jnp.sqrt(m_ab) * (26.7 ** (1 / 3) + 6.12 ** (1 / 3)) ** 2)


def solid_cp(T):
    """Alumina heat capacity, J/(kg K) (Sun 2016 App. A.3)."""
    return 1044.6 + 0.1742 * T - 2.796e7 / T**2


def salt_density(T):
    return jnp.polyval(_SALT_RHO, T)


def salt_cp(T):
    return jnp.polyval(_SALT_CP, T)


def salt_conductivity(T):
    return jnp.polyval(_SALT_K, T)


def salt_viscosity(T):
    return jnp.exp(jnp.polyval(_SALT_LNMU, 1.0 / T))


# --- Geometry and transport closures (§ 6.6, Sun et al. 2017 Eqs. 20-24) ----------------------


def areas(D_r, D_c, d_w, N):
    """Cross-sections A_r, A_c (m^2) and wall areas per volume a_r,HE, a_c,HE, a_r,HL (1/m).

    Both sides exchange over the outer tube surface, so A_r a_r,HE = A_c a_c,HE and the coolant
    receives the heat that the bed gives off.
    """
    A_r = jnp.pi / 4.0 * (D_r**2 - N * (D_c + 2.0 * d_w) ** 2)
    A_c = N * jnp.pi / 4.0 * D_c**2
    tubes = N * jnp.pi * (D_c + 2.0 * d_w)  # m^2 per m of bed
    return A_r, A_c, tubes / A_r, tubes / A_c, jnp.pi * D_r / A_r


def axial_dispersion(D_m, v_g, eps, d_p):
    """D_ae = eps (D_m / tau_b + 0.5 d_p v_g), tau_b = eps^-0.5, m^2/s."""
    return eps * (D_m * jnp.sqrt(eps) + 0.5 * d_p * v_g)


def bed_conductivity(k_g, Re_p):
    """k_ae = k_g (8 + 0.05 Re_p^1.09), W/(m K)."""
    return k_g * (8.0 + 0.05 * Re_p**1.09)


def h_bed_wall(k_g, Re_p, d_p):
    """Bed-side wall coefficient from Nu_p = 24 + 0.34 Re_p^0.77, W/(m^2 K)."""
    return k_g / d_p * (24.0 + 0.34 * Re_p**0.77)


def h_coolant_wall(k_c, Re_c, Pr_c, D_c, L):
    """Coolant-side coefficient, W/(m^2 K): laminar (Re < 2030), transition, turbulent.

    The branches do not join continuously (§ 6.6); the base case is laminar.
    """
    gz = Re_c * Pr_c * D_c / L
    lam = 3.66 + 0.065 * gz / (1.0 + 0.04 * gz ** (2.0 / 3.0))
    trans = 0.012 * (Re_c**0.87 - 280.0) * Pr_c**0.4 * (1.0 + (D_c / L) ** (2.0 / 3.0))
    turb = 0.027 * Re_c**0.8 * Pr_c ** (1.0 / 3.0)
    nu = jnp.where(Re_c < 2030.0, lam, jnp.where(Re_c <= 4000.0, trans, turb))
    return nu * k_c / D_c


def u_exchange(h_wr, h_wc, d_w, k_w=K_WALL):
    """Overall bed-to-coolant coefficient, W/(m^2 K)."""
    return 1.0 / (1.0 / h_wr + d_w / k_w + 1.0 / h_wc)
