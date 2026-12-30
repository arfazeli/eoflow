"""The packed bed of docs/SPEC.md § 6.7 written a second time in CasADi and solved by SUNDIALS IDAS.

Same finite volumes and property fits as `eoflow.packed_bed`, everything else is written out again:
kinetics, effectiveness factors, closures, boundary conditions and activity. The Jacobian is sparse,
so IDAS also reaches grids that are slow with the dense matrices of `eoflow.bdf`. CasADi is a
development dependency.
"""

import casadi as ca
import numpy as np

from eoflow import sabatier as sab

R = 8.314462618
M = np.array([44.0095, 2.01588, 28.0101, 18.01528, 16.04246]) * 1e-3
NU = np.array([[0, 3, 1, -1, -1], [1, 1, -1, -1, 0], [1, 4, 0, -2, -1]])  # I, II, III by species
_FITS = [np.asarray(c) for c in (sab._CP, sab._MU, sab._K)]
_SALT = [np.asarray(c) for c in (sab._SALT_CP, sab._SALT_LNMU, sab._SALT_K, sab._SALT_RHO)]


def _poly(c, x):  # highest power first
    out = 0.0
    for v in c:
        out = out * x + float(v)
    return out


def _gas(T, y):
    """cp, viscosity (Wilke), conductivity (Mason-Saxena) of columns y[i]."""
    t = T / 1000.0
    cp, mu, lam = ([_poly(row[::-1], t) for row in c] for c in _FITS)
    mix_mu = mix_lam = 0.0
    for i in range(5):
        s = 0.0
        for j in range(5):
            m = M[i] / M[j]
            s += y[j] * (1 + ca.sqrt(mu[i] / mu[j]) * m**-0.25) ** 2 / np.sqrt(8 * (1 + m))
        mix_mu += y[i] * mu[i] / s
        mix_lam += y[i] * lam[i] / s
    return sum(y[i] * cp[i] for i in range(5)), mix_mu, mix_lam


def _faces(c, inlet, D, dz, mid):
    """Upwind-biased, bounded face values; `inlet` is the value at z = 0."""
    n = c.numel()
    grad = (c[1:] - c[:-1]) / mid
    left = ca.vertcat(2 * (c[0] - inlet) / dz[0], grad)
    right = ca.vertcat(grad, grad[n - 2])
    d = dz * (left + right) / 4
    r = c**2 + d**2
    return ca.vertcat(inlet, c + d * ca.fabs(c) / ca.sqrt(r + (r == 0)))


def _divergence(c, faces, flux_in, u, D, dz, mid):
    n = c.numel()
    inner = u[1:n] * faces[1:n] - (D[1:] + D[:-1]) / 2 * (c[1:] - c[:-1]) / mid
    J = ca.vertcat(flux_in, inner, u[n] * faces[n])
    return (J[1:] - J[:-1]) / dz, J[n]


def bed_dae(widths, *, GHSV, T_f, P_f, T_cf, coolant_ratio, factors=lambda T: (1, 1, 1, 1)):
    """CasADi DAE with states x = [C (by species), T, Tc, a] and algebraic pressures z = P.

    Also returns the function (x, z) -> (X_CO2, outlet temperature). Laminar coolant, L = 1 m.
    `factors(T)` multiplies the rate constants of reactions I-III and of the deactivation.
    """
    n, dz = len(widths), np.asarray(widths)
    mid = (dz[1:] + dz[:-1]) / 2
    eps, d_p, d_w, D_c, D_r, N, rho_s = 0.4, 0.003, 0.002, 0.02, 0.2, 13, 3850.0
    A_r = np.pi / 4 * (D_r**2 - N * (D_c + 2 * d_w) ** 2)
    G = _poly(_SALT[0], T_cf) * 300.0  # J/kg, here the heat taken up per kg of salt
    feed = np.array([0.2, 0.8, 0.0, 0.0, 0.0])
    C_f = P_f / (R * T_f)
    G = coolant_ratio * 0.2 * 164.9e3 * C_f * A_r * GHSV / G / (N * np.pi / 4 * D_c**2)
    b = GHSV / C_f  # superficial velocity over C_t

    x, P = ca.SX.sym("x", 8 * n), ca.SX.sym("P", n)
    C = [x[i * n : (i + 1) * n] for i in range(5)]
    T, Tc, a = x[5 * n : 6 * n], x[6 * n : 7 * n], x[7 * n :]
    C_t = sum(C)
    y = [c / C_t for c in C]
    us, rho = b * C_t, P / (R * T)
    cp, mu, lam = _gas(T, y)
    rho_m = rho * sum(M[i] * y[i] for i in range(5))
    Re = rho_m * us / eps * d_p / mu

    # Xu-Froment rates, bar and mol/(kg s)
    co2, h2, co, h2o, ch4 = (v * P / 1e5 for v in y)
    RT = R * T
    k1 = 2.246 * 4.225e15 / 3.6 * ca.exp(-240.1e3 / RT)
    k2 = 2.246 * 1.955e6 / 3.6 * ca.exp(-67.13e3 / RT)
    k3 = 2.246 * 1.020e15 / 3.6 * ca.exp(-243.9e3 / RT)
    *f, f_d = factors(T)
    k1, k2, k3 = k1 * f[0], k2 * f[1], k3 * f[2]
    K1, K2 = 1.198e13 * ca.exp(-26830 / T), 1.767e-2 * ca.exp(4400 / T)
    den = 1 + 8.23e-5 * ca.exp(70.65e3 / RT) * co + 6.12e-9 * ca.exp(82.9e3 / RT) * h2
    den += 6.65e-4 * ca.exp(38.28e3 / RT) * ch4 + 1.77e5 * ca.exp(-88.68e3 / RT) * h2o / h2
    r = [
        k1 / h2**2.5 * (ch4 * h2o - h2**3 * co / K1) / den**2,
        k2 / h2 * (co * h2o - h2 * co2 / K2) / den**2,
        k3 / h2**3.5 * (ch4 * h2o**2 - h2**4 * co2 / (K1 * K2)) / den**2,
    ]
    D_m = 1.43e-7 * T**1.75 / (P / 1e5 * np.sqrt(2 / (1 / 44.0095 + 1 / 2.01588)))
    D_m /= (26.7 ** (1 / 3) + 6.12 ** (1 / 3)) ** 2
    pf = P_f / 1e5
    for j, k in enumerate((k1 / pf**0.5, k2 * pf, k3 / pf**0.5)):
        phi = ca.sqrt(k * rho_s * (1 - eps) / (rho * eps) * d_p**2 / (4 * D_m))
        # The bed is never cold enough for the cancellation below phi = 0.1 to matter here.
        r[j] *= a * (1 - eps) * rho_s * 3 / phi * (1 / ca.tanh(phi) - 1 / phi)

    # Species
    D = eps * (D_m * np.sqrt(eps) + 0.5 * d_p * us / eps)
    w = 2 * D[0] / dz[0]
    total = (-w + ca.sqrt(w**2 + 4 * b * (b * C_f**2 + w * C_t[0]))) / (2 * b)
    faces = [_faces(C[i], (b * C_f**2 * feed[i] + w * C[i][0]) / (b * total + w), D, dz, mid)
             for i in range(5)]  # fmt: skip
    u_face = b * sum(faces)
    ode, out = [], []
    for i in range(5):
        div, J = _divergence(C[i], faces[i], b * C_f**2 * feed[i], u_face, D, dz, mid)
        ode.append((sum(NU[j, i] * r[j] for j in range(3)) - div) / eps)
        out.append(J)

    # Energy
    def heat(T, T_in, m_in, m, k):
        w = 2 * k[0] / dz[0]
        f = _faces(T, (m_in * T_in + w * T[0]) / (m_in + w), k, dz, mid)
        mf = ca.vertcat(m[0], (m[1:] + m[:-1]) / 2, m[n - 1])
        div, _ = _divergence(T, f, m_in * (T_in - f[0]) + m[0] * f[0], mf, k, dz, mid)
        return T * (mf[1:] - mf[:-1]) / dz - div, f[n]

    cp_c, lam_c, rho_c = (_poly(_SALT[i], Tc) for i in (0, 2, 3))
    mu_c = ca.exp(_poly(_SALT[1], 1 / Tc))
    gz = G * D_c / mu_c * (cp_c * mu_c / lam_c) * D_c
    h_c = lam_c / D_c * (3.66 + 0.065 * gz / (1 + 0.04 * gz ** (2 / 3)))
    U = 1 / (d_p / (lam * (24 + 0.34 * Re**0.77)) + d_w / 16.0 + 1 / h_c)
    m_f = b * C_f**2 * (0.2 * _poly(_FITS[0][0][::-1], T_f / 1e3) + 0.8 * _poly(_FITS[0][1][::-1], T_f / 1e3))  # fmt: skip
    q, T_out = heat(T, T_f, m_f, us * rho * cp, lam * (8 + 0.05 * Re**1.09))
    q -= 206.1e3 * r[0] - 41.2e3 * r[1] + 164.9e3 * r[2]
    q -= U * N * np.pi * (D_c + 2 * d_w) / A_r * (T - Tc) + 0.01 * np.pi * D_r / A_r * (T - 298.0)
    cap = eps * rho * cp + (1 - eps) * rho_s * (1044.6 + 0.1742 * T - 2.796e7 / T**2)
    q_c, _ = heat(Tc, T_cf, G * _poly(_SALT[0], T_cf), G * cp_c, lam_c)
    ode += [q / cap, (q_c + U * 4 * (D_c + 2 * d_w) / D_c**2 * (T - Tc)) / (rho_c * cp_c)]
    ode.append(-2.35e8 / 60 * f_d * ca.exp(-178e3 / RT) * ch4 / h2 * a)

    dP = -150 * (1 - eps) ** 2 * mu * us / (d_p**2 * eps**3)
    s = dz / 2 * (dP - 1.75 * (1 - eps) * rho_m * us**2 / (d_p * eps**3))
    alg = P - ca.vertcat(P_f, P[:-1] + s[:-1]) - s
    dae = {"x": x, "z": P, "ode": ca.vertcat(*ode), "alg": alg}
    conversion = (out[2] + out[4]) / (out[0] + out[2] + out[4])
    return dae, ca.Function("outlet", [x, P], [conversion, T_out])


def solve(dae, x0, z0, times, rtol, atol):
    """IDAS from times[0] through times[1:]: states and pressures by row, and its statistics."""
    x0, z0 = np.asarray(x0), np.asarray(z0)
    slope = ca.Function("f", [dae["x"], dae["z"]], [dae["ode"]])(x0, z0)
    # CasADi's "qr" takes the same steps as "csparse" here, about 90 times faster at 200 cells.
    opts = {"reltol": rtol, "abstol": atol, "max_num_steps": 200_000, "calc_ic": False,
            "init_xdot": np.asarray(slope).ravel().tolist(), "linear_solver": "qr"}  # fmt: skip
    F = ca.integrator("F", "idas", dae, float(times[0]), [float(t) for t in times[1:]], opts)
    r = F(x0=x0, z0=z0)
    return np.asarray(r["xf"]).T, np.asarray(r["zf"]).T, F.stats()
