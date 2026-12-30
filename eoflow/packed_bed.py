"""Cooled packed-bed Sabatier reactor by finite volumes (docs/SPEC.md § 6.7-6.8), SI units (§ 1)."""

import jax
import jax.numpy as jnp

from eoflow import sabatier as sab
from eoflow.flowsheet import Unit
from eoflow.units import Stream

R = sab.R

# Defaults of the unit's parameters (§ 6.8). f_D, f_k and f_U scale the axial dispersion, the axial
# conduction (bed and coolant) and the bed-to-coolant coefficient.
BED = {
    "D_r": 0.2, "D_c": 0.02, "d_w": 0.002, "d_p": 0.003, "L": 1.0, "N_tubes": 13.0, "eps": 0.4,
    "rho_s": sab.RHO_S, "k_w": sab.K_WALL, "U_loss": sab.U_LOSS, "T_e": 298.0,
    "f_D": 1.0, "f_k": 1.0, "f_U": 1.0,
}  # fmt: skip


# --- Convection and dispersion (§ 6.7) ----------------------------------------------------------


def _positive_step(c, d):
    """c + d / sqrt(1 + (d / c)^2): in (0, 2c), and c + d to third order in d / c.

    A slope limiter would also keep it positive, but its kinks made BDF chatter and gave the
    discrete steady problem more than one solution at a steep front.
    """
    r = c**2 + d**2
    some = r > 0
    return c + jnp.where(some, d * jnp.abs(c) / jnp.sqrt(jnp.where(some, r, 1.0)), 0.0)


def _spacing(dz):
    return 0.5 * (dz[1:] + dz[:-1])  # between cell centres


def face_values(c, flux_in, u_in, D, dz):
    """Values at the N + 1 faces of N cells of widths dz (N,) for flow towards +z.

    The inlet value satisfies the Danckwerts condition flux_in = u_in c - D dc/dz. The others
    extrapolate from the upstream cell with the mean of the gradients on its two sides, bounded so
    that an empty cell has no outflow; the last cell has only its upstream gradient. The zero
    gradient at the outlet enters in `face_fluxes`: its layer, of thickness D/u, may be thinner than
    a cell. The widths must vary smoothly for second order.
    """
    w = 2.0 * D[0] / dz[0]
    c_in = (flux_in + w * c[0]) / (u_in + w)
    d = jnp.diff(c) / _spacing(dz)
    d = jnp.concatenate([2.0 * (c[:1] - c_in) / dz[:1], d, d[-1:]])
    return jnp.concatenate([c_in[None], _positive_step(c, 0.25 * dz * (d[:-1] + d[1:]))])


def face_fluxes(c, faces, flux_in, u, D, dz):
    """Fluxes u c - D dc/dz at the faces: u on the N + 1 faces, D in the N cells. There is no
    dispersion through the outlet."""
    inner = u[1:-1] * faces[1:-1] - 0.5 * (D[1:] + D[:-1]) * jnp.diff(c) / _spacing(dz)
    return jnp.concatenate([jnp.reshape(flux_in, 1), inner, u[-1:] * faces[-1:]])


# --- The reactor --------------------------------------------------------------------------------


def _inlet(ins, p):
    """Quantities fixed by the inlet streams and the geometry."""
    gas, salt = ins
    A_r, A_c, a_he, a_c, a_hl = sab.areas(p["D_r"], p["D_c"], p["d_w"], p["N_tubes"])
    C_f = gas.P / (R * gas.T)
    return {
        "A_r": A_r, "A_c": A_c, "a_he": a_he, "a_c": a_c, "a_hl": a_hl, "P_f": gas.P, "C_f": C_f,
        "v_f": gas.F / (p["eps"] * A_r * C_f), "G": salt.n[0] / A_c,
    }  # fmt: skip


def _cell(C, T, Tc, P, a, q, p):
    """Local closures and source terms of one cell (§ 6.2-6.7)."""
    eps, d_p, rho_s = p["eps"], p["d_p"], p["rho_s"]
    C_t = jnp.sum(C)
    y = C / C_t
    v = q["v_f"] * C_t / q["C_f"]
    rho_g = P / (R * T)
    rho_m = rho_g * (y @ sab.M)
    cp, mu, k_g = y @ sab.gas_cp(T), sab.mixture_viscosity(T, y), sab.mixture_conductivity(T, y)
    Re_p = rho_m * v * d_p / mu
    D_m = sab.diffusivity(T, P)

    rx = p["reactions"]
    kinetics = rx.k if p.get("k") is None else rx.parameters(p["k"])
    eta = sab.effectiveness(sab.thiele(T, P, q["P_f"], D_m, eps, rho_s, d_p, kinetics))
    r = a * (1.0 - eps) * rho_s * eta * rx.rates(Stream(T, P, y), kinetics)  # mol/(m3 bed s)

    cp_c, mu_c, k_c, rho_c = (
        f(Tc) for f in (sab.salt_cp, sab.salt_viscosity, sab.salt_conductivity, sab.salt_density)
    )
    Re_c = q["G"] * p["D_c"] / mu_c
    h_wc = sab.h_coolant_wall(k_c, Re_c, cp_c * mu_c / k_c, p["D_c"], p["L"])
    U = p["f_U"] * sab.u_exchange(sab.h_bed_wall(k_g, Re_p, d_p), h_wc, p["d_w"], p["k_w"])
    u = eps * v
    return {
        "v": v, "r": r, "U": U, "Re_p": Re_p, "Re_c": Re_c,
        "D_ae": p["f_D"] * sab.axial_dispersion(D_m, v, eps, d_p),
        "k_ae": p["f_k"] * sab.bed_conductivity(k_g, Re_p), "k_c": p["f_k"] * k_c,
        "m": u * rho_g * cp, "m_c": q["G"] * cp_c,  # convected heat capacity, W/(m2 K)
        "cap": eps * rho_g * cp + (1.0 - eps) * rho_s * sab.solid_cp(T), "cap_c": rho_c * cp_c,
        "dPdz": -150.0 * (1.0 - eps) ** 2 * mu * u / (d_p**2 * eps**3)
        - 1.75 * (1.0 - eps) * rho_m * u**2 / (d_p * eps**3),
        "r_d": sab.deactivation_rate(T, P * y),
    }  # fmt: skip


def _cells(ins, p, x):
    q = _inlet(ins, p)
    a = x["a"] if "a" in x else p["a"]
    c = jax.vmap(_cell, (0, 0, 0, 0, 0, None, None))(x["C"], x["T"], x["Tc"], p["P"], a, q, p)
    return q, a, c


def _heat_transport(T, T_in, m_in, m, k, dz):
    """d/dz(k dT/dz) - m dT/dz in the cells (the flux of m T, less T dm/dz), and T at the outlet.

    The feed value m_in enters only the conduction at the inlet, m_in (T_in - T) = -k dT/dz. In
    the bed m differs from it at z = 0+, and convecting with m_in there costs an order.
    """
    faces = face_values(T, m_in * T_in, m_in, k, dz)
    m = jnp.concatenate([m[:1], 0.5 * (m[1:] + m[:-1]), m[-1:]])
    F = face_fluxes(T, faces, m_in * (T_in - faces[0]) + m[0] * faces[0], m, k, dz)
    return (T * jnp.diff(m) - jnp.diff(F)) / dz, faces[-1]


def packed_bed(ins, outs, p, h, x):
    """Residual of the bed as a unit with internal states (§ 4.8): returns (dx/dt, g).

    ins, outs: (gas, coolant). Gas flows are in the order `sabatier.SPECIES`; the coolant is one
    pseudo-component of 1 kg/mol, so its flow is the mass flow in kg/s. x: "C" (N, 5) mol/m3 of
    gas, "T" and "Tc" (N,) K, and "a" (N,) if the catalyst activity is integrated; otherwise "a"
    is a parameter. p: `BED`, the reaction set "reactions" (and optionally its parameters "k"),
    "a", the cell widths over L "widths" (N,) and the pressures "P" (N,), listed in `free`. The
    unit has its own energy balances and ignores h.
    """
    (gas, salt), (gas_out, salt_out) = ins, outs
    C, T, Tc, P = x["C"], x["T"], x["Tc"], p["P"]
    dz = p["L"] * p["widths"]
    q, a, c = _cells(ins, p, x)
    eps = p["eps"]

    # Species. u = eps v_g = b C_t on each face, so C_t at the inlet face solves the summed
    # Danckwerts condition b C_f^2 = b C_t^2 + w (C_t - C_t,1).
    J_in = gas.n / q["A_r"]
    b, w = eps * q["v_f"] / q["C_f"], 2.0 * c["D_ae"][0] / dz[0]
    C_in = 2.0 * (b * q["C_f"] ** 2 + w * jnp.sum(C[0]))
    C_in = C_in / (w + jnp.sqrt(w**2 + 2.0 * b * C_in))
    faces = jax.vmap(face_values, (1, 0, None, None, None), 1)(C, J_in, b * C_in, c["D_ae"], dz)
    u = b * jnp.sum(faces, axis=1)
    J = jax.vmap(face_fluxes, (1, 1, 0, None, None, None), 1)(C, faces, J_in, u, c["D_ae"], dz)
    dC = (c["r"] @ p["reactions"].nu - jnp.diff(J, axis=0) / dz[:, None]) / eps

    exchange = c["U"] * (T - Tc)  # W/m2 of tube wall
    m_f = gas.n @ sab.gas_cp(gas.T) / q["A_r"]
    heat, T_out = _heat_transport(T, gas.T, m_f, c["m"], c["k_ae"], dz)
    dT = (
        heat - c["r"] @ sab.DH_RXN - q["a_he"] * exchange - p["U_loss"] * q["a_hl"] * (T - p["T_e"])
    ) / c["cap"]
    m_cf = q["G"] * sab.salt_cp(salt.T)
    heat_c, Tc_out = _heat_transport(Tc, salt.T, m_cf, c["m_c"], c["k_c"], dz)

    s = 0.5 * dz * c["dPdz"]
    g = jnp.concatenate([
        P - jnp.append(gas.P, P[:-1] + s[:-1]) - s,
        gas_out.n - q["A_r"] * J[-1],
        jnp.stack([gas_out.T - T_out, gas_out.P - P[-1] - s[-1]]),
        salt_out.n - salt.n,
        jnp.stack([salt_out.T - Tc_out, salt_out.P - salt.P]),
    ])  # fmt: skip
    dx = {"C": dC, "T": dT, "Tc": (heat_c + q["a_c"] * exchange) / c["cap_c"]}
    if "a" in x:
        dx["a"] = -c["r_d"] * a
    return dx, g


def bed_streams(*, GHSV, T_f, P_f, T_cf, coolant_ratio, y=(0.2, 0.8, 0.0, 0.0, 0.0), P_c=1e5,
                **bed):  # fmt: skip
    """Inlet streams (gas, coolant) at given operating conditions (§ 6.8).

    GHSV [1/s] is the feed volume at T_f, P_f per bed volume and time. `coolant_ratio` is
    G_c / G_c0, G_c0 the flow that takes up the heat of complete methanation over 300 K. `bed`
    overrides the geometry in `BED`.
    """
    bed = BED | bed
    y = jnp.asarray(y, jnp.float64)
    V_r = sab.areas(bed["D_r"], bed["D_c"], bed["d_w"], bed["N_tubes"])[0] * bed["L"]
    F = P_f / (R * T_f) * V_r * GHSV
    G_c0 = y[0] * sab.DH_RXN[2] * F / (sab.salt_cp(T_cf) * 300.0)
    T_f, P_f, T_cf, P_c = (jnp.asarray(v, jnp.float64) for v in (T_f, P_f, T_cf, P_c))
    return Stream(T_f, P_f, F * y), Stream(T_cf, P_c, (coolant_ratio * G_c0)[None])


def bed_widths(n_cells, inlet=0.02, uniform=8.0):
    """Cell widths over L for runs with deactivation, to pass to `bed_unit` as `widths`.

    The number of cells per length is proportional to 1 / (z + inlet) + uniform, z over L. The
    front leaves the inlet as the catalyst deactivates and can cross the whole bed, so no region
    may be coarse (§ 6.9).
    """
    z = jnp.linspace(0.0, 1.0, 100_001)
    count = jnp.log1p(z / inlet) + uniform * z
    return jnp.diff(jnp.interp(jnp.linspace(0.0, count[-1], n_cells + 1), count, z))


def bed_unit(name, ins, outs, n_cells, gas, *, stretch=4.0, T_init=550.0, a=1.0,
             deactivation=False, **bed):  # fmt: skip
    """`Unit` of `packed_bed` filled with gas of composition and pressure of the stream `gas` at
    T_init, the initial condition of § 6.7. `bed` overrides `BED`; `a` is the activity, held at
    this value, or its initial value if `deactivation` makes it a state (§ 6.9).

    The faces are at z/L = expm1(stretch s) / expm1(stretch), s uniform, to resolve the reaction
    front of a few particle diameters at the inlet. stretch = 0 gives a uniform grid. A thermal
    wave leaving through the wide last cells makes the outlet temperature undershoot (§ 6.7).
    """
    s = jnp.linspace(0.0, 1.0, n_cells + 1)
    faces = jnp.expm1(stretch * s) / jnp.expm1(stretch) if stretch else s
    full = lambda v: jnp.full(n_cells, v, jnp.float64)
    states = {
        "C": jnp.tile(gas.z * gas.P / (R * T_init), (n_cells, 1)),
        "T": full(T_init),
        "Tc": full(T_init),
    }
    p = {**BED, "reactions": sab.REACTIONS, "widths": jnp.diff(faces), **bed, "P": full(gas.P)}
    (states if deactivation else p)["a"] = jnp.broadcast_to(jnp.asarray(a, jnp.float64), n_cells)
    return Unit(name, packed_bed, tuple(ins), tuple(outs), p, free=("P",), states=states)


def bed_report(ins, outs, p, x):
    """Performance and diagnostics of a bed at the states `x` with parameters `p`, "P" included.

    `gas_law` is C_t R T / P - 1 per cell: the velocity closure does not enforce the ideal-gas law
    (§ 6.7). `laminar` is False if any coolant cell has Re_c >= 2030, where the coolant-side
    coefficient jumps (§ 6.6). `elements` are the relative changes of the C, H, O flows.
    """
    (gas, _), (out, _) = ins, outs
    q, _, c = _cells(ins, p, x)
    co2, _, co, _, ch4 = out.n
    C_t, L = jnp.sum(x["C"], axis=1), p["L"]
    z = L * (jnp.cumsum(p["widths"]) - 0.5 * p["widths"])
    atoms = jnp.array([[1.0, 0, 1, 0, 1], [0, 2, 0, 2, 4], [2, 0, 1, 1, 0]])  # C, H, O
    return {
        "X_CO2": (co + ch4) / (co + ch4 + co2),
        "S_CH4": ch4 / (co + ch4),
        "Y_CH4": ch4 / (co + ch4 + co2),
        "T_max": jnp.max(x["T"]),
        "z_max": z[jnp.argmax(x["T"])],
        "dP": gas.P - out.P,
        "elements": atoms @ out.n / (atoms @ gas.n) - 1.0,
        "gas_law": C_t * R * x["T"] / p["P"] - 1.0,
        "Re_p": c["Re_p"],
        "Re_c": c["Re_c"],
        "laminar": jnp.all(c["Re_c"] < 2030.0),
        "Pe_m": p["eps"] * c["v"] * L / c["D_ae"],
        "Pe_h": c["m"] * L / c["k_ae"],
        "Da": jnp.abs(c["r"]) * L / (p["eps"] * c["v"] * C_t)[:, None],
        "St": c["U"] * q["a_he"] * L / c["m"],
    }
