"""Packed-bed reactor by finite volumes (docs/SPEC.md § 6.7-6.8)."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from eoflow import (
    Flowsheet,
    assemble,
    assemble_dynamic,
    bdf,
    bed_report,
    bed_streams,
    bed_unit,
    consistent_init,
    implicit_jacobian,
    newton,
    packed_bed,
    prepare_steady,
    sabatier,
    solve_steady,
)
from eoflow.packed_bed import BED, face_fluxes, face_values

BASE = {"GHSV": 5000 / 3600, "T_f": 650.0, "P_f": 5e5, "T_cf": 415.0, "coolant_ratio": 0.4}
INS, OUTS = ("feed", "coolant"), ("product", "coolant_out")


def plant(n, **bed):
    gas, salt = bed_streams(**BASE)
    streams = {"feed": gas, "coolant": salt, "product": gas, "coolant_out": salt}
    return streams, bed_unit("bed", INS, OUTS, n, gas, **bed)


def steady(streams, unit, guess):
    """Newton from cell values {"C", "T", "Tc", "P"} on any grid with the same stretch."""
    n, m = unit.p["P"].size, guess["T"].size
    s = lambda k: (np.arange(k) + 0.5) / k  # the grids are uniform in this coordinate
    f = lambda v: jnp.interp(s(n), s(m), v)
    states = {"C": jax.vmap(f, 1, 1)(jnp.asarray(guess["C"])), "T": f(guess["T"]),
              "Tc": f(guess["Tc"])}  # fmt: skip
    unit = replace(unit, p={**unit.p, "P": f(guess["P"])}, states=states)
    S, own, info = solve_steady(streams, [unit], [], None)
    assert info.converged
    return S, own["bed"], unit


def report(S, own, unit):
    ins, outs = tuple(S[k] for k in INS), tuple(S[k] for k in OUTS)
    return bed_report(ins, outs, {**unit.p, "P": own["P"]}, own)


def transient(streams, unit, t, rtol, atol):
    rhs, y0, n_diff, unpack, pack = assemble_dynamic(streams, [unit], [], None, {})
    p = pack({k: streams[k] for k in INS})
    y0, info = consistent_init(rhs, 0.0, y0, p, n_diff)
    assert info.converged
    r = bdf(rhs, 0.0, y0, t, p, n_diff=n_diff, rtol=rtol, atol=atol)
    assert r.success
    S, own, x = unpack(r.y, p)
    return S, {**own["bed"], **x["bed"]}, (rhs, y0, n_diff, p, r)


# --- Convection and dispersion -------------------------------------------------------------------


def wehner_wilhelm(z, Pe, Da):
    """First-order reaction with axial dispersion and Danckwerts conditions, feed 1, on (0, 1)."""
    a = np.sqrt(1.0 + 4.0 * Da / Pe)
    e = lambda s: np.exp(0.5 * Pe * (z - 1.0 + s))  # scaled by exp(-Pe / 2) for large Pe
    num = 2.0 * np.exp(0.5 * Pe) * ((1 + a) * e(a * (1 - z)) - (1 - a) * e(-a * (1 - z)))
    return num / ((1 + a) ** 2 * np.exp(0.5 * a * Pe) - (1 - a) ** 2 * np.exp(-0.5 * a * Pe))


def _first_order(c, Pe, Da, dz):
    one, D = jnp.ones(c.size + 1), jnp.full(c.size, 1.0 / Pe)
    J = face_fluxes(c, face_values(c, 1.0, 1.0, D, dz), 1.0, one, D, dz)
    return -jnp.diff(J) - dz * Da * c


# n0: coarsest grid, fine enough for the layer of thickness 1/Pe at the outlet, where the stretched
# grid has its widest cells.
@pytest.mark.parametrize(
    ("Pe", "Da", "stretch", "n0"),
    [(5.0, 1.0, 0.0, 80), (5.0, 1.0, 2.0, 80), (20.0, 3.0, 0.0, 80), (20.0, 3.0, 2.0, 160),
     (100.0, 5.0, 0.0, 320), (100.0, 5.0, 2.0, 640)],
)  # fmt: skip
def test_isothermal_order_vs_wehner_wilhelm(Pe, Da, stretch, n0):
    ns, errors, outlet = n0 * np.array([1, 2, 4]), [], []
    for n in ns:
        s = np.linspace(0.0, 1.0, n + 1)
        faces = np.expm1(stretch * s) / np.expm1(stretch) if stretch else s
        z, dz = 0.5 * (faces[1:] + faces[:-1]), jnp.diff(jnp.asarray(faces))
        c, info = newton(_first_order, jnp.exp(-Da * z), (Pe, Da, dz))
        assert info.converged
        exact = wehner_wilhelm(z, Pe, Da)
        errors.append(np.sqrt(np.sum(dz * (c - exact) ** 2)))
        out = face_values(c, 1.0, 1.0, jnp.full(n, 1.0 / Pe), dz)[-1]
        outlet.append(abs(out / wehner_wilhelm(1.0, Pe, Da) - 1.0))
    order = -np.polyfit(np.log(ns), np.log(np.stack([errors, outlet], axis=1)), 1)[0]
    print(f"Pe {Pe} Da {Da} stretch {stretch}: order (L2, outlet) {order}, L2 errors",
          np.array(errors), "relative outlet errors", np.array(outlet))  # fmt: skip
    assert np.all(np.abs(order - 2.0) < 0.15)


def test_front_stays_positive():
    # A step from 1 to 0 at cell Peclet number 1000: positive faces, no outflow from empty cells.
    c = jnp.array([1.0, 1.0, 1.0, 0.7, 0.0, 0.0, 0.0])
    D, dz = jnp.full(7, 1e-3), jnp.ones(7)
    faces = face_values(c, 1.0, 1.0, D, dz)
    assert np.all(faces >= 0.0) and np.all(faces[5:] == 0.0)
    J = face_fluxes(c, faces, 1.0, jnp.ones(8), D, dz)
    assert np.all(-np.diff(J)[4:] >= 0.0)
    assert np.all(np.isfinite(jax.jacfwd(face_values)(c, 1.0, 1.0, D, dz)))


# --- Independent plug-flow model -----------------------------------------------------------------


@jax.jit
def _properties(T, Tc, y):
    """Property fits, tested against `thermo` and the salt data sheet in test_sabatier.py."""
    s = sabatier
    gas = (y @ s.gas_cp(T), s.mixture_viscosity(T, y), s.mixture_conductivity(T, y))
    return *gas, s.salt_cp(Tc), s.salt_viscosity(Tc), s.salt_conductivity(Tc)


def plug_flow(z, a=1.0):
    """Steady bed without axial dispersion or conduction, in NumPy on the molar fluxes (§ 6.7).

    Integrates (J_i, T, Tc, P): the total flux gives C_t from J_t = eps v_f C_t^2 / C_f.
    """
    R, eps, dp, rho_s = 8.314462618, 0.4, 0.003, 3850.0
    Ar = np.pi / 4 * (0.2**2 - 13 * 0.024**2)
    Ac = 13 * np.pi / 4 * 0.02**2
    Tf, Pf, L = BASE["T_f"], BASE["P_f"], 1.0
    Cf = Pf / (R * Tf)
    vf = BASE["GHSV"] * L / eps
    Jf = eps * vf * Cf * np.array([0.2, 0.8, 0.0, 0.0, 0.0])
    cp_c0 = float(sabatier.salt_cp(BASE["T_cf"]))
    G = BASE["coolant_ratio"] * 0.2 * 164.9e3 * Cf * Ar * L * BASE["GHSV"] / (cp_c0 * 300.0)
    M = np.array([44.0095, 2.01588, 28.0101, 18.01528, 16.04246]) * 1e-3

    def f(_, u):
        J, T, Tc, P = u[:5], u[5], u[6], u[7]
        y = J / J.sum()
        v = vf * np.sqrt(J.sum() / (eps * vf * Cf))
        cp, mu, lam, cpc, muc, lamc = (float(q) for q in _properties(T, Tc, y))
        rho = P / (R * T)
        # Xu-Froment rates in bar, mol/(kg s)
        co2, h2, co, h2o, ch4 = y * P / 1e5
        RT = R * T
        k1 = 2.246 * 4.225e15 / 3.6 * np.exp(-240.1e3 / RT)
        k2 = 2.246 * 1.955e6 / 3.6 * np.exp(-67.13e3 / RT)
        k3 = 2.246 * 1.020e15 / 3.6 * np.exp(-243.9e3 / RT)
        K1, K2 = 1.198e13 * np.exp(-26830 / T), 1.767e-2 * np.exp(4400 / T)
        den = 1 + 8.23e-5 * np.exp(70.65e3 / RT) * co + 6.12e-9 * np.exp(82.9e3 / RT) * h2
        den += 6.65e-4 * np.exp(38.28e3 / RT) * ch4 + 1.77e5 * np.exp(-88.68e3 / RT) * h2o / h2
        r1 = k1 / h2**2.5 * (ch4 * h2o - h2**3 * co / K1) / den**2
        r2 = k2 / h2 * (co * h2o - h2 * co2 / K2) / den**2
        r3 = k3 / h2**3.5 * (ch4 * h2o**2 - h2**4 * co2 / (K1 * K2)) / den**2
        # Effectiveness factors
        pf = Pf / 1e5
        Dm = 1.43e-7 * T**1.75 / (P / 1e5 * np.sqrt(2 / (1 / 44.0095 + 1 / 2.01588)))
        Dm /= (26.7 ** (1 / 3) + 6.12 ** (1 / 3)) ** 2
        rates = []
        for r, khat in ((r1, k1 / pf**0.5), (r2, k2 * pf), (r3, k3 / pf**0.5)):
            phi = np.sqrt(khat * rho_s * (1 - eps) / (rho * eps) * dp**2 / (4 * Dm))
            rates.append(a * (1 - eps) * rho_s * r * 3 / phi * (1 / np.tanh(phi) - 1 / phi))
        r1, r2, r3 = rates
        dJ = [r2 + r3, 3 * r1 + r2 + 4 * r3, r1 - r2, -r1 - r2 - 2 * r3, -r1 - r3]
        # Heat exchange, laminar coolant
        rho_m = rho * (y @ M)
        Re = rho_m * v * dp / mu
        gz = G / Ac * 0.02 / muc * (cpc * muc / lamc) * 0.02 / L
        h_c = lamc / 0.02 * (3.66 + 0.065 * gz / (1 + 0.04 * gz ** (2 / 3)))
        U = 1 / (dp / (lam * (24 + 0.34 * Re**0.77)) + 0.002 / 16.0 + 1 / h_c)
        q = U * 13 * np.pi * 0.024 * (T - Tc)  # W/m
        heat = -(206.1e3 * r1 - 41.2e3 * r2 + 164.9e3 * r3)
        dT = (heat - (q + 0.01 * np.pi * 0.2 * (T - 298.0)) / Ar) / (eps * rho * cp * v)
        dTc = q / (G * cpc)
        us = eps * v
        dP = -150 * (1 - eps) ** 2 * mu * us / (dp**2 * eps**3)
        dP -= 1.75 * (1 - eps) * rho_m * us**2 / (dp * eps**3)
        return np.array([*dJ, dT, dTc, dP])

    u0 = np.array([*Jf, Tf, BASE["T_cf"], Pf])
    atol = np.array([1e-9] * 5 + [1e-7, 1e-7, 1e-4])
    sol = solve_ivp(f, (0.0, L), u0, method="LSODA", rtol=1e-10, atol=atol, t_eval=z)
    assert sol.success
    J, (T, Tc, P) = sol.y[:5].T, sol.y[5:]
    C = J / np.sqrt(eps * vf * J.sum(axis=1, keepdims=True) / Cf)
    return {"C": C, "T": T, "Tc": Tc, "P": P, "n_out": Ar * J[-1]}


def centres(unit):
    w = np.asarray(unit.p["widths"])
    return np.cumsum(w) - 0.5 * w


@pytest.mark.slow
def test_plug_flow_limit_vs_scipy():
    errors = []
    for n in (100, 200, 400):  # without dispersion the front is about 1 mm wide
        streams, unit = plant(n, f_D=1e-6, f_k=1e-6, stretch=6.0)
        ref = plug_flow(np.append(centres(unit), 1.0))
        S, own, _ = steady(streams, unit, {k: ref[k][:-1] for k in ("C", "T", "Tc", "P")})
        got = np.array([S["product"].T, S["coolant_out"].T, S["product"].P])
        exact = np.array([ref["T"][-1], ref["Tc"][-1], ref["P"][-1]])
        dn = np.max(np.abs(S["product"].n - ref["n_out"])) / S["product"].F
        errors.append([dn, *np.abs(got - exact), np.max(np.abs(own["T"] - ref["T"][:-1]))])
        print(n, "outlet dn/F, dT, dTc, dP and max dT:", errors[-1])
    errors = np.array(errors)
    assert np.all(errors[-1, :4] < [1e-5, 5e-3, 1e-3, 1e-2])
    converging = [0, 1, 3]  # the small coolant error changes sign between these grids
    assert np.all(errors[-1, converging] < 0.5 * errors[-2, converging])


# --- Base case -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def base():
    """Newton steady state of the base case on 25 cells, from a late transient state."""
    streams, unit = plant(25)
    S, own, _ = transient(streams, unit, 3000.0, 1e-4, 1e-4)
    return steady(S, unit, own)


def test_base_case_steady_balances_and_diagnostics(base):
    S, own, unit = base
    rep = report(S, own, unit)
    for v in own.values():
        assert np.all(np.isfinite(v))
    assert np.all(own["C"] >= 0.0)
    assert np.max(np.abs(rep["elements"])) < 1e-10
    print({k: float(rep[k]) for k in ("X_CO2", "S_CH4", "T_max", "z_max", "dP")})
    print("C_t R T / P - 1:", float(rep["gas_law"].min()), float(rep["gas_law"].max()))
    # The paper's velocity closure is not ideal-gas consistent; its size is documented (§ 6.7).
    assert 0.15 < np.min(rep["gas_law"]) and np.max(rep["gas_law"]) < 0.40
    assert rep["laminar"]
    # Ten times the coolant leaves the laminar branch.
    ins = (S["feed"], replace(S["coolant"], n=20.0 * S["coolant"].n))
    outs = tuple(S[k] for k in OUTS)
    assert not bed_report(ins, outs, {**unit.p, "P": own["P"]}, own)["laminar"]


def test_heat_given_off_by_the_bed_reaches_the_coolant(base):
    S, own, unit = base
    rep, w = report(S, own, unit), np.asarray(unit.p["widths"])  # L = 1 m
    T, Tc, P = (np.asarray(own[k]) for k in ("T", "Tc", "P"))
    A_r = np.pi / 4 * (0.2**2 - 13 * 0.024**2)
    C_t = np.asarray(own["C"]).sum(axis=1)
    cp = np.sum(np.asarray(own["C"]) * np.asarray(jax.vmap(sabatier.gas_cp)(own["T"])), axis=1) / C_t  # fmt: skip
    C_f = BASE["P_f"] / (8.314462618 * BASE["T_f"])
    m = BASE["GHSV"] * C_t / C_f * P / (8.314462618 * T) * cp  # W/(m2 K), as in § 6.7

    # Bed side: heat of reaction from the outlet flows, less the heat kept by the gas and the loss.
    co, ch4 = S["product"].n[2], S["product"].n[4]
    released = 164.9e3 * ch4 - 41.2e3 * co
    # The feed is heated to the inlet face at its own heat capacity: m_f (T_in - T_f) = k dT/dz.
    m_f = float(S["feed"].n @ sabatier.gas_cp(BASE["T_f"])) / A_r
    k = 2.0 * m[0] / float(rep["Pe_h"][0]) / w[0]
    T_in = (m_f * BASE["T_f"] + k * T[0]) / (m_f + k)
    T_path = np.concatenate([[T_in], T, [S["product"].T]])
    m_path = np.concatenate([m[:1], m, m[-1:]])
    gas = m_f * (T_in - BASE["T_f"]) + np.sum(0.5 * (m_path[1:] + m_path[:-1]) * np.diff(T_path))
    gas *= A_r
    loss = 0.01 * np.pi * 0.2 * np.sum(w * (T - 298.0))
    # Exchange term of the bed balance, U from the Stanton number, and the enthalpy rise of the salt.
    exchange = A_r * np.sum(np.asarray(rep["St"]) * m * (T - Tc) * w)
    Tcs = np.linspace(BASE["T_cf"], float(S["coolant_out"].T), 201)
    duty = float(S["coolant"].n[0]) * np.trapezoid(np.asarray(sabatier.salt_cp(Tcs)), Tcs)
    print("W: released", released, "gas", gas, "loss", loss, "exchange", exchange, "duty", duty)
    np.testing.assert_allclose(released - gas - loss, exchange, rtol=1e-8)
    np.testing.assert_allclose(duty, exchange, rtol=1e-4)  # 5/6 with the inner surface in the salt


def test_activity_as_a_state(base):
    S, own, unit = base
    ins, outs = tuple(S[k] for k in INS), tuple(S[k] for k in OUTS)
    x = {k: own[k] for k in ("C", "T", "Tc")}
    a = jnp.linspace(0.2, 1.0, 25)
    p = {**unit.p, "P": own["P"], "a": a}
    held, g = packed_bed(ins, outs, p, None, x)
    p.pop("a")
    dx, g2 = packed_bed(ins, outs, p, None, {**x, "a": a})
    for k in held:
        np.testing.assert_array_equal(dx[k], held[k])
    np.testing.assert_array_equal(g, g2)
    C, T = np.asarray(own["C"]), np.asarray(own["T"])
    r_d = 2.35e8 / 60.0 * np.exp(-178e3 / (8.314462618 * T)) * C[:, 4] / C[:, 1]
    np.testing.assert_allclose(dx["a"], -r_d * a, rtol=1e-12)


@pytest.mark.slow
def test_steady_sensitivities_vs_central_differences(base):
    S, own, unit = base
    unit = replace(unit, p={**unit.p, "P": own["P"]}, states={k: own[k] for k in unit.states})
    q0 = {**BASE, "eps": 0.4, "a": 1.0, "f_U": 1.0, "d_p": 0.003}

    def inputs(q):
        gas, salt = bed_streams(**{k: q[k] for k in BASE})
        p = {k: q[k] for k in ("eps", "f_U", "d_p")} | {"a": q["a"] * jnp.ones(25)}
        return {"feed": gas, "coolant": salt}, {"bed": p}

    residual, u, unpack, _ = assemble(S, [unit], [], None)
    outlet = lambda S: jnp.array([S["product"].T, S["coolant_out"].T, *S["product"].n])
    J = implicit_jacobian(lambda u, q: residual(u, *inputs(q)), u, q0)
    solve = prepare_steady(Flowsheet(S, [unit], [], None))
    for k, v in q0.items():
        # unpack is linear in u, with the fixed feeds passed through
        grad = outlet(unpack(J[k])[0])
        ends = []
        for sign in (1.0, -1.0):
            feeds, p = inputs(q0 | {k: v * (1.0 + sign * 1e-4)})
            Sq, _, info = solve(feeds, p=p, guess=S)
            assert info.converged
            ends.append(outlet(Sq))
        central = (ends[0] - ends[1]) / (2e-4 * v)
        assert np.linalg.norm(central) > 0
        np.testing.assert_allclose(grad, central, rtol=1e-4, atol=1e-5 * np.abs(central).max())


@pytest.mark.slow
def test_short_transient_vs_scipy():
    streams, unit = plant(10)
    _, own, (rhs, y0, n_diff, p, r) = transient(streams, unit, 20.0, 1e-8, 1e-8)

    # g is linear in the pressures and outlets at given states, so one solve eliminates them.
    @jax.jit
    def f(x):
        g = lambda z: rhs(0.0, jnp.concatenate([x, z]), p)[n_diff:]
        z = y0[n_diff:]
        z = z - jnp.linalg.solve(jax.jacfwd(g)(z), g(z))
        return rhs(0.0, jnp.concatenate([x, z]), p)[:n_diff]

    jac = jax.jit(jax.jacfwd(f))
    ref = solve_ivp(lambda _, x: np.asarray(f(x)), (0.0, 20.0), np.asarray(y0[:n_diff]),
                    method="Radau", jac=lambda _, x: np.asarray(jac(x)), rtol=1e-9, atol=1e-9)  # fmt: skip
    assert ref.success
    err = np.max(np.abs(r.y[:n_diff] / ref.y[:, -1] - 1.0))
    print("largest relative difference", err, "T range", own["T"].min(), own["T"].max())
    assert np.max(np.abs(own["T"] - 550.0)) > 50.0  # the bed has moved
    np.testing.assert_allclose(r.y[:n_diff], ref.y[:, -1], rtol=1e-6)


@pytest.mark.slow
def test_long_transient_reaches_the_newton_steady_state(base):
    # Newton starts from the 25-cell solution, not from this transient.
    streams, unit = plant(40)
    S_newton, own, _ = steady(streams, unit, base[1])
    S, late, _ = transient(streams, unit, 5000.0, 1e-6, 1e-6)  # what is left scales with rtol
    for k in ("C", "T", "Tc", "P"):
        err = np.max(np.abs(late[k] / own[k] - 1.0))
        print(k, "largest relative difference", err)
        assert err < 1e-8
    np.testing.assert_allclose(S["product"].n, S_newton["product"].n, rtol=1e-8)


@pytest.mark.slow
def test_grid_study(base):
    own, rows = base[1], []
    for n in (50, 100, 200, 400):
        S, own, unit = steady(*plant(n), own)
        rep = report(S, own, unit)
        assert np.all(own["C"] >= 0.0) and np.max(np.abs(rep["elements"])) < 1e-10
        rows.append([rep["X_CO2"], rep["T_max"], S["product"].T, S["coolant_out"].T])
        print(n, [float(v) for v in rows[-1]])
    steps = np.abs(np.diff(np.array(rows), axis=0))
    order = np.log2(steps[-2] / steps[-1])
    print(
        "observed order",
        order,
        "extrapolated",
        np.array(rows[-1]) + (rows[-1] - np.array(rows[-2])) / 3,
    )
    assert np.all(np.abs(order - 2.0) < 0.15)
    assert np.all(steps[-1] / 3.0 < [2e-5, 0.02, 0.02, 0.012])  # error left at 400 cells


@pytest.mark.slow
def test_reactor_order_on_a_resolved_front():
    # The inlet 12.5 mm of the base case: same velocities and coolant flow, front resolved.
    L = 0.0125
    gas, salt = bed_streams(**BASE | {"GHSV": BASE["GHSV"] / L}, L=L)
    streams = {"feed": gas, "coolant": salt, "product": gas, "coolant_out": salt}
    unit = lambda n: bed_unit("bed", INS, OUTS, n, gas, stretch=0.0, L=L)
    _, own, _ = transient(streams, unit(25), 3000.0, 1e-5, 1e-5)
    rows = []
    for n in (50, 100, 200, 400):
        S, own, _ = steady(streams, unit(n), own)
        rows.append([S["product"].T, *S["product"].n[:2], S["coolant_out"].T])
    steps = np.abs(np.diff(np.array(rows), axis=0))
    order = np.log2(steps[:-1] / steps[1:])
    print("observed order", order)
    assert np.all(order[-1] > 1.7)


def test_streams_match_operating_conditions():
    gas, salt = bed_streams(**BASE)
    A_r, A_c = 0.02553, 0.004084  # Sun et al. 2017 Table 1, L = 1 m
    # GHSV is the feed volume per bed volume and time; G_c / G_c0 takes up 0.4 of the heat.
    np.testing.assert_allclose(gas.F * 8.314462618 * 650.0 / 5e5 / A_r, BASE["GHSV"], rtol=1e-3)
    heat = salt.n[0] * sabatier.salt_cp(415.0) * 300.0
    np.testing.assert_allclose(heat, 0.4 * 164.9e3 * gas.n[0], rtol=1e-12)
    Re_c = salt.n[0] / A_c * BED["D_c"] / sabatier.salt_viscosity(415.0)
    np.testing.assert_allclose(Re_c, 18.0, rtol=0.1)
