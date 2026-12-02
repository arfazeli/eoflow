"""Peng-Robinson equation of state for mixtures (docs/SPEC.md § 3.2). SI units (§ 1)."""

from functools import partial

import jax
import jax.numpy as jnp

R = 8.31446261815324  # J/(mol K), CODATA 2018 exact (§ 3.1)
# Critical-point constants of PR (dP/dv = d2P/dv2 = 0 at Tc, Pc); tested from first principles.
OMEGA_A = 0.4572355289213822
OMEGA_B = 0.07779607390388846
_SQ2 = 2.0**0.5
_sg = jax.lax.stop_gradient


def pr_ab(T, comps, kij=None):
    """a_ij(T) (n, n) in Pa m^6/mol^2 and b_i (n,) in m^3/mol (§ 3.2)."""
    kappa = 0.37464 + 1.54226 * comps.omega - 0.26992 * comps.omega**2
    sqrt_a = (OMEGA_A * (R * comps.Tc) ** 2 / comps.Pc) ** 0.5 * (
        1.0 + kappa * (1.0 - jnp.sqrt(T / comps.Tc))
    )
    b = OMEGA_B * R * comps.Tc / comps.Pc
    aij = jnp.outer(sqrt_a, sqrt_a)
    return (aij if kij is None else (1.0 - kij) * aij), b


def _cubic(A, B):
    """Coefficients c2, c1, c0 of Z^3 + c2 Z^2 + c1 Z + c0 (§ 3.2)."""
    return -(1.0 - B), A - 3.0 * B**2 - 2.0 * B, -(A * B - B**2 - B**3)


def _roots(A, B):
    """(Z_liquid, Z_vapour, distinct), values only: smallest real root > B, largest real root, and
    whether they differ. With three real roots at most one lies below B (f(B) = -2B^2 < 0), so the
    smallest root > B is z_lo when z_lo > B and otherwise the largest root (§ 3.2)."""
    c2, c1, c0 = _cubic(A, B)
    f = lambda z: ((z + c2) * z + c1) * z + c0
    df = lambda z: (3.0 * z + 2.0 * c2) * z + c1
    p = c1 - c2**2 / 3.0
    q = 2.0 * c2**3 / 27.0 - c2 * c1 / 3.0 + c0
    disc = (q / 2.0) ** 2 + (p / 3.0) ** 3
    sd = jnp.sqrt(jnp.maximum(disc, 0.0))
    t_one = jnp.cbrt(-q / 2.0 + sd) + jnp.cbrt(-q / 2.0 - sd)  # Cardano, one real root
    r = jnp.sqrt(jnp.maximum(-p / 3.0, 0.0))
    phi = jnp.arccos(jnp.clip(-q / 2.0 / jnp.where(r > 0, r**3, 1.0), -1.0, 1.0))
    three = disc < 0
    z_lo = jnp.where(three, 2.0 * r * jnp.cos((phi + 2.0 * jnp.pi) / 3.0), t_one) - c2 / 3.0
    z_hi = jnp.where(three, 2.0 * r * jnp.cos(phi / 3.0), t_one) - c2 / 3.0
    for _ in range(3):  # Newton polish against cancellation in the closed form
        z_lo = z_lo - jnp.where(df(z_lo) != 0, f(z_lo) / df(z_lo), 0.0)
        z_hi = z_hi - jnp.where(df(z_hi) != 0, f(z_hi) / df(z_hi), 0.0)
    distinct = three & (z_lo > B)
    return jnp.where(distinct, z_lo, z_hi), z_hi, distinct


def _ift(z0, A, B):
    """One Newton step from the frozen root z0: value z0, derivative -f_theta/f_Z (§ 3.2)."""
    c2, c1, c0 = _cubic(A, B)
    f = ((z0 + c2) * z0 + c1) * z0 + c0
    return z0 - f / _sg((3.0 * z0 + 2.0 * c2) * z0 + c1)


def _state(Z, A, B, x, aij, b_i):
    a, b = x @ aij @ x, x @ b_i
    L = jnp.log((Z + (1.0 + _SQ2) * B) / (Z + (1.0 - _SQ2) * B))
    c = A / (2.0 * _SQ2 * B) * L
    lnphi = b_i / b * (Z - 1.0) - jnp.log(Z - B) - c * (2.0 * (aij @ x) / a - b_i / b)
    g_res = Z - 1.0 - jnp.log(Z - B) - c  # = sum x_i ln phi_i
    return lnphi, g_res


def _phase_state(T, P, x, comps, kij, phase):
    """(Z, A, B, a_ij, b_i) for the chosen root (§ 3.2)."""
    aij, b_i = pr_ab(T, comps, kij)
    RT = R * T
    A = (x @ aij @ x) * P / RT**2
    B = (x @ b_i) * P / RT
    z_l, z_v, _ = _roots(_sg(A), _sg(B))
    if phase == "liquid":
        Z = _ift(z_l, A, B)
    elif phase == "vapor":
        Z = _ift(z_v, A, B)
    elif phase == "stable":
        Zl, Zv = _ift(z_l, A, B), _ift(z_v, A, B)
        gl = _state(Zl, A, B, x, aij, b_i)[1]
        gv = _state(Zv, A, B, x, aij, b_i)[1]
        Z = jnp.where(gl < gv, Zl, Zv)
    else:
        raise ValueError(f"phase must be 'liquid', 'vapor' or 'stable', not {phase!r}")
    return Z, A, B, aij, b_i


@partial(jax.jit, static_argnames="phase")
def pr_lnphi(T, P, x, comps, kij=None, phase="vapor"):
    """Fugacity coefficients ln phi_i (n,) and Z of mole fractions x at T [K], P [Pa].

    phase: "liquid" (smallest root > B), "vapor" (largest root), or "stable" (the root with the
    lower residual Gibbs energy). With one real root all three give the same result.
    """
    Z, A, B, aij, b_i = _phase_state(T, P, x, comps, kij, phase)
    return _state(Z, A, B, x, aij, b_i)[0], Z


def pr_distinct_roots(T, P, x, comps, kij=None):
    """True if the cubic has distinct liquid and vapour roots (§ 3.2); no derivatives."""
    aij, b_i = pr_ab(T, comps, kij)
    RT = R * T
    return _roots(_sg((x @ aij @ x) * P / RT**2), _sg((x @ b_i) * P / RT))[2]


T0 = 298.15  # K, enthalpy reference temperature (§ 3.1)
_K = jnp.arange(5)


def cp_ig(T, comps):
    """Ideal-gas heat capacities (n,) [J/(mol K)], Poling polynomial (§ 3.4)."""
    return R * comps.cp @ (T**_K)


def h_ig(T, comps):
    """Ideal-gas enthalpies (n,) [J/mol] on the elements reference: Hf + integral of cp_ig."""
    return comps.Hf + R * comps.cp @ ((T ** (_K + 1) - T0 ** (_K + 1)) / (_K + 1))


@partial(jax.jit, static_argnames="phase")
def pr_h(T, P, x, comps, kij=None, phase="vapor"):
    """Molar enthalpy [J/mol] of a phase: sum x_i h_ig,i(T) + PR departure (§ 3.4)."""
    T = jnp.asarray(T, dtype=jnp.float64)
    Z, _, B, _, b_i = _phase_state(T, P, x, comps, kij, phase)
    a, dadT = jax.jvp(lambda t: x @ pr_ab(t, comps, kij)[0] @ x, (T,), (jnp.ones_like(T),))
    b = x @ b_i
    L = jnp.log((Z + (1.0 + _SQ2) * B) / (Z + (1.0 - _SQ2) * B))
    h_dep = R * T * (Z - 1.0) + (T * dadT - a) / (2.0 * _SQ2 * b) * L
    return x @ h_ig(T, comps) + h_dep
