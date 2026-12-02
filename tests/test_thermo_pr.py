"""Peng-Robinson (docs/SPEC.md § 3.2) vs thermo's PRMIX and vs first principles."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eoflow.components import components
from eoflow.thermo import R, pr_ab, pr_lnphi

eos_mix = pytest.importorskip("thermo.eos_mix")

SAB = components("H2", "CO2", "CO", "CH4", "H2O")
X_SAB = jnp.array([0.5, 0.12, 0.03, 0.2, 0.15])
HC = components("CH4", "C2H6", "C3H8", "nC4H10")
X_HC = jnp.array([0.4, 0.2, 0.2, 0.2])
WAT = components("H2O", "CO2", "CH4")
X_WAT = jnp.array([0.98, 0.01, 0.01])


def kij_random(n, seed):
    k = np.random.default_rng(seed).uniform(-0.05, 0.15, (n, n))
    k = (k + k.T) / 2
    np.fill_diagonal(k, 0.0)
    return jnp.asarray(k)


def compare(c, x, T, P, kij):
    """Compare every root thermo reports; returns (max rel error, phases seen)."""
    n = len(c.names)
    e = eos_mix.PRMIX(
        Tcs=list(map(float, c.Tc)), Pcs=list(map(float, c.Pc)), omegas=list(map(float, c.omega)),
        zs=list(map(float, x)), kijs=np.zeros((n, n)).tolist() if kij is None else np.asarray(kij).tolist(),
        T=T, P=P,
    )  # fmt: skip
    worst, seen = 0.0, set()
    for ph, name in (("l", "liquid"), ("g", "vapor")):
        if not hasattr(e, f"Z_{ph}"):
            continue
        seen.add(ph)
        lnphi, Z = pr_lnphi(T, P, x, c, kij, phase=name)
        ref = np.array(getattr(e, f"lnphis_{ph}"))
        worst = max(
            worst,
            abs(float(Z) / getattr(e, f"Z_{ph}") - 1),
            np.max(np.abs(np.asarray(lnphi) - ref) / (np.abs(ref) + 1e-2)),
        )
    if seen == {"l", "g"}:  # the stable root is the one with the lower departure Gibbs energy
        _, Zs = pr_lnphi(T, P, x, c, kij, phase="stable")
        want = e.Z_l if e.G_dep_l < e.G_dep_g else e.Z_g
        assert abs(float(Zs) / want - 1) < 1e-8
    return worst, seen


CASES = [
    ("sabatier", SAB, X_SAB, [300.0, 500.0, 700.0, 900.0], [1e5, 1e6, 5e6]),
    ("hydrocarbons", HC, X_HC, [220.0, 250.0, 300.0, 350.0], [1e5, 1e6, 2e6, 4e6]),
    ("water-rich", WAT, X_WAT, [300.0, 350.0, 450.0], [1e5, 1e6, 5e6]),
]


@pytest.mark.parametrize("with_kij", [False, True])
def test_vs_thermo(with_kij):
    """Z and ln phi to 1e-8 relative (ln phi with a 1e-2 floor, i.e. 1e-10 absolute)."""
    for name, c, x, Ts, Ps in CASES:
        kij = kij_random(len(c.names), 1) if with_kij else None
        worst, both = 0.0, 0
        for T, P in itertools.product(Ts, Ps):
            w, seen = compare(c, x, T, P, kij)
            worst, both = max(worst, w), both + (seen == {"l", "g"})
        print(f"{name} kij={with_kij}: max rel err {worst:.1e}, {both} three-root states")
        assert worst <= 1e-8
        if name == "hydrocarbons":
            assert both > 0


def test_critical_point():
    """dP/dv = d2P/dv2 = 0 and P = Pc at Tc for pure fluids: checks Omega_a, Omega_b."""
    for name in ("CO2", "CH4", "H2O"):
        c = components(name)
        Tc, Pc = float(c.Tc[0]), float(c.Pc[0])
        aij, b = pr_ab(Tc, c)
        a, b = aij[0, 0], b[0]
        P = lambda v, Tc=Tc, a=a, b=b: R * Tc / (v - b) - a / (v**2 + 2 * b * v - b**2)
        dP, d2P = jax.grad(P), jax.grad(jax.grad(P))
        v = 0.3074 * R * Tc / Pc
        for _ in range(30):  # Newton on d2P/dv2 = 0
            v = v - d2P(v) / jax.grad(d2P)(v)
        res = (float(P(v)) / Pc - 1, float(dP(v) * v / Pc), float(d2P(v) * v**2 / Pc))
        print(f"{name}: P/Pc - 1 = {res[0]:.1e}, v dP/dv / Pc = {res[1]:.1e}")
        assert max(map(abs, res)) <= 1e-9


def test_low_pressure_virial_limit():
    """At P -> 0, ln phi_i -> (2 sum_j x_j B_ij - B) P/(RT), B_ij = (b_i + b_j)/2 - a_ij/(RT)."""
    T, P = 400.0, 10.0
    kij = kij_random(5, 2)
    aij, b = pr_ab(T, SAB, kij)
    Bij = (b[:, None] + b[None, :]) / 2 - aij / (R * T)
    want = (2 * Bij @ X_SAB - X_SAB @ Bij @ X_SAB) * P / (R * T)
    got, Z = pr_lnphi(T, P, X_SAB, SAB, kij)
    np.testing.assert_allclose(got, want, rtol=1e-6)
    np.testing.assert_allclose(Z - 1, (X_SAB @ Bij @ X_SAB) * P / (R * T), rtol=1e-6)


@pytest.mark.parametrize("phase", ["liquid", "vapor"])
def test_lnphi_is_partial_molar_gres(phase):
    """ln phi_i = d(n g_res)/dn_i with g_res = Z - 1 - ln(Z - B) - A/(2 sqrt2 B) ln(...)."""
    T, P, kij = 250.0, 1e6, kij_random(4, 3)

    def n_gres(n):
        x = n / n.sum()
        _, Z = pr_lnphi(T, P, x, HC, kij, phase=phase)
        aij, b = pr_ab(T, HC, kij)
        A, B = x @ aij @ x * P / (R * T) ** 2, x @ b * P / (R * T)
        s2 = 2.0**0.5
        L = jnp.log((Z + (1 + s2) * B) / (Z + (1 - s2) * B))
        return n.sum() * (Z - 1 - jnp.log(Z - B) - A / (2 * s2 * B) * L)

    lnphi, _ = pr_lnphi(T, P, X_HC, HC, kij, phase=phase)
    np.testing.assert_allclose(jax.grad(n_gres)(X_HC), lnphi, rtol=1e-10, atol=1e-12)


def test_derivatives_vs_fd():
    """jacfwd w.r.t. T, P, x vs central differences, both roots of a three-root state."""
    T, P = 250.0, 1e6
    for phase in ("liquid", "vapor"):
        f = lambda T, P, x, phase=phase: pr_lnphi(T, P, x, HC, phase=phase)[0]
        jT, jP, jx = jax.jacfwd(f, argnums=(0, 1, 2))(T, P, X_HC)
        hT, hP, hx = 1e-4 * T, 1e-5 * P, 1e-6
        fdT = (f(T + hT, P, X_HC) - f(T - hT, P, X_HC)) / (2 * hT)
        fdP = (f(T, P + hP, X_HC) - f(T, P - hP, X_HC)) / (2 * hP)
        eye = jnp.eye(4)
        fdx = jnp.stack(
            [
                (f(T, P, X_HC + hx * eye[j]) - f(T, P, X_HC - hx * eye[j])) / (2 * hx)
                for j in range(4)
            ],
            1,
        )
        for got, fd in ((jT, fdT), (jP, fdP), (jx, fdx)):
            np.testing.assert_allclose(got, fd, rtol=1e-6, atol=1e-9 * float(jnp.max(jnp.abs(fd))))
    _, zl = pr_lnphi(T, P, X_HC, HC, phase="liquid")
    _, zv = pr_lnphi(T, P, X_HC, HC, phase="vapor")
    assert zv > 3 * zl  # genuinely two roots


def test_bad_phase():
    with pytest.raises(ValueError):
        pr_lnphi(300.0, 1e5, X_SAB, SAB, phase="gas")
