"""PT flash (docs/SPEC.md § 3.3) vs thermo's FlashVL and vs the equilibrium conditions."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eoflow.components import components
from eoflow.flash import flash_pt, rachford_rice
from eoflow.thermo import R, pr_lnphi

thermo = pytest.importorskip("thermo")
brentq = pytest.importorskip("scipy.optimize").brentq

HC = components("CH4", "C2H6", "C3H8", "nC4H10")
Z_HC = jnp.array([0.4, 0.2, 0.2, 0.2])
KO = components("H2O", "CH4", "CO2", "H2")
Z_KO = jnp.array([0.3, 0.5, 0.1, 0.1])
# thermo's successive substitution stops with fugacity residuals up to ~1e-7 even with tightened
# tolerances, so the comparison tolerance is set by thermo; eoflow's own equilibrium is checked
# to 1e-10 separately.
TOL_THERMO = 1e-6


def thermo_flasher(c):
    n = len(c.names)
    consts = thermo.ChemicalConstantsPackage(
        Tcs=list(map(float, c.Tc)), Pcs=list(map(float, c.Pc)),
        omegas=list(map(float, c.omega)), MWs=[float(m) * 1e3 for m in c.M],
    )  # fmt: skip
    cps = [
        thermo.HeatCapacityGas(poly_fit=(50.0, 1000.0, list(R * np.asarray(c.cp[i])[::-1])))
        for i in range(n)
    ]
    props = thermo.PropertyCorrelationsPackage(consts, HeatCapacityGases=cps, skip_missing=True)
    kw = {
        "Tcs": consts.Tcs,
        "Pcs": consts.Pcs,
        "omegas": consts.omegas,
        "kijs": np.zeros((n, n)).tolist(),
    }
    fl = thermo.FlashVL(
        consts, props,
        liquid=thermo.CEOSLiquid(thermo.PRMIX, kw, HeatCapacityGases=cps),
        gas=thermo.CEOSGas(thermo.PRMIX, kw, HeatCapacityGases=cps),
    )  # fmt: skip
    fl.PT_SS_TOL = fl.PT_STABILITY_XTOL = 1e-15
    fl.PT_SS_MAXITER = fl.PT_STABILITY_MAXITER = 10000
    return fl


def check_equilibrium(r, T, P, z, c):
    """Fugacity equality and material balance at a two-phase result (independent of thermo)."""
    ll = pr_lnphi(T, P, r.x, c, phase="liquid")[0]
    lv = pr_lnphi(T, P, r.y, c, phase="vapor")[0]
    fug = float(jnp.max(jnp.abs(jnp.log(r.x) + ll - jnp.log(r.y) - lv)))
    bal = float(jnp.max(jnp.abs(r.beta * r.y + (1 - r.beta) * r.x - z)))
    assert fug <= 1e-10 and bal <= 1e-14, (T, P, fug, bal)
    np.testing.assert_allclose([r.x.sum(), r.y.sum()], 1.0, rtol=1e-14)


def compare(fl, c, z, T, P):
    """Returns (max deviation, two-phase?) against thermo; asserts phase count."""
    ref = fl.flash(T=T, P=P, zs=list(map(float, z)))
    r = flash_pt(T, P, z, c)
    assert bool(r.converged), (T, P)
    assert int(ref.phase_count) == (2 if bool(r.two_phase) else 1), (T, P, ref.phase_count)
    if not bool(r.two_phase):
        return 0.0, False
    check_equilibrium(r, T, P, z, c)
    dev = max(
        abs(float(r.beta) - ref.VF),
        np.max(np.abs(np.asarray(r.x) / np.array(ref.liquid0.zs) - 1)),
        np.max(np.abs(np.asarray(r.y) / np.array(ref.gas.zs) - 1)),
    )
    return dev, True


@pytest.mark.parametrize(
    "c,z,Ts,Ps",
    [
        (HC, Z_HC, np.linspace(200.0, 400.0, 9), [1e5, 5e5, 2e6, 5e6]),
        (KO, Z_KO, np.linspace(280.0, 380.0, 6), [1e5, 1e6, 3e6]),
    ],
    ids=["hydrocarbons", "knock-out"],
)
def test_grid_vs_thermo(c, z, Ts, Ps):
    fl = thermo_flasher(c)
    worst, n2 = 0.0, 0
    for T, P in itertools.product(Ts, Ps):
        d, two = compare(fl, c, z, float(T), P)
        worst, n2 = max(worst, d), n2 + two
    print(f"{c.names}: {n2} two-phase of {len(Ts) * len(Ps)}, max deviation {worst:.1e}")
    assert n2 >= 3 and worst <= TOL_THERMO


def test_near_phase_boundaries():
    """Within 0.01 K and 0.5 K of thermo's bubble and dew temperatures."""
    fl = thermo_flasher(HC)
    zs = list(map(float, Z_HC))
    worst = 0.0
    for P in (5e5, 2e6):
        for vf in (0.0, 1.0):
            Tb = fl.flash(P=P, VF=vf, zs=zs).T
            for dT in (-0.5, -0.01, 0.01, 0.5):
                worst = max(worst, compare(fl, HC, Z_HC, Tb + dT, P)[0])
    print(f"near boundaries: max deviation {worst:.1e}")
    assert worst <= TOL_THERMO


def test_rachford_rice_vs_brentq():
    rng = np.random.default_rng(0)
    for _ in range(20):
        z = rng.dirichlet(np.ones(5))
        K = np.exp(rng.normal(0.0, 2.0, 5))
        K[0], K[1] = 3.0, 0.2  # straddle 1
        g = lambda b, z=z, K=K: np.sum(z * (K - 1) / (1 + b * (K - 1)))
        lo, hi = 1 / (1 - K.max()), 1 / (1 - K.min())
        want = brentq(g, lo + 1e-12 * (hi - lo), hi - 1e-12 * (hi - lo), xtol=1e-15, rtol=1e-15)
        np.testing.assert_allclose(rachford_rice(jnp.asarray(z), jnp.asarray(K)), want, rtol=1e-12)


def test_derivatives_vs_fd():
    T, P = 300.0, 2e6

    def out(T, P, z):
        r = flash_pt(T, P, z, HC)
        return jnp.concatenate([r.beta[None], r.x, r.y])

    jT, jP, jz = jax.jacfwd(out, argnums=(0, 1, 2))(T, P, Z_HC)
    hT, hP, hz = 1e-4 * T, 1e-5 * P, 1e-6
    fdT = (out(T + hT, P, Z_HC) - out(T - hT, P, Z_HC)) / (2 * hT)
    fdP = (out(T, P + hP, Z_HC) - out(T, P - hP, Z_HC)) / (2 * hP)
    e = jnp.eye(4)
    fdz = jnp.stack(
        [(out(T, P, Z_HC + hz * e[j]) - out(T, P, Z_HC - hz * e[j])) / (2 * hz) for j in range(4)],
        1,
    )
    for got, fd in ((jT, fdT), (jP, fdP), (jz, fdz)):
        np.testing.assert_allclose(got, fd, rtol=1e-6, atol=1e-8 * float(jnp.max(jnp.abs(fd))))
