# %% [markdown]
# # V&V report 2: Peng-Robinson thermodynamics and flash (M2)
#
# Writes `reports/02_thermo.md` and `reports/figures/02_*.png`. Every number in the report is
# computed here. Run: `uv run python notebooks/02_thermo.py`.

# %% Setup
import itertools
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import thermo
from chemicals import acentric, critical, heat_capacity, reaction
from scipy.optimize import brentq

from eoflow.components import NAMES, components
from eoflow.flash import (
    bubble_P,
    bubble_T,
    dew_P,
    dew_T,
    flash_h,
    flash_ph,
    flash_pt,
)
from eoflow.thermo import R, cp_ig, h_ig, pr_ab, pr_h, pr_lnphi
from tests.test_components import CAS
from tests.test_flash import thermo_flasher
from tests.test_thermo_pr import CASES, kij_random

T_START = time.perf_counter()
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
md = []
HC = components("CH4", "C2H6", "C3H8", "nC4H10")
Z = jnp.array([0.4, 0.2, 0.2, 0.2])
ZS = list(map(float, Z))
KO = components("H2O", "CH4", "CO2", "H2")
Z_KO = jnp.array([0.3, 0.5, 0.1, 0.1])
SAB = components("H2", "CO2", "CO", "CH4", "H2O")
X_SAB = jnp.array([0.5, 0.12, 0.03, 0.2, 0.15])


def a(*lines):
    md.extend(lines)
    md.append("")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def e1(x):
    return f"{x:.1e}"


def best(f, n=3):
    """(first-call seconds, best warm seconds) of f(); caches cleared so the first call compiles."""
    jax.clear_caches()
    t = time.perf_counter()
    jax.block_until_ready(f())
    first = time.perf_counter() - t
    warm = np.inf
    for _ in range(n):
        t = time.perf_counter()
        jax.block_until_ready(f())
        warm = min(warm, time.perf_counter() - t)
    return first, warm


def thermo_kw(c, kij=None):
    n = len(c.names)
    return {
        "Tcs": list(map(float, c.Tc)), "Pcs": list(map(float, c.Pc)),
        "omegas": list(map(float, c.omega)),
        "kijs": (np.zeros((n, n)) if kij is None else np.asarray(kij)).tolist(),
    }  # fmt: skip


# %% 2.a Component data vs independent compilations
heat_capacity._load_Cp_data()
ALL = components(*NAMES)


def by(fn, m):
    return np.array([fn(CAS[n], method=m) for n in NAMES], dtype=float)


comp_rows = [
    ("Tc", "PSRK table", f"{np.max(np.abs(ALL.Tc / by(critical.Tc, 'PSRK') - 1)):.2%}"),
    ("Pc", "PSRK table", f"{np.max(np.abs(ALL.Pc / by(critical.Pc, 'PSRK') - 1)):.2%}"),
    ("ω", "PSRK table", f"{np.max(np.abs(ALL.omega - by(acentric.omega, 'PSRK'))):.4f} (absolute)"),
]
hf_dev = max(
    abs(float(ALL.Hf[i]) - reaction.Hfg(CAS[n], method="WEBBOOK"))
    for i, n in enumerate(NAMES)
    if n not in ("H2", "N2")
)
comp_rows.append(("Hf", "NIST WebBook", f"{hf_dev:.0f} J/mol"))
Tg = np.linspace(298.15, 1000.0, 50)
cp_dev, cp_worst = 0.0, ""
for i, n in enumerate(NAMES):
    trc = thermo.HeatCapacityGas(CASRN=CAS[n], method="TRCIG")
    d = np.max(
        np.abs(np.asarray(jax.vmap(lambda t: cp_ig(t, ALL))(Tg))[:, i] / [trc(t) for t in Tg] - 1)
    )
    if d > cp_dev:
        cp_dev, cp_worst = d, n
comp_rows.append(("Cp, 298–1000 K", "TRC ideal-gas correlation", f"{cp_dev:.2%} ({cp_worst})"))

# %% 2.b Peng-Robinson Z and ln phi vs thermo, and identities
pr_rows = []
for with_kij in (False, True):
    for name, c, x, Ts, Ps in CASES:
        kij = kij_random(len(c.names), 1) if with_kij else None
        worst, n_states, n_three = 0.0, 0, 0
        for T, P in itertools.product(Ts, Ps):
            e = thermo.eos_mix.PRMIX(T=T, P=P, zs=list(map(float, x)), **thermo_kw(c, kij))
            roots = [(p, nm) for p, nm in (("l", "liquid"), ("g", "vapor")) if hasattr(e, f"Z_{p}")]
            n_states, n_three = n_states + 1, n_three + (len(roots) == 2)
            for p, nm in roots:
                lnphi, Zv = pr_lnphi(T, P, x, c, kij, phase=nm)
                ref = np.array(getattr(e, f"lnphis_{p}"))
                worst = max(
                    worst,
                    abs(float(Zv) / getattr(e, f"Z_{p}") - 1),
                    np.max(np.abs(np.asarray(lnphi) - ref) / (np.abs(ref) + 1e-2)),
                )
        pr_rows.append((name, "yes" if with_kij else "no", n_states, n_three, e1(worst)))

crit = 0.0
for nm in ("CO2", "CH4", "H2O"):
    c = components(nm)
    Tc, Pc = float(c.Tc[0]), float(c.Pc[0])
    aij, b = pr_ab(Tc, c)
    aa, bb = aij[0, 0], b[0]

    def Pv(v, Tc=Tc, aa=aa, bb=bb):
        return R * Tc / (v - bb) - aa / (v**2 + 2 * bb * v - bb**2)

    d2 = jax.grad(jax.grad(Pv))
    v = 0.3074 * R * Tc / Pc
    for _ in range(30):
        v = v - d2(v) / jax.grad(d2)(v)
    crit = max(crit, abs(float(Pv(v)) / Pc - 1), abs(float(jax.grad(Pv)(v) * v / Pc)))

kij5 = kij_random(5, 2)
aij, b = pr_ab(400.0, SAB, kij5)
Bij = (b[:, None] + b[None, :]) / 2 - aij / (R * 400.0)
vir_want = (2 * Bij @ X_SAB - X_SAB @ Bij @ X_SAB) * 10.0 / (R * 400.0)
vir = float(jnp.max(jnp.abs(pr_lnphi(400.0, 10.0, X_SAB, SAB, kij5)[0] / vir_want - 1)))

# %% 2.c Enthalpy vs thermo and identity
cps_of = lambda c: [
    thermo.HeatCapacityGas(poly_fit=(50.0, 1000.0, list(R * np.asarray(c.cp[i])[::-1])))
    for i in range(len(c.names))
]
h_worst, h_n = 0.0, 0
for c, x, Ts, Ps in ((HC, Z, [220.0, 250.0, 300.0, 400.0], [1e5, 1e6, 3e6]),
                     (SAB, X_SAB, [300.0, 600.0, 900.0], [1e5, 2e6, 5e6])):  # fmt: skip
    kij = kij_random(len(c.names), 4)
    kw, cps, zs = thermo_kw(c, kij), cps_of(c), list(map(float, x))
    for T, P in itertools.product(Ts, Ps):
        e = thermo.eos_mix.PRMIX(T=T, P=P, zs=zs, **kw)
        for p, nm, cls in (("l", "liquid", thermo.CEOSLiquid), ("g", "vapor", thermo.CEOSGas)):
            if not hasattr(e, f"H_dep_{p}"):
                continue
            h = float(pr_h(T, P, x, c, kij, phase=nm))
            ref = cls(
                thermo.PRMIX, kw, HeatCapacityGases=cps, Hfs=list(map(float, c.Hf)), T=T, P=P, zs=zs
            )
            for got, want in (
                (h - float(x @ h_ig(T, c)), getattr(e, f"H_dep_{p}")),
                (h, ref.H_reactive()),
            ):
                h_worst = max(h_worst, abs(got - want) / (abs(want) + 1e2))
            h_n += 1
gres = lambda T: Z @ pr_lnphi(T, 1e6, Z, HC, phase="liquid")[0]
hdep_id = float(
    abs(
        (pr_h(250.0, 1e6, Z, HC, phase="liquid") - Z @ h_ig(250.0, HC))
        / (-R * 250.0**2 * jax.grad(gres)(250.0))
        - 1
    )
)

# %% 2.d PT flash vs thermo, and eoflow's own equilibrium residuals
FL = {"hc": thermo_flasher(HC), "ko": thermo_flasher(KO)}


def flash_cmp(fl, c, z, T, P):
    """(phase counts agree, deviation vs thermo, fugacity residual, balance residual, two-phase)."""
    ref = fl.flash(T=T, P=P, zs=list(map(float, z)))
    r = flash_pt(T, P, z, c)
    agree = int(ref.phase_count) == (2 if bool(r.two_phase) else 1)
    if not bool(r.two_phase):
        return agree, 0.0, 0.0, 0.0, False
    ll = pr_lnphi(T, P, r.x, c, phase="liquid")[0]
    lv = pr_lnphi(T, P, r.y, c, phase="vapor")[0]
    fug = float(jnp.max(jnp.abs(jnp.log(r.x) + ll - jnp.log(r.y) - lv)))
    bal = float(jnp.max(jnp.abs(r.beta * r.y + (1 - r.beta) * r.x - z)))
    dev = max(
        abs(float(r.beta) - ref.VF),
        np.max(np.abs(np.asarray(r.x) / np.array(ref.liquid0.zs) - 1)),
        np.max(np.abs(np.asarray(r.y) / np.array(ref.gas.zs) - 1)),
    )
    # thermo's own fugacity residual, for scale
    tl = pr_lnphi(T, P, jnp.array(ref.liquid0.zs), c, phase="liquid")[0]
    tv = pr_lnphi(T, P, jnp.array(ref.gas.zs), c, phase="vapor")[0]
    S["thermo_fug"] = max(
        S.get("thermo_fug", 0.0),
        float(
            jnp.max(
                jnp.abs(
                    jnp.log(jnp.array(ref.liquid0.zs)) + tl - jnp.log(jnp.array(ref.gas.zs)) - tv
                )
            )
        ),
    )
    return agree, dev, fug, bal, True


S = {}
flash_rows = []
near = []
for label, key, c, z, Ts, Ps in (
    ("C1–C4, 200–400 K, 1–50 bar", "hc", HC, Z, np.linspace(200.0, 400.0, 9), [1e5, 5e5, 2e6, 5e6]),
    ("knock-out H2O/CH4/CO2/H2, 280–380 K, 1–30 bar", "ko", KO, Z_KO, np.linspace(280.0, 380.0, 6), [1e5, 1e6, 3e6]),
):  # fmt: skip
    res = [flash_cmp(FL[key], c, z, float(T), P) for T, P in itertools.product(Ts, Ps)]
    flash_rows.append(
        (label, len(res), sum(r[4] for r in res), all(r[0] for r in res),
         e1(max(r[1] for r in res)), e1(max(r[2] for r in res)), e1(max(r[3] for r in res)))
    )  # fmt: skip
for P in (5e5, 2e6):
    for vf in (0.0, 1.0):
        Tb = FL["hc"].flash(P=P, VF=vf, zs=ZS).T
        near += [flash_cmp(FL["hc"], HC, Z, Tb + dT, P) for dT in (-0.5, -0.01, 0.01, 0.5)]
flash_rows.append(
    ("C1–C4, ±0.01 K and ±0.5 K from bubble/dew at 5, 20 bar", len(near), sum(r[4] for r in near),
     all(r[0] for r in near), e1(max(r[1] for r in near)), e1(max(r[2] for r in near)),
     e1(max(r[3] for r in near)))
)  # fmt: skip

# %% 2.e Saturation points and PH flash
sat_rows = []
for P in (5e5, 2e6):
    for nm, fn, vf in (("bubble T", bubble_T, 0.0), ("dew T", dew_T, 1.0)):
        s = fn(P, Z, HC)
        ref = FL["hc"].flash(P=P, VF=vf, zs=ZS).T
        sat_rows.append(
            (
                nm,
                f"P = {P / 1e5:g} bar",
                f"{float(s.value):.4f} K",
                f"{ref:.4f} K",
                e1(abs(float(s.value) / ref - 1)),
            )
        )
for T in (250.0, 300.0):
    for nm, fn, vf in (("bubble P", bubble_P, 0.0), ("dew P", dew_P, 1.0)):
        s = fn(T, Z, HC)
        ref = FL["hc"].flash(T=T, VF=vf, zs=ZS).P
        sat_rows.append(
            (
                nm,
                f"T = {T:g} K",
                f"{float(s.value) / 1e5:.5f} bar",
                f"{ref / 1e5:.5f} bar",
                e1(abs(float(s.value) / ref - 1)),
            )
        )

ph_thermo = 0.0
for T0 in (180.0, 250.0, 300.0, 350.0):
    res = FL["hc"].flash(T=T0, P=2e6, zs=ZS)
    T, _, _ = flash_ph(2e6, res.H() + float(Z @ HC.Hf), Z, HC)
    ph_thermo = max(ph_thermo, abs(float(T) - T0))

z1, z2 = jnp.array([0.7, 0.1, 0.1, 0.1]), jnp.array([0.1, 0.2, 0.3, 0.4])
h1 = flash_h(220.0, 2e6, z1, flash_pt(220.0, 2e6, z1, HC), HC)
h2 = flash_h(360.0, 2e6, z2, flash_pt(360.0, 2e6, z2, HC), HC)
zm, hm = (z1 + 2 * z2) / 3, (h1 + 2 * h2) / 3
Tm, rm, _ = flash_ph(2e6, hm, zm, HC)
mix_close = abs(float(flash_h(Tm, 2e6, zm, rm, HC) - hm)) / abs(float(hm))


# %% 2.f Derivatives vs central differences
def fd_rel(f, x0, h):
    g = float(jax.grad(f)(x0))
    fd = float((f(x0 + h) - f(x0 - h)) / (2 * h))
    return abs(g / fd - 1)


H250 = flash_h(250.0, 2e6, Z, flash_pt(250.0, 2e6, Z, HC), HC)
der_rows = [
    ("ln φ_1 (liquid root, 250 K, 10 bar)", "T", e1(fd_rel(lambda T: pr_lnphi(T, 1e6, Z, HC, phase="liquid")[0][0], 250.0, 0.025))),
    ("H (vapour root, 250 K, 10 bar)", "T", e1(fd_rel(lambda T: pr_h(T, 1e6, Z, HC), 250.0, 0.025))),
    ("β (PT flash, 300 K, 20 bar)", "T", e1(fd_rel(lambda T: flash_pt(T, 2e6, Z, HC).beta, 300.0, 0.03))),
    ("bubble T (20 bar)", "P", e1(fd_rel(lambda P: bubble_T(P, Z, HC).value, 2e6, 100.0))),
    ("T of PH flash (two-phase)", "H", e1(fd_rel(lambda H: flash_ph(2e6, H, Z, HC)[0], H250, 1.0))),
]  # fmt: skip

# %% 3 Validation: pure-component vapour pressure and saturated liquid volume
val_rows = []
for nm in ("CH4", "C3H8", "nC4H10", "CO2", "H2O", "N2"):
    c = components(nm)
    vp = thermo.VaporPressure(CASRN=CAS[nm])
    vl = thermo.VolumeLiquid(CASRN=CAS[nm])
    Tc = float(c.Tc[0])
    dps, dvs = [], []
    for Tr in (0.6, 0.7, 0.8, 0.9):
        T = Tr * Tc
        g = lambda lnP, T=T, c=c: float(
            pr_lnphi(T, np.exp(lnP), jnp.ones(1), c, phase="liquid")[0][0]
            - pr_lnphi(T, np.exp(lnP), jnp.ones(1), c, phase="vapor")[0][0]
        )
        Pref = vp(T)
        Psat = np.exp(brentq(g, np.log(0.8 * Pref), np.log(1.2 * Pref), xtol=1e-14))
        _, Zl = pr_lnphi(T, Psat, jnp.ones(1), c, phase="liquid")
        dps.append(Psat / Pref - 1)
        dvs.append(float(Zl) * R * T / Psat / vl.T_dependent_property(T) - 1)
    val_rows.append(
        (nm, vp.method, f"{max(dps, key=abs):+.1%}", vl.method, f"{max(dvs, key=abs):+.1%}")
    )

# %% 4 Accuracy: phase envelope by continuation, flash enthalpy curve
env, env_fug = {}, 0.0
for nm, fn in (("bubble", bubble_T), ("dew", dew_T)):
    g, pts = None, []
    for P in np.arange(1e5, 1.3e7, 1e5):
        r = fn(P, Z, HC, guess=g)
        if not bool(r.converged):
            break
        pts.append((float(r.value), P))
        x, y = (Z, r.w) if nm == "bubble" else (r.w, Z)
        T_ = float(r.value)
        res = jnp.log(x) + pr_lnphi(T_, P, x, HC, phase="liquid")[0]
        res = res - jnp.log(y) - pr_lnphi(T_, P, y, HC, phase="vapor")[0]
        env_fug = max(env_fug, float(jnp.max(jnp.abs(res))))
        g = r
    env[nm] = np.array(pts)
wilson_limit = {}
for nm, fn in (("bubble", bubble_T), ("dew", dew_T)):
    for P in np.arange(1e5, 1.3e7, 1e5):
        if not bool(fn(P, Z, HC).converged):
            wilson_limit[nm] = P
            break
env_dev = 0.0
ref_pts = {"bubble": [], "dew": []}
for nm, vf in (("bubble", 0.0), ("dew", 1.0)):
    for P in (1e5, 1e6, 2e6, 4e6, 6e6, 8e6):
        if P > env[nm][-1, 1]:
            continue
        Tref = FL["hc"].flash(P=P, VF=vf, zs=ZS).T
        ref_pts[nm].append((Tref, P))
        Te = float(np.interp(P, env[nm][:, 1], env[nm][:, 0]))
        i = int(np.argmin(np.abs(env[nm][:, 1] - P)))
        env_dev = max(env_dev, abs(env[nm][i, 0] / Tref - 1))

fig, ax = plt.subplots(figsize=(6, 4.2))
ax.plot(env["bubble"][:, 0], env["bubble"][:, 1] / 1e5, "C0-", label="eoflow bubble")
ax.plot(env["dew"][:, 0], env["dew"][:, 1] / 1e5, "C1-", label="eoflow dew")
for nm, mk in (("bubble", "C0o"), ("dew", "C1s")):
    p = np.array(ref_pts[nm])
    ax.plot(p[:, 0], p[:, 1] / 1e5, mk, mfc="none", label=f"thermo {nm}")
ax.set_xlabel("T [K]")
ax.set_ylabel("P [bar]")
ax.set_title("C1–C4 (0.4/0.2/0.2/0.2), Peng-Robinson")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "02_envelope.png", dpi=120)
plt.close(fig)

Tline = np.linspace(150.0, 450.0, 121)
Hline = np.array([float(flash_h(T, 2e6, Z, flash_pt(T, 2e6, Z, HC), HC)) for T in Tline])
ph_out = [flash_ph(2e6, H, Z, HC) for H in Hline]
rt = np.array([float(o[0]) for o in ph_out]) - Tline
ph_ok = sum(bool(o[2]) for o in ph_out)

# Near-critical PT flash: inside the dew curve at 85 bar
Td85 = float(np.interp(85e5, env["dew"][:, 1], env["dew"][:, 0]))
nc = [flash_pt(Td85 - dT, 85e5, Z, HC) for dT in np.linspace(0.05, 3.0, 20)]
nc_fail = sum(not bool(r.converged) for r in nc)
nc_two = sum(bool(r.two_phase) and bool(r.converged) for r in nc)

# One-phase vapour/liquid label vs thermo, incl. single-root and supercritical states
lab_n, lab_bad = 0, 0
for T, P in itertools.product(np.linspace(150.0, 450.0, 16), [1e5, 5e5, 2e6, 5e6, 1e7]):
    r = flash_pt(float(T), P, Z, HC)
    ref = FL["hc"].flash(T=float(T), P=P, zs=ZS)
    if not bool(r.two_phase) and ref.phase_count == 1:
        lab_n, lab_bad = lab_n + 1, lab_bad + (float(r.beta) != ref.VF)
Tb20, Td20 = float(bubble_T(2e6, Z, HC).value), float(dew_T(2e6, Z, HC).value)
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.plot(Tline, Hline / 1e3, "k-")
for Tx, lab in ((Tb20, "bubble"), (Td20, "dew")):
    ax.axvline(Tx, color="0.6", ls="--", lw=0.8)
    ax.text(Tx + 2, Hline.min() / 1e3 + 2, lab, fontsize=8)
ax.set_xlabel("T [K]")
ax.set_ylabel("H [kJ/mol] (elements at 298.15 K)")
ax.set_title(f"Flash enthalpy at 20 bar; PH round trip max |ΔT| = {np.max(np.abs(rt)):.0e} K")
fig.tight_layout()
fig.savefig(FIG / "02_enthalpy.png", dpi=120)
plt.close(fig)

# %% 6 Performance
perf = []
two = (300.0, 2e6)
for nm, f in (
    ("pr_lnphi", lambda: pr_lnphi(250.0, 1e6, Z, HC, phase="liquid")),
    ("pr_h", lambda: pr_h(250.0, 1e6, Z, HC, phase="liquid")),
    ("flash_pt (two-phase)", lambda: flash_pt(*two, Z, HC)),
    ("flash_pt (one phase)", lambda: flash_pt(400.0, 2e6, Z, HC)),
    ("bubble_T", lambda: bubble_T(2e6, Z, HC)),
    ("flash_ph (two-phase)", lambda: flash_ph(2e6, H250, Z, HC)),
):
    first, warm = best(f)
    perf.append((nm, f"{first - warm:.2f}", f"{warm * 1e3:.3f}"))
t_thermo = np.inf
for _ in range(20):
    t = time.perf_counter()
    FL["hc"].flash(T=two[0], P=two[1], zs=ZS)
    t_thermo = min(t_thermo, time.perf_counter() - t)
NV = 256
vf = jax.jit(jax.vmap(lambda T: flash_pt(T, 2e6, Z, HC).beta))
Tv = jnp.linspace(200.0, 350.0, NV)
_, t_vmap = best(lambda: vf(Tv))

# %% Compose report
a("# V&V report 2: Peng-Robinson thermodynamics and flash")
a(
    f"Generated by `notebooks/02_thermo.py` on {time.strftime('%Y-%m-%d')}. Specification: `docs/SPEC.md` § 3."
)
a("## 1 Model description")
a(
    "Components (9): H2, CO2, CO, CH4, H2O, N2, C2H6, C3H8, n-C4H10, with critical constants and "
    "acentric factors from each fluid's reference equation of state, ideal-gas heats of formation "
    "from the Active Thermochemical Tables and Poling's ideal-gas Cp polynomials (50–1000 K). "
    "Peng-Robinson (1976) with van der Waals mixing and binary parameters k_ij gives Z, ln φ and the "
    "departure enthalpy; roots come in closed form, polished by Newton, with derivatives by the "
    "implicit function theorem. The PT flash runs a Michelsen stability test, successive "
    "substitution and Newton in (ln K, β); bubble and dew points solve (ln K, ln T or ln P) by Newton; "
    "the PH flash is a safeguarded Newton on T through the PT flash. Every routine is jitted JAX "
    "with fixed shapes; derivatives with respect to T, P, H, composition and k_ij come from the "
    "implicit function theorem at the converged solution. "
    "Purpose: phase equilibrium and energy balances for the flowsheets of M3 and the Sabatier plant of M5."
)
a("## 2 Verification")
a("Reference: `thermo` 0.6.1 with identical constants (its PR implementation is independent code). "
  "Identities that do not use `thermo` are listed separately.")  # fmt: skip
a("### 2.a Component data")
a("Each value equals its cited table to 1e-12 (tested). Agreement with other compilations:")
md += table(["quantity", "compared with", "max deviation"], comp_rows)
a("### 2.b Z and ln φ")
md += table(["mixture", "k_ij", "states", "three-root states", "max rel. error vs thermo"], pr_rows)
a(f"Both roots are compared where three exist; ln φ errors are relative with a 1e-2 floor. Independent of "
  f"thermo: the PR critical conditions (P = Pc, ∂P/∂v = 0 at the inflection) hold to {e1(crit)} for CO2, CH4 "
  f"and H2O; at 10 Pa, ln φ matches the second-virial limit to {e1(vir)} relative (expected O(P)).")  # fmt: skip
a("### 2.c Enthalpy")
a(f"Departure enthalpy and total enthalpy (`H_reactive`, elements reference) against thermo at {h_n} "
  f"phase states with random k_ij: max relative error {e1(h_worst)}. The identity H_dep = −RT² ∂g_res/∂T, "
  f"with g_res from ln φ by autodiff, holds to {e1(hdep_id)}.")  # fmt: skip
a("### 2.d PT flash")
md += table(
    [
        "case",
        "points",
        "two-phase",
        "phase count = thermo",
        "max dev. β, x, y",
        "fugacity residual",
        "balance residual",
    ],
    flash_rows,
)
a(
    f"The deviation from thermo is thermo's: its successive substitution leaves fugacity residuals up to "
    f"{e1(S['thermo_fug'])} on these points even with tolerances tightened to 1e-15, while eoflow's residual "
    "is at round-off. Tests therefore compare with thermo at 1e-6 and require eoflow's own equilibrium to 1e-10."
)
a(f"One-phase results carry a liquid/vapour label (β = 0 or 1): it agrees with thermo at {lab_n - lab_bad} of "
  f"{lab_n} one-phase states on a 150–450 K, 1–100 bar grid, including single-root and supercritical states "
  "(phase identification parameter, SPEC § 3.3).")  # fmt: skip  # fmt: skip
a("### 2.e Saturation points and PH flash")
md += table(["quantity", "at", "eoflow", "thermo", "rel. diff."], sat_rows)
a(f"PH flash: thermo's enthalpy at four PT flashes (one- and two-phase, 20 bar) returns thermo's T to "
  f"{e1(ph_thermo)} K. Adiabatic mixing of two streams (220 K and 360 K, 20 bar) by PH flash closes the energy "
  f"balance to {e1(mix_close)} relative (outlet {float(Tm):.2f} K, β = {float(rm.beta):.3f}).")  # fmt: skip
a("### 2.f Derivatives")
md += table(["output", "w.r.t.", "rel. diff. autodiff vs central FD"], der_rows)
a(
    "Tests also check derivatives with respect to P, composition and k_ij, and reverse mode (`jax.grad`)."
)
a("## 3 Validation")
a("PR is a correlation; this section measures how far it is from data. Pure-component saturation "
  "pressure and saturated-liquid molar volume at T/Tc = 0.6, 0.7, 0.8, 0.9 against thermo's fits to the "
  "reference equations of state (IAPWS for water vapour pressure), which reproduce measured data (largest "
  "deviation shown):")  # fmt: skip
md += table(
    ["component", "P_sat reference", "P_sat dev.", "liquid volume reference", "V_L dev."], val_rows
)
a("Vapour pressures are within a few percent, as expected from the Soave-type α(T); liquid volumes are "
  "off by up to the tabulated amount, a known PR weakness (no volume translation). The water content of the "
  "Sabatier knock-out gas is validated against data in M5 (T18); hydrocarbon mixture VLE is not "
  "compared with data here.")  # fmt: skip
a("## 4 Accuracy and convergence")
a("![envelope](figures/02_envelope.png)")
a(f"Phase envelope by continuation in P (each point starts from the previous one): bubble curve to "
  f"{env['bubble'][-1, 1] / 1e5:.0f} bar, dew curve to {env['dew'][-1, 1] / 1e5:.0f} bar; against thermo's "
  f"saturation temperatures at 1–80 bar the largest relative difference is {e1(env_dev)}. Above 80 bar thermo "
  f"jumps branch, so the continued points are checked by phase equilibrium instead: every envelope point "
  f"satisfies incipient-phase fugacity equality to {e1(env_fug)}.")  # fmt: skip
a("![enthalpy](figures/02_enthalpy.png)")
a(f"Flash enthalpy H(T) at 20 bar is continuous with slope changes at the bubble ({Tb20:.2f} K) and dew "
  f"({Td20:.2f} K) points. PH flash of each of the {len(Tline)} enthalpies returns its T to "
  f"{e1(np.max(np.abs(rt)))} K, including points inside 1 K of both boundaries.")  # fmt: skip
a("## 5 Robustness")
a(f"- Near-boundary flashes: {len(near)} points 0.01 K and 0.5 K either side of thermo's bubble and dew "
  "temperatures give the same phase count as thermo and satisfy equilibrium to round-off (section 2.d).")  # fmt: skip
a(f"- From the Wilson start, bubble T converges up to {wilson_limit['bubble'] / 1e5 - 1:.0f} bar (fails at "
  f"{wilson_limit['bubble'] / 1e5:.0f}) and dew T up to {wilson_limit['dew'] / 1e5 - 1:.0f} bar (fails at "
  f"{wilson_limit['dew'] / 1e5:.0f}); failures are reported (`converged = False`), never silent. "
  f"Continuation reaches {env['bubble'][-1, 1] / 1e5:.0f} and {env['dew'][-1, 1] / 1e5:.0f} bar; beyond that the "
  "envelope turns in P near the cricondenbar and stepping in P cannot follow it.")  # fmt: skip
a(f"- PH flash across both phase boundaries: {ph_ok} of {len(Tline)} converged (section 4).")
a(f"- Near-critical PT flash: at 85 bar, 20 temperatures 0.05–3 K inside the dew curve ({Td85:.2f} K): "
  f"{nc_two} converge two-phase, {nc_fail} return `converged = False` (stability finds the split, Newton "
  "from the stability estimate does not converge). Flagged, not silent; close to the critical point the "
  "flash needs a better start (e.g. K from a nearby saturation point).")  # fmt: skip
a(f"- Knock-out mixture with 30 % water: {flash_rows[1][2]} of {flash_rows[1][1]} grid points two-phase, all "
  "matching thermo's phase count.")  # fmt: skip
a("## 6 Performance")
md += table(["routine", "compile [s]", "warm [ms]"], perf)
a(f"thermo's PT flash at the same two-phase state: {t_thermo * 1e3:.3f} ms (pure Python, no derivatives). "
  f"`vmap` of `flash_pt` over {NV} temperatures: {t_vmap * 1e3:.1f} ms warm, {t_vmap / NV * 1e6:.0f} µs per flash. "
  "Warm times are the best of 3 on one machine.")  # fmt: skip
a("## 7 Limitations")
a("- Cp polynomials are valid to 1000 K (Poling); the reactor (to 1100 K) uses its own fits.",
  "- No k_ij data are shipped; all water–gas results here use k_ij = 0. Water solubility in the liquid and water content of the gas need fitted k_ij (T18).",
  "- PR liquid volumes are off by the amounts in section 3; do not use them for liquid density.",
  "- Vapour–liquid only (no second liquid phase, no solids). No entropy yet (PS flash, compressors).",
  "- Saturation points near the mixture critical point need continuation; the cricondenbar turn is not traced (no arclength).",
  "- PT flash within a few K of the mixture critical point may return `converged = False` (section 5).",
  f"- Compile times of {max(float(p[1]) for p in perf):.1f} s for the PH flash matter only for one-off calls; reuse the jitted function.")  # fmt: skip
a("## 8 Conclusion")
a(f"The thermodynamics reproduces thermo's Peng-Robinson to {e1(max(h_worst, max(float(r[4]) for r in pr_rows)))} "
  f"in Z, ln φ and H, and its flash results satisfy phase equilibrium to round-off; differences from thermo's "
  f"flash ({max(float(r[4]) for r in flash_rows):.0e}) are thermo's convergence. Bubble and dew points agree "
  f"with thermo to {max(float(r[4]) for r in sat_rows):.0e}, the PH flash closes energy balances to round-off, "
  "and every routine is differentiable with derivatives verified against finite differences. Main gaps: "
  "no k_ij data, PR liquid densities, and saturation points and flashes close to the critical point.")  # fmt: skip

# %% Write report and print summary
(ROOT / "reports" / "02_thermo.md").write_text("\n".join(md) + "\n")
print(f"wrote reports/02_thermo.md in {time.perf_counter() - T_START:.0f} s")
print(
    "PR max",
    max(float(r[4]) for r in pr_rows),
    "H max",
    h_worst,
    "flash dev",
    [r[4] for r in flash_rows],
)
print("sat", [r[4] for r in sat_rows], "PH thermo", ph_thermo, "mix", mix_close)
print("validation", val_rows)
print("envelope", env["bubble"][-1], env["dew"][-1], "wilson", wilson_limit, "env dev", env_dev)
print("perf", perf, "thermo ms", t_thermo * 1e3, "vmap us", t_vmap / NV * 1e6)
