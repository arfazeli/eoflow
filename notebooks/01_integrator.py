# %% [markdown]
# # V&V report 1: stiff DAE integrator (M1)
#
# Writes `reports/01_integrator.md` and `reports/figures/01_*.png`. Every number in the report is
# computed here and formatted at write time. Run: `uv run python notebooks/01_integrator.py`.

# %% Setup
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import casadi as ca
import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks import work_precision as wp
from benchmarks.testset import PROBLEMS
from eoflow.bdf import bdf
from eoflow.newton import consistent_init, newton
from tests.test_bdf import Y0 as Y0_LIN
from tests.test_bdf import (
    Y_EXACT,
    linear,
    metric,
    sqrt_decay,
)
from tests.test_bdf import A as A_LIN
from tests.test_bdf_sens import E_S, ca_akzo, ca_rober, ca_vdpol, idas_sens
from tests.test_newton import atan, broyden, broyden_root, sqrt_eq

T_START = time.perf_counter()
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
NAMES = wp.NAMES
md = []  # report sections, in order
S = {}  # headline numbers for the printed summary


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def e2(x):
    return f"{x:.2e}"


def f2(x):
    return "fail" if x is None or not np.isfinite(x) else f"{x:.2f}"


def slope(x, y):
    return float(np.polyfit(x, y, 1)[0])


# %% Work-precision sweep (also gives compile times); first so that compile time is measured here
rows_wp, compile_t = wp.collect()
wp.plot(rows_wp, NAMES, FIG / "01_work_precision.png")
RTOLS = wp.RTOLS
scd_slope = {}
for n in NAMES:
    sc = [r[3] for r in rows_wp if r[0] == n and r[1] == "eoflow"]
    scd_slope[n] = slope(-np.log10(RTOLS), sc)
fails = {
    sv: (sum(np.isnan(r[3]) for r in rows_wp if r[1] == sv), sum(r[1] == sv for r in rows_wp))
    for sv in wp.SOLVERS
}

# %% Bari references at rtol 1e-6 and 1e-8
bari = {}  # (name, rtol) -> dict(solver -> (E, steps, wall, y))
for n in NAMES:
    pb = PROBLEMS[n]
    for rtol in (1e-6, 1e-8):
        atol = wp.atol_for(n, rtol)
        res = {}
        y, ns, wall, _ = wp.run_eoflow(pb, rtol, atol)
        res["eoflow"] = (y, ns, wall)
        res["scipy"] = wp.run_scipy(pb, rtol, atol, "BDF")
        res["idas"] = wp.run_idas(pb, rtol, atol, ca)
        bari[(n, rtol)] = {
            k: (None if v[0] is None else metric(v[0], pb.y_ref, rtol, atol), v[1], v[2])
            for k, v in res.items()
        }
# eoflow steps/rejections on akzo (sqrt(y2) NaN rejections)
r_akzo = bdf(
    PROBLEMS["akzo"].rhs,
    0.0,
    PROBLEMS["akzo"].y0,
    180.0,
    PROBLEMS["akzo"].p,
    n_diff=5,
    rtol=1e-8,
    atol=1e-8,
)
akzo_rej = int(r_akzo.n_rejected)

# %% Stiff linear system vs expm
lin = []
for rtol in (1e-6, 1e-9):
    r = bdf(linear, 0.0, Y0_LIN, 1.0, jnp.asarray(A_LIN), rtol=rtol, atol=rtol)
    lin.append((rtol, metric(r.y, Y_EXACT, rtol, rtol), int(r.n_steps), bool(r.success)))
eig = np.linalg.eigvalsh(A_LIN)

# %% Newton: order, reuse, damping
x_star = broyden_root()
errs = []
for k in range(1, 10):
    u, info = newton(broyden, -3.0 * jnp.ones(10), max_iter=k, reuse_jac=False)
    errs.append(float(np.max(np.abs(np.asarray(u) - x_star))))
e3 = [x for x in errs if x > 1e-13][-3:]
newton_order = float(np.log(e3[2] / e3[1]) / np.log(e3[1] / e3[0]))
u_r, info_r = newton(broyden, -3.0 * jnp.ones(10), reuse_jac=True)
u_n, info_n = newton(broyden, -3.0 * jnp.ones(10), reuse_jac=False)
reuse_err = float(np.max(np.abs(np.asarray(u_r) - x_star)))
u_a, info_a = newton(atan, jnp.array([2.0]))
_, info_au = newton(atan, jnp.array([2.0]), lam_min=1.0)
u_s, info_s = newton(sqrt_eq, jnp.array([4.0]))
sqrt_err = float(abs(u_s[0] - 0.01) / 0.01)

# %% Sensitivities
rtol = 1e-8
sens = {}
# linear closed form
fl = lambda t, y, p: -p[0] * y
p0l, tfl, atl = jnp.array([3.0]), 2.0, 1e-12
Sp = jax.jacfwd(lambda p: bdf(fl, 0.0, jnp.ones(1), tfl, p, rtol=rtol, atol=atl).y)(p0l)
Sy = jax.jacfwd(lambda y0: bdf(fl, 0.0, y0, tfl, p0l, rtol=rtol, atol=atl).y)(jnp.ones(1))
lin_ep = float(Sp[0, 0] / (-tfl * np.exp(-3 * tfl)) - 1)
lin_ey = float(Sy[0, 0] / np.exp(-3 * tfl) - 1)
yl = bdf(fl, 0.0, jnp.ones(1), tfl, p0l, rtol=rtol, atol=atl).y
lin_bit = float(abs(Sy[0, 0] - yl[0]))  # dy/dy0 equals y(tf) for a linear problem

# rober vs FD and IDAS
pb = PROBLEMS["rober"]
tf = 40.0


def rober_y(p, rt, at):
    return np.asarray(bdf(pb.rhs, 0.0, pb.y0, tf, p, rtol=rt, atol=at).y)


S_rober = np.asarray(
    jax.jacfwd(lambda p: bdf(pb.rhs, 0.0, pb.y0, tf, p, rtol=rtol, atol=1e-12).y)(pb.p)
)
p0 = np.asarray(pb.p)
cols = []
for i in range(3):
    dp = np.zeros(3)
    dp[i] = 1e-4 * p0[i]
    cols.append((rober_y(p0 + dp, 1e-12, 1e-16) - rober_y(p0 - dp, 1e-12, 1e-16)) / (2 * dp[i]))
S_fd = np.stack(cols, 1)
_, S_idas = idas_sens(ca_rober, np.asarray(pb.y0), p0, tf, 1e-10, 1e-14)
sens["rober"] = (E_S(S_rober, S_fd, rtol), E_S(S_rober, S_idas, rtol))

# akzo (DAE, 9 parameters)
pa = PROBLEMS["akzo"]
x0a = np.asarray(pa.y0[:5])


def akzo_fn(p, rt):
    y0 = pa.y0.at[5].set(p[6] * pa.y0[0] * pa.y0[3])  # consistent y6(0) for every p
    return bdf(pa.rhs, 0.0, y0, 180.0, p, n_diff=5, rtol=rt, atol=rt)


def akzo_S(rt):
    return np.asarray(jax.jacfwd(lambda p: akzo_fn(p, rt).y)(pa.p))


def akzo_ref(rt):
    return idas_sens(
        ca_akzo, x0a, np.asarray(pa.p), 180.0, rt, rt, lambda P: P[6] * x0a[0] * x0a[3]
    )[1]


S_akzo = akzo_S(rtol)
sens["akzo"] = (None, E_S(S_akzo, akzo_ref(1e-10), rtol))
ya, Ks = np.asarray(akzo_fn(pa.p, rtol).y), float(pa.p[6])
dg = Ks * (S_akzo[0] * ya[3] + ya[0] * S_akzo[3])
dg[6] += ya[0] * ya[3]
akzo_tangent = float(np.max(np.abs(S_akzo[5] - dg)) / np.max(np.abs(S_akzo[5])))

# vdpol mu = 10
pv = PROBLEMS["vdpol"]
mu = jnp.array([10.0])


def vdpol_S(rt):
    return np.asarray(jax.jacfwd(lambda p: bdf(pv.rhs, 0.0, pv.y0, 5.0, p, rtol=rt, atol=rt).y)(mu))


def vdpol_ref(rt):
    return idas_sens(ca_vdpol, np.asarray(pv.y0), np.asarray(mu), 5.0, rt, rt)[1]


sens["vdpol"] = (None, E_S(vdpol_S(rtol), vdpol_ref(1e-10), rtol))

# E_S trend with rtol, against IDAS at 1e-12 (tighter than the 1e-10 used above)
trend_rtols = (1e-6, 1e-8, 1e-10)
ref_v, ref_a = vdpol_ref(1e-12), akzo_ref(1e-12)
trend = {
    "vdpol": [E_S(vdpol_S(rt), ref_v, rt) for rt in trend_rtols],
    "akzo": [E_S(akzo_S(rt), ref_a, rt) for rt in trend_rtols],
}

# %% Order slopes (stiff linear problem, error vs rtol for max_order 1..5)
ord_rtols = 10.0 ** -np.arange(5, 10)
ord_err, ord_slope, ord_steps = {}, {}, {}
for k in range(1, 6):
    e = []
    for rt in ord_rtols:
        r = bdf(linear, 0.0, Y0_LIN, 1.0, jnp.asarray(A_LIN), rtol=rt, atol=rt, max_order=k)
        e.append(float(np.max(np.abs(np.asarray(r.y) - Y_EXACT) / np.abs(Y_EXACT))))
    ord_err[k] = e
    ord_slope[k] = slope(np.log(ord_rtols), np.log(e))
    ord_steps[k] = int(r.n_steps)  # at the tightest rtol

fig, ax = plt.subplots(figsize=(5.5, 4.2))
for k in range(1, 6):
    (ln,) = ax.loglog(ord_rtols, ord_err[k], "o-", ms=4, label=f"max_order {k}")
    th = k / (k + 1)
    ax.loglog(ord_rtols, ord_err[k][0] * (ord_rtols / ord_rtols[0]) ** th, "--", c=ln.get_color(),
              lw=0.8)  # fmt: skip
ax.plot([], [], "k--", lw=0.8, label="theory slope k/(k+1)")
ax.set_xlabel("rtol (= atol) [-]")
ax.set_ylabel("max relative error of y(tf) [-]")
ax.set_title("Stiff linear system, error vs tolerance")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "01_order_slopes.png", dpi=120)
plt.close(fig)

# %% Tolerance proportionality (hires)
ph = PROBLEMS["hires"]
tp_rtols = 10.0 ** -np.arange(4, 11)
tp_err = []
for rt in tp_rtols:
    r = bdf(ph.rhs, ph.t0, ph.y0, ph.tf, ph.p, rtol=rt, atol=rt)
    tp_err.append(float(np.max(np.abs(np.asarray(r.y) - np.asarray(ph.y_ref)) / ph.y_ref)))
tp_slope = slope(np.log(tp_rtols), np.log(tp_err))

# %% Robustness
pa_bad = pa.y0.at[5].set(0.0)
y0c, info_c = consistent_init(pa.rhs, pa.t0, pa_bad, pa.p, pa.n_diff)
ra = bdf(pa.rhs, 0.0, y0c, 180.0, pa.p, n_diff=5, rtol=1e-6, atol=1e-6)
E_bad = metric(ra.y, pa.y_ref, 1e-6, 1e-6)
y6_init = float(y0c[5])
y6_true = float(pa.y0[5])
# tf = 1 is where y reaches 0: steps near the end predict y < 0, where f and J are NaN.
rs = bdf(sqrt_decay, 0.0, jnp.array([1.0]), 1.0, jnp.zeros(0), rtol=1e-6)
sqrt_abs = float(abs(rs.y[0]))
pr = PROBLEMS["rober"]
MAXS = 20
rf = bdf(pr.rhs, pr.t0, pr.y0, pr.tf, pr.p, rtol=1e-6, atol=1e-10, max_steps=MAXS)

# %% Performance
rows_perf = []
for n in NAMES:
    ne, ni, ns = (bari[(n, 1e-8)][k] for k in ("eoflow", "idas", "scipy"))
    rows_perf.append((n, compile_t[n][0], ne[2], ni[2], ns[2]))
ph1 = PROBLEMS["hires"]
kw = {"rtol": 1e-6, "atol": 1e-6}
primal = jax.jit(lambda y0: bdf(ph1.rhs, ph1.t0, y0, ph1.tf, ph1.p, **kw).y)
sensf = jax.jit(jax.jacfwd(primal))


def best(f, x, n=3):
    out = []
    for _ in range(n):
        t = time.perf_counter()
        f(x).block_until_ready()
        out.append(time.perf_counter() - t)
    return min(out)


y0b = ph1.y0.at[0].set(0.9)
sensf(ph1.y0).block_until_ready()
primal(ph1.y0).block_until_ready()
t_sens, t_primal = best(sensf, y0b), best(primal, y0b)
sens_cache = sensf._cache_size()

# %% Compose report
BARI_LBL = {"eoflow": "eoflow", "scipy": "SciPy BDF", "idas": "IDAS"}
a = md.append
a("# V&V report 1: stiff DAE integrator\n")
a("Generated by `notebooks/01_integrator.py`; every number below is computed by that script. "
  "Section numbers `§` refer to `docs/SPEC.md`.\n")  # fmt: skip

a("## 1 Model description\n")
a("- **Problem class (§ 2.1):** `M y' = rhs(t, y, p)`, `M = diag(1 x n_diff, 0 x rest)`: stiff ODEs "
  "and semi-explicit index-1 DAEs, `y` ordered differential first, algebraic last. Test set: "
  "Bari IVP release 2.4 (`rober`, `rober_dae`, `vdpol`, `hires`, `akzo`) with reference "
  "solutions at `tf`.")  # fmt: skip
a("- **Newton (§ 2.2):** Damped Newton on dense LU with backtracking (fresh Jacobian only) and "
  "Jacobian/LU reuse while the contraction stays below `theta_max`. Same weighted RMS norm as the "
  "integrator. Failure is a flag, never an exception; `consistent_init` solves `g = 0` for the "
  "algebraic states.")  # fmt: skip
a("- **BDF (§ 2.3):** Variable-step, variable-order BDF 1-5 in backward-difference form "
  "(Shampine-Reichelt), fixed-shape arrays and a traced order so one compiled `lax.while_loop` "
  "serves all orders. Simplified Newton corrector, `J = jacfwd(rhs)` kept across steps. "
  "Error-per-step control; endpoint only.")  # fmt: skip
a("- **DAE (§ 2.4):** Same loop with iteration matrix `M - cJ`, algebraic rows scaled by `1/c`, "
  "error control on all components, starting derivative from one `jvp` and a `g_z` solve. "
  "`y0` must be consistent.")  # fmt: skip
a("- **Sensitivities (§ 2.5):** `jax.jacfwd` through `bdf` with the step sequence frozen "
  "(`stop_gradient` on `h`, `J`, error norms and corrector norms): the exact derivative of the "
  "discrete map along the realized steps. Primal results are unchanged by this.\n")  # fmt: skip

a("## 2 Verification\n")
a("### 2.a Bari references\n")
a("E = max_i |y_i - ref_i| / (atol + rtol |ref_i|) at `tf` (atol = rtol x 1e-4 for the rober "
  "problems, else rtol); steps are accepted steps. SciPy BDF integrates the DAEs after "
  "closed-form elimination of the algebraic states, IDAS gets consistent initial derivatives "
  "(IDACalcIC fails on `rober_dae`). `fail` means the solver did not return a result.\n")  # fmt: skip
hdr = ["problem", "rtol", "E eoflow", "E SciPy BDF", "E IDAS", "steps eoflow", "steps SciPy",
       "steps IDAS"]  # fmt: skip
rws = []
for n in NAMES:
    for rt in (1e-6, 1e-8):
        b = bari[(n, rt)]
        rws.append((n, f"{rt:.0e}", f2(b["eoflow"][0]), f2(b["scipy"][0]), f2(b["idas"][0]),
                    b["eoflow"][1], b["scipy"][1] or "fail", b["idas"][1] or "fail"))  # fmt: skip
md += table(hdr, rws)
a(f"eoflow returned a result in {sum(b['eoflow'][0] is not None for b in bari.values())} of "
  f"{len(bari)} runs; maximum E {max(b['eoflow'][0] for b in bari.values()):.1f}. E well above 1 "
  "is expected: step control bounds the error per step, not the global error (section 7).\n")  # fmt: skip

a("### 2.b Stiff linear system vs `expm`\n")
a(f"`y' = A y` with `A = Q diag(λ) Q^T`, λ from {eig[0]:.1e} to {eig[-1]:.1e}, `tf = 1`, "
  "exact solution `expm(A) y0`.\n")  # fmt: skip
md += table(["rtol = atol", "E", "steps", "success"],
            [(f"{r[0]:.0e}", f2(r[1]), r[2], r[3]) for r in lin])  # fmt: skip

a("### 2.c Newton\n")
md += table(
    ["case", "n_iter", "n_jac", "converged", "check"],
    [
        ("Broyden n=10 from -3, pure Newton", int(info_n.n_iter), int(info_n.n_jac),
         bool(info_n.converged), (f"measured order {newton_order:.2f} (errors "
         f"{', '.join(f'{x:.0e}' for x in errs[:6])})")),
        ("same, with Jacobian reuse", int(info_r.n_iter), int(info_r.n_jac),
         bool(info_r.converged), f"max error vs SciPy hybr {reuse_err:.1e}"),
        ("arctan from 2, damped", int(info_a.n_iter), int(info_a.n_jac), bool(info_a.converged),
         f"|u| = {abs(float(u_a[0])):.1e}"),
        ("arctan from 2, no damping", int(info_au.n_iter), int(info_au.n_jac),
         bool(info_au.converged), "diverges as expected"),
        ("sqrt(x) - 0.1 from 4 (NaN first step)", int(info_s.n_iter), int(info_s.n_jac),
         bool(info_s.converged), f"relative error {sqrt_err:.1e}"),
    ],
)  # fmt: skip
a("Reference for the Broyden root: SciPy `root(method='hybr')`. Order from the last three "
  "errors above 1e-13.\n")  # fmt: skip

a("### 2.d Sensitivities\n")
a(f"E_S = max |S - S_ref| / (rtol max|S_ref| + rtol |S_ref|) at rtol {rtol:.0e}: dimensionless, "
  f"the error in multiples of the tolerance (E_S = {max(v[1] for v in sens.values()):.0f} at rtol "
  f"{rtol:.0e} is an error of about {max(v[1] for v in sens.values()) * rtol:.0e} of the largest "
  "sensitivity). IDAS references use rtol 1e-10 (rober, vdpol, akzo); FD is a central difference of `bdf` at "
  "rtol 1e-12 (same discretization, so IDAS is the independent reference). The section 7 "
  "trend uses IDAS at rtol 1e-12, hence slightly different values.\n")  # fmt: skip
md += table(
    ["problem", "parameters", "E_S vs FD", "E_S vs IDAS"],
    [("rober (tf=40)", 3, f2(sens["rober"][0]), f2(sens["rober"][1])),
     ("vdpol (mu=10, tf=5)", 1, "-", f2(sens["vdpol"][1])),
     ("akzo (DAE)", 9, "-", f2(sens["akzo"][1]))],
)  # fmt: skip
a(f"- Linear `y' = -p y`: relative error of dy/dp {lin_ep:.1e}, of dy/dy0 {lin_ey:.1e} against "
  f"the closed form; |dy/dy0 - y(tf)| = {lin_bit:.1e} (the tangent is the exact discrete "
  "derivative).")  # fmt: skip
a(f"- Akzo differentiated constraint `g_x S_x + g_z S_z + g_p = 0`: relative residual "
  f"{akzo_tangent:.1e}, independent of IDAS.")  # fmt: skip
a(f"- hires, jacfwd w.r.t. y0 ({ph1.y0.size} tangents): all finite, compiled once "
  f"(cache size {sens_cache}).\n")  # fmt: skip

a("## 3 Validation\n")
a("Not applicable to a numerical integrator. Physical validation comes with the Williams-Otto "
  "flowsheet (M3) and the Sabatier reactor (M5).\n")  # fmt: skip

a("## 4 Accuracy and convergence\n")
a("![work-precision](figures/01_work_precision.png)\n")
a("Accuracy scd = -log10 max_i |y_i - ref_i| / |ref_i| against warm wall time (best of "
  f"{wp.N_WARM}), rtol from {RTOLS[0]:.0e} to {RTOLS[-1]:.0e}. Fitted scd slope per decade of "
  "rtol:\n")  # fmt: skip
md += table(
    ["problem"] + NAMES,
    [["eoflow scd slope"] + [f"{scd_slope[n]:.2f}" for n in NAMES]],
)
a("Runs without a result (of total): " + ", ".join(
    f"{sv} {fails[sv][0]} of {fails[sv][1]}" for sv in wp.SOLVERS) + ".\n")  # fmt: skip
a(f"Tolerance proportionality (hires, rtol {tp_rtols[0]:.0e} to {tp_rtols[-1]:.0e}, atol = "
  f"rtol): fitted slope of log error against log rtol is {tp_slope:.2f}.\n")  # fmt: skip
a("![order slopes](figures/01_order_slopes.png)\n")
a(f"Global-error slopes on the stiff linear system for `max_order` 1 to 5 (rtol "
  f"{ord_rtols[0]:.0e} to {ord_rtols[-1]:.0e}), against the theory `k/(k+1)` for error-per-step "
  "control:\n")  # fmt: skip
md += table(
    ["max_order k", "measured slope", "theory k/(k+1)", f"steps at rtol {ord_rtols[-1]:.0e}"],
    [(k, f"{ord_slope[k]:.3f}", f"{k / (k + 1):.3f}", ord_steps[k]) for k in range(1, 6)],
)
a("Only k = 1 and 2 are asserted in the tests: for k >= 3 the order selector mixes lower orders "
  "into the run, so the fitted slope is a blend and not the slope of one order. Higher orders "
  "are checked through the step counts above (strictly decreasing) and the Bari comparisons.\n")  # fmt: skip

a("## 5 Robustness\n")
md += table(
    ["case", "result"],
    [
        ("akzo with y6(0) = 0, repaired by `consistent_init`",
         (f"y6 = {y6_init:.7f} (consistent value {y6_true:.7f}), E = {E_bad:.2f} at rtol 1e-6, "
          f"success {bool(ra.success)}")),
        ("NaN-producing steps, y' = -2 sqrt(y) to tf = 1 (closed form y(1) = 0), rtol 1e-6",
         (f"success {bool(rs.success)}, |y(1)| = {sqrt_abs:.1e}, "
          f"{int(rs.n_rejected)} rejected or halved steps"
          + ("; the step sequence never reached y < 0 here, see the akzo row and the Newton row"
             if int(rs.n_rejected) == 0 else ""))),
        ("akzo sqrt(y2) at rtol 1e-8", (f"{akzo_rej} rejected or halved steps of "
         f"{int(r_akzo.n_steps) + akzo_rej} attempts")),
        (f"rober with max_steps = {MAXS}", (f"success {bool(rf.success)}, reached t = "
         f"{float(rf.t):.2e} of {pr.tf:.0e}, no exception")),
        ("Newton on arctan from 2", (f"converged {bool(info_a.converged)} with damping, "
         f"{bool(info_au.converged)} without")),
    ],
)  # fmt: skip

a("## 6 Performance\n")
a("Compile time is the first-call time minus the warm time; rtol is traced, so one compilation "
  "serves every tolerance of a problem. Warm times are the best of "
  f"{wp.N_WARM} at rtol 1e-8, ratio columns are named numerator/denominator.\n")  # fmt: skip
md += table(
    ["problem", "compile [s]", "eoflow [ms]", "IDAS [ms]", "SciPy BDF [ms]", "eoflow/IDAS",
     "SciPy/eoflow"],
    [(n, f"{c:.2f}", f"{e * 1e3:.2f}", f"{i * 1e3:.2f}", f"{s * 1e3:.1f}", f"{e / i:.2f}",
      f"{s / e:.1f}") for n, c, e, i, s in rows_perf],
)  # fmt: skip
a(f"hires, jacfwd w.r.t. y0 ({ph1.y0.size} tangents) at rtol 1e-6: {t_sens * 1e3:.2f} ms against "
  f"{t_primal * 1e3:.2f} ms primal, ratio {t_sens / t_primal:.2f}.\n")  # fmt: skip

a("## 7 Limitations\n")
a("- Global error is error-per-step: it scales like rtol^(k/(k+1)), so E above 1 at the "
  f"requested tolerance is normal (largest E in section 2.a: "
  f"{max(b['eoflow'][0] for b in bari.values()):.1f}).")  # fmt: skip
a("- Order 3 to 5 slopes are noisy because order selection mixes orders; the table in section 4 "
  "shows the measured values and only k = 1, 2 are asserted.")  # fmt: skip
a("- Sensitivities are not part of step control, so E_S grows at tight rtol. Measured against "
  f"IDAS at 1e-12, rtol {', '.join(f'{x:.0e}' for x in trend_rtols)}: vdpol "
  f"{', '.join(f'{x:.0f}' for x in trend['vdpol'])}; akzo "
  f"{', '.join(f'{x:.0f}' for x in trend['akzo'])}.")  # fmt: skip
a("- Endpoint output only (no dense output); dense LU, so cost grows cubically with the "
  "number of states.")  # fmt: skip
a("- IDAS needed externally supplied consistent initial derivatives on `rober_dae` "
  "(IDACalcIC fails); the comparison is therefore not a test of IDAS initialization.")  # fmt: skip
a("- SciPy BDF fails on akzo in "
  f"{fails['scipy_BDF'][0]} of {fails['scipy_BDF'][1]} sweep runs (NaN Jacobian from "
  "sqrt(y2) < 0); eoflow rejects such steps. Timings are one machine, one run of the script, "
  "and include no parallelism. SciPy gets jitted JAX callbacks converted with `np.asarray` per "
  "call, so the SciPy ratio includes per-call dispatch overhead, not only the algorithm.")  # fmt: skip
a("- `consistent_init` recompiles `newton` on each call; fine for one-off initialization.\n")

a("## 8 Conclusion\n")
a(f"The integrator solves all five Bari problems at rtol 1e-6 and 1e-8 with maximum E "
  f"{max(b['eoflow'][0] for b in bari.values()):.1f} and step counts close to SciPy BDF and "
  "IDAS, handles index-1 DAEs, NaN steps and failure without exceptions, and differentiates "
  f"through the solve (E_S at most {max(v[1] for v in sens.values()):.0f} against IDAS). "
  f"Warm time at rtol 1e-8 is within {math.ceil(10 * max(r[2] / r[3] for r in rows_perf)) / 10}x of IDAS and "
  f"{math.floor(min(r[4] / r[2] for r in rows_perf))}x or more faster than SciPy BDF. "
  "The error is controlled per step, sensitivities are not error-controlled, and the "
  "dense linear algebra limits problem size.")  # fmt: skip

# %% Write report and print summary
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "01_integrator.md").write_text("\n".join(md) + "\n")
runtime = time.perf_counter() - T_START
print(f"report lines: {len(''.join(md).splitlines()) + len(md)}  runtime {runtime:.0f} s")
for n in NAMES:
    b8 = bari[(n, 1e-8)]
    print(f"{n:10s} E(1e-8) eoflow {f2(b8['eoflow'][0])}  scipy {f2(b8['scipy'][0])}  "
          f"idas {f2(b8['idas'][0])}  scd slope {scd_slope[n]:.2f}")  # fmt: skip
print(
    f"newton order {newton_order:.2f}; reuse n_iter/n_jac {int(info_r.n_iter)}/{int(info_r.n_jac)}"
)
print(
    f"order slopes {[round(ord_slope[k], 3) for k in range(1, 6)]}; hires tol slope {tp_slope:.2f}"
)
print(f"E_S vs IDAS: rober {sens['rober'][1]:.1f}, vdpol {sens['vdpol'][1]:.1f}, "
      f"akzo {sens['akzo'][1]:.1f}; akzo tangent {akzo_tangent:.1e}")  # fmt: skip
print(f"E_S trend (1e-6, 1e-8, 1e-10): vdpol {[round(x) for x in trend['vdpol']]}, "
      f"akzo {[round(x) for x in trend['akzo']]}")  # fmt: skip
print(f"jacfwd/primal hires {t_sens / t_primal:.2f}; akzo rejected {akzo_rej}")
