# %% [markdown]
# # V&V report 3: equation-oriented flowsheets (M3)
#
# Writes `reports/03_flowsheet.md` and `reports/figures/03_*.png`. Every number in the report is
# computed here. Run: `uv run python notebooks/03_flowsheet.py`.

# %% Setup
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks import williams_otto as wo
from eoflow.bdf import bdf
from eoflow.flowsheet import assemble, assemble_dynamic, solve_sequential, solve_steady, to_mermaid
from eoflow.newton import consistent_init, newton
from eoflow.units import Stream
from tests.test_flowsheet import closed_form, h_cp, pr_recycle, recycle
from tests.test_williams_otto import POINTS, reduced_dynamics, reference

T_START = time.perf_counter()
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
md = []
X0 = wo.X_OPT
FEEDS = ("FA", "FB")
MERMAID_LABELS = {"FA": "F<sub>A</sub>", "FB": "F<sub>B</sub>", "waste": "F<sub>G</sub>",
                  "prod": "F<sub>P</sub>", "purge": "F<sub>purge</sub>", "rec": "F<sub>R</sub>",
                  **dict.fromkeys(("mix", "eff", "dec", "bot"), "F")}  # fmt: skip
# The Williams-Otto model runs in the source's units (§ 4.6); everything shown is SI.
KG_S = 453.59237 / 3600.0  # klb/h -> kg/s
KG = 453.59237  # klb -> kg
HOUR = 3600.0  # h -> s


def T_K(T_hR):
    return T_hR * 100.0 / 1.8


def si_point(x):
    """Operating point in SI: (V rho [kg], T [K], eta, F_A [kg/s], F_B [kg/s])."""
    V, T, eta, FA, FB = x
    return (V * wo.RHO * KG, T_K(T), eta, FA * KG_S, FB * KG_S)


def save(fig, name):
    """Vector PDF plus a 300 dpi PNG for the markdown report."""
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def a(*lines):
    md.extend(lines)
    md.append("")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def e1(x):
    return f"{x:.1e}"


def rel(S, R, keys):
    """Max abs flow difference over `keys`, relative to the reactor effluent flow."""
    return max(float(jnp.max(jnp.abs(S[k].n - R[k].n))) for k in keys) / float(R["eff"].F)


# %% 2 Verification
S_rc, fr_rc, info_rc = solve_steady(*recycle(), h_cp)
A_in, A_out, B_out = closed_form()
rc_err = max(
    abs(float(S_rc["mix"].n[0]) / A_in - 1),
    abs(float(S_rc["rx"].n[0]) / A_out - 1),
    abs(float(S_rc["rx"].n[1]) / B_out - 1),
)
dH = h_cp(S_rc["purge"]) + h_cp(S_rc["bot"]) - h_cp(S_rc["feed"])
rc_energy = abs(float(dH / fr_rc["R"]["Q"]) - 1)
S_pr, fr_pr, info_pr, h_pr, f_pr, beta_ref = pr_recycle()
pr_beta_err = abs(float(S_pr["vap"].F / S_pr["cold"].F) - beta_ref)
pr_mass = float(jnp.max(jnp.abs(S_pr["purge"].n + S_pr["liq"].n - f_pr.n)))
pr_energy = abs(float((h_pr(S_pr["purge"]) + h_pr(S_pr["liq"]) - h_pr(f_pr)) / fr_pr["C"]["Q"]) - 1)

wo_rows = []
for x in POINTS:
    S, _, info = solve_steady(*wo.flowsheet(*x), wo.h_unit)
    ref = reference(x)
    err = float(np.max(np.abs(np.asarray(S["eff"].n) - ref)) / np.abs(ref).max())
    mass = abs(float(S["prod"].F + S["purge"].F + S["waste"].F) / (x[3] + x[4]) - 1)
    wo_rows.append(
        [
            ", ".join(f"{v:.4g}" for v in si_point(x)),
            bool(info.converged),
            int(info.n_iter),
            e1(err),
            e1(mass),
        ]
    )

# %% 3 Validation: published optimum
S_opt, fr_opt, info_opt = solve_steady(*wo.flowsheet(*X0), wo.h_unit)
roi_opt = float(wo.roi(S_opt, X0[0], X0[3], X0[4]))

# %% 4 Accuracy: dynamic feed step, long-time limit vs EO
X1 = (*X0[:4], 1.1 * X0[4])
S1, _, _ = solve_steady(*wo.flowsheet(*X1), wo.h_unit)
streams, units, specs = wo.flowsheet(*X0, guess=S_opt)
rhs, y, n_diff, unpack, pack = assemble_dynamic(
    streams, units, specs, wo.h_unit, {"reactor": X0[0] * wo.RHO * S_opt["eff"].z}
)
p1 = pack({k: wo.flowsheet(*X1)[0][k] for k in FEEDS})
y, ci = consistent_init(rhs, 0.0, y, p1, n_diff)
t_grid = np.linspace(0.0, 0.4, 81)
# Each output time is integrated from t = 0 (no dense output yet; a restart from an endpoint
# would need consistent_init first, § 2.4). Same compiled integrator for every run.
traj = [unpack(y, p1)[0]]
t_dyn = time.perf_counter()
for t1 in t_grid[1:]:
    r = bdf(rhs, 0.0, y, t1, p1, n_diff=n_diff, rtol=1e-8, atol=1e-10)
    assert bool(r.success), float(t1)
    traj.append(unpack(r.y, p1)[0])
steps = int(r.n_steps)
r_long = bdf(rhs, 0.0, y, 5.0, p1, n_diff=n_diff, rtol=1e-8, atol=1e-10)
t_dyn = time.perf_counter() - t_dyn
dyn_err = rel(unpack(r_long.y, p1)[0], S1, S1)
# Time scale vs the reduced ODE written without eoflow (tests/test_williams_otto.py), on the grid.
z_ref = reduced_dynamics(X0, X1, np.asarray(X0[0] * wo.RHO * S_opt["eff"].z), t_grid[1:])
red_err = max(float(np.max(np.abs(np.asarray(s["eff"].z) - z))) for s, z in zip(traj[1:], z_ref))
t_s = t_grid * HOUR
norm = np.array([[(float(s[k].F) - float(S_opt[k].F)) / (float(S1[k].F) - float(S_opt[k].F))
                  for k in ("prod", "purge", "waste")] for s in traj])  # fmt: skip
off = np.max(np.abs(norm - 1), axis=1) > 0.01
t_settle = t_s[np.nonzero(off)[0].max() + 1]  # first time after which all are within 1 %
tau_s = X0[0] * wo.RHO / float(S_opt["eff"].F) * HOUR
r3_0, r3_1 = (float(wo.rate(s["eff"])[2]) for s in (S_opt, S1))
xC_0, xC_1 = (float(s["eff"].z[2]) for s in (S_opt, S1))
xP_0, xP_1 = (float(s["eff"].z[4]) for s in (S_opt, S1))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for key, lab in (("prod", "product P"), ("purge", "purge"), ("waste", "waste G")):
    f0, f1 = float(S_opt[key].F), float(S1[key].F)
    ax[0].plot(t_s, [(float(s[key].F) - f0) / (f1 - f0) for s in traj],
               label=f"{lab}: {f0 * KG_S:.3f} → {f1 * KG_S:.3f} kg/s")  # fmt: skip
ax[0].axhline(1.0, ls="--", c="0.5", lw=0.8)
ax[0].set(xlabel="t [s]", ylabel="fraction of total change", title="Outlet flows (normalized)")
ax[0].legend(fontsize=8)
for i, n in enumerate(wo.NAMES):
    ax[1].plot(t_s, [float(s["eff"].z[i]) for s in traj], label=n)
    ax[1].axhline(float(S1["eff"].z[i]), ls="--", c="0.5", lw=0.8)
ax[1].set(xlabel="t [s]", ylabel="mass fraction", title="Reactor composition")
ax[1].legend(fontsize=8, ncol=3)
fig.suptitle("Williams-Otto: +10 % feed B step at t = 0 (dashed: new EO steady state)")
fig.tight_layout()
save(fig, "03_step_response")

# %% 5 Robustness: random initial guesses, EO vs SM; Wegstein bound
rng = np.random.default_rng(0)
N_GUESS = 8
tot = X0[3] + X0[4]
T_opt = X0[1] * 100 / 1.8


def random_guess():
    names = ("mix", "eff", "waste", "dec", "prod", "bot", "purge", "rec")
    return {
        k: Stream(
            jnp.float64(T_opt), jnp.float64(wo.P0), jnp.asarray(rng.uniform(0.02, 2, 6) * tot)
        )
        for k in names
    }


rob = {"EO Newton": [], "SM Wegstein": [], "SM direct substitution": []}
for _ in range(N_GUESS):
    g = random_guess()
    try:
        S, _, info = solve_steady(*wo.flowsheet(*X0, guess=g), wo.h_unit)
        ok = bool(info.converged) and rel(S, S_opt, S_opt) < 1e-8
        rob["EO Newton"].append((ok, int(info.n_iter)))
    except RuntimeError:  # pragma: no cover - not raised by solve_steady today
        rob["EO Newton"].append((False, 0))
    for key, weg in (("SM Wegstein", True), ("SM direct substitution", False)):
        try:
            S, _, info = solve_sequential(
                *wo.flowsheet(*X0, guess=g), wo.h_unit, ["rec"], wegstein=weg
            )
            ok = info["converged"] and rel(S, S_opt, S_opt) < 1e-8
            rob[key].append((ok, info["passes"]))
        except RuntimeError:
            rob[key].append((False, 0))
rob_rows = []
for k, v in rob.items():
    its = [n for ok, n in v if ok]
    rob_rows.append([k, f"{sum(ok for ok, _ in v)}/{len(v)}",
                     f"{np.median(its):.0f}" if its else "-", max(its) if its else "-"])  # fmt: skip

hist = {}
for key, weg, qb in (("direct substitution", False, (-5.0, 0.0)),
                     ("Wegstein, q ≥ −5", True, (-5.0, 0.0)),
                     ("Wegstein, q ≥ −50", True, (-50.0, 0.0))):  # fmt: skip
    _, _, info = solve_sequential(*wo.flowsheet(*X0), wo.h_unit, ["rec"], wegstein=weg, q_bounds=qb)
    hist[key] = info
q_rows = [[k, v["converged"], v["passes"], v["unit_newton_iters"]] for k, v in hist.items()]

fig, ax = plt.subplots(figsize=(6, 3.8))
for k, v in hist.items():
    ax.semilogy(range(1, len(v["history"]) + 1), v["history"], label=f"SM {k}")
ax.axvline(int(info_opt.n_iter), c="k", ls=":", lw=1)
ax.text(int(info_opt.n_iter) + 2, 1e-2, f"EO Newton: {int(info_opt.n_iter)} iterations", fontsize=8)
ax.axhline(1e-10, c="0.6", lw=0.8)
ax.set(
    xlabel="tear pass", ylabel="max relative tear change", title="Williams-Otto recycle convergence"
)
ax.legend(fontsize=8)
fig.tight_layout()
save(fig, "03_convergence")

# %% Flowsheet diagram with the solved optimum: real LaTeX (usetex + siunitx), SI units
F = {k: float(S_opt[k].F) * KG_S for k in S_opt}  # kg/s


def lab(sym, val, unit=r"\kilo\gram\per\second"):
    """LaTeX label `sym = val unit`; siunitx rounds the value to 3 significant figures."""
    return "$" + sym + r"$ = \SI{" + repr(float(val)) + "}{" + unit + "}"


TEX = {"text.usetex": True, "font.family": "serif",
       "text.latex.preamble": r"\usepackage{siunitx}\sisetup{per-mode=symbol,"
                              r"round-mode=figures,round-precision=3}"}  # fmt: skip
with plt.rc_context(TEX):
    fig, ax = plt.subplots(figsize=(13, 5.2))
    W, H = 1.7, 0.9  # box size; units 3.8 apart leave 2.1 for each labelled arrow
    box = {"Mixer": (0, 0), "Reactor": (3.8, 0), "Decanter": (7.6, 0), "Column": (11.4, 0),
           "Splitter": (11.4, -2.6)}  # fmt: skip
    for n, (bx, by) in box.items():
        ax.add_patch(plt.Rectangle((bx - W / 2, by - H / 2), W, H, fc="#e8eef7", ec="#335", lw=1.2))
        ax.text(bx, by, n, ha="center", va="center", fontsize=12)
    style = {"arrowstyle": "-|>", "color": "#335", "lw": 1.2, "mutation_scale": 14,
             "shrinkA": 0, "shrinkB": 0}  # fmt: skip

    def arrow(p, q, label, at=None, ha="center", va="bottom"):
        ax.annotate("", q, p, arrowprops=style)
        x, y = at if at else ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.12)
        ax.text(x, y, label, ha=ha, va=va, fontsize=10.5)

    e = W / 2 + 0.05  # arrow ends just outside the boxes
    arrow((-3.6, 0.22), (-e, 0.22), lab(r"F_\mathrm{A}", F["FA"]), at=(-2.3, 0.34))
    arrow((-3.6, -0.22), (-e, -0.22), lab(r"F_\mathrm{B}", F["FB"]), at=(-2.3, -0.34), va="top")
    arrow((e, 0), (3.8 - e, 0), lab("F", F["mix"]))
    arrow((3.8 + e, 0), (7.6 - e, 0), lab("F", F["eff"]))
    arrow((7.6 + e, 0), (11.4 - e, 0), lab("F", F["dec"]))
    arrow(
        (7.6, -H / 2 - 0.05),
        (7.6, -1.9),
        lab(r"F_\mathrm{G}", F["waste"]),
        at=(7.8, -1.3),
        ha="left",
        va="center",
    )
    arrow((11.4 + e, 0), (15.0, 0), lab(r"F_\mathrm{P}", F["prod"]), at=(13.6, 0.12))
    arrow(
        (11.4, -H / 2 - 0.05),
        (11.4, -2.6 + H / 2 + 0.05),
        lab("F", F["bot"]),
        at=(11.6, -1.3),
        ha="left",
        va="center",
    )
    arrow((11.4 + e, -2.6), (15.0, -2.6), lab(r"F_\mathrm{purge}", F["purge"]), at=(13.6, -2.48))
    ax.plot([11.4 - e, 0, 0], [-2.6, -2.6, -H / 2 - 0.6], c="#335", lw=1.2)
    ax.annotate("", (0, -H / 2 - 0.05), (0, -H / 2 - 0.6), arrowprops=style)
    ax.text(5.7, -2.48, lab(r"F_\mathrm{R}", F["rec"]) + r", \quad $\eta = " + f"{X0[2]:.3f}$",
            ha="center", va="bottom", fontsize=10.5)  # fmt: skip
    ax.text(3.8, 0.75, r"$T$ = \SI[round-precision=4]{" + repr(T_K(X0[1])) + r"}{\kelvin}, \quad "
            + lab(r"V\rho", X0[0] * wo.RHO * KG, r"\kilo\gram"), ha="center", va="bottom",
            fontsize=10.5)  # fmt: skip
    ax.text(5.7, -3.45, r"Shown in SI. The model runs in the source's units; neither formulation "
            r"source states them, so the Williams--Otto convention (klb, h, \si{\degree}R) is "
            r"assumed for the conversion.", ha="center", fontsize=8.5, color="0.35")  # fmt: skip
    ax.set(xlim=(-3.8, 15.4), ylim=(-3.7, 1.5), aspect="equal")
    ax.axis("off")
    ax.set_title(r"Williams--Otto at the reference optimum: ROI $= " + f"{roi_opt:.2f}" + r"\,\%$",
                 fontsize=13)  # fmt: skip
    fig.tight_layout()
    save(fig, "03_flowsheet")

# %% 6 Performance
residual, u0, _, feeds = assemble(*wo.flowsheet(*X0), wo.h_unit)
scale = 1.0 / jnp.max(jnp.abs(jax.jacfwd(residual)(u0, feeds)), axis=1)


def F_scaled(u, feeds, scale):
    return scale * residual(u, feeds)


def run_eo():
    return newton(F_scaled, u0, (feeds, scale))


jax.clear_caches()
t = time.perf_counter()
jax.block_until_ready(run_eo())
eo_first = time.perf_counter() - t
eo_warm = np.inf
for _ in range(5):
    t = time.perf_counter()
    jax.block_until_ready(run_eo())
    eo_warm = min(eo_warm, time.perf_counter() - t)
_, info_perf = run_eo()
t = time.perf_counter()
solve_sequential(*wo.flowsheet(*X0), wo.h_unit, ["rec"])
sm_wall = time.perf_counter() - t

# %% Report
a("# V&V report 3: equation-oriented flowsheets")
REV = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"], check=True, cwd=ROOT, capture_output=True, text=True
).stdout.strip()
DIRTY = subprocess.run(["git", "status", "--porcelain", "--", "eoflow", "benchmarks", "tests", "notebooks"],
                       check=True, cwd=ROOT, capture_output=True, text=True).stdout.strip()  # fmt: skip
a(f"Source revision `{REV}`{' with uncommitted changes' if DIRTY else ''}. Generated by `notebooks/03_flowsheet.py` on {date.today().isoformat()}. Specification: `docs/SPEC.md` § 4.3–4.6.")  # fmt: skip
a("## 1 Model description")
a(
    "A flowsheet is data: named streams, a list of units (pure residual functions of § 4.2 with their "
    "inlets, outlets, parameters and the parameters left free), and specifications such as an outlet "
    "temperature. `assemble` maps it to one unknown vector and one residual vector, after structural "
    "checks that name the offending stream or unit (degrees of freedom, double producers, specs on "
    "feeds). The steady state is one Newton solve (§ 2.2) on autodiff Jacobians with row scaling. The "
    "same units also run sequential-modular (each unit solved for its outlets in order, recycle tears "
    "converged by direct substitution or bounded Wegstein), and a unit with a holdup form turns the "
    "flowsheet into a semi-explicit index-1 DAE for the M1 BDF integrator."
)
a("Benchmark: the Williams-Otto plant (CSTR with three reactions, decanter, distillation column, "
  "recycle with purge), in the equation-oriented form of Biegler, Grossmann & Westerberg (1997) as "
  "given in Zhang et al. (2025), Supplementary Eqs. S45–S52. It is built from eoflow's mixer, CSTR, "
  "component separator and splitter plus one custom column unit (the source's column rule couples "
  "P and E, which no fixed split expresses). Units are the source's, the one exception to SI, so the "
  "published ROI and prices apply directly; every number shown here is converted to SI. The formulation "
  "sources state no units; the Williams-Otto convention (Hoppe et al. 2020: klb, h, °R, ρ = 50 lb/ft³) is "
  "used for the conversion. The rates and ROI use the reactor "
  "mass Vρ, as printed in arXiv:2511.18998 Annex AN6; the 2025 equations as extracted show V alone. The "
  "ROI is the same either way (it is homogeneous of degree zero in V and the flows), but only with ρ do "
  "the source's bounds F_A, F_B ≥ 1 hold at the optimum.")  # fmt: skip
a("![Williams-Otto flowsheet](figures/03_flowsheet.png)")
a(
    "The same flowsheet as Mermaid, generated from the solved flowsheet by `to_mermaid` (renders on GitHub):"
)
md += [
    "```mermaid",
    to_mermaid(units, S_opt, labels=MERMAID_LABELS, fmt=".3g", unit="kg/s", scale=KG_S),
    "```",
    "",
]
a("## 2 Verification")
a("Independent references: closed forms derived by hand, the source's equations written directly in "
  "NumPy and solved by SciPy `fsolve` (no eoflow code), and `thermo` for phase equilibrium.")  # fmt: skip
md += table(["case", "reference", "result"], [
    ["isothermal recycle (mixer, CSTR, separator, purge)", "closed form", f"flows {e1(rc_err)} rel., Newton {int(info_rc.n_iter)} it"],
    ["same, energy balance", "Σ Q of all units", f"{e1(rc_energy)} rel."],
    ["PR cooler, flash drum, vapour recycle", "thermo PT flash of the drum feed", f"β {e1(pr_beta_err)} abs., Newton {int(info_pr.n_iter)} it"],
    ["same, balances", "feed = products; Σ Q", f"mass {e1(pr_mass)}, energy {e1(pr_energy)} rel."],
])  # fmt: skip
a("Williams-Otto reactor effluent vs the independent SciPy solve, at three operating points "
  "(Vρ [kg], T [K], η, F_A [kg/s], F_B [kg/s]):")  # fmt: skip
md += table(
    ["operating point", "converged", "Newton it", "effluent rel. error", "mass balance"], wo_rows
)
a("## 3 Validation")
a(f"Zhang et al. (2025) report the Williams-Otto optimum, solved by IPOPT on S46–S52, as ROI = {wo.ROI_PUBLISHED} %; "
  f"arXiv:2511.18998 reports a local optimum of {wo.ROI_PUBLISHED_TRF} % for the same model. An independent SciPy "
  "SLSQP solve of the source equations (simultaneous, 30 starts) reaches the same ROI, but the optimum is not a "
  "point: at fixed T and η the ROI is homogeneous of degree zero in V and the flows, so every common scale that "
  "keeps the bounds S52 feasible is equally optimal (tested: a 98 % scale gives the same ROI to 1e-8 with the "
  "product cap slack). By convention the reference is the largest feasible scale, where the product flow is at "
  f"its cap ({4.763 * KG_S:.4f} kg/s): Vρ = {si_point(X0)[0]:.1f} kg, T = {si_point(X0)[1]:.2f} K, "
  f"η = {X0[2]:.4f}, F_A = {si_point(X0)[3]:.4f} kg/s, F_B = {si_point(X0)[4]:.4f} kg/s. M4 compares optimizers "
  "by ROI, feasibility, scale-free ratios and KKT residuals, or pointwise only with the scale fixed the same way "
  "in both. eoflow's flowsheet at the reference point gives "
  f"**ROI = {roi_opt:.3f} %**, product flow {F['prod']:.4f} kg/s. This validates the flowsheet against the "
  "published model; reproducing the optimum with eoflow's own optimizer is M4 (T29, T34).")  # fmt: skip
a("## 4 Accuracy and convergence")
a(f"Dynamics: feed B steps by +10 % at t = 0 from the steady optimum. The reactor holds mass Vρ (constant, "
  f"level-controlled), the other units are algebraic, giving a DAE with {n_diff} differential and "
  f"{y.size - n_diff} algebraic states. BDF at rtol 1e-8 takes {steps} steps to t = {t_s[-1]:.0f} s and "
  f"{int(r_long.n_steps)} to t = {5 * HOUR:.0f} s; there every "
  f"stream equals the EO steady state at the new feed to **{e1(dyn_err)}** relative. Consistent "
  f"initialization converged in {int(ci.n_iter)} Newton iterations. The transient itself, not only its end "
  "point, is checked against the reactor balances written directly as six ODEs with an algebraic recycle and "
  f"solved by SciPy Radau without eoflow code: effluent mass fractions agree to **{e1(red_err)}** over all "
  f"{len(t_grid) - 1} output times. An inert tank reproduces the analytic step response 1 − exp(−tF/M) to 1e-10 "
  "(slow test).")  # fmt: skip
a("![Step response](figures/03_step_response.png)")
a("The outlet flows jump at t = 0, before the composition moves: the reactor's total holdup is held "
  "constant (perfect level control), so the extra feed passes straight through to every outlet. They "
  f"settle within 1 % of the new steady state by t = {t_settle:.0f} s (residence time "
  f"{tau_s:.0f} s, {(1 - X0[2]) * 100:.0f} % of the bottoms recycled). The waste "
  "stream first rises with the flow, then falls below its old value: with more B, the second reaction "
  f"(B + C) uses up C faster, the C and P fractions drop by {(1 - xC_1 / xC_0) * 100:.0f} % and "
  f"{(1 - xP_1 / xP_0) * 100:.0f} %, and the third reaction (P + C → G) slows by {(1 - r3_1 / r3_0) * 100:.0f} %.")  # fmt: skip
a("Sequential-modular and EO give the same steady state to 1e-10 relative (tested). Tear convergence at the "
  "optimum, from the same initial guess:")  # fmt: skip
md += table(["tear method", "converged", "passes", "unit Newton iterations"], q_rows)
a(f"EO needs {int(info_opt.n_iter)} Newton iterations. With {X0[2] * 100:.0f} % purge the recycle returns "
  f"{(1 - X0[2]) * 100:.0f} % of the bottoms, so direct substitution contracts slowly. Wegstein cuts the passes about threefold, and "
  f"widening its bound from −5 to −50 barely helps ({hist['Wegstein, q ≥ −5']['passes']} → "
  f"{hist['Wegstein, q ≥ −50']['passes']}): element-wise Wegstein treats each tear variable as if it were "
  "decoupled, while the recycle couples the components through the reactions. EO's Newton step solves "
  "the coupled loop at once.")  # fmt: skip
a("![Convergence](figures/03_convergence.png)")
a("## 5 Robustness")
a(f"{N_GUESS} random initial guesses (every non-feed stream flow uniform in 0.02–2 × the total feed per "
  "component), same guesses for each method. Success means converged and within 1e-8 of the reference "
  "steady state.")  # fmt: skip
md += table(["method", "success", "median iterations / passes", "max"], rob_rows)
a("## 6 Performance")
md += table(["solve", "first call (compile) [s]", "warm [ms]"], [
    [f"EO Newton, Williams-Otto ({u0.size} unknowns)", f"{eo_first:.2f}", f"{eo_warm * 1e3:.2f}"],
    ["SM Wegstein, Williams-Otto", f"{sm_wall:.2f} (wall, includes compiling 5 local solvers)", "-"],
    [f"dynamic step: 80 output times (each from t = 0) + one run to {5 * HOUR:.0f} s", f"{t_dyn:.2f} (wall)", "-"],
])  # fmt: skip
a(f"EO: {int(info_perf.n_iter)} Newton iterations with {int(info_perf.n_jac)} Jacobian evaluations "
  f"(Jacobian reuse, § 2.2). Times on one machine, best of 5 warm runs.")  # fmt: skip
a("## 7 Limitations")
a("- Williams-Otto has no energy balance in the source; a unit-cp enthalpy keeps the residuals square, and the adiabatic reactor is isothermal at the feed temperature.",
  "- The holdup CSTR keeps its total holdup constant (perfect level control) and its energy balance quasi-steady; no thermal inertia.",
  "- Row scaling is frozen at the initial guess; a flowsheet that moves orders of magnitude may need rescaling.",
  "- `solve_sequential` builds its local solvers on each call, so repeated SM solves recompile; EO solves reuse a compiled Newton when called through `assemble`.",
  "- No dense output yet: each plotted time is a separate integration from t = 0.",
  "- An algebraic state that is identically zero is pure round-off noise, and an absolute tolerance below that noise stalls BDF. A first version freed the Williams-Otto reactor duty with an outlet-T spec; that duty is identically zero, sat at 7.6e-13, and made 4 of 80 end times fail at atol 1e-10. The duty is now fixed (adiabatic). General remedy for such states: a per-state atol (supported by `bdf`).",
  "- Units are listed in calculation order for SM and tears are chosen by the user; there is no automatic tearing.",
  "- Dense linear algebra; fine to a few thousand unknowns (D5).")  # fmt: skip
a("## 8 Conclusion")
a(f"The equation-oriented layer assembles unit residuals into one Newton system that matches closed forms "
  f"to {e1(rc_err)}, the source equations of the Williams-Otto benchmark to {max(float(r[3]) for r in wo_rows):.0e}, "
  f"and the published optimum ROI ({roi_opt:.2f} % vs {wo.ROI_PUBLISHED} %). The same flowsheet runs "
  f"sequential-modular to the same answer, where the recycle needs {hist['Wegstein, q ≥ −5']['passes']} Wegstein "
  f"passes against {int(info_opt.n_iter)} EO Newton iterations, and dynamically through the BDF integrator, "
  f"whose long-time limit equals the EO steady state to {e1(dyn_err)}.")  # fmt: skip

(ROOT / "reports" / "03_flowsheet.md").write_text("\n".join(md) + "\n")
print(f"wrote reports/03_flowsheet.md in {time.perf_counter() - T_START:.0f} s")
print("recycle", rc_err, rc_energy, "WO", wo_rows, "ROI", roi_opt, "dyn", dyn_err, steps)
print("robust", rob_rows, "q", q_rows, "perf", eo_first, eo_warm, sm_wall, t_dyn)
