"""Steady states of the fresh bed over space velocity and coolant flow (docs/SPEC.md § 6.10).

    python -m benchmarks.sabatier_branch ghsv N [T_f]   # branch over 1000-25,000 1/h, folds, stability
    python -m benchmarks.sabatier_branch coolant N      # G_c/G_c0 from 0.08 to 0.77 at the base case
    python -m benchmarks.sabatier_branch grid N         # the same states on N cells, by Newton
    python -m benchmarks.sabatier_branch transient N    # long runs from cold and hot beds
    python -m benchmarks.sabatier_branch fold N         # 500 K feed: fold, and runs on both sides
    python -m benchmarks.sabatier_branch plot N         # sabatier_branch.png

The model is `eoflow.packed_bed` with activity 1; one residual gives steady states, stability and
transients. The branches start from a cold-start transient on 40 cells, interpolated.
"""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from eoflow import (
    assemble_dynamic,
    bdf,
    bed_report,
    bed_streams,
    bed_unit,
    bed_widths,
    consistent_init,
    continuation,
    growth_rate,
    newton,
)

BASE = {"GHSV": 5000 / 3600, "T_f": 650.0, "P_f": 5e5, "T_cf": 415.0, "coolant_ratio": 0.4}
INS, OUTS = ("feed", "coolant"), ("product", "coolant_out")
GHSV, RATIO = (1000.0, 2500.0, 5000.0, 10_000.0, 25_000.0), (0.08, 0.2, 0.4, 0.6, 0.77)


def fine_inlet(n):
    """Cells for a front that stays in the first centimetres: 0.09 mm at the inlet for n = 400."""
    return np.asarray(bed_widths(n, inlet=0.005, uniform=2.0))


def bed(widths, vary="GHSV", **conditions):
    """The DAE residual F(y, lam) (§ 2.1 form) and helpers. lam is ln(GHSV h) or G_c/G_c0."""
    fixed = BASE | conditions
    n, widths = len(widths), jnp.asarray(widths)
    gas, salt = bed_streams(**fixed)
    streams = {"feed": gas, "coolant": salt, "product": gas, "coolant_out": salt}
    unit = bed_unit("bed", INS, OUTS, n, gas, widths=widths)
    rhs, y0, n_diff, unpack, pack = assemble_dynamic(streams, [unit], [], None, {})

    def inputs(lam):
        value = {"GHSV": jnp.exp(lam) / 3600.0} if vary == "GHSV" else {"coolant_ratio": lam}
        return pack(dict(zip(INS, bed_streams(**fixed | value))))

    def report(y, lam):
        S, free, x = unpack(y, inputs(lam))
        ins, outs = tuple(S[k] for k in INS), tuple(S[k] for k in OUTS)
        r = bed_report(ins, outs, {**unit.p, **free["bed"]}, x["bed"])
        return r | {"T_out": outs[0].T, "Tc_out": outs[1].T, "T": x["bed"]["T"]}

    # Typical sizes for the arclength: the states are C (n, 5), T and Tc, then the algebraic block.
    size = jnp.concatenate([jnp.full(5 * n, 90.0), jnp.full(2 * n, 300.0), jnp.abs(y0[n_diff:])])
    scale = jnp.maximum(size, 0.1)
    F = lambda y, lam: rhs(0.0, y, inputs(lam))
    return SimpleNamespace(
        F=F, scaled=lambda v, lam: F(v * scale, lam), scale=scale, n=n, n_diff=n_diff, y0=y0,
        report=report, z=np.cumsum(widths) - 0.5 * np.asarray(widths),
    )  # fmt: skip


def uniform_state(b, T):
    """Bed and salt at T, filled with feed gas (§ 6.7), before `consistent_init`."""
    C = b.y0[: 5 * b.n] * b.y0[5 * b.n] / T
    return jnp.concatenate([C, jnp.full(2 * b.n, T), b.y0[b.n_diff :]])


def run(b, y, lam, t=20_000.0, tol=1e-5):
    """Integrate the states of y for t seconds at fixed lam."""
    f = lambda _, y, lam: b.F(y, lam)
    y, info = consistent_init(f, 0.0, y, lam, b.n_diff)
    r = bdf(f, 0.0, y, t, lam, n_diff=b.n_diff, rtol=tol, atol=tol)
    if not (info.converged and r.success):
        raise RuntimeError("The transient did not finish")
    return r.y


def interpolate(a, y, b, lam):
    """The states y of bed a on the cells of bed b; the algebraic unknowns are linear in them."""
    x = np.asarray(y[: a.n_diff])
    cols = np.concatenate([x[: 5 * a.n].reshape(a.n, 5), x[5 * a.n :].reshape(2, a.n).T], axis=1)
    cols = np.stack([np.interp(b.z, a.z, c) for c in cols.T], axis=1)
    x = jnp.concatenate([cols[:, :5].ravel(), cols[:, 5], cols[:, 6]])
    y, _ = consistent_init(lambda _, y, lam: b.F(y, lam), 0.0,
                           jnp.concatenate([x, b.y0[b.n_diff :]]), lam, b.n_diff)  # fmt: skip
    return y


def branch(b, lam0, lam_end, vary="GHSV", start=650.0, max_steps=200, **conditions):
    """Continuation on bed b from the state that a bed at `start` K reaches at lam0."""
    a = bed(fine_inlet(40), vary, **conditions)
    y = interpolate(a, run(a, uniform_state(a, start), lam0, tol=1e-4), b, lam0)
    return continuation(b.F, y, lam0, lam_end, u_scale=b.scale, lam_scale=1.0 if vary == "GHSV" else 0.2,
                        ds_max=0.2, max_steps=max_steps)  # fmt: skip


def solve(b, y, lam):
    v, info = newton(b.scaled, y / b.scale, (lam,))
    if not info.converged:
        raise RuntimeError(f"Newton failed at lam = {lam}")
    return v * b.scale


def states_at(b, br, values):
    """Newton solutions at given lam, started from the neighbouring points of a branch."""
    lam, u, out = np.asarray(br.lam), np.asarray(br.u), []
    for v in values:
        i = int(np.clip(np.searchsorted(lam, v), 1, len(lam) - 1))
        s = (v - lam[i - 1]) / (lam[i] - lam[i - 1])
        out.append(solve(b, u[i - 1] + s * (u[i] - u[i - 1]), v))
    return out


HEADER = "X_CO2    S_CH4   T_max    z_max    T_out   T_c,out   P_out   Re_c"


def row(b, y, lam):
    r = b.report(y, lam)
    flag = "" if r["laminar"] else "  Re_c >= 2030"
    return (f"{r['X_CO2']:.5f}  {r['S_CH4']:.4f}  {r['T_max']:.2f}  {1e3 * r['z_max']:5.1f} mm  "
            f"{r['T_out']:.2f}  {r['Tc_out']:.2f}  {5 - r['dP'] / 1e5:.3f}  "
            f"{r['Re_c'].min():.0f}-{r['Re_c'].max():.0f}{flag}")  # fmt: skip


def ghsv(n, T_f=650.0):
    start = time.perf_counter()
    b = bed(fine_inlet(n), T_f=T_f)
    br = branch(b, np.log(1000.0), np.log(25_000.0), T_f=T_f)
    print(f"{n} cells, feed {T_f:.0f} K: complete {br.success}, {len(br.lam)} points, turning points "
          f"{np.exp(br.fold_lam)}, {time.perf_counter() - start:.0f} s")  # fmt: skip
    # dT/dlnGHSV would be infinite at a fold.
    T = np.array([b.report(u, v)["T"] for u, v in zip(br.u, br.lam)])
    slope = np.abs(np.diff(T, axis=0)).max(axis=1) / np.diff(br.lam)
    print(f"  largest change of any cell temperature {slope.max():.0f} K per unit of ln GHSV")
    print(f"  GHSV    {HEADER}")
    lams = np.log(GHSV)
    ys = states_at(b, br, lams)
    for g, y, lam in zip(GHSV, ys, lams):
        print(f"{g:6.0f}  {row(b, y, lam)}")
    if n <= 200:
        rates = [float(growth_rate(b.F, u, v, b.n_diff)) for u, v in zip(br.u, br.lam)]
        print(f"  largest growth rate on the branch {max(rates):.2e} 1/s")


def coolant(n):
    start = time.perf_counter()
    b = bed(fine_inlet(n), "coolant_ratio")
    br = branch(b, RATIO[0], RATIO[-1], "coolant_ratio")
    print(f"{n} cells: complete {br.success}, {len(br.lam)} points, turning points {br.fold_lam}, "
          f"{time.perf_counter() - start:.0f} s\n  ratio  {HEADER}")  # fmt: skip
    for r, y in zip(RATIO, states_at(b, br, RATIO)):
        print(f"  {r:.2f}  {row(b, y, r)}")
    if n <= 200:
        rates = [float(growth_rate(b.F, u, v, b.n_diff)) for u, v in zip(br.u, br.lam)]
        print(f"  largest growth rate on the branch {max(rates):.2e} 1/s")


def grid(n):
    """The states at the listed space velocities and coolant flows, from those on 100 cells."""
    print(f"{n} cells          {HEADER}")
    for vary, values, lams in (("GHSV", GHSV, np.log(GHSV)), ("coolant_ratio", RATIO, RATIO)):
        a, b = bed(fine_inlet(100), vary), bed(fine_inlet(n), vary)
        for v, lam, y in zip(values, lams, states_at(a, branch(a, lams[0], lams[-1], vary), lams)):
            y = solve(b, interpolate(a, y, b, lam), lam)
            print(f"{vary[:7]:7s} {v:7g}  {row(b, y, lam)}", flush=True)


def transient(n, values=(1000.0, 5000.0, 25_000.0)):
    """Runs from a bed at the coldest feed temperature and from one hotter than any steady state."""
    b = bed(fine_inlet(n))
    lams = np.log(values)
    steady = states_at(b, branch(b, np.log(1000.0), np.log(25_000.0)), lams)
    worst = 0.0
    for g, lam, y in zip(values, lams, steady):
        for T in (415.0, 1000.0):
            late = run(b, uniform_state(b, T), lam)
            err = float(jnp.max(jnp.abs(late - y) / b.scale))
            worst = max(worst, err)
            print(f"GHSV {g:6.0f} from {T:5.0f} K: X {b.report(late, lam)['X_CO2']:.6f}, largest "
                  f"difference from Newton {err:.1e}", flush=True)  # fmt: skip
    return worst


def fold_500(n, max_steps):
    """Ignited branch with a 500 K feed, colder than the operating range, around its fold.

    After the fold the front leaves the finely resolved inlet, so the branch is cut there.
    """
    end, b = np.log(25_000.0), bed(fine_inlet(min(n, 200)), T_f=500.0)
    br = branch(b, np.log(3000.0), end, start=900.0, max_steps=max_steps, T_f=500.0)
    if n <= 200:
        return b, br
    i, c = int(np.flatnonzero(br.lam > np.log(3900.0))[0]), bed(fine_inlet(n), T_f=500.0)
    y = interpolate(b, br.u[i], c, br.lam[i])
    return c, continuation(c.F, y, float(br.lam[i]), end, u_scale=c.scale, max_steps=12)


def fold(n):
    start = time.perf_counter()
    b, br = fold_500(n, 25)
    at = np.exp(br.fold_lam)
    print(f"{n} cells, feed 500 K: turning points {at} 1/h, {time.perf_counter() - start:.0f} s")
    print(f"  first one: {row(b, br.fold_u[0], br.fold_lam[0])}")
    if n > 200:
        return
    i = int(np.flatnonzero(br.dlam < 0)[0])
    for k in (i - 2, i - 1, i, i + 1):
        g = float(growth_rate(b.F, br.u[k], br.lam[k], b.n_diff))
        print(f"  GHSV {np.exp(br.lam[k]):.2f}  dlam {br.dlam[k]:+.3f}  growth rate {g:+.2e} 1/s")
    for factor in (0.99, 1.01):
        lam = float(br.fold_lam[0]) + np.log(factor)
        late = b.report(run(b, br.u[i - 3], lam, 50_000.0), lam)
        print(f"  {factor:.2f} of the fold, after 50,000 s: X {late['X_CO2']:.4f}, "
              f"peak {late['T_max']:.1f} K at {1e3 * late['z_max']:.1f} mm")  # fmt: skip


def plot(n):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ends = np.log([1000.0, 25_000.0])
    coarse, fine = bed(np.asarray(bed_widths(50))), bed(fine_inlet(n))
    salt = bed(fine_inlet(n), "coolant_ratio")
    runs = {"650 K feed": (fine, branch(fine, *ends)), "650 K, 50 coarse cells": (coarse, branch(coarse, *ends)),
            "500 K feed": fold_500(n, 25)}  # fmt: skip
    flow = branch(salt, RATIO[0], RATIO[-1], "coolant_ratio")
    print({k: np.exp(br.fold_lam).round(1) for k, (_, br) in runs.items()})
    # On 200 cells the 500 K branch turns again once the front reaches wider cells; not on 400.
    b, br = runs["500 K feed"]
    i = int(np.argmax(br.dlam < 0))
    end = i + int(np.argmax(np.append(br.dlam[i:] > 0, True)))
    runs["500 K feed"] = (
        b,
        br._replace(u=br.u[:end], lam=br.lam[:end], fold_u=br.fold_u[:1], fold_lam=br.fold_lam[:1]),
    )

    def front(b, br):
        """Where the bed first reaches 800 K, in mm, linear between the cells."""
        out = []
        for u, lam in zip(br.u, br.lam):
            T = np.asarray(b.report(u, lam)["T"])
            i = int(np.argmax(T > 800.0))
            z = b.z[0] if i == 0 else np.interp(800.0, T[i - 1 : i + 1], b.z[i - 1 : i + 1])
            out.append(1e3 * z)
        return np.array(out)

    ink, muted = "#191919", "#666666"
    blue, orange, aqua = "#257de0", "#f47230", "#00b894"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted, "axes.edgecolor": "#c2c2c2",
                         "axes.spines.top": False, "axes.spines.right": False})  # fmt: skip
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    b, br = runs["650 K feed"]
    X = [b.report(u, v)["X_CO2"] for u, v in zip(br.u, br.lam)]
    ax[0].plot(np.exp(br.lam) / 1e3, X, color=blue, lw=2)
    ax[0].set(
        title="CO$_2$ conversion, 650 K feed", xlabel="GHSV [1000 h$^{-1}$]", ylim=(0.6, 0.85)
    )
    for (name, (b, br)), color in zip(runs.items(), (blue, orange, aqua)):
        x, y = np.exp(br.lam) / 1e3, front(b, br)
        ax[1].plot(x, y, color=color, lw=2, label=name)
        folds = np.exp(br.fold_lam) / 1e3
        at = front(b, br._replace(u=br.fold_u, lam=br.fold_lam))
        ax[1].plot(folds, at, "o", color=color, mec="white", mew=1.5, ms=7)
    ax[1].set(title="Reaction front (bed reaches 800 K) [mm]", xlabel="GHSV [1000 h$^{-1}$]")
    ax[1].legend(frameon=False, title="dots: turning points", loc="upper left",
                 bbox_to_anchor=(0.18, 1.0))  # fmt: skip
    r = [salt.report(u, v) for u, v in zip(flow.u, flow.lam)]
    for key, label, color in (
        ("X_CO2", "CO$_2$ conversion", blue),
        ("S_CH4", "CH$_4$ selectivity", orange),
    ):
        ax[2].plot(flow.lam, [v[key] for v in r], color=color, lw=2, label=label)
    ax[2].set(title="Coolant flow at 5000 h$^{-1}$", xlabel="$G_c/G_{c,0}$", ylim=(0.6, 1.0))
    ax[2].legend(frameon=False, loc="upper left")
    for a in ax:
        a.grid(color="#e7e7e7", lw=0.6)
        a.set_axisbelow(True)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=150)


if __name__ == "__main__":
    command, n, *rest = sys.argv[1:]
    commands = {"ghsv": ghsv, "coolant": coolant, "grid": grid, "transient": transient,
                "fold": fold, "plot": plot}  # fmt: skip
    commands[command](int(n), *map(float, rest))
