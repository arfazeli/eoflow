"""100 h of catalyst deactivation in the base-case bed (docs/SPEC.md § 6.9).

    python -m benchmarks.sabatier_deactivation grid N [rtol [uniform]]  # IDAS on N cells
    python -m benchmarks.sabatier_deactivation compare N [rtol]         # eoflow.bdf against IDAS
    python -m benchmarks.sabatier_deactivation paper N GHSV             # conditions of Sun17
    python -m benchmarks.sabatier_deactivation course N                 # a 2022 course project
    python -m benchmarks.sabatier_deactivation plot N                 # sabatier_deactivation.png

All runs start cold, from the initial condition of § 6.7 with fresh catalyst.
"""

import sys
import time
from pathlib import Path

import numpy as np

from benchmarks.sabatier_idas import bed_dae, solve
from eoflow import assemble_dynamic, bdf, bed_streams, bed_unit, bed_widths, consistent_init

BASE = {"GHSV": 5000 / 3600, "T_f": 650.0, "P_f": 5e5, "T_cf": 415.0, "coolant_ratio": 0.4}
INS, OUTS = ("feed", "coolant"), ("product", "coolant_out")
HOURS = (1.0, 5.0, 10.0, 14.0, 20.0, 50.0, 100.0)


def dynamic_bed(widths, **conditions):
    """(rhs, y0, n_diff, unpack, p) of the deactivating bed, for `bdf`."""
    gas, salt = bed_streams(**BASE | conditions)
    streams = {"feed": gas, "coolant": salt, "product": gas, "coolant_out": salt}
    unit = bed_unit("bed", INS, OUTS, len(widths), gas, deactivation=True, widths=widths)
    rhs, y0, n_diff, unpack, pack = assemble_dynamic(streams, [unit], [], None, {})
    p = pack({k: streams[k] for k in INS})
    y0, info = consistent_init(rhs, 0.0, y0, p, n_diff)
    if not info.converged:
        raise RuntimeError("Initialization did not converge")
    return rhs, y0, n_diff, unpack, p


def profiles(unpack, y, p):
    """X_CO2, outlet temperature and the cell values of a state vector of `dynamic_bed`."""
    S, free, x = unpack(y, p)
    co2, _, co, _, ch4 = S["product"].n
    cells = {**x["bed"], "P": free["bed"]["P"]}
    return {"X": (co + ch4) / (co2 + co + ch4), "T_out": S["product"].T, **cells}


def run_eoflow(widths, hours, rtol):
    """One dict of `profiles` per entry of `hours`, and the total counts of accepted steps and LUs."""
    rhs, y, n_diff, unpack, p = dynamic_bed(widths)
    t, out, counts = 0.0, [], np.zeros(2, int)
    for h in hours:
        r = bdf(rhs, t, y, 3600.0 * h, p, n_diff=n_diff, rtol=rtol, atol=rtol)
        if not r.success:
            raise RuntimeError(f"bdf failed before {h} h")
        t, y = 3600.0 * h, r.y
        counts += [int(r.n_steps), int(r.n_lu)]
        out.append({k: np.asarray(v) for k, v in profiles(unpack, y, p).items()})
    return out, counts


def run_idas(widths, hours, rtol, **conditions):
    """As `run_eoflow`, by IDAS on the CasADi model, from the same initial state."""
    _, y0, _, unpack, p = dynamic_bed(widths, **conditions)
    s = profiles(unpack, y0, p)
    dae, outlet = bed_dae(widths, **BASE | conditions)
    x0 = np.concatenate([np.asarray(s["C"]).T.ravel(), s["T"], s["Tc"], s["a"]])
    x, z, stats = solve(dae, x0, s["P"], 3600.0 * np.array([0.0, *hours]), rtol, rtol)
    out = []
    for xi, zi in zip(x, z):
        c = xi.reshape(8, -1)
        X, T_out = (float(v) for v in outlet(xi, zi))
        out.append({"X": X, "T_out": T_out, "C": c[:5].T, "T": c[5], "Tc": c[6], "a": c[7], "P": zi})  # fmt: skip
    return out, stats["nsteps"]


def blow_off(hours, runs):
    """Hour at which X_CO2 falls through 0.4, linear between the output times; start-up excluded."""
    X = np.array([r["X"] for r in runs])
    i = np.flatnonzero((np.asarray(hours) > 1.0) & (X < 0.4))[0]
    return np.interp(0.4, X[[i, i - 1]], np.asarray(hours)[[i, i - 1]])


def grid(n, rtol=1e-5, uniform=8.0):
    w = np.asarray(bed_widths(n, uniform=uniform))
    hours = np.unique(np.concatenate([HOURS, np.arange(13.5, 19.5, 0.01).round(2)]))
    start = time.perf_counter()
    runs, steps = run_idas(w, hours, rtol)
    a = np.array([r["a"] for r in runs])
    print(f"{n} cells ({1e3 * w[0]:.2f} mm at the inlet, {1e3 * w.max():.2f} largest, "
          f"{1e3 * w[-1]:.2f} at the outlet), rtol {rtol:.0e}: {steps} steps, "
          f"{time.perf_counter() - start:.0f} s")  # fmt: skip
    print("  X_CO2", {float(h): round(r["X"], 5) for h, r in zip(hours, runs) if h in HOURS})
    print("  T_out", {float(h): round(r["T_out"], 2) for h, r in zip(hours, runs) if h in HOURS})
    print(f"  X_CO2 < 0.4 from {blow_off(hours, runs):.3f} h; activity in "
          f"[{a.min():.4f}, {a.max():.4f}], largest rise {np.diff(a, axis=0).max():.0e}")  # fmt: skip


def compare(n, rtol=1e-5):
    w = np.asarray(bed_widths(n))
    clock = [time.perf_counter()]
    ours, (steps, lus) = run_eoflow(w, HOURS, rtol)
    clock.append(time.perf_counter())
    ref, steps_ref = run_idas(w, HOURS, rtol / 100)
    clock.append(time.perf_counter())
    print(f"{n} cells: eoflow rtol {rtol:.0e} {steps} steps, {lus} LUs, {clock[1] - clock[0]:.0f} s "
          f"with compilation; IDAS rtol {rtol / 100:.0e} {steps_ref} steps, {clock[2] - clock[1]:.0f} s")  # fmt: skip
    print("     h   X_CO2 (eoflow, IDAS)    max |dT|/K   max |da|")
    for h, o, r in zip(HOURS, ours, ref):
        print(f"{h:6.1f}  {o['X']:.6f}  {r['X']:.6f}    {np.abs(o['T'] - r['T']).max():.1e}    "
              f"{np.abs(o['a'] - r['a']).max():.1e}")  # fmt: skip


def paper(n, GHSV, rtol=1e-5):
    """The conditions of Sun17 Fig. 2 (GHSV 1000 1/h) and Fig. 3 (25,000 1/h), to 10,000 h."""
    w = np.asarray(bed_widths(n))
    z = np.cumsum(w) - 0.5 * w
    hours = [1.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10_000.0]
    print(f"GHSV {GHSV:.0f} 1/h, {n} cells; y: CO2 H2 CO H2O CH4 in the last cell")
    for h, r in zip(hours, run_idas(w, hours, rtol, GHSV=GHSV / 3600.0)[0]):
        y = r["C"][-1] / r["C"][-1].sum()
        print(f"{h:6.0f} h  X {r['X']:.3f}  S {y[4] / (y[2] + y[4]):.3f}  "
              f"T_max {r['T'].max():.0f} at {z[r['T'].argmax()]:.3f} m  T_out {r['T_out']:.0f}  "
              f"T_c,out {r['Tc'][-1]:.0f}  P_out {r['P'][-1] / 1e5:.2f} bar  "
              f"a {r['a'].min():.4f}-{r['a'].max():.2f}  y {np.round(y, 3)}")  # fmt: skip


def course(n):
    """Fresh catalyst in the bed of a 2022 course project, whose kinetics differ from § 6.2."""
    bed = {"d_p": 0.005, "N_tubes": 9.0, "eps": 0.5, "rho_s": 1274.0}
    gas, salt = bed_streams(GHSV=1000 / 3600, T_f=673.0, P_f=1e6, T_cf=550.0, coolant_ratio=0.1, **bed)  # fmt: skip
    streams = {"feed": gas, "coolant": salt, "product": gas, "coolant_out": salt}
    unit = bed_unit("bed", INS, OUTS, n, gas, widths=bed_widths(n), **bed)
    rhs, y, n_diff, unpack, pack = assemble_dynamic(streams, [unit], [], None, {})
    p = pack({k: streams[k] for k in INS})
    y, _ = consistent_init(rhs, 0.0, y, p, n_diff)
    r = bdf(rhs, 0.0, y, 36_000.0, p, n_diff=n_diff, rtol=1e-5, atol=1e-5)
    s = profiles(unpack, r.y, p)
    print(f"{n} cells, success {bool(r.success)}: X {float(s['X']):.3f}  T_max {float(s['T'].max()):.0f}"
          f"  T_out {float(s['T_out']):.0f}  T_c,out {float(s['Tc'][-1]):.0f}")  # fmt: skip


def plot(n):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w = np.asarray(bed_widths(n))
    z = np.cumsum(w) - 0.5 * w
    shown = (1.0, 5.0, 14.0, 14.7, 14.8, 100.0)
    hours = np.unique(np.concatenate([shown, np.linspace(0.05, 16, 640), np.linspace(16, 100, 85)]))
    runs, _ = run_idas(w, hours, 1e-5)
    ink, muted = "#191919", "#666666"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted, "axes.edgecolor": "#c3c2b7",
                         "axes.spines.top": False, "axes.spines.right": False})  # fmt: skip
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    ax[0].plot(hours, [r["X"] for r in runs], color="#257de0", lw=2)
    ax[0].set(xlabel="time on stream [h]", title="Outlet CO$_2$ conversion", ylim=(0, 0.85))
    ax[0].set_xlim(0, 30)
    shades = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
    for h, color in zip(shown, shades):
        r = runs[int(np.flatnonzero(hours == h)[0])]
        ax[1].plot(z, r["T"], color=color, lw=2, label=f"{h:g} h")
        ax[2].plot(z, r["a"], color=color, lw=2)
    ax[1].set(xlabel="z [m]", title="Bed temperature [K]")
    ax[2].set(xlabel="z [m]", title="Catalyst activity", ylim=(0, 1))
    fig.legend(*ax[1].get_legend_handles_labels(), loc="outside right center", frameon=False)
    for a in ax:
        a.grid(color="#e1e0d9", lw=0.6)
        a.set_axisbelow(True)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=150)


if __name__ == "__main__":
    command, n, *rest = sys.argv[1:]
    commands = {"grid": grid, "compare": compare, "paper": paper, "course": course, "plot": plot}
    commands[command](int(n), *map(float, rest))
