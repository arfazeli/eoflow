"""Work-precision study over the Bari problems (docs/SPEC.md § 2.3, § 2.4).

Solvers: eoflow BDF (warm call timed), SciPy BDF and Radau (DAEs by closed-form elimination of
the algebraic states), IDAS via CasADi. Accuracy `scd = -log10(max_i |y_i - ref_i| / |ref_i|)`
for every problem (pure relative; no mixed variant).
Writes benchmarks/work_precision.csv and benchmarks/work_precision.png.

Run: uv run python -m benchmarks.work_precision
"""

import csv
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from benchmarks.testset import PROBLEMS
from eoflow.bdf import bdf

HERE = Path(__file__).parent
N_WARM = 3  # wall times are the best of N_WARM warm runs
RTOLS = 10.0 ** -np.arange(4.0, 10.01, 0.5)
NAMES = ["rober", "rober_dae", "vdpol", "hires", "akzo"]

# Closed-form elimination of algebraic states for SciPy (as tests/test_testset.py).
ELIMINATE = {
    "rober_dae": lambda x, p: jnp.array([1.0 - x[0] - x[1]]),
    "akzo": lambda x, p: jnp.array([p[6] * x[0] * x[3]]),
}


def atol_for(name, rtol):
    return rtol * (1e-4 if name.startswith("rober") else 1.0)


def scd(y, ref):
    y, ref = np.asarray(y), np.asarray(ref)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(-np.log10(np.max(np.abs(y - ref) / np.abs(ref))))


def casadi_rhs(name, ca, x, z):
    """CasADi transcription of the problem reports: returns (ode, alg)."""
    if name in ("rober", "rober_dae"):
        k1, k2, k3 = 0.04, 3e7, 1e4
        y3 = x[2] if name == "rober" else z[0]
        f1 = -k1 * x[0] + k3 * x[1] * y3
        f2 = k1 * x[0] - k3 * x[1] * y3 - k2 * x[1] ** 2
        if name == "rober":
            return ca.vertcat(f1, f2, k2 * x[1] ** 2), None
        return ca.vertcat(f1, f2), x[0] + x[1] + z[0] - 1.0
    if name == "vdpol":
        return ca.vertcat(x[1], 1e3 * (1 - x[0] ** 2) * x[1] - x[0]), None
    if name == "hires":
        y1, y2, y3, y4, y5, y6, y7, y8 = (x[i] for i in range(8))
        return ca.vertcat(
            -1.71 * y1 + 0.43 * y2 + 8.32 * y3 + 0.0007,
            1.71 * y1 - 8.75 * y2,
            -10.03 * y3 + 0.43 * y4 + 0.035 * y5,
            8.32 * y2 + 1.71 * y3 - 1.12 * y4,
            -1.745 * y5 + 0.43 * y6 + 0.43 * y7,
            -280 * y6 * y8 + 0.69 * y4 + 1.71 * y5 - 0.43 * y6 + 0.69 * y7,
            280 * y6 * y8 - 1.81 * y7,
            -280 * y6 * y8 + 1.81 * y7,
        ), None
    k1, k2, k3, k4, K, klA, Ks, pCO2, H = 18.7, 0.58, 0.09, 0.42, 34.4, 3.3, 115.83, 0.9, 737.0
    y1, y2, y3, y4, y5, y6 = x[0], x[1], x[2], x[3], x[4], z[0]
    r1, r2, r3 = k1 * y1**4 * ca.sqrt(y2), k2 * y3 * y4, k2 / K * y1 * y5
    r4, r5, fin = k3 * y1 * y4**2, k4 * y6**2 * ca.sqrt(y2), klA * (pCO2 / H - y2)
    ode = ca.vertcat(
        -2 * r1 + r2 - r3 - r4, -0.5 * r1 - r4 - 0.5 * r5 + fin, r1 - r2 + r3, -r2 + r3 - 2 * r4,
        r2 - r3 + r5,
    )  # fmt: skip
    return ode, Ks * y1 * y4 - y6


def run_eoflow(pb, rtol, atol):
    def call():
        t = time.perf_counter()
        r = bdf(pb.rhs, pb.t0, pb.y0, pb.tf, pb.p, n_diff=pb.n_diff, rtol=rtol, atol=atol)
        r.y.block_until_ready()
        return r, time.perf_counter() - t

    first = call()[1]
    r, wall = call()
    for _ in range(N_WARM - 1):
        wall = min(wall, call()[1])
    ok = bool(r.success)
    return (np.asarray(r.y) if ok else None), int(r.n_steps), wall, first - wall


def run_scipy(pb, rtol, atol, method):
    nd = pb.n_diff
    elim = ELIMINATE.get(pb.name, lambda x, p: jnp.zeros(0))

    def ode(t, x):
        return pb.rhs(t, jnp.concatenate([x, elim(x, pb.p)]), pb.p)[:nd]

    f, jac = jax.jit(ode), jax.jit(jax.jacfwd(ode, argnums=1))
    f(pb.t0, pb.y0[:nd]).block_until_ready()
    jac(pb.t0, pb.y0[:nd]).block_until_ready()
    wall = np.inf
    for _ in range(N_WARM):
        t = time.perf_counter()
        try:
            s = solve_ivp(
                lambda t, x: np.asarray(f(t, x)),
                (pb.t0, pb.tf),
                np.asarray(pb.y0[:nd]),
                method=method,
                rtol=rtol,
                atol=atol,
                jac=lambda t, x: np.asarray(jac(t, x)),
            )
        except ValueError:  # NaN Jacobian (akzo sqrt(y2), y2 < 0): SciPy raises, not rejects
            return None, 0, time.perf_counter() - t
        wall = min(wall, time.perf_counter() - t)
    x = jnp.asarray(s.y[:, -1])
    y = np.asarray(jnp.concatenate([x, elim(x, pb.p)]))
    return (y if s.success else None), s.t.size - 1, wall


def run_idas(pb, rtol, atol, ca):
    nd, n = pb.n_diff, pb.y0.size
    x, z = ca.SX.sym("x", nd), ca.SX.sym("z", n - nd)
    ode, alg = casadi_rhs(pb.name, ca, x, z)
    dae = {"x": x, "ode": ode} if alg is None else {"x": x, "z": z, "ode": ode, "alg": alg}
    y0 = np.asarray(pb.y0)
    xdot0 = ca.Function("f", [x, z], [ode])(y0[:nd], y0[nd:])
    opts = {"reltol": rtol, "abstol": atol, "max_num_steps": 500_000, "calc_ic": False}
    opts["init_xdot"] = list(np.asarray(xdot0).ravel())  # IDACalcIC fails on rober_dae
    F = ca.integrator("F", "idas", dae, pb.t0, pb.tf, opts)
    args = {"x0": y0[:nd]} if alg is None else {"x0": y0[:nd], "z0": y0[nd:]}
    wall = np.inf
    for _ in range(N_WARM):
        t = time.perf_counter()
        try:
            r = F(**args)
        except RuntimeError:
            return None, 0, time.perf_counter() - t
        wall = min(wall, time.perf_counter() - t)
    y = np.asarray(r["xf"]).ravel()
    if alg is not None:
        y = np.concatenate([y, np.asarray(r["zf"]).ravel()])
    return y, int(F.stats()["nsteps"]), wall


def collect(names=NAMES, rtols=RTOLS):
    """Run all solvers. Returns (rows, compile_t); rows are (problem, solver, rtol, scd, steps, s)."""
    try:
        import casadi as ca
    except ImportError:
        ca = None
    rows, compile_t = [], {}
    for name in names:
        pb = PROBLEMS[name]
        ref = pb.y_ref
        compile_t[name] = []  # rtol is traced: only the first call compiles
        for rtol in rtols:
            atol = atol_for(name, rtol)
            y, ns, wall, comp = run_eoflow(pb, rtol, atol)
            compile_t[name].append(comp)
            rows.append((name, "eoflow", rtol, scd(y, ref) if y is not None else np.nan, ns, wall))
            for method in ("BDF", "Radau"):
                y, ns, wall = run_scipy(pb, rtol, atol, method)
                sc = scd(y, ref) if y is not None else np.nan
                rows.append((name, f"scipy_{method}", rtol, sc, ns, wall))
            if ca is not None:
                y, ns, wall = run_idas(pb, rtol, atol, ca)
                rows.append(
                    (name, "idas", rtol, scd(y, ref) if y is not None else np.nan, ns, wall)
                )

    return rows, compile_t


SOLVERS = ["eoflow", "scipy_BDF", "scipy_Radau", "idas"]


def plot(rows, names, path):
    """Five-panel work-precision figure: scd against warm wall time."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    solvers = SOLVERS
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.6), squeeze=False)
    for ax, name in zip(axes[0], names, strict=True):
        for sv in solvers:
            pts = [(r[5], r[3]) for r in rows if r[0] == name and r[1] == sv]
            if pts:
                ax.plot(*zip(*pts, strict=True), "o-", ms=3, label=sv)
        ax.set_xscale("log")
        ax.set_title(name)
        ax.set_xlabel("wall time [s]")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("scd")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(names=NAMES, rtols=RTOLS, out=HERE):
    rows, compile_t = collect(names, rtols)
    with open(out / "work_precision.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["problem", "solver", "rtol", "scd", "n_steps", "wall_time_s"])
        w.writerows(rows)
    plot(rows, names, out / "work_precision.png")
    solvers = SOLVERS

    slopes = {}
    print(
        f"{'problem':10s} {'slope':>6s} {'compile s':>9s}  warm wall s at rtol=1e-8 (eoflow/idas)"
    )
    i8 = int(np.argmin(np.abs(np.log10(rtols) + 8)))
    for name in names:
        er = [r for r in rows if r[0] == name and r[1] == "eoflow"]
        sc = np.array([r[3] for r in er])
        slopes[name] = float(np.polyfit(-np.log10(rtols), sc, 1)[0])
        idas_w = [r[5] for r in rows if r[0] == name and r[1] == "idas"]
        iw = f"{idas_w[i8]:.4f}" if idas_w else "n/a"
        print(f"{name:10s} {slopes[name]:6.2f} {compile_t[name][0]:9.2f}  "
              f"{er[i8][5]:.4f} / {iw}")  # fmt: skip
    for sv in solvers:
        sub = [r for r in rows if r[1] == sv]
        if sub:
            fails = sum(np.isnan(r[3]) for r in sub)
            print(f"{sv:12s} runs {len(sub)}, failures {fails}")
    return slopes


if __name__ == "__main__":
    main()
