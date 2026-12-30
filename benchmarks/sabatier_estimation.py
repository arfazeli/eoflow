"""Deactivation and rate parameters of the packed bed from transient runs (docs/SPEC.md § 6.11).

    python -m benchmarks.sabatier_estimation design            # rank, conditioning, half-widths
    python -m benchmarks.sabatier_estimation bias              # grid error against the noise
    python -m benchmarks.sabatier_estimation coverage M [FIRST]  # datasets FIRST ... FIRST + M - 1

Data: the CasADi/IDAS model of `sabatier_idas` on 400 cells, plus noise. Fitted model:
`eoflow.packed_bed` on 50 cells, integrated by `eoflow.bdf` with forward sensitivities.
"""

import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from functools import lru_cache

import casadi as ca
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from benchmarks.sabatier_deactivation import BASE, INS, OUTS
from benchmarks.sabatier_idas import bed_dae, solve
from eoflow import assemble_dynamic, bdf, bed_streams, bed_unit, bed_widths, consistent_init
from eoflow import sabatier as sab
from eoflow.estimate import fisher_ci, levenberg_marquardt
from eoflow.packed_bed import packed_bed

# --- Experiments --------------------------------------------------------------------------------

# Three runs with fresh catalyst and a 700 K feed, in a bed preheated to 700 K. From 550 K (§ 6.7)
# the start-up takes four times the steps.
T_INIT = 700.0
RUNS = tuple(
    BASE | {"GHSV": GHSV / 3600, "T_f": 700.0, "P_f": P}
    for GHSV, P in ((25_000, 1e6), (15_000, 1e6), (25_000, 5e5))
)
HOURS = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0)
Z_TC = (0.02, 0.05, 0.1, 0.2, 0.4, 0.7)  # m, thermocouples in the bed
GAS = (0, 2, 4)  # CO2, CO, CH4 mole fractions of the dried product; H2 is the balance
SIGMA = np.tile([0.002] * len(GAS) + [1.0] * len(Z_TC), len(HOURS) * len(RUNS))  # -, K

# --- Parameters ---------------------------------------------------------------------------------

# Every constant is k(T) = exp(ln k_ref - e (T_REF / T - 1)), e = E / (R T_REF); order: the
# deactivation, reactions I-III, adsorption of CO, H2, CH4, H2O. The deactivation is seen where the
# bed is hottest; 980 K removes the correlation of its two parameters (-0.85 at 950 K).
T_REF = np.array([980.0] + 7 * [950.0])  # K
_E = np.array([sab._ED, *sab.KINETICS["E"], *sab.KINETICS["dH_ads"]]) / (sab.R * T_REF)
_LNK = np.log([sab._KD0, *sab.KINETICS["A"], *sab.KINETICS["B"]]) - _E
THETA = np.concatenate([_LNK, _E])
_OF = ("d", "I", "II", "III", "CO", "H2", "CH4", "H2O")
NAMES = [f"{s}_{i}" for s in ("ln k", "e") for i in _OF]
RATES = (0, 8, 1, 2, 3, 9, 10, 11)  # deactivation and reactions; adsorption constants fixed
FREE = (0, 8, 1, 2, 3, 9, 11)  # the estimated ones: e_II is fixed too (§ 6.11)
SCALE = np.array([0.01, 0.3, 0.2, 0.1, 0.1, 2.0, 0.7])  # of their half-widths, for the fit
GUESS = THETA + np.where(np.arange(16) < 8, 0.2, 0.05 * THETA)  # 20 % in k, 5 % in E

CHI2_95 = 14.067140449340169  # scipy.stats.chi2.ppf(0.95, len(FREE))

N_CELLS, N_FINE = 50, 400  # 40 cells shift ln k_d by 0.16 half-widths (§ 6.11)


def grid(n):
    """As in § 6.10. The default of `bed_widths` is too coarse at the inlet with so few cells."""
    return np.asarray(bed_widths(n, inlet=0.005, uniform=2.0))


# --- Fitted model -------------------------------------------------------------------------------


def fitted_bed(ins, outs, p, h, x):
    """`packed_bed` with the parameters theta: kinetics through `k`; da/dt is linear in k_d."""
    lnk, e = p["theta"][:8], p["theta"][8:]
    A, E = jnp.exp(lnk + e), e * sab.R * T_REF
    k = {"A": A[1:4], "E": E[1:4], "B": A[4:], "dH_ads": E[4:]}
    dx, g = packed_bed(ins, outs, p | {"k": k}, h, x)
    factor = jnp.exp(lnk[0] - THETA[0] - (e[0] - THETA[8]) * (T_REF[0] / x["T"] - 1.0))
    return dx | {"a": dx["a"] * factor}, g


@lru_cache
def model(free=FREE, n=N_CELLS, rtol=1e-5):
    """evaluate(values of the `free` parameters) -> (observations, Jacobian); NaN on failure.

    The runs share one compilation. The last results are kept, so a fit gets the residual and the
    Jacobian at a point from one integration, and all fits share the one at the first guess.
    """
    w, free = grid(n), jnp.array(free)
    z = np.cumsum(w) - 0.5 * w
    starts = []
    for run in RUNS:
        gas, salt = bed_streams(**run)
        streams = {"feed": gas, "coolant": salt, "product": gas, "coolant_out": salt}
        unit = bed_unit("bed", INS, OUTS, n, gas, deactivation=True, widths=w, T_init=T_INIT)
        unit = replace(unit, fn=fitted_bed, p=dict(unit.p) | {"theta": jnp.asarray(THETA)})
        system = assemble_dynamic(streams, [unit], [], None, {}, p={"bed": {"theta": THETA}})
        rhs, y0, n_diff, unpack, pack = system
        feeds = {k: streams[k] for k in INS}
        # theta does not enter the algebraic equations, so y0 is consistent for every theta
        y0, info = consistent_init(rhs, 0.0, y0, pack(feeds), n_diff)
        if not info.converged:
            raise RuntimeError("Initialization did not converge")
        starts.append((feeds, y0))
    # States C, T, Tc, a, then the algebraic ones. C is up to 170 mol/m3, a falls to 0.01.
    atol = jnp.full(y0.size, 100.0 * rtol).at[7 * n : 8 * n].set(0.1 * rtol)

    def observe(values, feeds, y0):
        p = pack(feeds, {"bed": {"theta": jnp.asarray(THETA).at[free].set(values)}})

        def step(y, t):
            r = bdf(rhs, t[0], y, t[1], p, n_diff=n_diff, rtol=rtol, atol=atol)
            S, _, x = unpack(r.y, p)
            out = S["product"]
            gas = out.n[jnp.array(GAS)] / (out.F - out.n[3])
            obs = jnp.concatenate([gas, jnp.interp(jnp.array(Z_TC), z, x["bed"]["T"])])
            return r.y, jnp.where(r.success, obs, jnp.nan)

        t = 3600.0 * jnp.array([0.0, *HOURS])
        obs = lax.scan(step, y0, jnp.stack([t[:-1], t[1:]], 1))[1].ravel()
        return obs, obs

    kernel = jax.jit(jax.jacfwd(observe, has_aux=True))

    @lru_cache(maxsize=16)
    def cached(values):
        with ThreadPoolExecutor(len(starts)) as pool:
            out = pool.map(lambda s: jax.block_until_ready(kernel(jnp.array(values), *s)), starts)
            J, y = zip(*out)
        return np.concatenate(y), np.concatenate(J)

    return lambda values: cached(tuple(float(v) for v in values))


# --- Reference model ----------------------------------------------------------------------------


def rate_factors(theta, T):
    """k(T; theta) / k(T; THETA) of reactions I-III and of the deactivation, for `bed_dae`."""
    d = theta - THETA
    return [ca.exp(d[j] - d[8 + j] * (T_REF[j] / T - 1.0)) for j in (1, 2, 3, 0)]


def _idas(job):
    """Observations of run `i` with parameters `theta` by IDAS on the CasADi model, in NumPy."""
    i, theta, w, rtol = job
    n, P_f = len(w), RUNS[i]["P_f"]
    dae, _ = bed_dae(w, **RUNS[i], factors=lambda T: rate_factors(theta, T))
    C = np.array([0.2, 0.8, 0.0, 0.0, 0.0]) * P_f / (sab.R * T_INIT)
    x0 = np.concatenate([np.repeat(C, n), np.full(2 * n, T_INIT), np.ones(n)])
    g = {"x": dae["z"], "p": dae["x"], "g": dae["alg"]}
    P0 = ca.rootfinder("P", "newton", g, {"abstol": 1e-6})(np.full(n, P_f), x0)  # to 1e-6 Pa
    x, _, _ = solve(dae, x0, np.asarray(P0).ravel(), 3600.0 * np.array([0.0, *HOURS]), rtol, rtol)
    z, out = np.cumsum(w) - 0.5 * w, []
    for c in x.reshape(len(HOURS), 8, n):
        d = w[-1] * (c[:5, -1] - c[:5, -2]) / (w[-1] + w[-2])  # to the outlet face, § 6.7
        y = c[:5, -1] + d / np.sqrt(1.0 + (d / c[:5, -1]) ** 2)
        out += [*(y[list(GAS)] / (y.sum() - y[3])), *np.interp(Z_TC, z, c[5])]
    return np.array(out)


def reference(cases, runs=(0, 1, 2), rtol=1e-6):
    """Observations of the reference model, one row per (theta, widths). CasADi is not thread-safe,
    hence processes."""
    jobs = [(i, theta, w, rtol) for theta, w in cases for i in runs]
    with ProcessPoolExecutor(4, multiprocessing.get_context("spawn")) as pool:
        return np.reshape(list(pool.map(_idas, jobs)), (len(cases), -1))


# --- Analysis -----------------------------------------------------------------------------------


def fit(y, guess=GUESS[list(FREE)], tol=1e-3):
    """(estimate, LMInfo, covariance, 95 % half-widths) of the parameters `FREE` from data y.

    The unknowns are the deviations from the guess over `SCALE`. With the parameters themselves the
    step test of `levenberg_marquardt` is relative to the largest of them, and the fit goes on in
    the noise of the integrator, 0.005 half-widths.
    """
    f = model()
    u, info = levenberg_marquardt(
        lambda u: (f(guess + SCALE * u)[0] - y) / SIGMA, np.zeros(len(guess)), tol=tol,
        jac=lambda u: f(guess + SCALE * u)[1] * SCALE / SIGMA[:, None],
    )  # fmt: skip
    cov, w = map(np.asarray, fisher_ci(info.jac / SCALE, 1.0))
    return guess + SCALE * np.asarray(u), info, cov, w


def dataset(clean, i, seed=20261226):
    return clean + SIGMA * np.random.default_rng([seed, i]).standard_normal(clean.size)


def coverage(clean, m, first=0):
    """Hits per parameter and jointly, and failed fits (misses), over m seeded datasets.

    Dataset 0 is fitted from `GUESS` and its estimate is the first guess for all datasets.
    """
    truth = THETA[list(FREE)]
    hits, joint, failed, scores = np.zeros(len(FREE), int), 0, [], []
    guess = fit(dataset(clean, 0))[0]
    for i in range(first, first + m):
        th, info, cov, w = fit(dataset(clean, i), guess)
        d = th - truth
        if not (info.converged and np.all(np.isfinite(d)) and np.all(np.isfinite(w))):
            failed.append(i)
            continue
        hits += np.abs(d) <= w
        joint += int(d @ np.linalg.solve(cov, d) <= CHI2_95)
        scores.append(d / w)
    return hits, joint, failed, np.array(scores)


def summary(J, index):
    """Rank, condition number, 95 % half-widths and correlations of the parameters `index`."""
    s = np.linalg.svd(J, compute_uv=False)
    cov, w = map(np.asarray, fisher_ci(J, 1.0))
    print(f"{len(index)} parameters: rank {np.linalg.matrix_rank(J)}, condition {s[0] / s[-1]:.3g}")
    print("  " + ", ".join(f"{NAMES[i]} {THETA[i]:.3f} +- {v:.2g}" for i, v in zip(index, w)))
    return cov / np.outer(w, w) * 1.959963984540054**2


def design():
    J = model(tuple(range(16)))(THETA)[1] / SIGMA[:, None]
    for index in (range(16), RATES, FREE):
        C = summary(J[:, list(index)], index)
    np.set_printoptions(precision=2, suppress=True, linewidth=120)
    print("correlations of the last set\n", C)
    # ln k_ref = ln A - e: the same model in (ln A, e)
    raw = J.copy()
    raw[:, 8:] -= J[:, :8]
    s = np.linalg.svd(raw[:, list(FREE)], compute_uv=False)
    print(f"the same set in (ln A, e): condition {s[0] / s[-1]:.3g}")


def bias():
    f = model()
    free = list(FREE)
    y, J = f(THETA[free])
    J = J / SIGMA[:, None]
    w = np.asarray(fisher_ci(J, 1.0)[1])
    grids = {str(n): grid(n) for n in (40, N_CELLS, 60, 800)}
    grids |= {f"{n} default": np.asarray(bed_widths(n)) for n in (40, N_CELLS)}
    fine, *rest = reference([(THETA, v) for v in (grid(N_FINE), *grids.values())])
    np.set_printoptions(precision=3, suppress=True, linewidth=120)
    print("difference from 400 cells: largest in sigma of the gas and of T; shift of the estimates "
          "over their half-widths, linearized")  # fmt: skip
    for name, v in {f"bdf {N_CELLS}": y, **{f"IDAS {k}": r for k, r in zip(grids, rest)}}.items():
        d = ((v - fine) / SIGMA).reshape(-1, len(GAS) + len(Z_TC))
        print(f"  {name:16s} {np.abs(d[:, : len(GAS)]).max():.3f} {np.abs(d[:, len(GAS) :]).max():.3f}",
              np.linalg.lstsq(J, d.ravel(), rcond=None)[0] / w)  # fmt: skip
    th, info, _, w = fit(fine)
    print(f"fit to the noise-free 400-cell data: converged {info.converged}, {info.n_iter} iterations, "
          "shift over half-width", (th - THETA[free]) / w)  # fmt: skip


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    if command == "coverage":
        clean = reference([(THETA, grid(N_FINE))])[0]
        hits, joint, failed, z = coverage(clean, *map(int, rest))
        print(f"datasets {rest}: hits {dict(zip([NAMES[i] for i in FREE], hits.tolist()))}, joint "
              f"{joint}, failed {failed}")  # fmt: skip
        print("sum and sum of squares of (estimate - truth) / half-width", z.sum(0), (z**2).sum(0))
    else:
        {"design": design, "bias": bias}[command]()
