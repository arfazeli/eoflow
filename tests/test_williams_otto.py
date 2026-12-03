"""Williams-Otto plant (docs/SPEC.md § 4.6): EO vs an independent SciPy solve of the source
equations, published ROI, sequential-modular vs EO (§ 4.4), and dynamics (§ 4.5)."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import fsolve

from benchmarks import williams_otto as wo
from eoflow.bdf import bdf
from eoflow.flowsheet import assemble_dynamic, solve_sequential, solve_steady
from eoflow.newton import consistent_init

POINTS = [wo.X_OPT, (0.06, 6.3, 0.2, 20.0, 40.0), (0.1, 6.0, 0.5, 30.0, 40.0)]


def reference(x):
    """Reactor effluent (A, B, C, E, P, G) from S47-S51 written directly, solved by fsolve."""
    V, T, eta, FA, FB = x
    V = V * 50.0  # reactor mass V rho (AN6)
    a, b = np.array([5.9755e9, 2.5962e12, 9.6283e15]), np.array([120.0, 150.0, 200.0])

    def res(F):
        A, B, C, E, P, G = F
        xA, xB, xC, _, xP, _ = F / F.sum()
        k = a * np.exp(-b / T)
        r1, r2, r3 = k[0] * xA * xB * V, k[1] * xB * xC * V, k[2] * xP * xC * V
        R = (1 - eta) * np.array([A, B, C, E])
        return [A - FA - R[0] + r1, B - FB - R[1] + r1 + r2, C - R[2] - 2 * r1 + 2 * r2 + r3,
                E - R[3] - 2 * r2, P - 0.1 * R[3] - r2 + 0.5 * r3, G - 1.5 * r3]  # fmt: skip

    F = fsolve(res, np.array([FA, FB, 1, 1, 1, 0.1]), xtol=1e-12)
    assert np.max(np.abs(res(F))) < 1e-12 * (FA + FB)  # converged to round-off
    return F


def solve(x, **kw):
    S, fr, info = solve_steady(*wo.flowsheet(*x), wo.h_unit, **kw)
    assert bool(info.converged)
    return S, fr, info


@pytest.mark.slow  # one compile per operating point; the optimum is in the fast suite below
@pytest.mark.parametrize("x", POINTS)
def test_eo_vs_independent_scipy(x):
    S, _, info = solve(x)
    ref = reference(x)
    err = float(np.max(np.abs(np.asarray(S["eff"].n) - ref) / np.abs(ref).max()))
    print(f"x={x}: Newton {int(info.n_iter)} it, effluent vs fsolve {err:.1e}")
    assert err < 1e-10
    FA, FB = x[3], x[4]
    out = S["prod"].F + S["purge"].F + S["waste"].F
    assert abs(float(out) - (FA + FB)) < 1e-12 * (FA + FB)  # mass-conserving reactions


def test_roi_at_reference_optimum_equals_published():
    x = wo.X_OPT
    S, _, _ = solve(x)
    ref = reference(x)
    assert float(np.max(np.abs(np.asarray(S["eff"].n) - ref) / np.abs(ref).max())) < 1e-10
    r = float(wo.roi(S, x[0], x[3], x[4]))
    print(f"ROI at reference optimum {r:.4f} % vs published {wo.ROI_PUBLISHED} %")
    assert abs(r - wo.ROI_PUBLISHED) < 0.05  # published to one decimal
    assert r >= wo.ROI_PUBLISHED_TRF  # the other publication reports a local optimum just below
    assert min(x[3], x[4]) >= 1  # (AN6) feed bounds
    assert 0 <= float(S["prod"].F) <= 4.763 * (1 + 1e-6)  # (S52) product bound, active


@pytest.mark.slow  # compiles one local Newton per unit
@pytest.mark.parametrize("wegstein", [True, False])
def test_sequential_modular_equals_eo(wegstein):
    x = wo.X_OPT
    S_eo, _, info_eo = solve(x)
    S, _, info = solve_sequential(*wo.flowsheet(*x), wo.h_unit, ["rec"], wegstein=wegstein)
    assert info["converged"]
    err = max(float(jnp.max(jnp.abs(S[k].n - S_eo[k].n))) / float(S_eo["eff"].F) for k in S_eo)
    name = "Wegstein" if wegstein else "direct substitution"
    print(f"SM {name}: {info['passes']} passes, {info['unit_newton_iters']} unit Newton it; "
          f"EO {int(info_eo.n_iter)} it; max diff {err:.1e}")  # fmt: skip
    assert err < 1e-8


@pytest.mark.slow  # compiles the BDF integrator on the flowsheet DAE
def test_dynamic_feed_step_reaches_new_steady_state():
    x0 = wo.X_OPT
    x1 = (*x0[:4], 1.1 * x0[4])  # +10 % F_B
    S0, _, _ = solve(x0)
    S1, _, _ = solve(x1)
    streams, units, specs = wo.flowsheet(*x0, guess={k: v for k, v in S0.items()
                                                       if k not in ("FA", "FB")})  # fmt: skip
    M0 = {"reactor": x0[0] * wo.RHO * S0["eff"].z}  # holdup = reactor mass V rho (§ 4.6)
    rhs, y0, n_diff, unpack, pack = assemble_dynamic(streams, units, specs, wo.h_unit, M0)
    streams1, *_ = wo.flowsheet(*x1)
    p1 = pack({k: streams1[k] for k in ("FA", "FB")})
    y0, ci = consistent_init(rhs, 0.0, y0, p1, n_diff)
    assert bool(ci.converged)
    res = bdf(rhs, 0.0, y0, 5.0, p1, n_diff=n_diff, rtol=1e-8, atol=1e-10)
    assert bool(res.success)
    S, _, _ = unpack(res.y, p1)
    err = max(float(jnp.max(jnp.abs(S[k].n - S1[k].n))) for k in S1) / float(S1["eff"].F)
    print(f"dynamic: {int(res.n_steps)} steps; t=5 h vs new EO steady state {err:.1e}")
    assert err < 1e-6
