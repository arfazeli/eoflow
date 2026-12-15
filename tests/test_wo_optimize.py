"""Williams-Otto optimization (docs/SPEC.md § 5.3): SLSQP with implicit gradients vs the
published optimum, S52 feasibility, scale-free ratios, KKT residuals and the F_P gradient."""

import numpy as np
import pytest
from test_estimate import central
from test_williams_otto import reference

from benchmarks import williams_otto as wo
from benchmarks import wo_optimize as opt

STARTS = [
    opt.X_BASE,
    (0.05, 6.5, 0.3, 10.0, 20.0),
    (0.04, 6.0, 0.8, 8.0, 15.0),
    (0.08, 6.7, 0.05, 25.0, 35.0),
    (0.1, 6.3, 0.2, 40.0, 60.0),
]


@pytest.fixture(scope="module")
def problem():
    return opt.Problem()


@pytest.fixture(scope="module")
def runs(problem):
    return [opt.maximize_roi(problem, x0) for x0 in STARTS]


def fp_ref(x):
    F = reference(x)
    return np.array([F[4] - 0.1 * F[3]])


def test_fp_gradient_vs_independent_fd(problem):
    """ROI's gradient is checked in test_estimate; this is the new F_P (cap) gradient."""
    x = np.array(opt.X_BASE)
    _, _, fp, gp = problem.evaluate(x)
    assert abs(fp - fp_ref(x)[0]) < 1e-10 * fp
    ref = central(fp_ref, x, 1e-4)[0]
    err = np.max(np.abs(gp - ref)) / np.max(np.abs(ref))
    print(f"dF_P/dx vs FD of fsolve model: {err:.1e}")
    assert err < 1e-6


def test_cache_does_not_alias_the_callers_array(problem):
    x = np.array(opt.X_BASE)
    problem.evaluate(x)
    x[3] += 1.0  # same array, new feed: must be re-solved, not served from the cache
    _, _, fp, _ = problem.evaluate(x)
    assert abs(fp - fp_ref(x)[0]) < 1e-10 * fp


def test_every_start_reaches_the_published_optimum(problem, runs):
    for x0, (x, roi, res) in zip(STARTS, runs):
        _, _, fp, _ = problem.evaluate(x)
        print(f"start {x0} -> ROI {roi:.5f} ({res.nit} it), F_P {fp:.4f}")
        assert res.success
        assert abs(roi - wo.ROI_PUBLISHED) < 0.05 and roi >= wo.ROI_PUBLISHED_TRF
        assert np.all(x >= opt.LB - 1e-9) and np.all(x <= opt.UB + 1e-9)  # (S52), (AN6)
        assert 0 <= fp <= wo.F_P_MAX * (1 + 1e-8)  # the cap


def test_optimum_is_the_same_ray_and_stationary(problem, runs):
    """ROI is flat along the common scale, so compare scale-free ratios and KKT (§ 4.6)."""
    ref = np.array(wo.X_OPT)
    for x, roi, _ in runs:
        ratios = np.array([x[1], x[2], x[3] / x[0], x[4] / x[0]])
        want = np.array([ref[1], ref[2], ref[3] / ref[0], ref[4] / ref[0]])
        err = np.max(np.abs(ratios - want) / want)
        res, lam = opt.kkt(problem, x)
        print(f"ratios {err:.1e}, KKT {res:.1e}, active {list(lam)}")
        assert err < 1e-3
        assert res < 1e-5 and all(v > -1e-6 for v in lam.values())


def test_scaled_to_the_cap_equals_x_opt_with_a_zero_multiplier(problem, runs):
    """Fix the scale (F_P at its cap, as X_OPT) and compare pointwise.

    The cap is active but degenerate: ROI is flat along the scale, so its multiplier is zero.
    """
    x, _, _ = runs[0]
    _, _, fp, _ = problem.evaluate(x)
    c = wo.F_P_MAX / fp
    xs = x * np.array([c, 1, 1, c, c])
    ref = np.array(wo.X_OPT)
    err = np.max(np.abs(xs - ref) / ref)
    res, lam = opt.kkt(problem, xs)
    print(f"pointwise vs X_OPT {err:.1e}, KKT {res:.1e}, multiplier {lam}")
    assert err < 1e-3
    assert res < 1e-5 and abs(lam["cap"]) * wo.F_P_MAX / wo.ROI_PUBLISHED < 1e-5
