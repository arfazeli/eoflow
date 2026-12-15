"""Williams-Otto economic optimization (docs/SPEC.md § 5.3).

maximize ROI(x) (S46) over x = (V, T, eta, F_A, F_B) subject to the bounds of S52 and AN6 and
the product cap F_P <= 4.763. SLSQP (SciPy, a dev dependency) with exact gradients from the
adjoint `steady_grad` (§ 5.1). The steady state is re-solved by Newton warm-started from the
last converged state (the uniform guess has cond(J) ~ 1e17, § 5.1).
"""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from benchmarks import williams_otto as wo
from eoflow.estimate import steady_grad
from eoflow.newton import newton

X_BASE = (0.06, 6.3, 0.2, 20.0, 40.0)  # interior point where the base state is converged
LB = np.array([0.03, 5.8, 0.0, 1.0, 1.0])  # (S52), feed bounds (AN6)
UB = np.array([0.1, 6.8, 1.0, np.inf, np.inf])
NEWTON = {"rtol": 1e-12, "atol": 1e-13}


class Problem:
    """ROI and F_P with gradients along the converged steady state."""

    def __init__(self):
        self.residual, u0, self.unpack = wo.decision_problem(X_BASE)
        x0 = jnp.asarray(X_BASE, jnp.float64)
        self.u_base, info = newton(self.residual, u0, (x0,), **NEWTON)
        assert bool(info.converged)
        self.u = self.u_base
        self.n_solves = 0
        self._cache = (None, None)

        def roi(u, x):
            return wo.roi_x(self.unpack, u, x)

        def fp(u, x):
            return self.unpack(u, x)["prod"].F

        @jax.jit
        def derivs(u, x):
            return steady_grad(roi, self.residual, u, x), steady_grad(fp, self.residual, u, x)

        self._derivs = derivs

    def _solve(self, u0, x):
        u, info = newton(self.residual, u0, (jnp.asarray(x),), **NEWTON)
        self.n_solves += 1
        S = self.unpack(u, jnp.asarray(x))
        # Newton from a distant state can land on a root with negative flows (F_P < 0).
        physical = min(float(jnp.min(s.n)) for s in S.values()) >= -1e-9
        return u, bool(info.converged) and physical

    def state(self, x):
        """(u, ok): the physical steady state at x.

        Newton from the last state, then from the base state, then by continuation from the
        base state along the segment to x (`ok` is False if all fail).
        """
        x = np.array(x, float)  # a copy: the cache key must not alias the caller's array
        key, val = self._cache
        if key is not None and np.array_equal(key, x):
            return val
        u, ok = self._solve(self.u, x)
        if not ok:
            u, ok = self._solve(self.u_base, x)
        if not ok:
            xb, u = np.array(X_BASE), self.u_base
            for t in np.linspace(0, 1, 11)[1:]:
                u, ok = self._solve(u, xb + t * (x - xb))
                if not ok:
                    break
        if ok:
            self.u = u
        val = (u, ok)
        self._cache = (x, val)
        return val

    def evaluate(self, x):
        """(ROI, grad ROI, F_P, grad F_P) at x; NaN if no steady state converged."""
        u, ok = self.state(x)
        if not ok:
            return np.nan, np.full(5, np.nan), np.nan, np.full(5, np.nan)
        (r, gr), (p, gp) = self._derivs(u, jnp.asarray(x))
        return float(r), np.asarray(gr), float(p), np.asarray(gp)


def maximize_roi(problem, x0, **kw):
    """SLSQP from x0 on the variables scaled by x0; returns (x, ROI, scipy result)."""
    s = np.asarray(x0, float)

    def f(z):
        r, g, _, _ = problem.evaluate(z * s)
        return -r, -g * s

    cap = {"type": "ineq",
           "fun": lambda z: wo.F_P_MAX - problem.evaluate(z * s)[2],
           "jac": lambda z: -problem.evaluate(z * s)[3] * s}  # fmt: skip
    pos = {"type": "ineq",  # product flow >= 0: eta -> 1 empties the recycle and F_P < 0
           "fun": lambda z: problem.evaluate(z * s)[2],
           "jac": lambda z: problem.evaluate(z * s)[3] * s}  # fmt: skip
    res = minimize(f, np.ones(5), jac=True, method="SLSQP", constraints=[cap, pos],
                   bounds=list(zip(LB / s, UB / s)), options={"maxiter": 200, "ftol": 1e-12, **kw})  # fmt: skip
    x = res.x * s
    return x, problem.evaluate(x)[0], res


def kkt(problem, x, tol=1e-6):
    """Stationarity residual of max ROI at x and the multipliers of the active constraints.

    Active: bounds within `tol` (relative) and the F_P cap. Solves grad ROI = sum_i lam_i a_i
    in least squares over the active gradients a_i (bound: e_j or -e_j; cap: grad F_P) and
    returns (||(grad ROI - A lam) * x||_2 / ROI, {name: lam}); lam >= 0 at a maximum. The
    residual is the relative ROI change per relative change of each variable.
    """
    r, g, fp, gp = problem.evaluate(x)
    cols, names = [], []
    for j in range(5):
        if abs(x[j] - LB[j]) <= tol * max(1.0, abs(LB[j])):
            cols.append(-np.eye(5)[j]), names.append(f"lb{j}")
        if np.isfinite(UB[j]) and abs(x[j] - UB[j]) <= tol * max(1.0, abs(UB[j])):
            cols.append(np.eye(5)[j]), names.append(f"ub{j}")
    if abs(fp - wo.F_P_MAX) <= tol * wo.F_P_MAX:
        cols.append(gp), names.append("cap")
    A = np.stack(cols, axis=1) if cols else np.zeros((5, 0))
    lam = np.linalg.lstsq(A, g, rcond=None)[0]
    return float(np.linalg.norm((g - A @ lam) * x) / abs(r)), dict(zip(names, lam))
