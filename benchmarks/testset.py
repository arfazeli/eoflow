"""Stiff ODE/DAE test problems with reference solutions (docs/SPEC.md § 2.1).

Source: Bari IVP test set release 2.4, F. Mazzia and C. Magherini (2008),
https://archimede.uniba.it/~testset/. Reference values copied from the problem reports.
"""

from collections.abc import Callable
from dataclasses import dataclass

import jax.numpy as jnp

import eoflow  # noqa: F401  (enables float64)


@dataclass(frozen=True)
class Problem:
    """M y' = rhs(t, y, p) with M = diag(1 x n_diff, 0 x rest). Holds a function: not a pytree."""

    name: str
    rhs: Callable
    y0: jnp.ndarray
    p: jnp.ndarray
    t0: float
    tf: float
    n_diff: int
    y_ref: jnp.ndarray


def _rober_rates(y, p):
    k1, k2, k3 = p
    return jnp.array(
        [
            -k1 * y[0] + k3 * y[1] * y[2],
            k1 * y[0] - k3 * y[1] * y[2] - k2 * y[1] ** 2,
            k2 * y[1] ** 2,
        ]
    )


def rober(t, y, p):
    return _rober_rates(y, p)


def rober_dae(t, y, p):
    return _rober_rates(y, p).at[2].set(y[0] + y[1] + y[2] - 1.0)


def vdpol(t, y, p):
    (mu,) = p
    return jnp.array([y[1], mu * (1.0 - y[0] ** 2) * y[1] - y[0]])


def hires(t, y, p):
    y1, y2, y3, y4, y5, y6, y7, y8 = y
    return jnp.array(
        [
            -1.71 * y1 + 0.43 * y2 + 8.32 * y3 + 0.0007,
            1.71 * y1 - 8.75 * y2,
            -10.03 * y3 + 0.43 * y4 + 0.035 * y5,
            8.32 * y2 + 1.71 * y3 - 1.12 * y4,
            -1.745 * y5 + 0.43 * y6 + 0.43 * y7,
            -280.0 * y6 * y8 + 0.69 * y4 + 1.71 * y5 - 0.43 * y6 + 0.69 * y7,
            280.0 * y6 * y8 - 1.81 * y7,
            -280.0 * y6 * y8 + 1.81 * y7,
        ]
    )


def akzo(t, y, p):
    k1, k2, k3, k4, K, klA, Ks, pCO2, H = p
    y1, y2, y3, y4, y5, y6 = y
    # Plain sqrt without clamping: y2 < 0 gives NaN, which the integrator treats as a failed step.
    s = jnp.sqrt(y2)
    r1 = k1 * y1**4 * s
    r2 = k2 * y3 * y4
    r3 = k2 / K * y1 * y5
    r4 = k3 * y1 * y4**2
    r5 = k4 * y6**2 * s
    fin = klA * (pCO2 / H - y2)
    return jnp.array(
        [
            -2.0 * r1 + r2 - r3 - r4,
            -0.5 * r1 - r4 - 0.5 * r5 + fin,
            r1 - r2 + r3,
            -r2 + r3 - 2.0 * r4,
            r2 - r3 + r5,
            Ks * y1 * y4 - y6,
        ]
    )


_A = jnp.array
_ROBER_P = _A([0.04, 3e7, 1e4])
_ROBER_REF = _A([0.2083340149701255e-07, 0.8333360770334713e-13, 0.9999999791665050])
_AKZO_P = _A([18.7, 0.58, 0.09, 0.42, 34.4, 3.3, 115.83, 0.9, 737.0])

PROBLEMS: dict[str, Problem] = {
    p.name: p
    for p in [
        Problem("rober", rober, _A([1.0, 0.0, 0.0]), _ROBER_P, 0.0, 1e11, 3, _ROBER_REF),
        Problem("rober_dae", rober_dae, _A([1.0, 0.0, 0.0]), _ROBER_P, 0.0, 1e11, 2, _ROBER_REF),
        Problem(
            "vdpol",
            vdpol,
            _A([2.0, 0.0]),
            _A([1e3]),
            0.0,
            2000.0,
            2,
            _A([0.1706167732170469e1, -0.8928097010248125e-3]),
        ),
        Problem(
            "hires",
            hires,
            _A([1.0, 0, 0, 0, 0, 0, 0, 0.0057]),
            jnp.zeros(0),
            0.0,
            321.8122,
            8,
            _A(
                [
                    0.7371312573325668e-3,
                    0.1442485726316185e-3,
                    0.5888729740967575e-4,
                    0.1175651343283149e-2,
                    0.2386356198831331e-2,
                    0.6238968252742796e-2,
                    0.2849998395185769e-2,
                    0.2850001604814231e-2,
                ]
            ),
        ),
        Problem(
            "akzo",
            akzo,
            _A([0.444, 0.00123, 0.0, 0.007, 0.0, 115.83 * 0.444 * 0.007]),
            _AKZO_P,
            0.0,
            180.0,
            5,
            _A(
                [
                    0.1150794920661702,
                    0.1203831471567715e-2,
                    0.1611562887407974,
                    0.3656156421249283e-3,
                    0.1708010885264404e-1,
                    0.4873531310307455e-2,
                ]
            ),
        ),
    ]
}
