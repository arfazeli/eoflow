"""Parameter sensitivities of a DAE solution with `jax.jacfwd`.

Robertson's problem written as an index-1 DAE (the third equation is the mass balance
`y1 + y2 + y3 = 1`). The derivative of y(tf) with respect to the rate constants comes from
forward-mode differentiation through the integrator and is compared with central
finite differences. Run: `uv run python examples/sensitivities.py`.
"""

import jax
import jax.numpy as jnp

from eoflow import bdf


def robertson_dae(t, y, k):
    k1, k2, k3 = k
    return jnp.array(
        [
            -k1 * y[0] + k3 * y[1] * y[2],
            k1 * y[0] - k3 * y[1] * y[2] - k2 * y[1] ** 2,
            y[0] + y[1] + y[2] - 1.0,  # algebraic row
        ]
    )


y0 = jnp.array([1.0, 0.0, 0.0])
k = jnp.array([0.04, 3e7, 1e4])
tf = 40.0


def y_end(k, rtol=1e-8):
    return bdf(robertson_dae, 0.0, y0, tf, k, n_diff=2, rtol=rtol, atol=1e-12).y


S = jax.jacfwd(y_end)(k)  # shape (3 states, 3 parameters)

h = 1e-4 * k
fd = jnp.stack(
    [
        (y_end(k.at[j].add(h[j]), 1e-12) - y_end(k.at[j].add(-h[j]), 1e-12)) / (2 * h[j])
        for j in range(3)
    ],
    axis=1,
)
print("dy(tf)/dk from jacfwd:\n", S)
print(
    f"max relative difference to finite differences: {float(jnp.abs(S - fd).max() / jnp.abs(fd).max()):.1e}"
)
print(f"columns sum to zero (mass balance): {float(jnp.abs(S.sum(axis=0)).max()):.1e}")
