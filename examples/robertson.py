"""Robertson's stiff kinetics: solution curves on t in [1e-6, 1e11].

`bdf` returns the state at `tf`, and `tf` is a traced argument, so `jax.vmap` solves for
many end times in one compiled call. Run: `uv run python examples/robertson.py`.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from eoflow import bdf


def robertson(t, y, k):
    k1, k2, k3 = k
    return jnp.array(
        [
            -k1 * y[0] + k3 * y[1] * y[2],
            k1 * y[0] - k3 * y[1] * y[2] - k2 * y[1] ** 2,
            k2 * y[1] ** 2,
        ]
    )


k = jnp.array([0.04, 3e7, 1e4])
y0 = jnp.array([1.0, 0.0, 0.0])
times = jnp.logspace(-6, 11, 60)


def solve(tf):
    return bdf(robertson, 0.0, y0, tf, k, rtol=1e-8, atol=jnp.array([1e-12, 1e-16, 1e-12]))


res = jax.vmap(solve)(times)
assert bool(res.success.all())
print(f"y(1e11) = {res.y[-1]}")
print(f"mass balance: max |y1 + y2 + y3 - 1| = {float(jnp.abs(res.y.sum(axis=1) - 1).max()):.1e}")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.semilogx(times, res.y[:, 0], label="$y_1$")
ax.semilogx(times, 1e4 * res.y[:, 1], label=r"$10^4\,y_2$")
ax.semilogx(times, res.y[:, 2], label="$y_3$")
ax.set_xlabel("t")
ax.set_ylabel("concentration")
ax.legend()
fig.tight_layout()
fig.savefig("examples/robertson.png", dpi=150)
print("wrote examples/robertson.png")
