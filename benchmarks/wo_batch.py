"""Williams-Otto kinetics in an isothermal batch: synthetic estimation problem (docs/SPEC.md § 5.2).

Mass fractions x = (A, B, C, E, P, G), constant mass: dx/dt = NU^T r with r = (k1 xA xB,
k2 xB xC, k3 xP xC) as in `williams_otto.rate`. Source units (the § 4.6 exception): t in hours,
T in hundreds of degrees R.

Parameters theta = (ln k1_ref, ln k2_ref, ln k3_ref, b1, b2, b3) with
k_i(T) = exp(theta_i) exp(-b_i (1/T - 1/T_ref)), T_ref the mean run temperature: centring the
Arrhenius form at T_ref removes most of the a_i-b_i correlation of k_i = a_i exp(-b_i/T).
"""

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.williams_otto import A_K, B_K, NU
from eoflow.bdf import bdf

T_RUNS = (6.0, 6.5, 7.0)  # hundreds of degrees R
T_REF = sum(T_RUNS) / len(T_RUNS)
X0 = (0.4, 0.6, 0.0, 0.0, 0.0, 0.0)
N_T = 8  # observation times per run
SIGMA = 0.002  # noise standard deviation per observed mass fraction
THETA_TRUE = jnp.concatenate([jnp.log(A_K) - B_K / T_REF, B_K])


def k_of(theta, T):
    return jnp.exp(theta[:3] - theta[3:] * (1.0 / T - 1.0 / T_REF))


def rhs(t, x, p):
    theta, T = p
    xA, xB, xC, _, xP, _ = x
    return NU.T @ (k_of(theta, T) * jnp.array([xA * xB, xB * xC, xP * xC]))


def times(T):
    """N_T times log-spaced over [0.2, 20] / k1(T) hours at the true k1."""
    k1 = float(k_of(np.asarray(THETA_TRUE), T)[0])
    return np.geomspace(0.2, 20.0, N_T) / k1


T_OBS = np.stack([times(T) for T in T_RUNS])  # (3, N_T), hours


def predict(theta, rtol=1e-8, atol=1e-10):
    """Mass fractions at T_OBS, flattened run by run: shape (3 * N_T * 6,).

    The integrator restarts at each observation time (bdf returns the end state only).
    """

    def run(T, ts):
        def step(x, t01):
            r = bdf(rhs, t01[0], x, t01[1], (theta, T), rtol=rtol, atol=atol)
            return r.y, (r.y, r.success)

        t01 = jnp.stack([jnp.concatenate([jnp.zeros(1), ts[:-1]]), ts], 1)
        _, (xs, ok) = jax.lax.scan(step, jnp.asarray(X0, jnp.float64), t01)
        return jnp.where(jnp.all(ok), xs, jnp.nan)

    out = [run(jnp.float64(T), jnp.asarray(ts)) for T, ts in zip(T_RUNS, T_OBS)]
    return jnp.concatenate([o.ravel() for o in out])
