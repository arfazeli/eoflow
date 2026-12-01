import jax.numpy as jnp

import eoflow  # noqa: F401  (import enables float64)


def test_float64_enabled():
    assert jnp.ones(1).dtype == jnp.float64
