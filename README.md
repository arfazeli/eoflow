# eoflow

Stiff ODE and index-1 DAE integrator in JAX. Jit-compiled, and differentiable with `jax.jacfwd` for parameter sensitivities.

```
pip install git+https://github.com/arfazeli/eoflow
```

## Example

```python
import jax
import jax.numpy as jnp
from eoflow import bdf


def robertson(t, y, k):  # 2 differential rows, then 1 algebraic row (0 = g)
    return jnp.array(
        [
            -k[0] * y[0] + k[2] * y[1] * y[2],
            k[0] * y[0] - k[2] * y[1] * y[2] - k[1] * y[1] ** 2,
            y[0] + y[1] + y[2] - 1.0,
        ]
    )


y0, k = jnp.array([1.0, 0.0, 0.0]), jnp.array([0.04, 3e7, 1e4])
sol = bdf(robertson, 0.0, y0, 40.0, k, n_diff=2, rtol=1e-8, atol=1e-12)
dy_dk = jax.jacfwd(lambda k: bdf(robertson, 0.0, y0, 40.0, k, n_diff=2, rtol=1e-8, atol=1e-12).y)(k)
```

More in `examples/`.

## Features

- Variable-step, variable-order BDF (orders 1–5) for stiff ODEs and semi-explicit index-1 DAEs.
- Forward-mode sensitivities through the solver.
- Damped Newton with Jacobian reuse, and consistent initialization of algebraic states.
- One compiled `lax.while_loop`: changing tolerances, parameters or end time does not recompile.

Details in [docs/SPEC.md](docs/SPEC.md).

## Verification

Tested against the Bari stiff test set, SUNDIALS IDAS, SciPy, closed-form solutions and finite differences. Accuracy is comparable to IDAS and SciPy at the same tolerance; run time is about twice IDAS's and more than ten times faster than SciPy's BDF.

![Accuracy against run time](docs/work_precision.png)

## Limitations

- Error is controlled per step, so the global error can exceed the tolerance.
- Returns the solution at the end time only (use `jax.vmap` over the end time for curves).
- Dense linear algebra.

## Development

```
uv sync
uv run pytest -q
```

## License

MIT
