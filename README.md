# eoflow

eoflow is a JAX package for equation-oriented process simulation. Connect mixers, reactors, separators and other unit operations with named streams, then solve their material and energy balances together. Recycle loops can also be solved sequentially with Wegstein acceleration.

[![Williams–Otto recycle flowsheet and product flow after a 10% increase in feed B](docs/williams-otto-step-poster.jpg)](docs/williams-otto-step.mp4)

[Watch the 7-second demo](docs/williams-otto-step.mp4). After feed B increases, product flow spikes, dips, then settles at a higher rate.

## Quick start

```sh
pip install git+https://github.com/arfazeli/eoflow
```

Mix two streams of the same fluid at constant molar heat capacity. The outlet starts from a temperature guess of 310 K.

```python
import jax.numpy as jnp
from eoflow import Stream, Unit, mixer, solve_steady

streams = {
    "cold": Stream(T=300.0, P=1e5, n=jnp.array([2.0])),  # mol/s
    "hot": Stream(T=360.0, P=1e5, n=jnp.array([1.0])),
    "out": Stream(T=310.0, P=1e5, n=jnp.array([3.0])),
}
units = [Unit("mix", mixer, ("cold", "hot"), ("out",))]


def enthalpy_flow(s):
    return 30.0 * s.F * s.T  # W, with Cp = 30 J/(mol K)


solved, _, info = solve_steady(streams, units, [], enthalpy_flow)
assert info.converged
print(float(solved["out"].T))  # 320.0 K
```

For repeated solves, prepare the flowsheet once and pass only the changed feeds. A previous stream solution can supply the outlet guesses.

```python
from eoflow import Flowsheet, prepare_steady

solve = prepare_steady(Flowsheet(streams, units, [], enthalpy_flow))
baseline, _, info = solve()
assert info.converged
warmer = Stream(T=390.0, P=1e5, n=jnp.array([1.0]))
solved, _, info = solve({"hot": warmer}, guess=baseline)
assert info.converged
print(float(solved["out"].T))  # 330.0 K
```

To add a unit with your own equations, pass its residual function to `Unit`. The [custom cooler example](examples/custom_unit.py) adds heat loss and a bypass using only JAX and public `eoflow` imports. From the repository root, run `python -m examples.custom_unit` in an environment with JAX. The [flowsheet API](docs/SPEC.md#4-flowsheet-api) describes port order, specifications and initial guesses. For equipment with internal profiles, the [cooled tube example](examples/cooled_tube.py) uses one function for both the steady and the dynamic solve.

For nonideal mixtures, eoflow provides Peng–Robinson thermodynamics and flashes at fixed pressure and either temperature or enthalpy. For dynamics, its variable-order BDF integrator solves stiff ODEs and index-1 DAEs, including flowsheets with reactor holdup. It supports forward-mode parameter sensitivities. [Solver examples](examples/) · [Equations and limitations](docs/SPEC.md)

## Verification and development

At the Williams–Otto reference operating point, eoflow gives **121.109% ROI** against the published **121.1%**. The feed-step trajectory is checked against an independent SciPy Radau solve, phase equilibrium against `thermo`, and the integrator against the Bari test set and SUNDIALS IDAS.

```sh
uv sync
uv run pytest -q                         # fast suite
uv run pytest -q -m "slow or not slow"   # full suite
uv run python notebooks/03_flowsheet.py  # regenerate the flowsheet verification report
```

[MIT License](LICENSE)
