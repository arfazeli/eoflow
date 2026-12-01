"""eoflow: stiff ODE/DAE integrator with forward sensitivities in JAX."""

import jax

# float64 must be enabled before the submodules create arrays (docs/SPEC.md § 1).
jax.config.update("jax_enable_x64", True)

from eoflow.bdf import BDFResult, bdf
from eoflow.newton import NewtonInfo, consistent_init, newton

__all__ = ["BDFResult", "NewtonInfo", "bdf", "consistent_init", "newton"]
