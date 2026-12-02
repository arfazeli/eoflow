"""eoflow: equation-oriented process simulation in JAX."""

import jax

# float64 must be enabled before the submodules create arrays (docs/SPEC.md § 1).
jax.config.update("jax_enable_x64", True)

from eoflow.bdf import BDFResult, bdf
from eoflow.components import Components, components
from eoflow.flash import FlashResult, flash_pt
from eoflow.newton import NewtonInfo, consistent_init, newton
from eoflow.thermo import cp_ig, h_ig, pr_ab, pr_h, pr_lnphi

__all__ = [
    "BDFResult",
    "Components",
    "FlashResult",
    "NewtonInfo",
    "bdf",
    "components",
    "consistent_init",
    "cp_ig",
    "flash_pt",
    "h_ig",
    "newton",
    "pr_ab",
    "pr_h",
    "pr_lnphi",
]
