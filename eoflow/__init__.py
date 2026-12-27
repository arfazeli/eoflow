"""eoflow: equation-oriented process simulation in JAX."""

import jax

# float64 must be enabled before the submodules create arrays (docs/SPEC.md § 1).
jax.config.update("jax_enable_x64", True)

from eoflow import sabatier
from eoflow.bdf import BDFResult, bdf
from eoflow.components import Component, Components, components
from eoflow.continuation import Branch, continuation, growth_rate
from eoflow.estimate import LMInfo, fisher_ci, implicit_jacobian, levenberg_marquardt, steady_grad
from eoflow.flash import FlashResult, flash_pt
from eoflow.flowsheet import (
    Diagnosis,
    Flowsheet,
    Spec,
    Unit,
    assemble,
    assemble_dynamic,
    diagnose,
    prepare_steady,
    solve_sequential,
    solve_steady,
)
from eoflow.newton import NewtonInfo, consistent_init, newton
from eoflow.packed_bed import bed_report, bed_streams, bed_unit, bed_widths, packed_bed
from eoflow.reactions import Reactions, reactions
from eoflow.thermo import cp_ig, h_ig, pr_ab, pr_h, pr_lnphi
from eoflow.units import (
    PropertyModel,
    Stream,
    cstr,
    flash_drum,
    heater,
    ideal_gas_model,
    mixer,
    pr_model,
    separator,
    splitter,
)

__all__ = [
    "BDFResult",
    "Branch",
    "Component",
    "Components",
    "Diagnosis",
    "FlashResult",
    "Flowsheet",
    "LMInfo",
    "NewtonInfo",
    "PropertyModel",
    "Reactions",
    "Spec",
    "Stream",
    "Unit",
    "assemble",
    "assemble_dynamic",
    "bdf",
    "bed_report",
    "bed_streams",
    "bed_unit",
    "bed_widths",
    "components",
    "consistent_init",
    "continuation",
    "cp_ig",
    "cstr",
    "diagnose",
    "fisher_ci",
    "flash_drum",
    "flash_pt",
    "growth_rate",
    "h_ig",
    "heater",
    "ideal_gas_model",
    "implicit_jacobian",
    "levenberg_marquardt",
    "mixer",
    "newton",
    "packed_bed",
    "pr_ab",
    "pr_h",
    "pr_lnphi",
    "pr_model",
    "prepare_steady",
    "reactions",
    "sabatier",
    "separator",
    "solve_sequential",
    "solve_steady",
    "splitter",
    "steady_grad",
]
