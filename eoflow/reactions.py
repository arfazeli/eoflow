"""Reaction sets shared between reactors (docs/SPEC.md § 3.6). SI units (§ 1)."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from eoflow.components import ELEMENTS, Components
from eoflow.units import Stream

_PER = ("m3", "kg")
# Relative mass imbalance above which a reaction is rejected. Molar masses rounded to four
# digits leave about 1e-4.
_MASS_TOL = 1e-3


@jax.tree_util.register_pytree_node_class
class _ReadOnly(Mapping):
    """A read-only mapping that stays a JAX pytree, for snapshotted kinetic parameters."""

    def __init__(self, data):
        self._data = dict(data)

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __or__(self, other):  # KINETICS | {...} keeps working on a snapshot
        return self._data | dict(other)

    def __repr__(self):
        return repr(self._data)

    def tree_flatten(self):
        keys = tuple(sorted(self._data))  # the leaf order of a dict
        return tuple(self._data[k] for k in keys), keys

    @classmethod
    def tree_unflatten(cls, keys, values):
        return cls(zip(keys, values))


def _read_only(k):
    """A copy of the parameters `k` that cannot be edited in place."""
    if isinstance(k, Mapping):
        return _ReadOnly({name: _read_only(value) for name, value in k.items()})
    return jax.tree.map(lambda x: jnp.array(x, copy=True), k)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["nu", "k"],
    meta_fields=["species", "law", "per"],
)
@dataclass(frozen=True)
class Reactions:
    """Stoichiometry, rate law and kinetic parameters of a set of reactions (§ 3.6).

    Build one with `reactions`, which checks it.
    """

    species: tuple[str, ...]
    nu: jax.Array  # (n_rxn, n_species), negative for reactants
    law: Callable  # law(stream, k) -> (n_rxn,), mol/(s m3) or mol/(s kg)
    k: Any  # kinetic parameters, an array or a pytree of arrays
    per: str  # what the rates refer to: "m3" of reactor or "kg" of catalyst

    def parameters(self, k):
        """`k` as float64 arrays; ValueError unless it has the names and shapes of `self.k`."""
        k = _parameters(k)
        got, expected = (jax.tree.map(jnp.shape, x) for x in (k, self.k))
        if got != expected:
            raise ValueError(f"kinetic parameters have shapes {got}, the set has {expected}")
        return k

    def rates(self, s, k=None):
        """Reaction rates (n_rxn,) at the local state `s`; `k` replaces the stored parameters."""
        return self.law(s, self.k if k is None else self.parameters(k))

    def source(self, s, k=None):
        """Net production of each species, nuᵀ r, in the units of the rates."""
        return self.nu.T @ self.rates(s, k)


def _parameters(k):
    if isinstance(k, Mapping):
        return {name: _parameters(value) for name, value in k.items()}
    if isinstance(k, list | tuple):
        return jnp.asarray(k, jnp.float64)
    return jax.tree.map(lambda x: jnp.asarray(x, jnp.float64), k)


def _matrix(names, equations):
    nu = np.zeros((len(equations), len(names)))
    for j, eq in enumerate(equations):
        if not isinstance(eq, Mapping):
            raise TypeError(f"reaction {j}: must be a mapping {{species: coefficient}}")
        if unknown := [s for s in eq if s not in names]:
            raise ValueError(f"reaction {j}: unknown species {unknown}; known are {names}")
        for s, c in eq.items():
            nu[j, names.index(s)] = c
        if not np.all(np.isfinite(nu[j])) or not np.any(nu[j]):
            raise ValueError(f"reaction {j}: coefficients must be finite and not all zero")
    return nu


def _check_conservation(comps, nu):
    """Element balance where every participant has atom counts, and mass balance always."""
    atoms, M = np.asarray(comps.atoms), np.asarray(comps.M)
    for j, row in enumerate(nu):
        used = row != 0
        if np.all(atoms[used].sum(axis=1) > 0):
            off = row @ atoms
            scale = np.abs(row) @ atoms
            bad = {e: float(d) for e, d, a in zip(ELEMENTS, off, scale) if abs(d) > 1e-9 * a}
            if bad:
                raise ValueError(f"reaction {j} does not conserve elements: net atoms {bad}")
        off = float(row @ M)
        if abs(off) > _MASS_TOL * float(np.abs(row) @ M) / 2:
            raise ValueError(f"reaction {j} does not conserve mass: net {off:.3g} kg/mol")


def reactions(species, equations, law, k, per="m3"):
    """A checked `Reactions` set (§ 3.6).

    `species` is a `Components` set or a sequence of names, in the order of `Stream.n`.
    `equations` holds one mapping {species: coefficient} per reaction, negative for reactants.
    `law(stream, k)` returns the (n_rxn,) rates at the local T, P and composition, per `per`:
    "m3" of reactor or "kg" of catalyst. `k` is a number, an array or sequence of numbers, or a
    mapping of arrays. A `Components` set also gives the data to check that
    each reaction conserves elements and mass; names alone do not.
    """
    comps = species if isinstance(species, Components) else None
    if isinstance(species, str):
        raise TypeError("species must be a Components set or a sequence of names")
    names = tuple(comps.names if comps is not None else species)
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate species names in {names}")
    if per not in _PER:
        raise ValueError(f"per must be one of {_PER}, got {per!r}")
    equations = tuple(equations)
    if not equations:
        raise ValueError("a reaction set needs at least one reaction")
    nu = _matrix(names, equations)
    if comps is not None:
        _check_conservation(comps, nu)
    k = _parameters(k)
    s = Stream(jnp.float64(300.0), jnp.float64(1e5), jnp.ones(len(names)))
    shape = getattr(jax.eval_shape(law, s, k), "shape", None)
    if shape != (len(nu),):
        raise ValueError(f"the rate law returns shape {shape}, expected {(len(nu),)}: one rate "
                         "per reaction")  # fmt: skip
    return Reactions(names, jnp.asarray(nu), law, k, per)
