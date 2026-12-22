"""Streams and unit-operation residuals (docs/SPEC.md § 4). SI units (§ 1)."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

from eoflow.components import Components
from eoflow.flash import flash_h, flash_pt
from eoflow.thermo import h_ig


@partial(jax.tree_util.register_dataclass, data_fields=["T", "P", "n"], meta_fields=[])
@dataclass(frozen=True)
class Stream:
    """A material stream: T [K], P [Pa], component molar flows n [mol/s] (§ 4.1)."""

    T: jax.Array
    P: jax.Array
    n: jax.Array

    @property
    def F(self):
        return jnp.sum(self.n)

    @property
    def z(self):
        # Zero flow has no composition: uniform placeholder, with a finite gradient (§ 4.1).
        F = self.F
        Fs = jnp.where(F > 0, F, 1.0)
        return jnp.where(F > 0, self.n / Fs, 1.0 / self.n.size)


@dataclass(frozen=True, eq=False)
class PropertyModel:
    """An enthalpy model `h(stream) -> W` with the components it assumes and, optionally, the
    matching flash `flash(T, P, z) -> FlashResult` (§ 3.3, § 4.1).

    Calling the model evaluates `h`, so it works wherever an enthalpy callable does. Assembly
    uses `comps` to check stream sizes and the component order of units before tracing
    (§ 4.3); `flash_drum` uses `flash` when its parameters name no flash of their own.
    """

    comps: Components
    h: Callable
    flash: Callable | None = None
    kij: jax.Array | None = None  # interaction parameters behind `flash`, if any

    def __call__(self, s):
        return self.h(s)


def pr_model(comps, kij=None):
    """Enthalpy flow [W] of a stream by PT flash and Peng-Robinson enthalpy (§ 3.3-3.5, § 4.1)."""

    def h(s):
        z = s.z
        r = flash_pt(s.T, s.P, z, comps, kij)
        H = s.F * flash_h(s.T, s.P, z, r, comps, kij)
        # A failed flash gives NaN so an outer solve rejects the point; zero flow stays 0 (§ 4.1).
        return jnp.where(r.converged | (s.F == 0), H, jnp.nan)

    return PropertyModel(comps, h, partial(flash_pt, comps=comps, kij=kij), kij)


def ideal_gas_model(comps):
    """Enthalpy flow [W] of an ideal-gas stream (§ 3.4, § 4.1). Has no flash."""
    return PropertyModel(comps, lambda s: jnp.dot(s.n, h_ig(s.T, comps)))


def _copy(src, dst, f=1.0):
    """n_dst = f n_src, T and P equal: nc + 2 equations."""
    return jnp.concatenate([dst.n - f * src.n, jnp.stack([dst.T - src.T, dst.P - src.P])])


def mixer(ins, outs, p, h):
    """Adiabatic mixer; outlet P is the lowest inlet P (§ 4.2)."""
    (o,) = outs
    return jnp.concatenate([
        o.n - sum(s.n for s in ins),
        jnp.stack([o.P - jnp.min(jnp.stack([s.P for s in ins])),
                   h(o) - sum(h(s) for s in ins)]),
    ])  # fmt: skip


def splitter(ins, outs, p, h=None):
    """Stream divider: outlet k gets fraction s[k] of the inlet, the last the rest (§ 4.2)."""
    (i,) = ins
    s = jnp.atleast_1d(p["s"])
    fr = jnp.concatenate([s, 1.0 - jnp.sum(s, keepdims=True)])
    return jnp.concatenate([_copy(i, o, f) for o, f in zip(outs, fr)])


def separator(ins, outs, p, h=None):
    """Component splitter: outs[0] gets fraction xi[c] of component c; both at inlet T, P (§ 4.2).

    ponytail: no energy balance (idealized separation), as the Williams-Otto separators need.
    """
    (i,) = ins
    xi = p["xi"]
    return jnp.concatenate([_copy(i, outs[0], xi), _copy(i, outs[1], 1.0 - xi)])


def heater(ins, outs, p, h):
    """Heater or cooler: duty Q [W] (> 0 into the unit), pressure drop dP [Pa] (§ 4.2)."""
    (i,), (o,) = ins, outs
    return jnp.concatenate([
        o.n - i.n,
        jnp.stack([o.P - i.P + p.get("dP", 0.0), h(o) - h(i) - p["Q"]]),
    ])  # fmt: skip


def _drum_flash(p, h):
    """The drum's flash: p["flash"], else flash_pt with p["comps"], else the model's flash."""
    if "flash" in p:
        return p["flash"]
    if "comps" in p:
        return partial(flash_pt, comps=p["comps"], kij=p.get("kij"))
    return getattr(h, "flash", None)


def _same_kij(a, b, n):
    a, b = (jnp.zeros((n, n)) if k is None else jnp.asarray(k) for k in (a, b))
    try:
        return a.shape == b.shape and bool(jnp.array_equal(a, b))
    except jax.errors.ConcretizationTypeError:
        raise ValueError("flash_drum kij is traced and cannot be checked against the property "
                         "model's kij: omit the drum's comps and kij to use the model's flash") from None  # fmt: skip


def _check_drum(p, h):
    """Before tracing (§ 4.3): the drum needs a flash, consistent with a PR model's own."""
    if _drum_flash(p, h) is None:
        raise ValueError("flash_drum needs a flash: put 'comps' (and 'kij') or 'flash' in p, "
                         "or use a property model with a flash such as pr_model")  # fmt: skip
    model_flash = getattr(h, "flash", None)
    is_pr = isinstance(model_flash, partial) and model_flash.func is flash_pt  # § 4.3: PR only
    if "comps" in p and "flash" not in p and is_pr:
        n = len(p["comps"].names)
        if not _same_kij(p.get("kij"), h.kij, n):
            raise ValueError("flash_drum kij differs from the property model's kij")


def flash_drum(ins, outs, p, h):
    """Vapour-liquid drum: outs = (vapour, liquid) at drum T and P = P_in - dP, duty Q (§ 4.2).

    The split is a PT flash of the feed at the vapour outlet's T and P (`p["flash"]`, else
    `flash_pt` with `p["comps"]` and `p["kij"]`, else the property model's flash), so one-phase
    feeds give a zero-flow outlet instead of an infeasible equilibrium equation. A failed flash
    makes the flow rows NaN, so an outer Newton or optimizer rejects the point.
    """
    (i,), (v, liq) = ins, outs
    r = _drum_flash(p, h)(v.T, v.P, i.z)
    flows = jnp.concatenate([v.n - i.F * r.beta * r.y, liq.n - i.F * (1.0 - r.beta) * r.x])
    return jnp.concatenate([
        jnp.where(r.converged | (i.F == 0), flows, jnp.nan),
        jnp.stack([liq.T - v.T, v.P - i.P + p.get("dP", 0.0), liq.P - v.P,
                   h(v) + h(liq) - h(i) - p["Q"]]),
    ])  # fmt: skip


flash_drum.check = _check_drum


def _generation(p, s):
    """Species production [mol/s] in a mixed volume at the state `s` (§ 4.2)."""
    rx = p.get("reactions")
    if rx is None:
        return p["V"] * (p["nu"].T @ p["rate"](s))
    return p[_AMOUNT[rx.per]] * rx.source(s, p.get("k"))


_AMOUNT = {"m3": "V", "kg": "W"}


def _check_cstr(p, h):
    rx = p.get("reactions")
    if rx is None:
        return
    if "nu" in p or "rate" in p:
        raise ValueError("cstr takes either 'reactions' or 'nu' and 'rate', not both")
    if _AMOUNT[rx.per] not in p or len(p.keys() & {"V", "W"}) > 1:
        need = {"m3": "the volume 'V' [m3]", "kg": "the catalyst mass 'W' [kg]"}[rx.per]
        raise ValueError(f"the reaction rates are per {rx.per}, so cstr needs {need} only")
    if "k" in p:
        rx.parameters(p["k"])


def cstr(ins, outs, p, h):
    """Steady CSTR: n_out = n_in + V nuᵀ rate(out), duty Q, pressure drop dP (§ 4.2).

    The kinetics are a `Reactions` set in p["reactions"], with V [m³] or, for rates per kg of
    catalyst, W [kg]; p["k"] replaces its kinetic parameters. Alternatively they are p["nu"] and
    p["rate"], rate(stream) -> (n_rxn,) mol/(m³ s). Rates are at outlet conditions; heat of
    reaction is in h through the elements enthalpy reference (§ 3.1).
    """
    (i,), (o,) = ins, outs
    gen = _generation(p, o)
    return jnp.concatenate([
        o.n - i.n - gen,
        jnp.stack([o.P - i.P + p.get("dP", 0.0), h(o) - h(i) - p["Q"]]),
    ])  # fmt: skip


cstr.check = _check_cstr


def cstr_holdup(ins, outs, p, h, M):
    """Holdup form of `cstr` for dynamics (§ 4.5): returns (dM/dt, algebraic residual).

    M are component holdups [mol]; the outlet has the holdup's composition and a total flow
    that keeps the total holdup constant (perfect level control), so at dM/dt = 0 this is
    the steady `cstr`. The volume V in the rate term is unchanged.
    ponytail: energy stays quasi-steady (no enthalpy holdup); add one if a transient needs
    thermal inertia.
    """
    (i,), (o,) = ins, outs
    gen = _generation(p, o)
    F_out = i.F + jnp.sum(gen)
    g = jnp.concatenate([
        o.n - F_out * M / jnp.sum(M),
        jnp.stack([o.P - i.P + p.get("dP", 0.0), h(o) - h(i) - p["Q"]]),
    ])  # fmt: skip
    return i.n - o.n + gen, g
