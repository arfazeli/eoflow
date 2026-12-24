"""Flowsheets: EO assembly and steady solve, sequential-modular solve, dynamics (SPEC § 4.3-4.5)."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from numbers import Number
from types import MappingProxyType

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from eoflow.newton import newton
from eoflow.reactions import Reactions, _check_conservation, _read_only
from eoflow.units import Stream


@dataclass(frozen=True)
class Unit:
    """A unit in a flowsheet: residual `fn` (§ 4.2) on named inlet and outlet streams.

    `free` are keys of `p` that are unknowns (their value in `p` is the initial guess).
    `dyn` is the unit's holdup form for dynamic simulation (§ 4.5), None for algebraic units.
    `states` maps the unit's internal differential states to their values or initial guesses
    (§ 4.8). `fn` is then `fn(ins, outs, p, h, x) -> (dx/dt, g)` for steady and dynamic solves.
    """

    name: str
    fn: Callable
    ins: tuple[str, ...]
    outs: tuple[str, ...]
    p: Mapping = field(default_factory=dict)
    free: tuple[str, ...] = ()
    dyn: Callable | None = None
    states: Mapping = field(default_factory=dict)


@dataclass(frozen=True)
class Spec:
    """One equation `stream.var = value`; var is "T", "P", "F" or a component index."""

    stream: str
    var: str | int
    value: float


def _snapshot(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _snapshot(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(map(_snapshot, value))
    if isinstance(value, Reactions):
        return replace(value, k=_read_only(value.k))
    if callable(value) or isinstance(value, Number):
        return value
    if isinstance(value, jax.Array) or hasattr(value, "__array__"):
        return jnp.array(value, copy=True)
    return jax.tree.map(
        lambda leaf: leaf if leaf is value else _snapshot(leaf),
        value,
        is_leaf=lambda leaf: isinstance(leaf, (Mapping, list)),
    )


@dataclass(frozen=True)
class Flowsheet:
    """Fixed flowsheet topology, models and default inputs (§ 4.3)."""

    streams: Mapping[str, Stream]
    units: tuple[Unit, ...]
    specs: tuple[Spec, ...]
    h: Callable

    def __post_init__(self):
        streams = {
            name: Stream(*(jnp.array(x, dtype=jnp.float64, copy=True) for x in (s.T, s.P, s.n)))
            for name, s in self.streams.items()
        }
        units = tuple(
            replace(u, ins=tuple(u.ins), outs=tuple(u.outs), p=_snapshot(u.p), free=tuple(u.free),
                    states=_snapshot(u.states))
            for u in self.units
        )  # fmt: skip
        specs = tuple(replace(sp, value=_snapshot(sp.value)) for sp in self.specs)
        object.__setattr__(self, "streams", MappingProxyType(streams))
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "specs", specs)


def _spec_value(s, var):
    if var == "F":
        return s.F
    if isinstance(var, int):
        return s.n[var]
    return getattr(s, var)


def _ports(units):
    """({stream: producer}, {stream: consumer}); a stream has at most one of each (§ 4.3).

    A stream used twice as an inlet would be counted twice and create material; a branch
    needs an explicit splitter.
    """
    producer, consumer = {}, {}
    for u in units:
        for k, s in enumerate(u.outs):
            if s in producer:
                raise ValueError(
                    f"stream {s!r} is outlet {producer[s]} and outlet {u.name}.out[{k}]"
                )
            producer[s] = f"{u.name}.out[{k}]"
        for k, s in enumerate(u.ins):
            if s in consumer:
                raise ValueError(f"stream {s!r} is inlet {consumer[s]} and inlet {u.name}.in[{k}]; "
                                 "use a splitter to branch a stream")  # fmt: skip
            consumer[s] = f"{u.name}.in[{k}]"
    return producer, consumer


def _check_model(streams, units, h):
    """Component order and unit capabilities against the property model, before tracing."""
    comps = getattr(h, "comps", None)
    if comps is not None:
        nc = len(comps.names)
        for name, s in streams.items():
            if jnp.shape(s.n) != (nc,):
                raise ValueError(f"stream {name!r} has {jnp.size(s.n)} component flows; the "
                                 f"property model has {nc} components {comps.names}")  # fmt: skip
        for u in units:
            own = u.p.get("comps")
            if own is not None and tuple(own.names) != tuple(comps.names):
                raise ValueError(f"unit {u.name!r}: components {own.names} do not match the "
                                 f"property model's {comps.names} (same names, same order)")  # fmt: skip
    for u in units:
        rx = u.p.get("reactions")
        if isinstance(rx, Reactions):
            if comps is not None and rx.species != tuple(comps.names):
                raise ValueError(f"unit {u.name!r}: reaction species {rx.species} do not match the "
                                 f"property model's {comps.names} (same names, same order)")  # fmt: skip
            # The set may have been checked against other component data, or against none.
            data = () if comps is None else (rx.nu, comps.M, comps.atoms)
            if data and not any(isinstance(x, jax.core.Tracer) for x in data):
                try:
                    _check_conservation(comps, np.asarray(rx.nu))
                except ValueError as e:
                    raise ValueError(f"unit {u.name!r}: {e}") from None
            # A coolant may have other components, so one matching stream per side is enough.
            for side in (u.ins, u.outs):
                sizes = {k: jnp.size(streams[k].n) for k in side}
                if sizes and len(rx.species) not in sizes.values():
                    raise ValueError(f"unit {u.name!r}: component flows per stream {sizes}; the "
                                     f"reactions have species {rx.species}")  # fmt: skip
        check = getattr(u.fn, "check", None)
        if check is not None:
            try:
                check(u.p, h)
            except ValueError as e:
                raise ValueError(f"unit {u.name!r}: {e}") from None


def _check_states(u):
    """Internal states of a unit (§ 4.8): real arrays, named apart from its parameters."""
    _require_mapping(u.states, f"states of unit {u.name!r}")
    if u.states and u.dyn is not None:
        raise ValueError(f"unit {u.name!r}: use either states or dyn, not both")
    shared = sorted(u.states.keys() & u.p.keys())
    if shared:
        raise ValueError(f"unit {u.name!r}: {shared} are both states and parameters")
    for k, v in u.states.items():
        if _real_array(v) is None:
            raise ValueError(f"unit {u.name!r}: state {k!r} must be a real numeric array")


def _check(streams, units, specs, h=None):
    """Structural checks (§ 4.3); returns {stream: producing unit name}."""
    names = set()
    for u in units:
        if u.name in names:
            raise ValueError(f"duplicate unit name {u.name!r}")
        if u.name.startswith("spec "):
            raise ValueError(f"unit name {u.name!r}: the prefix 'spec ' labels spec rows")
        names.add(u.name)
        if len(set(u.free)) != len(u.free):
            raise ValueError(f"unit {u.name!r}: duplicate free keys {u.free}")
        _require_mapping(u.p, f"parameters for unit {u.name!r}")
        for s in (*u.ins, *u.outs):
            if s not in streams:
                raise ValueError(f"unit {u.name!r}: unknown stream {s!r}")
        missing = [k for k in u.free if k not in u.p]
        if missing:
            raise ValueError(f"unit {u.name!r}: free keys {missing} are not in p")
        _check_states(u)
    _ports(units)
    producer = {s: u.name for u in units for s in u.outs}
    seen = set()
    for sp in specs:
        if (sp.stream, sp.var) in seen:
            raise ValueError(f"duplicate spec {sp.stream}.{sp.var}: one equation per variable")
        seen.add((sp.stream, sp.var))
        if jnp.ndim(sp.value) != 0:
            raise ValueError(f"spec {sp.stream}.{sp.var}: value must be a scalar")
        if sp.stream not in streams:
            raise ValueError(f"spec on unknown stream {sp.stream!r}")
        if sp.stream not in producer:
            raise ValueError(f"spec on feed stream {sp.stream!r}: change the feed instead")
        nc = streams[sp.stream].n.size
        ok = sp.var in ("T", "P", "F") or (
            isinstance(sp.var, int) and not isinstance(sp.var, bool) and 0 <= sp.var < nc
        )
        if not ok:
            raise ValueError(f"spec {sp.stream}.{sp.var}: var must be 'T', 'P', 'F' or a "
                             f"component index in 0..{nc - 1}")  # fmt: skip
    _check_model(streams, units, h)
    return producer


def _spec_residuals(specs, S):
    return [jnp.atleast_1d(_spec_value(S[sp.stream], sp.var) - sp.value) for sp in specs]


def _unknowns(u):
    """Initial values of a unit's own unknowns by name: free parameters and internal states."""
    own = {**{k: u.p[k] for k in u.free}, **u.states}
    return {k: jnp.asarray(v, jnp.float64) for k, v in own.items()}


def _params(u, own, p=None):
    """Unit parameters with overrides `p`; free variables win over both."""
    if named := sorted((p or {}).keys() & u.states.keys()):
        raise ValueError(f"unit {u.name!r}: {named} are states, not parameters to override")
    return {**u.p, **(p or {}), **{k: own[k] for k in u.free}}


def _balances(u, ins, outs, own, h, p=None):
    """(dx/dt by state name, g) of a unit with internal states (§ 4.8)."""
    x = {k: own[k] for k in u.states}
    dx, g = u.fn(ins, outs, _params(u, own, p), h, x)
    if not isinstance(dx, Mapping) or dx.keys() != x.keys():
        raise ValueError(f"unit {u.name!r}: fn must return (dx/dt, g) with dx/dt a mapping over "
                         f"the states {sorted(x)}")  # fmt: skip
    for k, value in x.items():
        if jnp.shape(dx[k]) != value.shape:
            raise ValueError(f"unit {u.name!r}: d{k}/dt has shape {jnp.shape(dx[k])}, the state "
                             f"has {value.shape}")  # fmt: skip
    if getattr(g, "ndim", None) != 1:
        raise ValueError(f"unit {u.name!r}: g must be a one-dimensional array")
    return {k: jnp.asarray(dx[k]) for k in x}, g


def _rows(u, ins, outs, own, h, p=None):
    """Steady residual of a unit: `fn`, or [dx/dt; g] for a unit with internal states."""
    if not u.states:
        return u.fn(ins, outs, _params(u, own, p), h)
    dx, g = _balances(u, ins, outs, own, h, p)
    return jnp.concatenate([ravel_pytree(dx)[0], g])


def _ends(u, S):
    return tuple(S[k] for k in u.ins), tuple(S[k] for k in u.outs)


def _row_ranges(units, specs, S, fr, h):
    """{unit name or "spec stream.var": (start, stop)} in residual order (§ 4.3)."""
    rows, start = {}, 0
    blocks = [(u.name, jax.eval_shape(lambda u=u: _rows(u, *_ends(u, S), fr[u.name], h)).shape[0])
              for u in units] + [(f"spec {sp.stream}.{sp.var}", 1) for sp in specs]  # fmt: skip
    for label, size in blocks:
        rows[label] = (start, start + size)
        start += size
    return rows


def assemble(streams, units, specs, h):
    """Map a flowsheet to `(residual(u, feeds, p=None), u0, unpack, feeds)` (§ 4.3).

    `streams` maps every stream name to a Stream (the value or the initial guess). Feeds are
    the streams no unit produces. `p` maps unit names to parameter overrides merged over
    `Unit.p`, so unit parameters can be differentiated like feeds (§ 5.1). Raises ValueError
    on structural errors or DOF != 0.
    """
    units, specs = tuple(units), tuple(specs)
    producer = _check(streams, units, specs, h)
    feeds = {k: v for k, v in streams.items() if k not in producer}
    unknown = {k: v for k, v in streams.items() if k in producer}
    free = {u.name: _unknowns(u) for u in units}
    u0, unravel = ravel_pytree((unknown, free))

    def unpack(u, feeds=feeds):
        unk, fr = unravel(u)
        return {**feeds, **unk}, fr

    def residual(u, feeds=feeds, p=None):
        S, fr = unpack(u, feeds)
        r = [_rows(u_, *_ends(u_, S), fr[u_.name], h, (p or {}).get(u_.name)) for u_ in units]
        return jnp.concatenate(r + _spec_residuals(specs, S))

    rows = _row_ranges(units, specs, *unpack(u0), h)
    n_eq = max((stop for _, stop in rows.values()), default=0)
    if n_eq != u0.size:
        n_free = sum(len(u.free) for u in units)
        raise ValueError(
            f"degrees of freedom {u0.size - n_eq} (unknowns {u0.size}, equations {n_eq}): "
            f"{n_free} free unit variables {[f'{u.name}.{k}' for u in units for k in u.free]}, "
            f"{len(specs)} specs {[f'{sp.stream}.{sp.var}' for sp in specs]}; "
            f"internal states {[f'{u.name}.{k}' for u in units for k in u.states]}; "
            f"equations per unit {[f'{u.name}: {b - a}' for u in units for a, b in [rows[u.name]]]}"
        )
    return residual, u0, unpack, feeds


@dataclass(frozen=True)
class Diagnosis:
    """Where an assembled residual fails (§ 4.3). Row labels are `unit[k]` (local row k of that
    unit's residual) or `spec stream.var`."""

    rows: Mapping[str, tuple[int, int]]  # unit name or "spec stream.var" -> [start, stop)
    largest: tuple[tuple[str, float], ...]  # finite rows by |scaled residual|, largest first
    nonfinite: tuple[str, ...]  # rows whose residual is NaN or infinite
    property_failures: tuple[str, ...]  # streams whose enthalpy flow h(stream) is not finite


def _with_values(u, own):
    states = {k: v for k, v in own.items() if k in u.states}
    params = {k: v for k, v in own.items() if k not in u.states}
    return replace(u, p={**u.p, **params}, states={**u.states, **states})


def diagnose(streams, units, specs, h, *, free=None, p=None, top=5):
    """Evaluate the residual at `streams` and name the worst rows (§ 4.3).

    Pass a solution from `solve_steady` or a starting guess. `free` maps unit names to values
    of their free variables and internal states (default: the guesses in the unit); `p` overrides parameters as in
    `assemble`. Rows are scaled by `1 / max_j |J_ij|` at this point, as `solve_steady` does at
    its starting guess; a row with a zero or non-finite Jacobian row stays unscaled.
    """
    units, specs, free = tuple(units), tuple(specs), free or {}
    units = tuple(_with_values(u, free.get(u.name, {})) for u in units)
    residual, u, unpack, feeds = assemble(streams, units, specs, h)
    S, fr = unpack(u, feeds)
    rows = _row_ranges(units, specs, S, fr, h)
    p = p or {}
    r = residual(u, feeds, p)
    jmax = jnp.max(jnp.abs(jax.jacfwd(residual)(u, feeds, p)), axis=1, initial=0.0)
    ok = jnp.isfinite(jmax) & (jmax > 0)
    scaled = jnp.abs(r) / jnp.where(ok, jmax, 1.0)
    labels = [label if label.startswith("spec ") else f"{label}[{k}]"
              for label, (a, b) in rows.items() for k in range(b - a)]  # fmt: skip
    finite = [bool(x) for x in jnp.isfinite(r)]
    order = sorted((i for i in range(len(labels)) if finite[i]), key=lambda i: -float(scaled[i]))
    return Diagnosis(
        rows=MappingProxyType(rows),
        largest=tuple((labels[i], float(scaled[i])) for i in order[:top]),
        nonfinite=tuple(labels[i] for i in range(len(labels)) if not finite[i]),
        property_failures=tuple(k for k, s in S.items() if not bool(jnp.isfinite(h(s)))),
    )


def solve_steady(streams, units, specs, h, p=None, **newton_kw):
    """Steady state by Newton on the assembled residual (§ 2.2, § 4.3).

    Returns (streams, free, NewtonInfo): all streams by name, free unit variables and internal
    states by unit.
    `p` overrides unit parameters as in `assemble`.
    Rows are scaled by 1 / max |J_row| at the initial guess, fixed during the solve: the
    Newton step is unchanged, only the line-search merit function is balanced across
    mol/s, Pa and W rows.
    """
    residual, u0, unpack, feeds = assemble(streams, units, specs, h)
    u, info = _solve_scaled(residual, u0, feeds, p or {}, **newton_kw)
    S, fr = unpack(u, feeds)
    return S, fr, info


def _solve_scaled(residual, u0, feeds, p, **newton_kw):
    J0 = jax.jacfwd(residual)(u0, feeds, p)
    scale = 1.0 / jnp.maximum(jnp.max(jnp.abs(J0), axis=1), 1e-300)

    def F(u, feeds, scale, p):
        return scale * residual(u, feeds, p)

    return newton(F, u0, (feeds, scale, p), **newton_kw)


def _real_array(value):
    try:
        array = jnp.asarray(value)
    except (TypeError, ValueError):
        return None
    if jnp.issubdtype(array.dtype, jnp.floating) or jnp.issubdtype(array.dtype, jnp.integer):
        return array
    return None


def _numeric_override(value, shape, label):
    array = _real_array(value)
    if array is None or array.shape != shape:
        raise ValueError(f"{label} must be real numeric with shape {shape}")
    return jnp.asarray(array, dtype=jnp.float64)


def _require_mapping(value, label):
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    return value


def _stream_overrides(defaults, updates, label, ignore=(), *, exact=False):
    if updates is None and not exact:
        return dict(defaults)
    _require_mapping(updates, f"{label} streams")
    values = dict(defaults)
    for name, stream in updates.items():
        if name in ignore:
            continue
        if name not in defaults:
            raise ValueError(f"unknown {label} stream {name!r}")
        if not isinstance(stream, Stream):
            raise TypeError(f"{label} stream {name!r} must be a Stream")
        values[name] = Stream(
            *(
                _numeric_override(
                    getattr(stream, key),
                    jnp.shape(getattr(defaults[name], key)),
                    f"{label} {name}.{key}",
                )
                for key in ("T", "P", "n")
            )
        )
    if exact and (missing := defaults.keys() - updates.keys()):
        raise ValueError(f"missing {label} streams {sorted(missing)}")
    return values


def _parameter_overrides(units, updates, *, layout=None):
    values = {name: dict(params) for name, params in (layout or {}).items()}
    if updates is None:
        return values
    for name, params in _require_mapping(updates, "parameter overrides").items():
        if name not in units:
            raise ValueError(f"unknown unit {name!r}")
        unit = units[name]
        for key, value in _require_mapping(params, f"parameters for unit {name!r}").items():
            label = f"parameter {name}.{key}"
            if key not in unit.p:
                raise ValueError(f"unknown {label}")
            if key in unit.free:
                raise ValueError(f"cannot override free {label}")
            default = _real_array(unit.p[key])
            if default is None:
                raise ValueError(f"cannot override static {label}")
            if layout is not None and key not in layout.get(name, {}):
                raise ValueError(f"undeclared {label}")
            values.setdefault(name, {})[key] = _numeric_override(value, default.shape, label)
    return values


def prepare_steady(plant, **newton_kw):
    """Assemble a Flowsheet once and return a reusable steady solver (§ 4.3)."""
    residual, u0, unpack, default_feeds = assemble(plant.streams, plant.units, plant.specs, plant.h)
    default_guess = {name: s for name, s in plant.streams.items() if name not in default_feeds}
    _, default_free = unpack(u0)
    units = {unit.name: unit for unit in plant.units}

    @jax.jit
    def steady_kernel(u, feeds, p):
        return _solve_scaled(residual, u, feeds, p, **newton_kw)

    def solve(feeds=None, *, p=None, guess=None):
        """Solve with optional feed, parameter and produced-stream guess overrides."""
        feeds = _stream_overrides(default_feeds, feeds, "feed")
        p = _parameter_overrides(units, p)
        u = u0
        if guess is not None:
            streams = _stream_overrides(default_guess, guess, "guess", ignore=default_feeds)
            u, _ = ravel_pytree((streams, default_free))
        u, info = steady_kernel(u, feeds, p)
        streams, free = unpack(u, feeds)
        return streams, free, info

    return solve


def solve_sequential(streams, units, specs, h, tears, *, p=None, wegstein=True, tol=1e-10,
                     max_iter=500, q_bounds=(-5.0, 0.0), **newton_kw):  # fmt: skip
    """Sequential-modular solve with tear streams (§ 4.4).

    Units are evaluated in the listed order, each solved for its outlets (and free keys) by
    Newton on its own residual plus the specs on its outlets. `tears` are stream names whose
    values are iterated by direct substitution or Wegstein (bounded q, per element). `p`
    overrides named non-free numeric unit parameters as in `prepare_steady`. Returns
    (streams, free, info) with info = {converged, passes, unit_newton_iters, history}, history
    the max relative tear change per pass.
    """
    units, specs = tuple(units), tuple(specs)
    producer = _check(streams, units, specs, h)
    p = _parameter_overrides({u.name: u for u in units}, p)
    known = {k for k in streams if k not in producer} | set(tears)
    for u in units:
        late = [k for k in u.ins if k not in known]
        if late:
            raise ValueError(f"unit {u.name!r}: inlets {late} are neither feeds, tears nor "
                             "outlets of an earlier unit; reorder the units or add a tear")  # fmt: skip
        known |= set(u.outs)

    S = dict(streams)
    fr = {u.name: _unknowns(u) for u in units}
    for u in units:  # malformed state equations fail here, not in the middle of a pass
        if u.states:
            jax.eval_shape(lambda u=u: _rows(u, *_ends(u, S), fr[u.name], h))
    local = []
    for u in units:  # one residual per unit, built once so newton's jit cache is reused
        sp = tuple(x for x in specs if x.stream in u.outs)
        _, unravel = ravel_pytree((tuple(S[k] for k in u.outs), fr[u.name]))

        def F(x, ins, p, u=u, sp=sp, unravel=unravel):
            outs, own = unravel(x)
            Sl = dict(zip(u.outs, outs))
            return jnp.concatenate([_rows(u, ins, outs, own, h, p), *_spec_residuals(sp, Sl)])

        local.append((u, F, unravel))

    def one_pass():
        it = 0
        for u, F, unravel in local:
            x0, _ = ravel_pytree((tuple(S[k] for k in u.outs), fr[u.name]))
            x, info = newton(F, x0, (tuple(S[k] for k in u.ins), p.get(u.name, {})), **newton_kw)
            if not bool(info.converged):
                raise RuntimeError(f"unit {u.name!r}: local Newton did not converge")
            outs, fr[u.name] = unravel(x)
            S.update(zip(u.outs, outs))
            it += int(info.n_iter)
        return it

    def tear_vec():
        return ravel_pytree({k: S[k] for k in tears})

    x, unravel_t = tear_vec()
    hist, n_it, conv = [], 0, False
    x_old = g_old = None
    for k in range(max_iter):
        S.update(unravel_t(x))
        n_it += one_pass()
        g, _ = tear_vec()
        # An acyclic plant has no tears: one pass is the solution.
        err = float(jnp.max(jnp.abs(g - x) / (jnp.abs(x) + 1e-12))) if x.size else 0.0
        hist.append(err)
        if err < tol:
            conv = True
            break
        if wegstein and x_old is not None:
            dx = x - x_old
            ok = jnp.abs(dx) > 1e-14 * (jnp.abs(x) + 1e-12)
            s = jnp.where(ok, (g - g_old) / jnp.where(ok, dx, 1.0), 0.0)
            q = jnp.clip(jnp.where(jnp.abs(s - 1) > 1e-12, s / (s - 1), 0.0), *q_bounds)
            x_new = q * x + (1 - q) * g
        else:
            x_new = g
        x_old, g_old, x = x, g, x_new
    info = {"converged": conv, "passes": k + 1, "unit_newton_iters": n_it, "history": hist}
    return S, fr, info


def assemble_dynamic(streams, units, specs, h, holdups, *, p=None):
    """Map a flowsheet with holdup units to a semi-explicit index-1 DAE (§ 2.1, § 4.5).

    `holdups` maps the names of units with `dyn` to their initial holdups. A unit with
    `states` starts from them unless `holdups` gives `{state: value}` for it (§ 4.8). Returns
    `(rhs(t, y, p), y0, n_diff, unpack(y, p), pack(feeds, p=None))`. The assembly keyword
    `p` declares numeric unit parameter defaults to include in the packed input alongside
    feeds. Holdup units use `dyn(ins, outs, p, h, M) -> (dM/dt, g)` in place of their steady
    residual.
    """
    units, specs = tuple(units), tuple(specs)
    _check(streams, units, specs, h)
    dyn = {u.name for u in units if u.dyn is not None}
    internal = {u.name: _unknowns(replace(u, free=())) for u in units if u.states}
    if _require_mapping(holdups, "holdups").keys() - internal.keys() != dyn:
        raise ValueError(f"holdups {list(holdups)} do not match units with dyn {sorted(dyn)}")
    _, u0, unpack_u, default_feeds = assemble(streams, units, specs, h)
    # Internal states move from the steady unknowns to the differential block.
    S0, fr0 = unpack_u(u0)
    z0, unravel_z = ravel_pytree((
        {k: s for k, s in S0.items() if k not in default_feeds},
        {u.name: {k: fr0[u.name][k] for k in u.free} for u in units},
    ))  # fmt: skip
    by_name = {u.name: u for u in units}
    default_p = _parameter_overrides(by_name, p)
    default_feeds = _stream_overrides(default_feeds, default_feeds, "feed")
    initial = {k: jnp.asarray(holdups[k], jnp.float64) for k in dyn}
    for name, x in internal.items():
        given = _require_mapping(holdups.get(name, {}), f"initial states of unit {name!r}")
        if unknown := sorted(given.keys() - x.keys()):
            raise ValueError(f"unit {name!r}: unknown states {unknown}")
        initial[name] = x | {
            k: _numeric_override(v, x[k].shape, f"initial state {name}.{k}")
            for k, v in given.items()
        }
    M0, unravel_M = ravel_pytree(initial)
    # Without declared parameters the empty mapping contributes no packed leaves.
    _, unravel_inputs = ravel_pytree((default_feeds, default_p))
    n_diff = M0.size

    def pack(feeds, p=None):
        feeds = _stream_overrides(default_feeds, feeds, "feed", exact=True)
        params = _parameter_overrides(by_name, p, layout=default_p)
        return ravel_pytree((feeds, params))[0]

    def unpack_state(y, feeds):
        unknown, fr = unravel_z(y[n_diff:])
        return {**feeds, **unknown}, fr, unravel_M(y[:n_diff])

    def unpack(y, p):
        feeds, _ = unravel_inputs(p)
        return unpack_state(y, feeds)

    def rhs(t, y, p):
        feeds, params = unravel_inputs(p)
        S, fr, M = unpack_state(y, feeds)
        dM, g = {}, []
        for u in units:
            ins, outs = _ends(u, S)
            own, pu = fr[u.name], params.get(u.name)
            if u.states:
                dM[u.name], gu = _balances(u, ins, outs, {**own, **M[u.name]}, h, pu)
            elif u.dyn is None:
                gu = _rows(u, ins, outs, own, h, pu)
            else:
                dM[u.name], gu = u.dyn(ins, outs, _params(u, own, pu), h, M[u.name])
            g.append(gu)
        dMv, _ = ravel_pytree(dM)
        return jnp.concatenate([dMv, *g, *_spec_residuals(specs, S)])

    return rhs, jnp.concatenate([M0, z0]), n_diff, unpack, pack


def to_mermaid(units, streams=None, labels=None, fmt=".3g", unit="", scale=1.0):
    """Mermaid flowchart (left to right) of a flowsheet (§ 4.7).

    Units are boxes; feeds and products are terminal nodes. Every stream is one edge labelled
    with its name (or `labels[name]`, any Mermaid label text) and, with `streams` given (e.g. a
    solved flowsheet), its total flow times `scale` (a unit conversion) followed by `unit`.
    """
    labels = labels or {}
    _ports(units)  # one producer and one consumer per stream, as an edge needs
    producer = {o: u.name for u in units for o in u.outs}
    consumer = {i: u.name for u in units for i in u.ins}
    lines = ["flowchart LR", *(f'  {u.name}["{u.name}"]' for u in units)]
    for k in dict.fromkeys(s for u in units for s in (*u.ins, *u.outs)):
        src, dst = producer.get(k, f"in_{k}"), consumer.get(k, f"out_{k}")
        for end in (src, dst):
            if end in (f"in_{k}", f"out_{k}"):
                lines.append(f"  {end}(( ))")
        text = labels.get(k, k)
        if streams is not None:
            text += f" = {format(float(streams[k].F) * scale, fmt)} {unit}".rstrip()
        lines.append(f'  {src} -->|"{text}"| {dst}')
    return "\n".join(lines)
