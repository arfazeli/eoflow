"""Flowsheets: EO assembly and steady solve, sequential-modular solve, dynamics (SPEC § 4.3-4.5)."""

from collections.abc import Callable
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from eoflow.newton import newton


@dataclass(frozen=True)
class Unit:
    """A unit in a flowsheet: residual `fn` (§ 4.2) on named inlet and outlet streams.

    `free` are keys of `p` that are unknowns (their value in `p` is the initial guess).
    `dyn` is the unit's holdup form for dynamic simulation (§ 4.5), None for algebraic units.
    """

    name: str
    fn: Callable
    ins: tuple[str, ...]
    outs: tuple[str, ...]
    p: dict = field(default_factory=dict)
    free: tuple[str, ...] = ()
    dyn: Callable | None = None


@dataclass(frozen=True)
class Spec:
    """One equation `stream.var = value`; var is "T", "P", "F" or a component index."""

    stream: str
    var: str | int
    value: float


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


def _check(streams, units, specs):
    """Structural checks (§ 4.3); returns {stream: producing unit name}."""
    for u in units:
        for s in (*u.ins, *u.outs):
            if s not in streams:
                raise ValueError(f"unit {u.name!r}: unknown stream {s!r}")
        missing = [k for k in u.free if k not in u.p]
        if missing:
            raise ValueError(f"unit {u.name!r}: free keys {missing} are not in p")
    _ports(units)
    producer = {s: u.name for u in units for s in u.outs}
    for sp in specs:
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
    return producer


def _spec_residuals(specs, S):
    return [jnp.atleast_1d(_spec_value(S[sp.stream], sp.var) - sp.value) for sp in specs]


def _args(u, S, fr, p=None):
    pu = {**u.p, **(p or {}).get(u.name, {}), **fr[u.name]}  # free variables win over p
    return tuple(S[k] for k in u.ins), tuple(S[k] for k in u.outs), pu


def assemble(streams, units, specs, h):
    """Map a flowsheet to `(residual(u, feeds, p=None), u0, unpack, feeds)` (§ 4.3).

    `streams` maps every stream name to a Stream (the value or the initial guess). Feeds are
    the streams no unit produces. `p` maps unit names to parameter overrides merged over
    `Unit.p`, so unit parameters can be differentiated like feeds (§ 5.1). Raises ValueError
    on structural errors or DOF != 0.
    """
    units, specs = tuple(units), tuple(specs)
    producer = _check(streams, units, specs)
    feeds = {k: v for k, v in streams.items() if k not in producer}
    unknown = {k: v for k, v in streams.items() if k in producer}
    free = {u.name: {k: jnp.asarray(u.p[k], jnp.float64) for k in u.free} for u in units}
    u0, unravel = ravel_pytree((unknown, free))

    def unpack(u, feeds=feeds):
        unk, fr = unravel(u)
        return {**feeds, **unk}, fr

    def residual(u, feeds=feeds, p=None):
        S, fr = unpack(u, feeds)
        r = [u_.fn(*_args(u_, S, fr, p), h) for u_ in units]
        return jnp.concatenate(r + _spec_residuals(specs, S))

    n_eq = jax.eval_shape(residual, u0).shape[0]
    if n_eq != u0.size:
        n_free = sum(len(u.free) for u in units)
        raise ValueError(
            f"degrees of freedom {u0.size - n_eq} (unknowns {u0.size}, equations {n_eq}): "
            f"{n_free} free unit variables {[f'{u.name}.{k}' for u in units for k in u.free]}, "
            f"{len(specs)} specs {[f'{sp.stream}.{sp.var}' for sp in specs]}"
        )
    return residual, u0, unpack, feeds


def solve_steady(streams, units, specs, h, p=None, **newton_kw):
    """Steady state by Newton on the assembled residual (§ 2.2, § 4.3).

    Returns (streams, free, NewtonInfo): all streams by name, free unit variables by unit.
    `p` overrides unit parameters as in `assemble`.
    Rows are scaled by 1 / max |J_row| at the initial guess, fixed during the solve: the
    Newton step is unchanged, only the line-search merit function is balanced across
    mol/s, Pa and W rows.
    """
    residual, u0, unpack, feeds = assemble(streams, units, specs, h)
    p = p or {}
    J0 = jax.jacfwd(residual)(u0, feeds, p)
    scale = 1.0 / jnp.maximum(jnp.max(jnp.abs(J0), axis=1), 1e-300)
    # ponytail: scaling frozen at u0; recompute it per Newton step if a flowsheet moves far.

    def F(u, feeds, scale, p):
        return scale * residual(u, feeds, p)

    u, info = newton(F, u0, (feeds, scale, p), **newton_kw)
    S, fr = unpack(u, feeds)
    return S, fr, info


def solve_sequential(streams, units, specs, h, tears, *, wegstein=True, tol=1e-10,
                     max_iter=500, q_bounds=(-5.0, 0.0), **newton_kw):  # fmt: skip
    """Sequential-modular solve with tear streams (§ 4.4).

    Units are evaluated in the listed order, each solved for its outlets (and free keys) by
    Newton on its own residual plus the specs on its outlets. `tears` are stream names whose
    values are iterated by direct substitution or Wegstein (bounded q, per element). Returns
    (streams, free, info) with info = {converged, passes, unit_newton_iters, history}, history
    the max relative tear change per pass.
    """
    units = tuple(units)
    producer = _check(streams, units, specs)
    known = {k for k in streams if k not in producer} | set(tears)
    for u in units:
        late = [k for k in u.ins if k not in known]
        if late:
            raise ValueError(f"unit {u.name!r}: inlets {late} are neither feeds, tears nor "
                             "outlets of an earlier unit; reorder the units or add a tear")  # fmt: skip
        known |= set(u.outs)

    S = dict(streams)
    fr = {u.name: {k: jnp.asarray(u.p[k], jnp.float64) for k in u.free} for u in units}
    local = []
    for u in units:  # one residual per unit, built once so newton's jit cache is reused
        sp = tuple(x for x in specs if x.stream in u.outs)
        _, unravel = ravel_pytree((tuple(S[k] for k in u.outs), fr[u.name]))

        def F(x, ins, u=u, sp=sp, unravel=unravel):
            outs, free = unravel(x)
            Sl = dict(zip(u.outs, outs))
            return jnp.concatenate([u.fn(ins, outs, {**u.p, **free}, h),
                                    *_spec_residuals(sp, Sl)])  # fmt: skip

        local.append((u, F, unravel))

    def one_pass():
        it = 0
        for u, F, unravel in local:
            x0, _ = ravel_pytree((tuple(S[k] for k in u.outs), fr[u.name]))
            x, info = newton(F, x0, (tuple(S[k] for k in u.ins),), **newton_kw)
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


def assemble_dynamic(streams, units, specs, h, holdups):
    """Map a flowsheet with holdup units to a semi-explicit index-1 DAE (§ 2.1, § 4.5).

    `holdups` maps the names of units with `dyn` to their initial holdups. Returns
    `(rhs(t, y, p), y0, n_diff, unpack(y, p), pack(feeds))`: y = [holdups; algebraic unknowns
    of § 4.3], p the raveled feeds. Holdup units use `dyn(ins, outs, p, h, M) -> (dM/dt, g)`
    in place of their steady residual; the rest is § 4.3 unchanged.
    """
    units, specs = tuple(units), tuple(specs)
    dyn = [u for u in units if u.dyn is not None]
    if sorted(u.name for u in dyn) != sorted(holdups):
        raise ValueError(f"holdups {sorted(holdups)} do not match units with dyn "
                         f"{sorted(u.name for u in dyn)}")  # fmt: skip
    _, z0, unpack_z, feeds = assemble(streams, units, specs, h)
    M0, unravel_M = ravel_pytree({k: jnp.asarray(v, jnp.float64) for k, v in holdups.items()})
    _, unravel_f = ravel_pytree(feeds)
    n_diff = M0.size

    def unpack(y, p):
        S, fr = unpack_z(y[n_diff:], unravel_f(p))
        return S, fr, unravel_M(y[:n_diff])

    def rhs(t, y, p):
        S, fr, M = unpack(y, p)
        dM, g = {}, []
        for u in units:
            if u.dyn is None:
                g.append(u.fn(*_args(u, S, fr), h))
            else:
                dM[u.name], gu = u.dyn(*_args(u, S, fr), h, M[u.name])
                g.append(gu)
        dMv, _ = ravel_pytree(dM)
        return jnp.concatenate([dMv, *g, *_spec_residuals(specs, S)])

    return rhs, jnp.concatenate([M0, z0]), n_diff, unpack, lambda f: ravel_pytree(f)[0]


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
