"""Residual diagnostics (docs/SPEC.md § 4.3): row ranges, largest scaled rows, failures by name."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from eoflow.flowsheet import Spec, Unit, assemble, diagnose, solve_steady
from eoflow.units import flash_drum, ideal_gas_model
from tests.test_flowsheet import S, h_cp, recycle
from tests.test_units import FAKES, HC, PR, forced_two_phase


@pytest.fixture(scope="module")
def solved():
    streams, units, specs = recycle()
    S_, fr, info = solve_steady(streams, units, specs, h_cp)
    assert bool(info.converged)
    return S_, fr, units, specs


def test_row_ranges_follow_residual_order(solved):
    S_, fr, units, specs = solved
    d = diagnose(S_, units, specs, h_cp, free=fr)
    # nc = 2: mixer and CSTR nc + 2 rows, separator and two-outlet splitter 2(nc + 2), one spec
    assert dict(d.rows) == {"M": (0, 4), "R": (4, 8), "SEP": (8, 16), "SPL": (16, 24),
                            "spec rx.T": (24, 25)}  # fmt: skip
    _, u0, _, _ = assemble(S_, units, specs, h_cp)
    assert max(b for _, b in d.rows.values()) == u0.size
    assert d.nonfinite == () and d.property_failures == ()
    assert d.largest[0][1] < 1e-10  # at the solution every scaled row is ~0


def test_largest_row_names_a_violated_spec(solved):
    """Changing the spec value by 2 K leaves only that row violated; its Jacobian row is exactly 1
    (∂(T_rx − value)/∂T_rx), so the scaled residual is the 2 K offset."""
    S_, fr, units, _ = solved
    d = diagnose(S_, units, [Spec("rx", "T", 352.0)], h_cp, free=fr)
    (label, value), *rest = d.largest
    assert label == "spec rx.T"
    np.testing.assert_allclose(value, 2.0, rtol=1e-12)
    assert rest[0][1] < 1e-10


@pytest.mark.parametrize("bad", ["duplicate spec", "scalar", "prefix 'spec '"])
def test_ambiguous_rows_rejected(solved, bad):
    """Every residual row keeps its own label: repeated or array specs and unit names that
    look like spec labels are structural errors."""
    S_, fr, units, specs = solved
    if bad == "duplicate spec":
        specs = [*specs, Spec("rx", "T", 352.0)]
    elif bad == "scalar":
        specs = [Spec("rx", "T", jnp.array([350.0, 352.0]))]
    else:
        units = [replace(units[1], name="spec reactor"), *units[:1], *units[2:]]
    with pytest.raises(ValueError, match=bad):
        diagnose(S_, units, specs, h_cp, free=fr)


def test_largest_row_names_a_wrong_free_variable(solved):
    """A duty off by 1 kW violates only the CSTR energy row, local row nc + 1 = 3."""
    S_, fr, units, specs = solved
    Q = fr["R"]["Q"]
    d = diagnose(S_, units, specs, h_cp, free={"R": {"Q": Q + 1e3}})
    assert d.largest[0][0] == "R[3]" and d.largest[1][1] < 1e-10


def test_nonfinite_enthalpy_named_by_row_and_stream(solved):
    S_, fr, units, specs = solved

    def h_bad(s):  # property model that fails above 400 K
        return jnp.where(s.T > 400.0, jnp.nan, h_cp(s))

    hot = {**S_, "rx": replace(S_["rx"], T=jnp.float64(450.0))}
    d = diagnose(hot, units, specs, h_bad, free=fr)
    assert d.property_failures == ("rx",)
    assert d.nonfinite == ("R[3]",)  # only the CSTR energy row evaluates h(rx)


@pytest.mark.parametrize("fake", FAKES)
def test_failed_flash_named(fake):
    """A forced flash failure (§ 3.3) shows up as the drum's 2nc flow rows, its energy row and
    every stream whose PR enthalpy needs the failed flash (§ 4.2)."""
    streams = {
        "feed": S(300.0, 2e6, [0.4, 0.2, 0.2, 0.2]),
        "vap": S(250.0, 2e6, [0.35, 0.1, 0.05, 0.02]),
        "liq": S(250.0, 2e6, [0.05, 0.1, 0.15, 0.18]),
    }
    units = [Unit("D", flash_drum, ("feed",), ("vap", "liq"), {"Q": -1e5, "comps": HC}, ("Q",))]
    specs = [Spec("vap", "T", 250.0)]
    with forced_two_phase(fake):
        d = diagnose(streams, units, specs, ideal_gas_model(HC))
        assert d.nonfinite == tuple(f"D[{k}]" for k in range(8))
        assert d.property_failures == ()
        d = diagnose(streams, units, specs, PR)
    assert d.nonfinite == (*(f"D[{k}]" for k in range(8)), "D[11]")
    assert "feed" in d.property_failures
