"""Williams-Otto plant as an eoflow flowsheet (docs/SPEC.md § 4.6).

Formulation: Zhang et al. (2025), arXiv:2509.21077, Supplementary Eqs. (S45)-(S52), the
equation-oriented form of Biegler, Grossmann & Westerberg (1997) § 8.2.1. The rates and ROI
use the reactor mass V rho (rho = 50), as printed in S46-S47 (and in arXiv:2511.18998,
Annex AN6). A first transcription from PDF text extraction lost the rho glyph.
Fictitious components A, B, C, E, P, G in that order (the source's order); mass basis.

Units are the source's, not SI (the one exception to § 1, because the published ROI and bounds
are in them). Neither formulation source states them; the Williams-Otto convention (Hoppe et
al. 2020, arXiv:2004.07614: klb, h, degrees R, rho = 50 lb/ft3) gives flows in klb/h (stream
`n` holds mass flows) and V in 1000 ft3. T is in K internally, converted to hundreds of
degrees R for the rate constants.
There is no energy balance in the source; a unit-cp enthalpy keeps the mixer and reactor
residuals square. It has no heat of reaction and the reactions conserve mass, so the adiabatic
reactor (Q = 0) is isothermal at the feed temperature: the feeds carry the reactor T.
"""

import jax.numpy as jnp

from eoflow.flowsheet import Unit
from eoflow.units import Stream, cstr, cstr_holdup, mixer, separator, splitter

NAMES = ("A", "B", "C", "E", "P", "G")
A_K = jnp.array([5.9755e9, 2.5962e12, 9.6283e15])  # (S47), per hour
B_K = jnp.array([120.0, 150.0, 200.0])  # (S47), hundreds of degrees R
NU = jnp.array([
    [-1.0, -1.0, 2.0, 0.0, 0.0, 0.0],   # A + B -> C          (S48, mass basis)
    [0.0, -1.0, -2.0, 2.0, 1.0, 0.0],   # B + C -> P + E
    [0.0, 0.0, -1.0, 0.0, -0.5, 1.5],   # P + C -> G
])  # fmt: skip
P0 = 1e5  # Pa, not used by any equation
RHO = 50.0  # lb/ft3 (AN6); V * RHO is the reactor mass in klb
ROI_PUBLISHED = 121.1  # % (Zhang et al. 2025, IPOPT on S46-S52)
ROI_PUBLISHED_TRF = 121.03  # % (arXiv:2511.18998, local optimum of AN6 by a trust-region method)
F_P_MAX = 4.763  # (S52)
# Optimum of S46-S52 from an independent SciPy SLSQP solve of the source equations (simultaneous,
# 30 starts): ROI 121.10877 %. The optimum is not a point: at fixed T and eta the ROI is
# homogeneous of degree zero in V and the flows, so every common scale that keeps S52 feasible
# is optimal. Convention for pointwise comparisons (M4): the largest such scale, where F_P is at
# its cap. SLSQP's point (V 0.0307695564, F_A 13.4779980, F_B 30.7171837, F_P 4.754679) scaled
# by 4.763 / 4.754679. Order: V, T [100 R], eta, F_A, F_B.
_C = F_P_MAX / 4.754679
X_OPT = (0.0307695564 * _C, 6.74352470, 0.100173098, 13.4779980 * _C, 30.7171837 * _C)


def h_unit(s):
    """Unit-cp enthalpy flow: the source has no energy balance (see module docstring)."""
    return s.F * s.T


def rate(s):
    """Rates per unit reactor mass V rho (S47, AN6): k_i(T) x_j x_k, mass fractions x = s.z."""
    k = A_K * jnp.exp(-B_K / (s.T * 1.8 / 100.0))
    xA, xB, xC, _, xP, _ = s.z
    return k * jnp.array([xA * xB, xB * xC, xP * xC])


def column(ins, outs, p, h=None):
    """Distillation column of (S50): product P = P_in - 0.1 E_in; the rest to the bottoms.

    outs = (product, bottoms); bottoms carry A, B, C, E, G and 0.1 E_in of P. Both at the inlet
    T and P. Custom unit: a fixed component split cannot express the 0.1 E coupling.
    """
    (i,), (top, bot) = ins, outs
    nP = i.n[4] - 0.1 * i.n[3]
    top_n = jnp.zeros_like(i.n).at[4].set(nP)
    return jnp.concatenate([
        top.n - top_n, jnp.stack([top.T - i.T, top.P - i.P]),
        bot.n - (i.n - top_n), jnp.stack([bot.T - i.T, bot.P - i.P]),
    ])  # fmt: skip


def flowsheet(V, T_hR, eta, FA, FB, guess=None):
    """(streams, units, specs) for the plant at decision variables x = (V, T, eta, F_A, F_B).

    T_hR in hundreds of degrees R (the source's unit). `guess` maps stream names to Streams;
    feeds in it are ignored (the decision variables set them), so a previous solution can be
    passed whole.
    """
    T = T_hR * 100.0 / 1.8
    e = jnp.eye(6)
    tot = FA + FB
    g = Stream(jnp.float64(T), jnp.float64(P0), jnp.full(6, tot / 6))
    streams = {
        "FA": Stream(jnp.float64(T), jnp.float64(P0), FA * e[0]),
        "FB": Stream(jnp.float64(T), jnp.float64(P0), FB * e[1]),
        **{k: g for k in ("mix", "eff", "waste", "dec", "prod", "bot", "purge", "rec")},
        **{k: v for k, v in (guess or {}).items() if k not in ("FA", "FB")},
    }
    # ponytail: no free duty with a T spec: in this model it is identically zero, i.e. pure
    # round-off, which stalled BDF under an absolute tolerance (report 3, § 7).
    rx = {"V": V * RHO, "Q": 0.0, "nu": NU, "rate": rate}
    units = [
        Unit("mixer", mixer, ("FA", "FB", "rec"), ("mix",)),
        Unit("reactor", cstr, ("mix",), ("eff",), rx, dyn=cstr_holdup),
        Unit("decanter", separator, ("eff",), ("waste", "dec"), {"xi": e[5]}),
        Unit("column", column, ("dec",), ("prod", "bot")),
        Unit("splitter", splitter, ("bot",), ("purge", "rec"), {"s": eta}),
    ]
    return streams, units, []


def roi(S, V, FA, FB):
    """Return on investment in % (S46)."""
    FP, Fpurge, FG, Feff = S["prod"].F, S["purge"].F, S["waste"].F, S["eff"].F
    m = V * RHO
    num = 2207 * FP + 50 * Fpurge - 168 * FA - 252 * FB - 2.22 * Feff - 84 * FG - 60 * m
    return num / (600 * m) * 100
