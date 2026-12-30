# eoflow specification

Rules the code follows. Code comments cite these sections (`§ 2.3` etc.).

## 1 Conventions

- SI units throughout (K, Pa, mol, s, J); float64 everywhere (`jax_enable_x64` is set when `eoflow` is imported).
- DAE form: `dx/dt = f(t, x, z, p)`, `0 = g(t, x, z, p)`, with `x` differential and `z` algebraic states, stored as `y = [x; z]`.

## 2 Integrator

### 2.1 Problem interface

- A problem is a frozen dataclass `Problem(name, rhs, y0, p, t0, tf, n_diff, y_ref)` in `benchmarks/testset.py`. It holds a function, so it is not registered as a pytree; callers pass its fields.
- `rhs(t, y, p) -> jnp.ndarray` of shape `(n,)`, pure JAX, jit- and jacfwd-safe.
- `y = [x; z]`: the first `n_diff` entries are differential, the rest algebraic (§ 1 DAE form). Rows `< n_diff` of `rhs` are `dx/dt = f`; rows `>= n_diff` are residuals `0 = g`. That is `M y' = rhs` with `M = diag(1, …, 1, 0, …, 0)`. An ODE has `n_diff = n`.
- `y0` is consistent (`g(t0, y0, p) = 0`). `p` is a float64 array (shape `(0,)` if there are no parameters). `y_ref` is the reference solution at `tf`.
- `PROBLEMS: dict[str, Problem]` has keys `rober`, `rober_dae`, `vdpol`, `hires`, `akzo` (Bari IVP test set release 2.4).

### 2.2 Newton

- Weighted norm: `‖v‖_w = sqrt(mean((v_i / (atol + rtol·|u_i|))²))`, with `u` the current iterate. The integrator uses the same norm.
- Converged when the full (undamped) Newton step satisfies `‖δ‖_w ≤ 1`; return `u + δ`. The residual at the returned point must also be finite, else `converged = False` (a final step can land on a non-finite residual, e.g. a failed flash in a unit, without a line search). With a reused Jacobian the remaining error is about `θ/(1−θ)·‖δ‖_w`, so results meet the tolerance, not machine precision.
- Step: `J δ = −F(u)`, with `J = jacfwd(F)` factored by dense LU (`jax.scipy.linalg.lu_factor` / `lu_solve`).
- Damping (fresh Jacobian only): backtracking `λ = 1, 1/2, 1/4, …`. Accept when `F(u + λδ)` is finite and `‖F(u+λδ)‖₂ ≤ (1 − 1e-4 λ)‖F(u)‖₂`. If `λ < lam_min` (default 1e-4), stop with `converged = False`.
- Reuse (`reuse_jac=True`): keep the LU while the contraction `θ = ‖δ_k‖_w / ‖δ_{k−1}‖_w ≤ theta_max` (default 0.1) and the full step from the stale LU passes the decrease test. Otherwise refresh J, refactor, recompute δ, then damp. No damping with a stale Jacobian.
- Defaults `rtol = 1e-10`, `atol = 1e-12`, `max_iter = 50`. Never raises inside jit; failure is reported through `converged = False`.

### 2.3 BDF

- Formula: BDF orders 1–5 in backward-difference form with quasi-constant step size (Shampine & Reichelt 1997; SciPy `bdf.py` structure). `γ_k = Σ_{j≤k} 1/j`, `α_k = γ_k`, error constant `1/(k+1)` (pure BDF, `κ = 0`). The NDF `κ` values are a one-line change, not used.
- Differences array `D` of fixed shape `(8, n)`; order `k` is a traced integer, and rows `> k` are masked, never sliced. A step-size change by factor `r` rescales `D[:k+1]` by `(R(k,r) U(k))ᵀ`, built as masked 6×6 matrices.
- Corrector: simplified Newton on `(I − cJ)Δ = c f(t, y) − ψ − d`, `c = h/α_k`, at most 4 iterations, rate-based convergence test with `newton_tol = max(10ε/rtol, min(0.03, √rtol))`, scale `atol + rtol·|y_pred|`. `J = jacfwd(rhs)` is kept across steps and refreshed only when the corrector fails with a stale `J`. The LU of `I − cJ` is refactored when `h` or the order changes. Non-finite `f` counts as corrector failure. The corrector is separate from § 2.2 `newton`.
- Error control: `‖err‖ = RMS(err/(atol + rtol|y_new|))`, `err = d/(k+1)`. Reject if `> 1` and shrink `h` by `max(0.2, safety·‖err‖^(−1/(k+1)))`. On corrector failure with a fresh `J`, halve `h`. `safety = 0.9(2·4+1)/(2·4+n_iter)`.
- Order and step selection after `k+1` equal steps: compare error estimates at orders `k−1, k, k+1` (`k+1 ≤ max_order`). Pick the order with the largest step factor and grow `h` by at most 10×.
- The last step is clipped to land exactly on `tf`. Initial step by Hairer's rule (order 1) unless `h0` is given.
- This is error-per-step control, so the global error of order `k` scales like `rtol^(k/(k+1))`, not like `rtol`. Endpoint only, no dense output yet.
- Failure (`h <` 10 ulp of `t`, or `max_steps` attempts) returns `success = False` and never raises.

### 2.4 DAE

- API: `bdf(rhs, t0, y0, tf, p, *, n_diff=None, ...)`, `n_diff` static; `None` (or `n`) takes the § 2.3 ODE path unchanged. Semi-explicit index 1 only (`g_z` nonsingular). `y0` must be consistent; `bdf` does not check or repair it: call `newton.consistent_init` first.
- Corrector: `(M − cJ)Δ = c·rhs(t, y) − M(ψ + d)`, `M = diag(1 × n_diff, 0 × rest)`. Algebraic rows are scaled by `1/c`, so the iteration matrix rows are `I − cJ_f` (differential) and `−J_g` (algebraic), with right-hand side `c f − ψ − d` and `g`: Newton on `g = 0`, all rows O(1) as `h → 0`. Same convergence test, Jacobian reuse and LU policy as § 2.3.
- Error estimate, step-size and order control use all components with the § 2.3 norm (index 1: the algebraic components carry a BDF error of the same order). No exclusion or scaling of algebraic components.
- Starting derivative: `D[1] = h·y'0`, `x'0 = f(t0, y0)`, `z'0 = −g_z⁻¹(g_t + g_x x'0)` from one `jax.jvp` of `g` in `(t, y)` with tangent `(1, [x'0; 0])` and a dense solve with `g_z` (`bdf.initial_derivative`). The initial-step heuristic uses `y'` in place of `f`, evaluated the same way at the perturbed point.
- Non-finite `rhs` (e.g. Akzo's `√y2` with `y2 < 0`) counts as corrector failure, as for ODEs.

### 2.5 Sensitivities

- Forward mode: `jax.jacfwd` of `bdf(...).y` with respect to `p` or `y0` (ODE and DAE paths). Discretize-then-differentiate: the result is the exact derivative of the discrete BDF map along the realized step sequence.
- Frozen step sequence: `h` (initial and every update), the error norms `‖err‖` at orders `k−1, k, k+1`, the step factors, the corrector's `‖Δ‖` (convergence and rate tests) and `J` carry no tangents (`lax.stop_gradient`). Order, rejection, refresh and refactor decisions are booleans of these. Reason: `h(p)` is piecewise smooth (order switches, rejections, clipping onto `tf`), so tangents through it add noise of order `rtol/h` and jumps; the frozen-step derivative is smooth and converges to `∂y/∂p` as `rtol → 0`.
- Corrector tangent: with `J` frozen, the tangent of the simplified Newton iteration contracts at the same rate as the primal and converges to the implicit-function-theorem tangent `(I − cJ)⁻¹ ∂F/∂p`; the `J`-tangent term multiplies the residual and vanishes at convergence. Measured: an extra tangent-only correction with the stale LU, or with the exact `J(y_new)`, changes `E_S` by < 1% (vdpol 82.98 → 83.00, akzo 62.6 → 63.4), so none is applied. The sensitivity error is integration error of the frozen-step scheme (step control only sees `y`, not `S`), about 10–25× the primal error in the same metric.
- NaN safety: values that can be `inf` in an unselected branch (`err^(−1/(k+1))` at `err = 0`, `dn/dn_old` at the first iteration) are tangent-free, so no NaN reaches a selected tangent.
- Primal results are bit-identical to the version without sensitivity support (stop_gradient is the identity on values).
- Consistency for DAEs: `y0` is fixed by the caller; if `p` enters `g`, pass a consistent `z0(p)` to get the consistent initial sensitivity. The algebraic tangent satisfies the differentiated constraint `g_x S_x + g_z S_z + g_p = 0` to corrector tolerance.
- Cost: one `jacfwd` integration carries `n_p` tangents through the same loop (no extra steps, factorizations or Jacobians).

### 2.6 Continuation and stability

- `continuation(F, u0, lam0, lam_end, *, u_scale=1, lam_scale=1, ds, ds_min, ds_max, max_steps, cos_min, **newton_kw) -> Branch(u, lam, dlam, fold_u, fold_lam, success)` follows the solutions of $F(u, \lambda) = 0$, first towards `lam_end`, until $\lambda$ leaves the interval. The last point lies on its end.
- With $v = u/u_\mathrm{scale}$, $\mu = \lambda/\lambda_\mathrm{scale}$ and $\langle a, b\rangle = \tfrac1n \sum a_{v,i} b_{v,i} + a_\mu b_\mu$, a step solves $F = 0$ together with $\langle t, w - w_0\rangle = \Delta s$ by § 2.2 Newton from $w_0 + \Delta s\, t$. The tangent $t$ has unit norm and keeps its orientation through $\langle t_\mathrm{old}, t\rangle > 0$. The bordered system stays regular at a simple fold. Rows are scaled by $1/\max_j |J_{ij}|$ (§ 4.3).
- $\Delta s$ is halved when Newton fails or when $\langle t_\mathrm{old}, t\rangle \le$ `cos_min` (0.9), and grows by 1.5 on nearly straight parts. Below `ds_min` or after `max_steps`, `success` is false and the points found are returned.
- Turning points are where the $\lambda$ component `dlam` of $t$ changes sign. They are located by regula falsi on $\Delta s$ to $|t_\mu| < 10^{-7}$, so the error in $\lambda$ is of order $t_\mu^2$. Two folds within one step can be missed; the limit on the turn of $t$ guards against it. Branches not connected to the start are not found.
- `growth_rate(F, u, lam, n_diff=None)` is the largest real part of the eigenvalues of $\partial F/\partial u$, for a DAE in the § 2.1 form of $J_{xx} - J_{xz} J_{zz}^{-1} J_{zx}$. Negative means stable. The sign of `dlam` shows a change of stability at folds only.
- Checks: for a stirred tank with $\mathrm{Da} = \frac{x}{1-x} e^{-Bx}$, $B = 8$, both folds equal $x(1 - x) = 1/B$ and their $\ln \mathrm{Da}$ to $10^{-10}$, the branch follows the closed form to $10^{-8}$, and the growth rate equals $\max(-1, Bx - 1/(1-x))$, positive between the folds only. A cooled tank that loses stability without a fold has the growth rate of its closed-form trace and determinant, also with the rate as an algebraic unknown. A branch that ends in the interval reports `success` false.

## 3 Thermodynamics

### 3.1 Component data

- Gas constant `R = 8.31446261815324 J/(mol K)` (CODATA 2018, exact: `N_A k_B`). Enthalpy reference: elements in their standard state at 298.15 K, so a pure ideal gas at 298.15 K has `H = Hf`.
- `components(*names)` returns a frozen `Components` pytree (`names` static; arrays `M` kg/mol, `Tc` K, `Pc` Pa, `omega`, `Hf` J/mol, `cp` (n, 5), `atoms` (n, 4) counts of C, H, O, N) in the order given. Available: H2, CO2, CO, CH4, H2O, N2, C2H6, C3H8, nC4H10.
- User records: `components` also takes `Component(name, M, Tc, Pc, omega, Hf, cp, atoms=(0, 0, 0, 0))` records, mixed with built-in names in any order. A record must have finite values, positive `M`, `Tc` and `Pc`, five `cp` coefficients and four non-negative integer atom counts; duplicate names raise `ValueError`. Checks: a record with the built-in CH4 values gives identical arrays and PR enthalpy; argon as a record has `h_ig = 5/2 R (T − 298.15)` to 1e-14, and its CH4–argon PT flash at 20 bar equals `thermo` `FlashVL` with the same constants (phase count equal on 140–160 K, two-phase at 145 and 150 K, β, x, y within 1e-6, measured 3e-8), with fugacity equality to 1e-10.
- Sources: `M` from IUPAC atomic weights; `Tc`, `Pc`, `omega` from each fluid's reference equation of state (CoolProp tables); `Hf` (ideal gas, 298.15 K) from the Active Thermochemical Tables; ideal-gas `Cp/R = a0 + a1 T + a2 T² + a3 T³ + a4 T⁴` from Poling, Prausnitz & O'Connell, 5th ed., App. A § C, valid 50–1000 K (nC4H10 200–1000 K).
- Checks: each value equals its cited table (relative 1e-12). Against independent compilations: Tc within 0.2 %, Pc within 0.6 %, ω within 0.01 (PSRK table); Hf within 0.5 kJ/mol (NIST WebBook); Cp within 2 % of the TRC ideal-gas correlation over 298.15–1000 K (measured 1.7 %, CO2 near 900 K).

### 3.2 Peng-Robinson

- Peng & Robinson (1976): `a_i(T) = Ωa R² Tc² / Pc · [1 + κ_i(1 − √(T/Tc))]²`, `κ = 0.37464 + 1.54226 ω − 0.26992 ω²`, `b_i = Ωb R Tc / Pc`, with `Ωa = 0.4572355289213822`, `Ωb = 0.07779607390388846` (the critical conditions `∂P/∂v = ∂²P/∂v² = 0` at `Tc`, `Pc`; tested).
- Mixing: `a_ij = (1 − k_ij) √a_i √a_j`, `a = Σ x_i x_j a_ij`, `b = Σ x_i b_i`; `kij` symmetric `(n, n)`, zero diagonal, default zeros. `A = aP/(RT)²`, `B = bP/(RT)`.
- Cubic `Z³ − (1 − B)Z² + (A − 3B² − 2B)Z − (AB − B² − B³) = 0`. Real roots in closed form (trigonometric for three, Cardano for one), then three Newton steps on values. Liquid root: smallest real root `> B`; vapour root: largest real root; with one real root both are that root. With three real roots at most one lies below `B` (`f(B) = −2B² < 0`), so the liquid root is the smallest root if it exceeds `B`, else the largest. `pr_distinct_roots` reports whether liquid and vapour roots differ.
- Derivatives through the root by the implicit function theorem: one Newton step from the stop-gradient root with `f'` frozen, so the tangent is `−f_θ / f_Z`. Infinite at the spinodal (`f_Z = 0`), finite elsewhere.
- `ln φ_i = (b_i/b)(Z − 1) − ln(Z − B) − A/(2√2 B) (2 Σ_j x_j a_ij / a − b_i/b) ln[(Z + (1+√2)B)/(Z + (1−√2)B)]`; residual Gibbs energy `g_res = Σ x_i ln φ_i`.
- `pr_lnphi(T, P, x, comps, kij=None, phase="vapor") -> (ln φ, Z)`, jitted, `phase` static: `"liquid"`, `"vapor"` or `"stable"` (the root with lower `g_res`).
- Checks: Z and ln φ against `thermo` `PRMIX` with the same constants to 1e-8 relative (ln φ with a 1e-10 absolute floor; measured 5e-14) on Sabatier gas (300–900 K, 1–50 bar), a C1–C4 mixture and water-rich liquid, with and without `kij`, both roots where three exist; stable-root choice agrees with thermo. Independent of thermo: critical conditions to 1e-9, the second-virial limit at 10 Pa, `ln φ_i = ∂(n g_res)/∂n_i` by autodiff, `jacfwd` in T, P, x against central differences.

### 3.3 PT flash

- `flash_pt(T, P, z, comps, kij=None) -> FlashResult(beta, x, y, two_phase, converged)`, jitted, fixed shapes; vapour-liquid only; `z_i ≥ 0`. Components with `z_i = 0` stay absent (`ln W_i = −∞` in the stability test, excluded from the Rachford-Rice bounds, zero in x and y). `converged` is false if a tangent-plane distance is not finite, or if the feed is unstable and no physical split is accepted (the inner Newton did not converge, $\beta \notin (0, 1)$ or a value is not finite); a stable one-phase result is converged.
- Initial K: Wilson, `K_i = Pc_i/P exp(5.373(1 + ω_i)(1 − Tc_i/T))`.
- Stability (Michelsen 1982): `d_i = ln z_i + ln φ_i(z)` (stable root); vapour-like `W = zK` and liquid-like `W = z/K` trials, successive substitution `ln W_i = d_i − ln φ_i(w)` with the lower-Gibbs root, `tm = 1 + Σ W_i(ln W_i + ln φ_i(w) − d_i − 1)`. Two phases if the more negative non-trivial `tm < −1e-9` (trivial: `max |w − z| < 1e-6`).
- Two phases: K from that trial (`w/z` or `z/w`); successive substitution with Rachford-Rice until `max |Δ ln K| < 1e-8` (≤ 500 iterations; near the critical point substitution is slow but robust, Newton from a rough K is not), then damped Newton (§ 2.2) on `u = (ln K, β)` with residual `[ln K + ln φ_V(y) − ln φ_L(x), Σ(y − x)]`, `x = z/(1 + β(K − 1))`, `y = Kx`; liquid root for x, vapour root for y. A split is accepted only if that Newton converged, $0 < \beta < 1$ and the values are finite; otherwise the one-phase values below are returned as a fallback with `two_phase` and `converged` false.
- Rachford-Rice: Newton safeguarded by bisection on the negative-flash interval `(1/(1 − K_max), 1/(1 − K_min))` over components with `z_i > 0`. If K does not straddle 1, the open side is bounded at ±1e6 and the result is `β > 1` (all K > 1) or `β < 0` (all K < 1).
- Derivatives: one implicit-function Newton step from the stop-gradient solution, so `jacfwd` of β, x, y in T, P, z is `−J⁻¹ ∂F/∂θ`.
- One phase: `x = y = z`; with distinct roots `β = 1` if the vapour root has the lower `g_res`; with one real root `β = 1` if the phase identification parameter `v(∂²P/∂T∂v / ∂P/∂T − ∂²P/∂v² / ∂P/∂v)` (Venkatarathnam & Oellrich 2011) is `≤ 1`; else `β = 0`.
- Checks: against `thermo` `FlashVL` (PR, same constants, tolerances tightened) on a C1–C4 grid (200–400 K, 1–50 bar), a water–gas knock-out grid (280–380 K, 1–30 bar) and ±0.01 K, ±0.5 K around thermo's bubble and dew temperatures: phase count equal, β, x, y within 1e-6 (measured 4e-8; thermo's own fugacity residual is ~2e-8); one-phase liquid/vapour label equal to thermo's on a 150–450 K, 1–100 bar grid. Feeds with absent components equal the reduced mixture's flash. Independent: fugacity equality to 1e-10 and material balance to 1e-14 at every two-phase point; Rachford-Rice vs `brentq` to 1e-12; `jacfwd` vs central differences. With the inner Newton replaced by a test double (converged at $\beta = 1.3$, or not converged) an unstable feed reports `converged` and `two_phase` false, while stable vapour and liquid feeds stay converged.

### 3.4 Enthalpy

- Ideal gas: `cp_ig(T) = R Σ_k a_k T^k` (§ 3.1 coefficients); `h_ig(T) = Hf + R Σ_k a_k (T^{k+1} − T0^{k+1})/(k+1)`, `T0 = 298.15 K`, so `h_ig(T0) = Hf` (elements reference, § 3.1). Ideal-gas H does not depend on P.
- Phase: `pr_h(T, P, x, comps, kij=None, phase="vapor") = Σ x_i h_ig,i(T) + H_dep`, `H_dep = RT(Z − 1) + (T da/dT − a)/(2√2 b) ln[(Z + (1+√2)B)/(Z + (1−√2)B)]`; `da/dT` by forward-mode autodiff of `a(T) = xᵀ a_ij(T) x`; root choice as § 3.2.
- Checks: cp and its integral equal `thermo`'s polynomial `HeatCapacityGas` (1e-12) and `quad` (1e-10); `H_dep` and `H` against `thermo` `PRMIX` and `CEOSGas`/`CEOSLiquid` `H_reactive()` to 1e-8 relative (measured 5e-14), both roots, with kij; `H_dep = −RT² ∂g_res/∂T` by autodiff of § 3.2 (1e-9); gradients vs central differences.

### 3.5 Saturation points and PH flash

- `bubble_T(P, z)`, `dew_T(P, z)`, `bubble_P(T, z)`, `dew_P(T, z)` → `Saturation(value, w, converged)`, `w` the incipient phase. Unknowns `u = (ln K, ln s)`; bubble: `y = zK`, residual `[ln K + ln φ_V(y) − ln φ_L(z), Σ zK − 1]`; dew: `x = z/K`, `[ln K + ln φ_V(z) − ln φ_L(x), Σ z/K − 1]`. Start: Wilson K with `s` from the Wilson sum (closed form in P, bisection in ln T on 20–3000 K). Or `guess=` a nearby `Saturation` (continuation: `K = w/z` or `z/w`, same `s`), which extends a phase envelope towards the critical point. Newton (§ 2.2) then one implicit-function step (§ 3.3). `converged` is false at the trivial solution (`max |ln K| < 1e-4`).
- `flash_h(T, P, z, r) = β pr_h(y, vapor) + (1 − β) pr_h(x, liquid)` for two phases, `pr_h(z, stable)` for one.
- `flash_ph(P, H, z, comps, kij=None, T_lo=150, T_hi=1000) -> (T, FlashResult, converged)`: Newton on `flash_h(T) = H` with `dH/dT` from forward-mode autodiff through `flash_pt`, safeguarded by bisection in `[T_lo, T_hi]`; then one implicit-function step, so `T` has derivatives in P, H, z. If `H` is outside `[h(T_lo), h(T_hi)]`, `converged` is false and `T` is the bracket end reached (no extrapolation).
- Checks: saturation T and P against `thermo` `FlashVL` (VF = 0, 1) within 1e-6 relative (measured 1e-11), incipient-phase fugacity equality 1e-10, and `flash_pt` changes phase count 0.01 K (or 10 Pa) either side. PH round trip to 1e-8 K (measured 3e-13) in one- and two-phase regions and 0.05 K from both phase boundaries; thermo's enthalpy at a PT flash returns thermo's T within 1e-5 K (measured 5e-7, limited by thermo's flash); adiabatic mixing closes energy to 1e-8 (measured 2e-16); derivatives of `bubble_T` and of `flash_ph`'s T vs central differences.


### 3.6 Reaction sets

- `reactions(species, equations, law, k, per="m3")` returns a frozen `Reactions` pytree (`nu`, `k` data; `species`, `law`, `per` static) that any reactor can use. `species` is a `Components` set or a sequence of names, in the order of `Stream.n`. `equations` has one mapping `{species: coefficient}` per reaction, negative for reactants, so the coefficients do not depend on the species order. `nu` is (n_rxn, n_species).
- `law(stream, k) -> (n_rxn,)` gives the rates at the local `T`, `P` and composition, in mol/s per `per`: `"m3"` of reactor or `"kg"` of catalyst. `k` holds the kinetic parameters: a number, an array (a list or tuple becomes one) or a mapping of these, stored as float64.
- `rx.rates(s, k=None)` evaluates the law and `rx.source(s, k=None) = νᵀ r` the net production of each species. `k` replaces the stored parameters, for example under differentiation; other names or shapes than the stored ones raise `ValueError` instead of broadcasting. Factors per reaction, such as effectiveness (§ 6.4), multiply `rates` before `nu.T @`.
- Checked at construction, else `ValueError` naming the reaction: species names are known and unique, coefficients are finite and not all zero, and the law returns shape (n_rxn,). With a `Components` set, each reaction must also conserve mass within 1e-3 of the mass converted (molar masses are rounded data), and C, H, O and N exactly when every participant has atom counts (§ 3.1). A species without counts leaves the mass balance only; names alone leave neither. The physical units of the law's result cannot be checked: `per` declares them, and `cstr` requires the matching amount (§ 4.2).
- `sabatier.REACTIONS` is the set of § 6.1–6.2 per kg of fresh catalyst, with parameters `sabatier.KINETICS`. `rates` and `thiele` take the same parameters as `kinetics`, so effectiveness factors can follow a changed set.
- Checks: a chain A → B → C defined once gives the closed-form outlets of a CSTR (1e-10 relative) and a plug-flow reactor (1e-7), and its holdup form settles at the steady CSTR (1e-6). Both rate constants are recovered from the outlet composition to 1e-8. The Sabatier set in a CSTR and in plug flow matches a separate NumPy Xu-Froment implementation solved with SciPy (1e-8 and 1e-6 relative), with C, H and O conserved to 1e-12. Its derivatives in all kinetic parameters equal central differences to 1e-5. A `Flowsheet` keeps the set's parameters read-only, and assembly rejects a set that balances under other component data than the model's. Unbalanced reactions, wrong shapes, a swapped species order and a missing catalyst mass are rejected.

## 4 Flowsheet API

### 4.1 Streams and enthalpy models

- `Stream(T, P, n)`: frozen pytree; `T` K, `P` Pa, `n` component molar flows mol/s in the `Components` order. Total flow `F = Σ n` and composition `z = n / F` are derived, never stored. At `F = 0`, `z` is a uniform placeholder `1/nc` (the `n/F` branch is guarded so gradients stay finite).
- An enthalpy model is a function `h(stream) -> W`, the enthalpy flow on the elements reference (§ 3.1), so heats of reaction need no separate term. `pr_model(comps, kij=None)`: `F · flash_h(T, P, z, flash_pt(T, P, z))` (§ 3.3–3.5), zero at `F = 0`. `ideal_gas_model(comps)`: `n · h_ig(T)` (§ 3.4). Any other function with the same signature works, such as a constant-cp model.
- `PropertyModel(comps, h, flash=None, kij=None)` pairs an enthalpy function with the components it assumes and, optionally, a matching `flash(T, P, z) -> FlashResult` (§ 3.3 fields). Calling it evaluates `h`. `pr_model` returns one whose flash is `flash_pt` with the same `comps` and `kij`; `ideal_gas_model` returns one without a flash. Assembly uses `comps` for the checks in § 4.3.

### 4.2 Unit residuals

- A custom unit uses the same public `Unit` wrapper as a built-in unit. Write a pure function `unit(ins, outs, p, h) -> residual` that returns a fixed-length, one-dimensional JAX array of unscaled residuals in SI. `ins` and `outs` are tuples of `Stream` values in the exact order of the stream names in `Unit.ins` and `Unit.outs`. Use a consistent component order in `Stream.n` throughout the flowsheet. `p` holds unit variables (numbers or arrays) and may hold constants such as component data or a rate function. `h` is the enthalpy-flow model and can be ignored by units without an energy equation. Use JAX array operations on traced values so that the solver can evaluate and differentiate the residual.
- The [custom unit example](../examples/custom_unit.py) splits a feed into cooled and bypass outlets. Each outlet stays at feed pressure, and the bypass keeps the feed temperature. The cooled branch satisfies `h(cooled) − (1 − bypass_fraction) · h(feed) + UA · (T_cooled − T_wall) = 0`. The duty removed is evaluated at the cooled outlet temperature. With `Cp = 30 J/(mol K)`, `UA = 30 W/K`, a `300 K` wall and a quarter of the `380 K`, `4 mol/s` feed bypassing the cooler, the cooled outlet is `360 K` and the bypass is `380 K`.
- `mixer` (nc + 2): `n_out = Σ n_in`, `P_out = min P_in`, `h(out) = Σ h(in)`.
- `splitter`, `p = {s}` (m(nc + 2) for m outlets): outlet k gets the fraction `s_k` of the inlet (`s` has m − 1 entries, the last outlet the rest), at the inlet T and P.
- `separator`, `p = {xi}` (2(nc + 2)): `n_0 = ξ ⊙ n_in`, `n_1 = (1 − ξ) ⊙ n_in`, both at the inlet T and P; no energy balance (an idealized component split).
- `heater`, `p = {Q, dP = 0}` (nc + 2): `n_out = n_in`, `P_out = P_in − dP`, `h(out) = h(in) + Q`.
- `flash_drum`, `p = {Q, dP = 0, comps, kij = None}` or `p = {Q, dP = 0, flash}`, `outs = (vapour, liquid)` (2nc + 4): with `r` the PT flash of the feed at `(T_V, P_V)` (`p["flash"]`, else `flash_pt` with `p["comps"]` and `p["kij"]`, else the property model's flash), `n_V = F_in β y`, `n_L = F_in (1 − β) x`, `T_L = T_V`, `P_V = P_in − dP`, `P_L = P_V`, `h(V) + h(L) = h(in) + Q`. A one-phase feed gives a zero-flow outlet (`β = 0` or `1`), so the same equations hold on both sides of a phase boundary; the residual is continuous there, its Jacobian is not. If the flash is not converged (§ 3.3), the 2nc flow rows of `flash_drum` and the enthalpy of `pr_model` (§ 4.1) are NaN, so Newton's finite check (§ 2.2) or an optimizer rejects the point instead of accepting one-phase fallback values; a zero-flow feed or stream is exempt (its composition is a placeholder, § 4.1).
- `cstr`, `p = {V, Q, dP = 0, reactions}` with a set of § 3.6 per m³, `p = {W, Q, dP = 0, reactions}` with one per kg of catalyst (W in kg; assembly rejects a unit with both V and W), or `p = {V, Q, dP = 0, nu, rate}` (nc + 2): `n_out = n_in + V νᵀ rate(out)`, `P_out = P_in − dP`, `h(out) = h(in) + Q`; `rate(stream) -> (n_rxn,)` mol/(m³ s) at the outlet (perfect mixing), `ν` (n_rxn, nc) negative for reactants (§ 1). With `reactions`, an optional `k` replaces the set's kinetic parameters; an array `k` can be overridden by name or listed in `free` (§ 4.3). Assembly checks that the species of a set in `p["reactions"]` of any unit equal the property model's components, in order, and that at least one inlet and one outlet have as many components (a coolant stream may differ); when the model has component data, each set is checked again for conservation against it (§ 3.6). A set passed through `solve_steady(p=...)` is not checked.
- Checks: the mixer reaches the closed-form constant-cp mixing temperature to 1e-10 relative; splitter and separator outlets equal the closed form to 1e-13; an adiabatic first-order exothermic CSTR equals `brentq` on its scalar energy balance to 1e-10; a Sabatier CSTR conserves C, H, O to 1e-14. With `pr_model`, against `thermo` (slow suite): the PR mixer outlet T equals thermo's PH flash of the summed enthalpy within 1e-5 K (measured 4e-7), the heater duty equals thermo's enthalpy change within 1e-6 relative (measured 6e-10), and an adiabatic drum letdown (two-phase, and all-vapour with an exactly zero liquid flow) gives thermo's T within 1e-5 K and β within 1e-6, with material balance to 1e-14. Zero-flow streams give finite enthalpy and gradients; the drum Jacobian (`jacfwd`) equals central differences to 1e-6 (measured 2e-9). Under a forced flash failure the drum residual and `pr_model` enthalpy are not finite, and `solve_steady` on a PR drum reports `converged` false (it converges without the failure).

### 4.3 Flowsheet and EO assembly

- `streams` maps names to `Stream` values. Streams produced by a unit supply initial guesses for all their fields. Streams without a producing unit are fixed feeds. In `Unit(name, fn, ins, outs, p, free=(), dyn=None, states={})`, `free` lists the keys in `p` whose values are initial guesses for unknowns. Other parameters are fixed during a solve. To warm start a new `solve_steady` call, use previously solved produced streams as guesses and put the new feeds in `streams`. Carry over solved free variables through their guesses in `Unit.p` when needed.
- Degrees of freedom are the number of scalar unknowns minus the number of residual equations. Each produced stream contributes `nc + 2` unknowns, and each free parameter contributes its scalar entries. `Spec(stream, var, value)` adds one equation for a produced stream using `"T"`, `"P"`, `"F"` or a zero-based component index. For example, add a spec for outlet `T` and free the heater duty `Q` when you want the solver to determine the duty. Assembly requires zero degrees of freedom. The model and its equations determine whether a well-conditioned root exists.
- `assemble(streams, units, specs, h) -> (residual, u0, unpack, feeds)` builds the system without solving. `u0` packs the produced-stream guesses and free variables. `residual(u, feeds, p=None)` concatenates the unscaled unit residuals in unit list order, followed by spec residuals in spec list order. `unpack(u, feeds)` reconstructs the stream and free-variable mappings. The residual accepts replacement feeds with the same names and shapes and unit parameter overrides by name as described in § 5.1. This interface exposes the equations for independent evaluation and differentiation.
- Structural errors raise `ValueError` before any solve and identify the offending name: a duplicate unit name, a unit name starting with `spec ` (reserved for spec row labels), duplicate free keys within a unit, an unknown stream, a stream produced by two units, a stream consumed twice (use a splitter for a branch), a spec on a feed, two specs on the same stream variable, a non-scalar spec value, a spec `var` other than `T`, `P`, `F` or a component index in range, a free key absent from `p`, and degrees of freedom ≠ 0 (the message lists the free unit variables and the specs). When `h` is a `PropertyModel` (§ 4.1), also before tracing: every stream must have one flow per model component, and a unit's `p["comps"]` must have the model's names in the same order. A unit function may carry `fn.check(p, h)`, called before tracing, that raises `ValueError` for an unusable configuration; `flash_drum`'s check requires a flash (§ 4.2) and, when it uses its own `comps` with a PR model, the same `kij` (a traced `kij` cannot be compared and raises `ValueError`; a `kij` overridden through `p` is not checked). Checks: each of these errors is raised with the unit or stream name; a drum driven by a user `PropertyModel` (constant-cp enthalpy, constant-K flash) equals the binary Rachford–Rice closed form `β = −(z₁a + z₂b)/(ab)`, `a = K₁ − 1`, `b = K₂ − 1`, to 1e-12, with zero duty to 1e-9.- Each call to `solve_steady(streams, units, specs, h, p=None, **newton_kw) -> (streams, free, NewtonInfo)` assembles the system and runs Newton (§ 2.2). It scales the residual rows by `1 / max_j |J_ij|` at the initial guess, fixed during the solve. Row scaling leaves the Newton step unchanged and balances the line-search merit function across mol/s, Pa and W rows. Check `info.converged` before using the returned streams. The Newton convergence test uses the weighted step and a finite residual (§ 2.2). The custom unit supplies the physical balances and any model assumptions.
- `Flowsheet(streams, units, specs, h)` freezes the definition and its defaults. It copies stream and unit parameter mappings into read-only mappings, freezes unit, spec, port and free-key sequences as tuples, and snapshots numeric buffers. Residual, holdup and enthalpy callables remain bound to the definition and should be pure.
- `prepare_steady(plant, **newton_kw) -> solve` assembles once. Call `solve(feeds=None, *, p=None, guess=None) -> (streams, free, NewtonInfo)` with the same return order and scaling as `solve_steady`. The compiled kernel recalculates the scale from the starting guess, feeds and parameters for each call and holds it fixed during Newton. Repeated changes in input values reuse the compilation when parameter override keys and input shapes are fixed.
- Pass any subset of feeds as `{stream: Stream}` in `feeds`. In `guess` pass any subset of produced streams, or a whole previous stream solution. Feed entries in `guess` are ignored. Omitted values, including all free-variable guesses, start from the definition each call.
- Prepared, sequential and dynamic inputs share the same rules for named `p` overrides. Use a nested mapping `{unit: {key: value}}` of existing non-free real numeric parameters. Each override keeps the shape of its `Unit.p` entry and must work as a traced float64 value. Keep array indices, dimensions and other discrete choices fixed in the unit definition alongside callables and component data. For example, overriding an integer index converts it to float64, which JAX cannot use for indexing. Unknown names or keys, shape changes and attempts to override free or static parameters raise `ValueError`. Invalid mapping or `Stream` types raise `TypeError`. Feed and guess fields also use float64 and retain their original shapes.
- `diagnose(streams, units, specs, h, *, free=None, p=None, top=5) -> Diagnosis` evaluates the assembled residual at `streams` (a `solve_steady` result or a guess) with `free` values of free variables by unit. `Diagnosis.rows` maps each unit name and each spec (`"spec stream.var"`) to its `[start, stop)` rows in residual order. `largest` lists the `top` finite rows by `|r_i| / max_j |J_ij|` at that point (unscaled where the Jacobian row is zero or not finite), labelled `unit[k]` for local row k or `spec stream.var`. `nonfinite` names the rows that are NaN or infinite, and `property_failures` the streams whose `h(stream)` is not finite, such as a failed flash in `pr_model` (§ 4.1). The degrees-of-freedom error also lists the equations per unit.
- Checks (diagnostics): row ranges are contiguous and cover the unknowns; at a solution every scaled row is below 1e-10; a spec value moved by 2 K is the largest row with scaled residual 2 to 1e-12; a duty off by 1 kW names the CSTR energy row only; an enthalpy model that fails above 400 K names the hot stream and the one row that evaluates it; a forced flash failure names the drum's 2nc flow rows, plus its energy row and the feed under `pr_model`.
- Checks: an isothermal recycle (mixer, CSTR with outlet T specified and duty free, component separator, purge splitter) equals its closed form to 1e-10 relative; the component balance with the reaction term closes to 1e-12 and the energy balance with the duty to 1e-9 relative (measured 2e-16); freeing the purge fraction and specifying the purge flow returns the fraction to 1e-10; each structural error is raised with the offending name. With `pr_model` (slow suite): a cooler, flash drum and vapour recycle closes the component balance to 1e-12 and energy to 1e-8 relative, and the drum β equals `thermo`'s PT flash of the drum feed within 1e-6 (measured below 1e-8).

### 4.4 Sequential-modular solve

- `solve_sequential(streams, units, specs, h, tears, *, p=None, wegstein=True, tol=1e-10, max_iter=500, q_bounds=(-5, 0), **newton_kw) -> (streams, free, info)`. Set feed values in `streams` and pass numeric unit overrides through `p` (§ 4.3). The Python driver evaluates units in order. Each local Newton solve (§ 2.2) uses the overrides and solves the unit residual and outlet specs for its outlets and free keys. A unit whose inlet is neither a feed, a tear nor an earlier outlet raises `ValueError`. Tears are iterated by direct substitution or Wegstein, element-wise: `s = Δg/Δx`, `q = clip(s/(s − 1), q_bounds)`, `x ← q x + (1 − q) g(x)`. Converged when the max relative tear change is below `tol`; an acyclic plant (no tears) converges in one pass. `info`: `converged`, `passes`, `unit_newton_iters`, `history`.
- Checks: on Williams-Otto, SM with Wegstein and with direct substitution equals the § 4.3 solution to 1e-8 relative (measured 1e-10).

### 4.5 Dynamic flowsheet

- A unit with holdup carries `dyn(ins, outs, p, h, M) -> (dM/dt, g)`; `cstr_holdup` is the holdup form of `cstr`: component holdups `M`, outlet composition `M/ΣM`, outlet total flow `F_in + Σ V νᵀ rate` (constant total holdup, perfect level control), energy quasi-steady. At `dM/dt = 0` it is the steady `cstr`.
- `assemble_dynamic(streams, units, specs, h, holdups, *, p=None) -> (rhs, y0, n_diff, unpack, pack)` builds a semi-explicit index-1 DAE in the § 2.1 form for `bdf`. The state is `y = [holdups; § 4.3 unknowns]`, with internal states (§ 4.8) in the first block. Units without `dyn` and the specs stay algebraic. Start from `consistent_init` (§ 2.4).
- Assembly-time `p` declares the parameter keys and their defaults in the packed DAE input. `pack(feeds, p=None)` requires all feed names and accepts any subset of the declared parameter keys. It validates names and shapes before flattening. Omitted parameters use their assembly defaults on each call. Use the resulting vector with `rhs(t, y, p)` or `unpack(y, p)`. Numeric overrides reach both the algebraic residuals and holdup callbacks. With no declared parameter keys, `pack(feeds)` keeps the original feed-only vector layout.
- Checks: an inert tank (holdup M, flow F) gives the analytic outlet step response 1 − exp(−tF/M) at t = M/F and 2M/F to 1e-7 (measured 1e-10). A +10 % feed step on Williams-Otto, integrated to 5 h at rtol 1e-8, equals the § 4.3 steady state at the new feed to 1e-6 relative (measured 1e-13), and at 10, 30 and 120 s its effluent fractions equal the reactor balances written directly as an ODE (SciPy Radau, no eoflow code) to 1e-7 (measured 1e-11).

### 4.6 Williams-Otto benchmark

- `benchmarks/williams_otto.py`: Zhang et al. (2025, arXiv:2509.21077) Supplementary Eqs. S45–S52, the EO form of Biegler, Grossmann & Westerberg (1997) § 8.2.1, with the reactor mass `V ρ` (ρ = 50) in the rates and ROI as printed in S46–S47 (and in arXiv:2511.18998 Annex AN6). Components A, B, C, E, P, G; mass basis; rates `a_i exp(−b_i/T) x_j x_k V ρ` with T in hundreds of °R; mixer, adiabatic `cstr`, decanter (`separator` removing G), a custom column unit (product P = P_in − 0.1 E_in), purge `splitter` (η).
- Units: the model runs in the source's units, the one exception to § 1, because the published ROI and prices are defined in them. The formulation sources state none; the Williams-Otto convention (Hoppe et al. 2020: klb, h, °R, ρ = 50 lb/ft³) gives flows in klb/h. Everything reported or plotted is converted to SI (kg/s, K, kg, s).
- The source has no energy balance: a unit-cp enthalpy keeps the residuals square; with no heat of reaction and mass-conserving reactions the adiabatic reactor is isothermal at the feed temperature. (A free duty with an outlet-T spec would be identically zero, pure round-off, and stalls BDF under an absolute tolerance.)
- The optimum is not a point: at fixed T and η the ROI is homogeneous of degree zero in V and the flows, so every common scale that keeps S52 feasible is equally optimal. Convention for pointwise comparisons: `X_OPT` is the largest feasible scale, with the product flow at its cap 4.763. Optimizers are compared by ROI, S52 feasibility, scale-free ratios (feed per reactor volume) and KKT residuals, or pointwise only with the same scale fixed in both.
- `flowsheet(..., guess=...)` ignores feeds in the guess, so a previous solution can be passed whole without undoing a feed change.
- Checks: reactor effluent equals an independent NumPy/`fsolve` solve of S47–S51 to 1e-10 relative at three operating points (measured ≤ 2e-12); mass balance closes to 1e-12; at `X_OPT` the ROI equals the published 121.1 % within 0.05 (measured 121.109 %; a second publication reports a local optimum of 121.03 %), all S52 bounds hold and F_P is at its cap to 1e-6; a 98 % common scale gives the same ROI to 1e-8; a warm start from a whole previous solution after a feed change equals a cold solve to 1e-9.

### 4.7 Diagrams

- `to_mermaid(units, streams=None, labels=None, fmt=".3g", unit="", scale=1.0) -> str`: a left-to-right Mermaid flowchart generated from the flowsheet data: units as boxes, feeds and products as terminal nodes, one edge per stream labelled with its name (or `labels[name]`) and, given solved streams, its total flow × `scale` with `unit`. Report figures are built from solved flowsheets, never with hand-typed values; plotted quantities are in SI.

### 4.8 Internal states

- `Unit(..., states={name: array})` declares internal differential states, such as cell temperatures along a tube. The unit function is then `fn(ins, outs, p, h, x) -> (dx/dt, g)`. `x` maps the state names to float64 arrays, `dx/dt` is a mapping with the same names and shapes, and `g` is a one-dimensional array holding the internal algebraic equations and the outlet equations. The derivatives have unit mass matrix: divide a balance by its capacity before returning it.
- Internal algebraic states, such as wall temperatures without heat capacity or a pressure profile, are array-valued keys of `p` listed in `free` (§ 4.3). `g` must determine them and the outlets at given `x` (index 1, § 2.4).
- One function serves every solve. The steady solvers take `x` as unknowns with the residual `[dx/dt; g]`, `dx/dt` flattened in sorted name order. The values in `states` are the initial guesses, and the solved states are returned beside the free variables: `free[unit][name]`. `assemble_dynamic` moves the states to the differential block. They start from `Unit.states` unless `holdups[unit] = {name: array}` gives other values, for all or some of the names. `unpack` returns them as `holdups[unit][name]`.
- A spec on an outlet variable that the states fix, such as `T` of the last cell, works in a steady solve but makes the dynamic system higher index: `consistent_init` then reports `converged` false.
- The states count as unknowns and their derivatives as equations, so they leave the degrees of freedom unchanged. Steady Newton can fail from a poor guess for the profiles. An integration to late time gives a better one: put its states in new `Unit.states`, since the `guess` of a prepared solve covers streams only.
- Errors, raised before any solve with the unit name: a unit with both `states` and `dyn`, a name used for a state and a parameter, a non-numeric state, a `dx/dt` with other names or shapes, a `g` that is not one-dimensional, a parameter override that names a state, and unknown or misshaped initial states.
- The [cooled tube example](../examples/cooled_tube.py) has N well-mixed cells in series with a reaction A → B, differential mole fractions and temperatures, and algebraic wall temperatures.
- Checks, on the cooled tube: with a constant rate and no heat of reaction, outlet composition and temperature follow the closed form for tanks in series, within 1e-7 in mole fraction and 1e-6 K in the transient and 1e-10 relative at steady state, and approach plug flow at first order in 1/N. With an Arrhenius rate and heat of reaction, the transient matches a separate SciPy Radau solution within 1e-7 and 1e-5 K, and a long integration reaches the steady solution within 1e-8 relative. The coolant duty equals the enthalpy change of the gas, also to 1e-10. Steady and transient sensitivities to the coolant temperature match a closed form and central differences.

## 5 Estimation and optimization

### 5.1 Steady-state sensitivities

- A converged steady state $u^*(p)$ solves $F(u^*, p) = 0$. By the implicit function theorem, with $J_u = \partial F/\partial u$ nonsingular at $u^*$,
  $$\frac{\mathrm{d}u^*}{\mathrm{d}p} = -J_u^{-1} J_p, \qquad J_p = \frac{\partial F}{\partial p}.$$
  `implicit_jacobian(residual, u, args)` (`eoflow/estimate.py`) returns it for any pytree `args`, from one LU factorization of $J_u$ (`jacfwd`, dense LU as in § 2.2). Each leaf of the result has shape `(u.size, *leaf.shape)`.
- Objective gradient, `steady_grad(objective, residual, u, args) -> (f, df/dargs)` for $f(u, p)$:
  $$\frac{\mathrm{d}f}{\mathrm{d}p} = \frac{\partial f}{\partial p} + \frac{\partial f}{\partial u}\frac{\mathrm{d}u^*}{\mathrm{d}p} = \frac{\partial f}{\partial p} - \lambda^\top J_p, \qquad J_u^\top \lambda = \Big(\frac{\partial f}{\partial u}\Big)^{\!\top}.$$
  The adjoint form costs one transposed solve and one vector–Jacobian product, independent of the number of parameters.
- Row scaling of $F$ (§ 4.3) changes neither the root nor $\mathrm{d}u^*/\mathrm{d}p$.
- Use `assemble`'s `residual(u, feeds, p=None)` to differentiate steady residuals with respect to feeds and numeric unit parameters. The residual and `solve_steady(..., p=None)` merge the parameter mapping over `Unit.p`. The free variables in the state take precedence over entries with the same key. The validated numeric inputs in §§ 4.3–4.5 have traceable values and fixed names and shapes during differentiation. Sequential iteration runs in Python. Dynamic `pack` exposes the declared numeric inputs as a flat JAX array.
- Williams–Otto decisions (§ 4.6): `decision_problem(x0) -> (residual(u, x), u0, unpack(u, x))` with $x = (V, T, \eta, F_A, F_B)$ ($T$ in hundreds of °R) setting the feeds and the parameters $V\rho$ and $\eta$; assembled once at $x_0$, rows scaled at $(u_0, x_0)$. `roi_x(unpack, u, x)` is the ROI (S46) on top of it. The flowsheet's uniform initial guess has $\kappa(J_u) \approx 10^{17}$ (every stream at the feed temperature), so a solve at a new $x$ starts from a converged state ($\kappa(J_u) \approx 10^3$ at $x = (0.06, 6.3, 0.2, 20, 40)$), not from `u0`.
- Checks:
  - isothermal recycle (§ 4.3): $\mathrm{d}(\text{flows})/\mathrm{d}(F_0, s)$ equals the derivative of the closed form to $10^{-10}$ relative (measured $2.5 \times 10^{-16}$);
  - Williams–Otto at $x = (0.06, 6.3, 0.2, 20, 40)$: all five columns of $\mathrm{d}n_{\mathrm{eff}}/\mathrm{d}x$ and $\mathrm{d}\,\mathrm{ROI}/\mathrm{d}x$ equal central differences ($h_j = 10^{-4}|x_j|$) of the independent `fsolve` model of S47–S51 to $10^{-6}$ relative per column (measured $3.1 \times 10^{-7}$ flows, $6.4 \times 10^{-7}$ ROI, the $O(h^2)$ truncation: central differences of separately converged eoflow solves give the same numbers);
  - adjoint and forward gradients agree to $10^{-12}$ relative to $\|\partial f/\partial x\|_\infty$ (measured $1.1 \times 10^{-13}$, and $3 \times 10^{-15}$ at `X_OPT`, where $\|\nabla \mathrm{ROI}\| = 3.5 \times 10^{-3}$, i.e. stationary);
  - ROI is homogeneous of degree zero in $(V, F_A, F_B)$, so along $d = (V, 0, 0, F_A, F_B)$: $|\nabla \mathrm{ROI} \cdot d| / (\|\nabla \mathrm{ROI}\|\,\|d\|) \le 10^{-8}$ (measured $8 \times 10^{-18}$ at the interior point, $2 \times 10^{-11}$ at `X_OPT`).

### 5.2 Parameter estimation

- Model (`benchmarks/wo_batch.py`): Williams–Otto kinetics (§ 4.6) in an isothermal constant-mass batch, mass fractions $x = (x_A, x_B, x_C, x_E, x_P, x_G)$,
  $$\frac{\mathrm{d}x}{\mathrm{d}t} = \nu^\top r, \qquad r = \big(k_1 x_A x_B,\; k_2 x_B x_C,\; k_3 x_P x_C\big),$$
  in the source units ($t$ in hours, $T$ in hundreds of °R). Parameters, centred at $T_{\mathrm{ref}} = 6.5$ to decorrelate the source form $k_i = a_i e^{-b_i/T}$:
  $$k_i(T) = \exp(\theta_i)\,\exp\!\Big[-b_i\Big(\frac{1}{T} - \frac{1}{T_{\mathrm{ref}}}\Big)\Big], \qquad \theta = (\ln k_1^{\mathrm{ref}}, \ln k_2^{\mathrm{ref}}, \ln k_3^{\mathrm{ref}}, b_1, b_2, b_3).$$
- Design: runs at $T \in \{6.0, 6.5, 7.0\}$ from $x_0 = (0.4, 0.6, 0, 0, 0, 0)$; all six fractions observed at 8 times per run, log-spaced over $[0.2, 20]/k_1(T)$ hours; $m = 144$ observations with independent noise $\mathcal{N}(0, \sigma^2)$, $\sigma = 0.002$. `predict(θ)` restarts `bdf` at each observation time (`lax.scan`), with sensitivities by `jacfwd` (§ 2.5). Before any fit: $\tilde J = J/\sigma$ at the truth has rank 6 and $\kappa(\tilde J) = 574$.
- `levenberg_marquardt(resid, theta0, *, jac=None, tol=1e-10, max_iter=100) -> (theta, LMInfo)`: step
  $$\big(J^\top J + \mu\,\mathrm{diag}(J^\top J)\big)\,\delta = -J^\top r,$$
  $\mu \leftarrow \mu/3$ on a decrease of $\tfrac12\|r\|^2$, $\mu \leftarrow 10\mu$ otherwise. Converged when $\|\delta\| \le \mathrm{tol}\,(\|\theta\| + \mathrm{tol})$ or $\max_j |J_j^\top r| / (\|J_j\|\,\|r\|) \le \mathrm{tol}$ (scale-free, valid at zero residual). A Python loop over caller-jitted `resid` and `jac`: SciPy is a test-only dependency (AGENTS.md).
- `fisher_ci(J, sigma, z=1.959963984540054) -> (cov, half_width)`, known $\sigma$:
  $$\mathcal{I} = \frac{J^\top J}{\sigma^2}, \qquad \mathrm{Cov}(\hat\theta) \approx \mathcal{I}^{-1}, \qquad \hat\theta_i \pm z_{0.975}\sqrt{(\mathcal{I}^{-1})_{ii}},$$
  with $\mathcal{I}^{-1}$ from the SVD of $J/\sigma$, evaluated at $\hat\theta$.
- Checks (references independent of eoflow: the model rewritten in NumPy and solved by SciPy Radau, rtol $10^{-12}$, for data and Jacobian; `scipy.optimize.least_squares` for the fitter):
  - `jacfwd` through `bdf` (rtol $10^{-10}$) vs central differences of the SciPy model: $\le 10^{-5}$ per column (measured $\le 6 \times 10^{-9}$);
  - LM vs `least_squares(method="lm")`: $10^{-8}$ on an exponential fit (fast suite), $10^{-6}$ on the batch model (measured $1.8 \times 10^{-10}$);
  - noiseless SciPy data from $\theta_0 = \theta^\star + (0.5, 0.5, 0.5, 0.1 b^\star)$: $|\hat\theta_i - \theta_i^\star| \le 0.01\,w_i$ (measured $4.8 \times 10^{-6}\,w_i$; $w_i$ the 95 % half-width), in 6 iterations;
  - coverage over $N = 200$ seeded datasets (seed 20261205), all from $\theta_0$: per-parameter counts of $|\hat\theta_i - \theta_i^\star| \le w_i$ and of the joint test $(\hat\theta - \theta^\star)^\top \mathcal{I} (\hat\theta - \theta^\star) \le \chi^2_6(0.95)$ lie in the central 99 % band of $\mathrm{Binomial}(200, 0.95)$, $[181, 197]$. Measured: 189, 187, 186, 189, 188, 191; joint 191; 0 failed fits (a failed fit counts as a miss). The 200 fits reuse one compilation.

### 5.3 Williams–Otto optimization

- Problem (`benchmarks/wo_optimize.py`): $\max_x \mathrm{ROI}(x)$ (S46) over $x = (V, T, \eta, F_A, F_B)$ with the bounds of S52 and AN6 ($0.03 \le V \le 0.1$, $5.8 \le T \le 6.8$, $0 \le \eta \le 1$, $F_A, F_B \ge 1$), the product cap $F_P \le 4.763$ and $F_P \ge 0$ (without it $\eta \to 1$ empties the recycle and SLSQP stops at a point with $F_P < 0$).
- Method: SciPy SLSQP (a dev dependency, so the driver lives in `benchmarks/`) on the variables scaled by the start. ROI and $F_P$ gradients come from the adjoint `steady_grad` (§ 5.1), one solve each. The state is re-solved by Newton from the last converged state, then from the base state $(0.06, 6.3, 0.2, 20, 40)$, then by continuation from it. A root with a negative stream flow counts as a failure: Newton from a distant state can land on one.
- The optimum is a ray (§ 4.6). `kkt(problem, x)` solves $\nabla\mathrm{ROI} = \sum_i \lambda_i a_i$ in least squares over the active bound and cap gradients and reports $\|(\nabla\mathrm{ROI} - A\lambda) \odot x\|_2 / \mathrm{ROI}$. At the optimum no bound is active and the cap is active only when the scale is fixed there, with $\lambda_{\mathrm{cap}} = 0$ because ROI is flat along the scale.
- Checks:
  - $\partial F_P/\partial x$ vs central differences of the independent `fsolve` model: $10^{-6}$ relative (measured $1.0 \times 10^{-7}$; the ROI gradient is checked in § 5.1);
  - five starts spread over the S52 box all reach ROI $121.1088\,\%$ (published 121.1, within 0.05; above the 121.03 local optimum of the second publication) in 20–29 iterations, with S52 feasibility, and the same scale-free ratios $(T, \eta, F_A/V, F_B/V)$ as `X_OPT` to $10^{-3}$ (measured $3 \times 10^{-7}$) and a KKT residual $\le 10^{-5}$ (measured $\le 5 \times 10^{-7}$);
  - scaled to $F_P = 4.763$, the optimum equals `X_OPT` pointwise to $10^{-3}$ (measured $2.7 \times 10^{-7}$).
- Limit: from $(0.1, 6.0, 0.5, 30, 40)$ (ROI $-129\,\%$) the first SLSQP step jumps to $\eta = 1$, $F_P < 0$ and the run fails (status 8); it is not among the tested starts. The solve is from a feasible warm start, not a global search.

## 6 Sabatier reactor

Reference model: D. Sun, F.M. Khan, D.S.A. Simakov, Chem. Eng. J. 329 (2017) 165–177 ("Sun17"), with kinetic constants from Xu & Froment, AIChE J. 35 (1989) 88–96 ("XF89"). Code: `eoflow/sabatier.py` (§ 6.1–6.6) and `eoflow/packed_bed.py` (§ 6.7–6.11). Assumptions are marked **[A]**.

### 6.1 Species, reactions, signs

- Species order `SPECIES = (CO2, H2, CO, H2O, CH4)`.
- Reactions in the XF89 (reforming) direction; $R_j > 0$ left to right, so methanation gives $R_j < 0$:
  I $\mathrm{CH_4 + H_2O \rightleftharpoons CO + 3H_2}$, II $\mathrm{CO + H_2O \rightleftharpoons CO_2 + H_2}$, III $\mathrm{CH_4 + 2H_2O \rightleftharpoons CO_2 + 4H_2}$.
- `NU[i, j]`: species by reaction, negative for reactants; it conserves C, H and O exactly (tested against the atom counts of § 3.1).
- `DH_RXN` $= (206.1, -41.2, 164.9)$ kJ/mol, constant at 298 K **[A]** (within 0.3 kJ/mol of the ideal-gas heats of formation in `chemicals`).

### 6.2 Kinetics

- Partial pressures enter in Pa and are converted to bar inside `rates`; rates are per kg of fresh catalyst in mol/(kg s). The activity of § 6.3 and the effectiveness factors of § 6.4 multiply them in the balance equations.
- $\mathrm{DEN} = 1 + K_\mathrm{CO} p_\mathrm{CO} + K_\mathrm{H_2} p_\mathrm{H_2} + K_\mathrm{CH_4} p_\mathrm{CH_4} + K_\mathrm{H_2O} p_\mathrm{H_2O}/p_\mathrm{H_2}$
- $R_\mathrm{I} = \dfrac{k_\mathrm{I}}{p_\mathrm{H_2}^{2.5}} \dfrac{p_\mathrm{CH_4} p_\mathrm{H_2O} - p_\mathrm{H_2}^3 p_\mathrm{CO}/K_\mathrm{I}}{\mathrm{DEN}^2}$, $R_\mathrm{II} = \dfrac{k_\mathrm{II}}{p_\mathrm{H_2}} \dfrac{p_\mathrm{CO} p_\mathrm{H_2O} - p_\mathrm{H_2} p_\mathrm{CO_2}/K_\mathrm{II}}{\mathrm{DEN}^2}$, $R_\mathrm{III} = \dfrac{k_\mathrm{III}}{p_\mathrm{H_2}^{3.5}} \dfrac{p_\mathrm{CH_4} p_\mathrm{H_2O}^2 - p_\mathrm{H_2}^4 p_\mathrm{CO_2}/K_\mathrm{III}}{\mathrm{DEN}^2}$
- $k_j = 2.246\, A_j e^{-E_j/RT}$ (2.246 converts XF89's reference catalyst to fresh catalyst), $A = (4.225 \times 10^{15}, 1.955 \times 10^{6}, 1.020 \times 10^{15})$ kmol bar$^{0.5}$/(kg h) for I and III and kmol/(kg h bar) for II, $E = (240.1, 67.13, 243.9)$ kJ/mol.
- $K_i = B_i e^{-\Delta H_i/RT}$: $B = (8.23 \times 10^{-5}, 6.12 \times 10^{-9}, 6.65 \times 10^{-4})$ bar$^{-1}$ for CO, H2, CH4 and $1.77 \times 10^5$ for H2O; $\Delta H = (-70.65, -82.90, -38.28, 88.68)$ kJ/mol.
- $K_\mathrm{I} = 1.198 \times 10^{13} e^{-26830/T}$ bar$^2$, $K_\mathrm{II} = 1.767 \times 10^{-2} e^{4400/T}$, $K_\mathrm{III} = K_\mathrm{I} K_\mathrm{II}$. Against ideal-gas Gibbs energies from `thermo`/`chemicals` they are within 5 % at 700–900 K and drift to about 60 % at 500 K, where methanation is far from equilibrium.
- $p_\mathrm{H_2} \to 0$ is singular. No clamping: NaN signals a failed step (§ 2.3).
- Checks: rates vanish at an equilibrium composition to $10^{-12}$ relative; the XF89 expressions in their own units agree to $10^{-12}$; the autodiff Jacobian in $(T, p)$ agrees with central differences to $10^{-6}$.

### 6.3 Deactivation

- $da/dt = -r_d a$, $r_d = k_d\, p_\mathrm{CH_4}/p_\mathrm{H_2}$, $k_d = k_{d0} e^{-E_d/RT}$, $k_{d0} = 2.35 \times 10^{8}$ min$^{-1}$, $E_d = 178$ kJ/mol. Sun17 prints $2.35 \times 10^{-8}$, which gives no deactivation at all and contradicts its own Fig. 3d; the exponent sign is taken as a typo **[A]**.

### 6.4 Effectiveness factors (Sun17 Eq. 16)

- $\eta = \dfrac{3}{\phi}\left(\dfrac{1}{\tanh\phi} - \dfrac{1}{\phi}\right)$ for an isothermal sphere with a first-order reaction. Below $\phi = 0.1$ the closed form loses digits to cancellation, so the Taylor series $1 - \phi^2/15 + 2\phi^4/315 - \phi^6/1575 + 2\phi^8/31185$ is used; it is finite and differentiable at 0.
- $\phi_j = \sqrt{\hat k_j d_p^2 / (4 D_m)}$ with $\hat k_\mathrm{I} = k_\mathrm{I} \rho_s (1-\varepsilon) / (\sqrt{P_f}\, \rho_g \varepsilon)$, $\hat k_\mathrm{II} = k_\mathrm{II} \rho_s (1-\varepsilon) P_f / (\rho_g \varepsilon)$, $\hat k_\mathrm{III}$ as $\hat k_\mathrm{I}$; $P_f$ in bar, $\rho_g = P/RT$ in mol/m$^3$.
- Checks: $\eta$ against a `solve_bvp` solution of the sphere diffusion-reaction problem at $\phi = 0.05, 0.3, 2, 10$ to $10^{-6}$; continuity at the series switch to $10^{-13}$; $d\eta/d\phi$ against central differences.

### 6.5 Physical properties

- Pure gases: $C_{p,i}$, $\mu_i$, $\lambda_i$ are cubics in $T/1000$ fitted to `thermo` at low pressure (HEOS and REFPROP correlations) over 400–1100 K by `benchmarks/fit_gas_properties.py`. Largest fit errors: $C_p$ 0.22 % (CH4), $\mu$ 0.49 % (CH4), $\lambda$ 1.3 % (CH4). Sun16's printed polynomials have sign errors ($C_{p,\mathrm{CO_2}}(600\,\mathrm{K}) < 0$) and are not used.
- Mixture: $\mu_g$ by Wilke (Poling et al., 5th ed., Eq. 9-5.13); $\lambda_g$ by Wassiljewa with Mason–Saxena $A_{ij}$ equal to Wilke's $\phi_{ij}$ ($\varepsilon = 1$, Eq. 10-6.1); $C_{pg} = \sum y_i C_{p,i}$; $M = \sum y_i M_i$. Checks: $\mu_g$ equals `chemicals.viscosity.Wilke` to $10^{-12}$; $\lambda_g$ is within 8 % of Lindsay–Bromley (largest for the H2-rich feed at 900 K).
- $D_m$: binary CO2–H2 by Fuller (Poling Eq. 11-4.4, diffusion volumes 26.7 and 6.12) **[A: Sun17 does not say which pair]**. Within 12 % of Chapman–Enskog with the Lennard-Jones constants of Poling App. B (measured 7–11 % at 300–900 K).
- Alumina support (Sun16 App. A.3): $\rho_s = 3850$ kg/m$^3$, $C_{ps} = 1044.6 + 0.1742\,T - 2.796 \times 10^7/T^2$ J/(kg K); 0.9 % from the CRC value for corundum at 298 K.
- Molten salt (Dynalene MS-2 data sheet, SI table, 150–500 °C), fitted at import: $\rho_c$, $C_{pc}$ linear in $T$ (≤ 0.3 %), $\lambda_c$ linear on the 250–500 °C points (exact), $\ln\mu_c$ quadratic in $1/T$ (≤ 3.3 %, the table's two-figure rounding; linear in $1/T$ misses by 9 %). The coolant feed at 415 K is 8 K below the table.
- Walls: stainless steel $\lambda_w = 16$ W/(m K) **[A]**; heat loss $U_{w,HL} = 0.01$ W/(m$^2$ K) constant (Sun17 § 2.3).

### 6.6 Geometry and transport closures (Sun17 Eqs. 20–24)

- Areas: $A_r = \tfrac{\pi}{4}(D_r^2 - N (D_c + 2 d_w)^2)$, $A_c = N \tfrac{\pi}{4} D_c^2$; $a_{r,HE} = N\pi(D_c + 2d_w)/A_r$, $a_{c,HE} = N\pi(D_c + 2d_w)/A_c$, $a_{r,HL} = \pi D_r/A_r$ **[A: outer tube surface on both sides]**. Sun17 uses one $U_{w,HE}$ in both balances and gives no formula for the two ratios. The heat that leaves the bed must reach the salt, $A_r a_{r,HE} = A_c a_{c,HE}$, so both need the same surface; with the inner one for the salt ($4/D_c$) 1/6 of the heat would be lost. $A_r L$ and $A_c L$ reproduce $V_r = 0.0255$ and $V_c = 0.0041$ m$^3$ of Sun17 Table 1.
- $D_{ae} = \varepsilon(D_m/\tau_b + 0.5\, d_p v_g)$ with $\tau_b = \varepsilon^{-0.5}$; $k_{ae} = \lambda_g (8 + 0.05\,\mathrm{Re}_p^{1.09})$; $h_{wr} d_p/\lambda_g = 24 + 0.34\,\mathrm{Re}_p^{0.77}$, with $\mathrm{Re}_p = \rho_m v_g d_p / \mu_g$ on the mass density **[A]**.
- $h_{wc} D_c/\lambda_c$: $3.66 + 0.065\,\mathrm{Gz}/(1 + 0.04\,\mathrm{Gz}^{2/3})$ with $\mathrm{Gz} = \mathrm{Re}_c \mathrm{Pr}_c D_c/L$ for $\mathrm{Re}_c < 2030$; $0.012(\mathrm{Re}_c^{0.87} - 280)\mathrm{Pr}_c^{0.4}[1 + (D_c/L)^{2/3}]$ up to 4000; $0.027\,\mathrm{Re}_c^{0.8}\mathrm{Pr}_c^{1/3}$ above. The branches do not join continuously. Checks: laminar within 3 % of Hausen (0.0668), turbulent within 20 % of Gnielinski. The base case (5 bar, GHSV 5000 h$^{-1}$, $G_c/G_{c,0} = 0.4$) has $\mathrm{Re}_c \approx 18$, but GHSV 25,000 h$^{-1}$ at 20 bar with 700 K salt reaches $\mathrm{Re}_c \approx 9000$, so the upper corner of Sun17 Table 2 is not laminar.
- $U_{w,HE} = (1/h_{wr} + d_w/\lambda_w + 1/h_{wc})^{-1}$.

### 6.7 Balance equations and discretization (Sun17 Eqs. 7–14)

- `packed_bed` is a unit with internal states (§ 4.8), so one function serves the transient and the steady solve. States per cell: $C_i$ (5), $T$, $T_c$, and the activity $a$ if it is listed in `Unit.states`; otherwise $a$ is a parameter with one value per cell. The pressures $P$ are algebraic (`free`).
- Species: $\varepsilon \partial_t C_i = -\partial_z(\varepsilon v_g C_i - D_{ae}\, \partial_z C_i) + a(1-\varepsilon)\rho_s \sum_j \nu_{ij}\eta_j R_j$.
- Bed: $(\rho C_p)_\mathrm{eff}\, \partial_t T = \partial_z(k_{ae}\, \partial_z T) - \varepsilon\rho_g C_{pg} v_g\, \partial_z T + a(1-\varepsilon)\rho_s \sum_j (-\Delta H_j)\eta_j R_j - U_{w,HE}\, a_{r,HE}(T - T_c) - U_{w,HL}\, a_{r,HL}(T - T_e)$, with $(\rho C_p)_\mathrm{eff} = \varepsilon\rho_g C_{pg} + (1-\varepsilon)\rho_s C_{ps}$ and $T_e = 298$ K.
- Coolant, co-current: $\rho_c C_{pc}\, \partial_t T_c = \partial_z(\lambda_c\, \partial_z T_c) - \rho_c C_{pc} v_c\, \partial_z T_c + U_{w,HE}\, a_{c,HE}(T - T_c)$, $v_c = G_c/(\rho_c A_c)$. No coolant pressure drop.
- Activity: $\partial_t a = -r_d a$ (§ 6.3). Pressure (Ergun, $u = \varepsilon v_g$): $dP/dz = -150(1-\varepsilon)^2\mu_g u/(d_p^2\varepsilon^3) - 1.75(1-\varepsilon)\rho_m u^2/(d_p\varepsilon^3)$, $P(0) = P_f$ **[A: Sun17 Eq. 12 writes $v_g$, which gives a drop larger than $P_f$ at GHSV 25,000 h$^{-1}$]**.
- Velocity (Sun17 Eq. 13): $v_g = v_{gf} C_t/C_{tf}$. It does not force $C_t = P/(RT)$. At the base case $C_t RT/P - 1$ is between 0.20 and 0.38 along the bed, so gas concentrations exceed the ideal-gas value by that much. The energy balances are non-conservative with constant $\Delta H_j$. All three are the paper's model and are kept.
- Boundary conditions at $z = 0$: $\varepsilon v_{gf} C_{if} = \varepsilon v_g C_i - D_{ae}\, \partial_z C_i$; $\varepsilon\rho_{gf} C_{pg} v_{gf}(T_f - T) = -k_{ae}\, \partial_z T$; $G_c C_{pc}/A_c\, (T_{cf} - T_c) = -\lambda_c\, \partial_z T_c$. The heat capacities are those of the feeds **[A: Sun17 does not say; the gas at $z = 0^+$ has an 8 % larger $C_{pg}$, which would lower the temperatures by about 3 K]**. At $z = L$ all gradients are zero. Initially $T = T_c = 550$ K with gas of feed composition at $P_f$ **[A: the initial gas]**.
- Finite volumes with cell widths $\Delta z_i$. The face value is extrapolated from the upstream cell with the mean of the gradients on its two sides, $d_i = \tfrac14 \Delta z_i(g_{i-1/2} + g_{i+1/2})$ (second-order upwind-biased), and bounded by the cell value: $c_{i+1/2} = c_i + d_i/\sqrt{1 + (d_i/c_i)^2}$. The bound changes smooth solutions at third order only and has continuous derivatives for $c_i > 0$. The face value lies in $(0, 2c_i)$, so an empty cell has no outflow and the semi-discrete concentrations stay non-negative without clamping. It keeps concentrations positive but does not suppress small over- and undershoots at an unresolved front.
- Alternatives tried: central differences oscillate (cell Péclet number about $2\Delta z/d_p$). With van Leer's limiter the BDF steps stayed near 1 ms, and a limiter with continuous slope gave two stable steady states on 40 cells (0.013 K apart at the outlet). The scheme above gives one from both starting points.
- Boundary faces: the total species flux at $z = 0$ is the feed's, so elements are conserved to round-off; the inlet face value follows from the boundary condition with the gradient over half a cell. Dispersion and conduction vanish at the outlet face, and the outlet streams take the face values. Heat is transported by the same flux code, as $-\partial_z(mT - k\, \partial_z T) + T\, \partial_z m$ with $m$ the convected heat capacity.
- Grid: faces at $z/L = (e^{\beta s} - 1)/(e^\beta - 1)$, $s$ uniform, $\beta = 4$ by default (`stretch`). The base-case front at the inlet is a few $d_p$ long: on 100 uniform cells the steady outlet temperature is 8.4 K off, on 100 stretched cells 0.3 K. The price is paid when the thermal wave of the start-up leaves the bed through the wide last cells (around 300 s): the outlet temperature then undershoots. At 300 s it is 575 and 580 K on 100 cells with $\beta = 0$ and 4, but 565, 525 and 500 K on 50 cells with $\beta = 2$, 3 and 4. Use a small `stretch` or more cells when the outlet history during start-up matters.
- `bed_report` returns $X_\mathrm{CO_2}$, $S_\mathrm{CH_4}$, $Y_\mathrm{CH_4}$ (Sun17 Eqs. 25–27), the hot spot, pressure drop, element closure, the $C_t$ deviation, $\mathrm{Re}_c$ with a `laminar` flag that is false once any cell reaches 2030 (§ 6.6), and $\mathrm{Pe}_m$, $\mathrm{Pe}_h$, $\mathrm{Da}_j$, $\mathrm{St}$.
- Checks:
  - The flux code with a first-order reaction against the closed form of Wehner and Wilhelm at $(\mathrm{Pe}, \mathrm{Da}) = (5, 1), (20, 3), (100, 5)$, uniform and stretched ($\beta = 2$): fitted orders 1.89–2.00 in the $L_2$ norm and at the outlet, on grids that resolve the outlet layer of thickness $1/\mathrm{Pe}$ (320 uniform cells at Pe = 100: outlet error $1.6 \times 10^{-4}$ relative).
  - With dispersion and conduction scaled by $10^{-6}$, the bed against a plug-flow model written separately in NumPy on molar fluxes (its own kinetics, effectiveness factors, Ergun and heat exchange; shared property fits) and solved by SciPy LSODA: at 400 cells the outlet differs by 1.6 mK, the coolant outlet by 0.3 mK, the flows by $4 \times 10^{-6}$ of the total and the pressure by 3 mPa.
  - Heat balance of the steady base case on 25 cells: the heat of reaction from the outlet flows, less the heat taken up by the gas and the loss, equals the exchange term of the bed (40.0 kW) to $10^{-8}$, and this equals the enthalpy rise of the salt to $10^{-4}$ (measured $10^{-5}$).
  - Base case on 50, 100, 200 and 400 cells: observed order 2.00–2.02 in $X_\mathrm{CO_2}$, peak, outlet and coolant outlet temperature. At 100 cells the errors against the extrapolated values are $2 \times 10^{-4}$, 0.27, 0.28 and 0.17 K.
  - C, H and O flows at the outlet equal the inlet to $10^{-10}$ (measured $2 \times 10^{-16}$). A transient from the initial condition to 5000 s reaches the Newton solution, started from a coarser grid, within $10^{-8}$ relative at rtol $10^{-6}$ (measured $4 \times 10^{-10}$; the remainder follows the tolerance, $4 \times 10^{-8}$ at $10^{-5}$ and $3 \times 10^{-13}$ at $10^{-7}$). At 20 s the transient equals SciPy Radau on the same right-hand side, with the pressures eliminated, to $10^{-6}$ (measured $7 \times 10^{-8}$).
  - Steady derivatives of the outlet in GHSV, $T_f$, $P_f$, $T_{cf}$, $G_c$, $\varepsilon$, $d_p$, $a$ and $U_{w,HE}$ against central differences, to $10^{-4}$.

### 6.8 Geometry and operating conditions (Sun17 Tables 1–2, Eqs. 28–29)

- `BED`: $D_r = 0.2$, $D_c = 0.02$, $d_w = 0.002$, $d_p = 0.003$, $L = 1$ m, 13 tubes, $\varepsilon = 0.4$ **[A: not given in Sun17 or Sun16]**. These, $\rho_s$, $\lambda_w$, $U_{w,HL}$, $T_e$, the activity and the factors `f_D`, `f_k`, `f_U` on axial dispersion, axial conduction (bed and coolant) and $U_{w,HE}$ are numeric unit parameters that can be overridden and differentiated (§ 4.3). The kinetics are the reaction set of § 3.6, with optional parameters `k`.
- The unit has two inlets and two outlets, gas and coolant. The coolant is one pseudo-component of 1 kg/mol, so its flow is $G_c$ in kg/s.
- `bed_streams` gives the inlets from the operating conditions, as differentiable functions: $F_{tf} = C_{tf} A_r L\, \mathrm{GHSV}$ with $C_{tf} = P_f/(RT_f)$ and GHSV in s$^{-1}$, hence $v_{gf} = \mathrm{GHSV}\, L/\varepsilon$; $G_c = r\, G_{c,0}$ with $G_{c,0} = y_{\mathrm{CO_2},f}\, \Delta H_\mathrm{III} F_{tf}/(C_{pc}(T_{cf}) \cdot 300\,\mathrm{K})$.
- Base case ([example](../examples/sabatier_reactor.py)): $\mathrm{H_2 : CO_2} = 4$, $T_f = 650$ K **[A: the paper's range is 650–700 K]**, $T_{cf} = 415$ K, $P_f = 5$ bar, GHSV 5000 h$^{-1}$, $G_c/G_{c,0} = 0.4$. Extrapolated in the grid: $X_\mathrm{CO_2} = 0.7258$, peak 969.0 K about 7 mm from the inlet, outlet 878.5 K, coolant outlet 688.9 K; pressure drop 0.11 bar, $\mathrm{Re}_c$ 19–222.

### 6.9 Deactivation runs

- `bed_unit(..., deactivation=True)` makes the activity a state per cell, starting from `a` (1 by default). Gas and temperatures change in seconds to minutes and the activity in hours. The whole DAE is integrated directly, without a quasi-steady approximation.
- Base case (§ 6.8) with fresh catalyst and the cold start of § 6.7. The catalyst at the hot spot dies first (activity 0.55 after 1 h, 0.06 after 5 h), and the hottest point moves from 10 mm at 1 h to 45 mm at 10 h while $X_\mathrm{CO_2}$ hardly changes. After 14.6 h the reaction front leaves the inlet region, crosses the bed in about 0.2 h as a wave at 970–990 K, and $X_\mathrm{CO_2}$ falls from 0.72 to 0.22. Afterwards the bed is near 610–680 K except for a weak reaction zone at the outlet (706 K), and hardly changes up to 100 h.

  | $t$ [h] | 1 | 5 | 10 | 14 | 20 | 50 | 100 |
  |---|---|---|---|---|---|---|---|
  | $X_\mathrm{CO_2}$ | 0.7257 | 0.7252 | 0.7241 | 0.7226 | 0.2226 | 0.2224 | 0.2221 |
  | outlet $T$ [K] | 878.7 | 879.4 | 880.7 | 882.3 | 706 | 706 | 705 |

  Values on 3200 cells. ![Deactivation run](../benchmarks/sabatier_deactivation.png)
- Grid: `bed_widths(n)` puts cells with a density proportional to $1/(z/L + 0.02) + 8$. The inlet-clustered grid of § 6.7 is too coarse downstream once the front moves. Refinement on `bed_widths`:

  | cells | $X_\mathrm{CO_2}$, 10 h | $X_\mathrm{CO_2} < 0.4$ from [h] | $X_\mathrm{CO_2}$, 100 h |
  |---|---|---|---|
  | 200 | 0.72395 | 14.65 | 0.217 |
  | 400 | 0.72406 | 14.79 | 0.232 |
  | 800 | 0.72409 | 14.85 | 0.224 |
  | 1600 | 0.72410 | 14.86 | 0.223 |
  | 3200 | 0.72410 | 14.86 | 0.222 |

  Before the front leaves, the observed order is 1.8 and 200 cells are enough. The state after it depends on how the front is resolved while it crosses the bed: on 60 cells it leaves only after 20 h, and on 60 and 100 cells the bed goes out completely ($X = 0.04$ and 0.06). Quote it from 800 cells or more. A nearly uniform grid (1600 cells, density $1/(z/L + 0.02) + 30$) gives 14.85 h and 0.224. The time tolerance changes $X$ at 100 h by $5 \times 10^{-4}$ on 800 cells (rtol $10^{-5}$ to $10^{-6}$). Together: $14.86 \pm 0.02$ h and $0.222 \pm 0.003$.
- `eoflow.bdf` uses dense matrices, so its cost grows steeply with the number of cells: 100 h take 42 s on 60 cells (7117 steps) and 154 s on 100 (10,285 steps), with compilation. The fine grids are solved by SUNDIALS IDAS on a second implementation of the bed in CasADi (`benchmarks/sabatier_idas.py`) with a sparse Jacobian.
- The time scale rests on the reading of $k_{d0}$ in § 6.3. While the gas is quasi-steady, multiplying $k_{d0}$ by a factor divides all times above by it.
- Against Sun17, feed at 650 K, 5 bar, $G_c/G_{c,0} = 0.4$, no parameter adjusted. The paper's values are read from its plots, to about 0.01 in $y$, 0.02 in $X$ and 10 K. Ours are on 800 cells; 400 cells change them by at most 0.001 and 1 K. The paper reports no conversion for Fig. 2; it follows from $y$ by Sun17 Eq. 25.

  | case | | $X_\mathrm{CO_2}$ | $S_\mathrm{CH_4}$ | peak $T$ [K] | outlet $T$, $T_c$ [K] |
  |---|---|---|---|---|---|
  | Fig. 2a: 1000 h$^{-1}$, 10 h | Sun17 | 0.94 | 1.0 | 875 | 642, 650 |
  | | here | 0.774 | 0.947 | 938 | 822, 817 |
  | Fig. 2b: 1000 h$^{-1}$, 10,000 h | Sun17 | 0.78 | 1.0 | 765 | 677, 677 |
  | | here | 0.215 | 0.984 | 665 | 617, 598 |
  | Fig. 3a: 25,000 h$^{-1}$, start of the curve (100–300 h) | Sun17 | 0.78 | 0.98 | | |
  | | here, 100 h | 0.254 | 0.882 | 812 | 754, 497 |
  | Fig. 3a: 25,000 h$^{-1}$, 10,000 h | Sun17 | 0.56 | 0.98 | | |
  | | here | 0.094 | 0.886 | 721 | 635, 473 |

  The paper's figures are not reproduced.
  - Fig. 2a contradicts the paper's own heat balance. At $X = 0.94$ the reaction releases $0.2 \cdot 0.94 \cdot 164.9 = 31$ kJ per mol of feed. By Sun17 Eq. 29 the salt at 0.4 $G_{c,0}$ takes up 44 J/K per mol of feed, hence 10 kJ from 415 to 650 K, the gas leaves at its feed temperature, and the heat loss at 0.01 W/(m$^2$ K) is negligible. Both outlets are at methanation equilibrium at their own temperature ($p_\mathrm{CO_2} p_\mathrm{H_2}^4 / (p_\mathrm{CH_4} p_\mathrm{H_2O}^2)$ is $1.9 \times 10^{-4}$ against $K_\mathrm{III}(650\,\mathrm{K}) = 2.2 \times 10^{-4}$ bar$^2$ in the paper, 0.302 against 0.302 here), so the different conversions follow from the different temperatures. As a diagnostic only, three times the salt flow ($1.2\, G_{c,0}$) gives $y = (0.023, 0.092, 0.000, 0.590, 0.295)$ and 661 K here, against $(0.02, 0.08, 0, 0.60, 0.30)$ and 642 K in the paper, still with a hotter peak (936 K).
  - The slow decline over 10,000 h is not explained. Here the hot spot at 1000 h$^{-1}$ has moved to 0.69 m after 30 h, and $X$ falls from 0.743 to 0.51 at 100 h (0.50 on 400 cells), 0.32 at 1000 h and 0.215 at 10,000 h. With the larger salt flow the bed goes out before 100 h ($X = 0.04$). A lower hot spot slows deactivation, but the 60 K difference is a factor of about 5 in $k_d$, not enough.
- Against a 2022 course project on the same type of reactor (10 bar, 1000 h$^{-1}$, $T_f = 673$ K, $T_{cf} = 550$ K, 0.1 $G_{c,0}$, $d_p = 5$ mm, 9 tubes, $\varepsilon = 0.5$, $\rho_s = 1274$ kg/m$^3$), as a sanity check: it reports $X = 0.87$, peak 845 K and outlet 765 K at 50 h, and this model with fresh catalyst gives 0.735, 1011 K and 977 K (200 cells). The project uses other rate constants, another deactivation law, a pressure profile fixed in advance and a heat loss 1000 times larger, 10 W/(m$^2$ K). Its heat balance has the same gap: 29 kJ per mol of feed released, about 5 kJ taken up by gas and salt and 2 kJ lost.
- Checks (`tests/test_reactor_transient.py`, `benchmarks/sabatier_deactivation.py`):
  - The CasADi model, which shares only the property fits, has the same right-hand side at random states to $10^{-12}$ relative.
  - 100 h on 60 cells, `bdf` at rtol = atol = $10^{-5}$ against IDAS at $10^{-7}$: largest differences $2 \times 10^{-5}$ in $X_\mathrm{CO_2}$, 0.03 K in $T$ and $1.1 \times 10^{-4}$ in $a$, across the loss of the front. The activity stays in $[0, 1]$ and does not increase in any cell.
  - $dX_\mathrm{CO_2}/dT_f$ by forward mode through `bdf` on 40 cells against central differences of the IDAS model: $-4.668 \times 10^{-5}$ K$^{-1}$ at 10 h (relative difference $6 \times 10^{-7}$) and $9.44 \times 10^{-4}$ K$^{-1}$ at 100 h ($9 \times 10^{-4}$). These are derivatives of the 40-cell model.

### 6.10 Steady states over space velocity and coolant flow

- `benchmarks/sabatier_branch.py`: fresh catalyst ($a = 1$), 5 bar, § 6.8 geometry. The residual is the right-hand side of the assembled DAE (§ 4.5), so steady states, growth rates (§ 2.6) and transients use one function. $\lambda = \ln \mathrm{GHSV}$ or $G_c/G_{c,0}$. Cells: `bed_widths(n, inlet=0.005, uniform=2)`, 0.09 mm at the inlet and 0.27 mm at 1 cm for 400 cells. The areas of § 6.6 enter through the unit only.
- **Result: no turning point between 1000 and 25,000 h$^{-1}$ at the base case** ($T_f = 650$ K, $G_c/G_{c,0} = 0.4$), so the branch passes through no ignition or extinction: the bed is ignited throughout. The hot spot moves continuously from 2.7 to 36 mm.

  | GHSV [h$^{-1}$] | $X_\mathrm{CO_2}$ | $S_\mathrm{CH_4}$ | peak $T$ [K] | at [mm] | outlet $T$, $T_c$ [K] | outlet $P$ [bar] | $\mathrm{Re}_c$ |
  |---|---|---|---|---|---|---|---|
  | 1000 | 0.7766 | 0.949 | 963.2 | 2.7 | 819.9, 814.9 | 4.99 | 4–70 |
  | 2500 | 0.7525 | 0.917 | 966.5 | 4.6 | 844.7, 767.1 | 4.96 | 10–151 |
  | 5000 | 0.7258 | 0.848 | 969.0 | 7.3 | 878.5, 688.9 | 4.89 | 19–222 |
  | 10,000 | 0.7100 | 0.757 | 971.7 | 12.9 | 906.7, 610.7 | 4.65 | 39–294 |
  | 25,000 | 0.6944 | 0.653 | 972.8 | 36.0 | 915.8, 532.2 | 3.34 | 97–412 |

  ![Steady states](../benchmarks/sabatier_branch.png)
- Evidence:
  - Grid: the table is on 800 cells. From 400 to 800 cells $X$ changes by at most $10^{-5}$, the peak and outlet temperatures by 0.01 K; from 100 cells by $2 \times 10^{-4}$ and 0.2 K. The branch has no fold on 100, 200 and 400 cells.
  - Stability: the growth rate is negative at every point of the branch, below $-0.030$ s$^{-1}$ (100 and 200 cells).
  - Transients of 20,000 s on 60 cells at 1000, 5000 and 25,000 h$^{-1}$, each from a bed at 415 K (the coldest feed) and at 1000 K (hotter than any steady state), end on the Newton state within $9 \times 10^{-9}$ (scaled by 90 mol/m$^3$ and 300 K). This does not prove that no separate extinguished state exists, but neither start finds one.
  - Trend: the steepest response of a cell temperature, which is infinite at a fold, is 250, 830 and 3400 K per unit of $\ln \mathrm{GHSV}$ for feeds at 700, 650 and 600 K (200 cells). None of the three has a fold in the range.
- Coarse grids invent multiplicity. On 50 cells of the default `bed_widths` (4.5 mm at the inlet) the same branch has four turning points, at 17,912, 16,248, 23,872 and 22,460 h$^{-1}$: the front sticks to a cell and then jumps to the next. The growth rate changes sign at them as at real folds, so only refinement shows that they are artefacts; on 100 cells of either grid they are gone.
- Control with a real fold: with a feed at 500 K, below the operating range of 650–700 K, the front near the inlet is lost at a turning point, at 4023.1, 4026.2 and 4027.6 h$^{-1}$ on 200, 400 and 800 cells ($4029 \pm 2$, observed order 1.1), with $X = 0.736$ and the peak of 956.7 K at 14 mm. The growth rate passes through zero there ($-1.0 \times 10^{-4}$ and $+1.7 \times 10^{-4}$ s$^{-1}$ at the neighbouring points, 200 cells). Transients of 50,000 s from the ignited state keep the hot spot at 11.6 mm at 0.99 of this space velocity; at 1.01 it moves to 39 mm. Beyond the fold the front moves downstream at nearly constant GHSV into wider cells, where 200 cells give another turning point (4011 h$^{-1}$) that 400 cells do not. That part of the branch is not resolved, and the ignition point is not reported.
- Coolant flow at 5000 h$^{-1}$ (800 cells), again without turning point, with growth rates below $-0.09$ s$^{-1}$ (100 cells):

  | $G_c/G_{c,0}$ | $X_\mathrm{CO_2}$ | $S_\mathrm{CH_4}$ | peak $T$ [K] | outlet $T$, $T_c$ [K] | $\mathrm{Re}_c$ |
  |---|---|---|---|---|---|
  | 0.08 | 0.7085 | 0.655 | 969.3 | 937.3, 923.4 | 4–92 |
  | 0.20 | 0.7127 | 0.767 | 969.2 | 906.8, 805.0 | 10–171 |
  | 0.40 | 0.7258 | 0.848 | 969.0 | 878.5, 688.9 | 19–222 |
  | 0.60 | 0.7391 | 0.890 | 968.9 | 859.4, 630.3 | 29–248 |
  | 0.77 | 0.7501 | 0.914 | 968.8 | 846.1, 599.3 | 37–264 |

  More salt cools the bed behind the front, where methanation is favoured by a lower temperature: the yield $X S$ rises from 0.464 to 0.685. $X$ itself has a shallow minimum of 0.70845 at $G_c/G_{c,0} = 0.09$ (100, 200 and 400 cells): the outlet is at equilibrium, and the equilibrium conversion is lowest, 0.7085, near 934 K, above which CO formation outweighs the loss of methanation. The peak hardly responds, because the front is over within a few mm. Sun17 Fig. 10a also rises with the salt flow at 100 h, but for biogas at 2 bar and 10,000 h$^{-1}$, so the numbers are not comparable.
- $\mathrm{Re}_c \le 412$ at every tabulated point, far from the jump of the coolant correlation at 2030 (§ 6.6); the benchmark marks rows that reach it. The salt leaves above the 773 K limit of its property table (§ 6.5) at 1000 h$^{-1}$ (815 K) and at $G_c/G_{c,0} = 0.08$ and 0.20 (923 and 805 K), where the fits are extrapolated.
- Checks (`tests/test_continuation.py`, slow): the branch without fold and its values on 100 cells, transients from both starts at 1000 and 25,000 h$^{-1}$ on 40 cells within $10^{-6}$, the 500 K fold with its change of stability and a transient on each side, and the coolant study.

### 6.11 Estimation of deactivation and rate parameters

- `benchmarks/sabatier_estimation.py`: synthetic measurements from transient runs with deactivation (§ 6.9), fitted with the tools of § 5.2 through `bdf` and its forward sensitivities (§ 2.5). No change to `eoflow` is needed: a unit function around `packed_bed` takes the parameter vector as a numeric unit parameter, passes the rate constants on as `k`, and scales $\partial_t a$, which is linear in $k_d$.
- Experiments: three runs of 10 h with fresh catalyst, feed at 700 K, $G_c/G_{c,0} = 0.4$, at (25,000 h$^{-1}$, 10 bar), (15,000 h$^{-1}$, 10 bar) and (25,000 h$^{-1}$, 5 bar). The bed is preheated to 700 K; from the 550 K of § 6.7 the start-up takes almost four times the steps.
- Measurements at 0.5, 1, 2, 3, 4, 6, 8 and 10 h: CO2, CO and CH4 mole fractions of the dried product ($\sigma = 0.002$; H2 is the balance) and six bed thermocouples at 20, 50, 100, 200, 400 and 700 mm ($\sigma = 1$ K). $m = 216$, independent normal noise with known $\sigma$. The positions of the thermocouples are taken as exact.
- Parameters: $k(T) = \exp[\ln k_\mathrm{ref} - e\,(T_\mathrm{ref}/T - 1)]$ with $e = E/(R T_\mathrm{ref})$, $T_\mathrm{ref} = 980$ K for the deactivation and 950 K for the others. At 980 K the correlation of $\ln k_{d,\mathrm{ref}}$ and $e_d$ is $-0.07$; at 950 K it is $-0.85$. For the seven estimated parameters $\kappa(J/\sigma)$ is 485, against 990 with $(\ln A, e)$.
- Identifiability, from $J/\sigma$ at the truth, before any fit (95 % half-widths by `fisher_ci`):

  | free parameters | rank | $\kappa$ | result |
  |---|---|---|---|
  | all 16 constants of § 6.2 and 6.3 | 16 | $9.5 \times 10^4$ | the constants of CO, H2 and CH4 adsorption are undetermined ($\pm 3.9$, $\pm 120$, $\pm 5.3$ in $\ln K$), $\ln K_\mathrm{H_2O}$ $\pm 0.71$; $\ln k_\mathrm{I}$ and $\ln k_\mathrm{II}$ only $\pm 1.1$ |
  | deactivation and reactions, 8 | 8 | 858 | $E_\mathrm{II}$ $\pm 34\,\%$, the others at most $\pm 0.20$ in $\ln k$ and $\pm 9\,\%$ in $E$ |
  | without $E_\mathrm{II}$, 7 | 7 | 485 | estimated, table below |

  Full rank here does not mean identifiable. **The eight adsorption constants and $E_\mathrm{II}$ are not estimated** but fixed at their values in § 6.2, so the intervals of the others hold only if those values are right. In real data an error in them would bias the rate constants. $k_{d0}$ and $E_d$ depend on them little: with all 16 free their half-widths are 0.025 and 0.57.
- Data: the CasADi/IDAS model (§ 6.9) on 400 cells at rtol $10^{-6}$; 800 cells change it by at most $0.003\,\sigma$. It has its own code and integrator but the same equations, finite-volume scheme and property fits, so errors of the model itself are not tested.
- Grid of the fitted model: `bed_widths(50, inlet=0.005, uniform=2)`. Largest difference from the 400-cell data, and largest shift of an estimate over its half-width (linearized, $J^+ \Delta y$):

  | cells | gas [$\sigma$] | $T$ [$\sigma$] | shift |
  |---|---|---|---|
  | 40 | 0.064 | 0.20 | 0.19 ($\ln k_d$) |
  | 50 | 0.040 | 0.09 | 0.09 ($\ln k_d$) |
  | 50, `bdf` at rtol $10^{-5}$ (the fitted model) | 0.055 | 0.10 | 0.05 ($\ln k_d$) |
  | 60 | 0.028 | 0.06 | 0.05 ($\ln k_\mathrm{III}$) |
  | 40, default `bed_widths` | 2.1 | 17 | 10 |
  | 50, default `bed_widths` | 16 | 111 | not meaningful |

  A fit to the noise-free 400-cell data gives the shift of the third row (0.05). The default grading, made for the runs of § 6.9, is not usable here with so few cells.
- Fit: `levenberg_marquardt` on the deviations from the first guess over approximate half-widths, `tol` $10^{-3}$. With the parameters themselves as unknowns the stopping test is dominated by the largest of them and the iteration continues in the integration noise (0.005 half-widths). From a guess 0.2 off in every $\ln k$ and 5 % off in every $E$ the first dataset converges, through trial points far from the data ($\tfrac12\|r\|^2$ up to $8 \times 10^5$, 107 at the end). Its estimate is the first guess for all datasets.
- Coverage over 100 seeded datasets (seeds `[20261226, i]`); the central 99 % band of $\mathrm{Binomial}(100, 0.95)$ is $[89, 100]$. No fit failed; a failed fit would count as a miss.

  | | $\ln k_{d,\mathrm{ref}}$ | $E_d$ | $\ln k_\mathrm{I,ref}$ | $\ln k_\mathrm{II,ref}$ | $\ln k_\mathrm{III,ref}$ | $E_\mathrm{I}$ | $E_\mathrm{III}$ | joint |
  |---|---|---|---|---|---|---|---|---|
  | truth ($k$ in the units of § 6.2, 1/s for $k_d$; $E$ in kJ/mol) | $-6.665$ | 178.0 | 5.111 | 5.515 | 3.208 | 240.1 | 243.9 | |
  | 95 % half-width | 0.0079 | 3.2 | 0.19 | 0.14 | 0.13 | 15.6 | 6.0 | |
  | covered, 50 cells | 92 | 95 | 96 | 95 | 98 | 94 | 96 | 96 |
  | covered, 40 cells | 88 | 95 | 98 | 96 | 98 | 93 | 96 | 95 |

  On 40 cells $\ln k_d$ falls outside the band. Its mean deviation, $+0.20 \pm 0.06$ half-widths, agrees with the linearized shift of 0.16 for `bdf` on 40 cells. The fitted model uses 50 cells for that reason; on the same datasets the mean deviation is then $+0.10 \pm 0.06$, with 0.05 predicted.
- Checks (`tests/test_reactor_estimation.py`): the fitted model has the same right-hand side as the CasADi model at perturbed parameters to $10^{-11}$ relative (fast suite). Slow: `jacfwd` through `bdf` against central differences of the IDAS model on the same grid, for the first run, at most $1.5 \times 10^{-3}$ of the largest entry of each column; rank, half-widths and grid shift of the design; the first six datasets.
