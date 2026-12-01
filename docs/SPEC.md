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
- Converged when the full (undamped) Newton step satisfies `‖δ‖_w ≤ 1` and the residual is finite. Return `u + δ`. With a reused Jacobian the remaining error is about `θ/(1−θ)·‖δ‖_w`, so results meet the tolerance, not machine precision.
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
