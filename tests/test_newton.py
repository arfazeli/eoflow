import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import root

from benchmarks.testset import PROBLEMS
from eoflow.newton import consistent_init, newton


def sq2(x):
    return x**2 - 2.0


def test_scalar_closed_form():
    u, info = newton(sq2, jnp.array([3.0]), reuse_jac=False)  # pure Newton: machine precision
    assert info.converged
    assert abs(u[0] - np.sqrt(2.0)) <= 1e-14 * np.sqrt(2.0)


def atan(x):
    return jnp.arctan(x)


def test_damping_needed():
    u, info = newton(atan, jnp.array([2.0]))
    assert info.converged and abs(u[0]) <= 1e-12
    print(f"arctan: n_iter={int(info.n_iter)} n_jac={int(info.n_jac)}")
    _, info_undamped = newton(atan, jnp.array([2.0]), lam_min=1.0)
    assert not info_undamped.converged


def broyden(x):
    xp = jnp.concatenate([jnp.zeros(1), x[:-1]])
    xn = jnp.concatenate([x[1:], jnp.zeros(1)])
    return (3.0 - 2.0 * x) * x - xp - 2.0 * xn + 1.0


def broyden_root():
    sol = root(
        lambda x: np.asarray(broyden(jnp.asarray(x))), -np.ones(10), method="hybr", tol=1e-14
    )
    assert sol.success
    return sol.x


def test_broyden_tridiagonal_vs_scipy():
    u, info = newton(broyden, -jnp.ones(10))
    assert info.converged
    assert np.max(np.abs(np.asarray(u) - broyden_root())) <= 1e-10


def test_quadratic_convergence():
    x_star = broyden_root()
    errs = []
    for k in range(1, 10):
        u, info = newton(broyden, -3.0 * jnp.ones(10), max_iter=k, reuse_jac=False)
        assert info.n_jac == info.n_iter
        errs.append(np.max(np.abs(np.asarray(u) - x_star)))
    e = [x for x in errs if x > 1e-13][-3:]
    order = np.log(e[2] / e[1]) / np.log(e[1] / e[0])
    print(f"errors {[f'{x:.1e}' for x in errs]} order {order:.2f}")
    assert order >= 1.8


def test_jacobian_reuse():
    u, info = newton(broyden, -3.0 * jnp.ones(10), reuse_jac=True)
    print(f"reuse: n_iter={int(info.n_iter)} n_jac={int(info.n_jac)}")
    assert info.converged and info.n_jac < info.n_iter
    assert np.max(np.abs(np.asarray(u) - broyden_root())) <= 1e-10


def no_root(x):
    return x**2 + 1.0


def test_no_root_reports_failure():
    _, info = newton(no_root, jnp.array([0.5]), max_iter=30)
    assert not info.converged and info.n_iter <= 30


def sqrt_eq(x):
    return jnp.sqrt(x) - 0.1


def test_nan_step_is_damped():
    assert jnp.isnan(sqrt_eq(4.0 - 7.6))  # the full first step lands at x < 0
    u, info = newton(sqrt_eq, jnp.array([4.0]))
    assert info.converged and abs(u[0] - 0.01) <= 1e-12 * 0.01
    assert info.n_iter <= 15  # guards against slow linear crawl on a stale Jacobian


def sq_a(u, a):
    return u**2 - a


def test_forward_derivative():
    def u_of(a):
        return newton(sq_a, jnp.array([1.0]), (a,))[0][0]

    d_ad = jax.jacfwd(u_of)(2.0)
    assert abs(d_ad - 1 / (2 * np.sqrt(2.0))) <= 1e-8 / (2 * np.sqrt(2.0))
    h = 1e-6
    d_fd = (u_of(2.0 + h) - u_of(2.0 - h)) / (2 * h)
    assert abs(d_ad - d_fd) <= 1e-6 * abs(d_fd)


def test_consistent_init_akzo():
    pb = PROBLEMS["akzo"]
    y_bad = pb.y0.at[5].set(0.0)
    y, info = consistent_init(pb.rhs, pb.t0, y_bad, pb.p, pb.n_diff)
    assert info.converged
    assert np.array_equal(np.asarray(y[:5]), np.asarray(y_bad[:5]))
    z = 115.83 * y_bad[0] * y_bad[3]
    assert abs(y[5] - z) <= 1e-12 * z


def test_consistent_init_rober_dae():
    pb = PROBLEMS["rober_dae"]
    y, info = consistent_init(pb.rhs, pb.t0, pb.y0.at[2].set(0.5), pb.p, pb.n_diff)
    assert info.converged and abs(y[2]) <= 1e-14


def test_consistent_init_ode_unchanged():
    pb = PROBLEMS["hires"]
    y, info = consistent_init(pb.rhs, pb.t0, pb.y0, pb.p, pb.n_diff)
    assert info.converged and np.array_equal(np.asarray(y), np.asarray(pb.y0))


def test_converged_step_onto_nonfinite_residual_reports_failure():
    """A final step within tolerance must not land on a non-finite residual (§ 2.2).

    F is finite left of a boundary just below the root, NaN beyond it (as a unit residual is
    after a failed flash). From u0 one step short of the root, the step meets ||d||_w <= 1, so
    Newton stops there without a line search; the returned point must not count as converged.
    """

    def F(u):
        return jnp.where(u > 1.0 - 1e-12, jnp.nan, u - 1.0)

    for reuse in (True, False):
        u, info = newton(F, jnp.array([1.0 - 1e-11]), reuse_jac=reuse)
        assert not bool(jnp.all(jnp.isfinite(F(u)))), "test premise: the step lands past it"
        assert not bool(info.converged)
