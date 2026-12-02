"""JAX helpers for writing Stata likelihood evaluators."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import jit, vmap
from jax import lax as lax
from jax.numpy.linalg import inv
from jax.ops import segment_sum
from scipy.special import roots_hermite, roots_legendre
from scipy.special import roots_hermitenorm as roots_hermitenorm

jax.config.update("jax_enable_x64", True)


def _covariance_product(left, right):
    """Multiply sandwich factors and check the result before posting it."""
    try:
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            product = left @ right
    except FloatingPointError:
        # Accelerate can flag valid float64 products. Recompute without BLAS.
        product = np.einsum("ik,kj->ij", left, right, optimize=False)
    if not np.isfinite(product).all():
        raise FloatingPointError(
            "Nonfinite matrix product in the sandwich covariance"
        )
    return product


@jax.tree_util.register_pytree_node_class
class _ScoreParameters:
    def tree_flatten(self):
        return (), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls()

    def __getitem__(self, key):
        raise ValueError(
            "For robustok, use mladutil.linpred for each equation or "
            "define python_lli returning one weighted contribution per row"
        )


@jax.tree_util.register_pytree_node_class
class _ScoreDesign(list):
    """Supply row predictors to linpred when computing equation scores."""

    def __init__(self, design, predictors):
        super().__init__(design)
        self.predictors = predictors
        self.parameters = _ScoreParameters()

    def tree_flatten(self):
        return (list(self), self.predictors), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)


def beta_tolist(beta, X):
    """Split a flat coefficient vector into one vector per equation."""
    if isinstance(X, _ScoreDesign):
        return X.parameters
    equations = []
    start = 0
    for eq in range(1, len(X)):
        stop = start + X[eq].shape[1]
        equations.append(beta[start:stop])
        start = stop
    return equations


def invlogit(z):
    """Compute the inverse logit elementwise."""
    z = jnp.asarray(z)
    return jax.nn.sigmoid(z.astype(jnp.result_type(z, 1.0)))


def vecquad_gl(fn, a, b, Nnodes, arglist):
    """Integrate each row over [a, b] by Gauss-Legendre quadrature."""
    nodes, weights = jnp.asarray(roots_legendre(Nnodes))
    half_width = 0.5 * (b - a)
    points = half_width * nodes + 0.5 * (a + b)
    return half_width * jnp.sum(
        weights * fn(points, *arglist), axis=1, keepdims=True
    )


def vecquad_gh(fn, Nnodes, arglist):
    """Integrate each row by Gauss-Hermite quadrature."""
    nodes, weights = jnp.asarray(roots_hermite(Nnodes))
    return jnp.sum(weights * fn(nodes, *arglist), axis=1, keepdims=True)


def tanhsinh_quad(Nnodes, N):
    """Return tanh-sinh quadrature nodes and weights."""
    delta = jnp.linspace(-N, N, Nnodes)
    h = delta[1] - delta[0]
    tj = jnp.exp(jnp.abs(delta))
    uj = jnp.exp(1 / tj - tj)
    rj = 2 * uj / (1 + uj)
    weights = h * ((tj + 1 / tj) * rj / (1 + uj))
    nodes = jnp.where(delta <= 0, (-1 + rj), (1 - rj))
    return nodes, weights


def rcsgen_beta(x, knots, beta, rmatrix=jnp.zeros(1)):
    """Evaluate a restricted cubic spline with the supplied coefficients."""
    basis = rcsgen(x, knots, rmatrix)
    return jnp.hstack((basis, jnp.ones((x.shape[0], 1)))) @ beta.T


def rcsgen(x, knots, rmatrix=jnp.zeros(1)):
    """Construct the restricted cubic spline basis."""
    has_rotation = rmatrix.shape[0] > 1
    n_obs = x.shape[0]
    kmin = knots[0]
    kmax = knots[-1]
    inner_knots = knots[1:-1, None]
    lam = (kmax - inner_knots) / (kmax - kmin)
    basis = (
        (x > inner_knots) * (x - inner_knots) ** 3
        - lam * ((x > kmin) * (x - kmin) ** 3)
        - (x > kmax) * (1 - lam) * (x - kmax) ** 3
    )
    basis = jnp.hstack((x[:, None], basis.T))

    if has_rotation:
        basis = jnp.hstack((basis, jnp.ones((n_obs, 1)))) @ inv(rmatrix)[:, :-1]

    return basis


def drcsgen(x, knots, rmatrix=jnp.zeros(1)):
    """Differentiate the restricted cubic spline basis."""
    has_rotation = rmatrix.shape[0] > 1
    n_obs = x.shape[0]
    kmin = knots[0]
    kmax = knots[-1]
    inner_knots = knots[1:-1, None]
    lam = (kmax - inner_knots) / (kmax - kmin)
    basis = (
        3 * (x > inner_knots) * (x - inner_knots) ** 2
        - 3 * lam * ((x > kmin) * (x - kmin) ** 2)
        - 3 * (x > kmax) * (1 - lam) * (x - kmax) ** 2
    )
    basis = jnp.hstack((jnp.ones((n_obs, 1)), basis.T))

    if has_rotation:
        basis = basis @ inv(rmatrix)[:-1, :-1]
    return basis


vrcsgen = vmap(rcsgen, (0, None, None))
vdrcsgen = vmap(drcsgen, (0, None, None))


def weibsurv(t, lam, gam):
    """Evaluate the Weibull survival function."""
    return jnp.exp(-lam * t**gam)


def weibdens(t, lam, gam):
    """Evaluate the Weibull density."""
    return lam * gam * t ** (gam - 1) * jnp.exp(-lam * t**gam)


def linpred(beta, X, eq):
    """Return the offset-adjusted predictor for a one-based equation."""
    if isinstance(X, _ScoreDesign):
        return X.predictors[eq - 1, :, None]
    return jnp.dot(X[eq], beta[eq - 1])[:, None] + X[0][eq - 1]


def sumoverid(id, X, Nid):
    """Sum each column of X within ID."""
    return segment_sum(X, id, Nid)


sumoverid = vmap(sumoverid, (None, 1, None), 1)


def mlvecsum(Z, X, eq):
    """Sum the equation design weighted by Z."""
    return jnp.sum(Z * X[eq], axis=0)


def mlmatsum(Z, X, eq1, eq2):
    """Return the weighted cross-product of two equation designs."""
    return (Z * X[eq1]).T @ X[eq2]


jitinv = jit(inv)
jitdot = jit(jnp.dot)


def NewtonRaphson(mlad):
    """Update the model coefficients by Newton-Raphson iteration."""
    error = 10
    i = 0
    old_beta = mlad.like_fn_args[0]
    new_beta = old_beta

    args = mlad.like_fn_args[1:]
    if mlad.verbose:
        print("Optimizing in Python")
    while jnp.any(error > mlad.tol) and i < mlad.pymax_iter:
        inverse_hessian = jitinv(mlad.H_fn(new_beta, *args))
        g = mlad.grad_fn(new_beta, *args)
        step = jitdot(inverse_hessian, g)
        new_beta = old_beta - step
        error = jnp.abs(jitdot(g, step))
        old_beta = new_beta
        if mlad.verbose:
            print("   Python Iteration:", i + 1, jnp.max(error))
        i += 1
    return new_beta


def ns_getH(knots):
    """Construct the transformation from cubic B-splines to natural splines."""
    n_inner = knots.shape[1] - 8

    C11 = 6 / ((knots[0, 4] - knots[0, 1]) * (knots[0, 4] - knots[0, 2]))
    C31 = 6 / ((knots[0, 5] - knots[0, 2]) * (knots[0, 4] - knots[0, 2]))
    C21 = -C11 - C31

    Cp22 = 6 / (
        (knots[0, n_inner + 5] - knots[0, n_inner + 2])
        * (knots[0, n_inner + 5] - knots[0, n_inner + 3])
    )
    Cp2 = 6 / (
        (knots[0, n_inner + 6] - knots[0, n_inner + 3])
        * (knots[0, n_inner + 5] - knots[0, n_inner + 3])
    )
    Cp12 = -Cp22 - Cp2

    if n_inner == 0:
        H = jnp.array([[3, 2, 1, 0], [0, 1, 2, 3]])
    elif n_inner == 1:
        H = jnp.array(
            [
                [-C21 / C11, 1, 0, 0, 0],
                [0, -C31 / C21, 1, -Cp22 / Cp12, 0],
                [0, 0, 0, 1, -Cp12 / Cp2],
            ]
        )
    else:
        H1 = jnp.vstack(
            (
                jnp.ones((1, 3)),
                jnp.array([[0, 1, -C21 / C31]]),
                jnp.zeros((n_inner - 2, 3)),
                jnp.zeros((2, 3)),
            )
        )
        H2 = jnp.vstack(
            (
                jnp.zeros((2, n_inner - 2)),
                jnp.identity(n_inner - 2),
                jnp.zeros((2, n_inner - 2)),
            )
        )

        H3 = jnp.vstack(
            (
                jnp.zeros((2, 3)),
                jnp.zeros((n_inner - 2, 3)),
                jnp.array([-Cp12 / Cp22, 1, 0]),
                jnp.ones((1, 3)),
            )
        )
        H = jnp.hstack((H1, H2, H3))

    row_sums = jnp.sum(H, axis=1)[:, None]
    H = H / row_sums

    return jnp.transpose(H)


def bs(x, degree, knots, bknots, calcintercept, calcderiv):
    """Build a B-spline basis and optionally its first derivative."""
    full_knots = jnp.concatenate(
        (
            jnp.repeat(bknots[0], degree + 1),
            jnp.atleast_1d(jnp.asarray(knots)),
            jnp.repeat(bknots[1], degree + 1),
        )
    )
    x = x[:, None]
    basis = ((full_knots[:-1] <= x) & (x < full_knots[1:])).astype(x.dtype)
    # At the upper boundary use the left-hand limit of the final interval.
    basis = basis.at[:, -(degree + 1)].set(
        jnp.where(x[:, 0] == bknots[1], 1, basis[:, -(degree + 1)])
    )
    derivative = jnp.zeros_like(basis)

    for order in range(1, degree + 1):
        left = full_knots[: -(order + 1)]
        right = full_knots[order + 1 :]
        left_width = full_knots[order:-1] - left
        right_width = right - full_knots[1:-order]
        # Keep both branches finite at repeated knots for autodiff.
        left_term = (
            basis[:, :-1]
            * (left_width != 0)
            / jnp.where(left_width == 0, 1, left_width)
        )
        right_term = (
            basis[:, 1:]
            * (right_width != 0)
            / jnp.where(right_width == 0, 1, right_width)
        )
        if calcderiv and order == degree:
            derivative = order * (left_term - right_term)
        basis = (x - left) * left_term + (right - x) * right_term

    if not calcintercept:
        basis = basis[:, 1:]
        derivative = derivative[:, 1:]
    return (basis, derivative) if calcderiv else basis


def ns(x, knots, bknots, calcintercept, calcderiv):
    """Build a natural spline basis and optionally its first derivative."""
    allknots = jnp.hstack(
        (
            jnp.repeat(bknots[0], 4)[None, :],
            jnp.array(knots)[None, :],
            jnp.repeat(bknots[1], 4)[None, :],
        )
    )

    if calcderiv:
        bsplines, dbsplines = bs(x, 3, knots, bknots, 1, 1)
    else:
        bsplines = bs(x, 3, knots, bknots, 1, 0)

    # Extrapolate linearly beyond the boundary knots.
    bs_bknots, dbs_bknots = bs(jnp.array(bknots), 3, knots, bknots, 1, 1)
    x = x[:, None]
    bsplines = jnp.where(
        x < bknots[0],
        bs_bknots[0, :] + dbs_bknots[0, :][None] * (x - bknots[0]),
        bsplines,
    )
    bsplines = jnp.where(
        x > bknots[1],
        bs_bknots[1, :] + dbs_bknots[1, :][None] * (x - bknots[1]),
        bsplines,
    )

    H = ns_getH(allknots)
    bsplines = jnp.matmul(bsplines, H)

    if not calcintercept:
        bsplines = bsplines[:, :-1]

    if calcderiv:
        dbsplines = jnp.where(x < bknots[0], dbs_bknots[0, :], dbsplines)
        dbsplines = jnp.where(x > bknots[1], dbs_bknots[1, :], dbsplines)
        dbsplines = jnp.matmul(dbsplines, H)
        if not calcintercept:
            dbsplines = dbsplines[:, :-1]

    return (bsplines, dbsplines) if calcderiv else bsplines


vbs = jit(vmap(bs, (0, None, None, None, None, None)), static_argnums=(1, 4, 5))
vns = jit(vmap(ns, (0, None, None, None, None)), static_argnums=(3, 4))
