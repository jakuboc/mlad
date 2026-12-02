import jax.numpy as jnp

from mladutil import linpred


def python_ll(beta, X, wt, M):
    eta = linpred(beta, X, 1)
    return jnp.sum(wt * (M["y"] * eta - jnp.logaddexp(0.0, eta)))
