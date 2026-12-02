import jax.numpy as jnp

from mladutil import beta_tolist, linpred


def python_lli(beta, X, wt, M):
    eta = linpred(beta_tolist(beta, X), X, 1)
    return (wt * (M["y"] * eta - jnp.logaddexp(0.0, eta))).ravel()


def python_ll(beta, X, wt, M):
    return jnp.sum(python_lli(beta, X, wt, M))
