import jax.numpy as jnp

from mladutil import linpred


def python_lli(beta, X, wt, M):
    u = M["y"] - linpred(beta, X, 1)
    logsig = beta[1][0]
    return wt * (
        -0.5 * (u * jnp.exp(-logsig)) ** 2 - logsig - 0.5 * jnp.log(2 * jnp.pi)
    )


def python_ll(beta, X, wt, M):
    return jnp.sum(python_lli(beta, X, wt, M))
