import jax
import jax.numpy as jnp

from mladutil import beta_tolist, linpred


@jax.jit
def python_ll(beta, X, wt, M):
    eta = linpred(beta_tolist(beta, X), X, 1)
    return jnp.sum(wt * (M["y"] * eta - jnp.logaddexp(0.0, eta)))
