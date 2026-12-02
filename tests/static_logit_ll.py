from logit_ll import python_ll as log_likelihood


def python_ll(beta, X, wt, M, multiplier, divisor):
    return log_likelihood(beta, X, wt, M) * multiplier / divisor
