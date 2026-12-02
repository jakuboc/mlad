from logit_ll import python_ll as log_likelihood


def mlad_setup(M):
    M["setup_rows"] = M["y"].shape[0]


def mlad_setup_design(M, X):
    assert X[1].shape == (M["setup_rows"], 2)
    M["first_design"] = X[1]


def python_ll(beta, X, wt, M, multiplier, divisor):
    return log_likelihood(beta, X, wt, M) * multiplier / divisor
