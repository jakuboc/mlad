# mlad

`mlad` fits maximum likelihood models in Stata using a likelihood written in Python. JAX supplies the derivatives for Stata’s optimizer. This repository tracks Jakub Červený’s changes to Paul Lambert’s [SSC package](https://econpapers.repec.org/software/bocbocode/s458979.htm). Lambert’s [worked examples](https://pclambert.net/software/mlad.html) show how to write a likelihood.

## Install from a local checkout

Use Stata 16.1 or later with a configured Python interpreter. The evaluator imports JAX, NumPy and SciPy. CPU memory reporting with `memdebug` also uses psutil. Run `python query` in Stata to see which interpreter it uses.

From the repository directory, run the following in Stata. This installs the files into Stata’s configured ado directory. Repeat the installation after editing the checkout, then start a fresh Stata session to load the updated ado and Python code.

```stata
net install mlad, from("`c(pwd)'") replace
which mlad
which mlad_ll
help mlad
```

## Changes since SSC 1.2

The `ssc-20240502` tag records the SSC distribution dated 2 May 2024. The next commit imports the two modified ado-files from the local Stata installation. It adds memory reporting (`memdebug`), exports the fitted model inputs to `mlad_data.pkl` in the current directory (`exportdata`), and changes the equation-score transfer and direct sandwich covariance calculation used by `robustok`.

### Robust inference in 1.3.0

Both score methods support clustered inference and frequency weights. Observations
with missing cluster IDs are excluded from the fit, and the reported Wald test
uses the final covariance matrix. Probability weights are rejected during option
validation.

As of 1.3.1, the direct sandwich estimator recomputes a matrix product
without BLAS if NumPy signals a floating-point exception. This handles
spurious warnings from Apple Accelerate. A nonfinite result stops estimation.

For models that use `mladutil.linpred` for every equation, the scalar
`python_ll` is sufficient. If the likelihood accesses coefficients directly
or constructs its own predictors, expose the individual weighted contributions
as `python_lli` and define `python_ll` as their sum. Both functions take the
same arguments, including any static scalars. Each row of `python_lli` must
correspond to one estimation observation. This works with `allbetas` as well
as separate coefficient vectors.

The `exportdata` pickle includes static arguments in call order. Use
`d.get("staticscalars", ())` when reading both current and older exports.

### Evaluator performance in 1.3.2

After setup, the evaluator reads Stata's coefficient vector once per evaluation
and reuses the equation boundaries and omitted positions. It transfers the
gradient and Hessian back to Stata in bulk. For likelihoods with `python_lli`,
robust inference assembles score columns in blocks of up to 65,536 rows. JAX
still computes the full Jacobian of the individual contributions.

Version 1.3.3 lets a Python setup module define `mlad_setup_design(M, X)`.
It runs after `mlad_setup(M)` and can prepare likelihood data using the
expanded equation designs for the estimation sample.

Run the regressions in a fresh Stata session from the checkout with
`do tests/regression.do`. Run the numerical utility checks with
`python tests/test_util.py` using the Python interpreter configured for Stata.

To review the estimator changes since SSC, run this in the checkout.

```sh
git diff ssc-20240502 -- mlad.ado mlad_ll.ado
```

The package is distributed under [GPL version 3](LICENSE).
