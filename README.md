# mlad

`mlad` fits maximum likelihood models in Stata using a likelihood written in Python. JAX supplies the derivatives for Stata’s optimizer. This repository tracks Jakub Červený’s changes to Paul Lambert’s [SSC package](https://econpapers.repec.org/software/bocbocode/s458979.htm). Lambert’s [worked examples](https://pclambert.net/software/mlad.html) show how to write a likelihood.

## Install from a local checkout

Use Stata 16.1 or later with a configured Python interpreter. The evaluator imports JAX, NumPy, SciPy and jaxopt. CPU memory reporting with `memdebug` also uses psutil. Run `python query` in Stata to see which interpreter it uses.

From the repository directory, run the following in Stata. This installs the files into Stata’s configured ado directory. Repeat the installation after editing the checkout, then start a fresh Stata session to load the updated ado and Python code.

```stata
net install mlad, from("`c(pwd)'") replace
which mlad
which mlad_ll
help mlad
```

## Changes since SSC 1.2

The `ssc-20240502` tag records the SSC distribution dated 2 May 2024. The next commit imports the two modified ado-files from the local Stata installation. It adds memory reporting (`memdebug`), exports the fitted model inputs to `mlad_data.pkl` in the current directory (`exportdata`), and changes the equation-score transfer and direct sandwich covariance calculation used by `robustok`.

To review the estimator changes since SSC, run this in the checkout.

```sh
git diff ssc-20240502 -- mlad.ado mlad_ll.ado
```

The package is distributed under [GPL version 3](LICENSE).
