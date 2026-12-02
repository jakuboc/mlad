version 16.1
clear all
set more off

* Run from the checkout in a fresh Stata session.
local root "`c(pwd)'"
confirm file "`root'/mlad.ado"
adopath ++ "`root'"

python:
import sys
from pathlib import Path

from sfi import Macro

root = Path(Macro.getLocal("root"))
sys.path[:0] = [str(root), str(root / "tests")]

import mladutil  # noqa: E402

assert Path(mladutil.__file__).samefile(root / "mladutil.py")
end

set seed 6103
set obs 400
generate double x = rnormal()
generate byte y = runiform() < invlogit(-0.3 + 0.6 * x)
generate int f = 1 + mod(_n, 5)
generate int group = ceil(_n / 5)
generate byte sample = mod(_n, 7) > 0
generate byte level = mod(_n, 3)
generate double off = 0.1 * sin(_n)
local opt "llfile(logit_ll) othervars(y)"

* Clustered and unclustered controls, with omitted levels and an offset.
foreach vce in robust cluster {
        local vc robust
        local id
        if "`vce'" == "cluster" {
                local vc "cluster group"
                local id id(group)
        }

        quietly logit y x i.level if sample, vce(`vc') offset(off)
        matrix ref_b = e(b)
        matrix ref_V = e(V)
        scalar ref_chi = e(chi2)
        scalar ref_p = e(p)
        scalar ref_df = e(df_m)
        scalar ref_rank = e(rank)

        foreach ll in logit_ll flat_logit_ll flat_logit_lli {
                local flat
                if "`ll'" != "logit_ll" local flat allbetas

                foreach method in equation direct {
                        quietly mlad (q: = x i.level, offset(off)) ///
                                if sample, llfile(`ll') othervars(y) ///
                                `flat' `id' robustok scoretype(`method')
                        mata: assert(mreldif(st_matrix("ref_b"), ///
                                st_matrix("e(b)")) < 1e-6)
                        mata: assert(mreldif(st_matrix("ref_V"), ///
                                st_matrix("e(V)")) < 1e-6)
                        assert reldif(e(chi2), ref_chi) < 1e-6
                        assert abs(e(p) - ref_p) < 1e-6
                        assert e(df_m) == ref_df & e(rank) == ref_rank
                        assert e(sample) == sample
                }
        }
}

* Preserve Stata's constrained model test when the covariance changes.
program define logit_ll_lf
        version 16.1
        args lnf eta

        quietly replace `lnf' = ln(invlogit((2 * $ML_y1 - 1) * `eta'))
end

constraint free
local bound = r(free)
constraint define `bound' [q]x = [q]off
quietly ml model lf logit_ll_lf (q: y = x off i.level), ///
        constraints(`bound') vce(cluster group) maximize
matrix ref_V = e(V)
scalar ref_chi = e(chi2)
scalar ref_df = e(df_m)
foreach method in direct equation {
        quietly mlad (q: y = x off i.level), `opt' id(group) ///
                robustok scoretype(`method') constraints(`bound')
        mata: assert(mreldif(st_matrix("ref_V"), st_matrix("e(V)")) < 1e-6)
        assert reldif(e(chi2), ref_chi) < 1e-6
        assert e(df_m) == ref_df
}
constraint drop `bound'

* Frequency weights must reproduce explicit row replication.
foreach vce in robust cluster {
        local vc robust
        local id
        if "`vce'" == "cluster" {
                local vc "cluster group"
                local id id(group)
        }

        preserve
        quietly expand f
        quietly logit y x if sample, vce(`vc')
        matrix ref_V = e(V)
        scalar ref_n = e(N)
        restore

        foreach ll in logit_ll flat_logit_lli {
                local flat
                if "`ll'" == "flat_logit_lli" local flat allbetas

                foreach method in equation direct {
                        quietly mlad (q: = x) if sample [fw=f], ///
                                llfile(`ll') othervars(y) `flat' `id' ///
                                robustok scoretype(`method')
                        mata: assert(mreldif(st_matrix("ref_V"), ///
                                st_matrix("e(V)")) < 1e-6)
                        assert e(N) == ref_n
                }
        }
}

quietly logit y [fw=f], vce(robust)
scalar ref_b0 = _b[_cons]
scalar ref_se0 = _se[_cons]
quietly mlad (q:) [fw=f], `opt' robustok
assert abs(_b[_cons] - ref_b0) < 1e-6
assert abs(_se[_cons] - ref_se0) < 1e-6

capture mlad (q: = x), `opt' robustok scoretype(diretc)
assert _rc == 198

capture mlad (q: = x) [pw=f], `opt' robustok
assert _rc == 198

replace group = . in 1/100
generate str6 site = string(group) if !missing(group)
quietly logit y x, vce(cluster group)
scalar ref_bx = _b[x]
scalar ref_se = _se[x]
scalar ref_n = e(N)
scalar ref_g = e(N_clust)

foreach id in group site {
        foreach method in direct equation {
                quietly mlad (q: = x), `opt' id(`id') robustok ///
                        scoretype(`method')
                assert e(sample) == !missing(group)
                assert e(N) == ref_n & e(N_clust) == ref_g
                assert "`e(clustvar)'" == "`id'"
                assert abs(_b[x] - ref_bx) < 1e-6
                assert abs(_se[x] - ref_se) < 1e-6
        }
}

* Read the scale coefficient directly in the Python likelihood.
generate double z = 0.2 + 0.5 * x + rnormal()
program define review_gaussian
        version 16.1
        args lnf mu logsig

        quietly replace `lnf' = lnnormalden($ML_y1, `mu', exp(`logsig'))
end

* Use two score blocks with distinct residuals in the final partial block.
preserve
quietly expand 175
quietly replace z = 0.2 + 0.5 * x + 0.1 * level + rnormal()
quietly ml model lf review_gaussian (mu: z = x i.level) (lnsigma:), ///
        vce(robust) maximize
matrix ref_b = e(b)
matrix ref_V = e(V)
scalar ref_ll = e(ll)
foreach method in direct equation {
        quietly mlad (mu: z = x i.level) (lnsigma:), llfile(gaussian_ll) ///
                othervars(z) othervarnames(y) robustok scoretype(`method')
        assert reldif(e(ll), ref_ll) < 1e-8
        mata: assert(mreldif(st_matrix("ref_b"), st_matrix("e(b)")) < 1e-6)
        mata: assert(mreldif(st_matrix("ref_V"), st_matrix("e(V)")) < 1e-9)
}
restore

* A scalar coefficient cannot be interpreted as a vector of row predictors.
capture quietly mlad (mu: z = x) (lnsigma:), llfile(gaussian_scalar_ll) ///
        othervars(z) othervarnames(y) robustok
assert _rc != 0
assert "$MLAD_firstcall" == "" & "$MLAD_exportdata" == ""

* Replay an exported likelihood with multiple static arguments.
tempfile exportdir
mkdir "`exportdir'"
cd "`exportdir'"
scalar multiplier = 7
scalar divisor = 3
quietly mlad (q: = x), llfile(static_logit_ll) othervars(y) ///
        pysetup(static_logit_ll) staticscalars(multiplier divisor) ///
        mlmethod(d0) exportdata
scalar fitted_ll = e(ll)
matrix fitted_b = e(b)

python:
import pickle

from sfi import Matrix, Scalar

from static_logit_ll import python_ll

with open("mlad_data.pkl", "rb") as stream:
    data = pickle.load(stream)
assert data["staticscalars"] == (7, 3)
assert (data["M"]["first_design"] == data["X"][1]).all()
assert list(data["beta"][0]) == Matrix.get("fitted_b")[0]
value = python_ll(
    data["beta"], data["X"], data["wt"], data["M"], *data["staticscalars"]
)
assert abs(float(value) - Scalar.getValue("fitted_ll")) < 1e-6
end

erase mlad_data.pkl
cd "`root'"
rmdir "`exportdir'"

display as text "mlad estimation regression checks passed"
