*! version 1.3.1 Paul Lambert, fork by Jakub Červený, 02dec2026
program define mlad_ll
  version 16.1 
  args todo b lnf g H
  tempname btmp gtmp Htmp

// Call after convergence to obtain robust variance estimates 
  if "`todo'" == "robust" {
    GetScores 
    exit
  }

  if inlist("`todo'", "tidy", "discard") {
    if "`todo'" == "tidy" & ${MLAD_exportdata} LoadFittedBetas
    python: tidymlad(mlad, Macro.getLocal("todo") == "tidy")
    exit
  }

// First call need to check for factor variables 
  if ${MLAD_firstcall} {
    Checkfv `b'
    
    if ($MLAD_verbose) di "Setting up in Python"
    forvalues i = 1/${ML_n} {
      tempname b`i' 
      if ${MLAD_hasfv`i'} {
        _ms_eq_info, matrix(`b')
        matrix `b`i'' = `b'[1,"`r(eq`i')':"]
        _ms_extract_varlist ${ML_x`i'}, matrix(`b`i'') noomitted
        mlad_add_bn "`r(varlist)'"  
        fvrevar `r(varlist)'
        ////global MLAD_Nparams `Nparams' `=wordcount("`r(varlist)'")'
        global MLAD_X_eq`i' `r(varlist)'
      }    
    }
  }
  
// Extract beta matrix for each equation  
  if (!${MLAD_allbetas}) {
    forvalues i = 1/${ML_n} {
      tempname b`i' 
      matrix `b`i'' = `b'[1,${ML_fp`i'}..${ML_lp`i'}]
      if ${MLAD_hasfv`i'} mata: reduceb()
    }
  }
  else {
    matrix `btmp' = `b'
    if ${MLAD_hasanyfv} mata: reduceb()
  }    
  
// Setup on first call 
//  -- optionally run set llsetup
//  --  read data, initial betas, scalaras, matrices etc into Python on first call
  if ${MLAD_firstcall} {
    if "$MLAD_llsetup" != "" {
      mata: ${MLAD_llsetup}()
    }
    python: GetInfo(mlad)
    global MLAD_firstcall 0
    if (${MLAD_pyoptimize}) {
      tempvar btomata
      mata: zerostob()
      mata: _MLM1.S.params = st_matrix(st_local("btomata"))
    }
    if (${MLAD_verbose}) di "Finishing setting up in Python"
    if (${MLAD_verbose}) di "Fitting model"
  }
  
  
// Calculate log-likelihood, gradient and Hessian in Python
  python: calcAll(mlad,`todo')

// Recreate full matrices if factor variables
  if ${MLAD_hasanyfv} {  
    if `todo'>0 mata: zerostog()
    if `todo'>1 mata: zerostoH()
  }

  if $MLAD_minlike {
    scalar `lnf' = -`lnf'
    if `todo'>0 matrix `g' = -`g'
    if `todo'>1 matrix `H' =- `H'
  }  
end

// Check whether factor variables
program define Checkfv
  local b `1'
  global MLAD_hasanyfv 0
  global MLAD_eqcount ${ML_n}
  forvalues i = 1/${ML_n} {
    tempname b`i' 

    fvexpand ${ML_x`i'}
    global MLAD_hasfv`i' = ("`r(fvops)'" == "true")
    if ${MLAD_hasfv`i'} global MLAD_hasanyfv 1
  }
  global MLAD_gname = cond(${MLAD_hasanyfv},"gtmp","g")
  global MLAD_Hname = cond(${MLAD_hasanyfv},"Htmp","H")
end

* Reload the fitted coefficients after ml has finished evaluating derivatives.
program define LoadFittedBetas
  if (!${MLAD_allbetas}) {
    forvalues i = 1/`e(k_eq)' {
      tempname b`i'
      _ms_eq_info
      matrix `b`i'' = e(b)[1,"`r(eq`i')':"]
      if ${MLAD_hasfv`i'} mata: reduceb()
    }
  }
  else {
    tempname btmp
    matrix `btmp' = e(b)
    if ${MLAD_hasanyfv} mata: reduceb()    
  }
  python: loadBetas(mlad)
end

program define GetScores, eclass
  LoadFittedBetas
  tempvar touse
  quietly generate byte `touse' = e(sample)

  tempname omit
  quietly _ms_omit_info e(b)
  matrix `omit' = r(omit)
  local frequency = "`e(wtype)'" == "fweight"
  python: Macro.setLocal("has_lli", str(int(callable(getattr(ll, "python_lli", None)))))

  if "$MLAD_scoretype" == "equation" {
    local k = e(k_eq)
    if `has_lli' {
      local k = colsof(e(b))
      local allcons allcons
    }

    forvalues i = 1/`k' {
      tempvar score`i'
      quietly generate double `score`i'' = 0 if `touse'
      local scorevars `scorevars' `score`i''
    }
    python: scores_to_stata_equation(mlad)

    if `frequency' local fw "[fw`e(wexp)']"
    if ${MLAD_hasid} local cluster cluster(${MLAD_idvar})
    _robust `scorevars' if `touse' `fw', `cluster' `allcons'
    if ${MLAD_hasid} ereturn local clustvar ${MLAD_idorig}
  }
  else {
    tempname Vmodel Vdirect
    matrix `Vmodel' = e(V)
    matrix `Vdirect' = e(V)
    python: scores_to_stata_direct(mlad)

    ereturn repost V = `Vdirect'
    ereturn matrix V_modelbased = `Vmodel'
    ereturn local vcetype "Robust"
    if ${MLAD_hasid} {
      ereturn local vce cluster
      ereturn local clustvar ${MLAD_idorig}
      ereturn scalar N_clust = `score_clusters'
    }
    else ereturn local vce robust
  }

  * Recompute the rank and model test using the posted sandwich covariance.
  tempname invV
  matrix `invV' = syminv(e(V))
  ereturn scalar rank = colsof(`invV') - diag0cnt(`invV')
  _prefix_model_test, minimum
end

program define mlad_add_bn, rclass
  foreach v in `1' {
    _ms_parse_parts `v'
    if "`r(type)'" == "variable" {
      local varlist `varlist' `v'
      continue
    }
    else if "`r(type)'" == "interaction" {
      local vtmp `v'
      forvalues k = 1/`r(k_names)' {
        
        capture confirm integer number `r(op`k')'
        if !_rc local vtmp = subinstr("`vtmp'","`r(op`k')'.","`r(op`k')'bn.",.)
      }
      local varlist `varlist' `vtmp'
    }
    else {
      local vtmp = subinstr("`v'",".","bn.",.)
      local varlist `varlist' `vtmp'
    }
  }
  return local varlist `varlist' 
end


/////////////////
/// MATA CODE ///
/////////////////
version 16.1
mata:

// remove zeros from beta matrix
void function reduceb()
{
  allbetas = strtoreal(st_global("MLAD_allbetas"))

  if(allbetas) {
    eq = "" 
    bname = st_local("btmp")
  }
  else {
    eq = st_local("i")
    bname = st_local("b" + eq)
  }
  b  = st_matrix(bname)
  stata("_ms_omit_info " + bname)
  omit = st_matrix("r(omit)")
  st_matrix(bname,select(b,1:-omit))
}

// Add back zeros to b vector if factor variables
void function zerostob() {
  stata("_ms_omit_info " + st_local("b"))
  omit = st_matrix("r(omit)")
  newb = J(1,strtoreal(st_global("ML_k")),0)
  newb[selectindex(1:-omit)] = st_matrix(st_local("btmp"))
  st_matrix(st_local("btomata"),newb)
}

// Add back zeros to g vector if factor variables
void function zerostog() {
  stata("_ms_omit_info " + st_local("b"))
  omit = st_matrix("r(omit)")
  newg = J(1,strtoreal(st_global("ML_k")),0)
  newg[selectindex(1:-omit)] = st_matrix(st_local("gtmp"))
  st_matrix(st_local("g"),newg)
}

// Add back zeros to H matrix if factor variables
void function zerostoH() {
  omit = st_matrix("r(omit)")
  Nk = strtoreal(st_global("ML_k"))
  newH = J(Nk,Nk,0)
  nonzeros = selectindex(1:-omit)
  newH[nonzeros,nonzeros] = st_matrix(st_local("Htmp"))
  st_matrix(st_local("H"),newH)
}

end

///////////////////
/// PYTHON CODE ///
///////////////////
version 16.1
python:
## Need double precision
import jax
jax.config.update("jax_enable_x64", True)

## import modules
import importlib
from sfi import Data, Macro, Scalar, Matrix, Missing
import numpy as np
import jax.numpy as jnp 
from jax import grad, jit, jacrev, jacfwd, hessian, vmap
from jax.numpy.linalg import inv
from scipy.optimize import minimize
import mladutil as mu
import os
import pickle
import tempfile

# Memory debug
def print_memory():
    device = jax.devices()[0]
    if device.platform == 'gpu':
        stats = device.memory_stats()
        print(f"GPU Memory: {stats.get('bytes_in_use', 0)/1e9:.2f} GB")
    else:
        # For CPU, use Python's tracemalloc or psutil
        import psutil
        process = psutil.Process()
        mem_gb = process.memory_info().rss / 1e9
        print(f"CPU Memory (process): {mem_gb:.2f} GB")

## load likelhood function
ll_filename = Macro.getGlobal("MLAD_llfile")
ll = importlib.import_module(ll_filename)
ll = importlib.reload(ll)

## mlad class
class mlad:
  'mlad class'
  pass
  
###############################
### Load initial infomation ###
###############################
def read_design(names, hascons, nobs, sample):
  """Transfer predictors in sample order, bounding temporary Python lists."""
  design = np.empty((nobs, len(names) + int(hascons)))
  cols_per_read = max(1, 1_000_000 // nobs)
  for start in range(0, len(names), cols_per_read):
    cols = names[start:start + cols_per_read]
    values = Data.get(cols, selectvar=sample, missingval=np.nan)
    design[:, start:start + len(cols)] = np.asarray(values).reshape(nobs, len(cols))
    del values
  if hascons:
    design[:, -1] = 1
  return jnp.asarray(design)


def GetInfo(mlad):
  ## General information
  mlad.N_equations   = int(Macro.getGlobal("ML_n"))

  mlad.hasjit        = int(Macro.getGlobal("MLAD_hasjit"))
  mlad.touse         = Macro.getGlobal("ML_sample")
  mlad.hasscalars    = int(Macro.getGlobal("MLAD_hasscalars"))
  mlad.hasmatrices   = int(Macro.getGlobal("MLAD_hasmatrices"))
  mlad.hasstatics    = Macro.getGlobal("MLAD_staticscalars") != ""
  mlad.haspygradient = int(Macro.getGlobal("MLAD_haspygradient")) 
  mlad.haspyhessian  = int(Macro.getGlobal("MLAD_haspyhessian")) 
  mlad.pyoptimize    = int(Macro.getGlobal("MLAD_pyoptimize")) 
  mlad.allbetas      = int(Macro.getGlobal("MLAD_allbetas"))
  mlad.verbose       = int(Macro.getGlobal("MLAD_verbose"))
  mlad.memdebug      = int(Macro.getGlobal("MLAD_memdebug"))
  mlad.exportdata    = int(Macro.getGlobal("MLAD_exportdata"))
  matrices           = Macro.getGlobal("MLAD_matrices")
  scalars            = Macro.getGlobal("MLAD_scalars")
  mlad.hasid         = int(Macro.getGlobal("MLAD_hasid"))
  mlad.gname         = Macro.getGlobal("MLAD_gname")
  mlad.Hname         = Macro.getGlobal("MLAD_Hname")
  setupfile          = Macro.getGlobal("MLAD_pysetupfile")
  hassetup           = setupfile != ""
  hasmatnames        = Macro.getGlobal("MLAD_matnames") != ""
  hessian_adtype     = Macro.getGlobal("MLAD_hessian_adtype") 
  
  mlad.tol = jnp.array([0.01])
  mlad.pymax_iter = 12
  
  if(mlad.hasid): mlad.idvar = (Macro.getGlobal("MLAD_idvar"))
  
  ## Check if has factor variables, nocons or offset
  hasfv            = []
  hascons          = []
  hasoffset        = []
  varnames         = []
  mlad.Nvarnames   = []

  for i in range(mlad.N_equations):
    hasfv.append(int(Macro.getGlobal("MLAD_hasfv"+str(i+1))))
    hascons.append((Macro.getGlobal("ML_xc"+str(i+1))==""))
    hasoffset.append(((Macro.getGlobal("ML_xo"+str(i+1))!="")))
    if(hasfv[i]): varnames.append(Macro.getGlobal("MLAD_X_eq"+str(i+1)).split()) 
    else: varnames.append(Macro.getGlobal("ML_x"+str(i+1)).split()) 

  weights = np.asarray(Data.get(Macro.getGlobal("ML_w"), selectvar=mlad.touse,
                                missingval=np.nan), dtype=np.float64).reshape(-1, 1)
  X = [[]]
  for i, names in enumerate(varnames):
    if hasoffset[i]:
      offset = Data.get(Macro.getGlobal("ML_xo" + str(i+1)),
                        selectvar=mlad.touse, missingval=np.nan)
      X[0].append(jnp.asarray(offset).reshape(-1, 1))
    else:
      X[0].append(0)

    # ML_N can count replications. The weight array has one entry per row.
    X.append(read_design(names, hascons[i], len(weights), mlad.touse))

  if mlad.allbetas:
    params = jnp.asarray(Matrix.get(Macro.getLocal("btmp"), rows=0), dtype="float64")
  else:
    params = [[0]] * mlad.N_equations
  mlad.like_fn_args = [params, X, jnp.asarray(weights)]

  ## Additional variables
  mlad.OtherVars = Macro.getGlobal("MLAD_othervars").split()
  mlad.OtherVarnames  = Macro.getGlobal("MLAD_othervarnames").split()
  mlad.Nothervars = len(mlad.OtherVars)
  M = {}
  for v in range(mlad.Nothervars):
    M[mlad.OtherVarnames[v]] = jnp.asarray(np.asarray(Data.get(mlad.OtherVars[v],selectvar=mlad.touse,missingval=jnp.nan)))[:,None]
  
  ## ID variable  
  if(mlad.hasid):
    M["id"] = jnp.asarray((np.asarray(Data.get(mlad.idvar,selectvar=mlad.touse,missingval=-1),dtype='int32')))
    mlad.cluster_ids = M["id"]

  ## matrices ##
  if(mlad.hasmatrices):
    mlad.MatrixList = Macro.getGlobal("MLAD_matrices").split()
    mlad.matnames = Macro.getGlobal("MLAD_matnames").split()
    for i in range(len(mlad.MatrixList)):
      M[mlad.matnames[i]] = jnp.asarray(np.asarray(Matrix.get(mlad.MatrixList[i])))

  ## scalars
  if(mlad.hasscalars):
    mlad.ScalarList = Macro.getGlobal("MLAD_scalars").split()
    mlad.ScalarNames = Macro.getGlobal("MLAD_scalarnames").split()
    for i in range(len(mlad.ScalarList)):
      M[mlad.ScalarNames[i]] =   (Scalar.getValue(mlad.ScalarList[i]))
  mlad.like_fn_args.append(M)
      
  if(mlad.hasstatics):
    mlad.StaticList = Macro.getGlobal("MLAD_staticscalars").split()
    for i in range(len(mlad.StaticList)):
      mlad.like_fn_args.append((Scalar.getValue(mlad.StaticList[i])))
  
    sa_start = 4
    mlad.staticargs = range(sa_start,sa_start+len(mlad.StaticList))
  else: mlad.staticargs = []
  
  ## Other info (Number of parameters) - could add
  M["Nparameters"] = []
  for i in range(mlad.N_equations):
    M["Nparameters"].append(int(Macro.getGlobal("ML_k"+str(i+1))))
  mlad.Nparameters = M["Nparameters"]

  ## likelihood 
  if(mlad.hasjit): mlad.python_ll = jit(ll.python_ll,static_argnums=(mlad.staticargs)) 
  else:            mlad.python_ll = ll.python_ll  
  
  if(mlad.memdebug):
    print("After setting likelihood:")
    print_memory()

  ## Obtain gradient of each equation
  if(mlad.haspygradient): mlad.grad_fn = ll.python_grad
  else: mlad.grad_fn = grad(ll.python_ll)
  
  if(mlad.memdebug):
    print("After creating grad function:")
    print_memory()

  if(mlad.hasjit): mlad.grad_fn = jit(mlad.grad_fn,static_argnums=(mlad.staticargs))
  
  if(mlad.memdebug):
    print("After JIT compilation setup:")
    print_memory()

  ## Obtain Hessian matrix
  if(mlad.haspyhessian): 
    mlad.H_fn = ll.python_hessian
  else:
    if(hessian_adtype   == "revrev"): mlad.H_fn = jacrev(jacrev(ll.python_ll))
    elif(hessian_adtype == "revfwd"): mlad.H_fn = jacfwd(jacrev(ll.python_ll))
    elif(hessian_adtype == "fwdfwd"): mlad.H_fn = jacfwd(jacfwd(ll.python_ll))
    elif(hessian_adtype == "fwdrev"): mlad.H_fn = jacrev(jacfwd(ll.python_ll))
  if(mlad.hasjit): mlad.H_fn = jit(mlad.H_fn,static_argnums=(mlad.staticargs))

  if(hassetup):
    if mlad.verbose: print("Running Python model setup file")
    setup = importlib.import_module(setupfile)
    setup = importlib.reload(setup)
    setup.mlad_setup(M)
    
  if(mlad.pyoptimize):
    #mlad.like_fn_args[0] = mu.NewtonRaphson(mlad)
    #Matrix.store(Macro.getLocal("btmp"),jnp.array(mlad.like_fn_args[0],ndmin=2))
    pysolve = minimize(mlad.python_ll,mlad.like_fn_args[0],
              args=tuple(mlad.like_fn_args[1:]),
              method="BFGS",jac=mlad.grad_fn, hess=mlad.H_fn,
              options={"gtol": 1e-3, "disp": mlad.verbose})
    mlad.like_fn_args[0] = pysolve.x[None,:]
    Matrix.store(Macro.getLocal("btmp"),jnp.array(mlad.like_fn_args[0],ndmin=2))

#########################################################
### Calculations of likelihood, gradients and Hessian ###
#########################################################

#########################################################
### calcAll                                           ###
#########################################################
def calcAll(mlad,todo):
  loadBetas(mlad)
  lnf,g,H = calc_ll_g_H(mlad,todo)

  ## Store results
  Scalar.setValue(Macro.getLocal("lnf"),lnf)
  if(todo>0):  Matrix.store(Macro.getLocal(mlad.gname),g)
  if(todo==2): Matrix.store(Macro.getLocal(mlad.Hname),H)  

##########################################################
### Calculation of lnf, g and H                        ###
##########################################################  
def calc_ll_g_H(mlad,todo):
  lnf = mlad.python_ll(*mlad.like_fn_args)
  if(todo>0):  
    g = jnp.hstack(mlad.grad_fn(*mlad.like_fn_args))[None,:]
    if(mlad.memdebug):
      g[0].block_until_ready()
      print("After calling gradient:")
      print_memory()
  else: g = None
  if(todo==2): 
    if(mlad.haspyhessian): H = mlad.H_fn(*mlad.like_fn_args)
    else: H = StackH(mlad,mlad.H_fn(*mlad.like_fn_args))
  else: H=None
  return(lnf,g,H)

##########################################################
### Stack H                                            ###
##########################################################  
def StackH(mlad,H):
  if mlad.allbetas: return(H)
  for i in range(mlad.N_equations):
    if(i==0): retH = jnp.hstack(H[0])
    else: retH=jnp.vstack((retH,jnp.hstack(H[i])))
  return(retH)  
  
##########################################################
### Load betas from Stata                              ###
##########################################################
def loadBetas(mlad):
  if mlad.allbetas:
    mlad.like_fn_args[0] = jnp.asarray(np.asarray(Matrix.get(Macro.getLocal("btmp"),rows=0),dtype="float64"))
  else:
    for i in range(mlad.N_equations): 
      mlad.like_fn_args[0][i] = jnp.asarray(np.asarray(Matrix.get(Macro.getLocal("b"+str(i+1)),rows=0),dtype="float64"))
 
  
##########################################################
### Scores to Stata - equation level derivatives       ###
##########################################################
def equation_scores(mlad):
  """Differentiate the scalar objective with respect to the linear predictors."""
  params, X, *other = mlad.like_fn_args
  beta = mu.beta_tolist(params, X) if mlad.allbetas else params
  predictors = jnp.stack([mu.linpred(beta, X, i + 1)[:, 0]
                          for i in range(mlad.N_equations)])

  def objective(eta, X, *args):
    design = mu._ScoreDesign(X, eta)
    return ll.python_ll(design.parameters, design, *args)

  derivative = grad(objective)
  if mlad.hasjit:
    derivative = jit(derivative, static_argnums=tuple(mlad.staticargs))
  return np.asarray(derivative(predictors, X, *other))


def score_blocks(mlad, coefficients):
  """Yield fitted, weighted scores in estimation-row order."""
  _, X, weights, *_ = mlad.like_fn_args
  nobs = len(weights)
  if Macro.getLocal("has_lli") == "1":
    def contributions(beta, *args):
      values = jnp.asarray(ll.python_lli(beta, *args))
      if values.shape not in ((nobs,), (nobs, 1)):
        raise ValueError("python_lli must return one contribution per estimation row")
      return values.reshape(nobs), jnp.sum(values)

    # Forward mode seeds coefficients, avoiding an N-by-N observation Jacobian.
    derivative = jacfwd(contributions, has_aux=True)
    if mlad.hasjit:
      derivative = jit(derivative, static_argnums=tuple(mlad.staticargs))
    jac, total = derivative(*mlad.like_fn_args)
    fitted = mlad.python_ll(*mlad.like_fn_args)
    if not np.isclose(total, fitted, rtol=1e-8, atol=1e-8):
      raise ValueError("The sum of python_lli must equal python_ll at the fitted coefficients")
    parts = [jac] if mlad.allbetas else jac
    scores = np.column_stack([np.asarray(part) for part in parts])
    expand = False
  else:
    scores = equation_scores(mlad).T
    expand = coefficients
    if expand:
      designs = [np.asarray(design) for design in X[1:]]

  for start in range(0, nobs, 65536):
    rows = slice(start, min(start + 65536, nobs))
    block = scores[rows]
    if expand:
      block = np.column_stack([design[rows] * block[:, i, None]
                               for i, design in enumerate(designs)])
    if not np.all(np.isfinite(block) & (block < Missing.getValue())):
      raise ValueError("Nonfinite scores in the estimation sample")
    yield rows, block


def scores_to_stata_equation(mlad):
  targets = Macro.getLocal("scorevars").split()
  if Macro.getLocal("has_lli") == "1":
    omitted = np.asarray(Matrix.get(Macro.getLocal("omit"))).ravel()
    targets = [name for name, omit in zip(targets, omitted) if not omit]
  weights = np.asarray(mlad.like_fn_args[2])
  obs = None
  if len(weights) != Data.getObsTotal():
    obs = np.flatnonzero(Data.get(Macro.getLocal("touse")))
    if len(obs) != len(weights):
      raise ValueError("Scores do not match the estimation sample")

  for rows, block in score_blocks(mlad, coefficients=False):
    if Macro.getLocal("frequency") == "1":
      # _robust applies fweights to unweighted scores.
      block = block / weights[rows]
    indices = range(rows.start, rows.stop) if obs is None else obs[rows].tolist()
    Data.store(targets, indices, block.tolist())


def scores_to_stata_direct(mlad):
  weights = np.asarray(mlad.like_fn_args[2]).ravel()
  active = np.flatnonzero(np.asarray(Matrix.get(Macro.getLocal("omit"))).ravel() == 0)
  vname = Macro.getLocal("Vdirect")
  full = np.asarray(Matrix.get(vname))
  bread = full[np.ix_(active, active)]
  if not np.all(np.isfinite(bread) & (bread < Missing.getValue())):
    raise ValueError("Missing or nonfinite model-based covariance")
  meat = np.zeros_like(bread)
  frequency = Macro.getLocal("frequency") == "1"
  if mlad.hasid:
    clusters, ids = np.unique(np.asarray(mlad.cluster_ids), return_inverse=True)
    units = len(clusters)
    totals = np.zeros((units, len(active)))
  else:
    units = weights.sum() if frequency else len(weights)

  for rows, block in score_blocks(mlad, coefficients=True):
    if mlad.hasid:
      np.add.at(totals, ids[rows], block)
    else:
      if frequency:
        # The likelihood score already contains f. Replication needs f*s*s'.
        block = block / np.sqrt(weights[rows, None])
      meat += mu._covariance_product(block.T, block)

  if mlad.hasid:
    meat = mu._covariance_product(totals.T, totals)
    Macro.setLocal("score_clusters", str(units))
  # Stata returns zero covariance when there is only one sampling unit.
  correction = units / (units - 1) if units > 1 else 0.0
  left = mu._covariance_product(bread, meat)
  covariance = mu._covariance_product(left, bread.T)
  covariance = (0.5 * covariance + 0.5 * covariance.T) * correction
  if not np.all(np.isfinite(covariance) & (covariance < Missing.getValue())):
    raise FloatingPointError("Robust covariance exceeds the Stata double range")
  full.fill(0)
  full[np.ix_(active, active)] = covariance
  Matrix.store(vname, full.tolist())

def jax_to_numpy(obj):
  # Recursively convert JAX arrays to numpy arrays
  if hasattr(obj, '__array__'):
      return np.array(obj)
  elif isinstance(obj, dict):
      return {k: jax_to_numpy(v) for k, v in obj.items()}
  elif isinstance(obj, tuple):
    return tuple(jax_to_numpy(item) for item in obj)
  elif isinstance(obj, list):
      return [jax_to_numpy(item) for item in obj]
  else:
      return obj

def exportdata(mlad):
  export_data = {
      'beta': mlad.like_fn_args[0],
      'X': mlad.like_fn_args[1],
      'wt': mlad.like_fn_args[2],
      'M': mlad.like_fn_args[3],
      'staticscalars': tuple(mlad.like_fn_args[4:]),
  }
  export_data_np = jax_to_numpy(export_data)

  # Replace the previous export only after serialization succeeds.
  stream = tempfile.NamedTemporaryFile(dir=".", delete=False)
  try:
    with stream:
      pickle.dump(export_data_np, stream)
    os.replace(stream.name, "mlad_data.pkl")
  finally:
    if os.path.exists(stream.name):
      os.unlink(stream.name)

  print("Data exported to mlad_data.pkl")

##########################################################
### delete stuff                                       ###
##########################################################
def tidymlad(mlad, completed):
  if completed and mlad.exportdata:
    exportdata(mlad)

  mlad.X            = None
  mlad.N_equations  = None
  mlad.cluster_ids  = None
  mlad.Nothervars   = None
  mlad.OtherVars    = None
  mlad.hasid        = None
  mlad.hasscalars   = None
  mlad.hasmatrices  = None
  mlad.hasjit       = None
  mlad.like_fn_args = None
  mlad.Nscalars     = None
  mlad.Nmatrices    = None
  mlad.python_ll    = None
  mlad.grad_fn      = None
  mlad.H_fn         = None
  mlad.gname        = None
  mlad.Hname        = None
  mlad.pyupdates    = None
 
end
