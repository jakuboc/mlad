*! version 1.2 2024-05-01
*! Local equation-score transfer and direct sandwich fixes, 01dec2026
program define mlad_ll
  version 16.1 
  args todo b lnf g H
  tempname btmp gtmp Htmp

// Call after convergence to obtain robust variance estimates 
  if "`todo'" == "robust" {
    GetScores 
    exit
  }

// Call after convergence to drop data from Python  
  if "`todo'" == "tidy" {
	
    python: tidymlad(mlad)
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
  forvalues i = 1/${ML_n} {
    tempname b`i' 

    fvexpand ${ML_x`i'}
    global MLAD_hasfv`i' = ("`r(fvops)'" == "true")
    if ${MLAD_hasfv`i'} global MLAD_hasanyfv 1
  }
  global MLAD_gname = cond(${MLAD_hasanyfv},"gtmp","g")
  global MLAD_Hname = cond(${MLAD_hasanyfv},"Htmp","H")
end

// get scores to calculate robust standard errors
program define GetScores, eclass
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
  tempvar touse
  gen byte `touse' = e(sample)

  if "$MLAD_scoretype"=="equation" {
    forvalues i = 1/`e(k_eq)' {
      tempvar eq`i'
      quietly generate double `eq`i'' = .
      local eqlist `eqlist' `eq`i''
    }
    python: scores_to_stata_equation(mlad)
    if ${MLAD_hasid} local cluster cluster(${MLAD_idvar})
    _robust `eqlist', `cluster'
    if ${MLAD_hasid} ereturn local clustvar ${MLAD_idorig}
  }
  else if "$MLAD_scoretype"=="direct" {
    tempname Vmodel Vdirect omit
    matrix `Vmodel' = e(V)
    matrix `Vdirect' = e(V)
    quietly _ms_omit_info e(b)
    matrix `omit' = r(omit)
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
from jaxopt import ScipyMinimize, BFGS, LBFGS, GradientDescent
from jax.numpy.linalg import inv
from scipy.optimize import minimize
import mladutil as mu
import pickle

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
def GetInfo(mlad):
  ## General information
  mlad.N_equations   = int(Macro.getGlobal("ML_n"))

  Nobs               = int(float(Macro.getGlobal("ML_N")))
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

  X = [0]*(mlad.N_equations+1)
  X[0] = []

  for i in range(mlad.N_equations):
    if hasoffset[i]: X[0].append(jnp.asarray(np.asarray(Data.get(Macro.getGlobal("ML_xo"+str(i+1)),selectvar=mlad.touse,missingval=jnp.nan)))[:,None])
    else: X[0].append(0)

    if(len(varnames[i])>0 or not hascons[i]):
      for v in range(len(varnames[i])):
        if v==0: X[i+1] = jnp.asarray(np.asarray([Data.get(varnames[i][v],selectvar=mlad.touse,missingval=jnp.nan)]))
        else: X[i+1] = jnp.vstack((X[i+1],jnp.asarray(np.asarray(Data.get(varnames[i][v],selectvar=mlad.touse,missingval=jnp.nan)))))
      if hascons[i]: X[i+1] = jnp.vstack((X[i+1],jnp.ones((1,X[i+1].shape[1]))))
    else: X[i+1] =  jnp.ones((1,Nobs))
    X[i+1] = X[i+1].T


  ## function arguments (beta,X, wt, M, staticscalars]
  mlad.like_fn_args = []
  if mlad.allbetas:
    mlad.like_fn_args.append(jnp.asarray(np.asarray(Matrix.get(Macro.getLocal("btmp"),rows=0),dtype="float64")))
  else:
    mlad.like_fn_args = [[[0]]*mlad.N_equations]
  mlad.like_fn_args.append(X)

  X = None
  
  ## weights
  mlad.like_fn_args.append(jnp.asarray(np.asarray(Data.get(Macro.getGlobal("ML_w"),selectvar=mlad.touse,missingval=jnp.nan)))[:,None])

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
  """Differentiate the fitted likelihood with respect to each row's predictors."""
  loadBetas(mlad)
  params, X, *other = mlad.like_fn_args
  beta = mu.beta_tolist(params, X) if mlad.allbetas else params
  # The evaluator adds X[0]'s offsets, so pass the unoffset predictors here.
  predictors = jnp.stack([design @ coef for design, coef in zip(X[1:], beta)])
  unit_design = [X[0]] + [1] * mlad.N_equations
  differentiate = grad(ll.python_ll)
  if mlad.hasjit:
    differentiate = jit(differentiate, static_argnums=mlad.staticargs)
  return np.asarray(differentiate(predictors, unit_design, *other))


def scores_to_stata_equation(mlad):
  scores = equation_scores(mlad)
  targets = [Macro.getLocal("eq" + str(i + 1)) for i in range(mlad.N_equations)]
  nobs = scores.shape[1]
  rows = None
  if nobs != Data.getObsTotal():
    rows = np.flatnonzero(Data.get(Macro.getLocal("touse")))
    if len(rows) != nobs:
      raise ValueError("Equation scores do not match the estimation sample")

  # Bound the nested Python lists that the Stata Function Interface builds.
  # The destination variables start at Stata system missing.
  missing = Missing.getValue()
  for start in range(0, nobs, 65536):
    stop = min(start + 65536, nobs)
    block = scores[:, start:stop].T
    present = np.any(block != missing, axis=1)
    if present.any():
      obs = np.arange(start, stop) if rows is None else rows[start:stop]
      Data.store(targets, obs[present].tolist(), block[present].tolist())

##########################################################
### Scores to Stata - direct calculation               ###
##########################################################
def scores_to_stata_direct(mlad):
  # The chain rule gives each coefficient score as its equation score
  # times its regressor. Work in blocks to bound the rows-by-slopes matrix.
  scores = equation_scores(mlad)
  designs = [np.asarray(X) for X in mlad.like_fn_args[1][1:]]
  used = np.all(np.isfinite(scores) & (scores < Missing.getValue()), axis=0)
  active = np.flatnonzero(np.asarray(Matrix.get(Macro.getLocal("omit"))).ravel() == 0)
  vname = Macro.getLocal("Vdirect")
  full = np.asarray(Matrix.get(vname))
  bread = full[np.ix_(active, active)]
  meat = np.zeros_like(bread)

  if mlad.hasid:
    ids = np.asarray(mlad.cluster_ids)
    used &= ids >= 0
    counts = np.bincount(ids[used])
    units = np.count_nonzero(counts)
    totals = np.zeros((len(counts), len(active)))
  else:
    units = np.count_nonzero(used)
  if units == 0:
    raise ValueError("No observations contribute to the robust covariance")

  for start in range(0, scores.shape[1], 65536):
    stop = min(start + 65536, scores.shape[1])
    rows = start + np.flatnonzero(used[start:stop])
    if not len(rows):
      continue
    block = np.column_stack([X[rows] * scores[i, rows, None]
                             for i, X in enumerate(designs)])
    if mlad.hasid:
      np.add.at(totals, ids[rows], block)
    else:
      meat += block.T @ block

  if mlad.hasid:
    # Each cluster, including a singleton, contributes one outer product.
    meat = totals.T @ totals
    Macro.setLocal("score_clusters", str(units))
  # Stata returns zero covariance when there is only one sampling unit.
  correction = units / (units - 1) if units > 1 else 0.0
  covariance = (bread @ meat @ bread.T) * correction
  full.fill(0)
  full[np.ix_(active, active)] = (covariance + covariance.T) / 2
  Matrix.store(vname, full.tolist())

def jax_to_numpy(obj):
  # Recursively convert JAX arrays to numpy arrays
  if hasattr(obj, '__array__'):
      return np.array(obj)
  elif isinstance(obj, dict):
      return {k: jax_to_numpy(v) for k, v in obj.items()}
  elif isinstance(obj, list):
      return [jax_to_numpy(item) for item in obj]
  else:
      return obj

def exportdata(*args):
  export_data = {
      'beta': mlad.like_fn_args[0],
      'X': mlad.like_fn_args[1],
      'wt': mlad.like_fn_args[2],
      'M': mlad.like_fn_args[3],
  }
  export_data_np = jax_to_numpy(export_data)

  # Save to pickle
  with open('mlad_data.pkl', 'wb') as f:
    pickle.dump(export_data_np, f)

  print("Data exported to mlad_data.pkl")

##########################################################
### delete stuff                                       ###
##########################################################
def tidymlad(mlad):
  if(mlad.exportdata): 
    exportdata()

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
