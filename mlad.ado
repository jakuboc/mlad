*! version 1.3.0 Paul Lambert, fork by Jakub Červený, 02dec2026
program define mlad
  version 16.1 
  syntax anything [fw pw iw aw] [if][in] ,       ///
                  llfile(string)                 ///
                  [                              ///
                   ADTYPE(string)                ///
                   ALLBetas                      ///   
                   EXPORTDATA			 ///
		   ID(varname)                   ///
                   INIT(string)                  ///
                   noJIT                         ///
                   LLSETup(string)               ///
                   MATrices(string)              ///
                   MATNames(string)              ///
		   MEMDEBUG                      ///
                   MINLIKE                       ///
                   MLMETHod(string)              ///
                   OTHERvars(varlist)            ///
                   OTHERVARnames(string)         /// 
                   PYGradient                    ///   
                   PYHessian                     ///
                   PYMINIMIZEOPTS(string)        /// Not implemented yet
                   PYOPTimize                    ///
                   PYSETup(string)               ///
                   ROBUSTOK                      ///
                   SCORETYPE(string)             ///
                   SCALars(string)               ///
                   SCALARNames(string)           ///
                   STATICScalars(string)         /// 
                   SEARCH(string)                ///
                   VERBOSE                       ///
                  *]

  _get_diopts diopts options, `options'   
  mlopts mlopts, `options'
  local constraints `s(constraints)'
  marksample touse

// drop program so different modules can be loaded
  capture pr drop mlad_ll
  
  if "`mlmethod'" == "" local mlmethod d2
  if inlist("`mlmethod'","d0","d1","d2","d1debug","d2debug") == 0 {
    di as error "Only the d0, d1, d2, d1debug, d2debug methods are allowed."
    exit 198
  }
  
  if "`adtype'" == "" {
    local adtype revrev
  }
  if !inlist("`adtype'","fwdrev","revfwd","revrev","fwdfwd") {
    di as error "adtype must be either fwdrev, revfwd, revrev, fwdfwd"
    exit 198
  }
  

  if !inlist("`scoretype'", "", "equation", "direct") {
        display as error "scoretype() must be equation or direct"
        exit 198
  }
  if "`robustok'" != "" & "`scoretype'" == "" local scoretype equation

  if "`weight'" == "pweight" {
        display as error "mlad's d-type evaluators do not support pweights"
        exit 198
  }

// check python and modules
  quietly python query
  if "`r(execpath)'" == "" {
    di as error "No link to python executable."
    exit 198
  }
  foreach m in jax scipy importlib numpy {
    capture python which `m'
    if _rc {
      di as error "Python module `m' need to be installed."
      exit 198
    }
  }

// varnames
    if "`othervarnames'" != "" {
      if wordcount("`othervarnames'") != wordcount("`othervars'") {
        di as error "Number of othervarnames must equal number of othervars"
        exit 198      
      }
    }
    else {
      local othervarnames `othervars'
    }
  
// new ID variables
  if "`id'" != "" {
    tempvar tmpid
    markout `touse' `id', strok
    quietly egen long `tmpid' = group(`id') if `touse'
    qui replace `tmpid' = `tmpid' - 1 if `touse'
    quietly summarize `tmpid' if `touse', meanonly
    local Nid = r(max) + 1
  }
  
// matrices
  if "`matrices'" != "" {
    foreach mat in `matrices' {
      confirm matrix `mat'
    }
    if "`matnames'" != ""{
      if wordcount("`matnames'") != wordcount("`matrices'") {
        di as error "Number of matrix names must equal number of matrices"
        exit 198
      }
    }
    else {
      local matnames `matrices'
    }
  }

// scalars
  if "`scalars'" != "" {
    foreach sc in `scalars' {
      confirm scalar `sc'
    }
    if "`scalarnames'" != "" {
      if wordcount("`scalarnames'") != wordcount("`scalars'") {
        di as error "Number of scalar names must equal number of scalars"
        exit 198
      }
    } 
    else {
      local scalarnames `scalars'
    }
 }   
 
 // static scalars
  if "`staticscalars'" != "" {
    foreach sc in `staticscalars' {
      confirm scalar `sc'
    }
  }   
 
  global MLAD_hasid         = "`id'" != ""
  global MLAD_hasmatrices   = "`matrices'" != "" 
  global MLAD_hasscalars    = "`scalars'" != "" 
  global MLAD_hasjit        = "`jit'" == ""
  global MLAD_haspygradient = "`pygradient'" != ""
  global MLAD_haspyhessian  = "`pyhessian'" != ""
  global MLAD_allbetas      = "`allbetas'" != ""  
  global MLAD_minlike       = "`minlike'" != ""  
  global MLAD_pyoptimize    = "`pyoptimize'" != ""  
  global MLAD_verbose       = "`verbose'" != ""
  global MLAD_memdebug      = "`memdebug'" != ""
  global MLAD_exportdata    = "`exportdata'" != ""

  global MLAD_touse          `touse'
  global MLAD_othervars      `othervars'
  global MLAD_othervarnames  `othervarnames'
  global MLAD_idvar          `tmpid'
  global MLAD_idorig         `id'
  global MLAD_Nid            `Nid'
  global MLAD_matrices       `matrices'
  global MLAD_matnames       `matnames' 
  global MLAD_scalars        `scalars'
  global MLAD_scalarnames    `scalarnames'
  global MLAD_staticscalars  `staticscalars'
  global MLAD_hessian_adtype `adtype'
  global MLAD_llfile         `llfile'
  global MLAD_pysetupfile    `pysetup' 
  global MLAD_llsetup        `llsetup' 
  global MLAD_scoretype      `scoretype'
  global MLAD_eqcount        0
  global MLAD_firstcall      1

  if "`search'" != "" local search search(`search')
  if "`init'" != "" local init init(`init')
  
  local show = cond(c(noisily), "noisily", "quietly")
  capture `show' ml model `mlmethod' mlad_ll `anything' [`weight'`exp'] ///
        if `touse', `options' `search' `init' maximize nopreserve
  local rc = _rc

  if !`rc' & "`robustok'" != "" {
        capture `show' mlad_ll robust e(b)
        local rc = _rc
  }
  if !`rc' {
        capture `show' mlad_ll tidy
        local rc = _rc
  }
  if `rc' & !${MLAD_firstcall} {
        capture mlad_ll discard
  }

  * Clear evaluator state after both successful and failed calls.
  forvalues i = 1/${MLAD_eqcount} {
        macro drop MLAD_hasfv`i' MLAD_X_eq`i'
  }
  foreach n in touse othervars othervarnames hasid idvar idorig Nid ///
        hasscalars scalars scalarnames hasmatrices matrices matnames ///
        firstcall eqcount hasanyfv gname Hname llfile hasjit ///
        staticscalars hessian_adtype haspyhessian haspygradient ///
        pysetupfile memdebug exportdata allbetas pyoptimize minlike ///
        verbose llsetup scoretype setupfile stpm3_hazard_setup {
        macro drop MLAD_`n'
  }
  if `rc' exit `rc'

end

  




