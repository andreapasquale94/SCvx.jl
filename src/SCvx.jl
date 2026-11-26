module SCvx

using JuMP
import MathOptInterface as MOI
using ForwardDiff
using LinearAlgebra
using Printf
import CommonSolve: solve   # the `solve` of SciML: both can be used unqualified

# The abstract types `Pricing`, `UpdateRule`, `Judge`, `Stopping` and `AbstractLogger` are
# extension interfaces: not exported, documented where they are defined, extended with the
# module prefix.

# --- Configuration ------------------------------------------------------------------------

export SolverConfig
include("algo/config.jl")

# --- Nonlinear terms ----------------------------------------------------------------------

export NonlinearEquality, NonlinearInequality
include("model/terms.jl")

# --- Variables: initial values and scales -------------------------------------------------

export Scaled
include("model/variables.jl")

# --- Evaluation of the original problem ---------------------------------------------------

export Evaluation
include("model/evaluation.jl")

# --- Results ------------------------------------------------------------------------------

export Status, CONVERGED, STATIONARY_INFEASIBLE, MAX_ITERATIONS, TRUST_EXHAUSTED,
       SUBPROBLEM_INFEASIBLE, BACKEND_FAILURE, EVALUATION_FAILURE, CANCELLED
export Trial, IterationRecord, Result, converged, multiplier
include("algo/results.jl")

# --- Trust region -------------------------------------------------------------------------

export TrustRegion
include("model/trust_region.jl")

# --- Judge and stopping -------------------------------------------------------------------

export RatioTest
include("algo/judges.jl")

export KKT, FeasibleStationary, Settled
include("algo/stopping.jl")

# --- Pricing of the relaxed constraints ---------------------------------------------------

export L1, AugmentedLagrangian, LancelotLagrangian
include("algo/pricing.jl")

export DeltaUpdate, StationaryUpdate
include("algo/update_rules.jl")

# --- Subproblem ---------------------------------------------------------------------------

include("model/subproblem.jl")

# --- Logging ------------------------------------------------------------------------------

export Logger, LogLevel, SILENT, INFO, FULL
include("algo/logging.jl")

# --- Solver -------------------------------------------------------------------------------

export Solver, solve
include("algo/solver.jl")

export SCvxL1, SCvxStar, SCvxAL, SCvxLancelot
include("algo/variants.jl")

# --- Precompilation -----------------------------------------------------------------------

using PrecompileTools
include("precompile.jl")

end
