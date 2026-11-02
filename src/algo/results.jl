"""
    Status

Why a solve ended: `CONVERGED`, `STATIONARY_INFEASIBLE` (a stationary point that is not feasible),
`MAX_ITERATIONS`, `TRUST_EXHAUSTED` (the radius fell below `radius_min`), `SUBPROBLEM_INFEASIBLE`,
`BACKEND_FAILURE`, `EVALUATION_FAILURE` or `CANCELLED` (the callback returned `false`).
"""
@enum Status CONVERGED STATIONARY_INFEASIBLE MAX_ITERATIONS TRUST_EXHAUSTED SUBPROBLEM_INFEASIBLE BACKEND_FAILURE EVALUATION_FAILURE CANCELLED

"""
    Trial

Outcome of one trial solve: `SCvx.ACCEPTED`, `SCvx.REJECTED` (the candidate is discarded and the radius shrinks) or
`SCvx.FAILED` (the convex solve or the evaluation of the candidate failed). The values are not exported.
"""
@enum Trial ACCEPTED REJECTED FAILED

"""Record of one trial solve; unavailable quantities are NaN or `nothing`."""
Base.@kwdef struct IterationRecord
    iteration::Int
    trial::Trial
    radius::Float64
    next_radius::Float64
    penalty::Float64 = NaN
    next_penalty::Float64 = NaN
    message::String = ""
    updated::Union{Bool,Nothing} = nothing
    solver_status::Union{MOI.TerminationStatusCode,Nothing} = nothing
    candidate::Union{Evaluation,Nothing} = nothing
    ratio::Float64 = NaN
    actual_decrease::Float64 = NaN
    predicted_decrease::Float64 = NaN
    reference_merit::Float64 = NaN
    candidate_merit::Float64 = NaN
    local_reference_merit::Float64 = NaN
    local_candidate_merit::Float64 = NaN
    solve_seconds::Float64 = 0.0
    timings::Dict{Symbol,Float64} = Dict{Symbol,Float64}()
    info::Dict{Symbol,Float64} = Dict{Symbol,Float64}()
end

"""Outcome of [`solve`](@ref); query it with `value(result, expr)` and `multiplier(result, c)`."""
struct Result
    status::Status
    evaluation::Evaluation               # at the accepted point
    feasible::Bool
    history::Vector{IterationRecord}
    radius::Float64
    penalty::Float64
    multipliers::Dict{ConstraintRef,Vector{Float64}}   # augmented-Lagrangian ones, not convex duals
end

"""    converged(result)

Whether `result.status == CONVERGED`.
"""
converged(r::Result) = r.status == CONVERGED
JuMP.value(r::Result, e::AbstractJuMPScalar) = value(v -> r.evaluation.point[index(v).value], e)
JuMP.value(r::Result, a::AbstractArray{<:AbstractJuMPScalar}) = map(e -> value(r, e), a)
"""
    multiplier(result, c)

Augmented-Lagrangian multipliers of the nonlinear constraint `c` at the accepted point (they are not convex duals;
empty for an unpriced or `L1`-priced constraint).
"""
multiplier(r::Result, c::ConstraintRef) = r.multipliers[c]
