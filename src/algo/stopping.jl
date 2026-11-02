"""What the loop knows after an accepted step."""
struct Progress
    stationary::Bool  # merit minimized to the tolerance and the region not binding
    feasible::Bool    # original problem satisfied to the feasibility tolerance
    updated::Bool     # the pricing changed its multipliers or weight
    settled::Bool     # updating the multipliers would not move them
end

abstract type Stopping end

"""Converge at a stationary, feasible point whose multipliers are settled."""
struct KKT <: Stopping end
"""Like `KKT` but ignoring the multipliers."""
struct FeasibleStationary <: Stopping end
"""Converge when the pricing reports that it is settled (e.g. `LancelotLagrangian`)."""
struct Settled <: Stopping end

function decide(::KKT, p::Progress)
    p.stationary || return nothing
    p.feasible && return p.settled ? CONVERGED : nothing
    return p.updated ? nothing : STATIONARY_INFEASIBLE
end

function decide(::FeasibleStationary, p::Progress)
    p.stationary || return nothing
    p.feasible && return CONVERGED
    return p.updated ? nothing : STATIONARY_INFEASIBLE
end

decide(::Settled, p::Progress) = p.settled ? CONVERGED : nothing
