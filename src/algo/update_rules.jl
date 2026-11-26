# Update rules of the augmented Lagrangian, see `pricing.jl` for `UpdateRule` and
# `PricingState`.

"""SCvx* rule: update when an accepted step decreases the merit by less than `delta`."""
Base.@kwdef struct DeltaUpdate <: UpdateRule
    penalty_beta::Float64 = 2.0
    penalty_max::Float64 = 1e8
    delta_gamma::Float64 = 0.9
    function DeltaUpdate(penalty_beta, penalty_max, delta_gamma)
        penalty_beta >= 1 || throw(ArgumentError("penalty_beta must be at least 1"))
        0 < delta_gamma < 1 || throw(ArgumentError("delta_gamma must be in (0, 1)"))
        return new(penalty_beta, penalty_max, delta_gamma)
    end
end

"""Outer augmented-Lagrangian rule: update at stationary points only; the weight grows
unless the violation decreased by the factor `eta`."""
Base.@kwdef struct StationaryUpdate <: UpdateRule
    penalty_beta::Float64 = 10.0
    penalty_max::Float64 = 1e8
    eta::Float64 = 0.25
    function StationaryUpdate(penalty_beta, penalty_max, eta)
        penalty_beta > 1 || throw(ArgumentError("penalty_beta must be greater than 1"))
        0 < eta < 1 || throw(ArgumentError("eta must be in (0, 1)"))
        return new(penalty_beta, penalty_max, eta)
    end
end

start(::DeltaUpdate, e::Evaluation) = Inf                 # delta
start(::StationaryUpdate, e::Evaluation) = e.max_violation   # chi

info(::DeltaUpdate, delta) = Dict(:delta => delta)
info(::StationaryUpdate, chi) = Dict(:chi => chi)

"""Update `state` (multipliers, weight, rule state); true if it changed."""
function (u::DeltaUpdate)(state::PricingState, terms, e::Evaluation, step::Step)
    delta = state.rule
    abs(step.actual) < delta || return false
    update_multipliers!(state, terms, e)
    state.weight = min(state.weight * u.penalty_beta, u.penalty_max)
    # a zero first decrease must not freeze the gate
    floor = eps() * max(1.0, abs(step.reference_merit))
    state.rule = isinf(delta) ? max(abs(step.actual), floor) :
                 max(u.delta_gamma * delta, floor)
    return true
end

function (u::StationaryUpdate)(state::PricingState, terms, e::Evaluation, step::Step)
    step.stationary || return false
    update_multipliers!(state, terms, e)
    chi = e.max_violation
    chi < max(step.feasibility_tol, u.eta * state.rule) ||
        (state.weight = min(u.penalty_beta * state.weight, u.penalty_max))
    state.rule = chi
    return true
end
