"""What a pricing learns about an accepted step."""
struct Step
    actual::Float64             # merit decrease of the step
    reference_merit::Float64    # merit before the step
    stationary::Bool            # the current merit is minimized to the tolerance
    feasibility_tol::Float64
    predicted::Float64          # merit decrease predicted by the local models
end

"""What a pricing reports after an accepted step."""
struct Outcome
    updated::Bool   # the state (multipliers, weight) changed
    settled::Bool   # nothing is left to adjust
end

abstract type UpdateRule end
abstract type Pricing end

"""
What a pricing remembers during one solve; `mu[i]` belongs to `terms[i]` (empty if
unpriced).
"""
mutable struct PricingState{R}
    weight::Float64
    mu::Vector{Vector{Float64}}
    rule::R
    eta::Float64
    nu::Float64
end

function zero_multipliers(terms)
    return Vector{Float64}[zeros(ispriced(t.set) ? t.set.residual.m : 0) for t in terms]
end

# ---- per-term formulas, by dispatch on the pricing and the sense of the constraint ----

"""Fixed-weight exact penalty `weight * (sum|g| + sum max(h, 0))`."""
struct L1 <: Pricing
    weight::Float64
    function L1(weight = 10.0)
        return weight > 0 ? new(weight) :
               throw(ArgumentError("penalty must be strictly positive"))
    end
end

"""Augmented Lagrangian with a common weight; `update` decides when it changes."""
struct AugmentedLagrangian{U <: UpdateRule} <: Pricing
    update::U
    penalty_initial::Float64
    function AugmentedLagrangian(update::U, penalty_initial = 1.0) where {U <: UpdateRule}
        penalty_initial > 0 ||
            throw(ArgumentError("penalty_initial must be strictly positive"))
        update.penalty_max >= penalty_initial ||
            throw(ArgumentError("penalty_max must not be below penalty_initial"))
        return new{U}(update, penalty_initial)
    end
end

"""Augmented Lagrangian of `chi = (g, max(h, 0))` with the LANCELOT outer update."""
Base.@kwdef struct LancelotLagrangian <: Pricing
    penalty_initial::Float64 = 1.0
    penalty_beta::Float64 = 2.0
    penalty_max::Float64 = 1e8
    multiplier_max::Float64 = Inf
    eta::Float64 = 1e-2
    nu::Float64 = 1e-1
    gamma::Float64 = 0.9
    predicted_tol::Float64 = 1e-7
    function LancelotLagrangian(penalty_initial, penalty_beta, penalty_max,
            multiplier_max, eta, nu, gamma, predicted_tol)
        penalty_initial > 0 ||
            throw(ArgumentError("penalty_initial must be strictly positive"))
        penalty_beta > 1 || throw(ArgumentError("penalty_beta must be greater than 1"))
        penalty_max >= penalty_initial ||
            throw(ArgumentError("penalty_max must not be below penalty_initial"))
        multiplier_max > 0 ||
            throw(ArgumentError("multiplier_max must be strictly positive"))
        0 < gamma < 1 || throw(ArgumentError("gamma must be in (0, 1)"))
        return new(penalty_initial, penalty_beta, penalty_max,
            multiplier_max, eta, nu, gamma, predicted_tol)
    end
end

start(p::L1, terms, e) = PricingState(p.weight, zero_multipliers(terms), nothing, NaN, NaN)
function start(p::AugmentedLagrangian, terms, e)
    return PricingState(
        p.penalty_initial, zero_multipliers(terms), start(p.update, e), NaN, NaN)
end
function start(p::LancelotLagrangian, terms, e)
    return PricingState(p.penalty_initial, zero_multipliers(terms), nothing, p.eta, p.nu)
end

# The penalty of one priced term in the subproblem, whose scaled model is the affine `e`.
# `penalty_vars!` adds, once, what the weight and the multipliers do not change; it returns
# the variables the cost is written in and the constraints that contain `sign * e`, as
# `(constraints, sign)` pairs, whose coefficients follow the linearization. `term_cost!` is
# the cost for the current weight and multipliers (it may update bounds of the variables);
# `e()` is the current model, for a cost written in it.
function penalty_vars!(model, ::L1, ::NonlinearEquality, e)
    s = @variable(model, [eachindex(e)])
    return s, [(@constraint(model, e .<= s), 1.0), (@constraint(model, -e .<= s), -1.0)]
end
function penalty_vars!(model, ::Union{L1, LancelotLagrangian}, ::NonlinearInequality, e)
    s = @variable(model, [eachindex(e)], lower_bound=0)
    return s, [(@constraint(model, e .<= s), 1.0)]
end
function penalty_vars!(
        model, ::Union{AugmentedLagrangian, LancelotLagrangian}, ::NonlinearEquality, e)
    return nothing, []
end
function penalty_vars!(model, ::AugmentedLagrangian, ::NonlinearInequality, e)
    s = @variable(model, [eachindex(e)])
    return s, [(@constraint(model, e .<= s), 1.0)]
end

term_cost!(::L1, set, w, mu, s, e) = w * sum(s)
function term_cost!(::Union{AugmentedLagrangian, LancelotLagrangian},
        ::NonlinearEquality, w, mu, s, e)
    y = e()
    return dot(mu, y) + w / 2 * dot(y, y)
end
function term_cost!(::AugmentedLagrangian, ::NonlinearInequality, w, mu, s, e)
    set_lower_bound.(s, -mu ./ w)
    return dot(mu, s) + w / 2 * dot(s, s)
end
function term_cost!(::LancelotLagrangian, ::NonlinearInequality, w, mu, s, e)
    return dot(mu, s) + w / 2 * dot(s, s)
end

# The same penalty, numerically, from a scaled residual `r`.
term_merit(::L1, ::NonlinearEquality, w, mu, r) = w * sum(abs, r)
term_merit(::L1, ::NonlinearInequality, w, mu, r) = w * sum(x -> max(x, 0.0), r)
function term_merit(
        ::Union{AugmentedLagrangian, LancelotLagrangian}, ::NonlinearEquality, w, mu, r)
    return dot(mu, r) + w / 2 * dot(r, r)
end
function term_merit(::AugmentedLagrangian, ::NonlinearInequality, w, mu, r)
    z = max.(r, -mu ./ w)
    return dot(mu, z) + w / 2 * dot(z, z)
end
function term_merit(::LancelotLagrangian, ::NonlinearInequality, w, mu, r)
    chi = max.(r, 0.0)
    return dot(mu, chi) + w / 2 * dot(chi, chi)
end

"""
Penalty cost of the priced terms, in their variables `vars[i]` from `penalty_vars!` and
their scaled models `model(i)`.
"""
function penalty!(p::Pricing, state::PricingState, terms, vars, model)
    # accumulated in place: `cost += …` would copy it for every term
    cost = zero(QuadExpr)
    for (i, t) in enumerate(terms)
        ispriced(t.set) && add_to_expression!(cost,
            term_cost!(p, t.set, state.weight, state.mu[i], vars[i], () -> model(i)))
    end
    return cost
end

"""Merit of a normalized objective and scaled residuals."""
function merit(p::Pricing, state::PricingState, terms, objective, scaled)
    total = 0.0
    for (i, t) in enumerate(terms)
        ispriced(t.set) &&
            (total += term_merit(p, t.set, state.weight, state.mu[i], scaled[i]))
    end
    return objective + total
end

after_accept!(::L1, state, terms, e, step) = Outcome(false, true)
info(::Pricing, state) = Dict{Symbol, Float64}()

# ---- multipliers ----
bump!(::NonlinearEquality, mu, r, w) = (mu .+= w .* r)
bump!(::NonlinearInequality, mu, r, w) = (mu .= max.(mu .+ w .* r, 0.0))

function update_multipliers!(state::PricingState, terms, e::Evaluation)
    for (i, t) in enumerate(terms)
        ispriced(t.set) && bump!(t.set, state.mu[i], e.scaled[i], state.weight)
    end
end

"""
Largest multiplier update divided by the weight: zero at a feasible, complementary point.
"""
function multiplier_residual(state::PricingState, terms, e::Evaluation)
    worst = 0.0
    for (i, t) in enumerate(terms)
        ispriced(t.set) || continue
        sizes = update_size(t.set, state.mu[i], e.scaled[i], state.weight)
        worst = max(worst, maximum(sizes; init = 0.0))
    end
    return worst
end
update_size(::NonlinearEquality, mu, r, w) = abs.(r)
update_size(::NonlinearInequality, mu, r, w) = abs.(max.(r, -mu ./ w))

function largest_multiplier(state::PricingState)
    return maximum((maximum(abs, m; init = 0.0) for m in state.mu); init = 0.0)
end

function info(p::AugmentedLagrangian, state)
    return Dict{Symbol, Float64}(Symbol("max|mu|") => largest_multiplier(state),
        info(p.update, state.rule)...)
end
function info(::LancelotLagrangian, state)
    return Dict{Symbol, Float64}(Symbol("max|mu|") => largest_multiplier(state), :eta =>
        state.eta)
end

function after_accept!(p::AugmentedLagrangian, state, terms, e, step)
    # before the update
    settled = multiplier_residual(state, terms, e) <= step.feasibility_tol
    return Outcome(p.update(state, terms, e, step), settled)
end

chi(::NonlinearEquality, r) = r
chi(::NonlinearInequality, r) = max.(r, 0.0)

function after_accept!(p::LancelotLagrangian, state, terms, e, step)
    step.predicted <= state.eta || return Outcome(false, false)
    chis = [chi(t.set, e.scaled[i]) for (i, t) in enumerate(terms) if ispriced(t.set)]
    flat = reduce(vcat, chis; init = Float64[])
    violation = maximum(abs, flat; init = 0.0)
    violation <= step.feasibility_tol &&
        step.predicted <= p.predicted_tol &&
        return Outcome(false, true)
    if norm(flat) <= state.nu
        k = 0
        for (i, t) in enumerate(terms)
            ispriced(t.set) || continue
            c = chis[k += 1]
            lo = t.set isa NonlinearEquality ? -p.multiplier_max : 0.0
            state.mu[i] .= clamp.(state.mu[i] .+ state.weight .* c, lo, p.multiplier_max)
        end
        state.eta *= p.gamma
        state.nu *= p.gamma
    else
        state.weight = min(p.penalty_beta * state.weight, p.penalty_max)
    end
    return Outcome(true, false)
end
