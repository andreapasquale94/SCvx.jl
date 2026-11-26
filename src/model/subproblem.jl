"""
The convex subproblem around a reference point `x̄`, in the scaled steps `δz`
(`x = x̄ + S δz`, `S` diagonal): the user's model rewritten in `δz`, every nonlinear
constraint replaced by its linearization (priced by the pricing, or imposed if `Exact`),
plus the trust region on the variable `rho`, whose value is the radius.
"""
struct Subproblem
    model::Model                  # the user's model in the steps
    work::Vector{VariableRef}     # work[i] is the step δz of the variable with index i
    rho::VariableRef
    reference::Vector{Float64}    # x̄
    scale::Vector{Float64}        # S
end

# An expression in the variables x of the user's model, in the steps: `step` is its linear
# part `A S δz` and `substitute` all of it, `A (x̄ + S δz) + b`.
# `σ = (; reference, scale, dz)`.
function step(e::AffExpr, σ)
    out = AffExpr(0.0)
    for (v, c) in e.terms
        k = index(v).value
        add_to_expression!(out, c * σ.scale[k], σ.dz[k])
    end
    return out
end
step(v::VariableRef, σ) = step(AffExpr(0.0, v => 1.0), σ)
function substitute(e::AffExpr, σ)
    return add_to_expression!(step(e, σ), value(v -> σ.reference[index(v).value], e))
end
substitute(v::VariableRef, σ) = substitute(AffExpr(0.0, v => 1.0), σ)
function substitute(e::QuadExpr, σ)
    out = QuadExpr(substitute(e.aff, σ))
    for (p, c) in e.terms
        add_to_expression!(out, c * substitute(p.a, σ), substitute(p.b, σ))
    end
    return out
end
step(f::AbstractVector, σ) = [step(e, σ) for e in f]
substitute(f::AbstractVector, σ) = [substitute(e, σ) for e in f]

"""
Add the convex constraint `func in set` of the user's model to `work`, in the steps. A bound
stays a bound.
"""
add_convex!(work, func, set, σ) = @constraint(work, substitute(func, σ) in set)
function add_convex!(work, v::VariableRef,
        set::Union{MOI.GreaterThan, MOI.LessThan, MOI.EqualTo, MOI.Interval}, σ)
    k = index(v).value
    return @constraint(work, σ.dz[k] in shift(set, x -> (x - σ.reference[k]) / σ.scale[k]))
end
shift(s::MOI.GreaterThan, f) = MOI.GreaterThan(f(s.lower))
shift(s::MOI.LessThan, f) = MOI.LessThan(f(s.upper))
shift(s::MOI.EqualTo, f) = MOI.EqualTo(f(s.value))
shift(s::MOI.Interval, f) = MOI.Interval(f(s.lower), f(s.upper))

"""
Scaled first-order model `(r + J d) ./ scale` as affine expressions of the step `d` of the
arguments, skipping zero Jacobian entries.
"""
function first_order_model(res::Residual, d)
    A = res.J ./ res.scale
    return map(1:(res.m)) do i
        e = AffExpr(res.r[i] / res.scale[i])
        for j in axes(A, 2)
            iszero(A[i, j]) || add_to_expression!(e, A[i, j], d[j])
        end
        return e
    end
end

impose!(m, ::NonlinearEquality, e) = @constraint(m, e .== 0)
impose!(m, ::NonlinearInequality, e) = @constraint(m, e .<= 0)

function Subproblem(model::Model, terms, reference::Vector{Float64}, pricing::Pricing,
        state::PricingState, trust::Union{TrustRegion, Nothing},
        optimizer; scale = ones(length(reference)), objective_scale = 1.0,
        attributes = (), threads = Threads.nthreads())
    work = Model(optimizer)
    # a backend without `Silent` just stays verbose
    try
        set_silent(work)
    catch err
        err isa MOI.UnsupportedAttribute || rethrow()
    end
    for (k, v) in attributes
        set_attribute(work, k, v)
    end
    dz = @variable(work, [1:num_variables(model)])
    σ = (; reference, scale, dz)
    for (F, S) in list_of_constraint_types(model)
        S <: NonlinearSet && continue
        for c in all_constraints(model, F, S)
            o = constraint_object(c)
            add_convex!(work, o.func, o.set, σ)
        end
    end

    # the expensive part: one propagation + Jacobian per term
    parallel_for(length(terms), threads) do i
        res = terms[i].set.residual
        return linearize!(res, gather!(res.xe, terms[i], reference))
    end
    models = Vector{Vector{AffExpr}}(undef, length(terms))
    for (i, t) in enumerate(terms)
        models[i] = first_order_model(t.set.residual, step(t.func, σ))
        ispriced(t.set) || impose!(work, t.set, models[i])
    end

    rho = @variable(work)
    fix(rho, 1.0)
    trust === nothing || add_region!(work, trust, dz, rho, scale)
    cost = penalty!(pricing, state, work, terms, models)
    @objective(work, Min, substitute(objective_function(model), σ) / objective_scale+cost)
    return Subproblem(work, dz, rho, reference, scale)
end

"""Solve the subproblem within `radius`; the termination status of the backend."""
function solve_convex!(s::Subproblem, radius)
    fix(s.rho, radius; force = true)
    optimize!(s.model)
    return termination_status(s.model)
end

"""Scaled step `δz` (indexed by variable index) of the last solve."""
scaled_step(s::Subproblem) = value.(s.work)

"""Point (over the original variables) of the last solve: `x̄ + S δz`."""
candidate(s::Subproblem) = s.reference .+ s.scale .* scaled_step(s)

"""Normalized objective and scaled residuals of the local models at `point`."""
function local_values(
        model::Model, terms, point, objective_scale; threads = Threads.nthreads())
    objective = value(v -> point[index(v).value], objective_function(model)) /
                objective_scale
    scaled = Vector{Vector{Float64}}(undef, length(terms))
    parallel_for(length(terms), threads) do i
        res = terms[i].set.residual
        return scaled[i] = copy(model!(res, gather!(res.xe, terms[i], point)))
    end
    return objective, scaled
end
