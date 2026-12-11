"""
The convex subproblem around a reference point `x̄`, in the scaled steps `δz`
(`x = x̄ + S δz`, `S` diagonal): the user's model rewritten in `δz`, every nonlinear
constraint replaced by its linearization (priced by the pricing, or imposed if `Exact`),
plus the trust region on the variable `rho`, whose value is the radius.

It is built once and moved to a new reference by [`update!`](@ref): only constants,
linearization coefficients and the objective change.
"""
struct Subproblem{P <: Pricing, T}
    model::Model                  # the user's model in the steps
    work::Vector{VariableRef}     # work[i] is the step δz of the variable with index i
    rho::VariableRef
    reference::Vector{Float64}    # x̄
    scale::Vector{Float64}        # S
    user::Model
    terms::T
    pricing::P
    objective_scale::Float64
    threads::Int
    convex::Vector{Any}           # (constraint in `model`, its object in `user`)
    links::Vector{Any}            # the scaled model of each term, see `Link`
    vars::Vector{Any}             # penalty variables of each term (nothing if unpriced)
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
Move the convex constraint `c` (`func in set` of the user's model, in `work`) to the
reference of `σ`: a bound, an affine or a vector-affine function changes only its constant;
anything else is replaced. Returns the constraint.
"""
function rebase!(work, c, func, set, σ)
    delete(work, c)
    return add_convex!(work, func, set, σ)
end
const Bound = Union{MOI.GreaterThan, MOI.LessThan, MOI.EqualTo, MOI.Interval}
function rebase!(work, c, v::VariableRef, set::Bound, σ)
    k = index(v).value
    MOI.set(work, MOI.ConstraintSet(), c,
        shift(set, x -> (x - σ.reference[k]) / σ.scale[k]))
    return c
end
function rebase!(work, c, f::AffExpr, set::Bound, σ)
    # `@constraint` moves the constant f(x̄) of the substituted function into the set
    x0 = value(v -> σ.reference[index(v).value], f)
    MOI.set(work, MOI.ConstraintSet(), c, shift(set, x -> x - x0))
    return c
end
function rebase!(work, c, f::AbstractVector{<:Union{AffExpr, VariableRef}},
        set::MOI.AbstractVectorSet, σ)
    x0 = [value(v -> σ.reference[index(v).value], e) for e in f]
    MOI.modify(backend(work), index(c), MOI.VectorConstantChange(x0))
    return c
end

"""
Where the scaled first-order model `e = (r + G δz[vars]) ./ scale` of a term enters the
subproblem, with `G = J D`: the arguments of the term move by `d = D δz[vars]`, which does
not change with the reference. `rows` are the constraints containing `sign * e`.
"""
struct Link
    d::Vector{AffExpr}
    vars::Vector{VariableRef}
    D::Matrix{Float64}
    # (constraints, sign, then the constraint and the variable of every entry of G)
    rows::Vector{Any}
end

function Link(d::Vector{AffExpr}, m::Integer, rows)
    vars = unique(v for e in d for v in keys(e.terms))
    D = [coefficient(e, v) for e in d, v in vars]
    p = length(vars)
    flat = [(cons, sign, [cons[i] for k in 1:p for i in 1:m],
                [vars[k] for k in 1:p for i in 1:m]) for (cons, sign) in rows]
    return Link(d, vars, D, flat)
end

"""Write the last linearization of `res` into the rows of the link."""
function relink!(l::Link, res::Residual)
    G = (res.J ./ res.scale) * l.D
    c = res.r ./ res.scale
    for (cons, sign, flat_cons, flat_vars) in l.rows
        # `sign * e` in a row: the constant of `e` moves to the right-hand side
        isempty(l.vars) || set_normalized_coefficient(flat_cons, flat_vars, vec(sign .* G))
        set_normalized_rhs(cons, -sign .* c)
    end
    return l
end

"""The scaled first-order model of `res` (last linearization), in the steps `d` of its
arguments."""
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

impose!(m, ::NonlinearEquality, e) = (nothing, [(@constraint(m, e .== 0), 1.0)])
impose!(m, ::NonlinearInequality, e) = (nothing, [(@constraint(m, e .<= 0), 1.0)])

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
    reference = copy(reference)
    σ = (; reference, scale, dz)
    convex = Any[]
    for (F, S) in list_of_constraint_types(model)
        S <: NonlinearSet && continue
        for c in all_constraints(model, F, S)
            o = constraint_object(c)
            push!(convex, (add_convex!(work, o.func, o.set, σ), o))
        end
    end

    links, vars = Any[], Any[]
    for t in terms
        # placeholders: `relink!` writes the linearization into the rows
        e = [AffExpr(0.0) for _ in 1:(t.set.residual.m)]
        v, rows = ispriced(t.set) ? penalty_vars!(work, pricing, t.set, e) :
                  impose!(work, t.set, e)
        push!(vars, v)
        push!(links, Link(step(t.func, σ), t.set.residual.m, rows))
    end

    rho = @variable(work)
    fix(rho, 1.0)
    trust === nothing || add_region!(work, trust, dz, rho, scale)
    sub = Subproblem(work, dz, rho, reference, scale, model, terms, pricing,
        Float64(objective_scale), threads, convex, links, vars)
    relinearize!(sub, state)
    return sub
end

"""Move the subproblem to the reference `x̄` with the pricing `state`."""
function update!(s::Subproblem, reference, state::PricingState)
    copyto!(s.reference, reference)
    σ = (; s.reference, s.scale, dz = s.work)
    for (i, (c, o)) in enumerate(s.convex)
        s.convex[i] = (rebase!(s.model, c, o.func, o.set, σ), o)
    end
    relinearize!(s, state)
    return s
end

function relinearize!(s::Subproblem, state::PricingState)
    # the expensive part: one propagation + Jacobian per term
    parallel_for(length(s.terms), s.threads) do i
        res = s.terms[i].set.residual
        return linearize!(res, gather!(res.xe, s.terms[i], s.reference))
    end
    for (l, t) in zip(s.links, s.terms)
        relink!(l, t.set.residual)
    end
    σ = (; s.reference, s.scale, dz = s.work)
    model(i) = first_order_model(s.terms[i].set.residual, s.links[i].d)
    cost = penalty!(s.pricing, state, s.terms, s.vars, model)
    @objective(s.model, Min,
        substitute(objective_function(s.user), σ) / s.objective_scale + cost)
    return s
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
