assign!(point, v::VariableRef, x::Real) = (point[index(v).value] = x; point)
function assign!(point, vs::AbstractArray{VariableRef}, xs::AbstractArray)
    size(vs) == size(xs) || throw(ArgumentError("initial value has size $(size(xs)), variable has size $(size(vs))"))
    for (v, x) in zip(vs, xs)
        assign!(point, v, x)
    end
    return point
end
assign!(point, vs::AbstractArray{VariableRef}, x::Real) = (foreach(v -> assign!(point, v, x), vs); point)

"""Scale `S` of every variable of `model` (`x = x̄ + S δz`): from `scales` (`var => s` or
`vars => s` or `vars => array`), else 1. Indexed by `index(v).value`."""
function variable_scales(model::Model, scales=Dict())
    s = ones(num_variables(model))
    for (k, x) in scales
        assign!(s, k, x)
    end
    all(x -> isfinite(x) && x > 0, s) || throw(ArgumentError("scales must be positive and finite"))
    return s
end

"""Value of every variable of `model`: from `initial` (`var => x` or `vars => array`), else
`start_value`, else 0. Indexed by `index(v).value`."""
function initial_point(model::Model, initial=Dict())
    point = zeros(num_variables(model))
    for v in all_variables(model)
        s = start_value(v)
        s === nothing || (point[index(v).value] = s)
    end
    for (k, x) in initial
        assign!(point, k, x)
    end
    return point
end

"""The original problem at `point`; residual vectors are aligned with the terms. The terms are evaluated on
`threads` threads: every constraint needs its own set (workspace), as `@constraint(model, x in NonlinearEquality(…))` makes."""
struct Evaluation
    point::Vector{Float64}
    objective::Float64               # convex objective of the model
    normalized_objective::Float64
    scaled::Vector{Vector{Float64}}  # scaled residual of each term
    max_violation::Float64           # over all nonlinear terms
    hard_violation::Float64          # over the unpriced ones
    exact_violation::Float64         # over the convex constraints
end

is_feasible(e::Evaluation, tol) = e.max_violation <= tol && e.exact_violation <= tol
hard_satisfied(e::Evaluation, tol) = e.exact_violation <= tol && e.hard_violation <= tol
is_finite(e::Evaluation) = isfinite(e.objective) && isfinite(e.exact_violation) &&
                           all(r -> all(isfinite, r), e.scaled)

function evaluate(model::Model, terms, point::Vector{Float64}, objective_scale=1.0; threads=Threads.nthreads())
    objective = value(v -> point[index(v).value], objective_function(model))
    scaled = Vector{Vector{Float64}}(undef, length(terms))
    parallel_for(length(terms), threads) do i                # each term owns its workspace
        scaled[i] = evaluate_term!(terms[i], point) ./ terms[i].set.residual.scale
    end
    viol(t, r) = maximum(violation(t.set, r); init=0.0)
    all_v = maximum((viol(t, r) for (t, r) in zip(terms, scaled)); init=0.0)
    hard_v = maximum((viol(t, r) for (t, r) in zip(terms, scaled) if !ispriced(t.set)); init=0.0)
    report = primal_feasibility_report(model, Dict(v => point[index(v).value] for v in all_variables(model)); atol=0.0)
    exact = maximum(values(report); init=0.0)
    return Evaluation(point, objective, objective / objective_scale, scaled, all_v, hard_v, exact)
end

function evaluate_term!(t::Term, point)
    res = t.set.residual
    gather!(res.xe, t, point)
    return evaluate!(res, res.xe)
end
