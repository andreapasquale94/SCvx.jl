"""
The original problem at `point`; residual vectors are aligned with the terms. The terms are
evaluated on `threads` threads: every constraint needs its own set (workspace), as
`@constraint(model, x in NonlinearEquality(…))` makes.
"""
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
function is_finite(e::Evaluation)
    return isfinite(e.objective) &&
           isfinite(e.exact_violation) &&
           all(r -> all(isfinite, r), e.scaled)
end

function evaluate(model::Model, terms, point::Vector{Float64},
        objective_scale = 1.0; threads = Threads.nthreads())
    objective = value(v -> point[index(v).value], objective_function(model))
    scaled = Vector{Vector{Float64}}(undef, length(terms))
    parallel_for(length(terms), threads) do i                # each term owns its workspace
        return scaled[i] = evaluate_term!(terms[i], point) ./ terms[i].set.residual.scale
    end
    viol(t, r) = maximum(violation(t.set, r); init = 0.0)
    all_v = maximum((viol(t, r) for (t, r) in zip(terms, scaled)); init = 0.0)
    hard_v = maximum((viol(t, r) for (t, r) in zip(terms, scaled) if !ispriced(t.set));
        init = 0.0)
    report = primal_feasibility_report(
        model, Dict(v => point[index(v).value] for v in all_variables(model)); atol = 0.0)
    exact = maximum(values(report); init = 0.0)
    return Evaluation(
        point, objective, objective / objective_scale, scaled, all_v, hard_v, exact)
end

function evaluate_term!(t::Term, point)
    res = t.set.residual
    gather!(res.xe, t, point)
    return evaluate!(res, res.xe)
end
