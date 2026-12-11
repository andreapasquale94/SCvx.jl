const OPTIMAL = (
    MOI.OPTIMAL, MOI.ALMOST_OPTIMAL, MOI.LOCALLY_SOLVED, MOI.ALMOST_LOCALLY_SOLVED)
const INFEASIBLE = (MOI.INFEASIBLE, MOI.ALMOST_INFEASIBLE,
    MOI.INFEASIBLE_OR_UNBOUNDED, MOI.LOCALLY_INFEASIBLE)
# A stationary point has a step well inside the region: a step using more than
# this fraction of the radius means that the region is binding.
const INTERIOR_FRACTION = 0.5

"""
    Solver(pricing; judge = RatioTest(), stopping = KKT(), logger = Logger(),
           config = SolverConfig())

Trust-region successive convexification with a merit function: each trial solves the convex
subproblem at the accepted point and compares the actual merit decrease with the one the
local models predict. [`SCvxL1`](@ref), [`SCvxStar`](@ref), [`SCvxAL`](@ref) and
[`SCvxLancelot`](@ref) build the usual setups.
"""
struct Solver{P <: Pricing, J <: Judge, S <: Stopping, L <: AbstractLogger}
    pricing::P
    judge::J
    stopping::S
    logger::L
    config::SolverConfig
end
function Solver(pricing; judge = RatioTest(), stopping = KKT(),
        logger = Logger(), config = SolverConfig())
    return Solver(pricing, judge, stopping, logger, config)
end

"""
    solve(solver, model; trust, optimizer, initial = Dict(), scales = Dict(),
          attributes = (), objective_scale = 1.0, threads = Threads.nthreads(),
          callback = nothing)

Solve `model` (minimization, convex apart from its `NonlinearEquality`/`NonlinearInequality`
constraints), which is not modified. `trust` is a [`TrustRegion`](@ref) or `nothing`;
`initial` maps variables (or arrays of them) to starting values; `scales` maps them to the
positive diagonal scale `S` (a scalar or an array, 1 if unlisted) of `x = x̄ + S δz`: the
subproblems are solved in the steps `δz`, which the trust region bounds, so choose `S` with
`δz` of order one; `threads` is the number of threads (at most `Threads.nthreads()`, start
Julia with `-t`) used to evaluate and linearize the nonlinear terms in parallel;
`objective_scale` must be finite and strictly positive.
`callback(record)` returning `false` cancels. Returns a [`Result`](@ref).
"""
function solve(solver::Solver, model::Model; trust::Union{TrustRegion, Nothing},
        optimizer, initial = Dict(), scales = Dict(), attributes = (),
        objective_scale = 1.0, threads = Threads.nthreads(), callback = nothing)
    objective_sense(model) == MOI.MAX_SENSE &&
        throw(ArgumentError("SCvx requires a minimization or feasibility model"))
    objective_scale = Float64(objective_scale)
    (isfinite(objective_scale) && objective_scale > 0) ||
        throw(ArgumentError("objective_scale must be finite and strictly positive"))

    cfg, pricing, logger = solver.config, solver.pricing, solver.logger
    terms = nonlinear_terms(model)
    S = variable_scales(model, scales)
    threads >= 1 || throw(ArgumentError("threads must be at least 1, got $threads"))
    evaluation =
    # at the reference x̄
    evaluate(model, terms, initial_point(model, initial), objective_scale; threads)
    is_finite(evaluation) ||
        throw(ArgumentError("initial: the original problem is not finite at the " *
                            "initial point"))
    state = start(pricing, terms, evaluation)
    sub = Subproblem(model, terms, evaluation.point, pricing, state, trust,
        optimizer; scale = S, objective_scale, attributes, threads)
    log_start(logger, solver, model, terms, trust, state, optimizer, threads)

    radius = cfg.radius_initial
    history = IterationRecord[]
    failures = 0                       # consecutive failed trials
    status = MAX_ITERATIONS
    for iteration in 1:(cfg.max_iterations)
        timings = Dict{Symbol, Float64}()
        solve_seconds = @elapsed termination = solve_convex!(sub, radius)
        timings[:convex] = solve_seconds
        used_weight = state.weight

        failure, message, point = nothing, "", nothing
        if termination in OPTIMAL && has_values(sub.model)
            point = candidate(sub)
        else
            failure = termination in INFEASIBLE ? SUBPROBLEM_INFEASIBLE : BACKEND_FAILURE
            message = "solver status $termination"
        end

        cand = nothing
        timings[:evaluate] = @elapsed if failure === nothing
            try
                cand = evaluate(model, terms, point, objective_scale; threads)
                is_finite(cand) || ((failure, message) = (
                    EVALUATION_FAILURE, "evaluation is not finite at the candidate"))
            catch err
                err isa InterruptException && rethrow()
                failure, message = EVALUATION_FAILURE,
                "evaluation failed at the candidate: $(sprint(showerror, err))"
            end
        end

        stop = nothing
        updated = nothing
        fields = (;)
        if failure !== nothing
            failures += 1
            next_radius = radius * cfg.radius_shrink
            (failures >= cfg.max_retries || next_radius < cfg.radius_min) &&
                (stop = failure)
            trial = FAILED
        else
            failures = 0
            reference_merit = merit(
                pricing, state, terms, evaluation.normalized_objective, evaluation.scaled)
            candidate_merit = merit(
                pricing, state, terms, cand.normalized_objective, cand.scaled)
            local_reference = merit(pricing, state, terms,
                local_values(model, terms, evaluation.point, objective_scale; threads)...)
            local_candidate = merit(pricing, state, terms,
                local_values(model, terms, point, objective_scale; threads)...)
            actual = reference_merit - candidate_merit
            predicted = local_reference - local_candidate
            scale = max(1.0, abs(reference_merit))
            d = decide(solver.judge, cfg, actual, predicted, scale,
                hard_satisfied(evaluation, cfg.feasibility_tol), radius)
            next_radius, message = d.next_radius, d.reason
            fields = (candidate = cand, ratio = d.ratio, actual_decrease = actual,
                predicted_decrease = predicted, reference_merit,
                candidate_merit, local_reference_merit = local_reference,
                local_candidate_merit = local_candidate)
            trial = d.accepted ? ACCEPTED : REJECTED
            if d.accepted
                tol = cfg.optimality_tol * scale
                stationary = abs(predicted) <= tol &&
                             abs(actual) <= tol &&
                             radius > cfg.radius_min &&
                             !(trust !== nothing &&
                               step_norm(trust, sub.scale .* scaled_step(sub)) >
                               INTERIOR_FRACTION * radius)
                outcome = after_accept!(pricing,
                    state,
                    terms,
                    cand,
                    Step(actual, reference_merit, stationary,
                        cfg.feasibility_tol, predicted))
                updated = outcome.updated
                evaluation = cand
                # relinearize at the new reference
                timings[:update] = @elapsed update!(sub, evaluation.point, state)
                feasible = is_feasible(cand, cfg.feasibility_tol)
                stop = decide(solver.stopping,
                    Progress(stationary, feasible, updated, outcome.settled))
            elseif next_radius < cfg.radius_min
                stop = TRUST_EXHAUSTED
            end
        end

        record = IterationRecord(;
            iteration, trial, radius, next_radius, penalty = used_weight,
            next_penalty = state.weight, message, updated, solver_status = termination,
            solve_seconds, timings, info = info(pricing, state), fields...)
        push!(history, record)
        log_iteration(logger, record)
        radius = next_radius
        if callback !== nothing && callback(record) === false
            status = CANCELLED
            break
        end
        if stop !== nothing
            status = stop
            break
        end
    end

    multipliers = Dict{ConstraintRef, Vector{Float64}}(t.ref => copy(state.mu[i])
    for (i, t) in enumerate(terms) if ispriced(t.set))
    result = Result(status, evaluation, is_feasible(evaluation, cfg.feasibility_tol),
        history, radius, state.weight, multipliers)
    log_finish(logger, result, terms)
    return result
end
