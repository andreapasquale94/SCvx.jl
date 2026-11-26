# Precompilation routines. The library has no solver of its own, so `solve` is not run: the
# workload exercises everything around it (terms, evaluation, trust regions, pricings,
# subproblem, judge, stopping, logger). The subproblem takes a mock MOI optimizer, which is
# only attached at `optimize!`.
PrecompileTools.@setup_workload begin
    mock() = MOI.Utilities.MockOptimizer(MOI.Utilities.Model{Float64}())

    PrecompileTools.@compile_workload begin
        model = Model()
        @variable(model, z[1:2])
        @objective(model, Min, (z[1] - 2)^2+z[2]^2)
        @constraint(model, z[2] <= 0.4)
        @constraint(model, z in NonlinearEquality(x -> [x' * x - 1], 2, 1; scale = 2.0))
        @constraint(model,
            z in
            NonlinearInequality((r, x) -> (r[1] = x[1] - x[2]; r), 2, 1; inplace = true),)
        @constraint(model,
            z in NonlinearInequality(x -> [x[1] * x[2]], 2, 1; relax = false))

        terms = nonlinear_terms(model)
        point = initial_point(model, Dict(z => [0.5, 0.3]))
        evaluation = evaluate(model, terms, point)
        is_finite(evaluation)
        is_feasible(evaluation, 1e-6)
        hard_satisfied(evaluation, 1e-6)

        solver = SCvxL1(; logger = Logger(IOBuffer(); level = FULL))
        config = solver.config
        step = Step(0.1, 1.0, true, config.feasibility_tol, 0.1)
        decide(RatioTest(), config, 0.1, 0.2, 1.0, true, 1.0)
        for progress in (
            Progress(true, true, false, true), Progress(true, false, true, false))
            decide(KKT(), progress)
            decide(FeasibleStationary(), progress)
            decide(Settled(), progress)
        end

        for pricing in (L1(), AugmentedLagrangian(DeltaUpdate()),
            AugmentedLagrangian(StationaryUpdate()), LancelotLagrangian())
            state = start(pricing, terms, evaluation)
            for norm in (Inf, 2, 1)
                trust = TrustRegion(z => 1.0; norm)
                sub = Subproblem(model, terms, point, pricing, state, trust, mock)
                step_norm(trust, point)
            end
            sub = Subproblem(model, terms, point, pricing, state, nothing, mock)
            objective, scaled = local_values(model, terms, point, 1.0)
            merit(pricing, state, terms, objective, scaled)
            after_accept!(pricing, state, terms, evaluation, step)
            info(pricing, state)
        end

        # the log and the result of a solve
        logger = solver.logger
        state = start(solver.pricing, terms, evaluation)
        record = IterationRecord(;
            iteration = 1, trial = ACCEPTED, radius = 1.0, next_radius = 2.0,
            candidate = evaluation, info = info(solver.pricing, state))
        result = Result(CONVERGED, evaluation, true, [record], 1.0,
            10.0, Dict{ConstraintRef, Vector{Float64}}())
        log_start(logger, solver, model, terms, TrustRegion(z => 1.0), state, "mock", 1)
        log_iteration(logger, record)
        log_finish(logger, result, terms)
        converged(result)
        value(result, z)

        SCvxStar()
        SCvxAL()
        SCvxLancelot()
    end
end
