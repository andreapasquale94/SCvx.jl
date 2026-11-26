using JuMP, SCvx, Test, Clarabel
using SCvx: L1, AugmentedLagrangian, LancelotLagrangian, DeltaUpdate, Subproblem,
            nonlinear_terms, start, merit, solve_convex!, candidate, local_values,
            initial_point, evaluate

function problem()
    m = Model()
    @variable(m, z[1:2])
    @objective(m, Min, (z[1] - 2)^2+z[2]^2)
    @constraint(m, z in NonlinearEquality(x -> [x' * x - 1], 2, 1))
    @constraint(m, z in NonlinearInequality(x -> [x[2] - 0.1x[1]^2], 2, 1; scale = 2.0))
    return m, z
end

@testset "local models match the original at the reference, first order elsewhere" begin
    m, z = problem()
    terms = nonlinear_terms(m)
    ref = initial_point(m, Dict(z => [0.5, 2.0]))
    p = L1()
    s = start(p, terms, evaluate(m, terms, ref))
    Subproblem(m, terms, ref, p, s, nothing, Clarabel.Optimizer)
    f0, scaled = local_values(m, terms, ref, 1.0)
    e = evaluate(m, terms, ref)
    @test scaled ≈ e.scaled && f0 ≈ e.objective
    _, moved = local_values(m, terms, ref .+ [0.1, -0.2], 1.0)
    @test moved[1] ≈ [3.25 + 1.0 * 0.1 + 4.0 * -0.2]             # r + J d, J = 2x = [1, 4]
end

@testset "the user's model is untouched" begin
    m, z = problem()
    terms = nonlinear_terms(m)
    ref = initial_point(m, Dict(z => [0.5, 2.0]))
    p = L1()
    s = start(p, terms, evaluate(m, terms, ref))
    n = (num_variables(m), num_constraints(m; count_variable_in_set_constraints = true))
    Subproblem(m, terms, ref, p, s, TrustRegion(z => 1.0), Clarabel.Optimizer)
    @test (
        num_variables(m), num_constraints(m; count_variable_in_set_constraints = true)) == n
end

@testset "the subproblem optimum is the local merit ($(nameof(typeof(p))))" for p in (
    L1(5.0), AugmentedLagrangian(DeltaUpdate(), 3.0),
    LancelotLagrangian(; penalty_initial = 3.0))
    m, z = problem()
    terms = nonlinear_terms(m)
    ref = initial_point(m, Dict(z => [0.5, 2.0]))
    s = start(p, terms, evaluate(m, terms, ref))
    if !(p isa L1)
        s.mu[1] .= [0.7]
        s.mu[2] .= [0.4]
    end
    sub = Subproblem(m, terms, ref, p, s, TrustRegion(z => 1.0), Clarabel.Optimizer)
    @test solve_convex!(sub, 0.5) == MOI.OPTIMAL
    cand = candidate(sub)
    f0, scaled = local_values(m, terms, cand, 1.0)
    @test isapprox(objective_value(sub.model), merit(p, s, terms, f0, scaled); atol = 1e-5)
    @test maximum(abs.(cand .- ref)) ≤ 0.5 + 1e-6                 # trust region respected
end

@testset "Exact terms are imposed, not priced" begin
    m, z = problem()
    terms = nonlinear_terms(m)
    exact = Model()
    @variable(exact, y[1:2])
    @objective(exact, Min, y[1]+y[2])
    @constraint(exact, y in NonlinearInequality(x -> [x' * x - 1], 2, 1; relax = false))
    t2 = nonlinear_terms(exact)
    ref = initial_point(exact, Dict(y => [0.0, 0.0]))
    p = L1()
    s = start(p, t2, evaluate(exact, t2, ref))
    sub = Subproblem(exact, t2, ref, p, s, TrustRegion(y => 10.0), Clarabel.Optimizer)
    solve_convex!(sub, 1.0)

    # the linearization at 0 is the constant -1 ≤ 0: the box corner
    @test isapprox(candidate(sub), [-10.0, -10.0]; atol = 1e-5)
end

@testset "the subproblem is solved in the scaled steps" begin
    m = Model()
    @variable(m, 0 <= x[1:2] <= 10)
    @objective(m, Min, (x[1] - 30)^2-x[2])
    @constraint(m, x[1] + x[2] <= 18)
    @constraint(m, x in NonlinearEquality(v -> [v[1] - v[2]^2 / 10], 2, 1))
    terms = nonlinear_terms(m)
    ref = initial_point(m, Dict(x => [4.0, 6.0]))
    p = L1()
    s = start(p, terms, evaluate(m, terms, ref))
    sub = Subproblem(
        m, terms, ref, p, s, TrustRegion(x => 1.0), Clarabel.Optimizer; scale = [10.0, 2.0])
    # the bounds stay bounds
    @test num_constraints(sub.model, VariableRef, MOI.GreaterThan{Float64}) == 2
    # (0 - 4) / 10, (10 - 4) / 10
    @test lower_bound(sub.work[1]) ≈ -0.4 && upper_bound(sub.work[1]) ≈ 0.6
    @test solve_convex!(sub, 0.25) == MOI.OPTIMAL
    dz = value.(sub.work)
    # the region bounds x - x̄, not δz
    @test maximum(abs, [10.0, 2.0] .* dz) ≤ 0.25 + 1e-6
    @test candidate(sub) ≈ ref .+ [10.0, 2.0] .* dz
    f0, scaled = local_values(m, terms, candidate(sub), 1.0)
    @test isapprox(objective_value(sub.model), merit(p, s, terms, f0, scaled); atol = 1e-5)
end
