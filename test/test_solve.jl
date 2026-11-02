using JuMP, SCvx, Test, Clarabel

# minimize |x - (2, 0)|^2 on the unit circle with x₂ ≤ 0.4, in x = [2, 1] .* z; solution x = (1, 0)
function circle_model(; with_circle = true)
    m = Model()
    @variable(m, z[1:2])
    x = [2.0, 1.0] .* z
    @objective(m, Min, (x[1] - 2)^2 + x[2]^2)
    @constraint(m, x[2] <= 0.4)
    with_circle && @constraint(m, circle, x in NonlinearEquality(v -> [v' * v - 1], 2, 1))
    return m, z, x
end
solve_circle(solver; kw...) = begin
    m, z, x = circle_model()
    res = solve(solver, m; trust = TrustRegion(z => 1.0), optimizer = Clarabel.Optimizer,
                initial = Dict(z => [0.5, 0.3]), kw...)
    return res, m, z, x
end

@testset "$name converges on the unit circle" for (name, solver) in (
        "SCvxL1" => SCvxL1(logger = Logger(devnull; level = SILENT)),
        "SCvxStar" => SCvxStar(logger = Logger(devnull; level = SILENT), max_iterations = 100),
        "SCvxAL" => SCvxAL(logger = Logger(devnull; level = SILENT), max_iterations = 100),
        "SCvxLancelot" => SCvxLancelot(logger = Logger(devnull; level = SILENT), max_iterations = 100))
    res, m, z, x = solve_circle(solver)
    @test converged(res)
    @test value(res, x) ≈ [1.0, 0.0] atol = 1e-3   # the merit is flat to second order along the circle
    @test res.feasible
    name == "SCvxL1" || @test !isempty(res.multipliers)
end

@testset "scales: the circle in physical variables with S = [2, 1] follows the hand-scaled iterates" begin
    quiet = Logger(devnull; level = SILENT)
    res_z, _, _, _ = solve_circle(SCvxL1(logger = quiet))
    m = Model(); @variable(m, x[1:2])
    @objective(m, Min, (x[1] - 2)^2 + x[2]^2)
    @constraint(m, x[2] <= 0.4)
    @constraint(m, x in NonlinearEquality(v -> [v' * v - 1], 2, 1))
    res = solve(SCvxL1(logger = quiet), m; trust = TrustRegion(x => 1.0), optimizer = Clarabel.Optimizer,
                initial = Dict(x => [1.0, 0.3]), scales = Dict(x => [2.0, 1.0]))
    @test converged(res)
    @test value(res, x) ≈ [1.0, 0.0] atol = 1e-3
    @test length(res.history) == length(res_z.history)
    @test [r.radius for r in res.history] == [r.radius for r in res_z.history]
    @test_throws ArgumentError solve(SCvxL1(logger = quiet), m; trust = nothing, optimizer = Clarabel.Optimizer,
                                     scales = Dict(x => 0.0))
end

@testset "active nonlinear inequality: min x₁ + x₂ s.t. |x|² ≤ 1" for solver in (
        SCvxL1(logger = Logger(devnull; level = SILENT)), SCvxStar(logger = Logger(devnull; level = SILENT), max_iterations = 100))
    m = Model(); @variable(m, x[1:2])
    @objective(m, Min, x[1] + x[2])
    @constraint(m, c, x in NonlinearInequality(v -> [v' * v - 1], 2, 1))
    res = solve(solver, m; trust = TrustRegion(x => 0.5), optimizer = Clarabel.Optimizer, initial = Dict(x => [0.0, 0.0]))
    @test converged(res)
    @test value(res, x) ≈ -[1, 1] ./ √2 atol = 1e-4
    solver.pricing isa L1 || @test only(multiplier(res, c)) > 0
end

@testset "convex problem without trust region converges in one accepted step" begin
    m = Model(); @variable(m, x[1:2]); @objective(m, Min, sum((x .- 1) .^ 2)); @constraint(m, x[1] <= 0.5)
    res = solve(SCvxL1(logger = Logger(devnull; level = SILENT)), m; trust = nothing, optimizer = Clarabel.Optimizer)
    @test converged(res)
    @test value(res, x) ≈ [0.5, 1.0] atol = 1e-5
    @test count(r -> r.trial == SCvx.ACCEPTED, res.history) ≤ 2
end

@testset "failures and options" begin
    quiet = Logger(devnull; level = SILENT)
    m, z, x = circle_model()
    # the initial point violates a convex constraint by more than the trust region allows
    res = solve(SCvxL1(logger = quiet), m; trust = TrustRegion(z => 1.0), optimizer = Clarabel.Optimizer,
                initial = Dict(z => [0.5, 5.0]))
    @test res.status == SCvx.SUBPROBLEM_INFEASIBLE
    @test_throws ArgumentError solve(SCvxL1(logger = quiet), (m2 = Model(); @variable(m2, y);
        @constraint(m2, [y] in NonlinearEquality(v -> [NaN], 1, 1)); m2); trust = nothing, optimizer = Clarabel.Optimizer)
    n = (num_variables(m), num_constraints(m; count_variable_in_set_constraints = true))
    res, m, z, x = solve_circle(SCvxL1(logger = quiet, max_iterations = 1))
    @test res.status == SCvx.MAX_ITERATIONS
    res, _, _, _ = solve_circle(SCvxL1(logger = quiet); callback = r -> false)
    @test res.status == SCvx.CANCELLED
    m, z, x = circle_model()
    solve(SCvxL1(logger = quiet), m; trust = TrustRegion(z => 1.0), optimizer = Clarabel.Optimizer, initial = Dict(z => [0.5, 0.3]))
    @test (num_variables(m), num_constraints(m; count_variable_in_set_constraints = true)) == n
end

@testset "logger prints a table and a summary" begin
    io = IOBuffer()
    solve_circle(SCvxStar(logger = Logger(io; level = FULL), max_iterations = 100))
    out = String(take!(io))
    @test occursin("Successive convexification", out) && occursin("ACCEPT", out) && occursin("Termination summary", out)
    @test occursin("max|mu|", out) && occursin("circle", out)
end
