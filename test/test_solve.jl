using JuMP, SCvx, Test, Clarabel

# minimize |x - (2, 0)|^2 on the unit circle with x₂ ≤ 0.4, in x = [2, 1] .* z; solution x =
# (1, 0)
function circle_model(; with_circle = true)
    m = Model()
    @variable(m, z[1:2])
    x = [2.0, 1.0] .* z
    @objective(m, Min, (x[1] - 2)^2+x[2]^2)
    @constraint(m, x[2] <= 0.4)
    with_circle && @constraint(m, circle, x in NonlinearEquality(v -> [v' * v - 1], 2, 1))
    return m, z, x
end
function solve_circle(solver; kw...)
    m, z, x = circle_model()
    res = solve(solver, m; trust = TrustRegion(z => 1.0),
        optimizer = Clarabel.Optimizer, initial = Dict(z => [0.5, 0.3]), kw...)
    return res, m, z, x
end

const QUIET = Logger(devnull; level = SILENT)

@testset "$name converges on the unit circle" for (name, solver) in (
    "SCvxL1" => SCvxL1(; logger = QUIET),
    "SCvxStar" => SCvxStar(; logger = QUIET, max_iterations = 100),
    "SCvxAL" => SCvxAL(; logger = QUIET, max_iterations = 100),
    "SCvxLancelot" => SCvxLancelot(; logger = QUIET, max_iterations = 100))
    res, m, z, x = solve_circle(solver)
    @test converged(res)
    # the merit is flat to second order along the circle
    @test isapprox(value(res, x), [1.0, 0.0]; atol = 1e-3)
    @test res.feasible
    name == "SCvxL1" || @test !isempty(res.multipliers)
end

@testset "scales: the circle with S = [2, 1] follows the hand-scaled iterates" begin
    quiet = Logger(devnull; level = SILENT)
    res_z, _, _, _ = solve_circle(SCvxL1(; logger = quiet))
    m = Model()
    @variable(m, x[1:2])
    @objective(m, Min, (x[1] - 2)^2+x[2]^2)
    @constraint(m, x[2] <= 0.4)
    @constraint(m, x in NonlinearEquality(v -> [v' * v - 1], 2, 1))
    # a unit step in z is a physical move of [2, 1] in x
    res = solve(SCvxL1(; logger = quiet), m; trust = TrustRegion(x => [2.0, 1.0]),
        optimizer = Clarabel.Optimizer,
        initial = Dict(x => [1.0, 0.3]), scales = Dict(x => [2.0, 1.0]))
    @test converged(res)
    @test isapprox(value(res, x), [1.0, 0.0]; atol = 1e-3)
    @test length(res.history) == length(res_z.history)
    @test [r.radius for r in res.history] == [r.radius for r in res_z.history]

    # the same scale declared on the variable
    m2 = Model()
    @variable(m2, y[1:2] in Scaled([2.0, 1.0]))
    @objective(m2, Min, (y[1] - 2)^2+y[2]^2)
    @constraint(m2, y[2] <= 0.4)
    @constraint(m2, y in NonlinearEquality(v -> [v' * v - 1], 2, 1))
    res2 = solve(SCvxL1(; logger = quiet), m2; trust = TrustRegion(y => [2.0, 1.0]),
        optimizer = Clarabel.Optimizer, initial = Dict(y => [1.0, 0.3]))
    @test [r.radius for r in res2.history] == [r.radius for r in res.history]
    @test SCvx.variable_scales(m2) == [2.0, 1.0]
    @test SCvx.variable_scales(m2, Dict(y[1] => 5.0)) == [5.0, 1.0]   # solve's scales win
    s = [5.0, 6.0]
    @variable(m2, a in Scaled(3.0), lower_bound=0)
    @variable(m2, b[i = 1:2], Scaled(s[i]))
    @variable(m2, c[1:2], Scaled(7.0))
    @variable(m2, d)
    @test SCvx.variable_scales(m2) == [2.0, 1.0, 3.0, 5.0, 6.0, 7.0, 7.0, 1.0] &&
          has_lower_bound(a)
    @test_throws ArgumentError Scaled(0.0)
    @test_throws ErrorException @variable(m2, e[1:3] in Scaled([1.0, 2.0]))
    @test_throws ArgumentError solve(SCvxL1(; logger = quiet), m; trust = nothing,
        optimizer = Clarabel.Optimizer, scales = Dict(x => 0.0))
end

@testset "active nonlinear inequality: min x₁ + x₂ s.t. |x|² ≤ 1" for solver in (
    SCvxL1(; logger = Logger(devnull; level = SILENT)),
    SCvxStar(; logger = Logger(devnull; level = SILENT), max_iterations = 100))
    m = Model()
    @variable(m, x[1:2])
    @objective(m, Min, x[1]+x[2])
    @constraint(m, c, x in NonlinearInequality(v -> [v' * v - 1], 2, 1))
    res = solve(solver, m; trust = TrustRegion(x => 0.5),
        optimizer = Clarabel.Optimizer, initial = Dict(x => [0.0, 0.0]))
    @test converged(res)
    @test isapprox(value(res, x), -[1, 1] ./ √2; atol = 1e-4)
    solver.pricing isa L1 || @test only(multiplier(res, c)) > 0
end

@testset "named groups of nonlinear constraints" begin
    m = Model()
    @variable(m, x[1:3, 1:2])
    @constraint(m, x[1, :] .== [1.0, 0.0])
    @constraint(m, defect[k = 1:2],
        [x[k, :]; x[k + 1, :]] in
        NonlinearEquality(w -> [w[3] - w[1]^2, w[4] - w[2]], 4, 2))
    @objective(m, Min, sum(x .^ 2))
    @test name.(defect) == ["defect[1]", "defect[2]"] && m[:defect] === defect
    res = solve(SCvxStar(; logger = QUIET), m; trust = TrustRegion(x => 1.0),
        optimizer = Clarabel.Optimizer)
    @test converged(res)
    mu = multiplier(res, defect)                     # the whole group at once
    @test mu isa Vector{Vector{Float64}} && mu[1] == multiplier(res, defect[1])
end

@testset "convex problem without trust region converges in one accepted step" begin
    m = Model()
    @variable(m, x[1:2])
    @objective(m, Min, sum((x .- 1) .^ 2))
    @constraint(m, x[1] <= 0.5)
    res = solve(SCvxL1(; logger = Logger(devnull; level = SILENT)),
        m; trust = nothing, optimizer = Clarabel.Optimizer)
    @test converged(res)
    @test isapprox(value(res, x), [0.5, 1.0]; atol = 1e-5)
    @test count(r -> r.trial == SCvx.ACCEPTED, res.history) ≤ 2
end

@testset "failures and options" begin
    quiet = Logger(devnull; level = SILENT)
    m, z, x = circle_model()
    # the initial point violates a convex constraint by more than the trust region allows
    res = solve(SCvxL1(; logger = quiet), m; trust = TrustRegion(z => 1.0),
        optimizer = Clarabel.Optimizer, initial = Dict(z => [0.5, 5.0]))
    @test res.status == SCvx.SUBPROBLEM_INFEASIBLE
    @test_throws ArgumentError solve(SCvxL1(; logger = quiet),
        (m2 = Model(); @variable(m2, y);
            @constraint(m2, [y] in NonlinearEquality(v -> [NaN], 1, 1)); m2);
        trust = nothing,
        optimizer = Clarabel.Optimizer)
    n = (num_variables(m), num_constraints(m; count_variable_in_set_constraints = true))
    res, m, z, x = solve_circle(SCvxL1(; logger = quiet, max_iterations = 1))
    @test res.status == SCvx.MAX_ITERATIONS
    res, _, _, _ = solve_circle(SCvxL1(; logger = quiet); callback = r -> false)
    @test res.status == SCvx.CANCELLED
    m, z, x = circle_model()
    solve(SCvxL1(; logger = quiet), m; trust = TrustRegion(z => 1.0),
        optimizer = Clarabel.Optimizer, initial = Dict(z => [0.5, 0.3]))
    @test (
        num_variables(m), num_constraints(m; count_variable_in_set_constraints = true)) == n
end

@testset "objective sense and scale" begin
    solver = SCvxL1(; logger = Logger(devnull; level = SILENT))
    m = Model()
    @variable(m, x)
    @constraint(m, x == 1)
    options = (; trust = nothing, optimizer = Clarabel.Optimizer)

    @test converged(solve(solver, m; options...))

    @objective(m, Min, x)
    @test converged(solve(solver, m; options..., objective_scale = 2.0))
    for scale in (0.0, -1.0, Inf, NaN)
        @test_throws ArgumentError("objective_scale must be finite and strictly positive") solve(
            solver, m; options..., objective_scale = scale)
    end

    @objective(m, Max, x)
    @test_throws ArgumentError("SCvx requires a minimization or feasibility model") solve(
        solver, m; options...)
end

@testset "logger prints a table and a summary" begin
    io = IOBuffer()
    solve_circle(SCvxStar(; logger = Logger(io; level = FULL), max_iterations = 100))
    out = String(take!(io))
    @test occursin("Successive convexification", out) &&
          occursin("Termination summary", out)
    @test occursin("max|mu|", out)
    # one code per trial in the table, counted in the summary
    @test occursin(r"\n\s+1\s+(a|u)\s", out)
    @test occursin(r"Steps\s+: .*(a=accept|u=accept\+update) \d+", out)
    @test !occursin("ACCEPT", out) && !occursin("Constraint diagnostics", out)
end

@testset "step codes" begin
    rec(trial; updated = nothing, message = "") = IterationRecord(;
        iteration = 1, trial, radius = 1.0, next_radius = 1.0, updated, message)
    @test SCvx.step_code(rec(SCvx.ACCEPTED; updated = false)) == "a"
    @test SCvx.step_code(rec(SCvx.ACCEPTED; updated = true)) == "u"
    @test SCvx.step_code(rec(SCvx.REJECTED; message = "low_ratio")) == "rL"
    @test SCvx.step_code(rec(SCvx.REJECTED; message = "bad_prediction")) == "rB"
    @test SCvx.step_code(rec(SCvx.REJECTED; message = "negligible_prediction")) == "rN"
    @test SCvx.step_code(rec(SCvx.FAILED; message = "solver status INFEASIBLE")) == "fS"
    @test SCvx.step_code(rec(SCvx.FAILED; message = "evaluation failed")) == "fE"
end
