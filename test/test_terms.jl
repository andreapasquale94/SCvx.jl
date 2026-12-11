using JuMP, SCvx, Test, LinearAlgebra
using SCvx: Residual, evaluate!, linearize!, model!, nonlinear_terms, gather!,
            initial_point, evaluate, is_finite, is_feasible, hard_satisfied, ispriced,
            violation

circle(x) = [x' * x - 1]
function terms_circle_model()
    m = Model()
    @variable(m, z[1:2])
    @variable(m, t, start=3.0)
    x = [2.0, 1.0] .* z
    @constraint(m, c, x in NonlinearEquality(circle, 2, 1; scale = 2.0))
    @constraint(m, z[2] <= 0.4)
    @objective(m, Min, t)
    return m, z, t, c
end

@testset "Residual: evaluate, ForwardDiff Jacobian, first-order model" begin
    res = Residual(circle, 2, 1)
    @test evaluate!(res, [1.0, 2.0]) == [4.0]
    linearize!(res, [1.0, 2.0])
    @test res.r == [4.0] && res.J ≈ [2.0 4.0]
    @test model!(res, [1.5, 2.0]) ≈ [4.0 + 2.0 * 0.5]
end

@testset "in-place residual, user Jacobian and scale" begin
    f!(r, x) = (r[1] = x[1]^2; r[2] = x[1] * x[2]; r)
    res = Residual(f!, 2, 2; inplace = true, scale = [1.0, 2.0])
    linearize!(res, [2.0, 3.0])
    @test res.J ≈ [4.0 0.0; 3.0 2.0]
    @test model!(res, [2.0, 3.0]) ≈ [4.0, 3.0]            # (6 / 2) in the second entry
    jac!(J, x) = (J .= [7.0 8.0; 9.0 10.0])
    res2 = Residual(f!, 2, 2; inplace = true, jac! = jac!)
    linearize!(res2, [2.0, 3.0])
    @test res2.J == [7.0 8.0; 9.0 10.0] && res2.r == [4.0, 6.0]
    @test_throws ArgumentError Residual(circle, 2, 1; scale = 0.0)
    @test_throws ArgumentError Residual(circle, 2, 1; scale = [1.0, 1.0])
end

@testset "linearize! and evaluate! do not allocate" begin
    circle!(r, x) = (r[1] = x[1]^2 + x[2]^2 - 1; r)
    res = Residual(circle!, 2, 1; inplace = true)
    x = [1.0, 2.0]
    linearize!(res, x)
    evaluate!(res, x)
    model!(res, x)
    @test (@allocated evaluate!(res, x)) == 0
    @test (@allocated linearize!(res, x)) == 0
    @test (@allocated model!(res, x)) == 0
end

@testset "sets live in the JuMP model" begin
    m, z, t, c = terms_circle_model()
    terms = nonlinear_terms(m)
    @test length(terms) == 1 && terms[1].ref == c && ispriced(terms[1].set)
    @test name(c) == "c"
    x = zeros(2)
    point = initial_point(m, Dict(z => [0.5, 2.0]))
    @test gather!(x, terms[1], point) == [1.0, 2.0]
    @test violation(terms[1].set, [-1.0]) == [1.0]
    @test violation(NonlinearInequality(circle, 2, 1), [-1.0]) == [0.0]
end

@testset "initial_point" begin
    m, z, t, _ = terms_circle_model()
    pt = initial_point(m, Dict(z => [0.5, 2.0]))
    @test pt[index(z[1]).value] == 0.5 && pt[index(t).value] == 3.0   # start_value
    @test initial_point(m)[index(z[1]).value] == 0.0
    @test initial_point(m, Dict(z[1] => 7.0))[index(z[1]).value] == 7.0
    @test_throws ArgumentError initial_point(m, Dict(z => [1.0]))
end

@testset "evaluate" begin
    m, z, t, _ = terms_circle_model()
    terms = nonlinear_terms(m)
    e = evaluate(m, terms, initial_point(m, Dict(z => [0.5, 2.0])), 10.0)
    @test e.scaled == [[2.0]]                       # 4 / scale 2
    @test e.exact_violation ≈ 1.6 && e.max_violation == 2.0 && e.hard_violation == 0.0
    @test e.objective == 3.0 && e.normalized_objective ≈ 0.3 && is_finite(e)
    @test !is_feasible(e, 1e-6) && hard_satisfied(e, 1e-6) == false  # exact violation 1.6
    nan = Model()
    @variable(nan, y)
    @constraint(nan, [y] in NonlinearInequality(x -> [NaN], 1, 1))
    @test !is_finite(evaluate(nan, nonlinear_terms(nan), initial_point(nan)))
end
