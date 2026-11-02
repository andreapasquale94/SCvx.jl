using JuMP, SCvx, Test
using SCvx: L1, AugmentedLagrangian, LancelotLagrangian, DeltaUpdate, StationaryUpdate, Evaluation,
            Step, Outcome, nonlinear_terms, start, merit, after_accept!

function two_terms()
    m = Model(); @variable(m, z[1:2])
    @constraint(m, z in NonlinearEquality(x -> x, 2, 2))
    @constraint(m, z in NonlinearInequality(x -> x, 2, 2))
    @constraint(m, z in NonlinearInequality(x -> x, 2, 2; relax = false))
    return nonlinear_terms(m)
end
terms = two_terms()
ev(scaled; viol = 2.0) = Evaluation(zeros(2), 0.0, 0.0, scaled, viol, 0.0, 0.0)
e = ev([[1.0, -2.0], [0.5, -1.0], [9.0, 9.0]])
step(; actual = 0.1, stationary = false, predicted = 0.0) = Step(actual, 1.0, stationary, 1e-6, predicted)

@testset "validation" begin
    @test_throws ArgumentError L1(0.0)
    @test_throws ArgumentError DeltaUpdate(penalty_beta = 0.5)
    @test_throws ArgumentError DeltaUpdate(delta_gamma = 1.0)
    @test_throws ArgumentError StationaryUpdate(penalty_beta = 1.0)
    @test_throws ArgumentError StationaryUpdate(eta = 0.0)
    @test_throws ArgumentError AugmentedLagrangian(DeltaUpdate(penalty_max = 0.5), 1.0)
    @test_throws ArgumentError AugmentedLagrangian(DeltaUpdate(), 0.0)
    @test_throws ArgumentError LancelotLagrangian(penalty_beta = 1.0)
    @test_throws ArgumentError LancelotLagrangian(gamma = 1.0)
end

@testset "L1 merit prices equalities by |g|, inequalities by their positive part, skips Exact terms" begin
    p = L1(10.0); s = start(p, terms, e)
    @test merit(p, s, terms, 1.0, e.scaled) == 1.0 + 10 * (3.0 + 0.5)
    @test after_accept!(p, s, terms, e, step()) == Outcome(false, true)
    @test [length(m) for m in s.mu] == [2, 2, 0]
end

@testset "augmented Lagrangian merit" begin
    p = AugmentedLagrangian(DeltaUpdate(), 1.0); s = start(p, terms, e)
    s.mu[1] .= [1.0, 1.0]; s.mu[2] .= [1.0, 0.0]
    # eq: mu.r + w/2 r.r = -1 + 2.5; ineq: z = max(r, -mu/w) = [0.5, 0]: mu.z + w/2 z.z = 0.5 + 0.125
    @test merit(p, s, terms, 1.0, e.scaled) ≈ 1.0 + 1.5 + 0.625
end

@testset "Lancelot merit uses the positive part" begin
    p = LancelotLagrangian(); s = start(p, terms, e)
    s.mu[1] .= [1.0, 1.0]; s.mu[2] .= [1.0, 1.0]
    # eq: -1 + 2.5; ineq: chi = [0.5, 0]: 0.5 + 0.125
    @test merit(p, s, terms, 0.0, e.scaled) ≈ 1.5 + 0.625
end

@testset "DeltaUpdate" begin
    p = AugmentedLagrangian(DeltaUpdate(), 1.0); s = start(p, terms, e)
    @test s.rule == Inf
    o = after_accept!(p, s, terms, e, step(actual = 0.3))
    @test o.updated && s.weight == 2.0 && s.rule == 0.3
    @test s.mu[1] == [1.0, -2.0] && s.mu[2] == [0.5, 0.0]        # mu + w r, projected for inequalities
    @test !after_accept!(p, s, terms, e, step(actual = 0.5)).updated   # |actual| ≥ delta: no update
    @test after_accept!(p, s, terms, e, step(actual = 0.1)).updated && s.rule ≈ 0.27
end

@testset "StationaryUpdate updates at stationary points only" begin
    p = AugmentedLagrangian(StationaryUpdate(), 1.0); s = start(p, terms, e)
    @test s.rule == e.max_violation
    @test !after_accept!(p, s, terms, e, step(stationary = false)).updated
    @test after_accept!(p, s, terms, e, step(stationary = true)).updated
    @test s.weight == 10.0 && s.rule == e.max_violation      # violation did not decrease: the weight grows
    better = ev([[1e-9, 0.0], [0.0, 0.0], [0.0, 0.0]]; viol = 1e-9)
    after_accept!(p, s, terms, better, step(stationary = true))
    @test s.weight == 10.0                                    # it decreased: the weight is kept
    @test after_accept!(p, s, terms, better, step(stationary = true)).settled
end

@testset "Lancelot outer update" begin
    p = LancelotLagrangian(); s = start(p, terms, e)
    @test after_accept!(p, s, terms, e, step(predicted = 1.0)) == Outcome(false, false)   # predicted > eta
    o = after_accept!(p, s, terms, e, step(predicted = 1e-3))                             # |chi| > nu: weight grows
    @test o.updated && s.weight == 2.0 && s.eta == 1e-2
    near = ev([[0.01, 0.0], [0.0, 0.0], [0.0, 0.0]]; viol = 0.01)
    o = after_accept!(p, s, terms, near, step(predicted = 1e-3))                          # |chi| ≤ nu: multipliers move
    @test o.updated && s.mu[1] ≈ [0.02, 0.0] && s.eta ≈ 9e-3
    feasible = ev([[0.0, 0.0], [-1.0, -1.0], [0.0, 0.0]]; viol = 0.0)
    @test after_accept!(p, s, terms, feasible, step(predicted = 1e-9)) == Outcome(false, true)
end
