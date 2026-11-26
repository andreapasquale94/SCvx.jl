using SCvx, Test
using SCvx: RatioTest, decide

cfg = SolverConfig()
function d(actual, predicted; hard_ok = true, radius = 1.0)
    return decide(RatioTest(), cfg, actual, predicted, 1.0, hard_ok, radius)
end

@testset "RatioTest" begin
    r = d(1.0, -1.0)
    @test !r.accepted && r.reason == "bad_prediction" && r.next_radius == 0.5
    r = d(1.0, -1.0; hard_ok = false)
    @test r.reason == "low_ratio"
    r = d(0.0, 0.0)
    @test r.accepted && r.reason == "negligible_prediction" && r.next_radius == 1.0
    r = d(-1.0, 0.0)
    @test !r.accepted && r.next_radius == 0.5
    # a negative prediction within the accuracy of the convex solve (convex_tol) is noise
    r = d(-8e-9, -8e-9)
    @test r.accepted && r.reason == "negligible_prediction" && r.next_radius == 1.0
    r = d(-2e-8, -8e-9)
    @test !r.accepted && r.reason == "negligible_prediction"
    r = d(-2e-8, -2e-8)
    @test !r.accepted && r.reason == "bad_prediction"
    r = d(0.05, 1.0)
    @test !r.accepted && r.reason == "low_ratio"
    r = d(0.9, 1.0)
    @test r.accepted && r.next_radius == 2.0
    r = d(0.9, 1.0; radius = 80.0)
    @test r.next_radius == 100.0
    r = d(0.2, 1.0)
    @test r.accepted && r.next_radius == 0.5
    r = d(0.5, 1.0)
    @test r.accepted && r.next_radius == 1.0
end
