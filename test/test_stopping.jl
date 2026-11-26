using SCvx, Test
using SCvx: KKT, FeasibleStationary, Settled, Progress, decide

P(s, f, u, st) = Progress(s, f, u, st)
@testset "stopping" begin
    @test decide(KKT(), P(false, true, false, true)) === nothing
    @test decide(KKT(), P(true, true, false, true)) == SCvx.CONVERGED
    @test decide(KKT(), P(true, true, true, false)) === nothing
    @test decide(KKT(), P(true, false, true, false)) === nothing
    @test decide(KKT(), P(true, false, false, false)) == SCvx.STATIONARY_INFEASIBLE
    @test decide(FeasibleStationary(), P(true, true, true, false)) == SCvx.CONVERGED
    @test decide(FeasibleStationary(), P(true, false, false, false)) ==
          SCvx.STATIONARY_INFEASIBLE
    @test decide(Settled(), P(false, false, false, true)) == SCvx.CONVERGED
    @test decide(Settled(), P(true, true, true, false)) === nothing
end
