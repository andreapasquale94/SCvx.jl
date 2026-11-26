using SCvx, Test, JuMP

@testset "car around two obstacles" begin
    include(joinpath(@__DIR__, "..", "examples", "car.jl"))
    out = Base.invokelatest(run;
        solver = SCvxStar(; logger = Logger(devnull; level = SILENT), max_iterations = 100))
    @test converged(out.result)
    @test out.rollout_error < 1e-4
    @test isapprox(out.Z[end, 1:2], out.goal; atol = 1e-6)
    @test out.clearance > -1e-6
end
