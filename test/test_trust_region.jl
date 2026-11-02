using JuMP, SCvx, Test, Clarabel
using SCvx: step_norm, add_region!

@testset "TrustRegion validation" begin
    m = Model(); @variable(m, z[1:2])
    @test_throws ArgumentError TrustRegion(z => [1.0, 0.0])
    @test_throws ArgumentError TrustRegion(z => [1.0])
    @test_throws ArgumentError TrustRegion(z => 1.0; norm = 3)
    @test isnan(step_norm(TrustRegion(), zeros(2)))
end

@testset "step_norm" begin
    m = Model(); @variable(m, z[1:2])
    dz = [1.0, 4.0]
    @test step_norm(TrustRegion(z => [1.0, 2.0]), dz) == 2.0
    @test step_norm(TrustRegion(z => [1.0, 2.0]; norm = 1), dz) == 3.0
    @test step_norm(TrustRegion(z => [1.0, 2.0]; norm = 2), dz) ≈ √5
    @test step_norm(TrustRegion(z[1] => 2.0), dz) == 0.5   # z[2] is free
end

@testset "add_region! bounds the step by the radius (norm $n)" for n in (1, 2, Inf)
    m = Model(); @variable(m, z[1:2])
    w = Model(Clarabel.Optimizer); set_silent(w)
    @variable(w, dz[1:2]); @variable(w, rho); fix(rho, 0.5)
    t = TrustRegion(z => [1.0, 2.0]; norm = n)
    add_region!(w, t, dz, rho)
    @objective(w, Min, -(dz[1] + dz[2]))
    optimize!(w)
    @test step_norm(t, value.(dz)) ≈ 0.5 atol = 1e-6
    if n == Inf
        @test value.(dz) ≈ [0.5, 1.0] atol = 1e-6
    end
end
