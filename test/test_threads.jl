using JuMP, SCvx, Test
using Clarabel
using SCvx: nonlinear_terms, initial_point, evaluate, evaluate!, gather!, Subproblem, start,
            L1, local_values, parallel_for

# many independent terms, so that the threaded loops over the terms have work for every
# thread
@testset "threaded evaluation and linearization ($(Threads.nthreads()) threads)" begin
    n = 40
    m = Model()
    @variable(m, z[1:n, 1:2])
    @objective(m, Min, sum(z))
    for k in 1:n
        @constraint(m,
            z[k, :] in
            NonlinearEquality(x -> [x[1]^2 + k * x[2] - 1, sin(x[1]) * x[2]], 2, 2;
            scale = [1.0, 2.0]))
    end
    terms = nonlinear_terms(m)
    point = initial_point(m, Dict(z => [0.1k + 0.05j for k in 1:n, j in 1:2]))
    e = evaluate(m, terms, point)
    for (i, t) in enumerate(terms)
        res = t.set.residual
        @test e.scaled[i] ≈ evaluate!(res, gather!(zeros(2), t, point)) ./ res.scale
    end
    p = L1()
    s = start(p, terms, e)
    for threads in (1, 2, Threads.nthreads())
        sub = Subproblem(m, terms, point, p, s, nothing, Clarabel.Optimizer; threads)
        f0, local_scaled = local_values(m, terms, point, 1.0; threads)
        # the first-order model equals the residual at the reference
        @test local_scaled ≈ e.scaled
        @test f0 ≈ e.objective
        @test evaluate(m, terms, point; threads).scaled == e.scaled
    end
end

@testset "parallel_for" begin
    hits = zeros(Int, 100)
    parallel_for(100, 3) do i
        return hits[i] += 1
    end
    # every index exactly once, whatever the number of threads
    @test all(==(1), hits)
    parallel_for(0, 4) do i
        return error("never")
    end
    @test_throws ArgumentError parallel_for(identity, 5, 0)
end

@testset "solve rejects threads < 1" begin
    m = Model()
    @variable(m, x)
    @objective(m, Min, x^2)
    @constraint(m, [x] in NonlinearEquality(v -> v .- 1, 1, 1))
    @test_throws ArgumentError solve(SCvxL1(; logger = Logger(devnull; level = SILENT)), m;
        trust = nothing, optimizer = Clarabel.Optimizer, threads = 0)
end
