# Minimize |x - (2, 0)|² on the unit circle |x|² = 1 with x₂ ≤ 0.4, in scaled variables x = [2, 1] .* z.
using JuMP, SCvx, Clarabel

function run(; solver = SCvxStar(max_iterations = 100))
    m = Model()
    @variable(m, z[1:2])
    x = [2.0, 1.0] .* z                       # physical quantity: a plain affine expression
    @objective(m, Min, (x[1] - 2)^2 + x[2]^2)
    @constraint(m, x[2] <= 0.4)
    @constraint(m, circle, x in NonlinearEquality(v -> [v' * v - 1], 2, 1))
    result = solve(solver, m; trust = TrustRegion(z => 1.0), optimizer = Clarabel.Optimizer,
                   initial = Dict(z => [0.5, 0.3]))
    return result, value(result, x)
end

if abspath(PROGRAM_FILE) == @__FILE__
    result, x = run()
    println(result.status, " x = ", round.(x; digits = 5))
end
