# Quick start

## Installation

SCvx requires Julia 1.10 or later. Install it from GitHub in your Julia environment.

```julia
using Pkg
Pkg.add(url = "https://github.com/andreapasquale94/SCvx.jl.git")
```

## Solve a constrained problem

Install the example dependencies with `Pkg.add(["JuMP", "Clarabel"])`.

```@example quickstart
using JuMP, SCvx, Clarabel

# minimize |x - (2, 0)|² on the unit circle, with x₂ ≤ 0.4
m = Model()
@variable(m, x[1:2])
@objective(m, Min, (x[1] - 2)^2 + x[2]^2)
@constraint(m, x[2] <= 0.4)
@constraint(m, circle, x in NonlinearEquality(v -> [v' * v - 1], 2, 1))

result = solve(SCvxStar(max_iterations = 100, logger = Logger(devnull; level = SILENT)), m;
               trust = TrustRegion(x => 1.0), optimizer = Clarabel.Optimizer,
               initial = Dict(x => [1.0, 0.3]), scales = Dict(x => [2.0, 1.0]))

@assert converged(result)
value(result, x)
```

Use `multiplier(result, circle)` to read the augmented-Lagrangian multiplier.

The model you pass is never modified.
