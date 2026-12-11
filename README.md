# SCvx.jl

[![Tests](https://github.com/andreapasquale94/SCvx.jl/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/andreapasquale94/SCvx.jl/actions/workflows/test.yml)
[![Documentation](https://github.com/andreapasquale94/SCvx.jl/actions/workflows/docs.yml/badge.svg?branch=main)](https://andreapasquale94.github.io/SCvx.jl/)

**Trust-region successive convexification for JuMP models.**

Describe the convex parts of your problem in JuMP and mark nonconvex constraints with
`NonlinearEquality` or `NonlinearInequality`. SCvx linearizes those constraints, solves a
sequence of convex subproblems, and uses a merit function to accept or reject each step.

## Installation

SCvx requires Julia 1.10 or later. Install it from GitHub in your Julia environment.

```julia
using Pkg
Pkg.add(url = "https://github.com/andreapasquale94/SCvx.jl.git")
```

## Quick start

Install the example dependencies with `Pkg.add(["JuMP", "Clarabel"])`.

```julia
using JuMP, SCvx, Clarabel

# minimize |x - (2, 0)|² on the unit circle, with x₂ ≤ 0.4
m = Model()
@variable(m, x[1:2])
@objective(m, Min, (x[1] - 2)^2 + x[2]^2)
@constraint(m, x[2] <= 0.4)
@constraint(m, circle, x in NonlinearEquality(v -> [v' * v - 1], 2, 1))

result = solve(SCvxStar(max_iterations = 100), m;
               trust = TrustRegion(x => 1.0), optimizer = Clarabel.Optimizer,
               initial = Dict(x => [1.0, 0.3]), scales = Dict(x => [2.0, 1.0]))

converged(result)            # true
value(result, x)             # ≈ [1.0, 0.0]
multiplier(result, circle)   # augmented-Lagrangian multiplier of the circle
```

The model you pass is never modified.

## Solver variants

| Constructor | Constraint penalty |
| --- | --- |
| `SCvxL1` | Exact L1 penalty |
| `SCvxStar` | SCvx* augmented Lagrangian |
| `SCvxAL` | Augmented Lagrangian updated at stationary points |
| `SCvxLancelot` | Augmented Lagrangian with the LANCELOT outer update |

## Tests

GitHub Actions runs the test suite on Julia 1.10, 1.12, and the latest stable Julia 1.x.
To run the same suite locally from the repository root, use four Julia threads.

```sh
julia --threads=4 --project -e 'using Pkg; Pkg.test()'
```

<details>
<summary>Modeling and solver reference</summary>

## Nonlinear constraints

```julia
@constraint(model, [x; y] in NonlinearEquality(f, n, m; scale, relax, inplace, jac!))     # f(v) = 0
@constraint(model, [x; y] in NonlinearInequality(f, n, m; scale, relax, inplace, jac!))   # f(v) ≤ 0
```

- `f(v)` maps the `n` concatenated arguments (variables or affine expressions) to `m` residuals.
  It must be generic in the element type: Jacobians come from ForwardDiff unless you pass
  `jac!(J, v)`.
- `inplace = true` takes `f!(r, v)` instead; evaluation and linearization then do not allocate.
- `scale` (a scalar or `m` values) divides the residual in the merit and the tolerances.
- `relax = false` imposes the linearization as a hard constraint instead of pricing it.

Prefer many small constraints (one per time step) to one big vectorized one: the Jacobians stay
small and dense, and the subproblem stays sparse. Name them as a JuMP group,

```julia
@constraint(model, defect[k = 1:N], [z[k, :]; u[k]; z[k + 1, :]] in NonlinearEquality(…))
```

which registers `model[:defect]`, names the elements `defect[1]` … `defect[N]`, and gives
`multiplier(result, defect)` for the whole group.

## Scaling and trust region

The subproblems are solved in scaled steps: around the current point `x̄`,

    x = x̄ + S δz,   S diagonal,

and the backend only sees `δz`. Choose `S` so that `δz` is of order one, either on the variable

```julia
@variable(model, x[1:2] in Scaled([2.0, 1.0]))   # an array the shape of the variables
@variable(model, y in Scaled(3.0))
@variable(model, z[i = 1:N], Scaled(s[i]))      # per element
```

or at the solve with `scales = Dict(var => s, …)`, which overrides `Scaled` (a scalar or an array
per variable or array of variables, 1 if unlisted). Variable bounds stay bounds on `δz`.

`TrustRegion(var => size, …; norm = Inf)` bounds `norm((x - x̄) ./ size) ≤ radius` over the
listed variables (norm 1, 2 or `Inf`); unlisted variables are free. Sizes are physical moves per
unit radius, so changing a scale does not change the region. `trust = nothing` disables it.

## `solve`

```julia
solve(solver, model; trust, optimizer, initial = Dict(), scales = Dict(), attributes = (),
      objective_scale = 1.0, threads = Threads.nthreads(), callback = nothing)
```

| keyword | meaning |
|---|---|
| `initial` | starting values, `var => x` or `vars => array`; else `start_value`, else 0 |
| `attributes` | backend attributes, e.g. `["max_threads" => 1]` |
| `objective_scale` | finite positive divisor for the objective in the merit |
| `threads` | threads used to evaluate and linearize the nonlinear constraints (start Julia with `-t`) |
| `callback` | `callback(record)` after every trial; returning `false` cancels |

The `Result` holds the `status` (`CONVERGED`, `STATIONARY_INFEASIBLE`, `MAX_ITERATIONS`,
`TRUST_EXHAUSTED`, `SUBPROBLEM_INFEASIBLE`, `BACKEND_FAILURE`, `EVALUATION_FAILURE`,
`CANCELLED`), the final evaluation, `feasible`, and the `history` of `IterationRecord`s.
Query it with `value(result, expr)` and `multiplier(result, c)`.

## Configuration

The variant constructors take the fields of `SolverConfig` as keywords (`max_iterations`,
`radius_initial`, `radius_min`, `radius_max`, `optimality_tol`, `feasibility_tol`, …), their
pricing parameters (`penalty_initial`, `penalty_beta`, `penalty_max`, …), a `stopping` rule
(`KKT()`, `FeasibleStationary()`, `Settled()`) and logging (`verbose = true`, or
`logger = Logger(io; level = SILENT | INFO | FULL)`).

`convex_tol` (default `1e-8`, Clarabel's) is the accuracy of the convex solves: a predicted
decrease within it, even negative, is noise, and the step is accepted if the actual change is
noise too. Raise it if the backend is solved more loosely.

For other combinations, build the solver from its parts:

```julia
Solver(pricing; judge = RatioTest(), stopping = KKT(), logger = Logger(), config = SolverConfig())
```

`SCvx.Pricing`, `SCvx.UpdateRule`, `SCvx.Judge`, `SCvx.Stopping` and `SCvx.AbstractLogger`
are the extension points: subtype them and add methods with the module prefix.

</details>

## License

SCvx.jl is licensed under the [GNU General Public License, version 3](LICENSE)
(`GPL-3.0-only`).
