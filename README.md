# SCvx.jl

Trust-region successive convexification (SCvx) on JuMP. Write the problem as an ordinary JuMP
model, convex everywhere except for a few nonlinear constraints declared as `NonlinearEquality`
/ `NonlinearInequality`; `SCvx.jl` linearizes them around the current point, solves the convex
subproblem with any MOI conic solver, and accepts or rejects the step with a merit function.

Variants: 
- `SCvxL1` (exact L1 penalty), 
- `SCvxStar` (SCvx\*, augmented Lagrangian),
- `SCvxAL` (augmented Lagrangian updated at stationary points)  
- `SCvxLancelot` (LANCELOT outer update).

## Quick start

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
| `objective_scale` | divides the objective in the merit |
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

## Examples

- `examples/circle.jl`: the quick-start problem.
- `examples/car.jl`: a car steering around two obstacles with RK4 dynamics.
- `examples/earth_mars/`: a low-thrust Earth–Mars transfer (`earth_mars.jl`) and its
  free-final-time variant (`earth_mars_time.jl`). These need the FDKit package.

## Tests

```julia
julia --project -e 'using Pkg; Pkg.test()'
```
