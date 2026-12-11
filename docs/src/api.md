# API reference

## Solve and configure

```@docs
solve(::Solver, ::JuMP.Model)
Solver
SolverConfig
```

## Model a problem

```@docs
NonlinearEquality
NonlinearInequality
SCvx.Residual
Scaled
TrustRegion
```

## Solver variants

```@docs
SCvxL1
SCvxStar
SCvxAL
SCvxLancelot
DeltaUpdate
StationaryUpdate
Settled
```

## Inspect results

```@docs
Result
IterationRecord
converged
multiplier
```
