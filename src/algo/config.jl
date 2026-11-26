"""Iteration limits, trust-region radius rules and tolerances."""
Base.@kwdef struct SolverConfig
    max_iterations::Int = 50
    radius_initial::Float64 = 1.0
    radius_min::Float64 = 1e-7
    radius_max::Float64 = 100.0
    rho_accept::Float64 = 0.1
    rho_shrink::Float64 = 0.25
    rho_expand::Float64 = 0.75
    radius_shrink::Float64 = 0.5
    radius_expand::Float64 = 2.0
    optimality_tol::Float64 = 1e-6
    feasibility_tol::Float64 = 1e-6
    prediction_tol::Float64 = 1e-10
    convex_tol::Float64 = 1e-8   # accuracy of the convex solves (Clarabel's default)
    max_retries::Int = 8
end
