function _logger(logger, verbose)
    return logger === nothing ? Logger(; level = verbose ? FULL : INFO) : logger
end

"""
SCvxL1: fixed-weight exact L1 penalty. `controls` are the fields of [`SolverConfig`](@ref).
"""
function SCvxL1(;
        penalty = 10.0, stopping = KKT(), logger = nothing, verbose = false, controls...)
    return Solver(L1(penalty); stopping, logger = _logger(logger, verbose),
        config = SolverConfig(; controls...))
end

"""
SCvx*: augmented Lagrangian updated by [`DeltaUpdate`](@ref); `penalty_max = nothing` for
uncapped.
"""
function SCvxStar(;
        penalty_initial = 1.0, penalty_beta = 2.0, penalty_max = 1e8, delta_gamma = 0.9,
        stopping = KKT(), logger = nothing, verbose = false, controls...)
    rule = DeltaUpdate(;
        penalty_beta, penalty_max = something(penalty_max, Inf), delta_gamma)
    return Solver(AugmentedLagrangian(rule, penalty_initial); stopping,
        logger = _logger(logger, verbose), config = SolverConfig(; controls...))
end

"""Augmented Lagrangian updated at stationary points by [`StationaryUpdate`](@ref)."""
function SCvxAL(;
        penalty_initial = 1.0, penalty_beta = 10.0, penalty_max = 1e8, eta = 0.25,
        stopping = KKT(), logger = nothing, verbose = false, controls...)
    rule = StationaryUpdate(; penalty_beta, penalty_max, eta)
    return Solver(AugmentedLagrangian(rule, penalty_initial); stopping,
        logger = _logger(logger, verbose), config = SolverConfig(; controls...))
end

"""
Augmented Lagrangian of the positive parts with the LANCELOT outer update (stops when
[`Settled`](@ref)).
"""
function SCvxLancelot(; penalty_initial = 1.0, penalty_beta = 2.0, penalty_max = 1e8,
        multiplier_max = nothing, eta = 1e-2, nu = 1e-1, gamma = 0.9, predicted_tol = 1e-7,
        stopping = Settled(), logger = nothing, verbose = false, controls...)
    pricing = LancelotLagrangian(; penalty_initial, penalty_beta, penalty_max,
        multiplier_max = something(multiplier_max, Inf), eta, nu, gamma, predicted_tol)
    return Solver(pricing; stopping, logger = _logger(logger, verbose),
        config = SolverConfig(; controls...))
end
