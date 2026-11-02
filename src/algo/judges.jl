struct Decision
    accepted::Bool
    ratio::Float64
    next_radius::Float64
    reason::String
end

abstract type Judge end

"""Accept by the ratio of actual to predicted decrease and adapt the radius.

A negative prediction is rejected unless the reference violates a hard constraint."""
struct RatioTest <: Judge end

function decide(::RatioTest, config::SolverConfig, actual, predicted, scale, hard_ok, radius)
    tol = config.prediction_tol * scale
    shrink = radius * config.radius_shrink
    if predicted < -tol && hard_ok
        return Decision(false, NaN, shrink, "bad_prediction")
    end
    if abs(predicted) <= tol
        accepted = actual >= -tol
        return Decision(accepted, NaN, accepted ? radius : shrink, "negligible_prediction")
    end
    ratio = actual / predicted
    ratio < config.rho_accept && return Decision(false, ratio, shrink, "low_ratio")
    ratio >= config.rho_expand && return Decision(true, ratio, min(radius * config.radius_expand, config.radius_max), "")
    ratio < config.rho_shrink && return Decision(true, ratio, max(shrink, config.radius_min), "")
    return Decision(true, ratio, radius, "")
end
