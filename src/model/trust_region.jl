"""
    TrustRegion(z => size, …; norm = Inf)

`norm((x - x̄) ./ size) ≤ radius` over the listed variables: `size` (a positive scalar or
array per entry) is the physical move per unit radius, whatever the scales. In the scaled
steps (`x = x̄ + S δz`) it is `norm(S δz ./ size)`. Unlisted variables are free. The norm
(1, 2 or `Inf`) is a type parameter.
"""
struct TrustRegion{N}
    vars::Vector{VariableRef}
    idx::Vector{Int}
    weight::Vector{Float64}
end

function TrustRegion(pairs::Pair...; norm = Inf)
    norm in (1, 2, Inf) || throw(ArgumentError("norm must be 1, 2 or Inf"))
    vars, weight = VariableRef[], Float64[]
    for (k, s) in pairs
        vs = k isa VariableRef ? [k] : vec(collect(k))
        ss = s isa Number ? fill(Float64(s), length(vs)) : Float64.(vec(collect(s)))
        length(ss) == length(vs) ||
            throw(ArgumentError("trust region size does not match the variable"))
        all(x -> isfinite(x) && x > 0, ss) ||
            throw(ArgumentError("trust region sizes must be positive and finite"))
        append!(vars, vs)
        append!(weight, inv.(ss))
    end
    return TrustRegion{Float64(norm)}(vars, [index(v).value for v in vars], weight)
end

"""
Norm of the physical step `dx = S δz` (indexed by variable index) in the region metric (NaN
if empty).
"""
function step_norm(t::TrustRegion{N}, dx) where {N}
    isempty(t.idx) && return NaN
    return LinearAlgebra.norm((dx[i] * w for (i, w) in zip(t.idx, t.weight)), N)
end

"""Add the region to the working `model`, whose variables are the steps `dz` (`dz[i]` is the
step of the variable with index `i`, whose scale is `scale[i]`)."""
function add_region!(model::Model, t::TrustRegion, dz, rho::VariableRef, scale)
    isempty(t.idx) && return
    d = [dz[i] * (scale[i] * w) for (i, w) in zip(t.idx, t.weight)]
    return bound!(model, t, d, rho)
end

function bound!(model, ::TrustRegion{Inf}, d, rho)
    @constraint(model, d .<= rho)
    @constraint(model, -rho .<= d)
end
function bound!(model, ::TrustRegion{2.0}, d, rho)
    @constraint(model, [rho; d] in SecondOrderCone())
end
function bound!(model, ::TrustRegion{1.0}, d, rho)
    @constraint(model, [rho; d] in MOI.NormOneCone(1 + length(d)))
end
