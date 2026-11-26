# Nonlinear residuals as MOI sets living in the user's JuMP model:
#
#     @constraint(model, [x; y] in NonlinearEquality(f!, n, m))     # f(x, y) = 0
#
# The set carries its own workspace (values, residual, Jacobian, ForwardDiff cache), so
# evaluating and linearizing at a point does not allocate.

abstract type Mode end
struct Relaxed <: Mode end   # priced in the merit
struct Exact <: Mode end     # linearized model imposed as a hard constraint

"""
    Residual(f, n, m; inplace = false, jac! = nothing, scale = 1.0)

`f(x)` (or `f!(r, x)` if `inplace`) maps `n` physical values to `m` residuals and must be
generic in the element type (ForwardDiff). `jac!(J, x)` replaces ForwardDiff. `scale`
(positive, scalar or length `m`) divides the residual in the merit.
"""
struct Residual{F, JF, C}
    f!::F
    jac!::JF
    n::Int
    m::Int
    scale::Vector{Float64}
    x::Vector{Float64}    # point of the last `linearize!`
    r::Vector{Float64}    # residual there
    J::Matrix{Float64}    # Jacobian there
    dx::Vector{Float64}   # scratch for `model!`
    xe::Vector{Float64}   # point of the last `evaluate!`
    re::Vector{Float64}   # residual there
    cfg::C
end

struct Copying{F}
    f::F
end
(c::Copying)(r, x) = (r .= c.f(x); r)

function Residual(f, n::Integer, m::Integer; inplace = false, jac! = nothing, scale = 1.0)
    all(>(0), scale) || throw(ArgumentError("scale must be strictly positive"))
    length(scale) in (1, m) ||
        throw(ArgumentError("scale must be a scalar or have $m entries"))
    f! = inplace ? f : Copying(f)
    x, r = zeros(n), zeros(m)
    cfg = jac! === nothing ? ForwardDiff.JacobianConfig(f!, r, x) : nothing
    return Residual(f!, jac!, Int(n), Int(m), fill(1.0, m) .* scale, x,
        r, zeros(m, n), zeros(n), zeros(n), zeros(m), cfg)
end

"""Residual at `x` into the evaluation buffer `re` (returned)."""
function evaluate!(res::Residual, x::AbstractVector)
    copyto!(res.xe, x)
    res.f!(res.re, res.xe)
    return res.re
end

"""Residual and Jacobian at `x` into `r` and `J`; `x` becomes the linearization point."""
function linearize!(res::Residual, x::AbstractVector)
    copyto!(res.x, x)
    _jacobian!(res, res.jac!)
    return res
end
_jacobian!(res, ::Nothing) = ForwardDiff.jacobian!(res.J, res.f!, res.r, res.x, res.cfg)
function _jacobian!(res, jac!)
    res.f!(res.r, res.x)
    return jac!(res.J, res.x)
end

"""Scaled value at `x` of the first-order model around the last linearization, into `re`."""
function model!(res::Residual, x::AbstractVector)
    copyto!(res.re, res.r)
    mul!(res.re, res.J, res.dx .= x .- res.x, 1.0, 1.0)
    res.re ./= res.scale
    return res.re
end

abstract type NonlinearSet{M <: Mode} <: MOI.AbstractVectorSet end

"""`f(x) = 0`, see [`Residual`](@ref). `relax = false` imposes the linearization exactly."""
struct NonlinearEquality{M, R <: Residual} <: NonlinearSet{M}
    residual::R
end
"""`f(x) ≤ 0`, see [`Residual`](@ref). `relax = false` imposes the linearization exactly."""
struct NonlinearInequality{M, R <: Residual} <: NonlinearSet{M}
    residual::R
end

for S in (:NonlinearEquality, :NonlinearInequality)
    @eval function $S(f, n::Integer, m::Integer; relax::Bool = true, kw...)
        res = Residual(f, n, m; kw...)
        return $S{relax ? Relaxed : Exact, typeof(res)}(res)
    end
end

MOI.dimension(s::NonlinearSet) = s.residual.n
Base.copy(s::NonlinearSet) = s   # the workspace is shared with the copies of the model
# Priced by the solver, not by the backend: invisible to `primal_feasibility_report`.
MOI.Utilities.distance_to_set(::AbstractVector, ::NonlinearSet) = 0.0

ispriced(::NonlinearSet{Relaxed}) = true
ispriced(::NonlinearSet{Exact}) = false

"""Elementwise violation of a scaled residual."""
violation(::NonlinearEquality, r) = abs.(r)
violation(::NonlinearInequality, r) = max.(r, 0.0)

"""A nonlinear constraint of the model: reference, set and affine arguments."""
struct Term{S <: NonlinearSet, C, F}
    ref::C
    set::S
    func::F          # Vector{AffExpr} of native variables
end
Term(ref) = (o = constraint_object(ref); Term(ref, o.set, o.func))

"""Every nonlinear constraint of `model`."""
function nonlinear_terms(model::Model)
    terms = Term[]
    for (F, S) in list_of_constraint_types(model)
        S <: NonlinearSet || continue
        append!(terms, Term(c) for c in all_constraints(model, F, S))
    end
    return terms
end

"""
Values of the affine arguments of `t` at `point` (dense, indexed by variable index) into
`x`.
"""
function gather!(x::Vector{Float64}, t::Term, point::AbstractVector)
    for (i, e) in enumerate(t.func)
        x[i] = value(v -> point[index(v).value], e)
    end
    return x
end

"""
    parallel_for(f, n, threads)

Call `f(i)` for `i in 1:n` on at most `threads` threads (static schedule, contiguous
chunks); serially for `threads == 1`. The calls must be independent: the terms of a model
own their workspaces.
"""
function parallel_for(f, n::Integer, threads::Integer)
    threads >= 1 || throw(ArgumentError("threads must be at least 1, got $threads"))
    k = min(threads, Threads.nthreads(), n)
    if k <= 1
        for i in 1:n
            f(i)
        end
    else
        chunks = collect(Iterators.partition(1:n, cld(n, k)))
        Threads.@threads :static for c in chunks
            for i in c
                f(i)
            end
        end
    end
    return nothing
end
