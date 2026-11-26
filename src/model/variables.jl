# Variables of the user's model: values from `initial`, and the scales `S` of
# `x = x̄ + S δz`, declared with [`Scaled`](@ref) or passed to `solve`.

assign!(point, v::VariableRef, x::Real) = (point[index(v).value] = x; point)
function assign!(point, vs::AbstractArray{VariableRef}, xs::AbstractArray)
    size(vs) == size(xs) || throw(ArgumentError("initial value has size $(size(xs)), " *
                        "variable has size $(size(vs))"))
    for (v, x) in zip(vs, xs)
        assign!(point, v, x)
    end
    return point
end
function assign!(point, vs::AbstractArray{VariableRef}, x::Real)
    (foreach(v -> assign!(point, v, x), vs); point)
end

"""
    Scaled(s)

Declares the scale `S` of `x = x̄ + S δz` with the variable; the `scales` of [`solve`](@ref)
override it.

    @variable(model, x[1:2] in Scaled([2.0, 1.0]))   # an array the shape of the variables
    @variable(model, y in Scaled(3.0))
    @variable(model, z[i = 1:2], Scaled(s[i]))       # per element
    @variable(model, w[1:2], Scaled(7.0))
"""
struct Scaled{T}
    scale::T
    function Scaled(s)
        all(x -> isfinite(x) && x > 0, s) ||
            throw(ArgumentError("Scaled: scales must be positive and finite"))
        return new{typeof(s)}(s)
    end
end

struct ScaledVariable
    variable::ScalarVariable
    scale::Float64
end

function JuMP.build_variable(::Function, info::VariableInfo, t::Scaled{<:Real})
    return ScaledVariable(ScalarVariable(info), t.scale)
end
function JuMP.build_variable(::Function, v::ScalarVariable, t::Scaled{<:Real})
    return ScaledVariable(v, t.scale)
end
function JuMP.build_variable(
        error_fn::Function, vs::AbstractArray{<:ScalarVariable}, t::Scaled)
    t.scale isa Real ||
        size(t.scale) == size(vs) ||
        error_fn("Scaled: the scales have size $(size(t.scale)), " *
                 "the variables have size $(size(vs))")
    return ScaledVariable.(vs, t.scale)
end
function JuMP.add_variable(model::Model, v::ScaledVariable, name::String = "")
    x = add_variable(model, v.variable, name)
    push!(get!(() -> Pair[], model.ext, :scvx_scales), x => v.scale)
    return x
end
function JuMP.add_variable(model::Model, vs::AbstractArray{ScaledVariable}, names)
    return add_variable.(Ref(model), vs, names)
end

"""Scale `S` of every variable of `model` (`x = x̄ + S δz`): from `scales` (`var => s` or
`vars => s` or `vars => array`), else from [`Scaled`](@ref), else 1. Indexed by
`index(v).value`."""
function variable_scales(model::Model, scales = Dict())
    s = ones(num_variables(model))
    for (k, x) in Iterators.flatten((get(model.ext, :scvx_scales, Pair[]), scales))
        assign!(s, k, x)
    end
    all(x -> isfinite(x) && x > 0, s) ||
        throw(ArgumentError("scales must be positive and finite"))
    return s
end

"""Value of every variable of `model`: from `initial` (`var => x` or `vars => array`), else
`start_value`, else 0. Indexed by `index(v).value`."""
function initial_point(model::Model, initial = Dict())
    point = zeros(num_variables(model))
    for v in all_variables(model)
        s = start_value(v)
        s === nothing || (point[index(v).value] = s)
    end
    for (k, x) in initial
        assign!(point, k, x)
    end
    return point
end
