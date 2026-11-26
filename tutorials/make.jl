# Build the tutorials: executed markdown (with figures) and notebooks in `build/`.
#
#     julia --project=tutorials -e 'using Pkg; Pkg.instantiate()'
#     julia --project=tutorials tutorials/make.jl
#
# Any error while executing a tutorial fails the build. The sources write math the
# Documenter way (``x`` inline, ```math blocks); the markdown output gets $x$ and $$ … $$,
# which GitHub and most viewers render (Literate already does this for the notebooks).
using Literate

ENV["GKSwstype"] = "100"   # headless GR for Plots

function dollar_math(s)
    s = replace(s, r"```math\n(.*?)\n```"s => s"$$\n\1\n$$")
    return replace(s, r"(?<!`)``(?!`)(.+?)(?<!`)``(?!`)" => s"$\1$")
end

out = joinpath(@__DIR__, "build")
for f in filter(f -> occursin(r"^\d.*\.jl$", f), readdir(@__DIR__))
    path = joinpath(@__DIR__, f)
    Literate.markdown(path, out; execute = true, flavor = Literate.CommonMarkFlavor(),
        postprocess = dollar_math)
    Literate.notebook(path, out; execute = false)
end
