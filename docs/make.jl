using Documenter, Literate, SCvx
using JuMP

ENV["GKSwstype"] = "100" # Run GR without a display.

const REPO = "github.com/andreapasquale94/SCvx.jl"
const TUTORIALS = [
    "Minimum energy" => "01_minimum_energy",
    "Minimum fuel" => "02_minimum_fuel",
    "Free final time" => "03_free_dilation",
    "Dubins car" => "04_dubins_car",
    "Cart-pole swing-up" => "05_cart_pole",
    "Earth–Mars transfer" => "06_earth_mars",
    "Rocket landing" => "07_rocket_landing",
    "Mars aerobraking" => "08_mars_aerobraking",
]

tutorial_dir = joinpath(@__DIR__, "..", "tutorials")
generated = joinpath(@__DIR__, "src", "tutorials")
mkpath(generated)
for (_, name) in TUTORIALS
    source = joinpath(tutorial_dir, name * ".jl")
    cp(source, joinpath(generated, basename(source)); force = true)
    Literate.markdown(source, generated; execute = true, credit = false,
        preprocess = content -> replace(content, r"^# # .*" =>
            heading -> heading * "\n#\n# [Download Julia source](./$name.jl)"; count = 1))
end

makedocs(;
    sitename = "SCvx.jl",
    modules = [SCvx],
    checkdocs = :none,
    format = Documenter.HTML(;
        canonical = "https://andreapasquale94.github.io/SCvx.jl/",
        prettyurls = get(ENV, "CI", "") == "true",
        assets = ["assets/style.css"],
        repolink = "https://$REPO",
        edit_link = "main",
    ),
    pages = [
        "Home" => "index.md",
        "Quick start" => "quickstart.md",
        "Tutorials" => [title => "tutorials/$name.md" for (title, name) in TUTORIALS],
        "API reference" => "api.md",
    ],
)
