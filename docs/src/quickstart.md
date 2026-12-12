# Quick start

## Installation

SCvx requires Julia 1.10 or later. Install it from GitHub in your Julia environment.

```julia
using Pkg
Pkg.add(url = "https://github.com/andreapasquale94/SCvx.jl.git")
```

## Solve a constrained problem

Install the example dependencies with `Pkg.add(["JuMP", "Clarabel"])`.

```@example quickstart
using JuMP, SCvx, Clarabel

# minimize |x - (2, 0)|² on the unit circle, with x₂ ≤ 0.4
m = Model()
@variable(m, x[1:2])
@objective(m, Min, (x[1] - 2)^2 + x[2]^2)
@constraint(m, x[2] <= 0.4)
@constraint(m, circle, x in NonlinearEquality(v -> [v' * v - 1], 2, 1))

initial = [1.0, 0.3]
result = solve(SCvxStar(max_iterations = 100, logger = Logger(devnull; level = SILENT)), m;
               trust = TrustRegion(x => 1.0), optimizer = Clarabel.Optimizer,
               initial = Dict(x => initial), scales = Dict(x => [2.0, 1.0]))

@assert converged(result)
value(result, x)
```

Use `multiplier(result, circle)` to read the augmented-Lagrangian multiplier.

The model you pass is never modified.

## See the geometry and the solve

The objective is squared distance to `(2, 0)`. The feasible set is the arc of
the unit circle at or below `x₂ = 0.4`. Its closest point to the target is
`(1, 0)`. The red shading marks the half-plane excluded by the inequality,
and the highlighted arc is the feasible set.

![Zoomed view of the feasible arc, the shaded excluded half-plane, the initial guess, and the solution](quickstart_geometry.png)

The animation zooms in on the initial guess and follows the accepted iterates
in `result.history` to the solution.

![Animation of the accepted SCvx iterates approaching the solution](quickstart_history.gif)

```@example quickstart
indices = [JuMP.index(variable).value for variable in x]
accepted = filter(record -> record.trial == SCvx.ACCEPTED, result.history)
points = vcat([initial], [record.candidate.point[indices] for record in accepted])
@assert last(points) ≈ value(result, x) # hide

using Plots # hide
lipari = cgrad(:lipari) # hide
arc_color, trace_color = lipari[0.24], lipari[0.62] # hide
cutoff = asin(0.4) # hide
circle_angles = range(0, 2π; length = 360) # hide
arc_angles = range(π - cutoff, 2π + cutoff; length = 320) # hide
xs, ys = first.(points), last.(points) # hide
xlo, xhi = minimum(xs) - 0.1, maximum(xs) + 0.1 # hide
ylo, yhi = minimum(ys) - 0.08, max(maximum(ys), 0.4) + 0.08 # hide
function geometry(; kwargs...) # hide
    excluded = Shape([xlo, xhi, xhi, xlo], [0.4, 0.4, yhi, yhi]) # hide
    figure = plot(excluded; fillcolor = :firebrick, fillalpha = 0.17, linealpha = 0, # hide
        framestyle = :box, aspect_ratio = :equal, gridalpha = 0.13, # hide
        xlims = (xlo, xhi), ylims = (ylo, yhi), xlabel = "x₁", ylabel = "x₂", # hide
        label = "x₂ > 0.4", kwargs...) # hide
    plot!(figure, cos.(circle_angles), sin.(circle_angles); # hide
        linecolor = :black, linealpha = 0.35, linestyle = :dot, label = "") # hide
    plot!(figure, cos.(arc_angles), sin.(arc_angles); # hide
        linecolor = arc_color, linewidth = 2.5, label = "Feasible arc") # hide
    hline!(figure, [0.4]; linecolor = :firebrick, linealpha = 0.55, linestyle = :dash, label = "") # hide
    return figure # hide
end # hide

figure = geometry(; size = (540, 480), legend = :outertop, legend_column = 2) # hide
scatter!(figure, [initial[1]], [initial[2]]; markercolor = trace_color, label = "Initial guess") # hide
scatter!(figure, [points[end][1]], [points[end][2]]; markercolor = arc_color, label = "Solution") # hide
savefig(figure, "quickstart_geometry.png") # hide

animation = @animate for i in [fill(1, 3); 1:length(points); fill(length(points), 6)] # hide
    title = i == 1 ? "Initial guess" : i == length(points) ? "Solution" : # hide
            "Accepted trial $(accepted[i - 1].iteration)" # hide
    frame = geometry(; size = (470, 450), legend = false, title) # hide
    plot!(frame, xs[1:i], ys[1:i]; linecolor = trace_color, linewidth = 2) # hide
    scatter!(frame, [xs[i]], [ys[i]]; markercolor = trace_color, markersize = 6) # hide
end # hide
gif(animation, "quickstart_history.gif"; fps = 4, show_msg = false) # hide
nothing # hide
```
