# # Free dilation: minimum fuel with a moving mesh
#
# In tutorial 2 we solved the minimum-fuel double integrator on a **fixed** time grid: every
# arc had the same duration ``\Delta t_k = T/N``. A fixed grid can only switch at grid
# points; with ``N = 30`` the switching time ``t_1 \approx 0.293`` falls inside an arc, so
# that arc gets an intermediate control (``|u| \approx 0.81``) instead of a clean switch.
#
# What if the **mesh moves**? Instead of fixing ``\Delta t_k``, we optimise a per-arc
# dilation ``s_k`` with ``\Delta t_k = s_k \Delta\tau_k``, where ``\Delta\tau_k`` is a fixed
# normalised width. The solver can then shrink arcs around the switching points and stretch
# the coast, reaching the same bang-off-bang solution with far fewer nodes.
#
# ## The problem
#
# ```math
# \dot x = v, \qquad \dot v = u, \qquad |u| \le u_{\max}
# ```
#
# The same double integrator, boundary conditions ``z_0 = [0, 0] \to z_N = [1, 0]`` and
# total time ``T = 2``; this time we optimise both the controls ``u_k`` **and** the arc
# durations through ``s_k``.
#
# ### Augmenting the state
#
# With free dilation the fuel ``\sum_k |u_k| \Delta t_k`` multiplies the control by the (now
# variable) arc duration, which is not convex. We move it into the dynamics with a fuel
# accumulator ``f``, so that the objective is the final state ``f_N``, a linear function.
#
# ### Relaxing ``|u|``
#
# The obvious fuel dynamics ``\dot f = |u|`` have a kink at ``u = 0``, exactly where the
# optimal coast sits. SCvx linearises the dynamics around the current iterate, and at the
# kink that model is wrong on one side (slope ``-1`` where the truth is ``+1``): every step
# that pushes a coast control across zero is rejected, and the trust region collapses.
#
# Instead we add a slack control ``\sigma`` and **relax** the equality to a convex
# inequality:
#
# ```math
# \dot x = v, \qquad \dot v = u, \qquad \dot f = \sigma, \qquad |u| \le \sigma .
# ```
#
# - The dynamics are now smooth (linear in the controls), so their linearisation is exact.
# - The kink lives in ``|u| \le \sigma``, a convex constraint the subproblem handles
#   exactly.
# - The relaxation is lossless: an arc with ``\sigma > |u|`` burns fuel for nothing, so
#   minimising ``f_N`` drives ``\sigma = |u|`` at the optimum.
#
# ## Setup

using JuMP, SCvx, Clarabel, Plots, LaTeXStrings
using OrdinaryDiffEqTsit5, StaticArrays
default(; framestyle = :box, linewidth = 2, gridalpha = 0.15, legend = false,
    fontfamily = "Computer Modern", size = (640, 400))

# ## Dynamics and defect
#
# The augmented state is ``z = [x, v, f]`` and the control ``[u, \sigma]``. In the
# normalised time ``\tau`` the dynamics are scaled by the dilation,
# ``dz/d\tau = s\,(v, u, \sigma)``, so every arc is integrated over the same fixed
# ``\Delta\tau`` and the dilation is just another parameter of the ODE.

double_integrator_with_fuel(z, p, τ) = p.s * SA[z[2], p.u, p.σ]

N = 3
T = 2.0
uₘₐₓ = 2.0
Δτ = fill(1 / N, N)
println("N = $N, T = $T, uₘₐₓ = $uₘₐₓ")

# Bang-off-bang has three phases (burn, coast, burn), and each arc holds one constant
# control, so **3 arcs** is the minimum. The defect of arc ``k`` is a `NonlinearEquality` on
# ``w = [z_k; u_k; \sigma_k; s_k; z_{k+1}]``, nine numbers and three residuals.

function propagate(z, p, Δτ)
    prob = ODEProblem(double_integrator_with_fuel, z, (0.0, Δτ), p)
    sol = solve(prob, Tsit5(); abstol = 1e-12, reltol = 1e-12, save_everystep = false)
    return sol.u[end]
end

function defect!(r, w, Δτ)
    next = propagate(SA[w[1], w[2], w[3]], (u = w[4], σ = w[5], s = w[6]), Δτ)
    for i in 1:3
        r[i] = w[6 + i] - next[i]
    end
    return r
end
nothing #hide

# ## Problem assembly
#
# The objective is the final fuel ``f_N``. The relaxation ``|u| \le \sigma``, the control
# bound and the total time ``\sum_k s_k \Delta\tau_k = T`` are plain convex constraints.

model = Model()
@variable(model, z[1:(N + 1), 1:3])                # [x, v, f]
@variable(model, -uₘₐₓ <= u[1:N] <= uₘₐₓ)
@variable(model, σ[1:N])
@variable(model, s[1:N] >= 0.01)                    # positive dilation
@objective(model, Min, z[N + 1, 3])
@constraint(model, z[1, :] .== [0.0, 0.0, 0.0])
@constraint(model, z[N + 1, 1:2] .== [1.0, 0.0])
@constraint(model, σ .>= u)
@constraint(model, σ .>= -u)
@constraint(model, sum(s .* Δτ) == T)
@constraint(model, defect[k = 1:N],
    [z[k, :]; u[k]; σ[k]; s[k]; z[k + 1, :]] in
    NonlinearEquality((r, w) -> defect!(r, w, Δτ[k]), 9, 3; inplace = true));

# ## Solve
#
# We start from a guess that knows nothing about the answer: uniform arcs, zero control and
# the position interpolated linearly. The solver has to find the switching times itself.
#
# The default penalty schedule of `SCvxStar` (start at 1, double at each update) is enough.
# Much more aggressive schedules drive the weight so high that the accuracy of the convex
# solves, multiplied by the weight, swamps the predicted decrease near the solution.

guess = hcat(range(0.0, 1.0; length = N + 1), zeros(N + 1, 2))
result = solve(
    SCvxStar(; max_iterations = 200),
    model; trust = TrustRegion(z => 0.5, u => 0.5, σ => 0.5, s => 0.5),
    optimizer = Clarabel.Optimizer, attributes = ["max_threads" => 1],
    initial = Dict(z => guess, u => zeros(N), σ => zeros(N), s => fill(T, N)))
@assert converged(result)

# ## Convergence

h = result.history
trial = eachindex(h)
violation = [r.candidate === nothing ? NaN : max(r.candidate.max_violation, 1e-16)
             for r in h]
plot(plot(trial, [r.reference_merit for r in h]; ylabel = "merit"),
    plot(trial, violation; yscale = :log10, ylabel = "violation"),
    plot(trial, [r.radius for r in h]; yscale = :log10, ylabel = "radius",
        xlabel = "trial");
    layout = (3, 1), size = (640, 600), marker = :circle, markersize = 3)

# ## Results

Z = value(result, z)
U = value(result, u)
Σ = value(result, σ)
Δt = value(result, s) .* Δτ
t = [0; cumsum(Δt)]
println("u  = ", round.(U; digits = 4))
println("σ  = ", round.(Σ; digits = 4))
println("Δt = ", round.(Δt; digits = 4))
println("t  = ", round.(t; digits = 4))
println("fuel = ", Z[N + 1, 3], ", analytic fuel = ", 2uₘₐₓ * (1 - √2 / 2))

# With only 3 arcs the solution is exactly bang-off-bang, ``u = [+2, 0, -2]``, with
# ``\sigma = |u|`` (the relaxation is tight). From uniform arcs, the solver moved the mesh
# to the analytic durations: burn ``1 - \sqrt{2}/2 \approx 0.293``, coast
# ``\sqrt{2} \approx 1.414``, burn ``0.293``, so the switches land on
# ``t_1 \approx 0.293`` and ``t_2 \approx 1.707``.

@assert isapprox(U, [uₘₐₓ, 0, -uₘₐₓ]; atol = 1e-4) && isapprox(Σ, abs.(U); atol = 1e-4)
@assert isapprox(Δt, [1 - √2 / 2, √2, 1 - √2 / 2]; atol = 1e-4)
@assert isapprox(Z[N + 1, 3], 2uₘₐₓ * (1 - √2 / 2); atol = 1e-6)

# ## State and control trajectory
#
# Between the nodes the trajectory follows the dynamics, so we draw it from the integrator
# rather than joining the nodes with straight lines.

function arc(k)
    p = (u = U[k], σ = Σ[k], s = Δt[k] / Δτ[k])
    sol = solve(ODEProblem(double_integrator_with_fuel, SA[Z[k, :]...], (0.0, Δτ[k]), p),
        Tsit5(); saveat = Δτ[k] / 20)
    return t[k] .+ sol.t .* p.s, reduce(hcat, sol.u)'
end
arcs = map(arc, 1:N)
tt = reduce(vcat, first.(arcs))
zz = reduce(vcat, last.(arcs))
plot(plot(tt, zz[:, 1]; ylabel = L"x"), plot(tt, zz[:, 2]; ylabel = L"v", xlabel = L"t");
    layout = (2, 1))
scatter!(t, Z[:, 1]; subplot = 1, markersize = 4)
scatter!(t, Z[:, 2]; subplot = 2, markersize = 4)

#-

plot(t, [U; U[end]]; seriestype = :steppost, xlabel = L"t", ylabel = L"u")
hline!([uₘₐₓ, -uₘₐₓ]; color = :gray, linewidth = 1, linestyle = :dash)
hline!([0]; color = :gray, linewidth = 1, linestyle = :dot)

# ## Dilation profile
#
# The optimised arc durations show how the mesh moved: from three equal arcs
# (``\Delta t = 2/3``) to one arc per phase, with the arc boundaries exactly on the
# switching points.

bar(t[1:N] .+ Δt ./ 2, Δt; bar_width = 0.9 .* Δt, linewidth = 0, fillalpha = 0.8,
    xlabel = L"t", ylabel = L"\Delta t", xlims = (0, T), ylims = (0, 1.15maximum(Δt)))
hline!([T / N]; color = :gray, linewidth = 1, linestyle = :dash)
