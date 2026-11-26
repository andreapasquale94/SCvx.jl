# # Minimum-fuel double integrator
#
# The same double integrator as tutorial 1, with a different objective: minimise the total
# fuel ``\sum_k |u_k|`` subject to a bound on the acceleration, ``|u_k| \le u_{\max}``. This
# is the minimum-fuel problem; it appears everywhere from spacecraft trajectory design to
# electric vehicle energy management.
#
# The objective ``\sum_k |u_k|`` is convex but non-smooth, and the control bound is a box.
# Neither needs linearising, so the problem is still convex, but its solution is
# qualitatively different from the minimum-energy one: the optimal control is
# *bang-off-bang*, spending fuel only at the beginning and at the end of the trajectory.
#
# This tutorial also replaces the hand-written RK4 step of tutorial 1 with an ODE solver:
# we write only the dynamics, propagate them with `Tsit5` from OrdinaryDiffEq, and SCvx.jl
# differentiates through the propagation with ForwardDiff.
#
# ## The problem
#
# ```math
# \dot x = v, \qquad \dot v = u, \qquad |u| \le u_{\max}
# ```
#
# Drive the mass from ``z_0 = [0, 0]`` to ``z_N = [1, 0]`` in a fixed time ``T`` while
# minimising ``\sum_k |u_k|``.
#
# ## Setup

using JuMP, SCvx, Clarabel, Plots, LaTeXStrings
using OrdinaryDiffEqTsit5, StaticArrays
default(; framestyle = :box, linewidth = 2, gridalpha = 0.15, legend = false,
    fontfamily = "Computer Modern", size = (640, 400))

# ## Dynamics
#
# The dynamics are an ordinary out-of-place ODE right-hand side, with the control held
# constant over each step and passed as the parameter `p`. Static vectors keep the
# propagation free of allocations.

double_integrator(z, u, t) = SA[z[2], u]

N = 30
T = 2.0
Δt = T / N
z0 = [0.0, 0.0]
zN = [1.0, 0.0]
uₘₐₓ = 2.0
println("N = $N, T = $T, uₘₐₓ = $uₘₐₓ")

# ## Shooting defect
#
# One step propagates ``z_k`` over ``\Delta t`` under ``u_k``; the defect is the gap to the
# next node, ``r_k = z_{k+1} - \varphi(z_k, u_k)``, a `NonlinearEquality` on
# ``w = [z_k; u_k; z_{k+1}]``. Nothing in it is specific to Tsit5: ForwardDiff pushes dual
# numbers through the solver, so the Jacobians of the propagation come for free.

function propagate(z, u, Δt)
    prob = ODEProblem(double_integrator, z, (0.0, Δt), u)
    sol = solve(prob, Tsit5(); abstol = 1e-12, reltol = 1e-12, save_everystep = false)
    return sol.u[end]
end

function defect!(r, w, Δt)
    next = propagate(SA[w[1], w[2]], w[3], Δt)
    r[1] = w[4] - next[1]
    r[2] = w[5] - next[2]
    return r
end
nothing #hide

# ## Problem assembly
#
# Two pieces differ from the minimum-energy tutorial:
#
# - **Objective**: ``\sum_k |u_k|``, the epigraph of an L1 norm: `fuel` ``\ge \|u\|_1``.
# - **Control bound**: ``|u_k| \le u_{\max}``, plain variable bounds.

model = Model()
@variable(model, z[1:(N + 1), 1:2])
@variable(model, -uₘₐₓ <= u[1:N] <= uₘₐₓ)
@variable(model, fuel)
@constraint(model, [fuel; u] in MOI.NormOneCone(N + 1))
@objective(model, Min, fuel)
@constraint(model, z[1, :] .== z0)
@constraint(model, z[N + 1, :] .== zN)
@constraint(model, defect[k = 1:N],
    [z[k, :]; u[k]; z[k + 1, :]] in
    NonlinearEquality((r, w) -> defect!(r, w, Δt), 5, 2; inplace = true));

# ## Solve
#
# The same solver, trust region and straight-line guess as tutorial 1.

guess = hcat(range(z0[1], zN[1]; length = N + 1), zeros(N + 1))
result = solve(SCvxStar(; max_iterations = 100), model;
    trust = TrustRegion(z => 0.5, u => 0.5), optimizer = Clarabel.Optimizer,
    initial = Dict(z => guess, u => zeros(N)), attributes = ["max_threads" => 1])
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
t = (0:N) .* Δt
println("z0 = ", Z[1, :])
println("zN = ", Z[N + 1, :])
println("u ∈ [", minimum(U), ", ", maximum(U), "]")
println("fuel Σ|uₖ| = ", sum(abs, U))
@assert maximum(abs, Z[1, :] - z0) < 1e-6 && maximum(abs, Z[N + 1, :] - zN) < 1e-6

# ## State trajectory

plot(plot(t, Z[:, 1]; ylabel = L"x"), plot(t, Z[:, 2]; ylabel = L"v", xlabel = L"t");
    layout = (2, 1))

# ## Control trajectory

plot(t, [U; U[end]]; seriestype = :steppost, xlabel = L"t", ylabel = L"u")
hline!([uₘₐₓ, -uₘₐₓ]; color = :gray, linewidth = 1, linestyle = :dash)
hline!([0]; color = :gray, linewidth = 1, linestyle = :dot)

# The control is *bang-off-bang*: full acceleration at the start, a coast with ``u = 0`` in
# the middle, full deceleration at the end; the dashed lines mark ``\pm u_{\max}``. Compare
# it with the smooth linear control of the minimum-energy solution: minimising fuel produces
# a fundamentally different, sparse control.
#
# In continuous time the mass accelerates for ``\tau`` with
# ``u_{\max} \tau (T - \tau) = 1``, so ``\tau = T/2 - \sqrt{T^2/4 - 1/u_{\max}}`` and the
# fuel is ``2 u_{\max} \tau``. The discrete problem cannot switch inside a step, so it
# spends slightly more:

τ = T / 2 - sqrt(T^2 / 4 - 1 / uₘₐₓ)
println("continuous fuel = ", 2uₘₐₓ * τ, ", discrete fuel = ", Δt * sum(abs, U))
@assert 0 <= Δt * sum(abs, U) - 2uₘₐₓ * τ < 1e-2
