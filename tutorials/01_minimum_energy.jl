# # Minimum-energy double integrator
#
# This tutorial solves the simplest nontrivial optimal control problem with successive
# convexification (SCvx).
#
# ## The problem
#
# A point mass moves in one dimension under acceleration control:
#
# ```math
# \dot x = v, \qquad \dot v = u
# ```
#
# We want to drive it from ``z_0 = [0, 0]`` to ``z_N = [1, 0]`` in a fixed time ``T`` while
# minimising the control effort ``\sum_k u_k^2``.
#
# The dynamics are linear, so the problem is actually a convex QP. We solve it with SCvx
# anyway to show the whole pipeline: discretise, linearise, build a convex subproblem,
# iterate.
#
# ## Setup

using JuMP, SCvx, Clarabel, Plots, LaTeXStrings
default(; framestyle = :box, linewidth = 2, gridalpha = 0.15, legend = false,
    fontfamily = "Computer Modern", size = (640, 400))

# ## Discretisation
#
# We discretise the dynamics with RK4 over ``N`` steps of fixed size ``\Delta t``, holding
# the control constant on each step. The step is written generically in the element type:
# SCvx.jl differentiates it with ForwardDiff, so we never write a Jacobian.

f(z, u) = (z[2], u)

function rk4(z, u, Δt)
    k₁ = f(z, u)
    k₂ = f(z .+ Δt / 2 .* k₁, u)
    k₃ = f(z .+ Δt / 2 .* k₂, u)
    k₄ = f(z .+ Δt .* k₃, u)
    return z .+ Δt / 6 .* (k₁ .+ 2 .* k₂ .+ 2 .* k₃ .+ k₄)
end

N = 30
Δt = 0.1
T = N * Δt
z0 = [0.0, 0.0]
zN = [1.0, 0.0]
println("N = $N, Δt = $Δt, T = $T")

# ## Multiple-shooting constraint
#
# The discretised dynamics become one equality per arc, the *multiple-shooting* defect
#
# ```math
# r_k = z_{k+1} - \mathrm{RK4}(z_k, u_k) = 0 .
# ```
#
# Each defect is its own `NonlinearEquality` on the five numbers ``w = [z_k; u_k; z_{k+1}]``
# with two residuals. The Jacobians are then tiny and dense, and the subproblem stays sparse
# without declaring any structure. `inplace = true` lets the residual write into `r`.

function defect!(r, w, Δt)
    next = rk4((w[1], w[2]), w[3], Δt)
    r[1] = w[4] - next[1]
    r[2] = w[5] - next[2]
    return r
end
nothing #hide

# To supply the Jacobians yourself (here the constant ``\Phi`` and ``\Gamma`` of the RK4
# step), pass `jac! = (J, w) -> …` to `NonlinearEquality`.
#
# ## Problem assembly
#
# The problem is an ordinary JuMP model: the objective ``\sum_k u_k^2``, the boundary
# conditions, and the ``N`` defects, declared as the group `defect[1]`, …, `defect[N]`.

model = Model()
@variable(model, z[1:(N + 1), 1:2])
@variable(model, u[1:N])
@objective(model, Min, sum(u .^ 2))
@constraint(model, z[1, :] .== z0)
@constraint(model, z[N + 1, :] .== zN)
@constraint(model, defect[k = 1:N],
    [z[k, :]; u[k]; z[k + 1, :]] in
    NonlinearEquality((r, w) -> defect!(r, w, Δt), 5, 2; inplace = true));

# ## Solve
#
# We use `SCvxStar` (augmented-Lagrangian pricing) with a trust region that limits each step
# to ``0.5`` per variable. A straight-line initial guess is enough: the solver linearises,
# solves the convex subproblem, compares the predicted and actual improvement, and accepts
# the step or shrinks the region.

guess = hcat(range(z0[1], zN[1]; length = N + 1), zeros(N + 1))
result = solve(SCvxStar(; max_iterations = 100), model;
    trust = TrustRegion(z => 0.5, u => 0.5), optimizer = Clarabel.Optimizer,
    initial = Dict(z => guess, u => zeros(N)), attributes = ["max_threads" => 1])
@assert converged(result)

# ## Convergence
#
# `result.history` holds one record per trial: the merit at the reference, the constraint
# violation of the candidate, and the trust-region radius.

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
println("objective = ", result.evaluation.objective)
println("u ∈ [", minimum(U), ", ", maximum(U), "]")
@assert maximum(abs, Z[1, :] - z0) < 1e-6 && maximum(abs, Z[N + 1, :] - zN) < 1e-6

# ## State trajectory

plot(plot(t, Z[:, 1]; ylabel = L"x"), plot(t, Z[:, 2]; ylabel = L"v", xlabel = L"t");
    layout = (2, 1))

# ## Control trajectory
#
# The position follows a cubic, the velocity a parabola and the control a straight line: the
# continuous minimum-energy solution is
#
# ```math
# u(t) = \frac{6}{T^2} - \frac{12 t}{T^3},
# ```
#
# and the discrete control, held over each step, matches it at the middle of the steps up to
# the discretisation error.

uₐ(t) = 6 / T^2 - 12t / T^3
plot(t, [U; U[end]]; seriestype = :steppost, label = "SCvx", xlabel = L"t", ylabel = L"u",
    legend = :topright)
plot!(t, uₐ.(t); linestyle = :dash, label = "analytic")
hline!([0]; color = :gray, linewidth = 1, label = "")

#-

gap = maximum(abs, U .- uₐ.(t[1:N] .+ Δt / 2))
println("max |uₖ - u(tₖ + Δt/2)| = ", gap)
@assert gap < 1e-3
