# # Dubins car around a circular obstacle
#
# Steer a car from ``(0,0)`` to ``(0,2)`` in three seconds, facing along the positive
# ``y`` direction at both endpoints. A circular obstacle blocks the direct path. This
# example follows the problem from the
# [SCPToolbox workshop](https://github.com/UW-ACL/SCPToolbox_tutorial/blob/master/src/p3_dubin.ipynb).
# Here we transcribe it directly in JuMP with piecewise-constant controls.
#
# ## Dynamics and discretization
#
# The state is ``z=(x,y,\theta)`` and the controls are speed ``v`` and angular
# rate ``\omega``. Heading is measured from the positive ``y`` axis.
#
# ```math
# \dot z = (v\sin\theta,\ v\cos\theta,\ \omega).
# ```
#
# Hold each control constant for one interval. An RK4 step predicts the next state,
# and the difference between that prediction and the next node is a nonlinear equality.
# SCvx computes its Jacobian with ForwardDiff.

using JuMP, SCvx, Clarabel, Plots

car_dynamics(z, u) = [u[1] * sin(z[3]), u[1] * cos(z[3]), u[2]]

function car_step(z, u, dt)
    k1 = car_dynamics(z, u)
    k2 = car_dynamics(z + (dt / 2) * k1, u)
    k3 = car_dynamics(z + (dt / 2) * k2, u)
    k4 = car_dynamics(z + dt * k3, u)
    return z + (dt / 6) * (k1 + 2k2 + 2k3 + k4)
end

function defect(w, dt)
    return w[6:8] - car_step(w[1:3], w[4:5], dt)
end

# ## Model in JuMP
#
# Minimize the integrated squared control effort. The endpoint poses are affine
# constraints. To keep the position outside the obstacle, constrain
# ``r_{\mathrm{keep}}^2 - \|p-c\|_2^2 \le 0`` at each node. The extra clearance
# accounts for the half-width used in the workshop's point-car model.

N, T = 30, 3.0
dt = T / N
start, goal = [0.0, 0.0, 0.0], [0.0, 2.0, 0.0]
center, radius = [-0.1, 1.0], 0.35
keepout = radius + 0.05

m = Model()
@variable(m, z[1:(N + 1), 1:3])
@variable(m, u[1:N, 1:2])
@objective(m, Min, dt * sum(u .^ 2))
@constraint(m, z[1, :] .== start)
@constraint(m, z[end, :] .== goal)
@constraint(m, u[:, 1] .>= 0)
@constraint(m, dynamics[k = 1:N], [z[k, :]; u[k, :]; z[k + 1, :]] in
    NonlinearEquality(w -> defect(w, dt), 8, 3))
@constraint(m, obstacle[k = 1:(N + 1)], z[k, 1:2] in
    NonlinearInequality(p -> [keepout^2 - sum(abs2, p - center)], 2, 1))

# ## Initialize and solve
#
# A smooth lateral offset seeds the route to the right of the obstacle. Its tangent
# gives the initial heading, and the controls start at the average forward speed and
# zero turn rate. The initial states and controls do not need to satisfy the dynamics.

s = range(0.0, 1.0; length = N + 1)
offset = 0.45
guess = hcat(offset .* sinpi.(s).^2, 2 .* s,
    atan.(offset * π .* sinpi.(2 .* s), 2))
controls = hcat(fill(2 / T, N), zeros(N))
solver = SCvxL1(; penalty = 100.0, max_iterations = 100,
    logger = Logger(devnull; level = SILENT))
result = solve(solver, m; trust = TrustRegion(z => 1.0, u => 1.0),
    optimizer = Clarabel.Optimizer, initial = Dict(z => guess, u => controls))

@assert converged(result) result.status
Z, U = value(result, z), value(result, u)

# ## Roll out the controls
#
# Node constraints only check the mesh. Reintegrate the optimized controls on a finer
# grid to check the endpoint and measure the sampled clearance from the physical obstacle.
# This checks the result on a finer mesh, without certifying continuous-time clearance.

substeps = 10
rollout = zeros(N * substeps + 1, 3)
rollout[1, :] = start
for k in 1:N, j in 1:substeps
    i = (k - 1) * substeps + j
    rollout[i + 1, :] = car_step(rollout[i, :], U[k, :], dt / substeps)
end

terminal_error = maximum(abs, rollout[end, :] - goal)
clearance = minimum(hypot(rollout[i, 1] - center[1], rollout[i, 2] - center[2]) - radius
    for i in axes(rollout, 1))
@assert terminal_error < 1e-4
@assert clearance > 0
(; terminal_error, clearance)

# ## Plot the trajectory
#
# The solid curve is the rollout, dots are the optimized nodes, and the dashed line
# marks the inflated keep-out boundary.

angles = range(0, 2π; length = 200)
disk(r) = (center[1] .+ r .* cos.(angles), center[2] .+ r .* sin.(angles))
style = (; background_color = "#ffffff", background_color_inside = "#ffffff",
    foreground_color = "#333333", gridalpha = 0.15, framestyle = :box, fontfamily = "sans-serif")
plot(disk(radius)...; style..., seriestype = :shape, fillcolor = "#bfbfbf",
    fillalpha = 0.24, linecolor = "#777777", label = "Obstacle", aspect_ratio = :equal,
    xlabel = "x", ylabel = "y", size = (620, 480), legend = :outerright)
plot!(disk(keepout)...; color = "#777777", linestyle = :dash, label = "Keep-out boundary")
plot!(rollout[:, 1], rollout[:, 2]; color = "#344a5a", linewidth = 2, label = "Rollout")
scatter!(Z[:, 1], Z[:, 2]; markercolor = "#344a5a", markerstrokewidth = 0,
    markersize = 2, label = "Mesh nodes")

# ## Animate the maneuver
#
# The car's nose follows the simulated heading. The trail shows the part of the
# rollout completed so far.
#
# ![Animated Dubins car following the planned path around the obstacle](dubins_car.gif)

body_x = [-0.045, 0.045, 0.045, 0.0, -0.045] #hide
body_y = [-0.075, -0.075, 0.045, 0.105, 0.045] #hide
animation = @animate for i in 1:5:size(rollout, 1) #hide
    x, y, heading = rollout[i, :] #hide
    sine, cosine = sincos(heading) #hide
    plot(disk(radius)...; style..., seriestype = :shape, fillcolor = "#bfbfbf", #hide
        fillalpha = 0.24, linecolor = "#777777", #hide
        aspect_ratio = :equal, xlims = (-0.65, 0.85), ylims = (-0.15, 2.2), #hide
        xlabel = "x", ylabel = "y", legend = false, size = (480, 520)) #hide
    plot!(disk(keepout)...; color = "#777777", linestyle = :dash) #hide
    plot!(rollout[1:i, 1], rollout[1:i, 2]; color = "#344a5a", linewidth = 2) #hide
    plot!(x .+ cosine .* body_x .+ sine .* body_y, #hide
        y .- sine .* body_x .+ cosine .* body_y; seriestype = :shape, fillcolor = "#344a5a", linecolor = "#344a5a") #hide
end #hide
gif(animation, "dubins_car.gif"; fps = 20, show_msg = false) #hide
nothing #hide
