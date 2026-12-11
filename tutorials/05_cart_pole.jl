# # Cart-pole swing-up
#
# Swing a hanging pole upright by moving the cart underneath it. The actuator applies
# a horizontal force to the cart. The pole responds through the coupled dynamics.
# The cart starts and finishes at the center of the rail, and both bodies are at rest
# at the endpoints.
#
# ## Dynamics
#
# The state is ``z=(x,\theta,\dot x,\dot\theta)``, with ``\theta=0`` upright
# and ``\theta=\pi`` hanging down. We model the pole as a point mass at distance
# ``\ell`` from a frictionless pivot. Eliminating the angular acceleration from
# the coupled equations gives
#
# ```math
# \ddot x = \frac{F + m\sin\theta(\ell\dot\theta^2-g\cos\theta)}
#                  {M+m\sin^2\theta},\qquad
# \ddot\theta = \frac{g\sin\theta-\ddot x\cos\theta}{\ell}.
# ```
#
# Hold the force constant over each interval and use four RK4 substeps to predict the
# next state. Integration accuracy matters because the upright equilibrium is unstable.

using JuMP, SCvx, Clarabel, Plots

function cartpole(z, force)
    cart_mass, pole_mass, length, gravity = 1.0, 0.2, 0.5, 9.81
    _, angle, speed, angular_speed = z
    sine, cosine = sincos(angle)
    acceleration = (force + pole_mass * sine * (length * angular_speed^2 - gravity * cosine)) /
                   (cart_mass + pole_mass * sine^2)
    angular_acceleration = (gravity * sine - acceleration * cosine) / length
    return [speed, angular_speed, acceleration, angular_acceleration]
end

function cartpole_step(z, force, dt)
    k1 = cartpole(z, force)
    k2 = cartpole(z + dt / 2 * k1, force)
    k3 = cartpole(z + dt / 2 * k2, force)
    k4 = cartpole(z + dt * k3, force)
    return z + dt / 6 * (k1 + 2k2 + 2k3 + k4)
end

# ## Transcribe the swing-up
#
# Minimize integrated squared force over 2.5 seconds. The force, rail, and
# endpoint constraints are affine. Each interval contributes one nonlinear
# dynamics defect, with a Jacobian computed by ForwardDiff.

N, T = 60, 2.5
dt = T / N
rail, force_limit = 0.8, 15.0
start, goal = [0.0, π, 0.0, 0.0], zeros(4)

m = Model()
@variable(m, z[1:(N + 1), 1:4])
@variable(m, -force_limit <= force[1:N] <= force_limit)
@objective(m, Min, dt * sum(force .^ 2))
@constraint(m, -rail .<= z[:, 1] .<= rail)
@constraint(m, z[1, :] .== start)
@constraint(m, z[end, :] .== goal)

function defect(w)
    next = w[1:4]
    for _ in 1:4
        next = cartpole_step(next, w[5], dt / 4)
    end
    return w[6:9] - next
end
@constraint(m, dynamics[k = 1:N], [z[k, :]; force[k]; z[k + 1, :]] in
    NonlinearEquality(defect, 9, 4))
nothing #hide

# ## Initialize and solve
#
# A smooth angle profile seeds the direction of the swing. The cart position
# and force start at zero. This guess satisfies the endpoint poses but has
# dynamics defects, which the augmented Lagrangian prices during the solve.

s = range(0.0, 1.0; length = N + 1)
angle_guess = π .* (1 .- 3 .* s.^2 .+ 2 .* s.^3)
angular_speed_guess = 6π / T .* (s.^2 .- s)
guess = hcat(zeros(N + 1), angle_guess, zeros(N + 1), angular_speed_guess)
solver = SCvxStar(; max_iterations = 350, logger = Logger(devnull; level = SILENT))
result = solve(solver, m; optimizer = Clarabel.Optimizer,
    trust = TrustRegion(z => 1.0, force => 5.0), initial = Dict(z => guess))

@assert converged(result) result.status
Z, F = value(result, z), value(result, force)
nothing #hide

# ## Check the maneuver on a finer grid
#
# Roll out the piecewise-constant forces from the original initial state. Compare
# the endpoint with the target and the largest sampled cart displacement with
# the rail limit.

substeps = 10
rollout = zeros(N * substeps + 1, 4)
rollout[1, :] = start
for k in 1:N, j in 1:substeps
    i = (k - 1) * substeps + j
    rollout[i + 1, :] = cartpole_step(rollout[i, :], F[k], dt / substeps)
end
terminal_error = maximum(abs, rollout[end, :] - goal)
rail_excursion = maximum(abs, rollout[:, 1])
@assert terminal_error < 5e-3 terminal_error
@assert rail_excursion <= rail + 1e-3 rail_excursion
(; terminal_error, rail_excursion)

# ## Plot the swing-up
#
# ![Cart position, pole angle, and motor force over time](cart_pole_profiles.png)

t = range(0, T; length = N + 1)
style = (; background_color = "#ffffff", background_color_inside = "#ffffff",
    foreground_color = "#333333", gridalpha = 0.15, framestyle = :box, fontfamily = "sans-serif",
    linewidth = 2, legend = false)
position_plot = plot(t, Z[:, 1]; style..., color = "#344a5a", ylabel = "Cart (m)",
    ylims = (-1.0, 1.0), yticks = [-rail, 0, rail])
hline!(position_plot, [-rail, rail]; color = "#adadad", linestyle = :dash, linewidth = 1)
angle_plot = plot(t, rad2deg.(Z[:, 2]); style..., color = "#344a5a", ylabel = "Pole (°)")
force_plot = plot(t, [F; F[end]]; style..., color = "#344a5a", seriestype = :steppost,
    xlabel = "Time (s)", ylabel = "Force (N)", ylims = (-18, 18),
    yticks = [-force_limit, 0, force_limit])
hline!(force_plot, [-force_limit, force_limit]; color = "#adadad", linestyle = :dash, linewidth = 1)
profiles = plot(position_plot, angle_plot, force_plot; layout = (3, 1),
    link = :x, size = (660, 570), background_color = "#ffffff")
savefig(profiles, "cart_pole_profiles.png")
nothing

# ## Animate the swing-up
#
# The cart carries the pivot along the rail. The arm is drawn from the pivot to
# the modeled point mass.
#
# ![Animated cart and pole moving from the hanging equilibrium to upright](cart_pole.gif)

pole_length = 0.5 #hide
animation = @animate for i in 1:12:size(rollout, 1) #hide
    x, angle = rollout[i, 1:2] #hide
    sine, cosine = sincos(angle) #hide
    tip_x, tip_y = x + pole_length * sine, pole_length * cosine #hide
    plot([-rail, rail], [-0.1, -0.1]; style..., color = "#777777", #hide
        aspect_ratio = :equal, xlims = (-1.05, 1.05), ylims = (-0.65, 0.65), #hide
        xlabel = "Cart position (m)", yticks = false, size = (520, 340)) #hide
    plot!(x .+ [-0.12, 0.12, 0.12, -0.12], [-0.1, -0.1, 0.0, 0.0]; #hide
        seriestype = :shape, fillcolor = "#344a5a", linecolor = "#344a5a") #hide
    plot!([x, tip_x], [0.0, tip_y]; color = "#344a5a", linewidth = 3) #hide
    scatter!([tip_x], [tip_y]; markercolor = "#344a5a", markerstrokewidth = 0, markersize = 6) #hide
end #hide
gif(animation, "cart_pole.gif"; fps = 20, show_msg = false) #hide
nothing #hide
