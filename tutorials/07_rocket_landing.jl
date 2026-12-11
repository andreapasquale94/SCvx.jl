# # Lunar rocket landing
#
# Guide a lander from a descending, tilted state to a soft touchdown in a
# vertical plane. The engine is gimbaled, so the same thrust that translates
# the lander also rotates it. The optimization chooses the touchdown time
# and minimizes propellant consumption.
#
# The model and starting conditions follow the
# [SCPToolbox workshop](https://github.com/UW-ACL/SCPToolbox_tutorial/blob/535fa41cf2fb65506225d77fb9f6e74de9257045/src/p4_rocket_solutions.ipynb).
# We formulate the landing in JuMP and use SCvxStar to solve the shooting
# problem with ForwardDiff Jacobians.

using JuMP, SCvx, Clarabel, OrdinaryDiffEqTsit5, StaticArrays, LinearAlgebra, Plots

# ## Dynamics and scaling
#
# The physical state is ``(x,y,v_x,v_y,\theta,\omega,m)``. The attitude
# ``\theta`` is measured from the upward vertical, and the engine
# gimbals through ``\delta`` relative to the body. With thrust magnitude
# ``T``, lever arm ``L``, inertia ``J``, and exhaust speed ``v_e``,
# the dynamics are
#
# ```math
# \begin{aligned}
# \dot x &= v_x, & \dot y &= v_y, \\
# \dot v_x &= -\frac{T}{m}\sin(\theta+\delta), &
# \dot v_y &= \frac{T}{m}\cos(\theta+\delta)-g, \\
# \dot\theta &= \omega, &
# \dot\omega &= -\frac{LT}{J}\sin\delta, &
# \dot m &= -\frac{T}{v_e}.
# \end{aligned}
# ```
#
# Divide each state by a characteristic scale so the solver works with
# numbers of order one. Store thrust as a fraction of its upper bound and
# keep both angles in radians.

const GRAVITY = 1.625
const WET_MASS = 25_000.0
const LEVER_ARM = 0.5
const INERTIA = 100_000.0
const EXHAUST_SPEED = 370.0 * 9.807
const THRUST_MIN = 20_000.0
const THRUST_MAX = 80_000.0
const GIMBAL_LIMIT = deg2rad(10.0)
const TIME_SCALE = 60.0
const STATE_SCALE = SA[1000.0, 1000.0, 25.0, 25.0, 1.0, 0.05, WET_MASS]

const INITIAL = SA[500.0, 1400.0, 80 / 3.6, -100 / 3.6, deg2rad(-30.0), 0.0, WET_MASS] ./
    STATE_SCALE

function landing_dynamics(z, u)
    vx, vy = z[3:4] .* STATE_SCALE[3:4]
    θ, ω, m = z[5:7] .* STATE_SCALE[5:7]
    T, δ = THRUST_MAX * u[1], u[2]
    s, c = sincos(θ + δ)
    return SA[vx, vy, -T / m * s, T / m * c - GRAVITY, ω,
        -LEVER_ARM * T / INERTIA * sin(δ), -T / EXHAUST_SPEED] ./ STATE_SCALE
end

# ## First-order hold and free touchdown time
#
# Use a uniform mesh in normalized time. The duration of one interval is
# ``h=t_f/N``, where ``t_f`` is a decision variable. Within each interval,
# linearly interpolate the thrust fraction and gimbal angle. Because their
# bounds are intervals, nodal feasibility also keeps the interpolated
# control inside those bounds.
#
# ```math
# u(\tau)=(1-\tau)u_k+\tau u_{k+1},\qquad
# \frac{dz}{d\tau}=h f(z,u(\tau)),\qquad 0\le\tau\le1.
# ```
#
# Tsit5 integrates each interval on ``[0,1]``. During optimization,
# the integrator takes a fixed number of substeps, giving ForwardDiff a
# consistent sequence of operations to differentiate.

function landing_rhs(z, data, τ)
    left, right, h = data
    u = (1 - τ) * left + τ * right
    return h * landing_dynamics(z, u)
end

function landing_step(z, left, right, h; substeps = 3)
    problem = ODEProblem(landing_rhs, z, (0.0, 1.0), (left, right, h))
    result = solve(problem, Tsit5(); adaptive = false, dt = 1 / substeps,
        save_everystep = false, save_start = false)
    return result.u[end]
end

function landing_defect(w, N)
    z = SVector{7}(w[1:7])
    left, right = SVector{2}(w[8:9]), SVector{2}(w[10:11])
    h = TIME_SCALE * w[19] / N
    return SVector{7}(w[12:18]) - landing_step(z, left, right, h)
end

# ## Formulate the landing in JuMP
#
# The 45° glideslope requires ``y\ge|x|``. Two affine inequalities
# enforce it at every mesh node. Fix the initial state and land at the
# origin, upright and at rest. Leave the final mass free and minimize the
# fraction of mass spent, ``1-m_f/m_0``.
#
# This example searches touchdown times up to 120 seconds. The mass
# lower bound is the mass left after 120 seconds at maximum thrust, so
# it stays positive without imposing an additional fuel budget.

N = 40
max_time = 120.0
min_mass_fraction = 1 - THRUST_MAX * max_time / (EXHAUST_SPEED * WET_MASS)
model = Model()
@variable(model, z[1:(N + 1), 1:7])
@variable(model, THRUST_MIN / THRUST_MAX <= thrust[1:(N + 1)] <= 1)
@variable(model, -GIMBAL_LIMIT <= gimbal[1:(N + 1)] <= GIMBAL_LIMIT)
@variable(model, 0 <= duration <= max_time / TIME_SCALE)
@constraint(model, min_mass_fraction .<= z[:, 7] .<= 1)
@constraint(model, z[1, :] .== INITIAL)
@constraint(model, z[end, 1:6] .== 0)
@constraint(model, z[:, 2] .>= z[:, 1])
@constraint(model, z[:, 2] .>= -z[:, 1])
@constraint(model, defects[k = 1:N],
    [z[k, :]; thrust[k]; gimbal[k]; thrust[k + 1]; gimbal[k + 1]; z[k + 1, :]; duration] in
    NonlinearEquality(w -> landing_defect(w, N), 19, 7))
@objective(model, Min, 1 - z[end, 7])
nothing #hide

# A cubic interpolates each position between its endpoint values and
# velocities. Seed the attitude with a smooth turn toward the pad and use
# a constant mid-range thrust. SCvx corrects the resulting dynamics defects.
# Cap the penalty weight so tiny integration defects do not dominate the
# predicted decrease once the trajectory is close to feasible.

function landing_guess(N, time_guess)
    s = range(0.0, 1.0; length = N + 1)
    h00 = 1 .- 3 .* s.^2 .+ 2 .* s.^3
    h10 = s .* (1 .- s).^2
    dh00 = 6 .* s .* (s .- 1)
    dh10 = 1 .- 4 .* s .+ 3 .* s.^2
    position = h00 * INITIAL[1:2]' +
               h10 * (time_guess * STATE_SCALE[3] / STATE_SCALE[1] .* INITIAL[3:4])'
    velocity = dh00 * (STATE_SCALE[1] / (time_guess * STATE_SCALE[3]) .* INITIAL[1:2])' +
               dh10 * INITIAL[3:4]'
    attitude = INITIAL[5] .* h00 .+ 8 .* s.^2 .* (1 .- s).^2
    rate = (INITIAL[5] .* dh00 .+ 16 .* s .* (1 .- s) .* (1 .- 2 .* s)) ./
           (time_guess * STATE_SCALE[6])
    throttle = (THRUST_MIN + THRUST_MAX) / (2THRUST_MAX)
    mass = 1 .- s .* (THRUST_MAX * throttle * time_guess / (EXHAUST_SPEED * WET_MASS))
    return hcat(position, velocity, attitude, rate, mass), fill(throttle, N + 1)
end

time_guess = 75.0
states_guess, thrust_guess = landing_guess(N, time_guess)
solver = SCvxStar(; max_iterations = 180, penalty_initial = 10.0, penalty_max = 1e6,
    feasibility_tol = 1e-7, logger = Logger(devnull; level = SILENT))
result = solve(solver, model; optimizer = Clarabel.Optimizer,
    attributes = ["max_threads" => 1],
    trust = TrustRegion(z => 0.5, thrust => 0.35, gimbal => 0.05, duration => 0.4),
    initial = Dict(z => states_guess, thrust => thrust_guess, gimbal => zeros(N + 1),
        duration => time_guess / TIME_SCALE))
@assert converged(result) (result.status, result.evaluation.max_violation)
Z = value(result, z)
U = hcat(value(result, thrust), value(result, gimbal))
final_time = TIME_SCALE * value(result, duration)
nothing #hide

# ## Verify on a finer rollout
#
# Reintegrate from the specified initial state with nine times as many
# substeps as the shooting model. Report touchdown position, speed, and
# attitude in physical units. The minimum sampled glideslope margin
# checks for a descent below the cone between mesh nodes.

substeps = 27
rollout = Matrix{Float64}(undef, N * substeps + 1, 7)
rollout[1, :] = INITIAL
for k in 1:N
    first = (k - 1) * substeps + 1
    state = SVector{7}(rollout[first, :])
    left, right = SVector{2}(U[k, :]), SVector{2}(U[k + 1, :])
    for j in 1:substeps
        a, b = (j - 1) / substeps, j / substeps
        state = landing_step(state, (1 - a) * left + a * right,
            (1 - b) * left + b * right, final_time / (N * substeps); substeps = 1)
        rollout[first + j, :] = state
    end
end
physical = rollout .* reshape(STATE_SCALE, 1, :)
touchdown_error_m = norm(physical[end, 1:2])
touchdown_speed_ms = norm(physical[end, 3:4])
touchdown_attitude_deg = rad2deg(abs(physical[end, 5]))
touchdown_rate_degs = rad2deg(abs(physical[end, 6]))
glideslope_margin_m = minimum(physical[:, 2] .- abs.(physical[:, 1]))
fuel_kg = WET_MASS - physical[end, 7]
@assert touchdown_error_m < 0.05 touchdown_error_m
@assert touchdown_speed_ms < 0.005 touchdown_speed_ms
@assert touchdown_attitude_deg < 0.01 touchdown_attitude_deg
@assert touchdown_rate_degs < 0.01 touchdown_rate_degs
@assert glideslope_margin_m > -0.05 glideslope_margin_m
(; final_time, fuel_kg, touchdown_error_m, touchdown_speed_ms, touchdown_attitude_deg,
    touchdown_rate_degs, glideslope_margin_m)

# ## Inspect the descent
#
# The path bends away from the pad first while the lander turns. It then
# approaches within the glideslope and brakes to a vertical touchdown.
#
# ![Lunar descent within the glideslope cone, with the landing pad at the origin](rocket_landing_path.png)

lipari = cgrad(:lipari)
path_color, control_color = lipari[0.21], lipari[0.57]
style = (; framestyle = :box, gridalpha = 0.13, background_color = "#ffffff",
    foreground_color = "#333333", fontfamily = "sans-serif")
position_km = physical[:, 1:2] / 1000
vertical_limit = maximum(position_km[:, 2]) + 0.26
horizontal_limits = (min(-0.15, minimum(position_km[:, 1]) - 0.15),
    maximum(position_km[:, 1]) + 0.18)

function landing_axes(; kwargs...)
    figure = plot([-vertical_limit, 0, vertical_limit], [vertical_limit, 0, vertical_limit];
        style..., xlims = horizontal_limits, ylims = (-0.06, vertical_limit),
        aspect_ratio = :equal, xlabel = "Downrange (km)", ylabel = "Altitude (km)",
        linecolor = :black, linealpha = 0.4, linestyle = :dash, label = "Glideslope",
        kwargs...)
    return figure
end

path = landing_axes(; size = (620, 550), legend = :outertop, legend_column = 3)
plot!(path, position_km[:, 1], position_km[:, 2]; linecolor = path_color, linewidth = 2,
    label = "Descent")
mesh_km = Z[1:4:end, 1:2] .* reshape(STATE_SCALE[1:2] / 1000, 1, :)
scatter!(path, mesh_km[:, 1], mesh_km[:, 2]; markercolor = path_color, markersize = 2.5,
    markerstrokewidth = 0, label = "Mesh nodes")
savefig(path, "rocket_landing_path.png")
nothing

# The throttle and gimbal curves show the linearly interpolated commands.
# The dashed guides mark their bounds. The last panel shows cumulative
# propellant consumption from the finer rollout.
#
# ![Throttle, gimbal, and propellant consumption against time](rocket_landing_controls.png)

mesh_time = range(0.0, final_time; length = N + 1)
rollout_time = range(0.0, final_time; length = size(physical, 1))
throttle_plot = plot(mesh_time, 100 .* U[:, 1]; style..., legend = false,
    linecolor = path_color, linewidth = 2, ylabel = "Throttle (%)", ylims = (20, 105))
hline!(throttle_plot, [100 * THRUST_MIN / THRUST_MAX, 100.0];
    linecolor = :black, linealpha = 0.4, linestyle = :dot)
gimbal_plot = plot(mesh_time, rad2deg.(U[:, 2]); style..., legend = false,
    linecolor = control_color, linewidth = 2, ylabel = "Gimbal (°)", ylims = (-11, 11))
hline!(gimbal_plot, [-10.0, 10.0]; linecolor = :black, linealpha = 0.4, linestyle = :dot)
fuel_plot = plot(rollout_time, WET_MASS .- physical[:, 7]; style..., legend = false,
    linecolor = path_color, linewidth = 2, ylabel = "Propellant (kg)", xlabel = "Time (s)")
controls = plot(throttle_plot, gimbal_plot, fuel_plot; layout = (3, 1), link = :x, size = (660, 540))
savefig(controls, "rocket_landing_controls.png")
nothing

# ## Animate the landing
#
# The lander glyph follows the simulated pitch. The arrow shows the
# commanded thrust direction and scales with throttle. The glyph and arrow
# are enlarged to make the attitude and thrust visible at trajectory scale.
#
# ![Animated lunar lander turning, braking and touching down at the pad](rocket_landing.gif)

body_x = [-0.025, 0.025, 0.025, 0.0, -0.025] #hide
body_y = [0.0, 0.0, 0.065, 0.095, 0.065] #hide
animation = @animate for i in 1:18:size(physical, 1) #hide
    x, y = position_km[i, :] #hide
    θ = physical[i, 5] #hide
    s, c = sincos(θ) #hide
    k = min((i - 1) ÷ substeps + 1, N) #hide
    a = (i - 1) / substeps - (k - 1) #hide
    throttle, δ = (1 - a) * U[k, :] + a * U[k + 1, :] #hide
    frame = landing_axes(; size = (480, 520), legend = false, #hide
        title = "Descent · $(round(rollout_time[i]; digits = 1)) s") #hide
    hline!(frame, [0.0]; linecolor = :black, linealpha = 0.35) #hide
    plot!(frame, position_km[1:i, 1], position_km[1:i, 2]; #hide
        linecolor = path_color, linewidth = 1.5, linealpha = 0.6) #hide
    scatter!(frame, [0.0], [0.0]; markercolor = :black, markersize = 3, markerstrokewidth = 0) #hide
    plot!(frame, x .+ c .* body_x .- s .* body_y, y .+ s .* body_x .+ c .* body_y; #hide
        seriestype = :shape, fillcolor = path_color, linecolor = path_color) #hide
    if i < size(physical, 1) #hide
        thrust_s, thrust_c = sincos(θ + δ) #hide
        arrow = 0.135 * throttle #hide
        quiver!(frame, [x - 0.10s], [y + 0.10c]; #hide
            quiver = ([-arrow * thrust_s], [arrow * thrust_c]), color = control_color, linewidth = 2) #hide
    end #hide
end #hide
gif(animation, "rocket_landing.gif"; fps = 15, show_msg = false) #hide
nothing #hide
