# # Low-thrust Earth–Mars transfer
#
# Start on Earth's circular heliocentric orbit and rendezvous with Mars on its
# circular orbit in the same plane. First solve a 300-day transfer, then vary the
# flight time while keeping the departure state and Mars's departure phase fixed.
# Each arrival condition matches both Mars's position and its velocity at that
# flight time.
#
# We use solar gravity, a 1,000 kg initial spacecraft mass, 0.75 N maximum thrust for the first solve,
# a 600 kg dry mass, and 2,000 s specific impulse. We model the heliocentric leg between idealized
# planetary states. Earth escape and Mars capture are outside this model.

using JuMP, SCvx, Clarabel, OrdinaryDiffEqTsit5, StaticArrays, LinearAlgebra, Plots

# ## Scale the model
#
# Measure distances in astronomical units and choose the time unit so that
# the Sun's gravitational parameter is one. Earth then has unit circular
# speed and completes an orbit in ``2\pi`` time units. Mass is a fraction of
# the initial mass. The initial Mars phase is chosen so that an impulsive
# [Hohmann transfer](https://science.nasa.gov/learn/basics-of-space-flight/chapter4-1/) would reach Mars, and stays fixed throughout the sweep.

const AU = 149_597_870_700.0
const MU_SUN = 1.32712440018e20
const TIME_UNIT = sqrt(AU^3 / MU_SUN)
const SPEED_UNIT = AU / TIME_UNIT
const DAY = 86_400.0
const MASS = 1_000.0
const MARS_RADIUS = 1.523679
const FORCE_UNIT = MASS * AU / TIME_UNIT^2
const COAST_THROTTLE = 0.001
const EXHAUST_SPEED = (2_000 * 9.80665) / SPEED_UNIT
const MARS_RATE = MARS_RADIUS^(-3 / 2)
const HOHMANN_TIME = π * ((1 + MARS_RADIUS) / 2)^(3 / 2)
const MARS_PHASE = π - MARS_RATE * HOHMANN_TIME
const DEPARTURE = SA[1.0, 0.0, 0.0, 1.0, 1.0]

function mars_state(θ)
    s, c = sincos(θ)
    speed = inv(sqrt(MARS_RADIUS))
    return SA[MARS_RADIUS * c, MARS_RADIUS * s, -speed * s, speed * c]
end

# ## Dynamics and first-order hold
#
# The state is ``z=(\mathbf r,\mathbf v,m)\in\mathbb R^5``, where
# ``m`` is mass divided by the departure mass. Define the local TCN frame by
#
# ```math
# \hat{\mathbf T}=\frac{\mathbf v}{\|\mathbf v\|_2},
# \qquad \hat{\mathbf N}=(-\hat T_y,\hat T_x).
# ```
#
# The cross-track direction C is perpendicular to the orbit plane, with zero
# commanded thrust. In scaled units the dynamics are
#
# ```math
# \dot{\mathbf r}=\mathbf v,\qquad
# \dot{\mathbf v}=-\frac{\mathbf r}{\|\mathbf r\|_2^3}
#     + \frac{u_T\hat{\mathbf T}+u_N\hat{\mathbf N}}{m},\qquad
# \dot m=-\frac{\sigma}{v_e}.
# ```
#
# The third control is a thrust magnitude bound ``\sigma\ge\|(u_T,u_N)\|_2``.
# For each interval of duration ``h``, interpolate all three components of
# ``u=(u_T,u_N,\sigma)`` and evaluate the moving frame inside the integrator.
#
# ```math
# u(\tau)=(1-\tau)u_k+\tau u_{k+1},\qquad
# \frac{dz}{d\tau}=h f(z,u(\tau)),\qquad 0\le\tau\le1.
# ```
#
# The cone ``\|(u_T,u_N)\|_2\le\sigma\le\sigma_{\max}`` at both
# nodes also holds between them by convexity. Here ``v_e`` is the scaled
# exhaust speed and ``\sigma_{\max}`` is the scaled thrust cap.
# Minimizing integrated ``\sigma`` minimizes propellant in this conic
# relaxation. We also integrate the actual thrust norm after solving to quantify
# the gap introduced by using a piecewise-linear magnitude bound.

function transfer_dynamics(z, controls, τ)
    left, right, duration = controls
    u = (1 - τ) * left + τ * right
    r = z[SVector(1, 2)]
    v = z[SVector(3, 4)]
    tangent = v / norm(v)
    normal = SA[-tangent[2], tangent[1]]
    acceleration = -r / norm(r)^3 + (u[1] * tangent + u[2] * normal) / z[5]
    return duration * SA[v[1], v[2], acceleration[1], acceleration[2], -u[3] / EXHAUST_SPEED]
end

# Integrate each interval on ``\tau\in[0,1]``. Tsit5 uses a fixed
# substep count during optimization, so ForwardDiff differentiates the same
# sequence of operations at each evaluation of the shooting defect.

function transfer_step(z, left, right, duration; substeps = 2)
    problem = ODEProblem(transfer_dynamics, z, (0.0, 1.0), (left, right, duration))
    solution = solve(problem, Tsit5(); adaptive = false, dt = 1 / substeps,
        save_everystep = false, save_start = false)
    return solution.u[end]
end

function shooting_defect(w, duration)
    left_state = SA[w[1], w[2], w[3], w[4], w[5]]
    left = SA[w[6], w[7], w[8]]
    right = SA[w[9], w[10], w[11]]
    return w[12:16] - transfer_step(left_state, left, right, duration)
end

# ## Set up one fixed-time transfer
#
# For flight time ``t_f``, set the terminal longitude of Mars to
# ``\theta_M(t_f)=\theta_{M,0}+n_Mt_f`` and impose
#
# ```math
# z_0=(1,0,0,1,1),\qquad
# (\mathbf r_f,\mathbf v_f)=
# (\mathbf r_M(\theta_M(t_f)),\mathbf v_M(\theta_M(t_f))),\qquad
# \min\;1-m_f.
# ```
#
# Each shooting equality is
# ``z_{k+1}-\Phi_h(z_k,u_k,u_{k+1})=0``, where ``\Phi_h`` is the
# integrated endpoint under the interpolated controls.
#
# Use a smooth polar interpolation as the initial guess. A cubic ramps the
# radius from Earth to Mars with zero endpoint radial speed. A second cubic
# interpolates the longitude with the planets' circular angular speeds at the
# endpoints. The initial thrust guess is zero.

function transfer_guess(N, duration, arrival_angle)
    s = range(0.0, 1.0; length = N + 1)
    h = 3 .* s.^2 .- 2 .* s.^3
    dh = 6 .* s .* (1 .- s)
    radius = 1 .+ (MARS_RADIUS - 1) .* h
    radius_rate = (MARS_RADIUS - 1) .* dh ./ duration
    angle = arrival_angle .* h .+ duration .* (s .* (1 .- s).^2 .+
        MARS_RATE .* s.^2 .* (s .- 1))
    angle_rate = arrival_angle .* dh ./ duration .+ (1 .- 4 .* s .+ 3 .* s.^2) .+
                 MARS_RATE .* (3 .* s.^2 .- 2 .* s)
    sine, cosine = sin.(angle), cos.(angle)
    return hcat(radius .* cosine, radius .* sine,
        radius_rate .* cosine .- radius .* angle_rate .* sine,
        radius_rate .* sine .+ radius .* angle_rate .* cosine, ones(N + 1))
end

function solve_transfer(days, thrust; N = 72, seed = nothing)
    cap = thrust / FORCE_UNIT
    duration = days * DAY / TIME_UNIT
    interval = duration / N
    arrival_angle = MARS_PHASE + MARS_RATE * duration
    target = mars_state(arrival_angle)
    model = Model()
    @variable(model, z[1:(N + 1), 1:5])
    @variable(model, u[1:(N + 1), 1:3])
    @constraint(model, 0.6 .<= z[:, 5] .<= 1.0)
    @constraint(model, z[1, :] .== DEPARTURE)
    @constraint(model, z[end, 1:4] .== target)
    @constraint(model, u[:, 3] .<= cap)
    @constraint(model, throttle[k = 1:(N + 1)],
        [u[k, 3]; u[k, 1:2]] in SecondOrderCone())
    @constraint(model, dynamics[k = 1:N], [z[k, :]; u[k, :]; u[k + 1, :]; z[k + 1, :]] in
        NonlinearEquality(w -> shooting_defect(w, interval), 16, 5))
    @objective(model, Min, 1 - z[end, 5])

    solver = SCvxStar(; max_iterations = 240, penalty_initial = 10.0, feasibility_tol = 1e-8,
        logger = Logger(devnull; level = SILENT))
    guess = seed === nothing ?
            Dict(z => transfer_guess(N, duration, arrival_angle), u => zeros(N + 1, 3)) :
            Dict(z => seed.rollout, u => seed.controls)
    result = solve(solver, model; optimizer = Clarabel.Optimizer,
        trust = TrustRegion(z => 0.2, u => cap), initial = guess, threads = 1,
        attributes = ["max_threads" => 1])
    converged(result) || return (; solution = nothing, status = string(result.status))

    states, controls = value(result, z), value(result, u)
    rollout = copy(states)
    rollout[1, :] = DEPARTURE
    Δv = 0.0
    for k in 1:N
        left = SVector{3}(controls[k, :])
        right = SVector{3}(controls[k + 1, :])
        rollout[k + 1, :] = transfer_step(SVector{5}(rollout[k, :]), left, right,
            interval; substeps = 10)
        for j in 1:10
            fraction = (j - 0.5) / 10
            command = (1 - fraction) * left + fraction * right
            mass = (1 - fraction) * rollout[k, 5] + fraction * rollout[k + 1, 5]
            Δv += interval / 10 * hypot(command[1], command[2]) / mass
        end
    end
    fuel = MASS * (1 - rollout[end, 5])
    envelope_Δv = -EXHAUST_SPEED * log(rollout[end, 5])
    arrival = rollout[end, 1:4] - target
    position_error_km = norm(arrival[1:2]) * AU / 1000
    velocity_error_ms = norm(arrival[3:4]) * SPEED_UNIT
    if position_error_km >= 1_000 || velocity_error_ms >= 0.2
        return (; solution = nothing, status = "ROLLOUT_MISMATCH")
    end
    solution = (; days, thrust, rollout, controls, fuel, dv = Δv * SPEED_UNIT / 1000,
        gap = (envelope_Δv - Δv) * SPEED_UNIT / 1000, position_error_km, velocity_error_ms)
    return (; solution, status = string(result.status))
end
nothing #hide

# ## Solve and inspect the 300-day case
#
# Reintegrate the controls on a finer grid to check the arrival state. The Δv
# reported below integrates the norm of the commanded thrust divided by the
# modeled mass. The envelope gap compares that integral with the rocket
# equation applied to the modeled mass depletion.
#
# ```math
# \Delta v=\int_0^{t_f}\frac{\|(u_T,u_N)\|_2}{m}\,dt,
# \qquad \Delta v_{\mathrm{bound}}=v_e\log\frac{m_0}{m_f}.
# ```

nominal = solve_transfer(300, 0.75)
@assert nominal.solution !== nothing nominal.status
transfer = nominal.solution
(; transfer.fuel, transfer.dv, transfer.gap, transfer.position_error_km,
    transfer.velocity_error_ms)

# The transfer is solid during thrusting and dotted during coasting.
# An interval is drawn as coast if the commanded throttle is below 0.1% at
# both endpoints.
#
# ![Heliocentric transfer with solid thrust arcs and dotted coast arcs](earth_mars_transfer.png)

style = (; framestyle = :box, gridalpha = 0.13, background_color = "#ffffff",
    foreground_color = "#333333", fontfamily = "sans-serif")
lipari = cgrad(:lipari)
transfer_color = lipari[0.22]
direction_color = lipari[0.56]
angles = range(0, 2π; length = 240)
extent = 1.1 * MARS_RADIUS
orbit = plot(cos.(angles), sin.(angles); style..., label = "Earth orbit", color = "#aaaaaa",
    xlabel = "x (au)", ylabel = "y (au)", aspect_ratio = :equal,
    xlims = (-extent, extent), ylims = (-extent, extent), size = (620, 590),
    legend = :outertop, legend_column = 3, foreground_color_legend = :transparent)
plot!(orbit, MARS_RADIUS .* cos.(angles), MARS_RADIUS .* sin.(angles);
    label = "Mars orbit", color = "#777777")
normalized_thrust = (FORCE_UNIT / transfer.thrust) * transfer.controls
powered_nodes = hypot.(normalized_thrust[:, 1], normalized_thrust[:, 2]) .>= COAST_THROTTLE
powered = powered_nodes[1:(end - 1)] .| powered_nodes[2:end]
arc_starts = [1; findall(powered[1:(end - 1)] .!= powered[2:end]) .+ 1]
arc_stops = [arc_starts[2:end]; length(powered) + 1]
labels = Dict(true => "Transfer", false => "Coast")
for (first_node, last_node) in zip(arc_starts, arc_stops)
    thrusting = powered[first_node]
    nodes = first_node:last_node
    plot!(orbit, transfer.rollout[nodes, 1], transfer.rollout[nodes, 2];
        label = pop!(labels, thrusting, ""), linestyle = thrusting ? :solid : :dot,
        color = transfer_color, linewidth = 2)
end
scatter!(orbit, transfer.rollout[[1, end], 1], transfer.rollout[[1, end], 2];
    label = "Departure / arrival", markercolor = transfer_color, markerstrokewidth = 0)
savefig(orbit, "earth_mars_transfer.png")
nothing

# ## Animate the transfer
#
# The dark marker follows the spacecraft rollout. Earth and Mars move from
# their fixed departure phases, and the spacecraft meets Mars in the final frame.
# The arrow points along the commanded thrust and scales with throttle. It is
# hidden below 0.1% throttle.
#
# ![Earth, Mars, and the spacecraft moving over the 300-day transfer](earth_mars_transfer.gif)

frame_days = range(0.0, transfer.days; length = size(transfer.rollout, 1)) #hide
animation = @animate for (i, days) in enumerate(frame_days) #hide
    earth_angle = days * DAY / TIME_UNIT #hide
    mars_angle = MARS_PHASE + MARS_RATE * earth_angle #hide
    earth_s, earth_c = sincos(earth_angle) #hide
    mars = mars_state(mars_angle) #hide
    frame = plot(cos.(angles), sin.(angles); style..., color = "#aaaaaa", #hide
        xlims = (-extent, extent), ylims = (-extent, extent), aspect_ratio = :equal, #hide
        xlabel = "x (au)", ylabel = "y (au)", size = (520, 520), legend = false, #hide
        title = "Day $(round(Int, days)) of $(transfer.days)") #hide
    plot!(frame, MARS_RADIUS .* cos.(angles), MARS_RADIUS .* sin.(angles); color = "#777777") #hide
    for (first_node, last_node) in zip(arc_starts, arc_stops) #hide
        first_node < i || break #hide
        nodes = first_node:min(last_node, i) #hide
        plot!(frame, transfer.rollout[nodes, 1], transfer.rollout[nodes, 2]; #hide
            linestyle = powered[first_node] ? :solid : :dot, color = transfer_color, linewidth = 2) #hide
    end #hide
    scatter!(frame, [earth_c, mars[1]], [earth_s, mars[2]]; #hide
        markercolor = [lipari[0.53], lipari[0.78]], markerstrokewidth = 0, markersize = 6) #hide
    annotate!(frame, 0.86 * earth_c, 0.86 * earth_s, text("Earth", 9, "#333333")) #hide
    mars_label = (1 - 0.14 / MARS_RADIUS) * mars #hide
    annotate!(frame, mars_label[1], mars_label[2], text("Mars", 9, "#333333")) #hide
    spacecraft_x, spacecraft_y, vx, vy = transfer.rollout[i, 1:4] #hide
    tangential, normal = normalized_thrust[i, 1:2] #hide
    if hypot(tangential, normal) >= COAST_THROTTLE #hide
        speed = hypot(vx, vy) #hide
        arrow_x = 0.25 * (tangential * vx - normal * vy) / speed #hide
        arrow_y = 0.25 * (tangential * vy + normal * vx) / speed #hide
        quiver!(frame, [spacecraft_x], [spacecraft_y]; quiver = ([arrow_x], [arrow_y]), #hide
            color = direction_color, linewidth = 2) #hide
    end #hide
    scatter!(frame, [spacecraft_x], [spacecraft_y]; #hide
        markercolor = transfer_color, markerstrokewidth = 0, markersize = 3.5) #hide
end #hide
gif(animation, "earth_mars_transfer.gif"; fps = 18, show_msg = false) #hide
nothing #hide

# ## Inspect the thrust history
#
# The thrust history shows throttle as a percentage of the thrust cap and the
# signed angle relative to the velocity. Positive angles turn from T toward N.
# The angle is omitted wherever throttle is below 0.1%.
#
# ![Throttle and signed thrust direction relative to velocity](earth_mars_thrust.png)

samples_per_interval = 10
N = size(normalized_thrust, 1) - 1
thrust_days = range(0, transfer.days; length = N * samples_per_interval + 1)
throttle = zeros(length(thrust_days))
direction = fill(NaN, length(thrust_days))
for i in eachindex(thrust_days)
    k = min(div(i - 1, samples_per_interval) + 1, N)
    fraction = (i - 1) / samples_per_interval - (k - 1)
    tangential, normal = (1 - fraction) .* normalized_thrust[k, 1:2] .+
                         fraction .* normalized_thrust[k + 1, 1:2]
    fraction_of_cap = hypot(tangential, normal)
    throttle[i] = 100 * fraction_of_cap
    if fraction_of_cap >= COAST_THROTTLE
        direction[i] = rad2deg(atan(normal, tangential))
    end
end
throttle_plot = plot(thrust_days, throttle; style..., legend = false,
    color = transfer_color, linewidth = 2, ylabel = "Throttle (%)",
    ylims = (0, 105), yticks = 0:25:100)
hline!(throttle_plot, [100]; color = "#adadad", linestyle = :dash)
direction_plot = plot(thrust_days, direction; style..., legend = false,
    color = direction_color, linewidth = 2, xlabel = "Time since departure (days)",
    ylabel = "Angle to velocity (°)")
history = plot(throttle_plot, direction_plot; layout = (2, 1), link = :x, size = (660, 480))
savefig(history, "earth_mars_thrust.png")
nothing

# ## Sweep the flight time
#
# Each point is a separate fixed-time solve. A different flight time changes
# the longitude at which the spacecraft meets Mars. Departure stays at the same
# state and epoch, so no launch-date optimization is involved. The curve shows
# the Δv of the solutions that minimize the modeled fuel at each flight time.
# At each flight time, lower the thrust cap from 0.75 to 0.25 N in 0.05 N
# increments. Each solve starts from the nearest higher-cap solution that passed
# the rollout check, if one is available. Markers show verified solutions and
# lines connect successive markers for each thrust cap.
#
# Flight times are independent, so assign them to up to four Julia tasks.
# Within each flight time, solve the caps in order on one thread so the lower
# caps can reuse the higher-cap solution.
#
# ![DV against TOF for thrust caps from 0.25 to 0.75 newtons](earth_mars_tof.png)

flight_times = [260:20:360; 390:30:660]
thrust_caps = 0.75:-0.05:0.25
function sweep_at(days, thrust_caps, nominal)
    seed = nothing
    map(thrust_caps) do cap
        attempt = days == nominal.solution.days && cap == nominal.solution.thrust ?
                  nominal : solve_transfer(days, cap; seed)
        attempt.solution === nothing || (seed = attempt.solution)
        return attempt.solution === nothing ? NaN : attempt.solution.dv
    end
end

sweep = fill(NaN, length(flight_times), length(thrust_caps))
workers = min(4, Threads.nthreads(), length(flight_times))
@sync for worker in 1:workers
    Threads.@spawn begin
        for i in worker:workers:length(flight_times)
            sweep[i, :] = sweep_at(flight_times[i], thrust_caps, nominal)
        end
    end
end

tradeoff = plot(; style..., xlabel = "TOF (days)", ylabel = "DV (km/s)",
    xticks = 260:40:660, yticks = 6:0.5:10, legend = false, colorbar = false,
    clims = (0.25, 0.75))
for (i, cap) in enumerate(thrust_caps)
    dv = sweep[:, i]
    verified = isfinite.(dv)
    any(verified) || continue
    cap_values = fill(cap, count(verified))
    plot!(tradeoff, flight_times[verified], dv[verified]; linecolor = lipari, markercolor = lipari,
        line_z = cap_values, marker_z = cap_values, linewidth = 1.8,
        marker = :circle, markersize = 2.5, markerstrokewidth = 0)
end
levels = range(0.25, 0.75; length = 256)
scale_plot = heatmap([0.0, 0.12], levels, hcat(levels, levels);
    color = lipari, clims = (0.25, 0.75), colorbar = false,
    framestyle = :none, xlims = (-0.15, 0.9), ylims = (0.23, 0.77),
    title = "Maximum thrust (N)", titlefontsize = 9)
for cap in 0.25:0.1:0.75
    annotate!(scale_plot, 0.25, cap, text(string(cap), 8, :left))
end
figure = plot(tradeoff, scale_plot; layout = @layout([plot{0.79w} scale]), size = (720, 480))
savefig(figure, "earth_mars_tof.png")
nothing

# Count the verified rendezvous solutions for each thrust cap.

[(thrust_N = cap, verified = count(isfinite, view(sweep, :, i)),
    attempted = length(flight_times)) for (i, cap) in enumerate(thrust_caps)]
