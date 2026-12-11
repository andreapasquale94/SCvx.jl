# # Multi-revolution Mars aerobraking
#
# Start in a bound elliptical Mars orbit and use repeated atmospheric passes
# to lower apoapsis. At each apoapsis, a tangential trim sets the next periapsis.
# After the final pass, one last trim raises periapsis out of the atmosphere.
# The solve minimizes total trim Δv for a specified number of passes.
#
# The sequence is inspired by the
# [Mars Odyssey aerobraking phase](https://assets.science.nasa.gov/content/dam/science/psd/mars/downloadable_items/4/4/44750_odysseylaunch.pdf#page=27).
# The exponential atmosphere, constant ballistic coefficient, and instantaneous
# drag impulse are illustrative assumptions for this planar model.

using JuMP, SCvx, Clarabel, Plots

const MARS_RADIUS = 3389.5          # km
const MARS_GM = 42828.0             # km^3 / s^2
const DENSITY_115 = 3e-7            # kg / m^3 at 115 km
const SCALE_HEIGHT = 10.0           # km
const BALLISTIC_COEFFICIENT = 40.0  # kg / m^2
const PRESSURE_LIMIT = 2.0          # Pa
const MIN_PASS_ALTITUDE = 110.0     # km
const START_PERIAPSIS = 180.0        # km
const START_ECCENTRICITY = 0.9
const START_APOAPSIS =
    (MARS_RADIUS + START_PERIAPSIS) * (1 + START_ECCENTRICITY) / (1 - START_ECCENTRICITY) -
    MARS_RADIUS                    # km
const TARGET_APOAPSIS = 450.0        # km
const TARGET_PERIAPSIS = 200.0       # km

# ## Model a single pass
#
# For periapsis and apoapsis radii ``r_p,r_a``, let
# ``a=(r_p+r_a)/2``, ``e=(r_a-r_p)/(r_a+r_p)``, and
# ``\ell=r_p(1+e)``. At true anomaly ``\nu``, the position radius,
# speed, and time element on the incoming Kepler orbit are
#
# ```math
# r=\frac{\ell}{1+e\cos\nu},\qquad
# v^2=\mu\left(\frac{2}{r}-\frac{1}{a}\right),\qquad
# \frac{dt}{d\nu}=\frac{r^2}{\sqrt{\mu\ell}}.
# ```
#
# Use ``q=\rho v^2/2`` and ballistic coefficient ``\beta`` to estimate
# the speed loss ``\Delta v_D=\int q/\beta\,dt`` on the incoming orbit.
# Apply it as an equivalent tangential impulse at periapsis. With
# ``v_p^+=v_p-\Delta v_D``, the outgoing apoapsis radius follows
# from the vis-viva equation, using consistent length and speed units.
#
# ```math
# r_a^+=\frac{2}{2/r_p-(v_p^+)^2/\mu}-r_p.
# ```
#
# This reduced model freezes the incoming orbit during the drag integral.
#
# Peak pressure occurs at periapsis in this atmosphere model because both
# density and speed decrease with increasing radius.

density(altitude) = DENSITY_115 * exp(-(altitude - 115.0) / SCALE_HEIGHT)
function apsis_speed(radius, other_radius)
    return sqrt(2MARS_GM * other_radius / (radius * (radius + other_radius)))
end

function peak_pressure(apo, peri)
    vp = 1000 * apsis_speed(MARS_RADIUS + peri, MARS_RADIUS + apo)
    return 0.5 * density(peri) * vp^2
end

function drag_loss(apo, peri; panels = 80)
    ra, rp = MARS_RADIUS + apo, MARS_RADIUS + peri
    a = (ra + rp) / 2
    e = (ra - rp) / (ra + rp)
    ℓ = rp * (1 + e)
    angular_momentum = sqrt(MARS_GM * ℓ)
    Δν = 2π / panels
    integral = zero(ra + rp)
    for k in 0:panels
        ν = -π + k * Δν
        radius = ℓ / (1 + e * cos(ν))
        speed_squared = 1e6 * MARS_GM * (2 / radius - 1 / a)
        q = 0.5 * density(radius - MARS_RADIUS) * speed_squared
        weight = (k == 0 || k == panels) ? 0.5 : 1.0
        integral += weight * q / BALLISTIC_COEFFICIENT * radius^2 / angular_momentum
    end
    return Δν * integral
end

function after_pass(apo, peri; panels = 80)
    ra, rp = MARS_RADIUS + apo, MARS_RADIUS + peri
    v = apsis_speed(rp, ra) - drag_loss(apo, peri; panels) / 1000
    return 2 / (2 / rp - v^2 / MARS_GM) - rp - MARS_RADIUS
end

function apoapsis_trim(apo, before, after)
    ra = MARS_RADIUS + apo
    return 1000 * (apsis_speed(ra, MARS_RADIUS + after) - apsis_speed(ra, MARS_RADIUS + before))
end
nothing #hide

# ## Initialize and solve
#
# A common periapsis provides a starting point. Raise it when needed to satisfy
# the pressure ceiling on each incoming orbit, and bisect the common altitude
# until the pass map ends at the target apoapsis. The optimizer can then vary
# the periapsis of every pass independently.
#
# The signed apoapsis trim is the difference of the two apsis speeds before
# and after a periapsis change. The objective uses an epigraph for its
# absolute value, including the final raise.

function seed_campaign(N)
    function safe_peri(apo, floor)
        peak_pressure(apo, floor) <= PRESSURE_LIMIT && return floor
        lower, upper = floor, TARGET_PERIAPSIS
        for _ in 1:30
            trial = (lower + upper) / 2
            if peak_pressure(apo, trial) > PRESSURE_LIMIT
                lower = trial
            else
                upper = trial
            end
        end
        return upper
    end
    function final_apo(peri)
        current_apo = START_APOAPSIS
        for _ in 1:N
            current_apo = after_pass(current_apo, safe_peri(current_apo, peri))
            current_apo <= TARGET_APOAPSIS && break
        end
        return current_apo
    end
    low, high = MIN_PASS_ALTITUDE, START_PERIAPSIS
    for _ in 1:35
        mid = (low + high) / 2
        if final_apo(mid) < TARGET_APOAPSIS
            low = mid
        else
            high = mid
        end
    end
    peri = [START_PERIAPSIS; zeros(N); TARGET_PERIAPSIS]
    apo = [START_APOAPSIS; zeros(N)]
    for k in 1:N
        peri[k + 1] = safe_peri(apo[k], (low + high) / 2)
        apo[k + 1] = after_pass(apo[k], peri[k + 1])
    end
    trims = [apoapsis_trim(apo[k], peri[k], peri[k + 1]) for k in 1:(N + 1)]
    return apo, peri, trims
end

function solve_campaign(N)
    model = Model()
    @variable(model, TARGET_APOAPSIS <= apo[1:(N + 1)] <= START_APOAPSIS)
    @variable(model, MIN_PASS_ALTITUDE <= peri[1:(N + 2)] <= TARGET_PERIAPSIS)
    @variable(model, trim[1:(N + 1)])
    @variable(model, cost[1:(N + 1)] >= 0)
    @constraint(model, apo[1] == START_APOAPSIS)
    @constraint(model, apo[end] == TARGET_APOAPSIS)
    @constraint(model, peri[1] == START_PERIAPSIS)
    @constraint(model, peri[end] == TARGET_PERIAPSIS)
    @constraint(model, cost .>= trim)
    @constraint(model, cost .>= -trim)

    @constraint(model, passes[k = 1:N], [apo[k]; peri[k + 1]; apo[k + 1]] in
        NonlinearEquality(w -> [(w[3] - after_pass(w[1], w[2])) / 100], 3, 1))
    @constraint(model, pressure[k = 1:N], [apo[k]; peri[k + 1]] in
        NonlinearInequality(w -> [peak_pressure(w[1], w[2]) / PRESSURE_LIMIT - 1], 2, 1))
    @constraint(model, maneuvers[k = 1:(N + 1)], [apo[k]; peri[k]; peri[k + 1]; trim[k]] in
        NonlinearEquality(w -> [(w[4] - apoapsis_trim(w[1], w[2], w[3])) / 10], 4, 1))
    @objective(model, Min, sum(cost) / 30)

    a0, p0, u0 = seed_campaign(N)
    solver = SCvxL1(; max_iterations = 220, logger = Logger(devnull; level = SILENT))
    result = solve(solver, model; optimizer = Clarabel.Optimizer,
        attributes = ["max_threads" => 1], trust = TrustRegion(apo => 1000, peri => 10, trim => 10),
        scales = Dict(apo => 1000, peri => 10, trim => 10, cost => 10),
        initial = Dict(apo => a0, peri => p0, trim => u0, cost => abs.(u0)))
    @assert converged(result) (N, result.status, result.evaluation.max_violation)

    A, P, U = value(result, apo), value(result, peri), value(result, trim)
    pressures = zeros(N)
    refined_apo = START_APOAPSIS
    for k in 1:N
        pressures[k] = peak_pressure(refined_apo, P[k + 1])
        refined_apo = after_pass(refined_apo, P[k + 1]; panels = 320)
    end
    @assert maximum(pressures) <= PRESSURE_LIMIT + 1e-5
    @assert abs(refined_apo - TARGET_APOAPSIS) < 0.01
    @assert minimum(P) >= MIN_PASS_ALTITUDE - 1e-5
    return (; N, apo = A, peri = P, pressures, dv = sum(abs, U),
        final_raise = U[end], target_error_km = refined_apo - TARGET_APOAPSIS)
end
nothing #hide

# ## Examine a 125-pass campaign
#
# The initial eccentricity is 0.9, with periapsis at 180 km and apoapsis
# near 64,431 km above Mars. The goal is a 200 × 450 km orbit.
#
# Check the optimized campaign by propagating the same pass model from the
# initial orbit with finer quadrature. This checks the discretized drag
# integral and the final altitude for the reduced model.

campaign = solve_campaign(125)
(; trim_dv_ms = campaign.dv, final_raise_ms = campaign.final_raise,
    peak_pressure_pa = maximum(campaign.pressures),
    passes_at_limit = count(q -> q >= PRESSURE_LIMIT - 1e-4, campaign.pressures),
    campaign.target_error_km)

# ![Apoapsis altitude and peak dynamic pressure across the nominal campaign](mars_aerobraking_passes.png)

style = (; framestyle = :box, gridalpha = 0.13, background_color = "#ffffff",
    foreground_color = "#333333", fontfamily = "sans-serif", legend = false)
lipari = cgrad(:lipari)
orbit_color, pressure_color = lipari[0.24], lipari[0.56]
pass_ticks = round.(Int, range(0, campaign.N; length = 7))
apo_plot = plot(0:campaign.N, campaign.apo; style..., color = orbit_color,
    linewidth = 2, ylabel = "Apoapsis (km)", xticks = pass_ticks, yscale = :log10,
    yticks = ([500, 1000, 2000, 5000, 10000, 20000, 50000],
        ["500", "1,000", "2,000", "5,000", "10,000", "20,000", "50,000"]))
pressure_plot = plot(1:campaign.N, campaign.pressures; style..., color = pressure_color,
    linewidth = 2, xlabel = "Pass", ylabel = "Peak pressure (Pa)", xticks = pass_ticks,
    ylims = (0, 1.1PRESSURE_LIMIT))
hline!(pressure_plot, [PRESSURE_LIMIT]; color = :black, linealpha = 0.4, linestyle = :dot)
schedule = plot(apo_plot, pressure_plot; layout = (2, 1), link = :x, size = (660, 470))
savefig(schedule, "mars_aerobraking_passes.png")
nothing

# ## View the orbit sequence
#
# The light-gray ellipses show the incoming and outgoing orbits at every
# pass. The initial orbit and the final orbit after the periapsis raise
# are highlighted.
#
# ![Initial and final Mars orbits with the intermediate aerobraking sequence in light gray](mars_aerobraking_orbits.png)

function orbit_xy(apo, peri, anomaly)
    ra, rp = MARS_RADIUS + apo, MARS_RADIUS + peri
    e = (ra - rp) / (ra + rp)
    radius = (rp * (1 + e) / MARS_RADIUS) ./ (1 .+ e .* cos.(anomaly))
    return radius .* cos.(anomaly), radius .* sin.(anomaly)
end

angles = range(-π, π; length = 200)
xmin = -(MARS_RADIUS + START_APOAPSIS + 750) / MARS_RADIUS
xmax = (MARS_RADIUS + TARGET_PERIAPSIS + 750) / MARS_RADIUS
yextent = (sqrt((MARS_RADIUS + START_APOAPSIS) * (MARS_RADIUS + START_PERIAPSIS)) + 750) /
          MARS_RADIUS
backdrop_x, backdrop_y = Float64[], Float64[]
for k in 1:campaign.N
    rp = campaign.peri[k + 1]
    for apo in (campaign.apo[k], campaign.apo[k + 1])
        x, y = orbit_xy(apo, rp, angles)
        append!(backdrop_x, x)
        append!(backdrop_y, y)
        push!(backdrop_x, NaN)
        push!(backdrop_y, NaN)
    end
end

orbit_figure = plot(cos.(angles), sin.(angles);
    style..., seriestype = :shape, fillcolor = lipari[0.92], linecolor = lipari[0.60],
    linewidth = 1, aspect_ratio = :equal, xlims = (xmin, xmax), ylims = (-yextent, yextent),
    xlabel = "x (Mars radii)", ylabel = "y (Mars radii)", size = (700, 410),
    label = "Mars", legend = :outertop, legend_column = 3)
plot!(orbit_figure, backdrop_x, backdrop_y; color = :gray, linealpha = 0.18,
    linewidth = 0.6, label = "")
plot!(orbit_figure, orbit_xy(START_APOAPSIS, START_PERIAPSIS, angles)...;
    color = orbit_color, linewidth = 2, label = "Initial orbit")
plot!(orbit_figure, orbit_xy(TARGET_APOAPSIS, TARGET_PERIAPSIS, angles)...;
    color = pressure_color, linewidth = 2, label = "Final orbit")
savefig(orbit_figure, "mars_aerobraking_orbits.png")
nothing

# ## Compare the number of passes
#
# Each point is a separate solve from the same initial orbit to the same
# final orbit. More passes can use a higher periapsis and less drag per
# revolution, which reduces how far the trim maneuvers must move periapsis.

# ![Total trim delta-v versus number of atmospheric passes](mars_aerobraking_tradeoff.png)

pass_counts = [120, 125, 135, 150, 180, 220]
sweep = [N == campaign.N ? campaign : solve_campaign(N) for N in pass_counts]
tradeoff = plot(pass_counts, [point.dv for point in sweep]; style..., color = orbit_color,
    marker = :circle, markersize = 4, markerstrokewidth = 0, linewidth = 2, xticks = pass_counts,
    xlabel = "Atmospheric passes", ylabel = "Total trim Δv (m/s)", size = (640, 380))
savefig(tradeoff, "mars_aerobraking_tradeoff.png")
nothing
