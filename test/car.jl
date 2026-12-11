# A car driving to a point around two circular obstacles, with as little control effort as
# possible (port of scvx's `examples/105_car_obstacles.py`). State z = [x, y, v, θ], control
# u = [a, ω], held constant on each of the N steps; one step of the dynamics is an RK4 step.
#
# Each step is its own small nonlinear equality on [z_k; u_k; z_{k+1}], so the Jacobians are
# tiny and dense and the subproblem stays sparse without declaring any structure.
using JuMP, SCvx, Clarabel

dynamics(x, y, v, θ, a, ω) = (v * cos(θ), v * sin(θ), a, ω)

"""RK4 step of the car from `s = (x, y, v, θ)` with control `(a, ω)`; generic in the element type."""
function rk4(s, c, dt)
    k1 = dynamics(s..., c...)
    k2 = dynamics((s .+ dt / 2 .* k1)..., c...)
    k3 = dynamics((s .+ dt / 2 .* k2)..., c...)
    k4 = dynamics((s .+ dt .* k3)..., c...)
    return s .+ dt / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
end

"""Residual `z_{k+1} - rk4(z_k, u_k)` of `v = [z_k; u_k; z_{k+1}]`, in place."""
function step!(r, v, dt)
    next = rk4(ntuple(i -> v[i], 4), (v[5], v[6]), dt)
    for i in 1:4
        r[i] = v[6+i] - next[i]
    end
    return r
end

"""Distance of a position `p = (x, y)` inside the disk `(c, ρ)`: `ρ² - |p - c|² ≤ 0` keeps the car out."""
function clearance!(r, p, c, ρ)
    r[1] = ρ^2 - (p[1] - c[1])^2 - (p[2] - c[2])^2
    return r
end

function build(; N=100, dt=0.2, goal=[15.0, 7.5], centers=[5.0 3.0; 10.0 4.5], radii=[1.2, 1.2],
    start=[0.0, 0.0, 0.0, deg2rad(-15)], amax=0.4, ωmax=0.2)
    m = Model()
    @variable(m, z[1:(N+1), 1:4])
    @variable(m, u[1:N, 1:2])
    @variable(m, effort[1:N, 1:2] >= 0)                       # epigraph of |u|
    @constraint(m, effort .>= u)
    @constraint(m, effort .>= -u)
    @objective(m, Min, sum(effort))
    @constraint(m, z[1, :] .== start)
    @constraint(m, z[N+1, 1:2] .== goal)
    @constraint(m, z[N+1, 3] == 0)
    @constraint(m, z[N+1, 4] == 0)
    @constraint(m, -amax .<= u[:, 1] .<= amax)
    @constraint(m, -ωmax .<= u[:, 2] .<= ωmax)
    for k in 1:N
        @constraint(m, [z[k, :]; u[k, :]; z[k+1, :]] in NonlinearEquality((r, v) -> step!(r, v, dt), 10, 4; inplace=true),
            base_name = "dynamics[$k]")
    end
    for (i, ρ) in enumerate(radii), k in 1:(N+1)
        @constraint(m, z[k, 1:2] in NonlinearInequality((r, p) -> clearance!(r, p, centers[i, :], ρ), 2, 1; inplace=true),
            base_name = "obstacle[$i,$k]")
    end
    bearing = atan(goal[2] - start[2], goal[1] - start[1])
    guess = Dict(z => hcat(range(start[1], goal[1]; length=N + 1), range(start[2], goal[2]; length=N + 1),
        range(start[3], 0.0; length=N + 1), range(start[4], bearing; length=N + 1)),
        u => zeros(N, 2))
    return (; m, z, u, N, dt, goal, centers, radii, start, guess)
end

"""Solve the problem and check the plan against a rollout of the dynamics."""
function run(; verbose=false, solver=SCvxStar(; verbose, max_iterations=100), kw...)
    p = build(; kw...)
    result = solve(solver, p.m; trust=TrustRegion(p.z => 1.0, p.u => 1.0), optimizer=Clarabel.Optimizer,
        initial=p.guess, attributes=["max_threads" => 1])
    Z, U = value(result, p.z), value(result, p.u)
    roll = zeros(p.N + 1, 4)
    roll[1, :] = p.start
    for k in 1:p.N
        roll[k+1, :] .= rk4(Tuple(roll[k, :]), Tuple(U[k, :]), p.dt)
    end
    clearance = minimum(hypot(Z[k, 1] - p.centers[i, 1], Z[k, 2] - p.centers[i, 2]) - p.radii[i]
                        for i in eachindex(p.radii), k in 1:(p.N+1))
    return (; result, Z, U, rollout_error=maximum(abs, roll .- Z), clearance, p...)
end

if abspath(PROGRAM_FILE) == @__FILE__
    out = run(verbose=true)
    println("rollout error ", out.rollout_error, ", smallest clearance ", out.clearance)
end
