# SCvx.jl

**Successive convexification for JuMP models**

Use JuMP to describe the convex parts of an optimization problem and mark
nonconvex constraints with `NonlinearEquality` or `NonlinearInequality`. SCvx
linearizes those constraints, solves a convex subproblem, and adjusts the
trust region based on how well the local model predicted the step.

[Get started](quickstart.md) · [Browse the API](api.md)

## Learn by solving a trajectory problem

| Tutorial | What it covers |
| --- | --- |
| [Minimum energy](tutorials/01_minimum_energy.md) | Discretize a double integrator and minimize squared control effort. |
| [Minimum fuel](tutorials/02_minimum_fuel.md) | Model fuel use and solve for a fixed-time trajectory. |
| [Free final time](tutorials/03_free_dilation.md) | Introduce time dilation and optimize the final time. |
| [Dubins car](tutorials/04_dubins_car.md) | Steer around a circular obstacle and check clearance on a finer grid. |
| [Cart-pole swing-up](tutorials/05_cart_pole.md) | Swing an underactuated pole upright with force and rail limits. |
| [Earth–Mars transfer](tutorials/06_earth_mars.md) | Minimize modeled propellant for a low-thrust rendezvous and sweep time of flight. |
| [Rocket landing](tutorials/07_rocket_landing.md) | Land a gimbaled lunar lander with free touchdown time and minimum propellant use. |
| [Mars aerobraking](tutorials/08_mars_aerobraking.md) | Lower apoapsis over repeated drag passes and compare trim Δv across campaign lengths. |

Every tutorial includes the Julia code and a link to download the original script.
