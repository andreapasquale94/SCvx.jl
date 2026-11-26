"""
    LogLevel

`SILENT`, `INFO` (setup and summary) or `FULL` (and one row per trial); see
[`Logger`](@ref).
"""
@enum LogLevel SILENT INFO FULL

abstract type AbstractLogger end

"""
    Logger(io = stdout; level = INFO, every = 1, header_every = 25)

Fixed-width console log: `INFO` prints the setup and the summary, `FULL` also one row per
trial. The columns after `penalty` are what the pricing reports about itself. Subtype
[`AbstractLogger`](@ref) and implement `log_start`, `log_iteration` and `log_finish` to log
elsewhere.
"""
Base.@kwdef mutable struct Logger <: AbstractLogger
    io::IO = stdout
    level::LogLevel = INFO
    every::Int = 1
    header_every::Int = 25
    rows::Int = 0
    extras::Vector{Symbol} = Symbol[]
    prediction_tol::Float64 = 1e-10
end
Logger(io::IO; kw...) = Logger(; io, kw...)

const COLUMNS = (("iter", 5), ("step", 4), ("objective", 13),
    ("dJ actual", 13), ("dL predicted", 13), ("rho", 11), ("viol.", 11),
    ("convex viol.", 12), ("radius", 10), ("penalty", 10))
const EXTRA_WIDTH = 10

function width(l::Logger)
    return sum(last, COLUMNS) +
           EXTRA_WIDTH * length(l.extras) +
           2 * (length(COLUMNS) + length(l.extras) - 1)
end

function number(x, w; signed = false)
    isnan(x) && return lpad("nan", w)
    isinf(x) && return lpad(x > 0 ? "+inf" : "-inf", w)
    return lpad(signed ? @sprintf("%+.4e", x) : @sprintf("%.5e", x), w)
end

function header(l::Logger)
    println(l.io, "-"^width(l))
    columns = (COLUMNS..., ((string(n), EXTRA_WIDTH) for n in l.extras)...)
    println(l.io, join((lpad(t, w) for (t, w) in columns), "  "))
    return println(l.io, "-"^width(l))
end

function log_start(
        l::Logger, solver, model::Model, terms, trust, pricing_state, optimizer, threads)
    l.rows = 0
    l.prediction_tol = solver.config.prediction_tol
    l.extras = collect(keys(info(solver.pricing, pricing_state)))
    l.level == SILENT && return
    eqs = count(t -> t.set isa NonlinearEquality, terms)
    println(l.io, "\n", "="^width(l), "\nSuccessive convexification\n", "="^width(l))
    println(l.io, "Decision variables        : ", num_variables(model))
    println(l.io, "Nonlinear equalities      : ", eqs)
    println(l.io, "Nonlinear inequalities    : ", length(terms) - eqs, " (",
        count(t -> !ispriced(t.set), terms), " exact, not priced)")
    println(l.io,
        "Trust region              : ",
        trust === nothing || isempty(trust.idx) ? "none" :
        "norm $(only(typeof(trust).parameters)), $(length(trust.idx)) variable(s)")
    println(l.io, "Initial trust radius      : ", @sprintf("%.6e",
        solver.config.radius_initial))
    println(l.io, "Maximum iterations        : ", solver.config.max_iterations)
    println(l.io, "Pricing / judge / stopping: ", solver.pricing,
        " / ", solver.judge, " / ", solver.stopping)
    println(l.io, "Convex solver             : ", optimizer)
    println(l.io, "Threads                   : ", min(threads, Threads.nthreads()),
        " (Julia started with ", Threads.nthreads(), ")")
    return l.level == FULL && (println(l.io); header(l))
end

# One- or two-letter code of a trial: the outcome, plus the reason of a reject or a failure.
const STEP_CODES = ("a" => "accept", "u" => "accept+update", "rL" => "reject low ratio",
    "rB" => "reject bad prediction", "rN" => "reject negligible pred",
    "fS" => "fail solver", "fE" => "fail evaluation")
const REJECT_CODES = Dict(
    "low_ratio" => "rL", "bad_prediction" => "rB", "negligible_prediction" => "rN")

"""Code of the trial `r` in the log, see `STEP_CODES`."""
function step_code(r::IterationRecord)
    r.trial == ACCEPTED && return r.updated === true ? "u" : "a"
    r.trial == REJECTED && return get(REJECT_CODES, r.message, "rL")
    return startswith(r.message, "solver") ? "fS" : "fE"
end

function log_iteration(l::Logger, r::IterationRecord)
    l.level == FULL || return
    r.iteration != 1 && r.iteration % max(l.every, 1) != 0 && return
    l.rows > 0 && l.header_every > 0 && l.rows % l.header_every == 0 && header(l)
    c = r.candidate
    ratio = r.message == "negligible_prediction" ?
            lpad(@sprintf("<%.0e", l.prediction_tol), 11) :
            number(r.ratio, 11; signed = true)
    cells = [lpad(string(r.iteration), 5), lpad(step_code(r), 4),
        number(c === nothing ? NaN : c.objective, 13),
        number(r.actual_decrease, 13; signed = true),
        number(r.predicted_decrease, 13; signed = true),
        ratio, number(c === nothing ? NaN : c.max_violation, 11),
        number(c === nothing ? NaN : c.exact_violation, 12),
        number(r.radius, 10), number(r.penalty, 10),
        (number(get(r.info, n, NaN), EXTRA_WIDTH) for n in l.extras)...]
    println(l.io, join(cells, "  "))
    return l.rows += 1
end

function log_finish(l::Logger, result::Result, terms)
    l.level == SILENT && return
    e = result.evaluation
    println(l.io, "-"^width(l), "\nTermination summary\n", "-"^width(l))
    println(l.io, "Status                    : ", result.status)
    println(l.io, "Trials                    : ", length(result.history), " (",
        count(r -> r.trial == ACCEPTED, result.history), " accepted)")
    codes = map(step_code, result.history)
    println(l.io, "Steps                     : ",
        join(
            ("$c=$meaning $(count(==(c), codes))"
            for (c, meaning) in STEP_CODES if c in codes), ", "))
    println(l.io, "Convex solve time         : ",
        @sprintf("%.3f s", sum(r -> r.solve_seconds, result.history; init = 0.0)))
    println(l.io, "Final objective           : ", @sprintf("%.8e", e.objective))
    println(l.io, "Nonlinear violation       : ", @sprintf("%.8e", e.max_violation))
    println(l.io, "Convex violation          : ", @sprintf("%.8e", e.exact_violation))
    println(l.io, "Final trust radius        : ", @sprintf("%.8e", result.radius))
    println(l.io, "Final penalty             : ", @sprintf("%.8e", result.penalty))
    return println(l.io, "="^width(l), "\n")
end
