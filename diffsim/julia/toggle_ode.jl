# toggle_ode.jl
# =============================================================================
# Toggle-switch ODE + Chemical Langevin SDE entry points (Julia side).
#
# Provides JSON entry points consumed by the Python bridge:
#   toggle_two_start(json_in)   ->  two-start protocol (high-A vs high-B)
#   toggle_ensemble(json_in)    ->  EnsembleProblem sweep over parameter sets
#   toggle_sde_ensemble(json_in)->  Chemical Langevin SDE ensemble
#
# Called from Python via JuliaBridge.call("toggle_two_start", ...)
# =============================================================================

using OrdinaryDiffEq
using StochasticDiffEq
using SciMLBase: EnsembleProblem, EnsembleThreads, remake, successful_retcode
using Statistics
using Random
using JSON3

# ---------------------------------------------------------------------------
# ODE right-hand side (plain function, no MTK overhead for speed)
# ---------------------------------------------------------------------------
function toggle_rhs!(du, u, p, t)
    mRNA_A, mRNA_B, A, B = max.(u, 0.0)   # clamp negatives

    tx_A, tx_B, tl_A, tl_B, Kd, n,
    deg_mRNA, deg_protein, leakiness = p

    Kd_n   = Kd^n
    hill_B = Kd_n / (Kd_n + B^n + 1e-10)   # repression of A by B
    hill_A = Kd_n / (Kd_n + A^n + 1e-10)   # repression of B by A

    du[1] = tx_A * hill_B + leakiness - deg_mRNA * mRNA_A   # dmRNA_A/dt
    du[2] = tx_B * hill_A + leakiness - deg_mRNA * mRNA_B   # dmRNA_B/dt
    du[3] = tl_A * mRNA_A - deg_protein * A                 # dA/dt
    du[4] = tl_B * mRNA_B - deg_protein * B                 # dB/dt
end


# ---------------------------------------------------------------------------
# Solver selection: Rodas5P for stiff regimes, Tsit5 otherwise
# ---------------------------------------------------------------------------
function choose_solver(p)
    # Rough stiffness estimate: ratio of fastest to slowest rate
    tx_max = max(p[1], p[2])
    deg_min = min(p[7], p[8])
    stiffness_ratio = tx_max / (deg_min + 1e-12)
    return stiffness_ratio > 50 ? Rodas5P() : Tsit5()
end


# ---------------------------------------------------------------------------
# Run a single simulation from given initial conditions
# ---------------------------------------------------------------------------
function _single_sim(p_vec, u0, tspan, solver; saveat=nothing)
    prob = ODEProblem(toggle_rhs!, u0, tspan, p_vec)
    if isnothing(saveat)
        sol = solve(prob, solver, reltol=1e-8, abstol=1e-10)
    else
        sol = solve(prob, solver, saveat=saveat, reltol=1e-8, abstol=1e-10)
    end
    return sol
end


# ---------------------------------------------------------------------------
# Steady-state detection: relative std in last 20% of trajectory < 1%
# ---------------------------------------------------------------------------
function _reached_ss(sol, species_idx=3)
    n = length(sol.t)
    n < 50 && return false
    window = sol[species_idx, Int(round(0.8*n)):end]
    μ = mean(window)
    return μ > 0 ? std(window)/μ < 0.01 : std(window) < 1e-6
end


# ---------------------------------------------------------------------------
# Main entry: two-start protocol → JSON
# ---------------------------------------------------------------------------
function toggle_two_start(json_in::AbstractString)
    cfg = JSON3.read(json_in)

    # Parameters
    tx_A       = Float64(get(cfg, :tx_A,       1.0))
    tx_B       = Float64(get(cfg, :tx_B,       1.0))
    tl_A       = Float64(get(cfg, :tl_A,       1.0))
    tl_B       = Float64(get(cfg, :tl_B,       1.0))
    Kd         = Float64(get(cfg, :Kd,         1.0))
    n          = Float64(get(cfg, :n,           2.0))
    deg_mRNA   = Float64(get(cfg, :deg_mRNA,   0.1))
    deg_protein= Float64(get(cfg, :deg_protein,0.01))
    leakiness  = Float64(get(cfg, :leakiness,  1e-4))
    sim_time   = Float64(get(cfg, :sim_time,   1000.0))
    n_points   = Int(get(cfg, :n_points,       201))

    p = [tx_A, tx_B, tl_A, tl_B, Kd, n, deg_mRNA, deg_protein, leakiness]
    tspan  = (0.0, sim_time)
    saveat = collect(range(0.0, sim_time; length=n_points))
    solver = choose_solver(p)

    # High-A start: [mRNA_A, mRNA_B, A, B]
    u0_hA = [1.0, 0.0, 10.0, 0.01]
    sol_hA = _single_sim(p, u0_hA, tspan, solver; saveat=saveat)

    # High-B start
    u0_hB = [0.0, 1.0, 0.01, 10.0]
    sol_hB = _single_sim(p, u0_hB, tspan, solver; saveat=saveat)

    ss_A_hA = sol_hA[3, end]
    ss_B_hA = sol_hA[4, end]
    ss_A_hB = sol_hB[3, end]
    ss_B_hB = sol_hB[4, end]

    result = Dict(
        "simulation_successful"  => successful_retcode(sol_hA) && successful_retcode(sol_hB),
        "backend"                => "diffeq_jl",
        "solver"                 => string(typeof(solver)),
        "steady_state_A_highA"   => ss_A_hA,
        "steady_state_B_highA"   => ss_B_hA,
        "steady_state_A_highB"   => ss_A_hB,
        "steady_state_B_highB"   => ss_B_hB,
        "reached_steady_state"   => _reached_ss(sol_hA) && _reached_ss(sol_hB),
        "time"                   => collect(saveat),
        "result_highA" => Dict(
            "time"    => collect(saveat),
            "mRNA_A"  => sol_hA[1, :],
            "mRNA_B"  => sol_hA[2, :],
            "A"       => sol_hA[3, :],
            "B"       => sol_hA[4, :],
            "final_A" => ss_A_hA,
            "final_B" => ss_B_hA,
            "reached_steady_state" => _reached_ss(sol_hA),
        ),
        "result_highB" => Dict(
            "time"    => collect(saveat),
            "mRNA_A"  => sol_hB[1, :],
            "mRNA_B"  => sol_hB[2, :],
            "A"       => sol_hB[3, :],
            "B"       => sol_hB[4, :],
            "final_A" => ss_A_hB,
            "final_B" => ss_B_hB,
            "reached_steady_state" => _reached_ss(sol_hB),
        ),
        "retcode_highA" => string(sol_hA.retcode),
        "retcode_highB" => string(sol_hB.retcode),
    )

    return JSON3.write(result)
end


# ---------------------------------------------------------------------------
# SDE (Chemical Langevin Equation) entry point
# ---------------------------------------------------------------------------

function toggle_diffusion!(du, u, p, t)
    mRNA_A, mRNA_B, A, B = max.(u, 0.0)
    tx_A, tx_B, tl_A, tl_B, Kd, n,
    deg_mRNA, deg_protein, leakiness = p

    Kd_n   = Kd^n
    hill_B = Kd_n / (Kd_n + B^n + 1e-10)
    hill_A = Kd_n / (Kd_n + A^n + 1e-10)

    # Diagonal noise: sqrt of each production/degradation rate (CLE)
    vol = Float64(1e3)   # effective compartment volume (molecule scale)
    du[1] = sqrt(abs(tx_A * hill_B + leakiness + deg_mRNA * mRNA_A) / vol)
    du[2] = sqrt(abs(tx_B * hill_A + leakiness + deg_mRNA * mRNA_B) / vol)
    du[3] = sqrt(abs(tl_A * mRNA_A + deg_protein * A) / vol)
    du[4] = sqrt(abs(tl_B * mRNA_B + deg_protein * B) / vol)
end


function toggle_sde_ensemble(json_in::AbstractString)
    cfg     = JSON3.read(json_in)
    n_runs  = Int(get(cfg, :n_runs, 50))
    seed    = Int(get(cfg, :seed, 0))
    sim_time= Float64(get(cfg, :sim_time, 500.0))
    n_points= Int(get(cfg, :n_points, 101))

    tx_A       = Float64(get(cfg, :tx_A,       1.0))
    tx_B       = Float64(get(cfg, :tx_B,       1.0))
    tl_A       = Float64(get(cfg, :tl_A,       1.0))
    tl_B       = Float64(get(cfg, :tl_B,       1.0))
    Kd         = Float64(get(cfg, :Kd,         1.0))
    n_hill     = Float64(get(cfg, :n,          2.0))
    deg_mRNA   = Float64(get(cfg, :deg_mRNA,  0.1))
    deg_protein= Float64(get(cfg, :deg_protein,0.01))
    leakiness  = Float64(get(cfg, :leakiness,  1e-4))

    # Initial condition from config (highA or highB)
    u0 = [
        Float64(get(cfg, :mRNA_A0, 1.0)),
        Float64(get(cfg, :mRNA_B0, 0.0)),
        Float64(get(cfg, :A0, 10.0)),
        Float64(get(cfg, :B0, 0.01)),
    ]

    p = [tx_A, tx_B, tl_A, tl_B, Kd, n_hill, deg_mRNA, deg_protein, leakiness]
    tspan  = (0.0, sim_time)
    saveat = collect(range(0.0, sim_time; length=n_points))

    prob = SDEProblem(toggle_rhs!, toggle_diffusion!, u0, tspan, p,
                      noise_rate_prototype=zeros(4))

    # Modify u0 per trajectory for ensemble
    function prob_func(prob, i, repeat)
        rng = Xoshiro(seed + i)
        u0_i = u0 .+ 0.1 .* randn(rng, 4)
        remake(prob, u0=max.(u0_i, 0.0))
    end

    ensemble_prob = EnsembleProblem(prob; prob_func=prob_func)
    sim = solve(ensemble_prob, EM(), EnsembleThreads();
                trajectories=n_runs, dt=0.05, saveat=saveat)

    # Collect final values
    final_A = [s[3, end] for s in sim]
    final_B = [s[4, end] for s in sim]
    mean_A  = mean(hcat([s[3, :] for s in sim]...), dims=2)[:, 1]
    mean_B  = mean(hcat([s[4, :] for s in sim]...), dims=2)[:, 1]

    result = Dict(
        "simulation_successful"    => true,
        "backend"                  => "sde_jl_cle",
        "n_runs"                   => n_runs,
        "final_A_distribution"     => final_A,
        "final_B_distribution"     => final_B,
        "mean_A"                   => mean_A,
        "mean_B"                   => mean_B,
        "time"                     => collect(saveat),
    )
    return JSON3.write(result)
end


# ---------------------------------------------------------------------------
# Ensemble sweep over parameter sets (one start per member by default)
# ---------------------------------------------------------------------------
function _read_params(cfg, prefix::String="")
    return [
        Float64(get(cfg, Symbol(prefix * "tx_A"),        1.0)),
        Float64(get(cfg, Symbol(prefix * "tx_B"),        1.0)),
        Float64(get(cfg, Symbol(prefix * "tl_A"),        1.0)),
        Float64(get(cfg, Symbol(prefix * "tl_B"),        1.0)),
        Float64(get(cfg, Symbol(prefix * "Kd"),          1.0)),
        Float64(get(cfg, Symbol(prefix * "n"),           2.0)),
        Float64(get(cfg, Symbol(prefix * "deg_mRNA"),    0.1)),
        Float64(get(cfg, Symbol(prefix * "deg_protein"), 0.01)),
        Float64(get(cfg, Symbol(prefix * "leakiness"),   1e-4)),
    ]
end

function toggle_ensemble(json_in::AbstractString)
    cfg      = JSON3.read(json_in)
    sim_time = Float64(get(cfg, :sim_time, 1000.0))
    n_points = Int(get(cfg, :n_points, 201))
    start    = String(get(cfg, :start, "highA"))
    param_sets = [_read_params(ps) for ps in get(cfg, :param_sets, [])]
    isempty(param_sets) && return JSON3.write(Dict(
        "simulation_successful" => false,
        "error" => "toggle_ensemble requires a non-empty 'param_sets' array",
        "results" => [],
    ))

    u0 = start == "highB" ? [0.0, 1.0, 0.01, 10.0] : [1.0, 0.0, 10.0, 0.01]
    tspan  = (0.0, sim_time)
    saveat = collect(range(0.0, sim_time; length=n_points))

    function prob_func(prob, i, repeat)
        p_i = param_sets[i]
        remake(prob; p=p_i, u0=u0)
    end

    base = ODEProblem(toggle_rhs!, u0, tspan, param_sets[1])
    eprob = EnsembleProblem(base; prob_func=prob_func)
    sim = solve(eprob, Tsit5(), EnsembleThreads();
                trajectories=length(param_sets),
                saveat=saveat, reltol=1e-8, abstol=1e-10)

    results = [Dict(
        "steady_state_A" => sim[i][3, end],
        "steady_state_B" => sim[i][4, end],
        "retcode" => string(sim[i].retcode),
        "success" => successful_retcode(sim[i]),
    ) for i in eachindex(sim)]

    return JSON3.write(Dict(
        "simulation_successful" => all(r["success"] for r in results),
        "backend" => "ensemble_jl",
        "start" => start,
        "n_members" => length(results),
        "time" => saveat,
        "results" => results,
    ))
end
