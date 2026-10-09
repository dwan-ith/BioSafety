# parameter_estimation.jl
# =============================================================================
# Inverse Problem: recover toggle switch parameters from noisy time-course data
#
# Uses SciMLSensitivity (InterpolatingAdjoint) for gradient computation
# and Optimization.jl with multi-start Adam → BFGS to avoid local minima.
#
# Exported functions (called from Python via JuliaBridge)
# -------------------------------------------------------
#   estimate_parameters(json_in)
#       Input JSON keys:
#         time          : [float]  — observation time points
#         A_obs         : [float]  — observed protein A
#         B_obs         : [float]  — observed protein B
#         n_starts      : int      — number of random initialisations (default 8)
#         bounds        : {param -> [lo, hi]}
#         seed          : int
#       Returns JSON:
#         params_mean   : {tx_A, tx_B, tl_A, tl_B, Kd, n}
#         params_std    : {same keys}
#         best_loss     : float
#         convergence_rate : float  — fraction of starts that converged
#         all_estimates : [[params per start]]
# =============================================================================

using OrdinaryDiffEq, SciMLSensitivity
using SciMLBase: successful_retcode
using Optimization, OptimizationOptimisers, OptimizationOptimJL
using Statistics, Random, JSON3
# NOTE: ReverseDiffVJP is re-exported by SciMLSensitivity; no direct import.


# Reuse toggle_rhs! from toggle_ode.jl (loaded before this file)

# ---------------------------------------------------------------------------
# Parameter encoding: work in log-space for positivity and better conditioning
# ---------------------------------------------------------------------------
PARAM_NAMES = ["tx_A", "tx_B", "tl_A", "tl_B", "Kd", "n"]

DEFAULT_BOUNDS = Dict(
    "tx_A" => (1e-3, 50.0),
    "tx_B" => (1e-3, 50.0),
    "tl_A" => (1e-3, 50.0),
    "tl_B" => (1e-3, 50.0),
    "Kd"   => (1e-2, 100.0),
    "n"    => (1.0, 6.0),
)

function _encode(p_named::Dict, bounds::Dict)
    # Map physical params → unconstrained space via log or logit
    encoded = Float64[]
    for name in PARAM_NAMES
        lo, hi = bounds[name]
        val = clamp(Float64(p_named[name]), lo + 1e-12, hi - 1e-12)
        push!(encoded, log((val - lo) / (hi - val)))   # logit-like transform
    end
    return encoded
end

function _decode(z::AbstractVector, bounds::Dict)
    params = Dict{String,Float64}()
    for (i, name) in enumerate(PARAM_NAMES)
        lo, hi = bounds[name]
        val = lo + (hi - lo) / (1.0 + exp(-z[i]))     # inverse logit
        params[name] = val
    end
    return params
end


# ---------------------------------------------------------------------------
# ODE solve + MSE loss for one set of parameters
# ---------------------------------------------------------------------------
function _trajectory_loss(z, bounds, t_obs, A_obs, B_obs,
                           fixed_p, u0, solver)
    p_named = _decode(z, bounds)

    # Full parameter vector for toggle_rhs!
    p = [
        p_named["tx_A"], p_named["tx_B"],
        p_named["tl_A"], p_named["tl_B"],
        p_named["Kd"],   p_named["n"],
        fixed_p["deg_mRNA"], fixed_p["deg_protein"], fixed_p["leakiness"],
    ]

    prob = ODEProblem(toggle_rhs!, u0, (t_obs[1], t_obs[end]), p)
    sol  = solve(prob, solver,
                 saveat=t_obs,
                 sensealg=InterpolatingAdjoint(autojacvec=ReverseDiffVJP(true)),
                 reltol=1e-6, abstol=1e-8)

    successful_retcode(sol) || return 1e8

    A_pred = sol[3, :]
    B_pred = sol[4, :]
    loss = sum((A_pred .- A_obs).^2) + sum((B_pred .- B_obs).^2)
    return loss / length(t_obs)
end


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------
function estimate_parameters(json_in::AbstractString)
    cfg = JSON3.read(json_in)

    t_obs = Float64.(cfg[:time])
    A_obs = Float64.(cfg[:A_obs])
    B_obs = Float64.(cfg[:B_obs])
    n_starts = Int(get(cfg, :n_starts, 8))
    seed_val  = Int(get(cfg, :seed, 0))
    n_iter_adam = Int(get(cfg, :n_iter_adam, 500))
    n_iter_bfgs = Int(get(cfg, :n_iter_bfgs, 300))

    # Fixed (not estimated) parameters
    fixed_p = Dict(
        "deg_mRNA"    => Float64(get(cfg, :deg_mRNA,    0.1)),
        "deg_protein" => Float64(get(cfg, :deg_protein, 0.01)),
        "leakiness"   => Float64(get(cfg, :leakiness,   1e-4)),
    )

    # Initial conditions inferred from first observation
    u0 = [
        Float64(get(cfg, :mRNA_A0, 1.0)),
        Float64(get(cfg, :mRNA_B0, 0.0)),
        A_obs[1],
        B_obs[1],
    ]

    # Merge user bounds with defaults
    bounds = copy(DEFAULT_BOUNDS)
    if haskey(cfg, :bounds)
        for (k, v) in pairs(cfg[:bounds])
            key = string(k)
            if key in PARAM_NAMES
                bounds[key] = (Float64(v[1]), Float64(v[2]))
            end
        end
    end

    solver = Tsit5()
    all_estimates = Vector{Dict}()
    best_loss  = Inf
    best_params = Dict{String,Float64}()

    rng = Xoshiro(seed_val)

    for start_i in 1:n_starts
        # Random initialisation in physical space
        p0_named = Dict(
            name => bounds[name][1] + rand(rng) * (bounds[name][2] - bounds[name][1])
            for name in PARAM_NAMES
        )
        z0 = _encode(p0_named, bounds)

        loss_fn = (z, _) -> _trajectory_loss(z, bounds, t_obs, A_obs, B_obs,
                                              fixed_p, u0, solver)

        # Adam warm-up
        prob1  = OptimizationProblem(loss_fn, z0, nothing)
        res1   = solve(prob1, OptimizationOptimisers.Adam(1e-2); maxiters=n_iter_adam)
        z_mid  = res1.u

        # BFGS refinement (Optim.jl LBFGS via OptimizationOptimJL)
        prob2  = OptimizationProblem(loss_fn, z_mid, nothing)
        res2   = solve(prob2, LBFGS(); maxiters=n_iter_bfgs)
        z_final = res2.u

        l_final = loss_fn(z_final, nothing)
        p_final = _decode(z_final, bounds)

        push!(all_estimates, Dict("params" => p_final, "loss" => l_final))

        if l_final < best_loss
            best_loss   = l_final
            best_params = p_final
        end
    end

    # Summary statistics over all converged starts
    converged = filter(e -> e["loss"] < 1e6, all_estimates)
    conv_rate = length(converged) / n_starts

    params_mean = Dict{String,Float64}()
    params_std  = Dict{String,Float64}()
    if !isempty(converged)
        for name in PARAM_NAMES
            vals = [e["params"][name] for e in converged]
            params_mean[name] = mean(vals)
            # population std (corrected=false): single-start fits give 0, not NaN
            params_std[name]  = std(vals; corrected=false)
        end
    else
        params_mean = best_params
        params_std  = Dict(name => NaN for name in PARAM_NAMES)
    end

    result = Dict(
        "params_mean"      => params_mean,
        "params_std"       => params_std,
        "best_loss"        => best_loss,
        "convergence_rate" => conv_rate,
        "n_starts"         => n_starts,
        "all_estimates"    => all_estimates,
    )
    return JSON3.write(result)
end
