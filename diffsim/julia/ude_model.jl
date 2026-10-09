# ude_model.jl
# =============================================================================
# Universal Differential Equation (UDE) for the Toggle Switch
#
# The "known" structure of the toggle switch ODE is kept intact, but the
# Hill repression term  f(X) = Kd^n / (Kd^n + X^n)  is replaced by a small
# Lux.jl neural network that learns the regulatory function from data.
#
# Architecture
# ------------
#   input:  [A, B]   (normalised by their running maximum)
#   output: [phi_A, phi_B]   — learned repression fractions ∈ (0,1)
#   layers: Dense(2→16, tanh) → Dense(16→16, tanh) → Dense(16→2, sigmoid)
#
# The UDE ODE system:
#   d(mRNA_A)/dt = tx_A * phi_A + leakiness - deg_mRNA * mRNA_A
#   d(mRNA_B)/dt = tx_B * phi_B + leakiness - deg_mRNA * mRNA_B
#   d(A)/dt      = tl_A * mRNA_A - deg_protein * A
#   d(B)/dt      = tl_B * mRNA_B - deg_protein * B
#
# Exported functions (called from Python via JuliaBridge)
# -------------------------------------------------------
#   ude_train(json_in)    -> JSON with {weights, loss_history, learned_hill}
#   ude_predict(json_in)  -> JSON with {phi_A_grid, phi_B_grid}
# =============================================================================

using Optimisers, Zygote, SciMLSensitivity, OrdinaryDiffEq
using SciMLBase: successful_retcode
using Optimization, OptimizationOptimisers, OptimizationOptimJL
using Statistics, Random, JSON3

# Lux (neural-network library) is OPTIONAL and loaded lazily (see _lux_ok()).
# Rationale: released Lux versions can lag behind the newest Julia release
# (e.g. Lux 1.4 fails to precompile on Julia 1.12 over the `public` keyword).
# A hard `using Lux` here would break the whole Python↔Julia bridge, so the
# UDE entry points below degrade to a clear error — and the Python layer
# falls back to its Hill-fit surrogate — when Lux cannot load.
const _LUX_STATE = Ref{Symbol}(:unknown)  # :unknown | :ok | :missing

function _lux_ok()
    _LUX_STATE[] == :ok && return true
    _LUX_STATE[] == :missing && return false
    if get(ENV, "GENETIC_TOGGLE_NO_LUX", "0") == "1"
        _LUX_STATE[] = :missing
        return false
    end
    try
        @eval using Lux
        _LUX_STATE[] = :ok
        return true
    catch
        _LUX_STATE[] = :missing
        return false
    end
end

function _require_lux()
    _lux_ok() || error(
        "ude_model: Lux.jl is unavailable in this Julia environment " *
        "(e.g. the installed Lux release does not support this Julia version). " *
        "Use the Python Hill-fit surrogate fallback instead.")
end

# Local logistic sigmoid (avoids an extra NNlib dependency for one function).
_sigmoid(x) = 1.0 / (1.0 + exp(-x))

# ---------------------------------------------------------------------------
# Neural network architecture
# ---------------------------------------------------------------------------
function build_nn(hidden::Int=16)
    return Chain(
        Dense(2, hidden, tanh),
        Dense(hidden, hidden, tanh),
        Dense(hidden, 2, _sigmoid),   # output ∈ (0,1) = repression fraction
    )
end


# ---------------------------------------------------------------------------
# UDE right-hand side
# ---------------------------------------------------------------------------
function _nn_repression(nn, ps, st, A::Real, B::Real)
    # Lux layers take (features × batch) matrices; single point = one column.
    x = reshape([A / (A + B + 1e-6), B / (A + B + 1e-6)], 2, 1)
    phi, _ = Lux.apply(nn, x, ps, st)
    return phi[1], phi[2]
end

function ude_rhs!(du, u, p_all, t, nn, ps, st)
    mRNA_A, mRNA_B, A, B = max.(u, 0.0)

    # ODE parameters (known)
    tx_A, tx_B, tl_A, tl_B, deg_mRNA, deg_protein, leakiness = p_all

    phi_A, phi_B = _nn_repression(nn, ps, st, A, B)

    du[1] = tx_A * phi_A + leakiness - deg_mRNA * mRNA_A
    du[2] = tx_B * phi_B + leakiness - deg_mRNA * mRNA_B
    du[3] = tl_A * mRNA_A - deg_protein * A
    du[4] = tl_B * mRNA_B - deg_protein * B
end


# ---------------------------------------------------------------------------
# Loss: sum of squared residuals over all observed trajectories
# ---------------------------------------------------------------------------
function make_loss(nn, st, trajectories, ode_params, tspan, solver)
    function loss(ps, _)
        total = 0.0
        for traj in trajectories
            t_obs = traj["time"]
            A_obs = traj["A"]
            B_obs = traj["B"]
            u0    = [traj["mRNA_A0"], traj["mRNA_B0"], A_obs[1], B_obs[1]]

            rhs! = (du, u, p, t) -> ude_rhs!(du, u, p, t, nn, ps, st)
            prob  = ODEProblem(rhs!, u0, tspan, ode_params)
            sol   = solve(prob, solver, saveat=t_obs,
                          sensealg=InterpolatingAdjoint(autojacvec=ReverseDiffVJP(true)),
                          reltol=1e-6, abstol=1e-8)

            if !successful_retcode(sol)
                total += 1e6
                continue
            end

            A_pred = sol[3, :]
            B_pred = sol[4, :]
            total += sum((A_pred .- A_obs).^2) + sum((B_pred .- B_obs).^2)
        end
        return total / length(trajectories)
    end
    return loss
end


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------
function ude_train(json_in::AbstractString)
    _require_lux()
    cfg = JSON3.read(json_in)

    # Hyper-parameters
    n_epochs_adam  = Int(get(cfg, :n_epochs_adam,  300))
    n_epochs_bfgs  = Int(get(cfg, :n_epochs_bfgs,  200))
    lr             = Float64(get(cfg, :learning_rate, 1e-3))
    seed_val       = Int(get(cfg, :seed, 42))
    hidden         = Int(get(cfg, :hidden_units, 16))

    # Known ODE parameters (from wild-type)
    tx_A       = Float64(get(cfg, :tx_A,       1.0))
    tx_B       = Float64(get(cfg, :tx_B,       1.0))
    tl_A       = Float64(get(cfg, :tl_A,       1.0))
    tl_B       = Float64(get(cfg, :tl_B,       1.0))
    deg_mRNA   = Float64(get(cfg, :deg_mRNA,   0.1))
    deg_protein= Float64(get(cfg, :deg_protein,0.01))
    leakiness  = Float64(get(cfg, :leakiness,  1e-4))
    ode_params = [tx_A, tx_B, tl_A, tl_B, deg_mRNA, deg_protein, leakiness]

    sim_time = Float64(get(cfg, :sim_time, 500.0))
    tspan    = (0.0, sim_time)

    # Training trajectories: list of {time, A, B, mRNA_A0, mRNA_B0}
    trajectories = [Dict(
        "time"    => Float64.(t["time"]),
        "A"       => Float64.(t["A"]),
        "B"       => Float64.(t["B"]),
        "mRNA_A0" => Float64(get(t, "mRNA_A0", 1.0)),
        "mRNA_B0" => Float64(get(t, "mRNA_B0", 0.0)),
    ) for t in cfg[:trajectories]]

    # Build NN
    rng = Xoshiro(seed_val)
    nn  = build_nn(hidden)
    ps, st = Lux.setup(rng, nn)
    ps_flat, unflatten = Optimisers.destructure(ps)

    solver = Tsit5()
    loss_fn = make_loss(nn, st,
                        trajectories, ode_params, tspan, solver)

    loss_history = Float64[]

    cb = (state, l) -> begin
        push!(loss_history, l)
        if length(loss_history) % 50 == 0
            @info "Epoch $(length(loss_history))  loss = $(round(l, digits=6))"
        end
        return false
    end

    # Stage 1: Adam
    opt_adam = OptimizationOptimisers.Adam(lr)
    opt_prob = OptimizationProblem((p, _) -> loss_fn(unflatten(p), nothing),
                                   ps_flat, nothing)
    result1  = solve(opt_prob, opt_adam; maxiters=n_epochs_adam, callback=cb)
    ps_flat  = result1.u

    # Stage 2: BFGS refinement (Optim.jl LBFGS via OptimizationOptimJL)
    opt_bfgs = LBFGS()
    opt_prob2 = OptimizationProblem((p, _) -> loss_fn(unflatten(p), nothing),
                                    ps_flat, nothing)
    result2  = solve(opt_prob2, opt_bfgs; maxiters=n_epochs_bfgs, callback=cb)
    ps_final = result2.u

    # Reconstruct learned Hill function on a grid
    n_grid = 40
    A_grid = collect(range(0.0, 20.0; length=n_grid))
    B_grid = collect(range(0.0, 20.0; length=n_grid))
    ps_struct = unflatten(ps_final)
    phi_A_grid = zeros(n_grid, n_grid)
    phi_B_grid = zeros(n_grid, n_grid)
    for (i, a) in enumerate(A_grid), (j, b) in enumerate(B_grid)
        phi_A_grid[i, j], phi_B_grid[i, j] =
            _nn_repression(nn, ps_struct, st, a, b)
    end

    result = Dict(
        "weights"        => ps_final,
        "hidden_units"   => hidden,
        "loss_history"   => loss_history,
        "final_loss"     => loss_history[end],
        "n_epochs_total" => length(loss_history),
        "A_grid"         => A_grid,
        "B_grid"         => B_grid,
        "phi_A_grid"     => [phi_A_grid[i, :] for i in 1:n_grid],
        "phi_B_grid"     => [phi_B_grid[i, :] for i in 1:n_grid],
    )
    return JSON3.write(result)
end


# ---------------------------------------------------------------------------
# Inference entry point: evaluate a trained UDE at query points.
# Rebuilds the parameter structure from the flat weight vector returned by
# ude_train (same `hidden_units` required).
# ---------------------------------------------------------------------------
function ude_predict(json_in::AbstractString)
    _require_lux()
    cfg    = JSON3.read(json_in)
    hidden = Int(get(cfg, :hidden_units, 16))
    weights = Float64.(cfg[:weights])
    A_q = Float64.(get(cfg, :A_query, [1.0, 5.0]))
    B_q = Float64.(get(cfg, :B_query, [5.0, 1.0]))
    seed_val = Int(get(cfg, :seed, 42))

    nn = build_nn(hidden)
    template_ps, st = Lux.setup(Xoshiro(seed_val), nn)
    _, unflatten = Optimisers.destructure(template_ps)
    length(weights) == length(Optimisers.destructure(template_ps)[1]) ||
        error("ude_predict: weights length $(length(weights)) does not match " *
              "a hidden=$hidden network")
    ps = unflatten(weights)

    phi_A = Float64[]
    phi_B = Float64[]
    for (a, b) in zip(A_q, B_q)
        pa, pb = _nn_repression(nn, ps, st, a, b)
        push!(phi_A, pa)
        push!(phi_B, pb)
    end
    return JSON3.write(Dict(
        "phi_A" => phi_A,
        "phi_B" => phi_B,
        "n_points" => length(phi_A),
    ))
end
