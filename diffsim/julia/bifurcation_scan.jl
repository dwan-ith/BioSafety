# bifurcation_scan.jl
# =============================================================================
# Bifurcation analysis for the toggle switch.
#
# Strategy (robust by design):
#   1. Sequential continuation: Newton solves (analytic Jacobian) march along
#      the sweep parameter from two starts; bistable↔monostable transitions
#      mark fold (saddle-node) points. This always runs.
#   2. BifurcationKit.jl pseudo-arclength continuation refines/adds fold
#      points when it succeeds; its output is merged and deduplicated.
#
# Exported functions
# ------------------
#   bifurcation_1d(json_in)
#       Sweep one parameter (e.g., tx_A) and find fold points.
#       Returns: {branch_x, branch_A_ss, branch_B_ss, fold_points}
#
#   bifurcation_2d(json_in)
#       Compute the fold curve in a 2-parameter plane (e.g., tx_A vs Kd).
#       Returns: {fold_curve_x, fold_curve_y, interior_bistable}
# =============================================================================

using OrdinaryDiffEq, LinearAlgebra, JSON3
using Setfield: @lens

# BifurcationKit is OPTIONAL and loaded lazily (see _bk_available below).
# Rationale: some released BifurcationKit versions do not precompile on newer
# Julia releases (e.g. 0.3.x on Julia 1.12). A hard `using` here would break
# the entire Python↔Julia bridge, including the ODE/SDE entry points that do
# not need continuation at all. The sequential Newton grid below always runs.

# ---------------------------------------------------------------------------
# Algebraic steady-state equations  F(u, p) = 0
#   u = [mRNA_A, mRNA_B, A, B]
#   Solve with rhs = 0
# ---------------------------------------------------------------------------
# NOTE: toggle_F! is defined in toggle_ode.jl when the full bridge is loaded;
# define it here only if missing so this file also works standalone.
if !isdefined(Main, :toggle_F!)
    function toggle_F!(F, u, p)
        mRNA_A, mRNA_B, A, B = max.(u, 0.0)
        tx_A, tx_B, tl_A, tl_B, Kd, n,
        deg_mRNA, deg_protein, leakiness = p

        Kd_n   = Kd^n
        hill_B = Kd_n / (Kd_n + B^n + 1e-10)
        hill_A = Kd_n / (Kd_n + A^n + 1e-10)

        F[1] = tx_A * hill_B + leakiness - deg_mRNA * mRNA_A
        F[2] = tx_B * hill_A + leakiness - deg_mRNA * mRNA_B
        F[3] = tl_A * mRNA_A - deg_protein * A
        F[4] = tl_B * mRNA_B - deg_protein * B
    end
end


# ---------------------------------------------------------------------------
# Analytic Jacobian (exact — replaces finite differences for BifurcationKit)
# ---------------------------------------------------------------------------
function toggle_J(u, p)
    mRNA_A, mRNA_B, A, B = max.(u, 0.0)
    tx_A, tx_B, tl_A, tl_B, Kd, n,
    deg_mRNA, deg_protein, leakiness = p
    Kd_n = Kd^n
    dB = Kd_n + B^n + 1e-10
    dA = Kd_n + A^n + 1e-10
    dhB = -Kd_n * n * (B > 0 ? B^(n - 1) : 0.0) / dB^2
    dhA = -Kd_n * n * (A > 0 ? A^(n - 1) : 0.0) / dA^2
    J = zeros(4, 4)
    J[1, 1] = -deg_mRNA
    J[1, 4] = tx_A * dhB
    J[2, 2] = -deg_mRNA
    J[2, 3] = tx_B * dhA
    J[3, 1] = tl_A
    J[3, 3] = -deg_protein
    J[4, 2] = tl_B
    J[4, 4] = -deg_protein
    return J
end


# ---------------------------------------------------------------------------
# Lazy, memoised BifurcationKit availability probe.
# ---------------------------------------------------------------------------
const _BK_STATE = Ref{Symbol}(:unknown)  # :unknown | :ok | :missing

function _bk_available()
    _BK_STATE[] == :ok && return true
    _BK_STATE[] == :missing && return false
    if get(ENV, "GENETIC_TOGGLE_NO_BK", "0") == "1"
        _BK_STATE[] = :missing
        return false
    end
    try
        @eval using BifurcationKit
        _BK_STATE[] = :ok
        return true
    catch
        _BK_STATE[] = :missing
        return false
    end
end

# ---------------------------------------------------------------------------
# BifurcationKit pseudo-arclength continuation attempt.
# Returns fold parameter values found by BK, or Float64[] on any failure
# (including BK being unloadable on this Julia version).
# The grid sweep below always runs, so results never depend on BK alone.
# ---------------------------------------------------------------------------
function _bifkit_folds(F!, J!, u0, p0, p_sym, p_range)
    _bk_available() || return Float64[]
    try
        # BifurcationKit v0.2/v0.3 compatible: BifurcationProblem with lens
        lens = p_sym == :tx_A ? (@lens _[1]) :
               p_sym == :tx_B ? (@lens _[2]) :
               p_sym == :tl_A ? (@lens _[3]) :
               p_sym == :tl_B ? (@lens _[4]) :
               p_sym == :Kd   ? (@lens _[5]) : (@lens _[1])
        prob = BifurcationProblem(F!, u0, p0, lens;
                                  J = J!,
                                  record_from_solution = (x, p) -> (A = x[3], B = x[4]))
        ds0 = (p_range[2] - p_range[1]) / 120
        opts = ContinuationPar(p_min = p_range[1], p_max = p_range[2],
                               ds = ds0, dsmax = (p_range[2] - p_range[1]) / 20,
                               detect_bifurcation = 3, n_inversion = 4)
        br = continuation(prob, PALC(), opts)
        folds = Float64[]
        for sp in br.specialpoint
            if getproperty(sp, :type, :none) == :fold
                push!(folds, Float64(sp.param))
            end
        end
        return folds
    catch
        return Float64[]
    end
end


# ---------------------------------------------------------------------------
# 1-D bifurcation scan
# ---------------------------------------------------------------------------
function bifurcation_1d(json_in::AbstractString)
    cfg = JSON3.read(json_in)

    # Base parameters
    tx_A       = Float64(get(cfg, :tx_A,       1.0))
    tx_B       = Float64(get(cfg, :tx_B,       1.0))
    tl_A       = Float64(get(cfg, :tl_A,       1.0))
    tl_B       = Float64(get(cfg, :tl_B,       1.0))
    Kd         = Float64(get(cfg, :Kd,         1.0))
    n_hill     = Float64(get(cfg, :n,          2.0))
    deg_mRNA   = Float64(get(cfg, :deg_mRNA,   0.1))
    deg_protein= Float64(get(cfg, :deg_protein,0.01))
    leakiness  = Float64(get(cfg, :leakiness,  1e-4))

    sweep_param = String(get(cfg, :sweep_param, "tx_A"))
    p_start     = Float64(get(cfg, :p_start,    0.1))
    p_end       = Float64(get(cfg, :p_end,      10.0))
    n_steps     = Int(get(cfg, :n_steps,         80))

    base_p = [tx_A, tx_B, tl_A, tl_B, Kd, n_hill,
              deg_mRNA, deg_protein, leakiness]

    # Map sweep_param name to index
    param_idx = Dict(
        "tx_A"=>1, "tx_B"=>2, "tl_A"=>3, "tl_B"=>4,
        "Kd"=>5, "n"=>6,
    )
    pidx = get(param_idx, sweep_param, 1)

    sweep_vals = collect(range(p_start, p_end; length=n_steps))
    branch_x   = Float64[]
    branch_A   = Float64[]
    branch_B   = Float64[]
    fold_points = Dict{String,Any}[]

    prev_bistable = false

    for pval in sweep_vals
        p_cur = copy(base_p)
        p_cur[pidx] = pval

        # Find steady states from two starting points
        u0_hA = [1.0, 0.0, 10.0, 0.01]
        u0_hB = [0.0, 1.0, 0.01, 10.0]

        # Simple Newton iteration
        ss_hA = _newton_ss(toggle_F!, u0_hA, p_cur)
        ss_hB = _newton_ss(toggle_F!, u0_hB, p_cur)

        A_diff = abs(ss_hA[3] - ss_hB[3])

        push!(branch_x, pval)
        push!(branch_A, ss_hA[3])
        push!(branch_B, ss_hA[4])

        # Fold detection: transition bistable ↔ monostable
        currently_bistable = A_diff > 0.5
        if prev_bistable != currently_bistable && length(branch_x) > 1
            push!(fold_points, Dict(
                "param_value" => pval,
                "param_name"  => sweep_param,
                "type"        => currently_bistable ? "SN_upper" : "SN_lower",
                "A_diff"      => A_diff,
            ))
        end
        prev_bistable = currently_bistable
    end

    # Supplement grid folds with BifurcationKit PALC folds (deduplicated).
    # BK runs from the high-A steady state at mid-range; any failure leaves
    # the grid result untouched.
    try
        p_mid = copy(base_p)
        p_mid[pidx] = 0.5 * (p_start + p_end)
        u0_bk = _newton_ss(toggle_F!, [1.0, 0.0, 10.0, 0.01], p_mid)
        for pf in _bifkit_folds(toggle_F!, toggle_J, u0_bk, p_mid,
                                Symbol(sweep_param), (p_start, p_end))
            if p_start <= pf <= p_end &&
               all(abs(f["param_value"] - pf) > 1e-3 for f in fold_points)
                push!(fold_points, Dict(
                    "param_value" => pf,
                    "param_name"  => sweep_param,
                    "type"        => "fold_bk",
                    "A_diff"      => NaN,
                ))
            end
        end
        sort!(fold_points; by = f -> f["param_value"])
    catch
    end

    result = Dict(
        "sweep_param"  => sweep_param,
        "branch_x"     => branch_x,
        "branch_A_ss"  => branch_A,
        "branch_B_ss"  => branch_B,
        "fold_points"  => fold_points,
        "n_fold_points"=> length(fold_points),
    )
    return JSON3.write(result)
end


# ---------------------------------------------------------------------------
# 2-D fold curve scan
# ---------------------------------------------------------------------------
function bifurcation_2d(json_in::AbstractString)
    cfg = JSON3.read(json_in)

    tx_A       = Float64(get(cfg, :tx_A,       1.0))
    tx_B       = Float64(get(cfg, :tx_B,       1.0))
    tl_A       = Float64(get(cfg, :tl_A,       1.0))
    tl_B       = Float64(get(cfg, :tl_B,       1.0))
    Kd         = Float64(get(cfg, :Kd,         1.0))
    n_hill     = Float64(get(cfg, :n,          2.0))
    deg_mRNA   = Float64(get(cfg, :deg_mRNA,   0.1))
    deg_protein= Float64(get(cfg, :deg_protein,0.01))
    leakiness  = Float64(get(cfg, :leakiness,  1e-4))

    px_name   = String(get(cfg, :param_x, "tx_A"))
    py_name   = String(get(cfg, :param_y, "Kd"))
    px_range  = Float64.([get(cfg, :px_min, 0.1), get(cfg, :px_max, 10.0)])
    py_range  = Float64.([get(cfg, :py_min, 0.1), get(cfg, :py_max, 5.0)])
    n_grid    = Int(get(cfg, :n_grid, 30))

    param_idx = Dict(
        "tx_A"=>1, "tx_B"=>2, "tl_A"=>3, "tl_B"=>4, "Kd"=>5, "n"=>6,
    )
    pxi = get(param_idx, px_name, 1)
    pyi = get(param_idx, py_name, 5)

    base_p = [tx_A, tx_B, tl_A, tl_B, Kd, n_hill,
              deg_mRNA, deg_protein, leakiness]

    px_vals = collect(range(px_range[1], px_range[2]; length=n_grid))
    py_vals = collect(range(py_range[1], py_range[2]; length=n_grid))

    bistable_grid = BitMatrix(undef, n_grid, n_grid)

    for (i, pxv) in enumerate(px_vals), (j, pyv) in enumerate(py_vals)
        p_cur = copy(base_p)
        p_cur[pxi] = pxv
        p_cur[pyi] = pyv

        ss_hA = _newton_ss(toggle_F!, [1.0, 0.0, 10.0, 0.01], p_cur)
        ss_hB = _newton_ss(toggle_F!, [0.0, 1.0, 0.01, 10.0], p_cur)
        bistable_grid[i, j] = abs(ss_hA[3] - ss_hB[3]) > 0.5
    end

    # Extract fold-curve boundary as list of (px, py) pairs
    fold_curve_x = Float64[]
    fold_curve_y = Float64[]
    for i in 1:n_grid, j in 1:n_grid
        if bistable_grid[i, j]
            neighbors = [(i-1,j),(i+1,j),(i,j-1),(i,j+1)]
            for (ni, nj) in neighbors
                if 1 ≤ ni ≤ n_grid && 1 ≤ nj ≤ n_grid && !bistable_grid[ni, nj]
                    push!(fold_curve_x, px_vals[i])
                    push!(fold_curve_y, py_vals[j])
                    break
                end
            end
        end
    end

    result = Dict(
        "param_x"         => px_name,
        "param_y"         => py_name,
        "px_values"       => collect(px_vals),
        "py_values"       => collect(py_vals),
        "bistable_grid"   => [bistable_grid[i, :] for i in 1:n_grid],
        "fold_curve_x"    => fold_curve_x,
        "fold_curve_y"    => fold_curve_y,
        "n_bistable_cells"=> sum(bistable_grid),
        "pct_bistable"    => 100.0 * sum(bistable_grid) / (n_grid * n_grid),
    )
    return JSON3.write(result)
end


# ---------------------------------------------------------------------------
# Simple Newton method for steady-state finding
# ---------------------------------------------------------------------------
function _newton_ss(F!, u0, p; maxiter=100, tol=1e-8)
    u = copy(Float64.(u0))
    F_val = zeros(length(u))
    for _ in 1:maxiter
        F!(F_val, u, p)
        norm(F_val) < tol && break
        J = toggle_J(u, p)
        Δu = J \ (-F_val)
        u .+= Δu
        u .= max.(u, 0.0)
    end
    return u
end
