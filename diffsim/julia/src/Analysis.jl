"""
Analysis.jl — Statistical analysis utilities for genetic circuit simulation results.

Provides downstream analytics on Monte-Carlo and sensitivity sweeps:
  - bistability_landscape(results)   : 2D parameter grid → bistability fraction
  - robustness_contour(results)      : compute robustness at each parameter point
  - fold_detection(branch_x, branch_y) : numerically detect fold bifurcations
  - escape_time_distribution(solns)  : histogram escape times from metastable states
  - lyapunov_exponent(rhs!, u0, p)   : finite-time Lyapunov exponent estimate
  - parameter_correlation(data)      : Pearson + Spearman correlation matrix
"""
module Analysis

using Statistics: mean, std, cor, median
using LinearAlgebra: norm, eigvals, Symmetric

export bistability_landscape, robustness_contour,
       fold_detection, escape_time_distribution,
       lyapunov_exponent_estimate, parameter_correlation,
       summary_statistics, effect_size_cohens_d

# ─── Summary statistics ───────────────────────────────────────────────────────

"""
    summary_statistics(x) -> NamedTuple

Return a comprehensive named tuple of summary statistics for a numeric vector.
"""
function summary_statistics(x::AbstractVector{<:Real})
    isempty(x) && return (n=0, mean=NaN, std=NaN, median=NaN, q25=NaN, q75=NaN, min=NaN, max=NaN)
    sorted = sort(x)
    n      = length(sorted)
    q25    = sorted[max(1, round(Int, 0.25 * n))]
    q75    = sorted[min(n, round(Int, 0.75 * n))]
    return (
        n      = n,
        mean   = mean(x),
        std    = std(x),
        median = median(x),
        q25    = q25,
        q75    = q75,
        min    = first(sorted),
        max    = last(sorted),
    )
end

# ─── Cohen's d effect size ────────────────────────────────────────────────────

"""
    effect_size_cohens_d(group_a, group_b) -> Float64

Compute Cohen's d effect size between two groups. Returns 0 if either group is empty.
"""
function effect_size_cohens_d(a::AbstractVector{<:Real}, b::AbstractVector{<:Real})
    (isempty(a) || isempty(b)) && return 0.0
    pooled_std = sqrt((std(a)^2 + std(b)^2) / 2.0)
    if pooled_std < 1e-14
        return mean(a) == mean(b) ? 0.0 : (mean(a) > mean(b) ? Inf : -Inf)
    end
    return (mean(a) - mean(b)) / pooled_std
end

# ─── Bistability landscape ────────────────────────────────────────────────────

"""
    bistability_landscape(param_grid_x, param_grid_y, labels) -> Matrix{Float64}

Given a flat list of (px, py, is_bistable) triples, aggregate into a 2-D fraction grid.
`param_grid_x` and `param_grid_y` are the unique sorted parameter values; 
`labels` is a vector of (px_index, py_index, is_bistable) tuples.

Returns a matrix of bistable fractions (NaN if no data for a cell).
"""
function bistability_landscape(
    px_values::AbstractVector{<:Real},
    py_values::AbstractVector{<:Real},
    records::AbstractVector{<:Tuple},   # (px_idx, py_idx, is_bistable)
)
    nx, ny = length(px_values), length(py_values)
    counts  = zeros(Int, nx, ny)
    bistabs = zeros(Int, nx, ny)
    for (xi, yi, bis) in records
        counts[xi, yi]  += 1
        bistabs[xi, yi] += bis ? 1 : 0
    end
    frac = fill(NaN, nx, ny)
    for i in 1:nx, j in 1:ny
        counts[i, j] > 0 && (frac[i, j] = bistabs[i, j] / counts[i, j])
    end
    return frac
end

# ─── Robustness contour ───────────────────────────────────────────────────────

"""
    robustness_contour(frac_matrix; threshold=0.5) -> BitMatrix

Given a bistability fraction matrix, return a Boolean mask marking cells above the
bistability threshold — i.e. the robustness boundary contour.
"""
function robustness_contour(frac::AbstractMatrix{<:Real}; threshold::Float64=0.5)
    BitMatrix(coalesce.(frac .>= threshold, false))
end

# ─── Fold bifurcation detection ───────────────────────────────────────────────

"""
    fold_detection(branch_x, branch_y; min_delta=0.05) -> Vector{Tuple{Float64,Float64}}

Detect fold (saddle-node) bifurcation points in a 1-D branch by looking for
local extrema in `branch_y` (where dy/dx changes sign).

Returns a vector of `(x, y)` fold point estimates.
"""
function fold_detection(
    branch_x::AbstractVector{<:Real},
    branch_y::AbstractVector{<:Real};
    min_delta::Float64 = 0.05,
)
    folds = Tuple{Float64, Float64}[]
    n = length(branch_y)
    n < 3 && return folds
    dy = diff(branch_y)
    for i in 1:(length(dy) - 1)
        if sign(dy[i]) != sign(dy[i + 1]) && abs(dy[i] - dy[i + 1]) >= min_delta
            # Quadratic interpolation for the fold location
            xa, xb, xc = branch_x[i], branch_x[i+1], branch_x[i+2]
            ya, yb, yc = branch_y[i], branch_y[i+1], branch_y[i+2]
            # Use midpoint as estimate
            push!(folds, ((xa + xc) / 2.0, (ya + yc) / 2.0))
        end
    end
    return folds
end

# ─── Escape time distribution ─────────────────────────────────────────────────

"""
    escape_time_distribution(t_escapes; n_bins=20) -> (bin_edges, counts, mean_t, std_t)

Summarize a vector of first-passage / escape times into a histogram.
"""
function escape_time_distribution(
    t_escapes::AbstractVector{<:Real};
    n_bins::Int = 20,
)
    isempty(t_escapes) && return (Float64[], Int[], NaN, NaN)
    lo, hi = extrema(t_escapes)
    lo == hi && (hi = lo + 1.0)
    edges  = collect(range(lo, hi; length=n_bins + 1))
    counts = zeros(Int, n_bins)
    for t in t_escapes
        idx = clamp(floor(Int, (t - lo) / (hi - lo) * n_bins) + 1, 1, n_bins)
        counts[idx] += 1
    end
    return edges, counts, mean(t_escapes), std(t_escapes)
end

# ─── Finite-time Lyapunov exponent ───────────────────────────────────────────

"""
    lyapunov_exponent_estimate(rhs!, u0, p, tspan; n_steps=200, ε=1e-6) -> Float64

Estimate the largest finite-time Lyapunov exponent using the perturbation method:
  1. Integrate the nominal trajectory u(t)
  2. Perturb by ε, integrate the perturbed trajectory v(t)
  3. FTLE = (1/T) * log(|v(T) - u(T)| / ε)

Uses a simple fixed-step Euler integrator for speed (suitable for order-of-magnitude estimates).
"""
function lyapunov_exponent_estimate(
    rhs!::Function,
    u0::AbstractVector{<:Real},
    p::AbstractVector{<:Real},
    tspan::Tuple{Float64, Float64};
    n_steps::Int   = 200,
    ε::Float64     = 1e-6,
)
    T  = tspan[2] - tspan[1]
    dt = T / n_steps
    u  = copy(collect(u0))
    v  = copy(u); v[1] += ε            # perturb first component
    du = similar(u)
    dv = similar(v)
    t  = tspan[1]
    for _ in 1:n_steps
        rhs!(du, u, p, t)
        rhs!(dv, v, p, t)
        u .+= dt .* du
        v .+= dt .* dv
        t  += dt
    end
    dist = norm(v .- u)
    dist < 1e-300 && return -Inf
    return log(dist / ε) / T
end

# ─── Parameter correlation matrix ────────────────────────────────────────────

"""
    parameter_correlation(X; method=:pearson) -> Matrix{Float64}

Compute a pairwise correlation matrix for columns of design matrix X.
`method` can be `:pearson` (default) or `:spearman` (rank-based).
"""
function parameter_correlation(
    X::AbstractMatrix{<:Real};
    method::Symbol = :pearson,
)
    n, k = size(X)
    if method == :spearman
        # Convert each column to ranks
        Xr = similar(X, Float64)
        for j in 1:k
            order  = sortperm(X[:, j])
            ranks  = similar(X[:, j], Float64)
            ranks[order] = 1.0:n
            Xr[:, j] = ranks
        end
        return cor(Xr)
    else
        return cor(X)
    end
end

end # module Analysis
