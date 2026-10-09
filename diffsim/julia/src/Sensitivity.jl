"""
Sensitivity.jl — Native Julia global sensitivity analysis for genetic circuits.

Implements:
  - Latin Hypercube Sampling (LHS)
  - Partial Rank Correlation Coefficients (PRCC)
  - Morris Elementary Effects Screening
  - Variance-based Sobol Sensitivity Indices (first-order S1 & total-order ST)
"""
module Sensitivity

using Random: AbstractRNG, default_rng, Xoshiro, shuffle, shuffle!
using Statistics: mean, var, cov, cor
using LinearAlgebra: inv, I

using ..PhenotypeClassifier: simulate_two_start_phenotype, FailureMode, BISTABLE

export latin_hypercube_sample, prcc_analysis, morris_screening, sobol_indices,
       SensitivityResult, evaluate_bistability_margin

struct SensitivityResult
    method::String
    parameter_names::Vector{String}
    scores::Dict{String,Float64}
    secondary_scores::Dict{String,Float64}
    ranked_parameters::Vector{String}
end

"""
    evaluate_bistability_margin(rhs!, p_vec) -> Float64

Calculates state separation: sqrt((A_A - A_B)^2 + (B_B - B_A)^2) if bistable, else 0.0.
"""
function evaluate_bistability_margin(rhs!, p_vec::Vector{Float64})
    mode, ss_A, ss_B = simulate_two_start_phenotype(rhs!, p_vec)
    if mode != BISTABLE
        return 0.0
    end
    # State separation distance
    return sqrt((ss_A[3] - ss_B[3])^2 + (ss_B[4] - ss_A[4])^2)
end

"""
    latin_hypercube_sample(param_bounds, n_samples; rng=default_rng()) -> Matrix{Float64}

Generate an n_samples × n_params Latin Hypercube design matrix.
"""
function latin_hypercube_sample(
    bounds::Dict{String,Tuple{Float64,Float64}},
    names::Vector{String},
    n_samples::Int;
    rng::AbstractRNG=default_rng()
)
    k = length(names)
    X = zeros(Float64, n_samples, k)

    for (j, name) in enumerate(names)
        lo, hi = bounds[name]
        # Stratified grid
        strata = collect(0:(n_samples - 1))
        shuffle!(rng, strata)
        for i in 1:n_samples
            u = (strata[i] + rand(rng)) / n_samples
            # Log-uniform if spanning > 2 orders of magnitude, else uniform
            if (hi / max(lo, 1e-12)) >= 100.0 && lo > 0.0
                X[i, j] = exp(log(lo) + u * (log(hi) - log(lo)))
            else
                X[i, j] = lo + u * (hi - lo)
            end
        end
    end
    return X
end

"""Rank a vector (average ties)."""
function _rank_vector(v::AbstractVector{Float64})
    n = length(v)
    p = sortperm(v)
    ranks = zeros(Float64, n)
    i = 1
    while i <= n
        j = i
        while j < n && v[p[j + 1]] == v[p[i]]
            j += 1
        end
        avg_rank = (i + j) / 2.0
        for k in i:j
            ranks[p[k]] = avg_rank
        end
        i = j + 1
    end
    return ranks
end

"""
    prcc_analysis(X, y, param_names) -> SensitivityResult

Computes Partial Rank Correlation Coefficients between parameter columns of X and outcome y.
"""
function prcc_analysis(X::Matrix{Float64}, y::Vector{Float64}, param_names::Vector{String})
    n_samples, n_params = size(X)
    ranks_X = hcat([_rank_vector(X[:, j]) for j in 1:n_params]...)
    rank_y  = _rank_vector(y)

    Z = hcat(ranks_X, rank_y)
    C = cov(Z)

    # Invert covariance matrix (precision matrix)
    # Add small ridge for numerical stability
    C_reg = C + 1e-8 * I
    P = inv(C_reg)

    prcc_vals = Dict{String,Float64}()
    y_idx = n_params + 1

    for j in 1:n_params
        denom = sqrt(max(P[j, j] * P[y_idx, y_idx], 1e-12))
        prcc = -P[j, y_idx] / denom
        prcc_vals[param_names[j]] = clamp(prcc, -1.0, 1.0)
    end

    ranked = sort(param_names, by=p -> abs(prcc_vals[p]), rev=true)
    return SensitivityResult("PRCC", param_names, prcc_vals, Dict{String,Float64}(), ranked)
end

"""
    morris_screening(eval_func, bounds, names; trajectories=10, grid_levels=4, rng=default_rng())
        -> SensitivityResult
"""
function morris_screening(
    eval_func::Function,
    bounds::Dict{String,Tuple{Float64,Float64}},
    names::Vector{String};
    trajectories::Int=10,
    grid_levels::Int=4,
    rng::AbstractRNG=default_rng()
)
    k = length(names)
    delta = grid_levels / (2.0 * (grid_levels - 1))

    ee_matrix = zeros(Float64, trajectories, k)

    for r in 1:trajectories
        # Random base point in [0, 1]^k on grid
        x0 = [rand(rng, 0:(grid_levels - 2)) / (grid_levels - 1) for _ in 1:k]

        to_physical(x_unit) = [
            bounds[names[j]][1] + x_unit[j] * (bounds[names[j]][2] - bounds[names[j]][1])
            for j in 1:k
        ]

        y_base = eval_func(to_physical(x0))

        # Perturb each dimension one at a time
        order = shuffle(rng, collect(1:k))
        x_curr = copy(x0)
        y_curr = y_base

        for idx in order
            x_next = copy(x_curr)
            if x_next[idx] + delta <= 1.0
                x_next[idx] += delta
                step = delta
            else
                x_next[idx] -= delta
                step = -delta
            end

            y_next = eval_func(to_physical(x_next))
            d_x = step * (bounds[names[idx]][2] - bounds[names[idx]][1])
            ee = (y_next - y_curr) / (d_x + 1e-12)
            ee_matrix[r, idx] = ee

            x_curr = x_next
            y_curr = y_next
        end
    end

    mu_star = Dict{String,Float64}()
    sigma = Dict{String,Float64}()

    for (j, name) in enumerate(names)
        vals = ee_matrix[:, j]
        mu_star[name] = mean(abs.(vals))
        sigma[name]   = var(vals) > 0 ? sqrt(var(vals)) : 0.0
    end

    ranked = sort(names, by=p -> mu_star[p], rev=true)
    return SensitivityResult("Morris", names, mu_star, sigma, ranked)
end

"""
    sobol_indices(eval_func, bounds, names, n_samples=256; rng=default_rng())
        -> SensitivityResult (scores = S1, secondary_scores = ST)
"""
function sobol_indices(
    eval_func::Function,
    bounds::Dict{String,Tuple{Float64,Float64}},
    names::Vector{String};
    n_samples::Int=256,
    rng::AbstractRNG=default_rng()
)
    k = length(names)
    A = latin_hypercube_sample(bounds, names, n_samples; rng=rng)
    B = latin_hypercube_sample(bounds, names, n_samples; rng=rng)

    y_A = [eval_func(A[i, :]) for i in 1:n_samples]
    y_B = [eval_func(B[i, :]) for i in 1:n_samples]

    f0 = mean(y_A)
    total_var = var(y_A)
    if total_var <= 1e-12
        zeros_dict = Dict(name => 0.0 for name in names)
        return SensitivityResult("Sobol", names, zeros_dict, zeros_dict, copy(names))
    end

    S1 = Dict{String,Float64}()
    ST = Dict{String,Float64}()

    for j in 1:k
        # Matrix AB_j has column j from B and other columns from A
        AB_j = copy(A)
        AB_j[:, j] = B[:, j]
        y_AB = [eval_func(AB_j[i, :]) for i in 1:n_samples]

        # First-order index S1
        # S1_j = Cov(y_A, y_AB) / Var(y_A)
        s1_val = mean(y_B .* (y_AB .- y_A)) / total_var
        S1[names[j]] = clamp(s1_val, 0.0, 1.0)

        # Total-order index ST
        # ST_j = 1 - Cov(y_B, y_AB) / Var(y_B)
        st_val = mean((y_A .- y_AB).^2) / (2.0 * total_var)
        ST[names[j]] = clamp(st_val, 0.0, 1.5)
    end

    ranked = sort(names, by=p -> ST[p], rev=true)
    return SensitivityResult("Sobol", names, S1, ST, ranked)
end

end # module Sensitivity
