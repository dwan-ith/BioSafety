"""
GeneticToggle.jl — Comprehensive differentiable-simulation and genetic circuit mutation package in Julia.

Modules:
  - SequenceMutator: DNA cassette generation, substitutions, insertions, deletions
  - BiophysicalMapping: PWM promoter & RBS scoring, CDS damage, binding affinity
  - PhenotypeClassifier: Two-start ODE solving, bistability detection, Wilson CI
  - MonteCarlo: Multi-threaded parallel Monte Carlo variant sweeps
  - Sensitivity: Global sensitivity analysis (LHS, PRCC, Morris, Sobol)
  - Visualization: ASCII plots, heatmaps, histograms, TSV export
  - Analysis: Bistability landscapes, fold detection, Lyapunov exponents, correlations
  - SBML: SBML Level 3 / Version 2 XML export
"""
module GeneticToggle

using OrdinaryDiffEq: ODEProblem, Tsit5, Rodas5P, solve
using StochasticDiffEq: SDEProblem, EM
using Statistics: mean, std
using LinearAlgebra: eigvals
using Random: Xoshiro

# Include submodules
include("SequenceMutator.jl")
include("BiophysicalMapping.jl")
include("PhenotypeClassifier.jl")
include("MonteCarlo.jl")
include("Sensitivity.jl")
include("Visualization.jl")
include("Analysis.jl")
include("SBML.jl")

using .SequenceMutator
using .BiophysicalMapping
using .PhenotypeClassifier
using .MonteCarlo
using .Sensitivity
using .Visualization
using .Analysis
using .SBML

# Re-export core structs and functions
export ToggleParams, toggle_rhs!, toggle_F!, toggle_ode_problem, choose_solver,
       PARAM_NAMES, DEFAULT_BOUNDS

# Re-export submodules
export SequenceMutator, BiophysicalMapping, PhenotypeClassifier, MonteCarlo, Sensitivity,
       Visualization, Analysis, SBML
export AnnotatedRegion, RegionType, Mutation, MutationType,
       generate_toggle_switch_sequence, mutate_sequence
export promoter_to_tx_rate, rbs_to_tl_rate, cds_to_protein_effect,
       operator_to_binding_params, map_mutations_to_parameters
export FailureMode, BISTABLE, MONOSTABLE_A, MONOSTABLE_B, DEAD_SWITCH,
       UNSTABLE, SIMULATION_FAILED, wilson_score_interval,
       classify_phenotype, simulate_two_start_phenotype
export MonteCarloConfig, MonteCarloResult, run_monte_carlo
export SensitivityResult, latin_hypercube_sample, prcc_analysis,
       morris_screening, sobol_indices, evaluate_bistability_margin
export ascii_bifurcation_plot, ascii_heatmap, ascii_histogram,
       format_sensitivity_table, format_mc_summary, export_tsv
export summary_statistics, effect_size_cohens_d, bistability_landscape,
       robustness_contour, fold_detection, escape_time_distribution,
       lyapunov_exponent_estimate, parameter_correlation
export toggle_to_sbml, write_sbml

const PARAM_NAMES = ("tx_A", "tx_B", "tl_A", "tl_B", "Kd", "n",
                     "deg_mRNA", "deg_protein", "leakiness")

const DEFAULT_BOUNDS = Dict{String,Tuple{Float64,Float64}}(
    "tx_A" => (1e-4, 1e2),
    "tx_B" => (1e-4, 1e2),
    "tl_A" => (1e-4, 1e2),
    "tl_B" => (1e-4, 1e2),
    "Kd"   => (1e-3, 1e3),
    "n"    => (1.0, 6.0),
    "deg_mRNA" => (1e-3, 1.0),
    "deg_protein" => (1e-4, 0.5),
    "leakiness" => (0.0, 1.0),
)

"""Immutable validated parameter set (differential-equation style)."""
struct ToggleParams
    tx_A::Float64
    tx_B::Float64
    tl_A::Float64
    tl_B::Float64
    Kd::Float64
    n::Float64
    deg_mRNA::Float64
    deg_protein::Float64
    leakiness::Float64
    function ToggleParams(tx_A, tx_B, tl_A, tl_B, Kd, n,
                          deg_mRNA, deg_protein, leakiness)
        @assert 1e-4 <= tx_A <= 1e2 "tx_A out of bounds"
        @assert 1e-4 <= tx_B <= 1e2 "tx_B out of bounds"
        @assert 1e-4 <= tl_A <= 1e2 "tl_A out of bounds"
        @assert 1e-4 <= tl_B <= 1e2 "tl_B out of bounds"
        @assert 1e-3 <= Kd <= 1e3 "Kd out of bounds"
        @assert 1.0 <= n <= 6.0 "n out of bounds"
        new(tx_A, tx_B, tl_A, tl_B, Kd, n, deg_mRNA, deg_protein, leakiness)
    end
end

ToggleParams(; tx_A=1.0, tx_B=1.0, tl_A=1.0, tl_B=1.0, Kd=1.0, n=2.0,
               deg_mRNA=0.1, deg_protein=0.01, leakiness=1e-4) =
    ToggleParams(tx_A, tx_B, tl_A, tl_B, Kd, n, deg_mRNA, deg_protein, leakiness)

Base.collect(p::ToggleParams) =
    [p.tx_A, p.tx_B, p.tl_A, p.tl_B, p.Kd, p.n, p.deg_mRNA, p.deg_protein, p.leakiness]

"""In-place ODE RHS for state u = [mRNA_A, mRNA_B, A, B]."""
function toggle_rhs!(du, u, p, t)
    mRNA_A, mRNA_B, A, B = max.(u, 0.0)
    tx_A, tx_B, tl_A, tl_B, Kd, n, deg_mRNA, deg_protein, leakiness = p
    Kd_n = Kd^n
    hill_B = Kd_n / (Kd_n + B^n + 1e-10)
    hill_A = Kd_n / (Kd_n + A^n + 1e-10)
    du[1] = tx_A * hill_B + leakiness - deg_mRNA * mRNA_A
    du[2] = tx_B * hill_A + leakiness - deg_mRNA * mRNA_B
    du[3] = tl_A * mRNA_A - deg_protein * A
    du[4] = tl_B * mRNA_B - deg_protein * B
    return nothing
end

"""Steady-state residual F(u, p) = rhs (for BifurcationKit / Newton)."""
function toggle_F!(F, u, p)
    toggle_rhs!(F, max.(u, 0.0), p, 0.0)
    return nothing
end

"""Stiffness-aware solver choice mirroring the Python layer."""
function choose_solver(p)
    tx_max = max(p[1], p[2])
    deg_min = min(p[7], p[8])
    return tx_max / (deg_min + 1e-12) > 50 ? Rodas5P() : Tsit5()
end

"""Build an ODEProblem from ToggleParams (SciMLBase-compatible)."""
function toggle_ode_problem(p::ToggleParams, u0, tspan)
    return ODEProblem(toggle_rhs!, collect(u0), tspan, collect(p))
end

end # module GeneticToggle
