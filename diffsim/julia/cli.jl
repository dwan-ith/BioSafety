#!/usr/bin/env julia
# =============================================================================
# cli.jl — Standalone native Julia CLI for GeneticToggle.jl
#
# Usage:
#   julia --project=diffsim/julia diffsim/julia/cli.jl monte-carlo --n 100 --seed 42
#   julia --project=diffsim/julia diffsim/julia/cli.jl sensitivity --method prcc --n 128
#   julia --project=diffsim/julia diffsim/julia/cli.jl bifurcation --param tx_A
# =============================================================================

using Pkg
Pkg.activate(@__DIR__, io=devnull)

# Load GeneticToggle module
include(joinpath(@__DIR__, "src", "GeneticToggle.jl"))
using .GeneticToggle
using JSON3
using Printf

function parse_cli_args(args::Vector{String})
    cmd = isempty(args) ? "help" : popfirst!(args)
    opts = Dict{String,String}()
    i = 1
    while i <= length(args)
        arg = args[i]
        if startswith(arg, "--")
            key = replace(arg, r"^--" => "")
            if i + 1 <= length(args) && !startswith(args[i + 1], "--")
                opts[key] = args[i + 1]
                i += 2
            else
                opts[key] = "true"
                i += 1
            end
        else
            i += 1
        end
    end
    return cmd, opts
end

function run_monte_carlo_cli(opts::Dict{String,String})
    n_variants = parse(Int, get(opts, "n", "50"))
    seed       = parse(Int, get(opts, "seed", "42"))
    n_mut      = parse(Int, get(opts, "mutations", "1"))
    out_dir    = get(opts, "output", "results/julia_monte_carlo")

    @printf("\n============================================================\n")
    @printf("GENETIC TOGGLE — JULIA NATIVE MONTE CARLO SIMULATOR\n")
    @printf("Variants: %d | Mutations/variant: %d | Seed: %d\n", n_variants, n_mut, seed)
    @printf("Threads: %d\n", Threads.nthreads())
    @printf("============================================================\n\n")

    cfg = MonteCarloConfig(
        n_variants=n_variants,
        n_mutations=n_mut,
        seed=seed
    )

    t0 = time()
    res = run_monte_carlo(toggle_rhs!, cfg)
    elapsed = time() - t0

    @printf("Simulation completed in %.2f seconds (%.1f variants/sec)\n\n", elapsed, n_variants / elapsed)
    @printf("ROBUSTNESS SUMMARY\n")
    @printf("------------------------------------------------------------\n")
    @printf("Functional (bistable): %d / %d (%.1f%%)\n", res.bistable_count, res.total_variants, res.robustness_score * 100.0)
    @printf("95%% Wilson Score Interval: [%.3f, %.3f]\n\n", res.wilson_ci[1], res.wilson_ci[2])

    @printf("Failure Mode Breakdown:\n")
    for (mode, count) in sort(collect(res.mode_counts), by=x->x[2], rev=true)
        pct = (count / res.total_variants) * 100.0
        @printf("  - %-20s: %5d (%5.1f%%)\n", mode, count, pct)
    end

    # Save JSON summary
    mkpath(out_dir)
    json_path = joinpath(out_dir, "robustness_summary.json")
    open(json_path, "w") do io
        summary = Dict(
            "total_variants" => res.total_variants,
            "bistable_count" => res.bistable_count,
            "robustness_score" => res.robustness_score,
            "wilson_ci" => [res.wilson_ci[1], res.wilson_ci[2]],
            "mode_counts" => res.mode_counts,
            "region_vulnerabilities" => res.region_vulnerabilities
        )
        JSON3.pretty(io, summary)
    end
    @printf("\nReport written to: %s\n", json_path)
end

function run_sensitivity_cli(opts::Dict{String,String})
    n_samples = parse(Int, get(opts, "n", "64"))
    method    = lowercase(get(opts, "method", "prcc"))
    seed      = parse(Int, get(opts, "seed", "42"))
    out_dir   = get(opts, "output", "results/julia_sensitivity")

    @printf("\n============================================================\n")
    @printf("GENETIC TOGGLE — GLOBAL SENSITIVITY ANALYSIS (Method: %s)\n", uppercase(method))
    @printf("Samples: %d | Seed: %d\n", n_samples, seed)
    @printf("============================================================\n\n")

    names = ["tx_A", "tx_B", "tl_A", "tl_B", "Kd", "n"]
    bounds = DEFAULT_BOUNDS

    f_eval = p_sub -> begin
        # [tx_A, tx_B, tl_A, tl_B, Kd, n, deg_mRNA, deg_protein, leakiness]
        p_full = [p_sub[1], p_sub[2], p_sub[3], p_sub[4], p_sub[5], p_sub[6], 0.1, 0.01, 1e-4]
        evaluate_bistability_margin(toggle_rhs!, p_full)
    end

    t0 = time()
    res = if method == "morris"
        morris_screening(f_eval, bounds, names; trajectories=div(n_samples, 4))
    elseif method == "sobol"
        sobol_indices(f_eval, bounds, names, n_samples)
    else # PRCC
        X = latin_hypercube_sample(bounds, names, n_samples)
        y = [f_eval(X[i, :]) for i in 1:n_samples]
        prcc_analysis(X, y, names)
    end
    elapsed = time() - t0

    @printf("Analysis completed in %.2f seconds.\n\n", elapsed)
    @printf("Ranked Parameter Influences:\n")
    @printf("------------------------------------------------------------\n")
    for (rank, p_name) in enumerate(res.ranked_parameters)
        score = res.scores[p_name]
        sec_score = get(res.secondary_scores, p_name, NaN)
        if isnan(sec_score)
            @printf("  %d. %-10s : %8.4f\n", rank, p_name, score)
        else
            @printf("  %d. %-10s : %8.4f (secondary: %8.4f)\n", rank, p_name, score, sec_score)
        end
    end

    mkpath(out_dir)
    json_path = joinpath(out_dir, "sensitivity_summary.json")
    open(json_path, "w") do io
        JSON3.pretty(io, Dict(
            "method" => res.method,
            "ranked" => res.ranked_parameters,
            "scores" => res.scores,
            "secondary" => res.secondary_scores
        ))
    end
    @printf("\nSensitivity report written to: %s\n", json_path)
end

function print_help()
    println("""
    GeneticToggle.jl — Standalone Native Julia CLI

    Commands:
      monte-carlo   Run parallel Monte Carlo circuit mutation sweeps
                    Options: --n <int> --seed <int> --mutations <int> --output <dir>

      sensitivity   Global sensitivity analysis (LHS-PRCC, Morris, Sobol)
                    Options: --method <prcc|morris|sobol> --n <int> --seed <int> --output <dir>

      help          Show this usage manual
    """)
end

function main()
    cmd, opts = parse_cli_args(copy(ARGS))
    if cmd == "monte-carlo"
        run_monte_carlo_cli(opts)
    elseif cmd == "sensitivity"
        run_sensitivity_cli(opts)
    else
        print_help()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
