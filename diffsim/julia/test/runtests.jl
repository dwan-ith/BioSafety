# runtests.jl — GeneticToggle test suite.
using Test
using GeneticToggle
using OrdinaryDiffEq: ODEProblem, Tsit5, solve
using JSON3
using LinearAlgebra: diag

const HAS_AQUA = try
    @eval using Aqua
    true
catch
    false
end

# SciMLBase ReturnCode helper
using SciMLBase: successful_retcode

# Load bridge entry points (same files julia_bridge.py includes)
const _JDIR = joinpath(dirname(@__FILE__), "..")
include(joinpath(_JDIR, "toggle_ode.jl"))
include(joinpath(_JDIR, "bifurcation_scan.jl"))

# Heavy tests (neural training, multi-start estimation) run only on demand:
#   GENETIC_TOGGLE_HEAVY=1 julia --project=. test/runtests.jl
const RUN_HEAVY = get(ENV, "GENETIC_TOGGLE_HEAVY", "0") == "1"

@testset "GeneticToggle" begin
    if HAS_AQUA
        @testset "Aqua quality gates" begin
            # Skip persistent-task / stale-deps checks that need network; keep API checks.
            Aqua.test_ambiguities(GeneticToggle; recursive=false)
            Aqua.test_unbound_args(GeneticToggle)
            Aqua.test_undefined_exports(GeneticToggle)
            Aqua.test_piracies(GeneticToggle)
            # Note: stale-deps intentionally skipped — BifurcationKit is a weakdep.
        end
    end

    @testset "ODE core" begin
        p = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 0.1, 0.01, 1e-4]
        u0 = [1.0, 0.0, 10.0, 0.01]
        prob = ODEProblem(toggle_rhs!, u0, (0.0, 1000.0), p)
        sol = solve(prob, Tsit5(); saveat=100.0, reltol=1e-8, abstol=1e-10)
        @test successful_retcode(sol)
        @test all(isfinite, sol.u[end])
        @test sol.u[end][3] > sol.u[end][4]  # high-A start stays high-A
    end

    @testset "two-start bistability" begin
        raw = JSON3.read(toggle_two_start(JSON3.write(Dict(
            "tx_A" => 1.0, "tx_B" => 1.0, "Kd" => 1.0, "n" => 2.0,
            "sim_time" => 1000.0, "n_points" => 51))))
        @test raw[:simulation_successful] == true
        @test raw[:steady_state_A_highA] > raw[:steady_state_B_highA]
        @test raw[:steady_state_B_highB] > raw[:steady_state_A_highB]
    end

    @testset "ensemble sweep" begin
        raw = JSON3.read(toggle_ensemble(JSON3.write(Dict(
            "param_sets" => [
                Dict("tx_A" => 1.0, "Kd" => 1.0),
                Dict("tx_A" => 2.0, "Kd" => 1.5),
            ],
            "sim_time" => 400.0, "n_points" => 41, "start" => "highA"))))
        @test raw[:simulation_successful] == true
        @test raw[:n_members] == 2
        @test length(raw[:results]) == 2
        @test all(r -> r[:success], raw[:results])

        empty = JSON3.read(toggle_ensemble(JSON3.write(Dict("param_sets" => []))))
        @test empty[:simulation_successful] == false
    end

    @testset "SDE ensemble smoke" begin
        raw = JSON3.read(toggle_sde_ensemble(JSON3.write(Dict(
            "n_runs" => 4, "seed" => 0,
            "sim_time" => 20.0, "n_points" => 11))))
        @test raw[:simulation_successful] == true
        @test raw[:n_runs] == 4
        @test length(raw[:final_A_distribution]) == 4
        @test all(isfinite, raw[:mean_A])
    end

    @testset "bifurcation sweep" begin
        raw = JSON3.read(bifurcation_1d(JSON3.write(Dict(
            "sweep_param" => "tx_A", "p_start" => 0.2, "p_end" => 5.0, "n_steps" => 12))))
        @test length(raw[:branch_x]) == 12
        @test haskey(raw, :fold_points)
    end

    @testset "bifurcation 2d smoke" begin
        raw = JSON3.read(bifurcation_2d(JSON3.write(Dict(
            "param_x" => "tx_A", "param_y" => "Kd",
            "px_min" => 0.5, "px_max" => 2.0,
            "py_min" => 0.5, "py_max" => 2.0, "n_grid" => 5))))
        @test raw[:n_bistable_cells] >= 0
        @test length(raw[:px_values]) == 5
        @test length(raw[:fold_curve_x]) == length(raw[:fold_curve_y])
    end

    @testset "SequenceMutator" begin
        seq, regions = generate_toggle_switch_sequence()
        @test length(seq) > 200
        @test length(regions) >= 8
        @test any(r -> r.name == "promoter_A", regions)
        @test any(r -> r.name == "cds_A", regions)

        mut_seq, muts = mutate_sequence(seq, regions; n_mut=3)
        @test length(muts) == 3
        @test any(m -> m.position > 0, muts)
    end

    @testset "BiophysicalMapping" begin
        p_wt = promoter_to_tx_rate("TTGACANNNNNNNNNNNNNNNNNTATAATNNNNNN")
        @test p_wt > 0.0

        r_wt = rbs_to_tl_rate("NNNNNNAGGAGGNNNNNNNATG")
        @test r_wt > 0.0

        cds_intact = cds_to_protein_effect("ATGGCTTAA", "ATGGCTTAA")
        @test cds_intact == 1.0

        base_params = Dict("tx_A" => 1.0, "tx_B" => 1.0, "Kd" => 1.0, "n" => 2.0)
        seq, regions = generate_toggle_switch_sequence()
        mut_seq, muts = mutate_sequence(seq, regions; n_mut=2)
        p_pert = map_mutations_to_parameters(base_params, muts, mut_seq, seq, regions)
        @test haskey(p_pert, "tx_A")
        @test haskey(p_pert, "Kd")
    end

    @testset "PhenotypeClassifier" begin
        # Perfect bistable state
        mode = classify_phenotype([0.1, 0.0, 10.0, 0.1], [0.0, 0.1, 0.1, 10.0], true, true)
        @test mode == BISTABLE

        ci = wilson_score_interval(80, 100)
        @test ci[1] < 0.8 < ci[2]
        @test 0.7 < ci[1] < 0.75
    end

    @testset "MonteCarlo native" begin
        cfg = MonteCarloConfig(n_variants=10, n_mutations=1, seed=42)
        res = run_monte_carlo(toggle_rhs!, cfg)
        @test res.total_variants == 10
        @test res.bistable_count >= 0
        @test 0.0 <= res.robustness_score <= 1.0
        @test haskey(res.mode_counts, "bistable")
    end

    @testset "Sensitivity native" begin
        bounds = DEFAULT_BOUNDS
        names = ["tx_A", "tx_B", "Kd", "n"]
        X = latin_hypercube_sample(bounds, names, 16)
        @test size(X) == (16, 4)

        f_dummy = p -> p[1] * 2.0 - p[3]
        y = [f_dummy(X[i, :]) for i in 1:16]
        res = prcc_analysis(X, y, names)
        @test length(res.ranked_parameters) == 4
        @test res.scores["tx_A"] > 0.5
    end

    @testset "Visualization" begin
        # ASCII bifurcation plot returns a non-empty string
        bx = collect(range(0.5, 5.0, length=20))
        by = @. 1.0 / (1.0 + (bx / 2.0)^2)
        plot_str = ascii_bifurcation_plot(bx, by; xlabel="tx_A", ylabel="SS_A")
        @test length(plot_str) > 100
        @test occursin("tx_A", plot_str)

        # Histogram
        hist_str = ascii_histogram(randn(200); bins=10, title="Normal dist")
        @test occursin("Normal dist", hist_str)

        # MC summary string
        mc_str = format_mc_summary(100, 42,
            Dict("bistable"=>42,"monostable_A"=>30,"dead_switch"=>28), 0.42)
        @test occursin("42", mc_str)
        @test occursin("Robustness", mc_str)

        # TSV export
        tmp = tempname() * ".tsv"
        M = rand(5, 3)
        export_tsv(M, ["a","b","c"], tmp)
        lines = readlines(tmp)
        @test lines[1] == "a\tb\tc"
        @test length(lines) == 6
        rm(tmp; force=true)
    end

    @testset "Analysis" begin
        # summary_statistics
        v = [1.0, 2.0, 3.0, 4.0, 5.0]
        s = summary_statistics(v)
        @test s.n == 5
        @test s.mean ≈ 3.0
        @test s.median ≈ 3.0

        # Cohen's d
        a = fill(2.0, 50); b = fill(0.0, 50)
        d = effect_size_cohens_d(a, b)
        @test isinf(d) || d > 1.0   # very large effect

        # Fold detection
        bx2 = collect(range(0.0, 2π, length=60))
        by2 = sin.(bx2)
        folds = fold_detection(bx2, by2; min_delta=0.01)
        @test length(folds) >= 2    # one max near π/2, one min near 3π/2

        # parameter_correlation returns k×k matrix
        Xc = rand(50, 4)
        C  = parameter_correlation(Xc; method=:pearson)
        @test size(C) == (4, 4)
        @test all(abs.(diag(C)) .≈ 1.0)

        # Spearman
        Cs = parameter_correlation(Xc; method=:spearman)
        @test size(Cs) == (4, 4)

        # Escape time distribution
        t_esc = abs.(randn(30)) * 5.0
        edges, counts, μ, σ = escape_time_distribution(t_esc; n_bins=8)
        @test length(counts) == 8
        @test sum(counts) == 30
        @test μ > 0

        # Lyapunov exponent (stable fixed point → negative exponent)
        p_stable = [0.5, 0.5, 0.5, 0.5, 1.0, 2.0, 1.0, 1.0, 1e-4]
        λ = lyapunov_exponent_estimate(toggle_rhs!, [0.1, 0.1, 0.5, 0.5],
                                        p_stable, (0.0, 50.0); n_steps=500)
        @test isfinite(λ)
    end

    @testset "SBML export" begin
        xml = toggle_to_sbml(Dict("tx_A"=>2.0, "n"=>3.0); model_id="test_toggle")
        @test occursin("sbml", xml)
        @test occursin("toggle_switch", xml) || occursin("test_toggle", xml)
        @test occursin("<reaction", xml)
        @test occursin("Hill", xml) || occursin("tx_A_rxn", xml)
        @test occursin("mRNA_A", xml)
        @test occursin("tx_A", xml)
        @test occursin("<math", xml)

        # write_sbml round-trip
        tmp = tempname() * ".xml"
        write_sbml(tmp, Dict("tx_A"=>1.5))
        content = read(tmp, String)
        @test occursin("sbml", content)
        @test occursin("mRNA_A", content)
        rm(tmp; force=true)
    end

    if RUN_HEAVY
        include("heavy_tests.jl")
    end
end

