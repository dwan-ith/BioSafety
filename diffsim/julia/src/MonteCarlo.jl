"""
MonteCarlo.jl — Native Julia parallel Monte Carlo mutation simulation engine.

Runs high-throughput mutant variant generation, biophysical mapping,
two-start differential equation solving, and robustness statistics.
"""
module MonteCarlo

using Base.Threads: @threads, nthreads
using Random: AbstractRNG, default_rng, Xoshiro
using Statistics: mean

using ..SequenceMutator: generate_toggle_switch_sequence, mutate_sequence, AnnotatedRegion, Mutation
using ..BiophysicalMapping: map_mutations_to_parameters
using ..PhenotypeClassifier: FailureMode, BISTABLE, MONOSTABLE_A, MONOSTABLE_B,
                             DEAD_SWITCH, UNSTABLE, SIMULATION_FAILED,
                             simulate_two_start_phenotype, wilson_score_interval

export MonteCarloConfig, MonteCarloResult, run_monte_carlo

struct MonteCarloConfig
    n_variants::Int
    n_mutations::Int
    sub_rate::Float64
    ins_rate::Float64
    del_rate::Float64
    seed::Int
    base_params::Dict{String,Float64}
end

function MonteCarloConfig(;
    n_variants::Int=100,
    n_mutations::Int=1,
    sub_rate::Float64=0.7,
    ins_rate::Float64=0.15,
    del_rate::Float64=0.15,
    seed::Int=42,
    base_params::Dict{String,Float64}=Dict{String,Float64}()
)
    defaults = Dict(
        "tx_A" => 1.0, "tx_B" => 1.0,
        "tl_A" => 1.0, "tl_B" => 1.0,
        "Kd"   => 1.0, "n"    => 2.0,
        "deg_mRNA" => 0.1, "deg_protein" => 0.01,
        "leakiness" => 1e-4,
    )
    merged = merge(defaults, base_params)
    return MonteCarloConfig(n_variants, n_mutations, sub_rate, ins_rate, del_rate, seed, merged)
end

struct VariantResult
    variant_id::Int
    failure_mode::FailureMode
    n_mutations::Int
    mutated_regions::Vector{String}
    steady_state_A_highA::Float64
    steady_state_B_highA::Float64
    steady_state_A_highB::Float64
    steady_state_B_highB::Float64
end

struct MonteCarloResult
    total_variants::Int
    bistable_count::Int
    robustness_score::Float64
    wilson_ci::Tuple{Float64,Float64}
    mode_counts::Dict{String,Int}
    region_vulnerabilities::Dict{String,Dict{String,Any}}
    variant_results::Vector{VariantResult}
end

"""
    run_monte_carlo(rhs!, config::MonteCarloConfig) -> MonteCarloResult
"""
function run_monte_carlo(rhs!, cfg::MonteCarloConfig)
    rng_master = Xoshiro(cfg.seed)
    wt_seq, regions = generate_toggle_switch_sequence(; rng=rng_master)

    # Pre-generate per-thread seeds
    thread_seeds = rand(rng_master, UInt64, cfg.n_variants)

    results = Vector{VariantResult}(undef, cfg.n_variants)

    @threads for i in 1:cfg.n_variants
        local_rng = Xoshiro(thread_seeds[i])

        # 1. Mutate sequence
        mut_seq, muts = mutate_sequence(
            wt_seq, regions;
            n_mut=cfg.n_mutations,
            sub_rate=cfg.sub_rate,
            ins_rate=cfg.ins_rate,
            del_rate=cfg.del_rate,
            rng=local_rng
        )

        # 2. Map mutations to biological parameters
        p_dict = map_mutations_to_parameters(
            cfg.base_params, muts, mut_seq, wt_seq, regions;
            add_noise=false, rng=local_rng
        )

        # Collect parameter vector: [tx_A, tx_B, tl_A, tl_B, Kd, n, deg_mRNA, deg_protein, leakiness]
        p_vec = [
            p_dict["tx_A"], p_dict["tx_B"],
            p_dict["tl_A"], p_dict["tl_B"],
            p_dict["Kd"],   p_dict["n"],
            p_dict["deg_mRNA"], p_dict["deg_protein"],
            p_dict["leakiness"]
        ]

        # 3. Simulate two-start ODE dynamics
        mode, ss_A, ss_B = simulate_two_start_phenotype(rhs!, p_vec)

        mut_regions = [m.region_name for m in muts if !isempty(m.region_name)]
        results[i] = VariantResult(
            i, mode, length(muts), mut_regions,
            ss_A[3], ss_A[4], ss_B[3], ss_B[4]
        )
    end

    # Aggregate metrics
    bistable_count = count(r -> r.failure_mode == BISTABLE, results)
    robustness = cfg.n_variants > 0 ? bistable_count / cfg.n_variants : 0.0
    ci = wilson_score_interval(bistable_count, cfg.n_variants)

    mode_counts = Dict{String,Int}(
        "bistable"          => bistable_count,
        "monostable_A"      => count(r -> r.failure_mode == MONOSTABLE_A, results),
        "monostable_B"      => count(r -> r.failure_mode == MONOSTABLE_B, results),
        "dead_switch"       => count(r -> r.failure_mode == DEAD_SWITCH, results),
        "unstable"          => count(r -> r.failure_mode == UNSTABLE, results),
        "simulation_failed" => count(r -> r.failure_mode == SIMULATION_FAILED, results),
    )

    # Region vulnerabilities
    region_vulnerabilities = Dict{String,Dict{String,Any}}()
    for reg in regions
        reg_mutants = filter(r -> reg.name in r.mutated_regions, results)
        tot = length(reg_mutants)
        bistable_in_reg = count(r -> r.failure_mode == BISTABLE, reg_mutants)
        frac = tot > 0 ? bistable_in_reg / tot : 1.0
        region_vulnerabilities[reg.name] = Dict(
            "total_mutations" => tot,
            "bistable_count"  => bistable_in_reg,
            "functional_fraction" => frac
        )
    end

    return MonteCarloResult(
        cfg.n_variants, bistable_count, robustness, ci,
        mode_counts, region_vulnerabilities, results
    )
end

end # module MonteCarlo
