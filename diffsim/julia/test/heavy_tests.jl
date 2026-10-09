# heavy_tests.jl — opt-in heavy tests (neural UDE + multi-start estimation).
# Included by runtests.jl only when GENETIC_TOGGLE_HEAVY=1.
using Test
using JSON3
using Lux
using Optimisers
using Random: Xoshiro

const _JDIR_H = joinpath(dirname(@__FILE__), "..")
include(joinpath(_JDIR_H, "ude_model.jl"))
include(joinpath(_JDIR_H, "parameter_estimation.jl"))

@testset "ude" begin
    if _lux_ok()
        @testset "ude_predict shapes" begin
            # Random-weight network: checks plumbing + (0,1) output bounds.
            nn = build_nn(8)
            rng = Xoshiro(0)
            ps, _ = Lux.setup(rng, nn)
            flat, _ = Optimisers.destructure(ps)
            raw = JSON3.read(ude_predict(JSON3.write(Dict(
                "hidden_units" => 8,
                "weights" => collect(flat),
                "A_query" => [0.5, 5.0, 10.0],
                "B_query" => [10.0, 5.0, 0.5],
                "seed" => 0))))
            @test raw[:n_points] == 3
            @test all(0.0 .<= raw[:phi_A] .<= 1.0)
            @test all(0.0 .<= raw[:phi_B] .<= 1.0)
        end

        @testset "ude_train tiny" begin
            t = collect(range(0.0, 50.0; length=11))
            A = [10.0 / (1.0 + exp(-0.1 * ti)) for ti in t]
            B = [10.0 - a for a in A]
            raw = JSON3.read(ude_train(JSON3.write(Dict(
                "trajectories" => [Dict(
                    "time" => t, "A" => A, "B" => B,
                    "mRNA_A0" => 1.0, "mRNA_B0" => 0.0)],
                "n_epochs_adam" => 2, "n_epochs_bfgs" => 1,
                "learning_rate" => 1e-3, "seed" => 0, "hidden_units" => 4,
                "sim_time" => 50.0))))
            @test length(raw[:loss_history]) > 0
            @test isfinite(raw[:final_loss])
            @test length(raw[:A_grid]) == 40
        end
    else
        @testset "ude degrades gracefully without Lux" begin
            @test_throws ErrorException ude_train("{}")
            @test_throws ErrorException ude_predict("{}")
        end
    end
end

@testset "estimate_parameters tiny" begin
    t = collect(range(0.0, 30.0; length=11))
    A = [8.0 * (1.0 - exp(-ti / 20.0)) .+ 0.1 for ti in t]
    B = [0.5 * exp(-ti / 20.0) .+ 0.1 for ti in t]
    raw = JSON3.read(estimate_parameters(JSON3.write(Dict(
        "time" => t, "A_obs" => A, "B_obs" => B,
        "n_starts" => 1, "seed" => 0,
        "n_iter_adam" => 2, "n_iter_bfgs" => 1))))
    @test haskey(raw, :params_mean)
    @test raw[:convergence_rate] >= 0.0
end
