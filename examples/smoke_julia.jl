# smoke_julia.jl — fast end-to-end check of the Julia bridge entry points.
# Run from the repo root: julia --project=diffsim/julia examples/smoke_julia.jl
using JSON3

const _ROOT = dirname(@__DIR__)  # repo root when run as examples/smoke_julia.jl
include(joinpath(_ROOT, "diffsim", "julia", "toggle_ode.jl"))
include(joinpath(_ROOT, "diffsim", "julia", "bifurcation_scan.jl"))

r1 = JSON3.read(toggle_two_start(JSON3.write(Dict(
    "tx_A" => 1.0, "tx_B" => 1.0, "Kd" => 1.0, "n" => 2.0,
    "sim_time" => 1000.0, "n_points" => 51))))
@assert r1[:simulation_successful] == true
@assert r1[:steady_state_A_highA] > r1[:steady_state_B_highA]
@assert r1[:steady_state_B_highB] > r1[:steady_state_A_highB]
println("two_start OK: A_highA=", r1[:steady_state_A_highA],
        " B_highB=", r1[:steady_state_B_highB])

r2 = JSON3.read(toggle_ensemble(JSON3.write(Dict(
    "param_sets" => [Dict("tx_A" => 1.0), Dict("tx_A" => 3.0)],
    "sim_time" => 400.0, "n_points" => 21, "start" => "highA"))))
@assert r2[:simulation_successful] == true
@assert r2[:n_members] == 2
println("ensemble OK")

r3 = JSON3.read(toggle_sde_ensemble(JSON3.write(Dict(
    "n_runs" => 4, "seed" => 0, "sim_time" => 20.0, "n_points" => 11))))
@assert r3[:simulation_successful] == true
println("sde OK")

r4 = JSON3.read(bifurcation_1d(JSON3.write(Dict(
    "sweep_param" => "tx_A", "p_start" => 0.2, "p_end" => 5.0, "n_steps" => 12))))
@assert length(r4[:branch_x]) == 12
println("bifurcation_1d OK, folds=", length(r4[:fold_points]))

r5 = JSON3.read(bifurcation_2d(JSON3.write(Dict(
    "param_x" => "tx_A", "param_y" => "Kd",
    "px_min" => 0.5, "px_max" => 2.0, "py_min" => 0.5, "py_max" => 2.0,
    "n_grid" => 5))))
@assert length(r5[:px_values]) == 5
println("bifurcation_2d OK, bistable_cells=", r5[:n_bistable_cells])

println("ALL JULIA SMOKE TESTS PASSED")
