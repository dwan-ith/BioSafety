# API overview

## Canonical model — `diffsim.model`

Single source of truth: `ToggleParams`, `toggle_rhs`, `toggle_jacobian`,
`steady_state_residual`, `solve_steady_state`, `is_stable`,
`stiffness_ratio`, `choose_solver_name`, `coerce_params`.

## Simulation — `simulation/`

- `simulation.deterministic.simulate_deterministic(..., backend=...)` —
  `"diffeq_jl"` (Julia Rodas5P/Tsit5), `"scipy"` (LSODA/RK45 + analytic
  Jacobian), or RoadRunner/Tellurium when installed.
- `simulation.stochastic.simulate_gillespie(...)`,
  `simulate_sde_cle(...)` — SSA plus Chemical Langevin (Julia ensemble or
  Euler–Maruyama fallback).

## Learning & analysis — `diffsim/`

- `diffsim.ude_trainer.UDETrainer` / `train_ude` / `predict_ude`
- `diffsim.parameter_estimator.ParameterEstimator` / `estimate_parameters`
- `diffsim.bifurcation.BifurcationAnalyzer` / `compute_bifurcation_diagram`
- `diffsim.sensitivity`: `sensitivity_scan`, `sobol_scan`, `elementary_effects`
- `diffsim.ensemble.run_ensemble`, `diffsim.sbml.toggle_to_sbml`
- `analysis.ml_analysis.run_ml_pipeline` (aliases kept for 0.2.x names)

## Julia — `GeneticToggle`

`toggle_two_start`, `toggle_ensemble`, `toggle_sde_ensemble`,
`bifurcation_1d`, `bifurcation_2d`, `ude_train`, `ude_predict`,
`estimate_parameters` — JSON in, JSON out; see `docs/julia.md`.
