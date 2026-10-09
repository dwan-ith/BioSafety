# Changelog

All notable user-facing changes are recorded here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.0.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [0.3.0] — 2026-09-11

### Changed (breaking, with deprecation aliases)

- Renamed the scientific-ML bridge package `sciml` → `diffsim`. The old
  `sciml.*` imports keep working until 0.4.0 (see `tests/test_compat_shims.py`).
- Renamed `main_sciml.py` → `toggle_ml.py` (old CLI delegates with a warning)
  and `analysis/sciml_analysis.py` → `analysis/ml_analysis.py`
  (`MLAnalysisReport`, `run_ml_pipeline`; old names aliased).
- `requirements-sciml.txt` → `requirements-ml.txt` (old file includes the new one).
- Public language no longer claims affiliation with any external organization;
  third-party package names (Lux.jl, BifurcationKit.jl, …) are unchanged.

### Added

- Julia `GeneticToggle` package completed: `toggle_ensemble` entry point,
  `ude_predict` inference entry point, expanded `test/runtests.jl` + opt-in
  `test/heavy_tests.jl` (`GENETIC_TOGGLE_HEAVY=1`), registry-validated UUIDs,
  trimmed meta-dependencies.
- Graceful degradation on Julia 1.12: BifurcationKit and Lux load lazily and
  the Newton-grid / Hill-fit fallbacks take over automatically.
- `examples/` (Monte Carlo, bifurcation, UDE surrogate, Julia smoke) and
  `benchmarks/benchmark.py`.
- Governance: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`,
  PR/issue templates, `docs/`.

### Fixed

- Julia `range(start, stop, n)` → `range(start, stop; length=n)` in UDE grid
  and bifurcation sweeps.
- `sol.retcode == :Success` → `successful_retcode(sol)` (ReturnCode enum).
- `OptimizationOptimisers.LBFGS` → `OptimizationOptimJL.LBFGS`; Lux batch
  shape (`2×1` matrix) and local sigmoid.

## [0.2.0] — 2026-09-10

- Canonical `ToggleParams`/RHS/Jacobian model, LSODA backend with analytic
  Jacobian, Euler–Maruyama CLE fallback, Hill-fit UDE surrogate, Newton +
  eigenvalue continuation, SBML export, LHS/PRCC + Sobol sensitivity,
  ensemble runner, `pyproject.toml`, CI.
