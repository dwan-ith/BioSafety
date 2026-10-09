# Julia package (`GeneticToggle`)

`diffsim/julia/` is a registrable Julia package (MIT, UUID, `[compat]`,
test targets) mirroring the Python canonical equations.

## Layout

```text
diffsim/julia/
├── Project.toml            # GeneticToggle 0.1.0
├── src/GeneticToggle.jl    # ToggleParams, toggle_rhs!, ODEProblem builders
├── toggle_ode.jl           # toggle_two_start / toggle_ensemble / toggle_sde_ensemble
├── ude_model.jl            # ude_train / ude_predict (Lux, loaded lazily)
├── parameter_estimation.jl # estimate_parameters (adjoint-based)
├── bifurcation_scan.jl     # sequential continuation + optional PALC refinement
└── test/{runtests,heavy_tests}.jl
```

## Design principles

- **JSON in, JSON out.** Every bridge entry point takes one JSON string and
  returns one JSON string — no custom serialization.
- **Graceful degradation.** BifurcationKit and Lux are loaded lazily
  (`_bk_available`, `_lux_ok`); when an upstream release does not support the
  running Julia version, the Newton-grid and Python-surrogate fallbacks take
  over automatically. Disable explicitly with `GENETIC_TOGGLE_NO_BK=1` /
  `GENETIC_TOGGLE_NO_LUX=1`.
- **Version-tolerant numerics.** `successful_retcode` instead of Symbol
  comparison; analytic Jacobians; stiffness-aware solver choice.

## Testing

```bash
julia --project=diffsim/julia -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
GENETIC_TOGGLE_HEAVY=1 julia --project=diffsim/julia -e 'using Pkg; Pkg.test()'  # + neural/estimation
```
