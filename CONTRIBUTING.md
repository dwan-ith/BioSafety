# Contributing

Thanks for helping with the Genetic Circuit Mutation Simulator. This guide keeps
contributions reviewable and the test suite green.

## Development setup

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

Optional extras:

```bash
python -m pip install -r requirements-optional.txt  # stochastic backends, SALib
python -m pip install -r requirements-ml.txt        # Julia bridge + JAX tooling
```

Julia (optional, for `diffsim/julia` work):

```bash
julia --project=diffsim/julia -e 'using Pkg; Pkg.instantiate()'
julia --project=diffsim/julia examples/smoke_julia.jl
```

## Ground rules

1. **Verify through execution.** New behavior needs tests under `tests/`; run the
   full Python suite before opening a PR. Julia changes need a passing
   `examples/smoke_julia.jl` run (note your Julia version in the PR).
2. **Keep the pure-Python fallbacks real.** Every Julia-backed capability must
   work without Julia installed (see `diffsim/*` fallbacks and
   `tests/test_diffsim_upgrades.py`).
3. **Backward compatibility.** Public renames keep deprecated aliases with a
   removal version (see `tests/test_compat_shims.py` for the pattern).
4. **No generated artifacts.** Never commit `results/`, `*.csv`, `*.png`, or
   `diffsim/julia/Manifest.toml`.
5. **Small, focused PRs.** One concern per PR; fill in the PR template.

## Julia version support

| Julia | Status |
|-------|--------|
| 1.10, 1.11 | Fully supported (`Pkg.test()` runs in CI) |
| 1.12 | Supported with graceful degradation: ODE/SDE/continuation-grid/estimation work; neural-UDE and BifurcationKit continuation are skipped automatically when those upstream packages do not load, and the Python layer falls back accordingly |

If you add a Julia dependency, check that it precompiles on all supported
versions, or load it lazily with a clear error (see `_bk_available` /
`_lux_ok` in `diffsim/julia/*.jl`).

## Release process

1. Update `CHANGELOG.md` and bump `pyproject.toml` / `CITATION.cff`.
2. Tag `vX.Y.Z`; CI runs the Python matrix plus Julia 1.10/1.11 tests and the
   1.12 smoke job.
