# Version support

## Python

3.10 – 3.13 (tested in CI). Core dependencies: NumPy, SciPy, pandas,
matplotlib, seaborn, juliacall.

## Julia

| Julia | Status |
|-------|--------|
| 1.10, 1.11 | Fully supported; `Pkg.test()` runs in CI |
| 1.12 | Supported with graceful degradation |

On Julia 1.12, released versions of some upstream neural/continuation
packages (Lux 1.4, BifurcationKit 0.3) do not precompile. The bridge detects
this at load time: ODE/SDE solves, the continuation grid, and adjoint
parameter estimation keep working, while neural-UDE training and PALC
refinement are skipped in favor of the pure-Python fallbacks. No user action
is needed; set `GENETIC_TOGGLE_NO_LUX=1` / `GENETIC_TOGGLE_NO_BK=1` to skip
the probe entirely.

## Fallback matrix

| Capability | Julia backend | Pure-Python fallback |
|---|---|---|
| Two-start ODE | Rodas5P/Tsit5 | LSODA/RK45 + analytic Jacobian |
| SDE ensemble | Chemical Langevin ensemble | Euler–Maruyama CLE |
| UDE training | Lux neural ODE + adjoint | Hill-parameter surrogate fit |
| Inverse problem | adjoint + Adam→LBFGS | multi-start L-BFGS-B |
| Continuation | PALC + Newton grid | Newton grid + eigenvalue stability |
