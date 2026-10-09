# Genetic Circuit Mutation Simulator

A reproducible Monte Carlo model for exploring how small sequence changes can alter the phenotype of a two-gene mutual-repression toggle switch.

The simulator connects four layers:

1. annotated synthetic DNA and sampled substitutions/insertions/deletions;
2. heuristic sequence-to-parameter effects for promoters, RBSs, CDSs, and operators;
3. deterministic ODE or optional stochastic SSA dynamics from two initial states; and
4. phenotype classification and uncertainty-aware robustness summaries.

This is an exploratory model, not a calibrated predictor of organismal fitness, containment failure, or experimental biosafety risk. Its sequence-to-parameter maps are transparent heuristics and should be replaced or calibrated with construct-specific measurements for research claims.

## What was made rigorous

- The default reference circuit is verified as bistable before mutant robustness is reported.
- Promoter and RBS effects are normalized to the corresponding wild-type sequence. A region therefore has a 1.0× effect when unchanged.
- Indels are coordinate-safe: deletions cannot cross annotations or consume another selected mutation site, and downstream region extraction accounts for coordinate shifts.
- A region with several mutations is scored once from its final sequence, rather than compounding the same combined score once per mutation.
- Both generated CDSs are complete open reading frames. CDS scoring distinguishes start loss, premature stop, stop loss, frameshift, in-frame indel, missense, and silent outcomes.
- Randomness is local and seed `0` is valid. The wild-type sequence, mutations, and mapping results reproduce from `--seed`.
- Stochastic analysis uses independent high-A and high-B ensembles instead of copying one ensemble into both classifier inputs.
- Robustness output includes a 95% Wilson interval and attributes multi-hit variants to every affected region and mutation type.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt
```

The core install includes the SciPy deterministic backend. For RoadRunner/Tellurium stochastic simulation and optional SALib analysis:

```bash
python -m pip install -r requirements-optional.txt
```

For development:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

For the Julia bridge and JAX-based tooling:

```bash
python -m pip install -r requirements-ml.txt
julia --project=diffsim/julia -e 'using Pkg; Pkg.instantiate()'
```

See `docs/installation.md` and `docs/version-support.md` for details.

## Quick start

```bash
# Reproducible deterministic run
python main.py --n 1000 --seed 42 --output-dir results/baseline

# Three mutations per variant
python main.py --n 1000 --mutations-per-variant 3 --seed 42 \
  --output-dir results/multi_hit

# SSA ensemble: R runs from each of the two initial states per variant
python main.py --n 100 --stochastic --stochastic-runs 50 --seed 42 \
  --output-dir results/stochastic
```

The CLI prints the reference phenotype before the batch starts. If custom base parameters are not bistable, the run continues with an explicit warning because the resulting percentage is not robustness of a functional toggle.

## Outputs

Each run writes:

- `results.csv`: variant mutations, all-hit region/type attribution, perturbed parameters, two-start steady states, classifier label, confidence, simulation status, and backend provenance;
- `robustness_summary.json`: counts, percentages, robustness score, 95% Wilson interval, reference phenotype/steady states, and stratified mutation summaries;
- `failure_heatmap.png`: failure-mode fractions by genomic region; and
- `failure_distribution.png`: overall phenotype distribution.

`region` and `mutation_type` remain first-hit compatibility columns. `mutation_regions` and `mutation_types` contain all hits and are used by the robustness analysis.

## Model

For gene A, with the symmetric equation for B:

```text
d(mRNA_A)/dt = tx_A * Kd^n / (Kd^n + B^n) + leakiness
                 - deg_mRNA * mRNA_A
dA/dt          = tl_A * mRNA_A - deg_protein * A
```

The reference parameters are:

| Parameter | Default | Allowed range |
|---|---:|---:|
| `tx_A`, `tx_B` | 1.0 | 1e-4–1e2 |
| `tl_A`, `tl_B` | 1.0 | 1e-4–1e2 |
| `Kd` | 1.0 | 1e-3–1e3 |
| `n` | 2.0 | 1–6 |
| `leakiness` | 1e-4 | 0–1 |
| `deg_mRNA` | 0.1 | fixed |
| `deg_protein` | 0.01 | fixed |

The smaller default leak term is intentional: at `0.01`, translation and degradation amplify basal transcription enough that the nominal reference converges to a symmetric monostable state. The CLI now records the reference check in every summary.

## Sequence-to-parameter mapping

| Region | Current approximation | Parameter effect |
|---|---|---|
| Promoter | best σ70 −35/−10 PWM match plus spacer score | mutant/wild-type `tx_*` ratio |
| RBS | Shine–Dalgarno match, start spacing, and AU-content proxy | mutant/wild-type `tl_*` ratio |
| CDS | codon-aware consequence rules | protein activity applied to `tx_*` and `tl_*` |
| Operator | mismatch count relative to the original operator | `Kd` and `n` multipliers |

The relative normalization is important because experimental promoter activity is commonly reported relative to a reference, and RBS activity is strongly context-dependent. The promoter and RBS functions remain simplified: they do not model the complete transcription-initiation energy landscape, RNA folding, standby sites, or coding-sequence context.

## Phenotype classification

The deterministic classifier follows this order:

1. backend failure;
2. sustained oscillation screen in either late trajectory;
3. failure to converge;
4. no expression;
5. separated high-A and high-B attractors;
6. excessive off/on expression within those attractors; and
7. loss of bistability.

Leakiness is only assigned when two separated states exist. A monostable state with both proteins high is classified as loss of bistability, avoiding overlapping labels.

## Interpretation limits

- Mutation-type options are relative sampling weights conditioned on the requested number of mutations; they are not per-generation mutation rates.
- The default sequence is synthetic and schematic, not an experimentally validated construct.
- PWM and mismatch rules capture directionally useful sequence logic but are not quantitative free-energy models.
- Applying CDS activity to both transcription and translation is a coarse proxy for combined loss of protein output and possible transcript destabilization.
- ODE concentrations are arbitrary units. SSA is only physically interpretable after rates, volumes, and molecule counts are calibrated consistently.
- Monte Carlo variants are independent under the sampling model. The Wilson interval quantifies finite-sample uncertainty, not biological model discrepancy.
- Multi-hit region summaries are descriptive attribution: they do not identify the causal mutation when several sites change together.

## Differentiable simulation toolkit

This project pairs the Python Monte Carlo pipeline with Julia
differential-equation tooling (stiff ODE/SDE solvers, adjoint sensitivity,
neural ODEs, numerical continuation) — an independent implementation using
standard community packages, with no affiliation to any single organization:

| Capability | Backend | Description |
|---|---|---|
| **Stiff-Aware ODE Solver** | OrdinaryDiffEq.jl (Rodas5P / Tsit5) | Automatic stiffness detection, two-start protocol, and ensemble parallel execution |
| **Universal Differential Equations (UDE)** | Lux.jl + adjoint sensitivity | Hybrid physics-informed neural network learning missing repression terms from mutant data |
| **Parameter Estimation (Inverse Problem)** | adjoint sensitivity (InterpolatingAdjoint) | Multi-start Adam → LBFGS optimization recovering kinetic rates from observed trajectories |
| **Bifurcation & Continuation** | sequential Newton continuation (+ pseudo-arclength refinement when available) | Fold bifurcations and 2D bistability boundaries |
| **Stochastic SDEs** | StochasticDiffEq.jl (Chemical Langevin) | Ensemble SDE simulation orders of magnitude faster than serial SSA for large counts |

Every Julia-backed capability includes a pure-Python fallback (`scipy`, `numpy`) ensuring testability across all platforms and environments. The Python fallbacks are real numerics (LSODA with analytic Jacobian, Euler–Maruyama CLE, Hill-fit UDE surrogate, Newton + eigenvalue continuation) — not synthetic placeholders. See `docs/version-support.md` for the Julia support matrix.

### ML CLI (`toggle_ml.py`)

```bash
# 1. Run Monte Carlo simulation with stiff ODE solver
python toggle_ml.py monte-carlo --n 1000 --seed 42

# 2. Train Universal Differential Equation (UDE) on mutant data
python toggle_ml.py ude-train --epochs 200 --hidden 16

# 3. Inverse problem: recover kinetic parameters from observed timecourses
python toggle_ml.py estimate-params --starts 6

# 4. Continuation-based bifurcation analysis along tx_A
python toggle_ml.py bifurcation --param-x tx_A --start 0.1 --end 8.0

# 5. Global sensitivity (LHS + PRCC; Sobol via SALib when installed)
python toggle_ml.py sensitivity --n 256 --seed 42

# 6. Export SBML Level 3 for BioModels / RoadRunner / COPASI interop
python toggle_ml.py sbml-export --output-dir ./results

# 7. Full end-to-end differentiable-simulation pipeline
python toggle_ml.py full-pipeline --n 100 --epochs 150 --seed 42
```

### Julia package (`diffsim/julia`)

The directory `diffsim/julia` is a registrable Julia package, **GeneticToggle**
(`Project.toml` with UUID, `[compat]`, `[extras]`/`test` targets):

```text
diffsim/julia/
├── Project.toml            # GeneticToggle 0.1.0 — deps + compat
├── src/GeneticToggle.jl    # ToggleParams, toggle_rhs!, ODEProblem builders
├── toggle_ode.jl           # toggle_two_start / toggle_ensemble / toggle_sde_ensemble (JSON bridge)
├── ude_model.jl            # neural-ODE UDE training + inference (Lux, loaded lazily)
├── parameter_estimation.jl # adjoint-based inverse problem
├── bifurcation_scan.jl     # sequential continuation + analytic Jacobian (+ optional PALC)
└── test/runtests.jl        # Test + SafeTestsets + Aqua quality gates
```

```bash
julia --project=diffsim/julia -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

### Foundation-readiness checklist

- [x] MIT license, `CITATION.cff`, `pyproject.toml`, CI (Python × Julia)
- [x] Canonical equations in one place per language (`diffsim/model.py`, `src/GeneticToggle.jl`)
- [x] Stiff-aware solvers with tolerances + retcode handling (Rodas5P/LSODA)
- [x] Ensemble semantics (Python `diffsim/ensemble.py`, Julia ensemble SDE)
- [x] Honest continuation (Newton/eigenvalue grid + PALC refinement when loadable)
- [x] Adjoint sensitivity + multi-start Adam→LBFGS inverse problem
- [x] Neural ODE with Lux + data-driven Python surrogate
- [x] SBML export, LHS/PRCC + Sobol sensitivity, Aqua tests
- [x] Governance (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`), `CHANGELOG.md`, `docs/`, `examples/`, `benchmarks/`

## Project layout

```text
diffsim/           differentiable-simulation bridge (JuliaBridge, UDE, parameter estimation, bifurcation)
  ├── julia/       registrable GeneticToggle.jl package + JSON bridge files
  │   ├── src/GeneticToggle.jl
  │   └── test/runtests.jl
  ├── model.py          # canonical ToggleParams / RHS / Jacobian (single source of truth)
  ├── julia_bridge.py
  ├── ude_trainer.py
  ├── parameter_estimator.py
  ├── bifurcation.py
  ├── sensitivity.py    # LHS/PRCC + Sobol global sensitivity
  ├── ensemble.py       # ensemble-style parallel Monte Carlo
  └── sbml.py           # SBML Level 3 export
sciml/             deprecated alias of diffsim/ (removed in 0.4.0)
mutation_engine/   mutation records, annotations, and coordinate-safe edits
mapping/           promoter, RBS, CDS, and operator effect models
simulation/        Julia ODE/SDE, SciPy, and RoadRunner backends
analysis/          phenotype classification, robustness, and ML analysis pipeline
visualization/     heatmaps and time-course plotting
tests/             smoke, integration, and bridge unit tests
docs/              installation, quickstart, API, Julia, version support
examples/          runnable scripts (Monte Carlo, bifurcation, UDE, Julia smoke)
benchmarks/        backend timing harness
main.py            standard command-line Monte Carlo pipeline
toggle_ml.py       extended differentiable-simulation command-line interface
```

## Scientific basis

- Gardner, Cantor, and Collins introduced the mutually inhibitory synthetic toggle and the conditions for bistability: [Nature 403, 339–342 (2000)](https://doi.org/10.1038/35002131).
- Salis, Mirsky, and Voigt showed that bacterial translation initiation depends on multiple energetic terms and sequence context, motivating the RBS model's explicitly heuristic status: [Nature Biotechnology 27, 946–950 (2009)](https://doi.org/10.1038/nbt.1568).
- Experimental σ70 promoter libraries support the importance of −10/−35 elements, near-17-bp spacing, and surrounding sequence context: [Nucleic Acids Research 39, 1131–1141 (2011)](https://doi.org/10.1093/nar/gkq810) and [BMC Biology 19, 253 (2021)](https://doi.org/10.1186/s12915-021-01163-1).
- Kinney and colleagues demonstrated quantitative sequence–function inference for the *E. coli* lac regulatory region, illustrating why calibrated energy matrices are preferable to a universal per-mismatch factor: [PNAS 107, 9158–9163 (2010)](https://doi.org/10.1073/pnas.1004290107).
- The optional stochastic backend follows the stochastic simulation framework of [Gillespie, J. Phys. Chem. 81, 2340–2361 (1977)](https://doi.org/10.1021/j100540a008).
- The reported binomial interval uses the Wilson score method described by the [NIST/SEMATECH handbook](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm).

## License

MIT
