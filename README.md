# Genetic Circuit Mutation Simulator

A biophysical modeling and scientific machine learning (SciML) platform for simulating, analyzing, and learning mutational impacts on synthetic genetic circuits.

The platform centers on the canonical Gardner–Collins mutual-repression toggle switch, coupling nucleotide-level sequence mutations with biophysical parameter mapping, deterministic/stochastic dynamical systems, universal differential equations (UDEs), adjoint sensitivity analysis, and continuation-based bifurcation theory.

---

## Architecture Overview

The simulator connects five coordinated layers across Python and native Julia:

```text
                     Synthetic DNA Sequence
               [Promoters | RBSs | CDSs | Operators]
                               │
                               ▼
                    Mutation Engine (Python & Julia)
           [Substitutions, Coordinate-Safe Indels, Multi-Hit]
                               │
                               ▼
                   Biophysical Mapping Layer
       [PWM Promoters, Shine-Dalgarno RBS, Codon CDS, Operators]
                               │
                               ▼
               Dynamical Simulation & SciML Core
 ┌─────────────────────────────────────────────────────────────┐
 │ Deterministic ODEs (SciPy / OrdinaryDiffEq.jl Rodas5P/Tsit5)│
 │ Stochastic Dynamics (Gillespie SSA / Chemical Langevin SDE) │
 │ Universal Differential Equations (Lux.jl Neural ODEs)       │
 │ Adjoint Parameter Estimation (SciMLSensitivity.jl)          │
 │ Bifurcation & Continuation (Sequential & Pseudo-Arclength)  │
 └─────────────────────────────────────────────────────────────┘
                               │
                               ▼
                 Phenotype & Sensitivity Analysis
 [Two-Start Bistability | Wilson Score CIs | PRCC | Morris | Sobol | SBML]
```

1. **Mutation Engine**: Generates synthetic DNA cassettes and introduces user-configured substitutions, insertions, and deletions with coordinate-safe tracking and multi-hit handling.
2. **Biophysical Sequence-to-Parameter Mapping**: Translates sequence perturbations into kinetic parameters (`tx_*`, `tl_*`, `Kd`, `n`) using PWMs, spacing thermodynamics proxies, codon consequence logic, and operator binding affinities.
3. **Simulation Engines**:
   - **Deterministic**: Two-start ODE solvers testing for bistable attractor separation with automatic stiffness detection (`Rodas5P` / `Tsit5` / `scipy.integrate`).
   - **Stochastic**: Chemical Langevin Equation (CLE) SDE ensembles (`StochasticDiffEq.jl`) and Gillespie Direct Stochastic Simulation Algorithms (SSA).
4. **Scientific Machine Learning (SciML)**:
   - **Universal Differential Equations (UDE)**: Embeds neural networks (`Lux.jl`) directly into the toggle switch differential equations to discover unmodeled regulatory kinetics from mutant time-courses.
   - **Parameter Estimation**: Formulates inverse problems with adjoint sensitivity gradients (`SciMLSensitivity.jl`) and multi-start optimizers (Adam → L-BFGS) to infer underlying kinetic rates from observations.
   - **Numerical Continuation & Bifurcation**: Identifies saddle-node fold points and maps two-parameter bistability boundaries.
5. **Phenotypic Classification & Global Sensitivity**:
   - Robustness scoring with 95% Wilson score confidence intervals and attribution across failure modes.
   - Global sensitivity analysis via Latin Hypercube Sampling (LHS), Partial Rank Correlation Coefficients (PRCC), Morris screening, and Sobol variance decomposition.
   - Standardized SBML Level 3 Version 2 XML export.

---

## Mathematical & Biophysical Model

### Dynamical Equations

The mutual-repression toggle switch is governed by the two-gene coupled ODE system:

$$\frac{d[\text{mRNA}_A]}{dt} = \text{tx}_A \cdot \frac{K_d^n}{K_d^n + [\text{Protein}_B]^n} + \text{leakiness} - \text{deg}_{\text{mRNA}} \cdot [\text{mRNA}_A]$$

$$\frac{d[\text{mRNA}_B]}{dt} = \text{tx}_B \cdot \frac{K_d^n}{K_d^n + [\text{Protein}_A]^n} + \text{leakiness} - \text{deg}_{\text{mRNA}} \cdot [\text{mRNA}_B]$$

$$\frac{d[\text{Protein}_A]}{dt} = \text{tl}_A \cdot [\text{mRNA}_A] - \text{deg}_{\text{protein}} \cdot [\text{Protein}_A]$$

$$\frac{d[\text{Protein}_B]}{dt} = \text{tl}_B \cdot [\text{mRNA}_B] - \text{deg}_{\text{protein}} \cdot [\text{Protein}_B]$$

### Reference Parameters

| Parameter | Symbol | Nominal Value | Allowed Bounds | Biological Meaning |
|---|---|---:|---:|---|
| `tx_A`, `tx_B` | $v_{\text{tx}}$ | 1.0 | $10^{-4}$ – $10^2$ | Maximal transcription rate |
| `tl_A`, `tl_B` | $v_{\text{tl}}$ | 1.0 | $10^{-4}$ – $10^2$ | Maximal translation rate |
| `Kd` | $K_d$ | 1.0 | $10^{-3}$ – $10^3$ | Repression binding affinity constant |
| `n` | $n$ | 2.0 | 1.0 – 6.0 | Hill cooperativity coefficient |
| `leakiness` | $\beta_0$ | $10^{-4}$ | 0.0 – 1.0 | Basal promoter leakiness |
| `deg_mRNA` | $\gamma_m$ | 0.1 | $10^{-3}$ – 1.0 | mRNA degradation rate |
| `deg_protein` | $\gamma_p$ | 0.01 | $10^{-4}$ – 0.5 | Protein degradation rate |

---

## Sequence-to-Parameter Mapping

Mutations introduced into synthetic regulatory sequences perturb dynamical parameters via biophysical models normalized against the wild-type reference:

| Region | Biophysical Model | Parameter Impact |
|---|---|---|
| **Promoter** | Position Weight Matrix (PWM) scoring against $\sigma^{70}$ consensus elements ($-35$ and $-10$ boxes) with spacer distance penalty (optimal 17 bp). | Relative mutant/wild-type score scales transcription rate `tx_*`. |
| **RBS** | Core Shine–Dalgarno consensus matching, spacer distance to AUG start codon (optimal 5–9 nt), and AU-content proxy for mRNA secondary structure. | Relative mutant/wild-type score scales translation rate `tl_*`. |
| **CDS** | Full codon-reading-frame analysis distinguishing start codon loss, premature stop (nonsense), stop codon loss, frameshifting indels, in-frame indels, missense substitutions, and synonymous mutations. | Protein activity factor scales functional output and effective expression. |
| **Operator** | Sequence mismatch scoring against repressor binding motifs. | Scales effective dissociation constant `Kd` and cooperativity `n`. |

---

## Phenotype & Robustness Classification

For each mutant variant, a **two-start initial value protocol** tests for history-dependent attractor convergence:
- **High-A condition**: Initial state $[\text{mRNA}_A=1.0, \text{mRNA}_B=0.0, A=10.0, B=0.01]$
- **High-B condition**: Initial state $[\text{mRNA}_A=0.0, \text{mRNA}_B=1.0, A=0.01, B=10.0]$

Endpoints are categorized into a hierarchical taxonomy of phenotypic modes:

1. **Bistable (`bistable`)**: Two distinct, stable steady states are maintained with high expression of one repressor and low expression of the other.
2. **Monostable A (`monostable_A`)**: Both initial trajectories converge to a high-A / low-B state.
3. **Monostable B (`monostable_B`)**: Both initial trajectories converge to a high-B / low-A state.
4. **Dead Switch (`dead_switch`)**: Both repressors remain below detection thresholds ($<0.1$) due to severe expression or binding failure.
5. **Leaky / Loss of Bistability (`leaky` / `loss_of_bistability`)**: Circuit expresses both repressors simultaneously without clear mutually exclusive states.
6. **Unstable (`unstable`)**: System fails to converge or exhibits sustained oscillations.
7. **Simulation Failed (`simulation_failed`)**: Numerical solver divergence or unphysical states.

Robustness is summarized with asymmetric 95% Wilson score confidence intervals for finite-sample precision.

---

## Differentiable Simulation & SciML Core

The platform provides a dual architecture: a Python orchestration layer and a fully self-contained Julia package (`GeneticToggle.jl`).

| Capability | Backend | Features |
|---|---|---|
| **Stiff ODE Solving** | `OrdinaryDiffEq.jl` / `scipy` | Automatic stiffness detection (`Rodas5P` / `Tsit5`), two-start protocol, multi-threaded `EnsembleProblem`. |
| **SDE Chemical Langevin** | `StochasticDiffEq.jl` | Fast continuous-state molecular noise simulation via CLE ensembles. |
| **Universal Differential Equations** | `Lux.jl` + `SciMLSensitivity.jl` | Neural networks replace empirical Hill functions to reconstruct unknown regulatory interactions. |
| **Adjoint Parameter Estimation** | `SciMLSensitivity.jl` | Adjoint sensitivity gradients and multi-start optimization (Adam → L-BFGS) recovering parameters from observations. |
| **Bifurcation & Continuation** | Sequential Newton + Pseudo-Arclength | Detects fold (saddle-node) bifurcations and tracks 1D/2D bistability curves. |
| **Global Sensitivity** | Native Julia / `SALib` | Latin Hypercube Sampling (LHS), Partial Rank Correlation Coefficients (PRCC), Morris screening, and Sobol variance analysis. |
| **Standardized SBML** | `SBML.jl` / `diffsim.sbml` | Exports models to SBML Level 3 Version 2 for external verification in COPASI, BioModels, or Tellurium. |

---

## Installation

### Prerequisites
- Python 3.10+
- Julia 1.10+ (optional but recommended for SciML features; auto-installed if needed via `juliaup`)

### Python Setup

```bash
# Core installation
pip install -r requirements.txt

# Development and testing dependencies
pip install -r requirements-dev.txt

# Differentiable simulation / SciML dependencies
pip install -r requirements-ml.txt
```

### Julia Package Setup

The Julia package resides in `diffsim/julia`:

```bash
julia --project=diffsim/julia -e 'using Pkg; Pkg.instantiate()'
```

---

## Usage

### 1. Python Standard Monte Carlo Pipeline (`main.py`)

Run Monte Carlo mutation sweeps with deterministic ODEs or stochastic Gillespie SSA:

```bash
# Standard 1000-variant Monte Carlo sweep
python main.py --n 1000 --seed 42 --output-dir results/baseline

# Multi-hit variants (e.g., 3 mutations per variant)
python main.py --n 1000 --mutations-per-variant 3 --seed 42 --output-dir results/multi_hit

# Stochastic SSA ensemble (50 runs per state)
python main.py --n 100 --stochastic --stochastic-runs 50 --seed 42 --output-dir results/stochastic
```

### 2. Python SciML & Differentiable Simulation CLI (`toggle_ml.py`)

The extended CLI provides subcommands for neural ODEs, inverse problems, and bifurcation tracking:

```bash
# Monte Carlo simulation with Julia DifferentialEquations.jl backend
python toggle_ml.py monte-carlo --n 500 --seed 42

# Train Universal Differential Equation (UDE) on mutant trajectories
python toggle_ml.py ude-train --epochs 200 --hidden 16 --output-dir results/ude

# Inverse problem: recover parameters from time-course data
python toggle_ml.py estimate-params --starts 6 --output-dir results/estimation

# Continuation-based bifurcation scan along tx_A
python toggle_ml.py bifurcation --param-x tx_A --start 0.1 --end 8.0 --steps 50

# Global sensitivity analysis (LHS + PRCC, Morris, or Sobol)
python toggle_ml.py sensitivity --method prcc --n 256 --seed 42

# Export model to SBML Level 3 Version 2 XML
python toggle_ml.py sbml-export --output-dir results/sbml

# Run end-to-end integrated pipeline
python toggle_ml.py full-pipeline --n 100 --epochs 150 --seed 42
```

### 3. Native Julia CLI (`diffsim/julia/cli.jl`)

The Julia package is fully self-contained and can be run without Python:

```bash
# Native Julia Monte Carlo simulation
julia --project=diffsim/julia diffsim/julia/cli.jl monte-carlo --n 100 --seed 42

# Native Julia Global Sensitivity Analysis (PRCC, Morris, Sobol)
julia --project=diffsim/julia diffsim/julia/cli.jl sensitivity --method prcc --n 64

# Native Julia 1D bifurcation scan
julia --project=diffsim/julia diffsim/julia/cli.jl bifurcation --param tx_A --start 0.1 --end 10.0

# Native Julia SBML export
julia --project=diffsim/julia diffsim/julia/cli.jl sbml --output results/toggle.xml
```

---

## Testing & Quality Gates

The test suite validates correctness across both Python and Julia stacks:

```bash
# Run full Python test suite
pytest -q

# Run full Julia test suite
julia --project=diffsim/julia diffsim/julia/test/runtests.jl
```

---

## Repository Structure

```text
├── .github/
│   └── workflows/
│       └── ci.yml               # Multi-version CI matrix for Python and Julia
├── analysis/                    # Phenotypic classification, robustness metrics, ML pipeline
│   ├── failure_classifier.py    # Multi-mode steady-state classifier
│   ├── ml_analysis.py           # Comprehensive SciML analysis pipeline
│   ├── robustness_metrics.py    # Wilson score intervals & failure attribution
│   └── sensitivity.py           # Python sensitivity calculations
├── benchmarks/                  # Execution benchmarks across solvers and backends
│   └── benchmark.py
├── circuits/                    # Model definitions in Antimony format
│   └── toggle_switch.ant
├── diffsim/                     # Differentiable simulation & SciML package
│   ├── bifurcation.py           # Continuation and bifurcation wrapper
│   ├── ensemble.py              # Parallel ensemble simulations
│   ├── julia/                   # Standalone Julia package (GeneticToggle.jl)
│   │   ├── Project.toml         # Julia dependencies and compat specifications
│   │   ├── cli.jl               # Native Julia command-line interface
│   │   ├── toggle_ode.jl        # DifferentialEquations.jl ODE and SDE bridge
│   │   ├── ude_model.jl         # Lux.jl neural network embedded UDE
│   │   ├── parameter_estimation.jl # SciMLSensitivity adjoint optimizer
│   │   ├── bifurcation_scan.jl  # Continuation algorithm
│   │   ├── src/                 # Native Julia implementations
│   │   │   ├── Analysis.jl      # Landscapes, Cohen's d, fold detection
│   │   │   ├── BiophysicalMapping.jl # PWM, Shine-Dalgarno, and codon models
│   │   │   ├── GeneticToggle.jl # Core package aggregator and exports
│   │   │   ├── MonteCarlo.jl    # Multi-threaded native Monte Carlo
│   │   │   ├── PhenotypeClassifier.jl # Steady-state classification
│   │   │   ├── SBML.jl          # SBML Level 3 exporter
│   │   │   ├── Sensitivity.jl   # LHS, PRCC, Morris, Sobol
│   │   │   ├── SequenceMutator.jl # Cassette generation & indels
│   │   │   └── Visualization.jl # Terminal ASCII plots and tables
│   │   └── test/                # Julia test suite (runtests.jl, heavy_tests.jl)
│   ├── julia_bridge.py          # Python <-> Julia runtime bridge (juliacall/PythonCall)
│   ├── model.py                 # Canonical model definitions and Jacobians
│   ├── parameter_estimator.py   # Python parameter estimation interface
│   ├── sbml.py                  # Python SBML export wrapper
│   ├── sensitivity.py           # Global sensitivity wrapper
│   └── ude_trainer.py           # Python UDE training interface
├── docs/                        # Detailed documentation guides
│   ├── api.md
│   ├── index.md
│   ├── installation.md
│   ├── julia.md
│   ├── quickstart.md
│   └── version-support.md
├── examples/                    # Runnable demonstration scripts
│   ├── 01_monte_carlo.py
│   ├── 02_bifurcation.py
│   ├── 03_ude_surrogate.py
│   └── smoke_julia.jl
├── mapping/                     # Sequence-to-parameter biophysical mappings
│   ├── cds_mapping.py           # ORF consequences & translation effects
│   ├── promoter_mapping.py      # PWM scoring & spacing penalties
│   └── rbs_mapping.py           # Shine-Dalgarno & AU-content scoring
├── mutation_engine/             # DNA sequence generator and mutation logic
│   ├── mutation_types.py        # Mutation, region, and rate data structures
│   └── sequence_mutator.py      # Substitution, insertion, deletion engine
├── simulation/                  # ODE and SSA simulation backends
│   ├── deterministic.py         # Multi-backend ODE runner
│   └── stochastic.py            # Gillespie SSA and Chemical Langevin runner
├── tests/                       # Python test suite
├── visualization/               # Plotting and summary charts
├── CHANGELOG.md                 # Version history and migration notes
├── CITATION.cff                 # Citation metadata
├── LICENSE                      # MIT License
├── pyproject.toml               # Python package configuration
├── requirements.txt             # Core Python dependencies
├── requirements-ml.txt          # SciML and Julia bridge dependencies
├── main.py                      # Core Monte Carlo CLI entry point
└── toggle_ml.py                 # SciML & differentiable simulation CLI entry point
```

---

## Scientific Basis

- Gardner, T. S., Cantor, C. R. & Collins, J. J. Construction of a genetic toggle switch in *Escherichia coli*. *Nature* **403**, 339–342 (2000). [doi:10.1038/35002131](https://doi.org/10.1038/35002131)
- Salis, H. M., Mirsky, E. A. & Voigt, C. A. Automated design of synthetic ribosome binding sites to control protein expression. *Nat. Biotechnol.* **27**, 946–950 (2009). [doi:10.1038/nbt.1568](https://doi.org/10.1038/nbt.1568)
- Brewster, R. C. et al. The transcription factor titration effect dictates level of gene expression. *Cell* **156**, 1312–1323 (2014). [doi:10.1016/j.cell.2014.02.022](https://doi.org/10.1016/j.cell.2014.02.022)
- Rackauckas, C. et al. Universal Differential Equations for Scientific Machine Learning. *arXiv:2001.04385* (2020). [doi:10.48550/arXiv.2001.04385](https://doi.org/10.48550/arXiv.2001.04385)
- Gillespie, D. T. Exact stochastic simulation of coupled chemical reactions. *J. Phys. Chem.* **81**, 2340–2361 (1977). [doi:10.1021/j100540a008](https://doi.org/10.1021/j100540a008)
- Wilson, E. B. Probable inference, the law of succession, and statistical inference. *J. Am. Stat. Assoc.* **22**, 209–212 (1927). [doi:10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953)

---

## License

This project is licensed under the [MIT License](LICENSE).
