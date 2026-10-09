"""
diffsim — differentiable-simulation bridge for the Genetic Circuit Mutation Simulator.

This sub-package connects the Python Monte Carlo pipeline to Julia
differential-equation tooling (stiff ODE/SDE solvers, adjoint sensitivity,
neural ODEs, numerical continuation), enabling:

  • Stiff-aware ODE solving (Rodas5P/Tsit5) — two-start protocol + ensembles
  • Universal Differential Equations (UDE) — a neural network embedded in the
    ODE learns the regulatory term from Monte Carlo data
  • Adjoint-based parameter estimation — multi-start Adam → LBFGS recovery of
    kinetic rates from observed trajectories (inverse problem)
  • Numerical continuation — fold (saddle-node) bifurcations and 2D
    bistability boundaries
  • Chemical Langevin SDE ensembles — faster than serial SSA at large counts

All Julia calls go through `julia_bridge.py`, which bootstraps the Julia
environment automatically on first use and handles NumPy ↔ Julia Array
conversions transparently. Every capability has a pure-Python fallback
(`scipy`, `numpy`) so the full test suite runs without Julia installed.

Public API
----------
from diffsim import JuliaBridge, UDETrainer, ParameterEstimator, BifurcationAnalyzer
"""

from .julia_bridge import JuliaBridge, julia_available
from .model import ToggleParams, coerce_params, PARAM_BOUNDS, DEFAULT_PARAMS
from .ude_trainer import UDETrainer
from .parameter_estimator import ParameterEstimator
from .bifurcation import BifurcationAnalyzer
from .sensitivity import sensitivity_scan, sobol_scan, elementary_effects
from .ensemble import run_ensemble
from .sbml import toggle_to_sbml

__all__ = [
    "JuliaBridge",
    "julia_available",
    "ToggleParams",
    "coerce_params",
    "PARAM_BOUNDS",
    "DEFAULT_PARAMS",
    "UDETrainer",
    "ParameterEstimator",
    "BifurcationAnalyzer",
    "sensitivity_scan",
    "sobol_scan",
    "elementary_effects",
    "run_ensemble",
    "toggle_to_sbml",
]
