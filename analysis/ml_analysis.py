"""
ml_analysis.py — High-level differentiable-simulation analysis pipeline.

Connects Monte Carlo simulation results to the diffsim suite:
  1. Universal Differential Equation (UDE) training on observed trajectories.
  2. Inverse problem parameter estimation on top variants.
  3. Continuation-based bifurcation analysis comparing wild-type and mutants.
  4. Comprehensive summary report generation.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from diffsim.ude_trainer import UDETrainer, UDEResult
from diffsim.parameter_estimator import ParameterEstimator, EstimationResult
from diffsim.bifurcation import BifurcationAnalyzer, BifurcationResult

logger = logging.getLogger(__name__)


class MLAnalysisReport:
    """Consolidated report for ML analyses on genetic circuit mutants."""

    def __init__(
        self,
        ude_result: Optional[UDEResult] = None,
        parameter_estimates: Optional[Dict[str, EstimationResult]] = None,
        bifurcation_result: Optional[BifurcationResult] = None,
    ):
        self.ude_result = ude_result
        self.parameter_estimates = parameter_estimates or {}
        self.bifurcation_result = bifurcation_result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ude_summary": self.ude_result.summary() if self.ude_result else None,
            "parameter_estimates": {
                k: v.summary() for k, v in self.parameter_estimates.items()
            },
            "bifurcation_summary": (
                self.bifurcation_result.summary() if self.bifurcation_result else None
            ),
        }


def run_ml_pipeline(
    trajectories: List[Dict[str, Any]],
    wildtype_params: Optional[Dict[str, float]] = None,
    n_epochs_ude: int = 150,
    n_starts_estimation: int = 4,
    bifurcation_param: str = "tx_A",
) -> MLAnalysisReport:
    """
    Run full differentiable-simulation pipeline on simulation results.

    Parameters
    ----------
    trajectories : list of dict
        Time-course trajectories each containing 'time', 'A', 'B'.
    wildtype_params : dict, optional
        Base parameters of the toggle switch.
    n_epochs_ude : int
        Number of epochs for UDE neural network training.
    n_starts_estimation : int
        Multi-start optimizers for inverse parameter recovery.
    bifurcation_param : str
        Parameter to sweep in 1D continuation.

    Returns
    -------
    MLAnalysisReport
    """
    base_params = wildtype_params or {
        "tx_A": 1.0,
        "tx_B": 1.0,
        "tl_A": 1.0,
        "tl_B": 1.0,
        "Kd": 1.0,
        "n": 2.0,
    }

    logger.info("Starting differentiable-simulation analysis pipeline...")

    # 1. UDE Training
    logger.info("Training UDE model on %d trajectories...", len(trajectories))
    trainer = UDETrainer(hidden_units=16)
    ude_res = trainer.train(
        trajectories=trajectories,
        n_epochs_adam=int(n_epochs_ude * 0.7),
        n_epochs_bfgs=int(n_epochs_ude * 0.3),
        circuit_params=base_params,
    )

    # 2. Parameter Estimation on representative trajectory
    param_estimates = {}
    if trajectories:
        logger.info("Performing inverse problem parameter estimation...")
        estimator = ParameterEstimator()
        est_res = estimator.estimate(
            observed_timecourse=trajectories[0],
            n_starts=n_starts_estimation,
        )
        param_estimates["primary_variant"] = est_res

    # 3. Bifurcation Analysis
    logger.info("Computing bifurcation diagram for parameter %s...", bifurcation_param)
    analyzer = BifurcationAnalyzer()
    bif_res = analyzer.scan_1d(
        sweep_param=bifurcation_param,
        p_start=0.1,
        p_end=8.0,
        n_steps=40,
        base_params=base_params,
    )

    report = MLAnalysisReport(
        ude_result=ude_res,
        parameter_estimates=param_estimates,
        bifurcation_result=bif_res,
    )
    logger.info("Differentiable-simulation analysis pipeline complete.")
    return report


# Backward-compatible aliases (deprecated since 0.3.0, removed in 0.4.0).
SciMLAnalysisReport = MLAnalysisReport
run_sciml_pipeline = run_ml_pipeline
