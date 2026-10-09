"""
Analysis Module

Provides tools for analyzing toggle switch simulation results,
including failure classification, robustness metrics, and sensitivity analysis.

Public API:
    - classify_failure: Classify simulation result as failure mode
    - compute_robustness: Compute robustness metrics from batch results
    - prcc_sensitivity: PRCC-based sensitivity analysis (SALib wrapper)
"""

from .failure_classifier import classify_failure, FailureMode
from .robustness_metrics import compute_robustness
from .sensitivity import prcc_sensitivity

__all__ = [
    'classify_failure',
    'FailureMode',
    'compute_robustness',
    'prcc_sensitivity'
]
