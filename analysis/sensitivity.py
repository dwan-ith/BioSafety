"""
Sensitivity Analysis Module

Provides PRCC (Partial Rank Correlation Coefficient) sensitivity analysis
using SALib as an optional backend.

PRCC is useful for identifying which parameters most strongly influence
circuit behavior in the presence of model nonlinearity.

Public API:
    prcc_sensitivity(params, outputs) -> dict
"""

import numpy as np
from typing import Dict, List, Optional, Any
import warnings

# Try to import SALib
try:
    from SALib.analyze import rbd_fast
    from SALib.sample import saltelli
    SALIB_AVAILABLE = True
except ImportError:
    SALIB_AVAILABLE = False


def prcc_sensitivity(
    params: np.ndarray,
    outputs: np.ndarray,
    param_names: Optional[List[str]] = None,
    method: str = 'prcc'
) -> Dict[str, Any]:
    """
    Perform sensitivity analysis to identify influential parameters.
    
    Uses PRCC (Partial Rank Correlation Coefficient) or SALib methods
    to quantify parameter importance.
    
    Args:
        params: 2D array of parameter values (n_samples x n_params)
        outputs: 1D array of output values (n_samples,)
        param_names: Optional list of parameter names
        method: Sensitivity method ('prcc' or 'fast')
    
    Returns:
        Dict containing:
            - 'sensitivity': Dict mapping param name to sensitivity value
            - 'ranking': List of params ranked by sensitivity
            - 'method': Method used
            - 'salib_available': Whether SALib was used
    
    Notes:
        - PRCC values range from -1 to 1
        - |PRCC| > 0.3 typically considered significant
        - Positive = increasing param increases output
        - Negative = increasing param decreases output
    """
    if param_names is None:
        param_names = [f'param_{i}' for i in range(params.shape[1])]
    
    result = {
        'sensitivity': {},
        'ranking': [],
        'method': method,
        'salib_available': SALIB_AVAILABLE
    }
    
    if method == 'prcc':
        # Use built-in PRCC calculation
        sensitivities = _calculate_prcc(params, outputs)
        
        for i, name in enumerate(param_names):
            result['sensitivity'][name] = sensitivities[i]
        
        # Rank by absolute sensitivity
        ranked = sorted(
            result['sensitivity'].items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )
        result['ranking'] = [name for name, _ in ranked]
    
    elif method == 'fast' and SALIB_AVAILABLE:
        # Use SALib FAST method
        result = _salib_fast_analysis(params, outputs, param_names)
    
    else:
        warnings.warn(f"Method '{method}' not available, falling back to PRCC")
        return prcc_sensitivity(params, outputs, param_names, method='prcc')
    
    return result


def _calculate_prcc(
    params: np.ndarray,
    outputs: np.ndarray
) -> np.ndarray:
    """
    Calculate Partial Rank Correlation Coefficients.
    
    PRCC measures the correlation between each parameter and the output
    while controlling for the effects of other parameters.
    
    Uses rank transformation to handle nonlinear relationships.
    """
    from scipy import stats
    
    n_samples, n_params = params.shape
    
    if n_samples < 10:
        warnings.warn("Small sample size may lead to unreliable PRCC estimates")
    
    # Rank transform
    ranked_params = np.apply_along_axis(stats.rankdata, 0, params)
    ranked_output = stats.rankdata(outputs)
    
    prcc_values = np.zeros(n_params)
    
    for i in range(n_params):
        # For each parameter, compute partial correlation
        # controlling for other parameters
        
        # Regress parameter i on other parameters
        other_params = np.delete(ranked_params, i, axis=1)
        param_residuals = _residuals_linear(ranked_params[:, i], other_params)
        
        # Regress output on other parameters
        output_residuals = _residuals_linear(ranked_output, other_params)
        
        # PRCC = correlation of residuals
        if np.std(param_residuals) > 0 and np.std(output_residuals) > 0:
            prcc, _ = stats.pearsonr(param_residuals, output_residuals)
        else:
            prcc = 0.0
        
        prcc_values[i] = prcc
    
    return prcc_values


def _residuals_linear(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """
    Calculate residuals from linear regression of y on X.
    """
    if X.shape[1] == 0:
        return y - np.mean(y)
    
    # Add intercept
    X_with_intercept = np.column_stack([np.ones(len(y)), X])
    
    # Solve least squares
    try:
        coeffs, _, _, _ = np.linalg.lstsq(X_with_intercept, y, rcond=None)
        predicted = X_with_intercept @ coeffs
        residuals = y - predicted
    except np.linalg.LinAlgError:
        residuals = y - np.mean(y)
    
    return residuals


def _salib_fast_analysis(
    params: np.ndarray,
    outputs: np.ndarray,
    param_names: List[str]
) -> Dict[str, Any]:
    """
    Perform FAST sensitivity analysis using SALib.
    """
    result = {
        'sensitivity': {},
        'ranking': [],
        'method': 'fast',
        'salib_available': True
    }
    
    try:
        # Define problem for SALib
        problem = {
            'num_vars': len(param_names),
            'names': param_names,
            'bounds': [
                [params[:, i].min(), params[:, i].max()]
                for i in range(len(param_names))
            ]
        }
        
        # Run FAST analysis
        Si = rbd_fast.analyze(problem, params, outputs)
        
        for i, name in enumerate(param_names):
            result['sensitivity'][name] = Si['S1'][i]
        
        # Rank by sensitivity
        ranked = sorted(
            result['sensitivity'].items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )
        result['ranking'] = [name for name, _ in ranked]
        
        # Include additional indices if available
        if 'S1_conf' in Si:
            result['confidence'] = {
                name: Si['S1_conf'][i]
                for i, name in enumerate(param_names)
            }
    
    except Exception as e:
        warnings.warn(f"SALib analysis failed: {e}, falling back to PRCC")
        return prcc_sensitivity(params, outputs, param_names, method='prcc')
    
    return result


def generate_sensitivity_report(
    sensitivity_result: Dict[str, Any],
    threshold: float = 0.3
) -> str:
    """
    Generate a human-readable sensitivity analysis report.
    
    Args:
        sensitivity_result: Result from prcc_sensitivity()
        threshold: Threshold for "significant" sensitivity
    
    Returns:
        Formatted report string
    """
    lines = []
    lines.append("=" * 50)
    lines.append("PARAMETER SENSITIVITY ANALYSIS REPORT")
    lines.append("=" * 50)
    lines.append(f"Method: {sensitivity_result.get('method', 'unknown')}")
    lines.append(f"SALib available: {sensitivity_result.get('salib_available', False)}")
    lines.append("")
    
    lines.append("SENSITIVITY RANKINGS:")
    lines.append("-" * 30)
    
    for rank, param in enumerate(sensitivity_result.get('ranking', []), 1):
        sens_value = sensitivity_result['sensitivity'].get(param, 0)
        significance = "***" if abs(sens_value) > threshold else ""
        lines.append(f"{rank}. {param}: {sens_value:.4f} {significance}")
    
    lines.append("")
    lines.append(f"*** = significant (|sensitivity| > {threshold})")
    
    return "\n".join(lines)
