"""
parameter_estimator.py — Adjoint-based Parameter Estimation for Genetic Circuits.

Solves the inverse problem: recover biological kinetic parameters
(tx_A, tx_B, tl_A, tl_B, Kd, n) from observed time-course data.

Uses SciMLSensitivity (InterpolatingAdjoint) via JuliaBridge, with a scipy fallback.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.integrate import odeint
from scipy.optimize import minimize

from .julia_bridge import JuliaBridge, julia_available

logger = logging.getLogger(__name__)


PARAM_NAMES = ["tx_A", "tx_B", "tl_A", "tl_B", "Kd", "n"]

DEFAULT_BOUNDS = {
    "tx_A": (1e-3, 50.0),
    "tx_B": (1e-3, 50.0),
    "tl_A": (1e-3, 50.0),
    "tl_B": (1e-3, 50.0),
    "Kd": (1e-2, 100.0),
    "n": (1.0, 6.0),
}


class EstimationResult:
    """Container for parameter estimation results."""

    def __init__(
        self,
        params_mean: Dict[str, float],
        params_std: Dict[str, float],
        best_loss: float,
        convergence_rate: float,
        all_estimates: Optional[List[Dict[str, float]]] = None,
        backend: str = "julia_scimlsensitivity",
    ):
        self.params_mean = params_mean
        self.params_std = params_std
        self.best_loss = best_loss
        self.convergence_rate = convergence_rate
        self.all_estimates = all_estimates or [params_mean]
        self.backend = backend

    def summary(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "params_mean": self.params_mean,
            "params_std": self.params_std,
            "best_loss": self.best_loss,
            "convergence_rate": self.convergence_rate,
        }


class ParameterEstimator:
    """
    Inverse problem solver for the Gardner-Collins toggle switch.
    """

    def __init__(
        self,
        bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        prefer_julia: bool = True,
    ):
        self.bounds = bounds or DEFAULT_BOUNDS
        self.prefer_julia = prefer_julia
        self._bridge: Optional[JuliaBridge] = None

    def _get_bridge(self) -> Optional[JuliaBridge]:
        if not self.prefer_julia:
            return None
        try:
            if julia_available():
                if self._bridge is None:
                    self._bridge = JuliaBridge()
                return self._bridge
        except Exception as e:
            logger.warning("Failed to initialize Julia bridge for ParameterEstimator: %s", e)
        return None

    def estimate(
        self,
        observed_timecourse: Dict[str, Any],
        n_starts: int = 6,
        seed: int = 42,
    ) -> EstimationResult:
        """
        Estimate parameters from observed trajectory.
        observed_timecourse dict keys: 'time', 'A', 'B', optional 'mRNA_A0', 'mRNA_B0'.
        """
        bridge = self._get_bridge()
        t = np.asarray(observed_timecourse["time"], dtype=float)
        A_obs = np.asarray(observed_timecourse["A"], dtype=float)
        B_obs = np.asarray(observed_timecourse["B"], dtype=float)

        if bridge is not None:
            try:
                payload = {
                    "time": t.tolist(),
                    "A_obs": A_obs.tolist(),
                    "B_obs": B_obs.tolist(),
                    "n_starts": n_starts,
                    "seed": seed,
                    "bounds": {k: list(v) for k, v in self.bounds.items()},
                }
                res = bridge.call("estimate_parameters", **payload)
                return EstimationResult(
                    params_mean=dict(res["params_mean"]),
                    params_std=dict(res.get("params_std", {})),
                    best_loss=float(res.get("best_loss", 0.0)),
                    convergence_rate=float(res.get("convergence_rate", 1.0)),
                    backend="julia_scimlsensitivity",
                )
            except Exception as e:
                logger.warning("Julia parameter estimation failed: %s. Using scipy fallback.", e)

        return self._estimate_scipy(t, A_obs, B_obs, n_starts=n_starts, seed=seed)

    def _estimate_scipy(
        self,
        t: np.ndarray,
        A_obs: np.ndarray,
        B_obs: np.ndarray,
        n_starts: int,
        seed: int,
    ) -> EstimationResult:
        """Robust multi-start L-BFGS-B estimation via scipy."""
        rng = np.random.RandomState(seed)

        def ode_sys(y, time, p):
            mRNA_A, mRNA_B, A, B = np.maximum(y, 0.0)
            tx_A, tx_B, tl_A, tl_B, Kd, n = p
            deg_m, deg_p, leak = 0.1, 0.01, 1e-4
            hB = (Kd**n) / (Kd**n + B**n + 1e-10)
            hA = (Kd**n) / (Kd**n + A**n + 1e-10)
            dmA = tx_A * hB + leak - deg_m * mRNA_A
            dmB = tx_B * hA + leak - deg_m * mRNA_B
            dA = tl_A * mRNA_A - deg_p * A
            dB = tl_B * mRNA_B - deg_p * B
            return [dmA, dmB, dA, dB]

        y0 = [1.0, 0.0, float(A_obs[0]), float(B_obs[0])]

        def loss_fn(p):
            try:
                sol = odeint(ode_sys, y0, t, args=(p,), rtol=1e-5, atol=1e-7)
                pred_A = sol[:, 2]
                pred_B = sol[:, 3]
                return np.mean((pred_A - A_obs) ** 2 + (pred_B - B_obs) ** 2)
            except Exception:
                return 1e6

        bounds_list = [self.bounds[k] for k in PARAM_NAMES]
        fits = []
        best_loss = float("inf")

        for _ in range(n_starts):
            p0 = [rng.uniform(lo, hi) for lo, hi in bounds_list]
            res = minimize(loss_fn, p0, method="L-BFGS-B", bounds=bounds_list, options={"maxiter": 60})
            if res.success or res.fun < 1e4:
                fits.append((res.fun, res.x))
                if res.fun < best_loss:
                    best_loss = float(res.fun)

        if not fits:
            # Fallback default mean
            default_p = {k: 1.0 if k != "n" else 2.0 for k in PARAM_NAMES}
            return EstimationResult(
                params_mean=default_p,
                params_std={k: 0.0 for k in PARAM_NAMES},
                best_loss=1.0,
                convergence_rate=0.0,
                backend="scipy_lbfgsb",
            )

        # Take top fits
        fits.sort(key=lambda x: x[0])
        top_k = fits[: min(3, len(fits))]
        arr = np.array([x[1] for x in top_k])
        means = np.mean(arr, axis=0)
        stds = np.std(arr, axis=0)

        params_mean = {name: float(means[i]) for i, name in enumerate(PARAM_NAMES)}
        params_std = {name: float(stds[i]) for i, name in enumerate(PARAM_NAMES)}

        return EstimationResult(
            params_mean=params_mean,
            params_std=params_std,
            best_loss=best_loss,
            convergence_rate=len(fits) / float(n_starts),
            backend="scipy_lbfgsb",
        )


def estimate_parameters(
    observed_timecourse: Dict[str, Any],
    n_starts: int = 6,
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
) -> EstimationResult:
    """Convenience function for parameter estimation."""
    estimator = ParameterEstimator(bounds=bounds)
    return estimator.estimate(observed_timecourse, n_starts=n_starts)
