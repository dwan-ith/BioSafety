"""
bifurcation.py — Bifurcation Analysis and Bistability Boundary Mapping.

Performs continuation-style bifurcation analysis to map steady-state branches
and locate fold (saddle-node) bifurcations bounding the bistable regime.

Uses the Julia continuation backend via JuliaBridge, with a pure-Python
Newton/eigenvalue fallback (no finite differences).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .julia_bridge import JuliaBridge, julia_available

logger = logging.getLogger(__name__)


class BifurcationResult:
    """Container for bifurcation analysis results."""

    def __init__(
        self,
        branch_x: np.ndarray,
        branch_A: np.ndarray,
        branch_B: np.ndarray,
        fold_points: List[Dict[str, float]],
        sweep_param: str,
        backend: str = "julia_bifurcationkit",
        diagram_2d: Optional[Dict[str, Any]] = None,
    ):
        self.branch_x = np.asarray(branch_x)
        self.branch_A = np.asarray(branch_A)
        self.branch_B = np.asarray(branch_B)
        self.fold_points = fold_points
        self.sweep_param = sweep_param
        self.backend = backend
        self.diagram_2d = diagram_2d
        self.stable_flags: List[bool] = []
        self.bistable_flags: List[bool] = []

    def summary(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "sweep_param": self.sweep_param,
            "n_points": len(self.branch_x),
            "n_fold_points": len(self.fold_points),
            "fold_points": self.fold_points,
            "has_bistability": len(self.fold_points) >= 2
            or any(getattr(self, "bistable_flags", [])),
        }


class BifurcationAnalyzer:
    """Bifurcation Analyzer for the genetic toggle switch."""

    def __init__(self, prefer_julia: bool = True):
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
            logger.warning("Failed to initialize Julia bridge for BifurcationAnalyzer: %s", e)
        return None

    def scan_1d(
        self,
        sweep_param: str = "tx_A",
        p_start: float = 0.1,
        p_end: float = 10.0,
        n_steps: int = 50,
        base_params: Optional[Dict[str, float]] = None,
    ) -> BifurcationResult:
        """1-D sweep computing steady-state branches and fold bifurcations."""
        params = base_params or {}
        bridge = self._get_bridge()

        if bridge is not None:
            try:
                payload = {
                    "sweep_param": sweep_param,
                    "p_start": p_start,
                    "p_end": p_end,
                    "n_steps": n_steps,
                    "tx_A": float(params.get("tx_A", 1.0)),
                    "tx_B": float(params.get("tx_B", 1.0)),
                    "tl_A": float(params.get("tl_A", 1.0)),
                    "tl_B": float(params.get("tl_B", 1.0)),
                    "Kd": float(params.get("Kd", 1.0)),
                    "n": float(params.get("n", 2.0)),
                }
                res = bridge.call("bifurcation_1d", **payload)
                keys = ("branch_x", "branch_A", "branch_B",
                        "branch_A_ss", "branch_B_ss")
                bx = res.get("branch_x", [])
                bA = res.get("branch_A", res.get("branch_A_ss", []))
                bB = res.get("branch_B", res.get("branch_B_ss", []))
                return BifurcationResult(
                    branch_x=bx, branch_A=bA, branch_B=bB,
                    fold_points=res.get("fold_points", []),
                    sweep_param=sweep_param,
                    backend="julia_bifurcationkit",
                )
            except Exception as e:
                logger.warning("Julia bifurcation 1D scan failed: %s. Using scipy fallback.", e)

        return self._scan_1d_scipy(sweep_param, p_start, p_end, n_steps, params)

    def _scan_1d_scipy(
        self,
        sweep_param: str,
        p_start: float,
        p_end: float,
        n_steps: int,
        base_params: Dict[str, float],
    ) -> BifurcationResult:
        """Newton + analytic-Jacobian stability sweep (pure-Python fallback)."""
        from diffsim.model import coerce_params, solve_steady_state, is_stable, DEFAULT_PARAMS
        p_vals = np.linspace(p_start, p_end, n_steps)
        base = dict(DEFAULT_PARAMS)
        base.update(base_params)

        branch_x, branch_A, branch_B = [], [], []
        stable_flags, bistable_flags = [], []
        for p_val in p_vals:
            cur = dict(base)
            cur[sweep_param] = float(p_val)
            p = coerce_params(cur)
            ss1 = solve_steady_state(p, np.array([1.0, 0.0, 10.0, 0.01]))
            ss2 = solve_steady_state(p, np.array([0.0, 1.0, 0.01, 10.0]))
            s1, s2 = is_stable(ss1, p), is_stable(ss2, p)
            diff = float(abs(ss1[2] - ss2[2]) / (max(ss1[2], ss2[2]) + 1e-6))
            bistable = bool(s1 and s2 and diff > 0.2)
            branch_x.append(float(p_val))
            branch_A.append(float(ss1[2]))
            branch_B.append(float(ss1[3]))
            stable_flags.append(bool(s1))
            bistable_flags.append(bistable)

        fold_points = []
        for i in range(1, len(bistable_flags)):
            if bistable_flags[i] != bistable_flags[i - 1]:
                fold_points.append({
                    "param_value": float((branch_x[i] + branch_x[i - 1]) / 2.0),
                    "param_name": sweep_param,
                    "type": "fold",
                    "transition": "to_bistable" if bistable_flags[i] else "to_monostable",
                })

        res = BifurcationResult(
            branch_x=np.array(branch_x),
            branch_A=np.array(branch_A),
            branch_B=np.array(branch_B),
            fold_points=fold_points,
            sweep_param=sweep_param,
            backend="scipy_newton_stability",
        )
        res.stable_flags = stable_flags
        res.bistable_flags = bistable_flags
        return res

    def scan_2d(
        self,
        param_x: str = "tx_A",
        param_y: str = "Kd",
        x_range: Tuple[float, float] = (0.2, 5.0),
        y_range: Tuple[float, float] = (0.2, 5.0),
        grid_size: int = 15,
        base_params: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Direct 2D bistability grid via Newton + eigenvalue stability."""
        from diffsim.model import coerce_params, solve_steady_state, is_stable, DEFAULT_PARAMS
        xs = np.linspace(x_range[0], x_range[1], grid_size)
        ys = np.linspace(y_range[0], y_range[1], grid_size)
        grid = np.zeros((grid_size, grid_size), dtype=bool)
        base = dict(DEFAULT_PARAMS)
        base.update(base_params or {})
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                cur = dict(base)
                cur[param_x] = float(x)
                cur[param_y] = float(y)
                p = coerce_params(cur)
                ss1 = solve_steady_state(p, np.array([1.0, 0.0, 10.0, 0.01]))
                ss2 = solve_steady_state(p, np.array([0.0, 1.0, 0.01, 10.0]))
                diff = float(abs(ss1[2] - ss2[2]) / (max(ss1[2], ss2[2]) + 1e-6))
                grid[i, j] = bool(is_stable(ss1, p) and is_stable(ss2, p) and diff > 0.2)

        return {
            "param_x": param_x,
            "param_y": param_y,
            "x_vals": xs.tolist(),
            "y_vals": ys.tolist(),
            "bistability_matrix": grid.tolist(),
            "pct_bistable": float(100.0 * grid.mean()),
        }


def compute_bifurcation_diagram(
    param_x: str = "tx_A",
    param_y: str = "Kd",
    x_range: Tuple[float, float] = (0.2, 5.0),
    y_range: Tuple[float, float] = (0.2, 5.0),
) -> BifurcationResult:
    """Convenience function for bifurcation analysis."""
    analyzer = BifurcationAnalyzer()
    res1d = analyzer.scan_1d(sweep_param=param_x, p_start=x_range[0], p_end=x_range[1])
    res2d = analyzer.scan_2d(param_x=param_x, param_y=param_y, x_range=x_range, y_range=y_range, grid_size=10)
    res1d.diagram_2d = res2d
    return res1d
