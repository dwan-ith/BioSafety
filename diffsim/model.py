"""
model.py — Canonical model definition for the genetic toggle switch.

This module is the single source of truth for the toggle-switch ODEs, shared by:
  * simulation/deterministic.py (solve_ivp LSODA backend)
  * simulation/stochastic.py (Chemical Langevin Euler–Maruyama)
  * diffsim/parameter_estimator.py, bifurcation.py, ude_trainer.py
  * diffsim/julia/*.jl (mirrored equations — see src/GeneticToggle.jl)

Equations (Gardner–Cantor–Collins toggle):
    dmA/dt = tx_A * Kd^n/(Kd^n + B^n) + leak - deg_mRNA * mA
    dmB/dt = tx_B * Kd^n/(Kd^n + A^n) + leak - deg_mRNA * mB
    dA/dt  = tl_A * mA - deg_protein * A
    dB/dt  = tl_B * mB - deg_protein * B

State order is always [mRNA_A, mRNA_B, A, B].
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

STATE_NAMES = ["mRNA_A", "mRNA_B", "A", "B"]
PARAM_NAMES = ["tx_A", "tx_B", "tl_A", "tl_B", "Kd", "n",
               "deg_mRNA", "deg_protein", "leakiness"]

#: Biologically plausible bounds (also used for logit transforms / CLI validation).
PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "tx_A": (1e-4, 1e2),
    "tx_B": (1e-4, 1e2),
    "tl_A": (1e-4, 1e2),
    "tl_B": (1e-4, 1e2),
    "Kd": (1e-3, 1e3),
    "n": (1.0, 6.0),
    "deg_mRNA": (1e-3, 1.0),
    "deg_protein": (1e-4, 0.5),
    "leakiness": (0.0, 1.0),
}

DEFAULT_PARAMS: Dict[str, float] = {
    "tx_A": 1.0, "tx_B": 1.0, "tl_A": 1.0, "tl_B": 1.0,
    "Kd": 1.0, "n": 2.0,
    "deg_mRNA": 0.1, "deg_protein": 0.01, "leakiness": 1e-4,
}

HIGH_A_IC = {"mRNA_A": 1.0, "mRNA_B": 0.0, "A": 10.0, "B": 0.01}
HIGH_B_IC = {"mRNA_A": 0.0, "mRNA_B": 1.0, "A": 0.01, "B": 10.0}


@dataclass(frozen=True)
class ToggleParams:
    """Immutable, validated toggle-switch parameter set."""

    tx_A: float = 1.0
    tx_B: float = 1.0
    tl_A: float = 1.0
    tl_B: float = 1.0
    Kd: float = 1.0
    n: float = 2.0
    deg_mRNA: float = 0.1
    deg_protein: float = 0.01
    leakiness: float = 1e-4

    def __post_init__(self) -> None:
        for k, (lo, hi) in PARAM_BOUNDS.items():
            v = getattr(self, k)
            if not np.isfinite(v) or not (lo <= v <= hi):
                raise ValueError(f"ToggleParams.{k}={v!r} outside [{lo}, {hi}]")

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    def to_vector(self) -> np.ndarray:
        return np.array([getattr(self, k) for k in PARAM_NAMES], dtype=float)

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "ToggleParams":
        merged = dict(DEFAULT_PARAMS)
        merged.update({k: float(v) for k, v in d.items() if k in PARAM_NAMES})
        return cls(**{k: merged[k] for k in PARAM_NAMES})

    def clamp(self) -> "ToggleParams":
        vals = {}
        for k in PARAM_NAMES:
            lo, hi = PARAM_BOUNDS[k]
            vals[k] = float(np.clip(getattr(self, k), lo, hi))
        return ToggleParams(**vals)


def coerce_params(params: Optional[Dict[str, float]] = None) -> ToggleParams:
    """Merge user dict over defaults with clamping (never raises on range)."""
    merged = dict(DEFAULT_PARAMS)
    for k, v in (params or {}).items():
        if k in PARAM_NAMES:
            lo, hi = PARAM_BOUNDS[k]
            merged[k] = float(np.clip(float(v), lo, hi))
    return ToggleParams(**merged)


def validate_params_strict(params: Dict[str, float]) -> ToggleParams:
    """Like coerce but raises outside bounds (for CLI reference checks)."""
    merged = dict(DEFAULT_PARAMS)
    merged.update({k: float(v) for k, v in params.items() if k in PARAM_NAMES})
    return ToggleParams(**{k: merged[k] for k in PARAM_NAMES})


# ---------------------------------------------------------------------------
# RHS / Jacobian / steady states
# ---------------------------------------------------------------------------

def hill_repression(x: np.ndarray | float, Kd: float, n: float) -> np.ndarray | float:
    Kd_n = Kd ** n
    return Kd_n / (Kd_n + np.power(np.maximum(x, 0.0), n) + 1e-12)


def toggle_rhs(
    t: float,
    y: np.ndarray,
    p: ToggleParams | Dict[str, float],
) -> np.ndarray:
    """dy/dt for state vector [mA, mB, A, B]. Signature matches solve_ivp."""
    if isinstance(p, dict):
        p = coerce_params(p)
    mA, mB, A, B = (max(0.0, float(v)) for v in y)
    hB = hill_repression(B, p.Kd, p.n)
    hA = hill_repression(A, p.Kd, p.n)
    return np.array([
        p.tx_A * hB + p.leakiness - p.deg_mRNA * mA,
        p.tx_B * hA + p.leakiness - p.deg_mRNA * mB,
        p.tl_A * mA - p.deg_protein * A,
        p.tl_B * mB - p.deg_protein * B,
    ], dtype=float)


def toggle_jacobian(
    y: np.ndarray,
    p: ToggleParams | Dict[str, float],
) -> np.ndarray:
    """Analytic 4x4 Jacobian dF/dy (for stability analysis, no finite diff)."""
    if isinstance(p, dict):
        p = coerce_params(p)
    mA, mB, A, B = (max(0.0, float(v)) for v in y)
    Kd_n = p.Kd ** p.n
    # d/dB [tx_A Kd^n/(Kd^n+B^n)] = -tx_A Kd^n n B^{n-1}/(Kd^n+B^n)^2
    dB = Kd_n + B ** p.n + 1e-12
    dA = Kd_n + A ** p.n + 1e-12
    dhB_dB = -Kd_n * p.n * (B ** (p.n - 1) if B > 0 else 0.0) / dB**2
    dhA_dA = -Kd_n * p.n * (A ** (p.n - 1) if A > 0 else 0.0) / dA**2
    J = np.zeros((4, 4))
    J[0, 3] = p.tx_A * dhB_dB
    J[0, 0] = -p.deg_mRNA
    J[1, 2] = p.tx_B * dhA_dA
    J[1, 1] = -p.deg_mRNA
    J[2, 0] = p.tl_A
    J[2, 2] = -p.deg_protein
    J[3, 1] = p.tl_B
    J[3, 3] = -p.deg_protein
    return J


def steady_state_residual(
    u: np.ndarray,
    p: ToggleParams | Dict[str, float],
) -> np.ndarray:
    return toggle_rhs(0.0, np.maximum(u, 0.0), p)


def solve_steady_state(
    p: ToggleParams | Dict[str, float],
    guess: np.ndarray,
    tol: float = 1e-10,
) -> np.ndarray:
    """Newton solve F(u)=0 with analytic Jacobian + backtracking."""
    from numpy.linalg import solve as _solve
    if isinstance(p, dict):
        p = coerce_params(p)
    u = np.maximum(np.asarray(guess, dtype=float), 0.0).copy()
    for _ in range(100):
        F = steady_state_residual(u, p)
        if float(np.linalg.norm(F)) < tol:
            break
        J = toggle_jacobian(u, p)
        try:
            du = _solve(J, -F)
        except np.linalg.LinAlgError:
            du = -F * 0.1
        # backtracking line search
        step = 1.0
        for _ in range(12):
            u_new = np.maximum(u + step * du, 0.0)
            if float(np.linalg.norm(steady_state_residual(u_new, p))) < float(np.linalg.norm(F)):
                u = u_new
                break
            step *= 0.5
        else:
            u = np.maximum(u + du, 0.0)
    return u


def is_stable(u: np.ndarray, p: ToggleParams | Dict[str, float]) -> bool:
    """Asymptotically stable iff all Jacobian eigenvalues have Re < 0."""
    J = toggle_jacobian(u, p)
    eigs = np.linalg.eigvals(J)
    return bool(np.all(np.real(eigs) < 0.0))


def stiffness_ratio(p: ToggleParams | Dict[str, float]) -> float:
    """Timescale separation heuristic used for solver selection."""
    if isinstance(p, dict):
        p = coerce_params(p)
    fast = max(p.tx_A, p.tx_B, p.tl_A, p.tl_B, p.deg_mRNA)
    slow = min(p.deg_mRNA, p.deg_protein)
    return float(fast / (slow + 1e-12))


def choose_solver_name(p: ToggleParams | Dict[str, float]) -> str:
    """Mirror of Julia choose_solver: LSODA/Rodas5P when stiff."""
    return "LSODA" if stiffness_ratio(p) > 50 else "RK45"


def ic_vector(ic: Dict[str, float]) -> np.ndarray:
    return np.array([ic["mRNA_A"], ic["mRNA_B"], ic["A"], ic["B"]], dtype=float)
