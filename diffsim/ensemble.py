"""
ensemble.py — Ensemble-style parallel Monte Carlo runner (mirrors the
EnsembleProblem pattern: one parameter set per trajectory, shared solver).

Wraps the mutation→parameter→simulate→classify pipeline with
thread-parallel execution, per-variant seeding (reproducibility), and
progress reporting. Mirrors DifferentialEquations.jl EnsembleProblem semantics
in pure Python so results are identical with n_jobs=1.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional
import numpy as np
import pandas as pd


def run_ensemble(
    variant_fn: Callable[[int], Dict[str, Any]],
    n: int,
    n_jobs: int = 1,
    progress_every: int = 0,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> pd.DataFrame:
    """Run ``variant_fn(i) -> row-dict`` for i in range(n), preserving order."""
    if n <= 0:
        raise ValueError("n must be positive")
    rows: List[Dict[str, Any]] = [{}] * n
    if n_jobs is None or n_jobs <= 1:
        out = []
        for i in range(n):
            out.append(variant_fn(i))
            if progress_every and (i + 1) % progress_every == 0 and progress_cb:
                progress_cb(i + 1, n)
        rows = out
    else:
        with ThreadPoolExecutor(max_workers=n_jobs) as ex:
            futures = [ex.submit(variant_fn, i) for i in range(n)]
            out = []
            for i, f in enumerate(futures):
                out.append(f.result())
                if progress_every and (i + 1) % progress_every == 0 and progress_cb:
                    progress_cb(i + 1, n)
            rows = out
    return pd.DataFrame(rows)


def derive_variant_seed(base_seed: Optional[int], variant: int, stride: int = 10_000) -> Optional[int]:
    """Deterministic per-variant seed (None stays None)."""
    if base_seed is None:
        return None
    return int(base_seed + variant * stride) % (2**31 - 1)
