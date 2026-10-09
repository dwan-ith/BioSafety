"""02_bifurcation.py — 1D continuation scan along tx_A (pure-Python backend).

Run from the repo root:  python examples/02_bifurcation.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from diffsim.bifurcation import BifurcationAnalyzer  # noqa: E402

if __name__ == "__main__":
    analyzer = BifurcationAnalyzer(prefer_julia=False)
    res = analyzer.scan_1d(sweep_param="tx_A", p_start=0.2, p_end=5.0, n_steps=25)
    print("backend:", res.backend)
    print("fold points:")
    for f in res.fold_points:
        print("  tx_A = %.3f (%s)" % (f["param_value"], f.get("transition", "?")))
    print("summary:", res.summary())
