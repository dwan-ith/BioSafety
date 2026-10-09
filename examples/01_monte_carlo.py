"""01_monte_carlo.py — minimal Monte Carlo robustness run (10 variants).

Run from the repo root:  python examples/01_monte_carlo.py

Note: the first run in an environment with Julia installed warms up the
Julia project (one-time precompilation, several minutes); subsequent runs
are fast. The pure-Python fallback needs no Julia at all.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from main import run_monte_carlo, DEFAULT_PARAMS  # noqa: E402

if __name__ == "__main__":
    df = run_monte_carlo(
        n_variants=10,
        n_mutations=1,
        mutation_rates={"substitution_rate": 0.7,
                        "insertion_rate": 0.15,
                        "deletion_rate": 0.15},
        base_params=dict(DEFAULT_PARAMS),
        use_stochastic=False,
        stochastic_runs=10,
        seed=42,
        quiet=False,
    )
    print(df[["variant_id", "failure_label", "region"]].to_string(index=False))
