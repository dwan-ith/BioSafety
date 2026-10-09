"""benchmark.py — rough timing of the deterministic backends (not for CI gating).

Run from the repo root:  python benchmarks/benchmark.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from simulation.deterministic import simulate_deterministic  # noqa: E402

PARAMS = {"tx_A": 1.0, "tx_B": 1.0, "Kd": 1.0, "n": 2.0}


def time_backend(backend, repeats=3):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        sim = simulate_deterministic(
            "", parameters=PARAMS, sim_time=500.0, num_points=251,
            backend=backend,
        )
        dt = time.perf_counter() - t0
        assert sim["simulation_successful"], backend
        best = min(best, dt)
    return best


if __name__ == "__main__":
    print("scipy LSODA/RK45 : %.3fs" % time_backend("scipy"))
    try:
        print("julia bridge   : %.3fs" % time_backend("diffeq_jl", repeats=1))
    except Exception as e:
        print("julia bridge   : unavailable (%s)" % e)
