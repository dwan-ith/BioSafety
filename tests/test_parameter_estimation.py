"""
Tests for Parameter Estimation (Inverse Problem) Module.
"""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from diffsim.parameter_estimator import ParameterEstimator, estimate_parameters, EstimationResult
from simulation.deterministic import simulate_deterministic


class TestParameterEstimation(unittest.TestCase):
    """Test suite for recovering toggle switch kinetic parameters."""

    def setUp(self):
        # Generate clean synthetic trajectory with known parameters
        # Force scipy so setUp doesn't trigger JuliaBridge init / Pkg.instantiate.
        known_params = {"tx_A": 1.2, "tx_B": 1.0, "Kd": 1.1, "n": 2.1}
        sim = simulate_deterministic(
            "", parameters=known_params, sim_time=100.0, num_points=31,
            backend="scipy",
        )
        self.observed = {
            "time": sim["time"].tolist(),
            "A": sim["result_highA"]["A"].tolist(),
            "B": sim["result_highA"]["B"].tolist(),
        }


    def test_estimate_parameters(self):
        """Test parameter estimation solver."""
        estimator = ParameterEstimator(prefer_julia=False)
        result = estimator.estimate(self.observed, n_starts=2, seed=42)

        self.assertIsInstance(result, EstimationResult)
        self.assertIn("tx_A", result.params_mean)
        self.assertIn("Kd", result.params_mean)
        self.assertIn("n", result.params_mean)
        # Bounded values check
        self.assertGreater(result.params_mean["tx_A"], 0.0)
        self.assertGreater(result.params_mean["n"], 0.5)
        self.assertLessEqual(result.params_mean["n"], 6.0)

    def test_summary_format(self):
        """Check summary dictionary."""
        estimator = ParameterEstimator(prefer_julia=False)
        result = estimator.estimate(self.observed, n_starts=1, seed=42)
        summary = result.summary()
        self.assertIn("params_mean", summary)
        self.assertIn("convergence_rate", summary)


if __name__ == "__main__":
    unittest.main()
