"""
Tests for Bifurcation Analysis and Continuation Module.
"""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from diffsim.bifurcation import BifurcationAnalyzer, compute_bifurcation_diagram, BifurcationResult


class TestBifurcation(unittest.TestCase):
    """Test suite for continuation and fold bifurcation detection."""

    def test_scan_1d(self):
        """Test 1D parameter sweep."""
        analyzer = BifurcationAnalyzer(prefer_julia=False)
        result = analyzer.scan_1d(sweep_param="tx_A", p_start=0.5, p_end=3.0, n_steps=8)

        self.assertIsInstance(result, BifurcationResult)
        self.assertEqual(len(result.branch_x), 8)
        self.assertEqual(len(result.branch_A), 8)
        self.assertEqual(len(result.branch_B), 8)
        self.assertEqual(result.sweep_param, "tx_A")

    def test_scan_2d(self):
        """Test 2D bistability grid calculation."""
        analyzer = BifurcationAnalyzer(prefer_julia=False)
        grid_data = analyzer.scan_2d(
            param_x="tx_A",
            param_y="Kd",
            x_range=(0.5, 2.0),
            y_range=(0.5, 2.0),
            grid_size=4,
        )
        self.assertIn("bistability_matrix", grid_data)
        matrix = np.array(grid_data["bistability_matrix"])
        self.assertEqual(matrix.shape, (4, 4))


if __name__ == "__main__":
    unittest.main()
