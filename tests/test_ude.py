"""
Tests for Universal Differential Equation (UDE) Module.
"""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from diffsim.ude_trainer import UDETrainer, train_ude, predict_ude, UDEResult


class TestUDE(unittest.TestCase):
    """Test suite for UDE training and inference."""

    def setUp(self):
        # Generate synthetic time-course data
        t = np.linspace(0, 50, 25)
        A = 10.0 / (1.0 + np.exp(-0.1 * t))
        B = 10.0 - A
        self.trajectory = {
            "time": t.tolist(),
            "A": A.tolist(),
            "B": B.tolist(),
            "mRNA_A0": 1.0,
            "mRNA_B0": 0.0,
        }

    def test_train_ude_fallback(self):
        """Test UDE training in fallback/surrogate mode."""
        trainer = UDETrainer(hidden_units=8, prefer_julia=False)
        result = trainer.train([self.trajectory], n_epochs_adam=20, n_epochs_bfgs=10)

        self.assertIsInstance(result, UDEResult)
        self.assertGreater(len(result.loss_history), 0)
        self.assertLessEqual(result.final_loss, result.loss_history[0])
        self.assertEqual(result.phi_A_grid.shape, (40, 40))
        self.assertEqual(result.phi_B_grid.shape, (40, 40))

    def test_predict_ude(self):
        """Test predicting learned repression surfaces."""
        trainer = UDETrainer(prefer_julia=False)
        result = trainer.train([self.trajectory], n_epochs_adam=15)

        preds = predict_ude(result, [1.0, 5.0], [5.0, 1.0])
        self.assertIn("phi_A", preds)
        self.assertIn("phi_B", preds)
        self.assertEqual(len(preds["phi_A"]), 2)
        # Repression fraction should be bounded in (0, 1)
        self.assertTrue(np.all(preds["phi_A"] >= 0.0))
        self.assertTrue(np.all(preds["phi_A"] <= 1.0))


if __name__ == "__main__":
    unittest.main()
