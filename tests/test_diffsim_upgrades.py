"""Tests for foundation-grade upgrades: canonical model, SBML, sensitivity, ensemble."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestCanonicalModel(unittest.TestCase):
    def test_rhs_jacobian_consistency(self):
        from diffsim.model import toggle_rhs, toggle_jacobian, coerce_params
        p = coerce_params({"tx_A": 1.5, "Kd": 1.2, "n": 2.2})
        y = np.array([1.0, 0.5, 8.0, 0.4])
        f0 = toggle_rhs(0.0, y, p)
        J = toggle_jacobian(y, p)
        eps = 1e-6
        Jfd = np.zeros((4, 4))
        for j in range(4):
            yp = y.copy()
            yp[j] += eps
            Jfd[:, j] = (toggle_rhs(0.0, yp, p) - f0) / eps
        np.testing.assert_allclose(J, Jfd, rtol=1e-3, atol=1e-4)

    def test_steady_state_and_stability(self):
        from diffsim.model import coerce_params, solve_steady_state, is_stable
        p = coerce_params({})
        ss = solve_steady_state(p, np.array([1.0, 0.0, 10.0, 0.01]))
        self.assertTrue(np.all(np.isfinite(ss)))
        # residual small
        from diffsim.model import steady_state_residual
        self.assertLess(float(np.linalg.norm(steady_state_residual(ss, p))), 1e-6)

    def test_toggle_params_validation(self):
        from diffsim.model import ToggleParams
        with self.assertRaises(ValueError):
            ToggleParams(tx_A=-1.0)


class TestSBML(unittest.TestCase):
    def test_sbml_exports_valid_xml(self):
        import xml.etree.ElementTree as ET
        from diffsim.sbml import toggle_to_sbml
        doc = toggle_to_sbml({"tx_A": 1.5})
        root = ET.fromstring(doc.split("?>", 1)[-1])
        self.assertIn("sbml", root.tag)


class TestSensitivity(unittest.TestCase):
    def test_prcc_ranking(self):
        from diffsim.sensitivity import sensitivity_scan
        res = sensitivity_scan(lambda d: float(d["tx_A"]) - float(d["Kd"]),
                               n=64, seed=1)
        self.assertIn("ranked", res)
        self.assertEqual(len(res["ranked"]), 6)


class TestEnsemble(unittest.TestCase):
    def test_run_ensemble_ordered(self):
        from diffsim.ensemble import run_ensemble
        df = run_ensemble(lambda i: {"i": i, "x": i * 2}, n=8, n_jobs=2)
        self.assertEqual(df["i"].tolist(), list(range(8)))
        self.assertEqual(df["x"].tolist(), [i * 2 for i in range(8)])


class TestBackends(unittest.TestCase):
    def test_scipy_lsoda_two_start(self):
        from simulation.deterministic import simulate_deterministic
        sim = simulate_deterministic("", parameters={"tx_A": 1.0},
                                     sim_time=200.0, num_points=101,
                                     backend="scipy")
        self.assertTrue(sim["simulation_successful"])
        self.assertIn("scipy", sim["backend"])

    def test_cle_fallback_is_dynamical(self):
        from simulation.stochastic import _simulate_cle_euler_maruyama
        r1 = _simulate_cle_euler_maruyama(n_runs=4, sim_time=50.0,
                                          num_points=26, seed=0)
        r2 = _simulate_cle_euler_maruyama(
            parameters={"tx_A": 8.0}, n_runs=4, sim_time=50.0,
            num_points=26, seed=0)
        self.assertTrue(r1["simulation_successful"])
        # different parameters must shift the ensemble mean (not hardcoded)
        self.assertNotAlmostEqual(float(np.mean(r1["mean_A"])),
                                  float(np.mean(r2["mean_A"])), places=1)


if __name__ == "__main__":
    unittest.main()
