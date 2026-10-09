"""Backward-compatibility shims: deprecated `sciml` / `main_sciml` aliases keep working."""

import sys
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestCompatShims(unittest.TestCase):
    def test_sciml_package_alias(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            import sciml
            from sciml import model as sciml_model
            import diffsim
            from diffsim import model as diffsim_model
        self.assertIs(sciml_model, diffsim_model)
        self.assertIs(sciml, diffsim)

    def test_sciml_submodule_aliases(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            import sciml.bifurcation
            import sciml.ude_trainer
            import sciml.parameter_estimator
            import sciml.julia_bridge
            import sciml.sensitivity
            import sciml.ensemble
            import sciml.sbml
            import diffsim.bifurcation
        self.assertIs(sciml.bifurcation, diffsim.bifurcation)
        self.assertTrue(hasattr(sciml.ude_trainer, "UDETrainer"))

    def test_analysis_alias(self):
        from analysis import ml_analysis, sciml_analysis
        self.assertIs(sciml_analysis, ml_analysis)
        self.assertIs(sciml_analysis.run_sciml_pipeline,
                      ml_analysis.run_ml_pipeline)
        self.assertIs(sciml_analysis.SciMLAnalysisReport,
                      ml_analysis.MLAnalysisReport)

    def test_old_cli_delegates(self):
        import ast
        src = (Path(__file__).parent.parent / "main_sciml.py").read_text()
        tree = ast.parse(src)
        self.assertTrue(any(
            isinstance(n, ast.ImportFrom) and n.module == "toggle_ml"
            for n in ast.walk(tree)
        ))


if __name__ == "__main__":
    unittest.main()
