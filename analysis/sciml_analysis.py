"""Backward-compatibility alias: ``analysis.sciml_analysis`` -> ``analysis.ml_analysis``.

Deprecated since 0.3.0; import from ``analysis.ml_analysis`` instead.
This alias will be removed in 0.4.0.
"""
import sys as _sys
from analysis import ml_analysis as _mod

_sys.modules[__name__] = _mod
