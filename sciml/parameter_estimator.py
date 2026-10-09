"""Backward-compatibility alias: ``sciml.parameter_estimator`` -> ``diffsim.parameter_estimator``.

Deprecated since 0.3.0; import from ``diffsim`` instead. This alias
will be removed in 0.4.0.
"""
import sys as _sys
from diffsim import parameter_estimator as _mod
_sys.modules[__name__] = _mod
