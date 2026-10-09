"""Backward-compatibility alias: ``sciml.bifurcation`` -> ``diffsim.bifurcation``.

Deprecated since 0.3.0; import from ``diffsim`` instead. This alias
will be removed in 0.4.0.
"""
import sys as _sys
from diffsim import bifurcation as _mod
_sys.modules[__name__] = _mod
