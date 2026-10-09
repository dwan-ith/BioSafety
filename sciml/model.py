"""Backward-compatibility alias: ``sciml.model`` -> ``diffsim.model``.

Deprecated since 0.3.0; import from ``diffsim`` instead. This alias
will be removed in 0.4.0.
"""
import sys as _sys
from diffsim import model as _mod
_sys.modules[__name__] = _mod
