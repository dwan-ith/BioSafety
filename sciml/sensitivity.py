"""Backward-compatibility alias: ``sciml.sensitivity`` -> ``diffsim.sensitivity``.

Deprecated since 0.3.0; import from ``diffsim`` instead. This alias
will be removed in 0.4.0.
"""
import sys as _sys
from diffsim import sensitivity as _mod
_sys.modules[__name__] = _mod
