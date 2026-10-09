"""Backward-compatibility alias: ``sciml.julia_bridge`` -> ``diffsim.julia_bridge``.

Deprecated since 0.3.0; import from ``diffsim`` instead. This alias
will be removed in 0.4.0.
"""
import sys as _sys
from diffsim import julia_bridge as _mod
_sys.modules[__name__] = _mod
