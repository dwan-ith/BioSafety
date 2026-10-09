"""Backward-compatibility alias: ``sciml`` -> ``diffsim``.

Deprecated since 0.3.0; import from ``diffsim`` instead. This alias
will be removed in 0.4.0.
"""
import sys as _sys
import warnings as _warnings
import diffsim as _mod
_warnings.warn(
    "The \"sciml\" package was renamed to \"diffsim\"; "
    "import from \"diffsim\" instead.",
    DeprecationWarning,
    stacklevel=2,
)
_sys.modules[__name__] = _mod
