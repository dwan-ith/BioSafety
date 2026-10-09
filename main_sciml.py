#!/usr/bin/env python3
"""Backward-compatibility alias: ``main_sciml.py`` -> ``toggle_ml.py``.

Deprecated since 0.3.0; use ``toggle_ml.py`` instead.
This alias will be removed in 0.4.0.
"""

import sys
import warnings
from pathlib import Path

warnings.warn(
    'main_sciml.py was renamed to toggle_ml.py; use "python toggle_ml.py" instead.',
    DeprecationWarning,
    stacklevel=2,
)

sys.path.insert(0, str(Path(__file__).parent))

from toggle_ml import main

if __name__ == "__main__":
    main()
