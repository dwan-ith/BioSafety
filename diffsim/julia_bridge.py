"""
Julia Bridge — Python ↔ Julia interop for differentiable-simulation components.

Uses `juliacall` (pip-installable) to launch a persistent Julia session,
bootstrap the project's Julia environment, and expose a clean call interface
that converts between Python/NumPy types and Julia Arrays automatically.

Environment bootstrap
---------------------
On first call the bridge:
1. Locates (or downloads via juliaup) a Julia 1.10+ binary.
2. `Pkg.activate` + `Pkg.instantiate` the `diffsim/julia/` project,
   installing all declared Julia dependencies.
3. Loads the helper `.jl` source files into the Julia session.

Usage
-----
>>> from diffsim.julia_bridge import JuliaBridge, julia_available
>>> if julia_available():
...     bridge = JuliaBridge()
...     result = bridge.call("toggle_two_start", tx_A=1.0, Kd=1.5, n=2.0)
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Directory containing this file
_SCIML_DIR = Path(__file__).parent
_JULIA_DIR = _SCIML_DIR / "julia"


# ─────────────────────────────────────────────────────────────────────────────
# Public helpers
# ─────────────────────────────────────────────────────────────────────────────

def julia_available() -> bool:
    """Return True if a Julia bridge can plausibly be built.

    True when ``juliacall`` is importable (it bootstraps Julia via juliaup on
    first use) or when a ``julia >= 1.10`` binary is on PATH.
    """
    try:
        import juliacall  # noqa: F401
        return True
    except ImportError:
        pass

    # Check bare julia binary
    try:
        result = subprocess.run(
            ["julia", "--version"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            ver_str = result.stdout.strip()
            # "julia version 1.10.x"
            parts = ver_str.split()
            if len(parts) >= 3:
                nums = parts[2].split(".")
                major, minor = int(nums[0]), int(nums[1])
                return (major, minor) >= (1, 10)
    except Exception:
        pass
    return False


def julia_version() -> Optional[str]:
    """Best-effort Julia version string (None when unavailable)."""
    try:
        result = subprocess.run(
            ["julia", "--version"], capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def ensure_julia_installed() -> bool:
    """
    Attempt to install Julia via juliaup if not found.
    Returns True if Julia is available after this call.
    """
    if julia_available():
        return True

    logger.info("Julia not found — attempting install via juliaup...")
    try:
        if sys.platform.startswith("win"):
            subprocess.run(
                ["winget", "install", "--id", "Julialang.Juliaup", "-e",
                 "--accept-source-agreements", "--accept-package-agreements"],
                check=True, timeout=300
            )
        else:
            # Official juliaup installer (Linux/macOS)
            subprocess.run(
                ["sh", "-c",
                 "curl -fsSL https://install.julialang.org | sh -s -- --yes"],
                check=True, timeout=300
            )
        return julia_available()
    except Exception as exc:
        logger.warning("Could not auto-install Julia: %s", exc)
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Main bridge class
# ─────────────────────────────────────────────────────────────────────────────

class JuliaBridge:
    """
    Persistent Python ↔ Julia session via juliacall.

    Parameters
    ----------
    julia_project : Path | None
        Path to Julia Project.toml directory.  Defaults to ``diffsim/julia/``.
    auto_install : bool
        If True and juliacall is missing, try ``pip install juliacall``.
    quiet : bool
        Suppress Julia startup / precompilation output.

    Raises
    ------
    RuntimeError
        If Julia or juliacall cannot be made available.
    """

    _instance: Optional["JuliaBridge"] = None

    def __new__(cls, *args, **kwargs):
        # Singleton — only one Julia process per Python session.
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialised = False
        return cls._instance

    def __init__(
        self,
        julia_project: Optional[Path] = None,
        auto_install: bool = True,
        quiet: bool = False,
    ):
        if self._initialised:
            return

        self._project = julia_project or _JULIA_DIR
        self._quiet = quiet
        self._jl = None

        self._setup(auto_install)
        self._initialised = True

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup(self, auto_install: bool) -> None:
        """Bootstrap juliacall and the Julia environment."""
        # 1. Ensure juliacall is importable
        try:
            import juliacall
        except ImportError:
            if auto_install:
                logger.info("juliacall not found — installing...")
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "juliacall"],
                    check=True
                )
                import juliacall  # noqa: F811
            else:
                raise RuntimeError(
                    "juliacall is not installed. Run: pip install juliacall"
                )

        import juliacall as jc  # noqa: F811

        # 2. Activate the Julia project and instantiate deps
        project_path = str(self._project).replace("\\", "/")
        jl_env = {
            "JULIA_PROJECT": project_path,
            **({"JULIA_QUIET": "1"} if self._quiet else {}),
        }
        for k, v in jl_env.items():
            os.environ[k] = v

        self._jl = jc.Main

        # Bootstrap the project
        self._jl.seval(f"""
        import Pkg
        Pkg.activate("{project_path}", io=devnull)
        try
            Pkg.instantiate(io=devnull)
        catch e
            @warn "Pkg.instantiate failed; proceeding with pre-installed environment" exception=e
        end
        """)

        logger.info("Julia project instantiated: %s", self._project)

        # 3. Load source files
        for jl_file in [
            "toggle_ode.jl",
            "ude_model.jl",
            "parameter_estimation.jl",
            "bifurcation_scan.jl",
        ]:
            src = self._project / jl_file
            if src.exists():
                self._jl.seval(f'include("{str(src).replace(chr(92), "/")}")')
                logger.debug("Loaded %s", jl_file)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def call(self, fn_name: str, **kwargs) -> Any:
        """
        Call a Julia function by name with keyword arguments.

        NumPy arrays are converted to Julia Arrays automatically.
        The function must return a JSON string that is decoded here.

        Parameters
        ----------
        fn_name : str
            Name of a Julia function loaded from the .jl source files.
        **kwargs
            Keyword arguments passed to the Julia function as a NamedTuple.

        Returns
        -------
        dict | list | float
            Decoded JSON result from Julia.
        """
        if self._jl is None:
            raise RuntimeError("JuliaBridge not initialised.")

        # Serialize kwargs → JSON so Julia receives a single string arg
        payload = _numpy_to_python(kwargs)
        json_in = json.dumps(payload)

        json_out = self._jl.seval(f'{fn_name}(raw"""{json_in}""")')
        return json.loads(str(json_out))

    def seval(self, code: str) -> Any:
        """Evaluate arbitrary Julia code string and return the result."""
        if self._jl is None:
            raise RuntimeError("JuliaBridge not initialised.")
        return self._jl.seval(code)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _numpy_to_python(obj: Any) -> Any:
    """Recursively convert numpy types to plain Python for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _numpy_to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_numpy_to_python(i) for i in obj]
    return obj
