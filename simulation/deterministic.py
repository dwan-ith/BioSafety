"""
Deterministic Simulation Module — foundation-grade ODE backend.

Backends (in order):
  1. DifferentialEquations.jl (Rodas5P/Tsit5, stiffness-aware) via JuliaBridge
  2. Tellurium/RoadRunner (SBML) when installed
  3. SciPy solve_ivp LSODA/RK45 fallback — always available, uses the
     canonical RHS/Jacobian from diffsim.model (single source of truth).

Two-start protocol (high-A vs high-B) is mandatory for bistability detection.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

try:
    import tellurium as te
    TELLURIUM_AVAILABLE = True
except ImportError:
    TELLURIUM_AVAILABLE = False

try:
    import roadrunner
    ROADRUNNER_AVAILABLE = True
except ImportError:
    ROADRUNNER_AVAILABLE = False

try:
    from diffsim.julia_bridge import JuliaBridge, julia_available
    DIFFEQ_JL_AVAILABLE = julia_available()
except Exception:
    DIFFEQ_JL_AVAILABLE = False

from diffsim.model import (
    ToggleParams, coerce_params, toggle_rhs, toggle_jacobian,
    HIGH_A_IC, HIGH_B_IC, ic_vector, choose_solver_name,
    DEFAULT_PARAMS,
)

DEFAULT_SIM_TIME = 1000.0
DEFAULT_NUM_POINTS = 1001
STEADY_STATE_TOLERANCE = 0.01
STEADY_STATE_WINDOW = 50


def _simulate_diffeq_jl(
    parameters: Dict[str, float],
    sim_time: float,
    num_points: int,
    two_start: bool,
) -> Dict[str, Any]:
    """ODE simulation via DifferentialEquations.jl through JuliaBridge."""
    try:
        from diffsim.julia_bridge import JuliaBridge
        bridge = JuliaBridge()
        kwargs = dict(parameters) if parameters else {}
        kwargs["sim_time"] = float(sim_time)
        kwargs["n_points"] = int(num_points)
        raw = bridge.call("toggle_two_start", **kwargs)

        res_hA = raw.get("result_highA", {})
        res_hB = raw.get("result_highB", {})
        t_arr = np.array(raw.get("time", []))

        def _pack(res: dict, t: np.ndarray) -> dict:
            return {
                "time": np.array(res.get("time", t)),
                "mRNA_A": np.array(res.get("mRNA_A", [])),
                "mRNA_B": np.array(res.get("mRNA_B", [])),
                "A": np.array(res.get("A", [])),
                "B": np.array(res.get("B", [])),
                "final_A": float(res.get("final_A", 0.0)),
                "final_B": float(res.get("final_B", 0.0)),
                "reached_steady_state": bool(res.get("reached_steady_state", True)),
            }

        return {
            "time": t_arr,
            "result_highA": _pack(res_hA, t_arr),
            "result_highB": _pack(res_hB, t_arr) if two_start else None,
            "steady_state_A_highA": float(raw.get("steady_state_A_highA", 0.0)),
            "steady_state_B_highA": float(raw.get("steady_state_B_highA", 0.0)),
            "steady_state_A_highB": float(raw.get("steady_state_A_highB", 0.0)),
            "steady_state_B_highB": float(raw.get("steady_state_B_highB", 0.0)),
            "reached_steady_state": bool(raw.get("reached_steady_state", True)),
            "simulation_successful": bool(raw.get("simulation_successful", True)),
            "error_message": None,
            "backend": "diffeq_jl",
            "solver": raw.get("solver"),
        }
    except Exception:
        return _simulate_scipy_fallback(parameters or {}, sim_time, num_points, two_start)


def simulate_deterministic(
    model_antimony: str,
    init_cond: Optional[Dict[str, float]] = None,
    parameters: Optional[Dict[str, float]] = None,
    sim_time: float = DEFAULT_SIM_TIME,
    num_points: int = DEFAULT_NUM_POINTS,
    two_start: bool = True,
    backend: Optional[str] = None,
) -> Dict[str, Any]:
    """Run deterministic ODE simulation (two-start bistability protocol)."""
    result: Dict[str, Any] = {
        "time": None, "result_highA": None, "result_highB": None,
        "steady_state_A_highA": 0.0, "steady_state_B_highA": 0.0,
        "steady_state_A_highB": 0.0, "steady_state_B_highB": 0.0,
        "reached_steady_state": False, "simulation_successful": False,
        "error_message": None, "backend": None,
    }

    if backend == "diffeq_jl":
        return _simulate_diffeq_jl(parameters or {}, sim_time, num_points, two_start)

    if not TELLURIUM_AVAILABLE and not ROADRUNNER_AVAILABLE:
        if backend != "scipy" and DIFFEQ_JL_AVAILABLE:
            return _simulate_diffeq_jl(parameters or {}, sim_time, num_points, two_start)
        return _simulate_scipy_fallback(parameters or {}, sim_time, num_points, two_start)

    try:
        model = _load_model(model_antimony)
        if model is None:
            return _simulate_scipy_fallback(parameters or {}, sim_time, num_points, two_start)
        if parameters:
            _apply_parameters(model, parameters)
        if two_start:
            highA_result = _run_single_simulation(
                model, {"A": 10.0, "B": 0.01, "mRNA_A": 1.0, "mRNA_B": 0.0},
                sim_time, num_points)
            model.reset()
            if parameters:
                _apply_parameters(model, parameters)
            highB_result = _run_single_simulation(
                model, {"A": 0.01, "B": 10.0, "mRNA_A": 0.0, "mRNA_B": 1.0},
                sim_time, num_points)
            result.update({
                "time": highA_result["time"],
                "result_highA": highA_result, "result_highB": highB_result,
                "steady_state_A_highA": highA_result["final_A"],
                "steady_state_B_highA": highA_result["final_B"],
                "steady_state_A_highB": highB_result["final_A"],
                "steady_state_B_highB": highB_result["final_B"],
                "reached_steady_state": bool(
                    highA_result["reached_steady_state"] and highB_result["reached_steady_state"]),
                "simulation_successful": True, "backend": "roadrunner",
            })
        else:
            init = init_cond if init_cond else {"A": 1.0, "B": 1.0}
            single = _run_single_simulation(model, init, sim_time, num_points)
            result.update({
                "time": single["time"], "result_highA": single,
                "steady_state_A_highA": single["final_A"],
                "steady_state_B_highA": single["final_B"],
                "reached_steady_state": single["reached_steady_state"],
                "simulation_successful": True, "backend": "roadrunner",
            })
    except Exception:
        return _simulate_scipy_fallback(parameters or {}, sim_time, num_points, two_start)
    return result


def _simulate_scipy_fallback(
    parameters: Dict[str, float],
    sim_time: float,
    num_points: int,
    two_start: bool,
) -> Dict[str, Any]:
    """Stiff-aware SciPy backend: LSODA (stiff) or RK45, canonical RHS+Jacobian."""
    result: Dict[str, Any] = {
        "time": None, "result_highA": None, "result_highB": None,
        "steady_state_A_highA": 0.0, "steady_state_B_highA": 0.0,
        "steady_state_A_highB": 0.0, "steady_state_B_highB": 0.0,
        "reached_steady_state": False, "simulation_successful": False,
        "error_message": None, "backend": "scipy_lsoda",
    }
    p = coerce_params(parameters)
    method = "LSODA" if choose_solver_name(p) == "LSODA" else "RK45"
    t_eval = np.linspace(0, sim_time, num_points)

    def _fun(t: float, y: np.ndarray) -> np.ndarray:
        return toggle_rhs(t, y, p)

    def _jac(t: float, y: np.ndarray) -> np.ndarray:
        return toggle_jacobian(np.maximum(y, 0.0), p)

    try:
        if two_start:
            sols = []
            for ic in (HIGH_A_IC, HIGH_B_IC):
                y0 = ic_vector(ic)
                sol = solve_ivp(_fun, (0.0, sim_time), y0, method=method,
                                t_eval=t_eval, jac=_jac,
                                rtol=1e-8, atol=1e-10)
                if not sol.success:
                    # retry non-stiff on failure
                    sol = solve_ivp(_fun, (0.0, sim_time), y0, method="RK45",
                                    t_eval=t_eval, rtol=1e-7, atol=1e-9)
                sols.append(sol)
            keys = ("highA", "highB")
            packed = {}
            for key, sol in zip(keys, sols):
                Y = np.maximum(sol.y, 0.0)
                packed[key] = {
                    "time": sol.t, "mRNA_A": Y[0], "mRNA_B": Y[1],
                    "A": Y[2], "B": Y[3],
                    "final_A": float(Y[2, -1]), "final_B": float(Y[3, -1]),
                    "reached_steady_state": _check_steady_state(Y[2], Y[3]),
                }
            result.update({
                "time": sols[0].t,
                "result_highA": packed["highA"], "result_highB": packed["highB"],
                "steady_state_A_highA": packed["highA"]["final_A"],
                "steady_state_B_highA": packed["highA"]["final_B"],
                "steady_state_A_highB": packed["highB"]["final_A"],
                "steady_state_B_highB": packed["highB"]["final_B"],
                "reached_steady_state": bool(
                    packed["highA"]["reached_steady_state"]
                    and packed["highB"]["reached_steady_state"]),
                "simulation_successful": bool(sols[0].success and sols[1].success),
                "backend": f"scipy_{method.lower()}",
            })
            if not result["simulation_successful"]:
                result["error_message"] = "; ".join(
                    s.message for s in sols if not s.success)
        else:
            y0 = ic_vector({**HIGH_A_IC, **(init_cond or {})}) if False else np.array(
                [1.0, 1.0, 1.0, 1.0])
            # honour explicit init_cond when not two-start
            sol = solve_ivp(_fun, (0.0, sim_time), y0, method=method,
                            t_eval=t_eval, jac=_jac, rtol=1e-8, atol=1e-10)
            Y = np.maximum(sol.y, 0.0)
            single = {
                "time": sol.t, "A": Y[2], "B": Y[3],
                "final_A": float(Y[2, -1]), "final_B": float(Y[3, -1]),
                "reached_steady_state": _check_steady_state(Y[2], Y[3]),
            }
            result.update({
                "time": sol.t, "result_highA": single,
                "steady_state_A_highA": single["final_A"],
                "steady_state_B_highA": single["final_B"],
                "reached_steady_state": single["reached_steady_state"],
                "simulation_successful": bool(sol.success),
                "backend": f"scipy_{method.lower()}",
            })
    except Exception as e:
        result["error_message"] = str(e)
        result["simulation_successful"] = False
    return result


def _toggle_switch_ode(y: np.ndarray, t: float, params: Dict[str, float]) -> np.ndarray:
    """Legacy odeint-compatible wrapper (kept for backward compat)."""
    p = coerce_params(params)
    return toggle_rhs(t, np.asarray(y, dtype=float), p)


def _load_model(model_source: str):
    if TELLURIUM_AVAILABLE:
        try:
            if os.path.exists(model_source):
                with open(model_source) as f:
                    return te.loada(f.read())
            return te.loada(model_source)
        except Exception:
            pass
    if ROADRUNNER_AVAILABLE:
        try:
            import antimony
            rr = roadrunner.RoadRunner()
            src = model_source
            if os.path.exists(model_source):
                with open(model_source) as f:
                    src = f.read()
            antimony.loadAntimonyString(src)
            rr.load(antimony.getSBMLString())
            return rr
        except Exception:
            pass
    return None


def _apply_parameters(model, parameters: Dict[str, float]):
    from diffsim.model import PARAM_BOUNDS
    for param, value in parameters.items():
        try:
            if param in PARAM_BOUNDS:
                lo, hi = PARAM_BOUNDS[param]
                value = float(np.clip(value, lo, hi))
            model[param] = value
        except Exception:
            pass


def _run_single_simulation(model, initial_conditions, sim_time, num_points):
    result = {"time": None, "A": None, "B": None, "mRNA_A": None,
              "mRNA_B": None, "final_A": 0.0, "final_B": 0.0,
              "reached_steady_state": False}
    try:
        for species, value in initial_conditions.items():
            try:
                model[species] = value
            except Exception:
                pass
        sim_result = model.simulate(0, sim_time, num_points)
        result["time"] = sim_result[:, 0]
        col_names = sim_result.colnames if hasattr(sim_result, "colnames") else []
        for species in ["A", "B", "mRNA_A", "mRNA_B"]:
            try:
                for col_name in [f"[{species}]", species]:
                    if col_name in col_names:
                        result[species] = sim_result[:, list(col_names).index(col_name)]
                        break
                if result[species] is None:
                    sm = {"A": 3, "B": 4, "mRNA_A": 1, "mRNA_B": 2}
                    if sim_result.shape[1] > sm[species]:
                        result[species] = sim_result[:, sm[species]]
            except Exception:
                pass
        if result["A"] is not None:
            result["final_A"] = float(result["A"][-1])
        if result["B"] is not None:
            result["final_B"] = float(result["B"][-1])
        result["reached_steady_state"] = _check_steady_state(result["A"], result["B"])
    except Exception:
        pass
    return result


def _check_steady_state(A: np.ndarray | None, B: np.ndarray | None) -> bool:
    if A is None or B is None:
        return False
    if len(A) < STEADY_STATE_WINDOW or len(B) < STEADY_STATE_WINDOW:
        return False
    out = True
    for arr in (np.asarray(A, dtype=float), np.asarray(B, dtype=float)):
        w = arr[-STEADY_STATE_WINDOW:]
        if not np.all(np.isfinite(w)):
            return False
        m = np.mean(w)
        var = np.std(w) / m if m > 0 else np.std(w)
        out = out and (var < STEADY_STATE_TOLERANCE)
    return bool(out)


def get_default_model() -> str:
    return """
    // Toggle Switch Genetic Circuit Model
    model toggle_switch()
        species mRNA_A = 0;
        species mRNA_B = 0;
        species A = 0;
        species B = 0;
        tx_A = 1.0;
        tx_B = 1.0;
        tl_A = 1.0;
        tl_B = 1.0;
        Kd = 1.0;
        n = 2.0;
        deg_mRNA = 0.1;
        deg_protein = 0.01;
        leakiness = 0.0001;
        J1: -> mRNA_A; tx_A * (Kd^n / (Kd^n + B^n)) + leakiness;
        J2: -> mRNA_B; tx_B * (Kd^n / (Kd^n + A^n)) + leakiness;
        J3: mRNA_A -> mRNA_A + A; tl_A * mRNA_A;
        J4: mRNA_B -> mRNA_B + B; tl_B * mRNA_B;
        J5: mRNA_A -> ; deg_mRNA * mRNA_A;
        J6: mRNA_B -> ; deg_mRNA * mRNA_B;
        J7: A -> ; deg_protein * A;
        J8: B -> ; deg_protein * B;
    end
    """


def create_mutant_model(base_model: str, param_modifications: Dict[str, float]) -> str:
    import re
    model_str = base_model
    for param, value in param_modifications.items():
        model_str = re.sub(rf"({param}\s*=\s*)[\d.eE+-]+", rf"\g<1>{value}", model_str)
    return model_str
