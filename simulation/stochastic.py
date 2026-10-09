"""
Stochastic Simulation Module

Provides Gillespie algorithm (SSA) simulation for the toggle switch circuit.
This captures inherent stochasticity in gene expression that can affect
circuit behavior, especially near bifurcation points.

Public API:
    simulate_gillespie(model_sbml, n_runs) -> dict
"""

import numpy as np
from typing import Dict, List, Optional, Any
import os

# Try to import simulation backends
"""
Stochastic Simulation Module

Provides Gillespie algorithm (SSA) simulation for the toggle switch circuit.
This captures inherent stochasticity in gene expression that can affect
circuit behavior, especially near bifurcation points.

Public API:
    simulate_gillespie(model_sbml, n_runs) -> dict
"""

import numpy as np
from typing import Dict, List, Optional, Any
import os

# Try to import simulation backends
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

# Try to import Julia Chemical Langevin SDE backend
try:
    from diffsim.julia_bridge import JuliaBridge, julia_available
    SDE_JL_AVAILABLE = julia_available()
except Exception:
    SDE_JL_AVAILABLE = False


# Default stochastic simulation parameters
DEFAULT_SIM_TIME = 500.0  # Shorter for stochastic (computationally expensive)
DEFAULT_NUM_RUNS = 100
DEFAULT_NUM_POINTS = 501


def simulate_sde_cle(
    parameters: Optional[Dict[str, float]] = None,
    n_runs: int = DEFAULT_NUM_RUNS,
    sim_time: float = DEFAULT_SIM_TIME,
    num_points: int = DEFAULT_NUM_POINTS,
    seed: Optional[int] = None,
    initial_conditions: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Simulate the toggle switch using the Chemical Langevin Equation (SDE)
    via StochasticDiffEq.jl through JuliaBridge, with a fallback.
    """
    try:
        from diffsim.julia_bridge import JuliaBridge
        bridge = JuliaBridge()
        params = dict(parameters) if parameters else {}
        init = dict(initial_conditions) if initial_conditions else {}
        payload = {
            "n_runs": int(n_runs),
            "sim_time": float(sim_time),
            "n_points": int(num_points),
            "seed": int(seed if seed is not None else 0),
            "tx_A": float(params.get("tx_A", 1.0)),
            "tx_B": float(params.get("tx_B", 1.0)),
            "tl_A": float(params.get("tl_A", 1.0)),
            "tl_B": float(params.get("tl_B", 1.0)),
            "Kd": float(params.get("Kd", 1.0)),
            "n": float(params.get("n", 2.0)),
            "deg_mRNA": float(params.get("deg_mRNA", 0.1)),
            "deg_protein": float(params.get("deg_protein", 0.01)),
            "leakiness": float(params.get("leakiness", 1e-4)),
            "mRNA_A0": float(init.get("mRNA_A", 1.0)),
            "mRNA_B0": float(init.get("mRNA_B", 0.0)),
            "A0": float(init.get("A", 10.0)),
            "B0": float(init.get("B", 0.01)),
        }
        raw = bridge.call("toggle_sde_ensemble", **payload)
        t_arr = np.array(raw.get("time", []))
        mean_A = np.array(raw.get("mean_A", []))
        mean_B = np.array(raw.get("mean_B", []))
        final_A = np.array(raw.get("final_A_distribution", []))
        final_B = np.array(raw.get("final_B_distribution", []))
        return {
            'time': t_arr,
            'runs': [],
            'mean_A': mean_A,
            'mean_B': mean_B,
            'std_A': np.zeros_like(mean_A),
            'std_B': np.zeros_like(mean_B),
            'final_A_distribution': final_A.tolist(),
            'final_B_distribution': final_B.tolist(),
            'n_runs': int(raw.get("n_runs", n_runs)),
            'simulation_successful': bool(raw.get("simulation_successful", True)),
            'error_message': None,
            'backend': 'sde_jl_cle',
        }
    except Exception:
        return _simulate_cle_euler_maruyama(
            parameters=parameters, n_runs=n_runs, sim_time=sim_time,
            num_points=num_points, seed=seed,
            initial_conditions=initial_conditions,
        )


def _cle_drift(y: np.ndarray, p) -> np.ndarray:
    from diffsim.model import toggle_rhs
    return toggle_rhs(0.0, y, p)


def _cle_diffusion(y: np.ndarray, p, volume: float = 1e3) -> np.ndarray:
    """Diagonal CLE noise amplitudes sqrt(rate/volume) per species."""
    mA, mB, A, B = (max(0.0, float(v)) for v in y)
    Kd_n = p.Kd ** p.n
    hB = Kd_n / (Kd_n + B ** p.n + 1e-12)
    hA = Kd_n / (Kd_n + A ** p.n + 1e-12)
    g1 = abs(p.tx_A * hB + p.leakiness + p.deg_mRNA * mA) / volume
    g2 = abs(p.tx_B * hA + p.leakiness + p.deg_mRNA * mB) / volume
    g3 = abs(p.tl_A * mA + p.deg_protein * A) / volume
    g4 = abs(p.tl_B * mB + p.deg_protein * B) / volume
    return np.sqrt(np.maximum([g1, g2, g3, g4], 0.0))


def _simulate_cle_euler_maruyama(
    parameters: Optional[Dict[str, float]] = None,
    n_runs: int = DEFAULT_NUM_RUNS,
    sim_time: float = DEFAULT_SIM_TIME,
    num_points: int = DEFAULT_NUM_POINTS,
    seed: Optional[int] = None,
    initial_conditions: Optional[Dict[str, float]] = None,
    volume: float = 1e3,
) -> Dict[str, Any]:
    """Real Chemical Langevin Equation integrator (Euler–Maruyama).

    dY = drift(Y) dt + diag(diffusion(Y)) dW. Uses fixed fine step dt=0.05
    with downsampling to num_points, matching the Julia SDEProblem setup.
    """
    from diffsim.model import coerce_params
    p = coerce_params(parameters or {})
    rng = np.random.RandomState(seed if seed is not None else 42)
    init = {"mRNA_A": 1.0, "mRNA_B": 0.0, "A": 10.0, "B": 0.01}
    init.update(initial_conditions or {})
    y0 = np.array([init["mRNA_A"], init["mRNA_B"], init["A"], init["B"]], dtype=float)
    dt = 0.05
    n_steps = max(1, int(sim_time / dt))
    save_every = max(1, n_steps // max(1, num_points - 1))
    t_arr = np.linspace(0, sim_time, num_points)
    all_A, all_B = [], []
    sq = float(np.sqrt(dt))
    for _ in range(n_runs):
        y = np.maximum(y0 + 0.1 * rng.randn(4), 0.0)
        traj = np.zeros((num_points, 4))
        traj[0] = y
        idx = 1
        for step in range(1, n_steps + 1):
            drift = _cle_drift(y, p)
            diff = _cle_diffusion(y, p, volume)
            y = y + drift * dt + diff * (rng.randn(4) * sq)
            y = np.maximum(y, 0.0)
            if step % save_every == 0 and idx < num_points:
                traj[idx] = y
                idx += 1
        traj[idx:] = y
        all_A.append(traj[:, 2])
        all_B.append(traj[:, 3])
    A_arr = np.array(all_A)
    B_arr = np.array(all_B)
    return {
        "time": t_arr,
        "runs": [],
        "mean_A": np.mean(A_arr, axis=0),
        "mean_B": np.mean(B_arr, axis=0),
        "std_A": np.std(A_arr, axis=0),
        "std_B": np.std(B_arr, axis=0),
        "final_A_distribution": A_arr[:, -1].tolist(),
        "final_B_distribution": B_arr[:, -1].tolist(),
        "n_runs": n_runs,
        "simulation_successful": True,
        "error_message": None,
        "backend": "python_cle_euler_maruyama",
    }


def simulate_gillespie(
    model_sbml: str,
    n_runs: int = DEFAULT_NUM_RUNS,
    parameters: Optional[Dict[str, float]] = None,
    sim_time: float = DEFAULT_SIM_TIME,
    num_points: int = DEFAULT_NUM_POINTS,
    seed: Optional[int] = None,
    initial_conditions: Optional[Dict[str, float]] = None,
    backend: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run stochastic Gillespie (SSA) simulations of the toggle switch.
    
    Performs multiple runs to capture the distribution of outcomes
    due to stochastic gene expression.
    
    Args:
        model_sbml: SBML model string or Antimony model (will be converted)
        n_runs: Number of stochastic runs (default: 100)
        parameters: Optional parameter modifications
        sim_time: Simulation time per run (default: 500)
        num_points: Number of time points to record (default: 501)
        seed: Random seed for reproducibility
        initial_conditions: Optional fixed species counts for every run. When
            omitted, each run starts from a random low-count state.
        backend: Optional stochastic backend ('sde_jl', 'roadrunner_gillespie')
    
    Returns:
        Dict containing:
            - 'time': Common time points array
            - 'runs': List of individual run results
            - 'mean_A': Mean A trajectory across runs
            - 'mean_B': Mean B trajectory across runs
            - 'std_A': Std deviation of A across runs
            - 'std_B': Std deviation of B across runs
            - 'final_A_distribution': Final A values across runs
            - 'final_B_distribution': Final B values across runs
            - 'n_runs': Number of runs completed
            - 'simulation_successful': Boolean success flag
            - 'error_message': Error message if failed
    
    Biological Notes:
        - Stochastic effects are most important at low molecule counts
        - Bistability can be "noisy" - switching between states
        - Multiple runs needed to characterize behavior distribution
    """
    result = {
        'time': None,
        'runs': [],
        'mean_A': None,
        'mean_B': None,
        'std_A': None,
        'std_B': None,
        'final_A_distribution': [],
        'final_B_distribution': [],
        'n_runs': 0,
        'simulation_successful': False,
        'error_message': None,
        'backend': 'roadrunner_gillespie',
    }
    
    # Check if SDE CLE backend requested or fallback to SDE
    if backend == 'sde_jl' or (backend is None and not TELLURIUM_AVAILABLE and not ROADRUNNER_AVAILABLE and SDE_JL_AVAILABLE):
        return simulate_sde_cle(
            parameters=parameters,
            n_runs=n_runs,
            sim_time=sim_time,
            num_points=num_points,
            seed=seed,
            initial_conditions=initial_conditions,
        )

    # Check for simulation backend
    if not TELLURIUM_AVAILABLE and not ROADRUNNER_AVAILABLE:
        result['error_message'] = "Neither Tellurium nor RoadRunner available"
        return result

    try:
        # Load model
        model = _load_stochastic_model(model_sbml)

        if model is None:
            result['error_message'] = "Failed to load model for stochastic simulation"
            return result

        # Apply parameters
        if parameters:
            _apply_parameters_stochastic(model, parameters)

        # Storage for ensemble results
        all_A = []
        all_B = []
        time_points = None

        # Run ensemble
        for run_idx in range(n_runs):
            run_result = _run_single_stochastic(
                model, 
                sim_time, 
                num_points,
                run_seed=seed + run_idx if seed is not None else None,
                initial_conditions=initial_conditions,
            )
            
            if run_result['successful']:
                result['runs'].append(run_result)
                
                if run_result['A'] is not None:
                    all_A.append(run_result['A'])
                    result['final_A_distribution'].append(run_result['A'][-1])
                
                if run_result['B'] is not None:
                    all_B.append(run_result['B'])
                    result['final_B_distribution'].append(run_result['B'][-1])
                
                if time_points is None:
                    time_points = run_result['time']
                
                result['n_runs'] += 1
            
            # Reset model between runs
            model.reset()
            if parameters:
                _apply_parameters_stochastic(model, parameters)
        
        # Calculate ensemble statistics
        if all_A:
            A_array = np.array(all_A)
            result['mean_A'] = np.mean(A_array, axis=0)
            result['std_A'] = np.std(A_array, axis=0)
        
        if all_B:
            B_array = np.array(all_B)
            result['mean_B'] = np.mean(B_array, axis=0)
            result['std_B'] = np.std(B_array, axis=0)
        
        result['time'] = time_points
        result['simulation_successful'] = result['n_runs'] > 0
        
    except Exception as e:
        result['error_message'] = str(e)
        result['simulation_successful'] = False
    
    return result


def _load_stochastic_model(model_source: str):
    """Load a model for stochastic simulation."""
    if TELLURIUM_AVAILABLE:
        try:
            # Check if file path
            if os.path.exists(model_source):
                with open(model_source, 'r') as f:
                    model_str = f.read()
                model = te.loada(model_str)
            else:
                model = te.loada(model_source)
            
            # Configure for stochastic simulation
            model.integrator = 'gillespie'
            return model
            
        except Exception as e:
            print(f"Warning: Failed to load for stochastic simulation: {e}")
    
    if ROADRUNNER_AVAILABLE:
        try:
            if os.path.exists(model_source):
                with open(model_source, 'r') as model_file:
                    model_str = model_file.read()
            else:
                model_str = model_source

            if '<sbml' not in model_str.lower():
                import antimony
                antimony.loadAntimonyString(model_str)
                model_str = antimony.getSBMLString()

            model = roadrunner.RoadRunner(model_str)
            model.integrator = 'gillespie'
            return model
        except Exception:
            pass

    return None


def _apply_parameters_stochastic(model, parameters: Dict[str, float]):
    """Apply parameter modifications for stochastic model."""
    for param, value in parameters.items():
        try:
            # Clamp to valid ranges
            if param.startswith('tx_') or param.startswith('tl_'):
                value = np.clip(value, 1e-4, 1e2)
            elif param == 'Kd':
                value = np.clip(value, 1e-3, 1e3)
            elif param == 'n':
                value = np.clip(value, 1.0, 6.0)
            elif param == 'leakiness':
                value = np.clip(value, 0.0, 1.0)
            
            model[param] = value
        except Exception as e:
            print(f"Warning: Could not set parameter {param}: {e}")


def _run_single_stochastic(
    model,
    sim_time: float,
    num_points: int,
    run_seed: Optional[int] = None,
    initial_conditions: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Run a single stochastic simulation."""
    result = {
        'time': None,
        'A': None,
        'B': None,
        'mRNA_A': None,
        'mRNA_B': None,
        'successful': False
    }
    
    try:
        # Set seed if provided
        if run_seed is not None:
            model.integrator.seed = int(run_seed)
        
        if initial_conditions is None:
            rng = np.random.default_rng(run_seed)
            initial_conditions = {
                'A': rng.uniform(0.1, 5.0),
                'B': rng.uniform(0.1, 5.0),
                'mRNA_A': rng.uniform(0.0, 1.0),
                'mRNA_B': rng.uniform(0.0, 1.0),
            }
        for species, value in initial_conditions.items():
            model[species] = value
        
        # Run simulation
        sim_result = model.simulate(0, sim_time, num_points)
        
        result['time'] = sim_result[:, 0]
        
        # Extract species (handle different column naming)
        col_names = sim_result.colnames if hasattr(sim_result, 'colnames') else []
        
        for species in ['A', 'B', 'mRNA_A', 'mRNA_B']:
            try:
                for col_name in [f'[{species}]', species]:
                    if col_name in col_names:
                        idx = list(col_names).index(col_name)
                        result[species] = sim_result[:, idx]
                        break
                
                # Fallback by index
                if result[species] is None:
                    species_map = {'A': 3, 'B': 4, 'mRNA_A': 1, 'mRNA_B': 2}
                    if species in species_map and sim_result.shape[1] > species_map[species]:
                        result[species] = sim_result[:, species_map[species]]
            except:
                pass
        
        result['successful'] = True
        
    except Exception as e:
        print(f"Stochastic run error: {e}")
    
    return result


def analyze_bimodality(final_distribution: List[float]) -> Dict[str, float]:
    """
    Analyze a distribution of final values for bimodality.
    
    Useful for detecting bistability in stochastic simulations.
    
    Args:
        final_distribution: List of final concentration values
    
    Returns:
        Dict with bimodality statistics
    """
    if len(final_distribution) < 10:
        return {'bimodal': False, 'n_samples': len(final_distribution)}
    
    values = np.array(final_distribution)
    
    # Calculate basic statistics
    mean = np.mean(values)
    std = np.std(values)
    
    # Check coefficient of variation
    cv = std / mean if mean > 0 else 0
    
    # A high CV (>0.5) suggests bimodality or high noise
    bimodal = cv > 0.5
    
    # Try to identify two modes using simple threshold
    median = np.median(values)
    low_mode = np.mean(values[values < median])
    high_mode = np.mean(values[values >= median])
    
    return {
        'bimodal': bimodal,
        'mean': mean,
        'std': std,
        'cv': cv,
        'low_mode': low_mode,
        'high_mode': high_mode,
        'n_samples': len(final_distribution)
    }
