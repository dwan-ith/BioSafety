# Quickstart

## CLI

```bash
# Reproducible deterministic run
python main.py --n 1000 --seed 42 --output-dir results/baseline

# Differentiable-simulation toolkit (UDE, inverse problem, continuation, …)
python toggle_ml.py full-pipeline --n 100 --epochs 150 --seed 42
python toggle_ml.py bifurcation --param-x tx_A --start 0.1 --end 8.0
python toggle_ml.py sensitivity --n 256 --method sobol
python toggle_ml.py sbml-export --output-dir ./results
```

## Python API

```python
from simulation.deterministic import simulate_deterministic
from diffsim.bifurcation import BifurcationAnalyzer

sim = simulate_deterministic("", parameters={"tx_A": 1.0}, backend="scipy")
res = BifurcationAnalyzer(prefer_julia=False).scan_1d("tx_A", 0.2, 5.0, n_steps=25)
```

## Julia API

```julia
julia --project=diffsim/julia examples/smoke_julia.jl
```

See `examples/` for runnable scripts.
