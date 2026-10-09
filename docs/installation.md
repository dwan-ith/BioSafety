# Installation

## Python (required)

Python 3.10+:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt   # tests
```

Optional extras:

```bash
python -m pip install -r requirements-optional.txt  # stochastic backends, SALib
python -m pip install -r requirements-ml.txt        # Julia bridge + JAX tooling
```

## Julia (optional, recommended for speed)

Julia 1.10+ with the bundled `GeneticToggle` project:

```bash
julia --project=diffsim/julia -e 'using Pkg; Pkg.instantiate()'
```

Every Julia-backed capability has a pure-Python fallback, so the full test
suite passes without Julia installed. See [version support](version-support.md)
for per-version behavior.
