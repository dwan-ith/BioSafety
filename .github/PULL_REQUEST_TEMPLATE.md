## What does this PR do?

<!-- One or two sentences: problem + approach. Link any related issues. -->

## Type of change

- [ ] Bug fix (non-breaking)
- [ ] New feature (non-breaking, with tests)
- [ ] Breaking change (deprecations noted in CHANGELOG.md)
- [ ] Documentation / examples only
- [ ] Julia bridge (`diffsim/julia`) change

## Verification

- [ ] `python -m pytest -q` passes locally
- [ ] New/changed behavior covered by tests in `tests/`
- [ ] If Julia files changed: `examples/smoke_julia.jl` passes (note Julia version)
- [ ] CHANGELOG.md updated (for user-visible changes)

## Checklist

- [ ] No new dependency without discussion in the issue
- [ ] Public API changes keep backward-compatible aliases (see `tests/test_compat_shims.py`)
- [ ] No generated artifacts committed (`results/`, `*.csv`, `*.png`)
