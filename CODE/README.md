# DeepOptics Code

This directory contains the refactored DeepOptics codebase.

The legacy experiment snapshot remains in `../20251212/`. New development should happen here.

## Layout

- `deepoptics/`: importable Python package
- `configs/`: YAML experiment configs
- `scripts/`: command-line entry points
- `tests/`: focused smoke and shape tests

## Environment

Use the project environment:

```bash
conda activate deepoptics
```

or run commands explicitly:

```bash
/home/WangJH/miniforge3/bin/conda run -n deepoptics python -m pytest CODE/tests
```

GPU access may require running outside the tool sandbox.
