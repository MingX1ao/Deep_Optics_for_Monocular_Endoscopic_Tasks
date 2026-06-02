# DeepOptics Refactor Plan

## Objective

Refactor the current legacy experiment code into a maintainable and reproducible research codebase, while preserving the existing research assumptions and numerical behavior as much as possible.

Core goals:

- Preserve the main pipeline: learnable phase plate + fixed-lens wave-optics simulation + depth reconstruction network.
- Make the project installable, importable, and runnable through unified train/inference/evaluation entry points.
- Move hard-coded paths, experiment parameters, dataset statistics, and device selection out of scripts.
- Add focused shape tests and minimal smoke tests for numerical core modules so refactors can catch behavior drift early.
- Clean up obviously stale scripts, without changing optical formulas, loss semantics, or training strategy in the first pass.

## Current Code State

Most source code lives under `20251212/`:

- `full_pipe.py`: end-to-end model wrapper connecting optical simulation and U-Net reconstruction.
- `param_lens.py`: phase plate, fixed lens, PSF computation, and CMOS image formation.
- `utils/functions.py`: FFT convolution, depth-dependent convolution, angular spectrum propagation, PSF downsampling, and related numerical utilities.
- `utils/dataloader.py`: loads `.npy` RGB/depth pairs and converts training depth to log space.
- `recons_cnns/`: baseline U-Net plus chromatic-feature and light-attention variants.
- `train_changwei.py`, `train_fuqiang.py`, `train_real.py`: dataset- and experiment-bound training scripts. After refactor, `changwei` and `fuqiang` should share one dataset-agnostic end-to-end training template, with dataset differences moved into config.
- `inference.py`, `inference_fullpipe.py`, `evaluate*.py`, `check*.py`: inference, evaluation, and optical visualization scripts.
- `others/`: data preprocessing, reflection masks, inpainting, format conversion, and statistics scripts.

Known issues to track, not all to fix immediately:

- Training, inference, and evaluation scripts contain many hard-coded `/data/WangJH/...` paths.
- Multiple training scripts duplicate configuration; `fuqiang` and `changwei` do not need separate script implementations.
- `evaluate.py` assumes a criterion returning `(loss, dict)`, while `train_changwei.py` currently uses `SmoothL1Loss`.
- `inference.py` extracts `recons_dict` but then loads the full `state_dict`.
- `inference_fullpipe.py` still imports `wandb`; the environment intentionally excludes it.
- Some stale scripts no longer match the current `End2EndOptical.forward()` return signature.
- The dataset converts depth to log space, and optical depth bins are also applied in log space. This convention must be documented explicitly.

## Refactor Principles

- Preserve first, improve later: first-pass refactor should reorganize and repair runnability, not alter optical meaning.
- Pair code movement with minimal tests: at least import checks, tensor-shape checks, and small CPU forward passes.
- Make experiments config-driven: paths, datasets, optical parameters, training settings, and model choices should be loaded from config.
- Keep legacy access temporarily: move old scripts to `legacy/` or keep thin wrappers until experiments are migrated.
- Name data domains explicitly: `depth_m`, `depth_log`, and `depth_index` should not be mixed under ambiguous variable names.

## Target Layout

Recommended target structure:

```text
DeepOptics/
  env.yml
  README.md
  PLAN.md
  pyproject.toml
  configs/
    end2end.yaml
    network.yml
    debug_cpu.yaml
  deepoptics/
    __init__.py
    optics/
      __init__.py
      phase_plate.py
      lens.py
      propagation.py
      psf.py
      imaging.py
    models/
      __init__.py
      unet.py
      chromatic_feat.py
      light_att.py
      end2end.py
    data/
      __init__.py
      dataset.py
      transforms.py
      stats.py
    training/
      __init__.py
      train_loop.py
      evaluate_loop.py
      losses.py
      metrics.py
      checkpoint.py
      seed.py
    scripts/
      train.py
      infer.py
      evaluate_depth.py
      visualize_optics.py
      make_blur_dataset.py
    tools/
      data_prep/
      legacy/
  tests/
    test_imports.py
    test_depth_bins.py
    test_optics_shapes.py
    test_unet_shapes.py
```

## Phase 1: Project Skeleton And Health Checks

Goal: make the project behave like a Python package before moving large blocks of code.

Tasks:

- Add `pyproject.toml` with package metadata, Python version, and basic tool configuration.
- Create the `deepoptics/` package directory with initial `__init__.py` files and thin compatibility modules where useful.
- Add `README.md` documenting environment creation, data format, current entry points, and known limitations.
- Add `tests/test_imports.py` for core import checks.
- Add `tests/test_depth_bins.py` to lock down log-depth binning behavior.
- Fix zero-cost import issues, especially removing the stale `wandb` import.

Acceptance criteria:

- `python -m pytest tests/test_imports.py tests/test_depth_bins.py` passes.
- Import and small utility tests run without requiring real datasets.

## Phase 2: Config Extraction And Unified Entry Point

Goal: remove large hard-coded configuration blocks from training scripts.

Tasks:

- Define a simple config schema using YAML + dataclasses. Avoid a heavy configuration framework for the first pass.
- Extract one dataset-agnostic end-to-end training template from `train_changwei.py` and `train_fuqiang.py`; do not keep separate implementations for the two datasets.
- Use `train_real.py` as the source for the pure U-Net training mode, then route it through the same training entry point.
- Move repeated parameters into `configs/`; dataset paths, depth ranges, and channel statistics must be config-only.
- Add a unified training entry point:
  - `--config configs/end2end.yaml`
  - `--device cuda:0`
  - `--resume path/to/checkpoint.pth`
- Keep only one of `train_changwei.py` and `train_fuqiang.py` as a migration reference. Move the other to `tools/legacy/` or delete it after confirming no experiment records depend on it.

Acceptance criteria:

- A debug config can run one batch on CPU or one GPU.
- Real dataset paths appear only in config files, not in core training code.

## Phase 3: Core Module Split

Goal: decouple optics, models, data, and training loops.

Tasks:

- Split `param_lens.py` into:
  - `PhasePlate`, `HeightMapElement` -> `deepoptics/optics/phase_plate.py`
  - `FixedLens` -> `deepoptics/optics/lens.py`
  - `ExactAsmPropagation`, `propagate_exact` -> `deepoptics/optics/propagation.py`
  - PSF computation logic -> `deepoptics/optics/psf.py`
  - CMOS image formation -> `deepoptics/optics/imaging.py`
- Move `End2EndOptical` from `full_pipe.py` to `deepoptics/models/end2end.py`.
- Move reconstruction networks from `recons_cnns/` to `deepoptics/models/`.
- Split `utils/functions.py` into optical utilities and general numerical utilities.

Acceptance criteria:

- With small test dimensions, old and new `End2EndOptical` produce matching output shapes.
- Checkpoint compatibility is preserved for at least `recons_net.*` and `optical.*` prefixed weights.

## Phase 4: Depth Domains And Loss Interface

Goal: make depth units and domains explicit to prevent silent mistakes.

Tasks:

- Rename dataset sample fields clearly:
  - `image`
  - `depth_m`
  - `depth_log`
  - `valid_mask`
  - `sample_id`
- Move invalid-depth handling out of the dataset class into a transform.
- Document that training targets are log-depth, while evaluation metrics are computed in linear meters.
- Standardize call signatures for `SmoothL1Loss`, `DenseDepthLoss`, and `SparseDepthLoss`.
- Fix the criterion interface mismatch between `evaluate.py` and current training scripts.

Acceptance criteria:

- Dense, sparse, and smooth-L1 losses can all be called by the same training loop.
- Inference explicitly converts log-depth predictions back to meters before saving.

## Phase 5: Inference, Evaluation, And Visualization

Goal: make output generation stable and understandable.

Tasks:

- Merge `inference.py` and `inference_fullpipe.py` into one `infer.py`:
  - support `mode: cnn_only` and `mode: end2end`
  - support saving predicted depth, CMOS images, and visualizations
- Fix checkpoint loading:
  - pure U-Net mode loads either `recons_net.*` sub-weights or pure model weights
  - end-to-end mode loads full weights
- Refactor `evaluate_effects.py` into `evaluate_depth.py`.
- Refactor `evaluate_system.py` and `check_psf_partial.py` into `visualize_optics.py`.

Acceptance criteria:

- Given a checkpoint and config, inference reliably writes `.npy` depth outputs.
- Evaluation writes CSV metrics and aggregate means.
- Optical visualization can compute and display phase plate, PSF, and OTF independently.

## Phase 6: Data Tooling Cleanup

Goal: make scripts from `others/` reusable and traceable.

Tasks:

- Split `others/` into `tools/data_prep/` and `tools/legacy/`.
- Keep and clean:
  - RGB/depth crop and resize
  - `.png` to `.npy` conversion
  - mean/std computation
  - reflection mask and inpainting tools
  - depth statistics and visualization
- Add CLI arguments to each retained tool and remove hard-coded paths.

Acceptance criteria:

- Each data tool supports `--input` and `--output`.
- Tools can be reused on new datasets without editing source code.

## Phase 7: Performance And Numerical Stability

Goal: optimize only after structure and behavior are stable.

Candidate tasks:

- Cache PSF computation when the phase plate has not changed.
- Add a small-dimension debug mode by reducing `wave_resolution` and `sensor_resolution`.
- Audit `get_intensities()`: it currently normalizes over the whole tensor; confirm whether normalization should instead be per depth and wavelength.
- Audit divide-by-zero risk in `downsample_psf()`.
- Document boundary assumptions in `depth_depend_conv()`.
- Cache PSF-to-OTF conversion to avoid repeated conversion for every depth and batch.

Acceptance criteria:

- For the same config, pre-refactor and post-refactor one-batch output shapes match.
- Small random-input tests produce no NaN/Inf.
- Record one end-to-end training batch for memory usage and runtime.

## Recommended Execution Order

1. Create package structure, README, and minimal pytest tests.
2. Remove stale `wandb` import and fix obvious import/runtime issues.
3. Introduce YAML config and a unified training entry point.
4. Split optical modules while keeping legacy-compatible imports where useful.
5. Standardize depth-domain naming and loss interfaces.
6. Merge inference, evaluation, and visualization entry points.
7. Move `others/` into CLI data tools.
8. Perform performance optimization and numerical-behavior audit last.

## First Refactor Deliverables

After the first refactor pass, the repository should contain at least:

- `env.yml`
- `README.md`
- `pyproject.toml`
- `configs/debug_cpu.yaml`
- `configs/end2end.yaml`
- `configs/network.yml`
- `deepoptics/` package directory
- minimal `tests/`
- unified training entry point at `deepoptics/scripts/train.py`

Do not change in the first pass unless necessary:

- optical propagation formulas
- depth-bin design
- loss weights
- model architecture
- historical checkpoint names and experiment output directories
