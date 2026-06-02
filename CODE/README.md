# DeepOptics Code

This directory contains the refactored DeepOptics codebase.

The legacy experiment snapshot remains in `../20251212/`. New development should happen here.

## Layout

- `deepoptics/`: importable Python package
- `configs/`: YAML experiment configs
- `scripts/`: command-line entry points
- `tools/`: data preparation, evaluation, and visualization utilities

## Environment

Use the project environment:

```bash
conda activate deepoptics
```

or run commands explicitly:

```bash
/home/WangJH/miniforge3/bin/conda run -n deepoptics python -m compileall -q CODE/deepoptics CODE/scripts CODE/tools
PYTHONPATH=CODE /home/WangJH/miniforge3/bin/conda run -n deepoptics python CODE/scripts/check_model.py --config CODE/configs/debug_cpu.yaml
```

GPU access may require running outside the tool sandbox.

## Training

Run the unified training entry point:

```bash
PYTHONPATH=CODE python CODE/scripts/train.py --config CODE/configs/end2end.yaml
```

Training uses `data.val_split` and `training.eval_interval` from the config to run validation.

## Utilities

Data preparation:

```bash
PYTHONPATH=CODE python CODE/tools/data_prep/compute_rgb_stats.py --input /path/to/RGB
PYTHONPATH=CODE python CODE/tools/data_prep/png_to_npy.py --input /path/to/png --output /path/to/npy
PYTHONPATH=CODE python CODE/tools/data_prep/crop_resize_dataset.py --input /path/to/dataset --output /path/to/output --crop-height 288 --crop-width 512 --output-height 576 --output-width 1024
PYTHONPATH=CODE python CODE/tools/data_prep/check_nan_inf.py --input /path/to/npy
PYTHONPATH=CODE python CODE/tools/data_prep/depth_statistics.py --input /path/to/DEPTH --plot depth_hist.png
PYTHONPATH=CODE python CODE/tools/data_prep/generate_reflection_mask.py --input /path/to/RGB --output /path/to/MASK
PYTHONPATH=CODE python CODE/tools/data_prep/inpaint_reflections.py --rgb /path/to/RGB --mask /path/to/MASK --output /path/to/CLEAN
```

Evaluation and visualization:

```bash
PYTHONPATH=CODE python CODE/tools/evaluation/evaluate_depth_folder.py --gt /path/to/DEPTH --pred /path/to/pred --output-csv metrics.csv
PYTHONPATH=CODE python CODE/tools/visualization/save_depth_preview.py --input depth.npy --output preview.png
PYTHONPATH=CODE python CODE/tools/visualization/compare_depth_prediction.py --gt gt_depth.npy --pred pred.npy --rgb rgb.npy --output compare.png
```
