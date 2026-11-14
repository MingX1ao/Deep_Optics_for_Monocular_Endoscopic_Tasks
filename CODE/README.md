# DeepOptics Code

This directory contains the refactored DeepOptics codebase.

The legacy experiment snapshot remains in `../20251212/`. New development should happen here.

## Layout

- `deepoptics/`: importable Python package
- `configs/`: YAML experiment configs
- `scripts/`: command-line entry points
- `tools/`: data preparation, evaluation, and visualization utilities
- `others/`: legacy helper scripts kept as references, not part of the current training path

## Data Contract

Training now expects image/depth samples in this layout:

```text
dataset/
  <case>/
    <split>/
      images/
        frame_000000.png
      depths/
        frame_000000.npy
```

The configured cases and split live in `configs/*.yaml`:

```yaml
data:
  dataset_root: dataset
  split: test
  cases: [DeletedModel, AirwayHollow]
  depth_unit_scale: 1.0e-3
```

When validation data is stored in a separate split, set `validation_split`
instead of relying on the random fractional split:

```yaml
data:
  dataset_root: dataset/0719_registered
  split: train
  validation_split: val
  cases: [dataset_0000_0001_0007, dataset_0003_0004_0005]
  val_split: 0
```

RGB images are loaded as `float32` in `[0, 1]`. Depth `.npy` files are stored in millimeters and converted to meters at load time through `depth_unit_scale`. The rest of the training and optics code uses `depth_m`, `depth_log`, and `depth_bins_m`.

The reconstruction networks no longer apply per-channel mean/std normalization. This avoids coupling training to dataset-specific color statistics and preserves cross-channel intensity ratios used by the optical simulation.

## Environment

Use the project environment:

```bash
conda activate deepoptics
```

or run commands explicitly:

```bash
/home/WangJH/miniforge3/bin/conda run -n deepoptics python -m compileall -q CODE/deepoptics CODE/scripts CODE/tools
```

GPU access may require running outside the tool sandbox.

## Phase Plate Pretraining

Pretraining learns only the phase modulation plate. It removes the depth reconstruction network and optimizes the optical plate so the CMOS image formed by the optical system reconstructs the original RGB image:

```bash
PYTHONPATH=CODE python CODE/scripts/pretrain_phase_plate.py --config CODE/configs/phase_pretrain.yaml
```

The pretraining loss is image reconstruction plus optional phase regularization from the optical config. It does not use an explicit Fresnel-lens reference target. Pretraining also uses `data.val_split`; when validation samples exist, `best.pt` is selected by validation loss.

Supported phase-plate regularizers are `laplace_l1` and `tgv_l1`. `tgv_l1` is intended for Fresnel-like height maps with smooth regions separated by phase-wrap transitions.

Each run writes to `pretraining.save_dir/<run_id>/` and saves `config.yaml`, `latest.pt`, `best.pt`, and `loss_curve.png`.

## Training

For PRISM, EndoOmni and EndoStreamDepth comparisons on `1012_without`, see
[the external baseline protocol](external_baselines/README.md). The runner
records zero-shot and five fine-tuning epochs independently for five seeds:

```bash
/home/WangJH/miniforge3/envs/deepoptics/bin/python CODE/scripts/run_external_baselines.py --devices cuda:0
```

Run the unified training entry point:

```bash
PYTHONPATH=CODE python CODE/scripts/train.py --config CODE/configs/end2end.yaml  --phase-plate-checkpoint outputs/phase_pretrain/<run_id>
```

Training uses `data.val_split` and `training.eval_interval` from the config to run validation.

To initialize the end-to-end optical phase plate from a pretraining run:

```bash
PYTHONPATH=CODE python CODE/scripts/train.py --config CODE/configs/end2end.yaml --phase-plate-checkpoint outputs/phase_pretrain/<run_id>
```

The end-to-end config must use the same `optics` block as the pretraining run's saved `config.yaml`; training fails before loading weights if any optical parameter differs.

Each run writes to `training.save_dir/<run_id>/` and saves `config.yaml`, `latest.pt`, `best.pt`, and `loss_curve.png`.

The optical path is fixed to source wavefront -> phase plate -> free-space propagation over `optics.distance_phase_plate_lens` -> lens -> free-space propagation over `optics.distance_lens_cmos` -> CMOS.

For pure network training, use:

```bash
PYTHONPATH=CODE python CODE/scripts/train.py --config CODE/configs/network.yml
```

## Real-Data Phase Plate Ablation

`1002_test` (two GPUs):

```bash
PYTHONPATH=CODE /home/WangJH/miniforge3/envs/deepoptics/bin/python CODE/scripts/run_phase_plate_ablation.py \
  --checkpoint outputs/end2end/20260609_170902/best.pt \
  --dataset-root dataset/1002_test \
  --with-phase-plate-case 1002_with_phase_plate \
  --without-phase-plate-case 1002_without_phase_plate \
  --train-split trainset --test-split testset \
  --epochs 10 --save-epochs 2 5 10 \
  --devices cuda:0 cuda:1
```

Export all test PNGs to
`<run-dir>/visualizations/{with_phase_plate,without_phase_plate}/{baseline,rgb,gt_depth,fine_tuned/epoch_{002,005,010}}/`:

```bash
/home/WangJH/miniforge3/envs/deepoptics/bin/python CODE/tools/visualization/visualize_phase_plate_ablation.py \
  --run-dir "outputs/phase_plate_ablation/<run_id>"
```

## Live Camera Depth

For a physical phase-plate endoscope, run only the reconstruction network:

```bash
/home/WangJH/miniforge3/envs/deepoptics/bin/python CODE/scripts/live_depth.py \
  --camera 0 --checkpoint outputs/end2end/20260609_170902 --size 400 400
```

`--camera` accepts a camera index, device path such as `/dev/video0`, or stream
URL. `--checkpoint` accepts a run directory (defaults to `best.pt`) or a `.pt`
file. The script reads the adjacent `config.yaml`; ablation arm checkpoints
can use the config in the parent run directory. Both standalone reconstruction
weights and `reconstruction_net.*` weights from end-to-end checkpoints work.

The left RGB and right depth always come from the same frame and update
together. Capture retains only the latest frame while inference runs. Input
is RGB in `[0, 1]`, and output is converted from log meters to depth. Colors use
a fixed range from zero to `data.max_valid_depth_m`, avoiding per-frame color
rescaling.

Use `--roi X Y WIDTH HEIGHT` to crop before resizing, and choose `--size WIDTH
HEIGHT` to match the training images; omit both to preserve the camera image.
Optional `--depth-range-mm MIN MAX` sets the color range, and `--device cuda:0`
selects a GPU. The default device is CUDA 0 when available, otherwise CPU.
Press Q/Esc or close the window to exit. A desktop session and OpenCV GUI
support are required.

## Utilities

Current data and optics helpers:

```bash
PYTHONPATH=CODE python CODE/tools/data_prep/check_nan_inf.py --input /path/to/npy
PYTHONPATH=CODE python CODE/tools/data_prep/depth_statistics.py --input dataset/DeletedModel/test/depths --scale 1.0e-3 --range-max 0.2 --plot depth_hist.png
PYTHONPATH=CODE python CODE/tools/data_prep/make_blur_dataset.py --config CODE/configs/end2end.yaml --output outputs/cmos
PYTHONPATH=CODE python CODE/scripts/compare_cmos_images.py --checkpoint outputs/phase_pretrain/<run_id> --output outputs/cmos_compare --num-samples 5 --device cuda
PYTHONPATH=CODE python CODE/tools/optics/check_sampling.py --config CODE/configs/end2end.yaml
PYTHONPATH=CODE python CODE/tools/optics/visualize_optics.py --config CODE/configs/end2end.yaml --output outputs/optics --run-id <run_id> --device cuda
PYTHONPATH=CODE python CODE/tools/optics/visualize_optics.py --checkpoint outputs/phase_pretrain/<run_id> --output outputs/optics --device cuda
PYTHONPATH=CODE python CODE/tools/optics/visualize_optics.py --checkpoint outputs/end2end/20260609_165217/best.pt --output outputs/optics --depths-m 0.022 0.032 0.047 0.068 0.100 --device cuda:0
PYTHONPATH=CODE python CODE/tools/optics/export_lithography_bmp.py --checkpoint outputs/phase_pretrain/<run_id> --output outputs/lithography --unit-size-um 0.2535 --resample-mode nearest --normalize-range original
PYTHONPATH=CODE python CODE/tools/optics/export_phase_plate_stl.py --run-id <run_id> --output outputs/stl --base-thickness-um 0.6 --stl-unit um --crop-size <optional_size>
```

Evaluation and visualization:

```bash
PYTHONPATH=CODE python CODE/tools/evaluation/evaluate_depth_folder.py --gt /path/to/DEPTH --pred /path/to/pred --output-csv metrics.csv
PYTHONPATH=CODE python CODE/tools/visualization/save_depth_preview.py --input depth.npy --output preview.png
PYTHONPATH=CODE python CODE/tools/visualization/compare_depth_prediction.py --gt gt_depth.npy --pred pred.npy --rgb rgb.npy --output compare.png
```

## Real-Experiment Registration

The independent NDI-to-model workflow lives in `registration/`. It applies the
saved initial rigid transform, supports a shared manual correction, and then
optimizes separate fine transforms for the two configured episode groups. See
`registration/README.md` for its shared matrix, full-frame camera calibration,
and command contracts.

Older conversion, reflection-mask, inpainting, and renaming scripts were removed from `CODE/tools` because the current dataset contract reads PNG images and `.npy` depth files directly. Historical versions are available under `CODE/others/` if needed for reference.
