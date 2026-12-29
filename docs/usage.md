# Training and inference

Run these commands from the repository root after [installation](../README.md#quick-start). The core workflow was exercised on Linux with Python 3.12 and PyTorch 2.12. The full-resolution examples target CUDA device 0. Use `--device cpu` or `--device cuda:1` to override the configuration.

## Input layout

Use the same filename stem for each RGB image and its aligned depth map. For example, place a scene called `scope` under `dataset/` as follows.

```text
dataset/scope/
├── train/
│   ├── images/frame_0001.png
│   └── depths/frame_0001.npy
└── test/
    ├── images/frame_0042.png
    └── depths/frame_0042.npy
```

Set these fields in both [phase_pretrain.yaml](../configs/phase_pretrain.yaml) and [end2end.yaml](../configs/end2end.yaml). Keep the other fields in each file.

```yaml
data:
  dataset_root: dataset
  cases: [scope]
  split: train
  depth_unit_scale: 1.0e-3
```

- **RGB** — The loader converts PNGs to RGB and divides by 255. The default sensor is 400 × 400 pixels. Use the same size for training images and depth maps. The U-Net downsamples four times, so both dimensions should be divisible by 16.
- **Depth** — Store a floating-point array of shape `[H, W]` in millimeters. For meters, set `depth_unit_scale: 1.0`. The loader converts to meters, fills invalid pixels with `invalid_depth_value_m` and computes `log(depth_m + 1e-8)`. The training loss includes these filled targets.
- **Splits** — Keep evaluation frames in a separate split. Joint training uses a seeded `val_split` fraction of the training frames by default. To validate on separate episodes, set `validation_split: val` in the joint configuration and put the corresponding frames under `scope/val/`. Plate pretraining uses its own `val_split`.

## Two-stage training

First optimize the phase plate to reproduce the input RGB image at the sensor.

```bash
python scripts/pretrain_phase_plate.py --config configs/phase_pretrain.yaml --run-id plate
```

Next initialize the plate from this run and jointly optimize its surface and the U-Net. The two configurations must have identical `optics` blocks. The reconstruction loss is Smooth L1 on log depth. The phase regularization term acts on the height map.

```bash
python scripts/train.py --config configs/end2end.yaml --run-id joint \
  --phase-plate-checkpoint outputs/phase_pretrain/plate
```

The two runs write to `outputs/phase_pretrain/plate/` and `outputs/end2end/joint/`. Each contains the resolved `config.yaml`, `loss_curve.png`, `latest.pt` and `best.pt`. The best epoch minimizes validation loss when a validation split exists, otherwise training loss. During joint training, the training objective scales the phase penalty by `phase_regularization_weight`. The validation loss adds the unscaled penalty, following the original selection rule. Choose new run IDs for another experiment. Omit `--run-id` for a timestamp.

For reconstruction training on already captured RGB frames and paired depth maps, set the matching input fields in [network.yml](../configs/network.yml) and run `python scripts/train.py --config configs/network.yml --run-id decoder`.

## Single-frame inference

For RGB frames captured through a physical phase plate, pass each frame directly to the reconstruction network. Put PNGs in `dataset/scope/capture/images/`. The following command uses the decoder learned during joint training.

```bash
python scripts/infer.py --checkpoint outputs/end2end/joint \
  --reconstruction-only --dataset-root dataset --cases scope --split capture \
  --output outputs/captured
```

Each frame produces a 2D array in meters under `outputs/captured/scope/capture/`. A run directory selects `best.pt` by default. Use `--checkpoint-name latest.pt` to choose the last epoch. An explicit `--config` overrides the run's saved configuration.

For a live camera, install the OpenCV extra in a desktop environment. The display pairs each RGB frame with its inferred depth. Press Q or Esc to exit.

```bash
python -m pip install -e ".[camera]"
python scripts/live_depth.py --camera 0 --checkpoint outputs/end2end/joint --size 400 400
```

## Simulation and evaluation

To simulate a sensor frame, the optical model uses the reference depth at each pixel to select a depth-dependent point spread function. The decoder then processes the simulated RGB image alone.

```bash
python scripts/infer.py --checkpoint outputs/end2end/joint --cases scope --split test \
  --output outputs/predictions --save-cmos outputs/cmos

python tools/evaluation/evaluate_depth_folder.py \
  --gt dataset/scope/test/depths --gt-unit mm \
  --pred outputs/predictions/scope/test --output-csv outputs/metrics.csv

python tools/visualization/compare_depth_prediction.py \
  --gt dataset/scope/test/depths/frame_0042.npy --gt-unit mm \
  --pred outputs/predictions/scope/test/frame_0042_predicted_depth.npy \
  --rgb outputs/cmos/scope/test/frame_0042_cmos.npy --output outputs/comparison.png
```

The evaluator reads one case and split at a time. Predictions use meters. Use `--gt-unit m` for references already in meters. Evaluation includes finite reference pixels with `0 < depth < 0.2 m` by default. Match `--max-valid-depth-m` to your configuration. Scores use the predicted scale directly.

| CSV field | Meaning |
| --- | --- |
| `abs_rel` | Mean absolute error divided pixelwise by reference depth |
| `sq_rel` | Mean squared error divided pixelwise by reference depth, in meters |
| `rmse` | Root mean squared error in meters |
| `rmse_log` | Root mean squared error of natural log depths |
| `a1`, `a2`, `a3` | Fractions with max(prediction/reference, reference/prediction) below 1.25, 1.25² and 1.25³ |

The final CSV row gives every frame equal weight. The comparison plot shows both depth maps in millimeters on a shared color scale.
