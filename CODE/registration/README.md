# NDI to Model Registration

This package registers NDI-tracked camera trajectories to
`dataset/model/DeletedModel.obj`. It does not import or reuse scripts in `tmp/`.

All geometry uses millimeters. The tracked tool and OpenCV camera frames are
connected by a fixed calibrated transform, scale is fixed, and matrices follow
this convention:

```text
T_model_from_camera_i = T_model_from_ndi
                      @ handedness_corrected(T_ndi_from_tool_i)
                      @ T_tool_from_camera_opencv
```

The physical tool and camera axes are parallel: tool `+X` is image-right, tool
`+Y` is the forward optical axis, and tool `+Z` is image-up. OpenCV uses `+X`
right, `+Y` down, and `+Z` forward, so `T_tool_from_camera_opencv` includes a
`-90 degree` rotation about `X`. Its translation is the camera origin expressed
in the tool frame: `[-1.245, -2.400, 0.529] mm`.

The initial calibration, manual correction, and fine correction are shared by
all configured episodes. Fine registration optimizes one matrix using keyframes
from every episode listed in `config.json` and writes one result.

NDI and OpenCV use opposite handedness for the camera left-right axis. Before
rendering, every NDI rotation is converted with `Sx = diag(-1, 1, 1)`:

```text
R_opencv = Sx @ R_ndi @ Sx
```

This reverses the affected rotation directions while keeping a proper rotation
with determinant `+1`. The recorded NDI translation is unchanged during this
handedness conversion; the calibrated tool-to-camera transform is composed
afterward to obtain the camera center.
Registration uses only synchronized camera and NDI records; motor actions and
motor angles are not inputs to camera orientation or position.

## Image Contract

Every source image must be 400x400. Processing always follows this order:

1. Undistort the complete image with `dataset/camera_params_scipy.mat`.
2. Run relative-depth estimation and registration at 400x400.

No crop or intrinsic-matrix principal-point adjustment is applied.

## Configuration

`config.json` contains only registration inputs and settings. Episode IDs are
not configured: every directory matching `dataset_dir/episode_XXXX` is
discovered automatically in numeric order and contributes to one shared
fine-registration matrix. There is no registration group concept and no
per-episode matrix.

`collection_config.json` independently defines output cases and train/validation
episode lists. Collection may use any compatible tracked dataset because every
case uses the same shared matrix. Change this file without rerunning registration
when only the exported dataset layout changes.

## Run Registration

Run the complete workflow from the repository root:

```powershell
conda activate deepoptics-registration
$env:PYTHONPATH = "CODE"

# 1. Reuse the previously completed shared manual correction.
python -m registration.reuse_manual_registration

# 2. Optimize one shared fine registration from all discovered episodes.
python -m registration.fine_registration --local-files-only

# 3. Render one full comparison video using the shared matrix.
python -m registration.visualize_registration
```

After registration is complete, collect paired undistorted RGB images and
rendered metric depth maps:

```powershell
# Validate registrations and show the planned split sizes first.
python -m registration.collect_dataset --dry-run

# Write dataset/0721_registered.
python -m registration.collect_dataset
```

Dataset construction is configured separately in `collection_config.json` so it
does not affect registration. The default collector uses episodes 0, 1, and 2
for training and episode 3 for validation in
`dataset_0000_0001_0002_0003`. Every split
contains paired `images/frame_XXXXXX.png` and `depths/frame_XXXXXX.npy` files,
plus `config.yml` and traceable `metadata.json`. Depth arrays are float32
millimeters with zero denoting an invalid pixel.

To continue manual adjustment from the last saved manual result instead of the
original coarse matrix, run:

```powershell
python -m registration.manual_registration --resume
```

In the manual window, use `Q/A`, `W/S`, and `E/D` for translation and `R/F`,
`T/G`, and `Y/H` for rotation. Press Enter to save
`outputs/registration/0721_test/registration_manual.json`, then close the window
before starting fine registration.

`--local-files-only` uses the locally cached
`depth-anything/Depth-Anything-V2-Small-hf` weights. Fine-registration settings
are defined in `config.json`.

The video command reads the manual and shared fine matrices and renders three
panels for every synchronized frame:

```text
real 400x400 undistorted | manual registration | fine registration
```

## Outputs

Fine registration writes one atomic progress JSON after every CMA-ES generation,
one final JSON with explicitly named matrices, cached relative-depth arrays, and
four-panel diagnostic PNGs comparing the real image, estimated depth, manual
render, and fine render. Existing calibration files are never overwritten.

Default output paths include:

```text
outputs/registration/0721_test/registration_manual.json
outputs/registration/0721_test/registration_fine.json
outputs/registration/0721_test/registration_fine.progress.json
outputs/registration/0721_test/diagnostics/
outputs/registration/0721_test/videos/registration_comparison.mp4
```
