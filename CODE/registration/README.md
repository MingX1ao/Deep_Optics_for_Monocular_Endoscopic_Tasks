# NDI to Model Registration

This package registers NDI-tracked camera trajectories to
`dataset/model/DeletedModel.obj`. It does not import or reuse scripts in `tmp/`.

All geometry uses millimeters. The tracked tool and OpenCV camera frames are
connected by a fixed calibrated transform, scale is fixed, and matrices follow
this convention:

```text
T_model_from_camera_i = T_model_from_ndi
                      @ T_ndi_from_tool_zero_twist_i
                      @ T_tool_from_camera_opencv
```

The Aurora sensor is 5-DOF: its position and local `+Z` direction are observable,
but rotation about `+Z` is not. For each episode, the first raw NDI `+X` axis
anchors the image-plane orientation. Later frames use a rotation-minimizing
(Bishop) frame that parallel-transports `+X` while preserving every measured
`+Z` direction. This enforces the mechanical zero-twist constraint without
zeroing a world-frame Euler angle. `T_tool_from_camera_opencv` has an identity
rotation. Its translation is the camera origin expressed in the reconstructed
tool frame: `[-1.245, -2.400, 0.529] mm`.

The measured fixed difference between the real camera image and the Open3D view
is a 180-degree image-plane rotation. The renderer compensates it with
`pixel_transform: rotate_180`; this is not a reflection.
Fine results record the pixel transform, and incompatible results are rejected
before visualization or dataset collection.

The initial calibration, manual correction, and fine correction are shared by
all configured episodes. Fine registration optimizes one matrix using keyframes
from every episode listed in `config.json` and writes one result.

NDI translations and local `+Z` directions are consumed as recorded. The
unobservable raw NDI roll is discarded. The calibrated tool-to-camera
translation is composed afterward using the reconstructed zero-twist frame to
obtain the camera center.
For the 180-degree output rotation, Open3D receives the compensated principal
point `(width - 1 - cx, height - 1 - cy)` before the rendered depth buffer is
rotated. The final output therefore retains the calibrated camera principal
point.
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

# 1. Create a new shared manual correction for the configured axis convention.
python -m registration.manual_registration

# 2. Optimize one shared fine registration from all discovered episodes.
python -m registration.fine_registration --local-files-only

# 3. Render one full comparison video using the shared matrix.
python -m registration.visualize_registration
```

Manual and fine results created with raw 5-DOF NDI rotations, the former `+Y`
optical axis, or the reflected NDI convention are rejected as stale. They must
not be reused or resumed.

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
