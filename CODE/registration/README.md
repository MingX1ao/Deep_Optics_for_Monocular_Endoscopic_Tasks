# NDI to Model Registration

This package registers selected initial portions of the NDI-tracked camera
trajectories in `dataset/0719_test_initial_segments` to
`dataset/model/DeletedModel.obj`. It does not import or reuse scripts in `tmp/`.

All geometry uses millimeters. The tool coordinate system is treated as the
camera coordinate system, scale is fixed, and matrices follow this convention:

```text
T_model_from_camera_i = T_model_from_ndi
                      @ handedness_corrected(T_ndi_from_tool_i)
```

The initial calibration and manual correction are shared by all episodes. Fine
registration runs independently for every selected episode and produces six
separate correction matrices.

NDI and OpenCV use opposite handedness for the camera left-right axis. Before
rendering, every NDI rotation is converted with `Sx = diag(-1, 1, 1)`:

```text
R_opencv = Sx @ R_ndi @ Sx
```

This reverses the affected rotation directions while keeping a proper rotation
with determinant `+1`. NDI translations are unchanged because the coarse and
manual position registration already use their recorded coordinate values.
Only the user-selected opening frames are used. D1/D2 actions are treated as
noise and do not contribute to camera orientation. The selected inclusive frame
intervals are recorded in
`dataset/0719_test_initial_segments/selection_manifest.json`.

The same calibration episode gives NDI position-circle radii of `1.184 mm`
and `0.997 mm` for the two directions. It does not reproduce the earlier rough
`13 mm` estimate, so no position lever-arm correction is applied.

## Image Contract

Every source image must be 400x400. Processing always follows this order:

1. Center crop `[100:300, 100:300]` to 200x200.
2. Undistort the crop with `dataset/camera_params_scipy.mat`.
3. Run relative-depth estimation and registration at 200x200.

The cropped principal point is the original principal point minus `(100, 100)`.

## Run Registration

Run the complete workflow from the repository root:

```powershell
conda activate deepoptics-registration
$env:PYTHONPATH = "CODE"

# 1. Reuse the previously completed shared manual correction.
python -m registration.reuse_manual_registration

# 2. Run independent fine registration for all six episodes.
python -m registration.fine_registration --local-files-only

# 3. Render full comparison videos for both completed groups.
python -m registration.visualize_registration
```

After all six episode registrations are complete, collect paired undistorted RGB
images and rendered metric depth maps:

```powershell
# Validate registrations and show the planned split sizes first.
python -m registration.collect_dataset --dry-run

# Write dataset/0719_registered.
python -m registration.collect_dataset
```

The collector creates two cases. Episodes 0 and 1 form the training split and
episode 7 forms validation for `group_0000_0001_0007`; episodes 3 and 4 form
training and episode 5 forms validation for `group_0003_0004_0005`. Every split
contains paired `images/frame_XXXXXX.png` and `depths/frame_XXXXXX.npy` files,
plus `config.yml` and traceable `metadata.json`. Depth arrays are float32
millimeters with zero denoting an invalid pixel. Both registration and dataset
collection use only the truncated episodes in `0719_test_initial_segments`.

To continue manual adjustment from the last saved manual result instead of the
original coarse matrix, run:

```powershell
python -m registration.manual_registration --resume
```

In the manual window, use `Q/A`, `W/S`, and `E/D` for translation and `R/F`,
`T/G`, and `Y/H` for rotation. Press Enter to save
`outputs/registration/0719_test_initial_segments/registration_manual.json`, then close the window
before starting fine registration.

`--local-files-only` uses the locally cached
`depth-anything/Depth-Anything-V2-Small-hf` weights. Fine-registration settings
are defined in `config.json`.

The video command reads the manual and final group matrices and renders three
panels for every synchronized frame:

```text
real 200x200 crop + undistort | manual registration | fine registration
```

## Outputs

Each episode writes an atomic progress JSON after every CMA-ES generation, a final
JSON with explicitly named matrices, cached relative-depth arrays, and four-panel
diagnostic PNGs comparing the real crop, estimated depth, manual render, and
fine render. Existing calibration files are never overwritten.

Default output paths include:

```text
outputs/registration/0719_test_initial_segments/registration_manual.json
outputs/registration/0719_test_initial_segments/registration_fine_episode_0000.json
outputs/registration/0719_test_initial_segments/registration_fine_episode_0001.json
outputs/registration/0719_test_initial_segments/registration_fine_episode_0003.json
outputs/registration/0719_test_initial_segments/registration_fine_episode_0004.json
outputs/registration/0719_test_initial_segments/registration_fine_episode_0005.json
outputs/registration/0719_test_initial_segments/registration_fine_episode_0007.json
outputs/registration/0719_test_initial_segments/diagnostics_episode_XXXX/
outputs/registration/0719_test_initial_segments/videos/registration_comparison_episode_XXXX.mp4
```
