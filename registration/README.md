# Tracked camera registration

This optional workflow aligns an NDI-tracked camera trajectory with a 3D model and renders depth along the trajectory. It uses a separate environment from [DeepOptics](../README.md). Run all commands from the repository root.

```bash
conda env create -f registration/environment.yml
conda activate deepoptics-registration
```

## Inputs

Edit [config.json](config.json) to match your camera, tracker and model. Paths are relative to the repository root. The example calibration is specific to the original camera mount. Lengths are in millimeters.

| Setting | Expected input |
| --- | --- |
| `mesh_path` | Triangular mesh in the model coordinate frame |
| `camera_params_path` | MATLAB file with `K_opencv`, `image_size`, `radial` and `tangential` |
| `initial_registration_path` | JSON with a rigid 4 × 4 `model_from_ndi` matrix, `with_scaling` set to false and `pose_pair_convention` containing `model_from_ndi @ T_ndi_tool` |
| `dataset_dir` | One `episode_XXXX/csv/sync_events.csv` per recorded episode, with image paths relative to `dataset_dir` |

The [CSV reader](data.py) uses these columns.

```text
episode_index,frame_index,image_path,camera_timestamp_ns,dt_camera_ndi_ms,r00,r01,r02,r10,r11,r12,r20,r21,r22,tx,ty,tz
```

The default camera uses a full 400 × 400 frame. The workflow undistorts the image before registration. Set the episode lists for export independently in [collection_config.json](collection_config.json).

## Coordinate convention

```text
T_model_from_camera_i = T_model_from_ndi
                      @ T_ndi_from_tool_zero_twist_i
                      @ T_tool_from_camera_opencv
```

The five-degree-of-freedom Aurora sensor measures position and the local +Z direction. The first recorded +X direction anchors roll for each episode. A rotation-minimizing frame then transports +X along the measured +Z directions. The calibrated tool-to-camera translation is applied in that frame.

The example setup uses a 180° image-plane rotation. The renderer compensates the Open3D principal point using `(width - 1 - cx, height - 1 - cy)` before rotating the depth image. One rigid correction is shared across all discovered episodes.

## Register and render

Start a desktop session with Open3D support. Use Q/A, W/S and E/D for translation and R/F, T/G and Y/H for rotation. Press Enter to save the manual transform, then close the window. Add `--resume` to continue a saved adjustment.

```bash
python -m registration.manual_registration
python -m registration.fine_registration
python -m registration.visualize_registration
```

Fine registration uses Depth Anything V2 and CMA-ES. Add `--local-files-only` when the model in `fine.model_id` is cached. The configured output folder holds the manual and fine transforms, progress files, diagnostic panels and a video comparing the real image with both renderings.

## Export aligned frames

```bash
python -m registration.collect_dataset --dry-run
python -m registration.collect_dataset
```

The collector writes RGB PNGs and aligned float32 depth maps in millimeters, with zero for invalid pixels. Each split includes `config.yml` and `metadata.json`. Use the resulting case and split names in the [training configuration](../docs/usage.md#input-layout).
