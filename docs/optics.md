# Optical simulation and phase plate export

The [optical system](../deepoptics/optics/system.py) propagates a spherical wavefront through the phase plate, the fixed lens and the sensor plane. The model samples point spread functions (PSFs) at each configured distance and wavelength. It assigns pixels to the nearest depth bin in log space and convolves the source RGB with the corresponding PSFs.

## Inspect the optical model

From the repository root, inspect the sampling conditions and reproduce the [PSF grid](assets/psf_grid.png) shown in the README.

```bash
python tools/optics/check_sampling.py --config configs/end2end.yaml
python tools/optics/visualize_optics.py --config configs/end2end.yaml \
  --output outputs/optics --run-id initial --device cpu
```

With the default configuration the plate starts flat. The output directory `outputs/optics/initial/` contains the height map in micrometers, wrapped phase in radians, PSFs and optical transfer function magnitudes. The PSF grid shows a central 30 × 30 pixel crop at each depth. Adjust `--psf-crop-radius` to change the field of view.

To inspect the [joint training run](usage.md#two-stage-training) at specific object distances, pass those distances in meters.

```bash
python tools/optics/visualize_optics.py --checkpoint outputs/end2end/joint \
  --depths-m 0.022 0.032 0.047 0.068 0.100 --output outputs/optics
python scripts/compare_cmos_images.py --checkpoint outputs/end2end/joint \
  --num-samples 5 --output outputs/cmos_compare
```

For a 3D height map, install `python -m pip install -e ".[surface]"` and add `--save-3d` to the visualization command. Use `--show-3d` for an interactive window.

## Export a learned plate

The BMP tool resamples the height map to a chosen lateral pitch and quantizes the result to 8 bits. The STL tool writes a solid mesh with a base under the relief. The following example uses a 0.2535 µm lateral pitch for the BMP and a 0.6 µm base for the mesh.

```bash
python tools/optics/export_lithography_bmp.py --checkpoint outputs/end2end/joint \
  --output outputs/lithography --unit-size-um 0.2535 \
  --resample-mode nearest --normalize-range original

python tools/optics/export_phase_plate_stl.py --run-id outputs/end2end/joint \
  --output outputs/stl --base-thickness-um 0.6 --stl-unit um
```

STL coordinates are unitless. Import the mesh using the same unit specified with `--stl-unit`. The export folders include the sampling and height information in `params.txt`.
