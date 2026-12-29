# DeepOptics for miniature monocular endoscopes

**[A deep optics framework for single-frame absolute depth estimation in miniature monocular endoscopes](https://doi.org/10.1016/j.optlastec.2026.117530)**

Junhao Wang, Shucong Yin, Pengcheng Cao, Fang Chen, Hongen Liao, Jianyu Hua, Tianqi Huang<br>
*Optics & Laser Technology*, **210** (2027), 117530

[Paper](https://doi.org/10.1016/j.optlastec.2026.117530) · [BibTeX](docs/paper.bib) · [Training and inference](docs/usage.md) · [Optics tools](docs/optics.md) · [Registration](registration/README.md)

DeepOptics learns a phase plate and a depth reconstruction network together. The plate shapes how light from different distances spreads across the RGB sensor. A U-Net uses those optical cues to estimate absolute depth from a single frame.

![Simulated point spread functions at seven object distances for red, green and blue light](docs/assets/psf_grid.png)

*How depth changes the sensor response.* Each column shows one object distance. Rows correspond to red, green and blue wavelengths. This [simulation](docs/optics.md) uses a flat initial plate and the default lens. Each crop is normalized independently to show its shape.

## Quick start

Run the following commands from a shell with Python 3.10 or newer. The example runs on CPU.

```bash
git clone https://github.com/MingX1ao/Deep_Optics_for_Monocular_Endoscopic_Tasks.git
cd Deep_Optics_for_Monocular_Endoscopic_Tasks
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/quickstart.py
```

The [example](examples/quickstart.py) creates 32 × 32 synthetic scenes, pretrains the plate, jointly trains the optics and U-Net, and evaluates two held-out frames. It uses a reduced optical grid and a short training schedule to illustrate the workflow.

Look in `outputs/demo/<timestamp>/` for the loss curves, simulated sensor images, depth predictions and `metrics.csv`. The [comparison plot](docs/assets/comparison.png) shows the simulated RGB frame alongside the reference and predicted depths in millimeters.

## Using DeepOptics

| Goal | Where to start |
| --- | --- |
| Train the phase plate and reconstruction network | [Two-stage training](docs/usage.md#two-stage-training) |
| Estimate depth from a captured RGB frame | [Single-frame inference](docs/usage.md#single-frame-inference) |
| Simulate the sensor and evaluate depth | [Simulation and evaluation](docs/usage.md#simulation-and-evaluation) |
| Inspect the optics or export a phase plate for fabrication | [Optics tools](docs/optics.md) |
| Align tracked camera poses with a 3D model | [Registration](registration/README.md) |

**Simulation** uses RGB and scene depth to form an image on the virtual sensor. **Reconstruction** takes only the resulting RGB frame. For a physical endoscope with its phase plate in place, use `--reconstruction-only` to skip the simulator.

The [optical model](deepoptics/optics), [networks](deepoptics/models) and [training loop](deepoptics/training) form the `deepoptics` package. Run [scripts](scripts) and [tools](tools) from the repository root with the [YAML configurations](configs).

## Citation

If you use this work, please cite the paper. [Download BibTeX](docs/paper.bib) or use [CITATION.cff](CITATION.cff).

```bibtex
@article{wang2027deepoptics,
  title   = {A deep optics framework for single-frame absolute depth estimation in miniature monocular endoscopes},
  author  = {Wang, Junhao and Yin, Shucong and Cao, Pengcheng and Chen, Fang and Liao, Hongen and Hua, Jianyu and Huang, Tianqi},
  journal = {Optics \& Laser Technology},
  volume  = {210},
  pages   = {117530},
  year    = {2027},
  doi     = {10.1016/j.optlastec.2026.117530},
  url     = {https://doi.org/10.1016/j.optlastec.2026.117530}
}
```

## License

Copyright © 2026 SJTU IT3D Lab. Released under the [MIT License](LICENSE).
