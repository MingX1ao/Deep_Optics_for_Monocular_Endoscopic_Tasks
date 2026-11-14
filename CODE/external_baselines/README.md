# External baseline comparison

The entry point is `CODE/scripts/run_external_baselines.py`. It evaluates the
released PRISM, EndoOmni and EndoStreamDepth checkpoints on `1012_without`, then
fine-tunes each independently for five epochs with seeds **42, 3407, 2024, 2025,
7777**. The fixed data split is shared by all methods and all seeds:

- Training: `dataset/1012_test/1012_without/trainset`, 2363 frames, episodes 0–5.
- Test: `dataset/1012_test/1012_without/testset`, 457 frames, episodes 6 and 8.

No phase-plate images are used. The external methods use their native RGB input
and pretrained architecture; PRISM additionally uses its released frozen shading
generator. This is supervised fine-tuning on our registered depth data, rather
than a reproduction of each paper's original self-supervised training pipeline.

## Run

From the project root, first check paths, pairings and split separation without
loading any models:

```bash
/home/WangJH/miniforge3/envs/deepoptics/bin/python \
  CODE/scripts/run_external_baselines.py --plan-only
```

Check checkpoint compatibility, one test frame and one training update for each
seed in each external environment:

```bash
/home/WangJH/miniforge3/envs/deepoptics/bin/python \
  CODE/scripts/run_external_baselines.py --dry-run --devices cuda:0
```

Run the complete comparison:

```bash
/home/WangJH/miniforge3/envs/deepoptics/bin/python \
  CODE/scripts/run_external_baselines.py \
  --devices cuda:0 --run-id 1012_without_five_seeds
```

Methods run sequentially, each in its own interpreter process. PRISM and
EndoOmni use `/home/WangJH/miniforge3/envs/deepoptics/bin/python`; EndoStreamDepth
uses `/home/WangJH/miniforge3/envs/endostreamdepth/bin/python`. Override these
with `--deepoptics-python` and `--endostreamdepth-python`. Dependencies must
already be installed; the runner never installs them. For one method only, use
`--methods prism`, `--methods endoomni`, or `--methods endostreamdepth`.

Repeated invocations need a new `--run-id`; existing experiment directories are
never overwritten. A method failure is recorded in `status.json` and its log;
the launcher continues with other requested methods and preserves their results.
The launcher exits unsuccessfully if any method failed. A method's log can be
followed with `tail -f outputs/external_baselines/<run-id>/<method>.log`.

## Protocol

1. Reload the exact same original checkpoint for every seed, without reusing
   another seed's fine-tuned weights. Infer the EndoOmni backbone from the
   checkpoint (the supplied `EndoOmni_s.pt` is ViT-S).
2. Evaluate zero-shot on the fixed test split before calibration or training.
3. By default there is **no scale calibration** between zero-shot and training.
   Optionally, for relative-depth PRISM and EndoOmni, pass
   `--calibration-frames 32` to fit a **fixed scalar** from
   32 evenly spaced training frames: take each frame's median GT/prediction
   ratio, then the geometric mean of those ratios. This scalar resolves the
   ambiguity of their native units for supervised metric-depth fine-tuning.
   Record its value and the exact training sample IDs in `calibration.json`.
   It is stored as the model's `depth_scale` buffer, not a new learned head.
   The default `--calibration-frames 0` disables this stage. This fitted scalar is
   **not** applied to the preceding zero-shot results. EndoStreamDepth uses its
   native metric output and receives no fitted scalar.
4. Fine-tune all depth-network parameters with Adam, `lr=1e-5`,
   `weight_decay=1e-6`, gradient clipping 1.0 and valid-pixel Smooth L1 loss on
   log depth in metres, following the phase-plate ablation's supervised loss.
   PRISM's shading generator remains frozen; its pose/edge branches are not
   involved in supervised depth fine-tuning. Its 4-channel depth input is kept.
5. Evaluate after each of five epochs. The final result always uses epoch 5;
   test metrics never select a checkpoint. The fixed scalar plus final depth
   weights together define the fine-tuned relative model if calibration is enabled.

Both zero-shot and every fine-tuned epoch report two explicitly separate
evaluation protocols:

- `native_scale`: no per-test-image alignment. **Before training calibration,
  PRISM/EndoOmni zero-shot values have arbitrary native scale and are not calibrated
  physical-depth accuracy.** Fine-tuning learns the metric scale through the
  supervised loss; if requested, the train-fitted scalar is also included.
  EndoStreamDepth always converts the native C3VD head's mm to m.
- `per_image_median`: use each test image's valid GT median to align predicted
  depth before computing metrics. This is an oracle scale-aligned evaluation of
  shape, not metric-depth performance. Ratios are recorded per image. Test GT
  never enters optimization or the fixed training calibration.

RGB is loaded as `[0,1]`, with native model resizing (PRISM 288×288; DINO models
518×518). DINO inputs receive ImageNet normalization. PRISM's generated shading
retains the upstream `[0,255]` convention and encoder normalization. The native
PRISM sigmoid is converted with the original `disp_to_depth(..., 0.1, 100.0)`;
EndoOmni's native output is inverse depth. Inverse depth is resized back to the
original image resolution before inversion. Predictions and GT are compared at
the original 400×400 data resolution.

GT `.npy` data is in mm and converted to m with `--depth-unit-scale 1e-3`.
Validity is `finite & depth > 0 & depth < 0.2 m`, matching the ablation dataset.
Invalid predictions cause an error rather than silently shrinking the GT mask.
Metrics use `tmp/evaluate_effects.py::compute_depth_metrics` and report AbsRel,
SqRel, RMSE, RMSElog and a1/a2/a3; depth-dependent metrics are in mm units.
Metrics are first computed per frame, then averaged equally over frames.
Predictions are saved in metres. `per_image_median` ratios in the CSV reproduce
aligned predictions from the saved `native_scale` arrays.

## Streaming method

EndoStreamDepth retains the released Mamba modules and temporal state. At test
time it processes one frame at a time in original source order; a new episode
or a gap in source frame indices resets the state. The state is also reset at
every evaluation and seed boundary.

Training shuffles contiguous clips of up to five frames. Clips never cross
episodes or frame-index gaps, and the final shorter clips are retained. Each
clip starts with a fresh state; frames stay in order. Gradients are detached
between frames (truncated BPTT of one frame), with one backward pass per frame
and one optimizer update per clip, to bound ViT-L activation memory. This is
an explicit adaptation for this supervised comparison; it is not the original
paper's complete multiscale/temporal loss. Model inference calls the upstream
feature extraction and C3VD depth head directly, avoiding plotting, distributed
barriers and test-GT-dependent code in the upstream high-level `forward`.

Default precision is bf16 on CUDA (fp32 on CPU), batch size 2 for single-frame
methods, batch size 1 for streaming clips. Specify `--precision fp32` or
`--precision fp16` to change it. The streaming model needs CUDA/Triton. Seeded
loaders/workers and deterministic settings improve reproducibility, but some
CUDA kernels can remain nondeterministic; the recorded seeds do not guarantee
bit-identical GPU outputs.

## Outputs

```text
outputs/external_baselines/<run-id>/
  config.json                   # Full settings, seeds, split hashes, protocol
  status.json                   # Per-method process exit status
  prism.log / endoomni.log / endostreamdepth.log
  per_seed_results.csv          # Every seed, zero-shot + every epoch, both protocols
  aggregate_results.csv         # Mean/std for each method/stage/epoch/protocol
  aggregate_results.json        # Same aggregates; sample std uses ddof=1
  prism_shading_cache/           # Frozen generator outputs shared across seeds
  <method>/
    provenance.json             # Package versions, GPU, checkpoint SHA256 hashes
    seed_<seed>/
      provenance.json
      calibration.json
      summary.json
      training_history.csv
      latest.pt                 # Final epoch weights, scale, optimizer and RNG state
      zero_shot/
        metrics.json
        per_frame_metrics.csv
        predictions/*.npy
      epoch_001/ ... epoch_005/
        metrics.json
        per_frame_metrics.csv
        predictions/*.npy       # Default: final epoch only
```

Aggregate CSVs include completed seeds only; `n_seeds` and the actual seed list
make partial runs explicit. Sample std is blank/null for a single seed. The
zero-shot results are recorded per seed even though deterministic pretrained
inference should give the same predictions. `latest.pt` is replaced each epoch;
enable `--save-every-checkpoint` for separate epoch checkpoint files (ViT-L +
Adam checkpoints are large). Use `--save-predictions all` for arrays at every
epoch, or `--save-predictions none` to save space.

`--max-train-samples`, `--max-test-samples`, `--input-size` and `--seeds` can
reduce a smoke test. Such runs retain these settings in `config.json` and are
not the full comparison. A dry run does not save training checkpoints and its
results are excluded from aggregate comparison files.
