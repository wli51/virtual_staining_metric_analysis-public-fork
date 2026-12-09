# Object-attributed degradation IQA

Compare the completed PedCP90 reference collection with the **same six Gaussian
blur datasets used by profiling**, using the saved profiling sampling plan.
No source TIFF/outline mounts, segmentation, or new subsampling are needed.

## Run

Use the existing project environment (including Torch/TorchMetrics and OME-Arrow).
The shell launcher accepts the same `PYTHON` override as the profiling launcher.

```bash
bash 3.degradation_metric_eval/run.sh --dry-run
bash 3.degradation_metric_eval/run.sh

# Unofficial SSIM-only run; no LPIPS/DISTS weights are loaded or downloaded.
bash 3.degradation_metric_eval/unofficial_ssim.sh
# Quicker smoke test: first two saved FOVs, all six blurs. Use a separate output.
bash 3.degradation_metric_eval/unofficial_ssim.sh --limit-fovs 2 --output-root /tmp/iqa-smoke
```

Equivalent CLI: `python -m utils.iqa_metrics run` (or `fov-iqa` after reinstalling
the editable package).
Defaults come from the same project configuration:

- Reference: `<large_output_root>/pedcp90/reference`.
- Degradations: `<large_output_root>/pedcp90/degradation/full/gaussian_blur/`.
- Frozen cohort: `<large_output_root>/pedcp90/profiling/production/`.
- IQA output: `<large_output_root>/pedcp90/iqa_metrics/production/`.
- Device: `cuda`, with FP32 and TF32 disabled, as in MorphEm. Explicitly use
  `--device cpu` if CUDA is unavailable; there is no silent CPU fallback.
- Workers: `pedcp.workers` (currently 16); threads per worker: 1.
- Channels: IllumAGP, IllumDNA, IllumER, IllumMito, IllumRNA.
- Metrics: SSIM, PSNR, MAE, LPIPS, DISTS, foreground SSIM and foreground PSNR.

Override with `--config`, `--reference`, `--degradation-root`, `--profiling-root`,
`--output-root`, `--channels`, `--metrics`, `--device`, `--workers`,
`--threads-per-worker`, or `--batch-size` (36 object/channel pairs by default,
matching the existing metric specification).
`--variants` accepts explicit
completed collections; `--degradations` accepts production families.
Selected
sources/channels must belong to the frozen profiling cohort.
A missing or changed
cohort is an error, **never a trigger to resample**.
`--limit-fovs` takes a
deterministic subset of that cohort; it does not choose new objects.

The unofficial script writes to `<large_output_root>/pedcp90/iqa_metrics/unofficial_ssim/`
by default, honoring `--config`; override via `IQA_PILOT_OUTPUT` or `--output-root`.
`--run-name` selects a different subdirectory under the configured IQA output.
An explicit `--reference` does not change the configured output location.
The script does not limit objects, channels, or blur levels unless requested.

All Parquet shards, sampling plans, manifests, and completion markers stay under
the configured large-output root by default.
As in the other analysis directories,
`3.degradation_metric_eval/results/` is reserved for copies of preliminary report
visualizations only, not data artifacts.
IQA currently produces no report plots,
so nothing is copied there.
Existing outputs from earlier runs are not moved.

## What a score means

Each score uses **exactly the saved 128×128 nucleus-centered crop** and the same
`object_id` (nucleus), `matched_cell_id`, FOV, and coordinates as MorphEm.
These
identities come from the same subsampled nuclei/cell masks; collection validation
requires fixed reference mask identities, dimensions, and exact image pairing.
The crop includes background and potentially neighboring cells, just as MorphEm
does: these are **crop-level scores attributed to nuclei**, not isolated-cell or
segmentation-masked metrics.
Multiple nuclei may share a matched cell.

Intensities are float32 raw values divided by 65535, with `data_range=1`.
There is no per-crop min/max normalization, MorphEm instance normalization,
resizing, clipping, or metric-score normalization.
LPIPS/DISTS replicate each
single channel to RGB.
Foreground metrics preserve the earlier helper semantics:
per-crop Otsu foreground from the reference, not the nucleus/cell segmentation.
PSNR may legitimately be `+inf` for identical crops and foreground scores may be
`NaN` for empty foreground; both remain in the output.

## Outputs and joins

- `run.json`: source fingerprints, full profiling cohort identity, evaluated plan
  digest, metric names, normalization, batch/device settings, package versions.
- `sampling_plan.parquet`: exact evaluated anchors and biological metadata.
- `shards/<fov_id>.<source_index>.parquet`: Zstd-compressed long-form scores, one
  row per **nucleus × degraded source × channel × metric**. Source indices start
  at 1 (0 is the reference used as the target, not evaluated against itself).
- `_SUCCESS`: written only when all shards are complete and source fingerprints
  remain unchanged.

Each score row contains all sampling-plan fields, plus `channel`, `source_id`
(collection fingerprint), `source` (readable blur label), `reference_source_id`,
`metric_name`, and `metric_value`.
Join profiling rows using
`(object_id, source_id)` and select the corresponding channel/group; `matched_cell_id`
is retained for cell-level analyses.
Profiling QC may drop objects independently
per feature group; IQA retains the original sampled cohort.

Read the scores with `pd.read_parquet(output_root / "shards")`.
No giant merged
file or in-memory accumulation is needed.
Atomic per-FOV/source writes allow an
interrupted run to resume without rescoring completed shards.
Changed sources,
cohort, metric selection, batch size, device or package versions require a fresh
output root.
Reader/thread counts may change on resume.
An output directory lock
prevents concurrent writers.

## Simple performance choices

One inference process owns the GPU and loads each selected network once.
Bounded
threaded FOV readers overlap OME-Arrow reads with inference, crop before retaining
prefetched data, and read each reference only once per unfinished FOV.
All selected
metrics share device batches.
Reader memory scales with workers × selected
objects × channels × sources × crop area; reduce `--workers` on RAM-limited hosts.
For SSIM alone, try `--batch-size 128` or `256` in a fresh output directory if GPU
memory allows.
Reduce it for perceptual metrics if necessary.
No additional
metric package, mixed precision, or multi-process GPU duplication is introduced.
