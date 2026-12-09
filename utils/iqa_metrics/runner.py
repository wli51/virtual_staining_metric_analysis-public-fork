"""Bounded parallel FOV loading, single-device inference, and resumable Parquet shards."""

import fcntl
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from utils.fov_ingestion.writer import digest
from utils.profiling import recipe
from utils.profiling.progress import stage
from utils.profiling.runner import check, save_json, validate

from .metrics import BatchEvaluator


def load_plan(root, sources, channels, limit=None):
    """Require the frozen profiling cohort; never silently select different masks."""
    cohort = json.loads((root / "cohort.json").read_text())
    plan = pd.read_parquet(root / "sampling_plan.parquet")
    if cohort.get("format") != "dense-v1" or cohort.get("crop_size") != recipe.CROP_SIZE:
        raise ValueError("Expected a current dense-v1 profiling cohort with 128-pixel crops")
    if digest(plan.to_json()) != cohort.get("plan_digest"):
        raise ValueError("Profiling sampling plan changed")
    if sources[0].fingerprint != cohort["sources"][0] or any(
        s.fingerprint not in cohort["sources"] for s in sources[1:]
    ):
        raise ValueError("IQA sources must belong to the saved profiling cohort")
    if set(channels) - set(cohort["channels"]):
        raise ValueError("IQA channels must belong to the saved profiling cohort")
    fields = ["fov_id", "object_id", "matched_cell_id", "y0", "x0", "y1", "x1"]
    if plan.empty or plan[fields].isna().any().any() or plan.object_id.duplicated().any():
        raise ValueError("Invalid or duplicate profiling anchors")
    ids = sorted(plan.fov_id.unique())
    # Validate the entire cohort even when a pilot evaluates only its first FOVs.
    validate(sources, ids, channels)
    geometry = sources[0].fovs.set_index("fov_id")
    bounds = plan[["y0", "x0", "y1", "x1"]].to_numpy()
    if (
        not np.equal(bounds, np.floor(bounds)).all()
        or (bounds < 0).any()
        or not (plan.y1 - plan.y0).eq(recipe.CROP_SIZE).all()
        or not (plan.x1 - plan.x0).eq(recipe.CROP_SIZE).all()
        or (plan.y1 > plan.fov_id.map(geometry.height)).any()
        or (plan.x1 > plan.fov_id.map(geometry.width)).any()
    ):
        raise ValueError("Invalid profiling crop bounds")
    if limit is not None:
        plan = plan.loc[plan.fov_id.isin(ids[:limit])].reset_index(drop=True)
    return cohort, plan


def read_crops(source, fid, anchors, channels):
    """Read each plane once and retain only the exact MorphEm crop, without rescaling it."""
    planes = source.read_fov(fid, channels=channels, include_masks=False)
    dims = source.fovs.set_index("fov_id").loc[fid, ["height", "width"]]
    crops = []
    for channel in channels:
        image = planes["intensity", channel]
        if image.shape != tuple(dims):
            raise ValueError(f"{fid}: unexpected image dimensions")
        crops.append(np.stack([image[r.y0 : r.y1, r.x0 : r.x1] for r in anchors.itertuples()]))
    return np.stack(crops, axis=1).astype(np.float32) / np.float32(65535)


def load_field(task, sources, channels):
    fid, anchors, pending = task
    reference = read_crops(sources[0], fid, anchors, channels)
    variants = [(i, read_crops(sources[i], fid, anchors, channels)) for i in pending]
    return fid, anchors, reference, variants


def prefetched(tasks, sources, channels, workers):
    """At most one loaded FOV per worker; no unbounded queue of image arrays."""
    if workers == 1:
        for task in tasks:
            yield load_field(task, sources, channels)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        iterator = iter(tasks)
        pending = deque()
        for _ in range(min(workers, len(tasks))):
            pending.append(pool.submit(load_field, next(iterator), sources, channels))
        while pending:
            yield pending.popleft().result()
            task = next(iterator, None)
            if task is not None:
                pending.append(pool.submit(load_field, task, sources, channels))


def result_frame(anchors, channels, scores, source, label, reference):
    """Long-form rows directly join profiling on object_id and source_id."""
    frame = anchors.loc[anchors.index.repeat(len(channels))].reset_index(drop=True)
    frame["channel"] = np.tile(channels, len(anchors))
    frame["source_id"] = source.fingerprint
    frame["source"] = label
    frame["reference_source_id"] = reference.fingerprint
    blocks = []
    for name, values in scores.items():
        block = frame.copy()
        block["metric_name"] = name
        block["metric_value"] = values.reshape(-1)
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def run_metrics(args, sources, labels):
    if len(sources) < 2:
        raise ValueError("Select at least one degraded source")
    root = args.output
    for protected in [args.profiling_root, *(s.root for s in sources)]:
        if root.is_relative_to(protected) or protected.is_relative_to(root):
            raise ValueError("Keep IQA outputs separate from profiling and image collections")
    cohort, plan = load_plan(args.profiling_root, sources, args.channels, args.limit_fovs)
    spec = {
        "format": "object-iqa-v1",
        "profiling_cohort": cohort,
        "plan_digest": digest(plan.to_json()),
        "sources": [s.fingerprint for s in sources],
        "labels": labels,
        "channels": list(args.channels),
        "metrics": list(args.metrics),
        "normalization_divisor": 65535,
        "foreground": "per-crop reference Otsu (not segmentation masks)",
        "device": args.device,
        "batch_size": args.batch_size,
        "versions": {name: version(name) for name in ("torch", "torchmetrics", "torchvision")},
    }
    check(root / "run.json", spec)
    print(
        f"[iqa] {plan.fov_id.nunique():,} FOVs | {len(plan):,} saved nuclei | "
        f"{len(sources) - 1} variants × {len(args.channels)} channels × {len(args.metrics)} metrics | "
        f"{args.device} | {args.workers} readers",
        flush=True,
    )
    if args.dry_run:
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(root / "run.json", spec)
        if not (root / "run.json").exists() and any(
            p.name != ".pipeline.lock" for p in root.iterdir()
        ):
            raise ValueError("Choose an empty output directory for a new run")
        save_json(root / "run.json", spec)
        plan.to_parquet(root / "sampling_plan.parquet", index=False, compression="zstd")
        shards = root / "shards"
        shards.mkdir(exist_ok=True)
        marker = root / "_SUCCESS"
        marker.unlink(missing_ok=True)
        tasks = []
        for fid, anchors in plan.groupby("fov_id", sort=True):
            pending = [
                i for i in range(1, len(sources)) if not (shards / f"{fid}.{i}.parquet").exists()
            ]
            if pending:
                tasks.append((fid, anchors, pending))
        if tasks:
            torch.set_num_threads(args.threads_per_worker)
            evaluator = BatchEvaluator(args.metrics, device=args.device, batch_size=args.batch_size)
            with (
                threadpool_limits(args.threads_per_worker),
                stage("iqa", "Evaluating crops") as update,
            ):
                for n, (fid, anchors, reference, variants) in enumerate(
                    prefetched(tasks, sources, args.channels, args.workers), 1
                ):
                    for i, degraded in variants:
                        scores = evaluator(degraded, reference)
                        frame = result_frame(
                            anchors, args.channels, scores, sources[i], labels[i], sources[0]
                        )
                        path = shards / f"{fid}.{i}.parquet"
                        tmp = path.with_suffix(".tmp")
                        frame.to_parquet(tmp, index=False, compression="zstd")
                        tmp.replace(path)
                    update(f"{n:,}/{len(tasks):,} FOVs", announce=True)
        if any((s.root / "_SUCCESS").read_text().strip() != s.fingerprint for s in sources):
            raise ValueError("Input changed during evaluation")
        marker.write_text(digest(spec))
        print(f"[iqa] Saved {shards}", flush=True)
