"""Read the original whole-well splits and cache one channel pair at a time."""

import json

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from monai.transforms import Compose, EnsureTyped, RandFlipd, RandRotate90d
from torch.utils.data import DataLoader
from virtual_stain_flow.datasets import HuggingFaceImageDataset, MonaiAdapter
from virtual_stain_flow.datasets.ram_cache_dataset import RAMCacheDataset
from virtual_stain_flow.transforms.normalizations import MaxScaleNormalize
from virtual_stain_flow.vsf_logging.callbacks.PlotCallback import PlotPredictionCallback

from utils.pedcp_data_integration.recipe import TRAIN_CELL_LINE

SOURCE = "buckets/wli51/pedcp90-train"
INPUT = "IllumBrightfield"
TARGETS = ("IllumDNA", "IllumRNA", "IllumMito", "IllumAGP", "IllumER")
SPLITS = ("train", "validation")
DIVISOR = 65535
SIZE = 256


def load_splits(source, density, target):
    """Load the cached huggingface dataset splits for the specified source, density, and target channel."""
    files = {s: f"{density}/data/{s}-*.parquet" for s in SPLITS}
    raw = load_dataset(source, data_files=files)
    pairs = {}
    for split in SPLITS:
        pairs[split] = HuggingFaceImageDataset(
            raw[split],
            image_columns=[INPUT, *TARGETS],
            mask_columns=["mask", "nuclei_mask"],
            input_channel_keys=[INPUT],
            target_channel_keys=[target],
            transforms=[MaxScaleNormalize(DIVISOR)],
        )
    return pairs, {
        "files": files,
        "fingerprints": {split: raw[split]._fingerprint for split in SPLITS},
    }


def split_metadata(pairs, density):
    """Check full membership before selecting previews or smoke subsets."""
    frames = {}
    for split, dataset in pairs.items():
        frame = dataset.metadata
        required = [
            "tile_id",
            "plate",
            "well",
            "cell_line",
            "seeding_density",
            "all_fluorescence_nonconstant",
        ]
        if frame.empty or frame[required].isna().any().any():
            raise ValueError(f"{split}: missing training metadata")
        if (
            not frame.cell_line.eq(TRAIN_CELL_LINE).all()
            or not frame.seeding_density.eq(density).all()
        ):
            raise ValueError(f"{split}: expected {TRAIN_CELL_LINE} at density {density}")
        if not pd.api.types.is_bool_dtype(frame.all_fluorescence_nonconstant):
            raise ValueError(f"{split}: expected boolean preview eligibility")
        frames[split] = frame.assign(selection=split, root_row=dataset.indices)
    all_rows = pd.concat(frames.values(), ignore_index=True)
    if all_rows.tile_id.duplicated().any():
        raise ValueError("Training and validation require unique tile IDs")
    if all_rows.groupby(["plate", "well"]).selection.nunique().gt(1).any():
        raise ValueError("Training and validation share a physical well")
    if len(frames["validation"][["plate", "well"]].drop_duplicates()) != 1:
        raise ValueError("Expected a single validation well per density")
    return frames


def augmentation(seed):
    """Create an augmentation transform with the specified random seed."""
    keys = ["input", "target"]
    transform = Compose(
        [
            EnsureTyped(keys=keys),
            RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
            RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
            RandRotate90d(keys=keys, prob=0.5, max_k=3),
        ]
    )
    return transform.set_random_state(seed=seed)


def make_loaders(args, manifest):
    """Create data loaders for training and validation based on the provided arguments and manifest."""
    pairs, provenance = load_splits(args.data_parent, args.density, args.target_channel)
    frames = split_metadata(pairs, args.density)
    records = list(frames.values())
    cached, callbacks = {}, []
    seeds = np.random.SeedSequence(args.seed).spawn(2)
    for split, preview_seed in zip(SPLITS, seeds, strict=True):
        dataset, frame = pairs[split], frames[split]
        indices = None
        if args.smoke:
            count = min(len(dataset), 64 if split == "train" else 16)
            indices = (
                np.random.default_rng(args.seed).choice(len(dataset), count, replace=False).tolist()
            )
            records.append(frame.iloc[indices].assign(selection=f"{split}_smoke"))
        cache = RAMCacheDataset.from_dataset(dataset, indices=indices)
        if cache.inputs.shape[1:] != (1, SIZE, SIZE) or cache.targets.shape != cache.inputs.shape:
            raise ValueError(f"{split}: expected single-channel {SIZE} × {SIZE} tiles")
        cached[split] = cache

        # Preview eligibility never filters the training or validation loader.
        pool = np.flatnonzero(frame.all_fluorescence_nonconstant)
        if len(pool):
            chosen = np.random.default_rng(preview_seed).choice(
                pool, min(5, len(pool)), replace=False
            )
            records.append(frame.iloc[chosen].assign(selection=f"{split}_preview"))
            callbacks.append(
                PlotPredictionCallback(
                    name=f"plot_callback_{split}",
                    tag="plot_train_predictions"
                    if split == "train"
                    else "plot_heldout_predictions",
                    dataset=RAMCacheDataset.from_dataset(dataset, indices=chosen.tolist()),
                    indices=list(range(len(chosen))),
                    plot_metrics=[torch.nn.L1Loss()],
                    every_n_epochs=args.plot_every,
                    input_scaling="independent",
                    target_scaling="joint",
                    wspace=0.025,
                    hspace=0.05,
                    show_plot=False,
                    compact_save=True,
                )
            )

    pd.concat(records, ignore_index=True).to_csv(manifest / "split.csv", index=False)
    info = dict(
        source=args.data_parent,
        **provenance,
        dataset_id=f"pedcp90-train/{args.density}",
        crop_size=SIZE,
        normalization_divisor=DIVISOR,
    )
    (manifest / "export.json").write_text(json.dumps(info, indent=2) + "\n")
    options = {"batch_size": args.batch_size, "num_workers": 0, "pin_memory": args.device == "cuda"}
    train = DataLoader(
        MonaiAdapter(cached["train"], transform=augmentation(args.seed)),
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        **options,
    )
    validation = DataLoader(cached["validation"], shuffle=False, **options)
    return train, validation, callbacks
