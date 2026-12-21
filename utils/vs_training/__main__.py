"""Train one U2-OS model for a single density and fluorescence channel."""

import argparse
import fcntl
import json
import os
import random
from pathlib import Path
from tempfile import mkdtemp

import mlflow
import numpy as np
import torch
from virtual_stain_flow.vsf_logging.MlflowLogger import MlflowLogger

from utils.pedcp_data_integration.recipe import TRAIN_DENSITIES
from utils.project_config import load_project_config

from .data import DIVISOR, INPUT, SIZE, SOURCE, TARGETS, make_loaders
from .trainer import DEFAULTS, make_trainer


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=DEFAULTS, default="unext")
    parser.add_argument("--density", type=int, choices=TRAIN_DENSITIES, default=1000)
    parser.add_argument("--target-channel", choices=TARGETS, default="IllumDNA")
    parser.add_argument("--loss", choices=("msssim", "l1"), default="msssim")
    parser.add_argument("--data-parent", default=SOURCE, help="HF bucket or local density parent")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--smoke", action="store_true", help="One epoch on up to 64/16 train/validation tiles"
    )
    args = parser.parse_args(argv)
    batch, args.lr = DEFAULTS[args.model]
    if args.batch_size is None:
        args.batch_size = batch
    if min(args.batch_size, args.epochs) < 1:
        parser.error("Batch size and epochs must be positive")
    if args.output is None:
        args.output = load_project_config(args.config).large_output_root / "pedcp_train"
    args.output = args.output.expanduser().resolve()
    args.experiment = "pedcp_train_smoke" if args.smoke else "pedcp_train"
    args.plot_every = 1 if args.smoke else 5
    args.checkpoint_every = 1 if args.smoke else 25
    if args.smoke:
        args.epochs = 1
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu for a local smoke run.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    tf32 = args.device == "cuda" and args.model == "unext"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cudnn.benchmark = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")

    name = f"{args.model}_{args.target_channel}_{args.density}_s{args.seed}_{args.epochs}ep"
    if args.loss == "msssim":
        name += "_msssim"
    manifests = args.output / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    manifest = Path(mkdtemp(prefix=f"{name}-", dir=manifests))
    print(f"{name} using {args.data_parent} · {manifest}", flush=True)
    train, validation, callbacks = make_loaders(args, manifest)
    trainer = make_trainer(args, train, validation)

    tags = dict(
        vars(args),
        run_name=name,
        channel=args.target_channel,
        confluence=args.density,
        input_channel=INPUT,
        normalization_divisor=DIVISOR,
        crop_size=SIZE,
        augmentation="monai",
        num_workers=0,
        tf32=tf32,
        torch_version=torch.__version__,
        gpu=torch.cuda.get_device_name() if args.device == "cuda" else "none",
        reconstruction_loss="L1+MSSSIM" if args.loss == "msssim" else "L1",
        dataset_id=f"pedcp90-train/{args.density}",
        dataset_root=f"{args.data_parent}/{args.density}",
        manifest_dir=manifest,
        train_tiles=len(train.dataset),
        val_tiles=len(validation.dataset),
        split_method="upstream_parquet",
        heldout_usage="validation-and-best-model-selection",
    )
    tags = {key: str(value) for key, value in tags.items() if value is not None}
    (manifest / "run.json").write_text(json.dumps(tags, indent=2) + "\n")

    store = args.output / "mlruns"
    store.mkdir(exist_ok=True)
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(store.as_uri())
    # Concurrent jobs may start the same experiment for the first time.
    with (args.output / ".experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        mlflow.set_experiment(args.experiment)
    logger = MlflowLogger(
        name="logger",
        tracking_uri=store.as_uri(),
        experiment_name=args.experiment,
        run_name=name,
        tags=tags,
        callbacks=callbacks,
        save_model_at_train_end=True,
        save_best_model=True,
        save_model_every_n_epochs=args.checkpoint_every,
    )
    try:
        trainer.train(logger=logger, epochs=args.epochs)
    except BaseException:
        if mlflow.active_run() is not None:
            mlflow.end_run(status="FAILED")
        raise


if __name__ == "__main__":
    main()
