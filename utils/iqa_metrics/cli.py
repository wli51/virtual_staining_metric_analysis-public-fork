"""Evaluate paired IQA on the exact saved profiling crops."""

import argparse
from pathlib import Path

from utils.profiling import recipe


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fov-iqa", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help=__doc__)
    run.add_argument("--config")
    run.add_argument("--reference")
    sources = run.add_mutually_exclusive_group()
    sources.add_argument("--variants", nargs="+")
    sources.add_argument("--degradations", nargs="+", default=list(recipe.DEGRADATIONS))
    run.add_argument("--degradation-root")
    run.add_argument("--profiling-root", type=Path, help="Shared cohort directory, not a backend")
    run.add_argument("--channels", nargs="+", default=list(recipe.CHANNELS))
    run.add_argument("--metrics", nargs="+", default=["all"], help="all or selected IQA names")
    run.add_argument("--output-root", "--output", dest="output", type=Path)
    run.add_argument(
        "--run-name", default="production", help="Subdirectory under configured IQA output"
    )
    run.add_argument("--workers", type=int, help="FOV readers (default: config pedcp.workers)")
    run.add_argument("--threads-per-worker", type=int, default=1)
    run.add_argument("--device", default="cuda")
    run.add_argument("--batch-size", type=int, default=36, help="Object/channel pairs per batch")
    run.add_argument(
        "--limit-fovs", type=int, help="Debug subset of the saved cohort; never resample"
    )
    run.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.run_name in ("", ".", "..") or "/" in args.run_name or "\\" in args.run_name:
        parser.error("--run-name must be a single directory name")
    for name in ("workers", "threads_per_worker", "batch_size", "limit_fovs"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")

    from utils.pedcp_workflow import WorkflowPaths
    from utils.profiling.cli import inputs
    from utils.project_config import load_project_config

    from .metrics import METRICS
    from .runner import run_metrics

    if args.metrics == ["all"]:
        args.metrics = list(METRICS)
    if len(set(args.metrics)) != len(args.metrics) or set(args.metrics) - set(METRICS):
        parser.error(f"Select distinct metrics from {', '.join(METRICS)}")
    paths = WorkflowPaths(load_project_config(args.config))
    base = Path(args.reference).resolve().parent if args.reference else paths.reference.parent
    args.profiling_root = (args.profiling_root or base / "profiling" / "production").resolve()
    args.output = (args.output or paths.reference.parent / "iqa_metrics" / args.run_name).resolve()
    collections, labels = inputs(args)
    run_metrics(args, collections, labels)
