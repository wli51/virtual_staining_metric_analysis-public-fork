"""Render bulk and nucleus-level profile heatmaps with a shared R renderer."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


def profile_maps(
    profiles: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    project: Path,
    output_dir: Path,
    *,
    morphem: pd.DataFrame | None = None,
):
    """Export every PNG, returning paths and row/column identities in display order."""
    cells, cosine, delta = profiles
    tables = {
        "cells": cells,
        "groups": cosine.columns.to_frame(index=False),
        "features": delta.columns.to_frame(index=False),
        "cosine": pd.DataFrame(cosine.to_numpy()),
        "delta": pd.DataFrame(delta.to_numpy()),
    }
    if morphem is not None:
        # Match source, FOV and nucleus before R uses the CP cell-line annotations.
        tables["morphem"] = morphem.loc[cosine.index].reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    plots, orders = {}, {}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, table in tables.items():
            table.to_csv(root / f"{name}.tsv", sep="\t", index=False, na_rep="NA")
        subprocess.run(
            [project / ".venv/bin/Rscript", "--vanilla", project / "utils/analysis/heatmap.R"],
            cwd=root,
            check=True,
        )
        for png in root.glob("*.png"):
            name = png.stem
            plots[name] = output_dir / png.name
            plots[name].write_bytes(png.read_bytes())
            orders[name] = {
                axis: pd.read_csv(root / f"{name}_{axis}.tsv", sep="\t")
                for axis in ("rows", "columns")
            }
    return plots, orders
