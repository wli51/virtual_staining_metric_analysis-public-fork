"""MorphEm distance computation, similar to CP analysis."""

import json

import numpy as np
import pandas as pd

from utils.pedcp_workflow import WorkflowPaths
from utils.project_config import load_project_config

from .cp import IDS, cosine_distance


def single_cell_morphem(sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute MorphEm distances and shifts for single-cell data."""
    root = WorkflowPaths(load_project_config()).morphem_profiles / "report" / "processed" / "joint"
    objects = pd.read_parquet(root / "object_qc.parquet", columns=IDS + ["retained"])
    index = objects.loc[objects.retained].set_index(IDS).index
    rows = index.get_indexer(sample.index)
    if (rows < 0).any():
        raise ValueError("MorphEm is missing nuclei from the CP sample")

    names = json.loads((root / "features.json").read_text())
    columns = pd.Index(names).str.split("/", expand=True).set_names(["channel", "feature"])
    channels = columns.get_level_values("channel")
    stats = pd.read_parquet(root / "feature_qc.parquet").set_index("name")
    scale = stats.loc[names, "std"].to_numpy()
    valid = np.isfinite(scale) & (scale > 0)

    # The joint report concatenates unscaled channel embeddings in source-major order.
    sources = pd.read_parquet(root / "source_qc.parquet").sort_values("source_index")
    matrix = np.load(root / "profiles.npy", mmap_mode="r")
    blocks = matrix.reshape(len(sources), len(index), len(names))
    ref = blocks[0, rows].astype(float)
    distances, shifts = {}, {}
    for source in sources.iloc[1:].itertuples():
        alt = blocks[source.source_index, rows].astype(float)
        scores = {}
        for channel in channels.unique():
            mask = channels == channel
            scores[channel] = cosine_distance(ref[:, mask], alt[:, mask])
        distances[source.source] = pd.DataFrame(scores, index=sample.index)
        shifts[source.source] = pd.DataFrame(
            abs(alt[:, valid] - ref[:, valid]) / scale[valid],
            index=sample.index,
            columns=columns[valid],
        )

    cosine = pd.concat(distances, names=["source"]).rename_axis(columns="channel")
    delta = pd.concat(shifts, names=["source"])
    cells = sample.loc[cosine.index.droplevel("source")].reset_index()
    cells.insert(0, "source", cosine.index.get_level_values("source"))
    return cells, cosine, delta
