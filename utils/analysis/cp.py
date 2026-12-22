"""CP profile distance computation."""

import json

import numpy as np
import pandas as pd

from utils.pedcp_workflow import WorkflowPaths
from utils.project_config import load_project_config

IDS = ["fov_id", "object_id"]
WELL = ["cell_line", "Metadata_Plate", "Metadata_Well"]


def sample_cp(per_line=12, seed=42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample shared nuclei, visiting every well once before repeating wells."""
    root = WorkflowPaths(load_project_config()).cp_profiles / "report" / "processed"
    folders = sorted(p.parent for p in root.glob("*/*/profiles.npy"))
    plan = pd.read_parquet(folders[0] / "object_qc.parquet", columns=IDS + WELL).set_index(IDS)
    positions = {}
    for folder in folders:
        qc = pd.read_parquet(folder / "object_qc.parquet", columns=IDS + ["retained"])
        index = qc.loc[qc.retained].set_index(IDS).index
        positions[folder] = pd.Series(np.arange(len(index)), index=index)
    shared = pd.concat(positions, axis=1, join="inner")
    sample = plan.loc[shared.index].sample(frac=1, random_state=seed)
    if per_line is not None:
        visit = sample.groupby(WELL).cumcount()
        sample = sample.loc[visit.sort_values(kind="stable").index]
        sample = sample.groupby("cell_line").head(per_line)
    sample = sample.sort_index()
    return sample, shared.loc[sample.index]


def cosine_distance(x, y):
    """Compute the cosine distance between corresponding rows of two matrices."""
    dot = np.einsum("ij,ij->i", x, y)
    norm = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    similarity = np.divide(dot, norm, out=np.full_like(dot, np.nan, dtype=float), where=norm > 0)
    return 1 - similarity.clip(-1, 1)


def paired_scores(folder, positions):
    """Yield one source at a time; rows are sampled nuclei, columns are scores."""
    names = json.loads((folder / "features.json").read_text())
    families = pd.Index([name.split("/")[2] for name in names])
    sources = pd.read_parquet(folder / "source_qc.parquet").sort_values("source_index")
    # Processing retains the same ordered objects in each consecutive source block.
    matrix = np.load(folder / "profiles.npy", mmap_mode="r")
    blocks = matrix.reshape(len(sources), -1, len(names))
    rows = positions.to_numpy()
    ref = blocks[0, rows].astype(float)
    for source in sources.iloc[1:].itertuples():
        alt = blocks[source.source_index, rows].astype(float)
        scores = {"all": cosine_distance(ref, alt)}
        for family in families.unique():
            cols = families == family
            scores[family] = cosine_distance(ref[:, cols], alt[:, cols])
        distances = pd.DataFrame(scores, index=positions.index)
        shifts = pd.DataFrame(abs(alt - ref), index=positions.index, columns=names)
        yield source.source, distances, shifts


def single_cell_cp(sample, positions):
    """Keep one observation per paired nucleus and degradation at every resolution."""
    distances, shifts = {}, []
    for folder, rows in positions.items():
        cos, delta = {}, {}
        for source, d, z in paired_scores(folder, rows):
            cos[source] = d
            delta[source] = z
        group = (folder.parent.name, folder.name)
        distances[group] = pd.concat(cos, names=["source"])
        shifts.append(pd.concat(delta, names=["source"]))
    cosine = pd.concat(distances, axis=1, names=["compartment", "channel", "family"])
    features = pd.concat(shifts, axis=1)
    features.columns = features.columns.str.split("/", expand=True).set_names(
        ["compartment", "channel", "family", "feature"]
    )
    metadata = sample.loc[cosine.index.droplevel("source")].reset_index()
    metadata.insert(0, "source", cosine.index.get_level_values("source"))
    return metadata, cosine, features
