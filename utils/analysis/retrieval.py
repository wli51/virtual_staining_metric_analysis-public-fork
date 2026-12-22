"""Well-level cosine similarity based retrieval across production blur/degradation levels."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from utils.pedcp_workflow import WorkflowPaths
from utils.project_config import load_project_config

from .cp import IDS, sample_cp

WELL = ["Metadata_Plate", "Metadata_Well"]
TARGETS = ["Cell line", "Seeding density", "Cell line + density"]


def well_average(meta):
    """Return well metadata and a sparse nucleus-to-well averaging matrix."""
    wells = meta.groupby(WELL).agg(
        cell_line=("cell_line", "first"),
        seeding_density=("seeding_density", "first"),
        nuclei=("object_id", "size"),
        fovs=("fov_id", "nunique"),
    )
    # Each FOV contributes 1 / (# FOVs in its well), split evenly among its nuclei.
    wid = wells.index.get_indexer(pd.MultiIndex.from_frame(meta[WELL]))
    counts = meta.groupby("fov_id").object_id.transform("size").to_numpy()
    weights = 1 / (counts * wells.fovs.to_numpy()[wid])
    average = csr_matrix((weights, (wid, np.arange(len(meta)))), shape=(len(wells), len(meta)))
    return wells.reset_index(), average


def unit(x):
    """Normalize vectors to unit length along the last axis."""
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Undefined well cosine: zero or nonfinite profile")
    return x / norm


def well_profiles(*, per_line: int | None = None):
    """Return aligned metadata, blur sigmas and unit descriptors (level × well × feature)."""
    paths = WorkflowPaths(load_project_config())
    _, positions = sample_cp(per_line=per_line)
    root = paths.morphem_profiles / "report/processed/joint"
    qc = pd.read_parquet(root / "object_qc.parquet")
    retained = qc.loc[qc.retained].set_index(IDS)
    positions = positions.loc[positions.index.isin(retained.index)]
    rows = retained.index.get_indexer(positions.index)
    wells, average = well_average(retained.iloc[rows].reset_index())

    sources = pd.read_parquet(root / "source_qc.parquet").sort_values("source_index")
    sigma = [0.0]
    for label in sources.source.iloc[1:]:
        spec = json.loads((paths.degradations / label / "collection.json").read_text())
        sigma.append(spec["transform"]["parameters"]["sigma_px"])

    def aggregate(folder, indices):
        lookup = pd.read_parquet(folder / "source_qc.parquet").set_index("source_id")
        order = lookup.loc[sources.source_id, "source_index"]
        matrix = np.load(folder / "profiles.npy", mmap_mode="r")
        blocks = matrix.reshape(len(lookup), -1, matrix.shape[1])
        return np.stack([average @ blocks[i, indices] for i in order])

    cp = [unit(aggregate(folder, pos.to_numpy())) for folder, pos in positions.items()]
    morph = aggregate(root, rows)
    channels = pd.Index(json.loads((root / "features.json").read_text())).str.split("/").str[0]
    groups = [unit(morph[..., channels == ch]) for ch in channels.unique()]
    profiles = {
        "CP": unit(np.concatenate(cp, axis=-1)),
        "MorphEm": unit(np.concatenate(groups, axis=-1)),
    }
    return wells, np.asarray(sigma), profiles


def retrieval_map(wells, sigma, profiles, seed=42):
    """Average full-ranking AP over eligible queries, not plate means."""
    rng = np.random.default_rng(seed)
    parts = []
    for indices in wells.groupby("Metadata_Plate").indices.values():
        # Shuffle gallery order once per plate to break exact ties consistently.
        idx = rng.permutation(indices)
        n = len(idx) - 1
        if n < 1:
            continue
        lines = wells.cell_line.to_numpy()[idx]
        densities = wells.seeding_density.to_numpy()[idx]
        line = lines[:, None] == lines
        density = densities[:, None] == densities
        relevant = np.stack([line, density, line & density]) & ~np.eye(n + 1, dtype=bool)
        positives = relevant.sum(axis=-1)
        ranks = np.arange(1, n + 1)
        # Average expected precision over ranks, conditional on a positive at each rank.
        h = (1 / ranks).mean()
        chance = h + (1 - h) * (positives - 1) / max(n - 1, 1)
        eligible = positives > 0
        for backend, cube in profiles.items():
            levels = cube[:, idx]
            for q, query in zip(sigma, levels):
                for g, gallery in zip(sigma, levels):
                    similarity = query @ gallery.T
                    np.fill_diagonal(similarity, -np.inf)
                    order = np.argsort(-similarity, axis=1, kind="stable")[:, :n]
                    hits = np.take_along_axis(relevant, order[None], axis=-1)
                    precision = hits.cumsum(axis=-1) / ranks
                    ap = (hits * precision).sum(axis=-1) / positives.clip(min=1)
                    for i, target in enumerate(TARGETS):
                        keep = eligible[i]
                        parts.append(
                            (
                                backend,
                                target,
                                q,
                                g,
                                keep.sum(),
                                ap[i, keep].sum(),
                                chance[i, keep].sum(),
                            )
                        )
    keys = ["backend", "target", "query_sigma", "gallery_sigma"]
    scores = pd.DataFrame(parts, columns=keys + ["eligible", "mAP", "random_mAP"])
    scores = scores.groupby(keys, as_index=False).sum()
    for name in ("mAP", "random_mAP"):
        scores[name] /= scores.eligible.replace(0, np.nan)
    return scores


def _plot_strips(scores):
    """Plot retrieval performance as strip plots for each target."""
    targets = [target for target in TARGETS if scores.target.eq(target).any()]
    n = len(targets)
    fig, axes = plt.subplots(1, n, figsize=(4 * n + 1, 4.5), sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    gap = (scores.query_sigma - scores.gallery_sigma).abs()
    for ax, target in zip(axes, targets):
        panel = scores.loc[scores.target == target]
        ax.axhline(panel.random_mAP.iloc[0], ls="--", color=".45", zorder=0)
        for backend, shift, marker in [("CP", -0.19, "o"), ("MorphEm", 0.19, "^")]:
            data = panel.loc[panel.backend == backend]
            same = data.query_sigma == data.gallery_sigma
            offset = np.random.default_rng(42).uniform(-0.12, 0.12, len(data))
            image = ax.scatter(
                (~same).astype(int) + shift + offset - 0.035,
                data.mAP,
                marker=marker,
                c=gap.loc[data.index],
                cmap="cividis",
                vmin=0,
                vmax=gap.max(),
                edgecolor="white",
                lw=0.4,
                s=30,
            )
            ax.plot([], [], marker, color=".25", label=backend)
            for x, mask in enumerate([same, ~same]):
                lo, mid, hi = data.loc[mask, "mAP"].quantile([0.25, 0.5, 0.75])
                center = x + shift + 0.14
                ax.vlines(center, lo, hi, color="black", lw=2)
                ax.plot(center, mid, "kD", ms=5)
        ax.set(
            title=target,
            xticks=[0, 1],
            xticklabels=["Same level", "Different levels"],
            xlim=(-0.5, 1.5),
            ylim=(-0.02, 1.02),
        )
    axes[0].set_ylabel("mAP")
    axes[n // 2].legend(loc="upper center", ncols=2, frameon=False)
    fig.colorbar(image, ax=axes, shrink=0.8, label="Blur gap |Δσ| (px)")
    return fig


def plot_retrieval(scores, *, jitter=False):
    """Compare both backends on identical axes, one column per relevance target."""
    if jitter:
        return _plot_strips(scores)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    for row, backend in zip(axes, ["CP", "MorphEm"]):
        for ax, target in zip(row, TARGETS):
            data = scores.loc[(scores.backend == backend) & (scores.target == target)]
            ax.set_title(f"{backend} · {target}")
            matrix = data.pivot(index="query_sigma", columns="gallery_sigma", values="mAP")
            image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
            ticks = [f"{s:.2f}" if s else "Ref" for s in matrix.index]
            ax.set(
                xticks=range(len(ticks)),
                yticks=range(len(ticks)),
                xticklabels=ticks,
                yticklabels=ticks,
                xlabel="Gallery σ (px)",
                ylabel="Query σ (px)",
            )
            for (i, j), value in np.ndenumerate(matrix.to_numpy()):
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black" if value > 0.55 else "white",
                )
    fig.colorbar(image, ax=axes, shrink=0.8, label="mAP")
    return fig
