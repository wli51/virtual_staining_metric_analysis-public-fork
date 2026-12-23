"""Joint IQA metric and profile space distortion analysis utils."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde, spearmanr

from utils.pedcp_workflow import WorkflowPaths
from utils.project_config import load_project_config

from .cp import IDS, cosine_distance, sample_cp

SIGN = {
    "ssim": -1,
    "psnr": -1,
    "mae": 1,
    "lpips": 1,
    "dists": 1,
    "foreground_ssim": -1,
    "foreground_psnr": -1,
    "spectral_pcc": -1,
}


def metric_values(root: Path, spec: dict, i: int, index: pd.Index) -> pd.DataFrame:
    """Read one production source in nucleus order, retaining native metric directions."""
    files = [root / "shards" / f"{fid}.{i}.parquet" for fid in index.unique("fov_id")]
    fields = IDS + ["channel", "metric_name", "metric_value", "source_id"]
    parts = []
    for start in range(0, len(files), 128):
        batch = ds.dataset(files[start : start + 128], format="parquet").to_table(columns=fields)
        frame = batch.to_pandas()
        if not frame.source_id.eq(spec["sources"][i]).all():
            raise ValueError("IQA shard source mismatch")
        parts.append(
            frame.pivot(index=IDS, columns=["channel", "metric_name"], values="metric_value")
        )
    return pd.concat(parts).loc[index].replace([np.inf, -np.inf], np.nan)


def metric_losses(root: Path, spec: dict, i: int, index: pd.Index) -> pd.DataFrame:
    """Orient each metric so higher values indicate greater loss."""
    values = metric_values(root, spec, i, index)
    return values.mul(pd.Series(SIGN).loc[spec["metrics"]], axis=1, level="metric_name")


def cp_distances(positions: dict, source_id: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Compute CP profile space cosine distances from reference for a given image dataset."""
    products = np.zeros((3, len(positions)))
    groups = {}
    for folder, rows in positions.items():
        names = json.loads((folder / "features.json").read_text())
        families = pd.Index([name.split("/")[2] for name in names])
        sources = pd.read_parquet(folder / "source_qc.parquet").set_index("source_id")
        matrix = np.load(folder / "profiles.npy", mmap_mode="r").reshape(
            len(sources), -1, len(names)
        )
        ref = matrix[0, rows].astype(float)
        alt = matrix[sources.at[source_id, "source_index"], rows].astype(float)
        for total, (a, b) in zip(products, [(ref, alt), (ref, ref), (alt, alt)]):
            total += np.einsum("ij,ij->i", a, b)
        group = folder.parent.name, folder.name
        groups[*group, "all"] = cosine_distance(ref, alt)
        for family in families.unique():
            mask = families == family
            groups[*group, family] = cosine_distance(ref[:, mask], alt[:, mask])
    dot, left, right = products
    with np.errstate(invalid="ignore", divide="ignore"):
        whole = 1 - np.clip(dot / np.sqrt(left * right), -1, 1)
    distances = pd.DataFrame(groups, index=positions.index)
    distances.columns.names = ["compartment", "channel", "family"]
    return whole, distances


def morphem_distances(folder: Path, index: pd.Index, source_id: str) -> tuple[np.ndarray, dict]:
    """Compute MorphEm profile space cosine distances from reference for a given image dataset."""
    qc = pd.read_parquet(folder / "object_qc.parquet", columns=IDS + ["retained"])
    retained = qc.loc[qc.retained].set_index(IDS).index
    rows = retained.get_indexer(index)
    if (rows < 0).any():
        raise ValueError("MorphEm is missing nuclei from the common CP cohort")
    sources = pd.read_parquet(folder / "source_qc.parquet").set_index("source_id")
    names = json.loads((folder / "features.json").read_text())
    channels = pd.Index([name.split("/")[0] for name in names])
    blocks = np.load(folder / "profiles.npy", mmap_mode="r").reshape(
        len(sources), len(retained), -1
    )
    whole = np.empty(len(index))
    groups = {ch: np.empty(len(index)) for ch in channels.unique()}
    for start in range(0, len(rows), 4096):
        batch = slice(start, start + 4096)
        ref = blocks[0, rows[batch]].astype(float)
        alt = blocks[sources.at[source_id, "source_index"], rows[batch]].astype(float)
        whole[batch] = cosine_distance(ref, alt)
        for ch, values in groups.items():
            mask = channels == ch
            values[batch] = cosine_distance(ref[:, mask], alt[:, mask])
    return whole, pd.DataFrame(groups, index=index).rename_axis(columns="channel")


def joint_cp(*, bins: int | None = None, per_line: int | None = None):
    """Compute joint CP profile space metrics, optionally appending correlations of paired quantile bins."""
    return _joint("cp", bins=bins, per_line=per_line)


def joint_morphem(*, bins: int | None = None, per_line: int | None = None):
    """Compute joint MorphEm profile space metrics, optionally appending correlations of paired quantile bins."""
    return _joint("morphem", bins=bins, per_line=per_line)


def binned_corr(values: pd.DataFrame, bins: int = 20) -> pd.DataFrame:
    """Fuzzy pearson r using percentile-based bins, so computed correlations are less sensitive to jitter in the data."""

    def quantiles(frame):
        return np.ceil(frame.rank(method="average") * bins / len(frame))

    if not values.isna().any().any():
        return quantiles(values).corr(min_periods=3)

    # pandas passes only jointly finite rows to the callable, so ranks use the same pairs.
    def paired(x, y):
        return quantiles(pd.DataFrame({"x": x, "y": y})).corr().iat[0, 1]

    return values.corr(method=paired, min_periods=3)


def _joint(backend: str, *, bins: int | None = None, per_line: int | None = None):
    """Compute joint profile space metrics for the specified backend, optionally using binned correlations."""
    paths = WorkflowPaths(load_project_config())
    root = paths.reference.parent / "iqa_metrics" / "production"
    spec = json.loads((root / "run.json").read_text())

    # Load profiling data and verify consistency with the production specification.
    profiles = paths.profiling / backend
    cohort = json.loads((profiles / "run.json").read_text())["cohort"]
    if spec["profiling_cohort"] != cohort or spec["channels"] != cohort["channels"]:
        raise ValueError(f"Expected matched production {backend} and IQA runs")
    sample, positions = sample_cp(per_line=per_line)

    # Initialize containers for storing computed metrics and intermediate results.
    points, correlations, support, distortion = {}, {}, {}, []
    binned = {}
    # Iterate over each source label
    for i, source in enumerate(spec["labels"][1:], 1):
        print(source, flush=True)

        # harmonized metric (direction aligned, scaled)
        loss = metric_losses(root, spec, i, sample.index)
        sid = spec["sources"][i]

        # Compute pairwise distances for the current source depending on the backend.
        if backend == "cp":
            whole, groups = cp_distances(positions, sid)
        else:
            whole, groups = morphem_distances(
                profiles / "report/processed/joint", sample.index, sid
            )
        distortion.append(groups.mean())

        # Equal channel weights, then average the same complete nuclei within each field.
        pooled = loss.T.groupby(level="metric_name").mean().T[spec["metrics"]]
        complete = loss.notna().all(axis=1) & np.isfinite(whole)
        points[source] = pooled.assign(distance=whole).loc[complete].groupby(level="fov_id").mean()

        # Get per-cell-line and per-channel correlations and support matrices.
        for line, rows in sample.groupby("cell_line").indices.items():
            for channel in spec["channels"]:
                x = loss[channel].iloc[rows]
                y = groups.loc[:, groups.columns.get_level_values("channel") == channel].iloc[rows]
                both = pd.concat([x, y], axis=1, ignore_index=True)
                rho = both.corr(method="spearman", min_periods=3).iloc[: x.shape[1], x.shape[1] :]
                rho.index, rho.columns = x.columns, y.columns
                n = x.notna().to_numpy(dtype=int).T @ y.notna().to_numpy(dtype=int)
                correlations.setdefault((source, line), []).append(rho)
                if bins is not None:
                    # Compute binned correlations if binning is requested.
                    score = binned_corr(both, bins).iloc[: x.shape[1], x.shape[1] :]
                    score.index, score.columns = x.columns, y.columns
                    binned.setdefault((source, line), []).append(score)
                support.setdefault((source, line), []).append(
                    pd.DataFrame(n, index=x.columns, columns=y.columns)
                )

    # Assemble field-level metrics and normalize them for comparison across sources.
    fields = pd.concat(points, names=["source"])
    scores = fields[spec["metrics"]]
    fields[scores.columns] = (scores - scores.min()) / (scores.max() - scores.min())
    order = pd.concat(distortion, axis=1).mean(axis=1).sort_values(ascending=False).index

    # Helper function to assemble per-source and per-cell-line tables from collected parts.
    def assemble(parts):
        tables = {key: pd.concat(values, axis=1) for key, values in parts.items()}
        return pd.concat(tables, names=["source", "cell_line"]).loc[:, order]

    result = fields, assemble(correlations), assemble(support)
    return (*result, assemble(binned)) if bins is not None else result


def scatter_cp(fields: pd.DataFrame, seed=42, *, kde=False, profile="CP", fits=True):
    """Compare field-level trends or joint densities at fixed blur severity."""
    metrics = fields.columns.drop("distance")
    colors = np.array(
        ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#7851A9", "#333333"]
    )
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, 3, figsize=(12, 10), sharex=True, sharey=True)
    limits = fields.distance.min(), fields.distance.max()
    pad = 0.05 * np.ptp(limits)
    ylim = limits[0] - pad, limits[1] + pad
    for ax, (source, data) in zip(
        axes.flat, fields.groupby(level="source", sort=False), strict=True
    ):
        if not kde:
            x = data[metrics].to_numpy().ravel()
            y = np.repeat(data.distance.to_numpy(), len(metrics))
            idx = rng.permutation(len(x))
            ax.scatter(
                x[idx],
                y[idx],
                c=colors[idx % len(metrics)],
                s=3,
                alpha=0.16,
                linewidths=0,
                rasterized=True,
            )
        for j, metric in enumerate(metrics):
            x, y = data[[metric, "distance"]].dropna().to_numpy().T
            color = colors[j]
            if kde:
                density = gaussian_kde([x, y])
                # Integrate on a padded grid to find equal-probability contours.
                dx, dy = 3 * np.sqrt(density.covariance.diagonal())
                xx, yy = np.meshgrid(
                    np.linspace(x.min() - dx, x.max() + dx, 96),
                    np.linspace(y.min() - dy, y.max() + dy, 96),
                )
                z = density([xx.ravel(), yy.ravel()]).reshape(xx.shape)
                high = np.sort(z.ravel())[::-1]
                levels = high[np.searchsorted(high.cumsum(), np.array([0.9, 0.5]) * high.sum())]
                ax.contour(
                    xx,
                    yy,
                    z,
                    levels=levels,
                    colors=[color],
                    linewidths=[0.9, 1.5],
                    linestyles=["dashed", "solid"],
                )
            elif fits:
                ends = np.array([x.min(), x.max()])
                ax.plot(ends, np.polyval(np.polyfit(x, y, 1), ends), color=color, lw=1.5)
                ax.text(
                    0.125 + 0.25 * (j % 4),
                    1.085 - 0.055 * (j // 4),
                    f"ρ {spearmanr(x, y).statistic:+.2f}",
                    transform=ax.transAxes,
                    color=color,
                    ha="center",
                    va="center",
                    fontsize=9,
                    weight="bold",
                )
        ax.set_box_aspect(1)
        ax.set(xlim=(-0.02, 1.02), ylim=ylim, xticks=[0, 0.25, 0.5, 0.75, 1])
        ax.set_title(source.split("/")[-1].capitalize(), fontsize=11, y=1.12)
        ax.spines[["right", "top"]].set_visible(False)
    handles = [
        Line2D([], [], lw=2, color=c, label=m.replace("foreground_", "FG ").upper())
        for m, c in zip(metrics, colors)
    ]
    # Matplotlib fills legend columns first; match the two rows of coefficients.
    handles = [item for pair in zip(handles[:4], handles[4:]) for item in pair]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.supxlabel("Normalized metric loss", y=0.077, fontsize=11)
    fig.supylabel(f"Mean whole-{profile} cosine distance", x=0.015, fontsize=11)
    fig.tight_layout(rect=(0.03, 0.10, 1, 1))
    return fig


def correlation_summary(scores, fields):
    """Median over cell lines, then over whole CP groups or MorphEm channels."""
    if "family" in scores.columns.names:
        scores = scores.xs("all", level="family", axis=1)
    summary = scores.groupby(["metric_name", "source"]).median().median(axis=1).unstack()
    return summary.loc[fields.columns.drop("distance"), fields.index.unique("source")]


def plot_summaries(summaries, label):
    """Draw one or both backend summaries on the same metric and severity axes."""
    fig, axes = plt.subplots(
        1,
        len(summaries),
        figsize=(5 * len(summaries) + 2, 3.8),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    first = next(iter(summaries.values()))
    for ax, (backend, table) in zip(axes[0], summaries.items()):
        table = table.loc[first.index, first.columns]
        image = ax.imshow(table, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_title(backend)
        ax.set_xticks(range(len(table.columns)), [s.split("/")[-1] for s in table.columns])
        ax.set_yticks(range(len(table)), table.index.str.replace("foreground_", "FG ").str.upper())
        for (i, j), value in np.ndenumerate(table.to_numpy()):
            if np.isfinite(value):
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="white" if abs(value) > 0.55 else "black",
                )
    fig.colorbar(image, ax=axes[0], label=f"Median {label}")
    return fig


def correlation_maps(rho, project, *, legend="Spearman rho", output_dir=None):
    """Return heatmaps for inline display and optionally save all metric PNGs."""
    sample, positions = sample_cp(per_line=12, seed=42)
    if "family" in rho.columns.names:
        names = [
            name
            for folder in positions
            for name in json.loads((folder / "features.json").read_text())
        ]
        features = pd.DataFrame([name.split("/")[:3] for name in names], columns=rho.columns.names)
        levels = ("whole", "family", "whole_clustered", "family_clustered")
    else:
        features = rho.columns.sort_values().to_frame(index=False)
        levels = ("whole", "whole_clustered")
    cells = pd.MultiIndex.from_product(
        [rho.index.unique("source"), sample.cell_line.unique()], names=["source", "cell_line"]
    )
    metrics = list(rho.index.unique("metric_name"))
    with TemporaryDirectory() as tmp:
        (Path(tmp) / "legend.txt").write_text(legend + "\n")
        tables = {
            "cells": cells.to_frame(index=False),
            "features": features,
            "groups": rho.columns.to_frame(index=False),
        }
        for metric in metrics:
            values = rho.xs(metric, level="metric_name").loc[cells]
            tables[metric] = pd.DataFrame(values.to_numpy())
        for name, table in tables.items():
            table.to_csv(Path(tmp) / f"{name}.tsv", sep="\t", index=False, na_rep="NA")
        subprocess.run(
            [
                project / ".venv/bin/Rscript",
                "--vanilla",
                project / "utils/analysis/heatmap.R",
                *metrics,
            ],
            cwd=tmp,
            check=True,
        )
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)

        def load_png(name):
            data = (Path(tmp) / name).read_bytes()
            if output_dir is not None:
                (output_dir / name).write_bytes(data)
            return data

        return {m: [load_png(f"{m}_{level}.png") for level in levels] for m in metrics}
