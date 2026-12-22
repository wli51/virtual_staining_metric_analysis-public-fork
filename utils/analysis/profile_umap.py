"""Plot matched profile embeddings with one legend per annotation."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba_array

from utils.analysis.cp import IDS, WELL, sample_cp
from utils.fov_ingestion.writer import digest
from utils.pedcp_workflow import WorkflowPaths
from utils.profiling import recipe
from utils.profiling.report import embed
from utils.project_config import load_project_config


def _sampled_block(folder, indices, rows, n_sources):
    matrix = np.load(folder / "profiles.npy", mmap_mode="r")
    width = len(json.loads((folder / "features.json").read_text()))
    count, remainder = divmod(len(matrix), n_sources)
    if remainder or matrix.shape[1] != width:
        raise ValueError(f"Unexpected profile shape in {folder}")
    offsets = (np.arange(n_sources)[:, None] * count + np.asarray(indices)).ravel()
    metadata = pd.read_parquet(folder / "profiles.parquet", columns=list(rows))
    pd.testing.assert_frame_equal(metadata.iloc[offsets].reset_index(drop=True), rows)
    return matrix[offsets]


def joint_umaps(results, *, per_line=500, seed=42, refresh=False):
    """Fit or reuse separate pooled embeddings for the same matched nuclei."""
    sample, positions = sample_cp(per_line=per_line, seed=seed)
    morph = WorkflowPaths(load_project_config()).morphem_profiles / "report/processed/joint"
    objects = pd.read_parquet(morph / "object_qc.parquet").query("retained").set_index(IDS)
    pd.testing.assert_frame_equal(objects.loc[sample.index, WELL], sample)
    morph_rows = objects.index.get_indexer(sample.index)
    sources = pd.read_parquet(morph / "source_qc.parquet").sort_values("source_index")
    meta = sample.join(objects.seeding_density).reset_index()
    rows = sources[["source_id", "source", "is_reference"]].merge(meta, how="cross")
    if rows.duplicated(IDS + ["source_id"]).any() or rows.isna().any().any():
        raise ValueError("Expected unique nucleus-source pairs with complete metadata")
    print(
        f"{len(sample):,} nuclei · {sample.cell_line.nunique()} cell lines · "
        f"{sample.groupby(WELL).ngroups} wells · {len(sources)} sources"
    )

    xy = ["UMAP1", "UMAP2"]
    embeddings = {}
    for backend, groups in [("CP", positions), ("MorphEm", {morph: morph_rows})]:
        folder = results / backend.lower()
        folder.mkdir(parents=True, exist_ok=True)
        cache, settings = folder / "coordinates.parquet", folder / "settings.json"
        files = ("profiles.npy", "profiles.parquet", "features.json")
        inputs = [group / name for group in groups for name in files]
        config = {
            "sample": digest(rows.to_json()),
            "seed": recipe.SEED,
            "variance": recipe.PCA_VARIANCE,
            "neighbors": recipe.UMAP_NEIGHBORS,
            "min_dist": recipe.UMAP_MIN_DIST,
            "inputs": [[str(p), p.stat().st_mtime_ns] for p in inputs],
        }
        if (
            not refresh
            and cache.exists()
            and settings.exists()
            and json.loads(settings.read_text()) == config
        ):
            saved = pd.read_parquet(cache)
            if saved[list(rows)].equals(rows) and np.isfinite(saved[xy]).all().all():
                print(f"{backend}: reused {len(saved):,} coordinates")
                embeddings[backend] = saved
                continue

        matrix = np.hstack(
            [
                _sampled_block(group, indices, rows, len(sources))
                for group, indices in groups.items()
            ]
        )
        if not np.isfinite(matrix).all():
            raise ValueError(f"Nonfinite {backend} features")
        coordinates = rows.copy()
        coordinates[xy] = embed(matrix, recipe.SEED, backend)
        coordinates.to_parquet(cache, index=False)
        settings.write_text(json.dumps(config, indent=2))
        embeddings[backend] = coordinates
        del matrix
    return embeddings


def plot_umap(embeddings, views, path):
    nrows, ncols = len(embeddings), len(views)
    margin = 0.18 + 0.21 * max((len(levels) + 2) // 3 for _, levels, _ in views.values())
    width, height = 4.2 * ncols + 0.5, 4 * nrows + margin + 0.35
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, figsize=(width, height))
    fig.subplots_adjust(
        left=0.4 / width,
        right=0.99,
        top=1 - 0.35 / height,
        bottom=margin / height,
        wspace=0.035,
        hspace=0.035,
    )
    for i, (backend, data) in enumerate(embeddings.items()):
        axes[i, 0].set_ylabel(backend, fontsize=13, labelpad=7)
        order = np.random.default_rng(recipe.SEED).permutation(len(data))
        x, y = data[["UMAP1", "UMAP2"]].to_numpy()[order].T
        for ax, (key, (title, levels, colors)) in zip(axes[i], views.items()):
            codes = pd.Categorical(data[key], categories=levels).codes
            if (codes < 0).any():
                raise ValueError(f"Missing {key} annotation")
            ax.scatter(
                x,
                y,
                c=to_rgba_array(colors)[codes[order]],
                s=1.4,
                alpha=0.65,
                linewidths=0,
                rasterized=True,
            )
            ax.set(aspect="equal", adjustable="datalim", xticks=[], yticks=[], frame_on=True)
            ax.margins(0.02)
            ax.spines[["top", "right"]].set_visible(False)
            axes_lines = ax.spines[["bottom", "left"]]
            axes_lines.set_visible(True)
            axes_lines.set_color("#38434d")
            axes_lines.set_linewidth(1)
            if i == 0:
                ax.set_title(title, loc="left", fontsize=13, weight="normal", pad=5)
            if i == nrows - 1:
                for value, color in zip(levels, colors):
                    label = (
                        f"{int(value):,}" if key == "seeding_density" else str(value).split("/")[-1]
                    )
                    ax.scatter([], [], color=color, s=32, label=label)
                ax.legend(
                    loc="upper center",
                    bbox_to_anchor=(0.5, 0),
                    ncols=3,
                    frameon=False,
                    fontsize=9,
                    handletextpad=0.2,
                    columnspacing=1,
                    borderaxespad=0.25,
                )
    for ext in (".png", ".pdf"):
        fig.savefig(path.with_suffix(ext), dpi=400, facecolor="white")
    plt.close(fig)


def export_umaps(embeddings, project, results):
    """Export the shared comparison, individual panels and platemap supplement."""
    rows = embeddings["CP"]
    keys = ["source_id", "fov_id", "object_id", "Metadata_Plate"]
    pd.testing.assert_frame_equal(rows[keys], embeddings["MorphEm"][keys])
    densities = sorted(rows.seeding_density.unique(), key=int)
    sources = rows.source.unique()
    blur = plt.cm.inferno(np.linspace(0.82, 0.15, len(sources) - 1))
    panels = {
        "cell_line": ("Cell line", sorted(rows.cell_line.unique()), plt.cm.tab20.colors),
        "seeding_density": (
            "Seeding density",
            densities,
            plt.cm.viridis(np.linspace(0.1, 0.88, len(densities))),
        ),
        "source": ("Gaussian blur", sources, ["#008b91", *blur]),
    }
    plot_umap(embeddings, panels, results / "umap_joint")
    for backend, data in embeddings.items():
        folder = results / backend.lower()
        plot_umap({backend: data}, panels, folder / "umap_joint")
        for key, view in panels.items():
            plot_umap({backend: data}, {key: view}, folder / f"umap_{key}")

    barcode = pd.read_csv(project / "metadata/Barcode_platemap_pilot_data.csv", index_col="barcode")
    platemap = rows.Metadata_Plate.map(barcode.platemap_file)
    if platemap.isna().any():
        raise ValueError("Missing plate barcode in the platemap lookup")
    annotated = {name: data.assign(platemap=platemap) for name, data in embeddings.items()}
    views = {"platemap": ("Platemap", sorted(platemap.unique()), plt.cm.tab10.colors)}
    plot_umap(annotated, views, results / "umap_platemap")
