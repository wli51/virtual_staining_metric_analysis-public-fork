"""Read the HF tile format without a network connection or the exporter."""

import json
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip(
    "virtual_stain_flow.datasets.ram_cache_dataset", reason="Requires training environment"
)

from datasets import Dataset, Features, Image
from PIL import Image as PILImage

from utils.vs_training import data
from utils.vs_training.__main__ import parse_args


def write_split(directory, split, well):
    pixels = np.arange(256**2, dtype=np.float32).reshape(256, 256)
    pixels[0, :2] = -2.5, 66000
    buf = BytesIO()
    PILImage.fromarray(pixels).save(buf, format="TIFF")
    images = [data.INPUT, *data.TARGETS, "mask", "nuclei_mask"]
    rows = Dataset.from_dict(
        {
            "tile_id": [f"{well}:0", f"{well}:1"],
            "well": [well] * 2,
            "plate": ["BR00143976"] * 2,
            "seeding_density": [1000] * 2,
            "cell_line": ["U2-OS"] * 2,
            "all_fluorescence_nonconstant": [False, True],
        }
    )
    features = Features({**rows.features, **{name: Image() for name in images}})
    batch = {**rows[:], **{name: [buf.getvalue()] * 2 for name in images}}
    Dataset.from_dict(batch, features=features).to_parquet(
        directory / f"{split}-00000-of-00001.parquet"
    )


def test_training_pairs(tmp_path, monkeypatch):
    directory = tmp_path / "1000" / "data"
    directory.mkdir(parents=True)
    write_split(directory, "train", "M13")
    write_split(directory, "validation", "N13")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    args = parse_args(
        ["--data-parent", str(tmp_path), "--device", "cpu", "--output", str(tmp_path)]
    )
    train, val, previews = data.make_loaders(args, tmp_path)
    assert len(train.dataset) == len(val.dataset) == 2
    assert len(previews) == 2
    x, y = next(iter(train))
    assert x.shape == (2, 1, 256, 256)
    assert x.equal(y)
    uncached, _ = data.load_splits(str(tmp_path), 1000, "IllumDNA")
    assert val.dataset[0][0].equal(uncached["validation"][0][0])
    assert val.dataset[0][0][0, 0, :2].tolist() == [0.0, 1.0]
    manifest = pd.read_csv(tmp_path / "split.csv")
    assert set(manifest[manifest.selection.str.endswith("preview")].tile_id) == {"N13:1", "M13:1"}
    info = json.loads((tmp_path / "export.json").read_text())
    assert info["crop_size"] == 256
    assert set(info["fingerprints"]) == {"train", "validation"}
    assert info["files"]["validation"] == "1000/data/validation-*.parquet"


def test_split_integrity():
    def pair(tile, well):
        row = {
            "tile_id": tile,
            "plate": "P",
            "well": well,
            "seeding_density": 1000,
            "cell_line": "U2-OS",
            "all_fluorescence_nonconstant": True,
        }
        return SimpleNamespace(metadata=pd.DataFrame([row]), indices=[0])

    pairs = {"train": pair("a", "M13"), "validation": pair("b", "M13")}
    with pytest.raises(ValueError, match="physical well"):
        data.split_metadata(pairs, 1000)
    pairs["validation"] = pair("a", "N13")
    with pytest.raises(ValueError, match="tile IDs"):
        data.split_metadata(pairs, 1000)
    with pytest.raises(ValueError, match="density"):
        data.split_metadata(pairs, 4000)
