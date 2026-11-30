"""Dataset construction and weather synthesis (numpy/PIL only)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_dataset  # noqa: E402
from suda.weather import apply_weather, sample_params  # noqa: E402

CLASSES = ["bus", "suv", "taxi"]


@pytest.fixture
def raw_dir(tmp_path):
    rng = np.random.default_rng(0)
    for c in CLASSES:
        d = tmp_path / "raw" / c
        d.mkdir(parents=True)
        for i in range(20):
            Image.fromarray((rng.random((60, 80, 3)) * 255).astype("uint8")).save(d / f"{c}{i}.jpg")
    return tmp_path / "raw"


def test_split_counts_sum_and_nonempty():
    for n in range(4, 60):
        c = build_dataset.split_counts(n, [0.45, 0.10, 0.25, 0.20])
        assert sum(c) == n and min(c) >= 1


def test_build_is_disjoint_unlabeled_and_reproducible(raw_dir, tmp_path):
    out1, out2 = tmp_path / "p1", tmp_path / "p2"
    m1 = build_dataset.build(build_dataset.parse_args(["--raw_dir", str(raw_dir), "--out_dir", str(out1)]))
    build_dataset.build(build_dataset.parse_args(["--raw_dir", str(raw_dir), "--out_dir", str(out2)]))

    assert m1["classes"] == CLASSES
    assert sum(m1["totals"].values()) == 60
    # target_train is flat: no class folders, so labels cannot leak into training
    assert not any(p.is_dir() for p in (out1 / "target_train").iterdir())
    # every original image lands in exactly one split
    names = [p.name for p in out1.rglob("*.jpg")]
    assert len(names) == len(set(names)) == 60
    # same seed -> identical split
    assert sorted(p.name for p in (out1 / "target_test").rglob("*.jpg")) == \
           sorted(p.name for p in (out2 / "target_test").rglob("*.jpg"))
    assert json.loads((out1 / "manifest.json").read_text())["seed"] == 0


def test_weather_changes_image_and_stays_in_range():
    rng = np.random.default_rng(0)
    img = rng.random((50, 70, 3)).astype(np.float32)
    for preset in ("cloudy", "fog"):
        out = apply_weather(img, sample_params(preset, rng))
        assert out.shape == img.shape and out.min() >= 0 and out.max() <= 1
        assert out.std() < img.std()          # haze lowers contrast
        assert np.abs(out - img).mean() > 0.02


def test_unknown_preset_rejected():
    with pytest.raises(ValueError):
        sample_params("snow", np.random.default_rng(0))
