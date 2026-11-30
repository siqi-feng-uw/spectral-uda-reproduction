"""End-to-end smoke test: tiny fake dataset, 2 training steps per method."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import build_dataset  # noqa: E402
import train  # noqa: E402


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("smoke")
    rng = np.random.default_rng(0)
    for c in ["bus", "suv", "taxi"]:
        d = tmp / "raw" / c
        d.mkdir(parents=True)
        for i in range(16):
            Image.fromarray((rng.random((48, 64, 3)) * 255).astype("uint8")).save(d / f"{i}.jpg")
    out = tmp / "processed"
    build_dataset.build(build_dataset.parse_args(["--raw_dir", str(tmp / "raw"), "--out_dir", str(out)]))
    return out


@pytest.mark.parametrize("method", ["baseline", "fda", "suda"])
def test_train_runs_and_writes_metrics(method, data_dir, tmp_path):
    train.main(["--config", str(ROOT / "configs/default.yaml"), "--method", method,
                "--backbone", "resnet18", "--no_pretrained", "--data_dir", str(data_dir),
                "--epochs", "1", "--max_steps", "2", "--batch_size", "4", "--num_workers", "0",
                "--image_size", "64", "--device", "cpu", "--out_root", str(tmp_path)])
    run = next(tmp_path.iterdir())
    m = json.loads((run / "metrics.json").read_text())
    assert 0 <= m["target_test"]["accuracy"] <= 1
    assert len(m["target_test"]["confusion_matrix"]) == 3
    assert (run / "best.pt").exists() and (run / "confusion_target.png").exists()
    if method == "suda":
        assert m["extra_params"] > 0
