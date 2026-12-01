"""Concurrent inference must give the same outputs as sequential inference.

Background (serving/README.md, "Thread count"): on the Linux arm64 PyTorch 2.8 build, concurrent
requests with torch threads > 1 and oneDNN on corrupted memory / produced NaN, which sequential
tests never showed. These tests send many different images at once from a thread pool (the same
way FastAPI runs the sync /predict handler) and compare every class probability with a sequential
reference computed first.

Small randomly initialised model, no GPU, no real data, a few seconds on CPU.
"""
from __future__ import annotations

import io
import json
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serving.app.main import create_app  # noqa: E402
from serving.app.predictor import Predictor  # noqa: E402
from suda.models import Classifier  # noqa: E402

CLASSES = [f"c{i}" for i in range(10)]
N_IMAGES, REPEATS, WORKERS = 24, 4, 16
LINUX_ARM64 = platform.system() == "Linux" and platform.machine() in ("aarch64", "arm64")


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("run_conc")
    torch.manual_seed(0)
    model = Classifier("mobilenet_v2", len(CLASSES), pretrained=False)
    # With random weights and the default BN running stats (mean 0, var 1) the activations shrink
    # to ~1e-9 by the last layer, so every image gets the same output and a mix-up between
    # concurrent requests could not be detected. Estimate the BN stats from a few random batches.
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.momentum = None          # cumulative average
            m.reset_running_stats()
    model.train()
    with torch.no_grad():
        for _ in range(4):
            model(torch.rand(16, 3, 96, 96))
    model.eval()
    torch.save(model.state_dict(), d / "best.pt")
    cfg = {"config": {"image_size": 96},
           "run": {"method": "suda", "backbone": "mobilenet_v2", "seed": 0, "classes": CLASSES}}
    (d / "config.json").write_text(json.dumps(cfg))
    return d


@pytest.fixture(scope="module")
def images() -> list[bytes]:
    rng = np.random.default_rng(0)
    out = []
    for i in range(N_IMAGES):
        arr = rng.integers(0, 256, size=(90 + i, 120 - i, 3), dtype=np.uint8)   # different sizes too
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        out.append(buf.getvalue())
    return out


@pytest.fixture
def restore_torch_threads():
    n = torch.get_num_threads()
    yield
    torch.set_num_threads(n)


def probs(result: dict) -> dict[str, float]:
    return {t["label"]: t["confidence"] for t in result["top_k"]}


def assert_same(ref: dict, got: dict, where: str):
    assert got["label"] == ref["label"], f"{where}: label {got['label']} != sequential {ref['label']}"
    p, q = probs(ref), probs(got)
    assert p.keys() == q.keys()
    for k in p:
        assert np.isfinite(q[k]), f"{where}: non-finite probability for {k}"
        # The API rounds to 4 decimals; allow one rounding step of numerical noise.
        assert abs(p[k] - q[k]) <= 1.01e-4, f"{where}: p({k}) {q[k]} != sequential {p[k]}"


THREAD_SETTINGS = [
    1,  # the deployed default
    pytest.param(2, marks=pytest.mark.skipif(
        LINUX_ARM64, reason="known PyTorch 2.8 + oneDNN memory corruption on Linux arm64 (README)")),
]


@pytest.mark.parametrize("num_threads", THREAD_SETTINGS)
def test_predictor_concurrent_equals_sequential(model_dir, images, num_threads, restore_torch_threads):
    pred = Predictor(model_dir, num_threads=num_threads)
    k = len(CLASSES)
    reference = [pred.predict(b, top_k=k) for b in images]
    # Outputs must differ between images, otherwise the test could not detect mixed-up results.
    assert len({r["label"] for r in reference}) >= 3, "model outputs barely depend on the input"

    jobs = [i for _ in range(REPEATS) for i in range(N_IMAGES)]
    with ThreadPoolExecutor(WORKERS) as ex:
        results = list(ex.map(lambda i: (i, pred.predict(images[i], top_k=k)), jobs))
    assert len(results) == len(jobs)
    for i, got in results:
        assert_same(reference[i], got, f"threads={num_threads} image {i}")


@pytest.mark.parametrize("num_threads", THREAD_SETTINGS)
def test_http_concurrent_equals_sequential(model_dir, images, num_threads, monkeypatch, restore_torch_threads):
    """Same check through the FastAPI app, so the thread pool that serves /predict is exercised."""
    monkeypatch.setenv("TORCH_NUM_THREADS", str(num_threads))
    monkeypatch.setenv("TOP_K", str(len(CLASSES)))
    with TestClient(create_app(str(model_dir))) as client:
        assert client.get("/info").json()["torch_num_threads"] == num_threads

        def post(i: int) -> dict:
            r = client.post("/predict", files={"file": (f"{i}.png", images[i], "image/png")})
            assert r.status_code == 200, r.text
            return r.json()

        reference = [post(i) for i in range(N_IMAGES)]
        jobs = [i for _ in range(REPEATS) for i in range(N_IMAGES)]
        with ThreadPoolExecutor(WORKERS) as ex:
            results = list(ex.map(lambda i: (i, post(i)), jobs))
    for i, got in results:
        assert_same(reference[i], got, f"HTTP threads={num_threads} image {i}")
