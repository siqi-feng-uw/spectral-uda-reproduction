"""API tests with a small randomly initialised model (no download, no training)."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serving.app.main import create_app  # noqa: E402
from serving.app.predictor import Predictor  # noqa: E402
from suda.data import eval_transform  # noqa: E402
from suda.models import Classifier  # noqa: E402

CLASSES = ["bus", "taxi", "truck"]


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    torch.manual_seed(0)
    model = Classifier("mobilenet_v2", len(CLASSES), pretrained=False)
    torch.save(model.state_dict(), d / "best.pt")
    cfg = {"config": {"image_size": 64},
           "run": {"method": "suda", "backbone": "mobilenet_v2", "seed": 0, "classes": CLASSES}}
    (d / "config.json").write_text(json.dumps(cfg))
    return d


@pytest.fixture(scope="module")
def client(model_dir):
    with TestClient(create_app(str(model_dir))) as c:
        yield c


def png_bytes(size=(80, 60), color=(120, 30, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_health_ready_info(client):
    r = client.get("/health")
    assert r.json() == {"status": "ok"}
    assert r.headers["X-Served-By"]                      # replica name, used for multi-replica checks
    assert client.get("/ready").json() == {"status": "ready"}
    info = client.get("/info").json()
    assert info["classes"] == CLASSES and info["backbone"] == "mobilenet_v2" and info["image_size"] == 64


def test_predict_returns_label_and_confidence(client):
    r = client.post("/predict", files={"file": ("car.png", png_bytes(), "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label"] in CLASSES
    assert 0.0 <= body["confidence"] <= 1.0
    confs = [t["confidence"] for t in body["top_k"]]
    assert len(confs) == 3 and confs == sorted(confs, reverse=True)
    assert body["top_k"][0]["label"] == body["label"]
    assert abs(sum(confs) - 1.0) < 1e-3          # top_k covers all 3 classes here


def test_predictor_matches_eval_pipeline(model_dir):
    """Serving must preprocess exactly like evaluation in scripts/train.py."""
    pred = Predictor(model_dir)
    data = png_bytes(color=(10, 200, 90))
    out = pred.predict(data, top_k=1)
    x = eval_transform(64)(Image.open(io.BytesIO(data)).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        p = torch.softmax(pred.model(x), 1)[0]
    assert out["label"] == CLASSES[int(p.argmax())]
    assert abs(out["confidence"] - float(p.max())) < 1e-4


def test_rejects_non_image_and_empty(client):
    r = client.post("/predict", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 400
    r = client.post("/predict", files={"file": ("x.png", b"", "image/png")})
    assert r.status_code == 400


def test_rejects_large_upload(model_dir, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.001")      # ~1 KB
    with TestClient(create_app(str(model_dir))) as c:
        big = png_bytes(size=(400, 400), color=(1, 2, 3))
        big += b"\0" * 2048
        r = c.post("/predict", files={"file": ("big.png", big, "image/png")})
    assert r.status_code == 413


def test_missing_model_dir_fails_at_startup(tmp_path):
    with pytest.raises(FileNotFoundError):
        with TestClient(create_app(str(tmp_path))):
            pass


def test_temperature_from_calibration_json(model_dir, tmp_path):
    """calibration.json scales logits by 1/T: same label, confidence = softmax(z / T)."""
    import shutil
    d = tmp_path / "cal_run"
    shutil.copytree(model_dir, d)
    (d / "calibration.json").write_text(json.dumps({"temperature": 2.5, "fitted_on": "source_val"}))
    plain, cal = Predictor(model_dir), Predictor(d)
    assert plain.info()["temperature"] == 1.0 and plain.info()["calibrated_on"] is None
    assert cal.info()["temperature"] == 2.5 and cal.info()["calibrated_on"] == "source_val"
    data = png_bytes(color=(10, 200, 90))
    x = eval_transform(64)(Image.open(io.BytesIO(data)).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        p = torch.softmax(cal.model(x) / 2.5, 1)[0]
    out = cal.predict(data, top_k=1)
    assert out["label"] == plain.predict(data, top_k=1)["label"]
    assert abs(out["confidence"] - float(p.max())) < 1e-4


def test_fit_temperature_recovers_known_t():
    sys.path.insert(0, str(ROOT / "serving"))
    from calibrate import fit_temperature
    torch.manual_seed(0)
    z = torch.randn(4000, 5, dtype=torch.float64) * 3
    y = torch.distributions.Categorical(logits=z / 2.0).sample()     # labels drawn with true T = 2
    assert abs(fit_temperature(z, y) - 2.0) < 0.15


def test_temperature_never_below_one_by_default():
    """Source data that looks under-confident (true T < 1) must not raise confidence: T is clamped to 1."""
    sys.path.insert(0, str(ROOT / "serving"))
    from calibrate import constrained_temperature
    torch.manual_seed(0)
    z = torch.randn(4000, 5, dtype=torch.float64) * 3
    under = torch.distributions.Categorical(logits=z / 0.5).sample()     # true T = 0.5
    t, t_free = constrained_temperature(z, under)
    assert t == 1.0 and t_free < 0.7
    over = torch.distributions.Categorical(logits=z / 2.0).sample()      # true T = 2 -> kept
    t, t_free = constrained_temperature(z, over)
    assert t == t_free and abs(t - 2.0) < 0.15


@pytest.fixture
def restore_torch_threads():
    n = torch.get_num_threads()
    yield
    torch.set_num_threads(n)


def test_torch_num_threads_env(model_dir, monkeypatch, restore_torch_threads):
    from serving.app import main as m
    monkeypatch.setenv("TORCH_NUM_THREADS", "2")
    with TestClient(create_app(str(model_dir))) as c:
        assert c.get("/info").json()["torch_num_threads"] == 2   # /info runs in a worker thread
        assert c.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")}).status_code == 200
    monkeypatch.setenv("TORCH_NUM_THREADS", "auto")
    assert m.torch_threads_from_env() is None
    monkeypatch.delenv("TORCH_NUM_THREADS")
    assert m.torch_threads_from_env() == m.DEFAULT_TORCH_THREADS
    for bad in ["0", "-1", "two"]:
        monkeypatch.setenv("TORCH_NUM_THREADS", bad)
        with pytest.raises(ValueError):
            m.torch_threads_from_env()
