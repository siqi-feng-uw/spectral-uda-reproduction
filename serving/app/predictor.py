"""Load one trained run (best.pt + config.json written by scripts/train.py) and classify images.

The model directory is any run folder, e.g. runs_fog/suda_mobilenet_v2_s0/. Backbone, class
names and image size are read from its config.json, so serving never hard-codes them.
If the folder also has calibration.json (written by serving/calibrate.py), logits are divided by
its temperature before softmax. That changes confidences only, never the predicted label.
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from suda.data import eval_transform  # noqa: E402  same preprocessing as evaluation
from suda.models import Classifier  # noqa: E402


class InvalidImage(ValueError):
    """The uploaded bytes are not a readable image."""


class Predictor:
    def __init__(self, model_dir: str | Path, device: str = "cpu", num_threads: int | None = None):
        # torch.set_num_threads is process-wide; set it once here, before the first forward pass.
        # None keeps PyTorch's default (one thread per visible CPU core).
        if num_threads is not None:
            if num_threads < 1:
                raise ValueError(f"num_threads must be >= 1, got {num_threads}")
            torch.set_num_threads(num_threads)
        self.model_dir = Path(model_dir)
        cfg_path, weights_path = self.model_dir / "config.json", self.model_dir / "best.pt"
        for p in (cfg_path, weights_path):
            if not p.is_file():
                raise FileNotFoundError(f"{p} not found (MODEL_DIR must be a run folder from scripts/train.py)")

        cfg = json.loads(cfg_path.read_text())
        run = cfg["run"]
        self.classes: list[str] = list(run["classes"])
        self.backbone: str = run["backbone"]
        self.method: str = run["method"]
        self.seed: int = run["seed"]
        self.image_size: int = int(cfg["config"]["image_size"])
        self.device = torch.device(device)

        # pretrained=False: the weights come from best.pt, nothing is downloaded.
        model = Classifier(self.backbone, len(self.classes), pretrained=False)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        self.model = model.to(self.device).eval()
        self.transform = eval_transform(self.image_size)

        cal_path = self.model_dir / "calibration.json"
        self.temperature: float = 1.0
        self.calibrated_on: str | None = None
        if cal_path.is_file():
            cal = json.loads(cal_path.read_text())
            self.temperature = float(cal["temperature"])
            self.calibrated_on = cal.get("fitted_on")
            if not self.temperature > 0:
                raise ValueError(f"invalid temperature {self.temperature} in {cal_path}")

    def info(self) -> dict:
        return {"model_dir": str(self.model_dir), "backbone": self.backbone, "method": self.method,
                "seed": self.seed, "classes": self.classes, "image_size": self.image_size,
                "device": str(self.device), "torch_num_threads": torch.get_num_threads(),
                "temperature": self.temperature,
                "calibrated_on": self.calibrated_on}

    @staticmethod
    def decode(data: bytes) -> Image.Image:
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
            raise InvalidImage(f"cannot decode image: {e}") from e
        return img.convert("RGB")

    @torch.inference_mode()
    def predict(self, data: bytes, top_k: int = 3) -> dict:
        t0 = time.perf_counter()
        x = self.transform(self.decode(data)).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x).float() / self.temperature, dim=1)[0].cpu()
        k = max(1, min(top_k, len(self.classes)))
        conf, idx = probs.topk(k)
        top = [{"label": self.classes[i], "confidence": round(float(c), 4)} for c, i in zip(conf, idx.tolist())]
        return {"label": top[0]["label"], "confidence": top[0]["confidence"], "top_k": top,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
