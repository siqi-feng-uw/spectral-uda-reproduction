"""Write a randomly initialised run folder (best.pt + config.json) for smoke tests of the service.

    python serving/make_dummy_model.py OUT_DIR [--image_size 96]

Used by CI to start the Docker image without real weights or data. The predictions are
meaningless; the folder only has the layout that serving/app/predictor.py expects.
BatchNorm statistics are estimated from random batches so outputs depend on the input
(with the default statistics a random MobileNetV2 gives the same output for every image).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from suda.models import Classifier  # noqa: E402

CLASSES = ["SUV", "bus", "family sedan", "fire engine", "heavy truck",
           "jeep", "minibus", "racing car", "taxi", "truck"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--image_size", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    model = Classifier("mobilenet_v2", len(CLASSES), pretrained=False)
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.momentum = None
            m.reset_running_stats()
    model.train()
    with torch.no_grad():
        for _ in range(4):
            model(torch.rand(16, 3, args.image_size, args.image_size))
    model.eval()
    torch.save(model.state_dict(), out / "best.pt")
    cfg = {"config": {"image_size": args.image_size},
           "run": {"method": "dummy", "backbone": "mobilenet_v2", "seed": args.seed, "classes": CLASSES}}
    (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
    print(f"wrote {out}/best.pt and config.json (random weights, {len(CLASSES)} classes)")


if __name__ == "__main__":
    main()
