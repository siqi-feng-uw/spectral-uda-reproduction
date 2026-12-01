"""Sequential reference predictions for `loadtest.py --reference`.

    python3 serving/make_reference.py --model_dir runs_v2_fog/suda_mobilenet_v2_s2 \
        --images data/processed_fog/target_test --top_k 3 --out logs/reference.json

Runs the same Predictor the service uses, one image at a time with 1 torch thread, over the
images in the order loadtest.py sends them (sorted paths). The load test then checks every
response from the deployed service (any replica, any concurrency) against these outputs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from serving.app.predictor import Predictor  # noqa: E402
from serving.loadtest import list_images  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--top_k", type=int, default=3, help="must match the service's TOP_K")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    pred = Predictor(args.model_dir, num_threads=1)
    paths = list_images(args.images)
    outputs = []
    for p in paths:
        r = pred.predict(p.read_bytes(), top_k=args.top_k)
        outputs.append({"label": r["label"], "top_k": r["top_k"]})
    ref = {"model_dir": args.model_dir, "top_k": args.top_k, "images": [str(p) for p in paths], "outputs": outputs}
    Path(args.out).write_text(json.dumps(ref) + "\n")
    print(f"{len(paths)} reference predictions -> {args.out}")


if __name__ == "__main__":
    main()
