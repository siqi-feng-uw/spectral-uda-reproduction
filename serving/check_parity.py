"""Send the same images to two running services and compare their predictions and latency.

    python3 serving/check_parity.py --url_a http://127.0.0.1:8001 --url_b http://127.0.0.1:8000 \
        --images data/processed_fog/target_test data/processed_fog/source_val

Both services should run with TOP_K=10 so every class probability is compared. Reports:
  * label agreement, and the largest absolute difference over all class probabilities
    (the API rounds probabilities to 4 decimals);
  * latency: `latency_ms` measured inside the service (decode + preprocess + forward) and the
    client-side round-trip time, median and p95, after a warm-up.
Images are sent sequentially, alternating A/B per image, so both see the same load.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
import uuid
from pathlib import Path


def post_image(url: str, path: Path) -> tuple[dict, float]:
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(url.rstrip("/") + "/predict", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.loads(r.read())
    return out, (time.perf_counter() - t0) * 1000


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url_a", required=True)
    ap.add_argument("--url_b", required=True)
    ap.add_argument("--images", nargs="+", required=True, help="folders searched recursively for .jpg/.png")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", help="optional JSON file for the summary")
    args = ap.parse_args(argv)

    paths = sorted(p for d in args.images for p in Path(d).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for p in paths[: args.warmup]:
        post_image(args.url_a, p), post_image(args.url_b, p)

    same_label, max_diff, n_exact = 0, 0.0, 0
    lat = {"a_model": [], "b_model": [], "a_rtt": [], "b_rtt": []}
    for p in paths:
        a, rtt_a = post_image(args.url_a, p)
        b, rtt_b = post_image(args.url_b, p)
        pa = {t["label"]: t["confidence"] for t in a["top_k"]}
        pb = {t["label"]: t["confidence"] for t in b["top_k"]}
        assert pa.keys() == pb.keys(), "run both services with the same TOP_K (10 = all classes)"
        d = max(abs(pa[k] - pb[k]) for k in pa)
        same_label += a["label"] == b["label"]
        n_exact += d == 0.0
        max_diff = max(max_diff, d)
        lat["a_model"].append(a["latency_ms"]), lat["b_model"].append(b["latency_ms"])
        lat["a_rtt"].append(rtt_a), lat["b_rtt"].append(rtt_b)

    summary = {"n_images": len(paths), "classes_compared": len(pa), "same_label": same_label,
               "identical_probabilities_4dp": n_exact, "max_abs_prob_diff": round(max_diff, 6),
               "latency_ms": {k: {"median": round(statistics.median(v), 1), "p95": round(pct(v, 0.95), 1)}
                              for k, v in lat.items()}}
    print(json.dumps(summary, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
