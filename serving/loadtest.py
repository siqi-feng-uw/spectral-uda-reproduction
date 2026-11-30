"""Closed-loop load test for the /predict endpoint.

    python3 serving/loadtest.py --url http://127.0.0.1:8000 --images data/processed_fog/target_test \
        --concurrency 1 4 16 --requests 480 --out logs/load.json

For each concurrency level C, C client threads send requests back-to-back (each waits for its
response before sending the next) until --requests responses have arrived. Reported per level:
  * p50 / p95 client round-trip latency (ms) and throughput (requests per second, wall clock);
  * p50 of `latency_ms` measured inside the service (decode + preprocess + forward).
Each level starts with a warm-up of 2*C requests that is not counted. Images are cycled in a
fixed order, so every configuration sees the same request sequence.
"""
from __future__ import annotations

import argparse
import itertools
import json
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def make_body(path: Path) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def post(url: str, body: bytes, ctype: str) -> tuple[float, float]:
    req = urllib.request.Request(url, data=body, headers={"Content-Type": ctype})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())
    return (time.perf_counter() - t0) * 1000, out["latency_ms"]


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def run_level(url: str, bodies: list, c: int, n: int) -> dict:
    lock = threading.Lock()
    counter = itertools.count()
    rtts, server = [], []

    def worker(limit: int, record: bool):
        while True:
            i = next(counter)
            if i >= limit:
                return
            rtt, srv = post(url, *bodies[i % len(bodies)])
            if record:
                with lock:
                    rtts.append(rtt), server.append(srv)

    with ThreadPoolExecutor(c) as ex:                       # warm-up, not recorded
        list(ex.map(lambda _: worker(2 * c, False), range(c)))
    counter = itertools.count()
    t0 = time.perf_counter()
    with ThreadPoolExecutor(c) as ex:
        list(ex.map(lambda _: worker(n, True), range(c)))
    wall = time.perf_counter() - t0
    return {"concurrency": c, "requests": len(rtts), "p50_ms": round(pct(rtts, 0.5), 1),
            "p95_ms": round(pct(rtts, 0.95), 1), "rps": round(len(rtts) / wall, 1),
            "server_p50_ms": round(pct(server, 0.5), 1)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 16])
    ap.add_argument("--requests", type=int, default=480, help="recorded requests per concurrency level")
    ap.add_argument("--label", default="")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    paths = sorted(p for d in args.images for p in Path(d).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    bodies = [make_body(p) for p in paths]
    url = args.url.rstrip("/") + "/predict"
    info = json.loads(urllib.request.urlopen(args.url.rstrip("/") + "/info").read())
    res = {"label": args.label, "torch_num_threads": info.get("torch_num_threads"),
           "levels": [run_level(url, bodies, c, args.requests) for c in args.concurrency]}
    for r in res["levels"]:
        print(f"{args.label:12s} threads={res['torch_num_threads']} C={r['concurrency']:2d} p50={r['p50_ms']:6.1f} "
              f"p95={r['p95_ms']:6.1f} rps={r['rps']:6.1f} server_p50={r['server_p50_ms']:6.1f}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
