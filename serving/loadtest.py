"""Closed-loop load test for the /predict endpoint.

    python3 serving/loadtest.py --url http://127.0.0.1:8000 --images data/processed_fog/target_test \
        --concurrency 1 4 16 --requests 480 --out logs/load.json

For each concurrency level C, C client threads send requests back-to-back (each waits for its
response before sending the next) until --requests responses have arrived. Reported per level:
  * p50 / p95 client round-trip latency (ms) and throughput (requests per second, wall clock);
  * p50 of `latency_ms` measured inside the service (decode + preprocess + forward).
Each level starts with a warm-up of 2*C requests that is not counted. Images are cycled in a
fixed order, so every configuration sees the same request sequence.

With --reference (from serving/make_reference.py) every response, warm-up included, is checked:
same label and every top-k probability within 1e-4 (one rounding step of the API's 4 decimals) of
the sequential reference. Responses are also counted per replica via the X-Served-By header.
Exit code 1 if any request failed or any response differed.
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


def list_images(dirs: list[str]) -> list[Path]:
    return sorted(p for d in dirs for p in Path(d).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def post(url: str, body: bytes, ctype: str) -> tuple[float, dict, str]:
    req = urllib.request.Request(url, data=body, headers={"Content-Type": ctype})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())
        served_by = r.headers.get("X-Served-By", "?")
    return (time.perf_counter() - t0) * 1000, out, served_by


def matches(ref: dict, out: dict) -> bool:
    if out["label"] != ref["label"] or len(out["top_k"]) != len(ref["top_k"]):
        return False
    return all(a["label"] == b["label"] and abs(a["confidence"] - b["confidence"]) <= 1.01e-4
               for a, b in zip(ref["top_k"], out["top_k"]))


class Checker:
    """Thread-safe tally of correctness and per-replica counts."""

    def __init__(self, reference: list[dict] | None):
        self.reference, self.lock = reference, threading.Lock()
        self.checked = self.wrong = self.errors = 0
        self.by_replica: dict[str, int] = {}
        self.examples: list[str] = []

    def record(self, i: int, out: dict | None, served_by: str, err: str = ""):
        with self.lock:
            if out is None:
                self.errors += 1
                if len(self.examples) < 5:
                    self.examples.append(f"request {i}: {err}")
                return
            self.by_replica[served_by] = self.by_replica.get(served_by, 0) + 1
            if self.reference is not None:
                self.checked += 1
                if not matches(self.reference[i], out):
                    self.wrong += 1
                    if len(self.examples) < 5:
                        self.examples.append(f"image {i} on {served_by}: got {out['top_k']}, "
                                             f"expected {self.reference[i]['top_k']}")


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def run_level(url: str, bodies: list, c: int, n: int, checker: Checker) -> dict:
    lock = threading.Lock()
    counter = itertools.count()
    rtts, server = [], []

    def worker(limit: int, record: bool):
        while True:
            i = next(counter)
            if i >= limit:
                return
            j = i % len(bodies)
            try:
                rtt, out, served_by = post(url, *bodies[j])
            except Exception as e:  # count and continue; reported at the end
                checker.record(j, None, "", f"{type(e).__name__}: {e}")
                continue
            checker.record(j, out, served_by)
            if record:
                with lock:
                    rtts.append(rtt), server.append(out["latency_ms"])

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
    ap.add_argument("--reference", help="JSON from serving/make_reference.py; check every response")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    paths = list_images(args.images)
    bodies = [make_body(p) for p in paths]
    reference = None
    if args.reference:
        ref = json.loads(Path(args.reference).read_text())
        if ref["images"] != [str(p) for p in paths]:
            raise SystemExit("--reference was made from a different image list")
        reference = ref["outputs"]
    checker = Checker(reference)
    url = args.url.rstrip("/") + "/predict"
    info = json.loads(urllib.request.urlopen(args.url.rstrip("/") + "/info").read())
    res = {"label": args.label, "torch_num_threads": info.get("torch_num_threads"), "levels": []}
    for c in args.concurrency:
        r = run_level(url, bodies, c, args.requests, checker)
        res["levels"].append(r)
        print(f"{args.label:12s} threads={res['torch_num_threads']} C={r['concurrency']:2d} p50={r['p50_ms']:6.1f} "
              f"p95={r['p95_ms']:6.1f} rps={r['rps']:6.1f} server_p50={r['server_p50_ms']:6.1f}", flush=True)
    res["check"] = {"errors": checker.errors, "checked": checker.checked, "wrong": checker.wrong,
                    "by_replica": dict(sorted(checker.by_replica.items())), "examples": checker.examples}
    print(f"{args.label:12s} errors={checker.errors} checked={checker.checked} wrong={checker.wrong} "
          f"replicas={res['check']['by_replica']}", flush=True)
    for e in checker.examples:
        print("  ", e)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    if checker.errors or checker.wrong:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
