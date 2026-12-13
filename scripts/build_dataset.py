#!/usr/bin/env python3
"""Build the clear -> synthetic cloudy / fog domain-adaptation dataset (--preset cloudy | fog).

Input: a folder with one subfolder per vehicle class. The class names are the
folder names; the results in README.md used: SUV, bus, family sedan,
fire engine, heavy truck, jeep, minibus, racing car, taxi, truck.

Each image is assigned to exactly one split, stratified per class, so the
source and target domains never share an image:

    source_train/<class>/   clear, labeled        (training)
    source_val/<class>/     clear, labeled        (model selection)
    target_train/           cloudy, NO labels     (unlabeled adaptation data)
    target_test/<class>/    cloudy, labeled       (final evaluation only)

Target labels for target_train are written to meta/ for analysis only;
the training code never reads them.

Example:
    python scripts/build_dataset.py --raw_dir data/raw --out_dir data/processed
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from suda.weather import params_dict, sample_params, weather_pil  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("source_train", "source_val", "target_train", "target_test")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw_dir", required=True, type=Path)
    p.add_argument("--out_dir", required=True, type=Path)
    p.add_argument("--preset", default="cloudy", choices=["cloudy", "fog"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ratios", type=float, nargs=4, default=[0.45, 0.10, 0.25, 0.20],
                   metavar=("SRC_TRAIN", "SRC_VAL", "TGT_TRAIN", "TGT_TEST"))
    p.add_argument("--max_side", type=int, default=512, help="resize so the longer side is at most this")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def split_counts(n: int, ratios) -> list[int]:
    """Split n items by ratios; every split gets at least one item when n >= 4."""
    ratios = np.asarray(ratios, dtype=float)
    ratios = ratios / ratios.sum()
    counts = np.floor(ratios * n).astype(int)
    if n >= len(ratios):
        counts = np.maximum(counts, 1)
    while counts.sum() > n:                     # trim from the largest split
        counts[int(np.argmax(counts))] -= 1
    order = np.argsort(-(ratios * n - np.floor(ratios * n)))
    i = 0
    while counts.sum() < n:                     # hand out the remainder
        counts[order[i % len(order)]] += 1
        i += 1
    return counts.tolist()


def load_resized(path: Path, max_side: int) -> Image.Image:
    img = Image.open(path).convert("RGB")
    scale = max_side / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BICUBIC)
    return img


def sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def build(args) -> dict:
    raw_dir, out_dir = args.raw_dir, args.out_dir
    classes = sorted(d.name for d in raw_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
    if not classes:
        raise SystemExit(f"no class folders found in {raw_dir}")
    if out_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"{out_dir} exists; pass --overwrite to rebuild")
        shutil.rmtree(out_dir)
    for s in SPLITS:
        (out_dir / s).mkdir(parents=True)
    (out_dir / "meta").mkdir()

    rng = np.random.default_rng(args.seed)
    counts = {s: {} for s in SPLITS}
    target_labels, weather_log, seen_hashes, duplicates = [], [], {}, []

    for cls in classes:
        files = sorted(p for p in (raw_dir / cls).rglob("*") if p.suffix.lower() in IMG_EXTS)
        unique = []
        for f in files:                                  # drop exact duplicates across classes
            h = sha1(f)
            if h in seen_hashes:
                duplicates.append([str(f), seen_hashes[h]])
                continue
            seen_hashes[h] = str(f)
            unique.append(f)
        idx = rng.permutation(len(unique))
        n_split = split_counts(len(unique), args.ratios)
        bounds = np.cumsum([0] + n_split)
        for s, lo, hi in zip(SPLITS, bounds[:-1], bounds[1:]):
            counts[s][cls] = int(hi - lo)
            for j in idx[lo:hi]:
                src = unique[j]
                img = load_resized(src, args.max_side)
                name = f"{cls}__{src.stem}.jpg"
                if s.startswith("target"):
                    params = sample_params(args.preset, rng)
                    img = weather_pil(img, params)
                    weather_log.append({"file": f"{s}/{name}", **params_dict(params)})
                if s == "target_train":
                    dst = out_dir / s / name
                    target_labels.append([name, cls])
                else:
                    (out_dir / s / cls).mkdir(exist_ok=True)
                    dst = out_dir / s / cls / name
                img.save(dst, quality=95)

    with open(out_dir / "meta" / "target_train_labels.csv", "w", newline="") as f:
        csv.writer(f).writerows([["file", "class"], *target_labels])
    with open(out_dir / "meta" / "weather_params.json", "w") as f:
        json.dump(weather_log, f, indent=1)

    manifest = {
        "raw_dir": str(raw_dir), "preset": args.preset, "seed": args.seed,
        "ratios": dict(zip(SPLITS, args.ratios)), "max_side": args.max_side,
        "classes": classes, "counts": counts,
        "totals": {s: sum(c.values()) for s, c in counts.items()},
        "duplicates_dropped": duplicates,
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main(argv=None):
    manifest = build(parse_args(argv))
    print(json.dumps({"classes": manifest["classes"], "totals": manifest["totals"],
                      "duplicates_dropped": len(manifest["duplicates_dropped"])}, indent=2))
    small = {c: n for c, n in manifest["counts"]["target_test"].items() if n < 10}
    if small:
        print(f"warning: classes with <10 target_test images (noisy per-class metrics): {small}")


if __name__ == "__main__":
    main()
