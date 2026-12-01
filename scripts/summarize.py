#!/usr/bin/env python3
"""Aggregate runs/*/metrics.json into a mean ± std table over seeds.

    python scripts/summarize.py --runs runs --out results.md
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ORDER = {"baseline": 0, "fda": 1, "suda": 2}


def fmt(vals) -> str:
    v = np.asarray(vals) * 100
    return f"{v.mean():.1f} ± {v.std(ddof=1):.1f}" if len(v) > 1 else f"{v.mean():.1f}"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results.md")
    args = p.parse_args(argv)

    groups = defaultdict(list)
    for f in sorted(Path(args.runs).glob("*/metrics.json")):
        m = json.loads(f.read_text())
        key = (m["backbone"], m["method"], m.get("beta"))
        groups[key].append(m)
    if not groups:
        raise SystemExit(f"no metrics.json under {args.runs}")

    lines = ["| Backbone | Method | Seeds | Target Acc (%) | Target Macro-F1 (%) | Source-val Acc (%) | Extra params |",
             "|---|---|---|---|---|---|---|"]
    def sort_key(kv):
        (bb, method, beta), _ = kv
        return bb, ORDER.get(method, 9), beta or 0

    for (bb, method, beta), ms in sorted(groups.items(), key=sort_key):
        label = f"{method} (β={beta})" if beta is not None else method
        lines.append(f"| {bb} | {label} | {len(ms)} | "
                     f"{fmt([m['target_test']['accuracy'] for m in ms])} | "
                     f"{fmt([m['target_test']['macro_f1'] for m in ms])} | "
                     f"{fmt([m['source_val']['accuracy'] for m in ms])} | "
                     f"{ms[0].get('extra_params', 0):,} |")
    table = "\n".join(lines)
    Path(args.out).write_text("Mean ± sample std over seeds. Model selection on source validation only.\n\n"
                              + table + "\n")
    print(table)


if __name__ == "__main__":
    main()
