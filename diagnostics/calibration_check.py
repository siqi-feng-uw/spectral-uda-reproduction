"""Target-domain confidence and calibration check (evaluation only; nothing is tuned on it).

    python3 diagnostics/calibration_check.py     # -> diagnostics/out_calibration/{calibration.json,.md}

For baseline, baseline + AdaBN, ablation C and SUDA + IM (v2), fog and cloudy, seeds 0-2, with the
raw softmax (temperature 1, no calibration):
  - target_test (labels used only to measure): mean max-softmax confidence, accuracy,
    confidence - accuracy gap, ECE with 15 equal-width bins (same code as serving/calibrate.py);
  - target_train (unlabeled): mean max-softmax confidence.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnostics"))
from adabn import DEVICE, load  # noqa: E402
from serving.calibrate import collect_logits, stats  # noqa: E402
from suda.data import LabeledFolder, UnlabeledFolder, discover_classes, eval_transform  # noqa: E402

DATA = {"fog": ROOT / "data/processed_fog", "cloudy": ROOT / "data/processed"}
VARIANTS = {
    "baseline": "runs_{ds}/baseline_mobilenet_v2_s{s}",
    "baseline + AdaBN": "runs_adabn_{ds}/baseline_adabn_mobilenet_v2_s{s}",
    "C (baseline + IM)": "runs_ablC_{ds}/baseline_mobilenet_v2_s{s}",
    "SUDA + IM (v2)": "runs_v2_{ds}/suda_mobilenet_v2_s{s}",
}
OUT = ROOT / "diagnostics/out_calibration"


@torch.no_grad()
def mean_confidence(model, ds) -> float:
    confs = [torch.softmax(model(x.to(DEVICE)).float(), 1).max(1).values.cpu()
             for x in DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)]
    return float(torch.cat(confs).mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds_name, data_dir in DATA.items():
        classes = discover_classes(data_dir)
        tf = eval_transform(224)
        tgt_test = LabeledFolder(data_dir / "target_test", classes, tf)
        tgt_train = UnlabeledFolder(data_dir / "target_train", tf)
        for variant, pattern in VARIANTS.items():
            for s in (0, 1, 2):
                run = ROOT / pattern.format(ds=ds_name, s=s)
                model = load(run)
                logits, labels = collect_logits(model, tgt_test, DEVICE)
                st = stats(logits, labels, 1.0)
                row = {"dataset": ds_name, "variant": variant, "seed": s, "run": str(run.relative_to(ROOT)),
                       "test_conf": st["mean_conf"], "test_acc": st["accuracy"], "ece": st["ece_15bins"],
                       "gap": round(st["mean_conf"] - st["accuracy"], 4),
                       "train_conf": round(mean_confidence(model, tgt_train), 4)}
                reported = json.loads((run / "metrics.json").read_text())["target_test"]["accuracy"]
                assert abs(reported - st["accuracy"]) < 1e-3, (run, reported, st["accuracy"])
                rows.append(row)
                print(row, flush=True)
    (OUT / "calibration.json").write_text(json.dumps(rows, indent=1) + "\n")

    def ms(vals, scale=1.0, nd=3):
        v = [scale * x for x in vals]
        return f"{statistics.mean(v):.{nd}f} ± {statistics.stdev(v):.{nd}f}"

    lines = ["Raw softmax (T = 1). target_test labels used only to measure. Mean ± sample std over seeds 0-2; "
             "range over seeds in brackets.", "",
             "| Dataset | Variant | Target-test acc (%) | Target-test mean conf | Conf − acc (points) "
             "| ECE (15 bins) | Mean conf, unlabeled target_train |",
             "|---|---|---|---|---|---|---|"]
    for ds_name in DATA:
        for variant in VARIANTS:
            r = [x for x in rows if x["dataset"] == ds_name and x["variant"] == variant]
            gaps = [100 * x["gap"] for x in r]
            eces = [x["ece"] for x in r]
            lines.append(f"| {ds_name} | {variant} | {ms([x['test_acc'] for x in r], 100, 1)} "
                         f"| {ms([x['test_conf'] for x in r])} "
                         f"| {statistics.mean(gaps):+.1f} [{min(gaps):+.1f}, {max(gaps):+.1f}] "
                         f"| {statistics.mean(eces):.3f} [{min(eces):.3f}, {max(eces):.3f}] "
                         f"| {ms([x['train_conf'] for x in r])} |")
    (OUT / "calibration.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
