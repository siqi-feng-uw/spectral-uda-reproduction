#!/usr/bin/env python3
"""Baseline + AdaBN: a post-hoc standard UDA baseline (Li et al., "Revisiting Batch Normalization
for Practical Domain Adaptation", arXiv:1603.04779). No training.

    python3 scripts/eval_adabn.py      # -> runs_adabn_{fog,cloudy}/, results_adabn_{fog,cloudy}.md

Added on 2026-12-13, after the AdaBN diagnostic (diagnostics/adabn.py) had already shown its
target accuracy. The rules below were fixed before this script was run, are identical to that
diagnostic's procedure, and have no free parameter that was tuned:

  1. Model: ONLY the source-only baseline, using the checkpoint already chosen during training by
     source-validation macro-F1 (runs_{fog,cloudy}/baseline_mobilenet_v2_s{0,1,2}/best.pt).
  2. Adaptation: reset every BatchNorm running mean/var and re-estimate it as a cumulative average
     over all unlabeled target_train images (eval transform, batches of 32, shuffled with seed 0),
     with only the BN layers in train mode, under no_grad. No weight changes; nothing else is set.
  3. Evaluation: target_test (accuracy, macro-F1) and source_val, as for every other method.
  4. AdaBN is not applied to FDA, SUDA v1/v2 or ablation C, and no combination is searched.

Each output folder holds metrics.json and the adapted best.pt (BN stats replaced) + config.json, so
the calibration check (diagnostics/calibration_check.py) can load it like any other run.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnostics"))
from adabn import DEVICE, load, reestimate_bn  # noqa: E402
from suda.data import LabeledFolder, UnlabeledFolder, discover_classes, eval_transform  # noqa: E402
from suda.engine import evaluate  # noqa: E402

DATA = {"fog": ROOT / "data/processed_fog", "cloudy": ROOT / "data/processed"}
SEEDS = (0, 1, 2)
METHOD = "baseline+adabn"


def main():
    for ds_name, data_dir in DATA.items():
        classes = discover_classes(data_dir)
        tf = eval_transform(224)
        tgt_train = UnlabeledFolder(data_dir / "target_train", tf)          # no labels
        loaders = {k: DataLoader(LabeledFolder(data_dir / k, classes, tf), 64, shuffle=False, num_workers=0)
                   for k in ("source_val", "target_test")}
        out_root = ROOT / f"runs_adabn_{ds_name}"
        for seed in SEEDS:
            src = ROOT / f"runs_{ds_name}" / f"baseline_mobilenet_v2_s{seed}"
            src_metrics = json.loads((src / "metrics.json").read_text())
            assert src_metrics["method"] == "baseline" and src_metrics["classes"] == classes, src
            model = load(src)
            reestimate_bn(model, tgt_train)
            metrics = {k: src_metrics[k] for k in ("backbone", "seed", "classes", "backbone_params", "best_epoch")}
            metrics.update(method=METHOD, extra_params=0, source_run=str(src.relative_to(ROOT)),
                           device=DEVICE.type, torch=torch.__version__,
                           adabn={"stats_from": "target_train (unlabeled)", "n_images": len(tgt_train),
                                  "batch_size": 32, "shuffle_seed": 0, "average": "cumulative"})
            for split, loader in loaders.items():
                metrics[split] = evaluate(model, loader, DEVICE, classes)
            out = out_root / f"baseline_adabn_mobilenet_v2_s{seed}"
            out.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "best.pt")
            shutil.copy(src / "config.json", out / "config.json")
            (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
            print(f"{ds_name:6s} s{seed}: target acc {src_metrics['target_test']['accuracy']:.4f} -> "
                  f"{metrics['target_test']['accuracy']:.4f}, macro-F1 {metrics['target_test']['macro_f1']:.4f}, "
                  f"source-val acc {metrics['source_val']['accuracy']:.4f}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/summarize.py"), "--runs", str(out_root),
                        "--out", str(ROOT / f"results_adabn_{ds_name}.md")], check=True)


if __name__ == "__main__":
    main()
