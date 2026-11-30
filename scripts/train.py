#!/usr/bin/env python3
"""Train and evaluate one (method, backbone, seed) run.

Example:
    python scripts/train.py --method suda --backbone mobilenet_v2 --seed 0

Writes runs/<method>_<backbone>_s<seed>/ with config.json, history.json,
metrics.json, confusion_target.png and best.pt (SUDA also st.pt and disc.pt).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from suda.data import make_loaders  # noqa: E402
from suda.engine import METHODS, Trainer, evaluate, pick_device, seed_everything  # noqa: E402
from suda.metrics import plot_confusion  # noqa: E402
from suda.models import BACKBONES  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--backbone", required=True, choices=BACKBONES)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_dir")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch_size", type=int)
    p.add_argument("--beta", type=float, help="override fda.beta")
    p.add_argument("--num_workers", type=int)
    p.add_argument("--image_size", type=int)
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--max_steps", type=int, help="stop early (smoke tests)")
    p.add_argument("--out_root", default="runs")
    p.add_argument("--tag", default="", help="suffix for the run folder name")
    return p.parse_args(argv)


def load_config(args) -> dict:
    cfg = yaml.safe_load(open(args.config))
    for key in ("data_dir", "epochs", "batch_size", "num_workers", "image_size"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.beta is not None:
        cfg["fda"]["beta"] = args.beta
    if args.no_pretrained:
        cfg["pretrained"] = False
    return cfg


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args)
    seed_everything(args.seed)
    device = pick_device(args.device)

    name = f"{args.method}_{args.backbone}_s{args.seed}{('_' + args.tag) if args.tag else ''}"
    out = Path(args.out_root) / name
    out.mkdir(parents=True, exist_ok=True)

    loaders, classes = make_loaders(cfg["data_dir"], cfg["image_size"], cfg["batch_size"],
                                    cfg["num_workers"], args.seed)
    trainer = Trainer(cfg, args.method, args.backbone, len(classes), device)
    run_info = {"method": args.method, "backbone": args.backbone, "seed": args.seed,
                "device": str(device), "torch": torch.__version__, "python": platform.python_version(),
                "classes": classes, **trainer.param_overhead()}
    json.dump({"config": cfg, "run": run_info}, open(out / "config.json", "w"), indent=2)
    print(f"[{name}] device={device} classes={len(classes)} "
          f"train={len(loaders['source_train'].dataset)} target_unlabeled={len(loaders['target_train'].dataset)}")

    with open(out / "train.log", "w") as logf:
        def log(msg):
            print(msg)
            logf.write(msg + "\n")
            logf.flush()
        result = trainer.fit(loaders, classes, cfg["epochs"], max_steps=args.max_steps, log=log)

    torch.save(result.pop("state_dict"), out / "best.pt")
    for key, state in result.pop("extra_state_dicts", {}).items():   # SUDA: st.pt, disc.pt (best epoch)
        torch.save(state, out / f"{key}.pt")
    json.dump(result["history"], open(out / "history.json", "w"), indent=2)

    # Target labels are touched only here, after model selection on source val.
    metrics = {
        **run_info,
        "best_epoch": result["best_epoch"],
        "train_seconds": result["train_seconds"],
        "source_val": evaluate(trainer.model, loaders["source_val"], device, classes),
        "target_test": evaluate(trainer.model, loaders["target_test"], device, classes),
    }
    if args.method == "fda":
        metrics["beta"] = cfg["fda"]["beta"]
    json.dump(metrics, open(out / "metrics.json", "w"), indent=2)
    plot_confusion(metrics["target_test"]["confusion_matrix"], classes, out / "confusion_target.png",
                   title=f"{args.method} / {args.backbone} / seed {args.seed} (target test)")
    t = metrics["target_test"]
    print(f"[{name}] target_test acc={t['accuracy']:.4f} macro_f1={t['macro_f1']:.4f} "
          f"(best epoch {result['best_epoch']} by source val)")


if __name__ == "__main__":
    main()
