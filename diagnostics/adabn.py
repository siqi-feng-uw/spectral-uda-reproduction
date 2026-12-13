"""AdaBN diagnostic for ablation C0 (analysis only, no retraining, no weight update).

    python3 diagnostics/adabn.py            # writes diagnostics/out_adabn/{adabn.json,adabn.md}

For each saved best checkpoint (baseline and C0, fog and cloudy, seeds 0-2) the BatchNorm running
statistics are re-estimated from a set of images and the model is evaluated again. Only BN buffers
change; all learned weights stay as saved. Three versions of every model:

  stored   running stats saved with the checkpoint (reproduces the reported numbers)
  src_bn   stats re-estimated on source_train (procedure check: should be close to `stored` for
           the baseline, whose stored stats come from source batches)
  adabn    stats re-estimated on the UNLABELED target_train split (AdaBN, Li et al. 2016)

Re-estimation: reset the running stats, momentum=None (cumulative average over batches), put only
the BN layers in train mode (dropout stays off), forward every image once in batches of 32 with the
eval transform under torch.no_grad(). target_train has no labels (UnlabeledFolder); target_test
labels are used only to report accuracy, and nothing here is selected on them.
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
from suda.data import LabeledFolder, UnlabeledFolder, discover_classes, eval_transform  # noqa: E402
from suda.engine import evaluate  # noqa: E402
from suda.models import Classifier  # noqa: E402

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
DATA = {"fog": ROOT / "data/processed_fog", "cloudy": ROOT / "data/processed"}
VARIANTS = {"baseline": "runs_{ds}", "C0": "runs_ablC0_{ds}"}
SEEDS = (0, 1, 2)
OUT = ROOT / "diagnostics/out_adabn"


def load(run: Path) -> Classifier:
    cfg = json.loads((run / "config.json").read_text())
    m = Classifier(cfg["run"]["backbone"], len(cfg["run"]["classes"]), pretrained=False)
    m.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    return m.to(DEVICE).eval()


@torch.no_grad()
def reestimate_bn(model: Classifier, ds, batch_size: int = 32, seed: int = 0) -> None:
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    saved_momentum = [m.momentum for m in bns]
    model.eval()
    for m in bns:
        m.reset_running_stats()
        m.momentum = None          # cumulative average over all batches
        m.train()                  # only BN in train mode; dropout stays in eval mode
    g = torch.Generator().manual_seed(seed)
    for batch in DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g, num_workers=0):
        x = batch[0] if isinstance(batch, (list, tuple)) else batch   # source labels are ignored
        model(x.to(DEVICE))
    for m, mom in zip(bns, saved_momentum):
        m.momentum = mom
    model.eval()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds_name, data_dir in DATA.items():
        classes = discover_classes(data_dir)
        size = 224
        tf = eval_transform(size)
        src_train = LabeledFolder(data_dir / "source_train", classes, tf)
        tgt_train = UnlabeledFolder(data_dir / "target_train", tf)
        loaders = {k: DataLoader(LabeledFolder(data_dir / k, classes, tf), 64, shuffle=False, num_workers=0)
                   for k in ("source_val", "target_test")}
        for variant, pattern in VARIANTS.items():
            for seed in SEEDS:
                run = ROOT / pattern.format(ds=ds_name) / f"baseline_mobilenet_v2_s{seed}"
                cfg = json.loads((run / "config.json").read_text())
                assert cfg["config"]["image_size"] == size and cfg["run"]["classes"] == classes, run
                reported = json.loads((run / "metrics.json").read_text())["target_test"]["accuracy"]
                row = {"dataset": ds_name, "variant": variant, "seed": seed, "run": str(run.relative_to(ROOT)),
                       "reported_target_acc": reported}
                for mode, bn_ds in (("stored", None), ("src_bn", src_train), ("adabn", tgt_train)):
                    model = load(run)
                    if bn_ds is not None:
                        reestimate_bn(model, bn_ds)
                    for split, loader in loaders.items():
                        row[f"{mode}_{split}_acc"] = evaluate(model, loader, DEVICE, classes)["accuracy"]
                rows.append(row)
                print(f"{ds_name:6s} {variant:8s} s{seed}  target: stored {row['stored_target_test_acc']:.4f} "
                      f"(reported {reported:.4f})  src_bn {row['src_bn_target_test_acc']:.4f}  "
                      f"adabn {row['adabn_target_test_acc']:.4f}", flush=True)
    (OUT / "adabn.json").write_text(json.dumps(rows, indent=1) + "\n")

    def ms(vals):
        vals = [100 * v for v in vals]
        return f"{statistics.mean(vals):.1f} ± {statistics.stdev(vals):.1f}"

    lines = ["Target-test / source-val accuracy (%), mean ± sample std over seeds 0-2. Only BN running "
             "statistics differ between columns; no weights were changed.", "",
             "| Dataset | Variant | Target: stored BN | Target: BN from source_train | Target: AdaBN (target_train) "
             "| Source-val: stored BN | Source-val: AdaBN |", "|---|---|---|---|---|---|---|"]
    for ds_name in DATA:
        for variant in VARIANTS:
            r = [x for x in rows if x["dataset"] == ds_name and x["variant"] == variant]
            lines.append(f"| {ds_name} | {variant} | {ms([x['stored_target_test_acc'] for x in r])} "
                         f"| {ms([x['src_bn_target_test_acc'] for x in r])} "
                         f"| {ms([x['adabn_target_test_acc'] for x in r])} "
                         f"| {ms([x['stored_source_val_acc'] for x in r])} "
                         f"| {ms([x['adabn_source_val_acc'] for x in r])} |")
    lines += ["", "Per seed, target-test accuracy (%): stored → AdaBN", "",
              "| Dataset | Variant | s0 | s1 | s2 |", "|---|---|---|---|---|"]
    for ds_name in DATA:
        for variant in VARIANTS:
            r = sorted((x for x in rows if x["dataset"] == ds_name and x["variant"] == variant),
                       key=lambda x: x["seed"])
            cells = " | ".join(f"{100 * x['stored_target_test_acc']:.1f} → {100 * x['adabn_target_test_acc']:.1f}"
                               for x in r)
            lines.append(f"| {ds_name} | {variant} | {cells} |")
    (OUT / "adabn.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
