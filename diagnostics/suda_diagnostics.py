#!/usr/bin/env python3
"""Label-free diagnostics for the SUDA runs (no training, no target class labels).

    python3 diagnostics/suda_diagnostics.py                       # v1 runs (runs_fog/, runs_cloudy/)
    python3 diagnostics/suda_diagnostics.py --runs_prefix runs_v2 --methods suda --datasets fog \
        --out diagnostics/out_v2                                  # v2 runs (runs_v2_fog/, ...)

Writes diagnostics/out/:
  pred_distribution.csv / .png  predicted-class histogram on the UNLABELED target_train split
  curves_<ds>.png               per-epoch mix weight, adversarial loss, consistency loss, CE, source val
  domain_probe.csv              how separable source vs target features are (linear probe, domain labels only)
  mixed_examples.png            what band mixing / FDA / spectral jitter do to real images
  (mixed_examples.png and learned_mix_<ds>.png show dataset images; they are in .gitignore and
   are not published with the repository)
  summary.json                  all numbers above

Limits: the training logs keep only the batch-mean mixing weight per epoch and the discriminator's
BCE loss; discriminator accuracy and per-band weights were not logged, and the Spectrum Transformer
and discriminator weights were not saved. The mixed images therefore use uniform weights at the
logged mean values, not the learned per-band weights.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from suda.data import LabeledFolder, UnlabeledFolder, eval_transform  # noqa: E402
from suda.fourier import band_mix, fda, radial_band_masks, spectral_jitter  # noqa: E402
from suda.models import Classifier  # noqa: E402

OUT = ROOT / "diagnostics" / "out"
ALL_DATASETS = {"fog": ROOT / "data/processed_fog", "cloudy": ROOT / "data/processed"}
DATASETS = dict(ALL_DATASETS)
RUNS_PREFIX = "runs"
METHODS = ("baseline", "fda", "suda")
SEEDS = (0, 1, 2)
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_model(run: Path):
    cfg = json.loads((run / "config.json").read_text())
    classes = cfg["run"]["classes"]
    m = Classifier(cfg["run"]["backbone"], len(classes), pretrained=False)
    m.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    return m.to(DEVICE).eval(), classes


@torch.inference_mode()
def forward_all(model, ds) -> tuple[np.ndarray, np.ndarray]:
    probs, feats = [], []
    for batch in DataLoader(ds, batch_size=64, shuffle=False, num_workers=0):
        x = batch[0] if isinstance(batch, (list, tuple)) else batch   # labels (source_val) are ignored
        logits, f = model(x.to(DEVICE), return_features=True)
        probs.append(torch.softmax(logits, 1).cpu())
        feats.append(f.cpu())
    return torch.cat(probs).numpy(), torch.cat(feats).numpy()


def norm_entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / math.log(10))


def domain_probe(X: np.ndarray, y: np.ndarray) -> float:
    """5-fold CV accuracy of a linear source-vs-target classifier on standardized features.

    StandardScaler is fitted inside each fold (pipeline), so no statistics leak across folds.
    NumPy 2.0.x linked to Apple Accelerate raises spurious divide/overflow/invalid flags in
    matmul even for small finite inputs (reproducible with random data), so the flags are
    silenced around the fit; finiteness of inputs is checked explicitly instead.
    """
    assert np.isfinite(X).all(), "non-finite features"
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    with np.errstate(all="ignore"):
        scores = cross_val_score(clf, X, y, cv=5)
    assert np.isfinite(scores).all()
    return float(scores.mean())


def predictions_and_probe(summary: dict):
    tf = eval_transform(224)
    rows, probe_rows = [], []
    # probe subsets are drawn for ALL datasets in a fixed order, so every invocation (any --datasets)
    # uses the same 160 target images per dataset as the original v1 diagnosis
    rng = np.random.default_rng(0)
    probe_sets = {name: rng.choice(400, size=160, replace=False) for name in ALL_DATASETS}
    for ds_name, data_dir in DATASETS.items():
        tgt = UnlabeledFolder(data_dir / "target_train", tf)
        classes = json.loads((data_dir / "manifest.json").read_text())["classes"]
        src_val = LabeledFolder(data_dir / "source_val", classes, tf)
        assert len(tgt) == 400 and len(src_val) == 160
        probe_idx = probe_sets[ds_name]                                       # balanced 160 vs 160
        for method in METHODS:
            for seed in SEEDS:
                run = ROOT / f"{RUNS_PREFIX}_{ds_name}" / f"{method}_mobilenet_v2_s{seed}"
                model, classes = load_model(run)
                p_t, f_t = forward_all(model, tgt)
                _, f_s = forward_all(model, src_val)
                pred = p_t.argmax(1)
                counts = np.bincount(pred, minlength=len(classes))
                share = counts / counts.sum()
                rows.append({"dataset": ds_name, "method": method, "seed": seed,
                             **{c: int(n) for c, n in zip(classes, counts)},
                             "max_share": round(float(share.max()), 3),
                             "top_class": classes[int(share.argmax())],
                             "hist_entropy": round(norm_entropy(share), 3),
                             "mean_conf": round(float(p_t.max(1).mean()), 3),
                             "mean_pred_entropy": round(float(np.mean([norm_entropy(p) for p in p_t])), 3)})
                # domain probe: 0 = source_val (clear), 1 = target_train (weather); no class labels used
                X = np.concatenate([f_s, f_t[probe_idx]]).astype(np.float64)
                y = np.r_[np.zeros(len(f_s)), np.ones(len(probe_idx))]
                acc = domain_probe(X, y)
                probe_rows.append({"dataset": ds_name, "method": method, "seed": seed,
                                   "probe_acc": round(acc, 3), "proxy_A_distance": round(2 * (2 * acc - 1), 3)})
                print(f"{ds_name:6s} {method:8s} s{seed} max_share={rows[-1]['max_share']:.3f} "
                      f"hist_H={rows[-1]['hist_entropy']:.3f} conf={rows[-1]['mean_conf']:.3f} probe={acc:.3f}")
    with open(OUT / "pred_distribution.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "domain_probe.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(probe_rows[0]))
        w.writeheader()
        w.writerows(probe_rows)
    summary["pred_distribution"], summary["domain_probe"] = rows, probe_rows

    fig, axes = plt.subplots(len(DATASETS), len(METHODS), figsize=(5.3 * len(METHODS), 3.5 * len(DATASETS)),
                             sharey=True, squeeze=False)
    for i, ds_name in enumerate(DATASETS):
        for j, method in enumerate(METHODS):
            ax = axes[i, j]
            for k, seed in enumerate(SEEDS):
                r = next(r for r in rows if r["dataset"] == ds_name and r["method"] == method and r["seed"] == seed)
                ax.bar(np.arange(10) + (k - 1) * 0.27, [r[c] for c in classes], width=0.27, label=f"seed {seed}")
            ax.axhline(40, color="k", ls="--", lw=1)
            ax.set_title(f"{ds_name} / {method}")
            ax.set_xticks(range(10))
            ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
            if j == 0:
                ax.set_ylabel("# predicted (of 400)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Predicted class counts on unlabeled target_train "
                 "(dashed: 40 = the stratified split's size per class)")
    fig.tight_layout()
    fig.savefig(OUT / "pred_distribution.png", dpi=110)
    plt.close(fig)


def curves(summary: dict):
    summary["curves"] = {}
    for ds_name in DATASETS:
        runs = [ROOT / f"{RUNS_PREFIX}_{ds_name}" / f"suda_mobilenet_v2_s{seed}" for seed in SEEDS]
        hists = [json.loads((r / "history.json").read_text()) for r in runs]
        keys = ["mix", "adv", "cons", "ce", "src_val_acc"]
        keys += [k for k in ("disc_acc", "im") if k in hists[0][0]]          # logged from v2 on
        titles = {"mix": "mean mixing weight w", "adv": "discriminator BCE (ln2 = chance)",
                  "cons": "consistency (sym. KL)", "ce": "source CE", "src_val_acc": "source val acc",
                  "disc_acc": "discriminator accuracy (0.5 = chance)", "im": "IM loss"}
        fig, axes = plt.subplots(1, len(keys), figsize=(4.4 * len(keys), 4))
        for seed, run, h in zip(SEEDS, runs, hists):
            best = json.loads((run / "metrics.json").read_text())["best_epoch"]
            ep = [r["epoch"] for r in h]
            for ax, key in zip(axes, keys):
                line, = ax.plot(ep, [r[key] for r in h], label=f"seed {seed}")
                ax.axvline(best, color=line.get_color(), ls=":", lw=1)
            c = {"best_epoch": best,
                 "mix_first_last": [round(h[0]["mix"], 4), round(h[-1]["mix"], 4)],
                 "adv_first_last": [round(h[0]["adv"], 4), round(h[-1]["adv"], 4)],
                 "adv_min": round(min(r["adv"] for r in h), 4),
                 "cons_last": round(h[-1]["cons"], 4)}
            if "disc_acc" in h[0]:
                c["disc_acc_first_last"] = [round(h[0]["disc_acc"], 4), round(h[-1]["disc_acc"], 4)]
                c["disc_acc_at_best"] = round(h[best - 1]["disc_acc"], 4)
            if "w_bands" in h[0]:
                c["w_bands_at_best"] = h[best - 1]["w_bands"]
                c["w_bands_last"] = h[-1]["w_bands"]
            summary["curves"][f"{ds_name}_s{seed}"] = c
        for ax, key in zip(axes, keys):
            ax.set_title(titles[key], fontsize=10)
            ax.set_xlabel("epoch")
            if key == "adv":
                ax.axhline(math.log(2), color="k", ls="--", lw=1)
            if key == "disc_acc":
                ax.axhline(0.5, color="k", ls="--", lw=1)
        axes[0].legend(fontsize=8)
        fig.suptitle(f"SUDA training curves, {ds_name}, {RUNS_PREFIX} (dotted: selected epoch)")
        fig.tight_layout()
        fig.savefig(OUT / f"curves_{ds_name}.png", dpi=110)
        plt.close(fig)

        if "w_bands" in hists[0][0]:                                           # per-band weights heatmap
            fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
            for ax, seed, h in zip(axes, SEEDS, hists):
                im = ax.imshow(np.array([r["w_bands"] for r in h]).T, aspect="auto", origin="lower",
                               cmap="viridis", extent=[0.5, len(h) + 0.5, -0.5, 31.5])
                ax.set_title(f"seed {seed}")
                ax.set_xlabel("epoch")
            axes[0].set_ylabel("band (0 = lowest frequency)")
            fig.colorbar(im, ax=axes, label="mean mixing weight")
            fig.suptitle(f"Per-band mixing weight w, {ds_name}, {RUNS_PREFIX}")
            fig.savefig(OUT / f"w_bands_{ds_name}.png", dpi=110)
            plt.close(fig)


def mixed_examples():
    tf = eval_transform(224)
    data_dir = DATASETS["fog"]
    classes = json.loads((data_dir / "manifest.json").read_text())["classes"]
    src = LabeledFolder(data_dir / "source_train", classes, tf)
    tgt = UnlabeledFolder(data_dir / "target_train", tf)
    rng = np.random.default_rng(1)
    si = rng.choice(len(src), 4, replace=False)
    ti = rng.choice(len(tgt), 4, replace=False)
    xs = torch.stack([src[i][0] for i in si])
    xt = torch.stack([tgt[i] for i in ti])
    masks = radial_band_masks(224, 224, 32)
    torch.manual_seed(0)
    cols = [("source", xs), ("target (fog)", xt)]
    for wv in (0.06, 0.1, 0.5, 1.0):
        cols.append((f"band_mix w={wv}", band_mix(xs, xt, torch.full((4, 32), wv), masks)))
    cols.append(("FDA beta=0.01", fda(xs, xt, 0.01)))
    cols.append(("target jitter v1", spectral_jitter(xt, masks, 0.2)))
    cols.append(("target jitter v2 (flipped)", spectral_jitter(xt, masks, 0.2).flip(-1)))
    fig, axes = plt.subplots(4, len(cols), figsize=(2.2 * len(cols), 9.2))
    for c, (name, imgs) in enumerate(cols):
        for r in range(4):
            axes[r, c].imshow(imgs[r].permute(1, 2, 0).clamp(0, 1).numpy())
            axes[r, c].axis("off")
        axes[0, c].set_title(name, fontsize=9)
    fig.suptitle("Fog: source image mixed with a random target image (uniform weights; learned per-band "
                 "weights were not saved). Logged mean w ended at ~0.06 on fog.", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "mixed_examples.png", dpi=110)
    plt.close(fig)


def learned_mix_examples():
    """Like mixed_examples(), but with the per-band weights the saved Spectrum Transformer (st.pt,
    best epoch) actually outputs for each source/target pair."""
    from suda.fourier import band_stats, spectrum
    from suda.models import SpectrumTransformer
    cfg = yaml.safe_load(open(ROOT / "configs/default.yaml"))["suda"]
    tf = eval_transform(224)
    masks = radial_band_masks(224, 224, cfg["n_bands"])
    for ds_name, data_dir in DATASETS.items():
        classes = json.loads((data_dir / "manifest.json").read_text())["classes"]
        src = LabeledFolder(data_dir / "source_train", classes, tf)
        tgt = UnlabeledFolder(data_dir / "target_train", tf)
        rng = np.random.default_rng(1)
        si, ti = rng.choice(len(src), 4, replace=False), rng.choice(len(tgt), 4, replace=False)
        xs = torch.stack([src[i][0] for i in si])
        xt = torch.stack([tgt[i] for i in ti])
        cols = [("source", xs), (f"target ({ds_name})", xt)]
        for seed in SEEDS:
            st = SpectrumTransformer(cfg["n_bands"], 6, cfg["st_dim"], cfg["st_heads"],
                                     cfg["init_mix"], cfg.get("max_mix", 1.0))
            st.load_state_dict(torch.load(ROOT / f"{RUNS_PREFIX}_{ds_name}" / f"suda_mobilenet_v2_s{seed}" / "st.pt",
                                          map_location="cpu", weights_only=True))
            st.eval()
            with torch.no_grad():
                stats = torch.cat([band_stats(spectrum(xs)[0], masks), band_stats(spectrum(xt)[0], masks)], 1)
                w = st(stats)
                cols.append((f"learned mix s{seed} (mean w={w.mean():.2f})", band_mix(xs, xt, w, masks)))
        fig, axes = plt.subplots(4, len(cols), figsize=(2.4 * len(cols), 9.2))
        for c, (name, imgs) in enumerate(cols):
            for r in range(4):
                axes[r, c].imshow(imgs[r].permute(1, 2, 0).clamp(0, 1).numpy())
                axes[r, c].axis("off")
            axes[0, c].set_title(name, fontsize=8)
        fig.suptitle(f"{ds_name}: source mixed with target using the saved Spectrum Transformer (best epoch)",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT / f"learned_mix_{ds_name}.png", dpi=110)
        plt.close(fig)


def main(argv=None):
    global OUT, DATASETS, METHODS, RUNS_PREFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_prefix", default="runs", help="runs -> runs_fog/, runs_v2 -> runs_v2_fog/")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--datasets", nargs="+", default=list(ALL_DATASETS), choices=list(ALL_DATASETS))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    OUT, RUNS_PREFIX, METHODS = Path(args.out), args.runs_prefix, tuple(args.methods)
    DATASETS = {k: ALL_DATASETS[k] for k in args.datasets}
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"device": str(DEVICE), "runs_prefix": RUNS_PREFIX}
    curves(summary)
    if RUNS_PREFIX == "runs":
        mixed_examples()
    else:
        learned_mix_examples()
    predictions_and_probe(summary)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
