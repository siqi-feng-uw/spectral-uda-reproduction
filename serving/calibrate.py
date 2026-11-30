"""Temperature scaling (Guo et al., ICML 2017) for a deployed run, fitted on SOURCE validation only.

    python3 serving/calibrate.py --model_dir runs_v2_fog/suda_mobilenet_v2_s2
    python3 serving/calibrate.py --model_dir ... --report_target   # also measure target_test (evaluation only)

Writes <model_dir>/calibration.json with the temperature T; the serving Predictor divides logits by T
when that file exists. T is chosen by minimising the negative log-likelihood of source_val labels,
subject to T >= --min_temperature (default 1.0): calibration may only LOWER confidence. Under
distribution shift models tend to become more confident, so raising confidence (T < 1) because
the clear-weather source data looks under-confident is the risky direction. NLL is convex in 1/T,
so the constrained optimum is max(min_temperature, unconstrained optimum).
--report_target only MEASURES confidence/ECE on target_test after T is fixed; it never changes T.
Temperature scaling does not change the argmax, so accuracy is identical before and after.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from suda.data import LabeledFolder, eval_transform  # noqa: E402
from suda.models import Classifier  # noqa: E402


def collect_logits(model, ds, device) -> tuple[torch.Tensor, torch.Tensor]:
    zs, ys = [], []
    with torch.no_grad():                         # no_grad (not inference_mode): logits feed autograd later
        for x, y in DataLoader(ds, batch_size=64, shuffle=False, num_workers=0):
            zs.append(model(x.to(device)).float().cpu())
            ys.append(y)
    return torch.cat(zs).double(), torch.cat(ys)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """argmin_T NLL(softmax(logits / T)), optimised over log T so T stays positive."""
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def constrained_temperature(logits: torch.Tensor, labels: torch.Tensor, min_t: float = 1.0) -> tuple[float, float]:
    """(T used, unconstrained T). NLL is convex in 1/T, so clamping the free optimum is exact."""
    t_free = fit_temperature(logits, labels)
    return max(min_t, t_free), t_free


def stats(logits: torch.Tensor, labels: torch.Tensor, t: float, n_bins: int = 15) -> dict:
    p = torch.softmax(logits / t, 1)
    conf, pred = p.max(1)
    correct = (pred == labels).double()
    ece = torch.zeros((), dtype=torch.float64)
    edges = torch.linspace(0, 1, n_bins + 1, dtype=torch.float64)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.double().mean() * (conf[m].mean() - correct[m].mean()).abs()
    return {"nll": round(float(torch.nn.functional.cross_entropy(logits / t, labels)), 4),
            "mean_conf": round(float(conf.mean()), 4), "accuracy": round(float(correct.mean()), 4),
            "ece_15bins": round(float(ece), 4)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--report_target", action="store_true",
                    help="also measure target_test before/after (evaluation only; T is not affected)")
    ap.add_argument("--min_temperature", type=float, default=1.0,
                    help="lower bound on T (1.0 = calibration may only lower confidence)")
    args = ap.parse_args(argv)
    run_dir = Path(args.model_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    classes, data_dir = cfg["run"]["classes"], ROOT / cfg["config"]["data_dir"]
    tf = eval_transform(int(cfg["config"]["image_size"]))
    device = torch.device("cpu")                                 # same device as serving
    model = Classifier(cfg["run"]["backbone"], len(classes), pretrained=False)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
    model.eval()

    z, y = collect_logits(model, LabeledFolder(data_dir / "source_val", classes, tf), device)
    t, t_free = constrained_temperature(z, y, args.min_temperature)
    out = {"temperature": round(t, 4), "temperature_unconstrained": round(t_free, 4),
           "min_temperature": args.min_temperature, "fitted_on": "source_val", "n": len(y),
           "method": "temperature scaling (Guo et al., ICML 2017), NLL minimisation, T >= min_temperature",
           "source_val_before": stats(z, y, 1.0), "source_val_after": stats(z, y, t),
           "note": "Calibrated on the source (clear-weather) domain only; confidence on the target "
                   "(weather) domain may still be overconfident."}
    if args.report_target:
        zt, yt = collect_logits(model, LabeledFolder(data_dir / "target_test", classes, tf), device)
        out["evaluation_only_target_test"] = {"before": stats(zt, yt, 1.0), "after": stats(zt, yt, t)}
    (run_dir / "calibration.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
