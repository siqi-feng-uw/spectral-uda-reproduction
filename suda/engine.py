"""Training loop for the three methods.

baseline : cross-entropy on clear source images only.
fda      : cross-entropy on source images whose low-frequency amplitude is
           swapped with a random target image (fixed beta).
suda     : Spectrum Transformer learns per-band source/target amplitude
           mixing; a domain discriminator behind a gradient-reversal layer
           pushes features (and, through the image, the mixing weights)
           towards domain invariance; two spectrally jittered views of each
           unlabeled target image must agree (multi-view consistency).
           v2 switches (post-diagnosis, not from Zhang et al. 2022):
           suda.lambda_im > 0 adds the SHOT information-maximization loss
           on the target views; suda.st_grad = "adv_only" trains the
           Spectrum Transformer with the adversarial term only. Missing
           keys mean v1 behaviour.
           baseline.mixed_batch = true (ablation C0) also passes the unlabeled
           target images through the network, so BatchNorm sees both domains;
           baseline.lambda_im > 0 (ablation C) adds the same IM loss on those
           plain target images. Neither uses any spectral module.

Model selection uses SOURCE validation only. Target labels are used once,
after training, to report results.
"""
from __future__ import annotations

import math
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import forever
from .fourier import band_mix, band_stats, fda, radial_band_masks, spectral_jitter, spectrum
from .metrics import classification_report
from .models import Classifier, DomainDiscriminator, SpectrumTransformer, count_params, grad_reverse

METHODS = ("baseline", "fda", "suda")


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def grl_lambda(progress: float) -> float:
    """DANN schedule: ramps 0 -> 1 so the adversary starts gently."""
    return 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0


def match_batch(xt: torch.Tensor, n: int) -> torch.Tensor:
    """Resize the target batch to n images (repeat or truncate)."""
    if len(xt) >= n:
        return xt[:n]
    reps = math.ceil(n / len(xt))
    return xt.repeat(reps, 1, 1, 1)[:n]


def symmetric_kl(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Each view is pulled towards the other's (detached) prediction."""
    la, lb = F.log_softmax(logits_a, 1), F.log_softmax(logits_b, 1)
    return 0.5 * (F.kl_div(lb, la.detach(), log_target=True, reduction="batchmean")
                  + F.kl_div(la, lb.detach(), log_target=True, reduction="batchmean"))


def information_maximization(logits: torch.Tensor) -> torch.Tensor:
    """SHOT IM loss (Liang et al., ICML 2020): mean per-sample entropy minus the
    entropy of the mean prediction. Minimising it makes predictions confident
    (first term) and diverse across the batch (second term). Range [-log K, log K];
    0 for uniform outputs, -log K for confident predictions spread evenly over K classes."""
    p = F.softmax(logits, 1)
    ent = -(p * F.log_softmax(logits, 1)).sum(1).mean()
    p_mean = p.mean(0)
    div = -(p_mean * torch.log(p_mean.clamp_min(1e-8))).sum()
    return ent - div


@torch.no_grad()
def evaluate(model: nn.Module, loader, device, classes) -> dict:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return classification_report(torch.cat(ys).numpy(), torch.cat(ps).numpy(), classes)


class Trainer:
    def __init__(self, cfg: dict, method: str, backbone: str, num_classes: int, device: torch.device):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.cfg, self.method, self.device = cfg, method, device
        # MPS has incomplete complex-number support: run FFT ops on CPU there
        self.fft_device = torch.device("cpu") if device.type == "mps" else device
        self.use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"

        self.model = Classifier(backbone, num_classes, pretrained=cfg.get("pretrained", True)).to(device)
        extra = []
        if method == "suda":
            s = cfg["suda"]
            self.masks = radial_band_masks(cfg["image_size"], cfg["image_size"], s["n_bands"], self.fft_device)
            self.st = SpectrumTransformer(s["n_bands"], 6, s["st_dim"], s["st_heads"],
                                          s["init_mix"], s.get("max_mix", 1.0)).to(self.fft_device)
            self.disc = DomainDiscriminator(self.model.feat_dim).to(device)
            extra = [self.st, self.disc]
        self.extra_modules = extra
        params = [p for m in [self.model, *extra] for p in m.parameters()]
        self.opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def param_overhead(self) -> dict:
        return {"backbone_params": count_params(self.model),
                "extra_params": count_params(*self.extra_modules) if self.extra_modules else 0}

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.float16) if self.use_amp else nullcontext()

    def _step(self, xs, ys, xt, progress: float) -> dict:
        cfg, dev = self.cfg, self.device
        logs = {}
        if self.method == "baseline":
            b = cfg.get("baseline", {})
            lambda_im = b.get("lambda_im", 0.0)
            if b.get("mixed_batch", False) or lambda_im > 0:
                # Ablations C / C0: source and unlabeled target images go through the network in one
                # batch, so BatchNorm sees both domains. C adds the IM loss on the plain target images;
                # C0 (lambda_im = 0) only has the mixed batch. No spectral module in either.
                with self._autocast():
                    logits = self.model(torch.cat([xs.to(dev), xt.to(dev)]))
                    ce = F.cross_entropy(logits[:len(xs)], ys)
                    loss = ce
                    if lambda_im > 0:
                        ramp = min(1.0, progress / max(b.get("im_warmup", 0.3), 1e-6))
                        im = information_maximization(logits[len(xs):].float())
                        loss = ce + lambda_im * ramp * im
                        logs["im"] = im.item()
                logs["ce"] = ce.item()
            else:
                with self._autocast():
                    loss = F.cross_entropy(self.model(xs.to(dev)), ys)
                logs["ce"] = loss.item()

        elif self.method == "fda":
            xt = match_batch(xt, len(xs))
            x_aug = fda(xs.to(self.fft_device), xt.to(self.fft_device), cfg["fda"]["beta"]).to(dev)
            with self._autocast():
                loss = F.cross_entropy(self.model(x_aug), ys)
            logs["ce"] = loss.item()

        else:  # suda
            s = cfg["suda"]
            fd = self.fft_device
            xs_f, xt_f = xs.to(fd), match_batch(xt, len(xs)).to(fd)
            a_s, _ = spectrum(xs_f)
            a_t, _ = spectrum(xt_f)
            stats = torch.cat([band_stats(a_s, self.masks), band_stats(a_t, self.masks)], 1).detach()
            w = self.st(stats)                                           # [B, n_bands]
            x_mix = band_mix(xs_f, xt_f, w, self.masks).to(dev)          # differentiable in w
            v1 = spectral_jitter(xt.to(fd), self.masks, s["jitter_sigma"]).to(dev)
            v2 = spectral_jitter(xt.to(fd), self.masks, s["jitter_sigma"]).flip(-1).to(dev)
            n_s, n_t = len(x_mix), len(v1)
            with self._autocast():
                logits, feats = self.model(torch.cat([x_mix, v1, v2]), return_features=True)
                ce = F.cross_entropy(logits[:n_s], ys)
                lam = grl_lambda(progress)
                d = self.disc(grad_reverse(feats[:n_s + n_t].float(), lam))
                dom = torch.cat([torch.ones(n_s, device=dev), torch.zeros(n_t, device=dev)])
                adv = F.binary_cross_entropy_with_logits(d.float(), dom)
                cons = symmetric_kl(logits[n_s:n_s + n_t].float(), logits[n_s + n_t:].float())
                ramp = min(1.0, progress / max(s.get("cons_warmup", 0.3), 1e-6))
                loss = ce + s["lambda_adv"] * adv + s["lambda_cons"] * ramp * cons
                lambda_im = s.get("lambda_im", 0.0)
                if lambda_im > 0:
                    im = information_maximization(logits[n_s:].float())     # both target views
                    loss = loss + lambda_im * ramp * im
                    logs["im"] = im.item()
            with torch.no_grad():
                d_acc_s = (d[:n_s] > 0).float().mean().item()
                d_acc_t = (d[n_s:] <= 0).float().mean().item()
            logs.update(ce=ce.item(), adv=adv.item(), cons=cons.item(), mix=w.mean().item(), grl=lam,
                        disc_acc=0.5 * (d_acc_s + d_acc_t), disc_acc_src=d_acc_s, disc_acc_tgt=d_acc_t,
                        w_bands=w.detach().mean(0).cpu())

        self.opt.zero_grad(set_to_none=True)
        st_grads = None
        if self.method == "suda" and self.cfg["suda"].get("st_grad", "all") == "adv_only":
            # v2: the Spectrum Transformer only follows the adversarial term (through the GRL);
            # the classification / consistency / IM gradients that reach w are discarded.
            st_params = list(self.st.parameters())
            st_grads = torch.autograd.grad(self.scaler.scale(self.cfg["suda"]["lambda_adv"] * adv),
                                           st_params, retain_graph=True, allow_unused=True)
        self.scaler.scale(loss).backward()
        if st_grads is not None:
            for p, g in zip(st_params, st_grads):
                p.grad = None if g is None else g.detach()
        self.scaler.step(self.opt)
        self.scaler.update()
        logs["loss"] = loss.item()
        return logs

    def fit(self, loaders, classes, epochs: int, max_steps: int | None = None, log=print):
        steps_per_epoch = len(loaders["source_train"])
        total = epochs * steps_per_epoch if max_steps is None else min(max_steps, epochs * steps_per_epoch)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=max(total, 1))
        tgt_iter = forever(loaders["target_train"])
        select = self.cfg.get("select_metric", "macro_f1")
        best, best_state, history, step = -1.0, None, [], 0
        t0 = time.time()
        for epoch in range(1, epochs + 1):
            for m in [self.model, *self.extra_modules]:
                m.train()
            sums, n = {}, 0
            for xs, ys in loaders["source_train"]:
                xt = next(tgt_iter)
                logs = self._step(xs, ys.to(self.device), xt, progress=step / max(total, 1))
                sched.step()
                step += 1
                n += 1
                for k, v in logs.items():
                    sums[k] = sums.get(k, 0.0) + v
                if max_steps is not None and step >= max_steps:
                    break
            val = evaluate(self.model, loaders["source_val"], self.device, classes)
            avg = {k: v / max(n, 1) for k, v in sums.items()}
            avg = {k: ([round(float(x), 5) for x in v] if torch.is_tensor(v) else v) for k, v in avg.items()}
            row = {"epoch": epoch, **avg,
                   "src_val_acc": val["accuracy"], "src_val_f1": val["macro_f1"],
                   "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1)}
            history.append(row)
            log(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                         for k, v in row.items() if not isinstance(v, list)))
            score = val["accuracy"] if select == "accuracy" else val["macro_f1"]
            if score > best:
                best = score
                best_state = {"epoch": epoch, "model": _cpu_state(self.model),
                              "extra": self._extra_states()}
            if max_steps is not None and step >= max_steps:
                break
        self.model.load_state_dict(best_state["model"])
        return {"history": history, "best_epoch": best_state["epoch"], "best_src_val": best,
                "train_seconds": round(time.time() - t0, 1), "state_dict": best_state["model"],
                "extra_state_dicts": best_state["extra"]}

    def _extra_states(self) -> dict:
        """Spectrum Transformer / discriminator weights (SUDA only), saved with the best epoch."""
        if self.method != "suda":
            return {}
        return {"st": _cpu_state(self.st), "disc": _cpu_state(self.disc)}


def _cpu_state(module: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
