"""Backbones, Spectrum Transformer, domain discriminator, gradient reversal."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tvm

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BACKBONES = ("mobilenet_v2", "resnet18", "efficientnet_b0")


def _make_encoder(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    if name == "resnet18":
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        dim = m.fc.in_features
        m.fc = nn.Identity()
    elif name == "mobilenet_v2":
        m = tvm.mobilenet_v2(weights=tvm.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        dim = m.classifier[1].in_features
        m.classifier = nn.Identity()
    elif name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        dim = m.classifier[1].in_features
        m.classifier = nn.Identity()
    else:
        raise ValueError(f"unknown backbone {name!r}; choose from {BACKBONES}")
    return m, dim


class Classifier(nn.Module):
    """ImageNet-pretrained CNN + new linear head.

    Takes images in [0, 1] and normalises internally, so frequency-domain
    augmentation can run on raw pixel values before the model.
    """

    def __init__(self, backbone: str, num_classes: int, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        self.encoder, self.feat_dim = _make_encoder(backbone, pretrained)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.feat_dim, num_classes))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder((x - self.mean) / self.std)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        f = self.features(x)
        logits = self.head(f)
        return (logits, f) if return_features else logits


class SpectrumTransformer(nn.Module):
    """Predicts per-band mixing weights from source/target band statistics.

    Each frequency band is a token whose features are the mean
    log-amplitudes of the source and target image (2 x C values).
    Pipeline: 1x1 conv -> BatchNorm -> ReLU -> multi-head self-attention
    across bands -> 1x1 conv -> sigmoid. Output [B, n_bands] in (0, max_mix).
    """

    def __init__(self, n_bands: int = 32, in_ch: int = 6, dim: int = 64, heads: int = 4,
                 init_mix: float = 0.1, max_mix: float = 1.0):
        super().__init__()
        self.max_mix = max_mix
        self.proj = nn.Sequential(nn.Conv1d(in_ch, dim, 1), nn.BatchNorm1d(dim), nn.ReLU(inplace=True))
        self.pos = nn.Parameter(torch.zeros(1, n_bands, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Conv1d(dim, 1, 1)
        # start with a small amount of mixing so early training sees mostly clean images
        p = min(max(init_mix / max_mix, 1e-4), 1 - 1e-4)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, float(torch.logit(torch.tensor(p))))

    def forward(self, stats: torch.Tensor) -> torch.Tensor:
        h = self.proj(stats).transpose(1, 2) + self.pos          # [B, n, dim]
        a, _ = self.attn(h, h, h, need_weights=False)
        h = self.norm(h + a)
        return torch.sigmoid(self.out(h.transpose(1, 2))).squeeze(1) * self.max_mix


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    """Identity forward; multiplies the gradient by -lam backward (DANN)."""
    return _GradReverse.apply(x, lam)


class DomainDiscriminator(nn.Module):
    def __init__(self, feat_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feat_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(0.3),
                                 nn.Linear(hidden, 1))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.net(f).squeeze(1)


def count_params(*modules: nn.Module) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())
