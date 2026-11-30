"""Frequency-domain operations.

All spectra are *centred*: after fft2 we apply fftshift, so the DC
(lowest-frequency) component sits at (H//2, W//2) and frequency grows with
distance from the centre. Every mask in this file assumes that layout.
(The early prototype built centred masks on un-shifted spectra, so its
"low-frequency" bands were actually the highest frequencies.)

Images are float tensors in [0, 1] with shape [B, C, H, W]. Run these ops
in float32: half-precision FFTs only support power-of-two sizes on CUDA.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def spectrum(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return centred amplitude and phase of a real image batch."""
    f = torch.fft.fftshift(torch.fft.fft2(x.float(), dim=(-2, -1)), dim=(-2, -1))
    return f.abs(), torch.angle(f)


def reconstruct(amp: torch.Tensor, pha: torch.Tensor) -> torch.Tensor:
    """Inverse of `spectrum`: centred amplitude + phase -> real image."""
    f = torch.complex(amp * torch.cos(pha), amp * torch.sin(pha))
    f = torch.fft.ifftshift(f, dim=(-2, -1))
    return torch.fft.ifft2(f, dim=(-2, -1)).real


def radial_band_masks(h: int, w: int, n_bands: int, device=None) -> torch.Tensor:
    """One-hot masks [n_bands, H, W] splitting a centred spectrum into rings.

    Radius is normalised so the DC term is 0 and the corners are 1; band 0
    holds the lowest frequencies, band n_bands-1 the highest. Every
    frequency belongs to exactly one band.
    """
    ys = (torch.arange(h, device=device, dtype=torch.float32) - h // 2) / (h / 2)
    xs = (torch.arange(w, device=device, dtype=torch.float32) - w // 2) / (w / 2)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    r = torch.sqrt(yy ** 2 + xx ** 2) / math.sqrt(2.0)
    ids = (r * n_bands).floor().long().clamp(0, n_bands - 1)
    return F.one_hot(ids, n_bands).permute(2, 0, 1).float()


def fda(src: torch.Tensor, tgt: torch.Tensor, beta: float) -> torch.Tensor:
    """Fourier Domain Adaptation (Yang & Soatto, CVPR 2020).

    Replace the centred low-frequency square of half-width
    floor(min(H, W) * beta) in the source amplitude with the target
    amplitude; keep the source phase. beta <= 0 returns the source as is.
    """
    if beta <= 0:
        return src.clone()
    a_s, p_s = spectrum(src)
    a_t, _ = spectrum(tgt)
    h, w = src.shape[-2:]
    b = int(math.floor(min(h, w) * beta))
    ch, cw = h // 2, w // 2
    a = a_s.clone()
    a[..., ch - b:ch + b + 1, cw - b:cw + b + 1] = a_t[..., ch - b:ch + b + 1, cw - b:cw + b + 1]
    return reconstruct(a, p_s).clamp(0.0, 1.0)


def band_stats(amp: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Mean log-amplitude per channel per band: [B, C, H, W] -> [B, C, n_bands]."""
    la = torch.log1p(amp)
    return torch.einsum("bchw,nhw->bcn", la, masks) / masks.sum(dim=(-2, -1)).clamp_min(1.0)


def band_mix(src: torch.Tensor, tgt: torch.Tensor, weights: torch.Tensor,
             masks: torch.Tensor) -> torch.Tensor:
    """Blend amplitudes band by band, keeping the source phase.

    weights: [B, n_bands] in [0, 1]; 0 keeps the source amplitude of that
    band, 1 takes the target amplitude. Differentiable w.r.t. weights.
    """
    a_s, p_s = spectrum(src)
    a_t, _ = spectrum(tgt)
    wmap = torch.einsum("bn,nhw->bhw", weights, masks).unsqueeze(1)
    return reconstruct((1.0 - wmap) * a_s + wmap * a_t, p_s).clamp(0.0, 1.0)


def spectral_jitter(x: torch.Tensor, masks: torch.Tensor, sigma: float = 0.2) -> torch.Tensor:
    """Random per-band amplitude scaling (phase kept): an augmented view for
    multi-view consistency. Scales are drawn per image and per band."""
    a, p = spectrum(x)
    scale = (1.0 + sigma * torch.randn(x.shape[0], masks.shape[0], device=x.device)).clamp(0.5, 1.5)
    smap = torch.einsum("bn,nhw->bhw", scale, masks).unsqueeze(1)
    return reconstruct(a * smap, p).clamp(0.0, 1.0)
