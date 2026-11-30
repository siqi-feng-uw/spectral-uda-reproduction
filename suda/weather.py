"""Synthetic weather for building the target domain.

The target domain is made by applying a physically motivated haze model
(atmospheric scattering, as used for Foggy Cityscapes) plus overcast
lighting changes to clear-weather images:

    I(x) = J(x) * t(x) + A * (1 - t(x)),   t(x) = exp(-k * d(x))

J is the clear image, A the airlight (sky brightness), k the scattering
coefficient and d a depth proxy. Without real depth we use a vertical
gradient: the bottom of the frame is near, the top is far.

Only numpy and PIL are used so this file can be tested without torch.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image

PRESETS = {
    # k = scattering range, airlight range, saturation, gamma (>1 darker), blue tint
    "cloudy": dict(k=(0.35, 0.75), airlight=(0.70, 0.82), saturation=(0.55, 0.75),
                   gamma=(1.10, 1.30), tint=(0.00, 0.04)),
    "fog": dict(k=(1.10, 1.90), airlight=(0.82, 0.92), saturation=(0.45, 0.65),
                gamma=(1.00, 1.10), tint=(0.00, 0.02)),
}


@dataclass
class WeatherParams:
    preset: str
    k: float
    airlight: float
    saturation: float
    gamma: float
    tint: float


def sample_params(preset: str, rng: np.random.Generator) -> WeatherParams:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    p = PRESETS[preset]
    return WeatherParams(preset=preset, **{name: float(rng.uniform(*rng_)) for name, rng_ in p.items()})


def depth_proxy(h: int, w: int) -> np.ndarray:
    """Depth in [0.3, 1.0]: far (1.0) at the top row, near (0.3) at the bottom row."""
    col = np.linspace(1.0, 0.3, h, dtype=np.float32)[:, None]
    return np.repeat(col, w, axis=1)


def apply_weather(img: np.ndarray, params: WeatherParams) -> np.ndarray:
    """img: float32 HxWx3 in [0, 1]. Returns a float32 image in [0, 1]."""
    if img.dtype != np.float32:
        img = img.astype(np.float32)
    h, w, _ = img.shape
    t = np.exp(-params.k * depth_proxy(h, w))[..., None]
    out = img * t + params.airlight * (1.0 - t)

    gray = out.mean(axis=2, keepdims=True)
    out = gray + params.saturation * (out - gray)          # desaturate
    out = np.clip(out, 0.0, 1.0) ** params.gamma            # dim overcast light
    out[..., 0] *= 1.0 - params.tint                        # slight cool tint
    out[..., 2] *= 1.0 + params.tint
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def weather_pil(img: Image.Image, params: WeatherParams) -> Image.Image:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    out = apply_weather(arr, params)
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8))


def params_dict(params: WeatherParams) -> dict:
    return asdict(params)
