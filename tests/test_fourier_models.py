"""Frequency ops and SUDA modules (needs torch)."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from suda.fourier import (band_mix, band_stats, fda, radial_band_masks,  # noqa: E402
                          reconstruct, spectral_jitter, spectrum)
from suda.models import (Classifier, DomainDiscriminator, SpectrumTransformer,  # noqa: E402
                         count_params, grad_reverse)


@pytest.fixture
def imgs():
    g = torch.Generator().manual_seed(0)
    return torch.rand(2, 3, 64, 64, generator=g), torch.rand(2, 3, 64, 64, generator=g)


def test_roundtrip_is_lossless(imgs):
    x, _ = imgs
    a, p = spectrum(x)
    assert torch.allclose(reconstruct(a, p), x, atol=1e-5)


def test_spectrum_is_centred(imgs):
    a, _ = spectrum(imgs[0])
    # DC (mean intensity) is the largest coefficient and sits at the centre
    idx = a[0, 0].flatten().argmax().item()
    assert divmod(idx, 64) == (32, 32)


def test_bands_partition_low_to_high():
    m = radial_band_masks(64, 48, 32)
    assert m.shape == (32, 64, 48)
    assert torch.equal(m.sum(0), torch.ones(64, 48))          # each frequency in exactly one band
    assert m[0, 32, 24] == 1 and m[31, 0, 0] == 1               # DC in band 0, corner in last band


def test_fda_identity_cases(imgs):
    x, y = imgs
    assert torch.equal(fda(x, y, 0.0), x)
    assert torch.allclose(fda(x, x, 0.05), x.clamp(0, 1), atol=1e-5)
    assert not torch.allclose(fda(x, y, 0.05), x, atol=1e-3)


def test_band_mix_extremes(imgs):
    x, y = imgs
    m = radial_band_masks(64, 64, 32)
    assert torch.allclose(band_mix(x, y, torch.zeros(2, 32), m), x, atol=1e-5)
    a_full, _ = spectrum(band_mix(x, y, torch.ones(2, 32), m))
    a_y, _ = spectrum(y)
    # amplitude taken from y (up to clamping to [0, 1])
    assert torch.corrcoef(torch.stack([a_full.flatten(), a_y.flatten()]))[0, 1] > 0.99


def test_band_mix_is_differentiable(imgs):
    x, y = imgs
    m = radial_band_masks(64, 64, 32)
    w = torch.full((2, 32), 0.3, requires_grad=True)
    band_mix(x, y, w, m).mean().backward()
    assert w.grad is not None and w.grad.abs().sum() > 0


def test_spectral_jitter_shape_and_range(imgs):
    m = radial_band_masks(64, 64, 32)
    v = spectral_jitter(imgs[0], m, 0.2)
    assert v.shape == imgs[0].shape and v.min() >= 0 and v.max() <= 1


def test_spectrum_transformer_output(imgs):
    x, y = imgs
    m = radial_band_masks(64, 64, 32)
    stats = torch.cat([band_stats(spectrum(x)[0], m), band_stats(spectrum(y)[0], m)], 1)
    assert stats.shape == (2, 6, 32)
    st = SpectrumTransformer(32, 6, 64, 4, init_mix=0.1)
    w = st(stats)
    assert w.shape == (2, 32)
    assert torch.allclose(w, torch.full_like(w, 0.1), atol=1e-4)   # initial mixing level


def test_grad_reverse_flips_sign():
    x = torch.ones(3, requires_grad=True)
    grad_reverse(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.5))


@pytest.mark.parametrize("backbone", ["mobilenet_v2", "resnet18", "efficientnet_b0"])
def test_classifier_shapes(backbone):
    model = Classifier(backbone, 10, pretrained=False).eval()
    logits, f = model(torch.rand(2, 3, 96, 96), return_features=True)
    assert logits.shape == (2, 10) and f.shape == (2, model.feat_dim)
    assert DomainDiscriminator(model.feat_dim)(f).shape == (2,)


def test_extra_modules_are_small():
    st, d = SpectrumTransformer(), DomainDiscriminator(1280)
    backbone = Classifier("mobilenet_v2", 10, pretrained=False)
    assert count_params(st, d) < 0.25 * count_params(backbone)
