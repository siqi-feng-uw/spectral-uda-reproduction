"""diagnostics/adabn.py: BN re-estimation changes only BN running stats, never learned weights."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnostics"))

import adabn  # noqa: E402
from suda.models import Classifier  # noqa: E402


def test_reestimate_bn_changes_only_bn_buffers(monkeypatch):
    monkeypatch.setattr(adabn, "DEVICE", torch.device("cpu"))
    torch.manual_seed(0)
    model = Classifier("mobilenet_v2", 4, pretrained=False).eval()
    params = {k: v.clone() for k, v in model.named_parameters()}
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    before = bns[0].running_mean.clone()
    images = [torch.rand(3, 32, 32) + 1.0 for _ in range(10)]     # shifted inputs
    adabn.reestimate_bn(model, images, batch_size=4)
    assert all(torch.equal(params[k], v) for k, v in model.named_parameters())
    assert not torch.allclose(bns[0].running_mean, before)
    assert all(m.momentum == 0.1 for m in bns)                      # restored
    assert not model.training and not any(m.training for m in model.modules())
