"""SUDA v2 switches: information-maximization loss and adversarial-only Spectrum Transformer updates."""
import copy
import json
import math
import sys
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from suda.engine import Trainer, information_maximization  # noqa: E402

K = 5


def test_im_uniform_is_zero():
    assert abs(information_maximization(torch.zeros(8, K)).item()) < 1e-6


def test_im_prefers_confident_and_diverse():
    diverse = torch.eye(K) * 50                          # each sample confident, different classes
    collapsed = torch.zeros(K, K)
    collapsed[:, 0] = 50                                 # all confident, same class
    assert information_maximization(diverse).item() == pytest.approx(-math.log(K), abs=1e-4)
    assert information_maximization(collapsed).item() == pytest.approx(0.0, abs=1e-4)


def _trainer(st_grad, lambda_adv=0.1, lambda_im=1.0):
    cfg = yaml.safe_load(open(ROOT / "configs/default.yaml"))
    cfg = copy.deepcopy(cfg)
    cfg.update(image_size=32, pretrained=False)
    cfg["suda"].update(st_grad=st_grad, lambda_adv=lambda_adv, lambda_im=lambda_im)
    torch.manual_seed(0)
    return Trainer(cfg, "suda", "resnet18", K, torch.device("cpu"))


def _st_grad_norm(tr):
    torch.manual_seed(1)
    xs, xt = torch.rand(4, 3, 32, 32), torch.rand(4, 3, 32, 32)
    ys = torch.randint(0, K, (4,))
    # stop right after backward: record ST gradients instead of stepping
    tr.scaler.step = lambda opt: None
    logs = tr._step(xs, ys, xt, progress=0.5)
    norms = [p.grad.norm().item() for p in tr.st.parameters() if p.grad is not None]
    return sum(norms), logs


def test_adv_only_blocks_task_gradient_into_st():
    total, _ = _st_grad_norm(_trainer("adv_only", lambda_adv=0.0))
    assert total == 0.0                                 # no adversarial term -> ST gets nothing
    total_all, _ = _st_grad_norm(_trainer("all", lambda_adv=0.0))
    assert total_all > 0.0                              # v1: CE / consistency / IM reach ST
    total_adv, _ = _st_grad_norm(_trainer("adv_only", lambda_adv=0.1))
    assert total_adv > 0.0                              # v2: adversarial term reaches ST


def test_step_logs_disc_accuracy_and_band_weights():
    _, logs = _st_grad_norm(_trainer("adv_only"))
    assert 0.0 <= logs["disc_acc"] <= 1.0 and "im" in logs
    assert logs["w_bands"].shape == (32,)


def test_v1_config_has_v1_switches():
    v1 = yaml.safe_load(open(ROOT / "configs/suda_v1.yaml"))
    v2 = yaml.safe_load(open(ROOT / "configs/default.yaml"))
    assert v1["suda"]["lambda_im"] == 0.0 and v1["suda"]["st_grad"] == "all"
    v1["suda"].pop("lambda_im"), v1["suda"].pop("st_grad"), v2["suda"].pop("lambda_im"), v2["suda"].pop("st_grad")
    assert v1 == v2                                      # nothing else differs


def test_suda_run_saves_st_and_disc(tmp_path):
    import numpy as np
    from PIL import Image
    import build_dataset
    import train
    rng = np.random.default_rng(0)
    for c in ["bus", "suv", "taxi"]:
        d = tmp_path / "raw" / c
        d.mkdir(parents=True)
        for i in range(12):
            Image.fromarray((rng.random((40, 40, 3)) * 255).astype("uint8")).save(d / f"{i}.jpg")
    build_dataset.build(build_dataset.parse_args(["--raw_dir", str(tmp_path / "raw"),
                                                  "--out_dir", str(tmp_path / "data")]))
    train.main(["--method", "suda", "--backbone", "resnet18", "--no_pretrained",
                "--config", str(ROOT / "configs/default.yaml"), "--data_dir", str(tmp_path / "data"),
                "--epochs", "1", "--max_steps", "2", "--batch_size", "4", "--num_workers", "0",
                "--image_size", "32", "--device", "cpu", "--out_root", str(tmp_path / "runs")])
    run = next((tmp_path / "runs").iterdir())
    assert (run / "st.pt").exists() and (run / "disc.pt").exists()
    h = json.loads((run / "history.json").read_text())
    assert len(h[0]["w_bands"]) == 32 and "disc_acc" in h[0]


def _baseline_trainer(cfg_name):
    cfg = copy.deepcopy(yaml.safe_load(open(ROOT / "configs" / cfg_name)))
    cfg.update(image_size=32, pretrained=False)
    torch.manual_seed(0)
    return Trainer(cfg, "baseline", "resnet18", K, torch.device("cpu"))


def test_ablation_c_adds_im_to_baseline_only():
    torch.manual_seed(1)
    xs, xt = torch.rand(4, 3, 32, 32), torch.rand(6, 3, 32, 32)
    ys = torch.randint(0, K, (4,))
    plain = _baseline_trainer("default.yaml")            # no `baseline:` block -> plain baseline
    assert "im" not in plain._step(xs, ys, xt, progress=0.5)
    tr = _baseline_trainer("ablation_c_baseline_im.yaml")
    assert not hasattr(tr, "st") and not hasattr(tr, "disc")   # no spectral / adversarial modules
    logs = tr._step(xs, ys, xt, progress=0.5)
    assert "im" in logs and math.isfinite(logs["im"])
    assert logs["loss"] == pytest.approx(logs["ce"] + 1.0 * logs["im"], abs=1e-4)   # ramp = 1 at 50%


def test_ablation_c0_mixed_batch_without_im():
    torch.manual_seed(1)
    xs, xt = torch.rand(4, 3, 32, 32), torch.rand(6, 3, 32, 32) + 2.0   # target clearly shifted
    ys = torch.randint(0, K, (4,))

    def bn_mean_after_step(cfg_name):
        tr = _baseline_trainer(cfg_name)
        tr.scaler.step = lambda opt: None                # keep weights fixed; only BN stats update
        logs = tr._step(xs, ys, xt, progress=0.5)
        bn = next(m for m in tr.model.modules() if isinstance(m, torch.nn.BatchNorm2d))
        return logs, bn.running_mean.clone()

    plain_logs, plain_bn = bn_mean_after_step("default.yaml")
    logs, bn = bn_mean_after_step("ablation_c0_mixed_batch.yaml")
    assert "im" not in logs and "im" not in plain_logs
    assert logs["loss"] == pytest.approx(logs["ce"])
    assert not torch.allclose(bn, plain_bn)              # BatchNorm statistics include the target batch
