# SUDA-Vehicle: spectral unsupervised domain adaptation for clear → fog / cloudy vehicle recognition

[![CI](https://github.com/siqi-feng-uw/spectral-uda-reproduction/actions/workflows/ci.yml/badge.svg)](https://github.com/siqi-feng-uw/spectral-uda-reproduction/actions/workflows/ci.yml)

This repository is an **independent re-implementation and extension** of the method in

> S. Feng, "A Lightweight Spectrum Unsupervised Domain Adaptation Framework for Cross-Domain
> Vehicle Recognition," in *2025 5th International Conference on Electronic Information Engineering
> and Computer Science (EIECS)*, IEEE, 2025, pp. 630–634.
> doi: [10.1109/EIECS67708.2025.11283528](https://doi.org/10.1109/EIECS67708.2025.11283528)

The original experiment code is not available, so the method was rebuilt from the paper's
description. This is not the code that produced the paper's tables, and the data differ, so the
numbers here are not directly comparable with the paper's (see
[Differences from the paper](#differences-from-the-paper)). The spectral design (Spectrum
Transformer with adversarial attention, multi-view spectral consistency) follows **Spectral UDA**
by Zhang et al. (CVPR 2022), applied here to cross-weather vehicle classification with lightweight
CNN backbones.

Extensions beyond the paper: a seeded synthetic cloudy/fog target domain, a 3-seed comparison
with FDA and a source-only baseline, label-free diagnostics, a modified SUDA with an
information-maximization loss (v2), ablations, an AdaBN baseline, and an inference service with tests, CI and
a Kubernetes deployment (`serving/`, `k8s/`).

If you use this repository, please cite the paper and Spectral UDA:

```bibtex
@inproceedings{feng2025lightweight,
  author    = {Feng, Siqi},
  title     = {A Lightweight Spectrum Unsupervised Domain Adaptation Framework for Cross-Domain Vehicle Recognition},
  booktitle = {2025 5th International Conference on Electronic Information Engineering and Computer Science (EIECS)},
  publisher = {IEEE},
  year      = {2025},
  pages     = {630--634},
  doi       = {10.1109/EIECS67708.2025.11283528}
}

@inproceedings{zhang2022spectral,
  author    = {Zhang, Jingyi and Huang, Jiaxing and Tian, Zichen and Lu, Shijian},
  title     = {Spectral Unsupervised Domain Adaptation for Visual Recognition},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2022}
}
```

## Summary of findings

All target numbers below are on synthetic fog / cloudy targets, MobileNetV2, mean over 3 seeds.
The data differ from the paper's, so these numbers are not directly comparable with the paper's
tables. On this repository's data, the gain comes from the IM loss, and the spectral modules have
no measurable effect.

1. **The gain of the modified SUDA (v2) comes from the IM loss (SHOT, Liang et al. 2020); the
   spectral modules have no measurable effect.** The IM loss alone, without any spectral module
   (ablation C), matches v2: 89.8 vs 90.1 on fog and 92.1 vs 92.2 on cloudy. The spectral changes
   alone (ablation B) stay below the source-only baseline.
2. **Simple AdaBN is on par with v2 and C.** Re-estimating the baseline's BatchNorm statistics on
   unlabeled target images needs no training. It gives 92.3 on fog and 92.7 on cloudy (baseline
   78.3 / 90.3; v2 90.1 / 92.2), and unlike v2 and C it is not overconfident. It was added as a
   standard baseline after the fact, with its rules fixed before it was run; on fog its margin
   over v2 is weak evidence with 3 seeds.
3. **Limits.** Both targets are synthetic, mostly global appearance changes: the kind of shift BN
   statistics correct most easily. These conclusions may not hold for real shifts such as
   viewpoint, background or a different mix of vehicle models. AdaBN also sacrifices the source
   domain (fog source-validation accuracy 96.2 → 44.4), so an adapted model is only valid for the
   domain its statistics come from.

Details: [Results](#results), [SUDA + IM (v2)](#suda--im-v2-post-diagnosis-modifications-not-from-the-original-paper),
the ablations, and [Baseline + AdaBN](#baseline--adabn-post-hoc-standard-baseline-added-2026-12-13).

## Task

Train a 10-class vehicle classifier on labeled **clear-weather** images (source) and adapt it to
synthetic bad-weather images (target) without any target labels. There are two target domains,
built from the same split: **fog** (a substantial shift, the main setting) and **cloudy** (a weak
shift, used as a control).

Classes: bus, family sedan, fire engine, heavy truck, jeep, minibus, racing car, SUV, taxi, truck.

## Methods

| Method | What it does |
|---|---|
| `baseline` | Cross-entropy on source images only. |
| `fda` | Fourier Domain Adaptation (Yang & Soatto, CVPR 2020): swap the centred low-frequency amplitude square (half-width `floor(min(H,W)·β)`) of each source image with a random target image; keep the source phase. Augmentation-only variant (no entropy minimisation or self-training). |
| `suda` | (1) Split the centred amplitude spectrum into **32 radial bands**. (2) A **Spectrum Transformer** (1×1 conv → BN → ReLU → 4-head self-attention over bands → 1×1 conv → sigmoid) reads source/target band statistics and outputs a per-band mixing weight; the source image is rebuilt from the mixed amplitude and its own phase. (3) A **domain discriminator behind a gradient-reversal layer** makes features domain-invariant; its reversed gradient also flows through the mixed image into the Spectrum Transformer (adversarial spectral attention). (4) **Multi-view consistency**: two spectrally jittered views of each unlabeled target image must give the same prediction (symmetric KL). |

`baseline+adabn` (`scripts/eval_adabn.py`, added after the fact) takes the trained baseline and only
re-estimates its BatchNorm statistics on unlabeled target images (see
[Baseline + AdaBN](#baseline--adabn-post-hoc-standard-baseline-added-2026-12-13)).

At test time all three methods use only the plain classifier: SUDA's extra modules are
training-only, so inference cost is identical to the baseline. The extra parameter count is
reported in every `metrics.json` (`extra_params`).

## Data

Data: a 10-class vehicle-type image set (1,400 train / 200 test, 160 images per class) that circulates in Chinese ML communities (e.g. Baidu PaddlePaddle/AI Studio course materials). The original author and license could not be determined, so no images are redistributed here. Place the images as data/raw/<class>/ and run scripts/build_dataset.py.

The class folders must be named exactly `SUV`, `bus`, `family sedan`, `fire engine`,
`heavy truck`, `jeep`, `minibus`, `racing car`, `taxi`, `truck`. The original train/test division
is not used: all 1,600 images are pooled and re-split as below, and one exact duplicate is dropped
by the build script.

`scripts/build_dataset.py` turns a folder of class subfolders into four **disjoint** splits,
stratified per class with a fixed seed:

| Split | Weather | Labels | Used for |
|---|---|---|---|
| `source_train` | clear | yes | training |
| `source_val` | clear | yes | model selection |
| `target_train` | synthetic fog or cloudy | **no** (flat folder) | unlabeled adaptation |
| `target_test` | synthetic fog or cloudy | yes | final evaluation only |

Both target domains are synthesised with the atmospheric scattering model
`I = J·t + A·(1 − t)`, `t = exp(−k·d)` (as in Foggy Cityscapes) with a vertical depth proxy,
plus desaturation, dimming and a slight cool tint. `--preset fog` uses stronger scattering and
brighter airlight than `--preset cloudy` (ranges in `suda/weather.py`). Both are built from the
same seed-0 split, so every image lands in the same split in both datasets. Per-image parameters are logged in
`meta/weather_params.json`. Target-train labels go to `meta/` for analysis only; the training
code never reads them.

## Quick start

Tested with Python 3.9 (macOS, Apple silicon) and Python 3.11 (Linux, CI), PyTorch 2.8.0 /
torchvision 0.23.0; `requirements-ci.txt` pins the exact versions used by CI.

```bash
git clone https://github.com/siqi-feng-uw/spectral-uda-reproduction.git
cd spectral-uda-reproduction
pip install -r requirements.txt
python -m pytest -q                                   # ~1 min, fake data, no downloads

# 1. build both datasets from data/raw/<class>/ (see Data for the source images)
python scripts/build_dataset.py --raw_dir data/raw --out_dir data/processed                    # cloudy
python scripts/build_dataset.py --raw_dir data/raw --out_dir data/processed_fog --preset fog   # fog
# scripts/train.py reads data/processed by default; use --data_dir data/processed_fog for fog.
# The experiment scripts in experiments/ expect both folders.

# 2. one run (configs/default.yaml = SUDA + IM, v2)
python scripts/train.py --method suda --backbone mobilenet_v2 --seed 0 --data_dir data/processed_fog

# 3. the reported results (MobileNetV2, fog and cloudy, 3 seeds; run in the background)
python3 experiments/launch_detached.py experiments/run_mobilenet_v2.sh   # baseline, FDA, SUDA v1
python3 experiments/launch_detached.py experiments/run_suda_v2.sh        # SUDA + IM (v2)
python3 experiments/launch_detached.py experiments/run_ablation.sh       # ablations A, B
python3 experiments/launch_detached.py experiments/run_ablation_c.sh     # ablations C, C0
python3 scripts/eval_adabn.py                                            # baseline + AdaBN (no training)

# optional: all 3 backbones (3 methods x 3 backbones x 3 seeds; only MobileNetV2 was run here)
bash scripts/run_all.sh
# optional: FDA beta sensitivity
bash scripts/sweep_beta.sh mobilenet_v2
```

`launch_detached.py` uses macOS `caffeinate`; on Linux, run the `.sh` scripts directly with `bash`.

Each run writes `runs/<method>_<backbone>_s<seed>/` with `config.json`, `train.log`,
`history.json`, `metrics.json` (accuracy, macro-F1, per-class recall, confusion matrix),
`confusion_target.png` and `best.pt`.

Device is picked automatically (CUDA → Apple MPS → CPU). On MPS the FFT operations run on the CPU
because complex-number support there is incomplete. Mixed precision is used on CUDA only.

## Evaluation protocol

- The checkpoint is chosen by **source-validation** macro-F1. Target labels are never used for
  model or hyper-parameter selection.
- Every setting is run with **3 seeds**; `results.md` reports mean ± sample standard deviation.
  With a few hundred test images, differences smaller than about one standard deviation should
  not be read as real improvements.

## Results

Measured on 2026-11-27 (Apple M-series, MPS). MobileNetV2 only so far; ResNet-18 and
EfficientNet-B0 have not been run yet. Settings: `configs/default.yaml` (30 epochs, AdamW,
cosine schedule), seeds 0/1/2, FDA β = 0.01 fixed in advance (not tuned). Checkpoints chosen by
source-validation macro-F1. Mean ± sample std over 3 seeds; target test set = 320 images.

Two target domains were built from the **same** seed-0 split (every image lands in the same split;
only the weather effect differs), so the two tables share their source data and their baseline
models are identical. Reproduce with `python3 experiments/launch_detached.py`
(`experiments/run_mobilenet_v2.sh`); tables are `results_fog.md` and `results_cloudy.md`.

**Fog target (`--preset fog`)**

| Method | Target Acc (%) | Target Macro-F1 (%) | Source-val Acc (%) | Train time / run |
|---|---|---|---|---|
| baseline | 78.3 ± 2.5 | 78.3 ± 2.5 | 96.2 ± 0.0 | ~2.4 min |
| fda (β=0.01) | **85.1 ± 1.7** | **84.6 ± 1.6** | 94.2 ± 0.4 | ~3.3 min |
| suda | 69.2 ± 3.9 | 68.6 ± 3.2 | 95.4 ± 0.4 | ~10.4 min |

**Cloudy target (`--preset cloudy`, weak shift — control)**

| Method | Target Acc (%) | Target Macro-F1 (%) | Source-val Acc (%) | Train time / run |
|---|---|---|---|---|
| baseline | **90.3 ± 0.9** | **90.3 ± 1.0** | 96.2 ± 0.0 | ~2.4 min |
| fda (β=0.01) | 88.3 ± 1.5 | 88.0 ± 1.5 | 96.0 ± 0.4 | ~3.2 min |
| suda | 86.7 ± 1.7 | 86.7 ± 1.8 | 95.4 ± 0.7 | ~10.6 min |

What the numbers say:

- **Size of the shift.** The source-only baseline drops 5.9 points from source validation to the
  cloudy target and 17.9 points to the fog target. Cloudy is a weak shift, fog a substantial one.
- **Weak shift: adaptation does not help.** On cloudy, both FDA (−2.0) and SUDA (−3.6) are below
  the baseline. With a small domain gap there is little to adapt, and the extra augmentation costs
  some accuracy.
- **Strong shift: FDA helps, this SUDA implementation hurts.** On fog, FDA improves on the
  baseline by +6.8 points (about 2.7 baseline standard deviations). SUDA is 9.1 points *below* the
  baseline and has the largest seed variance. This result is reported as measured; it has not been
  tuned on the target set, and its cause has not been diagnosed yet.
- **Source validation does not predict target accuracy.** The baseline has the best
  source-validation score in both settings, yet FDA is best on the fog target. Selecting by source
  validation is the protocol used here (no target labels), but it cannot detect which method
  transfers best.
- The paper reports 72% → 78% for SUDA on MobileNetV2. This setup does not show that gain; the
  data and implementation differ from the paper's (see below), so the numbers are not directly
  comparable.

The `suda` rows above are **SUDA v1**: the implementation described in *Methods*, run before any
diagnosis. A modified version ("SUDA + IM", v2) and its results are in the section after the diagnosis.

### SUDA v1 diagnosis (no target labels)

`diagnostics/suda_diagnostics.py` re-runs the saved checkpoints on the **unlabeled** `target_train`
split and reads the training logs; no model is retrained and no target class label is used.
Outputs are in `diagnostics/out/`.

| Fog, per seed | baseline | FDA | SUDA v1 |
|---|---|---|---|
| Mean max-softmax confidence on target | 0.72–0.80 | 0.84–0.85 | **0.22–0.25** |
| Largest predicted-class share (balanced split: 0.10) | 0.13–0.17 | 0.12–0.13 | 0.20–0.22 (all "truck") |
| Domain probe accuracy (linear, source-val vs target features) | 0.88–0.94 | 0.88–0.96 | **0.997–1.000** |

On cloudy the same pattern is milder (SUDA v1 confidence 0.60–0.63 vs 0.86–0.91 for the baseline;
probe 0.88–0.90 vs 0.68–0.76).

Reading: SUDA v1 predicts near-uniform distributions on fog images, which trivially satisfies the
multi-view consistency loss (it fell to ~0.01). The discriminator's BCE stayed below chance
(ln 2) for the whole run and the features are *more* domain-separable than the baseline's. The
mean mixing weight fell from 0.10 to 0.06–0.08 (fog), so the classifier saw almost unchanged source
images. Limits: v1 did not log discriminator accuracy or per-band weights, and did not save the
Spectrum Transformer or discriminator weights.

## SUDA + IM (v2): post-diagnosis modifications (not from the original paper)

In tables this method is called **"SUDA + IM"** (a modified SUDA), not "SUDA".

**v2 = v1 + two modifications chosen after the diagnosis above. They are not part of Zhang et al.
(CVPR 2022), and they were made after the v1 target-test results had been seen.** Their test
numbers should be read with that in mind.

The original paper was checked first (arXiv v2): its multi-view loss (Eq. 7) is a distance between
the two views' predictions, with no entropy term, and Algorithm 1 updates the Spectrum Transformer
with the full objective, including the classification loss. So neither change below "restores" the
original method.

1. **Information Maximization (IM) loss** on the two target views, from SHOT (Liang et al.,
   ICML 2020): mean per-sample prediction entropy minus the entropy of the batch-mean prediction.
   It rewards confident and diverse target predictions, which removes the uniform-output solution.
   Weight fixed at `lambda_im = 1.0` (a common default) and **not tuned on the target set**; it
   follows the same warm-up ramp as the consistency loss. The consistency loss is kept.
2. **Spectrum Transformer updated by the adversarial objective only.** In v1 the classification
   loss also reached the mixing weights and pushed them down. In v2 the Spectrum Transformer's
   gradient comes only from `lambda_adv · L_adv` (through the gradient-reversal layer); the
   classifier and discriminator are trained as before.

v2 also logs discriminator accuracy and the mean per-band mixing weights per epoch, and saves the
Spectrum Transformer and discriminator weights. Config: `configs/default.yaml` (v2);
`configs/suda_v1.yaml` reproduces v1.

### Pre-registered success criteria (written 2026-11-28, before any v2 run)

v2 is judged on label-free criteria, measured with `diagnostics/suda_diagnostics.py` on the
unlabeled `target_train` split exactly as for v1. Thresholds were fixed before training v2:

| # | Criterion | Fog | Cloudy |
|---|---|---|---|
| C1 | Mean target confidence (mean of 3 seeds) | ≥ 0.50 (v1: 0.23) | ≥ 0.75 (v1: 0.62) |
| C2 | Largest predicted-class share, **every** seed | ≤ 0.17 (v1: 0.20–0.22) | ≤ 0.15 (v1: 0.13–0.14) |
| C3 | Domain probe accuracy (mean of 3 seeds) | < 0.95 (v1: 0.999) | < 0.85 (v1: 0.89) |

The C2 and C3 thresholds are set at the baseline's level (fog baseline: max share up to 0.17,
probe up to 0.94). v2's target-test accuracy will be reported whatever it is, next to v1, and
whether each criterion passed will be reported next to it. Target-test accuracy is not one of the
criteria, and nothing is tuned after the v2 runs.

### SUDA + IM (v2) results (measured 2026-11-29)

Same data, seeds (0/1/2), 30 epochs and selection rule (source-validation macro-F1) as v1.
Reproduce with `python3 experiments/launch_detached.py experiments/run_suda_v2.sh`; tables are
`results_v2_fog.md` and `results_v2_cloudy.md`, diagnostics are in `diagnostics/out_v2/`.

**Pre-registered criteria: all three pass on both target domains** (unlabeled `target_train`,
values per seed s0 / s1 / s2):

| # | Fog: measured | Fog | Cloudy: measured | Cloudy |
|---|---|---|---|---|
| C1 confidence (mean ≥ 0.50 / ≥ 0.75) | 0.995 / 0.967 / 0.990 (mean 0.984) | pass | 0.992 / 0.992 / 0.998 (mean 0.994) | pass |
| C2 largest class share (each ≤ 0.17 / ≤ 0.15) | 0.120 / 0.110 / 0.115 | pass | 0.107 / 0.110 / 0.107 | pass |
| C3 domain probe (mean < 0.95 / < 0.85) | 0.812 / 0.947 / 0.784 (mean 0.848) | pass; seed 1 (0.947) only marginally | 0.650 / 0.631 / 0.591 (mean 0.624) | pass |

*Note on the probe (C3).* The first cloudy diagnosis printed scikit-learn overflow / divide-by-zero
warnings. The features were already standardized (a `StandardScaler` fitted inside each CV fold).
The warnings come from NumPy 2.0.2 with Apple Accelerate, which raises these flags in matmul even
for small random, finite matrices while still returning finite results. The probe now runs on
float64 features, asserts that inputs and scores are finite, and silences these flags only around
the fit. All 24 probe values (v1 and v2) were recomputed: none changed. An independent
implementation (PyTorch LBFGS, same folds and standardization) gives identical values on the four
runs checked.

**Fog target** (target test set, 320 images; mean ± std over 3 seeds)

| Method | Target Acc (%) | Target Macro-F1 (%) | Source-val Acc (%) | Train time / run |
|---|---|---|---|---|
| baseline | 78.3 ± 2.5 | 78.3 ± 2.5 | 96.2 ± 0.0 | ~2.4 min |
| fda (β=0.01) | 85.1 ± 1.7 | 84.6 ± 1.6 | 94.2 ± 0.4 | ~3.3 min |
| SUDA v1 | 69.2 ± 3.9 | 68.6 ± 3.2 | 95.4 ± 0.4 | ~10.4 min |
| **SUDA + IM (v2)** | **90.1 ± 1.8** | **90.0 ± 1.9** | 96.0 ± 0.7 | ~15.6 min |
| baseline + AdaBN *(post-hoc standard baseline, see below)* | 92.3 ± 1.3 | 92.3 ± 1.3 | 44.4 ± 6.6 (target BN stats) | no extra training |

Per seed: 91.6 / 88.1 / 90.6.

**Cloudy target** (weak shift)

| Method | Target Acc (%) | Target Macro-F1 (%) | Source-val Acc (%) | Train time / run |
|---|---|---|---|---|
| baseline | 90.3 ± 0.9 | 90.3 ± 1.0 | 96.2 ± 0.0 | ~2.4 min |
| fda (β=0.01) | 88.3 ± 1.5 | 88.0 ± 1.5 | 96.0 ± 0.4 | ~3.2 min |
| SUDA v1 | 86.7 ± 1.7 | 86.7 ± 1.8 | 95.4 ± 0.7 | ~10.6 min |
| **SUDA + IM (v2)** | **92.2 ± 0.8** | **92.1 ± 0.8** | 96.0 ± 0.4 | ~14.7 min |
| baseline + AdaBN *(post-hoc standard baseline, see below)* | 92.7 ± 0.7 | 92.6 ± 0.6 | 90.4 ± 1.6 (target BN stats) | no extra training |

Per seed: 91.9 / 91.6 / 93.1.

The baseline, FDA and SUDA v1 rows are the v1-phase results above, unchanged. The baseline + AdaBN
row was added on 2026-12-13 as a post-hoc standard baseline; its rules and caveats are in
[Baseline + AdaBN](#baseline--adabn-post-hoc-standard-baseline-added-2026-12-13).

What the training logs show (no target labels involved):

- **Discriminator.** Accuracy starts at 0.82–0.87 (fog) / 0.73–0.76 (cloudy) and ends at
  0.52–0.58 / 0.47–0.56, with BCE near ln 2, so it ends near chance. In v1 it stayed ahead of the
  feature extractor for the whole run.
- **Mixing weights.** Fog: the mean weight rises from 0.10 to a peak of 0.15–0.19 and ends at
  0.03–0.05; the low-frequency bands are mixed more than the high-frequency ones. Cloudy: the peak is
  0.42–0.48, the final value 0.10–0.20, and the bands are nearly flat. Routing only the adversarial
  gradient to the Spectrum Transformer did **not** keep the mixing strong to the end: it decays
  once the discriminator is near chance.
- **IM loss** ends near −2.14 (lower bound −log 10 ≈ −2.30): target predictions are confident
  and spread over the classes.

Limitations:

- **Ablation done afterwards.** Both modifications were first added together. A later ablation
  (next section, run 2026-12-01) attributes most of the gain to the IM loss.
- **Overconfidence on the target domain.** On the unlabeled `target_train` images, which the IM
  loss trains on, mean confidence is 0.97–0.998. On the held-out `target_test` (measured for
  evaluation only) it is 0.92–0.96 against 88.1–93.1% accuracy. Confidence exceeds accuracy by
  2.8–3.8 points in all 6 runs (ECE 0.037–0.060). The source-only baseline on fog is not
  systematically overconfident (gap −6.1 to +2.1 points). An earlier summary compared the
  0.97–0.99 training-set confidence with test accuracy; the held-out numbers above are the correct
  comparison.
- **Weak evidence on cloudy.** On cloudy, SUDA + IM is 1.9 points above the baseline, only about
  twice the baseline's seed std (0.9) with 3 seeds. It does not establish that adaptation helps
  under a weak shift; the v1 conclusion "adaptation does not help on cloudy" holds for FDA and SUDA
  v1 only. On fog the margin is larger (+11.8 vs the baseline, +5.0 vs FDA).
- **Designed after seeing v1 test results.** The pre-registered label-free criteria limit, but do
  not remove, the risk that the method was shaped to the test set.
- MobileNetV2 only; about 1.5× the training time of SUDA v1.

### Ablation of the two v2 changes (analysis only, run 2026-12-01)

This is analysis after the fact. It does **not** change the v2 result or conclusion above, and
no setting was chosen from it. Same Mac (MPS), same data, same 30 epochs, same seeds 0–2 and
same source-validation model selection as baseline, v1 and v2. Configs:
`configs/ablation_a_im_only.yaml`, `configs/ablation_b_adv_st.yaml`; runner
`experiments/run_ablation.sh`.

| Variant | IM loss | ST gradient | Fog Acc (%) | Fog Macro-F1 (%) | Cloudy Acc (%) | Cloudy Macro-F1 (%) |
|---|---|---|---|---|---|---|
| Baseline (source only) | – | – | 78.3 ± 2.5 | 78.3 ± 2.5 | 90.3 ± 0.9 | 90.3 ± 1.0 |
| SUDA v1 | no | all losses | 69.2 ± 3.9 | 68.6 ± 3.2 | 86.7 ± 1.7 | 86.7 ± 1.8 |
| A: v1 + IM loss | yes | all losses | 90.4 ± 0.4 | 90.2 ± 0.5 | 91.1 ± 0.5 | 91.0 ± 0.5 |
| B: v1 + adversarial-only ST | no | adversarial only | 72.4 ± 1.0 | 71.5 ± 0.7 | 85.5 ± 3.3 | 85.5 ± 3.2 |
| SUDA + IM (v2) = both | yes | adversarial only | 90.1 ± 1.8 | 90.0 ± 1.9 | 92.2 ± 0.8 | 92.1 ± 0.8 |

Target-test accuracy, mean ± sample std over 3 seeds (MobileNetV2). Per seed (accuracy, best
epoch by source validation):

| Variant | Fog s0 / s1 / s2 | Cloudy s0 / s1 / s2 |
|---|---|---|
| Baseline | 75.9 (18) / 80.9 (12) / 78.1 (6) | 89.4 (18) / 90.3 (12) / 91.2 (6) |
| SUDA v1 | 64.7 (7) / 71.6 (10) / 71.2 (6) | 86.6 (11) / 88.4 (12) / 85.0 (14) |
| A | 90.6 (20) / 90.0 (9) / 90.6 (8) | 91.2 (9) / 90.6 (9) / 91.6 (6) |
| B | 71.6 (4) / 72.2 (5) / 73.4 (6) | 86.6 (22) / 88.1 (6) / 81.9 (17) |
| v2 | 91.6 (19) / 88.1 (8) / 90.6 (15) | 91.9 (12) / 91.6 (12) / 93.1 (27) |

What the ablation shows:

- **The IM loss accounts for almost all of the gain.** Adding it alone to v1 (A) gives
  +21.2 points on fog (69.2 → 90.4) and +4.4 on cloudy (86.7 → 91.1), and A is within noise of
  v2 on fog (90.4 vs 90.1).
- **The adversarial-only Spectrum Transformer update alone does not fix v1.** B stays below the
  source-only baseline on both datasets (fog 72.4 vs 78.3; cloudy 85.5 vs 90.3) and is close to
  v1 (fog +3.2, cloudy −1.2, both within about one v1 std). On fog its best source-val epochs are
  4–6, i.e. it degrades early like v1.
- **Combining them (v2 vs A):** fog −0.3 (per seed +1.0 / −1.9 / 0.0), cloudy +1.1 (per seed
  +0.7 / +1.0 / +1.5). The cloudy difference has the same sign in all three seeds but is only
  1.5–2× the seed std (0.5–0.8); with 3 seeds this is weak evidence at most that the ST change helps. The most direct reading is that
  v2's result is essentially the IM loss; the ST change is at most a small effect.
- For reference, FDA (β = 0.01) reaches 85.1 ± 1.7 on fog and 88.3 ± 1.5 on cloudy (v1 table
  above); A and v2 are above it on both.
- Same caveats as v2: the IM loss was added after seeing v1's target results, and it makes the
  model overconfident on the target domain. A was not checked against the pre-registered
  label-free criteria, and it is not deployed.

### Controls without any spectral module: C and C0 (analysis only, run 2026-12-13)

Two more controls separate the IM loss from the side effect of putting target images in the
training batch. Neither has a Spectrum Transformer, band mixing, spectral jitter or
discriminator; both use `--method baseline`.

- **C:** source cross-entropy plus the IM loss on the plain unlabeled target images
  (`configs/ablation_c_baseline_im.yaml`). Source and target images share one batch, so
  BatchNorm sees both domains in training. The IM weight and ramp are the same as v2's.
- **C0:** the same mixed batch, but no IM loss (`configs/ablation_c0_mixed_batch.yaml`). The
  target images only pass through the network, so the only change from the plain baseline is
  what BatchNorm sees.

Runner: `experiments/run_ablation_c.sh`. Everything else is the same as above: same Mac, data,
30 epochs, seeds 0–2 and source-validation model selection. Each run took about 4.5–5 min of
training. This analysis was run after v2 and does not change its result or conclusion.

| Variant | Spectral modules | Target images in batch | IM loss | Fog Acc (%) | Fog Macro-F1 (%) | Cloudy Acc (%) | Cloudy Macro-F1 (%) |
|---|---|---|---|---|---|---|---|
| Baseline (source only) | no | no | no | 78.3 ± 2.5 | 78.3 ± 2.5 | 90.3 ± 0.9 | 90.3 ± 1.0 |
| C0: mixed batch | no | yes | no | 64.0 ± 1.2 | 62.4 ± 1.3 | 86.5 ± 1.6 | 86.4 ± 1.7 |
| C: mixed batch + IM loss | no | yes | yes | 89.8 ± 2.2 | 89.7 ± 2.3 | 92.1 ± 1.2 | 92.0 ± 1.2 |
| A: v1 + IM loss | yes | yes | yes | 90.4 ± 0.4 | 90.2 ± 0.5 | 91.1 ± 0.5 | 91.0 ± 0.5 |
| SUDA + IM (v2) | yes | yes | yes | 90.1 ± 1.8 | 90.0 ± 1.9 | 92.2 ± 0.8 | 92.1 ± 0.8 |

Per seed (target-test accuracy, best epoch by source validation):

| Variant | Fog s0 / s1 / s2 | Cloudy s0 / s1 / s2 |
|---|---|---|
| C0 | 63.1 (22) / 65.3 (12) / 63.4 (9) | 84.7 (21) / 87.8 (4) / 86.9 (5) |
| C | 89.4 (9) / 87.8 (6) / 92.2 (10) | 91.6 (16) / 91.3 (9) / 93.4 (21) |

What the controls show:

- **BatchNorm seeing target images does not explain the gain; on its own it hurts.** C0 is
  below the source-only baseline on both datasets: fog 64.0 vs 78.3 (−14.3) and cloudy 86.5 vs
  90.3 (−3.8). Its source-validation accuracy is unchanged (96.7 / 96.5).
  - *AdaBN diagnostic (2026-12-13, no retraining; `diagnostics/adabn.py`, output in
    `diagnostics/out_adabn/`).* For the saved best checkpoints of baseline and C0, only the BN
    running statistics were re-estimated, all weights stayed as saved. Two re-estimates were tried:
    from the unlabeled `target_train` images (AdaBN), and from `source_train` as a procedure check.
    The re-estimate used a cumulative average, with only the BN layers in train mode. Target-test
    accuracy, mean ± std over 3 seeds:

    | | Stored BN stats | BN from source_train | AdaBN (target_train) |
    |---|---|---|---|
    | Fog, baseline | 78.3 ± 2.5 | 80.6 ± 1.4 | 92.3 ± 1.3 |
    | Fog, C0 | 64.0 ± 1.2 | 27.4 ± 2.5 | 88.6 ± 0.4 |
    | Cloudy, baseline | 90.3 ± 0.9 | 90.9 ± 0.3 | 92.7 ± 0.7 |
    | Cloudy, C0 | 86.5 ± 1.6 | 78.5 ± 7.9 | 91.2 ± 1.4 |

    Per seed, stored → AdaBN:
    - fog baseline 75.9 → 91.9, 80.9 → 93.8, 78.1 → 91.2;
    - fog C0 63.1 → 88.4, 65.3 → 88.4, 63.4 → 89.1;
    - cloudy baseline 89.4 → 92.5, 90.3 → 93.4, 91.2 → 92.2;
    - cloudy C0 84.7 → 90.9, 87.8 → 92.8, 86.9 → 90.0.

    The "stored" column reproduces the reported numbers exactly.

    Reading:
    - **Most of C0's deficit comes from its BN statistics.** With AdaBN, the gap to the baseline
      shrinks from −14.3 to −3.7 on fog and from −3.8 to −1.5 on cloudy.
    - **A smaller part is in the learned features.** On fog, all three C0 seeds stay below all
      three baseline seeds after AdaBN.
    - **C0's features are much further from the source domain than the baseline's.** With
      source-only statistics, C0 collapses on the fog target (27.4) while the baseline does not
      (80.6). This fits the hypothesis that, in a mixed batch, the source loss reaches the target
      activations through the batch mean and variance. The network can then move target features
      freely, and nothing in the loss constrains how they are classified. The mixed running stats
      only partly correct this offset. The diagnostic does not prove this mechanism.
    - **Side finding.** AdaBN alone on the plain baseline is on par with v2 and C. It was then
      added as a formal post-hoc baseline with fixed rules; see
      [Baseline + AdaBN](#baseline--adabn-post-hoc-standard-baseline-added-2026-12-13).
- **The IM loss gives the gain, even without any spectral module.** C vs C0 is +25.8 on fog and
  +5.6 on cloudy. C vs the plain baseline is +11.5 on fog and +1.8 on cloudy.
- **The spectral modules add nothing measurable once the IM loss is present.** C vs v2 is −0.3
  on fog (per seed −2.2 / −0.3 / +1.6) and −0.1 on cloudy (−0.3 / −0.3 / +0.3). C vs A is −0.6
  on fog and +1.0 on cloudy. All of these differences are within the seed std.
- Together with ablations A and B: in this setup the v2 result comes from the IM loss (SHOT,
  Liang et al. 2020), not from the Spectrum Transformer, adversarial training or BatchNorm
  exposure to the target domain. Like v2, C is overconfident on the target (confidence exceeds
  accuracy by 2.5–4.4 points, see the calibration table below). C was not checked against the
  pre-registered label-free criteria.

### Baseline + AdaBN: post-hoc standard baseline (added 2026-12-13)

AdaBN (Li et al. 2016) is a standard unsupervised domain adaptation baseline. It needs no
training: it re-estimates the BatchNorm statistics of a source-trained model from unlabeled
target images. It should have been in the comparison from the start.

It is added here **after the fact**. The AdaBN diagnostic of ablation C0 (above) had already shown
its target accuracy before it became a formal method, so these rows are not a blind result. To
limit that risk, the rules were fixed before `scripts/eval_adabn.py` was run. They are the
diagnostic's procedure, unchanged, and contain no tuned parameter:

1. **Only the source-only baseline,** using its existing checkpoints. These were chosen during
   training by source-validation macro-F1.
2. **BN statistics only.** Re-estimate all BN running statistics as a cumulative average over all
   400 unlabeled `target_train` images: eval transform, batches of 32, shuffle seed 0. Only the BN
   layers are in train mode, and no weight changes.
3. **Same evaluation as every other method:** `target_test` and `source_val`.
4. **Nothing else is combined.** AdaBN is not applied to FDA, SUDA v1/v2 or ablation C, and no
   combination is searched.

Outputs are `runs_adabn_{fog,cloudy}/` (not in git) and `results_adabn_{fog,cloudy}.md`.

| Target | Method | Target Acc (%) | Target Macro-F1 (%) | Source-val Acc (%) | Training |
|---|---|---|---|---|---|
| Fog | baseline | 78.3 ± 2.5 | 78.3 ± 2.5 | 96.2 ± 0.0 | ~2.4 min |
| Fog | **baseline + AdaBN** | **92.3 ± 1.3** | **92.3 ± 1.3** | 44.4 ± 6.6 | none beyond the baseline |
| Fog | C (baseline + IM loss) | 89.8 ± 2.2 | 89.7 ± 2.3 | 96.7 ± 1.0 | ~4.7 min |
| Fog | SUDA + IM (v2) | 90.1 ± 1.8 | 90.0 ± 1.9 | 96.0 ± 0.7 | ~15.6 min |
| Cloudy | baseline | 90.3 ± 0.9 | 90.3 ± 1.0 | 96.2 ± 0.0 | ~2.4 min |
| Cloudy | **baseline + AdaBN** | **92.7 ± 0.7** | **92.6 ± 0.6** | 90.4 ± 1.6 | none beyond the baseline |
| Cloudy | C (baseline + IM loss) | 92.1 ± 1.2 | 92.0 ± 1.2 | 97.1 ± 0.4 | ~4.6 min |
| Cloudy | SUDA + IM (v2) | 92.2 ± 0.8 | 92.1 ± 0.8 | 96.0 ± 0.4 | ~14.7 min |

The baseline + AdaBN source-validation column uses the target statistics, so it shows how much
the adapted model loses on the source domain.

Per seed, target accuracy for s0 / s1 / s2. AdaBN is listed with its paired difference to v2 and
to C (same seed):

| | baseline + AdaBN | − v2 | − C |
|---|---|---|---|
| Fog | 91.9 / 93.8 / 91.2 | +0.3 / +5.7 / +0.6 | +2.5 / +6.0 / −1.0 |
| Cloudy | 92.5 / 93.4 / 92.2 | +0.6 / +1.8 / −0.9 | +0.9 / +2.1 / −1.2 |

**Confidence and calibration on the target domain** (`diagnostics/calibration_check.py`, output
in `diagnostics/out_calibration/`). Raw softmax, T = 1. `target_test` labels are used only to
measure. Values are means over 3 seeds, with the seed range in brackets:

| Target | Method | Conf − acc on target_test (points) | ECE (15 bins) | Mean conf on unlabeled target_train |
|---|---|---|---|---|
| Fog | baseline | −2.1 [−6.2, +2.1] | 0.058 [0.048, 0.065] | 0.768 |
| Fog | baseline + AdaBN | −1.5 [−3.2, +0.8] | 0.038 [0.032, 0.049] | 0.904 |
| Fog | C | +3.5 [+2.5, +4.4] | 0.057 [0.053, 0.062] | 0.978 |
| Fog | v2 | +3.3 [+3.0, +3.6] | 0.048 [0.041, 0.060] | 0.984 |
| Cloudy | baseline | −3.1 [−6.7, −0.4] | 0.048 [0.034, 0.069] | 0.887 |
| Cloudy | baseline + AdaBN | −1.3 [−3.5, +0.6] | 0.042 [0.030, 0.053] | 0.912 |
| Cloudy | C | +3.1 [+2.6, +3.5] | 0.040 [0.039, 0.042] | 0.997 |
| Cloudy | v2 | +3.3 [+2.8, +3.8] | 0.040 [0.037, 0.046] | 0.994 |

The v2 values match the ones reported in the v2 limitations above, which were measured with
separate code.

What this shows:

- **AdaBN is on par with v2 and C.** On cloudy all differences are within noise (+0.5 vs v2, +0.6
  vs C). On fog AdaBN is 2.2 points above v2 and 2.5 above C, and higher than v2 in all three
  paired seeds. However, two of those three differences are below one point, and the std is
  1.3–2.2, so with 3 seeds this is weak evidence that AdaBN is better. It is not evidence of a
  clear margin.
- **AdaBN is not overconfident; C and v2 are.** AdaBN's confidence is slightly below its
  accuracy, as the baseline's is. C and v2, which both train with the IM loss, are overconfident
  by about 3 points in every run. On fog AdaBN also has the lowest ECE. On cloudy the ECE values
  are similar.
- **AdaBN gives up the source domain.** With target statistics, source-validation accuracy drops
  to 44.4 on fog and 90.4 on cloudy. The adapted model is only valid for the domain its
  statistics were estimated on. Serving both domains would need per-domain statistics and a way
  to know which domain an image comes from.
- **Why it works this well here (a hypothesis, not tested):** the fog and cloudy targets are
  synthetic. Each is a mostly global change of brightness, contrast, colour and haze, applied to
  the same images as the source. This is the kind of shift that BN statistics correct most
  directly. Real shifts (viewpoint, background, a different mix of vehicle models) need not
  behave the same way.

## Differences from the paper

- **Data.** This repository does not use the paper's dataset. It uses a 10-class vehicle-type
  image set (see [Data](#data)) with synthetic fog and cloudy target domains built by a
  documented, seeded script, so anyone with the same images can regenerate the exact splits. Numbers are therefore not directly
  comparable with the paper's tables.
- **Implementation details checked by tests.** Band masks are built on *centred* (fftshift-ed)
  spectra, so the "low-frequency" bands really are the lowest frequencies, and source and target
  amplitudes are computed on the same [0, 1] pixel scale. An early prototype of this
  re-implementation got both wrong; `tests/test_fourier_models.py` checks the centring, the band
  order and the band-mixing extremes.
- **Unreported details** (exact loss weights, discriminator size, consistency views) were chosen
  as stated in `configs/default.yaml`.

## Layout

```
configs/default.yaml     hyper-parameters
suda/weather.py          cloudy / fog synthesis
suda/fourier.py          centred spectra, radial bands, FDA, band mixing, spectral jitter
suda/models.py           backbones, Spectrum Transformer, discriminator, gradient reversal
suda/engine.py           training loop for baseline / fda / suda
suda/data.py, metrics.py datasets, accuracy / macro-F1 / confusion matrix
scripts/                 build_dataset, train, summarize, run_all, sweep_beta, eval_adabn
tests/                   unit tests and an end-to-end smoke test
experiments/             detached launch scripts for the v1 comparison and SUDA + IM (v2)
diagnostics/             label-free diagnostics (prediction distribution, domain probe, curves, AdaBN),
                         target calibration check
serving/                 FastAPI inference service, Dockerfile, temperature calibration
configs/ablation_*.yaml  ablations A (v1 + IM), B (v1 + adversarial-only ST), C (baseline + IM), C0 (C without IM)
.github/workflows/ci.yml CI: lint, all tests, linux/amd64 Docker build + smoke run
k8s/                     kind cluster, Deployment/Service/ConfigMap/HPA, model via PV (serving/README.md)
```

## CI

`.github/workflows/ci.yml` (GitHub Actions; runs on push to `main`, pull requests, or manually):

| Job | What it does |
|---|---|
| `lint` | `ruff check .` (pyflakes + pycodestyle, line length 120; config in `ruff.toml`) |
| `test` | Python 3.11, CPU PyTorch 2.8.0 / torchvision 0.23.0, `pytest` on all tests: data pipeline, Fourier/SUDA units, training smoke tests, API, and the concurrency tests (`serving/tests/test_concurrency.py`). Then checks that no pretrained weights were downloaded. |
| `docker` | `docker buildx` build of `serving/Dockerfile` for `linux/amd64`, then starts it with a random model from `serving/make_dummy_model.py` and checks `/health`, `/ready`, `/info` (1 torch thread) and one `/predict` |

No GPU, dataset or trained weights are needed: every test builds a small randomly initialised
model and synthetic images (verified locally by running the suite with an empty `TORCH_HOME`).
Locally: `python3 -m ruff check .` and `python3 -m pytest -q`; the workflow syntax is checked
with `actionlint`. First GitHub Actions run (2026-12-01): all three jobs passed (lint 16 s,
test 58 s, docker 2 min 36 s).

## References

- Y. Yang, S. Soatto. FDA: Fourier Domain Adaptation for Semantic Segmentation. CVPR 2020.
- J. Zhang, J. Huang, Z. Tian, S. Lu. Spectral Unsupervised Domain Adaptation for Visual Recognition. CVPR 2022.
- Y. Ganin, V. Lempitsky. Unsupervised Domain Adaptation by Backpropagation. ICML 2015.
- J. Liang, D. Hu, J. Feng. Do We Really Need to Access the Source Data? Source Hypothesis Transfer
  for Unsupervised Domain Adaptation (SHOT). ICML 2020. (Information-maximization loss used in SUDA v2.)
- C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. On Calibration of Modern Neural Networks. ICML 2017.
  (Temperature scaling used for the deployed model; see `serving/README.md`.)
- Y. Li, N. Wang, J. Shi, J. Liu, X. Hou. Revisiting Batch Normalization For Practical Domain Adaptation.
  arXiv:1603.04779, 2016. (AdaBN: C0 diagnostic and the post-hoc baseline + AdaBN.)
- C. Sakaridis, D. Dai, L. Van Gool. Semantic Foggy Scene Understanding with Synthetic Data. IJCV 2018.
