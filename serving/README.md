# Serving

FastAPI inference service for a trained run. The model is chosen at deploy time with `MODEL_DIR`,
which points at any run folder written by `scripts/train.py` (it must contain `best.pt` and
`config.json`; backbone, class names and image size are read from `config.json`).

`best.pt` holds only the classifier (backbone + linear head). The SUDA / FDA modules are used during
training only, so every method is served the same way. Preprocessing reuses `suda.data.eval_transform`,
the same transform used for evaluation (a test checks this).

## Which model is deployed and why

Deployed now (2026-11-29): **`runs_v2_fog/suda_mobilenet_v2_s2`**, "SUDA + IM" (modified SUDA, see the
main README section "SUDA + IM (v2)"), MobileNetV2, seed 2, best epoch 15, with `calibration.json` in
the same folder (temperature constrained to T ≥ 1; the fitted value is T = 1.0, i.e. raw softmax). Set in [`deploy.env`](deploy.env).

### Why it was switched from the baseline

1. **Method: chosen on label-free evidence, not on target-test accuracy.** On the fog training data
   (unlabeled target images and source validation only), the modified SUDA runs show:
   - the domain discriminator ends near chance (accuracy 0.52–0.58, BCE ≈ ln 2), i.e. it can no longer
     tell clear from fog in the mixed features;
   - lower domain separability of the classifier features (linear probe, source_val vs target_train):
     0.812 / 0.947 / 0.784 (mean 0.848), against 0.941 / 0.881 / 0.944 (mean 0.922) for the baseline
     and 0.997–1.000 for SUDA v1. This holds on the mean, not for every seed (seed 1 is 0.947);
   - balanced predictions on the unlabeled target images: largest predicted-class share 0.110–0.120
     (baseline 0.130–0.170, SUDA v1 0.195–0.215 collapsed to "truck").
   It also passed the three label-free criteria written down before the runs (main README).
2. **Seed: chosen by source-validation macro-F1**, the same rule as before:

   | Run | Source-val acc (%) | Source-val macro-F1 (%) |
   |---|---|---|
   | SUDA + IM s0 | 95.63 | 95.56 |
   | SUDA + IM s1 | 95.63 | 95.62 |
   | **SUDA + IM s2** | **96.88** | **96.86** |
   | (previous) baseline s2 | 96.25 | 96.26 |

3. **Caveat on step 1.** The two modifications behind this method were designed after seeing the
   SUDA v1 target-test results, so the method as a whole is not free of target-label influence, even
   though nothing in this deployment decision reads target-test numbers.

### Confidence calibration (temperature scaling, T ≥ 1)

`serving/calibrate.py` fits one temperature T on the **source validation set** (160 clear-weather
images) by minimising NLL, subject to **T ≥ 1**. The service divides logits by T before softmax
(labels never change). With T ≥ 1, calibration can only lower confidence, never raise it.

| Source val (fit set) | T | Mean confidence | Accuracy | ECE (15 bins) | NLL |
|---|---|---|---|---|---|
| uncalibrated | 1 | 0.937 | 0.969 | 0.046 | 0.145 |
| unconstrained fit (not deployed) | 0.8456 | 0.951 | 0.969 | 0.036 | 0.141 |
| **deployed (T ≥ 1)** | **1.0** | 0.937 | 0.969 | 0.046 | 0.145 |

**Why the constraint.** On the clear-weather source validation set the model is slightly
*under*-confident, so the unconstrained fit gives T = 0.8456 < 1, which *raises* confidence. Under
distribution shift (fog), models usually become *more* confident than they are accurate, so
raising confidence because of source data is the risky direction. Lowering it is the safe one. With
the bound, the optimum here sits on the boundary (NLL is convex in 1/T), so the deployed T is 1.0
and confidences are the raw softmax. For another model whose source fit gives T > 1, the fitted
value is used unchanged.

**When this was decided: after looking at target ECE.** The first deployment used the unconstrained
T = 0.8456. On target_test (measured for evaluation only) that changed mean confidence from 0.940
to 0.952 against an accuracy of 0.906, and ECE from 0.045 to 0.063. The T ≥ 1 bound was added
only after seeing that number. The reason given above is a general one, but the timing means this
choice is not independent of target labels. With T = 1, target_test is unchanged: confidence
0.940, accuracy 0.906, ECE 0.045. The model remains overconfident on the target domain, by about
3 points; temperature scaling fitted on source data cannot fix that.

### Earlier decision (2026-11-28): baseline

Deployed then: **`runs_fog/baseline_mobilenet_v2_s2`** (source-only baseline, MobileNetV2, seed 2,
best epoch 6), set in [`deploy.env`](deploy.env).

The selection rule was fixed before looking at results: pick the run with the highest
**source-validation macro-F1**, because target labels are not available in a real unsupervised
adaptation setting. Among the 9 fog runs (baseline / FDA / SUDA × 3 seeds):

| Run | Source-val acc (%) | Source-val macro-F1 (%) |
|---|---|---|
| baseline s0 / s1 / s2 | 96.25 / 96.25 / 96.25 | 96.21 / 96.22 / **96.26** |
| FDA (best seed) | 94.4 | 94.5 |
| SUDA (best seed) | 95.6 | 95.6 |

Known trade-off: on the fog target test set FDA is better (85.1 ± 1.7% vs 78.3 ± 2.5% for the
baseline; see the main README). Choosing FDA because of that number would use target-test labels
for model selection, which the evaluation protocol forbids, so it was not done. Source validation
cannot tell which method transfers best under domain shift; a label-free selection criterion
(or a small labeled target validation set, if one can be collected) is the proper fix.

Note: the fog and cloudy datasets share the same source split, so this checkpoint is bit-identical
in training to `runs_cloudy/baseline_mobilenet_v2_s2`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness: process is up |
| GET | `/ready` | readiness: model loaded (503 otherwise) |
| GET | `/info` | model metadata (backbone, method, seed, classes, device, temperature) |
| POST | `/predict` | multipart field `file` (an image) → `label`, `confidence`, `top_k`, `latency_ms` |

Errors: 400 for empty or non-image uploads, 413 for uploads larger than `MAX_UPLOAD_MB`.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | (required; `/model` in Docker) | run folder with `best.pt` + `config.json` (+ optional `calibration.json`) |
| `DEVICE` | `cpu` | `cpu`, `cuda` or `mps` |
| `MAX_UPLOAD_MB` | `10` | upload size limit |
| `TOP_K` | `3` | classes returned |
| `TORCH_NUM_THREADS` | `1` | PyTorch intra-op threads, set once at model load; `auto` = one per core. Chosen by load test, see "Thread count" |
| `PORT` | `8000` | Docker only |

## Run locally

```bash
python3 -m pip install --user -r serving/requirements.txt
MODEL_DIR=runs_v2_fog/suda_mobilenet_v2_s2 python3 -m uvicorn serving.app.main:app --port 8000
curl -F "file=@path/to/car.jpg" localhost:8000/predict
```

## Docker

Build from the repository root (the image copies `suda/models.py` and `suda/data.py`):

```bash
docker build -f serving/Dockerfile -t vehicle-classifier:dev .
docker run --rm -p 8000:8000 -v "$PWD/runs_v2_fog/suda_mobilenet_v2_s2:/model:ro" vehicle-classifier:dev
```

CPU-only PyTorch wheels, non-root user, healthcheck on `/ready`. The model is mounted, not baked in.

Build for x86-64 servers (CI, most Kubernetes nodes) with buildx:

```bash
docker buildx build --platform linux/amd64 -f serving/Dockerfile -t vehicle-classifier:dev-amd64 --load .
```

### Verification (2026-11-29, Docker Desktop 29.9.3 on an Apple-silicon Mac)

| | linux/arm64 (native) | linux/amd64 (buildx, run under emulation) |
|---|---|---|
| Build | succeeds | succeeds |
| Filesystem size inside the image | 849 MB (torch 424 MB) | 1.1 GB (torch 722 MB) |
| Ready after start | ~3 s | ~4 s |
| Health check | `healthy` | `healthy` |
| Runs as | non-root `app` | non-root `app` |
| Memory | ~280 MiB | not measured |

`docker image ls` shows larger numbers (1.24 GB / 1.59 GB) because with the containerd image store it
counts the compressed layers as well as the unpacked files. Before the amd64 image had been run once
it was listed as 340 MB (compressed only).

**Same predictions as running locally?** `serving/check_parity.py` sent the same 480 images
(fog target_test + source_val) to the local service (macOS, `uvicorn`) and to each container, with
`TOP_K=10` so all class probabilities are compared:

| Local vs | Same label | All 10 probabilities equal at 4 decimals | Max difference |
|---|---|---|---|
| arm64 container | 480 / 480 | 479 / 480 | 0.0001 (one rounding flip) |
| amd64 container | 480 / 480 | 479 / 480 | 0.0001 (one rounding flip) |

The outputs are **not bit-identical**. In full precision, on all 1,599 images of the fog dataset,
local vs arm64 container gives the same class for every image, a maximum probability difference of
2.8e-6 (median 2.8e-9), and no image with exactly equal floats. The PyTorch builds differ
(macOS `2.8.0` vs Linux `2.8.0+cpu`) and use different thread counts (4 vs 10), so floating-point
sums happen in a different order. For an API that reports 4 decimals this is one-in-480 rounding noise.

```bash
python3 serving/check_parity.py --url_a http://127.0.0.1:8001 --url_b http://127.0.0.1:8000 \
    --images data/processed_fog/target_test data/processed_fog/source_val
```

**Latency before the thread fix: why the container was slower, and why the VM was not the main reason.**
These numbers were measured *before* `TORCH_NUM_THREADS` existed, with PyTorch's default thread count
(4 locally, 10 in the container). See "Thread count" below for the fix and the current numbers.
Measured with `check_parity.py` (sequential requests, after warm-up, median over 480 images;
`latency_ms` is measured inside the service and covers decode + preprocess + forward):

| | Local (macOS) | arm64 container | amd64 container (emulated) |
|---|---|---|---|
| `latency_ms` | 19.3 ms | 31.3 ms | 32.0 ms |
| Client round trip | 20.4 ms | 32.9 ms | 34.0 ms |

On a Mac, Docker runs containers inside a Linux virtual machine, so a gap like this is often blamed
on the VM. The breakdown below does not support that as the main cause:

| Same `predict` code, 320 images, median | Local (macOS) | arm64 container |
|---|---|---|
| Plain loop on the main thread | 17.6 ms | **11.7 ms** |
| Called from a thread pool, like FastAPI's sync endpoint | 17.3 ms | **30.9 ms** |
| Thread pool, `torch.set_num_threads(1)` | — | 15.3 ms |

Image decode and preprocessing take under 1 ms in both. Outside the server, the container is
*faster* than local. The extra ~19 ms appears only when inference is called from a worker thread
with PyTorch's default 10 intra-op threads in the Linux build. With 1 thread the effect mostly
disappears. The exact mechanism (OpenMP thread handling in the Linux PyTorch build) was not
investigated further. The VM may add a small cost, but it does not explain the gap. Setting
`OMP_NUM_THREADS=4` as an environment variable did **not** change PyTorch's thread count in the
container, which is why the service now calls `torch.set_num_threads` itself (`TORCH_NUM_THREADS`).
The amd64 numbers come from emulation on this Mac and say nothing about speed on a real x86 server.

## Thread count (`TORCH_NUM_THREADS`, default 1)

The service calls `torch.set_num_threads(TORCH_NUM_THREADS)` once, when the model is loaded. The
default was chosen by measurement on 2026-11-29, in the arm64 container on the Apple-silicon Mac
(Docker VM with 10 CPUs).

**Correctness first: more than one thread is unsafe for concurrent requests on Linux arm64.**
During the first load test, the container with 2 threads returned HTTP 500: the model had produced
NaN/inf probabilities, which cannot be serialized to JSON. A direct test (`predict` on 320 images
sequentially as a reference, then 3 passes from a 16-thread pool, comparing every output):

| Image | Threads | Result under concurrency |
|---|---|---|
| arm64 (PyTorch 2.8.0+cpu, Linux) | 1 | 960/960 outputs identical to sequential |
| arm64 | 2, 4, 10 | **process crashes: heap corruption** (`double free or corruption`, `malloc(): ... corrupted`), reproduced twice |
| arm64, oneDNN disabled (`torch.backends.mkldnn.enabled = False`) | 2, 10 | 960/960 identical |
| amd64 (emulated on the Mac) | 1, 2, 4, 10 | 960/960 identical |
| local macOS | 1, 2, 4, 10 | 960/960 identical |

So the fault is in oneDNN in the Linux arm64 PyTorch 2.8 CPU build, when multithreaded inference
runs from several threads at once. The upstream cause was not investigated. The service image
deployed before this change used 10 threads, so it would have crashed under concurrent load; the
earlier verification sent requests one at a time and did not catch it. On Linux arm64 the service
now logs a warning at startup if `TORCH_NUM_THREADS` is above 1 or `auto`.

**Load test** (`serving/bench_threads.sh` → `serving/loadtest.py`). Closed loop, C = 1 / 4 / 16
concurrent clients, 480 recorded requests per level after warm-up, fog target_test images. Two
rounds in opposite order, values are the mean of the two rounds (throughput differed by ≤ 4% between rounds, except 2 threads at C=4/16: 8% / 11%). Since
2 and 4 threads crash with oneDNN on, they were measured with oneDNN off, overriding the start
command for the experiment only:

| Setting | Single request (C=1) p50 / p95 | C=4 p50 / p95 | C=4 req/s | C=16 p50 / p95 | C=16 req/s |
|---|---|---|---|---|---|
| **1 thread, oneDNN on (default)** | **18.9 / 20.1 ms** | **23.2 / 25.4 ms** | **171** | **102 / 116 ms** | **156** |
| 1 thread, oneDNN off | 28.2 / 29.0 ms | 33.6 / 35.8 ms | 119 | 108 / 128 ms | 147 |
| 2 threads, oneDNN off | 28.1 / 28.9 ms | 49.5 / 60.1 ms | 79 | 426 / 537 ms | 37 |
| 4 threads, oneDNN off | 26.3 / 28.9 ms | 675 / 702 ms | 5.9 | 1499 / 1656 ms | 11 |
| 2 or 4 threads, oneDNN on | crashes | | | | |

**Choice: 1 thread (oneDNN on).** It is the only safe setting with oneDNN on, and it is best on
every metric: lowest p50 and p95 at all three concurrency levels, and highest throughput. With
more threads, concurrent requests compete for the same cores: at C=4 with 4 threads, 16 compute
threads share 10 CPUs and throughput falls to 5.9 req/s. One thread per request lets concurrent
requests use the cores in parallel instead. Throughput peaks around C=4 (~171 req/s); at C=16
requests mostly queue (p50 ~100 ms) without more throughput.

Limits: measured on one machine inside Docker Desktop's VM, for this MobileNetV2 at batch size 1.
On a real x86 server or Kubernetes node with different core counts, re-run
`IMAGE=vehicle-classifier:dev-amd64 bash serving/bench_threads.sh` there before changing the default.

**Predictions unchanged.** Full-precision probabilities on all 1,599 fog-dataset images:

| Comparison | Same label | Max probability difference |
|---|---|---|
| arm64 container: 10 threads (before) vs 1 thread (now) | 1599 / 1599 | 7.2e-7 |
| local: 4 threads (before) vs 1 thread (now) | 1599 / 1599 | 0 (bit-identical) |
| local vs arm64 container, both 1 thread | 1599 / 1599 | 2.6e-6 |
| local vs amd64 container, both 1 thread | 1599 / 1599 | 3.5e-6 |

Through HTTP (480 images, `check_parity.py`): 480/480 same label, 479/480 with all ten 4-decimal
probabilities identical (one rounding flip, 0.0001). With the new default, a run of 960 requests at
C=16 gave 0 server errors and the container kept running. `/info` reports `torch_num_threads: 1`.

If the build fails with `docker-credential-desktop: executable file not found`, the Docker CLI
directory is not on PATH: `export PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"`.

## Kubernetes (local, kind) — verified 2026-12-01

Manifests in `k8s/` (`kubectl apply -k k8s/`); `bash k8s/up.sh` builds the image, creates a kind
cluster, installs metrics-server and deploys; `bash k8s/down.sh` deletes the cluster.

| Object | Setting |
|---|---|
| ConfigMap | `MODEL_DIR=/model`, `DEVICE=cpu`, `TORCH_NUM_THREADS=1`, `TOP_K=3`, `MAX_UPLOAD_MB=10` |
| Model | run folder `runs_v2_fog/suda_mobilenet_v2_s2` mounted from the Mac into the kind node (`extraMounts`), then into pods through a read-only PV/PVC at `/model`. The image contains no `.pt` file (checked with `find` in a pod). |
| Deployment | 2 replicas; non-root, read-only root filesystem, all capabilities dropped; `preStop` sleep 5 s |
| Probes | startup `/ready` (2 s × 30), readiness `/ready` (5 s, 2 failures), liveness `/health` (10 s, timeout 2 s, 3 failures) |
| Resources | requests CPU 1 / memory 768Mi, limits CPU 2 / memory 1Gi |
| Service | NodePort 30080, mapped by kind to `127.0.0.1:8080` |
| HPA | CPU 70 % of request, 2–4 replicas, scale-down stabilisation 60 s (short for the test) |

Environment: kind v0.33.0 (one node, Kubernetes v1.37.0), metrics-server v0.7.2, Docker Desktop
29.9.3 VM with 10 CPUs / 7.7 GiB on the same Apple-silicon Mac; arm64 image. The load generator
ran on the Mac, outside the cluster.

### Correctness under multiple replicas

Every response was checked by `loadtest.py --reference logs/k8s_reference.json` (sequential
predictions of the same model, `serving/make_reference.py`): same label and top-3 probabilities
within 1e-4. The `X-Served-By` header shows which pod answered.

| Test | Requests checked | Wrong | Errors | Pods that answered |
|---|---|---|---|---|
| 2 replicas, C = 1/4/16 | 1,482 | 0 | 0 | 2 (738 / 744) |
| Sustained C = 16, HPA scaled 2 → 4 | 30,032 | 0 | 0 | 4 (7,211–7,839 each) |
| C = 4 while HPA added 2 new pods | 9,008 | 0 | 0 | 4 |
| Rolling restart under C = 4, with preStop (2 runs) | 6,008 + 6,008 | 0 | 0 + 0 | old and new pods |
| Rolling restart under C = 4, **without** preStop (control, 2 runs) | 5,928 + 5,926 | 0 | **80 + 82** | old and new pods |
| One pod frozen (SIGSTOP) under C = 4 | 9,004 | 0 | 4 | see below |
| Final manifests, C = 1/4/16 | 1,482 | 0 | 0 | 4 (HPA scaled up during C = 16) |

No response ever had a wrong label or probability. All errors were dropped connections, explained
below.

### Latency and throughput (C = 1/4/16, 480 requests per level)

| Setup | C = 1 p50 / p95 (ms) | C = 4 p50 / p95, rps | C = 16 p50 / p95, rps |
|---|---|---|---|
| Single container, no CPU limit (Thread count section) | 18.9 / 20.1 | 23.2 / 25.4, 171 | 102 / 116, 156 |
| kind, 2 replicas (CPU limit 2 each) | 19.9 / 22.9 | 25.0 / 49.3, 141 | 149 / 284, 109 |
| kind, final manifests (HPA went to 4 during C = 16) | 19.7 / 31.2 | 26.9 / 36.4, 142 | 76.6 / 305, 143 |
| kind, sustained C = 16 for 30,000 requests, 4 replicas | – | – | 78.5 / 262, 152 |

Single-request latency is the same as in plain Docker (the extra NodePort hop costs about 1 ms).
With 2 replicas at C = 16, throughput is lower than one unlimited container (109 vs 156 rps) and
p95 is much higher: each pod may use at most 2 CPUs, so 16 concurrent requests share 4 CPUs.
CPU throttling is the likely cause of the long p95 tail but was not measured directly. The HPA
raises throughput back to about the unlimited container's level by adding pods.

### Probes and autoscaling (observed)

- **Startup:** each pod becomes Ready about 2–3 s after the container starts (model load); one
  "startup probe failed: connection refused" event per pod before that, as expected.
- **Readiness and liveness:** freezing a pod's process (SIGSTOP sent from the kind node) at
  10:08:03 gave readiness failures from 10:08:05 and removed the pod from the Service in about
  10 s; liveness failed at 10:08:08, :18, :28, and the kubelet restarted the container at
  10:08:58. The 30 s between the liveness decision (10:08:28) and the restart equals
  `terminationGracePeriodSeconds`: a stopped process cannot handle SIGTERM, so the kubelet waits
  the full grace period before SIGKILL. After the restart, the pod became Ready again.
- **HPA:** under sustained C = 16 it scaled 2 → 4 within 15–30 s (CPU 146–159 % of the 1-CPU
  request, about 1.3–1.6 cores per pod). About 60 s after the load stopped (the stabilisation
  window) it scaled back to 2. Even C = 4 triggers a scale-up, because one request in flight
  already uses about one core.
- **Memory:** about 238 MiB per pod when idle, 496–627 MiB under sustained C = 16 load.

### Problems found and what was done

1. **Rolling updates dropped requests.** Without a `preStop` hook, uvicorn exits on SIGTERM
   before the Service has stopped sending it traffic. In two controlled rolling restarts under
   load this caused 80 and 82 "connection closed without response" errors (about 1.4 % of
   requests). Adding `preStop: sleep 5 s` gave 0 errors in two runs. Kept in the manifest.
2. **Memory request too low.** The first manifest requested 512Mi, below the measured 627 MiB peak.
   It is now 768Mi (limit unchanged at 1Gi). With more concurrency per pod the peak could be higher,
   which was not measured.
3. **A frozen pod still costs in-flight requests.** In the SIGSTOP test, the 4 requests already
   sent to the frozen pod (one per client thread at C = 4) waited until the container was killed
   about 55 s later and then failed. Readiness stops new traffic within about 10 s, but
   it cannot rescue requests already sent. Not fixed here; options are client
   timeouts with retry (the predict call is idempotent) or a shorter grace period.
4. **Probe test tooling:** the slim image has no `kill` binary, and SIGSTOP sent from inside the
   container to PID 1 is ignored (Linux protects a namespace's init process). The process had to
   be frozen from the kind node instead.
5. Transient warnings at the first deployment: "pod has unbound immediate PersistentVolumeClaims"
   for a second, until the PVC bound; HPA metrics `<unknown>` until metrics-server was ready.
6. The whole run folder is mounted (it also contains `disc.pt`, `st.pt` and training logs, which
   serving does not read). A production volume would contain only `best.pt`, `config.json` and
   `calibration.json`.

Limitations: one kind node on one Mac, so all replicas share the same 10 CPUs and this says
nothing about scheduling across nodes, network latency, or real node failures. The numbers
should be re-measured on the target cluster.

## Calibration

```bash
python3 serving/calibrate.py --model_dir runs_v2_fog/suda_mobilenet_v2_s2            # writes calibration.json (T >= 1 by default; --min_temperature to change)
python3 serving/calibrate.py --model_dir runs_v2_fog/suda_mobilenet_v2_s2 --report_target  # + target_test numbers (evaluation only)
```

## Tests

```bash
python3 -m pytest -q serving/tests
```

All tests use a small randomly initialised MobileNetV2 (no download, no real data, CPU only).

`serving/tests/test_concurrency.py` checks that concurrent inference gives the same outputs as
sequential inference: 24 different images are first predicted one by one (reference), then
96 requests (each image 4 times) are sent from 16 threads, both directly to `Predictor` and through
the FastAPI app, with `TORCH_NUM_THREADS` = 1 and 2. Every label must match and every class
probability must agree within 1e-4 (the API rounds to 4 decimals) and be finite. The 2-thread
case is skipped on Linux arm64 because of the known oneDNN bug above.

Two things were needed for the test to have any power:
- With random weights and the default BatchNorm running statistics, the activations shrink to
  ~1e-9 by the last layer and *every* image gets the same output, so a mix-up could not be seen.
  The fixture estimates BN statistics from a few random batches; the test then asserts that the
  reference outputs contain at least 3 different labels.
- Checked by mutation (2026-12-01): a deliberate race (input tensor stored on the shared
  `Predictor` object) made all 4 concurrency tests fail; the unmodified code passes.
