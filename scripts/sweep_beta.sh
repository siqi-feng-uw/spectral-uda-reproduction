#!/usr/bin/env bash
# FDA beta sensitivity (the paper reports a peak near beta = 0.01).
# Usage: bash scripts/sweep_beta.sh mobilenet_v2 [extra train.py args]
set -euo pipefail
cd "$(dirname "$0")/.."
backbone="${1:-mobilenet_v2}"; shift || true

for beta in 0.001 0.005 0.01 0.02 0.05 0.08 0.1; do
  for seed in 0 1 2; do
    python scripts/train.py --method fda --backbone "$backbone" --seed "$seed" \
      --beta "$beta" --tag "b${beta}" --out_root runs_beta "$@"
  done
done
python scripts/summarize.py --runs runs_beta --out results_beta.md
