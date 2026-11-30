#!/usr/bin/env bash
# Full comparison: 3 methods x 3 backbones x 3 seeds = 27 runs, then the summary table.
# Usage: bash scripts/run_all.sh [extra train.py args, e.g. --epochs 10 --device mps]
set -euo pipefail
cd "$(dirname "$0")/.."

for backbone in mobilenet_v2 resnet18 efficientnet_b0; do
  for method in baseline fda suda; do
    for seed in 0 1 2; do
      if [ -f "runs/${method}_${backbone}_s${seed}/metrics.json" ]; then
        echo "skip ${method}_${backbone}_s${seed} (done)"; continue
      fi
      python scripts/train.py --method "$method" --backbone "$backbone" --seed "$seed" "$@"
    done
  done
done
python scripts/summarize.py --runs runs --out results.md
