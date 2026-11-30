#!/usr/bin/env bash
# SUDA v2 (configs/default.yaml: lambda_im=1.0, st_grad=adv_only), MobileNetV2, seeds 0,1,2, 30 epochs,
# fog then cloudy. Results go to runs_v2_fog/ and runs_v2_cloudy/ (v1 stays in runs_fog/, runs_cloudy/).
# Finished runs are skipped, so it can be restarted.
#   python3 experiments/launch_detached.py experiments/run_suda_v2.sh
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
MAIN=logs/run_suda_v2.log
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MAIN"; }

say "START pid=$$"
for ds in fog cloudy; do
  if [ "$ds" = fog ]; then data=data/processed_fog; else data=data/processed; fi
  for seed in 0 1 2; do
    run="runs_v2_${ds}/suda_mobilenet_v2_s${seed}"
    if [ -f "$run/metrics.json" ]; then say "skip $run (done)"; continue; fi
    say "begin $run"
    if python3 scripts/train.py --config configs/default.yaml --method suda --backbone mobilenet_v2 \
         --seed "$seed" --data_dir "$data" --out_root "runs_v2_${ds}" > "logs/v2_${ds}_suda_s${seed}.log" 2>&1; then
      say "end   $run: $(grep 'target_test acc' "logs/v2_${ds}_suda_s${seed}.log" | tail -1)"
    else
      say "FAILED $run (see logs/v2_${ds}_suda_s${seed}.log)"
    fi
  done
  python3 scripts/summarize.py --runs "runs_v2_${ds}" --out "results_v2_${ds}.md" >> "$MAIN" 2>&1
  say "summary written: results_v2_${ds}.md"
done
say "ALL DONE"
