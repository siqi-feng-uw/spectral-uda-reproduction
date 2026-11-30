#!/usr/bin/env bash
# MobileNetV2: baseline / fda / suda x seeds 0,1,2, 30 epochs (configs/default.yaml),
# first on the fog target domain, then on cloudy. Finished runs (metrics.json present) are skipped,
# so the script can be restarted after an interruption.
#
# Start detached, keeping the Mac awake while it runs:
#   python3 experiments/launch_detached.py
# Logs: logs/run_mobilenet_v2.log (progress) and logs/<dataset>_<method>_s<seed>.log (full output).
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
MAIN=logs/run_mobilenet_v2.log
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MAIN"; }

say "START pid=$$"
for ds in fog cloudy; do
  if [ "$ds" = fog ]; then data=data/processed_fog; else data=data/processed; fi
  for method in baseline fda suda; do
    for seed in 0 1 2; do
      run="runs_${ds}/${method}_mobilenet_v2_s${seed}"
      if [ -f "$run/metrics.json" ]; then say "skip $run (done)"; continue; fi
      say "begin $run"
      if python3 scripts/train.py --method "$method" --backbone mobilenet_v2 --seed "$seed" \
           --data_dir "$data" --out_root "runs_${ds}" > "logs/${ds}_${method}_s${seed}.log" 2>&1; then
        say "end   $run: $(grep 'target_test acc' "logs/${ds}_${method}_s${seed}.log" | tail -1)"
      else
        say "FAILED $run (see logs/${ds}_${method}_s${seed}.log)"
      fi
    done
  done
  python3 scripts/summarize.py --runs "runs_${ds}" --out "results_${ds}.md" >> "$MAIN" 2>&1
  say "summary written: results_${ds}.md"
done
say "ALL DONE"
