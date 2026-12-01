#!/usr/bin/env bash
# Ablation C (control): baseline + IM loss, no spectral module (configs/ablation_c_baseline_im.yaml).
# Answers whether the IM loss alone, without any spectral component, gives the v2 gain.
# MobileNetV2, seeds 0,1,2, 30 epochs, fog and cloudy, same settings as the other ablations.
# Results go to runs_ablC_{fog,cloudy}/ and results_ablC_{fog,cloudy}.md. Finished runs are skipped.
# Scheduled to run after 2026-12-11; not run yet.
#   python3 experiments/launch_detached.py experiments/run_ablation_c.sh
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
MAIN=logs/run_ablation_c.log
cfg=configs/ablation_c_baseline_im.yaml
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MAIN"; }

say "START pid=$$"
for ds in fog cloudy; do
  if [ "$ds" = fog ]; then data=data/processed_fog; else data=data/processed; fi
  root="runs_ablC_${ds}"
  for seed in 0 1 2; do
    run="$root/baseline_mobilenet_v2_s${seed}"
    if [ -f "$run/metrics.json" ]; then say "skip $run (done)"; continue; fi
    say "begin $run"
    if python3 scripts/train.py --config "$cfg" --method baseline --backbone mobilenet_v2 \
         --seed "$seed" --data_dir "$data" --out_root "$root" > "logs/ablC_${ds}_s${seed}.log" 2>&1; then
      say "end   $run: $(grep 'target_test acc' "logs/ablC_${ds}_s${seed}.log" | tail -1)"
    else
      say "FAILED $run (see logs/ablC_${ds}_s${seed}.log)"
    fi
  done
  python3 scripts/summarize.py --runs "$root" --out "results_ablC_${ds}.md" >> "$MAIN" 2>&1
  say "summary written: results_ablC_${ds}.md"
done
say "ALL DONE"
