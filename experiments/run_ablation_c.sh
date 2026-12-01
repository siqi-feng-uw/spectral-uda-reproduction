#!/usr/bin/env bash
# Ablation C and its control C0 (no spectral module in either):
#   C  = baseline + mixed source/target batch + IM loss  (configs/ablation_c_baseline_im.yaml) -> runs_ablC_{fog,cloudy}/
#   C0 = baseline + mixed source/target batch, no IM     (configs/ablation_c0_mixed_batch.yaml) -> runs_ablC0_{fog,cloudy}/
# C asks whether the IM loss alone, without any spectral component, gives the v2 gain; C0 separates
# the effect of BatchNorm seeing target images in training from the effect of the IM loss.
# MobileNetV2, seeds 0,1,2, 30 epochs, fog and cloudy, same settings as the other ablations.
# Finished runs are skipped. Scheduled to run after 2026-12-11; not run yet.
#   python3 experiments/launch_detached.py experiments/run_ablation_c.sh
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
MAIN=logs/run_ablation_c.log
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MAIN"; }

say "START pid=$$"
for ds in fog cloudy; do
  if [ "$ds" = fog ]; then data=data/processed_fog; else data=data/processed; fi
  for abl in C C0; do
    if [ "$abl" = C ]; then cfg=configs/ablation_c_baseline_im.yaml; else cfg=configs/ablation_c0_mixed_batch.yaml; fi
    root="runs_abl${abl}_${ds}"
    for seed in 0 1 2; do
      run="$root/baseline_mobilenet_v2_s${seed}"
      log="logs/abl${abl}_${ds}_s${seed}.log"
      if [ -f "$run/metrics.json" ]; then say "skip $run (done)"; continue; fi
      say "begin $run"
      if python3 scripts/train.py --config "$cfg" --method baseline --backbone mobilenet_v2 \
           --seed "$seed" --data_dir "$data" --out_root "$root" > "$log" 2>&1; then
        say "end   $run: $(grep 'target_test acc' "$log" | tail -1)"
      else
        say "FAILED $run (see $log)"
      fi
    done
    python3 scripts/summarize.py --runs "$root" --out "results_abl${abl}_${ds}.md" >> "$MAIN" 2>&1
    say "summary written: results_abl${abl}_${ds}.md"
  done
done
say "ALL DONE"
