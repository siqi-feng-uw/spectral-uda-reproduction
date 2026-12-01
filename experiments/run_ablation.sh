#!/usr/bin/env bash
# Ablation of the two v2 changes (analysis only; does not change the v2 conclusion):
#   A = v1 + IM loss               (configs/ablation_a_im_only.yaml)  -> runs_ablA_{fog,cloudy}/
#   B = v1 + adversarial-only ST   (configs/ablation_b_adv_st.yaml)   -> runs_ablB_{fog,cloudy}/
# MobileNetV2, seeds 0,1,2, 30 epochs, same Mac as baseline/v1/v2. Finished runs are skipped.
#   python3 experiments/launch_detached.py experiments/run_ablation.sh
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
MAIN=logs/run_ablation.log
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MAIN"; }

say "START pid=$$"
for ds in fog cloudy; do
  if [ "$ds" = fog ]; then data=data/processed_fog; else data=data/processed; fi
  for abl in A B; do
    if [ "$abl" = A ]; then cfg=configs/ablation_a_im_only.yaml; else cfg=configs/ablation_b_adv_st.yaml; fi
    root="runs_abl${abl}_${ds}"
    for seed in 0 1 2; do
      run="$root/suda_mobilenet_v2_s${seed}"
      if [ -f "$run/metrics.json" ]; then say "skip $run (done)"; continue; fi
      say "begin $run"
      if python3 scripts/train.py --config "$cfg" --method suda --backbone mobilenet_v2 \
           --seed "$seed" --data_dir "$data" --out_root "$root" > "logs/abl${abl}_${ds}_s${seed}.log" 2>&1; then
        say "end   $run: $(grep 'target_test acc' "logs/abl${abl}_${ds}_s${seed}.log" | tail -1)"
      else
        say "FAILED $run (see logs/abl${abl}_${ds}_s${seed}.log)"
      fi
    done
    python3 scripts/summarize.py --runs "$root" --out "results_abl${abl}_${ds}.md" >> "$MAIN" 2>&1
    say "summary written: results_abl${abl}_${ds}.md"
  done
done
say "ALL DONE"
