#!/usr/bin/env bash
# Load-test the container under several (TORCH_NUM_THREADS, oneDNN) settings, two rounds in opposite order.
# oneDNN "off" is applied only for the experiment, by overriding the start command.
# Results: logs/threads_<round>_<label>.json, summary in logs/bench_threads.log
#   bash serving/bench_threads.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"
IMAGE=${IMAGE:-vehicle-classifier:dev}
MODEL=${MODEL:-runs_v2_fog/suda_mobilenet_v2_s2}
CONFIGS=${CONFIGS:-"1:on 1:off 2:off 4:off"}
LOG=logs/bench_threads.log
: > "$LOG"
OFF_CMD='import torch; torch.backends.mkldnn.enabled = False; import uvicorn; uvicorn.run("serving.app.main:app", host="0.0.0.0", port=8000, log_level="warning")'
port=8010
for round in a b; do
  if [ "$round" = a ]; then order="$CONFIGS"; else order=$(echo $CONFIGS | tr ' ' '\n' | tail -r | tr '\n' ' '); fi
  for cfg in $order; do
    n=${cfg%%:*}; dnn=${cfg##*:}; label="t${n}_onednn-${dnn}"
    port=$((port + 1)); name="vc-bench-$round-$label"
    docker rm -f "$name" >/dev/null 2>&1 || true
    if [ "$dnn" = off ]; then
      docker run -d --name "$name" -p 127.0.0.1:$port:8000 -e TORCH_NUM_THREADS=$n -v "$PWD/$MODEL:/model:ro" "$IMAGE" python -c "$OFF_CMD" >/dev/null
    else
      docker run -d --name "$name" -p 127.0.0.1:$port:8000 -e TORCH_NUM_THREADS=$n -v "$PWD/$MODEL:/model:ro" "$IMAGE" >/dev/null
    fi
    for i in $(seq 1 60); do curl -sf localhost:$port/ready >/dev/null && break; sleep 1; done
    python3 serving/loadtest.py --url http://127.0.0.1:$port --images data/processed_fog/target_test \
      --concurrency 1 4 16 --requests 480 --label "$round/$label" --out "logs/threads_${round}_${label}.json" >> "$LOG" 2>&1 \
      || echo "$round/$label FAILED: $(docker logs "$name" 2>&1 | grep -E 'Error|corrupt|free\(\)' | tail -1)" >> "$LOG"
    echo "$round/$label server errors: $(docker logs "$name" 2>&1 | grep -c 'Exception in ASGI')  restarts/exit: $(docker inspect -f '{{.State.Status}}' "$name")" >> "$LOG"
    docker rm -f "$name" >/dev/null
  done
done
echo DONE >> "$LOG"
