#!/usr/bin/env bash
# Local Kubernetes test with kind. Run from the repository root:
#   bash k8s/up.sh [MODEL_RUN_DIR]          (default: MODEL_DIR from serving/deploy.env)
#   bash k8s/down.sh                         (delete the cluster)
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"   # docker-credential-desktop
METRICS_SERVER_VERSION=v0.7.2
model_rel=${1:-$(sed -n 's/^MODEL_DIR=//p' serving/deploy.env)}
MODEL_HOST_DIR=$(cd "$model_rel" && pwd)
for f in best.pt config.json; do test -f "$MODEL_HOST_DIR/$f" || { echo "missing $MODEL_HOST_DIR/$f"; exit 1; }; done
export MODEL_HOST_DIR

docker build -f serving/Dockerfile -t vehicle-classifier:dev .
if ! kind get clusters | grep -qx vehicle; then
  cfg=$(mktemp); sed "s#\${MODEL_HOST_DIR}#$MODEL_HOST_DIR#" k8s/kind-config.template.yaml > "$cfg"
  kind create cluster --config "$cfg" --wait 120s
  rm -f "$cfg"
fi
kind load docker-image vehicle-classifier:dev --name vehicle

# metrics-server for the HPA; kind's kubelets use self-signed certs.
kubectl apply -f "https://github.com/kubernetes-sigs/metrics-server/releases/download/${METRICS_SERVER_VERSION}/components.yaml"
kubectl -n kube-system patch deployment metrics-server --type=json \
  -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]' || true

kubectl apply -k k8s/
kubectl rollout status deployment/vehicle-classifier --timeout=180s
kubectl get pods -o wide
curl -fsS http://127.0.0.1:8080/info; echo
