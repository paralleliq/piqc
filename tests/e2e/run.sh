#!/usr/bin/env bash
# End-to-end test of piqc on a kind cluster with fake GPUs. No GPU, no cloud,
# no cost. Builds the image from this checkout and scans from inside the
# cluster, as a user would. See README.md.
#
#   ./tests/e2e/run.sh              # build, test, delete the cluster
#   KEEP=1 ./tests/e2e/run.sh       # keep the cluster afterwards
#
# Needs docker, kind, kubectl and a python3 with pytest (PYTHON to choose it).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CLUSTER=piqc-e2e
PYTHON="${PYTHON:-python3}"

for tool in docker kind kubectl; do
  command -v "$tool" >/dev/null || { echo "missing $tool"; exit 2; }
done
"$PYTHON" -c 'import pytest' || { echo "$PYTHON has no pytest"; exit 2; }
if kind get clusters 2>/dev/null | grep -qx "$CLUSTER"; then
  echo "a kind cluster called $CLUSTER already exists: kind delete cluster --name $CLUSTER"
  exit 2
fi

KUBECONFIG="$(mktemp)"
export KUBECONFIG
cleanup() {
  local status=$?
  if [ "$status" -ne 0 ]; then
    kubectl get nodes,pods -A -o wide || true
    kubectl get events -A --sort-by=.lastTimestamp | tail -30 || true
  fi
  if [ "${KEEP:-0}" = 1 ]; then
    echo "kept: KUBECONFIG=$KUBECONFIG, delete with: kind delete cluster --name $CLUSTER"
    return
  fi
  kind delete cluster --name "$CLUSTER" || true
  docker rmi piqc:e2e >/dev/null 2>&1 || true
  rm -f "$KUBECONFIG"
}
trap cleanup EXIT

docker build -q -t piqc:e2e "$ROOT"
kind create cluster --name "$CLUSTER" --config "$HERE/kind.yaml" --wait 120s
kind load docker-image piqc:e2e --name "$CLUSTER"

fake_gpus() { # node count
  # kubelet keeps an extended resource patched into the status, so the
  # scheduler treats these as real GPUs
  kubectl label node "$1" nvidia.com/gpu.product=Tesla-L4
  kubectl patch node "$1" --subresource=status --type=merge \
    -p "{\"status\":{\"capacity\":{\"nvidia.com/gpu\":\"$2\"},\"allocatable\":{\"nvidia.com/gpu\":\"$2\"}}}"
}
fake_gpus "$CLUSTER-worker" 1
fake_gpus "$CLUSTER-worker2" 2

kubectl apply -f "$ROOT/deploy/rbac.yaml"
kubectl create namespace inference
kubectl create namespace gpu-system
for ns in inference gpu-system; do
  kubectl -n "$ns" create configmap fakes --from-file="$HERE/fakes.py"
done
kubectl apply -f "$HERE/workloads.yaml"
kubectl -n inference rollout status statefulset/vllm --timeout=120s
kubectl -n inference wait --for=condition=Available deployment --all --timeout=120s
kubectl -n gpu-system rollout status daemonset/dcgm-exporter --timeout=120s
kubectl -n gpu-system wait --for=condition=Available deployment --all --timeout=120s
kubectl -n paralleliq-scan wait --for=condition=Ready pod/scanner --timeout=120s

PIQC_E2E_CLUSTER="$CLUSTER" "$PYTHON" -m pytest "$HERE" -p no:cacheprovider "$@"
