#!/usr/bin/env bash
set -euo pipefail

# Build inference image
docker build -t densenet-infer:latest -f serverless/inference/Dockerfile .
kind load docker-image densenet-infer:latest --name densenet

# Apply KService
kubectl apply -f serverless/k8s/ksvc.yaml

kubectl wait ksvc densenet-infer --for=condition=Ready --timeout=180s

# Show URL
kubectl get ksvc densenet-infer -o jsonpath='{.status.url}'
echo
