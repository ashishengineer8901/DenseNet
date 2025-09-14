#!/usr/bin/env bash
set -euo pipefail

# Create Kind cluster
kind create cluster --name densenet --config serverless/kind-config.yaml

# Install Knative Serving (latest stable)
kubectl apply -f https://github.com/knative/serving/releases/download/knative-v1.15.0/serving-crds.yaml
kubectl apply -f https://github.com/knative/serving/releases/download/knative-v1.15.0/serving-core.yaml

# Kourier as ingress
kubectl apply -f https://github.com/knative/net-kourier/releases/download/knative-v1.15.0/kourier.yaml
kubectl patch configmap/config-network   -n knative-serving   -p '{"data": {"ingress-class": "kourier.ingress.networking.knative.dev"}}'

# Configure domain to 127.0.0.1.sslip.io
kubectl apply -f - <<EOF
apiVersion: v1
kind: ConfigMap
metadata:
  name: config-domain
  namespace: knative-serving
  labels:
    serving.knative.dev/release: "v1.15.0"
data:
  127.0.0.1.sslip.io: ""
EOF

echo "Cluster ready."
