#!/usr/bin/env bash
set -euo pipefail

kubectl delete ksvc densenet-infer || true
kind delete cluster --name densenet || true
