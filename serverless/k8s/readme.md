# KNative Notes
- After `setup-cluster.sh`, run `deploy-knative.sh` to deploy the inference API.
- URL is printed by the script. Example request:

```bash
URL=$(kubectl get ksvc densenet-infer -o jsonpath='{.status.url}')
curl -X POST "$URL/predict"   -H 'Content-Type: application/json'   -d '{"image":"BASE64_STRING","batch_size":1}'
```
