# DenseNet Optimization & Benchmarking

This project benchmarks and optimizes DenseNet‑121 for production, capturing **latency, throughput, memory, and utilization** via **PyTorch Profiler** and **TensorBoard**. It also ships with a containerized workflow and an optional **KNative on Kind** serverless deployment.

## Features
- DenseNet‑121 (torchvision) with ImageNet preprocessing (224×224)
- Batch sizes: 1, 4, 8, 16, 32 (configurable)
- Baseline & optimizations:
  - `baseline` (fp32)
  - `amp_channels_last` (autocast + channels‑last)
  - `fp16_static` (model.half() + channels‑last)
  - `compile` (PyTorch 2 `torch.compile`)
  - `torchscript` (JIT trace)
- Metrics (per variant × batch size):
  - RAM (MB), VRAM (MB), peak CUDA alloc (MB)
  - CPU% avg, GPU% avg
  - latency per batch (ms), throughput (samples/s)
  - accuracy (top‑1, top‑5), model size (MB), model load time
- Output:
  - CSV: `./results/benchmark_results.csv`
  - Profiler traces: `./results/profiles/`
  - TensorBoard logs: `./logs/tensorboard/`
  - Model artifacts: `./results/models/`

## Quickstart
```bash
chmod +x build_and_run.sh
./build_and_run.sh --output-dir ./results --gpu-enabled true
# Open TensorBoard: http://localhost:6006
```

### Customizing
Environment variables (via `docker-compose.yml` or `docker run`):
- `BATCH_SIZES` (default `1,4,8,16,32`)
- `OPTIMIZATIONS` (comma list): `baseline,amp_channels_last,fp16_static,compile,torchscript`
- `VAL_DATASET`: `CIFAR10` (default) or `IMAGENET_FOLDER`
- `VAL_DATA_DIR`: when `VAL_DATASET=IMAGENET_FOLDER`, point to ImageNet‑style folder
- `EVAL_SAMPLES`: limit validation samples for speed (default `1000`)
- `GPU_ENABLED`: `true|false`

> **Note on Accuracy:** CIFAR‑10 is used by default for reproducibility and quick runs. If your container has no internet, the loader will **gracefully fall back** to a FakeData validation set. For real ImageNet accuracy, mount your validation set into `/app/data/val` and set `VAL_DATASET=IMAGENET_FOLDER`.

## Results & Analysis
- CSV contains one row per (variant, batch)
- TensorBoard has both **profiler traces** and scalar summaries (latency, throughput, memory, accuracy)
- Trade‑offs: `amp_channels_last` and `fp16_static` reduce memory/latency; `compile` often improves steady‑state throughput; `torchscript` reduces Python overhead. Accuracy should remain close across inference‑only variants; minor FP16 drift may occur.

## Known Limitations
- `torch.compile` requires PyTorch ≥ 2.0 and may skip on unsupported platforms.
- `fp16_static` can degrade accuracy for some models; use `amp_channels_last` as safer default.

## Future Improvements
- Add TensorRT / torch‑tensorrt path
- Add BF16 variant on Ampere+ GPUs
- Add more datasets and multi‑model support

## Bonus: Serverless (KNative on Kind)
See `serverless/` folder for scripts and manifests to deploy the optimized model as a KNative service on a local Kind cluster with autoscaling, health checks, and a `/predict` API.

## Suggested initial commit message
```
feat: DenseNet benchmarking suite w/ PyTorch Profiler, TB, CUDA + uv, docker-compose, and KNative bonus
```
