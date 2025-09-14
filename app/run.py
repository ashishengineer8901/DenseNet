from __future__ import annotations
import os
import sys

import torch
from torch.utils.tensorboard import SummaryWriter

from .config import Config
from .benchmark import run_single, write_csv_row
from .utils import ensure_dirs

CSV_HEADER = [
    "model_variant","batch_size","device","ram_usage_mb","vram_usage_mb",
    "cpu_utilization_pct","gpu_utilization_pct","latency_ms","throughput_samples_sec",
    "accuracy_top1","accuracy_top5","model_size_mb","optimization_technique","model_load_time_s"
]

def main() -> None:
    cfg = Config()

    if cfg.gpu_enabled and not torch.cuda.is_available():
        print("[FATAL] GPU_ENABLED=true but CUDA is not available.", file=sys.stderr)
        sys.exit(2)

    ensure_dirs(cfg.results_dir, cfg.log_dir, cfg.profiles_dir, cfg.models_dir)

    print("=== DenseNet Benchmark: starting ===")
    print(f"Device: {cfg.device}")
    print(f"Batch sizes: {cfg.batch_sizes}")
    print(f"Optimizations: {cfg.optimizations}")

    csv_path = os.path.join(cfg.results_dir, "benchmark_results.csv")
    writer = SummaryWriter(log_dir=cfg.log_dir)

    try:
        for opt in cfg.optimizations:
            for bs in cfg.batch_sizes:
                print(f"\n--- Running: {opt} @ batch_size={bs} ---")
                metrics = run_single(cfg, opt, bs, writer)
                write_csv_row(csv_path, CSV_HEADER, metrics)
                print("Result:", {k: metrics[k] for k in ["latency_ms","throughput_samples_sec","accuracy_top1","vram_usage_mb"]})
    finally:
        writer.flush()
        writer.close()

    print("\n=== DenseNet Benchmark: complete ===")
    print(f"Results CSV: {csv_path}")
    print(f"TensorBoard logs: {cfg.log_dir}")

if __name__ == "__main__":
    main()
