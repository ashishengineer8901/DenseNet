from __future__ import annotations
import os
from dataclasses import dataclass
from typing import List

@dataclass
class Config:
    """Runtime configuration driven by environment variables."""
    gpu_enabled: bool = os.getenv("GPU_ENABLED", "true").lower() == "true"
    batch_sizes: List[int] = list(map(int, os.getenv("BATCH_SIZES", "1,4,8,16,32").split(',')))
    optimizations: List[str] = os.getenv("OPTIMIZATIONS", "baseline,amp_channels_last,fp16_static,compile,torchscript").split(',')

    val_dataset: str = os.getenv("VAL_DATASET", "CIFAR10")  # or IMAGENET_FOLDER
    val_data_dir: str = os.getenv("VAL_DATA_DIR", "/app/data/val")
    eval_samples: int = int(os.getenv("EVAL_SAMPLES", "1000"))

    log_dir: str = os.getenv("LOG_DIR", "/app/logs/tensorboard")
    results_dir: str = os.getenv("RESULTS_DIR", "/app/results")
    profiles_dir: str = os.getenv("PROFILES_DIR", "/app/results/profiles")
    models_dir: str = os.getenv("MODELS_DIR", "/app/results/models")

    device: str = "cuda" if os.getenv("GPU_ENABLED", "true").lower() == "true" else "cpu"
