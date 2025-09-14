from __future__ import annotations
import io
import os
import time
import threading
from typing import Dict, Optional

import psutil
import torch
from pynvml import (
    nvmlInit, nvmlShutdown, nvmlDeviceGetHandleByIndex,
    nvmlDeviceGetUtilizationRates, nvmlDeviceGetMemoryInfo
)

class ResourceMonitor:
    """Samples CPU/GPU utilization and memory while a block of work runs."""
    def __init__(self, sample_interval: float = 0.1, device_index: int = 0):
        self.sample_interval = sample_interval
        self.device_index = device_index
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples = []  # list of dicts

    def _sample_loop(self):
        handle = None
        try:
            nvmlInit()
            handle = nvmlDeviceGetHandleByIndex(self.device_index)
            while not self._stop.is_set():
                cpu_pct = psutil.cpu_percent(interval=None)
                gpu_util = nvmlDeviceGetUtilizationRates(handle).gpu
                meminfo = nvmlDeviceGetMemoryInfo(handle)
                self.samples.append({
                    "cpu_pct": cpu_pct,
                    "gpu_pct": gpu_util,
                    "vram_used_mb": meminfo.used / (1024**2),
                })
                time.sleep(self.sample_interval)
        finally:
            try:
                nvmlShutdown()
            except Exception:
                pass

    def __enter__(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)

    def summary(self) -> Dict[str, float]:
        if not self.samples:
            return {"cpu_avg": 0.0, "gpu_avg": 0.0, "vram_max_mb": 0.0}
        cpu_avg = sum(s["cpu_pct"] for s in self.samples) / len(self.samples)
        gpu_avg = sum(s["gpu_pct"] for s in self.samples) / len(self.samples)
        vram_max = max(s["vram_used_mb"] for s in self.samples)
        return {"cpu_avg": cpu_avg, "gpu_avg": gpu_avg, "vram_max_mb": vram_max}

def model_size_mb(model: torch.nn.Module) -> float:
    """Serialize state_dict to bytes and return size in MB."""
    buffer = io.BytesIO()
    # Some compiled/TS modules still expose state_dict; if not, fall back to 0-size
    try:
        torch.save(model.state_dict(), buffer)
        size = len(buffer.getvalue()) / (1024**2)
    except Exception:
        size = 0.0
    return size

def ensure_dirs(*paths: str) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)
