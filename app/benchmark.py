from __future__ import annotations
import csv
import os
import time
from typing import Dict, List

import torch
import psutil
from torch.utils.tensorboard import SummaryWriter

from .config import Config
from .data import get_val_loader
from .model_zoo import load_densenet121
from .optimizations import OPT_REGISTRY
from .profiler_utils import tb_profiler
from .utils import ResourceMonitor, model_size_mb, ensure_dirs

def _accuracy_topk(logits: torch.Tensor, targets: torch.Tensor, topk=(1,5)) -> Dict[str, float]:
    with torch.inference_mode():
        maxk = max(topk)
        _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))
        res = {}
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            res[f"top{k}"] = float(correct_k.item())
        return res

def run_single(config: Config, variant: str, batch_size: int, writer: SummaryWriter) -> Dict[str, float]:
    device = config.device
    loader, num_classes = get_val_loader(config.val_dataset, config.val_data_dir, batch_size, config.eval_samples)

    model, load_time = load_densenet121(num_classes=num_classes, device=device)

    # Apply optimization
    apply_fn = OPT_REGISTRY.get(variant, OPT_REGISTRY["baseline"])
    model, variant_name = apply_fn(model, device)

    # Prepare identifiers
    run_tag = f"{variant_name}_bs{batch_size}"

    # Accumulators
    n_samples = 0
    total_latency = 0.0
    correct1 = 0.0
    correct5 = 0.0

    # Memory tracking (CUDA alloc peak)
    if torch.cuda.is_available() and device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ensure_dirs(config.profiles_dir)
    with ResourceMonitor(sample_interval=0.1) as mon:
        with tb_profiler(config.log_dir, run_tag, active_steps=3) as prof:
            for step, (images, targets) in enumerate(loader):
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                with torch.inference_mode():
                    if variant_name in ("amp_channels_last",) and device == "cuda":
                        with torch.cuda.amp.autocast(dtype=torch.float16):
                            logits = model(images.to(memory_format=torch.channels_last))
                    else:
                        logits = model(images)

                if device == "cuda":
                    torch.cuda.synchronize()
                batch_latency = (time.perf_counter() - t0) * 1000.0  # ms

                accs = _accuracy_topk(logits, targets, topk=(1,5))
                bsz = images.size(0)
                correct1 += accs["top1"]
                correct5 += accs["top5"]
                n_samples += bsz
                total_latency += batch_latency

                prof.step()

    mon_sum = mon.summary()

    vram_peak_mb = 0.0
    if torch.cuda.is_available() and device == "cuda":
        vram_peak_mb = torch.cuda.max_memory_allocated() / (1024**2)

    avg_latency_ms = total_latency / max(1, len(loader))
    throughput = n_samples / (total_latency / 1000.0) if total_latency > 0 else 0.0
    top1 = (correct1 / max(1, n_samples)) * 100.0
    top5 = (correct5 / max(1, n_samples)) * 100.0

    msize = model_size_mb(model)

    # Scalars to TB
    writer.add_scalar(f"{run_tag}/latency_ms_per_batch", avg_latency_ms, 0)
    writer.add_scalar(f"{run_tag}/throughput_samples_per_sec", throughput, 0)
    writer.add_scalar(f"{run_tag}/cpu_util_avg_pct", mon_sum["cpu_avg"], 0)
    writer.add_scalar(f"{run_tag}/gpu_util_avg_pct", mon_sum["gpu_avg"], 0)
    writer.add_scalar(f"{run_tag}/vram_peak_mb", vram_peak_mb, 0)
    writer.add_scalar(f"{run_tag}/accuracy_top1", top1, 0)
    writer.add_scalar(f"{run_tag}/accuracy_top5", top5, 0)

    return {
        "model_variant": "densenet121",
        "batch_size": batch_size,
        "device": device,
        "ram_usage_mb": psutil.virtual_memory().used / (1024**2),
        "vram_usage_mb": mon_sum["vram_max_mb"],
        "cpu_utilization_pct": mon_sum["cpu_avg"],
        "gpu_utilization_pct": mon_sum["gpu_avg"],
        "latency_ms": avg_latency_ms,
        "throughput_samples_sec": throughput,
        "accuracy_top1": top1,
        "accuracy_top5": top5,
        "model_size_mb": msize,
        "optimization_technique": variant_name,
        "model_load_time_s": load_time,
    }

def write_csv_row(path: str, header: List[str], row: Dict[str, float]) -> None:
    exists = os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k) for k in header})
