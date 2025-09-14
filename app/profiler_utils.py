from __future__ import annotations
from contextlib import contextmanager
import torch
from torch.profiler import profile, ProfilerActivity, schedule, tensorboard_trace_handler

@contextmanager
def tb_profiler(log_dir: str, run_name: str, active_steps: int = 3):
    """Context manager for PyTorch Profiler -> TensorBoard."""
    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    prof = profile(
        activities=activities,
        schedule=schedule(wait=1, warmup=1, active=active_steps, repeat=1),
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
        on_trace_ready=tensorboard_trace_handler(f"{log_dir}/{run_name}")
    )
    try:
        prof.__enter__()
        yield prof
    finally:
        prof.__exit__(None, None, None)
