from __future__ import annotations
from typing import Tuple
import torch

def apply_baseline(model: torch.nn.Module, device: str) -> Tuple[torch.nn.Module, str]:
    model = model.to(device)
    return model, "baseline"

def apply_amp_channels_last(model: torch.nn.Module, device: str) -> Tuple[torch.nn.Module, str]:
    model = model.to(memory_format=torch.channels_last).to(device)
    return model, "amp_channels_last"

def apply_fp16_static(model: torch.nn.Module, device: str) -> Tuple[torch.nn.Module, str]:
    model = model.to(memory_format=torch.channels_last).half().to(device)
    return model, "fp16_static"

def apply_compile(model: torch.nn.Module, device: str) -> Tuple[torch.nn.Module, str]:
    model = model.to(device)
    try:
        compiled = torch.compile(model, mode="max-autotune")
        return compiled, "compile"
    except Exception:
        return model, "compile_unsupported"

def apply_torchscript(model: torch.nn.Module, device: str) -> Tuple[torch.nn.Module, str]:
    model = model.to(device)
    example = torch.randn(1, 3, 224, 224, device=device)
    with torch.inference_mode():
        try:
            traced = torch.jit.trace(model, example, strict=False)
            traced = torch.jit.freeze(traced)
            return traced, "torchscript"
        except Exception:
            return model, "torchscript_unsupported"

OPT_REGISTRY = {
    "baseline": apply_baseline,
    "amp_channels_last": apply_amp_channels_last,
    "fp16_static": apply_fp16_static,
    "compile": apply_compile,
    "torchscript": apply_torchscript,
}
