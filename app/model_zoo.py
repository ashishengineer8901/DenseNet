from __future__ import annotations
import time
from typing import Tuple

import torch
import torchvision.models as models

def load_densenet121(num_classes: int, device: str = "cuda") -> Tuple[torch.nn.Module, float]:
    """Load DenseNet-121 and swap classifier for `num_classes` if needed.
    Returns: (model, load_time_seconds)
    """
    t0 = time.perf_counter()
    # Use weights for backbone if available; replace classifier for non-ImageNet datasets
    try:
        weights = models.DenseNet121_Weights.IMAGENET1K_V1
        model = models.densenet121(weights=weights)
    except Exception:
        model = models.densenet121(weights=None)

    if getattr(model, 'classifier', None) is not None:
        in_features = model.classifier.in_features
        if num_classes != 1000:
            model.classifier = torch.nn.Linear(in_features, num_classes)

    model.eval().to(device)
    load_time = time.perf_counter() - t0
    return model, load_time
