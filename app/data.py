from __future__ import annotations
from typing import Tuple
import warnings

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def _transforms_imagenet() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def get_val_loader(dataset: str, data_dir: str, batch_size: int, eval_samples: int) -> Tuple[DataLoader, int]:
    """Return a DataLoader and num_classes for validation.
    - CIFAR10 (downloaded automatically) is default for reproducibility.
    - IMAGENET_FOLDER expects ImageNet-style folder at `data_dir`.
    - If offline or download fails, falls back to FakeData.
    """
    dataset = dataset.upper()
    if dataset == "CIFAR10":
        tfm = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        try:
            dset = datasets.CIFAR10(root=data_dir, train=False, transform=tfm, download=True)
            num_classes = 10
        except Exception as e:
            warnings.warn(f"CIFAR10 unavailable ({e}); falling back to FakeData for eval.")
            tfm_fake = _transforms_imagenet()
            dset = datasets.FakeData(size=max(eval_samples, 1000), image_size=(3,224,224), num_classes=1000, transform=tfm_fake)
            num_classes = 1000
    elif dataset == "IMAGENET_FOLDER":
        tfm = _transforms_imagenet()
        dset = datasets.ImageFolder(root=data_dir, transform=tfm)
        num_classes = len(dset.classes)
    else:
        tfm = _transforms_imagenet()
        dset = datasets.FakeData(size=max(eval_samples, 1000), image_size=(3,224,224), num_classes=1000, transform=tfm)
        num_classes = 1000

    if eval_samples and eval_samples < len(dset):
        dset = Subset(dset, list(range(eval_samples)))

    loader = DataLoader(dset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return loader, num_classes
