"""Utility functions for training, sampling, and FID preprocessing."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import make_grid, save_image


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _json_default(obj: Any) -> Any:
    """Convert common training objects into JSON-serializable values."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.device):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return obj.item()
        return obj.detach().cpu().tolist()
    return str(obj)


def save_json(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=_json_default)


@torch.no_grad()
def save_sample_grid(generator: torch.nn.Module, fixed_noise: torch.Tensor, path: str | Path, nrow: int = 8) -> None:
    generator.eval()
    fake = generator(fixed_noise).detach().cpu()
    # Generator outputs [-1, 1]; save_image normalize=True maps to [0, 1].
    grid = make_grid(fake, nrow=nrow, normalize=True, value_range=(-1, 1))
    save_image(grid, str(path))


def images_to_uint8_3ch_299(images: torch.Tensor, from_tanh: bool) -> torch.Tensor:
    """Convert N x 1/3 x H x W tensor to uint8 N x 3 x 299 x 299 for Inception/FID.

    Args:
        images: Real images in [0, 1] when from_tanh=False, generated images in [-1, 1] when True.
        from_tanh: Whether to map from [-1, 1] to [0, 1].
    """
    if from_tanh:
        images = (images + 1.0) / 2.0
    images = images.clamp(0.0, 1.0)
    if images.shape[1] == 1:
        images = images.repeat(1, 3, 1, 1)
    images = F.interpolate(images, size=(299, 299), mode="bilinear", align_corners=False)
    return (images * 255.0).round().to(torch.uint8)


def latest_checkpoint(checkpoint_dir: str | Path) -> Path:
    ckpts = sorted(Path(checkpoint_dir).glob("generator_epoch_*.pt"))
    if not ckpts:
        final = Path(checkpoint_dir) / "generator_final.pt"
        if final.exists():
            return final
        raise FileNotFoundError(f"No generator checkpoint found in {checkpoint_dir}")
    return ckpts[-1]
