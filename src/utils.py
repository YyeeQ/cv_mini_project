"""Utility functions: image loading, coordinate grid, metrics."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # avoid OpenMP conflict on Windows

import torch
import numpy as np
from PIL import Image


def load_image(path: str, max_size: int = 512) -> torch.Tensor:
    """Load an image and downsample so the long side <= max_size.
    Returns float tensor of shape (H, W, 3) with values in [0, 1].
    """
    img = Image.open(path).convert("RGB")
    if max(img.size) > max_size:
        scale = max_size / max(img.size)
        new_size = (int(img.size[0] * scale), int(img.size[1] * scale))
        img = img.resize(new_size, Image.LANCZOS)
    arr = np.asarray(img).astype(np.float32) / 255.0  # (H, W, 3) in [0, 1]
    return torch.from_numpy(arr)


def make_coord_grid(H: int, W: int, device: str = "cuda") -> torch.Tensor:
    """Return coordinate grid of shape (H*W, 2) with values in [-1, 1]."""
    ys = torch.linspace(-1, 1, H, device=device)
    xs = torch.linspace(-1, 1, W, device=device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2)  # (H*W, 2)
    return coords


def psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """PSNR between two tensors in [0, 1]."""
    mse = ((pred - gt) ** 2).mean().item()
    if mse < 1e-10:
        return 99.0
    return -10.0 * float(np.log10(mse))