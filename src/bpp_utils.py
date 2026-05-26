"""Compute bits-per-pixel (bpp) for INR models, with optional weight quantization."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np


def num_params(model: torch.nn.Module) -> int:
    """Total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def bpp_float32(model: torch.nn.Module, H: int, W: int) -> float:
    """bpp assuming each parameter is stored as 32-bit float."""
    return num_params(model) * 32.0 / (H * W)


def bpp_quantized(model: torch.nn.Module, H: int, W: int, bits: int = 8) -> float:
    """bpp assuming each parameter is stored as `bits`-bit integer.
    (We also need 64 bits per parameter group for scale+zero-point, but that's negligible.)
    """
    return num_params(model) * float(bits) / (H * W)


@torch.no_grad()
def quantize_weights_inplace(model: torch.nn.Module, bits: int = 8) -> dict:
    """Per-tensor symmetric uniform quantization of all weight tensors (and biases).
    Modifies model parameters in place. Returns a dict of (qmin, qmax, scale) per param for diagnostics.
    """
    qmax = 2 ** (bits - 1) - 1   # e.g. 127 for 8-bit
    qmin = -qmax
    info = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        max_abs = p.abs().max().item()
        if max_abs < 1e-12:
            scale = 1.0
        else:
            scale = max_abs / qmax
        # quantize then dequantize
        q = torch.round(p / scale).clamp(qmin, qmax)
        p.copy_(q * scale)
        info[name] = (qmin, qmax, scale)
    return info