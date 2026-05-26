"""Magnitude-based pruning + mask application for finetuning."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch


@torch.no_grad()
def prune_global_magnitude(model: torch.nn.Module, sparsity: float) -> dict:
    """Set the smallest-magnitude `sparsity` fraction of weights to zero, in place.
    Returns a dict {param_name: bool mask}: True = keep, False = zeroed.
    Biases are never pruned.
    """
    assert 0.0 <= sparsity < 1.0
    masks = {}
    if sparsity == 0.0:
        for name, p in model.named_parameters():
            masks[name] = torch.ones_like(p, dtype=torch.bool)
        return masks

    mags = []
    for name, p in model.named_parameters():
        if "bias" in name or not p.requires_grad:
            continue
        mags.append(p.abs().flatten())
    all_mags = torch.cat(mags)
    k = int(sparsity * all_mags.numel())
    threshold = torch.kthvalue(all_mags, k).values.item() if k > 0 else 0.0

    for name, p in model.named_parameters():
        if "bias" in name or not p.requires_grad:
            masks[name] = torch.ones_like(p, dtype=torch.bool)
            continue
        mask = p.abs() > threshold
        p.mul_(mask)
        masks[name] = mask
    return masks


@torch.no_grad()
def apply_masks(model: torch.nn.Module, masks: dict) -> None:
    """Re-zero the pruned positions; call after every optimizer.step()."""
    for name, p in model.named_parameters():
        if name in masks:
            p.mul_(masks[name])


@torch.no_grad()
def measured_sparsity(model: torch.nn.Module) -> float:
    total, zeros = 0, 0
    for name, p in model.named_parameters():
        if "bias" in name:
            continue
        total += p.numel()
        zeros += (p == 0).sum().item()
    return zeros / total if total else 0.0