"""Entropy coding utilities: theoretical entropy + Huffman coding for quantized weights."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import heapq
from collections import Counter
import numpy as np
import torch


@torch.no_grad()
def get_quantized_indices(model, bits: int):
    """Quantize all parameters to integer indices in [-2^(b-1)+1, 2^(b-1)-1] (symmetric).
    Returns a flat numpy array of int indices (one per parameter), and a list of per-tensor scales.
    """
    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax
    all_idx = []
    scales = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        max_abs = p.abs().max().item()
        scale = max_abs / qmax if max_abs > 1e-12 else 1.0
        idx = torch.round(p / scale).clamp(qmin, qmax).to(torch.int64)
        all_idx.append(idx.cpu().numpy().flatten())
        scales.append(scale)
    return np.concatenate(all_idx), scales


def shannon_entropy_bits(symbols: np.ndarray) -> float:
    """Empirical entropy in bits/symbol of a discrete sequence."""
    counts = np.array(list(Counter(symbols).values()), dtype=np.float64)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return float(-(probs * np.log2(probs)).sum())


def huffman_codelengths(symbols: np.ndarray) -> dict:
    """Build Huffman codes; return a dict {symbol: code_length_in_bits}.
    For typical INR weight distributions this gets within a fraction of a bit of Shannon entropy.
    """
    counts = Counter(symbols.tolist())
    if len(counts) == 1:
        # only one symbol -> 1 bit per symbol (trivial)
        return {next(iter(counts)): 1}

    # priority queue of (freq, unique_id, [list of (symbol, current_code_length)])
    heap = []
    uid = 0
    for sym, c in counts.items():
        heapq.heappush(heap, (c, uid, [(sym, 0)]))
        uid += 1
    while len(heap) > 1:
        f1, _, l1 = heapq.heappop(heap)
        f2, _, l2 = heapq.heappop(heap)
        merged = [(s, ln + 1) for (s, ln) in l1] + [(s, ln + 1) for (s, ln) in l2]
        heapq.heappush(heap, (f1 + f2, uid, merged))
        uid += 1
    final = heap[0][2]
    return {s: ln for s, ln in final}


def huffman_avg_bits_per_symbol(symbols: np.ndarray) -> float:
    """Average code length under Huffman coding (in bits/symbol)."""
    code_lens = huffman_codelengths(symbols)
    counts = Counter(symbols.tolist())
    total = sum(counts.values())
    return sum(code_lens[s] * c for s, c in counts.items()) / total


def codec_bpp(model, H: int, W: int, bits: int, use_huffman: bool = True) -> dict:
    """Compute bpp under different coding schemes after b-bit quantization.
    Returns: {'fixed': fixed-rate bpp, 'huffman': Huffman bpp, 'shannon': Shannon lower bound bpp}.
    """
    indices, _ = get_quantized_indices(model, bits=bits)
    n_pixels = H * W
    n_params = indices.size
    fixed = n_params * bits / n_pixels
    H_emp = shannon_entropy_bits(indices)
    shannon = n_params * H_emp / n_pixels
    if use_huffman:
        huff = n_params * huffman_avg_bits_per_symbol(indices) / n_pixels
    else:
        huff = None
    return {"fixed": fixed, "huffman": huff, "shannon": shannon, "n_params": n_params,
            "H_per_symbol": H_emp}