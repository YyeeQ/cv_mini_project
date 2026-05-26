"""Sweep SIREN model sizes and (optionally) weight quantization to build an RD curve."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import copy
import time
import json
import numpy as np
import torch
from PIL import Image

from model import SIREN
from utils import load_image, make_coord_grid, psnr
from bpp_utils import num_params, bpp_float32, bpp_quantized, quantize_weights_inplace


@torch.no_grad()
def render_full(model, coords_all, H, W, chunk=262144):
    preds = []
    for i in range(0, coords_all.shape[0], chunk):
        preds.append(model(coords_all[i:i + chunk]))
    return torch.cat(preds, dim=0).reshape(H, W, 3).clamp(0, 1)


def train_one(img, coords_all, targets_all, H, W, hidden_dim, num_layers,
              iters, lr, batch_size, device):
    model = SIREN(hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    N = coords_all.shape[0]
    for step in range(iters):
        idx = torch.randint(0, N, (batch_size,), device=device)
        pred = model(coords_all[idx])
        loss = ((pred - targets_all[idx]) ** 2).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    return model


def main(image_path: str, out_dir: str, iters: int, max_size: int):
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    img = load_image(image_path, max_size=max_size).to(device)
    H, W, _ = img.shape
    coords_all = make_coord_grid(H, W, device=device)
    targets_all = img.reshape(-1, 3)

    # configurations to sweep: (hidden_dim, num_layers)
    configs = [
        (32, 3), (32, 4),
        (64, 3), (64, 4), (64, 5),
        (96, 4),
        (128, 3), (128, 4), (128, 5),
        (192, 4),
        (256, 4),
    ]

    results = []  # list of dicts
    for hd, nl in configs:
        t0 = time.time()
        model = train_one(img, coords_all, targets_all, H, W,
                          hidden_dim=hd, num_layers=nl,
                          iters=iters, lr=1e-3, batch_size=65536, device=device)
        # float32 evaluation
        full = render_full(model, coords_all, H, W)
        psnr_fp32 = psnr(full, img)
        bpp_fp32 = bpp_float32(model, H, W)
        n_p = num_params(model)

        # 8-bit and 16-bit quantized evaluation (on a copy so we don't lose the fp32 weights)
        def quant_psnr(bits):
            m_copy = copy.deepcopy(model)
            quantize_weights_inplace(m_copy, bits=bits)
            full_q = render_full(m_copy, coords_all, H, W)
            return psnr(full_q, img), bpp_quantized(model, H, W, bits=bits)

        psnr_q8, bpp_q8 = quant_psnr(8)
        psnr_q16, bpp_q16 = quant_psnr(16)

        results.append({
            "hidden_dim": hd, "num_layers": nl, "params": n_p,
            "bpp_fp32": bpp_fp32, "psnr_fp32": psnr_fp32,
            "bpp_q16":  bpp_q16,  "psnr_q16":  psnr_q16,
            "bpp_q8":   bpp_q8,   "psnr_q8":   psnr_q8,
            "elapsed_s": time.time() - t0,
        })
        print(f"hd={hd:3d} L={nl} | params {n_p:6d} | "
              f"fp32 {bpp_fp32:5.2f}bpp/{psnr_fp32:5.2f}dB | "
              f"q16 {bpp_q16:5.2f}bpp/{psnr_q16:5.2f}dB | "
              f"q8 {bpp_q8:5.2f}bpp/{psnr_q8:5.2f}dB | "
              f"{time.time()-t0:5.1f}s")

    # save json
    with open(os.path.join(out_dir, "sweep_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[done] saved sweep results to {out_dir}/sweep_results.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=str, default="../data/jcsmr.jpg")
    p.add_argument("--out_dir", type=str, default="../results/sweep")
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--max_size", type=int, default=512)
    args = p.parse_args()
    main(args.image, args.out_dir, args.iters, args.max_size)