"""Train one good SIREN, then evaluate it at multiple quantization levels."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import copy
import json
import time
import numpy as np
import torch

from model import SIREN
from utils import load_image, make_coord_grid, psnr
from bpp_utils import num_params, bpp_quantized, bpp_float32, quantize_weights_inplace


@torch.no_grad()
def render_full(model, coords_all, H, W, chunk=262144):
    preds = []
    for i in range(0, coords_all.shape[0], chunk):
        preds.append(model(coords_all[i:i + chunk]))
    return torch.cat(preds, dim=0).reshape(H, W, 3).clamp(0, 1)


def main(image_path, out_dir, iters, hidden_dim, num_layers, max_size):
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    img = load_image(image_path, max_size=max_size).to(device)
    H, W, _ = img.shape
    coords_all = make_coord_grid(H, W, device=device)
    targets_all = img.reshape(-1, 3)
    N = coords_all.shape[0]

    # train one SIREN
    model = SIREN(hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    print(f"[info] training SIREN hd={hidden_dim} L={num_layers} for {iters} iters...")
    t0 = time.time()
    for step in range(iters):
        idx = torch.randint(0, N, (65536,), device=device)
        pred = model(coords_all[idx])
        loss = ((pred - targets_all[idx]) ** 2).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    print(f"[info] training done in {time.time()-t0:.1f}s")

    # evaluate at multiple quant levels
    full_fp32 = render_full(model, coords_all, H, W)
    psnr_fp32 = psnr(full_fp32, img)
    print(f"\n{'bits':>5}  {'bpp':>6}  {'PSNR (dB)':>10}")
    print(f"{'fp32':>5}  {bpp_float32(model, H, W):>6.2f}  {psnr_fp32:>10.2f}")

    results = [{"bits": 32, "bpp": bpp_float32(model, H, W), "psnr": psnr_fp32}]
    for bits in [16, 12, 10, 8, 6, 5, 4, 3, 2]:
        m_copy = copy.deepcopy(model)
        quantize_weights_inplace(m_copy, bits=bits)
        full_q = render_full(m_copy, coords_all, H, W)
        ps = psnr(full_q, img)
        bpp = bpp_quantized(model, H, W, bits=bits)
        results.append({"bits": bits, "bpp": bpp, "psnr": ps})
        print(f"{bits:>5}  {bpp:>6.2f}  {ps:>10.2f}")

    with open(os.path.join(out_dir, "quant_sweep.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[done] saved to {out_dir}/quant_sweep.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=str, default="../data/jcsmr.jpg")
    p.add_argument("--out_dir", type=str, default="../results/sweep")
    p.add_argument("--iters", type=int, default=5000)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--max_size", type=int, default=512)
    args = p.parse_args()
    main(args.image, args.out_dir, args.iters, args.hidden_dim, args.num_layers, args.max_size)