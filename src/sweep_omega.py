"""Sweep SIREN's omega_0 hyperparameter."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
import time
import numpy as np
import torch

from model import SIREN
from utils import load_image, make_coord_grid, psnr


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

    omegas = [5.0, 10.0, 15.0, 20.0, 30.0, 50.0, 80.0]
    results = []
    print(f"{'omega_0':>8}  {'PSNR (dB)':>10}  {'time (s)':>10}")
    for w0 in omegas:
        torch.manual_seed(0)
        model = SIREN(hidden_dim=hidden_dim, num_layers=num_layers, omega_0=w0).to(device)
        optim = torch.optim.Adam(model.parameters(), lr=1e-3)
        t0 = time.time()
        for step in range(iters):
            idx = torch.randint(0, N, (65536,), device=device)
            pred = model(coords_all[idx])
            loss = ((pred - targets_all[idx]) ** 2).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
        full = render_full(model, coords_all, H, W)
        ps = psnr(full, img)
        elapsed = time.time() - t0
        results.append({"omega_0": w0, "psnr": ps, "elapsed_s": elapsed})
        print(f"{w0:>8.1f}  {ps:>10.2f}  {elapsed:>10.1f}")

    with open(os.path.join(out_dir, "omega_sweep.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[done] saved to {out_dir}/omega_sweep.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=str, default="../data/jcsmr.jpg")
    p.add_argument("--out_dir", type=str, default="../results/sweep")
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--max_size", type=int, default=512)
    args = p.parse_args()
    main(args.image, args.out_dir, args.iters, args.hidden_dim, args.num_layers, args.max_size)