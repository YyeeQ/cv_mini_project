"""Record PSNR vs training iterations for SIREN and ReLU+PE."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
import time
import numpy as np
import torch

from model import SIREN, CoordMLP
from utils import load_image, make_coord_grid, psnr


@torch.no_grad()
def render_full(model, coords_all, H, W, chunk=262144):
    preds = []
    for i in range(0, coords_all.shape[0], chunk):
        preds.append(model(coords_all[i:i + chunk]))
    return torch.cat(preds, dim=0).reshape(H, W, 3).clamp(0, 1)


def run_one(model_fn, name, img, coords_all, targets_all, H, W, iters, log_every, device):
    model = model_fn().to(device)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    N = coords_all.shape[0]
    history = []
    print(f"[info] training {name}...")
    t0 = time.time()
    for step in range(iters):
        idx = torch.randint(0, N, (65536,), device=device)
        pred = model(coords_all[idx])
        loss = ((pred - targets_all[idx]) ** 2).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
        if (step + 1) % log_every == 0:
            full = render_full(model, coords_all, H, W)
            ps = psnr(full, img)
            history.append({"step": step + 1, "psnr": ps})
    print(f"[info] {name} done in {time.time()-t0:.1f}s, final PSNR {history[-1]['psnr']:.2f} dB")
    return history


def main(image_path, out_dir, iters, log_every, max_size, hidden_dim, num_layers):
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    img = load_image(image_path, max_size=max_size).to(device)
    H, W, _ = img.shape
    coords_all = make_coord_grid(H, W, device=device)
    targets_all = img.reshape(-1, 3)

    siren_hist = run_one(
        lambda: SIREN(hidden_dim=hidden_dim, num_layers=num_layers),
        "SIREN", img, coords_all, targets_all, H, W, iters, log_every, device)
    relu_hist = run_one(
        lambda: CoordMLP(num_freqs=10, hidden_dim=hidden_dim, num_layers=num_layers),
        "ReLU+PE", img, coords_all, targets_all, H, W, iters, log_every, device)

    out = {"siren": siren_hist, "relu_pe": relu_hist}
    with open(os.path.join(out_dir, "training_curve.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"[done] saved to {out_dir}/training_curve.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=str, default="../data/jcsmr.jpg")
    p.add_argument("--out_dir", type=str, default="../results/sweep")
    p.add_argument("--iters", type=int, default=8000)
    p.add_argument("--log_every", type=int, default=200)
    p.add_argument("--max_size", type=int, default=512)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=4)
    args = p.parse_args()
    main(args.image, args.out_dir, args.iters, args.log_every, args.max_size, args.hidden_dim, args.num_layers)