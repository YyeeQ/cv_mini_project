"""Train a Coordinate MLP on a single image."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import time
import numpy as np
import torch
from PIL import Image

from model import CoordMLP, SIREN
from utils import load_image, make_coord_grid, psnr


def render_full(model: torch.nn.Module, coords_all: torch.Tensor, H: int, W: int, chunk: int = 262144) -> torch.Tensor:
    """Render the full image in chunks to avoid OOM."""
    preds = []
    with torch.no_grad():
        for i in range(0, coords_all.shape[0], chunk):
            preds.append(model(coords_all[i:i + chunk]))
    return torch.cat(preds, dim=0).reshape(H, W, 3).clamp(0, 1)


def train(
    image_path: str,
    out_path: str,
    model_type: str = "mlp",
    num_freqs: int = 10,
    hidden_dim: int = 128,
    num_layers: int = 4,
    iters: int = 5000,
    lr: float = 1e-3,
    batch_size: int = 65536,
    max_size: int = 512,
    seed: int = 0,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[info] device: {device}")

    # data
    img = load_image(image_path, max_size=max_size).to(device)  # (H, W, 3)
    H, W, _ = img.shape
    coords_all = make_coord_grid(H, W, device=device)            # (H*W, 2)
    targets_all = img.reshape(-1, 3)                             # (H*W, 3)
    N = coords_all.shape[0]
    print(f"[info] image size: {H} x {W}  ({N} pixels)")

    # model
    if model_type == "siren":
        model = SIREN(hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    else:
        model = CoordMLP(num_freqs=num_freqs, hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    print(f"[info] model params: {model.num_params():,}  hidden={hidden_dim}  layers={num_layers}  L={num_freqs}")

    # train
    t0 = time.time()
    for step in range(iters):
        idx = torch.randint(0, N, (batch_size,), device=device)
        pred = model(coords_all[idx])
        loss = ((pred - targets_all[idx]) ** 2).mean()

        optim.zero_grad()
        loss.backward()
        optim.step()

        if step == 0 or (step + 1) % 500 == 0:
            full = render_full(model, coords_all, H, W)
            cur_psnr = psnr(full, img)
            print(f"step {step + 1:5d}  loss {loss.item():.5f}  PSNR {cur_psnr:.2f} dB  "
                  f"elapsed {time.time() - t0:.1f}s")

    # save final reconstruction
    full = render_full(model, coords_all, H, W)
    final_psnr = psnr(full, img)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img_np = (full.cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(img_np).save(out_path)
    print(f"[done] saved to {out_path}, final PSNR {final_psnr:.2f} dB")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=str, default="../data/jcsmr.jpg")
    p.add_argument("--out", type=str, default="../results/recon.png")
    p.add_argument("--num_freqs", type=int, default=10)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--iters", type=int, default=5000)
    p.add_argument("--max_size", type=int, default=512)
    p.add_argument("--model_type", type=str, default="mlp", choices=["mlp", "siren"])
    args = p.parse_args()
    train(args.image, args.out, args.model_type, args.num_freqs, args.hidden_dim, args.num_layers, args.iters, max_size=args.max_size)