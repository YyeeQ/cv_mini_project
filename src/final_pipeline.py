"""Final compression pipeline: train -> prune -> finetune -> quantize -> entropy code."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import copy
import time
import json
import torch

from model import SIREN
from utils import load_image, make_coord_grid, psnr
from bpp_utils import quantize_weights_inplace
from pruning import prune_global_magnitude, apply_masks, measured_sparsity
from entropy import codec_bpp


@torch.no_grad()
def render_full(model, coords_all, H, W, chunk=262144):
    preds = []
    for i in range(0, coords_all.shape[0], chunk):
        preds.append(model(coords_all[i:i + chunk]))
    return torch.cat(preds, dim=0).reshape(H, W, 3).clamp(0, 1)


def train_loop(model, coords_all, targets_all, iters, lr, batch, device, masks=None):
    """If `masks` is given, re-apply them after every step (sparse finetuning)."""
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    N = coords_all.shape[0]
    for step in range(iters):
        idx = torch.randint(0, N, (batch,), device=device)
        pred = model(coords_all[idx])
        loss = ((pred - targets_all[idx]) ** 2).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
        if masks is not None:
            apply_masks(model, masks)
    return model


def evaluate(model, coords_all, img, H, W, bits):
    full = render_full(model, coords_all, H, W)
    ps = psnr(full, img)
    bpp = codec_bpp(model, H, W, bits=bits, use_huffman=True)
    return ps, bpp


def main(image_path, out_dir, iters, finetune_iters, max_size):
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    img = load_image(image_path, max_size=max_size).to(device)
    H, W, _ = img.shape
    coords_all = make_coord_grid(H, W, device=device)
    targets_all = img.reshape(-1, 3)

    configs = [(64, 4), (96, 4), (128, 4), (192, 4)]
    prune_ratios = [0.0, 0.2, 0.4, 0.6]
    quant_bits = 12

    results = []
    for hd, nl in configs:
        print(f"\n[config] hidden={hd}, layers={nl}")
        # train base model
        torch.manual_seed(0)
        model_base = SIREN(hidden_dim=hd, num_layers=nl).to(device)
        train_loop(model_base, coords_all, targets_all, iters, 1e-3, 65536, device)

        for pr in prune_ratios:
            t0 = time.time()
            m = copy.deepcopy(model_base)
            masks = prune_global_magnitude(m, sparsity=pr)

            # finetune (only if pruned)
            psnr_pre_ft = None
            if pr > 0 and finetune_iters > 0:
                full_pre = render_full(m, coords_all, img.shape[0], img.shape[1])
                psnr_pre_ft = psnr(full_pre, img)
                # finetune at lower lr to avoid drift
                train_loop(m, coords_all, targets_all, finetune_iters, 5e-4, 65536, device, masks=masks)

            # quantize after pruning + finetune
            quantize_weights_inplace(m, bits=quant_bits)

            ps, bpp = evaluate(m, coords_all, img, H, W, bits=quant_bits)
            sparsity = measured_sparsity(m)

            entry = {
                "hidden_dim": hd, "num_layers": nl,
                "prune_ratio": pr, "measured_sparsity": sparsity,
                "quant_bits": quant_bits,
                "n_params": bpp["n_params"],
                "psnr_pre_finetune": psnr_pre_ft,
                "psnr_post": ps,
                "bpp_fixed": bpp["fixed"],
                "bpp_huffman": bpp["huffman"],
                "bpp_shannon": bpp["shannon"],
                "elapsed_s": time.time() - t0,
            }
            results.append(entry)

            pre_str = f"pre-FT {psnr_pre_ft:5.2f} | " if psnr_pre_ft is not None else " " * 14
            print(f"  prune={pr:.1f} ({sparsity:.0%}) | {pre_str}"
                  f"post {ps:5.2f} | bpp fix={bpp['fixed']:.2f} "
                  f"huff={bpp['huffman']:.2f} | {time.time()-t0:.1f}s")

    out_json = os.path.join(out_dir, "final_pipeline.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[done] saved to {out_json}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=str, default="../data/jcsmr.jpg")
    p.add_argument("--out_dir", type=str, default="../results/sweep")
    p.add_argument("--iters", type=int, default=5000)
    p.add_argument("--finetune_iters", type=int, default=2000)
    p.add_argument("--max_size", type=int, default=512)
    args = p.parse_args()
    main(args.image, args.out_dir, args.iters, args.finetune_iters, args.max_size)