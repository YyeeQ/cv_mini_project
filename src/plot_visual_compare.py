"""Side-by-side qualitative comparison: Original / SIREN-q12 / JPEG at matched bpp."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import io
import argparse
import copy
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt

from model import SIREN
from utils import load_image, make_coord_grid, psnr
from bpp_utils import num_params, bpp_quantized, quantize_weights_inplace


@torch.no_grad()
def render_full(model, coords_all, H, W, chunk=262144):
    preds = []
    for i in range(0, coords_all.shape[0], chunk):
        preds.append(model(coords_all[i:i + chunk]))
    return torch.cat(preds, dim=0).reshape(H, W, 3).clamp(0, 1)


def jpeg_at_bpp(img_uint8, target_bpp, H, W):
    """Find the JPEG quality whose bpp is closest to target_bpp; return the decoded image and actual bpp/PSNR."""
    pil = Image.fromarray(img_uint8)
    best = None
    for q in range(5, 96, 2):
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=q)
        bpp = buf.tell() * 8.0 / (H * W)
        if best is None or abs(bpp - target_bpp) < abs(best[0] - target_bpp):
            buf.seek(0)
            decoded = np.asarray(Image.open(buf).convert("RGB"))
            best = (bpp, decoded, q)
    return best  # (actual_bpp, decoded_uint8, quality)


def main(image_path, out_path, iters, max_size, hidden_dim, num_layers):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    img = load_image(image_path, max_size=max_size).to(device)
    H, W, _ = img.shape
    coords_all = make_coord_grid(H, W, device=device)
    targets_all = img.reshape(-1, 3)
    img_uint8 = (img.cpu().numpy() * 255).astype(np.uint8)
    N = coords_all.shape[0]

    # train SIREN
    print("[info] training SIREN...")
    model = SIREN(hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(iters):
        idx = torch.randint(0, N, (65536,), device=device)
        pred = model(coords_all[idx])
        loss = ((pred - targets_all[idx]) ** 2).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()

    # quantize to 12-bit (close to lossless)
    m_q = copy.deepcopy(model)
    quantize_weights_inplace(m_q, bits=12)
    siren_full = render_full(m_q, coords_all, H, W)
    siren_uint8 = (siren_full.cpu().numpy() * 255).astype(np.uint8)
    siren_psnr = psnr(siren_full, img)
    siren_bpp = bpp_quantized(model, H, W, bits=12)
    print(f"[info] SIREN-q12: {siren_bpp:.2f} bpp, {siren_psnr:.2f} dB")

    # JPEG at the same bpp
    jpeg_bpp, jpeg_uint8, jpeg_q = jpeg_at_bpp(img_uint8, siren_bpp, H, W)
    jpeg_psnr = psnr(torch.from_numpy(jpeg_uint8.astype(np.float32) / 255.0),
                     torch.from_numpy(img_uint8.astype(np.float32) / 255.0))
    print(f"[info] JPEG q={jpeg_q}: {jpeg_bpp:.2f} bpp, {jpeg_psnr:.2f} dB")

    # plot 1x3 comparison + zoom-in crop row
    crop_y, crop_x, crop_h, crop_w = int(H * 0.30), int(W * 0.55), int(H * 0.30), int(W * 0.30)
    def crop(arr): return arr[crop_y:crop_y + crop_h, crop_x:crop_x + crop_w]

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5),
                             gridspec_kw={"height_ratios": [3, 2]})

    titles = [
        "Original",
        f"SIREN-q12  ({siren_bpp:.2f} bpp, {siren_psnr:.2f} dB)",
        f"JPEG q={jpeg_q}  ({jpeg_bpp:.2f} bpp, {jpeg_psnr:.2f} dB)",
    ]
    images = [img_uint8, siren_uint8, jpeg_uint8]

    for col, (im, t) in enumerate(zip(images, titles)):
        axes[0, col].imshow(im)
        axes[0, col].set_title(t, fontsize=10)
        axes[0, col].axis("off")
        # red box on full image showing the crop region
        rect = patches_rect(crop_x, crop_y, crop_w, crop_h)
        axes[0, col].add_patch(rect)

        axes[1, col].imshow(crop(im))
        axes[1, col].set_title("zoom-in", fontsize=9)
        axes[1, col].axis("off")

    fig.suptitle("Qualitative comparison at matched bpp", fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[done] {out_path}")


def patches_rect(x, y, w, h):
    import matplotlib.patches as mpatches
    return mpatches.Rectangle((x, y), w, h, linewidth=2, edgecolor="red", facecolor="none")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=str, default="../data/jcsmr.jpg")
    p.add_argument("--out", type=str, default="../results/fig_visual_compare.png")
    p.add_argument("--iters", type=int, default=5000)
    p.add_argument("--max_size", type=int, default=512)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=4)
    args = p.parse_args()
    main(args.image, args.out, args.iters, args.max_size, args.hidden_dim, args.num_layers)