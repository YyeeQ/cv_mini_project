"""Generate a JPEG rate-distortion curve as a baseline."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import io
import numpy as np
import torch
from PIL import Image

from utils import load_image, psnr


def jpeg_compress_decompress(img_np_uint8: np.ndarray, quality: int) -> tuple[np.ndarray, int]:
    """Compress an image to JPEG at the given quality, then decompress.
    Returns (decoded_image_uint8, num_bytes).
    """
    pil = Image.fromarray(img_np_uint8)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    num_bytes = buf.tell()
    buf.seek(0)
    decoded = np.asarray(Image.open(buf).convert("RGB"))
    return decoded, num_bytes


def main(image_path: str, out_dir: str, max_size: int = 512):
    os.makedirs(out_dir, exist_ok=True)

    # load and downsample (same as for INR training, so the comparison is fair)
    img = load_image(image_path, max_size=max_size)  # (H, W, 3) float in [0,1]
    H, W, _ = img.shape
    img_np_uint8 = (img.numpy() * 255).astype(np.uint8)

    qualities = [5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 95]
    results = []
    print(f"{'quality':>8}  {'bpp':>7}  {'PSNR (dB)':>10}")
    for q in qualities:
        decoded, n_bytes = jpeg_compress_decompress(img_np_uint8, q)
        bpp = n_bytes * 8.0 / (H * W)
        psnr_val = psnr(torch.from_numpy(decoded.astype(np.float32) / 255.0),
                        torch.from_numpy(img_np_uint8.astype(np.float32) / 255.0))
        results.append((q, bpp, psnr_val, n_bytes))
        print(f"{q:>8}  {bpp:>7.3f}  {psnr_val:>10.2f}")

        # save a few representative reconstructions for the figure
        if q in [10, 30, 80]:
            Image.fromarray(decoded).save(os.path.join(out_dir, f"jpeg_q{q:02d}.png"))

    # also save the raw curve as a text file for later plotting
    with open(os.path.join(out_dir, "jpeg_curve.txt"), "w") as f:
        f.write("quality\tbpp\tpsnr\tbytes\n")
        for q, bpp, p, n in results:
            f.write(f"{q}\t{bpp:.4f}\t{p:.4f}\t{n}\n")
    print(f"[done] saved JPEG curve and reconstructions to {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=str, default="../data/jcsmr.jpg")
    p.add_argument("--out_dir", type=str, default="../results/jpeg")
    p.add_argument("--max_size", type=int, default=512)
    args = p.parse_args()
    main(args.image, args.out_dir, args.max_size)