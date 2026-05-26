"""Plot the rate-distortion curve: SIREN (fp32 / q16 / q8) vs JPEG."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
import matplotlib.pyplot as plt
import numpy as np


def load_jpeg_curve(path: str):
    bpps, psnrs = [], []
    with open(path) as f:
        next(f)
        for line in f:
            q, bpp, ps, n = line.strip().split("\t")
            bpps.append(float(bpp))
            psnrs.append(float(ps))
    order = np.argsort(bpps)
    return np.array(bpps)[order], np.array(psnrs)[order]


def load_sweep(path: str):
    with open(path) as f:
        return json.load(f)


def pareto_front(bpps: np.ndarray, psnrs: np.ndarray):
    """Keep points that are not dominated: a point is dominated if some other point has
    both lower bpp AND higher PSNR. We sort by bpp, then keep running max of PSNR."""
    order = np.argsort(bpps)
    bpps_s = bpps[order]
    psnrs_s = psnrs[order]
    keep = []
    best_psnr = -np.inf
    for i, p in enumerate(psnrs_s):
        if p > best_psnr:
            keep.append(i)
            best_psnr = p
    return bpps_s[keep], psnrs_s[keep]


def main(jpeg_curve: str, sweep_json: str, out_path: str):
    jpeg_bpp, jpeg_psnr = load_jpeg_curve(jpeg_curve)
    sweep = load_sweep(sweep_json)

    def extract(field_bpp, field_psnr):
        bpps  = np.array([s[field_bpp]  for s in sweep])
        psnrs = np.array([s[field_psnr] for s in sweep])
        return pareto_front(bpps, psnrs)

    fp32_bpp, fp32_psnr = extract("bpp_fp32", "psnr_fp32")
    q16_bpp,  q16_psnr  = extract("bpp_q16",  "psnr_q16")
    q8_bpp,   q8_psnr   = extract("bpp_q8",   "psnr_q8")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(jpeg_bpp, jpeg_psnr, "-o",  label="JPEG",         color="black", linewidth=2,   markersize=6)
    ax.plot(fp32_bpp, fp32_psnr, "--s", label="SIREN (fp32)", color="C0",    linewidth=1.8, markersize=7)
    ax.plot(q16_bpp,  q16_psnr,  ":^",  label="SIREN (q16)",  color="C1",    linewidth=1.8, markersize=7)
    ax.plot(q8_bpp,   q8_psnr,   "-.D", label="SIREN (q8)",   color="C3",    linewidth=1.8, markersize=7)

    ax.set_xscale("log")
    ax.set_xlabel("Bits per pixel (bpp, log scale)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Rate-Distortion: SIREN-INR vs JPEG (single image)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"[done] saved RD curve to {out_path}")
    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jpeg_curve", type=str, default="../results/jpeg/jpeg_curve.txt")
    p.add_argument("--sweep_json", type=str, default="../results/sweep/sweep_results.json")
    p.add_argument("--out", type=str, default="../results/rd_curve.png")
    args = p.parse_args()
    main(args.jpeg_curve, args.sweep_json, args.out)