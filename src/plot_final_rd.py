"""Plot the final RD curve including the prune+quant+huffman pipeline."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import numpy as np
import matplotlib.pyplot as plt


def load_jpeg(path):
    bpps, psnrs = [], []
    with open(path) as f:
        next(f)
        for line in f:
            q, bpp, ps, n = line.strip().split("\t")
            bpps.append(float(bpp))
            psnrs.append(float(ps))
    order = np.argsort(bpps)
    return np.array(bpps)[order], np.array(psnrs)[order]


def pareto(bpps, psnrs):
    order = np.argsort(bpps)
    bpps_s, psnrs_s = bpps[order], psnrs[order]
    keep, best = [], -np.inf
    for i, p in enumerate(psnrs_s):
        if p > best:
            keep.append(i)
            best = p
    return bpps_s[keep], psnrs_s[keep]


def main():
    # JPEG
    jpeg_bpp, jpeg_psnr = load_jpeg("../results/jpeg/jpeg_curve.txt")

    # SIREN fp32 (from earlier sweep)
    sweep = json.load(open("../results/sweep/sweep_results.json"))
    s_fp32_bpp = np.array([s["bpp_fp32"] for s in sweep])
    s_fp32_psnr = np.array([s["psnr_fp32"] for s in sweep])
    s_fp32_bpp, s_fp32_psnr = pareto(s_fp32_bpp, s_fp32_psnr)

    # SIREN q8 (fixed-rate quantization, no entropy)
    s_q8_bpp = np.array([s["bpp_q8"] for s in sweep])
    s_q8_psnr = np.array([s["psnr_q8"] for s in sweep])
    s_q8_bpp, s_q8_psnr = pareto(s_q8_bpp, s_q8_psnr)

    # Final pipeline: prune + q12 + Huffman
    fp = json.load(open("../results/sweep/final_pipeline.json"))
    final_bpp = np.array([s["bpp_huffman"] for s in fp])
    final_psnr = np.array([s["psnr_post"] for s in fp])
    final_bpp_p, final_psnr_p = pareto(final_bpp, final_psnr)

    fig, ax = plt.subplots(figsize=(7.2, 5))
    ax.plot(jpeg_bpp,   jpeg_psnr,   "-o",  label="JPEG",                  color="black", linewidth=2,   markersize=6)
    ax.plot(s_fp32_bpp, s_fp32_psnr, "--s", label="SIREN (fp32)",          color="C0",    linewidth=1.5, markersize=6, alpha=0.7)
    ax.plot(s_q8_bpp,   s_q8_psnr,   ":^",  label="SIREN (q8 fixed-rate)", color="C3",    linewidth=1.5, markersize=6, alpha=0.7)
    ax.plot(final_bpp_p, final_psnr_p, "-D", label="Ours: prune + q12 + Huffman",
            color="C2", linewidth=2.5, markersize=8)

    ax.set_xscale("log")
    ax.set_xlabel("Bits per pixel (bpp, log scale)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Rate-Distortion: Final Pipeline vs Baselines")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", framealpha=0.9)
    fig.tight_layout()
    fig.savefig("../results/fig_rd_final.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[done] ../results/fig_rd_final.png")

    # Also plot a "PSNR vs prune ratio" figure to show the lottery-ticket-like behavior
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for hd in [64, 96, 128, 192]:
        rows = [s for s in fp if s["hidden_dim"] == hd]
        rows.sort(key=lambda r: r["prune_ratio"])
        prs = [r["prune_ratio"] for r in rows]
        psnrs = [r["psnr_post"] for r in rows]
        ax.plot(prs, psnrs, "-o", label=f"hidden={hd}", linewidth=2, markersize=7)
    ax.set_xlabel("Pruning ratio")
    ax.set_ylabel("PSNR after finetuning (dB)")
    ax.set_title("Prune-then-finetune: sparsity rarely hurts")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig("../results/fig_prune_finetune.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[done] ../results/fig_prune_finetune.png")


if __name__ == "__main__":
    main()