"""Plot 4 ablation figures: SIREN vs ReLU+PE / quantization cliff / omega_0 / training curve."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import argparse
import matplotlib.pyplot as plt
import numpy as np


def pareto_front(bpps, psnrs):
    order = np.argsort(bpps)
    bpps_s, psnrs_s = bpps[order], psnrs[order]
    keep, best = [], -np.inf
    for i, p in enumerate(psnrs_s):
        if p > best:
            keep.append(i)
            best = p
    return bpps_s[keep], psnrs_s[keep]


def plot_siren_vs_relu(siren_path, relu_path, out_path):
    siren = json.load(open(siren_path))
    relu  = json.load(open(relu_path))

    s_bpp = np.array([s["bpp_fp32"]  for s in siren])
    s_ps  = np.array([s["psnr_fp32"] for s in siren])
    r_bpp = np.array([s["bpp_fp32"]  for s in relu])
    r_ps  = np.array([s["psnr_fp32"] for s in relu])

    s_bpp, s_ps = pareto_front(s_bpp, s_ps)
    r_bpp, r_ps = pareto_front(r_bpp, r_ps)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(s_bpp, s_ps, "-s", label="SIREN",   color="C0", linewidth=2, markersize=7)
    ax.plot(r_bpp, r_ps, "--^", label="ReLU+PE", color="C3", linewidth=2, markersize=7)
    ax.set_xscale("log")
    ax.set_xlabel("Bits per pixel (bpp, log scale)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("SIREN vs ReLU+Positional Encoding")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[done] {out_path}")


def plot_quant_cliff(quant_path, out_path):
    data = json.load(open(quant_path))
    bits  = np.array([d["bits"] for d in data])
    psnrs = np.array([d["psnr"] for d in data])
    bpps  = np.array([d["bpp"]  for d in data])

    order = np.argsort(bits)
    bits_s, psnrs_s, bpps_s = bits[order], psnrs[order], bpps[order]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # left: PSNR vs bits
    ax = axes[0]
    ax.plot(bits_s, psnrs_s, "-o", color="C0", linewidth=2, markersize=7)
    ax.axvline(x=8, linestyle=":", color="grey", alpha=0.7)
    ax.text(8.2, ax.get_ylim()[0] + 1, "8-bit", color="grey")
    ax.set_xlabel("Quantization bits per parameter")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("(a) Quantization cliff: PSNR vs bits")
    ax.grid(True, linestyle="--", alpha=0.4)

    # right: PSNR vs bpp (rate-distortion under quantization)
    ax = axes[1]
    order_bpp = np.argsort(bpps)
    ax.plot(bpps[order_bpp], psnrs[order_bpp], "-D", color="C2", linewidth=2, markersize=7)
    for b, bpp, ps in zip(bits, bpps, psnrs):
        if b in [16, 12, 10, 8, 6, 4]:
            ax.annotate(f"{b}b", (bpp, ps), textcoords="offset points", xytext=(6, -3), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Bits per pixel (bpp, log scale)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("(b) Rate-distortion under weight quantization")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[done] {out_path}")


def plot_omega(omega_path, out_path):
    data = json.load(open(omega_path))
    omegas = np.array([d["omega_0"] for d in data])
    psnrs  = np.array([d["psnr"] for d in data])
    order = np.argsort(omegas)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(omegas[order], psnrs[order], "-o", color="C4", linewidth=2, markersize=7)
    best_idx = int(np.argmax(psnrs))
    ax.axvline(x=omegas[best_idx], linestyle=":", color="grey", alpha=0.7)
    ax.annotate(f"best: ω={omegas[best_idx]:.0f}",
                (omegas[best_idx], psnrs[best_idx]),
                textcoords="offset points", xytext=(10, -12), fontsize=10)
    ax.set_xlabel("ω₀  (SIREN frequency hyperparameter)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Effect of ω₀ on SIREN reconstruction quality")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[done] {out_path}")


def plot_training_curve(curve_path, out_path):
    data = json.load(open(curve_path))
    s_step = [h["step"] for h in data["siren"]]
    s_psnr = [h["psnr"] for h in data["siren"]]
    r_step = [h["step"] for h in data["relu_pe"]]
    r_psnr = [h["psnr"] for h in data["relu_pe"]]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(s_step, s_psnr, "-",  label="SIREN",   color="C0", linewidth=2)
    ax.plot(r_step, r_psnr, "--", label="ReLU+PE", color="C3", linewidth=2)
    ax.set_xlabel("Training iterations")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Training convergence (hidden=128, layers=4)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[done] {out_path}")


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    plot_siren_vs_relu("../results/sweep/sweep_results.json",
                       "../results/sweep/sweep_relu_pe_results.json",
                       os.path.join(out_dir, "fig_siren_vs_relu.png"))
    plot_quant_cliff("../results/sweep/quant_sweep.json",
                     os.path.join(out_dir, "fig_quant_cliff.png"))
    plot_omega("../results/sweep/omega_sweep.json",
               os.path.join(out_dir, "fig_omega.png"))
    plot_training_curve("../results/sweep/training_curve.json",
                        os.path.join(out_dir, "fig_training_curve.png"))
    print("\n[all done]")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, default="../results")
    args = p.parse_args()
    main(args.out_dir)