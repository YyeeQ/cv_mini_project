"""Generate a method flowchart figure for the report."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


def draw_box(ax, xy, w, h, text, fc="#E8F0FE", ec="#1A73E8", fontsize=10):
    box = FancyBboxPatch(xy, w, h,
                         boxstyle="round,pad=0.02,rounding_size=0.05",
                         linewidth=1.5, edgecolor=ec, facecolor=fc)
    ax.add_patch(box)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text,
            ha="center", va="center", fontsize=fontsize, wrap=True)


def draw_arrow(ax, p1, p2, label=None, label_offset=(0, 0.06)):
    arrow = FancyArrowPatch(p1, p2, arrowstyle="->", mutation_scale=18,
                            linewidth=1.5, color="#444")
    ax.add_patch(arrow)
    if label is not None:
        mx = (p1[0] + p2[0]) / 2 + label_offset[0]
        my = (p1[1] + p2[1]) / 2 + label_offset[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=9, style="italic", color="#444")


def main():
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4)
    ax.axis("off")

    # Row 1: training pipeline
    draw_box(ax, (0.2, 2.4), 1.5, 0.9,  "Input image\nI ∈ ℝ^(H×W×3)", fc="#FCE8E6", ec="#D93025")
    draw_box(ax, (2.1, 2.4), 1.6, 0.9,  "Coordinate grid\n(x, y) ∈ [-1, 1]²", fc="#FEF7E0", ec="#F9AB00")
    draw_box(ax, (4.1, 2.4), 1.7, 0.9,  "SIREN\nf_θ: ℝ² → ℝ³", fc="#E8F0FE", ec="#1A73E8")
    draw_box(ax, (6.2, 2.4), 1.6, 0.9,  "Predicted\nRGB", fc="#E6F4EA", ec="#188038")
    draw_box(ax, (8.2, 2.4), 1.6, 0.9,  "MSE loss\n‖f_θ(x,y) − I(x,y)‖²", fc="#F3E8FD", ec="#A142F4")

    draw_arrow(ax, (1.7, 2.85), (2.1, 2.85), "build")
    draw_arrow(ax, (3.7, 2.85), (4.1, 2.85), "feed")
    draw_arrow(ax, (5.8, 2.85), (6.2, 2.85))
    draw_arrow(ax, (7.8, 2.85), (8.2, 2.85), "compare")

    # arrow back: gradients
    arrow = FancyArrowPatch((9.0, 2.4), (4.95, 2.4),
                            connectionstyle="arc3,rad=-0.35",
                            arrowstyle="->", mutation_scale=18, linewidth=1.5,
                            color="#A142F4", linestyle="--")
    ax.add_patch(arrow)
    ax.text(7.0, 1.85, "back-prop ∇θ", ha="center", fontsize=9, style="italic", color="#A142F4")

    # Row 2: post-training compression
    draw_box(ax, (4.1, 0.4), 1.7, 0.9,  "Quantize θ\n(8 / 12 / 16-bit)", fc="#E8F0FE", ec="#1A73E8")
    draw_box(ax, (6.2, 0.4), 1.6, 0.9,  "Stored\nweights θ̂", fc="#E6F4EA", ec="#188038")
    draw_box(ax, (8.2, 0.4), 1.6, 0.9,  "Decode:\nf_θ̂(x,y) for all pixels", fc="#FEF7E0", ec="#F9AB00")

    draw_arrow(ax, (4.95, 2.4), (4.95, 1.3), label="θ*", label_offset=(0.18, 0))
    draw_arrow(ax, (5.8, 0.85), (6.2, 0.85))
    draw_arrow(ax, (7.8, 0.85), (8.2, 0.85))

    # phase labels
    ax.text(0.2, 3.55, "(1) Training (overfit one image)", fontsize=11, weight="bold")
    ax.text(0.2, 1.55, "(2) Post-training compression & decoding", fontsize=11, weight="bold")

    fig.tight_layout()
    out = "../results/fig_method.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[done] {out}")


if __name__ == "__main__":
    main()