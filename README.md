# Single-Image Compression with SIREN

**Author:** Yiqing Wang (u8210217) <br>
**Course:** COMP/ENGN 4528/6528 Computer Vision, Semester 1, 2026 <br>
**Report title:** *Implicit Neural Representations Are Not Yet Competitive with JPEG: A Single-Image Compression Study*

This repository contains the code and intermediate results for the mini-project. The pipeline trains a SIREN to overfit a single image, then prunes, finetunes, quantises, and Huffman-codes the weights, comparing the rate–distortion against JPEG.

## Environment

Tested with Python 3.10 and PyTorch 2.x with CUDA on an RTX 4060. Required packages:

```
torch  torchvision  numpy  pillow  matplotlib  pytorch-msssim
```

## Layout

```
cv_mini_project/
├── data/jcsmr.jpg        # the only input image
├── src/                  # all code (run scripts from here)
├── results/              # figures and JSON sweep outputs
└── README.md
```

## Reproducing the report

All scripts are launched from `src/` and read `../data/jcsmr.jpg`. End-to-end runtime on an RTX 4060 is roughly 45 minutes.

```
cd src

# Baselines and sweeps
python jpeg_baseline.py                              # JPEG RD curve
python sweep_siren.py        --iters 3000            # SIREN size sweep
python sweep_relu_pe.py      --iters 3000            # ReLU+PE size sweep
python sweep_quant.py        --iters 5000            # quantisation cliff
python sweep_omega.py        --iters 3000            # SIREN omega_0 sweep
python training_curve.py     --iters 8000            # convergence curves

# Full proposed pipeline
python final_pipeline.py     --iters 5000 --finetune_iters 2000

# Figures used in the report
python plot_final_rd.py
python plot_ablations.py
python plot_method_diagram.py
python plot_visual_compare.py
```

A pre-computed `results/` is included, so the figures and JSON files can be inspected without re-running anything.

## Source files

| File | Purpose |
|------|---------|
| `model.py` | SIREN and ReLU+PE coordinate MLP |
| `utils.py` | image loading, coordinate grid, PSNR |
| `bpp_utils.py` | symmetric uniform quantisation and bpp accounting |
| `pruning.py` | global magnitude pruning + mask-preserving finetuning |
| `entropy.py` | Huffman coding and Shannon entropy of quantised weights |
| `train.py` | trains a single INR (used for smoke testing) |

The `sweep_*.py`, `final_pipeline.py`, and `plot_*.py` scripts orchestrate the experiments and figures listed above. Bitrate is computed as `(bits to store theta) / (H * W)`; JPEG bpp uses the actual file size in bits (including headers) divided by the same denominator.