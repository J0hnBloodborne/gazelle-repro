# Gaze-LLE reproduction

From-scratch PyTorch reproduction of *Gaze-LLE: Gaze Target Estimation via Large-Scale Learned Encoders* (Ryan et al., CVPR 2025) on GazeFollow.

## Repository layout

| Path | Purpose |
|---|---|
| `gazelle/backbones.py` | Frozen vision encoder wrappers (`DinoV2Backbone`, `TimmViTBackbone`), `BACKBONES` registry, and image transforms |
| `gazelle/model.py` | Gaze-LLE decoder: linear projection, 2D sin/cos positional encoding, head-box prompt, 3-layer Transformer decoder, `64x64` heatmap head |
| `gazelle/data.py` | GazeFollow annotation compiler, Gaussian target maps (`sigma=3`), online augmentations, and PyTorch datasets |
| `gazelle/metrics.py` | GazeFollow ROC AUC, Avg L2, and Min L2 |
| `gazelle/checkpoint.py` | Shared atomic checkpoint save/load, precision/GradScaler helper, RNG seeding, and JSONL logging |
| `gazelle/engine.py` | Training loop, GazeFollow evaluation, multi-person latency audit, and bbox perturbation helpers |
| `gazelle/demo.py` | MTCNN face/head detection and multi-person heatmap/gaze-vector rendering |
| `gazelle/plotting.py` | Training curves, ablation plots, latency scaling, backbone comparison, and markdown summary table |
| `scripts/` | Thin CLI entrypoints (`preprocess`, `bench`, `eval`, `train`, `demo`, `plot`, `kaggle_run`) |
| `tests/` | Unit tests across all library modules and CLI helpers |

All datasets, checkpoints, logs, figures, and outputs live under `runs/` (gitignored).

## Setup

Windows or Linux with an NVIDIA GPU:

```bash
git clone https://github.com/J0hnBloodborne/gazelle-repro.git
cd gazelle-repro
python -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m pytest -v
```

Run every CLI via `python -m scripts.<name>` from the repository root.

## Data and official checkpoints

1. Download `gazefollow_extended.zip` and unpack it into `runs/data/gazefollow`.
2. Compile the JSON annotation splits:

```bash
python -m scripts.preprocess --data-dir runs/data/gazefollow
```

3. Download the official decoder checkpoints for Gate 1 verification into `runs/ckpts/`:
   - `gazelle_dinov2_vitb14.pt`
   - `gazelle_dinov2_vitl14.pt`

Frozen DINOv2 backbones (`dinov2_vits14`, `dinov2_vitb14`, `dinov2_vitl14`) download automatically from PyTorch Hub on first use.

## Verified results (GazeFollow test, 4,782 heads)

All checkpoints were evaluated locally on an idle RTX 3070 (`bf16`, `runs/eval/*.json`). Retrained models were trained from scratch for 15 epochs on Kaggle `T4 x2` (`fp16`, effective batch size 60, Adam `lr=1e-3`, cosine schedule).

### Core reproduction and backbone comparison

| Run | Backbone | AUC | Avg L2 | Min L2 | Trainable params | Train time |
|---|---|---:|---:|---:|---:|---:|
| Published ViT-B/14 | `dinov2_vitb14` | 0.956 | 0.104 | 0.045 | ~2.83M | - |
| `official_vitb` (Gate 1) | `dinov2_vitb14` | 0.9561 | 0.1040 | 0.0454 | 2,826,752 (3.16%) | - |
| `retrained_vitb` (Gate 2) | `dinov2_vitb14` | 0.9535 | 0.1128 | 0.0515 | 2,826,752 (3.16%) | 14.26h |
| Published ViT-L/14 | `dinov2_vitl14` | 0.958 | 0.099 | 0.041 | ~2.89M | - |
| `official_vitl` (Gate 1) | `dinov2_vitl14` | 0.9584 | 0.0987 | 0.0413 | 2,892,288 (0.94%) | - |
| `retrained_vitl` (Scale-up) | `dinov2_vitl14` | 0.9565 | 0.1045 | 0.0456 | 2,892,288 (0.94%) | 30.80h |
| `dinov2_vits14_gazefollow` | `dinov2_vits14` | 0.9492 | 0.1212 | 0.0579 | 2,728,448 (11.01%) | 10.14h |
| `clip_vitb16_gazefollow` | `clip_vitb16` | 0.9325 | 0.1472 | 0.0812 | 2,826,752 (3.19%) | 12.27h |
| `mae_vitb16_gazefollow` | `mae_vitb16` | 0.9314 | 0.1569 | 0.0889 | 2,826,752 (3.19%) | 10.54h |
| `siglip_vitb16_gazefollow` | `siglip_vitb16` | 0.9309 | 0.1485 | 0.0836 | 2,826,752 (3.19%) | 12.85h |

### Decoder depth and head-prompt ablations (`dinov2_vitb14`)

| Run | Config | AUC | Avg L2 | Min L2 | Trainable params |
|---|---|---:|---:|---:|---:|
| `vitb_1layer` | 1 decoder layer | 0.9519 | 0.1160 | 0.0547 | 1,248,768 |
| `vitb_2layer` | 2 decoder layers | 0.9541 | 0.1101 | 0.0501 | 2,037,760 |
| `retrained_vitb` | 3 decoder layers | 0.9535 | 0.1128 | 0.0515 | 2,826,752 |
| `vitb_4layer` | 4 decoder layers | 0.9495 | 0.1235 | 0.0598 | 3,615,744 |
| `vitb_no_prompt` | 3 layers, no head prompt | 0.9342 | 0.1691 | 0.1030 | 2,826,752 |

### Dedicated RTX 3070 benchmarks (idle GPU)

Measured with `python -m scripts.bench`:

| Backbone | Precision | Batch size | Peak alloc (GB) | Peak reserved (GB) | Throughput (img/s) | Est. 15 ep (h) |
|---|---|---:|---:|---:|---:|---:|
| `dinov2_vitb14` | `bf16` | 30 | 1.45 | 1.73 | 93.7 | 5.42 |
| `dinov2_vitb14` | `fp32` | 8 | 0.88 | 1.06 | 36.9 | 13.76 |
| `dinov2_vitl14` | `bf16` | 15 | 1.73 | 1.97 | 35.8 | 14.21 |
| `dinov2_vitl14` | `bf16` | 20 | 1.91 | 2.24 | 36.8 | 13.83 |
| `dinov2_vitl14` | `fp32` | 6 | 1.57 | 1.68 | 15.2 | 33.50 |

## Verification and benchmark

Check GPU VRAM and training throughput:

```bash
python -m scripts.bench --backbone dinov2_vitb14
```

Run Gate 1 evaluation on the official checkpoints:

```bash
python -m scripts.eval --backbone dinov2_vitb14 --ckpt runs/ckpts/gazelle_dinov2_vitb14.pt --latency-audit --out runs/eval/official_vitb.json
python -m scripts.eval --backbone dinov2_vitl14 --ckpt runs/ckpts/gazelle_dinov2_vitl14.pt --latency-audit --out runs/eval/official_vitl.json
```

## Training

Train the `ViT-B/14` decoder from scratch for 15 epochs (effective batch size 60, Adam `lr=1e-3`, cosine schedule):

```bash
python -m scripts.train --exp vitb_gazefollow --backbone dinov2_vitb14 --batch-size 30 --eff-batch-size 60 --precision bf16
```

Stop training at any time with Ctrl+C. `scripts.train` saves `runs/train/<exp>/last.pt` atomically every 10 minutes and after each epoch, and resumes automatically when you run the same command again. The best decoder checkpoint saves to `runs/train/<exp>/best.pt`.

Run the no-head-prompt ablation:

```bash
python -m scripts.train --exp vitb_no_prompt --backbone dinov2_vitb14 --batch-size 30 --eff-batch-size 60 --precision bf16 --no-head-prompt
```

## Kaggle T4 x2 (CLI)

Tesla T4 GPUs do not support native `bf16`. Use `--precision fp16` (enables `GradScaler`) and `--max-minutes 680` to stop and save `last.pt` before Kaggle's 12-hour limit.

In `kernel-metadata.json`, set `"enable_gpu": true`, `"enable_internet": true`, and `"machine_shape": "NvidiaTeslaT4"` (without `machine_shape`, Kaggle defaults to a single P100).

Run two `ViT-B/14` ablations side-by-side on one `T4 x2` session:

```bash
python -m scripts.kaggle_run \
  --data-dir /kaggle/working/data/gazefollow \
  --out-dir /kaggle/working/runs/train \
  --gpu0 "--exp vitb_no_prompt --backbone dinov2_vitb14 --batch-size 30 --eff-batch-size 60 --precision fp16 --num-workers 2 --no-head-prompt --max-minutes 680" \
  --gpu1 "--exp vitb_1layer --backbone dinov2_vitb14 --batch-size 30 --eff-batch-size 60 --precision fp16 --num-workers 2 --num-layers 1 --max-minutes 680"
```

Attach the previous kernel output as an input on chained sessions so `scripts.kaggle_run` restores `last.pt` automatically.

## Diagnostics, figures, and demo

Zero-shot head-prompt drop and bbox perturbation checks:

```bash
python -m scripts.eval --backbone dinov2_vitb14 --ckpt runs/train/vitb_gazefollow/best.pt --no-head-prompt --out runs/eval/vitb_prompt_drop.json
python -m scripts.eval --backbone dinov2_vitb14 --ckpt runs/train/vitb_gazefollow/best.pt --bbox-jitter 0.25 --out runs/eval/vitb_jitter_0.25.json
python -m scripts.eval --backbone dinov2_vitb14 --ckpt runs/train/vitb_gazefollow/best.pt --swap-bboxes --out runs/eval/vitb_swap_boxes.json
```

Generate all report figures and the markdown summary table under `runs/figures/`:

```bash
python -m scripts.plot --train-dir runs/train --eval-dir runs/eval --out-dir runs/figures
```

Run the multi-person custom image demo (auto face detection with MTCNN, or pass `--boxes-json` for back-facing heads):

```bash
python -m scripts.demo --image path/to/photo.jpg --ckpt runs/train/vitb_gazefollow/best.pt --out runs/demo/photo_gaze.png
```
