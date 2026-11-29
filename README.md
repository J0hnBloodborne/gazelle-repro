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

## Gate 1 and Gate 2 verified results (GazeFollow test, 4,782 heads)

Official `fkryan/gazelle` decoder checkpoints (Gate 1) and our from-scratch 15-epoch `ViT-B/14` retrain (Gate 2, `vitb_gazefollow`, trained in `14.26h` on Kaggle T4 `fp16` with `bs=30`, `eff_bs=60`, Adam `lr=1e-3`, cosine schedule), evaluated in `bf16` on an idle RTX 3070:

| Model | Source | AUC | Avg L2 | Min L2 | Trainable params | Train time |
|---|---|---:|---:|---:|---:|---:|
| `dinov2_vitb14` | Published | 0.956 | 0.104 | 0.045 | ~2.83M | - |
| `dinov2_vitb14` | Official ckpt (Gate 1) | 0.9561 | 0.1040 | 0.0454 | 2,826,752 (3.16%) | - |
| `dinov2_vitb14` | Retrained from scratch (Gate 2) | 0.9535 | 0.1128 | 0.0515 | 2,826,752 (3.16%) | 14.26h (T4 `fp16`) |
| `dinov2_vitl14` | Published | 0.958 | 0.099 | 0.041 | ~2.89M | - |
| `dinov2_vitl14` | Official ckpt (Gate 1) | 0.9584 | 0.0987 | 0.0413 | 2,892,288 (0.94%) | - |

### Dedicated RTX 3070 benchmark (`dinov2_vitb14`, idle GPU)

Measured with `python -m scripts.bench --backbone dinov2_vitb14` (`89,407,232` total params, `2,826,752` trainable):

| Precision | Batch size | Peak alloc (GB) | Peak reserved (GB) | Throughput (img/s) | Est. min/epoch | Est. 15 ep (h) |
|---|---:|---:|---:|---:|---:|---:|
| `bf16` | 8 | 0.66 | 0.80 | 85.6 | 23.7 | 5.94 |
| `bf16` | 12 | 0.81 | 0.96 | 91.7 | 22.2 | 5.55 |
| `bf16` | 15 | 0.92 | 1.10 | 93.4 | 21.8 | 5.44 |
| `bf16` | 20 | 1.09 | 1.34 | 92.3 | 22.0 | 5.51 |
| `bf16` | 30 | 1.45 | 1.73 | 93.7 | 21.7 | 5.42 |
| `fp32` | 8 | 0.88 | 1.06 | 36.9 | 55.0 | 13.76 |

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
