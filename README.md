# Gaze-LLE reproduction

From-scratch PyTorch reproduction of *Gaze-LLE: Gaze Target Estimation via Large-Scale Learned Encoders* (Ryan et al., CVPR 2025) on GazeFollow.

| File | Purpose |
|---|---|
| `model.py` | Frozen DINOv2 wrapper, linear projection, 2D sin/cos positional encoding, head-box prompt, 3-layer Transformer decoder, `64x64` heatmap head |
| `data.py` | GazeFollow annotation compiler, Gaussian target maps (`sigma=3`), online augmentations, and PyTorch datasets |
| `metrics.py` | GazeFollow ROC AUC, Avg L2, and Min L2 |
| `bench.py` | Measure GPU VRAM and training throughput across batch sizes and precisions |
| `eval.py` | Evaluate checkpoints on GazeFollow, audit parameter counts, multi-person latency scaling, prompt drop, and bbox perturbation |
| `train.py` | Resumable `bf16`/`fp16` AMP training with gradient accumulation, atomic checkpoints, `--max-minutes`, and JSONL logs |
| `kaggle_run.py` | Parallel dual-T4 launcher for Kaggle (`CUDA_VISIBLE_DEVICES=0` and `1`), cache warmup, and checkpoint restore |
| `demo.py` | Multi-person gaze heatmap and vector visualization on custom images |
| `tests/` | Unit tests for metrics, data pipeline, model architecture, official checkpoint compatibility, evaluation, training resume, and demo rendering |

All datasets, checkpoints, logs, and outputs live under `runs/` (gitignored).

## Setup

Windows or Linux with an NVIDIA GPU:

```bash
git clone https://github.com/J0hnBloodborne/gazelle-repro.git
cd gazelle-repro
python -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m pytest -v tests
```

## Data and official checkpoints

1. Download `gazefollow_extended.zip` and unpack it into `runs/data/gazefollow`.
2. Compile the JSON annotation splits:

```bash
python data.py --data-dir runs/data/gazefollow
```

3. Download the official decoder checkpoints for Gate 1 verification into `runs/ckpts/`:
   - `gazelle_dinov2_vitb14.pt`
   - `gazelle_dinov2_vitl14.pt`

The frozen DINOv2 backbones (`dinov2_vitb14`, `dinov2_vitl14`) download automatically from PyTorch Hub on first use.

## Gate 1 verified results (GazeFollow test, 4,782 heads)

Official `fkryan/gazelle` decoder checkpoints loaded into our from-scratch `model.py` (`bf16`):

| Model | Source | AUC | Avg L2 | Min L2 | Trainable params |
|---|---|---:|---:|---:|---:|
| `dinov2_vitb14` | Published | 0.956 | 0.104 | 0.045 | ~2.83M |
| `dinov2_vitb14` | Ours (Gate 1) | 0.9561 | 0.1040 | 0.0454 | 2,826,752 (3.16%) |
| `dinov2_vitl14` | Published | 0.958 | 0.099 | 0.041 | ~2.89M |
| `dinov2_vitl14` | Ours (Gate 1) | 0.9584 | 0.0987 | 0.0413 | 2,892,288 (0.94%) |

## Verification and benchmark

Check RTX 3070 VRAM and throughput:

```bash
python bench.py --backbone dinov2_vitb14
```

Run Gate 1 evaluation on the official checkpoints:

```bash
python eval.py --backbone dinov2_vitb14 --ckpt runs/ckpts/gazelle_dinov2_vitb14.pt --latency-audit --out runs/eval/official_vitb.json
python eval.py --backbone dinov2_vitl14 --ckpt runs/ckpts/gazelle_dinov2_vitl14.pt --latency-audit --out runs/eval/official_vitl.json
```

## Training

Train the `ViT-B/14` decoder from scratch for 15 epochs (effective batch size 60, Adam `lr=1e-3`, cosine schedule):

```bash
python train.py --exp vitb_gazefollow --backbone dinov2_vitb14 --batch-size 30 --eff-batch-size 60 --precision bf16
```

Stop training at any time with Ctrl+C. `train.py` saves `runs/train/<exp>/last.pt` atomically every 10 minutes and after each epoch, and resumes automatically when you run the same command again. The best decoder checkpoint saves to `runs/train/<exp>/best.pt`.

Run the no-head-prompt ablation:

```bash
python train.py --exp vitb_no_prompt --backbone dinov2_vitb14 --batch-size 30 --eff-batch-size 60 --precision bf16 --no-head-prompt
```

## Kaggle T4 x2 (CLI)

Tesla T4 GPUs do not support native `bf16`. Use `--precision fp16` (enables `GradScaler`) and `--max-minutes 680` to stop and save `last.pt` before Kaggle's 12-hour limit.

In `kernel-metadata.json`, set `"enable_gpu": true`, `"enable_internet": true`, and `"machine_shape": "NvidiaTeslaT4"` (without `machine_shape`, Kaggle defaults to a single P100).

Run two `ViT-B/14` ablations side-by-side on one `T4 x2` session:

```bash
python kaggle_run.py \
  --data-dir /kaggle/working/data/gazefollow \
  --out-dir /kaggle/working/runs/train \
  --gpu0 "--exp vitb_no_prompt --backbone dinov2_vitb14 --batch-size 30 --eff-batch-size 60 --precision fp16 --num-workers 2 --no-head-prompt --max-minutes 680" \
  --gpu1 "--exp vitb_1layer --backbone dinov2_vitb14 --batch-size 30 --eff-batch-size 60 --precision fp16 --num-workers 2 --num-layers 1 --max-minutes 680"
```

Attach the previous kernel output as an input on chained sessions so `kaggle_run.py` restores `last.pt` automatically.

## Diagnostics and demo

Zero-shot head-prompt drop and bbox perturbation checks:

```bash
python eval.py --backbone dinov2_vitb14 --ckpt runs/train/vitb_gazefollow/best.pt --no-head-prompt --out runs/eval/vitb_prompt_drop.json
python eval.py --backbone dinov2_vitb14 --ckpt runs/train/vitb_gazefollow/best.pt --bbox-jitter 0.25 --out runs/eval/vitb_jitter_0.25.json
python eval.py --backbone dinov2_vitb14 --ckpt runs/train/vitb_gazefollow/best.pt --swap-bboxes --out runs/eval/vitb_swap_boxes.json
```

Run the multi-person custom image demo (auto face detection with MTCNN, or pass `--boxes-json` for back-facing heads):

```bash
python demo.py --image path/to/photo.jpg --ckpt runs/train/vitb_gazefollow/best.pt --out runs/demo/photo_gaze.png
```
