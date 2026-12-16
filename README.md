# Gaze-LLE reproduction

From-scratch PyTorch reproduction of *Gaze-LLE: Gaze Target Estimation via Large-Scale Learned Encoders* (Ryan et al., CVPR 2025) on GazeFollow, VideoAttentionTarget, ChildPlay, and GOO-Real.

## Repository layout

| Path | Purpose |
|---|---|
| `gazelle/backbones.py` | Frozen vision encoder wrappers (`DinoV2Backbone`, `TimmViTBackbone`), `BACKBONES` registry, and image transforms |
| `gazelle/model.py` | Gaze-LLE decoder: linear projection, 2D sin/cos positional encoding, head-box prompt, optional `inout` token and MLP head, 3-layer Transformer decoder, `64x64` heatmap head |
| `gazelle/data.py` | GazeFollow, VideoAttentionTarget, ChildPlay, and GOO-Real preprocessors, Gaussian target maps (`sigma=3`), online augmentations, and PyTorch datasets |
| `gazelle/metrics.py` | GazeFollow ROC AUC / Avg L2 / Min L2, VideoAttentionTarget AUC / L2, and in/out-of-frame AP |
| `gazelle/checkpoint.py` | Shared atomic checkpoint save/load, precision/GradScaler helper, RNG seeding, and JSONL logging |
| `gazelle/engine.py` | Training loop (with logit-space `inout` BCE and split learning rates), evaluation loops, multi-person latency audit, and bbox perturbation helpers |
| `gazelle/demo.py` | MTCNN face/head detection and multi-person heatmap/gaze-vector rendering |
| `gazelle/diagnostics.py` | Pre-LN residual-norm audit, uncertainty signals, Prompt-Contrastive Decoding (`PCD`), and static diagnostics |
| `gazelle/temporal.py` | IoU track extraction, fast VAT AUC, and Uncertainty-Weighted Temporal Filtering (`UWTF`) |
| `gazelle/web/` | Gaze-LLE Studio v2 FastAPI backend, offline snapshot/replay support, and zero-CDN canvas/SVG frontend |
| `gazelle/plotting.py` | Training curves, ablation plots, latency scaling, backbone comparison, and markdown summary table |
| `report/` | Compiled NeurIPS-style report (`report/main.tex` -> `report/main.pdf`) and vector PDF figure generator (`report/make_figures.py`) |
| `scripts/` | Thin CLI entrypoints (`preprocess`, `bench`, `eval`, `train`, `diagnose`, `demo`, `serve`, `plot`, `kaggle_run`) |
| `tests/` | Unit tests across all library modules, diagnostics, temporal filters, and web endpoints |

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

## Secondary datasets (VideoAttentionTarget, ChildPlay, and GOO-Real)

All secondary evaluations ran locally on an RTX 3070 (`bf16`, `runs/eval_secondary/*.json`).

### VideoAttentionTarget test (13,127 frames, 20,655 in-frame / 31,978 heads)

Fine-tuned models initialized from our retrained GazeFollow checkpoints (`vitb_gazefollow/best.pt`, `vitl_gazefollow/best.pt`) and trained for 8 epochs on VAT (`frame_sample_every=6`, effective batch size 60, `lr=1e-5`, `lr_inout=1e-2`, `inout_loss_lambda=1.0`, constant LR, `bf16`, logit-space `inout` BCE).

| Run | Mode | AUC | L2 | Inout AP | Trainable params |
|---|---|---:|---:|---:|---:|
| Published ViT-B/14 + inout | Paper Table 1 | 0.933 | 0.107 | 0.897 | ~2.86M |
| `official_vitb_inout` | Gate 1 | 0.9325 | 0.1076 | 0.8972 | 2,860,033 (3.20%) |
| `official_vitb` (GazeFollow) | Zero-shot | 0.9322 | 0.1048 | n/a | 2,826,752 (3.16%) |
| `retrained_vitb` (GazeFollow) | Zero-shot | 0.9284 | 0.1113 | n/a | 2,826,752 (3.16%) |
| `vitb_vat` (`epoch_02.pt`) | Fine-tuned | 0.9302 | 0.1116 | 0.8836 | 2,860,033 (3.20%) |
| `vitb_vat` (`best.pt` / epoch 0) | Fine-tuned | 0.9298 | 0.1109 | 0.8805 | 2,860,033 (3.20%) |
| Published ViT-L/14 + inout | Paper Table 1 | 0.937 | 0.103 | 0.903 | ~2.93M |
| `official_vitl_inout` | Gate 1 | 0.9372 | 0.1035 | 0.9011 | 2,925,569 (0.95%) |
| `official_vitl` (GazeFollow) | Zero-shot | 0.9365 | 0.1004 | n/a | 2,892,288 (0.94%) |
| `retrained_vitl` (GazeFollow) | Zero-shot | 0.9362 | 0.1001 | n/a | 2,892,288 (0.94%) |
| `vitl_vat` (`epoch_02.pt`) | Fine-tuned | 0.9376 | 0.1019 | 0.8999 | 2,925,569 (0.95%) |
| `vitl_vat` (`best.pt` / epoch 0) | Fine-tuned | 0.9369 | 0.0999 | 0.8833 | 2,925,569 (0.95%) |

### ChildPlay test (9,934 frames, 21,390 in-frame / 22,649 heads)

Annotations come from Zenodo record `8252535` (`ChildPlay-gaze.tar.gz`), and video clips were reconstructed via `yt-dlp` (`91/95` YouTube videos available: `21/21` test, `6/6` val, `64/68` train; `95,169` train / `10,037` val / `9,934` test preprocessed frames). Fine-tuned models initialized from our retrained GazeFollow checkpoints (`vitb_gazefollow/best.pt`, `vitl_gazefollow/best.pt`) and trained for 3 epochs (`frame_sample_every=3`, effective batch size 60, `lr=1e-4`, `lr_inout=2e-4`, `inout_loss_lambda=0.1`, constant LR, `bf16`, checkpoint selected on `val`).

| Run | Mode | Backbone | AUC | L2 | Inout AP |
|---|---|---|---:|---:|---:|
| Published ViT-B/14 (Table 5) | Zero-shot (GazeFollow) | `dinov2_vitb14` | 0.946 | 0.114 | n/a |
| `official_vitb` | Zero-shot (GazeFollow) | `dinov2_vitb14` | 0.9455 | 0.1150 | n/a |
| `retrained_vitb` | Zero-shot (GazeFollow) | `dinov2_vitb14` | 0.9376 | 0.1202 | n/a |
| Published ViT-L/14 (Table 5) | Zero-shot (GazeFollow) | `dinov2_vitl14` | 0.951 | 0.101 | n/a |
| `official_vitl` | Zero-shot (GazeFollow) | `dinov2_vitl14` | 0.9505 | 0.1020 | n/a |
| `retrained_vitl` | Zero-shot (GazeFollow) | `dinov2_vitl14` | 0.9443 | 0.1105 | n/a |
| `dinov2_vits14_gazefollow` | Zero-shot (GazeFollow) | `dinov2_vits14` | 0.9281 | 0.1370 | n/a |
| `clip_vitb16_gazefollow` | Zero-shot (GazeFollow) | `clip_vitb16` | 0.9235 | 0.1436 | n/a |
| `siglip_vitb16_gazefollow` | Zero-shot (GazeFollow) | `siglip_vitb16` | 0.9170 | 0.1548 | n/a |
| `mae_vitb16_gazefollow` | Zero-shot (GazeFollow) | `mae_vitb16` | 0.9145 | 0.1598 | n/a |
| `official_vitb_inout` | Zero-shot (VAT) | `dinov2_vitb14` | 0.9448 | 0.1172 | 0.9911 |
| `vitb_vat` (`epoch_02.pt`) | Zero-shot (VAT) | `dinov2_vitb14` | 0.9372 | 0.1210 | 0.9934 |
| `official_vitl_inout` | Zero-shot (VAT) | `dinov2_vitl14` | 0.9495 | 0.1040 | 0.9927 |
| `vitl_vat` (`epoch_02.pt`) | Zero-shot (VAT) | `dinov2_vitl14` | 0.9436 | 0.1126 | 0.9953 |
| Published ViT-B/14 (Table 4) | Fine-tuned (3 ep) | `dinov2_vitb14` | 0.949 | 0.106 | 0.994 |
| `vitb_childplay` (`best.pt` / ep 1) | Fine-tuned (3 ep) | `dinov2_vitb14` | 0.9394 | 0.1098 | 0.9913 |
| Published ViT-L/14 (Table 4) | Fine-tuned (3 ep) | `dinov2_vitl14` | 0.951 | 0.101 | 0.994 |
| `vitl_childplay` (`best.pt` / ep 1) | Fine-tuned (3 ep) | `dinov2_vitl14` | 0.9466 | 0.1072 | 0.9943 |

### GOO-Real zero-shot transfer (`testdense`, 2,146 frames)

All checkpoints trained on GazeFollow only and evaluated zero-shot on GOO-Real `testdense` (`markytools/goorealv3` `640x480` coordinate space):

| Run | Backbone | AUC | L2 |
|---|---|---:|---:|
| Published ViT-B/14 (Paper Table 5) | `dinov2_vitb14` | 0.901 | 0.174 |
| Published ViT-L/14 (Paper Table 5) | `dinov2_vitl14` | 0.898 | 0.175 |
| `retrained_vitl` | `dinov2_vitl14` | 0.9055 | 0.1648 |
| `official_vitb` | `dinov2_vitb14` | 0.8970 | 0.1735 |
| `official_vitl` | `dinov2_vitl14` | 0.8970 | 0.1738 |
| `retrained_vitb` | `dinov2_vitb14` | 0.8910 | 0.1851 |
| `dinov2_vits14_gazefollow` | `dinov2_vits14` | 0.8630 | 0.2049 |
| `mae_vitb16_gazefollow` | `mae_vitb16` | 0.8114 | 0.2352 |
| `siglip_vitb16_gazefollow` | `siglip_vitb16` | 0.7958 | 0.2444 |
| `clip_vitb16_gazefollow` | `clip_vitb16` | 0.7897 | 0.2597 |

Out-of-domain transfer on retail shelves widens the gap between DINOv2 ViT-B and language-supervised encoders (CLIP, SigLIP) from ~2.2 AUC points on GazeFollow to 9.5–10.1 AUC points. MAE also transfers better than CLIP and SigLIP on GOO-Real despite trailing slightly on GazeFollow L2.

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

Preprocess, fine-tune, and evaluate on VideoAttentionTarget, ChildPlay, or GOO-Real:

```bash
python -m scripts.preprocess --dataset vat --data-dir runs/data/videoattentiontarget
python -m scripts.train --exp vitb_vat --dataset vat --data-dir runs/data/videoattentiontarget --backbone dinov2_vitb14 --inout --init-ckpt runs/train/vitb_gazefollow/best.pt --epochs 8 --batch-size 15 --eff-batch-size 60 --lr 1e-5 --lr-inout 1e-2 --inout-loss-lambda 1.0 --frame-sample-every 6 --scheduler none --precision bf16 --save-epoch-ckpts
python -m scripts.eval --dataset vat --data-dir runs/data/videoattentiontarget --backbone dinov2_vitb14 --inout --ckpt runs/train/vitb_vat/epoch_02.pt --out runs/eval_secondary/vat_finetuned_vitb.json
python -m scripts.preprocess --dataset childplay --data-dir runs/data/childplay
python -m scripts.train --exp vitb_childplay --dataset childplay --data-dir runs/data/childplay --backbone dinov2_vitb14 --inout --init-ckpt runs/train/vitb_gazefollow/best.pt --epochs 3 --batch-size 15 --eff-batch-size 60 --lr 1e-4 --lr-inout 2e-4 --inout-loss-lambda 0.1 --frame-sample-every 3 --scheduler none --precision bf16 --save-epoch-ckpts
python -m scripts.eval --dataset childplay --split test --data-dir runs/data/childplay --backbone dinov2_vitb14 --inout --ckpt runs/train/vitb_childplay/best.pt --out runs/eval_secondary/childplay_finetuned_vitb.json
python -m scripts.preprocess --dataset gooreal --split testdense --data-dir runs/data/gooreal
python -m scripts.eval --dataset gooreal --split testdense --data-dir runs/data/gooreal --backbone dinov2_vitl14 --ckpt runs/train/vitl_gazefollow/best.pt --out runs/eval_secondary/gooreal_retrained_vitl.json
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

## Further work: diagnostics, PCD, temporal UWTF, and report

Run architectural audits (Pre-LN residual norms and head-box quantization), Prompt-Contrastive Gaze Decoding (`PCD`), and Uncertainty-Weighted Temporal Filtering (`UWTF`):

```bash
python -m scripts.diagnose --mode audit --out runs/diagnostics/audit.json
python -m scripts.diagnose --mode static --dataset gooreal --split testdense --data-dir runs/data/gooreal --backbone dinov2_vitl14 --ckpt runs/train/vitl_gazefollow/best.pt --batch-size 8 --out runs/diagnostics/static_gooreal_vitl.json
python -m scripts.diagnose --mode video --dataset childplay --split test --data-dir runs/data/childplay --backbone dinov2_vitb14 --ckpt runs/train/vitb_childplay/best.pt --inout --out runs/diagnostics/video_childplay_vitb.json
```

Headline zero-retraining gains:
- **Prompt-Contrastive Gaze Decoding (`PCD`, $\gamma=1.50$, +4.4%–8.8% latency):** lifts retrained `ViT-B/14` on GOO-Real from `0.8910 / 0.1850` to `0.9035` AUC / `0.1701` L2 and `ViT-L/14` from `0.9055 / 0.1645` to `0.9134` AUC / `0.1569` L2 (`+3.1` to `+3.9` AUC on non-salient targets), surpassing published Table 5 (`0.901` / `0.898`).
- **Uncertainty-Weighted Temporal Filtering (`UWTF`) + local soft-argmax:** cuts frame-to-frame gaze jitter by `47.5%` on VAT (`0.0193 -> 0.0101`, L2 `0.1114 -> 0.1096`) and `67.2%` on ChildPlay (`0.0260 -> 0.0085`, AUC `0.9394 -> 0.9413`, L2 `0.1096 -> 0.1065`).

Launch the interactive web workbench (`Workbench` Compare/Single with Story Presets and ground-truth L2 deltas, `Video` Raw-vs-UWTF tracking, `Webcam` with online Causal UWTF, and 5 pure-SVG `Results` sub-tabs) at `http://127.0.0.1:8000`:

```bash
python -m scripts.serve --port 8000                # live GPU workbench
python -m scripts.serve --api-token auto --port 8000  # public API + browser login (pair with: tailscale funnel --bg 8000)
python -m scripts.serve --no-gpu --port 8000       # offline laptop mode (saved replays + SVG results)
python -m scripts.serve --export-data              # refresh gazelle/web/static/results_snapshot.json
python -m scripts.serve --record-replays           # re-record offline Compare + Video replays on GPU
```

Regenerate vector PDF figures and compile the NeurIPS-style report (`report/main.pdf`):

```bash
python report/make_figures.py
cd report && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
