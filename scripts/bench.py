"""Measure GPU VRAM and training throughput for Gaze-LLE across batch sizes."""

import argparse
import time

import torch
from torch import nn

from gazelle.checkpoint import resolve_precision
from gazelle.engine import param_counts
from gazelle.model import build_gazelle


def benchmark_config(model, batch_size, amp_dtype, use_scaler, steps=12, warmup=3):
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    loss_fn = nn.BCELoss()

    images = torch.randn(batch_size, 3, 448, 448, device=device)
    bboxes = [[(0.2, 0.2, 0.4, 0.4)] for _ in range(batch_size)]
    targets = torch.rand(batch_size, 64, 64, device=device)

    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    def run_step():
        optimizer.zero_grad(set_to_none=True)
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                preds = torch.stack(model(images, bboxes)).squeeze(1)
        else:
            preds = torch.stack(model(images, bboxes)).squeeze(1)
        loss = loss_fn(preds.float().clamp(1e-7, 1.0 - 1e-7), targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    for _ in range(warmup):
        run_step()
    torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(steps):
        run_step()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    peak_res_gb = torch.cuda.max_memory_reserved(device) / (1024**3)
    img_per_sec = (batch_size * steps) / elapsed
    min_per_epoch = (122_000 / img_per_sec) / 60.0
    hours_15ep = (min_per_epoch * 15) / 60.0
    label = "bf16" if amp_dtype == torch.bfloat16 else ("fp16" if amp_dtype == torch.float16 else "fp32")
    return {
        "batch_size": batch_size,
        "precision": label,
        "peak_alloc_gb": peak_alloc_gb,
        "peak_res_gb": peak_res_gb,
        "img_per_sec": img_per_sec,
        "min_per_epoch": min_per_epoch,
        "hours_15ep": hours_15ep,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="dinov2_vitb14")
    ap.add_argument("--precision", choices=["bf16", "fp16"], default="bf16")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 12, 15, 20, 30])
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for bench.py")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)
    model, _ = build_gazelle(args.backbone)
    model.to(device)
    counts = param_counts(model)
    print(
        f"Backbone: {args.backbone} | Total params: {counts['total_params']:,} | "
        f"Trainable: {counts['trainable_params']:,}\n",
        flush=True,
    )

    amp_dtype, use_scaler = resolve_precision(args.precision, device)
    configs = [(bs, amp_dtype, use_scaler) for bs in args.batch_sizes] + [
        (args.batch_sizes[0], None, False)
    ]
    print(f"{'prec':<6} {'bs':>4} {'alloc_gb':>8} {'res_gb':>8} {'img/s':>8} {'min/ep':>8} {'15ep_h':>8}", flush=True)
    print("-" * 58, flush=True)
    for bs, dtype, scaler_on in configs:
        r = benchmark_config(model, bs, dtype, scaler_on)
        flag = "  <-- NEAR 8GB LIMIT" if r["peak_res_gb"] > 6.0 else ""
        print(
            f"{r['precision']:<6} {r['batch_size']:>4d} {r['peak_alloc_gb']:>8.2f} "
            f"{r['peak_res_gb']:>8.2f} {r['img_per_sec']:>8.1f} "
            f"{r['min_per_epoch']:>8.1f} {r['hours_15ep']:>8.2f}{flag}",
            flush=True,
        )


if __name__ == "__main__":
    main()
