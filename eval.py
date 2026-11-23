"""Evaluate Gaze-LLE checkpoints on GazeFollow plus efficiency and robustness checks."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import GazeFollowTestDataset, collate_batch
from metrics import gazefollow_auc, gazefollow_l2
from model import build_gazelle


def param_counts(model):
    """Return total, frozen backbone, and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    backbone = sum(p.numel() for p in model.backbone.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "backbone_params": backbone,
        "trainable_params": trainable,
        "trainable_pct": round(100.0 * trainable / total, 2),
    }


def _perturb_bboxes(bboxes, jitter, swap, rng):
    if swap:
        flat = [b for img_boxes in bboxes for b in img_boxes]
        if len(flat) > 1:
            shifted = flat[1:] + flat[:1]
            out = []
            idx = 0
            for img_boxes in bboxes:
                n = len(img_boxes)
                out.append(shifted[idx : idx + n])
                idx += n
            bboxes = out
    if jitter <= 0.0:
        return bboxes

    out = []
    for img_boxes in bboxes:
        new_boxes = []
        for b in img_boxes:
            if b is None:
                new_boxes.append(None)
                continue
            x0, y0, x1, y1 = b
            bw, bh = x1 - x0, y1 - y0
            dx0, dx1 = rng.uniform(-jitter, jitter, size=2) * bw
            dy0, dy1 = rng.uniform(-jitter, jitter, size=2) * bh
            nx0 = float(np.clip(x0 + dx0, 0.0, 1.0))
            ny0 = float(np.clip(y0 + dy0, 0.0, 1.0))
            nx1 = float(np.clip(x1 + dx1, 0.0, 1.0))
            ny1 = float(np.clip(y1 + dy1, 0.0, 1.0))
            if nx0 > nx1:
                nx0, nx1 = nx1, nx0
            if ny0 > ny1:
                ny0, ny1 = ny1, ny0
            new_boxes.append((nx0, ny0, nx1, ny1))
        out.append(new_boxes)
    return out


@torch.no_grad()
def evaluate_gazefollow(
    model,
    loader,
    device,
    amp_dtype=None,
    disable_head_prompt=False,
    bbox_jitter=0.0,
    swap_bboxes=False,
    seed=0,
    show_progress=True,
):
    """Evaluate a GazeLLE model on a GazeFollowTestDataset DataLoader."""
    model.eval()
    rng = np.random.default_rng(seed)
    aucs, avg_l2s, min_l2s = [], [], []
    num_images = 0

    t0 = time.perf_counter()
    iterator = tqdm(loader, desc="Eval GazeFollow", leave=False) if show_progress else loader
    for images, bboxes, gazex, gazey, heights, widths in iterator:
        num_images += images.shape[0]
        eval_bboxes = _perturb_bboxes(bboxes, bbox_jitter, swap_bboxes, rng)
        images_dev = images.to(device, non_blocking=True)
        if amp_dtype is not None and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                preds = model(images_dev, eval_bboxes, disable_head_prompt=disable_head_prompt)
        else:
            preds = model(images_dev, eval_bboxes, disable_head_prompt=disable_head_prompt)

        for i in range(images.shape[0]):
            for j in range(len(eval_bboxes[i])):
                hm = preds[i][j].float().cpu()
                aucs.append(gazefollow_auc(hm, gazex[i][j], gazey[i][j], heights[i], widths[i]))
                avg_l2, min_l2 = gazefollow_l2(hm, gazex[i][j], gazey[i][j])
                avg_l2s.append(avg_l2)
                min_l2s.append(min_l2)

    elapsed = time.perf_counter() - t0
    return {
        "auc": float(np.mean(aucs)),
        "avg_l2": float(np.mean(avg_l2s)),
        "min_l2": float(np.mean(min_l2s)),
        "num_heads": len(aucs),
        "num_images": num_images,
        "eval_sec": round(elapsed, 2),
    }


@torch.no_grad()
def measure_multiperson_latency(model, device, amp_dtype=None, counts=(1, 2, 4, 8, 16), repeats=25):
    """Measure amortized single-image inference latency as the number of people increases."""
    model.eval()
    img = torch.randn(1, 3, 448, 448, device=device)
    results = []
    for n in counts:
        boxes = [[(0.1, 0.1, 0.3, 0.3)] * n]
        for _ in range(5):
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    model(img, boxes)
            else:
                model(img, boxes)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(repeats):
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    model(img, boxes)
            else:
                model(img, boxes)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        total_ms = 1000.0 * (time.perf_counter() - t0) / repeats
        results.append(
            {
                "num_people": n,
                "total_ms": round(total_ms, 2),
                "ms_per_person": round(total_ms / n, 2),
            }
        )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="dinov2_vitb14")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("runs/data/gazefollow"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--no-head-prompt", action="store_true")
    ap.add_argument("--bbox-jitter", type=float, default=0.0)
    ap.add_argument("--swap-bboxes", action="store_true")
    ap.add_argument("--latency-audit", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}
    amp_dtype = amp_map[args.precision] if device.type == "cuda" else None
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    model, transform = build_gazelle(args.backbone, num_layers=args.num_layers)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if "decoder" in state and isinstance(state["decoder"], dict):
        state = state["decoder"]
    model.load_decoder_state_dict(state, strict=True)
    model.to(device)

    dataset = GazeFollowTestDataset(args.data_dir, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_batch,
    )

    metrics = evaluate_gazefollow(
        model,
        loader,
        device=device,
        amp_dtype=amp_dtype,
        disable_head_prompt=args.no_head_prompt,
        bbox_jitter=args.bbox_jitter,
        swap_bboxes=args.swap_bboxes,
        seed=args.seed,
    )
    report = {
        "backbone": args.backbone,
        "ckpt": str(args.ckpt),
        "precision": args.precision,
        "no_head_prompt": args.no_head_prompt,
        "bbox_jitter": args.bbox_jitter,
        "swap_bboxes": args.swap_bboxes,
        **param_counts(model),
        **metrics,
    }
    if args.latency_audit:
        report["multiperson_latency"] = measure_multiperson_latency(model, device, amp_dtype)

    print(
        f"AUC: {report['auc']:.4f} | Avg L2: {report['avg_l2']:.4f} | "
        f"Min L2: {report['min_l2']:.4f} | Heads: {report['num_heads']} | "
        f"Time: {report['eval_sec']:.1f}s | Trainable: {report['trainable_params']:,} "
        f"({report['trainable_pct']}%)"
    )
    if args.latency_audit:
        for row in report["multiperson_latency"]:
            print(
                f"  N={row['num_people']:>2d} people: {row['total_ms']:6.2f} ms total "
                f"({row['ms_per_person']:5.2f} ms/person)"
            )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
