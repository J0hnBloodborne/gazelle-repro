"""Evaluate a Gaze-LLE checkpoint on GazeFollow, VAT, ChildPlay, or GOO-Real."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from gazelle.checkpoint import load_decoder_weights, resolve_precision
from gazelle.data import GazeFollowTestDataset, SecondaryEvalDataset, collate_batch
from gazelle.engine import (
    evaluate_gazefollow,
    evaluate_secondary,
    measure_multiperson_latency,
    param_counts,
)
from gazelle.model import build_gazelle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        choices=["gazefollow", "vat", "childplay", "gooreal"],
        default="gazefollow",
    )
    ap.add_argument("--backbone", default="dinov2_vitb14")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("runs/data/gazefollow"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--frame-sample-every", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--inout", action="store_true")
    ap.add_argument("--no-head-prompt", action="store_true")
    ap.add_argument("--bbox-jitter", type=float, default=0.0)
    ap.add_argument("--swap-bboxes", action="store_true")
    ap.add_argument("--latency-audit", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, _ = resolve_precision(args.precision, device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    model, transform = build_gazelle(args.backbone, num_layers=args.num_layers, inout=args.inout)
    load_decoder_weights(model, args.ckpt, strict=True)
    model.to(device)

    if args.dataset == "gazefollow":
        dataset = GazeFollowTestDataset(args.data_dir, transform)
    else:
        dataset = SecondaryEvalDataset(
            args.data_dir,
            transform,
            split=args.split,
            sample_rate=args.frame_sample_every,
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_batch,
    )

    if args.dataset == "gazefollow":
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
    else:
        metrics = evaluate_secondary(model, loader, device=device, amp_dtype=amp_dtype)

    report = {
        "dataset": args.dataset,
        "backbone": args.backbone,
        "ckpt": str(args.ckpt),
        "precision": args.precision,
        "inout": args.inout,
        "no_head_prompt": args.no_head_prompt,
        "bbox_jitter": args.bbox_jitter,
        "swap_bboxes": args.swap_bboxes,
        **param_counts(model),
        **metrics,
    }
    if args.latency_audit:
        report["multiperson_latency"] = measure_multiperson_latency(model, device, amp_dtype)

    if args.dataset == "gazefollow":
        print(
            f"AUC: {report['auc']:.4f} | Avg L2: {report['avg_l2']:.4f} | "
            f"Min L2: {report['min_l2']:.4f} | Heads: {report['num_heads']} | "
            f"Time: {report['eval_sec']:.1f}s | Trainable: {report['trainable_params']:,} "
            f"({report['trainable_pct']}%)"
        )
    else:
        ap_str = f"{report['inout_ap']:.4f}" if report.get("inout_ap") is not None else "n/a"
        print(
            f"[{args.dataset}] AUC: {report['auc']:.4f} | L2: {report['l2']:.4f} | "
            f"Inout AP: {ap_str} | In-frame: {report['num_in_frame']}/{report['num_heads']} | "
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
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
