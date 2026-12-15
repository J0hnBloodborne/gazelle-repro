"""CLI to run architectural audits, static error stratification, and video temporal diagnostics."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from gazelle.checkpoint import load_decoder_weights, resolve_precision
from gazelle.data import GazeFollowTestDataset, SecondaryEvalDataset, collate_batch
from gazelle.diagnostics import (
    audit_residual_norms,
    audit_tiny_head_masks,
    diagnose_static_dataset,
)
from gazelle.model import build_gazelle
from gazelle.temporal import diagnose_and_sweep_video_tracks, extract_video_tracks


def _load_model(backbone: str, ckpt: str, inout: bool, device: torch.device):
    model, transform = build_gazelle(backbone, inout=inout)
    load_decoder_weights(model, ckpt, strict=True)
    model.to(device).eval()
    return model, transform


def run_audit(args, device, amp_dtype):
    """Run tiny-head mask audit across all 4 datasets + residual norm audit across checkpoints."""
    datasets = [
        ("gazefollow", "runs/data/gazefollow/test_preprocessed.json"),
        ("vat", "runs/data/videoattentiontarget/test_preprocessed.json"),
        ("childplay", "runs/data/childplay/test_preprocessed.json"),
        ("gooreal", "runs/data/gooreal/testdense_preprocessed.json"),
    ]
    tiny_heads = {}
    for name, path in datasets:
        if Path(path).exists():
            tiny_heads[name] = audit_tiny_head_masks(path, name)

    ckpts = [
        ("official_vitb", "dinov2_vitb14", False, "runs/ckpts/gazelle_dinov2_vitb14.pt"),
        ("retrained_vitb", "dinov2_vitb14", False, "runs/train/vitb_gazefollow/best.pt"),
        ("official_vitl", "dinov2_vitl14", False, "runs/ckpts/gazelle_dinov2_vitl14.pt"),
        ("retrained_vitl", "dinov2_vitl14", False, "runs/train/vitl_gazefollow/best.pt"),
        ("official_vitb_inout", "dinov2_vitb14", True, "runs/ckpts/gazelle_dinov2_vitb14_inout.pt"),
        ("vitb_vat", "dinov2_vitb14", True, "runs/train/vitb_vat/epoch_02.pt"),
        ("official_vitl_inout", "dinov2_vitl14", True, "runs/ckpts/gazelle_dinov2_vitl14_inout.pt"),
        ("vitl_vat", "dinov2_vitl14", True, "runs/train/vitl_vat/epoch_02.pt"),
        ("vitb_childplay", "dinov2_vitb14", True, "runs/train/vitb_childplay/best.pt"),
        ("vitl_childplay", "dinov2_vitl14", True, "runs/train/vitl_childplay/best.pt"),
    ]
    residual_norms = {}
    for label, backbone, inout, ckpt_path in ckpts:
        if not Path(ckpt_path).exists():
            continue
        model, transform = _load_model(backbone, ckpt_path, inout, device)
        ds = GazeFollowTestDataset("runs/data/gazefollow", transform)
        loader = DataLoader(
            ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate_batch
        )
        residual_norms[label] = audit_residual_norms(
            model, loader, device, amp_dtype=amp_dtype, max_batches=4
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {"tiny_head_masks": tiny_heads, "residual_norms": residual_norms}


def run_static(args, device, amp_dtype):
    model, transform = _load_model(args.backbone, args.ckpt, args.inout, device)
    if args.dataset == "gazefollow":
        ds = GazeFollowTestDataset(args.data_dir, transform)
    elif args.dataset == "gooreal":
        ds = SecondaryEvalDataset(args.data_dir, transform, split=args.split)
    else:
        raise ValueError(f"Unsupported static dataset: {args.dataset}")
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_batch
    )
    return {
        "backbone": args.backbone,
        "ckpt": args.ckpt,
        **diagnose_static_dataset(
            model, loader, args.dataset, device, amp_dtype=amp_dtype, run_flip_tta=not args.no_tta
        ),
    }


def run_video(args, device, amp_dtype):
    model, transform = _load_model(args.backbone, args.ckpt, args.inout, device)
    tracks = extract_video_tracks(
        model,
        args.data_dir,
        args.dataset,
        args.split,
        transform,
        device,
        amp_dtype=amp_dtype,
        batch_size=args.batch_size,
    )
    return {
        "dataset": args.dataset,
        "split": args.split,
        "backbone": args.backbone,
        "ckpt": args.ckpt,
        **diagnose_and_sweep_video_tracks(tracks),
    }


def main():
    parser = argparse.ArgumentParser(description="Run Gaze-LLE empirical diagnostics")
    parser.add_argument("--mode", choices=["audit", "static", "video"], required=True)
    parser.add_argument("--dataset", default="gazefollow")
    parser.add_argument("--split", default="test")
    parser.add_argument("--data-dir", default="runs/data/gazefollow")
    parser.add_argument("--backbone", default="dinov2_vitb14")
    parser.add_argument("--ckpt", default="runs/train/vitb_gazefollow/best.pt")
    parser.add_argument("--inout", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--precision", default="bf16", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, _ = resolve_precision(args.precision, device)

    if args.mode == "audit":
        res = run_audit(args, device, amp_dtype)
    elif args.mode == "static":
        res = run_static(args, device, amp_dtype)
    else:
        res = run_video(args, device, amp_dtype)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved diagnostic results to {out_path}")


if __name__ == "__main__":
    main()
