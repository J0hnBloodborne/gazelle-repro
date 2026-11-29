"""Resumable Gaze-LLE decoder training CLI on GazeFollow, VAT, and ChildPlay."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from gazelle.checkpoint import (
    append_jsonl,
    atomic_save,
    load_decoder_weights,
    load_resume_checkpoint,
    resolve_precision,
    set_seed,
)
from gazelle.data import (
    GazeFollowTestDataset,
    GazeFollowTrainDataset,
    GazeTrainDataset,
    SecondaryEvalDataset,
    collate_batch,
)
from gazelle.engine import (
    build_optimizer_param_groups,
    evaluate_gazefollow,
    evaluate_secondary,
    param_counts,
    train_one_epoch,
)
from gazelle.model import build_gazelle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="vitb_gazefollow")
    ap.add_argument("--dataset", choices=["gazefollow", "vat", "childplay"], default="gazefollow")
    ap.add_argument("--backbone", default="dinov2_vitb14")
    ap.add_argument("--data-dir", type=Path, default=Path("runs/data/gazefollow"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/train"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=30)
    ap.add_argument("--eff-batch-size", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-inout", type=float, default=None)
    ap.add_argument("--inout-loss-lambda", type=float, default=1.0)
    ap.add_argument("--inout", action="store_true")
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--frame-sample-every", type=int, default=0)
    ap.add_argument("--scheduler", choices=["cosine", "none"], default="cosine")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--no-head-prompt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every-sec", type=int, default=600)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--save-epoch-ckpts", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, use_scaler = resolve_precision(args.precision, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    grad_accum = max(1, round(args.eff_batch_size / args.batch_size))
    exp_dir = args.out_dir / args.exp
    exp_dir.mkdir(parents=True, exist_ok=True)
    log_path = exp_dir / "log.jsonl"
    last_ckpt = exp_dir / "last.pt"
    best_ckpt = exp_dir / "best.pt"

    use_inout = args.inout or args.dataset in ("vat", "childplay")
    sample_rate = (
        args.frame_sample_every
        if args.frame_sample_every > 0
        else (6 if args.dataset == "vat" else 1)
    )

    model, transform = build_gazelle(
        args.backbone,
        num_layers=args.num_layers,
        use_head_prompt=not args.no_head_prompt,
        inout=use_inout,
    )
    if args.init_ckpt is not None and not last_ckpt.exists():
        load_decoder_weights(model, args.init_ckpt, strict=False)
        print(f"Initialized decoder from {args.init_ckpt} (strict=False)")
    model.to(device)
    counts = param_counts(model)
    print(
        f"Exp: {args.exp} | Dataset: {args.dataset} | Backbone: {args.backbone} "
        f"| inout={use_inout} | Trainable: {counts['trainable_params']:,} "
        f"| micro_bs={args.batch_size} x accum={grad_accum} (eff={args.batch_size * grad_accum}) "
        f"| precision={args.precision}"
    )

    if args.dataset == "gazefollow":
        train_ds = GazeFollowTrainDataset(
            args.data_dir, transform, in_frame_only=not use_inout, augment=True
        )
    else:
        train_ds = GazeTrainDataset(
            args.data_dir,
            transform,
            split="train",
            sample_rate=sample_rate,
            in_frame_only=False,
            augment=True,
        )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        collate_fn=collate_batch,
    )
    eval_loader = None
    if not args.skip_eval:
        if args.dataset == "gazefollow":
            eval_ds = GazeFollowTestDataset(args.data_dir, transform)
        else:
            eval_split = (
                "val"
                if args.dataset == "childplay"
                and (args.data_dir / "val_preprocessed.json").exists()
                else "test"
            )
            eval_ds = SecondaryEvalDataset(
                args.data_dir, transform, split=eval_split, sample_rate=sample_rate
            )
        eval_loader = DataLoader(
            eval_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=min(args.num_workers, 2),
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_batch,
        )

    param_groups = build_optimizer_param_groups(model, lr=args.lr, lr_inout=args.lr_inout)
    optimizer = torch.optim.Adam(param_groups)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-7)
        if args.scheduler == "cosine"
        else None
    )

    start_epoch = 0
    global_step = 0
    best_min_l2 = 1.0
    elapsed_prev = 0.0
    if last_ckpt.exists():
        meta = load_resume_checkpoint(last_ckpt, model, optimizer, scheduler, device, scaler=scaler)
        start_epoch = meta["start_epoch"]
        global_step = meta["global_step"]
        best_min_l2 = meta["best_min_l2"]
        elapsed_prev = meta["elapsed_sec"]
        print(f"Resumed from {last_ckpt}: start_epoch={start_epoch}, best_min_l2={best_min_l2:.4f}")

    (exp_dir / "config.json").write_text(
        json.dumps(
            {
                **vars(args),
                "data_dir": str(args.data_dir),
                "out_dir": str(args.out_dir),
                "init_ckpt": str(args.init_ckpt) if args.init_ckpt is not None else None,
                "inout": use_inout,
                "frame_sample_every": sample_rate,
                **counts,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    session_start = time.monotonic()
    deadline = (session_start + args.max_minutes * 60.0) if args.max_minutes > 0 else None

    def save_state(step, completed_epoch, best_l2):
        atomic_save(
            {
                "decoder": model.decoder_state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "scaler": scaler.state_dict(),
                "epoch": completed_epoch,
                "global_step": step,
                "best_min_l2": best_l2,
                "elapsed_sec": elapsed_prev + (time.monotonic() - session_start),
            },
            last_ckpt,
        )

    for epoch in range(start_epoch, args.epochs):
        avg_loss, global_step, hit_deadline = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            amp_dtype=amp_dtype,
            scaler=scaler,
            grad_accum=grad_accum,
            epoch=epoch,
            global_step=global_step,
            log_path=log_path,
            save_fn=lambda s, e=epoch - 1, b=best_min_l2: save_state(s, e, b),
            log_every=args.log_every,
            save_every_sec=args.save_every_sec,
            max_steps=args.max_steps,
            deadline=deadline,
            inout_loss_lambda=args.inout_loss_lambda if use_inout else 0.0,
        )
        if hit_deadline:
            print(
                f"Reached --max-minutes {args.max_minutes}; saved {last_ckpt} and stopping cleanly.",
                flush=True,
            )
            break

        elapsed_total = elapsed_prev + (time.monotonic() - session_start)
        eval_metrics = {}
        if eval_loader is not None:
            if args.dataset == "gazefollow":
                eval_metrics = evaluate_gazefollow(
                    model,
                    eval_loader,
                    device=device,
                    amp_dtype=amp_dtype,
                    show_progress=True,
                )
                score_l2 = eval_metrics["min_l2"]
            else:
                eval_metrics = evaluate_secondary(
                    model,
                    eval_loader,
                    device=device,
                    amp_dtype=amp_dtype,
                    show_progress=True,
                )
                score_l2 = eval_metrics["l2"]
            if score_l2 < best_min_l2:
                best_min_l2 = score_l2
                atomic_save(model.decoder_state_dict(), best_ckpt)

        save_state(global_step, completed_epoch=epoch, best_l2=best_min_l2)
        if args.save_epoch_ckpts:
            atomic_save(model.decoder_state_dict(), exp_dir / f"epoch_{epoch:02d}.pt")
        rec = {
            "event": "epoch",
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "elapsed_hours": round(elapsed_total / 3600.0, 3),
            "best_min_l2": round(best_min_l2, 5),
            **eval_metrics,
        }
        append_jsonl(log_path, rec)
        if eval_metrics and args.dataset == "gazefollow":
            print(
                f"EPOCH {epoch:02d} DONE | train_loss={avg_loss:.4f} | "
                f"AUC={eval_metrics['auc']:.4f} | Avg L2={eval_metrics['avg_l2']:.4f} | "
                f"Min L2={eval_metrics['min_l2']:.4f} | best={best_min_l2:.4f} | "
                f"elapsed={elapsed_total / 3600.0:.2f}h",
                flush=True,
            )
        elif eval_metrics:
            ap_str = (
                f"{eval_metrics['inout_ap']:.4f}"
                if eval_metrics.get("inout_ap") is not None
                else "n/a"
            )
            print(
                f"EPOCH {epoch:02d} DONE | train_loss={avg_loss:.4f} | "
                f"AUC={eval_metrics['auc']:.4f} | L2={eval_metrics['l2']:.4f} | "
                f"Inout AP={ap_str} | best_l2={best_min_l2:.4f} | "
                f"elapsed={elapsed_total / 3600.0:.2f}h",
                flush=True,
            )
        else:
            print(
                f"EPOCH {epoch:02d} DONE | train_loss={avg_loss:.4f} | "
                f"elapsed={elapsed_total / 3600.0:.2f}h",
                flush=True,
            )

        if args.max_steps > 0 and global_step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
