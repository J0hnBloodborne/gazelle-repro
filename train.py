"""Resumable Gaze-LLE decoder training on GazeFollow for an 8 GB RTX 3070."""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import GazeFollowTestDataset, GazeFollowTrainDataset, collate_batch
from eval import evaluate_gazefollow, param_counts
from model import build_gazelle


def atomic_save(obj, path):
    """Write checkpoint atomically via a temporary file and os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def resolve_precision(precision, device):
    """Map CLI precision flag to (amp_dtype, use_grad_scaler)."""
    if device.type != "cuda" or precision == "fp32":
        return None, False
    if precision == "bf16":
        return torch.bfloat16, False
    if precision == "fp16":
        return torch.float16, True
    raise ValueError(f"Unsupported precision: {precision}")


def load_resume_checkpoint(ckpt_path, model, optimizer, scheduler, device, scaler=None):
    """Restore model, optimizer, scheduler, optional scaler, and counters from last.pt."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_decoder_state_dict(ckpt["decoder"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    return {
        "start_epoch": int(ckpt["epoch"]) + 1,
        "global_step": int(ckpt.get("global_step", 0)),
        "best_min_l2": float(ckpt.get("best_min_l2", 1.0)),
        "elapsed_sec": float(ckpt.get("elapsed_sec", 0.0)),
    }


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    device,
    amp_dtype,
    grad_accum,
    epoch,
    global_step,
    log_path,
    save_fn,
    scaler=None,
    log_every=50,
    save_every_sec=600,
    max_steps=0,
    deadline=None,
):
    """Run one epoch with gradient accumulation, AMP forward, fp32 BCE loss, and periodic saves."""
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda", enabled=False)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    micro_count = 0
    accum_count = 0
    last_save = time.monotonic()
    t_window = time.monotonic()
    imgs_window = 0
    loss_val = 0.0

    for batch in loader:
        imgs, bboxes, _gx, _gy, _inout, _h, _w, heatmaps = batch
        imgs_dev = imgs.to(device, non_blocking=True)
        targets = heatmaps.to(device, non_blocking=True)
        per_img_boxes = [[b] for b in bboxes]

        if amp_dtype is not None and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                preds = torch.stack(model(imgs_dev, per_img_boxes)).squeeze(1)
        else:
            preds = torch.stack(model(imgs_dev, per_img_boxes)).squeeze(1)

        loss = F.binary_cross_entropy(preds.float().clamp(1e-7, 1.0 - 1e-7), targets.float())
        scaler.scale(loss / grad_accum).backward()

        loss_val = float(loss.item())
        total_loss += loss_val
        micro_count += 1
        accum_count += 1
        imgs_window += imgs.shape[0]

        if accum_count == grad_accum:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0
            global_step += 1

            if global_step % log_every == 0:
                dt = max(time.monotonic() - t_window, 1e-6)
                ips = imgs_window / dt
                lr = optimizer.param_groups[0]["lr"]
                rec = {
                    "event": "train",
                    "epoch": epoch,
                    "step": global_step,
                    "loss": round(loss_val, 5),
                    "lr": lr,
                    "img_per_sec": round(ips, 1),
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                append_jsonl(log_path, rec)
                print(
                    f"epoch {epoch:02d} | step {global_step:05d} | "
                    f"loss {loss_val:.4f} | lr {lr:.2e} | {ips:.1f} img/s",
                    flush=True,
                )
                t_window = time.monotonic()
                imgs_window = 0

            if deadline is not None and time.monotonic() >= deadline:
                save_fn(global_step)
                return total_loss / max(micro_count, 1), global_step, True

            if time.monotonic() - last_save >= save_every_sec:
                save_fn(global_step)
                last_save = time.monotonic()

            if max_steps > 0 and global_step >= max_steps:
                break

    if accum_count > 0:
        scaler.unscale_(optimizer)
        scale = grad_accum / float(accum_count)
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(scale)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1
        if global_step % log_every == 0:
            dt = max(time.monotonic() - t_window, 1e-6)
            ips = imgs_window / dt
            lr = optimizer.param_groups[0]["lr"]
            append_jsonl(
                log_path,
                {
                    "event": "train",
                    "epoch": epoch,
                    "step": global_step,
                    "loss": round(loss_val, 5),
                    "lr": lr,
                    "img_per_sec": round(ips, 1),
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
            )

    scheduler.step()
    avg_loss = total_loss / max(micro_count, 1)
    return avg_loss, global_step, False


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="vitb_gazefollow")
    ap.add_argument("--backbone", default="dinov2_vitb14")
    ap.add_argument("--data-dir", type=Path, default=Path("runs/data/gazefollow"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/train"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=30)
    ap.add_argument("--eff-batch-size", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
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

    model, transform = build_gazelle(
        args.backbone,
        num_layers=args.num_layers,
        use_head_prompt=not args.no_head_prompt,
    )
    model.to(device)
    counts = param_counts(model)
    print(
        f"Exp: {args.exp} | Backbone: {args.backbone} | Trainable: {counts['trainable_params']:,} "
        f"| micro_bs={args.batch_size} x accum={grad_accum} (eff={args.batch_size * grad_accum}) "
        f"| precision={args.precision}"
    )

    train_ds = GazeFollowTrainDataset(args.data_dir, transform, in_frame_only=True, augment=True)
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
        eval_ds = GazeFollowTestDataset(args.data_dir, transform)
        eval_loader = DataLoader(
            eval_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=min(args.num_workers, 2),
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_batch,
        )

    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-7)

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

    (exp_dir / "config.json").write_text(json.dumps({**vars(args), "data_dir": str(args.data_dir), "out_dir": str(args.out_dir), **counts}, indent=2))
    session_start = time.monotonic()
    deadline = (session_start + args.max_minutes * 60.0) if args.max_minutes > 0 else None

    def save_state(step, completed_epoch, best_l2):
        atomic_save(
            {
                "decoder": model.decoder_state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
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
        )
        if hit_deadline:
            print(f"Reached --max-minutes {args.max_minutes}; saved {last_ckpt} and stopping cleanly.", flush=True)
            break

        elapsed_total = elapsed_prev + (time.monotonic() - session_start)
        eval_metrics = {}
        if eval_loader is not None:
            eval_metrics = evaluate_gazefollow(
                model,
                eval_loader,
                device=device,
                amp_dtype=amp_dtype,
                show_progress=True,
            )
            if eval_metrics["min_l2"] < best_min_l2:
                best_min_l2 = eval_metrics["min_l2"]
                atomic_save(model.decoder_state_dict(), best_ckpt)

        save_state(global_step, completed_epoch=epoch, best_l2=best_min_l2)
        rec = {
            "event": "epoch",
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "elapsed_hours": round(elapsed_total / 3600.0, 3),
            "best_min_l2": round(best_min_l2, 5),
            **eval_metrics,
        }
        append_jsonl(log_path, rec)
        if eval_metrics:
            print(
                f"EPOCH {epoch:02d} DONE | train_loss={avg_loss:.4f} | "
                f"AUC={eval_metrics['auc']:.4f} | Avg L2={eval_metrics['avg_l2']:.4f} | "
                f"Min L2={eval_metrics['min_l2']:.4f} | best={best_min_l2:.4f} | "
                f"elapsed={elapsed_total / 3600.0:.2f}h",
                flush=True,
            )
        else:
            print(f"EPOCH {epoch:02d} DONE | train_loss={avg_loss:.4f} | elapsed={elapsed_total / 3600.0:.2f}h", flush=True)

        if args.max_steps > 0 and global_step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
