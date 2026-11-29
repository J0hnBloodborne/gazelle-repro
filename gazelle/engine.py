"""Training, evaluation, latency auditing, and bbox perturbation loops for Gaze-LLE."""

import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from gazelle.checkpoint import append_jsonl
from gazelle.metrics import gazefollow_auc, gazefollow_l2, inout_ap, vat_auc, vat_l2


def build_optimizer_param_groups(model, lr, lr_inout=None):
    """Split trainable decoder parameters into inout and non-inout LR groups when requested."""
    if lr_inout is None or not getattr(model, "inout", False):
        return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    inout_params = [
        p for name, p in model.named_parameters() if p.requires_grad and "inout" in name
    ]
    base_params = [
        p for name, p in model.named_parameters() if p.requires_grad and "inout" not in name
    ]
    groups = []
    if base_params:
        groups.append({"params": base_params, "lr": lr})
    if inout_params:
        groups.append({"params": inout_params, "lr": lr_inout})
    return groups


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


def perturb_bboxes(bboxes, jitter, swap, rng):
    """Apply optional cyclic box swap and/or uniform edge jitter to normalized bboxes."""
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
        eval_bboxes = perturb_bboxes(bboxes, bbox_jitter, swap_bboxes, rng)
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
def evaluate_secondary(
    model,
    loader,
    device,
    amp_dtype=None,
    show_progress=True,
):
    """Evaluate a GazeLLE model on VideoAttentionTarget, ChildPlay, or GOO-Real."""
    model.eval()
    aucs, l2s = [], []
    inout_preds_all, inout_gts_all = [], []
    num_images = 0

    t0 = time.perf_counter()
    iterator = tqdm(loader, desc="Eval Secondary", leave=False) if show_progress else loader
    for images, bboxes, gazex, gazey, inout, _heights, _widths in iterator:
        num_images += images.shape[0]
        images_dev = images.to(device, non_blocking=True)
        if amp_dtype is not None and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                hm_preds, io_preds = model(images_dev, bboxes, return_inout=True)
        else:
            hm_preds, io_preds = model(images_dev, bboxes, return_inout=True)

        for i in range(images.shape[0]):
            for j in range(len(bboxes[i])):
                is_in = int(inout[i][j])
                if is_in == 1:
                    hm = hm_preds[i][j].float().cpu()
                    aucs.append(vat_auc(hm, gazex[i][j][0], gazey[i][j][0]))
                    l2s.append(vat_l2(hm, gazex[i][j][0], gazey[i][j][0]))
                inout_gts_all.append(is_in)
                if io_preds is not None:
                    inout_preds_all.append(float(io_preds[i][j].float().item()))

    elapsed = time.perf_counter() - t0
    ap = None
    if inout_preds_all and len(set(inout_gts_all)) == 2:
        ap = inout_ap(inout_gts_all, inout_preds_all)
    return {
        "auc": float(np.mean(aucs)) if aucs else 0.0,
        "l2": float(np.mean(l2s)) if l2s else 0.0,
        "inout_ap": ap,
        "num_in_frame": len(aucs),
        "num_heads": len(inout_gts_all),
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
    inout_loss_lambda=0.0,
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
    use_inout = bool(getattr(model, "inout", False))

    for batch in loader:
        imgs, bboxes, _gx, _gy, inout_t, _h, _w, heatmaps = batch
        imgs_dev = imgs.to(device, non_blocking=True)
        targets = heatmaps.to(device, non_blocking=True)
        per_img_boxes = [[b] for b in bboxes]

        if use_inout:
            inout_dev = inout_t.to(device, non_blocking=True)
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    hm_out, io_out = model(
                        imgs_dev, per_img_boxes, return_inout=True, return_inout_logits=True
                    )
            else:
                hm_out, io_out = model(
                    imgs_dev, per_img_boxes, return_inout=True, return_inout_logits=True
                )
            preds = torch.stack(hm_out).squeeze(1)
            io_logits = torch.stack(io_out).squeeze(1)
            in_mask = inout_dev.bool()
            if in_mask.any():
                hm_loss = F.binary_cross_entropy(
                    preds[in_mask].float().clamp(1e-7, 1.0 - 1e-7),
                    targets[in_mask].float(),
                )
            else:
                hm_loss = preds.float().sum() * 0.0
            io_loss = F.binary_cross_entropy_with_logits(
                io_logits.float(),
                inout_dev.float(),
            )
            loss = hm_loss + float(inout_loss_lambda) * io_loss
        else:
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    preds = torch.stack(model(imgs_dev, per_img_boxes)).squeeze(1)
            else:
                preds = torch.stack(model(imgs_dev, per_img_boxes)).squeeze(1)
            loss = F.binary_cross_entropy(
                preds.float().clamp(1e-7, 1.0 - 1e-7), targets.float()
            )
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

    if scheduler is not None:
        scheduler.step()
    avg_loss = total_loss / max(micro_count, 1)
    return avg_loss, global_step, False
