"""Architectural audits, uncertainty metrics, and static-dataset diagnostics for Gaze-LLE."""

from __future__ import annotations

import json
import math
import statistics
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from gazelle.metrics import gazefollow_l2, vat_auc, vat_l2


def fast_gazefollow_auc(heatmap: torch.Tensor, gt_gazex, gt_gazey, height: int, width: int) -> float:
    """Exact O(k * H * W) Mann-Whitney ROC AUC matching gazefollow_auc to <1e-12 without sorting."""
    resized = F.interpolate(
        heatmap.detach().float().unsqueeze(0).unsqueeze(0),
        size=(height, width),
        mode="bilinear",
    ).squeeze().cpu().numpy()
    pos_coords = set()
    for gx, gy in zip(gt_gazex, gt_gazey, strict=True):
        if gx >= 0:
            x = min(int(gx * float(width)), width - 1)
            y = min(int(gy * float(height)), height - 1)
            pos_coords.add((y, x))
    k = len(pos_coords)
    m = height * width
    if k == 0 or k == m:
        return 0.5
    flat = resized.ravel()
    total_u = 0.0
    for y, x in pos_coords:
        v = resized[y, x]
        total_u += float(np.count_nonzero(flat < v)) + 0.5 * float(np.count_nonzero(flat == v))
    return (total_u - 0.5 * k * k) / float(k * (m - k))


def _autocast(device: torch.device, dtype):
    if dtype is not None and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=dtype)
    return nullcontext()


def _mean(values) -> float:
    return float(np.mean(values)) if len(values) else float("nan")


def _summary(acc: dict[str, list[float]]) -> dict:
    out = {k: round(_mean(v), 6) for k, v in acc.items() if v}
    n = len(acc.get("l2", acc.get("auc", [])))
    out["n"] = int(n)
    return out


def _area_bucket(area: float) -> str:
    if area < 0.01:
        return "lt_1pct"
    if area < 0.03:
        return "1_3pct"
    if area < 0.08:
        return "3_8pct"
    return "gt_8pct"


def _clamp_round(value: float, size: int) -> int:
    return max(0, min(round(float(value) * size), size))


def _bbox_area(bbox) -> float:
    if bbox is None:
        return 0.0
    x0, y0, x1, y1 = (float(v) for v in bbox)
    w = max(0.0, min(1.0, x1) - max(0.0, x0))
    h = max(0.0, min(1.0, y1) - max(0.0, y0))
    return w * h


def batch_heatmap_uncertainty(heatmaps: torch.Tensor | np.ndarray) -> dict[str, np.ndarray]:
    """Return negative peak, normalized Shannon entropy, and spatial variance per heatmap."""
    p = torch.as_tensor(heatmaps, dtype=torch.float32)
    if p.ndim == 2:
        p = p.unsqueeze(0)
    p = p.clamp(0.0, 1.0)
    _, h, w = p.shape
    neg_peak = 1.0 - p.amax(dim=(1, 2))
    q = p / (p.sum(dim=(1, 2), keepdim=True) + 1e-12)
    entropy = -(q * torch.log(q + 1e-12)).sum(dim=(1, 2)) / math.log(h * w)

    xs = torch.arange(w, device=p.device, dtype=p.dtype) / float(w)
    ys = torch.arange(h, device=p.device, dtype=p.dtype) / float(h)
    mx = (q * xs.view(1, 1, w)).sum(dim=(1, 2))
    my = (q * ys.view(1, h, 1)).sum(dim=(1, 2))
    dx = xs.view(1, 1, w) - mx.view(-1, 1, 1)
    dy = ys.view(1, h, 1) - my.view(-1, 1, 1)
    spatial_var = (q * (dx * dx + dy * dy)).sum(dim=(1, 2))

    return {
        "neg_peak": neg_peak.detach().cpu().numpy().astype(np.float64),
        "entropy": entropy.detach().cpu().numpy().astype(np.float64),
        "spatial_var": spatial_var.detach().cpu().numpy().astype(np.float64),
    }


def binary_entropy(probs: np.ndarray) -> np.ndarray:
    """Normalized binary Shannon entropy in [0, 1]."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    return -(p * np.log(p + 1e-12) + (1.0 - p) * np.log(1.0 - p + 1e-12)) / math.log(2.0)


def decode_gaze_point(
    heatmap: np.ndarray, mode: str = "argmax", radius: int = 3
) -> tuple[float, float]:
    """Decode a single normalized (x, y) gaze target from a 2D heatmap."""
    p = np.asarray(heatmap, dtype=np.float64)
    h, w = p.shape
    py, px = divmod(int(p.argmax()), w)

    if mode == "argmax":
        return px / float(w), py / float(h)

    if mode == "expectation":
        denom = float(p.sum())
        if denom <= 0.0:
            return px / float(w), py / float(h)
        q = p / denom
        xs = np.arange(w, dtype=np.float64) / float(w)
        ys = np.arange(h, dtype=np.float64) / float(h)
        return float((q * xs[None, :]).sum()), float((q * ys[:, None]).sum())

    if mode == "local_softargmax":
        x0, x1 = max(0, px - radius), min(w, px + radius + 1)
        y0, y1 = max(0, py - radius), min(h, py + radius + 1)
        window = p[y0:y1, x0:x1]
        denom = float(window.sum())
        if denom <= 0.0:
            return px / float(w), py / float(h)
        q = window / denom
        xs = np.arange(x0, x1, dtype=np.float64) / float(w)
        ys = np.arange(y0, y1, dtype=np.float64) / float(h)
        return float((q * xs[None, :]).sum()), float((q * ys[:, None]).sum())

    raise ValueError(f"Unknown decode mode: {mode}")


def decode_gaze_points_batch(
    heatmaps: np.ndarray, mode: str = "argmax", radius: int = 3
) -> np.ndarray:
    """Vectorized normalized (x, y) gaze decoding for a batch of (N, H, W) heatmaps."""
    hm = np.asarray(heatmaps, dtype=np.float64)
    n, h, w = hm.shape
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if mode == "argmax":
        flat = hm.reshape(n, h * w).argmax(axis=1)
        py, px = np.divmod(flat, w)
        return np.stack([px / float(w), py / float(h)], axis=1)
    if mode == "expectation":
        sums = hm.sum(axis=(1, 2), keepdims=True)
        q = np.where(sums > 0.0, hm / np.maximum(sums, 1e-12), 1.0 / float(h * w))
        xs = np.arange(w, dtype=np.float64) / float(w)
        ys = np.arange(h, dtype=np.float64) / float(h)
        mx = (q * xs[None, None, :]).sum(axis=(1, 2))
        my = (q * ys[None, :, None]).sum(axis=(1, 2))
        return np.stack([mx, my], axis=1)
    if mode == "local_softargmax":
        pts = np.empty((n, 2), dtype=np.float64)
        for i in range(n):
            pts[i] = decode_gaze_point(hm[i], mode="local_softargmax", radius=radius)
        return pts
    raise ValueError(f"Unknown decode mode: {mode}")


def audit_tiny_head_masks(
    dataset_json_path: str | Path, dataset: str, grid_sizes: tuple[int, ...] = (32, 28)
) -> dict:
    """Count heads whose rounded binary prompt mask collapses to all zeros at each feature grid."""
    path = Path(dataset_json_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    dset = dataset.lower()
    frames = (
        [fr for clip in data for fr in clip.get("frames", [])] if dset == "vat" else list(data)
    )

    bboxes_norm = []
    for frame in frames:
        for head in frame.get("heads", []):
            bn = head.get("bbox_norm")
            if bn is not None and len(bn) == 4:
                bboxes_norm.append(bn)

    areas = [_bbox_area(b) for b in bboxes_norm]
    buckets = {"lt_1pct": 0, "1_3pct": 0, "3_8pct": 0, "gt_8pct": 0}
    for area in areas:
        buckets[_area_bucket(area)] += 1

    grids = {}
    for gs in grid_sizes:
        zero_count = 0
        for xmin, ymin, xmax, ymax in bboxes_norm:
            x0, y0 = _clamp_round(xmin, gs), _clamp_round(ymin, gs)
            x1, y1 = _clamp_round(xmax, gs), _clamp_round(ymax, gs)
            if x1 <= x0 or y1 <= y0:
                zero_count += 1
        grids[str(gs)] = {
            "zero_mask_count": zero_count,
            "zero_mask_pct": round(100.0 * zero_count / len(bboxes_norm), 4)
            if bboxes_norm
            else 0.0,
        }

    return {
        "dataset": dset,
        "total_heads": len(bboxes_norm),
        "area_buckets": buckets,
        "min_area_pct": round(min(areas) * 100.0, 4) if areas else 0.0,
        "median_area_pct": round(statistics.median(areas) * 100.0, 4) if areas else 0.0,
        "grids": grids,
    }


def audit_residual_norms(
    model, loader, device, amp_dtype=None, max_batches: int = 4
) -> dict:
    """Measure post-transformer residual stream norms and pre-sigmoid inout logits."""
    dev = torch.device(device)
    captured = []
    inout_logits_list = []
    handles = [
        model.transformer.register_forward_hook(lambda _m, _i, out: captured.append(out.detach()))
    ]
    if model.inout:
        last_linear = next(
            m for m in reversed(model.inout_head) if isinstance(m, torch.nn.Linear)
        )
        handles.append(
            last_linear.register_forward_hook(
                lambda _m, _i, out: inout_logits_list.append(out.detach())
            )
        )

    was_training = model.training
    model.eval()
    spatial_sum = 0.0
    spatial_count = 0
    spatial_max = 0.0
    tok_sum = 0.0
    tok_count = 0
    tok_max = 0.0
    n_batches = 0

    try:
        with torch.inference_mode():
            for batch in loader:
                if n_batches >= max_batches:
                    break
                images = batch[0].to(dev, non_blocking=True)
                bboxes = batch[1]
                with _autocast(dev, amp_dtype):
                    model(images, bboxes)
                n_batches += 1
                if not captured:
                    continue
                out = captured.pop().float()
                spatial = out[:, 1:, :] if model.inout else out
                norms = torch.linalg.vector_norm(spatial, dim=-1)
                if norms.numel():
                    spatial_sum += float(norms.sum())
                    spatial_count += norms.numel()
                    spatial_max = max(spatial_max, float(norms.max()))
                if model.inout:
                    t_norms = torch.linalg.vector_norm(out[:, 0, :], dim=-1)
                    tok_sum += float(t_norms.sum())
                    tok_count += t_norms.numel()
                    tok_max = max(tok_max, float(t_norms.max()))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    result = {
        "batches": n_batches,
        "spatial_mean_norm": round(spatial_sum / spatial_count, 2) if spatial_count else None,
        "spatial_max_norm": round(spatial_max, 2) if spatial_count else None,
    }
    if model.inout:
        result["inout_tok_mean_norm"] = round(tok_sum / tok_count, 2) if tok_count else None
        result["inout_tok_max_norm"] = round(tok_max, 2) if tok_count else None
        if inout_logits_list:
            z = torch.cat([t.reshape(-1) for t in inout_logits_list]).float()
            result["inout_logit_mean"] = round(float(z.mean()), 3)
            result["inout_logit_std"] = round(float(z.std(unbiased=False)), 3)
            result["inout_logit_absmax"] = round(float(z.abs().max()), 3)
    return result


def forward_logits(
    model,
    images,
    bboxes,
    disable_head_prompt: bool = False,
    min_one_cell: bool = False,
    scene_feat=None,
):
    """Run GazeLLE and return stacked pre-sigmoid heatmap logits (N, 64, 64) and inout logits."""
    counts = [len(b) for b in bboxes]
    scene = model.backbone(images) if scene_feat is None else scene_feat
    x = model.linear(scene)
    x = x + model.pos_embed.to(dtype=x.dtype)
    counts_t = torch.tensor(counts, device=x.device, dtype=torch.long)
    x = torch.repeat_interleave(x, counts_t, dim=0)

    if model.use_head_prompt and not disable_head_prompt:
        h, w = model.featmap_h, model.featmap_w
        head_maps = []
        for img_boxes in bboxes:
            for bbox in img_boxes:
                head_map = torch.zeros((h, w), dtype=x.dtype, device=x.device)
                if bbox is not None:
                    xmin, ymin, xmax, ymax = bbox
                    x0, y0 = _clamp_round(xmin, w), _clamp_round(ymin, h)
                    x1, y1 = _clamp_round(xmax, w), _clamp_round(ymax, h)
                    if min_one_cell and (x1 <= x0 or y1 <= y0):
                        cx = max(0, min(round(0.5 * (float(xmin) + float(xmax)) * w), w - 1))
                        cy = max(0, min(round(0.5 * (float(ymin) + float(ymax)) * h), h - 1))
                        head_map[cy, cx] = 1.0
                    else:
                        head_map[y0:y1, x0:x1] = 1.0
                head_maps.append(head_map)
        maps = torch.stack(head_maps, dim=0)
        x = x + maps.unsqueeze(1) * model.head_token.weight.to(dtype=x.dtype).view(1, -1, 1, 1)

    x = x.flatten(2).transpose(1, 2)
    if model.inout:
        tok = model.inout_token.weight.to(dtype=x.dtype).unsqueeze(0).expand(x.shape[0], -1, -1)
        x = torch.cat([tok, x], dim=1)

    x = model.transformer(x)
    inout_logits = None
    if model.inout:
        inout_logits = model.inout_head[:-1](x[:, 0, :]).squeeze(-1)
        x = x[:, 1:, :]

    x = x.transpose(1, 2).reshape(x.shape[0], model.dim, model.featmap_h, model.featmap_w)
    logits = model.heatmap_head[:-1](x).squeeze(1)
    if tuple(logits.shape[-2:]) != tuple(model.out_size):
        logits = F.interpolate(
            logits.unsqueeze(1), size=model.out_size, mode="bilinear", align_corners=False
        ).squeeze(1)
    return logits, inout_logits


def _error_detection_metrics(scores: list[float], l2s: list[float], threshold: float) -> dict:
    x = np.asarray(scores, dtype=np.float64)
    l2 = np.asarray(l2s, dtype=np.float64)
    y = (l2 > threshold).astype(np.int64)
    if x.size == 0 or y.sum() == 0 or y.sum() == y.size:
        return {"auroc": None, "spearman_l2": None, "n": int(x.size), "positives": int(y.sum())}
    auroc = float(roc_auc_score(y, x))
    rho = float(spearmanr(x, l2).statistic) if x.max() > x.min() else 0.0
    return {
        "auroc": round(auroc, 4),
        "spearman_l2": round(rho, 4),
        "n": int(x.size),
        "positives": int(y.sum()),
    }


def _eval_point_l2(pred: tuple[float, float], gx: list[float], gy: list[float]) -> tuple[float, float]:
    gxa = np.asarray(gx, dtype=np.float64)
    gya = np.asarray(gy, dtype=np.float64)
    avg_l2 = float(math.hypot(pred[0] - float(gxa.mean()), pred[1] - float(gya.mean())))
    min_l2 = float(np.sqrt((pred[0] - gxa) ** 2 + (pred[1] - gya) ** 2).min())
    return avg_l2, min_l2


def diagnose_static_dataset(
    model,
    loader,
    dataset: str,
    device,
    amp_dtype=None,
    gammas: tuple[float, ...] = (-0.2, 0.0, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5),
    run_flip_tta: bool = True,
    show_progress: bool = True,
) -> dict:
    """Stratify errors and sweep zero-retraining inference methods on GazeFollow or GOO-Real."""
    dset = dataset.lower()
    dev = torch.device(device)
    base = {"auc": [], "l2": [], "min_l2": []}
    strata = {"head_area": {}, "person_count": {}, "saliency": {}}
    err_scores = {k: [] for k in ("neg_peak", "entropy", "spatial_var")}
    err_l2: list[float] = []
    sal_sweep = {
        float(g): {"auc": [], "l2": [], "non_salient_auc": [], "non_salient_l2": []}
        for g in gammas
    }
    decoders = {
        name: {"l2": [], "min_l2": []}
        for name in (
            "argmax",
            "local_softargmax_r2",
            "local_softargmax_r3",
            "local_softargmax_r5",
            "expectation",
        )
    }
    decoders["min_one_cell"] = {"auc": [], "l2": [], "min_l2": []}
    if run_flip_tta:
        decoders["flip_tta"] = {"auc": [], "l2": [], "min_l2": []}
        decoders["flip_tta_soft_r3"] = {"l2": [], "min_l2": []}

    def _metric(hm_t, gx, gy, h, w):
        if dset == "gazefollow":
            auc = fast_gazefollow_auc(hm_t, gx, gy, h, w)
            al2, ml2 = gazefollow_l2(hm_t, gx, gy)
            return auc, al2, ml2
        auc = vat_auc(hm_t, gx[0], gy[0])
        l2 = vat_l2(hm_t, gx[0], gy[0])
        return auc, l2, l2

    was_training = model.training
    model.eval()
    iterator = tqdm(loader, desc=f"Diagnose {dset}", leave=False) if show_progress else loader
    try:
        with torch.inference_mode():
            for batch in iterator:
                images = batch[0].to(dev, non_blocking=True)
                bboxes = batch[1]
                gazex = batch[2]
                gazey = batch[3]
                if dset == "gazefollow":
                    inout_batch = None
                    heights, widths = batch[4], batch[5]
                else:
                    inout_batch = batch[4]
                    heights, widths = batch[5], batch[6]

                counts = [len(b) for b in bboxes]
                if sum(counts) == 0:
                    continue

                with _autocast(dev, amp_dtype):
                    scene = model.backbone(images)
                    cond_logits, _ = forward_logits(model, images, bboxes, scene_feat=scene)
                    # Unconditional saliency prior: 1 decoder pass per image (amortized across people)
                    sal_logits_per_img, _ = forward_logits(
                        model,
                        images,
                        [[None] for _ in range(images.shape[0])],
                        disable_head_prompt=True,
                        scene_feat=scene,
                    )
                    min_logits, _ = forward_logits(
                        model, images, bboxes, min_one_cell=True, scene_feat=scene
                    )
                    tta_logits = None
                    if run_flip_tta:
                        flip_imgs = torch.flip(images, [-1])
                        flip_boxes = [
                            [
                                None if b is None else (1.0 - b[2], b[1], 1.0 - b[0], b[3])
                                for b in img_b
                            ]
                            for img_b in bboxes
                        ]
                        flip_logits, _ = forward_logits(model, flip_imgs, flip_boxes)
                        tta_logits = 0.5 * (cond_logits + torch.flip(flip_logits, [-1]))

                cond_logits_f = cond_logits.float()
                sal_logits_f = sal_logits_per_img.float()
                cond_prob = torch.sigmoid(cond_logits_f)
                sal_prob = torch.sigmoid(sal_logits_f)
                min_prob = torch.sigmoid(min_logits.float())
                tta_prob = torch.sigmoid(tta_logits.float()) if tta_logits is not None else None
                unc = batch_heatmap_uncertainty(cond_prob)

                cond_split = torch.split(cond_prob, counts, dim=0)
                cond_l_split = torch.split(cond_logits_f, counts, dim=0)
                min_split = torch.split(min_prob, counts, dim=0)
                tta_split = torch.split(tta_prob, counts, dim=0) if tta_prob is not None else None

                flat_idx = 0
                for i, img_boxes in enumerate(bboxes):
                    h_img, w_img = int(heights[i]), int(widths[i])
                    p_bucket = "1" if len(img_boxes) == 1 else "2" if len(img_boxes) == 2 else "3+"
                    sal_np = sal_prob[i].cpu().numpy()
                    sal_pt = decode_gaze_point(sal_np, "argmax")
                    sal_l_img = sal_logits_f[i]

                    for j, bbox in enumerate(img_boxes):
                        if inout_batch is not None and int(inout_batch[i][j]) != 1:
                            flat_idx += 1
                            continue
                        gx = [float(v) for v in gazex[i][j]]
                        gy = [float(v) for v in gazey[i][j]]
                        hm_t = cond_split[i][j].cpu()
                        auc, l2, min_l2 = _metric(hm_t, gx, gy, h_img, w_img)

                        gt_mx, gt_my = float(np.mean(gx)), float(np.mean(gy))
                        sal_dist = math.hypot(sal_pt[0] - gt_mx, sal_pt[1] - gt_my)
                        sal_bucket = "salient" if sal_dist <= 0.25 else "non_salient"
                        a_bucket = _area_bucket(_bbox_area(bbox))

                        base["auc"].append(auc)
                        base["l2"].append(l2)
                        base["min_l2"].append(min_l2)
                        for group_key, bkt in (
                            ("head_area", a_bucket),
                            ("person_count", p_bucket),
                            ("saliency", sal_bucket),
                        ):
                            acc = strata[group_key].setdefault(
                                bkt, {"auc": [], "l2": [], "min_l2": []}
                            )
                            acc["auc"].append(auc)
                            acc["l2"].append(l2)
                            acc["min_l2"].append(min_l2)

                        err_l2.append(l2)
                        for k in err_scores:
                            err_scores[k].append(float(unc[k][flat_idx]))

                        hm_np = hm_t.numpy()
                        for d_name, d_mode, rad in (
                            ("argmax", "argmax", 0),
                            ("local_softargmax_r2", "local_softargmax", 2),
                            ("local_softargmax_r3", "local_softargmax", 3),
                            ("local_softargmax_r5", "local_softargmax", 5),
                            ("expectation", "expectation", 0),
                        ):
                            al2, ml2 = _eval_point_l2(decode_gaze_point(hm_np, d_mode, rad), gx, gy)
                            decoders[d_name]["l2"].append(al2)
                            decoders[d_name]["min_l2"].append(ml2)

                        min_hm = min_split[i][j].cpu()
                        m_auc, m_l2, m_ml2 = _metric(min_hm, gx, gy, h_img, w_img)
                        decoders["min_one_cell"]["auc"].append(m_auc)
                        decoders["min_one_cell"]["l2"].append(m_l2)
                        decoders["min_one_cell"]["min_l2"].append(m_ml2)

                        if tta_split is not None:
                            t_hm = tta_split[i][j].cpu()
                            t_auc, t_l2, t_ml2 = _metric(t_hm, gx, gy, h_img, w_img)
                            decoders["flip_tta"]["auc"].append(t_auc)
                            decoders["flip_tta"]["l2"].append(t_l2)
                            decoders["flip_tta"]["min_l2"].append(t_ml2)
                            ts_l2, ts_ml2 = _eval_point_l2(
                                decode_gaze_point(t_hm.numpy(), "local_softargmax", 3), gx, gy
                            )
                            decoders["flip_tta_soft_r3"]["l2"].append(ts_l2)
                            decoders["flip_tta_soft_r3"]["min_l2"].append(ts_ml2)

                        cond_l_ij = cond_l_split[i][j]
                        for gamma, acc in sal_sweep.items():
                            comb = torch.sigmoid(cond_l_ij + gamma * (cond_l_ij - sal_l_img)).cpu()
                            c_auc, c_l2, _ = _metric(comb, gx, gy, h_img, w_img)
                            acc["auc"].append(c_auc)
                            acc["l2"].append(c_l2)
                            if sal_bucket == "non_salient":
                                acc["non_salient_auc"].append(c_auc)
                                acc["non_salient_l2"].append(c_l2)

                        flat_idx += 1
    finally:
        model.train(was_training)

    error_detection = {
        f"l2_gt_{thr:.2f}": {
            k: _error_detection_metrics(scores, err_l2, thr) for k, scores in err_scores.items()
        }
        for thr in (0.20, 0.25)
    }
    return {
        "dataset": dset,
        "n": len(base["l2"]),
        "baseline": _summary(base),
        "head_area": {k: _summary(v) for k, v in strata["head_area"].items()},
        "person_count": {k: _summary(v) for k, v in strata["person_count"].items()},
        "saliency": {k: _summary(v) for k, v in strata["saliency"].items()},
        "error_detection": error_detection,
        "saliency_contrastive": {f"{g:+.2f}": _summary(v) for g, v in sal_sweep.items()},
        "decoders": {k: _summary(v) for k, v in decoders.items()},
    }
