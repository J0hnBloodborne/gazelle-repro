"""Video track extraction, error diagnostics, and uncertainty-weighted temporal gaze filtering."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from gazelle.diagnostics import (
    batch_heatmap_uncertainty,
    binary_entropy,
    decode_gaze_points_batch,
    forward_logits,
)


def _box_iou(a, b) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def assign_track_ids(
    prev_boxes: list[list[float]],
    prev_ids: list[int],
    cur_boxes: list[list[float]],
    next_id: int,
    iou_threshold: float = 0.25,
) -> tuple[list[int], int]:
    """Match current boxes to previous boxes by greedy IoU for stable track IDs."""
    if not cur_boxes:
        return [], next_id
    assigned = [-1] * len(cur_boxes)
    if prev_boxes:
        pairs = []
        for ci, cb in enumerate(cur_boxes):
            for pi, pb in enumerate(prev_boxes):
                iou = _box_iou(cb, pb)
                if iou >= iou_threshold:
                    pairs.append((iou, ci, pi))
        pairs.sort(reverse=True)
        used_c, used_p = set(), set()
        for _iou, ci, pi in pairs:
            if ci in used_c or pi in used_p:
                continue
            assigned[ci] = prev_ids[pi]
            used_c.add(ci)
            used_p.add(pi)
    for ci, tid in enumerate(assigned):
        if tid == -1:
            assigned[ci] = next_id
            next_id += 1
    return assigned, next_id


def _sigmoid(x: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(x, dtype=np.float32), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-arr))).astype(np.float32)


def _autocast(device: torch.device, dtype):
    if dtype is not None and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=dtype)
    return nullcontext()


def _parse_frame_num(rel_path: str, fallback: int) -> int:
    m = re.search(r"(\d+)$", Path(rel_path).stem)
    return int(m.group(1)) if m else fallback


def fast_vat_auc_batch(
    heatmaps: np.ndarray, gt_gaze: np.ndarray, sigma: int = 3
) -> np.ndarray:
    """Exact fast NumPy/SciPy match to gazelle.metrics.vat_auc over (N, 64, 64) heatmaps."""
    hm = np.asarray(heatmaps, dtype=np.float64)
    gt = np.asarray(gt_gaze, dtype=np.float64)
    n, res, _ = hm.shape
    if res != 64:
        raise ValueError(f"Expected 64x64 heatmaps, got {hm.shape[1:]}")
    aucs = np.empty(n, dtype=np.float64)
    total = float(res * res)
    for i in range(n):
        gx = min(max(float(gt[i, 0]), 0.0), 1.0) * res
        gy = min(max(float(gt[i, 1]), 0.0), 1.0) * res
        ul_x = max(0, int(gx - 3 * sigma))
        ul_y = max(0, int(gy - 3 * sigma))
        br_x = min(int(gx + 3 * sigma + 1), res - 1)
        br_y = min(int(gy + 3 * sigma + 1), res - 1)
        ranks = rankdata(hm[i].ravel(), method="average").reshape(res, res)
        pos_ranks = ranks[ul_y:br_y, ul_x:br_x]
        n_pos = float(pos_ranks.size)
        n_neg = total - n_pos
        aucs[i] = (float(pos_ranks.sum()) - n_pos * (n_pos + 1.0) * 0.5) / (n_pos * n_neg)
    return aucs


def _load_video_clips(data_dir: Path, dataset: str, split: str) -> list[tuple[str, list[dict]]]:
    dset = dataset.lower()
    raw = json.loads((data_dir / f"{split}_preprocessed.json").read_text(encoding="utf-8"))
    if dset == "vat":
        clips = []
        for seq in raw:
            frames = sorted(
                seq["frames"], key=lambda fr: (_parse_frame_num(fr["path"], 0), fr["path"])
            )
            clips.append((seq["path"], frames))
        return clips
    if dset == "childplay":
        by_clip: dict[str, list[dict]] = defaultdict(list)
        for fr in raw:
            clip_key = Path(fr["path"]).parent.as_posix()
            by_clip[clip_key].append(fr)
        clips = []
        for clip_key in sorted(by_clip):
            frames = sorted(
                by_clip[clip_key], key=lambda fr: (_parse_frame_num(fr["path"], 0), fr["path"])
            )
            clips.append((clip_key, frames))
        return clips
    raise ValueError(f"Unsupported video dataset: {dataset}")


def extract_video_tracks(
    model,
    data_dir: str | Path,
    dataset: str,
    split: str,
    transform,
    device,
    amp_dtype=None,
    batch_size: int = 16,
    iou_thresh: float = 0.3,
    show_progress: bool = True,
) -> list[dict]:
    """Run GazeLLE across video clips and group logits by IoU-tracked person."""
    root = Path(data_dir)
    dev = torch.device(device)
    clips = _load_video_clips(root, dataset, split)
    was_training = model.training
    model.eval()
    tracks: list[dict] = []

    iterator = tqdm(clips, desc=f"Extract {dataset} tracks", leave=False) if show_progress else clips
    try:
        with torch.inference_mode():
            for clip_name, frames in iterator:
                prev_boxes: list[list[float]] = []
                prev_ids: list[int] = []
                next_tid = 1
                per_track: dict[int, dict[str, list]] = defaultdict(
                    lambda: {
                        "frame_idx": [],
                        "hm_logits": [],
                        "io_logits": [],
                        "gt_gaze": [],
                        "gt_inout": [],
                    }
                )
                for start in range(0, len(frames), batch_size):
                    chunk = frames[start : start + batch_size]
                    imgs = []
                    bboxes = []
                    chunk_tids = []
                    chunk_fnums = []
                    for offset, fr in enumerate(chunk):
                        with Image.open(root / fr["path"]) as im:
                            imgs.append(transform(im.convert("RGB")))
                        f_boxes = [list(h["bbox_norm"]) for h in fr["heads"]]
                        bboxes.append(f_boxes)
                        tids, next_tid = assign_track_ids(
                            prev_boxes, prev_ids, f_boxes, next_tid, iou_threshold=iou_thresh
                        )
                        prev_boxes, prev_ids = f_boxes, tids
                        chunk_tids.append(tids)
                        chunk_fnums.append(_parse_frame_num(fr["path"], start + offset))

                    counts = [len(b) for b in bboxes]
                    if sum(counts) == 0:
                        continue
                    img_tensor = torch.stack(imgs, dim=0).to(dev, non_blocking=True)
                    with _autocast(dev, amp_dtype):
                        hm_logits, io_logits = forward_logits(model, img_tensor, bboxes)

                    hm_split = [
                        t.numpy() for t in torch.split(hm_logits.to(torch.float16).cpu(), counts, dim=0)
                    ]
                    io_split = (
                        [t.numpy() for t in torch.split(io_logits.float().cpu(), counts, dim=0)]
                        if io_logits is not None
                        else None
                    )
                    for i, fr in enumerate(chunk):
                        fnum = chunk_fnums[i]
                        for j, head in enumerate(fr["heads"]):
                            tid = chunk_tids[i][j]
                            rec = per_track[tid]
                            rec["frame_idx"].append(fnum)
                            rec["hm_logits"].append(hm_split[i][j])
                            if io_split is not None:
                                rec["io_logits"].append(float(io_split[i][j]))
                            rec["gt_gaze"].append(
                                [float(head["gazex_norm"][0]), float(head["gazey_norm"][0])]
                            )
                            rec["gt_inout"].append(int(head["inout"]))

                for tid in sorted(per_track):
                    rec = per_track[tid]
                    tracks.append(
                        {
                            "clip": clip_name,
                            "track_id": tid,
                            "frame_idx": np.asarray(rec["frame_idx"], dtype=np.int32),
                            "hm_logits": np.stack(rec["hm_logits"], axis=0).astype(np.float16),
                            "io_logits": np.asarray(rec["io_logits"], dtype=np.float32)
                            if rec["io_logits"]
                            else None,
                            "gt_gaze": np.asarray(rec["gt_gaze"], dtype=np.float32),
                            "gt_inout": np.asarray(rec["gt_inout"], dtype=np.int8),
                        }
                    )
    finally:
        model.train(was_training)
    return tracks


def filter_track_causal(
    hm_logits: np.ndarray,
    io_logits: np.ndarray | None,
    frame_idx: np.ndarray,
    *,
    alpha: float = 0.5,
    space: str = "logit",
    uncertainty: str | None = None,
    beta: float = 0.0,
    max_gap: int = 5,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Online causal precision-weighted EMA filter over a single person's video track."""
    hl = np.asarray(hm_logits, dtype=np.float32)
    fi = np.asarray(frame_idx, dtype=np.int64)
    t_len = hl.shape[0]
    raw_probs = _sigmoid(hl)
    use_u = uncertainty is not None and beta > 0.0
    if use_u:
        u = np.asarray(batch_heatmap_uncertainty(raw_probs)[uncertainty], dtype=np.float32)
    else:
        u = np.zeros(t_len, dtype=np.float32)

    has_io = io_logits is not None
    raw_io = _sigmoid(np.asarray(io_logits, dtype=np.float32)) if has_io else None

    x = hl if space == "logit" else raw_probs
    x_io = (
        (np.asarray(io_logits, dtype=np.float32) if space == "logit" else raw_io)
        if has_io
        else None
    )
    out = np.empty_like(x)
    out_io = np.empty(t_len, dtype=np.float32) if has_io else None
    w_acc = 0.0
    s_acc = None
    s_io_acc = 0.0

    for t in range(t_len):
        start = t == 0 or (fi[t] - fi[t - 1]) > max_gap
        w_t = float(np.exp(-beta * u[t])) if use_u else 1.0
        if start:
            w_acc = w_t
            s_acc = w_t * x[t]
        else:
            w_acc = (1.0 - alpha) * w_acc + alpha * w_t
            s_acc = (1.0 - alpha) * s_acc + alpha * w_t * x[t]
        out[t] = s_acc / max(w_acc, 1e-12)
        if has_io:
            # Uniform EMA on inout preserves crisp In/Out transitions without boundary lag.
            if start:
                s_io_acc = float(x_io[t])
            else:
                s_io_acc = (1.0 - alpha) * s_io_acc + alpha * float(x_io[t])
            out_io[t] = s_io_acc

    hm_probs = _sigmoid(out) if space == "logit" else out.astype(np.float32)
    io_probs = (
        None
        if not has_io
        else (_sigmoid(out_io) if space == "logit" else out_io.astype(np.float32))
    )
    return hm_probs.astype(np.float32), io_probs


def filter_track_window(
    hm_logits: np.ndarray,
    io_logits: np.ndarray | None,
    frame_idx: np.ndarray,
    *,
    window: int = 7,
    space: str = "logit",
    uncertainty: str | None = None,
    beta: float = 0.0,
    sigma_t: float | None = None,
    max_gap: int = 5,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Bidirectional sliding-window precision-weighted filter for offline video clips."""
    hl = np.asarray(hm_logits, dtype=np.float32)
    fi = np.asarray(frame_idx, dtype=np.int64)
    t_len = hl.shape[0]
    raw_probs = _sigmoid(hl)
    use_u = uncertainty is not None and beta > 0.0
    if use_u:
        u = np.asarray(batch_heatmap_uncertainty(raw_probs)[uncertainty], dtype=np.float32)
    else:
        u = np.zeros(t_len, dtype=np.float32)

    has_io = io_logits is not None
    raw_io = _sigmoid(np.asarray(io_logits, dtype=np.float32)) if has_io else None

    x = hl if space == "logit" else raw_probs
    x_io = (
        (np.asarray(io_logits, dtype=np.float32) if space == "logit" else raw_io)
        if has_io
        else None
    )
    wk = np.exp(-beta * u).astype(np.float32) if use_u else np.ones(t_len, dtype=np.float32)
    rad = window // 2
    sig = sigma_t if sigma_t is not None else max(1.0, rad / 1.5)

    bounds = []
    s0 = 0
    for t in range(1, t_len):
        if (fi[t] - fi[t - 1]) > max_gap:
            bounds.append((s0, t - 1))
            s0 = t
    bounds.append((s0, t_len - 1))

    seg_start = np.empty(t_len, dtype=np.int64)
    seg_end = np.empty(t_len, dtype=np.int64)
    for a, b in bounds:
        seg_start[a : b + 1] = a
        seg_end[a : b + 1] = b

    out = np.empty_like(x)
    out_io = np.empty(t_len, dtype=np.float32) if has_io else None
    for t in range(t_len):
        lo = max(int(seg_start[t]), t - rad)
        hi = min(int(seg_end[t]), t + rad)
        ks = np.arange(lo, hi + 1)
        g = np.exp(-0.5 * ((ks - t) / sig) ** 2).astype(np.float32)
        w = g * wk[ks]
        out[t] = np.tensordot(w, x[ks], axes=(0, 0)) / max(float(w.sum()), 1e-12)
        if has_io:
            # Uniform Gaussian temporal kernel on inout avoids boundary transition lag.
            out_io[t] = float(np.dot(g, x_io[ks])) / max(float(g.sum()), 1e-12)

    hm_probs = _sigmoid(out) if space == "logit" else out.astype(np.float32)
    io_probs = (
        None
        if not has_io
        else (_sigmoid(out_io) if space == "logit" else out_io.astype(np.float32))
    )
    return hm_probs.astype(np.float32), io_probs


def evaluate_filtered_tracks(
    tracks: list[dict],
    filtered: list[tuple[np.ndarray, np.ndarray | None]],
    decode_mode: str = "argmax",
    radius: int = 3,
    max_gap: int = 5,
) -> dict:
    """Score filtered track heatmaps on AUC, L2, Inout AP, gaze jitter, and inout flip rate."""
    auc_vals = []
    l2_vals = []
    jit_vals = []
    io_vals = []
    lab_vals = []
    flip_n = 0
    flip_d = 0

    for trk, (hm_probs, io_probs) in zip(tracks, filtered, strict=True):
        hm = np.asarray(hm_probs, dtype=np.float32)
        gt = np.asarray(trk["gt_gaze"], dtype=np.float64)
        gi = np.asarray(trk["gt_inout"], dtype=np.int64)
        fi = np.asarray(trk["frame_idx"], dtype=np.int64)
        pts = decode_gaze_points_batch(hm, mode=decode_mode, radius=radius)

        in_mask = gi == 1
        if in_mask.any():
            auc_vals.append(fast_vat_auc_batch(hm[in_mask], gt[in_mask]))
            l2_vals.append(np.linalg.norm(pts[in_mask] - gt[in_mask], axis=1))

        if hm.shape[0] > 1:
            adj = (fi[1:] - fi[:-1]) <= max_gap
            in_pair = adj & (gi[1:] == 1) & (gi[:-1] == 1)
            if in_pair.any():
                jit_vals.append(np.linalg.norm(pts[1:][in_pair] - pts[:-1][in_pair], axis=1))

        if io_probs is not None:
            ip = np.asarray(io_probs, dtype=np.float64)
            io_vals.append(ip)
            lab_vals.append(gi)
            if ip.shape[0] > 1:
                adj = (fi[1:] - fi[:-1]) <= max_gap
                flip_d += int(adj.sum())
                flip_n += int(((ip[1:] >= 0.5) != (ip[:-1] >= 0.5))[adj].sum())

    auc = float(np.concatenate(auc_vals).mean()) if auc_vals else None
    l2 = float(np.concatenate(l2_vals).mean()) if l2_vals else None
    jitter = float(np.concatenate(jit_vals).mean()) if jit_vals else None
    inout_ap = None
    if io_vals:
        labs = np.concatenate(lab_vals)
        scs = np.concatenate(io_vals)
        if 0 < int(labs.sum()) < labs.size:
            inout_ap = float(average_precision_score(labs, scs))
    flip_rate = float(flip_n / flip_d) if flip_d else None
    return {
        "auc": round(auc, 5) if auc is not None else None,
        "l2": round(l2, 5) if l2 is not None else None,
        "inout_ap": round(inout_ap, 5) if inout_ap is not None else None,
        "gaze_jitter": round(jitter, 5) if jitter is not None else None,
        "inout_flip_rate": round(flip_rate, 5) if flip_rate is not None else None,
    }


def diagnose_and_sweep_video_tracks(tracks: list[dict]) -> dict:
    """Compute uncertainty error-detection AUROCs and sweep temporal filter configs."""
    unc_names = ("neg_peak", "entropy", "spatial_var")
    per_frame_u = {k: [] for k in unc_names}
    l2_frames = []
    io_feat = {k: [] for k in ("inout_entropy", "entropy", "spatial_var", "neg_peak")}
    mistakes = []
    total_frames = 0
    total_in_frame = 0

    for trk in tracks:
        hl = np.asarray(trk["hm_logits"], dtype=np.float32)
        gi = np.asarray(trk["gt_inout"], dtype=np.int64)
        gt = np.asarray(trk["gt_gaze"], dtype=np.float64)
        total_frames += hl.shape[0]
        total_in_frame += int((gi == 1).sum())
        rp = _sigmoid(hl)
        unc = batch_heatmap_uncertainty(rp)
        pts = decode_gaze_points_batch(rp, mode="argmax")
        l2 = np.linalg.norm(pts - gt, axis=1)
        m = gi == 1
        for k in unc_names:
            per_frame_u[k].append(unc[k][m])
        l2_frames.append(l2[m])
        il = trk.get("io_logits")
        if il is not None:
            iop = _sigmoid(np.asarray(il, dtype=np.float32))
            io_feat["inout_entropy"].append(binary_entropy(iop))
            for k in unc_names:
                io_feat[k].append(unc[k])
            mistakes.append(((iop >= 0.5).astype(np.int64) != gi).astype(np.int64))

    l2_all = np.concatenate(l2_frames) if l2_frames else np.zeros(0)
    err_det = {}
    for thr in (0.20, 0.25):
        y = (l2_all > thr).astype(np.int64)
        entry = {}
        if y.size and 0 < int(y.sum()) < y.size:
            for k in unc_names:
                x = np.concatenate(per_frame_u[k])
                entry[k] = {
                    "auroc": round(float(roc_auc_score(y, x)), 4),
                    "spearman_l2": round(float(spearmanr(x, l2_all).statistic), 4),
                    "positives": int(y.sum()),
                    "n": int(y.size),
                }
        err_det[f"l2_gt_{thr:.2f}"] = entry

    inout_det = {}
    if mistakes:
        md = np.concatenate(mistakes)
        if 0 < int(md.sum()) < md.size:
            for k, vals in io_feat.items():
                x = np.concatenate(vals)
                inout_det[k] = {
                    "auroc": round(float(roc_auc_score(md, x)), 4),
                    "mistakes": int(md.sum()),
                    "n": int(md.size),
                }
    err_det["inout_mistake"] = inout_det

    configs = [
        ("raw", {"kind": "raw", "decode_mode": "argmax"}),
        ("raw_softargmax_r3", {"kind": "raw", "decode_mode": "local_softargmax", "radius": 3}),
    ]
    for sp in ("logit", "prob"):
        for a in (0.3, 0.5, 0.7):
            configs.append(
                (f"causal_uniform_{sp}_a{a}", {"kind": "causal", "space": sp, "alpha": a})
            )
    for u in unc_names:
        for b in (3.0, 8.0):
            configs.append(
                (
                    f"causal_uwtf_{u}_b{int(b)}",
                    {"kind": "causal", "space": "logit", "alpha": 0.4, "uncertainty": u, "beta": b},
                )
            )
    for sp in ("logit", "prob"):
        for w in (3, 5, 7, 11):
            configs.append(
                (f"window_uniform_{sp}_w{w}", {"kind": "window", "space": sp, "window": w})
            )
    for w in (5, 7, 11):
        for u in unc_names:
            for b in (3.0, 8.0):
                configs.append(
                    (
                        f"window_uwtf_w{w}_{u}_b{int(b)}",
                        {
                            "kind": "window",
                            "space": "logit",
                            "window": w,
                            "uncertainty": u,
                            "beta": b,
                        },
                    )
                )

    def _run_cfg(cfg):
        out = []
        for trk in tracks:
            hl, fi, il = trk["hm_logits"], trk["frame_idx"], trk.get("io_logits")
            if cfg["kind"] == "raw":
                hm = _sigmoid(hl)
                io = None if il is None else _sigmoid(il)
            elif cfg["kind"] == "causal":
                hm, io = filter_track_causal(
                    hl,
                    il,
                    fi,
                    alpha=cfg["alpha"],
                    space=cfg["space"],
                    uncertainty=cfg.get("uncertainty"),
                    beta=cfg.get("beta", 0.0),
                )
            else:
                hm, io = filter_track_window(
                    hl,
                    il,
                    fi,
                    window=cfg["window"],
                    space=cfg["space"],
                    uncertainty=cfg.get("uncertainty"),
                    beta=cfg.get("beta", 0.0),
                )
            out.append((hm, io))
        return out

    sweep = {}
    causal_pool = []
    win_pool = []
    for name, cfg in configs:
        metrics = evaluate_filtered_tracks(
            tracks,
            _run_cfg(cfg),
            decode_mode=cfg.get("decode_mode", "argmax"),
            radius=cfg.get("radius", 3),
        )
        sweep[name] = metrics
        if cfg.get("uncertainty") is not None and metrics["l2"] is not None:
            (causal_pool if cfg["kind"] == "causal" else win_pool).append((metrics["l2"], name, cfg))

    if causal_pool:
        _, best_name, best_cfg = min(causal_pool, key=lambda x: x[0])
        sweep["best_causal_uwtf_soft_r3"] = {
            "source": best_name,
            **evaluate_filtered_tracks(
                tracks, _run_cfg(best_cfg), decode_mode="local_softargmax", radius=3
            ),
        }
    if win_pool:
        _, best_name, best_cfg = min(win_pool, key=lambda x: x[0])
        sweep["best_window_uwtf_soft_r3"] = {
            "source": best_name,
            **evaluate_filtered_tracks(
                tracks, _run_cfg(best_cfg), decode_mode="local_softargmax", radius=3
            ),
        }

    return {
        "num_tracks": len(tracks),
        "num_frames": total_frames,
        "num_in_frame": total_in_frame,
        "error_detection": err_det,
        "sweep": sweep,
    }
