"""GazeFollow and secondary-dataset evaluation metrics: AUC, L2, and in/out AP."""

import numpy as np
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score


def gazefollow_auc(heatmap, gt_gazex, gt_gazey, height, width):
    """Compute ROC AUC on the original image grid against human annotations."""
    target_map = np.zeros((height, width), dtype=np.uint8)
    for gx, gy in zip(gt_gazex, gt_gazey, strict=True):
        if gx >= 0:
            x = min(int(gx * float(width)), width - 1)
            y = min(int(gy * float(height)), height - 1)
            target_map[y, x] = 1
    resized = F.interpolate(
        heatmap.detach().float().unsqueeze(0).unsqueeze(0),
        size=(height, width),
        mode="bilinear",
    ).squeeze()
    return float(roc_auc_score(target_map.ravel(), resized.cpu().numpy().ravel()))


def gazefollow_l2(heatmap, gt_gazex, gt_gazey):
    """Compute Avg L2 (to mean annotation) and Min L2 (to closest annotation)."""
    h, w = heatmap.shape[0], heatmap.shape[1]
    argmax = int(heatmap.detach().flatten().argmax().item())
    pred_y, pred_x = divmod(argmax, w)
    pred_x = pred_x / float(w)
    pred_y = pred_y / float(h)

    gx = np.asarray(gt_gazex, dtype=np.float64)
    gy = np.asarray(gt_gazey, dtype=np.float64)
    avg_l2 = float(np.sqrt((pred_x - gx.mean()) ** 2 + (pred_y - gy.mean()) ** 2))
    min_l2 = float(np.sqrt((pred_x - gx) ** 2 + (pred_y - gy) ** 2).min())
    return avg_l2, min_l2


def vat_auc(heatmap, gt_gazex, gt_gazey, sigma=3):
    """Compute 64x64 ROC AUC using the VideoAttentionTarget rectangular tolerance mask."""
    res = 64
    if tuple(heatmap.shape[:2]) != (res, res):
        raise ValueError(f"Expected 64x64 heatmap, got {tuple(heatmap.shape[:2])}")
    gx = min(max(float(gt_gazex), 0.0), 1.0) * res
    gy = min(max(float(gt_gazey), 0.0), 1.0) * res
    ul_x = max(0, int(gx - 3 * sigma))
    ul_y = max(0, int(gy - 3 * sigma))
    br_x = min(int(gx + 3 * sigma + 1), res - 1)
    br_y = min(int(gy + 3 * sigma + 1), res - 1)
    target_map = np.zeros((res, res), dtype=np.uint8)
    target_map[ul_y:br_y, ul_x:br_x] = 1
    return float(roc_auc_score(target_map.ravel(), heatmap.detach().float().cpu().numpy().ravel()))


def vat_l2(heatmap, gt_gazex, gt_gazey):
    """Compute L2 distance between 64x64 heatmap argmax and a single normalized gaze point."""
    h, w = heatmap.shape[0], heatmap.shape[1]
    argmax = int(heatmap.detach().flatten().argmax().item())
    pred_y, pred_x = divmod(argmax, w)
    pred_x = pred_x / float(w)
    pred_y = pred_y / float(h)
    return float(np.sqrt((pred_x - float(gt_gazex)) ** 2 + (pred_y - float(gt_gazey)) ** 2))


def inout_ap(gt_inout, pred_inout):
    """Compute Average Precision for in-frame vs out-of-frame gaze classification."""
    return float(average_precision_score(gt_inout, pred_inout))
