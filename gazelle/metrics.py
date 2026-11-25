"""GazeFollow evaluation metrics: AUC, Avg L2, and Min L2."""

import numpy as np
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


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
