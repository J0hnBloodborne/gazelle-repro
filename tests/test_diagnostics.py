"""Unit tests for Gaze-LLE diagnostics and temporal UWTF filtering."""

import json

import numpy as np
import torch
from torch import nn

from gazelle.diagnostics import (
    audit_tiny_head_masks,
    batch_heatmap_uncertainty,
    decode_gaze_point,
    decode_gaze_points_batch,
    fast_gazefollow_auc,
    forward_logits,
)
from gazelle.metrics import gazefollow_auc, vat_auc
from gazelle.model import GazeLLE
from gazelle.temporal import (
    fast_vat_auc_batch,
    filter_track_causal,
    filter_track_window,
)


def _gauss_2d(h, w, cx, cy, sigma):
    yy = np.arange(h, dtype=np.float64)[:, None]
    xx = np.arange(w, dtype=np.float64)[None, :]
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2))


def test_fast_vat_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    hms = rng.random((10, 64, 64), dtype=np.float64)
    gt = np.array(
        [
            [0.0, 0.0],
            [0.5, 0.5],
            [1.0, 1.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.5, 0.0],
            [0.0, 0.5],
            [1.0, 0.5],
            [0.5, 1.0],
            [0.25, 0.75],
        ],
        dtype=np.float64,
    )
    fast = fast_vat_auc_batch(hms, gt, sigma=3)
    slow = np.array(
        [vat_auc(torch.from_numpy(hms[i]), float(gt[i, 0]), float(gt[i, 1]), sigma=3) for i in range(10)]
    )
    assert np.allclose(fast, slow, atol=1e-10, rtol=0.0)


def test_fast_gazefollow_auc_matches_sklearn():
    torch.manual_seed(7)
    hm = torch.rand(64, 64)
    gx = [0.1, 0.12, 0.12, 0.5, 0.99]
    gy = [0.2, 0.25, 0.25, 0.5, 0.99]
    a_fast = fast_gazefollow_auc(hm, gx, gy, 180, 240)
    a_slow = gazefollow_auc(hm, gx, gy, 180, 240)
    assert abs(a_fast - a_slow) < 1e-12


def test_heatmap_uncertainty_ordering():
    peaked = _gauss_2d(64, 64, 32.0, 32.0, 2.0)
    bimodal = 0.5 * (_gauss_2d(64, 64, 10.0, 10.0, 8.0) + _gauss_2d(64, 64, 54.0, 54.0, 8.0))
    out = batch_heatmap_uncertainty(np.stack([peaked, bimodal], axis=0))
    for key in ("entropy", "spatial_var", "neg_peak"):
        assert float(out[key][0]) < float(out[key][1]), key


def test_local_softargmax_subpixel_accuracy():
    h = w = 64
    cx, cy = 20.4, 35.7
    hm = _gauss_2d(h, w, cx, cy, 2.0)
    pred_soft = np.array(decode_gaze_point(hm, mode="local_softargmax", radius=3))
    pred_arg = np.array(decode_gaze_point(hm, mode="argmax"))
    target = np.array([cx / w, cy / h])
    assert np.linalg.norm(pred_soft - target) < np.linalg.norm(pred_arg - target)


class _FakeBackbone(nn.Module):
    def __init__(self, embed_dim=32, out_hw=(32, 32)):
        super().__init__()
        self.embed_dim = embed_dim
        self.out_hw = out_hw
        self.register_buffer("_feat", torch.randn(1, embed_dim, *out_hw))

    def get_out_size(self, in_size):
        return self.out_hw

    def forward(self, x):
        return self._feat.expand(x.shape[0], -1, -1, -1).to(x.dtype)


def test_forward_logits_matches_model_forward():
    torch.manual_seed(1)
    model = GazeLLE(_FakeBackbone(), dim=32, num_layers=1, inout=True)
    model.eval()
    images = torch.randn(1, 3, 64, 64)
    bboxes = [[(0.501, 0.501, 0.502, 0.502)]]
    hm_logits, io_logits = forward_logits(model, images, bboxes)
    hm_ref, io_ref = model(images, bboxes, return_inout=True)
    assert torch.allclose(torch.sigmoid(hm_logits), hm_ref[0], atol=1e-5, rtol=0.0)
    assert torch.allclose(torch.sigmoid(io_logits), io_ref[0], atol=1e-5, rtol=0.0)

    out_min, _ = forward_logits(model, images, bboxes, min_one_cell=True)
    out_noh, _ = forward_logits(model, images, bboxes, disable_head_prompt=True)
    assert not torch.allclose(out_min, out_noh, atol=1e-6, rtol=0.0)


def test_audit_tiny_head_masks_counts_zero_cells(tmp_path):
    data = [
        {
            "path": "a.jpg",
            "heads": [
                {"bbox_norm": [0.501, 0.501, 0.502, 0.502]},  # collapses on 32x32 and 28x28
                {"bbox_norm": [0.2, 0.2, 0.5, 0.5]},
            ],
        }
    ]
    p = tmp_path / "test.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    res = audit_tiny_head_masks(p, "gazefollow", grid_sizes=(32, 28))
    assert res["total_heads"] == 2
    assert res["grids"]["32"]["zero_mask_count"] == 1
    assert res["grids"]["28"]["zero_mask_count"] == 1


def test_uwtf_downweights_corrupted_blur_frame():
    h = w = 64
    # Sharp peak at (0.25, 0.25): logits range from -6 background to +4 peak
    sharp_logit = -6.0 + 10.0 * _gauss_2d(h, w, 16.0, 16.0, 2.0)
    # Corrupted uncertain frame: nearly flat high-entropy logits with slight bump at (0.85, 0.85)
    outlier_logit = -0.2 + 0.5 * _gauss_2d(h, w, 54.4, 54.4, 14.0)
    hms = np.repeat(sharp_logit[None, :, :], 9, axis=0).astype(np.float32)
    hms[4] = outlier_logit.astype(np.float32)
    io = np.full((9,), 4.0, dtype=np.float32)
    fidx = np.arange(9, dtype=np.int32)
    truth = np.array([0.25, 0.25])

    raw_pts = decode_gaze_points_batch(1.0 / (1.0 + np.exp(-hms)), mode="argmax")
    err_raw = float(np.linalg.norm(raw_pts[4] - truth))

    hm_uc, _ = filter_track_causal(hms, io, fidx, alpha=0.5, uncertainty="entropy", beta=8.0)
    hm_ec, _ = filter_track_causal(hms, io, fidx, alpha=0.5, uncertainty=None, beta=0.0)
    hm_uw, _ = filter_track_window(hms, io, fidx, window=7, uncertainty="entropy", beta=8.0)
    hm_ew, _ = filter_track_window(hms, io, fidx, window=7, uncertainty=None, beta=0.0)

    err_uc = float(np.linalg.norm(decode_gaze_points_batch(hm_uc)[4] - truth))
    err_ec = float(np.linalg.norm(decode_gaze_points_batch(hm_ec)[4] - truth))
    err_uw = float(np.linalg.norm(decode_gaze_points_batch(hm_uw)[4] - truth))
    err_ew = float(np.linalg.norm(decode_gaze_points_batch(hm_ew)[4] - truth))

    assert err_uc < err_raw and err_uc <= err_ec
    assert err_uw < err_raw and err_uw <= err_ew


def test_temporal_resets_across_frame_gaps():
    h = w = 64
    a = (-6.0 + 10.0 * _gauss_2d(h, w, 12.8, 12.8, 2.0)).astype(np.float32)
    b = (-6.0 + 10.0 * _gauss_2d(h, w, 51.2, 51.2, 2.0)).astype(np.float32)
    hms = np.stack([a, a, a, b, b], axis=0)
    fidx = np.array([0, 1, 2, 20, 21], dtype=np.int32)
    io = np.full((5,), 4.0, dtype=np.float32)
    pb = np.array([0.8, 0.8])
    for fn in (filter_track_causal, filter_track_window):
        hm_out, _ = fn(hms, io, fidx, max_gap=5)
        pt = decode_gaze_points_batch(hm_out)[3]
        assert float(np.linalg.norm(pt - pb)) < 0.05
