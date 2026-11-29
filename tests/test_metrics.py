import math

import pytest
import torch

from gazelle.metrics import gazefollow_auc, gazefollow_l2, inout_ap, vat_auc, vat_l2


def test_l2_zero_when_peak_matches_single_annotation():
    heatmap = torch.zeros(64, 64)
    heatmap[16, 32] = 1.0  # y=16/64=0.25, x=32/64=0.50
    avg_l2, min_l2 = gazefollow_l2(heatmap, [0.5], [0.25])
    assert avg_l2 == pytest.approx(0.0, abs=1e-7)
    assert min_l2 == pytest.approx(0.0, abs=1e-7)


def test_l2_avg_and_min_across_multiple_annotators():
    heatmap = torch.zeros(64, 64)
    heatmap[32, 32] = 1.0  # (0.5, 0.5)
    # Two symmetric points around (0.5, 0.5) -> mean is (0.5, 0.5), each is 0.1 away
    avg_l2, min_l2 = gazefollow_l2(heatmap, [0.4, 0.6], [0.5, 0.5])
    assert avg_l2 == pytest.approx(0.0, abs=1e-7)
    assert min_l2 == pytest.approx(0.1, abs=1e-7)


def test_l2_known_offset_distance():
    heatmap = torch.zeros(64, 64)
    heatmap[0, 0] = 1.0  # (0.0, 0.0)
    avg_l2, min_l2 = gazefollow_l2(heatmap, [0.3], [0.4])
    assert avg_l2 == pytest.approx(0.5, abs=1e-7)
    assert min_l2 == pytest.approx(0.5, abs=1e-7)


def test_auc_one_when_peak_at_target():
    yy, xx = torch.meshgrid(
        torch.linspace(0, 1, 64), torch.linspace(0, 1, 64), indexing="ij"
    )
    heatmap = torch.exp(-((xx - 0.5) ** 2 + (yy - 0.25) ** 2) / (2 * 0.05**2))
    auc = gazefollow_auc(heatmap, [0.5], [0.25], height=128, width=128)
    assert auc > 0.99


def test_auc_uniform_heatmap_is_half():
    heatmap = torch.ones(64, 64) * 0.5
    auc = gazefollow_auc(heatmap, [0.25, 0.75], [0.5, 0.5], height=64, width=64)
    assert auc == pytest.approx(0.5, abs=1e-6)


def test_auc_clamps_boundary_coordinates_and_ignores_negative():
    heatmap = torch.zeros(64, 64)
    heatmap[63, 63] = 1.0
    auc = gazefollow_auc(heatmap, [-1.0, 1.0], [-1.0, 1.0], height=64, width=64)
    assert math.isfinite(auc)
    assert auc > 0.99


def test_vat_l2_zero_and_offset():
    hm = torch.zeros(64, 64)
    hm[16, 32] = 1.0  # (0.5, 0.25)
    assert vat_l2(hm, 0.5, 0.25) == pytest.approx(0.0, abs=1e-7)
    hm_origin = torch.zeros(64, 64)
    hm_origin[0, 0] = 1.0
    assert vat_l2(hm_origin, 0.3, 0.4) == pytest.approx(0.5, abs=1e-7)


def test_vat_auc_peak_uniform_and_boundary():
    yy, xx = torch.meshgrid(
        torch.linspace(0, 1, 64), torch.linspace(0, 1, 64), indexing="ij"
    )
    peak_hm = torch.exp(-((xx - 0.5) ** 2 + (yy - 0.25) ** 2) / (2 * 0.05**2))
    assert vat_auc(peak_hm, 0.5, 0.25) > 0.99

    uniform = torch.full((64, 64), 0.5)
    assert vat_auc(uniform, 0.5, 0.5) == pytest.approx(0.5, abs=1e-6)

    corner = torch.exp(-((xx - 1.0) ** 2 + (yy - 1.0) ** 2) / (2 * 0.05**2))
    auc_corner = vat_auc(corner, 1.0, 1.0)
    assert math.isfinite(auc_corner) and auc_corner > 0.99


def test_inout_ap_perfect_and_partial():
    assert inout_ap([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0, abs=1e-6)
    ap_low = inout_ap([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])
    assert 0.0 <= ap_low < 0.6
