import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from gazelle.data import collate_batch
from gazelle.engine import evaluate_gazefollow, evaluate_secondary, param_counts, perturb_bboxes
from gazelle.model import GazeLLE


class TinyBackbone(nn.Module):
    def __init__(self, embed_dim=32, patch_size=14):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        for p in self.parameters():
            p.requires_grad = False

    def get_out_size(self, in_size):
        return (in_size[0] // self.patch_size, in_size[1] // self.patch_size)

    def forward(self, x):
        return self.proj(x)


class SyntheticTestDataset(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, idx):
        img = torch.randn(3, 56, 56)
        bboxes = [(0.1, 0.1, 0.3, 0.3), (0.6, 0.6, 0.8, 0.8)]
        gx = [[0.7, 0.75], [0.2, 0.25]]
        gy = [[0.5, 0.55], [0.4, 0.45]]
        return img, bboxes, gx, gy, 64, 64


def test_param_counts_reports_frozen_backbone():
    model = GazeLLE(TinyBackbone(), dim=32, num_layers=1, in_size=(56, 56), out_size=(8, 8))
    counts = param_counts(model)
    assert counts["backbone_params"] > 0
    assert counts["trainable_params"] > 0
    assert counts["total_params"] == counts["backbone_params"] + counts["trainable_params"]


def test_perturb_bboxes_swap_cycles_boxes():
    import numpy as np

    boxes = [[(0.1, 0.1, 0.2, 0.2)], [(0.5, 0.5, 0.6, 0.6)]]
    swapped = perturb_bboxes(boxes, jitter=0.0, swap=True, rng=np.random.default_rng(0))
    assert swapped == [[(0.5, 0.5, 0.6, 0.6)], [(0.1, 0.1, 0.2, 0.2)]]


def test_evaluate_gazefollow_counts_all_heads():
    model = GazeLLE(TinyBackbone(), dim=32, num_layers=1, in_size=(56, 56), out_size=(8, 8))
    loader = DataLoader(SyntheticTestDataset(), batch_size=2, collate_fn=collate_batch)
    res = evaluate_gazefollow(model, loader, device=torch.device("cpu"), show_progress=False)
    assert res["num_images"] == 2
    assert res["num_heads"] == 4
    assert 0.0 <= res["auc"] <= 1.0
    assert res["min_l2"] <= res["avg_l2"] + 1e-7


class SyntheticSecondaryDataset(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, idx):
        img = torch.randn(3, 56, 56)
        bboxes = [(0.1, 0.1, 0.3, 0.3), (0.6, 0.6, 0.8, 0.8)]
        gx = [[0.7], [-1.0]]
        gy = [[0.5], [-1.0]]
        inout = [1, 0]
        return img, bboxes, gx, gy, inout, 64, 64


def test_evaluate_secondary_with_and_without_inout_head():
    loader = DataLoader(SyntheticSecondaryDataset(), batch_size=2, collate_fn=collate_batch)

    m_inout = GazeLLE(
        TinyBackbone(), dim=32, num_layers=1, in_size=(56, 56), out_size=(64, 64), inout=True
    )
    res_io = evaluate_secondary(m_inout, loader, device=torch.device("cpu"), show_progress=False)
    assert res_io["num_images"] == 2
    assert res_io["num_heads"] == 4
    assert res_io["num_in_frame"] == 2
    assert 0.0 <= res_io["auc"] <= 1.0
    assert res_io["l2"] >= 0.0
    assert 0.0 <= res_io["inout_ap"] <= 1.0

    m_base = GazeLLE(
        TinyBackbone(), dim=32, num_layers=1, in_size=(56, 56), out_size=(64, 64), inout=False
    )
    res_base = evaluate_secondary(m_base, loader, device=torch.device("cpu"), show_progress=False)
    assert res_base["inout_ap"] is None
    assert 0.0 <= res_base["auc"] <= 1.0
