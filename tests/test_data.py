import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from gazelle.data import (
    GazeFollowTestDataset,
    GazeFollowTrainDataset,
    get_heatmap,
    horiz_flip,
    preprocess_gazefollow,
    random_bbox_jitter,
    random_crop,
)


def test_get_heatmap_peaks_at_target():
    hm = get_heatmap(0.5, 0.25, height=64, width=64, sigma=3)
    assert hm.shape == (64, 64)
    assert hm.max().item() == pytest.approx(1.0, abs=1e-6)
    y, x = divmod(int(hm.argmax().item()), 64)
    assert (x, y) == (32, 16)


def test_get_heatmap_out_of_frame_is_zeros():
    hm = get_heatmap(-1.0, -1.0, height=64, width=64)
    assert torch.count_nonzero(hm).item() == 0


def test_horiz_flip_mirrors_bbox_and_gaze():
    img = Image.new("RGB", (100, 80))
    bbox = [10.0, 20.0, 30.0, 40.0]
    img2, bbox2, gx2, gy2 = horiz_flip(img, bbox, [25.0], [50.0], inout=1)
    assert img2.size == (100, 80)
    assert bbox2 == [70.0, 20.0, 90.0, 40.0]
    assert gx2 == [75.0]
    assert gy2 == [50.0]


def test_random_crop_preserves_bbox_and_gaze():
    random.seed(42)
    img = Image.new("RGB", (200, 150))
    bbox = [40.0, 30.0, 80.0, 70.0]
    gx, gy = [120.0], [100.0]
    for _ in range(20):
        img2, bbox2, gx2, gy2 = random_crop(img, bbox, gx, gy, inout=1)
        w, h = img2.size
        assert 0 <= bbox2[0] < bbox2[2] <= w
        assert 0 <= bbox2[1] < bbox2[3] <= h
        assert 0 <= gx2[0] <= w
        assert 0 <= gy2[0] <= h


def test_random_bbox_jitter_stays_in_bounds():
    np.random.seed(0)
    img = Image.new("RGB", (100, 100))
    for _ in range(50):
        b = random_bbox_jitter(img, [0.0, 0.0, 20.0, 20.0])
        assert 0.0 <= b[0] <= b[2] <= 100.0
        assert 0.0 <= b[1] <= b[3] <= 100.0


def test_preprocess_and_datasets_roundtrip(tmp_path: Path):
    img_dir = tmp_path / "train" / "00000001"
    img_dir.mkdir(parents=True)
    Image.new("RGB", (100, 80)).save(img_dir / "a.jpg")
    test_dir = tmp_path / "test2" / "00000001"
    test_dir.mkdir(parents=True)
    Image.new("RGB", (200, 100)).save(test_dir / "b.jpg")

    # Train: 1 valid in-frame row, 1 invalid inout=-1 row
    train_lines = [
        "train/00000001/a.jpg,0,0,0,0,0,0.2,0.3,0.75,0.5,10,16,30,32,1,src,meta\n",
        "train/00000001/a.jpg,1,0,0,0,0,0.5,0.5,0.1,0.1,40,10,60,30,-1,src,meta\n",
    ]
    (tmp_path / "train_annotations_release.txt").write_text("".join(train_lines))

    # Test: 2 annotators for the same person (same eye_x)
    test_lines = [
        "test2/00000001/b.jpg,0,0,0,0,0,0.25,0.3,0.7,0.4,20,10,60,50,src,meta\n",
        "test2/00000001/b.jpg,0,0,0,0,0,0.25,0.3,0.8,0.5,20,10,60,50,src,meta\n",
    ]
    (tmp_path / "test_annotations_release.txt").write_text("".join(test_lines))

    preprocess_gazefollow(tmp_path)

    train_json = json.loads((tmp_path / "train_preprocessed.json").read_text())
    test_json = json.loads((tmp_path / "test_preprocessed.json").read_text())
    assert len(train_json) == 1
    assert len(train_json[0]["heads"]) == 1
    assert len(test_json) == 1
    assert len(test_json[0]["heads"]) == 1
    assert test_json[0]["heads"][0]["gazex_norm"] == [0.7, 0.8]

    def identity(_im):
        return torch.zeros(3, 16, 16)
    train_ds = GazeFollowTrainDataset(tmp_path, transform=identity, augment=False)
    assert len(train_ds) == 1
    img_t, bbox_n, _gx_n, _gy_n, _inout, h, w, hm = train_ds[0]
    assert img_t.shape == (3, 16, 16)
    assert bbox_n == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert hm.shape == (64, 64)

    test_ds = GazeFollowTestDataset(tmp_path, transform=identity)
    assert len(test_ds) == 1
    img_t, bboxes, gxs, _gys, h, w = test_ds[0]
    assert len(bboxes) == 1
    assert gxs == [[0.7, 0.8]]
    assert (h, w) == (100, 200)
