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
    GazeTrainDataset,
    SecondaryEvalDataset,
    get_heatmap,
    horiz_flip,
    preprocess_childplay,
    preprocess_gazefollow,
    preprocess_gooreal,
    preprocess_vat,
    random_bbox_jitter,
    random_crop,
    smooth_track,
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


def test_smooth_track_preserves_length_and_constant_signal():
    vals = np.full(15, 42.0)
    smoothed = smooth_track(vals, window_size=11)
    assert smoothed.shape == (15,)
    assert np.allclose(smoothed, 42.0)


def test_preprocess_and_datasets_vat_roundtrip(tmp_path: Path):
    img_dir = tmp_path / "images" / "showA" / "clip1"
    img_dir.mkdir(parents=True)
    for name in ("0001.jpg", "0002.jpg", "0003.jpg"):
        Image.new("RGB", (200, 100)).save(img_dir / name)

    for split in ("train", "test"):
        ann_dir = tmp_path / "annotations" / split / "showA" / "clip1"
        ann_dir.mkdir(parents=True)
        # Person 1 present in all 3 frames (frame 2 out of frame, frame 3 negative y clamped to 0)
        (ann_dir / "p1.txt").write_text(
            "0001.jpg,20,10,60,50,100,50\n"
            "0002.jpg,20,10,60,50,-1,-1\n"
            "0003.jpg,20,10,60,50,150,-5\n",
            encoding="utf-8",
        )
        # Person 2 present only in frame 1
        (ann_dir / "p2.txt").write_text("0001.jpg,120,20,160,60,40,80\n", encoding="utf-8")

    preprocess_vat(tmp_path)
    train_seqs = json.loads((tmp_path / "train_preprocessed.json").read_text(encoding="utf-8"))
    assert len(train_seqs) == 1
    frames = train_seqs[0]["frames"]
    assert len(frames) == 3
    assert len(frames[0]["heads"]) == 2
    assert frames[1]["heads"][0]["inout"] == 0
    assert frames[2]["heads"][0]["inout"] == 1
    assert frames[2]["heads"][0]["gazey_norm"] == [0.0]

    def identity(_im):
        return torch.zeros(3, 16, 16)

    train_ds = GazeTrainDataset(
        tmp_path, transform=identity, split="train", sample_rate=2, in_frame_only=False, augment=False
    )
    # sample_rate=2 selects frames 0 (2 heads) and 2 (1 head) -> 3 head samples
    assert len(train_ds) == 3

    eval_ds = SecondaryEvalDataset(tmp_path, transform=identity, split="test", sample_rate=1)
    assert len(eval_ds) == 3
    img_t, bboxes, _gxs, _gys, inout, h, w = eval_ds[1]
    assert img_t.shape == (3, 16, 16)
    assert len(bboxes) == 1 and inout == [0]
    assert (h, w) == (100, 200)


def test_preprocess_and_datasets_childplay_roundtrip(tmp_path: Path):
    clip = "vid1_10-20"
    img_dir = tmp_path / "images" / clip
    img_dir.mkdir(parents=True)
    Image.new("RGB", (100, 80)).save(img_dir / "vid1_10.jpg")
    Image.new("RGB", (100, 80)).save(img_dir / "vid1_11.jpg")

    ann_dir = tmp_path / "annotations" / "test"
    ann_dir.mkdir(parents=True)
    (ann_dir / "clip.csv").write_text(
        "clip,frame,person_id,bbox_x,bbox_y,bbox_width,bbox_height,gaze_x,gaze_y,gaze_class\n"
        f"{clip},1,0,10,8,20,16,50,40,inside_visible\n"
        f"{clip},1,1,40,10,20,20,-1,-1,gaze_shift\n"
        f"{clip},2,0,20,16,20,16,-1,-1,outside_frame\n",
        encoding="utf-8",
    )

    preprocess_childplay(tmp_path)
    frames = json.loads((tmp_path / "test_preprocessed.json").read_text(encoding="utf-8"))
    assert len(frames) == 2
    assert len(frames[0]["heads"]) == 1
    assert frames[0]["heads"][0]["inout"] == 1
    assert frames[0]["heads"][0]["gazex_norm"] == [0.5]
    assert frames[1]["heads"][0]["inout"] == 0

    eval_ds = SecondaryEvalDataset(tmp_path, transform=lambda _im: torch.zeros(3, 16, 16), split="test")
    assert len(eval_ds) == 2
    assert eval_ds[0][4] == [1]
    assert eval_ds[1][4] == [0]


def test_preprocess_gooreal_uses_640x480_reference_normalization(tmp_path: Path):
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True)
    Image.new("RGB", (1920, 1080)).save(img_dir / "00000.jpg")

    records = [
        {
            "path": "images/00000.jpg",
            "split": "test",
            "width": 1920,
            "height": 1080,
            "bboxes": "[[10.0, 20.0, 50.0, 60.0], [320.0, 120.0, 384.0, 240.0]]",
            "labels": "[5, 25]",
            "gaze_cx": 160,
            "gaze_cy": 240,
            "hx": 352,
            "hy": 180,
        },
        {
            "path": "images/00000.jpg",
            "split": "oneshot",
            "width": 1920,
            "height": 1080,
            "bboxes": "[[320.0, 120.0, 384.0, 240.0]]",
            "labels": "[25]",
            "gaze_cx": 160,
            "gaze_cy": 240,
            "hx": 352,
            "hy": 180,
        },
    ]
    (tmp_path / "gooreal_records.json").write_text(json.dumps(records), encoding="utf-8")

    preprocess_gooreal(tmp_path, split_filter="test")
    frames = json.loads((tmp_path / "test_preprocessed.json").read_text(encoding="utf-8"))
    assert len(frames) == 1
    head = frames[0]["heads"][0]
    assert head["bbox_norm"] == pytest.approx([0.5, 0.25, 0.6, 0.5])
    assert head["gazex_norm"] == pytest.approx([0.25])
    assert head["gazey_norm"] == pytest.approx([0.5])
    assert head["inout"] == 1
