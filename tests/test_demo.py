from pathlib import Path

import torch
from PIL import Image

from gazelle.demo import render_heatmap_overlay, render_multiperson_scene


def test_render_heatmap_overlay_returns_same_size_rgb():
    img = Image.new("RGB", (120, 80), color=(40, 60, 80))
    hm = torch.rand(64, 64)
    out = render_heatmap_overlay(img, hm, bbox=(0.1, 0.2, 0.3, 0.4))
    assert out.mode == "RGB"
    assert out.size == (120, 80)


def test_render_multiperson_scene_writes_png(tmp_path: Path):
    img = Image.new("RGB", (160, 120), color=(30, 30, 30))
    bboxes = [(0.1, 0.1, 0.3, 0.3), (0.6, 0.2, 0.8, 0.4)]
    heatmaps = torch.rand(2, 64, 64)
    out_path = tmp_path / "scene.png"
    render_multiperson_scene(img, bboxes, heatmaps, out_path)
    assert out_path.exists()
    assert out_path.stat().st_size > 0
