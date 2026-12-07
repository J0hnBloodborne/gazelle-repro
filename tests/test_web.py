from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn

from gazelle.model import GazeLLE
from gazelle.web.inference import (
    InferenceEngine,
    assign_track_ids,
    decode_heatmap_b64,
    encode_heatmap_b64,
)
from gazelle.web.registry import ModelPreset, default_model_id, discover_models, discover_samples


def test_discover_models_returns_only_existing_checkpoints_in_order(tmp_path: Path):
    p1 = tmp_path / "runs/train/vitb_vat/epoch_02.pt"
    p2 = tmp_path / "runs/train/clip_vitb16_gazefollow/best.pt"
    p1.parent.mkdir(parents=True)
    p2.parent.mkdir(parents=True)
    p1.write_bytes(b"x")
    p2.write_bytes(b"x")

    models = discover_models(tmp_path)
    assert [m.id for m in models] == ["vitb_vat", "clip_vitb16"]
    assert models[0].featmap_size == (32, 32)
    assert models[0].inout is True
    assert models[1].featmap_size == (28, 28)
    assert models[1].inout is False
    assert default_model_id(models) == "vitb_vat"


def test_discover_models_falls_back_to_official_ckpts(tmp_path: Path):
    off = tmp_path / "runs/ckpts/gazelle_dinov2_vitb14_inout.pt"
    off.parent.mkdir(parents=True)
    off.write_bytes(b"x")

    models = discover_models(tmp_path)
    assert [m.id for m in models] == ["official_vitb_inout"]
    assert default_model_id(models) == "official_vitb_inout"


def test_discover_samples_skips_missing_files(tmp_path: Path):
    assert discover_samples(tmp_path) == []
    img = tmp_path / "runs/data/gazefollow/test2/00000000/00000286.jpg"
    img.parent.mkdir(parents=True)
    img.write_bytes(b"jpg")

    samples = discover_samples(tmp_path)
    assert len(samples) == 1
    assert samples[0].id == "scene_2p"
    assert samples[0].to_public_dict()["url"] == "/api/samples/scene_2p"


class _TinyBackbone(nn.Module):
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


def test_heatmap_b64_roundtrip_and_precision():
    hm = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    encoded = encode_heatmap_b64(hm)
    decoded = decode_heatmap_b64(encoded, size=64)
    assert decoded.shape == (64, 64)
    assert np.max(np.abs(decoded - hm)) <= (1.0 / 255.0) + 1e-6


def test_assign_track_ids_preserves_ids_and_allocates_new():
    prev_boxes = [[0.1, 0.1, 0.3, 0.3], [0.6, 0.2, 0.8, 0.4]]
    prev_ids = [0, 1]
    cur_boxes = [[0.62, 0.21, 0.81, 0.41], [0.2, 0.6, 0.4, 0.8]]
    ids, next_id = assign_track_ids(prev_boxes, prev_ids, cur_boxes, next_id=2)
    assert ids == [1, 2]
    assert next_id == 3


def test_inference_engine_reuses_backbone_across_same_backbone_presets(tmp_path: Path):
    base_bb = _TinyBackbone()
    m_gf = GazeLLE(base_bb, dim=32, num_layers=1, in_size=(56, 56), out_size=(64, 64), inout=False)
    m_io = GazeLLE(base_bb, dim=32, num_layers=1, in_size=(56, 56), out_size=(64, 64), inout=True)
    c_gf = tmp_path / "gf.pt"
    c_io = tmp_path / "io.pt"
    torch.save(m_gf.decoder_state_dict(), c_gf)
    torch.save(m_io.decoder_state_dict(), c_io)

    presets = [
        ModelPreset("vitb_gf", "GF", "G", "dinov2_vitb14", False, c_gf, (4, 4)),
        ModelPreset("vitb_io", "IO", "I", "dinov2_vitb14", True, c_io, (4, 4)),
    ]
    built_backbones = []

    def builder(backbone_name, inout, existing_backbone=None):
        bb = existing_backbone if existing_backbone is not None else _TinyBackbone()
        if existing_backbone is None:
            built_backbones.append(bb)
        model = GazeLLE(bb, dim=32, num_layers=1, in_size=(56, 56), out_size=(64, 64), inout=inout)
        return model, lambda im: torch.zeros(3, 56, 56)

    engine = InferenceEngine(
        presets=presets,
        device=torch.device("cpu"),
        model_builder=builder,
        detector_fn=lambda im, max_width=None: [[0.2, 0.2, 0.4, 0.4]],
    )
    img = Image.new("RGB", (120, 90), color=(40, 50, 60))
    res1 = engine.predict(img, [[0.2, 0.2, 0.4, 0.4]], model_id="vitb_gf")
    res2 = engine.predict(img, [[0.2, 0.2, 0.4, 0.4]], model_id="vitb_io", disable_head_prompt=True)

    assert len(built_backbones) == 1
    assert res1["inout"] is False and res1["inout_scores"] is None
    assert res2["inout"] is True and len(res2["inout_scores"]) == 1
    assert 0.0 <= res2["inout_scores"][0] <= 1.0
    assert decode_heatmap_b64(res2["heatmaps_b64"][0]).shape == (64, 64)


def test_inference_engine_process_video_samples_and_tracks(tmp_path: Path):
    bb = _TinyBackbone()
    m_io = GazeLLE(bb, dim=32, num_layers=1, in_size=(56, 56), out_size=(64, 64), inout=True)
    ckpt = tmp_path / "io.pt"
    torch.save(m_io.decoder_state_dict(), ckpt)
    preset = ModelPreset("vitb_io", "IO", "I", "dinov2_vitb14", True, ckpt, (4, 4))

    mp4 = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(10):
        frame = np.full((120, 160, 3), i * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    def builder(_name, inout, existing_backbone=None):
        b = existing_backbone if existing_backbone is not None else _TinyBackbone()
        return GazeLLE(b, dim=32, num_layers=1, in_size=(56, 56), out_size=(64, 64), inout=inout), (
            lambda im: torch.zeros(3, 56, 56)
        )

    engine = InferenceEngine(
        presets=[preset],
        device=torch.device("cpu"),
        model_builder=builder,
        detector_fn=lambda im, max_width=None: [[0.2, 0.2, 0.4, 0.4]],
    )
    out = engine.process_video(mp4, model_id="vitb_io", sample_fps=5)
    assert out["width"] == 160 and out["height"] == 120
    assert len(out["frames"]) >= 4
    assert all(f["track_ids"] == [0] for f in out["frames"])
