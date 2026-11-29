from pathlib import Path

import pytest
import torch
from torch import nn

from gazelle.backbones import BACKBONES, TIMM_BACKBONE_MODELS, TimmViTBackbone, build_backbone
from gazelle.checkpoint import load_decoder_weights
from gazelle.model import GazeLLE, build_gazelle, positional_encoding_2d


class DummyBackbone(nn.Module):
    def __init__(self, embed_dim=768, patch_size=14):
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


def test_trainable_param_count_and_frozen_backbone():
    backbone = DummyBackbone(embed_dim=768)
    model = GazeLLE(backbone)
    backbone_trainable = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
    decoder_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert backbone_trainable == 0
    # Official ViT-B Gaze-LLE decoder has 2,826,752 learnable parameters
    assert decoder_trainable == 2_826_752


def test_forward_shapes_and_probability_range():
    model = GazeLLE(DummyBackbone(embed_dim=768)).eval()
    images = torch.randn(2, 3, 448, 448)
    bboxes = [[(0.1, 0.2, 0.3, 0.4)], [(0.2, 0.2, 0.4, 0.5), (0.6, 0.1, 0.8, 0.3)]]
    with torch.no_grad():
        heatmaps = model(images, bboxes)
    assert len(heatmaps) == 2
    assert heatmaps[0].shape == (1, 64, 64)
    assert heatmaps[1].shape == (2, 64, 64)
    for hm in heatmaps:
        assert hm.min().item() >= 0.0
        assert hm.max().item() <= 1.0


def test_multiperson_matches_single_person_forward():
    model = GazeLLE(DummyBackbone(embed_dim=768)).eval()
    img = torch.randn(1, 3, 448, 448)
    b1 = (0.1, 0.1, 0.3, 0.3)
    b2 = (0.6, 0.5, 0.8, 0.7)
    with torch.no_grad():
        multi = model(img, [[b1, b2]])[0]
        single_1 = model(img, [[b1]])[0][0]
        single_2 = model(img, [[b2]])[0][0]
    assert torch.allclose(multi[0], single_1, atol=1e-5)
    assert torch.allclose(multi[1], single_2, atol=1e-5)


def test_disable_head_prompt_matches_none_bbox():
    model = GazeLLE(DummyBackbone(embed_dim=768)).eval()
    img = torch.randn(1, 3, 448, 448)
    with torch.no_grad():
        out_none = model(img, [[None]])[0]
        out_disabled = model(img, [[(0.1, 0.2, 0.4, 0.5)]], disable_head_prompt=True)[0]
    assert torch.allclose(out_none, out_disabled, atol=1e-6)


def test_official_vitb_checkpoint_loads_strictly_and_pos_embed_matches():
    ckpt_path = Path("runs/ckpts/gazelle_dinov2_vitb14.pt")
    if not ckpt_path.exists():
        pytest.skip("Official ViT-B checkpoint not downloaded")
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = GazeLLE(DummyBackbone(embed_dim=768))
    assert set(model.decoder_state_dict().keys()) == set(sd.keys())
    model.load_decoder_state_dict(sd, strict=True)
    pe = positional_encoding_2d(256, 32, 32)
    assert torch.allclose(pe, sd["pos_embed"], atol=1e-5)


def test_build_backbone_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unknown backbone"):
        build_backbone("nonexistent_backbone")


def test_load_decoder_weights_handles_wrapped_last_ckpt(tmp_path: Path):
    m1 = GazeLLE(DummyBackbone(embed_dim=768))
    ckpt = tmp_path / "last.pt"
    torch.save({"decoder": m1.decoder_state_dict(), "epoch": 1}, ckpt)

    m2 = GazeLLE(DummyBackbone(embed_dim=768))
    load_decoder_weights(m2, ckpt, strict=True)
    for k, v in m1.decoder_state_dict().items():
        assert torch.equal(v, m2.decoder_state_dict()[k])


def test_backbones_registry_includes_clip_siglip_mae():
    expected = {
        "dinov2_vits14",
        "dinov2_vitb14",
        "dinov2_vitl14",
        "clip_vitb16",
        "siglip_vitb16",
        "mae_vitb16",
    }
    assert expected.issubset(BACKBONES.keys())


@pytest.mark.parametrize(
    ("name", "expected_mean", "expected_prefix_tokens"),
    [
        ("clip_vitb16", (0.48145466, 0.4578275, 0.40821073), 1),
        ("siglip_vitb16", (0.5, 0.5, 0.5), 0),
        ("mae_vitb16", (0.485, 0.456, 0.406), 1),
    ],
)
def test_timm_vit_backbones_shapes_frozen_and_gazelle_forward(
    name, expected_mean, expected_prefix_tokens
):
    backbone = TimmViTBackbone(TIMM_BACKBONE_MODELS[name], pretrained=False)
    assert backbone.embed_dim == 768
    assert backbone.patch_size == 16
    assert backbone.num_prefix_tokens == expected_prefix_tokens
    assert backbone.get_out_size((448, 448)) == (28, 28)
    assert backbone.mean == pytest.approx(expected_mean, abs=1e-5)

    # Backbone remains frozen and locked in eval mode even when model.train() is called.
    backbone.train(True)
    assert not backbone.training
    assert not backbone.model.training
    assert sum(p.numel() for p in backbone.parameters() if p.requires_grad) == 0

    images = torch.randn(1, 3, 448, 448)
    feats = backbone(images)
    assert feats.shape == (1, 768, 28, 28)
    assert not feats.requires_grad

    model = GazeLLE(backbone)
    model.train(True)
    assert not model.backbone.training
    assert sum(p.numel() for p in model.backbone.parameters() if p.requires_grad) == 0
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 2_826_752

    model.eval()
    with torch.no_grad():
        heatmaps = model(images, [[(0.1, 0.2, 0.3, 0.4), (0.5, 0.5, 0.7, 0.8)]])
    assert len(heatmaps) == 1
    assert heatmaps[0].shape == (2, 64, 64)
    assert heatmaps[0].min().item() >= 0.0
    assert heatmaps[0].max().item() <= 1.0


def test_build_gazelle_uses_backbone_transform(monkeypatch):
    import gazelle.model as model_mod

    backbone = TimmViTBackbone(TIMM_BACKBONE_MODELS["siglip_vitb16"], pretrained=False)
    monkeypatch.setattr(model_mod, "build_backbone", lambda _name: backbone)
    model, transform = build_gazelle("siglip_vitb16")
    assert model.featmap_h == 28 and model.featmap_w == 28
    norm = transform.transforms[1]
    assert tuple(norm.mean) == pytest.approx((0.5, 0.5, 0.5))
    assert tuple(norm.std) == pytest.approx((0.5, 0.5, 0.5))


def test_inout_model_forward_shapes_and_trainable_params():
    backbone = DummyBackbone(embed_dim=768)
    model = GazeLLE(backbone, inout=True).eval()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # 2,826,752 base + 256 (inout_token) + 256*128 + 128 + 128*1 + 1 = 2,860,033
    assert trainable == 2_860_033

    images = torch.randn(2, 3, 448, 448)
    bboxes = [[(0.1, 0.2, 0.3, 0.4)], [(0.2, 0.2, 0.4, 0.5), (0.6, 0.1, 0.8, 0.3)]]
    with torch.no_grad():
        heatmaps, inout_preds = model(images, bboxes, return_inout=True)
        heatmaps_only = model(images, bboxes)
    assert len(heatmaps) == 2 and len(inout_preds) == 2
    assert heatmaps[0].shape == (1, 64, 64)
    assert heatmaps[1].shape == (2, 64, 64)
    assert inout_preds[0].shape == (1,)
    assert inout_preds[1].shape == (2,)
    for io in inout_preds:
        assert io.min().item() >= 0.0
        assert io.max().item() <= 1.0
    assert torch.allclose(heatmaps[0], heatmaps_only[0], atol=1e-6)


@pytest.mark.parametrize(
    ("ckpt_name", "embed_dim"),
    [
        ("gazelle_dinov2_vitb14_inout.pt", 768),
        ("gazelle_dinov2_vitl14_inout.pt", 1024),
    ],
)
def test_official_inout_checkpoints_load_strictly(ckpt_name, embed_dim):
    ckpt_path = Path("runs/ckpts") / ckpt_name
    if not ckpt_path.exists():
        pytest.skip(f"Official checkpoint {ckpt_name} not downloaded")
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = GazeLLE(DummyBackbone(embed_dim=embed_dim), inout=True)
    assert set(model.decoder_state_dict().keys()) == set(sd.keys())
    model.load_decoder_state_dict(sd, strict=True)


def test_inout_model_initializes_from_gazefollow_checkpoint():
    base = GazeLLE(DummyBackbone(embed_dim=768), inout=False)
    inout_model = GazeLLE(DummyBackbone(embed_dim=768), inout=True)
    inout_model.load_decoder_state_dict(base.decoder_state_dict(), strict=False)
    for k, v in base.decoder_state_dict().items():
        assert torch.equal(v, inout_model.decoder_state_dict()[k])
    assert torch.isfinite(inout_model.inout_token.weight).all()


def test_inout_model_return_inout_logits_matches_sigmoid_probs():
    model = GazeLLE(DummyBackbone(embed_dim=768), inout=True).eval()
    images = torch.randn(2, 3, 448, 448)
    bboxes = [[(0.1, 0.2, 0.3, 0.4)], [(0.2, 0.2, 0.4, 0.5), (0.6, 0.1, 0.8, 0.3)]]
    with torch.no_grad():
        _, probs = model(images, bboxes, return_inout=True)
        _, logits = model(images, bboxes, return_inout=True, return_inout_logits=True)
    for p, logit in zip(probs, logits, strict=True):
        assert torch.allclose(torch.sigmoid(logit), p, atol=1e-6)
