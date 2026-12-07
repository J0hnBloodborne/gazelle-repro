from pathlib import Path

from gazelle.web.registry import default_model_id, discover_models, discover_samples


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
