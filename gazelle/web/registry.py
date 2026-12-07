"""Curated model preset and sample image discovery for Gaze-LLE Studio."""

from dataclasses import dataclass
from pathlib import Path

PATCH_SIZES = {
    "dinov2_vits14": 14,
    "dinov2_vitb14": 14,
    "dinov2_vitl14": 14,
    "clip_vitb16": 16,
    "siglip_vitb16": 16,
    "mae_vitb16": 16,
}

CURATED_SPECS = [
    (
        "vitl_vat",
        "ViT-L/14 VAT (In/Out)",
        "In/Out",
        "dinov2_vitl14",
        True,
        "runs/train/vitl_vat/epoch_02.pt",
    ),
    (
        "vitb_vat",
        "ViT-B/14 VAT (In/Out, Fast)",
        "In/Out",
        "dinov2_vitb14",
        True,
        "runs/train/vitb_vat/epoch_02.pt",
    ),
    (
        "vitl_childplay",
        "ViT-L/14 ChildPlay (In/Out)",
        "In/Out",
        "dinov2_vitl14",
        True,
        "runs/train/vitl_childplay/best.pt",
    ),
    (
        "vitb_childplay",
        "ViT-B/14 ChildPlay (In/Out)",
        "In/Out",
        "dinov2_vitb14",
        True,
        "runs/train/vitb_childplay/best.pt",
    ),
    (
        "vitl_gazefollow",
        "ViT-L/14 GazeFollow",
        "GazeFollow",
        "dinov2_vitl14",
        False,
        "runs/train/vitl_gazefollow/best.pt",
    ),
    (
        "vitb_gazefollow",
        "ViT-B/14 GazeFollow",
        "GazeFollow",
        "dinov2_vitb14",
        False,
        "runs/train/vitb_gazefollow/best.pt",
    ),
    (
        "dinov2_vits14",
        "DINOv2 ViT-S/14 (Fastest)",
        "Backbones",
        "dinov2_vits14",
        False,
        "runs/train/dinov2_vits14_gazefollow/best.pt",
    ),
    (
        "clip_vitb16",
        "CLIP ViT-B/16",
        "Backbones",
        "clip_vitb16",
        False,
        "runs/train/clip_vitb16_gazefollow/best.pt",
    ),
    (
        "siglip_vitb16",
        "SigLIP ViT-B/16",
        "Backbones",
        "siglip_vitb16",
        False,
        "runs/train/siglip_vitb16_gazefollow/best.pt",
    ),
    (
        "mae_vitb16",
        "MAE ViT-B/16",
        "Backbones",
        "mae_vitb16",
        False,
        "runs/train/mae_vitb16_gazefollow/best.pt",
    ),
]

OFFICIAL_FALLBACK_SPECS = [
    (
        "official_vitb_inout",
        "Official ViT-B/14 VAT (In/Out)",
        "Official",
        "dinov2_vitb14",
        True,
        "runs/ckpts/gazelle_dinov2_vitb14_inout.pt",
    ),
    (
        "official_vitl_inout",
        "Official ViT-L/14 VAT (In/Out)",
        "Official",
        "dinov2_vitl14",
        True,
        "runs/ckpts/gazelle_dinov2_vitl14_inout.pt",
    ),
    (
        "official_vitb",
        "Official ViT-B/14 GazeFollow",
        "Official",
        "dinov2_vitb14",
        False,
        "runs/ckpts/gazelle_dinov2_vitb14.pt",
    ),
    (
        "official_vitl",
        "Official ViT-L/14 GazeFollow",
        "Official",
        "dinov2_vitl14",
        False,
        "runs/ckpts/gazelle_dinov2_vitl14.pt",
    ),
]

SAMPLE_SPECS = [
    ("scene_2p", "Two people", "runs/data/gazefollow/test2/00000000/00000286.jpg"),
    ("scene_3p", "Three people", "runs/data/gazefollow/test2/00000000/00000136.jpg"),
    ("scene_5p", "Five people", "runs/data/gazefollow/test2/00000000/00000046.jpg"),
    (
        "scene_backfacing",
        "Back-facing head (manual box)",
        "runs/data/gazefollow/test2/00000000/00000196.jpg",
    ),
]


@dataclass(frozen=True)
class ModelPreset:
    id: str
    label: str
    group: str
    backbone: str
    inout: bool
    ckpt_path: Path
    featmap_size: tuple[int, int]

    def to_public_dict(self):
        return {
            "id": self.id,
            "label": self.label,
            "group": self.group,
            "backbone": self.backbone,
            "inout": self.inout,
            "featmap_size": list(self.featmap_size),
        }


@dataclass(frozen=True)
class SampleItem:
    id: str
    label: str
    path: Path

    def to_public_dict(self):
        return {"id": self.id, "label": self.label, "url": f"/api/samples/{self.id}"}


def _build_presets(root: Path, specs):
    out = []
    for pid, label, group, backbone, inout, rel in specs:
        ckpt = root / rel
        if ckpt.is_file():
            grid = 448 // PATCH_SIZES[backbone]
            out.append(
                ModelPreset(
                    id=pid,
                    label=label,
                    group=group,
                    backbone=backbone,
                    inout=inout,
                    ckpt_path=ckpt,
                    featmap_size=(grid, grid),
                )
            )
    return out


def discover_models(root: Path = Path(".")) -> list[ModelPreset]:
    """Return available curated model presets, falling back to official checkpoints."""
    root = Path(root)
    presets = _build_presets(root, CURATED_SPECS)
    if presets:
        return presets
    return _build_presets(root, OFFICIAL_FALLBACK_SPECS)


def default_model_id(presets: list[ModelPreset]) -> str | None:
    """Choose vitb_vat as default when present, otherwise the first available preset."""
    if not presets:
        return None
    ids = {p.id for p in presets}
    for preferred in ("vitb_vat", "official_vitb_inout", "vitb_gazefollow"):
        if preferred in ids:
            return preferred
    return presets[0].id


def discover_samples(root: Path = Path(".")) -> list[SampleItem]:
    """Return bundled sample photos that exist on disk."""
    root = Path(root)
    items = []
    for sid, label, rel in SAMPLE_SPECS:
        p = root / rel
        if p.is_file():
            items.append(SampleItem(id=sid, label=label, path=p))
    return items
