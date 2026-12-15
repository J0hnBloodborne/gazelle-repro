"""Curated model presets, annotated sample scenes, and story presets for Gaze-LLE Studio."""

from __future__ import annotations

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
    ("vitl_vat", "ViT-L/14 VAT (In/Out)", "In/Out", "dinov2_vitl14", True, "runs/train/vitl_vat/epoch_02.pt"),
    ("vitb_vat", "ViT-B/14 VAT (In/Out, Fast)", "In/Out", "dinov2_vitb14", True, "runs/train/vitb_vat/epoch_02.pt"),
    ("vitl_childplay", "ViT-L/14 ChildPlay (In/Out)", "In/Out", "dinov2_vitl14", True, "runs/train/vitl_childplay/best.pt"),
    ("vitb_childplay", "ViT-B/14 ChildPlay (In/Out)", "In/Out", "dinov2_vitb14", True, "runs/train/vitb_childplay/best.pt"),
    ("vitl_gazefollow", "ViT-L/14 GazeFollow", "GazeFollow", "dinov2_vitl14", False, "runs/train/vitl_gazefollow/best.pt"),
    ("vitb_gazefollow", "ViT-B/14 GazeFollow", "GazeFollow", "dinov2_vitb14", False, "runs/train/vitb_gazefollow/best.pt"),
    ("dinov2_vits14", "DINOv2 ViT-S/14 (Fastest)", "Backbones", "dinov2_vits14", False, "runs/train/dinov2_vits14_gazefollow/best.pt"),
    ("clip_vitb16", "CLIP ViT-B/16", "Backbones", "clip_vitb16", False, "runs/train/clip_vitb16_gazefollow/best.pt"),
    ("siglip_vitb16", "SigLIP ViT-B/16", "Backbones", "siglip_vitb16", False, "runs/train/siglip_vitb16_gazefollow/best.pt"),
    ("mae_vitb16", "MAE ViT-B/16", "Backbones", "mae_vitb16", False, "runs/train/mae_vitb16_gazefollow/best.pt"),
]

OFFICIAL_FALLBACK_SPECS = [
    ("official_vitb_inout", "Official ViT-B/14 VAT (In/Out)", "Official", "dinov2_vitb14", True, "runs/ckpts/gazelle_dinov2_vitb14_inout.pt"),
    ("official_vitl_inout", "Official ViT-L/14 VAT (In/Out)", "Official", "dinov2_vitl14", True, "runs/ckpts/gazelle_dinov2_vitl14_inout.pt"),
    ("official_vitb", "Official ViT-B/14 GazeFollow", "Official", "dinov2_vitb14", False, "runs/ckpts/gazelle_dinov2_vitb14.pt"),
    ("official_vitl", "Official ViT-L/14 GazeFollow", "Official", "dinov2_vitl14", False, "runs/ckpts/gazelle_dinov2_vitl14.pt"),
]

# Tuple: (id, label, dataset, rel_path, gt_boxes, gt_gaze)
SAMPLE_SPECS = [
    (
        "gooreal_shelf_a",
        "GOO-Real shelf A (DINOv2 vs CLIP)",
        "GOO-Real",
        "runs/data/gooreal/images/002244.jpg",
        [[0.5250, 0.2500, 0.6313, 0.4688]],
        [[0.0734, 0.3000]],
    ),
    (
        "gooreal_shelf_b",
        "GOO-Real shelf B (PCD fix)",
        "GOO-Real",
        "runs/data/gooreal/images/002209.jpg",
        [[0.1766, 0.1521, 0.2547, 0.3000]],
        [[0.5688, 0.4083]],
    ),
    (
        "gooreal_shelf_c",
        "GOO-Real shelf C (PCD fix 2)",
        "GOO-Real",
        "runs/data/gooreal/images/001730.jpg",
        [[0.5891, 0.7313, 0.6875, 0.9000]],
        [[0.7953, 0.7125]],
    ),
    (
        "scene_2p",
        "Two people (GazeFollow)",
        "GazeFollow",
        "runs/data/gazefollow/test2/00000000/00000286.jpg",
        [[0.3367, 0.1517, 0.5019, 0.4133]],
        [[0.5754, 0.5582]],
    ),
    (
        "scene_3p",
        "Three people (GazeFollow)",
        "GazeFollow",
        "runs/data/gazefollow/test2/00000000/00000136.jpg",
        [[0.1437, 0.4542, 0.2062, 0.5458]],
        [[0.7350, 0.5897]],
    ),
    (
        "scene_5p",
        "Five people (GazeFollow)",
        "GazeFollow",
        "runs/data/gazefollow/test2/00000000/00000046.jpg",
        [[0.3922, 0.5833, 0.4859, 0.6979]],
        [[0.7263, 0.4998]],
    ),
    (
        "scene_backfacing",
        "Back-facing head",
        "GazeFollow",
        "runs/data/gazefollow/test2/00000000/00000196.jpg",
        [[0.4656, 0.0900, 0.6283, 0.3000]],
        [[0.3252, 0.2600]],
    ),
]

STORY_PRESETS = [
    {
        "id": "dinov2_vs_clip_gooreal",
        "label": "DINOv2 vs CLIP (GOO-Real)",
        "subtitle": "+10.1 AUC spatial vs language transfer gap on retail shelves",
        "sample_id": "gooreal_shelf_a",
        "mode": "compare",
        "use_gt_boxes": True,
        "left": {"model_id": "vitb_gazefollow", "disable_head_prompt": False, "pcd_gamma": 0.0},
        "right": {"model_id": "clip_vitb16", "disable_head_prompt": False, "pcd_gamma": 0.0},
    },
    {
        "id": "baseline_vs_pcd_gooreal",
        "label": "Baseline vs PCD (GOO-Real)",
        "subtitle": "Prompt-Contrastive Decoding (gamma=1.5) suppresses saliency capture",
        "sample_id": "gooreal_shelf_b",
        "mode": "compare",
        "use_gt_boxes": True,
        "left": {"model_id": "vitb_gazefollow", "disable_head_prompt": False, "pcd_gamma": 0.0},
        "right": {"model_id": "vitb_gazefollow", "disable_head_prompt": False, "pcd_gamma": 1.5},
    },
    {
        "id": "prompt_on_vs_dropped",
        "label": "Prompt On vs Dropped",
        "subtitle": "Scene saliency takes over when disable_head_prompt=True",
        "sample_id": "scene_2p",
        "mode": "compare",
        "use_gt_boxes": False,
        "left": {"model_id": "vitb_vat", "disable_head_prompt": False, "pcd_gamma": 0.0},
        "right": {"model_id": "vitb_vat", "disable_head_prompt": True, "pcd_gamma": 0.0},
    },
    {
        "id": "vitl_vs_vits",
        "label": "ViT-L vs ViT-S",
        "subtitle": "High-capacity ViT-L/14 against fast ViT-S/14 on crowded scene",
        "sample_id": "scene_5p",
        "mode": "compare",
        "use_gt_boxes": False,
        "left": {"model_id": "vitl_gazefollow", "disable_head_prompt": False, "pcd_gamma": 0.0},
        "right": {"model_id": "dinov2_vits14", "disable_head_prompt": False, "pcd_gamma": 0.0},
    },
    {
        "id": "backfacing_manual",
        "label": "Back-facing Head",
        "subtitle": "Gaze-LLE traces head orientation even when faces are hidden",
        "sample_id": "scene_backfacing",
        "mode": "compare",
        "use_gt_boxes": True,
        "left": {"model_id": "vitb_gazefollow", "disable_head_prompt": False, "pcd_gamma": 0.0},
        "right": {"model_id": "vitb_gazefollow", "disable_head_prompt": False, "pcd_gamma": 1.5},
    },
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
    dataset: str = ""
    gt_boxes: tuple[tuple[float, ...], ...] = ()
    gt_gaze: tuple[tuple[float, float], ...] = ()

    def to_public_dict(self):
        return {
            "id": self.id,
            "label": self.label,
            "dataset": self.dataset,
            "url": f"/api/samples/{self.id}",
            "gt_boxes": [list(b) for b in self.gt_boxes],
            "gt_gaze": [list(g) for g in self.gt_gaze],
        }


def _featmap_size(backbone: str, in_size: int = 448) -> tuple[int, int]:
    patch = PATCH_SIZES[backbone]
    dim = in_size // patch
    return (dim, dim)


def discover_models(root: Path = Path(".")) -> list[ModelPreset]:
    """Return curated model presets whose local checkpoint files exist."""
    root = Path(root)
    found: list[ModelPreset] = []
    for preset_id, label, group, backbone, inout, rel_path in CURATED_SPECS:
        ckpt = root / rel_path
        if ckpt.is_file():
            found.append(
                ModelPreset(
                    id=preset_id,
                    label=label,
                    group=group,
                    backbone=backbone,
                    inout=inout,
                    ckpt_path=ckpt,
                    featmap_size=_featmap_size(backbone),
                )
            )
    if found:
        return found
    for preset_id, label, group, backbone, inout, rel_path in OFFICIAL_FALLBACK_SPECS:
        ckpt = root / rel_path
        if ckpt.is_file():
            found.append(
                ModelPreset(
                    id=preset_id,
                    label=label,
                    group=group,
                    backbone=backbone,
                    inout=inout,
                    ckpt_path=ckpt,
                    featmap_size=_featmap_size(backbone),
                )
            )
    return found


def default_model_id(presets: list[ModelPreset]) -> str | None:
    """Prefer fast In/Out ViT-B VAT model on startup for low VRAM and live webcam speed."""
    ids = {p.id for p in presets}
    for preferred in ("vitb_vat", "vitb_childplay", "official_vitb_inout", "vitb_gazefollow"):
        if preferred in ids:
            return preferred
    return presets[0].id if presets else None


def discover_samples(root: Path = Path(".")) -> list[SampleItem]:
    """Return bundled sample scenes that exist under root (runs/data or replays/media)."""
    root = Path(root)
    media_dir = root / "gazelle" / "web" / "static" / "replays" / "media"
    found: list[SampleItem] = []
    for sample_id, label, dataset, rel_path, gt_boxes, gt_gaze in SAMPLE_SPECS:
        path = root / rel_path
        if not path.is_file():
            fallback = media_dir / f"{sample_id}.jpg"
            if fallback.is_file():
                path = fallback
            else:
                continue
        found.append(
            SampleItem(
                id=sample_id,
                label=label,
                path=path,
                dataset=dataset,
                gt_boxes=tuple(tuple(b) for b in gt_boxes),
                gt_gaze=tuple((g[0], g[1]) for g in gt_gaze),
            )
        )
    return found


def discover_replays(static_dir: Path | None = None) -> list[dict]:
    """Return metadata for pre-recorded offline replay JSON files."""
    sdir = static_dir or (Path(__file__).resolve().parent / "static")
    rdir = sdir / "replays"
    if not rdir.is_dir():
        return []
    import json

    items = []
    for jf in sorted(rdir.glob("*.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
            items.append(
                {
                    "id": jf.stem,
                    "kind": d.get("kind", "compare"),
                    "label": d.get("label", jf.stem),
                    "subtitle": d.get("subtitle", ""),
                }
            )
        except Exception:
            continue
    return items
