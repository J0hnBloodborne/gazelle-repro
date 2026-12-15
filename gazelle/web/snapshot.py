"""Assemble Gaze-LLE reproduction, ablation, latency, and diagnostic metrics into one JSON snapshot."""

from __future__ import annotations

import json
from pathlib import Path

PUBLISHED_GAZEFOLLOW = {
    "vitb": {"label": "Published ViT-B/14", "backbone": "dinov2_vitb14", "auc": 0.956, "avg_l2": 0.104, "min_l2": 0.045},
    "vitl": {"label": "Published ViT-L/14", "backbone": "dinov2_vitl14", "auc": 0.958, "avg_l2": 0.099, "min_l2": 0.041},
}

PUBLISHED_VAT = {
    "vitb": {"label": "Published ViT-B/14 + inout", "auc": 0.933, "l2": 0.107, "inout_ap": 0.897},
    "vitl": {"label": "Published ViT-L/14 + inout", "auc": 0.937, "l2": 0.103, "inout_ap": 0.903},
}

PUBLISHED_CHILDPLAY = {
    "vitb_zs": {"label": "Published ViT-B/14 (ZS)", "auc": 0.946, "l2": 0.114, "inout_ap": None},
    "vitl_zs": {"label": "Published ViT-L/14 (ZS)", "auc": 0.951, "l2": 0.101, "inout_ap": None},
    "vitb_ft": {"label": "Published ViT-B/14 (FT)", "auc": 0.949, "l2": 0.106, "inout_ap": 0.994},
    "vitl_ft": {"label": "Published ViT-L/14 (FT)", "auc": 0.951, "l2": 0.101, "inout_ap": 0.994},
}

PUBLISHED_GOOREAL = {
    "vitb": {"label": "Published ViT-B/14", "auc": 0.901, "l2": 0.174},
    "vitl": {"label": "Published ViT-L/14", "auc": 0.898, "l2": 0.175},
}

RTX3070_BENCH = [
    {"backbone": "dinov2_vitb14", "precision": "bf16", "batch_size": 30, "peak_alloc_gb": 1.45, "peak_reserved_gb": 1.73, "throughput_ips": 93.7, "est_15ep_h": 5.42},
    {"backbone": "dinov2_vitb14", "precision": "fp32", "batch_size": 8, "peak_alloc_gb": 0.88, "peak_reserved_gb": 1.06, "throughput_ips": 36.9, "est_15ep_h": 13.76},
    {"backbone": "dinov2_vitl14", "precision": "bf16", "batch_size": 15, "peak_alloc_gb": 1.73, "peak_reserved_gb": 1.97, "throughput_ips": 35.8, "est_15ep_h": 14.21},
    {"backbone": "dinov2_vitl14", "precision": "bf16", "batch_size": 20, "peak_alloc_gb": 1.91, "peak_reserved_gb": 2.24, "throughput_ips": 36.8, "est_15ep_h": 13.83},
    {"backbone": "dinov2_vitl14", "precision": "fp32", "batch_size": 6, "peak_alloc_gb": 1.57, "peak_reserved_gb": 1.68, "throughput_ips": 15.2, "est_15ep_h": 33.50},
]


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_epoch_curve(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    pts = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("event") == "epoch":
            pts.append(
                {
                    "epoch": int(rec["epoch"]) + 1,
                    "train_loss": round(float(rec["train_loss"]), 5),
                    "auc": round(float(rec["auc"]), 5) if "auc" in rec else None,
                    "avg_l2": round(float(rec["avg_l2"]), 5) if "avg_l2" in rec else None,
                    "min_l2": round(float(rec["min_l2"]), 5) if "min_l2" in rec else None,
                    "l2": round(float(rec["l2"]), 5) if "l2" in rec else None,
                    "elapsed_hours": round(float(rec.get("elapsed_hours", 0.0)), 3),
                }
            )
    return pts


def build_results_snapshot(runs_dir: str | Path = "runs") -> dict | None:
    """Assemble live evaluation, training, latency, and diagnostic JSONs under runs/."""
    runs = Path(runs_dir)
    eval_dir = runs / "eval"
    sec_dir = runs / "eval_secondary"
    train_dir = runs / "train"
    diag_dir = runs / "diagnostics"

    if not eval_dir.exists():
        return None

    gf_specs = [
        ("official_vitb", "Official ViT-B/14 (Gate 1)", "dinov2_vitb14", "official", None),
        ("retrained_vitb", "Retrained ViT-B/14", "dinov2_vitb14", "dinov2", "vitb_gazefollow"),
        ("official_vitl", "Official ViT-L/14 (Gate 1)", "dinov2_vitl14", "official", None),
        ("retrained_vitl", "Retrained ViT-L/14", "dinov2_vitl14", "dinov2", "vitl_gazefollow"),
        ("dinov2_vits14_gazefollow", "DINOv2 ViT-S/14", "dinov2_vits14", "dinov2", "dinov2_vits14_gazefollow"),
        ("clip_vitb16_gazefollow", "CLIP ViT-B/16", "clip_vitb16", "lang", "clip_vitb16_gazefollow"),
        ("siglip_vitb16_gazefollow", "SigLIP ViT-B/16", "siglip_vitb16", "lang", "siglip_vitb16_gazefollow"),
        ("mae_vitb16_gazefollow", "MAE ViT-B/16", "mae_vitb16", "mae", "mae_vitb16_gazefollow"),
    ]
    gf_rows = []
    train_curves = {}
    for key, label, backbone, family, exp_name in gf_specs:
        d = _read_json(eval_dir / f"{key}.json")
        if d is None:
            continue
        curve = _read_epoch_curve(train_dir / exp_name / "log.jsonl") if exp_name else []
        if curve and exp_name:
            train_curves[exp_name] = curve
        gf_rows.append(
            {
                "id": key,
                "label": label,
                "backbone": backbone,
                "family": family,
                "auc": round(float(d["auc"]), 4),
                "avg_l2": round(float(d["avg_l2"]), 4),
                "min_l2": round(float(d["min_l2"]), 4),
                "trainable_params": int(d.get("trainable_params", 0)),
                "trainable_pct": float(d.get("trainable_pct", 0.0)),
                "train_hours": round(curve[-1]["elapsed_hours"], 2) if curve else None,
            }
        )

    depth_specs = [
        ("vitb_1layer", "1 layer", 1),
        ("vitb_2layer", "2 layers", 2),
        ("retrained_vitb", "3 layers (default)", 3),
        ("vitb_4layer", "4 layers", 4),
        ("vitb_no_prompt", "3 layers, no prompt", 3),
    ]
    depth_rows = []
    for key, label, layers in depth_specs:
        d = _read_json(eval_dir / f"{key}.json")
        if d is None:
            continue
        depth_rows.append(
            {
                "id": key,
                "label": label,
                "num_layers": layers,
                "no_prompt": key == "vitb_no_prompt",
                "auc": round(float(d["auc"]), 4),
                "avg_l2": round(float(d["avg_l2"]), 4),
                "min_l2": round(float(d["min_l2"]), 4),
                "trainable_params": int(d.get("trainable_params", 0)),
            }
        )

    perturb_models = [
        ("official_vitb", "Official ViT-B/14"),
        ("official_vitl", "Official ViT-L/14"),
        ("retrained_vitb", "Retrained ViT-B/14"),
    ]
    perturb_conditions = [
        ("clean", ""),
        ("jitter_0.1", "_jitter_0.1"),
        ("jitter_0.25", "_jitter_0.25"),
        ("jitter_0.5", "_jitter_0.5"),
        ("prompt_drop", "_prompt_drop"),
        ("swap_boxes", "_swap_boxes"),
    ]
    perturbations = []
    for m_key, m_label in perturb_models:
        entry = {"id": m_key, "label": m_label, "conditions": {}}
        for c_key, suffix in perturb_conditions:
            d = _read_json(eval_dir / f"{m_key}{suffix}.json")
            if d is not None:
                entry["conditions"][c_key] = {
                    "auc": round(float(d["auc"]), 4),
                    "avg_l2": round(float(d["avg_l2"]), 4),
                    "min_l2": round(float(d["min_l2"]), 4),
                }
        if entry["conditions"]:
            perturbations.append(entry)

    def _collect_secondary(specs):
        rows = []
        for fname, label, mode, backbone in specs:
            d = _read_json(sec_dir / f"{fname}.json")
            if d is None:
                continue
            rows.append(
                {
                    "id": fname,
                    "label": label,
                    "mode": mode,
                    "backbone": backbone,
                    "auc": round(float(d["auc"]), 4),
                    "l2": round(float(d["l2"]), 4),
                    "inout_ap": round(float(d["inout_ap"]), 4)
                    if d.get("inout_ap") is not None
                    else None,
                }
            )
        return rows

    vat_rows = _collect_secondary(
        [
            ("vat_official_vitb_inout", "Official ViT-B/14 + inout", "Gate 1", "dinov2_vitb14"),
            ("vat_zeroshot_official_vitb", "Official ViT-B/14 (GF)", "Zero-shot", "dinov2_vitb14"),
            ("vat_zeroshot_retrained_vitb", "Retrained ViT-B/14 (GF)", "Zero-shot", "dinov2_vitb14"),
            ("vat_finetuned_vitb", "Retrained ViT-B/14 (VAT FT)", "Fine-tuned", "dinov2_vitb14"),
            ("vat_official_vitl_inout", "Official ViT-L/14 + inout", "Gate 1", "dinov2_vitl14"),
            ("vat_zeroshot_official_vitl", "Official ViT-L/14 (GF)", "Zero-shot", "dinov2_vitl14"),
            ("vat_zeroshot_retrained_vitl", "Retrained ViT-L/14 (GF)", "Zero-shot", "dinov2_vitl14"),
            ("vat_finetuned_vitl", "Retrained ViT-L/14 (VAT FT)", "Fine-tuned", "dinov2_vitl14"),
        ]
    )

    childplay_rows = _collect_secondary(
        [
            ("childplay_zeroshot_official_vitb", "Official ViT-B/14", "Zero-shot (GF)", "dinov2_vitb14"),
            ("childplay_zeroshot_retrained_vitb", "Retrained ViT-B/14", "Zero-shot (GF)", "dinov2_vitb14"),
            ("childplay_zeroshot_official_vitl", "Official ViT-L/14", "Zero-shot (GF)", "dinov2_vitl14"),
            ("childplay_zeroshot_retrained_vitl", "Retrained ViT-L/14", "Zero-shot (GF)", "dinov2_vitl14"),
            ("childplay_zeroshot_dinov2_vits14", "DINOv2 ViT-S/14", "Zero-shot (GF)", "dinov2_vits14"),
            ("childplay_zeroshot_clip_vitb16", "CLIP ViT-B/16", "Zero-shot (GF)", "clip_vitb16"),
            ("childplay_zeroshot_siglip_vitb16", "SigLIP ViT-B/16", "Zero-shot (GF)", "siglip_vitb16"),
            ("childplay_zeroshot_mae_vitb16", "MAE ViT-B/16", "Zero-shot (GF)", "mae_vitb16"),
            ("childplay_vat_official_vitb_inout", "Official ViT-B/14 (VAT)", "Zero-shot (VAT)", "dinov2_vitb14"),
            ("childplay_vat_finetuned_vitb", "Retrained ViT-B/14 (VAT)", "Zero-shot (VAT)", "dinov2_vitb14"),
            ("childplay_vat_official_vitl_inout", "Official ViT-L/14 (VAT)", "Zero-shot (VAT)", "dinov2_vitl14"),
            ("childplay_vat_finetuned_vitl", "Retrained ViT-L/14 (VAT)", "Zero-shot (VAT)", "dinov2_vitl14"),
            ("childplay_finetuned_vitb", "Retrained ViT-B/14 (CP FT)", "Fine-tuned", "dinov2_vitb14"),
            ("childplay_finetuned_vitl", "Retrained ViT-L/14 (CP FT)", "Fine-tuned", "dinov2_vitl14"),
        ]
    )

    gooreal_rows = _collect_secondary(
        [
            ("gooreal_retrained_vitl", "Retrained ViT-L/14", "Zero-shot (GF)", "dinov2_vitl14"),
            ("gooreal_official_vitb", "Official ViT-B/14", "Zero-shot (GF)", "dinov2_vitb14"),
            ("gooreal_official_vitl", "Official ViT-L/14", "Zero-shot (GF)", "dinov2_vitl14"),
            ("gooreal_retrained_vitb", "Retrained ViT-B/14", "Zero-shot (GF)", "dinov2_vitb14"),
            ("gooreal_dinov2_vits14", "DINOv2 ViT-S/14", "Zero-shot (GF)", "dinov2_vits14"),
            ("gooreal_mae_vitb16", "MAE ViT-B/16", "Zero-shot (GF)", "mae_vitb16"),
            ("gooreal_siglip_vitb16", "SigLIP ViT-B/16", "Zero-shot (GF)", "siglip_vitb16"),
            ("gooreal_clip_vitb16", "CLIP ViT-B/16", "Zero-shot (GF)", "clip_vitb16"),
        ]
    )

    latency = {}
    for key in ("official_vitb", "official_vitl", "retrained_vitb"):
        d = _read_json(eval_dir / f"{key}.json")
        if d and d.get("multiperson_latency"):
            latency[key] = d["multiperson_latency"]

    diagnostics = {}
    if diag_dir.exists():
        for jf in sorted(diag_dir.glob("*.json")):
            diagnostics[jf.stem] = _read_json(jf)

    return {
        "published": {
            "gazefollow": PUBLISHED_GAZEFOLLOW,
            "vat": PUBLISHED_VAT,
            "childplay": PUBLISHED_CHILDPLAY,
            "gooreal": PUBLISHED_GOOREAL,
        },
        "gazefollow_core": gf_rows,
        "train_curves": train_curves,
        "decoder_depth": depth_rows,
        "perturbations": perturbations,
        "secondary": {
            "vat": vat_rows,
            "childplay": childplay_rows,
            "gooreal": gooreal_rows,
        },
        "efficiency": {
            "multiperson_latency": latency,
            "rtx3070_bench": RTX3070_BENCH,
        },
        "diagnostics": diagnostics,
    }


def export_results_snapshot(
    runs_dir: str | Path = "runs",
    out_path: str | Path = "gazelle/web/static/results_snapshot.json",
) -> Path:
    """Build and write results_snapshot.json for GPU-free offline presentation mode."""
    payload = build_results_snapshot(runs_dir)
    if payload is None:
        raise FileNotFoundError(f"No runs/eval directory found under {runs_dir}")
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest
