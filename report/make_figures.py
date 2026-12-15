"""Generate publication-grade vector PDF (and preview PNG) figures for the Gaze-LLE report.

Reads directly from gazelle/web/static/results_snapshot.json so every plotted number matches
the verified evaluation and diagnostic artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SNAP_PATH = ROOT / "gazelle" / "web" / "static" / "results_snapshot.json"
OUT_DIR = Path(__file__).resolve().parent / "figures"

# Shared academic palette matching Gaze-LLE Studio v2
C_OFF = "#0F172A"
C_DINO = "#1D4ED8"
C_LANG = "#BE123C"
C_MAE = "#D97706"
C_TEAL = "#0F766E"
C_MUTED = "#64748B"
C_GRID = "#E2E8F0"
C_SUB = "#475569"


def configure_style():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.titlesize": 8.9,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.2,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.labelcolor": C_OFF,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.color": C_SUB,
            "ytick.color": C_SUB,
            "legend.fontsize": 7.0,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.96,
            "grid.color": C_GRID,
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )


def save_fig(fig, name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.pdf")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=200)
    plt.close(fig)


def make_fig1_gazefollow_backbones(res: dict):
    """Fig 1: (a) GazeFollow backbone AUC & Avg L2; (b) 15-epoch validation convergence."""
    rows = res["gazefollow_core"]
    fam_col = {"official": C_OFF, "dinov2": C_DINO, "lang": C_LANG, "mae": C_MAE}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.15), gridspec_kw={"width_ratios": [1.15, 1.0]})

    labels = [r["label"].replace(" (Gate 1)", "\n(Gate 1)") for r in rows]
    y = np.arange(len(rows))
    aucs = [r["auc"] for r in rows]
    cols = [fam_col.get(r["family"], C_DINO) for r in rows]
    ax1.barh(y, aucs, color=cols, alpha=0.88, height=0.64, zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0.920, 0.964)
    ax1.axvline(0.956, color=C_MUTED, ls="--", lw=1.0, label="Pub. ViT-B (0.956)")
    ax1.axvline(0.958, color=C_OFF, ls=":", lw=1.1, label="Pub. ViT-L (0.958)")
    for i, r in enumerate(rows):
        ax1.text(r["auc"] + 0.0007, i, f"{r['auc']:.4f}", va="center", fontsize=6.7, color=C_OFF)
    ax1.grid(axis="x", zorder=0)
    ax1.set_xlabel("GazeFollow ROC AUC")
    ax1.set_title("(a) Core Reproduction & Frozen Backbones")
    ax1.legend(loc="lower right")
    ax1.spines[["top", "right"]].set_visible(False)

    curves = res.get("train_curves", {})
    curve_defs = [
        ("vitl_gazefollow", "DINOv2 ViT-L/14", C_OFF, "-"),
        ("vitb_gazefollow", "DINOv2 ViT-B/14", C_DINO, "-"),
        ("dinov2_vits14_gazefollow", "DINOv2 ViT-S/14", C_TEAL, "-"),
        ("clip_vitb16_gazefollow", "CLIP ViT-B/16", C_LANG, "--"),
        ("siglip_vitb16_gazefollow", "SigLIP ViT-B/16", "#E11D48", ":"),
        ("mae_vitb16_gazefollow", "MAE ViT-B/16", C_MAE, "-."),
    ]
    for key, lbl, col, ls in curve_defs:
        pts = curves.get(key)
        if not pts:
            continue
        ax2.plot([p["epoch"] for p in pts], [p["avg_l2"] for p in pts], color=col, ls=ls, lw=1.55, label=lbl)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("GazeFollow Avg L2 (lower is better)")
    ax2.set_xlim(1, 15)
    ax2.set_xticks([1, 3, 6, 9, 12, 15])
    ax2.grid(True, zorder=0)
    ax2.set_title("(b) 15-Epoch Validation Convergence")
    ax2.legend(loc="upper right", fontsize=6.6)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    save_fig(fig, "fig1_gazefollow_backbones")


def make_fig2_secondary_ood(res: dict):
    """Fig 2: (a) Spatial vs Language backbone OOD gap across GazeFollow, ChildPlay, GOO-Real; (b) VAT & ChildPlay fine-tuning."""
    gf = {r["backbone"] + ("_off" if r["family"] == "official" else ""): r for r in res["gazefollow_core"]}
    cp = {r["id"]: r for r in res["secondary"]["childplay"]}
    goo = {r["id"]: r for r in res["secondary"]["gooreal"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # (a) Cross-dataset backbone transfer (6 retrained backbones)
    bb_specs = [
        ("ViT-L", "dinov2_vitl14", "childplay_zeroshot_retrained_vitl", "gooreal_retrained_vitl", C_OFF),
        ("ViT-B", "dinov2_vitb14", "childplay_zeroshot_retrained_vitb", "gooreal_retrained_vitb", C_DINO),
        ("ViT-S", "dinov2_vits14", "childplay_zeroshot_dinov2_vits14", "gooreal_dinov2_vits14", C_TEAL),
        ("MAE", "mae_vitb16", "childplay_zeroshot_mae_vitb16", "gooreal_mae_vitb16", C_MAE),
        ("SigLIP", "siglip_vitb16", "childplay_zeroshot_siglip_vitb16", "gooreal_siglip_vitb16", "#E11D48"),
        ("CLIP", "clip_vitb16", "childplay_zeroshot_clip_vitb16", "gooreal_clip_vitb16", C_LANG),
    ]
    x = np.arange(len(bb_specs))
    w = 0.25
    gf_vals = [gf[b[1]]["auc"] for b in bb_specs]
    cp_vals = [cp[b[2]]["auc"] for b in bb_specs]
    goo_vals = [goo[b[3]]["auc"] for b in bb_specs]

    ax1.bar(x - w, gf_vals, width=w, color=C_MUTED, alpha=0.75, label="GazeFollow (in-domain)", zorder=3)
    ax1.bar(x, cp_vals, width=w, color=C_DINO, alpha=0.82, label="ChildPlay (zero-shot)", zorder=3)
    ax1.bar(x + w, goo_vals, width=w, color=C_LANG, alpha=0.88, label="GOO-Real (OOD shelves)", zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([b[0] for b in bb_specs])
    ax1.set_ylim(0.75, 0.98)
    ax1.set_ylabel("ROC AUC")
    ax1.grid(axis="y", zorder=0)
    ax1.set_title("(a) Zero-Shot OOD Transfer Across Backbones")
    ax1.legend(loc="lower left", fontsize=6.6)
    ax1.spines[["top", "right"]].set_visible(False)

    # Annotate the +10.1 AUC gap on GOO-Real in open space above the OOD bars
    ax1.annotate(
        "DINOv2 vs CLIP:\n+10.1 AUC OOD",
        xy=(5 + w, goo_vals[5] + 0.004),
        xytext=(3.95, 0.858),
        ha="center",
        fontsize=6.6,
        color=C_LANG,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": "#FBCFE8", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": C_LANG, "lw": 0.95},
    )

    # (b) VAT & ChildPlay reproduction vs published
    vat = {r["id"]: r for r in res["secondary"]["vat"]}
    items = [
        ("VAT\nViT-B", 0.933, vat["vat_official_vitb_inout"]["auc"], vat["vat_finetuned_vitb"]["auc"]),
        ("VAT\nViT-L", 0.937, vat["vat_official_vitl_inout"]["auc"], vat["vat_finetuned_vitl"]["auc"]),
        ("ChildPlay\nViT-B", 0.949, cp["childplay_zeroshot_official_vitb"]["auc"], cp["childplay_finetuned_vitb"]["auc"]),
        ("ChildPlay\nViT-L", 0.951, cp["childplay_zeroshot_official_vitl"]["auc"], cp["childplay_finetuned_vitl"]["auc"]),
    ]
    x2 = np.arange(len(items))
    w2 = 0.25
    ax2.bar(x2 - w2, [it[1] for it in items], width=w2, facecolor="#FFFFFF", edgecolor=C_OFF, lw=1.0, label="Published", zorder=3)
    ax2.bar(x2, [it[2] for it in items], width=w2, color=C_MUTED, alpha=0.85, label="Official ckpt (Gate 1)", zorder=3)
    ax2.bar(x2 + w2, [it[3] for it in items], width=w2, color=C_TEAL, alpha=0.90, label="Retrained + Fine-tuned", zorder=3)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([it[0] for it in items], fontsize=7.2)
    ax2.set_ylim(0.915, 0.960)
    ax2.set_ylabel("ROC AUC")
    ax2.grid(axis="y", zorder=0)
    ax2.set_title("(b) Video Benchmarks (VAT & ChildPlay)")
    ax2.legend(loc="lower right", fontsize=6.6)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    save_fig(fig, "fig2_secondary_ood")


def make_fig3_robustness_latency(res: dict):
    """Fig 3: (a) Decoder depth + perturbation stress test; (b) Multi-person latency scaling."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.05), gridspec_kw={"width_ratios": [1.15, 1.0]})

    conds = ["clean", "jitter_0.1", "jitter_0.25", "jitter_0.5", "prompt_drop", "swap_boxes"]
    c_lbls = ["Clean", "Jit 0.1", "Jit 0.25", "Jit 0.5", "Drop", "Swap"]
    p_cols = [C_OFF, C_TEAL, C_DINO]
    p_mrk = ["o", "s", "^"]
    for idx, p in enumerate(res["perturbations"]):
        ys = [p["conditions"][c]["avg_l2"] for c in conds if c in p["conditions"]]
        xs = [i for i, c in enumerate(conds) if c in p["conditions"]]
        ax1.plot(xs, ys, marker=p_mrk[idx], lw=1.6, ms=4.5, color=p_cols[idx], label=p["label"])
    ax1.set_xticks(range(len(conds)))
    ax1.set_xticklabels(c_lbls, fontsize=7.2)
    ax1.set_ylabel("GazeFollow Avg L2 (lower is better)")
    ax1.grid(True, zorder=0)
    ax1.set_title("(a) Head-Box Perturbation & Prompt-Drop Audit")
    ax1.legend(loc="upper left", fontsize=6.8)
    ax1.spines[["top", "right"]].set_visible(False)

    lat = res["efficiency"]["multiperson_latency"]
    for key, lbl, col in [("official_vitb", "ViT-B/14", C_DINO), ("official_vitl", "ViT-L/14", C_LANG)]:
        pts = lat.get(key, [])
        if not pts:
            continue
        ns = [p["num_people"] for p in pts]
        ax2.plot(ns, [p["total_ms"] for p in pts], marker="o", ms=4.2, lw=1.7, color=col, label=f"{lbl} total ms")
        ax2.plot(ns, [p["ms_per_person"] for p in pts], marker="s", ms=3.8, lw=1.3, ls="--", color=col, alpha=0.8, label=f"{lbl} ms/person")
    ax2.set_xlabel("People per frame N")
    ax2.set_ylabel("RTX 3070 Latency (ms, bf16)")
    ax2.set_xticks([1, 2, 4, 8, 16])
    ax2.grid(True, zorder=0)
    ax2.set_title("(b) Single-Pass Multi-Person Scaling")
    ax2.legend(loc="center right", fontsize=6.5)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    save_fig(fig, "fig3_robustness_latency")


def make_fig4_pcd_diagnostics(res: dict):
    """Fig 4: (a) Prompt-Contrastive Gaze Decoding gamma sweep on GOO-Real & GazeFollow; (b) Non-salient recovery."""
    diag = res.get("diagnostics", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.1))

    series_defs = [
        ("static_gooreal_vitl", "GOO-Real ViT-L (retrained)", C_OFF, "-"),
        ("static_gooreal_official_vitl", "GOO-Real ViT-L (official)", C_MUTED, "--"),
        ("static_gooreal_vitb", "GOO-Real ViT-B (retrained)", C_DINO, "-"),
        ("static_gooreal_official_vitb", "GOO-Real ViT-B (official)", C_TEAL, "--"),
        ("static_gooreal_clip", "GOO-Real CLIP ViT-B/16", C_LANG, "-"),
    ]
    for key, lbl, col, ls in series_defs:
        sc = diag.get(key, {}).get("saliency_contrastive")
        if not sc:
            continue
        items = sorted((float(g), v) for g, v in sc.items())
        gs = [x[0] for x in items]
        aucs = [x[1]["auc"] for x in items]
        ax1.plot(gs, aucs, marker="o", ms=3.5, lw=1.6, ls=ls, color=col, label=lbl)
    ax1.axvline(0.0, color=C_OFF, ls=":", lw=1.0, alpha=0.6)
    ax1.axhline(0.901, color=C_DINO, ls=":", lw=0.9, alpha=0.55)
    ax1.text(0.08, 0.9038, "Pub. ViT-B (0.901)", ha="left", fontsize=6.2, color=C_DINO)
    ax1.set_xlabel(r"Contrastive guidance weight $\gamma$")
    ax1.set_ylabel("GOO-Real ROC AUC")
    ax1.grid(True, zorder=0)
    ax1.set_title("(a) PCD Gamma Sweep on GOO-Real")
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), fontsize=6.3)
    ax1.spines[["top", "right"]].set_visible(False)

    # Panel (b): Non-salient subset recovery (Baseline vs PCD gamma=1.5)
    bar_models = [
        ("ViT-L\n(retrained)", "static_gooreal_vitl"),
        ("ViT-B\n(retrained)", "static_gooreal_vitb"),
        ("ViT-B\n(official)", "static_gooreal_official_vitb"),
        ("CLIP\nViT-B/16", "static_gooreal_clip"),
    ]
    present = [(lbl, diag[k]) for lbl, k in bar_models if k in diag and "saliency_contrastive" in diag[k]]
    if present:
        x = np.arange(len(present))
        w = 0.25
        base_ns = [d["saliency_contrastive"]["+0.00"]["non_salient_auc"] for _, d in present]
        pcd_ns = [d["saliency_contrastive"]["+1.50"]["non_salient_auc"] for _, d in present]
        sal_a = [d["saliency"]["salient"]["auc"] for _, d in present]
        ax2.bar(x - w, base_ns, width=w, color=C_MUTED, alpha=0.82, label="Non-salient baseline", zorder=3)
        ax2.bar(x, pcd_ns, width=w, color=C_DINO, alpha=0.92, label="Non-salient + PCD ($\\gamma=1.5$)", zorder=3)
        ax2.bar(x + w, sal_a, width=w, color=C_TEAL, alpha=0.72, label="Salient targets (ref)", zorder=3)
        for i in range(len(present)):
            gain = (pcd_ns[i] - base_ns[i]) * 100.0
            col_t = C_DINO if gain >= 0 else C_LANG
            ax2.text(x[i], pcd_ns[i] + 0.004, f"{gain:+.1f}", ha="center", fontsize=6.6, color=col_t, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels([p[0] for p in present], fontsize=7.0)
        ax2.set_ylim(0.64, 0.98)
        ax2.set_ylabel("GOO-Real Subset ROC AUC")
        ax2.grid(axis="y", zorder=0)
        ax2.set_title("(b) Non-Salient Subset Recovery")
        ax2.legend(loc="lower left", fontsize=6.4)
        ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    save_fig(fig, "fig4_pcd_diagnostics")


def make_fig5_temporal_uwtf(res: dict):
    """Fig 5: (a) Error-detection AUROC across signals; (b) Temporal filtering jitter vs L2 on VAT & ChildPlay."""
    diag = res.get("diagnostics", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.05))

    # (a) Uncertainty error-detection AUROC (L2 > 0.25) across GazeFollow, GOO-Real, VAT, ChildPlay
    ds_keys = [
        ("GazeFollow", "static_gazefollow_vitb"),
        ("GOO-Real", "static_gooreal_vitb"),
        ("VAT", "video_vat_vitb"),
        ("ChildPlay", "video_childplay_vitb"),
    ]
    present = [(lbl, diag[k]["error_detection"]["l2_gt_0.25"]) for lbl, k in ds_keys if k in diag and "error_detection" in diag[k] and "l2_gt_0.25" in diag[k]["error_detection"]]
    if present:
        x = np.arange(len(present))
        w = 0.24
        for offset, sig, slbl, col in [
            (-w, "neg_peak", "1 - max(p)", C_MUTED),
            (0.0, "entropy", "Entropy H(p)", C_DINO),
            (w, "spatial_var", "Spatial Var", C_TEAL),
        ]:
            vals = [ed.get(sig, {}).get("auroc", 0.5) for _, ed in present]
            ax1.bar(x + offset, vals, width=w, color=col, alpha=0.88, label=slbl, zorder=3)
        ax1.set_xticks(x)
        ax1.set_xticklabels([p[0] for p in present])
        ax1.set_ylim(0.55, 0.90)
        ax1.set_ylabel("Error-Detection ROC AUC (L2 > 0.25)")
        ax1.grid(axis="y", zorder=0)
        ax1.set_title("(a) Uncertainty Error-Detection AUROC")
        ax1.legend(loc="upper right", fontsize=6.6)
        ax1.spines[["top", "right"]].set_visible(False)

    # (b) Temporal filtering sweep (jitter vs L2)
    for vk, _ds_lbl, mk in [("video_vat_vitb", "VAT", "o"), ("video_childplay_vitb", "ChildPlay", "s")]:
        sw = diag.get(vk, {}).get("sweep", {})
        if not sw:
            continue
        for cfg, m in sw.items():
            if m.get("gaze_jitter") is None or m.get("l2") is None:
                continue
            col = (
                C_OFF if cfg.startswith("raw") else
                C_TEAL if ("window" in cfg and "uwtf" in cfg) else
                C_DINO if ("causal" in cfg and "uwtf" in cfg) else
                C_MUTED
            )
            sz = 40 if cfg == "raw" or "best_" in cfg else 18
            ax2.scatter(m["gaze_jitter"], m["l2"], c=col, marker=mk, s=sz, alpha=0.88, edgecolors="#FFFFFF", linewidths=0.5, zorder=4)
    # Clean custom legend in upper right open space
    for lbl, col, mk in [
        ("Raw frame-by-frame", C_OFF, "o"),
        ("Uniform EMA / Window", C_MUTED, "o"),
        ("Causal UWTF (online)", C_DINO, "o"),
        ("Window UWTF (video)", C_TEAL, "o"),
        ("VAT (circle) / ChildPlay (square)", C_SUB, "s"),
    ]:
        ax2.scatter([], [], c=col, marker=mk, s=26, label=lbl)
    ax2.set_xlabel("Frame-to-Frame Gaze Jitter (lower is smoother)")
    ax2.set_ylabel("Video Gaze L2 Error (lower is better)")
    ax2.grid(True, zorder=0)
    ax2.set_title("(b) Temporal Jitter vs L2 Frontier")
    ax2.legend(loc="upper right", fontsize=6.1)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    save_fig(fig, "fig5_temporal_uwtf")


def main():
    if not SNAP_PATH.is_file():
        raise SystemExit(f"Missing {SNAP_PATH}. Run `python -m scripts.serve --export-data` first.")
    res = json.loads(SNAP_PATH.read_text(encoding="utf-8"))
    configure_style()
    make_fig1_gazefollow_backbones(res)
    make_fig2_secondary_ood(res)
    make_fig3_robustness_latency(res)
    make_fig4_pcd_diagnostics(res)
    make_fig5_temporal_uwtf(res)
    print(f"Generated 5 vector PDF figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
