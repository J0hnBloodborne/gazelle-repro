"""Aggregate training logs and evaluation reports into report-ready figures and tables."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

_COLORS = [
    "#2563eb",
    "#dc2626",
    "#16a34a",
    "#d97706",
    "#7c3aed",
    "#0891b2",
    "#db2777",
    "#65a30d",
]


def _color(i: int) -> str:
    return _COLORS[i % len(_COLORS)]


def load_jsonl(path: Path) -> list[dict]:
    """Return all valid JSON objects from a JSONL file, skipping malformed lines."""
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            with contextlib.suppress(json.JSONDecodeError):
                records.append(json.loads(line))
    return records


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def discover_train_runs(train_dir: Path) -> dict[str, list[dict]]:
    """Return {run_name: [epoch_records]} for every log.jsonl found under train_dir."""
    runs: dict[str, list[dict]] = {}
    if not train_dir.exists():
        return runs
    for log_path in sorted(train_dir.glob("*/log.jsonl")):
        run_name = log_path.parent.name
        epoch_records = [r for r in load_jsonl(log_path) if r.get("event") == "epoch"]
        if epoch_records:
            runs[run_name] = epoch_records
    return runs


def discover_train_configs(train_dir: Path) -> dict[str, dict]:
    """Return {run_name: config_dict} for every config.json found under train_dir."""
    configs: dict[str, dict] = {}
    if not train_dir.exists():
        return configs
    for cfg_path in sorted(train_dir.glob("*/config.json")):
        with contextlib.suppress(json.JSONDecodeError, OSError):
            configs[cfg_path.parent.name] = _load_json(cfg_path)
    return configs


def discover_eval_reports(eval_dir: Path) -> dict[str, dict]:
    """Return {stem: report_dict} for every *.json found under eval_dir."""
    reports: dict[str, dict] = {}
    if not eval_dir.exists():
        return reports
    for p in sorted(eval_dir.glob("*.json")):
        with contextlib.suppress(json.JSONDecodeError, OSError):
            reports[p.stem] = _load_json(p)
    return reports


def _savefig(fig: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {path}")


def _is_perturbed(report: dict) -> bool:
    return bool(
        report.get("no_head_prompt")
        or report.get("swap_bboxes")
        or float(report.get("bbox_jitter", 0.0) or 0.0) > 0.0
    )


def plot_training_curves(
    runs: dict[str, list[dict]],
    out_dir: Path,
    dpi: int,
) -> None:
    """Four-panel training/validation curve plot for all runs."""
    if not runs:
        print("  [training_curves] no epoch logs found, skipping")
        return

    metrics = [
        ("train_loss", "Train BCE Loss"),
        ("auc", "Test AUC (higher is better)"),
        ("avg_l2", "Test Avg L2 (lower is better)"),
        ("min_l2", "Test Min L2 (lower is better)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle("Training and Validation Curves", fontsize=13, fontweight="bold", y=1.01)

    for col, (key, label) in enumerate(metrics):
        ax = axes[col]
        for i, (run_name, records) in enumerate(runs.items()):
            epochs = [r["epoch"] for r in records if key in r]
            vals = [r[key] for r in records if key in r]
            if not epochs:
                continue
            ax.plot(
                epochs,
                vals,
                marker="o",
                markersize=3,
                linewidth=1.5,
                color=_color(i),
                label=run_name,
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(label, fontsize=10)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
        if col == 0:
            ax.legend(fontsize=7, loc="upper right")

    fig.tight_layout()
    _savefig(fig, out_dir / "training_curves.png", dpi)


_DEPTH_RUN_MAP: dict[int, tuple[str, ...]] = {
    1: ("vitb_1layer",),
    2: ("vitb_2layer",),
    3: ("vitb_gazefollow", "retrained_vitb"),
    4: ("vitb_4layer",),
}


def plot_decoder_depth_ablation(
    runs: dict[str, list[dict]],
    eval_reports: dict[str, dict],
    out_dir: Path,
    dpi: int,
    train_configs: dict[str, dict] | None = None,
) -> None:
    """AUC, Avg L2, Min L2, and trainable params vs decoder depth (1-4 layers)."""
    train_configs = train_configs or {}
    layers, aucs, avg_l2s, min_l2s, params = [], [], [], [], []

    for n_layers, aliases in sorted(_DEPTH_RUN_MAP.items()):
        auc = avg_l2 = min_l2 = n_params = None

        for stem, rep in eval_reports.items():
            if _is_perturbed(rep):
                continue
            if any(alias in stem for alias in aliases):
                auc = rep.get("auc")
                avg_l2 = rep.get("avg_l2")
                min_l2 = rep.get("min_l2")
                n_params = rep.get("trainable_params")
                break

        if auc is None:
            for alias in aliases:
                if alias in runs:
                    best = max(runs[alias], key=lambda r: r.get("auc", -1))
                    auc = best.get("auc")
                    avg_l2 = best.get("avg_l2")
                    min_l2 = best.get("min_l2")
                    if n_params is None and alias in train_configs:
                        n_params = train_configs[alias].get("trainable_params")
                    break

        if auc is None:
            continue

        layers.append(n_layers)
        aucs.append(auc)
        avg_l2s.append(avg_l2 if avg_l2 is not None else float("nan"))
        min_l2s.append(min_l2 if min_l2 is not None else float("nan"))
        params.append(n_params if n_params is not None else float("nan"))

    if not layers:
        print("  [decoder_depth] no matching runs/evals found, skipping")
        return

    x = np.array(layers, dtype=float)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    fig.suptitle("Decoder Depth Ablation (ViT-B/14)", fontsize=13, fontweight="bold", y=1.01)

    specs = [
        (axes[0], aucs, "AUC", "#2563eb"),
        (axes[1], avg_l2s, "Avg L2", "#dc2626"),
        (axes[2], min_l2s, "Min L2", "#16a34a"),
        (axes[3], params, "Trainable Params", "#7c3aed"),
    ]

    for ax, vals, ylabel, color in specs:
        ax.plot(x, vals, marker="o", linewidth=2, color=color)
        ax.set_xlabel("Decoder Layers")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontsize=10)
        ax.set_xticks(layers)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
        if ylabel == "Trainable Params":
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v / 1e6:.2f}M"))

    fig.tight_layout()
    _savefig(fig, out_dir / "decoder_depth_ablation.png", dpi)


_PROMPT_CONFIGS = [
    ("Intact ViT-B\n(w/ prompt)", ("retrained_vitb",), "vitb_gazefollow", True),
    ("Bbox Jitter\n0.25", ("retrained_vitb_jitter_0.25", "vitb_jitter_0.25"), None, False),
    ("Bbox Jitter\n0.5", ("retrained_vitb_jitter_0.5", "vitb_jitter_0.5"), None, False),
    ("Retrained\nNo-Prompt", ("vitb_no_prompt",), "vitb_no_prompt", False),
    (
        "No Head\nPrompt\n(zero-shot)",
        ("retrained_vitb_prompt_drop", "vitb_prompt_drop"),
        None,
        False,
    ),
    ("Swapped\nBoxes", ("retrained_vitb_swap_boxes", "vitb_swap_boxes"), None, False),
]


def _pick_prompt_report(
    eval_reports: dict[str, dict],
    stem_candidates: tuple[str, ...],
    require_unperturbed: bool,
) -> dict | None:
    for cand in stem_candidates:
        exact = eval_reports.get(cand)
        if exact is not None and (not require_unperturbed or not _is_perturbed(exact)):
            return exact
        for stem, rep in eval_reports.items():
            if require_unperturbed and _is_perturbed(rep):
                continue
            if cand in stem:
                return rep
    return None


def collect_head_prompt_perturbation(
    runs: dict[str, list[dict]],
    eval_reports: dict[str, dict],
) -> list[dict]:
    """Select consistent ViT-B head-prompt and perturbation rows without mixing checkpoints."""
    rows: list[dict] = []
    for label, stem_candidates, run_fallback, require_unperturbed in _PROMPT_CONFIGS:
        auc = avg_l2 = min_l2 = None

        rep = _pick_prompt_report(eval_reports, stem_candidates, require_unperturbed)
        if rep is not None:
            auc = rep.get("auc")
            avg_l2 = rep.get("avg_l2")
            min_l2 = rep.get("min_l2")

        if auc is None and run_fallback and run_fallback in runs:
            best = max(runs[run_fallback], key=lambda r: r.get("auc", -1))
            auc = best.get("auc")
            avg_l2 = best.get("avg_l2")
            min_l2 = best.get("min_l2")

        if auc is None:
            continue

        rows.append(
            {
                "label": label,
                "auc": auc,
                "avg_l2": avg_l2 if avg_l2 is not None else float("nan"),
                "min_l2": min_l2 if min_l2 is not None else float("nan"),
            }
        )
    return rows


def plot_head_prompt_perturbation(
    runs: dict[str, list[dict]],
    eval_reports: dict[str, dict],
    out_dir: Path,
    dpi: int,
) -> None:
    """Side-by-side AUC / Avg L2 / Min L2 bar chart across prompt/perturbation conditions."""
    rows = collect_head_prompt_perturbation(runs, eval_reports)
    if not rows:
        print("  [head_prompt_perturbation] no matching data found, skipping")
        return

    labels = [r["label"] for r in rows]
    aucs = [r["auc"] for r in rows]
    avg_l2s = [r["avg_l2"] for r in rows]
    min_l2s = [r["min_l2"] for r in rows]

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.suptitle(
        "Head-Prompt and Perturbation Robustness (ViT-B/14)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    for ax, vals, ylabel, color in [
        (axes[0], aucs, "AUC", "#2563eb"),
        (axes[1], avg_l2s, "Avg L2", "#dc2626"),
        (axes[2], min_l2s, "Min L2", "#16a34a"),
    ]:
        bars = ax.bar(x, vals, width=0.55, color=color, alpha=0.82, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontsize=10)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
        for bar, val in zip(bars, vals, strict=True):
            if np.isfinite(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.001,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

    fig.tight_layout()
    _savefig(fig, out_dir / "head_prompt_perturbation.png", dpi)


def plot_latency_scaling(
    eval_reports: dict[str, dict],
    out_dir: Path,
    dpi: int,
) -> None:
    """Total ms and ms/person vs N people from eval --latency-audit reports."""
    series: list[tuple[str, list[dict]]] = []
    for stem, rep in eval_reports.items():
        lat = rep.get("multiperson_latency")
        if isinstance(lat, list) and lat:
            series.append((stem, lat))

    if not series:
        print("  [latency_scaling] no multiperson_latency data found, skipping")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Multi-Person Latency Scaling", fontsize=13, fontweight="bold", y=1.01)

    for i, (stem, lat_rows) in enumerate(series):
        ns = [r["num_people"] for r in lat_rows]
        total_ms = [r["total_ms"] for r in lat_rows]
        ms_pp = [r["ms_per_person"] for r in lat_rows]

        ax1.plot(ns, total_ms, marker="o", linewidth=2, color=_color(i), label=stem)
        ax2.plot(ns, ms_pp, marker="o", linewidth=2, color=_color(i), label=stem)

    for ax, ylabel in [(ax1, "Total ms"), (ax2, "ms / Person")]:
        ax.set_xlabel("Number of People (N)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontsize=10)
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v)}"))
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
        ax.legend(fontsize=8)

    fig.tight_layout()
    _savefig(fig, out_dir / "latency_scaling.png", dpi)


_BACKBONE_MATCHERS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "DINOv2 ViT-S/14": (("dinov2_vits14",), ("vits",)),
    "DINOv2 ViT-B/14": (("dinov2_vitb14",), ("vitb", "retrained_vitb", "official_vitb")),
    "DINOv2 ViT-L/14": (("dinov2_vitl14",), ("vitl", "official_vitl")),
    "CLIP": (("clip",), ("clip",)),
    "SigLIP": (("siglip",), ("siglip",)),
    "MAE": (("mae",), ("mae",)),
}


def _match_backbone(stem: str, report: dict, backbone_keys: tuple[str, ...], stem_keys: tuple[str, ...]) -> bool:
    bb = str(report.get("backbone", "")).lower()
    if bb:
        return any(k in bb for k in backbone_keys)
    low = stem.lower()
    return any(k in low for k in stem_keys)


def plot_backbone_comparison(
    eval_reports: dict[str, dict],
    out_dir: Path,
    dpi: int,
) -> None:
    """AUC / Avg L2 / Min L2 grouped bar chart across unperturbed backbone evaluations."""
    labels, aucs, avg_l2s, min_l2s = [], [], [], []

    for backbone_label, (bb_keys, stem_keys) in _BACKBONE_MATCHERS.items():
        best_auc = best_avg_l2 = best_min_l2 = None
        for stem, rep in eval_reports.items():
            if _is_perturbed(rep):
                continue
            if not _match_backbone(stem, rep, bb_keys, stem_keys):
                continue
            auc = rep.get("auc")
            if auc is None:
                continue
            if best_auc is None or auc > best_auc:
                best_auc = auc
                best_avg_l2 = rep.get("avg_l2")
                best_min_l2 = rep.get("min_l2")
        if best_auc is None:
            continue
        labels.append(backbone_label)
        aucs.append(best_auc)
        avg_l2s.append(best_avg_l2 if best_avg_l2 is not None else float("nan"))
        min_l2s.append(best_min_l2 if best_min_l2 is not None else float("nan"))

    if not labels:
        print("  [backbone_comparison] no matching eval reports found, skipping")
        return

    x = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.5), 5))
    fig.suptitle("Backbone Comparison on GazeFollow Test", fontsize=13, fontweight="bold", y=1.01)

    b1 = ax.bar(x - width, aucs, width, label="AUC", color="#2563eb", alpha=0.85)
    b2 = ax.bar(x, avg_l2s, width, label="Avg L2", color="#dc2626", alpha=0.85)
    b3 = ax.bar(x + width, min_l2s, width, label="Min L2", color="#16a34a", alpha=0.85)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.001,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Metric Value")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
    fig.tight_layout()
    _savefig(fig, out_dir / "backbone_comparison.png", dpi)


def write_summary_table(
    eval_reports: dict[str, dict],
    runs: dict[str, list[dict]],
    out_dir: Path,
    train_configs: dict[str, dict] | None = None,
) -> None:
    """Write a markdown table aggregating all available eval metrics."""
    train_configs = train_configs or {}
    rows: list[dict] = []

    for stem, rep in sorted(eval_reports.items()):
        if "auc" not in rep:
            continue
        rows.append(
            {
                "run": stem,
                "backbone": rep.get("backbone", "-"),
                "auc": rep.get("auc"),
                "avg_l2": rep.get("avg_l2"),
                "min_l2": rep.get("min_l2"),
                "trainable_params": rep.get("trainable_params"),
                "source": "eval JSON",
            }
        )

    covered_runs = {r["run"] for r in rows}
    for run_name, records in sorted(runs.items()):
        if run_name in covered_runs:
            continue
        auc_records = [r for r in records if "auc" in r]
        if not auc_records:
            continue
        best = max(auc_records, key=lambda r: r["auc"])
        cfg = train_configs.get(run_name, {})
        rows.append(
            {
                "run": run_name,
                "backbone": cfg.get("backbone", "-"),
                "auc": best.get("auc"),
                "avg_l2": best.get("avg_l2"),
                "min_l2": best.get("min_l2"),
                "trainable_params": cfg.get("trainable_params"),
                "source": "train log (best epoch)",
            }
        )

    if not rows:
        print("  [summary_table] no data, skipping")
        return

    def _fmt(v, fmt=".4f"):
        return f"{v:{fmt}}" if v is not None and np.isfinite(float(v)) else "-"

    def _fmt_params(v):
        if v is None:
            return "-"
        v = int(v)
        return f"{v / 1e6:.3f}M" if v >= 1_000_000 else f"{v:,}"

    header = "| Run | Backbone | AUC | Avg L2 | Min L2 | Trainable Params | Source |"
    sep = "|---|---|---:|---:|---:|---:|---|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['backbone']} "
            f"| {_fmt(r['auc'])} | {_fmt(r['avg_l2'])} | {_fmt(r['min_l2'])} "
            f"| {_fmt_params(r['trainable_params'])} | {r['source']} |"
        )

    out_path = out_dir / "summary_table.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  saved: {out_path}")


def generate_all(
    train_dir: Path,
    eval_dir: Path,
    out_dir: Path,
    dpi: int = 150,
) -> None:
    """Discover training logs and eval reports and write all figures and summary table."""
    print(f"Discovering training runs under: {train_dir}")
    runs = discover_train_runs(train_dir)
    train_configs = discover_train_configs(train_dir)
    print(f"  found {len(runs)} run(s): {list(runs)}")

    print(f"Discovering eval reports under: {eval_dir}")
    eval_reports = discover_eval_reports(eval_dir)
    print(f"  found {len(eval_reports)} report(s): {list(eval_reports)}")

    print("Generating figures...")
    plot_training_curves(runs, out_dir, dpi)
    plot_decoder_depth_ablation(runs, eval_reports, out_dir, dpi, train_configs=train_configs)
    plot_head_prompt_perturbation(runs, eval_reports, out_dir, dpi)
    plot_latency_scaling(eval_reports, out_dir, dpi)
    plot_backbone_comparison(eval_reports, out_dir, dpi)
    write_summary_table(eval_reports, runs, out_dir, train_configs=train_configs)
    print("Done.")
