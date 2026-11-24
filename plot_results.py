"""Aggregate training logs and evaluation reports into report-ready figures and tables.

Reads:
  runs/train/*/log.jsonl      — per-step and per-epoch JSONL logs written by train.py
  runs/eval/*.json            — evaluation reports written by eval.py

Writes (all under runs/figures/ by default):
  training_curves.png         — BCE loss, AUC, Avg L2, Min L2 vs epoch for every run
  decoder_depth_ablation.png  — AUC / L2 / param count vs transformer decoder layers (1-4)
  head_prompt_perturbation.png — side-by-side bar chart: intact, no-prompt, jitter, swap
  latency_scaling.png         — total ms and ms/person vs number of people (N=1..16)
  backbone_comparison.png     — AUC / L2 bar chart across backbone families
  summary_table.md            — markdown table of all eval results

Usage:
  python plot_results.py [--train-dir runs/train] [--eval-dir runs/eval]
                         [--out-dir runs/figures] [--dpi 150] [--no-show]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

matplotlib.use("Agg")  # headless-safe default; overridden by --show at the end

# ─────────────────────────── palette ──────────────────────────────────────────
_COLORS = [
    "#2563eb",  # blue
    "#dc2626",  # red
    "#16a34a",  # green
    "#d97706",  # amber
    "#7c3aed",  # violet
    "#0891b2",  # cyan
    "#db2777",  # pink
    "#65a30d",  # lime
]


def _color(i: int) -> str:
    return _COLORS[i % len(_COLORS)]


# ─────────────────────────── I/O helpers ──────────────────────────────────────

def _load_jsonl(path: Path) -> list[dict]:
    """Return all JSON objects from a JSONL file; silently skip malformed lines."""
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return records


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _discover_train_runs(train_dir: Path) -> dict[str, list[dict]]:
    """Return {run_name: [epoch_records]} for every log.jsonl found under train_dir."""
    runs: dict[str, list[dict]] = {}
    if not train_dir.exists():
        return runs
    for log_path in sorted(train_dir.glob("*/log.jsonl")):
        run_name = log_path.parent.name
        all_records = _load_jsonl(log_path)
        epoch_records = [r for r in all_records if r.get("event") == "epoch"]
        if epoch_records:
            runs[run_name] = epoch_records
    return runs


def _discover_eval_reports(eval_dir: Path) -> dict[str, dict]:
    """Return {stem: report_dict} for every *.json found under eval_dir."""
    reports: dict[str, dict] = {}
    if not eval_dir.exists():
        return reports
    for p in sorted(eval_dir.glob("*.json")):
        try:
            reports[p.stem] = _load_json(p)
        except (json.JSONDecodeError, OSError):
            pass
    return reports


def _savefig(fig: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {path}")


# ─────────────────────────── Figure 1: training curves ───────────────────────

def plot_training_curves(
    runs: dict[str, list[dict]],
    out_dir: Path,
    dpi: int,
) -> None:
    """Four-panel training/validation curve plot for all runs in `runs`."""
    if not runs:
        print("  [training_curves] no epoch logs found — skipping")
        return

    metrics = [
        ("train_loss", "Train BCE Loss", False),
        ("auc", "Test AUC ↑", True),
        ("avg_l2", "Test Avg L2 ↓", False),
        ("min_l2", "Test Min L2 ↓", False),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle("Training & Validation Curves", fontsize=13, fontweight="bold", y=1.01)

    for col, (key, label, higher_is_better) in enumerate(metrics):
        ax = axes[col]
        for i, (run_name, records) in enumerate(runs.items()):
            epochs = [r["epoch"] for r in records if key in r]
            vals = [r[key] for r in records if key in r]
            if not epochs:
                continue
            ax.plot(epochs, vals, marker="o", markersize=3, linewidth=1.5,
                    color=_color(i), label=run_name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(label, fontsize=10)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
        if col == 0:
            ax.legend(fontsize=7, loc="upper right")

    fig.tight_layout()
    _savefig(fig, out_dir / "training_curves.png", dpi)


# ─────────────────────────── Figure 2: decoder depth ablation ────────────────

_DEPTH_RUN_MAP = {
    1: "vitb_1layer",
    2: "vitb_2layer",
    3: "vitb_gazefollow",  # 3-layer baseline
    4: "vitb_4layer",
}


def plot_decoder_depth_ablation(
    runs: dict[str, list[dict]],
    eval_reports: dict[str, dict],
    out_dir: Path,
    dpi: int,
) -> None:
    """AUC, Avg L2, Min L2, and trainable params vs decoder depth (1-4 layers)."""
    layers, aucs, avg_l2s, min_l2s, params = [], [], [], [], []

    for n_layers, run_name in sorted(_DEPTH_RUN_MAP.items()):
        # Prefer final eval JSON over last epoch log entry
        auc = avg_l2 = min_l2 = n_params = None

        # Search eval_reports for a matching run
        for stem, rep in eval_reports.items():
            if run_name in stem:
                auc = rep.get("auc")
                avg_l2 = rep.get("avg_l2")
                min_l2 = rep.get("min_l2")
                n_params = rep.get("trainable_params")
                break

        # Fall back to best epoch metric from training log
        if auc is None and run_name in runs:
            best = max(runs[run_name], key=lambda r: r.get("auc", -1))
            auc = best.get("auc")
            avg_l2 = best.get("avg_l2")
            min_l2 = best.get("min_l2")

        if auc is None:
            continue

        layers.append(n_layers)
        aucs.append(auc)
        avg_l2s.append(avg_l2 if avg_l2 is not None else float("nan"))
        min_l2s.append(min_l2 if min_l2 is not None else float("nan"))
        params.append(n_params if n_params is not None else float("nan"))

    if not layers:
        print("  [decoder_depth] no matching runs/evals found — skipping")
        return

    x = np.array(layers, dtype=float)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    fig.suptitle("Decoder Depth Ablation (ViT-B/14)", fontsize=13, fontweight="bold", y=1.01)

    specs = [
        (axes[0], aucs, "AUC ↑", "#2563eb"),
        (axes[1], avg_l2s, "Avg L2 ↓", "#dc2626"),
        (axes[2], min_l2s, "Min L2 ↓", "#16a34a"),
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
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1e6:.2f}M"))

    fig.tight_layout()
    _savefig(fig, out_dir / "decoder_depth_ablation.png", dpi)


# ─────────────────────────── Figure 3: head-prompt & perturbation ─────────────

_PROMPT_CONFIGS = [
    # (label, eval_stem_substring, run_name_fallback)
    ("Intact ViT-B\n(w/ prompt)", "retrained_vitb", "vitb_gazefollow"),
    ("No Head\nPrompt\n(zero-shot)", "vitb_prompt_drop", None),
    ("Retrained\nNo-Prompt", None, "vitb_no_prompt"),
    ("Bbox Jitter\n0.25", "vitb_jitter_0.25", None),
    ("Swapped\nBoxes", "vitb_swap_boxes", None),
]


def plot_head_prompt_perturbation(
    runs: dict[str, list[dict]],
    eval_reports: dict[str, dict],
    out_dir: Path,
    dpi: int,
) -> None:
    """Side-by-side AUC / Avg L2 / Min L2 bar chart across prompt/perturbation conditions."""
    labels, aucs, avg_l2s, min_l2s = [], [], [], []

    for label, eval_stem_part, run_fallback in _PROMPT_CONFIGS:
        auc = avg_l2 = min_l2 = None

        if eval_stem_part is not None:
            for stem, rep in eval_reports.items():
                if eval_stem_part in stem:
                    auc = rep.get("auc")
                    avg_l2 = rep.get("avg_l2")
                    min_l2 = rep.get("min_l2")
                    break

        if auc is None and run_fallback and run_fallback in runs:
            best = max(runs[run_fallback], key=lambda r: r.get("auc", -1))
            auc = best.get("auc")
            avg_l2 = best.get("avg_l2")
            min_l2 = best.get("min_l2")

        if auc is None:
            continue

        labels.append(label)
        aucs.append(auc)
        avg_l2s.append(avg_l2 if avg_l2 is not None else float("nan"))
        min_l2s.append(min_l2 if min_l2 is not None else float("nan"))

    if not labels:
        print("  [head_prompt_perturbation] no matching data found — skipping")
        return

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.suptitle("Head-Prompt & Perturbation Robustness (ViT-B/14)", fontsize=13,
                 fontweight="bold", y=1.01)

    for ax, vals, ylabel, color, is_higher_better in [
        (axes[0], aucs, "AUC", "#2563eb", True),
        (axes[1], avg_l2s, "Avg L2", "#dc2626", False),
        (axes[2], min_l2s, "Min L2", "#16a34a", False),
    ]:
        bars = ax.bar(x, vals, width=0.55, color=color, alpha=0.82, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontsize=10)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    _savefig(fig, out_dir / "head_prompt_perturbation.png", dpi)


# ─────────────────────────── Figure 4: latency scaling ───────────────────────

def plot_latency_scaling(
    eval_reports: dict[str, dict],
    out_dir: Path,
    dpi: int,
) -> None:
    """Total ms and ms/person vs N people from eval.py --latency-audit reports."""
    # Gather all latency series from any report that has multiperson_latency
    series: list[tuple[str, list[dict]]] = []
    for stem, rep in eval_reports.items():
        lat = rep.get("multiperson_latency")
        if lat and isinstance(lat, list) and lat:
            series.append((stem, lat))

    if not series:
        print("  [latency_scaling] no multiperson_latency data found — skipping")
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


# ─────────────────────────── Figure 5: backbone comparison ───────────────────

# Canonical backbone display names and the eval stem substrings that match them
_BACKBONE_STEMS = {
    "DINOv2 ViT-S/14": "vits",
    "DINOv2 ViT-B/14": ["vitb", "retrained_vitb", "official_vitb"],
    "DINOv2 ViT-L/14": ["vitl", "official_vitl"],
    "CLIP": "clip",
    "SigLIP": "siglip",
    "MAE": "mae",
}


def _match_backbone(stem: str, patterns) -> bool:
    if isinstance(patterns, str):
        return patterns in stem
    return any(p in stem for p in patterns)


def plot_backbone_comparison(
    eval_reports: dict[str, dict],
    out_dir: Path,
    dpi: int,
) -> None:
    """AUC / Avg L2 / Min L2 grouped bar chart across backbone families."""
    labels, aucs, avg_l2s, min_l2s = [], [], [], []

    for backbone_label, patterns in _BACKBONE_STEMS.items():
        best_auc = best_avg_l2 = best_min_l2 = None
        for stem, rep in eval_reports.items():
            if not _match_backbone(stem, patterns):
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
        print("  [backbone_comparison] no matching eval reports found — skipping")
        return

    x = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.5), 5))
    fig.suptitle("Backbone Comparison on GazeFollow Test", fontsize=13,
                 fontweight="bold", y=1.01)

    b1 = ax.bar(x - width, aucs, width, label="AUC ↑", color="#2563eb", alpha=0.85)
    b2 = ax.bar(x, avg_l2s, width, label="Avg L2 ↓", color="#dc2626", alpha=0.85)
    b3 = ax.bar(x + width, min_l2s, width, label="Min L2 ↓", color="#16a34a", alpha=0.85)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.001,
                        f"{h:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Metric Value")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
    fig.tight_layout()
    _savefig(fig, out_dir / "backbone_comparison.png", dpi)


# ─────────────────────────── Markdown summary table ──────────────────────────

def write_summary_table(
    eval_reports: dict[str, dict],
    runs: dict[str, list[dict]],
    out_dir: Path,
) -> None:
    """Write a markdown table of all available eval metrics."""
    rows: list[dict] = []

    # From eval JSON reports
    for stem, rep in sorted(eval_reports.items()):
        if "auc" not in rep:
            continue
        rows.append({
            "run": stem,
            "backbone": rep.get("backbone", "—"),
            "auc": rep.get("auc"),
            "avg_l2": rep.get("avg_l2"),
            "min_l2": rep.get("min_l2"),
            "trainable_params": rep.get("trainable_params"),
            "source": "eval JSON",
        })

    # From training logs (best epoch AUC), only if no eval JSON covers that run
    covered_runs = {r["run"] for r in rows}
    for run_name, records in sorted(runs.items()):
        if run_name in covered_runs:
            continue
        auc_records = [r for r in records if "auc" in r]
        if not auc_records:
            continue
        best = max(auc_records, key=lambda r: r["auc"])
        rows.append({
            "run": run_name,
            "backbone": "—",
            "auc": best.get("auc"),
            "avg_l2": best.get("avg_l2"),
            "min_l2": best.get("min_l2"),
            "trainable_params": None,
            "source": "train log (best epoch)",
        })

    if not rows:
        print("  [summary_table] no data — skipping")
        return

    def _fmt(v, fmt=".4f"):
        return f"{v:{fmt}}" if v is not None and np.isfinite(float(v)) else "—"

    def _fmt_params(v):
        if v is None:
            return "—"
        v = int(v)
        return f"{v / 1e6:.3f}M" if v >= 1_000_000 else f"{v:,}"

    header = "| Run | Backbone | AUC ↑ | Avg L2 ↓ | Min L2 ↓ | Trainable Params | Source |"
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
    print(f"  saved → {out_path}")


# ─────────────────────────── CLI ──────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Generate figures and tables from training logs and eval reports.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--train-dir", type=Path, default=Path("runs/train"),
                    help="Root directory containing per-run sub-folders with log.jsonl files.")
    ap.add_argument("--eval-dir", type=Path, default=Path("runs/eval"),
                    help="Directory containing eval *.json report files.")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/figures"),
                    help="Output directory for figures and the markdown summary table.")
    ap.add_argument("--dpi", type=int, default=150,
                    help="DPI for saved figures.")
    ap.add_argument("--show", action="store_true",
                    help="Display figures interactively after saving (requires a display).")
    return ap


def run(
    train_dir: Path,
    eval_dir: Path,
    out_dir: Path,
    dpi: int = 150,
) -> None:
    """Main entry point for programmatic use and testing."""
    print(f"Discovering training runs under: {train_dir}")
    runs = _discover_train_runs(train_dir)
    print(f"  found {len(runs)} run(s): {list(runs)}")

    print(f"Discovering eval reports under: {eval_dir}")
    eval_reports = _discover_eval_reports(eval_dir)
    print(f"  found {len(eval_reports)} report(s): {list(eval_reports)}")

    print("Generating figures…")
    plot_training_curves(runs, out_dir, dpi)
    plot_decoder_depth_ablation(runs, eval_reports, out_dir, dpi)
    plot_head_prompt_perturbation(runs, eval_reports, out_dir, dpi)
    plot_latency_scaling(eval_reports, out_dir, dpi)
    plot_backbone_comparison(eval_reports, out_dir, dpi)
    write_summary_table(eval_reports, runs, out_dir)
    print("Done.")


def main() -> None:
    args = build_parser().parse_args()
    run(train_dir=args.train_dir, eval_dir=args.eval_dir, out_dir=args.out_dir, dpi=args.dpi)
    if args.show:
        matplotlib.use("TkAgg")
        plt.show()


if __name__ == "__main__":
    main()
