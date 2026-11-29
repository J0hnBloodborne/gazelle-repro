"""Unit tests for plot_results.py using synthetic log.jsonl and eval.json fixtures.

All tests run entirely in a temporary directory — no real runs/ data needed.
"""
from __future__ import annotations

import json
from pathlib import Path

import gazelle.plotting as pr

# ─────────────────────────── fixtures ─────────────────────────────────────────

def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(rec) + "\n" for rec in records)


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _make_epoch_records(n_epochs: int = 5, run_name: str = "run") -> list[dict]:
    return [
        {
            "event": "epoch",
            "epoch": e,
            "train_loss": round(0.5 - 0.03 * e, 5),
            "auc": round(0.90 + 0.01 * e, 4),
            "avg_l2": round(0.15 - 0.005 * e, 4),
            "min_l2": round(0.06 - 0.002 * e, 4),
            "elapsed_hours": round(e * 0.4, 3),
            "best_min_l2": round(0.06 - 0.002 * e, 5),
        }
        for e in range(n_epochs)
    ]


def _make_eval_report(
    backbone: str = "dinov2_vitb14",
    auc: float = 0.956,
    avg_l2: float = 0.104,
    min_l2: float = 0.045,
    trainable_params: int = 2_826_752,
    latency: bool = False,
) -> dict:
    rep: dict = {
        "backbone": backbone,
        "ckpt": "runs/ckpts/fake.pt",
        "precision": "bf16",
        "no_head_prompt": False,
        "bbox_jitter": 0.0,
        "swap_bboxes": False,
        "total_params": 90_000_000,
        "backbone_params": 90_000_000 - trainable_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(100.0 * trainable_params / 90_000_000, 2),
        "auc": auc,
        "avg_l2": avg_l2,
        "min_l2": min_l2,
        "num_heads": 4782,
        "num_images": 1304,
        "eval_sec": 42.0,
    }
    if latency:
        rep["multiperson_latency"] = [
            {"num_people": n, "total_ms": round(10.0 + 2.0 * n, 2),
             "ms_per_person": round((10.0 + 2.0 * n) / n, 2)}
            for n in [1, 2, 4, 8, 16]
        ]
    return rep


# ─────────────────────────── I/O helper tests ─────────────────────────────────

def test_load_jsonl_returns_all_valid_records(tmp_path):
    p = tmp_path / "log.jsonl"
    records = [{"event": "train", "step": i} for i in range(10)]
    _write_jsonl(p, records)
    loaded = pr.load_jsonl(p)
    assert len(loaded) == 10
    assert loaded[5]["step"] == 5


def test_load_jsonl_skips_malformed_lines(tmp_path):
    p = tmp_path / "log.jsonl"
    p.write_text('{"a":1}\nNOT JSON\n{"b":2}\n', encoding="utf-8")
    loaded = pr.load_jsonl(p)
    assert len(loaded) == 2
    assert loaded[0]["a"] == 1
    assert loaded[1]["b"] == 2


def test_discover_train_runs_finds_epoch_records(tmp_path):
    train_dir = tmp_path / "train"
    for run_name in ("vitb_gazefollow", "vitb_no_prompt"):
        records = _make_epoch_records(run_name=run_name)
        # add some non-epoch records to make sure filtering works
        all_records = [{"event": "train", "step": 1, "loss": 0.4}, *records]
        _write_jsonl(train_dir / run_name / "log.jsonl", all_records)

    runs = pr.discover_train_runs(train_dir)
    assert set(runs.keys()) == {"vitb_gazefollow", "vitb_no_prompt"}
    assert all(r["event"] == "epoch" for r in runs["vitb_gazefollow"])


def test_discover_train_runs_empty_when_no_dir(tmp_path):
    runs = pr.discover_train_runs(tmp_path / "nonexistent")
    assert runs == {}


def test_discover_eval_reports_finds_json_files(tmp_path):
    eval_dir = tmp_path / "eval"
    _write_json(eval_dir / "retrained_vitb.json", _make_eval_report())
    _write_json(eval_dir / "official_vitl.json", _make_eval_report(backbone="dinov2_vitl14"))
    reports = pr.discover_eval_reports(eval_dir)
    assert set(reports.keys()) == {"retrained_vitb", "official_vitl"}


def test_discover_eval_reports_empty_when_no_dir(tmp_path):
    reports = pr.discover_eval_reports(tmp_path / "nonexistent")
    assert reports == {}


# ─────────────────────────── training curves ──────────────────────────────────

def test_plot_training_curves_creates_png(tmp_path):
    train_dir = tmp_path / "train"
    _write_jsonl(train_dir / "vitb_gazefollow" / "log.jsonl", _make_epoch_records())
    runs = pr.discover_train_runs(train_dir)
    out_dir = tmp_path / "figures"
    pr.plot_training_curves(runs, out_dir, dpi=72)
    assert (out_dir / "training_curves.png").exists()


def test_plot_training_curves_no_runs_does_not_crash(tmp_path):
    # Should print a skip message and return without raising
    pr.plot_training_curves({}, tmp_path / "figures", dpi=72)
    assert not (tmp_path / "figures" / "training_curves.png").exists()


def test_plot_training_curves_multiple_runs(tmp_path):
    train_dir = tmp_path / "train"
    for name in ("run_a", "run_b", "run_c"):
        _write_jsonl(train_dir / name / "log.jsonl", _make_epoch_records(run_name=name))
    runs = pr.discover_train_runs(train_dir)
    out_dir = tmp_path / "figures"
    pr.plot_training_curves(runs, out_dir, dpi=72)
    assert (out_dir / "training_curves.png").exists()


# ─────────────────────────── decoder depth ablation ──────────────────────────

def test_plot_decoder_depth_uses_eval_json_over_log(tmp_path):
    """When both a training log and eval JSON exist, the eval JSON wins."""
    train_dir = tmp_path / "train"
    _write_jsonl(
        train_dir / "vitb_gazefollow" / "log.jsonl",
        _make_epoch_records(run_name="vitb_gazefollow"),
    )
    eval_dir = tmp_path / "eval"
    _write_json(eval_dir / "retrained_vitb.json", _make_eval_report(auc=0.9561))
    runs = pr.discover_train_runs(train_dir)
    reports = pr.discover_eval_reports(eval_dir)
    out_dir = tmp_path / "figures"
    pr.plot_decoder_depth_ablation(runs, reports, out_dir, dpi=72)
    assert (out_dir / "decoder_depth_ablation.png").exists()


def test_plot_decoder_depth_fallback_to_log(tmp_path):
    """When no eval JSON is present, falls back to best-epoch from training log."""
    train_dir = tmp_path / "train"
    _write_jsonl(
        train_dir / "vitb_gazefollow" / "log.jsonl",
        _make_epoch_records(n_epochs=3, run_name="vitb_gazefollow"),
    )
    runs = pr.discover_train_runs(train_dir)
    out_dir = tmp_path / "figures"
    pr.plot_decoder_depth_ablation(runs, {}, out_dir, dpi=72)
    assert (out_dir / "decoder_depth_ablation.png").exists()


def test_plot_decoder_depth_no_data_does_not_crash(tmp_path):
    pr.plot_decoder_depth_ablation({}, {}, tmp_path / "figures", dpi=72)
    assert not (tmp_path / "figures" / "decoder_depth_ablation.png").exists()


def test_plot_decoder_depth_all_four_layers(tmp_path):
    train_dir = tmp_path / "train"
    eval_dir = tmp_path / "eval"
    for n, name in [(1, "vitb_1layer"), (2, "vitb_2layer"),
                    (3, "vitb_gazefollow"), (4, "vitb_4layer")]:
        _write_jsonl(train_dir / name / "log.jsonl", _make_epoch_records(run_name=name))
        _write_json(eval_dir / f"{name}.json", _make_eval_report(auc=0.90 + 0.01 * n))
    runs = pr.discover_train_runs(train_dir)
    reports = pr.discover_eval_reports(eval_dir)
    out_dir = tmp_path / "figures"
    pr.plot_decoder_depth_ablation(runs, reports, out_dir, dpi=72)
    assert (out_dir / "decoder_depth_ablation.png").exists()


# ─────────────────────────── head-prompt & perturbation ───────────────────────

def test_plot_head_prompt_perturbation_creates_png(tmp_path):
    eval_dir = tmp_path / "eval"
    _write_json(eval_dir / "retrained_vitb.json", _make_eval_report(auc=0.956))
    _write_json(eval_dir / "vitb_prompt_drop.json", _make_eval_report(auc=0.930))
    _write_json(eval_dir / "vitb_jitter_0.25.json", _make_eval_report(auc=0.940))
    _write_json(eval_dir / "vitb_swap_boxes.json", _make_eval_report(auc=0.800))
    train_dir = tmp_path / "train"
    _write_jsonl(
        train_dir / "vitb_no_prompt" / "log.jsonl",
        _make_epoch_records(run_name="vitb_no_prompt"),
    )
    runs = pr.discover_train_runs(train_dir)
    reports = pr.discover_eval_reports(eval_dir)
    out_dir = tmp_path / "figures"
    pr.plot_head_prompt_perturbation(runs, reports, out_dir, dpi=72)
    assert (out_dir / "head_prompt_perturbation.png").exists()


def test_plot_head_prompt_no_data_does_not_crash(tmp_path):
    pr.plot_head_prompt_perturbation({}, {}, tmp_path / "figures", dpi=72)
    assert not (tmp_path / "figures" / "head_prompt_perturbation.png").exists()


# ─────────────────────────── latency scaling ──────────────────────────────────

def test_plot_latency_scaling_creates_png(tmp_path):
    eval_dir = tmp_path / "eval"
    _write_json(eval_dir / "official_vitb.json", _make_eval_report(latency=True))
    reports = pr.discover_eval_reports(eval_dir)
    out_dir = tmp_path / "figures"
    pr.plot_latency_scaling(reports, out_dir, dpi=72)
    assert (out_dir / "latency_scaling.png").exists()


def test_plot_latency_scaling_multiple_models(tmp_path):
    eval_dir = tmp_path / "eval"
    _write_json(eval_dir / "vitb_lat.json", _make_eval_report(backbone="dinov2_vitb14", latency=True))
    _write_json(eval_dir / "vitl_lat.json", _make_eval_report(backbone="dinov2_vitl14", latency=True))
    reports = pr.discover_eval_reports(eval_dir)
    out_dir = tmp_path / "figures"
    pr.plot_latency_scaling(reports, out_dir, dpi=72)
    assert (out_dir / "latency_scaling.png").exists()


def test_plot_latency_no_data_does_not_crash(tmp_path):
    # Report without latency data
    eval_dir = tmp_path / "eval"
    _write_json(eval_dir / "retrained_vitb.json", _make_eval_report(latency=False))
    reports = pr.discover_eval_reports(eval_dir)
    pr.plot_latency_scaling(reports, tmp_path / "figures", dpi=72)
    assert not (tmp_path / "figures" / "latency_scaling.png").exists()


# ─────────────────────────── backbone comparison ──────────────────────────────

def test_plot_backbone_comparison_creates_png(tmp_path):
    eval_dir = tmp_path / "eval"
    _write_json(eval_dir / "retrained_vitb.json", _make_eval_report(
        backbone="dinov2_vitb14", auc=0.956))
    _write_json(eval_dir / "official_vitl.json", _make_eval_report(
        backbone="dinov2_vitl14", auc=0.958))
    reports = pr.discover_eval_reports(eval_dir)
    out_dir = tmp_path / "figures"
    pr.plot_backbone_comparison(reports, out_dir, dpi=72)
    assert (out_dir / "backbone_comparison.png").exists()


def test_plot_backbone_comparison_no_data_does_not_crash(tmp_path):
    pr.plot_backbone_comparison({}, tmp_path / "figures", dpi=72)
    assert not (tmp_path / "figures" / "backbone_comparison.png").exists()


def test_plot_backbone_comparison_picks_best_auc(tmp_path):
    """When two eval JSONs match the same backbone, the one with higher AUC wins."""
    eval_dir = tmp_path / "eval"
    _write_json(eval_dir / "vitb_epoch10.json", _make_eval_report(auc=0.950))
    _write_json(eval_dir / "retrained_vitb.json", _make_eval_report(auc=0.956))
    reports = pr.discover_eval_reports(eval_dir)
    out_dir = tmp_path / "figures"
    # Should not raise and should use AUC=0.956
    pr.plot_backbone_comparison(reports, out_dir, dpi=72)
    assert (out_dir / "backbone_comparison.png").exists()


# ─────────────────────────── summary table ────────────────────────────────────

def test_write_summary_table_creates_markdown(tmp_path):
    eval_dir = tmp_path / "eval"
    _write_json(eval_dir / "retrained_vitb.json", _make_eval_report(auc=0.9561))
    _write_json(eval_dir / "official_vitl.json", _make_eval_report(
        backbone="dinov2_vitl14", auc=0.9584, trainable_params=2_892_288))
    reports = pr.discover_eval_reports(eval_dir)
    out_dir = tmp_path / "figures"
    pr.write_summary_table(reports, {}, out_dir)
    md_path = out_dir / "summary_table.md"
    assert md_path.exists()
    content = md_path.read_text(encoding="utf-8")
    assert "AUC" in content
    assert "0.9561" in content
    assert "0.9584" in content


def test_write_summary_table_includes_training_log_fallback(tmp_path):
    """Runs without an eval JSON appear in the table via their training log."""
    train_dir = tmp_path / "train"
    _write_jsonl(
        train_dir / "vitb_no_prompt" / "log.jsonl",
        _make_epoch_records(n_epochs=3, run_name="vitb_no_prompt"),
    )
    runs = pr.discover_train_runs(train_dir)
    out_dir = tmp_path / "figures"
    pr.write_summary_table({}, runs, out_dir)
    content = (out_dir / "summary_table.md").read_text(encoding="utf-8")
    assert "vitb_no_prompt" in content
    assert "train log" in content


def test_write_summary_table_no_data_does_not_crash(tmp_path):
    pr.write_summary_table({}, {}, tmp_path / "figures")
    assert not (tmp_path / "figures" / "summary_table.md").exists()


def test_write_summary_table_no_duplicate_rows(tmp_path):
    """A run covered by eval JSON should not also appear via training log."""
    eval_dir = tmp_path / "eval"
    _write_json(eval_dir / "retrained_vitb.json", _make_eval_report(auc=0.956))
    train_dir = tmp_path / "train"
    _write_jsonl(
        train_dir / "vitb_gazefollow" / "log.jsonl",
        _make_epoch_records(run_name="vitb_gazefollow"),
    )
    reports = pr.discover_eval_reports(eval_dir)
    runs = pr.discover_train_runs(train_dir)
    out_dir = tmp_path / "figures"
    pr.write_summary_table(reports, runs, out_dir)
    content = (out_dir / "summary_table.md").read_text(encoding="utf-8")
    # retrained_vitb row is from eval JSON; vitb_gazefollow is NOT in reports,
    # so it should appear once via training log
    assert content.count("vitb_gazefollow") == 1


# ─────────────────────────── run() integration ────────────────────────────────

def test_run_end_to_end_with_all_data(tmp_path):
    """Full integration: run() with synthetic data produces all five figures + table."""
    train_dir = tmp_path / "train"
    eval_dir = tmp_path / "eval"
    out_dir = tmp_path / "figures"

    # Training logs: 3-layer baseline + depth ablations + no-prompt
    for run_name in ("vitb_gazefollow", "vitb_1layer", "vitb_2layer",
                     "vitb_4layer", "vitb_no_prompt"):
        _write_jsonl(train_dir / run_name / "log.jsonl",
                     _make_epoch_records(run_name=run_name))

    # Eval reports
    _write_json(eval_dir / "retrained_vitb.json",
                _make_eval_report(auc=0.9561, latency=True))
    _write_json(eval_dir / "official_vitl.json",
                _make_eval_report(backbone="dinov2_vitl14", auc=0.9584))
    _write_json(eval_dir / "vitb_prompt_drop.json", _make_eval_report(auc=0.930))
    _write_json(eval_dir / "vitb_jitter_0.25.json", _make_eval_report(auc=0.940))
    _write_json(eval_dir / "vitb_swap_boxes.json", _make_eval_report(auc=0.800))

    pr.generate_all(train_dir=train_dir, eval_dir=eval_dir, out_dir=out_dir, dpi=72)

    assert (out_dir / "training_curves.png").exists()
    assert (out_dir / "decoder_depth_ablation.png").exists()
    assert (out_dir / "head_prompt_perturbation.png").exists()
    assert (out_dir / "latency_scaling.png").exists()
    assert (out_dir / "backbone_comparison.png").exists()
    assert (out_dir / "summary_table.md").exists()


def test_run_empty_dirs_produces_no_figures(tmp_path):
    """run() with empty/missing dirs should not crash and produce no output."""
    out_dir = tmp_path / "figures"
    pr.generate_all(
        train_dir=tmp_path / "train",
        eval_dir=tmp_path / "eval",
        out_dir=out_dir,
        dpi=72,
    )
    png_files = list(out_dir.glob("*.png")) if out_dir.exists() else []
    assert png_files == []


def test_backbone_comparison_excludes_perturbed_eval_reports(tmp_path):
    eval_dir = tmp_path / "eval"
    perturbed = _make_eval_report(backbone="dinov2_vitb14", auc=0.81)
    perturbed["no_head_prompt"] = True
    _write_json(eval_dir / "vitb_prompt_drop.json", perturbed)
    jittered = _make_eval_report(backbone="dinov2_vitb14", auc=0.92)
    jittered["bbox_jitter"] = 0.25
    _write_json(eval_dir / "vitb_jitter_0.25.json", jittered)

    reports = pr.discover_eval_reports(eval_dir)
    out_dir = tmp_path / "figures"
    pr.plot_backbone_comparison(reports, out_dir, dpi=72)
    assert not (out_dir / "backbone_comparison.png").exists()


def test_decoder_depth_matches_retrained_vitb_and_config_fallback(tmp_path):
    train_dir = tmp_path / "train"
    eval_dir = tmp_path / "eval"
    _write_jsonl(train_dir / "vitb_1layer" / "log.jsonl", _make_epoch_records(n_epochs=2))
    _write_json(
        train_dir / "vitb_1layer" / "config.json",
        {"backbone": "dinov2_vitb14", "trainable_params": 1_248_768},
    )
    _write_json(eval_dir / "retrained_vitb.json", _make_eval_report(auc=0.955))

    runs = pr.discover_train_runs(train_dir)
    configs = pr.discover_train_configs(train_dir)
    reports = pr.discover_eval_reports(eval_dir)
    out_dir = tmp_path / "figures"
    pr.plot_decoder_depth_ablation(runs, reports, out_dir, dpi=72, train_configs=configs)
    assert (out_dir / "decoder_depth_ablation.png").exists()

    pr.write_summary_table(reports, runs, out_dir, train_configs=configs)
    md = (out_dir / "summary_table.md").read_text(encoding="utf-8")
    assert "1.249M" in md


def test_head_prompt_perturbation_prefers_vitb_no_prompt_eval_json(tmp_path):
    eval_dir = tmp_path / "eval"
    rep = _make_eval_report(auc=0.880)
    rep["no_head_prompt"] = True
    _write_json(eval_dir / "vitb_no_prompt.json", rep)
    reports = pr.discover_eval_reports(eval_dir)
    out_dir = tmp_path / "figures"
    pr.plot_head_prompt_perturbation({}, reports, out_dir, dpi=72)
    assert (out_dir / "head_prompt_perturbation.png").exists()


def test_head_prompt_perturbation_does_not_mix_official_and_retrained(tmp_path):
    eval_dir = tmp_path / "eval"
    _write_json(eval_dir / "retrained_vitb.json", _make_eval_report(auc=0.9535))
    off_j = _make_eval_report(auc=0.9562)
    off_j["bbox_jitter"] = 0.25
    _write_json(eval_dir / "official_vitb_jitter_0.25.json", off_j)
    ret_j = _make_eval_report(auc=0.9529)
    ret_j["bbox_jitter"] = 0.25
    _write_json(eval_dir / "retrained_vitb_jitter_0.25.json", ret_j)
    off_drop = _make_eval_report(auc=0.9265)
    off_drop["no_head_prompt"] = True
    _write_json(eval_dir / "official_vitb_prompt_drop.json", off_drop)
    ret_drop = _make_eval_report(auc=0.9110)
    ret_drop["no_head_prompt"] = True
    _write_json(eval_dir / "retrained_vitb_prompt_drop.json", ret_drop)

    reports = pr.discover_eval_reports(eval_dir)
    rows = pr.collect_head_prompt_perturbation({}, reports)
    by_label = {row["label"]: row["auc"] for row in rows}
    assert by_label["Intact ViT-B\n(w/ prompt)"] == 0.9535
    assert by_label["Bbox Jitter\n0.25"] == 0.9529
    assert by_label["No Head\nPrompt\n(zero-shot)"] == 0.9110
