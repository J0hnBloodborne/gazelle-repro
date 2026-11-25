from pathlib import Path

from scripts.kaggle_run import parse_backbones, restore_previous_runs


def test_parse_backbones_extracts_unique_names():
    cmds = [
        "--exp a --no-head-prompt",
        "--exp b --backbone dinov2_vitl14",
        "--exp c --backbone dinov2_vitb14",
    ]
    assert parse_backbones(cmds) == ["dinov2_vitb14", "dinov2_vitl14"]


def test_restore_previous_runs_copies_checkpoints_and_preserves_existing(tmp_path: Path):
    src_root = tmp_path / "kaggle_input" / "prev-run" / "runs" / "train" / "vitb_1layer"
    src_root.mkdir(parents=True)
    (src_root / "last.pt").write_bytes(b"ckpt-bytes")
    (src_root / "log.jsonl").write_text('{"event": "epoch"}\n')

    out_dir = tmp_path / "out"
    copied = restore_previous_runs(tmp_path / "kaggle_input", out_dir)
    assert copied == 2
    assert (out_dir / "vitb_1layer" / "last.pt").read_bytes() == b"ckpt-bytes"
    assert restore_previous_runs(tmp_path / "kaggle_input", out_dir) == 0
