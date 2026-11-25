"""Launch two independent Gaze-LLE training runs in parallel on Kaggle T4 x2."""

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

from gazelle.backbones import build_backbone


def restore_previous_runs(restore_root, out_dir):
    """Copy prior train/<exp>/{last.pt,best.pt,log.jsonl,config.json} from Kaggle inputs."""
    restore_root = Path(restore_root)
    out_dir = Path(out_dir)
    if not restore_root.exists():
        return 0
    copied = 0
    for name in ("last.pt", "best.pt", "log.jsonl", "config.json"):
        for src in restore_root.rglob(name):
            exp_name = src.parent.name
            dst = out_dir / exp_name / name
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
    return copied


def parse_backbones(cmd_strings):
    backbones = set()
    for cmd in cmd_strings:
        tokens = shlex.split(cmd)
        if "--backbone" in tokens:
            idx = tokens.index("--backbone")
            if idx + 1 < len(tokens):
                backbones.add(tokens[idx + 1])
        else:
            backbones.add("dinov2_vitb14")
    return sorted(backbones)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/runs/train"))
    ap.add_argument("--restore-root", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--gpu0", type=str, required=True, help="train args for CUDA_VISIBLE_DEVICES=0")
    ap.add_argument(
        "--gpu1", type=str, default="", help="Optional train args for CUDA_VISIBLE_DEVICES=1"
    )
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    restored = restore_previous_runs(args.restore_root, args.out_dir)
    if restored:
        print(f"Restored {restored} checkpoint/log file(s) from {args.restore_root}", flush=True)

    if not (args.data_dir / "train_preprocessed.json").exists() or not (
        args.data_dir / "test_preprocessed.json"
    ).exists():
        print(f"Preprocessing GazeFollow in {args.data_dir}...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "scripts.preprocess", "--data-dir", str(args.data_dir)],
            check=True,
        )

    jobs = [(0, args.gpu0)]
    if args.gpu1.strip():
        jobs.append((1, args.gpu1))

    # Warm backbone cache sequentially before parallel workers start.
    for name in parse_backbones([cmd for _, cmd in jobs]):
        print(f"Caching backbone {name}...", flush=True)
        build_backbone(name)

    procs = []
    with ExitStack() as stack:
        for gpu_id, extra in jobs:
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "scripts.train",
                "--data-dir",
                str(args.data_dir),
                "--out-dir",
                str(args.out_dir),
                *shlex.split(extra),
            ]
            log_file = args.out_dir / f"gpu{gpu_id}.log"
            f = stack.enter_context(open(log_file, "wb"))
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id)}
            print(f"[GPU {gpu_id}] {' '.join(cmd)}", flush=True)
            procs.append((gpu_id, subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)))

        codes = []
        for gpu_id, proc in procs:
            rc = proc.wait()
            print(f"[GPU {gpu_id}] exited with code {rc}", flush=True)
            codes.append(rc)

    if any(rc != 0 for rc in codes):
        sys.exit(1)


if __name__ == "__main__":
    main()
