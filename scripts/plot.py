"""Generate report figures and markdown summary table from runs/train and runs/eval."""

import argparse
from pathlib import Path

from gazelle.plotting import generate_all


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Generate figures and tables from training logs and eval reports.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--train-dir", type=Path, default=Path("runs/train"))
    ap.add_argument("--eval-dir", type=Path, default=Path("runs/eval"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/figures"))
    ap.add_argument("--dpi", type=int, default=150)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    generate_all(
        train_dir=args.train_dir,
        eval_dir=args.eval_dir,
        out_dir=args.out_dir,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
