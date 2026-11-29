"""Compile raw gaze dataset annotations into preprocessed JSON files."""

import argparse
from pathlib import Path

from gazelle.data import (
    preprocess_childplay,
    preprocess_gazefollow,
    preprocess_gooreal,
    preprocess_vat,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        choices=["gazefollow", "vat", "childplay", "gooreal"],
        default="gazefollow",
    )
    ap.add_argument("--data-dir", type=Path, default=Path("runs/data/gazefollow"))
    ap.add_argument("--split", default="test", help="GOO-Real split filter (default: test)")
    args = ap.parse_args()
    if args.dataset == "gazefollow":
        preprocess_gazefollow(args.data_dir)
    elif args.dataset == "vat":
        preprocess_vat(args.data_dir)
    elif args.dataset == "childplay":
        preprocess_childplay(args.data_dir)
    elif args.dataset == "gooreal":
        preprocess_gooreal(args.data_dir, split_filter=args.split)


if __name__ == "__main__":
    main()
