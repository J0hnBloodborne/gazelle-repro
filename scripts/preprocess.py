"""Compile raw GazeFollow annotations into train/test JSON files."""

import argparse
from pathlib import Path

from gazelle.data import preprocess_gazefollow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("runs/data/gazefollow"))
    args = ap.parse_args()
    preprocess_gazefollow(args.data_dir)


if __name__ == "__main__":
    main()
