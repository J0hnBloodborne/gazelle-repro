"""GazeFollow preprocessing, augmentations, target heatmaps, and PyTorch datasets."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def get_heatmap(gazex, gazey, height=64, width=64, sigma=3):
    """Build a peak-normalized 2D Gaussian target heatmap on a (height, width) grid."""
    img = torch.zeros((height, width), dtype=torch.float32)
    if gazex < 0 or gazey < 0:
        return img

    cx = int(gazex * width)
    cy = int(gazey * height)
    ul = (int(cx - 3 * sigma), int(cy - 3 * sigma))
    br = (int(cx + 3 * sigma + 1), int(cy + 3 * sigma + 1))
    if ul[0] >= width or ul[1] >= height or br[0] < 0 or br[1] < 0:
        return img

    size = 6 * sigma + 1
    xs = np.arange(0, size, 1, dtype=np.float32)
    ys = xs[:, None]
    x0 = y0 = size // 2
    g = np.exp(-((xs - x0) ** 2 + (ys - y0) ** 2) / (2 * sigma**2))

    gx0, gx1 = max(0, -ul[0]), min(br[0], width) - ul[0]
    gy0, gy1 = max(0, -ul[1]), min(br[1], height) - ul[1]
    ix0, ix1 = max(0, ul[0]), min(br[0], width)
    iy0, iy1 = max(0, ul[1]), min(br[1], height)

    img[iy0:iy1, ix0:ix1] = torch.from_numpy(g[gy0:gy1, gx0:gx1])
    peak = img.max()
    if peak > 0:
        img = img / peak
    return img


def random_crop(img, bbox, gazex, gazey, inout):
    """Crop PIL image while keeping the head box and in-frame gaze points inside."""
    width, height = img.size
    bxmin, bymin, bxmax, bymax = bbox
    reg_xmin = min(bxmin, min(gazex)) if inout else bxmin
    reg_ymin = min(bymin, min(gazey)) if inout else bymin
    reg_xmax = max(bxmax, max(gazex)) if inout else bxmax
    reg_ymax = max(bymax, max(gazey)) if inout else bymax

    lo_x = max(0, min(int(reg_xmin), width - 1))
    lo_y = max(0, min(int(reg_ymin), height - 1))
    hi_x = max(lo_x + 1, min(int(np.ceil(reg_xmax)), width))
    hi_y = max(lo_y + 1, min(int(np.ceil(reg_ymax)), height))

    xmin = random.randint(0, lo_x)
    ymin = random.randint(0, lo_y)
    xmax = random.randint(hi_x, width)
    ymax = random.randint(hi_y, height)

    cropped = img.crop((xmin, ymin, xmax, ymax))
    new_bbox = [bxmin - xmin, bymin - ymin, bxmax - xmin, bymax - ymin]
    new_gx = [x - xmin for x in gazex]
    new_gy = [y - ymin for y in gazey]
    return cropped, new_bbox, new_gx, new_gy


def horiz_flip(img, bbox, gazex, gazey, inout):
    """Flip PIL image horizontally and mirror box and in-frame gaze x coordinates."""
    width, _ = img.size
    flipped = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    xmin, ymin, xmax, ymax = bbox
    new_bbox = [width - xmax, ymin, width - xmin, ymax]
    new_gx = [width - x for x in gazex] if inout else list(gazex)
    return flipped, new_bbox, new_gx, list(gazey)


def random_bbox_jitter(img, bbox, jitter=0.2):
    """Perturb head bounding box edges by up to +-jitter of box width/height."""
    width, height = img.size
    xmin, ymin, xmax, ymax = bbox
    bw, bh = xmax - xmin, ymax - ymin
    dx0 = (np.random.random_sample() * 2 * jitter - jitter) * bw
    dx1 = (np.random.random_sample() * 2 * jitter - jitter) * bw
    dy0 = (np.random.random_sample() * 2 * jitter - jitter) * bh
    dy1 = (np.random.random_sample() * 2 * jitter - jitter) * bh

    nx0 = max(0.0, min(width, xmin + dx0))
    ny0 = max(0.0, min(height, ymin + dy0))
    nx1 = max(0.0, min(width, xmax + dx1))
    ny1 = max(0.0, min(height, ymax + dy1))
    if nx0 > nx1:
        nx0, nx1 = nx1, nx0
    if ny0 > ny1:
        ny0, ny1 = ny1, ny0
    return [nx0, ny0, nx1, ny1]


def _clamp_bbox(xmin, ymin, xmax, ymax, width, height):
    if xmin > xmax:
        xmin, xmax = xmax, xmin
    if ymin > ymax:
        ymin, ymax = ymax, ymin
    xmin = max(0.0, min(float(xmin), float(width)))
    ymin = max(0.0, min(float(ymin), float(height)))
    xmax = max(0.0, min(float(xmax), float(width)))
    ymax = max(0.0, min(float(ymax), float(height)))
    return [xmin, ymin, xmax, ymax]


def preprocess_gazefollow(data_dir):
    """Compile GazeFollow release text files into train/test JSON files."""
    data_dir = Path(data_dir)

    # Train split
    train_by_path = defaultdict(list)
    with open(data_dir / "train_annotations_release.txt", newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            inout = int(float(row[14]))
            if inout == -1:
                continue
            train_by_path[row[0]].append(row)

    train_frames = []
    multiperson_train = 0
    for rel_path, rows in train_by_path.items():
        with Image.open(data_dir / rel_path) as im:
            width, height = im.size
        if len(rows) > 1:
            multiperson_train += 1
        heads = []
        for head_id, row in enumerate(rows):
            bbox = _clamp_bbox(
                float(row[10]),
                float(row[11]),
                float(row[12]),
                float(row[13]),
                width,
                height,
            )
            gx_n = float(row[8])
            gy_n = float(row[9])
            heads.append(
                {
                    "bbox": bbox,
                    "bbox_norm": [
                        bbox[0] / width,
                        bbox[1] / height,
                        bbox[2] / width,
                        bbox[3] / height,
                    ],
                    "inout": int(float(row[14])),
                    "gazex": [gx_n * width],
                    "gazey": [gy_n * height],
                    "gazex_norm": [gx_n],
                    "gazey_norm": [gy_n],
                    "head_id": head_id,
                }
            )
        train_frames.append(
            {
                "path": rel_path,
                "heads": heads,
                "num_heads": len(heads),
                "width": width,
                "height": height,
            }
        )

    (data_dir / "train_preprocessed.json").write_text(json.dumps(train_frames))

    # Test split: group annotations per person by (path, eye_x), then per frame
    test_by_person = defaultdict(list)
    with open(data_dir / "test_annotations_release.txt", newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            key = (row[0], float(row[6]))
            test_by_person[key].append(row)

    test_by_path = defaultdict(list)
    for (rel_path, _eye_x), rows in test_by_person.items():
        test_by_path[rel_path].append(rows)

    test_frames = []
    multiperson_test = 0
    for rel_path, person_groups in test_by_path.items():
        with Image.open(data_dir / rel_path) as im:
            width, height = im.size
        if len(person_groups) > 1:
            multiperson_test += 1
        heads = []
        for head_id, rows in enumerate(person_groups):
            first = rows[0]
            bbox = _clamp_bbox(
                float(first[10]),
                float(first[11]),
                float(first[12]),
                float(first[13]),
                width,
                height,
            )
            gxs_n = [float(r[8]) for r in rows]
            gys_n = [float(r[9]) for r in rows]
            heads.append(
                {
                    "bbox": bbox,
                    "bbox_norm": [
                        bbox[0] / width,
                        bbox[1] / height,
                        bbox[2] / width,
                        bbox[3] / height,
                    ],
                    "gazex": [x * width for x in gxs_n],
                    "gazey": [y * height for y in gys_n],
                    "gazex_norm": gxs_n,
                    "gazey_norm": gys_n,
                    "inout": 1,
                    "num_annot": len(gxs_n),
                    "head_id": head_id,
                }
            )
        test_frames.append(
            {
                "path": rel_path,
                "heads": heads,
                "num_heads": len(heads),
                "width": width,
                "height": height,
            }
        )

    (data_dir / "test_preprocessed.json").write_text(json.dumps(test_frames))
    print(
        f"Train: {len(train_frames)} frames ({multiperson_train} multi-person) | "
        f"Test: {len(test_frames)} frames ({multiperson_test} multi-person)"
    )


class GazeFollowTrainDataset(Dataset):
    """Per-head GazeFollow training dataset with online spatial augmentations."""

    def __init__(self, data_dir, transform, in_frame_only=True, augment=True):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.augment = augment
        self.frames = json.loads((self.data_dir / "train_preprocessed.json").read_text())
        self.indices = [
            (i, j)
            for i, frame in enumerate(self.frames)
            for j, head in enumerate(frame["heads"])
            if not in_frame_only or head["inout"] == 1
        ]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        frame_idx, head_idx = self.indices[idx]
        frame = self.frames[frame_idx]
        head = frame["heads"][head_idx]

        bbox = list(head["bbox"])
        gazex = list(head["gazex"])
        gazey = list(head["gazey"])
        inout = head["inout"]

        with Image.open(self.data_dir / frame["path"]) as im:
            img = im.convert("RGB")

        if self.augment:
            if np.random.random_sample() <= 0.5:
                img, bbox, gazex, gazey = random_crop(img, bbox, gazex, gazey, inout)
            if np.random.random_sample() <= 0.5:
                img, bbox, gazex, gazey = horiz_flip(img, bbox, gazex, gazey, inout)
            if np.random.random_sample() <= 0.5:
                bbox = random_bbox_jitter(img, bbox)

        width, height = img.size
        bbox_norm = [bbox[0] / width, bbox[1] / height, bbox[2] / width, bbox[3] / height]
        gazex_norm = [x / float(width) for x in gazex]
        gazey_norm = [y / float(height) for y in gazey]

        img_tensor = self.transform(img)
        heatmap = get_heatmap(gazex_norm[0], gazey_norm[0], 64, 64)
        return (
            img_tensor,
            bbox_norm,
            gazex_norm,
            gazey_norm,
            torch.tensor(inout, dtype=torch.long),
            height,
            width,
            heatmap,
        )


class GazeFollowTestDataset(Dataset):
    """Per-image GazeFollow test dataset for single-pass multi-person evaluation."""

    def __init__(self, data_dir, transform):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.frames = json.loads((self.data_dir / "test_preprocessed.json").read_text())

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        frame = self.frames[idx]
        with Image.open(self.data_dir / frame["path"]) as im:
            img = self.transform(im.convert("RGB"))
        bboxes = [head["bbox_norm"] for head in frame["heads"]]
        gazex = [head["gazex_norm"] for head in frame["heads"]]
        gazey = [head["gazey_norm"] for head in frame["heads"]]
        return img, bboxes, gazex, gazey, frame["height"], frame["width"]


def collate_batch(batch):
    """Stack tensor fields and keep per-sample lists intact."""
    transposed = list(zip(*batch))
    return tuple(
        torch.stack(items) if isinstance(items[0], torch.Tensor) else list(items)
        for items in transposed
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("runs/data/gazefollow"))
    args = ap.parse_args()
    preprocess_gazefollow(args.data_dir)


if __name__ == "__main__":
    main()
