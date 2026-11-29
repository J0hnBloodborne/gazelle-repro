"""GazeFollow, VideoAttentionTarget, ChildPlay, and GOO-Real preprocessing and datasets."""

import ast
import csv
import io
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

CHILDPLAY_EXCLUDE_CLASSES = frozenset(
    {"gaze_shift", "inside_occluded", "inside_uncertain", "eyes_closed"}
)
GOO_REF_WIDTH = 640.0
GOO_REF_HEIGHT = 480.0
GOO_HEAD_LABEL = 25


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


def smooth_track(values, window_size=11):
    """Apply edge-padded moving-average temporal smoothing matching VideoAttentionTarget."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0 or window_size <= 1:
        return arr
    pad = window_size // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(window_size) / float(window_size), mode="valid")


def preprocess_vat(data_dir, window_size=11):
    """Compile VideoAttentionTarget annotations into train/test sequence JSON files."""
    data_dir = Path(data_dir)
    for split in ("train", "test"):
        split_root = data_dir / "annotations" / split
        if not split_root.exists():
            continue
        sequences = []
        max_ppl = 0
        seq_dirs = sorted(
            clip
            for show in split_root.iterdir()
            if show.is_dir()
            for clip in show.iterdir()
            if clip.is_dir()
        )
        for seq_dir in seq_dirs:
            rel_img_dir = Path("images") / seq_dir.parent.name / seq_dir.name
            img_dir = data_dir / rel_img_dir
            img_files = sorted(p for p in img_dir.iterdir() if p.is_file())
            if not img_files:
                continue
            with Image.open(img_files[0]) as im:
                width, height = im.size

            person_files = sorted(p for p in seq_dir.iterdir() if p.is_file())
            max_ppl = max(max_ppl, len(person_files))
            by_frame = defaultdict(list)

            for pfile in person_files:
                rows = []
                with open(pfile, newline="", encoding="utf-8") as f:
                    for row in csv.reader(f):
                        if len(row) >= 7:
                            rows.append(row)
                if not rows:
                    continue
                xmins = smooth_track([float(r[1]) for r in rows], window_size)
                ymins = smooth_track([float(r[2]) for r in rows], window_size)
                xmaxs = smooth_track([float(r[3]) for r in rows], window_size)
                ymaxs = smooth_track([float(r[4]) for r in rows], window_size)
                for idx, r in enumerate(rows):
                    fname = r[0].strip()
                    gx = float(r[5])
                    gy = float(r[6])
                    if gx >= 0 and gy < 0:
                        gy = 0.0
                    elif gy >= 0 and gx < 0:
                        gx = 0.0
                    inout = int(gx >= 0 and gy >= 0)
                    bbox = _clamp_bbox(
                        xmins[idx], ymins[idx], xmaxs[idx], ymaxs[idx], width, height
                    )
                    by_frame[fname].append(
                        {
                            "bbox": bbox,
                            "bbox_norm": [
                                bbox[0] / float(width),
                                bbox[1] / float(height),
                                bbox[2] / float(width),
                                bbox[3] / float(height),
                            ],
                            "gazex": [gx],
                            "gazex_norm": [gx / float(width)],
                            "gazey": [gy],
                            "gazey_norm": [gy / float(height)],
                            "inout": inout,
                        }
                    )

            frames = [
                {"path": (rel_img_dir / fname).as_posix(), "heads": by_frame[fname]}
                for fname in sorted(by_frame)
            ]
            sequences.append(
                {
                    "path": rel_img_dir.as_posix(),
                    "width": width,
                    "height": height,
                    "frames": frames,
                }
            )

        out_path = data_dir / f"{split}_preprocessed.json"
        out_path.write_text(json.dumps(sequences), encoding="utf-8")
        n_frames = sum(len(s["frames"]) for s in sequences)
        print(
            f"VAT {split}: {len(sequences)} sequences, {n_frames} frames (max {max_ppl} ppl/frame)"
        )


def _childplay_image_rel_path(clip, frame_num):
    video_id, interval = clip.replace("-downsample", "").rsplit("_", 1)
    offset = int(interval.split("-")[0])
    img_name = f"{video_id}_{offset + int(frame_num) - 1}.jpg"
    return (Path("images") / clip / img_name).as_posix()


def preprocess_childplay(data_dir):
    """Compile ChildPlay CSV annotations into train/val/test preprocessed JSON files."""
    data_dir = Path(data_dir)
    for split in ("train", "val", "test"):
        split_root = data_dir / "annotations" / split
        if not split_root.exists():
            continue
        by_frame = defaultdict(list)
        for csv_file in sorted(split_root.glob("*.csv")):
            with open(csv_file, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    gaze_cls = row["gaze_class"].strip()
                    if gaze_cls in CHILDPLAY_EXCLUDE_CLASSES:
                        continue
                    gx = float(row["gaze_x"])
                    gy = float(row["gaze_y"])
                    if gaze_cls == "inside_visible" and gx < 0:
                        continue
                    rel_path = _childplay_image_rel_path(row["clip"].strip(), row["frame"])
                    if not (data_dir / rel_path).exists():
                        continue
                    by_frame[rel_path].append((row, gaze_cls, gx, gy))

        frames = []
        for rel_path in sorted(by_frame):
            with Image.open(data_dir / rel_path) as im:
                width, height = im.size
            heads = []
            for head_id, (row, gaze_cls, gx, gy) in enumerate(by_frame[rel_path]):
                x0 = float(row["bbox_x"])
                y0 = float(row["bbox_y"])
                bw = float(row["bbox_width"])
                bh = float(row["bbox_height"])
                bbox = _clamp_bbox(x0, y0, x0 + bw, y0 + bh, width, height)
                inout = int(gaze_cls == "inside_visible")
                if inout:
                    gx_c = max(0.0, min(gx, float(width)))
                    gy_c = max(0.0, min(gy, float(height)))
                    gx_n, gy_n = gx_c / float(width), gy_c / float(height)
                else:
                    gx_c = gy_c = gx_n = gy_n = -1.0
                heads.append(
                    {
                        "bbox": bbox,
                        "bbox_norm": [
                            bbox[0] / float(width),
                            bbox[1] / float(height),
                            bbox[2] / float(width),
                            bbox[3] / float(height),
                        ],
                        "gazex": [gx_c],
                        "gazey": [gy_c],
                        "gazex_norm": [gx_n],
                        "gazey_norm": [gy_n],
                        "inout": inout,
                        "head_id": head_id,
                    }
                )
            frames.append(
                {
                    "path": rel_path,
                    "heads": heads,
                    "num_heads": len(heads),
                    "width": width,
                    "height": height,
                }
            )
        out_path = data_dir / f"{split}_preprocessed.json"
        out_path.write_text(json.dumps(frames), encoding="utf-8")
        print(f"ChildPlay {split}: {len(frames)} frames")


def _parse_seq_field(val):
    if isinstance(val, str):
        return ast.literal_eval(val)
    return list(val)


def _extract_gooreal_head_box(bboxes, labels, hx, hy):
    candidates = [
        box
        for box, lab in zip(bboxes, labels, strict=True)
        if int(lab) == GOO_HEAD_LABEL and len(box) == 4
    ]
    if candidates:
        for b in candidates:
            if b[0] <= hx <= b[2] and b[1] <= hy <= b[3]:
                return [float(v) for v in b]
        return [float(v) for v in candidates[-1]]
    half_w = 0.08 * GOO_REF_WIDTH
    half_h = 0.12 * GOO_REF_HEIGHT
    return [hx - half_w, hy - half_h, hx + half_w, hy + half_h]


def _iter_gooreal_records(data_dir, split_filter=None):
    rec_json = data_dir / "gooreal_records.json"
    if rec_json.exists():
        for rec in json.loads(rec_json.read_text(encoding="utf-8")):
            if split_filter is not None and rec.get("split") != split_filter:
                continue
            yield rec
        return

    parquets = sorted(data_dir.glob("*.parquet")) + sorted((data_dir / "data").glob("*.parquet"))
    if not parquets:
        raise FileNotFoundError(
            f"No gooreal_records.json or *.parquet files found under {data_dir}"
        )
    import pyarrow.parquet as pq

    img_dir = data_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    global_idx = 0
    for pq_path in parquets:
        table = pq.read_table(pq_path)
        for row in table.to_pylist():
            if split_filter is not None and row.get("split") != split_filter:
                global_idx += 1
                continue
            img_name = f"{global_idx:06d}.jpg"
            rel_path = f"images/{img_name}"
            dst_img = data_dir / rel_path
            if not dst_img.exists():
                img_field = row["image"]
                raw_bytes = img_field["bytes"] if isinstance(img_field, dict) else img_field
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.convert("RGB").save(dst_img, quality=95)
            row["path"] = rel_path
            global_idx += 1
            yield row


def preprocess_gooreal(data_dir, split_filter="test"):
    """Compile GOO-Real records/parquets into preprocessed JSON using 640x480 reference coords."""
    data_dir = Path(data_dir)
    frames = []
    for row in _iter_gooreal_records(data_dir, split_filter=split_filter):
        rel_path = row["path"]
        img_path = data_dir / rel_path
        if not img_path.exists():
            continue
        width = int(row.get("width", 0))
        height = int(row.get("height", 0))
        if width <= 0 or height <= 0:
            with Image.open(img_path) as im:
                width, height = im.size

        bboxes = _parse_seq_field(row["bboxes"])
        labels = _parse_seq_field(row["labels"])
        hx = float(row["hx"])
        hy = float(row["hy"])
        head_ref = _extract_gooreal_head_box(bboxes, labels, hx, hy)
        bbox_norm = [
            max(0.0, min(head_ref[0] / GOO_REF_WIDTH, 1.0)),
            max(0.0, min(head_ref[1] / GOO_REF_HEIGHT, 1.0)),
            max(0.0, min(head_ref[2] / GOO_REF_WIDTH, 1.0)),
            max(0.0, min(head_ref[3] / GOO_REF_HEIGHT, 1.0)),
        ]
        bbox_px = [
            bbox_norm[0] * width,
            bbox_norm[1] * height,
            bbox_norm[2] * width,
            bbox_norm[3] * height,
        ]
        gx_n = max(0.0, min(float(row["gaze_cx"]) / GOO_REF_WIDTH, 1.0))
        gy_n = max(0.0, min(float(row["gaze_cy"]) / GOO_REF_HEIGHT, 1.0))
        frames.append(
            {
                "path": rel_path,
                "width": width,
                "height": height,
                "num_heads": 1,
                "heads": [
                    {
                        "bbox": bbox_px,
                        "bbox_norm": bbox_norm,
                        "gazex": [gx_n * width],
                        "gazey": [gy_n * height],
                        "gazex_norm": [gx_n],
                        "gazey_norm": [gy_n],
                        "inout": 1,
                        "head_id": 0,
                    }
                ],
            }
        )

    out_name = f"{split_filter}_preprocessed.json" if split_filter else "test_preprocessed.json"
    (data_dir / out_name).write_text(json.dumps(frames), encoding="utf-8")
    print(f"GOO-Real ({split_filter or 'all'}): {len(frames)} frames -> {out_name}")


def _load_preprocessed_frames(json_path, sample_rate=1):
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    step = max(1, int(sample_rate))
    if raw and "frames" in raw[0]:
        frames = []
        for seq in raw:
            w = seq.get("width")
            h = seq.get("height")
            for fr in seq["frames"][::step]:
                if "width" not in fr and w is not None:
                    fr = {**fr, "width": w, "height": h}
                frames.append(fr)
        return frames
    return raw[::step]


class GazeTrainDataset(Dataset):
    """Per-head training dataset supporting GazeFollow, VideoAttentionTarget, and ChildPlay."""

    def __init__(
        self,
        data_dir,
        transform,
        split="train",
        sample_rate=1,
        in_frame_only=True,
        augment=True,
    ):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.augment = augment
        self.frames = _load_preprocessed_frames(
            self.data_dir / f"{split}_preprocessed.json", sample_rate=sample_rate
        )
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
        inout = int(head["inout"])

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
        if inout == 1:
            heatmap = get_heatmap(gazex_norm[0], gazey_norm[0], 64, 64)
        else:
            heatmap = torch.zeros((64, 64), dtype=torch.float32)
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


class GazeFollowTrainDataset(GazeTrainDataset):
    """Per-head GazeFollow training dataset with online spatial augmentations."""

    def __init__(self, data_dir, transform, in_frame_only=True, augment=True):
        super().__init__(
            data_dir=data_dir,
            transform=transform,
            split="train",
            sample_rate=1,
            in_frame_only=in_frame_only,
            augment=augment,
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


class SecondaryEvalDataset(Dataset):
    """Per-image eval dataset for VideoAttentionTarget, ChildPlay, and GOO-Real."""

    def __init__(self, data_dir, transform, split="test", sample_rate=1):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.frames = [
            fr
            for fr in _load_preprocessed_frames(
                self.data_dir / f"{split}_preprocessed.json", sample_rate=sample_rate
            )
            if fr["heads"]
        ]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        frame = self.frames[idx]
        with Image.open(self.data_dir / frame["path"]) as im:
            rgb = im.convert("RGB")
            width, height = rgb.size
            img = self.transform(rgb)
        bboxes = [head["bbox_norm"] for head in frame["heads"]]
        gazex = [head["gazex_norm"] for head in frame["heads"]]
        gazey = [head["gazey_norm"] for head in frame["heads"]]
        inout = [int(head["inout"]) for head in frame["heads"]]
        return img, bboxes, gazex, gazey, inout, frame.get("height", height), frame.get("width", width)


def collate_batch(batch):
    """Stack tensor fields and keep per-sample lists intact."""
    transposed = list(zip(*batch, strict=True))
    return tuple(
        torch.stack(items) if isinstance(items[0], torch.Tensor) else list(items)
        for items in transposed
    )
