"""Run multi-person gaze heatmap and vector visualization on a custom photo."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from gazelle.checkpoint import load_decoder_weights
from gazelle.demo import detect_head_boxes, render_multiperson_scene
from gazelle.model import build_gazelle


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--backbone", default="dinov2_vitb14")
    ap.add_argument("--ckpt", type=Path, default=Path("runs/ckpts/gazelle_dinov2_vitb14.pt"))
    ap.add_argument(
        "--boxes-json",
        type=Path,
        default=None,
        help="Optional JSON list of [xmin, ymin, xmax, ymax] normalized head boxes",
    )
    ap.add_argument("--out", type=Path, default=Path("runs/demo/output.png"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transform = build_gazelle(args.backbone)
    load_decoder_weights(model, args.ckpt, strict=True)
    model.to(device).eval()

    img = Image.open(args.image).convert("RGB")
    if args.boxes_json is not None:
        bboxes = [tuple(b) for b in json.loads(args.boxes_json.read_text(encoding="utf-8"))]
    else:
        bboxes = detect_head_boxes(img, device=device)
        if not bboxes:
            raise RuntimeError(
                "No faces detected by MTCNN (this can happen for back-facing heads). "
                "Provide normalized boxes with --boxes-json."
            )

    img_tensor = transform(img).unsqueeze(0).to(device)
    heatmaps = model(img_tensor, [bboxes])[0].cpu()
    render_multiperson_scene(img, bboxes, heatmaps, args.out)
    print(f"Predicted gaze for {len(bboxes)} person(s); saved to {args.out}")


if __name__ == "__main__":
    main()
