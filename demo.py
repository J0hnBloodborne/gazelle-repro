"""Multi-person gaze heatmap and gaze-vector demo on custom images."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import build_gazelle

COLORS = ["#00e676", "#ff5252", "#40c4ff", "#ffd740", "#e040fb", "#ff9100"]


def detect_head_boxes(pil_image, device, pad=0.15):
    """Detect faces with MTCNN and expand slightly into normalized head boxes."""
    from facenet_pytorch import MTCNN

    detector = MTCNN(keep_all=True, device=device)
    boxes, probs = detector.detect(pil_image)
    if boxes is None:
        return []
    width, height = pil_image.size
    out = []
    for box, prob in zip(boxes, probs):
        if prob is None or prob < 0.85:
            continue
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        nx0 = max(0.0, (x0 - pad * bw) / width)
        ny0 = max(0.0, (y0 - pad * bh) / height)
        nx1 = min(1.0, (x1 + pad * bw) / width)
        ny1 = min(1.0, (y1 + pad * bh) / height)
        out.append((float(nx0), float(ny0), float(nx1), float(ny1)))
    return out


def render_heatmap_overlay(pil_image, heatmap, bbox=None):
    """Overlay a [0, 1] heatmap on pil_image with an optional normalized head box."""
    hm = heatmap.detach().cpu().numpy() if isinstance(heatmap, torch.Tensor) else np.asarray(heatmap)
    hm_img = Image.fromarray((np.clip(hm, 0, 1) * 255).astype(np.uint8)).resize(
        pil_image.size, Image.Resampling.BILINEAR
    )
    colored = (plt.cm.jet(np.asarray(hm_img) / 255.0)[:, :, :3] * 255).astype(np.uint8)
    overlay = Image.fromarray(colored).convert("RGBA")
    overlay.putalpha(120)
    blended = Image.alpha_composite(pil_image.convert("RGBA"), overlay)
    if bbox is not None:
        w, h = pil_image.size
        x0, y0, x1, y1 = bbox
        draw = ImageDraw.Draw(blended)
        draw.rectangle([x0 * w, y0 * h, x1 * w, y1 * h], outline="#00e676", width=3)
    return blended.convert("RGB")


def render_multiperson_scene(pil_image, bboxes, heatmaps, out_path):
    """Save an overview image with head boxes, gaze vectors, and per-person heatmaps."""
    n = len(bboxes)
    cols = min(n + 1, 4)
    rows = (n + 1 + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    axes = np.atleast_1d(axes).ravel()

    w, h = pil_image.size
    ax0 = axes[0]
    ax0.imshow(pil_image)
    ax0.set_title(f"All people ({n})")
    ax0.axis("off")

    for i, (bbox, hm) in enumerate(zip(bboxes, heatmaps)):
        color = COLORS[i % len(COLORS)]
        x0, y0, x1, y1 = bbox
        cx, cy = (x0 + x1) * 0.5 * w, (y0 + y1) * 0.5 * h
        peak_idx = int(hm.flatten().argmax().item())
        py, px = divmod(peak_idx, hm.shape[1])
        gx = (px / float(hm.shape[1])) * w
        gy = (py / float(hm.shape[0])) * h

        rect = plt.Rectangle((x0 * w, y0 * h), (x1 - x0) * w, (y1 - y0) * h, fill=False, edgecolor=color, linewidth=2.5)
        ax0.add_patch(rect)
        ax0.annotate(
            "",
            xy=(gx, gy),
            xytext=(cx, cy),
            arrowprops={"arrowstyle": "->", "color": color, "lw": 2.5},
        )
        ax0.scatter([gx], [gy], color=color, s=45, zorder=5)

        ax = axes[i + 1]
        ax.imshow(render_heatmap_overlay(pil_image, hm, bbox=bbox))
        ax.set_title(f"Person {i + 1}")
        ax.axis("off")

    for k in range(n + 1, len(axes)):
        axes[k].axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--backbone", default="dinov2_vitb14")
    ap.add_argument("--ckpt", type=Path, default=Path("runs/ckpts/gazelle_dinov2_vitb14.pt"))
    ap.add_argument("--boxes-json", type=Path, default=None, help="Optional JSON list of [xmin, ymin, xmax, ymax] boxes")
    ap.add_argument("--out", type=Path, default=Path("runs/demo/output.png"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transform = build_gazelle(args.backbone)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if "decoder" in state and isinstance(state["decoder"], dict):
        state = state["decoder"]
    model.load_decoder_state_dict(state, strict=True)
    model.to(device).eval()

    img = Image.open(args.image).convert("RGB")
    if args.boxes_json is not None:
        bboxes = [tuple(b) for b in json.loads(args.boxes_json.read_text())]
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
