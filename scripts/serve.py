"""Launch Gaze-LLE Studio locally, export offline snapshots, or record preset replays."""

import argparse
import json
import os
import secrets
import shutil
import subprocess
from pathlib import Path

import uvicorn
from PIL import Image

from gazelle.web.app import STATIC_DIR, create_app
from gazelle.web.inference import InferenceEngine
from gazelle.web.registry import (
    STORY_PRESETS,
    default_model_id,
    discover_models,
    discover_samples,
)
from gazelle.web.snapshot import export_results_snapshot


def record_offline_replays(root: Path = Path(".")):
    """Run all story presets + one bundled ChildPlay clip on GPU and save offline replays."""
    root = Path(root)
    replays_dir = STATIC_DIR / "replays"
    media_dir = replays_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    presets = discover_models(root)
    samples = {s.id: s for s in discover_samples(root)}
    engine = InferenceEngine(presets=presets, gpu_enabled=True)

    # Copy bundled sample JPEGs (resized <= 960px wide so committed assets stay compact)
    for sid, sample in samples.items():
        if sample.path.is_file():
            dst = media_dir / f"{sid}.jpg"
            with Image.open(sample.path) as im:
                rgb = im.convert("RGB")
                if rgb.width > 960:
                    scale = 960 / float(rgb.width)
                    rgb = rgb.resize((960, max(1, round(rgb.height * scale))), Image.Resampling.LANCZOS)
                rgb.save(dst, format="JPEG", quality=85, optimize=True)

    for sp in STORY_PRESETS:
        sid = sp["sample_id"]
        sample = samples.get(sid)
        if sample is None or not sample.path.is_file():
            print(f"Skipping replay {sp['id']}: sample {sid} missing")
            continue
        with Image.open(sample.path) as im:
            pil_img = im.convert("RGB")
        if sp.get("use_gt_boxes") and sample.gt_boxes:
            boxes = [list(b) for b in sample.gt_boxes]
        else:
            boxes, _ = engine.detect(pil_img)
            if not boxes and sample.gt_boxes:
                boxes = [list(b) for b in sample.gt_boxes]
        cmp = engine.compare(pil_img, boxes, sp["left"], sp["right"])
        payload = {
            "id": sp["id"],
            "kind": "compare",
            "label": sp["label"],
            "subtitle": sp["subtitle"],
            "sample_id": sid,
            "image_url": f"/api/replays/media/{sid}.jpg",
            "width": pil_img.width,
            "height": pil_img.height,
            "boxes": boxes,
            "gt_boxes": [list(b) for b in sample.gt_boxes],
            "gt_gaze": [list(g) for g in sample.gt_gaze],
            "left_cfg": sp["left"],
            "right_cfg": sp["right"],
            "left": cmp["left"],
            "right": cmp["right"],
        }
        out = replays_dir / f"{sp['id']}.json"
        out.write_text(json.dumps(payload), encoding="utf-8")
        print(f"Recorded compare replay: {out} ({out.stat().st_size // 1024} KB)")

    # Record a compact 3-second ChildPlay video clip comparing Raw vs Window UWTF
    cp_clip = root / "runs" / "data" / "childplay" / "images" / "1Ab4vLMMAbY_2354-2439"
    ffmpeg = shutil.which("ffmpeg")
    if cp_clip.is_dir() and ffmpeg is not None:
        clip_mp4 = media_dir / "childplay_uwtf_demo.mp4"
        proc = subprocess.run(
            [
                ffmpeg,
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                "24",
                "-start_number",
                "2354",
                "-i",
                str(cp_clip / "1Ab4vLMMAbY_%d.jpg"),
                "-frames:v",
                "72",
                "-vf",
                "scale=640:-2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "26",
                "-movflags",
                "+faststart",
                "-an",
                str(clip_mp4),
            ],
            capture_output=True,
            timeout=60,
        )
        if proc.returncode == 0 and clip_mp4.is_file():
            mid = "vitb_childplay" if any(p.id == "vitb_childplay" for p in presets) else default_model_id(presets)
            vid_res = engine.process_video(clip_mp4, mid, sample_fps=6, disable_head_prompt=False)
            vid_res["id"] = "video_childplay_uwtf"
            vid_res["kind"] = "video"
            vid_res["label"] = "ChildPlay clip: Raw vs UWTF"
            vid_res["subtitle"] = "6 FPS tracking comparing raw frame-by-frame vs Window UWTF"
            vid_res["video_url"] = "/api/replays/media/childplay_uwtf_demo.mp4"
            out = replays_dir / "video_childplay_uwtf.json"
            out.write_text(json.dumps(vid_res), encoding="utf-8")
            print(f"Recorded video replay: {out} ({out.stat().st_size // 1024} KB)")


def main():
    parser = argparse.ArgumentParser(description="Run Gaze-LLE Studio web UI locally")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=8000, help="TCP port to bind")
    parser.add_argument("--model", default=None, help="Initial model preset ID to pre-warm")
    parser.add_argument("--no-prewarm", action="store_true", help="Skip loading model on startup")
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Offline replay + Results mode without loading PyTorch models",
    )
    parser.add_argument(
        "--export-data",
        action="store_true",
        help="Export runs/ evaluations and diagnostics into gazelle/web/static/results_snapshot.json and exit",
    )
    parser.add_argument(
        "--record-replays",
        action="store_true",
        help="Record preset Compare + Video replays on GPU for offline --no-gpu mode and exit",
    )
    parser.add_argument(
        "--api-token",
        "--auth-password",
        dest="api_token",
        default=None,
        help="Require token/password on all routes (pass 'auto' to generate one, or set GAZELLE_API_TOKEN)",
    )
    parser.add_argument(
        "--auth-user",
        default=None,
        help="Optional username for login form + HTTP Basic auth (or set GAZELLE_AUTH_USER)",
    )
    parser.add_argument(
        "--cors-origin",
        action="append",
        default=None,
        help="Allowed CORS origin (repeatable; defaults to '*' when --api-token is enabled)",
    )
    args = parser.parse_args()

    if args.export_data:
        dest = export_results_snapshot(Path("runs"), STATIC_DIR / "results_snapshot.json")
        print(f"Exported results snapshot to {dest} ({dest.stat().st_size // 1024} KB)")
        return

    if args.record_replays:
        record_offline_replays(Path("."))
        return

    presets = discover_models(Path("."))
    if not args.no_gpu and not presets:
        raise SystemExit("No local Gaze-LLE checkpoints found under runs/train/ or runs/ckpts/.")

    engine = InferenceEngine(presets=presets, gpu_enabled=not args.no_gpu)
    initial_id = (
        args.model
        if args.model and any(p.id == args.model for p in presets)
        else default_model_id(presets)
    )
    if not args.no_gpu and not args.no_prewarm and initial_id:
        print(f"Pre-warming {initial_id} on {engine.device_label}...", flush=True)
        engine.ensure_model(initial_id)

    raw_token = args.api_token if args.api_token is not None else os.environ.get("GAZELLE_API_TOKEN")
    generated_token = False
    if raw_token and raw_token.strip().lower() == "auto":
        api_token = secrets.token_urlsafe(24)
        generated_token = True
    else:
        api_token = raw_token.strip() if raw_token else None
    raw_user = args.auth_user if args.auth_user is not None else os.environ.get("GAZELLE_AUTH_USER")
    api_user = raw_user.strip() if raw_user else None

    cors_origins = args.cors_origin
    if cors_origins is None and api_token:
        cors_origins = ["*"]

    app = create_app(
        engine=engine,
        root=Path("."),
        default_model=initial_id,
        gpu_enabled=not args.no_gpu,
        api_token=api_token,
        api_user=api_user,
        cors_origins=cors_origins,
    )
    mode_tag = "offline replay mode" if args.no_gpu else engine.device_label
    print(f"Gaze-LLE Studio running at http://{args.host}:{args.port} ({mode_tag})", flush=True)
    if api_token:
        if api_user:
            print(f"Auth enabled (username '{api_user}' + password / HTTP Basic).", flush=True)
        else:
            tok_display = api_token if generated_token else "<from --api-token / GAZELLE_API_TOKEN>"
            print(f"Auth enabled (Bearer / X-API-Key / browser login). Token: {tok_display}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
