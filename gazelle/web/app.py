"""FastAPI application factory, Compare/Results/Replay routes, and WebSocket webcam endpoint."""

from __future__ import annotations

import base64
import io
import json
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from gazelle.temporal import assign_track_ids
from gazelle.web.inference import (
    InferenceEngine,
    OnlineCausalSmoother,
    _peak_xy,
    encode_heatmap_b64,
)
from gazelle.web.registry import (
    STORY_PRESETS,
    default_model_id,
    discover_models,
    discover_replays,
    discover_samples,
)
from gazelle.web.snapshot import build_results_snapshot

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_VIDEO_BYTES = 50 * 1024 * 1024
MAX_RETAINED_VIDEO_JOBS = 5
JOB_ID_RE = re.compile(r"^[a-f0-9]{12}$")
REPLAY_ID_RE = re.compile(r"^[a-z0-9_-]{1,64}$")
MEDIA_NAME_RE = re.compile(r"^[a-z0-9_.-]{1,80}$")
ALLOWED_VIDEO_EXTS = {".mp4", ".webm", ".mov"}
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _open_image_bytes(raw: bytes) -> Image.Image:
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 20 MB limit")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc


def _parse_boxes_json(boxes: str) -> list[list[float]]:
    try:
        parsed = json.loads(boxes)
        if not isinstance(parsed, list):
            raise ValueError("boxes must be a JSON list")
        for b in parsed:
            if not isinstance(b, list) or len(b) != 4:
                raise ValueError("each box must have 4 normalized floats")
        return [[float(v) for v in b] for b in parsed]
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid boxes payload: {exc}") from exc


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in ("1", "true", "yes")


def _parse_gamma(val: str) -> float:
    try:
        g = float(val)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid pcd_gamma: {val}") from exc
    return max(-1.0, min(3.0, g))


def _prune_tmp_jobs(tmp_root: Path):
    if not tmp_root.exists():
        return
    dirs = sorted((p for p in tmp_root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
    for old in dirs[:-MAX_RETAINED_VIDEO_JOBS]:
        shutil.rmtree(old, ignore_errors=True)


def _ensure_browser_playable_video(src_path: Path) -> Path:
    """Transcode .mov or non-H.264 MP4 to browser-safe H.264 MP4 when ffmpeg is available."""
    ext = src_path.suffix.lower()
    if ext == ".webm":
        return src_path
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return src_path
    ffprobe = shutil.which("ffprobe")
    if ext == ".mp4" and ffprobe is not None:
        probe = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name",
                "-of",
                "default=nw=1:nk=1",
                str(src_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if probe.returncode == 0 and probe.stdout.strip().lower() in ("h264", "avc1", "vp9", "av1"):
            return src_path

    out_path = src_path.with_name("playable.mp4")
    proc = subprocess.run(
        [
            ffmpeg,
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-movflags",
            "+faststart",
            "-an",
            str(out_path),
        ],
        capture_output=True,
        timeout=60,
    )
    return out_path if proc.returncode == 0 and out_path.is_file() else src_path


def create_app(
    engine: InferenceEngine | None = None,
    root: Path = Path("."),
    default_model: str | None = None,
    gpu_enabled: bool = True,
) -> FastAPI:
    """Create the Gaze-LLE Studio FastAPI app with optional injected engine or offline mode."""
    root = Path(root)
    presets = engine.presets if engine is not None else discover_models(root)
    if engine is None:
        engine = InferenceEngine(presets=presets, gpu_enabled=gpu_enabled)
    else:
        gpu_enabled = getattr(engine, "gpu_enabled", True)

    samples = discover_samples(root)
    samples_by_id = {s.id: s for s in samples}
    initial_model_id = (
        default_model
        if default_model and any(p.id == default_model for p in presets)
        else default_model_id(presets)
    )
    tmp_root = root / "runs" / "web_tmp"

    app = FastAPI(title="Gaze-LLE Studio")
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _require_live():
        if not gpu_enabled:
            raise HTTPException(
                status_code=503,
                detail="Live inference is disabled in --no-gpu offline replay mode",
            )

    @app.get("/", response_class=HTMLResponse)
    def index():
        idx = STATIC_DIR / "index.html"
        if not idx.is_file():
            return HTMLResponse("<h1>Gaze-LLE Studio</h1>")
        return HTMLResponse(idx.read_text(encoding="utf-8"))

    @app.get("/api/models")
    def get_models():
        return {
            "device": engine.device_label,
            "gpu_mode": gpu_enabled,
            "active_model_id": engine.active_model_id or initial_model_id,
            "models": [p.to_public_dict() for p in presets],
            "samples": [s.to_public_dict() for s in samples],
            "story_presets": STORY_PRESETS,
            "replays": discover_replays(STATIC_DIR),
        }

    @app.get("/api/results")
    def get_results():
        live = build_results_snapshot(root / "runs")
        if live is not None and live.get("gazefollow_core"):
            live["source"] = "live_runs"
            return live
        snap = STATIC_DIR / "results_snapshot.json"
        if snap.is_file():
            payload = json.loads(snap.read_text(encoding="utf-8"))
            payload["source"] = "snapshot"
            return payload
        raise HTTPException(status_code=404, detail="No results snapshot available")

    @app.get("/api/replays/{replay_id}")
    def get_replay(replay_id: str):
        if not REPLAY_ID_RE.match(replay_id):
            raise HTTPException(status_code=400, detail="Invalid replay id")
        target = STATIC_DIR / "replays" / f"{replay_id}.json"
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Replay not found")
        return json.loads(target.read_text(encoding="utf-8"))

    @app.get("/api/replays/media/{filename}")
    def get_replay_media(filename: str):
        if not MEDIA_NAME_RE.match(filename) or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid media filename")
        target = STATIC_DIR / "replays" / "media" / filename
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Replay media not found")
        ext = target.suffix.lower()
        media_type = (
            "video/mp4"
            if ext == ".mp4"
            else "image/png"
            if ext == ".png"
            else "image/jpeg"
        )
        return FileResponse(target, media_type=media_type)

    @app.get("/api/samples/{sample_id}")
    def get_sample(sample_id: str):
        item = samples_by_id.get(sample_id)
        if item is None or not item.path.is_file():
            raise HTTPException(status_code=404, detail="Sample not found")
        return FileResponse(item.path, media_type="image/jpeg")

    @app.post("/api/detect")
    async def detect(image: Annotated[UploadFile, File()]):
        _require_live()
        raw = await image.read()
        pil_img = _open_image_bytes(raw)
        boxes, detect_ms = await run_in_threadpool(engine.detect, pil_img)
        return {
            "boxes": boxes,
            "width": pil_img.width,
            "height": pil_img.height,
            "detect_ms": detect_ms,
        }

    @app.post("/api/predict")
    async def predict(
        image: Annotated[UploadFile, File()],
        boxes: Annotated[str, Form()] = "[]",
        model_id: Annotated[str, Form()] = "",
        disable_head_prompt: Annotated[str, Form()] = "false",
        pcd_gamma: Annotated[str, Form()] = "0.0",
    ):
        _require_live()
        raw = await image.read()
        pil_img = _open_image_bytes(raw)
        parsed_boxes = _parse_boxes_json(boxes)
        chosen_model = model_id or engine.active_model_id or initial_model_id
        if not chosen_model:
            raise HTTPException(status_code=400, detail="No model checkpoint available")
        disable_prompt = _parse_bool(disable_head_prompt)
        gamma = _parse_gamma(pcd_gamma)
        try:
            return await run_in_threadpool(
                engine.predict, pil_img, parsed_boxes, chosen_model, disable_prompt, gamma
            )
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/compare")
    async def compare(
        image: Annotated[UploadFile, File()],
        boxes: Annotated[str, Form()] = "[]",
        left_model_id: Annotated[str, Form()] = "",
        left_disable_prompt: Annotated[str, Form()] = "false",
        left_pcd_gamma: Annotated[str, Form()] = "0.0",
        right_model_id: Annotated[str, Form()] = "",
        right_disable_prompt: Annotated[str, Form()] = "false",
        right_pcd_gamma: Annotated[str, Form()] = "0.0",
    ):
        _require_live()
        raw = await image.read()
        pil_img = _open_image_bytes(raw)
        parsed_boxes = _parse_boxes_json(boxes)
        fallback = engine.active_model_id or initial_model_id
        l_mid = left_model_id or fallback
        r_mid = right_model_id or fallback
        if not l_mid or not r_mid:
            raise HTTPException(status_code=400, detail="No model checkpoint available")
        left_cfg = {
            "model_id": l_mid,
            "disable_head_prompt": _parse_bool(left_disable_prompt),
            "pcd_gamma": _parse_gamma(left_pcd_gamma),
        }
        right_cfg = {
            "model_id": r_mid,
            "disable_head_prompt": _parse_bool(right_disable_prompt),
            "pcd_gamma": _parse_gamma(right_pcd_gamma),
        }
        try:
            return await run_in_threadpool(engine.compare, pil_img, parsed_boxes, left_cfg, right_cfg)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.websocket("/ws/webcam")
    async def ws_webcam(websocket: WebSocket):
        await websocket.accept()
        if not gpu_enabled:
            await websocket.send_json({"error": "Webcam inference disabled in --no-gpu mode"})
            await websocket.close()
            return
        prev_boxes: list[list[float]] = []
        prev_ids: list[int] = []
        next_id = 0
        smoother = OnlineCausalSmoother(alpha=0.45, beta=5.0)
        try:
            while True:
                msg = await websocket.receive_json()
                img_b64 = msg.get("image_b64", "")
                if "," in img_b64:
                    img_b64 = img_b64.split(",", 1)[1]
                try:
                    pil_img = _open_image_bytes(base64.b64decode(img_b64))
                except Exception as exc:
                    await websocket.send_json({"error": f"Invalid webcam frame: {exc}"})
                    continue

                chosen_model = msg.get("model_id") or engine.active_model_id or initial_model_id
                disable_prompt = bool(msg.get("disable_head_prompt", False))
                gamma = float(msg.get("pcd_gamma", 0.0))
                use_uwtf = bool(msg.get("causal_uwtf", False))
                try:
                    res = await run_in_threadpool(
                        engine.detect_and_predict,
                        pil_img,
                        chosen_model,
                        disable_prompt,
                        640,
                        gamma,
                        use_uwtf,
                    )
                except Exception as exc:
                    await websocket.send_json({"error": str(exc)})
                    continue

                track_ids, next_id = assign_track_ids(prev_boxes, prev_ids, res["boxes"], next_id)
                prev_boxes, prev_ids = res["boxes"], track_ids
                hm_l = res.pop("_hm_logits", None)
                io_l = res.pop("_io_logits", None)
                if use_uwtf and hm_l is not None and len(track_ids) > 0:
                    filt_hms, filt_ios = smoother.update(track_ids, hm_l, io_l)
                    res["peaks"] = [_peak_xy(h) for h in filt_hms]
                    res["heatmaps_b64"] = [encode_heatmap_b64(h) for h in filt_hms]
                    if filt_ios is not None:
                        res["inout_scores"] = [round(float(v), 4) for v in filt_ios]
                elif not use_uwtf:
                    smoother.reset()
                res["track_ids"] = track_ids
                await websocket.send_json(res)
        except WebSocketDisconnect:
            return

    @app.post("/api/video/process")
    async def process_video(
        video: Annotated[UploadFile, File()],
        model_id: Annotated[str, Form()] = "",
        sample_fps: Annotated[int, Form()] = 6,
        disable_head_prompt: Annotated[str, Form()] = "false",
        pcd_gamma: Annotated[str, Form()] = "0.0",
    ):
        _require_live()
        ext = Path(video.filename or "clip.mp4").suffix.lower() or ".mp4"
        if ext not in ALLOWED_VIDEO_EXTS:
            raise HTTPException(
                status_code=400, detail="Unsupported video format; use MP4, WebM, or MOV"
            )
        raw = await video.read()
        if len(raw) > MAX_VIDEO_BYTES:
            raise HTTPException(status_code=413, detail="Video exceeds 50 MB limit")

        chosen_model = model_id or engine.active_model_id or initial_model_id
        if not chosen_model:
            raise HTTPException(status_code=400, detail="No model checkpoint available")

        job_id = uuid.uuid4().hex[:12]
        job_dir = tmp_root / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        src_path = job_dir / f"input{ext}"
        src_path.write_bytes(raw)
        disable_prompt = _parse_bool(disable_head_prompt)
        gamma = _parse_gamma(pcd_gamma)

        try:
            result = await run_in_threadpool(
                engine.process_video,
                src_path,
                chosen_model,
                sample_fps,
                disable_prompt,
                gamma,
            )
        except (ValueError, KeyError) as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        playable = await run_in_threadpool(_ensure_browser_playable_video, src_path)
        (job_dir / "manifest.json").write_text(
            json.dumps({"file": playable.name}), encoding="utf-8"
        )
        _prune_tmp_jobs(tmp_root)
        result["job_id"] = job_id
        result["video_url"] = f"/api/video/file/{job_id}"
        return result

    @app.get("/api/video/file/{job_id}")
    def get_video_file(job_id: str):
        if not JOB_ID_RE.match(job_id):
            raise HTTPException(status_code=400, detail="Invalid video job id")
        job_dir = tmp_root / job_id
        manifest = job_dir / "manifest.json"
        if not manifest.is_file():
            raise HTTPException(status_code=404, detail="Video not found")
        fname = json.loads(manifest.read_text(encoding="utf-8")).get("file", "")
        target = job_dir / Path(fname).name
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Video file missing")
        media_type = "video/webm" if target.suffix.lower() == ".webm" else "video/mp4"
        return FileResponse(target, media_type=media_type)

    return app
