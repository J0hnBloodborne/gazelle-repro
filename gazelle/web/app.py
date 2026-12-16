"""FastAPI application factory, Compare/Results/Replay routes, and WebSocket webcam endpoint."""

from __future__ import annotations

import base64
import hmac
import io
import json
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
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
AUTH_COOKIE_NAME = "gazelle_token"


def _login_html(error: str = "", require_user: bool = False) -> str:
    err_html = f'<p style="color:#b91c1c;margin:0 0 12px;font-size:14px;">{error}</p>' if error else ""
    input_style = (
        "width:100%;box-sizing:border-box;padding:9px 10px;border:1px solid #cbd5e1;"
        "border-radius:6px;margin-bottom:12px;font-size:14px;"
    )
    if require_user:
        prompt = "Sign in to access Gaze-LLE Studio."
        fields = (
            f"<input name='username' type='text' placeholder='Username' autocomplete='username' "
            f"autofocus required style='{input_style}'>"
            f"<input name='token' type='password' placeholder='Password' autocomplete='current-password' "
            f"required style='{input_style}'>"
        )
    else:
        prompt = "Enter API token to access the workbench."
        fields = (
            f"<input name='token' type='password' placeholder='API token' "
            f"autofocus required style='{input_style}'>"
        )
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Gaze-LLE Studio - Sign in</title></head>"
        "<body style='font-family:system-ui,sans-serif;background:#f4f6f9;display:grid;"
        "place-items:center;min-height:100vh;margin:0;color:#0f172a;'>"
        "<form method='post' action='/auth/login' style='background:#fff;padding:28px;"
        "border-radius:10px;border:1px solid #e2e8f0;width:min(340px,90vw);'>"
        "<h1 style='margin:0 0 6px;font-size:18px;'>Gaze-LLE Studio</h1>"
        f"<p style='margin:0 0 16px;font-size:13px;color:#475569;'>{prompt}</p>"
        f"{err_html}"
        f"{fields}"
        "<button type='submit' style='width:100%;padding:9px;background:#1d4ed8;color:#fff;"
        "border:0;border-radius:6px;font-size:14px;font-weight:600;cursor:pointer;'>Sign in</button>"
        "</form></body></html>"
    )


def _extract_basic_creds(headers) -> tuple[str, str] | None:
    auth = headers.get("authorization", "")
    if not auth.lower().startswith("basic "):
        return None
    try:
        decoded = base64.b64decode(auth[6:].strip()).decode("utf-8")
    except Exception:
        return None
    if ":" not in decoded:
        return None
    user, pwd = decoded.split(":", 1)
    return user, pwd


def _extract_token(headers, cookies, query_params) -> str:
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    api_key = headers.get("x-api-key", "")
    if api_key:
        return api_key.strip()
    cookie_tok = cookies.get(AUTH_COOKIE_NAME, "")
    if cookie_tok:
        return cookie_tok.strip()
    return str(query_params.get("token", "")).strip()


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
    api_token: str | None = None,
    api_user: str | None = None,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Create the Gaze-LLE Studio FastAPI app with optional injected engine, offline mode, or auth."""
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
    token_secret = api_token.strip() if api_token else None
    user_secret = api_user.strip() if api_user else None
    cookie_value = f"{user_secret}:{token_secret}" if (user_secret and token_secret) else token_secret

    app = FastAPI(title="Gaze-LLE Studio")

    def _token_ok(candidate: str) -> bool:
        return bool(token_secret and candidate and hmac.compare_digest(candidate, token_secret))

    def _request_authorized(headers, cookies, query_params) -> bool:
        if not token_secret:
            return True
        if user_secret:
            basic = _extract_basic_creds(headers)
            if basic is not None:
                return hmac.compare_digest(basic[0], user_secret) and hmac.compare_digest(
                    basic[1], token_secret
                )
            cookie_tok = cookies.get(AUTH_COOKIE_NAME, "").strip()
            return bool(cookie_value and cookie_tok and hmac.compare_digest(cookie_tok, cookie_value))
        cand = _extract_token(headers, cookies, query_params)
        return _token_ok(cand)

    if token_secret:

        @app.middleware("http")
        async def _auth_middleware(request: Request, call_next):
            path = request.url.path
            if request.method == "OPTIONS" or path in ("/health", "/auth/login"):
                return await call_next(request)

            if not user_secret:
                query_tok = str(request.query_params.get("token", "")).strip()
                if path == "/" and request.method == "GET" and _token_ok(query_tok):
                    resp = RedirectResponse(url="/", status_code=303)
                    resp.set_cookie(AUTH_COOKIE_NAME, token_secret, httponly=True, samesite="lax")
                    return resp

            if _request_authorized(request.headers, request.cookies, request.query_params):
                return await call_next(request)

            if path == "/" and request.method == "GET":
                return HTMLResponse(_login_html(require_user=bool(user_secret)), status_code=401)
            return JSONResponse({"detail": "Invalid or missing credentials"}, status_code=401)

    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _require_live():
        if not gpu_enabled:
            raise HTTPException(
                status_code=503,
                detail="Live inference is disabled in --no-gpu offline replay mode",
            )

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "auth_required": bool(token_secret),
            "gpu_mode": gpu_enabled,
        }

    @app.post("/auth/login")
    def auth_login(
        token: Annotated[str, Form()] = "",
        username: Annotated[str, Form()] = "",
    ):
        if not token_secret:
            return RedirectResponse(url="/", status_code=303)
        user_ok = (not user_secret) or hmac.compare_digest(username.strip(), user_secret)
        if not (user_ok and _token_ok(token.strip())):
            msg = "Invalid username or password." if user_secret else "Invalid API token."
            return HTMLResponse(
                _login_html(msg, require_user=bool(user_secret)),
                status_code=401,
            )
        resp = RedirectResponse(url="/", status_code=303)
        resp.set_cookie(AUTH_COOKIE_NAME, cookie_value or token_secret, httponly=True, samesite="lax")
        return resp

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
        if token_secret and not _request_authorized(
            websocket.headers, websocket.cookies, websocket.query_params
        ):
            await websocket.close(code=4401)
            return
        await websocket.accept()
        if not gpu_enabled:
            await websocket.send_json({"error": "Webcam inference disabled in --no-gpu mode"})
            await websocket.close()
            return
        prev_boxes: list[list[float]] = []
        prev_ids: list[int] = []
        next_id = 0
        frame_idx = 0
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
                run_detect = (frame_idx % 3 == 0) or (not prev_boxes)
                frame_idx += 1
                try:
                    if run_detect:
                        res = await run_in_threadpool(
                            engine.detect_and_predict,
                            pil_img,
                            chosen_model,
                            disable_prompt,
                            320,
                            gamma,
                            use_uwtf,
                        )
                    else:
                        res = await run_in_threadpool(
                            engine.predict,
                            pil_img,
                            prev_boxes,
                            chosen_model,
                            disable_prompt,
                            gamma,
                            use_uwtf,
                        )
                        res["detect_ms"] = 0.0
                        res["total_ms"] = res["infer_ms"]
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
