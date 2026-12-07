# Gaze-LLE Studio Demo UI Design Spec

## Goal

Build a local web demo (`Gaze-LLE Studio`) served on `127.0.0.1:8000` that showcases the reproduced Gaze-LLE models across three interactive modes:

1. **Image Studio:** Upload any photo or pick bundled scenes, run MTCNN auto-detection, manually draw/resize/delete head boxes on canvas (covering back-facing heads), switch curated models, toggle `disable_head_prompt`, and inspect per-person gaze heatmaps, gaze rays, and in/out-of-frame scores.
2. **Live Webcam:** Stream webcam frames over WebSocket with real-time multi-person gaze overlays and click **Freeze frame** to send the current frame and boxes directly into Image Studio.
3. **Short Video:** Upload a short clip (`<= 50 MB`, `<= 30 s`), run sampled multi-person gaze tracking with persistent per-person track colors, and play back with synced canvas overlays, frame-by-frame scrubbing, and an in/out timeline bar.

All inference runs locally on the RTX 3070 (`bf16`, 8 GB VRAM) using existing `gazelle` modules.

## Visual Direction and Layout

### Palette and Typography

The interface uses a matte daylight optical-instrument aesthetic (light neutral chrome surrounding a single dark photographic viewing well). It avoids dark neon SaaS palettes, frosted glassmorphism, gradients, and warm serif editorial templates.

| Token | Value | Role |
| --- | --- | --- |
| `--bg-desk` | `#EEF0F2` | Outer application shell |
| `--bg-panel` | `#F9FAFB` | Top bar and right inspector rail (`1px solid #D8DDE3`, `6px` radius) |
| `--bg-well` | `#15171A` | Dark optical viewport behind photo, webcam, and video frames |
| `--ink-primary` | `#16191D` | Primary labels and headings |
| `--ink-muted` | `#5B636E` | Secondary labels and helper text |
| `--accent` | `#1D5CD6` | Active mode tab, primary button, and keyboard focus ring |
| `--status-in` | `#16803C` | In-frame badge (`score >= 0.5`) |
| `--status-out` | `#B91C1C` | Out-of-frame badge (`score < 0.5`) |

- **Typefaces:** `IBM Plex Sans` for UI labels (sentence case, weights `400`/`500`/`600`) and `IBM Plex Mono` (`font-variant-numeric: tabular-nums`) for telemetry (`ms`, `FPS`, coordinates, in/out probabilities, param counts). Local system sans-serif and monospace stacks serve as offline fallbacks.
- **Person track colors (6-color cycle):** Amber `#F5A623`, Coral `#EE6352`, Teal `#2EC4B6`, Periwinkle `#7B8CDE`, Olive `#95C623`, Rose `#D972A8`.
- **Heatmap ramp:** A 256-entry perceptual `inferno`-style LUT implemented in `colormap.js`. Alpha equals `0` for `p < 0.08` and ramps smoothly up to `opacity` (`default 0.65`) at `p = 1.0`, keeping the underlying image crisp everywhere outside the gaze target.

### Viewport Structure

Full-viewport (`100vh`) two-column workbench with no marketing header or vertical page scroll:

1. **Top bar (`48px` height):** App name (`Gaze-LLE Studio`), segmented mode tabs (`Image`, `Webcam`, `Video`), active model dropdown (grouped by In/Out, GazeFollow, and Backbone Comparison), and device status pill (`CUDA · RTX 3070` or `CPU`).
2. **Central stage (flex fill, dark `#15171A` well):**
   - Centered `<canvas>` (or `<video>` + synced `<canvas>` in Video mode) fitted cleanly to container aspect ratio with DPR scaling.
   - Bottom transport/action bar (`44px` height):
     - **Image mode:** `Upload photo`, `Samples` selector, `Auto-detect`, `Clear boxes`, `Download PNG`, and right-aligned latency readout (`detect + infer ms`).
     - **Webcam mode:** `Start camera` / `Stop camera`, `Freeze frame`, live `FPS` and `ms/frame` readout.
     - **Video mode:** `Upload video`, sample-rate selector (`4 / 6 / 10 FPS`), `Play / Pause`, timeline scrubber + In/Out probability strip, current timestamp `t / duration`, and `Export frame PNG`.
3. **Right inspector rail (`320px` fixed width on desktop; stacks below stage on screens `< 900px`):**
   - **Display & prompt section:** `Head prompt` checkbox (toggles `disable_head_prompt` live), `Heatmap overlay` checkbox, `Heatmap opacity` slider (`0–100%`), and `Gaze vectors` checkbox.
   - **People section:** Header with count and `+ Draw box` toggle button. Scrollable list of detected/drawn people: color dot, label (`P1`, `P2`, ...), In/Out badge (`In 0.94` / `Out 0.12` when model supports `inout`), and delete (`×`) button. Hovering a row or canvas box solos that person's heatmap and gaze ray on the stage; clicking pins/unpins solo mode.
   - **Model info section (mono):** Backbone name, patch grid (`32x32` or `28x28`), trainable decoder params, and `In/Out head: yes/no`.

### Interactive Canvas Behavior

- **Reticles and gaze rays:** Head boxes render as crisp corner brackets (`12px` legs, `2px` stroke) in the person's track color rather than heavy solid boxes. Gaze rays draw from head-box center to the peak fixation point with a tapered line and filled target dot. When an `inout` model predicts `< 0.5`, the ray renders dashed at `40%` opacity and the reticle carries a subtle `OUT` tag.
- **Manual head-box editing (Image mode):**
  - Dragging on empty canvas (or while `+ Draw box` is active) draws a new normalized head box (`>= 12px` in width and height); releasing triggers `/api/predict`.
  - Dragging any of the 4 corner handles of a selected box resizes it; dragging inside moves it; releasing triggers `/api/predict`.
  - Pressing `Delete` / `Backspace` removes the selected box and re-runs `/api/predict` (or clears overlays if 0 boxes remain).

## Backend Architecture

### Dependencies

Add 4 lightweight packages to `requirements.txt` and `.venv`:
- `fastapi`
- `uvicorn[standard]` (includes `websockets`)
- `python-multipart`

### Curated Model Registry (`gazelle/web/registry.py`)

`discover_models(root: Path)` returns only presets whose checkpoint file exists on disk, preserving this order:

| ID | Label | Group | Backbone | `inout` | Checkpoint path |
| --- | --- | --- | --- | --- | --- |
| `vitl_vat` | `ViT-L/14 VAT (In/Out)` | In/Out | `dinov2_vitl14` | `True` | `runs/train/vitl_vat/epoch_02.pt` |
| `vitb_vat` | `ViT-B/14 VAT (In/Out, Fast)` | In/Out | `dinov2_vitb14` | `True` | `runs/train/vitb_vat/epoch_02.pt` |
| `vitl_childplay` | `ViT-L/14 ChildPlay (In/Out)` | In/Out | `dinov2_vitl14` | `True` | `runs/train/vitl_childplay/best.pt` |
| `vitb_childplay` | `ViT-B/14 ChildPlay (In/Out)` | In/Out | `dinov2_vitb14` | `True` | `runs/train/vitb_childplay/best.pt` |
| `vitl_gazefollow` | `ViT-L/14 GazeFollow` | GazeFollow | `dinov2_vitl14` | `False` | `runs/train/vitl_gazefollow/best.pt` |
| `vitb_gazefollow` | `ViT-B/14 GazeFollow` | GazeFollow | `dinov2_vitb14` | `False` | `runs/train/vitb_gazefollow/best.pt` |
| `dinov2_vits14` | `DINOv2 ViT-S/14 (Fastest)` | Backbones | `dinov2_vits14` | `False` | `runs/train/dinov2_vits14_gazefollow/best.pt` |
| `clip_vitb16` | `CLIP ViT-B/16` | Backbones | `clip_vitb16` | `False` | `runs/train/clip_vitb16_gazefollow/best.pt` |
| `siglip_vitb16` | `SigLIP ViT-B/16` | Backbones | `siglip_vitb16` | `False` | `runs/train/siglip_vitb16_gazefollow/best.pt` |
| `mae_vitb16` | `MAE ViT-B/16` | Backbones | `mae_vitb16` | `False` | `runs/train/mae_vitb16_gazefollow/best.pt` |

Fallback entries (`official_vitb_inout`, `official_vitl_inout`, `official_vitb`, `official_vitl` from `runs/ckpts/`) are included only if none of the trained presets above exist on disk. Default active preset on startup: `vitb_vat` (fast, supports `inout`, ready for both Image Studio and Webcam).

`discover_samples(root: Path)` returns existing sample photos from GazeFollow `test2` (matching the verified demo gallery: 2-person, 3-person, 5-person, and 1 back-facing MTCNN failure scene) so users can test immediately without uploading files.

### Single-Slot GPU Engine (`gazelle/web/inference.py`)

`InferenceEngine` encapsulates model loading, MTCNN face detection, single-image inference, and video processing behind a `threading.Lock`:

- **Cached MTCNN singleton:** Constructed lazily once on `self.device` (`keep_all=True`), reused across all `/api/detect`, `/ws/webcam`, and `/api/video/process` calls. For images wider than `640px` during webcam/video detection, detection runs on a downscaled copy (`max_width=640`) and returns normalized `[x0, y0, x1, y1]` boxes (matching original aspect ratio).
- **Backbone reuse on preset switch:** Keeps `(active_preset_id, active_backbone_name, active_model, active_transform)` in a single GPU slot.
  - If the requested preset has the same `backbone` and `inout` flag as `active_model`, only `load_decoder_weights` runs (~50 ms).
  - If the requested preset shares the same `backbone` but differs in `inout`, `GazeLLE(backbone=active_model.backbone, inout=preset.inout)` reuses the already-loaded frozen backbone and loads the new 12 MB decoder (~100 ms).
  - If the requested preset uses a different backbone, the previous model is deleted, `torch.cuda.empty_cache()` runs, and the new backbone + decoder load cleanly (~2–4 s, peak VRAM `<= 2.3 GB`).
- **Heatmap encoding:** Each predicted `64x64` float heatmap in `[0, 1]` is quantized to `uint8` (`np.round(np.clip(hm, 0, 1) * 255).astype(np.uint8)`) and base64-encoded (`4,096` raw bytes -> `5,464` chars). Peak `(gx, gy)` is computed from the exact float `argmax` before quantization.
- **Greedy IoU track assignment (`assign_track_ids`):** For video frames (and optional webcam continuity), matches new frame boxes to previous frame boxes by highest pairwise IoU (`threshold = 0.25`) so each person retains a stable integer `track_id` and consistent track color across frames.

### HTTP and WebSocket API (`gazelle/web/app.py`)

App factory `create_app(engine=None, root=Path("."))` enables unit tests to pass a fast CPU mock/tiny engine without loading real weights.

1. **`GET /api/models`**
   - Response `200`:
     ```json
     {
       "device": "NVIDIA GeForce RTX 3070",
       "active_model_id": "vitb_vat",
       "models": [{"id": "vitb_vat", "label": "...", "group": "In/Out", "backbone": "dinov2_vitb14", "inout": true, "featmap_size": [32, 32]}],
       "samples": [{"id": "scene_2p", "label": "Two people", "url": "/api/samples/scene_2p"}]
     }
     ```
   - `featmap_size` is derived statically from backbone patch size (`[32, 32]` for `dinov2_*`, `[28, 28]` for `*_vitb16`), so `/api/models` never loads unloaded models into VRAM. Exact `trainable_params` is computed from the loaded model on `/api/predict`.
   - `discover_samples` filters to files present on disk so a fresh clone without GazeFollow data still starts cleanly.
2. **`GET /api/samples/{sample_id}`**
   - Serves JPEG image (`404` if unknown).
3. **`POST /api/detect`**
   - Request: `multipart/form-data` with `image` file (`<= 20 MB`, JPEG/PNG/WebP).
   - Response `200`: `{"boxes": [[x0, y0, x1, y1], ...], "width": W, "height": H, "detect_ms": 18.4}`.
   - Returns `boxes: []` when no face is found (never `500`).
4. **`POST /api/predict`**
   - Request: `multipart/form-data` with `image` file, `boxes` (JSON array of `[x0, y0, x1, y1]`), `model_id` (string), `disable_head_prompt` (`"true"`/`"false"`, default `"false"`).
   - Response `200`:
     ```json
     {
       "model_id": "vitb_vat",
       "backbone": "dinov2_vitb14",
       "inout": true,
       "featmap_size": [32, 32],
       "trainable_params": 2860033,
       "boxes": [[0.1, 0.2, 0.3, 0.4]],
       "peaks": [[0.72, 0.54]],
       "inout_scores": [0.941],
       "heatmaps_b64": ["..."],
       "infer_ms": 23.1
     }
     ```
   - If `boxes` is empty `[]`, returns empty `peaks`, `inout_scores`, `heatmaps_b64`, and `infer_ms: 0.0` immediately.
5. **`WS /ws/webcam`**
   - Client sends JSON text messages (one in-flight message at a time for natural backpressure):
     `{"image_b64": "<base64 JPEG>", "model_id": "vitb_vat", "disable_head_prompt": false}`
   - Each WebSocket connection holds its own `(prev_boxes, prev_track_ids, next_track_id)` tracker state so person colors stay stable across live frames without sharing state across connections.
   - Server replies:
     `{"boxes": [...], "track_ids": [...], "peaks": [...], "inout_scores": [...], "heatmaps_b64": [...], "inout": true, "detect_ms": 15.2, "infer_ms": 22.4, "total_ms": 37.6}`
   - On bad payload, replies `{"error": "..."}` without crashing the socket.
6. **`POST /api/video/process`**
   - Request: `multipart/form-data` with `video` file (`<= 50 MB`, `.mp4`/`.webm`/`.mov`), `model_id`, `sample_fps` (int clamped to `1..12`, default `6`), `disable_head_prompt` (bool).
   - Rejects clips longer than `30.0 s` with HTTP `400` and files larger than `50 MB` with HTTP `413`.
   - Saves uploaded video to `runs/web_tmp/<job_id>/input.<ext>` (pruning older job folders so at most 5 remain on disk). If the container is `.mov` or non-H.264, transcodes to browser-playable H.264 MP4 via `ffmpeg`; otherwise serves the uploaded MP4/WebM directly at `/api/video/file/{job_id}`.
   - Samples up to `180` frames evenly at `sample_fps`, runs cached MTCNN + Gaze-LLE + `assign_track_ids`, and returns:
     ```json
     {
       "job_id": "a1b2c3d4",
       "video_url": "/api/video/file/a1b2c3d4",
       "duration_sec": 12.4,
       "width": 1280,
       "height": 720,
       "sample_fps": 6,
       "model_id": "vitb_vat",
       "inout": true,
       "process_sec": 3.8,
       "frames": [
         {"t": 0.0, "boxes": [...], "track_ids": [0, 1], "peaks": [...], "inout_scores": [0.95, 0.12], "heatmaps_b64": [...]}
       ]
     }
     ```
7. **`GET /api/video/file/{job_id}`**
   - Serves the stored video with `FileResponse` (supports HTTP Range requests for browser scrubbing). Strict regex validation on `job_id` (`^[a-f0-9]{12}$`) prevents path traversal.

### CLI Entrypoint (`scripts/serve.py`)

```bash
python -m scripts.serve --host 127.0.0.1 --port 8000 --default-model vitb_vat
```

Binds `127.0.0.1` by default (local only). Pre-warms the default model on startup so the first UI request responds immediately.

## Error Handling

- **Zero faces detected:** Returns `boxes: []` cleanly; UI keeps the image on stage and shows an inline non-modal notice: `"No faces detected. Drag on the image to draw a head box."`
- **Model switching:** Disables the preset dropdown and shows `"Loading <label>..."` in the top bar while keeping the current photo and boxes intact; once loaded, automatically re-runs inference on the current boxes.
- **Invalid or oversized files:** Returns `400` (unsupported MIME/format, corrupt image, clip > 30 s) or `413` (image > 20 MB, video > 50 MB) with plain error text shown in a dismissible status strip.
- **Webcam unavailable or denied:** Displays a plain message inside the Webcam stage explaining how to grant browser camera access, plus a direct button back to Image mode.

## File Layout

```text
gazelle/web/
  __init__.py
  registry.py      # ModelPreset, SampleItem, discover_models(), discover_samples()
  inference.py     # InferenceEngine, encode_heatmap_b64(), assign_track_ids()
  app.py           # create_app(engine=None, root=Path(".")) FastAPI + WS routes
  static/
    index.html     # Single-page workbench markup
    styles.css     # Matte daylight optical-instrument tokens and responsive layout
    colormap.js    # 256-entry perceptual inferno LUT + alpha ramp + offscreen decode
    canvas.js      # Reticles, tapered gaze rays, heatmap compositor, interactive box editor
    app.js         # State store, mode switching, API/WS clients, video scrubber sync
scripts/
  serve.py         # Local uvicorn launcher
tests/
  test_web.py      # Unit and FastAPI TestClient integration suite
```

## Testing and Verification

1. **Automated CPU suite (`tests/test_web.py`):**
   - `discover_models` returns only checkpoints present on disk and falls back cleanly when trained checkpoints are absent.
   - `encode_heatmap_b64` roundtrips `64x64` arrays with exact shape and `<= 1/255` quantization error.
   - `assign_track_ids` preserves person IDs across moved/slightly jittered boxes, allocates new IDs for entrants, and handles empty frames.
   - `InferenceEngine` reuses the frozen backbone object when switching between same-backbone presets (`inout=False` vs `inout=True`) and produces valid peaks/heatmaps on `TinyBackbone`.
   - FastAPI `TestClient` tests for `GET /`, `GET /api/models`, `POST /api/detect`, `POST /api/predict` (normal, `disable_head_prompt=True`, empty boxes, bad image `400`), `WS /ws/webcam` frame roundtrip, and `POST /api/video/process` + `GET /api/video/file/{job_id}` on a synthetic 6-frame MP4 generated via `cv2.VideoWriter` in `tmp_path` (plus path-traversal rejection `400`/`404`).
2. **Code quality:** `ruff check .` and full `pytest -q tests` pass with zero warnings/errors.
3. **Live local verification:** Start `python -m scripts.serve` on RTX 3070, inspect the live app in a browser across Image Studio (sample multi-person scene, hover-solo heatmap, back-facing manual box draw, `Head prompt` toggle, model switch), Webcam mode controls, and Video upload + playback scrubbing, and confirm peak VRAM and latency stay within budget.
