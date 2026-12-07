"""Single-slot GPU inference engine, cached MTCNN, heatmap codec, and video tracking."""

import base64
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from gazelle.checkpoint import load_decoder_weights, resolve_precision
from gazelle.engine import param_counts
from gazelle.model import GazeLLE, build_gazelle
from gazelle.web.registry import ModelPreset


def encode_heatmap_b64(heatmap) -> str:
    """Quantize a [0, 1] 64x64 heatmap to uint8 and base64-encode its raw bytes."""
    arr = (
        heatmap.detach().float().cpu().numpy()
        if isinstance(heatmap, torch.Tensor)
        else np.asarray(heatmap, dtype=np.float32)
    )
    q = np.round(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode("ascii")


def decode_heatmap_b64(data: str, size: int = 64) -> np.ndarray:
    """Decode a base64 uint8 heatmap back into a float32 [0, 1] (size, size) array."""
    raw = np.frombuffer(base64.b64decode(data), dtype=np.uint8)
    return raw.reshape(size, size).astype(np.float32) / 255.0


def _box_iou(a, b) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def assign_track_ids(
    prev_boxes: list[list[float]],
    prev_ids: list[int],
    cur_boxes: list[list[float]],
    next_id: int,
    iou_threshold: float = 0.25,
) -> tuple[list[int], int]:
    """Match current boxes to previous boxes by greedy IoU for stable track colors."""
    if not cur_boxes:
        return [], next_id
    assigned = [-1] * len(cur_boxes)
    if prev_boxes:
        pairs = []
        for ci, cb in enumerate(cur_boxes):
            for pi, pb in enumerate(prev_boxes):
                iou = _box_iou(cb, pb)
                if iou >= iou_threshold:
                    pairs.append((iou, ci, pi))
        pairs.sort(reverse=True)
        used_c, used_p = set(), set()
        for _iou, ci, pi in pairs:
            if ci in used_c or pi in used_p:
                continue
            assigned[ci] = prev_ids[pi]
            used_c.add(ci)
            used_p.add(pi)
    for ci, tid in enumerate(assigned):
        if tid == -1:
            assigned[ci] = next_id
            next_id += 1
    return assigned, next_id


def _default_model_builder(backbone_name: str, inout: bool, existing_backbone=None):
    if existing_backbone is not None:
        model = GazeLLE(existing_backbone, inout=inout)
        transform = existing_backbone.get_transform(model.in_size)
        return model, transform
    return build_gazelle(backbone_name, inout=inout)


def _peak_xy(hm: torch.Tensor) -> list[float]:
    h, w = hm.shape[0], hm.shape[1]
    peak_idx = int(hm.flatten().argmax().item())
    py, px = divmod(peak_idx, w)
    return [round(px / float(w), 4), round(py / float(h), 4)]


class InferenceEngine:
    """Thread-safe single-GPU-slot manager for Gaze-LLE inference and MTCNN detection."""

    def __init__(
        self,
        presets: list[ModelPreset],
        device: torch.device | None = None,
        model_builder=None,
        detector_fn=None,
    ):
        self.presets = list(presets)
        self._presets_by_id = {p.id: p for p in self.presets}
        self.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.amp_dtype, _ = resolve_precision("bf16", self.device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            self.device_label = f"CUDA · {torch.cuda.get_device_name(self.device)}"
        else:
            self.device_label = "CPU"

        self._model_builder = model_builder or _default_model_builder
        self._detector_fn = detector_fn
        self._mtcnn = None
        self._lock = threading.Lock()

        self.active_model_id: str | None = None
        self._active_preset: ModelPreset | None = None
        self._active_model: GazeLLE | None = None
        self._active_transform = None
        self._active_trainable_params: int = 0

    def _get_mtcnn(self):
        if self._mtcnn is None:
            from facenet_pytorch import MTCNN

            self._mtcnn = MTCNN(keep_all=True, device=self.device)
        return self._mtcnn

    def _detect_unlocked(
        self, pil_image: Image.Image, max_width: int | None = None, pad: float = 0.15
    ) -> tuple[list[list[float]], float]:
        t0 = time.perf_counter()
        if self._detector_fn is not None:
            boxes = self._detector_fn(pil_image, max_width=max_width)
            return (
                [[float(v) for v in b] for b in boxes],
                round((time.perf_counter() - t0) * 1000.0, 2),
            )

        det_img = pil_image
        if max_width is not None and pil_image.width > max_width:
            scale = max_width / float(pil_image.width)
            det_img = pil_image.resize(
                (max_width, max(1, round(pil_image.height * scale))),
                Image.Resampling.BILINEAR,
            )
        detector = self._get_mtcnn()
        boxes, probs = detector.detect(det_img)
        if boxes is None:
            return [], round((time.perf_counter() - t0) * 1000.0, 2)
        width, height = det_img.size
        out = []
        for box, prob in zip(boxes, probs, strict=True):
            if prob is None or prob < 0.85:
                continue
            x0, y0, x1, y1 = box
            bw, bh = x1 - x0, y1 - y0
            nx0 = max(0.0, (x0 - pad * bw) / width)
            ny0 = max(0.0, (y0 - pad * bh) / height)
            nx1 = min(1.0, (x1 + pad * bw) / width)
            ny1 = min(1.0, (y1 + pad * bh) / height)
            out.append(
                [
                    round(float(nx0), 5),
                    round(float(ny0), 5),
                    round(float(nx1), 5),
                    round(float(ny1), 5),
                ]
            )
        return out, round((time.perf_counter() - t0) * 1000.0, 2)

    def detect(
        self, pil_image: Image.Image, max_width: int | None = None
    ) -> tuple[list[list[float]], float]:
        with self._lock:
            return self._detect_unlocked(pil_image, max_width=max_width)

    def _ensure_model_unlocked(self, model_id: str):
        if model_id not in self._presets_by_id:
            raise KeyError(f"Unknown model_id '{model_id}'")
        preset = self._presets_by_id[model_id]
        if self.active_model_id == model_id and self._active_model is not None:
            return self._active_model, self._active_transform, preset

        if (
            self._active_preset is not None
            and self._active_model is not None
            and self._active_preset.backbone == preset.backbone
        ):
            if self._active_preset.inout == preset.inout:
                load_decoder_weights(self._active_model, preset.ckpt_path, strict=True)
                self._active_model.to(self.device).eval()
                model, transform = self._active_model, self._active_transform
            else:
                backbone = self._active_model.backbone
                model, transform = self._model_builder(
                    preset.backbone, preset.inout, existing_backbone=backbone
                )
                load_decoder_weights(model, preset.ckpt_path, strict=True)
                model.to(self.device).eval()
        else:
            if self._active_model is not None:
                del self._active_model
                self._active_model = None
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            model, transform = self._model_builder(
                preset.backbone, preset.inout, existing_backbone=None
            )
            load_decoder_weights(model, preset.ckpt_path, strict=True)
            model.to(self.device).eval()

        self.active_model_id = model_id
        self._active_preset = preset
        self._active_model = model
        self._active_transform = transform
        self._active_trainable_params = param_counts(model)["trainable_params"]
        return model, transform, preset

    def ensure_model(self, model_id: str):
        with self._lock:
            return self._ensure_model_unlocked(model_id)

    @torch.no_grad()
    def _predict_unlocked(
        self,
        pil_image: Image.Image,
        boxes: list[list[float]],
        model_id: str,
        disable_head_prompt: bool = False,
    ) -> dict:
        model, transform, preset = self._ensure_model_unlocked(model_id)
        if not boxes:
            return {
                "model_id": preset.id,
                "backbone": preset.backbone,
                "inout": preset.inout,
                "featmap_size": list(preset.featmap_size),
                "trainable_params": self._active_trainable_params,
                "boxes": [],
                "peaks": [],
                "inout_scores": [] if preset.inout else None,
                "heatmaps_b64": [],
                "infer_ms": 0.0,
            }

        img_tensor = transform(pil_image).unsqueeze(0).to(self.device)
        box_tuples = [[tuple(float(v) for v in b) for b in boxes]]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        if self.amp_dtype is not None and self.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                hm_out, io_out = model(
                    img_tensor,
                    box_tuples,
                    disable_head_prompt=disable_head_prompt,
                    return_inout=True,
                )
        else:
            hm_out, io_out = model(
                img_tensor,
                box_tuples,
                disable_head_prompt=disable_head_prompt,
                return_inout=True,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        hms = hm_out[0].float().cpu()
        peaks = [_peak_xy(hms[i]) for i in range(hms.shape[0])]
        heatmaps_b64 = [encode_heatmap_b64(hms[i]) for i in range(hms.shape[0])]
        inout_scores = (
            [round(float(v), 4) for v in io_out[0].float().cpu().tolist()]
            if io_out is not None
            else None
        )
        return {
            "model_id": preset.id,
            "backbone": preset.backbone,
            "inout": preset.inout,
            "featmap_size": list(preset.featmap_size),
            "trainable_params": self._active_trainable_params,
            "boxes": [[round(float(v), 5) for v in b] for b in boxes],
            "peaks": peaks,
            "inout_scores": inout_scores,
            "heatmaps_b64": heatmaps_b64,
            "infer_ms": infer_ms,
        }

    def predict(
        self,
        pil_image: Image.Image,
        boxes: list[list[float]],
        model_id: str,
        disable_head_prompt: bool = False,
    ) -> dict:
        with self._lock:
            return self._predict_unlocked(pil_image, boxes, model_id, disable_head_prompt)

    def detect_and_predict(
        self,
        pil_image: Image.Image,
        model_id: str,
        disable_head_prompt: bool = False,
        max_detect_width: int = 640,
    ) -> dict:
        with self._lock:
            boxes, detect_ms = self._detect_unlocked(pil_image, max_width=max_detect_width)
            res = self._predict_unlocked(pil_image, boxes, model_id, disable_head_prompt)
            res["detect_ms"] = detect_ms
            res["total_ms"] = round(detect_ms + res["infer_ms"], 2)
            return res

    def process_video(
        self,
        video_path: Path,
        model_id: str,
        sample_fps: int = 6,
        disable_head_prompt: bool = False,
        max_duration_sec: float = 30.0,
        max_frames: int = 180,
    ) -> dict:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Unable to open video file")
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if total_frames > 0 else 0.0
        if duration > max_duration_sec + 0.5:
            cap.release()
            raise ValueError(
                f"Video duration {duration:.1f}s exceeds {max_duration_sec:.0f}s limit"
            )

        sample_fps = max(1, min(int(sample_fps), 12))
        stride = max(1, round(fps / float(sample_fps)))
        t0 = time.perf_counter()
        frames_out = []
        prev_boxes: list[list[float]] = []
        prev_ids: list[int] = []
        next_id = 0
        frame_idx = 0
        last_meta = None

        with self._lock:
            while len(frames_out) < max_frames:
                ret, bgr = cap.read()
                if not ret or bgr is None:
                    break
                if frame_idx % stride == 0:
                    pil_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    boxes, _ = self._detect_unlocked(pil_img, max_width=640)
                    track_ids, next_id = assign_track_ids(prev_boxes, prev_ids, boxes, next_id)
                    pred = self._predict_unlocked(pil_img, boxes, model_id, disable_head_prompt)
                    last_meta = pred
                    frames_out.append(
                        {
                            "t": round(frame_idx / fps, 3),
                            "boxes": pred["boxes"],
                            "track_ids": track_ids,
                            "peaks": pred["peaks"],
                            "inout_scores": pred["inout_scores"],
                            "heatmaps_b64": pred["heatmaps_b64"],
                        }
                    )
                    prev_boxes, prev_ids = pred["boxes"], track_ids
                frame_idx += 1

        cap.release()
        if duration <= 0.0 and frame_idx > 0:
            duration = frame_idx / fps
        return {
            "duration_sec": round(duration, 2),
            "width": width,
            "height": height,
            "sample_fps": sample_fps,
            "model_id": model_id,
            "inout": bool(last_meta["inout"]) if last_meta else False,
            "backbone": last_meta["backbone"] if last_meta else "",
            "trainable_params": last_meta["trainable_params"] if last_meta else 0,
            "process_sec": round(time.perf_counter() - t0, 2),
            "frames": frames_out,
        }
