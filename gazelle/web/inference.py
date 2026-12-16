"""Single-slot GPU inference engine, PCD guidance, UWTF video filtering, and heatmap codec."""

from __future__ import annotations

import base64
import threading
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from gazelle.checkpoint import load_decoder_weights, resolve_precision
from gazelle.diagnostics import batch_heatmap_uncertainty, forward_logits
from gazelle.engine import param_counts
from gazelle.model import GazeLLE, build_gazelle
from gazelle.temporal import assign_track_ids, filter_track_causal, filter_track_window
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


def _default_model_builder(backbone_name: str, inout: bool, existing_backbone=None):
    if existing_backbone is not None:
        model = GazeLLE(existing_backbone, inout=inout)
        transform = existing_backbone.get_transform(model.in_size)
        return model, transform
    return build_gazelle(backbone_name, inout=inout)


def _peak_xy(hm) -> list[float]:
    arr = hm.detach().float().cpu().numpy() if isinstance(hm, torch.Tensor) else np.asarray(hm)
    h, w = arr.shape[0], arr.shape[1]
    peak_idx = int(arr.reshape(-1).argmax())
    py, px = divmod(peak_idx, w)
    return [round(px / float(w), 4), round(py / float(h), 4)]


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(p, dtype=np.float32), 1e-5, 1.0 - 1e-5)
    return np.log(c / (1.0 - c)).astype(np.float32)


def _compute_video_smoothness(frames: list[dict]) -> dict[str, float | None]:
    """Compute mean frame-to-frame gaze jump and In/Out class flip rate on tracked frames."""
    last_pos: dict[int, tuple[int, list[float]]] = {}
    last_io: dict[int, tuple[int, bool]] = {}
    jumps = []
    flips = 0
    pairs = 0
    for idx, fr in enumerate(frames):
        tids = fr.get("track_ids") or []
        peaks = fr.get("peaks") or []
        ios = fr.get("inout_scores")
        for j, tid in enumerate(tids):
            if j < len(peaks):
                if tid in last_pos and idx - last_pos[tid][0] <= 2:
                    p0, p1 = last_pos[tid][1], peaks[j]
                    jumps.append(float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])))
                last_pos[tid] = (idx, peaks[j])
            if ios is not None and j < len(ios):
                cur_in = bool(ios[j] >= 0.5)
                if tid in last_io and idx - last_io[tid][0] <= 2:
                    pairs += 1
                    if cur_in != last_io[tid][1]:
                        flips += 1
                last_io[tid] = (idx, cur_in)
    return {
        "gaze_jitter": round(float(np.mean(jumps)), 4) if jumps else None,
        "inout_flip_rate": round(float(flips / pairs), 4) if pairs else None,
    }


class InferenceEngine:
    """Thread-safe single-GPU-slot manager for Gaze-LLE inference, PCD, UWTF, and MTCNN."""

    def __init__(
        self,
        presets: list[ModelPreset],
        device: torch.device | None = None,
        model_builder=None,
        detector_fn=None,
        gpu_enabled: bool = True,
    ):
        self.presets = list(presets)
        self._presets_by_id = {p.id: p for p in self.presets}
        self.gpu_enabled = bool(gpu_enabled)
        if not self.gpu_enabled:
            self.device = torch.device("cpu")
            self.amp_dtype = None
            self.device_label = "CPU · offline replay mode"
        else:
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
        self._backbone_cache: dict[str, tuple[object, object]] = {}
        self._max_cached_backbones: int = 4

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
            cached = self._backbone_cache.get(preset.backbone)
            if cached is not None:
                backbone, _ = cached
                model, transform = self._model_builder(
                    preset.backbone, preset.inout, existing_backbone=backbone
                )
            else:
                if len(self._backbone_cache) >= self._max_cached_backbones:
                    oldest_key = next(iter(self._backbone_cache))
                    del self._backbone_cache[oldest_key]
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
                model, transform = self._model_builder(
                    preset.backbone, preset.inout, existing_backbone=None
                )
                self._backbone_cache[preset.backbone] = (model.backbone, transform)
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
        pcd_gamma: float = 0.0,
        return_raw_logits: bool = False,
    ) -> dict:
        model, transform, preset = self._ensure_model_unlocked(model_id)
        gamma = float(pcd_gamma) if not disable_head_prompt else 0.0
        if not boxes:
            res = {
                "model_id": preset.id,
                "backbone": preset.backbone,
                "inout": preset.inout,
                "featmap_size": list(preset.featmap_size),
                "trainable_params": self._active_trainable_params,
                "pcd_gamma": round(gamma, 3),
                "boxes": [],
                "peaks": [],
                "inout_scores": [] if preset.inout else None,
                "entropies": [],
                "peak_confs": [],
                "heatmaps_b64": [],
                "infer_ms": 0.0,
            }
            if return_raw_logits:
                res["_hm_logits"] = np.zeros((0, 64, 64), dtype=np.float32)
                res["_io_logits"] = np.zeros((0,), dtype=np.float32) if preset.inout else None
            return res

        img_tensor = transform(pil_image).unsqueeze(0).to(self.device)
        box_tuples = [[tuple(float(v) for v in b) for b in boxes]]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        use_pcd = abs(gamma) > 1e-6 and isinstance(model, GazeLLE)
        use_amp = self.amp_dtype is not None and self.device.type == "cuda"
        hm_logits_np = None
        io_logits_np = None

        if use_pcd:
            if use_amp:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    scene = model.backbone(img_tensor)
                    cond_l, io_l = forward_logits(model, img_tensor, box_tuples, scene_feat=scene)
                    sal_l, _ = forward_logits(
                        model, img_tensor, [[None]], disable_head_prompt=True, scene_feat=scene
                    )
            else:
                scene = model.backbone(img_tensor)
                cond_l, io_l = forward_logits(model, img_tensor, box_tuples, scene_feat=scene)
                sal_l, _ = forward_logits(
                    model, img_tensor, [[None]], disable_head_prompt=True, scene_feat=scene
                )
            comb_l = cond_l.float() + gamma * (cond_l.float() - sal_l.float())
            hms = torch.sigmoid(comb_l).cpu()
            hm_logits_np = comb_l.cpu().numpy()
            if io_l is not None:
                io_logits_np = io_l.float().cpu().numpy()
                io_probs = torch.sigmoid(io_l.float()).cpu().tolist()
            else:
                io_probs = None
        else:
            if use_amp:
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
            hms = hm_out[0].float().cpu()
            io_probs = io_out[0].float().cpu().tolist() if io_out is not None else None
            if return_raw_logits:
                hm_logits_np = _prob_to_logit(hms.numpy())
                io_logits_np = (
                    _prob_to_logit(np.asarray(io_probs, dtype=np.float32))
                    if io_probs is not None
                    else None
                )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        unc = batch_heatmap_uncertainty(hms)
        peaks = [_peak_xy(hms[i]) for i in range(hms.shape[0])]
        heatmaps_b64 = [encode_heatmap_b64(hms[i]) for i in range(hms.shape[0])]
        inout_scores = [round(float(v), 4) for v in io_probs] if io_probs is not None else None
        out = {
            "model_id": preset.id,
            "backbone": preset.backbone,
            "inout": preset.inout,
            "featmap_size": list(preset.featmap_size),
            "trainable_params": self._active_trainable_params,
            "pcd_gamma": round(gamma, 3),
            "boxes": [[round(float(v), 5) for v in b] for b in boxes],
            "peaks": peaks,
            "inout_scores": inout_scores,
            "entropies": [round(float(v), 4) for v in unc["entropy"]],
            "peak_confs": [round(float(1.0 - v), 4) for v in unc["neg_peak"]],
            "heatmaps_b64": heatmaps_b64,
            "infer_ms": infer_ms,
        }
        if return_raw_logits:
            out["_hm_logits"] = hm_logits_np
            out["_io_logits"] = io_logits_np
        return out

    def predict(
        self,
        pil_image: Image.Image,
        boxes: list[list[float]],
        model_id: str,
        disable_head_prompt: bool = False,
        pcd_gamma: float = 0.0,
        return_raw_logits: bool = False,
    ) -> dict:
        with self._lock:
            return self._predict_unlocked(
                pil_image,
                boxes,
                model_id,
                disable_head_prompt,
                pcd_gamma=pcd_gamma,
                return_raw_logits=return_raw_logits,
            )

    def compare(
        self,
        pil_image: Image.Image,
        boxes: list[list[float]],
        left_cfg: dict,
        right_cfg: dict,
    ) -> dict:
        """Run two model/prompt/PCD configs sequentially on the same image and boxes."""
        with self._lock:
            left = self._predict_unlocked(
                pil_image,
                boxes,
                left_cfg["model_id"],
                disable_head_prompt=bool(left_cfg.get("disable_head_prompt", False)),
                pcd_gamma=float(left_cfg.get("pcd_gamma", 0.0)),
            )
            right = self._predict_unlocked(
                pil_image,
                boxes,
                right_cfg["model_id"],
                disable_head_prompt=bool(right_cfg.get("disable_head_prompt", False)),
                pcd_gamma=float(right_cfg.get("pcd_gamma", 0.0)),
            )
        return {"left": left, "right": right}

    def detect_and_predict(
        self,
        pil_image: Image.Image,
        model_id: str,
        disable_head_prompt: bool = False,
        max_detect_width: int = 640,
        pcd_gamma: float = 0.0,
        return_raw_logits: bool = False,
    ) -> dict:
        with self._lock:
            boxes, detect_ms = self._detect_unlocked(pil_image, max_width=max_detect_width)
            res = self._predict_unlocked(
                pil_image,
                boxes,
                model_id,
                disable_head_prompt,
                pcd_gamma=pcd_gamma,
                return_raw_logits=return_raw_logits,
            )
            res["detect_ms"] = detect_ms
            res["total_ms"] = round(detect_ms + res["infer_ms"], 2)
            return res

    def process_video(
        self,
        video_path: Path,
        model_id: str,
        sample_fps: int = 6,
        disable_head_prompt: bool = False,
        pcd_gamma: float = 0.0,
        uwtf_window: int = 7,
        uwtf_beta: float = 5.0,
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
        track_store: dict[int, dict[str, list]] = defaultdict(
            lambda: {"frame_pos": [], "head_pos": [], "sample_idx": [], "hm_logits": [], "io_logits": []}
        )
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
                    pred = self._predict_unlocked(
                        pil_img,
                        boxes,
                        model_id,
                        disable_head_prompt,
                        pcd_gamma=pcd_gamma,
                        return_raw_logits=True,
                    )
                    last_meta = pred
                    sample_i = len(frames_out)
                    frames_out.append(
                        {
                            "t": round(frame_idx / fps, 3),
                            "boxes": pred["boxes"],
                            "track_ids": track_ids,
                            "peaks": pred["peaks"],
                            "inout_scores": pred["inout_scores"],
                            "entropies": pred["entropies"],
                            "heatmaps_b64": pred["heatmaps_b64"],
                        }
                    )
                    hm_l = pred.get("_hm_logits")
                    io_l = pred.get("_io_logits")
                    for j, tid in enumerate(track_ids):
                        rec = track_store[tid]
                        rec["frame_pos"].append(sample_i)
                        rec["head_pos"].append(j)
                        rec["sample_idx"].append(sample_i)
                        rec["hm_logits"].append(hm_l[j])
                        if io_l is not None:
                            rec["io_logits"].append(float(io_l[j]))
                    prev_boxes, prev_ids = pred["boxes"], track_ids
                frame_idx += 1

        cap.release()
        if duration <= 0.0 and frame_idx > 0:
            duration = frame_idx / fps

        # Build UWTF temporally filtered overlay frames alongside raw frames for instant Compare.
        uwtf_frames = [
            {
                "t": fr["t"],
                "boxes": fr["boxes"],
                "track_ids": fr["track_ids"],
                "peaks": list(fr["peaks"]),
                "inout_scores": list(fr["inout_scores"]) if fr["inout_scores"] is not None else None,
                "entropies": list(fr["entropies"]),
                "heatmaps_b64": list(fr["heatmaps_b64"]),
            }
            for fr in frames_out
        ]
        for rec in track_store.values():
            if len(rec["hm_logits"]) < 2:
                continue
            hl_arr = np.stack(rec["hm_logits"], axis=0)
            il_arr = np.asarray(rec["io_logits"], dtype=np.float32) if rec["io_logits"] else None
            fi_arr = np.asarray(rec["sample_idx"], dtype=np.int32)
            filt_hm, filt_io = filter_track_window(
                hl_arr,
                il_arr,
                fi_arr,
                window=uwtf_window,
                space="logit",
                uncertainty="entropy",
                beta=uwtf_beta,
                max_gap=3,
            )
            unc_f = batch_heatmap_uncertainty(filt_hm)
            for k, (fpos, hpos) in enumerate(zip(rec["frame_pos"], rec["head_pos"], strict=True)):
                uwtf_frames[fpos]["peaks"][hpos] = _peak_xy(filt_hm[k])
                uwtf_frames[fpos]["heatmaps_b64"][hpos] = encode_heatmap_b64(filt_hm[k])
                uwtf_frames[fpos]["entropies"][hpos] = round(float(unc_f["entropy"][k]), 4)
                if filt_io is not None and uwtf_frames[fpos]["inout_scores"] is not None:
                    uwtf_frames[fpos]["inout_scores"][hpos] = round(float(filt_io[k]), 4)

        raw_smooth = _compute_video_smoothness(frames_out)
        uwtf_smooth = _compute_video_smoothness(uwtf_frames)

        return {
            "duration_sec": round(duration, 2),
            "width": width,
            "height": height,
            "sample_fps": sample_fps,
            "model_id": model_id,
            "pcd_gamma": round(float(pcd_gamma), 3),
            "inout": bool(last_meta["inout"]) if last_meta else False,
            "backbone": last_meta["backbone"] if last_meta else "",
            "trainable_params": last_meta["trainable_params"] if last_meta else 0,
            "process_sec": round(time.perf_counter() - t0, 2),
            "raw_metrics": raw_smooth,
            "uwtf_metrics": uwtf_smooth,
            "frames": frames_out,
            "uwtf_frames": uwtf_frames,
        }


class OnlineCausalSmoother:
    """Per-track online causal UWTF smoother for live WebSocket webcam frames."""

    def __init__(self, alpha: float = 0.45, beta: float = 5.0):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self._state: dict[int, dict] = {}
        self._step = 0

    def reset(self):
        self._state.clear()
        self._step = 0

    def update(self, track_ids: list[int], hm_logits: np.ndarray, io_logits: np.ndarray | None):
        self._step += 1
        out_hm = []
        out_io = [] if io_logits is not None else None
        active = set(track_ids)
        # Drop stale tracks that disappeared for > 15 frames
        for tid in [k for k, v in self._state.items() if k not in active and self._step - v["last"] > 15]:
            del self._state[tid]

        for j, tid in enumerate(track_ids):
            hl = np.asarray(hm_logits[j], dtype=np.float32)
            il = float(io_logits[j]) if io_logits is not None else None
            st = self._state.get(tid)
            if st is None or self._step - st["last"] > 4:
                hm_p, io_p = filter_track_causal(
                    hl[None],
                    None if il is None else np.array([il], dtype=np.float32),
                    np.array([self._step], dtype=np.int32),
                    alpha=self.alpha,
                    space="logit",
                    uncertainty="entropy",
                    beta=self.beta,
                )
                prob = hm_p[0]
                u = float(batch_heatmap_uncertainty(prob)["entropy"][0])
                w = float(np.exp(-self.beta * u))
                self._state[tid] = {
                    "last": self._step,
                    "w": w,
                    "s": w * hl,
                    "w_io": 1.0 if il is not None else 0.0,
                    "s_io": il if il is not None else 0.0,
                }
                out_hm.append(prob)
                if out_io is not None:
                    out_io.append(float(io_p[0]))
            else:
                raw_p = 1.0 / (1.0 + np.exp(-np.clip(hl, -30.0, 30.0)))
                u = float(batch_heatmap_uncertainty(raw_p)["entropy"][0])
                w = float(np.exp(-self.beta * u))
                st["w"] = (1.0 - self.alpha) * st["w"] + self.alpha * w
                st["s"] = (1.0 - self.alpha) * st["s"] + self.alpha * w * hl
                st["last"] = self._step
                filt_l = st["s"] / max(st["w"], 1e-12)
                out_hm.append((1.0 / (1.0 + np.exp(-np.clip(filt_l, -30.0, 30.0)))).astype(np.float32))
                if il is not None and out_io is not None:
                    raw_io = 1.0 / (1.0 + np.exp(-np.clip(il, -30.0, 30.0)))
                    h_io = -(raw_io * np.log(raw_io + 1e-12) + (1.0 - raw_io) * np.log(1.0 - raw_io + 1e-12)) / np.log(2.0)
                    w_io = float(np.exp(-self.beta * h_io))
                    st["w_io"] = (1.0 - self.alpha) * st["w_io"] + self.alpha * w_io
                    st["s_io"] = (1.0 - self.alpha) * st["s_io"] + self.alpha * w_io * il
                    fio = st["s_io"] / max(st["w_io"], 1e-12)
                    out_io.append(float(1.0 / (1.0 + np.exp(-np.clip(fio, -30.0, 30.0)))))
        return out_hm, out_io
