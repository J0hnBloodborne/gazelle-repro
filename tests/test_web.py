import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image
from torch import nn

from gazelle.model import GazeLLE
from gazelle.web.app import create_app
from gazelle.web.inference import (
    InferenceEngine,
    assign_track_ids,
    decode_heatmap_b64,
    encode_heatmap_b64,
)
from gazelle.web.registry import ModelPreset, default_model_id, discover_models, discover_samples


def test_discover_models_returns_only_existing_checkpoints_in_order(tmp_path: Path):
    p1 = tmp_path / "runs/train/vitb_vat/epoch_02.pt"
    p2 = tmp_path / "runs/train/clip_vitb16_gazefollow/best.pt"
    p1.parent.mkdir(parents=True)
    p2.parent.mkdir(parents=True)
    p1.write_bytes(b"x")
    p2.write_bytes(b"x")

    models = discover_models(tmp_path)
    assert [m.id for m in models] == ["vitb_vat", "clip_vitb16"]
    assert models[0].featmap_size == (32, 32)
    assert models[0].inout is True
    assert models[1].featmap_size == (28, 28)
    assert models[1].inout is False
    assert default_model_id(models) == "vitb_vat"


def test_discover_models_falls_back_to_official_ckpts(tmp_path: Path):
    off = tmp_path / "runs/ckpts/gazelle_dinov2_vitb14_inout.pt"
    off.parent.mkdir(parents=True)
    off.write_bytes(b"x")

    models = discover_models(tmp_path)
    assert [m.id for m in models] == ["official_vitb_inout"]
    assert default_model_id(models) == "official_vitb_inout"


def test_discover_samples_skips_missing_files(tmp_path: Path):
    assert discover_samples(tmp_path) == []
    img = tmp_path / "runs/data/gazefollow/test2/00000000/00000286.jpg"
    img.parent.mkdir(parents=True)
    img.write_bytes(b"jpg")

    samples = discover_samples(tmp_path)
    assert len(samples) == 1
    assert samples[0].id == "scene_2p"
    assert samples[0].to_public_dict()["url"] == "/api/samples/scene_2p"


class _TinyBackbone(nn.Module):
    def __init__(self, embed_dim=32, patch_size=14):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        for p in self.parameters():
            p.requires_grad = False

    def get_out_size(self, in_size):
        return (in_size[0] // self.patch_size, in_size[1] // self.patch_size)

    def forward(self, x):
        return self.proj(x)


def test_heatmap_b64_roundtrip_and_precision():
    hm = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    encoded = encode_heatmap_b64(hm)
    decoded = decode_heatmap_b64(encoded, size=64)
    assert decoded.shape == (64, 64)
    assert np.max(np.abs(decoded - hm)) <= (1.0 / 255.0) + 1e-6


def test_assign_track_ids_preserves_ids_and_allocates_new():
    prev_boxes = [[0.1, 0.1, 0.3, 0.3], [0.6, 0.2, 0.8, 0.4]]
    prev_ids = [0, 1]
    cur_boxes = [[0.62, 0.21, 0.81, 0.41], [0.2, 0.6, 0.4, 0.8]]
    ids, next_id = assign_track_ids(prev_boxes, prev_ids, cur_boxes, next_id=2)
    assert ids == [1, 2]
    assert next_id == 3


def test_inference_engine_reuses_backbone_across_same_backbone_presets(tmp_path: Path):
    base_bb = _TinyBackbone()
    m_gf = GazeLLE(base_bb, dim=32, num_layers=1, in_size=(56, 56), out_size=(64, 64), inout=False)
    m_io = GazeLLE(base_bb, dim=32, num_layers=1, in_size=(56, 56), out_size=(64, 64), inout=True)
    c_gf = tmp_path / "gf.pt"
    c_io = tmp_path / "io.pt"
    torch.save(m_gf.decoder_state_dict(), c_gf)
    torch.save(m_io.decoder_state_dict(), c_io)

    presets = [
        ModelPreset("vitb_gf", "GF", "G", "dinov2_vitb14", False, c_gf, (4, 4)),
        ModelPreset("vitb_io", "IO", "I", "dinov2_vitb14", True, c_io, (4, 4)),
    ]
    built_backbones = []

    def builder(backbone_name, inout, existing_backbone=None):
        bb = existing_backbone if existing_backbone is not None else _TinyBackbone()
        if existing_backbone is None:
            built_backbones.append(bb)
        model = GazeLLE(bb, dim=32, num_layers=1, in_size=(56, 56), out_size=(64, 64), inout=inout)
        return model, lambda im: torch.zeros(3, 56, 56)

    engine = InferenceEngine(
        presets=presets,
        device=torch.device("cpu"),
        model_builder=builder,
        detector_fn=lambda im, max_width=None: [[0.2, 0.2, 0.4, 0.4]],
    )
    img = Image.new("RGB", (120, 90), color=(40, 50, 60))
    res1 = engine.predict(img, [[0.2, 0.2, 0.4, 0.4]], model_id="vitb_gf")
    res2 = engine.predict(img, [[0.2, 0.2, 0.4, 0.4]], model_id="vitb_io", disable_head_prompt=True)

    assert len(built_backbones) == 1
    assert res1["inout"] is False and res1["inout_scores"] is None
    assert res2["inout"] is True and len(res2["inout_scores"]) == 1
    assert 0.0 <= res2["inout_scores"][0] <= 1.0
    assert decode_heatmap_b64(res2["heatmaps_b64"][0]).shape == (64, 64)


def test_inference_engine_process_video_samples_and_tracks(tmp_path: Path):
    bb = _TinyBackbone()
    m_io = GazeLLE(bb, dim=32, num_layers=1, in_size=(56, 56), out_size=(64, 64), inout=True)
    ckpt = tmp_path / "io.pt"
    torch.save(m_io.decoder_state_dict(), ckpt)
    preset = ModelPreset("vitb_io", "IO", "I", "dinov2_vitb14", True, ckpt, (4, 4))

    mp4 = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(10):
        frame = np.full((120, 160, 3), i * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    def builder(_name, inout, existing_backbone=None):
        b = existing_backbone if existing_backbone is not None else _TinyBackbone()
        return GazeLLE(b, dim=32, num_layers=1, in_size=(56, 56), out_size=(64, 64), inout=inout), (
            lambda im: torch.zeros(3, 56, 56)
        )

    engine = InferenceEngine(
        presets=[preset],
        device=torch.device("cpu"),
        model_builder=builder,
        detector_fn=lambda im, max_width=None: [[0.2, 0.2, 0.4, 0.4]],
    )
    out = engine.process_video(mp4, model_id="vitb_io", sample_fps=5)
    assert out["width"] == 160 and out["height"] == 120
    assert len(out["frames"]) >= 4
    assert all(f["track_ids"] == [0] for f in out["frames"])


def _make_test_app(tmp_path: Path):
    bb = _TinyBackbone()
    m_io = GazeLLE(bb, dim=32, num_layers=1, in_size=(56, 56), out_size=(64, 64), inout=True)
    ckpt = tmp_path / "io.pt"
    torch.save(m_io.decoder_state_dict(), ckpt)
    preset = ModelPreset("vitb_vat", "ViT-B VAT", "In/Out", "dinov2_vitb14", True, ckpt, (4, 4))

    def builder(_name, inout, existing_backbone=None):
        b = existing_backbone if existing_backbone is not None else _TinyBackbone()
        return GazeLLE(b, dim=32, num_layers=1, in_size=(56, 56), out_size=(64, 64), inout=inout), (
            lambda im: torch.zeros(3, 56, 56)
        )

    engine = InferenceEngine(
        presets=[preset],
        device=torch.device("cpu"),
        model_builder=builder,
        detector_fn=lambda im, max_width=None: [[0.15, 0.2, 0.35, 0.45]],
    )
    return create_app(engine=engine, root=tmp_path)


def _jpeg_bytes(w=100, h=80) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=(120, 90, 70)).save(buf, format="JPEG")
    return buf.getvalue()


def test_api_models_detect_and_predict_endpoints(tmp_path: Path):
    app = _make_test_app(tmp_path)
    client = TestClient(app)

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    assert r_models.json()["active_model_id"] == "vitb_vat"

    img_bytes = _jpeg_bytes()
    r_det = client.post("/api/detect", files={"image": ("a.jpg", img_bytes, "image/jpeg")})
    assert r_det.status_code == 200
    assert len(r_det.json()["boxes"]) == 1

    r_pred = client.post(
        "/api/predict",
        files={"image": ("a.jpg", img_bytes, "image/jpeg")},
        data={
            "boxes": json.dumps([[0.15, 0.2, 0.35, 0.45]]),
            "model_id": "vitb_vat",
            "disable_head_prompt": "true",
        },
    )
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert len(body["peaks"]) == 1 and len(body["inout_scores"]) == 1
    assert decode_heatmap_b64(body["heatmaps_b64"][0]).shape == (64, 64)

    r_empty = client.post(
        "/api/predict",
        files={"image": ("a.jpg", img_bytes, "image/jpeg")},
        data={"boxes": "[]", "model_id": "vitb_vat"},
    )
    assert r_empty.status_code == 200 and r_empty.json()["peaks"] == []

    r_bad = client.post("/api/detect", files={"image": ("bad.jpg", b"not-an-image", "image/jpeg")})
    assert r_bad.status_code == 400


def test_ws_webcam_and_video_process_and_path_traversal(tmp_path: Path):
    app = _make_test_app(tmp_path)
    client = TestClient(app)

    b64_img = base64.b64encode(_jpeg_bytes()).decode("ascii")
    with client.websocket_connect("/ws/webcam") as ws:
        ws.send_json({"image_b64": b64_img, "model_id": "vitb_vat", "disable_head_prompt": False})
        msg = ws.receive_json()
        assert len(msg["boxes"]) == 1
        assert msg["track_ids"] == [0]
        assert len(msg["heatmaps_b64"]) == 1

    mp4 = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for _ in range(6):
        writer.write(np.full((120, 160, 3), 80, dtype=np.uint8))
    writer.release()

    r_vid = client.post(
        "/api/video/process",
        files={"video": ("tiny.mp4", mp4.read_bytes(), "video/mp4")},
        data={"model_id": "vitb_vat", "sample_fps": "5", "disable_head_prompt": "false"},
    )
    assert r_vid.status_code == 200
    vbody = r_vid.json()
    assert len(vbody["frames"]) >= 2
    r_file = client.get(vbody["video_url"])
    assert r_file.status_code == 200 and len(r_file.content) > 0

    assert client.get("/api/video/file/..%2F..%2Fsecret").status_code in (400, 404)


def test_static_frontend_assets_served(tmp_path: Path):
    app = _make_test_app(tmp_path)
    client = TestClient(app)
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Gaze-LLE Studio" in r_index.text
    for asset in ("styles.css", "colormap.js", "canvas.js", "charts.js", "app.js"):
        r = client.get(f"/static/{asset}")
        assert r.status_code == 200 and len(r.text) > 100


def test_compare_pcd_uwtf_and_offline_mode(tmp_path: Path):
    app = _make_test_app(tmp_path)
    client = TestClient(app)
    img_bytes = _jpeg_bytes()

    r_cmp = client.post(
        "/api/compare",
        files={"image": ("a.jpg", img_bytes, "image/jpeg")},
        data={
            "boxes": json.dumps([[0.15, 0.2, 0.35, 0.45]]),
            "left_model_id": "vitb_vat",
            "left_pcd_gamma": "0.0",
            "right_model_id": "vitb_vat",
            "right_pcd_gamma": "1.5",
        },
    )
    assert r_cmp.status_code == 200
    body = r_cmp.json()
    assert body["left"]["pcd_gamma"] == 0.0
    assert body["right"]["pcd_gamma"] == 1.5
    assert len(body["left"]["entropies"]) == 1
    assert len(body["right"]["heatmaps_b64"]) == 1

    # Offline --no-gpu app disables live inference cleanly with HTTP 503
    off_app = create_app(engine=None, root=tmp_path, gpu_enabled=False)
    off_client = TestClient(off_app)
    assert off_client.get("/api/models").json()["gpu_mode"] is False
    assert off_client.post("/api/detect", files={"image": ("a.jpg", img_bytes, "image/jpeg")}).status_code == 503
    assert off_client.post("/api/compare", files={"image": ("a.jpg", img_bytes, "image/jpeg")}).status_code == 503
    assert off_client.get("/api/replays/..%2Fsecret").status_code in (400, 404)


def test_api_token_auth_cors_and_websocket(tmp_path: Path):
    secret = "test-secret-token-123"
    app = create_app(
        engine=None,
        root=tmp_path,
        gpu_enabled=False,
        api_token=secret,
        cors_origins=["*"],
    )
    client = TestClient(app)

    # /health stays open without leaking protected routes
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json() == {"status": "ok", "auth_required": True, "gpu_mode": False}

    # Unauthenticated API and browser requests are blocked
    assert client.get("/api/models").status_code == 401
    r_root = client.get("/")
    assert r_root.status_code == 401
    assert "Enter API token" in r_root.text

    # CORS preflight passes without auth
    r_opt = client.options(
        "/api/models",
        headers={"Origin": "https://example.com", "Access-Control-Request-Method": "GET"},
    )
    assert r_opt.status_code == 200
    assert r_opt.headers.get("access-control-allow-origin") == "*"

    # Header and query auth work for API clients
    assert client.get("/api/models", headers={"Authorization": f"Bearer {secret}"}).status_code == 200
    assert client.get("/api/models", headers={"X-API-Key": secret}).status_code == 200
    assert client.get(f"/api/models?token={secret}").status_code == 200
    assert client.get("/api/models", headers={"Authorization": "Bearer wrong"}).status_code == 401

    # Browser login via POST /auth/login sets HttpOnly cookie
    r_bad = client.post("/auth/login", data={"token": "wrong"}, follow_redirects=False)
    assert r_bad.status_code == 401
    r_ok = client.post("/auth/login", data={"token": secret}, follow_redirects=False)
    assert r_ok.status_code == 303
    assert client.get("/").status_code == 200
    assert client.get("/api/models").status_code == 200

    # Fresh client: /?token=<valid> sets cookie and strips token via redirect
    client2 = TestClient(app)
    r_q = client2.get(f"/?token={secret}", follow_redirects=False)
    assert r_q.status_code == 303
    assert r_q.headers["location"] == "/"
    assert client2.get("/api/models").status_code == 200

    # WebSocket rejects unauthenticated connections and accepts valid token
    anon = TestClient(app)
    try:
        with anon.websocket_connect("/ws/webcam"):
            raise AssertionError("Unauthenticated websocket should be rejected")
    except Exception:
        pass

    with anon.websocket_connect(f"/ws/webcam?token={secret}") as ws:
        msg = ws.receive_json()
        assert "disabled in --no-gpu mode" in msg["error"]


def test_username_and_password_auth(tmp_path: Path):
    app = create_app(
        engine=None,
        root=tmp_path,
        gpu_enabled=False,
        api_user="rolaf",
        api_token="secretpass",
    )
    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 401
    assert "placeholder='Username'" in r_root.text
    assert "placeholder='Password'" in r_root.text

    # Wrong username or wrong password fails
    assert client.post("/auth/login", data={"username": "other", "token": "secretpass"}).status_code == 401
    assert client.post("/auth/login", data={"username": "rolaf", "token": "wrong"}).status_code == 401

    # Valid Basic auth works for API clients
    good_basic = base64.b64encode(b"rolaf:secretpass").decode("ascii")
    bad_basic = base64.b64encode(b"other:secretpass").decode("ascii")
    assert client.get("/api/models", headers={"Authorization": f"Basic {bad_basic}"}).status_code == 401
    assert client.get("/api/models", headers={"Authorization": f"Basic {good_basic}"}).status_code == 200

    # Valid form login sets cookie and unlocks UI + API
    r_ok = client.post(
        "/auth/login",
        data={"username": "rolaf", "token": "secretpass"},
        follow_redirects=False,
    )
    assert r_ok.status_code == 303
    assert client.get("/").status_code == 200
    assert client.get("/api/models").status_code == 200
