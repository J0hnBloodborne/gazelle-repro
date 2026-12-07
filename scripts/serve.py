"""Launch the local Gaze-LLE Studio web demo on localhost."""

import argparse
from pathlib import Path

import uvicorn

from gazelle.web.app import create_app
from gazelle.web.inference import InferenceEngine
from gazelle.web.registry import default_model_id, discover_models


def main():
    ap = argparse.ArgumentParser(description="Run Gaze-LLE Studio locally")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--default-model", default=None)
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()

    root = Path(".")
    presets = discover_models(root)
    if not presets:
        raise SystemExit(
            "No trained or official checkpoints found under runs/train/ or runs/ckpts/."
        )

    chosen = args.default_model or default_model_id(presets)
    engine = InferenceEngine(presets=presets)
    if not args.no_warmup and chosen:
        print(f"Pre-warming {chosen} on {engine.device_label}...", flush=True)
        engine.ensure_model(chosen)

    app = create_app(engine=engine, root=root, default_model=chosen)
    print(f"Gaze-LLE Studio running at http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
