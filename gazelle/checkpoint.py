"""Shared checkpointing, precision selection, seeding, and JSONL logging helpers."""

import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed):
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_precision(precision, device):
    """Map precision string ('bf16', 'fp16', 'fp32') to (amp_dtype, use_grad_scaler)."""
    if device.type != "cuda" or precision == "fp32":
        return None, False
    if precision == "bf16":
        return torch.bfloat16, False
    if precision == "fp16":
        return torch.float16, True
    raise ValueError(f"Unsupported precision: {precision}")


def atomic_save(obj, path):
    """Write a PyTorch checkpoint atomically via a temporary file and os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_decoder_weights(model, ckpt_path, strict=True):
    """Load either a decoder-only .pt checkpoint or a resumable last.pt into model."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if "decoder" in state and isinstance(state["decoder"], dict):
        state = state["decoder"]
    model.load_decoder_state_dict(state, strict=strict)


def load_resume_checkpoint(ckpt_path, model, optimizer, scheduler, device, scaler=None):
    """Restore model, optimizer, optional scheduler, optional scaler, and counters from last.pt."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_decoder_state_dict(ckpt["decoder"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    return {
        "start_epoch": int(ckpt["epoch"]) + 1,
        "global_step": int(ckpt.get("global_step", 0)),
        "best_min_l2": float(ckpt.get("best_min_l2", 1.0)),
        "elapsed_sec": float(ckpt.get("elapsed_sec", 0.0)),
    }


def append_jsonl(path, record):
    """Append one JSON record line to a JSONL log file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
