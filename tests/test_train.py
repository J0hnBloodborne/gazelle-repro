import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset

from gazelle.checkpoint import atomic_save, load_resume_checkpoint, resolve_precision
from gazelle.engine import build_optimizer_param_groups, train_one_epoch
from gazelle.model import GazeLLE


class TinyBackbone(nn.Module):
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


class SyntheticTrainDataset(Dataset):
    def __init__(self, n=6):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        img = torch.randn(3, 56, 56)
        bbox = [0.2, 0.2, 0.5, 0.5]
        gx, gy = [0.7], [0.7]
        hm = torch.zeros(8, 8)
        hm[5, 5] = 1.0
        return img, bbox, gx, gy, torch.tensor(1), 56, 56, hm


def test_atomic_save_and_resume_roundtrip(tmp_path: Path):
    model = GazeLLE(TinyBackbone(), dim=32, num_layers=1, in_size=(56, 56), out_size=(8, 8))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15, eta_min=1e-7)

    ckpt_path = tmp_path / "last.pt"
    state = {
        "decoder": model.decoder_state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "epoch": 3,
        "global_step": 120,
        "best_min_l2": 0.052,
        "elapsed_sec": 900.5,
    }
    atomic_save(state, ckpt_path)
    assert ckpt_path.exists()
    assert not (tmp_path / "last.pt.tmp").exists()

    model2 = GazeLLE(TinyBackbone(), dim=32, num_layers=1, in_size=(56, 56), out_size=(8, 8))
    opt2 = torch.optim.Adam([p for p in model2.parameters() if p.requires_grad], lr=1e-3)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=15, eta_min=1e-7)
    meta = load_resume_checkpoint(ckpt_path, model2, opt2, sched2, device=torch.device("cpu"))
    assert meta["start_epoch"] == 4
    assert meta["global_step"] == 120
    assert meta["best_min_l2"] == 0.052
    assert meta["elapsed_sec"] == 900.5
    for k, v in model.decoder_state_dict().items():
        assert torch.equal(v, model2.decoder_state_dict()[k])


def test_train_one_epoch_updates_decoder_only_and_logs(tmp_path: Path):
    torch.manual_seed(0)
    backbone = TinyBackbone()
    backbone_before = backbone.proj.weight.detach().clone()
    model = GazeLLE(backbone, dim=32, num_layers=1, in_size=(56, 56), out_size=(8, 8))
    decoder_before = model.linear.weight.detach().clone()

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5, eta_min=1e-7)
    dl = torch.utils.data.DataLoader(
        SyntheticTrainDataset(n=6), batch_size=2, shuffle=False, collate_fn=_collate
    )
    log_path = tmp_path / "log.jsonl"

    avg_loss, steps, hit_deadline = train_one_epoch(
        model=model,
        loader=dl,
        optimizer=opt,
        scheduler=sched,
        device=torch.device("cpu"),
        amp_dtype=None,
        grad_accum=2,
        epoch=0,
        global_step=0,
        log_path=log_path,
        save_fn=lambda _step: None,
        log_every=1,
        max_steps=2,
    )

    assert hit_deadline is False
    assert steps == 2
    assert avg_loss > 0.0 and torch.isfinite(torch.tensor(avg_loss))
    assert torch.equal(backbone.proj.weight, backbone_before)
    assert not torch.equal(model.linear.weight, decoder_before)
    lines = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert len(lines) == 2
    assert lines[0]["event"] == "train"


def test_resolve_precision_supports_bf16_fp16_fp32():
    cuda = torch.device("cuda")
    cpu = torch.device("cpu")
    assert resolve_precision("bf16", cuda) == (torch.bfloat16, False)
    assert resolve_precision("fp16", cuda) == (torch.float16, True)
    assert resolve_precision("fp32", cuda) == (None, False)
    assert resolve_precision("fp16", cpu) == (None, False)


def test_train_one_epoch_stops_cleanly_at_deadline(tmp_path: Path):
    torch.manual_seed(0)
    model = GazeLLE(TinyBackbone(), dim=32, num_layers=1, in_size=(56, 56), out_size=(8, 8))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5, eta_min=1e-7)
    dl = torch.utils.data.DataLoader(
        SyntheticTrainDataset(n=8), batch_size=2, shuffle=False, collate_fn=_collate
    )
    saved = []
    _avg_loss, steps, hit_deadline = train_one_epoch(
        model=model,
        loader=dl,
        optimizer=opt,
        scheduler=sched,
        device=torch.device("cpu"),
        amp_dtype=None,
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        grad_accum=1,
        epoch=0,
        global_step=0,
        log_path=tmp_path / "log.jsonl",
        save_fn=lambda s: saved.append(s),
        log_every=1,
        deadline=0.0,
    )
    assert hit_deadline is True
    assert steps == 1
    assert saved == [1]


def _collate(batch):
    cols = list(zip(*batch, strict=True))
    return tuple(torch.stack(c) if isinstance(c[0], torch.Tensor) else list(c) for c in cols)


class SyntheticMixedInoutDataset(Dataset):
    def __init__(self, inout_flags):
        self.flags = list(inout_flags)

    def __len__(self):
        return len(self.flags)

    def __getitem__(self, idx):
        flag = self.flags[idx]
        img = torch.randn(3, 56, 56)
        bbox = [0.2, 0.2, 0.5, 0.5]
        gx, gy = ([0.7], [0.7]) if flag else ([-1.0], [-1.0])
        hm = torch.zeros(8, 8)
        if flag:
            hm[5, 5] = 1.0
        return img, bbox, gx, gy, torch.tensor(flag, dtype=torch.long), 56, 56, hm


def test_build_optimizer_param_groups_splits_inout_lr():
    model = GazeLLE(
        TinyBackbone(), dim=32, num_layers=1, in_size=(56, 56), out_size=(8, 8), inout=True
    )
    groups = build_optimizer_param_groups(model, lr=1e-5, lr_inout=1e-2)
    assert len(groups) == 2
    by_lr = {g["lr"]: g["params"] for g in groups}
    assert set(by_lr) == {1e-2, 1e-5}
    total_grouped = sum(p.numel() for g in groups for p in g["params"])
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_grouped == total_trainable


def test_train_one_epoch_inout_handles_mixed_and_all_out_of_frame_batches(tmp_path: Path):
    torch.manual_seed(0)
    model = GazeLLE(
        TinyBackbone(), dim=32, num_layers=1, in_size=(56, 56), out_size=(8, 8), inout=True
    )
    inout_before = model.inout_token.weight.detach().clone()
    groups = build_optimizer_param_groups(model, lr=1e-4, lr_inout=1e-2)
    opt = torch.optim.Adam(groups)
    # Batch 1: mixed (1 in, 1 out); Batch 2: all out-of-frame (0, 0) must not produce NaN
    dl = torch.utils.data.DataLoader(
        SyntheticMixedInoutDataset([1, 0, 0, 0]), batch_size=2, shuffle=False, collate_fn=_collate
    )
    avg_loss, steps, hit_deadline = train_one_epoch(
        model=model,
        loader=dl,
        optimizer=opt,
        scheduler=None,
        device=torch.device("cpu"),
        amp_dtype=None,
        grad_accum=1,
        epoch=0,
        global_step=0,
        log_path=tmp_path / "log.jsonl",
        save_fn=lambda _s: None,
        log_every=1,
        inout_loss_lambda=1.0,
    )
    assert hit_deadline is False
    assert steps == 2
    assert torch.isfinite(torch.tensor(avg_loss)) and avg_loss > 0.0
    assert not torch.equal(model.inout_token.weight, inout_before)


def test_train_one_epoch_inout_recovers_from_saturated_logits(tmp_path: Path):
    torch.manual_seed(0)
    model = GazeLLE(
        TinyBackbone(), dim=32, num_layers=1, in_size=(56, 56), out_size=(8, 8), inout=True
    )
    # Bias +25 saturates sigmoid to exact 1.0 even in fp32; logit-space BCE must still update it.
    with torch.no_grad():
        model.inout_head[3].bias.fill_(25.0)
    bias_before = model.inout_head[3].bias.detach().clone()
    opt = torch.optim.Adam(build_optimizer_param_groups(model, lr=1e-4, lr_inout=1e-2))
    dl = torch.utils.data.DataLoader(
        SyntheticMixedInoutDataset([0, 0, 1, 0]), batch_size=2, shuffle=False, collate_fn=_collate
    )
    avg_loss, _steps, _hit = train_one_epoch(
        model=model,
        loader=dl,
        optimizer=opt,
        scheduler=None,
        device=torch.device("cpu"),
        amp_dtype=None,
        grad_accum=1,
        epoch=0,
        global_step=0,
        log_path=tmp_path / "log.jsonl",
        save_fn=lambda _s: None,
        log_every=1,
        inout_loss_lambda=1.0,
    )
    assert torch.isfinite(torch.tensor(avg_loss))
    assert model.inout_head[3].bias.item() < bias_before.item()
