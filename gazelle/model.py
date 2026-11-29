"""Gaze-LLE decoder architecture (Ryan et al., CVPR 2025)."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from gazelle.backbones import build_backbone, get_image_transform


def positional_encoding_2d(d_model, height, width):
    """2D sin/cos positional encoding of shape (d_model, height, width)."""
    if d_model % 4 != 0:
        raise ValueError(f"d_model must be divisible by 4, got {d_model}")
    pe = torch.zeros(d_model, height, width)
    half = d_model // 2
    div_term = torch.exp(torch.arange(0.0, half, 2) * -(math.log(10000.0) / half))
    pos_w = torch.arange(0.0, width).unsqueeze(1)
    pos_h = torch.arange(0.0, height).unsqueeze(1)
    pe[0:half:2] = torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    pe[1:half:2] = torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    pe[half::2] = torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
    pe[half + 1 :: 2] = torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
    return pe


class DropPath(nn.Module):
    """Stochastic depth per sample."""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * mask


class MultiHeadSelfAttention(nn.Module):
    """Self-attention using PyTorch SDPA with fused QKV projection."""

    def __init__(self, dim, num_heads=8):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class MLP(nn.Module):
    """Two-layer GELU feed-forward network."""

    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer block matching Gaze-LLE decoder weights."""

    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, drop_path=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = MultiHeadSelfAttention(dim, num_heads=num_heads)
        self.drop_path1 = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim, int(dim * mlp_ratio))
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x):
        x = x + self.drop_path1(self.attn(self.norm1(x)))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class GazeLLE(nn.Module):
    """Frozen scene encoder + head-box positional prompt + lightweight gaze decoder."""

    def __init__(
        self,
        backbone,
        dim=256,
        num_layers=3,
        in_size=(448, 448),
        out_size=(64, 64),
        use_head_prompt=True,
        inout=False,
    ):
        super().__init__()
        self.backbone = backbone
        self.dim = dim
        self.num_layers = num_layers
        self.in_size = in_size
        self.out_size = out_size
        self.use_head_prompt = use_head_prompt
        self.inout = inout
        self.featmap_h, self.featmap_w = backbone.get_out_size(in_size)

        self.linear = nn.Conv2d(backbone.embed_dim, dim, kernel_size=1)
        self.head_token = nn.Embedding(1, dim)
        self.register_buffer("pos_embed", positional_encoding_2d(dim, self.featmap_h, self.featmap_w))
        if self.inout:
            self.inout_token = nn.Embedding(1, dim)
        self.transformer = nn.Sequential(
            *[
                TransformerBlock(dim=dim, num_heads=8, mlp_ratio=4.0, drop_path=0.1)
                for _ in range(num_layers)
            ]
        )
        self.heatmap_head = nn.Sequential(
            nn.ConvTranspose2d(dim, dim, kernel_size=2, stride=2),
            nn.Conv2d(dim, 1, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        if self.inout:
            self.inout_head = nn.Sequential(
                nn.Linear(dim, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, 1),
                nn.Sigmoid(),
            )

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def build_head_maps(self, bboxes, device, dtype):
        """Convert normalized per-image head boxes into a stacked (N_total, H, W) binary mask."""
        h, w = self.featmap_h, self.featmap_w
        maps = []
        for img_bboxes in bboxes:
            for bbox in img_bboxes:
                head_map = torch.zeros((h, w), dtype=dtype)
                if bbox is not None:
                    xmin, ymin, xmax, ymax = bbox
                    x0 = max(0, min(round(xmin * w), w))
                    y0 = max(0, min(round(ymin * h), h))
                    x1 = max(0, min(round(xmax * w), w))
                    y1 = max(0, min(round(ymax * h), h))
                    head_map[y0:y1, x0:x1] = 1.0
                maps.append(head_map)
        return torch.stack(maps, dim=0).to(device=device, dtype=dtype)

    def forward(
        self,
        images,
        bboxes,
        disable_head_prompt=False,
        return_inout=False,
        return_inout_logits=False,
    ):
        """Predict per-person 64x64 gaze heatmaps and optional in/out-of-frame scores."""
        counts = [len(b) for b in bboxes]
        x = self.backbone(images)
        x = self.linear(x)
        x = x + self.pos_embed.to(dtype=x.dtype)

        counts_t = torch.tensor(counts, device=x.device)
        x = torch.repeat_interleave(x, counts_t, dim=0)

        if self.use_head_prompt and not disable_head_prompt:
            head_maps = self.build_head_maps(bboxes, device=x.device, dtype=x.dtype)
            x = x + head_maps.unsqueeze(1) * self.head_token.weight.to(dtype=x.dtype).view(
                1, -1, 1, 1
            )

        x = x.flatten(2).transpose(1, 2)
        if self.inout:
            inout_tok = self.inout_token.weight.to(dtype=x.dtype).unsqueeze(0).expand(
                x.shape[0], -1, -1
            )
            x = torch.cat([inout_tok, x], dim=1)

        x = self.transformer(x)

        inout_preds = None
        if self.inout:
            inout_logits = self.inout_head[:-1](x[:, 0, :]).squeeze(-1)
            inout_vals = inout_logits if return_inout_logits else self.inout_head[-1](inout_logits)
            inout_preds = torch.split(inout_vals, counts, dim=0)
            x = x[:, 1:, :]

        x = x.transpose(1, 2).reshape(x.shape[0], self.dim, self.featmap_h, self.featmap_w)
        x = self.heatmap_head(x).squeeze(1)
        if tuple(x.shape[-2:]) != tuple(self.out_size):
            x = F.interpolate(
                x.unsqueeze(1), size=self.out_size, mode="bilinear", align_corners=False
            ).squeeze(1)
        heatmaps = torch.split(x, counts, dim=0)
        if return_inout:
            return heatmaps, inout_preds
        return heatmaps

    def decoder_state_dict(self):
        """Return only non-backbone state_dict entries (~11-12 MB)."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("backbone.")}

    def load_decoder_state_dict(self, state_dict, strict=True):
        """Load decoder weights (compatible with official fkryan/gazelle .pt checkpoints)."""
        dec_sd = {k: v for k, v in state_dict.items() if not k.startswith("backbone.")}
        expected = set(self.decoder_state_dict().keys())
        provided = set(dec_sd.keys())
        missing = expected - provided
        unexpected = provided - expected
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"Decoder state_dict mismatch: missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}"
            )
        merged = self.state_dict()
        for k in expected & provided:
            merged[k] = dec_sd[k]
        self.load_state_dict(merged, strict=True)


def build_gazelle(backbone_name="dinov2_vitb14", num_layers=3, use_head_prompt=True, inout=False):
    """Build a GazeLLE model with a frozen visual backbone and its image transform."""
    backbone = build_backbone(backbone_name)
    model = GazeLLE(backbone, num_layers=num_layers, use_head_prompt=use_head_prompt, inout=inout)
    transform = (
        backbone.get_transform(model.in_size)
        if hasattr(backbone, "get_transform")
        else get_image_transform(model.in_size)
    )
    return model, transform
