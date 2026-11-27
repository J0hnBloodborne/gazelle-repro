"""Frozen pretrained vision encoders and image transforms for Gaze-LLE."""

import torch
from torch import nn
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TIMM_BACKBONE_MODELS = {
    "clip_vitb16": "vit_base_patch16_clip_224.openai",
    "siglip_vitb16": "vit_base_patch16_siglip_224.webli",
    "mae_vitb16": "vit_base_patch16_224.mae",
}


def get_image_transform(in_size=(448, 448), mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Normalize and resize PIL images for Gaze-LLE visual backbones."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
            transforms.Resize(in_size),
        ]
    )


class DinoV2Backbone(nn.Module):
    """Frozen pretrained DINOv2 encoder loaded from PyTorch Hub."""

    def __init__(self, model_name="dinov2_vitb14"):
        super().__init__()
        self.model_name = model_name
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.embed_dim = self.model.embed_dim
        self.patch_size = self.model.patch_size
        self.mean = IMAGENET_MEAN
        self.std = IMAGENET_STD
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def get_out_size(self, in_size):
        h, w = in_size
        return (h // self.patch_size, w // self.patch_size)

    def get_transform(self, in_size=(448, 448)):
        return get_image_transform(in_size, mean=self.mean, std=self.std)

    def train(self, mode=True):
        super().train(False)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(self, x):
        _, _, h, w = x.shape
        out_h, out_w = self.get_out_size((h, w))
        tokens = self.model.forward_features(x)["x_norm_patchtokens"]
        return tokens.view(x.size(0), out_h, out_w, -1).permute(0, 3, 1, 2).contiguous()


class TimmViTBackbone(nn.Module):
    """Frozen pretrained ViT encoder loaded via timm (CLIP, SigLIP, MAE)."""

    def __init__(self, model_name, pretrained=True):
        super().__init__()
        import timm

        self.model_name = model_name
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
            dynamic_img_size=True,
        )
        self.embed_dim = int(self.model.embed_dim)
        ps = self.model.patch_embed.patch_size
        self.patch_size = int(ps[0] if isinstance(ps, tuple) else ps)
        self.num_prefix_tokens = int(getattr(self.model, "num_prefix_tokens", 0))
        cfg = getattr(self.model, "default_cfg", None) or {}
        self.mean = tuple(cfg.get("mean", IMAGENET_MEAN))
        self.std = tuple(cfg.get("std", IMAGENET_STD))
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def get_out_size(self, in_size):
        h, w = in_size
        return (h // self.patch_size, w // self.patch_size)

    def get_transform(self, in_size=(448, 448)):
        return get_image_transform(in_size, mean=self.mean, std=self.std)

    def train(self, mode=True):
        super().train(False)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(self, x):
        _, _, h, w = x.shape
        out_h, out_w = self.get_out_size((h, w))
        tokens = self.model.forward_features(x)
        patch_tokens = tokens[:, self.num_prefix_tokens :, :]
        expected = out_h * out_w
        if patch_tokens.shape[1] != expected:
            raise RuntimeError(
                f"Unexpected patch token count for {self.model_name}: "
                f"got {patch_tokens.shape[1]}, expected {expected} ({out_h}x{out_w})"
            )
        return (
            patch_tokens.reshape(x.size(0), out_h, out_w, self.embed_dim)
            .permute(0, 3, 1, 2)
            .contiguous()
        )


BACKBONES = {
    "dinov2_vits14": lambda: DinoV2Backbone("dinov2_vits14"),
    "dinov2_vitb14": lambda: DinoV2Backbone("dinov2_vitb14"),
    "dinov2_vitl14": lambda: DinoV2Backbone("dinov2_vitl14"),
    "clip_vitb16": lambda: TimmViTBackbone(TIMM_BACKBONE_MODELS["clip_vitb16"]),
    "siglip_vitb16": lambda: TimmViTBackbone(TIMM_BACKBONE_MODELS["siglip_vitb16"]),
    "mae_vitb16": lambda: TimmViTBackbone(TIMM_BACKBONE_MODELS["mae_vitb16"]),
}


def build_backbone(backbone_name="dinov2_vitb14"):
    """Instantiate a frozen visual backbone by registry name."""
    if backbone_name not in BACKBONES:
        supported = ", ".join(sorted(BACKBONES))
        raise ValueError(f"Unknown backbone '{backbone_name}'. Supported: {supported}")
    return BACKBONES[backbone_name]()
