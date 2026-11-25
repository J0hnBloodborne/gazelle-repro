"""Frozen pretrained vision encoders and image transforms for Gaze-LLE."""

import torch
from torch import nn
from torchvision import transforms


def get_image_transform(in_size=(448, 448)):
    """ImageNet normalization and resize matching Gaze-LLE DINOv2 preprocessing."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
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
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def get_out_size(self, in_size):
        h, w = in_size
        return (h // self.patch_size, w // self.patch_size)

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


BACKBONES = {
    "dinov2_vits14": lambda: DinoV2Backbone("dinov2_vits14"),
    "dinov2_vitb14": lambda: DinoV2Backbone("dinov2_vitb14"),
    "dinov2_vitl14": lambda: DinoV2Backbone("dinov2_vitl14"),
}


def build_backbone(backbone_name="dinov2_vitb14"):
    """Instantiate a frozen visual backbone by registry name."""
    if backbone_name not in BACKBONES:
        supported = ", ".join(sorted(BACKBONES))
        raise ValueError(f"Unknown backbone '{backbone_name}'. Supported: {supported}")
    return BACKBONES[backbone_name]()
