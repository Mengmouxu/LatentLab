"""V-JEPA 2 spatial latent encoder wrapper with strict causal encoding & CUA cursor augmentation."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def overlay_cua_cursor(
    frames: torch.Tensor,
    cursor_xy: torch.Tensor,
    radius_px: int = 10,
    color: Tuple[float, float, float] = (1.0, 0.15, 0.15),
) -> torch.Tensor:
    """Draw a high-contrast ring at normalized cursor (x, y) in [0, 1] on RGB frames.

    Prevents tiny OS cursors from disappearing after 16x16 ViT patchification.
    frames: (B, T, 3, H, W) in [0, 1]
    cursor_xy: (B, T, 2) normalized (x, y) in [0, 1]
    """
    b, t, _, h, w = frames.shape
    device = frames.device
    out = frames.clone()

    yy = torch.arange(h, device=device, dtype=torch.float32).view(1, 1, h, 1)
    xx = torch.arange(w, device=device, dtype=torch.float32).view(1, 1, 1, w)
    cx = (cursor_xy[..., 0].clamp(0.0, 1.0) * (w - 1)).view(b, t, 1, 1)
    cy = (cursor_xy[..., 1].clamp(0.0, 1.0) * (h - 1)).view(b, t, 1, 1)

    dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
    ring = (dist_sq <= radius_px**2) & (dist_sq >= max(1, radius_px - 3) ** 2)
    ring = ring.unsqueeze(2)

    col = torch.tensor(color, device=device, dtype=out.dtype).view(1, 1, 3, 1, 1)
    return torch.where(ring, col.expand_as(out), out)


class VJEPA2SpatialEncoder(nn.Module):
    """Frozen V-JEPA 2 ViT-g encoder producing strictly causal per-frame spatial latents."""

    def __init__(
        self,
        model_id: str = "facebook/vjepa2-vitg-fpc64-384",
        dtype: torch.dtype = torch.bfloat16,
        freeze: bool = True,
        spatial_pool_stride: int = 2,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        self.model_id = model_id
        self.spatial_pool_stride = spatial_pool_stride
        self.dtype = dtype
        self.backbone = AutoModel.from_pretrained(model_id, torch_dtype=dtype)

        if freeze:
            self.backbone.eval()
            for p in self.backbone.parameters():
                p.requires_grad_(False)

        cfg = self.backbone.config
        self.latent_dim = getattr(cfg, "hidden_size", 1408)
        self.patch_size = getattr(cfg, "patch_size", 16)
        self.tubelet_size = getattr(cfg, "tubelet_size", 2)
        self.crop_size = getattr(cfg, "crop_size", 384)

        self.register_buffer(
            "mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 1, 3, 1, 1), persistent=False
        )

    @torch.no_grad()
    def encode_frames_causal(self, frames_01: torch.Tensor, chunk_size: int = 32) -> torch.Tensor:
        """Strictly causal per-frame spatial encoding via tubelet duplication [x_t, x_t].

        Guarantees zero future-frame leakage (matching V-JEPA 2-AC world modeling)
        and matches real-time single-frame streaming inference!

        frames_01: (N, 3, H, W) float in [0, 1]
        returns:   (N, H_p, W_p, D) in self.dtype
        """
        n, c, h, w = frames_01.shape
        device = frames_01.device
        if (h, w) != (self.crop_size, self.crop_size):
            frames_01 = F.interpolate(
                frames_01.float(), size=(self.crop_size, self.crop_size), mode="bilinear", align_corners=False
            )

        mean = self.mean.squeeze(1).to(device)
        std = self.std.squeeze(1).to(device)
        normed = ((frames_01.float() - mean) / std).to(self.dtype)

        chunks = []
        for i in range(0, n, chunk_size):
            sub = normed[i : i + chunk_size]  # (B, 3, 384, 384)
            # Duplicate frame along temporal axis to satisfy tubelet_size=2 with zero future leakage
            vid = sub.unsqueeze(1).expand(-1, self.tubelet_size, -1, -1, -1).contiguous()
            feat = self.backbone.get_vision_features(pixel_values_videos=vid)  # (B, H*W, D)
            b, hw, d = feat.shape
            side = int(math.isqrt(hw))
            grid = feat.view(b, side, side, d)
            if self.spatial_pool_stride > 1:
                x = grid.permute(0, 3, 1, 2)
                x = F.avg_pool2d(x, kernel_size=self.spatial_pool_stride, stride=self.spatial_pool_stride)
                grid = x.permute(0, 2, 3, 1).contiguous()
            chunks.append(grid)

        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def forward(self, frames_01: torch.Tensor, chunk_size: int = 32) -> torch.Tensor:
        """Encode (B, T, 3, H, W) float in [0, 1] -> (B, T, H_p, W_p, D)."""
        b, t, c, h, w = frames_01.shape
        flat = frames_01.reshape(b * t, c, h, w)
        lat = self.encode_frames_causal(flat, chunk_size=chunk_size)
        _, hp, wp, d = lat.shape
        return lat.view(b, t, hp, wp, d)


class TinyPatchEncoder(nn.Module):
    """Lightweight Conv patch encoder for instant offline unit tests."""

    def __init__(self, in_channels: int = 3, latent_dim: int = 256, patch_size: int = 16) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, latent_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = frames.shape
        x = self.proj(frames.reshape(b * t, c, h, w))
        _, d, hp, wp = x.shape
        x = x.permute(0, 2, 3, 1).reshape(b, t, hp, wp, d)
        return self.norm(x)
