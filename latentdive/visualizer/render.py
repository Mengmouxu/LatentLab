"""Latent-space heatmap and tri-domain showcase renderer for LatentDive demos."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image


def render_latent_delta_frame(
    rgb_frame: np.ndarray,
    z_curr: torch.Tensor,
    z_pred: torch.Tensor,
    spatial_hw: Tuple[int, int] = (12, 12),
    title: str = "LatentDive",
    subtitle: str = "",
    cursor_xy: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Render side-by-side (RGB + action overlay | JEPA Predicted Latent Delta Heatmap).

    rgb_frame: HxWx3 uint8 RGB
    z_curr, z_pred: (S, D) tensors
    returns: Hx(2W)x3 uint8 RGB composite frame
    """
    h, w = rgb_frame.shape[:2]
    left = rgb_frame.copy()

    # Draw cursor crosshair if CUA
    if cursor_xy is not None:
        cx = int(np.clip(cursor_xy[0], 0.0, 1.0) * (w - 1))
        cy = int(np.clip(cursor_xy[1], 0.0, 1.0) * (h - 1))
        cv2.circle(left, (cx, cy), 14, (255, 45, 85), 3)
        cv2.circle(left, (cx, cy), 4, (255, 255, 255), -1)

    # Compute L2 latent delta magnitude per spatial patch token
    delta = (z_pred.float() - z_curr.float()).norm(dim=-1).detach().cpu().numpy()
    sh, sw = spatial_hw
    grid = delta.reshape(sh, sw)
    g_min, g_max = float(grid.min()), float(grid.max())
    norm_grid = (grid - g_min) / max(1e-6, g_max - g_min)
    heat_u8 = (norm_grid * 255.0).astype(np.uint8)
    heat_up = cv2.resize(heat_u8, (w, h), interpolation=cv2.INTER_CUBIC)
    heat_bgr = cv2.applyColorMap(heat_up, cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    # Blend heatmap softly over darkened RGB so spatial alignment is unmistakable
    right = cv2.addWeighted(rgb_frame, 0.35, heat_rgb, 0.65, 0)

    canvas = np.concatenate([left, right], axis=1)

    # Sleek top HUD banner
    bar_h = 44
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (2 * w, bar_h), (12, 16, 24), -1)
    canvas = cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0)

    cv2.putText(
        canvas,
        f"{title}  |  Input + Action",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 246, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"JEPA Predicted Latent Delta  {subtitle}",
        (w + 12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (120, 235, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def save_tri_domain_showcase(
    domain_frames: Dict[str, List[np.ndarray]],
    output_gif: str | Path,
    output_png: Optional[str | Path] = None,
    fps: int = 4,
) -> None:
    """Stack Robotics, Gaming, and CUA strips vertically into a viral GIF and hero PNG."""
    keys = [k for k in ["Robotics", "Gaming", "CUA (Skydive)"] if k in domain_frames and domain_frames[k]]
    if not keys:
        raise ValueError("No domain frames provided for showcase.")

    min_len = min(len(domain_frames[k]) for k in keys)
    stacked_frames: List[Image.Image] = []

    target_w = domain_frames[keys[0]][0].shape[1]
    for t in range(min_len):
        rows = []
        for k in keys:
            fr = domain_frames[k][t]
            if fr.shape[1] != target_w:
                new_h = int(fr.shape[0] * target_w / fr.shape[1])
                fr = cv2.resize(fr, (target_w, new_h), interpolation=cv2.INTER_AREA)
            rows.append(fr)
            # 4px dark divider
            rows.append(np.full((4, target_w, 3), 18, dtype=np.uint8))
        comp = np.concatenate(rows[:-1], axis=0)
        stacked_frames.append(Image.fromarray(comp))

    out_gif = Path(output_gif)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    stacked_frames[0].save(
        out_gif,
        save_all=True,
        append_images=stacked_frames[1:],
        duration=int(1000 / max(1, fps)),
        loop=0,
        optimize=True,
    )
    if output_png is not None:
        out_png = Path(output_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        mid = len(stacked_frames) // 2
        stacked_frames[mid].save(out_png)
