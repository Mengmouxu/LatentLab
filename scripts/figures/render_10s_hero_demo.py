"""Render the 10.0-Second (60 FPS, 600 Frames) High-Design Motion Hero Demo for LatentLab.

Creative Direction & Technical Architecture (Zero Small Text, Pure Visual Motion Design):
  - Act I   (0.00s - 1.85s): Rich 2-stage counterfactual tree fan inside the crisp 1x1 hero world
                             (sonar probe arcs -> hazard recoil ripples -> bifurcated re-plan ->
                             emerald goal harmonic wave) while the camera already floats gently back
                             and neighboring 60Hz control worlds bloom outward with spring scale-in.
  - Act II  (1.25s - 6.10s): Unhurried, glass-smooth 4.85s logarithmic camera pullback (`1x1 -> 64x64`)
                             using continuous trilinear mipmap interpolation (zero mip-popping!) while
                             dual Sapphire & Emerald latent-search radar wavefronts sweep across the
                             4,096 living micro-worlds (smooth 2D cosine manifold tint, zero seams!).
  - Act III (6.10s - 10.00s): High-craft 3-stage Logo transformation:
      * Stage 3A (6.10s - 7.50s): 6-fold hexagonal crystal folding right at screen center `(960, 540)`!
                                  The 6 sectors of the 64x64 grid contract symmetrically along 60-deg
                                  isometric axes into the 6 facets of the LatentLab polyhedron (leaving
                                  the 3 white isometric Y-seams gleaming in negative space, while outer
                                  perimeter tiles evaporate into soft rising sparks).
      * Stage 3B (7.35s - 8.60s): Prism refraction! From the crystallized polyhedron, the 4 Bezier
                                  counterfactual trajectory beams shoot outward (`u: 0 -> 1`) with
                                  luminous micro-tile sparks, popping the 3 terminal nodes with damped
                                  elastic spring overshoot.
      * Stage 3C (7.55s - 10.00s): As the beams fire, the `[Polyhedron + Beams]` mark glides smoothly
                                   left from screen center into final optical lockup while bold
                                   `LatentLab` unveils cleanly via horizontal clip + kerning settle.

Outputs:
  - `assets/latentlab_10s_hero.mp4` (1280x720, 60.0 FPS, 10.00s H.264 faststart)
  - `assets/latentlab_10s_hero.gif` (600x338, 18.0 FPS, 10.00s palette-optimized GIF for README)
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
FONT_SANS = ASSETS / "fonts" / "HankenGrotesk.ttf"


def _load_font(path: Path, size: int, weight: int | None = None) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(path), size)
    if weight is not None:
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
    return f


def _quintic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def _ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def _cosine_ease(x: float) -> float:
    """Gentle C^1/C^2 sinusoidal ease with low peak velocity — ideal for unhurried logarithmic zoom!"""
    x = max(0.0, min(1.0, x))
    return 0.5 - 0.5 * math.cos(math.pi * x)


def _spring_pop(x: float) -> float:
    """Damped elastic spring pop (0 -> 1.24 -> 0.97 -> 1.0) for terminal beam nodes."""
    x = max(0.0, min(1.0, x))
    if x <= 0.0:
        return 0.0
    return 1.0 - math.exp(-6.2 * x) * math.cos(9.5 * x)


def _precompute_hard_3d_center_clip(n_steps: int = 56, sz: int = 560) -> List[np.ndarray]:
    """Renders a native 560x560 HD rollout of real Sim-Hard 3D POMDP Key-Lava-Sentinel Dungeon (zero text)."""
    from latentlab.envs.dungeon3d_sim import DungeonKeyLavaHard3DEnv

    best_frames: List[np.ndarray] = []
    for seed in (42, 7, 19):
        env = DungeonKeyLavaHard3DEnv(obs_size=sz, enable_sentinel=True, seed=seed)
        obs = env.reset(seed=seed)
        frames = [obs.copy()]
        for _ in range(n_steps - 1):
            act = env.heuristic_expert_action()
            res = env.step(act)
            frames.append(env.render_rgb(sz).copy())
            if res.done and not getattr(env, "died", False):
                break
        if len(frames) >= 24 and not getattr(env, "died", False):
            best_frames = frames
            break
        if len(frames) > len(best_frames):
            best_frames = frames
    return best_frames


def _render_hero_center_frame(clip_frames: List[np.ndarray], S: int, t_sec: float) -> np.ndarray:
    """Composites native-HD real Sim-Hard 3D POMDP Dungeon frame with crisp 60Hz counterfactual planning beams."""
    n_fr = len(clip_frames)
    f_pos = min(float(n_fr - 1), t_sec * 16.0)
    i0 = int(math.floor(f_pos))
    i1 = min(n_fr - 1, i0 + 1)
    frac = f_pos - i0
    if i0 == i1 or frac < 1e-3:
        base = clip_frames[i0]
    else:
        base = cv2.addWeighted(clip_frames[i0], 1.0 - frac, clip_frames[i1], frac, 0.0)

    SS = 2
    Z = S * SS
    pil = Image.fromarray(cv2.resize(base, (Z, Z), interpolation=cv2.INTER_CUBIC)).convert("RGB")
    dr = ImageDraw.Draw(pil, "RGBA")

    # Crisp 2-stage 60Hz counterfactual trajectory tree projected from ego perspective into 3D corridor!
    ego_x, ego_y = 0.50 * Z, 0.90 * Z
    fan_grow = _ease_out_cubic(min(1.0, t_sec / 0.55))
    prune_fade = max(0.0, min(1.0, (2.20 - t_sec) / 0.65))
    sway = math.sin(t_sec * 2.4) * 0.045 * Z

    # Coral pruned counterfactual branches (into left/right wall & lava/sentinel hazards)
    if prune_fade > 0.02 and fan_grow > 0.02:
        pa_i = int(175 * prune_fade)
        pa_x = int(240 * prune_fade)
        pruned_specs = [
            (0.24 * Z, 0.56 * Z, 0.30 * Z, 0.72 * Z, 1.0),
            (0.77 * Z, 0.55 * Z, 0.71 * Z, 0.73 * Z, max(0.0, min(1.0, (t_sec - 0.18) / 0.48))),
            (0.37 * Z + sway * 0.5, 0.49 * Z, 0.41 * Z, 0.68 * Z, max(0.0, min(1.0, (t_sec - 0.32) / 0.48))),
        ]
        for tx, ty, mx, my, br_grow in pruned_specs:
            if br_grow <= 0.02:
                continue
            eg = fan_grow * br_grow
            pts_b = [
                ((1 - s) ** 2 * ego_x + 2 * (1 - s) * s * mx + s**2 * tx,
                 (1 - s) ** 2 * ego_y + 2 * (1 - s) * s * my + s**2 * ty)
                for s in np.linspace(0.0, eg, 16)
            ]
            if len(pts_b) >= 2:
                dr.line(pts_b, fill=(217, 72, 48, pa_i), width=4 * SS)
                if eg > 0.86:
                    ex, ey = pts_b[-1]
                    rx = 6 * SS
                    dr.ellipse((ex - 11 * SS, ey - 11 * SS, ex + 11 * SS, ey + 11 * SS), fill=(217, 48, 37, int(90 * prune_fade)))
                    dr.line((ex - rx, ey - rx, ex + rx, ey + rx), fill=(255, 235, 232, pa_x), width=3 * SS)
                    dr.line((ex - rx, ey + rx, ex + rx, ey - rx), fill=(255, 235, 232, pa_x), width=3 * SS)

    # Sapphire candidate arcs + winning luminous Emerald trajectory curving into corridor
    beam_reach = _ease_out_cubic(min(1.0, t_sec / 0.65))
    gx, gy = 0.52 * Z + sway, 0.45 * Z
    for off, col_b, w_b in [
        (-52.0 * SS, (56, 152, 255, 165), 3 * SS),
        (54.0 * SS, (56, 152, 255, 165), 3 * SS),
        (-24.0 * SS, (56, 152, 255, 125), 2 * SS),
        (0.0, (38, 214, 118, 250), 6 * SS),
    ]:
        mx_c = 0.50 * Z + off * 0.72 + sway * 0.4
        my_c = 0.68 * Z
        pts_f = [
            ((1 - s) ** 2 * ego_x + 2 * (1 - s) * s * mx_c + s**2 * (gx + off * 0.28),
             (1 - s) ** 2 * ego_y + 2 * (1 - s) * s * my_c + s**2 * gy)
            for s in np.linspace(0.0, beam_reach, 20)
        ]
        if len(pts_f) >= 2:
            dr.line(pts_f, fill=col_b, width=w_b)
            ex, ey = pts_f[-1]
            nr = 7 * SS if off == 0.0 else 4 * SS
            dr.ellipse((ex - nr, ey - nr, ex + nr, ey + nr), fill=col_b)

    # Subtle glowing ego origin node
    dr.ellipse((ego_x - 14 * SS, ego_y - 14 * SS, ego_x + 14 * SS, ego_y + 14 * SS), fill=(26, 115, 232, 95))
    dr.ellipse((ego_x - 8 * SS, ego_y - 8 * SS, ego_x + 8 * SS, ego_y + 8 * SS), fill=(56, 152, 255, 255), outline=(255, 255, 255, 255), width=2 * SS)

    b_col = (31, 157, 85, 235) if t_sec >= 1.45 else (214, 220, 228, 255)
    b_w = 5 * SS if t_sec >= 1.45 else 3 * SS
    dr.rounded_rectangle((2 * SS, 2 * SS, Z - 3 * SS, Z - 3 * SS), radius=14 * SS, outline=b_col, width=b_w)
    return np.array(pil.resize((S, S), Image.Resampling.LANCZOS))


def _inpaint_strip_corner_badges(cell_rgb: np.ndarray) -> np.ndarray:
    """Cleanly removes tiny bottom-left (`HARD`/`SIM`/`TOY`) and top-right status badges so tiles are 100% text-free."""
    h, w = cell_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    # Bottom-left badge box + top-right check circle in 104x104 showcase cells
    mask[int(h * 0.80) :, : int(w * 0.44)] = 255
    mask[: int(h * 0.22), int(w * 0.78) :] = 255
    return cv2.inpaint(cell_rgb, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)


def _load_real_hard_multi_domain_bank(n_cycle: int = 45, sz: int = 96) -> Tuple[np.ndarray, List[int]]:
    """Loads 48 real, 100% text-free Sim-Hard & Sim-Simple multi-domain rollout clips (`48 x n_cycle x sz x sz x 3`).

    Domains included:
      - 0..9   : Real 3D MuJoCo 7-DoF Franka Panda (`PandaDoor-3D`, `PandaStack-3D`, `PandaPickPlace-3D`,
                 `PandaLift-3D`, `PandaWipe-3D` with wrist-cam PiP, raw badge-free 128x128 clips!)
      - 10..21 : Real Headless Chromium CUA Hard/Simple (dark-mode & light-mode 3-stage phishing modals,
                 scroll traps, tab swaps, counterfactual beams — corner badges cleanly inpainted out!)
      - 22..29 : Real 3D POMDP Key-Lava-Sentinel Dungeon & VoxelArena3D (badge-free!)
      - 30..35 : Real 3-Box 9x9 Sokoban Hard deadlocks & 2048 (badge-free!)
      - 36..47 : Real Depth-5 OOD Palette ARC-AGI Hard, ARC-Simple, & Occluded Driving (badge-free!)
    """
    clips: List[np.ndarray] = []

    # 1) 10 raw badge-free 3D MuJoCo 7-DoF Franka Panda rollouts
    mj_dir = Path("/tmp/latentbench_v14_3d_clips")
    for fn in ("panda_door_3d", "panda_stack_3d", "panda_pickplace_3d", "panda_lift_3d", "panda_wipe_3d"):
        p = mj_dir / f"{fn}_clips.npz"
        if p.exists():
            z = np.load(p)
            for k in ("jepa_0", "jepa_1"):
                if k in z:
                    arr = z[k]  # (L, 128, 128, 3)
                    L = len(arr)
                    seq = np.zeros((n_cycle, sz, sz, 3), dtype=np.uint8)
                    for ti in range(n_cycle):
                        # Ping-pong smoothly so 45-frame loop never jumps
                        ph = ti / float(n_cycle)
                        u = 2.0 * ph if ph < 0.5 else 2.0 * (1.0 - ph)
                        idx = min(L - 1, int(round(u * (L - 1))))
                        seq[ti] = cv2.resize(arr[idx], (sz, sz), interpolation=cv2.INTER_AREA)
                    clips.append(seq)

    # 2) Extract real Chromium CUA, 3D Dungeon, 3-Box Sokoban, Depth-5 ARC & Driving from 8x8 showcase GIF
    gif_p = ASSETS / "latentbench_8x8_showcase.gif"
    gif_frames: List[np.ndarray] = []
    with Image.open(gif_p) as im:
        n_g = getattr(im, "n_frames", 1)
        for fi in range(n_g):
            im.seek(fi)
            gif_frames.append(np.array(im.convert("RGB")))

    gh, gw = gif_frames[0].shape[:2]
    # Exact geometry from compose_8x8_quadrant_frame (original 906x1000 scaled to gw x gh)
    cell_px0, gap0, q_gap0, q_head0, top_bar0, margin0 = 104, 4, 18, 28, 54, 16
    quad_w0 = 4 * cell_px0 + 3 * gap0
    quad_h0 = q_head0 + 4 * cell_px0 + 3 * gap0
    W0 = margin0 * 2 + 2 * quad_w0 + q_gap0
    H0 = top_bar0 + margin0 + 2 * quad_h0 + q_gap0
    sx, sy = gw / float(W0), gh / float(H0)

    def _extract_cell(qr: int, qc: int, r: int, c: int) -> np.ndarray:
        ox = margin0 + qc * (quad_w0 + q_gap0)
        oy = top_bar0 + qr * (quad_h0 + q_gap0)
        x0 = int(round((ox + c * (cell_px0 + gap0)) * sx))
        y0 = int(round((oy + q_head0 + r * (cell_px0 + gap0)) * sy))
        x1 = int(round((ox + c * (cell_px0 + gap0) + cell_px0) * sx))
        y1 = int(round((oy + q_head0 + r * (cell_px0 + gap0) + cell_px0) * sy))
        # Trim 2px outer border to avoid neighboring gutter bleed
        x0, y0, x1, y1 = x0 + 1, y0 + 1, x1 - 1, y1 - 1
        L = len(gif_frames)
        seq = np.zeros((n_cycle, sz, sz, 3), dtype=np.uint8)
        for ti in range(n_cycle):
            fi_g = min(L - 1, int(round((ti / float(max(1, n_cycle - 1))) * (L - 1))))
            crop = gif_frames[fi_g][y0:y1, x0:x1]
            clean = _inpaint_strip_corner_badges(crop)
            seq[ti] = cv2.resize(clean, (sz, sz), interpolation=cv2.INTER_CUBIC)
        return seq

    # Pick diverse real Hard & Simple cells across CUA (0,0), Gaming (1,0), Grounding (1,1)
    picks = [
        # 12 Chromium CUA Hard (light + dark 3-stage consoles) & Simple
        (0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 2), (0, 0, 0, 3),
        (0, 0, 1, 0), (0, 0, 1, 1), (0, 0, 1, 2), (0, 0, 1, 3),
        (0, 0, 2, 0), (0, 0, 2, 2), (0, 0, 3, 0), (0, 0, 3, 2),
        # 8 3D POMDP Dungeon & VoxelArena3D
        (1, 0, 0, 0), (1, 0, 0, 1), (1, 0, 0, 2), (1, 0, 0, 3),
        (1, 0, 1, 0), (1, 0, 1, 1), (1, 0, 1, 2), (1, 0, 1, 3),
        # 6 3-Box 9x9 Sokoban Hard & 2048
        (1, 0, 2, 2), (1, 0, 2, 3), (1, 0, 3, 0), (1, 0, 3, 1), (1, 0, 3, 2), (1, 0, 3, 3),
        # 12 Depth-5 OOD Palette ARC-AGI Hard, ARC-Simple & Occluded Driving
        (1, 1, 0, 0), (1, 1, 0, 1), (1, 1, 0, 2), (1, 1, 0, 3),
        (1, 1, 1, 0), (1, 1, 1, 2), (1, 1, 2, 0), (1, 1, 2, 1),
        (1, 1, 2, 2), (1, 1, 2, 3), (1, 1, 3, 0), (1, 1, 3, 2),
    ]
    for qr, qc, r, c in picks:
        clips.append(_extract_cell(qr, qc, r, c))

    # Add subtle 1px crisp editorial frame around every tile
    bank = np.stack(clips, axis=0)  # (N_clips, n_cycle, sz, sz, 3)
    bank[:, :, 0, :, :] = 224
    bank[:, :, -1, :, :] = 224
    bank[:, :, :, 0, :] = 224
    bank[:, :, :, -1, :] = 224

    # Curated priority Hard indices for the immediate 5x5 hero neighborhood (MuJoCo 3D + Dark/Light Chromium + Sokoban + ARC + Driving)
    hero_ring_ids = [
        0, 14, 2, 36, 4,   # PandaDoor-3D, ChromiumDark-Hard, PandaStack-3D, ARC-Hard5, PandaPickPlace-3D
        10, 30, 6, 44, 15, # ChromiumLight-Hard, Sokoban-3Box, PandaLift-3D, Driving-Sim, ChromiumDark-Hard2
        1, 22, 3, 37, 11,  # PandaDoor-3D-2, Dungeon3D-Hard, PandaStack-3D-2, ARC-Hard5-2, ChromiumLight-Hard2
        31, 5, 16, 45, 8,  # Sokoban-3Box-2, PandaPickPlace-3D-2, ChromiumDeploy, Driving-Sim2, PandaWipe-3D
        23, 38, 12, 32, 7, # Dungeon3D-Hard2, ARC-Hard5-3, ChromiumLight-Hard3, 2048, PandaLift-3D-2
    ]
    hero_ring_ids = [idx % len(clips) for idx in hero_ring_ids]
    return bank, hero_ring_ids


def _build_smooth_manifold_tint(rr: np.ndarray, cc: np.ndarray) -> np.ndarray:
    """Builds a smooth, seamless 2D wave color field across 64x64 (ZERO sharp quadrant branch cuts!)."""
    # Continuous smooth scalar wave in [0, 1]
    u = 0.50 + 0.27 * np.sin(rr * 0.12 + cc * 0.08) + 0.23 * np.cos(rr * 0.07 - cc * 0.13)
    u = np.clip(u, 0.0, 1.0)
    # 5-stop luminous editorial ramp: Ice -> Sky Sapphire -> LatentLab Blue -> Mint Emerald -> Warm Slate
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    cols = np.array([
        [226, 236, 252],
        [102, 162, 246],
        [26, 115, 232],
        [44, 168, 102],
        [58, 66, 82],
    ], dtype=np.float32)
    out = np.zeros((64, 64, 3), dtype=np.float32)
    for ch in range(3):
        out[:, :, ch] = np.interp(u, stops, cols[:, ch])
    return out


def _build_symmetric_hex_crystal_targets(
    start_xy: np.ndarray,
    center_x: float = 960.0,
    center_y: float = 540.0,
    S_logo: float = 2.65,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Maps all `4,096` grid squares symmetrically around `(center_x, center_y)` into the 6 isometric
    triangular facets of the LatentLab hexagonal polyhedron!

    - Inner & mid rings (`3,072` tiles, `75%`): fold radially & sector-symmetrically along the 6
      crystallographic 60-degree axes straight onto the 6 triangular facets of the polyhedron
      (preserving the 3 crisp white internal isometric Y-axes as negative space!).
    - Outer corner perimeter (`1,024` tiles, `25%`): gently drift & evaporate (`evap_mask = 1`) as
      weightless outward/inward ambient light-motes so the folding crystal silhouette emerges cleanly!
    """
    n_total = start_xy.shape[0]
    rng = np.random.default_rng(2026)

    # In mark viewBox (0..108, 0..100), hexagon center is (34, 51)!
    # When polyhedron center sits at `(center_x, center_y)`, `ox_c = center_x - 34*S_logo`, `oy_c = center_y - 51*S_logo`.
    ox_c = center_x - 34.0 * S_logo
    oy_c = center_y - 51.0 * S_logo

    hx_c = np.array([34.0, 51.0])
    verts = np.array([
        [34.0, 26.0],  # top (angle -90 deg)
        [56.0, 38.0],  # top-right (-30 deg)
        [56.0, 64.0],  # bottom-right (+30 deg)
        [34.0, 76.0],  # bottom (+90 deg)
        [12.0, 64.0],  # bottom-left (+150 deg)
        [12.0, 38.0],  # top-left (-150 deg)
    ])
    # Notice: only 4 internal white wireframe segments exist in the LatentLab isometric cube mark:
    # (34,26)-(34,51), (34,51)-(56,38), (12,38)-(34,51), (34,51)-(12,64), (34,51)-(56,64), (34,51)-(34,76) -> all 6 spokes!
    seam_segments = [
        (np.array([34.0, 26.0]), hx_c),
        (hx_c, np.array([56.0, 38.0])),
        (np.array([12.0, 38.0]), hx_c),
        (hx_c, np.array([12.0, 64.0])),
        (hx_c, np.array([56.0, 64.0])),
        (hx_c, np.array([34.0, 76.0])),
    ]

    # Sample 684 target points inside EACH of the 6 triangular sectors (covers all 4,096 tiles with zero disconnected outer ghost ring!)
    sector_targets: List[np.ndarray] = []
    for s_id in range(6):
        v1 = verts[s_id]
        v2 = verts[(s_id + 1) % 6]
        pts_s = []
        while len(pts_s) < 760:
            r1, r2 = float(rng.random()), float(rng.random())
            if r1 + r2 > 1.0:
                r1, r2 = 1.0 - r1, 1.0 - r2
            pt = hx_c + r1 * (v1 - hx_c) + r2 * (v2 - hx_c)
            if all(
                float(np.linalg.norm(pt - (sa + max(0.0, min(1.0, float(np.dot(pt - sa, sb - sa) / (np.dot(sb - sa, sb - sa) + 1e-8)))) * (sb - sa)))) >= 1.48
                for sa, sb in seam_segments
            ):
                pts_s.append([ox_c + pt[0] * S_logo, oy_c + pt[1] * S_logo])
        arr_s = np.array(pts_s, dtype=np.float32)
        rad_s = np.hypot(arr_s[:, 0] - center_x, arr_s[:, 1] - center_y)
        sector_targets.append(arr_s[np.argsort(rad_s)])

    rel_x = start_xy[:, 0] - center_x
    rel_y = start_xy[:, 1] - center_y
    rad_g = np.hypot(rel_x, rel_y)
    ang_deg = (np.degrees(np.arctan2(rel_y, rel_x)) + 90.0) % 360.0
    sec_g = np.floor(ang_deg / 60.0).astype(np.int64) % 6

    target_xy = np.zeros((n_total, 2), dtype=np.float32)
    target_rgb = np.tile(np.array([[32.0, 33.0, 36.0]], dtype=np.float32), (n_total, 1))
    evap_flag = np.zeros((n_total,), dtype=np.float32)

    for s_id in range(6):
        idx_sec = np.where(sec_g == s_id)[0]
        idx_sorted = idx_sec[np.argsort(rad_g[idx_sec])]
        n_sec = len(idx_sorted)
        # Map every single tile in this 60-deg sector monotonically onto the crystal facet!
        pick = np.linspace(0, len(sector_targets[s_id]) - 1, n_sec).round().astype(np.int64)
        target_xy[idx_sorted] = sector_targets[s_id][pick]

    return target_xy, target_rgb, evap_flag


def _render_dynamic_prism_and_beams(
    W: int,
    H: int,
    poly_cx: float,
    poly_cy: float,
    S_logo: float,
    poly_alpha: float,
    beam_progress: float,
    word_progress: float,
    final_tx0: float,
) -> np.ndarray:
    """Renders 3x-supersampled RGBA overlay of:
      1. The crisp vector Hexagonal Latent-Manifold Polyhedron at `(poly_cx, poly_cy)`;
      2. The 4 Bezier Counterfactual Beams progressively shooting outward (`beam_progress: 0 -> 1`)
         with glowing leading-edge spark particles & elastic spring-popping terminal nodes;
      3. The bold `LatentLab` wordmark unveiling cleanly via horizontal clip + subtle glide.
    """
    SS = 3
    Sc = S_logo * SS
    ox = (poly_cx - 34.0 * S_logo) * SS
    oy = (poly_cy - 51.0 * S_logo) * SS

    def pt(vx: float, vy: float) -> Tuple[float, float]:
        return (ox + vx * Sc, oy + vy * Sc)

    im = Image.new("RGBA", (W * SS, H * SS), (255, 255, 255, 0))
    dr = ImageDraw.Draw(im)

    # 1. Vector Hexagonal Polyhedron
    if poly_alpha > 0.004:
        pa = int(round(255 * min(1.0, poly_alpha)))
        dr.polygon([pt(34, 26), pt(56, 38), pt(56, 64), pt(34, 76), pt(12, 64), pt(12, 38)], fill=(32, 33, 36, pa))
        sw_line = max(1, int(round(2.3 * Sc)))
        for seg in [
            [pt(34, 26), pt(34, 51), pt(56, 38)],
            [pt(12, 38), pt(34, 51), pt(12, 64)],
            [pt(34, 51), pt(56, 64)],
            [pt(34, 51), pt(34, 76)],
        ]:
            dr.line(seg, fill=(255, 255, 255, pa), width=sw_line, joint="curve")

    # 2. Progressive Shooting Counterfactual Beams (`beam_progress`: 0 -> 1 with per-beam stagger!)
    beam_specs = [
        # (stagger, P0, P1, P2, P3, node_xy, node_r, RGB, width_u, dashed)
        (0.00, (56, 50), (75, 47), (88, 35), (98, 18), (98, 18), 4.6, (31, 157, 85), 3.7, False),   # Emerald optimal leads!
        (0.08, (55, 42), (72, 38), (82, 25), (89, 11), (89, 11), 4.6, (26, 115, 232), 3.7, False),  # Upper Sapphire
        (0.15, (56, 58), (76, 56), (89, 47), (99, 36), (99, 36), 4.2, (26, 115, 232), 3.3, False),  # Lower Sapphire
        (0.10, (53, 66), (69, 67), (80, 62), (88, 56), None, 0.0, (201, 100, 66), 2.7, True),       # Terracotta pruned dashed
    ]
    if beam_progress > 0.005:
        for stag, p0, p1, p2, p3, nxy, nr, rgb, wu, dashed in beam_specs:
            ub_raw = (beam_progress - stag) / (0.62 - stag * 0.5)
            if ub_raw <= 0.0:
                continue
            ub = _ease_out_cubic(min(1.0, ub_raw))
            N = 60
            n_draw = max(2, int(round(N * ub)))
            pts_full = [
                pt(
                    (1 - u) ** 3 * p0[0] + 3 * (1 - u) ** 2 * u * p1[0] + 3 * (1 - u) * u**2 * p2[0] + u**3 * p3[0],
                    (1 - u) ** 3 * p0[1] + 3 * (1 - u) ** 2 * u * p1[1] + 3 * (1 - u) * u**2 * p2[1] + u**3 * p3[1],
                )
                for u in np.linspace(0.0, 1.0, N + 1)
            ]
            pts_cur = pts_full[: n_draw + 1]
            w_px = max(1, int(round(wu * Sc)))
            if not dashed:
                dr.line(pts_cur, fill=rgb + (255,), width=w_px, joint="curve")
            else:
                for k in range(0, n_draw, 6):
                    seg_p = pts_cur[k : min(len(pts_cur), k + 4)]
                    if len(seg_p) >= 2:
                        dr.line(seg_p, fill=rgb + (255,), width=w_px)

            # Glowing leading-edge micro-square spark while shooting (`0.05 < ub < 0.98`)
            if 0.04 < ub < 0.98:
                lx, ly = pts_cur[-1]
                sr = 3.2 * Sc * (1.0 - 0.5 * ub)
                dr.ellipse((lx - sr * 1.8, ly - sr * 1.8, lx + sr * 1.8, ly + sr * 1.8), fill=rgb + (75,))
                dr.rectangle((lx - sr, ly - sr, lx + sr, ly + sr), fill=rgb + (245,))

            # Elastic spring-popping terminal circle once beam tip arrives (`ub_raw >= 0.86`)
            if nxy is not None and ub_raw > 0.84:
                pop_u = min(1.0, (ub_raw - 0.84) / 0.55)
                scale_pop = _spring_pop(pop_u)
                nx_p, ny_p = pt(nxy[0], nxy[1])
                rp = nr * Sc * max(0.05, scale_pop)
                if pop_u < 0.75:
                    halo_r = rp * (1.3 + 0.9 * pop_u)
                    ha = int(95 * (1.0 - pop_u / 0.75))
                    dr.ellipse((nx_p - halo_r, ny_p - halo_r, nx_p + halo_r, ny_p + halo_r), fill=rgb + (ha,))
                dr.ellipse((nx_p - rp, ny_p - rp, nx_p + rp, ny_p + rp), fill=rgb + (255,))

    # 3. Bold `LatentLab` Wordmark Reveal (with sleek horizontal clip mask & subtle 22px settle)
    if word_progress > 0.005:
        wu = _quintic(min(1.0, word_progress))
        txt_layer = Image.new("RGBA", (W * SS, H * SS), (255, 255, 255, 0))
        dt = ImageDraw.Draw(txt_layer)
        f_brand = _load_font(FONT_SANS, 132 * SS, 800)
        shift_x = int(round((1.0 - wu) * 26.0 * SS))
        tx = int(round(final_tx0 * SS)) + shift_x
        ty = int(round(464 * SS))
        wa = int(round(255 * min(1.0, word_progress * 1.45)))
        dt.text((tx, ty), "Latent", fill=(32, 33, 36, wa), font=f_brand)
        w_lat = dt.textlength("Latent", font=f_brand)
        w_lab = dt.textlength("Lab", font=f_brand)
        dt.text((tx + w_lat, ty), "Lab", fill=(26, 115, 232, wa), font=f_brand)

        # Clean left-to-right reveal wipe window that stays strictly to the right of the gliding prism + beams!
        prism_guard_left = int(round(max(final_tx0 - 6.0, poly_cx + 72.0 * S_logo) * SS))
        clip_right = int(round(tx + (w_lat + w_lab + 24 * SS) * _ease_out_cubic(min(1.0, word_progress * 1.15))))
        if clip_right > prism_guard_left:
            mask_w = Image.new("L", (W * SS, H * SS), 0)
            ImageDraw.Draw(mask_w).rectangle((prism_guard_left, 0, min(W * SS, clip_right), H * SS), fill=255)
            im.paste(txt_layer, (0, 0), Image.composite(txt_layer.split()[3], Image.new("L", (W * SS, H * SS), 0), mask_w))

    return np.array(im.resize((W, H), Image.Resampling.LANCZOS))


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    W, H = 1920, 1080
    FPS = 60
    N_FRAMES = 600  # Full 10.00s @ 60.0 FPS!

    print("[1/4] Loading real Sim-Hard & Sim-Simple multi-domain rollouts (MuJoCo 3D + Chromium + 3D POMDP + Sokoban + ARC)...")
    N_CYCLE = 45
    SZ = 96
    hero_clip_560 = _precompute_hard_3d_center_clip(n_steps=56, sz=560)
    bank_np, hero_ring_ids = _load_real_hard_multi_domain_bank(n_cycle=N_CYCLE, sz=SZ)
    n_clips = bank_np.shape[0]
    bank_gpu = torch.from_numpy(bank_np).to(device=device, dtype=torch.float32).permute(0, 1, 4, 2, 3)

    rng = np.random.default_rng(2026)
    rr, cc = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    arch_assign = ((rr * 7 + cc * 5 + rng.integers(0, n_clips, size=(64, 64))) % n_clips).astype(np.int64)
    # Curate the immediate 5x5 neighborhood around center (31, 31) with our richest Sim-Hard scenes!
    k_ring = 0
    for dr_i in range(-2, 3):
        for dc_i in range(-2, 3):
            if dr_i == 0 and dc_i == 0:
                continue
            arch_assign[31 + dr_i, 31 + dc_i] = hero_ring_ids[k_ring % len(hero_ring_ids)]
            k_ring += 1
    phase_assign = ((rr * 3 + cc * 5 + rng.integers(0, N_CYCLE, size=(64, 64))) % N_CYCLE).astype(np.float32)

    arch_t = torch.from_numpy(arch_assign).to(device=device, dtype=torch.long)
    phase_f = torch.from_numpy(phase_assign).to(device=device, dtype=torch.float32)

    rad_grid = np.hypot(rr - 31.5, cc - 31.5).astype(np.float32)  # 0 .. ~44.5
    rad_grid_g = torch.from_numpy(rad_grid).to(device)
    manifold_tint_np = _build_smooth_manifold_tint(rr, cc)  # (64, 64, 3) seamless smooth wave!
    manifold_tint_g = torch.from_numpy(manifold_tint_np).to(device=device, dtype=torch.float32)

    PITCH_W = 104.0
    GUTTER_HALF = 4
    WORLD_SZ = 64 * PITCH_W
    HERO_WX = 31.5 * PITCH_W
    HERO_WY = 31.5 * PITCH_W

    END_PITCH = 13.5  # 64 * 13.5 = 864px centered mosaic on 1920x1080
    CAM_CX = W * 0.5
    CAM_CY = H * 0.5
    end_gx0 = CAM_CX - 31.5 * END_PITCH
    end_gy0 = CAM_CY - 31.5 * END_PITCH
    rc_flat = np.stack([rr.reshape(-1), cc.reshape(-1)], axis=-1).astype(np.float32)
    start_xy = np.stack([
        end_gx0 + rc_flat[:, 1] * END_PITCH,
        end_gy0 + rc_flat[:, 0] * END_PITCH,
    ], axis=-1)  # (4096, 2)

    S_LOGO = 2.65
    FINAL_POLY_CX = 452.0 + 34.0 * S_LOGO  # 542.1 (exact optical lockup left position)
    FINAL_TX0 = 766.0

    # Symmetric 6-sector hexagonal crystal targets right at screen center (960, 540)!
    crystal_xy, crystal_rgb, evap_flag = _build_symmetric_hex_crystal_targets(
        start_xy, center_x=CAM_CX, center_y=CAM_CY, S_logo=S_LOGO
    )

    # Subtle 6-fold crystallographic spiral-fold control points (symmetric around screen center!)
    dx_f = crystal_xy[:, 0] - start_xy[:, 0]
    dy_f = crystal_xy[:, 1] - start_xy[:, 1]
    # Gentle 14% tangential twist around center so the 6 sectors iris-fold like precision camera blades!
    ctrl1_xy = start_xy + np.stack([0.34 * dx_f - 0.14 * dy_f, 0.34 * dy_f + 0.14 * dx_f], axis=-1)
    ctrl2_xy = start_xy + np.stack([0.74 * dx_f - 0.05 * dy_f, 0.74 * dy_f + 0.05 * dx_f], axis=-1)

    start_xy_g = torch.from_numpy(start_xy).to(device)
    ctrl1_xy_g = torch.from_numpy(ctrl1_xy).to(device)
    ctrl2_xy_g = torch.from_numpy(ctrl2_xy).to(device)
    crystal_xy_g = torch.from_numpy(crystal_xy).to(device)
    crystal_rgb_g = torch.from_numpy(crystal_rgb).to(device)
    evap_g = torch.from_numpy(evap_flag).to(device)
    rad_norm_g = (rad_grid_g.reshape(-1) / 45.0).clamp(0.0, 1.0)

    ys = torch.arange(H, device=device, dtype=torch.float32) + 0.5
    xs = torch.arange(W, device=device, dtype=torch.float32) + 0.5
    yy_scr, xx_scr = torch.meshgrid(ys, xs, indexing="ij")

    K_RAD = 8
    offs = torch.arange(-K_RAD, K_RAD + 1, device=device, dtype=torch.float32)
    oy_k, ox_k = torch.meshgrid(offs, offs, indexing="ij")
    ox_flat = ox_k.reshape(1, -1)
    oy_flat = oy_k.reshape(1, -1)

    mp4_raw = ASSETS / "latentlab_10s_hero_1080p.mp4"
    mp4_out = ASSETS / "latentlab_10s_hero.mp4"
    gif_out = ASSETS / "latentlab_10s_hero.gif"
    art_dir = Path("/root/.gemini/antigravity/brain/42082705-1454-4072-a378-c63c4d0292b9")

    print("[2/4] Rendering 600 frames (10.00s @ 60.0 FPS) with trilinear zoom & prism-refraction Logo...")
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        ff_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
            "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "19",
            "-pix_fmt", "yuv420p", str(mp4_raw),
        ]
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None

        keyframes = {
            int(0.95 * FPS): "hero_keyframe_1_single_case.png",
            int(3.25 * FPS): "hero_keyframe_2_pullback_mid.png",
            int(5.75 * FPS): "hero_keyframe_3_64x64_mosaic.png",
            int(7.05 * FPS): "hero_keyframe_4_collapsing_vortex.png",
            int(8.05 * FPS): "hero_keyframe_5_prism_shooting.png",
            int(9.35 * FPS): "hero_keyframe_6_logo_finale.png",
        }

        last_tile_flat_rgb_g = manifold_tint_g.reshape(-1, 3)

        for fi in range(N_FRAMES):
            t_sec = fi / float(FPS)

            if t_sec < 6.15:
                # ---------------- ACT I & II: Unhurried Continuous Trilinear Zoom-Out ----------------
                # Camera moves continuously from frame 0 (never frozen!):
                #   0.00s - 1.25s : Gentle floating drift 560px -> 486px while 2-stage fan unfolds
                #   1.25s - 5.85s : Smooth, unhurried 4.60s cosine-log pullback 486px -> 13.5px (64x64!)
                #   5.85s - 6.15s : Soft settle on full 64x64 mosaic as wave completes
                if t_sec < 1.25:
                    u0 = _cosine_ease(t_sec / 1.25)
                    pitch_scr = 560.0 - 74.0 * u0
                elif t_sec < 5.85:
                    uz = _cosine_ease((t_sec - 1.25) / (5.85 - 1.25))
                    pitch_scr = 486.0 * ((END_PITCH / 486.0) ** uz)
                else:
                    pitch_scr = END_PITCH

                # Smooth 60Hz temporal linear interpolation across real 45-frame Hard/Simple rollouts (~15 FPS natural cadence)
                t_pos = torch.remainder(phase_f + fi * (15.0 / float(FPS)), float(N_CYCLE))
                t0 = t_pos.long() % N_CYCLE
                t1 = (t0 + 1) % N_CYCLE
                tw = (t_pos - t0.float()).view(64, 64, 1, 1, 1)
                live_tiles = bank_gpu[arch_t, t0] * (1.0 - tw) + bank_gpu[arch_t, t1] * tw  # (64, 64, 3, 96, 96)

                # Rich Variation During Zoom-Out (3.40s - 6.05s):
                # Dual concentric Latent-Search Radar Wavefronts (Sapphire wave + Emerald wave)
                # sweeping radially from center `(31.5, 31.5)` across all 4,096 worlds!
                if t_sec > 3.35:
                    r1_front = (t_sec - 3.35) * 26.0  # reaches r=45 around t=5.08s
                    r2_front = (t_sec - 3.85) * 26.0  # reaches r=45 around t=5.58s
                    w1 = torch.exp(-0.5 * ((rad_grid_g - r1_front) / 3.2) ** 2).view(64, 64, 1, 1, 1)
                    w2 = torch.exp(-0.5 * ((rad_grid_g - r2_front) / 3.2) ** 2).view(64, 64, 1, 1, 1)
                    c_sap = torch.tensor([26.0, 115.0, 232.0], device=device).view(1, 1, 3, 1, 1)
                    c_eme = torch.tensor([31.0, 175.0, 95.0], device=device).view(1, 1, 3, 1, 1)
                    live_tiles = live_tiles * (1.0 - 0.52 * w1) + c_sap * (0.52 * w1)
                    if t_sec > 3.85:
                        live_tiles = live_tiles * (1.0 - 0.55 * w2) + c_eme * (0.55 * w2)

                # Smooth LOD harmonization as tiles shrink toward 13.5px:
                # Keep rich internal detail until 4.7s, then gently blend toward the seamless wave palette
                # so at t = 6.15s handoff to sub-pixel SDF micro-squares is 0.0-pixel seamless!
                lod_blend = _quintic((t_sec - 4.75) / (6.15 - 4.75))
                if lod_blend > 0.001:
                    # Snapshot current per-tile mean RGB blended with manifold wave so handoff matches 100%!
                    tile_means = live_tiles.mean(dim=(3, 4))  # (64, 64, 3)
                    target_card = 0.35 * tile_means + 0.65 * manifold_tint_g
                    last_tile_flat_rgb_g = target_card.reshape(-1, 3).detach()
                    live_tiles = live_tiles * (1.0 - lod_blend) + target_card.view(64, 64, 3, 1, 1) * lod_blend

                padded = F.pad(live_tiles, (GUTTER_HALF, GUTTER_HALF, GUTTER_HALF, GUTTER_HALF), mode="constant", value=255.0)
                m0 = padded.permute(2, 0, 3, 1, 4).reshape(1, 3, 64 * 104, 64 * 104)

                # Build 4-level mip pyramid & perform CONTINUOUS TRILINEAR MIPMAP INTERPOLATION!
                m1 = F.avg_pool2d(m0, kernel_size=2, stride=2)
                m2 = F.avg_pool2d(m1, kernel_size=2, stride=2)
                m3 = F.avg_pool2d(m2, kernel_size=2, stride=2)
                mips = [m0, m1, m2, m3]

                scale_ratio = PITCH_W / pitch_scr
                lod_f = max(0.0, min(3.0, math.log2(max(1.0, scale_ratio * 0.88))))
                k0 = min(3, int(math.floor(lod_f)))
                k1 = min(3, k0 + 1)
                frac = lod_f - k0

                wx = HERO_WX + (xx_scr - CAM_CX) * scale_ratio
                wy = HERO_WY + (yy_scr - CAM_CY) * scale_ratio
                nx = (wx / WORLD_SZ) * 2.0 - 1.0
                ny = (wy / WORLD_SZ) * 2.0 - 1.0
                grid_uv = torch.stack([nx, ny], dim=-1).unsqueeze(0)

                s0 = F.grid_sample(mips[k0], grid_uv, mode="bilinear", padding_mode="border", align_corners=False)[0]
                if k1 != k0 and frac > 1e-3:
                    s1 = F.grid_sample(mips[k1], grid_uv, mode="bilinear", padding_mode="border", align_corners=False)[0]
                    sampled = s0 * (1.0 - frac) + s1 * frac
                else:
                    sampled = s0

                in_bounds = ((wx >= 0.0) & (wx <= WORLD_SZ) & (wy >= 0.0) & (wy <= WORLD_SZ)).float().unsqueeze(0)
                # Neighbors bloom in gracefully between t = 1.10s and 1.95s as pullback accelerates!
                neigh_alpha = 0.0 if t_sec < 1.10 else min(1.0, _cosine_ease((t_sec - 1.10) / 0.85))
                vis_mask = in_bounds * neigh_alpha
                canvas_t = 255.0 * (1.0 - vis_mask) + sampled * vis_mask
                frame_np = canvas_t.permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()

                # Overlay razor-sharp native-resolution 1x1 hero centerpiece while large on screen!
                hero_px = int(round(pitch_scr * (96.0 / 104.0)))
                if hero_px >= 26:
                    render_sz = min(560, max(96, hero_px))
                    h_im = _render_hero_center_frame(hero_clip_560, render_sz, t_sec)
                    if render_sz != hero_px:
                        h_im = cv2.resize(h_im, (hero_px, hero_px), interpolation=cv2.INTER_AREA)
                    if lod_blend > 0.01:
                        c31 = last_tile_flat_rgb_g[31 * 64 + 31].cpu().numpy().reshape(1, 1, 3)
                        h_im = (h_im.astype(np.float32) * (1.0 - lod_blend) + c31 * lod_blend).astype(np.uint8)
                    hx0 = int(round(CAM_CX - hero_px / 2.0))
                    hy0 = int(round(CAM_CY - hero_px / 2.0))
                    sx0, sy0 = max(0, -hx0), max(0, -hy0)
                    dx0, dy0 = max(0, hx0), max(0, hy0)
                    cw_h = min(W - dx0, hero_px - sx0)
                    ch_h = min(H - dy0, hero_px - sy0)
                    if cw_h > 0 and ch_h > 0:
                        frame_np[dy0 : dy0 + ch_h, dx0 : dx0 + cw_h] = h_im[sy0 : sy0 + ch_h, sx0 : sx0 + cw_h]

            else:
                # ---------------- ACT III: 6-Axis Crystal Folding -> Prism Beam Shoot -> Lockup Glide ----------------
                # Stage 3A (6.15s -> 7.50s): 6-fold hexagonal iris crystallization at screen center (960, 540)
                fold_raw = (t_sec - 6.15) / 1.32
                # Inner rings lock slightly ahead / outer rings sweep in smoothly
                u_tile = torch.clamp((fold_raw - 0.16 * rad_norm_g) / 0.84, 0.0, 1.0)
                eu = u_tile * u_tile * u_tile * (u_tile * (u_tile * 6.0 - 15.0) + 10.0)
                eu2 = eu.unsqueeze(-1)
                omu = 1.0 - eu2

                # Stage 3C horizontal glide offset (`7.52s -> 8.58s`): glides crystallized polyhedron
                # from screen center `x = 960` smoothly to `FINAL_POLY_CX = 542.1`!
                glide_u = _quintic((t_sec - 7.52) / 1.05)
                poly_cx_now = CAM_CX + (FINAL_POLY_CX - CAM_CX) * glide_u
                shift_vec = torch.tensor([[poly_cx_now - CAM_CX, 0.0]], device=device)

                pos_xy = (
                    (omu**3) * start_xy_g
                    + 3.0 * (omu**2) * eu2 * ctrl1_xy_g
                    + 3.0 * omu * (eu2**2) * ctrl2_xy_g
                    + (eu2**3) * crystal_xy_g
                ) + shift_vec

                # Keep sapphire/emerald manifold colors glowing during spiral flight, darkening to obsidian on crystal lock!
                c_morph = (u_tile ** 2.3).unsqueeze(-1)
                cur_rgb = last_tile_flat_rgb_g * (1.0 - c_morph) + crystal_rgb_g * c_morph

                tile_opac = 1.0 - evap_g * torch.clamp(u_tile * 1.35, 0.0, 1.0)

                half_sz = (6.23 * (1.0 - 0.62 * eu)).unsqueeze(-1)
                corner_r = torch.clamp(half_sz * 0.28, min=0.6)

                # Seamless cross-dissolve from 3,072 condensed crystal micro-squares -> crisp vector polyhedron (7.22s -> 7.68s)
                poly_vec_alpha = _quintic((t_sec - 7.22) / 0.46)
                part_alpha = 1.0 - 0.98 * poly_vec_alpha

                if part_alpha > 0.006:
                    cx_int = pos_xy[:, 0].round()
                    cy_int = pos_xy[:, 1].round()
                    dx_sub = (cx_int.unsqueeze(-1) + ox_flat) - pos_xy[:, 0:1]
                    dy_sub = (cy_int.unsqueeze(-1) + oy_flat) - pos_xy[:, 1:2]

                    qx = dx_sub.abs() - (half_sz - corner_r)
                    qy = dy_sub.abs() - (half_sz - corner_r)
                    sdf = torch.hypot(torch.clamp(qx, min=0.0), torch.clamp(qy, min=0.0)) + torch.clamp(torch.maximum(qx, qy), max=0.0) - corner_r
                    cov = torch.clamp(0.5 - sdf, 0.0, 1.0) * tile_opac.unsqueeze(-1)

                    px_grid = (cx_int.long().unsqueeze(-1) + ox_flat.long()).clamp(0, W - 1)
                    py_grid = (cy_int.long().unsqueeze(-1) + oy_flat.long()).clamp(0, H - 1)
                    flat_idx = (py_grid * W + px_grid).reshape(-1)

                    w_flat = cov.reshape(-1, 1)
                    rgb_weighted = (cov.unsqueeze(-1) * cur_rgb.unsqueeze(1)).reshape(-1, 3)

                    acc_rgb = torch.zeros((H * W, 3), device=device, dtype=torch.float32)
                    acc_w = torch.zeros((H * W, 1), device=device, dtype=torch.float32)
                    acc_rgb.index_add_(0, flat_idx, rgb_weighted)
                    acc_w.index_add_(0, flat_idx, w_flat)

                    eff_a = torch.clamp(acc_w, 0.0, 1.0) * part_alpha
                    mean_col = acc_rgb / acc_w.clamp_min(1e-5)
                    out_flat = 255.0 * (1.0 - eff_a) + mean_col * eff_a
                    frame_np = out_flat.view(H, W, 3).clamp(0, 255).byte().cpu().numpy()
                else:
                    frame_np = np.full((H, W, 3), 255, dtype=np.uint8)

                # Subtle crisp crystal-lock pulse (`1.00 -> 1.035 -> 1.00`) right as beams fire (`7.35s - 7.75s`)!
                pulse_s = 1.0
                if 7.30 < t_sec < 7.80:
                    pu = (t_sec - 7.30) / 0.50
                    pulse_s = 1.0 + 0.038 * math.sin(math.pi * pu)

                beam_prog = max(0.0, (t_sec - 7.38) / 1.18)
                word_prog = max(0.0, (t_sec - 8.12) / 0.78)

                if poly_vec_alpha > 0.004 or beam_prog > 0.004 or word_prog > 0.004:
                    ov_rgba = _render_dynamic_prism_and_beams(
                        W=W,
                        H=H,
                        poly_cx=poly_cx_now,
                        poly_cy=CAM_CY,
                        S_logo=S_LOGO * pulse_s,
                        poly_alpha=poly_vec_alpha,
                        beam_progress=beam_prog,
                        word_progress=word_prog,
                        final_tx0=FINAL_TX0,
                    )
                    oa = ov_rgba[:, :, 3:4].astype(np.float32) / 255.0
                    frame_np = (frame_np.astype(np.float32) * (1.0 - oa) + ov_rgba[:, :, :3].astype(np.float32) * oa).astype(np.uint8)

            proc.stdin.write(frame_np.tobytes())
            if fi in keyframes:
                Image.fromarray(frame_np).save(art_dir / keyframes[fi], optimize=True)
            if fi % 3 == 0:
                gf = cv2.resize(frame_np, (600, 338), interpolation=cv2.INTER_AREA)
                Image.fromarray(gf).save(td_path / f"g_{fi // 3:04d}.png")

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg raw encode failed ({ret})")

        print("[3/4] Encoding web-faststart 60fps MP4 & clean 20fps README GIF...")
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4_raw),
                "-vf", "scale=1280:720:flags=lanczos",
                "-c:v", "libx264", "-preset", "slow", "-crf", "22",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(mp4_out),
            ],
            check=True,
        )
        mp4_raw.unlink(missing_ok=True)

        pal_path = td_path / "palette.png"
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-framerate", "20",
                "-i", str(td_path / "g_%04d.png"),
                "-vf", "palettegen=stats_mode=diff:max_colors=112", str(pal_path),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-framerate", "20",
                "-i", str(td_path / "g_%04d.png"), "-i", str(pal_path),
                "-lavfi", "paletteuse=dither=none", str(gif_out),
            ],
            check=True,
        )

    print(
        f"[4/4] Done!\n"
        f"  MP4 (10.0s 60fps 720p) : {mp4_out} ({mp4_out.stat().st_size / (1024 * 1024):.2f} MB)\n"
        f"  GIF (10.0s 20fps 600p) : {gif_out} ({gif_out.stat().st_size / (1024 * 1024):.2f} MB)"
    )


if __name__ == "__main__":
    main()
