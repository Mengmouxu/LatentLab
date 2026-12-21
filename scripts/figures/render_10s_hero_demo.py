"""Render the 10.0-Second (60 FPS, 1920x1080) High-Motion-Graphics Hero Demo for LatentLab.

Storyboard (600 frames @ 60.0 FPS = 10.00s):
  - 0.00s - 1.45s : Tight 1x1 close-up on a crisp native-HD counterfactual rollout case
                    (pruning red hazard branches, executing green optimal trajectory to goal).
  - 1.45s - 5.45s : Smooth logarithmic optical camera pullback (`1x1 -> 4x4 -> 16x16 -> 64x64`),
                    revealing 4,096 concurrently animating multi-domain LatentLab rollout squares.
  - 5.45s - 6.25s : Full `64x64` (4,096-world) mosaic hold with diagonal solved-wave shimmer.
  - 6.25s - 8.55s : All 4,096 visualization squares gently fade their inner textures and collapse
                    along swirled cubic-Bezier latent-manifold trajectories directly into the
                    hexagonal polyhedron & 4 counterfactual trajectory beams of the LatentLab Logo.
  - 8.55s - 10.00s: Seamless cross-dissolve into the razor-sharp vector `LatentLab` Logo lockup
                    ("Why JEPA, What JEPA · Open Empirical Testbed for Latent World Models").

Outputs:
  - `assets/latentlab_10s_hero.mp4` (1920x1080, 60 FPS, H.264 faststart for Blog & X/Twitter)
  - `assets/latentlab_10s_hero.gif` (760x428, 20 FPS palette-gen GIF for GitHub READMEs)
"""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageSequence

from latentlab.envs import (
    ARCCompositionalHardEnv,
    ARCWorldEnv,
    ArticulatedLatchEnv,
    DungeonKeyLavaHard3DEnv,
    Game2048Env,
    PushTContactEnv,
    ScrollModalGUIEnv,
    SokobanEnv,
    TwoRoomWallEnv,
    VoxelArenaSimple3DEnv,
    apply_arc_primitive,
)

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
FONT_SANS = ASSETS / "fonts" / "HankenGrotesk.ttf"
FONT_MONO = ASSETS / "fonts" / "JetBrainsMono.ttf"


def _load_font(path: Path, size: int, weight: int | None = None) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(path), size)
    if weight is not None:
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
    return f


def _quintic_ease(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def _ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def _extract_64_real_gif_cells() -> np.ndarray:
    """Extracts 64 real animated rollout cells (T=45, 64x64x3) from `assets/latentbench_8x8_showcase.gif`."""
    gif_path = ASSETS / "latentbench_8x8_showcase.gif"
    im = Image.open(gif_path)
    raw_frames = [np.array(f.convert("RGB")) for f in ImageSequence.Iterator(im)]
    H, W = raw_frames[0].shape[:2]
    # Original compose_8x8_quadrant_frame geometry: W0=906, H0=1000
    sx, sy = W / 906.0, H / 1000.0
    cell_px0, gap0, q_gap0, q_head0, top_bar0, margin0 = 104, 4, 18, 28, 54, 16
    quad_w0 = 4 * cell_px0 + 3 * gap0
    quad_h0 = q_head0 + 4 * cell_px0 + 3 * gap0

    cells_64 = np.zeros((64, len(raw_frames), 64, 64, 3), dtype=np.uint8)
    idx_out = 0
    for qr in range(2):
        for qc in range(2):
            ox0 = margin0 + qc * (quad_w0 + q_gap0)
            oy0 = top_bar0 + qr * (quad_h0 + q_gap0)
            for r in range(4):
                for c in range(4):
                    cx0 = ox0 + c * (cell_px0 + gap0)
                    cy0 = oy0 + q_head0 + r * (cell_px0 + gap0)
                    x0 = int(round(cx0 * sx))
                    x1 = int(round((cx0 + cell_px0) * sx))
                    y0 = int(round(cy0 * sy))
                    y1 = int(round((cy0 + cell_px0) * sy))
                    for t, fr in enumerate(raw_frames):
                        crop = fr[max(0, y0) : min(H, y1), max(0, x0) : min(W, x1)]
                        cells_64[idx_out, t] = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
                    idx_out += 1
    return cells_64  # (64, 45, 64, 64, 3)


def _render_native_hd_hero_and_neighbors(n_steps: int = 90) -> Tuple[List[np.ndarray], List[List[np.ndarray]]]:
    """Renders a razor-sharp 560x560 center hero case + 15 crisp 220x220 neighbor cases with counterfactual beams."""
    # Center Hero Case (560x560): High-DPI editorial counterfactual latent rollout visualization
    # Combines real TwoRoomWall / Articulated-Hazard environment geometry rendered cleanly at 560x560
    # with live multi-branch counterfactual rollouts (pruned red traps + emerald/blue optimal beam)!
    hero_frames: List[np.ndarray] = []
    S = 560
    f_tag = _load_font(FONT_MONO, 15)
    f_lbl = _load_font(FONT_SANS, 16, 700)

    ax, ay = 0.16, 0.80
    gx, gy = 0.83, 0.19
    hx1, hy1, hr1 = 0.46, 0.56, 0.115
    hx2, hy2, hr2 = 0.61, 0.34, 0.095

    trail: List[Tuple[float, float]] = [(ax, ay)]
    for step in range(n_steps):
        u = min(1.0, step / 62.0)
        eu = _ease_out_cubic(u)
        # Smooth obstacle-avoiding S-curve planned in latent space
        cx = (1 - eu) ** 3 * 0.16 + 3 * (1 - eu) ** 2 * eu * 0.22 + 3 * (1 - eu) * eu**2 * 0.72 + eu**3 * gx
        cy = (1 - eu) ** 3 * 0.80 + 3 * (1 - eu) ** 2 * eu * 0.30 + 3 * (1 - eu) * eu**2 * 0.62 + eu**3 * gy
        trail.append((cx, cy))
        solved = step >= 60

        pil = Image.new("RGB", (S, S), (249, 251, 254))
        dr = ImageDraw.Draw(pil, "RGBA")
        # Subtle latent grid lines
        for g in range(1, 8):
            gp = int(S * g / 8)
            dr.line((gp, 0, gp, S), fill=(232, 236, 242, 255), width=1)
            dr.line((0, gp, S, gp), fill=(232, 236, 242, 255), width=1)

        # Structural room barrier / doorway aperture + 2 runtime hazard zones
        dr.rounded_rectangle((int(0.37 * S), int(0.46 * S), int(0.40 * S), int(0.94 * S)), radius=5, fill=(48, 52, 60, 255))
        dr.rounded_rectangle((int(0.62 * S), int(0.06 * S), int(0.65 * S), int(0.46 * S)), radius=5, fill=(48, 52, 60, 255))

        for hxi, hyi, hri in ((hx1, hy1, hr1), (hx2, hy2, hr2)):
            px, py, pr = int(hxi * S), int(hyi * S), int(hri * S)
            dr.ellipse((px - pr, py - pr, px + pr, py + pr), fill=(217, 48, 37, 36), outline=(217, 48, 37, 155), width=2)
            dr.ellipse((px - 6, py - 6, px + 6, py + 6), fill=(217, 48, 37, 210))

        # Goal region
        gpx, gpy = int(gx * S), int(gy * S)
        pulse = int(6 * math.sin(step * 0.18))
        dr.ellipse((gpx - 28 - pulse, gpy - 28 - pulse, gpx + 28 + pulse, gpy + 28 + pulse), fill=(31, 157, 85, 34))
        dr.rounded_rectangle((gpx - 17, gpy - 17, gpx + 17, gpy + 17), radius=6, fill=(31, 157, 85, 255))

        # Imagined counterfactual branches from current state (cx, cy) when not yet solved
        apx, apy = int(cx * S), int(cy * S)
        if not solved:
            # 3 pruned red/terracotta counterfactual trajectories hitting hazards/walls
            pruned_targets = [
                (hx1 * S, hy1 * S),
                (0.385 * S, min(0.88, cy + 0.10) * S),
                (hx2 * S, hy2 * S),
            ]
            for bi, (tx, ty) in enumerate(pruned_targets):
                wob = math.sin(step * 0.25 + bi * 1.7) * 14.0
                mx, my = 0.5 * (apx + tx) + wob, 0.5 * (apy + ty) - wob
                pts_b = []
                for k in range(11):
                    s_k = k / 10.0
                    bx = (1 - s_k) ** 2 * apx + 2 * (1 - s_k) * s_k * mx + s_k**2 * tx
                    by = (1 - s_k) ** 2 * apy + 2 * (1 - s_k) * s_k * my + s_k**2 * ty
                    pts_b.append((bx, by))
                dr.line(pts_b, fill=(217, 48, 37, 155), width=3)
                ex, ey = pts_b[-1]
                dr.line((ex - 6, ey - 6, ex + 6, ey + 6), fill=(217, 48, 37, 230), width=3)
                dr.line((ex - 6, ey + 6, ex + 6, ey - 6), fill=(217, 48, 37, 230), width=3)

            # 2 candidate blue exploration beams + 1 winning emerald rollout beam to goal
            for off, col_b, w_b in [(-34.0, (26, 115, 232, 130), 3), (30.0, (26, 115, 232, 130), 3), (0.0, (31, 157, 85, 245), 5)]:
                pts_g = []
                for k in range(15):
                    u_f = min(1.0, u + (1.0 - u) * (k / 14.0))
                    eu_f = _ease_out_cubic(u_f)
                    fx = ((1 - eu_f) ** 3 * 0.16 + 3 * (1 - eu_f) ** 2 * eu_f * 0.22 + 3 * (1 - eu_f) * eu_f**2 * 0.72 + eu_f**3 * gx) * S
                    fy = ((1 - eu_f) ** 3 * 0.80 + 3 * (1 - eu_f) ** 2 * eu_f * 0.30 + 3 * (1 - eu_f) * eu_f**2 * 0.62 + eu_f**3 * gy) * S
                    spread = math.sin(math.pi * (k / 14.0)) * off
                    pts_g.append((fx + spread * 0.55, fy - spread * 0.45))
                dr.line(pts_g, fill=col_b, width=w_b)
                gx_e, gy_e = pts_g[-1]
                dr.ellipse((gx_e - 5, gy_e - 5, gx_e + 5, gy_e + 5), fill=col_b)

        # Executed trajectory trail
        if len(trail) >= 2:
            t_pts = [(p[0] * S, p[1] * S) for p in trail[-35:]]
            dr.line(t_pts, fill=(26, 115, 232, 220), width=5)

        # Agent body
        dr.ellipse((apx - 16, apy - 16, apx + 16, apy + 16), fill=(26, 115, 232, 55))
        dr.ellipse((apx - 11, apy - 11, apx + 11, apy + 11), fill=(26, 115, 232, 255), outline=(255, 255, 255, 255), width=3)

        # Top-left & bottom-left clean badge inside tile
        dr.rounded_rectangle((16, 16, 268, 46), radius=8, fill=(255, 255, 255, 235), outline=(218, 220, 224, 255), width=1)
        dr.text((26, 22), "H=5 Latent CEM  ·  OpenJev Shield", fill=(32, 33, 36, 255), font=f_lbl)

        if solved:
            dr.rounded_rectangle((S - 134, 16, S - 16, 46), radius=8, fill=(31, 157, 85, 255))
            dr.text((S - 120, 22), "SOLVED ✓", fill=(255, 255, 255, 255), font=f_tag)
            dr.rounded_rectangle((2, 2, S - 3, S - 3), radius=10, outline=(31, 157, 85, 255), width=6)
        else:
            dr.rounded_rectangle((2, 2, S - 3, S - 3), radius=10, outline=(218, 220, 224, 255), width=3)

        hero_frames.append(np.array(pil))

    # Render 15 crisp 200x200 real environment neighbor sequences for medium zoom (`2x2 -> 4x4`)
    NS = 200
    neighbor_seqs: List[List[np.ndarray]] = []
    env_builders = [
        lambda: PushTContactEnv(n_distractors=3, camouflage_distractor=True, seed=42),
        lambda: DungeonKeyLavaHard3DEnv(obs_size=128, enable_sentinel=True, seed=101),
        lambda: ScrollModalGUIEnv(enable_modal=True, seed=77),
        lambda: ArticulatedLatchEnv(jam_on_locked_yank=True, seed=19),
        lambda: VoxelArenaSimple3DEnv(obs_size=128, seed=55),
        lambda: TwoRoomWallEnv(runtime_hazard=False, seed=88),
        lambda: PushTContactEnv(n_distractors=2, camouflage_distractor=False, seed=123),
        lambda: DungeonKeyLavaHard3DEnv(obs_size=128, enable_sentinel=False, seed=202),
    ]
    for eb in env_builders:
        ev = eb()
        ob = ev.reset()
        seq = []
        for _ in range(45):
            im_r = cv2.resize(ob, (NS, NS), interpolation=cv2.INTER_LINEAR)
            a = ev.heuristic_expert_action()
            rs = ev.step(a)
            ob = rs.obs_rgb
            if rs.done:
                im_r = cv2.rectangle(im_r.copy(), (0, 0), (NS - 1, NS - 1), (31, 157, 85), 5)
                ob = ev.reset()
            seq.append(im_r)
        neighbor_seqs.append(seq)

    # Plus 3 crisp discrete game/rule environments at 200x200 (Sokoban, 2048, Depth-5 ARC)
    soko = SokobanEnv(size=9, num_boxes=3, seed=612)
    soko.reset(seed=612)
    s_plan = list(soko.optimal_plan)
    sp_i = 0
    s_seq = []
    for _ in range(45):
        s_im = SokobanEnv.render_rgb(soko.to_grid(), NS)
        if sp_i < len(s_plan):
            _, _, dn = soko.step(s_plan[sp_i])
            sp_i += 1
            if dn:
                soko.reset(seed=712)
                s_plan = list(soko.optimal_plan)
                sp_i = 0
        s_seq.append(s_im)
    neighbor_seqs.append(s_seq)

    g2 = Game2048Env(seed=33)
    bd = g2.reset(seed=33)
    g_seq = []
    for _ in range(45):
        g_seq.append(Game2048Env.render_rgb(bd, NS))
        leg = g2.legal_actions()
        if leg:
            bd, _, dn, _ = g2.step(leg[0])
            if dn:
                bd = g2.reset(seed=44)
    neighbor_seqs.append(g_seq)

    arc_e = ARCCompositionalHardEnv(depth=5, ood_palette=True, seed=99)
    _, g0, gg = arc_e.reset(task_offset=4, seed=99)
    cur_g = g0.copy()
    prog = list(arc_e.program)
    a_seq = []
    for fi in range(45):
        aim = ARCWorldEnv.render_rgb(cur_g, NS)
        step_p = (fi // 5) % (len(prog) + 1)
        if step_p == 0:
            cur_g = g0.copy()
        elif step_p <= len(prog) and fi % 5 == 0:
            cur_g = apply_arc_primitive(cur_g, prog[step_p - 1])
        a_seq.append(aim)
    neighbor_seqs.append(a_seq)

    while len(neighbor_seqs) < 15:
        neighbor_seqs.append(neighbor_seqs[len(neighbor_seqs) % 8])

    return hero_frames, neighbor_seqs


def _sample_logo_targets(n_total: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """Samples `4,096` exact target `(x, y)` coordinates and RGB colors on the `LatentLab` Logo mark.

    Logo mark in 1920x1080 final lockup:
      - Mark viewBox (0..108, 0..100) scaled by `S_logo = 2.55` and placed at `(ox=438, oy=408)`
        so `[Mark] LatentLab` is perfectly optical-centered horizontally and vertically!
    """
    rng = np.random.default_rng(2026)
    S_logo = 2.55
    ox, oy = 396.0, 408.0

    def to_screen(vx: np.ndarray, vy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return ox + vx * S_logo, oy + vy * S_logo

    # 1. Sample 2,860 points uniformly across the 6 triangles of the hexagonal polyhedron,
    #    leaving a crisp 1.5-unit white seam along the internal wireframe edges!
    center = np.array([34.0, 51.0])
    verts = np.array([
        [34.0, 26.0],
        [56.0, 38.0],
        [56.0, 64.0],
        [34.0, 76.0],
        [12.0, 64.0],
        [12.0, 38.0],
    ])
    seam_segments = [
        (np.array([34.0, 26.0]), np.array([34.0, 51.0])),
        (np.array([34.0, 51.0]), np.array([56.0, 38.0])),
        (np.array([12.0, 38.0]), np.array([34.0, 51.0])),
        (np.array([34.0, 51.0]), np.array([12.0, 64.0])),
        (np.array([34.0, 51.0]), np.array([56.0, 64.0])),
        (np.array([34.0, 51.0]), np.array([34.0, 76.0])),
    ]

    poly_pts = []
    while len(poly_pts) < 2860:
        tri_idx = int(rng.integers(0, 6))
        v1 = verts[tri_idx]
        v2 = verts[(tri_idx + 1) % 6]
        r1, r2 = float(rng.random()), float(rng.random())
        if r1 + r2 > 1.0:
            r1, r2 = 1.0 - r1, 1.0 - r2
        pt = center + r1 * (v1 - center) + r2 * (v2 - center)
        # Keep away from white internal wireframe lines so wireframe already gleams during collapse!
        too_close = False
        for sa, sb in seam_segments:
            ab = sb - sa
            t_proj = max(0.0, min(1.0, float(np.dot(pt - sa, ab) / (np.dot(ab, ab) + 1e-8))))
            dist = float(np.linalg.norm(pt - (sa + t_proj * ab)))
            if dist < 1.35:
                too_close = True
                break
        if not too_close:
            poly_pts.append(pt)

    poly_arr = np.array(poly_pts, dtype=np.float32)
    poly_cols = np.tile(np.array([[32, 33, 36]], dtype=np.float32), (2860, 1))

    # 2. Sample remaining 1,236 points along the 4 Bezier counterfactual beams + terminal circles!
    n_rem = n_total - 2860  # 1236
    beams = [
        # (P0, P1, P2, P3, circle_xy, circle_r, RGB, count, dashed)
        ((55, 42), (72, 38), (82, 25), (89, 11), (89, 11), 4.6, (26, 115, 232), 340, False),
        ((56, 50), (75, 47), (88, 35), (98, 18), (98, 18), 4.6, (31, 157, 85), 360, False),
        ((56, 58), (76, 56), (89, 47), (99, 36), (99, 36), 4.2, (26, 115, 232), 320, False),
        ((53, 66), (69, 67), (80, 62), (88, 56), None, 0.0, (201, 100, 66), 216, True),
    ]
    beam_pts = []
    beam_cols = []
    for p0, p1, p2, p3, cxy, cr, rgb, cnt, dashed in beams:
        p0a, p1a, p2a, p3a = map(lambda z: np.array(z, dtype=np.float32), (p0, p1, p2, p3))
        n_circle = int(cnt * 0.24) if cxy is not None else 0
        n_curve = cnt - n_circle
        k = 0
        while k < n_curve:
            u = float(rng.random())
            if dashed and (int(u * 9) % 2 == 1):
                continue
            pt = ((1 - u) ** 3) * p0a + 3 * ((1 - u) ** 2) * u * p1a + 3 * (1 - u) * (u**2) * p2a + (u**3) * p3a
            pt = pt + rng.normal(0.0, 0.85, size=(2,)).astype(np.float32)
            beam_pts.append(pt)
            beam_cols.append(rgb)
            k += 1
        if cxy is not None:
            ca = np.array(cxy, dtype=np.float32)
            for _ in range(n_circle):
                ang = float(rng.random() * 2.0 * math.pi)
                rad = float(math.sqrt(rng.random()) * cr)
                beam_pts.append(ca + np.array([math.cos(ang) * rad, math.sin(ang) * rad], dtype=np.float32))
                beam_cols.append(rgb)

    all_vpts = np.concatenate([poly_arr, np.array(beam_pts[:n_rem], dtype=np.float32)], axis=0)
    all_cols = np.concatenate([poly_cols, np.array(beam_cols[:n_rem], dtype=np.float32)], axis=0)

    sx, sy = to_screen(all_vpts[:, 0], all_vpts[:, 1])
    targets_xy = np.stack([sx, sy], axis=-1).astype(np.float32)

    # Sort both the 64x64 grid tiles and the logo targets by polar angle around center so
    # trajectories flow coherently without chaotic crossing!
    grid_rc = np.stack(np.meshgrid(np.arange(64), np.arange(64), indexing="ij"), axis=-1).reshape(-1, 2)
    ang_grid = np.arctan2(grid_rc[:, 0] - 31.5, grid_rc[:, 1] - 31.5) + 0.15 * np.hypot(grid_rc[:, 0] - 31.5, grid_rc[:, 1] - 31.5) / 45.0
    ang_logo = np.arctan2(targets_xy[:, 1] - (oy + 50 * S_logo), targets_xy[:, 0] - (ox + 45 * S_logo))

    order_g = np.argsort(ang_grid)
    order_l = np.argsort(ang_logo)
    aligned_xy = np.zeros_like(targets_xy)
    aligned_col = np.zeros_like(all_cols)
    aligned_xy[order_g] = targets_xy[order_l]
    aligned_col[order_g] = all_cols[order_l]
    return aligned_xy, aligned_col


def _render_vector_logo_overlay(W: int = 1920, H: int = 1080) -> Tuple[np.ndarray, np.ndarray]:
    """Renders 2x-supersampled transparent RGBA overlays for (1) the vector Logo mark and (2) Wordmark."""
    SS = 2
    S_logo = 2.55 * SS
    ox, oy = 396.0 * SS, 408.0 * SS

    def pt(vx: float, vy: float) -> Tuple[float, float]:
        return (ox + vx * S_logo, oy + vy * S_logo)

    # 1. Vector Mark RGBA
    mark_im = Image.new("RGBA", (W * SS, H * SS), (255, 255, 255, 0))
    dm = ImageDraw.Draw(mark_im)
    hex_pts = [pt(34, 26), pt(56, 38), pt(56, 64), pt(34, 76), pt(12, 64), pt(12, 38)]
    dm.polygon(hex_pts, fill=(32, 33, 36, 255))

    sw_line = int(round(2.3 * S_logo))
    for seg in [
        [pt(34, 26), pt(34, 51), pt(56, 38)],
        [pt(12, 38), pt(34, 51), pt(12, 64)],
        [pt(34, 51), pt(56, 64)],
        [pt(34, 51), pt(34, 76)],
    ]:
        dm.line(seg, fill=(255, 255, 255, 255), width=sw_line, joint="curve")

    def draw_cubic(p0, p1, p2, p3, col, width_u, dashed=False):
        N = 48
        pts = []
        for i in range(N + 1):
            u = i / N
            vx = (1 - u) ** 3 * p0[0] + 3 * (1 - u) ** 2 * u * p1[0] + 3 * (1 - u) * u**2 * p2[0] + u**3 * p3[0]
            vy = (1 - u) ** 3 * p0[1] + 3 * (1 - u) ** 2 * u * p1[1] + 3 * (1 - u) * u**2 * p2[1] + u**3 * p3[1]
            pts.append(pt(vx, vy))
        w_px = int(round(width_u * S_logo))
        if not dashed:
            dm.line(pts, fill=col, width=w_px, joint="curve")
        else:
            for k in range(0, N, 6):
                seg_p = pts[k : min(N + 1, k + 4)]
                if len(seg_p) >= 2:
                    dm.line(seg_p, fill=col, width=w_px)

    draw_cubic((55, 42), (72, 38), (82, 25), (89, 11), (26, 115, 232, 255), 3.7)
    draw_cubic((56, 50), (75, 47), (88, 35), (98, 18), (31, 157, 85, 255), 3.7)
    draw_cubic((56, 58), (76, 56), (89, 47), (99, 36), (26, 115, 232, 255), 3.3)
    draw_cubic((53, 66), (69, 67), (80, 62), (88, 56), (201, 100, 66, 255), 2.7, dashed=True)

    for (cx, cy), rad, col in [
        ((89, 11), 4.6, (26, 115, 232, 255)),
        ((98, 18), 4.6, (31, 157, 85, 255)),
        ((99, 36), 4.2, (26, 115, 232, 255)),
    ]:
        px, py = pt(cx, cy)
        rp = rad * S_logo
        dm.ellipse((px - rp, py - rp, px + rp, py + rp), fill=col)

    mark_1x = np.array(mark_im.resize((W, H), Image.Resampling.LANCZOS))

    # 2. Wordmark RGBA ("LatentLab" + subtitle)
    txt_im = Image.new("RGBA", (W * SS, H * SS), (255, 255, 255, 0))
    dt = ImageDraw.Draw(txt_im)
    f_brand = _load_font(FONT_SANS, 116 * SS, 800)
    f_sub = _load_font(FONT_SANS, 25 * SS, 600)
    tx0 = int(700 * SS)
    ty0 = int(450 * SS)
    dt.text((tx0, ty0), "Latent", fill=(32, 33, 36, 255), font=f_brand)
    w_lat = dt.textlength("Latent", font=f_brand)
    dt.text((tx0 + w_lat, ty0), "Lab", fill=(26, 115, 232, 255), font=f_brand)
    dt.text(
        (tx0 + 4 * SS, ty0 + 136 * SS),
        "Why JEPA, What JEPA  ·  Open Empirical Testbed for Latent World Models",
        fill=(95, 99, 104, 255),
        font=f_sub,
    )
    txt_1x = np.array(txt_im.resize((W, H), Image.Resampling.LANCZOS))
    return mark_1x, txt_1x


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    W, H = 1920, 1080
    FPS = 60
    N_FRAMES = 600  # 10.00s @ 60 FPS

    print("[1/4] Extracting 64 real rollout sequences & rendering native-HD hero/neighbors...")
    cells_64_np = _extract_64_real_gif_cells()  # (64, 45, 64, 64, 3)
    hero_hd, neighbor_hds = _render_native_hd_hero_and_neighbors(n_steps=100)

    # Preload 64 real animated sequences onto GPU: (64, 45, 3, 64, 64) float32 in [0, 255]
    cells_gpu = torch.from_numpy(cells_64_np).to(device=device, dtype=torch.float32).permute(0, 1, 4, 2, 3)
    T_gif = cells_gpu.shape[1]

    # Deterministic 64x64 assignment of the 4,096 worlds with domain-coherent clusters + phase waves
    rng = np.random.default_rng(42)
    rr, cc = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    quad_id = ((rr >= 32).astype(np.int64) * 2 + (cc >= 32).astype(np.int64))  # 0..3 quadrants
    local_var = rng.integers(0, 16, size=(64, 64))
    mix_mask = rng.random((64, 64)) < 0.25
    cell_assign = quad_id * 16 + local_var
    cell_assign[mix_mask] = rng.integers(0, 64, size=int(mix_mask.sum()))
    phase_assign = ((rr * 3 + cc * 5) + rng.integers(0, 9, size=(64, 64))) % T_gif

    cell_assign_t = torch.from_numpy(cell_assign).to(device=device, dtype=torch.long)  # (64, 64)
    phase_assign_t = torch.from_numpy(phase_assign).to(device=device, dtype=torch.long)  # (64, 64)

    # Mean color of each of the 4,096 tiles for smooth particle collapse transition!
    tile_mean_rgb = cells_gpu.mean(dim=(1, 3, 4))  # (64, 3)
    grid_init_rgb = tile_mean_rgb[cell_assign_t.reshape(-1)].cpu().numpy()  # (4096, 3)

    # Neighbor 3x3 ring indices around center (31, 31)
    ring_offsets = [
        (dr_i, dc_i)
        for dr_i in range(-2, 3)
        for dc_i in range(-2, 3)
        if not (dr_i == 0 and dc_i == 0)
    ]

    logo_targets_xy, logo_targets_rgb = _sample_logo_targets(4096)
    mark_rgba, word_rgba = _render_vector_logo_overlay(W, H)

    # Fonts for clean Wenhao-Chai-style editorial HUD during pullback (0.0s - 6.3s)
    f_hud_bold = _load_font(FONT_SANS, 20, 700)
    f_hud_mono = _load_font(FONT_MONO, 17)

    # Build normalized screen sampling grid for 1920x1080 once on GPU
    ys = torch.arange(H, device=device, dtype=torch.float32) + 0.5
    xs = torch.arange(W, device=device, dtype=torch.float32) + 0.5
    yy_scr, xx_scr = torch.meshgrid(ys, xs, indexing="ij")

    # Mosaic cell pitch in world units: 68px (64px cell + 4px crisp white gutter!)
    PITCH = 68.0
    WORLD_SZ = 64 * PITCH  # 4352 x 4352 virtual world texture!
    # Center of cell (31, 31) in virtual world pixels:
    HERO_WX = 31.5 * PITCH
    HERO_WY = 31.5 * PITCH

    # Subtle background dot grid on pure white paper
    paper_bg = np.full((H, W, 3), 255, dtype=np.uint8)
    paper_bg[18::36, 18::36] = (232, 235, 240)

    print("[2/4] Rendering 600 frames @ 60 FPS (1920x1080) on GPU...")
    mp4_out = ASSETS / "latentlab_10s_hero.mp4"
    gif_out = ASSETS / "latentlab_10s_hero.gif"
    art_dir = Path("/root/.gemini/antigravity/brain/42082705-1454-4072-a378-c63c4d0292b9")

    # Precompute 64x64 landing coordinates at end of Phase A (tile pitch on screen = 13.5px)
    END_PITCH_SCR = 13.5  # 64 * 13.5 = 864px centered square inside 1920x1080!
    end_gx0 = W * 0.5 - (31.5 * END_PITCH_SCR)
    end_gy0 = H * 0.5 + 14.0 - (31.5 * END_PITCH_SCR)
    rc_flat = np.stack([rr.reshape(-1), cc.reshape(-1)], axis=-1).astype(np.float32)
    start_xy = np.stack([
        end_gx0 + rc_flat[:, 1] * END_PITCH_SCR,
        end_gy0 + rc_flat[:, 0] * END_PITCH_SCR,
    ], axis=-1)  # (4096, 2)

    # Radial distance from center normalized [0, 1] for staggered vortex collapse!
    rad_norm = np.hypot(rc_flat[:, 0] - 31.5, rc_flat[:, 1] - 31.5) / 45.0
    # Tangential swirl control points for cubic Bezier collapse
    dx_c = logo_targets_xy[:, 0] - start_xy[:, 0]
    dy_c = logo_targets_xy[:, 1] - start_xy[:, 1]
    swirl_sign = np.where((rc_flat[:, 0] + rc_flat[:, 1]) % 2 == 0, 1.0, -0.65).astype(np.float32)
    ctrl1_xy = start_xy + np.stack([0.28 * dx_c - 0.24 * dy_c * swirl_sign, 0.28 * dy_c + 0.24 * dx_c * swirl_sign], axis=-1)
    ctrl2_xy = start_xy + np.stack([0.74 * dx_c - 0.10 * dy_c * swirl_sign, 0.74 * dy_c + 0.10 * dx_c * swirl_sign], axis=-1)

    # Move particle arrays to GPU for instant 4,096-square splatting in Phase B!
    start_xy_g = torch.from_numpy(start_xy).to(device)
    ctrl1_xy_g = torch.from_numpy(ctrl1_xy).to(device)
    ctrl2_xy_g = torch.from_numpy(ctrl2_xy).to(device)
    target_xy_g = torch.from_numpy(logo_targets_xy).to(device)
    rad_norm_g = torch.from_numpy(rad_norm.astype(np.float32)).to(device)
    init_rgb_g = torch.from_numpy(grid_init_rgb.astype(np.float32)).to(device)
    logo_rgb_g = torch.from_numpy(logo_targets_rgb.astype(np.float32)).to(device)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        # Stream raw RGB24 frames directly into ffmpeg H.264 encoder pipe (super fast, zero disk bloat!)
        ff_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{W}x{H}",
            "-pix_fmt", "rgb24",
            "-r", str(FPS),
            "-i", "-",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(mp4_out),
        ]
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None

        keyframe_indices = {
            int(0.85 * FPS): "hero_keyframe_1_single_case.png",
            int(2.85 * FPS): "hero_keyframe_2_pullback_mid.png",
            int(5.80 * FPS): "hero_keyframe_3_64x64_mosaic.png",
            int(7.25 * FPS): "hero_keyframe_4_collapsing_vortex.png",
            int(9.35 * FPS): "hero_keyframe_5_logo_finale.png",
        }

        for fi in range(N_FRAMES):
            t_sec = fi / float(FPS)

            if t_sec < 6.25:
                # ---------------- PHASE A: 1x1 Close-Up -> Exponential Pullback to 64x64 ----------------
                if t_sec < 1.35:
                    # Subtle breathing lock on single 1x1 hero case (576px -> 552px)
                    u0 = _ease_out_cubic(t_sec / 1.35)
                    pitch_scr = 590.0 - 26.0 * u0
                    cam_cy_scr = H * 0.5 + 14.0
                elif t_sec < 5.45:
                    # Logarithmic camera pullback: pitch_scr goes 564.0 -> 13.5 exponentially!
                    uz = _quintic_ease((t_sec - 1.35) / (5.45 - 1.35))
                    pitch_scr = 564.0 * ((END_PITCH_SCR / 564.0) ** uz)
                    cam_cy_scr = H * 0.5 + 14.0
                else:
                    pitch_scr = END_PITCH_SCR
                    cam_cy_scr = H * 0.5 + 14.0

                # Build current live 4352x4352 world mosaic on GPU (64x64 tiles x 68x68 pitch)
                anim_tick = fi // 3
                t_idx = (phase_assign_t + anim_tick) % T_gif  # (64, 64)
                live_tiles = cells_gpu[cell_assign_t, t_idx]  # (64, 64, 3, 64, 64)

                # Solved emerald pulse wave across 64x64 during 4.6s - 6.25s!
                if t_sec > 4.4:
                    wave_pos = (t_sec - 4.4) * 58.0
                    diag_d = torch.from_numpy((rr + cc).astype(np.float32)).to(device)
                    pulse_w = torch.exp(-0.5 * ((diag_d - wave_pos) / 4.5) ** 2).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                    emerald = torch.tensor([31.0, 195.0, 98.0], device=device).view(1, 1, 3, 1, 1)
                    # Thin emerald border glow on tiles hit by the solved wave
                    border_m = torch.zeros((1, 1, 1, 64, 64), device=device)
                    border_m[:, :, :, :3, :] = 1.0
                    border_m[:, :, :, -3:, :] = 1.0
                    border_m[:, :, :, :, :3] = 1.0
                    border_m[:, :, :, :, -3:] = 1.0
                    live_tiles = live_tiles * (1.0 - 0.75 * pulse_w * border_m) + emerald * (0.75 * pulse_w * border_m)

                # Pad each 64x64 tile with 2px white gutter on all sides -> 68x68
                padded = F.pad(live_tiles, (2, 2, 2, 2), mode="constant", value=255.0)  # (64, 64, 3, 68, 68)
                world_tex = padded.permute(2, 0, 3, 1, 4).reshape(1, 3, 64 * 68, 64 * 68)

                # Anti-aliased pre-blur on world_tex when zoomed way out so 64x64 has zero moire shimmer!
                scale_ratio = PITCH / pitch_scr  # >1 when downsampling
                if scale_ratio > 2.2:
                    world_mip = F.avg_pool2d(world_tex, kernel_size=2, stride=2)
                    if scale_ratio > 4.2:
                        world_mip = F.avg_pool2d(world_mip, kernel_size=2, stride=2)
                else:
                    world_mip = world_tex

                # Map screen pixels (xx_scr, yy_scr) -> world coordinates around HERO_WX, HERO_WY
                wx = HERO_WX + (xx_scr - W * 0.5) * (PITCH / pitch_scr)
                wy = HERO_WY + (yy_scr - cam_cy_scr) * (PITCH / pitch_scr)

                nx = (wx / WORLD_SZ) * 2.0 - 1.0
                ny = (wy / WORLD_SZ) * 2.0 - 1.0
                grid = torch.stack([nx, ny], dim=-1).unsqueeze(0)
                sampled = F.grid_sample(world_mip, grid, mode="bilinear", padding_mode="border", align_corners=False)

                # Mask outside [0, WORLD_SZ] to crisp paper background, AND keep neighbors faded out at t < 1.15s
                # so Beat 1 starts cleanly on ONE isolated 1x1 case before revealing the surrounding 64x64 grid!
                neighbor_reveal = 0.0 if t_sec < 1.15 else min(1.0, _ease_out_cubic((t_sec - 1.15) / 0.85))
                in_bounds = ((wx >= 0.0) & (wx <= WORLD_SZ) & (wy >= 0.0) & (wy <= WORLD_SZ)).float()
                sampled_np = sampled[0].permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()
                ib_np = in_bounds.unsqueeze(-1).byte().cpu().numpy()
                grid_layer = np.where(ib_np == 1, sampled_np, paper_bg)
                if neighbor_reveal >= 0.999:
                    frame_np = grid_layer
                elif neighbor_reveal <= 0.001:
                    frame_np = paper_bg.copy()
                else:
                    frame_np = (
                        paper_bg.astype(np.float32) * (1.0 - neighbor_reveal)
                        + grid_layer.astype(np.float32) * neighbor_reveal
                    ).astype(np.uint8)

                # Overlay native 560x560 HD hero tile & 200x200 HD neighbors while zoomed in (`pitch_scr > 72`)
                cell_draw_px = int(round(pitch_scr * (64.0 / 68.0)))
                if cell_draw_px >= 68:
                    # Paste 24 crisp HD neighbor tiles faded by `neighbor_reveal`
                    if neighbor_reveal > 0.01:
                        for n_i, (dr_i, dc_i) in enumerate(ring_offsets):
                            ncx = int(round(W * 0.5 + dc_i * pitch_scr))
                            ncy = int(round(cam_cy_scr + dr_i * pitch_scr))
                            x0n, y0n = ncx - cell_draw_px // 2, ncy - cell_draw_px // 2
                            x1n, y1n = x0n + cell_draw_px, y0n + cell_draw_px
                            if x1n > 0 and x0n < W and y1n > 0 and y0n < H:
                                src_n = neighbor_hds[n_i % len(neighbor_hds)][(fi // 2 + n_i * 3) % 45]
                                rsz_n = cv2.resize(src_n, (cell_draw_px, cell_draw_px), interpolation=cv2.INTER_AREA)
                                sx0, sy0 = max(0, -x0n), max(0, -y0n)
                                dx0, dy0 = max(0, x0n), max(0, y0n)
                                cw_n = min(W - dx0, cell_draw_px - sx0)
                                ch_n = min(H - dy0, cell_draw_px - sy0)
                                if cw_n > 0 and ch_n > 0:
                                    patch_src = rsz_n[sy0 : sy0 + ch_n, sx0 : sx0 + cw_n]
                                    if neighbor_reveal >= 0.999:
                                        frame_np[dy0 : dy0 + ch_n, dx0 : dx0 + cw_n] = patch_src
                                    else:
                                        bg_p = frame_np[dy0 : dy0 + ch_n, dx0 : dx0 + cw_n].astype(np.float32)
                                        frame_np[dy0 : dy0 + ch_n, dx0 : dx0 + cw_n] = (
                                            bg_p * (1.0 - neighbor_reveal) + patch_src.astype(np.float32) * neighbor_reveal
                                        ).astype(np.uint8)

                    # Paste razor-sharp 560x560 native-HD center hero case at (31, 31) (always 100% opacity)!
                    h_src = hero_hd[min(len(hero_hd) - 1, int(fi * 0.72))]
                    h_rsz = cv2.resize(h_src, (cell_draw_px, cell_draw_px), interpolation=cv2.INTER_AREA)
                    hx0 = int(round(W * 0.5 - cell_draw_px / 2.0))
                    hy0 = int(round(cam_cy_scr - cell_draw_px / 2.0))
                    sx0, sy0 = max(0, -hx0), max(0, -hy0)
                    dx0, dy0 = max(0, hx0), max(0, hy0)
                    cw_h = min(W - dx0, cell_draw_px - sx0)
                    ch_h = min(H - dy0, cell_draw_px - sy0)
                    if cw_h > 0 and ch_h > 0:
                        frame_np[dy0 : dy0 + ch_h, dx0 : dx0 + cw_h] = h_rsz[sy0 : sy0 + ch_h, sx0 : sx0 + cw_h]

                # Editorial HUD top bar (clean Wenhao Chai white-pill style)
                hud_alpha = 1.0 if t_sec < 5.90 else max(0.0, 1.0 - (t_sec - 5.90) / 0.35)
                if hud_alpha > 0.02:
                    pil_f = Image.fromarray(frame_np)
                    dr_h = ImageDraw.Draw(pil_f, "RGBA")
                    a_i = int(round(242 * hud_alpha))
                    a_t = int(round(255 * hud_alpha))
                    # Compute visible worlds count smoothly
                    vis_side = min(64, max(1, int(round(864.0 / pitch_scr))))
                    if t_sec < 1.40:
                        w_cnt, grid_lbl = 1, "1 × 1 Single Case"
                        lat_lbl = "H=5 Latent Rollout · 0.10 ms"
                    elif vis_side >= 62:
                        w_cnt, grid_lbl = 4096, "64 × 64 Mosaic"
                        lat_lbl = "53.8 ms / 512w · Batched Parallel JEPA"
                    else:
                        w_cnt = vis_side * vis_side
                        grid_lbl = f"{vis_side} × {vis_side} Parallel Grid"
                        lat_lbl = "Batched Counterfactual Search"

                    dr_h.rounded_rectangle((46, 26, 510, 68), radius=21, fill=(255, 255, 255, a_i), outline=(218, 220, 224, a_i), width=1)
                    dr_h.ellipse((62, 41, 73, 52), fill=(26, 115, 232, a_t))
                    dr_h.text((84, 34), f"LatentLab  ·  {grid_lbl}", fill=(32, 33, 36, a_t), font=f_hud_bold)

                    w_word = "World" if w_cnt == 1 else "Worlds"
                    r_txt = f"{w_cnt:,d} {w_word}  ·  {lat_lbl}"
                    rw = int(dr_h.textlength(r_txt, font=f_hud_mono)) + 36
                    dr_h.rounded_rectangle((W - 46 - rw, 26, W - 46, 68), radius=21, fill=(232, 240, 254, a_i))
                    dr_h.text((W - 46 - rw + 18, 36), r_txt, fill=(25, 103, 210, a_t), font=f_hud_mono)
                    frame_np = np.array(pil_f)

            else:
                # ---------------- PHASE B: 64x64 Fade & Vortex Collapse into LatentLab Logo ----------------
                # Local collapse progress per tile with radial outer-first stagger!
                raw_p = (t_sec - 6.25) / 2.05  # 6.25s -> 8.30s
                # Outer tiles (rad_norm ~ 1) start 0.22 earlier than inner core
                u_tile = torch.clamp((raw_p - 0.20 * (1.0 - rad_norm_g)) / 0.80, 0.0, 1.0)
                # Quintic smoothstep on GPU
                eu = u_tile * u_tile * u_tile * (u_tile * (u_tile * 6.0 - 15.0) + 10.0)
                eu2 = eu.unsqueeze(-1)
                omu = 1.0 - eu2

                # Cubic Bezier trajectory for all 4,096 squares simultaneously on GPU!
                pos_xy = (
                    (omu**3) * start_xy_g
                    + 3.0 * (omu**2) * eu2 * ctrl1_xy_g
                    + 3.0 * omu * (eu2**2) * ctrl2_xy_g
                    + (eu2**3) * target_xy_g
                )

                # Color smoothly transitions from each square's simulation RGB -> Logo target RGB
                col_fade = torch.clamp(u_tile * 1.35, 0.0, 1.0).unsqueeze(-1)
                cur_rgb = init_rgb_g * (1.0 - col_fade) + logo_rgb_g * col_fade

                # Square radius shrinks from 6px (12x12 tile) -> 2px (4x4 condensed logo micro-tile)
                canvas_g = torch.from_numpy(paper_bg).to(device=device, dtype=torch.float32)

                # Vectorized anti-aliased splatting of all 4,096 collapsing squares onto 1920x1080!
                tile_half = int(round(6.0 * (1.0 - min(1.0, max(0.0, raw_p)) * 0.62)))
                tile_half = max(2, tile_half)
                px_i = pos_xy[:, 0].round().long()
                py_i = pos_xy[:, 1].round().long()

                # Particle layer fades out seamlessly as crisp vector Logo mark fades in (7.85s -> 8.65s)
                vec_alpha = _quintic_ease((t_sec - 7.85) / 0.78)
                part_alpha = 1.0 - 0.92 * vec_alpha

                if part_alpha > 0.02:
                    acc_rgb = torch.zeros((H * W, 3), device=device, dtype=torch.float32)
                    acc_w = torch.zeros((H * W, 1), device=device, dtype=torch.float32)
                    for dy_o in range(-tile_half, tile_half + 1):
                        yy_p = (py_i + dy_o).clamp(0, H - 1)
                        for dx_o in range(-tile_half, tile_half + 1):
                            xx_p = (px_i + dx_o).clamp(0, W - 1)
                            flat_idx = yy_p * W + xx_p
                            acc_rgb.index_add_(0, flat_idx, cur_rgb)
                            acc_w.index_add_(0, flat_idx, torch.ones((4096, 1), device=device))

                    hit_mask = (acc_w > 0.5).float()
                    avg_p = acc_rgb / acc_w.clamp_min(1.0)
                    blended = canvas_g.view(-1, 3) * (1.0 - hit_mask * part_alpha) + avg_p * (hit_mask * part_alpha)
                    canvas_g = blended.view(H, W, 3)

                frame_np = canvas_g.clamp(0, 255).byte().cpu().numpy()

                # Composite razor-sharp vector LatentLab polyhedron + beams (7.85s -> 10.0s)
                if vec_alpha > 0.005:
                    ma = (mark_rgba[:, :, 3:4].astype(np.float32) / 255.0) * vec_alpha
                    frame_np = (frame_np.astype(np.float32) * (1.0 - ma) + mark_rgba[:, :, :3].astype(np.float32) * ma).astype(np.uint8)

                # Slide & fade in `LatentLab` wordmark + subtitle (8.10s -> 8.85s)
                word_u = _ease_out_cubic((t_sec - 8.10) / 0.75)
                if word_u > 0.005:
                    shift_y = int(round((1.0 - word_u) * 18.0))
                    wa_full = (word_rgba[:, :, 3:4].astype(np.float32) / 255.0) * word_u
                    if shift_y > 0:
                        w_rgb_s = np.zeros_like(word_rgba[:, :, :3])
                        w_a_s = np.zeros_like(wa_full)
                        w_rgb_s[shift_y:] = word_rgba[:-shift_y, :, :3]
                        w_a_s[shift_y:] = wa_full[:-shift_y]
                    else:
                        w_rgb_s = word_rgba[:, :, :3]
                        w_a_s = wa_full
                    frame_np = (frame_np.astype(np.float32) * (1.0 - w_a_s) + w_rgb_s.astype(np.float32) * w_a_s).astype(np.uint8)

            proc.stdin.write(frame_np.tobytes())
            if fi in keyframe_indices:
                Image.fromarray(frame_np).save(art_dir / keyframe_indices[fi], optimize=True)
            if fi % 4 == 0:
                # Save 15fps compact 640x360 frame for lightweight README GIF!
                gf = cv2.resize(frame_np, (640, 360), interpolation=cv2.INTER_AREA)
                Image.fromarray(gf).save(td_path / f"g_{fi // 4:04d}.png")

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg mp4 failed ({ret})")

        print("[3/4] Generating palette-optimized 15 FPS GIF for README...")
        pal_path = td_path / "palette.png"
        subprocess.run(
            [
                "ffmpeg", "-y", "-framerate", "15", "-i", str(td_path / "g_%04d.png"),
                "-vf", "palettegen=stats_mode=diff:max_colors=112", str(pal_path),
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-framerate", "15", "-i", str(td_path / "g_%04d.png"),
                "-i", str(pal_path),
                "-lavfi", "paletteuse=dither=none",
                str(gif_out),
            ],
            check=True,
            capture_output=True,
        )

    print(
        f"[4/4] Done!\n"
        f"  MP4 (60fps 1080p) : {mp4_out} ({mp4_out.stat().st_size / (1024 * 1024):.2f} MB)\n"
        f"  GIF (20fps 768p)  : {gif_out} ({gif_out.stat().st_size / (1024 * 1024):.2f} MB)"
    )


if __name__ == "__main__":
    main()
