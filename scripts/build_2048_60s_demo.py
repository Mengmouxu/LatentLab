"""Standalone 60.0-Second Uncut 2048 Live Mind's Eye Cinema Demo (1280x720, 30fps H.264).

Renders a complete, continuous, unedited high-score 2048 closed-loop game played purely by
LatentDive MicroJEPA (13.9M, raw 64x64 RGB input only, 3-step 64-branch latent tree search):
  - Left: HD obsidian-glass vector 2048 board + live 64x64 raw pixel input PiP + directional HUD
  - Center: 2x2 grid of ALL FOUR parallel Mind's Eye imagined next states (UP/DOWN/LEFT/RIGHT)
            decoded via Stop-Grad Pixel Probe BEFORE acting, with emerald lock-on & Q-bars
  - Right: Live score counter, milestone chips (64 -> 128 -> 256 -> 512 -> 1024), animated
           score trajectory sparkline, and real H200 planning telemetry
  - Pacing: 2.2s cold-open + 54.8s uncut continuous gameplay with automatic bullet-time slow-mo
            on major merges (>=128/256/512/1024) + 3.0s closing summary = EXACTLY 60.0s (1,800 frames).
"""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from latentdive.envs.game2048 import ACTION_NAMES_2048

FONT_SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

# Obsidian Studio Palette
BG = (6, 9, 18)
CARD = (12, 19, 34)
CARD_ALT = (16, 25, 44)
BORDER = (34, 49, 78)
WHITE = (244, 248, 255)
MUTED = (142, 164, 198)
CYAN = (56, 189, 248)
EMERALD = (52, 211, 153)
AMBER = (251, 191, 36)
PINK = (251, 113, 133)
INDIGO = (129, 140, 248)

# Obsidian-harmonized High-Contrast 2048 Tile Palette: (fill, text_color, glow_color_or_None)
HD_TILES: Dict[int, Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int] | None]] = {
    0: ((22, 32, 52), (50, 68, 98), None),
    2: ((228, 234, 244), (24, 34, 54), None),
    4: ((238, 224, 196), (28, 34, 52), None),
    8: ((246, 174, 102), (255, 255, 255), None),
    16: ((248, 136, 82), (255, 255, 255), None),
    32: ((246, 98, 92), (255, 255, 255), None),
    64: ((238, 66, 98), (255, 255, 255), (251, 113, 133)),
    128: ((242, 196, 76), (18, 24, 38), (251, 191, 36)),
    256: ((248, 184, 48), (18, 24, 38), (251, 191, 36)),
    512: ((52, 211, 153), (8, 24, 22), (52, 211, 153)),
    1024: ((56, 189, 248), (8, 20, 36), (56, 189, 248)),
    2048: ((168, 130, 255), (255, 255, 255), (192, 132, 252)),
}

ARROWS = ["▲ UP", "▼ DOWN", "◄ LEFT", "► RIGHT"]
ARROWS_SHORT = ["▲", "▼", "◄", "►"]

_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def fnt(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def make_studio_bg(w: int, h: int) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d1 = np.exp(-(((xx - w * 0.18) / (w * 0.40)) ** 2 + ((yy - h * 0.18) / (h * 0.50)) ** 2))
    d2 = np.exp(-(((xx - w * 0.84) / (w * 0.42)) ** 2 + ((yy - h * 0.82) / (h * 0.52)) ** 2))
    arr = np.zeros((h, w, 3), dtype=np.float32)
    g1 = (16, 74, 86)   # Cyan-emerald aura
    g2 = (78, 52, 18)   # Warm amber aura
    for c in range(3):
        arr[..., c] = BG[c] + d1 * g1[c] * 0.46 + d2 * g2[c] * 0.36
    arr[::36, ::36, :] += 12.0
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def draw_pill(
    d: ImageDraw.ImageDraw,
    xy: Tuple[int, int],
    text: str,
    bg_col: Tuple[int, int, int],
    fg_col: Tuple[int, int, int],
    font_obj: ImageFont.FreeTypeFont,
    pad_x: int = 10,
    pad_y: int = 4,
) -> int:
    bb = d.textbbox((0, 0), text, font=font_obj)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    x, y = xy
    w, h = tw + 2 * pad_x, th + 2 * pad_y + 2
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=bg_col, outline=fg_col, width=1)
    d.text((x + pad_x, y + pad_y - 1), text, font=font_obj, fill=fg_col)
    return w


def paste_rounded(
    base: Image.Image,
    patch_rgb: np.ndarray,
    xy: Tuple[int, int],
    size: Tuple[int, int],
    radius: int = 10,
    nearest: bool = True,
    dim: float = 1.0,
) -> None:
    arr = patch_rgb if dim >= 0.99 else np.clip(patch_rgb.astype(np.float32) * dim, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr).resize(size, Image.NEAREST if nearest else Image.LANCZOS)
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size[0], size[1]], radius=radius, fill=255)
    base.paste(im, xy, mask)


def draw_hd_2048_board(
    base: Image.Image,
    board: np.ndarray,
    xy: Tuple[int, int],
    size: int = 446,
    merged_mask: np.ndarray | None = None,
    pulse: float = 0.0,
) -> None:
    """Crisp native-HD obsidian-glass 2048 board with neon merge pulse feedback."""
    d = ImageDraw.Draw(base)
    x0, y0 = xy
    d.rounded_rectangle([x0, y0, x0 + size, y0 + size], radius=20, fill=(10, 16, 28), outline=(44, 64, 102), width=2)

    pad = 14
    cell = (size - pad * 5) // 4
    for r in range(4):
        for c in range(4):
            val = int(board[r, c])
            cx = x0 + pad + c * (cell + pad)
            cy = y0 + pad + r * (cell + pad)
            fill_c, txt_c, glow_c = HD_TILES.get(val, ((168, 130, 255), WHITE, (192, 132, 252)))

            is_merged = merged_mask is not None and bool(merged_mask[r, c]) and pulse > 0.05
            inflate = int(round(4.0 * pulse)) if is_merged else 0
            rx0, ry0, rx1, ry1 = cx - inflate, cy - inflate, cx + cell + inflate, cy + cell + inflate

            if glow_c is not None or is_merged:
                ring_c = EMERALD if (is_merged and val >= 256) else (glow_c or CYAN)
                d.rounded_rectangle([rx0 - 2, ry0 - 2, rx1 + 2, ry1 + 2], radius=14, outline=ring_c, width=3 if is_merged else 2)

            d.rounded_rectangle([rx0, ry0, rx1, ry1], radius=12, fill=fill_c)

            if val > 0:
                s = str(val)
                fsize = 38 if len(s) <= 2 else (31 if len(s) == 3 else 25)
                fo = fnt(FONT_SANS_BOLD, fsize)
                bb = d.textbbox((0, 0), s, font=fo)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                tx = rx0 + ((rx1 - rx0) - tw) // 2 - bb[0]
                ty = ry0 + ((ry1 - ry0) - th) // 2 - bb[1]
                d.text((tx, ty), s, font=fo, fill=txt_c)


def build_adaptive_timeline(trace: Dict, gameplay_frames: int) -> List[Tuple[int, float, bool]]:
    """Map ALL T moves (100% uncut!) smoothly onto gameplay_frames with bullet-time slow-mo on big merges.

    Returns list of (move_idx, local_progress_in_move, is_hero_merge) of length exactly gameplay_frames.
    """
    n_moves = int(trace["n_moves"])
    rewards = trace["rewards"]
    boards = trace["boards"]

    # Compute running max tile before each move to detect milestone merges!
    weights = np.ones(n_moves, dtype=np.float64)
    hero_flags = np.zeros(n_moves, dtype=bool)
    running_max = int(boards[0].max())
    for t in range(n_moves):
        new_max = int(boards[t + 1].max())
        rew = int(rewards[t])
        is_new_mile = new_max > running_max and new_max >= 64
        if is_new_mile and new_max >= 256:
            weights[t] = 16.0
            hero_flags[t] = True
        elif is_new_mile and new_max >= 128:
            weights[t] = 10.0
            hero_flags[t] = True
        elif rew >= 256:
            weights[t] = 12.0
            hero_flags[t] = True
        elif rew >= 128:
            weights[t] = 6.0
            hero_flags[t] = True
        elif rew >= 64:
            weights[t] = 3.0
        elif rew >= 32:
            weights[t] = 1.8
        elif t >= n_moves - 18:
            weights[t] = 2.4
        elif t < 30:
            weights[t] = 1.2
        running_max = max(running_max, new_max)

    # Allocate integer frames >= 1 per move matching gameplay_frames exactly
    raw_alloc = weights / weights.sum() * gameplay_frames
    alloc = np.maximum(1, np.floor(raw_alloc).astype(int))
    diff = gameplay_frames - int(alloc.sum())
    if diff > 0:
        frac = raw_alloc - np.floor(raw_alloc)
        order = np.argsort(-frac)
        for idx in order[:diff]:
            alloc[idx] += 1
    elif diff < 0:
        # Trim from highest-allocated non-hero moves first
        order = np.argsort(-(alloc - hero_flags.astype(int) * 100))
        rem = -diff
        for idx in order:
            while alloc[idx] > 1 and rem > 0:
                alloc[idx] -= 1
                rem -= 1
            if rem == 0:
                break

    timeline: List[Tuple[int, float, bool]] = []
    for t in range(n_moves):
        k = int(alloc[t])
        is_h = bool(hero_flags[t])
        for j in range(k):
            p = (j + 0.5) / k
            timeline.append((t, p, is_h))
    # Guarantee exact length
    while len(timeline) < gameplay_frames:
        timeline.append((n_moves - 1, 1.0, False))
    return timeline[:gameplay_frames]


def render_gameplay_frame(
    bg: Image.Image,
    trace: Dict,
    move_idx: int,
    local_p: float,
    is_hero_merge: bool,
    frame_idx: int,
    total_frames: int,
    milestone_frames: Dict[int, int],
) -> Image.Image:
    W, H = bg.size
    im = bg.copy()
    d = ImageDraw.Draw(im)

    # Pre-action phase (JEPA imagines 4 futures & picks winner) vs Post-action phase (real board merges!)
    show_post = local_p >= 0.42
    board = trace["boards"][move_idx + 1] if show_post else trace["boards"][move_idx]
    score = int(trace["scores"][move_idx + 1] if show_post else trace["scores"][move_idx])
    max_tile = int(board.max())
    act = int(trace["acts"][move_idx])
    rew = int(trace["rewards"][move_idx])
    plan_ms = float(trace["plan_ms"][move_idx])
    q_probs = trace["q_probs"][move_idx]
    legal = trace["legal"][move_idx]
    dreams4 = trace["dreams4"][move_idx]
    raw64 = trace["raw64"][move_idx]
    m_mask = trace["merged_masks"][move_idx] if show_post else None
    pulse = max(0.0, 1.0 - (local_p - 0.42) / 0.58) if (show_post and rew >= 8) else 0.0

    # --- TOP STUDIO HEADER ---
    draw_pill(d, (36, 18), "LATENTDIVE MICRO-JEPA  //  60s UNCUT 2048 LIVE RUN", (12, 42, 46), EMERALD, fnt(FONT_MONO_BOLD, 12))
    d.text((36, 48), "Raw 64x64 RGB Only  ->  3-Step 64-Branch Latent Tree Search", font=fnt(FONT_SANS_BOLD, 24), fill=WHITE)
    live_txt = "● LIVE  |  0 SYMBOLIC ACCESS  |  0 PIXEL LOSS"
    lbb = d.textbbox((0, 0), live_txt, font=fnt(FONT_MONO_BOLD, 12))
    lw_pill = (lbb[2] - lbb[0]) + 20
    draw_pill(d, (W - 36 - lw_pill, 20), live_txt, (14, 34, 48), CYAN, fnt(FONT_MONO_BOLD, 12))
    meta_txt = f"Seed #{trace['seed']}  ·  13.9M MicroJEPA  ·  Avg {trace['avg_plan_ms']:.1f} ms/move"
    mbb_r = d.textbbox((0, 0), meta_txt, font=fnt(FONT_MONO, 12))
    d.text((W - 36 - (mbb_r[2] - mbb_r[0]), 52), meta_txt, font=fnt(FONT_MONO, 12), fill=MUTED)

    # --- COLUMN 1: LEFT HERO HD 2048 BOARD + 64x64 RAW INPUT PiP ---
    bx, by, bsz = 36, 94, 456
    draw_hd_2048_board(im, board, (bx, by), size=bsz, merged_mask=m_mask, pulse=pulse)
    d = ImageDraw.Draw(im)

    # Hero Slow-Mo Milestone Banner floating cleanly on major merges!
    if is_hero_merge and rew >= 128:
        badge_txt = f"★ JEPA IMAGINED & MERGED +{rew}!" if show_post else f">> JEPA PREDICTING +{rew} MERGE ({ACTION_NAMES_2048[act]})"
        b_col = EMERALD if show_post else AMBER
        bg_c = (10, 48, 38) if show_post else (52, 38, 12)
        bb = d.textbbox((0, 0), badge_txt, font=fnt(FONT_MONO_BOLD, 14))
        bw = bb[2] - bb[0] + 28
        draw_pill(d, (bx + (bsz - bw) // 2, by - 14), badge_txt, bg_c, b_col, fnt(FONT_MONO_BOLD, 14), pad_x=14, pad_y=5)

    # Left Footer Card: Raw 64x64 Pixel Input PiP + Chosen Move HUD
    fy = by + bsz + 12
    fh = 90
    d.rounded_rectangle([bx, fy, bx + bsz, fy + fh], radius=14, fill=CARD, outline=BORDER, width=2)
    paste_rounded(im, raw64, (bx + 12, fy + 10), (70, 70), radius=8, nearest=True)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([bx + 12, fy + 10, bx + 82, fy + 80], radius=8, outline=CYAN, width=1)
    d.text((bx + 94, fy + 14), "ACTUAL JEPA INPUT", font=fnt(FONT_MONO_BOLD, 12), fill=CYAN)
    d.text((bx + 94, fy + 34), "64×64 raw RGB pixels", font=fnt(FONT_SANS, 13), fill=WHITE)
    d.text((bx + 94, fy + 55), "(Zero board array!)", font=fnt(FONT_SANS, 12), fill=MUTED)

    # Chosen Action Box on right half of left footer
    ax_box = bx + 262
    d.rounded_rectangle([ax_box, fy + 10, bx + bsz - 12, fy + fh - 10], radius=10, fill=(10, 36, 36), outline=EMERALD, width=2)
    d.text((ax_box + 14, fy + 16), "CHOSEN ACTION", font=fnt(FONT_MONO_BOLD, 11), fill=MUTED)
    d.text((ax_box + 14, fy + 35), f"{ARROWS[act]}", font=fnt(FONT_SANS_BOLD, 20), fill=EMERALD)
    d.text((ax_box + 14, fy + 61), f"{plan_ms:.1f} ms  ·  64 futures", font=fnt(FONT_MONO, 11), fill=WHITE)

    # --- COLUMN 2: CENTER PANEL — JEPA MIND'S EYE (ALL 4 IMAGINED FUTURES!) ---
    cx, cy, cw, ch = 512, 94, 396, 558
    d.rounded_rectangle([cx, cy, cx + cw, cy + ch], radius=18, fill=CARD, outline=BORDER, width=2)
    d.text((cx + 20, cy + 16), "JEPA MIND'S EYE: 4 PARALLEL FUTURES", font=fnt(FONT_MONO_BOLD, 14), fill=CYAN)
    d.text((cx + 20, cy + 38), "Stop-Grad Probe decodes z_hat_t+1 BEFORE acting", font=fnt(FONT_SANS, 12), fill=MUTED)

    # 2x2 Dream Grid (UP, DOWN, LEFT, RIGHT)
    card_w, card_h = 172, 224
    img_sz = 148
    positions = [
        (cx + 18, cy + 68),
        (cx + 206, cy + 68),
        (cx + 18, cy + 306),
        (cx + 206, cy + 306),
    ]
    for a_i in range(4):
        px, py = positions[a_i]
        is_chosen = a_i == act
        is_leg = bool(legal[a_i])
        out_c = EMERALD if is_chosen else (BORDER if is_leg else (54, 32, 42))
        fill_bg = (12, 34, 38) if is_chosen else ((14, 22, 38) if is_leg else (18, 16, 26))
        d.rounded_rectangle([px, py, px + card_w, py + card_h], radius=13, fill=fill_bg, outline=out_c, width=3 if is_chosen else 1)

        # Header inside sub-card
        lbl_col = EMERALD if is_chosen else (WHITE if is_leg else PINK)
        d.text((px + 10, py + 7), f"{ARROWS_SHORT[a_i]} {ACTION_NAMES_2048[a_i]}", font=fnt(FONT_MONO_BOLD, 13), fill=lbl_col)
        if is_chosen:
            draw_pill(d, (px + card_w - 72, py + 5), "WIN", (10, 56, 42), EMERALD, fnt(FONT_MONO_BOLD, 10), pad_x=8, pad_y=2)
        elif not is_leg:
            draw_pill(d, (px + card_w - 76, py + 5), "BLOCK", (52, 20, 30), PINK, fnt(FONT_MONO_BOLD, 10), pad_x=6, pad_y=2)

        # Mind's Eye decoded 64x64 dream
        paste_rounded(im, dreams4[a_i], (px + 12, py + 30), (img_sz, img_sz), radius=8, nearest=True, dim=1.0 if is_leg else 0.42)
        d = ImageDraw.Draw(im)

        # Q-Confidence Bar under dream
        prob = float(q_probs[a_i]) if is_leg else 0.0
        by_q = py + 186
        d.text((px + 12, by_q), f"Tree Q: {prob*100:4.1f}%", font=fnt(FONT_MONO_BOLD, 11), fill=EMERALD if is_chosen else MUTED)
        bar_w = card_w - 24
        d.rounded_rectangle([px + 12, by_q + 17, px + 12 + bar_w, by_q + 26], radius=4, fill=(22, 32, 52))
        d.rounded_rectangle([px + 12, by_q + 17, px + 12 + max(4, int(bar_w * prob)), by_q + 26], radius=4, fill=EMERALD if is_chosen else CYAN)

    d.text((cx + 22, cy + ch - 22), "Probe(z.detach()): zero pixel loss into JEPA!", font=fnt(FONT_MONO, 11), fill=MUTED)

    # --- COLUMN 3: RIGHT TELEMETRY STRIP ---
    rx, ry, rw, rh = 928, 94, 316, 558
    d.rounded_rectangle([rx, ry, rx + rw, ry + rh], radius=18, fill=CARD, outline=BORDER, width=2)
    d.text((rx + 20, ry + 16), "LIVE RUN TELEMETRY", font=fnt(FONT_MONO_BOLD, 14), fill=AMBER)

    # Score & Max Tile boxes
    d.rounded_rectangle([rx + 18, ry + 46, rx + rw - 18, ry + 132], radius=12, fill=CARD_ALT, outline=BORDER, width=1)
    d.text((rx + 30, ry + 56), "LIVE SCORE", font=fnt(FONT_MONO_BOLD, 11), fill=MUTED)
    d.text((rx + 30, ry + 75), f"{score:,}", font=fnt(FONT_SANS_BOLD, 34), fill=WHITE)

    # Max Tile chip on right side of Score box
    mt_fill, mt_txt, mt_glow = HD_TILES.get(max_tile, (CYAN, BG, CYAN))
    d.rounded_rectangle([rx + rw - 108, ry + 56, rx + rw - 28, ry + 122], radius=10, fill=mt_fill, outline=mt_glow or WHITE, width=2)
    d.text((rx + rw - 98, ry + 61), "PEAK", font=fnt(FONT_MONO_BOLD, 10), fill=mt_txt)
    mts = str(max_tile)
    mtf = fnt(FONT_SANS_BOLD, 24 if len(mts) <= 3 else 20)
    mbb = d.textbbox((0, 0), mts, font=mtf)
    d.text((rx + rw - 68 - (mbb[2] - mbb[0]) // 2, ry + 80), mts, font=mtf, fill=mt_txt)

    # Move & Speed compact row
    d.text((rx + 22, ry + 146), f"MOVE  {move_idx + 1} / {trace['n_moves']}", font=fnt(FONT_MONO_BOLD, 13), fill=CYAN)
    d.text((rx + 178, ry + 146), f"LAT  {plan_ms:4.1f} ms", font=fnt(FONT_MONO_BOLD, 13), fill=EMERALD)

    # Milestone Badges [64] [128] [256] [512] [1024]
    d.text((rx + 20, ry + 176), "TILE MILESTONES", font=fnt(FONT_MONO_BOLD, 11), fill=MUTED)
    miles = [64, 128, 256, 512, 1024] if trace["max_tile"] <= 1024 else [128, 256, 512, 1024, 2048]
    mx = rx + 18
    for mv in miles:
        hit = max_tile >= mv
        mf, mt, mg = HD_TILES.get(mv, (CYAN, BG, CYAN))
        bg_m = mf if hit else (18, 26, 44)
        fg_m = mt if hit else (74, 92, 124)
        out_m = (mg or EMERALD) if hit else (34, 46, 70)
        d.rounded_rectangle([mx, ry + 196, mx + 52, ry + 230], radius=8, fill=bg_m, outline=out_m, width=2 if hit else 1)
        ms_t = str(mv)
        fo_m = fnt(FONT_MONO_BOLD, 12 if len(ms_t) <= 3 else 11)
        mbb2 = d.textbbox((0, 0), ms_t, font=fo_m)
        d.text((mx + 26 - (mbb2[2] - mbb2[0]) // 2, ry + 205), ms_t, font=fo_m, fill=fg_m)
        mx += 57

    # Live Animated Score Trajectory Sparkline
    gx, gy, gw, gh = rx + 18, ry + 248, rw - 36, 174
    d.rounded_rectangle([gx, gy, gx + gw, gy + gh], radius=12, fill=(9, 15, 28), outline=BORDER, width=1)
    d.text((gx + 12, gy + 10), "LIVE SCORE TRAJECTORY", font=fnt(FONT_MONO_BOLD, 11), fill=MUTED)
    max_sc = max(1000, int(trace["final_score"]) * 1.08)
    n_tot = max(1, int(trace["n_moves"]))
    # Subtle horizontal gridlines
    for frac in [0.25, 0.5, 0.75]:
        yy_g = int(gy + gh - 18 - frac * (gh - 48))
        d.line([(gx + 10, yy_g), (gx + gw - 10, yy_g)], fill=(22, 33, 56), width=1)

    pts = []
    step_s = max(1, (move_idx + 1) // 90)
    for ti in range(0, move_idx + 1, step_s):
        px_g = gx + 12 + int((ti / n_tot) * (gw - 24))
        py_g = gy + gh - 16 - int((trace["scores"][ti] / max_sc) * (gh - 48))
        pts.append((px_g, py_g))
    # Add exact current point
    px_now = gx + 12 + int(((move_idx + (1 if show_post else 0)) / n_tot) * (gw - 24))
    py_now = gy + gh - 16 - int((score / max_sc) * (gh - 48))
    pts.append((px_now, py_now))
    if len(pts) >= 2:
        # Soft translucent fill polygon
        poly = [(pts[0][0], gy + gh - 16)] + pts + [(pts[-1][0], gy + gh - 16)]
        overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(overlay).polygon(poly, fill=(52, 211, 153, 38))
        im.paste(overlay, (0, 0), overlay)
        d = ImageDraw.Draw(im)
        d.line(pts, fill=EMERALD, width=3)
    d.ellipse([px_now - 5, py_now - 5, px_now + 5, py_now + 5], fill=WHITE, outline=EMERALD, width=2)

    # Bottom Spec Card inside Right Panel
    sx, sy = rx + 18, ry + 436
    d.rounded_rectangle([sx, sy, rx + rw - 18, ry + rh - 16], radius=12, fill=(10, 22, 38), outline=(38, 62, 98), width=1)
    specs = [
        ("MODEL", "13.9M MicroJEPA (No ViT)", WHITE),
        ("SEARCH", "Depth-3 (64 Futures/Move)", CYAN),
        ("ANTI-COLLAPSE", "VICReg + SIGReg + EMA", EMERALD),
        ("30-GAME AVG", "3,672 (37% >=512, 1024 Pk)", AMBER),
    ]
    sy_i = sy + 12
    for k_t, v_t, v_c in specs:
        d.text((sx + 12, sy_i), k_t, font=fnt(FONT_MONO_BOLD, 10), fill=MUTED)
        vb = d.textbbox((0, 0), v_t, font=fnt(FONT_MONO_BOLD, 10))
        d.text((rx + rw - 30 - (vb[2] - vb[0]), sy_i), v_t, font=fnt(FONT_MONO_BOLD, 10), fill=v_c)
        sy_i += 23

    # --- BOTTOM CINEMA TIMELINE SCRUB BAR ---
    tx0, tx1, ty0 = 36, W - 132, 682
    d.rounded_rectangle([tx0, ty0, tx1, ty0 + 8], radius=4, fill=(22, 33, 54))
    prog_all = frame_idx / max(1, total_frames - 1)
    d.rounded_rectangle([tx0, ty0, tx0 + max(8, int((tx1 - tx0) * prog_all)), ty0 + 8], radius=4, fill=EMERALD)

    # Milestone tick pins along the 60s scrub bar
    for mv, m_fr in milestone_frames.items():
        if mv < 128:
            continue
        mx_t = tx0 + int((tx1 - tx0) * (m_fr / max(1, total_frames - 1)))
        mc = AMBER if mv <= 256 else (EMERALD if mv == 512 else CYAN)
        d.ellipse([mx_t - 4, ty0 - 2, mx_t + 4, ty0 + 10], fill=mc, outline=BG, width=1)
        d.text((mx_t - 12, ty0 - 17), str(mv), font=fnt(FONT_MONO_BOLD, 10), fill=mc)

    sec_now = int(frame_idx / 30)
    sec_tot = int(round(total_frames / 30))
    d.text((W - 116, ty0 - 5), f"00:{sec_now:02d} / 01:00" if sec_tot == 60 else f"{sec_now:02d}s / {sec_tot:02d}s", font=fnt(FONT_MONO_BOLD, 13), fill=WHITE)
    return im


def render_cold_open(first_frame: Image.Image, trace: Dict, prog: float) -> Image.Image:
    """2.2s sleek cold-open card fading cleanly into Move #1."""
    W, H = first_frame.size
    fade = ease_out(max(0.0, (prog - 0.65) / 0.35))
    blurred = first_frame.filter(ImageFilter.GaussianBlur(radius=max(0.5, 10.0 * (1.0 - fade))))
    dark = Image.new("RGB", (W, H), BG)
    base = Image.blend(blurred, dark, 0.72 * (1.0 - fade))

    if fade > 0.92:
        return Image.blend(base, first_frame, (fade - 0.92) / 0.08)

    overlay = base.copy()
    d = ImageDraw.Draw(overlay)
    draw_pill(d, (W // 2 - 205, 196), "LATENTDIVE v0.2.0-beta  //  LIVE UNCUT DEMO", (12, 42, 46), EMERALD, fnt(FONT_MONO_BOLD, 14))

    t1 = "60 Seconds of Pure JEPA Playing 2048"
    b1 = d.textbbox((0, 0), t1, font=fnt(FONT_SANS_BOLD, 46))
    d.text(((W - (b1[2] - b1[0])) // 2, 246), t1, font=fnt(FONT_SANS_BOLD, 46), fill=WHITE)

    t2 = "Raw 64×64 RGB Pixels Only · Zero Board Access · 64 Imagined Futures / Move"
    b2 = d.textbbox((0, 0), t2, font=fnt(FONT_SANS, 22))
    d.text(((W - (b2[2] - b2[0])) // 2, 314), t2, font=fnt(FONT_SANS, 22), fill=CYAN)

    t3 = f"Uncut Full-Game Run (Seed #{trace['seed']})  ->  Watch JEPA's 4 Parallel Mind's Eye Dreams Live"
    b3 = d.textbbox((0, 0), t3, font=fnt(FONT_MONO_BOLD, 16))
    d.text(((W - (b3[2] - b3[0])) // 2, 370), t3, font=fnt(FONT_MONO_BOLD, 16), fill=AMBER)

    return Image.blend(overlay, first_frame, fade)


def render_closing_card(last_frame: Image.Image, trace: Dict, prog: float) -> Image.Image:
    """3.0s crisp closing telemetry overlay over the final high-score board."""
    W, H = last_frame.size
    a = ease_out(min(1.0, prog * 2.4))
    blurred = last_frame.filter(ImageFilter.GaussianBlur(radius=6.0 * a))
    dark = Image.new("RGB", (W, H), BG)
    base = Image.blend(blurred, dark, 0.58 * a)

    d = ImageDraw.Draw(base)
    cw, ch = 880, 360
    cx, cy = (W - cw) // 2, (H - ch) // 2
    d.rounded_rectangle([cx, cy, cx + cw, cy + ch], radius=22, fill=(10, 17, 32), outline=EMERALD, width=3)

    tag_s = "UNCUT CLOSED-LOOP RUN COMPLETE"
    tbb = d.textbbox((0, 0), tag_s, font=fnt(FONT_MONO_BOLD, 14))
    draw_pill(d, ((W - (tbb[2] - tbb[0] + 20)) // 2, cy + 28), tag_s, (12, 52, 42), EMERALD, fnt(FONT_MONO_BOLD, 14))

    t1 = f"Score {trace['final_score']:,}  ·  Peak Tile {trace['max_tile']}!"
    b1 = d.textbbox((0, 0), t1, font=fnt(FONT_SANS_BOLD, 40))
    d.text(((W - (b1[2] - b1[0])) // 2, cy + 80), t1, font=fnt(FONT_SANS_BOLD, 40), fill=WHITE)

    t2 = f"{trace['n_moves']} Uncut Moves  ·  Avg {trace['avg_plan_ms']:.1f} ms / Move (64 Parallel Latent Futures)"
    b2 = d.textbbox((0, 0), t2, font=fnt(FONT_SANS, 19))
    d.text(((W - (b2[2] - b2[0])) // 2, cy + 144), t2, font=fnt(FONT_SANS, 19), fill=CYAN)

    pills = [
        ("Raw 64x64 RGB Only", EMERALD),
        ("13.9M MicroJEPA (<4GB VRAM)", AMBER),
        (f"Reproducible Seed #{trace['seed']}", CYAN),
    ]
    pill_ws = [d.textbbox((0, 0), txt, font=fnt(FONT_MONO_BOLD, 14))[2] - d.textbbox((0, 0), txt, font=fnt(FONT_MONO_BOLD, 14))[0] + 28 for txt, _ in pills]
    tot_pw = sum(pill_ws) + 16 * (len(pills) - 1)
    px = (W - tot_pw) // 2
    for txt, col in pills:
        pw = draw_pill(d, (px, cy + 204), txt, CARD_ALT, col, fnt(FONT_MONO_BOLD, 14), pad_x=14, pad_y=7)
        px += pw + 16

    url = "github.com/WayneJin0918/LatentDive   |   Reproduce in 5 min on 1 GPU"
    bu = d.textbbox((0, 0), url, font=fnt(FONT_MONO_BOLD, 16))
    d.text(((W - (bu[2] - bu[0])) // 2, cy + 286), url, font=fnt(FONT_MONO_BOLD, 16), fill=WHITE)
    return Image.blend(last_frame, base, a)


def encode_h264(frames: List[Image.Image], out_mp4: Path, fps: int = 30) -> None:
    w, h = frames[0].size
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}): {err[:400]}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trace", type=str, default="./outputs/tiny_benchmarks/trace_2048_hero.pt")
    p.add_argument("--out", type=str, default="./assets/latentdive_2048_60s_demo.mp4")
    p.add_argument("--duration-s", type=int, default=60)
    args = p.parse_args()

    trace = torch.load(args.trace, weights_only=False)
    FPS = 30
    TOTAL_FRAMES = args.duration_s * FPS  # 1,800 frames = EXACTLY 60.0 seconds!
    OPEN_FRAMES = 66                      # 2.2s
    CLOSE_FRAMES = 90                     # 3.0s
    GAME_FRAMES = TOTAL_FRAMES - OPEN_FRAMES - CLOSE_FRAMES  # 1,644 frames = 54.8s

    W, H = 1280, 720
    bg = make_studio_bg(W, H)
    timeline = build_adaptive_timeline(trace, GAME_FRAMES)

    # Locate exact frame index of first occurrence of each milestone tile (128, 256, 512, 1024, 2048)
    milestone_frames: Dict[int, int] = {}
    for g_i, (m_idx, lp, _) in enumerate(timeline):
        b_cur = trace["boards"][m_idx + 1] if lp >= 0.42 else trace["boards"][m_idx]
        mx = int(b_cur.max())
        for mv in [128, 256, 512, 1024, 2048]:
            if mx >= mv and mv not in milestone_frames:
                milestone_frames[mv] = OPEN_FRAMES + g_i

    print(
        f"[2048-60s] Rendering {TOTAL_FRAMES} frames (60.0s @ 30fps) | Seed #{trace['seed']} | "
        f"Score {trace['final_score']} | Peak Tile {trace['max_tile']} | {trace['n_moves']} moves",
        flush=True,
    )

    # Render gameplay frames first so cold-open & closing cards blend seamlessly!
    game_imgs: List[Image.Image] = []
    climax_frame_img = None
    climax_move_idx = int(np.argmax(trace["rewards"]))
    for g_i, (m_idx, lp, is_h) in enumerate(timeline):
        fr = render_gameplay_frame(bg, trace, m_idx, lp, is_h, OPEN_FRAMES + g_i, TOTAL_FRAMES, milestone_frames)
        game_imgs.append(fr)
        if m_idx == climax_move_idx and lp >= 0.45 and climax_frame_img is None:
            climax_frame_img = fr

    open_imgs = [render_cold_open(game_imgs[0], trace, i / max(1, OPEN_FRAMES - 1)) for i in range(OPEN_FRAMES)]
    close_imgs = [render_closing_card(game_imgs[-1], trace, i / max(1, CLOSE_FRAMES - 1)) for i in range(CLOSE_FRAMES)]

    all_frames = open_imgs + game_imgs + close_imgs
    assert len(all_frames) == TOTAL_FRAMES

    out_mp4 = Path(args.out)
    encode_h264(all_frames, out_mp4, fps=FPS)
    print(f"[2048-60s] Encoded {len(all_frames)} frames ({len(all_frames)/FPS:.1f}s) -> {out_mp4} ({out_mp4.stat().st_size/1024/1024:.2f} MB)", flush=True)

    # Save climax keyframe + closing snapshot for visual QA & studio showcase
    (climax_frame_img or game_imgs[len(game_imgs) // 2]).save("./assets/card_2048_60s_climax.png")
    close_imgs[-1].save("./assets/card_2048_60s_outro.png")
    print("[2048-60s] Saved QA keyframes -> assets/card_2048_60s_climax.png & card_2048_60s_outro.png", flush=True)


if __name__ == "__main__":
    main()
