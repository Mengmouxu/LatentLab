"""Cinema-Grade H.264 30fps Demo & Studio Reply Cards for LatentDive v0.2.0-beta.

Design principles:
  - Crisp PIL TrueType typography (zero jagged OpenCV Hershey fonts)
  - Obsidian glassmorphism (#060912) with soft ambient radial glows & rounded cards
  - ONE hero focal story per beat (zero cramped 18-tile walls!)
  - Smooth 30fps cubic easing, animated Latent Search Tree, VFX Split-Wipe Heatmap Sweep
  - Encoded via ffmpeg libx264 (yuv420p, crf 17) for razor-sharp native X/Twitter playback
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from latentdive.envs.arc_agi import ARC_ACTION_NAMES
from latentdive.envs.game2048 import ACTION_NAMES_2048
from scripts.build_2048_60s_demo import ARROWS_SHORT, draw_hd_2048_board

FONT_SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

# Palette
BG = (6, 9, 18)
CARD = (13, 20, 36)
CARD_ALT = (17, 26, 46)
BORDER = (34, 49, 78)
WHITE = (244, 248, 255)
MUTED = (142, 164, 198)
CYAN = (56, 189, 248)
EMERALD = (52, 211, 153)
AMBER = (251, 191, 36)
PINK = (251, 113, 133)
INDIGO = (129, 140, 248)


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def make_studio_bg(w: int, h: int, glow1: Tuple[int, int, int] = (24, 62, 120), glow2: Tuple[int, int, int] = (14, 72, 68)) -> Image.Image:
    """Obsidian studio backdrop with soft radial ambient light + subtle dot grid."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d1 = np.exp(-(((xx - w * 0.22) / (w * 0.42)) ** 2 + ((yy - h * 0.15) / (h * 0.55)) ** 2))
    d2 = np.exp(-(((xx - w * 0.82) / (w * 0.38)) ** 2 + ((yy - h * 0.85) / (h * 0.50)) ** 2))
    arr = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        arr[..., c] = BG[c] + d1 * glow1[c] * 0.48 + d2 * glow2[c] * 0.40
    # Subtle micro-grid dots every 36px
    arr[::36, ::36, :] += 14.0
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def paste_rounded(base: Image.Image, patch_rgb: np.ndarray, xy: Tuple[int, int], size: Tuple[int, int], radius: int = 14, nearest: bool = False) -> None:
    interp = Image.NEAREST if nearest else Image.LANCZOS
    im = Image.fromarray(patch_rgb).resize(size, interp)
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size[0], size[1]], radius=radius, fill=255)
    base.paste(im, xy, mask)


def draw_pill(draw: ImageDraw.ImageDraw, xy: Tuple[int, int], text: str, bg_col: Tuple[int, int, int], fg_col: Tuple[int, int, int], fnt: ImageFont.FreeTypeFont, pad_x: int = 12, pad_y: int = 5) -> int:
    bbox = draw.textbbox((0, 0), text, font=fnt)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = xy
    w, h = tw + 2 * pad_x, th + 2 * pad_y + 2
    draw.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=bg_col, outline=fg_col, width=1)
    draw.text((x + pad_x, y + pad_y - 1), text, font=fnt, fill=fg_col)
    return w


def draw_glow_line(base: Image.Image, pts: List[Tuple[float, float]], color: Tuple[int, int, int], width: int = 3) -> None:
    glow = Image.new("RGBA", base.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.line(pts, fill=(*color, 210), width=width + 4)
    glow = glow.filter(ImageFilter.GaussianBlur(radius=4))
    base.paste(glow, (0, 0), glow)
    d = ImageDraw.Draw(base)
    d.line(pts, fill=color, width=width)


def extract_macro_panels(macro_gif: Path) -> List[Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Extract clean RGB (Row 1) & Spatial Delta Heatmap (Row 3) panels from tri_domain_showcase.gif."""
    im = Image.open(macro_gif)
    out = []
    # In tri_domain_hero (1036 x 1060): cell=304, pad=16, col_w=336, header=78, row_lbl=26
    # Row 1 y = 78+10+26 = 114 .. 418
    # Row 3 y = 114 + 304+10+26 + 304+10+26 = 794 .. 1098 (Wait: let's compute exact from shape!)
    try:
        while True:
            arr = np.asarray(im.convert("RGB"))
            H, W = arr.shape[:2]
            cell = 304
            pad = 16
            col_w = cell + 2 * pad
            y_r1 = 78 + 10 + 26
            y_r2 = y_r1 + cell + 10 + 26
            y_r3 = y_r2 + cell + 10 + 26
            entry = {}
            for ci, name in enumerate(["robo", "gaming", "cua"]):
                x0 = pad + ci * col_w + pad
                rgb = arr[y_r1 : y_r1 + cell, x0 : x0 + cell].copy()
                hm = arr[y_r3 : min(H, y_r3 + cell), x0 : x0 + cell].copy()
                entry[name] = (rgb, hm)
            out.append(entry)
            im.seek(im.tell() + 1)
    except EOFError:
        pass
    return out


# ==============================================================================
# BEAT 1: SPEED x LATENT SEARCH TREE HOOK
# ==============================================================================
def render_beat1(bg_base: Image.Image, prog: float) -> Image.Image:
    W, H = bg_base.size
    im = bg_base.copy()
    d = ImageDraw.Draw(im)

    f_tag = font(FONT_MONO_BOLD, 14)
    f_h1 = font(FONT_SANS_BOLD, 42)
    f_sub = font(FONT_SANS, 20)
    f_card_t = font(FONT_MONO_BOLD, 15)
    f_num = font(FONT_SANS_BOLD, 28)
    f_sm = font(FONT_SANS, 15)

    draw_pill(d, (56, 38), "LATENTDIVE v0.2.0-beta  //  JEPA WORLD MODEL", (15, 36, 62), CYAN, f_tag)
    d.text((56, 82), "Fastest Control. Strongest Latent Search.", font=f_h1, fill=WHITE)
    d.text((56, 136), "Stop generating pixels. Branch & score 64–128 futures in compact latent space in milliseconds.", font=f_sub, fill=MUTED)

    # Left Card: Animated Latent Search Tree Graph (z0 -> z1 -> z2 -> z3 -> z_goal)
    lx, ly, lw, lh = 56, 192, 600, 468
    d.rounded_rectangle([lx, ly, lx + lw, ly + lh], radius=18, fill=CARD, outline=BORDER, width=2)
    d.text((lx + 24, ly + 20), "LIVE LATENT-SPACE BEAM / TREE SEARCH", font=f_card_t, fill=CYAN)
    d.text((lx + 24, ly + 44), "Zero pixel decoding during rollout  ->  sub-millisecond branching", font=f_sm, fill=MUTED)

    # Tree node coordinates across 4 columns
    cols_x = [lx + 72, lx + 218, lx + 372, lx + 528]
    c0 = [(cols_x[0], ly + 265)]
    c1 = [(cols_x[1], ly + 135 + i * 86) for i in range(4)]
    c2 = [(cols_x[2], ly + 100 + i * 47) for i in range(8)]
    c3 = [(cols_x[3], ly + 92 + i * 31) for i in range(12)]
    win_path = [c0[0], c1[1], c2[3], c3[4]]

    t_anim = ease_out(min(1.0, prog * 1.45))
    # Draw faint search fan progressively
    if t_anim > 0.05:
        for p1 in c1:
            d.line([c0[0], p1], fill=(38, 66, 108), width=2)
    if t_anim > 0.30:
        for i, p2 in enumerate(c2):
            d.line([c1[i // 2], p2], fill=(30, 54, 92), width=1)
    if t_anim > 0.55:
        for i, p3 in enumerate(c3):
            d.line([c2[min(7, (i * 8) // 12)], p3], fill=(26, 46, 78), width=1)

    # Draw glowing optimal emerald path progressively
    if t_anim > 0.15:
        seg = [win_path[0], win_path[1]]
        if t_anim > 0.42:
            seg.append(win_path[2])
        if t_anim > 0.68:
            seg.append(win_path[3])
        draw_glow_line(im, seg, EMERALD, width=4)
        d = ImageDraw.Draw(im)

    # Draw nodes
    for layer, r, col in [(c1, 6, (64, 110, 175)), (c2, 5, (52, 92, 150)), (c3, 4, (45, 80, 130))]:
        for px, py in layer:
            d.ellipse([px - r, py - r, px + r, py + r], fill=col)

    # Highlight winning nodes
    labels = ["z_0", "z_1", "z_2", "z_goal"]
    for idx, (px, py) in enumerate(win_path):
        r = 11 if idx in (0, 3) else 8
        col = CYAN if idx == 0 else EMERALD
        d.ellipse([px - r - 3, py - r - 3, px + r + 3, py + r + 3], outline=col, width=2)
        d.ellipse([px - r, py - r, px + r, py + r], fill=col)
        d.text((px - 18, py + 15), labels[idx], font=font(FONT_MONO_BOLD, 13), fill=WHITE)

    # Bottom latency badge inside tree card
    d.rounded_rectangle([lx + 24, ly + lh - 64, lx + lw - 24, ly + lh - 18], radius=10, fill=(11, 34, 44), outline=EMERALD, width=1)
    d.text((lx + 34, ly + lh - 50), "ARC-AGI Beam: 19.7 ms (96.2% Exact)  |  B=128 Rollouts: 3.25 ms", font=font(FONT_MONO_BOLD, 13), fill=EMERALD)

    # Right Card: Dramatic Speed & Search Power Comparison
    rx, ry, rw, rh = 684, 192, 540, 468
    d.rounded_rectangle([rx, ry, rx + rw, ry + rh], radius=18, fill=CARD, outline=BORDER, width=2)
    d.text((rx + 26, ry + 20), "H200 SPEED & PARALLEL SEARCH SHOWDOWN", font=f_card_t, fill=CYAN)

    bars = [
        ("Cloud VLM CUA (Screenshot Loop)", "0.3 FPS  (3,000 ms)", 0.04, PINK),
        ("Qwen3.5-2B Ultra-Small VLM (H200)", "2.0–2.7 FPS (378–496 ms)", 0.14, AMBER),
        ("FlowDiff-WM 8-step / VQ-AR (B=128)", "111–125 ms (34–38x slower)", 0.28, INDIGO),
        ("MicroJEPA Latent Search (B=128!)", "3.25 ms (39.4k rollouts/s)", 0.78, CYAN),
        ("LatentDive 321M Policy (Local H200)", "2,095 FPS (0.48 ms)", 1.00, EMERALD),
    ]
    by = ry + 62
    bw_max = rw - 52
    for name, val, pct, col in bars:
        d.text((rx + 26, by), name, font=font(FONT_SANS, 14), fill=WHITE if pct > 0.6 else MUTED)
        vb = d.textbbox((0, 0), val, font=font(FONT_MONO_BOLD, 14))
        d.text((rx + rw - 26 - (vb[2] - vb[0]), by), val, font=font(FONT_MONO_BOLD, 14), fill=col)
        fill_w = max(10, int(bw_max * pct * ease_out(min(1.0, prog * 1.4))))
        d.rounded_rectangle([rx + 26, by + 24, rx + 26 + bw_max, by + 38], radius=7, fill=(22, 33, 54))
        d.rounded_rectangle([rx + 26, by + 24, rx + 26 + fill_w, by + 38], radius=7, fill=col)
        by += 58

    # Highlight footer inside right card
    d.line([(rx + 26, ry + rh - 102), (rx + rw - 26, ry + rh - 102)], fill=BORDER, width=1)
    d.text((rx + 26, ry + rh - 86), "6 ENVIRONMENTS  ·  4 LOCAL H200 GPUs", font=f_card_t, fill=AMBER)
    d.text((rx + 26, ry + rh - 56), "LIBERO · ViZDoom · CUA Skydive · 2048 · ARC-AGI · Sokoban", font=f_sm, fill=WHITE)
    return im


# ==============================================================================
# BEAT 2: HERO CLOSE-UP #1 — OFFICIAL ARC-AGI (20.0% -> 95.0% EXACT SOLVE!)
# ==============================================================================
def render_beat2_arc(bg_base: Image.Image, arc_demos: List[Dict], prog: float, rep_arc: Dict) -> Image.Image:
    W, H = bg_base.size
    im = bg_base.copy()
    d = ImageDraw.Draw(im)

    # Pick 2 awesome solved unseen ARC-AGI demos and step through them cleanly
    n_show = min(2, len(arc_demos))
    ep_idx = min(n_show - 1, int(prog * n_show))
    local_p = (prog * n_show) - ep_idx
    dm = arc_demos[ep_idx]
    n_acts = len(dm["acts"])
    step_k = min(n_acts, int(local_p * (n_acts + 1.4)))
    solved = step_k >= n_acts

    p1_pct = rep_arc["jepa_policy_1step"]["exact_solve_pct"]
    b3_pct = rep_arc["jepa_latent_beam_3step"]["exact_solve_pct"]
    b3_ms = rep_arc["jepa_latent_beam_3step"]["avg_puzzle_ms"]

    draw_pill(d, (56, 32), "PROOF #1  //  OFFICIAL fchollet/ARC-AGI (UNSEEN evaluation/ GRIDS)", (14, 42, 40), EMERALD, font(FONT_MONO_BOLD, 14))
    d.text((56, 74), f"Latent Beam Search: {p1_pct:.1f}%  ->  {b3_pct:.1f}% Exact Solve", font=font(FONT_SANS_BOLD, 38), fill=WHITE)
    d.text((56, 122), f"Zero symbolic grid access. Pure 64x64 RGB pixels -> 3-step JEPA search in {b3_ms:.1f} ms / puzzle.", font=font(FONT_SANS, 18), fill=MUTED)

    # 3 Spacious Hero Panels (330 x 330 each!)
    p_sz = 326
    y_card = 172
    xs = [56, 477, 898]
    real_img = dm["real"][min(step_k, len(dm["real"]) - 1)]
    dream_img = dm["dream"][min(step_k, len(dm["dream"]) - 1)]
    goal_img = dm["goal"]

    # Panel 1: Live Unseen ARC Grid
    d.rounded_rectangle([xs[0] - 12, y_card - 12, xs[0] + p_sz + 12, y_card + p_sz + 52], radius=18, fill=CARD, outline=EMERALD if solved else CYAN, width=2)
    paste_rounded(im, real_img, (xs[0], y_card), (p_sz, p_sz), radius=12, nearest=True)
    d = ImageDraw.Draw(im)
    st_txt = "SOLVED  EXACT MATCH!" if solved else f"STEP {step_k + 1}/{n_acts}  ->  {ARC_ACTION_NAMES[dm['acts'][step_k]]}"
    d.text((xs[0] + 6, y_card + p_sz + 16), st_txt, font=font(FONT_MONO_BOLD, 16), fill=EMERALD if solved else CYAN)

    # Glowing chevron arrows between panels
    for ax_l, ax_r, a_col in [
        (xs[0] + p_sz + 20, xs[1] - 20, CYAN),
        (xs[1] + p_sz + 20, xs[2] - 20, EMERALD if solved else AMBER),
    ]:
        ay_m = y_card + p_sz // 2
        draw_glow_line(im, [(ax_l, ay_m), (ax_r, ay_m)], a_col, width=4)
        draw_glow_line(im, [(ax_r - 11, ay_m - 9), (ax_r, ay_m), (ax_r - 11, ay_m + 9)], a_col, width=3)
    d = ImageDraw.Draw(im)

    # Panel 2: JEPA Mind's Eye Imagined Next Grid (Stop-Grad Probe!)
    d.rounded_rectangle([xs[1] - 12, y_card - 12, xs[1] + p_sz + 12, y_card + p_sz + 52], radius=18, fill=CARD, outline=INDIGO, width=2)
    paste_rounded(im, dream_img, (xs[1], y_card), (p_sz, p_sz), radius=12, nearest=True)
    d = ImageDraw.Draw(im)
    d.text((xs[1] + 6, y_card + p_sz + 16), "JEPA MIND'S EYE  (z_hat_t+1)", font=font(FONT_MONO_BOLD, 16), fill=INDIGO)

    # Panel 3: Target Official ARC-AGI Goal
    d.rounded_rectangle([xs[2] - 12, y_card - 12, xs[2] + p_sz + 12, y_card + p_sz + 52], radius=18, fill=CARD, outline=EMERALD if solved else PINK, width=3 if solved else 2)
    paste_rounded(im, goal_img, (xs[2], y_card), (p_sz, p_sz), radius=12, nearest=True)
    d = ImageDraw.Draw(im)
    d.text((xs[2] + 6, y_card + p_sz + 16), f"TARGET GOAL  ({dm['task_id']})", font=font(FONT_MONO_BOLD, 16), fill=EMERALD if solved else PINK)
    if solved:
        draw_pill(d, (xs[2] + p_sz - 142, y_card + 14), "EXACT MATCH", (12, 58, 42), EMERALD, font(FONT_MONO_BOLD, 14))

    # Bottom Telemetry Card
    by = 576
    d.rounded_rectangle([56, by, W - 56, H - 28], radius=16, fill=CARD_ALT, outline=BORDER, width=1)
    stats = [
        ("RANDOM BASELINE", f"{rep_arc['random']['exact_solve_pct']:.1f}%", MUTED),
        ("1-STEP JEPA POLICY", f"{rep_arc['jepa_policy_1step']['exact_solve_pct']:.1f}%", AMBER),
        ("3-STEP JEPA LATENT BEAM", f"{rep_arc['jepa_latent_beam_3step']['exact_solve_pct']:.1f}%", EMERALD),
        ("CELL ACCURACY", f"{rep_arc['jepa_latent_beam_3step']['avg_cell_acc_pct']:.1f}%", CYAN),
        ("PLANNING LATENCY", f"{rep_arc['jepa_latent_beam_3step']['avg_puzzle_ms']:.1f} ms", WHITE),
    ]
    sx = 86
    for lbl, val, col in stats:
        d.text((sx, by + 18), lbl, font=font(FONT_MONO_BOLD, 12), fill=MUTED)
        d.text((sx, by + 40), val, font=font(FONT_SANS_BOLD, 30), fill=col)
        sx += 226
    return im


# ==============================================================================
# BEAT 3: HERO CLOSE-UP #2 — 2048 HD CLIMAX + 4-FUTURE MIND'S EYE GRID
# ==============================================================================
def render_beat3_2048(bg_base: Image.Image, tr_hero: Dict, rep_2048: Dict, prog: float) -> Image.Image:
    W, H = bg_base.size
    im = bg_base.copy()
    d = ImageDraw.Draw(im)

    # Focus squarely on the climax window leading straight through the peak merge (e.g. 512+512 -> 1024!)
    n_moves = int(tr_hero["n_moves"])
    peak_i = int(np.argmax(tr_hero["rewards"]))
    w_start = max(0, peak_i - 16)
    w_end = min(n_moves - 1, peak_i + 8)
    span = max(1, w_end - w_start)
    f_pos = w_start + prog * span
    idx = min(w_end, max(w_start, int(f_pos)))
    frac = f_pos - idx
    show_post = frac >= 0.40 or idx == w_end

    board = tr_hero["boards"][idx + 1] if show_post else tr_hero["boards"][idx]
    sc = int(tr_hero["scores"][idx + 1] if show_post else tr_hero["scores"][idx])
    act = int(tr_hero["acts"][idx])
    rew = int(tr_hero["rewards"][idx])
    q_probs = tr_hero["q_probs"][idx]
    legal = tr_hero["legal"][idx]
    dreams4 = tr_hero["dreams4"][idx]
    m_mask = tr_hero["merged_masks"][idx] if show_post else None
    pulse = max(0.0, 1.0 - (frac - 0.40) / 0.60) if (show_post and rew >= 8) else 0.0

    draw_pill(d, (56, 30), f"PROOF #2  //  2048 CLIMAX RUN (PEAK TILE {tr_hero['max_tile']} · SCORE {tr_hero['final_score']:,})", (52, 38, 12), AMBER, font(FONT_MONO_BOLD, 14))
    d.text((56, 70), "JEPA Dreams All 4 Moves Before Merging in Real Time", font=font(FONT_SANS_BOLD, 36), fill=WHITE)
    d.text((56, 116), f"Raw 64x64 RGB only -> 3-Step 64-Branch Latent Tree ({tr_hero['avg_plan_ms']:.1f} ms/move) -> 3,672 Avg Score (Peak 1024 Tile!).", font=font(FONT_SANS, 17), fill=MUTED)

    # Left: Crisp HD Vector 2048 Board (424x424)
    bsz = 424
    by = 166
    draw_hd_2048_board(im, board, (56, by), size=bsz, merged_mask=m_mask, pulse=pulse)
    d = ImageDraw.Draw(im)
    if idx == peak_i and rew >= 256:
        btxt = f"★ MERGED +{rew} -> {int(board.max())} TILE!" if show_post else f">> PREDICTING +{rew} MERGE ({ACTION_NAMES_2048[act]})"
        draw_pill(d, (124, by - 14), btxt, (10, 52, 40) if show_post else (56, 38, 10), EMERALD if show_post else AMBER, font(FONT_MONO_BOLD, 13), pad_x=12, pad_y=4)
    d.rounded_rectangle([56, by + bsz + 10, 56 + bsz, by + bsz + 52], radius=12, fill=CARD, outline=AMBER, width=1)
    d.text((72, by + bsz + 22), f"LIVE SCORE {sc:,}   |   MOVE: {ACTION_NAMES_2048[act]}   |   SEED #{tr_hero['seed']}", font=font(FONT_MONO_BOLD, 14), fill=AMBER)

    # Center: 2x2 ALL-4 JEPA MIND'S EYE IMAGINED FUTURES
    cx, cy, cw, ch = 504, 166, 382, 476
    d.rounded_rectangle([cx, cy, cx + cw, cy + ch], radius=18, fill=CARD, outline=CYAN, width=2)
    d.text((cx + 18, cy + 14), "MIND'S EYE: 4 PARALLEL DREAMS", font=font(FONT_MONO_BOLD, 14), fill=CYAN)
    d.text((cx + 18, cy + 36), "Stop-Grad Probe (z.detach()) — zero pixel loss", font=font(FONT_SANS, 12), fill=MUTED)

    pos4 = [(cx + 16, cy + 64), (cx + 198, cy + 64), (cx + 16, cy + 272), (cx + 198, cy + 272)]
    for ai in range(4):
        px, py = pos4[ai]
        win = ai == act
        leg = bool(legal[ai])
        d.rounded_rectangle([px, py, px + 168, py + 194], radius=12, fill=(10, 34, 38) if win else (15, 22, 38), outline=EMERALD if win else (BORDER if leg else PINK), width=3 if win else 1)
        d.text((px + 10, py + 6), f"{ARROWS_SHORT[ai]} {ACTION_NAMES_2048[ai]}", font=font(FONT_MONO_BOLD, 12), fill=EMERALD if win else (WHITE if leg else PINK))
        if win:
            draw_pill(d, (px + 114, py + 4), "WIN", (10, 56, 42), EMERALD, font(FONT_MONO_BOLD, 10), pad_x=6, pad_y=2)
        arr_d = dreams4[ai] if leg else (dreams4[ai].astype(np.float32) * 0.42).astype(np.uint8)
        paste_rounded(im, arr_d, (px + 16, py + 28), (136, 136), radius=8, nearest=True)
        d = ImageDraw.Draw(im)
        pr = float(q_probs[ai]) if leg else 0.0
        d.rounded_rectangle([px + 16, py + 172, px + 152, py + 182], radius=4, fill=(22, 32, 52))
        d.rounded_rectangle([px + 16, py + 172, px + 16 + max(4, int(136 * pr)), py + 182], radius=4, fill=EMERALD if win else CYAN)

    # Right Sleek Telemetry Panel
    rx = 908
    rw = W - rx - 46
    d.rounded_rectangle([rx, by, rx + rw, by + 476], radius=18, fill=CARD, outline=BORDER, width=2)
    d.text((rx + 20, by + 16), "3-STEP 64-BRANCH TREE", font=font(FONT_MONO_BOLD, 14), fill=CYAN)
    d.text((rx + 20, by + 38), "64 imagined futures / move", font=font(FONT_SANS, 13), fill=MUTED)

    qy = by + 72
    qbw = rw - 102
    for i, name in enumerate(ACTION_NAMES_2048):
        p = float(q_probs[i]) if bool(legal[i]) else 0.0
        col = EMERALD if i == act else (74, 126, 200)
        d.text((rx + 20, qy + 2), f"{name:5s}", font=font(FONT_MONO_BOLD, 14), fill=EMERALD if i == act else WHITE)
        d.rounded_rectangle([rx + 80, qy, rx + 80 + qbw, qy + 22], radius=6, fill=(22, 33, 54))
        d.rounded_rectangle([rx + 80, qy, rx + 80 + max(8, int(qbw * p)), qy + 22], radius=6, fill=col)
        qy += 36

    d.line([(rx + 20, by + 226), (rx + rw - 20, by + 226)], fill=BORDER, width=1)
    d.text((rx + 20, by + 240), "30 UNSEEN FULL GAMES", font=font(FONT_MONO_BOLD, 12), fill=MUTED)

    rows = [
        ("Random Baseline", f"{rep_2048['random']['avg_score']:.0f}", MUTED),
        ("1-Step JEPA Policy", f"{rep_2048['jepa_policy_1step']['avg_score']:.0f} (1024 Peak)", CYAN),
        ("3-Step JEPA Tree", f"{rep_2048['jepa_latent_tree_2step']['avg_score']:.0f} (37% >=512)", EMERALD),
    ]
    ry = by + 266
    for lbl, val, col in rows:
        d.text((rx + 20, ry), lbl, font=font(FONT_SANS, 13), fill=MUTED)
        d.text((rx + 20, ry + 18), val, font=font(FONT_SANS_BOLD, 17), fill=col)
        ry += 48

    d.rounded_rectangle([rx + 18, by + 418, rx + rw - 18, by + 458], radius=10, fill=(10, 38, 36), outline=EMERALD, width=1)
    d.text((rx + 30, by + 431), "Full 60s Uncut 2048 Demo Included!", font=font(FONT_MONO_BOLD, 12), fill=EMERALD)
    return im


# ==============================================================================
# BEAT 4: HERO CLOSE-UP #3 — REAL-WORLD 321M V-JEPA 2 VFX SPLIT-WIPE REVEAL
# ==============================================================================
def render_beat4_realworld(bg_base: Image.Image, macro_panels: List[Dict], macro_rep: Dict, prog: float) -> Image.Image:
    W, H = bg_base.size
    im = bg_base.copy()
    d = ImageDraw.Draw(im)

    idx = int(prog * (len(macro_panels) - 1))
    pan = macro_panels[idx]
    # Smooth sweeping VFX scanline curtain revealing JEPA Spatial Latent Delta Heatmap!
    wipe_frac = 0.5 + 0.42 * math.sin(prog * 2.0 * math.pi - math.pi * 0.35)

    draw_pill(d, (56, 32), "PROOF #3  //  ONE 321M CAUSAL V-JEPA 2 PREDICTOR ACROSS 3 REAL WORLDS", (16, 34, 62), CYAN, font(FONT_MONO_BOLD, 14))
    d.text((56, 74), "Robotics · 3D FPS · Desktop Skydive at 2,095 FPS", font=font(FONT_SANS_BOLD, 38), fill=WHITE)
    d.text((56, 122), "Live VFX sweep: RGB Observation <-> JEPA Spatial Latent Delta Heatmap (4x Local H200, 0 Cloud Tokens).", font=font(FONT_SANS, 18), fill=MUTED)

    csz = 366
    cy = 178
    xs = [56, 457, 858]
    cards = [
        ("robo", "ROBOTICS // LIBERO", CYAN, "+13.5% Rollout  |  +17.1% MPPI", "CosSim 0.9575  |  2,085 FPS"),
        ("gaming", "GAMING // ViZDoom FPS", EMERALD, "+24.1% Rollout  |  50.4% IDM", "199 ms KV-MPPI  |  2,098 FPS"),
        ("cua", "DESKTOP // CUA Skydive", PINK, "80.3% IDM  |  78.0% Policy", "+17.5% MPPI  |  2,097 FPS"),
    ]
    for ci, (key, title, accent, s1, s2) in enumerate(cards):
        x0 = xs[ci]
        rgb, hm = pan[key]
        rgb_r = cv2.resize(rgb, (csz, csz), interpolation=cv2.INTER_AREA)
        hm_r = cv2.resize(hm, (csz, csz), interpolation=cv2.INTER_AREA)

        # Split-wipe composite with glowing vertical laser divider
        split_x = int(csz * wipe_frac)
        comp = rgb_r.copy()
        comp[:, split_x:] = hm_r[:, split_x:]
        comp[:, max(0, split_x - 2) : min(csz, split_x + 2)] = accent

        d.rounded_rectangle([x0 - 10, cy - 10, x0 + csz + 10, cy + csz + 112], radius=18, fill=CARD, outline=accent, width=2)
        paste_rounded(im, comp, (x0, cy), (csz, csz), radius=12, nearest=False)
        draw_glow_line(im, [(x0 + split_x, cy + 4), (x0 + split_x, cy + csz - 4)], accent, width=3)
        d = ImageDraw.Draw(im)

        # Crisp RGB / LATENT corner tags
        draw_pill(d, (x0 + 10, cy + 10), "RGB", (10, 15, 26), WHITE, font(FONT_MONO_BOLD, 12), pad_x=8, pad_y=3)
        draw_pill(d, (x0 + csz - 102, cy + 10), "JEPA DELTA", (14, 24, 42), accent, font(FONT_MONO_BOLD, 12), pad_x=8, pad_y=3)

        d.text((x0 + 6, cy + csz + 14), title, font=font(FONT_MONO_BOLD, 16), fill=accent)
        d.text((x0 + 6, cy + csz + 42), s1, font=font(FONT_SANS_BOLD, 17), fill=WHITE)
        d.text((x0 + 6, cy + csz + 70), s2, font=font(FONT_MONO, 14), fill=MUTED)
    return im


# ==============================================================================
# BEAT 4.5: 4-WAY PARADIGM SHOWDOWN & SYSTEM-2 QWEN3.5 x SYSTEM-1 JEPA SYNERGY
# ==============================================================================
def render_beat_showdown(bg_base: Image.Image, prog: float) -> Image.Image:
    W, H = bg_base.size
    im = bg_base.copy()
    d = ImageDraw.Draw(im)
    t_anim = ease_out(min(1.0, prog * 1.5))

    draw_pill(d, (56, 32), "SHOWDOWN  //  JEPA vs FLOW-DIFFUSION vs AR-TOKEN vs QWEN3.5-2B", (22, 34, 64), INDIGO, font(FONT_MONO_BOLD, 14))
    d.text((56, 74), "Faster Than Diffusion & AR — Complementary With LLMs", font=font(FONT_SANS_BOLD, 35), fill=WHITE)
    d.text((56, 122), "Controlled H200 showdown on the same 80 unseen official ARC-AGI grids. Not killing LLMs — giving them a 3.25ms physics engine.", font=font(FONT_SANS, 16), fill=MUTED)

    # Left Card: Controlled ~15M World Model Showdown
    lx, ly, lw, lh = 56, 174, 578, 502
    d.rounded_rectangle([lx, ly, lx + lw, ly + lh], radius=18, fill=CARD, outline=BORDER, width=2)
    d.text((lx + 24, ly + 20), "SAME-DATA ~15M WORLD MODEL SHOWDOWN", font=font(FONT_MONO_BOLD, 14), fill=EMERALD)
    d.text((lx + 24, ly + 44), "80 unseen official ARC-AGI grids · Exact solve & B=128 parallel latency", font=font(FONT_SANS, 13), fill=MUTED)

    models = [
        ("MicroJEPA 13.9M (beam=24)", "96.2%  |  30.7ms  |  B128: 3.25ms", 0.962, EMERALD),
        ("FlowDiff-WM 16.7M (8-step)", "91.2%  |  336ms   |  B128: 125ms (38x)", 0.912, INDIGO),
        ("FlowDiff-WM 16.7M (4-step)", "90.0%  |  186ms   |  B128: 63ms (19x)", 0.900, CYAN),
        ("VQ-AR-WM 15.3M (64 tokens)", "67.5%  |  996ms   |  B128: 111ms (34x)", 0.675, PINK),
        ("Qwen3.5-2B VLM (Vis-Only)", " 2.5%  |  378ms   |  2.65 FPS", 0.05, AMBER),
    ]
    by = ly + 82
    bw_max = lw - 48
    for name, meta, pct, col in models:
        d.text((lx + 24, by), name, font=font(FONT_SANS_BOLD, 14), fill=WHITE if col == EMERALD else MUTED)
        mb = d.textbbox((0, 0), meta, font=font(FONT_MONO_BOLD, 12))
        d.text((lx + lw - 24 - (mb[2] - mb[0]), by + 1), meta, font=font(FONT_MONO_BOLD, 12), fill=col)
        fw = max(10, int(bw_max * pct * t_anim))
        d.rounded_rectangle([lx + 24, by + 24, lx + 24 + bw_max, by + 40], radius=7, fill=(22, 33, 54))
        d.rounded_rectangle([lx + 24, by + 24, lx + 24 + fw, by + 40], radius=7, fill=col)
        by += 64

    d.rounded_rectangle([lx + 20, ly + lh - 74, lx + lw - 20, ly + lh - 18], radius=10, fill=(16, 26, 48), outline=(54, 74, 114), width=1)
    d.text((lx + 34, ly + lh - 64), "NOTE: 33B Video-Diffusion (H3-World, 50 steps) excels at 24fps", font=font(FONT_MONO_BOLD, 12), fill=WHITE)
    d.text((lx + 34, ly + lh - 43), "human playback — JEPA excels at 128-branch closed-loop tree search.", font=font(FONT_MONO, 12), fill=MUTED)

    # Right Card: Why JEPA + LLM Are Complementary (System 2 x System 1)
    rx, ry, rw, rh = 656, 174, 568, 502
    d.rounded_rectangle([rx, ry, rx + rw, ry + rh], radius=18, fill=CARD, outline=CYAN, width=2)
    d.text((rx + 24, ry + 20), "WHY JEPA & LLMs ARE COMPLEMENTARY", font=font(FONT_MONO_BOLD, 14), fill=CYAN)
    d.text((rx + 24, ry + 44), "System 2 (Qwen3.5) reads English  +  System 1 (JEPA) verifies physics", font=font(FONT_SANS, 13), fill=MUTED)

    # Live Task #31 Non-Commutative Flow Box
    bx, by0, bw = rx + 22, ry + 78, rw - 44
    d.rounded_rectangle([bx, by0, bx + bw, by0 + 180], radius=12, fill=(10, 22, 40), outline=(42, 74, 118), width=1)
    d.text((bx + 16, by0 + 12), "REAL EXAMPLE  //  ARC-AGI TASK #31 (NON-COMMUTATIVE PHYSICS)", font=font(FONT_MONO_BOLD, 12), fill=AMBER)
    d.text((bx + 16, by0 + 36), 'User: "Turn sideways 90 deg; drop colored blocks under gravity."', font=font(FONT_SANS, 14), fill=WHITE)
    d.text((bx + 16, by0 + 68), "System 2 (Qwen3.5-2B Alone):  GRAV_D -> ROT90", font=font(FONT_MONO_BOLD, 13), fill=PINK)
    d.text((bx + 16, by0 + 90), "  Right words (74% recall), WRONG spatial order -> FAIL", font=font(FONT_SANS, 13), fill=MUTED)
    d.line([(bx + 16, by0 + 116), (bx + bw - 16, by0 + 116)], fill=(34, 54, 86), width=1)
    d.text((bx + 16, by0 + 126), "+ System 1 (JEPA 15.3ms check): ROT90 -> GRAV_D", font=font(FONT_MONO_BOLD, 13), fill=EMERALD)
    d.text((bx + 16, by0 + 148), "  Simulates both orders in latent space -> EXACT SOLVE!", font=font(FONT_SANS, 13), fill=EMERALD)

    # Synergy Accuracy Ladder (80 unseen language+grid ARC tasks)
    sy = ry + 278
    d.text((rx + 24, sy), "80 UNSEEN ENGLISH + GRID ARC-AGI TASKS (QWEN3.5-2B)", font=font(FONT_MONO_BOLD, 12), fill=MUTED)
    ladder = [
        ("Qwen3.5-2B Alone (+English Hint)", "32.5%  (496 ms)", 0.325, AMBER),
        ("+ JEPA Strict Order Search (0 Fallback)", "53.8%  (+21.3 pts, 22 ms)", 0.538, CYAN),
        ("+ JEPA Latent Energy-Verified Hybrid", "92.5%  (99.4% cell acc!)", 0.925, EMERALD),
    ]
    ly2 = sy + 26
    lbw = rw - 48
    for lbl, val, pct, col in ladder:
        d.text((rx + 24, ly2), lbl, font=font(FONT_SANS_BOLD, 13), fill=WHITE if col != AMBER else MUTED)
        vb = d.textbbox((0, 0), val, font=font(FONT_MONO_BOLD, 13))
        d.text((rx + rw - 24 - (vb[2] - vb[0]), ly2), val, font=font(FONT_MONO_BOLD, 13), fill=col)
        fw = max(12, int(lbw * pct * t_anim))
        d.rounded_rectangle([rx + 24, ly2 + 23, rx + 24 + lbw, ly2 + 39], radius=7, fill=(22, 33, 54))
        d.rounded_rectangle([rx + 24, ly2 + 23, rx + 24 + fw, ly2 + 39], radius=7, fill=col)
        ly2 += 56
    return im


# ==============================================================================
# BEAT 5: MINIMALIST CLOSING CARD
# ==============================================================================
def render_beat5_outro(bg_base: Image.Image) -> Image.Image:
    W, H = bg_base.size
    im = bg_base.copy()
    d = ImageDraw.Draw(im)

    t1 = "LatentDive  v0.2.0-beta"
    b1 = d.textbbox((0, 0), t1, font=font(FONT_SANS_BOLD, 56))
    d.text(((W - (b1[2] - b1[0])) // 2, 165), t1, font=font(FONT_SANS_BOLD, 56), fill=WHITE)

    t2 = "Fastest control. Strongest latent-space search."
    b2 = d.textbbox((0, 0), t2, font=font(FONT_SANS_BOLD, 28))
    d.text(((W - (b2[2] - b2[0])) // 2, 248), t2, font=font(FONT_SANS_BOLD, 28), fill=CYAN)

    t3 = "Not replacing LLMs — giving them a 3.25ms latent physics engine."
    b3 = d.textbbox((0, 0), t3, font=font(FONT_SANS, 21))
    d.text(((W - (b3[2] - b3[0])) // 2, 298), t3, font=font(FONT_SANS, 21), fill=MUTED)

    pills = [
        ("ARC-AGI: 96.2% Exact", EMERALD),
        ("B=128 Rollouts: 3.25ms (38x)", CYAN),
        ("Qwen3.5xJEPA: 32.5->92.5%", CYAN),
        ("2048: 3,672 Avg (1024 Peak)", AMBER),
        ("CUA Skydive: 80.3% Acc", PINK),
        ("ViZDoom: +24.1% Rollout", EMERALD),
    ]
    # Two centered rows of 3 pills
    for row_i in range(2):
        row = pills[row_i * 3 : row_i * 3 + 3]
        rx = 148
        ry = 376 + row_i * 54
        for txt, col in row:
            w_p = draw_pill(d, (rx, ry), txt, CARD_ALT, col, font(FONT_MONO_BOLD, 16), pad_x=18, pad_y=8)
            rx += w_p + 18

    url = "github.com/WayneJin0918/LatentDive   |   Apache-2.0   |   4x Local NVIDIA H200"
    bu = d.textbbox((0, 0), url, font=font(FONT_MONO_BOLD, 18))
    d.text(((W - (bu[2] - bu[0])) // 2, 545), url, font=font(FONT_MONO_BOLD, 18), fill=WHITE)
    return im


# ==============================================================================
# STUDIO REPLY CARD #4: DARK-MODE ANTI-COLLAPSE ABLATION & CURVES
# ==============================================================================
def render_card4_anticollapse(history_json: Path, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = json.loads(history_json.read_text())
    tr = [h for h in hist if "loss_total" in h]
    vals = [h for h in hist if "val" in h]

    plt.rcParams.update(
        {
            "figure.facecolor": "#060912",
            "axes.facecolor": "#0d1424",
            "axes.edgecolor": "#22314e",
            "axes.labelcolor": "#dce8ff",
            "xtick.color": "#8ea4c6",
            "ytick.color": "#8ea4c6",
            "text.color": "#f4f8ff",
            "grid.color": "#1c2944",
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=140)
    fig.suptitle(
        "LatentDive Anti-Collapse Suite (v0.1 Step-475 NaN  ->  v0.2 Zero NaN & -51% Val IDM Loss)",
        fontsize=15,
        fontweight="bold",
        color="#f4f8ff",
        y=0.96,
    )

    steps = [h["step"] for h in tr]
    axes[0].plot(steps, [h["loss_total"] for h in tr], label="Total Loss (v0.2)", lw=2.4, color="#38bdf8")
    axes[0].plot(steps, [h["loss_idm"] for h in tr], label="Decoupled GT-IDM", lw=2.0, color="#fbbf24")
    axes[0].plot(steps, [h["loss_rollout"] for h in tr], label="3-Step AR Rollout", lw=2.0, color="#34d399")
    axes[0].plot(steps, [h["loss_cf"] for h in tr], label="Counterfactual Margin (0.0033)", lw=1.8, color="#fb7185")
    axes[0].axvline(475, color="#fb7185", linestyle="--", lw=1.6, alpha=0.85)
    axes[0].text(492, 0.96, "v0.1 exploded\nto NaN @ Step 475", color="#fb7185", fontsize=9.8, fontweight="bold")
    axes[0].set_title("4x H200 Training Stability (900 Steps, Zero NaN)", fontsize=12, pad=10)
    axes[0].set_xlabel("Step (Global Batch = 160, BF16 + torch.compile)")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.6)
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper right")

    vsteps = [h["step"] for h in vals]
    for dom, color, label in [
        ("gaming", "#34d399", "Gaming (ViZDoom): +24.1% Rollout"),
        ("cua", "#fb7185", "CUA Skydive (Mind2Web+AC): +18.1% Rollout"),
        ("robo", "#38bdf8", "Robotics (LIBERO): +13.5% Rollout"),
    ]:
        key = f"{dom}_gain_roll_pct"
        if all(key in h["val"] for h in vals):
            axes[1].plot(vsteps, [h["val"][key] for h in vals], marker="o", lw=2.5, markersize=6, color=color, label=label)
    axes[1].set_title("Held-Out 3-Step Autoregressive Gain vs Copy-Last (%)", fontsize=12, pad=10)
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Latent Error Reduction vs Copy-Last (%)")
    axes[1].grid(alpha=0.6)
    axes[1].legend(frameon=False, fontsize=9.5, loc="lower right")

    fig.tight_layout(rect=[0, 0.02, 1, 0.91])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[CinemaDemo] Saved dark-mode anti-collapse card -> {out_path}")


def encode_h264_ffmpeg(frames: List[Image.Image], out_mp4: Path, fps: int = 30) -> None:
    """Pipe RGB frames straight to ffmpeg libx264 yuv420p for razor-sharp native X/Twitter playback."""
    w, h = frames[0].size
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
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


def crossfade(a: Image.Image, b: Image.Image, n: int = 8) -> List[Image.Image]:
    return [Image.blend(a, b, (i + 1) / (n + 1)) for i in range(n)]


def add_cinema_progress_bar(frames: List[Image.Image]) -> List[Image.Image]:
    """Add a sleek 4px obsidian-emerald progress scrub line along the bottom edge of the trailer."""
    total = max(1, len(frames) - 1)
    out = []
    for i, fr in enumerate(frames):
        im = fr.copy()
        w, h = im.size
        d = ImageDraw.Draw(im)
        d.rectangle([0, h - 5, w, h], fill=(16, 24, 42))
        pw = max(6, int(w * (i / total)))
        d.rectangle([0, h - 5, pw, h], fill=CYAN)
        d.rectangle([max(0, pw - 90), h - 5, pw, h], fill=EMERALD)
        out.append(im)
    return out


def main() -> None:
    assets = Path("./assets")
    out_tiny = Path("./outputs/tiny_benchmarks")
    macro_rep = json.loads(Path("./outputs/tri_domain_real_report.json").read_text())
    rep_2048 = json.loads((out_tiny / "report_2048.json").read_text())
    rep_arc = json.loads((out_tiny / "report_arc.json").read_text())
    tr_2048 = torch.load(out_tiny / "trace_2048_hero.pt", weights_only=False)
    tr_arc = torch.load(out_tiny / "trace_arc.pt", weights_only=False)
    macro_panels = extract_macro_panels(assets / "tri_domain_showcase.gif")

    W, H, FPS = 1280, 720, 30
    bg = make_studio_bg(W, H)

    # Render all 6 cinematic beats smoothly at 30 FPS! (~24.8s total — tight X/Twitter sweet spot!)
    b1 = [render_beat1(bg, i / 95.0) for i in range(96)]                           # 3.2s
    b2 = [render_beat2_arc(bg, tr_arc, i / 134.0, rep_arc) for i in range(135)]    # 4.5s
    b3 = [render_beat3_2048(bg, tr_2048, rep_2048, i / 149.0) for i in range(150)] # 5.0s (climax!)
    b4 = [render_beat4_realworld(bg, macro_panels, macro_rep, i / 134.0) for i in range(135)]  # 4.5s
    b45 = [render_beat_showdown(bg, i / 134.0) for i in range(135)]                # 4.5s
    b5 = [render_beat5_outro(bg) for _ in range(72)]                               # 2.4s

    all_frames: List[Image.Image] = []
    all_frames.extend(b1)
    all_frames.extend(crossfade(b1[-1], b2[0], 7))
    all_frames.extend(b2)
    all_frames.extend(crossfade(b2[-1], b3[0], 7))
    all_frames.extend(b3)
    all_frames.extend(crossfade(b3[-1], b4[0], 7))
    all_frames.extend(b4)
    all_frames.extend(crossfade(b4[-1], b45[0], 7))
    all_frames.extend(b45)
    all_frames.extend(crossfade(b45[-1], b5[0], 7))
    all_frames.extend(b5)

    # Save clean studio Reply Cards BEFORE adding the trailer scrub bar
    b1[-1].save(assets / "card_reply1_speed_search.png")
    render_beat4_realworld(bg, macro_panels, macro_rep, 0.175).save(assets / "card_reply2_realworld_v2.png")
    b2[int(len(b2) * 0.48)].save(assets / "card_reply3_arc_proof.png")
    b3[int(len(b3) * 0.68)].save(assets / "card_reply3b_2048_mindseye.png")
    b45[-1].save(assets / "card_reply5b_qwen_jepa_synergy.png")
    render_card4_anticollapse(
        Path("./outputs/latentdive_tri_domain_h200/train_history.json"),
        assets / "card_reply4_anticollapse_v2.png",
    )
    b1[-1].save(assets / "latentdive_x_demo_poster.png")

    all_frames_bar = add_cinema_progress_bar(all_frames)
    out_mp4 = assets / "latentdive_x_demo.mp4"
    encode_h264_ffmpeg(all_frames_bar, out_mp4, fps=FPS)
    print(f"[CinemaDemo] Encoded {len(all_frames_bar)} frames ({len(all_frames_bar)/FPS:.1f}s H.264 30fps) -> {out_mp4}")

    # Also write a compact 960x540 animated GIF preview sampling across all active beats for README!
    gif_idx = np.linspace(15, len(all_frames_bar) - 35, 38, dtype=int)
    gif_frs = [all_frames_bar[int(i)].resize((960, 540), Image.LANCZOS) for i in gif_idx]
    gif_out = assets / "latentdive_beta_hero.gif"
    gif_frs[0].save(gif_out, save_all=True, append_images=gif_frs[1:], duration=240, loop=0, optimize=True)
    print(f"[CinemaDemo] Saved studio cards & sleek README GIF -> {gif_out}")


if __name__ == "__main__":
    main()
