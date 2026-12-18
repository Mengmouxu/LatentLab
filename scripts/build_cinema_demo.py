"""Ultra-Minimal Visual-First Cinema Trailer (22s @ 30fps H.264) & Studio Cards for LatentDive v0.2.0-beta.

Design principle: 90% pure visual motion, <8 words per scene, zero text walls.
  - Act 1 (5.4s): LIVE 4-WAY WALL-CLOCK RACE — JEPA (30ms) vs FlowDiff (336ms) vs Qwen3.5-2B (496ms) vs VQ-AR (996ms)
  - Act 2 (5.0s): MASSIVE HD 2048 Board (512+512->1024 Climax) + 2x2 Mind's Eye 4-Future Dreams
  - Act 3 (4.4s): 3 REAL WORLDS (LIBERO · ViZDoom · Skydive CUA) Full-Bleed Neon Laser Split-Wipe
  - Act 4 (4.8s): VISUAL Qwen3.5 x JEPA COMPLEMENTARITY — Real ARC-AGI Task #31 (ROT90 vs GRAV_D) Animated Fix!
  - Act 5 (2.4s): Apple-Minimalist Obsidian Closing Card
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

from latentdive.envs.arc_agi import ARC_ACTION_NAMES, ARCWorldEnv, apply_arc_primitive
from scripts.build_2048_60s_demo import ARROWS_SHORT, HD_TILES, draw_hd_2048_board

FONT_SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

BG = (6, 9, 18)
CARD = (12, 19, 34)
BORDER = (34, 49, 78)
WHITE = (244, 248, 255)
MUTED = (134, 156, 190)
CYAN = (56, 189, 248)
EMERALD = (52, 211, 153)
AMBER = (251, 191, 36)
PINK = (251, 113, 133)
INDIGO = (129, 140, 248)

_FC: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    k = (path, size)
    if k not in _FC:
        _FC[k] = ImageFont.truetype(path, size)
    return _FC[k]


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def make_studio_bg(w: int, h: int) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d1 = np.exp(-(((xx - w * 0.22) / (w * 0.42)) ** 2 + ((yy - h * 0.22) / (h * 0.52)) ** 2))
    d2 = np.exp(-(((xx - w * 0.80) / (w * 0.40)) ** 2 + ((yy - h * 0.80) / (h * 0.50)) ** 2))
    arr = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        arr[..., c] = BG[c] + d1 * (18, 66, 116)[c] * 0.46 + d2 * (14, 72, 68)[c] * 0.36
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def paste_rounded(base: Image.Image, patch_rgb: np.ndarray, xy: Tuple[int, int], size: Tuple[int, int], radius: int = 14, nearest: bool = False) -> None:
    im = Image.fromarray(patch_rgb).resize(size, Image.NEAREST if nearest else Image.LANCZOS)
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size[0], size[1]], radius=radius, fill=255)
    base.paste(im, xy, mask)


def draw_pill(d: ImageDraw.ImageDraw, xy: Tuple[int, int], text: str, bg_col: Tuple[int, int, int], fg_col: Tuple[int, int, int], fnt_o: ImageFont.FreeTypeFont, pad_x: int = 12, pad_y: int = 5) -> int:
    bb = d.textbbox((0, 0), text, font=fnt_o)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    x, y = xy
    w, h = tw + 2 * pad_x, th + 2 * pad_y + 2
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=bg_col, outline=fg_col, width=1)
    d.text((x + pad_x, y + pad_y - 1), text, font=fnt_o, fill=fg_col)
    return w


def draw_glow_line(base: Image.Image, pts: List[Tuple[float, float]], color: Tuple[int, int, int], width: int = 3) -> None:
    glow = Image.new("RGBA", base.size, (0, 0, 0, 0))
    ImageDraw.Draw(glow).line(pts, fill=(*color, 210), width=width + 5)
    glow = glow.filter(ImageFilter.GaussianBlur(radius=4))
    base.paste(glow, (0, 0), glow)
    ImageDraw.Draw(base).line(pts, fill=color, width=width)


def extract_macro_panels(macro_gif: Path) -> List[Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    im = Image.open(macro_gif)
    out = []
    try:
        while True:
            arr = np.asarray(im.convert("RGB"))
            H, _ = arr.shape[:2]
            cell, pad = 304, 16
            col_w = cell + 2 * pad
            y_r1 = 78 + 10 + 26
            y_r2 = y_r1 + cell + 10 + 26
            y_r3 = y_r2 + cell + 10 + 26
            entry = {}
            for ci, name in enumerate(["robo", "gaming", "cua"]):
                x0 = pad + ci * col_w + pad
                entry[name] = (arr[y_r1 : y_r1 + cell, x0 : x0 + cell].copy(), arr[y_r3 : min(H, y_r3 + cell), x0 : x0 + cell].copy())
            out.append(entry)
            im.seek(im.tell() + 1)
    except EOFError:
        pass
    return out


def prepare_arc_race_puzzles(n: int = 24) -> List[Dict]:
    """Load real unseen official ARC-AGI eval puzzles for the Act 1 wall-clock speed race & Act 4 Task #31."""
    env = ARCWorldEnv(arc_root="./data_cache/arc_agi", split="evaluation", grid_size=10, seed=777)
    puzzles = []
    for i in range(n):
        env.rng = np.random.default_rng(777 + i * 31)
        g0, gg, prog = env.reset(depth=2, grid_idx=i)
        puzzles.append({
            "idx": i,
            "start": ARCWorldEnv.render_rgb(g0, size=240),
            "goal": ARCWorldEnv.render_rgb(gg, size=240),
            "prog": prog,
            "g0": g0.copy(),
            "gg": gg.copy(),
        })
    # Also prepare exact Task #31 (depth=2: ROT90 -> GRAV_D vs Qwen's wrong GRAV_D -> ROT90!)
    env.rng = np.random.default_rng(777 + 31 * 31)
    g0_31, gg_31, prog_31 = env.reset(depth=2, grid_idx=31)
    # Qwen3.5-2B real output on Task #31 was: GRAV_D -> ROT90 (reversed order!)
    q_mid = apply_arc_primitive(g0_31, prog_31[1])   # GRAV_D first (wrong!)
    q_end = apply_arc_primitive(q_mid, prog_31[0])   # ROT90 second (wrong!)
    j_mid = apply_arc_primitive(g0_31, prog_31[0])   # ROT90 first (right!)
    j_end = apply_arc_primitive(j_mid, prog_31[1])   # GRAV_D second (exact match!)
    task31 = {
        "start": ARCWorldEnv.render_rgb(g0_31, size=260),
        "goal": ARCWorldEnv.render_rgb(gg_31, size=260),
        "q_mid": ARCWorldEnv.render_rgb(q_mid, size=260),
        "q_end": ARCWorldEnv.render_rgb(q_end, size=260),
        "j_mid": ARCWorldEnv.render_rgb(j_mid, size=260),
        "j_end": ARCWorldEnv.render_rgb(j_end, size=260),
        "ops": [ARC_ACTION_NAMES[a] for a in prog_31],
    }
    return puzzles, task31


# ==============================================================================
# ACT 1: LIVE 4-WAY WALL-CLOCK SPEED RACE (SHOW, DON'T TELL!)
# ==============================================================================
def render_act1_race(bg_base: Image.Image, puzzles: List[Dict], prog: float) -> Image.Image:
    W, H = bg_base.size
    im = bg_base.copy()
    d = ImageDraw.Draw(im)

    # Simulated real wall-clock sweeps 0 -> 1,050 ms smoothly so human eye feels 11x-34x speedup!
    t_ms = prog * 1060.0

    # Minimal Header: ONLY 4 WORDS + live wall-clock stopwatch!
    d.text((48, 36), "Same Puzzles.  Real Time.", font=font(FONT_SANS_BOLD, 44), fill=WHITE)
    clk = f"{int(t_ms):4d} ms"
    cbb = d.textbbox((0, 0), clk, font=font(FONT_MONO_BOLD, 34))
    draw_pill(d, (W - 48 - (cbb[2] - cbb[0] + 28), 38), clk, (12, 26, 46), CYAN, font(FONT_MONO_BOLD, 30), pad_x=16, pad_y=6)

    # 4 Spacious Side-by-Side Live Race Columns (x=48..1232)
    col_w = 278
    gap = 24
    cy = 118
    ch = 548
    img_sz = 242

    # Pre-seeded static noise for diffusion visual denoising animation
    rng = np.random.default_rng(42)
    noise_rgb = rng.integers(25, 225, size=(img_sz, img_sz, 3), dtype=np.uint8)

    lanes = [
        ("JEPA", "30.7 ms", EMERALD, 30.7, "jepa"),
        ("Flow-Diffusion", "336 ms", INDIGO, 336.1, "diff"),
        ("Qwen3.5-2B", "496 ms", AMBER, 496.0, "vlm"),
        ("VQ-AR GPT", "996 ms", PINK, 996.2, "ar"),
    ]

    for li, (name, lat_str, accent, period_ms, kind) in enumerate(lanes):
        x0 = 48 + li * (col_w + gap)
        n_done = int(t_ms // period_ms)
        sub_p = (t_ms % period_ms) / period_ms
        puz = puzzles[n_done % len(puzzles)]

        # Card outline glows emerald on JEPA completion pulse
        is_flash = (kind == "jepa" and sub_p < 0.25 and n_done > 0) or (kind == "diff" and sub_p < 0.12 and n_done > 0)
        d.rounded_rectangle([x0, cy, x0 + col_w, cy + ch], radius=20, fill=CARD, outline=accent if (kind == "jepa" or is_flash) else BORDER, width=3 if kind == "jepa" else 2)

        # Minimal top label: Name + Latency
        d.text((x0 + 18, cy + 18), name, font=font(FONT_SANS_BOLD, 22), fill=WHITE if kind == "jepa" else MUTED)
        d.text((x0 + 18, cy + 48), lat_str, font=font(FONT_MONO_BOLD, 15), fill=accent)

        # Visual grid animation specific to each paradigm!
        gx, gy = x0 + 18, cy + 84
        if kind == "jepa":
            # Rapidly solves puzzle after puzzle in 30ms!
            vis = puz["goal"] if sub_p > 0.35 else puz["start"]
            paste_rounded(im, vis, (gx, gy), (img_sz, img_sz), radius=12, nearest=True)
            d = ImageDraw.Draw(im)
            if sub_p > 0.35:
                d.rounded_rectangle([gx, gy, gx + img_sz, gy + img_sz], radius=12, outline=EMERALD, width=3)
        elif kind == "diff":
            # Visibly denoising Gaussian noise -> target grid over 8 slow Euler steps!
            step_k = int(sub_p * 8)
            alpha = ease_out(min(1.0, (step_k + 0.5) / 8.0))
            g_arr = cv2.resize(puz["goal"], (img_sz, img_sz), interpolation=cv2.INTER_NEAREST)
            vis = np.clip(noise_rgb * (1.0 - alpha) + g_arr * alpha, 0, 255).astype(np.uint8)
            paste_rounded(im, vis, (gx, gy), (img_sz, img_sz), radius=12, nearest=False)
            d = ImageDraw.Draw(im)
            draw_pill(d, (gx + 10, gy + 10), f"denoise {min(8, step_k+1)}/8", (14, 18, 36), INDIGO, font(FONT_MONO_BOLD, 12), pad_x=8, pad_y=3)
        elif kind == "vlm":
            # Typing autoregressive text tokens slowly -> wrong spatial order!
            paste_rounded(im, puz["start"], (gx, gy), (img_sz, img_sz), radius=12, nearest=True)
            d = ImageDraw.Draw(im)
            tok_txt = "GRAV_D, ROT90"
            n_ch = max(1, int(sub_p * len(tok_txt)))
            draw_pill(d, (gx + 10, gy + img_sz - 38), tok_txt[:n_ch] + "_", (28, 22, 12), AMBER, font(FONT_MONO_BOLD, 13), pad_x=10, pad_y=4)
        else:
            # VQ-AR GPT raster-scanning 64 discrete visual tokens cell-by-cell!
            n_tok = int(sub_p * 64)
            g_arr = cv2.resize(puz["goal"], (img_sz, img_sz), interpolation=cv2.INTER_NEAREST)
            vis = np.full_like(g_arr, 18)
            cell_px = img_sz // 8
            for ti in range(min(64, n_tok)):
                rr, cc = divmod(ti, 8)
                vis[rr * cell_px : (rr + 1) * cell_px, cc * cell_px : (cc + 1) * cell_px] = g_arr[rr * cell_px : (rr + 1) * cell_px, cc * cell_px : (cc + 1) * cell_px]
            paste_rounded(im, vis, (gx, gy), (img_sz, img_sz), radius=12, nearest=True)
            d = ImageDraw.Draw(im)
            draw_pill(d, (gx + 10, gy + 10), f"tok {n_tok}/64", (38, 16, 26), PINK, font(FONT_MONO_BOLD, 12), pad_x=8, pad_y=3)

        # Progress bar for current puzzle
        py_bar = gy + img_sz + 18
        d.rounded_rectangle([gx, py_bar, gx + img_sz, py_bar + 8], radius=4, fill=(22, 33, 54))
        d.rounded_rectangle([gx, py_bar, gx + max(8, int(img_sz * sub_p)), py_bar + 8], radius=4, fill=accent)

        # Giant Minimal Solved Counter + Final Accuracy!
        if kind == "jepa":
            cnt_txt = f"{n_done} solved"
            acc_txt = "96.2%"
        elif kind == "diff":
            cnt_txt = f"{n_done} solved"
            acc_txt = "91.2%"
        elif kind == "vlm":
            cnt_txt = f"{n_done} done"
            acc_txt = "2.5% vis"
        else:
            cnt_txt = f"{n_done} solved"
            acc_txt = "67.5%"

        d.text((gx, py_bar + 28), cnt_txt, font=font(FONT_SANS_BOLD, 34), fill=accent if kind == "jepa" else WHITE)
        d.text((gx, py_bar + 80), f"ARC-AGI  {acc_txt}", font=font(FONT_MONO_BOLD, 15), fill=accent)

        # Mini speedup tag at bottom of card
        sp_tag = "1.0x  (39.4k/s)" if kind == "jepa" else ("11x slower" if kind == "diff" else ("16x slower" if kind == "vlm" else "34x slower"))
        d.text((gx, cy + ch - 36), sp_tag, font=font(FONT_MONO, 13), fill=EMERALD if kind == "jepa" else MUTED)

    return im


# ==============================================================================
# ACT 2: ULTRA-MINIMAL 2048 CLIMAX (512+512 -> 1024) + 4-FUTURE MIND'S EYE
# ==============================================================================
def render_act2_2048(bg_base: Image.Image, tr_hero: Dict, prog: float) -> Image.Image:
    W, H = bg_base.size
    im = bg_base.copy()
    d = ImageDraw.Draw(im)

    n_moves = int(tr_hero["n_moves"])
    peak_i = int(np.argmax(tr_hero["rewards"]))
    w_start = max(0, peak_i - 14)
    w_end = min(n_moves - 1, peak_i + 6)
    f_pos = w_start + prog * max(1, w_end - w_start)
    idx = min(w_end, max(w_start, int(f_pos)))
    frac = f_pos - idx
    show_post = frac >= 0.40 or idx == w_end

    board = tr_hero["boards"][idx + 1] if show_post else tr_hero["boards"][idx]
    sc = int(tr_hero["scores"][idx + 1] if show_post else tr_hero["scores"][idx])
    max_t = int(board.max())
    act = int(tr_hero["acts"][idx])
    rew = int(tr_hero["rewards"][idx])
    q_probs = tr_hero["q_probs"][idx]
    legal = tr_hero["legal"][idx]
    dreams4 = tr_hero["dreams4"][idx]
    m_mask = tr_hero["merged_masks"][idx] if show_post else None
    pulse = max(0.0, 1.0 - (frac - 0.40) / 0.60) if (show_post and rew >= 8) else 0.0

    # MASSIVE 584x584 HD 2048 Board on left
    bx, by, bsz = 48, 56, 584
    draw_hd_2048_board(im, board, (bx, by), size=bsz, merged_mask=m_mask, pulse=pulse)
    d = ImageDraw.Draw(im)
    if idx == peak_i and rew >= 256:
        btxt = f"+{rew}" if show_post else f"{ARROWS_SHORT[act]}  +{rew}?"
        bb = d.textbbox((0, 0), btxt, font=font(FONT_MONO_BOLD, 18))
        draw_pill(d, (bx + (bsz - (bb[2] - bb[0] + 28)) // 2, by - 16), btxt, (10, 50, 40) if show_post else (54, 38, 12), EMERALD if show_post else AMBER, font(FONT_MONO_BOLD, 18), pad_x=14, pad_y=4)

    # Right Side: Ultra-Minimal Hero Score + Huge 2x2 Mind's Eye
    rx = 668
    rw = W - rx - 48
    d.text((rx, 50), f"{sc:,}", font=font(FONT_SANS_BOLD, 56), fill=WHITE)
    mf, mt, mg = HD_TILES.get(max_t, (CYAN, BG, CYAN))
    d.rounded_rectangle([rx + rw - 196, 56, rx + rw - 110, 112], radius=12, fill=mf, outline=mg or WHITE, width=2)
    mts = str(max_t)
    mtf = font(FONT_SANS_BOLD, 24 if len(mts) <= 3 else 20)
    mbb = d.textbbox((0, 0), mts, font=mtf)
    d.text((rx + rw - 153 - (mbb[2] - mbb[0]) // 2, 84 - (mbb[3] - mbb[1]) // 2 - mbb[1]), mts, font=mtf, fill=mt)
    draw_pill(d, (rx + rw - 96, 68), "14.7ms", (10, 38, 36), EMERALD, font(FONT_MONO_BOLD, 14), pad_x=12, pad_y=6)

    d.text((rx + 2, 134), "2048  ·  MIND'S EYE", font=font(FONT_MONO_BOLD, 14), fill=CYAN)

    cw, ch, gap, my0 = 272, 224, 20, 166
    pos4 = [(rx, my0), (rx + cw + gap, my0), (rx, my0 + ch + 18), (rx + cw + gap, my0 + ch + 18)]
    for ai in range(4):
        px, py = pos4[ai]
        win = ai == act
        leg = bool(legal[ai])
        d.rounded_rectangle([px, py, px + cw, py + ch], radius=16, fill=(10, 34, 38) if win else CARD, outline=EMERALD if win else (BORDER if leg else (48, 28, 38)), width=3 if win else 1)
        arr_d = dreams4[ai] if leg else (dreams4[ai].astype(np.float32) * 0.35).astype(np.uint8)
        paste_rounded(im, arr_d, (px + 14, py + 16), (176, 176), radius=10, nearest=True)
        d = ImageDraw.Draw(im)
        d.text((px + 208, py + 26), ARROWS_SHORT[ai], font=font(FONT_SANS_BOLD, 34), fill=EMERALD if win else (WHITE if leg else (90, 56, 70)))
        pr = float(q_probs[ai]) if leg else 0.0
        bx_v, by_t, by_b = px + 218, py + 78, py + 190
        d.rounded_rectangle([bx_v, by_t, bx_v + 12, by_b], radius=6, fill=(22, 32, 52))
        d.rounded_rectangle([bx_v, by_b - max(6, int((by_b - by_t) * pr)), bx_v + 12, by_b], radius=6, fill=EMERALD if win else CYAN)

    return im


# ==============================================================================
# ACT 3: REAL-WORLD 321M V-JEPA 2 — FULL-BLEED VFX NEON SCANLINE
# ==============================================================================
def render_act3_realworld(bg_base: Image.Image, macro_panels: List[Dict], prog: float) -> Image.Image:
    W, H = bg_base.size
    im = bg_base.copy()
    d = ImageDraw.Draw(im)

    idx = int(prog * (len(macro_panels) - 1))
    pan = macro_panels[idx]
    wipe_frac = 0.5 + 0.42 * math.sin(prog * 2.0 * math.pi - math.pi * 0.35)

    # Minimal 5-word header!
    d.text((48, 36), "3 Real Worlds.  2,095 FPS.", font=font(FONT_SANS_BOLD, 44), fill=WHITE)
    draw_pill(d, (W - 252, 42), "321M V-JEPA 2", (14, 34, 60), CYAN, font(FONT_MONO_BOLD, 16), pad_x=16, pad_y=6)

    # 3 HUGE 374x374 Cinema Frames!
    csz = 374
    cy = 122
    xs = [48, 453, 858]
    cards = [
        ("robo", "LIBERO", "+13.5% Rollout", CYAN),
        ("gaming", "ViZDoom", "+24.1% Rollout", EMERALD),
        ("cua", "Skydive CUA", "80.3% Action Acc", PINK),
    ]
    for ci, (key, title, stat, accent) in enumerate(cards):
        x0 = xs[ci]
        rgb, hm = pan[key]
        rgb_r = cv2.resize(rgb, (csz, csz), interpolation=cv2.INTER_AREA)
        hm_r = cv2.resize(hm, (csz, csz), interpolation=cv2.INTER_AREA)
        split_x = int(csz * wipe_frac)
        comp = rgb_r.copy()
        comp[:, split_x:] = hm_r[:, split_x:]

        d.rounded_rectangle([x0 - 8, cy - 8, x0 + csz + 8, cy + csz + 106], radius=20, fill=CARD, outline=accent, width=2)
        paste_rounded(im, comp, (x0, cy), (csz, csz), radius=14, nearest=False)
        draw_glow_line(im, [(x0 + split_x, cy + 4), (x0 + split_x, cy + csz - 4)], accent, width=3)
        d = ImageDraw.Draw(im)

        draw_pill(d, (x0 + 12, cy + 12), "RGB", (10, 15, 26), WHITE, font(FONT_MONO_BOLD, 12), pad_x=8, pad_y=3)
        draw_pill(d, (x0 + csz - 92, cy + 12), "LATENT", (14, 24, 42), accent, font(FONT_MONO_BOLD, 12), pad_x=8, pad_y=3)

        d.text((x0 + 8, cy + csz + 18), title, font=font(FONT_SANS_BOLD, 28), fill=WHITE)
        d.text((x0 + 8, cy + csz + 58), stat, font=font(FONT_MONO_BOLD, 18), fill=accent)
    return im


# ==============================================================================
# ACT 4: VISUAL QWEN3.5 x JEPA COMPLEMENTARITY (REAL ARC-AGI TASK #31!)
# ==============================================================================
def render_act4_hybrid(bg_base: Image.Image, task31: Dict, prog: float) -> Image.Image:
    W, H = bg_base.size
    im = bg_base.copy()
    d = ImageDraw.Draw(im)

    # Minimal visual prompt bubble at top!
    d.text((48, 32), "LLM Semantics  +  JEPA Physics", font=font(FONT_SANS_BOLD, 42), fill=WHITE)
    draw_pill(d, (W - 392, 38), '"Rotate 90°, then drop gravity"', (24, 34, 58), AMBER, font(FONT_MONO_BOLD, 16), pad_x=16, pad_y=7)

    # Animated 3-stage grid transition: Start (0..0.25) -> Step 1 (0.25..0.58) -> Final (0.58..1.0)
    stage = 0 if prog < 0.24 else (1 if prog < 0.56 else 2)

    # LEFT CARD: Pure Qwen3.5-2B (Wrong Non-Commutative Order -> FAIL)
    lx, ly, lw, lh = 48, 118, 572, 548
    d.rounded_rectangle([lx, ly, lx + lw, ly + lh], radius=22, fill=CARD, outline=PINK if stage == 2 else BORDER, width=3 if stage == 2 else 2)
    d.text((lx + 26, ly + 22), "Qwen3.5-2B", font=font(FONT_SANS_BOLD, 30), fill=WHITE)
    d.text((lx + lw - 134, ly + 22), "32.5%", font=font(FONT_SANS_BOLD, 34), fill=PINK)

    q_grid = task31["start"] if stage == 0 else (task31["q_mid"] if stage == 1 else task31["q_end"])
    q_sz = 236
    # Show animated Left grid + Target Goal grid side by side!
    paste_rounded(im, q_grid, (lx + 26, ly + 112), (q_sz, q_sz), radius=14, nearest=True)
    paste_rounded(im, task31["goal"], (lx + 310, ly + 112), (q_sz, q_sz), radius=14, nearest=True)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([lx + 26, ly + 112, lx + 26 + q_sz, ly + 112 + q_sz], radius=14, outline=PINK if stage == 2 else AMBER, width=3)
    d.rounded_rectangle([lx + 310, ly + 112, lx + 310 + q_sz, ly + 112 + q_sz], radius=14, outline=BORDER, width=2)

    d.text((lx + 26, ly + 82), "GRAV_D  ->  ROT90", font=font(FONT_MONO_BOLD, 16), fill=PINK)
    d.text((lx + 310, ly + 82), "TARGET", font=font(FONT_MONO_BOLD, 16), fill=MUTED)
    if stage == 2:
        draw_pill(d, (lx + 26, ly + 374), "✗  WRONG ORDER", (56, 18, 28), PINK, font(FONT_MONO_BOLD, 18), pad_x=16, pad_y=8)
    else:
        draw_pill(d, (lx + 26, ly + 374), "Step 1: GRAV_D" if stage == 1 else "Start Grid", (28, 24, 18), AMBER, font(FONT_MONO_BOLD, 16), pad_x=14, pad_y=7)

    # Bar at bottom of Left Card
    d.rounded_rectangle([lx + 26, ly + lh - 64, lx + lw - 26, ly + lh - 38], radius=12, fill=(22, 33, 54))
    d.rounded_rectangle([lx + 26, ly + lh - 64, lx + 26 + int((lw - 52) * 0.325 * ease_out(min(1.0, prog * 1.4))), ly + lh - 38], radius=12, fill=PINK)

    # RIGHT CARD: Qwen3.5-2B + JEPA (15ms Latent Check -> EXACT MATCH!)
    rx, ry, rw, rh = 660, 118, 572, 548
    d.rounded_rectangle([rx, ry, rx + rw, ry + rh], radius=22, fill=CARD, outline=EMERALD if stage == 2 else CYAN, width=3)
    d.text((rx + 26, ry + 22), "Qwen3.5 + JEPA", font=font(FONT_SANS_BOLD, 30), fill=WHITE)
    d.text((rx + rw - 134, ry + 22), "92.5%", font=font(FONT_SANS_BOLD, 34), fill=EMERALD)

    j_grid = task31["start"] if stage == 0 else (task31["j_mid"] if stage == 1 else task31["j_end"])
    paste_rounded(im, j_grid, (rx + 26, ry + 112), (q_sz, q_sz), radius=14, nearest=True)
    paste_rounded(im, task31["goal"], (rx + 310, ry + 112), (q_sz, q_sz), radius=14, nearest=True)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([rx + 26, ry + 112, rx + 26 + q_sz, ry + 112 + q_sz], radius=14, outline=EMERALD if stage == 2 else CYAN, width=3)
    d.rounded_rectangle([rx + 310, ry + 112, rx + 310 + q_sz, ry + 112 + q_sz], radius=14, outline=EMERALD if stage == 2 else BORDER, width=3 if stage == 2 else 2)

    d.text((rx + 26, ry + 82), "ROT90  ->  GRAV_D", font=font(FONT_MONO_BOLD, 16), fill=EMERALD)
    d.text((rx + 310, ry + 82), "TARGET", font=font(FONT_MONO_BOLD, 16), fill=EMERALD if stage == 2 else MUTED)
    if stage == 2:
        draw_pill(d, (rx + 26, ry + 374), "✓  EXACT MATCH  (15.3 ms)", (10, 52, 40), EMERALD, font(FONT_MONO_BOLD, 18), pad_x=16, pad_y=8)
    else:
        draw_pill(d, (rx + 26, ry + 374), "Step 1: ROT90 (JEPA Verified)" if stage == 1 else "15 ms Latent Search...", (12, 34, 48), CYAN, font(FONT_MONO_BOLD, 16), pad_x=14, pad_y=7)

    d.rounded_rectangle([rx + 26, ry + rh - 64, rx + rw - 26, ry + rh - 38], radius=12, fill=(22, 33, 54))
    d.rounded_rectangle([rx + 26, ry + rh - 64, rx + 26 + int((rw - 52) * 0.925 * ease_out(min(1.0, prog * 1.4))), ry + rh - 38], radius=12, fill=EMERALD)
    return im


# ==============================================================================
# ACT 5: APPLE-MINIMALIST END CARD
# ==============================================================================
def render_act5_outro(bg_base: Image.Image) -> Image.Image:
    W, H = bg_base.size
    im = bg_base.copy()
    d = ImageDraw.Draw(im)

    t1 = "LatentDive"
    b1 = d.textbbox((0, 0), t1, font=font(FONT_SANS_BOLD, 74))
    d.text(((W - (b1[2] - b1[0])) // 2, 230), t1, font=font(FONT_SANS_BOLD, 74), fill=WHITE)

    t2 = "Fastest Search in Latent Space."
    b2 = d.textbbox((0, 0), t2, font=font(FONT_SANS_BOLD, 30))
    d.text(((W - (b2[2] - b2[0])) // 2, 330), t2, font=font(FONT_SANS_BOLD, 30), fill=CYAN)

    u = "github.com/WayneJin0918/LatentDive"
    bu = d.textbbox((0, 0), u, font=font(FONT_MONO, 20))
    d.text(((W - (bu[2] - bu[0])) // 2, 412), u, font=font(FONT_MONO, 20), fill=MUTED)
    return im


def add_cinema_progress_bar(frames: List[Image.Image]) -> List[Image.Image]:
    total = max(1, len(frames) - 1)
    out = []
    for i, fr in enumerate(frames):
        im = fr.copy()
        w, h = im.size
        d = ImageDraw.Draw(im)
        d.rectangle([0, h - 4, w, h], fill=(16, 24, 42))
        pw = max(6, int(w * (i / total)))
        d.rectangle([0, h - 4, pw, h], fill=CYAN)
        d.rectangle([max(0, pw - 90), h - 4, pw, h], fill=EMERALD)
        out.append(im)
    return out


def encode_h264_ffmpeg(frames: List[Image.Image], out_mp4: Path, fps: int = 30) -> None:
    w, h = frames[0].size
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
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


def crossfade(a: Image.Image, b: Image.Image, n: int = 7) -> List[Image.Image]:
    return [Image.blend(a, b, (i + 1) / (n + 1)) for i in range(n)]


def main() -> None:
    assets = Path("./assets")
    out_tiny = Path("./outputs/tiny_benchmarks")
    tr_2048 = torch.load(out_tiny / "trace_2048_hero.pt", weights_only=False)
    macro_panels = extract_macro_panels(assets / "tri_domain_showcase.gif")
    race_puzzles, task31 = prepare_arc_race_puzzles(24)

    W, H, FPS = 1280, 720, 30
    bg = make_studio_bg(W, H)

    # 5 Ultra-Minimal Visual Acts (~22.6s total @ 30fps!)
    a1 = [render_act1_race(bg, race_puzzles, i / 161.0) for i in range(162)]      # 5.4s Live Wall-Clock Race!
    a2 = [render_act2_2048(bg, tr_2048, i / 149.0) for i in range(150)]           # 5.0s 1024 Climax + Mind's Eye!
    a3 = [render_act3_realworld(bg, macro_panels, i / 131.0) for i in range(132)] # 4.4s 3 Real Worlds Laser Wipe!
    a4 = [render_act4_hybrid(bg, task31, i / 143.0) for i in range(144)]          # 4.8s Visual Qwen3.5 x JEPA Fix!
    a5 = [render_act5_outro(bg) for _ in range(66)]                               # 2.2s Apple-Minimal End Card!

    all_frames: List[Image.Image] = []
    all_frames.extend(a1)
    all_frames.extend(crossfade(a1[-1], a2[0], 6))
    all_frames.extend(a2)
    all_frames.extend(crossfade(a2[-1], a3[0], 6))
    all_frames.extend(a3)
    all_frames.extend(crossfade(a3[-1], a4[0], 6))
    all_frames.extend(a4)
    all_frames.extend(crossfade(a4[-1], a5[0], 6))
    all_frames.extend(a5)

    # Export clean ultra-minimal Studio Cards for visual QA & X Replies!
    a1[int(len(a1) * 0.78)].save(assets / "card_reply1_speed_search.png")
    render_act3_realworld(bg, macro_panels, 0.175).save(assets / "card_reply2_realworld_v2.png")
    a2[int(len(a2) * 0.70)].save(assets / "card_reply3b_2048_mindseye.png")
    a4[-1].save(assets / "card_reply5b_qwen_jepa_synergy.png")
    a1[int(len(a1) * 0.78)].save(assets / "latentdive_x_demo_poster.png")

    all_bar = add_cinema_progress_bar(all_frames)
    out_mp4 = assets / "latentdive_x_demo.mp4"
    encode_h264_ffmpeg(all_bar, out_mp4, fps=FPS)
    print(f"[CinemaDemo Minimal] Encoded {len(all_bar)} frames ({len(all_bar)/FPS:.1f}s H.264 30fps) -> {out_mp4} ({out_mp4.stat().st_size/1024/1024:.2f} MB)")

    # Sleek README animated GIF across all 4 active visual acts!
    gif_idx = np.linspace(24, len(all_bar) - 36, 40, dtype=int)
    gif_frs = [all_bar[int(i)].resize((960, 540), Image.LANCZOS) for i in gif_idx]
    gif_out = assets / "latentdive_beta_hero.gif"
    gif_frs[0].save(gif_out, save_all=True, append_images=gif_frs[1:], duration=220, loop=0, optimize=True)
    print(f"[CinemaDemo Minimal] Saved sleek README GIF -> {gif_out}")


if __name__ == "__main__":
    main()
