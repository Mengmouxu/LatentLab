"""Luminous Editorial Cinema Trailer (26.0s @ 30fps H.264) & Studio Cards for LatentDive v0.2.0-beta.

Styled in the calm, airy Epoch AI / Wenhao Chai light editorial aesthetic (wenhaochai.com):
  - Pure #FFFFFF paper canvas, crisp #DADCE0 hairline frames, delicate #E8F0FE cobalt tints
  - Unified Hanken Grotesk sans typography + JetBrains Mono tabular numerals
  - Zero dark neon glare, zero heavy boxes, <8 words/scene, 90% pure visual motion

6 Visual Acts (26.0s @ 30fps):
  - Act 1 (5.2s): LIVE 4-WAY WALL-CLOCK RACE — JEPA (30.7ms) vs FlowDiff (336ms) vs Qwen3.5-2B (496ms) vs VQ-AR (996ms)
  - Act 2 (4.6s): EDITORIAL MATTE 2048 CLIMAX (512+512->1024) + 2x2 Mind's Eye
  - Act 3 (4.0s): STOCHASTIC BG NOISE STRESS TEST — Real Flickering Noisy-BG ARC-AGI
  - Act 4 (4.2s): 3 REAL WORLDS (LIBERO · ViZDoom · Skydive CUA · 2,097 FPS) Crisp Split-Wipe
  - Act 5 (4.6s): VISUAL Qwen3.5 x JEPA COMPLEMENTARITY — Real ARC-AGI Task #31 (ROT90 vs GRAV_D)
  - Act 6 (2.4s): Swiss-Minimalist Luminous Paper Closing Card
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
from PIL import Image, ImageDraw

from latentdive.envs.arc_agi import ARC_ACTION_NAMES, ARCWorldEnv, apply_arc_primitive
from scripts.demo_gfx import (
    BLUE,
    BLUE_INK,
    BLUE_TINT,
    EDITORIAL_TILES,
    GREEN,
    GREEN_INK,
    GREEN_TINT,
    INK,
    INK_2,
    INK_3,
    ORANGE,
    ORANGE_INK,
    ORANGE_TINT,
    PAPER,
    PAPER_2,
    PAPER_3,
    PAPER_BLUE,
    PLUM,
    PLUM_INK,
    PLUM_TINT,
    RED,
    RED_INK,
    RED_TINT,
    RULE,
    RULE_2,
    draw_editorial_2048_board,
    draw_editorial_card,
    draw_editorial_pill,
    draw_vector_arrow,
    ease_in_out_cubic,
    ease_out_cubic,
    load_font,
    make_paper_bg,
    paste_rounded_rgba,
)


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


def prepare_arc_race_puzzles(n: int = 24) -> Tuple[List[Dict], Dict]:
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
    env.rng = np.random.default_rng(777 + 31 * 31)
    g0_31, gg_31, prog_31 = env.reset(depth=2, grid_idx=31)
    q_mid = apply_arc_primitive(g0_31, prog_31[1])
    q_end = apply_arc_primitive(q_mid, prog_31[0])
    j_mid = apply_arc_primitive(g0_31, prog_31[0])
    j_end = apply_arc_primitive(j_mid, prog_31[1])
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
# ACT 1: LIVE 4-WAY WALL-CLOCK SPEED RACE (LUMINOUS PAPER EDITORIAL)
# ==============================================================================
def render_act1_race(bg_base: Image.Image, puzzles: List[Dict], prog: float) -> Image.Image:
    W, H = bg_base.size
    canvas = bg_base.copy()
    d = ImageDraw.Draw(canvas)

    t_ms = prog * 1060.0
    f_h1 = load_font("sans", "SemiBold", 42)
    f_clk = load_font("mono", "SemiBold", 24)
    d.text((48, 32), "Same Puzzles.  Real Time.", font=f_h1, fill=INK)

    clk = f"{int(t_ms):4d} ms"
    cbb = d.textbbox((0, 0), clk, font=f_clk)
    draw_editorial_pill(canvas, (W - 48 - (cbb[2] - cbb[0] + 32), 36), clk, BLUE_TINT, BLUE_INK, f_clk, pad_x=16, pad_y=7)

    col_w, gap, cy, ch, img_sz = 278, 24, 110, 560, 242
    rng = np.random.default_rng(42)
    noise_rgb = rng.integers(32, 224, size=(img_sz, img_sz, 3), dtype=np.uint8)

    lanes = [
        ("JEPA", "30.7 ms", BLUE, 30.7, "jepa", "96.2%", "1.0x  (39.4k/s)"),
        ("Flow-Diffusion", "336 ms", ORANGE, 336.1, "diff", "91.2%", "11x slower"),
        ("Qwen3.5-2B", "496 ms", PLUM, 496.0, "vlm", "2.5% vis", "16x slower"),
        ("VQ-AR GPT", "996 ms", RED, 996.2, "ar", "67.5%", "34x slower"),
    ]

    f_name = load_font("sans", "SemiBold", 22)
    f_lat = load_font("mono", "Medium", 14)
    f_tag = load_font("mono", "SemiBold", 11)
    f_cnt = load_font("sans", "Bold", 36)
    f_acc = load_font("mono", "SemiBold", 14)
    f_sp = load_font("mono", "Regular", 13)

    for li, (name, lat_str, accent, period_ms, kind, acc_txt, sp_tag) in enumerate(lanes):
        x0 = 48 + li * (col_w + gap)
        n_done = int(t_ms // period_ms)
        sub_p = (t_ms % period_ms) / period_ms
        puz = puzzles[n_done % len(puzzles)]
        is_jepa = kind == "jepa"

        draw_editorial_card(
            canvas,
            (x0, cy, x0 + col_w, cy + ch),
            radius=12,
            fill=PAPER_BLUE if is_jepa else PAPER,
            outline=BLUE if is_jepa else RULE,
            outline_w=2 if is_jepa else 1,
            elevated=is_jepa,
        )
        d = ImageDraw.Draw(canvas)
        d.text((x0 + 18, cy + 16), name, font=f_name, fill=INK if is_jepa else INK_2)
        d.text((x0 + 18, cy + 46), lat_str, font=f_lat, fill=accent)

        gx, gy = x0 + 18, cy + 80
        if is_jepa:
            vis = puz["goal"] if sub_p > 0.35 else puz["start"]
            paste_rounded_rgba(canvas, vis, (gx, gy), (img_sz, img_sz), radius=8, nearest=True)
            if sub_p > 0.35:
                d = ImageDraw.Draw(canvas)
                d.rounded_rectangle([gx, gy, gx + img_sz, gy + img_sz], radius=8, outline=(*BLUE, 255), width=2)
        elif kind == "diff":
            step_k = int(sub_p * 8)
            alpha = ease_out_cubic(min(1.0, (step_k + 0.5) / 8.0))
            g_arr = cv2.resize(puz["goal"], (img_sz, img_sz), interpolation=cv2.INTER_NEAREST)
            vis = np.clip(noise_rgb * (1.0 - alpha) + g_arr * alpha, 0, 255).astype(np.uint8)
            paste_rounded_rgba(canvas, vis, (gx, gy), (img_sz, img_sz), radius=8, nearest=False)
            draw_editorial_pill(canvas, (gx + 10, gy + 10), f"denoise {min(8, step_k + 1)}/8", PAPER, ORANGE_INK, f_tag, border_rgb=RULE, pad_x=9, pad_y=4, alpha=238)
        elif kind == "vlm":
            paste_rounded_rgba(canvas, puz["start"], (gx, gy), (img_sz, img_sz), radius=8, nearest=True)
            tok_txt = "GRAV_D, ROT90"
            n_ch = max(1, int(sub_p * len(tok_txt)))
            draw_editorial_pill(canvas, (gx + 10, gy + img_sz - 36), tok_txt[:n_ch] + "_", PAPER, PLUM_INK, f_tag, border_rgb=RULE, pad_x=9, pad_y=4, alpha=240)
        else:
            n_tok = int(sub_p * 64)
            g_arr = cv2.resize(puz["goal"], (img_sz, img_sz), interpolation=cv2.INTER_NEAREST)
            vis = np.full_like(g_arr, 240)
            cell_px = img_sz // 8
            for ti in range(min(64, n_tok)):
                rr, cc = divmod(ti, 8)
                vis[rr * cell_px : (rr + 1) * cell_px, cc * cell_px : (cc + 1) * cell_px] = g_arr[
                    rr * cell_px : (rr + 1) * cell_px, cc * cell_px : (cc + 1) * cell_px
                ]
            paste_rounded_rgba(canvas, vis, (gx, gy), (img_sz, img_sz), radius=8, nearest=True)
            draw_editorial_pill(canvas, (gx + 10, gy + 10), f"tok {n_tok}/64", PAPER, RED_INK, f_tag, border_rgb=RULE, pad_x=9, pad_y=4, alpha=240)

        d = ImageDraw.Draw(canvas)
        py_bar = gy + img_sz + 18
        d.rounded_rectangle([gx, py_bar, gx + img_sz, py_bar + 6], radius=3, fill=PAPER_3)
        d.rounded_rectangle([gx, py_bar, gx + max(6, int(img_sz * sub_p)), py_bar + 6], radius=3, fill=accent)

        cnt_txt = f"{n_done} done" if kind == "vlm" else f"{n_done} solved"
        d.text((gx, py_bar + 24), cnt_txt, font=f_cnt, fill=BLUE if is_jepa else INK)
        d.text((gx, py_bar + 78), f"ARC-AGI  {acc_txt}", font=f_acc, fill=accent)
        d.text((gx, cy + ch - 34), sp_tag, font=f_sp, fill=BLUE_INK if is_jepa else INK_3)

    return canvas.convert("RGB")


# ==============================================================================
# ACT 2: EDITORIAL 2048 CLIMAX (512+512 -> 1024) + 2x2 MIND'S EYE
# ==============================================================================
def render_act2_2048(bg_base: Image.Image, tr_hero: Dict, prog: float) -> Image.Image:
    W, H = bg_base.size
    canvas = bg_base.copy()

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

    bx, by, bsz = 48, 56, 588
    draw_editorial_2048_board(canvas, board, (bx, by), size=bsz, merged_mask=m_mask, pulse=pulse)

    f_score = load_font("sans", "Bold", 58)
    f_badge = load_font("sans", "Bold", 21)
    f_mono_sm = load_font("mono", "SemiBold", 13)
    f_mono_md = load_font("mono", "SemiBold", 16)

    d = ImageDraw.Draw(canvas)
    if idx == peak_i and rew >= 256:
        btxt = f"+{rew}" if show_post else f"+{rew}?"
        bb = d.textbbox((0, 0), btxt, font=f_mono_md)
        draw_editorial_pill(
            canvas,
            (bx + (bsz - (bb[2] - bb[0] + 30)) // 2, by - 16),
            btxt,
            BLUE_TINT if show_post else ORANGE_TINT,
            BLUE_INK if show_post else ORANGE_INK,
            f_mono_md,
            border_rgb=BLUE if show_post else ORANGE,
            pad_x=15,
            pad_y=4,
        )

    rx, rw = 668, W - 668 - 48
    d = ImageDraw.Draw(canvas)
    d.text((rx, 46), f"{sc:,}", font=f_score, fill=INK)

    top_c, _, txt_c, brd_c = EDITORIAL_TILES.get(max_t, (BLUE, BLUE, PAPER, BLUE))
    b_x0, b_y0, b_x1, b_y1 = rx + rw - 198, 54, rx + rw - 106, 108
    d.rounded_rectangle([b_x0, b_y0, b_x1, b_y1], radius=10, fill=top_c, outline=brd_c, width=1)
    mts = str(max_t)
    mbb = d.textbbox((0, 0), mts, font=f_badge)
    d.text(((b_x0 + b_x1 - (mbb[2] - mbb[0])) // 2 - mbb[0], (b_y0 + b_y1 - (mbb[3] - mbb[1])) // 2 - mbb[1]), mts, font=f_badge, fill=txt_c)
    draw_editorial_pill(canvas, (rx + rw - 94, 66), "14.7 ms", GREEN_TINT, GREEN_INK, f_mono_sm, pad_x=11, pad_y=6)

    d = ImageDraw.Draw(canvas)
    d.text((rx + 2, 130), "2048  ·  MIND'S EYE", font=load_font("sans", "Bold", 13), fill=BLUE_INK)

    cw, ch, gap, my0 = 272, 228, 20, 164
    pos4 = [(rx, my0), (rx + cw + gap, my0), (rx, my0 + ch + 20), (rx + cw + gap, my0 + ch + 20)]
    for ai in range(4):
        px, py = pos4[ai]
        win = ai == act
        leg = bool(legal[ai])
        draw_editorial_card(
            canvas,
            (px, py, px + cw, py + ch),
            radius=12,
            fill=PAPER_BLUE if win else (PAPER if leg else PAPER_2),
            outline=BLUE if win else (RULE if leg else RULE_2),
            outline_w=2 if win else 1,
            elevated=win,
        )
        paste_rounded_rgba(canvas, dreams4[ai], (px + 14, py + 16), (176, 176), radius=8, nearest=True, fade_to_white=0.0 if leg else 0.62)
        d = ImageDraw.Draw(canvas)
        d.rounded_rectangle([px + 14, py + 16, px + 190, py + 192], radius=8, outline=BLUE if win else RULE_2, width=1)
        draw_vector_arrow(canvas, (px + 228, py + 44), ai, size=28, color=BLUE if win else (INK_2 if leg else RULE))

        pr = float(q_probs[ai]) if leg else 0.0
        bx_v, by_t, by_b = px + 222, py + 80, py + 196
        d = ImageDraw.Draw(canvas)
        d.rounded_rectangle([bx_v, by_t, bx_v + 10, by_b], radius=5, fill=PAPER_3)
        fill_h = max(6, int((by_b - by_t) * pr))
        d.rounded_rectangle([bx_v, by_b - fill_h, bx_v + 10, by_b], radius=5, fill=BLUE if win else (154, 160, 166))

    return canvas.convert("RGB")


# ==============================================================================
# ACT 3: STOCHASTIC BG NOISE STRESS TEST (NOISY PIXELS. 11x FASTER.)
# ==============================================================================
def render_act3_entropy(bg_base: Image.Image, entropy_data: Dict, prog: float) -> Image.Image:
    W, H = bg_base.size
    canvas = bg_base.copy()
    d = ImageDraw.Draw(canvas)

    f_h1 = load_font("sans", "SemiBold", 42)
    f_sub = load_font("mono", "SemiBold", 14)
    f_lbl = load_font("sans", "SemiBold", 23)
    f_big = load_font("sans", "Bold", 38)
    f_tiny = load_font("mono", "Regular", 12)

    d.text((48, 32), "Noisy Pixels.  11× Faster.", font=f_h1, fill=INK)
    draw_editorial_pill(canvas, (W - 266, 38), "BG NOISE  σ = 0.45", ORANGE_TINT, ORANGE_INK, f_sub, pad_x=15, pad_y=7)

    lx, ly, lw, lh = 48, 110, 412, 560
    draw_editorial_card(canvas, (lx, ly, lx + lw, ly + lh), radius=12, fill=PAPER_2, outline=RULE, outline_w=1)

    flick_seed = int(prog * 40)
    rng_f = np.random.default_rng(700 + flick_seed)
    if "clean_input" in entropy_data:
        cl = entropy_data["clean_input"].astype(np.float32) / 255.0
        bg_m = (cl.max(axis=-1, keepdims=True) < 0.18).astype(np.float32)
        fl = np.clip(cl + bg_m * rng_f.uniform(0.0, 0.45, size=cl.shape), 0.0, 1.0)
        vis_in = (fl * 255).astype(np.uint8)
    else:
        vis_in = entropy_data["noisy_input"]

    paste_rounded_rgba(canvas, vis_in, (lx + 26, ly + 62), (360, 360), radius=8, nearest=True)
    d = ImageDraw.Draw(canvas)
    d.text((lx + 26, ly + 22), "STOCHASTIC INPUT", font=f_sub, fill=ORANGE_INK)
    draw_editorial_pill(canvas, (lx + 26, ly + 444), "Unpredictable BG Entropy", ORANGE_TINT, ORANGE_INK, f_tiny, pad_x=11, pad_y=5)
    d.text((lx + 26, ly + 492), "Foreground: ARC Rules", font=load_font("sans", "SemiBold", 15), fill=INK)
    d.text((lx + 26, ly + 518), "Background: Random Flicker", font=f_tiny, fill=INK_3)

    rx, rw = 488, W - 488 - 48
    ch, cgap = 173, 20
    metrics = entropy_data["metrics_045"]
    rows = [
        ("JEPA  (Latent)", metrics["jepa"], BLUE, entropy_data["jepa_probe"], "Ignores static · 30 ms (11× faster)", True),
        ("Flow-Diffusion  (Pixel)", metrics["flow"], ORANGE, entropy_data["flow_pred"], "Denoises to mean gray · 336 ms", False),
        ("VQ-AR GPT  (Token)", metrics["ar"], RED, entropy_data["ar_pred"], "Discrete codebook collapses · 996 ms", False),
    ]

    bar_anim = ease_out_cubic(min(1.0, prog * 1.6))
    for ri, (title, pct, accent, pred_img, note, is_win) in enumerate(rows):
        ry = ly + ri * (ch + cgap)
        draw_editorial_card(
            canvas,
            (rx, ry, rx + rw, ry + ch),
            radius=12,
            fill=PAPER_BLUE if is_win else PAPER,
            outline=BLUE if is_win else RULE,
            outline_w=2 if is_win else 1,
            elevated=is_win,
        )
        paste_rounded_rgba(canvas, pred_img, (rx + 18, ry + 18), (136, 136), radius=8, nearest=True)
        d = ImageDraw.Draw(canvas)
        d.rounded_rectangle([rx + 18, ry + 18, rx + 154, ry + 154], radius=8, outline=RULE, width=1)

        tx = rx + 176
        d.text((tx, ry + 22), title, font=f_lbl, fill=INK)
        d.text((tx, ry + 56), note, font=f_tiny, fill=BLUE_INK if is_win else INK_3)

        pct_s = f"{pct:.1f}%"
        pbb = d.textbbox((0, 0), pct_s, font=f_big)
        d.text((rx + rw - 24 - (pbb[2] - pbb[0]), ry + 20), pct_s, font=f_big, fill=accent)

        bx0, bx1, by0 = tx, rx + rw - 24, ry + 114
        d.rounded_rectangle([bx0, by0, bx1, by0 + 16], radius=8, fill=PAPER_3)
        fw = max(12, int((bx1 - bx0) * (pct / 100.0) * bar_anim))
        d.rounded_rectangle([bx0, by0, bx0 + fw, by0 + 16], radius=8, fill=accent)

    return canvas.convert("RGB")


# ==============================================================================
# ACT 4: REAL-WORLD 321M V-JEPA 2 — GALLERY SPLIT-WIPE
# ==============================================================================
def render_act4_realworld(bg_base: Image.Image, macro_panels: List[Dict], prog: float) -> Image.Image:
    W, H = bg_base.size
    canvas = bg_base.copy()
    d = ImageDraw.Draw(canvas)

    idx = int(prog * (len(macro_panels) - 1))
    pan = macro_panels[idx]
    wipe_frac = 0.5 + 0.42 * math.sin(prog * 2.0 * math.pi - math.pi * 0.35)

    f_h1 = load_font("sans", "SemiBold", 42)
    f_pill = load_font("mono", "SemiBold", 14)
    f_tiny = load_font("mono", "SemiBold", 11)
    f_card_t = load_font("sans", "SemiBold", 26)
    f_stat = load_font("mono", "Medium", 16)

    d.text((48, 32), "3 Real Worlds.  2,097 FPS.", font=f_h1, fill=INK)
    draw_editorial_pill(canvas, (W - 224, 38), "321M V-JEPA 2", BLUE_TINT, BLUE_INK, f_pill, pad_x=15, pad_y=7)

    csz, cy = 374, 118
    xs = [48, 453, 858]
    cards = [
        ("robo", "LIBERO", "+13.5% Rollout", BLUE),
        ("gaming", "ViZDoom", "+24.1% Rollout", GREEN),
        ("cua", "Skydive CUA", "80.3% Action Acc", ORANGE),
    ]
    for ci, (key, title, stat, accent) in enumerate(cards):
        x0 = xs[ci]
        rgb, hm = pan[key]
        rgb_r = cv2.resize(rgb, (csz, csz), interpolation=cv2.INTER_AREA)
        hm_r = cv2.resize(hm, (csz, csz), interpolation=cv2.INTER_AREA)
        split_x = int(csz * wipe_frac)
        comp = rgb_r.copy()
        comp[:, split_x:] = hm_r[:, split_x:]

        draw_editorial_card(canvas, (x0 - 8, cy - 8, x0 + csz + 8, cy + csz + 106), radius=12, fill=PAPER, outline=RULE, outline_w=1, elevated=True)
        paste_rounded_rgba(canvas, comp, (x0, cy), (csz, csz), radius=8, nearest=False)
        d = ImageDraw.Draw(canvas)
        d.line([(x0 + split_x, cy + 2), (x0 + split_x, cy + csz - 2)], fill=PAPER, width=4)
        d.line([(x0 + split_x, cy + 2), (x0 + split_x, cy + csz - 2)], fill=accent, width=2)

        draw_editorial_pill(canvas, (x0 + 10, cy + 10), "RGB", PAPER, INK, f_tiny, border_rgb=RULE, pad_x=9, pad_y=4, alpha=238)
        draw_editorial_pill(canvas, (x0 + csz - 84, cy + 10), "LATENT", PAPER, accent, f_tiny, border_rgb=RULE, pad_x=9, pad_y=4, alpha=238)

        d = ImageDraw.Draw(canvas)
        d.text((x0 + 6, cy + csz + 16), title, font=f_card_t, fill=INK)
        d.text((x0 + 6, cy + csz + 54), stat, font=f_stat, fill=accent)

    return canvas.convert("RGB")


# ==============================================================================
# ACT 5: VISUAL QWEN3.5 x JEPA COMPLEMENTARITY (REAL ARC-AGI TASK #31)
# ==============================================================================
def render_act5_hybrid(bg_base: Image.Image, task31: Dict, prog: float) -> Image.Image:
    W, H = bg_base.size
    canvas = bg_base.copy()
    d = ImageDraw.Draw(canvas)

    f_h1 = load_font("sans", "SemiBold", 41)
    f_prompt = load_font("mono", "Medium", 14)
    f_card = load_font("sans", "SemiBold", 28)
    f_pct = load_font("sans", "Bold", 34)
    f_op = load_font("mono", "SemiBold", 14)
    f_badge = load_font("mono", "SemiBold", 15)

    d.text((48, 32), "LLM Semantics  +  JEPA Physics", font=f_h1, fill=INK)
    draw_editorial_pill(canvas, (W - 386, 36), '"Rotate 90°, then drop gravity"', ORANGE_TINT, ORANGE_INK, f_prompt, pad_x=15, pad_y=7)

    stage = 0 if prog < 0.24 else (1 if prog < 0.56 else 2)
    q_sz = 236

    # LEFT CARD: Pure Qwen3.5-2B
    lx, ly, lw, lh = 48, 112, 572, 558
    draw_editorial_card(canvas, (lx, ly, lx + lw, ly + lh), radius=12, fill=PAPER, outline=RED if stage == 2 else RULE, outline_w=2 if stage == 2 else 1)
    d = ImageDraw.Draw(canvas)
    d.text((lx + 26, ly + 22), "Qwen3.5-2B", font=f_card, fill=INK)
    d.text((lx + lw - 126, ly + 20), "32.5%", font=f_pct, fill=RED)

    q_grid = task31["start"] if stage == 0 else (task31["q_mid"] if stage == 1 else task31["q_end"])
    paste_rounded_rgba(canvas, q_grid, (lx + 26, ly + 114), (q_sz, q_sz), radius=8, nearest=True)
    paste_rounded_rgba(canvas, task31["goal"], (lx + 310, ly + 114), (q_sz, q_sz), radius=8, nearest=True)
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([lx + 26, ly + 114, lx + 26 + q_sz, ly + 114 + q_sz], radius=8, outline=RED if stage == 2 else ORANGE, width=2)
    d.rounded_rectangle([lx + 310, ly + 114, lx + 310 + q_sz, ly + 114 + q_sz], radius=8, outline=RULE, width=1)

    d.text((lx + 26, ly + 82), "GRAV_D  →  ROT90", font=f_op, fill=RED)
    d.text((lx + 310, ly + 82), "TARGET", font=f_op, fill=INK_3)
    if stage == 2:
        draw_editorial_pill(canvas, (lx + 26, ly + 378), "FAIL  ·  WRONG ORDER", RED_TINT, RED_INK, f_badge, border_rgb=RED, pad_x=14, pad_y=7)
    else:
        draw_editorial_pill(canvas, (lx + 26, ly + 378), "Step 1: GRAV_D" if stage == 1 else "Start Grid", ORANGE_TINT, ORANGE_INK, f_op, pad_x=13, pad_y=6)

    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([lx + 26, ly + lh - 58, lx + lw - 26, ly + lh - 40], radius=9, fill=PAPER_3)
    d.rounded_rectangle([lx + 26, ly + lh - 58, lx + 26 + int((lw - 52) * 0.325 * ease_out_cubic(min(1.0, prog * 1.4))), ly + lh - 40], radius=9, fill=RED)

    # RIGHT CARD: Qwen3.5 + JEPA
    rx, ry, rw, rh = 660, 112, 572, 558
    draw_editorial_card(canvas, (rx, ry, rx + rw, ry + rh), radius=12, fill=PAPER_BLUE if stage == 2 else PAPER, outline=GREEN if stage == 2 else BLUE, outline_w=2, elevated=stage == 2)
    d = ImageDraw.Draw(canvas)
    d.text((rx + 26, ry + 22), "Qwen3.5 + JEPA", font=f_card, fill=INK)
    d.text((rx + rw - 126, ry + 20), "92.5%", font=f_pct, fill=GREEN)

    j_grid = task31["start"] if stage == 0 else (task31["j_mid"] if stage == 1 else task31["j_end"])
    paste_rounded_rgba(canvas, j_grid, (rx + 26, ry + 114), (q_sz, q_sz), radius=8, nearest=True)
    paste_rounded_rgba(canvas, task31["goal"], (rx + 310, ry + 114), (q_sz, q_sz), radius=8, nearest=True)
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([rx + 26, ry + 114, rx + 26 + q_sz, ry + 114 + q_sz], radius=8, outline=GREEN if stage == 2 else BLUE, width=2)
    d.rounded_rectangle([rx + 310, ry + 114, rx + 310 + q_sz, ry + 114 + q_sz], radius=8, outline=GREEN if stage == 2 else RULE, width=2 if stage == 2 else 1)

    d.text((rx + 26, ry + 82), "ROT90  →  GRAV_D", font=f_op, fill=GREEN)
    d.text((rx + 310, ry + 82), "TARGET", font=f_op, fill=GREEN if stage == 2 else INK_3)
    if stage == 2:
        draw_editorial_pill(canvas, (rx + 26, ry + 378), "SOLVED  ·  EXACT MATCH  (15.3 ms)", GREEN_TINT, GREEN_INK, f_badge, border_rgb=GREEN, pad_x=14, pad_y=7)
    else:
        draw_editorial_pill(canvas, (rx + 26, ry + 378), "Step 1: ROT90 (JEPA Verified)" if stage == 1 else "15 ms Latent Search...", BLUE_TINT, BLUE_INK, f_op, pad_x=13, pad_y=6)

    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([rx + 26, ry + rh - 58, rx + rw - 26, ry + rh - 40], radius=9, fill=PAPER_3)
    d.rounded_rectangle([rx + 26, ry + rh - 58, rx + 26 + int((rw - 52) * 0.925 * ease_out_cubic(min(1.0, prog * 1.4))), ry + rh - 40], radius=9, fill=GREEN)

    return canvas.convert("RGB")


# ==============================================================================
# ACT 6: SWISS-MINIMALIST LUMINOUS PAPER CLOSING CARD
# ==============================================================================
def render_act6_outro(bg_base: Image.Image) -> Image.Image:
    W, H = bg_base.size
    canvas = bg_base.copy()
    d = ImageDraw.Draw(canvas)

    # Subtle cobalt accent bar above title
    d.rounded_rectangle([W // 2 - 28, 204, W // 2 + 28, 208], radius=2, fill=BLUE)

    f_t1 = load_font("sans", "SemiBold", 76)
    f_t2 = load_font("sans", "Medium", 28)
    f_u = load_font("mono", "Regular", 18)

    t1 = "LatentDive"
    b1 = d.textbbox((0, 0), t1, font=f_t1)
    d.text(((W - (b1[2] - b1[0])) // 2, 234), t1, font=f_t1, fill=INK)

    t2 = "Fastest Search in Latent Space."
    b2 = d.textbbox((0, 0), t2, font=f_t2)
    d.text(((W - (b2[2] - b2[0])) // 2, 338), t2, font=f_t2, fill=BLUE)

    u = "github.com/WayneJin0918/LatentDive"
    bu = d.textbbox((0, 0), u, font=f_u)
    d.text(((W - (bu[2] - bu[0])) // 2, 418), u, font=f_u, fill=INK_3)
    return canvas.convert("RGB")


def add_editorial_progress_bar(frames: List[Image.Image]) -> List[Image.Image]:
    total = max(1, len(frames) - 1)
    out = []
    for i, fr in enumerate(frames):
        im = fr.copy()
        w, h = im.size
        d = ImageDraw.Draw(im)
        d.rectangle([0, h - 3, w, h], fill=RULE_2)
        pw = max(4, int(w * (i / total)))
        d.rectangle([0, h - 3, pw, h], fill=BLUE)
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


def crossfade(a: Image.Image, b: Image.Image, n: int = 6) -> List[Image.Image]:
    return [Image.blend(a, b, ease_in_out_cubic((i + 1) / (n + 1))) for i in range(n)]


def load_entropy_visual_pack(puzzles: List[Dict]) -> Dict | None:
    q_path = Path("./outputs/bestpaper_exp/entropy_qual_samples.pt")
    j_path = Path("./outputs/bestpaper_exp/stress_visual_entropy.json")
    if not (q_path.exists() and j_path.exists()):
        return None
    q = torch.load(q_path, weights_only=False)
    js = json.loads(j_path.read_text())
    k = "0.45"
    clean_p4 = ARCWorldEnv.render_rgb(puzzles[4]["g0"], size=64) if len(puzzles) > 4 else q["noisy_input"]
    return {
        "clean_input": clean_p4,
        "noisy_input": q["noisy_input"],
        "jepa_probe": q["jepa_probe"],
        "flow_pred": q["flow_pred"],
        "ar_pred": q["ar_pred"],
        "metrics_045": {
            "jepa": float(js["jepa_beam12"][k]["exact_pct"]),
            "flow": float(js["flow_diff_4step_beam12"][k]["exact_pct"]),
            "ar": float(js["vq_ar_beam12"][k]["exact_pct"]),
        },
    }


def main() -> None:
    assets = Path("./assets")
    out_tiny = Path("./outputs/tiny_benchmarks")
    tr_2048 = torch.load(out_tiny / "trace_2048_hero.pt", weights_only=False)
    macro_panels = extract_macro_panels(assets / "tri_domain_showcase.gif")
    race_puzzles, task31 = prepare_arc_race_puzzles(24)
    entropy_pack = load_entropy_visual_pack(race_puzzles)

    W, H, FPS = 1280, 720, 30
    bg = make_paper_bg(W, H)

    a1 = [render_act1_race(bg, race_puzzles, i / 155.0) for i in range(156)]
    a2 = [render_act2_2048(bg, tr_2048, i / 137.0) for i in range(138)]
    a3_ent = [render_act3_entropy(bg, entropy_pack, i / 119.0) for i in range(120)] if entropy_pack else []
    a4 = [render_act4_realworld(bg, macro_panels, i / 125.0) for i in range(126)]
    a5 = [render_act5_hybrid(bg, task31, i / 137.0) for i in range(138)]
    a6 = [render_act6_outro(bg) for _ in range(72)]

    acts = [a1, a2] + ([a3_ent] if a3_ent else []) + [a4, a5, a6]
    all_frames: List[Image.Image] = []
    for ai, seq in enumerate(acts):
        all_frames.extend(seq)
        if ai < len(acts) - 1:
            all_frames.extend(crossfade(seq[-1], acts[ai + 1][0], 6))

    a1[int(len(a1) * 0.78)].save(assets / "card_reply1_speed_search.png")
    render_act4_realworld(bg, macro_panels, 0.175).save(assets / "card_reply2_realworld_v2.png")
    a2[int(len(a2) * 0.70)].save(assets / "card_reply3b_2048_mindseye.png")
    if a3_ent:
        a3_ent[-1].save(assets / "card_reply4_entropy_stress.png")
    a5[-1].save(assets / "card_reply5b_qwen_jepa_synergy.png")
    a1[int(len(a1) * 0.78)].save(assets / "latentdive_x_demo_poster.png")

    all_bar = add_editorial_progress_bar(all_frames)
    out_mp4 = assets / "latentdive_x_demo.mp4"
    encode_h264_ffmpeg(all_bar, out_mp4, fps=FPS)
    print(f"[CinemaDemo Editorial] Encoded {len(all_bar)} frames ({len(all_bar)/FPS:.1f}s H.264 30fps) -> {out_mp4} ({out_mp4.stat().st_size/1024/1024:.2f} MB)")

    gif_idx = np.linspace(20, len(all_bar) - 36, 44, dtype=int)
    gif_frs = [all_bar[int(i)].resize((960, 540), Image.LANCZOS) for i in gif_idx]
    gif_out = assets / "latentdive_beta_hero.gif"
    gif_frs[0].save(gif_out, save_all=True, append_images=gif_frs[1:], duration=210, loop=0, optimize=True)
    print(f"[CinemaDemo Editorial] Saved editorial README GIF -> {gif_out}")


if __name__ == "__main__":
    main()
