"""Gen-2 Cinema Trailer (25.5s @ 30fps H.264) & Studio Cards for LatentDive v0.2.0-beta.

Built on the Gen-2 Typography & Glassmorphism Engine (scripts/demo_gfx.py):
  - Authentic open-source variable fonts: Space Grotesk + Inter + JetBrains Mono
  - Floating frosted glass cards with soft Gaussian depth shadows & 1px specular rims
  - Glossy 2x-supersampled gradient 2048 tiles + neon shockwave merge rings
  - Ultra-minimal visual-first aesthetic: 90% motion, <8 words/scene, zero text walls

6 Visual Acts (~25.5s @ 30fps):
  - Act 1 (5.2s): LIVE 4-WAY WALL-CLOCK RACE — JEPA (30.7ms) vs FlowDiff (336ms) vs Qwen3.5-2B (496ms) vs VQ-AR (996ms)
  - Act 2 (4.6s): GEN-2 GLOSSY 2048 CLIMAX (512+512->1024) + 2x2 Mind's Eye 4-Future Dreams
  - Act 3 (4.0s): VISUAL ENTROPY IMMUNITY — Real Flickering Noisy-BG ARC-AGI (JEPA vs FlowDiff vs VQ-AR)
  - Act 4 (4.2s): 3 REAL WORLDS (LIBERO · ViZDoom · Skydive CUA · 2,097 FPS) Neon Laser Split-Wipe
  - Act 5 (4.6s): VISUAL Qwen3.5 x JEPA COMPLEMENTARITY — Real ARC-AGI Task #31 (ROT90 vs GRAV_D)
  - Act 6 (2.4s): Apple-Minimalist Obsidian Closing Card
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
from PIL import Image, ImageDraw, ImageFilter

from latentdive.envs.arc_agi import ARC_ACTION_NAMES, ARCWorldEnv, apply_arc_primitive
from scripts.demo_gfx import (
    AMBER,
    BG,
    BORDER_SOFT,
    CYAN,
    EMERALD,
    GLASS_FILL,
    GLOSS_TILES,
    INDIGO,
    MUTED,
    PINK,
    SOFT_WHITE,
    WHITE,
    draw_ambient_bloom,
    draw_glass_card,
    draw_nextgen_2048_board,
    draw_pill_rgba,
    draw_vector_arrow,
    ease_in_out_cubic,
    ease_out_cubic,
    load_font,
    make_cinema_bg,
    paste_rounded_rgba,
)


def draw_glow_line_rgba(canvas: Image.Image, pts: List[Tuple[float, float]], color: Tuple[int, int, int], width: int = 3) -> None:
    glow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(glow).line(pts, fill=(*color, 210), width=width + 7)
    glow = glow.filter(ImageFilter.GaussianBlur(radius=5))
    canvas.alpha_composite(glow)
    ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(ov).line(pts, fill=(*color, 255), width=width)
    canvas.alpha_composite(ov)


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
# ACT 1: LIVE 4-WAY WALL-CLOCK SPEED RACE (GEN-2 GLASSMORPHISM)
# ==============================================================================
def render_act1_race(bg_base: Image.Image, puzzles: List[Dict], prog: float) -> Image.Image:
    W, H = bg_base.size
    canvas = bg_base.copy()
    d = ImageDraw.Draw(canvas)

    t_ms = prog * 1060.0

    # Minimal Header: 4 words + crisp JetBrains Mono stopwatch
    f_h1 = load_font("display", "Bold", 46)
    f_clk = load_font("mono", "Bold", 28)
    d.text((48, 30), "Same Puzzles.  Real Time.", font=f_h1, fill=WHITE)

    clk = f"{int(t_ms):4d} ms"
    cbb = d.textbbox((0, 0), clk, font=f_clk)
    draw_pill_rgba(canvas, (W - 48 - (cbb[2] - cbb[0] + 34), 34), clk, CYAN, f_clk, bg_alpha=36, pad_x=17, pad_y=8)

    col_w, gap, cy, ch, img_sz = 278, 24, 114, 556, 242
    rng = np.random.default_rng(42)
    noise_rgb = rng.integers(22, 226, size=(img_sz, img_sz, 3), dtype=np.uint8)

    lanes = [
        ("JEPA", "30.7 ms", EMERALD, 30.7, "jepa", "96.2%", "1.0x  (39.4k/s)"),
        ("Flow-Diffusion", "336 ms", INDIGO, 336.1, "diff", "91.2%", "11x slower"),
        ("Qwen3.5-2B", "496 ms", AMBER, 496.0, "vlm", "2.5% vis", "16x slower"),
        ("VQ-AR GPT", "996 ms", PINK, 996.2, "ar", "67.5%", "34x slower"),
    ]

    f_name = load_font("display", "Bold", 23)
    f_lat = load_font("mono", "Bold", 14)
    f_tag = load_font("mono", "Bold", 11)
    f_cnt = load_font("display", "Bold", 36)
    f_acc = load_font("mono", "Bold", 15)
    f_sp = load_font("mono", "Medium", 13)

    for li, (name, lat_str, accent, period_ms, kind, acc_txt, sp_tag) in enumerate(lanes):
        x0 = 48 + li * (col_w + gap)
        n_done = int(t_ms // period_ms)
        sub_p = (t_ms % period_ms) / period_ms
        puz = puzzles[n_done % len(puzzles)]

        is_jepa = kind == "jepa"
        is_flash = (is_jepa and sub_p < 0.25 and n_done > 0) or (kind == "diff" and sub_p < 0.12 and n_done > 0)

        if is_jepa:
            draw_ambient_bloom(canvas, (x0 + col_w // 2, cy + 200), 175, EMERALD, alpha=34)

        draw_glass_card(
            canvas,
            (x0, cy, x0 + col_w, cy + ch),
            radius=22,
            fill=(11, 28, 36, 232) if is_jepa else GLASS_FILL,
            outline=(*accent, 230) if (is_jepa or is_flash) else BORDER_SOFT,
            outline_w=3 if is_jepa else 2,
            shadow=True,
            glow_color=EMERALD if is_jepa else None,
        )
        d = ImageDraw.Draw(canvas)
        d.text((x0 + 18, cy + 16), name, font=f_name, fill=WHITE if is_jepa else SOFT_WHITE)
        d.text((x0 + 18, cy + 48), lat_str, font=f_lat, fill=accent)

        gx, gy = x0 + 18, cy + 82
        if is_jepa:
            vis = puz["goal"] if sub_p > 0.35 else puz["start"]
            paste_rounded_rgba(canvas, vis, (gx, gy), (img_sz, img_sz), radius=14, nearest=True)
            if sub_p > 0.35:
                ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
                ImageDraw.Draw(ov).rounded_rectangle([gx, gy, gx + img_sz, gy + img_sz], radius=14, outline=(*EMERALD, 235), width=3)
                canvas.alpha_composite(ov)
        elif kind == "diff":
            step_k = int(sub_p * 8)
            alpha = ease_out_cubic(min(1.0, (step_k + 0.5) / 8.0))
            g_arr = cv2.resize(puz["goal"], (img_sz, img_sz), interpolation=cv2.INTER_NEAREST)
            vis = np.clip(noise_rgb * (1.0 - alpha) + g_arr * alpha, 0, 255).astype(np.uint8)
            paste_rounded_rgba(canvas, vis, (gx, gy), (img_sz, img_sz), radius=14, nearest=False)
            draw_pill_rgba(canvas, (gx + 10, gy + 10), f"denoise {min(8, step_k + 1)}/8", INDIGO, f_tag, bg_alpha=215, pad_x=10, pad_y=4, dark_backdrop=True)
        elif kind == "vlm":
            paste_rounded_rgba(canvas, puz["start"], (gx, gy), (img_sz, img_sz), radius=14, nearest=True)
            tok_txt = "GRAV_D, ROT90"
            n_ch = max(1, int(sub_p * len(tok_txt)))
            draw_pill_rgba(canvas, (gx + 10, gy + img_sz - 38), tok_txt[:n_ch] + "_", AMBER, f_tag, bg_alpha=215, pad_x=10, pad_y=5, dark_backdrop=True)
        else:
            n_tok = int(sub_p * 64)
            g_arr = cv2.resize(puz["goal"], (img_sz, img_sz), interpolation=cv2.INTER_NEAREST)
            vis = np.full_like(g_arr, 14)
            cell_px = img_sz // 8
            for ti in range(min(64, n_tok)):
                rr, cc = divmod(ti, 8)
                vis[rr * cell_px : (rr + 1) * cell_px, cc * cell_px : (cc + 1) * cell_px] = g_arr[
                    rr * cell_px : (rr + 1) * cell_px, cc * cell_px : (cc + 1) * cell_px
                ]
            paste_rounded_rgba(canvas, vis, (gx, gy), (img_sz, img_sz), radius=14, nearest=True)
            draw_pill_rgba(canvas, (gx + 10, gy + 10), f"tok {n_tok}/64", PINK, f_tag, bg_alpha=215, pad_x=10, pad_y=4, dark_backdrop=True)

        d = ImageDraw.Draw(canvas)
        py_bar = gy + img_sz + 18
        d.rounded_rectangle([gx, py_bar, gx + img_sz, py_bar + 8], radius=4, fill=(22, 33, 56))
        d.rounded_rectangle([gx, py_bar, gx + max(8, int(img_sz * sub_p)), py_bar + 8], radius=4, fill=accent)

        cnt_txt = f"{n_done} done" if kind == "vlm" else f"{n_done} solved"
        d.text((gx, py_bar + 24), cnt_txt, font=f_cnt, fill=accent if is_jepa else WHITE)
        d.text((gx, py_bar + 78), f"ARC-AGI  {acc_txt}", font=f_acc, fill=accent)
        d.text((gx, cy + ch - 36), sp_tag, font=f_sp, fill=EMERALD if is_jepa else MUTED)

    return canvas.convert("RGB")


# ==============================================================================
# ACT 2: GEN-2 GLOSSY 2048 CLIMAX (512+512 -> 1024) + 2x2 MIND'S EYE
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

    # MASSIVE 588x588 Gen-2 Glossy 2048 Board
    bx, by, bsz = 48, 56, 588
    draw_nextgen_2048_board(canvas, board, (bx, by), size=bsz, merged_mask=m_mask, pulse=pulse)

    f_score = load_font("display", "Bold", 62)
    f_badge = load_font("sans", "ExtraBold", 21)
    f_mono_sm = load_font("mono", "Bold", 14)
    f_mono_md = load_font("mono", "Bold", 18)

    d = ImageDraw.Draw(canvas)
    if idx == peak_i and rew >= 256:
        btxt = f"+{rew}" if show_post else f"+{rew}?"
        bb = d.textbbox((0, 0), btxt, font=f_mono_md)
        draw_pill_rgba(
            canvas,
            (bx + (bsz - (bb[2] - bb[0] + 30)) // 2, by - 18),
            btxt,
            EMERALD if show_post else AMBER,
            f_mono_md,
            bg_alpha=95,
            pad_x=15,
            pad_y=5,
        )

    rx, rw = 668, W - 668 - 48
    d = ImageDraw.Draw(canvas)
    d.text((rx, 46), f"{sc:,}", font=f_score, fill=WHITE)

    # Glossy max-tile pill badge
    top_c, _, txt_c, glow_c = GLOSS_TILES.get(max_t, (CYAN, CYAN, BG, CYAN))
    b_x0, b_y0, b_x1, b_y1 = rx + rw - 196, 54, rx + rw - 104, 112
    if glow_c is not None:
        draw_ambient_bloom(canvas, ((b_x0 + b_x1) // 2, (b_y0 + b_y1) // 2), 62, glow_c, alpha=72)
    ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle([b_x0, b_y0, b_x1, b_y1], radius=14, fill=(*top_c, 255), outline=(255, 255, 255, 190), width=2)
    mts = str(max_t)
    mbb = od.textbbox((0, 0), mts, font=f_badge)
    od.text(((b_x0 + b_x1 - (mbb[2] - mbb[0])) // 2 - mbb[0], (b_y0 + b_y1 - (mbb[3] - mbb[1])) // 2 - mbb[1]), mts, font=f_badge, fill=(*txt_c, 255))
    canvas.alpha_composite(ov)
    draw_pill_rgba(canvas, (rx + rw - 92, 68), "14.7ms", EMERALD, f_mono_sm, bg_alpha=44, pad_x=12, pad_y=6)

    d = ImageDraw.Draw(canvas)
    d.text((rx + 2, 132), "2048  ·  MIND'S EYE", font=f_mono_sm, fill=CYAN)

    cw, ch, gap, my0 = 272, 228, 20, 166
    pos4 = [(rx, my0), (rx + cw + gap, my0), (rx, my0 + ch + 20), (rx + cw + gap, my0 + ch + 20)]
    for ai in range(4):
        px, py = pos4[ai]
        win = ai == act
        leg = bool(legal[ai])
        if win:
            draw_ambient_bloom(canvas, (px + cw // 2, py + ch // 2), 140, EMERALD, alpha=48)
        draw_glass_card(
            canvas,
            (px, py, px + cw, py + ch),
            radius=18,
            fill=(10, 34, 40, 232) if win else GLASS_FILL,
            outline=(*EMERALD, 235) if win else (BORDER_SOFT if leg else (72, 36, 48, 130)),
            outline_w=3 if win else 1,
            shadow=True,
            glow_color=EMERALD if win else None,
        )
        paste_rounded_rgba(canvas, dreams4[ai], (px + 14, py + 16), (176, 176), radius=12, nearest=True, dim=1.0 if leg else 0.34)
        draw_vector_arrow(canvas, (px + 228, py + 44), ai, size=32, color=EMERALD if win else (WHITE if leg else (92, 58, 72)))

        pr = float(q_probs[ai]) if leg else 0.0
        bx_v, by_t, by_b = px + 221, py + 80, py + 196
        d = ImageDraw.Draw(canvas)
        d.rounded_rectangle([bx_v, by_t, bx_v + 14, by_b], radius=7, fill=(20, 32, 54))
        fill_h = max(10, int((by_b - by_t) * pr))
        bar_c = EMERALD if win else CYAN
        if win:
            draw_ambient_bloom(canvas, (bx_v + 7, by_b - fill_h // 2), 26, EMERALD, alpha=70)
        d = ImageDraw.Draw(canvas)
        d.rounded_rectangle([bx_v, by_b - fill_h, bx_v + 14, by_b], radius=7, fill=bar_c)

    return canvas.convert("RGB")


# ==============================================================================
# ACT 3: VISUAL ENTROPY IMMUNITY (NOISY PIXELS -> CLEAN PHYSICS!)
# ==============================================================================
def render_act3_entropy(bg_base: Image.Image, entropy_data: Dict, prog: float) -> Image.Image:
    W, H = bg_base.size
    canvas = bg_base.copy()
    d = ImageDraw.Draw(canvas)

    f_h1 = load_font("display", "Bold", 46)
    f_sub = load_font("mono", "Bold", 15)
    f_lbl = load_font("display", "Bold", 24)
    f_big = load_font("display", "Bold", 40)
    f_tiny = load_font("mono", "Bold", 12)

    d.text((48, 30), "Noisy Pixels.  11× Faster.", font=f_h1, fill=WHITE)
    draw_pill_rgba(canvas, (W - 284, 38), "BG NOISE  σ = 0.45", AMBER, f_sub, bg_alpha=44, pad_x=16, pad_y=7)

    # Left Hero Card: Live flickering stochastic noisy-background ARC-AGI observation!
    lx, ly, lw, lh = 48, 114, 412, 556
    draw_glass_card(canvas, (lx, ly, lx + lw, ly + lh), radius=22, fill=GLASS_FILL, outline=BORDER_SOFT, outline_w=2, shadow=True)

    # Animate live flickering background noise every 3 frames so viewer SEES high-entropy wallpaper!
    base_in = entropy_data["noisy_input"].copy()
    flick_seed = int(prog * 40)
    rng_f = np.random.default_rng(700 + flick_seed)
    # Dark pixels in original ARC-AGI are < 0.18; noisy_input already has noise up to 0.45 on bg.
    # Re-synthesize crisp animated noise on bg cells where original clean_input was dark!
    if "clean_input" in entropy_data:
        cl = entropy_data["clean_input"].astype(np.float32) / 255.0
        bg_m = (cl.max(axis=-1, keepdims=True) < 0.18).astype(np.float32)
        fl = np.clip(cl + bg_m * rng_f.uniform(0.0, 0.45, size=cl.shape), 0.0, 1.0)
        vis_in = (fl * 255).astype(np.uint8)
    else:
        vis_in = base_in

    paste_rounded_rgba(canvas, vis_in, (lx + 26, ly + 66), (360, 360), radius=16, nearest=True)
    d = ImageDraw.Draw(canvas)
    d.text((lx + 26, ly + 22), "STOCHASTIC INPUT", font=f_sub, fill=AMBER)
    draw_pill_rgba(canvas, (lx + 26, ly + 446), "Unpredictable BG Entropy", AMBER, f_tiny, bg_alpha=38, pad_x=12, pad_y=5)
    d.text((lx + 26, ly + 492), "Foreground: ARC Rules", font=f_sub, fill=SOFT_WHITE)
    d.text((lx + 26, ly + 518), "Background: Random Flicker", font=f_tiny, fill=MUTED)

    # Right Stack: 3 Sleek Horizontal Glass Comparison Cards (JEPA vs FlowDiff vs VQ-AR)
    rx, rw = 488, W - 488 - 48
    ch, cgap = 172, 20
    metrics = entropy_data["metrics_045"]
    rows = [
        ("JEPA  (Latent)", metrics["jepa"], EMERALD, entropy_data["jepa_probe"], "Ignores static · 30 ms (11× faster)", True),
        ("Flow-Diffusion  (Pixel)", metrics["flow"], INDIGO, entropy_data["flow_pred"], "Denoises to mean gray · 336 ms", False),
        ("VQ-AR GPT  (Token)", metrics["ar"], PINK, entropy_data["ar_pred"], "Discrete codebook collapses · 996 ms", False),
    ]

    bar_anim = ease_out_cubic(min(1.0, prog * 1.6))
    for ri, (title, pct, accent, pred_img, note, is_win) in enumerate(rows):
        ry = ly + ri * (ch + cgap)
        if is_win:
            draw_ambient_bloom(canvas, (rx + rw // 2, ry + ch // 2), 185, EMERALD, alpha=38)
        draw_glass_card(
            canvas,
            (rx, ry, rx + rw, ry + ch),
            radius=20,
            fill=(10, 32, 38, 232) if is_win else GLASS_FILL,
            outline=(*accent, 230) if is_win else BORDER_SOFT,
            outline_w=3 if is_win else 2,
            shadow=True,
            glow_color=EMERALD if is_win else None,
        )
        # Real decoded prediction / probe patch!
        paste_rounded_rgba(canvas, pred_img, (rx + 18, ry + 18), (136, 136), radius=12, nearest=True)
        ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        ImageDraw.Draw(ov).rounded_rectangle([rx + 18, ry + 18, rx + 154, ry + 154], radius=12, outline=(*accent, 200), width=2)
        canvas.alpha_composite(ov)

        tx = rx + 176
        d = ImageDraw.Draw(canvas)
        d.text((tx, ry + 20), title, font=f_lbl, fill=WHITE if is_win else SOFT_WHITE)
        d.text((tx, ry + 56), note, font=f_tiny, fill=accent if is_win else MUTED)

        # Big Accuracy Number right-aligned
        pct_s = f"{pct:.1f}%"
        pbb = d.textbbox((0, 0), pct_s, font=f_big)
        d.text((rx + rw - 26 - (pbb[2] - pbb[0]), ry + 20), pct_s, font=f_big, fill=accent)

        # Smooth animated accuracy bar
        bx0, bx1, by0 = tx, rx + rw - 26, ry + 112
        d.rounded_rectangle([bx0, by0, bx1, by0 + 22], radius=11, fill=(20, 31, 52))
        fw = max(14, int((bx1 - bx0) * (pct / 100.0) * bar_anim))
        d.rounded_rectangle([bx0, by0, bx0 + fw, by0 + 22], radius=11, fill=accent)

    return canvas.convert("RGB")


# ==============================================================================
# ACT 4: REAL-WORLD 321M V-JEPA 2 — FULL-BLEED VFX NEON SCANLINE
# ==============================================================================
def render_act4_realworld(bg_base: Image.Image, macro_panels: List[Dict], prog: float) -> Image.Image:
    W, H = bg_base.size
    canvas = bg_base.copy()
    d = ImageDraw.Draw(canvas)

    idx = int(prog * (len(macro_panels) - 1))
    pan = macro_panels[idx]
    wipe_frac = 0.5 + 0.42 * math.sin(prog * 2.0 * math.pi - math.pi * 0.35)

    f_h1 = load_font("display", "Bold", 46)
    f_pill = load_font("mono", "Bold", 15)
    f_tiny = load_font("mono", "Bold", 11)
    f_card_t = load_font("display", "Bold", 28)
    f_stat = load_font("mono", "Bold", 17)

    d.text((48, 30), "3 Real Worlds.  2,097 FPS.", font=f_h1, fill=WHITE)
    draw_pill_rgba(canvas, (W - 236, 38), "321M V-JEPA 2", CYAN, f_pill, bg_alpha=42, pad_x=16, pad_y=7)

    csz, cy = 374, 120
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

        draw_glass_card(
            canvas,
            (x0 - 8, cy - 8, x0 + csz + 8, cy + csz + 108),
            radius=22,
            fill=GLASS_FILL,
            outline=(*accent, 210),
            outline_w=2,
            shadow=True,
        )
        paste_rounded_rgba(canvas, comp, (x0, cy), (csz, csz), radius=14, nearest=False)
        draw_glow_line_rgba(canvas, [(x0 + split_x, cy + 4), (x0 + split_x, cy + csz - 4)], accent, width=3)

        draw_pill_rgba(canvas, (x0 + 12, cy + 12), "RGB", WHITE, f_tiny, bg_alpha=215, pad_x=10, pad_y=4, dark_backdrop=True)
        draw_pill_rgba(canvas, (x0 + csz - 86, cy + 12), "LATENT", accent, f_tiny, bg_alpha=215, pad_x=10, pad_y=4, dark_backdrop=True)

        d = ImageDraw.Draw(canvas)
        d.text((x0 + 8, cy + csz + 16), title, font=f_card_t, fill=WHITE)
        d.text((x0 + 8, cy + csz + 56), stat, font=f_stat, fill=accent)

    return canvas.convert("RGB")


# ==============================================================================
# ACT 5: VISUAL QWEN3.5 x JEPA COMPLEMENTARITY (REAL ARC-AGI TASK #31)
# ==============================================================================
def render_act5_hybrid(bg_base: Image.Image, task31: Dict, prog: float) -> Image.Image:
    W, H = bg_base.size
    canvas = bg_base.copy()
    d = ImageDraw.Draw(canvas)

    f_h1 = load_font("display", "Bold", 44)
    f_prompt = load_font("mono", "Bold", 15)
    f_card = load_font("display", "Bold", 30)
    f_pct = load_font("display", "Bold", 36)
    f_op = load_font("mono", "Bold", 15)
    f_badge = load_font("mono", "Bold", 16)

    d.text((48, 30), "LLM Semantics  +  JEPA Physics", font=f_h1, fill=WHITE)
    draw_pill_rgba(canvas, (W - 394, 36), '"Rotate 90°, then drop gravity"', AMBER, f_prompt, bg_alpha=40, pad_x=16, pad_y=8)

    stage = 0 if prog < 0.24 else (1 if prog < 0.56 else 2)
    q_sz = 236

    # LEFT CARD: Pure Qwen3.5-2B (Wrong Order -> FAIL)
    lx, ly, lw, lh = 48, 116, 572, 554
    draw_glass_card(
        canvas,
        (lx, ly, lx + lw, ly + lh),
        radius=24,
        fill=GLASS_FILL,
        outline=(*PINK, 225) if stage == 2 else BORDER_SOFT,
        outline_w=3 if stage == 2 else 2,
        shadow=True,
        glow_color=PINK if stage == 2 else None,
    )
    d = ImageDraw.Draw(canvas)
    d.text((lx + 26, ly + 22), "Qwen3.5-2B", font=f_card, fill=WHITE)
    d.text((lx + lw - 134, ly + 20), "32.5%", font=f_pct, fill=PINK)

    q_grid = task31["start"] if stage == 0 else (task31["q_mid"] if stage == 1 else task31["q_end"])
    paste_rounded_rgba(canvas, q_grid, (lx + 26, ly + 114), (q_sz, q_sz), radius=14, nearest=True)
    paste_rounded_rgba(canvas, task31["goal"], (lx + 310, ly + 114), (q_sz, q_sz), radius=14, nearest=True)
    ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle([lx + 26, ly + 114, lx + 26 + q_sz, ly + 114 + q_sz], radius=14, outline=(*(PINK if stage == 2 else AMBER), 235), width=3)
    od.rounded_rectangle([lx + 310, ly + 114, lx + 310 + q_sz, ly + 114 + q_sz], radius=14, outline=BORDER_SOFT, width=2)
    canvas.alpha_composite(ov)

    d = ImageDraw.Draw(canvas)
    d.text((lx + 26, ly + 82), "GRAV_D  →  ROT90", font=f_op, fill=PINK)
    d.text((lx + 310, ly + 82), "TARGET", font=f_op, fill=MUTED)
    if stage == 2:
        draw_pill_rgba(canvas, (lx + 26, ly + 376), "FAIL  ·  WRONG ORDER", PINK, f_badge, bg_alpha=68, pad_x=16, pad_y=8)
    else:
        draw_pill_rgba(canvas, (lx + 26, ly + 376), "Step 1: GRAV_D" if stage == 1 else "Start Grid", AMBER, f_op, bg_alpha=44, pad_x=14, pad_y=7)

    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([lx + 26, ly + lh - 64, lx + lw - 26, ly + lh - 38], radius=13, fill=(20, 31, 52))
    d.rounded_rectangle([lx + 26, ly + lh - 64, lx + 26 + int((lw - 52) * 0.325 * ease_out_cubic(min(1.0, prog * 1.4))), ly + lh - 38], radius=13, fill=PINK)

    # RIGHT CARD: Qwen3.5 + JEPA (15.3 ms Latent Verify -> EXACT MATCH)
    rx, ry, rw, rh = 660, 116, 572, 554
    if stage == 2:
        draw_ambient_bloom(canvas, (rx + rw // 2, ry + rh // 2), 230, EMERALD, alpha=42)
    draw_glass_card(
        canvas,
        (rx, ry, rx + rw, ry + rh),
        radius=24,
        fill=(10, 30, 38, 232) if stage == 2 else GLASS_FILL,
        outline=(*EMERALD, 235) if stage == 2 else (*CYAN, 210),
        outline_w=3,
        shadow=True,
        glow_color=EMERALD if stage == 2 else None,
    )
    d = ImageDraw.Draw(canvas)
    d.text((rx + 26, ry + 22), "Qwen3.5 + JEPA", font=f_card, fill=WHITE)
    d.text((rx + rw - 134, ry + 20), "92.5%", font=f_pct, fill=EMERALD)

    j_grid = task31["start"] if stage == 0 else (task31["j_mid"] if stage == 1 else task31["j_end"])
    paste_rounded_rgba(canvas, j_grid, (rx + 26, ry + 114), (q_sz, q_sz), radius=14, nearest=True)
    paste_rounded_rgba(canvas, task31["goal"], (rx + 310, ry + 114), (q_sz, q_sz), radius=14, nearest=True)
    ov2 = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od2 = ImageDraw.Draw(ov2)
    od2.rounded_rectangle([rx + 26, ry + 114, rx + 26 + q_sz, ry + 114 + q_sz], radius=14, outline=(*(EMERALD if stage == 2 else CYAN), 240), width=3)
    od2.rounded_rectangle([rx + 310, ry + 114, rx + 310 + q_sz, ry + 114 + q_sz], radius=14, outline=(*EMERALD, 235) if stage == 2 else BORDER_SOFT, width=3 if stage == 2 else 2)
    canvas.alpha_composite(ov2)

    d = ImageDraw.Draw(canvas)
    d.text((rx + 26, ry + 82), "ROT90  →  GRAV_D", font=f_op, fill=EMERALD)
    d.text((rx + 310, ry + 82), "TARGET", font=f_op, fill=EMERALD if stage == 2 else MUTED)
    if stage == 2:
        draw_pill_rgba(canvas, (rx + 26, ry + 376), "SOLVED  ·  EXACT MATCH  (15.3 ms)", EMERALD, f_badge, bg_alpha=68, pad_x=16, pad_y=8)
    else:
        draw_pill_rgba(canvas, (rx + 26, ry + 376), "Step 1: ROT90 (JEPA Verified)" if stage == 1 else "15 ms Latent Search...", CYAN, f_op, bg_alpha=44, pad_x=14, pad_y=7)

    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([rx + 26, ry + rh - 64, rx + rw - 26, ry + rh - 38], radius=13, fill=(20, 31, 52))
    d.rounded_rectangle([rx + 26, ry + rh - 64, rx + 26 + int((rw - 52) * 0.925 * ease_out_cubic(min(1.0, prog * 1.4))), ry + rh - 38], radius=13, fill=EMERALD)

    return canvas.convert("RGB")


# ==============================================================================
# ACT 6: APPLE-MINIMALIST OBSIDIAN CLOSING CARD
# ==============================================================================
def render_act6_outro(bg_base: Image.Image) -> Image.Image:
    W, H = bg_base.size
    canvas = bg_base.copy()
    draw_ambient_bloom(canvas, (W // 2, H // 2 - 20), 340, CYAN, alpha=42)
    draw_ambient_bloom(canvas, (W // 2 + 120, H // 2 + 40), 260, EMERALD, alpha=28)

    d = ImageDraw.Draw(canvas)
    f_t1 = load_font("display", "Bold", 82)
    f_t2 = load_font("sans", "SemiBold", 30)
    f_u = load_font("mono", "Medium", 19)

    t1 = "LatentDive"
    b1 = d.textbbox((0, 0), t1, font=f_t1)
    d.text(((W - (b1[2] - b1[0])) // 2, 224), t1, font=f_t1, fill=WHITE)

    t2 = "Fastest Search in Latent Space."
    b2 = d.textbbox((0, 0), t2, font=f_t2)
    d.text(((W - (b2[2] - b2[0])) // 2, 336), t2, font=f_t2, fill=EMERALD)

    u = "github.com/WayneJin0918/LatentDive"
    bu = d.textbbox((0, 0), u, font=f_u)
    d.text(((W - (bu[2] - bu[0])) // 2, 422), u, font=f_u, fill=MUTED)
    return canvas.convert("RGB")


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
        d.rectangle([max(0, pw - 96), h - 4, pw, h], fill=EMERALD)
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
    # Clean puzzle #4 start grid for realistic animated background noise flickering!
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
    bg = make_cinema_bg(W, H)

    a1 = [render_act1_race(bg, race_puzzles, i / 155.0) for i in range(156)]      # 5.2s
    a2 = [render_act2_2048(bg, tr_2048, i / 137.0) for i in range(138)]           # 4.6s
    a3_ent = [render_act3_entropy(bg, entropy_pack, i / 119.0) for i in range(120)] if entropy_pack else []
    a4 = [render_act4_realworld(bg, macro_panels, i / 125.0) for i in range(126)] # 4.2s
    a5 = [render_act5_hybrid(bg, task31, i / 137.0) for i in range(138)]          # 4.6s
    a6 = [render_act6_outro(bg) for _ in range(72)]                               # 2.4s

    acts = [a1, a2] + ([a3_ent] if a3_ent else []) + [a4, a5, a6]
    all_frames: List[Image.Image] = []
    for ai, seq in enumerate(acts):
        all_frames.extend(seq)
        if ai < len(acts) - 1:
            all_frames.extend(crossfade(seq[-1], acts[ai + 1][0], 6))

    # Export Gen-2 Studio Cards for X Replies & README!
    a1[int(len(a1) * 0.78)].save(assets / "card_reply1_speed_search.png")
    render_act4_realworld(bg, macro_panels, 0.175).save(assets / "card_reply2_realworld_v2.png")
    a2[int(len(a2) * 0.70)].save(assets / "card_reply3b_2048_mindseye.png")
    if a3_ent:
        a3_ent[-1].save(assets / "card_reply4_entropy_stress.png")
    a5[-1].save(assets / "card_reply5b_qwen_jepa_synergy.png")
    a1[int(len(a1) * 0.78)].save(assets / "latentdive_x_demo_poster.png")

    all_bar = add_cinema_progress_bar(all_frames)
    out_mp4 = assets / "latentdive_x_demo.mp4"
    encode_h264_ffmpeg(all_bar, out_mp4, fps=FPS)
    print(f"[CinemaDemo Gen-2] Encoded {len(all_bar)} frames ({len(all_bar)/FPS:.1f}s H.264 30fps) -> {out_mp4} ({out_mp4.stat().st_size/1024/1024:.2f} MB)")

    gif_idx = np.linspace(20, len(all_bar) - 36, 44, dtype=int)
    gif_frs = [all_bar[int(i)].resize((960, 540), Image.LANCZOS) for i in gif_idx]
    gif_out = assets / "latentdive_beta_hero.gif"
    gif_frs[0].save(gif_out, save_all=True, append_images=gif_frs[1:], duration=210, loop=0, optimize=True)
    print(f"[CinemaDemo Gen-2] Saved sleek README GIF -> {gif_out}")


if __name__ == "__main__":
    main()
