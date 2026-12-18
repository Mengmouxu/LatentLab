"""Gen-2 Cinema 60.0-Second Uncut 2048 Live Mind's Eye Demo (Space Grotesk + Inter + JetBrains Mono).

Upgrades visual craft by an entire generation:
  - Space Grotesk + Inter ExtraBold + JetBrains Mono variable typography
  - Glossy 2x-supersampled gradient 2048 tiles + elastic merge pop + neon shockwave rings
  - Soft Gaussian drop shadows, glassmorphic specular card rims, and radial emerald blooms
  - Smoothly rolling score odometer & exponentially smoothed liquid-neon Q-bars
  - 90% pure visual motion (<8 words on screen) across EXACTLY 60.00s (1,800 frames @ 30fps H.264).
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

from scripts.demo_gfx import (
    AMBER,
    BG,
    BORDER_SOFT,
    CYAN,
    EMERALD,
    GLASS_FILL,
    GLOSS_TILES,
    MUTED,
    PINK,
    WHITE,
    draw_ambient_bloom,
    draw_glass_card,
    draw_nextgen_2048_board,
    draw_pill_rgba,
    draw_vector_arrow,
    ease_out_cubic,
    load_font,
    make_cinema_bg,
    paste_rounded_rgba,
)


def build_adaptive_timeline(trace: Dict, gameplay_frames: int) -> List[Tuple[int, float, bool]]:
    n_moves = int(trace["n_moves"])
    rewards = trace["rewards"]
    boards = trace["boards"]

    weights = np.ones(n_moves, dtype=np.float64)
    hero_flags = np.zeros(n_moves, dtype=bool)
    running_max = int(boards[0].max())
    for t in range(n_moves):
        new_max = int(boards[t + 1].max())
        rew = int(rewards[t])
        is_new_mile = new_max > running_max and new_max >= 64
        if is_new_mile and new_max >= 256:
            weights[t] = 19.0
            hero_flags[t] = True
        elif is_new_mile and new_max >= 128:
            weights[t] = 11.0
            hero_flags[t] = True
        elif rew >= 256:
            weights[t] = 13.0
            hero_flags[t] = True
        elif rew >= 128:
            weights[t] = 6.5
            hero_flags[t] = True
        elif rew >= 64:
            weights[t] = 2.8
        elif rew >= 32:
            weights[t] = 1.6
        elif t >= n_moves - 16:
            weights[t] = 2.2
        running_max = max(running_max, new_max)

    raw_alloc = weights / weights.sum() * gameplay_frames
    alloc = np.maximum(1, np.floor(raw_alloc).astype(int))
    diff = gameplay_frames - int(alloc.sum())
    if diff > 0:
        for idx in np.argsort(-(raw_alloc - np.floor(raw_alloc)))[:diff]:
            alloc[idx] += 1
    elif diff < 0:
        rem = -diff
        for idx in np.argsort(-(alloc - hero_flags.astype(int) * 100)):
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
            timeline.append((t, (j + 0.5) / k, is_h))
    while len(timeline) < gameplay_frames:
        timeline.append((n_moves - 1, 1.0, False))
    return timeline[:gameplay_frames]


def render_frame(
    bg: Image.Image,
    trace: Dict,
    move_idx: int,
    local_p: float,
    is_hero_merge: bool,
    frame_idx: int,
    total_frames: int,
    milestone_frames: Dict[int, int],
    smooth_q: np.ndarray,
    disp_score: int,
) -> Image.Image:
    W, H = bg.size
    canvas = bg.copy()

    show_post = local_p >= 0.42
    board = trace["boards"][move_idx + 1] if show_post else trace["boards"][move_idx]
    max_tile = int(board.max())
    act = int(trace["acts"][move_idx])
    rew = int(trace["rewards"][move_idx])
    plan_ms = float(trace["plan_ms"][move_idx])
    legal = trace["legal"][move_idx]
    dreams4 = trace["dreams4"][move_idx]
    raw64 = trace["raw64"][move_idx]
    m_mask = trace["merged_masks"][move_idx] if show_post else None
    pulse = max(0.0, 1.0 - (local_p - 0.42) / 0.58) if (show_post and rew >= 8) else 0.0

    # --- LEFT ZONE: MASSIVE 576x576 GLOSSY 2048 BOARD ---
    bx, by, bsz = 46, 38, 576
    draw_nextgen_2048_board(canvas, board, (bx, by), size=bsz, merged_mask=m_mask, pulse=pulse)

    # Floating minimalist merge pop ONLY on major merges
    if is_hero_merge and rew >= 128:
        badge_txt = f"+{rew}" if show_post else f"+{rew}?"
        b_col = EMERALD if show_post else AMBER
        fo_b = load_font("mono", "Bold", 17)
        bb = ImageDraw.Draw(canvas).textbbox((0, 0), badge_txt, font=fo_b)
        bw = (bb[2] - bb[0]) + 32
        draw_pill_rgba(canvas, (bx + (bsz - bw) // 2, by - 16), badge_txt, b_col, fo_b, bg_alpha=72, pad_x=16, pad_y=5)

    # Quiet raw 64px pixel input thumbnail at bottom left
    paste_rounded_rgba(canvas, raw64, (bx + 4, by + bsz + 14), (42, 42), radius=7, nearest=True)
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([bx + 4, by + bsz + 14, bx + 46, by + bsz + 56], radius=7, outline=(*CYAN, 170), width=1)
    d.text((bx + 56, by + bsz + 26), "64px RGB Input", font=load_font("mono", "Medium", 13), fill=(*MUTED, 255))
    mv_txt = f"Move {move_idx + 1}/{trace['n_moves']}"
    mbb = d.textbbox((0, 0), mv_txt, font=load_font("mono", "Medium", 13))
    d.text((bx + bsz - (mbb[2] - mbb[0]) - 2, by + bsz + 26), mv_txt, font=load_font("mono", "Medium", 13), fill=(*MUTED, 255))

    # --- RIGHT ZONE: GEN-2 TYPOGRAPHY + GLASSMOPHIC MIND'S EYE ---
    rx = 664
    rw = W - rx - 46  # 570px

    # Giant smooth-rolling Score (Inter ExtraBold)
    d.text((rx, 30), f"{disp_score:,}", font=load_font("sans", "ExtraBold", 56), fill=(*WHITE, 255))

    # Peak Tile Chip with soft glow
    top_t, _, txt_t, glow_t = GLOSS_TILES.get(max_tile, (CYAN, CYAN, BG, CYAN))
    if glow_t is not None:
        draw_ambient_bloom(canvas, (rx + rw - 156, 66), 54, glow_t, alpha=70)
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([rx + rw - 202, 38, rx + rw - 110, 94], radius=14, fill=(*top_t, 255), outline=(255, 255, 255, 90), width=2)
    mts = str(max_tile)
    mtf = load_font("sans", "ExtraBold", 24 if len(mts) <= 3 else 20)
    mtbb = d.textbbox((0, 0), mts, font=mtf)
    d.text((rx + rw - 156 - (mtbb[2] - mtbb[0]) // 2 - mtbb[0], 66 - (mtbb[3] - mtbb[1]) // 2 - mtbb[1]), mts, font=mtf, fill=(*txt_t, 255))

    draw_pill_rgba(canvas, (rx + rw - 98, 50), f"{plan_ms:.1f}ms", EMERALD, load_font("mono", "Bold", 14), bg_alpha=46, pad_x=13, pad_y=6)

    # Minimal section micro-header
    d = ImageDraw.Draw(canvas)
    d.text((rx + 2, 112), "MIND'S EYE", font=load_font("display", "Bold", 14), fill=(*CYAN, 255))
    sub_r = "4 Parallel Dreams  ·  64 Futures"
    sbb = d.textbbox((0, 0), sub_r, font=load_font("mono", "Medium", 12))
    d.text((rx + rw - (sbb[2] - sbb[0]), 113), sub_r, font=load_font("mono", "Medium", 12), fill=(*MUTED, 255))

    # HUGE 2x2 Glassmorphic Mind's Eye Cards with liquid-neon vertical Q-bars
    cw, ch, gap, my0 = 275, 206, 20, 138
    grid_pos = [(rx, my0), (rx + cw + gap, my0), (rx, my0 + ch + 14), (rx + cw + gap, my0 + ch + 14)]
    for ai in range(4):
        px, py = grid_pos[ai]
        win = ai == act
        leg = bool(legal[ai])
        out_c = (*EMERALD, 240) if win else (BORDER_SOFT if leg else (88, 42, 56, 150))
        fill_c = (12, 34, 40, 232) if win else (GLASS_FILL if leg else (16, 14, 24, 200))
        draw_glass_card(
            canvas,
            (px, py, px + cw, py + ch),
            radius=18,
            fill=fill_c,
            outline=out_c,
            outline_w=3 if win else 1,
            shadow=True,
            glow_color=EMERALD if win else None,
        )
        paste_rounded_rgba(canvas, dreams4[ai], (px + 14, py + 18), (170, 170), radius=12, nearest=True, dim=1.0 if leg else 0.34)
        # Anti-aliased 2x supersampled vector arrow + liquid vertical Q bar!
        a_col = EMERALD if win else (WHITE if leg else (110, 62, 78))
        draw_vector_arrow(canvas, (px + 228, py + 42), ai, 32, a_col, alpha=255 if leg else 120)

        prob = float(smooth_q[ai]) if leg else 0.0
        d = ImageDraw.Draw(canvas)
        bx_v, by_t, by_b = px + 222, py + 76, py + 184
        d.rounded_rectangle([bx_v, by_t, bx_v + 12, by_b], radius=6, fill=(22, 33, 54, 220))
        fh = max(6, int((by_b - by_t) * prob))
        d.rounded_rectangle([bx_v, by_b - fh, bx_v + 12, by_b], radius=6, fill=(*(EMERALD if win else CYAN), 255))

    # Floating borderless score sparkline
    sy0, sh = 574, 86
    max_sc = max(1000, int(trace["final_score"]) * 1.08)
    n_tot = max(1, int(trace["n_moves"]))
    pts = []
    step_s = max(1, (move_idx + 1) // 110)
    for ti in range(0, move_idx + 1, step_s):
        pts.append((rx + int((ti / n_tot) * rw), sy0 + sh - 6 - int((trace["scores"][ti] / max_sc) * (sh - 14))))
    px_now = rx + int(((move_idx + (1 if show_post else 0)) / n_tot) * rw)
    py_now = sy0 + sh - 6 - int((disp_score / max_sc) * (sh - 14))
    pts.append((px_now, py_now))
    if len(pts) >= 2:
        ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        od.polygon([(pts[0][0], sy0 + sh - 6)] + pts + [(pts[-1][0], sy0 + sh - 6)], fill=(52, 211, 153, 34))
        od.line(pts, fill=(*EMERALD, 255), width=3)
        canvas.alpha_composite(ov)
    draw_ambient_bloom(canvas, (px_now, py_now), 18, EMERALD, alpha=120)
    d = ImageDraw.Draw(canvas)
    d.ellipse([px_now - 5, py_now - 5, px_now + 5, py_now + 5], fill=(*WHITE, 255), outline=(*EMERALD, 255), width=2)

    # Sleek bottom timeline with glowing milestone dots
    tx0, tx1, ty0 = 46, W - 130, 694
    d.rounded_rectangle([tx0, ty0, tx1, ty0 + 5], radius=3, fill=(22, 33, 54, 220))
    prog_all = frame_idx / max(1, total_frames - 1)
    d.rounded_rectangle([tx0, ty0, tx0 + max(6, int((tx1 - tx0) * prog_all)), ty0 + 5], radius=3, fill=(*EMERALD, 255))
    for mv, m_fr in milestone_frames.items():
        if mv < 128:
            continue
        mx_t = tx0 + int((tx1 - tx0) * (m_fr / max(1, total_frames - 1)))
        mc = AMBER if mv <= 256 else (EMERALD if mv == 512 else CYAN)
        d.ellipse([mx_t - 4, ty0 - 2, mx_t + 4, ty0 + 7], fill=(*mc, 255), outline=(*BG, 255), width=1)
        d.text((mx_t - 11, ty0 - 18), str(mv), font=load_font("mono", "Bold", 10), fill=(*mc, 255))

    sec_now = int(frame_idx / 30)
    d.text((W - 114, ty0 - 6), f"00:{sec_now:02d} / 01:00", font=load_font("mono", "Bold", 12), fill=(*MUTED, 255))
    return canvas.convert("RGB")


def render_cold_open(first_frame: Image.Image, trace: Dict, prog: float) -> Image.Image:
    W, H = first_frame.size
    fade = ease_out_cubic(max(0.0, (prog - 0.58) / 0.42))
    blurred = first_frame.filter(ImageFilter.GaussianBlur(radius=max(0.5, 14.0 * (1.0 - fade))))
    base = Image.blend(blurred, Image.new("RGB", (W, H), BG), 0.78 * (1.0 - fade))
    if fade > 0.92:
        return Image.blend(base, first_frame, (fade - 0.92) / 0.08)

    ov = base.convert("RGBA")
    draw_ambient_bloom(ov, (W // 2, H // 2 - 20), 260, CYAN, alpha=48)
    d = ImageDraw.Draw(ov)
    f_h = load_font("display", "Bold", 66)
    t1 = "LatentDive  ·  2048"
    b1 = d.textbbox((0, 0), t1, font=f_h)
    d.text(((W - (b1[2] - b1[0])) // 2, 266), t1, font=f_h, fill=(*WHITE, 255))

    f_s = load_font("sans", "SemiBold", 28)
    t2 = f"64px Pixels  →  {trace['max_tile']} Tile"
    b2 = d.textbbox((0, 0), t2, font=f_s)
    d.text(((W - (b2[2] - b2[0])) // 2, 354), t2, font=f_s, fill=(*EMERALD, 255))
    return Image.blend(ov.convert("RGB"), first_frame, fade)


def render_closing_card(last_frame: Image.Image, trace: Dict, prog: float) -> Image.Image:
    W, H = last_frame.size
    a = ease_out_cubic(min(1.0, prog * 2.5))
    base = Image.blend(last_frame.filter(ImageFilter.GaussianBlur(radius=10.0 * a)), Image.new("RGB", (W, H), BG), 0.70 * a).convert("RGBA")
    draw_ambient_bloom(base, (W // 2, H // 2 - 10), 260, EMERALD, alpha=52)
    d = ImageDraw.Draw(base)

    f_h = load_font("display", "Bold", 60)
    t1 = f"{trace['final_score']:,}   ·   {trace['max_tile']} Tile"
    b1 = d.textbbox((0, 0), t1, font=f_h)
    d.text(((W - (b1[2] - b1[0])) // 2, 244), t1, font=f_h, fill=(*WHITE, 255))

    f_s = load_font("mono", "Bold", 20)
    t2 = f"{trace['n_moves']} moves  ·  {trace['avg_plan_ms']:.1f} ms / move  ·  64px RGB"
    b2 = d.textbbox((0, 0), t2, font=f_s)
    d.text(((W - (b2[2] - b2[0])) // 2, 330), t2, font=f_s, fill=(*EMERALD, 255))

    f_u = load_font("mono", "Regular", 18)
    u = "github.com/WayneJin0918/LatentDive"
    bu = d.textbbox((0, 0), u, font=f_u)
    d.text(((W - (bu[2] - bu[0])) // 2, 404), u, font=f_u, fill=(*MUTED, 255))
    return Image.blend(last_frame, base.convert("RGB"), a)


def encode_h264(frames: List[Image.Image], out_mp4: Path, fps: int = 30) -> None:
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trace", type=str, default="./outputs/tiny_benchmarks/trace_2048_hero.pt")
    p.add_argument("--out", type=str, default="./assets/latentdive_2048_60s_demo.mp4")
    p.add_argument("--duration-s", type=int, default=60)
    args = p.parse_args()

    trace = torch.load(args.trace, weights_only=False)
    FPS = 30
    TOTAL_FRAMES = args.duration_s * FPS  # 1,800 frames = EXACTLY 60.00s
    OPEN_FRAMES = 54                      # 1.8s
    CLOSE_FRAMES = 75                     # 2.5s
    GAME_FRAMES = TOTAL_FRAMES - OPEN_FRAMES - CLOSE_FRAMES

    bg = make_cinema_bg(1280, 720)
    timeline = build_adaptive_timeline(trace, GAME_FRAMES)

    milestone_frames: Dict[int, int] = {}
    for g_i, (m_idx, lp, _) in enumerate(timeline):
        b_cur = trace["boards"][m_idx + 1] if lp >= 0.42 else trace["boards"][m_idx]
        mx = int(b_cur.max())
        for mv in [128, 256, 512, 1024, 2048]:
            if mx >= mv and mv not in milestone_frames:
                milestone_frames[mv] = OPEN_FRAMES + g_i

    # Exponentially smooth Q-bars & score odometer so meters glide like liquid neon!
    smooth_q = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    smooth_sc = 0.0
    game_imgs: List[Image.Image] = []
    climax_img = None
    climax_move = int(np.argmax(trace["rewards"]))

    for g_i, (m_idx, lp, is_h) in enumerate(timeline):
        target_q = trace["q_probs"][m_idx] * trace["legal"][m_idx].astype(np.float32)
        smooth_q = 0.55 * smooth_q + 0.45 * target_q
        target_sc = float(trace["scores"][m_idx + 1] if lp >= 0.42 else trace["scores"][m_idx])
        smooth_sc = target_sc if abs(target_sc - smooth_sc) < 8 else (0.52 * smooth_sc + 0.48 * target_sc)
        disp_sc = int(round(smooth_sc))
        if m_idx == climax_move and lp >= 0.55:
            disp_sc = int(trace["scores"][m_idx + 1])

        fr = render_frame(bg, trace, m_idx, lp, is_h, OPEN_FRAMES + g_i, TOTAL_FRAMES, milestone_frames, smooth_q, disp_sc)
        game_imgs.append(fr)
        if m_idx == climax_move and lp >= 0.55 and climax_img is None:
            climax_img = fr

    open_imgs = [render_cold_open(game_imgs[0], trace, i / max(1, OPEN_FRAMES - 1)) for i in range(OPEN_FRAMES)]
    close_imgs = [render_closing_card(game_imgs[-1], trace, i / max(1, CLOSE_FRAMES - 1)) for i in range(CLOSE_FRAMES)]
    all_frames = open_imgs + game_imgs + close_imgs
    assert len(all_frames) == TOTAL_FRAMES

    out_mp4 = Path(args.out)
    encode_h264(all_frames, out_mp4, fps=FPS)
    (climax_img or game_imgs[len(game_imgs) // 2]).save("./assets/card_2048_60s_climax.png")
    close_imgs[-1].save("./assets/card_2048_60s_outro.png")
    print(f"[2048-60s Gen-2] Encoded {len(all_frames)} frames (60.00s) -> {out_mp4} ({out_mp4.stat().st_size/1024/1024:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
