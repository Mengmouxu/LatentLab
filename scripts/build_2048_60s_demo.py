"""Ultra-Minimal Cinema 60.0-Second Uncut 2048 Live Mind's Eye Demo (1280x720, 30fps H.264).

Design philosophy: 90% pure visual motion, <8 words on screen, zero dashboard clutter.
  - Left: MASSIVE 580x580 HD obsidian-glass 2048 board with neon merge glow & bullet-time slow-mo
  - Right Top: Giant tabular Score + Peak Tile chip + 14.7 ms latency pill
  - Right Center: HUGE 2x2 Mind's Eye 4-Future Dreams (UP/DOWN/LEFT/RIGHT) with emerald lock-on
  - Right Bottom: Borderless floating score sparkline + minimalist milestone pills
  - Exact 60.00s (1,800 frames @ 30fps) uncut continuous run (Seed #1020 -> 10,172 / 1024 Tile).
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

BG = (6, 9, 18)
CARD = (12, 19, 34)
BORDER = (32, 46, 74)
WHITE = (244, 248, 255)
MUTED = (130, 152, 186)
CYAN = (56, 189, 248)
EMERALD = (52, 211, 153)
AMBER = (251, 191, 36)
PINK = (251, 113, 133)

HD_TILES: Dict[int, Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int] | None]] = {
    0: ((20, 30, 48), (48, 66, 96), None),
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

ARROWS_SHORT = ["▲", "▼", "◄", "►"]
_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def fnt(path: str, size: int) -> ImageFont.FreeTypeFont:
    k = (path, size)
    if k not in _FONT_CACHE:
        _FONT_CACHE[k] = ImageFont.truetype(path, size)
    return _FONT_CACHE[k]


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def make_studio_bg(w: int, h: int) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d1 = np.exp(-(((xx - w * 0.24) / (w * 0.44)) ** 2 + ((yy - h * 0.35) / (h * 0.55)) ** 2))
    d2 = np.exp(-(((xx - w * 0.82) / (w * 0.40)) ** 2 + ((yy - h * 0.72) / (h * 0.52)) ** 2))
    arr = np.zeros((h, w, 3), dtype=np.float32)
    g1 = (16, 76, 92)
    g2 = (20, 56, 92)
    for c in range(3):
        arr[..., c] = BG[c] + d1 * g1[c] * 0.44 + d2 * g2[c] * 0.34
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def draw_pill(
    d: ImageDraw.ImageDraw,
    xy: Tuple[int, int],
    text: str,
    bg_col: Tuple[int, int, int],
    fg_col: Tuple[int, int, int],
    font_obj: ImageFont.FreeTypeFont,
    pad_x: int = 12,
    pad_y: int = 5,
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
    size: int = 576,
    merged_mask: np.ndarray | None = None,
    pulse: float = 0.0,
) -> None:
    """Crisp native-HD obsidian-glass 2048 board with neon merge pulse feedback."""
    d = ImageDraw.Draw(base)
    x0, y0 = xy
    d.rounded_rectangle([x0, y0, x0 + size, y0 + size], radius=24, fill=(10, 16, 28), outline=(42, 62, 98), width=2)

    pad = max(12, size // 34)
    cell = (size - pad * 5) // 4
    for r in range(4):
        for c in range(4):
            val = int(board[r, c])
            cx = x0 + pad + c * (cell + pad)
            cy = y0 + pad + r * (cell + pad)
            fill_c, txt_c, glow_c = HD_TILES.get(val, ((168, 130, 255), WHITE, (192, 132, 252)))

            is_merged = merged_mask is not None and bool(merged_mask[r, c]) and pulse > 0.05
            inflate = int(round(5.0 * pulse)) if is_merged else 0
            rx0, ry0, rx1, ry1 = cx - inflate, cy - inflate, cx + cell + inflate, cy + cell + inflate

            if glow_c is not None or is_merged:
                ring_c = EMERALD if (is_merged and val >= 256) else (glow_c or CYAN)
                d.rounded_rectangle([rx0 - 3, ry0 - 3, rx1 + 3, ry1 + 3], radius=16, outline=ring_c, width=3 if is_merged else 2)

            d.rounded_rectangle([rx0, ry0, rx1, ry1], radius=14, fill=fill_c)

            if val > 0:
                s = str(val)
                scale = size / 456.0
                base_fs = 38 if len(s) <= 2 else (31 if len(s) == 3 else 25)
                fo = fnt(FONT_SANS_BOLD, max(16, int(base_fs * scale)))
                bb = d.textbbox((0, 0), s, font=fo)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                tx = rx0 + ((rx1 - rx0) - tw) // 2 - bb[0]
                ty = ry0 + ((ry1 - ry0) - th) // 2 - bb[1]
                d.text((tx, ty), s, font=fo, fill=txt_c)


def build_adaptive_timeline(trace: Dict, gameplay_frames: int) -> List[Tuple[int, float, bool]]:
    """Map ALL T moves uncut onto gameplay_frames with silky slow-mo on big merges."""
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
            weights[t] = 18.0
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
        order = np.argsort(-(raw_alloc - np.floor(raw_alloc)))
        for idx in order[:diff]:
            alloc[idx] += 1
    elif diff < 0:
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
            timeline.append((t, (j + 0.5) / k, is_h))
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

    # --- LEFT ZONE: MASSIVE 576x576 HD LIVE BOARD ---
    bx, by, bsz = 46, 38, 576
    draw_hd_2048_board(im, board, (bx, by), size=bsz, merged_mask=m_mask, pulse=pulse)
    d = ImageDraw.Draw(im)

    # Minimal floating "+1028" pop badge ONLY during big merges!
    if is_hero_merge and rew >= 128:
        badge_txt = f"+{rew}" if show_post else f"{ARROWS_SHORT[act]}  +{rew}?"
        b_col = EMERALD if show_post else AMBER
        bg_c = (10, 48, 38) if show_post else (52, 38, 12)
        bb = d.textbbox((0, 0), badge_txt, font=fnt(FONT_MONO_BOLD, 18))
        bw = bb[2] - bb[0] + 28
        draw_pill(d, (bx + (bsz - bw) // 2, by - 16), badge_txt, bg_c, b_col, fnt(FONT_MONO_BOLD, 18), pad_x=14, pad_y=4)

    # Tiny quiet 64x64 pixel input inset right below board left
    paste_rounded(im, raw64, (bx + 4, by + bsz + 14), (42, 42), radius=6, nearest=True)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([bx + 4, by + bsz + 14, bx + 46, by + bsz + 56], radius=6, outline=CYAN, width=1)
    d.text((bx + 56, by + bsz + 27), "64px Raw Input", font=fnt(FONT_MONO, 13), fill=MUTED)
    d.text((bx + bsz - 122, by + bsz + 27), f"Move {move_idx + 1}/{trace['n_moves']}", font=fnt(FONT_MONO, 13), fill=MUTED)

    # --- RIGHT ZONE: ZEN SCORE + HUGE 2x2 MIND'S EYE + FLOATING SPARKLINE ---
    rx = 666
    rw = W - rx - 46  # 568 px wide!

    # Top Row: Giant Score + Peak Tile Chip + Latency Pill (ZERO clutter!)
    d.text((rx, 34), f"{score:,}", font=fnt(FONT_SANS_BOLD, 54), fill=WHITE)
    mt_fill, mt_txt, mt_glow = HD_TILES.get(max_tile, (CYAN, BG, CYAN))
    d.rounded_rectangle([rx + rw - 196, 40, rx + rw - 110, 96], radius=12, fill=mt_fill, outline=mt_glow or WHITE, width=2)
    mts = str(max_tile)
    mtf = fnt(FONT_SANS_BOLD, 24 if len(mts) <= 3 else 20)
    mbb = d.textbbox((0, 0), mts, font=mtf)
    d.text((rx + rw - 153 - (mbb[2] - mbb[0]) // 2, 68 - (mbb[3] - mbb[1]) // 2 - mbb[1]), mts, font=mtf, fill=mt_txt)

    draw_pill(d, (rx + rw - 96, 52), f"{plan_ms:.1f}ms", (10, 38, 36), EMERALD, fnt(FONT_MONO_BOLD, 14), pad_x=12, pad_y=6)

    # Center Hero: HUGE 2x2 MIND'S EYE (4 Parallel Imagined Futures)
    d.text((rx + 2, 114), "MIND'S EYE", font=fnt(FONT_MONO_BOLD, 13), fill=CYAN)
    sub_r = "4 Parallel Dreams  ·  64 Futures"
    sbb = d.textbbox((0, 0), sub_r, font=fnt(FONT_MONO, 12))
    d.text((rx + rw - (sbb[2] - sbb[0]), 115), sub_r, font=fnt(FONT_MONO, 12), fill=MUTED)

    # 2x2 large clean cards (274 x 204 each, 176x176 crisp dream inside!)
    cw, ch = 274, 206
    gap = 20
    my0 = 138
    grid_pos = [
        (rx, my0),
        (rx + cw + gap, my0),
        (rx, my0 + ch + 14),
        (rx + cw + gap, my0 + ch + 14),
    ]
    for ai in range(4):
        px, py = grid_pos[ai]
        win = ai == act
        leg = bool(legal[ai])
        out_c = EMERALD if win else (BORDER if leg else (48, 28, 38))
        bg_c = (10, 34, 38) if win else ((12, 19, 34) if leg else (16, 14, 24))
        d.rounded_rectangle([px, py, px + cw, py + ch], radius=16, fill=bg_c, outline=out_c, width=3 if win else 1)

        # Big crisp 166x166 dream on left + minimal arrow & vertical/bottom bar
        paste_rounded(im, dreams4[ai], (px + 14, py + 14), (166, 166), radius=10, nearest=True, dim=1.0 if leg else 0.35)
        d = ImageDraw.Draw(im)

        # Right side of sub-card: sleek big arrow + glowing vertical Q meter!
        ax_i = px + 206
        d.text((ax_i, py + 24), ARROWS_SHORT[ai], font=fnt(FONT_SANS_BOLD, 34), fill=EMERALD if win else (WHITE if leg else (90, 56, 70)))
        prob = float(q_probs[ai]) if leg else 0.0
        # Vertical sleek confidence pill bar
        bx_v, by_top, by_bot = px + 216, py + 76, py + 178
        d.rounded_rectangle([bx_v, by_top, bx_v + 12, by_bot], radius=6, fill=(22, 32, 52))
        fill_h = max(6, int((by_bot - by_top) * prob))
        d.rounded_rectangle([bx_v, by_bot - fill_h, bx_v + 12, by_bot], radius=6, fill=EMERALD if win else CYAN)

    # Bottom Right: Borderless Floating Sparkline + Minimal Tile Chips
    sy0, sh = 576, 86
    max_sc = max(1000, int(trace["final_score"]) * 1.08)
    n_tot = max(1, int(trace["n_moves"]))
    pts = []
    step_s = max(1, (move_idx + 1) // 110)
    for ti in range(0, move_idx + 1, step_s):
        px_g = rx + int((ti / n_tot) * rw)
        py_g = sy0 + sh - 6 - int((trace["scores"][ti] / max_sc) * (sh - 14))
        pts.append((px_g, py_g))
    px_now = rx + int(((move_idx + (1 if show_post else 0)) / n_tot) * rw)
    py_now = sy0 + sh - 6 - int((score / max_sc) * (sh - 14))
    pts.append((px_now, py_now))
    if len(pts) >= 2:
        poly = [(pts[0][0], sy0 + sh - 6)] + pts + [(pts[-1][0], sy0 + sh - 6)]
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(ov).polygon(poly, fill=(52, 211, 153, 34))
        im.paste(ov, (0, 0), ov)
        d = ImageDraw.Draw(im)
        d.line(pts, fill=EMERALD, width=3)
    d.ellipse([px_now - 5, py_now - 5, px_now + 5, py_now + 5], fill=WHITE, outline=EMERALD, width=2)

    # --- BOTTOM ULTRA-CLEAN TIMELINE SCRUB LINE ---
    tx0, tx1, ty0 = 46, W - 128, 694
    d.rounded_rectangle([tx0, ty0, tx1, ty0 + 5], radius=3, fill=(22, 33, 54))
    prog_all = frame_idx / max(1, total_frames - 1)
    d.rounded_rectangle([tx0, ty0, tx0 + max(6, int((tx1 - tx0) * prog_all)), ty0 + 5], radius=3, fill=EMERALD)
    for mv, m_fr in milestone_frames.items():
        if mv < 128:
            continue
        mx_t = tx0 + int((tx1 - tx0) * (m_fr / max(1, total_frames - 1)))
        mc = AMBER if mv <= 256 else (EMERALD if mv == 512 else CYAN)
        d.ellipse([mx_t - 4, ty0 - 2, mx_t + 4, ty0 + 7], fill=mc, outline=BG, width=1)
        d.text((mx_t - 11, ty0 - 17), str(mv), font=fnt(FONT_MONO_BOLD, 10), fill=mc)

    sec_now = int(frame_idx / 30)
    d.text((W - 112, ty0 - 6), f"00:{sec_now:02d} / 01:00", font=fnt(FONT_MONO_BOLD, 12), fill=MUTED)
    return im


def render_cold_open(first_frame: Image.Image, trace: Dict, prog: float) -> Image.Image:
    """1.8s ultra-minimal cinema title fade into Move #1 (only 5 words!)."""
    W, H = first_frame.size
    fade = ease_out(max(0.0, (prog - 0.60) / 0.40))
    blurred = first_frame.filter(ImageFilter.GaussianBlur(radius=max(0.5, 12.0 * (1.0 - fade))))
    base = Image.blend(blurred, Image.new("RGB", (W, H), BG), 0.78 * (1.0 - fade))
    if fade > 0.92:
        return Image.blend(base, first_frame, (fade - 0.92) / 0.08)

    ov = base.copy()
    d = ImageDraw.Draw(ov)
    t1 = "LatentDive  ·  2048"
    b1 = d.textbbox((0, 0), t1, font=fnt(FONT_SANS_BOLD, 60))
    d.text(((W - (b1[2] - b1[0])) // 2, 272), t1, font=fnt(FONT_SANS_BOLD, 60), fill=WHITE)
    t2 = f"64px Pixels  ->  {trace['max_tile']} Tile"
    b2 = d.textbbox((0, 0), t2, font=fnt(FONT_SANS_BOLD, 28))
    d.text(((W - (b2[2] - b2[0])) // 2, 354), t2, font=fnt(FONT_SANS_BOLD, 28), fill=EMERALD)
    return Image.blend(ov, first_frame, fade)


def render_closing_card(last_frame: Image.Image, trace: Dict, prog: float) -> Image.Image:
    """2.5s Apple-minimalist closing hero card."""
    W, H = last_frame.size
    a = ease_out(min(1.0, prog * 2.5))
    base = Image.blend(last_frame.filter(ImageFilter.GaussianBlur(radius=8.0 * a)), Image.new("RGB", (W, H), BG), 0.68 * a)
    d = ImageDraw.Draw(base)

    t1 = f"{trace['final_score']:,}   ·   {trace['max_tile']} Tile"
    b1 = d.textbbox((0, 0), t1, font=fnt(FONT_SANS_BOLD, 56))
    d.text(((W - (b1[2] - b1[0])) // 2, 246), t1, font=fnt(FONT_SANS_BOLD, 56), fill=WHITE)

    t2 = f"{trace['n_moves']} moves  ·  {trace['avg_plan_ms']:.1f} ms / move  ·  64px RGB"
    b2 = d.textbbox((0, 0), t2, font=fnt(FONT_MONO_BOLD, 20))
    d.text(((W - (b2[2] - b2[0])) // 2, 330), t2, font=fnt(FONT_MONO_BOLD, 20), fill=EMERALD)

    u = "github.com/WayneJin0918/LatentDive"
    bu = d.textbbox((0, 0), u, font=fnt(FONT_MONO, 18))
    d.text(((W - (bu[2] - bu[0])) // 2, 404), u, font=fnt(FONT_MONO, 18), fill=MUTED)
    return Image.blend(last_frame, base, a)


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
    GAME_FRAMES = TOTAL_FRAMES - OPEN_FRAMES - CLOSE_FRAMES  # 1,671 frames = 55.7s uncut!

    bg = make_studio_bg(1280, 720)
    timeline = build_adaptive_timeline(trace, GAME_FRAMES)

    milestone_frames: Dict[int, int] = {}
    for g_i, (m_idx, lp, _) in enumerate(timeline):
        b_cur = trace["boards"][m_idx + 1] if lp >= 0.42 else trace["boards"][m_idx]
        mx = int(b_cur.max())
        for mv in [128, 256, 512, 1024, 2048]:
            if mx >= mv and mv not in milestone_frames:
                milestone_frames[mv] = OPEN_FRAMES + g_i

    game_imgs: List[Image.Image] = []
    climax_img = None
    climax_move = int(np.argmax(trace["rewards"]))
    for g_i, (m_idx, lp, is_h) in enumerate(timeline):
        fr = render_gameplay_frame(bg, trace, m_idx, lp, is_h, OPEN_FRAMES + g_i, TOTAL_FRAMES, milestone_frames)
        game_imgs.append(fr)
        if m_idx == climax_move and lp >= 0.45 and climax_img is None:
            climax_img = fr

    open_imgs = [render_cold_open(game_imgs[0], trace, i / max(1, OPEN_FRAMES - 1)) for i in range(OPEN_FRAMES)]
    close_imgs = [render_closing_card(game_imgs[-1], trace, i / max(1, CLOSE_FRAMES - 1)) for i in range(CLOSE_FRAMES)]
    all_frames = open_imgs + game_imgs + close_imgs
    assert len(all_frames) == TOTAL_FRAMES

    out_mp4 = Path(args.out)
    encode_h264(all_frames, out_mp4, fps=FPS)
    (climax_img or game_imgs[len(game_imgs) // 2]).save("./assets/card_2048_60s_climax.png")
    close_imgs[-1].save("./assets/card_2048_60s_outro.png")
    print(f"[2048-60s Minimal] Encoded {len(all_frames)} frames (60.0s) -> {out_mp4} ({out_mp4.stat().st_size/1024/1024:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
