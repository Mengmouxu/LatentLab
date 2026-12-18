"""Next-Gen Cinema Typography, Glassmorphism & Anti-Aliased Vector Graphics Engine for LatentDive.

Uses authentic open-source variable fonts (Space Grotesk + Inter + JetBrains Mono) in assets/fonts/
with soft Gaussian drop shadows, specular glass rim highlights, radial neon blooms, glossy gradient
2048 tiles, and 2x supersampled vector chevrons/checkmarks for Apple/Linear/DeepMind visual polish.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_DIR = Path("./assets/fonts")

# Rich Obsidian Cinema Palette
BG = (5, 8, 16)
GLASS_FILL = (13, 20, 36, 224)
GLASS_ALT = (16, 26, 46, 232)
RIM_SUBTLE = (255, 255, 255, 26)
BORDER_SOFT = (46, 66, 102, 165)

WHITE = (246, 250, 255)
SOFT_WHITE = (212, 224, 244)
MUTED = (128, 148, 182)
CYAN = (56, 189, 248)
EMERALD = (52, 211, 153)
AMBER = (251, 191, 36)
PINK = (251, 113, 133)
INDIGO = (129, 140, 248)
VIOLET = (167, 139, 250)

# Glossy Obsidian-Harmonized 2048 Tile Gradients: (top_rgb, bot_rgb, text_rgb, glow_rgb_or_None)
GLOSS_TILES: Dict[int, Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int] | None]] = {
    0:    ((20, 30, 48),   (15, 23, 39),   (48, 66, 96),   None),
    2:    ((238, 242, 250),(214, 222, 236),(22, 32, 52),   None),
    4:    ((246, 232, 206),(226, 208, 174),(28, 34, 52),   None),
    8:    ((252, 188, 116),(234, 152, 76), (255, 255, 255),None),
    16:   ((255, 148, 92), (232, 110, 58), (255, 255, 255),None),
    32:   ((252, 110, 102),(226, 72, 74),  (255, 255, 255),None),
    64:   ((248, 78, 112), (210, 42, 78),  (255, 255, 255),(251, 113, 133)),
    128:  ((252, 210, 92), (228, 174, 42), (18, 24, 38),   (251, 191, 36)),
    256:  ((255, 196, 62), (236, 154, 18), (18, 24, 38),   (251, 191, 36)),
    512:  ((74, 228, 172), (28, 186, 132), (8, 26, 22),    (52, 211, 153)),
    1024: ((84, 208, 255), (28, 156, 236), (6, 20, 36),    (56, 189, 248)),
    2048: ((196, 156, 255),(134, 86, 244), (255, 255, 255),(192, 132, 252)),
}

_FONT_CACHE: Dict[Tuple[str, str, int], ImageFont.FreeTypeFont] = {}
_TILE_SPRITE_CACHE: Dict[Tuple[int, int], Image.Image] = {}


def load_font(family: str, weight: str, size: int) -> ImageFont.FreeTypeFont:
    """Load Space Grotesk / Inter / JetBrains Mono with exact variable font weight."""
    key = (family, weight, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    fmap = {
        "display": FONT_DIR / "SpaceGrotesk.ttf",
        "sans": FONT_DIR / "Inter.ttf",
        "mono": FONT_DIR / "JetBrainsMono.ttf",
    }
    p = fmap[family]
    fo = ImageFont.truetype(str(p), size)
    try:
        fo.set_variation_by_name(weight)
    except Exception:
        # Inter variable font takes optical size + weight axis values if name differs
        w_num = {"Light": 300, "Regular": 400, "Medium": 500, "SemiBold": 600, "Bold": 700, "ExtraBold": 800}.get(weight, 700)
        axes = fo.get_variation_axes()
        if len(axes) == 2:
            fo.set_variation_by_axes([min(32, max(14, size)), w_num])
        elif len(axes) == 1:
            fo.set_variation_by_axes([min(axes[0]["maximum"], max(axes[0]["minimum"], w_num))])
    _FONT_CACHE[key] = fo
    return fo


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def make_cinema_bg(w: int, h: int, tint1=(14, 72, 114), tint2=(14, 82, 74)) -> Image.Image:
    """Deep obsidian studio canvas with dual soft radial bokeh lights + gentle vignette."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d1 = np.exp(-(((xx - w * 0.20) / (w * 0.45)) ** 2 + ((yy - h * 0.18) / (h * 0.55)) ** 2))
    d2 = np.exp(-(((xx - w * 0.84) / (w * 0.42)) ** 2 + ((yy - h * 0.82) / (h * 0.52)) ** 2))
    # Subtle radial vignette towards corners
    vx = (xx - w * 0.5) / (w * 0.65)
    vy = (yy - h * 0.5) / (h * 0.65)
    vig = np.clip(1.0 - 0.25 * (vx * vx + vy * vy), 0.72, 1.0)

    arr = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        arr[..., c] = (BG[c] + d1 * tint1[c] * 0.52 + d2 * tint2[c] * 0.40) * vig
    # Very faint architectural dot grid
    arr[24::40, 24::40, :] += 9.0
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")


def draw_ambient_bloom(canvas: Image.Image, center: Tuple[int, int], radius: int, color: Tuple[int, int, int], alpha: int = 80) -> None:
    """Add soft colored radial glow behind active winning elements."""
    cx, cy = center
    sz = radius * 2
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    dist2 = ((xx - radius) ** 2 + (yy - radius) ** 2) / max(1.0, (radius * 0.52) ** 2)
    falloff = np.exp(-dist2)
    rgba = np.zeros((sz, sz, 4), dtype=np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = color
    rgba[..., 3] = np.clip(falloff * alpha, 0, 255).astype(np.uint8)
    bloom = Image.fromarray(rgba, mode="RGBA")
    canvas.alpha_composite(bloom, (cx - radius, cy - radius))


def draw_glass_card(
    canvas: Image.Image,
    rect: Tuple[int, int, int, int],
    radius: int = 20,
    fill: Tuple[int, int, int, int] = GLASS_FILL,
    outline: Tuple[int, int, int, int] = BORDER_SOFT,
    outline_w: int = 2,
    shadow: bool = True,
    glow_color: Tuple[int, int, int] | None = None,
) -> None:
    """Draw a sleek floating glassmorphic card with soft depth shadow & top specular rim highlight."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    pad = 24

    if shadow or glow_color is not None:
        sh = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        if glow_color is not None:
            sd.rounded_rectangle([pad - 3, pad - 3, pad + w + 3, pad + h + 3], radius=radius + 3, fill=(*glow_color, 72))
            sh = sh.filter(ImageFilter.GaussianBlur(radius=14))
        else:
            sd.rounded_rectangle([pad, pad + 7, pad + w, pad + h + 7], radius=radius, fill=(0, 0, 0, 128))
            sh = sh.filter(ImageFilter.GaussianBlur(radius=12))
        canvas.alpha_composite(sh, (x0 - pad, y0 - pad))

    # Card body + crisp outline + subtle 1px top specular highlight
    ov = Image.new("RGBA", (w + 4, h + 4), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle([2, 2, w + 1, h + 1], radius=radius, fill=fill, outline=outline, width=outline_w)
    # Subtle glass specular rim across top bevel
    od.line([(radius, 3), (w - radius, 3)], fill=(255, 255, 255, 44), width=1)
    canvas.alpha_composite(ov, (x0 - 2, y0 - 2))


def draw_pill_rgba(
    canvas: Image.Image,
    xy: Tuple[int, int],
    text: str,
    accent: Tuple[int, int, int],
    font_obj: ImageFont.FreeTypeFont,
    bg_alpha: int = 44,
    pad_x: int = 14,
    pad_y: int = 6,
    dark_backdrop: bool = False,
) -> int:
    """Frosted tinted glass pill badge with crisp anti-aliased border (optional obsidian backdrop for high contrast over images)."""
    tmp = ImageDraw.Draw(canvas)
    bb = tmp.textbbox((0, 0), text, font=font_obj)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    w, h = tw + 2 * pad_x, th + 2 * pad_y + 2
    x, y = xy
    ov = Image.new("RGBA", (w + 4, h + 4), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    fill_rgba = (8, 13, 24, min(235, max(185, bg_alpha))) if dark_backdrop else (*accent, bg_alpha)
    od.rounded_rectangle([2, 2, w + 1, h + 1], radius=h // 2, fill=fill_rgba, outline=(*accent, 225), width=1)
    od.text((2 + pad_x - bb[0], 2 + pad_y - bb[1]), text, font=font_obj, fill=(*accent, 255))
    canvas.alpha_composite(ov, (x - 2, y - 2))
    return w


def draw_vector_arrow(canvas: Image.Image, center: Tuple[int, int], direction: int, size: int, color: Tuple[int, int, int], alpha: int = 255) -> None:
    """2x supersampled crisp anti-aliased directional chevron/triangle (0=UP, 1=DOWN, 2=LEFT, 3=RIGHT)."""
    s2 = size * 2
    hi = Image.new("RGBA", (s2, s2), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hi)
    m = int(s2 * 0.16)
    c = s2 // 2
    if direction == 0:    # UP
        pts = [(c, m), (s2 - m, s2 - m), (c, int(s2 * 0.72)), (m, s2 - m)]
    elif direction == 1:  # DOWN
        pts = [(c, s2 - m), (s2 - m, m), (c, int(s2 * 0.28)), (m, m)]
    elif direction == 2:  # LEFT
        pts = [(m, c), (s2 - m, m), (int(s2 * 0.72), c), (s2 - m, s2 - m)]
    else:                 # RIGHT
        pts = [(s2 - m, c), (m, m), (int(s2 * 0.28), c), (m, s2 - m)]
    hd.polygon(pts, fill=(*color, alpha))
    lo = hi.resize((size, size), Image.LANCZOS)
    canvas.alpha_composite(lo, (center[0] - size // 2, center[1] - size // 2))


def paste_rounded_rgba(
    canvas: Image.Image,
    patch_rgb: np.ndarray,
    xy: Tuple[int, int],
    size: Tuple[int, int],
    radius: int = 12,
    nearest: bool = True,
    dim: float = 1.0,
) -> None:
    arr = patch_rgb if dim >= 0.99 else np.clip(patch_rgb.astype(np.float32) * dim, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr).resize(size, Image.NEAREST if nearest else Image.LANCZOS).convert("RGBA")
    # 2x supersampled smooth rounded corner alpha mask!
    mask_hi = Image.new("L", (size[0] * 2, size[1] * 2), 0)
    ImageDraw.Draw(mask_hi).rounded_rectangle([0, 0, size[0] * 2 - 1, size[1] * 2 - 1], radius=radius * 2, fill=255)
    im.putalpha(mask_hi.resize(size, Image.LANCZOS))
    canvas.alpha_composite(im, xy)


def _get_glossy_tile_sprite(val: int, cell: int) -> Image.Image:
    """Cached 2x supersampled glossy gradient 2048 tile sprite with crisp Inter Bold numeral."""
    key = (val, cell)
    if key in _TILE_SPRITE_CACHE:
        return _TILE_SPRITE_CACHE[key]

    top_c, bot_c, txt_c, _ = GLOSS_TILES.get(val, ((196, 156, 255), (134, 86, 244), WHITE, VIOLET))
    s2 = cell * 2
    rad = max(16, int(s2 * 0.13))

    # Vertical gradient fill
    t_lin = np.linspace(0.0, 1.0, s2, dtype=np.float32)[:, None, None]
    grad = np.array(top_c, dtype=np.float32)[None, None, :] * (1.0 - t_lin) + np.array(bot_c, dtype=np.float32)[None, None, :] * t_lin
    grad = np.broadcast_to(grad, (s2, s2, 3)).copy()
    # Subtle top-half specular glass gloss on non-empty tiles
    if val > 0:
        gloss_h = int(s2 * 0.42)
        g_fade = np.linspace(1.0, 0.0, gloss_h, dtype=np.float32)[:, None, None]
        grad[:gloss_h] = np.clip(grad[:gloss_h] + g_fade * 22.0, 0, 255)

    rgb_im = Image.fromarray(grad.astype(np.uint8)).convert("RGBA")
    mask = Image.new("L", (s2, s2), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, s2 - 1, s2 - 1], radius=rad, fill=255)
    rgb_im.putalpha(mask)

    d = ImageDraw.Draw(rgb_im)
    if val > 0:
        # Subtle inner top bevel sheen
        d.rounded_rectangle([2, 2, s2 - 3, s2 - 3], radius=rad, outline=(255, 255, 255, 58), width=2)
        s = str(val)
        scale = cell / 106.0
        base_fs = 42 if len(s) <= 2 else (34 if len(s) == 3 else 27)
        fo = load_font("sans", "ExtraBold", max(20, int(base_fs * scale * 2)))
        bb = d.textbbox((0, 0), s, font=fo)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = (s2 - tw) // 2 - bb[0]
        ty = (s2 - th) // 2 - bb[1]
        # Crisp subtle numeral drop shadow for light-on-color tiles
        if txt_c == WHITE:
            d.text((tx, ty + 3), s, font=fo, fill=(0, 0, 0, 62))
        d.text((tx, ty), s, font=fo, fill=(*txt_c, 255))
    else:
        d.rounded_rectangle([1, 1, s2 - 2, s2 - 2], radius=rad, outline=(255, 255, 255, 14), width=2)

    sprite = rgb_im.resize((cell, cell), Image.LANCZOS)
    _TILE_SPRITE_CACHE[key] = sprite
    return sprite


def draw_nextgen_2048_board(
    canvas: Image.Image,
    board: np.ndarray,
    xy: Tuple[int, int],
    size: int = 576,
    merged_mask: np.ndarray | None = None,
    pulse: float = 0.0,
) -> None:
    """Next-Gen glossy glassmorphic 2048 board with neon shockwave merge rings & cached 2x sprites."""
    x0, y0 = xy
    draw_glass_card(canvas, (x0, y0, x0 + size, y0 + size), radius=26, fill=(9, 15, 28, 240), outline=(52, 74, 114, 185), outline_w=2, shadow=True)

    pad = max(13, size // 34)
    cell = (size - pad * 5) // 4
    for r in range(4):
        for c in range(4):
            val = int(board[r, c])
            cx = x0 + pad + c * (cell + pad)
            cy = y0 + pad + r * (cell + pad)
            _, _, _, glow_c = GLOSS_TILES.get(val, (WHITE, WHITE, WHITE, VIOLET))
            is_merged = merged_mask is not None and bool(merged_mask[r, c]) and pulse > 0.03

            # Soft radial bloom under hero tiles (>=256) or merging tiles
            if glow_c is not None and (val >= 256 or is_merged):
                draw_ambient_bloom(canvas, (cx + cell // 2, cy + cell // 2), int(cell * 0.85), glow_c, alpha=int(88 if is_merged else 54))

            sprite = _get_glossy_tile_sprite(val, cell)
            if is_merged:
                # Silky elastic scale pop: 1.0 -> 1.10 -> 1.0!
                bump = 1.0 + 0.10 * float(np.sin(pulse * np.pi))
                sc_sz = max(cell, int(round(cell * bump)))
                sp_pop = sprite.resize((sc_sz, sc_sz), Image.LANCZOS)
                off = (sc_sz - cell) // 2
                canvas.alpha_composite(sp_pop, (cx - off, cy - off))
                # Expanding neon shockwave ring on major merges (>=64)
                if val >= 64:
                    ring_exp = int((1.0 - pulse) * 20)
                    ring_alpha = int(pulse * 220)
                    r_col = EMERALD if val >= 512 else (glow_c or CYAN)
                    ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
                    ImageDraw.Draw(ov).rounded_rectangle(
                        [cx - ring_exp, cy - ring_exp, cx + cell + ring_exp, cy + cell + ring_exp],
                        radius=18 + ring_exp // 2,
                        outline=(*r_col, ring_alpha),
                        width=3,
                    )
                    canvas.alpha_composite(ov)
            else:
                canvas.alpha_composite(sprite, (cx, cy))
