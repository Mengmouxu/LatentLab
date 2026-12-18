"""Luminous Academic Editorial Graphics & Typography Engine for LatentDive.

Inspired by Epoch AI / FrontierCS 2 / Wenhao Chai (wenhaochai.com/blogs/swe-pretrain.html):
  - Pure light paper surfaces (#FFFFFF, #F8F9FA, #F1F3F4) with generous breathing space
  - Single unified calm humanist-geometric sans family (Hanken Grotesk) + JetBrains Mono
  - Restrained Google Material 2 / Okabe-Ito editorial palette (#1A73E8 cobalt, #188038 forest,
    #E37400 ochre-orange, #C5221F crimson, #202124 charcoal ink)
  - Crisp 1px hairline borders (#DADCE0 / #E8EAED), whisper-light paper elevation, soft tinted pills
  - Zero dark neon glare, zero heavy drop shadows, zero visual clutter
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_DIR = Path("./assets/fonts")

# ==============================================================================
# EPOCH / WENHAO CHAI LUMINOUS EDITORIAL PALETTE
# ==============================================================================
PAPER = (255, 255, 255)         # #FFFFFF pure paper
PAPER_2 = (248, 249, 250)       # #F8F9FA quiet grey-50 surface
PAPER_3 = (241, 243, 244)       # #F1F3F4 grey-100 track / recessed tray
PAPER_BLUE = (248, 250, 254)    # #F8FAFE subtle cobalt-tinted highlight surface

INK = (32, 33, 36)              # #202124 primary editorial graphite
INK_2 = (60, 64, 67)            # #3C4043 body ink
INK_3 = (95, 99, 104)           # #5F6368 secondary labels / captions
INK_4 = (128, 134, 139)         # #80868B subtle metadata

RULE = (218, 220, 224)          # #DADCE0 crisp card border
RULE_2 = (232, 234, 237)        # #E8EAED hairline divider

# Primary Editorial Accent (Google/Epoch Cobalt Blue) + Tints
BLUE = (26, 115, 232)           # #1A73E8
BLUE_INK = (11, 87, 208)        # #0B57D0
BLUE_TINT = (232, 240, 254)     # #E8F0FE
MINT = (211, 227, 253)          # #D3E3FD
MINT_INK = (4, 30, 73)          # #041E49

# Restrained Academic Semantic Accents + Soft Tints
GREEN = (24, 128, 56)           # #188038
GREEN_INK = (19, 115, 51)       # #137333
GREEN_TINT = (230, 244, 234)    # #E6F4EA

ORANGE = (227, 116, 0)          # #E37400
ORANGE_INK = (176, 96, 0)       # #B06000
ORANGE_TINT = (254, 247, 224)   # #FEF7E0

RED = (197, 34, 31)             # #C5221F
RED_INK = (179, 20, 18)         # #B31412
RED_TINT = (252, 232, 230)      # #FCE8E6

PLUM = (124, 58, 237)           # #7C3AED
PLUM_INK = (109, 40, 217)       # #6D28D9
PLUM_TINT = (243, 232, 255)     # #F3E8FF

# Refined Matte-Paper 2048 Tile Palette: (fill_top, fill_bot, text_rgb, border_rgb)
EDITORIAL_TILES: Dict[int, Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]] = {
    0:    ((236, 239, 242), (232, 235, 239), (154, 160, 166), (222, 226, 230)),
    2:    ((255, 255, 255), (250, 251, 252), (48, 52, 58),    (218, 220, 224)),
    4:    ((251, 247, 239), (245, 239, 226), (56, 52, 46),    (226, 217, 200)),
    8:    ((254, 235, 212), (252, 222, 188), (124, 58, 0),    (244, 199, 152)),
    16:   ((252, 213, 182), (249, 194, 154), (124, 45, 18),   (238, 170, 126)),
    32:   ((248, 182, 172), (242, 158, 146), (127, 29, 29),   (228, 134, 122)),
    64:   ((220, 88, 76),   (204, 68, 58),   (255, 255, 255), (186, 56, 48)),
    128:  ((252, 234, 168), (248, 221, 134), (92, 67, 0),     (234, 198, 98)),
    256:  ((245, 206, 98),  (236, 188, 66),  (74, 52, 0),     (218, 168, 44)),
    512:  ((38, 148, 74),   (24, 128, 56),   (255, 255, 255), (19, 110, 48)),
    1024: ((36, 126, 240),  (26, 115, 232),  (255, 255, 255), (18, 96, 204)),
    2048: ((16, 46, 98),    (4, 30, 73),     (255, 255, 255), (4, 30, 73)),
}

_FONT_CACHE: Dict[Tuple[str, str, int], ImageFont.FreeTypeFont] = {}
_TILE_SPRITE_CACHE: Dict[Tuple[int, int], Image.Image] = {}


def load_font(family: str, weight: str, size: int) -> ImageFont.FreeTypeFont:
    """Load Hanken Grotesk (primary unified editorial sans), Instrument Sans, or JetBrains Mono."""
    key = (family, weight, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    fmap = {
        "display": FONT_DIR / "HankenGrotesk.ttf",
        "sans": FONT_DIR / "HankenGrotesk.ttf",
        "italic": FONT_DIR / "HankenGrotesk-Italic.ttf",
        "ui": FONT_DIR / "InstrumentSans.ttf",
        "mono": FONT_DIR / "JetBrainsMono.ttf",
    }
    p = fmap.get(family, FONT_DIR / "HankenGrotesk.ttf")
    fo = ImageFont.truetype(str(p), size)
    try:
        fo.set_variation_by_name(weight)
    except Exception:
        w_num = {"Thin": 200, "Light": 300, "Regular": 400, "Medium": 500, "SemiBold": 600, "Bold": 700, "ExtraBold": 800}.get(weight, 600)
        axes = fo.get_variation_axes()
        if len(axes) == 2:
            fo.set_variation_by_axes([100, min(axes[1]["maximum"], max(axes[1]["minimum"], w_num))])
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


def make_paper_bg(w: int, h: int, tint: Tuple[int, int, int] = PAPER) -> Image.Image:
    """Clean, luminous editorial paper canvas (#FFFFFF) with ultra-subtle top-to-bottom airiness."""
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    top_c = np.array(tint, dtype=np.float32)[None, None, :]
    bot_c = np.array((max(0, tint[0] - 4), max(0, tint[1] - 3), max(0, tint[2] - 2)), dtype=np.float32)[None, None, :]
    arr = np.broadcast_to(top_c * (1.0 - yy) + bot_c * yy, (h, w, 3)).copy()
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")


def draw_editorial_card(
    canvas: Image.Image,
    rect: Tuple[int, int, int, int],
    radius: int = 12,
    fill: Tuple[int, int, int] = PAPER,
    outline: Tuple[int, int, int] = RULE,
    outline_w: int = 1,
    elevated: bool = False,
) -> None:
    """Clean Epoch/Google editorial card: crisp hairline border + optional whisper-soft paper shadow."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    if elevated:
        pad = 16
        sh = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle([pad, pad + 3, pad + w, pad + h + 3], radius=radius, fill=(32, 33, 36, 16))
        sh = sh.filter(ImageFilter.GaussianBlur(radius=8))
        canvas.alpha_composite(sh, (x0 - pad, y0 - pad))

    ov = Image.new("RGBA", (w + 4, h + 4), (0, 0, 0, 0))
    ImageDraw.Draw(ov).rounded_rectangle(
        [2, 2, w + 1, h + 1],
        radius=radius,
        fill=(*fill, 255),
        outline=(*outline, 255),
        width=outline_w,
    )
    canvas.alpha_composite(ov, (x0 - 2, y0 - 2))


def draw_editorial_pill(
    canvas: Image.Image,
    xy: Tuple[int, int],
    text: str,
    fill_rgb: Tuple[int, int, int],
    ink_rgb: Tuple[int, int, int],
    font_obj: ImageFont.FreeTypeFont,
    border_rgb: Tuple[int, int, int] | None = None,
    pad_x: int = 12,
    pad_y: int = 5,
    alpha: int = 255,
) -> int:
    """Delicate soft-tinted academic pill badge (matching Wenhao Chai --tint / --mint pills)."""
    tmp = ImageDraw.Draw(canvas)
    bb = tmp.textbbox((0, 0), text, font=font_obj)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    w, h = tw + 2 * pad_x, th + 2 * pad_y + 2
    x, y = xy
    ov = Image.new("RGBA", (w + 4, h + 4), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [2, 2, w + 1, h + 1],
        radius=h // 2,
        fill=(*fill_rgb, alpha),
        outline=(*(border_rgb if border_rgb else fill_rgb), alpha),
        width=1,
    )
    od.text((2 + pad_x - bb[0], 2 + pad_y - bb[1]), text, font=font_obj, fill=(*ink_rgb, 255))
    canvas.alpha_composite(ov, (x - 2, y - 2))
    return w


def draw_vector_arrow(canvas: Image.Image, center: Tuple[int, int], direction: int, size: int, color: Tuple[int, int, int], alpha: int = 255) -> None:
    """2x supersampled crisp anti-aliased directional chevron (0=UP, 1=DOWN, 2=LEFT, 3=RIGHT)."""
    s2 = size * 2
    hi = Image.new("RGBA", (s2, s2), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hi)
    m = int(s2 * 0.17)
    c = s2 // 2
    if direction == 0:
        pts = [(c, m), (s2 - m, s2 - m), (c, int(s2 * 0.72)), (m, s2 - m)]
    elif direction == 1:
        pts = [(c, s2 - m), (s2 - m, m), (c, int(s2 * 0.28)), (m, m)]
    elif direction == 2:
        pts = [(m, c), (s2 - m, m), (int(s2 * 0.72), c), (s2 - m, s2 - m)]
    else:
        pts = [(s2 - m, c), (m, m), (int(s2 * 0.28), c), (m, s2 - m)]
    hd.polygon(pts, fill=(*color, alpha))
    lo = hi.resize((size, size), Image.LANCZOS)
    canvas.alpha_composite(lo, (center[0] - size // 2, center[1] - size // 2))


def paste_rounded_rgba(
    canvas: Image.Image,
    patch_rgb: np.ndarray,
    xy: Tuple[int, int],
    size: Tuple[int, int],
    radius: int = 8,
    nearest: bool = True,
    fade_to_white: float = 0.0,
) -> None:
    arr = patch_rgb.astype(np.float32)
    if fade_to_white > 0.01:
        arr = arr * (1.0 - fade_to_white) + 248.0 * fade_to_white
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize(size, Image.NEAREST if nearest else Image.LANCZOS).convert("RGBA")
    mask_hi = Image.new("L", (size[0] * 2, size[1] * 2), 0)
    ImageDraw.Draw(mask_hi).rounded_rectangle([0, 0, size[0] * 2 - 1, size[1] * 2 - 1], radius=radius * 2, fill=255)
    im.putalpha(mask_hi.resize(size, Image.LANCZOS))
    canvas.alpha_composite(im, xy)


def _get_editorial_tile_sprite(val: int, cell: int) -> Image.Image:
    """Cached 2x supersampled matte-satin editorial 2048 tile with crisp Hanken Grotesk numerals."""
    key = (val, cell)
    if key in _TILE_SPRITE_CACHE:
        return _TILE_SPRITE_CACHE[key]

    top_c, bot_c, txt_c, brd_c = EDITORIAL_TILES.get(val, ((16, 46, 98), (4, 30, 73), (255, 255, 255), (4, 30, 73)))
    s2 = cell * 2
    rad = max(14, int(s2 * 0.11))

    t_lin = np.linspace(0.0, 1.0, s2, dtype=np.float32)[:, None, None]
    grad = np.array(top_c, dtype=np.float32)[None, None, :] * (1.0 - t_lin) + np.array(bot_c, dtype=np.float32)[None, None, :] * t_lin
    grad = np.broadcast_to(grad, (s2, s2, 3)).copy()

    rgb_im = Image.fromarray(np.clip(grad, 0, 255).astype(np.uint8)).convert("RGBA")
    mask = Image.new("L", (s2, s2), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, s2 - 1, s2 - 1], radius=rad, fill=255)
    rgb_im.putalpha(mask)

    d = ImageDraw.Draw(rgb_im)
    d.rounded_rectangle([1, 1, s2 - 2, s2 - 2], radius=rad, outline=(*brd_c, 235), width=2)
    if val > 0:
        s = str(val)
        scale = cell / 106.0
        base_fs = 42 if len(s) <= 2 else (34 if len(s) == 3 else 27)
        fo = load_font("sans", "Bold", max(20, int(base_fs * scale * 2)))
        bb = d.textbbox((0, 0), s, font=fo)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = (s2 - tw) // 2 - bb[0]
        ty = (s2 - th) // 2 - bb[1]
        d.text((tx, ty), s, font=fo, fill=(*txt_c, 255))

    sprite = rgb_im.resize((cell, cell), Image.LANCZOS)
    _TILE_SPRITE_CACHE[key] = sprite
    return sprite


def draw_editorial_2048_board(
    canvas: Image.Image,
    board: np.ndarray,
    xy: Tuple[int, int],
    size: int = 568,
    merged_mask: np.ndarray | None = None,
    pulse: float = 0.0,
) -> None:
    """Clean luminous matte-paper 2048 board with refined scale pop & crisp hairline merge rings."""
    x0, y0 = xy
    draw_editorial_card(canvas, (x0, y0, x0 + size, y0 + size), radius=16, fill=PAPER_3, outline=RULE, outline_w=1, elevated=True)

    pad = max(13, size // 34)
    cell = (size - pad * 5) // 4
    for r in range(4):
        for c in range(4):
            val = int(board[r, c])
            cx = x0 + pad + c * (cell + pad)
            cy = y0 + pad + r * (cell + pad)
            is_merged = merged_mask is not None and bool(merged_mask[r, c]) and pulse > 0.03

            sprite = _get_editorial_tile_sprite(val, cell)
            if is_merged:
                bump = 1.0 + 0.075 * float(np.sin(pulse * np.pi))
                sc_sz = max(cell, int(round(cell * bump)))
                sp_pop = sprite.resize((sc_sz, sc_sz), Image.LANCZOS)
                off = (sc_sz - cell) // 2
                canvas.alpha_composite(sp_pop, (cx - off, cy - off))
                if val >= 64:
                    ring_exp = int((1.0 - pulse) * 14)
                    ring_alpha = int(pulse * 210)
                    r_col = BLUE if val >= 1024 else (GREEN if val >= 512 else ORANGE)
                    ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
                    ImageDraw.Draw(ov).rounded_rectangle(
                        [cx - ring_exp, cy - ring_exp, cx + cell + ring_exp, cy + cell + ring_exp],
                        radius=12 + ring_exp // 2,
                        outline=(*r_col, ring_alpha),
                        width=2,
                    )
                    canvas.alpha_composite(ov)
            else:
                canvas.alpha_composite(sprite, (cx, cy))
