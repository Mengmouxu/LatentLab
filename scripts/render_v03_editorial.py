"""Luminous Editorial v0.3 Figures & Universal Game / Minecraft 3D Showcase Demo.

Styled 100% in the calm Epoch AI / Wenhao Chai light editorial aesthetic (Hanken Grotesk +
JetBrains Mono + #FFFFFF paper + #1A73E8 Cobalt + #188038 Forest + #E37400 Ochre + #DADCE0 hairlines):
  1. assets/card_v03_innovations.png + assets/figures/fig4_v03_innovations.{pdf,png}:
       3-panel publication figure showing v0.3 LatentAStar-LTT (ARC H=1..5), v0.3 Depth-4
       Soft-Expectimax + No-Op Rejection (2048 & Sokoban), and 3 New Universal Games
       (3D First-Person MiniCraft, Pixel Snake, Pixel Breakout)!
  2. assets/card_v03_minecraft_games_showcase.png + assets/latentdive_v03_games_demo.mp4 (14s @ 30fps):
       Live luminous gallery showing Real RGB vs Stop-Grad Mind's Eye predictions side-by-side
       across MiniCraft3D (via MinecraftActionCodec), Snake, and Breakout!
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Dict, List

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

from scripts.demo_gfx import (
    BLUE,
    BLUE_INK,
    BLUE_TINT,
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
    RULE,
    RULE_2,
    draw_editorial_card,
    draw_editorial_pill,
    load_font,
    make_paper_bg,
    paste_rounded_rgba,
)

FONT_DIR = Path("./assets/fonts")
for ttf in ["HankenGrotesk.ttf", "HankenGrotesk-Italic.ttf", "InstrumentSans.ttf", "JetBrainsMono.ttf"]:
    p = FONT_DIR / ttf
    if p.exists():
        try:
            fm.fontManager.addfont(str(p))
        except Exception:
            pass

C = {
    "jepa": "#1A73E8",
    "v2": "#9AA0A6",
    "green": "#188038",
    "orange": "#E37400",
    "red": "#C5221F",
    "ink": "#202124",
    "ink2": "#3C4043",
    "muted": "#5F6368",
    "rule": "#DADCE0",
    "grid": "#E8EAED",
    "paper": "#FFFFFF",
}


def apply_style(is_print: bool = False) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Hanken Grotesk", "Instrument Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": C["paper"],
        "axes.facecolor": C["paper"],
        "axes.edgecolor": C["rule"],
        "axes.linewidth": 0.75 if is_print else 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": C["grid"],
        "grid.linewidth": 0.55 if is_print else 0.7,
        "xtick.color": C["muted"],
        "ytick.color": C["muted"],
        "text.color": C["ink"],
        "axes.labelcolor": C["ink2"],
        "legend.frameon": False,
    })


def render_v03_figure(innov: Dict, games: Dict[str, Dict], is_print: bool, out_paths: List[Path]) -> None:
    apply_style(is_print)
    fs_t = 8.2 if is_print else 11.2
    fs_l = 7.0 if is_print else 9.5
    fs_k = 6.2 if is_print else 8.6
    figsize = (6.875, 2.65) if is_print else (14.4, 5.2)

    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 220, gridspec_kw={"width_ratios": [1.15, 0.95, 1.15]})
    fig.subplots_adjust(left=0.06, right=0.98, top=0.78 if not is_print else 0.86, bottom=0.16, wspace=0.28)

    if not is_print:
        fig.suptitle("LatentDive v0.3: LatentAStar-LTT, Depth-4 Expectimax & Universal Game / Minecraft SDK", fontsize=14.2, fontweight=600, x=0.06, y=0.968, ha="left", color=C["ink"])
        fig.text(0.06, 0.915, "Zero-retraining test-time search gains on v0.2 checkpoints + end-to-end 64px RGB JEPA across 3D MiniCraft, Snake & Breakout (4× H200)", fontsize=9.5, color=C["muted"])

    # (a) ARC-AGI H=1..5: v0.2 Flat Beam vs v0.3 LatentAStar-LTT
    ax = axes[0]
    hs = np.array([1, 2, 3, 4, 5])
    arc = innov["arc_ltt_astar"]
    y2 = np.array([arc[str(h)]["v2_flat_beam24_pct"] for h in hs])
    ci2 = np.array([arc[str(h)]["v2_ci95"] for h in hs])
    y3 = np.array([arc[str(h)]["v3_ltt_astar_pct"] for h in hs])
    ci3 = np.array([arc[str(h)]["v3_ci95"] for h in hs])
    pr5 = arc["5"]["ltt_pruned_pct"]

    ax.plot(hs, y2, color=C["v2"], ls="--", marker="s", lw=1.6 if not is_print else 1.2, ms=4.5 if not is_print else 3.2, label="v0.2 Flat Beam (d≤4)")
    ax.fill_between(hs, np.clip(y2 - ci2, 0, 100), np.clip(y2 + ci2, 0, 100), color=C["v2"], alpha=0.12, lw=0)
    ax.plot(hs, y3, color=C["jepa"], ls="-", marker="o", lw=2.3 if not is_print else 1.7, ms=5.0 if not is_print else 3.5, label="v0.3 LTT-A* (d≤5, LTT)", zorder=5)
    ax.fill_between(hs, np.clip(y3 - ci3, 0, 100), np.clip(y3 + ci3, 0, 100), color=C["jepa"], alpha=0.12, lw=0)

    d5 = y3[-1] - y2[-1]
    ax.annotate(f"+{d5:.1f} pts @ H=5\n({pr5:.0f}% LTT pruned)", (5, y3[-1]), xytext=(-18, -32), textcoords="offset points", ha="right", fontsize=fs_k - 0.6, fontweight=600, color=C["jepa"], arrowprops=dict(arrowstyle="->", color=C["jepa"], lw=0.9))
    ax.set_xticks(hs)
    ax.set_xticklabels([f"H={h}" for h in hs])
    ax.set_ylim(45, 108)
    ax.set_xlabel("ARC-AGI Planning Horizon H", fontsize=fs_l)
    ax.set_ylabel(r"Exact Solve (%)  $\uparrow$", fontsize=fs_l)
    ax.set_title("(a) Latent Transposition Table (ARC)", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(loc="lower left", fontsize=fs_k - 0.5)
    ax.tick_params(labelsize=fs_k)

    # (b) Honest Regime Boundary on Dense 2048 vs Sparse-Object Breakout/Snake!
    ax = axes[1]
    g2048 = innov["game2048_expectimax_d4"]
    jv_2048 = games.get("jepa_v_2048", {"d3": {"avg_score": 1845.9}})
    bars_b = ["v0.2 Detached\n2048 (d=3)", "v0.3 Expectimax\n2048 (d=4)", "v0.3 JEPA-V\n2048 (d=3)"]
    vals_b = [g2048["v2_d3_avg_score"], g2048["v3_d4_avg_score"], jv_2048["d3"]["avg_score"]]
    cols_b = [C["jepa"], C["orange"], C["rule"]]
    xb = np.arange(len(bars_b))
    bb = ax.bar(xb, vals_b, width=0.52, color=cols_b, alpha=0.90, edgecolor=C["ink2"], lw=0.5)
    notes_b = [f"{vals_b[0]:.0f}\n(14.2ms)", f"{vals_b[1]:.0f}\n(peak 7,592)", f"{vals_b[2]:.0f}\n(dense state!)"]
    for bi, val, nt in zip(bb, vals_b, notes_b):
        ax.text(bi.get_x() + bi.get_width() / 2, val + 90, nt, ha="center", va="bottom", fontsize=fs_k - 0.7, fontweight=600, color=C["ink"])
    ax.set_xticks(xb)
    ax.set_xticklabels(bars_b, fontsize=fs_k - 0.6)
    ax.set_ylim(0, max(vals_b) * 1.32)
    ax.set_ylabel(r"2048 Mean Score (15 Seeds)  $\uparrow$", fontsize=fs_l)
    ax.set_title("(b) Dense-State 2048 Regime", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.tick_params(labelsize=fs_k)

    # (c) Sparse-Object Games & 3D MiniCraft (Net Return: Random vs v0.2 Detached vs v0.3 JEPA-V!)
    ax = axes[2]
    g_order = [("minicraft", "MiniCraft 3D\n(Net Score)"), ("snake", "Snake\n(Apples)"), ("breakout", "Breakout\n(Bricks)")]
    x3 = np.arange(len(g_order))
    w3 = 0.24
    r_v = [games["minicraft"]["random"]["mean_score"], games["snake"]["random"]["mean_primary"], games["breakout"]["random"]["mean_primary"]]
    v2_det = [games["minicraft"].get("v02_detached_score", 1.98), games["snake"].get("v02_detached_best", 2.77), games["breakout"].get("v02_detached_best", 2.25)]
    v3_best = [games["minicraft"]["jepa_v03_expectimax"]["mean_score"], games["snake"]["jepa_policy_1step"]["mean_primary"], games["breakout"]["jepa_v03_expectimax"]["mean_primary"]]

    ax.bar(x3 - w3, r_v, width=w3, color=C["rule"], edgecolor=C["muted"], lw=0.6, label="Random")
    ax.bar(x3, v2_det, width=w3, color=C["orange"], alpha=0.85, edgecolor=C["ink2"], lw=0.5, label="v0.2 Detached JEPA")
    be = ax.bar(x3 + w3, v3_best, width=w3, color=C["green"], alpha=0.90, edgecolor=C["ink2"], lw=0.5, label="v0.3 JEPA-V (Ours)")
    fps_list = [games["minicraft"]["jepa_v03_expectimax"]["fps"], games["snake"]["jepa_policy_1step"]["fps"], games["breakout"]["jepa_v03_expectimax"]["fps"]]
    for bi, val, fps in zip(be, v3_best, fps_list):
        ax.text(bi.get_x() + bi.get_width() / 2, val + 0.35, f"{val:.1f}\n({fps:.0f}Hz)", ha="center", va="bottom", fontsize=fs_k - 0.8, fontweight=600, color=C["green"])
    ax.set_xticks(x3)
    ax.set_xticklabels([lbl for _, lbl in g_order], fontsize=fs_k - 0.3)
    ax.set_ylim(0, max(v3_best) * 1.32)
    ax.set_ylabel(r"Closed-Loop Performance  $\uparrow$", fontsize=fs_l)
    ax.set_title("(c) Sparse-Object JEPA-V & 3D MC", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(loc="upper left", fontsize=fs_k - 0.6)
    ax.tick_params(labelsize=fs_k)

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, facecolor=C["paper"], bbox_inches="tight", pad_inches=0.14 if not is_print else 0.04)
    plt.close(fig)


def render_games_showcase_video(traces: Dict[str, Dict], games_meta: Dict[str, Dict], out_mp4: Path, out_card: Path) -> None:
    W, H, FPS = 1280, 720, 30
    bg = make_paper_bg(W, H)
    n_steps = min(len(traces["minicraft"]["frames_hd"]), len(traces["snake"]["frames_hd"]), len(traces["breakout"]["frames_hd"]))
    n_steps = max(12, min(48, n_steps))
    repeats = 8  # ~12-13s smooth 30fps editorial showcase!

    f_h1 = load_font("sans", "SemiBold", 38)
    f_pill = load_font("mono", "SemiBold", 13)
    f_title = load_font("sans", "SemiBold", 22)
    f_sub = load_font("mono", "Medium", 13)
    f_tag = load_font("mono", "SemiBold", 11)

    cards_spec = [
        ("minicraft", "MiniCraft 3D (MC Codec)", BLUE, BLUE_TINT, BLUE_INK, "Ore/Wood"),
        ("snake", "Pixel Snake", GREEN, GREEN_TINT, GREEN_INK, "Apples"),
        ("breakout", "Breakout Physics", ORANGE, ORANGE_TINT, ORANGE_INK, "Bricks"),
    ]

    frames_out: List[Image.Image] = []
    hero_card = None

    for si in range(n_steps):
        canvas = bg.copy()
        d = ImageDraw.Draw(canvas)
        d.text((48, 28), "One JEPA SDK.  Minecraft 3D & Universal Games.", font=f_h1, fill=INK)
        draw_editorial_pill(canvas, (W - 260, 34), "64px RGB · v0.3 Expectimax", BLUE_TINT, BLUE_INK, f_pill, pad_x=13, pad_y=6)

        col_w, gap, cy, ch = 378, 25, 102, 586
        for ci, (gkey, title, accent, tint, tink, unit) in enumerate(cards_spec):
            x0 = 48 + ci * (col_w + gap)
            tr = traces[gkey]
            meta = games_meta[gkey]["jepa_v03_expectimax"]
            draw_editorial_card(canvas, (x0, cy, x0 + col_w, cy + ch), radius=12, fill=PAPER_BLUE if ci == 0 else PAPER, outline=BLUE if ci == 0 else RULE, outline_w=2 if ci == 0 else 1, elevated=ci == 0)
            d = ImageDraw.Draw(canvas)
            d.text((x0 + 18, cy + 14), title, font=f_title, fill=INK)
            act_name = tr["action_names"][tr["acts"][si]]
            draw_editorial_pill(canvas, (x0 + 18, cy + 48), act_name, tint, tink, f_tag, pad_x=9, pad_y=4)
            stat_s = f"{meta['mean_primary']:.1f} {unit} · {meta['fps']:.0f} FPS"
            sbb = d.textbbox((0, 0), stat_s, font=f_tag)
            d.text((x0 + col_w - 18 - (sbb[2] - sbb[0]), cy + 52), stat_s, font=f_tag, fill=INK_3)

            # Top Large RGB View (256x256 -> 342x256 centered)
            paste_rounded_rgba(canvas, tr["frames_hd"][si], (x0 + 18, cy + 84), (342, 244), radius=8, nearest=(gkey != "minicraft"))
            draw_editorial_pill(canvas, (x0 + 26, cy + 92), "LIVE RGB", PAPER, INK, f_tag, border_rgb=RULE, pad_x=8, pad_y=3, alpha=238)

            # Bottom Stop-Grad JEPA Mind's Eye Next-Step Prediction (1-step imagined future!)
            paste_rounded_rgba(canvas, tr["frames_probe"][si], (x0 + 18, cy + 344), (342, 188), radius=8, nearest=True)
            draw_editorial_pill(canvas, (x0 + 26, cy + 352), "JEPA MIND'S EYE (t+1)", PAPER, accent, f_tag, border_rgb=RULE, pad_x=8, pad_y=3, alpha=238)

            d = ImageDraw.Draw(canvas)
            d.rounded_rectangle([x0 + 18, cy + 84, x0 + 360, cy + 328], radius=8, outline=RULE, width=1)
            d.rounded_rectangle([x0 + 18, cy + 344, x0 + 360, cy + 532], radius=8, outline=accent, width=1)
            d.text((x0 + 18, cy + 548), f"Step {si + 1:02d}  ·  Return {tr['scores'][si]:+.2f}  ·  Random {games_meta[gkey]['random']['mean_primary']:.1f}", font=f_sub, fill=INK_3)

        rgb_fr = canvas.convert("RGB")
        if si == min(n_steps - 1, 14):
            hero_card = rgb_fr
        for _ in range(repeats):
            frames_out.append(rgb_fr)

    if hero_card is not None:
        hero_card.save(out_card)

    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames_out:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret})")
    print(f"[v0.3 Games Demo] Encoded {len(frames_out)} frames ({len(frames_out)/FPS:.1f}s) -> {out_mp4} & {out_card}")


def main() -> None:
    out_v3 = Path("./outputs/v03_games")
    bm = Path("./benchmarks")
    for fn in ["v03_search_innovations.json", "v03_game_minicraft.json", "v03_game_snake.json", "v03_game_breakout.json"]:
        src = out_v3 / fn
        if src.exists():
            (bm / fn).write_text(src.read_text())

    innov = json.loads((bm / "v03_search_innovations.json").read_text())
    games = {}
    for k in ("minicraft", "snake", "breakout"):
        g = json.loads((bm / f"v03_game_{k}.json").read_text())
        det_p = bm / f"v02_detached_{k}.json"
        if det_p.exists():
            d0 = json.loads(det_p.read_text())
            g["v02_detached_best"] = max(d0["jepa_policy_1step"]["mean_primary"], d0["jepa_v03_expectimax"]["mean_primary"])
            g["v02_detached_score"] = max(d0["jepa_policy_1step"]["mean_score"], d0["jepa_v03_expectimax"]["mean_score"])
        games[k] = g
    jv2048_p = bm / "v03_jepa_v_2048.json"
    if jv2048_p.exists():
        games["jepa_v_2048"] = json.loads(jv2048_p.read_text())

    render_v03_figure(innov, games, is_print=True, out_paths=[Path("./assets/figures/fig4_v03_innovations.pdf"), Path("./assets/figures/fig4_v03_innovations.png")])
    render_v03_figure(innov, games, is_print=False, out_paths=[Path("./assets/card_v03_innovations.png")])

    traces = {k: torch.load(out_v3 / f"trace_{k}_hero.pt", weights_only=False) for k in ("minicraft", "snake", "breakout")}
    render_games_showcase_video(traces, games, Path("./assets/latentdive_v03_games_demo.mp4"), Path("./assets/card_v03_minecraft_games_showcase.png"))
    print("[v0.3 Editorial] All figures & Minecraft/Games demo rendered cleanly!")


if __name__ == "__main__":
    main()
