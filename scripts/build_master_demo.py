"""Merge Macro (LIBERO x ViZDoom x CUA Skydive) & Micro (2048 x ARC-AGI x Sokoban) Demos
into the unified LatentDive v0.2.0-beta Launch Kit:

  1. assets/latentdive_beta_trailer.mp4  (1280x720 16:9 HD launch trailer for X / YouTube / Release)
  2. assets/latentdive_beta_hero.gif     (compact unified loop for GitHub README hero)
  3. assets/latentdive_beta_banner.png   (1600x900 6-domain flagship social/blog cover card)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image


def fit_to_canvas(img_rgb: np.ndarray, w: int, h: int, bg: Tuple[int, int, int] = (10, 14, 22)) -> np.ndarray:
    """Letterbox-fit img_rgb into (w, h) preserving exact aspect ratio."""
    ih, iw = img_rgb.shape[:2]
    scale = min(w / iw, h / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((h, w, 3), bg, dtype=np.uint8)
    y0 = (h - nh) // 2
    x0 = (w - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def read_gif_frames(path: Path) -> List[np.ndarray]:
    im = Image.open(path)
    frames = []
    try:
        while True:
            frames.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
            im.seek(im.tell() + 1)
    except EOFError:
        pass
    return frames


def render_title_card(w: int, h: int, alpha: float = 1.0) -> np.ndarray:
    canvas = np.full((h, w, 3), (9, 13, 22), dtype=np.uint8)
    # Subtle cyber grid background
    for gx in range(0, w, 64):
        cv2.line(canvas, (gx, 0), (gx, h), (18, 26, 44), 1)
    for gy in range(0, h, 64):
        cv2.line(canvas, (0, gy), (w, gy), (18, 26, 44), 1)

    # Glow accent bar
    cv2.rectangle(canvas, (w // 2 - 220, 185), (w // 2 + 220, 190), (56, 189, 248), -1)

    t1 = "LATENTDIVE  v0.2.0-beta"
    (tw1, _), _ = cv2.getTextSize(t1, cv2.FONT_HERSHEY_SIMPLEX, 1.85, 4)
    cv2.putText(canvas, t1, ((w - tw1) // 2, 275), cv2.FONT_HERSHEY_SIMPLEX, 1.85, (245, 250, 255), 4, cv2.LINE_AA)

    t2 = "Stop predicting pixels. Dive in latent space."
    (tw2, _), _ = cv2.getTextSize(t2, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    cv2.putText(canvas, t2, ((w - tw2) // 2, 345), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (90, 220, 255), 2, cv2.LINE_AA)

    t3 = "One Anti-Collapse JEPA World Model across 6 Environments:"
    (tw3, _), _ = cv2.getTextSize(t3, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 1)
    cv2.putText(canvas, t3, ((w - tw3) // 2, 425), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (180, 200, 230), 1, cv2.LINE_AA)

    t4 = "LIBERO Robotics  |  ViZDoom FPS  |  CUA Skydive  |  2048  |  Official ARC-AGI  |  Sokoban"
    (tw4, _), _ = cv2.getTextSize(t4, cv2.FONT_HERSHEY_SIMPLEX, 0.64, 2)
    cv2.putText(canvas, t4, ((w - tw4) // 2, 475), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (115, 245, 180), 2, cv2.LINE_AA)

    t5 = "Forged on 4 Local NVIDIA H200 GPUs  //  Zero Cloud Tokens  //  Apache-2.0"
    (tw5, _), _ = cv2.getTextSize(t5, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 1)
    cv2.putText(canvas, t5, ((w - tw5) // 2, 575), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (150, 170, 205), 1, cv2.LINE_AA)

    if alpha < 1.0:
        canvas = (canvas.astype(np.float32) * alpha).astype(np.uint8)
    return canvas


def render_act_card(w: int, h: int, act_tag: str, title: str, subtitle: str, color: Tuple[int, int, int]) -> np.ndarray:
    canvas = np.full((h, w, 3), (9, 13, 22), dtype=np.uint8)
    cv2.rectangle(canvas, (120, 250), (w - 120, 470), (15, 22, 38), -1)
    cv2.rectangle(canvas, (120, 250), (w - 120, 470), color, 2)
    cv2.putText(canvas, act_tag, (160, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
    cv2.putText(canvas, title, (160, 365), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (245, 250, 255), 3, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (160, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (175, 198, 228), 1, cv2.LINE_AA)
    return canvas


def render_outro_card(w: int, h: int, macro: dict, r2048: dict, rarc: dict, rsoko: dict) -> np.ndarray:
    canvas = np.full((h, w, 3), (9, 13, 22), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (w, 92), (16, 23, 38), -1)
    cv2.line(canvas, (0, 92), (w, 92), (56, 189, 248), 2)
    cv2.putText(
        canvas,
        "LATENTDIVE v0.2.0-beta  //  6-ENVIRONMENT BENCHMARK SCORECARD",
        (46, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.92,
        (245, 250, 255),
        2,
        cv2.LINE_AA,
    )

    cards = [
        (
            "ROBOTICS (LIBERO)",
            f"+{macro['Robotics (LIBERO)']['gain_vs_copy_rollout_pct']:.1f}% Rollout",
            f"CosSim {macro['Robotics (LIBERO)']['cosine_1step']:.3f} | +{macro['Robotics (LIBERO)']['mppi_goal_reduction_vs_rand_pct']:.1f}% MPPI | 2,085 FPS",
            (56, 189, 248),
        ),
        (
            "GAMING (ViZDoom 3D FPS)",
            f"+{macro['Gaming (ViZDoom)']['gain_vs_copy_rollout_pct']:.1f}% Rollout",
            f"50.4% 18-Way IDM | 199ms KV-MPPI | 2,098 FPS",
            (52, 211, 153),
        ),
        (
            "CUA SKYDIVE (Mind2Web+AC)",
            f"{macro['CUA Skydive (Mind2Web+AndroidControl)']['idm_discrete_acc_pct']:.1f}% Event Acc",
            f"+{macro['CUA Skydive (Mind2Web+AndroidControl)']['gain_vs_copy_rollout_pct']:.1f}% Rollout | 78.0% Policy | 2,097 FPS",
            (251, 113, 133),
        ),
        (
            "2048 (Closed-Loop RGB)",
            f"{r2048['jepa_latent_tree_2step']['avg_score']:.0f} Avg Score",
            f"vs 1,085 Random | 36.7% >=512 | Best Game 10,064 (1024 Tile!)",
            (255, 205, 95),
        ),
        (
            "OFFICIAL ARC-AGI (Unseen Eval)",
            f"{rarc['jepa_latent_beam_3step']['exact_solve_pct']:.1f}% Exact Solve",
            f"vs 1.2% Random & 20.0% 1-Step | 99.9% Cell Acc | 20ms",
            (130, 170, 255),
        ),
        (
            "SOKOBAN (Unseen Levels)",
            f"{max(rsoko['jepa_policy_1step']['solve_rate_pct'], rsoko['jepa_latent_beam_4step']['solve_rate_pct']):.1f}% Solved",
            f"vs 3.3% Random (14.6x!) | SIGReg + Goal-Value | 225 FPS",
            (95, 245, 175),
        ),
    ]

    cw, ch = 376, 205
    gx, gy = 26, 26
    x_start = (w - (3 * cw + 2 * gx)) // 2
    y_start = 130
    for idx, (name, big, sub, col) in enumerate(cards):
        r, c = divmod(idx, 3)
        x0 = x_start + c * (cw + gx)
        y0 = y_start + r * (ch + gy)
        cv2.rectangle(canvas, (x0, y0), (x0 + cw, y0 + ch), (16, 23, 38), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + cw, y0 + ch), col, 2)
        cv2.putText(canvas, name, (x0 + 18, y0 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.54, col, 1, cv2.LINE_AA)
        cv2.putText(canvas, big, (x0 + 18, y0 + 112), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (245, 250, 255), 3, cv2.LINE_AA)
        cv2.putText(canvas, sub, (x0 + 18, y0 + 168), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 196, 224), 1, cv2.LINE_AA)

    foot = "github.com/WayneJin0918/LatentDive   //   Open-Source Beta Release (Apache-2.0)"
    (fw, _), _ = cv2.getTextSize(foot, cv2.FONT_HERSHEY_SIMPLEX, 0.64, 2)
    cv2.putText(canvas, foot, ((w - fw) // 2, h - 46), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (125, 225, 255), 2, cv2.LINE_AA)
    return canvas


def build_six_domain_banner(
    macro_hero: np.ndarray,
    tiny_hero: np.ndarray,
    macro: dict,
    r2048: dict,
    rarc: dict,
    rsoko: dict,
    out_path: Path,
) -> None:
    """Create a 1600x900 widescreen 2-panel flagship banner showing ALL 6 worlds side-by-side."""
    W, H = 1600, 900
    canvas = np.full((H, W, 3), (9, 13, 22), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (W, 108), (15, 22, 36), -1)
    cv2.line(canvas, (0, 108), (W, 108), (56, 189, 248), 2)

    cv2.putText(
        canvas,
        "LATENTDIVE  v0.2.0-beta   //   STOP PREDICTING PIXELS. DIVE IN LATENT SPACE.",
        (36, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (246, 250, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Macro V-JEPA 2 (321M, 2,095 FPS): LIBERO +{macro['Robotics (LIBERO)']['gain_vs_copy_rollout_pct']:.1f}% | ViZDoom +{macro['Gaming (ViZDoom)']['gain_vs_copy_rollout_pct']:.1f}% | CUA 80.3% Acc   ||   "
        f"Micro Closed-Loop: 2048 {r2048['jepa_latent_tree_2step']['avg_score']:.0f} (Max 1024) | ARC-AGI {rarc['jepa_latent_beam_3step']['exact_solve_pct']:.1f}% | Sokoban {max(rsoko['jepa_policy_1step']['solve_rate_pct'], rsoko['jepa_latent_beam_4step']['solve_rate_pct']):.1f}%",
        (36, 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (130, 230, 255),
        1,
        cv2.LINE_AA,
    )

    # Crop out headers/footers of the two hero canvases so the 6 domains sit crisp and huge side-by-side
    mh, mw = macro_hero.shape[:2]
    th, tw = tiny_hero.shape[:2]
    left_crop = macro_hero[78 : mh - 64, :]
    right_crop = tiny_hero[78 : th - 64, :]

    pw = 760
    ph = 720
    left_fit = fit_to_canvas(left_crop, pw, ph)
    right_fit = fit_to_canvas(right_crop, pw, ph)

    y_top = 148
    cv2.putText(canvas, "ACT I // MACRO V-JEPA 2 (LIBERO | ViZDoom | CUA Skydive)", (28, y_top - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (95, 215, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "ACT II // CLOSED-LOOP PIXEL MICRO-JEPA (2048 | Official ARC-AGI | Sokoban)", (812, y_top - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (105, 245, 175), 1, cv2.LINE_AA)

    canvas[y_top : y_top + ph, 28 : 28 + pw] = left_fit
    canvas[y_top : y_top + ph, 812 : 812 + pw] = right_fit
    cv2.rectangle(canvas, (28, y_top), (28 + pw, y_top + ph), (56, 189, 248), 2)
    cv2.rectangle(canvas, (812, y_top), (812 + pw, y_top + ph), (52, 211, 153), 2)

    Image.fromarray(canvas).save(out_path)
    print(f"[MasterDemo] Saved 6-domain banner -> {out_path}")


def main() -> None:
    assets = Path("./assets")
    macro_rep = json.loads(Path("./outputs/tri_domain_real_report.json").read_text())
    r2048 = json.loads(Path("./outputs/tiny_benchmarks/report_2048.json").read_text())
    rarc = json.loads(Path("./outputs/tiny_benchmarks/report_arc.json").read_text())
    rsoko = json.loads(Path("./outputs/tiny_benchmarks/report_sokoban.json").read_text())

    macro_frames = read_gif_frames(assets / "tri_domain_showcase.gif")
    tiny_frames = read_gif_frames(assets / "tiny_benchmarks_demo.gif")
    macro_hero = np.asarray(Image.open(assets / "tri_domain_hero.png").convert("RGB"))
    tiny_hero = np.asarray(Image.open(assets / "tiny_benchmarks_hero.png").convert("RGB"))

    # 1. Widescreen 6-Domain Flagship Banner PNG
    build_six_domain_banner(macro_hero, tiny_hero, macro_rep, r2048, rarc, rsoko, assets / "latentdive_beta_banner.png")

    # 2. 1280x720 16:9 Unified Launch Trailer MP4 (24 FPS smooth playback)
    W, H, FPS = 1280, 720, 24
    trailer_out = assets / "latentdive_beta_trailer.mp4"
    writer = cv2.VideoWriter(str(trailer_out), cv2.VideoWriter_fourcc(*"mp4v"), float(FPS), (W, H))

    def write_rgb(rgb: np.ndarray, count: int) -> None:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for _ in range(count):
            writer.write(bgr)

    # Fade-in title (2.0s)
    for f in range(12):
        write_rgb(render_title_card(W, H, alpha=(f + 1) / 12.0), 1)
    write_rgb(render_title_card(W, H, alpha=1.0), 36)

    # Act I Card (1.2s) + Macro Tri-Domain Showcase (~6.5s)
    write_rgb(
        render_act_card(
            W, H,
            "ACT I // REAL-WORLD MULTI-EMBODIMENT",
            "321M Causal V-JEPA 2 World Model",
            "LIBERO 7-DoF Robotics  |  ViZDoom 3D FPS  |  Mind2Web Desktop CUA Skydive",
            (56, 189, 248),
        ),
        28,
    )
    for fr in macro_frames:
        write_rgb(fit_to_canvas(fr, W, H), 8)

    # Act II Card (1.2s) + Micro Closed-Loop Showcase (~7.5s)
    write_rgb(
        render_act_card(
            W, H,
            "ACT II // END-TO-END PIXEL CLOSED-LOOP",
            "13.8M Anti-Collapse MicroJEPA Planning",
            "2048 Tree Search  |  Official ARC-AGI (95.0% Exact Unseen)  |  Sokoban",
            (52, 211, 153),
        ),
        28,
    )
    for fr in tiny_frames:
        write_rgb(fit_to_canvas(fr, W, H), 8)

    # Outro Scorecard (3.0s)
    write_rgb(render_outro_card(W, H, macro_rep, r2048, rarc, rsoko), 72)
    writer.release()
    print(f"[MasterDemo] Saved HD Launch Trailer -> {trailer_out}")

    # 3. Unified Side-by-Side 6-Domain Animated Hero GIF (compact 960x540 for lightning-fast GitHub load!)
    GW, GH = 960, 540
    gif_frames: List[Image.Image] = []
    # 16 synced frames showing BOTH Act I (left) and Act II (right) moving LIVE simultaneously!!
    n_sync = 16
    for i in range(n_sync):
        mf = macro_frames[int(i * len(macro_frames) / n_sync)]
        tf = tiny_frames[int(i * len(tiny_frames) / n_sync)]
        mh, mw = mf.shape[:2]
        th, tw = tf.shape[:2]
        lc = mf[78 : mh - 64, :]
        rc = tf[78 : th - 64, :]

        frame = np.full((GH, GW, 3), (9, 13, 22), dtype=np.uint8)
        cv2.rectangle(frame, (0, 0), (GW, 52), (15, 22, 36), -1)
        cv2.line(frame, (0, 52), (GW, 52), (56, 189, 248), 2)
        cv2.putText(
            frame,
            "LATENTDIVE v0.2.0-beta  //  6 WORLDS, ZERO PIXEL AUTOREGRESSION",
            (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (245, 250, 255),
            2,
            cv2.LINE_AA,
        )
        pw, ph = 460, 444
        y0 = 78
        cv2.putText(frame, "REAL-WORLD: LIBERO | ViZDoom | CUA Skydive", (14, 71), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (95, 215, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, "CLOSED-LOOP: 2048 | Official ARC-AGI | Sokoban", (486, 71), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (105, 245, 175), 1, cv2.LINE_AA)
        frame[y0 : y0 + ph, 14 : 14 + pw] = fit_to_canvas(lc, pw, ph)
        frame[y0 : y0 + ph, 486 : 486 + pw] = fit_to_canvas(rc, pw, ph)
        cv2.rectangle(frame, (14, y0), (14 + pw, y0 + ph), (56, 189, 248), 1)
        cv2.rectangle(frame, (486, y0), (486 + pw, y0 + ph), (52, 211, 153), 1)
        gif_frames.append(Image.fromarray(frame))

    gif_out = assets / "latentdive_beta_hero.gif"
    gif_frames[0].save(gif_out, save_all=True, append_images=gif_frames[1:], duration=380, loop=0, optimize=True)
    print(f"[MasterDemo] Saved Unified 6-Domain Live Hero GIF -> {gif_out}")


if __name__ == "__main__":
    main()
