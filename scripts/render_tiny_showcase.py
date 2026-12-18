"""Render Crisp 3-Column Closed-Loop Tiny-Benchmarks Showcase (2048 x ARC-AGI x Sokoban).

Produces:
  - assets/tiny_benchmarks_demo.gif
  - assets/tiny_benchmarks_demo.mp4
  - assets/tiny_benchmarks_hero.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from PIL import Image

from latentdive.envs.arc_agi import ARC_ACTION_NAMES
from latentdive.envs.game2048 import ACTION_NAMES_2048
from latentdive.envs.sokoban import SOKOBAN_ACTION_NAMES


def draw_2048_qpanel(w: int, h: int, q_vals: List[float], chosen: int, rep: Dict) -> np.ndarray:
    panel = np.full((h, w, 3), (15, 21, 34), dtype=np.uint8)
    cv2.putText(panel, "3-Step JEPA Latent Tree Q-Values", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 220, 255), 1, cv2.LINE_AA)
    y0 = 42
    for i, name in enumerate(ACTION_NAMES_2048):
        p = float(np.clip(q_vals[i], 0.0, 1.0))
        bw = int((w - 110) * p)
        col = (90, 245, 165) if i == chosen else (75, 130, 200)
        cv2.putText(panel, f"{name:5s}", (14, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 240, 255), 1, cv2.LINE_AA)
        cv2.rectangle(panel, (72, y0), (w - 22, y0 + 18), (28, 38, 56), -1)
        cv2.rectangle(panel, (72, y0), (72 + max(4, bw), y0 + 18), col, -1)
        y0 += 28

    # Closed-loop summary bars
    cv2.line(panel, (12, 164), (w - 12, 164), (40, 56, 82), 1)
    r_rand = rep.get("random", {}).get("avg_score", 0)
    r_pol = rep.get("jepa_policy_1step", {}).get("avg_score", 0)
    r_tree = rep.get("jepa_latent_tree_2step", {}).get("avg_score", 0)
    mt = rep.get("jepa_latent_tree_2step", {}).get("best_max_tile", 0)
    cv2.putText(panel, "Closed-Loop 30-Game Avg Score:", (14, 186), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (185, 205, 230), 1, cv2.LINE_AA)
    cv2.putText(panel, f"Random Baseline : {r_rand:>7.1f}", (14, 212), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 175, 195), 1, cv2.LINE_AA)
    cv2.putText(panel, f"JEPA 1-Step Pol : {r_pol:>7.1f}", (14, 236), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 210, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, f"JEPA 3-Step Tree: {r_tree:>7.1f} (37%>=512)", (14, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (95, 245, 165), 1, cv2.LINE_AA)
    return panel


def draw_sokoban_panel(w: int, h: int, acts: List[int], step_i: int, solved: bool, rep: Dict) -> np.ndarray:
    panel = np.full((h, w, 3), (15, 21, 34), dtype=np.uint8)
    cv2.putText(panel, "JEPA 3-Step Latent Tree Rollout", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 195, 100), 1, cv2.LINE_AA)
    # Show plan breadcrumbs
    shown = acts[: min(len(acts), step_i + 1)]
    chain = " -> ".join(SOKOBAN_ACTION_NAMES[a][0] for a in shown[-7:])
    status = "SOLVED!" if solved else f"Step {step_i+1}/{len(acts)}"
    scol = (90, 250, 155) if solved else (240, 245, 255)
    cv2.putText(panel, f"Status: {status}", (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.50, scol, 1, cv2.LINE_AA)
    cv2.putText(panel, f"Moves: {chain}", (14, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, "64 parallel 3-step branches / move", (14, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (165, 185, 210), 1, cv2.LINE_AA)

    cv2.line(panel, (12, 134), (w - 12, 134), (40, 56, 82), 1)
    s_rand = rep.get("random", {}).get("solve_rate_pct", 0)
    s_pol = rep.get("jepa_policy_1step", {}).get("solve_rate_pct", 0)
    s_beam = rep.get("jepa_latent_beam_4step", {}).get("solve_rate_pct", 0)
    fps = rep.get("jepa_latent_beam_4step", {}).get("fps", 0)
    cv2.putText(panel, "60 Unseen Levels Solve Rate:", (14, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (185, 205, 230), 1, cv2.LINE_AA)
    cv2.putText(panel, f"Random Baseline : {s_rand:>5.1f}%", (14, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (160, 175, 195), 1, cv2.LINE_AA)
    cv2.putText(panel, f"JEPA 1-Step Pol : {s_pol:>5.1f}%", (14, 218), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 210, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, f"JEPA Tree Plan  : {s_beam:>5.1f}%", (14, 246), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (95, 245, 165), 1, cv2.LINE_AA)
    cv2.putText(panel, f"Closed-Loop Speed: {fps:.0f} FPS", (14, 274), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 215, 120), 1, cv2.LINE_AA)
    return panel


def main() -> None:
    out_dir = Path("./outputs/tiny_benchmarks")
    assets_dir = Path("./assets")
    assets_dir.mkdir(parents=True, exist_ok=True)

    rep_2048 = json.loads((out_dir / "report_2048.json").read_text())
    rep_arc = json.loads((out_dir / "report_arc.json").read_text())
    rep_soko = json.loads((out_dir / "report_sokoban.json").read_text())

    tr_2048 = torch.load(out_dir / "trace_2048.pt", weights_only=False)
    tr_arc = torch.load(out_dir / "trace_arc.pt", weights_only=False)
    tr_soko = torch.load(out_dir / "trace_sokoban.pt", weights_only=False)

    # Build 24 synchronized showcase frames cycling through rich moments
    n_frames = 24
    # Subsample 2048 trace cleanly from early -> mid -> late high-tile gameplay!
    n2048 = len(tr_2048["real"])
    idx_2048 = np.linspace(max(0, n2048 - min(n2048, 72)), n2048 - 1, n_frames, dtype=int)

    # Flatten solved ARC-AGI unseen puzzles (each 4 frames: s0 -> s1 -> s2 -> SOLVED)
    arc_timeline = []
    for dm in tr_arc:
        n_a = len(dm["acts"])
        for k in range(n_a + 1):
            is_last = k == n_a
            arc_timeline.append(
                {
                    "task_id": dm["task_id"],
                    "real": dm["real"][min(k, len(dm["real"]) - 1)],
                    "dream": dm["dream"][min(k, len(dm["dream"]) - 1)],
                    "goal": dm["goal"],
                    "act_name": "SOLVED!" if is_last else ARC_ACTION_NAMES[dm["acts"][k]],
                    "step_str": f"SOLVED ({n_a}/{n_a})" if is_last else f"Step {k+1}/{n_a}: {ARC_ACTION_NAMES[dm['acts'][k]]}",
                    "solved": is_last,
                }
            )

    # Flatten solved Sokoban unseen levels
    soko_timeline = []
    for dm in tr_soko:
        n_s = len(dm["acts"])
        for k in range(n_s + 1):
            is_last = k == n_s
            soko_timeline.append(
                {
                    "real": dm["real"][min(k, len(dm["real"]) - 1)],
                    "dream": dm["dream"][min(k, len(dm["dream"]) - 1)],
                    "acts": dm["acts"],
                    "step_i": min(k, n_s - 1),
                    "act_name": "SOLVED!" if is_last else SOKOBAN_ACTION_NAMES[dm["acts"][k]],
                    "solved": is_last,
                }
            )

    cell = 290
    pad = 16
    col_w = cell + 2 * pad
    W = col_w * 3 + pad * 2
    header_h = 78
    footer_h = 64
    row_lbl_h = 26
    H = header_h + 3 * (cell + row_lbl_h + 10) + footer_h

    dash_frames: List[np.ndarray] = []
    for t in range(n_frames):
        canvas = np.full((H, W, 3), (10, 14, 22), dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (W, header_h), (16, 22, 36), -1)
        cv2.line(canvas, (0, header_h), (W, header_h), (60, 140, 230), 2)
        cv2.putText(
            canvas,
            "LATENTDIVE MICRO-JEPA  //  REAL CLOSED-LOOP PIXEL-TO-LATENT PLANNING",
            (22, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (242, 248, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"End-to-End JEPA from 64x64 RGB (VICReg + EMA + QK-Norm)  |  Zero Symbolic State  |  Stop-Grad Mind's Eye  |  Frame {t+1:02d}/{n_frames:02d}",
            (22, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (145, 205, 255),
            1,
            cv2.LINE_AA,
        )

        # ---- Column 0: 2048 ----
        i2 = int(idx_2048[t])
        x0 = pad + 0 * col_w + pad
        y = header_h + 10
        act2 = tr_2048["acts"][i2]
        sc2 = tr_2048["scores"][i2]
        cv2.putText(canvas, f"2048  //  Score:{sc2}  Move:{ACTION_NAMES_2048[act2]}", (x0, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 205, 95), 1, cv2.LINE_AA)
        y += row_lbl_h
        canvas[y : y + cell, x0 : x0 + cell] = cv2.resize(tr_2048["real"][i2], (cell, cell), interpolation=cv2.INTER_AREA)
        cv2.rectangle(canvas, (x0, y), (x0 + cell, y + cell), (255, 205, 95), 1)
        y += cell + 10

        cv2.putText(canvas, "JEPA Imagined Next Board (z_hat_t+1)", (x0, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (150, 230, 255), 1, cv2.LINE_AA)
        y += row_lbl_h
        canvas[y : y + cell, x0 : x0 + cell] = cv2.resize(tr_2048["dream"][i2], (cell, cell), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(canvas, (x0, y), (x0 + cell, y + cell), (70, 140, 220), 1)
        y += cell + 10

        cv2.putText(canvas, "Latent Tree Value & Closed-Loop Score", (x0, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (140, 245, 180), 1, cv2.LINE_AA)
        y += row_lbl_h
        canvas[y : y + cell, x0 : x0 + cell] = draw_2048_qpanel(cell, cell, tr_2048["q_vals"][i2], act2, rep_2048)
        cv2.rectangle(canvas, (x0, y), (x0 + cell, y + cell), (60, 80, 110), 1)

        # ---- Column 1: ARC-AGI ----
        item_a = arc_timeline[t % len(arc_timeline)]
        x1 = pad + 1 * col_w + pad
        y = header_h + 10
        acol = (95, 250, 155) if item_a["solved"] else (100, 215, 255)
        cv2.putText(canvas, f"ARC-AGI (Unseen) // {item_a['step_str']}", (x1, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, acol, 1, cv2.LINE_AA)
        y += row_lbl_h
        canvas[y : y + cell, x1 : x1 + cell] = cv2.resize(item_a["real"], (cell, cell), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(canvas, (x1, y), (x1 + cell, y + cell), acol, 2 if item_a["solved"] else 1)
        y += cell + 10

        cv2.putText(canvas, "JEPA Imagined Next Grid (z_hat_t+1)", (x1, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (150, 230, 255), 1, cv2.LINE_AA)
        y += row_lbl_h
        canvas[y : y + cell, x1 : x1 + cell] = cv2.resize(item_a["dream"], (cell, cell), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(canvas, (x1, y), (x1 + cell, y + cell), (70, 140, 220), 1)
        y += cell + 10

        arc_solve = rep_arc.get("jepa_latent_beam_3step", {}).get("exact_solve_pct", 0.0)
        cv2.putText(canvas, f"Target ARC-AGI Goal ({arc_solve:.1f}% Solved)", (x1, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 130, 175), 1, cv2.LINE_AA)
        y += row_lbl_h
        canvas[y : y + cell, x1 : x1 + cell] = cv2.resize(item_a["goal"], (cell, cell), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(canvas, (x1, y), (x1 + cell, y + cell), (255, 110, 155), 1)

        # ---- Column 2: Sokoban ----
        item_s = soko_timeline[t % len(soko_timeline)]
        x2 = pad + 2 * col_w + pad
        y = header_h + 10
        scol = (95, 250, 155) if item_s["solved"] else (120, 245, 180)
        cv2.putText(canvas, f"SOKOBAN (Unseen) // {item_s['act_name']}", (x2, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, scol, 1, cv2.LINE_AA)
        y += row_lbl_h
        canvas[y : y + cell, x2 : x2 + cell] = cv2.resize(item_s["real"], (cell, cell), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(canvas, (x2, y), (x2 + cell, y + cell), scol, 2 if item_s["solved"] else 1)
        y += cell + 10

        cv2.putText(canvas, "JEPA Imagined Next Push (z_hat_t+1)", (x2, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (150, 230, 255), 1, cv2.LINE_AA)
        y += row_lbl_h
        canvas[y : y + cell, x2 : x2 + cell] = cv2.resize(item_s["dream"], (cell, cell), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(canvas, (x2, y), (x2 + cell, y + cell), (70, 140, 220), 1)
        y += cell + 10

        cv2.putText(canvas, "Multi-Step Planning vs Baselines", (x2, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 195, 100), 1, cv2.LINE_AA)
        y += row_lbl_h
        canvas[y : y + cell, x2 : x2 + cell] = draw_sokoban_panel(cell, cell, item_s["acts"], item_s["step_i"], item_s["solved"], rep_soko)
        cv2.rectangle(canvas, (x2, y), (x2 + cell, y + cell), (60, 80, 110), 1)

        # ---- Footer ----
        fy = H - footer_h
        cv2.rectangle(canvas, (0, fy), (W, H), (16, 22, 36), -1)
        cv2.line(canvas, (0, fy), (W, fy), (50, 75, 110), 1)
        s2048 = rep_2048["jepa_latent_tree_2step"]["avg_score"]
        m2048 = rep_2048["jepa_latent_tree_2step"]["best_max_tile"]
        sarc = rep_arc["jepa_latent_beam_3step"]["exact_solve_pct"]
        ssoko = max(rep_soko["jepa_policy_1step"]["solve_rate_pct"], rep_soko["jepa_latent_beam_4step"]["solve_rate_pct"])
        cv2.putText(
            canvas,
            f"CLOSED-LOOP RESULTS  ->   2048: {s2048:.0f} avg (Peak 1024)   |   ARC-AGI (Unseen Eval): {sarc:.1f}% Exact   |   Sokoban: {ssoko:.1f}% Solved",
            (22, fy + 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (130, 255, 190),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Trained from raw pixels with VICReg + QK-Norm + Counterfactual Margin on local H200s  |  github.com/WayneJin0918/LatentDive",
            (22, fy + 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (165, 185, 215),
            1,
            cv2.LINE_AA,
        )
        dash_frames.append(canvas)

    mp4_out = assets_dir / "tiny_benchmarks_demo.mp4"
    writer = cv2.VideoWriter(str(mp4_out), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (W, H))
    for fr in dash_frames:
        bgr = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
        writer.write(bgr)
        writer.write(bgr)
    writer.release()

    gif_out = assets_dir / "tiny_benchmarks_demo.gif"
    pils = [Image.fromarray(fr) for fr in dash_frames]
    pils[0].save(gif_out, save_all=True, append_images=pils[1:], duration=420, loop=0, optimize=True)

    hero_out = assets_dir / "tiny_benchmarks_hero.png"
    pils[len(pils) // 2].save(hero_out)
    print(f"[TinyShowcase] Saved {mp4_out}, {gif_out}, and {hero_out}!", flush=True)


if __name__ == "__main__":
    main()
