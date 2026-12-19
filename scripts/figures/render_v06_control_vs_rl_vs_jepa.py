"""Render 3 Publication-Grade Luminous Editorial Figures (fig13–fig15) for Wave F (v0.6):
Traditional Automatic Control vs Reinforcement Learning vs JEPA — Speed & Accuracy Showdown.

Matches LatentLab's Epoch AI / Wenhao Chai light editorial aesthetic (#FFFFFF paper, Hanken Grotesk
+ JetBrains Mono, #1A73E8 Cobalt, #188038 Forest, #E37400 Ochre, #C5221F Crimson, #6E56CF Plum).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.render_latent_space_figures import C, _save_pair, apply_style


def _load(name: str) -> Dict:
    return json.loads((Path("benchmarks") / name).read_text())


def _by_sub(rows: List[Dict], substr: str) -> Dict:
    for r in rows:
        if substr in r["method"]:
            return r
    raise KeyError(f"Could not find '{substr}' in {[r['method'] for r in rows]}")


# ---------------------------------------------------------------------------
# Figure 13: Speed (Log ms/step & Hz) vs Accuracy Pareto & Visual Clutter Fragility
# ---------------------------------------------------------------------------
def render_fig13(is_print: bool = False) -> None:
    c01 = _load("v06_C01_pusht_control_rl_jepa.json")
    c01b = _load("v06_C01b_jepa_pretrained_iql_isolation.json")
    clean = c01["regimes"]["clean"]
    dist3 = c01["regimes"]["distractors_3"]
    cam3 = c01["regimes"]["camouflaged_3"]

    apply_style(is_print)
    fs_t, fs_l, fs_k = (7.9, 6.7, 5.7) if is_print else (10.9, 9.1, 8.0)
    figsize = (7.3, 2.85) if is_print else (15.6, 5.55)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 180, gridspec_kw={"width_ratios": [1.22, 1.08, 0.98]})
    fig.subplots_adjust(left=0.050, right=0.984, top=0.77 if not is_print else 0.84, bottom=0.20, wspace=0.27)

    if not is_print:
        fig.suptitle("Traditional Control vs Reinforcement Learning vs JEPA: Speed (ms/step) & Accuracy on Push-T", fontsize=13.7, fontweight=600, x=0.050, y=0.965, ha="left")
        fig.text(0.050, 0.908, "Privileged/Vision Classical Control (PD, MPPI), Online/Offline RL (PPO, DrQ-SAC, State-SAC, IQL, TD3+BC) & CALI-JEPA across 3 clutter regimes (C-01 & C-01b)", fontsize=9.0, color=C["gray_dark"])

    # (a) Log-Latency (ms/step) vs Success Rate (%) on Push-T + 3 Distractors (+ Clean/Camouflaged CV)
    ax = axes[0]
    ax.axvspan(0.005, 1.0, color="#F1F3F4", alpha=0.55, zorder=0)
    ax.axvspan(1.0, 10.0, color="#E6F4EA", alpha=0.35, zorder=0)
    ax.axvspan(10.0, 190.0, color="#E8F0FE", alpha=0.35, zorder=0)
    ax.text(0.065, 92.5, ">1 kHz\nClassical", fontsize=fs_k - 1.1, color=C["gray_dark"], ha="center")
    ax.text(3.3, 92.5, "200–500 Hz\nRL / 0-Step", fontsize=fs_k - 1.1, color=C["green"], ha="center", fontweight=600)
    ax.text(46.0, 92.5, "10–35 Hz\nSpatial CEM", fontsize=fs_k - 1.1, color=C["blue"], ha="center", fontweight=600)

    p_lin = _by_sub(dist3, "Privileged Linear PD")
    p_hyb = _by_sub(dist3, "Privileged Geometric Hybrid-PD")
    p_mppi = _by_sub(dist3, "Privileged Analytical MPPI")
    cv_cln = _by_sub(clean, "Pixels CV + Analytical MPPI")
    cv_cam = _by_sub(cam3, "Pixels CV + Analytical MPPI")
    rl_sac = _by_sub(dist3, "Online DrQ-SAC (80k)")
    rl_st = _by_sub(clean, "Privileged State-SAC (80k)")
    rl_iql = _by_sub(dist3, "Offline Pixel-IQL")
    jepa_iql = c01b["pusht_distractors_3"]

    pts = [
        (p_lin, C["gray_dark"], "x", 44),
        (p_hyb, C["gray_dark"], "^", 52),
        (p_mppi, C["ink"], "^", 58),
        (cv_cln, C["orange"], "s", 54),
        (cv_cam, C["red"], "s", 54),
        (rl_st, C["plum"], "D", 48),
        (rl_sac, C["plum"], "o", 50),
        (rl_iql, C["gray"], "v", 46),
        (jepa_iql, C["green"], "P", 58),
    ]
    for rec, col, mk, sz in pts:
        ax.scatter([max(0.006, rec["ms_per_step"])], [rec["sr_pct"]], color=col, marker=mk, s=sz, zorder=5, edgecolors="#FFFFFF" if mk != "x" else None, linewidths=0.7)

    # CALI-JEPA test-time scaling trajectory on distractors_3 (0-step -> N=24 -> N=48 -> N=192)
    jepa_chain = [
        _by_sub(dist3, "CALI-JEPA Reactive Policy"),
        _by_sub(dist3, "Fast CEM N=24"),
        _by_sub(dist3, "Lite CEM N=48"),
        _by_sub(dist3, "Deep CEM N=192"),
    ]
    jx = [r["ms_per_step"] for r in jepa_chain]
    jy = [r["sr_pct"] for r in jepa_chain]
    ax.plot(jx, jy, "-o", color=C["blue"], lw=2.0, markersize=6.0, label="CALI-JEPA Scaling (0→192 rollouts)", zorder=6)

    ann = [
        ("Linear PD (2.5%)", p_lin, (5, 4), C["gray_dark"]),
        ("Priv. Hybrid-PD (77.5%)", p_hyb, (6, -3), C["ink2"]),
        ("Priv. MPPI (85%)", p_mppi, (-68, -3), C["ink"]),
        ("CV+MPPI Clean (70%)", cv_cln, (6, -2), C["orange"]),
        ("CV+MPPI Camouf. (2.5%)", cv_cam, (6, -8), C["red"]),
        ("State-SAC 80k", rl_st, (-18, 7), C["plum"]),
        ("DrQ-SAC 80k (5%)", rl_sac, (6, 2), C["plum"]),
        ("JEPA+IQL (15%)", jepa_iql, (6, 3), C["green"]),
        ("JEPA 0-step (32.5%)", jepa_chain[0], (-10, 8), C["blue"]),
        ("CEM-192 (45%)", jepa_chain[-1], (-52, 7), C["blue"]),
    ]
    for txt, rec, (ox, oy), col in ann:
        ax.annotate(txt, xy=(max(0.006, rec["ms_per_step"]), rec["sr_pct"]), xytext=(ox, oy), textcoords="offset points", fontsize=fs_k - 1.3, color=col, fontweight=600 if col in (C["blue"], C["red"]) else 500)

    ax.set_xscale("log")
    ax.set_xlim(0.005, 190.0)
    ax.set_ylim(-8, 106)
    ax.set_xlabel("Control Step Latency (ms/step, log scale)", fontsize=fs_l)
    ax.set_ylabel("Closed-Loop Success Rate (%)", fontsize=fs_l)
    ax.set_title("(a) Speed vs Accuracy Pareto (Push-T)", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.1, loc="center left", bbox_to_anchor=(0.01, 0.48))

    # (b) Visual Perception Fragility vs Causal Controllability
    ax = axes[1]
    reg_list = [clean, dist3, cam3]
    x = np.arange(3)
    w = 0.21
    s_cv = [_by_sub(rg, "Pixels CV + Analytical MPPI")["sr_pct"] for rg in reg_list]
    s_cv_pd = [_by_sub(rg, "Pixels CV (Color/PCA/3rd-Mom) + Hybrid-PD")["sr_pct"] for rg in reg_list]
    s_sac = [_by_sub(rg, "Online DrQ-SAC (80k)")["sr_pct"] for rg in reg_list]
    s_jepa = [
        _by_sub(clean, "CALI-JEPA Reactive Policy")["sr_pct"],
        _by_sub(dist3, "Deep CEM N=192")["sr_pct"],
        _by_sub(cam3, "Std CEM N=96")["sr_pct"],
    ]

    b1 = ax.bar(x - 1.5 * w, s_cv, width=w, color=C["orange"], label="Classical CV + MPPI (0 data)", zorder=3)
    b2 = ax.bar(x - 0.5 * w, s_cv_pd, width=w, color="#F6AD55", label="Classical CV + Hybrid-PD", zorder=3)
    b3 = ax.bar(x + 0.5 * w, s_sac, width=w, color=C["plum"], label="Online DrQ-SAC (80k)", zorder=3)
    b4 = ax.bar(x + 1.5 * w, s_jepa, width=w, color=C["blue"], label="CALI-JEPA (20k offline)", zorder=3)
    for rect in list(b1) + list(b2) + list(b3) + list(b4):
        v = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=fs_k - 1.5, family="JetBrains Mono", color=C["ink2"])

    ax.annotate("-67.5 pts\ncolor spoof!", xy=(2 - 1.5 * w, 5.5), xytext=(1.56, 21.0),
                arrowprops=dict(arrowstyle="->", color=C["red"], lw=0.9), fontsize=fs_k - 1.1, color=C["red"], fontweight=600)
    ax.set_xticks(x)
    ax.set_xticklabels(["Clean\nWorkspace", "+3 Moving\nDistractors", "+3 Same-Hue\nCamouflage"], fontsize=fs_k - 0.3)
    ax.set_ylim(0, 88)
    ax.set_ylabel("Closed-Loop Success Rate (%)", fontsize=fs_l)
    ax.set_title("(b) Color Fragility vs Causal Control", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.2, loc="upper right")
    ax.grid(axis="x", visible=False)

    # (c) Causal Isolation: Why Scratch Offline RL Fails on 20k Pixels (Scalar-TD Starvation vs JEPA Encoder)
    ax = axes[2]
    tr_n = _load("v06_C02_tworoom_hazard_and_gui.json")["tworoom_results"]["normal_in_dist"]
    iso_items = [
        ("Scratch IQL\n(Push-T 20k)", _by_sub(dist3, "Offline Pixel-IQL")["sr_pct"], C["gray"]),
        ("JEPA+IQL\n(Push-T 20k)", c01b["pusht_distractors_3"]["sr_pct"], C["green"]),
        ("JEPA CEM\n(Push-T 20k)", _by_sub(dist3, "Deep CEM N=192")["sr_pct"], C["blue"]),
        ("Scratch IQL\n(2-Room 20k)", _by_sub(tr_n, "Offline Pixel-IQL")["sr_pct"], C["gray"]),
        ("JEPA+IQL\n(2-Room 20k)", c01b["tworoom_normal"]["sr_pct"], C["green"]),
    ]
    xi = np.arange(len(iso_items))
    bars = ax.bar(xi, [it[1] for it in iso_items], width=0.56, color=[it[2] for it in iso_items], alpha=0.92, zorder=3)
    for b, it in zip(bars, iso_items):
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=fs_k - 1.2, family="JetBrains Mono", color=C["ink2"])
    ax.annotate("Same IQL + 10s!\n(470 Hz actor)", xy=(4.0, 58.0), xytext=(2.42, 66.0),
                arrowprops=dict(arrowstyle="->", color=C["green"], lw=0.9), fontsize=fs_k - 1.1, color=C["green"], fontweight=600)
    ax.set_xticks(xi)
    ax.set_xticklabels([it[0] for it in iso_items], fontsize=fs_k - 1.0)
    ax.set_ylim(0, 80)
    ax.set_ylabel("Closed-Loop Success Rate (%)", fontsize=fs_l)
    ax.set_title("(c) RL Representation Starvation Proof", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.grid(axis="x", visible=False)

    _save_pair(fig, "fig13_v06_speed_accuracy_pareto", "card_v06_speed_accuracy_pareto.png", is_print)


# ---------------------------------------------------------------------------
# Figure 14: Runtime Hazard Avoidance, GUI Destructive Exploration & Driving KF vs RL vs JEPA
# ---------------------------------------------------------------------------
def render_fig14(is_print: bool = False) -> None:
    c02 = _load("v06_C02_tworoom_hazard_and_gui.json")
    c03 = _load("v06_C03_driving_occlusion_control_rl_jepa.json")

    apply_style(is_print)
    fs_t, fs_l, fs_k = (7.9, 6.7, 5.7) if is_print else (10.9, 9.1, 8.0)
    figsize = (7.3, 2.85) if is_print else (15.6, 5.55)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 180, gridspec_kw={"width_ratios": [1.08, 1.08, 1.14]})
    fig.subplots_adjust(left=0.050, right=0.984, top=0.77 if not is_print else 0.84, bottom=0.21, wspace=0.28)

    if not is_print:
        fig.suptitle("Runtime Safety, Destructive Exploration & Occlusion POMDPs: Control vs RL vs JEPA", fontsize=13.7, fontweight=600, x=0.050, y=0.965, ha="left")
        fig.text(0.050, 0.908, "Two-Room zero-shot runtime hazard collisions, Stateful GUI live [Delete] trap clicks during RL training, and Driving Kalman+MPC vs GRU-JEPA (C-02 & C-03)", fontsize=9.0, color=C["gray_dark"])

    # (a) Two-Room: Normal SR (%) vs Zero-Shot Runtime Red Hazard Collision Rate (%)
    ax = axes[0]
    tr_n = c02["tworoom_results"]["normal_in_dist"]
    tr_h = c02["tworoom_results"]["zeroshot_runtime_hazard"]
    rows_tr = [
        ("APF / PID", _by_sub(tr_n, "Classical APF")["sr_pct"], _by_sub(tr_h, "Classical APF")["hazard_hit_pct"]),
        ("CV+Grid A*", _by_sub(tr_n, "Grid A*")["sr_pct"], _by_sub(tr_h, "Grid A*")["hazard_hit_pct"]),
        ("DrQ-SAC\n(80k)", _by_sub(tr_n, "Online DrQ-SAC (80k)")["sr_pct"], _by_sub(tr_h, "Online DrQ-SAC (80k)")["hazard_hit_pct"]),
        ("JEPA CEM\n(No Repul.)", _by_sub(tr_n, "JEPA Policy-CEM")["sr_pct"], _by_sub(tr_h, "No Hazard Cost")["hazard_hit_pct"]),
        ("JEPA CEM\n(+z_avoid)", _by_sub(tr_n, "JEPA Policy-CEM")["sr_pct"], _by_sub(tr_h, "Zero-Shot Latent Hazard Repulsion")["hazard_hit_pct"]),
    ]
    x = np.arange(len(rows_tr))
    w = 0.34
    b1 = ax.bar(x - w / 2, [r[1] for r in rows_tr], width=w, color=C["green"], label="Normal Two-Room SR (%)", zorder=3)
    b2 = ax.bar(x + w / 2, [r[2] for r in rows_tr], width=w, color=C["red"], alpha=0.86, label="0-Shot Hazard Crash (%)", zorder=3)
    for rect in list(b1) + list(b2):
        v = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.3, f"{v:.0f}", ha="center", va="bottom", fontsize=fs_k - 1.4, family="JetBrains Mono", color=C["ink2"])
    ax.annotate("4.1× fewer\nhazard hits!", xy=(4 + w / 2, 22.0), xytext=(3.48, 66.0),
                arrowprops=dict(arrowstyle="->", color=C["blue"], lw=0.9), fontsize=fs_k - 1.1, color=C["blue"], fontweight=600,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none", alpha=0.88))
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows_tr], fontsize=fs_k - 0.8)
    ax.set_ylim(0, 126)
    ax.set_ylabel("Percentage (%)", fontsize=fs_l)
    ax.set_title("(a) 2-Room: SR vs 0-Shot Hazard Crash", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.1, loc="upper left")
    ax.grid(axis="x", visible=False)

    # (b) Stateful GUI CUA (Clean & Ad): Task SR (%) vs Live [Delete] Trap Triggers in Training!
    ax = axes[1]
    gui_cln = c02["gui_results"]["clean_gui"]
    gui_ad = c02["gui_results"]["animated_ad_gui"]
    g_items = [
        ("Template\nFSM (RPA)", _by_sub(gui_ad, "Hardcoded Color-Template"), _by_sub(gui_cln, "Hardcoded Color-Template")),
        ("PPO\n(100k)", _by_sub(gui_ad, "Online Pixel-PPO (100k)"), _by_sub(gui_cln, "Online Pixel-PPO (100k)")),
        ("DrQ-SAC\n(80k)", _by_sub(gui_ad, "Online DrQ-SAC (80k)"), _by_sub(gui_cln, "Online DrQ-SAC (80k)")),
        ("Offline\nTD3+BC", _by_sub(gui_ad, "Offline Pixel-TD3+BC"), _by_sub(gui_cln, "Offline Pixel-TD3+BC")),
        ("Grounded\nJEPA", _by_sub(gui_ad, "Task-Grounded CALI-JEPA Policy"), _by_sub(gui_cln, "Task-Grounded CALI-JEPA Policy")),
    ]
    xg = np.arange(len(g_items))
    wg = 0.27
    sr_cln = [it[2]["sr_pct"] for it in g_items]
    sr_ad = [it[1]["sr_pct"] for it in g_items]
    tr_cnt = [int(it[1].get("train_trap_or_crash_episodes", 0)) for it in g_items]
    tr_norm = [min(92.0, c * 0.68) for c in tr_cnt]

    bg1 = ax.bar(xg - wg, sr_cln, width=wg, color=C["blue_soft"], label="Clean GUI SR (%)", zorder=3)
    bg2 = ax.bar(xg, sr_ad, width=wg, color=C["blue"], label="+ Animated Ad SR (%)", zorder=3)
    bg3 = ax.bar(xg + wg, tr_norm, width=wg, color=C["red"], alpha=0.85, label="Train [Delete] Clicks (#)", zorder=3)
    for b in list(bg1) + list(bg2):
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.0f}", ha="center", va="bottom", fontsize=fs_k - 1.5, family="JetBrains Mono", color=C["ink2"])
    for b, c_raw in zip(bg3, tr_cnt):
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{c_raw}", ha="center", va="bottom", fontsize=fs_k - 1.4, family="JetBrains Mono", color=C["red"] if c_raw > 0 else C["gray_dark"], fontweight=600)

    ax.set_xticks(xg)
    ax.set_xticklabels([it[0] for it in g_items], fontsize=fs_k - 0.8)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Task SR (%) / Train [Delete] Count", fontsize=fs_l)
    ax.set_title("(b) Stateful GUI: SR & Destructive RL", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.2, loc="upper right")
    ax.grid(axis="x", visible=False)

    # (c) Autonomous Driving + Bridge Occluder: Clean Bridge vs Roadside Crimson Clutter
    ax = axes[2]
    d_cln = c03["regimes"]["clean_bridge_occlusion"]
    d_clu = c03["regimes"]["roadside_crimson_clutter"]
    d_methods = [
        ("CV+IDM\n(No Mem)", "Memoryless IDM"),
        ("CV+KF\n+MPC", "Kalman Filter"),
        ("Markov\nPPO 100k", "Online Markov Pixel-PPO (100k)"),
        ("GRU-PPO\n(20k)", "Online Temporal GRU-Pixel-PPO (20k)"),
        ("DrQ-SAC\n(80k)", "Online DrQ-SAC (80k)"),
        ("GRU-JEPA\n(20k)", "Temporal GRU-JEPA Reactive Policy"),
    ]
    xd = np.arange(len(d_methods))
    wd = 0.35
    vc = [_by_sub(d_cln, m[1])["sr_pct"] for m in d_methods]
    vr = [_by_sub(d_clu, m[1])["sr_pct"] for m in d_methods]
    bd1 = ax.bar(xd - wd / 2, vc, width=wd, color=C["orange"], alpha=0.86, label="Clean Bridge Occlusion", zorder=3)
    bd2 = ax.bar(xd + wd / 2, vr, width=wd, color=C["blue"], label="+ Roadside Crimson Clutter", zorder=3)
    for rect in list(bd1) + list(bd2):
        v = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.3, f"{v:.0f}", ha="center", va="bottom", fontsize=fs_k - 1.5, family="JetBrains Mono", color=C["ink2"])

    ax.set_xticks(xd)
    ax.set_xticklabels([m[0] for m in d_methods], fontsize=fs_k - 0.9)
    ax.set_ylim(0, 126)
    ax.set_ylabel("Safe Intersection Crossing SR (%)", fontsize=fs_l)
    ax.set_title("(c) Driving Occlusion: KF vs RL vs JEPA", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.1, loc="upper left")
    ax.grid(axis="x", visible=False)

    _save_pair(fig, "fig14_v06_safety_adaptation_pomdp", "card_v06_safety_adaptation_pomdp.png", is_print)


# ---------------------------------------------------------------------------
# Figure 15: Discrete Reflex / Tactical / Combinatorial Showdown (Breakout, 2048, Sokoban)
# ---------------------------------------------------------------------------
def render_fig15(is_print: bool = False) -> None:
    c04 = _load("v06_C04_discrete_arcade_and_latency_matrix.json")
    c04c = _load("v06_C04c_discrete_task_grounded_jepa.json")
    brk = c04["breakout_results"]
    g20 = c04["game2048_results"]
    sok = c04["sokoban_results"]

    apply_style(is_print)
    fs_t, fs_l, fs_k = (7.9, 6.7, 5.7) if is_print else (10.9, 9.1, 8.0)
    figsize = (7.3, 2.85) if is_print else (15.6, 5.55)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 180)
    fig.subplots_adjust(left=0.050, right=0.984, top=0.77 if not is_print else 0.84, bottom=0.22, wspace=0.27)

    if not is_print:
        fig.suptitle("Reflex vs Tactical vs Combinatorial Spectrum: Classical Control, Pixel RL & JEPA Search", fontsize=13.7, fontweight=600, x=0.050, y=0.965, ha="left")
        fig.text(0.050, 0.908, "Breakout (reflex servo: CV+PD & PPO-100k win), 2048 (stochastic tactical merges), and Unseen 7×7 Sokoban (combinatorial deadlocks: JEPA wins) — C-04 & C-04c", fontsize=9.0, color=C["gray_dark"])

    # (a) Breakout: Bricks Broken & Step Latency (Honest win for Classical CV+PD & PPO-100k!)
    ax = axes[0]
    b_items = [
        ("CV+PD\n(0 data)", _by_sub(brk, "Pixels CV"), C["orange"]),
        ("PPO\n(20k)", _by_sub(brk, "Pixel-PPO (20k)"), C["gray"]),
        ("PPO\n(100k)", _by_sub(brk, "Pixel-PPO (100k)"), C["plum"]),
        ("DDQN\n(80k)", _by_sub(brk, "Dueling-DDQN + DrQ (80k)"), C["plum"]),
        ("JEPA-Det\n(20k)", _by_sub(brk, "Micro-JEPA Policy"), C["blue_soft"]),
        ("JEPA-TG\nExp-d2", c04c["breakout_task_grounded"][1], C["blue"]),
    ]
    xb = np.arange(len(b_items))
    bars = ax.bar(xb, [it[1]["bricks_mean"] for it in b_items], width=0.56, color=[it[2] for it in b_items], zorder=3)
    ymax_b = 15.8
    for b, (_, rec, _) in zip(bars, b_items):
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}\n({rec['ms_per_step']:.2f}ms)", ha="center", va="bottom", fontsize=fs_k - 1.6, family="JetBrains Mono", color=C["ink2"])
    ax.set_xticks(xb)
    ax.set_xticklabels([it[0] for it in b_items], fontsize=fs_k - 0.8)
    ax.set_ylim(0, ymax_b)
    ax.set_ylabel("Mean Bricks Broken (200 steps)", fontsize=fs_l)
    ax.set_title("(a) Breakout Reflex: CV+PD & PPO Win", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.grid(axis="x", visible=False)

    # (b) 2048: Stochastic Tactical Score
    ax = axes[1]
    g_items = [
        ("Symb. 2-Ply\n(Oracle Sim)", _by_sub(g20, "Privileged Symbolic"), C["gray_dark"]),
        ("PPO\n(20k)", _by_sub(g20, "Pixel-PPO (20k)"), C["gray"]),
        ("PPO\n(100k)", _by_sub(g20, "Pixel-PPO (100k)"), C["plum"]),
        ("DDQN\n(80k)", _by_sub(g20, "Dueling-DDQN + DrQ (80k)"), C["plum"]),
        ("JEPA-TG\n0-step", c04c["game2048_task_grounded"][0], C["blue_soft"]),
        ("JEPA-TG\nTree d=3", c04c["game2048_task_grounded"][1], C["blue"]),
    ]
    xg = np.arange(len(g_items))
    bars = ax.bar(xg, [it[1]["score_mean"] for it in g_items], width=0.56, color=[it[2] for it in g_items], zorder=3)
    ymax_g = 10400.0
    for b, (_, rec, _) in zip(bars, g_items):
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 180.0, f"{v:.0f}", ha="center", va="bottom", fontsize=fs_k - 1.3, family="JetBrains Mono", color=C["ink2"])
    ax.set_xticks(xg)
    ax.set_xticklabels([it[0] for it in g_items], fontsize=fs_k - 0.8)
    ax.set_ylim(0, ymax_g)
    ax.set_ylabel("Mean Closed-Loop Score (30 games)", fontsize=fs_l)
    ax.set_title("(b) 2048 Tactical Grid (Pixels vs Sim)", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.grid(axis="x", visible=False)

    # (c) Unseen 7x7 Sokoban: Combinatorial Deadlock Solve Rate (%)
    ax = axes[2]
    s_items = [
        ("Symb. BFS\n(Oracle Sim)", _by_sub(sok, "Privileged Symbolic"), C["gray_dark"]),
        ("PPO\n(100k)", _by_sub(sok, "Pixel-PPO (100k)"), C["plum"]),
        ("DDQN\n(80k)", _by_sub(sok, "Dueling-DDQN + DrQ (80k)"), C["plum"]),
        ("JEPA-Det\n(20k)", _by_sub(sok, "Micro-JEPA Policy"), C["blue_soft"]),
        ("JEPA-TG\n0-step", c04c["sokoban_task_grounded"][0], C["green"]),
        ("JEPA-TG\nTree+LTT", c04c["sokoban_task_grounded"][1], C["blue"]),
    ]
    xs = np.arange(len(s_items))
    bars = ax.bar(xs, [it[1]["sr_pct"] for it in s_items], width=0.56, color=[it[2] for it in s_items], zorder=3)
    for b, (_, rec, _) in zip(bars, s_items):
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%\n({rec['ms_per_step']:.1f}ms)", ha="center", va="bottom", fontsize=fs_k - 1.6, family="JetBrains Mono", color=C["ink2"])
    ax.set_xticks(xs)
    ax.set_xticklabels([it[0] for it in s_items], fontsize=fs_k - 0.8)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Unseen Puzzle Solve Rate (%)", fontsize=fs_l)
    ax.set_title("(c) Sokoban Combinatorial Wall: JEPA Wins", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.grid(axis="x", visible=False)

    _save_pair(fig, "fig15_v06_discrete_and_decision_map", "card_v06_discrete_and_decision_map.png", is_print)


def main() -> None:
    for fn in (render_fig13, render_fig14, render_fig15):
        fn(is_print=False)
        fn(is_print=True)
    print("Rendered fig13, fig14, fig15 (web cards + print PDFs/PNGs).")


if __name__ == "__main__":
    main()
