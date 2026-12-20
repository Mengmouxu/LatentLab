"""Render 3 Ultra-Clean 'One Figure = One Question' Charts for Latent Journey.

Replaces dense 3-panel academic collages in main docs with breathable, plain-language,
high-star-repo-style single-view visuals:
  1. `assets/fig_1_when_to_use_jepa.png`       : When to use JEPA vs. Classical Control, RL & VLMs
  2. `assets/fig_2_why_naive_jepa_fails.png`   : Why naive open-source JEPAs get 0% & how trust-anchoring fixes them
  3. `assets/fig_3_is_world_model_thinking.png`: 3-Seed Placebo sanity check + the remaining 9% multi-body bottleneck
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.render_latent_space_figures import C, apply_style


def render_fig1_when_to_use_jepa() -> None:
    apply_style(is_print=False)
    fig, ax = plt.subplots(1, 1, figsize=(11.2, 5.2), dpi=190)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.78, bottom=0.17)

    fig.suptitle("1. When Should You Use JEPA? (Locked Data Budget, Same Seeds)", fontsize=14.5, fontweight=700, x=0.075, y=0.955, ha="left")
    fig.text(
        0.075,
        0.892,
        "Classical control wins clean high-speed reflex; JEPA wins under camouflaged clutter, deadlocks & few-shot rule search (0 training crashes)",
        fontsize=9.6,
        color=C["gray_dark"],
    )

    tasks = [
        "Clean Push-T\n(Clean Reflex: Don't Overkill)",
        "Camouflaged Push-T\n(Same-Color Moving Clutter)",
        "Unseen 2-Box Sokoban\n(Irreversible Deadlocks)",
        "3-Pair Few-Shot ARC\n(12-Op Rule Search, 0 Target)",
    ]
    classical = [70.0, 2.5, 0.0, 18.7]   # CV+MPPI 70%, Camouf CV 2.5%, Heuristic 0%, Pixel-L1 18.7%
    rl_or_vlm = [7.5, 2.5, 0.0, 0.0]     # SAC-80k 7.5%, PPO-100k 2.5% (SAC 0%), PPO/DDQN 0%, Qwen3.5-2B 0%
    jepa = [57.8, 67.8, 78.0, 94.7]      # Locked 18k-20k offline transitions

    x = np.arange(len(tasks))
    w = 0.24
    b1 = ax.bar(x - w, classical, width=w, color=C["orange"], label="Classical CV / Pixel Heuristic (0 Data, <4 ms)", zorder=3)
    b2 = ax.bar(x, rl_or_vlm, width=w, color=C["plum"], label="Model-Free Pixel RL (80k-100k) / 2B VLM", zorder=3)
    b3 = ax.bar(x + w, jepa, width=w, color=C["blue"], label="Action-Grounded JEPA (18k-20k Offline, 0 Crashes)", zorder=3)

    for bars, col in [(b1, C["orange"]), (b2, C["plum"]), (b3, C["blue"])]:
        for b in bars:
            v = b.get_height()
            lbl = f"{v:.0f}%" if (v >= 10 or v == 0) else f"{v:.1f}%"
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 1.8,
                lbl,
                ha="center",
                va="bottom",
                fontsize=8.6,
                family="JetBrains Mono",
                color=C["gray_dark"] if v == 0 else (col if col == C["blue"] else C["ink2"]),
                fontweight=700 if col == C["blue"] else 500,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontsize=9.3)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Closed-Loop Solve / Success Rate (%)", fontsize=10.0)
    ax.legend(fontsize=8.9, loc="upper left", frameon=True)
    ax.grid(axis="x", visible=False)

    out = Path("assets/fig_1_when_to_use_jepa.png")
    fig.savefig(out)
    plt.close(fig)


def render_fig2_why_naive_jepa_fails() -> None:
    apply_style(is_print=False)
    fig, ax = plt.subplots(1, 1, figsize=(11.2, 5.1), dpi=190)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.78, bottom=0.17)

    fig.suptitle("2. Why Open-Source JEPAs Score 0%: Naive Goal-Distance vs. Trust-Anchored Planning", fontsize=14.3, fontweight=700, x=0.075, y=0.955, ha="left")
    fig.text(
        0.075,
        0.892,
        "On the exact same world-model checkpoints, ~75% of control failures vanish once policy trust-regions, subgoals, or safety shields are added",
        fontsize=9.5,
        color=C["gray_dark"],
    )

    cases = [
        "2-Stage Door Latch\n(Slide Bolt Before Pulling Door)",
        "4D Popup + Scroll GUI\n(Same Frozen DINOv2 Backbone)",
        "Occluded Cross-Traffic\n(Bridge Blindspot Yielding)",
        "3-Step Imagined RL\n(Same Breakout World Model)",
    ]
    naive = [0.0, 0.0, 16.0, 26.1]      # LeWM/EB-JEPA 0%, DINO Pure L2 0%, Spatial CEM 16%, Unanchored Dyna 4.11/15.73=26.1%
    anchored = [100.0, 95.0, 100.0, 100.0]

    x = np.arange(len(cases))
    w = 0.32
    bn = ax.bar(x - w / 2, naive, width=w, color=C["gray"], label="Naive Usage (Pure Euclidean ||z - z_goal|| / Unanchored Rollout)", zorder=3)
    ba = ax.bar(x + w / 2, anchored, width=w, color=C["green"], label="Anchored Usage (+ Policy Trust Region / Subgoal / 0.13ms Safety Shield)", zorder=3)

    for b in bn:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.8, family="JetBrains Mono", color=C["gray_dark"])
    for b in ba:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.8, family="JetBrains Mono", color=C["green"], fontweight=700)

    ax.set_xticks(x)
    ax.set_xticklabels(cases, fontsize=9.3)
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Normalized Solve / Survival Rate (%)", fontsize=10.0)
    ax.legend(fontsize=8.8, loc="upper left", frameon=True)
    ax.grid(axis="x", visible=False)

    out = Path("assets/fig_2_why_naive_jepa_fails.png")
    fig.savefig(out)
    plt.close(fig)


def render_fig3_is_world_model_thinking() -> None:
    apply_style(is_print=False)
    fig, ax = plt.subplots(1, 1, figsize=(11.2, 4.9), dpi=190)
    fig.subplots_adjust(left=0.31, right=0.965, top=0.77, bottom=0.14)

    fig.suptitle("3. Is the World Model Really Thinking? (3-Seed Placebo Test & Remaining Hard Gap)", fontsize=14.0, fontweight=700, x=0.04, y=0.955, ha="left")
    fig.text(
        0.04,
        0.890,
        "Mean ± SD across 3 independent training seeds: replacing dynamics with a placebo kills planning, while multi-body piles remain our #1 open TODO",
        fontsize=9.4,
        color=C["gray_dark"],
    )

    labels = [
        "OPEN TODO #1: 8-Particle Full Sweep\n(Single-puck bin rate is 44%, full clear is 9%)",
        "Placebo World Model (Frozen z' = z)\n(0-prior planning without real dynamics)",
        "Pure Reactive Imitation (0-Step BC)\n(Trained on 25% noisy demos + 75% play)",
        "Real 5-Step JEPA Trajectory Planning\n(Same weights as above — +29 pts over BC!)",
        "Runtime Unseen Obstacle Avoidance\n(5-step foresight: 100% safe vs 48% placebo)",
    ]
    means = [8.9, 0.0, 63.3, 92.2, 100.0]
    stds = [1.6, 0.0, 14.4, 5.7, 0.0]
    colors = [C["red"], C["gray"], C["orange"], C["blue"], C["green"]]

    y = np.arange(len(labels))
    bars = ax.barh(y, means, height=0.54, xerr=stds, capsize=3.5, color=colors, zorder=3, error_kw={"lw": 1.0, "ecolor": C["ink2"]})

    for b, mv, sd, col in zip(bars, means, stds, colors):
        txt = f"{mv:.1f}% ± {sd:.1f}%" if sd > 0 else f"{mv:.0f}%"
        if mv < 10 and mv > 0:
            txt += "  ← Next Architecture Target (ROADMAP Todo #1)"
        ax.text(
            mv + sd + 1.8,
            b.get_y() + b.get_height() / 2,
            txt,
            va="center",
            ha="left",
            fontsize=8.8,
            family="JetBrains Mono",
            color=col if col in (C["red"], C["blue"], C["green"]) else C["ink2"],
            fontweight=700 if col in (C["red"], C["blue"], C["green"]) else 500,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.1)
    ax.set_xlim(0, 118)
    ax.set_xlabel("3-Seed Closed-Loop Success / Safe Avoidance Rate (%)", fontsize=10.0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)

    out = Path("assets/fig_3_is_world_model_thinking.png")
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    render_fig1_when_to_use_jepa()
    render_fig2_why_naive_jepa_fails()
    render_fig3_is_world_model_thinking()
    print("Rendered fig_1, fig_2, fig_3 clean single-question charts")


if __name__ == "__main__":
    main()
