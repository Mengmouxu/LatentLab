"""Render the Unified Flagship Hero Scorecard (`fig0_why_and_what_jepa.pdf` & `card_hero_why_and_what_jepa.png`)
for Latent Journey: Why JEPA? & What JEPA? (100% post-S00/v0.8 verified numbers, zero legacy branding).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.render_latent_space_figures import C, apply_style


def render_hero(is_print: bool = False) -> None:
    apply_style(is_print)
    fs_t, fs_l, fs_k = (8.2, 6.9, 5.8) if is_print else (11.2, 9.3, 8.1)
    figsize = (7.4, 3.05) if is_print else (15.4, 5.65)
    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=300 if is_print else 185, gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.subplots_adjust(left=0.055, right=0.982, top=0.77 if not is_print else 0.85, bottom=0.22, wspace=0.24)

    if not is_print:
        fig.suptitle("Latent Journey: Why JEPA & What JEPA — Fixed-Budget 7-Paradigm Synthesis", fontsize=14.0, fontweight=600, x=0.055, y=0.962, ha="left")
        fig.text(
            0.055,
            0.904,
            "Locked 18k–20k offline transition budgets, matched seeds & full latency accounting across 14 closed-loop diagnostic tasks (4× H200)",
            fontsize=9.1,
            color=C["gray_dark"],
        )

    # Panel (a): WHY JEPA? — Where Classical/RL Win vs. JEPA's 3 Irreplaceable Moats
    ax = axes[0]
    tasks_a = [
        "Clean Push-T\n(Clean Reflex)",
        "Push-T Camouf.\n(Same-Hue Clutter)",
        "2-Box Sokoban\n(Deadlock Search)",
        "3-Pair ARC\n(0-Target Induction)",
        "Two-Room 20k\n(Offline IQL Base)",
    ]
    classical_or_vlm = [70.0, 2.5, 0.0, 18.7, np.nan]  # Clean CV+MPPI, Camouf CV, Heuristic/VLM, Pixel-L1, N/A
    model_free_rl = [7.5, 2.5, 0.0, 0.0, 0.0]          # DrQ-SAC-80k, PPO-100k (SAC-80k=0%), PPO/DDQN, Qwen3.5-2B, Scratch IQL-20k
    jepa_suite = [45.0, 52.5, 78.0, 94.7, 57.5]        # Policy-CEM, HA-CALI, Tree+LTT, 3-Pair Beam (27.5ms), Frozen JEPA+IQL (470Hz)

    xa = np.arange(len(tasks_a))
    w = 0.25
    b1 = ax.bar(xa - w, np.nan_to_num(classical_or_vlm, nan=0.0), width=w, color=C["orange"], label="Classical CV / Pixel-L1 (0 Data)", zorder=3)
    b2 = ax.bar(xa, model_free_rl, width=w, color=C["plum"], label="Model-Free RL (20k–80k) / 2B VLM", zorder=3)
    b3 = ax.bar(xa + w, jepa_suite, width=w, color=C["blue"], label="JEPA / JEPA+IQL (18k–20k Offline, 0 Crashes)", zorder=3)

    for bars, raw_vals, col in [(b1, classical_or_vlm, C["orange"]), (b2, model_free_rl, C["plum"]), (b3, jepa_suite, C["blue"])]:
        for b, rv in zip(bars, raw_vals):
            if np.isnan(rv):
                continue
            v = b.get_height()
            lbl = f"{v:.0f}%" if (v >= 10 or v == 0) else f"{v:.1f}%"
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 1.6,
                lbl,
                ha="center",
                va="bottom",
                fontsize=fs_k - 1.4,
                family="JetBrains Mono",
                color=C["gray_dark"] if v == 0 else (col if col == C["blue"] else C["ink2"]),
                fontweight=600 if col == C["blue"] else 500,
            )

    ax.set_xticks(xa)
    ax.set_xticklabels(tasks_a, fontsize=fs_k - 0.5)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Closed-Loop Solve / Success Rate (%)", fontsize=fs_l)
    ax.set_title("(a) Why JEPA? Clean Reflex vs. Clutter, Search & RL Starvation", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 0.9, loc="upper left")
    ax.grid(axis="x", visible=False)

    # Panel (b): WHAT JEPA? — The 75% Usage Error (Unanchored) vs. 25% Architecture Bottleneck
    ax = axes[1]
    cases_b = [
        "ArticulatedLatch\n(LeWM -> H-JEPA)",
        "4D Modal GUI\n(DINO L2 -> Pol-CEM)",
        "Breakout Dyna H=3\n(Raw -> BC-Trust)",
        "Occluded Driving\n(Spatial -> Jev-Belief)",
        "Granular +4 Debris\n(DINO -> HA-CALI*)",
    ]
    naive_jepa = [0.0, 0.0, 26.2, 16.0, 17.2]     # LeWM 0%, DINO Pure L2 0%, Unanchored 4.11/15.73=26.1%, Spatial GRU-CEM 16%, DINO bin cov 17.2%
    grounded_jepa = [100.0, 95.0, 100.0, 100.0, 39.4]  # H-JEPA 100%, DINO Pol-CEM 95%, Anchored 15.73 (100% norm), Open-Jev Belief 100%, HA-CALI bin cov 39.4%

    xb = np.arange(len(cases_b))
    wb = 0.33
    b_n = ax.bar(xb - wb / 2, naive_jepa, width=wb, color=C["gray"], label="Naive Open-JEPA Usage (Pure L2 / Unanchored / Spatial CEM)", zorder=3)
    b_g = ax.bar(xb + wb / 2, grounded_jepa, width=wb, color=C["green"], label="Trust-Anchored / Grounded JEPA (+Policy / +HA-CALI / +Open-Jev)", zorder=3)

    for b in b_n:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=fs_k - 1.2, family="JetBrains Mono", color=C["gray_dark"])
    for idx_b, b in enumerate(b_g):
        v = b.get_height()
        lbl = f"{v:.1f}%\n(Bin Cov*)" if idx_b == 4 else f"{v:.0f}%"
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, lbl, ha="center", va="bottom", fontsize=fs_k - 1.2, family="JetBrains Mono", color=C["green"], fontweight=600)

    ax.annotate(
        "25% Hard Arch Gap:\n7.5% Full SR -> NEXT-01",
        xy=(4 + wb / 2, 54.0),
        xytext=(3.48, 76.0),
        arrowprops={"arrowstyle": "->", "color": C["red"], "lw": 1.1},
        fontsize=fs_k - 1.2,
        color=C["red"],
        fontweight=600,
    )

    ax.set_xticks(xb)
    ax.set_xticklabels(cases_b, fontsize=fs_k - 0.6)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Normalized Task Score / Rate (%)", fontsize=fs_l)
    ax.set_title("(b) What JEPA? 75% Usage Fix (Trust-Anchor) vs. 25% Arch Gap", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.0, loc="upper left")
    ax.grid(axis="x", visible=False)

    if is_print:
        out = Path("assets/figures/fig0_why_and_what_jepa.pdf")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out)
    else:
        out = Path("assets/card_hero_why_and_what_jepa.png")
        fig.savefig(out)
    plt.close(fig)


def main() -> None:
    render_hero(is_print=False)
    render_hero(is_print=True)
    print("Rendered card_hero_why_and_what_jepa.png & fig0_why_and_what_jepa.pdf")


if __name__ == "__main__":
    main()
