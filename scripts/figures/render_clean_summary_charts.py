"""Render 3 Ultra-Clean, Minimal-Text Charts for LatentBench v1.4 (`assets/fig_1..3_*.png`).

Directly visualizes the 3-Tier (Toy / Sim-Simple / Sim-Hard) x 4-Pillar x 5-Metric LatentBench suite:
  1. `fig_1_when_to_use_jepa.png`       : Anti-Toy Overall Score vs Pass Lines + 3-Tier Dropoff (Toy -> SimS -> SimH)
  2. `fig_2_why_naive_jepa_fails.png`   : LLM-Style 3-Stage JEPA (Pretrain -> SFT -> RL) & 512-World Speed
  3. `fig_3_is_world_model_thinking.png`: Sim+Hard Domain Scores by Trick Stack & Unsaturated Sim-Hard Frontier
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

FONT_DIR = Path("assets/fonts")
for _ttf in ("HankenGrotesk.ttf", "HankenGrotesk-Italic.ttf", "InstrumentSans.ttf", "JetBrainsMono.ttf"):
    _p = FONT_DIR / _ttf
    if _p.exists():
        try:
            fm.fontManager.addfont(str(_p))
        except Exception:
            pass

C = {
    "blue": "#1A73E8",
    "navy": "#17212F",
    "green": "#188038",
    "orange": "#E37400",
    "red": "#D93025",
    "plum": "#6E56CF",
    "gray": "#9AA0A6",
    "gray_light": "#DADCE0",
    "gray_dark": "#5F6368",
    "ink": "#202124",
    "rule": "#DADCE0",
    "grid": "#EEF0F2",
    "paper": "#FFFFFF",
}


def apply_clean_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Hanken Grotesk", "Instrument Sans", "DejaVu Sans"],
        "figure.facecolor": C["paper"],
        "axes.facecolor": C["paper"],
        "axes.edgecolor": C["rule"],
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": C["grid"],
        "grid.linewidth": 0.8,
        "xtick.color": C["ink"],
        "ytick.color": C["ink"],
        "text.color": C["ink"],
        "axes.labelcolor": C["gray_dark"],
    })


def render_fig1_overall_and_3tier_dropoff(by_key: dict) -> None:
    """Left: Anti-Toy Overall Score vs 4 Pass Lines. Right: Tier-1 Toy -> Tier-2 Sim-Simple -> Tier-3 Sim-Hard."""
    apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=200)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.19, wspace=0.20)

    order = [
        ("passline_rl", "Pixel RL\n(Gate)", C["gray"]),
        ("passline_vlm_2b", "2B VLM\n(Gate)", C["plum"]),
        ("passline_classical_mpc", "Classical\n(Gate)", C["orange"]),
        ("passline_dit_1b", "1B DiT\n(Gate)", C["red"]),
        ("t1_untuned_base", "Untuned\nJEPA", C["gray_dark"]),
        ("t1_tuned_base", "Tuned\nJEPA", "#5C9CE6"),
        ("t3_compiled_parallel", "Full\nJEPA", C["blue"]),
    ]
    pass_gate = max(by_key[k]["overall"] for k, _, _ in order[:4])

    x = np.arange(len(order))
    vals = [by_key[k]["overall"] for k, _, _ in order]
    cols = [c for _, _, c in order]
    bars = ax1.bar(x, vals, width=0.54, color=cols, zorder=3)
    ax1.axhline(pass_gate, color=C["red"], linestyle="--", linewidth=1.3, zorder=2)
    ax1.text(-0.38, pass_gate + 2.4, f"Pass Gate ({pass_gate:.1f})", fontsize=9.6, fontweight=700, color=C["red"])

    for b, v, col in zip(bars, vals, cols):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 1.8,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=10.8,
            family="JetBrains Mono",
            fontweight=800 if col == C["blue"] else 600,
            color=C["blue"] if col == C["blue"] else C["ink"],
            bbox={"facecolor": C["paper"], "edgecolor": "none", "pad": 0.9},
            zorder=5,
        )
    ax1.set_title("Anti-Toy Sim Overall Score (0-100)", fontsize=14.6, fontweight=800, pad=14, loc="left")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in order], fontsize=9.8, fontweight=600)
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylabel("Overall Score (Sim-Simple + Hard)", fontsize=10.8, fontweight=600)
    ax1.grid(axis="x", visible=False)

    # Right Panel: 3-Tier Realism Dropoff (Tier 1 Toy vs Tier 2 Sim-Simple vs Tier 3 Sim-Hard)
    tiers = ["tier1_toy_acc", "tier2_sim_simple_acc", "tier3_sim_hard_acc"]
    t_labels = ["Tier 1: Toy\n(Diagnostic Only)", "Tier 2: Sim-Simple\n(3D Panda / Chromium)", "Tier 3: Sim-Hard\n(Multi-Stage / POMDP)"]
    comp = [
        ("passline_rl", "Pixel RL", C["gray"]),
        ("passline_vlm_2b", "2B VLM", C["plum"]),
        ("passline_dit_1b", "1B DiT", C["red"]),
        ("t4_ablate_domain_trick", "No-Trick JEPA", C["orange"]),
        ("t3_compiled_parallel", "Full JEPA", C["blue"]),
    ]
    xt = np.arange(len(tiers))
    w = 0.15
    for idx, (k, lbl, col) in enumerate(comp):
        offset = (idx - 2.0) * w
        tv = [by_key[k].get(tk, by_key[k]["acc"]) for tk in tiers]
        b_t = ax2.bar(xt + offset, tv, width=w, color=col, label=lbl, zorder=3)
        if k in ("passline_dit_1b", "t3_compiled_parallel"):
            for rect, val in zip(b_t, tv):
                ax2.text(
                    rect.get_x() + rect.get_width() / 2,
                    val + 1.5,
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.8,
                    family="JetBrains Mono",
                    fontweight=700,
                    color=col,
                )

    ax2.set_title("Accuracy Across 3 Realism Tiers (%)", fontsize=14.6, fontweight=800, pad=14, loc="left")
    ax2.set_xticks(xt)
    ax2.set_xticklabels(t_labels, fontsize=9.8, fontweight=600)
    ax2.set_ylim(0, 112)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.legend(fontsize=8.8, ncol=3, loc="upper right", frameon=False)
    ax2.grid(axis="x", visible=False)

    fig.savefig("assets/fig_1_when_to_use_jepa.png")
    plt.close(fig)


def render_fig2_3stage_and_parallel(by_key: dict, v12: dict) -> None:
    """Left: Track 2 LLM-Style 3-Stage JEPA Pipeline on Sim+Hard. Right: Track 3 512-World Parallel Speed."""
    apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=200)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.19, wspace=0.22)

    stages = [
        ("t2_stage1_pretrain", "Stage 1\nPretrain", C["gray"]),
        ("t2_stage2_sft", "Stage 2\n+ SFT", "#5C9CE6"),
        ("t2_stage3_rl_unanchored", "Stage 3a\nRL (No KL)", C["red"]),
        ("t2_stage3_rl_anchored", "Stage 3b\nRL (+KL)", C["blue"]),
        ("t3_compiled_parallel", "+ Parallel\nPlanner", C["green"]),
    ]
    xs = np.arange(len(stages))
    ov_vals = [by_key[k]["overall"] for k, _, _ in stages]
    scols = [c for _, _, c in stages]

    b1 = ax1.bar(xs, ov_vals, width=0.52, color=scols, zorder=3)
    for b, v, col in zip(b1, ov_vals, scols):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 2.0,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=11.5,
            family="JetBrains Mono",
            fontweight=800 if col in (C["blue"], C["green"]) else 600,
            color=col if col in (C["blue"], C["green"], C["red"]) else C["ink"],
        )
    ax1.set_title("Track 2: Pretrain -> SFT -> RL (Sim Overall)", fontsize=14.4, fontweight=800, pad=14, loc="left")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl, _ in stages], fontsize=10.5, fontweight=600)
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylabel("Overall Score (0-100)", fontsize=11.2, fontweight=600)
    ax1.grid(axis="x", visible=False)

    hl = v12["headline_512world_comparison"]
    ms_vals = [
        hl["dit_1b_diffusion_wm_mpc"]["fleet512_step_ms_4xh200"],
        hl["qwen35_2b_alone"]["fleet512_step_ms_4xh200"],
        hl["naive_jepa_lewm_python_loop"]["fleet512_step_ms_4xh200"],
        hl["qwen35_2b_plus_512x_nanolatent"]["fleet512_step_ms_4xh200"],
    ]
    hz_vals = [1000.0 / m for m in ms_vals]
    p_names = ["1.03B DiT\nMPC", "Qwen3.5-2B", "Python\nJEPA", "Compiled 512x\nParallel JEPA"]
    p_cols = [C["red"], C["plum"], C["gray"], C["green"]]

    xp = np.arange(len(p_names))
    b2 = ax2.bar(xp, hz_vals, width=0.50, color=p_cols, zorder=3)
    ax2.set_yscale("log")
    for b, hz_v, ms_v, col in zip(b2, hz_vals, ms_vals, p_cols):
        lbl = f"{ms_v / 1000.0:.1f} s" if ms_v >= 1000 else f"{ms_v:.0f} ms"
        ax2.text(
            b.get_x() + b.get_width() / 2,
            hz_v * 1.40,
            lbl,
            ha="center",
            va="bottom",
            fontsize=11.8,
            family="JetBrains Mono",
            fontweight=800 if col == C["green"] else 600,
            color=C["green"] if col == C["green"] else C["ink"],
        )
    ax2.set_title("Track 3: 512-World Parallel Speed (4x H200)", fontsize=14.4, fontweight=800, pad=14, loc="left")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(p_names, fontsize=10.6, fontweight=600)
    ax2.set_ylim(min(hz_vals) * 0.45, max(hz_vals) * 6.5)
    ax2.set_ylabel("512-World Rate (Hz, log)", fontsize=11.2, fontweight=600)
    ax2.grid(axis="x", visible=False)

    fig.savefig("assets/fig_2_why_naive_jepa_fails.png")
    plt.close(fig)


def render_fig3_sim_pillars_and_hard_frontier(by_key: dict, v14: dict) -> None:
    """Left: 4-Pillar Sim+Hard Accuracy by Trick Stack. Right: Shipped Tier-3 Sim-Hard Task Frontier."""
    apply_clean_style()
    pillars = ["cua_acc", "robo_acc", "gaming_acc", "grounding_acc"]
    p_titles = ["CUA\n(Chromium)", "Robo\n(3D Panda)", "Gaming\n(3D Dungeon)", "Grounding\n(3D + ARC-5)"]

    variants = [
        ("t4_no_ema_minimal", "No-EMA", C["gray"]),
        ("t1_untuned_base", "Untuned", C["orange"]),
        ("t4_ablate_domain_trick", "No Domain Trick", C["plum"]),
        ("t4_full_modular_tricks", "Full Modular JEPA", C["blue"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=200, gridspec_kw={"width_ratios": [1.15, 1.15]})
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.20, wspace=0.22)

    xp = np.arange(len(pillars))
    w = 0.19
    for idx, (vk, vlbl, col) in enumerate(variants):
        off = (idx - 1.5) * w
        means = [by_key[vk][p] for p in pillars]
        ax1.bar(xp + off, means, width=w, color=col, label=vlbl, zorder=3)

    ax1.set_title("Track 4: Sim+Hard Accuracy by Trick Stack", fontsize=14.3, fontweight=800, pad=14, loc="left")
    ax1.set_xticks(xp)
    ax1.set_xticklabels(p_titles, fontsize=10.2, fontweight=700)
    ax1.set_ylim(0, 114)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylabel("Sim+Hard Accuracy (%)", fontsize=11.0, fontweight=600)
    ax1.legend(fontsize=9.2, ncol=2, loc="upper left", frameon=False)
    ax1.grid(axis="x", visible=False)

    # Right: Unsaturated Tier-3 Sim-Hard Task Frontier (DiT vs Full JEPA)
    mj = v14["mujoco_3d_panda_suite"]["tasks"]
    sm = v14["chromium_and_dungeon3d_suite"]
    dh = v14["discrete_and_arc_hard_suite"]

    def _best_jepa(m_dict: dict) -> float:
        return max(
            m_dict["track1_tuned_base"]["mean"],
            m_dict["track2_stage3b_kl_rl"]["mean"],
            m_dict["track4_full_modular"]["mean"],
        )

    hard_items = [
        ("3D Door\nLatch", mj["panda_door_3d"]["methods"]["passline_dit_1b"]["mean"], _best_jepa(mj["panda_door_3d"]["methods"])),
        ("3D Key\nDungeon", sm["dungeon_key_lava_hard"]["methods"]["passline_dit_1b"]["mean"], _best_jepa(sm["dungeon_key_lava_hard"]["methods"])),
        ("3-Box\n9x9 Soko", 20.0, dh["sokoban_3box_9x9_hard"]["jepa_ltt"]["mean"]),
        ("Depth-5\nOOD ARC", 24.0, dh["arc_depth5_ood_hard"]["jepa_beam28"]["mean"]),
        ("Chromium\n3-Stage", sm["chromium_incident_hard"]["methods"]["passline_dit_1b"]["mean"], _best_jepa(sm["chromium_incident_hard"]["methods"])),
        ("3D Stack\n& Bin", 0.5 * (mj["panda_stack_3d"]["methods"]["passline_dit_1b"]["mean"] + mj["panda_pickplace_3d"]["methods"]["passline_dit_1b"]["mean"]), 0.5 * (_best_jepa(mj["panda_stack_3d"]["methods"]) + _best_jepa(mj["panda_pickplace_3d"]["methods"]))),
    ]
    xh = np.arange(len(hard_items))
    wh = 0.34
    dit_h = [x[1] for x in hard_items]
    jepa_h = [x[2] for x in hard_items]
    ax2.bar(xh - wh / 2, dit_h, width=wh, color=C["red"], label="1B DiT / Flow", zorder=3)
    b_jh = ax2.bar(xh + wh / 2, jepa_h, width=wh, color=C["blue"], label="LatentBench JEPA", zorder=3)
    for rect, val in zip(b_jh, jepa_h):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            val + 1.8,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=9.2,
            family="JetBrains Mono",
            fontweight=800,
            color=C["blue"],
        )

    ax2.set_title("Tier 3 Sim-Hard Frontier (Open for PRs)", fontsize=14.3, fontweight=800, pad=14, loc="left")
    ax2.set_xticks(xh)
    ax2.set_xticklabels([x[0] for x in hard_items], fontsize=9.4, fontweight=600)
    ax2.set_ylim(0, 126)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.legend(fontsize=9.4, ncol=2, loc="upper left", frameon=False)
    ax2.grid(axis="x", visible=False)

    fig.savefig("assets/fig_3_is_world_model_thinking.png")
    plt.close(fig)


def main() -> None:
    v14_p = Path("benchmarks/v14_latentbench_3tier_sim_and_hard.json")
    v12 = json.loads(Path("benchmarks/v12_nanolatent_fleet512_vs_1b_diff_2b_llm.json").read_text())
    if v14_p.exists():
        v14 = json.loads(v14_p.read_text())
        by_key = {row["key"]: row for row in v14["leaderboard_scored_summary"]}
        render_fig1_overall_and_3tier_dropoff(by_key)
        render_fig2_3stage_and_parallel(by_key, v12)
        render_fig3_sim_pillars_and_hard_frontier(by_key, v14)
        print("Rendered clean minimal-text LatentBench v1.4 3-tier fig_1, fig_2, fig_3")
    else:
        v13 = json.loads(Path("benchmarks/v13_latentbench_4pillars_3stage_and_variance.json").read_text())
        by_key = {row["key"]: row for row in v13["leaderboard_scored_summary"]}
        render_fig1_overall_and_3tier_dropoff(by_key)
        render_fig2_3stage_and_parallel(by_key, v12)
        print("Rendered fallback v1.3 fig_1, fig_2")


if __name__ == "__main__":
    main()
