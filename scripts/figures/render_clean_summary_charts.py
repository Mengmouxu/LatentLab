"""Render 3 Ultra-Clean, Minimal-Text Charts for LatentBench (`assets/fig_1..3_*.png`).

Directly visualizes the full-pipeline LatentBench benchmark:
  1. `fig_1_when_to_use_jepa.png`       : 4 Pass Lines vs JEPA Overall Score + 5-Metric Profile
  2. `fig_2_why_naive_jepa_fails.png`   : LLM-Style 3-Stage JEPA (Pretrain -> SFT -> RL) & 512-World Speed
  3. `fig_3_is_world_model_thinking.png`: Optional Tricks & 3-Seed Variance Matrix Across 4 Pillars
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


def render_fig1_leaderboard_and_5metrics(by_key: dict) -> None:
    """Left: Overall LatentBench Score vs 4 Pass Lines. Right: 5-Metric Profile (Acc/Speed/Eff/Robust/Overall)."""
    apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=200)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.19, wspace=0.20)

    order = [
        ("passline_rl", "Pixel RL\n(Gate)", C["gray"]),
        ("passline_vlm_2b", "2B VLM\n(Gate)", C["plum"]),
        ("passline_dit_1b", "1B DiT\n(Gate)", C["red"]),
        ("passline_classical_mpc", "Classical\n(Gate)", C["orange"]),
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
        )
    ax1.set_title("LatentBench Overall Score (0-100)", fontsize=14.8, fontweight=800, pad=14, loc="left")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in order], fontsize=9.8, fontweight=600)
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylabel("Overall Score", fontsize=11.2, fontweight=600)
    ax1.grid(axis="x", visible=False)

    # Right Panel: 5-Metric Breakdown
    metrics = ["acc", "speed", "efficiency", "robust", "overall"]
    m_labels = ["Accuracy", "Speed", "Efficiency", "Robust", "Overall"]
    comp = [
        ("passline_vlm_2b", "2B VLM", C["plum"]),
        ("passline_dit_1b", "1B DiT", C["red"]),
        ("passline_classical_mpc", "Classical", C["orange"]),
        ("t3_compiled_parallel", "Full JEPA", C["blue"]),
    ]
    xm = np.arange(len(metrics))
    w = 0.19
    for idx, (k, lbl, col) in enumerate(comp):
        offset = (idx - 1.5) * w
        mv = [by_key[k][m] for m in metrics]
        ax2.bar(xm + offset, mv, width=w, color=col, label=lbl, zorder=3)

    ax2.set_title("5-Metric Profile vs. Pass Lines", fontsize=14.8, fontweight=800, pad=14, loc="left")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_labels, fontsize=10.8, fontweight=600)
    ax2.set_ylim(0, 114)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.legend(fontsize=9.8, ncol=4, loc="upper center", frameon=False)
    ax2.grid(axis="x", visible=False)

    fig.savefig("assets/fig_1_when_to_use_jepa.png")
    plt.close(fig)


def render_fig2_3stage_and_parallel(by_key: dict, v12: dict) -> None:
    """Left: Track 2 LLM-Style 3-Stage JEPA Pipeline. Right: Track 3 512-World Parallel Speed."""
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
    ax1.set_title("Track 2: Pretrain -> SFT -> RL (Overall)", fontsize=14.5, fontweight=800, pad=14, loc="left")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl, _ in stages], fontsize=10.5, fontweight=600)
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylabel("Overall Score (0-100)", fontsize=11.2, fontweight=600)
    ax1.grid(axis="x", visible=False)

    # Right: Track 3 Parallel 512-World Step Time (4x H200)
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
    ax2.set_title("Track 3: 512-World Parallel Speed (4x H200)", fontsize=14.5, fontweight=800, pad=14, loc="left")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(p_names, fontsize=10.6, fontweight=600)
    ax2.set_ylim(min(hz_vals) * 0.45, max(hz_vals) * 6.5)
    ax2.set_ylabel("512-World Rate (Hz, log)", fontsize=11.2, fontweight=600)
    ax2.grid(axis="x", visible=False)

    fig.savefig("assets/fig_2_why_naive_jepa_fails.png")
    plt.close(fig)


def render_fig3_trick_variance_across_pillars(v13: dict) -> None:
    """Track 4: Optional Tricks & 3-Seed Variance Across CUA, Robo, Gaming & Grounding."""
    apply_clean_style()
    raw = v13["per_pillar_3seed_raw"]
    pillars = ["cua", "robo", "gaming", "grounding"]
    p_titles = ["CUA", "Robo", "Gaming", "Grounding"]

    variants = [
        ("t4_no_ema_minimal", "No-EMA / 0.90", C["gray"]),
        ("t1_untuned_base", "Untuned Base", C["orange"]),
        ("t4_ablate_domain_trick", "No Domain Trick", C["plum"]),
        ("t4_full_modular_tricks", "Full Modular JEPA", C["blue"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=200, gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.18, wspace=0.22)

    xp = np.arange(len(pillars))
    w = 0.19
    for idx, (vk, vlbl, col) in enumerate(variants):
        off = (idx - 1.5) * w
        means = [raw[p][vk]["acc_mean"] for p in pillars]
        stds = [raw[p][vk]["acc_std"] for p in pillars]
        ax1.bar(
            xp + off,
            means,
            width=w,
            yerr=stds,
            capsize=2.8,
            color=col,
            label=vlbl,
            zorder=3,
            error_kw={"lw": 1.0, "ecolor": C["ink"]},
        )

    ax1.set_title("Track 4: Domain Score by Trick Stack (3 Seeds)", fontsize=14.5, fontweight=800, pad=14, loc="left")
    ax1.set_xticks(xp)
    ax1.set_xticklabels(p_titles, fontsize=11.5, fontweight=700)
    ax1.set_ylim(0, 128)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylabel("Accuracy (%)", fontsize=11.2, fontweight=600)
    ax1.legend(fontsize=9.4, ncol=2, loc="upper left", frameon=False)
    ax1.grid(axis="x", visible=False)

    # Right: Cross-Seed Instability (Mean 3-Seed Std Dev across Pillars — Lower is More Stable!)
    var_rows = [
        ("t2_stage3_rl_unanchored", "Unanchored\nRL (No KL)", C["red"]),
        ("t4_ablate_domain_trick", "No Domain\nTricks", C["plum"]),
        ("t4_full_modular_tricks", "Modular\nPlanner", C["blue"]),
        ("t2_stage2_sft", "Tuned SFT\nPolicy", C["green"]),
    ]
    xv = np.arange(len(var_rows))
    sd_means = [float(np.mean([raw[p][vk]["acc_std"] for p in pillars])) for vk, _, _ in var_rows]
    vcols = [c for _, _, c in var_rows]
    b_sd = ax2.bar(xv, sd_means, width=0.48, color=vcols, zorder=3)
    for b, sv, col in zip(b_sd, sd_means, vcols):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            sv + 0.25,
            f"±{sv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11.5,
            family="JetBrains Mono",
            fontweight=800 if col == C["green"] else 600,
            color=col if col in (C["green"], C["red"]) else C["ink"],
        )
    ax2.set_title("3-Seed Variance (Lower = More Stable)", fontsize=14.2, fontweight=800, pad=14, loc="left")
    ax2.set_xticks(xv)
    ax2.set_xticklabels([lbl for _, lbl, _ in var_rows], fontsize=10.4, fontweight=600)
    ax2.set_ylim(0, max(sd_means) * 1.32 + 1.0)
    ax2.set_ylabel("Seed Std Dev (%)", fontsize=11.2, fontweight=600)
    ax2.grid(axis="x", visible=False)

    fig.savefig("assets/fig_3_is_world_model_thinking.png")
    plt.close(fig)


def main() -> None:
    v13 = json.loads(Path("benchmarks/v13_latentbench_4pillars_3stage_and_variance.json").read_text())
    v12 = json.loads(Path("benchmarks/v12_nanolatent_fleet512_vs_1b_diff_2b_llm.json").read_text())
    by_key = {row["key"]: row for row in v13["leaderboard_scored_summary"]}
    render_fig1_leaderboard_and_5metrics(by_key)
    render_fig2_3stage_and_parallel(by_key, v12)
    render_fig3_trick_variance_across_pillars(v13)
    print("Rendered clean minimal-text LatentBench fig_1, fig_2, fig_3")


if __name__ == "__main__":
    main()
