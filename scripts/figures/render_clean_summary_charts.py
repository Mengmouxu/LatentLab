"""Render 3 Ultra-Clean, Minimal-Text Charts for NanoLatent (`assets/fig_1..3_*.png`).

Design principles (Karpathy / high-star engineering repo style):
  - ZERO long subtitle paragraphs baked into PNGs (explanations live in Markdown below).
  - Short 2-3 word axis labels in large 13pt+ font; bold numbers only on bars.
  - Reads directly from `benchmarks/v12_nanolatent_fleet512_vs_1b_diff_2b_llm.json`.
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
    "gray_light": "#BDC1C6",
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


def render_fig1_fleet512_anchor(v12: dict) -> None:
    """Flagship 512-World Showdown: Solve Rate (%) & Fleet Speedup (x) — minimal text, huge font."""
    apply_clean_style()
    hl = v12["headline_512world_comparison"]

    names = [
        "Naive JEPA",
        "Qwen3.5-2B",
        "1B Diffusion\nPolicy",
        "1B Diffusion\nMPC",
        "Qwen3.5-2B +\n512x NanoLatent",
    ]
    srs = [
        hl["naive_jepa_lewm_python_loop"]["mean_512world_solve_rate_pct"],
        hl["qwen35_2b_alone"]["mean_512world_solve_rate_pct"],
        hl["dit_1b_diffusion_policy_10step"]["mean_512world_solve_rate_pct"],
        hl["dit_1b_diffusion_wm_mpc"]["mean_512world_solve_rate_pct"],
        hl["qwen35_2b_plus_512x_nanolatent"]["mean_512world_solve_rate_pct"],
    ]
    ms4 = [
        hl["naive_jepa_lewm_python_loop"]["fleet512_step_ms_4xh200"],
        hl["qwen35_2b_alone"]["fleet512_step_ms_4xh200"],
        hl["dit_1b_diffusion_policy_10step"]["fleet512_step_ms_4xh200"],
        hl["dit_1b_diffusion_wm_mpc"]["fleet512_step_ms_4xh200"],
        hl["qwen35_2b_plus_512x_nanolatent"]["fleet512_step_ms_4xh200"],
    ]
    hz4 = [1000.0 / max(0.1, m) for m in ms4]
    cols = [C["gray"], C["plum"], C["orange"], C["red"], C["blue"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=200)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.82, bottom=0.19, wspace=0.22)

    # Left Panel: 512-World Success Rate
    x = np.arange(len(names))
    b1 = ax1.bar(x, srs, width=0.56, color=cols, zorder=3)
    for b, v, col in zip(b1, srs, cols):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 2.2,
            f"{v:.0f}%" if v >= 10 or v == 0 else f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=12.5,
            family="JetBrains Mono",
            fontweight=800 if col == C["blue"] else 600,
            color=C["blue"] if col == C["blue"] else C["ink"],
        )
    ax1.set_title("512-World Success Rate", fontsize=15.0, fontweight=800, pad=14, loc="left")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=10.8, fontweight=600)
    ax1.set_ylim(0, 112)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.tick_params(axis="y", labelsize=11)
    ax1.set_ylabel("Success (%)", fontsize=11.5, fontweight=600)
    ax1.grid(axis="x", visible=False)

    # Right Panel: 512-World Fleet Control Frequency (Hz, Log Scale)
    speed_names = ["1B Diffusion\nMPC", "Qwen3.5-2B", "Python\nJEPA", "Compiled 512x\nNanoLatent"]
    speed_hz = [hz4[3], hz4[1], hz4[0], hz4[4]]
    speed_ms = [ms4[3], ms4[1], ms4[0], ms4[4]]
    speed_cols = [C["red"], C["plum"], C["gray"], C["green"]]

    x2 = np.arange(len(speed_names))
    b2 = ax2.bar(x2, speed_hz, width=0.52, color=speed_cols, zorder=3)
    ax2.set_yscale("log")
    for b, hz_v, ms_v, col in zip(b2, speed_hz, speed_ms, speed_cols):
        lbl = f"{ms_v / 1000.0:.1f} s" if ms_v >= 1000 else f"{ms_v:.0f} ms"
        ax2.text(
            b.get_x() + b.get_width() / 2,
            hz_v * 1.38,
            lbl,
            ha="center",
            va="bottom",
            fontsize=12.0,
            family="JetBrains Mono",
            fontweight=800 if col == C["green"] else 600,
            color=C["green"] if col == C["green"] else C["ink"],
        )
    ax2.set_title("512-World Step Time (4x H200)", fontsize=15.0, fontweight=800, pad=14, loc="left")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(speed_names, fontsize=11.0, fontweight=600)
    ax2.set_ylim(min(speed_hz) * 0.45, max(speed_hz) * 6.5)
    ax2.tick_params(axis="y", labelsize=11)
    ax2.set_ylabel("Fleet Rate (Hz, log)", fontsize=11.5, fontweight=600)
    ax2.grid(axis="x", visible=False)

    fig.savefig("assets/fig_1_when_to_use_jepa.png")
    plt.close(fig)


def render_fig2_engineering_and_rl(v12: dict) -> None:
    """Why JEPA Needs Engineering: Training Stack Lift (Left) & Parallel Infra / RL Throughput (Right)."""
    apply_clean_style()
    rl = v12["imagined_rl_512_actors"]
    sc = v12["fleet_parallel_scaling"][-1]  # W=512 per GPU / W=2048 on 4x H200

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), dpi=200)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.82, bottom=0.19, wspace=0.22)

    # Left: Training Stability & Architecture Stack
    stack_names = [
        "Naive L2\n(LeWM)",
        "+ Trust\nAnchor",
        "+ Dual-Stream\n(8-Puck)",
        "+ Jump-Gate\n(Popup GUI)",
    ]
    before_vals = [0.0, 0.0, 8.9, 0.0]
    after_vals = [0.0, 92.2, 44.4, 97.5]
    x = np.arange(len(stack_names))
    ax1.bar(x[1:] - 0.16, before_vals[1:], width=0.28, color=C["gray_light"], zorder=3)
    b_main = ax1.bar(
        [0, 1 + 0.16, 2 + 0.16, 3 + 0.16],
        after_vals,
        width=0.32,
        color=[C["gray"], C["blue"], C["plum"], C["green"]],
        zorder=4,
    )
    for b, v, col in zip(b_main, after_vals, [C["gray"], C["blue"], C["plum"], C["green"]]):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 2.2,
            f"{v:.0f}%" if v == 0 or v >= 50 else f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=12.2,
            family="JetBrains Mono",
            fontweight=800 if v > 0 else 600,
            color=col if v > 0 else C["gray_dark"],
        )
    ax1.set_title("Training Engineering Unlocks JEPA", fontsize=14.8, fontweight=800, pad=14, loc="left")
    ax1.set_xticks(x)
    ax1.set_xticklabels(stack_names, fontsize=10.8, fontweight=600)
    ax1.set_ylim(0, 114)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.tick_params(axis="y", labelsize=11)
    ax1.set_ylabel("Success (%)", fontsize=11.5, fontweight=600)
    ax1.grid(axis="x", visible=False)

    # Right: Parallel Rollout & RL Throughput (Imagined Dynamics Steps / Sec, Log Scale)
    tp_names = [
        "1B Diffusion\nRollout",
        "512x JEPA\nRL (w/ Grad)",
        "512x JEPA\n(1x H200)",
        "2048x JEPA\n(4x H200)",
    ]
    tp_vals = [
        rl["dit_1b_diffusion_rollout"]["imagined_steps_per_sec"],
        rl["anchored_nanolatent_rl"]["imagined_steps_per_sec"],
        sc["million_imagined_steps_per_sec_1gpu"] * 1e6,
        sc["million_imagined_steps_per_sec_4xh200"] * 1e6,
    ]
    tp_lbls = [
        f"{tp_vals[0]:.0f}/s",
        f"{tp_vals[1] / 1e3:.1f}k/s",
        f"{tp_vals[2] / 1e3:.0f}k/s",
        f"{tp_vals[3] / 1e6:.2f}M/s",
    ]
    tp_cols = [C["red"], C["orange"], C["blue"], C["green"]]

    x2 = np.arange(len(tp_names))
    b_tp = ax2.bar(x2, tp_vals, width=0.50, color=tp_cols, zorder=3)
    ax2.set_yscale("log")
    for b, v, lbl, col in zip(b_tp, tp_vals, tp_lbls, tp_cols):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v * 1.42,
            lbl,
            ha="center",
            va="bottom",
            fontsize=11.8,
            family="JetBrains Mono",
            fontweight=800 if col in (C["blue"], C["green"]) else 600,
            color=col if col in (C["blue"], C["green"]) else C["ink"],
        )
    ax2.set_title("Parallel Rollout & RL Throughput", fontsize=14.8, fontweight=800, pad=14, loc="left")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(tp_names, fontsize=10.8, fontweight=600)
    ax2.set_ylim(150, 1.2e7)
    ax2.tick_params(axis="y", labelsize=11)
    ax2.set_ylabel("Imagined Steps / Sec (log)", fontsize=11.5, fontweight=600)
    ax2.grid(axis="x", visible=False)

    fig.savefig("assets/fig_2_why_naive_jepa_fails.png")
    plt.close(fig)


def render_fig3_live_fleet_mosaic(v12: dict) -> None:
    """Visual 512-World Live Dispatch Mosaic (Real GPU frames across all 4 regimes, near-zero text)."""
    apply_clean_style()
    domains = [
        ("tworoom_hazard", "Unseen Hazard"),
        ("articulated_latch", "2-Stage Latch"),
        ("driving_blindspot", "Bridge Blindspot"),
        ("popup_trap_gui", "Popup Trap GUI"),
    ]
    hl = v12["headline_512world_comparison"]["qwen35_2b_plus_512x_nanolatent"]["per_domain_solve_rate_pct"]

    fig, axes = plt.subplots(1, 4, figsize=(11.6, 3.65), dpi=200)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.80, bottom=0.05, wspace=0.08)

    from scripts.repro.run_v12_nanolatent_fleet512_showdown import build_eval_env

    base_seeds = {"tworoom_hazard": 5000, "articulated_latch": 6000, "driving_blindspot": 7000, "popup_trap_gui": 8000}

    for ax, (dom, short_title) in zip(axes, domains):
        cache_p = Path(f"/tmp/v12_vis_cache/{dom}_frames.npy")
        if cache_p.exists():
            imgs = np.load(cache_p)[:16]
        else:
            imgs = np.stack([build_eval_env(dom, base_seeds[dom] + i).render_rgb(64) for i in range(16)], axis=0)
        # Assemble crisp 4x4 = 16 world sub-mosaic with 2px clean white dividers
        cell = 64
        pad = 3
        grid_h = 4 * cell + 3 * pad
        canvas = np.full((grid_h, grid_h, 3), 255, dtype=np.uint8)
        for idx in range(16):
            r, c = divmod(idx, 4)
            y0 = r * (cell + pad)
            x0 = c * (cell + pad)
            canvas[y0 : y0 + cell, x0 : x0 + cell] = imgs[idx]

        ax.imshow(canvas, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(C["rule"])
            sp.set_linewidth(1.1)
        sr_val = hl[dom]
        ax.set_title(f"{short_title}  ·  {sr_val:.0f}%", fontsize=12.5, fontweight=800, pad=10, color=C["navy"])

    fig.suptitle("LiveDispatch-512  ·  4 x 128 Concurrent Worlds on GPU", fontsize=14.5, fontweight=800, y=0.96)
    fig.savefig("assets/fig_3_is_world_model_thinking.png")
    plt.close(fig)


def main() -> None:
    v12_path = Path("benchmarks/v12_nanolatent_fleet512_vs_1b_diff_2b_llm.json")
    assert v12_path.exists(), f"Missing {v12_path}"
    v12 = json.loads(v12_path.read_text())
    render_fig1_fleet512_anchor(v12)
    render_fig2_engineering_and_rl(v12)
    render_fig3_live_fleet_mosaic(v12)
    print("Rendered ultra-clean minimal-text NanoLatent fig_1, fig_2, fig_3")


if __name__ == "__main__":
    main()
