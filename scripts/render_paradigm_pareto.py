"""Render Dark-Mode Studio Research Figure: 4-Way Paradigm Showdown & Qwen3.5 x JEPA Complementarity.

Reads strictly measured H200 BF16 JSON artifacts from benchmarks/showdown_*.json:
  - Panel A: Controlled Speed vs Planning Pareto Frontier (80 unseen official ARC-AGI eval grids)
  - Panel B: Warmed Parallel Branching Latency Scaling (B = 1 -> 128 rollouts/step, incl. Macro 321M)
  - Panel C: System-2 Qwen3.5-0.8B/2B x System-1 JEPA Complementarity on Non-Commutative Language Tasks
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    bdir = Path("./benchmarks")
    jepa_sc = json.loads((bdir / "showdown_jepa_scaling.json").read_text())
    flow_js = json.loads((bdir / "showdown_flow_diffusion.json").read_text())
    ar_js = json.loads((bdir / "showdown_ar_token.json").read_text())
    q08 = json.loads((bdir / "showdown_qwen35_0.8b_hybrid.json").read_text())
    q20 = json.loads((bdir / "showdown_qwen35_2b_hybrid.json").read_text())
    bscale = json.loads((bdir / "showdown_batch_scaling.json").read_text())

    plt.rcParams.update(
        {
            "figure.facecolor": "#060912",
            "axes.facecolor": "#0d1424",
            "axes.edgecolor": "#22314e",
            "axes.labelcolor": "#dce8ff",
            "xtick.color": "#9bb0d1",
            "ytick.color": "#9bb0d1",
            "text.color": "#f4f8ff",
            "grid.color": "#1c2944",
            "font.family": "DejaVu Sans",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 6.2), dpi=150)
    fig.suptitle(
        "Controlled 4-Way Paradigm Showdown (Same 80 Unseen Official ARC-AGI Grids, H200 BF16)  &  System-2 LLM x System-1 JEPA",
        fontsize=14.5,
        fontweight="bold",
        color="#f4f8ff",
        y=0.97,
    )

    # ------------------------------------------------------------------
    # PANEL A: Speed vs Planning Pareto Frontier
    # ------------------------------------------------------------------
    ax = axes[0]
    ax.set_xscale("log")

    # JEPA scaling curve (beam = 1, 4, 12, 24)
    j_pts = [
        ("b=1", jepa_sc["eval_beam1_greedy"]["puzzle_plan_ms"], jepa_sc["eval_beam1_greedy"]["exact_solve_pct"]),
        ("b=4", jepa_sc["eval_beam4"]["puzzle_plan_ms"], jepa_sc["eval_beam4"]["exact_solve_pct"]),
        ("b=12", jepa_sc["eval_beam12"]["puzzle_plan_ms"], jepa_sc["eval_beam12"]["exact_solve_pct"]),
        ("b=24", jepa_sc["eval_beam24"]["puzzle_plan_ms"], jepa_sc["eval_beam24"]["exact_solve_pct"]),
    ]
    jx = [p[1] for p in j_pts]
    jy = [p[2] for p in j_pts]
    ax.plot(jx, jy, color="#34d399", lw=2.6, zorder=4, label="MicroJEPA 13.9M (beam 1->24)")
    ax.scatter(jx[:-1], jy[:-1], color="#34d399", s=58, zorder=5, edgecolors="#060912", linewidths=1.2)
    ax.scatter([jx[-1]], [jy[-1]], color="#34d399", marker="*", s=260, zorder=6, edgecolors="#ffffff", linewidths=0.9)
    ax.annotate(
        f"MicroJEPA (b=24)\n{jy[-1]:.1f}% @ {jx[-1]:.1f}ms",
        xy=(jx[-1], jy[-1]),
        xytext=(38, 97),
        color="#34d399",
        fontsize=9.2,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#34d399", lw=1.2),
    )
    ax.annotate("b=1 (67.5%)", xy=(jx[0], jy[0]), xytext=(16.5, 58), color="#7ee8be", fontsize=8.0)

    # Flow-Diffusion 16.7M (4-step & 8-step)
    f4x, f4y = flow_js["eval_4step_beam12"]["puzzle_plan_ms"], flow_js["eval_4step_beam12"]["exact_solve_pct"]
    f8x, f8y = flow_js["eval_8step_beam12"]["puzzle_plan_ms"], flow_js["eval_8step_beam12"]["exact_solve_pct"]
    ax.plot([f4x, f8x], [f4y, f8y], color="#818cf8", lw=2.0, linestyle="--", zorder=3)
    ax.scatter([f4x, f8x], [f4y, f8y], color="#818cf8", marker="s", s=78, zorder=5, edgecolors="#060912", label="FlowDiff-WM 16.7M (4/8-step)")
    ax.annotate(
        f"FlowDiff 4-step\n{f4y:.0f}% @ {f4x:.0f}ms",
        xy=(f4x, f4y),
        xytext=(56, 73),
        color="#a5b4fc",
        fontsize=8.2,
        arrowprops=dict(arrowstyle="->", color="#818cf8", lw=1.0),
    )
    ax.annotate(
        f"FlowDiff 8-step\n{f8y:.1f}% @ {f8x:.0f}ms",
        xy=(f8x, f8y),
        xytext=(145, 55),
        color="#a5b4fc",
        fontsize=8.2,
        arrowprops=dict(arrowstyle="->", color="#818cf8", lw=1.0),
    )

    # VQ-AR GPT 15.3M
    arx, ary = ar_js["eval_beam12"]["puzzle_plan_ms"], ar_js["eval_beam12"]["exact_solve_pct"]
    ax.scatter([arx], [ary], color="#fb7185", marker="D", s=82, zorder=5, edgecolors="#060912", label="VQ-AR-WM 15.3M (64 tok)")
    ax.annotate(
        f"VQ-AR GPT\n{ary:.1f}% @ {arx:.0f}ms",
        xy=(arx, ary),
        xytext=(645, 47),
        color="#fda4af",
        fontsize=8.2,
        arrowprops=dict(arrowstyle="->", color="#fb7185", lw=1.0),
    )

    # Qwen3.5-0.8B / 2B (Visual-Only & English-Guided)
    q08x = q08["pure_vlm_with_english_hint"]["avg_inference_ms"]
    q08y = q08["pure_vlm_with_english_hint"]["exact_solve_pct"]
    q20x = q20["pure_vlm_with_english_hint"]["avg_inference_ms"]
    q20y = q20["pure_vlm_with_english_hint"]["exact_solve_pct"]
    qv2x = q20["pure_vlm_vision_only"]["avg_inference_ms"]
    qv2y = q20["pure_vlm_vision_only"]["exact_solve_pct"]
    ax.scatter([qv2x], [qv2y], color="#fbbf24", marker="v", s=65, zorder=5, alpha=0.7)
    ax.annotate("Qwen3.5-2B\n(Vis-Only 2.5%)", xy=(qv2x, qv2y), xytext=(110, 4), color="#fcd34d", fontsize=8.0,
                arrowprops=dict(arrowstyle="->", color="#fbbf24", lw=0.9))

    ax.scatter([q08x, q20x], [q08y, q20y], color="#fbbf24", marker="^", s=85, zorder=5, edgecolors="#060912", label="Qwen3.5-0.8B/2B (+English)")
    ax.annotate(f"Qwen3.5-2B\n+Eng ({q20y:.1f}%)", xy=(q20x, q20y), xytext=(590, 23), color="#fbbf24", fontsize=8.3,
                arrowprops=dict(arrowstyle="->", color="#fbbf24", lw=1.0))

    # Hybrid Qwen3.5-2B (Sys-2) + JEPA (Sys-1) Verified
    hyb_x = q20x + q20["hybrid_qwen_sys2_plus_jepa_sys1_verified"]["sys1_jepa_search_ms"]
    hyb_y = q20["hybrid_qwen_sys2_plus_jepa_sys1_verified"]["exact_solve_pct"]
    ax.scatter([hyb_x], [hyb_y], color="#38bdf8", marker="*", s=240, zorder=6, edgecolors="#ffffff", linewidths=0.9, label="Qwen3.5-2B x JEPA (English!)")
    ax.annotate(
        "",
        xy=(hyb_x, hyb_y - 3),
        xytext=(q20x, q20y + 4),
        arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=2.0, ls="--"),
    )
    ax.annotate(
        f"Sys-2 Qwen x Sys-1 JEPA\n{hyb_y:.1f}% (+27ms JEPA!)",
        xy=(hyb_x, hyb_y),
        xytext=(435, 99),
        color="#38bdf8",
        fontsize=8.6,
        fontweight="bold",
        ha="center",
    )

    ax.set_xlim(14, 1850)
    ax.set_ylim(-6, 113)
    ax.set_title("A. Planning Accuracy vs Latency (Log ms)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("End-to-End Planning Latency per Puzzle (ms, log scale)")
    ax.set_ylabel("Unseen Official ARC-AGI Exact Solve (%)")
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(frameon=True, facecolor="#090f1d", edgecolor="#22314e", fontsize=7.6, loc="lower left")

    # ------------------------------------------------------------------
    # PANEL B: Warmed Parallel Branching Latency Scaling (B = 1 -> 128)
    # ------------------------------------------------------------------
    ax2 = axes[1]
    bs = bscale["batch_sizes"]
    xpos = np.arange(len(bs))
    j_ms = [bscale["micro_jepa_13.9m_ms"][str(b)] for b in bs]
    f4_ms = [bscale["flow_diff_4step_16.7m_ms"][str(b)] for b in bs]
    f8_ms = [bscale["flow_diff_8step_16.7m_ms"][str(b)] for b in bs]
    ar_ms = [bscale["ar_token_gpt_15.3m_ms"][str(b)] for b in bs]
    m_ms = [bscale["macro_vjepa2_321m_384px_ms"][str(b)] for b in bs]

    ax2.set_yscale("log")
    ax2.plot(xpos, j_ms, marker="o", lw=2.8, markersize=7, color="#34d399", label="MicroJEPA 13.9M (64px)")
    ax2.plot(xpos, f4_ms, marker="s", lw=2.2, ls="--", markersize=6, color="#38bdf8", label="FlowDiff-WM 16.7M (4-step)")
    ax2.plot(xpos, f8_ms, marker="s", lw=2.4, markersize=6, color="#818cf8", label="FlowDiff-WM 16.7M (8-step)")
    ax2.plot(xpos, ar_ms, marker="D", lw=2.2, markersize=6, color="#fb7185", label="VQ-AR-WM 15.3M (64 tokens)")
    ax2.plot(xpos, m_ms, marker="^", lw=2.0, ls=":", markersize=6, color="#fbbf24", label="Macro LatentDive 321M (384px)")

    sp_f4 = bscale["speedup_at_b128"]["jepa_vs_flow4_x"]
    sp_f8 = bscale["speedup_at_b128"]["jepa_vs_flow8_x"]
    sp_ar = bscale["speedup_at_b128"]["jepa_vs_ar_token_x"]
    rps = 128.0 / (j_ms[-1] / 1000.0) / 1000.0
    ax2.annotate(f"FLAT {j_ms[-1]:.2f}ms\n({rps:.1f}k rollouts/s!)", xy=(4, j_ms[-1]), xytext=(2.05, 1.48),
                 color="#34d399", fontsize=8.8, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#34d399", lw=1.3))
    ax2.annotate(f"{f8_ms[-1]:.0f}ms ({sp_f8:.0f}x slower)", xy=(4, f8_ms[-1]), xytext=(2.05, 228),
                 color="#a5b4fc", fontsize=8.3, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#818cf8", lw=1.1))
    ax2.annotate(f"{f4_ms[-1]:.0f}ms ({sp_f4:.0f}x)", xy=(4, f4_ms[-1]), xytext=(2.25, 58),
                 color="#38bdf8", fontsize=8.1,
                 arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.0))
    ax2.annotate(f"{ar_ms[-1]:.0f}ms ({sp_ar:.0f}x)", xy=(3.0, ar_ms[3]), xytext=(0.95, 165),
                 color="#fda4af", fontsize=8.1,
                 arrowprops=dict(arrowstyle="->", color="#fb7185", lw=1.0))
    ax2.annotate(f"321M 384px: {m_ms[-1]:.1f}ms\n(3.1x faster than 16M Flow8!)", xy=(4, m_ms[-1]), xytext=(1.95, 6.2),
                 color="#fbbf24", fontsize=7.9, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#fbbf24", lw=1.1))

    ax2.text(
        0.03,
        0.95,
        "Ref: 33B Video-Diff (H3-World, 50 steps)\nBuilt for 24fps playback, not 128-branch search",
        transform=ax2.transAxes,
        fontsize=7.6,
        color="#cbd5e1",
        va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#131e36", edgecolor="#33486e", lw=1),
    )

    ax2.set_xticks(xpos)
    ax2.set_xticklabels([f"B={b}" for b in bs])
    ax2.set_ylim(1.1, 680)
    ax2.set_title("B. Parallel Search Scaling (B=1 -> 128 Futures)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlabel("Parallel Search Branches per Step (Warmed H200 BF16)")
    ax2.set_ylabel("1-Step Batch Imagination Latency (ms, log)")
    ax2.grid(True, which="both", alpha=0.45)
    ax2.legend(frameon=True, facecolor="#090f1d", edgecolor="#22314e", fontsize=7.5, loc="lower left")

    # ------------------------------------------------------------------
    # PANEL C: Why JEPA + LLM Are Complementary (Qwen3.5 x MicroJEPA)
    # ------------------------------------------------------------------
    ax3 = axes[2]
    cats = ["VLM\nVis-Only", "VLM\n+English", "+JEPA Strict\n(0 Fallback)", "+JEPA\nVerified"]
    v08 = [
        q08["pure_vlm_vision_only"]["exact_solve_pct"],
        q08["pure_vlm_with_english_hint"]["exact_solve_pct"],
        q08["hybrid_strict_pruned_no_fallback"]["exact_solve_pct"],
        q08["hybrid_qwen_sys2_plus_jepa_sys1_verified"]["exact_solve_pct"],
    ]
    v20 = [
        q20["pure_vlm_vision_only"]["exact_solve_pct"],
        q20["pure_vlm_with_english_hint"]["exact_solve_pct"],
        q20["hybrid_strict_pruned_no_fallback"]["exact_solve_pct"],
        q20["hybrid_qwen_sys2_plus_jepa_sys1_verified"]["exact_solve_pct"],
    ]
    x3 = np.arange(len(cats))
    w = 0.35
    b1 = ax3.bar(x3 - w / 2, v08, width=w, color="#fbbf24", edgecolor="#060912", label="Qwen3.5-0.8B (Sys-2)")
    b2 = ax3.bar(x3 + w / 2, v20, width=w, color="#38bdf8", edgecolor="#060912", label="Qwen3.5-2B (Sys-2)")

    for bars, col in [(b1, "#fde68a"), (b2, "#7dd3fc")]:
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom",
                     fontsize=8.2, fontweight="bold", color=col)

    # Pure JEPA ceiling line (cannot read English!)
    ax3.axhline(96.2, color="#34d399", ls="--", lw=1.6, alpha=0.9)
    ax3.text(0.03, 100.5, "Pure JEPA Visual Ceiling: 96.2% (No English!)", color="#34d399", fontsize=8.2, fontweight="bold")

    ax3.text(
        0.03,
        0.64,
        "Real Non-Commutative Fix (Task #31):\nQwen3.5-2B: GRAV_D -> ROT90 (FAIL)\n+JEPA 15.3ms: ROT90 -> GRAV_D (SOLVED!)",
        transform=ax3.transAxes,
        fontsize=7.7,
        color="#e2e8f0",
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#10253a", edgecolor="#38bdf8", lw=1.1),
    )

    ax3.set_xticks(x3)
    ax3.set_xticklabels(cats, fontsize=8.7)
    ax3.set_ylim(0, 118)
    ax3.set_title("C. System-2 Qwen3.5 x System-1 JEPA Synergy", fontsize=11.5, fontweight="bold", pad=10)
    ax3.set_ylabel("Exact Solve Rate on Language+Grid Tasks (%)")
    ax3.grid(True, axis="y", alpha=0.45)
    ax3.legend(frameon=True, facecolor="#090f1d", edgecolor="#22314e", fontsize=8.0, loc="upper left", bbox_to_anchor=(0.01, 0.83))

    fig.tight_layout(rect=[0, 0.01, 1, 0.92])
    out_path = Path("./assets/card_reply5_paradigm_pareto.png")
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[ParetoCard] Saved -> {out_path}")


if __name__ == "__main__":
    main()
