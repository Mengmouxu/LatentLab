"""Render 5 Publication-Grade Luminous Editorial Figures (fig5–fig9) for Latent Space Science Report.

Styled 100% in the calm Epoch AI / Wenhao Chai light editorial aesthetic:
  - White paper (#FFFFFF), soft surface (#F8F9FA), calm ink (#202124), cobalt (#1A73E8),
    forest (#188038), ochre (#E37400), crimson (#C5221F), plum (#6E56CF), neutral gray (#9AA0A6)
  - Hanken Grotesk + JetBrains Mono from assets/fonts/
  - Uses mathtext for symbols (alpha, lambda, sigma, beta, arrows) to prevent missing TTF glyphs.

Outputs both editorial cards (assets/card_latent_*.png) and PDF/PNG pairs (assets/figures/fig5..9_*).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

FONT_DIR = Path("./assets/fonts")
for ttf in ["HankenGrotesk.ttf", "HankenGrotesk-Italic.ttf", "InstrumentSans.ttf", "JetBrainsMono.ttf"]:
    p = FONT_DIR / ttf
    if p.exists():
        try:
            fm.fontManager.addfont(str(p))
        except Exception:
            pass

C = {
    "blue": "#1A73E8",
    "blue_soft": "#AECBFA",
    "green": "#188038",
    "green_soft": "#CEEAD6",
    "orange": "#E37400",
    "orange_soft": "#FEEFC3",
    "red": "#C5221F",
    "red_soft": "#FAD2CF",
    "plum": "#6E56CF",
    "gray": "#9AA0A6",
    "gray_dark": "#5F6368",
    "ink": "#202124",
    "ink2": "#3C4043",
    "rule": "#DADCE0",
    "grid": "#E8EAED",
    "paper": "#FFFFFF",
    "surface": "#F8F9FA",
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
        "xtick.color": C["gray_dark"],
        "ytick.color": C["gray_dark"],
        "text.color": C["ink"],
        "axes.labelcolor": C["ink2"],
        "legend.frameon": False,
    })


def _load(name: str) -> Dict:
    return json.loads((Path("benchmarks") / name).read_text())


def _save_pair(fig: plt.Figure, fig_stem: str, card_name: str, is_print: bool) -> None:
    fig_dir = Path("assets/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    if is_print:
        fig.savefig(fig_dir / f"{fig_stem}.pdf", dpi=300, facecolor=C["paper"])
        fig.savefig(fig_dir / f"{fig_stem}.png", dpi=240, facecolor=C["paper"])
    else:
        fig.savefig(Path("assets") / card_name, dpi=180, facecolor=C["paper"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: S-08 SIGReg vs VICReg+EMA+CF + S-02 Phase Map + Fake Isotropy Trap
# ---------------------------------------------------------------------------
def render_fig5(is_print: bool = False) -> None:
    s08 = _load("sweep_S08_latent_regularizers.json")["results"]
    s02 = _load("sweep_S02_phase_map.json")

    apply_style(is_print)
    fs_t, fs_l, fs_k = (8.0, 6.8, 6.0) if is_print else (11.2, 9.4, 8.3)
    figsize = (7.2, 2.75) if is_print else (15.0, 5.4)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 180, gridspec_kw={"width_ratios": [1.18, 1.0, 1.08]})
    fig.subplots_adjust(left=0.055, right=0.975, top=0.77 if not is_print else 0.84, bottom=0.19, wspace=0.30)

    if not is_print:
        fig.suptitle("Latent Geometry & Collapse Physics: Exact SIGReg, EMA Death Valley & Fake Isotropy", fontsize=14.0, fontweight=600, x=0.055, y=0.965, ha="left")
        fig.text(0.055, 0.908, r"Goal-Conditioned ARC-Ops (80 unseen clean & $\sigma=0.35$ noise) + 4×4 $\lambda_{\mathrm{VICReg}}\times\mathrm{EMA}$ phase scan (60 unseen) — sweeps S-08 & S-02", fontsize=9.3, color=C["gray_dark"])

    # (a) S-08 Regularizers: Clean vs Noisy ARC-Ops
    ax = axes[0]
    order = [
        ("unreg_no_ema", "Unreg\nno EMA"),
        ("vicreg_only_no_ema", "VICReg\nno EMA"),
        ("lewm_sigreg_l0.05_no_ema", "SIGReg\n(0.05)"),
        ("sigreg_l0.10_plus_ema", "SIGReg\n+EMA"),
        ("latentlab_vicreg_ema_cf", "VICReg\n+EMA+CF"),
    ]
    clean_map = {r["tag"]: r for r in s08["arc_clean"]}
    noisy_map = {r["tag"]: r for r in s08["arc_bg_noise_035"]}
    x = np.arange(len(order))
    w = 0.36
    yc = [clean_map[k]["beam24_exact_pct"] for k, _ in order]
    yn = [noisy_map[k]["beam24_exact_pct"] for k, _ in order]
    b1 = ax.bar(x - w / 2, yc, width=w, color=C["blue"], label="Clean", zorder=3)
    b2 = ax.bar(x + w / 2, yn, width=w, color=C["orange"], alpha=0.88, label=r"Noise $\sigma=0.35$", zorder=3)
    for rect in b1:
        v = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=fs_k - 1.1, color=C["ink2"], family="JetBrains Mono")
    for rect in b2:
        v = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=fs_k - 1.1, color=C["gray_dark"], family="JetBrains Mono")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=fs_k)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Beam-24 Exact Solve (%)", fontsize=fs_l)
    ax.set_title("(a) Regularizers on Clean vs. Noisy Grids", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.02))
    ax.grid(axis="x", visible=False)

    # (b) S-02 4x4 Heatmap: "EMA=0.90 Death Valley"
    ax = axes[1]
    vics = s02["vic_grid"]
    emas = s02["ema_grid"]
    mat = np.zeros((len(vics), len(emas)))
    l1_mat = np.zeros_like(mat)
    for r in s02["results"]:
        i = vics.index(r["lambda_vicreg"])
        j = emas.index(r["ema_decay"])
        mat[i, j] = r["beam24_exact_pct"]
        l1_mat[i, j] = r["step1_latent_l1"]
    cmap = LinearSegmentedColormap.from_list("calm_phase", ["#FBEAE9", "#FEEFC3", "#D2E3FC", "#1A73E8"])
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=100, aspect="auto", origin="lower")
    for i in range(len(vics)):
        for j in range(len(emas)):
            val = mat[i, j]
            tc = "#FFFFFF" if val >= 78 else C["ink"]
            ax.text(j, i + 0.09, f"{val:.1f}%", ha="center", va="center", fontsize=fs_k + 0.2, fontweight=600, color=tc, family="JetBrains Mono")
            ax.text(j, i - 0.22, f"L1 {l1_mat[i,j]:.2f}", ha="center", va="center", fontsize=max(4.8, fs_k - 1.5), color=tc, alpha=0.88, family="JetBrains Mono")
    # Highlight EMA=0.90 Death Valley column
    rect = Rectangle((0.5, -0.5), 1.0, len(vics), fill=False, edgecolor=C["red"], linewidth=1.8, linestyle="--", zorder=5)
    ax.add_patch(rect)
    ax.text(1.0, len(vics) - 0.62, "DEATH VALLEY", ha="center", va="top", fontsize=max(4.8, fs_k - 1.6), color=C["red"], fontweight=700, alpha=0.9)
    ax.set_xticks(range(len(emas)))
    ax.set_xticklabels([f"{e:g}" for e in emas], fontsize=fs_k)
    ax.set_yticks(range(len(vics)))
    ax.set_yticklabels([f"{v:g}" for v in vics], fontsize=fs_k)
    ax.set_xlabel("EMA Target Decay", fontsize=fs_l)
    ax.set_ylabel(r"$\lambda_{\mathrm{VICReg}}$", fontsize=fs_l)
    ax.set_title(r"(b) $\lambda_{\mathrm{VICReg}}\times$ EMA Phase Map", fontsize=fs_t, fontweight=600, loc="left", pad=10)
    ax.grid(False)

    # (c) Fake eRank / Fake Isotropy Trap scatter
    ax = axes[2]
    all_pts = []
    for r in s08["arc_clean"]:
        all_pts.append((r["erank"], r["beam24_exact_pct"], r["mean_std"], "Clean", r["tag"]))
    for r in s08["arc_bg_noise_035"]:
        all_pts.append((r["erank"], r["beam24_exact_pct"], r["mean_std"], "Noisy", r["tag"]))
    for r in s02["results"]:
        all_pts.append((r["erank"], r["beam24_exact_pct"], r["mean_std"], "Phase", f"v{r['lambda_vicreg']}_e{r['ema_decay']}"))

    ers = np.array([p[0] for p in all_pts])
    bms = np.array([p[1] for p in all_pts])
    stds = np.array([p[2] for p in all_pts])
    dead = stds < 0.01
    ax.scatter(ers[~dead], bms[~dead], s=38 if not is_print else 18, c=C["blue"], alpha=0.82, edgecolor=C["paper"], linewidth=0.6, label=r"Active ($\mathrm{std}\geq 0.01$)", zorder=3)
    ax.scatter(ers[dead], bms[dead], s=68 if not is_print else 28, c=C["red"], marker="X", edgecolor=C["paper"], linewidth=0.5, label=r"Collapsed ($\mathrm{std}<0.01$)", zorder=4)
    # Annotate worst fake-eRank traps explicitly
    ax.annotate("VICReg no-EMA\n(noisy: eRank 68.9,\nstd 0.0002)", xy=(68.87, 3.8), xytext=(41.5, 36),
                arrowprops=dict(arrowstyle="->", color=C["red"], lw=0.9), fontsize=fs_k - 0.7, color=C["red"], fontweight=600)
    ax.annotate("Unreg no-EMA\n(eRank 56.7–59.6,\nL1 0.0004)", xy=(56.66, 0.0), xytext=(22.0, 20),
                arrowprops=dict(arrowstyle="->", color=C["red"], lw=0.9), fontsize=fs_k - 0.7, color=C["red"])
    ax.annotate("SIGReg+EMA\n(genuine eRank 55.8)", xy=(55.76, 95.0), xytext=(30.0, 99),
                arrowprops=dict(arrowstyle="->", color=C["green"], lw=0.9), fontsize=fs_k - 0.7, color=C["green"], fontweight=600)
    ax.set_xlim(0, 76)
    ax.set_ylim(-6, 115)
    ax.set_xlabel("Effective Rank (eRank)", fontsize=fs_l)
    ax.set_ylabel("Beam-24 Exact Solve (%)", fontsize=fs_l)
    ax.set_title("(c) The Fake eRank / Isotropy Trap", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 0.5, loc="upper left", bbox_to_anchor=(0.0, 0.80))

    _save_pair(fig, "fig5_s08_s02_sigreg_and_phase_map", "card_latent_sigreg_phase.png", is_print)


# ---------------------------------------------------------------------------
# Figure 6: S-01 Linear State Readability + Alpha-Task Erosion + WaveD-1 Policy Anchor Proof
# ---------------------------------------------------------------------------
def render_fig6(is_print: bool = False) -> None:
    s01_2048 = _load("sweep_S01_2048_probes.json")["results"]
    s01_brk = _load("sweep_S01_breakout_probes.json")["results"]
    waved = _load("sweep_fair_flowdiff_and_readout.json")["readout_head_breakout"]

    apply_style(is_print)
    fs_t, fs_l, fs_k = (8.0, 6.8, 6.0) if is_print else (11.2, 9.4, 8.3)
    figsize = (7.2, 2.75) if is_print else (15.0, 5.4)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 180, gridspec_kw={"width_ratios": [1.05, 1.05, 1.12]})
    fig.subplots_adjust(left=0.055, right=0.975, top=0.77 if not is_print else 0.84, bottom=0.19, wspace=0.40)

    if not is_print:
        fig.suptitle(r"Inside Latent Space: Readability Laws, $\alpha_{\mathrm{task}}$ Trade-off & Policy-Prior Anchoring", fontsize=14.0, fontweight=600, x=0.055, y=0.965, ha="left")
        fig.text(0.055, 0.908, "Frozen-encoder Ridge probes (500 unseen states) on 2048 & Breakout + WaveD-1 36× mechanism isolation (40 unseen Breakout eps)", fontsize=9.3, color=C["gray_dark"])

    # (a) Linear readability R^2 across alpha_task on 2048
    ax = axes[0]
    a_rows = sorted([r for r in s01_2048 if r["tag"].startswith("alpha_")], key=lambda r: r["alpha"])
    al = [r["alpha"] for r in a_rows]
    r2_empty = [r["probe_r2_empty"] for r in a_rows]
    r2_sum = [r["probe_r2_sumlog"] for r in a_rows]
    r2_max = [r["probe_r2_maxlog"] for r in a_rows]
    erank = [r["erank"] for r in a_rows]
    ax.plot(al, r2_empty, marker="o", lw=2.0, color=C["blue"], label="empty_cells $R^2$")
    ax.plot(al, r2_sum, marker="s", lw=1.8, color=C["green"], label="sum_log2 $R^2$")
    ax.plot(al, r2_max, marker="^", lw=2.2, color=C["red"], label="max_tile_log2 $R^2$")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C["rule"])
    ax2.plot(al, erank, linestyle="--", marker="d", lw=1.5, color=C["plum"], alpha=0.85, label="eRank (right)")
    ax2.set_ylabel("Effective Rank (eRank)", fontsize=fs_l - 0.5, color=C["plum"])
    ax2.tick_params(axis="y", colors=C["plum"], labelsize=fs_k)
    ax2.set_ylim(38, 96)
    ax2.grid(False)
    ax.set_xlabel(r"Task-Head Gradient Weight $\alpha_{\mathrm{task}}$", fontsize=fs_l)
    ax.set_ylabel(r"Linear Probe $R^2$ (held-out)", fontsize=fs_l)
    ax.set_ylim(0.46, 1.03)
    ax.set_title(r"(a) 2048: $\alpha_{\mathrm{task}}\uparrow$ Erodes State Fidelity", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=fs_k - 1.1, loc="lower center", ncol=2, bbox_to_anchor=(0.50, 0.01))

    # (b) Spatial granularity & latent capacity probes (Breakout)
    ax = axes[1]
    side_map = {r["side"]: r for r in s01_brk if r["tag"].startswith("side_") or r["tag"] == "alpha_0.20"}
    sides = [1, 4, 8, 16]
    xs = np.arange(len(sides))
    ax.plot(xs, [side_map[s]["probe_r2_paddle_x"] for s in sides], marker="o", lw=2.0, color=C["green"], label="paddle_x $R^2$")
    ax.plot(xs, [side_map[s]["probe_r2_ball_x"] for s in sides], marker="s", lw=2.0, color=C["blue"], label="ball_x $R^2$")
    ax.plot(xs, [side_map[s]["probe_r2_ball_y"] for s in sides], marker="^", lw=2.0, color=C["orange"], label="ball_y $R^2$")
    dim_64 = next(r for r in s01_brk if r["tag"] == "dim_64_a0.2")
    ax.scatter([2.0], [dim_64["probe_r2_ball_y"]], s=65 if not is_print else 28, c=C["red"], marker="X", zorder=5, label="ball_y @ D=64 (kurt 10.0)")
    ax.annotate("D=64 bottleneck\n0.282", xy=(2.0, dim_64["probe_r2_ball_y"]), xytext=(1.42, 0.41),
                arrowprops=dict(arrowstyle="->", color=C["red"], lw=0.9), fontsize=fs_k - 0.7, color=C["red"], fontweight=600,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFFFF", edgecolor="none", alpha=0.88))
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{s}×{s}" for s in sides], fontsize=fs_k)
    ax.set_xlabel("Spatial Token Grid Side (S×S)", fontsize=fs_l)
    ax.set_ylabel(r"Linear Probe $R^2$ (Breakout)", fontsize=fs_l)
    ax.set_ylim(0.18, 1.06)
    ax.set_title("(b) Breakout: Grid & Capacity Limits", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.0, loc="lower left", bbox_to_anchor=(0.01, 0.01))

    # (c) WaveD-1 Mechanism Isolation: Readout Pool vs Policy-Prior Anchoring (36x gap!)
    ax = axes[2]
    labels = ["Flex\n2×2 pool", "Flex\n4×4+GN", "Flex\n8×8+GN", "MicroJEPA\n4×4+GN"]
    pol_sc = [waved[0]["pol1"]["score_mean"], waved[1]["pol1"]["score_mean"], waved[2]["pol1"]["score_mean"], waved[3]["pol1"]["score_mean"]]
    nopol_sc = [waved[0]["expectimax_d2"]["score_mean"], waved[1]["expectimax_d2"]["score_mean"], waved[2]["expectimax_d2"]["score_mean"], waved[3]["expectimax_nopol_d2"]["score_mean"]]
    withpol_sc = [None, None, None, waved[3]["expectimax_with_pol_d2"]["score_mean"]]
    xw = np.arange(len(labels))
    bw = 0.28
    b1 = ax.bar(xw - bw, pol_sc, width=bw, color=C["blue"], label="Pol-1", zorder=3)
    b2 = ax.bar(xw, nopol_sc, width=bw, color=C["red"], alpha=0.88, label="Pure Imagine d=2 (no pol)", zorder=3)
    b3 = ax.bar([3 + bw], [withpol_sc[3]], width=bw, color=C["green"], label="Expectimax d=2 (+pol prior)", zorder=3)
    for rect in list(b1) + list(b2) + list(b3):
        v = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.45, f"{v:.1f}", ha="center", va="bottom", fontsize=fs_k - 0.7, family="JetBrains Mono", color=C["ink2"])
    ax.annotate("36× drop\n(no pol!)", xy=(3.0, 1.5), xytext=(2.02, 7.6),
                arrowprops=dict(arrowstyle="->", color=C["red"], lw=1.0), fontsize=fs_k - 0.6, color=C["red"], fontweight=600,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=C["rule"], lw=0.6, alpha=0.95))
    ax.set_xticks(xw)
    ax.set_xticklabels(labels, fontsize=fs_k - 0.2)
    ax.set_ylim(0, 22.8)
    ax.set_ylabel("Closed-Loop Score (40 eps)", fontsize=fs_l)
    ax.set_title("(c) True Root Cause: Policy-Prior Anchoring", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 0.9, loc="upper left")
    ax.grid(axis="x", visible=False)

    _save_pair(fig, "fig6_s01_latent_probes_duality", "card_latent_probes_duality.png", is_print)


# ---------------------------------------------------------------------------
# Figure 7: S-03 Stochastic WTA K=3 Ensemble + S-05 / WaveD-2 MiniCraft3D POMDP
# ---------------------------------------------------------------------------
def render_fig7(is_print: bool = False) -> None:
    s03 = _load("sweep_S03_stochastic_2048.json")
    s05 = _load("sweep_S05_pomdp_minicraft.json")["results"]
    wd2 = _load("sweep_fair_flowdiff_and_readout.json")["gru_horizon_minicraft"]

    apply_style(is_print)
    fs_t, fs_l, fs_k = (8.0, 6.8, 6.0) if is_print else (11.2, 9.4, 8.3)
    figsize = (7.2, 2.75) if is_print else (15.0, 5.4)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 180, gridspec_kw={"width_ratios": [1.08, 0.95, 1.15]})
    fig.subplots_adjust(left=0.055, right=0.975, top=0.78 if not is_print else 0.85, bottom=0.20, wspace=0.28)

    if not is_print:
        fig.suptitle("Stochastic Dynamics & 3D POMDP Memory: WTA Ensemble (2048) and Recurrent GRU (MiniCraft3D)", fontsize=14.0, fontweight=600, x=0.055, y=0.965, ha="left")
        fig.text(0.055, 0.908, "Batched K=3 WTA latent ensemble on stochastic 2048 (15 seeds) + strictly no-minimap MiniCraft3D (30 unseen eps) — S-03, S-05 & WaveD-2", fontsize=9.3, color=C["gray_dark"])

    # (a) S-03 2048 scores across d=2,3,4
    ax = axes[0]
    depths = [2, 3, 4]
    xd = np.array(depths)
    style_map = {
        "deterministic_beam": ("Det. Beam", C["gray"], "--", "o"),
        "wta_ens_k3_avg": ("WTA K=3 avg", C["blue"], "-", "s"),
        "wta_ens_k3_pess_b2": (r"WTA pess ($\beta=2$)", C["plum"], "-", "^"),
        "wta_ens_k3_pess_b5": (r"WTA pess ($\beta=5$)", C["orange"], ":", "d"),
        "base_expectimax_pol": ("Base +pol prior", C["green"], "-", "P"),
    }
    for r in s03["results"]:
        lbl, col, ls, mk = style_map.get(r["tag"], (r["tag"], C["ink"], "-", "o"))
        ys = [r[f"d{d}"]["avg_score"] for d in depths]
        ax.plot(xd, ys, color=col, linestyle=ls, marker=mk, lw=2.0, markersize=6 if not is_print else 4, label=lbl)
    ax.set_xticks(depths)
    ax.set_xticklabels(["d=2", "d=3", "d=4"], fontsize=fs_k)
    ax.set_xlabel("Planning Horizon Depth", fontsize=fs_l)
    ax.set_ylabel("2048 Avg Score (15 unseen)", fontsize=fs_l)
    ax.set_title("(a) Stochastic 2048: WTA K=3 vs. Det.", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 0.9, loc="best")

    # (b) S-03 1-step Latent L1 Error Reduction & Calibration Summary
    ax = axes[1]
    err_labels = ["Det.\n1-Head", "WTA K=3\nMean", "WTA K=3\nOracle min"]
    err_vals = [s03["det_l1"], s03["ens_mean_l1"], s03["oracle_wta_min_l1"]]
    cols = [C["gray"], C["blue"], C["green"]]
    xe = np.arange(3)
    bars = ax.bar(xe, err_vals, width=0.56, color=cols, zorder=3)
    for b in bars:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0025, f"{v:.4f}", ha="center", va="bottom", fontsize=fs_k - 0.2, family="JetBrains Mono", color=C["ink2"])
    ax.set_xticks(xe)
    ax.set_xticklabels(err_labels, fontsize=fs_k)
    ax.set_ylim(0, max(err_vals) * 1.28)
    ax.set_ylabel("Held-Out 1-Step Latent L1", fontsize=fs_l)
    ax.set_title("(b) Error & Uncertainty Calibration", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    r_val = s03["uncertainty_error_pearson_r"]
    ax.text(0.5, 0.87, f"Spread vs Error\nPearson r = {r_val:.3f}", transform=ax.transAxes, ha="center", va="center",
            fontsize=fs_k + 0.1, fontweight=600, color=C["plum"],
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F1FD", edgecolor=C["plum"], lw=0.8))
    ax.grid(axis="x", visible=False)

    # (c) S-05 + WaveD-2 MiniCraft3D (no minimap)
    ax = axes[2]
    s05_map = {r["tag"]: r for r in s05}
    wd2_map = {r["tag"]: r for r in wd2}
    mc_rows = [
        ("Single\nn=1", s05_map["single_frame_n1"]["mean_score"], s05_map["single_frame_n1"]["mean_mined"], C["gray"]),
        ("Stack\nn=2", s05_map["framestack_n2"]["mean_score"], s05_map["framestack_n2"]["mean_mined"], C["gray"]),
        ("Stack\nn=4", s05_map["framestack_n4"]["mean_score"], s05_map["framestack_n4"]["mean_mined"], C["orange"]),
        ("Stack\nn=8", wd2_map["framestack_n8"]["mean_score"], wd2_map["framestack_n8"]["mean_mined"], C["orange"]),
        ("GRU\nn=4", wd2_map["gru_recurrent_n4"]["mean_score"], wd2_map["gru_recurrent_n4"]["mean_mined"], C["green"]),
        ("GRU\nn=8", wd2_map["gru_recurrent_n8"]["mean_score"], wd2_map["gru_recurrent_n8"]["mean_mined"], C["blue"]),
        ("GRU\nn=12", wd2_map["gru_recurrent_n12"]["mean_score"], wd2_map["gru_recurrent_n12"]["mean_mined"], C["red"]),
    ]
    xm = np.arange(len(mc_rows))
    ys = [r[1] for r in mc_rows]
    ms = [r[2] for r in mc_rows]
    cs = [r[3] for r in mc_rows]
    bars = ax.bar(xm, ys, width=0.62, color=cs, alpha=0.90, zorder=3)
    ax.axhline(0.0, color=C["ink2"], lw=0.8, zorder=2)
    for b, m_cnt in zip(bars, ms):
        v = b.get_height()
        yo = v + 0.25 if v >= 0 else v - 0.35
        va = "bottom" if v >= 0 else "top"
        ax.text(b.get_x() + b.get_width() / 2, yo, f"{v:+.1f}\n({m_cnt:.1f})", ha="center", va=va, fontsize=fs_k - 1.1, family="JetBrains Mono", color=C["ink2"])
    ax.set_xticks(xm)
    ax.set_xticklabels([r[0] for r in mc_rows], fontsize=fs_k - 0.4)
    ax.set_ylim(-6.2, 4.4)
    ax.set_ylabel("Mean Score  (avg ore mined)", fontsize=fs_l)
    ax.set_title("(c) MiniCraft3D No-Minimap POMDP", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.grid(axis="x", visible=False)

    _save_pair(fig, "fig7_s03_s05_stochastic_pomdp", "card_latent_stoch_pomdp.png", is_print)


# ---------------------------------------------------------------------------
# Figure 8: S-07 Pretrain->SFT->RL + Reward Hacking + S-00/S-00b Optim Reversal
# ---------------------------------------------------------------------------
def render_fig8(is_print: bool = False) -> None:
    s07 = _load("sweep_S07_pretrain_sft_rl.json")
    s00 = _load("sweep_S00_micro_lr_optim.json")["results_sorted"]
    s00_2048 = _load("sweep_S00_s2_2048.json")["results"]
    s00_games = _load("sweep_S00_s2_games.json")["results"]
    s00b_n = _load("sweep_S00b_macro_normalized_verify.json")["results"]

    apply_style(is_print)
    fs_t, fs_l, fs_k = (8.0, 6.8, 6.0) if is_print else (11.2, 9.4, 8.3)
    figsize = (7.4, 2.75) if is_print else (15.6, 5.45)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 180, gridspec_kw={"width_ratios": [0.95, 1.0, 1.25]})
    fig.subplots_adjust(left=0.050, right=0.975, top=0.77 if not is_print else 0.84, bottom=0.19, wspace=0.52)

    if not is_print:
        fig.suptitle(r"Paradigm Transfer: Pretrain $\rightarrow$ SFT $\rightarrow$ RL, Reward Hacking & The Optimization Reversal", fontsize=14.0, fontweight=600, x=0.055, y=0.965, ha="left")
        fig.text(0.055, 0.908, "Does LLM post-training transfer to JEPA? Plus Macro 321M (1,454 clips) & Micro LR/Warmup/WD gains (sweeps S-07, S-00, S-00-s2, S-00b)", fontsize=9.3, color=C["gray_dark"])

    # (a) S-07 Stage Ladder on Breakout
    ax = axes[0]
    st_map = {r["stage"]: r for r in s07["breakout_stages"]}
    picks = [
        ("A_scratch_bc_no_dynamics", "Scratch BC\n(no dyn)", C["gray"]),
        ("B_pretrain_then_sft_pol1", "Pretrain+SFT\nPol-1", C["blue_soft"]),
        ("B_pretrain_then_sft_expectimax", "Pre+SFT\nExpect.", C["blue"]),
        ("C_online_dagger_r1_expectimax", "DAgger r1\n(unfiltered)", C["orange"]),
        ("C_online_dagger_r2_expectimax", "DAgger r2\n(unfiltered)", C["orange"]),
    ]
    xs = np.arange(len(picks))
    ys = [st_map[k]["score_mean"] for k, _, _ in picks]
    es = [st_map[k]["score_ci95"] for k, _, _ in picks]
    cs = [c for _, _, c in picks]
    bars = ax.bar(xs, ys, width=0.60, color=cs, yerr=es, capsize=2.8 if not is_print else 1.8, error_kw={"ecolor": C["ink2"], "lw": 0.9}, zorder=3)
    for b, v, e in zip(bars, ys, es):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=fs_k - 0.6, family="JetBrains Mono", color=C["ink2"])
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _ in picks], fontsize=fs_k - 0.6)
    ax.set_ylim(0, 23.0)
    ax.set_ylabel("Breakout Score (40 eps, 95% CI)", fontsize=fs_l)
    ax.set_title("(a) Stage Ladder (Sokoban Pol-1: 60%)", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.grid(axis="x", visible=False)

    # (b) Reward Hacking Curve: Real vs Imagined Return across H=1,2,3,5
    ax = axes[1]
    rh = s07["reward_hacking_curve"]
    hs = sorted(set(r["imagination_H"] for r in rh))
    un = {r["imagination_H"]: r for r in rh if not r["real_anchor_bc"]}
    an = {r["imagination_H"]: r for r in rh if r["real_anchor_bc"]}
    ax.plot(hs, [an[h]["real_env_score"] for h in hs], marker="o", lw=2.3, color=C["green"], label="Real Score (BC-anchored)")
    ax.plot(hs, [un[h]["real_env_score"] for h in hs], marker="X", lw=2.3, color=C["red"], label="Real Score (Unanchored)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C["rule"])
    ax2.plot(hs, [un[h]["imagined_return_symlog_end"] for h in hs], marker="^", ls="--", lw=1.4, color=C["orange"], label="Imagined Ret (unanch., R)")
    ax2.set_ylabel("Imagined Symlog Return", fontsize=fs_l - 0.5, color=C["orange"])
    ax2.tick_params(axis="y", colors=C["orange"], labelsize=fs_k)
    ax2.set_ylim(0.82, 1.05)
    ax2.grid(False)
    ax.annotate(r"H=3 hack!" + "\n" + r"imag 0.94$\uparrow$ / real 4.1$\downarrow$", xy=(3, 4.11), xytext=(1.42, 1.45),
                arrowprops=dict(arrowstyle="->", color=C["red"], lw=0.9), fontsize=fs_k - 0.5, color=C["red"], fontweight=600)
    ax.set_xticks(hs)
    ax.set_xlabel("Imagination Horizon H", fontsize=fs_l)
    ax.set_ylabel("Real Breakout Score", fontsize=fs_l)
    ax.set_ylim(0, 19.5)
    ax.set_title("(b) Dyna Reward-Hacking Curve", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=fs_k - 0.9, loc="upper left")

    # (c) Optimization Reversal Normalized Gain (%) — Old Default vs Tuned Recipe
    ax = axes[2]
    s00_old = next(r for r in s00 if r["tag"] == "baseline_lr4e4_wu0")
    s00_new = next(r for r in s00 if r["tag"] == "lr8e4_wu10")
    j_old = next(r for r in s00_2048 if r["tag"] == "old_lr4e4_wu0")
    j_new = next(r for r in s00_2048 if r["tag"] == "lr8e4_wu10_wd5e2")
    brk_old, brk_new = s00_games["breakout"][0], s00_games["breakout"][2]
    snk_old, snk_new = s00_games["snake"][0], s00_games["snake"][1]
    m_old, m_new = s00b_n[0]["domains"], s00b_n[1]["domains"]

    rows = [
        ("ARC-Ops Beam-24", s00_old["beam24_exact_pct"], s00_new["beam24_exact_pct"], f"{s00_old['beam24_exact_pct']:.1f}→{s00_new['beam24_exact_pct']:.1f}%"),
        ("2048 d=3 Score", j_old["d3"]["avg_score"], j_new["d3"]["avg_score"], f"{j_old['d3']['avg_score']:.0f}→{j_new['d3']['avg_score']:.0f}"),
        ("Breakout Pol-1", brk_old["pol1_score"], brk_new["pol1_score"], f"{brk_old['pol1_score']:.1f}→{brk_new['pol1_score']:.1f}"),
        ("Snake Exp. Apples", snk_old["mean_primary"], snk_new["mean_primary"], f"{snk_old['mean_primary']:.1f}→{snk_new['mean_primary']:.1f} (std 8.5×)"),
        ("Sokoban Pol-1*", 48.3, 60.0, "48.3→60.0%"),
        ("Macro LIBERO g3", m_old["robo"]["gain3_pct"], m_new["robo"]["gain3_pct"], f"+{m_old['robo']['gain3_pct']:.1f}→+{m_new['robo']['gain3_pct']:.1f}%"),
        ("Macro ViZDoom g3", m_old["gaming"]["gain3_pct"], m_new["gaming"]["gain3_pct"], f"+{m_old['gaming']['gain3_pct']:.1f}→+{m_new['gaming']['gain3_pct']:.1f}%"),
        ("Macro CUA IDM", m_old["cua"]["idm_acc_pct"], m_new["cua"]["idm_acc_pct"], f"{m_old['cua']['idm_acc_pct']:.1f}→{m_new['cua']['idm_acc_pct']:.1f}%"),
    ]
    rel_gain = [100.0 * (new - old) / max(1e-6, abs(old)) for _, old, new, _ in rows]
    yr = np.arange(len(rows))[::-1]
    cols = [C["blue"] if g >= 0 else C["red"] for g in rel_gain]
    bars = ax.barh(yr, rel_gain, height=0.58, color=cols, alpha=0.90, zorder=3)
    ax.axvline(0, color=C["ink2"], lw=0.8)
    for b, g, (_, _, _, txt) in zip(bars, rel_gain, rows):
        ax.text(max(0, g) + 1.5, b.get_y() + b.get_height() / 2, f"+{g:.1f}%  ({txt})", va="center", ha="left", fontsize=fs_k - 0.9, family="JetBrains Mono", color=C["ink2"])
    ax.set_yticks(yr)
    ax.set_yticklabels([r[0] for r in rows], fontsize=fs_k - 0.4)
    ax.set_xlim(-4, max(rel_gain) + 46)
    ax.set_xlabel("Relative Gain from LR/WU/WD Tuning (%)", fontsize=fs_l)
    ax.set_title("(c) Old Default vs. Tuned LR/WU/WD", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.grid(axis="y", visible=False)

    _save_pair(fig, "fig8_s07_pretrain_sft_rl_hacking", "card_latent_pretrain_rl.png", is_print)


# ---------------------------------------------------------------------------
# Figure 9: S-06 + WaveD-3 Fair Pareto + S-04 Search + L-02 Metric/LTT PR
# ---------------------------------------------------------------------------
def render_fig9(is_print: bool = False) -> None:
    s06 = _load("sweep_S06_qwen35_lora_pareto.json")
    s04 = _load("sweep_S04_L02_mcts_metrics.json")
    s00_2048 = _load("sweep_S00_s2_2048.json")["results"]
    wd3 = _load("sweep_fair_flowdiff_and_readout.json")["fair_flowdiff_2048"]
    vq_2048 = _load("showdown_2048_all.json")["vq_ar_depth2"]
    q_zs = _load("showdown_qwen35_multidomain.json")

    apply_style(is_print)
    fs_t, fs_l, fs_k = (8.0, 6.8, 6.0) if is_print else (11.2, 9.4, 8.3)
    figsize = (7.2, 2.75) if is_print else (15.0, 5.4)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 180, gridspec_kw={"width_ratios": [1.18, 1.05, 1.0]})
    fig.subplots_adjust(left=0.055, right=0.925, top=0.77 if not is_print else 0.84, bottom=0.19, wspace=0.30)

    if not is_print:
        fig.suptitle("Fair Multi-Paradigm Pareto & Search Geometry: LoRA-SFT VLM, Tuned FlowDiff & LTT-A* vs. MCTS", fontsize=14.0, fontweight=600, x=0.055, y=0.965, ha="left")
        fig.text(0.055, 0.908, "Exact same 2048 protocol (28k transitions, 15 unseen seeds) + S-04 ARC-Ops H=5 / Sokoban search + L-02 LTT cosine dedup PR (3,960 pairs)", fontsize=9.3, color=C["gray_dark"])

    # (a) Fair 2048 Accuracy-Latency Pareto (log ms vs avg_score)
    ax = axes[0]
    j_old = next(r for r in s00_2048 if r["tag"] == "old_lr4e4_wu0")
    j_new = next(r for r in s00_2048 if r["tag"] == "lr8e4_wu10_wd5e2")
    f_tuned = next(r for r in wd3 if r["tag"] == "flow_tuned_lr4e4")

    # Connect depth trajectories
    ax.plot([j_new["d1"]["ms_per_step"], j_new["d2"]["ms_per_step"], j_new["d3"]["ms_per_step"]],
            [j_new["d1"]["avg_score"], j_new["d2"]["avg_score"], j_new["d3"]["avg_score"]],
            color=C["blue"], lw=2.0, marker="o", markersize=6.5 if not is_print else 4, label="MicroJEPA (tuned)", zorder=4)
    ax.plot([j_old["d2"]["ms_per_step"], j_old["d3"]["ms_per_step"]],
            [j_old["d2"]["avg_score"], j_old["d3"]["avg_score"]],
            color=C["blue_soft"], lw=1.5, ls="--", marker="o", markersize=5 if not is_print else 3, label="MicroJEPA (old)", zorder=3)
    ax.plot([f_tuned["d2"]["ms_per_step"], f_tuned["d3"]["ms_per_step"]],
            [f_tuned["d2"]["avg_score"], f_tuned["d3"]["avg_score"]],
            color=C["orange"], lw=2.0, marker="s", markersize=6.5 if not is_print else 4, label="FlowDiff (tuned)", zorder=4)
    ax.scatter([vq_2048["move_ms"]], [vq_2048["avg_score"]], s=60 if not is_print else 26, color=C["gray"], marker="^", label="VQ-AR d=2", zorder=3)
    ax.scatter([q_zs["game_2048_zeroshot"]["move_ms"]], [q_zs["game_2048_zeroshot"]["avg_score"]], s=60 if not is_print else 26, color=C["gray_dark"], marker="D", label="Qwen3.5-2B ZS", zorder=3)
    ax.scatter([s06["game2048_lora_sft"]["ms_per_step"]], [s06["game2048_lora_sft"]["avg_score"]], s=66 if not is_print else 28, color=C["plum"], marker="D", label="Qwen3.5-2B LoRA*", zorder=4)

    ax.annotate("JEPA d=3\n5,243 @ 15.1ms", xy=(j_new["d3"]["ms_per_step"], j_new["d3"]["avg_score"]), xytext=(1.8, 5200),
                arrowprops=dict(arrowstyle="->", color=C["blue"], lw=0.9), fontsize=fs_k - 0.6, color=C["blue"], fontweight=600)
    ax.annotate(f"Flow d=2\n{f_tuned['d2']['avg_score']:.0f} @ {f_tuned['d2']['ms_per_step']:.0f}ms", xy=(f_tuned["d2"]["ms_per_step"], f_tuned["d2"]["avg_score"]), xytext=(16, 5880),
                arrowprops=dict(arrowstyle="->", color=C["orange"], lw=0.9), fontsize=fs_k - 0.6, color=C["orange"], fontweight=600)
    ax.annotate(f"Flow d=3\n{f_tuned['d3']['avg_score']:.0f} @ {f_tuned['d3']['ms_per_step']:.0f}ms", xy=(f_tuned["d3"]["ms_per_step"], f_tuned["d3"]["avg_score"]), xytext=(98, 4600),
                arrowprops=dict(arrowstyle="->", color=C["orange"], lw=0.9), fontsize=fs_k - 0.7, color=C["orange"])
    ax.set_xscale("log")
    ax.set_xlim(1.3, 460)
    ax.set_ylim(200, 6750)
    ax.set_xlabel("Latency per Move (ms, log scale)", fontsize=fs_l)
    ax.set_ylabel("2048 Avg Score (15 unseen)", fontsize=fs_l)
    ax.set_title("(a) 2048 Fair Speed–Score Pareto", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.1, loc="lower left", ncol=1)

    # (b) S-04 Search Architecture: ARC-Ops H=5 vs Sokoban
    ax = axes[1]
    arc_m = {r["tag"]: r for r in s04["s04_mcts_arc_h5"]}
    sok_m = {r["tag"]: r for r in s04["s04_mcts_sokoban"]}
    cats = ["Pol-1\n(21ms)", "Beam-24\n(flat)", "LTT-A*\n(batched)", "MCTS\n(seq.)"]
    arc_y = [0, arc_m["beam24_flat"]["arc_h5_pct"], arc_m["ltt_astar_b24"]["arc_h5_pct"], arc_m["mcts_n128_c1.5"]["arc_h5_pct"]]
    sok_y = [sok_m["pol1"]["sokoban_pct"], sok_m["beam24_d3"]["sokoban_pct"], sok_m["ltt_astar_d4"]["sokoban_pct"], sok_m["mcts_n192_c1.5"]["sokoban_pct"]]
    xc = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(xc[1:] - w / 2, arc_y[1:], width=w, color=C["blue"], label="ARC-Ops H=5", zorder=3)
    b2 = ax.bar(xc + w / 2, sok_y, width=w, color=C["green"], label="Sokoban 7×7", zorder=3)
    for rect in list(b1) + list(b2):
        v = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=fs_k - 1.1, family="JetBrains Mono", color=C["ink2"])
    ax.text(0 - w / 2, 2.0, "n/a", ha="center", va="bottom", fontsize=fs_k - 1.2, color=C["gray_dark"])
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=fs_k - 0.3)
    ax.set_ylim(0, 88)
    ax.set_ylabel("Solve Rate (%)", fontsize=fs_l)
    ax.set_title("(b) Batched LTT-A* vs. Seq. MCTS", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 0.5, loc="upper left")
    ax.grid(axis="x", visible=False)

    # (c) L-02 LTT Cosine Dedup Precision / Recall / FP Curve
    ax = axes[2]
    pr = s04["l02_ltt_precision_recall"]
    thrs = [r["dedup_cos"] for r in pr]
    rec = [r["recall"] for r in pr]
    prec = [r["precision"] for r in pr]
    fp = [r["fp_rate"] * 100.0 for r in pr]
    ax.plot(thrs, rec, marker="o", lw=2.0, color=C["blue"], label="Recall (exact dup)")
    ax.plot(thrs, prec, marker="s", lw=2.0, color=C["green"], label="Precision")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C["rule"])
    ax2.plot(thrs, fp, marker="^", ls="--", lw=1.6, color=C["red"], label="FP Rate % (R)")
    ax2.set_ylabel("False Positive Rate (%)", fontsize=fs_l - 0.5, color=C["red"])
    ax2.tick_params(axis="y", colors=C["red"], labelsize=fs_k)
    ax2.set_ylim(-0.4, 11.0)
    ax2.grid(False)
    ax.axvline(0.992, color=C["plum"], ls=":", lw=1.4, zorder=2)
    ax.annotate("Sweet spot\ncos=0.992\n(100% R / 0.35% FP)", xy=(0.992, 0.39), xytext=(0.966, 0.71),
                arrowprops=dict(arrowstyle="->", color=C["plum"], lw=0.9), fontsize=fs_k - 0.7, color=C["plum"], fontweight=600)
    ax.set_xlabel("LTT Cosine Dedup Threshold", fontsize=fs_l)
    ax.set_ylabel("Precision / Recall", fontsize=fs_l)
    ax.set_ylim(-0.04, 1.12)
    ax.set_title("(c) LTT Dedup Threshold vs. Ground Truth", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=fs_k - 0.9, loc="lower left", bbox_to_anchor=(0.01, 0.14))

    _save_pair(fig, "fig9_s06_s04_pareto_and_metrics", "card_latent_s06_s04.png", is_print)


def main() -> None:
    for fn in [render_fig5, render_fig6, render_fig7, render_fig8, render_fig9]:
        fn(is_print=False)
        fn(is_print=True)
        print(f"[Rendered] {fn.__name__} (editorial card + PDF/PNG)", flush=True)


if __name__ == "__main__":
    main()
