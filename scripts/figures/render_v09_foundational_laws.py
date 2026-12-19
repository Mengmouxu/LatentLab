"""Render 2 Publication-Grade Luminous Editorial Figures (`fig19`–`fig20`) for Wave H (v0.9):
Four Foundational, Placebo-Controlled & 3-Seed Laws of Latent World Models.

Outputs (lean asset layout — 1 web PNG card + 1 print PDF per figure, zero duplicate PNGs):
  - `assets/card_v09_placebo_and_metric_hijacking.png` + `assets/figures/fig19_v09_placebo_and_metric_hijacking.pdf`
  - `assets/card_v09_causal_ladder_and_object_slots.png` + `assets/figures/fig20_v09_causal_ladder_and_object_slots.pdf`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.render_latent_space_figures import C, apply_style


def _load(name: str) -> Dict:
    return json.loads((Path("benchmarks") / name).read_text())


def _ms(d: Dict) -> tuple[float, float]:
    return float(d["mean"]), float(d["std"])


# ---------------------------------------------------------------------------
# Figure 19: Law I (Placebo World Models & Runtime Foresight) + Law II (Nonlinear Variance Hijacking)
# ---------------------------------------------------------------------------
def render_fig19(is_print: bool = False) -> None:
    h01 = _load("v09_H01_placebo_world_model_and_trust_curve.json")
    h02 = _load("v09_H02_isotropy_metric_hijacking_and_mahalanobis.json")

    apply_style(is_print)
    fs_t, fs_l, fs_k = (7.6, 6.5, 5.4) if is_print else (10.3, 8.8, 7.6)
    figsize = (7.4, 2.95) if is_print else (15.8, 5.65)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 185, gridspec_kw={"width_ratios": [1.10, 0.96, 1.08]})
    fig.subplots_adjust(left=0.052, right=0.985, top=0.77 if not is_print else 0.85, bottom=0.22, wspace=0.25)

    if not is_print:
        fig.suptitle("Foundational Laws I & II: Placebo-Predictor Epistemology & Nonlinear Variance Hijacking (3 Seeds)", fontsize=13.5, fontweight=600, x=0.052, y=0.962, ha="left")
        fig.text(
            0.052,
            0.904,
            "Mean ± 1 SD across 3 independent training seeds (42, 123, 2026) under locked 16k-18k offline transition budgets on 4x H200",
            fontsize=8.9,
            color=C["gray_dark"],
        )

    # Panel (a): Law I-A — Placebo World Model Guillotine on ArticulatedLatch (25% Noisy Expert + 75% Play)
    ax = axes[0]
    lkeys = h01["lambdas"]
    xlabels = ["0\n(0 Prior)", "0.05", "0.25", "1.0", "4.0", "∞\n(Pure BC)"]
    xs = np.arange(len(lkeys))
    latch = h01["articulated_latch_suboptimal_mix"]

    series_a = [
        ("causal", "Causal Predictor f(z, a)", C["blue"], "-o", 2.2),
        ("placebo_action_deaf", "Placebo: Action-Deaf f(z, 0)", C["orange"], "--^", 1.5),
        ("placebo_identity", "Placebo: Identity (z' = z)", C["red"], "--s", 1.5),
        ("placebo_shuffled_action", "Placebo: Shuffled Action", C["gray_dark"], ":d", 1.4),
    ]
    for m_key, lbl, col, fmt, lw in series_a:
        means = np.array([_ms(latch[m_key]["sr_pct"][k])[0] for k in lkeys])
        stds = np.array([_ms(latch[m_key]["sr_pct"][k])[1] for k in lkeys])
        ax.plot(xs, means, fmt, color=col, lw=lw, markersize=4.5, label=lbl, zorder=4 if m_key == "causal" else 3)
        ax.fill_between(xs, np.clip(means - stds, 0, 100), np.clip(means + stds, 0, 100), color=col, alpha=0.11)

    ax.annotate(
        "92.2% vs 0.0% Placebos\n(+28.9 pts over Pure BC)",
        xy=(0.04, 91.5),
        xytext=(2.35, 36.0),
        arrowprops={"arrowstyle": "->", "color": C["blue"], "lw": 1.1},
        fontsize=fs_k - 0.9,
        color=C["blue"],
        fontweight=600,
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=fs_k - 0.5)
    ax.set_ylim(-4, 108)
    ax.set_xlabel(r"Policy-Prior Trust Coupling $\lambda_{\mathrm{prior}}$", fontsize=fs_l)
    ax.set_ylabel("Closed-Loop Solve Rate (%)", fontsize=fs_l)
    ax.set_title("(a) Law I-A: Placebo Test (Noisy Latch Mix)", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.1, loc="lower right")

    # Panel (b): Law I-B — 0-Shot Runtime Safety Foresight (Hazard Violation % on Push-T Central Obstacle)
    ax = axes[1]
    pt_haz = h01["pusht_camouflage_runtime_hazard"]
    conds_b = [
        ("Pure BC\n(H=0, Prior)", _ms(pt_haz["causal"]["hazard_violation_pct"]["inf_pure_bc"]), C["gray_dark"]),
        ("Identity\nPlacebo", _ms(pt_haz["placebo_identity"]["hazard_violation_pct"]["0.25"]), C["red"]),
        ("Action-Deaf\nPlacebo", _ms(pt_haz["placebo_action_deaf"]["hazard_violation_pct"]["0.25"]), C["orange"]),
        ("Causal JEPA\n+ Open-Jev", _ms(pt_haz["causal"]["hazard_violation_pct"]["0.25"]), C["green"]),
    ]
    xb = np.arange(len(conds_b))
    b_means = [c[1][0] for c in conds_b]
    b_stds = [c[1][1] for c in conds_b]
    b_cols = [c[2] for c in conds_b]
    bars_b = ax.bar(xb, b_means, width=0.52, yerr=b_stds, capsize=3.0, color=b_cols, zorder=3, error_kw={"lw": 0.9, "ecolor": C["ink2"]})
    for b, mv, sd, col in zip(bars_b, b_means, b_stds, b_cols):
        ax.text(
            b.get_x() + b.get_width() / 2,
            mv + sd + 2.0,
            f"{mv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=fs_k - 0.8,
            family="JetBrains Mono",
            color=col if mv == 0 else C["ink2"],
            fontweight=600,
        )
    ax.set_xticks(xb)
    ax.set_xticklabels([c[0] for c in conds_b], fontsize=fs_k - 0.5)
    ax.set_ylim(0, 74)
    ax.set_ylabel("Runtime Hazard Violation Rate (%)", fontsize=fs_l)
    ax.set_title("(b) Law I-B: 5-Step Foresight vs. Placebos", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.grid(axis="x", visible=False)

    # Panel (c): Law II — Nonlinear Variance Hijacking & Encoder Grounding Necessity across K=0..6
    ax = axes[2]
    ks = [str(k) for k in h02["distractor_counts"]]
    xk = np.array(h02["distractor_counts"])
    vh = h02["variance_hijacking_curves"]

    for key_e, lbl, col, ls in [
        ("hacali_subspace", "Encoder-Grounded HA-CALI (R²=0.54)", C["green"], "-o"),
        ("lewm_euclid", "LeWM SIGReg Euclid (R²→0.04)", C["red"], "--s"),
        ("dinov2_euclid", "Frozen DINOv2 Euclid (R²→-0.24)", C["orange"], "--^"),
        ("dinov2_causal_mahalanobis", "DINOv2 + Post-Hoc Linear W", C["plum"], ":D"),
    ]:
        ys = np.array([_ms(vh[key_e][k]["task_energy_share_pct"])[0] for k in ks])
        es = np.array([_ms(vh[key_e][k]["task_energy_share_pct"])[1] for k in ks])
        ax.plot(xk, ys, ls, color=col, lw=1.9 if key_e == "hacali_subspace" else 1.5, markersize=4.5, label=lbl)
        ax.fill_between(xk, np.clip(ys - es, 0, 100), np.clip(ys + es, 0, 100), color=col, alpha=0.11)

    ax.set_xticks(xk)
    ax.set_ylim(10, 108)
    ax.set_xlabel("Same-Hue Distractor Count K", fontsize=fs_l)
    ax.set_ylabel("Controllable Task Energy Share (%)", fontsize=fs_l)
    ax.set_title("(c) Law II: Variance Hijacking (K=0 → 6)", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.2, loc="lower left")

    out = Path("assets/figures/fig19_v09_placebo_and_metric_hijacking.pdf") if is_print else Path("assets/card_v09_placebo_and_metric_hijacking.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 20: Law III (Causal Ladder & Receding-Horizon vs Residual Reuse) + Law IV (Representation Triad)
# ---------------------------------------------------------------------------
def render_fig20(is_print: bool = False) -> None:
    h03 = _load("v09_H03_pearl_causal_ladder_and_cf_abduction.json")
    h04 = _load("v09_H04_object_slot_jepa_and_compositional_ood.json")
    h34b = _load("v09_H03b_H04b_keypoint_moments_and_idm_cf.json")

    apply_style(is_print)
    fs_t, fs_l, fs_k = (7.6, 6.5, 5.4) if is_print else (10.3, 8.8, 7.6)
    figsize = (7.4, 2.95) if is_print else (15.8, 5.65)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 185, gridspec_kw={"width_ratios": [1.0, 1.04, 1.12]})
    fig.subplots_adjust(left=0.052, right=0.985, top=0.77 if not is_print else 0.85, bottom=0.22, wspace=0.25)

    if not is_print:
        fig.suptitle("Foundational Laws III & IV: Causal Confounding, Receding-Horizon MPC & The Representation Triad (3 Seeds)", fontsize=13.3, fontweight=600, x=0.052, y=0.962, ha="left")
        fig.text(
            0.052,
            0.904,
            "3-seed evaluation of Do-JEPA interventional sensitivity, unseen crosswind/drag adaptation, and SpatialGrid vs. Slots vs. 2nd-Moment Keypoints",
            fontsize=8.8,
            color=C["gray_dark"],
        )

    # Panel (a): Law III-A — Confounding rho vs Interventional do(a) Sensitivity & Policy Confounder Leakage
    ax = axes[0]
    conf = h03["level2_confounding_sweep"]
    rho_keys = list(conf["factual_jepa"].keys())
    xr = np.array([float(k) for k in rho_keys])
    for mk, lbl, col, fmt in [
        ("interventional_do_jepa", r"Do-JEPA Predictor $\|\Delta z(\mathrm{do}(a))\|$", C["blue"], "-o"),
        ("factual_jepa", r"Factual JEPA $\|\Delta z(\mathrm{do}(a))\|$ (-38%)", C["red"], "--s"),
    ]:
        ys = np.array([_ms(conf[mk][rk]["do_action_sensitivity"])[0] for rk in rho_keys])
        es = np.array([_ms(conf[mk][rk]["do_action_sensitivity"])[1] for rk in rho_keys])
        ax.plot(xr, ys, fmt, color=col, lw=2.0, markersize=4.8, label=lbl)
        ax.fill_between(xr, np.clip(ys - es, 0, 100), np.clip(ys + es, 0, 100), color=col, alpha=0.11)

    sr_leak = np.array([_ms(conf["interventional_do_jepa"][rk]["anti_habitual_sr_pct"])[0] for rk in rho_keys])
    ax.plot(xr, sr_leak, ":^", color=C["orange"], lw=1.7, markersize=4.5, label="Anti-Habit SR % (Encoder Cue Leak)")

    ax.set_ylim(-2, 116)
    ax.set_xlabel(r"Observational Confounder Correlation $\rho$", fontsize=fs_l)
    ax.set_ylabel("do(a) Sensitivity / Anti-Habit SR (%)", fontsize=fs_l)
    ax.set_title("(a) Law III-A: Dynamics vs. Encoder Confounding", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.1, loc="upper left")

    # Panel (b): Law III-B — Unseen Physics Shifts: Receding-Horizon MPC vs Pure BC & Spatial Residual Trap
    ax = axes[1]
    cf = h03["level3_counterfactual_physics_shift"]
    p_keys = ["nominal_g1.0", "heavy_drag_g0.38", "crosswind_drift", "ice_slip_plus_wind"]
    p_lbls = ["Nominal\n(In-Dist)", "Heavy Drag\n(0.38x Gain)", "Crosswind\n+ Slope", "Ice 1.75x\n+ Wind"]
    xp = np.arange(len(p_keys))
    wb = 0.25
    for off, cm, lbl, col in [
        (-wb, "pure_bc", "Pure Reactive BC (H=0)", C["gray"]),
        (0.0, "cf_abduction_jepa", "Spatial-Token Residual (Trap)", C["orange"]),
        (wb, "nominal_cem", "Receding-Horizon JEPA CEM", C["blue"]),
    ]:
        ms_v = [_ms(cf[cm][pk]["sr_pct"])[0] for pk in p_keys]
        sd_v = [_ms(cf[cm][pk]["sr_pct"])[1] for pk in p_keys]
        bars = ax.bar(xp + off, ms_v, width=wb, yerr=sd_v, capsize=2.2, color=col, label=lbl, zorder=3, error_kw={"lw": 0.85, "ecolor": C["ink2"]})
        for b, v, sd in zip(bars, ms_v, sd_v):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + sd + 1.8,
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=fs_k - 1.6,
                family="JetBrains Mono",
                color=col if cm == "nominal_cem" else C["ink2"],
                fontweight=600 if cm == "nominal_cem" else 500,
            )
    ax.set_xticks(xp)
    ax.set_xticklabels(p_lbls, fontsize=fs_k - 0.6)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Zero-Shot Closed-Loop SR (%)", fontsize=fs_l)
    ax.set_title("(b) Law III-B: 2.6x Crosswind MPC vs. BC", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.1, loc="upper right")
    ax.grid(axis="x", visible=False)

    # Panel (c): Law IV — The Representation No-Free-Lunch Triad (8x8 Grid vs Unsup Slots vs 2nd-Moment Keypoints)
    ax = axes[2]
    gr = h04["granular_sweep_compositional_ood"]
    kp = h34b["h04b_keypoint_second_moment_jepa"]
    cats_c = [
        "Push-T Angle R²\n(×100 Scale)",
        "Push-T Camouf.\n(Contact SR %)",
        "Granular N=8\n(Bin Cov %)",
        "Granular N=12\n(0-Shot OOD %)",
    ]
    xc = np.arange(len(cats_c))
    wc = 0.25

    # Clip negative R^2 at -25 for clean visual bar Comparison while labeling exact R^2 value!
    r2_grid_raw = _ms(kp["pusht_camouflage_theta_sincos_r2"]["spatial_grid_8x8_pooled"])[0]
    r2_slot_raw = _ms(h04["pusht_camouflage_se2_orientation"]["temporal_causal_slot_jepa"]["theta_sincos_r2"])[0]
    r2_kp_raw = _ms(kp["pusht_camouflage_theta_sincos_r2"]["keypoint_second_moment_16x16"])[0]

    grid_vals = [
        max(-18.0, r2_grid_raw * 100.0),
        _ms(h04["pusht_camouflage_se2_orientation"]["spatial_grid_hjepa"]["sr_pct"])[0],
        _ms(gr["spatial_grid_hjepa"]["n8_indist_d4"]["bin_coverage_pct"])[0],
        _ms(gr["spatial_grid_hjepa"]["n12_crowded_ood_d6"]["bin_coverage_pct"])[0],
    ]
    slot_vals = [
        max(-18.0, r2_slot_raw * 100.0),
        _ms(h04["pusht_camouflage_se2_orientation"]["temporal_causal_slot_jepa"]["sr_pct"])[0],
        _ms(gr["naive_frame_slot_jepa"]["n8_indist_d4"]["bin_coverage_pct"])[0],
        _ms(gr["naive_frame_slot_jepa"]["n12_crowded_ood_d6"]["bin_coverage_pct"])[0],
    ]
    kp_vals = [
        r2_kp_raw * 100.0,
        _ms(kp["pusht_camouflage_sr_pct"]["keypoint_second_moment_16x16"])[0],
        _ms(kp["granular_n8_bin_coverage_pct"])[0],
        _ms(kp["granular_n12_ood_bin_coverage_pct"])[0],
    ]

    ax.axhline(0.0, color=C["gray"], lw=0.8, zorder=2)
    b1 = ax.bar(xc - wc, grid_vals, width=wc, color=C["blue"], label="8x8 Dense SpatialGrid H-JEPA", zorder=3)
    b2 = ax.bar(xc, slot_vals, width=wc, color=C["orange"], label="Unsup. Slot-Attention (18k)", zorder=3)
    b3 = ax.bar(xc + wc, kp_vals, width=wc, color=C["green"], label="16x16 Keypoint + 2nd-Moment", zorder=3)

    raw_lbls = [
        [f"{r2_grid_raw:.2f}", f"{grid_vals[1]:.0f}%", f"{grid_vals[2]:.0f}%", f"{grid_vals[3]:.0f}%"],
        [f"{r2_slot_raw:.2f}", f"{slot_vals[1]:.0f}%", f"{slot_vals[2]:.0f}%", f"{slot_vals[3]:.0f}%"],
        [f"+{r2_kp_raw:.2f}", f"{kp_vals[1]:.0f}%", f"{kp_vals[2]:.0f}%", f"{kp_vals[3]:.0f}%"],
    ]
    for bars, lbl_row, col in [(b1, raw_lbls[0], C["blue"]), (b2, raw_lbls[1], C["orange"]), (b3, raw_lbls[2], C["green"])]:
        for idx_b, (b, txt) in enumerate(zip(bars, lbl_row)):
            v = b.get_height()
            ypos = v + 2.0 if v >= 0 else v - 2.5
            va = "bottom" if v >= 0 else "top"
            ax.text(
                b.get_x() + b.get_width() / 2,
                ypos,
                txt,
                ha="center",
                va=va,
                fontsize=fs_k - 1.55,
                family="JetBrains Mono",
                color=col if (idx_b == 0 and col == C["green"]) or (idx_b == 1 and col == C["blue"]) else C["ink2"],
                fontweight=600 if (idx_b == 0 and col == C["green"]) or (idx_b == 1 and col == C["blue"]) else 500,
            )

    ax.set_xticks(xc)
    ax.set_xticklabels(cats_c, fontsize=fs_k - 0.65)
    ax.set_ylim(-29, 92)
    ax.set_ylabel("Probe R² (×100) / Control Rate (%)", fontsize=fs_l)
    ax.set_title("(c) Law IV: Spatial vs. Slot vs. Moment Triad", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.15, loc="upper right")
    ax.grid(axis="x", visible=False)

    out = Path("assets/figures/fig20_v09_causal_ladder_and_object_slots.pdf") if is_print else Path("assets/card_v09_causal_ladder_and_object_slots.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    render_fig19(is_print=False)
    render_fig19(is_print=True)
    render_fig20(is_print=False)
    render_fig20(is_print=True)
    print("Rendered fig19 & fig20 (PNG cards + vector PDFs)")


if __name__ == "__main__":
    main()
