"""Render 3 Publication-Grade Luminous Editorial Figures (fig10–fig12) for Wave E (v0.5):
Community Real-Scenario JEPA Probes & 3-Axis Data-Mix Science.

Matches LatentLab's Epoch AI / Wenhao Chai light editorial aesthetic (#FFFFFF paper, Hanken Grotesk
+ JetBrains Mono, #1A73E8 Cobalt, #188038 Forest, #E37400 Ochre, #C5221F Crimson, #6E56CF Plum).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np

from latentlab.envs import DrivingOccluderEnv, PushTContactEnv, StatefulGUICUAEnv, TwoRoomWallEnv
from scripts.figures.render_latent_space_figures import C, _save_pair, apply_style


def _load(name: str) -> Dict:
    return json.loads((Path("benchmarks") / name).read_text())


# ---------------------------------------------------------------------------
# Figure 10: 2026 Community Real-Scenario Probes (Push-T/CALI, GUI CUA, Driving VoE)
# ---------------------------------------------------------------------------
def render_fig10(is_print: bool = False) -> None:
    p01 = _load("v05_P01_pusht_tworoom_cali.json")
    p02 = _load("v05_P02_gui_cua_and_driving_voe.json")

    apply_style(is_print)
    fs_t, fs_l, fs_k = (8.0, 6.8, 5.9) if is_print else (11.1, 9.3, 8.2)
    figsize = (7.3, 2.8) if is_print else (15.4, 5.45)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 180, gridspec_kw={"width_ratios": [1.12, 1.12, 1.04]})
    fig.subplots_adjust(left=0.052, right=0.98, top=0.77 if not is_print else 0.84, bottom=0.20, wspace=0.28)

    if not is_print:
        fig.suptitle("Real-Scenario JEPA Probes: Moving Distractors (CALI), GUI Identity Shortcut & Bridge Occlusion VoE", fontsize=13.8, fontweight=600, x=0.052, y=0.965, ha="left")
        fig.text(0.052, 0.908, "Push-T continuous contact + 3 bouncing distractors, Stateful GUI CUA (96% static + Delete trap), and Driving bridge occlusion (sweeps P-01 & P-02)", fontsize=9.2, color=C["gray_dark"])

    # (a) Push-T: Clean vs Moving Distractors (Std SIGReg vs Zero-Privilege CALI)
    ax = axes[0]
    pt = {(r["env"], r["variant"]): r for r in p01["pusht_results"]}
    groups = [
        ("Clean\nStd", pt[("clean", "std_sigreg_ema")]),
        ("Clean\n+CALI", pt[("clean", "cali_subspace_jepa")]),
        ("3-Dist.\nStd", pt[("moving_distractors_3", "std_sigreg_ema")]),
        ("3-Dist.\n+CALI", pt[("moving_distractors_3", "cali_subspace_jepa")]),
    ]
    x = np.arange(len(groups))
    w = 0.26
    r2_blk = [max(0.0, g[1]["probe_r2_block_xy"]) * 100.0 for g in groups]
    tau_k = [max(0.0, g[1]["plan_rank_kendall_tau_full_z"]) * 100.0 for g in groups]
    sr_pol = [g[1]["cem_policy_anchored"]["sr_pct"] for g in groups]

    b1 = ax.bar(x - w, r2_blk, width=w, color=C["blue"], label=r"Block $xy$ $R^2$ (×100)", zorder=3)
    b2 = ax.bar(x, tau_k, width=w, color=C["plum"], label=r"Plan-Rank $\tau$ (×100)", zorder=3)
    b3 = ax.bar(x + w, sr_pol, width=w, color=C["green"], label="Policy-CEM SR (%)", zorder=3)
    for rect in list(b1) + list(b2) + list(b3):
        v = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=fs_k - 1.2, family="JetBrains Mono", color=C["ink2"])
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=fs_k)
    ax.set_ylim(0, 86)
    ax.set_ylabel("Score / Percentage (%)", fontsize=fs_l)
    ax.set_title("(a) Push-T: Distractor Hijack & CALI Fix", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 0.9, loc="upper right")
    ax.grid(axis="x", visible=False)

    # (b) Stateful GUI CUA (Identity Shortcut) + Two-Room Wall Trap
    ax = axes[1]
    gui = {(r["env"], r["variant"]): r for r in p02["stateful_gui_cua"]}
    tr = p01["tworoom_cost_misalignment"]
    cats = [
        ("GUI Clean\nDetached", gui[("gui_clean", "detached_jepa")]["bc_reactive"]["sr_pct"], C["red"]),
        ("GUI Clean\nGrounded", gui[("gui_clean", "task_grounded_cali_jepa")]["bc_reactive"]["sr_pct"], C["blue"]),
        ("GUI +Ad\nGrounded", gui[("gui_animated_ad_distractor", "task_grounded_cali_jepa")]["bc_reactive"]["sr_pct"], C["orange"]),
        ("TwoRoom\nPure L2", tr["cem_pure_l2"]["sr_pct"], C["red"]),
        ("TwoRoom\nPol-CEM", tr["cem_policy_anchored"]["sr_pct"], C["green"]),
    ]
    xg = np.arange(len(cats))
    bars = ax.bar(xg, [c[1] for c in cats], width=0.56, color=[c[2] for c in cats], alpha=0.90, zorder=3)
    for b in bars:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=fs_k - 0.5, family="JetBrains Mono", color=C["ink2"])
    ax.annotate("Cursor R²=-14.8\n(blind to 3×3!)", xy=(0.0, 2.0), xytext=(0.05, 44.0),
                arrowprops=dict(arrowstyle="->", color=C["red"], lw=0.9), fontsize=fs_k - 0.8, color=C["red"], fontweight=600,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFFFF", edgecolor="none", alpha=0.9))
    ax.annotate("Wall L2 trap!", xy=(3.0, 2.0), xytext=(2.48, 25.0),
                arrowprops=dict(arrowstyle="->", color=C["red"], lw=0.9), fontsize=fs_k - 0.8, color=C["red"], fontweight=600)
    ax.set_xticks(xg)
    ax.set_xticklabels([c[0] for c in cats], fontsize=fs_k - 0.5)
    ax.set_ylim(0, 98)
    ax.set_ylabel("Closed-Loop Success Rate (%)", fontsize=fs_l)
    ax.set_title("(b) GUI Identity Shortcut & Wall Trap", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.grid(axis="x", visible=False)

    # (c) Driving + Bridge Occluder: Object Permanence & IntPhys-2 VoE Surprise
    ax = axes[2]
    drv = {r["tag"]: r for r in p02["driving_occluder_and_voe"]}
    d_w1, d_w6 = drv["single_frame_w1"], drv["temporal_gru_w6"]
    metrics = ["Closed-Loop\nSafe SR (%)", "Occluded Car\nProbe R² (×100)", "IntPhys-2 VoE\nAUROC (×100)"]
    v_vis = [0.0, 0.0, 50.0]
    v_w1 = [d_w1["closed_loop_sr_pct"], d_w1["occluded_car_x_probe_r2"] * 100.0, d_w1["voe_surprise_auroc"] * 100.0]
    v_w6 = [d_w6["closed_loop_sr_pct"], d_w6["occluded_car_x_probe_r2"] * 100.0, d_w6["voe_surprise_auroc"] * 100.0]
    xd = np.arange(len(metrics))
    wd = 0.25
    b0 = ax.bar(xd - wd, v_vis, width=wd, color=C["gray"], label="Visible-Only / Chance", zorder=3)
    b1 = ax.bar(xd, v_w1, width=wd, color=C["blue_soft"], label="JEPA Single (W=1)", zorder=3)
    b2 = ax.bar(xd + wd, v_w6, width=wd, color=C["blue"], label="GRU-JEPA (W=6)", zorder=3)
    for rect in list(b0) + list(b1) + list(b2):
        v = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=fs_k - 1.1, family="JetBrains Mono", color=C["ink2"])
    ax.set_xticks(xd)
    ax.set_xticklabels(metrics, fontsize=fs_k - 0.3)
    ax.set_ylim(0, 116)
    ax.set_ylabel("Score / Percentage (%)", fontsize=fs_l)
    ax.set_title("(c) Bridge Occlusion & VoE Surprise", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 0.9, loc="upper left")
    ax.grid(axis="x", visible=False)

    _save_pair(fig, "fig10_v05_community_probes", "card_v05_community_probes.png", is_print)


# ---------------------------------------------------------------------------
# Figure 11: Data-Mix Science I (Expert:Play Curve, Off-Manifold Cliff & Passive Video Fix)
# ---------------------------------------------------------------------------
def render_fig11(is_print: bool = False) -> None:
    dm01 = _load("v05_DM01_behavioral_and_passive_mix.json")
    dm01b = _load("v05_DM01b_staged_passive_video_fix.json")["result"]

    apply_style(is_print)
    fs_t, fs_l, fs_k = (8.0, 6.8, 5.9) if is_print else (11.1, 9.3, 8.2)
    figsize = (7.3, 2.8) if is_print else (15.4, 5.45)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 180, gridspec_kw={"width_ratios": [1.1, 1.02, 1.12]})
    fig.subplots_adjust(left=0.052, right=0.98, top=0.77 if not is_print else 0.84, bottom=0.20, wspace=0.29)

    if not is_print:
        fig.suptitle("Data-Mix Science I: Expert:Play Ratio, Narrow-Expert Hallucination Cliff & Passive Video Mixing", fontsize=13.8, fontweight=600, x=0.052, y=0.965, ha="left")
        fig.text(0.052, 0.908, "Fixed 20,000 Push-T transitions across 5 Expert:Play mixes + semi-supervised 10% action-labeled + 90% action-free passive video (DM-01 & DM-01b)", fontsize=9.2, color=C["gray_dark"])

    # (a) Closed-loop SR vs Expert Ratio
    ax = axes[0]
    mix = dm01["pusht_behavioral_mix"]
    xs = [int(round(r["expert_ratio"] * 100)) for r in mix]
    sr_bc = [r["bc_reactive"]["sr_pct"] for r in mix]
    sr_l2 = [r["cem_pure_l2"]["sr_pct"] for r in mix]
    sr_pol = [r["cem_policy_anchored"]["sr_pct"] for r in mix]
    ax.axvspan(28, 72, color="#E6F4EA", alpha=0.55, zorder=1, label="Golden Mix Zone")
    ax.plot(xs, sr_pol, marker="o", lw=2.2, color=C["blue"], label="Policy-Anchored CEM", zorder=4)
    ax.plot(xs, sr_bc, marker="s", lw=1.9, ls="--", color=C["green"], label="Reactive BC", zorder=3)
    ax.plot(xs, sr_l2, marker="^", lw=1.9, color=C["orange"], label="Zero-Shot CEM-L2", zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x}%" for x in xs], fontsize=fs_k)
    ax.set_xlabel("Expert Trajectory Share (rest = Random Play)", fontsize=fs_l)
    ax.set_ylabel("Push-T Success Rate (%)", fontsize=fs_l)
    ax.set_ylim(-3, 68)
    ax.set_title("(a) Control SR Across Expert:Play Mix", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 0.9, loc="upper left")

    # (b) Off-Manifold Dynamics Hallucination Cliff!
    ax = axes[1]
    ood_g = [r["ood_exploratory_2step_gain_pct"] for r in mix]
    ax.axhline(0.0, color=C["ink2"], lw=0.9, ls=":", zorder=2)
    ax.plot(xs, ood_g, marker="D", lw=2.3, color=C["plum"], zorder=4)
    ax.scatter([xs[-1]], [ood_g[-1]], s=80 if not is_print else 34, color=C["red"], marker="X", zorder=5)
    for xv, yv in zip(xs[:-1], ood_g[:-1]):
        ax.text(xv, yv + 4.5, f"+{yv:.0f}%", ha="center", va="bottom", fontsize=fs_k - 0.7, family="JetBrains Mono", color=C["ink2"])
    ax.annotate("100% Narrow Expert\n-98.2% OOD Hallucination!", xy=(100, ood_g[-1]), xytext=(26, -78),
                arrowprops=dict(arrowstyle="->", color=C["red"], lw=1.0), fontsize=fs_k - 0.5, color=C["red"], fontweight=600,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FBEAE9", edgecolor=C["red"], lw=0.7))
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x}%" for x in xs], fontsize=fs_k)
    ax.set_xlabel("Expert Trajectory Share", fontsize=fs_l)
    ax.set_ylabel("Unseen Exploratory 2-Step Gain (%)", fontsize=fs_l)
    ax.set_ylim(-115, 56)
    ax.set_title("(b) Off-Manifold Hallucination Cliff", fontsize=fs_t, fontweight=600, loc="left", pad=8)

    # (c) Action-Free Passive Video Mixing (10% Labeled + 90% Action-Free Video)
    ax = axes[2]
    pv = {r["tag"]: r for r in dm01["passive_video_semi_supervised_mix"]}
    p_rows = [
        ("10% Lab.\nOnly (2k)", pv["labeled_10pct_only_2k"]["cem_pure_l2"]["sr_pct"], pv["labeled_10pct_only_2k"]["cem_policy_anchored"]["sr_pct"], pv["labeled_10pct_only_2k"]["unseen_idm_mae"]),
        ("Naive 10:90\nCold IDM", pv["labeled_10pct_plus_90pct_passive_idm_pseudo_20k"]["cem_pure_l2"]["sr_pct"], pv["labeled_10pct_plus_90pct_passive_idm_pseudo_20k"]["cem_policy_anchored"]["sr_pct"], pv["labeled_10pct_plus_90pct_passive_idm_pseudo_20k"]["unseen_idm_mae"]),
        ("Staged 50:50\nWarm IDM", dm01b["cem_pure_l2"]["sr_pct"], dm01b["cem_policy_anchored"]["sr_pct"], dm01b["unseen_idm_mae"]),
        ("100% Lab.\nOracle", pv["oracle_100pct_labeled_20k"]["cem_pure_l2"]["sr_pct"], pv["oracle_100pct_labeled_20k"]["cem_policy_anchored"]["sr_pct"], pv["oracle_100pct_labeled_20k"]["unseen_idm_mae"]),
    ]
    xp = np.arange(len(p_rows))
    wp = 0.34
    b1 = ax.bar(xp - wp / 2, [r[1] for r in p_rows], width=wp, color=C["orange"], label="Zero-Shot CEM-L2", zorder=3)
    b2 = ax.bar(xp + wp / 2, [r[2] for r in p_rows], width=wp, color=C["blue"], label="Policy-CEM", zorder=3)
    for b in list(b1) + list(b2):
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=fs_k - 1.2, family="JetBrains Mono", color=C["ink2"])
    for xi, (_, _, sr_p, mae_v) in enumerate(p_rows):
        col_m = C["red"] if mae_v > 0.35 else C["gray_dark"]
        ax.text(xi, max(sr_p, p_rows[xi][1]) + 6.2, f"IDM {mae_v:.2f}", ha="center", va="bottom", fontsize=fs_k - 1.3, fontweight=600 if mae_v > 0.35 else 400, family="JetBrains Mono", color=col_m)
    ax.set_xticks(xp)
    ax.set_xticklabels([r[0] for r in p_rows], fontsize=fs_k - 0.6)
    ax.set_ylim(0, 56)
    ax.set_ylabel("Push-T Success Rate (%)", fontsize=fs_l)
    ax.set_title("(c) Mixing 90% Action-Free Passive Video", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 0.9, loc="upper left")
    ax.grid(axis="x", visible=False)

    _save_pair(fig, "fig11_v05_behavioral_and_passive_datamix", "card_v05_behavioral_datamix.png", is_print)


# ---------------------------------------------------------------------------
# Figure 12: Data-Mix Science II (Multi-Domain Generalist Interference & 4-Env Gallery)
# ---------------------------------------------------------------------------
def render_fig12(is_print: bool = False) -> None:
    dm02 = _load("v05_DM02_multidomain_generalist_mix.json")
    dm02b = _load("v05_DM02b_perdomain_action_heads.json")["results"]

    apply_style(is_print)
    fs_t, fs_l, fs_k = (8.0, 6.8, 5.9) if is_print else (11.1, 9.3, 8.2)
    figsize = (7.3, 2.8) if is_print else (15.4, 5.45)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 180, gridspec_kw={"width_ratios": [1.18, 1.05, 0.95]})
    fig.subplots_adjust(left=0.052, right=0.98, top=0.77 if not is_print else 0.84, bottom=0.20, wspace=0.28)

    if not is_print:
        fig.suptitle("Data-Mix Science II: Multi-Domain Generalist Transfer, Action-Grounding & New Probe Gallery", fontsize=13.8, fontweight=600, x=0.052, y=0.965, ha="left")
        fig.text(0.052, 0.908, "Joint generalist training across Push-T + Stateful GUI + Driving (3,000 steps) + role of IDM/CALI vs visual-scale dominance (DM-02 & DM-02b)", fontsize=9.2, color=C["gray_dark"])

    # (a) 3-Domain Closed-Loop SR across Multi-Domain Regimes
    ax = axes[0]
    sp = dm02["specialists"]
    sp_avg = round((sp["pusht_dist"]["sr_pct"] + sp["gui_cua"]["sr_pct"] + sp["driving"]["sr_pct"]) / 3.0, 1)
    g_map = {r["tag"]: r for r in dm02["generalist_regimes"]}
    reg_list = [
        ("Specialists\n(3 models)", sp["pusht_dist"]["sr_pct"], sp["gui_cua"]["sr_pct"], sp["driving"]["sr_pct"], sp_avg),
        ("Skew 15:15:70\nGlobal SIG", g_map["skewed_15_15_70_naive_global_sigreg"]["domains"]["pusht_dist"]["sr_pct"], g_map["skewed_15_15_70_naive_global_sigreg"]["domains"]["gui_cua"]["sr_pct"], g_map["skewed_15_15_70_naive_global_sigreg"]["domains"]["driving"]["sr_pct"], g_map["skewed_15_15_70_naive_global_sigreg"]["avg_3domain_sr_pct"]),
        ("Skew + Dom\nSIGReg", g_map["skewed_15_15_70_domain_cond_and_sigreg"]["domains"]["pusht_dist"]["sr_pct"], g_map["skewed_15_15_70_domain_cond_and_sigreg"]["domains"]["gui_cua"]["sr_pct"], g_map["skewed_15_15_70_domain_cond_and_sigreg"]["domains"]["driving"]["sr_pct"], g_map["skewed_15_15_70_domain_cond_and_sigreg"]["avg_3domain_sr_pct"]),
        (r"Temp $\tau$=0.5" + "\n+Dom SIG", g_map["temp05_24_24_52_domain_cond_and_sigreg"]["domains"]["pusht_dist"]["sr_pct"], g_map["temp05_24_24_52_domain_cond_and_sigreg"]["domains"]["gui_cua"]["sr_pct"], g_map["temp05_24_24_52_domain_cond_and_sigreg"]["domains"]["driving"]["sr_pct"], g_map["temp05_24_24_52_domain_cond_and_sigreg"]["avg_3domain_sr_pct"]),
        ("Uniform\n33:33:33", g_map["uniform_33_33_33_naive_global_sigreg"]["domains"]["pusht_dist"]["sr_pct"], g_map["uniform_33_33_33_naive_global_sigreg"]["domains"]["gui_cua"]["sr_pct"], g_map["uniform_33_33_33_naive_global_sigreg"]["domains"]["driving"]["sr_pct"], g_map["uniform_33_33_33_naive_global_sigreg"]["avg_3domain_sr_pct"]),
    ]
    xr = np.arange(len(reg_list))
    w = 0.24
    ax.bar(xr - w, [r[1] for r in reg_list], width=w, color=C["blue"], label="Push-T+Dist", zorder=3)
    ax.bar(xr, [r[2] for r in reg_list], width=w, color=C["orange"], label="GUI CUA", zorder=3)
    ax.bar(xr + w, [r[3] for r in reg_list], width=w, color=C["green"], label="Driving", zorder=3)
    ax.plot(xr, [r[4] for r in reg_list], marker="D", lw=1.8, color=C["ink"], label="3-Dom Mean", zorder=5)
    for xi, r in enumerate(reg_list):
        ax.text(xi, r[4] + 3.0, f"{r[4]:.1f}%", ha="center", va="bottom", fontsize=fs_k - 0.8, fontweight=600, family="JetBrains Mono", color=C["ink"])
    ax.set_xticks(xr)
    ax.set_xticklabels([r[0] for r in reg_list], fontsize=fs_k - 0.7)
    ax.set_ylim(0, 76)
    ax.set_ylabel("Closed-Loop Success Rate (%)", fontsize=fs_l)
    ax.set_title("(a) Multi-Domain Sampling & Interference", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.0, loc="upper left", ncol=2)
    ax.grid(axis="x", visible=False)

    # (b) Encoder State Readability R^2: No IDM/CALI (Visual-Scale Dominance) vs With IDM+CALI
    ax = axes[1]
    no_idm_per_head = next(r for r in dm02b if r["per_domain_heads"])["domains"]
    with_idm_dom = g_map["skewed_15_15_70_domain_cond_and_sigreg"]["domains"]
    dom_names = [("pusht_dist", "Push-T\n(contact+dist)"), ("gui_cua", "Stateful GUI\n(3×3 cursor)"), ("driving", "Driving\n(large cars)")]
    xd = np.arange(3)
    wd = 0.34
    y_noidm = [max(0.0, no_idm_per_head[k]["probe_r2_xy"]) for k, _ in dom_names]
    y_idm = [with_idm_dom[k]["probe_r2_xy"] for k, _ in dom_names]
    b1 = ax.bar(xd - wd / 2, y_noidm, width=wd, color=C["red"], alpha=0.86, label="No IDM/CALI (Per-Dom Head)", zorder=3)
    b2 = ax.bar(xd + wd / 2, y_idm, width=wd, color=C["blue"], label="+IDM & CALI Grounding", zorder=3)
    for rect in list(b1) + list(b2):
        v = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=fs_k - 0.7, family="JetBrains Mono", color=C["ink2"])
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in dom_names], fontsize=fs_k - 0.3)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel(r"Frozen Shared-Encoder Probe $R^2$", fontsize=fs_l)
    ax.set_title("(b) IDM+CALI Prevents Scale Dominance", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 0.9, loc="upper left")
    ax.grid(axis="x", visible=False)

    # (c) 2x2 RGB Gallery of the 4 New Real-Scenario Probes!
    ax = axes[2]
    e1 = PushTContactEnv(n_distractors=3, seed=12).render_rgb(64)
    e_gui = StatefulGUICUAEnv(ad_distractor=True, seed=5)
    e_gui.menu_open = True
    e2 = e_gui.render_rgb(64)
    e_drv = DrivingOccluderEnv(enable_occluder=True, seed=3)
    e_drv.car1_x = 0.26  # halfway under bridge
    e3 = e_drv.render_rgb(64)
    e4 = TwoRoomWallEnv(seed=9).render_rgb(64)

    pad = 3
    canvas = np.full((64 * 2 + pad, 64 * 2 + pad, 3), 218, dtype=np.uint8)
    canvas[:64, :64] = e1
    canvas[:64, 64 + pad :] = e2
    canvas[64 + pad :, :64] = e3
    canvas[64 + pad :, 64 + pad :] = e4
    ax.imshow(canvas)
    ax.set_xticks([32, 99])
    ax.set_xticklabels(["Push-T+Dist", "GUI CUA+Ad"], fontsize=fs_k - 0.5)
    ax.set_yticks([32, 99])
    ax.set_yticklabels(["Top\nRow", "Driving / Wall"], fontsize=fs_k - 0.8)
    ax.text(32, 60, "Push-T (3 dist)", ha="center", va="bottom", fontsize=fs_k - 1.3, fontweight=600, color=C["ink"], bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", alpha=0.82, edgecolor="none"))
    ax.text(99, 60, "GUI + Trap + Ad", ha="center", va="bottom", fontsize=fs_k - 1.3, fontweight=600, color=C["ink"], bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", alpha=0.82, edgecolor="none"))
    ax.text(32, 127, "Driving Bridge", ha="center", va="bottom", fontsize=fs_k - 1.3, fontweight=600, color="#FFFFFF", bbox=dict(boxstyle="round,pad=0.15", facecolor="#202124", alpha=0.75, edgecolor="none"))
    ax.text(99, 127, "Two-Room Wall", ha="center", va="bottom", fontsize=fs_k - 1.3, fontweight=600, color=C["ink"], bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", alpha=0.82, edgecolor="none"))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("(c) v0.5 Real-Scenario Probes (64px)", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.grid(False)

    _save_pair(fig, "fig12_v05_multidomain_datamix", "card_v05_multidomain_datamix.png", is_print)


def main() -> None:
    for fn in [render_fig10, render_fig11, render_fig12]:
        fn(is_print=False)
        fn(is_print=True)
        print(f"[Rendered] {fn.__name__}", flush=True)


if __name__ == "__main__":
    main()
