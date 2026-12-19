"""Render 3 Publication-Grade Luminous Editorial Figures (fig16–fig18) for Wave G (v0.7):
Open-Source JEPA Ecosystem Showdown (LeWM, EB-JEPA, Frozen DINO-WM, Open-Jev / LeJudge),
Route A Algorithmic Fixes (HA-CALI + GRU-CEM, Hierarchical Subgoal H-JEPA), and
Route B Official-Format 3-Pair Few-Shot ARC-AGI Rule Induction + New Downstream Worlds.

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


def _by_sub(rows: List[Dict], substr: str, key: str = "method") -> Dict:
    for r in rows:
        if substr in r[key]:
            return r
    raise KeyError(f"Could not find '{substr}' in {[r.get(key) for r in rows]}")


def _bad_pct(r: Dict) -> float:
    for k in ("crash_rate_pct", "hazard_hit_pct", "trap_rate_pct", "crash_pct"):
        if k in r:
            return float(r[k])
    return 0.0


# ---------------------------------------------------------------------------
# Figure 16: Open-Source JEPA Ecosystem Showdown on GranularSweep & ArticulatedLatch
# ---------------------------------------------------------------------------
def render_fig16(is_print: bool = False) -> None:
    g01 = _load("v07_G01_granular_and_latch_open_jepa_showdown.json")
    gs_clean = g01["granular_sweep"]["clean_8_particles"]
    gs_deb = g01["granular_sweep"]["debris_clutter_4"]
    latch = g01["articulated_latch"]

    apply_style(is_print)
    fs_t, fs_l, fs_k = (7.8, 6.6, 5.5) if is_print else (10.7, 9.0, 7.8)
    figsize = (7.3, 2.95) if is_print else (15.8, 5.65)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 180, gridspec_kw={"width_ratios": [1.0, 1.0, 1.12]})
    fig.subplots_adjust(left=0.048, right=0.985, top=0.77 if not is_print else 0.84, bottom=0.23, wspace=0.25)

    if not is_print:
        fig.suptitle("Open-Source JEPA Ecosystem vs Classical Control & RL on Deformable Piles & Kinematic Locks", fontsize=13.5, fontweight=600, x=0.048, y=0.965, ha="left")
        fig.text(0.048, 0.908, "Fair head-to-head comparison of Classical CV, Online DrQ-SAC, Offline IQL, LeWM, EB-JEPA, Frozen DINO-WM & LatentLab v0.7 H-JEPA (G-01)", fontsize=8.9, color=C["gray_dark"])

    # (a) GranularSweep Clean (8 colliding particles)
    ax = axes[0]
    items_a = [
        ("CV\nCentroid", _by_sub(gs_clean, "Single-Centroid"), C["gray_dark"]),
        ("CV\nFlank-PD", _by_sub(gs_clean, "Flank-PD"), C["orange"]),
        ("DrQ-SAC\n(50k)", _by_sub(gs_clean, "DrQ-SAC"), C["plum"]),
        ("LeWM\nCEM-L2", _by_sub(gs_clean, "LeWM"), C["blue_soft"]),
        ("EB-JEPA\nCEM-L2", _by_sub(gs_clean, "EB-JEPA"), C["blue_soft"]),
        ("DINO-WM\nPol-CEM", _by_sub(gs_clean, "DINO-WM (Frozen DINOv2 + Policy-CEM)"), C["green"]),
        ("v0.7\nH-JEPA", _by_sub(gs_clean, "LatentLab v0.7 H-JEPA"), C["blue"]),
    ]
    xa = np.arange(len(items_a))
    vals_a = [it[1]["sr_pct"] for it in items_a]
    cov_a = [it[1].get("coverage_mean", 0.0) * 100.0 for it in items_a]
    w_g = 0.36
    b1a = ax.bar(xa - w_g / 2, vals_a, width=w_g, color=[it[2] for it in items_a], label="Full Sweep SR (%)", zorder=3)
    b2a = ax.bar(xa + w_g / 2, cov_a, width=w_g, color=[it[2] for it in items_a], alpha=0.42, label="Particles in Bin (%)", zorder=3)
    ymax_a = max(68.0, max(vals_a + cov_a) * 1.24 + 8.0)
    for b, v in zip(b1a, vals_a):
        ax.text(b.get_x() + b.get_width() / 2, v + ymax_a * 0.02, f"{v:.0f}%", ha="center", va="bottom", fontsize=fs_k - 1.5, family="JetBrains Mono", color=C["ink2"])
    for b, v in zip(b2a, cov_a):
        if v >= 8.0:
            ax.text(b.get_x() + b.get_width() / 2, v + ymax_a * 0.02, f"{v:.0f}%", ha="center", va="bottom", fontsize=fs_k - 1.6, family="JetBrains Mono", color=C["gray_dark"])
    ax.set_xticks(xa)
    ax.set_xticklabels([it[0] for it in items_a], fontsize=fs_k - 1.0)
    ax.set_ylim(0, ymax_a)
    ax.set_ylabel("Sweep SR / Particle Coverage (%)", fontsize=fs_l)
    ax.set_title("(a) GranularSweep (Clean 8-Puck Pile)", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.3, loc="upper right")
    ax.grid(axis="x", visible=False)

    # (b) GranularSweep + 4 Drifting Debris Clutter
    ax = axes[1]
    items_b = [
        ("CV\nCentroid", _by_sub(gs_deb, "Single-Centroid"), C["gray_dark"]),
        ("CV\nFlank-PD", _by_sub(gs_deb, "Flank-PD"), C["orange"]),
        ("DrQ-SAC\n(50k)", _by_sub(gs_deb, "DrQ-SAC"), C["plum"]),
        ("LeWM\nCEM-L2", _by_sub(gs_deb, "LeWM"), C["blue_soft"]),
        ("EB-JEPA\nCEM-L2", _by_sub(gs_deb, "EB-JEPA"), C["blue_soft"]),
        ("DINO-WM\nPol-CEM", _by_sub(gs_deb, "DINO-WM (Frozen DINOv2 + Policy-CEM)"), C["green"]),
        ("v0.7\nH-JEPA", _by_sub(gs_deb, "LatentLab v0.7 H-JEPA"), C["blue"]),
    ]
    xb = np.arange(len(items_b))
    vals_b = [it[1]["sr_pct"] for it in items_b]
    cov_b = [it[1].get("coverage_mean", 0.0) * 100.0 for it in items_b]
    b1b = ax.bar(xb - w_g / 2, vals_b, width=w_g, color=[it[2] for it in items_b], label="Full Sweep SR (%)", zorder=3)
    b2b = ax.bar(xb + w_g / 2, cov_b, width=w_g, color=[it[2] for it in items_b], alpha=0.42, label="Particles in Bin (%)", zorder=3)
    ymax_b = max(68.0, max(vals_b + cov_b) * 1.24 + 8.0)
    for b, v in zip(b1b, vals_b):
        ax.text(b.get_x() + b.get_width() / 2, v + ymax_b * 0.02, f"{v:.0f}%", ha="center", va="bottom", fontsize=fs_k - 1.5, family="JetBrains Mono", color=C["ink2"])
    for b, v in zip(b2b, cov_b):
        if v >= 8.0:
            ax.text(b.get_x() + b.get_width() / 2, v + ymax_b * 0.02, f"{v:.0f}%", ha="center", va="bottom", fontsize=fs_k - 1.6, family="JetBrains Mono", color=C["gray_dark"])
    ax.set_xticks(xb)
    ax.set_xticklabels([it[0] for it in items_b], fontsize=fs_k - 1.0)
    ax.set_ylim(0, ymax_b)
    ax.set_ylabel("Sweep SR / Particle Coverage (%)", fontsize=fs_l)
    ax.set_title("(b) GranularSweep (+4 Drifting Debris)", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.3, loc="upper right")
    ax.grid(axis="x", visible=False)

    # (c) ArticulatedLatch (Two-Stage Deadbolt Latch -> Hinged Door + Locked-Yank Jam)
    ax = axes[2]
    items_c = [
        ("Direct\nPD", _by_sub(latch, "Direct-Handle PD"), C["gray_dark"]),
        ("DrQ-SAC\n(50k)", _by_sub(latch, "DrQ-SAC"), C["plum"]),
        ("LeWM\nCEM-L2", _by_sub(latch, "LeWM"), C["blue_soft"]),
        ("DINO-WM\nCEM-L2", _by_sub(latch, "DINO-WM (Frozen DINOv2 Pure CEM-L2)"), C["orange"]),
        ("DINO-WM\nPol-CEM", _by_sub(latch, "DINO-WM (Frozen DINOv2 + Policy-CEM)"), C["green"]),
        ("Flat\nJEPA", _by_sub(latch, "Flat Terminal-Goal JEPA"), C["gray"]),
        ("H-JEPA\n+OpenJev", _by_sub(latch, "H-JEPA + Open-Jev"), C["blue"]),
    ]
    xc = np.arange(len(items_c))
    vals_c = [it[1]["sr_pct"] for it in items_c]
    jam_c = [_bad_pct(it[1]) for it in items_c]
    w = 0.36
    b1 = ax.bar(xc - w / 2, vals_c, width=w, color=[it[2] for it in items_c], label="Door Unlock+Open SR (%)", zorder=3)
    b2 = ax.bar(xc + w / 2, jam_c, width=w, color=C["red"], alpha=0.78, label="Locked-Yank Jam (%)", zorder=3)
    ymax_c = max(112.0, max(vals_c + jam_c) * 1.22 + 8.0)
    for b, v in zip(b1, vals_c):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=fs_k - 1.5, family="JetBrains Mono", color=C["ink2"])
    for b, v in zip(b2, jam_c):
        if v > 0:
            ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=fs_k - 1.6, family="JetBrains Mono", color=C["red"])
    ax.set_xticks(xc)
    ax.set_xticklabels([it[0] for it in items_c], fontsize=fs_k - 1.1)
    ax.set_ylim(0, ymax_c)
    ax.set_ylabel("Episode Rate (%)", fontsize=fs_l)
    ax.set_title("(c) ArticulatedLatch (2-Stage Lock + Jam)", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.3, loc="upper left")
    ax.grid(axis="x", visible=False)

    _save_pair(fig, "fig16_v07_open_jepa_ecosystem_showdown", "card_v07_open_jepa_ecosystem.png", is_print)


# ---------------------------------------------------------------------------
# Figure 17: Open-Jev / LeJudge Constraint Plane, ScrollModalGUI & HA-CALI Paradox Fix
# ---------------------------------------------------------------------------
def render_fig17(is_print: bool = False) -> None:
    g02 = _load("v07_G02_open_jev_constraints_and_scroll_gui.json")
    g03 = _load("v07_G03_hacali_paradox_fix_and_2box_sokoban.json")
    tr_jev = g02["tworoom_open_jev_showdown"]["results"]
    jev_ms = g02["tworoom_open_jev_showdown"]["jev_576_states_eval_ms"]
    sm_gui = g02["scroll_modal_gui"]
    drv_ab = g03["driving_hacali_gru_cem_ablation"]
    pt_ret = g03["pusht_camouflage_hacali_retention"]

    apply_style(is_print)
    fs_t, fs_l, fs_k = (7.8, 6.6, 5.5) if is_print else (10.7, 9.0, 7.8)
    figsize = (7.3, 2.95) if is_print else (15.8, 5.65)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 180)
    fig.subplots_adjust(left=0.048, right=0.985, top=0.77 if not is_print else 0.84, bottom=0.23, wspace=0.25)

    if not is_print:
        fig.suptitle(f"System-1 Open-Jev / LeJudge Constraint Plane ({jev_ms:.2f} ms / 576 States), 4D Modal GUI & Belief-CEM Fix", fontsize=13.3, fontweight=600, x=0.048, y=0.965, ha="left")
        fig.text(0.048, 0.908, "Zero-shot runtime hazard safety boundary (G-02/G-02b), 4D scroll+modal trap CUA (G-02), and HA-CALI + Open-Jev Belief-CEM (G-03)", fontsize=8.9, color=C["gray_dark"])

    # (a) Open-Jev / LeJudge on Two-Room Zero-Shot Runtime Red Hazard (+ Global A* Reference)
    ax = axes[0]
    g02b_path = Path("benchmarks") / "v07_G02b_open_jev_saddle_detour_fix.json"
    c02_path = Path("benchmarks") / "v06_C02_tworoom_hazard_and_gui.json"
    rad_rec = _by_sub(json.loads(g02b_path.read_text())["results"], "Vanilla Radial") if g02b_path.exists() else _by_sub(tr_jev, "Clean Sensor + NL Rule")
    items_tr = [
        ("DINO-WM\nNo-Jev", _by_sub(tr_jev, "DINO-WM")),
        ("H-JEPA\nNo-Jev", _by_sub(tr_jev, "No Hazard Constraint")),
        ("LeWM\n+OpenJev", _by_sub(tr_jev, "LeWM + Open-Jev")),
        ("H-JEPA\n+OpenJev", rad_rec),
    ]
    if c02_path.exists():
        c02_tr = json.loads(c02_path.read_text())["tworoom_results"]["zeroshot_runtime_hazard"]
        items_tr.append(("Global CV\n+Grid A*", _by_sub(c02_tr, "Grid A*")))
    xt = np.arange(len(items_tr))
    sr_t = [it[1]["sr_pct"] for it in items_tr]
    cr_t = [_bad_pct(it[1]) for it in items_tr]
    w = 0.36
    b1 = ax.bar(xt - w / 2, sr_t, width=w, color=C["blue"], label="Goal SR (%)", zorder=3)
    b2 = ax.bar(xt + w / 2, cr_t, width=w, color=C["red"], alpha=0.82, label="Hazard Crash (%)", zorder=3)
    for b, v in zip(b1, sr_t):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=fs_k - 1.5, family="JetBrains Mono", color=C["blue"])
    for b, v in zip(b2, cr_t):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=fs_k - 1.5, family="JetBrains Mono", color=C["red"])
    ax.set_xticks(xt)
    ax.set_xticklabels([it[0] for it in items_tr], fontsize=fs_k - 1.1)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Episode Rate (%)", fontsize=fs_l)
    ax.set_title(f"(a) Two-Room 0-Shot Hazard (Jev {jev_ms:.2f}ms)", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.3, loc="upper left")
    ax.grid(axis="x", visible=False)

    # (b) ScrollModalGUIEnv (4D Viewport Scroll + Preemptive Adware Modal Trap)
    ax = axes[1]
    items_sm = [
        ("Pixel-Diff\nServo", _by_sub(sm_gui, "Zero-Rule Pixel-Diff"), C["orange"]),
        ("PPO\n(60k)", _by_sub(sm_gui, "Pixel-PPO"), C["plum"]),
        ("DrQ-SAC\n(50k)", _by_sub(sm_gui, "DrQ-SAC"), C["plum"]),
        ("LeWM\nCEM-L2", _by_sub(sm_gui, "LeWM"), C["blue_soft"]),
        ("DINO-WM\nPol-CEM", _by_sub(sm_gui, "DINO-WM (Frozen DINOv2 + Policy-CEM)"), C["green"]),
        ("H-JEPA\n0-Step", _by_sub(sm_gui, "0-step"), C["blue_soft"]),
        ("H-JEPA\n+OpenJev", _by_sub(sm_gui, "Open-Jev Safety-CEM"), C["blue"]),
    ]
    xs = np.arange(len(items_sm))
    sr_s = [it[1]["sr_pct"] for it in items_sm]
    tr_s = [_bad_pct(it[1]) for it in items_sm]
    b1 = ax.bar(xs - w / 2, sr_s, width=w, color=[it[2] for it in items_sm], label="Submit SR (%)", zorder=3)
    b2 = ax.bar(xs + w / 2, tr_s, width=w, color=C["red"], alpha=0.80, label="Adware Trap (%)", zorder=3)
    ymax_s = max(112.0, max(sr_s + tr_s) * 1.22 + 8.0)
    for b, v in zip(b1, sr_s):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=fs_k - 1.5, family="JetBrains Mono", color=C["ink2"])
    for b, v in zip(b2, tr_s):
        if v > 0:
            ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=fs_k - 1.6, family="JetBrains Mono", color=C["red"])
    ax.set_xticks(xs)
    ax.set_xticklabels([it[0] for it in items_sm], fontsize=fs_k - 1.1)
    ax.set_ylim(0, ymax_s)
    ax.set_ylabel("Episode Rate (%)", fontsize=fs_l)
    ax.set_title("(b) 4D Scroll + Modal Popup GUI", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.3, loc="upper left")
    ax.grid(axis="x", visible=False)

    # (c) Resolving the Exogenous Hazard Paradox (Driving + Clutter & Push-T Camouflage)
    ax = axes[2]
    d_gru = _by_sub(drv_ab, "v07_ha_cali_gru_unrolled_cem", key="variant")
    d_pol = _by_sub(drv_ab, "v07_ha_cali_gru_0step_belief_policy", key="variant")
    d_jev = _by_sub(drv_ab, "v07_ha_cali_gru_open_jev_belief_cem", key="variant")
    pt_no = _by_sub(pt_ret, "No-CALI", key="variant")
    pt_ha = _by_sub(pt_ret, "v0.7 HA-CALI", key="variant")

    items_p = [
        ("Drv: Spatial\nGRU-CEM", d_gru["sr_pct"], d_gru.get("crash_rate_pct", 0.0), C["gray"]),
        ("Drv: HA-CALI\n0-Step Pol", d_pol["sr_pct"], d_pol.get("crash_rate_pct", 0.0), C["blue_soft"]),
        ("Drv: HA-CALI\n+Jev CEM", d_jev["sr_pct"], d_jev.get("crash_rate_pct", 0.0), C["blue"]),
        ("PushT-Cam:\nNo-CALI", pt_no["sr_pct"], 0.0, C["orange"]),
        ("PushT-Cam:\nHA-CALI", pt_ha["sr_pct"], 0.0, C["green"]),
    ]
    xp = np.arange(len(items_p))
    sr_p = [it[1] for it in items_p]
    cr_p = [it[2] for it in items_p]
    b1 = ax.bar(xp - w / 2, sr_p, width=w, color=[it[3] for it in items_p], label="Success Rate (%)", zorder=3)
    b2 = ax.bar(xp + w / 2, cr_p, width=w, color=C["red"], alpha=0.80, label="Traffic Crash (%)", zorder=3)
    ymax_p = max(112.0, max(sr_p + cr_p) * 1.22 + 8.0)
    for b, v in zip(b1, sr_p):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=fs_k - 1.5, family="JetBrains Mono", color=C["ink2"])
    for b, v in zip(b2, cr_p):
        if v > 0:
            ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=fs_k - 1.5, family="JetBrains Mono", color=C["red"])
    ax.set_xticks(xp)
    ax.set_xticklabels([it[0] for it in items_p], fontsize=fs_k - 1.1)
    ax.set_ylim(0, ymax_p)
    ax.set_ylabel("Rate (%)", fontsize=fs_l)
    ax.set_title("(c) HA-CALI + Open-Jev Belief-CEM (100%)", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.3, loc="upper right")
    ax.grid(axis="x", visible=False)

    _save_pair(fig, "fig17_v07_open_jev_and_hacali_fixes", "card_v07_open_jev_and_hacali.png", is_print)


# ---------------------------------------------------------------------------
# Figure 18: Official 3-Pair Few-Shot ARC-AGI Rule Induction & Hard 2-Box Sokoban H-JEPA
# ---------------------------------------------------------------------------
def render_fig18(is_print: bool = False) -> None:
    g04 = _load("v07_G04_fewshot_3pair_arc_induction.json")
    g03 = _load("v07_G03_hacali_paradox_fix_and_2box_sokoban.json")
    arc_res = g04["results"]
    sok2 = g03["sokoban_2box_results"]

    apply_style(is_print)
    fs_t, fs_l, fs_k = (7.8, 6.6, 5.5) if is_print else (10.7, 9.0, 7.8)
    figsize = (7.3, 2.95) if is_print else (15.8, 5.65)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300 if is_print else 180)
    fig.subplots_adjust(left=0.048, right=0.985, top=0.77 if not is_print else 0.84, bottom=0.23, wspace=0.25)

    if not is_print:
        fig.suptitle("Few-Shot 3-Pair ARC-AGI Rule Induction (Zero Test-Target Access) & Hard 2-Box Sokoban H-JEPA", fontsize=13.5, fontweight=600, x=0.048, y=0.965, ha="left")
        fig.text(0.048, 0.908, "Inducing unseen compositional programs from 3 (input, output) demo pairs via Qwen3.5-2B × MicroJEPA cross-consistency (G-04) & 2-Box Sokoban subgoals (G-03)", fontsize=8.9, color=C["gray_dark"])

    # (a) Overall Exact Test-Grid Solve Rate (%) on 3-Pair Few-Shot ARC Induction
    ax = axes[0]
    lbl_map = {
        "pixel_l1_1step_heuristic": ("Pixel-L1\nHeuristic", C["gray_dark"]),
        "qwen35_2b_zeroshot_3pair": ("Qwen3.5-2B\nZero-Shot", C["orange"]),
        "jepa_1pair_latent_induction": ("MicroJEPA\n1-Pair Beam", C["blue_soft"]),
        "jepa_3pair_cross_consistency_beam": ("MicroJEPA\n3-Pair Beam", C["green"]),
        "qwen35_x_jepa_3pair_hybrid": ("Qwen3.5×JEPA\n3-Pair Hybrid", C["blue"]),
    }
    ordered_keys = [k for k in lbl_map if any(r["method"] == k for r in arc_res)]
    recs_a = [_by_sub(arc_res, k) for k in ordered_keys]
    xa = np.arange(len(recs_a))
    vals_a = [r["overall_exact_solve_pct"] for r in recs_a]
    cols_a = [lbl_map[k][1] for k in ordered_keys]
    bars = ax.bar(xa, vals_a, width=0.56, color=cols_a, zorder=3)
    ymax_a = max(112.0, max(vals_a) * 1.22 + 8.0)
    for b, r in zip(bars, recs_a):
        v = r["overall_exact_solve_pct"]
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%\n({r['mean_ms_per_task']:.0f}ms)", ha="center", va="bottom", fontsize=fs_k - 1.5, family="JetBrains Mono", color=C["ink2"])
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl_map[k][0] for k in ordered_keys], fontsize=fs_k - 1.0)
    ax.set_ylim(0, ymax_a)
    ax.set_ylabel("Unseen Test-Grid Exact Solve (%)", fontsize=fs_l)
    ax.set_title("(a) 3-Pair Few-Shot ARC Rule Induction", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.grid(axis="x", visible=False)

    # (b) Exact Solve Rate vs Program Depth H in {1, 2, 3}
    ax = axes[1]
    hs = [1, 2, 3]
    style_b = {
        "qwen35_2b_zeroshot_3pair": ("Qwen3.5-2B 0-Shot", C["orange"], "--s"),
        "jepa_1pair_latent_induction": ("JEPA 1-Pair (Ambiguous)", C["gray_dark"], ":^"),
        "jepa_3pair_cross_consistency_beam": ("JEPA 3-Pair Consistency", C["green"], "-o"),
        "qwen35_x_jepa_3pair_hybrid": ("Qwen3.5 × JEPA Hybrid", C["blue"], "-D"),
    }
    for k, (ln, col, mk) in style_b.items():
        if any(r["method"] == k for r in arc_res):
            rec = _by_sub(arc_res, k)
            ys = [rec[f"H={h}_exact_solve_pct"] for h in hs]
            ax.plot(hs, ys, mk, color=col, lw=2.1, markersize=5.8, label=ln)
    ax.set_xticks(hs)
    ax.set_xticklabels(["H=1 Op", "H=2 Ops", "H=3 Ops"], fontsize=fs_k)
    ax.set_ylim(-4, 108)
    ax.set_ylabel("Exact Unseen Test Solve (%)", fontsize=fs_l)
    ax.set_title("(b) Few-Shot Scaling vs Program Depth H", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.legend(fontsize=fs_k - 1.2, loc="center left", bbox_to_anchor=(0.02, 0.42))

    # (c) Hard 2-Box 7x7 Sokoban (50 Unseen Puzzles)
    ax = axes[2]
    items_s2 = [
        ("Pixel-PPO\n(80k)", _by_sub(sok2, "Pixel-PPO"), C["plum"]),
        ("Dueling-DDQN\n(60k)", _by_sub(sok2, "Dueling-DDQN"), C["plum"]),
        ("Flat 1-Goal\nJEPA+LTT", _by_sub(sok2, "Flat Terminal-Goal"), C["blue_soft"]),
        ("v0.7 Subgoal\nH-JEPA+LTT", _by_sub(sok2, "Hierarchical Subgoal H-JEPA"), C["blue"]),
    ]
    xs2 = np.arange(len(items_s2))
    vals_s2 = [it[1]["sr_pct"] for it in items_s2]
    bars = ax.bar(xs2, vals_s2, width=0.52, color=[it[2] for it in items_s2], zorder=3)
    ymax_s2 = max(105.0, max(vals_s2) * 1.25 + 8.0)
    for b, (_, rec, _) in zip(bars, items_s2):
        v = rec["sr_pct"]
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%\n({rec['ms_per_step']:.1f}ms)", ha="center", va="bottom", fontsize=fs_k - 1.4, family="JetBrains Mono", color=C["ink2"])
    ax.set_xticks(xs2)
    ax.set_xticklabels([it[0] for it in items_s2], fontsize=fs_k - 0.8)
    ax.set_ylim(0, ymax_s2)
    ax.set_ylabel("Unseen 2-Box Puzzle Solve Rate (%)", fontsize=fs_l)
    ax.set_title("(c) Hard 2-Box Sokoban: JEPA+LTT vs RL", fontsize=fs_t, fontweight=600, loc="left", pad=8)
    ax.grid(axis="x", visible=False)

    _save_pair(fig, "fig18_v07_fewshot_arc_and_2box_sokoban", "card_v07_fewshot_arc_and_2box.png", is_print)


def main() -> None:
    for fn in (render_fig16, render_fig17, render_fig18):
        fn(is_print=False)
        fn(is_print=True)
    print("Rendered fig16, fig17, fig18 (web cards + print PDFs/PNGs).")


if __name__ == "__main__":
    main()
