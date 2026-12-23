"""Render Ultra-Clear Editorial Chart for LatentBench-Robo v2.0 (`assets/fig_7_latentbench_robo_v2.png`).

Strictly matches the editorial SVG + Hanken Grotesk + rounded-bar aesthetic of
`assets/fig_1..6_*.png` (920px card @ 2x DPR = 1840px wide, pure `#FFFFFF` canvas,
subtle `#E8EAED` gridlines, top-right pill badge, bottom `LatentLab` source rule),
with ZERO rotated text and a clean 3-role color taxonomy:
  - Slate Grey (`#5F6368`)  : Baseline (Non-JEPA · SFT)
  - Emerald Green (`#1F9D55`): Community Specialist (SFT)
  - Royal Blue (`#1A73E8`)   : Cross-Domain Generalist * (SFT)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
FONTS = ASSETS / "fonts"
BENCH_JSON = ROOT / "benchmarks" / "v20_robo_v2_with_lewam_sft.json"
FALLBACK_JSON = ROOT / "benchmarks" / "v19_robo_v2_jepa_suite.json"
OUT_PNG = ASSETS / "fig_7_latentbench_robo_v2.png"


def _font_css() -> str:
    hg = (FONTS / "HankenGrotesk.ttf").resolve().as_uri()
    jbm = (FONTS / "JetBrainsMono.ttf").resolve().as_uri()
    return f"""
    @font-face {{
      font-family: 'Hanken Grotesk';
      src: url('{hg}') format('truetype');
      font-weight: 100 900;
      font-style: normal;
    }}
    @font-face {{
      font-family: 'JetBrains Mono';
      src: url('{jbm}') format('truetype');
      font-weight: 400 800;
      font-style: normal;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      background: #FFFFFF;
      color: #202124;
      font-family: 'Hanken Grotesk', -apple-system, BlinkMacSystemFont, sans-serif;
      -webkit-font-smoothing: antialiased;
    }}
    .viz-card {{
      width: 920px;
      background: #FFFFFF;
      padding: 20px 24px 18px 24px;
    }}
    .vh {{
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
    }}
    .vh h3 {{
      font-size: 20.5px;
      font-weight: 800;
      letter-spacing: -0.022em;
      color: #202124;
      line-height: 1.24;
    }}
    .pill {{
      background: #E8F0FE;
      color: #1967D2;
      font-size: 12.2px;
      font-weight: 700;
      padding: 5px 13px;
      border-radius: 999px;
      white-space: nowrap;
    }}
    .legend {{
      display: flex;
      flex-wrap: nowrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-top: 12px;
      margin-bottom: 16px;
      padding: 8px 12px;
      background: #F8F9FA;
      border-radius: 8px;
      border: 1px solid #ECEFF1;
    }}
    .li {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 11.8px;
      font-weight: 600;
      color: #202124;
      white-space: nowrap;
    }}
    .sw {{
      width: 11px;
      height: 11px;
      border-radius: 3px;
      display: inline-block;
      flex-shrink: 0;
    }}
    svg {{
      display: block;
      width: 100%;
      height: auto;
      overflow: visible;
    }}
    .src-row {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-top: 1px solid #E2E6EA;
      margin-top: 14px;
      padding-top: 10px;
      font-size: 12.2px;
      color: #5F6368;
    }}
    .src-row b {{
      color: #202124;
      font-weight: 700;
    }}
    .cap {{
      margin-top: 8px;
      font-size: 12.5px;
      line-height: 1.48;
      color: #5F6368;
    }}
    """


def _rounded_right_bar(x0: float, y: float, w: float, h: float, r: float = 4.5) -> str:
    ww = max(2.0, w)
    rr = min(r, ww / 2.0, h / 2.0)
    return (
        f"M{x0:.2f},{y:.2f} "
        f"H{x0 + ww - rr:.2f} "
        f"a{rr:.2f},{rr:.2f} 0 0 1 {rr:.2f},{rr:.2f} "
        f"V{y + h - rr:.2f} "
        f"a{rr:.2f},{rr:.2f} 0 0 1 -{rr:.2f},{rr:.2f} "
        f"H{x0:.2f} Z"
    )


def _role_style(scope: str, key: str) -> Tuple[str, str, str, str]:
    """Return (bar_fill, text_color, badge_bg, badge_label)."""
    if scope in ("baseline", "pass_line"):
        return ("#5F6368", "#3C4043", "#ECEFF1", "Baseline")
    if scope == "generalist":
        return ("#1A73E8", "#1967D2", "#E8F0FE", "Generalist *")
    # Community Specialists (SFT) — highlight LeWAM slightly deeper emerald-teal for clarity
    if key.startswith("lewam"):
        return ("#0D9488", "#0F766E", "#CCFBF1", "Specialist")
    return ("#1F9D55", "#137333", "#E6F4EA", "Specialist")


def _short_name(key: str, fallback: str) -> str:
    names = {
        "flow_diffusion_v2": "Flow-Diffusion (8-Step)",
        "dino_wm_v2": "DINO-WM (Frozen DINOv2)",
        "lewam_flow_sft": "LeWAM (Flow-JEPA)",
        "lewam_steer_mpc_sft": "LeWAM (+Noise-Steer MPC)",
        "latentlab_gru_jepa": "LatentLab HA-CALI+GRU *",
        "lewm_sigreg_sft": "LeWM (SIGReg No-EMA)",
        "tdmpc2_v2": "TD-MPC2 (SimNorm MPPI)",
        "platonic_intact_zero": "INTACT-Zero (Platonic Lang)",
        "visual_intact_zero": "INTACT-Zero (Visual Goal)",
    }
    return names.get(key, fallback)


def _mini_name(key: str) -> str:
    names = {
        "flow_diffusion_v2": "Flow-Diffusion",
        "dino_wm_v2": "DINO-WM",
        "lewam_flow_sft": "LeWAM (Flow)",
        "lewam_steer_mpc_sft": "LeWAM (MPC)",
        "latentlab_gru_jepa": "LatentLab GRU *",
        "lewm_sigreg_sft": "LeWM (SFT)",
        "tdmpc2_v2": "TD-MPC2",
        "platonic_intact_zero": "INTACT-Zero",
    }
    return names.get(key, key)


def build_fig7_html(data: Dict[str, Any]) -> str:
    rows_list: List[Dict[str, Any]] = list(data["unified_leaderboard"])
    rows_by_key: Dict[str, Dict[str, Any]] = {r["key"]: r for r in rows_list}
    n_tasks = len(data["task_specs"])

    # Compute overall SVG height dynamically based on number of rows
    n_rows = len(rows_list)
    row_h = 38.0
    left_y0 = 62.0
    left_bottom = left_y0 + n_rows * row_h + 16.0
    svg_h = max(396.0, left_bottom + 8.0)

    svg_parts: List[str] = []

    # ---- LEFT PANEL: Unified Horizontal Ranked Leaderboard (x: 0..550) ----
    svg_parts.append(
        '<text x="0" y="18" font-size="14.5" font-weight="800" fill="#202124">'
        f"1. Unified {n_tasks}-Task Closed-Loop SR Acc (%) — All Models SFT</text>"
    )
    svg_parts.append(
        '<text x="0" y="36" font-size="11.4" fill="#5F6368">'
        "SR Acc = 0.45·Simple(5T) + 0.55·Hard(5T) · Locked 2.4k Transitions × 3 Seeds</text>"
    )

    bar_x0 = 264.0
    bar_max_w = 210.0
    max_val = max(60.0, min(100.0, ((max(r["sr_acc"] for r in rows_list) // 10) + 2) * 10.0))
    tick_step = 20 if max_val >= 60 else 10
    ticks = list(range(0, int(max_val) + 1, tick_step))

    # Vertical gridlines for left horizontal chart
    for tk in ticks:
        gx = bar_x0 + (tk / max_val) * bar_max_w
        stroke = "#DADCE0" if tk == 0 else "#ECEFF1"
        svg_parts.append(f'<line x1="{gx:.1f}" y1="{left_y0 - 8:.1f}" x2="{gx:.1f}" y2="{left_bottom - 14:.1f}" stroke="{stroke}" stroke-width="1"/>')
        svg_parts.append(f'<text x="{gx:.1f}" y="{left_bottom - 1:.1f}" text-anchor="middle" font-size="10.5" fill="#5F6368">{tk}%</text>')

    for idx, r in enumerate(rows_list):
        mk = r["key"]
        fill, tcol, bbg, blbl = _role_style(r.get("scope", "specialist"), mk)
        cy = left_y0 + idx * row_h
        bar_y = cy + 6.0
        bar_h = 22.0
        val = float(r["sr_acc"])
        bw = (val / max_val) * bar_max_w

        # Subtle alternating row band for effortless scanning
        if idx % 2 == 0:
            svg_parts.append(
                f'<rect x="0" y="{cy:.1f}" width="548" height="{row_h - 4:.1f}" rx="5" fill="#FAFBFD"/>'
            )

        # Role pill badge (x: 4..74)
        svg_parts.append(f'<rect x="4" y="{cy + 8:.1f}" width="72" height="18" rx="9" fill="{bbg}"/>')
        svg_parts.append(
            f'<text x="40" y="{cy + 20.5:.1f}" text-anchor="middle" font-size="9.6" font-weight="700" fill="{tcol}">{blbl}</text>'
        )

        # Full readable model name (x: 84..246)
        name_txt = _short_name(mk, r["display_name"])
        fw = "800" if r.get("scope") == "generalist" or mk.startswith("lewam") or idx < 2 else "600"
        svg_parts.append(
            f'<text x="84" y="{cy + 21.5:.1f}" font-size="11.6" font-weight="{fw}" fill="#202124">{name_txt}</text>'
        )

        # Horizontal rounded bar
        svg_parts.append(f'<path d="{_rounded_right_bar(bar_x0, bar_y, bw, bar_h, r=4.5)}" fill="{fill}"/>')

        # Direct value + latency readout on right of bar
        vx = bar_x0 + max(2.0, bw) + 7.0
        svg_parts.append(
            f'<text x="{vx:.1f}" y="{cy + 21.5:.1f}" font-size="11.8" font-weight="800" fill="{tcol}">{val:.1f}%</text>'
        )
        ms = float(r["step_latency_ms"])
        svg_parts.append(
            f'<text x="544" y="{cy + 21.0:.1f}" text-anchor="end" font-size="10.0" font-family="JetBrains Mono, monospace" fill="#5F6368">{ms:.1f}ms</text>'
        )

    # Vertical panel divider
    svg_parts.append(f'<line x1="564" y1="8" x2="564" y2="{svg_h - 6:.1f}" stroke="#E8EAED" stroke-width="1"/>')

    # ---- RIGHT PANEL: 3 Crystal-Clear Horizontal Mini-Sections (x: 582..872) ----
    svg_parts.append(
        '<text x="582" y="18" font-size="14.5" font-weight="800" fill="#202124">'
        "2. Where Each Paradigm Wins</text>"
    )
    svg_parts.append(
        '<text x="582" y="36" font-size="11.4" fill="#5F6368">'
        "Key families across Simple, Hard (incl. 14-DoF) &amp; OOD</text>"
    )

    # Pick top 5 distinct families cleanly (avoid duplicating both LeWAM or both INTACT modes)
    best_lewam_key = "lewam_flow_sft"
    if "lewam_steer_mpc_sft" in rows_by_key and "lewam_flow_sft" in rows_by_key:
        if rows_by_key["lewam_steer_mpc_sft"]["sr_acc"] > rows_by_key["lewam_flow_sft"]["sr_acc"]:
            best_lewam_key = "lewam_steer_mpc_sft"

    candidate_order = [
        "flow_diffusion_v2",
        "dino_wm_v2",
        best_lewam_key,
        "latentlab_gru_jepa",
        "lewm_sigreg_sft",
    ]
    focus_keys = [k for k in candidate_order if k in rows_by_key]

    sections = [
        ("Simple Tier (5 Tasks Avg)", "sim_simple_sr", 100.0),
        ("Hard Tier (5 Tasks · 7D & 14D)", "sim_hard_sr", 100.0),
        ("OOD & Unseen Paraphrase SR", "ood_or_unseen_sr", 100.0),
    ]

    sec_y = 62.0
    sec_gap = 114.0
    m_bar_x0 = 684.0
    m_bar_w = 148.0

    for s_idx, (s_title, field, s_max) in enumerate(sections):
        sy = sec_y + s_idx * sec_gap
        # Sort within each mini-section? Keep fixed order so eye compares same rows effortlessly!
        svg_parts.append(f'<text x="582" y="{sy:.1f}" font-size="11.8" font-weight="800" fill="#202124">{s_title}</text>')
        best_val = max(float(rows_by_key[k][field]) for k in focus_keys)

        for r_i, fk in enumerate(focus_keys):
            rr = rows_by_key[fk]
            fill, tcol, _, _ = _role_style(rr.get("scope", "specialist"), fk)
            val = float(rr[field])
            ry = sy + 10.0 + r_i * 17.5
            bw = (val / s_max) * m_bar_w
            is_top = abs(val - best_val) < 1e-6 and val > 0

            svg_parts.append(
                f'<text x="582" y="{ry + 10.5:.1f}" font-size="10.4" font-weight="{"800" if is_top else "600"}" '
                f'fill="{tcol if is_top else "#3C4043"}">{_mini_name(fk)}</text>'
            )
            # Subtle background track
            svg_parts.append(f'<rect x="{m_bar_x0:.1f}" y="{ry:.1f}" width="{m_bar_w:.1f}" height="12.5" rx="3" fill="#F1F3F4"/>')
            svg_parts.append(f'<path d="{_rounded_right_bar(m_bar_x0, ry, bw, 12.5, r=3.0)}" fill="{fill}"/>')
            svg_parts.append(
                f'<text x="872" y="{ry + 10.5:.1f}" text-anchor="end" font-size="10.5" '
                f'font-weight="{"800" if is_top else "700"}" fill="{tcol if is_top else "#5F6368"}">{val:.1f}%</text>'
            )

    svg_html = f'<svg viewBox="0 0 872 {svg_h:.0f}" xmlns="http://www.w3.org/2000/svg">{"".join(svg_parts)}</svg>'

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{_font_css()}</style></head><body>
  <div class="viz-card" id="card">
    <div class="vh">
      <h3>LatentBench-Robo v2.0: Unified SFT Leaderboard (10 Tasks)</h3>
      <span class="pill">Robo-Std · 128px Dual-Cam + 8D Proprio</span>
    </div>
    <div class="legend">
      <span class="li"><span class="sw" style="background:#5F6368"></span>Baseline (Non-JEPA · SFT)</span>
      <span class="li"><span class="sw" style="background:#1F9D55"></span>Community Specialist (SFT)</span>
      <span class="li"><span class="sw" style="background:#0D9488"></span>LeWAM Specialist (Flow-JEPA · SFT)</span>
      <span class="li"><span class="sw" style="background:#1A73E8"></span>Generalist * (Cross-Domain · SFT)</span>
    </div>
    {svg_html}
    <div class="src-row">
      <b>LatentLab</b>
      <span>benchmarks/v20_robo_v2_with_lewam_sft.json · All methods trained with matched-budget SFT (2.4k frames × 3 seeds)</span>
    </div>
    <p class="cap">
      Figure 7 (LatentBench-Robo v2.0 · 10 JEPA-Tailored 3D MuJoCo Tasks × 3 Seeds on 4× H200). Every community robotics specialist (DINO-WM, LeWAM, LeWM, TD-MPC2, INTACT-Zero), cross-domain generalist (LatentLab HA-CALI + GRU *), and non-JEPA reference baseline (Flow-Diffusion) is compared under identical SFT data and training steps across 5 Simple diagnostic tasks (Distractor, HazardZone, Antonym Bifurcation, Camera Blackout, CamShift) and 5 Hard tasks (CausalLock Door, 2-Stage Stack, 7-DoF SE(3) Perturb, Clutter PickPlace, 14-DoF Bimanual SyncLift).
    </p>
  </div>
</body></html>"""


def main() -> None:
    src = BENCH_JSON if BENCH_JSON.exists() else FALLBACK_JSON
    data = json.loads(src.read_text())
    html = build_fig7_html(data)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 980, "height": 860}, device_scale_factor=2)
        page.set_content(html, wait_until="networkidle")
        page.evaluate("document.fonts.ready")
        page.locator("#card").screenshot(path=str(OUT_PNG))
        browser.close()
    print(f"[Rendered from {src.name}] -> {OUT_PNG}")


if __name__ == "__main__":
    main()
