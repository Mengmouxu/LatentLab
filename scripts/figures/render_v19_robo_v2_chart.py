"""Render Style-Matched Editorial Bar Chart for LatentBench-Robo v2.0 (`assets/fig_7_latentbench_robo_v2.png`).

Strictly matches the editorial SVG + Hanken Grotesk + rounded-top bar aesthetic of
`assets/fig_1..6_*.png` (920px card @ 2x DPR = 1840px wide, pure `#FFFFFF` canvas,
no vertical y-axis spine, subtle `#E8EAED` horizontal gridlines, top-right pill badge,
and bottom `LatentLab` source rule).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
FONTS = ASSETS / "fonts"
BENCH_JSON = ROOT / "benchmarks" / "v19_robo_v2_jepa_suite.json"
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
      flex-wrap: wrap;
      align-items: center;
      gap: 15px;
      margin-top: 12px;
      margin-bottom: 16px;
    }}
    .li {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 12.6px;
      font-weight: 500;
      color: #202124;
    }}
    .sw {{
      width: 11px;
      height: 11px;
      border-radius: 2.5px;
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
      font-size: 12.3px;
      color: #5F6368;
    }}
    .src-row b {{
      color: #202124;
      font-weight: 700;
    }}
    .cap {{
      margin-top: 8px;
      font-size: 12.6px;
      line-height: 1.48;
      color: #5F6368;
    }}
    """


def _rounded_top_bar(x: float, base: float, top: float, w: float, r: float = 5.0) -> str:
    bh = max(0.0, base - top)
    if bh < 1.5:
        return f"M{x:.1f},{base:.1f} H{x + w:.1f} V{base - 1.8:.1f} H{x:.1f} Z"
    rr = min(r, bh / 2.0, w / 2.0)
    t = base - bh
    return (
        f"M{x:.2f},{base:.2f} "
        f"V{t + rr:.2f} "
        f"a{rr:.2f},{rr:.2f} 0 0 1 {rr:.2f},-{rr:.2f} "
        f"H{x + w - rr:.2f} "
        f"a{rr:.2f},{rr:.2f} 0 0 1 {rr:.2f},{rr:.2f} "
        f"V{base:.2f} Z"
    )


def build_fig7_html(data: Dict[str, Any]) -> str:
    rows_list: List[Dict[str, Any]] = list(data["unified_leaderboard"])
    rows: Dict[str, Dict[str, Any]] = {r["key"]: r for r in rows_list}
    n_tasks = len(data["task_specs"])

    style_map: Dict[str, Tuple[str, str, str, bool]] = {
        "latentlab_gru_jepa": ("HA-CALI+GRU *", "#1A73E8", "#1A73E8", True),
        "dino_wm_v2": ("DINO-WM v2", "#1F9D55", "#1F9D55", True),
        "platonic_intact_zero": ("INTACT-0 (Lang)", "#C96442", "#C96442", True),
        "visual_intact_zero": ("INTACT-0 (Vis)", "#E67C59", "#B45309", False),
        "tdmpc2_v2": ("TD-MPC2 v2", "#0F766E", "#0F766E", False),
        "flow_diffusion_v2": ("Flow-Diff (PL)", "#5F6368", "#3C4043", False),
    }

    y_top, y_base = 82.0, 294.0
    h_plot = y_base - y_top
    max_sr = max(60.0, min(100.0, ((max(r["sr_acc"] for r in rows_list) // 10) + 2) * 10.0))
    left_ticks = [int(t) for t in range(20, int(max_sr) + 1, 20)]

    svg_parts: List[str] = []

    # Panel headers
    svg_parts.append(
        '<text x="0" y="18" font-size="14.5" font-weight="700" fill="#202124">'
        f"Unified {n_tasks}-Task Closed-Loop SR Acc (%)</text>"
    )
    svg_parts.append(
        '<text x="0" y="36" font-size="11.5" fill="#5F6368">'
        "128px Dual-Cam + 8D Proprio (3 Seeds) · * = Cross-Domain Generalist</text>"
    )
    svg_parts.append(
        '<text x="456" y="18" font-size="14.5" font-weight="700" fill="#202124">'
        "Tier, OOD/Unseen &amp; Speed Breakdown</text>"
    )
    svg_parts.append(
        '<text x="456" y="36" font-size="11.5" fill="#5F6368">'
        "5 Simple · 5 Hard (incl. 14-DoF Bimanual) · OOD/Unseen SR · Speed (0–100)</text>"
    )

    # Left panel gridlines (x in [0, 420])
    for tick in left_ticks:
        yy = y_base - (tick / max_sr) * h_plot
        svg_parts.append(f'<line x1="0" y1="{yy:.1f}" x2="420" y2="{yy:.1f}" stroke="#E8EAED" stroke-width="1"/>')
        svg_parts.append(f'<text x="0" y="{yy - 4:.1f}" font-size="11" fill="#5F6368">{tick}%</text>')
    svg_parts.append(f'<line x1="0" y1="{y_base:.1f}" x2="420" y2="{y_base:.1f}" stroke="#DADCE0" stroke-width="1.2"/>')

    # Left panel bars sorted by SR Acc descending
    bar_w = 40.0
    gap = 20.0
    total_w = len(rows_list) * bar_w + (len(rows_list) - 1) * gap
    cur_x = 34.0 + max(0.0, (386.0 - total_w) / 2.0)

    for r in rows_list:
        mk = r["key"]
        lbl, fill, txt_col, is_hi = style_map[mk]
        val = float(r["sr_acc"])
        bx = cur_x
        by = y_base - (val / max_sr) * h_plot
        svg_parts.append(f'<path d="{_rounded_top_bar(bx, y_base, by, bar_w, r=4.5)}" fill="{fill}"/>')
        fw = "800" if is_hi else "700"
        svg_parts.append(
            f'<text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" '
            f'font-size="11.0" font-weight="{fw}" fill="{txt_col}" '
            f'style="paint-order:stroke;stroke:#FFFFFF;stroke-width:3px;stroke-linejoin:round;">{val:.1f}%</text>'
        )
        # Scope badge inside/above x-axis
        scope_tag = "GEN *" if r["scope"] == "generalist" else ("PL" if r["scope"] == "pass_line" else "SPEC")
        svg_parts.append(
            f'<text x="{bx + bar_w / 2:.1f}" y="{y_top - 12:.1f}" text-anchor="middle" '
            f'font-size="9.0" font-weight="700" fill="{txt_col if r["scope"] == "generalist" else "#80868B"}">{scope_tag}</text>'
        )
        lx = bx + bar_w / 2.0 + 4.0
        ly = y_base + 14.0
        svg_parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="end" font-size="11.2" '
            f'font-weight="{fw}" fill="{txt_col if is_hi else "#202124"}" '
            f'transform="rotate(-32 {lx:.1f} {ly:.1f})">{lbl}</text>'
        )
        cur_x += bar_w + gap

    # Right panel (x in [456, 872]): 4 grouped probes for 4 key families
    right_max = 100.0
    for tick in (25, 50, 75, 100):
        yy = y_base - (tick / right_max) * h_plot
        svg_parts.append(f'<line x1="456" y1="{yy:.1f}" x2="872" y2="{yy:.1f}" stroke="#E8EAED" stroke-width="1"/>')
        svg_parts.append(f'<text x="456" y="{yy - 4:.1f}" font-size="11" fill="#5F6368">{tick}</text>')
    svg_parts.append(f'<line x1="456" y1="{y_base:.1f}" x2="872" y2="{y_base:.1f}" stroke="#DADCE0" stroke-width="1.2"/>')

    r_gru = rows["latentlab_gru_jepa"]
    r_dw = rows["dino_wm_v2"]
    r_iz = rows["platonic_intact_zero"]
    r_fl = rows["flow_diffusion_v2"]

    groups = [
        (
            "Simple (5T)",
            f"Best {max(r_gru['sim_simple_sr'], r_dw['sim_simple_sr'], r_iz['sim_simple_sr'], r_fl['sim_simple_sr']):.1f}%",
            "#1F9D55",
            [
                (r_gru["sim_simple_sr"], "#1A73E8", "#1A73E8"),
                (r_dw["sim_simple_sr"], "#1F9D55", "#1F9D55"),
                (r_iz["sim_simple_sr"], "#C96442", "#C96442"),
                (r_fl["sim_simple_sr"], "#5F6368", "#5F6368"),
            ],
        ),
        (
            "Hard (5T)",
            f"Best {max(r_gru['sim_hard_sr'], r_dw['sim_hard_sr'], r_iz['sim_hard_sr'], r_fl['sim_hard_sr']):.1f}%",
            "#3C4043",
            [
                (r_gru["sim_hard_sr"], "#1A73E8", "#1A73E8"),
                (r_dw["sim_hard_sr"], "#1F9D55", "#1F9D55"),
                (r_iz["sim_hard_sr"], "#C96442", "#C96442"),
                (r_fl["sim_hard_sr"], "#5F6368", "#5F6368"),
            ],
        ),
        (
            "OOD / Unseen",
            f"Best {max(r_gru['ood_or_unseen_sr'], r_dw['ood_or_unseen_sr'], r_iz['ood_or_unseen_sr'], r_fl['ood_or_unseen_sr']):.1f}%",
            "#1A73E8",
            [
                (r_gru["ood_or_unseen_sr"], "#1A73E8", "#1A73E8"),
                (r_dw["ood_or_unseen_sr"], "#1F9D55", "#1F9D55"),
                (r_iz["ood_or_unseen_sr"], "#C96442", "#C96442"),
                (r_fl["ood_or_unseen_sr"], "#5F6368", "#5F6368"),
            ],
        ),
        (
            "Speed Score",
            f"GRU* {r_gru['step_latency_ms']:.1f} ms",
            "#1A73E8",
            [
                (r_gru["speed_score"], "#1A73E8", "#1A73E8"),
                (r_dw["speed_score"], "#1F9D55", "#1F9D55"),
                (r_iz["speed_score"], "#C96442", "#C96442"),
                (r_fl["speed_score"], "#5F6368", "#5F6368"),
            ],
        ),
    ]

    gx_centers = [516.0, 616.0, 716.0, 816.0]
    g_bw = 16.0
    g_gap = 4.0
    for g_idx, (g_title, g_sub, g_sub_col, bars) in enumerate(groups):
        cx = gx_centers[g_idx]
        tw = len(bars) * g_bw + (len(bars) - 1) * g_gap
        sx = cx - tw / 2.0
        for b_idx, (val, fill, tcol) in enumerate(bars):
            bx = sx + b_idx * (g_bw + g_gap)
            by = y_base - (val / right_max) * h_plot
            svg_parts.append(f'<path d="{_rounded_top_bar(bx, y_base, by, g_bw, r=3.2)}" fill="{fill}"/>')
            svg_parts.append(
                f'<text x="{bx + g_bw / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" '
                f'font-size="9.0" font-weight="700" fill="{tcol}" '
                f'style="paint-order:stroke;stroke:#FFFFFF;stroke-width:2.5px;">{val:.0f}</text>'
            )
        svg_parts.append(
            f'<text x="{cx:.1f}" y="{y_base + 18:.1f}" text-anchor="middle" font-size="11.4" font-weight="700" fill="#202124">{g_title}</text>'
        )
        svg_parts.append(
            f'<text x="{cx:.1f}" y="{y_base + 34:.1f}" text-anchor="middle" font-size="10.0" font-weight="700" fill="{g_sub_col}">{g_sub}</text>'
        )

    svg_html = f'<svg viewBox="0 0 872 362" xmlns="http://www.w3.org/2000/svg">{"".join(svg_parts)}</svg>'

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{_font_css()}</style></head><body>
  <div class="viz-card" id="card">
    <div class="vh">
      <h3>LatentBench-Robo v2.0: {n_tasks} JEPA-Tailored 3D MuJoCo Tasks</h3>
      <span class="pill">Robo-Std · 128px Dual-Cam + 8D Proprio</span>
    </div>
    <div class="legend">
      <span class="li"><span class="sw" style="background:#1A73E8"></span>LatentLab HA-CALI+GRU * (Generalist)</span>
      <span class="li"><span class="sw" style="background:#1F9D55"></span>DINO-WM v2 (Frozen DINOv2)</span>
      <span class="li"><span class="sw" style="background:#C96442"></span>INTACT-Zero (Community · Lang)</span>
      <span class="li"><span class="sw" style="background:#E67C59"></span>INTACT-Zero (Visual Goal)</span>
      <span class="li"><span class="sw" style="background:#0F766E"></span>TD-MPC2 v2 (SimNorm MPPI)</span>
      <span class="li"><span class="sw" style="background:#5F6368"></span>Flow-Diffusion (Pass Line)</span>
    </div>
    {svg_html}
    <div class="src-row">
      <b>LatentLab</b>
      <span>benchmarks/v19_robo_v2_jepa_suite.json · * = Cross-Domain Generalist · Unmarked = Robo Specialist</span>
    </div>
    <p class="cap">
      Figure 7 (LatentBench-Robo v2.0 · 10 JEPA-Tailored Tasks × 3 Seeds on 4× H200). Standardized Robo-Std interface (128×128 independent agentview + wrist cameras, 8D proprioception, 4D/7D/8D actions, zero external downloads) across 5 Simple diagnostic tasks (Distractor, HazardZone, Antonym Bifurcation, Camera Blackout Occlusion, CamShift) and 5 Hard tasks (CausalLock Door, 2-Stage Stack, 7-DoF SE(3) Perturb, Clutter PickPlace, 14-DoF Bimanual SyncLift).
    </p>
  </div>
</body></html>"""


def main() -> None:
    data = json.loads(BENCH_JSON.read_text())
    html = build_fig7_html(data)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 980, "height": 760}, device_scale_factor=2)
        page.set_content(html, wait_until="networkidle")
        page.evaluate("document.fonts.ready")
        page.locator("#card").screenshot(path=str(OUT_PNG))
        browser.close()
    print(f"[Rendered] -> {OUT_PNG}")


if __name__ == "__main__":
    main()
