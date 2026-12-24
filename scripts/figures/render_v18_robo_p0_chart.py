"""Render Style-Matched Editorial Bar Chart for LatentBench-Robo P0 (`assets/fig_6_latentbench_robo_p0.png`).

Strictly matches the editorial SVG + Hanken Grotesk + rounded-top bar aesthetic of
`assets/fig_1..5_*.png` (920px card @ 2x DPR = 1840px wide, pure `#FFFFFF` canvas,
no vertical y-axis spine, subtle `#E8EAED` horizontal gridlines, top-right pill badge,
and bottom `LatentLab` source rule).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
FONTS = ASSETS / "fonts"
BENCH_JSON = ROOT / "benchmarks" / "v18_robo_p0_community_suite.json"
OUT_PNG = ASSETS / "fig_6_latentbench_robo_p0.png"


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
      font-size: 21px;
      font-weight: 800;
      letter-spacing: -0.022em;
      color: #202124;
      line-height: 1.24;
    }}
    .pill {{
      background: #E8F0FE;
      color: #1967D2;
      font-size: 12.5px;
      font-weight: 700;
      padding: 5px 13px;
      border-radius: 999px;
      white-space: nowrap;
    }}
    .legend {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 16px;
      margin-top: 12px;
      margin-bottom: 18px;
    }}
    .li {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 13px;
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
      font-size: 12.5px;
      color: #5F6368;
    }}
    .src-row b {{
      color: #202124;
      font-weight: 700;
    }}
    .cap {{
      margin-top: 8px;
      font-size: 12.8px;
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


def build_fig6_html(data: Dict) -> str:
    rows: Dict[str, Dict] = {r["key"]: r for r in data["robo_leaderboard_scored_summary"]}

    # Left Panel: Pure Closed-Loop Success Rate (SR Acc %, 0-40%) grouped strictly by Track
    # Each group: (track_tag, [(label, sr_acc, fill, txt_col, is_hi), ...])
    track_groups: List[Tuple[str, List[Tuple[str, float, str, str, bool]]]] = [
        (
            "A·ZS",
            [
                ("CV Servo", rows["passline_classical_mpc"]["acc"], "#9AA0A6", "#5F6368", False),
            ],
        ),
        (
            "B·Frozen+SFT",
            [
                ("DINO-WM", rows["dino_wm_frozen"]["acc"], "#1F9D55", "#1F9D55", True),
                ("V-JEPA 2", rows["vjepa2_ac_frozen"]["acc"], "#0F766E", "#0F766E", False),
            ],
        ),
        (
            "C1·Scratch JEPA+SFT",
            [
                ("HA-CALI", rows["latentlab_jepa_sft"]["acc"], "#1A73E8", "#1A73E8", True),
                ("Full JEPA", rows["latentlab_jepa_modular"]["acc"], "#4D8DF0", "#1967D2", True),
                ("INTACT-0", rows["intact_zero_direct"]["acc"], "#C96442", "#C96442", True),
            ],
        ),
        (
            "C2·Non-JEPA",
            [
                ("1B DiT", rows["passline_dit_1b"]["acc"], "#5F6368", "#3C4043", False),
                ("Pixel RL", rows["passline_rl"]["acc"], "#8C939A", "#5F6368", False),
                ("TD-MPC2", rows["tdmpc2_simnorm"]["acc"], "#8C939A", "#5F6368", False),
            ],
        ),
        (
            "D·NoSFT",
            [
                ("LeWM", rows["lewm_sigreg"]["acc"], "#202124", "#202124", False),
            ],
        ),
    ]

    # Layout coordinates inside 872 x 375 viewBox
    # Left panel: x in [0, 504], Right panel: x in [540, 872]
    y_top, y_base = 88.0, 298.0
    h_plot = y_base - y_top
    left_max = 40.0

    svg_parts: List[str] = []

    # Panel headers
    svg_parts.append(
        '<text x="0" y="18" font-size="14.5" font-weight="700" fill="#202124">'
        "Closed-Loop Success Rate (SR Acc %, Grouped by Track)</text>"
    )
    svg_parts.append(
        '<text x="0" y="36" font-size="11.5" fill="#5F6368">'
        "Per-Task Specialists (2.6k frames, 3 seeds) · Track G Multi-Task Generalist: Open P1</text>"
    )
    svg_parts.append(
        '<text x="540" y="18" font-size="14.5" font-weight="700" fill="#202124">'
        "Per-Task SR (%) &amp; Inference Speed</text>"
    )
    svg_parts.append(
        '<text x="540" y="36" font-size="11.5" fill="#5F6368">'
        "3D Grasp (%) · Surface Wipe (%) · Speed Score (0–100)</text>"
    )

    # Left gridlines (0, 10, 20, 30, 40%)
    for tick in (10, 20, 30, 40):
        yy = y_base - (tick / left_max) * h_plot
        svg_parts.append(f'<line x1="0" y1="{yy:.1f}" x2="504" y2="{yy:.1f}" stroke="#E8EAED" stroke-width="1"/>')
        svg_parts.append(f'<text x="0" y="{yy - 4:.1f}" font-size="11" fill="#5F6368">{tick}%</text>')
    svg_parts.append(f'<line x1="0" y1="{y_base:.1f}" x2="504" y2="{y_base:.1f}" stroke="#DADCE0" stroke-width="1.2"/>')

    # Compute grouped bar x positions with small inter-group gaps and dashed dividers
    bar_w = 27.0
    in_gap = 7.0
    grp_gap = 20.0
    total_bars = sum(len(g[1]) for g in track_groups)
    total_w_used = (
        total_bars * bar_w
        + sum(max(0, len(g[1]) - 1) * in_gap for g in track_groups)
        + (len(track_groups) - 1) * grp_gap
    )
    cur_x = 30.0 + max(0.0, (472.0 - total_w_used) / 2.0)

    for g_idx, (t_tag, items) in enumerate(track_groups):
        gx_start = cur_x
        for lbl, val, fill, txt_col, is_hi in items:
            bx = cur_x
            by = y_base - (val / left_max) * h_plot
            svg_parts.append(f'<path d="{_rounded_top_bar(bx, y_base, by, bar_w, r=4.0)}" fill="{fill}"/>')
            fw = "800" if is_hi else "700"
            svg_parts.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" '
                f'font-size="10.4" font-weight="{fw}" fill="{txt_col}" '
                f'style="paint-order:stroke;stroke:#FFFFFF;stroke-width:3px;stroke-linejoin:round;">{val:.1f}%</text>'
            )
            lx = bx + bar_w / 2.0 + 3.0
            ly = y_base + 14.0
            svg_parts.append(
                f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="end" font-size="11.0" '
                f'font-weight="{fw}" fill="{txt_col if is_hi else "#202124"}" '
                f'transform="rotate(-36 {lx:.1f} {ly:.1f})">{lbl}</text>'
            )
            cur_x += bar_w + in_gap
        gx_end = cur_x - in_gap
        gx_mid = 0.5 * (gx_start + gx_end)
        # Track group pill header above bars
        svg_parts.append(
            f'<text x="{gx_mid:.1f}" y="{y_top - 22:.1f}" text-anchor="middle" '
            f'font-size="9.6" font-weight="700" fill="#5F6368">{t_tag}</text>'
        )
        if g_idx < len(track_groups) - 1:
            div_x = gx_end + grp_gap / 2.0
            svg_parts.append(
                f'<line x1="{div_x:.1f}" y1="{y_top - 14:.1f}" x2="{div_x:.1f}" y2="{y_base:.1f}" '
                f'stroke="#DADCE0" stroke-width="1" stroke-dasharray="3 3"/>'
            )
        cur_x = gx_end + grp_gap

    # Right panel: 3 grouped comparisons (scale 0..100)
    right_max = 100.0
    for tick in (25, 50, 75, 100):
        yy = y_base - (tick / right_max) * h_plot
        svg_parts.append(f'<line x1="540" y1="{yy:.1f}" x2="872" y2="{yy:.1f}" stroke="#E8EAED" stroke-width="1"/>')
        svg_parts.append(f'<text x="540" y="{yy - 4:.1f}" font-size="11" fill="#5F6368">{tick}</text>')
    svg_parts.append(f'<line x1="540" y1="{y_base:.1f}" x2="872" y2="{y_base:.1f}" stroke="#DADCE0" stroke-width="1.2"/>')

    iz = rows["intact_zero_direct"]
    dw = rows["dino_wm_frozen"]
    vj = rows["vjepa2_ac_frozen"]
    fj = rows["latentlab_jepa_modular"]

    groups = [
        (
            "3D Grasp (Lift %)",
            "INTACT 11.9% vs 0%",
            "#1A73E8",
            [
                (iz["per_task_sr"]["panda_lift_3d"], "#C96442", "#C96442"),
                (vj["per_task_sr"]["panda_lift_3d"], "#0F766E", "#0F766E"),
                (dw["per_task_sr"]["panda_lift_3d"], "#1F9D55", "#5F6368"),
                (fj["per_task_sr"]["panda_lift_3d"], "#1A73E8", "#1A73E8"),
            ],
        ),
        (
            "Surface Wipe (%)",
            "DINO-WM leads 40.5%",
            "#1F9D55",
            [
                (iz["per_task_sr"]["panda_wipe_3d"], "#C96442", "#5F6368"),
                (vj["per_task_sr"]["panda_wipe_3d"], "#0F766E", "#0F766E"),
                (dw["per_task_sr"]["panda_wipe_3d"], "#1F9D55", "#1F9D55"),
                (fj["per_task_sr"]["panda_wipe_3d"], "#1A73E8", "#1A73E8"),
            ],
        ),
        (
            "Speed Score",
            "1.31 ms · 763 Hz",
            "#C96442",
            [
                (iz["speed"], "#C96442", "#C96442"),
                (vj["speed"], "#0F766E", "#0F766E"),
                (dw["speed"], "#1F9D55", "#1F9D55"),
                (fj["speed"], "#1A73E8", "#1A73E8"),
            ],
        ),
    ]

    gx_centers = [600.0, 712.0, 824.0]
    g_bw = 18.0
    g_gap = 4.5
    for g_idx, (g_title, g_sub, g_sub_col, bars) in enumerate(groups):
        cx = gx_centers[g_idx]
        total_w = len(bars) * g_bw + (len(bars) - 1) * g_gap
        sx = cx - total_w / 2.0
        for b_idx, (val, fill, tcol) in enumerate(bars):
            bx = sx + b_idx * (g_bw + g_gap)
            by = y_base - (val / right_max) * h_plot
            svg_parts.append(f'<path d="{_rounded_top_bar(bx, y_base, by, g_bw, r=3.5)}" fill="{fill}"/>')
            lbl_txt = f"{val:.1f}"
            svg_parts.append(
                f'<text x="{bx + g_bw / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" '
                f'font-size="9.5" font-weight="700" fill="{tcol}" '
                f'style="paint-order:stroke;stroke:#FFFFFF;stroke-width:2.5px;">{lbl_txt}</text>'
            )
        svg_parts.append(
            f'<text x="{cx:.1f}" y="{y_base + 18:.1f}" text-anchor="middle" font-size="11.6" font-weight="700" fill="#202124">{g_title}</text>'
        )
        svg_parts.append(
            f'<text x="{cx:.1f}" y="{y_base + 34:.1f}" text-anchor="middle" font-size="10.2" font-weight="700" fill="{g_sub_col}">{g_sub}</text>'
        )

    svg_html = f'<svg viewBox="0 0 872 362" xmlns="http://www.w3.org/2000/svg">{"".join(svg_parts)}</svg>'

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{_font_css()}</style></head><body>
  <div class="viz-card" id="card">
    <div class="vh">
      <h3>LatentBench-Robo: Track-Separated Closed-Loop Success Rate</h3>
      <span class="pill">Per-Task Specialists · Track G Open</span>
    </div>
    <div class="legend">
      <span class="li"><span class="sw" style="background:#9AA0A6"></span>Track A: Zero-Shot / Zero-Train</span>
      <span class="li"><span class="sw" style="background:#1F9D55"></span>Track B: Frozen DINOv2 + SFT</span>
      <span class="li"><span class="sw" style="background:#0F766E"></span>Track B: Frozen V-JEPA 2 + SFT</span>
      <span class="li"><span class="sw" style="background:#1A73E8"></span>Track C1: Scratch JEPA + SFT</span>
      <span class="li"><span class="sw" style="background:#C96442"></span>Track C1: INTACT-Zero (1.31 ms)</span>
      <span class="li"><span class="sw" style="background:#5F6368"></span>Track C2: Non-JEPA (DiT / RL)</span>
      <span class="li"><span class="sw" style="background:#202124"></span>Track D: Unsupervised No-SFT (LeWM)</span>
    </div>
    {svg_html}
    <div class="src-row">
      <b>LatentLab</b>
      <span>benchmarks/v18_robo_p0_community_suite.json · Primary metric: SR Acc % (0.45·Simple + 0.55·Hard)</span>
    </div>
    <p class="cap">
      Figure 6 (LatentBench-Robo Track-Separated Evaluation, 2.6k Offline Frames × 3 Seeds). Left: Pure Closed-Loop Success Rate (SR Acc %, strictly separated from speed/safety composite scores) grouped by training regime — Track A Zero-Shot, Track B Frozen Pretrained + SFT, Track C1 From-Scratch JEPA + SFT, Track C2 Non-JEPA Pass Lines, and Track D Unsupervised No-SFT (all per-task specialists; single-weight Multi-Task Generalists are reserved in open Track G). Right: Per-task SR &amp; speed niches across INTACT-Zero, V-JEPA 2-AC, DINO-WM, and Full Modular JEPA.
    </p>
  </div>
</body></html>"""


def main() -> None:
    data = json.loads(BENCH_JSON.read_text())
    html = build_fig6_html(data)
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
