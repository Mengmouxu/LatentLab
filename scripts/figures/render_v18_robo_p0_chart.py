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

    # Left Panel: Overall Score sorted ascending across 11 key models
    left_specs: List[Tuple[str, float, str, str, bool]] = [
        ("V-JEPA 2", rows["vjepa2_ac_frozen"]["overall"], "#0F766E", "#0F766E", False),
        ("LeWM", rows["lewm_sigreg"]["overall"], "#202124", "#202124", False),
        ("TD-MPC2", rows["tdmpc2_simnorm"]["overall"], "#202124", "#202124", False),
        ("INTACT+CEM", rows["intact_zero_local_cem"]["overall"], "#D98C70", "#B24829", False),
        ("Pixel RL", rows["passline_rl"]["overall"], "#B4B9BE", "#5F6368", False),
        ("INTACT-Zero", rows["intact_zero_direct"]["overall"], "#C96442", "#C96442", True),
        ("CV Servo", rows["passline_classical_mpc"]["overall"], "#B4B9BE", "#5F6368", False),
        ("DINO-WM", rows["dino_wm_frozen"]["overall"], "#1F9D55", "#1F9D55", True),
        ("1B DiT", rows["passline_dit_1b"]["overall"], "#8C939A", "#3C4043", False),
        ("HA-CALI", rows["latentlab_jepa_sft"]["overall"], "#4D8DF0", "#1967D2", False),
        ("Full JEPA", rows["latentlab_jepa_modular"]["overall"], "#1A73E8", "#1A73E8", True),
    ]

    # Layout coordinates inside 872 x 375 viewBox
    # Left panel: x in [0, 498], Right panel: x in [536, 872]
    y_top, y_base = 82.0, 298.0
    h_plot = y_base - y_top
    left_max = 60.0

    svg_parts: List[str] = []

    # Panel headers
    svg_parts.append(
        '<text x="0" y="18" font-size="14.5" font-weight="700" fill="#202124">'
        "Overall Score Across 5 Real 3D Panda Tasks (0–100)</text>"
    )
    svg_parts.append(
        '<text x="0" y="36" font-size="11.8" fill="#5F6368">'
        "Higher is better · 2.6k offline transitions · 3 seeds (42, 123, 2026)</text>"
    )
    svg_parts.append(
        '<text x="536" y="18" font-size="14.5" font-weight="700" fill="#202124">'
        "Complementary Strengths Across Families</text>"
    )
    svg_parts.append(
        '<text x="536" y="36" font-size="11.8" fill="#5F6368">'
        "3D Grasp (%) · Surface Wipe (%) · Speed Score (0–100)</text>"
    )

    # Left gridlines (0, 20, 40, 60)
    for tick in (20, 40, 60):
        yy = y_base - (tick / left_max) * h_plot
        svg_parts.append(f'<line x1="0" y1="{yy:.1f}" x2="498" y2="{yy:.1f}" stroke="#E8EAED" stroke-width="1"/>')
        svg_parts.append(f'<text x="0" y="{yy - 5:.1f}" font-size="11.5" fill="#5F6368">{tick}</text>')
    svg_parts.append(f'<line x1="0" y1="{y_base:.1f}" x2="498" y2="{y_base:.1f}" stroke="#DADCE0" stroke-width="1.2"/>')

    # Dashed 1B DiT pass-line gate at 40.0
    dit_y = y_base - (rows["passline_dit_1b"]["overall"] / left_max) * h_plot
    svg_parts.append(
        f'<line x1="26" y1="{dit_y:.1f}" x2="498" y2="{dit_y:.1f}" stroke="#9AA0A6" stroke-width="1.2" stroke-dasharray="4 4"/>'
    )

    # Left bars
    n_l = len(left_specs)
    x_start, x_end = 26.0, 494.0
    slot_w = (x_end - x_start) / n_l
    bar_w = slot_w * 0.68
    for i, (lbl, val, fill, txt_col, is_hi) in enumerate(left_specs):
        bx = x_start + i * slot_w + (slot_w - bar_w) / 2.0
        by = y_base - (val / left_max) * h_plot
        svg_parts.append(f'<path d="{_rounded_top_bar(bx, y_base, by, bar_w, r=4.5)}" fill="{fill}"/>')
        fw = "800" if is_hi else "700"
        svg_parts.append(
            f'<text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" '
            f'font-size="11.2" font-weight="{fw}" fill="{txt_col}" '
            f'style="paint-order:stroke;stroke:#FFFFFF;stroke-width:3px;stroke-linejoin:round;">{val:.1f}</text>'
        )
        lx = bx + bar_w / 2.0 + 3.0
        ly = y_base + 14.0
        svg_parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="end" font-size="11.5" '
            f'font-weight="{fw}" fill="{txt_col if is_hi else "#202124"}" '
            f'transform="rotate(-36 {lx:.1f} {ly:.1f})">{lbl}</text>'
        )

    # Right panel: 3 grouped comparisons (scale 0..100)
    right_max = 100.0
    for tick in (25, 50, 75, 100):
        yy = y_base - (tick / right_max) * h_plot
        svg_parts.append(f'<line x1="536" y1="{yy:.1f}" x2="872" y2="{yy:.1f}" stroke="#E8EAED" stroke-width="1"/>')
        svg_parts.append(f'<text x="536" y="{yy - 5:.1f}" font-size="11.5" fill="#5F6368">{tick}</text>')
    svg_parts.append(f'<line x1="536" y1="{y_base:.1f}" x2="872" y2="{y_base:.1f}" stroke="#DADCE0" stroke-width="1.2"/>')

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

    gx_centers = [598.0, 712.0, 826.0]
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
      <h3>LatentBench-Robo: P0 community world models &amp; INTACT-Zero</h3>
      <span class="pill">Sub-Benchmark · Robo P0</span>
    </div>
    <div class="legend">
      <span class="li"><span class="sw" style="background:#9AA0A6"></span>Non-JEPA Pass Lines (RL / Servo / DiT)</span>
      <span class="li"><span class="sw" style="background:#202124"></span>Offline Pixel WM (LeWM / TD-MPC2)</span>
      <span class="li"><span class="sw" style="background:#C96442"></span>INTACT-Zero (Community · 1.31 ms)</span>
      <span class="li"><span class="sw" style="background:#0F766E"></span>V-JEPA 2-AC (Frozen ViT-g)</span>
      <span class="li"><span class="sw" style="background:#1F9D55"></span>DINO-WM (Frozen DINOv2)</span>
      <span class="li"><span class="sw" style="background:#1A73E8"></span>LatentLab Modular JEPA (48.4)</span>
    </div>
    {svg_html}
    <div class="src-row">
      <b>LatentLab</b>
      <span>benchmarks/v18_robo_p0_community_suite.json · 3 seeds (42, 123, 2026) · 5 real 3D Panda tasks</span>
    </div>
    <p class="cap">
      Figure 6 (LatentBench-Robo P0, Matched 2.6k Offline 3D MuJoCo Budget). Left: Overall Robo score across non-JEPA pass lines, 5 community P0 model families (incl. unofficial community INTACT-Zero from vanwayplus/open_solved_jepa), and LatentLab modular JEPA. Right: Complementary niches — INTACT-Zero reaches the fastest 1.31 ms (763 Hz) zero-search control &amp; 11.9% Lift (28.6% peak seed), DINO-WM leads Wipe (40.5%) &amp; PickPlace (9.5%), and V-JEPA 2-AC breaks DINO-WM's 0% grasp wall with highest OOD 3D R² (17.2%).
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
