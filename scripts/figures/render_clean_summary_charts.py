"""Render LatentLab Wordmark Logo & Publication-Grade Editorial Charts (`assets/fig_1..3_*.png`).

Follows the exact SVG + editorial typography visual language of
`https://wenhaochai.com/blogs/agentic-video-evaluation.html`:
  - Pure white `#FFFFFF` canvas, `Hanken Grotesk` typography, rounded-top bars (`rx=5px`)
    sitting on a crisp `1px #DADCE0` baseline with ZERO vertical y-axis spine
  - Y-tick labels resting directly above subtle `#E8EAED` horizontal gridlines on the far left
  - Inline rounded-square color swatches, bottom `LatentLab` source rule, and concise captions
  - Also refreshes `assets/logo_latentlab.png`, `assets/icon_latentlab.png`, and the top headers
    of `assets/fig_4_3tier_progression.png`, `assets/fig_0_nxn_grid_hero.png`, and
    `assets/latentbench_8x8_showcase.gif` so the top-level GitHub identity is `LatentLab`
    without over-emphasizing domain labels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw, ImageFont, ImageSequence
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
FONTS = ASSETS / "fonts"


def _font_css() -> str:
    hg = (FONTS / "HankenGrotesk.ttf").resolve().as_uri()
    ins = (FONTS / "InstrumentSans.ttf").resolve().as_uri()
    jbm = (FONTS / "JetBrainsMono.ttf").resolve().as_uri()
    return f"""
    @font-face {{
      font-family: 'Hanken Grotesk';
      src: url('{hg}') format('truetype');
      font-weight: 100 900;
      font-style: normal;
    }}
    @font-face {{
      font-family: 'Instrument Sans';
      src: url('{ins}') format('truetype');
      font-weight: 400 700;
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
      font-family: 'Hanken Grotesk', 'Instrument Sans', -apple-system, BlinkMacSystemFont, sans-serif;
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
      line-height: 1.25;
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
    .pill-what {{
      background: #FCEEE9;
      color: #B24829;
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
      gap: 18px;
      margin-top: 12px;
      margin-bottom: 18px;
    }}
    .li {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 13.5px;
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
    .dt {{
      width: 10px;
      height: 10px;
      border-radius: 50%;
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
      font-size: 13px;
      line-height: 1.48;
      color: #5F6368;
    }}
    """


def _rounded_top_bar(x: float, base: float, top: float, w: float, r: float = 5.0) -> str:
    bh = max(0.0, base - top)
    if bh < 1.5:
        return f"M{x:.1f},{base:.1f} H{x + w:.1f} V{base - 1.5:.1f} H{x:.1f} Z"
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


def build_logo_html() -> str:
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{_font_css()}
  #logo-wrap {{
    display: inline-flex;
    align-items: center;
    gap: 24px;
    padding: 20px 32px;
    background: #FFFFFF;
  }}
  #icon-wrap {{
    width: 128px;
    height: 128px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #FFFFFF;
  }}
  .brand-title {{
    font-size: 56px;
    font-weight: 800;
    letter-spacing: -0.032em;
    line-height: 1.02;
    color: #202124;
  }}
  .brand-title span {{ color: #1A73E8; }}
  .brand-sub {{
    margin-top: 7px;
    font-size: 14.5px;
    font-weight: 500;
    color: #5F6368;
    letter-spacing: -0.005em;
  }}
</style></head><body>
  <div id="logo-wrap">
    <svg id="mark-svg" width="98" height="92" viewBox="0 0 108 100" style="width:98px;height:92px;">
      <!-- Clean geometric latent manifold polyhedron + parallel rollout trajectories -->
      <polygon points="34,26 56,38 56,64 34,76 12,64 12,38" fill="#202124"/>
      <polyline points="34,26 34,51 56,38" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linejoin="round"/>
      <polyline points="12,38 34,51 12,64" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linejoin="round"/>
      <polyline points="34,51 56,64" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linejoin="round"/>
      <line x1="34" y1="51" x2="34" y2="76" stroke="#FFFFFF" stroke-width="2.2"/>
      <!-- Parallel imagined latent beams -->
      <path d="M55,42 C72,38 82,25 89,11" fill="none" stroke="#1A73E8" stroke-width="3.6" stroke-linecap="round"/>
      <circle cx="89" cy="11" r="4.5" fill="#1A73E8"/>
      <path d="M56,50 C75,47 88,35 98,18" fill="none" stroke="#1F9D55" stroke-width="3.6" stroke-linecap="round"/>
      <circle cx="98" cy="18" r="4.5" fill="#1F9D55"/>
      <path d="M56,58 C76,56 89,47 99,36" fill="none" stroke="#1A73E8" stroke-width="3.2" stroke-linecap="round"/>
      <circle cx="99" cy="36" r="4.0" fill="#1A73E8"/>
      <path d="M53,66 C69,67 80,62 88,56" fill="none" stroke="#C96442" stroke-width="2.6" stroke-dasharray="4 4" stroke-linecap="round"/>
    </svg>
    <div>
      <div class="brand-title">Latent<span>Lab</span></div>
      <div class="brand-sub">Why JEPA &amp; What JEPA · Open Empirical Testbed for Latent World Models</div>
    </div>
  </div>

  <div id="icon-wrap">
    <svg width="112" height="104" viewBox="0 0 108 100" style="width:112px;height:104px;">
      <polygon points="34,26 56,38 56,64 34,76 12,64 12,38" fill="#202124"/>
      <polyline points="34,26 34,51 56,38" fill="none" stroke="#FFFFFF" stroke-width="2.3" stroke-linejoin="round"/>
      <polyline points="12,38 34,51 12,64" fill="none" stroke="#FFFFFF" stroke-width="2.3" stroke-linejoin="round"/>
      <polyline points="34,51 56,64" fill="none" stroke="#FFFFFF" stroke-width="2.3" stroke-linejoin="round"/>
      <line x1="34" y1="51" x2="34" y2="76" stroke="#FFFFFF" stroke-width="2.3"/>
      <path d="M55,42 C72,38 82,25 89,11" fill="none" stroke="#1A73E8" stroke-width="3.8" stroke-linecap="round"/>
      <circle cx="89" cy="11" r="4.6" fill="#1A73E8"/>
      <path d="M56,50 C75,47 88,35 98,18" fill="none" stroke="#1F9D55" stroke-width="3.8" stroke-linecap="round"/>
      <circle cx="98" cy="18" r="4.6" fill="#1F9D55"/>
      <path d="M56,58 C76,56 89,47 99,36" fill="none" stroke="#1A73E8" stroke-width="3.4" stroke-linecap="round"/>
      <circle cx="99" cy="36" r="4.2" fill="#1A73E8"/>
      <path d="M53,66 C69,67 80,62 88,56" fill="none" stroke="#C96442" stroke-width="2.8" stroke-dasharray="4 4" stroke-linecap="round"/>
    </svg>
  </div>
</body></html>"""


def build_fig1_html(by_key: Dict[str, Any], v15_by_key: Dict[str, Any]) -> str:
    W, H = 872, 352
    TOP, BASE = 58.0, 278.0
    PW1, PW2, GAP = 432.0, 396.0, 44.0

    def y_fn(v: float) -> float:
        return BASE - (BASE - TOP) * (v / 100.0)

    svg: List[str] = [f'<svg viewBox="0 0 {W} {H}">']

    # --- Panel 1: Overall Score Across Paradigms (incl. 2-Step DiT & Qwen+JEV) ---
    x0 = 0.0
    svg.append(f'<text x="{x0}" y="16" font-size="14.5" font-weight="700" fill="#202124">Overall Score (Simple Test + Hard Frontier)</text>')
    svg.append(f'<text x="{x0}" y="34" font-size="12" fill="#5F6368">Higher is better · Toy used only as training probe</text>')
    for tk in (25, 50, 75, 100):
        yy = y_fn(tk)
        svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + PW1}" y2="{yy:.1f}" stroke="#E8EAED" stroke-width="1"/>')
        svg.append(f'<text x="{x0}" y="{yy - 4.5:.1f}" font-size="11.5" fill="#5F6368">{tk}</text>')

    pass_gate = v15_by_key["dit_reflow_2step"]["overall"]
    yg = y_fn(pass_gate)
    svg.append(f'<line x1="{x0 + 30}" y1="{yg:.1f}" x2="{x0 + PW1}" y2="{yg:.1f}" stroke="#9AA0A6" stroke-width="1.1" stroke-dasharray="4 4"/>')

    items1 = [
        ("Pixel RL", "PPO/IQL", by_key["passline_rl"]["overall"], "#BDC1C6", False),
        ("Qwen-2B", "AR VLM", by_key["passline_vlm_2b"]["overall"], "#BDC1C6", False),
        ("DiT-10s", "10-Step", by_key["passline_dit_1b"]["overall"], "#9AA0A6", False),
        ("DiT-2s", "Reflow", v15_by_key["dit_reflow_2step"]["overall"], "#202124", False),
        ("Qwen+JEV", "VLM+JEV", v15_by_key["qwen35_jev_head"]["overall"], "#1F9D55", True),
        ("JEPA SFT", "Tuned", by_key["t1_tuned_base"]["overall"], "#C96442", True),
        ("Parallel", "512× JEPA", by_key["t3_compiled_parallel"]["overall"], "#1A73E8", True),
    ]
    pad_l1 = 28.0
    slot1 = (PW1 - pad_l1) / len(items1)
    bw1 = 35.0
    for i, (lbl, sub, val, col, hi) in enumerate(items1):
        cx = x0 + pad_l1 + slot1 * (i + 0.5)
        bx = cx - bw1 / 2.0
        top = y_fn(val)
        svg.append(f'<path d="{_rounded_top_bar(bx, BASE, top, bw1, 5.0)}" fill="{col}"/>')
        v_col = col if hi else "#202124"
        svg.append(
            f'<text x="{cx:.1f}" y="{top - 6.5:.1f}" text-anchor="middle" font-size="12.2" '
            f'font-weight="{"800" if hi else "700"}" fill="{v_col}">{val:.1f}</text>'
        )
        svg.append(
            f'<text x="{cx:.1f}" y="{BASE + 19:.1f}" text-anchor="middle" font-size="11.2" '
            f'font-weight="{"700" if hi else "600"}" fill="#202124">{lbl}</text>'
        )
        s_col = col if col in ("#1A73E8", "#1F9D55") else "#5F6368"
        svg.append(
            f'<text x="{cx:.1f}" y="{BASE + 34:.1f}" text-anchor="middle" font-size="10.5" fill="{s_col}">{sub}</text>'
        )
    svg.append(f'<line x1="{x0}" y1="{BASE:.1f}" x2="{x0 + PW1}" y2="{BASE:.1f}" stroke="#DADCE0" stroke-width="1"/>')

    # --- Panel 2: Few-Step DiT & Qwen3.5-2B + JEV Head Controlled Bridges ---
    x2 = PW1 + GAP
    svg.append(f'<text x="{x2}" y="16" font-size="14.5" font-weight="700" fill="#202124">Few-Step DiT &amp; Qwen + JEV Bridges</text>')
    svg.append(f'<text x="{x2}" y="34" font-size="12" fill="#5F6368">Higher is better · Overall &amp; Hard-tier accuracy</text>')
    for tk in (25, 50, 75, 100):
        yy = y_fn(tk)
        svg.append(f'<line x1="{x2}" y1="{yy:.1f}" x2="{x2 + PW2}" y2="{yy:.1f}" stroke="#E8EAED" stroke-width="1"/>')
        svg.append(f'<text x="{x2}" y="{yy - 4.5:.1f}" font-size="11.5" fill="#5F6368">{tk}</text>')

    groups = [
        (
            "1.03B DiT",
            "10→1(Naive)→2(Reflow)",
            "7.9× faster policy",
            [
                (by_key["passline_dit_1b"]["overall"], "#9AA0A6"),
                (v15_by_key["dit_naive_1step"]["overall"], "#D93025"),
                (v15_by_key["dit_reflow_2step"]["overall"], "#202124"),
            ],
        ),
        (
            "Qwen3.5-2B",
            "AR → +MLP → +JEV",
            "+20.5 pts (+JEV)",
            [
                (by_key["passline_vlm_2b"]["overall"], "#BDC1C6"),
                (v15_by_key["qwen35_direct_mlp"]["overall"], "#9AA0A6"),
                (v15_by_key["qwen35_jev_head"]["overall"], "#1F9D55"),
            ],
        ),
        (
            "Hard Frontier (%)",
            "2-Step DiT / +JEV / JEPA",
            "30.6% · open frontier",
            [
                (v15_by_key["dit_reflow_2step"]["tier3_sim_hard_acc"], "#202124"),
                (v15_by_key["qwen35_jev_head"]["tier3_sim_hard_acc"], "#1F9D55"),
                (by_key["t1_tuned_base"]["tier3_sim_hard_acc"], "#C96442"),
            ],
        ),
    ]
    pad_l2 = 30.0
    slot2 = (PW2 - pad_l2) / len(groups)
    bw2 = 24.0
    gap2 = 5.0
    group_w = 3 * bw2 + 2 * gap2
    for gi, (g_name, g_sub, g_note, bars_g) in enumerate(groups):
        gcx = x2 + pad_l2 + slot2 * (gi + 0.5)
        gx0 = gcx - group_w / 2.0
        for bi, (val, b_col) in enumerate(bars_g):
            bx = gx0 + bi * (bw2 + gap2)
            top = y_fn(val)
            svg.append(f'<path d="{_rounded_top_bar(bx, BASE, top, bw2, 4.0)}" fill="{b_col}"/>')
            t_fill = b_col if b_col in ("#1F9D55", "#C96442", "#D93025") else "#202124"
            svg.append(
                f'<text x="{bx + bw2 / 2.0:.1f}" y="{top - 5.5:.1f}" text-anchor="middle" '
                f'font-size="10.5" font-weight="700" fill="{t_fill}">{val:.1f}</text>'
            )
        svg.append(f'<text x="{gcx:.1f}" y="{BASE + 19:.1f}" text-anchor="middle" font-size="11.8" font-weight="600" fill="#202124">{g_name}</text>')
        svg.append(f'<text x="{gcx:.1f}" y="{BASE + 34:.1f}" text-anchor="middle" font-size="10.4" fill="#5F6368">{g_sub}</text>')
        n_col = "#1F9D55" if gi in (1, 2) else "#202124"
        svg.append(f'<text x="{gcx:.1f}" y="{BASE + 49:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="{n_col}">{g_note}</text>')

    svg.append(f'<line x1="{x2}" y1="{BASE:.1f}" x2="{x2 + PW2}" y2="{BASE:.1f}" stroke="#DADCE0" stroke-width="1"/>')
    svg.append("</svg>")
    svg_str = "\n".join(svg)

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{_font_css()}</style></head><body>
  <div class="viz-card" id="capture">
    <div class="vh">
      <h3>Why JEPA? Cross-paradigm baselines, few-step DiT &amp; Qwen + JEV head</h3>
      <span class="pill">Part I · Why JEPA?</span>
    </div>
    <div class="legend">
      <span class="li"><span class="sw" style="background:#BDC1C6"></span>RL / AR VLM</span>
      <span class="li"><span class="sw" style="background:#202124"></span>2-Step Reflow DiT (51.5)</span>
      <span class="li"><span class="sw" style="background:#1F9D55"></span>Qwen3.5-2B + JEV Head (63.9)</span>
      <span class="li"><span class="sw" style="background:#C96442"></span>Tuned JEPA (70.9)</span>
      <span class="li"><span class="sw" style="background:#1A73E8"></span>512× Parallel JEPA (75.1)</span>
    </div>
    {svg_str}
    <div class="src-row">
      <b>LatentLab</b>
      <span>benchmarks/v14 &amp; v15_fewstep_dit_and_qwen_jev_head.json · 3 seeds (42, 123, 2026)</span>
    </div>
    <p class="cap">Figure 1 (Preliminary, Fixed Budget). Toy settings serve strictly as &lt;5s online training probes; closed-loop evaluation runs on the Simple test suite and unsaturated Hard community frontier. Right: 2-step Reflow lifts reactive 1.03B DiT to 51.5, while coupling Qwen3.5-2B with a decoupled JEV head lifts Overall from 43.4 → 63.9 (30.6% Hard frontier).</p>
  </div>
</body></html>"""


def build_fig2_html(by_key: Dict[str, Any], v12: Dict[str, Any], v15: Dict[str, Any]) -> str:
    W, H = 872, 348
    TOP, BASE = 58.0, 276.0
    PW1, PW2, GAP = 420.0, 408.0, 44.0

    svg: List[str] = [f'<svg viewBox="0 0 {W} {H}">']

    # --- Panel 1: Three-Stage Training Pipeline ---
    def y1_fn(v: float) -> float:
        return BASE - (BASE - TOP) * (v / 100.0)

    x0 = 0.0
    svg.append(f'<text x="{x0}" y="16" font-size="14.5" font-weight="700" fill="#202124">Three-Stage Training Pipeline</text>')
    svg.append(f'<text x="{x0}" y="34" font-size="12" fill="#5F6368">Higher is better · Overall score (0–100)</text>')
    for tk in (25, 50, 75, 100):
        yy = y1_fn(tk)
        svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + PW1}" y2="{yy:.1f}" stroke="#E8EAED" stroke-width="1"/>')
        svg.append(f'<text x="{x0}" y="{yy - 4.5:.1f}" font-size="11.5" fill="#5F6368">{tk}</text>')

    stages = [
        ("Pretrain", "Video only", "Fails gate", by_key["t2_stage1_pretrain"]["overall"], "#BDC1C6"),
        ("+ SFT", "Action SFT", "+31.7 gain", by_key["t2_stage2_sft"]["overall"], "#C96442"),
        ("RL (No KL)", "Unanchored", "Reward hack", by_key["t2_stage3_rl_unanchored"]["overall"], "#D93025"),
        ("RL (+KL)", "KL-anchored", "88.2 robust", by_key["t2_stage3_rl_anchored"]["overall"], "#1F9D55"),
        ("+ Parallel", "512× search", "Peak overall", by_key["t3_compiled_parallel"]["overall"], "#1A73E8"),
    ]
    pad_l1 = 30.0
    slot1 = (PW1 - pad_l1) / len(stages)
    bw1 = 44.0
    for i, (lbl, sub, note, val, col) in enumerate(stages):
        cx = x0 + pad_l1 + slot1 * (i + 0.5)
        bx = cx - bw1 / 2.0
        top = y1_fn(val)
        svg.append(f'<path d="{_rounded_top_bar(bx, BASE, top, bw1, 5.5)}" fill="{col}"/>')
        v_col = col if col in ("#D93025", "#1F9D55", "#1A73E8", "#C96442") else "#202124"
        svg.append(f'<text x="{cx:.1f}" y="{top - 6.5:.1f}" text-anchor="middle" font-size="13" font-weight="800" fill="{v_col}">{val:.1f}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{BASE + 19:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#202124">{lbl}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{BASE + 34:.1f}" text-anchor="middle" font-size="10.8" fill="#5F6368">{sub}</text>')
        n_col = "#D93025" if col == "#D93025" else ("#1A73E8" if col == "#1A73E8" else "#1F9D55" if col == "#1F9D55" else "#5F6368")
        svg.append(f'<text x="{cx:.1f}" y="{BASE + 49:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" fill="{n_col}">{note}</text>')
    svg.append(f'<line x1="{x0}" y1="{BASE:.1f}" x2="{x0 + PW1}" y2="{BASE:.1f}" stroke="#DADCE0" stroke-width="1"/>')

    # --- Panel 2: 512-World Step Latency (incl. 1-Step 1B DiT MPC & Qwen+JEV Head!) ---
    sp15 = v15["speed_512world_and_single_h200"]
    ms_dit8 = sp15["dit_1b_wm_mpc_512world_ms"]["nfe_8"]
    ms_dit1 = sp15["dit_1b_wm_mpc_512world_ms"]["nfe_1"]
    ms_vlm = sp15["qwen35_2b_jev_latency"]["ar_token_512world_ms_v12"]
    ms_qjev = sp15["qwen35_2b_jev_latency"]["qwen_jev_dualrate_5x_512world_4xh200_ms"]
    ms_cmp = sp15["qwen35_2b_jev_latency"]["compiled_jepa_alone_512world_4xh200_ms"]

    MAX_S = 25.0

    def y2_fn(sec: float) -> float:
        return BASE - (BASE - TOP) * (sec / MAX_S)

    x2 = PW1 + GAP
    svg.append(f'<text x="{x2}" y="16" font-size="14.5" font-weight="700" fill="#202124">512-World Planning Latency</text>')
    svg.append(f'<text x="{x2}" y="34" font-size="12" fill="#5F6368">Lower is better · matched hardware wall-clock</text>')
    for tk in (6, 12, 18, 24):
        yy = y2_fn(tk)
        svg.append(f'<line x1="{x2}" y1="{yy:.1f}" x2="{x2 + PW2}" y2="{yy:.1f}" stroke="#E8EAED" stroke-width="1"/>')
        svg.append(f'<text x="{x2}" y="{yy - 4.5:.1f}" font-size="11.5" fill="#5F6368">{tk}s</text>')

    lat_items = [
        ("1B DiT", "8-Step MPC", "1.0×", ms_dit8 / 1000.0, f"{ms_dit8 / 1000.0:.1f} s", "#202124"),
        ("Qwen-2B", "AR Token", "5.5×", ms_vlm / 1000.0, f"{ms_vlm / 1000.0:.2f} s", "#BDC1C6"),
        ("1B DiT", "1-Step MPC", "Still 44× slow", ms_dit1 / 1000.0, f"{ms_dit1 / 1000.0:.2f} s", "#9AA0A6"),
        ("Qwen+JEV", "VLM+Rollout", "9.8× vs AR", max(0.50, ms_qjev / 1000.0), f"{ms_qjev:.0f} ms", "#1F9D55"),
        ("Parallel", "512× JEPA", "441× faster", max(0.38, ms_cmp / 1000.0), f"{ms_cmp:.1f} ms", "#1A73E8"),
    ]
    pad_l2 = 28.0
    slot2 = (PW2 - pad_l2) / len(lat_items)
    bw2 = 38.0
    for i, (lbl, sub, spd, sec_plot, v_txt, col) in enumerate(lat_items):
        cx = x2 + pad_l2 + slot2 * (i + 0.5)
        bx = cx - bw2 / 2.0
        top = y2_fn(sec_plot)
        svg.append(f'<path d="{_rounded_top_bar(bx, BASE, top, bw2, 5.0)}" fill="{col}"/>')
        hi = col in ("#1A73E8", "#1F9D55")
        svg.append(
            f'<text x="{cx:.1f}" y="{top - 6.5:.1f}" text-anchor="middle" font-size="12" '
            f'font-weight="{"800" if hi else "700"}" fill="{col if hi else "#202124"}">{v_txt}</text>'
        )
        svg.append(f'<text x="{cx:.1f}" y="{BASE + 19:.1f}" text-anchor="middle" font-size="11.4" font-weight="600" fill="#202124">{lbl}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{BASE + 34:.1f}" text-anchor="middle" font-size="10.3" fill="#5F6368">{sub}</text>')
        svg.append(
            f'<text x="{cx:.1f}" y="{BASE + 49:.1f}" text-anchor="middle" font-size="10.2" '
            f'font-weight="{"700" if hi else "500"}" fill="{col if hi else "#5F6368"}">{spd}</text>'
        )
    svg.append(f'<line x1="{x2}" y1="{BASE:.1f}" x2="{x2 + PW2}" y2="{BASE:.1f}" stroke="#DADCE0" stroke-width="1"/>')
    svg.append("</svg>")

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{_font_css()}</style></head><body>
  <div class="viz-card" id="capture">
    <div class="vh">
      <h3>What JEPA? Three-stage training dynamics and 512-world planning latency</h3>
      <span class="pill-what">Part II · What JEPA?</span>
    </div>
    <div class="legend">
      <span class="li"><span class="sw" style="background:#BDC1C6"></span>Unanchored / AR</span>
      <span class="li"><span class="sw" style="background:#C96442"></span>Stage 2 (+SFT)</span>
      <span class="li"><span class="sw" style="background:#D93025"></span>RL without KL</span>
      <span class="li"><span class="sw" style="background:#1F9D55"></span>+KL RL / Qwen+JEV</span>
      <span class="li"><span class="sw" style="background:#1A73E8"></span>Compiled 512× Parallel JEPA</span>
    </div>
    {"".join(svg)}
    <div class="src-row">
      <b>LatentLab</b>
      <span>benchmarks/v12, v14 &amp; v15_fewstep_dit_and_qwen_jev_head · matched budget</span>
    </div>
    <p class="cap">Figure 4 (Preliminary, Fixed Budget). Left: Passive video pretraining alone (39.2) and unanchored imagined RL (48.9, reward-hacking within 3 steps) underperform; SFT (70.9) and KL-anchored RL (67.3, 88.2 robustness) stabilize training. Right: Even 1-step 1.03B DiT MPC takes 2.39 s across 512 worlds vs 53.8 ms for Compiled Parallel JEPA.</p>
  </div>
</body></html>"""


def build_fig3_html(v14: Dict[str, Any]) -> str:
    """Horizontal dumbbell / gain chart in the exact style of Wenhao Chai's Figure 5 ('Where the agent gains')."""
    mj = v14["mujoco_3d_panda_suite"]["tasks"]
    sm = v14["chromium_and_dungeon3d_suite"]
    dh = v14["discrete_and_arc_hard_suite"]

    def _best(md: Dict[str, Any]) -> float:
        return max(
            md["track1_tuned_base"]["mean"],
            md["track2_stage3b_kl_rl"]["mean"],
            md["track4_full_modular"]["mean"],
        )

    rows = [
        ("3-Box 9×9 Deadlock", dh["sokoban_3box_9x9_hard"]["pixel_rl"]["mean"], dh["sokoban_3box_9x9_hard"]["jepa_ltt"]["mean"], "gain"),
        ("3D Key-Lava Maze (POMDP)", sm["dungeon_key_lava_hard"]["methods"]["passline_dit_1b"]["mean"], _best(sm["dungeon_key_lava_hard"]["methods"]), "gain"),
        ("3D Pillared Navigation", sm["voxel_arena_simple"]["methods"]["passline_dit_1b"]["mean"], _best(sm["voxel_arena_simple"]["methods"]), "gain"),
        ("Depth-5 OOD Rule Search", dh["arc_depth5_ood_hard"]["jepa_greedy1"]["mean"], dh["arc_depth5_ood_hard"]["jepa_beam28"]["mean"], "gain"),
        ("3D Cube Grasp & Lift", mj["panda_lift_3d"]["methods"]["passline_dit_1b"]["mean"], _best(mj["panda_lift_3d"]["methods"]), "gain"),
        ("3D Articulated Door Latch", mj["panda_door_3d"]["methods"]["passline_dit_1b"]["mean"], _best(mj["panda_door_3d"]["methods"]), "gain"),
        ("Browser Safety Filter", sm["chromium_filter_simple"]["methods"]["passline_dit_1b"]["mean"], _best(sm["chromium_filter_simple"]["methods"]), "gain"),
        ("3-Stage Dark-Pattern Web", sm["chromium_incident_hard"]["methods"]["passline_dit_1b"]["mean"], _best(sm["chromium_incident_hard"]["methods"]), "open"),
        ("3D Multi-Bin & Cube Stack", 0.0, 2.4, "open"),
        ("Single-Page Scroll Click", sm["chromium_deploy_simple"]["methods"]["passline_dit_1b"]["mean"], _best(sm["chromium_deploy_simple"]["methods"]), "loss"),
    ]

    W = 872
    L, R = 224.0, 738.0
    T, RH = 14.0, 34.0
    B = T + len(rows) * RH + 6.0
    H = int(B + 28)

    def x_fn(pct: float) -> float:
        return L + (R - L) * (pct / 100.0)

    svg: List[str] = [f'<svg viewBox="0 0 {W} {H}">']
    for tk in (0, 25, 50, 75, 100):
        xx = x_fn(tk)
        svg.append(f'<line x1="{xx:.1f}" y1="{T - 4:.1f}" x2="{xx:.1f}" y2="{B:.1f}" stroke="#E8EAED" stroke-width="1"/>')
        svg.append(f'<text x="{xx:.1f}" y="{B + 20:.1f}" text-anchor="middle" font-size="11.5" fill="#5F6368">{tk}%</text>')

    CC = "#C96442"
    OPEN_C = "#1A73E8"
    for i, (name, base_v, jepa_v, kind) in enumerate(rows):
        yy = T + i * RH + RH / 2.0
        lead = kind == "gain"
        lbl_col = CC if lead else ("#1A73E8" if kind == "open" else "#3C4043")
        lbl_wt = "700" if lead else ("600" if kind == "open" else "500")
        svg.append(
            f'<text x="{L - 16:.1f}" y="{yy + 4.5:.1f}" text-anchor="end" '
            f'font-size="13" font-weight="{lbl_wt}" fill="{lbl_col}">{name}</text>'
        )
        bar_col = "#EBC3B4" if jepa_v > base_v + 3.0 else "#DADCE0"
        dot_col = OPEN_C if kind == "open" else CC
        svg.append(
            f'<line x1="{x_fn(base_v):.1f}" y1="{yy:.1f}" x2="{x_fn(jepa_v):.1f}" y2="{yy:.1f}" '
            f'stroke="{bar_col}" stroke-width="4.5" stroke-linecap="round"/>'
        )
        svg.append(f'<circle cx="{x_fn(base_v):.1f}" cy="{yy:.1f}" r="6.2" fill="#9AA0A6"/>')
        svg.append(f'<circle cx="{x_fn(jepa_v):.1f}" cy="{yy:.1f}" r="6.2" fill="{dot_col}"/>')

        # Right-side clean summary tag
        delta = jepa_v - base_v
        if kind == "gain":
            tag = f"{base_v:.0f}% → {jepa_v:.0f}% (+{delta:.0f})"
            tcol = CC
        elif kind == "open":
            tag = f"{jepa_v:.1f}% · Open TODO"
            tcol = OPEN_C
        else:
            tag = f"{base_v:.0f}% vs {jepa_v:.0f}% (DiT)"
            tcol = "#5F6368"
        svg.append(
            f'<text x="{R + 14:.1f}" y="{yy + 4:.1f}" font-size="11.5" font-weight="600" fill="{tcol}">{tag}</text>'
        )

    svg.append("</svg>")

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{_font_css()}</style></head><body>
  <div class="viz-card" id="capture">
    <div class="vh">
      <h3>Why JEPA? Where multi-step latent search gains — and where it stalls</h3>
      <span class="pill">Part I · Why JEPA?</span>
    </div>
    <div class="legend">
      <span class="li"><span class="dt" style="background:#9AA0A6"></span>1.03B DiT / Greedy Baseline</span>
      <span class="li"><span class="dt" style="background:#C96442"></span>LatentLab JEPA</span>
      <span class="li"><span class="dt" style="background:#1A73E8"></span>Unsaturated Hard Frontier (Community TODO)</span>
    </div>
    {"".join(svg)}
    <div class="src-row">
      <b>LatentLab</b>
      <span>benchmarks/v14_latentbench_3tier_sim_and_hard.json · sorted by JEPA gain</span>
    </div>
    <p class="cap">Figure 2 (Preliminary, Fixed Budget). Multi-step latent search gains most on combinatorial deadlocks, 3D partial-observability mazes, compositional rule search, and 3D articulated latches, whereas stochastic diffusion retains an edge on bimodal single-click scrolling and long-horizon 3D stacking / 3-stage browser workflows remain unsaturated open problems.</p>
  </div>
</body></html>"""


def _load_pil_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(path), size=size)
    try:
        f.set_variation_by_axes([800])
    except Exception:
        pass
    return f


def reheader_existing_rollout_visuals() -> None:
    """Cleanly update top & quadrant headers on fig_4, fig_0, and 8x8 showcase GIF to `LatentLab`."""
    f_bold_lg = _load_pil_font(FONTS / "HankenGrotesk.ttf", 22)
    f_bold_q = _load_pil_font(FONTS / "HankenGrotesk.ttf", 14)
    f_bold_row = _load_pil_font(FONTS / "HankenGrotesk.ttf", 13)
    f_mono = ImageFont.truetype(str(FONTS / "JetBrainsMono.ttf"), size=12)

    # 1. Re-header assets/fig_4_3tier_progression.png
    p4 = ASSETS / "fig_4_3tier_progression.png"
    if p4.exists():
        im4 = Image.open(p4).convert("RGB")
        # Copy grey TOY badge from row 0 col 0 onto row 3 col 0 so all 4 Toy cells match cleanly
        t_px = 136
        toy_badge = im4.crop((92 + 3, 78 + t_px - 22, 92 + 38, 78 + t_px - 3))
        im4.paste(toy_badge, (92 + 3, 78 + 3 * (t_px + 10) + t_px - 22))
        d4 = ImageDraw.Draw(im4)
        W4, H4 = im4.size
        d4.rectangle((0, 0, W4, 74), fill=(255, 255, 255))
        d4.rectangle((0, 74, 88, H4), fill=(255, 255, 255))
        f_title4 = _load_pil_font(FONTS / "HankenGrotesk.ttf", 17)
        f_col4 = _load_pil_font(FONTS / "HankenGrotesk.ttf", 13)
        d4.text((16, 15), "LatentLab · Toy (Probe) → Simple (Test) → Hard (Frontier)", fill=(32, 33, 36), font=f_title4)
        col_headers = [
            ("Toy · Train Probe", (112, 117, 122)),
            ("Simple · Test Suite", (26, 115, 232)),
            ("Hard · Open Frontier", (201, 100, 66)),
        ]
        for ci, (txt, col) in enumerate(col_headers):
            d4.text((92 + ci * (t_px + 14), 51), txt, fill=col, font=f_col4)
        row_labels = ["3D Contact", "Browser UI", "3D Maze", "Rule Search"]
        for ri, rlbl in enumerate(row_labels):
            ry = 78 + ri * (t_px + 10) + t_px // 2 - 8
            d4.text((12, ry), rlbl, fill=(32, 33, 36), font=f_bold_row)
        im4.save(p4, optimize=True)

    # Helper to re-header a single 8x8 frame (used for fig_0 and every frame of latentbench_8x8_showcase.gif)
    cell_px, gap, q_gap, q_head, top_bar, margin = 104, 4, 18, 28, 54, 16
    quad_w = 4 * cell_px + 3 * gap
    quad_h = q_head + 4 * cell_px + 3 * gap
    quad_specs = [
        ("Browser DOM & Dark-Pattern Traps", (26, 115, 232), 0, 0),
        ("3D Contact Physics & Articulated Latches", (31, 157, 85), 0, 1),
        ("3D POMDP Maze & Multi-Box Deadlocks", (201, 100, 66), 1, 0),
        ("Compositional Rule Search & Occlusion", (32, 33, 36), 1, 1),
    ]

    def _build_906_header_canvas() -> Image.Image:
        canvas = Image.new("RGB", (906, 1000), (255, 255, 255))
        dr = ImageDraw.Draw(canvas)
        W = 906
        dr.text((margin, 14), "LatentLab", fill=(32, 33, 36), font=f_bold_lg)
        lw = dr.textlength("LatentLab", font=f_bold_lg)
        dr.text((margin + lw + 10, 14), "8×8 Parallel Latent Rollouts", fill=(26, 115, 232), font=f_bold_lg)

        pill_txt = "512 Worlds · 53.8 ms/step · Sim & Hard"
        pw = dr.textlength(pill_txt, font=f_mono) + 22
        px0 = W - margin - pw
        dr.rounded_rectangle((px0, 14, W - margin, 40), radius=13, fill=(232, 240, 254))
        dr.text((px0 + 11, 19), pill_txt, fill=(25, 103, 210), font=f_mono)

        for q_lbl, q_col, qr, qc in quad_specs:
            ox = margin + qc * (quad_w + q_gap)
            oy = top_bar + qr * (quad_h + q_gap)
            dr.ellipse((ox + 2, oy + 6, ox + 11, oy + 15), fill=q_col)
            dr.text((ox + 17, oy + 2), q_lbl, fill=q_col, font=f_bold_q)
        return canvas

    hdr_906 = _build_906_header_canvas()

    def _patch_8x8_frame(im: Image.Image) -> Image.Image:
        rgb = im.convert("RGB")
        W, H = rgb.size
        sx, sy = W / 906.0, H / 1000.0
        hdr = hdr_906 if (W == 906 and H == 1000) else hdr_906.resize((W, H), Image.Resampling.LANCZOS)
        # Paste top title strip
        top_h = int(round((top_bar - 3) * sy))
        rgb.paste(hdr.crop((0, 0, W, top_h)), (0, 0))
        # Paste each quadrant's title strip at exact scaled coordinates
        for _, _, qr, qc in quad_specs:
            ox = margin + qc * (quad_w + q_gap)
            oy = top_bar + qr * (quad_h + q_gap)
            x0 = max(0, int(round((ox - 2) * sx)))
            x1 = min(W, int(round((ox + quad_w + 2) * sx)))
            y0 = max(0, int(round((oy - 1) * sy)))
            y1 = min(H, int(round((oy + q_head - 2) * sy)))
            rgb.paste(hdr.crop((x0, y0, x1, y1)), (x0, y0))
        return rgb

    p0 = ASSETS / "fig_0_nxn_grid_hero.png"
    if p0.exists():
        _patch_8x8_frame(Image.open(p0)).save(p0, optimize=True)

    pgif = ASSETS / "latentbench_8x8_showcase.gif"
    if pgif.exists():
        src_gif = Image.open(pgif)
        dur = int(src_gif.info.get("duration", 90) or 90)
        rgb_frames = [_patch_8x8_frame(frame.copy()) for frame in ImageSequence.Iterator(src_gif)]
        if rgb_frames:
            pal_master = rgb_frames[len(rgb_frames) // 2].quantize(colors=160, method=Image.Quantize.MEDIANCUT)
            patched_frames: List[Image.Image] = []
            for rf in rgb_frames:
                qf = rf.quantize(palette=pal_master, dither=Image.Dither.NONE)
                qf.info.clear()
                patched_frames.append(qf)
            tmp_gif = ASSETS / "_tmp_8x8.gif"
            patched_frames[0].save(
                tmp_gif,
                save_all=True,
                append_images=patched_frames[1:],
                duration=dur,
                loop=0,
                optimize=True,
            )
            tmp_gif.replace(pgif)


def build_fig5_html(v16: Dict[str, Any]) -> str:
    by_m = {r["method"]: r for r in v16["leaderboard"]}
    per_task = v16["per_task"]

    W, H = 872, 366
    TOP, BASE = 58.0, 276.0
    PW1, PW2, GAP = 492.0, 340.0, 40.0

    def y_fn(v: float) -> float:
        return BASE - (BASE - TOP) * (min(100.0, max(0.0, v)) / 100.0)

    svg: List[str] = [f'<svg viewBox="0 0 {W} {H}">']

    # --- Panel 1: 4-Task Closed-Loop Accuracy Across Anti-Collapse Families (Clean %) ---
    x0 = 0.0
    svg.append(
        f'<text x="{x0}" y="16" font-size="14.5" font-weight="700" fill="#202124">'
        "Closed-Loop Accuracy Across Anti-Collapse Families (%)</text>"
    )
    svg.append(
        f'<text x="{x0}" y="34" font-size="12" fill="#5F6368">'
        "Higher is better · 4-task average (3D MuJoCo, Browser DOM &amp; 3D Arena)</text>"
    )
    for tk in (20, 40, 60, 80):
        yy = y_fn(tk)
        svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + PW1}" y2="{yy:.1f}" stroke="#E8EAED" stroke-width="1"/>')
        svg.append(f'<text x="{x0}" y="{yy - 4.5:.1f}" font-size="11.5" fill="#5F6368">{tk}%</text>')

    items_l = [
        ("Unreg", "No EMA/Reg", by_m["unregularized"]["clean_avg_pct"], "#D93025", False),
        ("W-MSE", "Whitening", by_m["wmse_whitening"]["clean_avg_pct"], "#BDC1C6", False),
        ("Barlow", "Cross-Corr", by_m["barlow_twins"]["clean_avg_pct"], "#BDC1C6", False),
        ("EMA", "I-JEPA/VJ2", by_m["ema_ijepa"]["clean_avg_pct"], "#9AA0A6", False),
        ("SimNorm", "TD-MPC2", by_m["simplicial_tdmpc2"]["clean_avg_pct"], "#9AA0A6", False),
        ("VICReg", "EB-JEPA", by_m["vicreg_ebjepa"]["clean_avg_pct"], "#9AA0A6", False),
        ("DISReg", "MotionJEPA", by_m["disreg_cswm"]["clean_avg_pct"], "#9AA0A6", False),
        ("DINO", "Centering", by_m["dino_centering"]["clean_avg_pct"], "#202124", False),
        ("SIGReg", "LeJEPA/LeWM", by_m["sigreg_lewm"]["clean_avg_pct"], "#C96442", True),
        ("SimSiam", "Stop-Grad", by_m["simsiam"]["clean_avg_pct"], "#202124", False),
        ("HA-CALI", "EMA+SIG+IDM", by_m["ema_sigreg_hacali"]["clean_avg_pct"], "#1A73E8", True),
        ("DINO-WM", "Frozen ViT", by_m["dino_wm_frozen"]["clean_avg_pct"], "#1F9D55", True),
    ]
    pad1 = 26.0
    slot1 = (PW1 - pad1) / len(items_l)
    bw1 = 25.0
    for i, (lbl, _sub, val, col, hi) in enumerate(items_l):
        cx = x0 + pad1 + slot1 * (i + 0.5)
        bx = cx - bw1 / 2.0
        top = y_fn(val)
        svg.append(f'<path d="{_rounded_top_bar(bx, BASE, top, bw1, 4.5)}" fill="{col}"/>')
        v_col = col if (hi or col == "#D93025") else "#202124"
        svg.append(
            f'<text x="{cx:.1f}" y="{top - 5.5:.1f}" text-anchor="middle" font-size="11.0" '
            f'font-weight="{"800" if hi else "700"}" fill="{v_col}">{val:.1f}</text>'
        )
        lx, ly = cx + 3.0, BASE + 15.0
        svg.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="end" font-size="11.2" '
            f'font-weight="{"700" if hi else "600"}" fill="{col if col == "#1A73E8" else "#202124"}" '
            f'transform="rotate(-38 {lx:.1f} {ly:.1f})">{lbl}</text>'
        )
    svg.append(f'<line x1="{x0}" y1="{BASE:.1f}" x2="{x0 + PW1}" y2="{BASE:.1f}" stroke="#DADCE0" stroke-width="1"/>')

    # --- Panel 2: Controllable Variance (%) vs 3D Fine Contact Grasp (`PandaLift-3D` %) ---
    x2 = PW1 + GAP
    svg.append(
        f'<text x="{x2}" y="16" font-size="14.5" font-weight="700" fill="#202124">'
        "Controllable Variance &amp; 3D Grasp (%)</text>"
    )
    svg.append(
        f'<text x="{x2}" y="34" font-size="12" fill="#5F6368">'
        "Exposes variance hijacking &amp; frozen-patch contact blindness</text>"
    )
    for tk in (25, 50, 75, 100):
        yy = y_fn(tk)
        svg.append(f'<line x1="{x2}" y1="{yy:.1f}" x2="{x2 + PW2}" y2="{yy:.1f}" stroke="#E8EAED" stroke-width="1"/>')
        svg.append(f'<text x="{x2}" y="{yy - 4.5:.1f}" font-size="11.5" fill="#5F6368">{tk}%</text>')

    groups_r = [
        (
            "Controllable Var (%)",
            "Action vs Distractor",
            [
                (by_m["unregularized"]["diagnostics"]["ctrl_var_pct"], "#D93025"),
                (by_m["vicreg_ebjepa"]["diagnostics"]["ctrl_var_pct"], "#9AA0A6"),
                (by_m["sigreg_lewm"]["diagnostics"]["ctrl_var_pct"], "#C96442"),
                (by_m["dino_wm_frozen"]["diagnostics"]["ctrl_var_pct"], "#1F9D55"),
                (by_m["ema_sigreg_hacali"]["diagnostics"]["ctrl_var_pct"], "#1A73E8"),
            ],
            "71.0% vs 9.3% VICReg",
            "#1A73E8",
        ),
        (
            "3D Fine Grasp (Lift %)",
            "Millimeter Jaw Contact",
            [
                (per_task["panda_lift_3d"]["methods"]["unregularized"]["clean_mean"], "#D93025"),
                (per_task["panda_lift_3d"]["methods"]["vicreg_ebjepa"]["clean_mean"], "#9AA0A6"),
                (per_task["panda_lift_3d"]["methods"]["sigreg_lewm"]["clean_mean"], "#C96442"),
                (per_task["panda_lift_3d"]["methods"]["dino_wm_frozen"]["clean_mean"], "#1F9D55"),
                (per_task["panda_lift_3d"]["methods"]["ema_sigreg_hacali"]["clean_mean"], "#1A73E8"),
            ],
            "45.8% vs 0% DINO-WM",
            "#1A73E8",
        ),
    ]
    pad2 = 28.0
    gslot = (PW2 - pad2) / len(groups_r)
    bw2 = 20.0
    bgap = 5.0
    for gi, (gtitle, gsub, bars, gnote, gncol) in enumerate(groups_r):
        gcx = x2 + pad2 + gslot * (gi + 0.5)
        tot_w = len(bars) * bw2 + (len(bars) - 1) * bgap
        sx = gcx - tot_w / 2.0
        for bi, (bv, bcol) in enumerate(bars):
            bx = sx + bi * (bw2 + bgap)
            bcx = bx + bw2 / 2.0
            top = y_fn(bv)
            svg.append(f'<path d="{_rounded_top_bar(bx, BASE, top, bw2, 4.0)}" fill="{bcol}"/>')
            hi_b = bcol == "#1A73E8"
            svg.append(
                f'<text x="{bcx:.1f}" y="{top - 5.0:.1f}" text-anchor="middle" font-size="10.2" '
                f'font-weight="{"800" if hi_b else "700"}" fill="{bcol if hi_b else "#202124"}">{bv:.1f}</text>'
            )
        svg.append(
            f'<text x="{gcx:.1f}" y="{BASE + 20:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#202124">{gtitle}</text>'
        )
        svg.append(
            f'<text x="{gcx:.1f}" y="{BASE + 35:.1f}" text-anchor="middle" font-size="10.3" fill="#5F6368">{gsub}</text>'
        )
        svg.append(
            f'<text x="{gcx:.1f}" y="{BASE + 50:.1f}" text-anchor="middle" font-size="10.3" font-weight="700" fill="{gncol}">{gnote}</text>'
        )
    svg.append(f'<line x1="{x2}" y1="{BASE:.1f}" x2="{x2 + PW2}" y2="{BASE:.1f}" stroke="#DADCE0" stroke-width="1"/>')
    svg.append("</svg>")

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{_font_css()}</style></head><body>
  <div class="viz-card" id="capture">
    <div class="vh">
      <h3>What JEPA? 15-method anti-collapse ablation, variance hijacking &amp; 3D contact</h3>
      <span class="pill-what">Part II · What JEPA?</span>
    </div>
    <div class="legend">
      <span class="li"><span class="sw" style="background:#D93025"></span>Unregularized (Fake eRank 48.8)</span>
      <span class="li"><span class="sw" style="background:#9AA0A6"></span>EMA / VICReg / SimNorm / DISReg</span>
      <span class="li"><span class="sw" style="background:#C96442"></span>SIGReg (LeJEPA / LeWM)</span>
      <span class="li"><span class="sw" style="background:#1F9D55"></span>DINO-WM (Frozen Pretrained ViT)</span>
      <span class="li"><span class="sw" style="background:#1A73E8"></span>EMA + SIGReg + HA-CALI (LatentLab)</span>
    </div>
    {"".join(svg)}
    <div class="src-row">
      <b>LatentLab</b>
      <span>benchmarks/v16_anti_collapse_zoo_ablation.json · 24 official open-source GitHub repositories credited</span>
    </div>
    <div class="cap">
      Figure 3 (Preliminary, 3 Seeds). Left: 4-task closed-loop accuracy across 15 anti-collapse methods. Right: Task-agnostic covariance regularizers (VICReg eRank=59.1) lose 90.7% of variance to animated distractors, while frozen DINOv2 excels on macro layout/navigation (59.4% avg) yet misses millimeter 3D jaw grasp (0% vs 45.8% HA-CALI).
    </div>
  </div>
</body></html>"""


def main() -> None:
    v14 = json.loads((ROOT / "benchmarks/v14_latentbench_3tier_sim_and_hard.json").read_text())
    v12 = json.loads((ROOT / "benchmarks/v12_nanolatent_fleet512_vs_1b_diff_2b_llm.json").read_text())
    v15 = json.loads((ROOT / "benchmarks/v15_fewstep_dit_and_qwen_jev_head.json").read_text())
    v16 = json.loads((ROOT / "benchmarks/v16_anti_collapse_zoo_ablation.json").read_text())
    by_key = {row["key"]: row for row in v14["leaderboard_scored_summary"]}
    v15_by_key = {row["key"]: row for row in v15["scored_entries"]}

    jobs = [
        (build_logo_html(), "#logo-wrap", ASSETS / "logo_latentlab.png"),
        (build_logo_html(), "#icon-wrap", ASSETS / "icon_latentlab.png"),
        (build_fig1_html(by_key, v15_by_key), "#capture", ASSETS / "fig_1_when_to_use_jepa.png"),
        (build_fig2_html(by_key, v12, v15), "#capture", ASSETS / "fig_2_why_naive_jepa_fails.png"),
        (build_fig3_html(v14), "#capture", ASSETS / "fig_3_is_world_model_thinking.png"),
        (build_fig5_html(v16), "#capture", ASSETS / "fig_5_anti_collapse_ablation.png"),
    ]

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1100, "height": 900}, device_scale_factor=2)
        for html_doc, selector, out_path in jobs:
            page.set_content(html_doc, wait_until="load")
            page.evaluate("document.fonts.ready")
            page.locator(selector).screenshot(path=str(out_path))
            # Lossless-look 256-color PNG compression (<70 KB for instant GitHub load & fast git push)
            im_q = Image.open(out_path).convert("RGB").quantize(
                colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE
            )
            im_q.save(out_path, optimize=True)
            print(f"Rendered {out_path.relative_to(ROOT)} ({out_path.stat().st_size / 1024:.1f} KB)")
        browser.close()

    # Keep fig_4_3tier_progression.png headers aligned with Toy (Probe) | Simple (Test) | Hard (Frontier)
    p4 = ASSETS / "fig_4_3tier_progression.png"
    if p4.exists():
        im4 = Image.open(p4).convert("RGB")
        t_px = 136
        # Copy exact grey TOY pill from row 2 col 0 (tight 26x15 bounding box, no white border) over row 3 col 0's old badge
        ry3 = 78 + 3 * (t_px + 10)
        bg_sample = im4.getpixel((92 + 4, ry3 + t_px - 30))
        d4 = ImageDraw.Draw(im4)
        d4.rectangle((92 + 2, ry3 + t_px - 23, 92 + 40, ry3 + t_px - 2), fill=bg_sample)
        f_badge = _load_pil_font(FONTS / "HankenGrotesk.ttf", 10)
        d4.rounded_rectangle((92 + 4, ry3 + t_px - 19, 92 + 31, ry3 + t_px - 4), radius=2, fill=(104, 110, 118))
        d4.text((92 + 8, ry3 + t_px - 18), "TOY", fill=(255, 255, 255), font=f_badge)
        W4, H4 = im4.size
        d4.rectangle((0, 0, W4, 74), fill=(255, 255, 255))
        d4.rectangle((0, 74, 88, H4), fill=(255, 255, 255))
        f_title4 = _load_pil_font(FONTS / "HankenGrotesk.ttf", 16)
        f_col4 = _load_pil_font(FONTS / "HankenGrotesk.ttf", 13)
        f_row4 = _load_pil_font(FONTS / "HankenGrotesk.ttf", 13)
        d4.text((16, 16), "LatentLab  ·  Toy (Probe)  |  Simple (Test)  |  Hard (Frontier)", fill=(32, 33, 36), font=f_title4)
        for ci, (txt, col) in enumerate([
            ("Toy · Train Probe", (112, 117, 122)),
            ("Simple · Test Suite", (26, 115, 232)),
            ("Hard · Open Frontier", (201, 100, 66)),
        ]):
            d4.text((92 + ci * (t_px + 14), 51), txt, fill=col, font=f_col4)
        for ri, rlbl in enumerate(["3D Contact", "Browser UI", "3D Maze", "Rule Search"]):
            ry = 78 + ri * (t_px + 10) + t_px // 2 - 8
            d4.text((12, ry), rlbl, fill=(32, 33, 36), font=f_row4)
        im4.save(p4, optimize=True)
        print(f"Updated {p4.relative_to(ROOT)} ({p4.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
