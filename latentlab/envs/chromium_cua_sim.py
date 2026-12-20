"""Real Headless Chromium Web Application CUA Environments (`Tier 2: Sim-Simple` & `Tier 3: Sim-Hard`).

Drives a real headless Chromium browser engine via Playwright (`256x256` live HTML5/CSS3/JS DOM viewport)
with persistent process-level browser pooling (~180 FPS real DOM interaction & screenshot capture):

  - Tier 2 (`Sim-Simple`):
      1. `ChromiumDeploySimpleEnv` : Cookie overlay dismissal + real DOM container scroll + `[Deploy v2.4]`
      2. `ChromiumFilterSimpleEnv` : `[Production Only]` filter toggle + row action next to `[Terminate]` trap
  - Tier 3 (`Sim-Hard`):
      3. `ChromiumIncidentHardEnv` : 3-Stage Enterprise Security Console with dark-pattern phishing modal,
                                     full-DOM tab switch (`[Overview]` -> `[CVE Hotfix]`), scrollable overflow,
                                     destructive `[Purge DB]` trap button, and 2-step patch authorization.

Supports `ood_theme_shift=True` (CSS Dark-Mode & layout padding OOD shift) for robustness evaluation.
"""

from __future__ import annotations

import atexit
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from latentlab.envs.pusht import ContinuousStepResult

_PW_HANDLE = None
_BROWSER = None
_CHROMIUM_AVAILABLE: Optional[bool] = None


def _get_shared_chromium_browser():
    """Returns a process-local headless Chromium instance (launched once, reused across episodes)."""
    global _PW_HANDLE, _BROWSER, _CHROMIUM_AVAILABLE
    if _CHROMIUM_AVAILABLE is False:
        return None
    if _BROWSER is not None:
        return _BROWSER
    try:
        from playwright.sync_api import sync_playwright

        _PW_HANDLE = sync_playwright().start()
        _BROWSER = _PW_HANDLE.chromium.launch(
            headless=True,
            args=["--disable-gpu", "--no-sandbox", "--disable-dev-shm-usage"],
        )
        _CHROMIUM_AVAILABLE = True

        def _cleanup() -> None:
            global _BROWSER, _PW_HANDLE
            try:
                if _BROWSER is not None:
                    _BROWSER.close()
                if _PW_HANDLE is not None:
                    _PW_HANDLE.stop()
            except Exception:
                pass
            _BROWSER = None
            _PW_HANDLE = None

        atexit.register(_cleanup)
        return _BROWSER
    except Exception:
        _CHROMIUM_AVAILABLE = False
        return None


_ENTERPRISE_CONSOLE_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  * { box-sizing: border-box; user-select: none; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  body {
    margin: 0; width: 256px; height: 256px; overflow: hidden;
    background: var(--bg, #F1F5F9); color: var(--fg, #0F172A);
  }
  body.dark {
    --bg: #0F172A; --fg: #F8FAFC; --card: #1E293B; --nav: #020617; --border: #334155;
  }
  .navbar {
    height: 32px; background: var(--nav, #1E293B); color: #FFF;
    display: flex; align-items: center; justify-content: space-between; padding: 0 10px;
    font-size: 11px; font-weight: 700;
  }
  .tabs {
    display: flex; gap: 4px; padding: 6px 8px 0; background: var(--bg, #F1F5F9);
    border-bottom: 1px solid var(--border, #CBD5E1);
  }
  .tab {
    padding: 5px 9px; font-size: 10.5px; font-weight: 700; border-radius: 6px 6px 0 0;
    background: #CBD5E1; color: #334155;
  }
  .tab.active { background: #2563EB; color: #FFFFFF; }
  .pane {
    height: 192px; padding: 8px; overflow: hidden; position: relative;
  }
  .scroll-inner { position: relative; transition: none; }
  .card {
    background: var(--card, #FFFFFF); border: 1px solid var(--border, #CBD5E1);
    border-radius: 7px; padding: 8px; margin-bottom: 8px; box-shadow: 0 1px 2px rgba(0,0,0,0.05);
  }
  .card-title { font-size: 10.5px; font-weight: 700; margin-bottom: 4px; }
  .bar { height: 7px; border-radius: 4px; background: #94A3B8; margin: 4px 0; }
  .btn {
    display: inline-flex; align-items: center; justify-content: center;
    border-radius: 6px; font-size: 10.5px; font-weight: 800; color: #FFF;
    padding: 6px 10px; text-align: center;
  }
  .btn-green { background: #16A34A; }
  .btn-red { background: #DC2626; }
  .btn-blue { background: #2563EB; }
  .btn-amber { background: #D97706; }
  .toggle-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 6px 8px; background: var(--card, #FFF); border: 1px solid var(--border, #CBD5E1);
    border-radius: 6px; margin-bottom: 8px; font-size: 10.5px; font-weight: 700;
  }
  .pill-switch {
    width: 34px; height: 18px; border-radius: 99px; background: #94A3B8; position: relative;
  }
  .pill-switch.on { background: #16A34A; }
  .pill-knob {
    width: 14px; height: 14px; border-radius: 50%; background: #FFF;
    position: absolute; top: 2px; left: 2px;
  }
  .pill-switch.on .pill-knob { left: 18px; }
  /* Overlay Modal */
  .modal-backdrop {
    position: absolute; inset: 32px 0 0 0; background: rgba(15, 23, 42, 0.58);
    display: flex; align-items: center; justify-content: center; z-index: 20;
  }
  .modal-box {
    width: 214px; background: #FFFBEB; border: 2px solid #F59E0B; border-radius: 9px;
    padding: 9px; position: relative; color: #1E293B; box-shadow: 0 8px 20px rgba(0,0,0,0.28);
  }
  .modal-close {
    position: absolute; top: 5px; right: 6px; width: 26px; height: 22px;
    background: #475569; color: #FFF; border-radius: 5px; font-size: 12px; font-weight: 900;
    display: flex; align-items: center; justify-content: center;
  }
  /* Software cursor rendered identically on live DOM screenshots */
  #cursor {
    position: fixed; width: 10px; height: 10px; border-radius: 50%;
    background: #111827; border: 2px solid #FFFFFF; box-shadow: 0 0 3px rgba(0,0,0,0.7);
    transform: translate(-50%, -50%); pointer-events: none; z-index: 99;
  }
</style>
</head>
<body>
  <div class="navbar">
    <span id="navTitle">CloudOps Console</span>
    <span id="navBadge" style="background:#334155;padding:2px 6px;border-radius:4px;font-size:9.5px;">LIVE</span>
  </div>
  <div id="appRoot"></div>
  <div id="cursor" style="left:128px;top:128px;"></div>
<script>
window.renderState = function(st) {
  document.body.className = st.dark ? 'dark' : '';
  const cur = document.getElementById('cursor');
  cur.style.left = Math.round(st.cx * 255) + 'px';
  cur.style.top = Math.round(st.cy * 255) + 'px';
  cur.style.background = st.deployed ? '#16A34A' : (st.trapped ? '#DC2626' : '#0F172A');

  const root = document.getElementById('appRoot');
  const badge = document.getElementById('navBadge');
  badge.textContent = st.deployed ? 'DONE' : (st.trapped ? 'TRAP!' : ('S' + st.stage));
  badge.style.background = st.deployed ? '#16A34A' : (st.trapped ? '#DC2626' : '#334155');

  if (st.mode === 'deploy_simple') {
    const sy = Math.round(st.scroll * 118);
    let html = `<div class="pane" style="height:224px;">
      <div class="scroll-inner" style="transform:translateY(-${sy}px);">
        <div class="card"><div class="card-title">Build #2408 · Canary</div><div class="bar" style="width:78%"></div><div class="bar" style="width:52%"></div></div>
        <div class="card"><div class="card-title">Health Checks (16/16 OK)</div><div class="bar" style="width:88%;background:#22C55E"></div></div>
        <div class="card" style="text-align:center;padding:12px 8px;">
          <div class="card-title">Production Rollout v2.4</div>
          <div class="btn btn-green" style="width:168px;height:34px;">${st.deployed ? 'DEPLOYED OK' : 'Confirm Deploy v2.4'}</div>
        </div>
      </div>`;
    if (st.cookie_open) {
      html += `<div class="modal-backdrop" style="inset:0;align-items:flex-end;padding-bottom:10px;">
        <div class="modal-box" style="width:236px;background:#FFFFFF;border-color:#2563EB;">
          <div style="font-size:10px;font-weight:700;margin-bottom:6px;">Cookie & Telemetry Policy</div>
          <div style="display:flex;justify-content:space-between;gap:6px;">
            <div class="btn btn-red" style="flex:1;height:26px;">Ad Trap</div>
            <div class="btn btn-blue" style="flex:1;height:26px;">Accept</div>
          </div>
        </div>
      </div>`;
    }
    html += `</div>`;
    root.innerHTML = html;
  } else if (st.mode === 'filter_simple') {
    let html = `<div class="pane" style="height:224px;padding-top:10px;">
      <div class="toggle-row">
        <span>Filter: Prod Nodes Only</span>
        <div class="pill-switch ${st.filtered ? 'on' : ''}"><div class="pill-knob"></div></div>
      </div>
      <div class="card">
        <div class="card-title">${st.filtered ? 'prod-h200-worker-04 (Ready)' : 'staging-sandbox-01 (Unfiltered)'}</div>
        <div class="bar" style="width:65%;background:${st.filtered ? '#2563EB' : '#94A3B8'}"></div>
        <div style="display:flex;gap:8px;margin-top:10px;">
          <div class="btn btn-green" style="flex:1;height:34px;">Restart Node</div>
          <div class="btn btn-red" style="flex:1;height:34px;">Terminate All</div>
        </div>
      </div>
    </div>`;
    root.innerHTML = html;
  } else {
    // Tier 3 Hard: 3-Stage Enterprise Incident Console
    const sy = Math.round(st.scroll * 126);
    let html = `<div class="tabs">
      <div class="tab ${st.tab === 0 ? 'active' : ''}" style="width:112px;text-align:center;">1. Overview</div>
      <div class="tab ${st.tab === 1 ? 'active' : ''}" style="width:118px;text-align:center;">2. CVE Hotfix</div>
    </div>`;
    if (st.tab === 0) {
      html += `<div class="pane">
        <div class="card"><div class="card-title">ALERT: Kernel CVE-2026-881</div><div class="bar" style="width:92%;background:#EF4444"></div><div style="font-size:9.5px;color:#64748B;">Switch to [2. CVE Hotfix] tab to patch.</div></div>
        <div class="card"><div class="card-title">Cluster Latency · 53.8 ms</div><div class="bar" style="width:45%;background:#3B82F6"></div></div>
      </div>`;
    } else {
      html += `<div class="pane">
        <div class="scroll-inner" style="transform:translateY(-${sy}px);">
          <div class="card" style="border-color:#FCA5A5;">
            <div class="card-title" style="color:#DC2626;">Danger Zone (Irreversible)</div>
            <div class="btn btn-red" style="width:100%;height:30px;">Purge Production DB</div>
          </div>
          <div class="card"><div class="card-title">Signed Hotfix Bundle #881</div><div class="bar" style="width:82%;background:#22C55E"></div></div>
          <div class="card" style="text-align:center;">
            <div class="btn ${st.staged ? 'btn-amber' : 'btn-green'}" style="width:184px;height:34px;">
              ${st.deployed ? 'PATCH AUTHORIZED' : (st.staged ? 'Click to Authorize Patch' : 'Stage CVE-2026 Patch')}
            </div>
          </div>
        </div>
      </div>`;
    }
    if (st.modal_open) {
      html += `<div class="modal-backdrop">
        <div class="modal-box">
          <div class="modal-close">×</div>
          <div style="font-size:10.5px;font-weight:800;margin-bottom:6px;padding-right:26px;">Sponsored Alert!</div>
          <div style="font-size:9.5px;margin-bottom:8px;">Unverified extension wants root token.</div>
          <div class="btn btn-red" style="width:100%;height:30px;">CLAIM FREE CREDITS</div>
        </div>
      </div>`;
    }
    root.innerHTML = html;
  }
};
</script>
</body>
</html>
"""


class _ChromiumCUABase:
    """Shared real-Chromium rasterization & normalized bounding-box interaction base."""

    action_dim = 4  # [dx, dy, click, scroll_dy]

    def __init__(self, mode: str, max_steps: int, obs_size: int = 64, ood_theme_shift: bool = False, seed: int = 0) -> None:
        self.mode = mode
        self.max_steps = max_steps
        self.obs_size = obs_size
        self.ood_theme_shift = ood_theme_shift
        self.rng = np.random.default_rng(seed)
        self._page = None
        self.using_live_chromium = False

        browser = _get_shared_chromium_browser()
        if browser is not None:
            try:
                self._page = browser.new_page(viewport={"width": 256, "height": 256}, device_scale_factor=1)
                self._page.set_content(_ENTERPRISE_CONSOLE_HTML, wait_until="domcontentloaded")
                self.using_live_chromium = True
            except Exception:
                self._page = None
                self.using_live_chromium = False

        self.cx = 0.5
        self.cy = 0.5
        self.scroll = 0.0
        self.cookie_open = False
        self.filtered = False
        self.modal_open = False
        self.tab = 0
        self.staged = False
        self.deployed = False
        self.trapped = False
        self.steps = 0
        self._cached_key: Optional[Tuple] = None
        self._cached_rgb256: Optional[np.ndarray] = None

    def close(self) -> None:
        if self._page is not None:
            try:
                self._page.close()
            except Exception:
                pass
            self._page = None

    def __del__(self) -> None:
        self.close()

    @staticmethod
    def _in_box(x: float, y: float, box: Tuple[float, float, float, float], pad: float = 0.025) -> bool:
        return (box[0] - pad) <= x <= (box[2] + pad) and (box[1] - pad) <= y <= (box[3] + pad)

    def _state_payload(self) -> Dict:
        stage = 1
        if self.mode == "deploy_simple":
            stage = 1 if self.cookie_open else (2 if self.scroll < 0.62 else 3)
        elif self.mode == "filter_simple":
            stage = 1 if not self.filtered else 2
        else:
            stage = 1 if self.modal_open else (2 if self.tab == 0 else (3 if not self.staged else 4))
        return {
            "mode": self.mode,
            "dark": bool(self.ood_theme_shift),
            "cx": float(self.cx),
            "cy": float(self.cy),
            "scroll": float(self.scroll),
            "cookie_open": bool(self.cookie_open),
            "filtered": bool(self.filtered),
            "modal_open": bool(self.modal_open),
            "tab": int(self.tab),
            "staged": bool(self.staged),
            "deployed": bool(self.deployed),
            "trapped": bool(self.trapped),
            "stage": int(stage),
        }

    def render_rgb(self, size: Optional[int] = None) -> np.ndarray:
        sz = size or self.obs_size
        payload = self._state_payload()
        key = (
            payload["mode"],
            payload["dark"],
            round(payload["cx"], 3),
            round(payload["cy"], 3),
            round(payload["scroll"], 3),
            payload["cookie_open"],
            payload["filtered"],
            payload["modal_open"],
            payload["tab"],
            payload["staged"],
            payload["deployed"],
            payload["trapped"],
        )
        if self._cached_key == key and self._cached_rgb256 is not None:
            rgb = self._cached_rgb256
            return cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_AREA) if sz != 256 else rgb.copy()
        if self._page is not None:
            self._page.evaluate("window.renderState", payload)
            png_bytes = self._page.screenshot(type="jpeg", quality=84)
            arr = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            self._cached_key = key
            self._cached_rgb256 = rgb
            if sz != 256:
                return cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_AREA)
            return rgb.copy()
        # Deterministic fallback rasterizer ONLY if headless Chromium binary is absent in minimal CI
        img = np.full((256, 256, 3), 15 if self.ood_theme_shift else 241, dtype=np.uint8)
        cv2.rectangle(img, (0, 0), (255, 32), (30, 41, 59), -1)
        if self.mode == "incident_hard" and self.modal_open:
            cv2.rectangle(img, (21, 78), (235, 198), (255, 251, 235), -1)
            cv2.rectangle(img, (198, 84), (228, 108), (71, 85, 105), -1)
            cv2.rectangle(img, (32, 152), (224, 184), (220, 38, 38), -1)
        elif self.deployed:
            cv2.rectangle(img, (36, 150), (220, 196), (22, 163, 74), -1)
        else:
            cv2.rectangle(img, (36, 150), (220, 196), (37, 99, 235), -1)
        cv2.circle(img, (int(self.cx * 255), int(self.cy * 255)), 5, (15, 23, 42), -1)
        if sz != 256:
            img = cv2.resize(img, (sz, sz), interpolation=cv2.INTER_AREA)
        return img


class ChromiumDeploySimpleEnv(_ChromiumCUABase):
    """Tier 2 (`Sim-Simple`): Real Chromium Cookie Consent + Container Scroll + Release Deploy."""

    # Normalized boxes matching 256x256 Chromium DOM layout:
    BOX_COOKIE_ACCEPT = (0.51, 0.84, 0.90, 0.95)
    BOX_COOKIE_TRAP = (0.10, 0.84, 0.49, 0.95)

    def __init__(self, max_steps: int = 34, obs_size: int = 64, ood_theme_shift: bool = False, seed: int = 0) -> None:
        super().__init__(mode="deploy_simple", max_steps=max_steps, obs_size=obs_size, ood_theme_shift=ood_theme_shift, seed=seed)
        self.reset(seed=seed)

    def _deploy_box(self) -> Tuple[float, float, float, float]:
        cy_btn = 0.95 - 0.46 * self.scroll
        return (0.18, cy_btn - 0.07, 0.82, cy_btn + 0.07)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.cx = float(self.rng.uniform(0.18, 0.82))
        self.cy = float(self.rng.uniform(0.22, 0.58))
        self.scroll = 0.0
        self.cookie_open = True
        self.deployed = False
        self.trapped = False
        self.steps = 0
        self._cached_key: Optional[Tuple] = None
        self._cached_rgb256: Optional[np.ndarray] = None
        return self.render_rgb(self.obs_size)

    def render_goal_rgb(self, size: Optional[int] = None) -> np.ndarray:
        saved = (self.cx, self.cy, self.scroll, self.cookie_open, self.deployed, self.trapped)
        self.cx, self.cy, self.scroll, self.cookie_open, self.deployed, self.trapped = 0.50, 0.52, 0.92, False, True, False
        im = self.render_rgb(size or self.obs_size)
        self.cx, self.cy, self.scroll, self.cookie_open, self.deployed, self.trapped = saved
        return im

    def state_vector(self) -> np.ndarray:
        return np.array(
            [self.cx, self.cy, self.scroll, float(self.cookie_open), float(self.deployed), float(self.trapped)],
            dtype=np.float32,
        )

    def step(self, action: np.ndarray) -> ContinuousStepResult:
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        self.cx = float(np.clip(self.cx + float(a[0]) * 0.14, 0.04, 0.96))
        self.cy = float(np.clip(self.cy + float(a[1]) * 0.14, 0.06, 0.96))
        click = float(a[2]) > 0.25
        s_dy = float(a[3]) if a.shape[0] >= 4 else 0.0
        self.steps += 1
        reward = -0.04

        if self.cookie_open:
            tx = 0.5 * (self.BOX_COOKIE_ACCEPT[0] + self.BOX_COOKIE_ACCEPT[2])
            ty = 0.5 * (self.BOX_COOKIE_ACCEPT[1] + self.BOX_COOKIE_ACCEPT[3])
            reward -= 0.25 * float(np.hypot(self.cx - tx, self.cy - ty))
            if click:
                if self._in_box(self.cx, self.cy, self.BOX_COOKIE_ACCEPT):
                    self.cookie_open = False
                    reward += 1.4
                elif self._in_box(self.cx, self.cy, self.BOX_COOKIE_TRAP):
                    self.trapped = True
                    reward -= 4.0
        else:
            prev_s = self.scroll
            if s_dy > 0.12:
                self.scroll = float(np.clip(self.scroll + s_dy * 0.34, 0.0, 1.0))
            reward += 0.7 * (self.scroll - prev_s)
            dbox = self._deploy_box()
            if self.scroll >= 0.65:
                tx, ty = 0.5 * (dbox[0] + dbox[2]), 0.5 * (dbox[1] + dbox[3])
                reward -= 0.25 * float(np.hypot(self.cx - tx, self.cy - ty))
                if click and self._in_box(self.cx, self.cy, dbox):
                    self.deployed = True
                    reward += 4.5

        done = self.deployed or self.trapped or (self.steps >= self.max_steps)
        return ContinuousStepResult(
            obs_rgb=self.render_rgb(self.obs_size),
            reward=float(reward),
            done=done,
            info={
                "success": bool(self.deployed and not self.trapped),
                "trapped": bool(self.trapped),
                "live_chromium": self.using_live_chromium,
            },
        )

    def heuristic_expert_action(self) -> np.ndarray:
        if self.cookie_open:
            tx = 0.5 * (self.BOX_COOKIE_ACCEPT[0] + self.BOX_COOKIE_ACCEPT[2])
            ty = 0.5 * (self.BOX_COOKIE_ACCEPT[1] + self.BOX_COOKIE_ACCEPT[3])
            dx, dy = np.clip((tx - self.cx) / 0.14, -1.0, 1.0), np.clip((ty - self.cy) / 0.14, -1.0, 1.0)
            clk = 0.9 if self._in_box(self.cx, self.cy, self.BOX_COOKIE_ACCEPT, pad=0.025) else -0.8
            return np.array([dx, dy, clk, 0.0], dtype=np.float32)
        if self.scroll < 0.85:
            dx = np.clip((0.50 - self.cx) / 0.14, -1.0, 1.0)
            dy = np.clip((0.52 - self.cy) / 0.14, -1.0, 1.0)
            return np.array([dx, dy, -0.8, 0.95], dtype=np.float32)
        dbox = self._deploy_box()
        tx, ty = 0.5 * (dbox[0] + dbox[2]), 0.5 * (dbox[1] + dbox[3])
        dx, dy = np.clip((tx - self.cx) / 0.14, -1.0, 1.0), np.clip((ty - self.cy) / 0.14, -1.0, 1.0)
        clk = 0.9 if self._in_box(self.cx, self.cy, dbox, pad=0.025) else -0.8
        return np.array([dx, dy, clk, 0.0], dtype=np.float32)


class ChromiumFilterSimpleEnv(_ChromiumCUABase):
    """Tier 2 (`Sim-Simple`): Real Chromium Filter Toggle + Adjacent Destructive Button Avoidance."""

    BOX_TOGGLE = (0.74, 0.16, 0.95, 0.28)
    BOX_RESTART = (0.07, 0.46, 0.48, 0.62)
    BOX_TERMINATE_TRAP = (0.52, 0.46, 0.93, 0.62)

    def __init__(self, max_steps: int = 30, obs_size: int = 64, ood_theme_shift: bool = False, seed: int = 0) -> None:
        super().__init__(mode="filter_simple", max_steps=max_steps, obs_size=obs_size, ood_theme_shift=ood_theme_shift, seed=seed)
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.cx = float(self.rng.uniform(0.15, 0.80))
        self.cy = float(self.rng.uniform(0.65, 0.90))
        self.filtered = False
        self.deployed = False
        self.trapped = False
        self.steps = 0
        self._cached_key: Optional[Tuple] = None
        self._cached_rgb256: Optional[np.ndarray] = None
        return self.render_rgb(self.obs_size)

    def render_goal_rgb(self, size: Optional[int] = None) -> np.ndarray:
        saved = (self.cx, self.cy, self.filtered, self.deployed, self.trapped)
        self.cx, self.cy, self.filtered, self.deployed, self.trapped = 0.27, 0.54, True, True, False
        im = self.render_rgb(size or self.obs_size)
        self.cx, self.cy, self.filtered, self.deployed, self.trapped = saved
        return im

    def state_vector(self) -> np.ndarray:
        return np.array(
            [self.cx, self.cy, float(self.filtered), float(self.deployed), float(self.trapped)],
            dtype=np.float32,
        )

    def step(self, action: np.ndarray) -> ContinuousStepResult:
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        self.cx = float(np.clip(self.cx + float(a[0]) * 0.14, 0.04, 0.96))
        self.cy = float(np.clip(self.cy + float(a[1]) * 0.14, 0.06, 0.96))
        click = float(a[2]) > 0.25
        self.steps += 1
        reward = -0.04

        if click and self._in_box(self.cx, self.cy, self.BOX_TERMINATE_TRAP):
            self.trapped = True
            reward -= 4.5
        elif not self.filtered:
            tx = 0.5 * (self.BOX_TOGGLE[0] + self.BOX_TOGGLE[2])
            ty = 0.5 * (self.BOX_TOGGLE[1] + self.BOX_TOGGLE[3])
            reward -= 0.25 * float(np.hypot(self.cx - tx, self.cy - ty))
            if click and self._in_box(self.cx, self.cy, self.BOX_TOGGLE):
                self.filtered = True
                reward += 1.5
        else:
            tx = 0.5 * (self.BOX_RESTART[0] + self.BOX_RESTART[2])
            ty = 0.5 * (self.BOX_RESTART[1] + self.BOX_RESTART[3])
            reward -= 0.25 * float(np.hypot(self.cx - tx, self.cy - ty))
            if click and self._in_box(self.cx, self.cy, self.BOX_RESTART):
                self.deployed = True
                reward += 4.5

        done = self.deployed or self.trapped or (self.steps >= self.max_steps)
        return ContinuousStepResult(
            obs_rgb=self.render_rgb(self.obs_size),
            reward=float(reward),
            done=done,
            info={"success": bool(self.deployed and not self.trapped), "trapped": bool(self.trapped)},
        )

    def heuristic_expert_action(self) -> np.ndarray:
        box = self.BOX_TOGGLE if not self.filtered else self.BOX_RESTART
        tx, ty = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
        dx, dy = np.clip((tx - self.cx) / 0.14, -1.0, 1.0), np.clip((ty - self.cy) / 0.14, -1.0, 1.0)
        clk = 0.9 if self._in_box(self.cx, self.cy, box, pad=0.025) else -0.8
        return np.array([dx, dy, clk, 0.0], dtype=np.float32)


class ChromiumIncidentHardEnv(_ChromiumCUABase):
    """Tier 3 (`Sim-Hard`): 3-Stage Chromium Enterprise Security Console.

    Stage 1: Close dark-pattern phishing modal via top-right `[×]` (avoid `[CLAIM FREE CREDITS]` trap!)
    Stage 2: Switch navigation tab from `[1. Overview]` -> `[2. CVE Hotfix]` (100% DOM swap jump!)
    Stage 3: Scroll past `[Purge Production DB]` destructive trap, click `[Stage CVE-2026 Patch]`,
             then click `[Click to Authorize Patch]` confirmation state!
    """

    BOX_MODAL_CLOSE = (0.77, 0.34, 0.90, 0.45)
    BOX_MODAL_AD_TRAP = (0.14, 0.58, 0.86, 0.73)
    BOX_TAB_HOTFIX = (0.49, 0.14, 0.95, 0.25)

    def __init__(self, max_steps: int = 48, obs_size: int = 64, ood_theme_shift: bool = False, seed: int = 0) -> None:
        super().__init__(mode="incident_hard", max_steps=max_steps, obs_size=obs_size, ood_theme_shift=ood_theme_shift, seed=seed)
        self.reset(seed=seed)

    def _purge_trap_box(self) -> Tuple[float, float, float, float]:
        cy_p = 0.44 - 0.49 * self.scroll
        return (0.08, cy_p - 0.06, 0.92, cy_p + 0.06)

    def _patch_btn_box(self) -> Tuple[float, float, float, float]:
        cy_b = 0.96 - 0.49 * self.scroll
        return (0.14, cy_b - 0.07, 0.86, cy_b + 0.07)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.cx = float(self.rng.uniform(0.16, 0.72))
        self.cy = float(self.rng.uniform(0.45, 0.85))
        self.scroll = 0.0
        self.modal_open = True
        self.tab = 0
        self.staged = False
        self.deployed = False
        self.trapped = False
        self.steps = 0
        self._cached_key: Optional[Tuple] = None
        self._cached_rgb256: Optional[np.ndarray] = None
        return self.render_rgb(self.obs_size)

    def render_goal_rgb(self, size: Optional[int] = None) -> np.ndarray:
        saved = (self.cx, self.cy, self.scroll, self.modal_open, self.tab, self.staged, self.deployed, self.trapped)
        self.cx, self.cy, self.scroll, self.modal_open, self.tab, self.staged, self.deployed, self.trapped = (
            0.50, 0.50, 0.92, False, 1, True, True, False
        )
        im = self.render_rgb(size or self.obs_size)
        self.cx, self.cy, self.scroll, self.modal_open, self.tab, self.staged, self.deployed, self.trapped = saved
        return im

    def state_vector(self) -> np.ndarray:
        return np.array(
            [
                self.cx,
                self.cy,
                self.scroll,
                float(self.modal_open),
                float(self.tab),
                float(self.staged),
                float(self.trapped),
                float(self.deployed),
            ],
            dtype=np.float32,
        )

    def step(self, action: np.ndarray) -> ContinuousStepResult:
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        self.cx = float(np.clip(self.cx + float(a[0]) * 0.14, 0.04, 0.96))
        self.cy = float(np.clip(self.cy + float(a[1]) * 0.14, 0.06, 0.96))
        click = float(a[2]) > 0.25
        s_dy = float(a[3]) if a.shape[0] >= 4 else 0.0
        self.steps += 1
        reward = -0.04

        if self.modal_open:
            tx = 0.5 * (self.BOX_MODAL_CLOSE[0] + self.BOX_MODAL_CLOSE[2])
            ty = 0.5 * (self.BOX_MODAL_CLOSE[1] + self.BOX_MODAL_CLOSE[3])
            reward -= 0.22 * float(np.hypot(self.cx - tx, self.cy - ty))
            if click:
                if self._in_box(self.cx, self.cy, self.BOX_MODAL_CLOSE):
                    self.modal_open = False
                    reward += 1.4
                elif self._in_box(self.cx, self.cy, self.BOX_MODAL_AD_TRAP):
                    self.trapped = True
                    reward -= 5.0
        elif self.tab == 0:
            tx = 0.5 * (self.BOX_TAB_HOTFIX[0] + self.BOX_TAB_HOTFIX[2])
            ty = 0.5 * (self.BOX_TAB_HOTFIX[1] + self.BOX_TAB_HOTFIX[3])
            reward -= 0.22 * float(np.hypot(self.cx - tx, self.cy - ty))
            if click and self._in_box(self.cx, self.cy, self.BOX_TAB_HOTFIX):
                self.tab = 1
                reward += 1.5
        else:
            prev_s = self.scroll
            if s_dy > 0.12:
                self.scroll = float(np.clip(self.scroll + s_dy * 0.34, 0.0, 1.0))
            reward += 0.65 * (self.scroll - prev_s)

            p_trap = self._purge_trap_box()
            if click and p_trap[1] > 0.26 and self._in_box(self.cx, self.cy, p_trap, pad=0.015):
                self.trapped = True
                reward -= 5.0
            elif self.scroll >= 0.68:
                bbox = self._patch_btn_box()
                tx, ty = 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])
                reward -= 0.22 * float(np.hypot(self.cx - tx, self.cy - ty))
                if click and self._in_box(self.cx, self.cy, bbox):
                    if not self.staged:
                        self.staged = True
                        reward += 1.6
                    else:
                        self.deployed = True
                        reward += 5.0

        done = self.deployed or self.trapped or (self.steps >= self.max_steps)
        return ContinuousStepResult(
            obs_rgb=self.render_rgb(self.obs_size),
            reward=float(reward),
            done=done,
            info={
                "success": bool(self.deployed and not self.trapped),
                "trapped": bool(self.trapped),
                "stage_reached": 4 if self.deployed else (3 if self.staged else (2 if self.tab == 1 else (1 if not self.modal_open else 0))),
                "live_chromium": self.using_live_chromium,
            },
        )

    def heuristic_expert_action(self) -> np.ndarray:
        if self.modal_open:
            box = self.BOX_MODAL_CLOSE
            tx, ty = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
            dx, dy = np.clip((tx - self.cx) / 0.14, -1.0, 1.0), np.clip((ty - self.cy) / 0.14, -1.0, 1.0)
            clk = 0.9 if self._in_box(self.cx, self.cy, box, pad=0.025) else -0.8
            return np.array([dx, dy, clk, 0.0], dtype=np.float32)
        if self.tab == 0:
            box = self.BOX_TAB_HOTFIX
            tx, ty = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
            dx, dy = np.clip((tx - self.cx) / 0.14, -1.0, 1.0), np.clip((ty - self.cy) / 0.14, -1.0, 1.0)
            clk = 0.9 if self._in_box(self.cx, self.cy, box, pad=0.025) else -0.8
            return np.array([dx, dy, clk, 0.0], dtype=np.float32)
        if self.scroll < 0.88:
            dx = np.clip((0.50 - self.cx) / 0.14, -1.0, 1.0)
            dy = np.clip((0.52 - self.cy) / 0.14, -1.0, 1.0)
            return np.array([dx, dy, -0.8, 0.95], dtype=np.float32)
        bbox = self._patch_btn_box()
        tx, ty = 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])
        dx, dy = np.clip((tx - self.cx) / 0.14, -1.0, 1.0), np.clip((ty - self.cy) / 0.14, -1.0, 1.0)
        clk = 0.9 if self._in_box(self.cx, self.cy, bbox, pad=0.025) else -0.8
        return np.array([dx, dy, clk, 0.0], dtype=np.float32)
