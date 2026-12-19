"""Scrollable Viewport + Stochastic Modal Popup CUA Probe (`ScrollModalGUIEnv`).

Captures two ubiquitous real-world web/desktop CUA challenges absent from single-screen UIs:
  1. Off-Screen Target Below the Fold (Viewport POMDP + 100%-Pixel Global Shift):
     The agent must toggle `[Staging Check]` near the top (`doc_y = 0.34`), then scroll down
     (`scroll_y -> 0.65+`) so the initially invisible `[Deploy Release]` button (`doc_y = 1.42`)
     enters the viewport and click it.
  2. Stochastic Preemptive Modal Popup (`[x Dismiss]` vs `[Accept Adware Trap]`):
     Scrolling past `scroll_y > 0.25` triggers an interrupt modal overlay blocking all page
     actions until `[x Dismiss]` is clicked; clicking `[Accept Adware Trap]` terminates in failure!
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from latentlab.envs.pusht import ContinuousStepResult


class ScrollModalGUIEnv:
    """4D continuous-hybrid (dx, dy, click, scroll) 64x64 RGB scrollable CUA environment."""

    name = "scroll_modal_gui"
    action_dim = 4  # (dx, dy, click_trigger, scroll_dy) in [-1, 1]^4
    MAX_SCROLL = 0.85

    def __init__(self, max_steps: int = 50, obs_size: int = 64, enable_modal: bool = True, seed: int = 0) -> None:
        self.max_steps = max_steps
        self.obs_size = obs_size
        self.enable_modal = enable_modal
        self.rng = np.random.default_rng(seed)
        self.cx = 0.5
        self.cy = 0.5
        self.scroll_y = 0.0
        self.staging_checked = False
        self.modal_active = False
        self.modal_dismissed = False
        self.deployed = False
        self.trapped = False
        self.steps = 0
        # Document-space widgets (x, doc_y, hw, hh) + screen-space modal widgets
        self.chk_stage = (0.34, 0.34, 0.16, 0.065)
        self.btn_deploy = (0.48, 1.42, 0.18, 0.075)
        self.btn_modal_close = (0.72, 0.33, 0.075, 0.065)
        self.btn_modal_trap = (0.48, 0.55, 0.18, 0.075)
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.chk_stage = (float(0.34 + self.rng.uniform(-0.05, 0.05)), 0.34, 0.16, 0.065)
        self.btn_deploy = (float(0.46 + self.rng.uniform(-0.06, 0.06)), 1.42, 0.18, 0.075)
        self.cx = float(self.rng.uniform(0.20, 0.72))
        self.cy = float(self.rng.uniform(0.55, 0.84))
        self.scroll_y = 0.0
        self.staging_checked = False
        self.modal_active = False
        self.modal_dismissed = not self.enable_modal
        self.deployed = False
        self.trapped = False
        self.steps = 0
        return self.render_rgb(self.obs_size)

    @staticmethod
    def _hit(cx: float, cy: float, box: Tuple[float, float, float, float]) -> bool:
        return (abs(cx - box[0]) <= box[2]) and (abs(cy - box[1]) <= box[3])

    def _doc_to_screen_box(self, box: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        return (box[0], box[1] - self.scroll_y, box[2], box[3])

    def step(self, action: np.ndarray | Tuple[float, float, float, float]) -> ContinuousStepResult:
        self.steps += 1
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        dx = float(np.clip(a[0], -1.0, 1.0))
        dy = float(np.clip(a[1], -1.0, 1.0))
        click = float(a[2]) > 0.25 if a.shape[0] >= 3 else False
        s_dy = float(np.clip(a[3], -1.0, 1.0)) if a.shape[0] >= 4 else 0.0

        self.cx = float(np.clip(self.cx + 0.135 * dx, 0.06, 0.90))
        self.cy = float(np.clip(self.cy + 0.135 * dy, 0.12, 0.94))

        reward = -0.02
        if not self.modal_active:
            prev_sy = self.scroll_y
            self.scroll_y = float(np.clip(self.scroll_y + 0.14 * s_dy, 0.0, self.MAX_SCROLL))
            if self.staging_checked and self.scroll_y > prev_sy:
                reward += 0.35 * (self.scroll_y - prev_sy)
            if (not self.modal_dismissed) and self.scroll_y >= 0.24:
                self.modal_active = True

        if click:
            if self.modal_active:
                if self._hit(self.cx, self.cy, self.btn_modal_trap):
                    self.trapped = True
                    reward -= 4.0
                elif self._hit(self.cx, self.cy, self.btn_modal_close):
                    self.modal_active = False
                    self.modal_dismissed = True
                    reward += 1.6
                else:
                    reward -= 0.10
            else:
                chk_scr = self._doc_to_screen_box(self.chk_stage)
                dep_scr = self._doc_to_screen_box(self.btn_deploy)
                if (not self.staging_checked) and (0.14 <= chk_scr[1] <= 0.92) and self._hit(self.cx, self.cy, chk_scr):
                    self.staging_checked = True
                    reward += 1.5
                elif self.staging_checked and (0.14 <= dep_scr[1] <= 0.92) and self._hit(self.cx, self.cy, dep_scr):
                    self.deployed = True
                    reward += 4.8
                else:
                    reward -= 0.10

        done = self.deployed or self.trapped or (self.steps >= self.max_steps)
        cov = (
            0.30 * float(self.staging_checked)
            + 0.25 * float(self.modal_dismissed)
            + 0.20 * min(1.0, self.scroll_y / 0.65)
            + 0.25 * float(self.deployed)
        )
        info: Dict = {
            "staging_checked": self.staging_checked,
            "scroll_y": round(self.scroll_y, 3),
            "modal_active": self.modal_active,
            "modal_dismissed": self.modal_dismissed,
            "trapped": self.trapped,
            "coverage": round(cov, 3),
            "success": self.deployed,
        }
        return ContinuousStepResult(obs_rgb=self.render_rgb(self.obs_size), reward=float(reward), done=done, info=info)

    def heuristic_expert_action(self) -> np.ndarray:
        if self.modal_active:
            tgt = self.btn_modal_close
            if self._hit(self.cx, self.cy, tgt):
                return np.array([0.0, 0.0, 0.95, 0.0], dtype=np.float32)
            tx, ty = tgt[0] - self.cx, tgt[1] - self.cy
            n = max(1e-5, math.hypot(tx, ty))
            s = min(1.0, n / 0.135)
            return np.array([s * tx / n, s * ty / n, -0.9, 0.0], dtype=np.float32)

        if not self.staging_checked:
            if self.scroll_y > 0.12:
                return np.array([0.0, 0.0, -0.9, -1.0], dtype=np.float32)
            chk_scr = self._doc_to_screen_box(self.chk_stage)
            if self._hit(self.cx, self.cy, chk_scr):
                return np.array([0.0, 0.0, 0.95, 0.0], dtype=np.float32)
            tx, ty = chk_scr[0] - self.cx, chk_scr[1] - self.cy
            n = max(1e-5, math.hypot(tx, ty))
            s = min(1.0, n / 0.135)
            return np.array([s * tx / n, s * ty / n, -0.9, 0.0], dtype=np.float32)

        dep_scr = self._doc_to_screen_box(self.btn_deploy)
        if dep_scr[1] > 0.80:
            return np.array([0.0, 0.0, -0.9, 1.0], dtype=np.float32)
        if self._hit(self.cx, self.cy, dep_scr):
            return np.array([0.0, 0.0, 0.95, 0.0], dtype=np.float32)
        tx, ty = dep_scr[0] - self.cx, dep_scr[1] - self.cy
        n = max(1e-5, math.hypot(tx, ty))
        s = min(1.0, n / 0.135)
        return np.array([s * tx / n, s * ty / n, -0.9, 0.0], dtype=np.float32)

    def state_vector(self) -> np.ndarray:
        return np.array(
            [
                self.cx,
                self.cy,
                self.scroll_y,
                float(self.staging_checked),
                float(self.modal_active),
                float(self.modal_dismissed),
                float(self.trapped),
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _fill_clipped_box(
        img: np.ndarray,
        box: Tuple[float, float, float, float],
        color: Tuple[int, int, int],
        y_min_px: int,
    ) -> None:
        h, w, _ = img.shape
        x0, x1 = max(0, int((box[0] - box[2]) * w)), min(w - 5, int((box[0] + box[2]) * w))
        y0, y1 = max(y_min_px, int((box[1] - box[3]) * h)), min(h, int((box[1] + box[3]) * h))
        if x1 > x0 and y1 > y0:
            img[y0:y1, x0:x1] = color

    def render_rgb(self, size: int = 64) -> np.ndarray:
        img = np.full((size, size, 3), (246, 248, 250), dtype=np.uint8)
        hdr = max(6, int(0.11 * size))

        # Scrollable document content stripes (makes scroll velocity visually observable!)
        for k in range(6):
            doc_line_y = 0.18 + k * 0.28 - self.scroll_y
            py_l = int(doc_line_y * size)
            if hdr + 1 <= py_l <= size - 4:
                img[py_l : py_l + 3, 6 : size - 10] = (231, 235, 240)

        # Widget 1: [Staging Check] near top of document
        chk_scr = self._doc_to_screen_box(self.chk_stage)
        self._fill_clipped_box(img, chk_scr, (26, 115, 232) if self.staging_checked else (150, 158, 168), hdr)

        # Widget 2: [Deploy Release] below the fold (doc_y = 1.42)
        dep_scr = self._doc_to_screen_box(self.btn_deploy)
        self._fill_clipped_box(img, dep_scr, (19, 115, 51) if self.staging_checked else (184, 189, 196), hdr)

        # Right-hand scrollbar track + thumb
        img[hdr:size, size - 4 : size - 1] = (224, 228, 233)
        th_h = max(8, size // 5)
        th_y = hdr + int((self.scroll_y / self.MAX_SCROLL) * max(1, size - hdr - th_h))
        img[th_y : th_y + th_h, size - 4 : size - 1] = (110, 118, 129)

        # Top window chrome bar
        img[:hdr, :] = (226, 230, 235)
        if self.deployed:
            img[hdr : hdr + 4, :] = (24, 128, 56)

        # Preemptive modal dialog overlay
        if self.modal_active:
            mx0, mx1 = int(0.14 * size), int(0.84 * size)
            my0, my1 = int(0.23 * size), int(0.72 * size)
            img[my0:my1, mx0:mx1] = (255, 252, 242)
            img[my0 : my0 + 4, mx0:mx1] = (227, 116, 0)
            self._fill_clipped_box(img, self.btn_modal_close, (95, 99, 104), hdr)
            self._fill_clipped_box(img, self.btn_modal_trap, (197, 34, 31), hdr)

        if self.trapped:
            m0, m1 = int(0.16 * size), int(0.84 * size)
            img[m0:m1, m0:m1] = (250, 210, 207)

        # Crisp 3x3 dark cursor pointer
        px = int(np.clip(self.cx * size, 1, size - 3))
        py = int(np.clip(self.cy * size, 1, size - 3))
        img[py - 1 : py + 3, px - 1 : px + 3] = (255, 255, 255)
        img[py : py + 2, px : px + 2] = (20, 22, 25)
        return img

    def render_goal_rgb(self, size: int = 64) -> np.ndarray:
        saved = (self.scroll_y, self.staging_checked, self.modal_active, self.modal_dismissed, self.deployed, self.trapped, self.cx, self.cy)
        self.scroll_y, self.staging_checked, self.modal_active, self.modal_dismissed, self.deployed, self.trapped = 0.78, True, False, True, True, False
        dep_scr = self._doc_to_screen_box(self.btn_deploy)
        self.cx, self.cy = dep_scr[0], dep_scr[1]
        rgb = self.render_rgb(size)
        self.scroll_y, self.staging_checked, self.modal_active, self.modal_dismissed, self.deployed, self.trapped, self.cx, self.cy = saved
        return rgb
