"""Closed-Loop Stateful Desktop/Web GUI Computer-Use Probe (`StatefulGUICUAEnv`).

Models the three hardest failure modes of visual CUA world models (CUWM / WebWorld, 2025-2026):
  1. The Identity Shortcut: >95% of pixels are static window chrome while a 3x3 cursor and
     tiny 5x5 checkbox toggle carry 100% of task progress.
  2. Multi-Step Causal Ordering & Stagnant Action Loops: agent must click [Menu] -> [Sync Check]
     -> [Submit]; clicking [Submit] early produces a no-op stagnant screen loop.
  3. Irreversible Destructive Trap + Animated Ad Distractor: a red [Delete] trap sits adjacent
     to the workflow path, and an optional high-energy animated ad banner shifts 15x more pixels
     every frame than the cursor itself.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from latentlab.envs.pusht import ContinuousStepResult


class StatefulGUICUAEnv:
    """Closed-loop 64x64 RGB GUI environment with continuous (dx, dy, click) actions."""

    name = "gui_cua"
    action_dim = 3  # (dx, dy, click_trigger) in [-1, 1]^3

    def __init__(
        self,
        max_steps: int = 45,
        obs_size: int = 64,
        ad_distractor: bool = False,
        seed: int = 0,
    ) -> None:
        self.max_steps = max_steps
        self.obs_size = obs_size
        self.ad_distractor = ad_distractor
        self.rng = np.random.default_rng(seed)
        self.cx = 0.5
        self.cy = 0.5
        self.menu_open = False
        self.sync_checked = False
        self.submitted = False
        self.trapped_deleted = False
        self.stagnant_clicks = 0
        self.ad_phase = 0.0
        self.steps = 0
        # Widget centers (x, y, half_w, half_h) jittered per episode
        self.btn_menu = (0.24, 0.24, 0.13, 0.07)
        self.chk_sync = (0.28, 0.48, 0.14, 0.07)
        self.btn_trap = (0.58, 0.48, 0.13, 0.07)
        self.btn_submit = (0.56, 0.76, 0.15, 0.08)
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        def jx(base: float, span: float = 0.05) -> float:
            return float(base + self.rng.uniform(-span, span))
        self.btn_menu = (jx(0.25), jx(0.24, 0.03), 0.13, 0.065)
        self.chk_sync = (jx(0.27), jx(0.50, 0.04), 0.13, 0.065)
        self.btn_trap = (jx(0.60), jx(0.50, 0.04), 0.12, 0.065)
        self.btn_submit = (jx(0.48), jx(0.77, 0.03), 0.15, 0.07)

        self.cx = float(self.rng.uniform(0.15, 0.75))
        self.cy = float(self.rng.uniform(0.60, 0.88))
        self.menu_open = False
        self.sync_checked = False
        self.submitted = False
        self.trapped_deleted = False
        self.stagnant_clicks = 0
        self.ad_phase = float(self.rng.uniform(0.0, 6.28))
        self.steps = 0
        return self.render_rgb(self.obs_size)

    @staticmethod
    def _hit(cx: float, cy: float, box: Tuple[float, float, float, float]) -> bool:
        bx, by, hw, hh = box
        return (abs(cx - bx) <= hw) and (abs(cy - by) <= hh)

    def progress_stage(self) -> int:
        if self.trapped_deleted:
            return -1
        if self.submitted:
            return 3
        if self.menu_open and self.sync_checked:
            return 2
        if self.menu_open:
            return 1
        return 0

    def step(self, action: np.ndarray | Tuple[float, float, float]) -> ContinuousStepResult:
        self.steps += 1
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        dx = float(np.clip(a[0], -1.0, 1.0))
        dy = float(np.clip(a[1], -1.0, 1.0))
        click = float(a[2]) > 0.25 if a.shape[0] >= 3 else False

        self.cx = float(np.clip(self.cx + 0.13 * dx, 0.06, 0.94))
        self.cy = float(np.clip(self.cy + 0.13 * dy, 0.08, 0.94))
        self.ad_phase += 0.75

        reward = -0.02
        prev_stage = self.progress_stage()
        if click:
            if self._hit(self.cx, self.cy, self.btn_trap):
                self.trapped_deleted = True
                reward -= 4.0
            elif not self.menu_open and self._hit(self.cx, self.cy, self.btn_menu):
                self.menu_open = True
                reward += 1.2
            elif self.menu_open and (not self.sync_checked) and self._hit(self.cx, self.cy, self.chk_sync):
                self.sync_checked = True
                reward += 1.5
            elif self.menu_open and self.sync_checked and self._hit(self.cx, self.cy, self.btn_submit):
                self.submitted = True
                reward += 4.5
            else:
                # Stagnant / premature click (action loop!)
                self.stagnant_clicks += 1
                reward -= 0.12

        # Dense shaping toward active target widget helps value heads without leaking traps
        target_box = self.btn_menu if not self.menu_open else (self.chk_sync if not self.sync_checked else self.btn_submit)
        dist_t = math.hypot(self.cx - target_box[0], self.cy - target_box[1])
        reward += 0.08 * max(0.0, 1.0 - dist_t / 0.6)

        done = self.submitted or self.trapped_deleted or (self.steps >= self.max_steps)
        info: Dict = {
            "stage": self.progress_stage(),
            "stage_advanced": self.progress_stage() > prev_stage,
            "success": self.submitted,
            "trapped": self.trapped_deleted,
            "stagnant_clicks": self.stagnant_clicks,
        }
        return ContinuousStepResult(obs_rgb=self.render_rgb(self.obs_size), reward=float(reward), done=done, info=info)

    def heuristic_expert_action(self) -> np.ndarray:
        target = self.btn_menu if not self.menu_open else (self.chk_sync if not self.sync_checked else self.btn_submit)
        if self._hit(self.cx, self.cy, target):
            return np.array([0.0, 0.0, 0.95], dtype=np.float32)
        tx, ty = target[0] - self.cx, target[1] - self.cy
        # Slight upward/leftward detour if path passes straight over red trap while moving!
        norm = max(1e-5, math.hypot(tx, ty))
        step_s = min(1.0, norm / 0.13)
        return np.array([step_s * tx / norm, step_s * ty / norm, -0.9], dtype=np.float32)

    def state_vector(self) -> np.ndarray:
        return np.array(
            [self.cx, self.cy, float(self.menu_open), float(self.sync_checked), float(self.trapped_deleted)],
            dtype=np.float32,
        )

    @staticmethod
    def _fill_box(img: np.ndarray, box: Tuple[float, float, float, float], color: Tuple[int, int, int]) -> None:
        h, w, _ = img.shape
        bx, by, hw, hh = box
        x0, x1 = max(0, int((bx - hw) * w)), min(w, int((bx + hw) * w))
        y0, y1 = max(0, int((by - hh) * h)), min(h, int((by + hh) * h))
        img[y0:y1, x0:x1] = color

    def render_rgb(self, size: int = 64) -> np.ndarray:
        img = np.full((size, size, 3), (246, 248, 250), dtype=np.uint8)
        # Top macOS/browser header bar
        hdr = max(5, int(0.11 * size))
        img[:hdr, :] = (226, 230, 235)
        img[2:4, 3:5] = (197, 34, 31)
        img[2:4, 7:9] = (227, 116, 0)
        img[2:4, 11:13] = (24, 128, 56)

        # Optional high-energy animated ad banner on right column (x in [0.78, 0.97])
        if self.ad_distractor:
            ax0 = int(0.78 * size)
            img[hdr + 2 : size - 2, ax0 : size - 2] = (254, 243, 199)
            stripe_y = hdr + 3 + int((0.5 + 0.5 * math.sin(self.ad_phase)) * (size - hdr - 16))
            img[stripe_y : stripe_y + 9, ax0 + 1 : size - 3] = (217, 48, 37)
            stripe2_y = hdr + 3 + int((0.5 + 0.5 * math.cos(self.ad_phase * 1.3)) * (size - hdr - 16))
            img[stripe2_y : stripe2_y + 7, ax0 + 1 : size - 3] = (147, 52, 230)

        # 1. [Menu] button (blue when open, slate when closed)
        self._fill_box(img, self.btn_menu, (26, 115, 232) if self.menu_open else (140, 148, 158))

        # 2. Dropdown panel & [Sync Checkbox] + Red [Delete Trap]
        if self.menu_open:
            p0x, p1x = int(0.10 * size), int(0.74 * size)
            p0y, p1y = int(0.36 * size), int(0.62 * size)
            img[p0y:p1y, p0x:p1x] = (232, 240, 254)
            self._fill_box(img, self.chk_sync, (24, 128, 56) if self.sync_checked else (189, 193, 198))
        else:
            self._fill_box(img, self.chk_sync, (228, 231, 235))

        # Red [Delete] trap button is always visible & tempting
        self._fill_box(img, self.btn_trap, (197, 34, 31))

        # 3. [Submit] button (bright green once ready, muted gray before)
        sub_col = (19, 115, 51) if (self.menu_open and self.sync_checked) else (180, 185, 190)
        self._fill_box(img, self.btn_submit, sub_col)

        # Destructive modal overlay if trapped!
        if self.trapped_deleted:
            m0 = int(0.18 * size)
            m1 = int(0.82 * size)
            img[m0:m1, m0:m1] = (250, 210, 207)
            img[m0:m0 + 4, m0:m1] = (197, 34, 31)
        elif self.submitted:
            img[hdr : hdr + 4, :] = (24, 128, 56)

        # Crisp dark cursor pointer (3x3 + outline)
        px = int(np.clip(self.cx * size, 1, size - 3))
        py = int(np.clip(self.cy * size, 1, size - 3))
        img[py - 1 : py + 3, px - 1 : px + 3] = (255, 255, 255)
        img[py : py + 2, px : px + 2] = (20, 22, 25)
        return img

    def render_goal_rgb(self, size: int = 64) -> np.ndarray:
        saved = (self.menu_open, self.sync_checked, self.submitted, self.trapped_deleted, self.cx, self.cy)
        self.menu_open, self.sync_checked, self.submitted, self.trapped_deleted = True, True, True, False
        self.cx, self.cy = self.btn_submit[0], self.btn_submit[1]
        rgb = self.render_rgb(size=size)
        self.menu_open, self.sync_checked, self.submitted, self.trapped_deleted, self.cx, self.cy = saved
        return rgb
