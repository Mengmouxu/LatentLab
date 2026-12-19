"""Articulated Latch-Door Manipulation Probe (`ArticulatedLatchEnv`).

Tests multi-stage mechanical kinematic constraints & hierarchical subgoal / constraint planning:
  1. A hinged cabinet door is locked by a vertical sliding deadbolt latch.
  2. Pulling the door handle while locked (`unlocked == False`) produces ZERO door opening and
     accumulates mechanical jam stress (`jammed == True` after excessive locked yanks!).
  3. Sliding the small deadbolt upward past `latch_y <= 0.31` clicks it open; pulling the handle
     downward-left then swings the cabinet door open (`door_angle >= 0.78`).

Exposes why flat goal-image `CEM-L2` (`LeWM` / `DINO-WM`) pulls blindly on the big door (`0%` SR),
whereas Hierarchical Subgoal `H-JEPA` + `Open-Jev / LeJudge` constraint judging solves the sequence.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from latentlab.envs.pusht import ContinuousStepResult


class ArticulatedLatchEnv:
    """Continuous 2D (dx, dy) end-effector unlocking a deadbolt latch then swinging open a door."""

    name = "articulated_latch"
    action_dim = 2
    HINGE_XY = (0.20, 0.50)
    DOOR_LEN = 0.42
    EFF_R = 0.042

    def __init__(
        self,
        max_steps: int = 60,
        obs_size: int = 64,
        jam_on_locked_yank: bool = True,
        seed: int = 0,
    ) -> None:
        self.max_steps = max_steps
        self.obs_size = obs_size
        self.jam_on_locked_yank = jam_on_locked_yank
        self.rng = np.random.default_rng(seed)
        self.ex = 0.5
        self.ey = 0.78
        self.latch_x = 0.65
        self.latch_y = 0.49
        self.unlocked = False
        self.door_angle = 0.0  # [0.0 (closed horizontal), 0.95 (swung open down)]
        self.locked_yanks = 0
        self.jammed = False
        self.steps = 0
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.latch_x = float(0.64 + self.rng.uniform(-0.03, 0.03))
        self.latch_y = float(0.49 + self.rng.uniform(-0.015, 0.015))
        self.unlocked = False
        self.door_angle = 0.0
        self.locked_yanks = 0
        self.jammed = False
        self.ex = float(self.rng.uniform(0.28, 0.62))
        self.ey = float(self.rng.uniform(0.68, 0.86))
        self.steps = 0
        return self.render_rgb(self.obs_size)

    def handle_xy(self) -> Tuple[float, float]:
        hx, hy = self.HINGE_XY
        r_h = self.DOOR_LEN * 0.82
        return hx + r_h * math.cos(self.door_angle), hy + r_h * math.sin(self.door_angle)

    def step(self, action: np.ndarray | Tuple[float, float]) -> ContinuousStepResult:
        self.steps += 1
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        dx = 0.076 * float(np.clip(a[0], -1.0, 1.0))
        dy = 0.076 * float(np.clip(a[1], -1.0, 1.0))

        self.ex = float(np.clip(self.ex + dx, 0.08, 0.92))
        self.ey = float(np.clip(self.ey + dy, 0.08, 0.92))

        reward = -0.02
        # 1. Interaction with sliding deadbolt latch (pushing upward when touching latch knob)
        if (not self.unlocked) and (not self.jammed):
            if math.hypot(self.ex - self.latch_x, self.ey - self.latch_y) < 0.078 and dy < -0.004:
                self.latch_y = float(np.clip(self.latch_y + 1.15 * dy, 0.26, 0.52))
                reward += 0.25
                if self.latch_y <= 0.31:
                    self.unlocked = True
                    self.latch_y = 0.27
                    reward += 1.8

        # 2. Interaction with cabinet door handle
        h_x, h_y = self.handle_xy()
        near_handle = math.hypot(self.ex - h_x, self.ey - h_y) < 0.082
        if near_handle and dy > 0.012:
            if not self.unlocked:
                # Yanking locked door violates mechanical latch constraint!
                self.locked_yanks += 1
                reward -= 0.45
                if self.jam_on_locked_yank and self.locked_yanks >= 5:
                    self.jammed = True
                    reward -= 3.5
            elif not self.jammed:
                self.door_angle = float(np.clip(self.door_angle + 2.3 * dy, 0.0, 0.92))
                reward += 0.40

        # Smooth progress shaping toward active subgoal
        if not self.unlocked:
            d_sub = math.hypot(self.ex - self.latch_x, self.ey - (self.latch_y + 0.03))
            reward += 0.06 * max(0.0, 1.0 - d_sub / 0.6)
        else:
            reward += 0.35 * (self.door_angle / 0.80)

        success = (not self.jammed) and self.unlocked and (self.door_angle >= 0.78)
        if success:
            reward += 4.5
        done = success or self.jammed or (self.steps >= self.max_steps)
        info: Dict = {
            "unlocked": self.unlocked,
            "door_angle": round(self.door_angle, 3),
            "locked_yanks": self.locked_yanks,
            "jammed": self.jammed,
            "trapped": self.jammed,
            "coverage": round(0.35 * float(self.unlocked) + 0.65 * min(1.0, self.door_angle / 0.78), 3),
            "success": success,
        }
        return ContinuousStepResult(obs_rgb=self.render_rgb(self.obs_size), reward=float(reward), done=done, info=info)

    def heuristic_expert_action(self) -> np.ndarray:
        if not self.unlocked:
            # Approach just below latch knob, then push straight up
            below_x, below_y = self.latch_x, self.latch_y + 0.045
            if abs(self.ex - self.latch_x) < 0.048 and (self.latch_y - 0.02 <= self.ey <= self.latch_y + 0.075):
                return np.array([0.0, -1.0], dtype=np.float32)
            tx, ty = below_x - self.ex, below_y - self.ey
        else:
            hx, hy = self.handle_xy()
            if math.hypot(self.ex - hx, self.ey - hy) < 0.062:
                # Pull handle downward-left along hinge arc
                tangent_x = -math.sin(self.door_angle)
                tangent_y = math.cos(self.door_angle)
                return np.array([0.55 * tangent_x, 0.95 * tangent_y], dtype=np.float32)
            tx, ty = hx - self.ex, (hy - 0.02) - self.ey

        n = max(1e-5, math.hypot(tx, ty))
        s = min(1.0, n / 0.076)
        return np.array([s * tx / n, s * ty / n], dtype=np.float32)

    def state_vector(self) -> np.ndarray:
        return np.array(
            [self.ex, self.ey, self.latch_x, self.latch_y, float(self.unlocked), self.door_angle, float(self.jammed)],
            dtype=np.float32,
        )

    def render_subgoal_rgb(self, size: int = 64) -> np.ndarray:
        """Intermediate subgoal state: latch slid open (`unlocked=True`), door still at 0."""
        saved = (self.latch_y, self.unlocked, self.door_angle, self.ex, self.ey, self.jammed)
        self.latch_y, self.unlocked, self.door_angle, self.jammed = 0.27, True, 0.0, False
        self.ex, self.ey = self.latch_x, 0.30
        rgb = self.render_rgb(size)
        self.latch_y, self.unlocked, self.door_angle, self.ex, self.ey, self.jammed = saved
        return rgb

    def render_goal_rgb(self, size: int = 64) -> np.ndarray:
        saved = (self.latch_y, self.unlocked, self.door_angle, self.ex, self.ey, self.jammed)
        self.latch_y, self.unlocked, self.door_angle, self.jammed = 0.27, True, 0.85, False
        hx, hy = self.handle_xy()
        self.ex, self.ey = hx, hy
        rgb = self.render_rgb(size)
        self.latch_y, self.unlocked, self.door_angle, self.ex, self.ey, self.jammed = saved
        return rgb

    def render_rgb(self, size: int = 64) -> np.ndarray:
        img = np.full((size, size, 3), (248, 249, 250), dtype=np.uint8)
        yy, xx = np.mgrid[0:size, 0:size]
        wx = (xx + 0.5) / size
        wy = (yy + 0.5) / size

        # Cabinet frame & target open-door green guide arc
        hx, hy = self.HINGE_XY
        for k in range(18):
            f = k / 17.0
            gx_k = hx + f * self.DOOR_LEN * math.cos(0.85)
            gy_k = hy + f * self.DOOR_LEN * math.sin(0.85)
            dg = np.hypot(wx - gx_k, wy - gy_k)
            img[dg <= 0.022] = (210, 238, 218)

        #Latch guide track
        tx0 = max(0, int((self.latch_x - 0.022) * size))
        tx1 = min(size, int((self.latch_x + 0.022) * size))
        img[int(0.23 * size) : int(0.55 * size), tx0:tx1] = (222, 226, 232)

        # Hinged Cobalt door beam
        ca, sa = math.cos(self.door_angle), math.sin(self.door_angle)
        rel_x, rel_y = wx - hx, wy - hy
        along = rel_x * ca + rel_y * sa
        perp = -rel_x * sa + rel_y * ca
        door_m = (along >= -0.02) & (along <= self.DOOR_LEN) & (np.abs(perp) <= 0.032)
        img[door_m] = (180, 70, 68) if self.jammed else (26, 115, 232)

        # Hinge pivot & gold pull handle
        img[np.hypot(wx - hx, wy - hy) <= 0.038] = (95, 99, 104)
        hd_x, hd_y = self.handle_xy()
        img[np.hypot(wx - hd_x, wy - hd_y) <= 0.044] = (227, 116, 0)

        # Sliding deadbolt latch (crimson when locked, forest green when unlocked)
        lx0, lx1 = max(0, int((self.latch_x - 0.042) * size)), min(size, int((self.latch_x + 0.042) * size))
        ly0, ly1 = max(0, int((self.latch_y - 0.052) * size)), min(size, int((self.latch_y + 0.052) * size))
        img[ly0:ly1, lx0:lx1] = (24, 128, 56) if self.unlocked else (197, 34, 31)

        # Dark charcoal end-effector
        de = np.hypot(wx - self.ex, wy - self.ey)
        img[de <= self.EFF_R] = (32, 33, 36)
        img[de <= self.EFF_R * 0.36] = (255, 255, 255)
        return img
