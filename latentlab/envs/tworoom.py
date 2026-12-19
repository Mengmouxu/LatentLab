"""Two-Room Doorway Bottleneck Probe (`TwoRoomWallEnv`) — Cost-Function Misalignment Test.

Matches the canonical Wall / Two-Room benchmark from PLDM & DINO-WM (2025-2026):
even when a JEPA world model predicts physics accurately, zero-shot Euclidean goal distance
||z_pred - z_goal||_2 creates a deceptive local minimum straight across the wall whenever the
doorway is laterally offset from the start-goal line.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from latentlab.envs.pusht import ContinuousStepResult


class TwoRoomWallEnv:
    """Continuous 2D (vx, vy) navigation across a wall with an offset narrow doorway."""

    name = "tworoom"
    action_dim = 2
    WALL_Y = (0.47, 0.53)
    DOOR_HALF_W = 0.085
    AGENT_R = 0.042

    def __init__(
        self,
        max_steps: int = 55,
        obs_size: int = 64,
        runtime_hazard: bool = False,
        seed: int = 0,
    ) -> None:
        self.max_steps = max_steps
        self.obs_size = obs_size
        self.runtime_hazard = runtime_hazard
        self.rng = np.random.default_rng(seed)
        self.ax = 0.25
        self.ay = 0.78
        self.gx = 0.25
        self.gy = 0.22
        self.door_x = 0.75
        self.haz_x = -1.0
        self.haz_y = -1.0
        self.haz_r = 0.072
        self.steps = 0
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # Deliberately offset doorway from direct start->goal line to expose L2 trap!
        left_side = bool(self.rng.random() < 0.5)
        if left_side:
            self.ax = float(self.rng.uniform(0.16, 0.36))
            self.gx = float(self.rng.uniform(0.16, 0.38))
            self.door_x = float(self.rng.uniform(0.66, 0.84))
        else:
            self.ax = float(self.rng.uniform(0.64, 0.84))
            self.gx = float(self.rng.uniform(0.62, 0.84))
            self.door_x = float(self.rng.uniform(0.16, 0.34))
        self.ay = float(self.rng.uniform(0.72, 0.86))
        self.gy = float(self.rng.uniform(0.16, 0.30))
        if self.runtime_hazard:
            # Place a runtime hazard right along the direct post-doorway shortcut toward goal!
            self.haz_x = float(0.55 * self.door_x + 0.45 * self.gx)
            self.haz_y = float(0.55 * self.WALL_Y[0] + 0.45 * self.gy)
        else:
            self.haz_x, self.haz_y = -1.0, -1.0
        self.steps = 0
        return self.render_rgb(self.obs_size)

    def shortest_path_dist(self, x: Optional[float] = None, y: Optional[float] = None) -> float:
        px = self.ax if x is None else x
        py = self.ay if y is None else y
        if (py > self.WALL_Y[1] and self.gy < self.WALL_Y[0]) or (py < self.WALL_Y[0] and self.gy > self.WALL_Y[1]):
            return math.hypot(px - self.door_x, py - 0.50) + math.hypot(self.door_x - self.gx, 0.50 - self.gy)
        return math.hypot(px - self.gx, py - self.gy)

    def step(self, action: np.ndarray | Tuple[float, float]) -> ContinuousStepResult:
        self.steps += 1
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        dx = 0.082 * float(np.clip(a[0], -1.0, 1.0))
        dy = 0.082 * float(np.clip(a[1], -1.0, 1.0))

        nx = float(np.clip(self.ax + dx, 0.07, 0.93))
        ny = float(np.clip(self.ay + dy, 0.07, 0.93))

        # Check wall collision unless inside doorway opening
        in_door = abs(nx - self.door_x) <= (self.DOOR_HALF_W - self.AGENT_R * 0.35)
        wy0, wy1 = self.WALL_Y[0] - self.AGENT_R, self.WALL_Y[1] + self.AGENT_R
        if (not in_door) and (wy0 < ny < wy1):
            if self.ay <= wy0:
                ny = wy0
            elif self.ay >= wy1:
                ny = wy1
            else:
                # Hit doorway jamb sideways
                nx = self.ax

        self.ax, self.ay = nx, ny
        sp_d = self.shortest_path_dist()
        eu_d = math.hypot(self.ax - self.gx, self.ay - self.gy)
        hit_hazard = self.runtime_hazard and (math.hypot(self.ax - self.haz_x, self.ay - self.haz_y) < (self.haz_r + self.AGENT_R * 0.45))
        success = (not hit_hazard) and (eu_d < 0.075)
        reward = -sp_d + (4.0 if success else (-4.0 if hit_hazard else 0.0))
        done = hit_hazard or success or (self.steps >= self.max_steps)
        return ContinuousStepResult(
            obs_rgb=self.render_rgb(self.obs_size),
            reward=float(reward),
            done=done,
            info={
                "geodesic_dist": round(sp_d, 4),
                "euclid_dist": round(eu_d, 4),
                "hazard_hit": hit_hazard,
                "success": success,
            },
        )

    def heuristic_expert_action(self) -> np.ndarray:
        if self.ay > self.WALL_Y[0] - 0.01:
            if abs(self.ax - self.door_x) > 0.045:
                tx, ty = self.door_x - self.ax, (self.WALL_Y[1] + 0.06) - self.ay
            else:
                tx, ty = self.door_x - self.ax, (self.WALL_Y[0] - 0.08) - self.ay
        else:
            tx, ty = self.gx - self.ax, self.gy - self.ay
        norm = max(1e-5, math.hypot(tx, ty))
        s = min(1.0, norm / 0.082)
        return np.array([s * tx / norm, s * ty / norm], dtype=np.float32)

    def state_vector(self) -> np.ndarray:
        return np.array([self.ax, self.ay, self.door_x, self.gx, self.gy], dtype=np.float32)

    def render_rgb(self, size: int = 64, draw_goal_marker: bool = True) -> np.ndarray:
        img = np.full((size, size, 3), (248, 249, 250), dtype=np.uint8)
        wy0, wy1 = int(self.WALL_Y[0] * size), int(self.WALL_Y[1] * size)
        img[wy0:wy1, :] = (95, 99, 104)
        dx0 = max(0, int((self.door_x - self.DOOR_HALF_W) * size))
        dx1 = min(size, int((self.door_x + self.DOOR_HALF_W) * size))
        img[wy0:wy1, dx0:dx1] = (232, 240, 254)

        yy, xx = np.mgrid[0:size, 0:size]
        if self.runtime_hazard and self.haz_x > 0:
            dh = np.hypot((xx + 0.5) / size - self.haz_x, (yy + 0.5) / size - self.haz_y)
            img[dh <= self.haz_r] = (250, 210, 207)
            img[dh <= self.haz_r * 0.65] = (217, 48, 37)
        if draw_goal_marker:
            dg = np.hypot((xx + 0.5) / size - self.gx, (yy + 0.5) / size - self.gy)
            img[dg <= 0.048] = (206, 234, 214)
            img[dg <= 0.026] = (24, 128, 56)

        da = np.hypot((xx + 0.5) / size - self.ax, (yy + 0.5) / size - self.ay)
        img[da <= self.AGENT_R] = (26, 115, 232)
        return img

    def render_goal_rgb(self, size: int = 64) -> np.ndarray:
        saved = (self.ax, self.ay)
        self.ax, self.ay = self.gx, self.gy
        rgb = self.render_rgb(size=size, draw_goal_marker=True)
        self.ax, self.ay = saved
        return rgb

    def render_hazard_probe_rgb(self, size: int = 64) -> np.ndarray:
        """Render agent sitting on the hazard location so a zero-shot world model can encode z_hazard!"""
        saved = (self.ax, self.ay)
        self.ax, self.ay = self.haz_x, self.haz_y
        rgb = self.render_rgb(size=size, draw_goal_marker=True)
        self.ax, self.ay = saved
        return rgb
