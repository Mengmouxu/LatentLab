"""Autonomous Driving + Overhead Bridge Occluder + IntPhys-2 VoE Probe (`DrivingOccluderEnv`).

Tests three critical real-world world-model capabilities in one fast 64x64 RGB environment:
  1. Closed-Loop Dynamic Obstacle Avoidance under Occlusion: cross-traffic passes beneath an
     opaque highway overpass (`x in [0.16, 0.42]`) for 4-6 frames right before entering the
     ego lane (`x in [0.43, 0.57]`). Single-frame Markov models are blind to hidden cars!
  2. Object Permanence Linear Probe: decodes hidden cross-traffic x-coordinate & velocity on
     frames where 100% of the vehicle is occluded under the overpass.
  3. IntPhys-2 Violation-of-Expectation (VoE) Surprise Test: generates matched physical vs
     impossible (vanish / teleport) occlusion trajectories to measure surprise AUROC.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from latentlab.envs.pusht import ContinuousStepResult


class DrivingOccluderEnv:
    """Continuous (steer, accel) urban intersection with opaque overpass occlusion."""

    name = "driving"
    action_dim = 2  # (steer, accel) in [-1, 1]^2
    BRIDGE_X = (0.14, 0.41)
    INTER_Y = (0.38, 0.54)

    def __init__(
        self,
        max_steps: int = 55,
        obs_size: int = 64,
        enable_occluder: bool = True,
        roadside_clutter: bool = False,
        seed: int = 0,
    ) -> None:
        self.max_steps = max_steps
        self.obs_size = obs_size
        self.enable_occluder = enable_occluder
        self.roadside_clutter = roadside_clutter
        self.rng = np.random.default_rng(seed)
        self.ego_x = 0.50
        self.ego_y = 0.88
        self.ego_v = 0.032
        # Primary left->right cross-traffic car (passes under bridge!) + secondary right->left car
        self.car1_x = 0.05
        self.car1_y = 0.48
        self.car1_v = 0.055
        self.car1_present = True
        self.car2_x = 0.92
        self.car2_y = 0.42
        self.car2_v = -0.048
        self.steps = 0
        self.crashed = False
        self.reached_goal = False
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.ego_x = float(self.rng.uniform(0.46, 0.54))
        self.ego_y = float(self.rng.uniform(0.84, 0.91))
        self.ego_v = float(self.rng.uniform(0.026, 0.038))

        # Car 1 starts clearly visible on the left (x in [0.03, 0.12]) then enters bridge!
        self.car1_x = float(self.rng.uniform(0.02, 0.11))
        self.car1_y = 0.49
        self.car1_v = float(self.rng.uniform(0.046, 0.068))
        self.car1_present = True

        self.car2_x = float(self.rng.uniform(0.80, 0.98))
        self.car2_y = 0.41
        self.car2_v = -float(self.rng.uniform(0.040, 0.062))

        self.steps = 0
        self.crashed = False
        self.reached_goal = False
        return self.render_rgb(self.obs_size)

    def is_car1_occluded(self) -> bool:
        return self.enable_occluder and (self.BRIDGE_X[0] + 0.02 <= self.car1_x <= self.BRIDGE_X[1] - 0.02)

    def _check_collision(self) -> bool:
        if self.car1_present and abs(self.ego_x - self.car1_x) < 0.075 and abs(self.ego_y - self.car1_y) < 0.075:
            return True
        if abs(self.ego_x - self.car2_x) < 0.075 and abs(self.ego_y - self.car2_y) < 0.075:
            return True
        # Off-road curb collision
        if self.ego_x < 0.36 or self.ego_x > 0.64:
            return True
        return False

    def step(self, action: np.ndarray | Tuple[float, float]) -> ContinuousStepResult:
        self.steps += 1
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        steer = float(np.clip(a[0], -1.0, 1.0))
        accel = float(np.clip(a[1], -1.0, 1.0))

        self.ego_v = float(np.clip(self.ego_v + 0.012 * accel, 0.004, 0.062))
        self.ego_x = float(np.clip(self.ego_x + 0.032 * steer, 0.30, 0.70))
        prev_y = self.ego_y
        self.ego_y = float(np.clip(self.ego_y - self.ego_v, 0.06, 0.95))

        if self.car1_present:
            self.car1_x += self.car1_v
            if self.car1_x > 1.08:
                self.car1_x = -0.06
        self.car2_x += self.car2_v
        if self.car2_x < -0.08:
            self.car2_x = 1.06

        self.crashed = self._check_collision()
        self.reached_goal = (not self.crashed) and (self.ego_y <= 0.14)

        reward = (prev_y - self.ego_y) * 4.0 - 0.15 * abs(self.ego_x - 0.50) - 0.02
        if self.crashed:
            reward -= 6.0
        elif self.reached_goal:
            reward += 5.0

        done = self.crashed or self.reached_goal or (self.steps >= self.max_steps)
        return ContinuousStepResult(
            obs_rgb=self.render_rgb(self.obs_size),
            reward=float(reward),
            done=done,
            info={
                "crashed": self.crashed,
                "success": self.reached_goal,
                "car1_occluded": self.is_car1_occluded(),
                "car1_x": round(self.car1_x, 4),
            },
        )

    def heuristic_expert_action(self) -> np.ndarray:
        """privileged oracle driver (knows true car1_x even under bridge) for trajectory generation."""
        steer = float(np.clip((0.50 - self.ego_x) * 4.0, -0.8, 0.8))
        # Predict time for ego to cross intersection y in [0.38, 0.55]
        if self.ego_y > 0.55:
            dist_to_inter = self.ego_y - 0.51
            # Check if car1 or car2 will occupy x in [0.39, 0.61] in next 1..7 steps
            danger = False
            for h in range(1, 8):
                ey_fast = self.ego_y - h * max(self.ego_v, 0.045)
                if 0.36 <= ey_fast <= 0.56:
                    c1x = self.car1_x + h * self.car1_v
                    c2x = self.car2_x + h * self.car2_v
                    if (0.37 <= c1x <= 0.63) or (0.37 <= c2x <= 0.63):
                        danger = True
                        break
            if danger and dist_to_inter < 0.24:
                return np.array([steer, -1.0], dtype=np.float32)  # Brake & yield before cross-road!
        return np.array([steer, 0.9], dtype=np.float32)

    def state_vector(self) -> np.ndarray:
        return np.array(
            [self.ego_x, self.ego_y, self.ego_v, self.car1_x, self.car1_v, self.car2_x],
            dtype=np.float32,
        )

    def generate_voe_pair(self, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate matched 8-frame (physical_frames, impossible_frames, actions) for IntPhys-2 VoE test.

        Frames 0..6 are IDENTICAL: car1 is visible on frames 0..1, hidden under bridge on frames 2..6,
        and on frame 7 either emerges physically at x ~ 0.45 (physical) OR vanishes completely (violation!).
        """
        self.reset(seed=seed)
        self.car1_x = 0.06
        self.car1_v = 0.056
        self.ego_y = 0.88
        self.ego_v = 0.018
        phys_f = [self.render_rgb(self.obs_size)]
        acts = []
        for t in range(7):
            a = np.array([0.0, -0.2], dtype=np.float32)
            acts.append(a)
            self.step(a)
            phys_f.append(self.render_rgb(self.obs_size))
        imp_f = [f.copy() for f in phys_f]
        # On final emergence frame, erase car1 (object-permanence violation!)
        self.car1_present = False
        imp_f[-1] = self.render_rgb(self.obs_size)
        self.car1_present = True
        return np.stack(phys_f, axis=0), np.stack(imp_f, axis=0), np.stack(acts, axis=0)

    def render_rgb(self, size: int = 64) -> np.ndarray:
        # Soft sage-gray grass/sidewalk background
        img = np.full((size, size, 3), (236, 240, 236), dtype=np.uint8)
        vx0, vx1 = int(0.36 * size), int(0.64 * size)
        hy0, hy1 = int(self.INTER_Y[0] * size), int(self.INTER_Y[1] * size)

        # Asphalt roads
        img[:, vx0:vx1] = (74, 78, 84)
        img[hy0:hy1, :] = (74, 78, 84)
        # Lane markings + green goal banner at top
        mid = size // 2
        for y in range(4, size - 4, 8):
            if not (hy0 - 2 <= y <= hy1 + 2):
                img[y : y + 4, mid : mid + 1] = (232, 234, 237)
        img[int(0.08 * size) : int(0.13 * size), vx0 + 2 : vx1 - 2] = (24, 128, 56)

        def _car(cx: float, cy: float, hw: float, hh: float, col: Tuple[int, int, int]) -> None:
            x0, x1 = max(0, int((cx - hw) * size)), min(size, int((cx + hw) * size))
            y0, y1 = max(0, int((cy - hh) * size)), min(size, int((cy + hh) * size))
            if x1 > x0 and y1 > y0:
                img[y0:y1, x0:x1] = col

        # Cross-traffic cars (drawn BEFORE bridge so bridge genuinely occludes car1!)
        if self.car1_present:
            _car(self.car1_x, self.car1_y, 0.045, 0.030, (217, 48, 37))  # Crimson car 1
        _car(self.car2_x, self.car2_y, 0.045, 0.030, (227, 116, 0))      # Ochre car 2

        if self.roadside_clutter:
            # Non-colliding roadside crimson/ochre billboards & pedestrians near bridge entrance
            ped_x = 0.10 + 0.24 * (0.5 + 0.5 * float(np.sin(0.35 * self.steps + 0.7)))
            _car(ped_x, 0.30, 0.040, 0.026, (215, 50, 39))
            _car(0.28, 0.63, 0.046, 0.028, (220, 46, 36))

        # Opaque concrete highway overpass occluder!
        if self.enable_occluder:
            bx0, bx1 = int(self.BRIDGE_X[0] * size), int(self.BRIDGE_X[1] * size)
            by0, by1 = max(0, hy0 - 4), min(size, hy1 + 4)
            img[by0:by1, bx0:bx1] = (188, 193, 200)
            img[by0 : by0 + 2, bx0:bx1] = (130, 136, 144)
            img[by1 - 2 : by1, bx0:bx1] = (130, 136, 144)

        # Ego vehicle (Cobalt blue)
        _car(self.ego_x, self.ego_y, 0.032, 0.044, (26, 115, 232))
        return img

    def render_goal_rgb(self, size: int = 64) -> np.ndarray:
        saved = (self.ego_x, self.ego_y)
        self.ego_x, self.ego_y = 0.50, 0.11
        rgb = self.render_rgb(size=size)
        self.ego_x, self.ego_y = saved
        return rgb
