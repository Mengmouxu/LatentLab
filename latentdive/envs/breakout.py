"""Closed-Loop Pixel Breakout Physics Environment (`BreakoutWorldEnv`) for Ball-Bounce Prediction."""

from __future__ import annotations

from typing import Optional

import numpy as np

from latentdive.adapters.game_sdk import BaseGameEnv, GameStepResult

BREAKOUT_ACTIONS = ["LEFT", "STAY", "RIGHT"]


class BreakoutWorldEnv(BaseGameEnv):
    """64x64 RGB Breakout with velocity-trail rendering so ball momentum is Markovian from 1 frame."""

    name = "breakout"
    action_names = list(BREAKOUT_ACTIONS)

    def __init__(self, max_steps: int = 240, obs_size: int = 64, seed: int = 0) -> None:
        self.max_steps = max_steps
        self.obs_size = obs_size
        self.rng = np.random.default_rng(seed)
        self.bricks = np.ones((4, 8), dtype=np.int32)
        self.paddle_x = 0.5
        self.paddle_w = 0.24
        self.bx = 0.5
        self.by = 0.65
        self.prev_bx = 0.48
        self.prev_by = 0.62
        self.vx = 0.032
        self.vy = -0.038
        self.steps = 0
        self.bricks_broken = 0
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.bricks = np.ones((4, 8), dtype=np.int32)
        self.paddle_x = float(self.rng.uniform(0.32, 0.68))
        self.bx = float(self.rng.uniform(0.28, 0.72))
        self.by = 0.62
        ang = float(self.rng.uniform(0.45, 1.05)) * (1.0 if self.rng.random() > 0.5 else -1.0)
        speed = 0.052
        self.vx = speed * float(np.sin(ang))
        self.vy = -speed * float(np.cos(ang))
        self.prev_bx = self.bx - self.vx
        self.prev_by = self.by - self.vy
        self.steps = 0
        self.bricks_broken = 0
        return self.render_rgb(self.obs_size)

    def step(self, action: int) -> GameStepResult:
        self.steps += 1
        # Move paddle
        if action == 0:
            self.paddle_x = max(self.paddle_w * 0.5 + 0.02, self.paddle_x - 0.075)
        elif action == 2:
            self.paddle_x = min(1.0 - self.paddle_w * 0.5 - 0.02, self.paddle_x + 0.075)

        self.prev_bx, self.prev_by = self.bx, self.by
        self.bx += self.vx
        self.by += self.vy
        reward = 0.0

        # Side walls
        if self.bx <= 0.03:
            self.bx = 0.03
            self.vx = abs(self.vx)
        elif self.bx >= 0.97:
            self.bx = 0.97
            self.vx = -abs(self.vx)

        # Top wall
        if self.by <= 0.03:
            self.by = 0.03
            self.vy = abs(self.vy)

        # Brick grid occupies y in [0.10, 0.36], x in [0.04, 0.96]
        if 0.10 <= self.by <= 0.36 and 0.04 <= self.bx <= 0.96:
            br = min(3, max(0, int((self.by - 0.10) / 0.26 * 4)))
            bc = min(7, max(0, int((self.bx - 0.04) / 0.92 * 8)))
            if self.bricks[br, bc] == 1:
                self.bricks[br, bc] = 0
                self.bricks_broken += 1
                self.vy = -self.vy
                reward += 1.5

        # Paddle bounce at y = 0.88
        if self.vy > 0 and 0.85 <= self.by <= 0.92:
            if abs(self.bx - self.paddle_x) <= self.paddle_w * 0.55:
                offset = (self.bx - self.paddle_x) / (self.paddle_w * 0.5)
                self.vx = float(np.clip(offset * 0.046, -0.052, 0.052))
                self.vy = -max(0.034, float(np.sqrt(max(0.001, 0.056**2 - self.vx**2))))
                self.by = 0.84
                reward += 0.35

        # Miss bottom -> lose life / terminate
        dropped = self.by > 0.98
        if dropped:
            reward -= 3.0

        cleared = int(self.bricks.sum()) == 0
        if cleared:
            reward += 5.0
        done = dropped or cleared or self.steps >= self.max_steps
        return GameStepResult(
            obs_rgb=self.render_rgb(self.obs_size),
            reward=float(reward),
            done=done,
            info={"bricks": self.bricks_broken, "cleared": cleared, "dropped": dropped},
        )

    def render_rgb(self, size: int = 64) -> np.ndarray:
        """Crisp light-editorial Breakout canvas with subtle ball velocity trail."""
        img = np.full((size, size, 3), (248, 249, 250), dtype=np.uint8)
        row_cols = [(197, 34, 31), (227, 116, 0), (24, 128, 56), (26, 115, 232)]
        bw = (size - 6) // 8
        bh = max(3, int(size * 0.055))
        y_top = int(size * 0.10)
        for r in range(4):
            for c in range(8):
                if self.bricks[r, c]:
                    x0 = 3 + c * bw + 1
                    y0 = y_top + r * (bh + 1)
                    img[y0 : y0 + bh - 1, x0 : x0 + bw - 1] = row_cols[r]

        # Velocity echo trail (pale blue dot at prev position -> makes momentum observable!)
        px_p = int(np.clip(self.prev_bx * (size - 1), 2, size - 3))
        py_p = int(np.clip(self.prev_by * (size - 1), 2, size - 3))
        img[py_p - 1 : py_p + 2, px_p - 1 : px_p + 2] = (174, 203, 250)

        # Crisp dark graphite ball
        bx_i = int(np.clip(self.bx * (size - 1), 2, size - 3))
        by_i = int(np.clip(self.by * (size - 1), 2, size - 3))
        img[by_i - 2 : by_i + 2, bx_i - 2 : bx_i + 2] = (32, 33, 36)

        # Cobalt paddle
        p0 = max(1, int((self.paddle_x - self.paddle_w * 0.5) * size))
        p1 = min(size - 1, int((self.paddle_x + self.paddle_w * 0.5) * size))
        py0 = int(size * 0.87)
        img[py0 : py0 + max(3, size // 18), p0:p1] = (26, 115, 232)

        # 1px hairline border
        img[0, :] = (210, 214, 220)
        img[:, 0] = (210, 214, 220)
        img[:, -1] = (210, 214, 220)
        return img

    def heuristic_expert_action(self) -> int:
        """Predictive intercept controller (forecasts bounce x when ball is descending)."""
        tx = self.bx
        if self.vy > 0:
            steps_to_pad = max(0.0, (0.86 - self.by) / self.vy)
            pred_x = self.bx + self.vx * steps_to_pad
            # Reflect against side walls
            while pred_x < 0.03 or pred_x > 0.97:
                if pred_x < 0.03:
                    pred_x = 0.06 - pred_x
                if pred_x > 0.97:
                    pred_x = 1.94 - pred_x
            tx = pred_x
        if tx < self.paddle_x - 0.04:
            return 0
        if tx > self.paddle_x + 0.04:
            return 2
        return 1
