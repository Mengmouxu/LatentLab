"""Closed-Loop Pixel Snake Environment (`SnakeWorldEnv`) for Multi-Step Spatial Trap Avoidance."""

from __future__ import annotations

from collections import deque
from typing import List, Optional, Tuple

import numpy as np

from latentdive.adapters.game_sdk import BaseGameEnv, GameStepResult

SNAKE_ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class SnakeWorldEnv(BaseGameEnv):
    """10x10 visual Snake rendered to crisp 64x64 RGB (tests multi-step self-collision avoidance)."""

    name = "snake"
    action_names = list(SNAKE_ACTIONS)

    def __init__(self, grid_size: int = 10, max_steps: int = 180, obs_size: int = 64, seed: int = 0) -> None:
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.obs_size = obs_size
        self.rng = np.random.default_rng(seed)
        self.body: List[Tuple[int, int]] = []
        self.direction: int = 3
        self.apple: Tuple[int, int] = (5, 7)
        self.steps = 0
        self.apples_eaten = 0
        self.reset(seed=seed)

    def _spawn_apple(self) -> Tuple[int, int]:
        occ = set(self.body)
        free = [(r, c) for r in range(self.grid_size) for c in range(self.grid_size) if (r, c) not in occ]
        if not free:
            return self.body[0]
        return free[int(self.rng.integers(0, len(free)))]

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mid = self.grid_size // 2
        self.body = [(mid, mid), (mid, mid - 1), (mid, mid - 2)]
        self.direction = 3
        self.apple = self._spawn_apple()
        self.steps = 0
        self.apples_eaten = 0
        return self.render_rgb(self.obs_size)

    def step(self, action: int) -> GameStepResult:
        self.steps += 1
        # Prevent direct 180-degree self-reversal
        opp = {0: 1, 1: 0, 2: 3, 3: 2}
        if action != opp[self.direction]:
            self.direction = int(action)

        dr, dc = DIRS[self.direction]
        hr, hc = self.body[0]
        nr, nc = hr + dr, hc + dc

        # Wall or self-body collision check
        body_check = self.body[:-1] if (nr, nc) != self.apple else self.body
        if not (0 <= nr < self.grid_size and 0 <= nc < self.grid_size) or (nr, nc) in body_check:
            return GameStepResult(
                obs_rgb=self.render_rgb(self.obs_size),
                reward=-3.0,
                done=True,
                info={"apples": self.apples_eaten, "length": len(self.body), "crash": True},
            )

        old_d = abs(hr - self.apple[0]) + abs(hc - self.apple[1])
        new_d = abs(nr - self.apple[0]) + abs(nc - self.apple[1])
        self.body.insert(0, (nr, nc))
        if (nr, nc) == self.apple:
            self.apples_eaten += 1
            reward = 3.0
            if len(self.body) >= self.grid_size * self.grid_size:
                return GameStepResult(self.render_rgb(self.obs_size), reward, True, {"apples": self.apples_eaten, "length": len(self.body), "crash": False})
            self.apple = self._spawn_apple()
        else:
            self.body.pop()
            reward = 0.08 if new_d < old_d else -0.05

        done = self.steps >= self.max_steps
        return GameStepResult(
            obs_rgb=self.render_rgb(self.obs_size),
            reward=float(reward),
            done=done,
            info={"apples": self.apples_eaten, "length": len(self.body), "crash": False},
        )

    def render_rgb(self, size: int = 64) -> np.ndarray:
        """Crisp light-editorial high-contrast Snake RGB canvas."""
        img = np.full((size, size, 3), (244, 246, 248), dtype=np.uint8)
        pad = 2
        cell = (size - 2 * pad) // self.grid_size

        # Subtle checkerboard grid
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                if (r + c) % 2 == 1:
                    y0, x0 = pad + r * cell, pad + c * cell
                    img[y0 : y0 + cell, x0 : x0 + cell] = (236, 240, 244)

        # Glowing crimson apple
        ar, ac = self.apple
        ay0, ax0 = pad + ar * cell + 1, pad + ac * cell + 1
        img[ay0 : ay0 + cell - 2, ax0 : ax0 + cell - 2] = (217, 48, 37)

        # Shaded emerald body -> cobalt head with directional nose pixel
        n_b = max(1, len(self.body) - 1)
        for bi in range(len(self.body) - 1, -1, -1):
            r, c = self.body[bi]
            y0, x0 = pad + r * cell, pad + c * cell
            if bi == 0:
                img[y0 : y0 + cell, x0 : x0 + cell] = (26, 115, 232)
                # White eye dot indicating heading direction
                dr, dc = DIRS[self.direction]
                ey = min(size - 2, max(1, y0 + cell // 2 + dr))
                ex = min(size - 2, max(1, x0 + cell // 2 + dc))
                img[ey : ey + 2, ex : ex + 2] = (255, 255, 255)
            else:
                frac = bi / n_b
                col = (int(24 + 55 * frac), int(128 + 55 * frac), int(56 + 45 * frac))
                img[y0 + 1 : y0 + cell - 1, x0 + 1 : x0 + cell - 1] = col

        # Crisp 1px outer arena border
        img[0:2, :] = (180, 186, 194)
        img[-2:, :] = (180, 186, 194)
        img[:, 0:2] = (180, 186, 194)
        img[:, -2:] = (180, 186, 194)
        return img

    def heuristic_expert_action(self) -> int:
        """BFS pathfinder toward apple with flood-fill survival fallback (avoids self-traps!)."""
        hr, hc = self.body[0]
        opp = {0: 1, 1: 0, 2: 3, 3: 2}
        blocked = set(self.body[:-1])

        # 1. BFS shortest safe path to apple
        q = deque([(hr, hc, None)])
        seen = {(hr, hc)}
        while q:
            r, c, first_a = q.popleft()
            if (r, c) == self.apple and first_a is not None:
                return first_a
            for a, (dr, dc) in enumerate(DIRS):
                if first_a is None and a == opp[self.direction]:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size and (nr, nc) not in seen and (nr, nc) not in blocked:
                    seen.add((nr, nc))
                    q.append((nr, nc, a if first_a is None else first_a))

        # 2. Fallback: pick valid action maximizing reachable flood-fill space
        best_a, best_area = self.direction, -1
        for a, (dr, dc) in enumerate(DIRS):
            if a == opp[self.direction]:
                continue
            nr, nc = hr + dr, hc + dc
            if not (0 <= nr < self.grid_size and 0 <= nc < self.grid_size) or (nr, nc) in blocked:
                continue
            fq = deque([(nr, nc)])
            fseen = {(nr, nc)}
            while fq:
                rr, cc = fq.popleft()
                for ddr, ddc in DIRS:
                    xr, xc = rr + ddr, cc + ddc
                    if 0 <= xr < self.grid_size and 0 <= xc < self.grid_size and (xr, xc) not in fseen and (xr, xc) not in blocked:
                        fseen.add((xr, xc))
                        fq.append((xr, xc))
            if len(fseen) > best_area:
                best_area = len(fseen)
                best_a = a
        return best_a
