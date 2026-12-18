"""Procedural Guaranteed-Solvable Visual Sokoban Environment with Exact BFS Solver."""

from __future__ import annotations

from collections import deque
from typing import List, Optional, Tuple

import cv2
import numpy as np

SOKOBAN_ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]

# Tile codes: 0=floor, 1=wall, 2=target, 3=box, 4=box_on_target, 5=player, 6=player_on_target


class SokobanEnv:
    """7x7 Sokoban puzzle where multi-step JEPA latent planning avoids irreversible corner deadlocks."""

    def __init__(self, size: int = 7, num_boxes: int = 1, seed: int = 0) -> None:
        self.size = size
        self.num_boxes = num_boxes
        self.rng = np.random.default_rng(seed)
        self.walls = np.zeros((size, size), dtype=bool)
        self.targets: Tuple[Tuple[int, int], ...] = ()
        self.boxes: Tuple[Tuple[int, int], ...] = ()
        self.player: Tuple[int, int] = (1, 1)
        self.optimal_plan: List[int] = []
        self.reset()

    def _generate_solvable(self, min_steps: int = 4, max_steps: int = 12) -> None:
        s = self.size
        for _ in range(200):
            walls = np.zeros((s, s), dtype=bool)
            walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True
            # Place 2-4 interior obstacle walls
            n_obs = int(self.rng.integers(2, 5))
            inner = [(r, c) for r in range(1, s - 1) for c in range(1, s - 1)]
            self.rng.shuffle(inner)
            for r, c in inner[:n_obs]:
                walls[r, c] = True

            free = [(r, c) for r in range(1, s - 1) for c in range(1, s - 1) if not walls[r, c]]
            if len(free) < 6:
                continue
            self.rng.shuffle(free)
            targets = tuple(sorted(free[: self.num_boxes]))
            boxes = tuple(sorted(free[self.num_boxes : 2 * self.num_boxes]))
            player = free[2 * self.num_boxes]
            if boxes == targets:
                continue

            plan = self.solve_bfs(walls, targets, player, boxes, max_depth=max_steps)
            if plan is not None and min_steps <= len(plan) <= max_steps:
                self.walls = walls
                self.targets = targets
                self.boxes = boxes
                self.player = player
                self.optimal_plan = plan
                return

        # Fallback guaranteed simple layout
        walls = np.zeros((s, s), dtype=bool)
        walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True
        self.walls = walls
        self.targets = ((2, 4),)
        self.boxes = ((2, 2),)
        self.player = (2, 1)
        self.optimal_plan = [3, 3]

    @staticmethod
    def solve_bfs(
        walls: np.ndarray,
        targets: Tuple[Tuple[int, int], ...],
        player: Tuple[int, int],
        boxes: Tuple[Tuple[int, int], ...],
        max_depth: int = 14,
    ) -> Optional[List[int]]:
        target_set = set(targets)
        start = (player, boxes)
        q = deque([(player, boxes, [])])
        visited = {start}
        while q:
            p, b_tup, path = q.popleft()
            if len(path) >= max_depth:
                continue
            b_set = set(b_tup)
            for a, (dr, dc) in enumerate(DIRS):
                np_r, np_c = p[0] + dr, p[1] + dc
                if walls[np_r, np_c]:
                    continue
                if (np_r, np_c) in b_set:
                    nb_r, nb_c = np_r + dr, np_c + dc
                    if walls[nb_r, nb_c] or (nb_r, nb_c) in b_set:
                        continue
                    new_boxes = tuple(sorted((b_set - {(np_r, np_c)}) | {(nb_r, nb_c)}))
                else:
                    new_boxes = b_tup
                new_state = ((np_r, np_c), new_boxes)
                if new_state in visited:
                    continue
                new_path = path + [a]
                if set(new_boxes) == target_set:
                    return new_path
                visited.add(new_state)
                q.append(((np_r, np_c), new_boxes, new_path))
        return None

    def reset(self, seed: int | None = None, min_steps: int = 4, max_steps: int = 10) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._generate_solvable(min_steps=min_steps, max_steps=max_steps)
        return self.to_grid()

    def goal_grid(self) -> np.ndarray:
        """Render target goal state (boxes on targets) for goal-conditioned JEPA planning."""
        g = np.zeros((self.size, self.size), dtype=np.int32)
        g[self.walls] = 1
        for r, c in self.targets:
            g[r, c] = 4  # box_on_target
        return g

    def to_grid(self) -> np.ndarray:
        g = np.zeros((self.size, self.size), dtype=np.int32)
        g[self.walls] = 1
        for r, c in self.targets:
            g[r, c] = 2
        for r, c in self.boxes:
            g[r, c] = 4 if (r, c) in self.targets else 3
        pr, pc = self.player
        g[pr, pc] = 6 if (pr, pc) in self.targets else 5
        return g

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        dr, dc = DIRS[action]
        pr, pc = self.player
        nr, nc = pr + dr, pc + dc
        if not self.walls[nr, nc]:
            b_set = set(self.boxes)
            if (nr, nc) in b_set:
                br, bc = nr + dr, nc + dc
                if not self.walls[br, bc] and (br, bc) not in b_set:
                    self.boxes = tuple(sorted((b_set - {(nr, nc)}) | {(br, bc)}))
                    self.player = (nr, nc)
            else:
                self.player = (nr, nc)
        solved = set(self.boxes) == set(self.targets)
        return self.to_grid(), (1.0 if solved else -0.02), solved

    @staticmethod
    def render_rgb(grid: np.ndarray, size: int = 64) -> np.ndarray:
        """Render 7x7 Sokoban with crisp stone walls, glowing green target, wooden crate & blue agent."""
        n = grid.shape[0]
        canvas = np.full((size, size, 3), (28, 34, 46), dtype=np.uint8)
        cell = size // n
        off = (size - cell * n) // 2
        for r in range(n):
            for c in range(n):
                t = int(grid[r, c])
                y0, x0 = off + r * cell, off + c * cell
                y1, x1 = y0 + cell, x0 + cell
                cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                pad = max(1, cell // 8)
                if t == 1:  # Wall
                    canvas[y0:y1, x0:x1] = (76, 86, 106)
                    cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), (48, 56, 72), 1)
                else:
                    # Subtle checkerboard floor
                    col = (32, 39, 53) if (r + c) % 2 == 0 else (27, 33, 45)
                    canvas[y0:y1, x0:x1] = col
                if t in (2, 6):  # Green glowing goal target
                    cv2.circle(canvas, (cx, cy), max(2, cell // 3), (40, 215, 130), -1)
                    cv2.circle(canvas, (cx, cy), max(1, cell // 6), (180, 255, 215), -1)
                if t in (3, 4):  # Wooden crate (glows gold/green when on target!)
                    crate_col = (85, 235, 145) if t == 4 else (218, 150, 72)
                    border_col = (30, 140, 80) if t == 4 else (130, 80, 30)
                    cv2.rectangle(canvas, (x0 + pad, y0 + pad), (x1 - pad, y1 - pad), crate_col, -1)
                    cv2.rectangle(canvas, (x0 + pad, y0 + pad), (x1 - pad, y1 - pad), border_col, max(1, cell // 14))
                    cv2.line(canvas, (x0 + pad, y0 + pad), (x1 - pad, y1 - pad), border_col, 1)
                if t in (5, 6):  # Blue cyber-robot player
                    cv2.circle(canvas, (cx, cy), max(2, int(cell * 0.36)), (65, 185, 255), -1)
                    cv2.circle(canvas, (cx, cy), max(2, int(cell * 0.36)), (220, 245, 255), 1)
        return canvas
